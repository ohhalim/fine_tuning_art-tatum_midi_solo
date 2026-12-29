"""The studio page's server, on this computer only (docs/STUDIO.md): http://127.0.0.1:8377

  server.py [port]

It starts the sound program (host.swift: Serum and the MIDI wiring), starts and stops live_solo.py through play.sh, keeps sounds,
dropped MIDI files and models under <two_hand>/studio, and runs train.py. dj.py is the page for the drop of a track. Standard library only.

Any page open in the browser can send requests to a local port. So requests must name this address as their host, and those that do
something must carry the header X-Studio, which a foreign page cannot add without asking this server first; it never agrees.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import dj

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))
import live_solo  # noqa: E402
ROOT = os.environ.get("STUDIO_ROOT", "/Users/ohhalim/git_box/two_hand")
BOX, LOCK = f"{ROOT}/studio", os.environ.get("GPU_LOCK", "/Users/ohhalim/git_box/.gpu_lock")
SESSIONS = os.environ.get("STUDIO_SESSIONS", "/Users/ohhalim/git_box/live_solo_sessions")
PY = sys.executable
SERUM = "/Library/Audio/Plug-Ins/Components/Serum.component"
FACTORY = "/Library/Audio/Presets/Xfer Records/Serum Presets/Presets"
FONT = os.path.expanduser("~/.local/share/soundfonts/generaluser-gs/v1.471.sf2")
INSTRUMENTS = {"serum": ("세럼", SERUM, 0), "epiano": ("일렉트릭 피아노", FONT, 4), "piano": ("피아노", FONT, 0), "guitar": ("재즈 기타", FONT, 26),
               "vibes": ("비브라폰", FONT, 11), "organ": ("오르간", FONT, 16), "strings": ("스트링", FONT, 48)}
FIRST = {"solo": "serum", "left": "epiano"}
READY, LONGEST, MOST = "준비 완료", 240, 20_000_000       # play.sh's word when it can be played; minutes of one session; bytes of a dropped file


def read(path, other=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return other


SAVING = threading.Lock()


def save(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with SAVING:                                             # a dragged slider sends the next value before this one is written
        with open(path + ".part", "w") as f:
            json.dump(x, f, ensure_ascii=False, indent=1)
        os.replace(path + ".part", path)


class Wrong(Exception):
    """What the page shows the player."""


def clean(name, what="이름"):
    """A name that is safe as a file name."""
    name = re.sub(r"[/\\:\x00-\x1f]", " ", unicodedata.normalize("NFC", str(name))).strip(" .")[:60]
    if not name:
        raise Wrong(f"{what}을 적어 주세요.")
    return name


def tree(pid):
    out = [pid]
    for c in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split():
        out += tree(int(c))
    return out


def running(pid):
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


class Paused:
    """The programs of one tree, stopped until `go`. Those already stopped by somebody else are left alone."""

    def __init__(self, pid):
        self.pids = []
        for _ in range(2):                                   # twice: children born meanwhile
            for q in tree(pid):
                if running(q)[:1] not in ("", "T"):
                    with contextlib.suppress(OSError):
                        os.kill(q, signal.SIGSTOP)
                        self.pids.append(q)
        self.guard = None
        if self.pids:                                        # lets them go on when this program is gone, however it ended
            self.guard = subprocess.Popen(["/bin/bash", "-c", 'trap "" INT TERM HUP; while kill -0 $1 2>/dev/null; do sleep 1; done; shift; kill -CONT "$@"', "_", str(os.getpid()), *map(str, self.pids)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def go(self):
        for q in self.pids:
            with contextlib.suppress(OSError):
                os.kill(q, signal.SIGCONT)
        self.pids = []
        if self.guard:
            self.guard.kill()
            self.guard.wait()
            self.guard = None


def hold_gpu(pid, what):
    """Keeps the GPU lock of gpu.sh for a process while it lives, so that no experiment of the night begins beside it."""
    owner = f"{LOCK}/owner"
    while running(pid):
        with contextlib.suppress(FileExistsError):
            os.mkdir(LOCK)
            with open(owner, "w") as f:
                f.write(f"pid {pid} {what} {time.strftime('%m-%d %H:%M:%S')}\n")
            break
        who = read_text(owner) or ""
        m = re.match(r"pid (\d+) ", who)
        if m and not running(int(m[1])):                     # its owner is gone: aside first and looked at again, as gpu.sh does
            aside = f"{LOCK}.stale.{os.getpid()}"
            with contextlib.suppress(OSError):
                os.rename(LOCK, aside)
                if read_text(f"{aside}/owner") == who:
                    os.remove(f"{aside}/owner")
                    os.rmdir(aside)
                else:
                    os.rename(aside, LOCK)
            continue
        time.sleep(1)
    while running(pid):
        time.sleep(1)
    if (read_text(owner) or "").startswith(f"pid {pid} "):
        os.remove(owner)
        os.rmdir(LOCK)


class Listeners:
    """Pages waiting for events."""

    def __init__(self):
        self.all, self.lock = [], threading.Lock()

    def add(self):
        q = queue.Queue(2000)
        with self.lock:
            self.all.append(q)
        return q

    def drop(self, q):
        with self.lock:
            self.all.remove(q)

    def tell(self, **x):
        with self.lock:
            for q in self.all:
                with contextlib.suppress(queue.Full):
                    q.put_nowait(x)


def able(check):
    """What train.check found, for the list of models: "blocks_user 불합격: 선율, 화성 {...}" -> "능력 미달: 선율, 화성"."""
    if not check:
        return "능력 확인 전"
    low = re.search(r"불합격: (.*?) \{", check)
    return f"능력 미달: {low[1]}" if low else "능력 합격"


class Host:
    """host.swift in its own process."""

    def __init__(self, tell):
        self.tell, self.p, self.n, self.lock = tell, None, 0, threading.Lock()
        self.answers, self.keyboards = {}, {"names": [], "chosen": ""}
        self.played = 0.0                                                # when the left hand was heard last

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def start(self):
        self.p = subprocess.Popen([os.environ.get("STUDIO_HOST", f"{BOX}/bin/host")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self.listen, args=(self.p,), daemon=True).start()

    def listen(self, p):
        for line in p.stdout:
            try:
                x = json.loads(line)
            except ValueError:
                continue
            if "id" in x:
                box = self.answers.pop(x["id"], None)
                if box:
                    box.put(x)
            elif x.get("event") == "note" and x.get("part") == "left":
                self.played = time.monotonic()
                self.tell(**x)
            elif x.get("event") == "keyboards":
                self.keyboards = {"names": x["names"], "chosen": x["chosen"]}
                self.tell(**x)
            else:
                self.tell(**x)
        for n in list(self.answers):                                     # nobody will answer these any more
            box = self.answers.pop(n, None)
            if box:
                box.put({"ok": False, "error": "소리 프로그램이 멈췄습니다."})
        self.tell(event="host", alive=False)

    def send(self, **x):
        """No answer wanted: keys."""
        if not self.alive():
            raise Wrong("소리 프로그램이 꺼져 있습니다. '소리 다시 켜기'를 누르세요.")
        with self.lock:
            self.p.stdin.write(json.dumps(x) + "\n")

    def ask(self, wait=20, **x):
        box = queue.Queue(1)
        with self.lock:
            self.n += 1
            n = self.n
            self.answers[n] = box
        self.send(id=n, **x)
        try:
            a = box.get(timeout=wait)
        except queue.Empty:
            self.answers.pop(n, None)
            raise Wrong("소리 프로그램이 답하지 않습니다.") from None
        if not a["ok"]:
            raise Wrong(a["error"])
        return a

    def close(self):
        if self.alive():
            with contextlib.suppress(OSError):
                self.p.stdin.close()
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                self.p.kill()


class Studio:
    def __init__(self):
        for d in ("sounds", "models", "uploads"):
            os.makedirs(f"{BOX}/{d}", exist_ok=True)
        self.pages, self.lock = Listeners(), threading.RLock()
        self.host = Host(self.pages.tell)
        self.set = {"solo": FIRST["solo"], "left": FIRST["left"], "volume": {"solo": 0.8, "left": 0.7}, "sound": {}, "keyboard": "auto", "model": "", **read(f"{BOX}/settings.json", {})}
        self.whole, self.problem = set(), ""      # whole: parts whose sound is the player's, not the one a new instrument begins with
        self.play, self.state, self.said, self.likes, self.down = None, "off", [], 0, set()
        self.along = {}                               # tempo and split of the performance, for a page that is opened during it
        self.stopping, self.lonely = False, 0          # stopping: the player ended it; lonely: since when no page is open
        self.job, self.training, self.waiting, self.held = None, {}, [], []           # waiting: what is paused for the training or by a performance
        self.dj = dj.Desk(self, sys.modules[__name__])

    def keep(self):
        save(f"{BOX}/settings.json", self.set)

    # ---------- sound

    def sound(self):
        """Starts the sound program with the instruments and sounds of last time."""
        if self.host.alive():
            return
        if self.state != "off":
            self.end()                                                   # live_solo.py listens to a port that went with the old one
        self.host.start()
        self.whole, lost = set(), []
        for part in ("left", "solo"):
            try:
                self.instrument(part, self.set[part], quiet=True)
            except Wrong as e:                                           # the other hand still sounds
                lost.append(f"{INSTRUMENTS[self.set[part]][0]}: {e}")
            self.host.ask(cmd="volume", part=part, value=self.set["volume"][part])
        self.host.ask(cmd="keyboard", name=self.set["keyboard"])
        self.host.ask(cmd="live", on=self.state == "on")
        self.problem = "소리를 켜지 못했습니다. " + " ".join(lost) if lost else ""      # look_at tells a page that opens later
        self.pages.tell(event="host", alive=True)
        if lost:
            self.pages.tell(event="error", text=self.problem)

    def instrument(self, part, kind, quiet=False):
        if part not in FIRST or kind not in INSTRUMENTS:
            raise Wrong("없는 악기입니다.")
        if not quiet:
            self.remember()
        _, path, program = INSTRUMENTS[kind]
        self.whole.discard(part)
        self.host.ask(cmd="load", part=part, path=path, program=program)
        self.set[part] = kind
        if not quiet:
            self.problem = ""                                            # it was about the sound that has just been replaced
        last = f"{BOX}/last_{part}.fxp"
        if kind == "serum" and os.path.exists(last):
            with contextlib.suppress(Wrong):
                self.host.ask(cmd="sound", part=part, path=last)
                self.whole.add(part)
        else:
            self.whole.add(part)
        self.keep()

    def remember(self):
        """The sounds as they are now, for the next start: the player may have turned knobs in Serum's own window."""
        for part in FIRST:
            if self.set[part] == "serum" and part in self.whole and self.host.alive():
                with contextlib.suppress(Wrong):
                    self.host.ask(cmd="save", part=part, path=f"{BOX}/last_{part}.fxp", name="", wait=5)

    def sounds(self):
        out = [{"id": f"mine:{f[:-4]}", "name": f[:-4], "group": "내 소리"} for f in sorted(os.listdir(f"{BOX}/sounds")) if f.endswith(".fxp")]
        for d, _, files in sorted(os.walk(FACTORY)):
            group = os.path.relpath(d, FACTORY)
            out += [{"id": f"factory:{group}/{f[:-4]}", "name": f[:-4], "group": "세럼 " + group} for f in sorted(files) if f.endswith(".fxp") and not f.startswith(".")]
        return out

    def sound_path(self, id):
        kind, _, name = str(id).partition(":")
        root = {"mine": f"{BOX}/sounds", "factory": FACTORY}.get(kind)
        path = os.path.realpath(f"{root}/{name}.fxp") if root else ""
        if not root or not path.startswith(os.path.realpath(root) + os.sep) or not os.path.isfile(path):
            raise Wrong("없는 소리입니다.")
        return path

    def load_sound(self, part, id):
        self.host.ask(cmd="sound", part=part, path=self.sound_path(id))
        self.whole.add(part)
        self.set["sound"][part] = id
        self.keep()

    def save_sound(self, part, name):
        name = clean(name, "소리 이름")
        if os.path.exists(f"{BOX}/sounds/{name}.fxp"):
            raise Wrong("같은 이름의 소리가 있습니다. 다른 이름을 적어 주세요.")
        self.host.ask(cmd="save", part=part, path=f"{BOX}/sounds/{name}.fxp", name=name)
        self.set["sound"][part] = f"mine:{name}"
        self.keep()
        return {"id": f"mine:{name}"}

    # ---------- playing

    def keys(self, keys):
        """Keys from the page: [1 or 0, pitch, velocity], or [2, value, 0] for the pedal."""
        for on, pitch, _ in keys:
            if on == 1:
                self.down.add(pitch)
            elif on == 0:
                self.down.discard(pitch)
        self.host.send(cmd="keys", keys=keys)

    def left_alone(self):
        """The last page is gone: what it held down must not sound on."""
        if not self.pages.all and self.down:
            with contextlib.suppress(Wrong, OSError):
                self.keys([[0, p, 0] for p in sorted(self.down)] + [[2, 0, 0]])

    def models(self):
        with open(f"{ROOT}/best.txt") as f:
            best = f.read().strip()
        out = [{"id": "", "name": "기본 모델", "path": best, "note": "피아니스트 여러 명에게 배운 모델"}]
        try:
            with open(f"{ROOT}/new.txt") as f:
                new = f.read().strip()
            # one that was written down before the last change of the default is no candidate for the next
            if new != best and os.path.exists(new) and os.path.getmtime(f"{ROOT}/new.txt") > os.path.getmtime(f"{ROOT}/best.txt"):
                out.append({"id": "new", "name": "새 모델 (시험 중)", "path": new, "note": "다음 기본 모델 후보"})
        except OSError:
            pass
        for d in sorted(os.listdir(f"{BOX}/models")):
            x = read(f"{BOX}/models/{d}/model.json")
            if x and os.path.exists(f"{BOX}/models/{d}/merged.safetensors"):
                out.append({"id": d, "name": x["name"], "path": f"{BOX}/models/{d}/merged.safetensors", "check": x.get("check"),
                            "note": ", ".join(x["artists"] + ([f"MIDI {len(x['files'])}개"] if x["files"] else []) + [able(x.get("check"))])})
        return out

    def begin(self, model, bpm=None, split=None):
        """`bpm`: a record of that tempo plays along, see beat.py. `split`: from this pitch on the keys are the player's own solo."""
        if split and not 36 <= int(split) <= 96:
            raise Wrong("내 솔로 자리를 다시 골라 주세요.")
        if bpm and not 60 <= float(bpm) <= 200:
            raise Wrong("곡의 빠르기는 60에서 200 사이여야 합니다.")
        with self.lock:
            if self.state != "off":
                raise Wrong("이미 연주 중입니다.")
            m = next((m for m in self.models() if m["id"] == model), None)
            if not m:
                raise Wrong("없는 모델입니다.")
            self.sound()
            if self.job and self.job.poll() is None:                     # both on one GPU would make the answers late
                self.waiting.append(Paused(self.job.pid))
                self.pages.tell(event="training", **self.training, paused=True)
            if self.dj.solo_job():
                self.waiting.append(Paused(self.dj.solo_job().pid))
                self.dj.rest(True)
            self.said, self.likes, self.set["model"], self.state, self.stopping, self.along = [], 0, model, "loading", False, {"bpm": bpm, "split": split}
            self.keep()
            self.play = subprocess.Popen(["/bin/bash", os.environ.get("STUDIO_PLAY", f"{ROOT}/play.sh"), "web", str(LONGEST)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
                                         env={**os.environ, "MODEL": m["path"], "CODE_DIR": os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(HERE))),
                                              "BPM": f"{float(bpm):g}" if bpm else "", "SPLIT": str(int(split)) if split else ""})
            threading.Thread(target=self.follow, args=(self.play,), daemon=True).start()
        self.pages.tell(event="play", state="loading")

    def follow(self, p):
        for line in p.stdout:
            line = line.rstrip()
            if not line or "FL Studio" in line:
                continue                                                 # what play.sh says to somebody who plays through FL Studio
            self.said = (self.said + [line])[-60:]
            self.pages.tell(event="say", text=line)
            if READY in line:
                with contextlib.suppress(Wrong):
                    self.host.ask(cmd="live", on=True)
                self.state = "on"
                self.pages.tell(event="play", state="on")
        p.wait()
        with contextlib.suppress(Wrong):
            self.host.ask(cmd="live", on=False)
        with self.lock:                                                  # `learn` and `begin` look at the state and add to `waiting` under it
            self.state = "off"
            while self.waiting:
                self.waiting.pop().go()
        # one that ended by itself has said why on its last lines
        why = "" if self.stopping else next((x for x in reversed(self.said) if not x.startswith("notes ")), "")
        self.pages.tell(event="play", state="off", why=why, problem=bool(p.returncode), liked=self.liked(), soloed=self.soloed())
        job = self.dj.solo_job()
        if job:
            self.dj.rest(False)
        elif self.job and self.job.poll() is None:
            job = self.job
            self.pages.tell(event="training", **self.training)
        if job:
            time.sleep(2.5)                                              # play.sh lets go within a second what it had stopped
            with self.lock:
                if self.state == "off" and job.poll() is None:
                    self.night()

    def end(self):
        p = self.play
        if p and p.poll() is None:
            self.stopping = True
            p.send_signal(signal.SIGINT)                                 # play.sh has become the Python program: as Ctrl+C
            try:
                p.wait(12)
            except subprocess.TimeoutExpired:
                p.kill()                                                 # it is saved at each mark, so little is lost

    def like(self):
        if self.state != "on":
            raise Wrong("연주 중에만 표시할 수 있습니다.")
        self.play.stdin.write("\n")
        self.play.stdin.flush()
        self.likes += 1
        return {"likes": self.likes}

    # ---------- learning

    def uploads(self):
        return read(f"{BOX}/uploads/index.json", {})

    def upload(self, name, data, more=False):
        """`more`: others follow, and `look` is asked for after the last."""
        stem, end = os.path.splitext(unicodedata.normalize("NFC", os.path.basename(name)))
        name = clean(stem[-56:], "파일 이름") + end                  # the end of a name says which hand it is
        if not name.lower().endswith((".mid", ".midi")) or data[:4] != b"MThd":
            raise Wrong(f"{name}: MIDI 파일(.mid)이 아닙니다.")
        path = f"{BOX}/uploads/{name}"
        if os.path.exists(path):
            with open(path, "rb") as f:
                if f.read() != data:
                    raise Wrong(f"{name}: 같은 이름의 다른 파일이 있습니다. 이름을 바꿔 넣어 주세요.")
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
        return self.uploads() if more else self.look()

    def look(self):
        """Reads all dropped files together: a left and a right hand in two files belong to one recording."""
        files = [f"{BOX}/uploads/{f}" for f in sorted(os.listdir(f"{BOX}/uploads")) if f.lower().endswith((".mid", ".midi"))]
        got = []
        if files:
            r = subprocess.run([PY, "-W", "ignore", f"{HERE}/train.py", "look", *files], capture_output=True, text=True)
            try:
                got = json.loads(r.stdout.strip().splitlines()[-1])["files"]
            except (IndexError, ValueError, KeyError):
                raise Wrong("MIDI 파일을 읽지 못했습니다.") from None
        x = {"files": [os.path.basename(f) for f in files], "recordings": got}
        save(f"{BOX}/uploads/index.json", x)
        return x

    def forget(self, name):
        """A dropped file goes to the Trash, not away."""
        path = f"{BOX}/uploads/{os.path.basename(name)}"
        if os.path.isfile(path):
            os.replace(path, os.path.expanduser(f"~/.Trash/{time.strftime('%H%M%S')} {os.path.basename(name)}"))
        return self.look()

    def night(self):
        """An experiment that holds the GPU waits for the training."""
        m = re.match(r"pid (\d+) (\S+)", (read_text(f"{LOCK}/owner") or ""))
        if m and m[2] not in ("play", "studio") and running(int(m[1])):
            self.held.append(Paused(int(m[1])))

    def morning(self):
        """The training or the solos are done. Under `lock`."""
        if self.state == "off":
            while self.held:
                self.held.pop().go()
        else:                                                            # not beside a performance: `follow` lets it go
            self.waiting, self.held = self.waiting + self.held, []

    def liked(self):
        """How many solos of all performances were marked as liked."""
        out = 0
        for f in sorted(os.listdir(SESSIONS)) if os.path.isdir(SESSIONS) else []:
            if f.endswith(".json"):
                out += len((read(f"{SESSIONS}/{f}", {}) or {}).get("marks", []))
        return out

    def soloed(self):
        """Minutes of the player's own solos, with a split between the model's and the player's keys, that are long enough to learn from."""
        out = 0
        for f, d in live_solo.sessions(SESSIONS):
            with contextlib.suppress(KeyError, TypeError, IndexError, ValueError):
                out += sum(x[-1][0] - x[0][0] for x in live_solo.turns(d)) / d.get("pace", 1)          # as long as it took to play
        return round(out / 60000, 1)

    def learn(self, name, artists, use_files, use_liked=False, use_solos=False):
        with self.lock:
            if self.job and self.job.poll() is None:
                raise Wrong("이미 학습 중입니다.")
            if self.dj.solo_job():
                raise Wrong("디제잉 화면에서 솔로를 만드는 중입니다. 끝난 뒤에 시작해 주세요.")
            name = clean(name, "모델 이름")
            known = {a["name"] for a in read(f"{BOX}/artists.json", [])}
            if not set(artists) <= known:
                raise Wrong("자료에 없는 피아니스트입니다.")
            files = [f"{BOX}/uploads/{f}" for f in self.uploads().get("files", [])] if use_files else []
            if use_solos and not artists and not files:                  # TWO_HAND_OVERFIT.md, 145
                raise Wrong("번갈아 친 짧은 솔로만으로는 본인 쪽으로 옮겨지는 것이 확인되지 않았습니다. 내 녹음 MIDI나 피아니스트를 함께 골라 주세요.")
            if not artists and not files and not use_liked:
                raise Wrong("피아니스트를 고르거나 MIDI 파일을 넣어 주세요.")
            folder = f"{BOX}/models/" + re.sub(r"[\s*?\[\]]+", "_", name)       # no spaces: a line of the check's job list is split at them; no patterns for the shell
            if os.path.exists(f"{folder}/model.json"):
                raise Wrong("같은 이름의 모델이 있습니다. 다른 이름을 적어 주세요.")
            with open(f"{ROOT}/best.txt") as f:
                start = f.read().strip()
            save(f"{folder}/job.json", {"name": name, "folder": folder, "artists": artists, "files": files, "liked": SESSIONS if use_liked else "", "solos": SESSIONS if use_solos else "", "start": start})
            self.night()
            self.training = {"name": name, "step": "시작", "part": 0.0, "since": time.time(), "log": []}
            self.job = subprocess.Popen([PY, "-u", "-W", "ignore", f"{HERE}/train.py", f"{folder}/job.json"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, start_new_session=True)
            if self.state != "off":
                self.waiting.append(Paused(self.job.pid))
            threading.Thread(target=self.watch, args=(self.job,), daemon=True).start()
            threading.Thread(target=hold_gpu, args=(self.job.pid, "studio"), daemon=True).start()
        self.pages.tell(event="training", **self.training)

    def watch(self, p):
        errors = []
        threading.Thread(target=lambda: errors.extend(p.stderr), daemon=True).start()
        for line in p.stdout:
            with contextlib.suppress(ValueError):
                x = json.loads(line)
                if "info" in x or "warn" in x:
                    self.training["log"].append(x.get("info") or x["warn"])
                self.training.update({k: v for k, v in x.items() if k in ("step", "part", "done", "check")})
                self.pages.tell(event="training", **self.training)
        code = p.wait()
        with self.lock:
            self.morning()
        if code:
            time.sleep(0.2)
            said = [x.strip() for x in errors if x.strip()]
            self.training.update(step="멈춤", failed=self.training.get("stopped") or (said[-1] if said else "이유를 알 수 없습니다."))
        self.pages.tell(event="training", **self.training)
        self.pages.tell(event="models")

    def halt(self):
        if self.job and self.job.poll() is None:
            self.training["stopped"] = "직접 멈췄습니다."
            for x in self.waiting:
                x.go()
            for q in reversed(tree(self.job.pid)):
                with contextlib.suppress(OSError):
                    os.kill(q, signal.SIGTERM)

    # ---------- the whole

    def look_at(self):
        return {"state": self.state, **self.along, "host": self.host.alive(), "keyboards": self.host.keyboards, "set": self.set, "models": [{k: v for k, v in m.items() if k != "path"} for m in self.models()],
                "instruments": [{"id": k, "name": v[0]} for k, v in INSTRUMENTS.items()], "training": {**self.training, "paused": self.state != "off" and self.job is not None and self.job.poll() is None}, "uploads": self.uploads(), "said": self.said[-6:], "likes": self.likes, "liked": self.liked(), "soloed": self.soloed(), "problem": self.problem}

    def close(self):
        self.end()
        self.halt()
        self.dj.halt()
        self.remember()
        self.host.close()
        for x in self.waiting + self.held:
            x.go()
        for job in (self.job, self.dj.job):
            if job and (read_text(f"{LOCK}/owner") or "").startswith(f"pid {job.pid} "):            # the thread that holds it ends with this program
                with contextlib.suppress(OSError):
                    os.remove(f"{LOCK}/owner")
                    os.rmdir(LOCK)


def read_text(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


PAGES = {"/": "index.html", "/dj": "dj.html"}
HOST_WORDS = {"window": ("part", "open"), "set": ("part", "name", "value"), "values": ("part", "names"), "volume": ("part", "value"), "levels": (), "quiet": (), "hear": ("part", "keys")}


class Handler(BaseHTTPRequestHandler):
    protocol_version, studio, names = "HTTP/1.1", None, ()
    disable_nagle_algorithm = True

    def log_message(self, *_):
        pass

    def answer(self, x, code=200, kind="application/json"):
        body = x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")                  # no other page may put this one under its own buttons
        self.end_headers()
        self.wfile.write(body)

    def mine(self):
        """Asked for under this address, not under a name that somebody has pointed here."""
        if self.headers.get("Host") in self.names:
            return True
        self.close_connection = True
        self.answer({"error": "이 컴퓨터에서만 쓸 수 있습니다."}, 403)
        return False

    def do_GET(self):
        if not self.mine():
            return
        s, u = self.studio, urlparse(self.path)
        try:
            if u.path in PAGES:
                with open(f"{HERE}/{PAGES[u.path]}", "rb") as f:
                    self.answer(f.read(), kind="text/html")
            elif u.path == "/api/state":
                self.answer(s.look_at())
            elif u.path == "/api/sounds":
                self.answer(s.sounds())
            elif u.path == "/api/artists":
                self.answer(read(f"{BOX}/artists.json", []))
            elif u.path == "/api/events":
                self.events(s.pages)
            elif u.path == "/api/dj" or u.path.startswith("/api/dj/"):
                s.dj.get(self, u)
            else:
                self.answer({"error": "없는 주소"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def events(self, pages):
        q = pages.add()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                try:
                    x = [q.get(timeout=10)]
                    while not q.empty() and len(x) < 100:
                        x.append(q.get_nowait())
                    self.wfile.write(("data: " + json.dumps(x, ensure_ascii=False) + "\n\n").encode())
                except queue.Empty:
                    self.wfile.write(b": still here\n\n")
                self.wfile.flush()
        finally:
            pages.drop(q)
            self.studio.left_alone()
            self.close_connection = True

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not self.mine():
            return
        if self.headers.get("X-Studio") != "1" or n > MOST:
            self.close_connection = True
            return self.answer({"error": "받을 수 없는 요청입니다."}, 403)
        body, u = self.rfile.read(n), urlparse(self.path)
        s, what = self.studio, u.path.removeprefix("/api/")
        try:
            if what == "upload":
                return self.answer(s.upload(unquote(parse_qs(u.query).get("name", [""])[0]), body, "more" in parse_qs(u.query)))
            x = json.loads(body or b"{}")
            if what == "keys":
                s.keys([[int(a), int(b), int(c)] for a, b, c in x["keys"]])
                out = {}
            elif what == "host" and x.get("cmd") in HOST_WORDS:
                words = {k: x[k] for k in HOST_WORDS[x["cmd"]] if k in x}
                if x["cmd"] == "hear":
                    s.host.send(cmd="hear", **words)
                    out = {}
                else:
                    out = s.host.ask(cmd=x["cmd"], **words)
                if x["cmd"] == "volume":
                    s.set["volume"][x["part"]] = x["value"]
                    s.keep()
            elif what == "keyboard":
                s.set["keyboard"] = str(x["name"])
                s.keep()
                out = s.host.ask(cmd="keyboard", name=s.set["keyboard"])
            elif what.startswith("dj/"):
                out = s.dj.post(what[3:], x)
            else:
                do = {"sound/start": lambda: s.sound(), "instrument": lambda: s.instrument(x["part"], x["kind"]), "sound/load": lambda: s.load_sound(x["part"], x["id"]),
                      "sound/save": lambda: s.save_sound(x["part"], x["name"]), "play": lambda: s.begin(x.get("model", ""), x.get("bpm"), x.get("split")), "stop": lambda: s.end(), "like": lambda: s.like(),
                      "learn": lambda: s.learn(x["name"], list(x["artists"]), bool(x["files"]), bool(x.get("liked")), bool(x.get("solos"))), "learn/stop": lambda: s.halt(), "look": s.look, "forget": lambda: s.forget(x["name"]),
                      "quit": lambda: threading.Thread(target=self.server.shutdown).start()}.get(what)
                if not do:
                    return self.answer({"error": "없는 주소"}, 404)
                out = do() or {}
            self.answer(out)
        except Wrong as e:
            self.answer({"error": str(e)}, 400)
        except (KeyError, TypeError, ValueError) as e:
            self.answer({"error": f"잘못된 요청: {e!r}"}, 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except OSError as e:
            self.answer({"error": str(e)}, 500)


class Server(ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):               # an audio element drops its connection at every jump
            super().handle_error(request, client_address)


def main(port=8377):
    port = int(port)
    studio = Studio()
    Handler.studio, Handler.names = studio, (f"127.0.0.1:{port}", f"localhost:{port}")
    server = Server(("127.0.0.1", port), Handler)
    atexit.register(studio.close)
    signal.signal(signal.SIGINT, signal.default_int_handler)              # started in the background it would be ignored, here and in live_solo.py
    for x in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(x, lambda *_: threading.Thread(target=server.shutdown).start())

    def warm():
        try:
            studio.sound()
        except (Wrong, OSError) as e:
            studio.pages.tell(event="error", text=f"소리를 켜지 못했습니다: {e}")
    threading.Thread(target=warm, daemon=True).start()

    def often():
        while True:
            time.sleep(20)
            studio.remember()
            studio.lonely = studio.lonely + 1 if studio.state == "on" and not studio.pages.all and time.monotonic() - studio.host.played > 60 else 0
            if studio.lonely >= 6:                                       # two minutes without a page: nobody plays, and the GPU is kept busy
                studio.end()
    threading.Thread(target=often, daemon=True).start()
    print(f"준비됐습니다: http://127.0.0.1:{port}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    print("끝냅니다.", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
