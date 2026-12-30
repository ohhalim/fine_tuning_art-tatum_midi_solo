"""The studio's page for a solo at the drop of a track (dj.html): runs scripts/dj/make.py, one thing at a time, and shows what it made.
docs/STUDIO.md

What was made lies under <DJ_BOX>/out, a folder for each time. The page never sends a path: a track is known by a number made from its
path, a solo by its folder and its rank. Standard library only.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from urllib.parse import parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(os.path.dirname(HERE), "dj"))
from chords import line, named  # noqa: E402
from choose import dense  # noqa: E402
from like import ready  # noqa: E402
from sounds import SOUNDS  # noqa: E402

SOUND = f"factory:{next(iter(SOUNDS))}"
MANY, HEARD = 32, 6                                          # solos made for a place; those that become sound without being asked for
KINDS = {"heard": "듣기 {k}.wav", "track": "{name} [솔로 {k}{sound}].wav", "sampler": "{name} [솔로 {k}{sound}] (샘플러).wav", "midi": "{name} [솔로 {k}].mid"}      # as make.py names them
SAYS = {"rate": ("음이 너무 적음", "음이 너무 많음"), "inside": "코드와 안 어울리는 음이 많음", "goal": "길게 머무는 음이 코드와 안 맞음", "loop": "같은 모양 되풀이가 많음", "again": "한 음형을 이어서 되풀이함",
        "same": "같은 음 되풀이가 많음", "leap": "크게 뛰는 곳이 많음", "hole": "중간이 오래 비어 있음", "kinds": "쓰는 음의 종류가 적음"}        # the limits of choose.py


def number(path):
    return hashlib.sha1(path.encode()).hexdigest()[:12]


def says(take):
    """Why a solo did not pass, in words."""
    x = take["numbers"]
    if "rate" not in x:
        return ["음이 거의 없음"]
    return [w if isinstance(w, str) else w[x["rate"] > 5] for w in (SAYS.get(k, "기준 하나를 못 지킴") for k in take["failed"])]


def span(text, size):
    """(first, last) byte that a Range header asks for; None for all of it, False when there is nothing there."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (text or "").strip())
    if not m or m[0] == "bytes=-":
        return None
    if not m[1]:
        a, b = max(0, size - int(m[2])), size - 1
    else:
        a, b = int(m[1]), min(size - 1, int(m[2] or size))
    return (a, b) if a <= b else False


class Desk:
    """`home`: the module of the server. It is the main program, so importing it here would make a second one."""

    def __init__(self, studio, home):
        self.studio, self.home, self.pages = studio, home, home.Listeners()
        self.box = os.environ.get("DJ_BOX", f"{home.ROOT}/dj")
        self.out = f"{self.box}/out"
        self.make = os.environ.get("DJ_MAKE", os.path.join(os.path.dirname(HERE), "dj", "make.py"))
        self.job, self.now, self.stopped = None, {}, False
        self.songs, self.read_at, self.reading = {}, 0, threading.Lock()
        self.shapes, self.known, self.used = {}, {}, {}          # tracks analysed, the heads of plans, and the tracks of plans, since the start

    # ---------- one thing at a time

    def command(self, *args):
        return [self.home.PY, "-u", "-W", "ignore", self.make, *map(str, args), "--json"]

    def env(self):
        return {**os.environ, "DJ_BOX": self.box, "STUDIO_HOST": os.environ.get("STUDIO_HOST", f"{self.home.BOX}/bin/host")}

    def solo_job(self):
        """The process that makes solos: the only one here that uses the GPU."""
        return self.job if self.now.get("going") and self.now["what"] == "solo" else None

    def tell(self):
        self.pages.tell(event="dj", **self.now)

    def rest(self, on):
        """A performance has begun or ended beside the solos: the server has stopped them or let them go on."""
        self.now["paused"] = on
        self.tell()

    def run(self, what, args, then, **about):
        """Starts make.py. `then` gets what it says at the end, and gives what is to be done next, or None."""
        s, gpu = self.studio, what == "solo"
        with s.lock:
            if self.now.get("going"):
                raise self.home.Wrong("지금 하는 일이 끝난 뒤에 다시 눌러 주세요.")
            if gpu and s.state != "off":
                raise self.home.Wrong("연주 중에는 솔로를 만들 수 없습니다. 연주를 끝낸 뒤에 눌러 주세요.")
            if gpu and s.job and s.job.poll() is None:
                raise self.home.Wrong("개인화 학습 중에는 솔로를 만들 수 없습니다. 학습이 끝난 뒤에 눌러 주세요.")
            self.stopped = False
            self.job = subprocess.Popen(self.command(what, *args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True, env=self.env())
            self.now = {"what": what, "going": True, "step": "", "part": None, "paused": False, "failed": "", **about}
            if gpu:
                s.night()
                threading.Thread(target=self.home.hold_gpu, args=(self.job.pid, "studio"), daemon=True).start()
            self.tell()
            threading.Thread(target=self.watch, args=(self.job, what, then), daemon=True).start()

    def watch(self, p, what, then):
        errors, got, wrong, ours, after = [], None, "", False, None
        t = threading.Thread(target=lambda: errors.extend(p.stderr), daemon=True)
        t.start()
        for line in p.stdout:
            with contextlib.suppress(ValueError, AttributeError):
                x = json.loads(line)
                got, wrong, ours = x.get("done", got), x.get("error", wrong), x.get("ours", ours)
                if "step" in x:
                    self.now.update(step=x["step"], part=x.get("part"))
                    self.tell()
        code = p.wait()
        t.join(2)
        if self.stopped:
            failed = "멈췄습니다."
        elif code or got is None:
            failed = wrong if ours else self.reason(what, wrong, errors)
        else:
            failed = ""
            try:
                after = then(got)
            except (OSError, KeyError, TypeError, ValueError, self.home.Wrong) as e:
                failed = self.reason(what, "", [repr(e)])
        if failed and what == "solo":
            shutil.rmtree(f"{self.out}/.new", ignore_errors=True)
        for x in glob.glob(f"{glob.escape(self.out)}/*/*.wav.new") if failed else ():             # what mix.write had not finished: up to 100 MB
            with contextlib.suppress(OSError):
                os.remove(x)
        with self.studio.lock:
            if what == "solo":
                self.studio.morning()
            self.now.update(going=False, failed=failed, stopped=self.stopped, paused=False)
            self.tell()
            if after:                                            # under the lock, so that nothing else comes between
                with contextlib.suppress(self.home.Wrong, OSError):
                    after()

    def reason(self, what, wrong, errors):
        """What make.py says to a person is shown (`ours`); this is for the rest, which goes to a file."""
        with contextlib.suppress(OSError):
            os.makedirs(self.box, exist_ok=True)
            with open(f"{self.box}/error.txt", "w") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {what}: {wrong}\n{''.join(errors)}")
        return {"show": "곡을 분석하지 못했습니다.", "solo": "솔로를 만들지 못했습니다.", "hear": "소리를 만들지 못했습니다.", "mix": "곡 파일을 만들지 못했습니다."}[what] + " 다시 해 보세요."

    def halt(self):
        if not self.now.get("going"):
            return
        self.stopped = True
        for x in self.studio.waiting:                            # a stopped process does not hear that it should end; the training rests on
            if self.job.pid in x.pids:
                x.go()
        for q in reversed(self.home.tree(self.job.pid)):
            with contextlib.suppress(OSError):
                os.kill(q, signal.SIGTERM)

    # ---------- tracks

    def tracks(self, again=False):
        with self.reading:                                       # reading the files of rekordbox takes some seconds
            if again or not self.songs or time.time() - self.read_at > 600:
                r = subprocess.run(self.command("list"), capture_output=True, text=True, env=self.env())
                try:
                    got = json.loads(r.stdout.strip().splitlines()[-1])
                except (IndexError, ValueError):
                    got = {}
                if "done" not in got:
                    self.reason("show", "", [r.stdout, r.stderr])
                    raise self.home.Wrong(got["error"] if got.get("ours") else "rekordbox의 곡 목록을 읽지 못했습니다.")
                self.songs, self.read_at = {number(x["file"]): x for x in got["done"]}, time.time()
                self.shapes.clear()                              # a beat grid may have been mended in rekordbox
        made = {x["track"] for x in self.plans()}
        return [{"id": k, "name": unicodedata.normalize("NFC", x["name"]), "bpm": x["bpm"], "made": k in made} for k, x in self.songs.items()]

    def file(self, id):
        if id not in self.songs and id not in self.used:
            self.tracks()
        if id not in self.songs and id not in self.used:
            raise self.home.Wrong("rekordbox에 없는 곡입니다. 목록을 새로 읽어 보세요.")
        return self.songs[id]["file"] if id in self.songs else self.used[id]

    def show(self, id):
        """{"track": its shape} when it is known, else {} and the answer comes later."""
        if id in self.shapes:
            return {"track": self.shapes[id]}
        if not (self.now.get("going") and self.now["what"] == "show" and self.now["track"] == id):
            def then(x):
                self.shapes[id] = {"id": id, **{k: v for k, v in x.items() if k != "file"}}
            self.run("show", [self.file(id)], then, track=id)
        return {}

    # ---------- solos

    def folder(self, id):
        path = os.path.realpath(f"{self.out}/{id}")
        if os.path.dirname(path) != os.path.realpath(self.out) or not os.path.isfile(f"{path}/plan.json"):
            raise self.home.Wrong("없는 솔로입니다.")
        return path

    def path(self, folder, name, kind, take):
        """The newest file made for a solo of the plan as it is now, one for each sound; None when there is none, or only one of an earlier plan."""
        there = []
        for sound in ("", " *"):                                # without a sound in its name: made before 2026-12-30
            for path in glob.glob(glob.escape(f"{folder}/") + KINDS[kind].format(k=int(take), name=glob.escape(name), sound=sound).replace("[솔로", "[[]솔로")):
                path = os.path.realpath(path)
                with contextlib.suppress(OSError):
                    if os.path.dirname(path) == folder and os.path.getmtime(path) >= os.path.getmtime(f"{folder}/plan.json") - 1:
                        there.append((os.path.getmtime(path), path))
        return max(there)[1] if there else None

    def made(self, id, kind, take):
        folder = self.folder(id)
        x = self.home.read(f"{folder}/plan.json")
        path = self.path(folder, x.get("file", x["name"]), kind, take) if kind in KINDS else None
        if not path:
            raise self.home.Wrong("없는 파일입니다.")
        return path

    def plans(self):
        """What was made so far, the newest first."""
        out = []
        for f in glob.glob(f"{glob.escape(self.out)}/*/plan.json"):
            with contextlib.suppress(OSError):
                at = os.path.getmtime(f)
                if self.known.get(f, {}).get("at") != at:
                    x = self.home.read(f, {})
                    try:
                        self.known[f] = {"at": at, **self.head(os.path.basename(os.path.dirname(f)), x)}
                    except (KeyError, TypeError):
                        continue
                out.append({**self.known[f], "mixed": any(x.endswith("].wav") for x in os.listdir(os.path.dirname(f)))})
        return sorted(out, key=lambda x: -x["at"])

    def head(self, id, x):
        s = x["scene"]
        self.used[number(s["file"])] = s["file"]
        return {"id": id, "name": unicodedata.normalize("NFC", x["name"]), "track": number(s["file"]), "bar": s["bar"] + 1, "place": s["place"], "bars": s["bars"], "made": x["made"]}

    def plan(self, id):
        folder = self.folder(id)
        x, sounds = self.home.read(f"{folder}/plan.json"), self.home.read(f"{folder}/sounds.json", {})
        try:
            s, takes = x["scene"], []
            a, side = s["start"], 16 * 60000 / s["bpm"]              # make.pieces: four bars of the track around the solo
            for k, i in enumerate(x["order"][:MANY], 1):
                t, files = x["takes"][i], {}
                for kind in KINDS:
                    path = self.path(folder, x.get("file", x["name"]), kind, k)
                    if path:
                        files[kind] = round(os.path.getmtime(path))
                takes.append({"take": k, "notes": [[round(n[0] - a), round(n[1] - a), n[2]] for n in t["notes"]], "count": t["numbers"]["notes"], "why": says(t), "dense": dense(t["numbers"]),
                              "files": files, "sound": sounds.get(f"heard {k}", ""), "mixed": sounds.get(f"mix {k}", ""), "turned": sounds.get(f"turned {k}", 0)})
            return {**self.head(id, x), "liked": bool(x.get("liked")), "start": a, "length": s["end"] - a, "before": min(a, side), "after": side, "lines": [c[0] - a for c in s["chords"]], "chords": [c[2] for c in s["chords"]], "takes": takes}
        except (KeyError, TypeError, IndexError):
            raise self.home.Wrong("읽을 수 없는 솔로입니다.") from None

    def solo(self, track, bar, place, bars, sound, model="", chords="", like=True):
        if place not in ("before", "on") or bars not in (8, 16):
            raise self.home.Wrong("받을 수 없는 요청입니다.")
        m = next((m for m in self.studio.models() if m["id"] == model), None)
        if not m:
            raise self.home.Wrong("없는 모델입니다.")
        self.studio.sound_path(sound)                            # said now, not when the solos are done
        chords = str(chords).strip()
        if chords:
            try:
                line(chords, bars + 1)
            except ValueError as e:
                raise self.home.Wrong(f"{e}. 예: Am7 F C G") from None
        new = f"{self.out}/.new"

        def then(plan):
            """Beside the earlier ones: a file that rekordbox has taken in must not turn into another solo."""
            made = os.path.dirname(plan)
            id = first = os.path.basename(made)
            n = 1
            while os.path.exists(f"{self.out}/{id}"):
                n += 1
                id = f"{first} {n}"
            os.rename(made, f"{self.out}/{id}")
            shutil.rmtree(new, ignore_errors=True)
            self.now["plan"] = id
            return lambda: self.hear(id, sound)
        self.run("solo", [self.file(track), "--bar", int(bar), "--place", place, "--bars", bars, "--many", MANY, "--seed", int(time.time()) % 10 ** 6, "--model", m["path"], "--out", new, *(["--chords", chords] if chords else []), *([] if like else ["--like", "no"])], then,
                 track=track, bar=int(bar), many=MANY)

    def with_track(self, id):
        """(plan.json, what it is about) of a plan whose track is still there."""
        folder = self.folder(id)
        x = self.home.read(f"{folder}/plan.json")
        if not os.path.isfile(x["scene"]["file"]):
            raise self.home.Wrong("원래 곡 파일이 없습니다. 옮겼거나 지운 것 같습니다.")
        return folder, {"plan": id, "track": number(x["scene"]["file"])}, len(x["order"])

    def note(self, folder, what, takes, sound, turned=0):
        f = f"{folder}/sounds.json"
        self.home.save(f, {**self.home.read(f, {}), **{f"{what} {k}": sound for k in takes}, **({f"turned {k}": turned for k in takes} if what == "mix" else {})})

    def hear(self, id, sound, take=0):
        folder, about, n = self.with_track(id)
        takes = [int(take)] if take else range(1, min(HEARD, n) + 1)
        self.run("hear", [f"{folder}/plan.json", "--take", int(take), "--sound", self.studio.sound_path(sound)], lambda _: self.note(folder, "heard", takes, sound), take=int(take), **about)

    def mix(self, id, take, sound):
        folder, about, n = self.with_track(id)
        if not 1 <= int(take) <= n:
            raise self.home.Wrong("없는 솔로입니다.")
        self.run("mix", [f"{folder}/plan.json", "--take", int(take), "--sound", self.studio.sound_path(sound)], lambda done: self.note(folder, "mix", [int(take)], sound, (done or {}).get("levels", {}).get("turned", 0)), take=int(take), **about)

    def reveal(self, id, kind, take):
        subprocess.Popen([os.environ.get("STUDIO_OPEN", "/usr/bin/open"), "-R", self.made(id, kind, take)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ---------- the page's requests; the server has looked at where they come from

    def get(self, web, u):
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            what = u.path.removeprefix("/api/dj").strip("/")
            if what == "":
                web.answer({"job": dict(self.now), "plans": self.plans(), "models": [{"id": m["id"], "name": m["name"]} for m in self.studio.models()], "sound": SOUND, "mine": ready(f"{self.box}/mine"), "good": [{"id": f"factory:{k}", "name": v, "group": "추천"} for k, v in SOUNDS.items()]})
            elif what == "tracks":
                web.answer(self.tracks("again" in q))
            elif what == "plan":
                web.answer(self.plan(q["id"]))
            elif what == "events":
                web.events(self.pages)
            elif what == "sound" and q["kind"] != "midi":
                self.send(web, self.made(q["plan"], q["kind"], q["take"]))
            else:
                web.answer({"error": "없는 주소"}, 404)
        except self.home.Wrong as e:
            web.answer({"error": str(e)}, 400)
        except (KeyError, ValueError):
            web.answer({"error": "받을 수 없는 요청입니다."}, 400)

    def send(self, web, path):
        """A sound file, or the part of it that an audio element asks for."""
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            part = span(web.headers.get("Range"), size)
            a, b = part or (0, size - 1)
            web.send_response(416 if part is False else 206 if part else 200)
            web.send_header("Content-Type", "audio/wav")
            web.send_header("Accept-Ranges", "bytes")
            web.send_header("Cache-Control", "no-store")
            web.send_header("Cross-Origin-Resource-Policy", "same-origin")      # no other page may play it
            if part is not None:
                web.send_header("Content-Range", f"bytes {a}-{b}/{size}" if part else f"bytes */{size}")
            left = 0 if part is False else b - a + 1
            web.send_header("Content-Length", str(left))
            web.end_headers()
            f.seek(a)
            while left > 0:
                x = f.read(min(left, 1 << 18))
                if not x:
                    web.close_connection = True
                    break
                web.wfile.write(x)
                left -= len(x)

    def post(self, what, x):
        do = {"show": lambda: self.show(x["track"]), "solo": lambda: self.solo(x["track"], x["bar"], x["place"], x["bars"], x["sound"], x.get("model", ""), x.get("chords", ""), bool(x.get("like", True))),
              "chord": lambda: {"name": named([int(p) for p in x["keys"]])},
              "hear": lambda: self.hear(x["plan"], x["sound"], x.get("take", 0)), "mix": lambda: self.mix(x["plan"], x["take"], x["sound"]), "stop": self.halt,
              "reveal": lambda: self.reveal(x["plan"], x["kind"], x["take"])}.get(what)
        if not do:
            raise self.home.Wrong("없는 주소")
        return do() or {}
