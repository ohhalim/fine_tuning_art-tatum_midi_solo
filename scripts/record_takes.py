"""Recordings of one's own playing for personalize.py, made in the terminal without a DAW export (docs/PERSONALIZE.md).

  record_takes.py <folder> [both] [sound] [fl | part of the keyboard's name]      sound: heard on this computer (live_solo.Synth)

A take is the left hand, then the right hand over it: the recorded left hand sounds again on the same clock that times the right
hand. Both files begin LEAD ms before the first left-hand key, so a pickup is kept. "both": one pass with two hands on one track.
A key is timed the moment it arrives; what is sent, late or not, never moves it.

own_playing.py reads takeNN_left.mid and takeNN_right.mid (both: takeNN.mid). Until the player keeps a take its files end in
.partial, which it does not read. A pass is on disk before the next question is asked.
"""
from __future__ import annotations

import fcntl
import os
import re
import select
import shlex
import signal
import sys
import threading
import time

import mido

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import live_solo as s  # noqa: E402
import own_playing as own  # noqa: E402

LEFT, RIGHT = "live solo left", "버스 2"      # the ports of live_solo.play with HOLD: one FL Studio project serves both
LEAD, TAIL = 3000, 2000           # ms: count-in, and time for the last phrase after the left hand has ended
LATE = 20                         # ms; a left hand played back later than this is reported
WANT, TAKES = 30, 3               # minutes and recordings, docs/PERSONALIZE.md
HANGUL = str.maketrans("ㄱㅇㅂ", "rdq")          # the same keys while the Mac is set to Hangul


# ---------- events and files

def what(msg):
    """("pedal" or pitch, whether it goes down) of a message live_solo.event knows."""
    kind, x = s.event(msg)
    return ("pedal", x > 0) if kind == "pedal" else (x, kind == "on")


def release(x):
    return mido.Message("control_change", control=64) if x == "pedal" else mido.Message("note_off", note=x, velocity=0)


def finish(got, zero, end):
    """(s, message) as they came -> (ms after zero, message). A release of something pressed before the pass is left out, what
    is still down at the end is released there."""
    out, down = [], set()
    for t, m in got:
        x, on = what(m)
        if t <= end and (on or x in down):
            out.append((max(0, round((t - zero) * 1000)), m))
            (down.add if on else down.discard)(x)
    return out + [(max(out[-1][0], round((end - zero) * 1000)), release(x)) for x in down]


def first(got):
    return next((t for t, m in got if s.event(m)[0] == "on"), None)


def write(path, events):
    """1 tick = 1 ms: 500 ticks a beat, 120 beats a minute. The whole file or nothing."""
    track, at = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000)]), 0
    for t, m in events:
        track.append(m.copy(time=t - at))
        at = t
    with open(path + ".part", "wb") as f:
        mido.MidiFile(type=0, ticks_per_beat=500, tracks=[track]).save(file=f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".part", path)


def load(path):
    """What `write` or another program wrote, as (s, message); nothing if it is no MIDI file."""
    out, t = [], 0
    try:
        for m in mido.MidiFile(path):
            t += m.time
            if not m.is_meta and s.event(m):
                out.append((t, m.copy(channel=0, time=0)))
    except Exception:                                          # mido raises many kinds
        return []
    return out


def number(folder):
    """The next take: one more than any in the folder, finished or not."""
    return 1 + max([int(m[1]) for m in (re.match(r"take(\d+)", f, re.I) for f in os.listdir(folder)) if m], default=0)


def lefts(folder):
    """Left hands that can be played over again: number -> path."""
    found = ((re.fullmatch(r"take(\d+)_left\.mid(\.partial)?", f, re.I), f) for f in sorted(os.listdir(folder), reverse=True))
    return {int(m[1]): os.path.join(folder, f) for m, f in found if m}


def checked(files):
    """The hands and own_playing's lines for a recording, files = (hand or None, path). Raises own.Refused."""
    two, how, _ = own.one_file(files[0][1]) if files[0][0] is None else own.two_files(files)
    return two, own.check(two, how)


def report(files):
    """Says in short what own_playing thinks of an unfinished take; False when it could not use it."""
    try:
        _, lines = checked([(k if len(files) == 2 else None, p + ".partial") for k, p in enumerate(files)])
    except own.Refused as e:
        print(f"이 녹음은 쓸 수 없습니다: {e}")
        return False
    print("길이 " + ", ".join(numbers for name, numbers, _ in lines if name in ("길이", "음 수")))
    for name, _, warning in lines:
        if warning:
            print(f"주의({name}): {warning}")
    return True


def keep(files):
    if any(map(os.path.exists, files)):
        raise SystemExit(f"같은 이름의 파일이 있어 덮어쓰지 않았습니다. 방금 녹음은 이름 끝에 .partial이 붙어 있습니다: {files[0]}")
    for p in files:
        os.rename(p + ".partial", p)
    print("저장했습니다:", ", ".join(map(os.path.basename, files)))


def drop(files):
    for p in files:
        if os.path.exists(p + ".partial"):
            os.remove(p + ".partial")


def summary(folder):
    minutes = []
    for _, files in own.recordings([folder]):
        try:
            two, _ = checked(files)
        except own.Refused:
            continue
        ns = [n for p in two for n in p["notes"]]
        minutes.append((max(n[1] for n in ns) - min(n[0] for n in ns)) / 60000)
    left, more = max(0, WANT - sum(minutes)), max(0, TAKES - len(minutes))
    print(f"\n쓸 수 있는 녹음 {len(minutes)}개, 모두 {sum(minutes):.1f}분. " + (f"목표(약 {WANT}분, {TAKES}개 이상)까지 " + ", ".join(
        [f"{left:.1f}분"] * (left > 0) + [f"{more}개"] * (more > 0)) + " 남았습니다." if left or more else "목표를 채웠습니다."))
    rest = sorted(f for f in os.listdir(folder) if f.endswith(".partial"))
    if rest:
        print(f"저장을 정하지 않은 녹음은 따로 남겼고 학습에 쓰이지 않습니다: {', '.join(rest)}")
        if any("_left" in f for f in rest):
            print("그 왼손은 다음 녹음에서 번호로 골라 다시 쓸 수 있습니다.")
    print("다음 명령: bash ~/git_box/two_hand/personalize.sh read", shlex.quote(folder))


# ---------- playing

def typed(wait):
    """A line typed within `wait` s, else None; False when the terminal is gone. Read without a thread, which would still hold
    stdin when Python ends."""
    if not select.select([sys.stdin], [], [], wait)[0]:
        return None
    x = os.read(sys.stdin.fileno(), 1024)
    return x.decode(errors="ignore").strip().lower().translate(HANGUL) if x else False


class Recorder:
    """Keys in, sound out. `echo` is given when the keys come from FL Studio, which sounds them itself."""

    def __init__(self, left, right, echo=None, typed=typed):
        self.outs, self.echo, self.typed = (left, right), echo, typed
        self.got, self.where, self.count = [], {}, 0           # where: what is down -> the output it sounds from
        self.aim = None                                        # the output of new keys; None: by pitch, to try the sound
        self.stop, self.gone = False, ""                       # Ctrl+C; why the keyboard is no longer heard

    def heard(self, msg):
        came, e = time.perf_counter(), s.event(msg)
        if e is None or (self.echo and self.echo.back(*e, came * 1000, getattr(msg, "velocity", 0))):
            return
        msg = msg.copy(channel=0)                              # own_playing takes a second channel for a second hand
        self.got.append((came, msg))
        self.count += 1
        if not self.echo:
            x, on = what(msg)
            aim = self.aim if self.aim is not None else x != "pedal" and x >= 60
            out = self.where.setdefault(x, self.outs[aim]) if on else self.where.pop(x, None)
            if out:
                out.send(msg)

    def line(self, wait):
        x = self.typed(wait)
        if x is False:
            self.stop, x = True, None
        return x

    def run(self, todo=(), end=None):
        """One pass, until a line is typed (returned) or `end` ms are over. `got` fills with what is played since `zero`, and
        `todo`, (ms, message or text), goes out by the same clock."""
        self.got, self.zero, self.late, k, line = [], time.perf_counter(), 0, 0, None
        while line is None and not self.stop and not self.gone:
            ms = (time.perf_counter() - self.zero) * 1000
            if k < len(todo) and todo[k][0] <= ms:
                at, x = todo[k]
                k += 1
                if isinstance(x, str):
                    print(x, flush=True)
                else:
                    self.outs[0].send(x)
                    self.late = max(self.late, ms - at)
            elif end is not None and ms >= end:
                break
            else:
                line = self.line(0.001)
        self.end = self.got[-1][0] if self.gone and self.got else time.perf_counter()      # unplugged some time ago
        for _, x in list(self.outs[0].down):
            self.outs[0].send(release(x))
        return line

    def ask(self, text, answers):
        """One of the answers; None after Ctrl+C. What was typed before the question does not count."""
        while self.line(0) is not None:
            pass
        print(text, flush=True)
        while not self.stop:
            x = self.line(0.05)
            if x in answers:
                return x
            if x is not None:
                print("다시 골라 주세요.", text, flush=True)

    def watch(self, name, done):
        """Notices a keyboard that was unplugged, as live_solo.play does."""
        seen = None
        while not done.wait(s.HINT_S):
            if self.count == seen and not s.present(name):
                self.gone = "건반 연결이 끊겨 끝냅니다. 전원과 USB 연결을 확인하고 다시 실행하면 이어서 녹음합니다."
                return
            if not self.count and seen is None:
                print(f"{s.HINT_S}초 동안 들어온 음이 없습니다. 위의 입력이 지금 치는 건반인지 확인하세요.", flush=True)
            seen = self.count


def solo(rec, files, left):
    """The right hand over a left hand, both to where the pass ended. False if Ctrl+C or a lost keyboard ended it."""
    write(files[0] + ".partial", left)                         # whole again after a pass that was ended early
    rec.aim = 1
    print("셋을 센 뒤 왼손이 나옵니다. 오른손 즉흥을 치세요. 왼손이 끝나면 저절로 끝납니다. Enter: 먼저 끝내기", flush=True)
    rec.run([(LEAD - 1000 * k, str(k)) for k in (3, 2, 1)] + left, left[-1][0] + TAIL)
    right, over = finish(rec.got, rec.zero, rec.end), rec.stop or rec.gone
    if right or not over:
        write(files[1] + ".partial", right)
    if over:
        return False
    write(files[0] + ".partial", finish([(t / 1000, m) for t, m in left], 0, rec.end - rec.zero))
    if rec.late > LATE:
        print(f"주의: 왼손이 최대 {rec.late:.0f} ms 늦게 나온 곳이 있습니다. 다른 프로그램을 끄고 r로 다시 녹음하는 편이 좋습니다.")
    if rec.echo and rec.echo.near >= s.LEAK and rec.echo.near > rec.echo.dropped:
        print("주의: 재생한 왼손이 FL Studio를 거쳐 오른손 녹음에 섞인 것 같습니다. docs/LIVE_SOLO.md의 \"문제가 있을 때\"를 보세요.")
    return True


def session(rec, folder, both=False):
    """Takes, until the player has enough or something ends it."""
    while not rec.stop and not rec.gone:
        n, old = number(folder), {} if both else lefts(folder)
        name = os.path.join(folder, f"take{n:02d}")
        files = [name + ".mid"] if both else [name + "_left.mid", name + "_right.mid"]
        print(f"\ntake {n}: {'두 손으로' if both else '왼손 반주를'} 치세요. {'' if both else '나중에 AI와 연주할 때처럼, 코드만 눌러도 됩니다. '}첫 음부터 녹음합니다. Enter: 끝")
        print("(" + (f"앞의 왼손을 다시 쓰려면 번호 {', '.join(map(str, sorted(old)))} 중 하나와 Enter, " if old else "") + "그만하려면 q와 Enter)", flush=True)
        rec.aim = 0
        line = rec.run()
        got, end = rec.got, rec.end
        if first(got) is None:
            if line == "q":
                return
            if line is None:
                continue
            got = load(old[int(line)]) if line.isdecimal() and int(line) in old else []
            if first(got) is None:
                print("아직 친 음이 없거나, 그 번호의 왼손을 읽을 수 없습니다.")
                continue
            end = got[-1][0]
        left = finish(got, first(got) - LEAD / 1000, end)
        write(files[0] + ".partial", left)
        if rec.stop or rec.gone:
            return
        if not both:
            a = rec.ask(f"왼손 {(left[-1][0] - LEAD) / 60000:.1f}분. Enter = 오른손 녹음, r = 왼손 다시, q = 끝", ("", "r", "q"))
            if a == "r":
                drop(files)
                continue
            if a != "":
                return
        a = "r"
        while a == "r":
            if not both and not solo(rec, files, left):
                return
            good = report(files)
            a = rec.ask("Enter = 저장하고 다음, " * good + "r = 같은 왼손에 오른손 다시(방금 오른손은 버림), " * (not both) + "d = 이 take 버림, q = "
                        + "저장하고 " * good + "끝", ("",) * good + ("r",) * (not both) + ("d", "q"))
        if a == "d":
            drop(files)
        elif a is not None and good:
            keep(files)
        if a == "q":
            return


def main(*args):
    from rt_play import display_name
    folder, rest = args[0] if args else "", [a for a in args[1:] if a not in ("both", "sound")]
    sound = "sound" in args[1:]
    if folder in ("", "both", "sound", "fl") or folder.startswith("-") or len(rest) > 1 or (sound and rest == ["fl"]):
        raise SystemExit("사용: personalize.sh record <녹음 폴더> [both] [sound] [fl | 건반 이름의 일부] (sound와 fl은 함께 쓰지 않음)")
    repo = own.in_repo(os.path.join(folder, "x"))
    if repo:
        raise SystemExit(f"녹음은 개인 자료이므로 git 저장소 안({repo})에는 저장하지 않습니다. 다른 폴더를 지정하세요.")
    for d in (folder, s.SESSIONS):
        os.makedirs(d, exist_ok=True)
    alone = os.open(s.SESSIONS, os.O_RDONLY)                   # the lock of live_solo.play: both would sound the left hand
    try:
        fcntl.flock(alone, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("실행 중인 연주(play.sh)나 녹음이 있습니다. 그 터미널 창에서 Ctrl+C로 끝낸 뒤 다시 실행하세요.")
    in_port, out_port = s.choose_ports(mido.get_input_names(), mido.get_output_names(), "AI In" if rest == ["fl"] else (rest or ["auto"])[0], "sound" if sound else RIGHT)
    iac, echo, done = display_name(in_port).upper().startswith("IAC"), s.Echo(), threading.Event()
    synth = s.Synth() if sound else None
    right = s.Sounding(s.Hand(synth, *s.Hand.RIGHT) if sound else mido.open_output(out_port), echo)
    left = s.Sounding(s.Hand(synth, *s.Hand.LEFT), echo) if sound else right if iac else s.Sounding(mido.open_output(LEFT, virtual=True), echo)
    rec = Recorder(left, right, echo if iac and not sound else None)
    for x in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP):      # only noted, so that a pass is always saved
        signal.signal(x, lambda *_: setattr(rec, "stop", True))
    try:
        try:
            port = mido.open_input(in_port, callback=rec.heard)
        except Exception as e:
            raise SystemExit(f'"{display_name(in_port)}" 입력을 열지 못했습니다({e}). 전원과 USB 연결을 확인하고 다시 실행하세요.')
        threading.Thread(target=rec.watch, args=(in_port, done), daemon=True).start()
        print(f"입력: {display_name(in_port)} | " + ("소리: 이 맥에서 바로(왼손 일렉트릭 피아노, 오른손 피아노)" if sound else ("소리: FL Studio가 직접 냄, 왼손 재생은 " if iac else f'왼손 소리: "{LEFT}" | 오른손 소리: ') + display_name(out_port)))
        print("소리가 들리지 않으면 맥의 소리 크기, 음소거, 출력 장치를 확인하세요." if sound else
              "컴퓨터 자판은 세기를 구분하지 못하므로 학습용 녹음에는 MIDI 건반을 권합니다. 칠 때는 FL Studio 창, Enter는 이 창에서 누르세요." if iac else
              f'FL Studio에서 play.sh 때와 같은 프로젝트를 쓰세요. MIDI settings에 "{LEFT}"가 없으면 Refresh device list를 누르세요.')
        rec.aim = 0 if "both" in args else None
        if rec.ask("건반을 쳐서 소리를 확인하세요." + ("" if iac or "both" in args else " 가운데 도부터 위는 오른손 소리입니다.") + " 준비되면 Enter", ("",)) is not None:
            session(rec, folder, "both" in args)
        s.OPEN.append(port)                                      # not closed: see live_solo.main
    finally:
        done.set()
        left.close()
        right.close()
        if synth:
            synth.close()
        os.close(alone)
    print("\n" + (rec.gone or "녹음을 끝냅니다."))
    summary(folder)


if __name__ == "__main__":
    main(*sys.argv[1:])
    if s.OPEN:
        sys.stdout.flush()
        os._exit(0)
