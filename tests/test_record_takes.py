import contextlib
import heapq
import io
import itertools
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("CODE_DIR", "/Users/ohhalim/git_box/wt_rest")      # where live_solo.py and own_playing.py are until this lies beside them
PATHS = [HERE, os.path.join(os.path.dirname(HERE), "scripts"), os.path.join(CODE, "scripts"), os.path.join(CODE, "tests")]
sys.path[:0] = PATHS
import mido
import record_takes as r
from test_live_solo import Port, off, on, pedal

own = r.own


class Stage:
    """A clock that moves only while the program waits for the terminal. Keys and typed lines come at their exact times, and the
    program looks up to `slow` s late, as on a busy computer."""

    def __init__(self, slow=0.0, seed=0):
        self.now, self.slow, self.rng, self.todo, self.n = 1000.0, slow, random.Random(seed), [], itertools.count()

    def clock(self):
        return self.now

    def at(self, t, act):
        heapq.heappush(self.todo, (t, next(self.n), act))

    def typed(self, wait):
        end = self.now + wait + self.rng.uniform(0, self.slow)
        while self.todo and self.todo[0][0] <= end:
            t, _, act = heapq.heappop(self.todo)
            self.now = max(self.now, t)
            if isinstance(act, str) or act is False:
                return act
            act()
        self.now = end


class Player(r.Recorder):
    """Follows a script with one item per pass or question. A pass: [(s after its start, message, typed line or function of the recorder)]."""

    def __init__(self, stage, script, echo=None, ports=None):
        self.stage, self.script, self.asked, self.zeros, self.hung = stage, iter(script), [], [], []
        self.ports = ports or [Port(), Port()]
        super().__init__(*(r.s.Sounding(p, echo or r.s.Echo()) for p in self.ports), echo, stage.typed)

    def cue(self, items):
        self.stage.todo.clear()
        for t, x in items:
            self.stage.at(self.stage.now + t, x if isinstance(x, str) or x is False else
                          (lambda m=x: self.heard(m)) if isinstance(x, mido.Message) else lambda f=x: f(self))

    def run(self, todo=(), end=None):
        self.zeros.append(self.stage.now)
        self.cue(next(self.script))
        return super().run(todo, end)

    def ask(self, text, answers):
        self.asked.append(text)
        self.hung.append([p.hanging() for p in self.ports])
        self.cue([(0.2, next(self.script))])
        return super().ask(text, answers)


def left_hand(seconds=70, seed=1, start=1.5):
    """Chords about every 0.6 s, some with the pedal."""
    rng, t, out = random.Random(seed), start, []
    while t < start + seconds:
        d = rng.uniform(0.2, 0.5)
        for p in rng.sample(range(40, 58), 3):
            a = t + rng.uniform(0, 0.02)
            out += [(a, on(p, rng.randint(40, 90))), (a + d, off(p))]
        if rng.random() < 0.3:
            out += [(t + 0.05, pedal(rng.randint(64, 127))), (t + 0.55, pedal(0))]
        t += 0.6 + rng.uniform(-0.03, 0.03)
    return sorted(out, key=lambda x: x[0])


def right_hand(seconds=70, seed=2, start=2.8):
    rng, t, out = random.Random(seed), start, []
    while t < start + seconds:
        p = rng.randint(60, 90)
        out += [(t, on(p, rng.randint(40, 110))), (t + 0.11, off(p))]
        t += rng.uniform(0.12, 0.4)
    return sorted(out, key=lambda x: x[0])


def ended(items, after=1.0, line=""):
    return items + [(items[-1][0] + after, line)]


def struck(items):
    return [(t, m.note, m.velocity) for t, m in items if isinstance(m, mido.Message) and m.type == "note_on" and m.velocity]


def notes(path):
    return own.parts(path)[0]["notes"]


class Session(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def go(self, script, both=False, slow=0.0, **kw):
        rec = Player(Stage(slow), script, **kw)
        self.out = io.StringIO()
        with mock.patch("time.perf_counter", rec.stage.clock), contextlib.redirect_stdout(self.out):
            r.session(rec, self.dir, both)
            for o in rec.outs:
                o.close()
        for p in rec.ports:
            self.assertEqual(p.hanging(), set())
        self.assertEqual(list(rec.script), [])
        return rec

    def files(self):
        return sorted(os.listdir(self.dir))

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_a_take_is_on_one_clock_whatever_the_computer_does(self):
        """Playback is looked after up to 12 ms late; both files still hold the keys to the ms, and nothing adds up."""
        lh, rh = left_hand(), right_hand()
        rec = self.go([ended(lh), "", rh, "q"], slow=0.012)
        self.assertEqual(self.files(), ["take01_left.mid", "take01_right.mid"])
        begin = struck(lh)[0][0]
        left, right = notes(self.path("take01_left.mid")), notes(self.path("take01_right.mid"))
        self.assertEqual(sorted((n[0], n[2], n[3]) for n in left), sorted((round((t - begin) * 1000) + r.LEAD, p, v) for t, p, v in struck(lh)))
        self.assertEqual([(n[0], n[2], n[3]) for n in right], [(round(t * 1000), p, v) for t, p, v in struck(rh)])
        self.assertTrue(all(n[1] - n[0] in (109, 110, 111) for n in right))
        zero = rec.zeros[1]
        heard = [((t - zero) * 1000, m.note) for t, m in rec.ports[0].got if t > zero and m.type == "note_on" and m.velocity]
        late = [a - n[0] for (a, _), n in zip(heard, sorted(left, key=lambda n: n[0]))]
        self.assertEqual(len(heard), len(left))
        self.assertTrue(all(-0.6 <= x <= 14 for x in late), (min(late), max(late)))
        self.assertLess(abs(sum(late[-50:]) / 50 - sum(late[:50]) / 50), 3)

    def test_sound_and_pedal(self):
        """Each hand sounds from its own output, and the pedal of the left hand is played back and kept."""
        lh, rh = left_hand(20), right_hand(20)
        rec = self.go([ended(lh), "", rh, "q"])
        self.assertEqual({m.note < 60 for _, m in rec.ports[0].got if m.type == "note_on"}, {True})
        self.assertEqual({m.note >= 60 for _, m in rec.ports[1].got if m.type == "note_on"}, {True})
        feet = [m.value for _, m in lh if m.type == "control_change"]
        self.assertEqual([m.value for _, m in rec.ports[0].got if m.type == "control_change"], feet * 2)
        self.assertGreater(own.parts(self.path("take01_left.mid"))[0]["held"], 0)

    def test_late_playback_is_said(self):
        lh, rh = left_hand(15), right_hand(15)
        self.go([ended(lh), "", rh, "q"], slow=0.06)
        self.assertIn("늦게 나온", self.out.getvalue())

    def test_read_takes_it(self):
        """What personalize.sh read makes of a folder: hands from the names, the same notes."""
        script = []
        for k in range(3):
            script += [ended(left_hand(80, seed=k)), "", right_hand(80, seed=10 + k), "" if k < 2 else "q"]
        self.go(script)
        with contextlib.redirect_stdout(io.StringIO()) as said, tempfile.TemporaryDirectory() as d:
            own.read(self.dir, os.path.join(d, "own.json"))
            with open(os.path.join(d, "own.json")) as f:
                got = json.load(f)
        self.assertEqual([x["hands"] for x in got["train"] + got["test"]], ["files"] * 3)
        self.assertNotIn("주의", said.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as said:
            r.summary(self.dir)
        self.assertIn("녹음 3개, 모두 4.0분", said.getvalue())
        self.assertIn("26.0분 남았습니다", said.getvalue())

    def test_numbers_go_on_and_nothing_is_written_over(self):
        for f in ("take07_left.mid", "Take07_right.mid", "take09_left.mid.partial", "other.mid"):
            with open(self.path(f), "w") as x:
                x.write("mine")
        self.go([ended(left_hand(15)), "", right_hand(15), "q"])
        self.assertEqual([f for f in self.files() if "10" in f], ["take10_left.mid", "take10_right.mid"])
        for f in ("take07_left.mid", "Take07_right.mid", "take09_left.mid.partial", "other.mid"):
            with open(self.path(f)) as x:
                self.assertEqual(x.read(), "mine")
        with open(self.path("take11_left.mid"), "w") as x:
            x.write("mine")
        with self.assertRaises(SystemExit):
            r.keep([self.path("take11_left.mid"), self.path("take11_right.mid")])

    def test_again_drop_and_an_earlier_left_hand(self):
        a, b, c = (right_hand(20, seed=k) for k in (3, 4, 5))
        self.go([ended(left_hand(3, seed=8)), "r",                       # the left hand once more
                 ended(left_hand(20)), "", a, "r", b, "",               # the right hand once more
                 ended(left_hand(20, seed=6)), "", a, "d",              # dropped
                 [(1, "1")], "", c, "q"])                               # over the left hand of take 1
        self.assertEqual(self.files(), ["take01_left.mid", "take01_right.mid", "take02_left.mid", "take02_right.mid"])
        self.assertEqual(notes(self.path("take01_left.mid")), notes(self.path("take02_left.mid")))
        for name, want in (("take01_right.mid", b), ("take02_right.mid", c)):
            self.assertEqual([n[2] for n in notes(self.path(name))], [p for _, p, _ in struck(want)])

    def test_enter_ends_both_hands_and_again_has_the_whole_left_hand(self):
        lh, rh = left_hand(30), right_hand(30)
        at = next(t for t, *_ in struck(lh) if t > 13) - struck(lh)[0][0] + r.LEAD / 1000 + 0.1       # a chord of the left hand sounds
        early = [x for x in rh if x[0] < at] + [(at, "")]
        rec = self.go([ended(lh), "", early, "q"])
        self.assertEqual(rec.hung[1][0], set())                         # nothing of the left hand sounds on
        self.assertLessEqual(max(n[1] for n in notes(self.path("take01_left.mid"))), at * 1000 + 1)
        self.go([ended(lh), "", early, "r", rh, "q"])
        self.assertEqual(len(notes(self.path("take02_left.mid"))), len(struck(lh)))

    def test_stop_keeps_what_was_played(self):
        """Ctrl+C or an unplugged keyboard in either pass; own_playing.py does not read what is left, the next session can use it."""
        lh, rh = left_hand(20), right_hand(20)
        for how in ("stop", "gone"):
            for hand in (0, 1):
                with self.subTest(how=how, hand=hand), tempfile.TemporaryDirectory() as self.dir:
                    cut = [x for x in (lh, rh)[hand] if x[0] < 14] + [(14.0, lambda rec: setattr(rec, how, "끊김"))]
                    self.go([cut] if hand == 0 else [ended(lh), "", cut])
                    self.assertEqual(self.files(), ["take01_left.mid.partial", "take01_right.mid.partial"][:1 + hand])
                    self.assertEqual(own.recordings([self.dir]), [])
                    left = notes(self.path("take01_left.mid.partial"))
                    lost = len(struck(lh if hand else cut)) - len(left)
                    self.assertIn(lost, (0, 1) if how == "gone" else (0,))              # a key struck last has no length
                    if hand:
                        self.assertEqual(len(notes(self.path("take01_right.mid.partial"))), len(struck(cut)) - (how == "gone" and cut[-2][1].type == "note_on"))
                    with contextlib.redirect_stdout(io.StringIO()) as said:
                        r.summary(self.dir)
                    self.assertIn("take01_left.mid.partial", said.getvalue())
                    self.go([[(1, "1")], "", rh, "q"])
                    self.assertEqual(notes(self.path("take02_left.mid")), left)

    def test_stop_at_a_question_keeps_the_take_aside(self):
        self.go([ended(left_hand(15)), "", right_hand(15), False])
        self.assertEqual(self.files(), ["take01_left.mid.partial", "take01_right.mid.partial"])

    def test_what_cannot_be_used_is_not_offered(self):
        rec = self.go([ended(left_hand(15)), "", [], "r", right_hand(15), "q"])
        self.assertIn("쓸 수 없습니다", self.out.getvalue())
        self.assertNotIn("저장", rec.asked[1])
        self.assertEqual(self.files(), ["take01_left.mid", "take01_right.mid"])

    def test_nothing_played(self):
        self.go([[(1, "")], [(1, "5")], [(1, pedal(90)), (2, pedal(0)), (3, "q")]])
        self.assertEqual(self.files(), [])

    def test_keys_down_at_the_edges(self):
        """Down before the pass: not recorded. Down at its end: released there. The pedal pressed long before the first key counts."""
        lh = [(1, pedal(100)), (8, on(40)), (9, on(43)), (10, off(40)), (22, ""), (22.5, off(43))]
        rh = [(0.1, off(43)), (2, on(70)), (2.5, off(70))] + right_hand(12, start=3) + [(18, on(90))]
        rec = self.go([lh, "", rh, "", [(0.5, off(90))] + ended(left_hand(15)), "q"])
        self.assertEqual(rec.hung[1:], [[set(), {90}], [set(), set()]])       # released from the output it sounded from
        got = [(t, r.what(m)) for t, m in ((round(t * 1000), m) for t, m in r.load(self.path("take01_left.mid")))]
        self.assertEqual(got, [(0, ("pedal", True)), (3000, (40, True)), (4000, (43, True)), (5000, (40, False))] + got[4:])
        self.assertEqual(sorted(got[4:], key=str), [(17000, ("pedal", False)), (17000, (43, False))])
        self.assertEqual(r.load(self.path("take01_right.mid"))[0][1].note, 70)
        self.assertEqual(own.parts(self.path("take01_right.mid"))[0]["lost"], 0)

    def test_two_channels_are_one_hand(self):
        lh = [(t, m.copy(channel=m.note % 2)) for t, m in left_hand(15) if m.type != "control_change"]
        self.go([ended(lh), "", right_hand(15), "q"])
        self.assertEqual(self.files(), ["take01_left.mid", "take01_right.mid"])

    def test_both(self):
        two = sorted(left_hand(20) + right_hand(20), key=lambda x: x[0])
        self.go([ended(two), "", ended(two), "d", [(1, "q")]], both=True)
        self.assertEqual(self.files(), ["take01.mid"])
        self.assertEqual(len(notes(self.path("take01.mid"))), len(struck(two)))
        self.assertEqual(own.one_file(self.path("take01.mid"))[1], "split")

    def test_typing_keyboard_of_fl_studio(self):
        """FL Studio sounds its own keys, so none is sent on; the left hand it sends back is not recorded as the right hand."""
        echo, rec, back = r.s.Echo(), None, []
        port = Port()
        lh, rh = left_hand(15), right_hand(15)
        rec = Player(Stage(), [ended(lh), "", rh, "q"], echo, [port, port])
        rec.outs = (rec.outs[0], rec.outs[0])
        port.back = lambda m: (back.append(m), rec.stage.at(rec.stage.now + 0.06, lambda: rec.heard(m)))
        with mock.patch("time.perf_counter", rec.stage.clock), contextlib.redirect_stdout(io.StringIO()):
            r.session(rec, self.dir)
        self.assertEqual([m.note for m in back if m.type == "note_on"], [p for _, p, _ in struck(lh)])
        self.assertEqual([n[2] for n in notes(self.path("take01_right.mid"))], [p for _, p, _ in struck(rh)])


class Terminal(unittest.TestCase):
    def test_typed(self):
        a, b = os.pipe()
        with os.fdopen(a) as f, mock.patch.object(sys, "stdin", f):
            self.assertIsNone(r.typed(0.01))
            for raw, want in (("\n", ""), (" R \n", "r"), ("ㅂ\n", "q"), ("ㄱ\n", "r"), ("ㅇ\n", "d"), ("12\n", "12")):
                os.write(b, raw.encode())
                self.assertEqual(r.typed(1), want)
            os.close(b)
            self.assertIs(r.typed(1), False)

    def test_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, ".git"))
            for args in ((os.path.join(d, "new", "folder"),), (d,), ("both",), ("sound",), (), ("x", "a", "b"), ("x", "sound", "fl")):
                with self.assertRaises(SystemExit) as e:
                    r.main(*args)
                self.assertTrue(str(e.exception).startswith(("녹음은 개인", "사용:")))
            self.assertEqual(os.listdir(d), [".git"])

    def test_a_missing_keyboard_is_noticed(self):
        rec, done = r.Recorder(None, None), threading.Event()
        with mock.patch.object(r.s, "HINT_S", 0.02), mock.patch.object(r.s, "present", side_effect=[True, True, False]), contextlib.redirect_stdout(io.StringIO()) as said:
            rec.watch("x", done)
        self.assertIn("끊겨", rec.gone)
        self.assertEqual(said.getvalue().count("들어온 음이 없습니다"), 1)


class Main(unittest.TestCase):
    """`main` with the ports of this Mac replaced: which ones it opens, and that it closes them."""

    def go(self, args, ins, keys):
        opened, lines = {}, iter(keys)

        def output(name, virtual=False):
            opened["virtual " * virtual + name] = Port()
            return opened["virtual " * virtual + name]

        def heard(name, callback):
            opened["input"] = name
            callback(on(45))
            callback(on(72))
            return mock.Mock()
        before = {x: signal.getsignal(x) for x in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP)}
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as said, mock.patch.object(r.s, "SESSIONS", os.path.join(d, "lock")), \
                mock.patch.multiple(r.mido, get_input_names=lambda: ins, get_output_names=lambda: ["IAC AI In", "IAC 버스 2"], open_output=output, open_input=heard), \
                mock.patch.object(r.Recorder, "line", lambda me, wait: next(lines) if wait else None):
            try:
                r.main(os.path.join(d, "new", "takes"), *args)
            finally:
                for x, f in before.items():
                    signal.signal(x, f)
            self.assertEqual(os.listdir(os.path.join(d, "new", "takes")), [])
        self.assertIn("목표(약 30분, 3개 이상)까지 30.0분, 3개 남았습니다", said.getvalue())
        ports = {k: v for k, v in opened.items() if k != "input"}
        for p in ports.values():
            self.assertTrue(p.closed)
            self.assertEqual(p.hanging(), set())
        return opened["input"], {k: [m.note for _, m in v.got if m.type == "note_on"] for k, v in ports.items()}

    def test_ports(self):
        ins = ["IAC AI In", "IAC 버스 2", "USB MIDI"]
        self.assertEqual(self.go([], ins, ["", "q"]), ("USB MIDI", {"IAC 버스 2": [72], "virtual live solo left": [45]}))
        self.assertEqual(self.go(["both", "usb"], ins, ["", "q"])[0], "USB MIDI")
        self.assertEqual(self.go(["fl"], ins, ["", "q"]), ("IAC AI In", {"IAC 버스 2": []}))          # FL Studio sounds its own keys

    def test_sound_of_this_computer(self):
        said, ended = [], []
        fake = mock.Mock(say=said.append, close=lambda: ended.append(1))
        with mock.patch.object(r.s, "Synth", lambda: fake):
            self.assertEqual(self.go(["sound"], ["IAC AI In", "USB MIDI"], ["", "q"]), ("USB MIDI", {}))           # no MIDI output is opened
        self.assertEqual([x for x in said if x.startswith("noteon")], ["noteon 0 45 60", "noteon 1 72 60"])
        self.assertEqual({x[8:] for x in said if x.startswith("noteoff")}, {"0 45", "1 72"})                       # nothing goes on sounding
        self.assertEqual(ended, [1])

    def test_one_at_a_time(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(r.s, "SESSIONS", d):
            fd = os.open(d, os.O_RDONLY)
            r.fcntl.flock(fd, r.fcntl.LOCK_EX)
            with self.assertRaises(SystemExit) as e:
                r.main(os.path.join(d, "takes"))
            os.close(fd)
        self.assertIn("play.sh", str(e.exception))


CHILD = """
import sys
sys.path[:0] = {paths!r}
import record_takes as r
r.LEFT, r.RIGHT, r.s.SESSIONS, r.own.SHORT = {left!r}, {right!r}, {lock!r}, 1
r.main({folder!r}, {kbd!r})
"""


class RealPorts(unittest.TestCase):
    """The program in a process and terminal of its own, with CoreMIDI ports only this test knows. The "player" strikes a key the
    moment the left hand reaches it."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        me = f"record-test-{os.getpid()}-{time.time_ns() % 10**6}"
        self.kbd, self.left, self.right, self.dir = me + " kbd", me + " lh", me + " rh", os.path.join(d.name, "takes")
        self.heard = {"left": [], "right": []}
        try:
            self.key = mido.open_output(self.kbd, virtual=True)
            self.ear = mido.open_input(self.right, virtual=True, callback=lambda m: self.heard["right"].append((time.perf_counter(), m)))
        except Exception as e:
            self.skipTest(f"no virtual MIDI ports: {e}")
        self.addCleanup(self.key.close)
        self.addCleanup(self.ear.close)
        import pty
        self.tty, child = pty.openpty()
        code = CHILD.format(paths=PATHS, left=self.left, right=self.right, lock=os.path.join(d.name, "lock"), folder=self.dir, kbd=self.kbd)
        self.p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", "-c", code], stdin=child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        os.close(child)
        self.addCleanup(os.close, self.tty)
        self.addCleanup(self.p.stdout.close)
        self.addCleanup(self.p.wait)
        self.addCleanup(self.p.kill)
        self.said, self.playing = b"", False

    def until(self, text, seconds=20):
        end = time.time() + seconds
        while text.encode() not in self.said:
            if time.time() > end or not r.select.select([self.p.stdout], [], [], 1)[0]:
                if time.time() > end:
                    self.fail(f"no {text!r} in {self.said.decode()}")
                continue
            x = os.read(self.p.stdout.fileno(), 4096)
            if not x:
                self.fail(f"ended without {text!r}: {self.said.decode()}")
            self.said += x
        self.said = self.said.split(text.encode(), 1)[1]

    def enter(self, x=""):
        os.write(self.tty, (x + "\n").encode())

    def begin(self, answer):
        """Up to the playback. The times at which the left hand was struck."""
        self.until("준비되면 Enter")
        while not any(self.left in n for n in mido.get_input_names()):
            time.sleep(0.05)

        def back(m):
            self.heard["left"].append((time.perf_counter(), m))
            answer(m)
        name = next(n for n in mido.get_input_names() if self.left in n)
        ear = mido.open_input(name, callback=back)
        self.addCleanup(ear.close)
        self.key.send(on(50))
        self.key.send(off(50))
        time.sleep(0.1)
        self.assertEqual(len(self.heard["left"]), 2)
        self.enter()
        self.until("왼손 반주를 치세요")
        self.until("q와 Enter")
        at = []
        for k in range(40):
            time.sleep(0.05)
            at.append(time.perf_counter())
            self.key.send(on(40 + k % 12, 50 + k))
            time.sleep(0.05)
            self.key.send(off(40 + k % 12))
        self.enter()
        self.until("Enter = 오른손 녹음")
        self.heard["left"].clear()
        self.playing = True
        self.enter()
        return at

    def answer(self, m):
        if self.playing and m.type != "control_change":
            self.key.send(m.copy(note=m.note + 30))

    def test_a_take(self):
        at = self.begin(self.answer)
        self.until("저장하고 다음", 30)
        self.enter("q")
        self.until("다음 명령")
        self.assertEqual(self.p.wait(10), 0)
        self.assertEqual(sorted(os.listdir(self.dir)), ["take01_left.mid", "take01_right.mid"])
        left, right = notes(os.path.join(self.dir, "take01_left.mid")), notes(os.path.join(self.dir, "take01_right.mid"))
        self.assertEqual([n[2] + 30 for n in left], [n[2] for n in right])
        key = sorted((n[0] - left[0][0]) - (t - at[0]) * 1000 for n, t in zip(left, at))
        hand = sorted(b[0] - a[0] for a, b in zip(left, right))
        print(f"\nleft hand against the keys sent: {key[0]:.1f} to {key[-1]:.1f} ms; right hand struck on hearing the left: "
              f"median {hand[len(hand) // 2]} ms, {hand[0]} to {hand[-1]} ms, {len(hand)} notes", file=sys.stderr)
        self.assertLess(max(-key[0], key[-1]), 15)
        self.assertTrue(0 <= hand[len(hand) // 2] <= 5)
        self.assertEqual(sum(m.type == "note_on" for _, m in self.heard["right"]), len(right))

    def test_ctrl_c_while_notes_sound(self):
        self.begin(lambda m: None)
        self.until("\n1\n")
        time.sleep(1.5)
        self.key.send(on(80))
        self.key.send(pedal(100))
        time.sleep(0.2)
        self.p.send_signal(signal.SIGINT)
        self.until("다음 명령")
        self.assertEqual(self.p.wait(10), 0)
        time.sleep(0.1)
        self.assertEqual(sorted(os.listdir(self.dir)), ["take01_left.mid.partial", "take01_right.mid.partial"])
        for hand in self.heard.values():
            down = set()
            for _, m in hand:
                self.assertIsNotNone(r.s.event(m), f"neither a note nor the pedal: {m}")
                x, press = r.what(m)
                (down.add if press else down.discard)(x)
            self.assertEqual(down, set())
            self.assertTrue(hand)


if __name__ == "__main__":
    unittest.main()
