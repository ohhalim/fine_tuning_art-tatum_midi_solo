import json
import os
import queue
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"), os.path.dirname(os.path.abspath(__file__))]
import live_solo as s
import two_hand as h

try:
    import torch
except ImportError:
    torch = None
from test_two_hand import Fake


@unittest.skipUnless(torch, "torch missing")
class LiveSoloTest(unittest.TestCase):
    def tokens(self, plan):
        return plan.m.seq[:plan.m.n]

    def expect(self, plan):
        """The fed tokens must equal a fresh serialisation of the same notes (extra trailing <T> allowed)."""
        want = h.to_tokens([e[0] for e in plan.ev], plan.t0)
        got = self.tokens(plan)
        self.assertEqual(got[:len(want)], want)
        self.assertTrue(all(t == "<T>" for t in got[len(want):]))

    def test_plan_reaches_the_horizon_in_order(self):
        p = s.Plan(Fake(), seed=1)
        out = []
        while (n := p.step(12000)) is not None:
            out.append(n)
        self.assertGreater(len(out), 8)
        self.assertEqual([n[0] for n in out], sorted(n[0] for n in out))
        self.assertLessEqual(out[-1][0], 12000)
        self.assertTrue(all(n[4] == 1 for n in out))
        self.expect(p)

    def test_left_note_replaces_only_the_later_plan(self):
        p = s.Plan(Fake(), seed=2)
        out = []
        while (n := p.step(3000)) is not None:
            out.append(n)
        t = out[len(out) // 2][0] + 10
        gone = p.left([[t, t + 500, 61, 60, 0], [t, t + 500, 63, 60, 0]])
        self.assertEqual(gone, [n for n in out if n[0] > t + s.KEEP])
        self.assertEqual([e[0] for e in p.ev if e[0][4]], [n for n in out if n[0] <= t + s.KEEP])
        self.assertEqual(sum(not e[0][4] for e in p.ev), 2)
        self.expect(p)
        n = p.step(5000, t + 40)
        self.assertGreaterEqual(n[0], t + 40)
        self.expect(p)

    def test_key_down_moves_the_next_note_at_once(self):
        p = s.Plan(Fake(), seed=1, temp="1.0/1.0/0/70")
        box = s.Inbox()
        live = box.live = s.Live(p, lambda: 0, box)
        while (n := p.step(6000)) is not None:
            live.add(n)
        a, b = next((a, b) for a, b in zip(live.future, live.future[1:]) if b[0] - a[0] >= 140)
        live.due(a[0])
        t, was = b[0] - 60, list(b)
        box.put(("on", t + 3, 40, 60))
        self.assertEqual((b[0], b[1] - b[0], b[2:]), (t, was[1] - was[0], was[2:]))
        self.assertIn(b, live.due(t + 4))                       # sounds now, long before the model has seen the key
        box.put(("on", t + 20, 44, 60))                         # the rest of the chord moves nothing more
        self.assertEqual([n for n in live.moved if n is not b and n[0] != t], [])
        live.clock = lambda: t + 90
        self.assertTrue(live.turn())
        self.assertIn(b, [e[0] for e in p.ev])
        self.expect(p)
        self.assertEqual(live.moved, [])

    def test_virtual_run_is_repeatable_and_slower_machines_play_less(self):
        acts = [a for t in range(500, 11000, 400) for a in (("on", t, 48, 60), ("off", t + 200, 48, 0))]

        def play(cost):
            p = s.Plan(Fake(), seed=3, temp="1.0/1.0/0/70")
            out, log = s.run_virtual(p, acts, 12, lambda n: cost)
            heard = [x for x in self.tokens(p) if x[0] != "dur"]       # a left-hand length is known only on release
            want = [x for x in h.to_tokens([e[0] for e in p.ev], p.t0) if x[0] != "dur"]
            self.assertEqual(sorted(map(str, heard[:len(want)])), sorted(map(str, want)))     # chords in any order
            return out, log
        a, log = play(2)
        self.assertEqual(a, play(2)[0])
        self.assertEqual([n[1] for n in a], sorted(n[1] for n in a))
        self.assertTrue(all(0 <= n[0] - n[1] <= 11 for n in a[1:]))
        slow = play(60)[1]
        self.assertGreater(s.stats(slow["react_ms"])["median"], s.stats(log["react_ms"])["median"])

    def test_delayed_hearing_takes_nothing_back(self):
        acts = [a for t in range(500, 11000, 400) for a in (("on", t, 48, 60), ("on", t + 7, 52, 60), ("off", t + 200, 48, 0), ("off", t + 200, 52, 0))]
        for join in (0, 70):
            p = s.Plan(Fake(), seed=5, temp=f"1.0/1.0/0/{join}/0/0/150")
            out, log = s.run_virtual(p, acts, 12, lambda n: 2)
            self.assertGreater(len(out), 5)
            self.assertLessEqual(log["notes"] - len(out), 1)                     # every planned note is played
            left = [e[0] for e in p.ev if not e[0][4]]
            self.assertTrue(all((n[0] - 150) in {a[1] // 10 * 10 for a in acts} for n in left))
            self.assertEqual([e[0][0] for e in p.ev], sorted(e[0][0] for e in p.ev))
            seq = [x for x in self.tokens(p) if x[0] != "dur"]
            want = [x for x in h.to_tokens([e[0] for e in p.ev], p.t0) if x[0] != "dur"]
            self.assertEqual(sorted(map(str, seq[:len(want)])), sorted(map(str, want)))

    def test_snap_plays_together_with_the_left_hand(self):
        acts = [a for t in range(500, 11000, 400) for a in (("on", t, 48, 60), ("on", t + 7, 52, 60), ("off", t + 200, 48, 0), ("off", t + 200, 52, 0))]
        for join in (0, 70):
            p = s.Plan(Fake(), seed=5, temp=f"1.0/1.0/0/{join}/0/0/0/60")
            out, log = s.run_virtual(p, acts, 12, lambda n: 5)
            self.assertGreater(len(out), 5)
            self.assertLessEqual(max(x[0] - x[1] for x in out), 90)               # never long after its place in the plan
            on = [e[0][0] for e in p.ev]
            self.assertEqual(on, sorted(on))
            heard = {(x[1], x[3]) for x in out}
            now = 12000
            for e in p.ev:                                                        # what the model believes was played was played
                if e[0][4] and e[0][0] < now - 700:
                    self.assertIn((e[0][0], e[0][2]), heard)
            seq = [x for x in self.tokens(p) if x[0] != "dur"]                    # interrupted draws leave no tokens behind
            want = [x for x in h.to_tokens([e[0] for e in p.ev], p.t0) if x[0] != "dur"]
            self.assertEqual(sorted(map(str, seq[:len(want)])), sorted(map(str, want)))

    def test_hold_gives_time_to_answer(self):
        """With both hands sounding 40 ms later, the same slow machine plays fewer late notes, none before its place + 40."""
        acts = [(k, t + d, p, 70) for t in range(0, 12000, 500) for k, d, p in (("on", 0, 45), ("off", 300, 45))]
        acts.sort(key=lambda a: a[1])
        late = [0, 0]
        for i, hold in enumerate((0, 40)):
            for seed in range(3):
                p = s.Plan(Fake(), seed=seed, temp=f"1/1/0/70/0/0/0/60/{hold}")
                out, log = s.run_virtual(p, acts, 12, lambda n: 30)
                self.assertTrue(all(o[0] >= o[1] + hold for o in out))
                late[i] += sum(o[0] - o[1] - hold for o in out)
        self.assertLess(late[1], late[0] / 2)

    def test_floor_is_respected_after_a_pause(self):
        p = s.Plan(Fake(), seed=3)
        n = p.step(23500, 23000)
        self.assertTrue(n is None or 23000 <= n[0] <= 23500)
        self.expect(p)

    def test_trim_keeps_recent_music(self):
        p = s.Plan(Fake(), seed=4)
        now = 0
        while p.m.n < s.CAP:
            now += 200
            p.step(now + 500, now)
        before = [e[0] for e in p.ev if e[0][0] >= now - s.KEEP_MS]
        self.assertTrue(p.trim(now))
        self.assertEqual([e[0] for e in p.ev], h.order(before))
        self.assertLess(p.m.n, s.CAP)
        self.expect(p)
        n = p.step(now + 3000, now)
        self.assertTrue(n is None or n[0] >= now)
        self.expect(p)

    def test_liked_stretches_become_training_songs(self):
        left = [a for t in range(0, 40000, 1000) for a in (("on", t, 48, 60), ("off", t + 400, 48, 0))]
        right = [[t + 1, t, t + 100, 72 + t // 200 % 5, 70, 1] for t in range(100, 40000, 200)]
        with tempfile.TemporaryDirectory() as d:
            json.dump({"left": left, "right": right, "marks": [20000, 25000, 39000]}, open(d + "/a.json", "w"))
            json.dump({"left": left, "right": right, "marks": []}, open(d + "/b.json", "w"))
            json.dump({"left": left, "right": right}, open(d + "/old.json", "w"))
            s.liked(d, d + "/out.txt")
            songs = json.load(open(d + "/out.txt"))
        self.assertEqual(len(songs), 2)                       # 8-25 s joined, 27-39 s
        a = songs[0]["notes"]
        self.assertTrue(all(4000 <= n[0] < 25000 for n in a))
        self.assertEqual(sum(not n[4] for n in a), 21)
        self.assertEqual({n[1] - n[0] for n in a if not n[4]}, {400})
        self.assertEqual(a, h.order(a))

    def test_liked_uses_the_place_in_the_music_and_no_music_twice(self):
        left = [a for t in range(0, 60000, 500) for a in (("on", t, 48, 60), ("off", t + 300, 48, 0))]
        right = [[t + 90, t, t + 100, 72 + t // 250 % 5, 70, 1] for t in range(0, 60000, 250)]                  # sounds 90 ms late
        with tempfile.TemporaryDirectory() as d:
            s.write_session(d + "/a.json", left=left, right=right, marks=[20000, 20100, 33000, 46000])         # leads of 4 s would overlap
            open(d + "/b.json", "w").write('{"left": [[')                                                       # cut off while writing
            s.liked(d, d + "/out.txt")
            songs = json.load(open(d + "/out.txt"))
            self.assertEqual(sorted(os.listdir(d)), ["a.json", "b.json", "out.txt"])
        self.assertEqual([(x["notes"][0][0], x["notes"][-1][0]) for x in songs], [(4000, 20000), (20250, 32750), (33000, 45750)])
        for x in songs:
            on = [{n[0] for n in x["notes"] if n[4] == hand} for hand in (0, 1)]
            self.assertTrue(on[0] <= on[1])                                                                     # both hands on one clock

    def test_marks_survive_a_crash_of_the_player(self):
        """`play` with stand-ins for the ports and the model, which breaks down after the first Enter."""
        m, port = Fake(), {}

        class Out:
            closed, send, close = False, lambda *_: None, lambda *_: None

        class Mido:
            get_input_names = get_output_names = staticmethod(lambda: [])
            open_output = staticmethod(lambda *_, **__: Out())
            Message = staticmethod(lambda kind, channel=0, **k: types.SimpleNamespace(type=kind, channel=channel, **k))

            @staticmethod
            def open_input(*_, callback, **__):
                port["in"] = callback
                return Out()

        def keys():
            port["in"](Mido.Message("note_on", note=48, velocity=60))
            time.sleep(1.5)
            yield "\n"
            m.feed = None                                      # the next call of the model raises
            time.sleep(5)
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(s, MlxModel=lambda *_: m, SESSIONS=d), \
                mock.patch.dict(sys.modules, {"mido": Mido}), mock.patch.object(sys, "stdin", keys()):
            with self.assertRaises(TypeError):
                s.play("", "w", "virtual", "virtual", 8, 0.2, "1.0")
            files = os.listdir(d)
            got = json.load(open(os.path.join(d, files[0])))
        self.assertEqual((len(files), len(got["marks"]), got["left"][0][0]), (1, 1, "on"))
        self.assertGreater(len(got["right"]), 3)
        self.assertTrue(all(len(x) == 6 and x[1] <= x[0] <= got["marks"][0] + 50 for x in got["right"]))

    def test_heard_lengths_use_only_released_notes(self):
        left = [[0, 100, 40, 60, 0], [500, 900, 41, 60, 0], [1000, 4000, 42, 60, 0], [1500, 1600, 43, 60, 0]]
        got = s.heard_lengths(left)
        self.assertEqual([n[1] - n[0] for n in got], [s.HELD_MS, 100, 400, 400])
        self.assertEqual([n[0] for n in got], [n[0] for n in left])
        longer = [list(n) for n in left]
        longer[2][1] = 9000                                                     # a length still in the future changes nothing
        self.assertEqual(s.heard_lengths(longer), got)
        self.assertEqual([n[1] - n[0] for n in s.heard_lengths(left[2:], left[:2])], [400, 400])

    def test_notes_of_repeated_and_held_keys(self):
        got = s.notes_of([("on", 0, 60, 50), ("on", 100, 60, 50), ("off", 300, 60, 0), ("on", 400, 62, 50)], 1000)
        self.assertEqual([n[:3] for n in got], [[0, 100, 60], [100, 300, 60], [400, 1000, 62]])

    def test_echo_drops_only_returned_notes(self):
        e = s.Echo(30)
        e.out("on", 72, 1000)
        self.assertFalse(e.back("on", 60, 1005))              # the player's own note
        self.assertFalse(e.back("off", 72, 1005))
        self.assertTrue(e.back("on", 72, 1010))
        self.assertFalse(e.back("on", 72, 1012))              # one sent note cancels one
        e.out("off", 72, 1100)
        self.assertFalse(e.back("off", 72, 1140))             # too late to be an echo
        self.assertEqual(e.dropped, 1)

    def test_ports(self):
        iac = "IAC 드라이버 AI In"
        self.assertEqual(s.choose_ports([iac, "Keystation"], [iac, "IAC 드라이버 버스 2"]), ("Keystation", iac))
        self.assertEqual(s.choose_ports([iac], [iac], "virtual", "virtual"), ("virtual", "virtual"))
        for ins in ([iac], [iac, "A", "B"]):
            with self.assertRaises(SystemExit):
                s.choose_ports(ins, [iac])

    def test_live_loop_with_a_virtual_clock(self):
        now = [0]
        q = queue.Queue()
        live = s.Live(s.Plan(Fake(), seed=5), lambda: now[0], q)
        played = []
        for t in range(0, 20000, 5):
            now[0] = t
            if t % 1000 == 0:
                q.put(("on", t, 61, 60))
            if t % 1000 == 400:
                q.put(("off", t, 61, 0))
            live.turn()
            played += live.due(t)
        self.assertGreater(len(played), 50)
        self.assertEqual([n[0] for n in played], sorted(n[0] for n in played))
        self.assertEqual(live.lens[-1], 400)
        self.assertEqual(live.log["late"], 0)
        fed = [e[0] for e in live.plan.ev if e[0][4] and e[0][0] <= now[0]]
        self.assertEqual(fed[-20:], played[-20:])          # what the model believes it played is what was played


if __name__ == "__main__":
    unittest.main()
