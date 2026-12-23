import json
import os
import queue
import sys
import tempfile
import unittest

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

    def test_planned_note_joins_the_left_hand(self):
        joined = 0
        for seed in range(12):
            p = s.Plan(Fake(), seed=seed, temp="1.0/1.0/0/70")
            waiting = []
            while (n := p.step(3000)) is not None:
                waiting.append(n)
            for a, b in zip(waiting, waiting[1:]):
                if b[0] - a[0] >= 140:
                    break
            else:
                continue
            t, was = b[0] - 60, list(b)
            moved = p.together(t, waiting)
            self.assertIn(b, moved)
            self.assertEqual((b[0], b[1] - b[0], b[2:]), (t, was[1] - was[0], was[2:]))
            gone = p.left([[t, t + 500, 40, 60, 0]], 0, moved)
            self.assertNotIn(b, gone)
            self.assertIn(b, [e[0] for e in p.ev])
            self.expect(p)
            joined += 1
            self.assertEqual(p.together(t + 1000, []), [])          # nothing left to move once the sender has it
        self.assertGreater(joined, 2)

    def test_joined_note_is_chosen_again_after_the_left_hand(self):
        done = 0
        for seed in range(12):
            p = s.Plan(Fake(), seed=seed, temp="1.0/1.0/0/70/20")
            waiting = []
            while (n := p.step(3000)) is not None:
                waiting.append(n)
            b = next((b for a, b in zip(waiting, waiting[1:]) if b[0] - a[0] >= 140), None)
            if b is None:
                continue
            t, was = b[0] - 60, [list(n) for n in waiting]
            moved = p.together(t, waiting)
            self.assertEqual(moved, [n for n in waiting if n[0] > t])
            self.assertEqual(waiting, was)                          # nothing is moved, only planned again
            gone = p.left([[t, t + 500, 40, 60, 0]], t + 300, moved)
            self.assertEqual(gone, moved)
            n = p.hit(t + 25)
            self.assertEqual((n[0], n[4], p.low), ((t + 25) // 10 * 10, 1, (t + 25) // 10 * 10))
            self.expect(p)
            later = p.step(t + 6000)
            self.assertTrue(later is None or later[0] >= n[0])
            self.expect(p)
            done += 1
        self.assertGreater(done, 2)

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
