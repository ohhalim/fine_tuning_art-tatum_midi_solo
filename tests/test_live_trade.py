"""The player and the model take turns (live_solo.py, `split`)."""
import json
import os
import sys
import tempfile
import unittest

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"), os.path.dirname(os.path.abspath(__file__))]
import live_solo as s
from beat import Beat

try:
    import torch
except ImportError:
    torch = None
from test_live_solo import Pairs
from test_two_hand import Fake

TEMP = "0.7-0.9/0.6-0.9/0/70/0/0/0/60/30/0/16/0.2-1/0.65-1"
COST = "4.5,6,14,15"


def chords(end, every=1000, pace=1):
    return [(k, round((t + d) * pace), p, v) for t in range(500, end, every) for k, d, p, v in (("on", 0, 45, 70), ("on", 6, 52, 70), ("off", 800, 45, 0), ("off", 805, 52, 0))]


def line(a, b, step=150, pace=1):
    return [(k, round((t + d) * pace), 72 + (t // step) % 7, v) for t in range(a, b, step) for k, d, v in (("on", 0, 80), ("off", step - 30, 0))]


def play(model, acts, seconds, split=60, pace=1, beat=None, seed=0):
    plan, c = s.Plan(model, seed=seed, temp=TEMP, split=split, pace=pace, beat=beat), s.call_cost(COST)
    out, log = s.run_virtual(plan, sorted(acts, key=lambda a: a[1]), seconds * pace, lambda n: c(n) * pace)
    return [[x[0] / pace, *x[3:]] for x in out], log, plan


@unittest.skipUnless(torch, "torch가 필요함")
class TradeTest(unittest.TestCase):
    def test_turns(self):
        """Silent while the player solos, back soon after."""
        for model in (Fake, Pairs):
            for pace in (1, 1.6):
                out, log, plan = play(model(), chords(15000, pace=pace) + line(4000, 8000, pace=pace), 15, pace=pace)
                on = [x[0] for x in out]
                self.assertTrue([t for t in on if t < 4000])
                self.assertEqual([t for t in on if 4002 < t < 8000 + s.TURN - 160], [], (model, pace))
                self.assertLess(min(t for t in on if t > 8000), 8000 + s.TURN + 1500)
                self.assertGreater(len([t for t in on if t > 9000]), 10)
                self.assertEqual(log["turns"], 1)

    def test_a_solo_that_begins_with_a_chord(self):
        """The model is already answering the chord when the first key of the solo comes 5 to 40 ms after it."""
        for step in (150, 480):
            for late in (0, 5, 20, 40):
                for seed in range(3):
                    out, log, plan = play(Fake(), chords(12000, pace=1.6) + line(4500 + late, 7500 + late, step, pace=1.6), 9, pace=1.6, seed=seed)
                    self.assertEqual([x[0] for x in out if 4503 + late < x[0] < 7500 + late], [], (step, late, seed))
                    self.assertTrue([x for x in out if x[0] > 8200])

    def test_a_chord_over_the_split_is_the_left_hands(self):
        for order in ((53, 60, 64, 67), (67, 64, 60, 53), (71, 53, 67, 60, 64)):                  # keys of one chord come in any order
            for pace in (1, 1.6):
                acts = [(k, round((t + d + 9 * i) * pace), p, v) for t in range(500, 12000, 1000) for i, p in enumerate(order) for k, d, v in (("on", 0, 70), ("off", 800, 0))]
                out, log, plan = play(Fake(), acts, 12, split=66, pace=pace)
                whole = play(Fake(), acts, 12, split=0, pace=pace)[0]
                self.assertGreater(len(out), 0.8 * len(whole), (order, pace))
                self.assertGreater(len([x for x in out if x[0] > 9000]), 5)
                self.assertNotIn("turns", log)
                notes = s.whose(s.notes_of(acts, 12000 * pace), {"split": 66, "pace": pace})
                self.assertEqual(sum(n[4] for n in notes), 0)
        solo = line(4000, 7000)                                                                    # and one inside a solo is not
        notes = s.whose(s.notes_of(sorted(chords(12000) + solo + [("on", 5503, 69, 70), ("off", 6300, 69, 0)], key=lambda a: a[1]), 12000), {"split": 66})
        self.assertEqual(sum(n[4] for n in notes), len(solo) // 2 + 1)

    def test_a_chord_that_is_held_through_a_solo_is_not_forgotten(self):
        acts = [("on", 500, 45, 70), ("on", 506, 52, 70)] + line(2000, 14000)
        out, log, plan = play(Fake(), acts, 20)
        self.assertEqual({e[0][2] for e in plan.ev if not e[0][4]}, {45, 52})
        self.assertTrue([x for x in out if x[0] > 15000])

    def test_a_release_that_got_lost(self):
        acts = chords(40000) + [a for a in line(4000, 6000) if a[:2] != ("off", 4870)] + line(22000, 24000)
        self.assertEqual(len([a for a in acts if a[0] == "off" and a[2] >= 72]), len([a for a in acts if a[0] == "on" and a[2] >= 72]) - 1)
        on = [x[0] for x in play(Fake(), acts, 40)[0]]
        self.assertEqual([t for t in on if 4010 < t < 6000 + s.TURN], [])
        self.assertLess(min(t for t in on if t > 6000), 6000 + s.HELD_OUT + 1500)
        self.assertLess(min(t for t in on if t > 24000), 24000 + s.TURN + 1500)                    # not again after the next solo

    def test_what_sounds_ends_with_the_first_key(self):
        plan = s.Plan(Fake(), temp=TEMP, split=60)
        live = s.Live(plan, lambda: 0, s.Inbox())
        note = [1000, 4000, 76, 80, 1]
        live.future = [note]
        self.assertEqual(live.due(1100), [note])
        live.solo_key("on", 1500)
        self.assertEqual(note[1], 1500)

    def test_a_solo_of_a_minute(self):
        """Without a rest in it nothing used to be forgotten, and the model's memory holds 2048 tokens."""
        m, most = Fake(), []
        feed = m.feed
        m.feed = lambda t: (most.append(m.n + len(t)), feed(t))[1]
        out, log, plan = play(m, chords(66000, 500) + line(3000, 63000, 125), 66)
        self.assertLess(max(most), 1400)
        self.assertGreater(len([x for x in out if x[0] > 63600]), 5)

    def test_the_model_hears_the_solo_as_its_own(self):
        out, log, plan = play(Fake(), chords(9000) + line(4000, 6000), 6.2)
        mine = [e[0] for e in plan.ev if isinstance(e[0], s.Mine)]
        self.assertEqual([n[2] for n in mine], [a[2] for a in line(4000, 6000) if a[0] == "on"])
        self.assertTrue(all(n[4] == 1 for n in mine))
        after = [e[0] for e in plan.ev if e[0][0] > 4000 and e[0][4] and not isinstance(e[0], s.Mine)]
        self.assertEqual(after, [])
        toks = [t for t in plan.m.seq[:plan.m.n] if isinstance(t, tuple) and t[0] == s.h.INST[1]]
        self.assertGreaterEqual(len(toks), len(mine))

    def test_the_lengths_are_known_when_the_model_answers(self):
        out, log, plan = play(Fake(), chords(9000) + line(4000, 6000), 6.6)
        mine = [e[0] for e in plan.ev if isinstance(e[0], s.Mine)]
        self.assertTrue(mine)
        self.assertTrue(all(abs(n[1] - n[0] - 120) <= 10 for n in mine), [n[1] - n[0] for n in mine])

    def test_a_held_key_keeps_the_turn(self):
        acts = chords(12000) + line(4000, 5000) + [("on", 5000, 79, 80), ("off", 8000, 79, 0)]
        on = [x[0] for x in play(Pairs(), acts, 12)[0]]
        self.assertEqual([t for t in on if 4002 < t < 8000 + s.TURN - 10], [])
        self.assertTrue([t for t in on if t > 8000 + s.TURN])

    def test_without_a_split_high_keys_are_left_hand(self):
        acts = sorted(chords(8000) + line(4000, 6000), key=lambda a: a[1])
        a = play(Fake(), acts, 8, split=0)[0]
        self.assertTrue([x for x in a if 4100 < x[0] < 6000])

    def test_on_the_beat_after_the_turn(self):
        beat = Beat(120)
        beat.zero = 0.0
        out, *_ = play(Pairs(), chords(12000, pace=1.6) + line(4000, 6000, pace=1.6), 12, pace=1.6, beat=beat)
        late = [t for t, *_ in out if t > 6500]
        self.assertGreater(len(late), 10)
        near = sum(abs((t - 30 + 62.5) % 125 - 62.5) <= 25 or abs((t - 530) % 1000) < 40 for t in late) / len(late)
        self.assertGreater(near, 0.9)

    def test_what_was_liked_keeps_the_players_solo(self):
        with tempfile.TemporaryDirectory() as d:
            left = [("on", 100 * k, 72 + k % 5, 80) for k in range(0, 40, 2)] + [("off", 100 * k + 150, 72 + k % 5, 0) for k in range(0, 40, 2)] + [("on", 0, 45, 70), ("off", 3900, 45, 0)]
            with open(f"{d}/a.json", "w") as f:
                json.dump({"left": sorted(left, key=lambda a: a[1]), "right": [], "marks": [4000], "split": 60}, f)
            s.liked(d, f"{d}/out")
            with open(f"{d}/out") as f:
                got = json.load(f)
            self.assertEqual({n[4] for n in got[0]["notes"] if n[2] >= 60}, {1})
            self.assertEqual({n[4] for n in got[0]["notes"] if n[2] < 60}, {0})


if __name__ == "__main__":
    unittest.main()
