"""Lick chain (#1846): licks stay intact, the gate holds, the left hand states each chord, the verdict rule."""
from __future__ import annotations

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import lick_chain as lc  # noqa: E402


def toy_bank(n=60, seed=0):
    """Scale runs in C major, 9-14 sixteenth notes, in several registers."""
    rng = random.Random(seed)
    scale = [p for p in range(55, 85) if p % 12 in (0, 2, 4, 5, 7, 9, 11)]
    out = []
    for i in range(n):
        j, notes = rng.randrange(4, 12), []
        for x in range(rng.randrange(9, 15)):
            notes.append([scale[j], x * 0.12, x * 0.12 + 0.11, 70 + x])
            j = max(0, min(len(scale) - 1, j + rng.choice((-2, -1, 1, 2))))
        out.append({"id": f"t{i}", "liked": i < 5, "notes": notes})
    return out


class LeftHandTest(unittest.TestCase):
    def test_new_chord_on_its_first_beat_and_in_range(self):
        for chords in lc.PROGRESSIONS.values():
            lh = lc.left_hand(chords, 1)
            for bar in range(lc.BARS):
                if chords[bar % 4] != chords[(bar - 1) % 4] or bar == 0:
                    at = [p for p, a, _, _ in lh if abs(a - bar * lc.BAR_S) < 1e-9]
                    self.assertEqual(len(at), 3)                                # root, 3rd, 7th
            self.assertTrue(all(36 <= p <= 59 and 0 <= a < b <= lc.TOTAL_S + 1e-9 for p, a, b, _ in lh))


class ChainTest(unittest.TestCase):
    def setUp(self):
        self.bank = toy_bank()
        self.chords = lc.PROGRESSIONS["iiVIF"]
        self.comp = lc.left_hand(self.chords, 1)
        self.slots = lc.chain(self.bank, self.chords, self.comp, 1)["slots"]

    def test_licks_keep_intervals_timing_and_velocity(self):
        self.assertGreater(len(self.slots), 2)
        src = {b["id"]: b["notes"] for b in self.bank}
        for s in self.slots:
            a, b = src[s["id"]], s["notes"]
            self.assertEqual([x[0] + s["k"] for x in a], [x[0] for x in b])
            self.assertEqual([x[3] for x in a], [x[3] for x in b])
            for x, y in zip(a, b):
                self.assertAlmostEqual(x[1] + s["start_s"], y[1], places=3)

    def test_gate_range_order_and_no_reuse(self):
        self.assertEqual(len({s["id"] for s in self.slots}), len(self.slots))
        for s, nxt in zip(self.slots, self.slots[1:] + [None]):
            self.assertTrue(lc.passes(s["fit"]))
            self.assertLessEqual(abs(s["k"]), lc.MAX_SHIFT)
            self.assertTrue(all(lc.LOW <= n[0] <= lc.HIGH and n[2] <= lc.TOTAL_S + 1e-6 for n in s["notes"]))
            if nxt:
                self.assertGreater(nxt["start_s"], s["notes"][-1][1])
                self.assertLessEqual(abs(nxt["seam"]), lc.GATE["seam"])

    def test_same_seed_same_line(self):
        self.assertEqual(self.slots, lc.chain(self.bank, self.chords, self.comp, 1)["slots"])

    def test_wrong_key_is_rejected(self):
        run = [[60 + p, i * 0.12, i * 0.12 + 0.11, 70] for i, p in enumerate((0, 2, 4, 5, 7, 9, 11, 12))]
        self.assertTrue(lc.passes(lc.fit(run, 0, 0.0, ["Cmaj7"], [])))
        self.assertFalse(lc.passes(lc.fit(run, 1, 0.0, ["Cmaj7"], [])))


class VerdictTest(unittest.TestCase):
    def answers(self, lick, aria):
        yes, no = lc.ANSWERS[0], lc.ANSWERS[1]
        return [("lick", yes if i < lick else no) for i in range(6)] + [("aria", yes if i < aria else no) for i in range(6)]

    def test_rule(self):
        self.assertEqual(lc.decide(self.answers(3, 2))["verdict"], "pass")
        self.assertEqual(lc.decide(self.answers(2, 0))["verdict"], "stop")
        self.assertEqual(lc.decide(self.answers(4, 4))["verdict"], "stop")

    def test_missing_answer_is_incomplete(self):
        a = self.answers(6, 0)
        a[0] = ("lick", "미응답")
        self.assertEqual(lc.decide(a)["verdict"], "incomplete")
        self.assertEqual(lc.decide(a[1:])["verdict"], "incomplete")


class LevelTest(unittest.TestCase):
    def test_median_moves_and_differences_stay(self):
        out = lc.level([(60, 0, 1, 50), (62, 1, 2, 60), (64, 2, 3, 70)])
        self.assertEqual([n[3] for n in out], [68, 78, 88])


if __name__ == "__main__":
    unittest.main()
