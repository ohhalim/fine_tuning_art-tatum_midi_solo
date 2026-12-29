"""The order of the solos by the player's own lines (scripts/dj/like.py). No model: made-up probabilities."""
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "dj"), os.path.join(ROOT, "scripts"), os.path.dirname(os.path.abspath(__file__))]
import choose
import like

try:
    import numpy
    import torch
except ImportError:
    torch = None


class LikeTest(unittest.TestCase):
    def test_ready_only_with_all_four(self):
        with tempfile.TemporaryDirectory() as t:
            for f in like.FILES:
                self.assertFalse(like.ready(t))
                open(f"{t}/{f}", "w").close()
            self.assertTrue(like.ready(t))

    def test_own_against_other_over_both_halves(self):
        self.assertEqual(like.FILES, ["own_A.pt", "other_A.pt", "own_B.pt", "other_B.pt"])
        got = like.together([[-2.0, None, -2.0], [-2.5, None, -1.5], [-2.0, None, -2.0], [-2.1, None, -2.0]])
        self.assertAlmostEqual(got[0], 0.3)
        self.assertIsNone(got[1])
        self.assertAlmostEqual(got[2], -0.25)

    def test_limits_come_before_likeness(self):
        good = {k: (a + min(b, 100)) / 2 for k, (a, b) in choose.LIMITS.items()}
        bad = {**good, "again": 0.5}
        self.assertEqual(choose.failed(good), [])
        self.assertEqual(choose.rank([good, bad, good, good], [0.1, 0.9, 0.3, -math.inf]), [2, 0, 3, 1])

    @unittest.skipUnless(torch, "torch가 필요함")
    def test_the_line_that_is_judged(self):
        notes = [[0, 200, 72, 55, 1], [5, 200, 60, 80, 1], [240, 400, 74, 30, 1], [480, 900, 76, 99, 1]]
        self.assertEqual([n[2:4] for n in like.line(notes, end=480)], [[72, 100], [74, 100]])       # not the thumb, not the note on the drop
        self.assertEqual(len(like.line(notes)), 3)

    @unittest.skipUnless(torch, "torch가 필요함")
    def test_only_the_pitch_counts(self):
        """Velocities and everything that is no note of the right hand are summed away or left out."""
        from two_hand import INST
        vocab = [(INST[1], p, v) for p in (60, 61) for v in (10, 20)] + ["<T>", ("onset", 0)]
        ids = like.pitch_ids(torch, vocab)
        p = torch.tensor([0.1, 0.2, 0.3, 0.1, 0.2, 0.1]).log()                  # C: .3 of .7, C#: .4 of .7
        tokens = ["a", "b", "c", (INST[1], 60, 20), ("onset", 0), (INST[1], 61, 10)]
        got = like.pitch_logp(torch, p.repeat(5, 1), tokens, ids)
        self.assertEqual([round(math.exp(v), 4) for v in got], [round(3 / 7, 4), round(4 / 7, 4)])
        self.assertEqual(len(like.pitch_logp(torch, p.repeat(5, 1), ["a", "b", "c", "<T>"], ids)), 0)


if __name__ == "__main__":
    unittest.main()
