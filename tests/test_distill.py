import os
import random
import sys
import unittest

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")]
import distill as d  # noqa: E402
import two_hand as h  # noqa: E402


class DistillTest(unittest.TestCase):
    def test_layers_are_spread_over_the_teacher(self):
        self.assertEqual(d.chosen(16, 6), [0, 3, 6, 9, 12, 15])
        self.assertEqual(d.chosen(16, 16), list(range(16)))
        self.assertEqual(len(set(d.chosen(16, 8))), 8)

    def test_rate_rises_then_falls(self):
        r = [d.rate(u, 8000) for u in (1, 100, 200, 4000, 8000)]
        self.assertLess(r[0], r[1])
        self.assertLess(r[1], r[2])
        self.assertGreater(r[2], r[3])
        self.assertAlmostEqual(r[4], d.LR_END)

    def test_window_counts_only_heard_targets(self):
        notes = np.array(h.order([[i * 120, i * 120 + 100, 40 + i % 5 + 30 * (i % 2), 60, i % 2] for i in range(900)]))
        rng = random.Random(0)
        for _ in range(50):
            toks, skip = d.window([{"notes": notes}], rng)
            self.assertLessEqual(len(toks), h.MAX_TOK)
            self.assertGreaterEqual(skip, 0)
            self.assertLess(skip, len(toks) - 3)
        self.assertLessEqual(len(d.window([{"notes": notes}], rng, True)[0]), h.MAX_TOK)


if __name__ == "__main__":
    unittest.main()
