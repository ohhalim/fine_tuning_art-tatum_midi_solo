import os
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")]
import mrt3_solo as m


class Mrt3SoloTest(unittest.TestCase):
    def row(self, clip, arm, silent=0.1):
        return {"clip": clip, "arm": arm, "silent_share": silent}

    def test_pick_drops_silent_and_keeps_one_trio(self):
        rows = [self.row(c, a) for c in m.CLIPS for a in "PST"]
        rows[0]["silent_share"] = 0.6                       # 18 P
        got = m.pick(rows)
        self.assertEqual(len(got), 6)
        self.assertNotIn(("18", "P"), got)
        self.assertEqual([x for x in got if x[1] == "T"], [("18", "T")])
        self.assertEqual(got, m.pick(rows))

    def test_similarity_same_and_different(self):
        rng = np.random.default_rng(0)
        a, b = rng.random((12, 400)), rng.random((12, 400))
        self.assertAlmostEqual(m.similarity(a, a, 22050), 1.0, places=2)
        self.assertLess(m.similarity(a, b, 22050), 0.5)

    def test_overlap(self):
        a = np.array([1.0, 2.0, 3.0])
        self.assertEqual(m.overlap(a, a + 0.04), 1.0)
        self.assertEqual(m.overlap(a, a + 0.5), 0.0)
        self.assertIsNone(m.overlap(a, np.array([])))

    def test_mix_delay_and_level(self):
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("soundfile")
        with tempfile.TemporaryDirectory() as d:
            for k in ("inputs", "out"):
                os.makedirs(os.path.join(d, k))
            t = np.arange(30 * m.RATE) / m.RATE
            sf.write(os.path.join(d, "inputs", "18_lh.wav"), np.stack([0.1 * np.sin(440 * t)] * 2, 1), m.RATE)
            y = np.zeros((30 * m.RATE, 2))
            y[int(10 * m.RATE)] = 0.9                       # one click 10 s into the output
            y += 1e-4 * np.sin(300 * t)[:, None]
            sf.write(os.path.join(d, "out", "18_P.wav"), y, m.RATE)
            p = os.path.join(d, "z.wav")
            m.TARGET_DB = -40.0                             # a click would clip at the listening level
            m.mix(d, "18", "P", p)
            z, _ = sf.read(p)
            self.assertAlmostEqual(np.abs(z[:, 0]).argmax() / m.RATE, 10 + m.OFFSET_FRAMES * 0.04 - m.EXCERPT[0], places=2)


if __name__ == "__main__":
    unittest.main()
