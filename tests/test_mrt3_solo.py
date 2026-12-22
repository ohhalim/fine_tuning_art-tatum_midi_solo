import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")]
import mrt3_solo as m


JS = r"""
const js = require('fs').readFileSync(process.argv[1], 'utf8').match(/<script>([\s\S]*)<\/script>/)[1];
const el = {go: {}, out: {select() {}}, s1: {}, s2: {}, m1: {value: ' ok '}, m2: {value: ''}};
let cb;
const document = {addEventListener: (t, f) => cb = f, getElementById: k => el[k], execCommand() {},
                  querySelector: q => q.includes('"q1"') ? {value: 'yes'} : null};
new Function('document', 'navigator', js)(document, {clipboard: {writeText() {}}});
cb({target: {type: 'radio', name: 'q1', value: 'yes'}});
el.go.onclick();
console.log(el.s1.textContent + '\n' + el.out.value);
"""


class Mrt3SoloTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node missing")
    def test_answer_button_works_in_the_page(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "index.html")
            with open(p, "w") as f:
                f.write(m.page(["card"], 2))
            out = subprocess.run(["node", "-e", JS, p], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.strip().split("\n")
        self.assertEqual(lines[0], "yes")
        self.assertEqual([lines[2][:2], lines[3][:2]], ["1.", "2."])
        self.assertIn("yes - ok", lines[2])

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
            on = 10 * m.RATE                                # a tone that starts 10 s into the output
            y[on:] = 0.2 * np.sin(3000 * t[on:])[:, None]
            sf.write(os.path.join(d, "out", "18_P.wav"), y, m.RATE)
            p = os.path.join(d, "z.wav")
            m.mix(d, "18", "P", p)
            z, _ = sf.read(p)
            self.assertAlmostEqual(20 * np.log10(np.sqrt((z ** 2).mean())), m.TARGET_DB, delta=0.3)
            step = np.abs(np.diff(z[:, 0])) > 3 * np.abs(np.diff(z[: m.RATE, 0])).max()
            self.assertAlmostEqual(step.argmax() / m.RATE, 10 + m.OFFSET_FRAMES * 0.04 - m.EXCERPT[0], places=2)


if __name__ == "__main__":
    unittest.main()
