"""Comparison of a pianist's right hand with the model's own (scripts/contrast.py), without the model."""
import json
import os
import random
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import contrast as c  # noqa: E402
import two_hand as h  # noqa: E402

LEFT = [[8000 + 500 * i, 8400 + 500 * i, 48 + i % 5, 60, 0] for i in range(30)]
REAL = [[8100 + 250 * i, 8300 + 250 * i, 72 + i % 7, 80, 1] for i in range(40)]
GEN = [[8050 + 200 * i, 8200 + 200 * i, 70 + i % 3, 90, 1] for i in range(50)]
ROW = {"title": "a", "t0": 0, "left": LEFT, "real": REAL, "gen": GEN}


class ContrastTest(unittest.TestCase):
    def test_both_answers_share_the_left_hand(self):
        real, gen = c.pair(ROW, random.Random(3))

        def notes(toks, hand):
            return [(toks[i], toks[i + 1], toks[i + 2]) for i in range(3, len(toks)) if isinstance(toks[i], tuple) and toks[i][0] == h.INST[hand]]
        self.assertEqual(notes(real, 0), notes(gen, 0))
        self.assertEqual((len(notes(real, 1)), len(notes(gen, 1))), (40, 50))
        step = notes(real, 1)[0][0][1] - 72
        self.assertEqual(notes(gen, 1)[0][0][1] - 70, step)                     # the same key on both sides

    def test_only_the_right_hand_counts(self):
        toks = c.pair(ROW, random.Random(0))[0]
        at = c.right(toks)
        self.assertEqual(len(at), 3 * len(REAL))
        self.assertTrue(all(toks[i][0] in (h.INST[1], "onset", "dur") for i in at))
        self.assertNotIn("<T>", [toks[i] for i in at])

    def test_loudness_does_not_count(self):
        vocab = [(h.INST[k], p, v) for k in (0, 1) for p in (60, 61) for v in (40, 80)] + [("onset", 0), ("dur", 10), "<T>"]
        ids = {t: i for i, t in enumerate(vocab)}
        same = c.alike(torch, vocab, ids)
        lg = torch.randn(4, len(vocab))
        full = torch.cat([lg, torch.full((4, 1), -1e4)], -1)
        x = torch.tensor([0, ids[(h.INST[1], 60, 40)], ids[("onset", 0)], ids[(h.INST[0], 61, 80)]])
        got = c.said(torch, full, x, torch.tensor([1, 2, 3]), same)
        p = torch.softmax(lg, -1)
        want = [p[0, ids[(h.INST[1], 60, 40)]] + p[0, ids[(h.INST[1], 60, 80)]], p[1, ids[("onset", 0)]], p[2, ids[(h.INST[0], 61, 80)]]]
        self.assertTrue(torch.allclose(got.exp(), torch.stack(want), atol=1e-5))

    def test_direction_of_the_push(self):
        a, b = torch.tensor(-10.0, requires_grad=True), torch.tensor(-10.0, requires_grad=True)
        loss = c.preference(torch, (a, torch.tensor(-10.0)), (b, torch.tensor(-10.0)), 0.1)
        self.assertAlmostEqual(loss.item(), 0.6931, places=3)                   # nothing gained yet
        loss.backward()
        self.assertLess(a.grad.item(), 0)
        self.assertGreater(b.grad.item(), 0)

        def at(real, gen):
            return c.preference(torch, (torch.tensor(real), torch.tensor(0.0)), (torch.tensor(gen), torch.tensor(0.0)), 0.1).item()
        self.assertGreater(at(-5.0, -15.0), at(5.0, -5.0))                      # the same distance, but the real one was lost

    def test_songs_are_kept_out_whole(self):
        rows = [{**ROW, "title": f"{i // 2:02d}"} for i in range(40)] + [{**ROW, "title": "few", "gen": GEN[:5]}]
        train, test = c.split(rows)
        self.assertEqual((len(train), len(test)), (36, 4))
        self.assertFalse({r["title"] for r in train} & {r["title"] for r in test})
        self.assertEqual([len(x) for x in c.split(rows, 0)], [40, 0])

    def test_windows_leave_out_songs_and_pianists(self):
        notes = [[250 * i, 250 * i + 200, 72 + i % 7, 80, 1] for i in range(400)] + [[500 * i, 500 * i + 400, 48, 60, 0] for i in range(200)]
        with tempfile.TemporaryDirectory() as d:
            songs = [{"title": t, "artist": a, "held": held, "notes": notes}
                     for t, a, held in (("x", "A", False), ("y", "A", True), (h.HELD[0], "A", False), ("z - Take 2", "A", False), ("w (Live)", "B", False), ("v", "C", False))]
            for path, x in ((f"{d}/s.json", songs), (f"{d}/away.json", [{"title": "Z (Alternate)", "artist": "C"}])):
                with open(path, "w") as f:
                    json.dump(x, f)
            c.windows(f"{d}/s.json", f"{d}/w.json", 50, 2, f"{d}/away.json")
            with open(f"{d}/w.json") as f:
                got = json.load(f)
        self.assertEqual({s["title"] for s in got}, {"x", "w (Live)"})
        for s in got:
            self.assertEqual(len(s["at"]), 2)
            self.assertGreaterEqual(min(s["at"]), h.PROMPT_MS)
            self.assertGreaterEqual(s["at"][1] - s["at"][0], h.GEN_MS)


if __name__ == "__main__":
    unittest.main()
