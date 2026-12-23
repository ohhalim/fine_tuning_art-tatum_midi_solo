import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")]
import solo_judge as j


def line(ps, step=120, t0=0):
    return [[t0 + i * step, t0 + i * step + step - 10, p, 70, 1] for i, p in enumerate(ps)]


class SoloJudgeTest(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(j.direction(line([60, 62, 64, 65, 64, 62, 60])), 3.0)
        self.assertEqual(j.direction(line([60, 62, 60, 62, 60])), 1.0)
        self.assertEqual(j.direction(line([60, 60, 62, 64])), 2.0)

    def test_liked_parts(self):
        run = [60 + (i % 12 if i // 12 % 2 == 0 else 12 - i % 12) + (i // 24) % 5 for i in range(400)]
        slow = [[60000 + i * 600, 60000 + i * 600 + 500, 60 + i % 3, 70, 1] for i in range(100)]
        lh = [[t, t + 400, 40 + t // 700 % 5, 60, 0] for t in range(0, 120000, 700)]
        parts = j.liked_parts({"notes": line(run) + slow + lh})
        self.assertEqual(len(parts), 1)
        self.assertLess(parts[0][1], 60000)

    def test_solo_parts_skip_chords_and_slow_themes(self):
        run = line([60 + i % 13 for i in range(200)], 150)                                   # 0-30 s
        slow = [[40000 + i * 700, 40600 + i * 700, 60 + i % 5, 70, 1] for i in range(60)]     # 40-82 s
        lh = [[t, t + 400, 40, 60, 0] for t in range(0, 90000, 700)]
        parts = j.solo_parts({"notes": run + slow + lh})
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0][0], 0)
        self.assertLess(parts[0][1], 45000)

    def test_plain_keeps_the_right_hand_and_the_performances(self):
        rh = line([60 + i % 13 for i in range(100)], 150)
        lh = [[t, t + 200, 40 + t // 400 % 5, 60, 0] for t in range(0, 15000, 400)]
        song = {"title": "a", "artist": "x", "notes": j.order(rh + lh)}
        with tempfile.TemporaryDirectory() as d:
            json.dump([song], open(d + "/a.json", "w"))
            j.plain(d + "/a.json", d + "/a.json", d + "/b.json", 1)
            got = json.load(open(d + "/b.json"))
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0]["notes"], song["notes"])
        self.assertEqual([n for n in got[1]["notes"] if n[4]], [n for n in song["notes"] if n[4]])
        on = sorted({n[0] for n in got[1]["notes"] if not n[4]})
        at = sorted({n[0] for n in lh})
        self.assertTrue(on and all(any(0 <= t - a <= 30 for a in at) for t in on))          # chords fall where the pianist played
        self.assertGreater(len({n[3] for n in got[1]["notes"] if not n[4]}), 1)             # and are not all equally loud

    def test_plain_with_beat_keeps_only_hands_that_play_together(self):
        def song(late):
            return {"title": f"x{late}", "artist": "B", "notes": sorted(
                [[k * 125 + late * (k % 4 == 0), k * 125 + 100, 60 + k % 12, 70, 1] for k in range(160) if k % 4 in (0, 1)]
                + [[k * 700, k * 700 + 600, 40, 60, 0] for k in range(28)])}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(j, "fits", lambda *_: True), \
                mock.patch.object(j, "shared_beat", lambda rh, lh: 0.3 if rh[0][0] == 0 else 0.1):
            json.dump([], open(d + "/a.json", "w"))
            json.dump([song(0), song(60)], open(d + "/b.json", "w"))
            json.dump({"harmony": [0.0] * 24}, open(d + "/m.json", "w"))
            j.plain(d + "/a.json", d + "/b.json", d + "/all.json", 1, d + "/m.json")
            j.plain(d + "/a.json", d + "/b.json", d + "/beat.json", 1, d + "/m.json", 0.22)
            self.assertEqual({s["title"] for s in json.load(open(d + "/all.json"))}, {"x0", "x60"})
            self.assertEqual({s["title"] for s in json.load(open(d + "/beat.json"))}, {"x0"})

    def test_block_left(self):
        lh = [[0, 200, 36, 60, 0], [10, 200, 52, 60, 0], [500, 700, 58, 60, 0], [1200, 1400, 41, 60, 0]]
        got = j.block_left(lh + line([72, 74, 76]))
        self.assertEqual([n for n in got if n[4]], line([72, 74, 76]))
        self.assertEqual([(n[0], n[2]) for n in got if not n[4]], [(0, 36), (0, 52), (0, 58), (1200, 41)])

    def test_far_chords_are_held(self):
        """One chord every 3 s lasts until the next one; the first version cut it off after a second."""
        lh = [[i * 100, i * 100 + 90, 40 + i % 3, 60, 0] for i in range(200)]
        got = [n for n in j.block_left(lh, 3000) if not n[4]]
        self.assertTrue(all(n[1] - n[0] > 2900 for n in got if n[0] < 17000))
        got = [n for n in j.block_left(lh, 3000, random.Random(0)) if not n[4]]
        self.assertTrue(all(n[1] - n[0] > 2900 and 0 <= n[0] % 3000 <= 30 for n in got if n[0] < 17000))

    def test_fold_keeps_pitch_classes_and_the_right_hand(self):
        lh = [[0, 900, 36, 60, 0], [5, 900, 52, 60, 0], [9, 900, 58, 60, 0], [1000, 1900, 41, 60, 0], [1000, 1900, 57, 60, 0]]
        got = j.fold(lh + line([72, 74, 76]))
        self.assertEqual([n for n in got if n[4]], line([72, 74, 76]))
        left = [n for n in got if not n[4]]
        self.assertEqual(sorted((n[0], n[2] % 12) for n in left), sorted((n[0], n[2] % 12) for n in lh))
        self.assertTrue(all(41 <= n[2] <= 64 for n in left))

    def test_fits_rejects_the_wrong_key(self):
        rng, w = random.Random(0), [0.0] * 24
        for i in (0, 4, 7, 10):
            w[(12 - i) % 12] = 3.0                                    # likes notes i semitones above a sounding one
        lh = [[t, t + 1900, 48, 60, 0] for t in range(0, 20000, 2000)]
        rh = line([72 + rng.choice((0, 4, 7, 10)) for _ in range(150)], 130)
        self.assertTrue(j.fits(j.order(lh + rh), w))
        self.assertFalse(j.fits(j.order(lh + [[*n[:2], n[2] + 1, *n[3:]] for n in rh]), w))

    def test_interval_counts_places_not_seeds(self):
        one = [i % 10 < 7 for i in range(30)]
        a, b = j.interval(one, range(30))
        self.assertTrue(a < 0.7 < b)
        self.assertEqual(j.interval(one * 3, list(range(30)) * 3), [a, b])       # the same outcome three times adds nothing
        c, d = j.interval([i % 10 < 7 for i in range(90)], range(90))
        self.assertLess(d - c, b - a)

    def test_frozen_notices_a_changed_file_or_measure(self):
        with tempfile.TemporaryDirectory() as d:
            f, rec = d + "/judge.json", d + "/frozen.json"
            open(f, "w").write("{}")
            j.freeze(rec, f)
            j.frozen(rec, f)
            with mock.patch.object(j, "NEED", 0.6), self.assertRaisesRegex(SystemExit, "measures"):
                j.frozen(rec, f)
            open(f, "w").write("{ }")
            with self.assertRaisesRegex(SystemExit, "judge.json"):
                j.frozen(rec, f)

    def test_loop(self):
        self.assertGreater(j.loop(line([60, 62, 64] * 6)), 0.7)
        self.assertLess(j.loop(line([60, 62, 65, 69, 67, 72, 71, 66])), 0.2)

    def test_harmony_prefers_the_key_it_was_fitted_on(self):
        rng = random.Random(0)
        rows, songs = [], []
        for _ in range(60):
            k = rng.randrange(12)
            lh = [[t, t + 900, 36 + k + p, 60, 0] for t in range(0, 8000, 1000) for p in (0, 16, 22)]
            rh = [[t, t + 100, 72 + k + rng.choice((0, 4, 7, 10)), 70, 1] for t in range(100, 8000, 130)]
            songs.append((rh, lh))
            rows += j.harmony_rows(rh, lh)
        w, _ = j.fit_harmony(rows, 150)
        s, rank = j.harmony(*songs[0], w)
        self.assertGreater(s, 0.5)
        self.assertEqual(rank, 0)
        self.assertLess(j.harmony([[*n[:2], n[2] + 1, *n[3:]] for n in songs[0][0]], songs[0][1], w)[0], 0)

    def test_melody_prefers_seen_moves(self):
        up = [line([60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77]) for _ in range(5)]
        c = [{" ".join(k.split()): dict(v) for k, v in d.items()} for d in j.fit_melody(up)]
        self.assertGreater(j.melody(up[0], c), j.melody(line([60, 71, 61, 73, 59, 70, 66, 75, 58, 77, 60]), c))

    def test_shared_beat(self):
        lh = [[t, t + 200, 48, 60, 0] for t in range(0, 17000, 613)]
        on = [[t + 10, t + 90, 70, 60, 1] for t in range(0, 17000, 613)]
        off = [[t + 240, t + 300, 70, 60, 1] for t in range(0, 17000, 613)]
        self.assertGreater(j.shared_beat(on, lh), 0.8)
        self.assertLess(j.shared_beat(off, lh), 0.3)

    def test_separable(self):
        r = np.random.default_rng(0)
        a = [{"x": float(v), "y": float(u)} for v, u in r.normal(0, 1, (60, 2))]
        b = [{"x": float(v) + 3, "y": float(u)} for v, u in r.normal(0, 1, (60, 2))]
        self.assertLess(j.separable(a[:30], a[30:], ["x", "y"]), 0.75)
        self.assertGreater(j.separable(a, b, ["x", "y"]), 0.9)


if __name__ == "__main__":
    unittest.main()
