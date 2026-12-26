import os
import random
import sys
import unittest
from unittest import mock

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")]
import pick
import two_hand as h


def line(seed, steps, ms=140, end=17000, start=0):
    """A right hand that moves by the given steps."""
    rng, p, out = random.Random(seed), 72, []
    for t in range(start, start + end, ms):
        p += rng.choice(steps)
        p = p if 60 <= p <= 90 else 72
        out.append([t, t + 100, p, 70, 1])
    return out


STEPS, LEAPS = (1, -1, 2, -2), (5, -5, 7, -7)


class PickTest(unittest.TestCase):
    def test_ear_tells_players_apart_on_music_it_has_not_heard(self):
        own, others = ([x for k in range(3) for x in pick.stretches(line(k + d, st, end=90000))] for d, st in ((0, STEPS), (10, LEAPS)))
        ear = pick.Ear(own, others)
        self.assertGreater(min(ear(pick.features(line(k, STEPS))) for k in range(50, 55)), max(ear(pick.features(line(k, LEAPS))) for k in range(50, 55)))

    def test_loudness_height_tempo_and_length_do_not_count(self):
        a = line(1, STEPS)
        b = [[t * 2, t * 2 + 60, p - 12, 30, 1] for t, _, p, _, _ in a]
        np.testing.assert_allclose(pick.features(a), pick.features(b))

    def test_a_key_struck_twice_at_once_is_left_out(self):
        a = line(1, STEPS)
        self.assertEqual(pick.once([*a, [a[5][0] + 40, a[5][0] + 90, a[5][2], 70, 1]]), a)
        self.assertIsNone(pick.features(a[:10]))

    def pairs(self, solos, harmony=lambda rh: 0.5, own_music=(), beat=lambda rh: 0.5):
        own = [{"notes": x} for x in [line(k, STEPS, end=90000) for k in range(3)] + list(own_music)]
        others = [{"notes": line(k + 10, LEAPS, end=90000)} for k in range(3)]
        rows = [[{"title": "a", "t0": 0, "left": [], "gen": x, "real": []}] for x in solos]
        with mock.patch.object(pick.j, "measure", lambda rh, lh, judge: {"harmony": harmony(rh), "melody": 0.5, "beat": beat(rh)}):
            return pick.pairs(own, others, None, {"harmony": 0.4, "melody": 0.4, "beat": 0.4}, rows)[0]

    def test_the_most_and_the_least_typical_solo_make_a_pair(self):
        good, bad = line(60, STEPS), line(61, LEAPS)
        got = self.pairs([bad, good])
        self.assertEqual([(x["real"], x["gen"]) for x in got], [(good, bad)])
        self.assertEqual({"title", "t0", "left", "real", "gen"}, set(got[0]))
        self.assertEqual(len(self.pairs([line(k, st) for k in range(60, 65) for st in (STEPS, LEAPS)])), pick.PER_HAND)

    def test_a_pair_does_not_teach_to_play_more_or_beside_the_harmony(self):
        good, bad = line(60, STEPS), line(61, LEAPS)
        self.assertEqual(self.pairs([good, line(61, LEAPS, ms=240)]), [])                        # far fewer notes
        self.assertEqual(self.pairs([good, bad], lambda rh: 0.1 if rh == good else 0.5), [])       # the better one fails the harmony
        self.assertEqual(self.pairs([good, bad], lambda rh: 0.5 if rh == good else 0.6), [])       # and the worse one fits it better
        self.assertEqual(self.pairs([good, bad], own_music=[good + line(99, STEPS, start=17000, end=60000)]), [])     # a copy of the player's own music
        self.assertEqual(len(self.pairs([good, bad], own_music=[line(99, STEPS, end=77000)])), 1)

    def test_a_pair_does_not_teach_to_leave_the_beat(self):
        good, bad = line(60, STEPS), line(61, LEAPS)
        for a, b, n in ((0.1, 0.5, 0), (0.5, 0.6, 0), (None, 0.5, 0), (0.5, 0.51, 1), (0.5, None, 1)):
            self.assertEqual(len(self.pairs([good, bad], beat=lambda rh: a if rh == good else b)), n)

    def test_hands_come_from_as_many_songs_and_none_that_is_kept_out(self):
        import json
        import tempfile
        both = h.order(line(1, STEPS, end=60000) + [[t, t + 200, 48, 60, 0] for t in range(0, 60000, 400)])
        songs = [{"title": f"t{i}", "artist": "x", "notes": both} for i in range(6)] + [{"title": h.HELD[0], "artist": "x", "notes": both}, {"title": "own", "artist": "me", "notes": both}]
        with tempfile.TemporaryDirectory() as d:
            json.dump(songs, open(f"{d}/s", "w"))
            json.dump(songs[:2], open(f"{d}/away", "w"))
            pick.hands(f"{d}/s", f"{d}/out", 48, f"{d}/away")
            got = json.load(open(f"{d}/out"))
        self.assertEqual(sorted(x["title"] for x in got), ["t2", "t3", "t4", "t5"])
        self.assertTrue(all(len(x["at"]) == 1 and x["at"][0] >= h.PROMPT_MS for x in got))


if __name__ == "__main__":
    unittest.main()
