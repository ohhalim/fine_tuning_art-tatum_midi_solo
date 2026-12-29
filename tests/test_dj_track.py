"""scripts/dj/track.py on sounds whose notes are known. No audio files, no ffmpeg."""
import json
import os
import sys
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy가 필요함") from None

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "dj")]
import solo  # noqa: E402
import track  # noqa: E402

BPM = 125.0
BEAT = 60 / BPM
LINE = [("F", (65, 69, 72), 41), ("Dm", (62, 65, 69), 38), ("Bb", (62, 65, 70), 46), ("C", (64, 67, 72), 36)]        # one bar each


def tone(midi, seconds, off=0.0, harmonics=6):
    t = np.arange(int(seconds * track.RATE)) / track.RATE
    f = 440 * 2 ** ((midi + off - 69) / 12)
    return sum(np.sin(2 * np.pi * f * h * t) / h ** 1.3 for h in range(1, harmonics + 1) if f * h < 10000) * np.minimum(1, np.minimum(t, seconds - t) / 0.01)


def kick(end=61.7):
    """Falls to `end` Hz: a B, as many are."""
    t = np.arange(int(0.3 * track.RATE)) / track.RATE
    return np.sin(2 * np.pi * (end * t + 6 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.09)


def song(bars, off=0.0, chords=True, drums=True):
    x = np.zeros(int((bars * 4 * BEAT + 0.5) * track.RATE))
    rng = np.random.default_rng(0)

    def put(y, at, gain):
        a = int(at * track.RATE)
        x[a:a + len(y)] += gain * y[:len(x) - a]
    for bar in range(bars):
        _, keys, low = LINE[bar % 4]
        if chords:
            for k in keys:
                put(tone(k, 4 * BEAT, off), bar * 4 * BEAT, 0.1)
        for beat in range(4):
            at = (bar * 4 + beat) * BEAT
            if chords:
                put(tone(low, BEAT / 2, off), at + BEAT / 2, 0.3)
            if drums:
                put(kick(), at, 0.8)
                hat = rng.normal(size=int(0.05 * track.RATE))
                put(np.diff(hat, append=0) * np.exp(-np.arange(len(hat)) / 300), at + BEAT / 2, 0.15)
    return (x + 1e-4 * rng.normal(size=len(x))).astype(np.float32)


def analyse(x, grid=True):
    beats = int((len(x) / track.RATE - 0.5) / BEAT)
    with mock.patch.object(track, "decode", lambda path: x), mock.patch.object(track, "lead", lambda path: 0.0):
        return track.analyse("x.wav", [[k * BEAT * 1000, k % 4 + 1, BPM] for k in range(beats)] if grid else None)


class WholeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.high = analyse(song(16)), analyse(song(16, off=0.35))
        cls.drums = analyse(song(16, chords=False))

    def test_form(self):
        a = self.a
        self.assertEqual(json.loads(json.dumps(a)), a)
        self.assertGreaterEqual(a["version"], 3)
        for k in ("chords", "pitch", "bass", "notes", "trust", "use"):
            self.assertEqual(len(a[k]), len(a["bars"]), k)
        for row in a["pitch"]:
            self.assertEqual((len(row), max(row), min(row) >= 0), (12, 99, True))
        for seven, use in zip(a["notes"], a["use"]):
            self.assertEqual((len(set(seven)), set(use) <= set(seven)), (7, True))
        for name in a["chords"]:
            solo.chord(name)                                   # raises on a name the solo does not know

    def test_key_notes_bass_and_chords_under_a_kick_on_b(self):
        for a in (self.a, self.high):
            self.assertIn(a["key"], ("F", "Dm"))
            self.assertEqual({frozenset(n) for n in a["notes"]}, {frozenset((5, 7, 9, 10, 0, 2, 4))})
            self.assertEqual(a["bass"][4:12], [low % 12 for _, _, low in LINE] * 2)
            for (name, keys, _), got, row in zip(LINE * 2, a["chords"][4:12], a["pitch"][4:12]):
                self.assertEqual(solo.chord(got)[0], solo.chord(name)[0])
                self.assertEqual({int(i) for i in np.argsort(row)[-3:]}, {k % 12 for k in keys})

    def test_tuning(self):
        self.assertAlmostEqual(self.a["tuning"], 0, delta=0.05)
        self.assertAlmostEqual(self.high["tuning"], 0.35, delta=0.05)

    def test_drums_alone_are_not_trusted(self):
        a = self.drums
        self.assertLess(max(a["trust"]), track.SURE)
        self.assertLess(max(len(u) for u in a["use"]), 7)
        self.assertEqual(a["tuning"], 0)


class PartTest(unittest.TestCase):
    def test_noise_favours_no_note(self):
        """Version 2 put three times as much of a flat spectrum on B as on E in the bass, and called many tracks B."""
        c, b = np.zeros(12), np.zeros(12)
        for seed in range(4):
            x = np.random.default_rng(seed).normal(size=40 * track.RATE).astype(np.float32) * 0.1
            beats = list(np.arange(0, 39000, 480.0))
            got = track.heard(track.held(x, beats), track.deep(x, beats))
            c, b = c + got[0].mean(0), b + got[1].mean(0)
        self.assertLess(c.max() / c.min(), 1.25)
        self.assertLess(b.max() / b.min(), 1.8)

    def test_keys(self):
        for k in range(12):
            for profile, mode in ((track.MAJOR, "maj"), (track.MINOR, "min")):
                scale = [(k + i) % 12 for i in ((0, 2, 4, 5, 7, 9, 11) if mode == "maj" else (0, 2, 3, 5, 7, 8, 10))]
                v = np.array([np.roll(profile, k)[i] if i in scale else 0.3 for i in range(12)])
                self.assertEqual(track.key_of(v, np.eye(12)[k])[:2], (k, mode))

    def test_advice(self):
        v = np.array([5, 0, 3, 0, 4, 2, 0, 5, 0, 3, 0, 2], float)
        notes, trust, use = track.advice(np.tile(v, (6, 1)), v, 0)
        self.assertEqual(set(notes[0]), {0, 2, 4, 5, 7, 9, 11})
        self.assertGreater(trust[0], track.SURE)
        self.assertEqual(use, notes)
        notes, trust, use = track.advice(np.ones((6, 12)), np.ones(12), 3)
        self.assertLess(trust[0], track.UNSURE)
        self.assertEqual(use[0], [3, 10])

    def test_chords(self):
        def row(*pcs):
            return np.array([1.0 if i in pcs else 0.02 for i in range(12)])
        c = np.array([row(0, 4, 7)] * 2 + [row(9, 0, 4)] * 2 + [row(2, 9)] * 2 + [np.zeros(12)] * 2)
        b = np.array([row(0)] * 2 + [row(9)] * 2 + [row(2)] * 2 + [np.zeros(12)] * 2)
        q = track.odds(np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1.0]))
        self.assertEqual(track.chords(c, b, q), ["C", "C", "Am", "Am", "D5", "D5", "N", "N"])

    def test_silence(self):
        a = analyse(np.zeros(int(20 * track.RATE), np.float32))
        self.assertEqual(set(a["chords"]), {"N"})
        self.assertEqual(set(a["bass"]), {None})
        self.assertEqual(max(map(max, a["pitch"])), 0)
        self.assertLess(max(a["trust"]), track.UNSURE)


if __name__ == "__main__":
    unittest.main()
