"""Chord names of the drop tool (scripts/dj/chords.py)."""
import os
import sys
import unittest

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "dj")]
import chords as c


class ChordsTest(unittest.TestCase):
    def test_a_line_fills_the_bars(self):
        self.assertEqual(c.line("Am7 F C G", 9), ["Am7", "F", "C", "G"] * 2 + ["Am7"])
        self.assertEqual(c.line(" | am7 | % | f#min7, Bbmaj7 |", 5), ["Am7", "Am7", "F#m7", "Bbmaj7", "Am7"])

    def test_a_bar_holds_one_chord(self):
        """Read as three bars, the usual way of writing two chords in one would move all that follows."""
        self.assertEqual(c.line("C | | F", 3), ["C", "C", "F"])
        self.assertEqual(c.line("Am7 F C G", 4), ["Am7", "F", "C", "G"])
        for text, bars in (("Dm7 G7 | Cmaj7", 8), ("Am7 F C G", 3)):
            self.assertRaises(ValueError, c.line, text, bars)

    def test_spellings(self):
        for a, b in (("cM7", "Cmaj7"), ("D-7", "Dm7"), ("e♭", "Eb"), ("Bø", "Bm7b5"), ("G/b", "G/B"), ("NC", "N"), ("Amin", "Am"), ("Csus", "Csus4")):
            self.assertEqual(c.spelled(a), b)
            c.chord(b)
        for bad in ("H", "Am77", "", "C/", "코드"):
            self.assertRaises(ValueError, c.spelled, bad)

    def test_every_kind_is_named_from_its_keys(self):
        """In root position on every root the name comes back, but for those that share their notes with a simpler one."""
        for root, name in enumerate(c.NAMES):
            for kind, x in c.KINDS.items():
                got = c.named([48 + root + i + (12 if i == 2 and len(x) > 3 else 0) for i in x])
                self.assertEqual(c.chord(got)[:2], c.chord(name + kind)[:2], (name + kind, got))

    def test_hands(self):
        for keys, want in (([45, 55, 60, 64], "Am7"), ([43, 59, 62, 65], "G7"), ([41, 57, 60, 64], "Fmaj7"), ([52, 60, 67], "C/E"), ([48], None), ([48, 60], None), ([50, 53, 60, 64], "Dm9")):
            self.assertEqual(c.named(keys), want, keys)


if __name__ == "__main__":
    unittest.main()
