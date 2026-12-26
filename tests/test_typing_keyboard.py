"""Computer-keyboard MIDI input (scripts/typing_keyboard.py, #1581)."""
from __future__ import annotations

import unittest

from inference.control.live_chords import recognize
from scripts.typing_keyboard import PLACES, SPACE, WINDOW, Held, TypingKeyboard


class TypingKeyboardTest(unittest.TestCase):
    def test_keys_pressed_together_form_one_held_chord(self) -> None:
        kb = TypingKeyboard(chord_gap=0.15)
        ev = kb.press("z", 0.00) + kb.press("c", 0.03) + kb.press("b", 0.06)    # C3 E3 G3
        self.assertEqual(ev, [("note_on", 48), ("note_on", 52), ("note_on", 55)])
        self.assertEqual(recognize(kb.chord), "Cmaj7")
        self.assertTrue(all(p < 60 for p in kb.chord))                          # below the default split
        self.assertEqual(kb.due(5.0), [])                                       # chords do not time out

    def test_a_new_chord_gesture_releases_the_old_one(self) -> None:
        kb = TypingKeyboard(chord_gap=0.15)
        kb.press("x", 0.0); kb.press("v", 0.02); kb.press("n", 0.04)            # D F A
        ev = kb.press("b", 1.0)
        self.assertEqual(ev, [("note_off", 50), ("note_off", 53), ("note_off", 57), ("note_on", 55)])
        self.assertEqual(kb.press(" ", 1.5), [("note_off", 55)])

    def test_uppercase_and_repeats_inside_a_chord(self) -> None:
        kb = TypingKeyboard()
        self.assertEqual(kb.press("Z", 0.0) + kb.press("z", 0.05), [("note_on", 48)])

    def test_melody_notes_end_after_their_length_and_follow_octave_shift(self) -> None:
        kb = TypingKeyboard(melody_length=0.25)
        self.assertEqual(kb.press("q", 0.0), [("note_on", 60)])
        self.assertEqual(kb.due(0.2), [])
        self.assertEqual(kb.due(0.25), [("note_off", 60)])
        kb.press("]", 1.0)
        self.assertEqual(kb.press("w", 1.0), [("note_on", 74)])
        self.assertEqual(kb.press("w", 1.1), [("note_off", 74), ("note_on", 74)])   # restart, one off pending
        self.assertEqual(kb.due(2.0), [("note_off", 74)])

    def test_release_all_and_unknown_keys(self) -> None:
        kb = TypingKeyboard()
        kb.press("z", 0.0); kb.press("q", 0.0)
        self.assertEqual(kb.press("k", 0.1), [])
        self.assertEqual(sorted(kb.release_all()), [("note_off", 48), ("note_off", 60)])

    def test_window_keys_are_held_until_released(self) -> None:
        got = []
        held = Held(lambda kind, **x: got.append((kind, *x.values())), 61)
        for code, down in ((12, True), (14, True), (12, True), (40, True), (SPACE, True), (SPACE, True), (12, False), (12, False), (15, False)):
            held.key(code, down)                                                # Q E, Q repeats itself, K has no note, Space, Q up, R was not down
        self.assertEqual(got, [("note_on", 48, 61), ("note_on", 52, 61), ("control_change", 64, 127), ("note_off", 48, 0)])
        held.release_all()
        self.assertEqual(sorted(got[4:]), [("control_change", 64, 0), ("note_off", 52, 0)])
        self.assertEqual(held.down, set())

    def test_window_shows_what_the_keys_play(self) -> None:
        self.assertEqual(sorted(PLACES.values()), list(range(36, 68)))
        code = {**dict(zip("ASDFHGZXCV", range(10))), **dict(zip("BQWERYT123465=97-80]OU[IP", range(11, 36))), **dict(zip("LJ'K;\\,/NM.", range(37, 48)))}
        lines, shown = WINDOW.splitlines(), {}
        for first, top in ((1, 48), (7, 36)):                                   # letters above their names, black keys and white keys
            for row in (first, first + 2):
                for at, letter in enumerate(lines[row]):
                    if letter != " ":
                        shown[code[letter]] = lines[row + 1][at:at + 2].strip(), top
        names = "C C# D D# E F F# G G# A A# B".split()
        self.assertEqual(shown, {c: (names[p % 12], 48 if p >= 48 else 36) for c, p in PLACES.items()})


if __name__ == "__main__":
    unittest.main()
