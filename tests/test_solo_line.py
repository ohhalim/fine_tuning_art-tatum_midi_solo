"""Top line only (inference/control/solo_line.py)."""
from __future__ import annotations

import tempfile
import unittest
from unittest import mock

import pretty_midi

from inference.control import solo_line
from inference.control.solo_line import PhraseBreath, RegisterContinuity, render_block, solo_line_tokens, solo_with_comp_tokens, top_notes
from scripts.generate import encode_notes_simple
from scripts.run_continuous_jazz import main
from scripts.run_resident_model_probe import stage_a_musical_duration_ms, validate_generated_token_block
from scripts.style_distance import tokens_to_notes


def note(p, s, e, v=80):
    return pretty_midi.Note(velocity=v, pitch=p, start=s, end=e)


class SoloLineTest(unittest.TestCase):
    def block(self):
        # left-hand chord under a melody, then two melody notes; block is 0.94 s
        notes = [note(48, 0.0, 0.5), note(52, 0.0, 0.5), note(55, 0.01, 0.5), note(72, 0.0, 0.3),
                 note(74, 0.3, 0.6), note(76, 0.6, 0.9)]
        toks = encode_notes_simple(sorted(notes, key=lambda n: (n.start, n.pitch)))
        return toks + [255 + 4]                                  # rest to 0.94 s

    def test_only_the_top_line_remains_and_the_length_is_kept(self) -> None:
        toks = self.block()
        solo = solo_line_tokens(toks)
        self.assertEqual([n.pitch for n in tokens_to_notes(solo)], [72, 74, 76])
        self.assertEqual(stage_a_musical_duration_ms(solo), stage_a_musical_duration_ms(toks))
        self.assertTrue(validate_generated_token_block(solo, lookahead_ms=940, allow_rest_bar=True)["valid"])

    def test_top_notes_are_monophonic(self) -> None:
        kept = top_notes([note(72, 0.0, 0.5), note(74, 0.2, 0.6), note(60, 0.21, 0.4)])
        self.assertEqual([(n.pitch, n.start, n.end) for n in kept], [(72, 0.0, 0.2), (74, 0.2, 0.6)])

    def test_comp_adds_the_voicing_but_never_a_pitch_the_line_plays(self) -> None:
        comp = [note(48, 0.0, 0.56, 56), note(55, 0.0, 0.56, 56), note(74, 0.0, 0.56, 56)]
        out = solo_with_comp_tokens(self.block(), comp)
        pitches = sorted(n.pitch for n in tokens_to_notes(out))
        self.assertEqual(pitches, [48, 55, 72, 74, 76])                  # comp 74 dropped: overlaps the line's 74
        self.assertEqual(stage_a_musical_duration_ms(out), stage_a_musical_duration_ms(self.block()))
        self.assertTrue(validate_generated_token_block(out, lookahead_ms=940, allow_rest_bar=True)["valid"])

    def test_comp_pitch_the_line_plays_later_is_kept(self) -> None:
        # comp 76 at 0.0-0.25 does not overlap the line's 76 at 0.6-0.9
        out = solo_with_comp_tokens(self.block(), [note(76, 0.0, 0.25, 56)])
        self.assertEqual(sorted(n.pitch for n in tokens_to_notes(out)), [72, 74, 76, 76])
        self.assertTrue(validate_generated_token_block(out, lookahead_ms=940, allow_rest_bar=True)["valid"])

    def test_comp_needs_solo_line(self) -> None:
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            main(["--output-dir", d, "--checkpoint", "x.pt", "--conditioning-midi", "p.mid", "--chord-primer",
                  "--chord-blocks-per-bar", "2", "--comp"])

    def test_invalid_raw_blocks_stay_invalid_so_the_fallback_plays(self) -> None:
        # Astra's reproduction: duplicate note_on / orphan note_off became valid after the rewrite.
        stats = {}
        for raw in ([376, 60, 60, 349, 188], [376, 60, 349, 188, 188]):
            self.assertTrue(validate_generated_token_block(solo_line_tokens(raw), lookahead_ms=940,
                                                           allow_rest_bar=True)["valid"])   # the old trap
            out = render_block(raw, lookahead_ms=940, stats=stats)
            self.assertEqual(out, raw)
            self.assertFalse(validate_generated_token_block(out, lookahead_ms=940, allow_rest_bar=True)["valid"])
        self.assertEqual(stats, {"raw_invalid": 2})

    def test_valid_raw_blocks_are_rendered_and_counted(self) -> None:
        stats = {}
        out = render_block(self.block(), lookahead_ms=940, stats=stats)
        self.assertEqual([n.pitch for n in tokens_to_notes(out)], [72, 74, 76])
        self.assertEqual(stats, {"rendered": 1})

    def test_a_rewrite_that_fails_validation_plays_the_raw_block(self) -> None:
        stats = {}
        with mock.patch.object(solo_line, "solo_line_tokens", return_value=[60]):
            out = render_block(self.block(), lookahead_ms=940, stats=stats)
        self.assertEqual(out, self.block())
        self.assertEqual(stats, {"rendered_invalid": 1})

    def test_rest_blocks_are_left_alone(self) -> None:
        self.assertEqual(solo_line_tokens([255 + 94]), [255 + 94])

    def test_flag_needs_the_sub_block_path(self) -> None:
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            main(["--output-dir", d, "--checkpoint", "x.pt", "--conditioning-midi", "p.mid", "--solo-line"])


if __name__ == "__main__":
    unittest.main()


class PhraseBreathTest(unittest.TestCase):
    def run_line(self, n, ioi=0.1, max_notes=4, block=1.0):
        breath = PhraseBreath(max_notes, rest_s=0.4)
        line = [note(60 + k % 5, k * ioi, k * ioi + ioi) for k in range(n)]
        kept = []
        for b in range(int(n * ioi / block) + 1):                          # split across blocks
            part = [note(x.pitch, x.start - b * block, x.end - b * block) for x in line
                    if b * block <= x.start < (b + 1) * block]
            kept += [round(b * block + x.start, 2) for x in breath(part, b * block)]
        return kept, breath

    def test_a_rest_follows_max_notes_even_across_blocks(self) -> None:
        kept, breath = self.run_line(12, max_notes=4)
        # 4 notes (0.0-0.3) end at 0.4; starts before 0.8 drop; the block boundary at 1.0 keeps the count
        self.assertEqual(kept, [0.0, 0.1, 0.2, 0.3, 0.8, 0.9, 1.0, 1.1])
        self.assertEqual(breath.dropped, 4)

    def test_a_natural_rest_resets_the_count(self) -> None:
        breath = PhraseBreath(3, rest_s=0.4)
        notes = [note(60, 0.0, 0.1), note(62, 0.1, 0.2), note(64, 0.6, 0.7), note(65, 0.7, 0.8), note(67, 0.8, 0.9)]
        self.assertEqual(len(breath(notes, 0.0)), 5)                       # gap 0.4 s after two notes
        self.assertEqual(breath.dropped, 0)

    def test_render_with_breath_stays_valid_and_keeps_length(self) -> None:
        toks = SoloLineTest().block()
        out = render_block(toks, lookahead_ms=940, line_filter=lambda ns: PhraseBreath(1)(ns, 0.0))
        self.assertEqual([n.pitch for n in tokens_to_notes(out)], [72])
        self.assertEqual(stage_a_musical_duration_ms(out), stage_a_musical_duration_ms(toks))
        empty = solo_line_tokens(toks, line_filter=lambda ns: [])
        self.assertEqual(tokens_to_notes(empty), [])
        self.assertEqual(stage_a_musical_duration_ms(empty), stage_a_musical_duration_ms(toks))


class BreathWithCompTest(unittest.TestCase):
    """#1627 review H1: the comp path ignored the breath filter."""

    def line_block(self):
        toks = encode_notes_simple([note(60 + k, k * 0.1, k * 0.1 + 0.1) for k in range(8)])
        return toks + [255 + 20]                                 # rest to 1.0 s

    def test_breath_drops_the_same_notes_with_and_without_comp(self) -> None:
        counts = {}
        for comp in (None, [note(36, 0.0, 0.25, 56), note(52, 0.0, 0.25, 56)]):
            breath = PhraseBreath(3)
            out = render_block(self.line_block(), lookahead_ms=1000, comp_notes=comp,
                               line_filter=lambda ns, b=breath: b(ns, 0.0))
            solo = [n for n in tokens_to_notes(out) if n.pitch >= 55]
            counts[comp is None] = (len(solo), breath.dropped)
            self.assertEqual(stage_a_musical_duration_ms(out), 1000)
        self.assertEqual(counts[False], counts[True])            # comp changes nothing in the line
        self.assertGreater(counts[True][1], 0)
        self.assertEqual(sum(counts[True]), 8)

    def test_filter_runs_once_per_block(self) -> None:
        calls = []
        render_block(self.line_block(), lookahead_ms=1000, comp_notes=[note(36, 0.0, 0.25, 56)],
                     line_filter=lambda ns: calls.append(1) or ns)
        self.assertEqual(len(calls), 1)


class CompTraceTest(unittest.TestCase):
    """Planned vs emitted comp and why notes were dropped (#1647 review M1)."""

    def block(self):
        return SoloLineTest().block()                 # top line 72 (0-0.3), 74 (0.3-0.6), 76 (0.6-0.9); 0.94 s

    def test_normal_case_emits_everything(self) -> None:
        trace = {}
        render_block(self.block(), lookahead_ms=940, comp_notes=[note(53, 0.0, 0.3, 50), note(59, 0.0, 0.3, 50)],
                     trace=trace)
        self.assertEqual((len(trace["planned"]), len(trace["emitted"]), trace["dropped"], trace["outcome"]),
                         (2, 2, {}, "rendered"))

    def test_solo_on_the_comp_third_drops_it_with_a_reason(self) -> None:
        trace = {}
        render_block(self.block(), lookahead_ms=940, comp_notes=[note(74, 0.2, 0.5, 50), note(53, 0.2, 0.5, 50)],
                     trace=trace)
        self.assertEqual(trace["dropped"], {"same_pitch_overlap": 1})
        self.assertEqual([r[0] for r in trace["emitted"]], [53])

    def test_past_block_end_and_clip(self) -> None:
        trace = {}
        render_block(self.block(), lookahead_ms=940, comp_notes=[note(53, 0.95, 1.2, 50), note(55, 0.8, 1.5, 50)],
                     trace=trace)
        self.assertEqual(trace["dropped"], {"past_block_end": 1})
        self.assertEqual(trace["clipped"], 1)

    def test_invalid_raw_emits_no_comp(self) -> None:
        trace = {}
        render_block([256 + 99] * 3, lookahead_ms=500, comp_notes=[note(53, 0.0, 0.3, 50)], trace=trace)
        self.assertEqual((trace["outcome"], trace["emitted"]), ("raw_invalid", []))


class GridProvenanceTest(unittest.TestCase):
    """Comp at beat fractions must not move the solo; emitted comp is in the output 1:1 (#1649 review)."""

    def test_solo_unchanged_and_comp_exact_on_random_blocks(self) -> None:
        import random
        from inference.control.comping import comp_half
        rng = random.Random(0)
        for trial in range(60):
            t, solo = 0.0, []
            while True:                                          # model-like: times on the 10 ms grid
                t = round(t + rng.choice([0.07, 0.12, 0.23, 0.05]), 2)
                if t >= 0.9:
                    break
                solo.append(note(rng.randrange(66, 84), t, round(min(t + rng.choice([0.05, 0.1]), 0.93), 2)))
            toks = encode_notes_simple(solo) + [255 + 3]         # pad toward the 0.9375 s block
            hits, _ = comp_half(rng.choice(["Dm7", "G7", "Cmaj7", "Bb7"]), block=trial, bpm=128, seed=1,
                                state={"chord": None})
            comp = [note(p, s0, e0, v) for p, s0, e0, v in hits]
            trace = {}
            out = solo_with_comp_tokens(toks, comp, trace=trace)
            dec = tokens_to_notes(out)
            alone = tokens_to_notes(solo_line_tokens(toks))
            key = lambda n: (n.pitch, round(n.start, 3), round(n.end, 3), n.velocity // 4)
            self.assertEqual(sorted(key(n) for n in dec if n.pitch >= 66), sorted(key(n) for n in alone), trial)
            got = sorted((n.pitch, round(n.start, 3), round(n.end, 3)) for n in dec if n.pitch < 66)
            self.assertEqual(got, sorted((p, round(s0, 3), round(e0, 3)) for p, s0, e0, _ in trace["emitted"]), trial)


class RegisterContinuityTest(unittest.TestCase):
    def test_octave_nearest_to_previous_last_note_keeping_intervals(self) -> None:
        rc = RegisterContinuity()
        a = rc([note(72, 0.0, 0.1), note(76, 0.1, 0.2)])                 # first block: unchanged
        self.assertEqual([n.pitch for n in a], [72, 76])
        b = rc([note(62, 0.0, 0.1), note(65, 0.1, 0.2), note(60, 0.2, 0.3)])   # starts 14 below 76
        self.assertEqual([n.pitch for n in b], [74, 77, 72])            # +12: first note 2 from 76
        self.assertEqual(rc.shifts, {0: 1, 1: 1})

    def test_range_limits_the_move(self) -> None:
        rc = RegisterContinuity(low=55, high=88)
        rc([note(86, 0.0, 0.1)])
        b = rc([note(70, 0.0, 0.1), note(80, 0.1, 0.2)])                # +12 would put 80 at 92 > 88
        self.assertEqual([n.pitch for n in b], [70, 80])


class ShellVoicingTest(unittest.TestCase):
    def test_root_third_seventh_without_seconds(self) -> None:
        from inference.control.solo_line import shell_voicing
        self.assertEqual(shell_voicing("Dm7"), [38, 53, 60])      # D2 F3 C4
        self.assertEqual(shell_voicing("G7"), [43, 53, 59])       # G2 F3 B3
        self.assertEqual(shell_voicing("Cmaj7"), [36, 52, 59])    # C2 E3 B3
        for ch in ("Dbmaj7", "Gb7", "Bbm7b5", "Abm7", "E7"):
            v = shell_voicing(ch)
            upper = v[1:]
            self.assertTrue(all(b - a >= 3 for a, b in zip(upper, upper[1:])), (ch, v))
