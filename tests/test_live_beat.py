"""The live player with a record: notes on its beat, the model's time slower than the player's (scripts/beat.py, live_solo.py)."""
import math
import os
import random
import sys
import unittest

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"), os.path.dirname(os.path.abspath(__file__))]
import live_solo as s
import two_hand as h
from beat import Beat

try:
    import torch
except ImportError:
    torch = None
from test_live_solo import Pairs
from test_two_hand import Fake

TEMP = "0.7-0.9/0.6-0.9/0/70/0/0/0/60/30/0/16/0.2-1/0.65-1"


class BeatTest(unittest.TestCase):
    def test_taps(self):
        b = Beat(125)                                              # a beat is 480 ms
        self.assertIsNone(b.zero)
        for k, slip in enumerate((12, -15, 9, -6)):
            b.tap(1000 + 480 * k + slip)
        self.assertLess(abs(b.off(1000 + 480 * 50)), 1)
        self.assertAlmostEqual(b.near(1000 + 480 * 10 + 50) - (1000 + 480 * 10), 0, delta=1)
        self.assertAlmostEqual(b.near(1000 + 480 * 10 + 70) - (1000 + 480 * 10), 120, delta=1)
        self.assertAlmostEqual(b.after(1000 + 480 * 10 + 5) - (1000 + 480 * 10), 120, delta=1)

    def test_taps_around_the_seam(self):
        """Taps just before and just after a multiple of the beat do not average to the middle between two beats."""
        b = Beat(125)
        for t in (478, 962, 1438, 1922):
            b.tap(t)
        self.assertLess(abs(b.off(4800)), 2)

    def test_taps_a_minute_later_correct_the_tempo(self):
        """126 was typed in, 126.1 is played: alone it would be 47 ms off after a minute, at the end of two almost a sixteenth."""
        r, real, worst = random.Random(3), 60000 / 126.1, []
        for _ in range(200):
            b = Beat(126)
            for start in (0, 64, 128):
                for k in range(start, start + 4):
                    b.tap(500 + real * k + r.gauss(0, 12))
            worst.append(max(abs(b.off(500 + real * k)) for k in range(128, 260)))
        self.assertLess(sorted(worst)[180], s.BESIDE)

    def test_a_record_that_was_touched_keeps_its_tempo(self):
        """50 ms further on when the player taps again, as after a nudge of the platter: the tempo that was typed in was right."""
        r, real, worst = random.Random(5), 60000 / 126, []
        for _ in range(200):
            b = Beat(126)
            for start, moved in ((0, 0), (64, 50)):
                for k in range(start, start + 4):
                    b.tap(500 + moved + real * k + r.gauss(0, 12))
            worst.append(max(abs(b.off(550 + real * k)) for k in range(64, 196)))
        self.assertLess(sorted(worst)[180], s.BESIDE)

    def test_a_few_taps_do_not_bend_the_tempo(self):
        r, real, worst = random.Random(4), 60000 / 126, []
        for _ in range(200):
            b = Beat(126)
            for k in range(4):
                b.tap(500 + real * k + r.gauss(0, 15))
            worst.append(max(abs(b.off(500 + real * k)) for k in range(0, 130)))
        self.assertLess(sorted(worst)[180], s.BESIDE)

    def test_taps_after_a_long_while_still_correct_the_tempo(self):
        """125 typed in for 124.9: after two minutes the beat is 96 ms away, more than a sixth of one, and the taps before used to be thrown away."""
        r, real, good = random.Random(6), 60000 / 124.9, 0
        for _ in range(100):
            b = Beat(125)
            for start in (0, 250, 500):
                for k in range(start, start + 4):
                    b.tap(500 + real * k + r.gauss(0, 12))
            good += abs(60000 / b.gap - 124.9) < 0.03
        self.assertGreater(good, 90)

    def test_one_wrong_key_does_not_move_the_beat(self):
        for wrong in (120, 200, -150):
            b = Beat(125)
            for k in range(4):
                b.tap(480 * k)
            b.tap(480 * 40 + wrong)
            self.assertLess(abs(b.off(480 * 50)), 1)
            for k in range(60, 64):                                # meant, not a slip: the second one tells
                b.tap(480 * k + wrong)
            self.assertLess(abs(b.off(480 * 70 + wrong)), 1)

    def test_a_new_beginning(self):
        b = Beat(125)
        for k in range(4):
            b.tap(480 * k)
        b.tap(480 * 4 + 200)                                       # far off the others: the player means another beat
        self.assertLess(abs(b.off(200)), 1)
        b.tempo(128)
        self.assertIsNone(b.zero)
        self.assertRaises(ValueError, b.tempo, 0)


@unittest.skipUnless(torch, "torch가 필요함")
class FreshTest(unittest.TestCase):
    def test_a_figure_may_go_round_a_little(self):
        f = h.Fresh(Fake(), limit=5)
        self.assertEqual(f.stale([1, 2, 3, 4, 5, 6, 7, 8, 9]), set())
        self.assertEqual(f.stale([1, 2, 1, 2, 1, 2]), set())                          # four attacks repeat the two before them
        self.assertEqual(f.stale([1, 2, 1, 2, 1, 2, 1]), {2})
        self.assertEqual(f.stale([5, 5, 5, 5, 5, 5]), {5})
        self.assertEqual(f.stale([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5]), {6})
        self.assertEqual(f.stale([]), set())

    def test_the_note_is_not_drawn(self):
        m = Fake()
        f, logp = h.Fresh(m), torch.zeros(len(m.vocab))
        notes = [[k * 200 + d, k * 200 + 150, p, 80, 1] for k in range(7) for d, p in ((0, 62 + k % 2), (10, 60))]        # the thumb below does not count
        out = f(logp, notes)
        self.assertEqual({m.vocab[j][1] for j in range(len(m.vocab)) if out[j] == -math.inf}, {63})
        self.assertTrue(all(v == 0 for v in logp))
        self.assertIs(f(logp, notes[:4]), logp)

    def test_a_model_that_knows_one_note(self):
        class Stuck(Fake):
            def feed(self, tokens):
                lp = super().feed(tokens)
                lp[self.id[(h.INST[1], 64, 60)]] = 12.0
                return lp
        longest = {}
        for bpm in (None, 125):
            gen = sorted(session(Stuck(), 1.6 if bpm else 1, bpm)[0])
            tops = {}
            for n in gen:                                                              # a chord is something else: its other notes come after the choice
                k = next((t for t in tops if abs(t - n[0]) <= 30), n[0])
                tops[k] = -k if k in tops else n[2]
            line, best, run = [tops[t] for t in sorted(tops)], 0, 0
            for a, b in zip(line, line[1:]):
                run = run + 1 if a == b else 0
                best = max(best, run)
            longest[bpm] = best
        self.assertLessEqual(longest[125], 5)
        self.assertGreater(longest[None], 5)                                           # without a record nothing has changed


def session(model, pace, bpm=125, seed=0, late=0, seconds=14, zero=330.0, every=960, cost="4.5,6,14,15"):
    """A player who holds chords on the beat (`late` ms off), through run_virtual, whose clock is the model's. -> real ms"""
    beat = Beat(bpm) if bpm else None
    if beat:
        beat.zero = zero
    acts = sorted([(k, round((t + d) * pace), p, 70) for t in range(int(zero) + 960 + late, seconds * 1000, every) for k, d, p in
                   (("on", 0, 45), ("on", 6, 50), ("off", every - 200, 45), ("off", every - 190, 50))], key=lambda a: a[1])
    c = s.call_cost(cost)
    out, log = s.run_virtual(s.Plan(model, seed=seed, temp=TEMP, beat=beat, pace=pace), acts, seconds * pace, lambda n: c(n) * pace)
    return [[x[0] / pace, x[1] / pace, *x[3:]] for x in out], log, beat, sorted({a[1] / pace for a in acts if a[0] == "on"})


@unittest.skipUnless(torch, "torch가 필요함")
class LiveBeatTest(unittest.TestCase):
    def off_grid(self, out, beat, struck, slack=6):
        """Notes whose place is neither the beat's nor the left hand's."""
        return [x for x in out if abs(beat.near(x[1]) - x[1]) > slack and not any(abs(x[1] - t) <= 12 for t in struck)]

    def test_notes_are_on_the_beat(self):
        for model in (Fake, Pairs):
            for pace in (1, 1.6, 2):
                for seed in range(2):
                    out, log, beat, struck = session(model(), pace, seed=seed)
                    out = [x for x in out if x[1] > 1500]
                    self.assertGreater(len(out), 25, (model, pace))
                    self.assertEqual(self.off_grid(out, beat, struck), [], (model, pace, seed))

    def test_a_hand_a_little_late_or_early(self):
        """15 ms after the beat the solo sounds with the hand; 60 ms after it, on the next place."""
        for late in (-40, -15, 15, 60):
            out, log, beat, struck = session(Pairs(), 1.6, late=late)
            self.assertEqual(self.off_grid([x for x in out if x[1] > 1500], beat, struck), [], late)

    def test_without_a_beat_nothing_moves(self):
        a = session(Fake(), 1, bpm=None, seed=1)[0]
        beat = Beat(125)                                           # known tempo, but nobody has told where the beat lies
        acts = [("on", 1000, 45, 70), ("off", 1800, 45, 70)]
        x = s.run_virtual(s.Plan(Fake(), seed=1, temp=TEMP), acts, 6, s.call_cost("9.5,12.8,35,37"))[0]
        y = s.run_virtual(s.Plan(Fake(), seed=1, temp=TEMP, beat=beat), acts, 6, s.call_cost("9.5,12.8,35,37"))[0]
        self.assertEqual(x, y)
        self.assertTrue(a)

    def test_slower_time_gives_more_notes(self):
        n = {pace: sum(len({x[1] for x in session(Fake(), pace, seed=seed)[0]}) for seed in range(4)) for pace in (1, 2)}
        self.assertGreater(n[2], n[1] * 1.2)

    def test_it_sounds_in_time(self):
        """What is heard: a note comes HOLD after its place, as the left hand does, in the player's ms and not the model's."""
        for pace in (1, 1.6):
            out, log, *_ = session(Fake(), pace)
            wait = sorted(x[0] - x[1] for x in out)
            self.assertAlmostEqual(wait[len(wait) // 2], 30, delta=6)
            self.assertLess(wait[-1], 30 + s.LATE_MS + 6)

    def test_no_hole_where_a_place_lies_just_before_a_segment(self):
        """A note drawn at the start of a segment of 5 s belongs to a place at the end of the one before. It was thrown away, and with it
        everything up to the next segment."""
        class Even(Fake):
            """One note every 240 ms, and one at the very start of a segment."""
            def feed(self, tokens):
                super().feed(tokens)
                lp, at, new = torch.full((len(self.vocab),), -30.0), 0, True
                for t in self.seq[:self.n]:
                    at, new = (0, True) if t == "<T>" else (t[1], False) if t[0] == "onset" else (at, new)
                due = 0 if new else at + 190
                lp[self.rh if due < s.h.SEG else self.id["<T>"]] = 0.0
                for v in range(0, s.h.SEG, 10):
                    lp[self.id[("onset", v)]] = -abs(v - due) / 10
                lp[self.id[("dur", 100)]] = 0.0
                return lp
        for shift in (-60, -40, -20, -10, 0, 20):
            beat = Beat(126)
            beat.zero = (5000 + shift) / 1.6
            p = s.Plan(Even(), temp=TEMP, beat=beat, pace=1.6)
            p.calm = None                                          # its rests are holes too
            p.put([[0, 400, 48, 60, 0]])
            while p.step(12000) is not None:
                pass
            on = [e[0][0] for e in p.ev]
            self.assertEqual(on, sorted(on))
            self.assertLess(max(b - a for a, b in zip(on, on[1:])) / 1.6, 400, shift)

    def test_it_rests_and_thins_its_chords_over_held_chords(self):
        """Over one held chord a bar the rules of the free solo are off: bound to a beat it went on in sixteenths or in chords of four."""
        class Four(Fake):
            """Four notes at once, the next four 190 ms later, without end."""
            def feed(self, tokens):
                super().feed(tokens)
                lp, at, n = torch.full((len(self.vocab),), -30.0), 0, 0
                for t in reversed(self.seq[max(0, self.n - 40):self.n]):         # the last onset, and how many notes it has
                    if t == "<T>" or t[0] == "onset" and n and t[1] != at:
                        break
                    at, n = (t[1], n + 1) if t[0] == "onset" else (at, n)
                due = at if n % 4 else at + 190 if n else 0
                lp[self.rh if due < s.h.SEG else self.id["<T>"]] = 0.0
                for v in range(0, s.h.SEG, 10):
                    lp[self.id[("onset", v)]] = -abs(v - due) / 3
                lp[self.id[("dur", 100)]] = 0.0
                return lp

        def solo(calm, seed):
            beat = Beat(126); beat.zero = 0.0
            p = s.Plan(Four(), seed=seed, temp=TEMP, beat=beat, pace=1.6)
            self.assertEqual(p.calm, s.CALM)
            p.calm = p.calm if calm else None
            p.put([[0, 3000, 48, 60, 0]])
            while p.step(24000) is not None:
                pass
            runs, size = [1], []
            for a, b in zip([None] + [e[0][0] for e in p.ev if e[0][4]], [e[0][0] for e in p.ev if e[0][4]]):
                if a is not None and b - a <= 30:
                    size[-1] += 1
                    continue
                size.append(1)
                runs = [1] if a is None else runs[:-1] + [runs[-1] + 1] if b - a <= 350 else runs + [1]
            return runs, sum(size) / len(size)
        plain, calm = [solo(False, k) for k in range(2)], [solo(True, k) for k in range(2)]
        self.assertEqual({len(r) for r, _ in plain}, {1})                        # one line without end
        self.assertGreater(sum(len(r) for r, _ in calm), 3)
        self.assertLess(max(x for _, x in calm), min(x for _, x in plain) - .3)
        self.assertIsNone(s.Plan(Fake(), temp=TEMP).calm)

    def test_order(self):
        """The context stays in order of time, or the model would read nonsense."""
        for seed in range(4):
            beat = Beat(128); beat.zero = 77.0
            p = s.Plan(Fake(), seed=seed, temp=TEMP, beat=beat, pace=1.6)
            for k in range(60):
                p.step(400 + 180 * k)
            on = [e[0][0] for e in p.ev]
            self.assertEqual(on, sorted(on))
            self.assertGreater(len(on), 12)
            seq = [t for t in p.m.seq[:p.m.n] if t == "<T>" or t[0] == "onset"]
            last = -1
            for t in seq:
                last = -1 if t == "<T>" else t[1] if t[1] >= last else self.fail(seq)


if __name__ == "__main__":
    unittest.main()
