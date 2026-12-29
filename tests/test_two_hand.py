import math
import os
import random
import sys
import unittest

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")]
import two_hand as h

try:
    import torch
except ImportError:
    torch = None


class Fake:
    """Vocabulary and an always-uniform model; records what it was fed."""

    def __init__(self, bias=None):
        self.torch = torch
        self.vocab = [(i, p, 60) for i in h.INST for p in range(60, 66)] + [("onset", v) for v in range(0, h.SEG, 10)]
        self.vocab += [("dur", 100), ("dur", 200), "<T>", "<S>", ("prefix", "instrument", "piano"), ("prefix", "genre", "jazz")]
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.lh, self.rh = list(range(6)), list(range(6, 12))
        self.seq, self.n, self.bias = [], 0, bias or {}

    def reset(self):
        self.seq, self.n = [], 0

    def feed(self, tokens):
        self.seq = self.seq[:self.n] + list(tokens)
        self.n = len(self.seq)
        lp = torch.zeros(len(self.vocab))
        lp[self.id["<T>"]] = -4.0                       # a pause to the next segment is rare
        if isinstance(tokens[-1], tuple) and tokens[-1][0] in h.INST:      # onsets soon after the last one
            prev = next((t[1] for t in reversed(self.seq[:-1]) if t[0] == "onset" or t == "<T>"), 0) if len(self.seq) > 1 else 0
            prev = prev if isinstance(prev, int) else 0
            for v in range(0, h.SEG, 10):
                lp[self.id[("onset", v)]] = -abs(v - prev - 150) / 50
        return lp

    def cut(self, n):
        self.n = n


class TwoHandTest(unittest.TestCase):
    def test_split_chords_and_line(self):
        notes = []
        for b in range(8):
            notes += [[b * 1000, b * 1000 + 400, p, 60] for p in (48, 52, 57)]
            notes += [[b * 1000 + k * 125, b * 1000 + k * 125 + 100, 72 + (k * 2) % 7, 70] for k in range(8)]
        got = h.split_hands(notes)
        self.assertEqual(len(got), len(notes))
        self.assertTrue(all(n[4] == (n[2] >= 72) for n in got))

    def test_split_follows_a_low_right_hand(self):
        line = [[k * 150, k * 150 + 120, 76 - k, 70] for k in range(26)]              # runs down to 51
        bass = [[k * 600, k * 600 + 500, 36 + k % 3, 60] for k in range(7)]
        got = h.split_hands(line + bass)
        self.assertGreater(sum(n[4] for n in got if n[2] > 45) / 26, 0.9)
        self.assertFalse(any(n[4] for n in got if n[2] < 45))

    def test_tokens_cross_segments(self):
        toks = h.to_tokens([[1000, 1200, 60, 64, 0], [12030, 12500, 72, 88, 1]], 1000)
        self.assertEqual(toks[3:], [("piano", 60, 60), ("onset", 0), ("dur", 200), "<T>", "<T>",
                                    ("guitar", 72, 90), ("onset", 1030), ("dur", 470)])

    def test_window_fits(self):
        ns = [[i * 700, i * 700 + 50, 60, 60, i % 2] for i in range(900)]
        part, t0 = h.window(ns, random.Random(1), 200)
        self.assertLessEqual(len(h.to_tokens(part, t0)), 200)
        self.assertGreater(len(h.to_tokens(part, t0)), 190)

    def test_a_window_that_begins_inside_a_chord_keeps_it_together(self):
        ns = [[1008, 1200, 40, 60, 0], [1003, 1200, 50, 60, 0], [1001, 1200, 70, 60, 1], [1500, 1700, 72, 60, 1]]
        self.assertEqual([t[1] if t[0] == "onset" else t for t in h.to_tokens(*h.window(ns, None, start=0)) if t[0] == "onset" or t == "<T>"], [0, 0, 0, 500])

    @unittest.skipUnless(torch, "torch missing")
    def test_generate_keeps_real_left_and_never_looks_ahead(self):
        prompt = [[1000, 1200, 60, 60, 0], [1500, 1700, 64, 60, 1]]
        left = [[4000, 4300, 61, 60, 0], [9000, 9300, 62, 60, 0], [12500, 12900, 63, 60, 0]]
        m = Fake()
        a = h.generate(m, prompt, left, 1000, 15000, seed=3)
        self.assertTrue(a and all(n[4] == 1 and 1500 <= n[0] < 15000 for n in a))
        self.assertEqual([n[0] for n in a], sorted(n[0] for n in a))
        seq = m.seq[:m.n]
        fed = [seq[i + 1] for i, t in enumerate(seq) if t[0] == "piano"]
        self.assertEqual([t[1] for t in fed], [0, 3000, 3000, 1500])                  # prompt note + the three real ones
        changed = [left[0], [9000, 9900, 65, 60, 0], [11000, 11100, 60, 60, 0]]        # the future differs from 9 s on
        b = h.generate(Fake(), prompt, changed, 1000, 15000, seed=3)
        self.assertEqual([n for n in a if n[0] < 9000], [n for n in b if n[0] < 9000])

    def test_live_lengths_change_only_left_lengths(self):
        ns = [[i * 100, i * 100 + 50 * (1 + i % 5), 60 + i % 7, 60, i % 2] for i in range(40)]
        got = [h.live_lengths(ns, random.Random(k)) for k in range(12)]
        self.assertTrue(any(g == ns for g in got) and any(g != ns for g in got))
        for g in got:
            self.assertEqual([n for n in g if n[4]], [n for n in ns if n[4]])
            self.assertEqual([[n[0], *n[2:]] for n in g], [[n[0], *n[2:]] for n in ns])

    def test_next_event_matches_the_conditional_distribution(self):
        """Token A is meant for 100 ms, token B for 900 ms. Given silence until 500 ms only B is plausible."""
        class Two(Fake):
            def feed(self, tokens):
                lp = super().feed(tokens)
                if isinstance(tokens[-1], tuple) and tokens[-1][0] in h.INST:
                    at = 100 if tokens[-1][1] == 60 else 900
                    for v in range(0, h.SEG, 10):
                        lp[self.id[("onset", v)]] = -abs(v - at) / 5
                return lp
        m = Two()
        m.feed(["<S>"])
        lp = torch.full((len(m.vocab),), -math.inf)
        lp[6], lp[7] = math.log(0.9), math.log(0.1)
        onset = {v: m.id[("onset", v)] for v in range(0, h.SEG, 10)}
        gen = torch.Generator().manual_seed(0)
        for lo, least in ((0, 0), (500, 60)):
            got = []
            for _ in range(60):
                got.append(h.next_event(torch, m, lp, [6, 7], onset, 0, lo, gen)[:2])
                m.cut(1)
            self.assertTrue(all(s >= lo for _, s in got))
            b = sum(t[1] == 61 for t, _ in got)
            self.assertGreaterEqual(b, least) if lo else self.assertLess(b, 15)

    def test_rest_of_a_chord_does_not_silence_the_right_hand(self):
        """The model expects more of the chord now (.4), a left-hand note later (.1), the right hand now (.3) or nothing (.2)."""
        class Chord(Fake):
            def feed(self, tokens):
                lp = super().feed(tokens)
                if isinstance(tokens[-1], tuple) and tokens[-1][0] in h.INST:
                    lp[[self.id[("onset", v)] for v in range(0, h.SEG, 10)]] = -50.0
                    lp[self.id[("onset", 0)]] = 0.0
                    if tokens[-1][0] == h.INST[0]:
                        lp[self.id[("onset", 0)]], lp[self.id[("onset", 300)]] = math.log(0.8), math.log(0.2)
                return lp
        m = Chord()
        m.feed(["<S>"])
        lp, T = torch.full((len(m.vocab),), -math.inf), m.id["<T>"]
        lp[[0, 1]], lp[6], lp[T] = math.log(0.25), math.log(0.3), math.log(0.2)
        onset, gen = {v: m.id[("onset", v)] for v in range(0, h.SEG, 10)}, torch.Generator().manual_seed(0)
        for chord, want in ((None, (0.4, 0.1, 0.3, 0.2)), (40, (0, 1 / 6, 1 / 2, 1 / 3)), (h.SEG + 20, (0, 0, 3 / 5, 2 / 5))):
            n = [0] * 4
            for _ in range(600):
                tok, s, _ = h.next_event(torch, m, lp, [0, 1, 6, T], onset, 0, 0, gen, chord=chord)
                m.cut(1)
                n[3 if tok == "<T>" else 2 if tok[0] == h.INST[1] else int(s > 0)] += 1
            for a, b in zip(n, want):
                self.assertAlmostEqual(a / 600, b, delta=0.07)

    def test_lock_pulls_a_late_line_onto_the_beat(self):
        """Right hand plays every 150 ms but starts 60 ms late against a left hand every 600 ms."""
        def run(gain):
            lock, t, k, off = h.Lock(gain), 60, 0, []
            while t < 12000:
                while k * 600 <= t:
                    lock.left(k * 600)
                    k += 1
                t = lock.right(t, 0)
                off.append(min(t % 600, 600 - t % 600))
                t += 150
            return [x for x in off if x < 75]
        self.assertGreater(sum(run(0.0)[-10:]) / 10, 50)
        self.assertLess(sum(run(0.5)[-10:]) / 10, 20)

    def test_heat_follows_how_busy_the_left_hand_is(self):
        def at(gap, now=20000, chord=(0,)):
            return h.heat((0.7, 0.9), sorted((t + d for t in range(0, 30000, gap) for d in chord), reverse=True), now)
        self.assertEqual(h.heat(0.8, [1, 2], 5), 0.8)
        self.assertAlmostEqual(at(400), 0.7)
        self.assertAlmostEqual(at(2000), 0.9)
        self.assertAlmostEqual(at(2000, chord=(0, 10, 20, 30)), 0.9)                       # four notes, one chord
        self.assertAlmostEqual(at(1000, chord=(0, 30, 60, 90)), at(1000))                    # a rolled chord is one chord
        self.assertTrue(0.75 < at(667) < 0.85)
        self.assertAlmostEqual(h.heat((0.7, 0.9), [], 1000), 0.9)
        busy_later = sorted([*range(0, 10000, 2000), *range(10000, 20000, 300)], reverse=True)
        self.assertAlmostEqual(h.heat((0.7, 0.9), busy_later, 9000), 0.9)                  # what comes later is not known yet

    def test_new_key_moves_both_hands_at_a_left_hand_chord(self):
        ns = h.order([[t * 500 + d, t * 500 + 400, p, 60, 0] for t in range(40) for d, p in ((0, 48), (10, 52), (20, 55))]
                     + [[t * 125 + 60, t * 125 + 150, 72 + t % 5, 60, 1] for t in range(160)])
        changed = 0
        for seed in range(60):
            got = h.new_key(ns, random.Random(seed))
            self.assertEqual([[*n[:2], *n[3:5]] for n in got], [[*n[:2], *n[3:5]] for n in ns])
            k = [b[2] - a[2] for a, b in zip(ns, got)]
            self.assertTrue(-5 <= min(k) and max(k) <= 6)
            at = [i for i in range(1, len(k)) if k[i] != k[i - 1]]
            self.assertLessEqual(len(at), 3)
            changed += bool(at)
            for i in at:                                             # the first note in the new key is a left-hand chord's first
                self.assertEqual((ns[i][4], ns[i][0] % 500), (0, 0))
                self.assertLessEqual(abs(k[i] - k[i - 1]), 5)
            marked = [ns[i][0] // 500 for i, n in enumerate(got) if len(n) > 5]
            self.assertEqual(sorted(marked), sorted(ns[i][0] // 500 for i in at for _ in range(3)))
            self.assertTrue(all(not n[4] for n in got if len(n) > 5))
            self.assertEqual(len(h.drifted_tokens(got, 0)), len(h.to_tokens(got, 0)) - 3)
        self.assertTrue(20 <= changed <= 40, changed)

    def test_off_beat_moves_and_marks_only_right_hand_stretches(self):
        ns = [[i * 100, i * 100 + 50, 60 + i % 7, 60, i % 2] for i in range(300)]
        moved = 0
        for k in range(40):
            got = h.off_beat(ns, random.Random(k))
            self.assertEqual([n for n in got if not n[4]], [n for n in ns if not n[4]])
            marked = [n for n in got if len(n) > 5]
            moved += bool(marked)
            self.assertEqual(len(got), len(ns))
            clean = {tuple(n) for n in ns}
            self.assertTrue(all(tuple(n) in clean for n in got if len(n) == 5))
            ws, t0 = h.window(got, random.Random(0), start=0)
            flags = h.drifted_tokens(ws, t0)
            self.assertEqual(len(flags), len(h.to_tokens(ws, t0)) - 3)
            self.assertGreaterEqual(sum(flags), 3 * sum(len(n) > 5 for n in ws))
        self.assertTrue(10 < moved < 30)

    def test_delayed_moves_only_the_left_hand(self):
        ns = h.order([[i * 100, i * 100 + 50, 60 + i % 7, 60, i % 2] for i in range(40)])
        got = h.delayed(ns, 150)
        self.assertEqual([n for n in got if n[4]], [n for n in ns if n[4]])
        self.assertEqual([[n[0] - 150, n[1] - 150, *n[2:]] for n in got if not n[4]], [n for n in ns if not n[4]])
        self.assertEqual(got, h.order(got))
        self.assertIs(h.delayed(ns, 0), ns)

    def test_late_entry_drops_only_early_right_hand(self):
        ns = [[i * 100, i * 100 + 50, 60 + i % 7, 60, i % 2] for i in range(300)]
        got = [h.late_entry(ns, random.Random(k)) for k in range(30)]
        self.assertTrue(any(t == 0 for _, t in got) and any(t > 0 for _, t in got))
        for g, t in got:
            self.assertEqual(g, [n for n in ns if not n[4] or n[0] >= t])
            ws, t0 = h.window(g, random.Random(0), start=0)
            k = len(h.to_tokens([n for n in ws if n[0] < t], t0))
            head = [x for x in h.to_tokens(ws, t0)[3:k] if isinstance(x, tuple)]
            self.assertFalse(t and any(x[0] == h.INST[1] for x in head))      # what the loss skips has no right hand

    def test_joins(self):
        self.assertTrue(h.joins(True, 1060, 1000, 800, 70))
        self.assertTrue(h.joins(True, 1000, 1000, None, 70))
        self.assertFalse(h.joins(True, 1080, 1000, 800, 70))       # too far away
        self.assertFalse(h.joins(True, 1060, 1000, 960, 70))       # the hand has just played
        self.assertFalse(h.joins(False, 1060, 1000, 800, 70))      # a left-hand event of the model
        self.assertFalse(h.joins(True, 1000, 1000, 800, 0))

    @unittest.skipUnless(torch, "torch missing")
    def test_generate_with_join_puts_notes_on_the_left_hand(self):
        left = [[t, t + 200, 48, 60, 0] for t in range(3000, 20000, 370)]
        prompt = [[0, 200, 48, 60, 0]]
        together = {}
        for join, rehear in ((0, 0), (200, 0), (200, 20)):
            hits = 0
            for seed in range(6):
                m = Fake()
                out = h.generate(m, prompt, left, 0, 20000, seed=seed, join=join, rehear=rehear)
                self.assertEqual([n[0] for n in out], sorted(n[0] for n in out))
                self.assertEqual(len({(n[0], n[2]) for n in out}), len(out))
                want = h.to_tokens(prompt + [n for n in left if n[0] <= out[-1][0]] + out, 0)
                self.assertEqual(sorted(map(str, m.seq[:len(want)])), sorted(map(str, want)))     # chords in any order
                hits += sum(n[0] - rehear in {k[0] for k in left} for n in out)
            together[join, rehear] = hits
        self.assertGreater(together[200, 0], together[0, 0])
        self.assertGreater(together[200, 20], together[0, 0])

    def test_breath_ends_a_long_phrase(self):
        line, lh = [k * 100 for k in range(16)], list(range(-6000, 1500, 500))              # 0 .. 1500; two left-hand attacks a second
        self.assertEqual(h.breath(line[:15], lh, 16), 0)
        self.assertEqual(h.breath(line, lh, 16), 2250)
        self.assertEqual(h.breath(line, lh, 0), 0)
        self.assertEqual(h.breath(line, lh + [1500, 1800], 16), 2250)                        # too soon to end the rest
        self.assertEqual(h.breath(line, lh + [1500, 1800, 1850], 16), 0)                     # this one ends it
        self.assertEqual(h.breath(line + [1850], lh + [1500, 1850], 16), 0)                  # and a new phrase has begun
        self.assertEqual(h.breath([t + 400 * (t > 700) for t in line], lh, 16), 0)           # a hole of its own counts
        self.assertEqual(h.breath(sorted(line + [t + 10 for t in line]), lh, 32), 0)         # a chord is one attack
        self.assertEqual(h.breath(line, list(range(-6000, 1500, 1000)), 16), 0)              # held chords: nothing is known
        self.assertEqual(h.breath([], [], 16), 0)

    def test_rest_by_chance(self):
        lh, ends = list(range(-6000, 90000, 400)), []
        for seed in range(400):
            on, t = [], 0                                          # attacks every 100 ms, as long as nothing holds them back
            while t < 6000:
                on.append(t)
                free = h.rest(on, [x for x in lh if x <= t], 1.0, seed)
                self.assertEqual(free, h.rest(on, [x for x in lh if x <= t], 1.0, seed))                 # the same answer when asked again
                self.assertTrue(free == 0 or 350 <= free - t <= 1190)
                if free:
                    ends.append((len(on), free - t))
                    break
                t += 100
        n = [e[0] for e in ends]
        self.assertGreater(len(n), 300)
        self.assertGreaterEqual(min(n), 3)
        self.assertLess(max(sum(k <= x < k + 5 for x in n) for k in range(12, 30)) / len(n), 0.3)         # no length stands out
        self.assertTrue(400 < sorted(e[1] for e in ends)[len(ends) // 2] < 480)
        on = [100 * i for i in range(40)]
        self.assertEqual({h.rest(on[:k], lh[:15], 0.0, 1) for k in range(1, 40)}, {0})
        self.assertEqual({h.rest(on[:k], list(range(-6000, 4000, 1000)), 5.0, 1) for k in range(1, 40)}, {0})      # held chords: nothing is known
        self.assertEqual({h.rest(on[:3], lh[:15], 5.0, k) for k in range(50)}, {0})                       # never after three
        n = [sum(h.rest(on[:k], list(range(-6000, 4000, 3000)), 1.0, seed, bound=True) > 0 for seed in range(2000)) / 2000 for k in (3, 5, 15, 25)]
        for a, b in zip(n, (0, .06, 0, .05)):                                                              # bound to a beat: over held chords too
            self.assertAlmostEqual(a, b, delta=.02)

    def test_generate_breathes_without_looking_ahead(self):
        prompt, left = [[t, t + 300, 60, 60, 0] for t in range(0, 4000, 500)], [[t, t + 300, 61, 60, 0] for t in range(4000, 19000, 500)]
        a = h.generate(Fake(), prompt, left, 0, 19000, seed=3, phrase=8)
        on = sorted({n[0] for n in a})
        on = [t for k, t in enumerate(on) if not k or t - on[k - 1] > 30]
        for k in range(8, len(on)):
            run = on[k - 8:k + 1]
            self.assertFalse(all(y - x < 350 for x, y in zip(run, run[1:])), run)            # never nine without a rest
        self.assertGreater(sum(y - x >= 350 for x, y in zip(on, on[1:])), 5)
        b = h.generate(Fake(), prompt, [n for n in left if n[0] < 9000] + [[9300, 9500, 65, 60, 0]], 0, 19000, seed=3, phrase=8)
        self.assertEqual([n for n in a if n[0] < 9000], [n for n in b if n[0] < 9000])
        self.assertEqual(h.generate(Fake(), prompt, left, 0, 9000, seed=3), h.generate(Fake(), prompt, left, 0, 9000, seed=3, phrase=0))

    def test_copy_grams_ignore_transposition(self):
        a = [[i * 100, i * 100 + 50, p, 60, 1] for i, p in enumerate((60, 62, 64, 65, 67, 69, 71, 72))]
        self.assertEqual(h.grams(a), h.grams(h.shift(a, 5)))
        self.assertEqual(len(h.grams(a)), 1)

    def test_lr_schedule_end(self):
        f = h.LR_MIN / h.LR + (1 - h.LR_MIN / h.LR) * 0.5 * (1 + math.cos(math.pi))
        self.assertAlmostEqual(f * h.LR, h.LR_MIN)


if __name__ == "__main__":
    unittest.main()
