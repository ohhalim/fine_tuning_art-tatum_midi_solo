import contextlib
import fcntl
import io
import json
import os
import queue
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"), os.path.dirname(os.path.abspath(__file__))]
import live_solo as s
import two_hand as h

try:
    import torch
except ImportError:
    torch = None
try:
    import mido
except ImportError:
    mido = None
from test_two_hand import Fake


class Pairs(Fake):
    """Answers every left-hand note with two right-hand notes at its onset; the next right-hand note is due 250 ms later."""

    def feed(self, tokens):
        super().feed(tokens)
        at, on, two, hand = 0, None, False, None               # last event, last right-hand onset, whether it has two notes
        for t in self.seq:
            if t == "<T>":
                at, on, two = 0, None, False
            elif t[0] in h.INST:
                hand = t[0]
            elif t[0] == "onset":
                two, on, at = (two, on, t[1]) if hand == h.INST[0] else (on == t[1], t[1], t[1])
        due, lp = at if on != at or not two else at + 250, torch.full((len(self.vocab),), -12.0)
        lp[[i for i in self.rh if self.vocab[i] not in self.seq[-3:]] if due < h.SEG else self.id["<T>"]] = 0.0    # a chord does not repeat its pitch
        for v in range(at, h.SEG, 10):                         # nearly always `due`, else 250 ms later
            lp[self.id[("onset", v)]] = 0.0 if v == due else -4.0 if v == at + 250 else -14.0
        return lp


class Port:
    """A MIDI output that keeps what it is sent, and hands it to `back` as FL Studio's selected MIDI Out channel does."""

    def __init__(self, back=lambda msg: None):
        self.got, self.back, self.closed = [], back, False

    def send(self, msg):
        assert not self.closed
        self.got.append((time.perf_counter(), msg))
        self.back(msg)

    def close(self):
        self.closed = True

    def hanging(self):
        down = set()
        for _, m in self.got:
            kind, x = s.event(m)
            (down.add if kind == "on" or (kind == "pedal" and x) else down.discard)("pedal" if kind == "pedal" else x)
        return down


def on(p, v=60):
    return mido.Message("note_on", note=p, velocity=v)


def off(p):
    return mido.Message("note_off", note=p, velocity=0)


def pedal(v):
    return mido.Message("control_change", control=64, value=v)


@unittest.skipUnless(mido, "mido missing")
class LaterTest(unittest.TestCase):
    def test_order_and_delay(self):
        port = Port()
        left, sent = s.Later(port, s.Echo(), 40), []
        for i in range(60):
            m = [on(40 + i % 7, 50 + i), on(47), pedal(127), off(40 + i % 7), mido.Message("note_on", note=47, velocity=0), pedal(0)][i % 6]
            sent.append((time.perf_counter(), m))
            left.put(m, sent[-1][0])
            time.sleep(0.004 * (i % 3))
        time.sleep(0.06)
        left.close()
        self.assertEqual([m for _, m in port.got[:60]], [m for _, m in sent])
        late = sorted((b[0] - a[0]) * 1000 - 40 for a, b in zip(sent, port.got))
        self.assertGreaterEqual(late[0], 0)
        self.assertLess(late[30], 3)

    def test_close_releases_what_sounds_and_drops_what_waits(self):
        port = Port()
        left = s.Later(port, s.Echo(), 30)
        for m in (on(40), on(43), off(40), pedal(100)):
            left.put(m, time.perf_counter())
        time.sleep(0.06)
        left.put(on(50), time.perf_counter())
        self.assertEqual(port.hanging(), {43, "pedal"})
        left.close()
        left.close()
        left.put(on(51), time.perf_counter())
        left.send(on(52))
        self.assertEqual(port.hanging(), set())
        self.assertTrue(port.closed)
        self.assertFalse(left.thread.is_alive())
        self.assertFalse({50, 51, 52} & {m.note for _, m in port.got if m.type == "note_on"})


@unittest.skipUnless(torch, "torch missing")
class LiveSoloTest(unittest.TestCase):
    def tokens(self, plan):
        return plan.m.seq[:plan.m.n]

    def expect(self, plan):
        """The fed tokens must equal a fresh serialisation of the same notes (extra trailing <T> allowed)."""
        want = h.to_tokens([e[0] for e in plan.ev], plan.t0)
        got = self.tokens(plan)
        self.assertEqual(got[:len(want)], want)
        self.assertTrue(all(t == "<T>" for t in got[len(want):]))

    def test_left_note_before_a_segment_already_begun(self):
        """The plan has gone on to the next 5 s (<T> is written) when a key goes down just before them."""
        for before in ([], [[4300, 4500, 72, 60, 1]], [[4300, 4500, 72, 60, 1], [5100, 5300, 74, 60, 1]], [[9900, 9990, 72, 60, 1]]):
            p = s.Plan(Fake(), seed=1)
            p.put([[100, 400, 48, 60, 0], *before])
            p.logp = p.m.feed(["<T>"])                                         # as Plan.event does at the end of a segment
            p.seg += 1
            p.left([[4800, 5200, 50, 60, 0]])
            self.assertEqual(self.tokens(p), h.to_tokens([e[0] for e in p.ev], p.t0), before)
            self.assertEqual(p.seg, max(e[0][0] for e in p.ev) // h.SEG)

    def test_plan_reaches_the_horizon_in_order(self):
        p = s.Plan(Fake(), seed=1)
        out = []
        while (n := p.step(12000)) is not None:
            out.append(n)
        self.assertGreater(len(out), 8)
        self.assertEqual([n[0] for n in out], sorted(n[0] for n in out))
        self.assertLessEqual(out[-1][0], 12000)
        self.assertTrue(all(n[4] == 1 for n in out))
        self.expect(p)

    def test_no_key_is_struck_twice_at_once(self):
        class Fast(Fake):
            def feed(self, tokens):                                             # the next onset 0 to 60 ms after the last one
                lp = super().feed(tokens)
                if isinstance(tokens[-1], tuple) and tokens[-1][0] in h.INST:
                    prev = next((t[1] for t in reversed(self.seq[:-1]) if t[0] == "onset" or t == "<T>"), 0)
                    for v in range(0, h.SEG, 10):
                        lp[self.id[("onset", v)]] = 0.0 if 0 <= v - (prev if isinstance(prev, int) else 0) <= 60 else -20.0
                return lp

        def twice(again):
            out = []
            with mock.patch.object(s, "AGAIN", again):
                for seed in range(100):                                          # each writes two to four notes
                    p, ns = s.Plan(Fast(), seed=seed), []
                    while (n := p.step(1500)) is not None:
                        ns.append(n)
                    out += [b[0] - a[0] for i, a in enumerate(ns) for b in ns[i + 1:] if a[2] == b[2] and b[0] - a[0] <= 50]
            return out
        self.assertGreater(len(twice(0)), 5)                                    # as it was: only the very same time was ruled out
        self.assertEqual(twice(s.AGAIN), [])

    def test_left_note_replaces_only_the_later_plan(self):
        p = s.Plan(Fake(), seed=2)
        out = []
        while (n := p.step(3000)) is not None:
            out.append(n)
        t = out[len(out) // 2][0] + 10
        gone = p.left([[t, t + 500, 61, 60, 0], [t, t + 500, 63, 60, 0]])
        self.assertEqual(gone, [n for n in out if n[0] > t + s.KEEP])
        self.assertEqual([e[0] for e in p.ev if e[0][4]], [n for n in out if n[0] <= t + s.KEEP])
        self.assertEqual(sum(not e[0][4] for e in p.ev), 2)
        self.expect(p)
        n = p.step(5000, t + 40)
        self.assertGreaterEqual(n[0], t + 40)
        self.expect(p)

    def test_key_down_moves_the_next_note_at_once(self):
        p = s.Plan(Fake(), seed=1, temp="1.0/1.0/0/70")
        box = s.Inbox()
        live = box.live = s.Live(p, lambda: 0, box)
        while (n := p.step(6000)) is not None:
            live.add(n)
        a, b = next((a, b) for a, b in zip(live.future, live.future[1:]) if b[0] - a[0] >= 140)
        live.due(a[0])
        t, was = b[0] - 60, list(b)
        box.put(("on", t + 3, 40, 60))
        self.assertEqual((b[0], b[1] - b[0], b[2:]), (t, was[1] - was[0], was[2:]))
        self.assertIn(b, live.due(t + 4))                       # sounds now, long before the model has seen the key
        box.put(("on", t + 20, 44, 60))                         # the rest of the chord moves nothing more
        self.assertEqual([n for n in live.moved if n is not b and n[0] != t], [])
        live.clock = lambda: t + 90
        self.assertTrue(live.turn())
        self.assertIn(b, [e[0] for e in p.ev])
        self.expect(p)
        self.assertEqual(live.moved, [])

    def test_virtual_run_is_repeatable_and_slower_machines_play_less(self):
        acts = [a for t in range(500, 11000, 400) for a in (("on", t, 48, 60), ("off", t + 200, 48, 0))]

        def play(cost):
            p = s.Plan(Fake(), seed=3, temp="1.0/1.0/0/70")
            out, log = s.run_virtual(p, acts, 12, lambda n: cost)
            heard = [x for x in self.tokens(p) if x[0] != "dur"]       # a left-hand length is known only on release
            want = [x for x in h.to_tokens([e[0] for e in p.ev], p.t0) if x[0] != "dur"]
            self.assertEqual(sorted(map(str, heard[:len(want)])), sorted(map(str, want)))     # chords in any order
            return out, log
        a, log = play(2)
        self.assertEqual(a, play(2)[0])
        self.assertEqual([n[1] for n in a], sorted(n[1] for n in a))
        self.assertTrue(all(0 <= n[0] - n[1] <= 11 for n in a[1:]))
        slow = play(60)[1]
        self.assertGreater(s.stats(slow["react_ms"])["median"], s.stats(log["react_ms"])["median"])

    def test_delayed_hearing_takes_nothing_back(self):
        acts = [a for t in range(500, 11000, 400) for a in (("on", t, 48, 60), ("on", t + 7, 52, 60), ("off", t + 200, 48, 0), ("off", t + 200, 52, 0))]
        for join in (0, 70):
            p = s.Plan(Fake(), seed=5, temp=f"1.0/1.0/0/{join}/0/0/150")
            out, log = s.run_virtual(p, acts, 12, lambda n: 2)
            self.assertGreater(len(out), 5)
            self.assertLessEqual(log["notes"] - len(out), 1)                     # every planned note is played
            left = [e[0] for e in p.ev if not e[0][4]]
            self.assertTrue(all((n[0] - 150) in {a[1] // 10 * 10 for a in acts} for n in left))
            self.assertEqual([e[0][0] for e in p.ev], sorted(e[0][0] for e in p.ev))
            seq = [x for x in self.tokens(p) if x[0] != "dur"]
            want = [x for x in h.to_tokens([e[0] for e in p.ev], p.t0) if x[0] != "dur"]
            self.assertEqual(sorted(map(str, seq[:len(want)])), sorted(map(str, want)))

    def test_snap_plays_together_with_the_left_hand(self):
        acts = [a for t in range(500, 11000, 400) for a in (("on", t, 48, 60), ("on", t + 7, 52, 60), ("off", t + 200, 48, 0), ("off", t + 200, 52, 0))]
        for join in (0, 70):
            p = s.Plan(Fake(), seed=5, temp=f"1.0/1.0/0/{join}/0/0/0/60")
            out, log = s.run_virtual(p, acts, 12, lambda n: 5)
            self.assertGreater(len(out), 5)
            self.assertLessEqual(max(x[0] - x[1] for x in out), 90)               # never long after its place in the plan
            on = [e[0][0] for e in p.ev]
            self.assertEqual(on, sorted(on))
            heard = {(x[1], x[3]) for x in out}
            now = 12000
            for e in p.ev:                                                        # what the model believes was played was played
                if e[0][4] and e[0][0] < now - 700:
                    self.assertIn((e[0][0], e[0][2]), heard)
            seq = [x for x in self.tokens(p) if x[0] != "dur"]                    # interrupted draws leave no tokens behind
            want = [x for x in h.to_tokens([e[0] for e in p.ev], p.t0) if x[0] != "dur"]
            self.assertEqual(sorted(map(str, seq[:len(want)])), sorted(map(str, want)))

    def test_live_solo_breathes_over_a_busy_left_hand(self):
        acts = [(k, t + d, p, 70) for t in range(0, 20000, 500) for k, d, p in (("on", 0, 48), ("on", 7, 52), ("off", 400, 48), ("off", 400, 52))]
        breathless = [0, 0]                                    # nine attacks without a rest
        for i, phrase in enumerate((0, 8)):
            for seed in range(5, 9):
                p = s.Plan(Fake(), seed=seed, temp=f"1.0/1.0/0/70/0/0/0/60/0/0/{phrase}")
                s.run_virtual(p, acts, 20, lambda n: 5)
                on = sorted(e[0][0] for e in p.ev if e[0][4] and e[0][0] >= 6000)
                on = [t for k, t in enumerate(on) if not k or t - on[k - 1] > 30]
                breathless[i] += sum(all(y - x < 350 for x, y in zip(on[k - 8:k], on[k - 7:k + 1])) for k in range(8, len(on)))
        self.assertGreater(breathless[0], 5)
        self.assertEqual(breathless[1], 0)
        self.assertEqual(s.phrase_of("0.9/0.6"), 0)

    def test_hold_gives_time_to_answer(self):
        """With both hands sounding 40 ms later, the same slow machine plays fewer late notes, none before its place + 40."""
        acts = [(k, t + d, p, 70) for t in range(0, 12000, 500) for k, d, p in (("on", 0, 45), ("off", 300, 45))]
        acts.sort(key=lambda a: a[1])
        late = [0, 0]
        for i, hold in enumerate((0, 40)):
            for seed in range(3):
                p = s.Plan(Fake(), seed=seed, temp=f"1/1/0/70/0/0/0/60/{hold}")
                out, log = s.run_virtual(p, acts, 12, lambda n: 30)
                self.assertTrue(all(o[0] >= o[1] + hold for o in out))
                late[i] += sum(o[0] - o[1] - hold for o in out)
        self.assertLess(late[1], late[0] / 2)

    def ended(self, old, *over):
        """What is heard of `old` when the solo may end from a on in each (a, b): at the first gap of BREATH, LONGER later at the latest."""
        for a, b in over:
            places = [x[1] for x in old]
            gap = [x[0] for i, x in enumerate(old) if a <= x[0] < b and x[1] - max(places[:i], default=-9999) >= s.BREATH]
            old = [x for x in old if not min([a + s.LONGER, *gap]) <= x[0] < b]
        return old

    def test_loudness_is_not_in_steps(self):
        rng = random.Random(1)
        v = [rng.choice(range(40, 90, 10)) for _ in range(600)]
        for wide in (1.0, 1.15):
            loud = s.Loud(wide, 1)
            x = [loud(200 * i, a) for i, a in enumerate(v)]
            sd = lambda q: (sum((a - sum(q) / len(q)) ** 2 for a in q) / len(q)) ** 0.5
            self.assertLess(sum(a == b for a, b in zip(x, x[1:])) / len(x), 0.06)
            self.assertAlmostEqual(sum(x) / len(x), sum(v) / len(v), delta=1.5)
            self.assertAlmostEqual(sd(x) / sd(v), wide, delta=0.05)
        loud = s.Loud(3, 1)
        self.assertTrue(all(1 <= loud(100 * i, 30 + 70 * (i % 2)) <= 127 for i in range(200)))
        self.assertEqual([s.Loud(0)(i, a) for i, a in enumerate(v)], v)
        self.assertEqual([s.loud_of("1/1"), s.loud_of("1/1", 1.15), s.loud_of("1/1/0/0/0/0/0/0/0/0/0/1/1/0/1.3")], [0, 1.15, 1.3])
        self.assertEqual([s.phrase_of(x) for x in ("1", "1/1/0/0/0/0/0/0/0/0/16", "1/1/0/0/0/0/0/0/0/0/0-1")], [0, 16, (0, 1)])

    def test_the_same_notes_however_loud(self):
        """What `play` sends differs from the plan in loudness only."""
        acts = [(0.1, on(48)), (0.4, off(48)), (0.6, on(50)), (0.9, off(50))]
        ports, _, _, _ = self.play("1/1/0/70/0/0/0/60/30/0/0/1/1/0", "Keys", acts)
        sent = [m.velocity for _, m in ports["IAC 2"].got if m.type == "note_on"]
        self.assertGreater(len(sent), 3)
        self.assertGreater(sum(v % 10 != 0 for v in sent), 0)

    def test_the_solo_ends_when_the_left_hand_is_silent(self):
        """Keys until 5.3 s, the last one or the pedal perhaps longer, and again from 20 s on."""
        def play(silent, up, *pedal):
            left = [a for t in [*range(500, 5001, 500), *range(20000, 22000, 500)] for a in (("on", t, 48, 60), ("off", up if t == 5000 else t + 300, 48, 0))]
            p = s.Plan(Pairs(), seed=1, temp="1/1/0/70/0/0/0/60/30", silent=silent)
            out, log = s.run_virtual(p, sorted(left + [("pedal", *a, 0) for a in pedal], key=lambda a: a[1]), 24, lambda n: 7)
            return out, p.m.seq[:p.m.n], log
        for end, up, *pedal in ((5300, 5300), (5300, 5300, (6000, 127)), (9000, 9000), (9000, 5300, (5100, 127), (5200, 90), (9000, 0)), (20000, 5300, (5100, 127))):
            (old, seq, log), (new, seq2, log2) = play(0, up, *pedal), play(3000, up, *pedal)      # a pedal that goes down too late holds nothing
            self.assertGreater(max(x[0] for x in old if x[0] < 20000), 19500)
            self.assertEqual(new, self.ended(old, (end + 3000, 20000)))
            self.assertLess(max((x[0] for x in new if x[0] < 20000), default=0), min(20000, end + 5000))
            self.assertEqual((seq, log), (seq2, log2))         # the model plans the same solo, so what comes after the pause is the same too

    def test_the_solo_ends_at_a_breath(self):
        def play(gaps):
            """Right-hand notes (place) after a left hand that ended at 0."""
            live = s.Live(s.Plan(Fake(), silent=1000), lambda: 0, queue.Queue())
            t, on = 0, []
            for g in gaps:
                t += g
                live.future.append([t, t + 50, 80, 60, 1])
                on += [n[0] for n in live.due(t)]
            return on
        self.assertEqual(play([200] * 4 + [150] * 9 + [500] + [100] * 5), [200, 400, 600, 800, *range(950, 2151, 150)])      # the first gap after 1 s, and nothing after it
        self.assertEqual(play([600, 700, 100]), [600])                                                                       # 1.3 s: the gap has been already
        self.assertEqual(max(play([200] * 40)), 2800)                                                                        # no gap: 2 s more
        self.assertEqual(play([500] * 2), [500])

    def test_only_the_pause_is_silent(self):
        for seed in range(4):
            rng, acts, t, over = random.Random(seed), [], 0, []
            while t < 14000:
                d, gap = rng.choice((60, 300, 1500)), rng.choice((100, 700, 2000, 2999, 4000))
                acts += [(k, t + x, p, 70) for p in rng.sample(range(40, 60), 3) for k, x in (("on", 0), ("off", d))]
                over += [(t + d + 3000, t + d + gap)] if gap > 3000 else []
                t += d + gap
            got = []
            for silent in ("", "/0", "/3000"):
                p = s.Plan((Fake, Pairs)[seed % 2](), seed=seed, temp="0.7-0.9/0.6-0.9/0/70/0/0/0/60/30/0/16/0.2-1/0.65-1" + silent)
                got.append((s.run_virtual(p, sorted(acts, key=lambda a: a[1]), 14, s.call_cost("5.2,5.4,7.5,15.3"))[0], p.m.seq[:p.m.n]))
            self.assertGreater(len(got[0][0]), 20)
            self.assertEqual(got[0], got[1])
            self.assertEqual(got[2], (self.ended(got[0][0], *over), got[0][1]))
        self.assertEqual([s.silent_of(t) for t in ("1/1", "1/1/0/0/0/0/0/0/0/0/0/1/1/2500")] + [s.silent_of("1/1", 3000)], [0, 2500, 3000])

    def pairs(self, cost):
        """Sounded right-hand notes by their place, over two-note left-hand chords, and what the model believes was played."""
        acts = sorted([(k, t + d, p, 70) for t in range(300, 9000, 600) for k, d, p in (("on", 0, 45), ("on", 7, 50), ("off", 300, 45), ("off", 300, 50))],
                      key=lambda a: a[1])
        p, places = s.Plan(Pairs(), seed=1, temp="1/1/0/0/0/0/0/60/30"), {}
        out, _ = s.run_virtual(p, acts, 9, s.call_cost(cost))
        for x in out:
            places.setdefault(x[1], []).append(x[0])
        self.assertLess(max(v[0] - at - 30 for at, v in places.items()), s.LATE_MS)         # an attack is on time
        self.assertLessEqual(max(v[-1] - v[0] for v in places.values()), s.ROLL_MS)         # and its chord stays together
        self.assertEqual(sorted((x[1], x[3]) for x in out if x[1] < 8000), sorted((e[0][0], e[0][2]) for e in p.ev if e[0][4] and e[0][0] < 8000))
        return {t: v for t, v in places.items() if t < 8000}

    def test_a_chord_answers_the_left_hand_as_a_chord(self):
        """The second note is computed about 30 ms after the first, when the place of the chord lies before the usual floor. It is
        missing only where the key went down during a call that is not stopped."""
        got = self.pairs("9.5,12.8,35,37")
        answers = [v for t, v in got.items() if t % 600 == 300]
        self.assertGreaterEqual(len(answers), 12)               # of 13; the solo note at 250 ms may have had the key of the answer at 300
        self.assertGreaterEqual(sum(len(v) == 2 and v[1] - v[0] <= s.CHORD_MS for v in answers), 10)

    def test_a_chord_that_joins_the_left_hand_stays_a_chord(self):
        """Its first note was about to sound and is moved onto the key; the second one was not known yet."""
        acts = sorted([(k, t + d, p, 70) for t in range(500, 9000, 430) for k, d, p in (("on", 0, 45), ("on", 9, 50), ("off", 300, 45), ("off", 300, 50))],
                      key=lambda a: a[1])
        whole = beats = 0
        for seed in range(4):
            out, _ = s.run_virtual(s.Plan(Pairs(), seed=seed, temp="1/1/0/70/0/0/0/60/30"), acts, 9, s.call_cost("9.5,12.8,35,37"))
            for t in range(500, 8000, 430):
                n = sum(x[1] == t for x in out)
                whole, beats = whole + (n == 2), beats + (n > 0)
        self.assertGreater(beats, 50)
        self.assertGreater(whole / beats, 0.9)

    def test_fewer_chords_away_from_the_left_hand(self):
        """Only chords that do not sound with the left hand lose notes, and only while the left hand is busy."""
        def share(value, every):
            acts = sorted([(k, t + d, p, 70) for t in range(300, 20000, every) for k, d, p in (("on", 0, 45), ("off", 200, 45))], key=lambda a: a[1])
            out, _ = s.run_virtual(s.Plan(Pairs(), seed=2, temp="1/1/0/0/0/0/0/60/30/0/0" + value), acts, 20, s.call_cost("9.5,12.8,35,37"))
            n = {}
            for x in out:
                if x[1] > 6000:
                    n[x[1]] = n.get(x[1], 0) + 1
            on, off = [[v > 1 for t, v in n.items() if ((t - 300) % every == 0) == w] for w in (True, False)]
            return sum(on) / len(on), sum(off) / len(off)
        self.assertGreater(share("", 500)[1], 0.9)
        on, off = share("/0-1", 500)
        self.assertGreater(on, 0.9)
        self.assertEqual(off, 0)
        self.assertGreater(share("/0-1", 1200)[1], 0.9)
        on, off = share("/1/0-1", 430)         # the thirteenth value: only those that do, as far as is known when they are drawn
        self.assertEqual(on, 0)
        self.assertGreater(off, 0.9)
        self.assertGreater(share("/1/0-1", 1230)[0], 0.9)
        self.assertEqual([s.chords_of(t) for t in ("1/1", "1/1/0/0/0/0/0/0/0/0/0/0.3", "1/1/0/0/0/0/0/0/0/0/0/0.3-1/0.6")],
                         [[1, 1], [0.3, 1], [(0.3, 1), 0.6]])

    def test_a_chord_note_that_comes_too_late_is_dropped(self):
        """On a slower machine the second note is ready more than LATE_MS after its place: it neither sounds nor stays in the
        context, and no other note takes its place shortly after."""
        got = self.pairs("14,19,50,50")
        answers = [v for t, v in got.items() if t % 600 == 300]
        self.assertGreaterEqual(len(answers), 10)
        self.assertTrue(all(len(v) == 1 for v in answers))
        on = sorted(got)
        self.assertFalse([(a, b) for a, b in zip(on, on[1:]) if b - a < 100])

    def test_a_note_taken_back_has_no_chord_to_finish(self):
        p = s.Plan(Fake(), seed=3, temp="1/1/0/70/0/0/0/60/30")
        n = next(n for n in (p.step(t + 500, t) for t in range(1000, 30000, 200)) if n)
        self.assertIs(p.open, n)
        p.left([[n[0] - 200, n[0], 48, 60, 0]])
        self.assertNotIn(n, [e[0] for e in p.ev])
        self.assertIsNone(p.open)

    def test_floor_is_respected_after_a_pause(self):
        p = s.Plan(Fake(), seed=3)
        n = p.step(23500, 23000)
        self.assertTrue(n is None or 23000 <= n[0] <= 23500)
        self.expect(p)

    def test_trim_keeps_recent_music(self):
        p = s.Plan(Fake(), seed=4)
        now = 0
        while p.m.n < s.CAP:
            now += 200
            p.step(now + 500, now)
        before = [e[0] for e in p.ev if e[0][0] >= now - s.KEEP_MS]
        self.assertTrue(p.trim(now))
        self.assertEqual([e[0] for e in p.ev], h.order(before))
        self.assertLess(p.m.n, s.CAP)
        self.expect(p)
        n = p.step(now + 3000, now)
        self.assertTrue(n is None or n[0] >= now)
        self.expect(p)

    def test_liked_stretches_become_training_songs(self):
        left = [a for t in range(0, 40000, 1000) for a in (("on", t, 48, 60), ("off", t + 400, 48, 0))]
        right = [[t + 1, t, t + 100, 72 + t // 200 % 5, 70, 1] for t in range(100, 40000, 200)]
        with tempfile.TemporaryDirectory() as d:
            json.dump({"left": left, "right": right, "marks": [20000, 25000, 39000]}, open(d + "/a.json", "w"))
            json.dump({"left": left, "right": right, "marks": []}, open(d + "/b.json", "w"))
            json.dump({"left": left, "right": right}, open(d + "/old.json", "w"))
            s.liked(d, d + "/out.txt")
            songs = json.load(open(d + "/out.txt"))
        self.assertEqual(len(songs), 2)                       # 8-25 s joined, 27-39 s
        a = songs[0]["notes"]
        self.assertTrue(all(4000 <= n[0] < 25000 for n in a))
        self.assertEqual(sum(not n[4] for n in a), 21)
        self.assertEqual({n[1] - n[0] for n in a if not n[4]}, {400})
        self.assertEqual(a, h.order(a))

    def test_the_players_own_solos_are_taken_without_the_models(self):
        def key(t, p, n=200):
            return [("on", t, p, 60), ("off", t + n, p, 0)]
        left = [a for t in range(0, 60000, 2000) for a in key(t, 48, 1900)]
        own = [a for a, b in ((1000, 13000), (14500, 16000), (30000, 34000), (45000, 58000)) for t in range(a, b, 250) for a in key(t, 72 + t // 250 % 5)]
        d = {"left": sorted(left + own, key=lambda a: a[1]), "right": [[t, t, t + 100, 90, 70, 1] for t in range(17000, 45000, 200)], "marks": [50000], "split": 72, "pace": 1}
        a, b = s.turns(d)                                                                       # a rest of 1.5 s is the player's; four seconds of solo are too short
        self.assertEqual([(x[0][0], x[-1][0]) for x in (a, b)], [(0, 15750), (44000, 57750)])   # with the chord that sounds at its start
        self.assertEqual([sum(n[4] for n in x) for x in (a, b)], [54, 52])
        self.assertTrue(all((n[2] >= 72) == n[4] and n[2] != 90 for x in (a, b) for n in x))
        self.assertEqual(s.turns(d, marked=False), [a])                                         # `liked` takes the 16 s before the mark, and 8 s are left
        self.assertEqual([[n[0] for n in x if n[4]][0] for x in s.turns({**d, "marks": [47000]}, marked=False)], [1000, 47000])
        long = [a for t in range(1000, 64000, 250) for a in key(t, 72 + t // 250 % 5)]
        cut = s.turns({**d, "left": left + long})
        self.assertEqual(([round((x[-1][0] - x[0][0]) / 1000) for x in cut], sum(n[4] for x in cut for n in x)), ([22, 21, 22], 252))
        self.assertEqual((s.turns({**d, "split": 128}), s.turns({**d, "left": []}), s.turns({"left": left})), ([], [], []))
        self.assertEqual(s.turns({**d, "left": own}), [])                                       # no chords under it
        self.assertEqual(len(s.turns({**d, "pace": 2})), 2)

    def test_liked_uses_the_place_in_the_music_and_no_music_twice(self):
        left = [a for t in range(0, 60000, 500) for a in (("on", t, 48, 60), ("off", t + 300, 48, 0))]
        right = [[t + 90, t, t + 100, 72 + t // 250 % 5, 70, 1] for t in range(0, 60000, 250)]                  # sounds 90 ms late
        with tempfile.TemporaryDirectory() as d:
            s.write_session(d + "/a.json", left=left, right=right, marks=[20000, 20100, 33000, 46000])         # leads of 4 s would overlap
            open(d + "/b.json", "w").write('{"left": [[')                                                       # cut off while writing
            s.liked(d, d + "/out.txt")
            songs = json.load(open(d + "/out.txt"))
            self.assertEqual(sorted(os.listdir(d)), ["a.json", "b.json", "out.txt"])
        self.assertEqual([(x["notes"][0][0], x["notes"][-1][0]) for x in songs], [(4000, 20000), (20250, 32750), (33000, 45750)])
        for x in songs:
            on = [{n[0] for n in x["notes"] if n[4] == hand} for hand in (0, 1)]
            self.assertTrue(on[0] <= on[1])                                                                     # both hands on one clock

    def test_marks_survive_a_crash_of_the_player(self):
        """`play` with stand-ins for the ports and the model, which breaks down after the first Enter."""
        m, port, sent = Fake(), {}, []

        class Out:
            closed, send, close = False, lambda _, msg: sent.append(msg), lambda *_: None

        class Mido:
            get_input_names = get_output_names = staticmethod(lambda: [])
            open_output = staticmethod(lambda *_, **__: Out())
            Message = staticmethod(lambda kind, channel=0, **k: types.SimpleNamespace(type=kind, channel=channel, **k))

            @staticmethod
            def open_input(*_, callback, **__):
                port["in"] = callback
                return Out()

        def keys():
            port["in"](Mido.Message("note_on", note=48, velocity=60))
            while sum(x.type == "note_on" for x in sent) < 6 and time.time() < end:
                time.sleep(0.02)
            yield "\n"
            at_mark.append(json.load(open(os.path.join(d, os.listdir(d)[0]))))      # what a power cut would leave
            m.feed = None                                      # the next call of the model raises
            time.sleep(5)
        end, at_mark = time.time() + 40, []
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(s, MlxModel=lambda *_, **__: m, SESSIONS=d), \
                mock.patch.dict(sys.modules, {"mido": Mido}), mock.patch.object(sys, "stdin", keys()):
            with self.assertRaises(TypeError):
                s.play("", "w", "virtual", "virtual", 8, 1, "1.0")
            file, = os.listdir(d)
            after = json.load(open(os.path.join(d, file)))
        got = at_mark[0]
        self.assertEqual((len(got["marks"]), got["left"][0][0]), (1, "on"))
        self.assertGreater(len(got["right"]), 3)
        sounded = [[(x[0], x[1], x[3]) for x in y["right"]] for y in (got, after)]          # an end may still have been unknown
        self.assertEqual((after["marks"], sounded[1][:len(sounded[0])]), (got["marks"], sounded[0]))
        self.assertTrue(all(len(x) == 6 and x[1] <= x[0] <= got["marks"][0] + 50 for x in got["right"]))

    def test_heard_lengths_use_only_released_notes(self):
        left = [[0, 100, 40, 60, 0], [500, 900, 41, 60, 0], [1000, 4000, 42, 60, 0], [1500, 1600, 43, 60, 0]]
        got = s.heard_lengths(left)
        self.assertEqual([n[1] - n[0] for n in got], [s.HELD_MS, 100, 400, 400])
        self.assertEqual([n[0] for n in got], [n[0] for n in left])
        longer = [list(n) for n in left]
        longer[2][1] = 9000                                                     # a length still in the future changes nothing
        self.assertEqual(s.heard_lengths(longer), got)
        self.assertEqual([n[1] - n[0] for n in s.heard_lengths(left[2:], left[:2])], [400, 400])

    def test_temperature_may_be_a_pair(self):
        self.assertEqual(s.temps("0.7-0.9/0.6/0/70")[:4], ((0.7, 0.9), 0.6, 0.0, 70))
        self.assertEqual(s.temps("0.9/0.6")[:2], (0.9, 0.6))
        self.assertEqual(s.temps(0.9)[:2], (0.9, 0.9))
        self.assertEqual(s.temps("0.7-0.9")[:2], ((0.7, 0.9), 0.9))
        self.assertEqual(s.temps("0.7-0.9/0.6-0.8/0/70/0/0/0/60/30/0.5"), ((0.7, 0.9), (0.6, 0.8), 0.0, 70, 0, 0, 0, 60, 30))
        plan = s.Plan(Fake(), seed=1, temp="0.7-0.9/0.6-0.8")
        self.assertAlmostEqual(plan.warm(plan.temp), 0.9)
        self.assertAlmostEqual(plan.warm(plan.otemp), 0.8)
        plan.put([[t, t + 200, 48, 60, 0] for t in range(0, 6000, 400)])
        self.assertAlmostEqual(plan.warm(plan.temp), 0.7)
        self.assertAlmostEqual(plan.warm(plan.otemp), 0.6)

    def test_offline_solo_sees_the_left_hand_as_it_is_heard(self):
        notes = [[t, t + 900, 48, 60, 0] for t in range(0, 6000, 1000)] + [[6000, 14000, 50, 60, 0], [14000, 15000, 52, 60, 0]]
        seen = []
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()), mock.patch.object(s, "MlxModel"), \
                mock.patch.object(h, "eval_windows", lambda songs: [(songs[0], 8000)]), \
                mock.patch.object(h, "generate", lambda m, prompt, left, *a, **k: seen.append((prompt, left)) or []):
            with open(t + "/songs.json", "w") as f:
                json.dump([{"title": "a", "notes": notes}], f)
            s.gen("repo", "w", t + "/songs.json", t + "/out.json")
            with open(t + "/out.json") as f:
                self.assertEqual(json.load(f)[0]["left"], [[14000, 15000, 52, 60, 0]])       # the score still uses what was played
        prompt, left = seen[0]
        self.assertEqual([n[:2] for n in prompt[-2:]], [[5000, 5900], [6000, 6900]])         # not 14000: nobody knows that at 8000
        self.assertEqual(left[0][:2], [14000, 14900])

    def test_setting_lies_next_to_the_weights(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(s.setting(t + "/merged.safetensors"), s.TEMP)
            with open(t + "/temp.txt", "w") as f:
                f.write("0.7-0.9/0.6/0/70\n")
            self.assertEqual(s.setting(t + "/merged.safetensors"), "0.7-0.9/0.6/0/70")

    def test_guidance_changes_which_note_not_whether(self):
        import torch
        own = torch.log_softmax(torch.tensor([1.0, 0.5, 0.0, -0.5, 2.0]), 0)
        other = torch.log_softmax(torch.tensor([1.0, -1.0, 1.0, -0.5, 0.0]), 0)
        rh = [1, 2, 3]
        got = s.guided(torch, own, other, rh, 1.0)
        self.assertTrue(torch.equal(got[[0, 4]], own[[0, 4]]))
        self.assertAlmostEqual(float(got.exp().sum()), 1.0, places=5)
        self.assertGreater(float(got[1] - got[2]), float(own[1] - own[2]))
        self.assertTrue(torch.allclose(s.guided(torch, own, other, rh, 0.0), own))
        self.assertTrue(torch.allclose(s.guided(torch, own, own, rh, 2.0), own))

    def test_the_gpu_load_ends_with_the_player(self):
        with mock.patch.object(s.Awake, "WORK", "import os, sys, time\nwhile os.getppid() == int(sys.argv[1]): time.sleep(0.01)"):
            with s.Awake() as a:
                time.sleep(0.3)
                self.assertIsNone(a.p.poll())
            self.assertIsNotNone(a.p.poll())
            with self.assertRaises(KeyboardInterrupt), s.Awake() as a:
                raise KeyboardInterrupt
            self.assertIsNotNone(a.p.poll())
            code = (f"import sys, os; sys.path[:0] = [{os.path.dirname(s.__file__)!r}]\nimport live_solo as s\n"
                    f"s.Awake.WORK = {s.Awake.WORK!r}\nprint(s.Awake().__enter__().p.pid, flush=True)\nos._exit(1)")
            pid = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout)      # a crash
            for _ in range(100):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.02)
            else:
                self.fail("still running")

    def test_recorded_calls_as_a_clock(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "calls.json")
            with open(path, "w") as f:
                json.dump([[1, 0, 0]] * 5 + [[1, 10, 1], [3, 30, 50], [1, 12, 2], [6, 40, 0.5], [1, 20, 9]], f)
            cost = s.call_cost(path)
            self.assertEqual([cost(n) for n in (1, 1, 3, 5, 1, 1)], [11, 14, 31, 40.5, 21, 11])
            self.assertEqual(s.call_cost(path, 9)(1), 21)      # row 9 of 5 is the last one
            self.assertEqual(cost(2), 31)

    def test_guidance_of_many_places_at_once(self):
        gen, rh = torch.Generator().manual_seed(0), torch.tensor([1, 2, 4])
        own, other = (torch.log_softmax(torch.randn(7, 6, generator=gen), 1) for _ in range(2))        # place, token
        got = s.guided(torch, own.T, other.T, rh, 0.5).T
        self.assertTrue(torch.allclose(got, torch.stack([s.guided(torch, a, b, rh, 0.5) for a, b in zip(own, other)])))

    def test_only_the_left_hand_is_moved_to_another_key(self):
        vocab = ["<T>", ("piano", 48, 60), ("piano", 54, 60), ("guitar", 48, 60), ("onset", 0), ("piano", 57, 60), ("piano", 51, 60)]
        got = s.moved(vocab, {t: i for i, t in enumerate(vocab)})
        self.assertEqual(got, [0, 2, 1, 3, 4, 6, 5])
        self.assertEqual((s.guide_of("0.9/0.6/0/70"), s.guide_of("0.9/0.6/0/70/0/0/0/60/30/1.5"), s.guide_of(1.0)), (0.0, 1.5, 0.0))

    def test_key_struck_again_before_its_release(self):
        box = queue.Queue()
        live = s.Live(s.Plan(Fake(), seed=1), lambda: 0, box)
        for a in (("on", 1000, 48, 60), ("on", 1200, 48, 70), ("off", 1500, 48, 0)):
            box.put(a)
        self.assertEqual([n[:2] for n in live.take()], [[1000, 1200], [1200, 1500]])

    def test_notes_of_repeated_and_held_keys(self):
        got = s.notes_of([("on", 0, 60, 50), ("on", 100, 60, 50), ("off", 300, 60, 0), ("on", 400, 62, 50)], 1000)
        self.assertEqual([n[:3] for n in got], [[0, 100, 60], [100, 300, 60], [400, 1000, 62]])

    def test_echo_drops_only_returned_notes(self):
        e = s.Echo()
        e.out("on", 72, 1000, 60)
        self.assertFalse(e.back("on", 60, 1005, 60))          # the player's own keys: another pitch, another velocity
        self.assertFalse(e.back("on", 72, 1005, 61))
        self.assertFalse(e.back("off", 72, 1050))             # and their release while the solo note still sounds
        self.assertTrue(e.back("on", 72, 1093, 60))           # an audio buffer later
        self.assertFalse(e.back("off", 72, 1095))             # no release was sent yet, so this is the player's
        self.assertFalse(e.back("on", 72, 1100, 60))          # one sent note cancels one
        e.out("off", 72, 3000)
        self.assertTrue(e.back("off", 72, 3093))
        self.assertFalse(e.back("off", 72, 3094))
        e.out("on", 72, 4000, 60)
        e.out("off", 72, 4100)
        self.assertFalse(e.back("on", 72, 4401, 60))          # too late to be an echo, and so is its release
        self.assertFalse(e.back("off", 72, 4450))
        self.assertEqual((e.dropped, e.near), (2, 1))

    def test_echo_a_key_like_a_note_on_its_way_back(self):
        """The one case the filter gets wrong: same pitch, same velocity, in the time the solo note needs to come back."""
        e, passed = s.Echo(), []
        for what, kind, t, v in (("sent", "on", 0, 60), ("key", "on", 40, 60), ("back", "on", 93, 60), ("sent", "off", 200, 0),
                                 ("back", "off", 293, 0), ("key", "off", 500, 0)):
            if what == "sent":
                e.out(kind, 72, t, v)
            elif not e.back(kind, 72, t, v):
                passed.append((what, kind, t))
        self.assertEqual(passed, [("back", "on", 93), ("key", "off", 500)])       # one note, begun 53 ms late, and released

    @unittest.skipUnless(mido, "mido missing")
    def play(self, temp, in_port, acts, back=None, change=lambda msg: msg, least=3, there=lambda name: True, broken=False, to="IAC 2"):
        """`play` for two seconds with a stand-in model and ports; acts: (s, message). What is sent comes back after `back` s, as
        `change` makes it. `there`: see live_solo.present. `broken`: the input cannot be opened. `to`: the output. Returns ports, session, print, key times."""
        ports, hear, keys = {}, [], []

        def returned(msg):
            if back == 0:
                hear[0](change(msg))
            elif back:
                threading.Timer(back, lambda: hear[0](change(msg))).start()

        def open_output(name, virtual=False):
            ports[name] = Port(returned)
            return ports[name]

        def open_input(name, callback, virtual=False):
            hear.append(callback)
            if broken:
                raise OSError("unknown port")
            return Port()

        def hands():
            while not hear:
                time.sleep(0.001)
            t0 = time.perf_counter()
            for t, m in acts:
                time.sleep(max(0, t0 + t - time.perf_counter()))
                keys.append((time.perf_counter(), m))
                hear[0](m)
        text = io.StringIO()
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(mido, open_output=open_output, open_input=open_input,
                get_input_names=lambda: ["Keys", "IAC 1", s.KEYS], get_output_names=lambda: ["IAC 2"]), mock.patch.multiple(
                s, MlxModel=lambda *_, **__: Fake(), SESSIONS=d, present=there), mock.patch.object(sys, "stdin", io.StringIO()), mock.patch.object(
                time, "time", lambda: 2), contextlib.redirect_stdout(text):
            t = threading.Thread(target=hands)
            t.start()
            every = sys.getswitchinterval()
            try:
                s.play("", "", in_port, to, 8, 1 / 30, temp)
            finally:
                sys.setswitchinterval(every)
            t.join()
            session = json.load(open(os.path.join(d, os.listdir(d)[0])))
        for p in ports.values():
            self.assertEqual(p.hanging(), set())
            self.assertTrue(p.closed)
        self.assertGreaterEqual(len(session["right"]), least)
        return ports, session, text.getvalue(), keys

    def test_play_without_hold_has_one_output(self):
        ports, session, text, _ = self.play("1/1/0/70", "Keys", [(0.1, on(48)), (0.2, pedal(127)), (0.3, off(48)), (0.4, on(50))])
        self.assertEqual(list(ports), ["IAC 2"])
        self.assertNotIn("live solo left", text)
        self.assertEqual([(a[0], a[2], a[3]) for a in session["left"]], [("on", 48, 60), ("off", 48, 0), ("on", 50, 60)])
        self.assertTrue(all(m.type != "control_change" for _, m in ports["IAC 2"].got))

    def test_play_with_hold_sounds_the_left_hand_later(self):
        acts = [(0.1, on(48)), (0.105, on(52, 71)), (0.2, pedal(127)), (0.3, off(48)), (0.4, on(48)), (0.45, off(48)), (0.5, on(48)), (0.8, on(55))]
        ports, session, text, keys = self.play("1/1/0/70/0/0/0/60/60", "Keys", acts)
        self.assertIn('"live solo left"', text)
        got = ports["live solo left"].got
        self.assertEqual([m for _, m in got[:8]], [m for _, m in acts])
        self.assertEqual({(m.type, getattr(m, "note", 64)) for _, m in got[8:]}, {("note_off", n) for n in (48, 52, 55)} | {("control_change", 64)})
        late = sorted(b[0] - a[0] - 0.06 for a, b in zip(keys, got))
        self.assertGreaterEqual(late[0], 0)
        self.assertLess(late[4], 0.01)
        self.assertEqual(len(session["left"]), 7)
        solo, right = ports["IAC 2"].got, session["right"]                      # right-hand notes keep their length
        start = next(t for t, m in solo if m.type == "note_on") - right[0][0] / 1000
        ends = sorted((t - start) * 1000 - 60 for t, m in solo if m.type == "note_off")
        want = [min([n[2]] + [x[0] - 60 for x in right if x[3] == n[3] and x[0] > n[0]]) for n in right]      # or until struck again
        late = sorted(a - b for a, b in zip(ends, sorted(want)))
        self.assertEqual(len(ends), len(right))
        self.assertGreater(late[0], -5)
        self.assertLess(late[len(late) // 2], 10)

    def test_play_ends_the_solo_and_begins_again(self):
        for temp, pedals in (("1/1/0/70/0/0/0/60/30", []), ("1/1/0/70", [(0.05, pedal(127)), (1.45, pedal(0))])):      # without a port for the left hand too
            acts = sorted([(0.1, on(48)), (0.2, off(48)), (1.5, on(50)), (1.6, off(50)), *pedals], key=lambda a: a[0])
            with mock.patch.multiple(s, SILENT=300, LONGER=0):
                ports, _, text, came = self.play(temp, "Keys", acts)
            self.assertIn("왼손이 0.3초 쉬면", text)
            solo = [(t - came[0][0] + acts[0][0], m.type) for t, m in ports["IAC 2"].got]
            self.assertEqual(any(1.15 < t < 1.45 and kind == "note_on" for t, kind in solo), bool(pedals))
            self.assertTrue(any(t > 1.5 and kind == "note_on" for t, kind in solo))
            if not pedals:                                     # what sounded has ended by itself
                before = [kind for t, kind in solo if t < 1.45]
                self.assertGreater(before.count("note_on"), 1)
                self.assertEqual(before.count("note_on"), before.count("note_off"))

    def test_hold_does_not_loop_through_a_bus(self):
        """FL Studio sends every note it gets to its selected MIDI Out channel, which is the input of `play`."""
        acts = [(0.1, on(48)), (0.15, pedal(90)), (0.3, off(48)), (0.35, pedal(0)), (0.5, on(62)), (0.7, off(62))]
        ports, session, text, _ = self.play("1/1/0/70/0/0/0/60/60", "IAC 1", acts, back=0)
        self.assertEqual(list(ports), ["IAC 2"])
        self.assertIn("FL Studio 안에서 60 ms", text)
        self.assertEqual(len(session["left"]), 4)
        self.assertGreaterEqual(session["echo"], len(session["right"]))

    @unittest.skipUnless(mido, "mido missing")
    def test_a_keyboard_that_is_gone_ends_the_session(self):
        with mock.patch.object(s, "MlxModel"), mock.patch.multiple(mido, get_input_names=lambda: ["Keys"], get_output_names=lambda: ["IAC 버스 2"]), \
                tempfile.TemporaryDirectory() as d, mock.patch.multiple(s, SESSIONS=d, present=lambda name: False), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as e:           # while the model was loading
            s.play("", "", "auto", "auto")
        self.assertIn('"Keys" 연결이 끊겨', str(e.exception))
        _, _, text, _ = self.play("1/1/0/70/0/0/0/60/30", "Keys", [], least=0, broken=True)
        self.assertIn('"Keys" 입력을 열지 못해 끝냅니다(unknown port)', text)
        self.assertNotIn("정한 시간", text)
        with mock.patch.object(s, "HINT_S", 0.2):              # pulled out while a key is down, which `play` above wants released
            ports, session, text, _ = self.play("1/1/0/70/0/0/0/60/30", "Keys", [(0.05, on(48))], least=0, there=mock.Mock(side_effect=[True, True, False]))
        self.assertEqual([m.type for _, m in ports["live solo left"].got], ["note_on", "note_off"])
        self.assertEqual(len(session["left"]), 1)
        self.assertEqual(text.count('"Keys" 연결이 끊겨'), 1)
        self.assertNotIn("정한 시간", text)

    def fluid(self, then='exec cat > "$0.got"'):
        """A stand-in for FluidSynth that loads the font and keeps the commands. Returns its path and the commands so far."""
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = os.path.join(d.name, "fluid")
        with open(path, "w") as f:
            f.write(f'#!/bin/bash\necho $$ > "$0.pid"; echo " 1  ${{@: -1}}"; {then}\n')
        os.chmod(path, 0o755)

        def got():
            with open(path + ".got") as f:
                return f.read().splitlines()
        return path, got

    def stopped(self, path, limit=5):
        """Whether the stand-in at `path` has ended by itself."""
        with open(path + ".pid") as f:
            pid = int(f.read())
        for _ in range(limit * 100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.01)
        os.kill(pid, signal.SIGKILL)
        return False

    def test_both_hands_sound_on_this_computer(self):
        for temp in ("1/1/0/70/0/0/0/60/60", "1/1/0/70"):         # without HOLD too the left hand is heard
            path, got = self.fluid()
            with mock.patch.multiple(s, FLUID=path, FONT=path):
                ports, session, text, _ = self.play(temp, "Keys", [(0.1, on(48)), (0.2, pedal(127)), (0.3, off(48)), (0.4, on(50, 71))], to="sound")
            self.assertEqual(ports, {})
            self.assertTrue(self.stopped(path))
            left, right = ([x.split() for x in got() if len(x.split()) > 2 and x.split()[1] == c] for c in "01")
            self.assertEqual([" ".join(x) for x in left[:5]], ["prog 0 4", "noteon 0 48 60", "cc 0 64 127", "noteoff 0 48", "noteon 0 50 71"])
            self.assertEqual({tuple(x) for x in left[5:]}, {("noteoff", "0", "50"), ("cc", "0", "64", "0")})
            self.assertEqual([" ".join(x) for x in right[:3]], ["prog 1 0", "noteon 1 72 70", "noteoff 1 72"])       # the note that says it is ready
            self.assertEqual(sum(x[0] == "noteon" for x in right), 1 + len(session["right"]))
            down = set()
            for kind, _, p, *_ in right[1:]:
                (down.add if kind == "noteon" else down.discard)(p)
            self.assertEqual(down, set())
            self.assertIn("방금 짧은 소리가 났습니다", text)
            self.assertNotIn("FL Studio", text)

    def test_without_sound_the_reason_is_said(self):
        silent, _ = self.fluid("sleep 0.1; exit 1")
        broken, _ = self.fluid("exit")
        with open(broken, "w") as f:
            f.write("#!/bin/bash\necho 'fluidsynth: error: no sound device'\n")
        for path, font, words in ((silent + "x", silent, ("fluidsynth가 없어", silent + "x")), (silent, silent + "x", ("음색 파일이 없어", silent + "x")),
                                  (broken, broken, ("시작하지 못해", "no sound device"))):
            with mock.patch.multiple(s, FLUID=path, FONT=font), self.assertRaises(SystemExit) as e:
                s.Synth()
            for w in words:
                self.assertIn(w, str(e.exception))

    def test_sound_that_stops_ends_the_session(self):
        path, got = self.fluid('head -n 6 > "$0.got"')
        with mock.patch.multiple(s, FLUID=path, FONT=path):
            _, session, text, _ = self.play("1/1/0/70", "Keys", [(0.1, on(48)), (0.3, on(50)), (0.5, on(52))], least=0, to="sound")
        self.assertEqual(text.count("fluidsynth가 멈춰"), 1)
        self.assertNotIn("정한 시간", text)
        self.assertGreater(len(session["left"]), 0)

    def test_the_computer_keyboard_as_input(self):
        path, _ = self.fluid()
        with open(path + ".py", "w") as f:                       # its window: open, Enter, closed
            f.write("import time\nprint('ready', flush=True)\ntime.sleep(1)\nprint(flush=True)\ntime.sleep(0.2)")
        with mock.patch.multiple(s, FLUID=path, FONT=path, TYPING=path + ".py"):
            _, session, text, _ = self.play("1/1/0/70", "keys", [(0.1, on(48))], least=0, to="sound")
        self.assertIn("입력: 맥 자판", text)
        self.assertEqual(len(session["marks"]), 1)
        self.assertEqual(text.count("자판 창이 닫혀 끝냅니다"), 1)
        self.assertNotIn("정한 시간", text)
        self.assertTrue(self.stopped(path))

    def test_present_asks_a_new_process(self):
        for code, out, name, want in ((0, '["IAC 1", "Keys"]', "Keys", True), (0, '["IAC 1"]', "Keys", False), (1, "", "Keys", True)):
            with mock.patch.object(subprocess, "run", return_value=types.SimpleNamespace(returncode=code, stdout=out)):
                self.assertEqual(s.present(name), want)

    @unittest.skipUnless(mido, "mido missing")
    def test_a_second_session_is_refused(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(s, "SESSIONS", d), mock.patch.multiple(
                mido, get_input_names=lambda: [], get_output_names=lambda: []):
            first = os.open(d, os.O_RDONLY)
            fcntl.flock(first, fcntl.LOCK_EX)
            for words in ("이미 실행 중", "건반을 찾지 못했습니다"):               # the second time the first one has ended
                with self.assertRaises(SystemExit) as e:
                    s.play("", "", "auto", "auto")
                self.assertIn(words, str(e.exception))
                fcntl.flock(first, fcntl.LOCK_UN)
            os.close(first)

    def test_a_note_struck_again_keeps_its_length(self):
        """Its first sounding ends when the second begins; that end, sent later, would have cut the second one short."""
        notes, sent = [[0, 300, 72, 60, 1], [200, 700, 72, 60, 1]], []
        live = types.SimpleNamespace(turn=lambda: False, log={}, due=lambda now: [notes.pop(0) for _ in list(notes) if notes[0][0] <= now])
        with mock.patch.object(s, "Live", lambda *_: live):
            s.run(types.SimpleNamespace(hold=0, pace=1), lambda *_: None, 0.9, lambda kind, n: sent.append((kind, n[0])))
        self.assertEqual(sent, [("on", 0), ("off", 0), ("on", 200), ("off", 200)])

    def test_the_end_of_the_time_is_said(self):
        for temp, silent in (("1/1/0/70", False), ("1/1/0/70/0/0/0/60/30", True)):
            _, _, text, _ = self.play(temp, "Keys", [(0.1, on(48))])
            self.assertEqual(text.count("정한 시간"), 1)
            self.assertEqual("이제 왼손 소리도 나지 않습니다" in text, silent)

    def test_solo_waits_for_the_left_hand(self):
        with mock.patch.object(s, "HINT_S", 0.2):
            ports, session, text, _ = self.play("1/1/0/70", "Keys", [(0, pedal(127))], least=0)
            self.assertEqual((ports["IAC 2"].got, session["right"]), ([], []))
            self.assertEqual(text.count("왼손 입력이 없습니다"), 1)
            self.assertNotIn("왼손 입력을 받았습니다", text)
            _, session, text, _ = self.play("1/1/0/70", "Keys", [(0.05, off(48)), (0.1, on(48)), (0.4, off(48)), (0.5, on(50))])
        first = next(a[1] for a in session["left"] if a[0] == "on")
        self.assertGreaterEqual(min(n[1] for n in session["right"]), first // 10 * 10)
        self.assertEqual(text.count("왼손 입력을 받았습니다"), 1)
        self.assertNotIn("왼손 입력이 없습니다", text)

    def test_wait_starts_the_music_at_the_first_key(self):
        """For the model no silence comes before the first key, however long the player took."""
        plan = s.Plan(Fake(), seed=5, temp="1/1/0/70")

        def feed(inbox, clock, stop):
            time.sleep(0.2)
            inbox.put(("off", clock(), 50, 0))
            inbox.put(("on", clock() + 12000, 48, 60))         # as if 12 s had gone by
        s.run(plan, feed, 0.4, lambda *_: None, wait=True)
        self.assertGreaterEqual(plan.t0, 12000)
        self.assertEqual(plan.m.seq[3:5], [(h.INST[0], 48, 60), ("onset", 0)])

    def test_solo_that_comes_back_late_is_not_the_left_hand(self):
        acts = [(0.1, on(48)), (0.3, off(48)), (0.5, on(50, 71)), (0.7, off(50))]
        _, session, text, _ = self.play("1/1/0/70", "IAC 1", acts, back=0.093)
        self.assertEqual([(a[0], a[2], a[3]) for a in session["left"]], [("on", 48, 60), ("off", 48, 0), ("on", 50, 71), ("off", 50, 0)])
        self.assertGreater(session["echo"], 3)
        self.assertEqual(text.count("걸러 내고 있습니다"), 1)
        self.assertNotIn("주의", text)

    def test_warning_when_the_solo_comes_back_changed(self):
        def softer(m):
            return m.copy(velocity=m.velocity - 1) if m.type == "note_on" and m.velocity else m
        with mock.patch.object(s, "LEAK", 2):
            _, session, text, _ = self.play("1/1/0/70", "IAC 1", [(0.1, on(48))], back=0.02, change=softer)
        self.assertEqual(session["echo"], 0)
        self.assertEqual(text.count("되돌아온 솔로가 왼손으로"), 1)

    def test_keys_of_a_real_keyboard_are_never_filtered(self):
        with mock.patch.object(s.Echo, "back", side_effect=AssertionError):
            self.play("1/1/0/70", "Keys", [(0.1, on(48)), (0.5, off(48))])

    def test_ports(self):
        ai, bus = (("IAC 드라이버 " + x).encode().decode("mac_roman") for x in ("AI In", "버스 2"))     # as rtmidi returns them
        keys, buttons = "Piano 88 USB MIDI", "Piano 88 Transport"
        self.assertEqual(s.choose_ports([ai, bus, buttons, keys, "FL Studio out", "live solo out"], [ai, bus, keys]), (keys, bus))
        self.assertEqual(s.choose_ports([ai, bus, buttons, keys], [ai, bus, keys], "Piano", "auto"), (keys, bus))
        self.assertEqual(s.choose_ports([ai, bus, keys], [ai, bus], "AI In", "버스 2"), (ai, bus))
        self.assertEqual(s.choose_ports([ai], [ai], "virtual", "virtual"), ("virtual", "virtual"))
        self.assertEqual(s.choose_ports([ai, "web keys", keys], [ai], "auto", "virtual"), (keys, "virtual"))      # the studio page is no keyboard
        self.assertEqual(s.choose_ports([ai, "web keys", keys], [ai], "web keys", "virtual"), ("web keys", "virtual"))      # unless asked for
        self.assertEqual(s.choose_ports([ai, "DDJ-RB", keys], [ai], "auto", "virtual"), (keys, "virtual"))                 # nor is a DJ controller
        self.assertEqual(s.choose_ports([keys, s.KEYS], [], "auto", "sound"), (keys, "sound"))          # no bus is needed
        self.assertEqual(s.choose_ports([keys, s.KEYS], [], s.KEYS, "sound"), (s.KEYS, "sound"))

    def test_ports_asks_which_keyboard(self):
        ins, bus = ["IAC 버스 2", "A", "B Transport", "C"], "IAC 버스 2"
        terminal, text = mock.Mock(isatty=lambda: True), io.StringIO()
        with mock.patch.object(sys, "stdin", terminal), mock.patch("builtins.input", side_effect=["", "3", "C", "2"]) as asked, \
                contextlib.redirect_stdout(text):
            self.assertEqual(s.choose_ports(ins, [bus]), ("C", bus))
        self.assertEqual(asked.call_count, 4)
        self.assertIn("  1. A\n  2. C\n", text.getvalue())

    def test_port_errors_say_what_to_do(self):
        ai, bus = "IAC 드라이버 AI In", "IAC 드라이버 버스 2"
        for ins, outs, names, words in (
                ([ai, bus], [ai, bus], (), ("건반을 찾지 못했습니다", "play.sh fl", ai)),
                ([ai, "A Transport"], [ai, bus], (), ("건반을 찾지 못했습니다", "A Transport")),
                ([ai, s.KEYS], [], ("auto", "sound"), ("건반을 찾지 못했습니다", "play.sh sound keys")),
                ([ai, "A", "B"], [bus], (), ("여러 개", "A, B")),
                (["A"], ["A"], (), ("IAC 버스가 꺼져", "Audio MIDI 설정", "연결된 출력: A")),
                ([], [], ("AI In", "버스 2"), ("IAC 버스가 꺼져", "연결된 입력: 없음")),
                ([ai], [ai], ("AI In", "버스 2"), ('"버스 2" IAC 버스를 찾지', ai)),
                (["A", bus], [bus], ("Z",), ('"Z"에 맞는 입력', "A, " + bus))):
            with self.subTest(words[0]), mock.patch.object(sys, "stdin", io.StringIO()), self.assertRaises(SystemExit) as e:
                s.choose_ports(ins, outs, *names)
            for w in words:
                self.assertIn(w, str(e.exception))

    @unittest.skipUnless(mido, "mido missing")
    def test_any_way_to_stop_ends_the_notes_and_saves(self):
        """`play` in a process of its own; the solo notes last 2.8 s, so some sound when the signal comes."""
        for signals in ([signal.SIGINT] * 4, [signal.SIGHUP, signal.SIGINT], [signal.SIGTERM], [signal.SIGTSTP]):
            with self.subTest([x.name for x in signals]), tempfile.TemporaryDirectory() as d:
                p = subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), "player", d], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                try:
                    self.assertTrue(any("다섯 음" in x for x in p.stdout))
                    for x in signals:
                        p.send_signal(x)
                        time.sleep(0.05)
                    rest = p.stdout.read()
                    self.assertEqual(p.wait(20), 0, rest)
                finally:
                    p.kill()
                    p.stdin.close()
                    p.stdout.close()
                session, = (json.load(open(os.path.join(d, f))) for f in os.listdir(d))
                self.assertGreaterEqual(len(session["right"]), 5)
                self.assertIn(f"보낸 음 {len(session['right'])} 남은 음 0", rest)
                self.assertNotIn("정한 시간", rest)
                self.assertEqual(session["left"][0][2], 48)

    @unittest.skipUnless(mido, "mido missing")
    def test_a_killed_player_leaves_no_sound(self):
        path, _ = self.fluid()
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), "player", d, path], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, text=True)
            self.assertTrue(any("왼손 입력을 받았습니다" in x for x in p.stdout))
            p.kill()
            p.wait()
            p.stdout.close()
        self.assertTrue(self.stopped(path))

    def test_live_loop_with_a_virtual_clock(self):
        now = [0]
        q = queue.Queue()
        live = s.Live(s.Plan(Fake(), seed=5), lambda: now[0], q)
        played = []
        for t in range(0, 20000, 5):
            now[0] = t
            if t % 1000 == 0:
                q.put(("on", t, 61, 60))
            if t % 1000 == 400:
                q.put(("off", t, 61, 0))
            live.turn()
            played += live.due(t)
        self.assertGreater(len(played), 50)
        self.assertEqual([n[0] for n in played], sorted(n[0] for n in played))
        self.assertEqual(live.lens[-1], 400)
        self.assertEqual(live.log["late"], 0)
        fed = [e[0] for e in live.plan.ev if e[0][4] and e[0][0] <= now[0]]
        self.assertEqual(fed[-20:], played[-20:])          # what the model believes it played is what was played


def player(folder, fluid=None):
    """What test_any_way_to_stop_ends_the_notes_and_saves runs: `play` with stand-in ports until it is stopped. With the path of a
    stand-in for FluidSynth the hands sound there."""
    class Out(Port):
        begun = 0

        def send(self, msg):
            super().send(msg)
            self.begun += msg.type == "note_on"
            if msg.type == "note_on" and self.begun == 5:
                print("다섯 음", flush=True)

    def model(*_, **__):
        m = Fake()
        m.vocab = [t if t[0] != "dur" else ("dur", t[1] + 2600) for t in m.vocab]
        m.id = {t: i for i, t in enumerate(m.vocab)}
        return m

    def open_input(name, callback):
        threading.Timer(0.05, callback, [on(48)]).start()
        return Port()
    out = Out()
    with mock.patch.multiple(mido, open_output=lambda name: out, open_input=open_input, get_input_names=lambda: ["Keys"],
                             get_output_names=lambda: ["IAC 버스 2"]), mock.patch.multiple(
            s, MlxModel=model, SESSIONS=folder, present=lambda name: True, FLUID=fluid, FONT=fluid), mock.patch.object(time, "time", lambda: 2):
        s.play("", "", "auto", "sound" if fluid else "auto", 8, 1, "1/1/0/70")
    print("보낸 음", out.begun, "남은 음", len(out.hanging()), flush=True)


if __name__ == "__main__":
    player(*sys.argv[2:]) if sys.argv[1:2] == ["player"] else unittest.main()
