"""A right-hand solo over a track whose beats and chords are known before it is played. docs/DJ_SOLO.md

live_solo.py answers a left hand it cannot foresee and has no beat. Here both are known: every onset the model draws goes to the
nearest place of the beat grid at once, so that the model hears itself in time and goes on from there; moving the notes afterwards
would leave it with a past that never sounded. Times in ms, notes [onset, end, pitch, velocity, hand] as in two_hand.py.
"""
from __future__ import annotations

import bisect
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import two_hand as h

NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
LETTER = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
KINDS = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
         "dim": (0, 3, 6), "aug": (0, 4, 8), "sus4": (0, 5, 7), "7sus4": (0, 5, 7, 10), "sus2": (0, 2, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "mM7": (0, 3, 7, 11), "5": (0, 7),
         "9": (0, 4, 10, 2), "maj9": (0, 4, 11, 2), "m9": (0, 3, 10, 2), "add9": (0, 4, 7, 2)}
FAST = 85                                                  # a step of the grid is at least this long, ms


def chord(name):
    """(root, pitch classes, bass) of a chord name such as F#m7 or Dm7/G; None for N (no chord)."""
    if not name or name == "N":
        return None
    top, _, low = name.partition("/")

    def note(x):
        p, k = LETTER[x[0]], 1
        while k < len(x) and x[k] in "#b":
            p, k = p + (1 if x[k] == "#" else -1), k + 1
        return p % 12, x[k:]
    if top[0] not in LETTER or note(top)[1] not in KINDS or (low and (low[0] not in LETTER or note(low)[1])):
        raise ValueError(f"모르는 코드: {name}")
    root, kind = note(top)
    return root, frozenset((root + i) % 12 for i in KINDS[kind]), note(low)[0] if low else root


def voicing(name, last=None):
    """Pitches for the left hand: the bass between F2 and E3, the other notes above it from G3 on, each as near as possible to
    the voicing before."""
    c = chord(name)
    if c is None:
        return []
    root, pcs, bass = c
    low = next(p for p in range(41, 53) if p % 12 == bass)
    mid = sum(last[1:]) / len(last[1:]) if last and len(last) > 1 else 60
    rest = sorted(pcs - {bass}) or [bass]
    up = [min((p for p in range(53, 70) if p % 12 == pc), key=lambda p: (abs(p - mid), p)) for pc in rest]
    return [low] + sorted(set(up))


def left_hand(bars, vel=62):
    """[[start ms, end ms, chord name], ...] as held chords. The model hears them; whether they sound is another matter."""
    out, last = [], None
    for a, b, name in bars:
        v = voicing(name, last)
        out += [[int(round(a)), int(round(b)) - 20, p, vel, 0] for p in v]
        last = v or last
    return out


# ---------- the grid

class Grid:
    """`beats`: ms of every beat. `steps`: places in a beat; by default as many of 2, 4, 6, 8 as leave `FAST` ms between two."""

    def __init__(self, beats, steps=0):
        gap = (beats[-1] - beats[0]) / (len(beats) - 1)
        self.steps = steps or max((k for k in (2, 4, 6, 8) if gap / k >= FAST), default=1)
        self.beats = list(beats) + [beats[-1] + gap]
        self.at = [a + (b - a) * k / self.steps for a, b in zip(self.beats, self.beats[1:]) for k in range(self.steps)]

    def slowed(self, clock, start, end):
        """The same grid in the model's time. The model learnt from solos of four or five notes a second; sixteenths at 128 BPM are 8.5.
        So it is told that time passes `clock` times as long as it does. `clock`: a number, or two: at `start` and at `end`, a straight
        line between them; the solo then becomes denser on the way while nothing changes for the model."""
        a, b = clock if isinstance(clock, (tuple, list)) else (clock, clock)
        g = Grid.__new__(Grid)
        g.steps, g.beats, g.at = self.steps, None, [self.at[0]]
        for p, q in zip(self.at, self.at[1:]):
            x = min(1.0, max(0.0, ((p + q) / 2 - start) / max(1, end - start)))
            g.at.append(g.at[-1] + (q - p) * (a + (b - a) * x))
        return g

    def moved(self, other, t):
        """The time t of this grid on the grid `other`, which has the same places."""
        k = min(max(bisect.bisect(self.at, t) - 1, 0), len(self.at) - 2)
        return other.at[k] + (t - self.at[k]) * (other.at[k + 1] - other.at[k]) / (self.at[k + 1] - self.at[k])

    def near(self, t):
        """Index of the place nearest to t."""
        i = bisect.bisect(self.at, t)
        return min((k for k in (i - 1, i) if 0 <= k < len(self.at)), key=lambda k: abs(self.at[k] - t))


# ---------- generation

def solo(m, grid, left, start, end, seed=0, temp=1.0, otemp=None, past=(), land=None, rest=0.0, bias=None, size=4):
    """Notes of the right hand from `start` until `end`, on the grid.
    `past`: notes of both hands before `start` (what the player has just played); the model goes on from them.
    `land`: pitch classes; one more note, one of these, comes exactly at `end`, after a silence of `rest` ms.
    `bias`: function of ms giving what is added to the log-probability of every token (register and density curves).
    `size`: most notes at one time."""
    torch, S = m.torch, h.SEG
    gen = torch.Generator().manual_seed(seed)
    begin = sorted(m.rh + m.lh + [m.id["<T>"]])
    onset = {v: m.id[("onset", v)] for v in range(0, S, 10)}
    durs = [m.id[t] for t in m.vocab if isinstance(t, tuple) and t[0] == "dur" and t[1] > 0]
    past = h.order([n for n in past if n[0] < start])
    left = h.order([n for n in left if start - 10 <= n[0] < end + (10 if land else 0)])
    t0 = int(min([n[0] for n in past] + [n[0] for n in left[:1]] + [start]) // 10 * 10)
    round10 = lambda t: int((t - t0) // 10 * 10)
    m.reset()
    logp = m.feed(h.to_tokens(past, t0))
    seg = round10(past[-1][0]) // S if past else 0
    low = max(round10(start), 0)                           # nothing of the right hand before this, ms after t0
    prev = round10(past[-1][0]) if past else 0             # onset of the last event in the context
    struck = [n[0] for n in reversed(past) if not n[4]]
    out, i, stop = [], 0, round10(end - (rest if land else 0))

    def warm(x):
        return h.heat(x, iter(struck), t0 + low)

    def move(to):
        """The context goes on to the segment that holds `to`."""
        nonlocal logp, seg
        if to // S > seg:
            logp = m.feed(["<T>"] * (to // S - seg))
            seg = to // S

    def put_left():
        nonlocal logp, low, prev, i
        n = left[i]
        s = max(round10(n[0]), prev)
        move(s)
        logp = m.feed([h.note_tokens(n, t0)[0], ("onset", s % S), h.note_tokens(n, t0)[2]])
        struck.insert(0, n[0])
        low, prev, i = max(low, s), s, i + 1

    def put(tok, k, durs):
        """A note at place k of the grid; its first token is in the context already."""
        nonlocal logp, low, prev
        s = round10(grid.at[k])
        lp = m.feed([("onset", s % S)])
        d = m.vocab[h.draw(torch, lp, durs, gen)][1]
        logp = m.feed([("dur", d)])
        out.append([grid.at[k], grid.at[k] + d, tok[1], tok[2], 1])
        low = prev = s

    for _ in range(20000):
        nxt = round10(left[i][0]) if i < len(left) else None
        if nxt is not None and nxt <= max(low, prev):
            put_left()
            continue
        if low >= stop:
            break
        if low >= (seg + 1) * S:
            if nxt is not None and nxt < low:
                put_left()
            else:
                move(low)
            continue
        mark, keep = m.n, logp
        q = logp + bias(t0 + low) if bias else logp
        tok, s, _ = h.next_event(torch, m, q, begin, onset, max(0, prev - seg * S), max(0, low - seg * S), gen, warm(temp), otemp=warm(otemp))
        if tok == "<T>":                                   # nothing more in this segment
            m.cut(mark)
            logp, low = keep, (seg + 1) * S
            if nxt is not None and nxt < low:
                low = nxt
            continue
        s += seg * S
        if tok[0] == h.INST[0]:                            # the left hand is known: it does not play here
            m.cut(mark)
            logp, low = keep, s + 10
            continue
        k = grid.near(t0 + s)
        if out and s - prev > 30 and grid.at[k] <= out[-1][0]:      # a new note, not one more of the chord before
            k = bisect.bisect(grid.at, out[-1][0] + 1)
        g = round10(grid.at[k]) if k < len(grid.at) else stop
        if nxt is not None and g >= nxt:                   # the left hand plays first; the choice is made again when it is heard
            m.cut(mark)
            logp = keep
            put_left()
            continue
        if g >= stop:
            m.cut(mark)
            logp = keep
            break
        same = [n for n in out[-8:] if round10(n[0]) == g]
        if g < prev or len(same) >= size or any(n[2] == tok[1] for n in same):
            m.cut(mark)
            logp, low = keep, max(low, prev) + 10
            continue
        if g // S > seg:
            m.cut(mark)
            logp = keep
            move(g)
            m.feed([tok])
        put(tok, k, durs)
    else:
        raise RuntimeError("no progress")
    if land:
        while i < len(left):
            put_left()
        k = grid.near(end)
        g = round10(grid.at[k])
        move(g)
        ref = out[-1][2] if out else 72
        fit = [j for j in m.rh if m.vocab[j][1] % 12 in land and abs(m.vocab[j][1] - ref) <= 9 and m.vocab[j][2] >= 70] or \
              [j for j in m.rh if m.vocab[j][1] % 12 in land]
        tok = m.vocab[h.draw(torch, logp, fit, gen)]
        m.feed([tok])
        put(tok, k, [j for j in durs if m.vocab[j][1] >= 300] or durs)
    return out


def on_clock(m, grid, left, start, end, clock=1.0, past=(), shape=None, rest=0.0, **k):
    """`solo` in the model's time, see `Grid.slowed`; everything given and returned is in real time. `shape`: arguments for `shape`."""
    slow = grid.slowed(clock, start, end)
    to = lambda t: grid.moved(slow, t)
    heard = lambda notes: [[to(n[0]), to(n[1]), *n[2:]] for n in notes]
    s, e = to(start), to(end)
    out = solo(m, slow, heard(left), s, e, past=heard(past), rest=e - to(end - rest), bias=shape and globals()["shape"](m, s, e, **shape), **k)
    return [[grid.at[slow.near(n[0])], slow.moved(grid, n[1]), *n[2:]] for n in out]


def shape(m, start, end, low=0.0, high=0.0, pace=0.0, centre=74, width=14.0):
    """A `bias` for `solo`: the register leans from `low` to `high` semitones off `centre` on the way from start to end, and
    silence (a new segment, or the left hand) loses `pace` at the end against the start."""
    torch = m.torch
    p, rh = torch.zeros(len(m.vocab)), torch.zeros(len(m.vocab), dtype=torch.bool)
    for j in m.rh:
        p[j], rh[j] = m.vocab[j][1], True

    def bias(t):
        x = min(1.0, max(0.0, (t - start) / max(1, end - start)))
        c = centre + low + (high - low) * x
        return torch.where(rh, -((p - c) / width) ** 2 / 2 + pace * x, torch.zeros(()))
    return bias


def play_times(notes, late=0.0):
    """What is sent to the instrument: notes of one pitch do not overlap, all sound `late` ms after their place."""
    out, last = [], {}
    for n in sorted(notes, key=lambda n: n[0]):
        k = last.get(n[2])
        if k is not None and out[k][1] > n[0] - 5:
            out[k][1] = max(out[k][0] + 20, n[0] - 5)
        last[n[2]] = len(out)
        out.append(list(n))
    return [[n[0] + late, n[1] + late, *n[2:]] for n in out]
