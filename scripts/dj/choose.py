"""Which of several solos to play. docs/DJ_SOLO.md

The solo is made before its time comes, so there can be many; each gets numbers, those that fail a limit go, the rest are ranked.
Notes [onset ms, end ms, pitch, velocity, hand].
"""
from __future__ import annotations

import bisect
import math

from solo import chord


def attacks(notes):
    """Onsets and their highest pitch; notes within 30 ms are one attack."""
    out = []
    for n in sorted(notes, key=lambda n: (n[0], n[2])):
        if out and n[0] - out[-1][0] <= 30:
            out[-1][1] = max(out[-1][1], n[2])
        else:
            out.append([n[0], n[2]])
    return out


def scale_of(name):
    """Pitch classes that are not wrong over a chord: the chord, its usual tensions, and the notes between."""
    root, pcs, _ = chord(name)
    has = {(p - root) % 12 for p in pcs}
    if 3 in has and 6 in has:
        s = {0, 1, 3, 5, 6, 8, 10}
    elif 3 in has:
        s = {0, 2, 3, 5, 7, 9, 10}
    elif 10 in has:
        s = {0, 2, 4, 5, 7, 9, 10}
    elif 4 in has:
        s = {0, 2, 4, 6, 7, 9, 11} if 11 in has else {0, 2, 4, 5, 7, 9, 11}
    else:
        s = {0, 2, 5, 7, 9, 10}
    return {(root + i) % 12 for i in s}, pcs


def again(p, most=8):
    """Longest stretch of `p` that repeats the 1 to `most` values before it, as a share of `p`. Three in four 17 s of pianists have .071 or less."""
    best = 0
    for per in range(1, most + 1):
        run = 0
        for i in range(per, len(p)):
            run = run + 1 if p[i] == p[i - per] else 0
            best = max(best, run)
    return best / max(1, len(p))


STRONG, WEAK = 70, 35                                                  # of 99: a pitch class that a bar of the track plainly holds, and one it hardly does


def numbers(notes, bars, beats, start, end, pitch=None, use=None):
    """What can be said about one solo. `bars`: [[start ms, end ms, chord name], ...]. `pitch`: what sounds in each of these bars of
    the track, 12 numbers from 0 to 99 (track.py): the names of the chords may be wrong, these are what the solo is heard against.
    `use`: the pitch classes that fit each bar, when the names are not the user's own. All seven: the others are wrong. Fewer: the
    scale is not known, and of the others only those count as wrong that rub against the track."""
    a = attacks(notes)
    gap = (beats[-1] - beats[0]) / (len(beats) - 1)
    if len(a) < 4:
        return {"notes": len(a)}
    at = [b[0] for b in bars]
    inside = held = strong = good = heard = clash = 0.0
    for n in notes:
        k = bisect.bisect(at, n[0] + 1) - 1
        w, p, rubs, there = min(n[1] - n[0], gap), n[2] % 12, False, ()
        if pitch and 0 <= k < len(pitch):
            row = pitch[k]
            rubs = row[p] < WEAK and max(row[(p + 1) % 12], row[p - 1]) >= STRONG       # a semitone beside what is heard
            there = [i for i in range(12) if row[i] >= STRONG]
            heard += w
            clash += w * rubs
        if k < 0 or bars[k][2] == "N":
            continue
        s, pcs = scale_of(bars[k][2])
        if use and k < len(use):
            s = use[k]
            if len(s) < 7 and p not in s and not rubs:
                continue
        held += w
        inside += w * (p in s)
        i = min(range(max(0, bisect.bisect(beats, n[0]) - 1), min(len(beats), bisect.bisect(beats, n[0]) + 1)), key=lambda i: abs(beats[i] - n[0]))
        if abs(beats[i] - n[0]) < 5 and n[1] - n[0] >= gap / 3:                # on the beat and long enough to be heard as a goal
            strong += 1
            good += p in pcs or p in there
    iv = [q[1] - p[1] for p, q in zip(a, a[1:])]
    tri = [tuple(iv[k:k + 4]) for k in range(len(iv) - 3)]
    io = [q[0] - p[0] for p, q in zip(a, a[1:])]
    line = longest = 1
    for i in io:
        line = line + 1 if i <= .45 * gap else 1                       # no sixteenth left out
        longest = max(longest, line)
    full = []
    for b in bars:
        x = [t for t, _ in a if b[0] - 1 <= t < b[1] - 1]
        size = sum(b[0] - 1 <= n[0] < b[1] - 1 for n in notes) / max(1, len(x))
        full.append(size >= 3 or len(x) >= 12 and max(q - p for p, q in zip([b[0], *x], [*x, b[1]])) <= .45 * gap)
    third = (end - start) / 3
    part = [[x for x in a if start + third * k <= x[0] < start + third * (k + 1)] for k in range(3)]
    mean = lambda x: sum(x) / len(x) if x else 0.0
    return {"notes": len(a), "rate": len(a) / (end - start) * 1000, "inside": inside / held if held else 1.0, "goal": good / strong if strong else 1.0,
            "clash": clash / heard if heard else 0.0,
            "loop": 1 - len(set(tri)) / len(tri) if tri else 0.0, "again": again([x[1] for x in a]), "same": sum(i == 0 for i in iv) / len(iv), "leap": sum(abs(i) > 12 for i in iv) / len(iv),
            "line": longest, "full": sum(full) / max(1, len(full)), "hole": max(io) / gap, "kinds": len({x[1] % 12 for x in a}), "top": max(x[1] for x in a), "low": min(x[1] for x in a),
            "climb": mean([x[1] for x in part[2]]) - mean([x[1] for x in part[0]]), "push": (len(part[2]) + 1) / (len(part[0]) + 1)}


LIMITS = {"rate": (2.0, 11.0), "inside": (0.70, 1.0), "goal": (0.45, 1.0), "loop": (0.0, 0.30), "again": (0.0, 0.071), "same": (0.0, 0.25), "leap": (0.0, 0.15), "hole": (0.0, 6.0), "kinds": (6, 12)}


def failed(x):
    return [k for k, (a, b) in LIMITS.items() if not a <= x.get(k, -1) <= b]


def dense(x):
    """It hardly rests: more attacks in a row than nine in ten 16 s of recorded players have, or too many bars that are filled up or are
    chords of three and more throughout. Not a fault that rules a solo out, but it goes behind the others. That takes 32 solos: of 16 too
    few were left to choose the player's own from (docs/experiments/TWO_HAND_OVERFIT.md, 143 and 144)."""
    return x.get("line", 0) > 27 or x.get("full", 0) > .2


def rank(items, like=None):
    """Indices, best first. Fewest failed limits, then those that rest, then the most like the player (`like`: a number for each, when
    a personal model can tell), then the better arc towards the drop."""
    def key(k):
        x = items[k]
        arc = math.tanh(x.get("climb", 0) / 6) + math.tanh(math.log(max(0.1, x.get("push", 1)))) + x.get("inside", 0) + 0.5 * x.get("goal", 0) - x.get("loop", 1) - 3 * x.get("clash", 0)
        return len(failed(x)), dense(x), -(like[k] if like else 0.0), -arc
    return sorted(range(len(items)), key=key)
