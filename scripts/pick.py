"""Pairs for contrast.py out of a model's own solos: over one left hand, the solo most like the player and one least like them
(TWO_HAND_OVERFIT.md, section 102). What the player has recorded says how they play; the model has it in its reach but rarely
hits it: three solos over one left hand differ more from each other than the personal model differs from the one it came from.

pick.py hands <songs.json> <out.json> [windows=48] [file with songs to leave out, or -]     left hands to play over, one a song
pick.py pairs <own songs.json> <songs of others.json> <judge.json> <judged windows.json> <out.json> <solos.json ...>
    `solos`: files of many_play.py over the same left hands, one for each seed. A good solo passes the limits that the recorded
    right hands of the judged windows give, the same as in the final verdict: those of other songs were stricter by far. The row format is that of contrast.py: "real" is
    the better solo, "gen" the worse one.

The player is told from others by what is played apart from how much, how high, how long and how loud: intervals, sizes and spacing
of chords, the rhythm against the solo's own median gap, steadiness, repeated notes, the number of pitch classes."""
from __future__ import annotations

import json
import os
import random
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import solo_judge as j  # noqa: E402
import two_hand as h  # noqa: E402

HOP, FEWEST = 8500, 20            # ms between the stretches of a recording; attacks a solo needs to be measured
PER_HAND, SPARE, SIZE = 2, 0.02, 0.2   # pairs of one left hand; how much less the better solo may fit the harmony and the beat; difference in the number of notes
AGAIN = 50                        # ms: one key struck twice so close is no way of playing; one such note moved a solo by up to 20 (section 99)
COPY = 0.10                       # share of a solo's 8-note runs that are also in the player's own training music, see personalize.passed
L2 = 10.0


def once(notes):
    """Without the second of two strikes of one key within AGAIN ms."""
    last, out = {}, []
    for n in sorted(notes):
        if n[2] not in last or n[0] - last[n[2]] > AGAIN:
            last[n[2]] = n[0]
            out.append(n)
    return out


def share(values, edges):
    return np.histogram(values, edges)[0] / max(1, len(values))


def features(rh):
    """One solo of h.GEN_MS as numbers, or None when it has too few attacks."""
    rh = once(rh)
    c = j.clusters(rh)
    if len(c) < FEWEST:
        return None
    line = j.top_line(rh)
    steps = [b[2] - a[2] for a, b in zip(line, line[1:]) if b[0] - a[0] < 1000]
    gaps = np.array([b[0][0] - a[0][0] for a, b in zip(c, c[1:])], float)
    chords = [sorted(n[2] for n in x) for x in c]
    inside = [b - a for x in chords for a, b in zip(x, x[1:])]
    turns = np.log2(gaps[1:] / gaps[:-1])
    wide = np.maximum(gaps, 30)
    return np.concatenate([
        share(np.clip(steps, -13, 13), np.arange(-13.5, 14.5)), share([min(5, len(x)) for x in c], np.arange(0.5, 6)),
        share(np.clip(inside, 0, 13), np.arange(-0.5, 14)),
        [np.mean(np.abs(turns) < 0.2), np.mean(np.array(steps) == 0) if steps else 0, len({n[2] % 12 for n in rh}) / 12],
        share(np.clip(np.log2(wide / np.median(wide)), -2.99, 2.99), np.linspace(-3, 3, 13))])


def stretches(notes):
    """The features of every stretch of a recording's right hand."""
    ns = sorted(n for n in notes if n[4])
    got = [features([n for n in ns if t <= n[0] < t + h.GEN_MS]) for t in range(ns[0][0], ns[-1][0] - h.GEN_MS, HOP)] if ns else []
    return [x for x in got if x is not None]


class Ear:
    """Logistic regression: the player's stretches against those of others, both sides with the same weight."""

    def __init__(self, own, others):
        x = np.array([*own, *others])
        y = np.r_[np.ones(len(own)), np.zeros(len(others))]
        w = np.where(y > 0, 0.5 / len(own), 0.5 / len(others)) * len(y)
        self.mean, self.sd = x.mean(0), x.std(0) + 1e-6
        x = np.c_[(x - self.mean) / self.sd, np.ones(len(x))]
        self.b, ridge = np.zeros(x.shape[1]), np.eye(x.shape[1]) * L2
        ridge[-1, -1] = 1e-6
        for _ in range(60):
            p = 1 / (1 + np.exp(-x @ self.b))
            d = np.linalg.solve((x * (w * p * (1 - p))[:, None]).T @ x + ridge, x.T @ (w * (p - y)) + ridge @ self.b)
            self.b -= d
            if np.abs(d).max() < 1e-7:
                break

    def __call__(self, f):
        return float(np.r_[(f - self.mean) / self.sd, 1] @ self.b)


def hands(songs, out, n=48, leave="-"):
    """Windows with both hands busy from songs of as many titles, drawn at random; `leave`: a file of songs not to use."""
    away = set() if leave == "-" else {x["title"] for x in json.load(open(leave))}
    songs, use = [x for x in json.load(open(songs)) if not j.held(x) and x["title"] not in away and x.get("artist") != "me"], []
    random.Random(h.SEED).shuffle(songs)
    for x in songs:
        at = [t for t, _, _ in j.windows(x["notes"], h.GEN_MS) if t - h.PROMPT_MS >= min(n[0] for n in x["notes"])]
        if at and len(use) < int(n) and x["title"] not in {y["title"] for y in use}:
            use.append({**x, "at": [random.Random(x["title"]).choice(at)]})
    with open(out, "w") as f:
        json.dump(use, f)
    print(f"{len(use)}구간, 연주자 {len({x.get('artist') for x in use})}명")


def limits(songs, judge):
    """What nine in ten recorded right hands of these windows reach, as in solo_judge.score."""
    got = []
    for x, mid in h.eval_windows(songs):
        part = [n for n in h.order(x["notes"]) if mid <= n[0] < mid + h.GEN_MS]
        rh, lh = j.hands(part)
        got += [j.measure(rh, lh, judge)] if len(rh) > 10 else []
    return {k: float(np.percentile([m[k] for m in got if m[k] is not None], j.GATES[k][1])) for k in ("harmony", "melody", "beat")}


def pairs(own, others, judge, need, solos):
    """(pairs, what was measured) from the solos of several seeds over the same left hands. `need`: see `limits`. The better one of a pair fits the
    harmony, the melody and the beat of recorded solos, copies at most COPY of its runs, and has about as many notes as the worse one:
    otherwise the model would learn to play more, or away from the left hand. Without the beat in this rule both pianists tried
    lost it over performed left hands, .77 to .63 and .70 (section 102)."""
    ear = Ear([x for s in own for x in stretches(s["notes"])], [x for s in others for x in stretches(s["notes"])])
    seen = {g for s in own for g in h.grams(j.top_line(j.hands(s["notes"])[0]))}
    out, log = [], []
    assert all([(r["title"], r["t0"]) for r in x] == [(r["title"], r["t0"]) for r in solos[0]] for x in solos)
    for rows in zip(*solos):
        got = []
        for r in rows:
            f, m = features(r["gen"]), j.measure(sorted(r["gen"]), r["left"], judge)
            if f is None or m["harmony"] is None or m["melody"] is None:
                continue
            runs = h.grams(j.top_line(r["gen"]))
            beat = -1.0 if m["beat"] is None else m["beat"]                      # not to be measured: never the better one
            good = all({**m, "beat": beat}[k] >= need[k] for k in need) and len(once(r["gen"])) == len(r["gen"])
            got.append({"row": r, "like": ear(f), "harmony": m["harmony"], "beat": beat, "good": good and sum(g in seen for g in runs) <= COPY * max(1, len(runs)), "n": len(r["gen"])})
        got.sort(key=lambda x: -x["like"])
        used = []
        for a in got:
            if not a["good"] or a in used or len(used) >= 2 * PER_HAND:
                continue
            b = next((b for b in reversed(got) if b not in used and b["like"] < a["like"] and abs(a["n"] - b["n"]) <= SIZE * max(a["n"], b["n"])
                      and all(a[k] >= b[k] - SPARE for k in ("harmony", "beat"))), None)
            if b:
                used += [a, b]
                out.append({**{k: a["row"][k] for k in ("title", "t0", "left")}, "real": a["row"]["gen"], "gen": b["row"]["gen"]})
                log.append((a["like"], b["like"], a["n"], b["n"], a["harmony"], b["harmony"], a["beat"], b["beat"]))
    return out, dict(zip(("like", "like_worse", "notes", "notes_worse", "harmony", "harmony_worse", "beat", "beat_worse"), np.mean(log, 0).round(3).tolist())) if log else {}


def main_pairs(own, others, judge, judged, out, *solos):
    read = lambda p: json.load(open(p))  # noqa: E731
    judge = read(judge)
    got, log = pairs([x for x in read(own) if x.get("artist") == "me"], read(others), judge, limits(read(judged), judge), [read(p) for p in solos])
    with open(out, "w") as f:
        json.dump(got, f)
    print(f"{len(got)}쌍", json.dumps(log))


if __name__ == "__main__":
    {"hands": hands, "pairs": main_pairs}[sys.argv[1]](*sys.argv[2:])
