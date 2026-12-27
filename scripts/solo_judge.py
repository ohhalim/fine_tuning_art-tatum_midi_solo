"""Automatic judge for a right-hand solo over a left hand (docs/experiments/TWO_HAND_OVERFIT.md, section 9).

It replaces listening only in the narrow sense "are the notes inside the range of real solos"; it is not a quality claim.
  split <midi root> <out json>          hands for every recording (outside the repository), 3 processes
  fit   <all json> <model json>         harmony and melody models from pianists other than the target
  score <gen json> <model json> <data json> <out>   generated windows against the real ones and broken ones
  taste <all json> <out json> [model json]        stretches of all pianists inside the ranges the user liked, for training
  mix <data json> <taste json> <out json>         one pianist's solo stretches with liked stretches of others that keep time
  plain <data json> <solo stretches json> <out>   the performances plus the solo stretches over plain held chords
  blocks <data json> <out json>                   held-out songs with the left hand reduced to block chords
  labels <model json> <out>             the user's old answers: 14 licks, 18 clips, 11 Aria excerpts
  check <all json> <model json> <out>   validation: real solos against broken ones, and the user's old answers
Notes are [onset ms, end ms, pitch, velocity, hand].
"""
from __future__ import annotations

import collections
import glob
import hashlib
import inspect
import json
import math
import os
import random
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from two_hand import HELD, clusters, grams, order, split_hands, title  # noqa: E402

TARGET = "Barry Harris"
WIN = 17000
GAP = 350            # ms; a longer gap ends a phrase
LH_MEMORY = 1500     # ms of left hand that counts as the current harmony
ORDER = 5


# ---------- data

def _one(p):
    import warnings
    import pretty_midi
    warnings.simplefilter("ignore")
    try:
        ns = [[round(n.start * 1000), round(n.end * 1000), n.pitch, n.velocity]
              for i in pretty_midi.PrettyMIDI(p).instruments for n in i.notes]
    except Exception as e:
        return {"path": p, "error": str(e)[:80]}
    return {"artist": p.split(os.sep)[-3], "title": title(p), "notes": split_hands(ns)} if len(ns) > 200 else {"path": p, "error": "short"}


def split(root, out):
    import multiprocessing as mp
    files = sorted(glob.glob(os.path.join(root, "*", "*", "*", "*.mid*")))
    with mp.Pool(3) as pool:
        got = pool.map(_one, files, chunksize=20)
    ok = [g for g in got if "notes" in g]
    json.dump(ok, open(out, "w"))
    print(len(files), "files", len(ok), "kept", sum(len(g["notes"]) for g in ok), "notes",
          collections.Counter(g["error"] for g in got if "error" in g).most_common(3))


# ---------- measures

def top_line(rh):
    return [max(c, key=lambda n: n[2]) for c in clusters(rh)]


def chroma_at(lh, t):
    """12 weights of the left hand sounding or struck shortly before t, and the lowest recent pitch class."""
    v, low = np.zeros(12), None
    for n in lh:
        if n[0] > t:
            break
        if n[1] < t - LH_MEMORY and n[0] < t - LH_MEMORY:
            continue
        w = 1.0 if n[1] >= t else math.exp(-(t - max(n[0], n[1])) / 700)
        v[n[2] % 12] += w
        if low is None or n[2] <= low:
            low = n[2]
    s = v.sum()
    return (v / s if s > 0 else v), (low % 12 if low is not None else None)


def harmony_rows(rh, lh, every=1):
    lh = order(lh)
    out = []
    for n in top_line(rh)[::every]:
        near = [x for x in lh if n[0] - 6000 <= x[0] <= n[0]]
        v, low = chroma_at(near, n[0])
        if low is not None:
            out.append((n[2] % 12, v, low, min(1000, n[1] - n[0])))
    return out


def rolled(v, low):
    """Row k: features of the left hand seen from pitch class k (interval k -> note)."""
    r = np.stack([np.roll(v, -k) for k in range(12)])            # r[k][i] = weight of the note i semitones above k
    b = np.zeros((12, 12))
    for k in range(12):
        b[k][(k - low) % 12] = 1.0
    return np.concatenate([r, b], 1)


def fit_harmony(rows, steps=300):
    import torch
    x = torch.tensor(np.stack([rolled(v, low) for _, v, low, _ in rows]), dtype=torch.float32)
    y = torch.tensor([p for p, *_ in rows])
    w = torch.zeros(24, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(x @ w, y) + 1e-4 * (w ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach().tolist(), float(loss)


def harmony(rh, lh, w):
    """Mean over notes of log p(note) minus the mean over the 11 transpositions of the whole right hand; and its rank."""
    rows = harmony_rows(rh, lh)
    if len(rows) < 8:
        return None, None
    s = np.zeros(12)
    for p, v, low, _ in rows:
        z = rolled(v, low) @ np.array(w)
        lp = z - np.log(np.exp(z).sum())
        s += lp[(p + np.arange(12)) % 12]
    s /= len(rows)
    return float(s[0] - s[1:].mean()), int((s > s[0]).sum())


def phrases(line):
    out = [[line[0]]] if line else []
    for a, b in zip(line, line[1:]):
        if b[0] - a[0] > GAP:
            out.append([])
        out[-1].append(b)
    return out


def symbols(ph):
    """Interval clipped to an octave, with the rounded log2 ratio of successive onset gaps."""
    iv = [max(-12, min(12, b[2] - a[2])) for a, b in zip(ph, ph[1:])]
    io = [max(20, b[0] - a[0]) for a, b in zip(ph, ph[1:])]
    r = [0] + [max(-2, min(2, round(math.log2(b / a)))) for a, b in zip(io, io[1:])]
    return ["^"] * (ORDER - 1) + [f"{a}|{b}" for a, b in zip(iv, r)]


def fit_melody(lines):
    c = [collections.defaultdict(collections.Counter) for _ in range(ORDER)]
    for line in lines:
        for ph in phrases(line):
            s = symbols(ph)
            for i in range(ORDER - 1, len(s)):
                for k in range(ORDER):
                    c[k][" ".join(s[i - k:i])][s[i]] += 1
    return c


def melody(line, c):
    """Mean log probability per interval, Witten-Bell backoff."""
    tot = n = 0
    for ph in phrases(line):
        s = symbols(ph)
        for i in range(ORDER - 1, len(s)):
            p = 1 / 125
            for k in range(ORDER):
                d = c[k].get(" ".join(s[i - k:i]))
                if d:
                    N, T = sum(d.values()), len(d)
                    p = (d.get(s[i], 0) + T * p) / (N + T)
            tot += math.log(p)
            n += 1
    return tot / n if n >= 8 else None


def direction(line):
    """Mean number of intervals before the line turns (gaps under 250 ms, repeated notes skipped)."""
    runs, cur, sign = [], 0, 0
    for a, b in zip(line, line[1:]):
        d = b[2] - a[2]
        if b[0] - a[0] >= 250:
            if cur:
                runs.append(cur)
            cur = sign = 0
        elif d:
            if (d > 0) - (d < 0) == sign:
                cur += 1
            else:
                if cur:
                    runs.append(cur)
                cur, sign = 1, (d > 0) - (d < 0)
    if cur:
        runs.append(cur)
    return sum(runs) / len(runs) if runs else None


def shared_beat(rh, lh, width=35):
    """Share of left-hand attacks met by a right-hand attack, minus the mean share with the left hand moved."""
    a = np.array(sorted(c[0][0] for c in clusters(rh)))
    b = np.array([c[0][0] for c in clusters(lh)])
    if len(a) < 5 or len(b) < 5:
        return None

    def hit(s):
        x = b + s
        i = np.clip(np.searchsorted(a, x), 1, len(a) - 1)
        return float((np.minimum(abs(a[i] - x), abs(a[i - 1] - x)) <= width).mean())
    return hit(0) - float(np.mean([hit(s) for s in (-730, -490, -310, -170, 170, 310, 490, 730)]))


def loop(line):
    """Longest stretch (in notes) that repeats the 1-8 notes before it, as a share of the line."""
    p, best = [n[2] for n in line], 0
    for per in range(1, 9):
        run = 0
        for i in range(per, len(p)):
            run = run + 1 if p[i] == p[i - per] else 0
            best = max(best, run)
    return best / max(1, len(p))


def measure(rh, lh, model, seen=None):
    line = top_line(rh)
    h, rank = harmony(rh, lh, model["harmony"]) if lh else (None, None)
    big = [abs(b[2] - a[2]) for a, b in zip(line, line[1:]) if b[0] - a[0] < 250]
    span = (line[-1][0] - line[0][0]) / 1000 if len(line) > 1 else 0
    ph = [len(x) for x in phrases(line)]
    out = {"harmony": h, "harmony_rank": rank, "melody": melody(line, model["melody"]), "direction": direction(line),
           "per_s": (len(line) - 1) / span if span else None, "leaps": sum(x >= 7 for x in big) / len(big) if big else None,
           "beat": shared_beat(rh, lh) if lh else None, "loop": loop(line), "phrase": float(np.mean(ph)) if ph else None,
           "chords": 1 - sum(len(c) == 1 for c in clusters(rh)) / max(1, len(clusters(rh)))}
    if seen is not None:
        g = grams(line)
        out["copied"] = sum(x in seen for x in g) / max(1, len(g))
    return out


# ---------- fit and validation

def held(s):
    return any(s["title"].lower().startswith(h.lower()) for h in HELD)


def hands(notes):
    return [n for n in notes if n[4]], [n for n in notes if not n[4]]


def fit(all_json, out):
    rng = random.Random(0)
    songs = [s for s in json.load(open(all_json)) if s["artist"] != TARGET and not held(s)]
    rng.shuffle(songs)
    test, songs = songs[:150], songs[150:]
    rows, lines = [], []
    for s in songs[:500]:
        rh, lh = hands(s["notes"])
        r = harmony_rows(rh[:400], lh[:400], 3)
        rows += r
    for s in songs:
        lines.append(top_line(hands(s["notes"])[0]))
    w, loss = fit_harmony(rng.sample(rows, min(40000, len(rows))))
    json.dump({"harmony": w, "harmony_ce": loss, "melody": fit_melody(lines), "test": [[s["artist"], s["title"]] for s in test]}, open(out, "w"))
    print("harmony CE", round(loss, 3), "uniform", round(math.log(12), 3), "weights (interval above/below, bass)",
          [round(x, 1) for x in w], "lines", len(lines))


def windows(notes, size=WIN):
    ns = order(notes)
    for t0 in range(ns[0][0], ns[-1][0] - size, size):
        part = [n for n in ns if t0 <= n[0] < t0 + size]
        rh, lh = hands(part)
        if len(clusters(rh)) / size * 1000 >= 3 and len(clusters(lh)) / size * 1000 >= 1:
            yield t0, rh, lh


def auc(a, b):
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b)) if a and b else None


def corrupt(rh, rng, kind, other):
    if kind == "moved":
        k = rng.choice([1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5])
        return [[n[0], n[1], n[2] + k, *n[3:]] for n in rh]
    if kind == "foreign":
        d = rh[0][0] - other[0][0]
        return [[n[0] + d, n[1] + d, *n[2:]] for n in other]
    p = [n[2] for n in rh]                                    # shuffled inside blocks of 8 notes: same notes, no line
    for i in range(0, len(p), 8):
        q = p[i:i + 8]
        rng.shuffle(q)
        p[i:i + 8] = q
    return [[n[0], n[1], x, *n[3:]] for n, x in zip(rh, p)]


def check(all_json, model_json, out):
    rng = random.Random(1)
    model = json.load(open(model_json))
    test = {tuple(x) for x in model["test"]}
    songs = json.load(open(all_json))
    sets = {"other pianists": [s for s in songs if (s["artist"], s["title"]) in test],
            "held-out Barry Harris": [s for s in songs if s["artist"] == TARGET and held(s)]}
    rep = {}
    for name, ss in sets.items():
        w = [x for s in ss for x in windows(s["notes"])]
        rng.shuffle(w)
        w = w[:120]
        m = {"real": [measure(rh, lh, model) for _, rh, lh in w]}
        for kind in ("moved", "foreign", "shuffled"):
            m[kind] = [measure(corrupt(rh, rng, kind, w[(i + 7) % len(w)][1]), lh, model) for i, (_, rh, lh) in enumerate(w)]
        rep[name] = {"windows": len(w), "auc_real_over": {k: {f: round(auc([x[f] for x in m["real"]], [x[f] for x in m[k]]) or 0, 2)
                                                          for f in ("harmony", "melody", "direction", "beat")} for k in m if k != "real"},
                     "real_range": {f: [round(float(q), 3) for q in np.percentile([x[f] for x in m["real"] if x[f] is not None], [10, 50, 90])]
                                    for f in m["real"][0]}}
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


GATES = {"harmony": ("min", 10), "melody": ("min", 10), "beat": ("min", 10), "loop": ("max", 90)}
TASTE = {"direction": 1.7, "per_s": 5.7, "phrase": 6.0}
NEED = 0.70
BEAT = 0.0714        # the beat line of one pianist (TARGET) fails 75 of 105 songs of 57 others; with this one the four lines are equally strict (section 107)


def separable(a, b, names, folds=5):
    """Cross-validated AUC of a logistic model telling a from b; 0.5 = cannot tell."""
    import torch
    x = np.array([[m[f] if m[f] is not None else np.nan for f in names] for m in a + b], dtype=float)
    x = np.where(np.isnan(x), np.nanmedian(x, 0), x)
    x = (x - x.mean(0)) / (x.std(0) + 1e-9)
    y = np.array([1.0] * len(a) + [0.0] * len(b))
    idx = np.random.default_rng(0).permutation(len(y))
    score = np.zeros(len(y))
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        w = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
        X, Y = torch.tensor(x[tr]), torch.tensor(y[tr])
        opt = torch.optim.LBFGS([w], max_iter=100)

        def loss():
            opt.zero_grad()
            v = torch.nn.functional.binary_cross_entropy_with_logits(X @ w[1:] + w[0], Y) + 0.02 * (w[1:] ** 2).sum()
            v.backward()
            return v
        opt.step(loss)
        score[te] = x[te] @ w.detach().numpy()[1:] + float(w[0])
    return auc(list(score[y == 1]), list(score[y == 0]))


def fingerprint(files):
    """SHA-256 of everything a verdict depends on: the code and limits of the measures, and the judge and test files."""
    parts = (top_line, chroma_at, harmony_rows, rolled, harmony, phrases, symbols, melody, direction, shared_beat, loop, measure,
             held, hands, clusters, order)
    out = {"measures": hashlib.sha256("".join(map(inspect.getsource, parts)).encode() +
                                      repr((GATES, NEED, WIN, GAP, LH_MEMORY, ORDER)).encode()).hexdigest()}
    for f in files:
        with open(f, "rb") as x:
            out[os.path.basename(f)] = hashlib.sha256(x.read()).hexdigest()
    return out


def freeze(out, *files):
    """Records the fingerprint when criteria are registered."""
    with open(out, "w") as f:
        json.dump(fingerprint(files), f, indent=1)
        f.write("\n")


def frozen(record, *files):
    """Refuses to go on when the measures or a test file are not the registered ones."""
    old, new = json.load(open(record)), fingerprint(files)
    bad = [k for k in new if old.get(k) != new[k]]
    if bad:
        raise SystemExit(f"채점 거부: 등록한 뒤 바뀜({', '.join(bad)}). 의도한 변경이면 이유를 실험 문서에 적고 freeze로 다시 등록한 뒤 "
                         "비교할 이전 결과도 다시 채점")


def interval(inside, places, reps=2000):
    """95% range of a pass rate. The same place played with several seeds is one draw, not several."""
    by = collections.defaultdict(list)
    for x, p in zip(inside, places):
        by[p].append(x)
    v, rng = np.array([(sum(x), len(x)) for x in by.values()], float), np.random.default_rng(0)
    t = v[rng.integers(0, len(v), (reps, len(v)))].sum(1)
    return [round(float(x), 2) for x in np.percentile(t[:, 0] / t[:, 1], (2.5, 97.5))]


def score(gen_json, model_json, data_json, out):
    """Registered comparison of generated windows with the real right hand of the same windows."""
    model, rows = json.load(open(model_json)), json.load(open(gen_json))
    seen = {g for s in json.load(open(data_json)) if not held(s) for g in grams(top_line(hands(s["notes"])[0]))}
    rng = random.Random(2)
    sets = {"real": [r["real"] for r in rows], "gen": [r["gen"] for r in rows]}
    for kind in ("moved", "foreign", "shuffled"):
        sets[kind] = [corrupt(r["real"], rng, kind, rows[(i + 5) % len(rows)]["real"]) for i, r in enumerate(rows)]
    m = {k: [measure(x, r["left"], model, seen) if len(x) > 10 else None for x, r in zip(v, rows)] for k, v in sets.items()}
    empty = sum(x is None for x in m["gen"])
    lim = {f: float(np.percentile([x[f] for x in m["real"] if x[f] is not None], q)) for f, (_, q) in GATES.items()}
    lim["beat"] = min(lim["beat"], BEAT)
    rep = {"windows": len(rows), "empty": empty, "limits": lim, "sets": {}}
    places = [(r["title"], r["t0"]) for r in rows]
    for k, v in m.items():
        ins = {f: [x is not None and x[f] is not None and (x[f] >= lim[f] if side == "min" else x[f] <= lim[f]) for x in v]
               for f, (side, _) in GATES.items()}
        ok = {f: float(np.mean(x)) for f, x in ins.items()}
        if k == "gen":
            rep["interval"] = {f: interval(x, places) for f, x in ins.items()}
        taste = float(np.mean([x is not None and all((x[f] or 0) >= t for f, t in TASTE.items()) for x in v]))
        good = [x for x in v if x is not None]
        rep["sets"][k] = {"share_inside": {f: round(x, 2) for f, x in ok.items()}, "taste_share": round(taste, 2),
                          "median": {f: round(float(np.median([x[f] for x in good if x[f] is not None] or [np.nan])), 3) for f in good[0]}}
    names = [f for f in m["real"][0] if f not in ("harmony_rank", "copied")]
    rep["auc_real_from_gen"] = round(separable(m["real"], [x for x in m["gen"] if x], names), 2)
    rep["pass"] = all(x >= NEED for x in rep["sets"]["gen"]["share_inside"].values()) and empty == 0
    rep["edge"] = [f for f, (a, b) in rep["interval"].items() if a < NEED <= b]
    json.dump(rep, open(out, "w"), indent=1)
    print("windows", len(rows), "empty", empty, "PASS" if rep["pass"] else "FAIL", "| real-from-gen AUC", rep["auc_real_from_gen"])
    for k, v in rep["sets"].items():
        print(f"{k:9s} inside {v['share_inside']} taste {v['taste_share']}")
        if k in ("real", "gen"):
            print("          median", v["median"])
    print("gen 95% ", rep["interval"], "| 경계(합격선이 범위 안):", ", ".join(rep["edge"]) or "없음")


def liked(rh):
    """Is this right hand a solo line inside the ranges the user liked so far (fast, long runs, long phrases)?"""
    if len(rh) < 20:
        return False
    line = top_line(rh)
    span = (line[-1][0] - line[0][0]) / 1000
    single = sum(len(c) == 1 for c in clusters(rh)) / len(clusters(rh))
    ph = phrases(line)
    return bool(span and (len(line) - 1) / span >= TASTE["per_s"] and direction(line) >= TASTE["direction"]
                and len(line) / len(ph) >= TASTE["phrase"] and single >= 0.7 and loop(line) <= 0.105)


def liked_parts(s, size=WIN, hop=WIN // 2, weights=None):
    """Stretches of a song where every window is liked, as (start, end) in ms. With harmony weights a window must also keep
    the beat with the left hand and fit its harmony better than most other keys (TIGHT)."""
    ns, out = order(s["notes"]), []
    for t0 in range(ns[0][0], ns[-1][0] - size, hop):
        rh, lh = hands([n for n in ns if t0 <= n[0] < t0 + size])
        if len(clusters(lh)) / size * 1000 >= 1 and liked(rh) and (weights is None or tight(rh, lh, weights)):
            if out and out[-1][1] >= t0:
                out[-1][1] = t0 + size
            else:
                out.append([t0, t0 + size])
    return out


TIGHT = {"beat": 0.15, "harmony": 0.10, "rank": 2}


def tight(rh, lh, weights):
    b = shared_beat(rh, lh)
    if b is None or b < TIGHT["beat"]:
        return False
    m, rank = harmony(rh, lh, weights)
    return m is not None and m >= TIGHT["harmony"] and rank <= TIGHT["rank"]


def _parts(a):
    return liked_parts(a[0], weights=a[1])


def taste(all_json, out, model_json=None):
    """Training set of liked stretches from every pianist (held-out titles left out), one entry per stretch.
    With the judge model only stretches that also pass TIGHT are kept."""
    w = json.load(open(model_json))["harmony"] if model_json else None
    from multiprocessing import Pool
    songs = json.load(open(all_json))
    free = [s for s in songs if not held(s) and len(s["notes"]) > 100]
    with Pool(5) as p:
        got = p.map(_parts, [(s, w) for s in free], chunksize=20)
    res, who = [{**s, "held": True} for s in songs if held(s) and s["artist"] == TARGET], {}
    for s, parts in zip(free, got):
        for a, b in parts:
            res.append({**s, "title": s["title"], "held": False, "notes": [n for n in order(s["notes"]) if a - 4000 <= n[0] < b]})
            who.setdefault(s["artist"], [0, 0])
            who[s["artist"]][0] += 1
            who[s["artist"]][1] += round((b - a) / 1000)
    json.dump(res, open(out, "w"))
    print("stretches", sum(v[0] for v in who.values()), "minutes", round(sum(v[1] for v in who.values()) / 60),
          "notes", sum(len(s["notes"]) for s in res if not s["held"]))
    print(sorted(((v[1], v[0], k) for k, v in who.items()), reverse=True)[:14], {k: v for k, v in who.items() if "Tigran" in k})


def solo_parts(s, size=WIN, hop=WIN // 2, per_s=4.5, single=0.6):
    """Stretches of a song where the right hand plays a line rather than chords or a slow theme."""
    ns, out = order(s["notes"]), []
    for t0 in range(ns[0][0], ns[-1][0] - size, hop):
        rh, lh = hands([n for n in ns if t0 <= n[0] < t0 + size])
        c = clusters(rh)
        if len(c) < 20 or len(clusters(lh)) / size * 1000 < 1:
            continue
        line = top_line(rh)
        if (len(line) - 1) * 1000 / (line[-1][0] - line[0][0]) >= per_s and sum(len(x) == 1 for x in c) / len(c) >= single:
            if out and out[-1][1] >= t0:
                out[-1][1] = t0 + size
            else:
                out.append([t0, t0 + size])
    return out


def mix(data_json, taste_json, out, times=6, beat=0.22):
    """One pianist's solo stretches (repeated) with the liked stretches of others that keep time as well as that pianist."""
    res, me, rest = [], 0, 0
    for s in json.load(open(data_json)):
        if held(s):
            res.append({**s, "artist": TARGET, "held": True})
            continue
        for a, b in solo_parts(s):
            me += (b - a) / 60000
            res += [{**s, "artist": TARGET, "notes": [n for n in order(s["notes"]) if a - 4000 <= n[0] < b]}] * int(times)
    for s in json.load(open(taste_json)):
        if held(s) or s["artist"] == TARGET:
            continue
        rh, lh = hands(s["notes"])
        if (shared_beat(rh, lh) or 0) >= float(beat):
            rest += (s["notes"][-1][0] - s["notes"][0][0]) / 60000
            res.append(s)
    json.dump(res, open(out, "w"))
    print(TARGET, round(me), "minutes x", times, "| others", round(rest), "minutes | notes", sum(len(s["notes"]) for s in res if not held(s)))


SPACINGS = (700, 1200, 2000, 3000, 4000)          # ms between the chords of a player who holds them


def block_left(notes, every=1000, rng=None):
    """The performed left hand reduced to what a beginner would play: at a performed onset at most once per `every` ms, the
    lowest note plus up to three other pitch classes of that second as one chord between C3 and D4, held until the next one unless
    that is far away. With `rng` the chords differ in loudness and their notes in onset, as those of a real hand do."""
    rh, lh = hands(order(notes))
    out, i = [], 0
    while i < len(lh):
        k = i
        while k < len(lh) and lh[k][0] < lh[i][0] + every:
            k += 1
        group, t = lh[i:k], lh[i][0]
        end = lh[k][0] if k < len(lh) and lh[k][0] - t < max(3000, 2 * every) else t + 1000
        low = min(n[2] for n in group)
        pcs = [p for p, _ in collections.Counter(n[2] % 12 for n in group if n[2] % 12 != low % 12).most_common(3)]
        loud = rng.randint(40, 95) if rng else 60
        for p in [low] + [48 + p if 48 + p > low else 60 + p for p in pcs]:
            out.append([t + min(30, int(rng.expovariate(1 / 8))), end - 30, p, loud + rng.randint(-5, 5), 0] if rng else [t, end - 30, p, 60, 0])
        i = k
    return order(out + rh)


def blocks(data_json, out):
    """Held-out songs with the left hand as plain block chords. An input test for the model, not something to listen to."""
    songs = [s for s in json.load(open(data_json)) if held(s)]
    res = [{**s, "at": [t0 for t0, _, _ in windows(s["notes"]) if t0 - 8000 >= min(n[0] for n in s["notes"])], "notes": block_left(s["notes"])} for s in songs]
    json.dump(res, open(out, "w"))
    print("songs", len(res), "windows", sum(len(s["at"]) for s in res))


def fold(notes):
    """Left-hand chords in one hand's reach: the lowest note between F2 and E3, the others within the octave above it."""
    out, c = [n for n in notes if n[4]], []
    for n in sorted(n for n in notes if not n[4]) + [[math.inf] * 5]:
        if c and n[0] - c[0][0] > 60:
            low = min(x[2] for x in c)
            out += [[*x[:2], 41 + (low - 41) % 12 + (x[2] - low) % 12, *x[3:]] for x in c]
            c = []
        c.append(n)
    return order(out)


def fits(notes, weights, least=0.17):
    """Does the right hand belong to this left hand in every window: better in its own key than in any other, and clearly so?"""
    rh, lh = hands(order(notes))
    res = []
    for t in range(rh[0][0], max(rh[0][0], rh[-1][0] - 6000) + 1, WIN):
        m, rank = harmony([n for n in rh if t <= n[0] < t + WIN], [n for n in lh if t - 4500 <= n[0] < t + WIN], weights)
        if m is not None:
            res.append(m >= least and rank == 0)
    return bool(res) and all(res)


def over_chords(notes, w, rng, beat=0):
    """A solo in stretches of 21 s whose left hand is reduced to one held chord every 0.7, 1.2, 2, 3 or 4 s: (spacing, notes) with
    a spacing at which the solo fits the chords, half of the chords folded into one hand, or (None, None) when there is none."""
    a, e = notes[0][0], notes[-1][0]
    k = max(1, round((e - a) / 21000))
    for i in range(k):
        part = [x for x in notes if a + (e - a) * i / k <= x[0] < a + (e - a) * (i + 1) / k + (i == k - 1)]
        for every in rng.sample(SPACINGS, len(SPACINGS)) if 0 < sum(x[4] for x in part) < len(part) else ():
            held_ = block_left(part, every, rng)
            if sum(x[4] for x in held_) >= 40 and fits(held_, w) and (not beat or (shared_beat(*hands(held_)) or 0) >= beat):
                yield every, fold(held_) if rng.random() < 0.5 else held_
                break
        else:
            yield None, None


def plain(data_json, solos_json, out, times=3, model_json=None, beat=0):
    """Training songs for a player who holds plain chords: the pianist as performed (repeated `times`, so that both kinds
    weigh about the same), plus solo stretches whose left hand is reduced to one held chord every 0.7, 1.2, 2, 3 or 4 s.
    One chord for several seconds of changing harmony teaches the model not to listen to it. With `model_json` a stretch (cut
    to 21 s) is kept only with a spacing at which the solo fits the chords, and half of the chords are folded into one hand.
    With `beat` its two hands must also share the beat at least that much."""
    songs = json.load(open(data_json))
    rng, res, n = random.Random(0), songs + [s for s in songs if not held(s)] * (int(times) - 1), [0, 0]
    n[0] = sum(len(s["notes"]) for s in res if not held(s))
    w, kept = json.load(open(model_json))["harmony"] if model_json else None, collections.Counter()
    for s in json.load(open(solos_json)):
        if held(s):
            continue
        if w is None:
            res.append({**s, "notes": block_left(s["notes"], rng.choice(SPACINGS), rng)})
            n[1] += len(res[-1]["notes"])
            continue
        for every, notes in over_chords(s["notes"], w, rng, float(beat)):
            kept[every or "dropped"] += 1
            if every:
                res.append({**s, "notes": notes})
                n[1] += len(notes)
    json.dump(res, open(out, "w"))
    print("songs", len(res), "| notes as performed", n[0], "| over plain chords", n[1], "|", dict(kept))


def labels(model_json, out):
    import pretty_midi
    import re
    model = json.load(open(model_json))
    box, docs = "/Users/ohhalim/git_box/", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "experiments")

    def read(p):
        return split_hands([[round(n.start * 1000), round(n.end * 1000), n.pitch, n.velocity]
                            for i in pretty_midi.PrettyMIDI(p).instruments for n in i.notes])
    sets = {"licks": [], "clips": [], "aria": []}
    for a in json.load(open(f"{docs}/ref_clip_licks/listening.json"))["answers"]:
        c, k = a["lick"].split("-")
        if a["pick"] in ("good", "bad"):
            sets["licks"].append((a["pick"] == "good", [[*n[:4], 1] for n in read(f"{box}ref_clip_licks_run1/clip{c}_lick{k}.mid")]))
    for m in re.finditer(r"^\| (\d\d) \|[^|]*\|[^|]*\| (좋음|아님) \|", open(f"{docs}/REFERENCE_CLIPS_DECISION.md").read(), re.M):
        sets["clips"].append((m[2] == "좋음", read(f"{box}listening/reference_candidates/{m[1]}.mid")))
    for x, a in json.load(open(f"{docs}/lick_prompt/listening.json"))["answers"].items():
        if a != "-":
            sets["aria"].append((a != "아님", read(f"{box}lick_prompt_run1/listen/{x}.mid")))
    rep = {}
    for name, items in sets.items():
        got = [(good, measure(*hands(ns), model)) for good, ns in items]
        f = [k for k in got[0][1] if any(m[k] is not None for _, m in got)]
        rep[name] = {"good": sum(g for g, _ in got), "bad": sum(not g for g, _ in got),
                     "auc_good_over_bad": {k: round(a, 2) if (a := auc([m[k] for g, m in got if g], [m[k] for g, m in got if not g])) is not None else None for k in f},
                     "good_median": {k: round(float(np.median([m[k] for g, m in got if g and m[k] is not None] or [np.nan])), 2) for k in f},
                     "bad_median": {k: round(float(np.median([m[k] for g, m in got if not g and m[k] is not None] or [np.nan])), 2) for k in f}}
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    {"labels": labels, "mix": mix, "plain": plain, "blocks": blocks, "taste": taste, "score": score, "split": split, "fit": fit, "check": check, "freeze": freeze, "frozen": frozen}[sys.argv[1]](*sys.argv[2:])
