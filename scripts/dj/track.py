"""What a solo has to know about a track: beats, first beats of bars, key, chords, and where it drops. docs/DJ_SOLO.md

    python track.py <audio file> [out json]
Decoding is left to ffmpeg, the rest is numpy. The beat grid comes from rekordbox when it has analysed the file, else from here.
Times in ms.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import rekordbox
from solo import NAMES

RATE = 22050
VERSION = 2
EARLY = 14.0                                               # ms by which the rise of a spectrum frame shows a kick before it begins


def decode(path, rate=RATE):
    """Mono samples, -1 to 1."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True)
    if p.returncode or not p.stdout:
        raise ValueError(f"소리를 읽지 못함: {p.stderr.decode(errors='replace').strip()[-200:]}")
    return np.frombuffer(p.stdout, np.float32)


def lead(path):
    """ms at the beginning of a compressed file that `decode` leaves out and rekordbox counts (the encoder's delay, 25 ms for most
    MP3 files). Measured on 85 MP3 files: without it the beats of rekordbox lie that much behind the sound."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=start_time", "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return max(0.0, float(p.stdout.strip().split(",")[0]) * 1000)
    except ValueError:
        return 0.0


def frames(x, size, hop):
    """Magnitudes of a windowed spectrum, frame k centred on sample k * hop."""
    x = np.pad(x, (size // 2, size))
    n = (len(x) - size) // hop + 1
    w = np.hanning(size).astype(np.float32)
    out = np.empty((n, size // 2 + 1), np.float32)
    for a in range(0, n, 512):                             # in blocks: a track is some 300 MB of frames otherwise
        i = np.arange(a, min(n, a + 512))[:, None] * hop + np.arange(size)
        out[a:a + 512] = np.abs(np.fft.rfft(x[i] * w, axis=1))
    return out


# ---------- beats

def attacks(x, hop=220):
    """How strongly something begins, 100 frames a second: all, and below 150 Hz only (the kick)."""
    s = frames(x, 1024, hop)
    f = np.fft.rfftfreq(1024, 1 / RATE)
    y = np.log1p(100 * s / (s.max() + 1e-9))
    d = np.maximum(0, y[1:] - y[:-1])
    d = np.vstack([np.zeros((1, d.shape[1]), np.float32), d])
    return d.mean(1), d[:, f < 150].mean(1)


def comb(e, period, rate):
    """Best phase of a pulse of `period` seconds in the envelope e, and the mean of e under it."""
    n = int(len(e) / rate / period) - 1
    ph = np.arange(0, period, 1 / rate)
    k = np.rint((ph[:, None] + np.arange(n) * period) * rate).astype(int)
    v = e[np.minimum(k, len(e) - 1)].mean(1)
    return ph[v.argmax()], v.max()


def tempo(x):
    """(BPM, ms of the first beat) of music made to a clock: one tempo all the way through."""
    every, kick = attacks(x)
    rate = RATE / 220
    e = every / (every.std() + 1e-9) + kick / (kick.std() + 1e-9)
    e = e - np.convolve(e, np.ones(40) / 40, "same")
    n = 1 << math.ceil(math.log2(2 * len(e)))
    a = np.fft.irfft(np.abs(np.fft.rfft(e, n)) ** 2)[:int(8 * rate)]
    best, guess = -1e9, 120.0
    for bpm in np.arange(70, 180, 0.25):                    # beat, bar and half a bar must all repeat
        lag = 60 / bpm * rate
        v = sum(np.interp(lag * k, np.arange(len(a)), a) for k in (1, 2, 4, 8)) / 4
        v *= math.exp(-0.5 * (math.log2(bpm / 124) / 0.45) ** 2)
        if v > best:
            best, guess = v, bpm
    step, wide = 0.05, 0.6
    for _ in range(3):
        c = [(comb(e, 60 / b, rate)[1], b) for b in np.arange(guess - wide, guess + wide + 1e-9, step)]
        guess = max(c)[1]
        step, wide = step / 5, step
    if abs(guess - round(guess)) < 0.03:                   # producers type whole numbers
        guess = float(round(guess))
    return float(guess), float(comb(e, 60 / guess, rate)[0] * 1000) + EARLY


def first_beats(novel):
    """Which of four beats begins the bar: the one on which most changes. `novel`: change at every beat."""
    return int(np.argmax([np.mean(novel[k::4]) for k in range(4)]))


# ---------- by beat

def by_beat(s, beats, hop):
    """Mean of frames within each beat."""
    k = np.clip(np.rint(np.asarray(beats) / 1000 * RATE / hop).astype(int), 0, len(s))
    return np.array([s[a:max(b, a + 1)].mean(0) if a < len(s) else np.zeros(s.shape[1]) for a, b in zip(k, k[1:])])


def pitches(x, hop=2048, size=8192):
    """Energy of the pitches 28 to 95, a row a frame; peaks only, so that drums, which fill the spectrum evenly, count little."""
    s = frames(x, size, hop)
    f = np.fft.rfftfreq(size, 1 / RATE)
    peak = np.zeros_like(s)
    mid = s[:, 1:-1]
    peak[:, 1:-1] = np.where((mid > s[:, :-2]) & (mid >= s[:, 2:]), mid, 0)
    floor = np.array([np.median(s[:, max(0, k - 40):k + 41:8], 1) for k in range(0, s.shape[1], 40)]).T
    peak = np.maximum(0, peak - 2 * np.repeat(floor, 40, 1)[:, :s.shape[1]])
    p = 69 + 12 * np.log2(np.maximum(f, 1) / 440)
    return peak, p


def tuning(peak, p):
    """How far the track is from A = 440 Hz, in semitones (-0.5 to 0.5)."""
    use = (p > 50) & (p < 90)
    w = peak[:, use].sum(0)
    return float(np.angle((w * np.exp(2j * np.pi * p[use])).sum()) / 2 / np.pi)


def chroma(peak, p, lo, hi, shift=0.0):
    q = p - shift
    out = np.zeros((len(peak), 12), np.float32)
    near = np.abs(q - np.rint(q))
    for pc in range(12):
        use = (q >= lo - 0.5) & (q < hi + 0.5) & (np.rint(q) % 12 == pc)
        out[:, pc] = (np.sqrt(peak[:, use]) * np.exp(-(near[use] / 0.25) ** 2)).sum(1)
    return out


MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_of(c, b):
    """(tonic, "maj" or "min", margin) from the mean chroma and bass."""
    v = c / (c.sum() + 1e-9) + 0.5 * b / (b.sum() + 1e-9)
    s = sorted(((np.corrcoef(np.roll(t, k), v)[0, 1], k, n) for k in range(12) for t, n in ((MAJOR, "maj"), (MINOR, "min"))), reverse=True)
    return s[0][1], s[0][2], float(s[0][0] - s[1][0])


SHAPES = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "sus4": (0, 5, 7), "m7b5": (0, 3, 6, 10)}
LESS = {"7": 0.02, "maj7": 0.02, "m7": 0.02, "sus4": 0.05, "m7b5": 0.06}


def chords(c, b, tonic, mode, stay=0.25):
    """Chord name for every row of the chroma c and bass b (one row a bar, or half a bar)."""
    names, fit = ["N"], [np.full(len(c), 0.35)]
    v = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    w = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    scale = {(tonic + i) % 12 for i in ((0, 2, 4, 5, 7, 9, 11) if mode == "maj" else (0, 2, 3, 5, 7, 8, 10))}
    for root in range(12):
        for kind, tones in SHAPES.items():
            t = np.zeros(12)
            for i, a in zip(tones, (1.0, 0.8, 0.8, 0.6)):
                t[(root + i) % 12] = a
            out = sum((root + i) % 12 not in scale for i in tones)
            names.append(NAMES[root] + kind)
            fit.append(v @ (t / np.linalg.norm(t)) + 0.35 * w[:, root] - LESS.get(kind, 0) - 0.06 * out)
    e = np.array(fit).T                                    # rows, names
    best, back = e[0].copy(), []
    for row in e[1:]:
        j = int(best.argmax())
        move = best[j] - stay
        back.append(np.where(best >= move, np.arange(len(best)), j))
        best = np.maximum(best, move) + row
    path = [int(best.argmax())]
    for q in reversed(back):
        path.append(int(q[path[-1]]))
    return [names[k] for k in reversed(path)]


# ---------- drops

def drops(low, full, bars, most=4):
    """Bars at which the bass comes back after a part without it. `low`, `full`: energy of every beat in dB, below 120 Hz and in
    all; `bars`: index of the first beat of every bar. [{"bar", "score"}], best first."""
    n = len(bars) - 1
    if n < 12:
        return []
    L = np.array([np.median(low[bars[k]:bars[k + 1]]) for k in range(n)])
    F = np.array([np.mean(full[bars[k]:bars[k + 1]]) for k in range(n)])
    loud = np.percentile(L, 75)
    out = []
    for k in range(4, n - 3):
        after, before = L[k:k + 8], L[max(0, k - 8):k]
        gone = np.minimum(1, np.maximum(0, (loud - before[::-1]) / 12))              # 1: the bass is 12 dB down
        miss = float(np.mean(gone[:4]))                     # the last four bars before
        here = float(np.mean(np.clip(1 - (loud - after) / 12, 0, 1)))
        jump = float(np.clip((L[k:k + 2].mean() - L[max(0, k - 2):k].mean()) / 12, 0, 1))
        rise = float(np.clip((F[k:k + 4].mean() - F[max(0, k - 4):k].mean()) / 6, 0, 1))
        far = min(1.0, k / 16)                              # the first bass of an introduction is no drop
        out.append((here * (0.45 * jump + 0.35 * miss + 0.2 * rise) * (0.6 + 0.4 * far), k))
    pick = []
    for s, k in sorted(out, reverse=True):
        if s < 0.35 or len(pick) >= most:
            break
        if all(abs(k - q["bar"]) >= 8 for q in pick):
            pick.append({"bar": k, "score": round(s, 3)})
    return pick


# ---------- all of it

def analyse(path, grid=None):
    """`grid`: beats as rekordbox gives them, [[ms, beat of the bar, BPM], ...]."""
    x = decode(path)
    length = len(x) / RATE * 1000
    if grid:
        skip = lead(path)
        beats, count = [b[0] - skip for b in grid], [b[1] for b in grid]
        gap = 60000 / grid[-1][2]
        while beats[-1] + gap < length:
            beats.append(beats[-1] + gap)
            count.append(count[-1] % 4 + 1)
        bpm, source = grid[0][2], "rekordbox"
    else:
        bpm, start = tempo(x)
        beats = list(np.arange(start, length, 60000 / bpm))
        count, source = None, "own"
    hop = 512
    s = frames(x, 2048, hop) ** 2
    f = np.fft.rfftfreq(2048, 1 / RATE)
    edges = beats + [beats[-1] + 60000 / bpm]
    db = lambda v: 10 * np.log10(v + 1e-3)
    low, full = db(by_beat(s[:, f < 120], edges, hop).sum(1)), db(by_beat(s, edges, hop).sum(1))
    bands = db(np.array([by_beat(s[:, (f >= a) & (f < b)], edges, hop).sum(1) for a, b in ((20, 120), (120, 400), (400, 2000), (2000, 6000), (6000, 11000))]).T)
    peak, p = pitches(x)
    off = tuning(peak, p)
    c, b = by_beat(chroma(peak, p, 48, 84, off), edges, 2048), by_beat(chroma(peak, p, 28, 50, off), edges, 2048)
    if count is None:
        z = np.hstack([bands / 10, 2 * c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9), 2 * b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)])
        change = np.zeros(len(z))
        for k in range(4, len(z) - 4):
            change[k] = np.linalg.norm(z[k:k + 4].mean(0) - z[k - 4:k].mean(0))
        first = first_beats(change)
        count = [(k - first) % 4 + 1 for k in range(len(beats))]
    one = [k for k, n in enumerate(count) if n == 1]
    bars = one + [len(beats)] if one else [0, len(beats)]
    tonic, mode, margin = key_of(c.mean(0), b.mean(0))
    row = lambda q: np.array([q[a:e].mean(0) for a, e in zip(bars, bars[1:])])
    names = chords(row(c), row(b), tonic, mode)
    return {"version": VERSION, "file": path, "length": round(length), "bpm": round(float(bpm), 3), "grid": source,
            "beats": [round(t, 1) for t in beats], "bars": bars[:-1], "key": NAMES[tonic] + ("m" if mode == "min" else ""), "key_margin": round(margin, 3),
            "tuning": round(off, 3), "chords": names, "low": [round(float(v), 1) for v in low], "full": [round(float(v), 1) for v in full],
            "drops": drops(low, full, bars)}


def cached(path, folder, use=True):
    """`analyse` with the grid of rekordbox when there is one; the result is kept in `folder`."""
    st = os.stat(path)
    name = os.path.join(folder, hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}|{VERSION}".encode()).hexdigest()[:16] + ".json")
    try:
        with open(name, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        pass
    r = rekordbox.find(path) if use else None
    x = analyse(path, r["beats"] if r else None)
    os.makedirs(folder, exist_ok=True)
    with open(name + ".part", "w", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False)
    os.replace(name + ".part", name)
    return x


if __name__ == "__main__":
    a = analyse(sys.argv[1], (rekordbox.find(sys.argv[1]) or {}).get("beats"))
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as o:
            json.dump(a, o, ensure_ascii=False)
    print({k: a[k] for k in ("bpm", "grid", "key", "key_margin", "tuning", "drops")}, a["chords"][:32])
