"""What a solo has to know about a track: beats, first beats of bars, key, chords, and where it drops. docs/DJ_SOLO.md

    python track.py <audio file>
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
from solo import NAMES, chord

RATE = 22050
VERSION = 3
EARLY = 14.0                                               # ms by which the rise of a spectrum frame shows a kick before it begins


class Failed(Exception):
    """Said for the user."""


def decode(path, rate=RATE):
    """Mono samples, -1 to 1."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True)
    if p.returncode or not p.stdout:
        raise Failed(f"소리를 읽지 못함: {os.path.basename(path)}")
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


AXIS = np.arange(24 * 5, 104 * 5) / 5                      # pitches, five places a semitone
SPLIT = 48                                                 # below it a semitone is narrower than the bins of `held`


def read(s, step):
    """Rows of a spectrum whose bins are `step` Hz apart, at the places of AXIS."""
    f = 440 * 2 ** ((AXIS - 69) / 12) / step
    k = np.minimum(f.astype(int), s.shape[1] - 2)
    w = np.minimum(1, f - k).astype(np.float32)            # past the last bin: that bin
    return s[:, k] * (1 - w) + s[:, k + 1] * w


def held(x, beats, size=8192, hop=1024):
    """The upper pitches of every beat: the median of its frames, in which what is struck disappears and what is held stays."""
    edge = np.asarray(beats) / 1000 * RATE / hop
    edge = np.append(edge, 2 * edge[-1] - edge[-2])
    x, w = np.pad(x, (size // 2, size)), np.hanning(size).astype(np.float32)
    out = np.zeros((len(beats), len(AXIS)), np.float32)
    for q in range(len(beats)):
        k = np.arange(max(0, math.ceil(edge[q])), math.ceil(edge[q + 1]))
        k = k[k * hop + size <= len(x)]
        if len(k):
            out[q] = np.median(read(np.abs(np.fft.rfft(x[k[:, None] * hop + np.arange(size)] * w, axis=1)), RATE / size), 0) * 2 / w.sum()
    return out


def deep(x, beats, slow=8, size=8192):
    """The lower pitches of every beat, one long window each on the slowed track. The geometric mean of the whole beat and of its
    second part: the kick has gone by then, and is no bass note."""
    n = 1 << math.ceil(math.log2(len(x) + 1))              # one long transform without its upper part is the track at an eighth of the rate
    y = np.fft.irfft(np.fft.rfft(x, n)[:n // 2 // slow + 1], n // slow)[:len(x) // slow] / slow
    rate = RATE / slow
    beats = np.asarray(beats) / 1000 * rate
    gap = np.median(np.diff(beats))
    out = np.ones((len(beats), len(AXIS)), np.float32)
    for a in (0.0, 0.4):
        k = np.rint(beats + a * gap).astype(int)[:, None] + np.arange(int((1 - a) * gap))
        w = np.hanning(k.shape[1] + 2)[1:-1]
        z = np.where((k >= 0) & (k < len(y)), y[np.clip(k, 0, len(y) - 1)], 0) * w
        out *= read(np.abs(np.fft.rfft(z, size, axis=1)).astype(np.float32), rate / size) * 2 / w.sum()
    return np.sqrt(out)


def near(wide=42):
    """Weights with which every place of AXIS sees the places around it."""
    d = np.abs(np.arange(len(AXIS))[:, None] - np.arange(len(AXIS)))
    m = np.where(d <= wide // 2, 0.54 + 0.46 * np.cos(2 * np.pi * d / wide), 0).astype(np.float32)
    return m / m.sum(0)


NEAR = near()


def white(s):
    """Spectra measured against their surroundings: a tone stands out as much in a quiet place as in a loud one, noise nowhere."""
    y = s ** 0.4
    m = y @ NEAR
    sd = np.sqrt(np.maximum(0, (y * y) @ NEAR - m * m))
    return np.maximum(0, y - m) / (sd + 0.02 * y.max(1, keepdims=True) + 1e-9)


def tuning(s):
    """How far the track is from A = 440 Hz, in semitones (-0.5 to 0.5), and how well its tones agree on it (0 to 1)."""
    use = (AXIS >= 55) & (AXIS < 88)
    w = (white(s)[:, use] ** 2).sum(0)
    z = (w * np.exp(2j * np.pi * AXIS[use])).sum() / (w.sum() + 1e-9)
    return float(np.angle(z) / 2 / np.pi), float(abs(z))


def moved(s, off):
    """Spectra of a track that is `off` semitones from A = 440 Hz as if it were not."""
    f = np.clip(np.arange(len(AXIS)) + 5 * off, 0, len(AXIS) - 1.001)
    k = f.astype(int)
    w = (f - k).astype(np.float32)
    return s[:, k] * (1 - w) + s[:, k + 1] * w


def tones(decay, most=8):
    """What the notes 24 to 95 look like on AXIS, overtones included, each `decay` times the one before."""
    e = np.zeros((len(AXIS), 72), np.float32)
    for h in range(1, most + 1):
        e += decay ** (h - 1) * np.exp(-0.5 * ((AXIS[:, None] - 24 - np.arange(72) - 12 * math.log2(h)) / 0.3) ** 2)
    return e / np.linalg.norm(e, axis=0)


def pitches(y, decay=0.7, steps=60):
    """The notes 24 to 95 that together make the spectra y, none less than zero, a row a beat. Without this the fifth overtone of a
    bass note is taken for a major third."""
    e = tones(decay)
    a, g = y @ e, e.T @ e
    out = np.full_like(a, a.mean() + 1e-6)
    for _ in range(steps):
        out *= a / (out @ g + 1e-6)
    return out


def chroma(n, lo, hi):
    """The notes lo to hi - 1 of `pitches`, octaves together."""
    out = np.zeros((len(n), 12), np.float32)
    for p in range(lo, hi):
        out[:, p % 12] += n[:, p - 24]
    return out


def heard(up, low):
    """From the spectra of `held` and `deep`: chroma and bass of every beat (each row sums to 1), how much a beat counts (little where
    nothing is held), the tuning, and how well the tones agree on it."""
    off, agree = tuning(up)
    if agree < TONES:                                      # drums agree on nothing: a tuning made of them moves notes to their neighbours
        off = 0.0
    y = white(np.where(AXIS < SPLIT, moved(low, off), moved(up, off)))
    n = pitches(y)
    c, b = chroma(n, 48, 84) + 0.7 * chroma(n, 24, 48), chroma(pitches(y, 0.85), 24, 48)      # whole octaves, or C to E win by being counted once more
    loud = up[:, AXIS >= 52].sum(1)
    return c / (c.sum(1, keepdims=True) + 1e-9), b / (b.sum(1, keepdims=True) + 1e-9), loud / (loud + 0.3 * np.percentile(loud, 90) + 1e-9), off, agree


# ---------- key, chords, notes to play

SCALES = np.array([[(i - k) % 12 in (0, 2, 4, 5, 7, 9, 11) for i in range(12)] for k in range(12)], float)
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_of(c, b):
    """(tonic, "maj" or "min", margin) from the mean chroma and bass: the profile that fits, the scale that holds most of the sound,
    the tonic on which the bass rests."""
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    low, inside = b / (b.max() + 1e-9), SCALES @ c / (c.sum() + 1e-9)
    s = sorted(((float(z(np.roll(t, k)) @ z(c)) / 12 + 0.4 * (low[k] + 0.3 * low[(k + 7) % 12]) + 2 * inside[(k + up) % 12], k, n)
                for k in range(12) for t, n, up in ((MAJOR, "maj", 0), (MINOR, "min", 3))), reverse=True)
    return s[0][1], s[0][2], float(s[0][0] - s[1][0])


def odds(v):
    """For every pitch class, how likely it belongs to the scale of a passage with the chroma v. All twelve scales have a say, each by
    the share of the sound that lies in it: a note two likely scales disagree about gets a half."""
    e = SCALES @ v / (v.sum() + 1e-9)
    p = np.exp((e - e.max()) / 0.05)
    return p @ SCALES / p.sum()


TONES = 0.2                                                # tuning agreement below which no tones are heard for certain: 29 of 30 tracks of drums alone
SURE, UNSURE = 0.80, 0.70                                  # trust from which all seven notes, and from which the best five, can be used


def advice(c, song, tonic, most=1.0, wide=8):
    """For every bar (rows of c) the seven notes that fit best, best first; their mean probability, which is the share of them to be
    expected right; and those to be used: all seven, the best five, or, when the scale is unknown, tonic and fifth alone. `most`: no more trust than that."""
    notes, trust, use = [], [], []
    for k in range(len(c)):
        near = c[max(0, k - wide):k + wide + 1].sum(0)
        v = song / (song.sum() + 1e-9) + near / (near.sum() + 1e-9)
        q = odds(v)
        best = [int(i) for i in np.argsort(-(q + 0.3 * v / (v.max() + 1e-9)), kind="stable")[:7]]
        t = round(min(most, float(q[best].mean())), 2)
        notes.append(best)
        trust.append(t)
        use.append(best if t >= SURE else best[:5] if t >= UNSURE else [tonic, (tonic + 7) % 12])
    return notes, trust, use


SHAPES = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "sus4": (0, 5, 7), "m7b5": (0, 3, 6, 10), "5": (0, 7)}
LESS = {"7": 0.02, "maj7": 0.02, "m7": 0.02, "sus4": 0.05, "m7b5": 0.06, "5": 0.05}


def chords(c, b, q, stay=0.15):
    """Chord name for every row of the chroma c and bass b (one row a bar, or half a bar). `q`: `odds` of the song."""
    names, fit = ["N"], [np.full(len(c), 0.35)]
    v = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    w = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    for root in range(12):
        for kind, tones in SHAPES.items():
            t = np.zeros(12)
            for i, a in zip(tones, (1.0, 0.8, 0.8, 0.6)):
                t[(root + i) % 12] = a
            out = sum(1 - q[(root + i) % 12] for i in tones)
            names.append(NAMES[root] + kind)
            fit.append(v @ (t / np.linalg.norm(t)) + 0.7 * w[:, root] - LESS.get(kind, 0) - 0.2 * out)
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
    c, b, much, off, agree = heard(held(x, beats), deep(x, beats))
    if count is None:
        z = np.hstack([bands / 10, 2 * c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9), 2 * b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)])
        change = np.zeros(len(z))
        for k in range(4, len(z) - 4):
            change[k] = np.linalg.norm(z[k:k + 4].mean(0) - z[k - 4:k].mean(0))
        first = first_beats(change)
        count = [(k - first) % 4 + 1 for k in range(len(beats))]
    one = [k for k, n in enumerate(count) if n == 1]
    bars = one + [len(beats)] if one else [0, len(beats)]
    row = lambda q: np.array([q[a:e].mean(0) for a, e in zip(bars, bars[1:])])
    song = (c * much[:, None]).sum(0)
    tonic, mode, margin = key_of(song, (b * much[:, None]).sum(0))
    r, d, level = row(c), row(b), np.array([np.median(low[a:e]) for a, e in zip(bars, bars[1:])])
    names = chords(r, d, odds(song))
    most = 1.0 if agree >= TONES else SURE - 0.01                                                 # drums fill a scale by chance
    notes, trust, use = advice(row(c * much[:, None]), song, tonic, most)
    names = [n if t >= UNSURE or n == "N" else NAMES[chord(n)[0]] + "5" for n, t in zip(names, trust)]           # no third that nobody can vouch for
    there = (d.max(1) >= 0.25) & (level > np.percentile(level, 75) - 12)
    pitch = np.rint(99 * r / np.maximum(r.max(1, keepdims=True), 1e-9)).astype(int)               # silence stays 0
    return {"version": VERSION, "file": path, "length": round(length), "bpm": round(float(bpm), 3), "grid": source,
            "beats": [round(t, 1) for t in beats], "bars": bars[:-1], "key": NAMES[tonic] + ("m" if mode == "min" else ""), "key_margin": round(margin, 3),
            "key_trust": round(min(most, float(np.sort(odds(song))[-7:].mean())), 2), "tuning": round(off, 3), "tuning_trust": round(agree, 2), "chords": names, "pitch": pitch.tolist(),
            "bass": [int(i) if ok else None for i, ok in zip(d.argmax(1), there)], "notes": notes, "trust": trust, "use": use,
            "low": [round(float(v), 1) for v in low], "full": [round(float(v), 1) for v in full], "drops": drops(low, full, bars)}


def cached(path, folder, use=True):
    """`analyse` with the grid of rekordbox when there is one; the result is kept in `folder`."""
    st, r = os.stat(path), rekordbox.find(path) if use else None
    grid = r["beats"] if r else None                       # part of the name: a grid mended in rekordbox is another one
    name = os.path.join(folder, hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}|{VERSION}|{json.dumps(grid)}".encode()).hexdigest()[:16] + ".json")
    try:
        with open(name, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        pass
    long = rekordbox.seconds(path)
    if grid and long and abs(grid[-1][0] / 1000 - long) > 3:             # ffprobe guesses the length of a VBR file without a header: count
        long = len(decode(path)) / RATE
    if grid and long and abs(grid[-1][0] / 1000 - long) > 3:             # 544 tracks: 1.1 at most
        raise Failed("rekordbox의 분석이 이 파일과 맞지 않습니다. rekordbox에서 이 곡을 다시 분석해 주세요.")
    x = analyse(path, grid)
    os.makedirs(folder, exist_ok=True)
    with open(name + ".part", "w", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False)
    os.replace(name + ".part", name)
    return x


if __name__ == "__main__":
    a = analyse(sys.argv[1], (rekordbox.find(sys.argv[1]) or {}).get("beats"))
    print({k: a[k] for k in ("bpm", "grid", "key", "key_margin", "tuning", "drops")}, a["chords"][:32])
