"""Where in which track is the music that is heard now? docs/DJ_SOLO.md

The DJ plays from rekordbox, which tells other programs nothing about its position. But the files are on this machine: the sound that
comes out is compared with them. What is compared is where in time something begins, in six bands, 100 times a second: key lock,
equaliser and a second track on top change the sound a great deal, and this little.
"""
from __future__ import annotations

import math

import numpy as np

RATE, HOP, SIZE = 22050, 220, 1024
FPS = RATE / HOP
EDGES = (20, 130, 300, 800, 2000, 5000, 11000)


def spectrum(x):
    n = (len(x) - SIZE) // HOP + 1
    if n < 1:
        return np.zeros((0, len(EDGES) - 1), np.float32)
    w = np.hanning(SIZE).astype(np.float32)
    f = np.fft.rfftfreq(SIZE, 1 / RATE)
    use = [np.flatnonzero((f >= a) & (f < b)) for a, b in zip(EDGES, EDGES[1:])]
    out = np.empty((n, len(use)), np.float32)
    for a in range(0, n, 1024):
        i = np.arange(a, min(n, a + 1024))[:, None] * HOP + np.arange(SIZE)
        s = np.abs(np.fft.rfft(x[i] * w, axis=1))
        for k, u in enumerate(use):
            out[a:a + 1024, k] = np.log(s[:, u].sum(1) + 1e-3)
    return out


def begins(x):
    """Rise of every band, less its mean over a second around it; frame k is about the samples from k * HOP to k * HOP + SIZE."""
    s = spectrum(x)
    if len(s) < 3:
        return s
    d = np.vstack([np.zeros((1, s.shape[1]), np.float32), np.maximum(0, s[1:] - s[:-1])])
    d = np.minimum(d, 3.0)
    k = np.ones(101, np.float32) / 101
    m = np.stack([np.convolve(np.pad(d[:, j], 50, "edge"), k, "valid") for j in range(d.shape[1])], 1)
    return (d - m).astype(np.float32)


def stretched(q, rate):
    """The query as it would be with the track at its own tempo. `rate`: how much faster it was heard."""
    n = int(len(q) * rate)
    at = np.arange(n) / rate
    i = np.minimum(at.astype(int), len(q) - 2)
    w = (at - i)[:, None]
    return q[i] * (1 - w) + q[i + 1] * w


class Reference:
    """One track, ready to be searched."""

    def __init__(self, name, d):
        self.name, self.n = name, len(d)
        self.size = 1 << math.ceil(math.log2(len(d) + 4096))
        self.f = np.fft.rfft(d, self.size, axis=0)
        self.power = np.vstack([np.zeros((1, d.shape[1])), np.cumsum(d.astype(np.float64) ** 2, 0)])

    def match(self, q):
        """Correlation of the query with every place of the track, mean over the bands, -1 to 1."""
        m = len(q)
        c = np.fft.irfft(self.f * np.conj(np.fft.rfft(q, self.size, axis=0)), self.size, axis=0)[:max(1, self.n - m // 2)]
        end = np.minimum(np.arange(len(c)) + m, self.n)
        e = np.sqrt(np.maximum(self.power[end] - self.power[np.arange(len(c))], 1e-6) * ((q ** 2).sum(0) + 1e-6))
        return (c / e).mean(1)


def locate(refs, q, rates, near=None, reach=2.0, most=3):
    """Best places for the query: [(score, reference, seconds into the track at the first frame of q, rate)], best first.
    `near`: {name: seconds}: only places within `reach` of these."""
    out = []
    for r in refs:
        best = None
        for rate in rates:
            c = r.match(stretched(q, rate))
            if near is not None:
                if r.name not in near:
                    continue
                a = int((near[r.name] - reach) * FPS)
                keep = np.full(len(c), -1.0)
                a, b = max(0, a), min(len(c), max(0, a) + int(2 * reach * FPS))
                keep[a:b] = c[a:b]
                c = keep
            k = int(c.argmax())
            v = float(c[k])
            if best is None or v > best[0]:
                p = 0.0
                if 0 < k < len(c) - 1:                      # a peak between two frames
                    l, m, h = c[k - 1], c[k], c[k + 1]
                    p = float(0.5 * (l - h) / (l - 2 * m + h)) if l - 2 * m + h < 0 else 0.0
                best = (v, r.name, (k + p) / FPS, rate)
        if best:
            out.append(best)
    return sorted(out, reverse=True)[:most]


class Follower:
    """Keeps a line `track seconds = a + rate * clock seconds` for the track that is followed. Estimates that disagree with the line
    are counted, not believed at once: a loop or a jump of the DJ is believed after `doubt` of them in a row."""

    def __init__(self, doubt=3):
        self.doubt, self.name, self.a, self.rate, self.seen, self.odd = doubt, None, 0.0, 1.0, [], []

    def at(self, clock):
        return self.a + self.rate * clock if self.name else None

    def when(self, second):
        """The clock at which the track will be at `second`."""
        return (second - self.a) / self.rate if self.name else None

    def take(self, clock, name, second, rate):
        """One estimate: at `clock` the track was at `second`. True when it fits the line, or begins one."""
        if self.name == name and abs(self.at(clock) - second) < 0.06 + 0.002 * abs(clock - self.seen[-1][0]):
            self.odd = []
            self.seen = [s for s in self.seen if clock - s[0] < 30][-60:] + [(clock, second)]
            self.fit(rate)
            return True
        self.odd = [o for o in self.odd if o[1] == name and abs((second - o[2]) - rate * (clock - o[0])) < 0.06] + [(clock, name, second)]
        if len(self.odd) >= (self.doubt if self.name else 2):
            self.name, self.rate, self.seen = name, rate, [(c, s) for c, _, s in self.odd]
            self.odd = []
            self.fit(rate)
            return True
        return False

    def fit(self, rate):
        t, s = np.array(self.seen).T
        if t[-1] - t[0] > 6:                                # long enough for a slope of its own
            slope = float(np.polyfit(t, s, 1)[0])
            self.rate = slope if abs(slope - rate) < 0.004 else rate
        else:
            self.rate = rate
        self.a = float(np.median(s - self.rate * t))
