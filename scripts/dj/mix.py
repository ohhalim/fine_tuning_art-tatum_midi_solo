"""Puts a solo into a track: notes through an instrument into sound, and that sound into the track so that it is heard and nothing else
changes. numpy, ffmpeg, and the sound program of the studio (scripts/studio/host.swift). No speaker is used.

While the solo sounds the track makes room for it: a little less between 1 and 4 kHz, and a little less of everything, so that the sum is
as loud as the track was. Outside the solo every sample is the track's own. Why these numbers: docs/DJ_SOLO.md
"""
import contextlib
import json
import os
import subprocess
import tempfile
import wave

import numpy as np

RATE = 44100
HOST = os.environ.get("STUDIO_HOST", "/Users/ohhalim/git_box/two_hand/studio/bin/host")
SERUM = "/Library/Audio/Plug-Ins/Components/Serum.component"
UNDER = 2.0                                        # LU by which the solo is quieter than the track around it
DIP = 3.0                                          # dB less of the track between 1 and 4 kHz under the solo
TOP = 0.89                                         # -1 dBFS


class Failed(Exception):
    pass


def decode(path, rate=RATE):
    one = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip(" ,\n") == "1"
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-ac", "1" if one else "2", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True)
    if p.returncode or not p.stdout:
        raise Failed(f"소리를 읽지 못함: {os.path.basename(path)}: {p.stderr.decode()[-200:]}")
    x = np.frombuffer(p.stdout, np.float32)
    return np.repeat(x[:, None], 2, 1) if one else x.reshape(-1, 2).copy()           # ffmpeg itself makes two channels of one 3 dB quieter


def fits(x, lost=-40.0):
    """A track that goes far above full scale (an export that was too loud) would be cut off in a 16-bit file: turned down as a whole when
    what is cut off is louder than `lost` dB beside the track. A few peaks above it are left: every record has them. -> (track, dB)"""
    over = np.maximum(np.abs(x) - 1, 0)
    if (over ** 2).sum() <= 10 ** (lost / 10) * (x ** 2).sum():
        return x, 0.0
    g = .999 / float(np.abs(x).max())
    return x * g, round(20 * float(np.log10(g)), 1)


def write(path, x, rate=RATE, seed=0):
    """16-bit WAV: every player takes it. The noise of two dice hides the steps."""
    g = np.random.default_rng(seed)
    y = np.clip(np.round(x * 32767 + g.random(x.shape) - g.random(x.shape)), -32768, 32767).astype("<i2")
    new = path + ".new"
    with wave.open(new, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate); w.writeframes(y.tobytes())
    os.replace(new, path)


# ---------- instruments

def ask(**x):
    """One question to the sound program. Its input stays open until it has answered: it ends when that closes."""
    p = subprocess.Popen([os.environ.get("STUDIO_HOST", HOST), "--files"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        p.stdin.write(json.dumps({"id": 1, "cmd": "render", **x}) + "\n"); p.stdin.flush()
        answer = next((a for a in map(json.loads, p.stdout) if a.get("id") == 1), {"ok": False, "error": "소리 프로그램이 멈춤"})
    finally:
        with contextlib.suppress(OSError):
            p.stdin.close()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
        p.stdout.close()
    if not answer["ok"]:
        raise Failed(answer["error"])
    return answer


def render(jobs, unit=SERUM, sound=None, program=0, rate=RATE):
    """[(notes, seconds, sets)] -> one stereo array each. notes: (start ms, end ms, pitch, velocity); sets: (ms, knob, 0..1).
    sound: a file of Serum, or one for each job."""
    with tempfile.TemporaryDirectory() as d:
        todo = [{"out": f"{d}/{k}.wav", "seconds": float(sec), "notes": [[a / 1000, max(0.005, (z - a) / 1000), int(p), float(v)] for a, z, p, v in notes],
                 "sets": [[t / 1000, name, float(v)] for t, name, v in sets]} for k, (notes, sec, sets) in enumerate(jobs)]
        for k, j in enumerate(todo):
            if sound and (isinstance(sound, list) or k == 0):
                j["sound"] = sound[k] if isinstance(sound, list) else sound
        ask(path=unit, program=program, rate=rate, jobs=todo)
        return [decode(j["out"], rate) for j in todo]


def volume_of(sound):
    """How far the master volume of a sound of Serum is turned up, 0..1."""
    with tempfile.TemporaryDirectory() as d:
        k = {x["name"]: x["value"] for x in ask(path=SERUM, knobs=True, jobs=[{"out": f"{d}/x.wav", "seconds": 0, "sound": sound}])["knobs"]}
    if "MasterVol" not in k:
        raise Failed("세럼의 음량을 읽지 못함")
    return k["MasterVol"]


def dynamics(notes, volume, per=0.14):
    """Most sounds of Serum are as loud however hard a key is struck. So the master volume follows the velocity: `per` dB for one step
    of it, moved at each onset. `volume`: the knob as the sound has it. The knob's gain is its third power (42 % reads -22.4 dB)."""
    if not notes or not per:
        return []
    mean, at = sum(n[3] for n in notes) / len(notes), {}
    for a, _, _, v in notes:
        at[a] = max(at.get(a, 0), v)
    out = [(max(0.0, t - 1), "MasterVol", min(1.0, volume * 10 ** ((v - mean) * per / 60))) for t, v in sorted(at.items())]
    return [(0.0, *out[0][1:])] + out


# ---------- measuring

def weigh(x, rate=RATE):
    """The filter of ITU-R BS.1770: how loud each frequency seems. Done in one piece, on the spectrum."""
    n = int(2 ** np.ceil(np.log2(len(x) + rate // 10)))
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(n))
    def biquad(f, q, gain, high):
        k = np.tan(np.pi * f / rate)
        if high:
            a0 = 1 + k / q + k * k
            return (1 - 2 * z + z * z) / (1 + 2 * (k * k - 1) / a0 * z + (1 - k / q + k * k) / a0 * z * z)
        v = 10 ** (gain / 20); b = v ** 0.4996667741545416; a0 = 1 + k / q + k * k
        return ((v + b * k / q + k * k) + 2 * (k * k - v) * z + (v - b * k / q + k * k) * z * z) / a0 / (1 + 2 * (k * k - 1) / a0 * z + (1 - k / q + k * k) / a0 * z * z)
    h = biquad(1681.974450955533, 0.7071752369554196, 3.999843853973347, False) * biquad(38.13547087602444, 0.5003270373238773, 0, True)
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * h[:, None], n, axis=0)[:len(x)]


def loudness(x, rate=RATE):
    """LUFS with both gates. -inf for silence."""
    size, hop = int(.4 * rate), int(.1 * rate)
    p = (weigh(x, rate) ** 2).sum(1)
    if len(p) < size:
        p = np.pad(p, (0, size - len(p)))
    c = np.concatenate([[0], np.cumsum(p)]); at = np.arange(0, len(p) - size + 1, hop)
    e = (c[at + size] - c[at]) / size
    lu = lambda v: -0.691 + 10 * np.log10(v) if v > 0 else -np.inf
    e = e[e > 10 ** ((-70 + .691) / 10)]
    if not len(e):
        return -np.inf
    e = e[e > e.mean() / 10]
    return float(lu(e.mean()))


# ---------- making room

def band(x, low, high, rate=RATE, size=2047):
    """The part of x between two frequencies, in step with x."""
    t = np.arange(size) - size // 2
    sinc = lambda f: 2 * f / rate * np.sinc(2 * f / rate * t)
    h = (sinc(high) - sinc(low)) * np.hanning(size)
    n = int(2 ** np.ceil(np.log2(len(x) + size)))
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * np.fft.rfft(h, n)[:, None], n, axis=0)[size // 2:size // 2 + len(x)]


def slope(n, spans, rate=RATE, rise=.02, fall=.25):
    """0..1 over n samples: 1 inside the spans (seconds), with soft edges outside them."""
    k = [(0.0, 0.0)]
    for a, z in spans:
        if a - rise <= k[-1][0]:                   # the next span begins before this one has faded: stay up
            k = k[:-1] if len(k) > 1 else [(0.0, 1.0)]
        else:
            k += [(a - rise, 0.0), (a, 1.0)]
        k += [(z, 1.0), (z + fall, 0.0)]
    t, v = zip(*k)
    return np.interp(np.arange(n) / rate, t, v)


def phrases(notes, gap=600):
    """Spans in ms in which something sounds; a rest shorter than `gap` belongs to them."""
    out = []
    for a, z, *_ in sorted(notes):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], z)
        else:
            out.append([a, z])
    return out


def echo(x, beat, amount=.22, again=.3, low=400, high=4000, rate=RATE):
    """Repeats three sixteenths later, softer and darker each time, from side to side."""
    step, y, out = int(round(beat * .75 / 1000 * rate)), band(x, low, high, rate) * amount, np.zeros_like(x)
    for k in range(1, 6):
        if k * step >= len(x):
            break
        y2 = y[:, ::-1] if k % 2 else y
        out[k * step:] += y2[:-k * step] * again ** (k - 1)
    return out


def limit(x, top=TOP, rate=RATE, ahead=.004, back=.08, where=1.0):
    """Turns down just before a peak and comes back slowly. `where`: 0..1 for every sample, how much of that is done."""
    peak = np.abs(x).max(1)
    if peak.max() <= top:
        return x
    n, need = int(ahead * rate), np.minimum(1, top / np.maximum(peak, 1e-9))
    size = 64                                      # in small blocks: the lowest of what is needed now and in the next few ms
    m = -(-len(x) // size); b = np.pad(need, (0, m * size - len(x)), constant_values=1).reshape(m, size).min(1)
    w = -(-n // size) + 1
    b = np.minimum.reduce([np.concatenate([b[k:], np.ones(k)]) for k in range(w + 1)])
    r, g, c = np.exp(-size / (back * rate)), np.empty(m), 1.0
    for k in range(m):
        c = min(b[k], 1 - (1 - c) * r); g[k] = c
    g = np.minimum(np.interp(np.arange(len(x)), np.arange(m) * size + size / 2, np.minimum(g, np.concatenate([g[1:], [1]]))), need)
    return x * (1 + where * (g - 1))[:, None]


def into(track, dry, start, notes, beat, under=UNDER, dip=DIP, floor=9.0, drop=None, whole=None, rate=RATE):
    """The track with the solo in it. dry: the solo's sound, whose first sample belongs at `start` (s); notes in ms of the track.
    drop: the time (s) at which the echoes stop; whole: how loud all of the track is, when `track` is a piece of it. -> (new track, numbers)"""
    if start < 0:                                                             # the silence before the solo reaches back over the track's beginning
        dry, start = dry[int(-start * rate):], 0.0
    a, z = int(start * rate), min(len(track), int(start * rate) + len(dry))
    dry = dry[:z - a]
    solo = dry - band(dry, 0, 180, rate)                                      # the lowest octaves are the bass's and the kick's
    old, spans = track[a:z], [[max(0, x / 1000 - start), y / 1000 - start] for x, y in phrases(notes)]
    inside = drop is not None and a / rate < drop < z / rate
    cut = int((drop - a / rate) * rate) if inside else len(old)               # what is as loud as the drop says nothing about the break before it
    here, whole = loudness(old[:cut], rate), loudness(track, rate) if whole is None else whole
    aim = max(here, whole - floor)                                            # a break can be nearly silent: do not follow it all the way down
    want, mine = aim - under, loudness(solo[:cut], rate)
    if not np.isfinite(mine):
        raise Failed("솔로에서 소리가 나지 않음")
    solo = solo * 10 ** ((want - mine) / 20)
    wet = echo(solo, beat, rate=rate)
    on = slope(len(old), spans, rate)[:, None]
    if inside:                                                                # the drop comes in alone, and as loud as it was
        before = np.interp(np.arange(len(old)), [cut - .01 * rate, cut], [1, 0])[:, None]
        wet, on = wet * before, on * before
    solo = solo + wet
    heard_to = np.flatnonzero(np.abs(solo).max(1) > 1e-4)[-1] / rate
    room = old + band(old, 1000, 4000, rate) * on * (10 ** (-dip / 20) - 1)
    both = room + solo
    down = min(0.0, aim - loudness(both[:cut], rate)) if np.isfinite(aim) else 0.0
    new = both * (1 + on * (10 ** (down / 20) - 1))
    out = track.copy()
    out[a:z] = new
    top = max(TOP, float(np.abs(track).max()))
    # a loud record is above full scale already: no lower than it was. The drop is not touched: its first kick would come in up to 1 dB lower
    where = slope(len(new), [[0, cut / rate - .01]], rate, fall=.01) if inside else slope(len(new), [[0, heard_to]], rate)
    out[a:z] = limit(new, min(top, .999), rate, where=where)
    g = np.abs(out[a:z]).max(1) / np.maximum(np.abs(new).max(1), 1e-9)
    return out, {"heard": round(heard(room, solo, notes, a / rate, rate), 2), "track": round(here, 1), "whole": round(whole, 1), "solo": round(want, 1), "both": round(loudness(out[a:z], rate), 1), "down": round(down, 1),
                 "limited": round(float(-20 * np.log10(max(1e-3, g[np.abs(new).max(1) > .05].min(initial=1)))), 1)}


def heard(old, dry_in, notes, start, rate=RATE, need=3.0):
    """Share of the notes that stand out: at least one third of an octave between 200 Hz and 8 kHz in which the solo alone is `need` dB
    above the track in the note's first 150 ms. `old`: the track there, `dry_in`: the solo as loud as it is in the mix, both from `start` (s)."""
    edge = 200 * 2 ** (np.arange(17) / 3)
    size = int(.15 * rate); w = np.hanning(size)[:, None]; f = np.fft.rfftfreq(size, 1 / rate)
    k = [np.flatnonzero((f >= a) & (f < b)) for a, b in zip(edge, edge[1:])]
    good = total = 0
    for n in notes:
        i = int((n[0] / 1000 - start) * rate)
        if i < 0 or i + size > min(len(old), len(dry_in)):
            continue
        p, q = ((np.abs(np.fft.rfft(x[i:i + size] * w, axis=0)) ** 2).sum(1) for x in (dry_in, old))
        total += 1
        good += any(len(j) and p[j].sum() > 10 ** (need / 10) * q[j].sum() and p[j].sum() > 1e-3 * p.sum() for j in k)
    return good / total if total else 0.0
