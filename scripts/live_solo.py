"""Live right-hand solo over a played left hand, note by note (docs/experiments/TWO_HAND_OVERFIT.md).

  merge <ckpt> <lora or -> <aria repo> <out safetensors>        adapter and right-hand rows written into plain Aria weights
  gen   <aria repo> <merged> <data json> <out json> [bits] [start] [every] [temp]    offline windows on MLX, same procedure as two_hand.gen
  sim   <aria repo> <merged> <data json> <out json> [bits] [every] [temp]     held-out left hands fed in real time
  play  <aria repo> <merged> <input port> <output port> [bits] [minutes] [temp] [bpm] [pace] [split]   a real keyboard; "auto" picks
                     the keyboard (it asks when there are several) and the IAC bus "버스 2", "virtual" makes a port; with
                     HOLD (see temps) the left hand sounds from the port "live solo left". The output "sound" is this computer
                     itself, see Synth; with it the input "keys" is the computer's own keyboard (typing_keyboard.py --window)

  liked <sessions folder> <out json>                                          marked stretches as training data for two_hand.py train

The plan always runs LOOK ms ahead. When a left-hand note arrives, right-hand notes that start more than KEEP ms later
are thrown away and written again with the new note in the context. Nothing in the plan is sent before its time.
"""
from __future__ import annotations

import _thread
import bisect
import collections
import contextlib
import fcntl
import json
import math
import os
import queue
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import two_hand as h  # noqa: E402

LOOK, KEEP = 500, 80              # ms
CAP, KEEP_MS = 950, 9000          # tokens before the context is rebuilt, and how much music stays
TEMP = "0.9/0.6/0/70"             # TWO_HAND_OVERFIT.md, sections 16 and 30
CHORD_MS = 30                     # left-hand notes this close are one chord and are written at its first onset
HELD_MS = 500                     # assumed length of a left-hand note that is still down
LATE_MS = 50                      # a right-hand note that would sound later than this after its place is not played
ROLL_MS = 40         # but the notes of a chord may follow its first one by this much: in recorded solos the slowest tenth spreads 36 ms or more
SILENT = 8000                     # `play` ends the solo after this long without a left hand. Recorded pianists play on for longer 0.8 times an hour, for 3 s
                                  # 4.8 times; a solo cut short is worse than one that goes on for a few bars, so two slow bars (60 a minute) are let through
AGAIN = 50                        # ms: no hand strikes one key twice so fast (none in 490 recorded windows within 30 ms)
LOUD = 1.15                       # `play`: see Loud
PACE = 1.6                        # with a record: how much slower time passes for the model, whose solos have four or five notes a second
BESIDE = 25                       # ms after a place of the beat within which the left hand is on it: the answer sounds with the hand
CALM = (1, .93)                   # bound to a beat the solo fills every place of it or strikes chord after chord, over held chords above all:
                                  # it rests as often as recorded players (two_hand.rest), and each further note of a chord has this chance
TURN = 500                        # ms: with SPLIT, the player's own solo is over after this long without a key of it
REACH, SPREAD = 7, 90             # with SPLIT: a key up to 7 semitones above one of the left hand, struck within 90 ms of it, belongs to that chord
HELD_OUT = 8000                   # ms: a key of the player's solo that is held so long without another one has lost its release
BREATH, LONGER = 400, 2000        # it ends at the first gap this long, or this much later: at once would be inside a phrase two times in three


# ---------- weights and model

def merge(ckpt, lora, repo, out):
    import torch
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, repo)
    from ariautils.tokenizer import AbsTokenizer
    tok, w = AbsTokenizer(), load_file(ckpt)
    vocab = [tok.decode([i])[0] for i in range(tok.vocab_size)]
    ids = {t: i for i, t in enumerate(vocab)}
    lh = [i for i, t in enumerate(vocab) if isinstance(t, tuple) and t[0] == h.INST[0]]
    rh = [ids[(h.INST[1], *vocab[i][1:])] for i in lh]
    sd = torch.load(lora) if lora != "-" else None
    for name, k in (("model.tok_embeddings.weight", "inp"), ("lm_head.weight", "out")):
        x = w[name].clone()
        x[rh] = x[lh] + (sd["vec"][k] if sd else 0)
        if sd and k == "out" and "pitch" in sd["vec"]:
            x[rh] += sd["vec"]["pitch"][[vocab[i][1] for i in lh]] + sd["vec"]["vel"][[vocab[i][2] // 10 for i in lh]]
        w[name] = x
    if sd:
        for key in {k.rsplit(".", 1)[0] for k in sd["lora"]}:
            i, name = key.split("_", 1)
            t = f"model.encode_layers.{i}.{name}.weight"
            w[t] = w[t] + sd["lora"][key + ".B"] @ sd["lora"][key + ".A"]
    names = {"adapter": os.path.abspath(lora), "base": os.path.abspath(ckpt)} if sd else None     # read by personalize.py
    save_file({k: v.contiguous() for k, v in w.items()}, out, metadata=names)
    print("merged", out)


def moved(vocab, ids, semitones=6):
    """Token id -> id of the same left-hand note in another key; every other token stays itself."""
    out = list(range(len(vocab)))
    for i, t in enumerate(vocab):
        if isinstance(t, tuple) and t[0] == h.INST[0]:
            out[i] = ids.get((t[0], t[1] + semitones, t[2]), ids.get((t[0], t[1] - semitones, t[2]), i))
    return out


def guided(torch, own, other, rh, g):
    """Right-hand notes that the left hand as played makes more likely than the same left hand six semitones away get more
    weight. The weight of the right hand as a whole stays, so when and how much is played is not touched."""
    a = own[rh]
    b = a + g * (a - other[rh]).clamp(-10, 10)
    out = own.clone()
    out[rh] = b - torch.logsumexp(b, 0) + torch.logsumexp(a, 0)        # a column for each place in the music, or only one
    return out


def guide_of(temp):
    """Tenth value of the temperature string: strength of `guided`, 0 when absent."""
    t = str(temp).split("/")
    return float(t[9]) if len(t) > 9 else 0.0


def phrase_of(temp):
    """Eleventh value of the temperature string: attacks after which the right hand breathes (two_hand.breath), 0 = never. A
    pair "0-1" (live only): it rests by chance instead (two_hand.rest), the second number times as often as recorded players."""
    t = str(temp).split("/")
    if len(t) > 10 and "-" in t[10]:
        return tuple(float(v) for v in t[10].split("-"))
    return int(t[10]) if len(t) > 10 else 0


def chords_of(temp):
    """Twelfth value of the temperature string (live only): the chance that a right-hand chord which does not sound with the
    left hand gets each further note the model wants to add, 1 when absent. "0.3-1" follows how often the left hand strikes,
    see two_hand.heat: most recordings the model learned from are slow and full of chords, fast ones have half as many.
    Thirteenth value: the same for chords that sound with a left-hand attack already heard. Returns both."""
    t = str(temp).split("/")
    both = [tuple(float(v) for v in t[k].split("-")) if len(t) > k else (1.0,) for k in (11, 12)]
    return [a if len(a) > 1 else a[0] for a in both]


def silent_of(temp, absent=0):
    """Fourteenth value of the temperature string (live only): ms the left hand is silent before the solo ends, 0 = never. See
    Live.over. When absent, `play` takes SILENT and everything else 0."""
    t = str(temp).split("/")
    return int(t[13]) if len(t) > 13 else absent


def loud_of(temp, absent=0.0):
    """Fifteenth value of the temperature string (live only): see Loud, 0 = notes are sent as loud as the model writes them.
    When absent, `play` takes LOUD and everything else 0."""
    t = str(temp).split("/")
    return float(t[14]) if len(t) > 14 else absent


class Loud:
    """How loud a note is sent. The model knows eight degrees of loudness, ten apart, and two attacks in five are as loud as the
    one before; of recorded ones 3 in 100. Here a note lies anywhere within its degree, and `wide` times as far from what was
    before: from the mean of the last 2 s, and that one from the mean of all. The model keeps its own numbers, so the notes
    are the same (TWO_HAND_OVERFIT.md, 100)."""

    def __init__(self, wide, seed=0):
        self.wide, self.dice = wide, random.Random(seed)
        self.at, self.near, self.far = None, [0.0, 0.0], [0.0, 0]       # sums and weights of the two means

    def __call__(self, t, v):
        if not self.wide:
            return v
        x = v + self.dice.uniform(-5, 5)
        fade = 1.0 if self.at is None else math.exp(-max(0, t - self.at) / 2000)
        self.at = t if self.at is None else max(t, self.at)
        self.near = [self.near[0] * fade + x, self.near[1] * fade + 1]
        self.far = [self.far[0] + x, self.far[1] + 1]
        near, far = self.near[0] / self.near[1], self.far[0] / self.far[1]
        return min(127, max(1, round(far + self.wide * (near - far) + self.wide * (x - near))))


def setting(weights):
    """The temperature string a model is played with: temp.txt in the folder of its weights, else TEMP. It stays with the
    weights, so choosing another model or going back to the last one brings the right string along."""
    try:
        with open(os.path.join(os.path.dirname(weights), "temp.txt")) as f:
            return f.read().strip() or TEMP
    except OSError:
        return TEMP


class MlxModel:
    """Same surface as two_hand.Model for generation: vocab, id, lh, rh, reset, feed, cut. With `guide`, a second row of
    the batch reads the same tokens with the left hand in another key, see `guided`."""

    def __init__(self, repo, weights, bits=8, half=True, guide=0.0):
        sys.path.insert(0, repo)
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        import torch
        from ariautils.tokenizer import AbsTokenizer
        from aria.config import load_model_config
        from aria.inference.model_mlx import TransformerLM
        from aria.model import ModelConfig
        self.mx, self.np, self.torch = mx, np, torch
        mx.set_cache_limit(1 << 30)                        # else MLX keeps what it has used: 3.8 to 14 GB within 21 minutes of playing
        tok = AbsTokenizer()
        self.vocab = [tok.decode([i])[0] for i in range(tok.vocab_size)]
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.lh = [i for i, t in enumerate(self.vocab) if isinstance(t, tuple) and t[0] == h.INST[0]]
        self.rh = [self.id[(h.INST[1], *self.vocab[i][1:])] for i in self.lh]
        w = mx.load(weights)
        layers = 1 + max(int(k.split(".")[2]) for k in w if k.startswith("model.encode_layers."))      # distill.py makes smaller ones
        cfg = ModelConfig(**{**load_model_config(name="medium"), "n_layers": layers})
        cfg.set_vocab_size(tok.vocab_size)
        self.net = TransformerLM(cfg)
        self.net.load_weights(list(w.items()), strict=True)
        if int(bits) == 8:
            nn.quantize(self.net, group_size=64, bits=8, class_predicate=lambda _p, m: isinstance(m, nn.Linear))
        if half:
            self.net.set_dtype(mx.float16)
        mx.eval(self.net.parameters())
        self.net.eval()
        self.guide, self.other = guide, moved(self.vocab, self.id) if guide else None
        self.net.setup_cache(batch_size=2 if guide else 1, max_seq_len=2048, dtype=mx.float16 if half else mx.float32)
        self.n = 0

    def reset(self):
        self.n = 0

    def cut(self, n):
        self.n = n

    def feed(self, tokens):
        mx, a = self.mx, self.n
        ids = [self.id[t] for t in tokens]
        pos = mx.arange(a, a + len(ids), dtype=mx.int32)
        rows = [ids, [self.other[i] for i in ids]] if self.guide else [ids]
        x = self.net.model(idxs=mx.array(rows, dtype=mx.int32), input_pos=pos, offset=pos[0], max_kv_pos=a + len(ids) - 1)
        o = self.net.lm_head(x[:, -1:])[:, 0].astype(mx.float32)
        o = o - mx.logsumexp(o, axis=-1, keepdims=True)
        mx.eval(o)
        self.n = a + len(ids)
        o = self.torch.from_numpy(self.np.array(o))
        return guided(self.torch, o[0], o[1], self.rh, self.guide) if self.guide else o[0]


# ---------- the plan

class Awake:
    """While playing, another process gives the GPU tiny products without a gap. The model works in bursts, and between them the
    GPU slows down: a call for one token took 19 ms, and 7 ms with this, always the same (section 73). A single product at a
    time leaves gaps and does not help, so the next one is always waiting. It ends with this process, however that ends."""
    WORK = """
import os, sys
import mlx.core as mx
a, wait = mx.random.normal((128, 128)).astype(mx.float16), []
while os.getppid() == int(sys.argv[1]):
    for _ in range(200):
        wait.append(a @ a)
        mx.async_eval(wait[-1])
        if len(wait) > 1:
            mx.eval(wait.pop(0))
"""

    def __enter__(self):
        self.p = subprocess.Popen([sys.executable, "-c", self.WORK, str(os.getpid())], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return self

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait()


def temps(x):
    """"0.9", "0.9/0.6" or "0.9/0.6/0/70/20": randomness of the notes, of their onsets, gain of the beat lock (offline
    only), the ms within which a planned right-hand note joins a left-hand attack (two_hand.joins), and (offline only) how
    long after the attack it sounds when its pitch is chosen again; sixth (live only): KEEP;
    seventh (live only): how much later than struck the model was taught to hear the left hand (two_hand.delayed);
    eighth (live only): SNAP, see Live.turn; ninth (live only): HOLD, see Live.due; tenth: see `guide_of`; eleventh: see `phrase_of`; twelfth and thirteenth: see `chords_of`; fourteenth: see `silent_of`; fifteenth: see `loud_of`.
    The first two may be pairs like "0.7-0.9": over a busy left hand and over held chords, see two_hand.heat."""
    t = [tuple(float(v) for v in a.split("-")) if "-" in a else float(a) for a in str(x).split("/")]
    return t[0], t[1] if len(t) > 1 else max(t[0]) if isinstance(t[0], tuple) else t[0], t[2] if len(t) > 2 else 0.0, *(int(t[k]) if len(t) > k else v for k, v in ((3, 0), (4, 0), (5, KEEP), (6, 0), (7, 0), (8, 0)))


class Hurry(Exception):
    """A left-hand key went down while the plan was being extended; what was being computed is of no use any more."""


class Gate:
    """The model as `next_event` uses it, but no call is started once `stop()` is true."""

    def __init__(self, m, stop):
        self.m, self.stop = m, stop

    def __getattr__(self, name):
        return getattr(self.m, name)

    def feed(self, tokens):
        if self.stop():
            raise Hurry
        return self.m.feed(tokens)


class Mine(list):
    """A right-hand note of the player: part of the music, never taken back."""


class Plan:
    """Token sequence of what was played plus the right-hand notes planned ahead. Times in ms on one clock."""

    def __init__(self, model, seed=0, temp="1.0", silent=0, beat=None, pace=1, split=0):
        """`beat`: see beat.py. `pace`: how many ms of the model pass in one; all times here are the model's, so what is meant for
        the player's hands and ears is multiplied by it. `split`: from this pitch on the player's keys are a solo of their own. The
        model hears it as the right hand and is silent meanwhile; when it ends, the model goes on from it."""
        self.m, (self.temp, self.otemp, _, *wait) = model, temps(temp)
        self.join, _, self.keep, self.lag, self.snap, self.hold = (round(x * pace) for x in wait)
        self.phrase, self.chords, self.silent = phrase_of(temp), chords_of(temp), round(silent_of(temp, silent) * pace)
        self.split = split or 128
        self.beat, self.pace, self.near = beat, pace, round(CHORD_MS * pace / 10) * 10         # onsets are tens of ms
        self.gen, self.seed = model.torch.Generator().manual_seed(seed), seed
        self.fresh = h.Fresh(model) if beat else None
        self.calm = CALM if beat else None             # see CALM
        self.start = sorted(model.rh + model.lh + [model.id["<T>"]])
        self.onset = {v: model.id[("onset", v)] for v in range(0, h.SEG, 10)}
        self.durs = [model.id[t] for t in model.vocab if isinstance(t, tuple) and t[0] == "dur" and t[1] > 0]
        self.stop = lambda: False                      # true while a left-hand note waits to be written
        self.chord = None                              # see step
        self.open = None                               # last right-hand note while it is not known whether its chord goes on
        self.ev = []                                   # [note, tokens fed before it, segment before it]
        self.next = None                               # (time, token) already drawn but beyond the horizon; token None: silence until then
        self.rebuild([], 0)

    def rebuild(self, notes, t0):
        self.t0, self.seg, self.low, self.ev, self.next = t0, 0, t0, [], None
        self.m.reset()
        self.logp = self.m.feed([("prefix", "instrument", "piano"), ("prefix", "genre", "jazz"), "<S>"])
        self.put(notes)

    def put(self, notes):
        """Write notes in one call of the model: a chord of four costs little more than two calls of one token."""
        toks, at = [], self.m.n
        for n in h.order(notes):
            s = (n[0] - self.t0) // 10 * 10 // h.SEG
            self.ev.append([n, at + len(toks), self.seg])
            toks += ["<T>"] * max(0, s - self.seg) + h.note_tokens(n, self.t0)
            self.seg, self.low = max(s, self.seg), max(self.low, n[0])
        if toks:
            self.logp = self.m.feed(toks)

    def left(self, notes, sure=0, moved=()):
        """New left-hand notes: cut the plan back to the first of them, write them in, keep what is about to sound
        (within KEEP ms, or before `sure`, the earliest time a replacement could be ready, or already `moved` onto them)."""
        t, self.next = min(n[0] for n in notes), None
        first = next((i for i, e in enumerate(self.ev) if e[0][0] > t or (self.snap and e[0][0] == t and e[0][4])
                      or any(e[0] is n for n in moved)), len(self.ev))
        back, self.ev = self.ev[first:], self.ev[:first]
        n, at, seg = self.ev[-1] if self.ev else ([self.t0], 0, 0)
        self.seg = max(seg, (n[0] - self.t0) // 10 * 10 // h.SEG)      # a <T> written ahead of its time goes too, or the
        self.m.cut(at + 3 + self.seg - seg)                            # model would read these notes 5 s too late
        stay = max(t + self.keep, sure)
        own = any(isinstance(n, Mine) for n in notes)                  # nothing planned sounds any more
        keep = [e[0] for e in back if not e[0][4] or isinstance(e[0], Mine) or (e[0][0] <= stay and not own)]
        if any(e[0] is self.open for e in back) and not any(n is self.open for n in keep):
            self.open = None
        self.low = self.ev[-1][0][0] if self.ev else self.t0
        self.put([n for n in keep + list(notes) if n[0] >= self.t0])
        self.low = max(self.low, t)
        return [e[0] for e in back if e[0][4] and not any(e[0] is k for k in keep)]

    def more(self, s):
        """The chance that a right-hand note at `s` is played: below 1 only where it adds to a chord, see `chords_of`."""
        near = [e[0] for e in self.ev[-12:] if abs(e[0][0] - s) <= 30]
        if not any(n[4] and n[0] == s for n in near):
            return 1.0
        c = self.chords[any(not n[4] for n in near)]
        return min(self.warm(c), self.calm[1]) if self.calm and self.beat.zero is not None else self.warm(c)

    def warm(self, temp):
        return h.heat(temp, (e[0][0] for e in reversed(self.ev) if not e[0][4]), self.low)

    def step(self, until, floor=0, emit=None, chord=None):
        """One more right-hand note, or None once the plan reaches `until`. Nothing is planned before `floor`.
        `emit` gets the note as soon as its time and pitch are known; its end is filled in two calls later. When it answers
        False the note comes too late: it is dropped, and with it the rest of the chord it belongs to.
        `chord`: more notes of the left-hand chord just begun may come until then (two_hand.next_event)."""
        m, S = Gate(self.m, self.stop), h.SEG
        self.low, self.chord = max(self.low, floor), chord
        for _ in range(60):
            here = m.n, self.logp
            try:
                n = self.event(m, S, until, emit)
            except Hurry:
                self.m.cut(here[0])
                self.logp, self.next = here[1], None
                return None
            if n is not True:
                return n
        return None

    def placed(self, s):
        """The place of the beat for a note drawn at s; s itself when the left hand has struck just after one; None when it lies
        in the next segment. A place that has just passed is still taken: the note sounds at once and counts as on it."""
        k, last = self.pace, self.ev[-1][0] if self.ev else None
        on = lambda t: self.t0 + round((t * k - self.t0) / 10) * 10
        g = on(self.beat.near(s / k))
        if last and last[4] and g <= last[0] and s - last[0] > self.near:         # a new note, not one more of the chord before
            g = on(self.beat.after(last[0] / k + 10))
        if g < self.low:
            g = on(self.beat.after(self.low / k)) if s - g > BESIDE * k else g if not last or last[0] <= g else s
        if (g - self.t0) // h.SEG < self.seg:                        # drawn at the start of a segment, and the nearest place lies before it
            g = on(self.beat.after(max(self.low, self.t0 + self.seg * h.SEG) / k))
        return g if (g - self.t0) // h.SEG == self.seg else None

    def event(self, m, S, until, emit):
        """One draw of `step`: a note, None at the horizon, True when another draw is needed."""
        if self.phrase:
            on = [(e[0][0], e[0][4]) for e in self.ev]
            right, left = [t for t, r in on if r], [t for t, r in on if not r]
            self.low = max(self.low, h.rest(right, left, self.phrase[1], self.seed) if isinstance(self.phrase, tuple) else h.breath(right, left, self.phrase))
            if self.calm and self.calm[0] and self.beat.zero is not None:
                self.low = max(self.low, h.rest(right, left, self.calm[0], self.seed, bound=True))
        if self.low >= until or (self.next and self.next[0] > until):
            return None                             # what comes next is known and lies beyond the horizon
        mark, keep, seg0 = m.n, self.logp, self.t0 + self.seg * S
        (s, tok), self.next = self.next or (None, "<T>"), None
        if s is not None and s < self.low:          # drawn for a time that has become too close
            s, tok = None, "<T>"
        if s is not None and tok:
            m.feed([tok])
        elif s is None:
            lo = max(0, -(-(self.low - seg0) // 10) * 10)
            if lo < S:
                prev = self.ev[-1][0][0] if self.ev else seg0
                logp = self.fresh(self.logp, [e[0] for e in self.ev[-40:] if e[0][4]], self.near) if self.fresh and self.beat.zero is not None else self.logp
                tok, s, _ = h.next_event(m.torch, m, logp, self.start, self.onset, min(lo, max(0, (prev - seg0) // 10 * 10)), lo,
                                         self.gen, self.warm(self.temp), 4, self.warm(self.otemp), None if self.chord is None else self.chord - seg0)
                s, self.open = None if s is None else s + seg0, None
                if s is not None and self.beat and self.beat.zero is not None and tok[0] == h.INST[1]:
                    s = self.placed(s)
                    if s is None:
                        m.cut(mark)
                        self.logp = keep
        if s is None or tok is None:                # nothing in the rest of this segment
            if seg0 + S > until:
                self.next = (seg0 + S, None)
                return None
            self.logp = m.feed(["<T>"])
            self.seg += 1
            self.low = max(self.low, seg0 + S)
            return True
        again = any(e[0][4] and e[0][2] == tok[1] and abs(s - e[0][0]) <= AGAIN * self.pace for e in self.ev[-10:])
        if self.chords != [1, 1] and not again and tok[0] == h.INST[1]:
            more = self.more(s)
            if more < 1 and float(m.torch.rand(1, generator=self.gen)) >= more:
                m.cut(mark)
                self.logp, self.low = keep, s + 10 + (self.near if self.calm and self.beat.zero is not None else 0)      # the chord ends here
                return True
        if tok[0] == h.INST[0] or again or s > until:
            m.cut(mark)
            self.logp = keep
            if s > until and not again:
                self.next = (s, tok)                # kept until its time comes or the left hand plays
                return None
            if tok[0] == h.INST[0]:
                self.low = s + 10
            return True
        n = [s, s + 200, tok[1], tok[2], 1]
        if emit and emit(n) is False:
            m.cut(mark)
            self.logp, self.low = keep, s + self.near + 10
            return True
        self.ev.append([n, mark, self.seg])
        self.low, self.open = s, n
        # lengths are drawn at 1: with less randomness the notes get short, and short notes make the model play faster and faster
        d = m.vocab[h.draw(m.torch, self.m.feed([("onset", (s - self.t0) % S)]), self.durs, self.gen)][1]    # may sound already: not to be stopped
        n[1] = n[0] + d
        self.logp = self.m.feed([("dur", d)])
        return n

    def trim(self, now, sure=False, held=()):
        """Start the context again from the last KEEP_MS of music once it is long. Returns True if it did. `held`: left-hand notes that sound
        still; those struck before are written as if struck where the context begins."""
        if self.m.n < CAP and not sure:
            return False
        since, low = now - KEEP_MS, self.low
        notes = [e[0] for e in self.ev if e[0][0] >= since]
        first = min([n[0] for n in notes] + [now])
        for n in held:
            if n[0] < since:
                n[0], n[1] = first, max(first + 20, n[1])
                notes.append(n)
        self.rebuild(notes, min([n[0] for n in notes] + [now]) // 10 * 10)
        self.low = max(self.low, low)
        return True


# ---------- running against a clock

class Live:
    """Model loop. `clock` gives ms, `inbox` holds (kind, time ms, pitch, velocity), `emit(note)` may be replaced later."""

    def __init__(self, plan, clock, inbox, look=LOOK):
        self.plan, self.clock, self.inbox, self.look = plan, clock, inbox, round(look * plan.pace)
        self.near = plan.near
        self.after, self.roll, self.held, self.breath, self.longer = (round(x * plan.pace) for x in (LATE_MS, ROLL_MS, HELD_MS, BREATH, LONGER))
        self.lock, self.future = threading.Lock(), []      # planned right-hand notes not yet started
        self.down, self.lens, self.solos = {}, [], []      # lens, solos: lengths of the player's finished notes below and above the split
        self.own, self.ended, self.gap = False, 0, round(TURN * plan.pace)      # own: the player's solo goes on; ended: its last key
        self.sounding = []                                 # notes of the solo that sound, only with a split
        self.mine, self.hit, self.began = {}, {}, 0        # keys of the player's solo that are down: [is it still thought so]; left-hand keys: when struck
        self.keys, self.pedal, self.ring, self.gone = set(), False, False, 0       # see hand and over
        self.heard = -self.breath                             # place of the last right-hand attack that sounded
        self.waiting = False                               # a left-hand note is in the inbox
        self.chord = -1000                                 # onset of the chord being played
        self.quiet = False                                 # the first answer to a chord is not stopped by the rest of it
        self.answered = -1000                              # onset of the last chord the right hand had a chance to answer
        self.struck = -1000, -1000                         # last right-hand attack: its place, and when its first note sounds
        plan.stop = lambda: self.own or self.waiting and not self.quiet
        self.last, self.moved = None, []                   # last right-hand onset sent; notes moved onto a left-hand attack
        self.cost = {True: [], False: []}                  # ms a turn takes to its note, recent: after a left-hand note, and else
        self.log = {"react_ms": [], "trim_ms": [], "late": 0, "late_ms": [], "notes": 0,
                    "answer_ms": [], "refused": 0, "cut": 0, "roll_ms": []}
        # late: attacks after their place, refused: attacks not played, cut: further notes of a chord not played. answer_ms: react_ms of the turns that gave a note. roll_ms: how long after the first
        # note of its chord a note sounds

    def lead(self, reacting):
        """How far ahead a new note must lie: what such a turn usually takes. Asking for the slow end instead left a hole
        after every left-hand attack, and the model took the hole for a rest."""
        c = sorted(self.cost[reacting][-40:])
        return min(round(200 * self.plan.pace), max(10, int(c[len(c) // 2]))) if c else round(40 * self.plan.pace)

    def solo_key(self, kind, t):
        """The player's own solo: the planned one ends at once, with what still sounds of it."""
        with self.lock:
            self.ended = t
            if kind == "on":
                self.own, self.future, self.moved = True, [], []
                for n in self.sounding:
                    n[1] = min(n[1], max(n[0] + 20, t))
                self.sounding = []

    def owns(self, kind, t, p):
        """Whether a key belongs to the player's own solo, as a list, because it may turn out not to: of a chord that reaches over the split
        the upper keys may come first. While a solo goes on, all above the split is part of it."""
        if kind != "on":
            return self.mine.pop(p, [False])
        with self.lock:
            near = [q for q, at in self.hit.items() if t - at <= SPREAD * self.plan.pace]
            if p >= self.plan.split and (self.own or not any(0 < p - q <= REACH for q in near)):
                self.began = self.began if self.own else t
                self.mine[p] = [True]
                return self.mine[p]
            self.hit[p] = t
            if self.own and t - self.began <= SPREAD * self.plan.pace:
                near.append(p)
                for q in sorted(self.mine):
                    if any(0 < q - x <= REACH for x in near):
                        near.append(q)
                        self.hit[q], self.mine.pop(q)[0] = t, False
                        if q in self.down:
                            self.down[q][4] = 0
                self.own = bool(self.mine)
        return [False]

    def holding(self):
        """Left-hand notes whose keys are down."""
        return [n for n in self.down.values() if not n[4]]

    def key_down(self, t):
        """Called the moment a left-hand key goes down: a right-hand note about to sound sounds now. The model, which may be
        busy for another 100 ms, learns of it at its next turn."""
        t = t // 10 * 10
        self.waiting = bool(self.plan.snap)
        with self.lock:
            first = min((n[0] for n in self.future if n[0] >= t), default=None)
            last = max([n[0] for n in self.future if n[0] < t] + [self.last] * (self.last is not None), default=None)
            if first is None or not h.joins(True, first, t, last, self.plan.join):
                return
            for n in self.future:
                if 0 <= n[0] - first <= self.near:         # the whole chord, also when it is a little rolled
                    n[0], n[1] = t, n[1] - (n[0] - t)
                    self.moved.append(n)

    def hand(self, kind, t, p):
        """What the left hand holds, known the moment it changes: `keys` are down, `ring`: the pedal holds a note whose key is
        up, `gone`: when the last sound ended."""
        if kind == "on":
            self.keys.add(p)
        elif kind == "off" and p in self.keys:
            self.keys.discard(p)
            self.ring, self.gone = self.ring or self.pedal, t
        elif kind == "pedal":
            self.pedal = p >= 64
            if self.ring and not self.pedal:
                self.ring, self.gone = False, t

    def over(self, now, at):
        """The left hand has been silent for `silent` ms and the phrase of the right hand is over: the note at `at` does not
        sound. The model is not told and plans on, so that the solo after the pause is the one it would have been. Beginning a
        new music there, or going on as if no pause had been, gave worse melodies (TWO_HAND_OVERFIT.md, 94)."""
        rest = now - self.gone - self.plan.silent
        return bool(self.plan.silent) and not self.keys and not self.ring and rest >= 0 and (rest >= self.longer or at - self.heard >= self.breath)

    def take(self):
        """Everything the player did since the last look, as left-hand notes; lengths of finished notes are learned."""
        got, self.waiting = [], False
        while True:
            try:
                kind, t, p, v, *own = self.inbox.get_nowait()
            except queue.Empty:
                break
            if kind == "pedal":
                continue
            if kind == "on":
                own = own[0][0] if own else p >= self.plan.split
                lens = (self.solos if own else self.lens)[-24:]
                est = sorted(lens)[len(lens) // 2] if lens else self.held // 3 if own else self.held
                on = t // 10 * 10
                if own:
                    pass
                elif self.plan.snap:
                    # a chord comes in over some ms; written so, its later notes tell the model that no right-hand note
                    # came with the first one, though it had no time to choose one
                    self.chord = on = self.chord if t - self.chord <= self.near else on
                n = Mine([on, on + est, p, v, 1]) if own else [on, on + est, p, v, 0]
                if p in self.down:                         # struck again without a release: the first one ends here
                    old = self.down[p]
                    old[1] = max(old[0] + 20, min(old[1], t))
                self.down[p] = n
                got.append(n)
            elif p in self.down:
                n = self.down.pop(p)
                n[1] = max(n[0] + 20, t + self.plan.lag)   # seen by the model at the next rebuild
                (self.solos if n[4] else self.lens).append(n[1] - n[0])
        return got

    def turn(self):
        """One unit of work; False when there is nothing to do yet. With SNAP, a note may be up to SNAP ms late:
        it is played when it is known and keeps its place in the plan. Moving it to a free time instead pushed the second
        note of a right-hand chord, and all that followed a left-hand attack, off the beat."""
        if self.plan.lag:
            return self.turn_delayed()
        got, start, heard = self.take(), self.clock(), None
        if self.own:
            self.plan.trim(start, held=self.holding())     # a solo of a minute would fill the model's memory
            if got:
                self.write(got, start)
            if start - self.ended < self.gap or self.mine and start - self.ended < HELD_OUT * self.plan.pace:
                return bool(got)
            with self.lock:
                self.own = start - self.ended < self.gap                   # a key may have come in just now
                if not self.own:
                    self.mine.clear()                                      # what is left in it has lost its release
            if self.own:
                return True
            self.plan.trim(start, sure=True, held=self.holding())     # read once more, now with the lengths the player gave the notes
            self.log["turns"] = self.log.get("turns", 0) + 1
            start, got = self.clock(), []
        while got:                                         # the rest of a chord comes in while its first notes are answered
            heard = min(n[0] for n in got) if heard is None else heard
            if self.plan.snap and heard != self.answered:
                self.answered, first = heard, [n for n in got if n[0] == heard]
                moved = self.write(first, start)
                self.quiet = True
                if moved:                              # a note about to sound sounds with this chord
                    self.plan.open, self.struck = moved[-1], (heard, heard + self.plan.hold)
                else:                                  # the right hand answers what has arrived of the chord
                    a = self.plan.step(heard + self.plan.snap, heard, self.add, heard + self.near + 10)
                    self.log["react_ms"].append(self.clock() - heard)
                    if a is not None:
                        self.log["answer_ms"].append(self.log["react_ms"][-1])
                # the rest of its own chord comes before the later notes of the left hand are read: after them it would be too
                # late. Chords are written from the bottom, so what is lost is the melody note on top
                while (n := self.plan.open) and self.plan.step(n[0] + self.near, n[0], self.add, heard + self.near + 10):
                    pass
                self.quiet = False
                got = [n for n in got if n[0] != heard]
            if got:
                self.write(got, start)
            got = self.take()
        now, reacting = self.clock(), heard is not None
        if not reacting:
            t = time.perf_counter()
            if self.plan.trim(now):
                self.log["trim_ms"].append((time.perf_counter() - t) * 1000)
        # the part of a reaction already spent on hearing the left hand is not waited for again
        floor = max(now + 10, start + self.lead(reacting))
        if self.plan.snap:
            # only the answer above may use all of SNAP: a second note right after it that is placed that far back sounds late
            floor, n = max(now - (self.plan.hold or self.plan.snap), heard or 0), self.plan.open
            if n and now < self.limit(n[0]):
                # but its chord may go on. 30 ms of computing after the first note the floor had passed it, the second note was
                # not allowed, and the model went on as after a single note, with more and closer attacks
                floor = min(floor, n[0])
        n = self.plan.step(now + self.look, floor, self.add)
        if n is not None:
            self.cost[reacting].append(self.clock() - start)
            self.cost[reacting] = self.cost[reacting][-40:]
        if reacting and not self.plan.snap:
            self.log["react_ms"].append(self.clock() - heard)
        return reacting or n is not None

    def write(self, notes, start):
        """Left-hand notes into the plan. Returns the right-hand notes that key_down had moved onto them."""
        with self.lock:
            moved, self.moved = self.moved, []
            sure = self.clock() if self.plan.snap else start + self.lead(True)
            self.future = [n for n in self.future if n[0] <= max(sure, min(x[0] for x in notes) + self.plan.keep)]
        self.plan.left(notes, sure, moved)
        return moved

    def turn_delayed(self):
        """For a model that hears the left hand `lag` ms late. What it plans up to `lag` ms ahead cannot depend on a
        left-hand note it has not been given, so nothing is ever taken back; only a note moved by key_down is rewritten."""
        lag, start = self.plan.lag, self.clock()
        got = self.take()
        if got:
            for n in got:
                n[0], n[1] = n[0] + lag, n[1] + lag
            t = min(n[0] for n in got)
            while (n := self.plan.step(t - 10, self.clock() + 10)) is not None:       # what comes before it is heard
                self.add(n)
            with self.lock:
                moved, self.moved = self.moved, []
            gone = self.plan.left(got, t, moved)
            with self.lock:
                self.future = [n for n in self.future if not any(n is g for g in gone)]
            self.log["react_ms"].append(self.clock() - t + lag)
            return True
        t = time.perf_counter()
        if self.plan.trim(start):
            self.log["trim_ms"].append((time.perf_counter() - t) * 1000)
        n = self.plan.step(start + lag, start + 10)
        self.add(n)
        return n is not None

    def limit(self, at):
        """Until when a note that belongs at `at` may still sound."""
        place, sounds = self.struck
        return max(at + self.plan.hold + self.after, sounds + self.roll if 0 <= at - place <= self.near else 0)

    def add(self, n):
        """A planned note goes to the player. False: it would sound too late, see `limit`, and is refused."""
        if n is None:
            return
        now = self.clock()
        if self.plan.snap and now >= self.limit(n[0]):
            self.log["cut" if 0 <= n[0] - self.struck[0] <= self.near else "refused"] += 1
            return False
        with self.lock:
            if self.own:                                   # planned for a chord with which the player's own solo began
                return False
            self.future.append(n)
        self.log["notes"] += 1
        late = now - n[0] - self.plan.hold
        if 0 <= n[0] - self.struck[0] <= self.near:
            self.log["roll_ms"].append(max(0, now - self.struck[1]))
        else:
            self.struck = n[0], max(now, n[0] + self.plan.hold)
            if late > 0:
                self.log["late"] += 1
                self.log["late_ms"].append(late)

    def due(self, now):
        """Notes to sound now. Both hands sound HOLD ms after their place in the music (the left hand after its key), so that
        an answer that took up to HOLD ms to compute still sounds together with the left hand."""
        with self.lock:
            out = [n for n in self.future if n[0] + self.plan.hold <= now]
            self.future = [n for n in self.future if n[0] + self.plan.hold > now]
            if out:
                self.last = max(n[0] for n in out)
                if self.plan.split < 128:
                    self.sounding = [n for n in self.sounding if n[1] > now] + out
        sound = []
        for n in out:
            if not self.over(now, n[0]):
                self.heard = max(self.heard, n[0])
                sound.append(n)
        return sound


class Inbox(queue.Queue):
    """What the player does. A key going down reaches the planned notes before it reaches the model."""
    live = first = None                                    # first: time of the first key

    def put(self, a):
        self.live.hand(*a[:3])
        own = self.live.owns(*a[:3]) if a[0] != "pedal" else [False]
        if own[0]:
            self.live.solo_key(a[0], a[1])
        elif a[0] == "on":
            self.live.key_down(a[1])
        super().put((*a, own))
        if a[0] == "on" and self.first is None:
            self.first = a[1]


def run(plan, feed, seconds, send, look=LOOK, played=None, wait=False):
    """feed(inbox, clock, stop) runs in its own thread; send(kind, note) is called at the right time from another.
    `played`: a list of the caller that fills up with (time sounded, note), readable while playing.
    `wait`: nothing is planned before the first left-hand key, and for the model the music begins there.
    `feed` may set `stop` itself to end the music."""
    t0, pace = time.perf_counter(), plan.pace
    seconds = seconds * pace

    def clock():
        return int((time.perf_counter() - t0) * 1000 * pace)
    inbox, stop = Inbox(), threading.Event()
    live = inbox.live = Live(plan, clock, inbox, look)
    played = [] if played is None else played

    def sender():
        off = []
        while not stop.is_set() or off:
            now = clock()
            for n in [n for n in off if n[1] + plan.hold <= now]:
                send("off", n)
                off = [x for x in off if x is not n]
            if not stop.is_set():
                for n in live.due(now):
                    for old in [x for x in off if x[2] == n[2]]:     # the same key again while it sounds: the end of the first, sent
                        send("off", old)                             # later, would cut this one short (1 in 150 notes)
                        off = [x for x in off if x is not old]
                    send("on", n)
                    played.append((now, n))
                    off.append(n)
            elif off and min(n[1] for n in off) + plan.hold > now + 3000 * pace:
                break
            time.sleep(0.001)
        for n in off:
            send("off", n)
    ts = [threading.Thread(target=sender, daemon=True), threading.Thread(target=feed, args=(inbox, clock, stop), daemon=True)]
    for x in ts:
        x.start()
    try:
        while wait and inbox.first is None and clock() < seconds * 1000 and not stop.is_set():
            time.sleep(0.002)
        if wait and inbox.first is not None:
            plan.t0 = plan.low = inbox.first // 10 * 10
        while clock() < seconds * 1000 and not stop.is_set():
            if not live.turn():
                time.sleep(0.003)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        ts[0].join(5)
    for x in ("react_ms", "late_ms", "answer_ms", "roll_ms") if pace != 1 else ():        # what the player waits for, in the player's time
        live.log[x] = [v / pace for v in live.log[x]]
    return [[t, *n] for t, n in played], live.log


def run_virtual(plan, acts, seconds, cost, look=LOOK):
    """The same player on a clock that moves only by what the model's calls are said to cost: cost(tokens) ms per call.
    Faster than real time, not disturbed by other work, and it shows what a faster or slower machine would do."""
    now, played, k = [0.0], [], [0]
    live = None

    def advance(ms):
        end = now[0] + ms
        while now[0] < end:
            now[0] = min(end, now[0] + 1)
            while k[0] < len(acts) and acts[k[0]][1] <= now[0]:
                live.inbox.put(acts[k[0]])
                k[0] += 1
            for n in live.due(int(now[0])):
                played.append((int(now[0]), n))
    feed = plan.m.feed

    def timed(tokens):
        out = feed(tokens)
        advance(cost(len(tokens)))
        return out
    box = Inbox()
    live = box.live = Live(plan, lambda: int(now[0]), box, look)
    plan.m.feed = timed
    try:
        while now[0] < seconds * 1000:
            if not live.turn():
                advance(3)
    finally:
        plan.m.feed = feed
    return [[t, *n] for t, n in played], live.log


def stats(x):
    s = sorted(x)
    return {"n": len(s), "median": round(s[len(s) // 2], 1), "p95": round(s[int(len(s) * 0.95)], 1), "max": round(s[-1], 1)} if s else None


def heard_lengths(left, before=()):
    """Left-hand notes as they look when they start: the length is not known yet, so each gets the median length of the last
    24 notes already released (HELD_MS at first), as Live.take does."""
    out, notes = [], h.order(list(before) + list(left))
    for n in notes:
        done = sorted((x for x in notes if x[1] <= n[0]), key=lambda x: x[1])[-24:]
        ln = sorted(x[1] - x[0] for x in done)
        out.append([n[0], n[0] + (ln[len(ln) // 2] if ln else HELD_MS), *n[2:]])
    return out[-len(left):] if left else []


def gen(repo, weights, data_json, out, bits=8, start="lh", every=1, temp=1.0, seed=0):
    songs, m, rows, t_all = json.load(open(data_json)), MlxModel(repo, weights, bits, guide=guide_of(temp)), [], time.time()
    T = temps(temp)
    for k, (s, mid) in enumerate(h.eval_windows(songs)[::int(every)]):
        end, t0 = mid + h.GEN_MS, mid - h.PROMPT_MS
        part = [n for n in s["notes"] if t0 <= n[0] < end]
        prompt = [n for n in part if n[0] < mid and (start == "both" or not n[4])]
        left = [n for n in part if n[0] >= mid and not n[4]]
        # the true length of a chord still held when the solo starts would tell when the next one comes
        lh = [n for n in prompt if not n[4]]
        real_left, left, prompt = left, heard_lengths(left, lh), h.order([n for n in prompt if n[4]] + heard_lengths(lh))
        new = h.generate(m, prompt, left, t0, end, seed=k + 1000 * int(seed), temp=T[0], otemp=T[1], gain=T[2], join=T[3], rehear=T[4], phrase=phrase_of(temp))
        rows.append({"item": k, "title": s["title"], "t0": t0, "prompt": prompt, "left": real_left, "gen": new,
                     "real": [n for n in part if n[0] >= mid and n[4]]})
        json.dump(rows, open(out, "w"))
    print(len(rows), "windows", round(time.time() - t_all), "s", out)


def call_cost(ms, start=0):
    """ms of a call with n tokens; see sim. Beyond 24 tokens (only when the context is rebuilt) 0.3 ms per token more. A file
    name: calls recorded in real time, rows of [tokens, ms, ms since the call before, ...]. They are used in the order they
    came, from row `start` on, so slow moments last as long as they did. Fixed values had made the simulation too kind: with
    them 9 of 10 windows shared the beat, in real time 5."""
    if ms.endswith(".json"):
        with open(ms) as f:
            rows = [r for r in json.load(f)[5:] if r[0] <= 24]
        at = [start % len(rows)]

        def cost(n):
            for size in range(min(n, 4), 5):                   # one that never came costs as much as the next larger one
                for i in range(len(rows)):
                    r = rows[(at[0] + i) % len(rows)]
                    if min(r[0], 4) == size:
                        at[0] = (at[0] + i + 1) % len(rows)
                        return r[1] + (r[2] if r[2] < 3 else 1) + 0.3 * max(0, n - 24)
            raise ValueError(f"no recorded call with {n} tokens or more")
        return cost
    v = [float(x) for x in ms.replace(",", "/").split("/")]
    if "," in ms:
        return lambda n: v[min(n, len(v)) - 1] + 0.3 * max(0, n - 24) * (max(v) > 0)
    return lambda n: v[0] + v[1] * n


def sim(repo, weights, data_json, out, bits=8, every=6, temp=TEMP, ms="-", seed=0):
    """The real left hand of held-out windows arrives in real time, 8 s before the scored part starts, no right hand given.
    With ms = "a/b" time is virtual and a call of the model with n tokens takes a + b * n ms; with "a,b,c" a call with one
    token takes a ms, with two b ms, with three or more c ms; a file name: see call_cost. A note counts from the moment it sounds, measured against the left
    hand as it sounds (HOLD ms after its keys)."""
    songs, m, rows = json.load(open(data_json)), MlxModel(repo, weights, bits, guide=guide_of(temp)), []
    for k, (s, mid) in enumerate(h.eval_windows(songs)[::int(every)]):
        t0 = mid - h.PROMPT_MS
        left = [[n[0] - t0, n[1] - t0, *n[2:]] for n in h.order(s["notes"]) if t0 <= n[0] < mid + h.GEN_MS and not n[4]]
        acts = sorted([("on", n[0], n[2], n[3]) for n in left] + [("off", n[1], n[2], 0) for n in left], key=lambda a: a[1])

        def feed(inbox, clock, stop):
            for a in acts:
                while clock() < a[1]:
                    if stop.is_set():
                        return
                    time.sleep(0.001)
                inbox.put(a)
        plan, seconds = Plan(m, seed=k + 1000 * int(seed), temp=temp), (h.PROMPT_MS + h.GEN_MS) / 1000
        if ms == "-":
            with Awake():
                time.sleep(1)
                played, log = run(plan, feed, seconds, lambda *_: None)
        else:
            played, log = run_virtual(plan, acts, seconds, call_cost(ms, 997 * (k + 100 * int(seed))))
        played = [[p[0] - plan.hold, *p[1:]] for p in played]
        new = [[p[0] + t0, max(p[2], p[0] + 20) + t0, *p[3:]] for p in played if p[0] >= h.PROMPT_MS]
        rows.append({"item": k, "title": s["title"], "t0": t0, "left": [[n[0] + t0, n[1] + t0, *n[2:]] for n in left if n[0] >= h.PROMPT_MS],
                     "gen": new, "real": [n for n in s["notes"] if mid <= n[0] < mid + h.GEN_MS and n[4]],
                     "react": stats(log["react_ms"]), "trim": stats(log["trim_ms"]), "late": log["late"], "late_ms": log["late_ms"], "planned": log["notes"],
                     "answer": stats(log["answer_ms"]), "refused": log["refused"], "cut": log["cut"], "roll_ms": log["roll_ms"],
                     "send_delay": stats([p[0] - p[1] for p in played]),
                     "plan_at": [p[1] + t0 for p in played if p[0] >= h.PROMPT_MS]})
        json.dump(rows, open(out, "w"))
        print(k, s["title"][:24], "notes", len(played), "react", rows[-1]["react"], "trim", rows[-1]["trim"], "late", log["late"],
              "refused", log["refused"], flush=True)


SESSIONS = os.path.join(os.environ.get("JAZZ_HOME", "/Users/ohhalim/git_box"), "live_solo_sessions")
LIKED_MS = 12000                  # a mark covers this much music before it


def notes_of(acts, end):
    """Left-hand notes from (on/off, time, pitch, velocity) events; a note still down at the end stops there."""
    out, down = [], {}
    for kind, t, p, v in acts:
        if p in down:
            down.pop(p)[1] = t
        if kind == "on":
            down[p] = [t, end, p, v, 0]
            out.append(down[p])
    return [[n[0], max(n[1], n[0] + 20), *n[2:]] for n in out]


def whose(notes, d):
    """Marks the notes of the player's own solo in a performance with a split, as Live.owns took them."""
    split, k = d.get("split", 128), d.get("pace", 1)
    left, high, last = sorted(n for n in notes if n[2] < split), sorted(n for n in notes if n[2] >= split and not n[4]), None
    at = [n[0] for n in left]
    while high:
        same = [n for n in high[:12] if n[0] - high[0][0] <= SPREAD * k]
        high, first = high[len(same):], same[0][0]
        near = [n[2] for n in left[bisect.bisect_left(at, first - SPREAD * k):bisect.bisect_right(at, first + SPREAD * k)]]
        for n in sorted(same, key=lambda n: n[2]):
            if (last is None or first - last >= TURN * k) and any(0 < n[2] - p <= REACH for p in near):
                near.append(n[2])
            else:
                n[4] = 1
        last = max([n[1] for n in same if n[4]] + [last] * (last is not None), default=None)
    return notes


SAVING = threading.Lock()


def write_session(path, **d):
    """The whole file or nothing: a crash while writing must not cost the marks already saved."""
    with SAVING:
        with open(path + ".part", "w") as f:
            f.write(json.dumps(d))                       # 15 ms for half an hour of music, json.dump takes 70
        os.replace(path + ".part", path)


def liked(folder, out_json):
    """Training songs from the stretches the player marked with Enter: both hands of the last LIKED_MS and 4 s before, as they were heard, no
    music in two of them. Times are places in the music (the plan), not the moments of sound (first value of a `right` row)."""
    songs, marks_all = [], 0
    for f in sorted(x for x in os.listdir(folder) if x.endswith(".json")):
        try:
            d = json.load(open(os.path.join(folder, f)))
        except ValueError:
            print("읽지 못해 건너뛴 연주 기록:", f)
            continue
        marks = sorted(d.get("marks", []))
        marks_all += len(marks)
        end = max([a[1] for a in d["left"]] + [p[2] for p in d["right"]] + marks, default=0)
        notes = notes_of(d["left"], end) + [list(p[1:]) for p in d["right"]]
        whose(notes, d)                                               # the player's own solo is a right hand too
        parts = []
        k = d.get("pace", 1)                                          # over a record the music's time runs slower than the clock
        for m in marks:
            a = max(0, m - LIKED_MS * k)
            if parts and a <= parts[-1][1]:
                parts[-1][1] = m
            else:
                parts.append([a, m])
        for (a, b), before in zip(parts, [0] + [x[1] for x in parts]):
            ns = h.order([n for n in notes if max(before, a - 4000 * k) <= n[0] < b])
            if sum(n[4] for n in ns) >= 10 and any(not n[4] for n in ns):
                songs.append({"title": f"{f[:-5]} {a}", "artist": "me", "held": False, "notes": ns})
    json.dump(songs, open(out_json, "w"))
    print("sessions marked", marks_all, "times;", len(songs), "stretches,", sum(len(s["notes"]) for s in songs), "notes")


OWN_MS = 10000                      # ms of music: a shorter turn can leave training without a loss (personalize.SHORT)
OWN_REST = 2000                       # ms: after a longer rest the model has long taken over, and the silence is no phrasing of the player's


def turns(d, marked=True):
    """The player's own solos of one performance with a split, each with the chords that sound under it. The model's notes are left out: it
    rests while the player solos. `marked`: also what `liked` takes."""
    if d.get("split", 128) >= 128 or not d.get("left"):
        return []
    k, notes = d.get("pace", 1), whose(notes_of(d["left"], max(a[1] for a in d["left"])), d)
    away = [] if marked else [(m - (LIKED_MS + 4000) * k, m) for m in d.get("marks", [])]
    out, own = [], sorted(n for n in notes if n[4] and not any(a <= n[0] < m for a, m in away))
    for n in own:
        if out and n[0] - max(x[1] for x in out[-1]) <= OWN_REST * k:
            out[-1].append(n)
        else:
            out.append([n])
    parts = []
    for x in out:                                             # about 21 s each, as the recordings of the experiments
        a, n = x[0][0], max(1, round((x[-1][0] - x[0][0]) / 21000))
        size = (x[-1][0] - a) / n or 1
        parts += [[y for y in x if min(n - 1, int((y[0] - a) / size)) == i] for i in range(n)]
    out = [(x, x[0][0], x[-1][0]) for x in parts if len(x) >= 10 and x[-1][0] - x[0][0] >= OWN_MS]
    songs = [h.order([[*n[:4], 1] for n in x] + [n for n in notes if not n[4] and n[1] > a and n[0] <= b]) for x, a, b in out]
    return [x for x in songs if not all(n[4] for n in x)]


def sessions(folder):
    """(name, performance) of every one that can be read."""
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if f.endswith(".json"):
            with contextlib.suppress(ValueError, OSError), open(os.path.join(folder, f)) as g:
                d = json.load(g)
                if isinstance(d, dict):
                    yield f[:-5], d


class Echo:
    """FL Studio sends the solo back through the selected MIDI Out channel, up to an audio buffer later (4096 samples: 93 ms).
    A key is taken for a returned note only if it has the pitch and the velocity of a note sent at most `ms` ago that has not
    come back yet, and a release only if it belongs to such a note and that note's own release has been sent.
    What remains: a real key with the pitch and the velocity of a solo note that is still on its way back is dropped, and the
    returned note passes in its place. If nothing comes back (another program on the bus), that key is lost."""

    def __init__(self, ms=400):
        self.ms, self.sent, self.open, self.lock = ms, [], [], threading.Lock()     # open: returned notes not yet released
        self.dropped = self.near = 0                       # near: keys with the pitch of such a note but another velocity

    def out(self, kind, x, now, velocity=0):
        with self.lock:
            self.sent = [m for m in self.sent if now - m[3] <= self.ms] + [(kind, x, velocity, now)]

    def back(self, kind, x, now, velocity=0):
        with self.lock:
            if kind == "off" and x not in self.open:
                return False
            same = [m for m in self.sent if m[:2] == (kind, x) and 0 <= now - m[3] <= self.ms]
            hit = next((m for m in same if kind != "on" or m[2] == velocity), None)
            if hit is None:
                self.near += kind == "on" and bool(same)
                return False
            self.sent.remove(hit)
            if kind != "pedal":
                (self.open.append if kind == "on" else self.open.remove)(x)
            self.dropped += 1
            return True


def event(msg):
    """(on/off, pitch) or ("pedal", value) of a MIDI message; None for anything else."""
    if msg.type in ("note_on", "note_off"):
        return "on" if msg.type == "note_on" and msg.velocity > 0 else "off", msg.note
    return ("pedal", msg.value) if msg.type == "control_change" and msg.control == 64 else None


class Sounding:
    """A MIDI output. `echo` is told of what it sends; notes and pedals still down when it is closed are released."""

    def __init__(self, port, echo):
        self.port, self.echo, self.down, self.lock = port, echo, set(), threading.Lock()

    def send(self, msg):
        kind, x = event(msg)
        key = msg.channel, kind if kind == "pedal" else x
        with self.lock:
            if self.port.closed:
                return
            self.echo.out(kind, x, time.perf_counter() * 1000, getattr(msg, "velocity", 0))
            self.port.send(msg)
            (self.down.add if kind == "on" or (kind == "pedal" and x) else self.down.discard)(key)

    def close(self):
        import mido
        with self.lock:
            if self.port.closed:
                return
            for ch, x in self.down:
                self.port.send(mido.Message("control_change", channel=ch, control=64) if x == "pedal" else
                               mido.Message("note_off", channel=ch, note=x, velocity=0))
            self.port.close()


class Later(Sounding):
    """The left hand as it sounds with HOLD (see Live.due): each message goes out `ms` after it came in, in order."""

    def __init__(self, port, echo, ms):
        super().__init__(port, echo)
        self.wait, self.todo, self.news, self.over = ms / 1000, collections.deque(), threading.Condition(), False
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def put(self, msg, came):
        with self.news:
            self.todo.append((came + self.wait, msg))
            self.news.notify()

    def loop(self):
        while True:
            with self.news:
                while not self.over and (d := self.todo[0][0] - time.perf_counter() if self.todo else 1) > 0:
                    self.news.wait(max(d * 0.8, 0.0002))     # macOS wakes a thread up to 25% (at most 5 ms) late
                if self.over:
                    return
                msg = self.todo.popleft()[1]
            self.send(msg)

    def close(self):
        with self.news:
            self.over = True
            self.news.notify()
        self.thread.join(1)
        super().close()


FLUID = "/opt/homebrew/bin/fluidsynth"
FONT = os.path.expanduser("~/.local/share/soundfonts/generaluser-gs/v1.471.sf2")


class Synth:
    """FluidSynth sounds both hands on this computer. It reads commands from a pipe and quits when the pipe ends, so neither it nor
    a note outlives this process, however that ends."""

    def __init__(self):
        for path, what in ((FLUID, "소리를 내는 프로그램 fluidsynth가"), (FONT, "음색 파일이")):
            if not os.path.exists(path):
                raise SystemExit(f"{what} 없어 이 맥에서 소리를 낼 수 없습니다: {path}")
        # what it prints goes to a file: it repeats every command, and a thread that reads that would hold up the model
        self.lost, out = False, tempfile.TemporaryFile()
        # its driver "coreaudio" leaves the buffer at 512 samples: a note would wait up to 12 ms for the next buffer, and one of two
        # struck together would too. "portaudio" takes the size asked for, for this process only
        self.p = subprocess.Popen([FLUID, "-q", "-n", "-a", "portaudio", "-z", "128", "-c", "2", "-g", os.environ.get("SOUND_GAIN", "0.7"), FONT],
                                  stdin=subprocess.PIPE, stdout=out, stderr=out, bufsize=0, start_new_session=True)
        with contextlib.suppress(OSError):                   # it may have ended already
            self.p.stdin.write(b"fonts\n")                   # answered when the font is loaded and the sound output is open
        end = time.perf_counter() + 10
        while f" 1  {FONT}" not in (said := os.pread(out.fileno(), 9999, 0).decode(errors="replace")):
            if self.p.poll() is not None or "no SoundFont" in said or time.perf_counter() > end:
                self.p.kill()
                why = [x for x in said.splitlines() if "error" in x] or ["10초 동안 답이 없음"]
                raise SystemExit(f"fluidsynth가 시작하지 못해 이 맥에서 소리를 낼 수 없습니다: {why[0]}")
            time.sleep(0.01)

    def say(self, text):
        try:
            self.p.stdin.write(text.encode() + b"\n")        # one write, so that commands of two threads do not mix
        except OSError:
            if not self.lost:
                self.lost = True
                print("소리를 내는 fluidsynth가 멈춰 연주를 끝냅니다. 다시 실행하세요.", flush=True)
                _thread.interrupt_main()                     # as Ctrl+C

    def chime(self):
        self.say("noteon 1 72 70")
        time.sleep(0.3)
        self.say("noteoff 1 72")

    def close(self):
        time.sleep(0.3)                                      # the last notes die away
        self.p.stdin.close()
        try:
            self.p.wait(2)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()


class Hand:
    """One channel of a Synth, used like a MIDI output. The left hand is an electric piano, the solo a piano: the player hears
    which notes are the model's, and at 1 to 4 kHz the chords are 20 dB softer than those of the piano and leave room for it."""
    LEFT, RIGHT = (0, 4), (1, 0)                             # channel, General MIDI program

    def __init__(self, synth, channel, program):
        self.synth, self.channel, self.closed = synth, channel, False
        synth.say(f"prog {channel} {program}")

    def send(self, msg):
        kind, x = event(msg)
        self.synth.say(f"cc {self.channel} 64 {x}" if kind == "pedal" else f"noteon {self.channel} {x} {msg.velocity}" if kind == "on" else
                       f"noteoff {self.channel} {x}")

    def close(self):
        self.closed = True


def choose_ports(ins, outs, in_port="auto", out_port="auto"):
    """auto: the keyboard, asked for when there are several, and the IAC bus "버스 2" that FL Studio listens to. Else a part of
    the port's name, or as the output "sound". A port that cannot be found ends the program with what to do about it."""
    from rt_play import display_name, pick_port

    def shown(names):
        return ", ".join(map(display_name, names)) or "없음"

    def is_iac(name):
        return display_name(name).upper().startswith("IAC")

    def find(names, name, what, likely=()):
        for some in (likely, names):
            try:
                return pick_port(some, name)
            except ValueError:
                pass
        if name in ("AI In", "버스 2"):
            why = f'"{name}" IAC 버스를 찾지 못했습니다.' if any(map(is_iac, names)) else "IAC 버스가 꺼져 있거나 없습니다."
            raise SystemExit(f'{why} 맥의 Audio MIDI 설정 → 윈도우 → MIDI 스튜디오 보기 → IAC Driver에서 "기기가 온라인 상태임"을 켜고 '
                             f'버스 이름이 "AI In"과 "버스 2"인지 확인하세요. 연결된 {what}: {shown(names)}')
        raise SystemExit(f'"{name}"에 맞는 {what}이 없거나 둘 이상입니다. 아래 이름의 일부를 지정하세요. 연결된 {what}: {shown(names)}')
    # a keyboard may show a second input for its transport buttons; "web keys" is the studio page (docs/STUDIO.md); the buttons of a DJ controller are notes too
    keys = [n for n in ins if not is_iac(n) and not any(x in display_name(n).lower() for x in ("live solo", "web keys", "fl studio", "transport", "ddj"))]
    if in_port == "auto":
        if not keys:
            raise SystemExit("MIDI 건반을 찾지 못했습니다. 건반의 전원과 USB 연결을 확인하고 다시 실행하세요. "
                             "건반 없이 " + ("맥 자판으로 치려면 메뉴 2번(play.sh sound keys)" if out_port == "sound" else "FL Studio 자판으로 치려면 play.sh fl") +
                             f". 연결된 입력: {shown(ins)}")
        if len(keys) > 1 and not sys.stdin.isatty():
            raise SystemExit(f"건반으로 쓸 수 있는 입력이 여러 개입니다. 쓸 건반 이름의 일부를 지정하세요: {shown(keys)}")
        pick = 1 if len(keys) == 1 else 0
        if not pick:
            print("건반으로 쓸 수 있는 입력이 여러 개입니다.", *(f"  {i}. {display_name(n)}" for i, n in enumerate(keys, 1)), sep="\n", flush=True)
        while not 1 <= pick <= len(keys):
            x = input("왼손으로 칠 건반의 번호를 넣고 Enter: ").strip()
            pick = int(x) if x.isdecimal() else 0
        in_port = keys[pick - 1]
    elif in_port != "virtual":
        in_port = find(ins, in_port, "입력", keys)
    if out_port not in ("virtual", "sound"):
        out_port = find(outs, "버스 2" if out_port == "auto" else out_port, "출력")
    return in_port, out_port


TYPING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "typing_keyboard.py")
KEYS = "live solo keys"           # its port
HINT_S = 10                       # a hint when no key was heard for so long
LEAK = 8                          # as many keys with the pitch of a solo note on its way back are no coincidence


def present(name):
    """Whether the input is still there. A new process looks: in this one the list may stand still, since no thread runs the loop
    by which macOS tells of a device that has gone. A look that fails says nothing, so the input is taken to be there."""
    p = subprocess.run([sys.executable, "-c", "import json, mido; print(json.dumps(mido.get_input_names()))"], stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, close_fds=False)      # so it is spawned, without a fork of the loaded model
    return p.returncode != 0 or name in json.loads(p.stdout)


OPEN = []                                                    # MIDI inputs of `play`, see main


def play(repo, weights, in_port, out_port, bits=8, minutes=3, temp="", bpm="", pace=PACE, split=""):
    """`split`: see Plan. `bpm`: a record of that tempo plays along; the solo keeps to its beat once the lowest key has been struck with it."""
    import mido
    from beat import CLICK, TAP, Beat
    from rt_play import display_name
    beat, pace, split = *((Beat(bpm), float(pace)) if bpm else (None, 1)), int(split or 0)
    temp = temp or setting(weights)
    os.makedirs(SESSIONS, exist_ok=True)
    alone = os.open(SESSIONS, os.O_RDONLY)                   # two at once: two solos, and the left hand sounds twice
    try:
        fcntl.flock(alone, fcntl.LOCK_EX | fcntl.LOCK_NB)    # gone with this process, however that ends
    except OSError:
        raise SystemExit("이미 실행 중이거나 멈춰 둔 연주가 있습니다. 그 터미널 창에서 Ctrl+C로 끝내거나 창을 닫은 뒤 다시 실행하세요.")
    sound, typed, synth = out_port == "sound", None, None
    if sound and in_port == "keys":                          # it ends with this process, and this one when its window is closed
        typed = subprocess.Popen([sys.executable, TYPING, "--window", "--port-name", KEYS, "--velocity", "61"],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, start_new_session=True)
        typed.stdout.readline()                              # its port is open. 61: the middle velocity of the left hands in data.json
        in_port = KEYS
    in_port, out_port = choose_ports(mido.get_input_names(), mido.get_output_names(), in_port, out_port)
    if sound:
        synth = Synth()                                      # before the model: without sound there is nothing to wait for
    print("입력:", "맥 자판" if typed else display_name(in_port), "| 출력:", "이 맥의 소리" if sound else display_name(out_port), "| 모델 준비 중", flush=True)
    m = MlxModel(repo, weights, bits, guide=guide_of(temp))
    lost = "자판 창이 닫혀 끝냅니다." if typed else f'"{display_name(in_port)}" 연결이 끊겨 끝냅니다. 전원과 USB 연결을 확인하고 다시 실행하세요.'
    if in_port != "virtual" and not present(in_port):
        raise SystemExit(lost)
    heard, marks, echo, hold = [], [], Echo(), temps(temp)[8]
    out = Sounding(Hand(synth, *Hand.RIGHT) if sound else mido.open_output("live solo out", virtual=True) if out_port == "virtual" else
                   mido.open_output(out_port), echo)
    # through the IAC bus the left hand already sounds inside FL Studio, which would send a second copy back here without end
    iac = in_port != "virtual" and display_name(in_port).upper().startswith("IAC")
    left = Later(Hand(synth, *Hand.LEFT) if sound else mido.open_output("live solo left", virtual=True), echo, hold) \
        if sound or (hold > 0 and not iac) else None
    path = os.path.join(SESSIONS, time.strftime("%Y%m%d_%H%M%S") + ".json")
    right, said, tapped, low = [], set(), [], []

    def once(text):
        if text not in said:
            said.add(text)
            print(text, flush=True)

    def save(log):
        write_session(path, weights=weights, temp=temp, left=list(heard), right=[[t, *n] for t, n in list(right)], marks=marks,
                      react=stats(log["react_ms"]), late=log["late"], refused=log.get("refused"), echo=echo.dropped, **({"bpm": float(bpm), "pace": pace, "taps": tapped} if beat else {}), **({"split": split} if split else {}))

    def feed(inbox, clock, stop):
        def listen():
            for _ in typed.stdout if typed else sys.stdin:   # Enter = "I like what just came out"
                if stop.is_set():
                    return
                marks.append(clock())
                save({"react_ms": [], "late": None})     # a crash later on does not lose what was marked
                print("마음에 든 솔로로 표시했습니다", len(marks), flush=True)
            if typed and not stop.is_set():
                once(lost)
                stop.set()

        def cb(msg):
            came, e = time.perf_counter(), event(msg)
            if e is None:
                return
            # from a real keyboard nothing comes back, and the filter could only take real keys
            if (iac or in_port == "virtual") and not sound and echo.back(*e, came * 1000, getattr(msg, "velocity", 0)):
                once("솔로가 FL Studio를 거쳐 되돌아와 걸러 내고 있습니다. 따로 할 일은 없습니다.")
                return
            if beat and e[0] != "pedal" and msg.note == TAP:
                if left:
                    left.put(msg.copy(note=CLICK), came)
                if e[0] == "on":
                    beat.tap(clock() / pace)
                    tapped.append(clock())
                    once("박을 맞췄습니다. 어긋나면 맨 왼쪽 건반을 박에 맞춰 몇 번 더 누르세요.")
                return
            if left:
                left.put(msg, came)
            if e[0] == "pedal":
                inbox.put(("pedal", clock(), e[1], 0))
            else:
                a = (e[0], clock(), msg.note, msg.velocity)
                heard.append(a)
                if beat and not tapped and e[0] == "on":
                    low.append(msg.note)
                    if len(low) > 3 and low[-1] in (TAP - 12, TAP + 12, TAP + 24) and len(set(low[-4:])) == 1:
                        once("박을 맞추지 못했습니다. 맨 왼쪽 건반이 보통보다 높거나 낮은 음을 보냅니다. 건반의 옥타브 단추를 0으로 돌려 주세요.")
                inbox.put(a)
                if e[0] == "on":
                    once("왼손 입력을 받았습니다.")
            if echo.near >= LEAK and echo.near > echo.dropped:
                once("주의: 되돌아온 솔로가 왼손으로 들어오는 것 같습니다. docs/LIVE_SOLO.md의 \"문제가 있을 때\"를 보세요.")
        try:
            port = mido.open_input("live solo in", virtual=True, callback=cb) if in_port == "virtual" else mido.open_input(in_port, callback=cb)
        except Exception as e:                               # else the main thread would wait for a key until the time is over
            once(f'"{display_name(in_port)}" 입력을 열지 못해 끝냅니다({e}). 전원과 USB 연결을 확인하고 다시 실행하세요.')
            stop.set()
            return
        OPEN.append(port)
        threading.Thread(target=listen, daemon=True).start()
        seen = 0
        while not stop.wait(HINT_S):
            if len(heard) == seen and in_port != "virtual" and not present(in_port):
                once(lost)                                   # a key held down then would sound until the end
                stop.set()
            elif not heard:
                once(f"{HINT_S}초 동안 왼손 입력이 없습니다. " + ("자판 창을 한 번 클릭한 뒤 치세요." if typed else
                     "FL Studio 창이 앞에 있는지, 채널 랙에서 MIDI Out이 선택됐는지 확인하세요." if iac else
                     f'"{display_name(in_port)}"이(가) 지금 치는 건반인지 확인하세요.'))
            seen = len(heard)
        if left:
            left.close()

    loud = Loud(loud_of(temp, LOUD), time.time())

    def send(kind, n):
        out.send(mido.Message("note_on" if kind == "on" else "note_off", note=n[2], velocity=loud(n[0], n[3]) if kind == "on" else 0))
    if left:
        sys.setswitchinterval(0.001)                         # the model's thread gives way to the left hand within 1 ms, not 5
    if sound:
        synth.chime()
        print("방금 짧은 소리가 났습니다. 들리지 않았으면 맥의 소리 크기, 음소거, 출력 장치를 확인하세요. "
              f"왼손은 일렉트릭 피아노, 솔로는 피아노 소리입니다. 왼손은 누른 뒤 {hold} ms 늦게 울립니다(솔로와 맞추려고).", flush=True)
    elif left:
        print(f'왼손 소리 지연 {hold} ms. FL Studio에서 왼손 악기의 입력은 건반이 아니라 "live solo left" 포트로 바꾸세요. '
              "건반에서 바로 받으면 왼손이 먼저 울립니다.", flush=True)
    elif hold > 0:
        print(f"왼손 소리는 FL Studio 안에서 {hold} ms 늦춰야 두 손이 맞습니다(docs/LIVE_SOLO.md).", flush=True)
    silent = silent_of(temp, SILENT)
    if beat:
        print(f"{float(bpm):g} BPM. 맨 왼쪽 건반을, 그 소리가 음악의 박과 겹치게 네 번쯤 누르면 솔로가 그 박자를 따릅니다.", flush=True)
    if split:
        print(f"{'C C#D D#E F F#G G#A A#B '[split % 12 * 2:][:2].strip()}{split // 12 - 1} 건반부터 위는 내 솔로로 듣습니다. 치는 동안 AI는 쉬고, 멈추면 이어받습니다.", flush=True)
    print("준비 완료. 왼손을 치면 오른손 솔로가 나옵니다. " + (f"왼손이 {silent / 1000:g}초 쉬면 솔로도 멈추고, 다시 치면 이어집니다. " if silent else "") +
          ("자판 창에서 마음에 들면 Enter, 끝내기는 Esc" if typed else "마음에 들면 Enter, 끝내기는 Ctrl+C"), flush=True)
    stops, log = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP), {"react_ms": [], "late": None}

    def ignore():
        for x in stops:
            signal.signal(x, signal.SIG_IGN)

    def end(*_):                                             # Ctrl+C, kill, the window closed, or Ctrl+Z, which would leave notes sounding
        ignore()                                             # a second one must not cut the end below short
        raise KeyboardInterrupt
    before, begun = [signal.signal(x, end) for x in stops], time.perf_counter()
    try:
        with Awake():
            _, log = run(Plan(m, seed=int(time.time()), temp=temp, silent=SILENT, beat=beat, pace=pace, split=split), feed, float(minutes) * 60, send, played=right, wait=True)
        if time.perf_counter() - begun >= float(minutes) * 60:
            print(f"정한 시간 {float(minutes):g}분이 지나 끝났습니다. " + ("이제 왼손 소리도 나지 않습니다. " if left else "") +
                  "더 치려면 다시 실행하세요. 시간은 명령 끝에 분으로 적습니다(예: play.sh 60).", flush=True)
    finally:
        ignore()
        out.close()
        if left:
            left.close()
        save(log)
        if typed:
            typed.terminate()
        if synth:
            synth.close()
        os.close(alone)
        for x, f in zip(stops, before):
            signal.signal(x, f)
    print("notes", len(right), "react", stats(log["react_ms"]), "late", log["late"], "refused", log.get("refused"), path)


def main(what, *args):
    {"merge": merge, "gen": gen, "sim": sim, "play": play, "liked": liked}[what](*args)
    if OPEN:                                                 # closing a MIDI input holds Python's lock and waits for a message that is just
        sys.stdout.flush()                                   # coming in, which waits for that lock: a key let go at the end froze the
        os._exit(0)                                          # program for good. Everything is saved and closed by now, so end without it


if __name__ == "__main__":
    main(*sys.argv[1:])
