"""Two-hand overfit of Aria on one pianist (docs/experiments/TWO_HAND_OVERFIT.md).

Left hand = piano tokens, right hand = guitar tokens whose rows are copies of the piano rows plus one learned vector.
Modes:
  data  <midi root> <artist> <out json>            split hands, write notes per song (outside the repository)
  train <aria repo> <ckpt> <data json> <out dir> [updates] [start adapter or -] [lr] [artists, comma separated, or -]
  listen <out dir>                                blind page: 4 generated + 4 real excerpts (main venv)
  gen   <aria repo> <ckpt> <data json> <out dir>  right hand over the real left hand of the held-out excerpts
Notes are [onset ms, end ms, pitch, velocity, hand], hand 0 = left, 1 = right.
"""
from __future__ import annotations

import glob
import itertools
import json
import math
import os
import random
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
HELD = ("All God's Chillun Got Rhythm", "How High The Moon", "I Know That You Know")
HEARD = ("All God's Chillun Got Rhythm", 69500, 99500)
EXCERPTS = {HELD[0]: 2, HELD[1]: 1, HELD[2]: 1}
PROMPT_MS, GEN_MS = 8000, 17000
RANK, LR, LR_MIN, LR_VEC, UPDATES, MAX_TOK, SEED = 32, 2e-4, 2e-5, 1e-3, 2000, 1023, 0
TARGETS = ("mixed_qkv", "att_proj_linear", "ff_gate_proj", "ff_up_proj", "ff_down_proj")
SAVE_AT = (250, 500, 1000, 2000)
SEG = 5000
INST = ("piano", "guitar")


# ---------- hands

def clusters(notes, width=50):
    out = []
    for n in sorted(notes, key=lambda n: (n[0], n[2])):
        if out and n[0] - out[-1][0][0] <= width:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def split_hands(notes):
    """Hand per note: Viterbi over the split point of every onset cluster (lowest k notes = left hand)."""
    cl = [sorted(c, key=lambda n: n[2]) for c in clusters(notes)]

    def static(c, k):
        cost = 0.0
        for hand, part in ((0, c[:k]), (1, c[k:])):
            if not part:
                continue
            span = part[-1][2] - part[0][2]
            cost += 0.5 * max(0, span - 12) ** 2 + 4.0 * max(0, len(part) - 5)
            mid = sum(n[2] for n in part) / len(part)
            cost += 0.15 * (max(0, mid - 60) if hand == 0 else max(0, 60 - mid))
        return cost

    beams = [(0.0, (48.0, 72.0), (0, 0), None)]     # cost, hand centres, last times, back pointer
    for c in cl:
        t, new = c[0][0], []
        for k in range(len(c) + 1):
            st, best = static(c, k), None
            for b in beams:
                cen, last, cost = list(b[1]), list(b[2]), b[0] + st
                for hand, part in ((0, c[:k]), (1, c[k:])):
                    if part:
                        mid = sum(n[2] for n in part) / len(part)
                        cost += 0.12 * abs(mid - cen[hand]) / max(0.25, min(2.0, (t - last[hand]) / 500))
                        cen[hand], last[hand] = mid, t
                if cen[0] > cen[1]:
                    cost += 3.0
                if best is None or cost < best[0]:
                    best = (cost, tuple(cen), tuple(last), (k, b[3]))
            new.append(best)
        beams = sorted(new, key=lambda b: b[0])[:12]
    ks, p = [], beams[0][3]
    while p is not None:
        ks.append(p[0])
        p = p[1]
    return [[*n[:4], int(i >= k)] for c, k in zip(cl, reversed(ks)) for i, n in enumerate(c)]


def title(path):
    return os.path.basename(path).rsplit(".", 1)[0].split(" - Live At")[0]


def data(midi_root, artist, out):
    import pretty_midi
    songs = []
    for p in sorted(glob.glob(os.path.join(midi_root, "*", artist, "*", "*.mid*"))):
        ns = [[round(n.start * 1000), round(n.end * 1000), n.pitch, n.velocity]
              for i in pretty_midi.PrettyMIDI(p).instruments for n in i.notes]
        songs.append({"title": title(p), "held": title(p) in HELD, "notes": split_hands(ns)})
    assert {s["title"] for s in songs if s["held"]} == set(HELD)
    with open(out, "w") as f:
        json.dump(songs, f)
    for s in songs:
        rh = [n for n in s["notes"] if n[4]]
        lh = [n for n in s["notes"] if not n[4]]
        print(s["title"][:40], "held" if s["held"] else "", "lh", len(lh), "rh", len(rh),
              "median", sorted(n[2] for n in lh)[len(lh) // 2], sorted(n[2] for n in rh)[len(rh) // 2])


# ---------- tokens

def order(notes):
    return sorted(notes, key=lambda n: (n[0] // 10, n[4], n[2]))


def note_tokens(n, t0):
    """The three tokens of a note; onset inside its 5 s segment."""
    on = (n[0] - t0) // 10 * 10
    return [(INST[n[4]], n[2], max(10, min(120, round(n[3] / 10) * 10))), ("onset", on % SEG),
            ("dur", max(10, min(5000, round((n[1] - n[0]) / 10) * 10)))]


def to_tokens(notes, t0):
    out, seg = [("prefix", "instrument", "piano"), ("prefix", "genre", "jazz"), "<S>"], 0
    for n in order(notes):
        s = (n[0] - t0) // 10 * 10 // SEG
        out += ["<T>"] * (s - seg) + note_tokens(n, t0)
        seg = s
    return out


def window(notes, rng, max_tok=MAX_TOK, start=None):
    """Consecutive notes from a random start that fit in max_tok tokens, all with the same time origin."""
    notes = order(notes)
    i = rng.randrange(max(1, len(notes) - 200)) if start is None else start
    t0 = notes[i][0] // 10 * 10          # notes of one 10 ms step are ordered by hand and pitch: the first may be the latest of them
    out, seg, used = [], 0, 3
    for n in notes[i:]:
        s = (n[0] - t0) // SEG
        used += 3 + s - seg
        if used > max_tok:
            break
        out.append(n)
        seg = s
    return out, t0


def shift(notes, k, hands=(0, 1)):
    return [[n[0], n[1], n[2] + k if n[4] in hands else n[2], *n[3:]] for n in notes]


# ---------- model

class Model:
    def __init__(self, repo, ckpt, lora_file=None):
        sys.path.insert(0, repo)
        import torch
        from safetensors.torch import load_file
        from ariautils.tokenizer import AbsTokenizer
        from aria.config import load_model_config
        from aria.model import ModelConfig, TransformerLM, precompute_freqs_cis
        from aria_lora import AriaLoRA
        self.torch, self.tok, self.dev = torch, AbsTokenizer(), torch.device("mps")
        cfg = ModelConfig(**load_model_config(name="medium"))
        cfg.set_vocab_size(self.tok.vocab_size)
        cfg.grad_checkpoint = True
        self.net = TransformerLM(cfg)
        self.net.load_state_dict(load_file(ckpt), strict=True)
        vocab = [self.tok.decode([i])[0] for i in range(self.tok.vocab_size)]
        self.id = {t: i for i, t in enumerate(vocab)}
        self.vocab = vocab
        lh = [i for i, t in enumerate(vocab) if isinstance(t, tuple) and t[0] == INST[0]]
        rh = [self.id[(INST[1], *vocab[i][1:])] for i in lh]
        with torch.no_grad():
            for w in (self.net.model.tok_embeddings.weight, self.net.lm_head.weight):
                w[rh] = w[lh]
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.to(self.dev)
        self.lh, self.rh = lh, rh
        self.is_rh = torch.zeros(len(vocab), device=self.dev)
        self.is_rh[rh] = 1.0
        # One shared vector ("out") changes every right-hand pitch by the same amount, so both hands would share one pitch
        # distribution. "pitch" and "vel" give the right hand its own rows: lh row + out + pitch[p] + vel[v].
        shapes = {"inp": (cfg.d_model,), "out": (cfg.d_model,), "pitch": (128, cfg.d_model), "vel": (13, cfg.d_model)}
        self.vec = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.zeros(v)) for k, v in shapes.items()}).to(self.dev)
        self.rh_t = torch.tensor(rh, device=self.dev)
        self.rh_p = torch.tensor([vocab[i][1] for i in rh], device=self.dev)
        self.rh_v = torch.tensor([vocab[i][2] // 10 for i in rh], device=self.dev)
        self.net.model.tok_embeddings.register_forward_hook(
            lambda _m, i, o: o + self.is_rh[i[0]][..., None] * self.vec["inp"])
        self.net.lm_head.register_forward_hook(self.right_rows)
        self.lora = AriaLoRA(self.net, rank=RANK, alpha=RANK, targets=TARGETS, seed=SEED, device=self.dev)
        self.freqs = precompute_freqs_cis(seq_len=2048, n_elem=cfg.d_model // cfg.n_heads, base=500000).to(self.dev)
        if lora_file:
            sd = torch.load(lora_file)
            self.lora.load_state_dict(sd["lora"])
            with torch.no_grad():                               # older adapters have no pitch and velocity rows
                for k, v in sd["vec"].items():
                    self.vec[k].copy_(v)

    def right_rows(self, _m, i, o):
        h = i[0]
        d = (h @ self.vec["out"])[..., None] + (h @ self.vec["pitch"].T)[..., self.rh_p] + (h @ self.vec["vel"].T)[..., self.rh_v]
        return o.index_add(-1, self.rh_t, d.to(o.dtype))

    def ids(self, tokens):
        return [self.id[t] for t in tokens]

    def save(self, path):
        self.torch.save({"lora": self.lora.state_dict(), "vec": {k: v.detach().cpu() for k, v in self.vec.state_dict().items()}}, path)

    def ce(self, tokens):
        """Cross-entropy per target token after <S>, on the device."""
        x = self.torch.tensor([self.ids(tokens)], device=self.dev)
        lg = self.net(x[:, :-1]).float()[0]
        return self.torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="none")[2:]

    # incremental forward with a cache that can be cut back
    def reset(self):
        self.cache, self.n = None, 0

    def feed(self, tokens):
        """Log-probabilities after the last of `tokens`, appended at position self.n."""
        torch = self.torch
        from aria.model import apply_rotary_emb
        net = self.net.model
        ids = torch.tensor([self.ids(tokens)], device=self.dev)
        k = ids.shape[1]
        if self.cache is None:
            c = net.model_config
            shape = (2, c.n_layers, 1, c.n_heads, 2048, c.d_model // c.n_heads)
            self.cache = torch.zeros(shape, device=self.dev)
        h, a, b = net.tok_embeddings(ids), self.n, self.n + k
        mask = torch.ones(k, b, dtype=torch.bool, device=self.dev).tril(a)
        for j, m in enumerate(net.encode_layers):
            q, key, v = m.mixed_qkv(m.norm1(h)).chunk(3, -1)
            q, key, v = (t.reshape(1, k, m.n_heads, m.d_head).contiguous() for t in (q, key, v))
            q, key = apply_rotary_emb(q, self.freqs[a:b]), apply_rotary_emb(key, self.freqs[a:b])
            self.cache[0, j, :, :, a:b], self.cache[1, j, :, :, a:b] = key.transpose(1, 2), v.transpose(1, 2)
            att = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), self.cache[0, j, :, :, :b], self.cache[1, j, :, :, :b], attn_mask=mask)
            h = h + m.att_proj_linear(att.transpose(1, 2).reshape(1, k, -1))
            h = h + m._ff_block(m.norm2(h))
        self.n = b
        return torch.log_softmax(self.net.lm_head(net.out_layer_norm(h[:, -1:]))[0, 0].float(), -1).cpu()

    def cut(self, n):
        self.n = n


# ---------- training

def heldout_ce(m, songs, n_win=4):
    """Mean CE of right-hand and left-hand tokens on fixed held-out windows; also with the left hand moved 6 semitones."""
    torch, out = m.torch, {}
    m.net.eval()
    with torch.no_grad():
        for name, k in (("true_lh", 0), ("lh_plus6", 6)):
            tot = [0.0, 0.0]
            cnt = [0, 0]
            for s in songs:
                if not s["held"]:
                    continue
                for w in range(n_win):
                    ns, t0 = window(s["notes"], None, start=len(s["notes"]) * w // n_win)
                    toks = to_tokens(shift(ns, k, (0,)), t0)
                    ce = m.ce(toks).cpu().tolist()
                    hand = None
                    for t, c in zip(toks[3:], ce):
                        hand = {INST[0]: 0, INST[1]: 1}.get(t[0], hand) if isinstance(t, tuple) else None
                        if hand is not None:
                            tot[hand] += c
                            cnt[hand] += 1
            out[name] = {"rh": tot[1] / cnt[1], "lh": tot[0] / cnt[0], "rh_tokens": cnt[1]}
    m.net.train()
    return out


def load_songs(path):
    """Songs of a split file with notes as sorted int arrays; held-out titles are held out for every pianist."""
    import numpy as np
    songs = json.load(open(path))
    for s in songs:
        s["held"] = any(s["title"].lower().startswith(t.lower()) for t in HELD)
        s["notes"] = np.array(order(s["notes"]), dtype=np.int32)
    return songs


def crop(notes, rng, span=420):
    """A random stretch of a sorted array as lists, long enough for one training window."""
    i = rng.randrange(max(1, len(notes) - 200))
    return notes[i:i + span].tolist()


def live_lengths(notes, rng, share=0.5):
    """Live, the length of a left-hand note is unknown when it starts; this share of the windows gets one common length."""
    if rng.random() < 1 - share:
        return notes
    ln = sorted(n[1] - n[0] for n in notes if not n[4])
    ln = ln[len(ln) // 2] if ln else 500
    return [n if n[4] else [n[0], n[0] + ln, *n[2:]] for n in notes]


def delayed(notes, lag):
    """The left hand as a player with a reaction time knows it: every left-hand note enters `lag` ms after it is struck, so
    a right-hand note is chosen without what the left hand did in the `lag` ms before it. Live, that is the time to compute."""
    return order([n if n[4] else [n[0] + lag, n[1] + lag, *n[2:]] for n in notes]) if lag else notes


def late_entry(notes, rng):
    """A session starts with the left hand alone: in a third of the windows the right hand is missing for the first
    1-10 s. Returns the notes and the time from which tokens count in the loss, so silence itself is not taught."""
    t0 = notes[0][0]
    t = t0 + rng.randrange(1000, 10000)
    if rng.random() > 0.35 or sum(n[0] < t and not n[4] for n in notes) < 2:
        return notes, t0
    return [n for n in notes if not n[4] or n[0] >= t], t


def off_beat(notes, rng):
    """In half of the windows the right hand is up to 120 ms off the left hand's beat for one to three stretches and then
    back on it. Drifted right-hand notes are marked with a sixth value and leave the loss: what is taught is the return."""
    if rng.random() < 0.5 or len(notes) < 60:
        return notes
    t0, t1 = notes[0][0], notes[min(len(notes), 330) - 1][0]
    spans = []
    for _ in range(rng.randint(1, 3)):
        a = rng.uniform(t0, t1)
        spans.append((a, a + rng.uniform(1500, 6000), rng.choice((-1, 1)) * rng.uniform(20, 120), rng.random() < 0.5))
    out = []
    for n in notes:
        hit = next((x for x in spans if n[4] and x[0] <= n[0] < x[1]), None)
        if hit is None:
            out.append(n)
            continue
        a, b, d, ramp = hit
        d = round(d * ((n[0] - a) / (b - a) if ramp else 1))
        out.append([n[0] + d, n[1] + d, *n[2:5], 1])
    return order(out)


def new_key(notes, rng):
    """The window in a random key; in half of the windows both hands go to another key at one to three left-hand chords. What
    the right hand has played so far then says nothing about the key, only the left hand does. The chord that brings the new
    key cannot be foreseen: its notes are marked with a sixth value and leave the loss."""
    k, left = rng.randint(-5, 6), clusters([n for n in notes[:330] if not n[4]])
    if rng.random() < 0.5 or len(left) < 6:
        return shift(notes, k)
    keys = []                                          # [10 ms step from which it holds, key, notes of the chord that brings it]
    for c in sorted(rng.sample(left[2:], min(rng.randint(1, 3), len(left) - 2)), key=lambda c: c[0][0]):
        k = rng.choice([x for x in range(-5, 7) if x != k and abs(x - k) <= 5])
        keys.append((c[0][0] // 10, k, {id(n) for n in c}))
    first, out = rng.choice([x for x in range(-5, 7) if x != keys[0][1] and abs(x - keys[0][1]) <= 5]), []
    for n in notes:
        now = [x for x in keys if n[0] // 10 >= x[0]]
        out.append([*n[:2], n[2] + (now[-1][1] if now else first), *n[3:5], *([1] if now and id(n) in now[-1][2] else n[5:])])
    return out


def drifted_tokens(notes, t0):
    """For every token after the prefixes: does it belong to a drifted note (or to the segment steps before it)?"""
    out, seg = [], 0
    for n in order(notes):
        s = (n[0] - t0) // 10 * 10 // SEG
        out += [len(n) > 5] * (s - seg + 3)
        seg = s
    return out


def train(repo, ckpt, data_json, out_dir, updates=UPDATES, init="-", lr=LR, artists="-", live=1, checkpoint=0, drift=0, lag=0, every=4000, keys=0):
    """live: 0 as performed, 1 half of the windows with unknown left-hand lengths, 2 all of them. lag: see delayed.
    every: updates between saved adapters, besides SAVE_AT. keys: 1 for changes of key inside the windows, see new_key."""
    updates, lr, lag = int(updates), float(lr), int(lag)
    os.makedirs(out_dir, exist_ok=True)
    songs = load_songs(data_json)
    pool = [s for s in songs if not s["held"] and (artists == "-" or s["artist"] in artists.split(","))]
    ref = [s for s in songs if s["held"] and s.get("artist", "Barry Harris") == "Barry Harris"]
    songs = [{**s, "notes": delayed(s["notes"].tolist(), lag)} for s in ref]
    m = Model(repo, ckpt, None if init == "-" else init)
    m.net.model.model_config.grad_checkpoint = bool(int(checkpoint))
    torch = m.torch
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    opt = torch.optim.Adam([{"params": list(m.lora.parameters()), "lr": lr}, {"params": list(m.vec.parameters()), "lr": LR_VEC}])
    base = [g["lr"] for g in opt.param_groups]
    log = {"updates": updates, "loss": [], "heldout": {"0": heldout_ce(m, songs)}, "lora_params": m.lora.n_params(),
           "init": init, "lr": lr, "artists": artists, "songs": len(pool), "live_lengths": int(live), "drift": int(drift), "lag": lag, "keys": int(keys)}
    print("0", json.dumps(log["heldout"]["0"]), flush=True)
    m.net.train()
    weights = [len(s["notes"]) for s in pool]
    t = time.time()
    for u in range(1, updates + 1):
        f = LR_MIN / LR + (1 - LR_MIN / LR) * 0.5 * (1 + math.cos(math.pi * u / updates))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        ns, enter = crop(rng.choices(pool, weights)[0]["notes"], rng), None
        if int(live):
            ns, enter = late_entry(live_lengths(ns, rng, int(live) / 2), rng)
        if int(drift):
            ns = off_beat(ns, rng)
        ns, t0 = window(delayed(ns, lag), rng, start=0)
        skip = len(to_tokens([n for n in ns if n[0] < (enter or t0)], t0)) - 3
        ns = new_key(ns, rng) if int(keys) else shift(ns, rng.randint(-5, 6))
        ce = m.ce(to_tokens(ns, t0))
        keep = [i for i, off in enumerate(drifted_tokens(ns, t0)) if i >= skip and not off]
        if not keep:
            continue
        loss = (ce if len(keep) == len(ce) else ce[torch.tensor(keep, device=m.dev)]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([*m.lora.parameters(), *m.vec.parameters()], 1.0)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise RuntimeError(f"non-finite at {u}")
        opt.step()
        log["loss"].append(round(loss.item(), 4))
        if u % 10 == 0:                                # windows differ in length; without this the pool keeps growing
            torch.mps.empty_cache()
        if u % 50 == 0:
            print(u, round(sum(log["loss"][-50:]) / 50, 3), f"{(time.time() - t) / u:.2f} s/update", flush=True)
        if u in SAVE_AT or u % int(every) == 0 or u == updates:
            log["heldout"][str(u)] = heldout_ce(m, songs)
            m.save(os.path.join(out_dir, f"lora_{u}.pt"))
            print(u, json.dumps(log["heldout"][str(u)]), flush=True)
            json.dump(log, open(os.path.join(out_dir, "train.json"), "w"))


# ---------- generation

def excerpts(songs):
    """Registered rule: the windows with the most right-hand notes, left hand at least 1 attack/s, heard part excluded."""
    out, total = [], PROMPT_MS + GEN_MS
    for s in songs:
        if s["title"] not in EXCERPTS:
            continue
        ns, cand = order(s["notes"]), []
        for t0 in range(0, ns[-1][0] - total, 1000):
            if s["title"] == HEARD[0] and t0 < HEARD[2] and t0 + total > HEARD[1]:
                continue
            part = [n for n in ns if t0 <= n[0] < t0 + total]
            lh = len(clusters([n for n in part if not n[4]])) / total * 1000
            rh = len(clusters([n for n in part if n[4] and n[0] >= t0 + PROMPT_MS]))
            if lh >= 1.0:
                cand.append((-rh, t0))
        used = []
        for _, t0 in sorted(cand):
            if len(used) < EXCERPTS[s["title"]] and all(abs(t0 - x) >= total for x in used):
                used.append(t0)
        out += [(s["title"], t0) for t0 in sorted(used)]
    return out


def draw(torch, logp, allowed, gen):
    p = torch.full_like(logp, -math.inf)
    p[allowed] = logp[allowed]
    return int(torch.multinomial(torch.softmax(p, -1), 1, generator=gen).item())


def heat(temp, left, now, span=6000, sparse=1.0, busy=2.0):
    """Randomness of the notes for this moment. A pair (b, s) follows how often the left hand struck in the last `span` ms: b
    from `busy` attacks a second on, s up to `sparse`, in between a straight line. A busy left hand leads the solo astray more
    easily and needs less randomness; over a few held chords little randomness makes it repeat itself. `left`: onsets, latest
    first. What is struck within 120 ms of the first note of a chord is that chord: hands roll them."""
    if not isinstance(temp, tuple):
        return temp
    heard, n, first = [], 0, None
    for t in left:
        if t <= now - span - 120:
            break
        if t <= now:
            heard.append(t)
    for t in reversed(heard):
        if first is None or t - first > 120:
            n, first = n + (t > now - span), t                         # a chord counts when its first note lies in the span
    x = min(1.0, max(0.0, (n * 1000 / span - sparse) / (busy - sparse)))
    return temp[1] + (temp[0] - temp[1]) * x


def breath(right, left, limit, gap=350, rest=750):
    """Time before which the right hand starts no note, 0 when it is free. After `limit` attacks without a hole of more than
    `gap` ms a player breathes: for `gap` ms at least, then until the next left-hand attack, but at most `rest` ms. The values
    come from recorded solos over a busy left hand (rests: median 537 ms, upper quartile 750 ms), so a left hand that struck
    less than 1.5 times a second leaves the right hand free. `right`, `left`: onsets heard or planned so far, earliest first; a
    left-hand attack that has not been heard yet is not among them."""
    n, last = 0, None
    for t in right:
        if last is not None and t - last <= 30:                       # a chord is one attack
            continue
        n = 1 if last is None or t - last > gap or n >= limit else n + 1
        last = t
    if not limit or n < limit or any(t >= last + gap for t in left) or heat((1.0, 0.0), reversed(left), last) < 0.5:
        return 0
    return last + rest


# chance that a player rests after the n-th attack in a row, less what the model rests by itself (from n on), and how long rests are: tenth,
# quarter, half, ... of the recorded ones, ms (TWO_HAND_OVERFIT.md, 101)
RESTS = ((21, 0.02), (13, 0.04), (9, 0.05), (6, 0.07), (4, 0.08))
BOUND = ((31, 0.03), (21, 0.05), (13, 0.0), (9, 0.07), (6, 0.04), (4, 0.06))       # the same for a solo bound to a beat, whatever the left hand does (141)
REST_MS = ((0.0, 350), (0.1, 374), (0.25, 416), (0.5, 517), (0.75, 724), (0.9, 1050), (1.0, 1400))


def rest(right, left, chance, seed, gap=350, short=0.85, bound=False):
    """Like `breath`, but no attack is certain to be the last of its phrase: `breath` ended two phrases in three at the same
    length, recorded solos end one in ten there. The dice are thrown once for an attack, however often it is asked for. The
    lengths are `short` times the recorded ones, since the first note after a rest comes some time later. `bound`: to a
    beat; then over held chords too, where a free solo finds its own rests."""
    n, last = 0, None
    for t in right:
        if last is not None and t - last <= 30:
            continue
        n = 1 if last is None or t - last > gap else n + 1
        last = t
    p = next((p for k, p in (BOUND if bound else RESTS) if n >= k), 0) * chance
    if not p or not bound and heat((1.0, 0.0), reversed(left), last) < 0.5:
        return 0
    dice = random.Random(f"{seed}/{last}")
    if dice.random() >= p:
        return 0
    u = dice.random()
    (a, x), (b, y) = next((i, j) for i, j in zip(REST_MS, REST_MS[1:]) if u <= j[0])
    return last + max(gap, int(short * (x + (y - x) * (u - a) / (b - a))) // 10 * 10)


def next_event(torch, m, logp, start, onset, prev, lo, gen, temp=1.0, tries=12, otemp=None, chord=None):
    """Next event given that nothing happened before `lo` (ms inside the segment). Token and onset are drawn together;
    an onset before `lo` rejects the token, whose weight is then multiplied by its chance of coming later, so the draw
    follows P(token, onset | onset >= lo). Cutting only the onset distribution (the first version) kept tokens the
    model meant for an earlier time and pushed them far away, which left holes of a second and more.
    `chord`: only the first note of a left-hand chord is in the context, the rest may still come until then. A left-hand note
    before `chord` is that rest and says nothing about the right hand, so it is left out in the same way.
    Returns ("<T>", None, None) or (token, onset, log-probabilities after the token); the token is then in the cache."""
    late, early = [onset[v] for v in range(lo, SEG, 10)], [onset[v] for v in range(prev, SEG, 10)]
    q, mark, known, ot = logp / temp, m.n, {}, otemp or temp          # onsets may have their own temperature
    left, late_left = set(), []
    if chord is not None:
        left, late_left = {i for i in start if m.vocab[i][0] == INST[0]}, [onset[v] for v in range(max(lo, chord), SEG, 10)]
        start = start if late_left else [i for i in start if i not in left]
    for k in range(tries + 1):
        if k == tries:                             # the tokens not tried are taken to come late as often as those tried
            rest = [i for i in start if i not in known and i != m.id["<T>"]]
            tried = [math.exp(v) for j, v in known.items() if j not in left]
            q[rest] += max(-50.0, math.log(max(1e-22, sum(tried) / len(tried)))) if tried else 0.0
        i = draw(torch, q, start, gen)
        tok = m.vocab[i]
        if tok == "<T>":
            return tok, None, None
        lp, ok = m.feed([tok]), late_left if i in left else late
        s = draw(torch, lp / ot, ok if i in known or k == tries else early, gen)
        if s in ok:
            return tok, m.vocab[s][1], lp
        m.cut(mark)
        w = float(torch.logsumexp(lp[ok] / ot, 0) - torch.logsumexp(lp[early] / ot, 0))
        for j in left if i in left else (i,):      # one look at the rest of the chord stands for all its possible notes
            known[j] = w
            q[j] += max(w, -50.0)
    raise RuntimeError("unreachable: the last draw is always accepted")


class Fresh:
    """Bound to the beat of a record the model falls into figures that go round and round more often than pianists do. A repetition of
    the 1 to 8 attacks before it may go on for `limit` attacks; the note that would make it longer is not drawn."""

    def __init__(self, m, limit=5, most=8):
        self.torch, self.limit, self.most, self.of = m.torch, limit, most, {}
        for j in m.rh:
            self.of.setdefault(m.vocab[j][1], []).append(j)

    def stale(self, p):
        """Pitches that would go on with a repetition at the end of `p` that is `limit` long already."""
        out = set()
        for per in range(1, self.most + 1):
            run = 0
            while run < self.limit and run + per < len(p) and p[-1 - run] == p[-1 - run - per]:
                run += 1
            if run == self.limit:
                out.add(p[-per])
        return out

    def __call__(self, logp, notes, together=30):
        """`logp` without these pitches. `notes`: those of the right hand so far, in order; the highest of a chord counts."""
        line, last = [], None
        for n in reversed(notes):
            if last is not None and last - n[0] <= together:
                line[-1] = max(line[-1], n[2])
                continue
            if len(line) == self.limit + self.most:
                break
            line.append(n[2])
            last = n[0]
        ids = [j for p in self.stale(line[::-1]) for j in self.of.get(p, ())]
        if ids:
            logp = logp.clone()
            logp[ids] = -math.inf
        return logp


class Lock:
    """Keeps the right hand on the left hand's beat, like a player who listens. When a left-hand attack lands within
    `reach` ms of a right-hand note, the next right-hand note moves by `gain` of the difference. Uses only the past."""

    def __init__(self, gain, reach=70):
        self.gain, self.reach, self.attack, self.last, self.move = gain, reach, None, None, 0

    def left(self, t):
        if self.attack is not None and t - self.attack < 40:         # the rest of the same chord
            return
        self.attack = t
        if self.last is not None and t - self.last <= self.reach:
            self.move = self.gain * (t - self.last)

    def right(self, t, floor):
        """Time for a right-hand note drawn at t, never before floor."""
        s = max(floor, round((t + self.move) / 10) * 10) if self.move else t
        self.move = 0
        if self.last is None or s > self.last:
            if self.attack is not None and 0 < s - self.attack <= self.reach and (self.last is None or self.last < self.attack - self.reach):
                self.move = self.gain * (self.attack - s)
            self.last = s
        return s


def joins(right, s, attack, last, join):
    """Should a right-hand note chosen for time s sound with the left-hand attack before it? Not when the right hand
    has just played (`last`), which would turn two notes of a run into a stumble."""
    return bool(join) and right and 0 <= s - attack <= join and (last is None or attack - last >= join)


def generate(m, prompt, left, t0, t_end, seed=0, temp=1.0, otemp=None, gain=0.0, join=0, rehear=0, phrase=0):
    """Right-hand notes over `left` until t_end. A left-hand note enters only when the model's clock has reached it:
    a sampled event later than the next real left-hand onset is thrown away and the real note goes in first; a sampled
    left-hand event that did not happen only moves the lower time bound. With `join`, a right-hand note already chosen for
    up to that many ms after a left-hand attack sounds together with it, as a player's two hands do. With `rehear`, its
    pitch is chosen again once the attack has been heard, and it sounds that many ms after it. `phrase`: see `breath`."""
    torch = m.torch
    gen = torch.Generator().manual_seed(seed)
    start = sorted(m.rh + m.lh + [m.id["<T>"]])
    onset = {v: m.id[("onset", v)] for v in range(0, SEG, 10)}
    durs = [m.id[t] for t in m.vocab if isinstance(t, tuple) and t[0] == "dur" and t[1] > 0]
    left = [n for n in order(left) if t0 <= n[0] < t_end]
    m.reset()
    logp = m.feed(to_tokens(prompt, t0))
    last = order(prompt)[-1][0]
    low, seg = (last - t0) // 10 * 10, (last - t0) // SEG
    prev = low                                    # onset of the last event in the context
    out, i, tries, lock = [], 0, 0, Lock(gain)
    before = [n[0] for n in reversed(order(prompt)) if not n[4]]

    def warm(temp):
        return heat(temp, itertools.chain((left[k][0] for k in range(i - 1, -1, -1)), before), t0 + low)

    def put_left():
        nonlocal logp, seg, low, i, prev
        n = left[i]
        s = (n[0] - t0) // 10 * 10
        logp = m.feed(["<T>"] * (s // SEG - seg) + note_tokens(n, t0))
        seg, low, i, prev = s // SEG, s, i + 1, s
        lock.left(s)

    while True:
        tries += 1
        if tries > 20000:
            raise RuntimeError("no progress")
        nxt = (left[i][0] - t0) // 10 * 10 if i < len(left) else t_end - t0
        if phrase:
            low = max(low, breath([n[0] - t0 for n in out], [(t - t0) // 10 * 10 for t in before[::-1] + [n[0] for n in left[:i]]], phrase))
        mark, keep = m.n, logp
        tok = "<T>"
        if low < (seg + 1) * SEG:
            tok, s, lp = next_event(torch, m, logp, start, onset, max(0, prev - seg * SEG), max(0, low - seg * SEG), gen, warm(temp), otemp=warm(otemp))
        if tok == "<T>":
            if nxt < (seg + 1) * SEG:
                if i >= len(left):
                    return out
                put_left()
            else:
                logp = m.feed(["<T>"])
                seg += 1
                low = max(low, seg * SEG)
            continue
        s += seg * SEG

        def repeated(at):
            return any(n[2] == tok[1] and n[0] - t0 == at for n in out[-10:])
        if s >= nxt:
            m.cut(mark)
            logp = keep
            if i >= len(left):
                return out
            put_left()
            if not joins(tok[0] == INST[1], s, nxt, out[-1][0] - t0 if out else None, join) or (repeated(nxt) and not rehear):
                continue
            s = nxt
            if rehear:
                while i < len(left) and (left[i][0] - t0) // 10 * 10 <= nxt + 10:     # the rest of the chord
                    put_left()
                more = (left[i][0] - t0) // 10 * 10 if i < len(left) else t_end - t0
                s = max(low, min(nxt + rehear, more - 10))
                logp = m.feed(["<T>"] * (s // SEG - seg)) if s // SEG > seg else logp
                seg = s // SEG
                tok = m.vocab[draw(torch, logp / warm(temp), sorted(m.rh), gen)]
            m.feed([tok])
        elif tok[0] == INST[0] or repeated(s):
            m.cut(mark)
            logp = keep
            if tok[0] == INST[0]:
                low = s + 10
            continue
        else:
            s = min(lock.right(s, low), nxt - 10 if nxt > low else s, (seg + 1) * SEG - 10)
        lp = m.feed([("onset", s % SEG)])
        d = m.vocab[draw(torch, lp, durs, gen)][1]            # at 1: see live_solo.Plan.event
        logp = m.feed([("dur", d)])
        out.append([t0 + s, t0 + s + d, tok[1], tok[2], 1])
        low = prev = s


def grams(notes, n=8):
    p = [x[2] for x in order(notes)]
    iv = [b - a for a, b in zip(p, p[1:])]
    return [tuple(iv[i:i + n - 1]) for i in range(len(iv) - n + 2)]


def eval_windows(songs):
    """Every 17 s window of the held-out songs with both hands busy (solo_judge.windows) that has 8 s of music before it."""
    from solo_judge import windows
    if any("at" in s for s in songs):                      # a file that names its own windows (solo_judge.py blocks)
        return [(s, t0) for s in songs for t0 in s.get("at", [])]
    return [(s, t0) for s in songs if s["held"] for t0, _, _ in windows(s["notes"], GEN_MS) if t0 - PROMPT_MS >= min(n[0] for n in s["notes"])]


def gen(repo, ckpt, data_json, out_dir, step=UPDATES, start="both", every=1, tag=""):
    """start: both = 8 s of the real two hands before the window; lh = the real left hand only (how a session begins)."""
    songs = json.load(open(data_json))
    m = Model(repo, ckpt, None if str(step) == "0" else os.path.join(out_dir, f"lora_{step}.pt"))
    m.net.eval()
    rows, t_all = [], time.time()
    path = os.path.join(out_dir, f"gen_{step}_{start}{tag}.json")
    with m.torch.no_grad():
        for k, (s, mid) in enumerate(eval_windows(songs)[::int(every)]):
            end, t0 = mid + GEN_MS, mid - PROMPT_MS
            part = [n for n in s["notes"] if t0 <= n[0] < end]
            prompt = [n for n in part if n[0] < mid and (start == "both" or not n[4])]
            left = [n for n in part if n[0] >= mid and not n[4]]
            t = time.time()
            new = generate(m, prompt, left, t0, end, seed=k)
            rows.append({"item": k, "title": s["title"], "t0": t0, "wall_s": round(time.time() - t, 1), "prompt": prompt, "left": left,
                         "gen": new, "real": [n for n in part if n[0] >= mid and n[4]]})
            json.dump(rows, open(path, "w"))
    print(len(rows), "windows", round(time.time() - t_all), "s", path, flush=True)


def listen(out_dir, step=UPDATES, issue=1852):
    """Both hands on the same piano, 3 s of the real performance, then 17 s with the generated or the real right hand."""
    import shutil
    import subprocess
    import wave

    import numpy as np
    import pretty_midi
    from bebop_fragment_retrieval import SF2
    from mrt3_solo import ANSWERS, page
    rows = json.load(open(os.path.join(out_dir, f"gen_{step}_both.json")))
    order_ = [(r["item"], a) for r in rows for a in ("gen", "real")]
    random.Random(issue).shuffle(order_)
    page_dir = os.path.join(out_dir, "listen")
    os.makedirs(page_dir, exist_ok=True)
    cards, key = [], []
    for i, (k, arm) in enumerate(order_, 1):
        r = rows[k]
        cut = r["t0"] + PROMPT_MS - 3000
        notes = [n for n in r["prompt"] if n[0] >= cut] + r["left"] + r[arm]
        pm, inst = pretty_midi.PrettyMIDI(), pretty_midi.Instrument(0)
        end = 3000 + GEN_MS
        inst.notes = [pretty_midi.Note(min(127, max(1, round(n[3] / 10) * 10)), n[2], (n[0] - cut) / 1000,
                                       min(n[1] - cut, end) / 1000) for n in notes]
        pm.instruments.append(inst)
        stem = os.path.join(page_dir, f"item{i}")
        pm.write(stem + ".mid")
        subprocess.run(["fluidsynth", "-ni", "-q", "-F", stem + ".wav", "-r", "48000", SF2, stem + ".mid"], check=True, stdout=subprocess.DEVNULL)
        with wave.open(stem + ".wav") as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)[: 48 * (end + 500)] / 32768
        x = x * 10 ** (-26 / 20) / (np.sqrt((x ** 2).mean()) + 1e-9)
        x[-24000:] *= np.linspace(1, 0, 24000)[:, None]
        peak = float(np.abs(x).max())
        if peak >= 1.0:
            raise RuntimeError(f"item {i} clips: {peak}")
        with wave.open(stem + ".wav", "wb") as w:
            w.setparams((2, 2, 48000, 0, "NONE", ""))
            w.writeframes((x * 32767).astype(np.int16).tobytes())
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", stem + ".wav", stem + ".m4a"], check=True)
        os.remove(stem + ".wav")
        os.makedirs(os.path.join(out_dir, "mid"), exist_ok=True)
        shutil.move(stem + ".mid", os.path.join(out_dir, "mid", f"item{i}.mid"))
        key.append({"item": i, "excerpt": k, "arm": arm, "peak": round(peak, 2)})
        radios = "".join(f"<label><input type='radio' name='q{i}' value='{a}'> {a}</label>" for a in ANSWERS)
        cards.append(f"<div class='c'><b>{i}번</b><br><audio controls preload='none' src='item{i}.m4a'></audio><p>{radios}</p>"
                     f"<p class='mu'>고른 답: <span id='s{i}'>없음</span></p><input type='text' id='m{i}' placeholder='한마디(선택)'></div>")
    json.dump(key, open(os.path.join(out_dir, "key.json"), "w"), indent=1)
    intro = ("<p>왼손은 모두 실제 연주입니다. 오른손은 AI일 수도, 실제 연주자일 수도 있습니다. 처음 3초는 항상 실제 연주입니다. "
             "하나에 20초입니다.</p><p>질문: <b>이 오른손을 내 연주 파트너로 다시 쓰고 싶은가요?</b></p>")
    with open(os.path.join(page_dir, "index.html"), "w") as f:
        f.write(page(cards, len(cards), "양손 학습 솔로 청취", issue, intro))
    print(len(cards), "items", os.path.join(page_dir, "index.html"), "peaks", [k["peak"] for k in key])


if __name__ == "__main__":
    {"data": data, "train": train, "gen": gen, "listen": listen}[sys.argv[1]](*sys.argv[2:])
