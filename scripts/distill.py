"""A smaller two-hand model that copies a large one, for a shorter reaction time (TWO_HAND_OVERFIT.md, section 39).

distill.py train <aria repo> <teacher.safetensors> <song files, comma separated> <out dir> [layers=6] [updates=8000] [lr=1e-4] [guide=0]

The student starts from evenly spaced layers of the teacher and all its other weights. Every weight is trained to give the
teacher's distribution of the next token on real two-hand music, prepared as in two_hand.train. Song files are drawn from
equally often. Training continues from <out dir>/last.pt if that exists. layers=0 keeps the size of the teacher.
With `guide` the teacher follows the left hand as live_solo.guided makes it do, for which it reads everything twice, the second
time with the left hand in another key. A student that has learned the outcome reads it once and answers sooner.

distill.py follow <aria repo> <base ckpt> <lora.pt> <song files, comma separated> <out dir> [updates=1000] [lr=3e-5] [guide=0.5]

The same with an adapter: only `lora` is trained, and the teacher is the adapter as it was, guided. Training every weight from
the teacher itself diverged at lr 2e-5 (section 71): next to nothing to learn, and Adam makes full-size steps of the noise.

distill.py tune <aria repo> <model.safetensors> <song files, comma separated> <out dir> [updates=1000] [lr=2e-5]

Trains every weight of a model of any size on the music itself (cross-entropy), for a new kind of left hand or a new player."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import two_hand as h  # noqa: E402
from live_solo import guided, moved  # noqa: E402

WARMUP, LR_END, SAVE_EVERY, SEED = 200, 0.1, 500, 0


def chosen(n_teacher, n_student):
    """Evenly spaced layers with the first and the last."""
    return [round(i * (n_teacher - 1) / (n_student - 1)) for i in range(n_student)]


def rate(u, updates):
    """Share of the learning rate at update u: a short rise, then a cosine down to LR_END."""
    return min(1.0, u / WARMUP) * (LR_END + (1 - LR_END) * 0.5 * (1 + math.cos(math.pi * min(1.0, u / updates))))


def window(songs, rng, keys=False):
    """Tokens of one training window and the index of the first target that counts. `keys`: see two_hand.new_key."""
    s = rng.choices(songs, [len(x["notes"]) for x in songs])[0]
    ns, enter = h.late_entry(h.live_lengths(h.crop(s["notes"], rng), rng), rng)
    ns, t0 = h.window(ns, rng, start=0)
    skip = len(h.to_tokens([n for n in ns if n[0] < (enter or t0)], t0)) - 3
    return h.to_tokens(h.new_key(ns, rng) if keys else h.shift(ns, rng.randint(-5, 6)), t0), skip


class Pair:
    """The student, and the teacher when `layers` or `guide` is given; without them the student is the whole model in `weights`."""

    def __init__(self, repo, weights, layers=None, guide=0.0):
        sys.path.insert(0, repo)
        import torch
        from ariautils.tokenizer import AbsTokenizer
        from aria.config import load_model_config
        from aria.model import ModelConfig, TransformerLM
        from safetensors.torch import load_file
        self.torch, self.dev, tok = torch, torch.device("mps"), AbsTokenizer()
        self.vocab = [tok.decode([i])[0] for i in range(tok.vocab_size)]
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.guide, self.other = guide, torch.tensor(moved(self.vocab, self.id), device=self.dev)
        self.rh = torch.tensor([i for i, t in enumerate(self.vocab) if isinstance(t, tuple) and t[0] == h.INST[1]], device=self.dev)
        w, nets = load_file(weights), []
        cfg = load_model_config(name="medium")
        whole = list(range(1 + max(int(k.split(".")[2]) for k in w if ".encode_layers." in k)))
        self.layers = chosen(len(whole), layers) if layers else whole
        for pick in ((whole, self.layers) if layers or guide else (whole,)):
            c = ModelConfig(**{**cfg, "n_layers": len(pick), "grad_checkpoint": False})
            c.set_vocab_size(tok.vocab_size)
            net = TransformerLM(c)
            sd = {k: v for k, v in w.items() if ".encode_layers." not in k}
            for j, i in enumerate(pick):
                a = f"model.encode_layers.{i}."
                sd.update({f"model.encode_layers.{j}." + k[len(a):]: v for k, v in w.items() if k.startswith(a)})
            net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
            nets.append(net)
        self.teacher = nets[0].half().to(self.dev).eval().requires_grad_(False) if layers or guide else None
        self.student = nets[-1].to(self.dev)

    def losses(self, tokens):
        """Per target after <S>: KL(teacher || student), and the cross-entropy of both with the music. No teacher: the last
        one three times."""
        torch = self.torch
        x = torch.tensor([[self.id[t] for t in tokens]], device=self.dev)
        if self.teacher is None:
            s = self.student(x[:, :-1])[0, 2:].float()
            return (torch.nn.functional.cross_entropy(s, x[0, 3:], reduction="none"),) * 3
        with torch.no_grad():
            t = torch.log_softmax(self.teacher((torch.cat([x, self.other[x]]) if self.guide else x)[:, :-1])[:, 2:].float(), -1)
            t = guided(torch, t[0].T, t[1].T, self.rh, self.guide).T if self.guide else t[0]
        s = torch.log_softmax(self.student(x[:, :-1])[0, 2:].float(), -1)
        y = x[0, 3:, None]
        return (t.exp() * (t - s)).sum(-1), -t.gather(-1, y)[:, 0], -s.gather(-1, y)[:, 0]


class Follower:
    """An adapter that learns to say at once what the same adapter says when guided. Same surface as Pair for `heldout`."""

    def __init__(self, repo, ckpt, lora, guide):
        self.m = m = h.Model(repo, ckpt, lora)
        m.net.model.model_config.grad_checkpoint = False
        self.torch, self.dev, self.student, self.guide = m.torch, m.dev, m.net, guide
        self.params = [*m.lora.parameters(), *m.vec.parameters()]
        self.first = [p.detach().clone() for p in self.params]
        self.other = self.torch.tensor(moved(m.vocab, m.id), device=m.dev)

    def losses(self, tokens):
        torch, net = self.torch, self.student
        x = torch.tensor([self.m.ids(tokens)], device=self.dev)
        now = [p.data for p in self.params]
        for p, v in zip(self.params, self.first):
            p.data = v
        with torch.no_grad():
            t = torch.log_softmax(net(torch.cat([x, self.other[x]])[:, :-1])[:, 2:].float(), -1)
        for p, v in zip(self.params, now):
            p.data = v
        t = guided(torch, t[0].T, t[1].T, self.m.rh_t, self.guide).T
        s = torch.log_softmax(net(x[:, :-1])[0, 2:].float(), -1)
        y = x[0, 3:, None]
        return (t.exp() * (t - s)).sum(-1), -t.gather(-1, y)[:, 0], -s.gather(-1, y)[:, 0]


def follow(repo, ckpt, lora, files, out, updates=1000, lr=3e-5, guide=0.5):
    updates, lr = int(updates), float(lr)
    os.makedirs(out, exist_ok=True)
    sets = [h.load_songs(f) for f in files.split(",")]
    pools, held = [[s for s in x if not s["held"]] for x in sets], [s for s in sets[0] if s["held"]]
    p, rng = Follower(repo, ckpt, lora, float(guide)), random.Random(SEED)
    torch, opt = p.torch, p.torch.optim.Adam(p.params, lr=lr)
    log = {"init": lora, "updates": updates, "lr": lr, "guide": float(guide), "files": files, "loss": [], "heldout": {"0": heldout(p, held)}}
    print(0, json.dumps(log["heldout"]["0"]), flush=True)
    p.student.train()
    t = time.time()
    for u in range(1, updates + 1):
        opt.param_groups[0]["lr"] = lr * min(1.0, u / 20) * (LR_END + (1 - LR_END) * 0.5 * (1 + math.cos(math.pi * u / updates)))
        toks, skip = window(pools[u % len(pools)], rng, True)
        kl = p.losses(toks)[0][skip:]
        if not len(kl):
            continue
        loss = kl.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(p.params, 1.0)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise RuntimeError(f"non-finite at {u}")
        opt.step()
        log["loss"].append(round(loss.item(), 4))
        if u % 10 == 0:
            torch.mps.empty_cache()
        if u % 50 == 0:
            print(u, round(sum(log["loss"][-50:]) / 50, 4), f"{(time.time() - t) / u:.2f} s/update", flush=True)
        if u % 250 == 0 or u == updates:
            log["heldout"][str(u)] = heldout(p, held)
            p.m.save(os.path.join(out, f"lora_{u}.pt"))
            print(u, json.dumps(log["heldout"][str(u)]), flush=True)
            json.dump(log, open(os.path.join(out, "train.json"), "w"))


def heldout(p, songs):
    """Mean of the three losses over right-hand tokens of fixed windows of held-out songs."""
    torch, tot, n = p.torch, [0.0] * 3, 0
    p.student.eval()
    with torch.no_grad():
        for s in songs:
            for w in range(4):
                ns, t0 = h.window(s["notes"].tolist(), None, start=len(s["notes"]) * w // 4)
                toks = h.to_tokens(ns, t0)
                hand, right = None, []
                for t in toks[3:]:
                    hand = {h.INST[0]: 0, h.INST[1]: 1}.get(t[0], hand) if isinstance(t, tuple) else None
                    right.append(hand == 1)
                right = torch.tensor(right, device=p.dev)
                for i, v in enumerate(p.losses(toks)):
                    tot[i] += v[right].sum().item()
                n += int(right.sum())
    p.student.train()
    return dict(zip(("kl", "ce_teacher", "ce_student"), (round(v / n, 4) for v in tot)))


def tune(repo, weights, files, out, updates=1000, lr=2e-5):
    train(repo, weights, files, out, 0, updates, lr)


def train(repo, weights, files, out, layers=6, updates=8000, lr=1e-4, guide=0):
    from safetensors.torch import save_file
    layers, updates, lr, guide = int(layers) or None, int(updates), float(lr), float(guide)
    os.makedirs(out, exist_ok=True)
    sets = [h.load_songs(f) for f in files.split(",")]
    pools = [[s for s in x if not s["held"]] for x in sets]
    held = [s for s in sets[0] if s["held"]]
    p, rng = Pair(repo, weights, layers, guide), random.Random(SEED)
    torch, last = p.torch, os.path.join(out, "last.pt")
    opt = torch.optim.AdamW(p.student.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    start, log = 0, {"teacher": weights, "layers": p.layers, "updates": updates, "lr": lr, "guide": guide, "files": files, "loss": [], "heldout": {}}
    if os.path.exists(last):
        d = torch.load(last, map_location="cpu")
        p.student.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        start, log = d["u"], d["log"]
        rng.setstate(d["rng"])
    else:
        log["heldout"]["0"] = heldout(p, held)
    print(start, json.dumps(log["heldout"]), flush=True)
    p.student.train()
    t = time.time()
    for u in range(start + 1, updates + 1):
        for g in opt.param_groups:
            g["lr"] = lr * rate(u, updates)
        toks, skip = window(pools[u % len(pools)], rng, guide > 0)
        kl = p.losses(toks)[0][skip:]
        if not len(kl):
            continue
        loss = kl.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(p.student.parameters(), 1.0)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise RuntimeError(f"non-finite at {u}")
        opt.step()
        log["loss"].append(round(loss.item(), 4))
        if u % 10 == 0:
            torch.mps.empty_cache()
        if u % 50 == 0:
            print(u, round(sum(log["loss"][-50:]) / 50, 4), f"{(time.time() - t) / (u - start):.2f} s/update", flush=True)
        if u % SAVE_EVERY == 0 or u == updates:
            log["heldout"][str(u)] = heldout(p, held)
            print(u, json.dumps(log["heldout"][str(u)]), flush=True)
            net = {k: v.detach().cpu().contiguous() for k, v in p.student.state_dict().items()}
            torch.save({"net": net, "opt": opt.state_dict(), "u": u, "log": log, "rng": rng.getstate()}, last + ".new")
            os.replace(last + ".new", last)
            if u % 2000 == 0 or u == updates or not layers:
                save_file(net, os.path.join(out, f"merged_{u}.safetensors"))
            json.dump(log, open(os.path.join(out, "train.json"), "w"))


if __name__ == "__main__":
    {"train": train, "tune": tune, "follow": follow}[sys.argv[1]](*sys.argv[2:])
