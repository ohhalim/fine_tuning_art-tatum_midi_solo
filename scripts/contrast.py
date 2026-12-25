"""Teaches an adapter to prefer what a pianist played over what the model plays on the same left hand (TWO_HAND_OVERFIT.md, section 90).

contrast.py windows <songs.json> <out.json> [windows=400] [per song=1] [file with songs to leave out, their pianists too, or -]
    left hands for the pairs, for `live_solo.py sim <...> <out.json> <pairs.json>`. The rows that writes hold both answers to one
    left hand: "real", the pianist's right hand, and "gen", the model's. One window per song of many pianists teaches what they
    share; many windows of one pianist teach that pianist.
contrast.py train <aria repo> <base ckpt> <lora.pt> <pairs.json, comma separated> <song files to hold> <out dir> [updates=400] [lr=3e-5] [beta=0.1] [every n-th title kept out=10, 0: none]

A pair gives -log sigmoid(beta * (gain of the real one - gain of the model's - loss of the real one)): direct preference optimisation
with the penalty of DPOP, where a gain is the rise of the log-probability of the right hand's tokens over the adapter as it was. The
left hand and the time steps are context and count for neither side, and loudness is left out: it tells a recording from a model
without any music. Every third update holds the model to its first answers on whole songs (KL), as personalize.py does."""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import distill  # noqa: E402
import two_hand as h  # noqa: E402

HOLD, KEPT, FEWEST, SAVES = 3, 10, 20, 4        # every third update holds; every tenth song of the pairs is kept out; notes a side needs


def name(title):
    """A title without what follows in brackets or after a dash: takes, places."""
    return re.split(r"\s*[-(]", title.lower())[0].strip()


def windows(file, out, n=400, most=1, leave="-"):
    """Windows with both hands busy (solo_judge.windows), evenly from all songs that are not held out, 17 s apart at least."""
    import solo_judge as j
    rng, away = random.Random(h.SEED), [] if leave == "-" else json.load(open(leave))
    players, titles = {s["artist"] for s in away if s.get("artist")}, {name(s["title"]) for s in away} | {name(t) for t in h.HELD}
    songs = [s for s in json.load(open(file)) if not s.get("held") and s.get("artist") not in players and name(s["title"]) not in titles]
    found = []
    for s in songs:
        first, last, fit = min(x[0] for x in s["notes"]), -math.inf, []
        for t, _, _ in j.windows(s["notes"], h.GEN_MS):
            if t - h.PROMPT_MS >= first and t >= last + h.GEN_MS:
                fit.append(t)
                last = t
        if fit:
            found.append({**s, "at": sorted(rng.sample(fit, min(int(most), len(fit))))})
    rng.shuffle(found)
    use, total = [], 0
    while found and total < int(n):
        use.append(found.pop())
        total += len(use[-1]["at"])
    with open(out, "w") as f:
        json.dump(use, f)
    print(f"{total} windows, {len(use)} songs, {len({s.get('artist') for s in use})} pianists; {len(found)} songs unused")


def pair(row, rng):
    """Both answers as tokens over the same left hand, in one key; its note lengths may be unknown, as they are live."""
    left, k, t0 = h.live_lengths(row["left"], rng), rng.randint(-5, 6), row["t0"] + h.PROMPT_MS
    return [h.to_tokens(h.shift([*left, *row[side]], k), t0) for side in ("real", "gen")]


def right(tokens):
    """Indices of the tokens of right-hand notes."""
    out, hand = [], None
    for i, t in enumerate(tokens[3:], 3):
        hand = {h.INST[0]: 0, h.INST[1]: 1}.get(t[0], hand) if isinstance(t, tuple) else None
        out += [i] * (hand == 1)
    return out


def said(torch, logits, ids, at, same):
    """Log-probability of the targets ids[at]. `same[i]`: all tokens that differ from token i in loudness alone."""
    lp = torch.log_softmax(logits[at - 1].float(), -1)
    return lp.gather(-1, same[ids[at]]).logsumexp(-1)


def alike(torch, vocab, ids):
    """Per token its row of tokens that differ in loudness alone; other tokens fill the row with an index past the vocabulary."""
    louds = sorted({t[2] for t in vocab if isinstance(t, tuple) and t[0] == h.INST[1]})
    rows = [[ids[(*t[:2], v)] for v in louds] if isinstance(t, tuple) and t[0] == h.INST[1] else [i] + [len(vocab)] * (len(louds) - 1)
            for i, t in enumerate(vocab)]
    return torch.tensor(rows)


def preference(torch, real, gen, beta):
    """`real`, `gen`: summed log-probabilities (now, at the start)."""
    a, b = real[0] - real[1], gen[0] - gen[1]
    return -torch.nn.functional.logsigmoid(beta * (a - b - (-a).clamp(min=0)))


class Contrast(distill.Follower):
    def __init__(self, repo, ckpt, lora):
        super().__init__(repo, ckpt, lora, 0.0)
        self.same = alike(self.torch, self.m.vocab, self.m.id).to(self.dev)

    def sums(self, tokens):
        """Summed log-probability of the right hand now and with the first adapter."""
        torch = self.torch
        x = torch.tensor([self.m.ids(tokens)], device=self.dev)
        at = torch.tensor(right(tokens), device=self.dev)

        def run():
            lg = self.student(x[:, :-1])[0]
            return said(torch, torch.cat([lg, lg.new_full((len(lg), 1), -1e4)], -1), x[0], at, self.same).sum()
        now = [p.data for p in self.params]
        for p, v in zip(self.params, self.first):
            p.data = v
        with torch.no_grad():
            before = run()
        for p, v in zip(self.params, now):
            p.data = v
        return run(), before


def look(c, rows, held, beta):
    """On pairs kept out: how often the real one gained more, and the mean gain per token of both. On held-out songs: the errors."""
    torch, rng, out = c.torch, random.Random(1), []
    c.student.eval()
    with torch.no_grad():
        for r in rows:
            toks = pair(r, rng)
            (a, a0), (b, b0) = (c.sums(t) for t in toks)
            out.append([float(a - a0) / len(right(toks[0])), float(b - b0) / len(right(toks[1])), float(a - a0 > b - b0)])
    c.student.train()
    n = max(1, len(out))
    return {"wins": round(sum(x[2] for x in out) / n, 3), "real": round(sum(x[0] for x in out) / n, 4), "gen": round(sum(x[1] for x in out) / n, 4),
            **h.heldout_ce(c.m, held)}


def split(rows, every=KEPT):
    """Pairs with enough notes on both sides; the songs of every tenth title are kept out. One pianist has too few songs to spare any."""
    rows = [r for r in rows if min(len(r["real"]), len(r["gen"])) >= FEWEST]
    kept = set(sorted({r["title"] for r in rows})[::every]) if every else set()
    return [r for r in rows if r["title"] not in kept], [r for r in rows if r["title"] in kept]


def train(repo, ckpt, lora, pairs, songs, out, updates=400, lr=3e-5, beta=0.1, every=KEPT):
    updates, lr, beta = int(updates), float(lr), float(beta)
    os.makedirs(out, exist_ok=True)
    rows, test = split([r for f in pairs.split(",") for r in json.load(open(f))], int(every))
    sets = [h.load_songs(f) for f in songs.split(",")]
    pool, held = [s for x in sets for s in x if not s["held"]], [{**s, "notes": s["notes"].tolist()} for s in sets[0] if s["held"]]
    c, rng, order = Contrast(repo, ckpt, lora), random.Random(h.SEED), []
    torch, opt = c.torch, c.torch.optim.Adam(c.params, lr=lr)
    log = {"init": lora, "pairs": [len(rows), len(test)], "updates": updates, "lr": lr, "beta": beta, "loss": [], "heldout": {"0": look(c, test, held, beta)}}
    print(f"{len(rows)} pairs, {len(test)} kept out", json.dumps(log["heldout"]["0"]), flush=True)
    c.student.train()
    t = time.time()
    for u in range(1, updates + 1):
        opt.param_groups[0]["lr"] = lr * min(1.0, u / 20) * (distill.LR_END + (1 - distill.LR_END) * 0.5 * (1 + math.cos(math.pi * u / updates)))
        hold = u % HOLD == 0
        if hold:
            toks, skip = distill.window(pool, rng, True)
            cost = c.losses(toks)[0][skip:]
            if not len(cost):
                continue
            loss = cost.mean()
        else:
            order = order or rng.sample(rows, len(rows))
            real, gen = pair(order.pop(), rng)
            loss = preference(torch, c.sums(real), c.sums(gen), beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(c.params, 1.0)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise RuntimeError(f"non-finite at {u}")
        opt.step()
        log["loss"].append([int(hold), round(loss.item(), 4)])
        if u % 10 == 0:
            torch.mps.empty_cache()
        if u % (updates // SAVES) == 0:
            log["heldout"][str(u)] = look(c, test, held, beta)
            c.m.save(os.path.join(out, f"lora_{u}.pt"))
            print(u, f"{(time.time() - t) / u:.2f} s/update", json.dumps(log["heldout"][str(u)]), flush=True)
            with open(os.path.join(out, "train.json"), "w") as f:
                json.dump(log, f)


if __name__ == "__main__":
    {"windows": windows, "train": train}[sys.argv[1]](*sys.argv[2:])
