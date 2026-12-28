"""How much a solo chooses its notes as the player does in lines of their own. docs/DJ_SOLO.md

Two adapters learned the pitches of lines: one the player's, one those of other pianists. The score of a solo is how much more likely, per
note, the first finds its pitches. That was done twice, each time with half of the lines, and the two scores are averaged. Only the pitches of
the highest notes count: the lines were drawn with a mouse, so their timing and touch say nothing about the player.
"""
from __future__ import annotations

import os

HALVES, KEEP, FEW = "AB", 100, 9                                       # KEEP: notes heard again when a line does not fit in one window
FILES = [f"{who}_{half}.pt" for half in HALVES for who in ("own", "other")]


def ready(folder):
    return all(os.path.exists(f"{folder}/{f}") for f in FILES)


def line(notes, end=None):
    """The highest note of every attack, all struck alike; without the last one, on the drop, which the model did not choose."""
    import solo_judge as j
    notes = [[round(n[0]), round(n[1]), n[2], 100, 1] for n in notes if end is None or n[0] < end]
    return j.top_line(sorted(notes))


class Judge:
    def __init__(self, folder, aria, base):
        import torch
        import two_hand as h
        self.folder, self.h, self.torch = folder, h, torch
        self.m = m = h.Model(aria, base, f"{folder}/{FILES[0]}")
        m.net.model.model_config.grad_checkpoint = False
        m.net.eval()
        self.ids = pitch_ids(torch, m.vocab, m.dev)

    def wear(self, name):
        sd = self.torch.load(f"{self.folder}/{name}")
        self.m.lora.load_state_dict(sd["lora"])
        self.m.vec.load_state_dict(sd["vec"])

    def mean(self, notes):
        """Mean log-probability of the pitches, each given the notes before it; the first has none."""
        out, i = [], 0
        with self.torch.no_grad():
            while len(out) < len(notes):
                ns, t0 = self.h.window(notes, None, start=i)
                tokens = self.h.to_tokens(ns, t0)
                x = self.torch.tensor([self.m.ids(tokens)], device=self.m.dev)
                out += pitch_logp(self.torch, self.m.net(x[:, :-1])[0], tokens, self.ids).cpu().tolist()[len(out) - i:]
                i = max(i + 1, len(out) - KEEP)
        return sum(out[1:]) / (len(out) - 1)

    def scores(self, lines):
        """A number for each line, None for one of a few notes."""
        got = []
        for f in FILES:
            self.wear(f)
            got.append([self.mean(x) if len(x) >= FEW else None for x in lines])
        return together(got)


def together(got):
    """own - other, averaged over the halves. `got`: a row for each of FILES."""
    return [None if v[0] is None else sum(a - b for a, b in zip(v[::2], v[1::2])) / len(HALVES) for v in zip(*got)]


def pitch_ids(torch, vocab, dev=None):
    """[pitch][velocity] -> token of the right hand."""
    from two_hand import INST
    at = {(t[1], t[2]): i for i, t in enumerate(vocab) if isinstance(t, tuple) and len(t) == 3 and t[0] == INST[1]}
    ps, vs = sorted({p for p, _ in at}), sorted({v for _, v in at})
    return {"row": {p: k for k, p in enumerate(ps)}, "ids": torch.tensor([[at[p, v] for v in vs] for p in ps], device=dev)}


def pitch_logp(torch, logits, tokens, ids):
    """For every note of the right hand, the log-probability of its pitch among all pitches: a token is a pitch and a velocity, and the
    velocities are summed away. `logits`: what is expected after each of the tokens but the last."""
    from two_hand import INST
    at = [i for i, t in enumerate(tokens) if i >= 3 and isinstance(t, tuple) and t[0] == INST[1]]
    if not at:
        return logits.new_zeros(0)
    t = ids["ids"]
    x = logits.index_select(0, torch.tensor([i - 1 for i in at], device=t.device)).float().index_select(1, t.flatten()).view(len(at), *t.shape)
    return torch.log_softmax(torch.logsumexp(x, -1), -1).gather(1, torch.tensor([[ids["row"][tokens[i][1]]] for i in at], device=t.device))[:, 0]
