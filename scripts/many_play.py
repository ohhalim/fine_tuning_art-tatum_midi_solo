"""Plays many windows of `live_solo.py sim` (its clock that counts calls) at once on one GPU, about three times as fast as one
after another and with the same rules, not the same dice: what the model answers differs in the last digits (section 98).

many_play.py <aria repo> <jobs.txt> <cost: a, b, c, d in ms or a file, see live_solo.call_cost> [rows=48] [processes=8]
    one job a line: <weights> <left hands.json> <out.json> <seed> <temperature string>. A finished <out.json> is not played again.

Every window has its own player, `live_solo.Plan`, and its own row of the model's cache. The players run in other processes, a few
threads each. What they ask at the same moment is computed here in one pass that gives each row one token, so that nobody waits
for a row with more; long questions are computed alone. Guidance (tenth value of the temperature string) needs a second row and is
not supported."""
from __future__ import annotations

import json
import multiprocessing
import os
import sys
import threading
import time

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import live_solo as s  # noqa: E402
import two_hand as h  # noqa: E402

LONG = 8                          # calls with more tokens than this are computed alone
PLACES = 1536                     # tokens of one row; live_solo.CAP and what is added before the next trim


class Net:
    """The MLX model with a row of the cache for every player."""

    def __init__(self, repo, weights, rows, bits=8):
        m = s.MlxModel(repo, weights, bits)
        mx = self.mx = m.mx
        self.net, self.words = m.net, len(m.vocab)
        block = self.net.model.encode_layers[0]
        self.heads, self.size = block.n_heads, block.d_head
        self.net.setup_cache(1, 8, mx.float16)                              # the model's own cache is not used
        self.k = [mx.zeros((rows, self.heads, PLACES, self.size), dtype=mx.float16) for _ in self.net.model.encode_layers]
        self.v = [mx.zeros_like(a) for a in self.k]
        self.freq = 500000.0 ** (-mx.arange(0, self.size // 2, dtype=mx.float32) / (self.size // 2))
        mx.eval(self.k, self.v)

    def turned(self, x, cos, sin):
        """Rotary positions by hand: mx.fast.rope takes one offset for all rows."""
        a, b = x[..., :self.size // 2], x[..., self.size // 2:]
        return self.mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1).astype(x.dtype)

    def run(self, row, ids, at):
        """`ids`: as many tokens for every row, to be written from the places `at` on; `row`: None = all rows, else only this one.
        Log-probabilities after the last token of each."""
        mx = self.mx
        count, long, first = len(ids), len(ids[0]), at[0]
        end = max(at) + long
        if end > PLACES:
            raise ValueError(f"context of {end} tokens")
        place = mx.array(at, dtype=mx.int32)[:, None] + mx.arange(long, dtype=mx.int32)[None]
        angle = place[:, None, :, None].astype(mx.float32) * self.freq
        cos, sin, where = mx.cos(angle), mx.sin(angle), place[:, None, :, None]
        mask = mx.arange(end, dtype=mx.int32)[None, None, None] <= where
        rows = slice(None) if row is None else slice(row, row + 1)
        x = self.net.model.tok_embeddings(mx.array(ids, dtype=mx.int32))
        for i, b in enumerate(self.net.model.encode_layers):
            q, k, v = (a.reshape(count, long, self.heads, self.size).transpose(0, 2, 1, 3) for a in b.mixed_qkv(b.norm1(x)).split(3, axis=2))
            q, k = self.turned(q, cos, sin), self.turned(k, cos, sin)
            if row is None:
                self.k[i] = mx.put_along_axis(self.k[i], where, k, axis=2)
                self.v[i] = mx.put_along_axis(self.v[i], where, v, axis=2)
            else:
                self.k[i][rows, :, first:end] = k
                self.v[i][rows, :, first:end] = v
            w = mx.fast.scaled_dot_product_attention(q, self.k[i][rows, :, :end], self.v[i][rows, :, :end], scale=b.scale, mask=mask)
            x = x + b.att_proj_linear(w.transpose(0, 2, 1, 3).reshape(count, long, -1))
            x = x + b._ff_block(b.norm2(x))
        out = self.net.lm_head(self.net.model.out_layer_norm(x[:, -1])).astype(mx.float32)
        out = out - mx.logsumexp(out, axis=-1, keepdims=True)
        mx.eval(out, *self.k, *self.v)
        return np.array(out)


def serve(net, ends, out):
    """Answers until every player has said goodbye with an empty message. A question is the place of its first token and the tokens;
    the answer is written into the player's row of `out`."""
    n, busy, left = len(ends), set(range(len(ends))), {}
    while True:
        for r in [r for r in busy if r not in left]:
            m = np.frombuffer(ends[r].recv_bytes(), np.int32)
            if len(m):
                left[r] = int(m[0]), m[1:].tolist()
            else:
                busy.discard(r)
        if not busy:
            return
        far = {r: left.pop(r) for r in list(left) if len(left[r][1]) > LONG}
        if left:                               # rows that ask nothing get a filler where their next token will be written anyway
            at = [left[r][0] if r in left else far[r][0] if r in far else 0 for r in range(n)]
            got = net.run(None, [[left[r][1][0]] if r in left else [0] for r in range(n)], at)
            for r in list(left):
                place, ids = left.pop(r)
                if len(ids) > 1:
                    left[r] = place + 1, ids[1:]
                else:
                    out[r] = got[r]
                    ends[r].send_bytes(b"1")
        for r, (place, ids) in far.items():    # after the others, because of the filler
            out[r] = net.run(r, [ids], [place])[0]
            ends[r].send_bytes(b"1")


class Row:
    """What live_solo.Plan needs of a model; `serve` does the computing. `words`: vocab, id, lh, rh, torch."""
    guide = 0

    def __init__(self, words, end, out):
        self.__dict__.update(words)
        self.np, self.n, self.end, self.out = np, 0, end, out

    def reset(self):
        self.n = 0

    def cut(self, n):
        self.n = n

    def feed(self, tokens):
        ids = [self.id[t] for t in tokens]
        self.end.send_bytes(np.array([self.n, *ids], np.int32).tobytes())
        self.end.recv_bytes()
        self.n += len(ids)
        return self.torch.from_numpy(self.out.copy())


def work(words, end, out, todo, done):
    """One player: takes windows (what to give back, the arguments of live_solo.sim_window after the model) until there is a None."""
    try:
        while (a := todo.get()) is not None:
            done.put((a[0], s.sim_window(Row(words, end, out), *a[1])))
    except BaseException as e:
        done.put((None, repr(e)))
        raise
    finally:
        end.send_bytes(b"")


def players(repo, name, shape, first, ends, todo, done):
    """A process with some of the players."""
    from multiprocessing import shared_memory

    import torch
    sys.path[:0] = [repo]
    from ariautils.tokenizer import AbsTokenizer
    torch.set_num_threads(1)
    tok = AbsTokenizer()
    vocab = [tok.decode([i])[0] for i in range(tok.vocab_size)]
    ids = {t: i for i, t in enumerate(vocab)}
    lh = [i for i, t in enumerate(vocab) if isinstance(t, tuple) and t[0] == h.INST[0]]
    words = {"vocab": vocab, "id": ids, "lh": lh, "rh": [ids[(h.INST[1], *vocab[i][1:])] for i in lh], "torch": torch}
    memory = shared_memory.SharedMemory(name=name)
    out = np.ndarray(shape, np.float32, memory.buf)
    threads = [threading.Thread(target=work, args=(words, e, out[first + i], todo, done)) for i, e in enumerate(ends)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def read_jobs(path):
    """Per weights the jobs still to be done: (out file, windows, seed, temperature string)."""
    by, songs = {}, {}
    with open(path) as f:
        lines = [x.split() for x in f if x.strip()]
    for weights, data, out, seed, temp in lines:
        if data not in songs:
            with open(data) as f:
                songs[data] = list(h.eval_windows(json.load(f)))
        if s.guide_of(temp):
            raise SystemExit(f"왼손 강조(열째 값)는 여러 구간 동시 연주에서 미지원: {temp}")
        if not (os.path.exists(out) and len(json.load(open(out))) == len(songs[data])):
            by.setdefault(weights, []).append((out, songs[data], int(seed), temp))
    return by


def keep(done, sizes, failed):
    """Writes every file as soon as all its windows are played."""
    got = {out: {} for out in sizes}
    for _ in range(sum(sizes.values())):
        at, row = done.get()
        if at is None:
            failed.append(row)
            print("실패:", row, flush=True)
            return
        out, k = at
        got[out][k] = row
        if len(got[out]) == sizes[out]:
            with open(out + ".part", "w") as f:
                json.dump([got[out][i] for i in range(sizes[out])], f)
            os.replace(out + ".part", out)
            print(os.path.basename(out), sizes[out], flush=True)


def main(repo, jobs, cost, rows=48, processes=8):
    from multiprocessing import shared_memory
    ctx, rows, processes = multiprocessing.get_context("spawn"), int(rows), int(processes)
    for weights, todos in read_jobs(jobs).items():
        t, net = time.time(), Net(repo, weights, rows)
        shape = rows, net.words
        memory = shared_memory.SharedMemory(create=True, size=rows * net.words * 4)
        out, todo, done, failed = np.ndarray(shape, np.float32, memory.buf), ctx.Queue(), ctx.Queue(), []
        for path, windows, seed, temp in todos:
            for k, (x, mid) in enumerate(windows):
                near = [n for n in x["notes"] if mid - h.PROMPT_MS - 60000 <= n[0] < mid + h.GEN_MS + 1000]
                todo.put(((path, k), (k, {"title": x["title"], "notes": near}, mid, seed, temp, cost)))
        for _ in range(rows):
            todo.put(None)
        pipes, cut = [ctx.Pipe() for _ in range(rows)], [round(i * rows / processes) for i in range(processes + 1)]
        ps = [ctx.Process(target=players, args=(repo, memory.name, shape, a, [p[1] for p in pipes[a:b]], todo, done), daemon=True) for a, b in zip(cut, cut[1:])]
        for p in ps:
            p.start()
        sizes = {path: len(windows) for path, windows, _, _ in todos}
        writer = threading.Thread(target=keep, args=(done, sizes, failed))
        writer.start()
        serve(net, [p[0] for p in pipes], out)
        writer.join()
        for p in ps:
            p.join()
        n = sum(sizes.values())
        print(f"{weights}: {n}구간, 구간당 {(time.time() - t) / n:.2f}초", flush=True)
        del out, net
        memory.close()
        memory.unlink()
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main(*sys.argv[1:])
