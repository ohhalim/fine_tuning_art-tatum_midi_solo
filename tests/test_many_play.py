import json
import multiprocessing
import os
import queue
import random
import sys
import tempfile
import threading
import unittest

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"), os.path.dirname(os.path.abspath(__file__))]
import live_solo as s
import many_play as m
import two_hand as h

try:
    import torch
except ImportError:
    torch = None
from test_two_hand import Fake

COST = "9.5,12.8,35,37"


def answer(seq, words):
    """Log-probabilities that depend on every token of the context and its place."""
    x = np.random.default_rng([len(seq), *seq]).normal(size=len(words)).astype(np.float32)
    x[words.index("<T>")] -= 2
    return x


class Words(Fake):
    def __init__(self):
        super().__init__()
        new = [x for v in range(10, 1000, 10) if (x := ("dur", v)) not in self.id]
        self.id.update({x: len(self.vocab) + i for i, x in enumerate(new)})
        self.vocab += new


class Alone(Words):
    """The model for one player."""

    def feed(self, tokens):
        super().feed(tokens)
        return torch.from_numpy(answer([self.id[t] for t in self.seq], self.vocab))


class Net:
    """The model with a row for every player; writes what it is given, fillers too, as the real cache does."""

    def __init__(self, rows, vocab):
        self.vocab, self.at, self.calls = vocab, np.zeros((rows, 3000), int), []

    def run(self, row, ids, at):
        self.calls.append((row, len(ids[0])))
        out = []
        for i, (x, n) in enumerate(zip(ids, at)):
            r = i if row is None else row
            self.at[r, n:n + len(x)] = x
            out.append(answer(self.at[r, :n + len(x)].tolist(), self.vocab))
        return np.array(out)


@unittest.skipUnless(torch, "torch missing")
class ManyPlayTest(unittest.TestCase):
    def windows(self, n):
        rng = random.Random(3)
        return [{"title": f"t{i}", "notes": h.order([[t, t + 300, rng.randrange(60, 66), 60, k] for k in (0, 1) for t in range(-9000, 27000, rng.choice((300, 450)))])} for i in range(n)]

    def test_every_player_hears_only_its_own_row(self):
        songs, fake, rows = self.windows(7), Words(), 3
        words = {k: getattr(fake, k) for k in ("vocab", "id", "lh", "rh", "torch")}
        temp = "1/1/0/70/0/0/0/60/30/0/16/1/1/0"
        alone = [s.sim_window(Alone(), k, x, 8000, 5, temp, COST) for k, x in enumerate(songs)]
        todo, done, net = queue.Queue(), queue.Queue(), Net(rows, fake.vocab)
        for k, x in enumerate(songs):
            todo.put((k, (k, x, 8000, 5, temp, COST)))
        for _ in range(rows):
            todo.put(None)
        pipes, out = [multiprocessing.Pipe() for _ in range(rows)], np.zeros((rows, len(fake.vocab)), np.float32)
        ts = [threading.Thread(target=m.work, args=(words, pipes[i][1], out[i], todo, done)) for i in range(rows)]
        for t in ts:
            t.start()
        m.serve(net, [p[0] for p in pipes], out)
        for t in ts:
            t.join()
        got = dict(done.get() for _ in songs)
        self.assertGreater(min(len(x["gen"]) for x in alone), 5)
        self.assertEqual([got[k] for k in range(len(songs))], alone)
        self.assertTrue(any(r is None for r, _ in net.calls))

    def test_a_player_that_fails_ends_the_run(self):
        pipe, done, todo = multiprocessing.Pipe(), queue.Queue(), queue.Queue()
        todo.put((0, ()))
        with self.assertRaises(TypeError):
            m.work({}, pipe[1], None, todo, done)
        self.assertEqual(pipe[0].recv_bytes(), b"")                              # serve is not left waiting
        failed = []
        m.keep(done, {"x": 3}, failed)
        self.assertEqual(len(failed), 1)

    def test_finished_files_are_not_played_again(self):
        with tempfile.TemporaryDirectory() as d:
            songs = [{"title": h.HELD[0], "notes": x["notes"], "at": [0]} for x in self.windows(2)]
            json.dump(songs, open(f"{d}/hands.json", "w"))
            json.dump([1] * len(list(h.eval_windows(songs))), open(f"{d}/a.json", "w"))
            json.dump([1], open(f"{d}/b.json", "w"))                             # cut short
            with open(f"{d}/jobs", "w") as f:
                f.writelines(f"w {d}/hands.json {d}/{x}.json {k} 1/1\n" for k, x in enumerate("abc"))
            self.assertEqual([x[0] for x in m.read_jobs(f"{d}/jobs")["w"]], [f"{d}/b.json", f"{d}/c.json"])
            with open(f"{d}/jobs", "w") as f:
                f.write(f"w {d}/hands.json {d}/c.json 1 1/1/0/0/0/0/0/0/0/1.5\n")
            with self.assertRaisesRegex(SystemExit, "미지원"):
                m.read_jobs(f"{d}/jobs")


if __name__ == "__main__":
    unittest.main()
