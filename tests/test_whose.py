"""Whether a model has learned the player (scripts/whose.py): recordings kept out in turn, and what is asked of the errors. No model."""
import contextlib
import io
import os
import random
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import personalize as p
import two_hand as h
import whose as w


def take(name, seed, seconds=200):
    r = random.Random(seed)
    left = [[t, t + 900, r.randrange(40, 55), 60, 0] for t in range(0, seconds * 1000, 1000)]
    return {"title": name, "notes": sorted(left + [[t, t + 150, r.randrange(65, 85), 70, 1] for t in range(100, seconds * 1000, 250)])}


def row(start, me, *others):
    return {"start": start, "me": me, "others": {f"p{i}": x for i, x in enumerate(others)}}


class WhoseTest(unittest.TestCase):
    def test_every_recording_is_kept_out_once(self):
        songs = [take(f"t{i}", i, 100 + 40 * i) for i in range(7)]
        out = w.rounds(w.groups(songs), random.Random(0))
        self.assertEqual(len(out), 4)
        self.assertEqual(sorted(x["title"] for r in out for g in r for x in g), sorted(x["title"] for x in songs))
        self.assertEqual(len(w.rounds(w.groups(songs[:3]), random.Random(0))), 3)

    def test_two_solos_over_one_left_hand_stay_together(self):
        a, b, c = take("a", 1), take("b", 2), take("c", 3)
        b["notes"] = sorted([n for n in a["notes"] if not n[4]] + [n for n in b["notes"] if n[4]])
        self.assertEqual(sorted(sorted(x["title"] for x in g) for g in w.groups([a, c, b])), [["a", "b"], ["c"]])
        b["notes"] = [n for n in b["notes"] if n[0] >= 60000]                                     # a part that begins elsewhere
        a["notes"] = [n for n in a["notes"] if n[0] < 150000]
        self.assertEqual(len(w.groups([a, b, c])), 2)
        c["notes"] = [n for n in c["notes"] if not n[4]][:5]                                      # next to nothing is like nothing
        self.assertEqual(len(w.groups([a, b, c])), 2)

    def test_a_cadence_does_not_make_two_tunes_one(self):
        a, b = take("a", 1), take("b", 2)
        here = [n for n in a["notes"] if not n[4] and 40000 <= n[0] < 60000]                      # twenty notes at the same time in both
        b["notes"] = sorted([n for n in b["notes"] if n[4] or not 40000 <= n[0] < 60000] + here)
        self.assertEqual(len(w.groups([a, b])), 2)
        still = [{"title": x, "notes": [[t, t + 200, 40 + t // 250 % 2 * k, 60, 0] for t in range(0, 600000, 250)]} for k, x in ((5, "a"), (7, "b"))]
        t = time.time()
        self.assertEqual(len(w.groups(still)), 2)                                                 # two notes in turn for ten minutes
        self.assertLess(time.time() - t, 5)

    def test_verdict(self):
        good = w.verdict([row(5.0, 4.8 + i / 100, 4.9, 4.95) for i in range(8)])
        self.assertTrue(good["pass"])
        self.assertAlmostEqual(good["more"], 4.925 - 4.835, places=6)
        # as good as another pianist's lesson: it has learned to play over chords, not who plays
        same = w.verdict([row(5.0, 4.8, 4.8, 4.81)] * 8)
        self.assertEqual(same["tests"], {"gain": True, "every": False, "more": False, "most": True})
        # one recording that carries the rest
        one = w.verdict([row(5.0, 3.0, 5.0, 5.0)] + [row(5.0, 5.01, 5.0, 5.0)] * 7)
        self.assertEqual(one["tests"], {"gain": False, "every": True, "more": True, "most": False})
        self.assertFalse(w.verdict([row(5.0, 5.1, 5.2, 5.2)] * 8)["pass"])                      # better than the others, worse than the start
        two = w.verdict([row(5.0, 3.0, 5.0, 5.0)] * 2 + [row(5.0, 5.01, 5.0, 5.0)] * 6)            # missed by one draw in ten
        self.assertEqual((two["tests"]["gain"], two["low"] < 0 < two["high"]), (False, True))
        self.assertFalse(w.verdict([row(5.0, 4.5, 4.9, 4.9)] * 5 + [row(5.0, 4.95, 4.9, 4.9)] * 3)["tests"]["most"])
        for v in (good, one):
            with contextlib.redirect_stdout(io.StringIO()) as f:
                w.say(v)
            self.assertIn("나를 배웠음" if v["pass"] else "말할 수 없음", f.getvalue())

    def test_rounds_from_lessons_to_rows(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        songs, base, taught, worn = [take(f"own t{i}", i) for i in range(5)], [{"title": "x", "artist": "y", "notes": take("x", 99)["notes"]}], [], []

        def train(run):
            taught.append(run)
            data, t = p.read(f"{run}/data.json"), p.read(f"{run}/test.json")["own"]
            self.assertFalse({x["title"] for x in data if x["artist"] == "me"} & {x["title"] for x in t})
            plan = p.read(f"{run}/plan.json")
            self.assertAlmostEqual(plan["share"], p.SHARE, delta=.1)
            self.assertEqual((plan["adapter"], plan["teacher"], plan["updates"], plan["lr"]), ("start.pt", "start.pt", p.UPDATES, p.LR))
            p.put(f"{run}/lora_{p.UPDATES}.pt", "x")
            if len(taught) == 2:                                                                  # cut off while the adapter was written
                raise SystemExit("단계 실패")
            p.save(f"{run}/train.json", {"heldout": {str(p.UPDATES): {}}})
        by = {"start.pt": 5.0, f"lora_{p.UPDATES}.pt": 4.0, "a.pt": 4.5, "b.pt": 4.7}
        with mock.patch.object(w.h, "Model"), mock.patch.object(p, "wear", lambda m, path: worn.append(os.path.basename(path))), \
                mock.patch.object(w, "error", lambda m, notes: (by[worn[-1]] * 10 + notes[0][0], 10)), mock.patch.object(p, "NEED", 1):
            ask = lambda: w.check(songs, d, base, {"adapter": "start.pt", "teacher": "start.pt", "keys": 1}, {"a": "a.pt", "b": "b.pt"}, train, log=lambda x: None)      # noqa: E731
            with self.assertRaises(SystemExit) as e:
                ask()
            self.assertNotIsInstance(e.exception, w.Unknown)
            rows = ask()
            self.assertEqual((len(rows), len(taught)), (5, 5))
            late = [sum(y["notes"][0][0] for y in p.pieces(x)) / 10 / len(p.pieces(x)) for x in songs]            # every part of a recording counts
            self.assertGreater(late[0], 1000)
            for x, z in zip(rows, late):
                for got, e in ((x["start"], 5.0), (x["me"], 4.0), (x["others"]["a"], 4.5), (x["others"]["b"], 4.7)):
                    self.assertAlmostEqual(got, e + z, places=6)
            n = len(worn)
            self.assertEqual(ask(), rows)                                                         # stopped and started again: nothing twice
            self.assertEqual((len(worn), len(taught)), (n, 5))
            quiet = [{**x, "notes": [n for n in x["notes"] if not n[4] or n[0] < 5000]} for x in songs[2:]]
            for few in (songs[:2], songs[:2] + quiet):
                self.assertRaisesRegex(w.Unknown, " 2묶음.*3묶음 이상", w.check, few, d + "/x", base, {}, {}, train)

    def test_what_cannot_be_told_and_what_failed(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        with mock.patch.object(w, "judge", side_effect=w.Unknown("녹음 2개")):
            w.inside(f"{d}/a.json")
        self.assertEqual(p.read(f"{d}/a.json"), {"pass": None, "why": "녹음 2개"})
        with mock.patch.object(w, "judge", side_effect=SystemExit("단계 실패")):
            self.assertRaises(SystemExit, w.inside, f"{d}/b.json")
        self.assertFalse(os.path.exists(f"{d}/b.json"))

    def test_without_recordings_it_does_not_wait_for_the_gpu(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        with mock.patch.object(p, "Place", lambda: self.place(d)), mock.patch.object(p, "gpu", side_effect=AssertionError("GPU를 기다림")):
            self.assertRaisesRegex(w.Unknown, "읽어 둔 녹음 없음", w.run)
            p.save(self.place(d).own, {"train": [take("own t0", 0)], "test": []})
            self.assertRaisesRegex(AssertionError, "GPU를 기다림", w.run)

    @staticmethod
    def place(d, make=p.Place):
        return make(d)

    def test_what_is_judged(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        c, asked = p.Place(d), []
        p.save(f"{d}/data.json", [{"title": "x"}])
        used = lambda prev: mock.patch.object(p, "in_use", lambda c: ("now", f"{d}/now.pt", {"keys": 1}, prev, f"{d}/data.json"))      # noqa: E731
        took = lambda *a: asked.append(a) or [row(5.0, 4.5, 4.9, 4.9)] * 4                                                           # noqa: E731
        takes = [take(f"own t{i}", i) for i in range(4)]
        p.save(c.own, {"train": takes[:2], "test": takes[2:3]})
        with mock.patch.object(w, "check", took), mock.patch.object(p, "Place", lambda: c), used({"teacher": f"{d}/first.pt"}):
            for has, start in (((), None), (("a",), "first.pt"), (("a", "b"), None), (("a", "b"), "now.pt")):           # to be installed: no verdict, and no "unknown"
                shutil.rmtree(f"{d}/others", ignore_errors=True)
                for x in has:
                    p.put(f"{d}/others/{x}.pt", "x")
                if start:
                    p.put(f"{d}/others/start.txt", f"{d}/{start}\n")
                with self.assertRaisesRegex(SystemExit, "비교 모델") as e:
                    w.inside(f"{d}/v.json")
                self.assertNotIsInstance(e.exception, w.Unknown)
            p.put(f"{d}/others/start.txt", f"{d}/first.pt\n")
            w.inside(f"{d}/v.json")
            self.assertTrue(p.read(f"{d}/v.json")["pass"])
            songs, folder, base, start, others, _ = asked[0]
            self.assertEqual([x["title"] for x in songs], ["own t0", "own t1", "own t2"])
            self.assertEqual((base, start["adapter"], start["teacher"], others), ([{"title": "x"}], f"{d}/first.pt", f"{d}/first.pt", {x: f"{d}/others/{x}.pt" for x in "ab"}))
            w.judge(c)
            p.save(c.own, {"train": takes[:2], "test": takes[2:]})
            w.judge(c)
            self.assertEqual([x[1] == folder for x in asked], [True, True, False])                # one more recording, another verdict
        p.put(f"{d}/others/start.txt", f"{d}/now.pt\n")
        with mock.patch.object(w, "check", took), used(None):                                     # the first time there is no teacher yet
            w.judge(c)
            self.assertEqual(asked[-1][3]["adapter"], f"{d}/now.pt")

    def test_error_is_that_of_pitch_and_time(self):
        import torch
        notes = take("a", 1, 12)["notes"]
        toks = h.to_tokens(*h.window(notes, None, start=0))
        vocab = sorted(set(toks) | {(h.INST[1], q, 70) for q in range(60, 90)} | {(h.INST[1], 70, 50)}, key=str)
        table = torch.randn(len(vocab), len(vocab), generator=torch.Generator().manual_seed(0))
        rh = [i for i, t in enumerate(vocab) if isinstance(t, tuple) and t[0] == h.INST[1]]
        m = mock.Mock(torch=torch, dev="cpu", ids=lambda ts: [vocab.index(t) for t in ts], net=lambda x: table[x],
                      rh_t=torch.tensor(rh), rh_p=torch.tensor([vocab[i][1] for i in rh]))
        lp, want, n = torch.log_softmax(table, -1), 0.0, 0
        for i, t in enumerate(toks):
            if i > 2 and isinstance(t, tuple) and t[0] == h.INST[1]:
                row_ = lp[vocab.index(toks[i - 1])]
                want -= torch.logsumexp(row_[[k for k in rh if vocab[k][1] == t[1]]], 0) - torch.logsumexp(row_[rh], 0) + lp[vocab.index(t), vocab.index(toks[i + 1])]
                n += 1
        e, k = w.error(m, notes)
        self.assertEqual(k, n)
        self.assertAlmostEqual(e, float(want), places=2)

    def test_it_listens_to_a_stop(self):
        with mock.patch.object(p, "tidy") as t, mock.patch.object(w, "inside", side_effect=lambda out: self.assertTrue(t.called)):
            w.main("inside", "x")


if __name__ == "__main__":
    unittest.main()
