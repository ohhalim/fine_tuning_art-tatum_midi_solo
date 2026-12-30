import contextlib
import inspect
import io
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"), os.path.dirname(os.path.abspath(__file__))]
import live_solo as s
import personalize as p
import two_hand as h

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:
    torch = None
LAYERS = ("0_att_proj_linear", "1_mixed_qkv")
NAMES = {k: "model.encode_layers." + k.replace("_", ".", 1) + ".weight" for k in LAYERS}
JUDGED = p.judged                                                                  # setUp puts a stand-in in its place


def session(path, marks, seconds=400, hold=30):
    left = [a for t in range(0, seconds * 1000, 1000) for a in (("on", t, 48, 60), ("off", t + 400, 48, 0))]
    right = [[t + hold, t, t + 100, 72 + t // 200 % 5, 70, 1] for t in range(100, seconds * 1000, 200)]
    p.save(path, {"left": left, "right": right, "marks": marks})


class Tiny(p.Dry):
    """Stand-ins whose weights are real, two small layers, so that the next round can check the link again."""

    def __init__(self, c, stop=None, ce=2.86, lean=0.40):
        self.c, self.stop, self.calls = c, stop, []
        self.held = {0: (2.87, 0.40, 1.90), 150: (ce, lean, 1.80), 300: (ce + 0.02, lean, 1.85)}

    def did(self, name):
        self.calls.append(name)
        if name == self.stop:
            self.stop = None
            raise KeyboardInterrupt

    def train(self, run, plan):
        self.did("train")
        super().train(run, plan)
        for u in (150, 300):
            adapter(run, u, seed=u + len(os.listdir(os.path.dirname(run))))

    def ce(self, run):
        self.did("ce")
        super().ce(run)

    def merge(self, run, lora, out):
        self.did("merge")
        merged(self.c.base, lora, out)

    def gen(self, run, weights, songs, out, seed):
        self.did("gen")
        p.save(out, [])


def adapter(folder, n, seed=1):
    os.makedirs(folder, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    torch.save({"lora": {f"{k}.{x}": torch.randn(*((2, 6) if x == "A" else (6, 2)), generator=g) / 10 for k in LAYERS for x in "AB"}, "vec": {}}, f"{folder}/lora_{n}.pt")
    return f"{folder}/lora_{n}.pt"


def tune(minutes, seed):
    """Both hands: a chord note every half second and six notes a second over it."""
    rng = random.Random(seed)
    return h.order([[t, t + 300, rng.randrange(40, 55), 60, 0] for t in range(0, minutes * 60000, 500)] +
                   [[t, t + 140, rng.randrange(65, 85), 70, 1] for t in range(20, minutes * 60000, 160)])


def merged(base, lora, out):
    w, sd = load_file(base), torch.load(lora)["lora"]
    save_file({NAMES[k]: w[NAMES[k]] + sd[k + ".B"] @ sd[k + ".A"] for k in LAYERS}, out)
    return out


@unittest.skipUnless(torch, "torch missing")
class PersonalizeTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        d = self.d = t.name
        self.c = p.Place(d, f"{d}/sessions", f"{d}/lock", f"{d}/base.safetensors", d)
        save_file({k: torch.randn(6, 6, generator=torch.Generator().manual_seed(0)) for k in NAMES.values()}, self.c.base)
        self.old = merged(self.c.base, adapter(f"{d}/m0", 10), f"{d}/m0/merged_10.safetensors")
        p.put(self.c.best, self.old + "\n")
        notes = [[i * 120, i * 120 + 100, 48 if i % 3 == 0 else 72 + i % 7, 60, int(i % 3 > 0)] for i in range(9000)]
        p.save(self.c.songs, [{"title": "Tune", "held": False, "notes": notes}, {"title": h.HELD[0], "held": True, "notes": notes[:900]}])
        p.save(f"{d}/m0/train.json", {"songs": 1, "live_lengths": 1, "heldout": {"0": {"true_lh": {"rh": 2.9}}}})
        self.ok, self.late = True, 0.0
        self.patch(p, "judged", lambda c, run, who, weights, plays: {"refused": self.late, **{k: {"pass": self.ok, "windows": 0, "empty": 0, "sets": {"gen": {
            "share_inside": dict.fromkeys(("harmony", "melody", "beat", "loop"), 0.9), "taste_share": 0}}, "own_copied": 0.0} for k, _ in plays}})

    def patch(self, *a):
        m = mock.patch.object(*a)
        m.start()
        self.addCleanup(m.stop)

    def marks(self, k, name="a", seconds=400):
        session(f"{self.c.sessions}/{name}.json", [17000 * (i + 1) for i in range(k)], seconds)

    def recordings(self, names, seed=0, minutes=3):
        """own.json as own_playing.py writes it, the last one kept for testing."""
        x = [{"title": f"own {n}", "artist": "me", "notes": tune(minutes, seed + i)} for i, n in enumerate(names)]
        p.save(self.c.own, {"train": x[:-1], "test": x[-1:]})

    def go(self, r):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            p.personalize(self.c, r)
        return out.getvalue()

    # ---------- the link between weights and adapter

    def test_adapter_is_found_and_checked(self):
        self.assertEqual(p.adapter_of(self.old, self.c.base), f"{self.d}/m0/lora_10.pt")
        adapter(f"{self.d}/m0", 10, seed=7)                                         # right name, wrong adapter
        with self.assertRaisesRegex(SystemExit, "만든 어댑터가 아님"):
            p.adapter_of(self.old, self.c.base)
        os.remove(f"{self.d}/m0/lora_10.pt")
        with self.assertRaisesRegex(SystemExit, "찾지 못해"):
            p.adapter_of(self.old, self.c.base)

    @unittest.skipUnless(os.path.isdir(f"{p.ARIA}/aria"), "Aria repository missing")
    def test_merge_writes_the_adapter_into_the_file(self):
        """The real merge on a two-layer base with the full vocabulary: the file finds its adapter under any name."""
        base, g = f"{self.d}/small.safetensors", torch.Generator().manual_seed(0)
        save_file({**load_file(self.c.base), **{k: torch.randn(17727, 6, generator=g) for k in ("model.tok_embeddings.weight", "lm_head.weight")}}, base)
        sd = torch.load(adapter(f"{self.d}/m2", 5))
        torch.save({**sd, "vec": {"inp": torch.ones(6), "out": torch.ones(6), "pitch": torch.zeros(128, 6), "vel": torch.zeros(13, 6)}}, f"{self.d}/m2/lora_5.pt")
        with contextlib.redirect_stdout(io.StringIO()):
            s.merge(base, f"{self.d}/m2/lora_5.pt", f"{p.ARIA}/aria", f"{self.d}/any.safetensors")
        self.assertEqual(p.adapter_of(f"{self.d}/any.safetensors", base), f"{self.d}/m2/lora_5.pt")

    def test_wrong_training_data_is_noticed(self):
        p.save(f"{self.d}/plain.json", [{"title": x, "held": False, "notes": []} for x in "abc"])
        with mock.patch.dict(os.environ, {"DATA": "plain"}), self.assertRaisesRegex(SystemExit, "학습 자료가 아님"):
            p.in_use(self.c)
        self.assertEqual(p.in_use(self.c)[4], self.c.songs)

    def test_model_that_learned_the_guide_brings_its_songs_and_changes_of_key(self):
        """The log of distill.py follow names its file and has neither the number of songs nor `keys`."""
        p.save(f"{self.d}/plain3.json", p.read(self.c.songs))
        p.save(f"{self.d}/m0/train.json", {"guide": 0.5, "files": f"{self.d}/plain3.json", "heldout": {"0": {"kl": 0.04}}})
        self.marks(9)
        with contextlib.redirect_stdout(io.StringIO()):
            plan = p.read(p.collect(self.c) + "/plan.json")
        self.assertEqual((plan["data"], plan["keys"], plan["teacher"]), (f"{self.d}/plain3.json", 1, f"{self.d}/m0/lora_10.pt"))

    def test_model_that_learned_from_pairs_keeps_the_songs_of_the_one_before(self):
        """The log of contrast.py names no songs; without the step back the judge's songs would be taken for its training data."""
        p.save(f"{self.d}/plain3.json", p.read(self.c.songs))
        p.save(f"{self.d}/before/train.json", {"guide": 0.5, "files": f"{self.d}/plain3.json", "heldout": {"0": {"kl": 0.04}}})
        p.save(f"{self.d}/m0/train.json", {"init": f"{self.d}/before/lora_5.pt", "pairs": [9, 1], "heldout": {"0": {"wins": 0.5}}})
        self.marks(9)
        with contextlib.redirect_stdout(io.StringIO()):
            plan = p.read(p.collect(self.c) + "/plan.json")
        self.assertEqual((plan["data"], plan["keys"], plan["teacher"]), (f"{self.d}/plain3.json", 1, f"{self.d}/m0/lora_10.pt"))

    def test_model_that_learned_from_pairs_twice_keeps_the_songs_of_the_first(self):
        p.save(f"{self.d}/plain3.json", p.read(self.c.songs))
        p.save(f"{self.d}/first/train.json", {"guide": 0.5, "files": f"{self.d}/plain3.json", "heldout": {"0": {"kl": 0.04}}})
        p.save(f"{self.d}/before/train.json", {"init": f"{self.d}/first/lora_5.pt", "pairs": [9, 1], "heldout": {"0": {"wins": 0.5}}})
        p.save(f"{self.d}/m0/train.json", {"init": f"{self.d}/before/lora_7.pt", "pairs": [8, 2], "heldout": {"0": {"wins": 0.6}}})
        _, _, log, _, data = p.in_use(self.c)
        self.assertEqual((data, log["guide"], log["heldout"]), (f"{self.d}/plain3.json", 0.5, {"0": {"wins": 0.6}}))

    def test_models_taught_another_way_of_hearing_are_refused(self):
        p.save(f"{self.d}/m0/train.json", {"songs": 1, "lag": 150})
        with self.assertRaisesRegex(SystemExit, "미지원"):
            p.in_use(self.c)

    # ---------- training data

    def test_too_few_marks_stop_before_anything_is_made(self):
        for k in (0, 1, 2, 8):                                                      # of eight the fifth is held out, seven are left
            if k:
                self.marks(k)
            r = Tiny(self.c)
            with self.assertRaisesRegex(SystemExit, f"표시한 구간 부족: 새 학습 구간 {min(k, 7)}개, 필요 8개"):
                self.go(r)
            self.assertEqual(r.calls, [])
            self.assertFalse(os.path.exists(f"{self.d}/personal"))
        self.marks(9)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(os.path.exists(p.collect(self.c) + "/plan.json"))

    def test_stretches_get_their_share_and_the_held_out_ones_stay_out(self):
        self.marks(12)
        with contextlib.redirect_stdout(io.StringIO()):
            run = p.collect(self.c)
        songs, plan, test = p.read(f"{run}/data.json"), p.read(f"{run}/plan.json"), p.read(f"{run}/test.json")
        me = [x for x in songs if x.get("artist") == "me"]
        share = sum(len(x["notes"]) for x in me) / sum(len(x["notes"]) for x in songs if not p.j.held(x))
        self.assertAlmostEqual(share, p.SHARE, delta=0.02)
        self.assertAlmostEqual(share, plan["share"])
        self.assertEqual((len(plan["train"]), len(plan["test"]), len(test["liked"])), (10, 2, 2))
        self.assertEqual({x["title"] for x in me}, set(plan["train"]))
        taught = {tuple(n) for x in me for n in x["notes"]}
        self.assertFalse(taught & {tuple(n) for k in test for x in test[k] for n in x["notes"]})      # not one common note
        self.assertTrue(test["rest"])
        self.assertTrue(all(n[0] % 200 == 100 for x in me for n in x["notes"] if n[4]))               # place in the music, not + 30

    def test_mixed_repeats_the_songs_when_there_is_much_to_learn(self):
        def song(n, who):
            return {"title": who, "notes": [0] * n}
        for n in (50, 5000, 40000):
            got, share = p.mixed([song(10000, "Tune"), song(500, h.HELD[0])], [song(n, "x")])
            self.assertAlmostEqual(share, p.SHARE, delta=0.06)
            self.assertAlmostEqual(share, sum(len(x["notes"]) for x in got if x["title"] == "x") / sum(len(x["notes"]) for x in got if not p.j.held(x)))

    def test_gaps_avoid_marked_music(self):
        d = {"left": [["on", 0, 40, 60], ["off", 100000, 40, 0]], "right": [], "marks": [50000, 60000]}
        got = p.gaps(d)
        self.assertEqual(got, [16000, 32000, 76000, 92000])
        self.assertTrue(all(g <= m - p.SPAN or g - p.SPAN >= m for g in got for m in d["marks"]))

    # ---------- the loop

    def test_replace_then_wait_for_new_marks_then_undo(self):
        self.marks(12)
        r = Tiny(self.c)
        self.assertIn("새 모델로 교체", self.go(r))
        self.assertEqual(r.calls, ["train", "ce", "merge", "gen", "gen"])
        new = self.c.current()
        self.assertEqual(os.path.basename(new), "merged_300.safetensors")              # the last one, though 150 did better on the marked music
        self.assertFalse(os.path.exists(self.c.lock))
        with self.assertRaisesRegex(SystemExit, "지난 개인화 뒤"):
            self.go(r)
        with contextlib.redirect_stdout(io.StringIO()):
            p.undo(self.c)
        self.assertEqual(self.c.current(), self.old)
        self.assertIn("지금은 기존 모델 사용 중", self.go(r))                            # an undone replacement does not come back by itself
        self.assertEqual((self.c.current(), len(r.calls)), (self.old, 5))
        with contextlib.redirect_stdout(io.StringIO()):
            p.undo(self.c)
        self.assertEqual(self.c.current(), new)

    def test_new_model_is_played_like_the_one_it_comes_from_and_undo_brings_the_setting_back(self):
        temp = "0.7-0.9/0.6-0.9/0/70/0/0/0/60/30/0/16/0.2-1/0.65-1"
        p.put(os.path.dirname(self.old) + "/temp.txt", temp + "\n")
        self.marks(12)
        self.go(Tiny(self.c))
        self.assertNotEqual(self.c.current(), self.old)
        self.assertEqual(s.setting(self.c.current()), temp)
        p.put(os.path.dirname(self.c.current()) + "/temp.txt", "0.8\n")
        with contextlib.redirect_stdout(io.StringIO()):
            p.undo(self.c)
        self.assertEqual((self.c.current(), s.setting(self.c.current())), (self.old, temp))

    def test_second_round_keeps_the_sides_the_songs_and_the_first_error(self):
        self.marks(12)
        self.go(Tiny(self.c))
        first = p.read(os.path.dirname(self.c.current()) + "/plan.json")
        self.marks(12, "b")
        self.assertIn("새 모델로 교체", self.go(Tiny(self.c, ce=2.915)))                # 2.87 at first + .05
        second = p.read(os.path.dirname(self.c.current()) + "/plan.json")
        self.assertLess(set(first["train"]), set(second["train"]))
        self.assertLess(set(first["test"]), set(second["test"]))
        self.assertEqual((second["data"], second["anchor"]["true_lh"]["rh"]), (self.c.songs, 2.87))
        self.assertEqual((first["teacher"], second["teacher"]), (f"{self.d}/m0/lora_10.pt",) * 2)      # held to the first model, not to the last
        self.assertNotEqual(second["adapter"], second["teacher"])
        self.marks(12, "c")
        now = self.c.current()
        self.go(Tiny(self.c, ce=2.925))
        self.assertEqual(self.c.current(), now)

    def test_worse_models_are_not_used(self):
        self.marks(12)
        r = Tiny(self.c, ce=2.93)
        self.assertIn("조건 미달", self.go(r))
        self.assertEqual((r.calls, self.c.current()), (["train", "ce"], self.old))
        self.assertFalse(os.path.exists(f"{self.c.root}/new.txt"))                  # it was never put together
        self.marks(13)
        self.ok = False
        said = self.go(Tiny(self.c))
        self.assertIn("조건 미달", said)
        self.assertIn("play.sh new", said)
        self.assertEqual(self.c.current(), self.old)
        with open(f"{self.c.root}/new.txt") as f:
            self.assertRegex(f.read(), r"/merged_\d+\.safetensors\n$")               # it can still be tried
        self.assertFalse(os.path.exists(self.c.previous))

    def test_model_that_stops_following_the_left_hand_is_not_used(self):
        self.marks(12)
        r = Tiny(self.c, ce=2.80, lean=0.30)                                        # a lower error, as when the guide is forgotten
        self.assertIn("조건 미달", self.go(r))
        self.assertEqual((r.calls, self.c.current()), (["train", "ce"], self.old))
        self.marks(13)
        r.held[150] = (2.90, 0.32, 1.95)                                            # the last one no longer follows, this one still does
        self.go(r)
        self.assertEqual(os.path.basename(self.c.current()), "merged_150.safetensors")

    def test_held_chords_count_as_much_as_performed_left_hands(self):
        def report(harmony, songs=True):
            inside = {"harmony": harmony, "melody": 0.8, "beat": 0.5, "loop": 0.6}
            return {"songs": {"pass": songs, "own_copied": 0.05}, "chords": {"pass": False, "empty": 0, "own_copied": 0.05, "sets": {"gen": {"share_inside": inside}}}}
        self.assertTrue(p.passed(report(0.83)))
        self.assertFalse(p.passed(report(0.59)))
        self.assertFalse(p.passed(report(0.83, songs=False)))

    # ---------- the player's own recordings

    def test_recordings_are_no_proof_of_a_move_toward_the_marks(self):
        """One marked stretch is learned, none is kept out: the gain on the kept recording says nothing about marks."""
        self.marks(1)
        self.recordings(("a", "b", "c"), minutes=5)
        out = self.go(Tiny(self.c))
        rep = p.read(os.path.dirname(self.c.current()) + "/report.json")
        self.assertEqual((rep["move"]["liked"]["n"], rep["move"]["moved"]), (0, None))
        self.assertGreater(rep["move"]["own"]["n"], 4)
        self.assertGreater(rep["move"]["rest"]["n"], 4)
        self.assertIn("직접 친 녹음", out)
        self.assertNotIn("표시한 쪽으로 이동: 확인", out)

    def test_a_model_that_has_not_learned_the_player_is_not_used(self):
        import whose
        row = lambda me: {"start": 5.0, "me": me, "others": {"x": 4.8, "y": 4.8}}                     # noqa: E731
        for name, v, used in (("other", whose.verdict([row(4.8)] * 8), False), ("me", whose.verdict([row(4.6)] * 8), True), ("unknown", {"pass": None, "why": "녹음 2개뿐"}, True)):
            with self.subTest(name):
                self.recordings([f"{name} {i}" for i in range(4)], seed=sum(map(ord, name)), minutes=5)
                r, before = Tiny(self.c), self.c.current()
                r.whose = lambda run: p.save(f"{run}/whose.json", v)
                out = self.go(r)
                self.assertEqual((self.c.current() != before, "gen" in r.calls, "merge" in r.calls), (used, used, used))
                self.assertIn({"other": "말할 수 없음", "me": "나를 배웠음", "unknown": "확인하지 못함: 녹음 2개뿐"}[name], out)
                self.assertIn("교체. 되돌리기" if used else "기존 모델 유지", out)

    def test_recordings_too_few_to_keep_one_are_still_asked_about(self):
        self.marks(12)
        x = {"title": "own a", "artist": "me", "notes": tune(3, 0)}
        p.save(self.c.own, {"train": [x], "test": []})
        asked, r = [], Tiny(self.c)
        r.whose = lambda run: asked.append(run) or p.save(f"{run}/whose.json", {"pass": None, "why": "녹음 1묶음"})
        self.assertIn("확인하지 못함: 녹음 1묶음", self.go(r))
        self.assertEqual(len(asked), 1)

    def test_nothing_is_learned_before_there_is_something_to_compare_with(self):
        self.recordings([f"t {i}" for i in range(4)], minutes=5)
        r = Tiny(self.c)
        r.ready = lambda c, first: p.Real().ready(c, first)
        with self.assertRaisesRegex(SystemExit, "비교 모델"):
            self.go(r)
        self.assertEqual(r.calls, [])
        for x in "ab":
            p.put(f"{self.d}/others/{x}.pt", "x")
        p.put(f"{self.d}/others/start.txt", f"{self.d}/m0/lora_10.pt\n")
        self.assertIn("교체. 되돌리기", self.go(r))

    def test_the_check_is_a_step_of_its_own(self):
        with mock.patch.object(p, "step") as step:
            p.Real().whose("/run")
        step.assert_called_once_with("/run/whose.log", "scripts/whose.py", "inside", "/run/whose.json")

    def test_a_step_is_asked_to_stop_and_may_tidy_up(self):
        log = f"{self.d}/log"
        p.put(f"{self.d}/child.py", "import signal, sys, time\nsignal.signal(signal.SIGTERM, lambda *_: (print('tidied'), sys.exit()))\nprint('ready')\ntime.sleep(60)\n")

        class Stopped(subprocess.Popen):
            def wait(self, timeout=None):
                if timeout is None:
                    while "ready" not in open(log).read():
                        time.sleep(.02)
                    raise KeyboardInterrupt
                return super().wait(timeout)
        with mock.patch.object(p.subprocess, "Popen", Stopped), self.assertRaises(KeyboardInterrupt):
            p.step(log, f"{self.d}/child.py", "x")
        self.assertIn("tidied", open(log).read())

    def test_a_kept_recording_may_end_with_the_right_hand_alone(self):
        class M:
            torch, net = torch, mock.Mock()

            def ce(self, tokens):
                return torch.ones(len(tokens) - 3)
        x = {"title": "own a", "notes": [n for n in tune(4, 0) if n[4] or n[0] < 60000]}
        self.assertEqual(set(p.stretch_ce(M(), p.pieces(x))), {1.0})

    def test_trial_never_reads_what_the_player_recorded_and_takes_songs_as_recordings_when_asked(self):
        """From MIDI files to the replacement."""
        p.save(self.c.songs, [{"title": f"Tune {i}", "held": False, "notes": tune(4, i)} for i in range(5)] + [{"title": h.HELD[0], "held": True, "notes": tune(1, 9)}])
        p.save(f"{self.d}/m0/train.json", {"songs": 5, "heldout": {"0": {"true_lh": {"rh": 2.9}}}})
        self.marks(12)
        self.recordings(("mine 1", "mine 2", "mine 3"), minutes=5)
        r, place = Tiny(self.c), dict(vars(self.c))
        with contextlib.redirect_stdout(io.StringIO()):
            p.trial(self.c, r, own=True, adopting=True)
        run = os.path.dirname(self.c.current())
        plan, test = p.read(f"{run}/plan.json"), p.read(f"{run}/test.json")
        self.assertEqual(sorted(plan["train"] + sorted(set(plan["test"]))), [f"own take0{i}" for i in range(1, 6)])
        self.assertEqual((test["liked"], test["rest"], r.calls), ([], [], ["train", "ce", "merge", "gen", "gen"]))
        self.assertEqual({x["title"] for x in test["own"]}, set(plan["test"]))
        a, b = ({(n[2], n[3], n[4]) for x in songs for n in x["notes"]} for songs in (p.read(self.c.songs)[:5], [x for x in p.read(f"{run}/data.json") if x.get("artist") == "me"] + test["own"]))
        self.assertEqual(a, b)                                                      # the hand of every note has survived
        with contextlib.redirect_stdout(io.StringIO()):
            p.undo(self.c)
        self.c.sessions, self.c.own = place["sessions"], place["own"]
        with mock.patch.object(r, "gen", lambda run, w, songs, out, seed: p.save(out, [])), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(SystemExit, "새 학습 구간 0개"):                    # a virtual player without a mark
            p.trial(self.c, r)

    def test_best_changed_by_somebody_else_is_left_alone(self):
        self.marks(12)
        r = Tiny(self.c)
        r.did = lambda _: p.put(self.c.best, "/other/merged_1.safetensors\n")
        self.assertIn("교체하지 않음", self.go(r))
        self.assertEqual(self.c.current(), "/other/merged_1.safetensors")
        with self.assertRaisesRegex(SystemExit, "되돌릴 교체 없음"):
            p.undo(self.c)
        p.put(self.c.best, self.old + "\n")                                           # an hour of work is not lost
        r = Tiny(self.c)
        self.assertIn("새 모델로 교체", self.go(r))
        self.assertEqual(r.calls, [])

    def test_interrupted_steps_are_repeated_and_finished_ones_are_not(self):
        self.marks(12)
        for stop, first, rest in (("train", ["train"], ["train", "ce", "merge", "gen", "gen"]), ("ce", ["train", "ce"], ["ce", "merge", "gen", "gen"]),
                                  ("gen", ["train", "ce", "merge", "gen"], ["gen", "gen"])):
            self.marks(12 if stop == "train" else 13 if stop == "ce" else 14)
            r = Tiny(self.c, stop)
            with self.assertRaises(KeyboardInterrupt):
                self.go(r)
            self.assertFalse(os.path.exists(self.c.lock))
            self.assertEqual((r.calls, self.c.current()), (first, self.old))
            r.calls = []
            self.go(r)
            self.assertEqual(r.calls, rest)
            self.assertNotEqual(self.c.current(), self.old)
            p.put(self.c.best, self.old + "\n")

    def test_model_in_use_is_played_for_comparison_only_without_a_player_and_once(self):
        self.marks(12)
        r = Tiny(self.c)
        with contextlib.redirect_stdout(io.StringIO()):
            p.personalize(self.c, r, trial=True)
        self.assertEqual((r.calls.count("gen"), self.c.current()), (4, self.old))    # two kinds of left hand, new and old
        r.calls = []
        out = self.go(r)                                                            # the player's run finds what the old one has played
        self.assertEqual(r.calls.count("gen"), 2)
        self.assertIn("기존 코드 왼손", out)

    def test_scores_taken_while_the_machine_was_busy_are_thrown_away(self):
        self.marks(12)
        r, self.late = Tiny(self.c), 0.05
        with self.assertRaisesRegex(SystemExit, "다른 작업의 방해"):
            self.go(r)
        self.assertEqual(self.c.current(), self.old)
        r.calls, self.late = [], 0.0
        self.assertIn("새 모델로 교체", self.go(r))
        self.assertEqual(r.calls, ["gen", "gen"])                                   # played again, not trained again

    def test_what_was_played_belongs_to_a_model_and_its_setting(self):
        a = p.played(self.c, self.old)
        self.assertEqual(p.played(self.c, self.old), a)
        p.put(os.path.dirname(self.old) + "/temp.txt", "0.8\n")
        self.assertNotEqual(p.played(self.c, self.old), a)

    def test_windows_of_all_seeds_are_judged_together_and_late_notes_counted(self):
        plays = (("songs", 1), ("songs", 2), ("chords", 1))
        for kind, seed in plays:
            p.save(f"{p.played(self.c, self.old)}/{kind}_s{seed}.json", [{"planned": 98, "refused": 2, "gen": []}])
        p.save(f"{self.d}/r/data.json", [])
        with mock.patch.object(p.j, "score", lambda rows, judge, data, out: p.save(out, {"windows": len(p.read(rows))})):
            got = JUDGED(self.c, f"{self.d}/r", "new", self.old, plays)
        self.assertEqual((got["songs"], got["chords"]), ({"windows": 2, "own_copied": 0}, {"windows": 1, "own_copied": 0}))
        self.assertAlmostEqual(got["refused"], 0.02)

    def test_a_model_that_plays_back_the_players_own_music_is_not_used(self):
        """Solos pasted in another key from what it was trained on fail, the same solos known from the old songs only do not."""
        mine, other = tune(1, 1), tune(1, 2)
        p.save(f"{self.d}/r/data.json", [{"title": "own a", "artist": "me", "notes": mine}, {"title": "Tune", "notes": other}])
        rep = {"windows": 10, "empty": 0, "pass": True, "sets": {"gen": {"share_inside": {"harmony": 0.9, "melody": 0.9}}}}
        for pasted, want in ((0, True), (1, True), (2, False), (10, False)):         # of ten solos, the limit is one tenth
            rows = [{"gen": [[*n[:2], n[2] + 5, *n[3:]] for n in (mine if i < pasted else other) if n[4]]} for i in range(10)]
            for kind in ("songs", "chords"):
                p.save(f"{p.played(self.c, self.old)}/{kind}_s1.json", rows if kind == "chords" else rows[-1:] * 10 if pasted < 10 else rows)
            with mock.patch.object(p.j, "score", lambda rows, judge, data, out: p.save(out, rep)):
                got = JUDGED(self.c, f"{self.d}/r", "new", self.old, (("songs", 1), ("chords", 1)))
            self.assertAlmostEqual(got["chords"]["own_copied"], pasted / 10, delta=0.01)
            self.assertEqual(p.passed(got), want, pasted)

    # ---------- the lock

    def test_lock_waits_for_its_owner_and_deletes_only_its_own(self):
        os.mkdir(self.c.lock)
        p.put(self.c.lock + "/owner", "main verdict")
        got, out = [], io.StringIO()

        def work():
            with p.gpu(self.c.lock):
                got.append(open(self.c.lock + "/owner").read())
        with mock.patch.object(p.time, "sleep", lambda _: threading.Event().wait(0.01)), contextlib.redirect_stdout(out):
            t = threading.Thread(target=work)
            t.start()
            t.join(0.2)
            self.assertEqual((got, os.listdir(self.c.lock)), ([], ["owner"]))
            os.remove(self.c.lock + "/owner")
            os.rmdir(self.c.lock)
            t.join(5)
        self.assertTrue(got[0].startswith(f"pid {os.getpid()} personalize "))
        self.assertIn("main verdict", out.getvalue())
        self.assertFalse(os.path.exists(self.c.lock))

    def test_lock_given_to_somebody_else_is_not_deleted(self):
        with p.gpu(self.c.lock):
            p.put(self.c.lock + "/owner", "main other")
        self.assertEqual(open(self.c.lock + "/owner").read(), "main other")

    def test_lock_left_by_a_killed_run_is_cleared(self):
        gone = subprocess.Popen(["true"])
        gone.wait()
        os.mkdir(self.c.lock)
        p.put(self.c.lock + "/owner", f"pid {gone.pid} verdict x")
        with contextlib.redirect_stdout(io.StringIO()), p.gpu(self.c.lock):
            self.assertIn(f"pid {os.getpid()} ", open(self.c.lock + "/owner").read())
        self.assertFalse(os.path.exists(self.c.lock))

    def test_lock_of_a_living_or_unknown_owner_is_kept(self):
        self.assertEqual([p.dead(x) for x in (f"pid {os.getpid()} a", "main plain3 04:55", "", "pid x")], [False] * 4)
        os.mkdir(self.c.lock)
        p.put(self.c.lock + "/owner", f"pid {os.getpid()} new")
        p.drop_dead(self.c.lock, "pid 1 old")                                  # taken anew after it was looked at
        self.assertEqual(p.read_owner(self.c.lock), f"pid {os.getpid()} new")

    def test_terminated_run_stops_its_child_and_frees_the_lock(self):
        code = (f"import sys; sys.path[:0] = [{os.path.dirname(p.__file__)!r}]\nimport personalize as p\n"
                f"def ce():\n    with p.gpu({self.c.lock!r}):\n        p.step({self.d + '/log'!r}, '-c', 'import os, time; print(os.getpid(), flush=True); time.sleep(60)')\n"
                "p.ce = ce\np.main('ce')")
        x = subprocess.Popen([sys.executable, "-W", "ignore", "-c", code], stderr=subprocess.DEVNULL)
        end = time.time() + 30
        while time.time() < end and not (os.path.exists(self.d + "/log") and open(self.d + "/log").read().strip()):
            time.sleep(0.05)
        self.assertTrue(os.path.exists(self.c.lock + "/owner"))
        x.send_signal(signal.SIGTERM)
        x.wait(10)
        self.assertFalse(os.path.exists(self.c.lock))
        child = open(self.d + "/log").read().split()[0]
        self.assertTrue(subprocess.run(["ps", "-p", child], capture_output=True).returncode)

    # ---------- training

    def test_marked_music_is_learned_and_the_songs_hold_the_model_to_its_teacher(self):
        """The real loop with one number for a model. `losses` gives (distance from the teacher, error of the teacher, error)."""
        self.marks(12)
        with contextlib.redirect_stdout(io.StringIO()):
            run = p.collect(self.c)
        plan = {**p.read(f"{run}/plan.json"), "updates": 8, "save": 4, "share": 0.5, "adapter": "now.pt"}
        p.save(f"{run}/plan.json", plan)
        made, asked, used = [], [], []

        class Losses(tuple):
            def __getitem__(self, i):
                used.append(i)
                return tuple.__getitem__(self, i)

        class Follower:
            def __init__(self, repo, ckpt, lora, guide):
                self.torch, self.m, self.params = torch, mock.Mock(), [torch.nn.Parameter(torch.tensor(1.0))]
                self.m.torch, self.m.ce = torch, lambda tokens: torch.full((len(tokens) - 3,), 2.0)
                made.append((lora, guide, self.m))

            def losses(self, tokens):
                x = self.params[0].expand(len(tokens) - 3)
                return Losses((x * 0, None, x))

        def window(pool, rng, keys):
            asked.append({x.get("artist") for x in pool} == {"me"})
            return ["x"] * 6, 1
        with mock.patch.object(p.distill, "Follower", Follower), mock.patch.object(p.distill, "window", window), \
                mock.patch.object(p, "wear") as wear, contextlib.redirect_stdout(io.StringIO()):
            p.train(run)
        (lora, guide, m), = made
        self.assertEqual((lora, guide), (plan["teacher"], 0.0))
        wear.assert_called_once_with(m, "now.pt")
        self.assertTrue(asked[0])                                                    # see the rounding errors in train
        self.assertEqual((len(asked), set(asked)), (8, {True, False}))
        self.assertEqual(used, [2 if x else 0 for x in asked])
        held = p.read(f"{run}/train.json")["heldout"]
        self.assertEqual((list(held), held["8"]["marked"], held["8"]["true_lh"]["rh"]), (["0", "4", "8"], 2.0, 2.0))
        self.assertEqual([x.args[0] for x in m.save.call_args_list], [f"{run}/lora_4.pt", f"{run}/lora_8.pt"])

    # ---------- measuring the move

    def test_stretch_error_is_the_right_hand_of_the_whole_stretch(self):
        class M:
            net = mock.Mock()

            def __init__(self):
                self.torch = torch

            def ce(self, tokens):
                return torch.tensor([2.0 if t[0] == h.INST[1] else 5.0 for t in tokens[3:]])
        x = {"title": "x", "notes": [[0, 100, 40, 60, 0], [100, 200, 70, 60, 1], [300, 400, 72, 60, 1]]}
        self.assertEqual(p.stretch_ce(M(), [x]), [4.0])                              # pitch 2, onset 5, duration 5; left hand not counted

    def test_error_of_old_and_chosen_adapter(self):
        """`ce` with a model whose error is the value of its extra vector."""
        class M:
            torch, net = torch, mock.Mock()

            def __init__(self, repo, ckpt, lora):
                self.lora, self.vec = mock.Mock(), torch.nn.ParameterDict({"out": torch.nn.Parameter(torch.tensor(3.0))})

            def ce(self, tokens):
                return self.vec["out"].detach().repeat(len(tokens) - 3)
        run = f"{self.d}/r"
        x = {"title": "x", "notes": [[0, 100, 40, 60, 0], [100, 200, 70, 60, 1]]}
        p.save(f"{run}/plan.json", {"adapter": "old.pt"})
        p.save(f"{run}/test.json", {"liked": [x, x], "rest": [x]})
        p.save(f"{run}/train.json", {"heldout": {k: {"true_lh": {"rh": 2.0}, "lh_plus6": {"rh": 2.4}, "marked": v}
                                                 for k, v in (("0", 1.0), ("50", 2.0), ("100", 1.5), ("150", 1.6))}})
        torch.save({"lora": {}, "vec": {"out": torch.tensor(2.5)}}, f"{run}/lora_150.pt")
        with mock.patch.object(p.h, "Model", M):
            p.ce(run)
        self.assertEqual(p.read(f"{run}/ce.json"), {"liked": {"old": [3.0, 3.0], "new": [2.5, 2.5]}, "rest": {"old": [3.0], "new": [2.5]}})

    def test_real_steps_fit_the_scripts_they_call(self):
        calls, r = [], p.Real()
        with mock.patch.object(p, "step", lambda log, *a: calls.append(a)):
            r.train("run", {})
            r.merge("run", "a.pt", "out")
            r.gen("run", "w", "songs", "out", 2)
            r.ce("run")
        got = [inspect.signature(f).bind(*a[2:]).arguments for f, a in zip((p.train, s.merge, s.sim, p.ce), calls)]
        self.assertEqual([a[:2] for a in calls], [("scripts/personalize.py", "train"), ("scripts/live_solo.py", "merge"), ("scripts/live_solo.py", "sim"), ("scripts/personalize.py", "ce")])
        self.assertEqual((got[1]["ckpt"], got[1]["lora"], got[2]["weights"], got[2]["temp"], got[2]["seed"]), (p.BASE, "a.pt", "w", s.TEMP, 2))
        self.assertEqual((got[2]["every"], got[2]["ms"]), (1, "-"))                  # every window, and no virtual clock

    def test_move_needs_more_than_a_general_gain(self):
        def e(liked, rest):
            return {"liked": {"old": [2.0] * len(liked), "new": [2 + x for x in liked]}, "rest": {"old": [2.0] * len(rest), "new": [2 + x for x in rest]}}
        gain, little = [-0.10, -0.12, -0.09, -0.11, -0.10], [-0.01, 0.0, -0.02, -0.01, 0.01]
        self.assertTrue(p.move(e(gain, little))["moved"])
        self.assertFalse(p.move(e(gain, gain))["moved"])
        self.assertFalse(p.move(e(little, [0.1] * 5))["moved"])
        self.assertIsNone(p.move(e(gain[:2], little))["moved"])

    def test_sessions_from_windows_keep_both_hands_together(self):
        rows = [{"t0": 50000, "left": [[58000 + t, 58300 + t, 45, 60, 0] for t in range(0, 17000, 500)],
                 "gen": [[58000 + t, 58090 + t, 60 + (t // 100) % 12, 70, 1] for t in range(0, 17000, 100)]} for _ in range(3)]
        p.sessions_from(rows, self.c.sessions, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            got = p.stretches(self.c.sessions)
        self.assertEqual(len(got), 3)
        for x in got:
            on = {n[0] for n in x["notes"] if not n[4]}
            self.assertTrue(on <= {n[0] for n in x["notes"] if n[4]})


class Home(unittest.TestCase):
    def test_another_folder(self):
        """JAZZ_HOME moves everything the loop and the player write, so that another computer needs no change to the code."""
        code = "import personalize as p; c = p.Place(); print(p.BASE, c.best, c.own, c.songs, c.sessions, c.lock, sep='\\n')"
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "JAZZ_HOME": d, "PYTHONPATH": os.pathsep.join([os.path.dirname(p.__file__), os.environ.get("PYTHONPATH", "")])}).stdout.split()
            self.assertEqual(out, [f"{d}/{x}" for x in ("t3_aria/ckpt/model-gen.safetensors", "two_hand/best.txt", "two_hand/own/own.json", "two_hand/data.json", "live_solo_sessions", ".gpu_lock")])


if __name__ == "__main__":
    unittest.main()
