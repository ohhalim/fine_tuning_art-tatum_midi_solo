"""Personalization loop: stretches the player marked with Enter are trained in, and the new model replaces the one in use
only if it is not worse (docs/PERSONALIZE.md).

  personalize.py          collect, train, merge, play held-out left hands in real time, replace best.txt when every condition holds
  personalize.py undo     back to the model before the last replacement; once more brings the replacement back
  personalize.py trial    the whole loop on the GPU without a player: the model in use plays over left hands of training
                          songs and the judge's `liked` rule presses Enter; best.txt is never replaced
  personalize.py trial own    the same with songs of the training part as the player's recordings of both hands, no marks
  personalize.py dry      both trials in a temporary folder with stand-ins for training and generation, on the CPU
  personalize.py train | ce <run folder>     (called by the loop)
DATA=<name or path> names the training data of the model in use when its log does not and it is not data.json.

Every step leaves a file in <root>/personal/<key>/ and is skipped when that file is there; the key depends on the model in
use, the settings and the stretches, so running the command again after an interruption continues the same attempt.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import distill  # noqa: E402
import live_solo as s  # noqa: E402
import solo_judge as j  # noqa: E402
import two_hand as h  # noqa: E402
from pick import COPY  # noqa: E402

BOX = "/Users/ohhalim/git_box"
ROOT, ARIA, LOCK = f"{BOX}/two_hand", f"{BOX}/t3_aria", f"{BOX}/.gpu_lock"
BASE = f"{ARIA}/ckpt/model-gen.safetensors"
UPDATES, LR, SHARE = 300, 1e-4, 0.3          # share: part of the training windows drawn from marked stretches
SAVE = 50                                    # new material overfits (plain1: 2.874, 2.856, 2.942), so the best adapter on the way is used
# A marked stretch (16 s, about 200 notes, 600 tokens) fits in one training window of 1,023 tokens, so a draw always shows
# all of it, in one of 12 keys. With fewer windows than this the same notes in the same key come back.
NEED = math.ceil(UPDATES * SHARE / 12)
EVERY = 5                                    # every fifth stretch is kept out of training to measure the move toward them
SPAN = s.LIKED_MS + 4000                     # ms of music one mark covers
SHORT = 10000                                # late_entry may silence 10 s; a shorter stretch can leave train() without a loss
CE_TOL = 0.05                                # between barry1 (+0.037 over its best, passed the judge) and plain1 overfitted (+0.068)
LEAN_TOL = 0.03                              # see lean: training on held chords took .14 (section 49); saved adapters of one run differ by up to .026
MINUTES = 13                                 # 30 windows in real time (section 77)
RECORDED = 30                                # minutes of songs that stand in for the player's recordings in `trial own`, docs/PERSONALIZE.md
CHANGED = "통과했으나 그사이 best.txt가 바뀌어 교체하지 않음"      # not final: the same command replaces the model once the old one is in use again
# The second step (section 102): the model that has learned the recordings plays over left hands of others, and learns from its own
# solos, the one most like the player against one least like them. Tried with half an hour of recordings; with much less the
# player cannot be told from others.
SECOND = {"minutes": 20, "pairs": 20, "seeds": range(301, 307), "updates": 200, "lr": 3e-5, "beta": 0.1}
LATE = 0.01                                  # share of attacks ready too late to be played (section 77); W had .0007


def read(path):
    """A JSON file, or None when it is missing or was cut off."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as f:
        f.write(text)
    os.replace(path + ".part", path)


def save(path, x):
    put(path, json.dumps(x, ensure_ascii=False))


# ---------- the model in use

def adapter_of(merged, base=BASE):
    """The adapter that gives `merged` when added to the base weights. live_solo.merge writes its path into the file; older files
    follow the rule merged_N / lora_N of arms.sh. A name can be wrong, so the sum is checked on two layers."""
    import torch
    from safetensors import safe_open
    if not os.path.exists(merged):
        raise SystemExit(f"사용 중인 모델 파일 없음: {merged}")
    with safe_open(merged, "pt") as f, safe_open(base, "pt") as b:
        lora = (f.metadata() or {}).get("adapter") or re.sub(r"merged_(\d+)\.safetensors$", r"lora_\1.pt", merged)
        if lora == merged or not os.path.exists(lora):
            raise SystemExit(f"{merged}의 어댑터(.pt)를 찾지 못해 학습 불가: {lora}")
        sd = torch.load(lora, map_location="cpu")["lora"]
        keys = sorted({k.rsplit(".", 1)[0] for k in sd})
        for key in (keys[0], keys[-1]):
            i, name = key.split("_", 1)
            t, d = f"model.encode_layers.{i}.{name}.weight", sd[key + ".B"] @ sd[key + ".A"]
            if (f.get_tensor(t) - b.get_tensor(t) - d).abs().max() > 0.01 * d.abs().max():
                raise SystemExit(f"{lora}는 {merged}를 만든 어댑터가 아님({t} 불일치). 학습 중단")
    return lora


class Place:
    """Where a run reads and writes."""

    def __init__(self, root=ROOT, sessions=s.SESSIONS, lock=LOCK, base=BASE, fixed=ROOT):
        self.root, self.sessions, self.lock, self.base = root, sessions, lock, base
        self.best, self.previous = f"{root}/best.txt", f"{root}/personal/previous.json"
        self.songs, self.judge = f"{fixed}/data.json", f"{fixed}/judge.json"          # held-out windows and judge of every score so far
        self.chords = f"{fixed}/blocks_user.json"                                     # the same songs over chords as a player holds them
        self.own = f"{root}/own/own.json"                                             # the player's recordings of both hands (own_playing.py)
        self.hands, self.others = f"{fixed}/pick/hands.json", f"{fixed}/pick/others.json"      # for the second step: left hands to play over, songs of other pianists
        self.cost = f"{fixed}/barry1/w75_90_calls.json"                               # what calls of the model took in real time, for the clock that counts them

    def current(self):
        with open(self.best) as f:
            return f.read().strip()


def in_use(c):
    """The model in use: weights, adapter, its training log, the plan of the personal run that made it (or None), its data."""
    old = c.current()
    lora = adapter_of(old, c.base)
    home = os.path.dirname(lora)
    home = os.path.dirname(home) if os.path.basename(home) == "second" else home           # see refined
    log, plan = read(f"{home}/train.json") or {}, read(f"{home}/plan.json")
    if "pairs" in log:                                                       # contrast.py: solos in pairs, no songs. Those of the model it started from
        log = {**(read(os.path.join(os.path.dirname(log["init"]), "train.json")) or {}), "heldout": log["heldout"]}
    if log.get("lag") or log.get("drift"):
        raise SystemExit("왼손을 늦게 듣거나 박 이탈을 배운 모델의 개인화는 미지원")
    if plan:
        return old, lora, log, plan, plan["data"]
    data = os.environ.get("DATA") or log.get("files", "data")                 # distill.py follow notes its file, not the number of songs
    data = data if os.path.isabs(data) else os.path.join(os.path.dirname(c.songs), data + ".json")
    n = sum(not j.held(x) for x in read(data) or [])
    if n != log.get("songs", n) or not n:
        raise SystemExit(f"{data}는 사용 중인 모델의 학습 자료가 아님(곡 {n}개, 학습 기록 {log.get('songs')}개). DATA=<이름>으로 지정")
    return old, lora, log, None, data


# ---------- training data

def gaps(d):
    """Marks for the music of a session that its own marks do not cover, one per SPAN."""
    out, t = [], 0
    end = max([a[1] for a in d["left"]] + [p[2] for p in d["right"]], default=0)
    for m in sorted(d["marks"]) + [end + SPAN]:
        while t + SPAN <= m - SPAN:
            t += SPAN
            out.append(t)
        t = max(t, m)
    return out


def stretches(folder, marked=True):
    """Marked stretches in order of time, or the unmarked rest of the same sessions."""
    if not os.path.isdir(folder):
        return []
    with tempfile.TemporaryDirectory() as t:
        out = os.path.join(t, "songs")
        if marked:
            s.liked(folder, out)
        else:
            for f in os.listdir(folder):
                d = read(os.path.join(folder, f)) if f.endswith(".json") else None
                if d and d.get("marks"):
                    save(os.path.join(t, "rest", f), {**d, "marks": gaps(d)})
            os.makedirs(os.path.join(t, "rest"), exist_ok=True)
            with contextlib.redirect_stdout(io.StringIO()):
                s.liked(os.path.join(t, "rest"), out)
        return [x for x in read(out) if x["notes"][-1][0] - x["notes"][0][0] >= SHORT]


def size(x):
    """Training windows a stretch fills."""
    return max(1, round(len(h.to_tokens(x["notes"], x["notes"][0][0])) / h.MAX_TOK))


def pieces(x):
    """A recording kept for testing as stretches of one training window each, because stretch_ce reads one window from the start
    of a stretch. Those with hardly any right hand have no error to measure, and heldout_ce divides by the left hand's notes too."""
    ns, out = h.order(x["notes"]), []
    while ns:
        out.append({**x, "notes": h.window(ns, None, start=0)[0]})
        ns = ns[len(out[-1]["notes"]):]
    return [y for y in out if 10 <= sum(n[4] for n in y["notes"]) < len(y["notes"])]


def mixed(songs, liked, share=SHARE):
    """Songs and repeated stretches such that `share` of the windows shows a stretch (train draws by number of notes)."""
    a = sum(len(x["notes"]) for x in songs if not j.held(x))
    b = sum(len(x["notes"]) for x in liked)
    k = math.ceil(b * (1 - share) / (share * a))
    n = round(share * k * a / ((1 - share) * b))
    return songs * k + liked * n, n * b / (n * b + k * a)


def collect(c, trial=False):
    """Prepares the folder of this attempt and returns it. Stops when there is too little to learn from."""
    old, lora, log, prev, data = in_use(c)
    liked = stretches(c.sessions)
    known = {k: set(prev[k]) if prev else set() for k in ("train", "test")}      # a stretch stays on its side for good
    new = [x for x in liked if x["title"] not in known["train"] | known["test"]]
    own = read(c.own) or {"train": [], "test": []}
    held = known["test"] | {x["title"] for x in new[EVERY - 1::EVERY]} | {x["title"] for x in own["test"]} - known["train"]
    played = own["train"] + [y for x in own["test"] for y in pieces(x)]
    liked, new = liked + played, new + [x for x in played if x["title"] not in known["train"] | known["test"]]
    train, test = [x for x in liked if x["title"] not in held], [x for x in liked if x["title"] in held]
    n = sum(size(x) for x in new if x["title"] not in held)
    if n < NEED:
        raise SystemExit(f"표시한 구간 부족: {'지난 개인화 뒤 ' if prev else ''}새 학습 구간 {n}개, 필요 {NEED}개. 연주하며 Enter로 "
                         f"{math.ceil((NEED - n) * EVERY / (EVERY - 1))}곳쯤 더 표시하거나({SPAN // 1000}초 안의 표시는 하나로 셈) 두 손 녹음을 더해 personalize.sh read로 읽은 뒤 다시 실행")
    if not test:
        raise SystemExit("확인용 연주 없음. 과적합을 볼 수 없어 학습하지 않음. 서로 다른 왼손의 녹음을 3개 이상 모아 personalize.sh read로 다시 읽기")
    # the first model of the line is the teacher and its measures are the reference: small losses must not add up over several rounds
    anchor = (prev.get("anchor") or log["heldout"]["0"]) if prev else None
    plan = {"old": old, "adapter": lora, "teacher": prev["teacher"] if prev else lora, "data": data, "trial": trial, "updates": UPDATES, "save": SAVE,
            "lr": LR, "share": SHARE, "anchor": anchor, "temp": s.setting(old), "keys": log.get("keys", int("guide" in log)),      # distill.py follow always changes keys
            "train": [x["title"] for x in train], "test": [x["title"] for x in test]}
    run = f"{c.root}/personal/{hashlib.sha1(json.dumps([plan, train, test]).encode()).hexdigest()[:10]}"
    if not os.path.exists(f"{run}/plan.json"):
        songs, plan["share"] = mixed(read(data), train)
        rest, mine = stretches(c.sessions, marked=False), {x["title"] for x in played}
        save(f"{run}/data.json", songs)
        save(f"{run}/own.json", [x for x in own["train"] if x["title"] not in held])
        save(f"{run}/test.json", {"liked": [x for x in test if x["title"] not in mine], "own": [x for x in test if x["title"] in mine],
                                     "rest": rest[::math.ceil(len(rest) / 40) or 1]})
        save(f"{run}/plan.json", plan)
    print(f"표시한 구간과 녹음 {len({x['title'] for x in liked})}개: 학습 {len(train)}, 확인용 {len({x['title'] for x in test})} | 학습 창의 {read(f'{run}/plan.json')['share']:.0%} | {run}", flush=True)
    return run


# ---------- the steps that need the model

def read_owner(lock):
    try:
        with open(os.path.join(lock, "owner")) as f:
            return f.read().strip()
    except OSError:
        return ""


def dead(who):
    """True when the owner line starts with "pid N" and that process is gone. A paused process still counts as alive."""
    t = who.split()
    return len(t) > 1 and t[0] == "pid" and t[1].isdigit() and subprocess.run(["ps", "-p", t[1]], capture_output=True).returncode != 0


def drop_dead(lock, who):
    """Removes a lock whose owner was killed. It is moved aside first and looked at again, so that of two waiting programs
    only one clears it and a lock taken anew in between is put back."""
    aside = f"{lock}.stale.{os.getpid()}"
    try:
        os.rename(lock, aside)
    except OSError:
        return
    if read_owner(aside) == who:
        print(f"주인 없는 잠금 정리: {who}", flush=True)
        os.remove(os.path.join(aside, "owner"))
        os.rmdir(aside)
    else:
        os.rename(aside, lock)


@contextlib.contextmanager
def gpu(lock):
    """The lock of the other scripts (two_hand/gpu.sh): a folder with an owner file, removed on the way out by the one who
    made it."""
    owner, told, mine = os.path.join(lock, "owner"), None, f"pid {os.getpid()} personalize {time.strftime('%m-%d %H:%M:%S')}\n"
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            who = read_owner(lock)
            if dead(who):
                drop_dead(lock, who)
                continue
            if who != told:
                print(f"GPU 사용 중({who or '주인 표시 없음'}). 끝날 때까지 대기", flush=True)
                told = who
            time.sleep(5)
    try:
        with open(owner, "w") as f:
            f.write(mine)
        yield
    finally:
        with contextlib.suppress(OSError), open(owner) as f:             # taken away meanwhile and given to somebody else: not ours
            if f.read() == mine:
                os.remove(owner)
                os.rmdir(lock)


def step(log, *args):
    """One script in its own process, so that its memory is given back. The parent dying takes it along (see main)."""
    with open(log, "a") as f:
        r = subprocess.run([sys.executable, "-u", "-W", "ignore", *map(str, args)], cwd=os.path.dirname(HERE), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"단계 실패({os.path.basename(str(args[0]))} {args[1]}). 기록: {log}")


class Real:
    plays, windows = (("songs", 1), ("songs", 2), ("songs", 3), ("chords", 1), ("chords", 2)), 60

    def train(self, run, p):
        step(f"{run}/train.log", "scripts/personalize.py", "train", run)

    def ce(self, run):
        step(f"{run}/ce.log", "scripts/personalize.py", "ce", run)

    def merge(self, run, lora, out):
        step(f"{run}/merge.log", "scripts/live_solo.py", "merge", BASE, lora, f"{ARIA}/aria", out)

    def solos(self, c, run, weights):
        """The model over the left hands of c.hands, once for each seed. Not in real time: nothing is judged here."""
        put(f"{run}/jobs.txt", "".join(f"{weights} {c.hands} {run}/solos_{k}.json {k} {s.setting(weights)}\n" for k in SECOND["seeds"]))
        step(f"{run}/solos.log", "scripts/many_play.py", f"{ARIA}/aria", f"{run}/jobs.txt", c.cost)

    def pairs(self, c, run):
        solos = [f"{run}/solos_{k}.json" for k in SECOND["seeds"]]
        step(f"{run}/second.log", "scripts/pick.py", "pairs", f"{run}/own.json", c.others, c.judge, c.songs, f"{run}/pairs.json", *solos)

    def second(self, c, run, lora, data):
        step(f"{run}/second.log", "scripts/contrast.py", "train", f"{ARIA}/aria", BASE, lora, f"{run}/pairs.json", data, f"{run}/second",
             SECOND["updates"], SECOND["lr"], SECOND["beta"], 0)

    def gen(self, run, weights, songs, out, seed):
        """In real time, as when playing. A clock that counts calls was too kind (sections 68-70). A solo made in advance has no
        clock at all and leaves out five values of the setting: KEEP, SNAP, HOLD and both chances of further chord notes."""
        step(f"{run}/gen.log", "scripts/live_solo.py", "sim", f"{ARIA}/aria", weights, songs, out, 8, 1, s.setting(weights), "-", seed)


class Dry:
    """Stand-ins: files of the same shape without a model. The generated right hand is the real one."""
    plays, windows = (("songs", 1), ("chords", 1)), 150
    held = {0: (2.87, 0.40, 1.90), 150: (2.86, 0.40, 1.80), 300: (2.88, 0.40, 1.85)}       # error on held-out songs, lean, error on marked music

    def train(self, run, p):
        for u in list(self.held)[1:]:
            put(f"{run}/lora_{u}.pt", "stand-in")
        save(f"{run}/train.json", {"heldout": {str(u): {"true_lh": {"rh": a}, "lh_plus6": {"rh": a + b}, "marked": m}
                                               for u, (a, b, m) in self.held.items()}})

    def ce(self, run):
        n = {k: len(v) for k, v in read(f"{run}/test.json").items()}
        save(f"{run}/ce.json", {k: {"old": [1.9] * n[k], "new": [1.9 - d] * n[k]} for k, d in (("liked", 0.1), ("own", 0.1), ("rest", 0.02))})

    def merge(self, run, lora, out):
        put(out, "stand-in")

    def solos(self, c, run, weights):
        for k in SECOND["seeds"]:
            self.gen(run, weights, c.hands, f"{run}/solos_{k}.json", k)

    def pairs(self, c, run):
        save(f"{run}/pairs.json", [{}] * SECOND["pairs"])

    def second(self, c, run, lora, data):
        save(f"{run}/second/train.json", {"heldout": {u: {"true_lh": {"rh": 2.87}, "lh_plus6": {"rh": 3.27}} for u in ("0", str(SECOND["updates"]))}})
        put(f"{run}/second/lora_{SECOND['updates']}.pt", "stand-in")

    def gen(self, run, weights, songs, out, seed):
        rows = []
        for x, mid in h.eval_windows(read(songs)):
            part = [n for n in x["notes"] if mid <= n[0] < mid + h.GEN_MS]
            real = [n for n in part if n[4]]
            rows.append({"title": x["title"], "t0": mid - h.PROMPT_MS, "left": [n for n in part if not n[4]], "gen": real, "real": real})
        save(out, rows)


def lean(v):
    """How much the right hand goes by the left: the rise of its error when the left hand is moved six semitones."""
    return v["lh_plus6"]["rh"] - v["true_lh"]["rh"]


def chosen(run):
    """The saved adapter that is best on the marked stretches kept out of training, among those that can still do what the first
    model of the line could: its number of updates, its measures, those at the start, both limits, and whether there was one.
    The lowest error on held-out songs, the rule before, prefers a model that has forgotten the guide: learning it cost .05."""
    held = {int(k): v for k, v in read(f"{run}/train.json")["heldout"].items()}
    first = read(f"{run}/plan.json").get("anchor") or held[0]
    top, low = first["true_lh"]["rh"] + CE_TOL, lean(first) - LEAN_TOL
    saved = [k for k in held if k]
    kept = [k for k in saved if held[k]["true_lh"]["rh"] <= top and lean(held[k]) >= low]
    n = min(kept or saved, key=lambda k: held[k]["marked"])
    return n, held[n], held[0], top, low, bool(kept)


def stretch_ce(m, songs):
    """Right-hand cross-entropy of every stretch, read once from its start."""
    return [h.heldout_ce(m, [{**x, "held": True}], 1)["true_lh"]["rh"] for x in songs]


def wear(m, path):
    """Another adapter on the same model."""
    sd = m.torch.load(path)
    m.lora.load_state_dict(sd["lora"])
    m.vec.load_state_dict(sd["vec"])


def train(run):
    """The marked stretches are learned as music. On the songs the model is held to the answers of the first model of its line
    (distill.Follower without a guide): learning the songs themselves once more would pull it back to where it was before it
    learned to follow the left hand."""
    p, t = read(f"{run}/plan.json"), read(f"{run}/test.json")
    test = t["liked"] + t.get("own", [])
    songs, rng = h.load_songs(f"{run}/data.json"), random.Random(h.SEED)
    held = [{**x, "notes": x["notes"].tolist()} for x in songs if x["held"] and x.get("artist", j.TARGET) == j.TARGET]
    pools = [[x for x in songs if not x["held"] and (x.get("artist") == "me") == mine] for mine in (False, True)]
    f = distill.Follower(f"{ARIA}/aria", BASE, p["teacher"], 0.0)
    m, torch, log = f.m, f.torch, {"init": p["adapter"], "teacher": p["teacher"], "keys": p["keys"], "loss": [], "heldout": {}}
    if p["adapter"] != p["teacher"]:
        wear(m, p["adapter"])
    opt = torch.optim.Adam(f.params, lr=p["lr"])

    def look(u):
        e = stretch_ce(m, test)
        log["heldout"][str(u)] = {**h.heldout_ce(m, held), "marked": sum(e) / max(1, len(e))}
        print(u, json.dumps(log["heldout"][str(u)]), flush=True)
        save(f"{run}/train.json", log)
    look(0)
    t = time.time()
    for u in range(1, p["updates"] + 1):
        fall = 0.5 * (1 + math.cos(math.pi * u / p["updates"]))
        opt.param_groups[0]["lr"] = p["lr"] * min(1.0, u / 20) * (distill.LR_END + (1 - distill.LR_END) * fall)
        # marked music first: at the start the model equals its teacher, and Adam would make full steps of rounding errors (section 71)
        mine = u == 1 or rng.random() < p["share"]
        toks, skip = distill.window(pools[mine], rng, bool(p["keys"]))
        cost = f.losses(toks)[2 if mine else 0][skip:]
        if len(cost):
            loss = cost.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(f.params, 1.0)
            if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
                raise RuntimeError(f"non-finite at {u}")
            opt.step()
            log["loss"].append([int(mine), round(loss.item(), 4)])
        if u % 10 == 0:
            torch.mps.empty_cache()
        if u % p["save"] == 0 or u == p["updates"]:
            print(f"{(time.time() - t) / u:.2f} s/update", flush=True)
            m.save(f"{run}/lora_{u}.pt")
            look(u)


def ce(run):
    """Error of the old and the new adapter on stretches neither was trained on: marked ones, and unmarked music of the same
    sessions. Only a gain on the marked ones that the unmarked ones do not share is a move toward the player's taste."""
    p, sets, out = read(f"{run}/plan.json"), read(f"{run}/test.json"), {}
    m = h.Model(f"{ARIA}/aria", BASE, p["adapter"])
    for who in ("old", "new"):
        if who == "new":
            wear(m, f"{run}/lora_{chosen(run)[0]}.pt")
        for k, songs in sets.items():
            out.setdefault(k, {})[who] = stretch_ce(m, songs)
    save(f"{run}/ce.json", out)


def move(e):
    """Mean change of the error and its standard error on marked and on unmarked stretches, and whether the model came closer
    to the marked ones by more than chance and by more than to the rest."""
    out = {}
    for k, v in e.items():
        d = [b - a for a, b in zip(v["old"], v["new"])]
        mean = sum(d) / len(d) if d else 0.0
        out[k] = {"n": len(d), "mean": mean, "err": math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else None}
    a, b = out["liked"], out["rest"]
    if min(a["n"], b["n"]) < 5:
        return {**out, "moved": None}
    return {**out, "moved": a["mean"] + 2 * a["err"] < 0 and a["mean"] - b["mean"] + 2 * math.hypot(a["err"], b["err"]) < 0}


def played(c, weights):
    """Folder of what a model has played for the judge, used again by later attempts. The name changes with the setting and
    with the code that plays."""
    code = b""
    for x in (s, h):
        with open(x.__file__, "rb") as f:
            code += f.read()
    return f"{c.root}/personal/played/{hashlib.sha1(f'{weights} {s.setting(weights)} '.encode() + code).hexdigest()[:10]}"


def judged(c, run, who, weights, plays):
    """The judge's report for each kind of left hand on the windows of all seeds together, the mean share of a solo's runs of
    eight top notes (h.grams: the same in every key) that the player's training music has too, and the share of right-hand
    attacks that were ready too late to be played."""
    out, late, notes = {}, 0, 0
    own = {g for x in read(f"{run}/data.json") if x.get("artist") == "me" for g in h.grams(j.top_line(j.hands(x["notes"])[0]))}
    for kind in dict.fromkeys(k for k, _ in plays):
        rows = [x for k, seed in plays if k == kind for x in read(f"{played(c, weights)}/{kind}_s{seed}.json")]
        late, notes = late + sum(x.get("refused", 0) for x in rows), notes + sum(x.get("planned", 0) for x in rows)
        save(f"{run}/{who}_{kind}.json", rows)
        with contextlib.redirect_stdout(io.StringIO()):
            j.score(f"{run}/{who}_{kind}.json", c.judge, f"{run}/data.json", f"{run}/{who}_{kind}_score.json")      # copies are counted against the marked stretches too
        runs = [h.grams(j.top_line(x["gen"])) for x in rows]
        out[kind] = {**read(f"{run}/{who}_{kind}_score.json"), "own_copied": sum(sum(g in own for g in x) / max(1, len(x)) for x in runs) / max(1, len(runs))}
    return {**out, "refused": late / max(1, late + notes)}


def refined(c, r, run, p, lora, merged, top, low):
    """The second step from the adapter `lora` and its merged weights: the weights it gives, or None and why there are none."""
    own = read(f"{run}/own.json") or []                                      # a run begun before there was a second step has no such file
    minutes = sum(x["notes"][-1][0] - x["notes"][0][0] for x in own) / 60000
    if minutes < SECOND["minutes"]:
        return None, f"학습용 녹음 {minutes:.0f}분, 필요 {SECOND['minutes']}분"
    if not all(os.path.exists(x) for x in (c.hands, c.others, c.cost)):
        return None, f"자료 없음: {', '.join(x for x in (c.hands, c.others, c.cost) if not os.path.exists(x))}"
    if not all(os.path.exists(f"{run}/solos_{k}.json") for k in SECOND["seeds"]):
        print(f"둘째 단계: 새 모델이 같은 왼손 위에 {len(SECOND['seeds'])}번씩 연주, 약 15분", flush=True)
        r.solos(c, run, merged)
    if read(f"{run}/pairs.json") is None:
        r.pairs(c, run)
    n = len(read(f"{run}/pairs.json"))
    if n < SECOND["pairs"]:
        return None, f"비교할 솔로 {n}쌍, 필요 {SECOND['pairs']}쌍"
    if str(SECOND["updates"]) not in (read(f"{run}/second/train.json") or {}).get("heldout", {}):
        print(f"둘째 단계: 그중 내 연주와 닮은 것과 아닌 것을 비교해 학습 {SECOND['updates']}회, 약 9분", flush=True)
        r.second(c, run, lora, p["data"])
    held = {int(k): v for k, v in read(f"{run}/second/train.json")["heldout"].items()}
    kept = [k for k, v in held.items() if k and v["true_lh"]["rh"] <= top and lean(v) >= low]
    if not kept:
        return None, "제외 곡 오차나 왼손 의존도 미달"
    out = f"{run}/second/merged_{max(kept)}.safetensors"
    put(f"{run}/second/temp.txt", p["temp"] + "\n")
    if not os.path.exists(out):
        r.merge(run, f"{run}/second/lora_{max(kept)}.pt", out + ".part")
        os.replace(out + ".part", out)
    return out, ""


def passed(v):
    """Held chords are too few to judge the beat by (section 48), so over them only harmony and melody count. They are here
    because the model without the guide fails on them, harmony .59 against .83 with the guide learned (sections 52 and 75),
    while over performed left hands it passes with .74. COPY is the limit of section 85. Against half an hour of recordings the
    untrained model has .00-.03, the pianists themselves on other songs .00-.08, solos pasted from the recordings 1.0. The
    pianists' share grows with the recordings, to .10-.16 for one of them from one hour on."""
    g = v["chords"]["sets"]["gen"]["share_inside"]
    return v["songs"]["pass"] and v["chords"]["empty"] == 0 and min(g["harmony"], g["melody"]) >= j.NEED and max(v[k]["own_copied"] for k in ("songs", "chords")) <= COPY


# ---------- the loop

def adopt(c, old, new):
    """best.txt points to the new model; the old path stays in previous.json. False when somebody else changed best.txt."""
    if c.current() != old:
        return False
    save(c.previous, {"now": new, "before": old})
    put(c.best, new + "\n")
    return True


def undo(c):
    p = read(c.previous)
    if not p or c.current() != p["now"]:
        raise SystemExit("되돌릴 교체 없음: best.txt가 마지막 개인화 결과를 가리키지 않음")
    if not os.path.exists(p["before"]):
        raise SystemExit(f"이전 모델 파일 없음: {p['before']}")
    put(c.best, p["before"] + "\n")
    save(c.previous, {"now": p["before"], "before": p["now"]})
    print("사용 모델 변경:", p["now"], "->", p["before"])


def unplayed(c, r, weights):
    """What the model in question has still to play before it can be judged."""
    return [(kind, k) for kind, k in r.plays if not os.path.exists(f"{played(c, weights)}/{kind}_s{k}.json")]


def verdict(c, r, run, who, weights):
    folder, todo = played(c, weights), unplayed(c, r, weights)
    if todo:
        print(f"실제 시간 연주 {len(todo)}회, 약 {len(todo) * MINUTES}분. 끝날 때까지 맥에서 다른 작업 금지", flush=True)
        os.makedirs(folder, exist_ok=True)
    for kind, k in todo:
        print(f"제외 곡 솔로 연주: {who}, {kind}, 난수 {k}", flush=True)
        r.gen(run, weights, getattr(c, kind), f"{folder}/{kind}_s{k}.part", k)
        os.replace(f"{folder}/{kind}_s{k}.part", f"{folder}/{kind}_s{k}.json")
    out = judged(c, run, who, weights, r.plays)
    if out["refused"] > LATE:                                                    # the new model is no slower than the old one: something else was running
        os.rename(folder, f"{folder}.{time.time_ns()}")
        raise SystemExit(f"늦어서 뺀 음 {out['refused']:.1%}. 다른 작업의 방해로 보고 이번 채점을 버림. 다른 작업이 없을 때 같은 명령으로 다시 실행")
    return out


def personalize(c, r, trial=False):
    run = collect(c, trial)
    if (read(f"{run}/report.json") or {"result": CHANGED})["result"] != CHANGED:
        print("이미 끝난 시도이며 지금은 기존 모델 사용 중. 표시나 녹음이 늘거나 사용 모델이 바뀌면 새로 학습. 아래는 그때의 결과")
        return show(run)
    p = read(f"{run}/plan.json")
    with gpu(c.lock):
        if str(p["updates"]) not in (read(f"{run}/train.json") or {}).get("heldout", {}):        # written after the last adapter
            print(f"학습 {p['updates']}회", flush=True)
            r.train(run, p)
        n, now, start, top, low, kept = chosen(run)
        merged = f"{run}/merged_{n}.safetensors"
        if not read(f"{run}/ce.json"):
            print("확인용 연주의 오차 측정", flush=True)
            r.ce(run)
        rep = {"old": p["old"], "new": merged, "updates": n, "ce_old": start["true_lh"]["rh"], "ce_new": now["true_lh"]["rh"], "ce_limit": top,
               "lean_old": lean(start), "lean_new": lean(now), "lean_limit": low, "kept": kept, "move": move(read(f"{run}/ce.json")), "judge": {}}
        if kept:                                                                 # a model that fails here is not worth an hour
            if not os.path.exists(merged):
                print("가중치 합치기", flush=True)
                r.merge(run, f"{run}/lora_{n}.pt", merged + ".part")
                os.replace(merged + ".part", merged)
            put(f"{run}/temp.txt", p["temp"] + "\n")                                # played the same way as the model it comes from
            more, why = refined(c, r, run, p, f"{run}/lora_{n}.pt", merged, top, low)
            rep["second"] = why or "사용"
            if why:
                print(f"둘째 단계 생략({why})", flush=True)
            for new in filter(None, (more, merged)):                                # the first step alone only when the second one fails
                rep["new"], rep["judge"]["new"] = new, verdict(c, r, run, "new", new)
                if passed(rep["judge"]["new"]):
                    break
                if new == more:
                    print("둘째 단계의 모델은 채점 미달. 첫 단계의 모델을 채점", flush=True)
                    rep["second"] = "채점 미달"
            if trial or not unplayed(c, r, p["old"]):                               # for comparison only, the decision does without: not worth another hour
                rep["judge"]["old"] = verdict(c, r, run, "old", p["old"])
    rep["pass"] = kept and passed(rep["judge"]["new"])
    rep["result"] = "시험 실행이라 교체하지 않음" if trial else "조건 미달, 기존 모델 유지" if not rep["pass"] else \
        "새 모델로 교체. 되돌리기: personalize.sh undo" if adopt(c, p["old"], rep["new"]) else CHANGED
    save(f"{run}/report.json", rep)
    show(run)


def show(run):
    r = read(f"{run}/report.json")
    print(f"\n기존 {r['old']}\n새   {r['new']} ({r['updates']}회 저장본" + (f", 둘째 단계 {r['second']})" if "second" in r else ")"))
    print(f"제외 곡 오른손 오차: {r['ce_old']:.3f} -> {r['ce_new']:.3f} (허용 {r['ce_limit']:.3f} 이하), 왼손 의존도: "
          f"{r['lean_old']:.3f} -> {r['lean_new']:.3f} (허용 {r['lean_limit']:.3f} 이상) {'통과' if r['kept'] else '미달'}")
    if r["judge"]:
        print("실제 시간 채점             화성  선율  박    반복  | 취향  내 표시·녹음과 같은 8음")
        for who, name in (("old", "기존"), ("new", "새  ")):
            for kind, hand in (("songs", "실제 왼손"), ("chords", "코드 왼손")) if who in r["judge"] else ():
                v = r["judge"][who][kind]
                g = v["sets"]["gen"]
                print(f"{name} {hand} {v['windows']}구간 ", "  ".join(f"{g['share_inside'][f]:.2f}" for f in ("harmony", "melody", "beat", "loop")),
                      f" | {g['taste_share']:.2f}  " + (f"{v['own_copied']:.3f}" if "own_copied" in v else "-"))
        print(f"(기준: 실제 왼손 네 지표, 코드 왼손 화성·선율 각 {j.NEED:.2f} 이상, 같은 8음 각 {COPY:.2f} 이하) {'통과' if r['pass'] else '미달'}")
    print("학습에 쓰지 않은 구간의 오른손 오차 변화(음수가 가까워짐)")
    for k, name in (("own", "직접 친 녹음"), ("liked", "표시한 구간"), ("rest", "같은 연주의 표시하지 않은 구간")):
        m = r["move"].get(k)
        if m and m["n"]:
            print(f"  {name} {m['n']}개: {m['mean']:+.3f}" + (f" ± {m['err']:.3f}" if m["n"] > 1 else ""))
    if r["move"]["liked"]["n"]:
        print("  표시한 쪽으로 이동:", {None: "표본 부족(각 5개 필요)", True: "확인", False: "확인되지 않음"}[r["move"]["moved"]])
    print("결과:", r["result"], flush=True)


# ---------- without a player

def sessions_from(rows, folder, per=6):
    """Sessions as live_solo.py saves them, from generated windows: `per` windows one after another, and an Enter at the end
    of each whose right hand the judge's `liked` accepts. The right hand sounds 30 ms after its place, as with HOLD."""
    for i in range(0, len(rows), per):
        left, right, marks = [], [], []
        for k, x in enumerate(rows[i:i + per]):
            d = k * h.GEN_MS - x["t0"] - h.PROMPT_MS
            left += [a for n in x["left"] for a in (("on", n[0] + d, n[2], n[3]), ("off", n[1] + d, n[2], 0))]
            right += [[n[0] + d + 30, n[0] + d, n[1] + d, *n[2:]] for n in x["gen"]]
            marks += [(k + 1) * h.GEN_MS] * j.liked(x["gen"])
        save(f"{folder}/{i // per:03d}.json", {"left": sorted(left, key=lambda a: (a[1], a[0] == "on")), "right": right, "marks": marks})


def recorded(songs, folder, out):
    """The first whole songs, RECORDED minutes of them, as if somebody had recorded them hand by hand with record_takes.py, read
    by own_playing.py, which says the rest in `folder`/read.log."""
    import mido
    import own_playing
    import record_takes
    ms = 0
    for i, x in enumerate((x for x in songs if x["notes"][-1][0] - x["notes"][0][0] >= 180000), 1):
        t0 = min(n[0] for n in x["notes"])
        ms += x["notes"][-1][0] - t0
        for k, hand in enumerate(("left", "right")):
            ev = sorted(a for n in x["notes"] if n[4] == k for a in ((n[1] - t0, 0, n[2]), (n[0] - t0, n[3], n[2])))         # velocity 0 lets go
            record_takes.write(f"{folder}/takes/take{i:02d}_{hand}.mid", [(t, mido.Message("note_on", note=p, velocity=v)) for t, v, p in ev])
        if ms >= RECORDED * 60000:
            break
    with open(f"{folder}/read.log", "w") as f, contextlib.redirect_stdout(f):
        own_playing.read(f"{folder}/takes", out)


def trial(c, r, own=False, adopting=False):
    """The loop with a player whose taste is known: fast, long lines (solo_judge.liked). The left hands come from training
    songs, so the held-out songs stay unseen. `own`: a player who has recorded both hands of such songs and marked nothing."""
    old, _, _, _, data = in_use(c)
    folder = f"{c.root}/personal/trial_{'own_' * own}{hashlib.sha1(f'{old} {s.setting(old)} {r.windows}'.encode()).hexdigest()[:10]}"
    c.sessions, c.own = f"{folder}/sessions", f"{folder}/own.json"           # never what the player has recorded
    songs, seen = [], set()
    for x in read(data):
        if not j.held(x) and x["title"] not in seen:                     # data files repeat songs
            seen.add(x["title"])
            songs.append({**x, "at": [t for t, _, _ in j.windows(x["notes"]) if t - h.PROMPT_MS >= min(n[0] for n in x["notes"])]})
    if own:
        if not os.path.exists(c.own):
            os.makedirs(f"{folder}/takes", exist_ok=True)
            recorded(songs, folder, c.own)
        return personalize(c, r, trial=not adopting)
    at = [(i, t) for i, x in enumerate(songs) for t in x["at"]]
    pick = set(at[::max(1, len(at) // r.windows)][:r.windows])
    songs = [{**x, "at": [t for t in x["at"] if (i, t) in pick]} for i, x in enumerate(songs)]
    if not os.path.exists(f"{folder}/rows.json"):
        save(f"{folder}/songs.json", songs)
        with gpu(c.lock):
            print(f"가상 연주 {len(pick)}구간, 실제 시간. 끝날 때까지 맥에서 다른 작업 금지", flush=True)
            r.gen(folder, old, f"{folder}/songs.json", f"{folder}/rows.part", 9)
        os.replace(f"{folder}/rows.part", f"{folder}/rows.json")
    sessions_from(read(f"{folder}/rows.json"), c.sessions)
    personalize(c, r, trial=not adopting)


def dry():
    """All of it in a temporary folder: sessions, then recordings, each with attempt, replacement, undo."""
    with tempfile.TemporaryDirectory() as t:
        c = Place(t, lock=f"{t}/lock")
        put(c.best, Place().current() + "\n")
        for own in (False, True):
            print("\n== 직접 친 녹음" if own else "== 연주 중 표시", flush=True)
            trial(c, Dry(), own, adopting=True)
            undo(c)                                                          # stops here when nothing was adopted
            assert c.current() == Place().current() and not os.path.exists(c.lock)
    print("흐름 점검 끝. 위 숫자는 모델 없이 만든 값이며 best.txt와 연주 기록은 그대로")


def main(mode="run", *a):
    for x in (signal.SIGTERM, signal.SIGHUP):                            # leave through `finally`: stop the child, free the lock
        if signal.getsignal(x) != signal.SIG_IGN:                        # nohup
            signal.signal(x, lambda *_: sys.exit("중단됨. 같은 명령으로 이어서 실행"))
    try:
        {"run": lambda: personalize(Place(), Real()), "undo": lambda: undo(Place()), "dry": dry, "train": train, "ce": ce,
         "trial": lambda own="": trial(Place(), Real(), {"": False, "own": True}[own])}[mode](*a)
    except KeyboardInterrupt:
        sys.exit("중단됨. 같은 명령으로 이어서 실행")


if __name__ == "__main__":
    main(*sys.argv[1:])
