"""Personalization loop: stretches the player marked with Enter are trained in, and the new model replaces the one in use
only if it is not worse (docs/PERSONALIZE.md).

  personalize.py          collect, train, merge, compare with the model in use, replace best.txt when every condition holds
  personalize.py undo     back to the model before the last replacement; once more brings the replacement back
  personalize.py trial    the whole loop on the GPU without a player: the model in use plays over left hands of training
                          songs and the judge's `liked` rule presses Enter; best.txt is never replaced
  personalize.py dry      the same in a temporary folder with stand-ins for training and generation, on the CPU
  personalize.py ce <run folder>     (called by the loop)
DATA=<name or path> names the training data of the model in use when it is not data.json.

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
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import live_solo as s  # noqa: E402
import solo_judge as j  # noqa: E402
import two_hand as h  # noqa: E402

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

    def current(self):
        with open(self.best) as f:
            return f.read().strip()


def in_use(c):
    """The model in use: weights, adapter, its training log, the plan of the personal run that made it (or None), its data."""
    old = c.current()
    lora = adapter_of(old, c.base)
    log, plan = read(os.path.join(os.path.dirname(lora), "train.json")) or {}, read(os.path.join(os.path.dirname(lora), "plan.json"))
    if plan:
        return old, lora, log, plan, plan["data"]
    data = os.environ.get("DATA", "data")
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
    held = known["test"] | {x["title"] for x in new[EVERY - 1::EVERY]}
    train, test = [x for x in liked if x["title"] not in held], [x for x in liked if x["title"] in held]
    n = sum(size(x) for x in new if x["title"] not in held)
    if n < NEED:
        raise SystemExit(f"표시한 구간 부족: {'지난 개인화 뒤 ' if prev else ''}새 학습 구간 {n}개, 필요 {NEED}개. 연주하며 Enter로 "
                         f"{math.ceil((NEED - n) * EVERY / (EVERY - 1))}곳쯤 더 표시한 뒤 다시 실행({SPAN // 1000}초 안의 표시는 하나로 셈)")
    # held-out error of the first model of the line: small losses must not add up over several rounds
    anchor = (prev.get("anchor") or log["heldout"]["0"]["true_lh"]["rh"]) if prev else None
    plan = {"old": old, "adapter": lora, "data": data, "trial": trial, "updates": UPDATES, "save": SAVE, "lr": LR, "share": SHARE, "anchor": anchor,
            "temp": s.setting(old), "live": log.get("live_lengths", 1), "drift": log.get("drift", 0), "lag": log.get("lag", 0), "keys": log.get("keys", 0),
            "train": [x["title"] for x in train], "test": [x["title"] for x in test]}
    run = f"{c.root}/personal/{hashlib.sha1(json.dumps([plan, train, test]).encode()).hexdigest()[:10]}"
    if not os.path.exists(f"{run}/plan.json"):
        songs, plan["share"] = mixed(read(data), train)
        rest = stretches(c.sessions, marked=False)
        save(f"{run}/data.json", songs)
        save(f"{run}/test.json", {"liked": test, "rest": rest[::math.ceil(len(rest) / 40) or 1]})
        save(f"{run}/plan.json", plan)
    print(f"표시한 구간 {len(liked)}개: 학습 {len(train)}, 확인용 {len(test)} | 학습 창의 {read(f'{run}/plan.json')['share']:.0%} | {run}", flush=True)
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
    seeds, windows = (1, 2, 3), 100

    def train(self, run, p):
        step(f"{run}/train.log", "scripts/two_hand.py", "train", f"{ARIA}/aria", BASE, f"{run}/data.json", run, p["updates"], p["adapter"], p["lr"], "-",
             p["live"], 0, p["drift"], p["lag"], p["save"], p["keys"])

    def ce(self, run):
        step(f"{run}/ce.log", "scripts/personalize.py", "ce", run)

    def merge(self, run, lora, out):
        step(f"{run}/merge.log", "scripts/live_solo.py", "merge", BASE, lora, f"{ARIA}/aria", out)

    def gen(self, run, weights, songs, out, seed):
        step(f"{run}/gen.log", "scripts/live_solo.py", "gen", f"{ARIA}/aria", weights, songs, out, 8, "lh", 1, s.setting(weights), seed)


class Dry:
    """Stand-ins: files of the same shape without a model. The generated right hand is the real one."""
    seeds, windows, held = (1,), 150, {0: 2.87, 150: 2.86, 300: 2.88}

    def train(self, run, p):
        for u in list(self.held)[1:]:
            put(f"{run}/lora_{u}.pt", "stand-in")
        save(f"{run}/train.json", {"heldout": {str(u): {"true_lh": {"rh": v}} for u, v in self.held.items()}})

    def ce(self, run):
        n = {k: len(v) for k, v in read(f"{run}/test.json").items()}
        save(f"{run}/ce.json", {k: {"old": [1.9] * n[k], "new": [1.9 - d] * n[k]} for k, d in (("liked", 0.1), ("rest", 0.02))})

    def merge(self, run, lora, out):
        put(out, "stand-in")

    def gen(self, run, weights, songs, out, seed):
        rows = []
        for x, mid in h.eval_windows(read(songs)):
            part = [n for n in x["notes"] if mid <= n[0] < mid + h.GEN_MS]
            real = [n for n in part if n[4]]
            rows.append({"title": x["title"], "t0": mid - h.PROMPT_MS, "left": [n for n in part if not n[4]], "gen": real, "real": real})
        save(out, rows)


def chosen(run):
    """The number of updates with the lowest right-hand error on the held-out songs, that error, and the error at the start."""
    held = {int(k): v["true_lh"]["rh"] for k, v in read(f"{run}/train.json")["heldout"].items()}
    n = min((k for k in held if k), key=held.get)
    return n, held[n], held[0]


def stretch_ce(m, songs):
    """Right-hand cross-entropy of every stretch, read once from its start."""
    return [h.heldout_ce(m, [{**x, "held": True}], 1)["true_lh"]["rh"] for x in songs]


def ce(run):
    """Error of the old and the new adapter on stretches neither was trained on: marked ones, and unmarked music of the same
    sessions. Only a gain on the marked ones that the unmarked ones do not share is a move toward the player's taste."""
    p, sets, out = read(f"{run}/plan.json"), read(f"{run}/test.json"), {}
    m = h.Model(f"{ARIA}/aria", BASE, p["adapter"])
    for who in ("old", "new"):
        if who == "new":
            sd = m.torch.load(f"{run}/lora_{chosen(run)[0]}.pt")
            m.lora.load_state_dict(sd["lora"])
            m.vec.load_state_dict(sd["vec"])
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


def judged(c, run, who, seeds):
    """The judge's report on the windows of all seeds together."""
    rows = [x for k in seeds for x in read(f"{run}/{who}_s{k}.json")]
    save(f"{run}/{who}.json", rows)
    with contextlib.redirect_stdout(io.StringIO()):
        j.score(f"{run}/{who}.json", c.judge, f"{run}/data.json", f"{run}/{who}_score.json")      # copies are counted against the marked stretches too
    return read(f"{run}/{who}_score.json")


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


def personalize(c, r, trial=False):
    run = collect(c, trial)
    if read(f"{run}/report.json"):
        print("이미 끝난 시도. 표시가 늘거나 사용 모델이 바뀌면 새로 학습")
        return show(run)
    p = read(f"{run}/plan.json")
    with gpu(c.lock):
        if str(p["updates"]) not in (read(f"{run}/train.json") or {}).get("heldout", {}):        # written after the last adapter
            print(f"학습 {p['updates']}회", flush=True)
            r.train(run, p)
        n, now, start = chosen(run)
        merged, limit = f"{run}/merged_{n}.safetensors", (p["anchor"] or start) + CE_TOL
        if not read(f"{run}/ce.json"):
            print("표시한 구간의 오차 측정", flush=True)
            r.ce(run)
        rep = {"old": p["old"], "new": merged, "updates": n, "ce_old": start, "ce_new": now, "ce_limit": limit, "ce_ok": now <= limit,
               "move": move(read(f"{run}/ce.json")), "judge": {}}
        if rep["ce_ok"]:                                                         # a model that fails here is not worth 30 min
            if not os.path.exists(merged):
                print("가중치 합치기", flush=True)
                r.merge(run, f"{run}/lora_{n}.pt", merged + ".part")
                os.replace(merged + ".part", merged)
            put(f"{run}/temp.txt", p["temp"] + "\n")                                # played the same way as the model it comes from
            for who, w in (("new", merged), ("old", p["old"])):
                for k in r.seeds:
                    out = f"{run}/{who}_s{k}.json"
                    if not os.path.exists(out):
                        print(f"제외 곡 솔로 생성: {who}, 난수 {k}", flush=True)
                        r.gen(run, w, c.songs, out + ".part", k)
                        os.replace(out + ".part", out)
    if rep["ce_ok"]:
        rep["judge"] = {who: judged(c, run, who, r.seeds) for who in ("old", "new")}
    rep["pass"] = rep["ce_ok"] and rep["judge"]["new"]["pass"]
    rep["result"] = "시험 실행이라 교체하지 않음" if trial else "조건 미달, 기존 모델 유지" if not rep["pass"] else \
        "새 모델로 교체. 되돌리기: personalize.sh undo" if adopt(c, p["old"], merged) else "통과했으나 그사이 best.txt가 바뀌어 교체하지 않음"
    save(f"{run}/report.json", rep)
    show(run)


def show(run):
    r = read(f"{run}/report.json")
    print(f"\n기존 {r['old']}\n새   {r['new']} (제외 곡 오차가 가장 낮은 {r['updates']}회 저장본)")
    print(f"제외 곡 오른손 오차: {r['ce_old']:.3f} -> {r['ce_new']:.3f} (허용 {r['ce_limit']:.3f} 이하) {'통과' if r['ce_ok'] else '미달'}")
    if r["judge"]:
        print("채점             화성  선율  박    반복  | 취향  학습 자료의 8음 반복")
        for who, name in (("old", "기존"), ("new", "새  ")):
            v = r["judge"][who]
            g, ok = v["sets"]["gen"], "통과" if v["pass"] else "미달"
            print(f"{name} {v['windows']}구간 {ok} ", "  ".join(f"{g['share_inside'][f]:.2f}" for f in ("harmony", "melody", "beat", "loop")),
                  f" | {g['taste_share']:.2f}  {g['median']['copied']:.3f}")
        print(f"(기준: 네 지표 각 {j.NEED:.2f} 이상)")
    print("학습에 쓰지 않은 구간의 오른손 오차 변화(음수가 가까워짐)")
    for k, name in (("liked", "표시한 구간"), ("rest", "같은 연주의 표시하지 않은 구간")):
        m = r["move"][k]
        print(f"  {name} {m['n']}개" + (f": {m['mean']:+.3f}" if m["n"] else "") + (f" ± {m['err']:.3f}" if m["n"] > 1 else ""))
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


def trial(c, r, adopting=False):
    """The loop with a player whose taste is known: fast, long lines (solo_judge.liked). The left hands come from training
    songs, so the held-out songs stay unseen."""
    old, _, _, _, data = in_use(c)
    folder = f"{c.root}/personal/trial_{hashlib.sha1(f'{old} {s.setting(old)} {r.windows}'.encode()).hexdigest()[:10]}"
    songs, seen = [], set()
    for x in read(data):
        if not j.held(x) and x["title"] not in seen:                     # data files repeat songs
            seen.add(x["title"])
            songs.append({**x, "at": [t for t, _, _ in j.windows(x["notes"]) if t - h.PROMPT_MS >= min(n[0] for n in x["notes"])]})
    at = [(i, t) for i, x in enumerate(songs) for t in x["at"]]
    pick = set(at[::max(1, len(at) // r.windows)][:r.windows])
    songs = [{**x, "at": [t for t in x["at"] if (i, t) in pick]} for i, x in enumerate(songs)]
    if not os.path.exists(f"{folder}/rows.json"):
        save(f"{folder}/songs.json", songs)
        with gpu(c.lock):
            print(f"가상 연주 생성 {len(pick)}구간", flush=True)
            r.gen(folder, old, f"{folder}/songs.json", f"{folder}/rows.part", 9)
        os.replace(f"{folder}/rows.part", f"{folder}/rows.json")
    c.sessions = f"{folder}/sessions"
    sessions_from(read(f"{folder}/rows.json"), c.sessions)
    personalize(c, r, trial=not adopting)


def dry():
    """All of it in a temporary folder: sessions, attempt, replacement, undo."""
    with tempfile.TemporaryDirectory() as t:
        c = Place(t, lock=f"{t}/lock")
        put(c.best, Place().current() + "\n")
        trial(c, Dry(), adopting=True)
        undo(c)
        assert c.current() == Place().current() and not os.path.exists(c.lock)
    print("흐름 점검 끝. 위 숫자는 모델 없이 만든 값이며 best.txt와 연주 기록은 그대로")


def main(mode="run", *a):
    for x in (signal.SIGTERM, signal.SIGHUP):                            # leave through `finally`: stop the child, free the lock
        if signal.getsignal(x) != signal.SIG_IGN:                        # nohup
            signal.signal(x, lambda *_: sys.exit("중단됨. 같은 명령으로 이어서 실행"))
    try:
        {"run": lambda: personalize(Place(), Real()), "undo": lambda: undo(Place()), "trial": lambda: trial(Place(), Real()), "dry": dry, "ce": ce}[mode](*a)
    except KeyboardInterrupt:
        sys.exit("중단됨. 같은 명령으로 이어서 실행")


if __name__ == "__main__":
    main(*sys.argv[1:])
