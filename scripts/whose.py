"""Has the model learned this player, or only become worse at being itself? (docs/PERSONALIZE.md, "정말 나를 배웠는지")

  whose.py run [<own.json>]     the player's recordings as read by own_playing.py. About half an hour of GPU time
  whose.py inside <out.json>    the same for personalize.py, which does not take a model that fails here

Solos cannot answer this for one player: how much closer they come is a tenth or two of the way from one pianist to another, less than
the chance of thirty solos (TWO_HAND_OVERFIT.md, the review after 145). What can be measured is who foresees the player's own right hand.
Recordings are kept out in turn, the lesson of personalize.py is taught on the others, and on those kept out the lesson's model is read
against the model it started from and against the same lesson given to other pianists (<root>/others/*.pt, whose start is others/start.txt).
Pitch and time only: touch and length also tell one keyboard from another.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import own_playing as own  # noqa: E402
import personalize as p  # noqa: E402
import two_hand as h  # noqa: E402

FOLDS, LEAST = 4, 3             # rounds; recordings over different left hands without which nothing can be said
ENOUGH = 100                    # right-hand notes that make a recording one to be tested on; others are only learned
MARGIN, MOST = .02, .75         # more than the others' lessons by this much a note, on this share of the recordings


class Unknown(SystemExit):
    """There is no telling from these recordings. A step that fails is another matter: it is run again."""


def same_hand(a, b, notes=12, ms=20):
    """Do both have one and the same left hand where they overlap? Takes over one left hand share its clock (record_takes.py), and long ones are cut
    at the rests of either (own_playing.cut_long), so that their parts need not begin together. A cadence two tunes share is not enough."""
    x, y = ([n for n in r["notes"] if not n[4]] for r in (a, b))
    if not x or not y:
        return False
    lo, hi = max(min(n[0] for n in v) for v in (x, y)) - ms, min(max(n[0] for n in v) for v in (x, y)) + ms
    x, y = ([n for n in v if lo <= n[0] <= hi] for v in (x, y))
    at = {(n[0] // ms, n[2]) for n in y}
    same = sum(any((n[0] // ms + d, n[2]) in at for d in (-1, 0, 1)) for n in x)
    return min(len(x), len(y)) >= notes and same >= .8 * max(len(x), len(y))


def groups(songs):
    """Recordings that share a left hand or a tune are one: who has learned one of them knows half of the other."""
    out = []
    for x in songs:
        near = [g for g in out if any(own.again(x, y) or own.again(y, x) or same_hand(x, y) for y in g)]
        out = [g for g in out if g not in near] + [[y for g in near for y in g] + [x]]
    return out


def rounds(gs, rng):
    """Which groups each round keeps out: every group once, at most FOLDS rounds of about the same number of notes."""
    gs, out = list(gs), [[] for _ in range(min(FOLDS, len(gs)))]
    rng.shuffle(gs)
    for g in sorted(gs, key=lambda g: -sum(len(x["notes"]) for x in g)):
        min(out, key=lambda r: sum(len(x["notes"]) for q in r for x in q)).append(g)
    return out


def error(m, notes):
    """Error of pitch and time of the right hand, summed, and its number of notes. The hand is not counted, nor is touch."""
    torch, (ns, t0) = m.torch, h.window(notes, None, start=0)
    toks = h.to_tokens(ns, t0)
    x = torch.tensor([m.ids(toks)], device=m.dev)
    at = torch.tensor([i for i, t in enumerate(toks) if i > 2 and isinstance(t, tuple) and t[0] == h.INST[1]], device=m.dev)
    with torch.no_grad():
        lp = torch.log_softmax(m.net(x[:, :-1]).float()[0], -1)
    right = lp[at - 1][:, m.rh_t]
    same = m.rh_p[None] == torch.tensor([toks[i][1] for i in at.tolist()], device=m.dev)[:, None]
    pitch = torch.logsumexp(right, -1) - torch.logsumexp(right.masked_fill(~same, -math.inf), -1)
    return (pitch.sum() - lp[at].gather(-1, x[0, at + 1][:, None]).sum()).item(), len(at)


def verdict(rows, seed=0):
    """rows: for each recording {"start": error a note, "me": ..., "others": {name: ...}}. All four must hold."""
    n, rng = len(rows), random.Random(seed)
    mean = lambda v: sum(v) / len(v)                                                         # noqa: E731
    me = [x["start"] - x["me"] for x in rows]
    names = sorted(rows[0]["others"])
    them = {a: [x["start"] - x["others"][a] for x in rows] for a in names}
    more = [a - mean([them[k][i] for k in names]) for i, a in enumerate(me)]
    draws = sorted(mean([me[rng.randrange(n)] for _ in range(n)]) for _ in range(5000))
    out = {"recordings": n, "gain": mean(me), "low": draws[124], "high": draws[4874], "others": {a: mean(v) for a, v in them.items()}, "more": mean(more), "better": sum(x > 0 for x in more)}
    out["tests"] = {"gain": out["low"] > 0, "every": all(mean(me) > v for v in out["others"].values()), "more": out["more"] > MARGIN, "most": out["better"] >= MOST * n}
    out["pass"] = all(out["tests"].values())
    return out


def say(v):
    t = lambda k: "충족" if v["tests"][k] else "미달"                                          # noqa: E731
    print(f"\n빼 둔 녹음 {v['recordings']}개에서 내 오른손을 얼마나 더 잘 맞히는가(음마다, 클수록 좋음)")
    print(f"  내 녹음을 배운 모델: {v['gain']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]  기본 모델보다 나음: {t('gain')}")
    print("  다른 피아니스트를 배운 모델: " + ", ".join(f"{a} {x:+.3f}" for a, x in v["others"].items()) + f"  모두보다 나음: {t('every')}")
    print(f"  그 평균보다 {v['more']:+.3f}(기준 {MARGIN} 초과): {t('more')}, 녹음 {v['recordings']}개 중 {v['better']}개에서 나음(기준 {MOST:.0%}): {t('most')}")
    print("  판정:", "이 모델은 나를 배웠음. 솔로에 드러나는 정도는 사람 사이 차이의 10~20%쯤" if v["pass"]
          else "나를 배웠다고 말할 수 없음. 서로 다른 왼손 위에서 친 녹음을 더하는 것이 먼저", flush=True)


def check(songs, folder, base, start, others, train, log=print):
    """songs: whole recordings or their stretches, `title` telling which belong together. -> the rows of verdict."""
    by = {}
    for x in songs:
        by.setdefault(x["title"], []).append(x)
    whole = [{"title": t, "notes": h.order([n for x in v for n in x["notes"]])} for t, v in by.items()] if any(len(v) > 1 for v in by.values()) else songs
    cut = {t: [y for x in v for y in p.pieces(x)] for t, v in by.items()}
    gs = [g for g in groups(whole) if sum(n[4] for x in g for y in cut[x["title"]] for n in y["notes"]) >= ENOUGH]
    if len(gs) < LEAST:
        raise Unknown(f"오른손이 충분하고 왼손이 서로 다른 녹음 {len(gs)}개. {LEAST}개 이상 필요")
    out, errors = rounds(gs, random.Random(0)), p.read(f"{folder}/errors.json") or {}
    for k, away in enumerate(out):
        gone = {x["title"] for g in away for x in g}
        run, lesson = f"{folder}/{k}", [x for x in songs if x["title"] not in gone]
        if sum(map(p.size, lesson)) < p.NEED:
            raise Unknown(f"녹음이 모자람: 학습 창 {sum(map(p.size, lesson))}개, 필요 {p.NEED}개")
        if not os.path.exists(f"{run}/plan.json"):
            data, share = p.mixed(base, [{**x, "artist": "me"} for x in lesson])
            p.save(f"{run}/data.json", data)
            tests = [y for t in sorted(gone) for y in cut[t]]
            p.save(f"{run}/test.json", {"liked": [], "own": tests, "rest": []})
            p.save(f"{run}/plan.json", {**start, "trial": True, "updates": p.UPDATES, "save": p.UPDATES, "lr": p.LR, "share": share})
        if str(p.UPDATES) not in (p.read(f"{run}/train.json") or {}).get("heldout", {}):         # written after the adapter, which may have been cut off
            log(f"{k + 1}/{len(out)}번째: {', '.join(sorted(gone))}을 빼고 학습")
            train(run)
    m = None
    for k in range(len(out)):
        tests = p.read(f"{folder}/{k}/test.json")["own"]
        for name, path in (("start", start["adapter"]), ("me", f"{folder}/{k}/lora_{p.UPDATES}.pt"), *others.items()):
            if f"{k} {name}" not in errors:
                m = m or h.Model(f"{p.ARIA}/aria", p.BASE)
                m.net.eval()
                p.wear(m, path)
                errors[f"{k} {name}"] = [[x["title"], *error(m, x["notes"])] for x in tests]
                p.save(f"{folder}/errors.json", errors)
    group, rows = {x["title"]: i for i, g in enumerate(gs) for x in g}, {}
    for key, v in errors.items():
        name = key.split(" ", 1)[1]
        for title, e, n in v:
            a = rows.setdefault(group[title], {}).setdefault(name, [0.0, 0])
            a[0], a[1] = a[0] + e, a[1] + n
    rate = {g: {name: e / n for name, (e, n) in x.items()} for g, x in rows.items()}
    return [{"start": x["start"], "me": x["me"], "others": {a: x[a] for a in others}} for _, x in sorted(rate.items())]


def judge(c, path=None):
    """The verdict on the player's recordings, or an Unknown that says why there is none. The GPU is the caller's."""
    songs = p.read(path or c.own)
    if not songs:
        raise Unknown("읽어 둔 녹음 없음. 먼저 personalize.sh read <녹음 폴더>")
    songs = songs["train"] + songs["test"]
    old, lora, log, prev, data = p.in_use(c)
    first = prev["teacher"] if prev else lora                            # before it has heard the player
    folder = f"{c.root}/others"
    with_ = sorted(f for f in os.listdir(folder) if f.endswith(".pt")) if os.path.isdir(folder) else []
    if len(with_) < 2:
        raise Unknown(f"비교할 피아니스트 모델 없음: {folder}")
    with open(f"{folder}/start.txt") as f:
        if os.path.realpath(f.read().strip()) != os.path.realpath(first):
            raise Unknown("비교할 피아니스트 모델이 지금 기본 모델에서 배운 것이 아니라 비교할 수 없음")
    out = f"{c.root}/personal/whose_{hashlib.sha1(json.dumps([first, [[x['title'], x['notes']] for x in songs], with_]).encode()).hexdigest()[:10]}"
    start = {"adapter": first, "teacher": first, "keys": log.get("keys", int("guide" in log))}
    rows = check(songs, out, p.read(data), start, {f[:-3]: f"{folder}/{f}" for f in with_}, lambda r: p.step(f"{r}/train.log", "scripts/personalize.py", "train", r))
    return {"rows": rows, **verdict(rows)}


def run(path=None):
    c = p.Place()
    with p.gpu(c.lock):
        say(judge(c, path))


def inside(out):
    """For personalize.py, which holds the GPU. Without a verdict `pass` is None and `why` says what is missing."""
    try:
        v = judge(p.Place())
    except Unknown as e:
        v = {"pass": None, "why": str(e)}
    p.save(out, v)


if __name__ == "__main__":
    p.tidy()
    {"run": run, "inside": inside}[sys.argv[1]](*sys.argv[2:])
