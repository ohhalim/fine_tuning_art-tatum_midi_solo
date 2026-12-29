"""A model from chosen playing, for the studio page (docs/STUDIO.md).

  train.py <job.json>      {"name", "folder", "artists": [names], "files": [.mid files], "liked": folder of performances, "solos": the same for the player's own solos, "minutes": per pianist, "start": weights}
  train.py index <out>     the pianists of all.json with their songs and minutes
  train.py look <.mid>...  what each recording holds and whether it can be used

What it does is the training step of personalize.py (300 updates at 1e-4 from the model in use, three windows in ten from the
chosen playing, the rest holds the model to its old answers), with the left hand of that playing reduced to held chords, because
chords are what the page's player plays (TWO_HAND_OVERFIT.md, 117 and 124: four pianists, half an hour of each). It never touches
the model that play.sh uses. Each line on stdout is one JSON object for the page.
"""
from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
import own_playing as own  # noqa: E402
import live_solo as s  # noqa: E402
import personalize as p  # noqa: E402
import solo_judge as j  # noqa: E402

ALL = f"{p.ROOT}/all.json"
MINUTES = 30.0                  # of each pianist: what the four pianists of section 124 were learned from
LEAST = 40                      # right-hand notes of a stretch over chords, as solo_judge.plain
CHECK_ROWS, CHECK_PROCESSES = 30, 6


def tell(**x):
    print(json.dumps(x, ensure_ascii=False), flush=True)


def length(x):
    return (x["notes"][-1][0] - x["notes"][0][0]) / 60000


def index(out):
    by = collections.defaultdict(list)
    for x in p.read(ALL):
        by[x["artist"]].append(length(x))
    p.save(out, sorted(({"name": a, "songs": len(v), "minutes": round(sum(v))} for a, v in by.items()), key=lambda x: x["name"]))


def over_chords(songs, rng, weights):
    """Stretches of about 21 s with the left hand as held chords, half of them within one hand's reach."""
    out = []
    for s in songs:
        ns = s["notes"]
        a, e = ns[0][0], ns[-1][0]
        k = max(1, round((e - a) / 21000))
        for i in range(k):
            part = [x for x in ns if a + (e - a) * i / k <= x[0] < a + (e - a) * (i + 1) / k + (i == k - 1)]
            if not any(x[4] for x in part) or all(x[4] for x in part):
                continue
            for every in rng.sample(j.SPACINGS, len(j.SPACINGS)):
                notes = j.block_left(part, every, rng)
                if sum(x[4] for x in notes) >= LEAST and j.fits(notes, weights):
                    out.append({**s, "notes": j.fold(notes) if rng.random() < 0.5 else notes})
                    break
    return out


def pick(songs, minutes, rng):
    """Whole songs in random order until there is enough."""
    songs, out, total = sorted(songs, key=lambda x: (x["title"], len(x["notes"]))), [], 0.0
    rng.shuffle(songs)
    for x in songs:
        if total >= minutes:
            break
        out.append(x)
        total += length(x)
    return out


def from_files(paths):
    """Recordings from MIDI files: (name, notes or None, what to know about it)."""
    out, seen = [], set()
    for name, files in own.recordings(paths) if paths else []:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                two, how, words = own.one_file(files[0][1]) if files[0][0] is None else own.two_files(files)
                lines = own.check(two, how)
        except (own.Refused, OSError, ValueError, EOFError) as e:
            out.append((name, None, str(e)))
            continue
        notes = sorted(([*n, k] for k, q in enumerate(two) for n in q["notes"]), key=lambda n: (n[0], n[4], n[2]))
        if own.same(notes) in seen:
            out.append((name, None, "다른 파일과 같은 연주라 한 번만 씁니다."))
            continue
        seen.add(own.same(notes))
        out.append((name, notes, "; ".join([words] + [w for _, _, w in lines if w])))
    return out


def look(paths):
    tell(files=[{"name": name, "ok": bool(notes), "minutes": round(length({"notes": notes}), 1) if notes else 0, "say": say} for name, notes, say in from_files(paths)])


def lessons(job):
    """The folder personalize.train reads: data.json, test.json, plan.json."""
    rng, weights = random.Random(job["name"]), p.read(f"{p.ROOT}/judge.json")["harmony"]
    chosen, songs = [], p.read(ALL) if job["artists"] else []
    for a in job["artists"]:
        got = pick([x for x in songs if x["artist"] == a], job.get("minutes", MINUTES), rng)
        if not got:
            raise SystemExit(f"{a}의 자료가 없습니다.")
        tell(info=f"{a}: {len(got)}곡, {sum(map(length, got)):.0f}분")
        chosen += got
    read = [(name, own.cut_long(notes)) for name, notes, _ in from_files(job["files"]) if notes]
    mine = [{"title": f"{name} {i}번째" if len(cut) > 1 else name, "notes": x} for name, cut in read for i, x in enumerate(cut, 1)]
    if mine:
        tell(info=f"넣은 MIDI: {len(read)}개, {sum(map(length, mine)):.0f}분")
    liked = []
    if job.get("liked"):                                     # the player's own chords under them are kept as they were played
        with contextlib.redirect_stdout(io.StringIO()):
            s.liked(job["liked"], f"{job['folder']}/liked.json")
        liked = [{**x, "title": f"own liked {x['title']}"} for x in p.read(f"{job['folder']}/liked.json")]
        tell(info=f"마음에 든 솔로: {len(liked)}개, {sum(map(length, liked)):.1f}분")
    turns = []
    if job.get("solos"):                                     # what was marked is not learned twice
        long = 0
        for f, d in s.sessions(job["solos"]):
            got = [{"title": f"own solo {f} {x[0][0]}", "artist": "me", "notes": x} for x in s.turns(d, marked=not liked)]
            turns, long = turns + got, long + sum(map(length, got)) / d.get("pace", 1)
        tell(info=f"내가 친 솔로: {len(turns)}조각, {long:.1f}분")
        liked = liked + turns
    # "own" in front: two_hand.load_songs keeps every title that begins like a held-out song out of training
    first = len(chosen)
    chosen = [{"title": f"own {i} {x['title']}", "artist": "me", "notes": x["notes"]} for i, x in enumerate(chosen + mine)]
    if turns and not chosen:
        raise SystemExit("번갈아 친 짧은 솔로만으로는 본인 쪽으로 옮겨지는 것이 확인되지 않았습니다. 내 녹음 MIDI나 피아니스트를 함께 골라 주세요.")
    if len(chosen) == 1 or not chosen and not liked:
        raise SystemExit("곡이 둘 이상 있어야 합니다. 하나는 학습에서 빼 두고 지나치게 외우는지 확인하는 데 씁니다.")
    if chosen:
        pool = chosen[:first] or chosen                      # beside a pianist's songs the player's own are all learned
        away = pool[::6] if len(chosen) > 2 else pool[:1]
        if 3 * sum(map(length, away)) > sum(map(length, chosen)):            # the first may be the half hour that the others are short beside
            away = sorted(pool, key=length)[:len(away)]
        train, test = over_chords([x for x in chosen if x not in away], rng, weights) + liked, over_chords(away, rng, weights)
    else:
        train, test = [x for i, x in enumerate(liked) if i % 6], liked[::6]
    used = {x["title"] for x in train} | {x["title"] for x in (away if chosen else [])}
    for x, y in zip(mine, chosen[first:]):
        if y["title"] not in used:
            tell(warn=f"{x['title']}: 학습에 쓰지 못했습니다. 오른손 음이 너무 적거나(21초에 {LEAST}음 미만) 두 손의 화음이 맞지 않습니다.")
    test = [y for x in test for y in p.pieces(x)][:8]
    n = sum(map(p.size, train))
    if n < p.NEED or not test:
        raise SystemExit(f"자료가 부족합니다. 학습에 쓸 조각 {n}개(필요 {p.NEED}개), 확인에 쓸 조각 {len(test)}개(필요 1개). 곡을 더 넣어 주세요.")
    c = p.Place()
    c.current = lambda: job["start"]
    old, lora, log, prev, data = p.in_use(c)
    base, share = p.mixed(p.read(data), train)
    run = f"{job['folder']}/run"
    p.save(f"{run}/data.json", base)
    p.save(f"{run}/test.json", {"liked": test, "own": [], "rest": []})
    # one round from a model that others were trained on; the anchor is that model itself
    p.save(f"{run}/plan.json", {"old": old, "adapter": lora, "teacher": prev["teacher"] if prev else lora, "data": data, "trial": True, "updates": p.UPDATES,
                                "save": p.SAVE, "lr": p.LR, "share": share, "anchor": (prev or {}).get("anchor"), "temp": p.s.setting(old),
                                "keys": log.get("keys", int("guide" in log)), "train": [x["title"] for x in train], "test": [x["title"] for x in test]})
    tell(info=f"학습 조각 {len(train)}개, 확인용 {len(test)}개")
    return run


def check(folder, weights, temp):
    """Plays 30 windows of held-out left hands as held chords (virtual clock) and reads the pass rates of section 57."""
    out = f"{folder}/check.json"
    if os.path.exists(out):
        os.remove(out)
    p.put(f"{folder}/jobs.txt", f"{weights} {p.ROOT}/blocks_user.json {out} 100 {temp}\n")
    with open(f"{folder}/check.log", "w") as f:
        r = subprocess.run([sys.executable, "-u", "-W", "ignore", f"{p.ROOT}/batch/many.py", os.path.dirname(HERE), f"{folder}/jobs.txt", str(CHECK_ROWS), str(CHECK_PROCESSES)],
                           stdout=f, stderr=subprocess.STDOUT)
    if r.returncode or not os.path.exists(out):
        return None
    pooled = f"{folder}/check_p"                             # able72.py reads the lines of these windows from <pooled>_score.json, which pool.sh makes
    with open(f"{folder}/check.log", "a") as f:
        if subprocess.run(["bash", f"{p.ROOT}/pool.sh", os.path.relpath(pooled, p.ROOT), out], stdout=f, stderr=subprocess.STDOUT).returncode:
            return None
        r = subprocess.run([sys.executable, "-W", "ignore", f"{p.ROOT}/near108/able72.py", pooled + ".json", "blocks_user"], stdout=subprocess.PIPE, stderr=f, text=True)
    return r.stdout.strip() or None


def go(path):
    job = p.read(path)
    folder = job["folder"]
    tell(step="자료 준비", part=0.02)
    run = lessons(job)
    tell(step="학습", part=0.05)
    with open(f"{run}/train.log", "w") as f:
        q = subprocess.Popen([sys.executable, "-u", "-W", "ignore", f"{os.path.dirname(HERE)}/personalize.py", "train", run], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in q.stdout:
            f.write(line)
            f.flush()
            m = re.match(r"(\d+) \{", line)
            if m:
                tell(step="학습", part=round(0.08 + 0.72 * int(m[1]) / p.UPDATES, 3))
        if q.wait():
            raise SystemExit(f"학습이 실패했습니다. 기록: {run}/train.log")
    n, now, _, top, low, kept = p.chosen(run)
    if not kept:
        raise SystemExit("학습은 끝났지만 원래 능력을 잃어 모델로 만들지 않았습니다. 자료를 바꾸거나 곡을 더 넣어 주세요.")
    tell(step="모델 만들기", part=0.82)
    temp, weights = p.s.setting(job["start"]), f"{folder}/merged.safetensors"
    p.step(f"{folder}/merge.log", "scripts/live_solo.py", "merge", p.BASE, f"{run}/lora_{n}.pt", f"{p.ARIA}/aria", f"{folder}/part.safetensors")
    os.replace(f"{folder}/part.safetensors", weights)
    p.put(f"{folder}/temp.txt", temp + "\n")
    with contextlib.suppress(OSError):
        os.remove(f"{run}/data.json")                        # 100 MB that can be made again
    model = {"name": job["name"], "artists": job["artists"], "files": [os.path.basename(x) for x in job["files"]], "start": job["start"], "updates": n}
    p.save(f"{folder}/model.json", {**model, "check": None})             # stopped from here on, it is a model that was not checked
    tell(step="능력 확인", part=0.88)
    said = check(folder, weights, temp)
    if said is None:
        tell(warn=f"능력은 확인하지 못했습니다. 기록: {folder}/check.log")
    p.save(f"{folder}/model.json", {**model, "check": said})
    tell(step="끝", part=1.0, done=True, check=said)


if __name__ == "__main__":
    if sys.argv[1] == "index":
        index(sys.argv[2])
    elif sys.argv[1] == "look":
        look(sys.argv[2:])
    else:
        go(sys.argv[1])
