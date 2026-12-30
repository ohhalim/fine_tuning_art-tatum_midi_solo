"""Puts a solo of the model into a track before the set: at its drop, in its time, over its chords. docs/DJ_SOLO.md

    make.py show <track>                                        beats, key, chords and the places where it drops
    make.py solo <track> [--bar B] [--place before|on] [--bars 8] [--many 32] [--clock 1.6 | 1.2-2.0 | 0] [--like no] [--model W] [--out DIR]
                         [--chords "Am7 F C G"]              its chords as you know them, a bar each, from the first bar of the solo on
    make.py hear <plan.json> [--take K] [--sound S]              the best six (or one) as short pieces of the track with the solo, to compare
    make.py mix  <plan.json> [--take K] [--sound S]              the chosen solo as sound: the track with it, a sampler loop, MIDI
    make.py list                                                 the tracks rekordbox has analysed and whose files are here
<track>: a file, or part of its name as rekordbox lists it. Bars count from 1, as on the screen of a player. Take 1 is the best.
With --json every line is an object: {"step", "part"} on the way, {"done": ...} or {"error": ..., "ours"} at the end; ours: said for the user. The studio page uses it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import choose
import chords as names_of
import like
import rekordbox
import solo as d
from sounds import SOUNDS

BOX = os.environ.get("DJ_BOX", "/Users/ohhalim/git_box/two_hand/dj")
ARIA = "/Users/ohhalim/git_box/t3_aria/aria"
MINE = f"{BOX}/mine"                      # what has learned the player's own lines, see like.py
FACTORY = "/Library/Audio/Presets/Xfer Records/Serum Presets/Presets"
SOUND = next(iter(SOUNDS))
CLOCK, OFTEN = 1.6, 1                    # the only clock that passed its test (docs/DJ_SOLO.md); 0: the solo is not bound to the beat


class Wrong(Exception):
    pass


def plain(x):
    """A name for comparing: Korean letters come whole or in parts."""
    return unicodedata.normalize("NFC", x).lower()


def library():
    """[(name, file, BPM)] of the tracks rekordbox has analysed and whose files are here. Its analysis keeps the name of a file without
    the folder, so the folders of <DJ_BOX>/music.json are looked through."""
    try:
        with open(f"{BOX}/music.json", encoding="utf-8") as f:
            folders = json.load(f)
    except (OSError, ValueError):
        folders = None
    if not folders or not isinstance(folders, list) or not all(isinstance(x, str) for x in folders):
        raise Wrong(f"음악 폴더를 알 수 없습니다. {BOX}/music.json에 폴더를 적어 주세요. 예: [\"/Users/이름/Music\"]")
    folders = [os.path.expanduser(x) for x in folders]
    if gone := [x for x in folders if not os.path.isdir(x)]:
        raise Wrong(f"{BOX}/music.json에 적힌 폴더가 없습니다: {', '.join(gone)}")
    files = {}
    for top in folders:
        for d, _, names in os.walk(top):
            for n in names:
                files.setdefault(plain(n), []).append(f"{d}/{n}")
    found = {}
    for x in rekordbox.tracks():
        found.setdefault(plain(os.path.basename(x["path"])), []).append(x)
    out = []
    for n, x in found.items():
        same = list({os.path.getsize(p): p for p in reversed(files.get(n, []))}.values())                    # a copy in another folder is not another track
        for p in same:
            r, two = rekordbox.fitting(x, p), len(same) > 1
            if two and abs(r["beats"][-1][0] / 1000 - (rekordbox.seconds(p) or 0)) > 1.5:           # another file of that name
                continue
            name = os.path.splitext(os.path.basename(p))[0].strip()
            out.append((f"{name} ({os.path.basename(os.path.dirname(p))})" if two and name else name, p, r["beats"][0][2]))
    return sorted((x for x in out if x[0]), key=lambda x: plain(x[0]))


def track_of(what):
    """The file a name means."""
    if os.path.isfile(what):
        return os.path.abspath(what)
    hits = [x for x in library() if all(w in plain(x[0]) for w in plain(what).split())]
    if len(hits) != 1:
        raise Wrong("그런 곡이 없습니다." if not hits else "여러 곡이 맞습니다. 더 길게 적어 주세요:\n  " + "\n  ".join(x[0] for x in hits[:12]))
    return hits[0][1]


def scene(a, bar, place="before", bars=8, clock=CLOCK, chords=""):
    """Where in the track the solo goes. `a`: track.analyse; `bar`: the bar of the drop, from 0. "before": the last `bars` bars up to
    the drop, silent on the very last beat, one note of the chord on the drop itself; "on": from the drop on, ending the same way. `chords`: what the user says they are."""
    first = bar - bars if place == "before" else bar
    one = list(a["bars"])
    if first < 0 or first + bars >= len(one):
        raise Wrong(f"드롭 {'앞' if place == 'before' else '뒤'}에 {bars}마디가 없습니다.")
    beats = a["beats"]
    ends = one[first:first + bars + 2]
    if len(ends) < bars + 2:
        ends.append(min(len(beats) - 1, ends[-1] + 4))
    try:
        names = names_of.line(chords, bars + 1) if chords.strip() else a["chords"][first:first + bars + 1]
    except ValueError as e:
        raise Wrong(f"{e}. 예: Am7 F C G") from None
    c = d.chord(names[-1])
    b0, b1 = one[first], ends[-1]
    count = one[first + bars] - b0                                     # beats of the solo, and the tempo there: a track may change it
    return {"file": a["file"], "bpm": round(60000 * count / (beats[one[first + bars]] - beats[b0]), 3), "count": count, "key": a["key"], "place": place, "bars": bars, "bar": bar, "first": first, "clock": clock,
            "beats": beats[b0:b1 + 1], "chords": [[beats[p], beats[q], n] for p, q, n in zip(ends, ends[1:], names)],
            "start": beats[b0], "end": beats[one[first + bars]], "rest": beats[one[first + bars]] - beats[one[first + bars] - 1],
            "land": sorted(c[1]) if c else None, "pitch": a["pitch"][first:first + bars + 1] if a.get("pitch") else None,
            "use": a["use"][first:first + bars + 1] if a.get("use") and not chords.strip() else None}


def solos(m, s, many=32, temp=1.0, otemp=None, seed=0, tell=None):
    """`many` solos for a scene, each with its numbers."""
    left, out = d.left_hand(s["chords"], times=s.get("often", OFTEN)), []
    clock = tuple(s["clock"]) if isinstance(s["clock"], (list, tuple)) else s["clock"] or 1.0
    grid = d.Grid(s["beats"], 0 if s["clock"] else round((s["end"] - s["start"]) / s["count"] / 10))         # places 10 ms apart, as many as the model knows
    for k in range(many):
        notes = d.on_clock(m, grid, left, s["start"], s["end"], clock=clock, seed=seed + k, temp=temp, otemp=otemp, land=set(s["land"]) if s["land"] else None, rest=s["rest"])
        x = choose.numbers([n for n in notes if n[0] < s["end"]], s["chords"], s["beats"], s["start"], s["end"], s.get("pitch"), s.get("use"))
        out.append({"seed": seed + k, "notes": notes, "numbers": x, "failed": choose.failed(x)})
        if tell:
            tell(k + 1, many)
    return out


def lifted(notes, floor=72):
    """An octave up when most of the solo lies where the bass line and the chords of a track are."""
    p = sorted(n[2] for n in notes)
    up = 12 if p and p[len(p) // 2] < floor and p[-1] + 12 <= 108 else 0
    return [[n[0], n[1], n[2] + up, *n[3:]] for n in notes]


def midi(path, notes, start, bpm):
    """A MIDI file whose bar 1 is `start`, at the tempo of the track."""
    import mido
    f = mido.MidiFile(ticks_per_beat=480)
    t = mido.MidiTrack(); f.tracks.append(t)
    t.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    ev = [(round((x - start) * bpm / 60000 * 480), k, p, v) for a, z, p, v, *_ in notes for x, k, v in ((a, 1, v), (z, 0, 0))]
    now = 0
    for at, on, p, v in sorted(ev):
        t.append(mido.Message("note_on" if on else "note_off", note=p, velocity=v, time=at - now)); now = at
    f.save(path)


def sound_file(name):
    p = name if os.path.isfile(name) else f"{FACTORY}/{name}.fxp"
    if not os.path.isfile(p):
        raise Wrong(f"없는 소리입니다: {name}")
    return p


LEAD = 500.0                                                           # ms of silence before the first place: Serum takes that long to follow its first knob


def played(s, takes, sound):
    """[(notes as played, their sound from LEAD ms before the scene on)] for a sound of Serum."""
    import mix
    fxp = sound_file(sound)
    volume = mix.volume_of(fxp)
    plays = [d.play_times(lifted(t["notes"])) for t in takes]
    try:                                                               # how much the sound itself follows the velocity: only the rest is added
        with open(f"{BOX}/sounds.json", encoding="utf-8") as f:
            own = json.load(f)[os.path.relpath(fxp, FACTORY)[:-4]]["velocity_db"] / 65
    except (OSError, ValueError, KeyError):
        own = 0.0
    jobs = []
    for play in plays:
        part = [(n[0] - s["start"] + LEAD, n[1] - s["start"] + LEAD, n[2], n[3]) for n in play]
        jobs.append((part, (s["end"] - s["start"] + LEAD) / 1000 + 4, mix.dynamics(part, volume, max(0.0, 0.14 - max(0.0, own)))))
    return list(zip(plays, mix.render(jobs, sound=fxp)))


def pieces(s, takes, names, folder, sound=SOUND, around=4, tell=None):
    """A short file for each take: `around` bars of the track, the solo in it, and as many bars after the drop."""
    import mix
    beat = 60000 / s["bpm"]
    track, side = mix.fits(mix.decode(s["file"]))[0], around * 4 * beat / 1000
    whole, a = mix.loudness(track), max(0.0, s["start"] / 1000 - side)
    part, out = track[int(a * mix.RATE):int((s["end"] / 1000 + side) * mix.RATE)], []
    for k, ((play, dry), name) in enumerate(zip(played(s, takes, sound), names)):
        here = [[n[0] - a * 1000, n[1] - a * 1000, *n[2:]] for n in play]
        x, levels = mix.into(part, dry, (s["start"] - LEAD) / 1000 - a, here, beat, drop=s["end"] / 1000 - a if s["place"] == "before" else None, whole=whole)
        mix.write(f"{folder}/{name}.wav", x)
        out.append({"file": f"{folder}/{name}.wav", "levels": levels, "start": s["start"] / 1000 - a, "end": s["end"] / 1000 - a})
        if tell:
            tell(k + 1, len(takes))
    return out


def mixed(s, notes, folder, name, sound=SOUND):
    """Files of one solo, those with sound named after it (rekordbox may hold the ones of another sound): the track with it, the solo alone for a sampler pad (as many bars again of silence, so that a pad on repeat
    comes back in time), and MIDI. -> {what: path, "levels": numbers}"""
    import numpy as np
    import mix
    os.makedirs(folder, exist_ok=True)
    beat, base = 60000 / s["bpm"], f"{folder}/" + re.sub(r"\]$", lambda _: f" {called(sound)}]", name)
    (play, dry), = played(s, [{"notes": notes}], sound)
    out = {"track": base + ".wav", "sampler": base + " (샘플러).wav", "midi": f"{folder}/{name}.mid"}
    midi(out["midi"], play, s["start"], s["bpm"])
    track, turned = mix.fits(mix.decode(s["file"]))                    # before the solo comes in: its bars would be turned down twice
    done, out["levels"] = mix.into(track, dry, (s["start"] - LEAD) / 1000, play, beat, drop=s["end"] / 1000 if s["place"] == "before" else None)
    out["levels"]["turned"] = turned
    mix.write(out["track"], done)
    n = 2 * round((s["end"] - s["start"]) / 1000 * mix.RATE)           # exactly twice the bars: the pad's loop
    alone = dry[round(LEAD / 1000 * mix.RATE):][:n]
    alone = np.vstack([alone, np.zeros((n - len(alone), 2), alone.dtype)])
    alone = alone + mix.echo(alone, beat)
    mix.write(out["sampler"], mix.limit(alone * 10 ** ((-14 - mix.loudness(alone[:n // 2])) / 20)))
    return out


def called(sound):
    """The name of a sound inside the brackets of a file name."""
    return re.sub(r"[\[\]]+", "", safe(re.sub(r"\.fxp$", "", os.path.basename(sound))))


def safe(x):
    return re.sub(r'[/:\\]+', "_", x)[:80].strip()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("list", "show", "solo", "hear", "mix")); p.add_argument("name", nargs="?", default="")
    p.add_argument("--bar", type=int); p.add_argument("--place", choices=("before", "on"), default="before"); p.add_argument("--bars", type=int, default=8)
    p.add_argument("--many", type=int, default=32); p.add_argument("--clock", default=""); p.add_argument("--chords", default=""); p.add_argument("--like", choices=("yes", "no"), default="yes"); p.add_argument("--model", default=""); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--take", type=int, default=0); p.add_argument("--sound", default=SOUND); p.add_argument("--out", default=f"{BOX}/out"); p.add_argument("--json", action="store_true")
    o = p.parse_args(argv)
    say = lambda **x: print(json.dumps(x, ensure_ascii=False), flush=True) if o.json else None
    text = lambda x: None if o.json else print(x, flush=True)
    try:
        {"list": listed, "show": show, "solo": solo, "hear": hear, "mix": mix_down}[o.what](o, say, text)
    except Wrong as e:
        say(error=str(e), ours=True)
        sys.exit(1 if o.json else str(e))
    except Exception as e:
        ours = type(e).__name__ == "Failed"                             # mix.Failed: said in words already
        say(error=str(e) if ours else f"{type(e).__name__}: {e}", ours=ours)
        if ours:
            sys.exit(1 if o.json else str(e))
        raise


def listed(o, say, text):
    out = library()
    say(done=[{"file": p, "name": n, "bpm": b} for n, p, b in out])
    [text(f"{b:6.1f}  {n}") for n, p, b in out]


def show(o, say, text):
    import track
    file = track_of(o.name)
    say(step="곡 분석")
    a = track.cached(file, f"{BOX}/tracks")
    text(f"{os.path.basename(file)}: {a['bpm']} BPM, 조 {a['key']}, {len(a['bars'])}마디")
    for q in a["drops"]:
        t = a["beats"][a["bars"][q["bar"]]] / 1000
        text(f"  드롭 후보 {q['bar'] + 1}마디 ({int(t // 60)}:{t % 60:04.1f}) 뚜렷함 {q['score']:.2f}  앞 8마디 코드: {' '.join(a['chords'][max(0, q['bar'] - 8):q['bar'] + 1])}")
    if o.what == "show":
        say(done={**{k: a[k] for k in ("file", "length", "bpm", "key", "chords", "low", "full", "bars", "grid")}, "clear": a["tuning_trust"] >= track.TONES and a["key_trust"] >= track.UNSURE, "beats": a["beats"],
                  "drops": [{**q, "bar": q["bar"] + 1, "ms": a["beats"][a["bars"][q["bar"]]]} for q in a["drops"]]})
    return a


def solo(o, say, text):
    a = show(o, say, text)
    if o.bar is None and not a["drops"]:
        raise Wrong("드롭을 찾지 못했습니다. --bar로 마디를 정해 주세요.")
    clock = CLOCK if not o.clock else tuple(map(float, o.clock.split("-"))) if "-" in o.clock else float(o.clock)
    s = scene(a, o.bar - 1 if o.bar else a["drops"][0]["bar"], o.place, o.bars, clock, o.chords)
    say(step="모델 여는 중")
    import live_solo as live
    w = o.model or open("/Users/ohhalim/git_box/two_hand/best.txt").read().strip()
    m, t = live.MlxModel(ARIA, w), time.time()
    temp, otemp = live.temps(live.setting(w))[:2]
    takes = solos(m, s, o.many, temp, otemp, o.seed, lambda k, n: say(step="솔로 만드는 중", part=k / n))
    mine = None
    if o.like == "yes" and like.ready(MINE):
        say(step="내 라인과 견주는 중")
        try:
            del m
            mine = like.Judge(MINE, ARIA, os.path.join(os.path.dirname(ARIA), "ckpt", "model-gen.safetensors")).scores([like.line(x["notes"], s["end"]) for x in takes])
        except Exception as e:                                        # the solos are there all the same, in the other order
            text(f"내 라인과 견주지 못했습니다: {type(e).__name__}: {e}")
            print(f"like: {type(e).__name__}: {e}", file=sys.stderr)
        else:
            for x, v in zip(takes, mine):
                x["numbers"]["like"] = v
            mine = [-math.inf if v is None else v for v in mine]
    order = choose.rank([x["numbers"] for x in takes], mine)
    name = safe(os.path.splitext(os.path.basename(a["file"]))[0])
    called = folder = f"{o.out}/{name} {s['bar'] + 1}마디{'' if o.place == 'before' else ' 드롭부터'}"
    while os.path.exists(folder):                                      # rekordbox may hold files of the one made before
        folder = f"{called} {int(folder[len(called):] or 1) + 1}"
    os.makedirs(folder)
    with open(f"{folder}/plan.json", "w", encoding="utf-8") as f:
        json.dump({"name": name, "file": os.path.basename(folder), "model": w, "made": time.strftime("%Y-%m-%d %H:%M"), "scene": s, "long": rekordbox.seconds(a["file"]), "takes": takes, "order": order, "liked": mine is not None}, f, ensure_ascii=False)
    text(f"솔로 {len(takes)}개를 {time.time() - t:.0f}초에 만들었습니다. 기준을 모두 지킨 것 {sum(not x['failed'] for x in takes)}개{', 내 라인과 닮은 순서' if mine else ''}\n  {folder}/plan.json")
    say(done=f"{folder}/plan.json")


def plan_of(o):
    try:
        with open(o.name, encoding="utf-8") as f:
            x = json.load(f)
        if not 0 <= o.take <= len(x["order"]):
            raise Wrong(f"솔로는 1부터 {len(x['order'])}까지입니다.")
        now = rekordbox.seconds(x["scene"]["file"]) if x.get("long") else None
        if now and abs(now - x["long"]) > .05:                         # exported again: the drop may lie elsewhere
            raise Wrong("솔로를 만든 뒤에 원래 곡 파일이 바뀌었습니다(길이가 다름). 솔로를 새로 만들어 주세요.")
        return x, os.path.dirname(os.path.abspath(o.name))
    except (OSError, ValueError, KeyError):
        raise Wrong("plan.json이 아닙니다. 먼저 solo로 솔로를 만들어 주세요.") from None


def hear(o, say, text):
    x, folder = plan_of(o)
    ks = [o.take] if o.take else list(range(1, min(6, len(x["order"])) + 1))
    say(step="소리 만드는 중")
    out = pieces(x["scene"], [x["takes"][x["order"][k - 1]] for k in ks], [f"듣기 {k}" for k in ks], folder, o.sound, tell=lambda k, n: say(step="소리 만드는 중", part=k / n))
    say(done=[{"take": k, **y} for k, y in zip(ks, out)])
    [text(f"  {y['file']}  {y['levels']}") for y in out]


def mix_down(o, say, text):
    x, folder = plan_of(o)
    k = o.take or 1
    say(step="곡에 솔로를 넣는 중")
    out = mixed(x["scene"], x["takes"][x["order"][k - 1]]["notes"], folder, f"{x.get('file', x['name'])} [솔로 {k}]", o.sound)
    say(done=out)
    [text(f"  {a}: {b}") for a, b in out.items()]


if __name__ == "__main__":
    main()
