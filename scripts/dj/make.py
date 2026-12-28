"""Puts a solo of the model into a track before the set: at its drop, in its time, over its chords. docs/DJ_SOLO.md

    make.py show <track>                                        beats, key, chords and the places where it drops
    make.py solo <track> [--bar B] [--place before|on] [--bars 8] [--many 16] [--clock 1.6 | 1.2-2.0] [--model W] [--out DIR]
    make.py mix  <plan.json> [--take K] [--sound S]              the chosen solo as sound: the track with it, a sampler loop, MIDI
<track>: a file, or part of its name as rekordbox lists it. Bars count from 1, as on the screen of a player.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import choose
import solo as d

BOX = os.environ.get("DJ_BOX", "/Users/ohhalim/git_box/two_hand/dj")
ARIA = "/Users/ohhalim/git_box/t3_aria/aria"
FACTORY = "/Library/Audio/Presets/Xfer Records/Serum Presets/Presets"
SOUND = "Leads/LD 8bitcycle [AF]"
CLOCK = (1.2, 2.0)


class Wrong(Exception):
    pass


def track_of(what):
    """The file a name means."""
    if os.path.isfile(what):
        return os.path.abspath(what)
    import unicodedata
    import rekordbox
    same = lambda x: unicodedata.normalize("NFC", x).lower()
    hits = sorted({x["path"] for x in rekordbox.tracks() if all(w in same(os.path.basename(x["path"])) for w in same(what).split()) and os.path.isfile(x["path"])})
    if len(hits) != 1:
        raise Wrong("그런 곡이 없습니다." if not hits else "여러 곡이 맞습니다. 더 길게 적어 주세요:\n  " + "\n  ".join(os.path.basename(x) for x in hits[:12]))
    return hits[0]


def scene(a, bar, place="before", bars=8, clock=CLOCK):
    """Where in the track the solo goes. `a`: track.analyse; `bar`: the bar of the drop, from 0. "before": the last `bars` bars up to
    the drop, silent on the very last beat, one note of the chord on the drop itself; "on": from the drop on, ending the same way."""
    first = bar - bars if place == "before" else bar
    one = list(a["bars"])
    if first < 0 or first + bars >= len(one):
        raise Wrong(f"드롭 {'앞' if place == 'before' else '뒤'}에 {bars}마디가 없습니다.")
    beats = a["beats"]
    ends = one[first:first + bars + 2]
    if len(ends) < bars + 2:
        ends.append(min(len(beats) - 1, ends[-1] + 4))
    names = a["chords"][first:first + bars + 1]
    c = d.chord(names[-1])
    b0, b1 = one[first], ends[-1]
    return {"file": a["file"], "bpm": a["bpm"], "key": a["key"], "place": place, "bars": bars, "bar": bar, "first": first, "clock": clock,
            "beats": beats[b0:b1 + 1], "chords": [[beats[p], beats[q], n] for p, q, n in zip(ends, ends[1:], names)],
            "start": beats[b0], "end": beats[one[first + bars]], "rest": beats[one[first + bars]] - beats[one[first + bars] - 1],
            "land": sorted(c[1]) if c else None}


def solos(m, s, many=16, temp=1.0, otemp=None, seed=0, tell=None):
    """`many` solos for a scene, each with its numbers."""
    grid, left, out = d.Grid(s["beats"]), d.left_hand(s["chords"]), []
    clock = tuple(s["clock"]) if isinstance(s["clock"], (list, tuple)) else s["clock"]
    for k in range(many):
        notes = d.on_clock(m, grid, left, s["start"], s["end"], clock=clock, seed=seed + k, temp=temp, otemp=otemp, land=set(s["land"]) if s["land"] else None, rest=s["rest"])
        x = choose.numbers([n for n in notes if n[0] < s["end"]], s["chords"], s["beats"], s["start"], s["end"])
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


def mixed(s, notes, folder, name, sound=SOUND, tell=print):
    """Files of one solo: the track with it, the solo alone for a sampler pad (as many bars again of silence, so that a pad on repeat
    comes back in time), and MIDI. -> {what: path, "levels": numbers}"""
    import mix
    os.makedirs(folder, exist_ok=True)
    fxp = sound_file(sound)
    play = d.play_times(lifted(notes))
    beat = 60000 / s["bpm"]
    lead = 100.0                                                       # ms of silence before the first place, for the filter
    part = [(n[0] - s["start"] + lead, n[1] - s["start"] + lead, n[2], n[3]) for n in play]
    volume = mix.knobs(fxp).get("MasterVol", 0.5)
    seconds = (s["end"] - s["start"] + lead) / 1000 + 4
    dry, = mix.render([(part, seconds, mix.dynamics(part, volume))], sound=fxp)
    base = f"{folder}/{name}"
    out = {"midi": base + ".mid", "track": base + ".wav", "sampler": base + " (샘플러).wav"}
    midi(out["midi"], play, s["start"], s["bpm"])
    track = mix.decode(s["file"])
    done, out["levels"] = mix.into(track, dry, (s["start"] - lead) / 1000, play, beat, drop=s["end"] / 1000 if s["place"] == "before" else None)
    mix.write(out["track"], done)
    n = round(2 * s["bars"] * 4 * beat / 1000 * mix.RATE)              # exactly twice the bars: the pad's loop
    alone = dry[round(lead / 1000 * mix.RATE):][:n]
    import numpy as np
    alone = np.vstack([alone, np.zeros((n - len(alone), 2), alone.dtype)])
    alone = alone + mix.echo(alone, beat)
    mix.write(out["sampler"], mix.limit(alone * 10 ** ((-14 - mix.loudness(alone[:n // 2])) / 20)))
    return out


def safe(x):
    return re.sub(r'[/:\\]+', "_", x)[:80].strip()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("show", "solo", "mix")); p.add_argument("name")
    p.add_argument("--bar", type=int); p.add_argument("--place", choices=("before", "on"), default="before"); p.add_argument("--bars", type=int, default=8)
    p.add_argument("--many", type=int, default=16); p.add_argument("--clock", default=""); p.add_argument("--model", default=""); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--take", type=int, default=1); p.add_argument("--sound", default=SOUND); p.add_argument("--out", default=f"{BOX}/out")
    o = p.parse_args(argv)
    if o.what == "mix":
        with open(o.name, encoding="utf-8") as f:
            x = json.load(f)
        take = x["takes"][x["order"][o.take - 1]]
        out = mixed(x["scene"], take["notes"], os.path.dirname(os.path.abspath(o.name)), f"{x['name']} [솔로 {o.take}]", o.sound)
        print("만들었습니다."); [print(f"  {k}: {v}") for k, v in out.items()]
        return
    import track
    file = track_of(o.name)
    a = track.cached(file, f"{BOX}/tracks")
    print(f"{os.path.basename(file)}: {a['bpm']} BPM, 조 {a['key']}, {len(a['bars'])}마디")
    for q in a["drops"]:
        t = a["beats"][a["bars"][q["bar"]]] / 1000
        print(f"  드롭 후보 {q['bar'] + 1}마디 ({int(t // 60)}:{t % 60:04.1f}) 뚜렷함 {q['score']:.2f}  앞 8마디 코드: {' '.join(a['chords'][max(0, q['bar'] - 8):q['bar'] + 1])}")
    if o.what == "show":
        return
    if o.bar is None and not a["drops"]:
        raise Wrong("드롭을 찾지 못했습니다. --bar로 마디를 정해 주세요.")
    clock = CLOCK if not o.clock else tuple(map(float, o.clock.split("-"))) if "-" in o.clock else float(o.clock)
    s = scene(a, o.bar - 1 if o.bar else a["drops"][0]["bar"], o.place, o.bars, clock)
    import live_solo as live
    w = o.model or open("/Users/ohhalim/git_box/two_hand/best.txt").read().strip()
    m, t = live.MlxModel(ARIA, w), time.time()
    temp, otemp = live.temps(live.setting(w))[:2]
    takes = solos(m, s, o.many, temp, otemp, o.seed)
    order = choose.rank([x["numbers"] for x in takes])
    name = safe(os.path.splitext(os.path.basename(file))[0])
    folder = f"{o.out}/{name} {s['bar'] + 1}마디"
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/plan.json", "w", encoding="utf-8") as f:
        json.dump({"name": name, "model": w, "made": time.strftime("%Y-%m-%d %H:%M"), "scene": s, "takes": takes, "order": order}, f, ensure_ascii=False)
    print(f"솔로 {len(takes)}개를 {time.time() - t:.0f}초에 만들었습니다. 기준을 모두 지킨 것 {sum(not x['failed'] for x in takes)}개\n  {folder}/plan.json")


if __name__ == "__main__":
    try:
        main()
    except Wrong as e:
        sys.exit(str(e))
