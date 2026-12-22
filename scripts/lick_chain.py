#!/usr/bin/env python3
"""Real licks chained over an 8-bar progression vs the current realtime Aria output (docs/experiments/LICK_CHAIN.md).

No model is used for the lick arm: every lick keeps its original intervals, timing and velocities; only one transposition
per lick and its start time are chosen. Note data of real recordings stays outside the repository (run dir).

  lick_chain.py --bank <ref licks report> <pijama root> <bebop manifest> <run dir>
  lick_chain.py --chain <run dir> <report json>            6 lines (3 progressions x seeds 1, 2), left hands, gate
  lick_chain.py --listen <run dir> <report json>           blinded page from the lick arm and the finished Aria runs
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..")):
    sys.path.insert(0, _p)

BPM, BARS = 128.0, 8
BEAT_S = 60.0 / BPM
EIGHTH_S, BAR_S = BEAT_S / 2, BEAT_S * 4
TOTAL_S = BARS * BAR_S
PROGRESSIONS = {"iiVIF": ["Gm7", "C7", "Fmaj7", "Fmaj7"], "rhythmA": ["Bbmaj7", "G7", "Cm7", "F7"],
                "minorA": ["Bm7b5", "E7", "Am7", "Am7"]}
SEEDS = (1, 2)
LIKED = (("18", 1), ("18", 2), ("18", 3), ("18", 4), ("06", 1), ("06", 2), ("06", 3), ("16", 1))   # "원하는 릭" (#1809)
SPEED = (5.77, 10.41)                  # notes per second of the liked licks (#1809)
TARGET_RMS_DB = -23.0                  # doc 11: same loudness for every excerpt
LOW, HIGH = 60, 88                     # solo range after transposition (above the C3-B3 left hand)
GATE = {"outside": 0.05, "chord_tone": 0.45, "harsh": 0.10, "seam": 7}
MAX_SHIFT = 12                         # at most an octave, so a lick stays near the register it was played in
GAPS_8THS = (1, 2, 3)                  # rest between licks
TOP_N = 10
LIKED_P = 0.5                          # when a liked lick fits, how often one is taken
MAX_LAST_S = 0.5                       # the last note of a lick is cut to this length
MIN_LEFT_S = 1.2                       # stop when less than this is left
ARIA_DIR = "aria_q8"                   # doc 10: the registered fp32 runs (aria/) miss the deadline, 91 of 93 stopped
SOLO_VEL = 78                          # median solo velocity of both arms in the listening files


# ------------------------------------------------------------------------------------------------- bank
def song_licks(path):
    """[(t0, [[pitch, on, off, velocity]])] for every top-line phrase of a song that passes lick_from_run."""
    import bebop_fragment_retrieval as bf
    from inference.control.lick_bank import lick_from_run, runs
    notes = bf.load_notes(path)
    line, _, _, _ = bf.split_song(notes)
    nb, id_of = bf.notes_by_id(notes), {id(t): nid for nid, t in line}
    out = []
    for run in runs([t for _, t in line]):
        if lick_from_run(run) is None:
            continue
        t0 = run[0].start
        out.append((float(t0), [[int(nb[id_of[id(x)]].pitch), float(x.start - t0), float(nb[id_of[id(x)]].end - t0),
                                 int(x.velocity)] for x in run]))
    return out


def speed(notes):
    return (len(notes) - 1) / notes[-1][1]


def build_bank(ref_report, midi_root, manifest, run_dir):
    rep = json.load(open(ref_report))
    clips = {c["id"]: c for c in rep["clips"]}
    licks = {(x["clip"], x["index"]): x for x in rep["licks"]}
    bank, liked_at = [], set()
    for cid, idx in LIKED:
        src = os.path.join(midi_root, clips[cid]["source"])
        t0, notes = min(song_licks(src), key=lambda x: abs(x[0] - licks[(cid, idx)]["t0_s"]))
        if abs(t0 - licks[(cid, idx)]["t0_s"]) > 1e-3 or len(notes) != licks[(cid, idx)]["notes"]:
            raise RuntimeError(f"liked lick {cid}-{idx} not found again")
        liked_at.add((os.path.basename(src), round(t0, 3)))
        bank.append({"id": f"liked {cid}-{idx}", "liked": True, "notes": notes})
    for s in json.load(open(manifest))["songs"]:
        if s["pianist"] != "Barry Harris" or s["split"] != "train":
            continue
        name = os.path.basename(s["source"])
        for t0, notes in song_licks(s["source"]):
            if SPEED[0] <= speed(notes) <= SPEED[1] and (name, round(t0, 3)) not in liked_at:
                bank.append({"id": f"bh {s['sha1'][:8]}@{t0:.3f}", "liked": False, "title": name, "notes": notes})
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "bank.json"), "w") as f:
        json.dump(bank, f)
    print("liked", sum(b["liked"] for b in bank), "barry harris", sum(not b["liked"] for b in bank))


# -------------------------------------------------------------------------------------------- left hand
def left_hand(chords, seed):
    """[(pitch, on s, off s, velocity)]: rhythm figures of comp_half (never the same twice in a row), pitches of the guide
    comp (root C2-B2 on a chord change, 3rd + 7th in C3-B3)."""
    from inference.control.comping import BASE_VEL, ACCENT, BASS_LOW, FIGURES, chord_tones, comp_half, guide_tones
    state, prev, last, out = {}, None, None, []
    for block in range(BARS * 2):
        chord = chords[(block // 2) % len(chords)]
        changed = chord != last
        _, figure = comp_half(chord, block=block, bpm=BPM, seed=seed, state=state)
        hits = list(FIGURES[figure])
        if changed and not any(h[0] == 0.0 for h in hits):
            hits.insert(0, (0.0, 0.45, 0))                    # a new chord is stated on its first beat
        prev = guide_tones(chord, prev)
        for i, (start, length, accent) in enumerate(hits):
            end = min(start + length, hits[i + 1][0] if i + 1 < len(hits) else 2.0)
            t0, t1 = (block * 2 + start) * BEAT_S, (block * 2 + end) * BEAT_S
            pitches = list(prev) + ([BASS_LOW + chord_tones(chord)[0]] if changed and i == 0 else [])
            out += [(p, t0, t1, BASE_VEL + ACCENT * accent) for p in sorted(pitches)]
        last = chord
    return out


# ------------------------------------------------------------------------------------------------ choice
def fit(notes, k, start, chords, comp):
    """Chord fit of a lick transposed by k and started at `start` (s): the outside and harsh definitions of midi_defects."""
    from inference.app.fallback import parse_chord
    from inference.control.harmony_bias import SCALE
    n = len(notes)
    outside = harsh = tones_n = 0
    last_tone = False
    for i, (p, on, off, _) in enumerate(notes):
        root, iv = parse_chord(chords[int((start + on + 0.02) // BAR_S) % len(chords)])
        scale = {(root + x) % 12 for x in SCALE.get(tuple(iv), set(iv))}
        tones = {(root + x) % 12 for x in iv}
        q = p + k
        last_tone = q % 12 in tones
        tones_n += last_tone
        if q % 12 not in scale:
            nxt = notes[i + 1] if i + 1 < n else None
            outside += not (nxt is not None and nxt[1] - off <= 0.3 and abs(nxt[0] - p) <= 2 and (nxt[0] + k) % 12 in tones)
        s, e = start + on, start + off
        harsh += any(abs(q - c) in (1, 11, 13) and min(e, ce) - max(s, cs) > 0.02 for c, cs, ce, _ in comp)
    return {"outside": outside / n, "chord_tone": tones_n / n, "harsh": harsh / n, "last_chord_tone": last_tone}


def passes(f):
    return (f["outside"] <= GATE["outside"] and f["chord_tone"] >= GATE["chord_tone"] and f["harsh"] <= GATE["harsh"]
            and f["last_chord_tone"])


def candidates(bank, start, chords, comp, prev_pitch, used):
    """Every (lick, transposition) that fits at `start`; per lick only its best transposition is kept."""
    out = []
    for b in bank:
        ns = b["notes"]
        if b["id"] in used or start + ns[-1][1] + min(MAX_LAST_S, ns[-1][2] - ns[-1][1]) > TOTAL_S:
            continue
        lo, hi = min(x[0] for x in ns), max(x[0] for x in ns)
        best = None
        for k in range(max(LOW - lo, -MAX_SHIFT), min(HIGH - hi, MAX_SHIFT) + 1):
            if prev_pitch is not None and abs(ns[0][0] + k - prev_pitch) > GATE["seam"]:
                continue
            f = fit(ns, k, start, chords, comp)
            if not passes(f):
                continue
            centre = abs(statistics.median(x[0] for x in ns) + k - 74)
            key = (round(f["outside"] + f["harsh"], 4), -round(f["chord_tone"], 4), centre, abs(k))
            if best is None or key < best[0]:
                best = (key, k, f)
        if best is not None:
            out.append({"lick": b, "k": best[1], "fit": best[2], "key": best[0]})
    return sorted(out, key=lambda c: (c["key"], c["lick"]["id"]))


def chain(bank, chords, comp, seed, used_other=()):
    """Licks from bar 1 until the 8 bars are full. If nothing fits at a grid point the start moves on by one eighth."""
    rng = random.Random(seed)
    pos, prev, used, slots, waits = rng.choice((0, 1)), None, set(used_other), [], 0
    while pos * EIGHTH_S < TOTAL_S - MIN_LEFT_S:
        start = pos * EIGHTH_S
        cands = candidates(bank, start, chords, comp, prev, used)
        if not cands:
            pos, waits = pos + 1, waits + 1
            continue
        liked = [c for c in cands if c["lick"]["liked"]]
        pool = liked if liked and rng.random() < LIKED_P else [c for c in cands if not c["lick"]["liked"]][:TOP_N] or liked
        c = rng.choice(pool)
        ns = c["lick"]["notes"]
        notes = [[p + c["k"], start + on, start + off, v] for p, on, off, v in ns]
        notes[-1][2] = min(notes[-1][2], notes[-1][1] + MAX_LAST_S)
        slots.append({"id": c["lick"]["id"], "liked": c["lick"]["liked"], "k": c["k"], "start_s": round(start, 4), "candidates": len(cands),
                      "liked_candidates": len(liked), "seam": None if prev is None else notes[0][0] - prev, "fit": c["fit"], "notes": notes})
        used.add(c["lick"]["id"])
        prev = notes[-1][0]
        pos = int(-(-(notes[-1][1] + EIGHTH_S * 0.5) // EIGHTH_S)) + rng.choice(GAPS_8THS)
    return {"slots": slots, "skipped_eighths": waits}


def line_stats(solo):
    ons = sorted(n[1] for n in solo)
    gaps = [b - a for a, b in zip(ons, ons[1:])]
    return {"notes": len(solo), "notes_per_s": round(len(solo) / TOTAL_S, 2), "longest_gap_s": round(max(gaps), 3) if gaps else None,
            "pitch": [min(n[0] for n in solo), max(n[0] for n in solo)] if solo else None}


def run_chain(run_dir, report_path):
    bank = json.load(open(os.path.join(run_dir, "bank.json")))
    lines, used = [], set()
    for name, chords in PROGRESSIONS.items():
        for seed in SEEDS:
            comp = left_hand(chords, seed)
            r = chain(bank, chords, comp, seed, used)
            used |= {s["id"] for s in r["slots"] if not s["liked"]}       # a Barry Harris lick is heard once over the 6 lines
            solo = [n for s in r["slots"] for n in s["notes"]]
            line = {"line": f"{name}_s{seed}", "progression": name, "seed": seed, **line_stats(solo), "skipped_eighths": r["skipped_eighths"],
                    "slots": [{k: v for k, v in s.items() if k != "notes"} for s in r["slots"]]}
            lines.append(line)
            with open(os.path.join(run_dir, f"{line['line']}_lick.json"), "w") as f:
                json.dump({"solo": solo, "comp": comp}, f)
            with open(os.path.join(run_dir, f"{line['line']}_lh.json"), "w") as f:       # feeder format: pitch, on ms, off ms, velocity
                json.dump([[p, round(a * 1000, 3), round(b * 1000, 3), v] for p, a, b, v in comp], f)
    rep = json.load(open(report_path)) if os.path.exists(report_path) else {}
    rep.update({"issue": 1846, "quality_claimed": False, "bank": {"liked": sum(b["liked"] for b in bank), "barry_harris": sum(not b["liked"] for b in bank)},
                "gate": GATE, "lines": lines})
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for x in lines:
        print(x["line"], x["notes_per_s"], "notes/s, licks", len(x["slots"]), "liked", sum(s["liked"] for s in x["slots"]),
              "longest gap", x["longest_gap_s"], "skipped", x["skipped_eighths"], "pitch", x["pitch"],
              "harsh max", max(s["fit"]["harsh"] for s in x["slots"]))


# --------------------------------------------------------------------------------------------- listening
def level(solo):
    """Shift velocities so the median solo velocity is SOLO_VEL in both arms (differences between notes stay)."""
    if not solo:
        return []
    d = SOLO_VEL - statistics.median(n[3] for n in solo)
    return [(p, a, b, int(min(120, max(20, round(v + d))))) for p, a, b, v in solo]


def aria_run(run_dir, line):
    """The first finished Aria run of a line in seed order: (seed, solo, stopped seeds before it), or (None, [], stopped)."""
    from note_cap_listen import planned_notes
    stopped = []
    for seed in range(1, 21):
        d = os.path.join(run_dir, ARIA_DIR, f"{line}_a{seed}", "A_normal")
        if not os.path.exists(os.path.join(d, "producer.json")):
            break
        prod, snd = json.load(open(os.path.join(d, "producer.json"))), json.load(open(os.path.join(d, "sender.json")))
        if prod.get("abort"):
            stopped.append({"seed": seed, "abort": prod["abort"]})
            continue
        lo = snd["origin"][0] + prod["lh_source"]["offset_ms"]
        solo = [(n["pitch"], (n["on_ms"] - lo) / 1000, (min(n["off_ms"], lo + TOTAL_S * 1000 + 500) - lo) / 1000, n["velocity"])
                for n in planned_notes(snd) if 0 <= n["on_ms"] - lo < TOTAL_S * 1000]
        return seed, solo, stopped
    return None, [], stopped


def match_loudness(m4a, target_db=TARGET_RMS_DB):
    """Re-encode so every excerpt has the same RMS level; returns (rms before, peak after)."""
    import subprocess
    import wave
    import numpy as np
    wav = m4a[:-4] + ".wav"
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", m4a, wav], check=True)
    with wave.open(wav) as f:
        params, x = f.getparams(), np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float64) / 32768
    before = 20 * np.log10(np.sqrt((x ** 2).mean()))
    y = x * 10 ** ((target_db - before) / 20)
    peak = float(np.abs(y).max())
    if peak >= 1.0:
        raise RuntimeError(f"{m4a} would clip at {target_db} dB")
    with wave.open(wav, "wb") as f:
        f.setparams(params)
        f.writeframes((y * 32767).astype("<i2").tobytes())
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", wav, m4a], check=True)
    os.remove(wav)
    return round(float(before), 1), round(peak, 2)


def write(solo, comp, path):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    for name, ns in (("solo", solo), ("left hand", comp)):
        inst = pretty_midi.Instrument(program=0, name=name)
        inst.notes = [pretty_midi.Note(velocity=int(v), pitch=int(p), start=max(0.0, a), end=max(b, a + 0.01)) for p, a, b, v in ns]
        pm.instruments.append(inst)
    pm.write(path)


ANSWERS = ("다시 쓰고 싶다", "아니다", "모르겠다")
REASONS = ("릭 사이 이음새가 어색함", "릭 자체가 별로", "코드와 안 맞음", "너무 빽빽함", "기계적으로 들림")


def page(out_dir, items):
    rows = []
    for i, it in enumerate(items, 1):
        cells = []
        for lab in "AB":
            q = f"{i}{lab}"
            radios = "".join(f"<label><input type='radio' name='q{q}' value='{a}'> {a}</label>" for a in ANSWERS)
            boxes = "".join(f"<label class='r'><input type='checkbox' name='r{q}' value='{r}'> {r}</label>" for r in REASONS)
            cells.append(f"<p><b>{i}{lab}</b><br><audio controls preload='none' src='{it[lab]['audio']}'></audio><br>{radios}</p><p class='mu'>별로였다면 이유(여러 개 가능)<br>{boxes}</p>")
        rows.append(f"<div class='c'><b>{i}번</b> <span class='mu'>코드 {it['chords']}</span>{''.join(cells)}"
                    f"<input type='text' id='m{i}' placeholder='메모(선택)' style='width:100%'></div>")
    html = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>
<title>릭 이어 붙이기 청취</title><style>:root{{--bg:#fff;--fg:#1d1d1f;--mu:#6e6e73;--card:#f5f5f7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mu:#9a9aa0;--card:#1c1c1e}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.6 -apple-system,sans-serif;margin:0 auto;max-width:760px;padding:16px}}
.c{{background:var(--card);border-radius:12px;padding:12px 16px;margin:12px 0}}audio{{width:100%}}textarea{{width:100%;height:150px}}
label{{margin-right:12px;white-space:nowrap}}.mu{{color:var(--mu);font-size:14px}}.r{{display:inline-block}}</style></head><body>
<h1>릭 이어 붙이기 청취 (#1846)</h1>
<p>번호마다 왼손과 코드가 같은 솔로 두 개(각 15초). 하나는 실제 연주에서 꺼낸 릭을 이어 붙인 것, 하나는 지금의 Aria 실시간 출력이고, 어느 쪽인지는 숨겼습니다.</p>
<p>질문: 이 솔로를 연주 파트너의 솔로로 <b>다시 쓰고 싶은가요?</b> A와 B를 따로 답해 주세요. 둘 다 "다시 쓰고 싶다"여도 되고, 둘 다 "아니다"여도 됩니다.</p>
{''.join(rows)}
<div class='c'><b>답</b><p><label>전체 메모<br><textarea id='all'></textarea></label></p>
<button id='go' style='font-size:16px;padding:8px 16px'>답 만들고 복사</button>
<textarea id='out' style='margin-top:8px' placeholder='버튼을 누르면 답이 만들어지고 복사됩니다. 채팅에 붙여 주세요.'></textarea></div>
<script>
document.getElementById('go').onclick=function(){{
 var L=['[릭 이어 붙이기 청취 #1846]'];
 for(var i=1;i<={len(items)};i++){{['A','B'].forEach(function(s){{
  var r=document.querySelector('input[name="q'+i+s+'"]:checked');
  var c=[].map.call(document.querySelectorAll('input[name="r'+i+s+'"]:checked'),function(x){{return x.value;}});
  L.push(i+s+'. '+(r?r.value:'미응답')+(c.length?' ('+c.join(', ')+')':''));}});
  var m=document.getElementById('m'+i).value.trim(); if(m)L.push('  '+i+'번 메모: '+m);}}
 var a=document.getElementById('all').value.trim(); if(a)L.push('메모: '+a);
 var o=document.getElementById('out'); o.value=L.join('\\n'); o.select();
 try{{navigator.clipboard.writeText(o.value);}}catch(e){{document.execCommand('copy');}}
}};
</script></body></html>"""
    with open(os.path.join(out_dir, "index.html"), "w") as f:
        f.write(html)


def listen(run_dir, report_path):
    from bebop_fragment_retrieval import render
    out_dir = os.path.join(run_dir, "listen")
    os.makedirs(out_dir, exist_ok=True)
    rep = json.load(open(report_path))
    rng = random.Random(rep["issue"])
    order = list(rep["lines"])
    rng.shuffle(order)
    items, key, aria, levels = [], [], [], []
    for i, line in enumerate(order, 1):
        d = json.load(open(os.path.join(run_dir, f"{line['line']}_lick.json")))
        seed, solo, stopped = aria_run(run_dir, line["line"])
        aria.append({"line": line["line"], "aria_seed": seed, "stopped": stopped, **line_stats(solo)})
        if seed is None:
            raise RuntimeError(f"no finished Aria run for {line['line']}")
        sides = [("lick", d["solo"]), ("aria", solo)]
        rng.shuffle(sides)
        it = {"chords": " | ".join(PROGRESSIONS[line["progression"]])}
        for lab, (arm, ns) in zip("AB", sides):
            name = f"item{i}{lab}.mid"
            write(level(ns), d["comp"], os.path.join(out_dir, name))
            render(os.path.join(out_dir, name))
            before, peak = match_loudness(os.path.join(out_dir, name[:-4] + ".m4a"))
            levels.append({"item": i, "arm": arm, "rms_before_db": before, "peak_after": peak})
            it[lab] = {"audio": name[:-4] + ".m4a"}
        items.append(it)
        key.append({"item": i, "line": line["line"], "A": sides[0][0], "B": sides[1][0], "aria_seed": seed})
    page(out_dir, items)
    os.makedirs(os.path.join(run_dir, "key"), exist_ok=True)
    with open(os.path.join(run_dir, "key", "key.json"), "w") as f:
        json.dump({"key": key, "levels": levels}, f, indent=1)          # both name the arms: kept out of the report until answered
    rep["aria"], rep["aria_dir"] = aria, ARIA_DIR
    with open(report_path, "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(len(items), "pairs", os.path.join(out_dir, "index.html"))


def decide(answers):
    """answers: [(arm, answer)]. Pass: at least half of the 6 lick clips "다시 쓰고 싶다" and more of them than Aria clips."""
    n = {arm: sum(a == arm for a, _ in answers) for arm in ("lick", "aria")}
    yes = {arm: sum(a == arm and x == ANSWERS[0] for a, x in answers) for arm in ("lick", "aria")}
    unanswered = sum(x not in ANSWERS for _, x in answers)
    if unanswered or n["lick"] != 6 or n["aria"] != 6:
        return {"yes": yes, "n": n, "verdict": "incomplete"}
    return {"yes": yes, "n": n, "verdict": "pass" if yes["lick"] >= 3 and yes["lick"] > yes["aria"] else "stop"}


def main() -> None:
    mode, a = sys.argv[1], sys.argv[2:]
    {"--bank": build_bank, "--chain": run_chain, "--listen": listen}[mode](*a)


if __name__ == "__main__":
    main()
