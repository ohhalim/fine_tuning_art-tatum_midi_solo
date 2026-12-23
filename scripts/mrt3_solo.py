"""Magenta RealTime 3 on real left hands (docs/experiments/MRT3_SOLO.md). Run with the mrt3 environment.

Usage: python scripts/mrt3_solo.py generate <mrt3 dir> <arm> [clip ...]     arms: P S T
       python scripts/mrt3_solo.py measure  <mrt3 dir> <report.json>
       python scripts/mrt3_solo.py listen   <mrt3 dir> <report.json>
Audio stays outside the repository."""
import json
import os
import sys
import time

import numpy as np

RATE, FRAME = 48000, 1920
CLIPS = ("18", "16", "06")
LISTEN_S, OFFSET_FRAMES = 8.0, 6               # doc 4: silent lead-in, output delay used by the official notebook
ARMS = {"P": ("lh", "other", "solo jazz piano improvisation, fast bebop lines"),
        "S": ("lh", "other", "jazz fusion synth lead solo, fast virtuosic lines"),
        "T": ("full", "bass+drums", "modern jazz trio, upright bass and drums")}
CFG = {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}


def generate(base, arm, *clips):
    from magenta_rt import MagentaRTA2AMlxfn, audio, paths
    from magenta_rt.mlx.spectrostream.encode import load_audio
    import mlx.core as mx
    paths.set_magenta_home(os.path.join(base, "hf"))
    src, role, prompt = ARMS[arm]
    mrt = MagentaRTA2AMlxfn(size="mrt3_base", temperature=1.0, top_k=30, cfg_scales=CFG)
    style = mrt.embed_style(prompt, use_mapper=True)
    os.makedirs(os.path.join(base, "out"), exist_ok=True)
    for c in clips or CLIPS:
        mx.random.seed(1)
        x = load_audio(os.path.join(base, "inputs", f"{c}_{src}.wav"))[: 30 * RATE]
        state, outs, ms = None, [], []
        for i in range(len(x) // FRAME):       # one frame per call: the timing a live loop would see
            t = time.perf_counter()
            y, state = mrt.generate(audio.Waveform(x[i * FRAME:(i + 1) * FRAME], RATE), style=style, role=role, state=state,
                                    forced_silence_sec=LISTEN_S)
            ms.append((time.perf_counter() - t) * 1000)
            outs.append(y.samples)
        y = np.concatenate(outs)
        audio.Waveform(y, RATE).write(os.path.join(base, "out", f"{c}_{arm}.wav"))
        m = np.array(ms[25:])
        r = {"clip": c, "arm": arm, "frames": len(ms), "out_s": round(len(y) / RATE, 2), "ms_median": round(float(np.median(m)), 1),
             "ms_p95": round(float(np.percentile(m, 95)), 1), "ms_max": round(float(m.max()), 1),
             "share_over_40ms": round(float((m > 40).mean()), 3)}
        with open(os.path.join(base, "out", f"{c}_{arm}.json"), "w") as f:
            json.dump(r, f)
        print(json.dumps(r), flush=True)


def chroma(y, sr):
    import librosa
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)


def similarity(a, b, sr, win=0.5):
    k = int(win * sr / 512)
    n = min(a.shape[1], b.shape[1]) // k
    out = []
    for i in range(n):
        p, q = a[:, i * k:(i + 1) * k].mean(1), b[:, i * k:(i + 1) * k].mean(1)
        if p.sum() > 0 and q.sum() > 0:
            p, q = p - p.mean(), q - q.mean()
            out.append(float(p @ q / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-9)))
    return round(float(np.mean(out)), 3) if out else None


def overlap(a, b, tol=0.05):
    return round(float(np.mean([np.min(np.abs(b - t)) <= tol for t in a])), 3) if len(a) and len(b) else None


def measure(base, report):
    import librosa
    sr, rows = 22050, []
    lh = {c: librosa.load(os.path.join(base, "inputs", f"{c}_lh.wav"), sr=sr)[0][int(LISTEN_S * sr): 30 * sr] for c in CLIPS}
    lc = {c: chroma(v, sr) for c, v in lh.items()}
    for arm in [*ARMS, "real line"]:           # the pianist's own line, measured the same way
        for c in CLIPS:
            p = os.path.join(base, "out", f"{c}_{arm}.wav") if arm in ARMS else os.path.join(base, "inputs", f"{c}_line.wav")
            if not os.path.exists(p):
                continue
            y = librosa.load(p, sr=sr)[0][int(LISTEN_S * sr):]
            y = np.concatenate([np.zeros(int(OFFSET_FRAMES * FRAME / RATE * sr) if arm in ARMS else 0), y])[: len(lh[c])]
            rms = librosa.feature.rms(y=y, hop_length=512)[0]
            on = librosa.onset.onset_detect(y=y, sr=sr, units="time")
            src = librosa.onset.onset_detect(y=lh[c], sr=sr, units="time")
            yc = chroma(y, sr)
            head = json.load(open(p[:-4] + ".json")) if arm in ARMS else {"clip": c, "arm": arm}
            rows.append({**head, "silent_share": round(float((rms < 10 ** (-50 / 20)).mean()), 3),
                         "rms_db": round(float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)), 1),
                         "onsets_per_s": round(len(on) / (len(y) / sr), 2),
                         "harmony_own_lh": similarity(yc, lc[c], sr),
                         "harmony_other_lh": [similarity(yc, lc[o], sr) for o in CLIPS if o != c],
                         "onset_overlap": overlap(on, src), "onset_overlap_shifted": overlap(on, src + 1.0)})
            print(json.dumps(rows[-1]))
    with open(report, "w") as f:
        json.dump({"revision": open(os.path.join(base, "REVISION")).read().strip(), "arms": ARMS, "cfg": CFG, "rows": rows,
                   "quality_claimed": False}, f, ensure_ascii=False, indent=1)


EXCERPT = (5.0, 25.0)                          # 3 s of the player alone, then the model joins
SOLO_DB, TARGET_DB = 3.0, -26.0
ANSWERS = ("다시 쓰고 싶다", "아니다", "모르겠다")


def pick(rows):
    """doc 6: P and S excerpts that are not mostly silent, at most 2 per clip, plus T on clip 18; order from the issue number."""
    import random
    keep = [(r["clip"], r["arm"]) for r in rows if r["arm"] in "PS" and r["silent_share"] <= 0.5]
    keep += [(r["clip"], r["arm"]) for r in rows if r["arm"] == "T" and r["clip"] == "18" and r["silent_share"] <= 0.5]
    random.Random(1848).shuffle(keep)
    return keep


def mix(base, clip, arm, path):
    import soundfile as sf
    x, _ = sf.read(os.path.join(base, "inputs", f"{clip}_{ARMS[arm][0]}.wav"), always_2d=True)
    y, _ = sf.read(os.path.join(base, "out", f"{clip}_{arm}.wav"), always_2d=True)
    y = np.concatenate([np.zeros((OFFSET_FRAMES * FRAME, 2)), y])
    a, b = (int(t * RATE) for t in EXCERPT)
    x, y = x[a:b], y[a:b]
    rms = lambda v: np.sqrt((v ** 2).mean()) + 1e-9
    k = int((LISTEN_S - EXCERPT[0]) * RATE)
    y = y * rms(x[k:]) / rms(y[k:]) * 10 ** ((SOLO_DB if arm != "T" else 0.0) / 20)
    z = x + y
    z *= 10 ** (TARGET_DB / 20) / rms(z)
    fade = np.linspace(1, 0, RATE // 2)[:, None]
    z[-len(fade):] *= fade
    peak = float(np.abs(z).max())
    if peak >= 1.0:
        raise RuntimeError(f"{clip} {arm} clips: {peak}")
    sf.write(path, z, RATE, subtype="PCM_16")
    return round(peak, 2)


INTRO = """<p>처음 3초는 실제 피아니스트의 연주만 나오고, 그다음 AI가 함께 연주합니다. 하나에 20초입니다.</p>
<p>질문: <b>AI 쪽을 내 연주 파트너로 다시 쓰고 싶은가요?</b></p>"""


def page(cards, count, name="Magenta 3 청취", issue=1848, intro=INTRO):
    html = """<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>
<title>NAME</title><style>:root{--bg:#fff;--fg:#1d1d1f;--mu:#6e6e73;--card:#f5f5f7}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--mu:#9a9aa0;--card:#1c1c1e}}
body{background:var(--bg);color:var(--fg);font:17px/1.6 -apple-system,sans-serif;margin:0 auto;max-width:680px;padding:16px}
.c{background:var(--card);border-radius:12px;padding:12px 16px;margin:12px 0}audio{width:100%;margin-top:8px}
input[type=text],textarea{width:100%;box-sizing:border-box;font-size:16px;padding:8px}textarea{height:130px;margin-top:8px}
label{display:inline-block;margin-right:14px;padding:4px 0}.mu{color:var(--mu);font-size:15px}button{font-size:17px;padding:10px 18px}</style></head><body>
<h1>NAME (#ISSUE)</h1>
INTRO
CARDS
<div class='c'><button id='go'>답 만들고 복사</button><textarea id='out' placeholder='버튼을 누르면 답이 만들어지고 복사됩니다. 채팅에 붙여 주세요.'></textarea></div>
<script>document.addEventListener('change',function(e){if(e.target.type==='radio')document.getElementById('s'+e.target.name.slice(1)).textContent=e.target.value;});
document.getElementById('go').onclick=function(){var L=['[NAME #ISSUE]'];
for(var i=1;i<=COUNT;i++){var r=document.querySelector('input[name="q'+i+'"]:checked'),m=document.getElementById('m'+i).value.trim();
L.push(i+'. '+(r?r.value:'미응답')+(m?' - '+m:''));}
var o=document.getElementById('out');o.value=L.join('\\n');o.select();
try{navigator.clipboard.writeText(o.value);}catch(e){document.execCommand('copy');}};</script></body></html>"""
    return (html.replace("INTRO", intro).replace("NAME", name).replace("ISSUE", str(issue))
            .replace("CARDS", "\n".join(cards)).replace("COUNT", str(count)))


def listen(base, report):
    import subprocess
    out = os.path.join(base, "listen")
    os.makedirs(out, exist_ok=True)
    order = pick(json.load(open(report))["rows"])
    key, cards = [], []
    for i, (c, arm) in enumerate(order, 1):
        wav = os.path.join(out, f"item{i}.wav")
        peak = mix(base, c, arm, wav)
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", wav, wav[:-4] + ".m4a"], check=True)
        os.remove(wav)
        key.append({"item": i, "clip": c, "arm": arm, "peak": peak})
        what = "AI는 베이스와 드럼" if arm == "T" else "AI는 솔로"
        radios = "".join(f"<label><input type='radio' name='q{i}' value='{a}'> {a}</label>" for a in ANSWERS)
        cards.append(f"<div class='c'><b>{i}번</b> <span class='mu'>{what}</span><br><audio controls preload='none' src='item{i}.m4a'></audio>"
                     f"<p>{radios}</p><p class='mu'>고른 답: <span id='s{i}'>없음</span></p><input type='text' id='m{i}' placeholder='한마디(선택)'></div>")
    with open(os.path.join(base, "key.json"), "w") as f:
        json.dump(key, f, indent=1)
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write(page(cards, len(order)))
    print(len(order), "items", os.path.join(out, "index.html"))


if __name__ == "__main__":
    {"generate": generate, "measure": measure, "listen": listen}[sys.argv[1]](*sys.argv[2:])
