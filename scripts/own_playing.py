"""The player's own two-hand recordings as training data, and a check of each (docs/PERSONALIZE.md).

  own_playing.py read <folder or .mid files> <out.json>    hands, times in ms, checks; some whole recordings kept for testing
  own_playing.py count <folder>                            how many recordings have both hands, by the names of the files
  own_playing.py hands <out.json>                          how often two_hand.split_hands finds the hand that played a note
A recording is one file with a track or channel per hand, two files X_left.mid and X_right.mid, or one track of both hands.
Needs mido only.

out.json: {"train": [...], "test": [...], "sides": {...}}. An item has title, artist "me" and notes [onset ms, end ms, pitch,
velocity, hand], hand 0 = left, 1 = right, as two_hand.py and personalize.py read them. "sides" remembers every recording ever
read into this file, so that none changes from training to testing or back.
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import json
import os
import re
import sys
import unicodedata

import mido

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import two_hand as h  # noqa: E402

NAMES = ("왼손", "오른손")
SIDES = (re.compile(r"(?<![a-z])(left([ _-]?hand)?|lh)(?![a-z])|왼손"), re.compile(r"(?<![a-z])(right([ _-]?hand)?|rh)(?![a-z])|오른손"))
PAIR = re.compile(r"(?:^|[ _.-]+)(left|right|lh|rh)$|[ _.-]*(왼손|오른손)$")
LOOSE = tuple(re.compile(x) for x in (r"(?<![a-z])(left([ _-]?hand)?|lh|l$)(?![a-z])|왼손", r"(?<![a-z])(right([ _-]?hand)?|rh|r$)(?![a-z])|오른손"))
# Limits. "real" is the range over the 35 Barry Harris recordings of two_hand/data.json; the limits lie well outside it.
SHORT = 10                  # s; personalize.SHORT: less can leave a training step without a loss
MINUTE = 1.0                # min; about two training windows. real 2.1-8.7
RIGHT = 10                  # notes; live_solo.liked asks for as many
RATE = (1.0, 12.0)          # right-hand attacks per second while it plays. real 1.9-6.0
SAME = 0.5                  # share of the notes of a hand with its most common velocity. real .03-.06
GRID = 0.5                  # share of onsets on a grid beyond chance. real at most .054 at 96 ticks a beat, .027 at 480
TOGETHER = 0.5              # share of 5 s stretches with both hands. real .93-1.0
APART = 60                  # s between the first notes of the hands. real 0-2.4
EVERY = 6                   # one recording in six is kept for testing, from three recordings on
NEED = 8                    # training windows personalize.py asks for


class Refused(Exception):
    """A recording that cannot be used; the text tells the player why."""


# ---------- MIDI

def text(raw):
    """mido reads names as latin-1; they are UTF-8 or, from Korean Windows, CP949."""
    for code in ("utf-8", "cp949"):
        try:
            return unicodedata.normalize("NFC", raw.encode("latin-1").decode(code)).strip()
        except UnicodeError:
            pass
    return raw.strip()


def clock(tempo, beat):
    """Function from ticks to milliseconds. tempo: (tick, microseconds per beat); 120 a minute until the first one."""
    marks = [(0, 0.0, 500000)]
    for t, v in sorted(tempo, key=lambda x: x[0]):
        a, ms, old = marks[-1]
        marks.append((t, ms + (t - a) * old / beat / 1000, v))
    at = [m[0] for m in marks]

    def ms(t):
        a, start, v = marks[bisect.bisect_right(at, t) - 1]
        return start + (t - a) * v / beat / 1000
    return ms


def sounding(notes, pedal, end):
    """Notes that end at the release of the pedal, or at the next stroke of the same key, when the key goes up while the pedal is
    down. two_hand.data ignores pedal messages because the transcribed training files already end their notes this way: 2.9% of
    their note ends lie inside a pedal span without a new stroke, 30.8% against the pedal of 5 s earlier."""
    spans, on = [], None
    for t, down in [*pedal, (end, False)]:
        if down and on is None:
            on = t
        elif not down and on is not None:
            spans.append((on, t))
            on = None
    starts, strokes, out = [a for a, _ in spans], collections.defaultdict(list), []
    for n in sorted(notes):
        strokes[n[2]].append(n[0])
    for a, b, p, v in notes:
        i = bisect.bisect_right(starts, b) - 1
        if i >= 0 and b < spans[i][1]:
            k = bisect.bisect_right(strokes[p], a)
            b = max(b, min([spans[i][1], *strokes[p][k:k + 1]]))
        out.append([a, b, p, v])
    return out


def parts(path):
    """The tracks and channels of a file that carry notes. Notes are closed as in pretty_midi, which wrote the training data: a
    release ends every open note of its pitch that began earlier, a note without a release is left out."""
    try:
        m = mido.MidiFile(path)
    except Exception as e:                                                       # mido raises many kinds on a broken file
        raise Refused(f"MIDI로 읽지 못함: {os.path.basename(path)} ({type(e).__name__})")
    if m.type == 2 or m.ticks_per_beat <= 0:
        raise Refused(f"지원하지 않는 MIDI 형식(type 2 또는 SMPTE 시간): {os.path.basename(path)}")
    found, names, pedal, tempo, lost, end = {}, {}, collections.defaultdict(list), [], collections.Counter(), 0
    for i, track in enumerate(m.tracks):
        t, down = 0, collections.defaultdict(list)
        for x in track:
            t += x.time
            if x.type == "track_name" or (x.type == "instrument_name" and i not in names):
                names[i] = text(x.name)
            elif x.type == "set_tempo":
                tempo.append((t, x.tempo))
            elif x.type == "control_change" and x.control == 64:
                pedal[i, x.channel].append((t, x.value >= 64))
            elif x.type == "note_on" and x.velocity > 0:
                down[x.channel, x.note].append((t, x.velocity))
            elif x.type in ("note_on", "note_off"):
                old = down[x.channel, x.note]
                now = [n for n in old if n[0] == t]
                found.setdefault((i, x.channel), []).extend([a, t, x.note, v] for a, v in old if a != t)
                down[x.channel, x.note] = now if len(now) < len(old) else []
        for (ch, _), left in down.items():
            lost[i, ch] += len(left)
        end = max(end, t)
    found = {k: v for k, v in found.items() if v}
    common = sorted(x for k, v in pedal.items() if k not in found for x in v)    # a pedal on a track without notes holds all of them
    ms, out = clock(tempo, m.ticks_per_beat), []
    for k, notes in sorted(found.items()):
        held = sounding(notes, pedal.get(k, common), end)
        out.append({"name": names.get(k[0], ""), "where": f"트랙 {k[0] + 1} 채널 {k[1] + 1}", "lost": lost[k], "beat": m.ticks_per_beat,
                    "ticks": [n[0] for n in notes], "held": sum(a[1] < b[1] for a, b in zip(notes, held)),
                    "keys": [round(ms(n[1])) - round(ms(n[0])) for n in notes], "tempo": sorted(set(tempo)) or [(0, 500000)], "timed": bool(tempo),
                    "notes": [[round(ms(a)), round(ms(b)), p, v] for a, b, p, v in held]})
    return out


# ---------- hands

def side(name):
    """0 or 1 when a name speaks of exactly one hand."""
    got = [i for i, x in enumerate(SIDES) if x.search(name.lower())]
    return got[0] if len(got) == 1 else None


def wide(notes):
    """Share of strokes over 16 semitones. Over 2,749 songs one hand is above .05 in 0.4%, two hands on one track are below in 0.8%."""
    c = h.clusters(notes)
    return sum(max(n[2] for n in x) - min(n[2] for n in x) > 16 for x in c) / len(c)


def inside(a, b):
    """Does the range of one part lie inside that of the other? Never so for the two hands of 2,749 songs."""
    (l, m), (x, y) = ((p[len(p) // 20], p[-len(p) // 20 - 1]) for p in (sorted(n[2] for n in ns) for ns in (a, b)))
    return l <= x and m >= y or x <= l and y >= m


def label(p):
    return f'"{p["name"]}"({p["where"]})' if p["name"] else p["where"]


def one_file(path):
    """Left part, right part, how the hands are known (names, pitch, split), and the same in words."""
    ps = parts(path)
    if not ps:
        raise Refused("음이 없음")
    if len(ps) > 2:
        raise Refused(f"음이 있는 트랙이 {len(ps)}개: {', '.join(map(label, ps))}. 왼손과 오른손 트랙만 남겨 다시 저장")
    if len(ps) == 1:
        only = side(ps[0]["name"])
        if only is not None:
            raise Refused(f"{NAMES[1 - only]} 음이 없음. 음이 있는 트랙은 {label(ps[0])} 하나")
        got = h.split_hands([[*n[:3], i] for i, n in enumerate(ps[0]["notes"])])    # the velocity is not looked at and carries the index
        hand = {n[3]: n[4] for n in got}
        halves = [{**ps[0], "notes": [n for i, n in enumerate(ps[0]["notes"]) if hand[i] == k]} for k in (0, 1)]
        return halves, "split", "트랙이 하나라 코드로 두 손을 나눔(split_hands). 왼손이 코드이고 솔로가 낮으면 여섯 음 중 하나쯤 틀리므로 손마다 따로 녹음한 파일 권장"
    a, b = (side(p["name"]) for p in ps)
    a, b = 1 - b if a is None and b is not None else a, 1 - a if b is None and a is not None else b
    if a is not None and a != b:
        ps = ps if a == 0 else ps[::-1]
        return ps, "names", f"트랙 이름으로 구분. 왼손 {label(ps[0])}, 오른손 {label(ps[1])}"
    if inside(*(p["notes"] for p in ps)) or max(wide(p["notes"]) for p in ps) > 0.05:
        raise Refused(f"{label(ps[0])}, {label(ps[1])}이 왼손과 오른손으로 보이지 않음. 두 손이 한 트랙에 있으면 다른 트랙(드럼, 메트로놈, 베이스, 다른 테이크)을 지우고 피아노 트랙만 남겨 다시 저장. 두 트랙이 정말 왼손과 오른손이면 트랙 이름을 LH, RH로 바꾸기")
    ps = sorted(ps, key=lambda p: sum(n[2] for n in p["notes"]) / len(p["notes"]))
    return ps, "pitch", f"트랙 이름에 손 표시가 없어 평균 음높이로 구분. 낮은 쪽 {label(ps[0])}을 왼손으로 봄"


def two_files(paths):
    """The same for a file per hand. paths: (hand, path)."""
    for k in (0, 1):
        n = sum(x == k for x, _ in paths)
        if n != 1:
            raise Refused(f"{NAMES[k]} 파일이 없음. 짝이 되는 파일(_left, _right)을 같은 폴더에 저장" if n == 0 else f"{NAMES[k]} 파일이 {n}개. 하나만 남기기")
    out = []
    for k, path in sorted(paths):
        ps = parts(path)
        if len(ps) != 1:
            raise Refused(f"{NAMES[k]} 파일({os.path.basename(path)})에 " + (f"음이 있는 트랙이 {len(ps)}개: {', '.join(map(label, ps))}. 한 손만 남겨 다시 저장" if ps else "음이 없음"))
        out += ps
    return out, "files", "파일 이름으로 구분. " + ", ".join(f"{NAMES[k]} {os.path.basename(p)}" for k, p in sorted(paths))


def recordings(args):
    """(name, files) of every recording under the given folders and files; files are (hand or None, path)."""
    files = []
    for a in args:
        if os.path.isdir(a):
            files += [os.path.join(d, f) for d, _, fs in os.walk(a) for f in fs if f.lower().endswith((".mid", ".midi")) and not f.startswith(".")]
        elif os.path.isfile(a):
            files.append(a)
        else:
            sys.exit(f"파일이나 폴더가 없음: {a}")
    def loose(p):
        """(folder, name without the hand), hand; for "왼손1", "left take1", "take1_L" or "take1_left (1)"."""
        stem = unicodedata.normalize("NFC", os.path.basename(p)).rsplit(".", 1)[0]
        got = [(k, m) for k, m in enumerate(x.search(stem.lower()) for x in LOOSE) if m]
        if PAIR.search(stem.lower()) or len(got) != 1:
            return None, None
        k, m = got[0]
        return (os.path.dirname(p), " ".join(re.split(r"[ _.-]+", f"{stem[:m.start()]} {stem[m.end():]}")).strip()), k
    out, seen = {}, collections.defaultdict(dict)
    for p in sorted({os.path.realpath(p) for p in files}):
        key, k = loose(p)
        if key:
            seen[key].setdefault(k, p)
    pairs = {p: (key, k) for key, v in seen.items() if len(v) == 2 for k, p in v.items()}
    for p in sorted({os.path.realpath(p) for p in files}):
        if p in pairs:
            key, k = pairs[p]
            out.setdefault(key, (key[1] or os.path.basename(key[0]), []))[1].append((k, p))
            continue
        stem = unicodedata.normalize("NFC", os.path.basename(p)).rsplit(".", 1)[0]      # Finder may store Hangul in pieces
        m = PAIR.search(stem.lower())
        name = (stem[:m.start()] if m else stem) or unicodedata.normalize("NFC", os.path.basename(os.path.dirname(p)))
        out.setdefault((os.path.dirname(p), name.lower()) if m else p, (name, []))[1].append((side(m[0]) if m else None, p))
    return list(out.values())


def count(folder):
    print(sum({k for k, _ in files} in ({0, 1}, {None}) for _, files in recordings([folder])))


# ---------- checks

def grid(ticks, beat):
    """The regular grid most onsets lie on: share beyond chance, parts of a beat, share, chance. A finer grid holds the coarser
    ones and must explain more to be named. In ticks, because quantizing happens there whatever the tempo."""
    best = (0.0, 0, 0.0, 0.0)
    for k in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        step = beat / k
        if step < 3:                                                             # every third tick by chance
            break
        on = sum(t == round(round(t / step) * step) for t in ticks) / len(ticks)
        beyond = (on - 1 / step) / (1 - 1 / step)
        if beyond > best[0] + 0.02:
            best = (beyond, k, on, 1 / step)
    return best


def pitch(p):
    return f"{'C C# D D# E F F# G G# A A# B'.split()[p % 12]}{p // 12 - 1}"


def check(two, how):
    """Lines (what, numbers, warning or None) for a recording. Raises Refused when it cannot be used."""
    ns = [p["notes"] for p in two]
    for k in (0, 1):
        if not ns[k]:
            raise Refused(f"{NAMES[k]} 음이 없음")
    if len(ns[1]) < RIGHT:
        raise Refused(f"오른손 음이 {len(ns[1])}개뿐(최소 {RIGHT}개)")
    first, last = min(n[0] for x in ns for n in x), max(n[1] for x in ns for n in x)
    if last - first < SHORT * 1000:
        raise Refused(f"길이 {(last - first) / 1000:.1f}초(최소 {SHORT}초)")
    twin = {(n[0] // 20, n[2]) for n in ns[0]}
    if sum((n[0] // 20, n[2]) in twin for n in ns[1]) > len(ns[1]) / 2:
        raise Refused("두 손의 음이 대부분 같음. 같은 트랙을 두 번 저장한 것으로 보임")
    where = [{(n[0] - first) // 5000 for n in x} for x in ns]
    if not where[0] & where[1]:
        raise Refused("두 손이 함께 나오는 곳이 없음. 두 트랙의 시작 위치 확인")
    spans = max(where[0] | where[1]) + 1
    rate, share = len(h.clusters(ns[1])) / (5 * len(where[1])), [len(x) / spans for x in (*where, where[0] & where[1])]
    minutes, begin = (last - first) / 60000, [min(n[0] for n in x) / 1000 for x in ns]
    lost = sum(p["lost"] for p in (two if how != "split" else two[:1]))
    out = [("길이", f"{minutes:.1f}분", f"{MINUTE:.0f}분 미만이라 배울 분량이 거의 없음" if minutes < MINUTE else None),
           ("음 수", f"왼손 {len(ns[0]):,}개, 오른손 {len(ns[1]):,}개" + (f", 끝나지 않아 뺀 음 {lost}개" if lost else ""), None)]
    mean = [sum(n[2] for n in x) / len(x) for x in ns]
    out.append(("음역", ", ".join(f"{NAMES[k]} {pitch(min(n[2] for n in x))}~{pitch(max(n[2] for n in x))}" for k, x in enumerate(ns)),
                "왼손이 오른손보다 높음. 두 손이 바뀌었는지 확인" if mean[0] >= mean[1] else None))
    out.append(("오른손 타건", f"치는 동안 초당 {rate:.1f}회", "매우 드묾" if rate < RATE[0] else "매우 빠름. 겹쳐 저장된 음이나 잘못된 템포 확인" if rate > RATE[1] else None))
    seen = [("전체", grid(two[0]["ticks"], two[0]["beat"]))] if how == "split" else [(NAMES[k], grid(p["ticks"], p["beat"])) for k, p in enumerate(two)]
    out.append(("양자화", ", ".join(f"{who} {on:.0%}가 1/{k}박 격자(우연이면 {c:.0%})" if k else f"{who} 격자에 맞지 않음" for who, (_, k, on, c) in seen),
                "타이밍이 격자에 맞춰짐. 양자화를 끄고 녹음한 원본 필요" if max(g[0] for _, g in seen) >= GRID else None))
    top = [collections.Counter(n[3] for n in x).most_common(1)[0] for x in ns]
    flat = [NAMES[k] for k, x in enumerate(ns) if top[k][1] / len(x) >= SAME]
    out.append(("세기", ", ".join(f"{NAMES[k]} {min(n[3] for n in x)}~{max(n[3] for n in x)}(가장 흔한 값 {top[k][1] / len(x):.0%})" for k, x in enumerate(ns)),
                f"{'과 '.join(flat)}의 세기가 거의 일정. 건반의 세기가 기록되지 않은 것으로 보임" if flat else None))
    out.append(("함께 치는 시간", f"5초 단위로 두 손 {share[2]:.0%}, 왼손 {share[0]:.0%}, 오른손 {share[1]:.0%}",
                f"{'오른손' if share[1] <= share[0] else '왼손'}이 쉬는 시간이 대부분" if share[2] < TOGETHER else None))
    out.append(("시작", f"왼손 {begin[0]:.1f}초, 오른손 {begin[1]:.1f}초", f"두 손의 시작이 {APART}초 넘게 차이남. 두 트랙의 시작 위치 확인" if abs(begin[0] - begin[1]) > APART else None))
    long = sum(n[1] - n[0] > 5000 for x in ns for n in x) / sum(map(len, ns))
    if long > 0.1:                                                               # 2,749 songs: .045 at the 99th percentile, one in a thousand above .1
        out.append(("음 길이", f"5초 넘게 울리는 음 {long:.0%}", "페달이 거꾸로 기록됐거나(건반을 켤 때 밟고 있었거나 나중에 꽂음) 떼는 신호가 빠진 것으로 보임"))
    if any(p["held"] for p in two):
        def mid(x):
            return sorted(x)[len(x) // 2]
        whole = two[:1] if how == "split" else two
        out.append(("페달", ", ".join(f"{'전체' if how == 'split' else NAMES[k]} {p['held'] / len(p['keys']):.0%}를 페달 떼는 곳까지 늘림" for k, p in enumerate(whole))
                    + f"(길이의 중앙값 {mid([x for p in whole for x in p['keys']])} -> {mid([n[1] - n[0] for x in ns for n in x])} ms)", None))
    bpm = sorted({round(60e6 / v, 1) for p in two for _, v in p["tempo"]})
    out.append(("빠르기", f"1분에 {bpm[0]:g}박" + (f"~{bpm[-1]:g}박" if len(bpm) > 1 else ""),
                None if all(p.get("timed", True) for p in two) else "파일에 빠르기가 없어 120박으로 읽음. 녹음한 프로젝트가 120이 아니면 음 길이와 속도가 틀림. 빠르기가 들어가게 다시 저장"))
    if how == "files" and two[0]["tempo"] != two[1]["tempo"]:
        out.append(("템포", "두 파일의 템포가 다름", "같은 프로젝트에서 저장한 파일인지 확인. 다르면 두 손의 박이 어긋남"))
    return out


# ---------- the file for training

def in_repo(path):
    """The git repository a path lies in, or None."""
    d = os.path.dirname(os.path.realpath(path))
    while not os.path.exists(os.path.join(d, ".git")):
        if d == os.path.dirname(d):
            return None
        d = os.path.dirname(d)
    return d


def same(notes):
    """A recording is known by its keys and velocities: moved, quantized or exported another way it is still the same one."""
    return hashlib.sha1(json.dumps(sorted([n[2], n[3]] for n in notes)).encode()).hexdigest()[:12]


def cut_long(notes, each=300000, whole=600000):
    """A recording of more than ten minutes as several of about five, cut where the hands rest longest within a minute of the even place:
    one that is kept for testing has to be left out as a whole, and half an hour in one file would leave nothing to learn or to test on."""
    a, long = notes[0][0], notes[-1][0] - notes[0][0]
    if long <= whole:
        return [notes]
    n, cuts = round(long / each), [0]
    for i in range(1, n):
        near = [k for k in range(cuts[-1] + 1, len(notes)) if abs(notes[k][0] - a - long * i / n) <= 60000]
        if near:
            cuts.append(max(near, key=lambda k: notes[k][0] - notes[k - 1][0]))
    return [notes[x:y] for x, y in zip(cuts, cuts[1:] + [len(notes)])]


def same_left(a, b, notes=12, ms=20):
    """Was the right hand played over one and the same left hand (record_takes.py)? One of the two may have ended earlier."""
    x, y = ([n for n in r["notes"] if not n[4]][:notes] for r in (a, b))
    return len(x) == len(y) == notes and all(m[2] == n[2] and abs((m[0] - x[0][0]) - (n[0] - y[0][0])) <= ms for m, n in zip(x, y))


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


def again(r, old):
    """Is it the recording that had this name before, cut or partly played again, and not another one? A second folder starts at
    take01 again. Of the runs of eight notes two performances of one tune by one pianist shared .37 at most, others .01."""
    runs, seen = h.grams(r["notes"]), set(h.grams(old["notes"]))
    return same_left(r, old) or same_hand(r, old) or bool(runs) and 2 * sum(g in seen for g in runs) >= len(runs)


def place(recs, sides, old={}):
    """Gives every recording a title and a side, both as they were when it, or what had its name (`old`), has been read before.
    Recordings over one left hand stay on one side: a model that has learned one of them knows half of the other.
    "own" in front: two_hand.load_songs keeps every title that begins like a held-out song out of training."""
    titles = {i: t for t, v in sides.items() for i in v["ids"]}
    for r in recs:
        r["title"] = titles.get(r["id"])
    taken = {r["title"] for r in recs}
    for r in recs:
        if not r["title"]:
            name = f"own {r['name']}"
            mine = [t for t in old if t.startswith(name) and t not in taken and again(r, old[t])]
            r["title"] = mine[0] if mine else name if name not in taken | set(sides) else f"{name} {r['id'][:6]}"
            taken.add(r["title"])
    test = {r["title"] for r in recs if sides.get(r["title"], {}).get("side") == "test"}
    mates = {r["title"]: {q["title"] for q in recs if q is r or again(q, r) or again(r, q)} for r in recs}
    test |= {t for t in mates if t not in sides and mates[t] & test}
    # to test on, rather one whose hands are known and with the five windows personalize.move asks for; which of these is left to the id
    size = {r["title"]: windows(r["notes"]) for r in recs}
    new = sorted((3 * sum(size[t] for t in mates[r["title"]]) > sum(size.values()), r["hands"] == "split", len(mates[r["title"]]), size[r["title"]] < 5, r["id"], r["title"]) for r in recs
                 if not mates[r["title"]] & set(sides) and len(mates[r["title"]]) < len(recs))
    for *_, t in new:
        if len(recs) >= 3 and len(test) < max(1, len(recs) // EVERY):
            test |= mates[t]
    for r in recs:
        r["side"] = "test" if r["title"] in test else "train"
    now = {t: {**v, "ids": list(v["ids"])} for t, v in sides.items()}
    for r in recs:
        ids = now.setdefault(r["title"], {"side": r["side"], "ids": []})["ids"]
        ids += [r["id"]] * (r["id"] not in ids)
    return now


def windows(notes):
    """Training windows the notes fill, as personalize.size counts them."""
    return max(1, round(len(h.to_tokens(h.order(notes), min(n[0] for n in notes))) / h.MAX_TOK))


def before(out):
    """What an earlier reading left in `out`, "sides" and the recordings by title. Nothing else may be written over, least of all a
    recording or the song files."""
    if not out.endswith(".json"):
        sys.exit(f"마지막 인자는 결과를 저장할 .json 파일: {out}")
    repo = in_repo(out)
    if repo:
        sys.exit(f"개인 자료이므로 git 저장소 안({repo})에는 저장하지 않음. 저장소 밖 경로 지정")
    if not os.path.exists(out):
        return {}, {}
    try:
        with open(out) as f:
            d = json.load(f)
        return d["sides"], {x["title"]: x for x in d["train"] + d["test"]}
    except (ValueError, KeyError, TypeError):
        sys.exit(f"이 도구가 만든 파일이 아니라 덮어쓰지 않음: {out}")


def read(*args):
    if len(args) < 2:
        sys.exit("사용: own_playing.py read <폴더 또는 .mid 파일들> <결과.json>")
    out, recs, bad = args[-1], [], 0
    sides, old = before(out)
    for name, files in recordings(args[:-1]):
        print(f"\n{name}  ({', '.join(os.path.basename(p) for _, p in files)})")
        try:
            two, how, words = one_file(files[0][1]) if files[0][0] is None else two_files(files)
            print(f"  손 구분: {words}")
            lines = check(two, how)
        except Refused as e:
            print(f"  판정: 사용 불가. {e}")
            bad += 1
            continue
        for what, numbers, warning in lines:
            print(f"  {what}: {numbers} - {'주의: ' + warning if warning else '정상'}")
        notes = sorted(([*n, k] for k, p in enumerate(two) for n in p["notes"]), key=lambda n: (n[0], n[4], n[2]))
        n = sum(bool(x[2]) for x in lines)
        print(f"  판정: 사용 가능{f'(주의 {n}개)' if n else ''}")
        cut = cut_long(notes)
        if len(cut) > 1:
            print(f"  길어서 {len(cut)}개로 나눔. 하나쯤은 확인용으로 빼 둠")
        recs += [{"name": f"{name} {i}번째" if len(cut) > 1 else name, "id": same(x), "notes": x, "hands": how, "files": [os.path.basename(p) for _, p in files]} for i, x in enumerate(cut, 1)]
    kept = {}
    for r in sorted(recs, key=lambda r: r["hands"] == "split"):                  # of two copies the one with known hands
        if r["id"] in kept:
            print(f"\n같은 연주라 한 번만 사용: {', '.join(r['files'])} = {', '.join(kept[r['id']]['files'])}")
        kept.setdefault(r["id"], r)
    recs = list(kept.values())
    if not recs:
        sys.exit(f"\n사용할 수 있는 녹음 없음(사용 불가 {bad}개). 저장하지 않음")
    now = place(recs, sides, old)
    x = {k: [{"title": r["title"], "artist": "me", "notes": r["notes"], "hands": r["hands"]} for r in recs if r["side"] == k] for k in ("train", "test")}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".part", "w") as f:
        json.dump({**x, "sides": now}, f, ensure_ascii=False)
    os.replace(out + ".part", out)
    size = {k: sum(windows(r["notes"]) for r in v) for k, v in x.items()}
    print(f"\n녹음 {len(recs)}개 사용, {bad}개 사용 불가 | 학습 {len(x['train'])}개(창 {size['train']}개), 확인용 {len(x['test'])}개(창 {size['test']}개)")
    if x["test"]:
        print("확인용(학습에 쓰지 않음):", ", ".join(r["title"] for r in x["test"]))
        if size["test"] * 3 > size["train"] + size["test"]:
            print(f"주의: 녹음의 {size['test'] / (size['train'] + size['test']):.0%}가 확인용으로 빠져 배우지 않음. 긴 녹음을 여러 파일로 나누고 {out}을 지운 뒤 다시 읽기")
    else:
        print(f"확인용 녹음 없음. 통째로 빼 둘 녹음이 있어야 과적합을 알 수 있으므로 이 녹음만으로는 학습 불가. {max(1, 3 - len(recs))}개 더 녹음한 뒤 함께 다시 읽기"
              + ". 지금 녹음은 모두 같은 왼손 위에서 친 것이므로 다른 왼손 반주로" * (len(recs) >= 3))
    if size["train"] < NEED:
        print(f"학습 분량 부족: 창 {size['train']}개, personalize.py의 최소 {NEED}개(창 하나는 음 약 340개)")
    gone = [t for t in sides if t not in {r["title"] for r in recs}]
    if gone:
        print(f"전에 읽었으나 이번에 없는 녹음 {len(gone)}개는 결과에서 빠짐: {', '.join(gone)}")
    print("저장:", out)


# ---------- ground truth for split_hands

def compare(notes):
    """Notes, notes given to the right hand by whom they belong to: [left total, left called right], [right total, right called left]."""
    got = [[0, 0], [0, 0]]
    for *_, i, hand in h.split_hands([[*n[:3], i] for i, n in enumerate(notes)]):
        got[notes[i][4]][0] += 1
        got[notes[i][4]][1] += hand != notes[i][4]
    return got


def hands(path):
    with open(path) as f:
        d = json.load(f)
    songs = d["train"] + d["test"]
    known, tot = [x for x in songs if x["hands"] != "split"], [[0, 0], [0, 0]]
    if len(known) < len(songs):
        print(f"손을 코드로 나눈 녹음 {len(songs) - len(known)}개는 정답이 없어 제외")
    if not known:
        sys.exit("손이 확인된 녹음 없음. 손마다 트랙이나 파일을 나눈 녹음 필요")

    def show(name, v):
        (l, a), (r, b) = v
        print(f"{name}: 음 {l + r:,}개, 맞음 {1 - (a + b) / (l + r):.1%} | 오른손 음을 왼손으로 {b / r:.1%}({b}/{r}) | 왼손 음을 오른손으로 {a / l:.1%}({a}/{l})")
    for x in known:
        v = compare(x["notes"])
        show(x["title"], v)
        tot = [[p + q for p, q in zip(a, b)] for a, b in zip(tot, v)]
    if len(known) > 1:
        show("합계", tot)


if __name__ == "__main__":
    modes = {"read": read, "count": count, "hands": hands}
    if len(sys.argv) < 3 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    modes[sys.argv[1]](*sys.argv[2:])
