"""Names of chords: what they hold, what a hand on the keyboard is called, and a line of them for the bars of a track. Standard library
only: the studio's server uses it too."""
from __future__ import annotations

import re

NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
LETTER = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
KINDS = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
         "dim": (0, 3, 6), "aug": (0, 4, 8), "sus4": (0, 5, 7), "7sus4": (0, 5, 7, 10), "sus2": (0, 2, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "mM7": (0, 3, 7, 11), "5": (0, 7),
         "9": (0, 4, 10, 2), "maj9": (0, 4, 11, 2), "m9": (0, 3, 10, 2), "add9": (0, 4, 7, 2)}
ALSO = {"M": "", "maj": "", "M7": "maj7", "min": "m", "min7": "m7", "-": "m", "-7": "m7", "ø": "m7b5", "m7-5": "m7b5", "o": "dim", "o7": "dim7", "+": "aug", "sus": "sus4", "M9": "maj9", "min9": "m9"}


def chord(name):
    """(root, pitch classes, bass) of a chord name such as F#m7 or Dm7/G; None for N (no chord)."""
    if not name or name == "N":
        return None
    top, _, low = name.partition("/")

    def note(x):
        p, k = LETTER[x[0]], 1
        while k < len(x) and x[k] in "#b":
            p, k = p + (1 if x[k] == "#" else -1), k + 1
        return p % 12, x[k:]
    if not top or top[0] not in LETTER or note(top)[1] not in KINDS or (low and (low[0] not in LETTER or note(low)[1])):
        raise ValueError(f"모르는 코드: {name}")
    root, kind = note(top)
    return root, frozenset((root + i) % 12 for i in KINDS[kind]), note(low)[0] if low else root


def spelled(x):
    """A chord as somebody types it, in the names used here."""
    x = x.strip().replace("♯", "#").replace("♭", "b").replace("Δ", "maj7")
    m = re.fullmatch(r"([A-Ga-g][#b]*)([^/]*)(?:/([A-Ga-g][#b]*))?", x)
    if x in ("N", "N.C.", "NC"):
        return "N"
    if not m or (kind := ALSO.get(m[2], m[2])) not in KINDS:
        raise ValueError(f"모르는 코드: {x}")
    return m[1][0].upper() + m[1][1:] + kind + ("/" + m[3][0].upper() + m[3][1:] if m[3] else "")


def line(text, bars):
    """One name for each of `bars` bars from "Am7 F C G" or "Am7 | F | C | G": begins again when it is through; % is the bar before."""
    text, out = text.strip(" ,|\n\t"), []
    for x in re.split(r"[|,\n]", text) if "|" in text else re.split(r"[\s,]+", text):
        x = x.strip(" ,\t") or "%"
        if re.search(r"[\s,]", x):
            raise ValueError(f"한 마디에 코드 하나만 적을 수 있음: {x}")
        out.append(out[-1] if x == "%" and out else spelled(x))
    if len(out) > bars:
        raise ValueError(f"마디는 {bars}개인데 코드가 {len(out)}개")
    return [out[k % len(out)] for k in range(bars)]


def named(pitches):
    """The simplest name for keys held down; the lowest one is the bass. None for fewer than two different notes."""
    pcs, bass = {p % 12 for p in pitches}, min(pitches, default=0) % 12
    if len(pcs) < 2:
        return None
    best = None
    for root in pcs:
        for order, (kind, x) in enumerate(KINDS.items()):
            have = {(root + i) % 12 for i in x}
            missing = have - pcs
            if (root + x[1]) % 12 in missing or (len(x) > 3 and (root + x[-1]) % 12 in missing):       # the third, and what gives the name, must be there
                continue
            cost = 3 * len(pcs - have) + 2 * len(missing) + (1.5 if root != bass else 0) + 0.01 * order
            if best is None or cost < best[0]:
                best = cost, NAMES[root] + kind + ("" if root == bass else "/" + NAMES[bass])
    return best and best[1]
