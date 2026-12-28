"""Reads what rekordbox has found out about its tracks: beat grid, cue points and, where they were analysed, phrases.
Read only, from the analysis files (ANLZ0000.DAT, .EXT); the encrypted data base is left alone. docs/DJ_SOLO.md

    python rekordbox.py list [text]        tracks whose path contains the text
"""
import json
import os
import struct
import subprocess
import sys
import unicodedata

ROOT = os.path.expanduser("~/Library/Pioneer/rekordbox/share/PIONEER/USBANLZ")
MASK = bytes((0xCB, 0xE1, 0xEE, 0xFA, 0xE5, 0xEE, 0xAD, 0xEE, 0xE9, 0xD2, 0xE9, 0xEB, 0xE1, 0xE9, 0xF3, 0xE8, 0xE9, 0xF4, 0xE1))


def tags(b):
    """(kind, header length, bytes) of every section. A damaged file ends the list, it does not raise."""
    if b[:4] != b"PMAI" or len(b) < 12:
        return
    p = struct.unpack(">I", b[4:8])[0]
    while p + 12 <= len(b):
        head, size = struct.unpack(">II", b[p + 4:p + 12])
        if size < 12 or p + size > len(b):
            return
        yield b[p:p + 4].decode("latin1"), head, b[p:p + size]
        p += size


def path_of(t):
    n = struct.unpack(">I", t[12:16])[0]
    return t[16:16 + n].decode("utf-16-be", "replace").rstrip("\0")


def grid(t):
    """[[ms, beat of the bar 1..4, BPM], ...]"""
    n = struct.unpack(">I", t[20:24])[0]
    out = []
    for k in range(n):
        e = t[24 + 8 * k:32 + 8 * k]
        if len(e) < 8:
            break
        beat, bpm, ms = struct.unpack(">HHI", e)
        out.append([ms, beat, bpm / 100])
    return out


def cues(t, head):
    """[{"ms", "end" for a loop, "hot" 0 for a memory cue, "name"}] of an extended cue list."""
    out, p = [], head
    while p + 28 <= len(t) and t[p:p + 4] == b"PCP2":
        size, hot = struct.unpack(">II", t[p + 8:p + 16])
        if size < 28:
            break
        ms, end = struct.unpack(">II", t[p + 20:p + 28])
        name = ""
        if size >= 44:
            n = struct.unpack(">I", t[p + 40:p + 44])[0]
            if 0 < n <= size - 44:
                name = t[p + 44:p + 44 + n].decode("utf-16-be", "replace").rstrip("\0")
        out.append({"ms": ms, "hot": hot, "name": name, **({"end": end} if t[p + 16] == 2 else {})})
        p += size
    return out


def phrases(t, head):
    """{"mood": 1 high, 2 mid, 3 low, "end": last beat, "list": [[first beat (from 1), kind], ...]}. Newer files are masked."""
    n = struct.unpack(">H", t[16:18])[0]
    body = t[18:]
    if struct.unpack(">H", t[18:20])[0] > 20:                       # the mood is 1, 2 or 3: anything large is masked
        body = bytes(x ^ ((MASK[k % 19] + n) & 255) for k, x in enumerate(body))
    mood, end = struct.unpack(">H", body[0:2])[0], struct.unpack(">H", body[8:10])[0]
    out, step, base = [], struct.unpack(">H", t[14:16])[0], head - 18      # before the length of an entry: a version
    for k in range(n):
        e = body[base + step * k:base + step * (k + 1)]
        if len(e) < 6:
            break
        out.append(list(struct.unpack(">HH", e[2:6])))
    return {"mood": mood, "end": end, "list": out}


def read(folder):
    x = {"path": "", "beats": [], "cues": []}
    for name in ("ANLZ0000.DAT", "ANLZ0000.EXT"):
        try:
            with open(os.path.join(folder, name), "rb") as f:
                b = f.read()
        except OSError:
            continue
        for kind, head, t in tags(b):
            if kind == "PPTH":
                x["path"] = x["path"] or path_of(t)
            elif kind == "PQTZ":
                x["beats"] = x["beats"] or grid(t)
            elif kind == "PCO2":
                x["cues"] += cues(t, head)
            elif kind == "PSSI":
                x["phrases"] = phrases(t, head)
    x["cues"].sort(key=lambda c: c["ms"])
    return x


def tracks(root=ROOT):
    for d, _, files in os.walk(root):
        if "ANLZ0000.DAT" in files:
            x = {**read(d), "at": os.path.getmtime(os.path.join(d, "ANLZ0000.DAT"))}
            if x["path"] and x["beats"]:
                yield x


def seconds(path):
    """How long an audio file is; None when that cannot be told."""
    try:
        return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True).stdout)
    except (OSError, ValueError):                                      # OSError: ffprobe is not there
        return None


def fitting(found, path):
    """The analysis that belongs to the file, of those with its name: grids end where the file ends (544 tracks: 1.1 s apart at most).
    Of equals the newest."""
    if len(found) < 2:
        return found[0] if found else None
    long = seconds(path)
    return min(found, key=lambda x: (round(abs(x["beats"][-1][0] / 1000 - long)) if long else 0, -x["at"]))


def find(path, root=ROOT):
    """The analysis of an audio file. What is stored is its name, without the folder."""
    same = lambda p: unicodedata.normalize("NFC", os.path.basename(p)).lower()      # Korean names come in two spellings
    return fitting([x for x in tracks(root) if same(x["path"]) == same(path)], path)


def main(what="list", text=""):
    for x in tracks():
        if what == "list" and text.lower() in x["path"].lower():
            print(json.dumps({"path": x["path"], "bpm": x["beats"][0][2], "beats": len(x["beats"]), "cues": len(x["cues"])}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
