"""Left-hand inputs for the Magenta RealTime 3 solo test (docs/experiments/MRT3_SOLO.md).

Usage: python scripts/mrt3_inputs.py <out dir>
Reads the real-performance clips the user picked (listening/reference_candidates), removes the top line
(bebop_fragment_retrieval.split_song) and renders 48 kHz piano audio: <id>_lh.wav (left hand only), <id>_full.wav (as played),
<id>_line.wav (the real solo line, only a reference for the measurements).
Note data and audio stay outside the repository."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
CLIPS = "/Users/ohhalim/git_box/listening/reference_candidates"
IDS = ("18", "16", "06")                       # clips with licks the user wanted (#1809)
RATE = 48000


def render(notes, stem):
    import pretty_midi
    from bebop_fragment_retrieval import SF2
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(n.velocity, n.pitch, n.start, n.end) for n in notes]
    pm.instruments.append(inst)
    pm.write(stem + ".mid")
    subprocess.run(["fluidsynth", "-ni", "-q", "-F", stem + ".wav", "-r", str(RATE), SF2, stem + ".mid"], check=True,
                   stdout=subprocess.DEVNULL)


def main(out):
    from bebop_fragment_retrieval import load_notes, split_song
    os.makedirs(out, exist_ok=True)
    rep = {}
    for c in IDS:
        notes = load_notes(os.path.join(CLIPS, c + ".mid"))
        line, _, acc, _ = split_song(notes)
        lh = [n for _, n in acc]
        render(lh, os.path.join(out, c + "_lh"))
        render([n for _, n in notes], os.path.join(out, c + "_full"))
        render([n for _, n in line], os.path.join(out, c + "_line"))
        on = sorted({round(n.start / 0.05) for n in lh})
        gaps = [b.start - a.start for a, b in zip(lh, lh[1:])]
        rep[c] = {"notes": len(notes), "line": len(line), "lh": len(lh), "lh_attacks_per_s": round(len(on) / 30, 2),
                  "lh_longest_gap_s": round(max(gaps), 2), "lh_pitch": [min(n.pitch for n in lh), max(n.pitch for n in lh)]}
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main(sys.argv[1])
