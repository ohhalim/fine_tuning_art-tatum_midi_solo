import os
import shutil
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "dj"), os.path.join(ROOT, "scripts"), os.path.dirname(os.path.abspath(__file__))]
import choose as ch
import rekordbox as r
import solo as d
import two_hand as h

try:
    import torch
except ImportError:
    torch = None
from test_two_hand import Fake

BEAT = 60000 / 126


class ChordTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(d.chord("F#m7"), (6, frozenset((6, 9, 1, 4)), 6))
        self.assertEqual(d.chord("Bb"), (10, frozenset((10, 2, 5)), 10))
        self.assertEqual(d.chord("Dm7/G")[2], 7)
        self.assertIsNone(d.chord("N"))
        for bad in ("Hm", "Cfoo", "C/x", "C/Gm"):
            with self.assertRaises(ValueError):
                d.chord(bad)

    def test_the_model_may_hear_a_chord_twice_in_its_bar(self):
        bars = [(0, 1920, "Dm7"), (1920, 3840, "G7")]
        once, twice = d.left_hand(bars), d.left_hand(bars, times=2)
        self.assertEqual(sorted({n[0] for n in twice}), [0, 960, 1920, 2880])
        self.assertEqual([n[2] for n in twice if n[0] < 960], [n[2] for n in once if n[0] < 960])
        self.assertTrue(all(n[1] == n[0] + 940 for n in twice))

    def test_a_figure_that_goes_round_and_round(self):
        self.assertEqual(ch.again([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 0)
        self.assertEqual(ch.again([1, 2, 1, 2, 1, 2, 7, 8, 9, 10]), 0.4)
        beats, bars = [500 * k for k in range(9)], [[0, 2000, "C"], [2000, 4000, "C"]]
        line = [60, 64, 62, 67, 65, 69, 71, 72, 74, 72, 69, 67, 71, 64, 65, 62]
        tell = lambda p: ch.failed(ch.numbers([[250 * k, 250 * k + 200, x, 80, 1] for k, x in enumerate(p)], bars, beats, 0, 4000))
        self.assertNotIn("again", tell(line))
        self.assertIn("again", tell(line[:8] + [60, 64, 60, 64, 60, 64, 60, 64]))

    def test_a_solo_that_hardly_rests(self):
        """Sixteenths for two bars on end, or bars of nothing but chords: behind the others, but not ruled out."""
        beats, bars = [500 * k for k in range(17)], [[2000 * k, 2000 * k + 2000, "C"] for k in range(4)]
        line = [60, 64, 62, 67, 65, 69, 71, 72, 74, 72, 69, 67, 71, 64, 65, 62]
        x = lambda on, down=(0,): ch.numbers([[125 * k, 125 * k + 100, line[(k * 5 + k // 16) % 16] - i, 80, 1] for k in on for i in down], bars, beats, 0, 8000)
        full, rests, thick = x(range(64)), x([k for k in range(64) if k % 11 < 8]), x(range(0, 64, 4), (0, 3, 7))
        self.assertEqual([(round(y["full"], 2), y["line"]) for y in (full, rests, thick)], [(1.0, 64), (0.0, 8), (1.0, 1)])
        self.assertEqual([ch.dense(y) for y in (full, rests, thick)], [True, False, True])
        self.assertEqual(ch.rank([full, {**full, "line": 9, "full": 0}], [9.0, 0.0]), [1, 0])

    def test_voicing_holds_the_chord_and_moves_little(self):
        for name in ("Cmaj7", "F#m7", "Bb7", "Ebm7b5", "Dm7/G", "A5"):
            v = d.voicing(name)
            _, pcs, bass = d.chord(name)
            self.assertEqual(v[0] % 12, bass)
            self.assertEqual({p % 12 for p in v} | {bass}, set(pcs) | {bass})
            self.assertTrue(all(41 <= p < 70 for p in v))
        a = d.voicing("Dm7")
        b = d.voicing("G7", a)
        self.assertLess(abs(sum(a[1:]) / len(a[1:]) - sum(b[1:]) / len(b[1:])), 4)


class GridTest(unittest.TestCase):
    def test_steps_follow_the_tempo(self):
        for bpm, steps in ((126, 4), (90, 6), (174, 4), (75, 8), (60, 8)):
            g = d.Grid([k * 60000 / bpm for k in range(9)])
            self.assertEqual(g.steps, steps, bpm)

    def test_near(self):
        g = d.Grid([k * 500 for k in range(5)])
        self.assertEqual([g.at[g.near(t)] for t in (0, 60, 70, 490, 1130)], [0, 0, 125, 500, 1125])


@unittest.skipIf(torch is None, "torch")
class SoloTest(unittest.TestCase):
    def setUp(self):
        self.beats = [1000 + k * BEAT for k in range(33)]
        self.grid = d.Grid(self.beats)
        self.left = d.left_hand([(self.beats[k], self.beats[k + 4], c) for k, c in ((0, "Dm7"), (4, "G7"), (8, "Cmaj7"), (12, "A7"), (16, "Dm7"), (20, "G7"), (24, "Cmaj7"), (28, "Cmaj7"))])

    def run_solo(self, **k):
        self.m = Fake()
        return d.solo(self.m, self.grid, self.left, self.beats[0], self.beats[32], **k)

    def test_every_note_is_on_the_grid(self):
        for seed in range(4):
            out = self.run_solo(seed=seed)
            self.assertGreater(len(out), 40)
            self.assertTrue(all(n[0] in self.grid.at for n in out))
            self.assertTrue(all(self.beats[0] <= n[0] < self.beats[32] for n in out))
            self.assertEqual(out, sorted(out, key=lambda n: n[0]))
            self.assertEqual(len({(n[0], n[2]) for n in out}), len(out))

    def test_context_is_what_sounded(self):
        """What the model was fed is the chords and its own notes, at the times they sound, in order."""
        out = self.run_solo(seed=1)
        seg, notes, kind = 0, [], None
        for t in self.m.seq[:self.m.n]:
            if t == "<T>":
                seg += 1
            elif isinstance(t, tuple) and t[0] in h.INST:
                kind = t
            elif isinstance(t, tuple) and t[0] == "onset":
                notes.append((seg * h.SEG + t[1], kind[0] == h.INST[1], kind[1]))
        self.assertEqual([n[0] for n in notes], sorted(n[0] for n in notes))
        t0 = int(self.beats[0] // 10 * 10)
        self.assertEqual([(n[0], n[2]) for n in notes if n[1]], [(int((n[0] - t0) // 10 * 10), n[2]) for n in out])
        heard = [(n[0], n[2]) for n in notes if not n[1]]
        self.assertEqual(heard, [(int((n[0] - t0) // 10 * 10), n[2]) for n in h.order(self.left)][:len(heard)])
        self.assertGreaterEqual(len(heard), len(self.left) - 5)

    def test_landing(self):
        for seed in range(5):
            out = self.run_solo(seed=seed, land={0, 4, 7}, rest=BEAT)
            self.assertAlmostEqual(out[-1][0], self.beats[32], places=6)
            self.assertIn(out[-1][2] % 12, {0, 4, 7})
            self.assertLess(out[-2][0], self.beats[31])

    def test_goes_on_from_the_player(self):
        past = [[k * 100, k * 100 + 90, 60 + k % 5, 70, 1] for k in range(9)]
        out = self.run_solo(past=past)
        self.assertGreaterEqual(out[0][0], self.beats[0])
        self.assertEqual([t[1] for t in self.m.seq[:40] if isinstance(t, tuple) and t[0] == h.INST[1]][:9], [n[2] for n in past])

    def test_it_rests(self):
        on = lambda breathe: sum(len({n[0] for n in self.run_solo(seed=k, breathe=breathe)}) for k in range(4))
        self.assertLess(on(3), on(0))

    def test_seed_repeats(self):
        self.assertEqual(self.run_solo(seed=3), self.run_solo(seed=3))
        self.assertNotEqual(self.run_solo(seed=3), self.run_solo(seed=4))

    def test_clock(self):
        """The model's time runs slower; what comes back is on the real grid, and denser."""
        n = {}
        for clock in (1.0, 2.0, (1.0, 2.0)):
            n[clock] = 0
            for seed in (2, 3, 4):                          # the toy model now and then rests for a whole segment: one seed says little
                out = d.on_clock(Fake(), self.grid, self.left, self.beats[0], self.beats[32], clock=clock, seed=seed, land={0, 4, 7}, rest=BEAT)
                self.assertTrue(all(x[0] in self.grid.at for x in out))
                self.assertAlmostEqual(out[-1][0], self.beats[32], places=6)
                self.assertTrue(all(x[1] > x[0] for x in out))
                self.assertLessEqual(max(x[1] for x in out[:-1]), self.beats[31])          # the beat before the drop is empty
                n[clock] += len({x[0] for x in out})
        self.assertGreater(n[2.0], n[1.0] * 1.2)
        self.assertGreater(n[(1.0, 2.0)], n[1.0])

    def test_slowed_grid_and_back(self):
        slow = self.grid.slowed((1.0, 2.0), self.beats[0], self.beats[32])
        for t in (self.beats[0], self.beats[7] + 33, self.beats[31] + 400):
            self.assertAlmostEqual(slow.moved(self.grid, self.grid.moved(slow, t)), t, places=6)
        self.assertAlmostEqual((slow.at[-1] - slow.at[0]) / (self.grid.at[-1] - self.grid.at[0]), 1.5, delta=0.03)

    def test_register_curve(self):
        m = Fake()
        b = d.shape(m, 0, 1000, low=-6, high=6, centre=63, width=3)
        first, last = b(0), b(1000)
        lowest, highest = m.id[("guitar", 60, 60)], m.id[("guitar", 65, 60)]
        self.assertGreater(first[lowest], first[highest])
        self.assertGreater(last[highest], last[lowest])
        self.assertEqual(float(first[m.id["<T>"]]), 0)

    def test_play_times(self):
        out = d.play_times([[0, 500, 60, 80, 1], [120, 200, 60, 80, 1], [120, 400, 64, 80, 1]], late=10)
        self.assertEqual(out[0][:2], [10, 125])
        self.assertEqual(out[2][:2], [130, 410])


def tag(kind, head, body):
    """A section with `head` bytes of header, the first 12 of them the usual ones."""
    return kind.encode() + struct.pack(">II", head, 12 + len(body)) + body


class RekordboxTest(unittest.TestCase):
    def file(self, *sections):
        b = b"".join(sections)
        return b"PMAI" + struct.pack(">II", 28, 28 + len(b)) + bytes(16) + b

    def test_reads_path_grid_and_cues(self):
        name = "?/노래.mp3\0".encode("utf-16-be")
        path = tag("PPTH", 16, struct.pack(">I", len(name)) + name)
        beats = tag("PQTZ", 24, struct.pack(">III", 0, 0x80000, 3) + b"".join(struct.pack(">HHI", 1 + k, 12600, 100 + 476 * k) for k in range(3)))
        text = "drop\0".encode("utf-16-be")
        entry = struct.pack(">IBBHII", 1, 1, 0, 1000, 60500, 0xFFFFFFFF) + bytes(12) + struct.pack(">I", len(text)) + text
        cue = b"PCP2" + struct.pack(">II", 16, 12 + len(entry)) + entry
        more = tag("PCO2", 20, struct.pack(">IHH", 1, 1, 0) + cue)
        with tempfile.TemporaryDirectory() as t:
            with open(os.path.join(t, "ANLZ0000.DAT"), "wb") as f:
                f.write(self.file(path, beats))
            with open(os.path.join(t, "ANLZ0000.EXT"), "wb") as f:
                f.write(self.file(path, more) + b"PWV4\0\0")            # a damaged end
            got = r.read(t)
            self.assertEqual(got["path"], "?/노래.mp3")
            self.assertEqual(got["beats"], [[100, 1, 126.0], [576, 2, 126.0], [1052, 3, 126.0]])
            self.assertEqual(got["cues"], [{"ms": 60500, "hot": 1, "name": "drop"}])
            self.assertEqual(r.find("/다른/폴더/노래.mp3", t)["beats"], got["beats"])

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe가 필요함")
    def test_the_analysis_that_fits_the_file(self):
        """Two of one name, as an old file of that name leaves behind: the one that ends where the file ends, of equals the newer one."""
        import wave
        name = "?/a.wav\0".encode("utf-16-be")
        with tempfile.TemporaryDirectory() as t:
            for k, (bpm, first) in enumerate(((120, 0), (128, 0), (128, 40))):
                gap = 60000 / bpm
                beats = tag("PQTZ", 24, struct.pack(">III", 0, 0x80000, 0 or 8 * (1 + 2 * (k == 0))) + b"".join(struct.pack(">HHI", 1 + b % 4, bpm * 100, int(first + b * gap)) for b in range(8 * (1 + 2 * (k == 0)))))
                os.makedirs(f"{t}/{k}")
                with open(f"{t}/{k}/ANLZ0000.DAT", "wb") as f:
                    f.write(self.file(tag("PPTH", 16, struct.pack(">I", len(name)) + name), beats))
                os.utime(f"{t}/{k}/ANLZ0000.DAT", (1000 + k, 1000 + k))
            with wave.open(f"{t}/a.wav", "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000); w.writeframes(bytes(2 * int(8000 * 3.5)))
            self.assertEqual(r.find(f"{t}/a.wav", t)["beats"][0], [40, 1, 128.0])

    def test_reads_masked_phrases(self):
        """Mood high, two phrases: the bytes after the count are masked with it."""
        entries = [(1, 1, 1), (2, 65, 5)]
        body = struct.pack(">H6xH2xBx", 1, 129, 0) + b"".join(struct.pack(">HHH18x", *e) for e in entries)
        hidden = bytes(x ^ ((r.MASK[k % 19] + 2) & 255) for k, x in enumerate(body))
        for raw in (body, hidden):
            t = b"PSSI" + struct.pack(">IIHHH", 32, 18 + len(raw), 1, 24, 2) + raw
            self.assertEqual(r.phrases(t, 32), {"mood": 1, "end": 129, "list": [[1, 1], [65, 5]]})




class ClashTest(unittest.TestCase):
    def test_a_semitone_beside_the_track(self):
        """Over a bar that holds C E G, whatever its chord is called, C# beside C counts and D, between, does not."""
        import choose
        beats = [500.0 * k for k in range(9)]
        bars, row = [[0, 2000, "A"], [2000, 4000, "A"]], [99, 5, 20, 10, 90, 20, 30, 95, 10, 20, 10, 5]
        line = lambda pcs: [[250 * k, 250 * k + 250, 60 + pcs[k % len(pcs)], 70, 1] for k in range(16)]
        x = lambda pcs, pitch=(row, row): choose.numbers(line(pcs), bars, beats, 0, 4000, pitch)["clash"]
        self.assertEqual((x([0, 4, 7]), x([1, 1, 1]), x([0, 1]), x([2, 9])), (0, 1, 0.5, 0))
        self.assertEqual(x([1], None), 0)
        a, b = (choose.numbers(line(p), bars, beats, 0, 4000, (row, row)) for p in ([1, 3, 4, 6, 8, 11], [0, 2, 4, 5, 7, 9]))
        self.assertEqual(choose.rank([{**b, "clash": a["clash"]}, b]), [1, 0])

    def test_pitches_that_fit_the_bar(self):
        """Called F# by mistake, C major by its pitches. With all seven known the others are wrong; with fewer only what rubs is."""
        import choose
        beats = [500.0 * k for k in range(9)]
        bars, row = [[0, 2000, "F#"], [2000, 4000, "F#"]], [99, 5, 20, 10, 90, 20, 30, 95, 10, 20, 10, 5]
        x = lambda pcs, use: choose.numbers([[250 * k, 250 * k + 250, 60 + pcs[k % len(pcs)], 70, 1] for k in range(16)], bars, beats, 0, 4000, (row, row), use and (use, use))["inside"]
        self.assertLess(x([0, 2, 4, 7], None), 0.5)
        self.assertEqual(x([0, 2, 4, 7], [0, 2, 4, 5, 7, 9, 11]), 1)
        self.assertEqual(x([0, 10], [0, 2, 4, 5, 7, 9, 11]), 0.5)
        self.assertEqual(x([0, 10], [0, 7]), 1)                      # nobody knows whether Bb belongs here
        self.assertEqual(x([0, 1], [0, 7]), 0.5)                     # C# beside a loud C does not


class SceneTest(unittest.TestCase):
    def test_chords_of_the_user_go_before_the_heard_ones(self):
        import make
        beats = [500.0 * k for k in range(161)]
        a = {"file": "x.wav", "bpm": 120.0, "key": "C", "beats": beats, "bars": list(range(0, 160, 4)), "chords": ["C"] * 40}
        s = make.scene(a, 16, chords="Am7 F")
        self.assertEqual([c[2] for c in s["chords"]], ["Am7", "F"] * 4 + ["Am7"])
        self.assertEqual(s["land"], sorted({9, 0, 4, 7}))
        self.assertEqual({c[2] for c in make.scene(a, 16)["chords"]}, {"C"})
        with self.assertRaises(make.Wrong):
            make.scene(a, 16, chords="Am7 what")


if __name__ == "__main__":
    unittest.main()
