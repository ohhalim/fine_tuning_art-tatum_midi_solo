"""A solo into a track: loudness, room for the solo, and nothing changed elsewhere (scripts/dj/mix.py, make.py). No sound, no plug-in."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "scripts", "dj"), os.path.join(HERE, "scripts")]
if np is not None:
    import make
    import mix
    import rekordbox
R = 44100


def tone(notes, seconds, start=0.0, level=.2):
    """Square waves that die away, one for each note."""
    x = np.zeros((int(seconds * R), 2))
    for a, z, p, v, *_ in notes:
        i, n = int((a / 1000 - start) * R), int((z - a) / 1000 * R)
        t = np.arange(n) / R
        x[i:i + n] += (level * v / 90 * np.sign(np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t)) * np.exp(-4 * t))[:, None]
    return x


def record(seconds, seed=0):
    """Something like dance music: a kick, noise in every band, a chord."""
    g, t = np.random.default_rng(seed), np.arange(int(seconds * R)) / R
    x = .5 * np.sin(2 * np.pi * 50 * t) * np.exp(-8 * (t % .48)) + .05 * g.normal(size=len(t)) + sum(.05 * np.sin(2 * np.pi * f * t) for f in (220, 262, 330))
    return np.stack([x, x], 1)


@unittest.skipUnless(np, "numpy가 필요함")
class MixTest(unittest.TestCase):
    def setUp(self):
        self.notes = [[4000 + 240 * k, 4000 + 240 * k + 200, 76 + (k * 5) % 9, 90, 1] for k in range(16)]

    def test_loudness(self):
        """A sine of 997 Hz, both sides, reads its level (BS.1770 is built so)."""
        t = np.arange(10 * R) / R
        x = np.stack([.1 * np.sin(2 * np.pi * 997 * t)] * 2, 1)
        self.assertAlmostEqual(mix.loudness(x), -20.0, delta=.1)
        self.assertAlmostEqual(mix.loudness(np.vstack([x, np.zeros((20 * R, 2))])), -20.0, delta=.3)      # silence does not count
        self.assertEqual(mix.loudness(np.zeros((R, 2))), -np.inf)

    def test_into(self):
        old, dry = record(12), tone(self.notes, 5, 3.9)
        new, x = mix.into(old, dry, 3.9, self.notes, 480, drop=7.84)
        a, z = int(3.9 * R), int(8.9 * R)
        self.assertTrue((new[:a] == old[:a]).all() and (new[z:] == old[z:]).all())
        self.assertGreater(np.abs(new[a:z] - old[a:z]).max(), .01)
        self.assertAlmostEqual(x["both"], x["track"], delta=1.0)                  # no louder for the solo
        self.assertAlmostEqual(x["solo"], max(x["track"], x["whole"] - 9) - 2, delta=.11)
        self.assertLessEqual(np.abs(new).max(), max(mix.TOP, np.abs(old).max()) + 1e-6)
        self.assertGreater(x["heard"], .9)

    def test_from_the_very_beginning(self):
        old, notes = record(6), [[n[0] - 3900, n[1] - 3900, *n[2:]] for n in self.notes[:8]]
        new, _ = mix.into(old, tone(notes, 4, -.4), -.4, notes, 480)
        d = np.abs(new - old).max(1)
        self.assertGreater(d[int(.1 * R):int(.3 * R)].max(), .01)
        self.assertLess(d[int(4 * R):].max(), 1e-12)

    def test_heard(self):
        """The measure can say no: the same solo 30 dB lower does not stand out."""
        old, dry = record(6, 1), tone(self.notes, 5, 3.9)
        part = record(12, 1)[int(3.9 * R):int(8.9 * R)]
        self.assertGreater(mix.heard(part, dry, self.notes, 3.9), .9)
        self.assertLess(mix.heard(part, dry * 10 ** (-30 / 20), self.notes, 3.9), .3)
        self.assertEqual(mix.heard(old, dry, [], 3.9), 0.0)

    def test_echo_ends(self):
        """Nothing of the solo is left on the drop but the note that lands there."""
        old, dry = .3 * record(12), tone(self.notes[:8], 5, 3.9)                  # the last note ends at 5.88 s
        rest = lambda drop: np.abs(mix.into(old, dry, 3.9, self.notes[:8], 480, drop=drop)[0] - old)[int(6.3 * R):int(8.8 * R)].max()
        self.assertLess(rest(6.2), 1e-12)
        self.assertGreater(rest(None), 1e-3)

    def test_the_drop_of_a_loud_track_comes_in_as_loud_as_it_was(self):
        x = np.clip(record(16) * 3.2, -.98, .98)
        dry = tone(self.notes, 9, 3.5)
        y, _ = mix.into(x, dry, 3.5, self.notes, .48, drop=8.0)
        kick = lambda z, t: np.sqrt((z[int(t * R):int((t + .1) * R)] ** 2).mean())                # noqa: E731
        for t in (8.0, 8.16, 8.64):
            self.assertLess(abs(20 * np.log10(kick(y, t) / kick(x, t))), .1)
        self.assertLessEqual(np.abs(y[int(4 * R):int(7.98 * R)]).max(), .99)

    def test_a_track_made_too_loud(self):
        """A few peaks above full scale stay as they are; a track that is far above it is turned down as a whole, not cut off."""
        x = record(3); x *= .9 / np.abs(x).max()
        few = x.copy(); few[1000:1004] = 1.2
        self.assertEqual((mix.fits(x)[1], mix.fits(few)[1]), (0.0, 0.0))
        self.assertIs(mix.fits(few)[0], few)
        y, turned = mix.fits(x * 2.2)
        self.assertAlmostEqual(np.abs(y).max(), .999, places=6)
        self.assertAlmostEqual(turned, 20 * np.log10(.999 / 1.98), delta=.06)
        self.assertLess(np.abs(y / np.abs(y).max() - x / np.abs(x).max()).max(), 1e-9)
        self.assertEqual(mix.fits(np.zeros((9, 2)))[1], 0.0)

    def test_the_bars_of_the_solo_are_turned_down_once(self):
        """What make.mixed does with a track that is far too loud: the same file as with the track at its proper level."""
        x = record(12); x *= .95 / np.abs(x).max(); files, at = {}, {"file": "", "bpm": 125.0, "start": 4000.0, "end": 7840.0, "place": "before"}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(make, "played", lambda s, t, sound: [(t[0]["notes"], tone(t[0]["notes"], 5, 4 - make.LEAD / 1000))]):
            for name, much in (("proper", 1), ("loud", 2.2)):
                with mock.patch.object(mix, "decode", lambda path: x * much), mock.patch.object(mix, "write", lambda path, y: files.setdefault(name, y)):
                    files[name + " levels"] = make.mixed(at, self.notes, d, name)["levels"]
        self.assertEqual((files["proper levels"]["turned"], files["loud levels"]["turned"]), (0.0, round(20 * np.log10(.999 / 2.09), 1)))
        a, b = ((lambda y: y[int(4 * R):int(7.8 * R)])(files[k]) for k in ("proper", "loud"))
        self.assertAlmostEqual(mix.loudness(b) - mix.loudness(a), 20 * np.log10(.999 / .95), delta=.15)

    def test_a_file_for_each_sound(self):
        """A track that rekordbox has keeps its sound when the solo is made again with another one. The notes are the same: one MIDI file."""
        at = {"file": "", "bpm": 125.0, "start": 4000.0, "end": 7840.0, "place": "before"}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(make, "played", lambda s, t, sound: [(t[0]["notes"], tone(t[0]["notes"], 5, 4 - make.LEAD / 1000))]), mock.patch.object(mix, "decode", lambda path: record(12)):
            for sound in ("Synth/SY Eiano [LT]", "/x/내 소리.fxp"):
                out = make.mixed(at, self.notes, d, "One 17마디 [솔로 2]", sound)
                self.assertTrue(all(os.path.isfile(out[x]) for x in ("track", "sampler", "midi")))
            self.assertEqual(sorted(os.listdir(d)), sorted(["One 17마디 [솔로 2].mid"] + [f"One 17마디 [솔로 2 {x}]{y}.wav" for x in ("SY Eiano LT", "내 소리") for y in ("", " (샘플러)")]))

    def test_the_drop_is_as_loud_as_it_was(self):
        """A quiet break, and a solo whose last note lands on the drop: the first kick keeps its level, and the solo is as loud as the
        break asks for, not the drop."""
        old = record(12)
        old[:int(7.68 * R)] *= .3                                                # 16 beats of 480 ms: a kick begins there
        notes = self.notes[:15] + [[7680, 8400, 81, 100, 1]]
        new, x = mix.into(old, tone(notes, 5, 3.9), 3.9, notes, 480, drop=7.68)
        kick = lambda y: 20 * np.log10(np.abs(mix.band(y, 20, 120))[int(7.68 * R):int(7.9 * R)].max())
        self.assertAlmostEqual(kick(new), kick(old), delta=.2)
        self.assertAlmostEqual(x["track"], mix.loudness(old[int(3.9 * R):int(7.68 * R)]), delta=.11)
        self.assertAlmostEqual(x["both"], mix.loudness(old[int(3.9 * R):int(8.9 * R)]), delta=1.0)

    @unittest.skipUnless(shutil.which("ffprobe"), "ffmpeg가 필요함")
    def test_one_channel(self):
        import wave
        with tempfile.TemporaryDirectory() as d:
            x = record(1)
            with wave.open(f"{d}/a.wav", "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(R); w.writeframes(np.round(x[:, 0] * 32767).astype("<i2").tobytes())
            self.assertLess(np.abs(mix.decode(f"{d}/a.wav") - x).max(), 1e-4)

    def test_slope(self):
        s = mix.slope(4 * R, [(1.0, 1.5), (1.6, 2.0), (3.0, 3.2)])
        self.assertEqual((s[0], s[int(1.2 * R)], s[int(1.55 * R)], s[int(2.6 * R)], s[int(3.1 * R)]), (0, 1, 1, 0, 1))
        self.assertEqual(mix.slope(R, [(0.0, .5)])[10], 1)                       # from the very beginning
        self.assertTrue(((s >= 0) & (s <= 1)).all())

    def test_limit(self):
        t = np.arange(2 * R) / R
        x = np.stack([.5 * np.sin(2 * np.pi * 200 * t)] * 2, 1); x[R:R + 2000] *= 3
        y = mix.limit(x)
        self.assertLessEqual(np.abs(y).max(), mix.TOP + 1e-9)
        self.assertTrue(np.allclose(y[:R - 1000], x[:R - 1000]))
        self.assertIs(mix.limit(x * .3)[0, 0].dtype, x.dtype)

    @unittest.skipUnless(shutil.which("ffprobe"), "ffmpeg가 필요함")
    def test_file(self):
        with tempfile.TemporaryDirectory() as d:
            x = record(1)
            mix.write(f"{d}/a.wav", x)
            y = mix.decode(f"{d}/a.wav")
            self.assertEqual(len(y), len(x))
            self.assertLess(np.abs(y - x).max(), 1e-4)
            self.assertEqual(os.listdir(d), ["a.wav"])

    def test_dynamics(self):
        s = mix.dynamics([(0, 100, 60, 40), (500, 600, 62, 100), (500, 600, 65, 70)], .4)
        self.assertEqual([x[1] for x in s], ["MasterVol"] * 3)
        self.assertEqual((s[0][0], s[0][2]), (0, s[1][2]))
        self.assertAlmostEqual(60 * np.log10(s[2][2] / s[1][2]), 60 * .14, places=5)
        self.assertEqual(mix.dynamics([], .4), [])


@unittest.skipUnless(np, "numpy가 필요함")
class SceneTest(unittest.TestCase):
    def setUp(self):
        self.a = {"file": "x", "bpm": 125.0, "key": "Am", "beats": [100 + 480 * k for k in range(160)], "bars": list(range(0, 160, 4)), "chords": ["Am7", "F", "C", "G"] * 10, "drops": []}

    def test_a_track_that_changes_its_tempo(self):
        """What is made for the place has the tempo of the place, not that of the first beat."""
        a = {**self.a, "beats": [600 * k for k in range(40)] + [24000 + 480 * k for k in range(120)], "bpm": 100.0}
        self.assertEqual(make.scene(a, 30)["bpm"], 125.0)
        self.assertEqual(make.scene(a, 8)["bpm"], 100.0)

    def test_before(self):
        s = make.scene(self.a, 16)
        self.assertEqual((s["start"], s["end"], s["rest"]), (100 + 480 * 32, 100 + 480 * 64, 480))
        self.assertEqual(s["land"], [0, 4, 7, 9])                                 # Am7 on the drop
        self.assertEqual([c[2] for c in s["chords"]], ["Am7", "F", "C", "G"] * 2 + ["Am7"])
        self.assertEqual((s["beats"][0], s["beats"][-1], s["chords"][-1][1]), (s["start"], s["end"] + 1920, s["end"] + 1920))

    def test_on(self):
        s = make.scene(self.a, 16, "on")
        self.assertEqual((s["start"], s["end"]), (100 + 480 * 64, 100 + 480 * 96))

    def test_edges(self):
        self.assertRaises(make.Wrong, make.scene, self.a, 7)
        self.assertRaises(make.Wrong, make.scene, self.a, 33, "on")
        s = make.scene(self.a, 39)                                                # the last bar of the track
        self.assertEqual(s["end"], 100 + 480 * 156)
        self.assertEqual(s["chords"][-1][1], self.a["beats"][-1])

    def test_lifted(self):
        low = [[0, 1, p, 80, 1] for p in (55, 60, 64)]
        self.assertEqual([n[2] for n in make.lifted(low)], [67, 72, 76])
        self.assertEqual([n[2] for n in make.lifted([[0, 1, p, 80, 1] for p in (70, 76, 80)])], [70, 76, 80])

    def test_midi(self):
        try:
            import mido
        except ImportError:
            self.skipTest("mido가 필요함")
        with tempfile.TemporaryDirectory() as d:
            make.midi(f"{d}/a.mid", [[1480, 1720, 72, 90, 1], [1000, 1240, 60, 80, 1]], 1000, 125)
            t, got = 0, []
            for m in mido.MidiFile(f"{d}/a.mid"):
                t += m.time
                if m.type == "note_on" and m.velocity:
                    got.append((round(t * 1000), m.note, m.velocity))
        self.assertEqual(got, [(0, 60, 80), (480, 72, 90)])



@unittest.skipUnless(np, "numpy가 필요함")
class FilesTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)

    def test_two_files_of_one_name(self):
        """The analysis belongs to the one it is as long as. A copy is not another track."""
        long = {}
        for folder, seconds, size in (("a", 200, 10), ("b", 100, 20), ("copy", 100, 20)):
            os.makedirs(f"{self.d}/{folder}")
            with open(f"{self.d}/{folder}/x.wav", "wb") as f:
                f.write(bytes(size))
            long[f"{self.d}/{folder}/x.wav"] = seconds
        with open(f"{self.d}/music.json", "w") as f:
            json.dump([f"{self.d}/{x}" for x in ("a", "b", "copy")], f)
        found = [{"path": "/x.wav", "at": 1, "beats": [(0, 1, 126.0), (99500, 1, 126.0)]}]
        with mock.patch.object(make, "BOX", self.d), mock.patch.object(rekordbox, "tracks", lambda: found), mock.patch.object(rekordbox, "seconds", long.get):
            self.assertEqual(make.library(), [("x (b)", f"{self.d}/b/x.wav", 126.0)])
            os.remove(f"{self.d}/a/x.wav")
            self.assertEqual(make.library(), [("x", f"{self.d}/b/x.wav", 126.0)])

    def test_a_track_that_was_exported_again(self):
        with open(f"{self.d}/plan.json", "w") as f:
            json.dump({"order": [0], "takes": [], "scene": {"file": "x"}, "long": 100.0}, f)
        o = argparse.Namespace(name=f"{self.d}/plan.json", take=1)
        for now, well in ((100.0, True), (100.03, True), (103.84, False), (None, True)):
            with mock.patch.object(rekordbox, "seconds", lambda path: now):
                if well:
                    self.assertEqual(make.plan_of(o)[1], os.path.abspath(self.d))
                else:
                    self.assertRaises(make.Wrong, make.plan_of, o)


if __name__ == "__main__":
    unittest.main()
