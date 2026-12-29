import contextlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from unittest import mock

import mido

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")]
import own_playing as o
import personalize as p
import two_hand as h

REAL = "/Users/ohhalim/git_box/two_hand/data.json"


def track(notes, beat=480, name=None, channel=0, tempo=(), pedal=(), raw=None):
    """A track from [on, off, pitch, velocity] and (tick, value) lists, all in ticks."""
    ev = [(t, 1, mido.MetaMessage("set_tempo", tempo=v)) for t, v in tempo]
    ev += [(t, 2, mido.Message("control_change", channel=channel, control=64, value=v)) for t, v in pedal]
    for a, b, p, v in notes:
        ev += [(a, 3, mido.Message("note_on", channel=channel, note=p, velocity=v)), (b, 0, mido.Message("note_off", channel=channel, note=p))]
    out, last = mido.MidiTrack(), 0
    if name is not None:
        out.append(mido.MetaMessage("track_name", name=name if raw is None else name.encode(raw).decode("latin-1")))
    for t, _, m in sorted(ev, key=lambda e: (e[0], e[1])):
        out.append(m.copy(time=t - last))
        last = t
    return out


def write(path, *tracks, beat=480):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    m = mido.MidiFile(ticks_per_beat=beat)
    m.tracks.extend(tracks)
    if not any(x.type == "set_tempo" for t in tracks for x in t):
        m.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000)]))
    m.save(path)
    return path


def play(seed=0, seconds=120, low=False, start=0.0, step=None, velocity=None, every=None):
    """Made-up hand in ticks at 120 a minute and 480 a beat (960 a second): chords every second or a line of six notes a second."""
    rng, out, t = random.Random(seed), [], int(start * 960)
    gap = every or (960 if low else 160)
    while t < seconds * 960:
        at = max(0, t + rng.randrange(-60, 61)) if step is None else round(t / step) * step
        for p in ([rng.randrange(40, 48), rng.randrange(50, 56)] if low else [rng.randrange(65, 85)]):
            out.append([at, at + gap * 2 // 3, p, velocity or rng.randrange(40, 100)])
        t += gap
    return out


class OwnPlayingTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d, self.out = os.path.realpath(t.name), os.path.join(os.path.realpath(t.name), "out", "own.json")

    def take(self, name="take1", seed=0, left=None, right=None, **kw):
        return write(f"{self.d}/midi/{name}.mid", track(left or play(seed, low=True), name="LH", **kw), track(right or play(seed + 100), name="RH", channel=1))

    def read(self, *paths, fails=False):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            if fails:
                with self.assertRaises(SystemExit) as e:
                    o.read(*(paths or (f"{self.d}/midi",)), self.out)
                self.assertNotIn(e.exception.code, (0, None))
                return out.getvalue() + str(e.exception.code)
            o.read(*(paths or (f"{self.d}/midi",)), self.out)
        return out.getvalue()

    def json(self):
        with open(self.out) as f:
            return json.load(f)

    def items(self):
        return self.json()["train"] + self.json()["test"]

    # ---------- which hand

    def test_track_names_decide_even_against_the_pitch(self):
        low, high = play(1, low=True), play(2)
        for a, b in (("Left Hand", "Right Hand"), ("piano LH", "Bright Piano"), ("왼손", "오른손")):
            write(f"{self.d}/midi/a.mid", track(high, name=a, raw="utf-8"), track(low, name=b, raw="cp949"))
            text = self.read()
            self.assertIn("트랙 이름으로 구분", text)
            self.assertIn("두 손이 바뀌었는지 확인", text)
            notes = self.items()[0]["notes"]
            self.assertEqual({n[2] for n in notes if n[4] == 0}, {n[2] for n in high})
            self.assertEqual(notes, sorted(notes, key=lambda n: n[0]))

    def test_without_names_the_lower_track_is_the_left_hand(self):
        low, high = play(1, low=True), play(2)
        for names in ((None, None), ("Bright Piano", "Leftover"), ("left", "left")):
            write(f"{self.d}/midi/a.mid", track(high, name=names[0]), track(low, name=names[1]))
            self.assertIn("평균 음높이로 구분", self.read())
            self.assertEqual(sum(n[4] == 0 for n in self.items()[0]["notes"]), len(low))

    def test_names_with_the_hand_anywhere_are_a_pair(self):
        for i, (a, b) in enumerate((("왼손1", "오른손1"), ("left take1", "right take1"), ("take1_L", "take1_R"), ("take1_left (1)", "take1_right (1)"))):
            d = f"{self.d}/pair{i}"
            write(f"{d}/{a}.mid", track(play(1, low=True)))
            write(f"{d}/{b}.mid", track(play(2)))
            with contextlib.redirect_stdout(io.StringIO()):
                o.read(d, self.out)
            self.assertEqual(sorted((x["hands"], sum(n[4] == 0 for n in x["notes"])) for x in self.items()), [("files", len(play(1, low=True)))], a)

    def test_another_track_beside_two_hands_on_one_is_refused(self):
        both = sorted(play(1, low=True) + play(2))
        for other in ([[t, t + 60, 36, 90] for t in range(0, 120 * 960, 480)], [[t, t + 60, 76, 90] for t in range(0, 120 * 960, 480)]):              # a kick, a click
            write(f"{self.d}/midi/a.mid", track(both, name="Piano"), track(other, name="Other"))
            self.assertIn("피아노 트랙만 남겨", self.read(fails=True))

    def test_a_file_without_a_tempo_says_so(self):
        m = mido.MidiFile(ticks_per_beat=480)
        m.tracks.extend([track(play(1, low=True), name="LH"), track(play(2), name="RH", channel=1)])
        os.makedirs(f"{self.d}/midi")
        m.save(f"{self.d}/midi/a.mid")
        self.assertIn("파일에 빠르기가 없어", self.read())
        self.take("a")
        self.assertIn("빠르기: 1분에 120박 - 정상", self.read())

    def test_one_long_recording_is_enough(self):
        self.take("whole", left=play(1, 1800, low=True), right=play(2, 1800))
        text, x = self.read(), self.json()
        self.assertIn("6개로 나눔", text)
        self.assertEqual((len(x["train"]), len(x["test"])), (5, 1))
        self.assertEqual(sum(len(r["notes"]) for r in self.items()), len(play(1, 1800, low=True)) + len(play(2, 1800)))
        again = self.read() and self.json()
        self.assertEqual([r["title"] for r in again["test"]], [r["title"] for r in x["test"]])           # read again, it falls apart in the same places

    def test_a_long_recording_is_cut_where_it_rests(self):
        notes = [[t, t + 100, 60, 60, 1] for t in range(0, 900000, 250) if not 310000 <= t < 318000]
        a, b, c = o.cut_long(notes)
        self.assertEqual((b[0][0], a + b + c), (318000, notes))
        self.assertEqual(o.cut_long(notes[:2000]), [notes[:2000]])

    def test_the_longest_is_not_kept_for_testing(self):
        for i in range(12):                                                                       # nine minutes and two of one: the choice lies with the notes
            shutil.rmtree(f"{self.d}/midi", ignore_errors=True)
            self.take("long", left=play(3 * i, 540, low=True), right=play(3 * i + 100, 540))
            for k in (1, 2):
                self.take(f"short{k}", left=play(3 * i + k, 60, low=True), right=play(3 * i + 100 + k, 60))
            os.path.exists(self.out) and os.remove(self.out)
            self.read()
            self.assertIn("own long", [r["title"] for r in self.json()["train"]])

    def test_two_channels_of_one_track(self):
        both = track(play(1, low=True))
        t = mido.merge_tracks([both, track(play(2), channel=1)])
        write(f"{self.d}/midi/a.mid", t)
        self.assertIn("트랙 1 채널 1을 왼손으로", self.read())

    def test_three_tracks_are_refused_by_name(self):
        write(f"{self.d}/midi/a.mid", *(track(play(i), name=n) for i, n in enumerate(("Piano", "Bass", "Click"))))
        text = self.read(fails=True)
        for x in ("3개", "Piano", "Bass", "Click"):
            self.assertIn(x, text)
        self.assertFalse(os.path.exists(self.out))

    def test_one_track_is_split_by_code_and_says_so(self):
        write(f"{self.d}/midi/a.mid", track(sorted(play(1, low=True) + play(2)), name="Piano"))
        self.assertIn("코드로 두 손을 나눔", self.read())
        x = self.items()[0]
        self.assertEqual((x["hands"], len(x["notes"])), ("split", len(play(1, low=True)) + len(play(2))))

    def test_file_per_hand(self):
        low, high = play(1, low=True), play(2)
        for a, b in (("t_left", "t_right"), ("t-LH", "t-RH"), ("t 왼손", "t 오른손"), (unicodedata.normalize("NFD", "t_왼손"), unicodedata.normalize("NFD", "t_오른손"))):
            shutil.rmtree(f"{self.d}/midi", ignore_errors=True)
            write(f"{self.d}/midi/{a}.mid", track(low))
            write(f"{self.d}/midi/{b}.mid", track([[a // 5, b // 5, *n] for a, b, *n in high]), beat=96)      # resolutions may differ
            self.assertIn("파일 이름으로 구분", self.read())
            (x,) = self.items()
            self.assertEqual(x["title"], "own t")
            self.assertEqual([sum(n[4] == k for n in x["notes"]) for k in (0, 1)], [len(low), len(high)])
            self.assertLess(abs(max(n[0] for n in x["notes"] if n[4]) - high[-1][0] / 0.96), 6)

    def test_file_per_hand_needs_both_and_one_hand_in_each(self):
        write(f"{self.d}/midi/t_left.mid", track(play(1, low=True)))
        self.assertIn("오른손 파일이 없음", self.read(fails=True))
        write(f"{self.d}/midi/t_right.mid", track(play(1, low=True), name="A"), track(play(2), name="B"))
        self.assertIn("한 손만 남겨", self.read(fails=True))
        write(f"{self.d}/midi/t_right.mid", track([]))
        self.assertIn("음이 없음", self.read(fails=True))
        write(f"{self.d}/midi/t_right.mid", track(play(2), tempo=[(0, 600000)]))
        self.assertIn("두 파일의 템포가 다름", self.read())

    def test_count_takes_both_hands_as_one(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as text:
            for f in ("take01_left.mid", "take01_right.mid", "take02_left.mid", "take03_left.mid.partial", "take04.mid", "곡_왼손.mid", "곡_오른손.mid"):
                open(os.path.join(d, f), "w").close()
            o.count(d)
        self.assertEqual(text.getvalue(), "3\n")

    def test_same_base_name_with_two_endings_are_two_recordings(self):
        self.take("t", 1)
        os.rename(f"{self.d}/midi/t.mid", f"{self.d}/midi/t.midi")
        self.take("t", 2)
        self.read()
        self.assertEqual(len({x["title"] for x in self.items()}), 2)

    # ---------- times

    def test_tempo_changes(self):
        ms = o.clock([(480, 1000000), (960, 250000)], 480)
        self.assertEqual([ms(t) for t in (0, 240, 480, 720, 960, 1440)], [0, 250, 500, 1000, 1500, 1750])
        self.take(tempo=[(0, 1000000), (9600, 500000)])                                                    # on the first track, holds for both
        want = sorted(round(a / 0.48 if a < 9600 else 20000 + (a - 9600) / 0.96) for a, *_ in play(100))
        got = sorted(n[0] for n in (self.read(), self.items()[0]["notes"])[1] if n[4])
        self.assertLessEqual(max(abs(a - b) for a, b in zip(want, got)), 1)

    def test_pedal_holds_notes_until_its_release_or_the_next_stroke(self):
        notes = [[0, 100, 60, 50], [50, 90, 62, 50], [300, 350, 60, 50], [600, 700, 64, 50], [900, 950, 65, 50]]
        got = o.sounding(notes, [(80, True), (500, False), (920, True)], 1000)
        self.assertEqual([n[1] for n in got], [300, 500, 500, 700, 1000])
        self.assertEqual(o.sounding(notes, [], 1000), notes)

    def test_pedal_belongs_to_its_track_unless_the_track_has_no_notes(self):
        a, b = track([[0, 100, 40, 50]], pedal=[(50, 127), (400, 0)]), track([[0, 100, 70, 50], [900, 950, 70, 50]])
        p = write(f"{self.d}/a.mid", a, b, beat=500)                                                       # one tick is one ms
        self.assertEqual([x["notes"][0][1] for x in o.parts(p)], [400, 100])
        p = write(f"{self.d}/a.mid", track([], pedal=[(50, 127), (400, 0)]), track([[0, 100, 40, 50]]), b, beat=500)
        self.assertEqual([x["notes"][0][1] for x in o.parts(p)], [400, 400])

    def test_notes_are_closed_as_in_the_training_data(self):
        t = mido.MidiTrack([mido.Message(k, note=60, velocity=v, time=d) for k, v, d in
                            (("note_on", 50, 0), ("note_on", 60, 100), ("note_off", 0, 100), ("note_off", 0, 10), ("note_on", 70, 10), ("note_on", 0, 50), ("note_on", 80, 5))])
        (p,) = o.parts(write(f"{self.d}/a.mid", t, beat=500))
        self.assertEqual((p["notes"], p["lost"]), ([[0, 200, 60, 50], [100, 200, 60, 60], [220, 270, 60, 70]], 1))

    # ---------- checks

    def test_good_recording_has_no_warning(self):
        self.take()
        text = self.read()
        self.assertNotIn("주의", text)
        self.assertIn("판정: 사용 가능\n", text)

    def test_quantized_timing(self):
        for step, name in ((120, "1/4박"), (160, "1/3박"), (60, "1/8박"), (80, "1/6박")):                  # 7 notes a beat: every step is hit
            self.take(right=play(5, step=step, every=137))
            text = self.read()
            self.assertIn("양자화를 끄고", text)
            self.assertIn(f"오른손 100%가 {name} 격자", text)
        self.assertLess(o.grid([n[0] for n in play(5)], 480)[0], 0.1)

    @unittest.skipUnless(os.path.exists(REAL), "training data missing")
    def test_real_playing_is_not_called_quantized(self):
        with open(REAL) as f:
            songs = json.load(f)
        for beat in (96, 480):
            worst = max(o.grid([round(n[0] * beat / 500) for n in x["notes"] if n[4] == k], beat)[0] for x in songs for k in (0, 1))
            self.assertLess(worst, o.GRID / 5, beat)

    def test_warnings_leave_the_recording_usable(self):
        cases = {"세기가 거의 일정": {"right": play(3, velocity=100)}, "오른손이 쉬는 시간이 대부분": {"right": play(3, seconds=30)},
                 "시작이 60초 넘게": {"right": play(3, start=70)}, "매우 드묾": {"right": play(3, every=2400)},
                 "분 미만": {"left": play(1, low=True, seconds=30), "right": play(3, seconds=30)}}
        for words, kw in cases.items():
            self.take(**kw)
            text = self.read()
            self.assertIn(words, text)
            self.assertIn("판정: 사용 가능(주의", text)

    def test_refusals(self):
        cases = {"오른손 음이 5개뿐": {"right": play(3)[:5]}, "함께 나오는 곳이 없음": {"left": play(1, low=True, seconds=20), "right": play(3, start=40)},
                 "길이": {"left": play(1, low=True, seconds=5), "right": play(3, seconds=5)}, "대부분 같음": {"right": play(0, low=True)}}
        for words, kw in cases.items():
            self.take(**kw)
            text = self.read(fails=True)
            self.assertIn(words, text)
            self.assertIn("사용할 수 있는 녹음 없음", text)
        write(f"{self.d}/midi/take1.mid", track(play(1, low=True), name="LH"), track([], name="RH"))
        self.assertIn("오른손 음이 없음", self.read(fails=True))                                          # not a left hand to be split by code
        with open(f"{self.d}/midi/take1.mid", "w") as f:
            f.write("no MIDI")
        self.assertIn("읽지 못함", self.read(fails=True))

    def test_a_bad_file_does_not_stop_the_good_ones(self):
        self.take("good")
        with open(f"{self.d}/midi/bad.mid", "w") as f:
            f.write("no MIDI")
        with open(f"{self.d}/midi/._good.mid", "w") as f:                                                  # left by macOS on other disks
            f.write("")
        self.assertIn("녹음 1개 사용, 1개 사용 불가", self.read())

    # ---------- kept for testing

    def test_whole_recordings_are_kept_out(self):
        for n, test in ((1, 0), (2, 0), (3, 1), (7, 1), (12, 2)):
            shutil.rmtree(f"{self.d}/midi", ignore_errors=True)
            shutil.rmtree(f"{self.d}/out", ignore_errors=True)
            for i in range(n):
                self.take(f"take{i}", i)
            text = self.read()
            x = self.json()
            self.assertEqual((len(x["train"]), len(x["test"])), (n - test, test))
            self.assertEqual("이 녹음만으로는 학습 불가" in text, not test)                                  # marked stretches can be tested on instead
            self.assertFalse({y["title"] for y in x["train"]} & {y["title"] for y in x["test"]})

    def test_a_recording_stays_on_its_side(self):
        for i in range(3):
            self.take(f"take{i}", i)
        self.read()
        first, before = self.json(), {}
        for k in ("train", "test"):
            before.update({x["title"]: k for x in first[k]})
        held = first["test"][0]["title"][4:]
        self.read()
        self.assertEqual(self.json(), first)
        os.rename(f"{self.d}/midi/{held}.mid", f"{self.d}/midi/another name.mid")                          # renamed
        for i in range(3, 13):                                                                             # and ten more
            self.take(f"take{i}", i)
        other = next(t for t, k in before.items() if k == "train")[4:]
        self.take(other, int(other[4:]), right=play(100 + int(other[4:]))[:-7])                            # played differently at the end
        self.read()
        now = {x["title"]: k for k in ("train", "test") for x in self.json()[k]}
        self.assertEqual({t: now[t] for t in before}, before)
        self.assertEqual(sum(k == "test" for k in now.values()), 2)
        shutil.rmtree(f"{self.d}/midi")
        self.take("take20", 20)                                                                            # only a new one is read
        self.assertIn("전에 읽었으나 이번에 없는 녹음 13개", self.read())
        self.assertEqual({t: self.json()["sides"][t]["side"] for t in now}, now)

    def test_a_second_folder_with_the_same_names_holds_other_recordings(self):
        for i in (1, 2, 3):
            write(f"{self.d}/a/take0{i}.mid", track(play(i, low=True), name="LH"), track(play(i + 100), name="RH"))
            write(f"{self.d}/b/take0{i}.mid", track(play(i + 10, low=True), name="LH"), track(play(i + 110), name="RH"))
        self.read(f"{self.d}/a")
        self.assertIn("전에 읽었으나 이번에 없는 녹음 3개", self.read(f"{self.d}/b"))
        self.assertNotIn("전에 읽었으나", self.read(f"{self.d}/a", f"{self.d}/b"))
        now = {x["title"]: k for k in ("train", "test") for x in self.json()[k]}
        self.assertEqual(len(now), 6)
        for i in (1, 2, 3):                                                                                # their ends played again
            write(f"{self.d}/b/take0{i}.mid", track(play(i + 10, low=True), name="LH"), track(play(i + 110)[:-7], name="RH"))
        self.read(f"{self.d}/a", f"{self.d}/b")
        self.assertEqual({x["title"]: k for k in ("train", "test") for x in self.json()[k]}, now)

    def test_known_hands_and_enough_music_are_preferred_for_testing(self):
        def notes(r):                                                                                      # every recording has a left hand of its own
            return [[i * 100, i * 100 + 90, 60 + r * (i % 2 == 0), 60, i % 2] for i in range(300 if r in (2, 3) else 3000)]
        for k in range(6):                                                                                 # wherever its id sorts
            recs = [{"name": str(i), "id": f"{(i + k) % 6}", "hands": "split" if i in (0, 1) else "names", "notes": notes(i)} for i in range(6)]
            o.place(recs, {})
            self.assertIn([r["name"] for r in recs if r["side"] == "test"], (["4"], ["5"]))

    def test_takes_over_one_left_hand_stay_together(self):
        def sides():
            return {x["title"][4:]: k for k in ("train", "test") for x in self.json()[k]}
        self.take("a1", 1)
        self.take("a2", 1, right=play(300))                                                                # another solo over the same left hand
        self.take("a3", 1, left=play(1, low=True)[:100], right=play(400, seconds=50))                      # ended earlier
        self.assertIn("다른 왼손 반주로", self.read())                                                      # nothing independent to test on
        self.assertEqual(set(sides().values()), {"train"})
        self.take("b1", 2)
        self.read()
        now = sides()
        self.assertEqual(now, {"a1": "train", "a2": "train", "a3": "train", "b1": "test"})
        self.take("b2", 2, right=play(500))
        self.take("a4", 1, right=play(600))
        self.read()
        self.assertEqual(sides(), {**now, "b2": "test", "a4": "train"})
        shutil.rmtree(f"{self.d}/out")                                                                     # all new at once: groups move whole
        self.read()
        now = sides()
        self.assertEqual(len({now[x] for x in ("a1", "a2", "a3", "a4")}), 1)
        self.assertEqual(now["b1"], now["b2"])
        self.assertEqual(set(now.values()), {"train", "test"})

    def test_a_copy_counts_once(self):
        """The same take exported again as two files, quantized, must not end up on both sides."""
        self.take("a", 1)
        snap = [[[round(x / 60) * 60 for x in n[:2]] + n[2:] for n in part] for part in (play(1, low=True), play(101))]
        write(f"{self.d}/midi/b_left.mid", track(snap[0]))
        write(f"{self.d}/midi/b_right.mid", track(snap[1]))
        write(f"{self.d}/midi/0.mid", track(sorted(play(1, low=True) + play(101))))
        text = self.read()
        self.assertEqual(text.count("한 번만 사용"), 2)
        self.assertEqual([x["title"] for x in self.items()], ["own a"])                                    # the one with known hands

    def test_equal_names_in_two_folders(self):
        for i in (1, 2):
            write(f"{self.d}/midi/{i}/t.mid", track(play(i, low=True), name="LH"), track(play(i + 100), name="RH"))
        self.read()
        a, b = sorted((x["title"] for x in self.items()), key=len)
        self.assertEqual((a, b.startswith("own t ")), ("own t", True))

    def test_a_tune_that_is_held_out_can_still_be_learned(self):
        self.take(h.HELD[1])
        self.read()
        p = f"{self.d}/songs.json"
        with open(p, "w") as f:
            json.dump(self.json()["train"], f)
        (x,) = h.load_songs(p)
        self.assertEqual((x["held"], x["artist"], x["notes"].shape[1]), (False, "me", 5))

    # ---------- where it is written

    def test_nothing_is_written_into_a_repository_or_over_other_files(self):
        p = self.take()
        os.makedirs(f"{self.d}/repo/.git")
        os.makedirs(f"{self.d}/tree/deep")
        with open(f"{self.d}/tree/.git", "w") as f:                                                        # a worktree has a file
            f.write("gitdir: x")
        os.symlink(f"{self.d}/tree/deep", f"{self.d}/link")
        with open(f"{self.d}/data.json", "w") as f:
            f.write("[]")
        for out, words in ((f"{self.d}/repo/a/own.json", "git 저장소"), (f"{self.d}/tree/deep/own.json", "git 저장소"), (f"{self.d}/link/own.json", "git 저장소"),
                           (f"{self.d}/data.json", "덮어쓰지 않음"), (p, ".json 파일")):
            with self.assertRaisesRegex(SystemExit, words):
                o.read(p, out)
        self.assertEqual(open(f"{self.d}/data.json").read(), "[]")
        self.assertFalse(os.path.exists(f"{self.d}/repo/a") or os.listdir(f"{self.d}/tree/deep"))

    def test_exit_codes(self):
        self.take()
        def run(*a):
            return subprocess.run([sys.executable, "-B", o.__file__, *a], capture_output=True, text=True)
        r = run("read", f"{self.d}/midi", self.out)
        self.assertEqual((r.returncode, "사용 가능" in r.stdout), (0, True), r.stderr)
        self.assertEqual(run("hands", self.out).returncode, 0)
        os.makedirs(f"{self.d}/empty")
        for a in ((), ("read", f"{self.d}/empty", self.out), ("read", f"{self.d}/none", self.out), ("read", self.out)):
            self.assertNotEqual(run(*a).returncode, 0, a)

    # ---------- split_hands against the hands that played

    def test_hands_counts_the_notes_split_hands_gives_away(self):
        self.take("a", 1, right=[[a, b, 76 + p % 8, v] for a, b, p, v in play(101)])
        write(f"{self.d}/midi/b.mid", track(sorted(play(5, low=True) + play(6))))
        self.read()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            o.hands(self.out)
        self.assertIn("1개는 정답이 없어 제외", out.getvalue())
        notes = next(x for x in self.items() if x["hands"] == "names")["notes"]
        self.assertEqual(o.compare(notes), [[240, 0], [720, 0]])                                           # far apart: easy
        wrong = [[*n[:4], 1 - n[4]] if n[4] and i % 2 else n for i, n in enumerate(notes)]                 # every other line note said to be left
        got = o.compare(wrong)
        self.assertEqual((got[0][1], got[1][1]), (sum(a != b for a, b in zip(notes, wrong)), 0))

    # ---------- real two-hand music, and the rest of the loop

    @unittest.skipUnless(os.path.exists(REAL), "training data missing")
    def test_round_trip_of_real_rows(self):
        with open(REAL) as f:
            songs = json.load(f)
        for x, beat in ((songs[1], 480), (songs[2], 960)):
            hands = [[[round(n[0] * beat / 500), max(round(n[1] * beat / 500), round(n[0] * beat / 500) + 1), n[2], n[3]] for n in x["notes"] if n[4] == k] for k in (0, 1)]
            p = write(f"{self.d}/midi/r.mid", track(hands[0], name="Left"), track(hands[1], name="Right", channel=1), beat=beat)
            text = self.read(p)
            self.assertNotIn("주의", text)
            key = lambda n: (n[4], n[2], n[0])
            a, b = sorted(x["notes"], key=key), sorted(self.items()[0]["notes"], key=key)
            self.assertEqual(len(a), len(b))
            self.assertEqual([n[2:] for n in a], [n[2:] for n in b])
            self.assertLessEqual(max(abs(p[0] - q[0]) for p, q in zip(a, b)), 1)
            print(f"\n  {x['title']}: {len(a)} notes, onset error at most {max(abs(p[0] - q[0]) for p, q in zip(a, b))} ms, "
                  f"end error at most {max(abs(p[1] - q[1]) for p, q in zip(a, b))} ms", file=sys.stderr)
            os.remove(self.out)

    def test_personalize_takes_the_recordings(self):
        """Both sides stay apart, and every piece of the kept recording has a right hand to measure."""
        c = p.Place(self.d, f"{self.d}/sessions", f"{self.d}/lock", fixed=self.d)
        songs = [{"title": "Tune", "notes": [[i * 120, i * 120 + 100, 60, 60, i % 2] for i in range(9000)]}]
        p.save(c.songs, songs)
        self.out = c.own
        prev = [None]
        with mock.patch.object(p, "in_use", lambda c: ("old", "lora", {"heldout": {"0": {}}}, prev[0], c.songs)):
            with self.assertRaisesRegex(SystemExit, "표시한 구간 부족"):
                p.collect(c)
            for i in range(2):
                self.take(f"take{i}", i, left=play(i, low=True, seconds=300), right=play(i + 100, seconds=300, start=40))
            self.read()
            with self.assertRaisesRegex(SystemExit, "확인용 연주 없음"):
                p.collect(c)
            self.take("take2", 2, left=play(2, low=True, seconds=300), right=play(102, seconds=300, start=40))
            self.read()
            with contextlib.redirect_stdout(io.StringIO()):
                run = p.collect(c)
            plan, data, test = (p.read(f"{run}/{x}.json") for x in ("plan", "data", "test"))
            own = self.json()
            self.assertEqual((set(plan["train"]), set(plan["test"])), tuple({x["title"] for x in own[k]} for k in ("train", "test")))
            self.assertEqual({x["title"] for x in data if x.get("artist") == "me"}, set(plan["train"]))
            self.assertAlmostEqual(plan["share"], p.SHARE, delta=0.06)
            self.assertEqual(test["liked"], [])
            self.assertGreater(len(test["own"]), 5)
            self.assertTrue(all(len(h.to_tokens(x["notes"], x["notes"][0][0])) <= h.MAX_TOK and sum(n[4] for n in x["notes"]) >= 10 for x in test["own"]))
            whole = {tuple(n) for x in own["test"] for n in x["notes"]}
            self.assertLessEqual({tuple(n) for x in test["own"] for n in x["notes"]}, whole)
            prev[0] = plan                                                                                 # nothing new to learn since
            with self.assertRaisesRegex(SystemExit, "지난 개인화 뒤 새 학습 구간 0개"):
                p.collect(c)
            shutil.rmtree(f"{self.d}/midi")                                                                # other recordings under the same names
            for i in range(3):
                self.take(f"take{i}", i + 10, left=play(i + 10, low=True, seconds=300), right=play(i + 110, seconds=300, start=40))
            self.read()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(p.collect(c))


if __name__ == "__main__":
    unittest.main()
