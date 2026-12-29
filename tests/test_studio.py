"""The studio page's server with a stand-in for the sound program and for play.sh: no sound, no model, no GPU."""
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp()
os.environ.update(STUDIO_ROOT=TMP, STUDIO_HOST=f"{TMP}/host", STUDIO_PLAY=f"{TMP}/play.sh", GPU_LOCK=f"{TMP}/lock")
sys.path[:0] = [os.path.join(BASE, "scripts", "studio")]
import server  # noqa: E402

HOST = """#!%s
import json, sys
log = open(%r, "a", buffering=1)
print(json.dumps({"event": "keyboards", "names": ["USB"], "chosen": "USB"}), flush=True)
for line in sys.stdin:
    log.write(line)
    x = json.loads(line)
    if "id" in x:
        bad = x["cmd"] == "sound" and "broken" in x["path"]
        if x["cmd"] == "save":
            open(x["path"], "wb").write(b"CcnK")
        print(json.dumps({"id": x["id"], "ok": not bad, "error": "broken"}), flush=True)
"""
PLAY = """#!/bin/bash
echo "$MODEL $BPM $SPLIT" > %s/model; echo "[$*]" > %s/words
[ -f %s/fail ] && { echo "no model"; exit 1; }
trap 'echo ending; exit 0' INT
echo "FL Studio line"; echo "준비 완료. go"
while :; do read -t 1 -r x && echo "marked"; done
"""


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def until(f, seconds=10):
    end = time.time() + seconds
    while time.time() < end:
        if f():
            return True
        time.sleep(0.02)
    return False


class StudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        write(f"{TMP}/host", HOST % (sys.executable, f"{TMP}/host.log"), 0o755)
        write(f"{TMP}/play.sh", PLAY % (TMP, TMP, TMP), 0o755)
        write(f"{TMP}/best.txt", f"{TMP}/best.safetensors\n")
        write(f"{TMP}/studio/artists.json", json.dumps([{"name": "Barry Harris", "songs": 35, "minutes": 161}]))
        cls.studio = server.Studio()
        cls.web = server.Server(("127.0.0.1", 0), server.Handler)
        cls.port = cls.web.server_address[1]
        server.Handler.studio, server.Handler.names = cls.studio, (f"127.0.0.1:{cls.port}",)
        threading.Thread(target=cls.web.serve_forever, daemon=True).start()
        cls.studio.sound()

    @classmethod
    def tearDownClass(cls):
        cls.web.shutdown()
        cls.web.server_close()
        cls.studio.close()
        shutil.rmtree(TMP, ignore_errors=True)

    def ask(self, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        if body is not None:
            headers.setdefault("X-Studio", "1")
        c.request("GET" if body is None else "POST", path, body if body is None or isinstance(body, bytes) else json.dumps(body), headers)
        r = c.getresponse()
        x = json.loads(r.read() or b"{}")
        c.close()
        return r.status, x

    def host_log(self):
        with open(f"{TMP}/host.log") as f:
            return [json.loads(x) for x in f]

    def test_other_sites_are_refused(self):
        self.assertEqual(self.ask("/api/state")[0], 200)
        self.assertEqual(self.ask("/api/state", Host="evil.example")[0], 403)              # a name pointed at this address
        self.assertEqual(self.ask("/api/play", {}, **{"X-Studio": "0"})[0], 403)           # a form or script of another page
        self.assertEqual(self.studio.state, "off")

    def test_sounds_stay_in_their_folders(self):
        write(f"{TMP}/secret.fxp", "x")
        for id in ("mine:../../secret", "mine:/etc/passwd", "other:x", "mine:none", ""):
            self.assertEqual(self.ask("/api/sound/load", {"part": "solo", "id": id})[0], 400, id)
        code, x = self.ask("/api/sound/save", {"part": "solo", "name": "../내 소리/1"})
        self.assertEqual(code, 200)
        self.assertTrue(os.path.isfile(server.Studio.sound_path(self.studio, x["id"])))
        self.assertIn(x["id"], [s["id"] for s in self.ask("/api/sounds")[1]])
        self.assertEqual(self.ask("/api/sound/load", {"part": "solo", "id": x["id"]})[0], 200)
        self.assertEqual(self.ask("/api/sound/save", {"part": "solo", "name": " / "})[0], 400)
        self.assertEqual(self.ask("/api/sound/save", {"part": "solo", "name": "../내 소리/1"})[0], 400)          # it would replace the first

    def test_upload(self):
        with mock.patch.object(self.studio, "look", return_value={"files": []}):
            self.assertEqual(self.ask("/api/upload?name=..%2F..%2Fa.mid", b"MThd....")[0], 200)
            self.assertTrue(os.path.isfile(f"{TMP}/studio/uploads/a.mid"))
            self.assertFalse(os.path.exists(f"{TMP}/a.mid"))
            self.assertEqual(self.ask("/api/upload?name=a.txt", b"MThd....")[0], 400)
            self.assertEqual(self.ask("/api/upload?name=b.mid", b"not a midi file")[0], 400)
            self.assertFalse(os.path.exists(f"{TMP}/studio/uploads/b.mid"))
            self.assertEqual(self.ask("/api/upload?name=a.mid", b"MThd....")[0], 200)
            self.assertEqual(self.ask("/api/upload?name=a.mid", b"MThd other")[0], 400)     # another one of that name
            long = "x" * 80 + "%20left.mid"
            self.assertEqual(self.ask(f"/api/upload?name={long}", b"MThd....")[0], 200)
            self.assertTrue(any(f.endswith("x left.mid") for f in os.listdir(f"{TMP}/studio/uploads")))

    def test_playing(self):
        q = self.studio.pages.add()
        self.assertEqual(self.ask("/api/like", {})[0], 400)                                # nothing is played yet
        for x in ({"model": "none"}, {"model": "", "bpm": 20}, {"model": "", "bpm": "x"}, {"model": "", "split": 5}):
            self.assertEqual(self.ask("/api/play", x)[0], 400, x)
        self.assertEqual(self.ask("/api/play", {"model": "", "bpm": 126.5, "split": 72})[0], 200)
        self.assertEqual(self.ask("/api/play", {"model": ""})[0], 400)                     # not twice
        self.assertTrue(until(lambda: self.studio.state == "on"))
        self.assertEqual(self.ask("/api/like", {}), (200, {"likes": 1}))
        self.assertTrue(until(lambda: "marked" in self.studio.said))
        self.assertNotIn("FL Studio line", self.studio.said)
        self.assertEqual(self.ask("/api/stop", {})[0], 200)
        self.assertTrue(until(lambda: self.studio.state == "off"))
        with open(f"{TMP}/model") as f, open(f"{TMP}/words") as g:
            self.assertEqual((f.read().strip(), g.read().strip()), (f"{TMP}/best.safetensors 126.5 72", f"[web {server.LONGEST}]"))
        live = [x["on"] for x in self.host_log() if x["cmd"] == "live"]
        self.assertEqual(live[-2:], [True, False])
        self.studio.pages.drop(q)
        states = []
        while not q.empty():
            x = q.get()
            if x["event"] == "play":
                states.append(x["state"])
        self.assertEqual(states, ["loading", "on", "off"])
        self.assertEqual(x.get("why", ""), "")                                             # the player ended it

    def test_the_players_sound_is_not_replaced_by_the_first_one(self):
        last = f"{TMP}/studio/last_solo.fxp"
        write(last, "mine")
        ask = self.studio.host.ask

        def slow(**x):                                                                      # Serum refuses the file, or takes too long
            if x["cmd"] == "sound":
                raise server.Wrong("late")
            return ask(**x)
        with mock.patch.object(self.studio.host, "ask", slow):
            self.studio.instrument("solo", "serum", quiet=True)
            self.studio.remember()
        with open(last) as f:
            self.assertEqual(f.read(), "mine")
        self.studio.instrument("solo", "serum", quiet=True)
        self.studio.remember()
        with open(last) as f:
            self.assertEqual(f.read(), "CcnK")
        os.remove(last)

    def test_one_missing_instrument_leaves_the_other(self):
        real = self.studio.instrument

        def some(part, kind, quiet=False):
            if part == "left":
                raise server.Wrong("no file")
            return real(part, kind, quiet)
        with mock.patch.object(self.studio.host, "alive", return_value=False), mock.patch.object(self.studio.host, "start"), mock.patch.object(self.studio, "instrument", some), \
                mock.patch.object(self.studio.host, "send", lambda **x: self.studio.host.p.stdin.write(json.dumps(x) + "\n")):
            self.studio.sound()
        self.assertIn("no file", self.ask("/api/state")[1]["problem"])
        self.studio.problem = ""

    def test_a_performance_that_cannot_begin_says_why(self):
        q = self.studio.pages.add()
        write(f"{TMP}/fail", "")
        try:
            self.assertEqual(self.ask("/api/play", {"model": ""})[0], 200)
            self.assertTrue(until(lambda: self.studio.state == "off"))
        finally:
            os.remove(f"{TMP}/fail")
            self.studio.pages.drop(q)
        time.sleep(0.1)
        last = [x for x in list(q.queue) if x["event"] == "play"][-1]
        self.assertEqual((last["state"], last["why"]), ("off", "no model"))

    def test_an_old_candidate_is_not_offered(self):
        other = f"{TMP}/other.safetensors"
        write(other, "")
        write(f"{TMP}/new.txt", other + "\n")
        self.addCleanup(os.remove, f"{TMP}/new.txt")
        t = os.path.getmtime(f"{TMP}/best.txt")
        for when, there in ((t + 5, True), (t - 5, False)):
            os.utime(f"{TMP}/new.txt", (when, when))
            self.assertEqual("new" in [m["id"] for m in self.ask("/api/state")[1]["models"]], there)

    def test_the_list_says_whether_a_model_kept_its_abilities(self):
        self.assertEqual([server.able(x) for x in (None, "blocks_user 합격 {'화성': 0.93}", "blocks_user 불합격: 선율, 초당 음 {'화성': 0.77}")], ["능력 확인 전", "능력 합격", "능력 미달: 선율, 초당 음"])

    def test_training_rests_during_a_performance(self):
        job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: (job.kill(), job.wait()))
        self.studio.job, self.studio.training = job, {"name": "x", "step": "학습", "part": 0.1}
        try:
            self.ask("/api/play", {"model": ""})
            self.assertTrue(until(lambda: self.studio.state == "on"))
            self.assertEqual(server.running(job.pid)[:1], "T")
            self.ask("/api/stop", {})
            self.assertTrue(until(lambda: self.studio.state == "off"))
            self.assertTrue(until(lambda: server.running(job.pid)[:1] == "S"))
        finally:
            self.studio.job, self.studio.training = None, {}

    def test_keys_held_by_a_page_that_has_gone(self):
        q = self.studio.pages.add()
        self.ask("/api/keys", {"keys": [[1, 50, 60], [1, 53, 60], [0, 53, 0]]})
        self.studio.left_alone()
        self.assertEqual(self.studio.down, {50})                                            # a page is still there
        self.studio.pages.drop(q)
        self.studio.left_alone()
        self.assertEqual(self.studio.down, set())
        self.assertTrue(until(lambda: self.host_log()[-1].get("keys") == [[0, 50, 0], [2, 0, 0]]))

    def test_learning_asks_for_something_to_learn_from(self):
        for body in ({"name": "", "artists": ["Barry Harris"], "files": False}, {"name": "a", "artists": [], "files": False}, {"name": "a", "artists": ["Nobody"], "files": False}):
            self.assertEqual(self.ask("/api/learn", body)[0], 400)
        self.assertIsNone(self.studio.job)

    def test_liked_solos_are_counted(self):
        with mock.patch.object(server, "SESSIONS", f"{TMP}/sessions"):
            self.assertEqual(self.ask("/api/state")[1]["liked"], 0)
            write(f"{TMP}/sessions/a.json", json.dumps({"marks": [100, 200]}))
            write(f"{TMP}/sessions/b.json", "broken")
            self.assertEqual(self.ask("/api/state")[1]["liked"], 2)

    def test_own_solos_are_counted_in_minutes(self):
        keys = [a for t in range(0, 30000, 250) for a in (["on", t, 74, 60], ["off", t + 200, 74, 0])] + [["on", 0, 48, 60], ["off", 30000, 48, 0]]
        with mock.patch.object(server, "SESSIONS", f"{TMP}/solos"):
            self.assertEqual(self.ask("/api/state")[1]["soloed"], 0)
            for name, x in (("a", {"left": keys, "right": [], "split": 72}), ("b", {"left": keys, "right": []}), ("c", {"left": [["on"]], "split": 72}), ("d", {"left": keys, "right": [], "split": 72})):
                write(f"{TMP}/solos/{name}.json", json.dumps(x))
            write(f"{TMP}/solos/e.json", "broken")
            self.assertEqual(self.ask("/api/state")[1]["soloed"], 1.0)

    def test_many_files_are_read_once(self):
        with mock.patch.object(self.studio, "look", mock.Mock(return_value={"files": ["a.mid"], "recordings": []})) as look:
            for name in "ab":
                self.assertEqual(self.studio.upload(f"many {name}.mid", b"MThd" + name.encode(), more=True), self.studio.uploads())
            look.assert_not_called()
            self.assertEqual(self.studio.upload("many c.mid", b"MThdc"), look.return_value)
        for name in "abc":
            os.remove(f"{server.BOX}/uploads/many {name}.mid")

    def test_quitting_lets_an_experiment_go_on(self):
        night = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: (night.kill(), night.wait()))
        code = "import sys, time; sys.path[:0] = [%r]; import server; server.Paused(%d); print('ok', flush=True); time.sleep(60)" % (os.path.join(BASE, "scripts", "studio"), night.pid)
        other = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
        other.stdout.readline()
        self.assertEqual(server.running(night.pid)[:1], "T")
        other.kill()                                                                        # not even time to clean up
        other.wait()
        other.stdout.close()
        self.assertTrue(until(lambda: server.running(night.pid)[:1] == "S"))

    def test_the_gpu_lock_goes_with_its_process(self):
        job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        t = threading.Thread(target=server.hold_gpu, args=(job.pid, "studio"))
        t.start()
        self.assertTrue(until(lambda: (server.read_text(f"{TMP}/lock/owner") or "").startswith(f"pid {job.pid} studio")))
        job.send_signal(signal.SIGKILL)
        job.wait()
        t.join(10)
        self.assertFalse(os.path.exists(f"{TMP}/lock"))


class LessonsTest(unittest.TestCase):
    """What is taught from which choice; no training."""

    def setUp(self):
        import train
        self.t, self.dir = train, tempfile.mkdtemp(dir=TMP)
        self.saved = {}
        song = lambda who, i: {"artist": who, "title": f"{who} {i}", "notes": [[150 * k, 150 * k + 140, 40 + k % 40, 60, int(k % 4 > 0)] for k in range(2000)]}      # noqa: E731
        data = {self.t.ALL: [song(w, i) for w in ("A", "B") for i in range(6)], f"{self.t.p.ROOT}/judge.json": {"harmony": None}, "base": [], f"{self.dir}/liked.json": [song("me", i) for i in range(4)]}
        self.marks = mock.Mock()
        for x in (mock.patch.object(self.t.p, "read", data.get), mock.patch.object(self.t.p, "save", lambda f, x: self.saved.update({os.path.basename(f): x})),
                  mock.patch.object(self.t.p, "in_use", lambda c: (c.current(), "lora", {}, None, "base")), mock.patch.object(self.t.p, "mixed", lambda base, new: (new, 0.3)),
                  mock.patch.object(self.t.p.s, "setting", lambda w: "temp"), mock.patch.object(self.t.s, "liked", self.marks), mock.patch.object(self.t.j, "fits", lambda n, w: True),
                  mock.patch.object(self.t, "tell", lambda **x: None)):
            x.start()
            self.addCleanup(x.stop)

    def lessons(self, artists=(), liked=""):
        self.t.lessons({"name": "x", "folder": self.dir, "artists": list(artists), "files": [], "liked": liked, "minutes": 12, "start": "now"})
        plan = self.saved["plan.json"]
        self.assertFalse(set(plan["train"]) & set(plan["test"]))
        self.assertTrue(plan["trial"] and plan["old"] == "now" and all(x.startswith("own ") for x in plan["train"]))
        return plan

    def test_the_check_scores_the_plays_before_it_reads_them(self):
        """Without <pooled>_score.json the last step fails, and every model made here was said to be unchecked."""
        def go(fails=""):
            ran = []

            def run(a, **k):
                what = next(os.path.basename(x) for x in a if x.endswith((".py", ".sh")))
                ran.append((what, a))
                if what == "many.py":
                    open(os.path.join(self.dir, "check.json"), "w").close()
                return subprocess.CompletedProcess(a, int(what == fails), "blocks_user 합격 {}\n" if what == "able72.py" else None)
            with mock.patch.object(self.t.subprocess, "run", run):
                return self.t.check(self.dir, "w", "1"), ran
        said, ran = go()
        self.assertEqual((said, [x for x, _ in ran]), ("blocks_user 합격 {}", ["many.py", "pool.sh", "able72.py"]))
        pooled = os.path.normpath(os.path.join(self.t.p.ROOT, ran[1][1][2]))                   # pool.sh takes a name below ROOT, without its ending
        self.assertEqual((pooled + ".json", ran[1][1][3]), (os.path.normpath(ran[2][1][-2]), f"{self.dir}/check.json"))
        self.assertEqual((go("pool.sh")[0], len(go("pool.sh")[1]), go("many.py")[0]), (None, 2, None))

    def test_the_players_own_songs_are_learned_beside_a_pianist(self):
        own = [[150 * k, 150 * k + 140, 40 + k % 40, 60, int(k % 4 > 0)] for k in range(1000)]
        for n in range(1, 8):                                                                 # whatever number of the pianist's songs comes before it
            said = []
            with mock.patch.object(self.t, "pick", lambda songs, *x: songs[:n]), mock.patch.object(self.t, "from_files", lambda paths: [("mine", own, ""), ("thin", own[::12], "")]), \
                    mock.patch.object(self.t, "tell", lambda **x: said.append(x.get("warn"))), mock.patch.object(self.t.p, "NEED", 1):
                plan = self.lessons(["A"])
            self.assertTrue(any("mine" in x for x in plan["train"]), n)
            self.assertEqual([x[:4] for x in said if x], ["thin"])                            # and a recording that gives nothing is named

    def test_a_song_is_kept_away_from_training(self):
        plan = self.lessons(["A"])
        self.assertEqual(len({x[:7] for x in plan["train"]}), 2)                            # three songs of five minutes, one of them for the test
        self.marks.assert_not_called()
        self.assertLess(max(sum(not n[4] for n in x["notes"]) for x in self.saved["data.json"]), 60)            # held chords, not the 35 left-hand keys of 21 s as played

    def test_liked_solos(self):
        plan = self.lessons(["A"], "sessions")
        self.assertEqual(sum(x.startswith("own liked") for x in plan["train"]), 4)
        with mock.patch.object(self.t.p, "NEED", 1):
            plan = self.lessons([], "sessions")
        self.assertEqual((len(plan["train"]), plan["test"][0][:9]), (3, "own liked"))

    def test_own_solos(self):
        x = [[150 * k, 150 * k + 140, 40 + k % 40, 60, int(k % 4 > 0)] for k in range(200)]
        with mock.patch.object(self.t.s, "sessions", lambda folder: [(f"s{i}", {}) for i in range(4)]), mock.patch.object(self.t.s, "turns", mock.Mock(return_value=[x])) as turns:
            job = {"name": "x", "folder": self.dir, "artists": ["A"], "files": [], "minutes": 12, "start": "now", "solos": "sessions"}
            self.t.lessons(job)
            self.assertEqual(sum(t.startswith("own solo") for t in self.saved["plan.json"]["train"]), 4)
            self.assertTrue(turns.call_args.kwargs["marked"])                                   # nothing else learns the marked ones
            self.t.lessons({**job, "liked": "sessions"})
            self.assertFalse(turns.call_args.kwargs["marked"])
            with mock.patch.object(self.t.p, "NEED", 1), self.assertRaisesRegex(SystemExit, "짧은 솔로만으로는"):
                self.t.lessons({**job, "artists": []})
        self.assertEqual(self.ask_nothing_but_solos(), 400)

    def ask_nothing_but_solos(self):
        try:
            server.Studio.learn(mock.Mock(lock=threading.Lock(), job=None, dj=mock.Mock(solo_job=lambda: None), uploads=lambda: {}), "x", [], False, use_solos=True)
        except server.Wrong as e:
            return 400 if "짧은 솔로만으로는" in str(e) else str(e)

    def test_too_little(self):
        for artists, need in ((["A"], 10 ** 6), (["Nobody"], 1), ([], 1)):
            with mock.patch.object(self.t.p, "NEED", need), self.assertRaises(SystemExit):
                self.lessons(artists)


@unittest.skipUnless(shutil.which("node"), "node")
class ChordTest(unittest.TestCase):
    """The page's own chord reader."""

    def test_chords(self):
        with open(os.path.join(BASE, "scripts", "studio", "index.html")) as f:
            code = re.search(r"const QUALITY = .*?(?=\nlet pads)", f.read(), re.S)[0]
        want = {"C": "0 4 7", "Am": "9 0 4", "Dm7": "2 5 9 0", "D-7": "2 5 9 0", "G7": "7 11 2 5", "CΔ7": "0 4 7 11", "Cmaj7": "0 4 7 11", "CM7": "0 4 7 11", "Bb7": "10 2 5 8", "B♭7": "10 2 5 8",
                "F#m7b5": "6 9 0 4", "Fø": "5 8 11 3", "Bdim7": "11 2 5 8", "Dm9": "2 5 0 4", "G13": "7 11 5 4", "E7b9": "4 8 2 5", "A7#9": "9 1 7 0", "C6": "0 4 7 9", "D7sus4": "2 7 9 0", "C/E": "4 7 0", "Cm(maj7)": "0 3 7 11",
                "Faug": "5 9 1", "Ab": "8 0 3", "G7alt": "7 11 5 10 3", "G13b9": "7 11 5 8 4", "G13sus": "7 0 5 4", "C∆7": "0 4 7 11", "C△": "0 4 7 11"}
        code += f"\nconsole.log(JSON.stringify({json.dumps(list(want), ensure_ascii=False)}.concat(['H7', 'Cfoo', '7', '']).map(chord)))"
        got = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(got[-4:], [None] * 4)
        for (name, pcs), notes in zip(want.items(), got):
            self.assertEqual({p % 12 for p in notes}, set(map(int, pcs.split())), name)
            self.assertTrue(41 <= notes[0] <= 52 and notes[0] % 12 == int(pcs.split()[0]) and max(notes) - notes[0] <= 21, (name, notes))


if __name__ == "__main__":
    unittest.main()
