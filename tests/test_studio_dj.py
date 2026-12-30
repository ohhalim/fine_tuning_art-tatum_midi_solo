"""The studio's page for the drop of a track, with a stand-in for scripts/dj/make.py: no sound, no model, no GPU."""
import http.client
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.parse import quote

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp()
ENV = {"STUDIO_ROOT": TMP, "STUDIO_HOST": f"{TMP}/host", "STUDIO_PLAY": f"{TMP}/play.sh", "GPU_LOCK": f"{TMP}/lock", "DJ_BOX": f"{TMP}/dj", "DJ_MAKE": f"{TMP}/make.py", "STUDIO_OPEN": f"{TMP}/open"}
sys.path[:0] = [os.path.join(BASE, "scripts", "studio"), os.path.join(BASE, "scripts", "dj")]
import dj  # noqa: E402


def own_server():
    """A copy of the server module for this folder: test_studio.py has one for its own."""
    spec = importlib.util.spec_from_file_location("studio_dj_server", os.path.join(BASE, "scripts", "studio", "server.py"))
    m = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, ENV):
        spec.loader.exec_module(m)
    return m


server = own_server()
HOST = """#!%s
import json, sys
for line in sys.stdin:
    x = json.loads(line)
    if "id" in x:
        print(json.dumps({"id": x["id"], "ok": True}), flush=True)
"""
PLAY = """#!/bin/bash
trap 'exit 0' INT
echo "준비 완료."
while :; do read -t 1 -r x; done
"""
MAKE = """import json, os, sys, time
a, box = sys.argv[1:], os.environ["DJ_BOX"]
o = dict(zip(a[2::2], a[3::2]))
say = lambda **x: print(json.dumps(x), flush=True)
with open(box + "/calls", "a") as f:
    f.write(json.dumps([a, os.environ.get("STUDIO_HOST")]) + chr(10))
say(step=a[0], part=0.5)
while os.path.exists(box + "/slow"):
    time.sleep(0.02)
if os.path.exists(box + "/fail"):
    said = open(box + "/fail").read()
    say(error=said, ours=not said.startswith("KeyError")); sys.exit(1)
songs = [box + "/one.mp3", box + "/two.mp3"]
if a[0] == "list":
    say(done=[{"file": f, "name": n, "bpm": 125.0} for f, n in zip(songs, ("One", "Two"))])
elif a[0] == "show":
    say(done={"file": a[1], "length": 60000, "bpm": 125.0, "key": "C", "chords": [], "low": [50.0] * 125, "full": [52.0] * 125, "bars": list(range(0, 125, 4)), "beats": [480.0 * k for k in range(125)], "drops": [{"bar": 17, "score": .5, "ms": 30720.0}]})
elif a[0] == "solo":
    bars, bar = int(o["--bars"]), int(o["--bar"]) - 1
    start, bad = (bar - bars) * 1920.0, {"notes": 2}
    good = {"notes": 3, "rate": 1.0, "inside": 0.5}
    take = lambda x, failed: {"seed": 0, "notes": [[start, start + 100, 60, 60, 1], [start + 500, start + 700, 72, 60, 1]], "numbers": x, "failed": failed}
    folder = o["--out"] + "/One " + str(bar + 1) + "마디"
    os.makedirs(folder)
    scene = {"file": a[1], "bpm": 125.0, "place": o["--place"], "bars": bars, "bar": bar, "start": start, "end": start + bars * 1920.0, "chords": [[start + 1920.0 * k, start + 1920.0 * (k + 1), "C"] for k in range(bars + 1)]}
    json.dump({"name": "One", "model": "", "made": "2026-01-02 03:04", "scene": scene, "takes": [take(bad, ["rate"]), take(good, ["rate", "inside"]), take(good, [])], "order": [2, 1, 0]}, open(folder + "/plan.json", "w"))
    say(done=folder + "/plan.json")
else:
    folder = os.path.dirname(a[1])
    if a[0] == "hear":
        ks = [int(o["--take"])] if o["--take"] != "0" else [1, 2, 3]
        names = ["듣기 %d.wav" % k for k in ks]
    else:
        sound = " " + os.path.basename(o["--sound"])[:-4]
        names = ["One [솔로 " + o["--take"] + x for x in (sound + "].wav", sound + "] (샘플러).wav", "].mid")]
    for n in names:
        open(folder + "/" + n, "wb").write(bytes(range(200)))
    say(done=[] if a[0] == "hear" else {"levels": {"turned": -6.6}})
"""


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def until(f, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        if f():
            return True
        time.sleep(0.02)
    return False


class DeskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = mock.patch.dict(os.environ, ENV)
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(shutil.rmtree, TMP, True)
        write(f"{TMP}/host", HOST % sys.executable, 0o755)
        write(f"{TMP}/play.sh", PLAY, 0o755)
        write(f"{TMP}/open", f'#!/bin/bash\nprintf "%s\\n" "$@" > {TMP}/opened.part; mv {TMP}/opened.part {TMP}/opened\n', 0o755)
        write(f"{TMP}/make.py", MAKE)
        write(f"{TMP}/best.txt", f"{TMP}/best.safetensors\n")
        write(f"{TMP}/studio/sounds/a.fxp", "x")
        for f in ("one", "two"):
            write(f"{TMP}/dj/{f}.mp3", "x")
        cls.studio = server.Studio()
        cls.desk = cls.studio.dj
        cls.web = server.Server(("127.0.0.1", 0), server.Handler)
        cls.port = cls.web.server_address[1]
        server.Handler.studio, server.Handler.names = cls.studio, (f"127.0.0.1:{cls.port}",)
        threading.Thread(target=cls.web.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.web.shutdown()
        cls.web.server_close()
        cls.studio.close()

    def setUp(self):
        self.addCleanup(self.clean)
        self.song = next(x["id"] for x in self.ask("/api/dj/tracks")[1] if x["name"] == "One")

    def clean(self):
        for f in ("slow", "fail", "calls"):
            if os.path.exists(f"{TMP}/dj/{f}"):
                os.remove(f"{TMP}/dj/{f}")
        self.studio.end()
        self.desk.halt()
        self.idle()
        shutil.rmtree(f"{TMP}/dj/out", ignore_errors=True)
        self.desk.known, self.desk.shapes = {}, {}

    def idle(self):
        def done():
            with self.studio.lock:                                                          # between the solos and their sounds nothing is going on either
                return not self.desk.now.get("going")
        self.assertTrue(until(done))

    def raw(self, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        if body is not None:
            headers.setdefault("X-Studio", "1")
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        x = r.read()
        c.close()
        return r, x

    def ask(self, path, body=None, **headers):
        r, x = self.raw(path, body, **headers)
        return r.status, json.loads(x)

    def solo(self, **x):
        return self.ask("/api/dj/solo", {"track": self.song, "bar": 17, "place": "before", "bars": 8, "sound": "mine:a", **x})

    def made(self):
        """The id of a new plan with its sounds."""
        self.assertEqual(self.solo(), (200, {}))
        self.idle()
        return self.desk.now["plan"]

    def calls(self, what):
        with open(f"{TMP}/dj/calls") as f:
            return [a for a, _ in map(json.loads, f) if a[0] == what]

    def test_the_order_without_the_players_lines(self):
        self.assertEqual(self.solo(like=False), (200, {}))
        self.idle()
        a = self.calls("solo")[-1]
        self.assertEqual(a[a.index("--like") + 1], "no")

    def slow(self, what):
        write(f"{TMP}/dj/slow", "")
        self.assertEqual(self.solo()[0] if what == "solo" else self.ask("/api/dj/show", {"track": self.song})[0], 200)
        self.assertTrue(until(lambda: self.desk.now["step"] == what))

    def test_other_sites_are_refused(self):
        r, x = self.raw("/dj")
        self.assertEqual(r.status, 200)
        self.assertIn("드롭", x.decode())
        for path in ("/dj", "/api/dj", "/api/dj/tracks", "/api/dj/sound?plan=x&kind=heard&take=1"):
            self.assertEqual(self.ask(path, Host="evil.example")[0], 403)
        for what in ("show", "solo", "hear", "mix", "stop", "reveal"):
            self.assertEqual(self.ask(f"/api/dj/{what}", {"track": self.song}, **{"X-Studio": "0"})[0], 403)
        self.assertFalse(self.desk.now.get("going"))

    def test_tracks_and_their_shape(self):
        code, x = self.ask("/api/dj/tracks")
        self.assertEqual((code, [(t["name"], t["bpm"], t["made"]) for t in x]), (200, [("One", 125.0, False), ("Two", 125.0, False)]))
        self.ask("/api/dj/tracks?again=1")
        n = len(self.calls("list"))
        self.ask("/api/dj/tracks")
        self.assertEqual(len(self.calls("list")), n)                                        # read once
        self.ask("/api/dj/tracks?again=1")
        self.assertEqual(len(self.calls("list")), n + 1)
        self.assertEqual(self.ask("/api/dj/show", {"track": f"{TMP}/dj/one.mp3"})[0], 400)    # a path of the page's own choice
        self.assertEqual(self.ask("/api/dj/show", {"track": self.song}), (200, {}))
        self.idle()
        shape = self.ask("/api/dj/show", {"track": self.song})[1]["track"]
        self.assertEqual((shape["id"], shape["drops"][0]["bar"], len(shape["low"])), (self.song, 17, 125))
        self.assertNotIn(TMP, json.dumps([x, shape]))                                       # paths stay here
        self.assertEqual(len(self.calls("show")), 1)

    def test_from_solos_to_files(self):
        pages = self.desk.pages.add()
        self.addCleanup(self.desk.pages.drop, pages)
        id = self.made()
        self.assertEqual(id, "One 17마디")
        a, = self.calls("solo")
        self.assertNotIn("--like", a)                                                       # by the player's lines, if there are any
        self.assertFalse(self.ask("/api/dj")[1]["mine"])
        self.assertEqual((a[1], a[2:10], a[a.index("--model") + 1], a[-1]), (f"{TMP}/dj/one.mp3", ["--bar", "17", "--place", "before", "--bars", "8", "--many", "32"], f"{TMP}/best.safetensors", "--json"))
        self.assertEqual(self.calls("hear")[0][2:6], ["--take", "0", "--sound", os.path.realpath(f"{TMP}/studio/sounds/a.fxp")])        # the best ones become sound by themselves
        seen = [(x["what"], x["going"]) for x in list(pages.queue)]
        self.assertEqual([x for k, x in enumerate(seen) if x not in seen[:k]], [("solo", True), ("solo", False), ("hear", True), ("hear", False)])
        x = self.ask("/api/dj/plan?id=" + quote(id))[1]
        self.assertEqual((x["bar"], x["bars"], x["length"], x["before"], len(x["lines"])), (17, 8, 15360.0, 7680.0, 9))
        self.assertEqual([t["why"] for t in x["takes"]], [[], ["음이 너무 적음", "코드와 안 어울리는 음이 많음"], ["음이 거의 없음"]])
        self.assertEqual([(t["take"], t["count"], list(t["files"]), t["sound"]) for t in x["takes"]], [(1, 3, ["heard"], "mine:a"), (2, 3, ["heard"], "mine:a"), (3, 2, ["heard"], "mine:a")])
        self.assertEqual(x["takes"][0]["notes"], [[0, 100, 60], [500, 700, 72]])
        self.assertNotIn(TMP, json.dumps(x))
        for take in (0, 4):
            self.assertEqual(self.ask("/api/dj/mix", {"plan": id, "take": take, "sound": "mine:a"})[0], 400)
        self.assertEqual(self.ask("/api/dj/mix", {"plan": id, "take": 2, "sound": "mine:a"})[0], 200)
        self.idle()
        x = self.ask("/api/dj/plan?id=" + quote(id))[1]
        self.assertEqual((sorted(x["takes"][1]["files"]), x["takes"][1]["mixed"]), (["heard", "midi", "sampler", "track"], "mine:a"))
        self.assertEqual([t["turned"] for t in x["takes"]], [0, -6.6, 0])
        self.assertEqual([t["dense"] for t in x["takes"]], [False] * 3)
        s = self.ask("/api/dj")[1]
        self.assertEqual([(p["id"], p["bar"], p["mixed"], p["track"]) for p in s["plans"]], [(id, 17, True, self.song)])
        self.assertTrue(self.ask("/api/dj/tracks")[1][0]["made"])

    def test_another_sound_leaves_the_track_that_rekordbox_has(self):
        write(f"{TMP}/studio/sounds/b.fxp", "b")
        self.addCleanup(os.remove, f"{TMP}/studio/sounds/b.fxp")
        id = self.made()
        folder = f"{TMP}/dj/out/{id}"
        wavs = lambda: sorted(x for x in os.listdir(folder) if x.endswith("].wav"))
        track = lambda take: os.path.basename(self.desk.made(id, "track", take))
        write(f"{folder}/One [솔로 1].wav", "made before the names had a sound")
        self.assertEqual(track(1), "One [솔로 1].wav")
        for k, sound in enumerate("ab"):
            self.assertEqual(self.ask("/api/dj/mix", {"plan": id, "take": 1, "sound": f"mine:{sound}"})[0], 200)
            self.idle()
            os.utime(f"{folder}/One [솔로 1 {sound}].wav", (time.time() + k + 1,) * 2)
            self.assertEqual(track(1), f"One [솔로 1 {sound}].wav")                           # the page shows the newest
        self.assertEqual(wavs(), ["One [솔로 1 a].wav", "One [솔로 1 b].wav", "One [솔로 1].wav"])
        write(f"{folder}/One [솔로 10 a].wav", "another solo")
        self.assertEqual(track(1), "One [솔로 1 b].wav")
        self.assertEqual(track(10), "One [솔로 10 a].wav")

    def test_a_stop_leaves_no_half_written_track(self):
        id = self.made()
        write(f"{TMP}/dj/slow", "")
        self.assertEqual(self.ask("/api/dj/mix", {"plan": id, "take": 1, "sound": "mine:a"})[0], 200)
        self.assertTrue(until(lambda: self.desk.now["step"] == "mix"))
        write(f"{TMP}/dj/out/{id}/One [솔로 1 a].wav.new", "half")
        self.ask("/api/dj/stop", {})
        self.idle()
        self.assertEqual(self.desk.now["failed"], "멈췄습니다.")
        self.assertEqual([x for x in os.listdir(f"{TMP}/dj/out/{id}") if "솔로" in x], [])

    def test_chords_that_the_user_knows(self):
        self.assertEqual(self.ask("/api/dj/chord", {"keys": [45, 55, 60, 64]}), (200, {"name": "Am7"}))
        self.assertIn("모르는 코드", self.solo(chords="Am7 H")[1]["error"])
        self.assertEqual(self.solo(chords=" am7 F ")[0], 200)
        self.idle()
        a, = self.calls("solo")
        self.assertEqual(a[a.index("--chords") + 1], "am7 F")

    def test_solos_made_again_leave_the_first_ones(self):
        self.assertEqual([self.made(), self.made()], ["One 17마디", "One 17마디 2"])
        self.assertEqual(sorted(os.listdir(f"{TMP}/dj/out")), ["One 17마디", "One 17마디 2"])

    def test_sound_files(self):
        id = self.made()
        url = f"/api/dj/sound?plan={quote(id)}&kind=heard&take=1"
        r, x = self.raw(url)
        self.assertEqual((r.status, x, r.headers["Accept-Ranges"]), (200, bytes(range(200)), "bytes"))
        for ask, want, where in (("bytes=0-", (0, 200), "bytes 0-199/200"), ("bytes=50-59", (50, 60), "bytes 50-59/200"), ("bytes=190-900", (190, 200), "bytes 190-199/200"), ("bytes=-5", (195, 200), "bytes 195-199/200")):
            r, x = self.raw(url, Range=ask)
            self.assertEqual((r.status, x, r.headers["Content-Range"]), (206, bytes(range(*want)), where))
        r, x = self.raw(url, Range="bytes=200-")
        self.assertEqual((r.status, x, r.headers["Content-Range"]), (416, b"", "bytes */200"))
        for ask in ("bytes=5-2", "bytes=1-2,4-5", "lines=1-2", "bytes=-"):
            self.assertIn(self.raw(url, Range=ask)[0].status, (200, 416))

    def test_only_files_that_were_made_here(self):
        id = self.made()
        write(f"{TMP}/dj/out/plan.json", "{}")
        write(f"{TMP}/dj/elsewhere/plan.json", json.dumps({"name": "One"}))
        write(f"{TMP}/dj/elsewhere/듣기 1.wav", "secret")
        os.symlink(f"{TMP}/dj/elsewhere", f"{TMP}/dj/out/link")
        for plan in ("../elsewhere", "", ".", "..", f"{id}/../../elsewhere", "link", f"{TMP}/dj/elsewhere", "none"):
            for ask in (f"/api/dj/sound?plan={quote(plan, safe='')}&kind=heard&take=1", f"/api/dj/plan?id={quote(plan, safe='')}"):
                self.assertEqual(self.ask(ask)[0], 400, ask)
        for more in ("kind=plan&take=1", "kind=heard&take=../1", "kind=heard&take=9", "kind=track&take=1", "take=1"):
            self.assertEqual(self.ask(f"/api/dj/sound?plan={quote(id)}&{more}")[0], 400, more)
        os.remove(f"{TMP}/dj/out/{id}/듣기 1.wav")
        os.symlink(f"{TMP}/dj/elsewhere/듣기 1.wav", f"{TMP}/dj/out/{id}/듣기 1.wav")
        self.assertEqual(self.ask(f"/api/dj/sound?plan={quote(id)}&kind=heard&take=1")[0], 400)
        os.utime(f"{TMP}/dj/out/{id}/듣기 2.wav", (1, 1))                                   # of solos that a later run has replaced
        self.assertEqual(self.ask(f"/api/dj/sound?plan={quote(id)}&kind=heard&take=2")[0], 400)

    def test_finder(self):
        id = self.made()
        self.assertEqual(self.ask("/api/dj/reveal", {"plan": id, "kind": "track", "take": 1})[0], 400)
        self.assertEqual(self.ask("/api/dj/reveal", {"plan": id, "kind": "heard", "take": 1})[0], 200)
        self.assertTrue(until(lambda: os.path.exists(f"{TMP}/opened")))
        with open(f"{TMP}/opened") as f:
            self.assertEqual(f.read().splitlines(), ["-R", os.path.realpath(f"{TMP}/dj/out/{id}/듣기 1.wav")])

    def test_one_thing_at_a_time(self):
        self.slow("show")
        self.assertEqual(self.ask("/api/dj/show", {"track": self.song}), (200, {}))         # the page was opened again meanwhile
        self.assertEqual(self.solo()[0], 400)
        self.assertEqual(self.ask("/api/dj")[1]["job"]["track"], self.song)
        self.assertEqual(self.ask("/api/dj/stop", {})[0], 200)
        self.idle()
        self.assertEqual((self.desk.now["failed"], self.desk.now["stopped"]), ("멈췄습니다.", True))
        self.assertEqual(self.ask("/api/dj/stop", {})[0], 200)                              # nothing to stop

    def test_a_stopped_solo_leaves_nothing(self):
        os.makedirs(f"{TMP}/dj/out/.new/half")
        self.slow("solo")
        self.ask("/api/dj/stop", {})
        self.idle()
        self.assertEqual((os.listdir(f"{TMP}/dj/out"), len(self.ask("/api/dj")[1]["plans"])), ([], 0))
        self.assertTrue(until(lambda: not os.path.exists(f"{TMP}/lock")))

    def test_what_went_wrong(self):
        for said, want in (("드롭 앞에 8마디가 없습니다.", "드롭 앞에 8마디가 없습니다."), ("KeyError: 'x'", "솔로를 만들지 못했습니다. 다시 해 보세요.")):
            write(f"{TMP}/dj/fail", said)
            self.assertEqual(self.solo()[0], 200)
            self.idle()
            self.assertEqual((self.desk.now["failed"], self.desk.now["stopped"]), (want, False))
        with open(f"{TMP}/dj/error.txt") as f:
            self.assertIn("KeyError", f.read())
        for x in ({"place": "under"}, {"bars": 9}, {"sound": "mine:none"}, {"model": "none"}, {"track": "none"}, {"bar": "x"}):
            self.assertEqual(self.solo(**x)[0], 400, x)

    def test_not_beside_a_performance_or_a_training(self):
        self.studio.state = "on"
        try:
            self.assertIn("연주", self.solo()[1]["error"])
        finally:
            self.studio.state = "off"
        job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: (job.kill(), job.wait()))
        with mock.patch.object(self.studio, "job", job):
            self.assertIn("학습", self.solo()[1]["error"])
        self.slow("solo")
        self.assertIn("디제잉", self.ask("/api/learn", {"name": "a", "artists": [], "files": False, "liked": True})[1]["error"])
        self.assertIsNone(self.studio.job)

    def test_an_experiment_waits_for_the_solos(self):
        night = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.addCleanup(lambda: (night.kill(), night.wait(), shutil.rmtree(f"{TMP}/lock", ignore_errors=True)))
        self.assertTrue(until(lambda: not os.path.exists(f"{TMP}/lock")))
        write(f"{TMP}/lock/owner", f"pid {night.pid} night 01-02 03:04:05\n")
        self.slow("show")
        self.assertNotEqual(server.running(night.pid)[:1], "T")                             # looking at a track needs no GPU
        os.remove(f"{TMP}/dj/slow")
        self.idle()
        self.slow("solo")
        self.assertEqual(server.running(night.pid)[:1], "T")
        os.remove(f"{TMP}/dj/slow")
        self.idle()
        self.assertNotEqual(server.running(night.pid)[:1], "T")

    def test_solos_rest_during_a_performance(self):
        self.slow("solo")
        p = self.desk.job
        self.assertTrue(until(lambda: (server.read_text(f"{TMP}/lock/owner") or "").startswith(f"pid {p.pid} studio")))
        self.assertEqual(self.ask("/api/play", {"model": ""})[0], 200)
        self.assertTrue(until(lambda: self.studio.state == "on"))
        self.assertEqual((server.running(p.pid)[:1], self.desk.now["paused"]), ("T", True))
        self.ask("/api/stop", {})
        self.assertTrue(until(lambda: server.running(p.pid)[:1] == "S"))
        self.assertTrue(until(lambda: not self.desk.now["paused"]))
        os.remove(f"{TMP}/dj/slow")
        self.idle()
        self.assertEqual((self.desk.now["what"], self.desk.now["failed"]), ("hear", ""))

    def test_a_track_that_has_gone(self):
        id = self.made()
        os.rename(f"{TMP}/dj/one.mp3", f"{TMP}/dj/away.mp3")
        try:
            self.assertIn("원래 곡", self.ask("/api/dj/hear", {"plan": id, "sound": "mine:a"})[1]["error"])
        finally:
            os.rename(f"{TMP}/dj/away.mp3", f"{TMP}/dj/one.mp3")
        self.desk.songs = {"other": {"file": "other", "name": "Other", "bpm": 1.0}}      # made by hand from a file that rekordbox does not know
        self.addCleanup(self.desk.songs.clear)
        self.assertEqual(self.ask("/api/dj/show", {"track": self.song}), (200, {}))


class WordsTest(unittest.TestCase):
    def test_every_limit_has_its_words(self):
        import choose
        self.assertEqual(set(dj.SAYS), set(choose.LIMITS))

    @unittest.skipUnless(shutil.which("node"), "node")
    def test_scripts_can_be_read(self):
        for name in ("dj.html", "index.html"):
            with open(os.path.join(BASE, "scripts", "studio", name), encoding="utf-8") as f:
                code = re.search(r"<script>(.*)</script>", f.read(), re.S)[1]
            r = subprocess.run(["node", "--check", "-"], input=code, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
