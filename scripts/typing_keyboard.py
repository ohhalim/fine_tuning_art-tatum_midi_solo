#!/usr/bin/env python3
"""Play the runtime from the computer keyboard, no extra packages (#1581).

docs/phase1/TYPING_KEYBOARD_FL.md. Opens a virtual MIDI output (default
``TypingKeyboard``) that the runtime reads with ``--input-port TypingKeyboard``.

Layout (tracker style):

  chords   Z S X D C V G B H N J M    = C3 C#3 D3 D#3 E3 F3 F#3 G3 G#3 A3 A#3 B3
  melody   Q 2 W 3 E R 5 T 6 Y 7 U I 9 O 0 P  = C4 ... E5

A terminal sees key presses but not releases, so:
  * chord keys pressed within ``--chord-gap`` seconds of each other form one
    chord, held until the next chord or Space (all chord notes stay below 60,
    the runtime's default --chord-split, so --live-chords can read them);
  * melody keys play a note of ``--melody-length`` seconds.
  [ / ] shift the melody octave, Space releases the chord, Esc or Ctrl-C quits.

``--window`` (macOS; live_solo.py starts it for ``play.sh sound keys``) opens a window
instead. It sees releases too and knows a key by its place, so the Hangul input source
does not matter, and it needs no permission because only its own window is read. See WINDOW.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import select
import sys
import termios
import time
import tty

CHORD_KEYS = "zsxdcvgbhnjm"
MELODY_KEYS = "q2w3er5t6y7ui9o0p"
CHORD_BASE = 48
MELODY_BASE = 60

WINDOW = """\
  윗줄이 자판, 아랫줄이 음. C3부터 G4까지
     2   3       5   6   7       9   0       =
     C#  D#      F#  G#  A#      C#  D#      F#
   Q   W   E   R   T   Y   U   I   O   P   [   ]
   C   D   E   F   G   A   B   C   D   E   F   G

  C2부터 B2까지
     S   D       G   H   J
     C#  D#      F#  G#  A#
   Z   X   C   V   B   N   M
   C   D   E   F   G   A   B

  스페이스: 페달(누른 동안 소리가 이어짐)
  Enter: 방금 솔로가 마음에 듦    Esc: 끝내기

  짧은 확인음이 난 뒤부터 치세요. 넷을 함께 누르는 예:
  X R Y I (Dm7) → B R Y U (G7) → Z E T U (Cmaj7)
"""
# macOS key codes of ZSXDCVGBHNJM, then of Q2W3ER5T6Y7UI9O0P[=]
PLACES = {code: 36 + i for i, code in enumerate((6, 1, 7, 2, 8, 9, 5, 11, 4, 45, 38, 46,
                                                 12, 19, 13, 20, 14, 15, 23, 17, 22, 16, 26, 32, 34, 25, 31, 29, 35, 33, 24, 30))}
SPACE, RETURN, ESC = 49, 36, 53


class TypingKeyboard:
    """Key presses -> (time, message type, pitch) events, clock supplied by the caller."""

    def __init__(self, *, chord_gap: float = 0.15, melody_length: float = 0.25,
                 velocity: int = 80) -> None:
        self.chord_gap = chord_gap
        self.melody_length = melody_length
        self.velocity = velocity
        self.melody_shift = 0
        self.chord: list[int] = []
        self._last_chord_key = None
        self._pending_off: list[tuple[float, int]] = []      # (due, pitch)

    def press(self, key: str, now: float) -> list[tuple[str, int]]:
        key = key.lower()
        out: list[tuple[str, int]] = []
        if key in CHORD_KEYS:
            pitch = CHORD_BASE + CHORD_KEYS.index(key)
            new_gesture = self._last_chord_key is None or now - self._last_chord_key > self.chord_gap
            self._last_chord_key = now
            if new_gesture:
                out += [("note_off", p) for p in self.chord]
                self.chord = []
            if pitch not in self.chord:
                self.chord.append(pitch)
                out.append(("note_on", pitch))
        elif key in MELODY_KEYS:
            pitch = MELODY_BASE + self.melody_shift + MELODY_KEYS.index(key)
            if 0 <= pitch <= 127:
                # A repeat of a still-sounding note restarts it.
                if any(p == pitch for _, p in self._pending_off):
                    self._pending_off = [(d, p) for d, p in self._pending_off if p != pitch]
                    out.append(("note_off", pitch))
                out.append(("note_on", pitch))
                self._pending_off.append((now + self.melody_length, pitch))
        elif key == " ":
            out += [("note_off", p) for p in self.chord]
            self.chord = []
            self._last_chord_key = None
        elif key == "[":
            self.melody_shift = max(-24, self.melody_shift - 12)
        elif key == "]":
            self.melody_shift = min(24, self.melody_shift + 12)
        return out

    def due(self, now: float) -> list[tuple[str, int]]:
        ready = [p for d, p in self._pending_off if d <= now]
        self._pending_off = [(d, p) for d, p in self._pending_off if d > now]
        return [("note_off", p) for p in ready]

    def release_all(self) -> list[tuple[str, int]]:
        out = [("note_off", p) for p in self.chord] + [("note_off", p) for _, p in self._pending_off]
        self.chord, self._pending_off = [], []
        return out


class Held:
    """Keys of the window, by their place -> MIDI messages. A key that is held repeats itself; only its first press counts."""

    def __init__(self, send, velocity=80):
        self.send, self.velocity, self.down = send, velocity, set()

    def key(self, code, goes_down):
        if (code not in PLACES and code != SPACE) or goes_down == (code in self.down):
            return
        (self.down.add if goes_down else self.down.discard)(code)
        if code == SPACE:
            self.send("control_change", control=64, value=127 * goes_down)
        else:
            self.send("note_on" if goes_down else "note_off", note=PLACES[code], velocity=self.velocity * goes_down)

    def release_all(self):
        for code in list(self.down):
            self.key(code, False)


def window(held):
    """Shows WINDOW and plays until Esc, until it is closed, or until the program that started it is gone. A line is printed for
    every Enter. The events are taken here and not given to the window, so no input method gets to see them."""
    P, parent = ctypes.c_void_p, os.getppid()
    objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
    ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    objc.objc_getClass.restype = objc.sel_registerName.restype = P
    yes, whole = ctypes.c_bool, ctypes.c_ulong

    class Rect(ctypes.Structure):
        _fields_ = [(k, ctypes.c_double) for k in "xywh"]

    def call(to, name, *args, gives=P):
        """An Objective-C message; every argument that is not an object comes as a ctypes value."""
        to = objc.objc_getClass(to.encode()) if isinstance(to, str) else to
        kinds = [P if a is None or isinstance(a, int) else type(a) for a in args]
        return ctypes.CFUNCTYPE(gives, P, P, *kinds)(("objc_msgSend", objc))(to, objc.sel_registerName(name.encode()), *args)

    def text(x):
        return call("NSString", "stringWithUTF8String:", ctypes.c_char_p(x.encode()))
    pool = call("NSAutoreleasePool", "new")
    app, mode = call("NSApplication", "sharedApplication"), call(text("kCFRunLoopDefaultMode"), "retain")
    call(app, "setActivationPolicy:", whole(0))
    call(app, "finishLaunching")
    win = call(call("NSWindow", "alloc"), "initWithContentRect:styleMask:backing:defer:", Rect(0, 0, 500, 330), whole(3), whole(2), yes(False))
    call(win, "setReleasedWhenClosed:", yes(False))
    label = call("NSTextField", "labelWithString:", text(WINDOW))
    call(label, "setFont:", call("NSFont", "fontWithName:size:", text("Menlo"), ctypes.c_double(13)))
    call(label, "setFrame:", Rect(10, 5, 480, 315))
    call(call(win, "contentView"), "addSubview:", label)
    call(win, "setLevel:", ctypes.c_long(3))                   # above the terminal, also when macOS does not bring it to the front
    call(win, "center")
    call(win, "makeKeyAndOrderFront:", None)
    call(app, "activateIgnoringOtherApps:", yes(True))
    active = None
    while call(win, "isVisible", gives=yes) and os.getppid() == parent:
        call(pool, "drain")
        pool = call("NSAutoreleasePool", "new")
        e = call(app, "nextEventMatchingMask:untilDate:inMode:dequeue:", whole(2 ** 64 - 1),
                 call("NSDate", "dateWithTimeIntervalSinceNow:", ctypes.c_double(0.1)), mode, yes(True))
        kind = call(e, "type", gives=whole) if e else 0
        if kind in (10, 11):                                   # a key goes down, up
            code, command = call(e, "keyCode", gives=ctypes.c_ushort), call(e, "modifierFlags", gives=whole) & 1 << 20
            if kind == 10 and (code == ESC or (command and code in (12, 13))):           # also Cmd+Q and Cmd+W
                break
            if kind == 10 and code == RETURN and not call(e, "isARepeat", gives=yes):
                print(flush=True)
            if not (kind == 10 and command):
                held.key(code, kind == 10)
        elif e:
            call(app, "sendEvent:", e)
        if active != (active := call(app, "isActive", gives=yes)):
            call(win, "setTitle:", text("맥 자판 - 지금 치면 소리가 납니다" if active else "맥 자판 - 치려면 이 창을 클릭하세요"))
        if not active:                                         # releases go to another window from now on
            held.release_all()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port-name", default="TypingKeyboard")
    ap.add_argument("--chord-gap", type=float, default=0.15)
    ap.add_argument("--melody-length", type=float, default=0.25)
    ap.add_argument("--velocity", type=int, default=80)
    ap.add_argument("--window", action="store_true")
    args = ap.parse_args(argv)
    import mido

    kb = TypingKeyboard(chord_gap=args.chord_gap, melody_length=args.melody_length, velocity=args.velocity)
    if args.window:
        with mido.open_output(args.port_name, virtual=True) as port:
            print("ready", flush=True)
            held = Held(lambda kind, **x: port.send(mido.Message(kind, **x)), args.velocity)
            try:
                window(held)
            finally:
                held.release_all()
        return 0
    if not sys.stdin.isatty():
        ap.error("run this in a terminal (it reads single key presses)")
    with mido.open_output(args.port_name, virtual=True) as port:
        def send(events):
            for kind, pitch in events:
                port.send(mido.Message(kind, note=pitch, velocity=args.velocity if kind == "note_on" else 0))

        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            # Announce only now: keys typed before cbreak are flushed by the switch.
            print(f"virtual MIDI output '{args.port_name}' open. chords: Z-row (C3-B3), melody: Q-row (C4-). "
                  "Space releases the chord, [ ] octave, Esc quits.", flush=True)
            while True:
                ready, _, _ = select.select([sys.stdin], [], [], 0.01)
                now = time.monotonic()
                send(kb.due(now))
                if ready:
                    ch = sys.stdin.read(1)
                    if ch in ("\x1b", "\x03"):
                        break
                    send(kb.press(ch, now))
        except KeyboardInterrupt:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            send(kb.release_all())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
