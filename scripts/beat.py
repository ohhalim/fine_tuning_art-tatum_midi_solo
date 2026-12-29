"""The beat of a record that is playing, for live_solo.py: its notes begin on the beat's places. docs/DJ_SOLO.md

Times are real ms on the player's clock. The tempo is known from the track; where its beats lie is told by the player, who strikes one
key with the music, or by something that hears the record.
"""
import math

TAP = 21                          # the lowest key of an 88-key keyboard, A0: no left hand needs it
CLICK = 84                        # what sounds when it is struck. The player brings that sound together with the music, so the time every sound
                                  # needs until it is heard is in the taps already


HAND, SAID = 15, 0.005            # how far the middle of some taps lies from the beat (ms), and how far a tempo typed in may be from the real one


class Beat:
    def __init__(self, bpm, steps=4):
        self.steps = steps
        self.tempo(bpm)

    def tempo(self, bpm):
        """Another record: where its beats lie is not known yet."""
        if not 60 <= float(bpm) <= 200:
            raise ValueError(f"빠르기는 60에서 200 사이: {bpm}")
        self.odd = None                                    # a tap that lies far from the beat, until a second one agrees with it
        self.said, self.runs, self.zero = 60000 / float(bpm), [], None         # runs: taps struck one after the other, [(beat, time), ...] each
        self.gap, self.step = self.said, self.said / self.steps

    def tap(self, t):
        """A key struck with the beat. The last taps tell where the beat lies; one far from it means the player begins anew. Taps at three
        moments tell the tempo too, if they lie on a line: 126 typed in for 126.1 is 50 ms off after a minute. At two moments it may as well
        be the record that was touched, and then the tempo that was typed in is right."""
        last = self.runs[-1][-1][1] if self.runs else None
        again = last is not None and t - last >= 8.5 * self.gap                      # the player taps again after a while
        if self.zero is not None and abs(self.off(t)) > self.gap / 6:
            if not again:
                self.runs, self.gap = [], self.said
            elif self.odd is None or not abs((t - self.odd) / self.gap - round((t - self.odd) / self.gap)) < 1 / 6 or t - self.odd > 8.5 * self.gap:
                self.odd = t                                                         # one key alone may be a slip: the next one tells
                return
            else:                                                                    # two agree: the beat lies here, and what the runs before say of the tempo stays
                k = round((self.odd - self.zero) / self.gap)
                self.runs = (self.runs + [[(k, self.odd)]])[-3:]
                self.zero, last = self.odd - k * self.gap, self.odd
        self.odd = None
        k = round((t - self.zero) / self.gap) if self.runs else 0
        if self.runs and t - self.runs[-1][-1][1] < 8.5 * self.gap:
            self.runs[-1] = (self.runs[-1] + [(k, t)])[-8:]
        else:
            self.runs = (self.runs + [[(k, t)]])[-3:]
        middle = [[sum(x[i] for x in r) / len(r) for i in (0, 1)] for r in self.runs]
        if len(self.runs) == 3 and len(self.runs[-1]) > 2:
            k0, t0 = (sum(m[i] for m in middle) / 3 for i in (0, 1))
            gap = sum((k - k0) * (x - t0) for k, x in middle) / sum((k - k0) ** 2 for k, _ in middle)
            if max(abs(x - t0 - gap * (k - k0)) for k, x in middle) < HAND and abs(gap / self.said - 1) < SAID:
                self.gap = gap
        k, x = middle[-1]
        first = round(k)                                   # beats are counted from here: numbers stay small, and so does what an error in `gap` does
        self.zero, self.step = x - self.gap * (k - first), self.gap / self.steps
        self.runs = [[(k - first, x) for k, x in r] for r in self.runs]

    def off(self, t):
        """How far t lies from the nearest beat."""
        return (t - self.zero + self.gap / 2) % self.gap - self.gap / 2

    def near(self, t):
        """The nearest place."""
        return self.zero + round((t - self.zero) / self.step) * self.step

    def after(self, t):
        """The first place later than t."""
        return self.zero + math.floor((t - self.zero) / self.step + 1) * self.step
