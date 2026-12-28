"""The beat of a record that is playing, for live_solo.py: its notes begin on the beat's places. docs/DJ_SOLO.md

Times are real ms on the player's clock. The tempo is known from the track; where its beats lie is told by the player, who strikes one
key with the music, or by something that hears the record.
"""
import math

TAP = 21                          # the lowest key of an 88-key keyboard, A0: no left hand needs it
CLICK = 84                        # what sounds when it is struck. The player brings that sound together with the music, so the time every sound
                                  # needs until it is heard is in the taps already


HAND, SAID = 15, 0.001            # how far taps lie from the beat (ms), and how far the tempo that was typed in from the real one (a part of it)


class Beat:
    def __init__(self, bpm, steps=4):
        self.steps, self.taps, self.zero = steps, [], None
        self.tempo(bpm)

    def tempo(self, bpm):
        """Another record: where its beats lie is not known yet."""
        if not 60 <= float(bpm) <= 200:
            raise ValueError(f"빠르기는 60에서 200 사이: {bpm}")
        self.said, self.taps, self.zero = 60000 / float(bpm), [], None
        self.gap, self.step = self.said, self.said / self.steps

    def tap(self, t):
        """A key struck with the beat. All are averaged; one far from where the beat was means the player begins anew. A few in a row
        tell only where the beat lies. Some more a minute later tell the tempo too: 126 typed in for 126.1 is 50 ms off by then."""
        if self.zero is not None and abs(self.off(t)) > self.gap / 6:
            self.taps, self.gap = [], self.said
        self.taps = (self.taps + [(self.taps[-1][0] + round((t - self.taps[-1][1]) / self.gap) if self.taps else 0, t)])[-64:]
        k0, t0 = (sum(x[i] for x in self.taps) / len(self.taps) for i in (0, 1))
        sure = (HAND / (SAID * self.said)) ** 2                    # what was typed in counts as much as this spread of taps
        self.gap = (sum((k - k0) * (x - t0) for k, x in self.taps) + self.said * sure) / (sum((k - k0) ** 2 for k, _ in self.taps) + sure)
        self.zero, self.step = t0 - self.gap * k0, self.gap / self.steps

    def off(self, t):
        """How far t lies from the nearest beat."""
        return (t - self.zero + self.gap / 2) % self.gap - self.gap / 2

    def near(self, t):
        """The nearest place."""
        return self.zero + round((t - self.zero) / self.step) * self.step

    def after(self, t):
        """The first place later than t."""
        return self.zero + math.floor((t - self.zero) / self.step + 1) * self.step
