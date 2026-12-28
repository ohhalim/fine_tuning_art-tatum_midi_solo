"""The beat of a record that is playing, for live_solo.py: its notes begin on the beat's places. docs/DJ_SOLO.md

Times are real ms on the player's clock. The tempo is known from the track; where its beats lie is told by the player, who strikes one
key with the music, or by something that hears the record.
"""
import cmath
import math

TAP = 21                          # the lowest key of an 88-key keyboard, A0: no left hand needs it
CLICK = 84                        # what sounds when it is struck. The player brings that sound together with the music, so the time every sound
                                  # needs until it is heard is in the taps already


class Beat:
    def __init__(self, bpm, steps=4):
        self.steps, self.taps, self.zero = steps, [], None
        self.tempo(bpm)

    def tempo(self, bpm):
        """Another record: where its beats lie is not known yet."""
        if not 60 <= float(bpm) <= 200:
            raise ValueError(f"빠르기는 60에서 200 사이: {bpm}")
        self.gap, self.taps, self.zero = 60000 / float(bpm), [], None
        self.step = self.gap / self.steps

    def tap(self, t):
        """A key struck with the beat. Several in a row are averaged; one far from the others means the player begins anew."""
        old = [x for x in self.taps if t - x < 8.5 * self.gap][-7:]
        if self.zero is not None and old and abs(self.off(t)) > self.gap / 6:
            old = []
        self.taps = old + [t]
        z = sum(cmath.exp(2j * math.pi * x / self.gap) for x in self.taps)
        self.zero = cmath.phase(z) / 2 / math.pi * self.gap

    def off(self, t):
        """How far t lies from the nearest beat."""
        return (t - self.zero + self.gap / 2) % self.gap - self.gap / 2

    def near(self, t):
        """The nearest place."""
        return self.zero + round((t - self.zero) / self.step) * self.step

    def after(self, t):
        """The first place later than t."""
        return self.zero + math.floor((t - self.zero) / self.step + 1) * self.step
