"""Turns posture over time into scores. Plain Python and numpy: no camera, model or window."""

from collections import deque

import numpy as np


def ramp(value, full, zero):
    """100 at `full`, 0 at `zero`, a straight line in between. Works in either direction."""
    return float(np.clip((value - zero) / (full - zero), 0, 1) * 100)


class SlouchTimer:
    """Slouching = the alignment score stays low for long enough.

    Short rises, such as reaching for a cup, neither reset the timer nor count as slouching.
    """

    def __init__(self, slouch_below, slouch_after_s, recover_s, away_s):
        self._below, self._after, self._recover, self._away = slouch_below, slouch_after_s, recover_s, away_s
        self._last = None
        self._reset()

    def _reset(self):
        self.low_s, self._good_s = 0.0, 0.0

    @property
    def slouching(self):
        return self.low_s >= self._after

    def update(self, t, score):
        """score is None while you cannot be measured; that time is not counted."""
        if score is None:
            if self._last is not None and t - self._last > self._away:
                self._reset()
            return
        step = 0 if self._last is None else t - self._last
        if step > self._away:
            self._reset()
        if step > 1:  # a gap in the picture says nothing about posture
            step = 0
        self._last = t
        if score < self._below:
            self.low_s += step
            self._good_s = 0.0
        else:
            self._good_s += step
            if self._good_s >= self._recover:
                self._reset()


class MovementTracker:
    """Remembers when you last settled into a clearly different position, or left the chair."""

    def __init__(self, full_min, zero_min, change, hold_s, away_s):
        self._full, self._zero, self._change = full_min, zero_min, change
        self._hold, self._away = hold_s, away_s
        self._window = deque()
        self._reference = self._last_seen = self._changed = None

    def update(self, t, position, scale=1.0):
        """position = (points, 2) array, or None if you cannot be measured. scale = torso length."""
        if self._changed is None:
            self._changed = t
        if position is None:
            return
        if self._last_seen is not None and t - self._last_seen > self._away:
            self._window.clear()
            self._reference, self._changed = None, t
        self._last_seen = t
        self._window.append((t, position))
        if t - self._window[0][0] < self._hold:
            return
        while t - self._window[0][0] > self._hold:
            self._window.popleft()
        settled = np.median([p for _, p in self._window], axis=0)
        if self._reference is None:
            self._reference = settled
        elif np.linalg.norm(settled - self._reference, axis=1).max() > self._change * scale:
            self._reference, self._changed = settled, t

    def minutes_since(self, t):
        return 0.0 if self._changed is None else (t - self._changed) / 60

    def score(self, t):
        return ramp(self.minutes_since(t), self._full, self._zero)
