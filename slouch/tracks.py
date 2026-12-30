"""Turns raw keypoints over time into clean tracks: facing, near side, confidence, smoothing."""

import numpy as np
from OneEuroFilter import OneEuroFilter

from .pose import IDS, SPINE


def facing(keypoints, scores, min_confidence):
    """+1 if the person faces the right of the picture, -1 for left (median nose vs ears)."""
    ears = [IDS["left_ear"], IDS["right_ear"]]
    offset = keypoints[:, IDS["nose"], 0] - keypoints[:, ears, 0].mean(axis=1)
    ok = (scores[:, IDS["nose"]] >= min_confidence) & (scores[:, ears].max(axis=1) >= min_confidence)
    if not ok.any():
        raise ValueError("Your face was never clearly visible, so I can't tell which way you face. "
                         "Are you in the picture? `python -m slouch check --watch` shows what the camera sees.")
    return 1 if np.median(offset[ok]) > 0 else -1


def near_side(forward):
    """Someone facing the left of the picture shows the camera their left side."""
    return "right" if forward > 0 else "left"


def point_ids(side):
    """Name -> keypoint ID for the points we use, all from one side of the body."""
    ids = {part: IDS[f"{side}_{part}"] for part in ("ear", "shoulder", "hip")}
    return ids | {name: IDS[name] for name in SPINE}


def usable(keypoints, scores, min_confidence, width, height):
    """Confident and inside the picture. The model also guesses points beyond the edge."""
    x, y = keypoints[..., 0], keypoints[..., 1]
    return (scores >= min_confidence) & (x >= 0) & (x < width) & (y >= 0) & (y < height)


class Smoother:
    """One Euro filter for one point. It only looks backwards, so clips and live video match."""

    def __init__(self, min_cutoff_hz=1.0, beta=0.0, reset_after_gap_s=0.5):
        self._settings = dict(freq=30, mincutoff=min_cutoff_hz, beta=beta)
        self._max_gap = reset_after_gap_s
        self._last = None

    def __call__(self, t, xy):
        if self._last is None or t - self._last > self._max_gap:
            self._filters = [OneEuroFilter(**self._settings) for _ in "xy"]
            self._start = t - 1  # the filter treats a timestamp of 0 as missing
        self._last = t
        return np.array([f(float(v), t - self._start) for f, v in zip(self._filters, xy)])


def smooth(t, xy, ok, **settings):
    """Smooths one point's (N, 2) track. Unusable frames come out as NaN."""
    out, smoother = np.full((len(t), 2), np.nan), Smoother(**settings)
    for i in np.flatnonzero(ok):
        out[i] = smoother(t[i], xy[i])
    return out
