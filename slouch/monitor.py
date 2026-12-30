"""Scores posture frame by frame from two angles. No calibration, camera or model needed.

Both angles are the same at any distance, picture size or body size:
  lower back  the bend at L1 between sacrum and C7; tilting the camera or leaning doesn't change it
  head        the C7-to-ear line from vertical
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import measures, scoring, tracks
from .pose import IDS

BODY = ("ear", "shoulder", "hip")


@dataclass
class State:
    points: dict                 # name -> (x, y), smoothed; NaN if not usable
    low_back: Optional[float]    # degrees
    head: Optional[float]        # degrees
    alignment: Optional[float]   # 0-100, None if you cannot be measured
    problem: str                 # what pulls the score down, or why there is none
    movement: float              # 0-100
    minutes_still: float
    low_s: float                 # how long alignment has been low
    slouching: bool


class Facing:
    """Which way you face, by majority over the last seconds, so single frames can't flip it."""

    def __init__(self, seconds=2.0):
        self._seconds, self._votes, self.forward = seconds, deque(), None

    def update(self, t, vote):
        self._votes.append((t, vote))
        while t - self._votes[0][0] > self._seconds:
            self._votes.popleft()
        mean = np.mean([v for _, v in self._votes])
        if self.forward is None or mean * self.forward < -0.5:
            self.forward = vote
        return self.forward


class Monitor:
    def __init__(self, config):
        self._score, self._smoothing = config["score"], config["smoothing"]
        self._min_confidence = config["pose"]["min_confidence"]
        self._fixed = {"left": -1, "right": 1}.get(config["pose"]["facing"])
        self._facing, self._forward = Facing(), None
        self._slouch = scoring.SlouchTimer(
            **{k: self._score[k] for k in ("slouch_below", "slouch_after_s", "recover_s", "away_s")}
        )
        self._movement = scoring.MovementTracker(**config["movement"], away_s=self._score["away_s"])

    def _find_facing(self, t, keypoints, scores):
        if self._fixed:
            return self._fixed
        ears = [IDS["left_ear"], IDS["right_ear"]]
        if min(scores[IDS["nose"]], scores[ears].max()) < self._min_confidence:
            return self._facing.forward
        return self._facing.update(t, 1 if keypoints[IDS["nose"], 0] > keypoints[ears, 0].mean() else -1)

    def _side_on(self, keypoints, torso):
        width = abs(keypoints[IDS["left_shoulder"], 0] - keypoints[IDS["right_shoulder"], 0])
        return width <= self._score["max_turn"] * torso

    def _align(self, points, forward):
        """(lower-back angle, head angle, score, what is wrong)"""
        low_back = float(measures.bend(points["sacrum"], points["L1"], points["C7"], forward))
        head = float(measures.lean(points["C7"], points["ear"], forward))
        if np.isnan(low_back + head):
            return None, None, None, "can't see your ear and back clearly"
        s = self._score
        parts = {
            "lower back is curled": scoring.ramp(low_back, s["low_back_full"], s["low_back_zero"]),
            "head is far forward": scoring.ramp(head, s["head_full"], s["head_zero"]),
        }
        worst = min(parts, key=parts.get)
        return low_back, head, parts[worst], worst if parts[worst] < s["slouch_below"] else ""

    def update(self, t, pose, size):
        """pose = (keypoints, confidences) or None if nobody was found; size = (width, height)."""
        points = {name: np.full(2, np.nan) for name in tracks.point_ids("left")}
        result, body, torso = (None, None, None, "nobody in view"), None, 1.0
        forward = self._find_facing(t, *pose) if pose is not None else None
        if pose is not None and forward is None:
            result = (None, None, None, "can't see your face from the side")
        elif forward:
            keypoints, scores = pose
            ids = tracks.point_ids(tracks.near_side(forward))
            if forward != self._forward:
                self._forward = forward
                self._smoothers = {name: tracks.Smoother(**self._smoothing) for name in ids}
            ok = tracks.usable(keypoints, scores, self._min_confidence, *size)
            points |= {n: self._smoothers[n](t, keypoints[i]) for n, i in ids.items() if ok[i]}
            torso = float(measures.distance(keypoints[ids["shoulder"]], keypoints[ids["hip"]]))
            if self._side_on(keypoints, torso):
                result = self._align(points, forward)
            else:
                result = (None, None, None, "not side-on: the camera must see you from the side")
            body = np.array([points[n] for n in BODY])
            body = None if np.isnan(body).any() else body
        low_back, head, alignment, problem = result
        self._slouch.update(t, alignment)
        self._movement.update(t, body, torso)
        return State(points, low_back, head, alignment, problem, self._movement.score(t),
                     self._movement.minutes_since(t), self._slouch.low_s, self._slouch.slouching)
