"""Posture angles from 2D points. Pure numpy: no camera, model or video code.

Points are (..., 2) pixel arrays with y pointing down. `forward` is +1 if the person
faces the right of the picture and -1 if they face left. Angles are in degrees and
positive means forward.
"""

from typing import NamedTuple, Optional

import numpy as np


class Measure(NamedTuple):
    label: str
    unit: str
    needs: tuple
    slouch_sign: Optional[int]  # expected change when slouching; None if it could go either way
    axis: str = "degrees, forward is positive"
    chosen_later: bool = False  # picked by looking at a recording, so that recording flatters it


MEASURES = {
    "head_c7": Measure("Head forward (C7 to ear)", "°", ("C7", "ear"), 1),
    "head_shoulder": Measure("Head forward (shoulder to ear)", "°", ("shoulder", "ear"), 1),
    "rounding": Measure("Upper-back rounding (bend at T3)", "°", ("C7", "T3", "T8"), 1),
    "upper_trunk": Measure("Upper-trunk lean (T8 to C7)", "°", ("T8", "C7"), 1),
    "trunk": Measure("Trunk lean (hip to shoulder)", "°", ("hip", "shoulder"), None),
    "torso_ratio": Measure("Torso ratio", "", ("hip", "shoulder"), -1, "1 = upright average"),
    "head_height": Measure("Head height above hip", "", ("ear", "hip"), -1, "1 = upright average", True),
    "head_level": Measure("Head level in the picture", "", ("ear",), -1, "torso lengths, 0 = upright average", True),
    "ear_hip": Measure("Ear-to-hip distance", "", ("ear", "hip"), -1, "1 = upright average", True),
    "trunk_change": Measure("Trunk lean change, either way", "°", ("hip", "shoulder"), 1, "degrees away from upright average", True),
    "low_back": Measure("Lower-back bend (at L1)", "°", ("sacrum", "L1", "C7"), 1, "degrees, forward is positive", True),
}
NEEDED = tuple(dict.fromkeys(point for m in MEASURES.values() for point in m.needs))


def lean(lower, upper, forward):
    """Angle of the line lower -> upper from vertical; positive is forward."""
    d = np.asarray(upper, float) - np.asarray(lower, float)
    return np.degrees(np.arctan2(forward * d[..., 0], -d[..., 1]))


def bend(lower, middle, upper, forward):
    """How far the line turns forward at `middle`. Positive when the back is rounded."""
    turn = lean(middle, upper, forward) - lean(lower, middle, forward)
    return (turn + 180) % 360 - 180


def distance(a, b):
    return np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=-1)


def compute(points, forward):
    """Every measure for points = {name: (N, 2)}. Missing (NaN) points give NaN.

    Values in pixels only mean something after relative_to_upright().
    """
    trunk = lean(points["hip"], points["shoulder"], forward)
    return {
        "head_c7": lean(points["C7"], points["ear"], forward),
        "head_shoulder": lean(points["shoulder"], points["ear"], forward),
        "rounding": bend(points["T8"], points["T3"], points["C7"], forward),
        "upper_trunk": lean(points["T8"], points["C7"], forward),
        "trunk": trunk,
        "trunk_forward": np.maximum(trunk, 0),
        "trunk_backward": np.maximum(-trunk, 0),
        "low_back": bend(points["sacrum"], points["L1"], points["C7"], forward),
        "torso_px": distance(points["hip"], points["shoulder"]),
        "ear_hip_px": distance(points["hip"], points["ear"]),
        "head_height_px": points["hip"][..., 1] - points["ear"][..., 1],
        "ear_y_px": points["ear"][..., 1],
    }


def relative_to_upright(values, upright):
    """The measures that compare compute() results with their average while upright.

    head_height divides by the upright height, so it needs the hip but not a fixed camera
    height. head_level needs only the ear, but any camera or chair change shifts it.
    """
    average = {name: np.nanmean(upright[name]) for name in ("torso_px", "ear_hip_px", "head_height_px", "ear_y_px", "trunk")}
    return {
        "torso_ratio": values["torso_px"] / average["torso_px"],
        "ear_hip": values["ear_hip_px"] / average["ear_hip_px"],
        "head_height": values["head_height_px"] / average["head_height_px"],
        "head_level": (average["ear_y_px"] - values["ear_y_px"]) / average["torso_px"],
        "trunk_change": np.abs(values["trunk"] - average["trunk"]),
    }


def overlap(a, b, bins=40):
    """Shared area of two distributions: 0 = fully separate, 1 = identical."""
    a, b = (np.asarray(v, float)[np.isfinite(v)] for v in (a, b))
    if len(a) == 0 or len(b) == 0:
        return np.nan
    low, high = min(a.min(), b.min()), max(a.max(), b.max())
    if low == high:
        return 1.0
    edges = np.linspace(low, high, bins + 1)
    share = [np.histogram(v, edges)[0] / len(v) for v in (a, b)]
    return float(np.minimum(*share).sum())


def cutoff_error(a, b):
    """Share of frames that the best single cutoff puts on the wrong side: 0 to 0.5.

    Unlike overlap, this is not fooled when one clip is steady and the other varies
    widely around the same average.
    """
    a, b = (np.sort(np.asarray(v, float)[np.isfinite(v)]) for v in (a, b))
    if len(a) == 0 or len(b) == 0:
        return np.nan
    cuts = np.concatenate([a, b])
    below_a = np.searchsorted(a, cuts, side="right") / len(a)
    below_b = np.searchsorted(b, cuts, side="right") / len(b)
    return float((1 - np.abs(below_a - below_b).max()) / 2)
