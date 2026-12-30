import copy

import numpy as np
import pytest

from slouch import config as settings
from slouch.live import status
from slouch.monitor import Facing, Monitor
from slouch.pose import IDS

CONFIG = settings.load(settings.ROOT / "config.example.toml")
SIZE = (960, 720)
HIP = np.array([500.0, 420.0])


def person(low_back=0.0, head=0.0, turn=0.0, scale=1.0, mirrored=False, width=10):
    """Someone facing left with exactly these angles. turn tips the whole body forward."""
    step = lambda length, degrees: length * np.array([-np.sin(np.radians(degrees)), -np.cos(np.radians(degrees))])
    points = {"sacrum": HIP, "L1": HIP + step(80, turn)}
    points["C7"] = points["L1"] + step(150, turn + low_back)
    points["ear"] = points["C7"] + step(70, turn + head)
    points["shoulder"], points["hip"] = points["C7"] + [0, 25], HIP + [0, 5]
    keypoints, scores = np.tile(HIP, (37, 1)), np.ones(37)
    for name in ("sacrum", "L1", "C7"):
        keypoints[IDS[name]] = points[name]
    for name in ("ear", "shoulder", "hip"):
        for side in ("left", "right"):
            keypoints[IDS[f"{side}_{name}"]] = points[name]
    keypoints[IDS["right_shoulder"]] += [width, 0]
    keypoints[IDS["nose"]] = points["ear"] + step(40, turn + 90)
    keypoints = HIP + (keypoints - HIP) * scale
    if mirrored:
        keypoints[:, 0] = SIZE[0] - keypoints[:, 0]
    return keypoints, scores


def run(monitor, pose, start=0, stop=5):
    for t in np.arange(start, stop, 0.1):
        state = monitor.update(t, pose, SIZE)
    return state


def score(**pose):
    return run(Monitor(CONFIG), person(**pose))


def test_straight_back_scores_full():
    state = score()
    assert state.alignment == 100 and state.problem == ""


def test_curled_lower_back():
    state = score(low_back=18)
    assert state.low_back == pytest.approx(18) and state.alignment == pytest.approx(100 / 3)
    assert state.problem == "lower back is curled"


def test_head_forward():
    state = score(head=35)
    assert state.head == pytest.approx(35) and state.alignment < 60
    assert state.problem == "head is far forward"


def test_the_worse_angle_decides():
    assert score(low_back=18, head=12).alignment == score(low_back=18).alignment


@pytest.mark.parametrize("change", [dict(scale=0.4), dict(scale=1.05), dict(mirrored=True), dict(turn=-30), dict(turn=10)])
def test_distance_direction_and_leaning_do_not_change_the_back_angle(change):
    assert score(low_back=18, **change).low_back == pytest.approx(18, abs=1e-6)


@pytest.mark.parametrize("turn", [-35, -20, 10])
def test_reclining_or_leaning_with_a_straight_back_is_fine(turn):
    assert score(turn=turn).alignment == 100


def test_slouching_after_two_minutes_then_recovering():
    monitor = Monitor(CONFIG)
    assert not run(monitor, person(low_back=20), 0, 119).slouching
    assert run(monitor, person(low_back=20), 119, 122).slouching
    assert not run(monitor, person(), 122, 130).slouching


def test_no_score_from_the_front():
    state = score(width=200)
    assert state.alignment is None and "side" in state.problem


def test_no_score_without_a_person_or_with_a_hidden_back():
    assert Monitor(CONFIG).update(0, None, SIZE).problem == "nobody in view"
    keypoints, scores = person()
    scores[IDS["L1"]] = 0.1
    assert run(Monitor(CONFIG), (keypoints, scores)).alignment is None


def test_one_odd_frame_does_not_flip_the_direction_but_turning_around_does():
    facing = Facing()
    for i in range(40):
        facing.update(i * 0.05, -1)
    assert facing.update(2.0, 1) == -1
    for i in range(41, 90):
        facing.update(i * 0.05, 1)
    assert facing.forward == 1


def test_status_never_calls_a_low_score_good():
    first = Monitor(CONFIG).update(0, person(low_back=20), SIZE)
    assert status(first, CONFIG["score"])[0].startswith("lower back is curled")
    assert status(score(), CONFIG["score"])[0] == "good"


def test_config_numbers_are_used():
    config = copy.deepcopy(CONFIG)
    config["score"]["low_back_zero"] = 28
    assert run(Monitor(config), person(low_back=18)).alignment == pytest.approx(50)
