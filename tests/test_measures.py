import numpy as np
import pytest

from slouch import measures as m

LEFT, RIGHT = -1, 1


@pytest.mark.parametrize("upper, forward, expected", [
    ((0, -10), RIGHT, 0),      # straight up: y points down in pictures
    ((10, -10), RIGHT, 45),
    ((10, -10), LEFT, -45),    # same line is a backward lean when facing left
    ((-10, -10), LEFT, 45),
    ((10, 0), RIGHT, 90),
])
def test_lean(upper, forward, expected):
    assert m.lean((0, 0), upper, forward) == pytest.approx(expected)


def test_bend_is_zero_on_a_straight_line_at_any_lean():
    assert m.bend((0, 0), (5, -10), (10, -20), RIGHT) == pytest.approx(0)


@pytest.mark.parametrize("forward", [LEFT, RIGHT])
def test_rounded_back_is_positive_whichever_way_you_face(forward):
    t8, t3, c7 = (0, 0), (0, -10), (forward * 10, -20)
    assert m.bend(t8, t3, c7, forward) == pytest.approx(45)


def test_hollow_back_is_negative():
    assert m.bend((0, 0), (0, -10), (-10, -20), RIGHT) == pytest.approx(-45)


def test_bend_wraps_around():
    assert -180 <= m.bend((0, 0), (-1, 10), (0, 0), RIGHT) < 180


def _points(**changes):
    points = dict(hip=(0, 0), shoulder=(0, -100), ear=(0, -150), C7=(-10, -110), T3=(-15, -90), T8=(-15, -60),
                  L1=(-12, -40), sacrum=(-5, 0))
    return {k: np.array([v, v], float) for k, v in (points | changes).items()}


def test_compute_keeps_forward_and_backward_lean_apart():
    ahead = m.compute(_points(shoulder=(100, -100)), RIGHT)
    behind = m.compute(_points(shoulder=(-100, -100)), RIGHT)
    assert ahead["trunk_forward"] == pytest.approx([45, 45]) and ahead["trunk_backward"] == pytest.approx([0, 0])
    assert behind["trunk_forward"] == pytest.approx([0, 0]) and behind["trunk_backward"] == pytest.approx([45, 45])


def test_compute_does_not_depend_on_facing_when_mirrored():
    points = _points(ear=(30, -150), shoulder=(12, -100))
    mirrored = {k: v * [-1, 1] for k, v in points.items()}
    a, b = m.compute(points, RIGHT), m.compute(mirrored, LEFT)
    for name in a:
        assert a[name] == pytest.approx(b[name])


def test_missing_point_only_affects_measures_that_need_it():
    points = _points()
    points["ear"][0] = np.nan
    values = m.compute(points, RIGHT)
    assert np.isnan(values["head_c7"]).tolist() == [True, False]
    assert np.isfinite(values["trunk"]).all()


def test_measures_relative_to_upright():
    upright = m.compute(_points(), RIGHT)
    upright["torso_px"][1] = np.nan  # gaps in the upright clip are ignored
    same = m.relative_to_upright(m.compute(_points(), RIGHT), upright)
    assert [same[k][0] for k in ("torso_ratio", "head_height", "head_level", "trunk_change")] == pytest.approx([1, 1, 0, 0])
    low = m.relative_to_upright(m.compute(_points(ear=(0, -120)), RIGHT), upright)
    assert low["head_height"] == pytest.approx([0.8, 0.8])     # 120 instead of 150 px above the hip
    assert low["head_level"] == pytest.approx([-0.3, -0.3])    # 30 px lower, torso 100 px


def test_trunk_change_counts_leaning_either_way():
    upright = m.compute(_points(), RIGHT)
    for x in (100, -100):
        leaning = m.compute(_points(shoulder=(x, -100)), RIGHT)
        assert m.relative_to_upright(leaning, upright)["trunk_change"] == pytest.approx([45, 45])


def test_lower_back_bend_is_positive_when_slumped():
    values = m.compute(_points(sacrum=(0, 0), L1=(-40, -40), C7=(-40, -110)), RIGHT)
    assert values["low_back"] == pytest.approx([45, 45])


def test_overlap():
    a = np.linspace(0, 1, 1000)
    assert m.overlap(a, a) == pytest.approx(1)
    assert m.overlap(a, a + 5) == 0
    assert m.overlap(a, a + 0.5) == pytest.approx(0.5, abs=0.05)
    assert np.isnan(m.overlap(a, [np.nan]))


def test_cutoff_error():
    a = np.linspace(0, 1, 1000)
    assert m.cutoff_error(a, a + 5) == m.cutoff_error(a + 5, a) == 0
    assert m.cutoff_error(a, a) == pytest.approx(0.5)
    assert m.cutoff_error(a, a + 0.5) == pytest.approx(0.25, abs=0.01)
    assert np.isnan(m.cutoff_error(a, [np.nan]))


def test_cutoff_error_is_not_fooled_by_different_spreads():
    steady, varied = np.linspace(0.99, 1.01, 1000), np.linspace(0, 2, 1000)
    assert m.overlap(steady, varied) < 0.1
    assert m.cutoff_error(steady, varied) > 0.2
