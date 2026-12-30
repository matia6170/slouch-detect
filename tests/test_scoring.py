import numpy as np
import pytest

from slouch.scoring import MovementTracker, SlouchTimer, ramp


@pytest.mark.parametrize("value, points", [(1.1, 100), (1.0, 100), (0.96, 50), (0.92, 0), (0.5, 0)])
def test_ramp_down(value, points):
    assert ramp(value, full=1.0, zero=0.92) == pytest.approx(points)


def test_ramp_works_upwards_too():
    assert [ramp(m, full=20, zero=60) for m in (5, 20, 40, 60, 90)] == pytest.approx([100, 100, 50, 0, 0])


def timer():
    return SlouchTimer(slouch_below=60, slouch_after_s=120, recover_s=5, away_s=30)


def feed(timer, start, stop, score, step=0.1):
    for t in np.arange(start, stop, step):
        timer.update(t, score)


def test_slouching_needs_two_minutes():
    s = timer()
    feed(s, 0, 119, 30)
    assert not s.slouching
    feed(s, 119, 121, 30)
    assert s.slouching


def test_exactly_sixty_is_not_low():
    s = timer()
    feed(s, 0, 300, 60)
    assert s.low_s == 0


def test_a_short_rise_does_not_reset_but_is_not_counted():
    s = timer()
    feed(s, 0, 100, 30)
    feed(s, 100, 103, 90)
    assert s.low_s == pytest.approx(100, abs=0.5)
    feed(s, 103, 125, 30)
    assert s.slouching


def test_sitting_up_clears_it():
    s = timer()
    feed(s, 0, 130, 30)
    feed(s, 130, 134, 90)
    assert s.slouching
    feed(s, 134, 136, 90)
    assert not s.slouching and s.low_s == 0


def test_time_out_of_sight_is_not_counted_and_leaving_resets():
    s = timer()
    feed(s, 0, 100, 30)
    feed(s, 100, 120, None)
    feed(s, 120, 121, 30)
    assert s.low_s == pytest.approx(101, abs=0.5)
    feed(s, 121, 155, None)
    assert s.low_s == 0


POSE = np.array([[0, 0], [0, 0.5], [0, 1.5]])


def mover():
    return MovementTracker(full_min=20, zero_min=60, change=0.15, hold_s=5, away_s=30)


def sit(tracker, start, stop, pose, step=1.0):
    for t in np.arange(start, stop, step):
        tracker.update(t, pose)


def test_movement_score_falls_while_sitting_still():
    m = mover()
    sit(m, 0, 3601, POSE)
    assert [m.score(t * 60) for t in (10, 20, 40, 60)] == pytest.approx([100, 100, 50, 0])


def test_a_new_position_restores_the_score():
    m = mover()
    sit(m, 0, 3000, POSE)
    sit(m, 3000, 3020, POSE + [0.3, 0])
    assert m.score(3020) == 100 and m.minutes_since(3020) < 0.4


def test_fidgeting_and_brief_moves_do_not_count():
    m = mover()
    sit(m, 0, 3000, POSE)
    sit(m, 3000, 3002, POSE + [0.5, 0])
    sit(m, 3002, 3030, POSE + [0.05, 0])
    assert m.minutes_since(3030) == pytest.approx(50.5)


def test_movement_is_measured_in_torso_lengths():
    near, far = mover(), mover()
    for m, torso in ((near, 1000), (far, 100)):
        for t in range(100):
            m.update(t, POSE + ([50, 0] if t > 50 else [0, 0]), torso)
    assert near.minutes_since(99) > 1.5 and far.minutes_since(99) < 1


def test_leaving_the_chair_counts_as_moving():
    m = mover()
    sit(m, 0, 3000, POSE)
    sit(m, 3000, 3060, None)
    sit(m, 3060, 3070, POSE)
    assert m.minutes_since(3070) < 0.3
