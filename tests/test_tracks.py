import numpy as np
import pytest

from slouch import report, tracks
from slouch.pose import IDS, brighten, check_ids, choose_person


def test_keypoint_ids_match_the_installed_spinepose():
    from spinepose.metainfo import metainfo

    check_ids(metainfo["keypoint_info"])


def _person(nose_x):
    keypoints, scores = np.full((5, 37, 2), 100.0), np.ones((5, 37))
    keypoints[:, IDS["nose"], 0] = nose_x
    return keypoints, scores


def test_facing_and_near_side():
    assert tracks.facing(*_person(60), 0.5) == -1
    assert tracks.facing(*_person(140), 0.5) == 1
    assert (tracks.near_side(-1), tracks.near_side(1)) == ("left", "right")


def test_facing_ignores_unsure_frames_and_fails_loudly_without_any():
    keypoints, scores = _person(60)
    keypoints[:3, IDS["nose"], 0], scores[:3] = 500, 0.1
    assert tracks.facing(keypoints, scores, 0.5) == -1
    with pytest.raises(ValueError):
        tracks.facing(keypoints, scores * 0, 0.5)


def test_points_outside_the_picture_are_not_usable():
    keypoints = np.array([[10, 10], [10, 721], [10, 10]], float)
    assert tracks.usable(keypoints, np.array([0.9, 0.9, 0.2]), 0.5, 960, 720).tolist() == [True, False, False]


def test_smoothing_reduces_jitter_and_keeps_gaps():
    t = np.arange(300) / 24
    noisy = 100 + np.random.default_rng(0).normal(0, 3, (300, 2))
    ok = np.ones(300, bool)
    ok[100:105] = False
    out = tracks.smooth(t, noisy, ok)
    assert np.isnan(out[100:105]).all() and np.isfinite(out[ok]).all()
    assert np.nanstd(out[50:]) < 1.7
    assert np.nanmean(out) == pytest.approx(100, abs=0.5)


def test_smoothing_restarts_after_a_long_gap():
    t = np.array([0, 0.04, 5.0])
    xy = np.array([[0, 0], [0, 0], [80, 80]], float)
    assert tracks.smooth(t, xy, np.ones(3, bool))[2] == pytest.approx([80, 80])


def test_choose_person_takes_the_largest_then_sticks_with_them():
    boxes = [[0, 0, 10, 10], [50, 50, 100, 100]]
    assert choose_person(boxes) == 1
    assert choose_person(boxes, previous=[1, 1, 11, 11]) == 0


def test_brighten_lifts_dark_pictures_only():
    normal = np.full((20, 20, 3), 120, np.uint8)
    assert brighten(normal) is normal
    assert 90 < brighten(normal // 6).mean() < 130


def test_verdict():
    assert report.verdict(0.02, 8, 1) == "separates"
    assert report.verdict(0.02, -8, 1) == "separates, but in the wrong direction"
    assert report.verdict(0.15, 8, None) == "partly separates"
    assert report.verdict(0.45, 8, 1) == "does not separate"
    assert report.verdict(np.nan, np.nan, 1) == "no data"
