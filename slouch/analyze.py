"""Runs the pose model on a session's clips and works out every measure."""

import csv
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import draw, measures, tracks

LABELS = ("upright", "slouched")


@dataclass
class Clip:
    label: str
    t: np.ndarray           # seconds since the clip started
    keypoints: np.ndarray   # frames x 37 x 2, NaN where nobody was found
    scores: np.ndarray      # frames x 37
    size: tuple             # width, height
    model_fps: float
    ok: dict = field(default_factory=dict)      # point name -> usable, per frame
    raw: dict = field(default_factory=dict)     # point name -> unsmoothed track
    points: dict = field(default_factory=dict)  # point name -> smoothed track
    values: dict = field(default_factory=dict)  # measure name -> value per frame
    confidence: dict = field(default_factory=dict)

    @property
    def camera_fps(self):
        return (len(self.t) - 1) / (self.t[-1] - self.t[0])


def read_times(path):
    with open(path) as f:
        return np.array([float(row["seconds"]) for row in csv.DictReader(f)])


def read_frames(path):
    video = cv2.VideoCapture(str(path))
    while True:
        ok, image = video.read()
        if not ok:
            video.release()
            return
        yield image


def run_model(model, folder, label):
    t = read_times(folder / f"{label}_times.csv")
    keypoints, scores = np.full((len(t), 37, 2), np.nan), np.zeros((len(t), 37))
    model.reset()
    busy, count = 0.0, 0
    for i, image in enumerate(read_frames(folder / f"{label}.avi")):
        started = time.perf_counter()
        result = model(image)
        busy += time.perf_counter() - started
        if result:
            keypoints[i], scores[i] = result
        size = (image.shape[1], image.shape[0])
        count += 1
    if count != len(t):
        raise RuntimeError(f"{label}: {count} video frames but {len(t)} timestamps")
    return Clip(label, t, keypoints, scores, size, count / busy)


def choose_view(clips, facing_setting, min_confidence):
    """One facing direction and one body side for all clips, so sides never switch."""
    if facing_setting in ("left", "right"):
        forward = 1 if facing_setting == "right" else -1
    else:
        forward = tracks.facing(
            np.concatenate([c.keypoints for c in clips]), np.concatenate([c.scores for c in clips]), min_confidence
        )
    return forward, tracks.near_side(forward)


def measure(clip, forward, side, min_confidence, smoothing):
    ok = tracks.usable(clip.keypoints, clip.scores, min_confidence, *clip.size)
    for name, i in tracks.point_ids(side).items():
        clip.ok[name] = ok[:, i]
        clip.raw[name] = np.where(ok[:, i, None], clip.keypoints[:, i], np.nan)
        clip.points[name] = tracks.smooth(clip.t, clip.keypoints[:, i], ok[:, i], **smoothing)
        clip.confidence[name] = float(np.mean(clip.scores[:, i]))
    clip.values = measures.compute(clip.points, forward)


def save_keypoints(clip, names, path):
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "seconds"] + [f"{n}_{c}" for n in names for c in ("x", "y", "confidence")])
        rows = np.concatenate([clip.keypoints, clip.scores[..., None]], axis=2).reshape(len(clip.t), -1)
        for i, row in enumerate(rows):
            out.writerow([i, f"{clip.t[i]:.4f}"] + [f"{v:.3f}" for v in row])


def save_values(clip, path):
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "seconds", *clip.values])
        for i in range(len(clip.t)):
            out.writerow([i, f"{clip.t[i]:.4f}"] + [f"{v[i]:.4f}" for v in clip.values.values()])


def save_video(clip, folder, path):
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), round(clip.camera_fps, 2), clip.size)
    for i, image in enumerate(read_frames(folder / f"{clip.label}.avi")):
        draw.skeleton(image, {name: track[i] for name, track in clip.points.items()})
        draw.text(image, f"{clip.label}  {clip.t[i]:.1f} s")
        for line, (name, m) in enumerate(measures.MEASURES.items(), 1):
            value = clip.values[name][i]
            shown = "skipped" if np.isnan(value) else f"{value:.2f}" if not m.unit else f"{value:.1f} deg"
            draw.text(image, f"{m.label}: {shown}", line, scale=0.5)
        video.write(image)
    video.release()


def analyze(model, config, folder, results):
    from spinepose.metainfo import metainfo

    results.mkdir(parents=True, exist_ok=True)
    pose = config["pose"]
    clips = []
    for label in LABELS:
        print(f"Running SpinePose on {label}...")
        clips.append(run_model(model, folder, label))
        names = [metainfo["keypoint_info"][i]["name"] for i in range(37)]
        save_keypoints(clips[-1], names, results / f"{label}_keypoints.csv")
    forward, side = choose_view(clips, pose["facing"], pose["min_confidence"])
    for clip in clips:
        measure(clip, forward, side, pose["min_confidence"], config["smoothing"])
    upright = dict(clips[0].values)
    if np.isnan(upright["torso_px"]).all():
        raise SystemExit(f"The {side} hip and shoulder were never both usable in the upright clip. "
                         "Move the camera so your hips are in the picture; `python -m slouch check` shows what it sees.")
    for clip in clips:
        clip.values |= measures.relative_to_upright(clip.values, upright)
        save_values(clip, results / f"{clip.label}_measures.csv")
    print("Drawing the videos...")
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda c: save_video(c, folder, results / f"{c.label}_annotated.mp4"), clips))
    return clips, forward, side
