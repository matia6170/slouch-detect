# slouch-detect

Watches you sit from the side, through a phone camera on your own network, and scores your posture live.

## Setup

Needs Linux, an NVIDIA GPU and Python 3.11 or 3.12.

```bash
./setup.sh
cp config.example.toml config.toml   # then set the stream address
```

`setup.sh` also works around two ways that `pip install "spinepose[gpu]"` ends up on the CPU without saying so:

- It installs the CPU and GPU builds of onnxruntime on top of each other, and the CPU build can win.
- The GPU build needs `nvidia-curand`, which nothing installs.

If the GPU is not really in use, the program stops with an error. Set `device = "cpu"` in `config.toml` to use the CPU on purpose.

## Live score

```bash
source .venv/bin/activate
python -m slouch check --watch   # aim the camera until it says "all points visible"
python -m slouch live            # q quits
```

There is no calibration. The camera only has to see you from the side, from head to hips, facing either way.

- **Alignment, 0-100:** the worse of two angles.
  - *Lower back:* the bend at L1 between sacrum and neck. 100 points up to 8°, 60 at 14°, 0 at 23°.
  - *Head:* how far the neck-to-ear line leans forward. 100 points up to 11°, 60 at 25°, 0 at 46°.
- **Slouching:** alignment stays below 60 for two minutes. Rises shorter than 5 seconds don't restart the clock.
- **Movement, 0-100:** 100 if you changed position in the last 20 minutes, falling to 0 at 60. Leaving the chair counts as moving.

Distance, picture size and body size don't affect the angles, and leaning or reclining with a straight back is fine. All limits are in `config.toml`. They are starting guesses, not medical advice. Each run logs one line per second to `results/live/`.

### How well it works

Share of frames or photos on the wrong side of 60, with the same limits for everyone:

| Tested on | Upright flagged | Slouching missed |
|---|---|---|
| Two recordings of one person | 1-11% | 2-11% |
| 75 stock photos of other people, labeled by eye | 6% | 20% |

The limits were chosen with these pictures in view, so expect somewhat worse results on new people.

Known limits:

- **It needs a side view.** From the front the bend of the back can't be seen, so it shows no score.
- **Blurry, very low-resolution or very dark pictures** make the model draw a straight spine, so slouching gets missed. Dark pictures are brightened first, which helps but doesn't solve it.

## On a phone

The [Android app](android/README.md) runs the same scoring on the phone itself, without this PC.

## Record and compare

```bash
python -m slouch record          # upright, then slouched: 60 s each after a countdown
python -m slouch analyze         # compares the newest recording
```

Place the camera side-on at about shoulder height, showing you from your head to just below your hips. Results go to `results/<session>/`: `report.md`, two plots, an annotated video per clip, and CSV files with every keypoint, confidence and measurement.

## How it measures

- All clips use the ear, shoulder and hip on the side facing the camera. That side is chosen once per session, so it cannot switch between frames.
- A point counts only if its confidence is at least `min_confidence` and it lies inside the picture. A measurement is skipped on frames where one of its points doesn't count. SpinePose confidences can be slightly above 1.
- Points are smoothed with a One Euro filter.
- Angles are in degrees, and positive means forward. Torso ratio is the shoulder-to-hip distance divided by its upright average.
- Head height is how far the ear is above the hip, divided by its upright average. Head level is how far the ear has dropped in the picture, in torso lengths. Moving the camera or changing the chair height shifts head level, so record upright again afterwards.
- Measures marked * in the report were chosen by looking at session 2026-12-29_195126. Only other sessions can show how good they really are.

## Code

| File | Job |
|---|---|
| `slouch/camera.py` | Newest frame from the stream, reconnecting when it drops |
| `slouch/pose.py` | SpinePose, the GPU check and brightening |
| `slouch/tracks.py` | Body side, confidence and smoothing |
| `slouch/measures.py` | Angles and overlap, numpy only |
| `slouch/scoring.py` | Scores and timers |
| `slouch/monitor.py` | Frame-by-frame scoring without camera or model |
| `slouch/live.py`, `record.py`, `analyze.py`, `report.py` | The commands |

Run the tests with `python -m pytest`.

## Privacy and license

Video stays on this PC. `recordings/`, `results/` and `config.toml` are git-ignored.

The [SpinePose](https://github.com/dfki-av/spinepose) model weights are licensed **CC BY-NC 4.0, for non-commercial use only**, and so is anything fine-tuned from them.
