"""Writes the made-up poses and the PC version's answers that the app's tests compare against.

Run from the project folder after changing slouch/monitor.py or slouch/scoring.py:
    python android/make_test_data.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from slouch import config as settings
from slouch.monitor import Monitor
from slouch.pose import IDS
from test_monitor import CONFIG, SIZE, person

USED = sorted(set(IDS.values()))
FPS = 3
SCENES = [  # seconds, pose
    (15, dict()), (130, dict(low_back=20)), (4, dict()), (8, dict(low_back=21)), (12, dict()),
    (12, dict(head=35)), (10, dict(turn=-25)), (10, dict(low_back=12, head=18, scale=0.6)),
    (10, dict(low_back=17, mirrored=True)), (8, dict(width=200)), (35, None), (15, dict(low_back=10, turn=15)),
]


def main():
    rng = np.random.default_rng(1)
    monitor, t = Monitor(CONFIG), 0.0
    out = ROOT / "android/app/src/test/resources/monitor.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["t"] + [f"{i}_{c}" for i in USED for c in "xyc"]
                      + ["low_back", "head", "alignment", "problem", "movement", "minutes", "low_s", "slouching"])
        for seconds, change in SCENES:
            for _ in range(seconds * FPS):
                t = round(t + 1 / FPS, 4)
                pose, cells = None, [""] * (3 * len(USED))
                if change is not None:
                    keypoints, scores = person(**change)
                    keypoints = np.round(keypoints + rng.normal(0, 1.5, keypoints.shape), 2)
                    scores = np.round(rng.uniform(0.6, 1.2, 37) * (rng.random(37) > 0.01), 3)
                    pose = keypoints, scores
                    cells = [v for i in USED for v in (*keypoints[i], scores[i])]
                s = monitor.update(t, pose, SIZE)
                rows.writerow([t, *cells, *("" if v is None else f"{v:.6f}" for v in (s.low_back, s.head, s.alignment)),
                               s.problem, f"{s.movement:.6f}", f"{s.minutes_still:.6f}", f"{s.low_s:.6f}", int(s.slouching)])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
