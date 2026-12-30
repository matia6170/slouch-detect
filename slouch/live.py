"""The live command: camera and window around Monitor."""

import csv
import statistics
import time
from collections import deque
from datetime import datetime

import cv2

from . import config as settings
from . import draw
from .camera import Camera
from .monitor import Monitor
from .pose import PoseModel

GREEN, ORANGE, RED, GRAY = (90, 200, 90), (60, 170, 255), (70, 70, 240), (190, 190, 190)


def _duration(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def status(state, options):
    """One line and a color for the current state."""
    if state.slouching:
        reason = f": {state.problem}" if state.problem else ""
        return f"SLOUCHING for {_duration(state.low_s)}{reason}", RED
    if state.alignment is None:
        return state.problem, GRAY
    if state.problem or state.low_s > 0:
        timer = f"low for {_duration(state.low_s)} of {_duration(options['slouch_after_s'])}"
        return f"{state.problem}, {timer}" if state.problem else timer, ORANGE
    return "good", GREEN


def overlay(image, state, options, fps):
    draw.skeleton(image, state.points)
    message, color = status(state, options)
    alignment = "--" if state.alignment is None else f"{state.alignment:.0f}"
    draw.text(image, f"Alignment {alignment}", 0, scale=1.0, color=color)
    draw.text(image, f"Movement {state.movement:.0f}", 1, scale=1.0)
    draw.text(image, message, 4, scale=0.7, color=color)
    if state.alignment is not None:
        draw.text(image, f"lower back {state.low_back:.0f} deg   head {state.head:.0f} deg", 7, scale=0.5)
    draw.text(image, f"last moved {state.minutes_still:.0f} min ago   {fps:.0f} fps   q quits", 8, scale=0.5)
    if state.slouching:
        cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1), RED, 8)


def live(args, config):
    monitor = Monitor(config)
    model = PoseModel(config["pose"]["mode"], config["pose"]["device"])
    folder = settings.RESULTS / "live"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y-%m-%d_%H%M%S}.csv"
    print(f"Pose model runs on {model.providers[0]}. Logging to {path}")
    recent, started, logged, delays = deque(maxlen=48), None, -1, deque(maxlen=1000)
    with Camera(settings.stream_url(config["camera"])) as camera, open(path, "w", newline="", buffering=1) as f:
        log = csv.writer(f)
        log.writerow(["seconds", "low_back", "head", "alignment", "movement", "low_seconds", "slouching"])
        seq = 0
        try:
            while True:
                frame = camera.next(after=seq)
                if frame is None:  # dropout: keep the clocks running and the window alive
                    monitor.update(time.monotonic(), None, (1, 1))
                    if not args.no_window:
                        cv2.waitKey(1)
                    continue
                seq, image = frame.seq, frame.image
                state = monitor.update(frame.t, model(image), image.shape[1::-1])
                started = frame.t if started is None else started
                elapsed = frame.t - started
                delays.append(time.monotonic() - frame.t)
                recent.append(frame.t)
                fps = (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6)
                if int(elapsed) > logged:
                    logged = int(elapsed)
                    known = state.alignment is not None
                    log.writerow([logged, f"{state.low_back:.1f}" if known else "", f"{state.head:.1f}" if known else "", f"{state.alignment:.0f}" if known else "",
                                  f"{state.movement:.0f}", f"{state.low_s:.0f}", int(state.slouching)])
                    if args.no_window and logged % 5 == 0:
                        print(f"{_duration(elapsed)}  alignment {state.alignment if known else float('nan'):.0f}  "
                              f"movement {state.movement:.0f}  {status(state, config['score'])[0]}")
                if args.seconds and elapsed >= args.seconds:
                    break
                if not args.no_window:
                    overlay(image, state, config["score"], fps)
                    cv2.imshow("slouch", image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            pass
    print(f"Stopped. {fps:.1f} fps, typically {statistics.median(delays) * 1000:.0f} ms from receiving a frame to scoring it." if recent else "Stopped.")
