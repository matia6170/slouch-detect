"""Records labeled clips. Each clip is <label>.avi plus <label>_times.csv."""

import csv
import subprocess
import time
from pathlib import Path

import cv2

from . import draw

SOUND = Path("/usr/share/sounds/freedesktop/stereo/bell.oga")
WINDOW = "slouch: press q to cancel"
GIVE_UP_S = 60


def beep():
    print("\a", end="", flush=True)
    if SOUND.exists():
        try:
            subprocess.Popen(["pw-play", str(SOUND)], stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            pass


def show(image, message, preview):
    if not preview:
        return
    view = image.copy()
    draw.text(view, message, scale=1.0)
    cv2.imshow(WINDOW, view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        raise SystemExit("Cancelled.")


def newest_frames(camera):
    """Newest frames only, without end. Gives up after a minute without any."""
    seq, last = 0, time.monotonic()
    while True:
        frame = camera.next(after=seq)
        if frame:
            seq, last = frame.seq, time.monotonic()
            yield frame
        elif time.monotonic() - last > GIVE_UP_S:
            raise SystemExit(f"No picture from the camera for {GIVE_UP_S} s. Is LensCast still running?")


def count_down(frames, label, seconds, preview):
    """Shows a countdown. Returns the last frame and the measured frame rate."""
    start, count, remaining = time.monotonic(), 0, seconds
    for frame in frames:
        count += 1
        left = seconds - (time.monotonic() - start)
        if left <= 0:
            break
        if int(left) + 1 < remaining and left < 3:
            beep()
        remaining = int(left) + 1
        show(frame.image, f"{label.upper()} in {remaining}", preview)
    return frame, max(count / max(time.monotonic() - start, 0.1), 1)


def record_clip(camera, folder, label, seconds, countdown, preview=True):
    """Counts down, then saves `seconds` of video. Time lost to dropouts is made up."""
    frames = newest_frames(camera)
    print(f"\n{label.upper()}: starts in {countdown} s, then hold it for {seconds} s.")
    frame, fps = count_down(frames, label, countdown, preview)

    folder.mkdir(parents=True, exist_ok=True)
    height, width = frame.image.shape[:2]
    video = cv2.VideoWriter(
        str(folder / f"{label}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), round(fps, 2), (width, height)
    )
    if not video.isOpened():
        raise RuntimeError(f"Cannot write video to {folder}")
    beep()
    recorded, saved, missed, connections = 0.0, 0, 0, camera.connections
    previous = None
    with open(folder / f"{label}_times.csv", "w", newline="") as f:
        times = csv.writer(f)
        times.writerow(["frame", "seconds"])
        try:
            for frame in frames:
                if frame.image.shape[:2] != (height, width):
                    raise SystemExit("The picture size changed while recording. Lock the phone's rotation and retry.")
                if previous:
                    gap = frame.t - previous.t
                    recorded += gap if gap < 1 else 0
                    missed += frame.seq - previous.seq - 1
                else:
                    first = frame.t
                if recorded >= seconds:
                    break
                video.write(frame.image)
                times.writerow([saved, f"{frame.t - first:.4f}"])
                saved, previous = saved + 1, frame
                show(frame.image, f"{label.upper()} {seconds - recorded:.0f} s left", preview)
        finally:
            video.release()
    beep()
    print(f"Saved {saved} frames ({saved / max(recorded, 0.1):.1f} fps), {missed} missed, "
          f"{camera.connections - connections} reconnects.")
