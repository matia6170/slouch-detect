"""Command line: python -m slouch check | record | analyze | live"""

import argparse
import time
from datetime import datetime

import cv2
import numpy as np

from . import config as settings
from . import draw, measures, tracks
from .analyze import LABELS
from .camera import Camera

EDGE = 0.07  # check wants every point at least this share of the picture away from its edges


def check(args, config):
    """Looks through the camera and says whether every needed point is visible."""
    from .pose import PoseModel

    pose = config["pose"]
    model = PoseModel(pose["mode"], pose["device"])
    print(f"Pose model runs on {model.providers[0]}")
    with Camera(settings.stream_url(config["camera"])) as camera:
        seq, seen, started = 0, [], None
        while True:
            frame = camera.next(after=seq, timeout=15)
            if frame is None:
                raise SystemExit("No picture from the camera. Is LensCast streaming, and is the address in config.toml right?")
            if started is None:
                started, first_seq = frame.t, frame.seq
            seq, image = frame.seq, frame.image
            height, width = image.shape[:2]
            result = model(image)
            seen = (seen + [result])[-48:]
            found = [r for r in seen if r]
            missing, tight = list(measures.NEEDED), []
            if found:
                keypoints, scores = (np.array(v) for v in zip(*found))
                try:
                    if pose["facing"] == "auto":
                        forward = tracks.facing(keypoints, scores, pose["min_confidence"])
                    else:
                        forward = 1 if pose["facing"] == "right" else -1
                except ValueError:
                    forward = None
                if forward:
                    side = tracks.near_side(forward)
                    ids = tracks.point_ids(side)
                    share = tracks.usable(keypoints, scores, pose["min_confidence"], width, height).sum(0) / len(seen)
                    missing = [n for n in measures.NEEDED if share[ids[n]] < 0.9]
                    middle = np.median(keypoints, axis=0) / (width, height)
                    tight = [n for n in measures.NEEDED if n not in missing and not (
                        (EDGE < middle[ids[n]]) & (middle[ids[n]] < 1 - EDGE)).all()]
                    if result:
                        draw.skeleton(image, {n: result[0][i] for n, i in ids.items()})
            if not found:
                status = "nobody found"
            elif missing:
                status = "missing: " + ", ".join(missing)
            elif tight:
                status = "too close to the edge: " + ", ".join(tight)
            else:
                status = "all points visible"
            draw.text(image, status, scale=0.8)
            if args.watch:
                cv2.imshow("slouch check: press q to stop", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif frame.t - started > 4:
                break
        fps = (seq - first_seq) / (frame.t - started) if frame.t > started else float("nan")
    settings.RESULTS.mkdir(exist_ok=True)
    cv2.imwrite(str(settings.RESULTS / "check.jpg"), image)
    print(f"Camera: {width}x{height} at {fps:.1f} fps. Picture saved to results/check.jpg")
    if found and forward:
        print(f"Facing {'right' if forward > 0 else 'left'}, using the {side} side")
        for name in measures.NEEDED:
            x, y = np.median(keypoints[:, ids[name]], axis=0)
            print(f"  {name:9} confidence {np.median(scores[:, ids[name]]):.2f}  at ({x:.0f}, {y:.0f})  usable {share[ids[name]]:.0%}")
    print(status[0].upper() + status[1:])


def record(args, config):
    from .record import record_clip

    options = config["record"]
    session = args.session or datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder = settings.RECORDINGS / session
    labels = [args.label] if args.label else LABELS
    for label in labels:
        if (folder / f"{label}.avi").exists():
            raise SystemExit(f"{folder / label}.avi already exists. Use another --session.")
    seconds = args.seconds or options["seconds"]
    with Camera(settings.stream_url(config["camera"])) as camera:
        for label in labels:
            record_clip(camera, folder, label, seconds, options["countdown"], not args.no_preview)
    print(f"\nNext: python -m slouch analyze {session}")


def analyze(args, config):
    from . import report
    from .analyze import analyze as run
    from .pose import PoseModel

    if args.session:
        folder = settings.RECORDINGS / args.session
    else:
        sessions = sorted(p for p in settings.RECORDINGS.glob("*") if p.is_dir())
        if not sessions:
            raise SystemExit("Nothing recorded yet. Run: python -m slouch record")
        folder = sessions[-1]
    for label in LABELS:
        if not (folder / f"{label}.avi").exists():
            raise SystemExit(f"{folder} has no {label} clip.")
    started = time.monotonic()
    model = PoseModel(config["pose"]["mode"], config["pose"]["device"])
    print(f"Pose model runs on {model.providers[0]}")
    results = settings.RESULTS / folder.name
    clips, forward, side = run(model, config, folder, results)
    rows = report.write(*clips, forward, side, results / "report.md")
    report.plot(*clips, rows, results)
    print("\n" + (results / "report.md").read_text())
    print(f"Done in {time.monotonic() - started:.0f} s. Everything is in {results}")


def live(args, config):
    from .live import live as run

    run(args, config)


def main():
    parser = argparse.ArgumentParser(prog="python -m slouch")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("check", help="is the camera aimed well enough?")
    p.add_argument("--watch", action="store_true", help="live window for aiming the camera")
    p.set_defaults(run=check)
    p = commands.add_parser("record", help="save an upright and a slouched clip")
    p.add_argument("--label", choices=LABELS, help="record only this one")
    p.add_argument("--session", help="folder name under recordings/")
    p.add_argument("--seconds", type=int)
    p.add_argument("--no-preview", action="store_true")
    p.set_defaults(run=record)
    p = commands.add_parser("analyze", help="measure and compare a session")
    p.add_argument("session", nargs="?", help="default: the newest")
    p.set_defaults(run=analyze)
    p = commands.add_parser("live", help="live scores")
    p.add_argument("--no-window", action="store_true", help="print a line every 5 s instead")
    p.add_argument("--seconds", type=int, help="stop after this long")
    p.set_defaults(run=live)
    args = parser.parse_args()
    args.run(args, settings.load())


if __name__ == "__main__":
    main()
