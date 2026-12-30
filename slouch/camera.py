"""Network camera that always hands out the newest frame and reconnects by itself."""

import os
import threading
import time
from typing import NamedTuple

import cv2
import numpy as np

TIMEOUT_MS = 5000


class Frame(NamedTuple):
    seq: int
    t: float  # time.monotonic() when the frame arrived
    image: np.ndarray


def open_stream(url):
    if url.startswith("rtsp"):
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
        )
    return cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS],
    )


class Camera:
    """A background thread reads continuously and keeps only the latest frame.

    A slow consumer therefore misses frames but never falls behind the live picture.
    """

    def __init__(self, url, opener=open_stream, retry_delay=1.0):
        self._url, self._opener, self._retry_delay = url, opener, retry_delay
        self._latest = None
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.connections = 0

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join(timeout=TIMEOUT_MS / 1000 + 1)

    def _run(self):
        seq = 0
        while not self._stop.is_set():
            capture = self._opener(self._url)
            if capture.isOpened():
                self.connections += 1
                while not self._stop.is_set():
                    ok, image = capture.read()
                    if not ok:
                        break
                    seq += 1
                    with self._changed:
                        self._latest = Frame(seq, time.monotonic(), image)
                        self._changed.notify_all()
            capture.release()
            self._stop.wait(self._retry_delay)

    def next(self, after=0, timeout=0.5):
        """The newest frame with seq > after, or None if none arrives in time."""
        with self._changed:
            self._changed.wait_for(lambda: self._latest and self._latest.seq > after, timeout)
            return self._latest if self._latest and self._latest.seq > after else None
