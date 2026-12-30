import time

import numpy as np

from slouch.camera import Camera
from slouch.config import stream_url


class FakeStream:
    """Delivers `count` frames and then drops the connection."""

    def __init__(self, count, opened=True):
        self.left, self.opened = count, opened

    def isOpened(self):
        return self.opened

    def read(self):
        time.sleep(0.002)
        self.left -= 1
        return self.left >= 0, np.zeros((2, 2, 3))

    def release(self):
        pass


def test_reconnects_after_a_drop_and_a_failed_attempt():
    streams = iter([FakeStream(5), FakeStream(0, opened=False), FakeStream(10**6)])
    with Camera("fake", opener=lambda _: next(streams), retry_delay=0.01) as camera:
        frame = camera.next(after=5, timeout=2)
    assert frame.seq > 5 and camera.connections == 2


def test_slow_reader_gets_the_newest_frame():
    with Camera("fake", opener=lambda _: FakeStream(10**6)) as camera:
        first = camera.next(timeout=2)
        time.sleep(0.1)
        second = camera.next(after=first.seq)
        assert second.seq > first.seq + 5
        assert time.monotonic() - second.t < 0.05


def test_no_frame_gives_none():
    with Camera("fake", opener=lambda _: FakeStream(0, opened=False), retry_delay=0.01) as camera:
        assert camera.next(timeout=0.05) is None


def test_stream_url_escapes_the_login():
    camera = dict(url="rtsp://10.0.0.5:8554/live", username="me", password="p@ss/1")
    assert stream_url(camera) == "rtsp://me:p%40ss%2F1@10.0.0.5:8554/live"
    assert stream_url(camera | {"username": ""}) == "rtsp://10.0.0.5:8554/live"
