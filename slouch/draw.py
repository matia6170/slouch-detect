"""Drawing on video frames."""

import cv2
import numpy as np

from .pose import SPINE

BODY_COLOR = (0, 200, 255)
SPINE_COLOR = (255, 120, 220)


def text(image, message, line=0, scale=0.6, color=(255, 255, 255)):
    x, y = 12, 28 + int(line * 42 * scale)
    for ink, shift in (((0, 0, 0), 2), (color, 0)):  # a shadow keeps it readable on any background
        cv2.putText(image, message, (x + shift, y + shift), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 2, cv2.LINE_AA)


def skeleton(image, points):
    """points = {name: (x, y)}; NaN points are left out."""
    for names, color in ((["ear", "shoulder", "hip"], BODY_COLOR), (SPINE, SPINE_COLOR)):
        visible = [(n, tuple(int(v) for v in points[n])) for n in names if np.isfinite(points[n]).all()]
        for (_, a), (_, b) in zip(visible, visible[1:]):
            cv2.line(image, a, b, color, 2, cv2.LINE_AA)
        for name, p in visible:
            cv2.circle(image, p, 5, color, -1, cv2.LINE_AA)
            cv2.putText(image, name, (p[0] + 8, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
