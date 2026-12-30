"""SpinePose wrapper: one person per frame, and no silent fallback to the CPU."""

import cv2
import numpy as np

# SpinePose keypoint IDs. check_ids() compares them with the installed metainfo.py.
IDS = {
    "nose": 0,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_hip": 11, "right_hip": 12,
    "C7": 18, "T3": 30, "T8": 29, "L1": 28, "L3": 27, "L5": 26, "sacrum": 19,
}
SPINE = ["C7", "T3", "T8", "L1", "L3", "L5", "sacrum"]
_SPINEPOSE_NAMES = {
    "C7": "neck", "T3": "spine_05", "T8": "spine_04", "L1": "spine_03",
    "L3": "spine_02", "L5": "spine_01", "sacrum": "hip",
}


def check_ids(keypoint_info):
    for name, i in IDS.items():
        expected = _SPINEPOSE_NAMES.get(name, name)
        if keypoint_info[i]["name"] != expected:
            raise RuntimeError(f"Keypoint {i} is {keypoint_info[i]['name']!r}, expected {expected!r}")


def choose_person(boxes, previous=None):
    """Index of the box that best continues the previous one, otherwise the largest."""
    boxes = np.asarray(boxes, float)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    if previous is not None:
        w = np.minimum(boxes[:, 2], previous[2]) - np.maximum(boxes[:, 0], previous[0])
        h = np.minimum(boxes[:, 3], previous[3]) - np.maximum(boxes[:, 1], previous[1])
        shared = np.clip(w, 0, None) * np.clip(h, 0, None)
        previous_area = (previous[2] - previous[0]) * (previous[3] - previous[1])
        iou = shared / (area + previous_area - shared)
        if iou.max() > 0.3:
            return int(iou.argmax())
    return int(area.argmax())


def brighten(image):
    """Lifts dark pictures to normal brightness; others are returned untouched.

    In the dark the model tends to draw a straight spine, which hides slouching.
    """
    level = (np.percentile(image, 90) + image.mean()) / 2
    if level >= 70:
        return image
    gain = min(110 / max(level, 1), 12)
    if gain > 4:  # strong gain also lifts the sensor noise
        image = cv2.GaussianBlur(image, (0, 0), 1.2)
    return cv2.convertScaleAbs(image, alpha=gain)


class PoseModel:
    def __init__(self, mode="medium", device="gpu"):
        import onnxruntime

        if device == "gpu":
            onnxruntime.preload_dlls()  # finds the CUDA libraries that pip installed
        from spinepose import SpinePoseEstimator
        from spinepose.metainfo import metainfo

        check_ids(metainfo["keypoint_info"])
        self._estimator = SpinePoseEstimator(mode=mode, hardware_acceleration=device == "gpu")
        self.providers = [
            model.session.get_providers()[0]
            for model in (self._estimator.det_model, self._estimator.pose_model)
        ]
        if device == "gpu" and set(self.providers) != {"CUDAExecutionProvider"}:
            raise RuntimeError(
                f"The GPU was requested but the models run on {self.providers}. Run ./setup.sh again."
            )
        self._box = None

    def reset(self):
        """Forget the tracked person. Call this between clips."""
        self._box = None

    def __call__(self, image):
        """(37x2 pixel positions, 37 confidences), or None if nobody is found."""
        image = brighten(image)
        boxes = self._estimator.detect(image)
        if len(boxes) == 0:
            return None
        self._box = boxes[choose_person(boxes, self._box)]
        keypoints, scores = self._estimator.estimate(image, [self._box])
        return keypoints[0], scores[0]
