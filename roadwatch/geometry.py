"""Image-to-road projection.

ViewTransformer is adapted from the speed_estimation example in
roboflow/supervision (MIT, Copyright (c) 2022 Roboflow). See NOTICE.md.
"""
import cv2
import numpy as np


class ViewTransformer:
    """Maps pixels to metres on the road using four known points."""

    def __init__(self, source, width_m, length_m):
        target = np.array([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]], np.float32)
        self.m = cv2.getPerspectiveTransform(np.array(source, np.float32), target)

    def __call__(self, points):
        if len(points) == 0:
            return np.empty((0, 2))
        pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.m).reshape(-1, 2)
