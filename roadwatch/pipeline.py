"""The real-time path: frame in, tracked vehicles and incidents out.

Each stage is passed in, so any of them can be swapped or faked in tests.
Nothing here waits for a language model; see worker.py for that.
"""
from dataclasses import dataclass, field

import supervision as sv

from .events import IncidentDetector
from .geometry import ViewTransformer


@dataclass
class Vehicle:
    track_id: int
    box: tuple          # pixels
    road: tuple = None  # metres (x across, y along), None if outside the measured zone
    speed_kmh: float = None


@dataclass
class FrameResult:
    time_s: float
    vehicles: list = field(default_factory=list)
    incidents: list = field(default_factory=list)


class Pipeline:
    def __init__(self, camera, detector, tracker, frame_wh, border_px=3):
        self.camera, self.detector, self.tracker = camera, detector, tracker
        self.to_road = ViewTransformer(camera.source_px, camera.width_m, camera.length_m)
        self.incidents = IncidentDetector(camera.lanes, camera.rules)
        self.w, self.h = frame_wh
        self.border = border_px

    def _measurable(self, box, x, y):
        """Reject positions we cannot trust.

        Outside the calibrated zone the homography extrapolates, and near the
        horizon one pixel can become many metres. A box cut off by the frame edge
        no longer ends where the tyres touch the road.
        """
        x1, _, x2, y2 = box
        cut_off = x1 < self.border or x2 > self.w - self.border or y2 > self.h - self.border
        return not cut_off and 0 <= x <= self.camera.width_m and 0 <= y <= self.camera.length_m

    def process(self, frame, time_s):
        det = self.tracker.update(self.detector(frame))
        det = det[det.tracker_id != -1]  # -1 means the track is not confirmed yet
        road = self.to_road(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
        result = FrameResult(time_s)
        for tid, box, (x, y) in zip(det.tracker_id, det.xyxy, road):
            v = Vehicle(int(tid), tuple(map(float, box)))
            if self._measurable(v.box, x, y):
                v.road = (float(x), float(y))
                result.incidents += self.incidents.update(v.track_id, time_s, x, y)
                v.speed_kmh = self.incidents.speed_kmh(v.track_id)
            result.vehicles.append(v)
        self.incidents.forget(time_s)
        return result
