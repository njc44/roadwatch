"""Turns vehicle tracks (metres, seconds) into road-safety incidents.

Works on numbers only, so every rule can be tested without video or a model.
"""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Lane:
    name: str
    x_min: float
    x_max: float
    direction: int  # +1: traffic should move towards larger y; -1: smaller y


@dataclass
class Rules:
    speed_limit_kmh: float = 80.0
    speed_tolerance: float = 1.10      # flag only above limit * tolerance
    window_s: float = 1.0              # history used to estimate speed
    wrong_way_m: float = 6.0           # distance driven against the lane
    lane_change_s: float = 1.5         # a change faster than this is "sudden"
    lane_change_m: float = 2.5
    stopped_s: float = 5.0
    stopped_m: float = 1.0


@dataclass
class Incident:
    kind: str
    track_id: int
    time_s: float
    lane: str
    speed_kmh: float
    detail: dict

    def to_dict(self):
        return asdict(self)


def velocity(history):
    """Least-squares velocity (m/s). Less jumpy than last-minus-first."""
    h = np.asarray(history)
    t = h[:, 0] - h[:, 0].mean()
    den = (t**2).sum()
    if den == 0:
        return 0.0, 0.0
    return float((t * h[:, 1]).sum() / den), float((t * h[:, 2]).sum() / den)


class IncidentDetector:
    def __init__(self, lanes, rules=None):
        self.lanes = lanes
        self.rules = rules or Rules()
        self.history = defaultdict(lambda: deque(maxlen=2000))
        self.reported = set()
        self.speed = {}

    def speed_kmh(self, track_id):
        return self.speed.get(track_id)

    def forget(self, now, after_s=10.0):
        """Drop vehicles not seen for a while so memory stays flat on a live camera."""
        for tid in [k for k, h in self.history.items() if h[-1][0] < now - after_s]:
            del self.history[tid]
            self.speed.pop(tid, None)
            self.reported = {r for r in self.reported if r[0] != tid}

    def lane_at(self, x):
        return next((l for l in self.lanes if l.x_min <= x < l.x_max), None)

    def _since(self, h, now, seconds):
        return [p for p in h if p[0] >= now - seconds - 1e-6]

    def update(self, track_id, t, x, y):
        """Add one observation; return any new incidents (once per kind per track)."""
        r, h = self.rules, self.history[track_id]
        h.append((t, float(x), float(y)))
        recent = self._since(h, t, r.window_s)
        if recent[-1][0] - recent[0][0] < r.window_s * 0.8:
            return []  # not enough evidence yet

        vx, vy = velocity(recent)
        kmh = float(np.hypot(vx, vy) * 3.6)
        self.speed[track_id] = kmh
        lane = self.lane_at(np.median([p[1] for p in recent]))
        name = lane.name if lane else "outside lanes"
        found = []

        def add(kind, **detail):
            if (track_id, kind) not in self.reported:
                self.reported.add((track_id, kind))
                found.append(Incident(kind, int(track_id), round(t, 2), name, round(kmh, 1), detail))

        if kmh > r.speed_limit_kmh * r.speed_tolerance:
            add("speeding", limit_kmh=r.speed_limit_kmh)

        if lane:
            same = [p for p in h if self.lane_at(p[1]) is lane]
            against = -(same[-1][2] - same[0][2]) * lane.direction
            if against > r.wrong_way_m and vy * lane.direction < 0:
                add("wrong_way", distance_m=round(against, 1))

        turn = self._since(h, t, r.lane_change_s)
        a, b = self.lane_at(turn[0][1]), self.lane_at(turn[-1][1])
        shift = abs(turn[-1][1] - turn[0][1])
        if a and b and a is not b and shift >= r.lane_change_m:
            add("sudden_lane_change", from_lane=a.name, to_lane=b.name, shift_m=round(shift, 1))

        still = self._since(h, t, r.stopped_s)
        if still[-1][0] - still[0][0] >= r.stopped_s * 0.95:
            p = np.array(still)[:, 1:]
            if np.ptp(p, axis=0).max() < r.stopped_m:
                add("stopped_vehicle", seconds=r.stopped_s)
        return found
