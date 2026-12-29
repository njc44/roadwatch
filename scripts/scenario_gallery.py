"""Draws every test scenario with its expected and actual result. Vehicles are SIMULATED.

python scripts/scenario_gallery.py gallery.png gallery.mp4
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1]))
from roadwatch.events import IncidentDetector, Lane, Rules
from roadwatch.render import ALERT, BG, LINE, MUTED, OK, PANEL, TEXT, F

LANES = [Lane("lane 1", 0, 3.5, 1), Lane("lane 2", 3.5, 7, 1)]
FPS, SECONDS, LEN = 20, 8, 180
clip = np.clip
# title, expected alert (None = must stay quiet), path(t) -> metres across, metres along
SCENARIOS = [
    ("108 km/h in an 80 zone", "speeding", lambda t: (1.75, 30 * t)),
    ("85 km/h: inside the 10% tolerance", None, lambda t: (1.75, 85 / 3.6 * t)),
    ("Driving against the lane", "wrong_way", lambda t: (5.25, 170 - 15 * t)),
    ("Reversing 3 m to park", None, lambda t: (1.75, 90 - 3 * clip(t - 1, 0, 3) / 3)),
    ("Lane change in 1 second", "sudden_lane_change", lambda t: (1.75 + 3.5 * clip(t - 3, 0, 1), 20 * t)),
    ("Lane change over 6 seconds", None, lambda t: (1.75 + 3.5 * clip((t - 1) / 6, 0, 1), 20 * t)),
    ("Stopped in a live lane", "stopped_vehicle", lambda t: (1.75, 15 * clip(t, 0, 2) + 60)),
    ("3 second pause, then moves on", None, lambda t: (1.75, 40 + 12 * clip(t, 0, 2) + 12 * clip(t - 5, 0, 9))),
    ("Weaving inside its own lane", None, lambda t: (1.75 + 0.9 * np.sin(2 * t), 20 * t)),
    ("Brakes hard from 72 to 18 km/h", None, lambda t: (5.25, 20 * min(t, 3) + 5 * max(t - 3, 0))),
]


def simulate(path, noise=0.1):
    """Adds 10 cm of position noise, because real boxes jitter."""
    rng, det = np.random.default_rng(1), IncidentDetector(LANES, Rules())
    points, alerts = [], []
    for n in range(FPS * SECONDS):
        x, y = np.array(path(n / FPS)) + rng.normal(0, noise, 2)
        points.append((x, y))
        alerts += [(n, i) for i in det.update(0, n / FPS, x, y)]
    return points, alerts


def draw(runs, upto):
    cw, ch, cols = 590, 118, 2
    rows = -(-len(runs) // cols)
    img = Image.new("RGB", (cols * cw + 20, rows * ch + 56), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 16), "Test scenarios", TEXT, F["title"])
    d.text((190, 20), "Simulated vehicles with 10 cm noise, checked by the real detector", MUTED, F["body"])
    for k, (title, want, points, alerts) in enumerate(runs):
        x0, y0 = 20 + (k % cols) * cw, 56 + (k // cols) * ch
        w, rt, rb = cw - 20, y0 + 26, y0 + 98
        shown = [i for n, i in alerts if n <= upto]
        d.text((x0, y0 + 2), title, TEXT, F["bold"])
        d.rectangle((x0, rt, x0 + w, rb), fill=PANEL)
        for x in range(x0 + 6, x0 + w - 20, 36):
            d.line((x, (rt + rb) / 2, x + 18, (rt + rb) / 2), fill=LINE, width=2)
        col = ALERT if shown else OK
        px = [(x0 + w * y / LEN, rt + (rb - rt) * x / 7) for x, y in points[: upto + 1] if 0 <= y <= LEN]
        if len(px) > 1:
            d.line(px, fill=col, width=3)
        if px:
            x, y = px[-1]
            x = min(max(x, x0 + 12), x0 + w - 12)
            d.rounded_rectangle((x - 12, y - 8, x + 12, y + 8), 4, fill=col)
        if shown:
            msg = "Alert: " + shown[0].kind.replace("_", " ")
        else:
            msg = "No alert" if upto >= len(points) - 1 else ""
        if upto >= len(points) - 1:
            msg += "  PASS" if {i.kind for _, i in alerts} == ({want} if want else set()) else "  FAIL"
        d.text((x0 + w - d.textlength(msg, F["bold"]), y0 + 2), msg, col, F["bold"])
    return img


if __name__ == "__main__":
    runs = [(t, w, *simulate(p)) for t, w, p in SCENARIOS]
    for t, w, _, a in runs:
        print("PASS" if {i.kind for _, i in a} == ({w} if w else set()) else "FAIL", t, [i.kind for _, i in a])
    last = FPS * SECONDS - 1
    draw(runs, last).save(sys.argv[1])
    if len(sys.argv) > 2:
        first = draw(runs, 0)
        vw = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"mp4v"), FPS // 2, first.size)
        for n in list(range(0, last, 2)) + [last] * 20:
            vw.write(cv2.cvtColor(np.array(draw(runs, n)), cv2.COLOR_RGB2BGR))
        vw.release()
