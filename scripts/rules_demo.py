"""Animates each rule on SIMULATED vehicles. The alerts come from the real IncidentDetector.

python scripts/rules_demo.py out.mp4
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1]))
from roadwatch.events import IncidentDetector, Lane, Rules
from roadwatch.render import ALERT, BG, LINE, MUTED, OK, PANEL, TEXT, F

W, H, FPS, SECONDS, LEN = 1000, 600, 15, 8, 170
LANES = [Lane("lane 1", 0, 3.5, 1), Lane("lane 2", 3.5, 7, 1)]
SCENES = [
    ("Speeding", "speed over 80 km/h limit + 10%", [lambda t: (1.75, 10 + 19 * t), lambda t: (5.25, 31 * t - 25)]),
    ("Wrong way", "over 6 m driven against the lane", [lambda t: (1.75, 5 + 20 * t), lambda t: (5.25, 165 - 17 * t)]),
    ("Sudden lane change", "changes lane within 1.5 s",
     [lambda t: (5.25, 30 + 18 * t), lambda t: (1.75 + 3.5 * np.clip(t - 3, 0, 1), 21 * t - 5)]),
    ("Stopped vehicle", "under 1 m of movement in 5 s", [lambda t: (1.75, 20 * t), lambda t: (5.25, 95)]),
]


def main(path):
    dets = [IncidentDetector(LANES, Rules()) for _ in SCENES]
    hit, trail = {}, {}
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for n in range(FPS * SECONDS):
        t = n / FPS
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((20, 12), "What each rule looks for", TEXT, F["title"])
        d.text((300, 16), "Simulated vehicles, real detector", MUTED, F["body"])
        for s, (title, sub, cars) in enumerate(SCENES):
            top = 50 + s * 136
            d.text((20, top), title, TEXT, F["bold"])
            d.text((190, top), sub, MUTED, F["body"])
            y0, y1 = top + 26, top + 114
            d.rectangle((20, y0, W - 20, y1), fill=PANEL)
            for x in range(30, W - 40, 44):
                d.line((x, (y0 + y1) // 2, x + 22, (y0 + y1) // 2), fill=LINE, width=2)
            for c, car in enumerate(cars):
                x, y = car(t)
                if not 0 <= y <= LEN:
                    continue
                for i in dets[s].update(c, t, x, y):
                    hit[(s, c)] = i
                px, py = 20 + (W - 40) * y / LEN, y0 + (y1 - y0) * x / 7
                tr = trail.setdefault((s, c), [])
                tr.append((px, py))
                col = ALERT if (s, c) in hit else OK
                if len(tr) > 1:
                    d.line(tr[-30:], fill=col, width=3)
                l, r = max(22, px - 15), min(W - 22, px + 15)
                d.rounded_rectangle((l, py - 9, r, py + 9), 5, fill=col)
            i = next((v for k, v in hit.items() if k[0] == s), None)
            if i:
                msg = f"ALERT at {i.time_s:.1f} s, {i.speed_kmh:.0f} km/h"
                d.text((W - 20 - d.textlength(msg, F["bold"]), top), msg, ALERT, F["bold"])
        vw.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    vw.release()
    print({SCENES[s][0]: v.kind for (s, _), v in hit.items()})


if __name__ == "__main__":
    main(sys.argv[1])
