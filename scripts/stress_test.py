"""Compares detections on degraded copies of a clip with the clean clip.

python scripts/stress_test.py road.mp4 yolox_s.onnx stress.jpg

This measures agreement with the clean run, not accuracy against hand labels.
The effects are artificial and easier than real night or rain footage.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1]))
from roadwatch.detector import VehicleDetector
from roadwatch.render import BG, MUTED, OK, TEXT, F, bgr

rng = np.random.default_rng(0)


def dark(f):
    noise = rng.normal(0, 6, f.shape)
    return np.clip((f / 255.0) ** 1.6 * 70 + noise, 0, 255).astype(np.uint8)


def rain(f):
    layer = np.zeros(f.shape[:2], np.uint8)
    for x, y in zip(rng.integers(0, f.shape[1], 500), rng.integers(0, f.shape[0], 500)):
        cv2.line(layer, (int(x), int(y)), (int(x) - 3, int(y) + 14), 190, 1)
    hazy = cv2.addWeighted(f, 0.65, np.full_like(f, 150), 0.35, 0)
    return cv2.add(hazy, cv2.merge([layer // 2] * 3))


def fog(f):
    return cv2.addWeighted(f, 0.3, np.full_like(f, 200), 0.7, 0)


CONDITIONS = {
    "Clean": lambda f: f,
    "Dark and noisy": dark,
    "Rain streaks and haze": rain,
    "Heavy fog": fog,
    "Out of focus": lambda f: cv2.GaussianBlur(f, (0, 0), 3),
    "Low resolution (160 px wide)": lambda f: cv2.resize(
        cv2.resize(f, (160, 160 * f.shape[0] // f.shape[1])), f.shape[1::-1]),
}


def main(video, model, out, step=6, show_at=80):
    detect = VehicleDetector(model)
    found = {k: 0 for k in CONDITIONS}
    total, tiles = 0, {}
    for n, frame in enumerate(sv.get_video_frames_generator(video)):
        if n % step and n != show_at:
            continue
        clean = detect(frame)
        if n % step == 0:
            total += len(clean)
        for name, fx in CONDITIONS.items():
            img = fx(frame)
            det = clean if name == "Clean" else detect(img)
            if n % step == 0 and len(clean) and len(det):
                iou = sv.box_iou_batch(clean.xyxy, det.xyxy)
                while iou.size and iou.max() >= 0.5:  # one-to-one matching
                    i, j = np.unravel_index(iou.argmax(), iou.shape)
                    iou[i], iou[:, j] = 0, 0
                    found[name] += 1
            if n == show_at:
                big = cv2.resize(img, None, fx=0.9, fy=0.9)
                for b in (det.xyxy * 0.9).astype(int):
                    cv2.rectangle(big, tuple(map(int, b[:2])), tuple(map(int, b[2:])), bgr(OK), 2, cv2.LINE_AA)
                tiles[name] = big
    h, w = tiles["Clean"].shape[:2]
    sheet = Image.new("RGB", (2 * w + 30, 3 * (h + 40) + 10), BG)
    d = ImageDraw.Draw(sheet)
    for k, (name, t) in enumerate(tiles.items()):
        x, y = 10 + (k % 2) * (w + 10), 8 + (k // 2) * (h + 40)
        d.text((x, y + 6), name, TEXT, F["bold"])
        pct = "reference" if name == "Clean" else f"{100 * found[name] / total:.0f}% of clean detections kept"
        d.text((x + w - d.textlength(pct, F["body"]), y + 6), pct, MUTED, F["body"])
        sheet.paste(Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)), (x, y + 30))
    sheet.save(out, quality=88)
    print(total, {k: round(100 * v / total) for k, v in found.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
