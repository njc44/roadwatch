"""Real clip, same detections, with and without the road-zone check. Also makes a sheet of every
vehicle measured inside the zone.

python scripts/zone_before_after.py road.mp4 configs/road_demo.json yolox_s.onnx compare.mp4 vehicles.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from PIL import Image, ImageDraw
from trackers import ByteTrackTracker

sys.path.insert(0, str(Path(__file__).parents[1]))
from roadwatch.config import CameraConfig
from roadwatch.detector import VehicleDetector
from roadwatch.pipeline import Pipeline
from roadwatch.render import ALERT, BG, MUTED, OK, TEXT, F, bgr


def panel(frame, result, bad, title, alerts, top, w):
    k = w / frame.shape[1]
    v = cv2.resize(frame, None, fx=k, fy=k)
    tags = []
    for c in result.vehicles:
        col = ALERT if c.track_id in bad else OK if c.speed_kmh else MUTED
        x1, y1, x2, y2 = (int(p * k) for p in c.box)
        cv2.rectangle(v, (x1, y1), (x2, y2), bgr(col), 2 if c.speed_kmh else 1, cv2.LINE_AA)
        if c.speed_kmh and c.speed_kmh > 20:
            tags.append((c.speed_kmh, x1, y1, col))
    img = Image.new("RGB", (w, v.shape[0] + 58), BG)
    img.paste(Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)), (0, 58))
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, TEXT, F["title"])
    d.text((10, 34), f"alerts so far: {alerts}     highest speed: {top:,.0f} km/h", MUTED, F["body"])
    used = []
    for s, x, y, col in sorted(tags, reverse=True):
        if any(abs(x - a) < 90 and abs(y - b) < 20 for a, b in used):
            continue  # skip labels that would overlap
        used.append((x, y))
        d.text((x, max(58, y + 38)), f"{s:,.0f} km/h", col, F["bold"], stroke_width=2, stroke_fill=BG)
    return np.array(img)


def main(video, config, model, out, sheet, w=560):
    info, cam, detect = sv.VideoInfo.from_video_path(video), CameraConfig.load(config), VehicleDetector(model)
    dets = {}

    def make(zone):
        tr = ByteTrackTracker(frame_rate=info.fps, track_activation_threshold=0.4)
        p = Pipeline(cam, lambda f: dets["now"], tr, info.resolution_wh)
        if not zone:
            p._measurable = lambda *a: True
        return dict(p=p, bad=set(), n=0, top=0.0)

    runs, best, writer = [make(False), make(True)], {}, None
    for n, frame in enumerate(sv.get_video_frames_generator(video)):
        dets["now"] = detect(frame)
        panels = []
        for r, title in zip(runs, ("Without the zone check", "With the zone check")):
            res = r["p"].process(frame, n / info.fps)
            r["n"] += len(res.incidents)
            r["bad"] |= {i.track_id for i in res.incidents}
            r["top"] = max([r["top"]] + [c.speed_kmh or 0 for c in res.vehicles])
            panels.append(panel(frame, res, r["bad"], title, r["n"], r["top"], w))
        for c in res.vehicles:  # res is the run with the check on
            if c.road and c.speed_kmh:
                s = best.setdefault(c.track_id, {"speeds": []})
                s["speeds"].append(c.speed_kmh)
                x1, y1, x2, y2 = (max(0, int(b)) for b in c.box)
                s["crop"] = frame[y1:y2, x1:x2].copy()
        both = np.hstack([panels[0], np.full((panels[0].shape[0], 12, 3), BG, np.uint8), panels[1]])
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), info.fps, both.shape[1::-1])
        writer.write(cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
    writer.release()

    img = Image.new("RGB", (4 * 285 + 15, -(-len(best) // 4) * 235 + 50), BG)
    d = ImageDraw.Draw(img)
    d.text((15, 14), "Every vehicle measured in the demo clip", TEXT, F["title"])
    for k, (tid, s) in enumerate(sorted(best.items())):
        x, y = 15 + (k % 4) * 285, 50 + (k // 4) * 235
        crop = Image.fromarray(cv2.cvtColor(s["crop"], cv2.COLOR_BGR2RGB))
        z = min(270 / crop.width, 180 / crop.height)
        crop = crop.resize((int(crop.width * z), int(crop.height * z)), Image.LANCZOS)
        img.paste(crop, (x, y))
        col = ALERT if tid in runs[1]["bad"] else OK
        d.text((x, y + 184), f"#{tid}  median ~{np.median(s['speeds']):.0f} km/h", col, F["bold"])
        d.text((x, y + 203), f"readings {min(s['speeds']):.0f} to {max(s['speeds']):.0f}", MUTED, F["small"])
    img.save(sheet, quality=90)
    print([(r["n"], round(r["top"])) for r in runs], len(best))


if __name__ == "__main__":
    main(*sys.argv[1:6])
