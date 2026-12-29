"""python -m roadwatch.run --video clip.mp4 --config configs/camera.json --model yolox_s.onnx"""
import argparse
import json
import time
from pathlib import Path

import cv2
import supervision as sv
from trackers import ByteTrackTracker

from .config import CameraConfig
from .detector import VehicleDetector
from .pipeline import Pipeline
from .render import Dashboard
from .report import build_agent
from .worker import ReportWorker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--model", default="yolox_s.onnx")
    p.add_argument("--out", default="out")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    info = sv.VideoInfo.from_video_path(a.video)
    camera = CameraConfig.load(a.config)
    tracker = ByteTrackTracker(frame_rate=info.fps, track_activation_threshold=0.4)
    pipeline = Pipeline(camera, VehicleDetector(a.model), tracker, info.resolution_wh)
    view = Dashboard(camera, info.resolution_wh,
                     f"limit {camera.rules.speed_limit_kmh:.0f} km/h"
                     + ("" if camera.calibrated else "     calibration: estimated"))
    worker = ReportWorker(build_agent())
    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, view.size)

    start, n = time.time(), 0
    for n, frame in enumerate(sv.get_video_frames_generator(a.video), 1):
        result = pipeline.process(frame, (n - 1) / info.fps)
        shown = view.draw(frame, result)
        writer.write(shown)
        for inc in result.incidents:
            cv2.imwrite(str(out / f"{inc.kind}_{inc.track_id}.jpg"), shown)
            worker.submit(inc)
    writer.release()
    elapsed = time.time() - start
    reports = worker.close()
    (out / "incidents.json").write_text(json.dumps(reports, indent=2))
    for r in reports:
        print(r["report"])
    print(f"{len(reports)} incidents, {n} frames, {n / elapsed:.1f} fps")


if __name__ == "__main__":
    main()
