"""YOLOX (Apache-2.0) vehicle detector on ONNX Runtime. Runs offline on CPU."""
import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO ids


class VehicleDetector:
    def __init__(self, path, confidence=0.35, iou=0.5):
        self.session = ort.InferenceSession(path, providers=ort.get_available_providers())
        self.input = self.session.get_inputs()[0]
        self.size = self.input.shape[2]
        self.confidence, self.iou = confidence, iou
        grids, strides = [], []
        for s in (8, 16, 32):
            n = self.size // s
            yy, xx = np.mgrid[:n, :n]
            grids.append(np.stack([xx, yy], 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def __call__(self, frame):
        scale = min(self.size / frame.shape[0], self.size / frame.shape[1])
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[: small.shape[0], : small.shape[1]] = small
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.input.name: blob})[0][0]
        centre = (out[:, :2] + self.grid) * self.stride
        wh = np.exp(out[:, 2:4]) * self.stride
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        conf = scores.max(1)
        keep = (conf > self.confidence) & np.isin(cls, list(VEHICLES))
        boxes = np.concatenate([centre - wh / 2, centre + wh / 2], 1)[keep] / scale
        det = sv.Detections(boxes.astype(np.float32), confidence=conf[keep], class_id=cls[keep])
        return det.with_nms(self.iou, class_agnostic=True)
