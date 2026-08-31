from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics import YOLO


class YOLODetector:
    def __init__(self, model_path: str, device: str = "auto") -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"YOLO model was not found: {model_path}")
        self.model = YOLO(model_path)
        self.device = None if device == "auto" else device

    def detect(self, frame: np.ndarray, confidence: float, iou: float, image_size: int) -> list[dict]:
        results = self.model.predict(frame, conf=confidence, iou=iou, imgsz=image_size, device=self.device, verbose=False)
        boxes = results[0].boxes
        detections: list[dict] = []
        if boxes is None:
            return detections
        for box in boxes:
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            width, height = max(0, x2 - x1), max(0, y2 - y1)
            detections.append({
                "bbox": [x1, y1, width, height],
                "confidence": round(float(box.conf[0]), 3),
                "area": float(width * height),
                "source": "YOLO",
            })
        return detections
