from __future__ import annotations

from .opencv_detector import detect_potholes_opencv


def _iou(first: list[int], second: list[int]) -> float:
    ax, ay, aw, ah = first; bx, by, bw, bh = second
    left, top, right, bottom = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
    overlap = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - overlap
    return overlap / union if union else 0.0


def combine_detections(opencv: list[dict], yolo: list[dict], min_iou: float = 0.20) -> list[dict]:
    """Prefer corroborated detections; keep high-confidence YOLO detections."""
    combined: list[dict] = []
    used: set[int] = set()
    for yolo_detection in yolo:
        match = next((index for index, candidate in enumerate(opencv) if index not in used and _iou(yolo_detection["bbox"], candidate["bbox"]) >= min_iou), None)
        if match is not None:
            used.add(match)
            result = dict(yolo_detection)
            result["source"] = "Hybrid"
            result["confidence"] = round((yolo_detection["confidence"] + opencv[match]["confidence"]) / 2, 3)
            combined.append(result)
        elif yolo_detection["confidence"] >= 0.65:
            combined.append(yolo_detection)
    return combined
