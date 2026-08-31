"""A transparent, conventional OpenCV baseline detector.

The supplied repository contained no prior OpenCV detection implementation. This
module is intentionally isolated so it can be replaced by the owner's original
algorithm later without changing the rest of the system.
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_potholes_opencv(frame: np.ndarray, min_area: int = 350) -> list[dict]:
    """Return dark, irregular road-surface regions as candidate potholes.

    This is a heuristic baseline, not a trained detector or calibrated confidence.
    """
    if frame is None or frame.size == 0:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Dark regions relative to local illumination; morphology consolidates texture.
    mask = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame.shape[0] * frame.shape[1]
    detections: list[dict] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > frame_area * 0.20:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        if not 0.15 <= aspect <= 6.5:
            continue
        fill_ratio = area / max(w * h, 1)
        confidence = round(float(min(0.85, 0.30 + area / frame_area * 18 + fill_ratio * 0.25)), 3)
        detections.append({"bbox": [x, y, w, h], "confidence": confidence, "area": area, "source": "OpenCV"})
    return detections
