from __future__ import annotations


def severity_for_area(area: float, thresholds: dict) -> str:
    if area >= thresholds["critical_area"]: return "CRITICAL"
    if area >= thresholds["high_area"]: return "HIGH"
    if area >= thresholds["medium_area"]: return "MEDIUM"
    return "LOW"


def enrich_detection(detection: dict, thresholds: dict) -> dict:
    x, y, width, height = detection["bbox"]
    enriched = dict(detection)
    enriched.update({"severity": severity_for_area(detection["area"], thresholds), "width_px": width, "height_px": height, "relative_size": severity_for_area(detection["area"], thresholds).title()})
    return enriched
