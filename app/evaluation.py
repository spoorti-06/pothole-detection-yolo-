"""Detector evaluation helpers. Metrics require labelled ground truth; never invent it."""
from __future__ import annotations

from .detection.hybrid_detector import _iou


def evaluate_boxes(predictions: list[dict], ground_truth: list[dict], iou_threshold: float = 0.5) -> dict[str, float | int]:
    """Calculate precision, recall, F1 and AP@50 from image-keyed boxes.

    Each dictionary must contain ``image_id`` and ``bbox``; predictions also need
    ``confidence``. The function follows confidence-ranked one-to-one matching.
    """
    ordered = sorted(predictions, key=lambda item: item.get("confidence", 1.0), reverse=True)
    matched: set[tuple[str, int]] = set()
    true_positive, false_positive = [], []
    for prediction in ordered:
        candidates = [(index, truth) for index, truth in enumerate(ground_truth) if truth["image_id"] == prediction["image_id"] and (truth["image_id"], index) not in matched]
        index, overlap = max(((index, _iou(prediction["bbox"], truth["bbox"])) for index, truth in candidates), key=lambda item: item[1], default=(-1, 0.0))
        hit = overlap >= iou_threshold
        if hit: matched.add((prediction["image_id"], index))
        true_positive.append(int(hit)); false_positive.append(int(not hit))
    tp, fp, fn = sum(true_positive), sum(false_positive), len(ground_truth) - sum(true_positive)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # Standard interpolated AP at the fixed IoU threshold.
    running_tp = running_fp = 0; points = []
    for hit, miss in zip(true_positive, false_positive):
        running_tp += hit; running_fp += miss
        points.append((running_tp / (running_tp + running_fp), running_tp / len(ground_truth) if ground_truth else 0.0))
    ap = sum(max((p for p, r in points if r >= level), default=0.0) for level in [index / 100 for index in range(101)]) / 101
    return {"precision": precision, "recall": recall, "f1": f1, "map50": ap, "true_positives": tp, "false_positives": fp, "false_negatives": fn}
