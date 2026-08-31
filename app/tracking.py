from __future__ import annotations

from .detection.hybrid_detector import _iou


class IoUTracker:
    """Small dependency-free tracker for stable per-video pothole IDs."""
    def __init__(self, match_iou: float = 0.25, max_missed: int = 20) -> None:
        self.match_iou, self.max_missed, self.next_id = match_iou, max_missed, 1
        self.tracks: dict[int, dict] = {}

    def update(self, detections: list[dict]) -> list[dict]:
        unmatched = set(self.tracks)
        for detection in detections:
            matches = [(track_id, _iou(detection["bbox"], track["bbox"])) for track_id, track in self.tracks.items() if track_id in unmatched]
            track_id, score = max(matches, key=lambda item: item[1], default=(None, 0.0))
            if track_id is not None and score >= self.match_iou:
                unmatched.discard(track_id)
                self.tracks[track_id].update(bbox=detection["bbox"], missed=0)
            else:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {"bbox": detection["bbox"], "missed": 0}
            detection["tracking_id"] = track_id
        for track_id in unmatched:
            self.tracks[track_id]["missed"] += 1
            if self.tracks[track_id]["missed"] > self.max_missed:
                del self.tracks[track_id]
        return detections
