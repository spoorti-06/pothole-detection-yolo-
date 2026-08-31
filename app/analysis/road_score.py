from __future__ import annotations


def road_condition_score(records: list[dict], settings: dict) -> tuple[int, str]:
    penalties = {"LOW": settings["low_penalty"], "MEDIUM": settings["medium_penalty"], "HIGH": settings["high_penalty"], "CRITICAL": settings["critical_penalty"]}
    score = max(0, round(settings["base_score"] - sum(penalties.get(record.get("severity"), 0) for record in records)))
    label = "Excellent" if score >= 90 else "Good" if score >= 75 else "Moderate" if score >= 50 else "Poor" if score >= 25 else "Critical"
    return score, label
