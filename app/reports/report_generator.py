from __future__ import annotations

from collections import Counter


def pdf_report(records: list[dict]) -> bytes:
    """Create a compact, dependency-free PDF inspection summary."""
    summary = report_summary(records)
    lines = ["SMART POTHOLE INSPECTION REPORT", f"Total potholes: {summary['total']}", f"Priority: {summary['priority']}", f"Average confidence: {summary['average_confidence']:.1%}"]
    lines.extend(f"{severity.title()}: {summary['counts'][severity]}" for severity in ("CRITICAL", "HIGH", "MEDIUM", "LOW"))
    lines.append("Note: severity and road score are project estimates, not official standards.")
    escaped = [line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for line in lines]
    stream = "BT /F1 14 Tf 50 760 Td " + " ".join(f"({line}) Tj 0 -22 Td" for line in escaped) + " ET"
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream"]
    body = "%PDF-1.4\n"; offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(body.encode("latin-1"))); body += f"{index} 0 obj\n{obj}\nendobj\n"
    xref = len(body.encode("latin-1")); body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n" + "".join(f"{offset:010d} 00000 n \n" for offset in offsets[1:]) + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return body.encode("latin-1")


def report_summary(records: list[dict]) -> dict:
    counts = Counter(record["severity"] for record in records)
    average = sum(record["confidence"] for record in records) / len(records) if records else 0
    priority = "URGENT" if counts["CRITICAL"] or counts["HIGH"] >= 3 else "NORMAL"
    return {"total": len(records), "counts": counts, "average_confidence": average, "priority": priority}
