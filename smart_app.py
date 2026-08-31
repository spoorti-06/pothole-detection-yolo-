"""Streamlit interface for the Smart Pothole Detection & Road Monitoring System."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from app.analysis import enrich_detection, road_condition_score
from app.config import load_config
from app.database import PotholeDatabase, VALID_STATUSES
from app.detection import YOLODetector, detect_potholes_opencv
from app.detection.hybrid_detector import combine_detections
from app.evaluation import evaluate_boxes
from app.reports import pdf_report, report_summary
from app.tracking import IoUTracker

st.set_page_config(page_title="Smart Pothole Monitoring", page_icon="🛣️", layout="wide")
CONFIG = load_config()
DB = PotholeDatabase(CONFIG["storage"]["database_path"])
Path(CONFIG["storage"]["output_directory"]).mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner="Loading YOLO model…")
def get_yolo(model_path: str, device: str) -> YOLODetector:
    return YOLODetector(model_path, device)


def detect(frame, mode: str, confidence: float, iou: float, image_size: int) -> list[dict]:
    opencv = detect_potholes_opencv(frame)
    if mode == "OpenCV":
        raw = opencv
    else:
        yolo = get_yolo(CONFIG["detector"]["model_path"], CONFIG["detector"]["device"]).detect(frame, confidence, iou, image_size)
        raw = yolo if mode == "YOLO" else combine_detections(opencv, yolo)
    return [enrich_detection(item, CONFIG["severity"]) for item in raw]


def annotate(frame, detections: list[dict]):
    result = frame.copy()
    colors = {"LOW": (57, 188, 104), "MEDIUM": (0, 195, 255), "HIGH": (0, 119, 255), "CRITICAL": (0, 0, 235)}
    for item in detections:
        x, y, width, height = item["bbox"]
        color = colors[item["severity"]]
        cv2.rectangle(result, (x, y), (x + width, y + height), color, 2)
        tracking = f" #{item['tracking_id']}" if "tracking_id" in item else ""
        label = f"{item['source']}{tracking} | {item['severity']} | {item['confidence']:.0%}"
        cv2.putText(result, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)
    return result


def selected_gps():
    if st.session_state.get("gps_enabled"):
        return st.session_state.get("latitude"), st.session_state.get("longitude")
    return None, None


def save_records(detections: list[dict], source: str, image_path=None):
    latitude, longitude = selected_gps()
    for detection in detections:
        DB.add_detection(detection, latitude, longitude, source, image_path)


def metrics(records: list[dict]):
    counts = {severity: sum(record["severity"] == severity for record in records) for severity in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
    score, label = road_condition_score(records, CONFIG["road_score"])
    columns = st.columns(6)
    columns[0].metric("Total potholes", len(records))
    columns[1].metric("Critical", counts["CRITICAL"])
    columns[2].metric("High", counts["HIGH"])
    columns[3].metric("Medium", counts["MEDIUM"])
    columns[4].metric("Resolved", sum(record["status"] == "Resolved" for record in records))
    columns[5].metric("Road score", f"{score}/100", label)


def detection_controls():
    with st.sidebar:
        st.header("Detection controls")
        mode = st.selectbox("Detection mode", ["OpenCV", "YOLO", "Hybrid"], index=["OpenCV", "YOLO", "Hybrid"].index(CONFIG["detector"]["mode"].upper().replace("OPENCV", "OpenCV").replace("YOLO", "YOLO").replace("HYBRID", "Hybrid")) if CONFIG["detector"]["mode"] in ("opencv", "yolo", "hybrid") else 1)
        confidence = st.slider("YOLO confidence", 0.05, 1.0, float(CONFIG["detector"]["confidence_threshold"]), 0.05)
        iou = st.slider("YOLO IoU", 0.05, 1.0, float(CONFIG["detector"]["iou_threshold"]), 0.05)
        image_size = st.select_slider("Inference resolution", options=[416, 640, 768, 960], value=int(CONFIG["detector"]["image_size"]))
        st.divider(); st.subheader("Optional GPS")
        st.session_state.gps_enabled = st.toggle("Attach manual location", value=False)
        if st.session_state.gps_enabled:
            st.session_state.latitude = st.number_input("Latitude", format="%.6f")
            st.session_state.longitude = st.number_input("Longitude", format="%.6f")
        st.caption("Image-only severity and size are pixel-based estimates; depth and physical measurements need calibration or depth sensors.")
    return mode, confidence, iou, image_size


def image_page(mode, confidence, iou, image_size):
    st.header("Image detection")
    upload = st.file_uploader("Upload JPG, JPEG, or PNG", type=["jpg", "jpeg", "png"], key="image")
    if upload and st.button("Analyse image", type="primary"):
        data = cv2.imdecode(__import__("numpy").frombuffer(upload.getvalue(), __import__("numpy").uint8), cv2.IMREAD_COLOR)
        if data is None:
            st.error("The selected image could not be decoded."); return
        started = time.perf_counter(); detections = detect(data, mode, confidence, iou, image_size); elapsed = time.perf_counter() - started
        annotated = annotate(data, detections)
        st.session_state.image_result = (annotated, detections, upload.name, elapsed)
        save_records(detections, upload.name)
    if result := st.session_state.get("image_result"):
        annotated, detections, name, elapsed = result
        first, second = st.columns([2, 1]); first.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Processed: {name}")
        second.metric("Detections", len(detections)); second.metric("Inference time", f"{elapsed * 1000:.0f} ms")
        second.dataframe(pd.DataFrame(detections), use_container_width=True, hide_index=True)
        ok, encoded = cv2.imencode(".jpg", annotated)
        if ok: st.download_button("Download annotated image", encoded.tobytes(), "pothole_detection.jpg", "image/jpeg")


def video_page(mode, confidence, iou, image_size):
    st.header("Video detection & tracking")
    upload = st.file_uploader("Upload MP4, AVI, MOV, or MKV", type=["mp4", "avi", "mov", "mkv"], key="video")
    if upload and st.button("Detect and track", type="primary"):
        input_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix); input_file.write(upload.getvalue()); input_file.close()
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4"); output_file.close()
        capture = cv2.VideoCapture(input_file.name)
        if not capture.isOpened(): st.error("This video could not be opened."); return
        fps = capture.get(cv2.CAP_PROP_FPS) or 25; width, height = int(capture.get(3)), int(capture.get(4)); total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        writer = cv2.VideoWriter(output_file.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        tracker, unique, frame_number, timings = IoUTracker(), set(), 0, []
        progress = st.progress(0); status = st.empty()
        while True:
            ok, frame = capture.read()
            if not ok: break
            started = time.perf_counter(); detections = tracker.update(detect(frame, mode, confidence, iou, image_size)); timings.append(time.perf_counter() - started)
            unique.update(item["tracking_id"] for item in detections)
            writer.write(annotate(frame, detections)); frame_number += 1
            progress.progress(min(frame_number / total, 1.0) if total else 0); status.caption(f"Frame {frame_number}/{total or '?'} · visible {len(detections)} · unique {len(unique)}")
        capture.release(); writer.release(); progress.progress(1.0)
        st.session_state.video_result = (Path(output_file.name).read_bytes(), len(unique), sum(timings) / max(len(timings), 1), upload.name)
        st.success(f"Complete: {len(unique)} unique tracked potholes.")
    if result := st.session_state.get("video_result"):
        video, unique, avg, name = result; st.video(video); a, b = st.columns(2); a.metric("Unique potholes", unique); b.metric("Mean frame inference", f"{avg * 1000:.0f} ms")
        st.download_button("Download processed video", video, "pothole_detection.mp4", "video/mp4")


def records_page():
    st.header("Pothole records")
    status = st.selectbox("Filter status", ["All", *VALID_STATUSES]); records = DB.records(status); st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
    if records:
        selected = st.selectbox("Record ID", [record["id"] for record in records])
        new_status = st.selectbox("Update status", VALID_STATUSES)
        first, second = st.columns(2)
        if first.button("Save status"): DB.update_status(selected, new_status); st.rerun()
        if second.button("Delete record", type="secondary"): DB.delete(selected); st.rerun()


def analytics_page(records):
    st.header("Analytics")
    if not records: st.info("No records yet. Run image or video detection first."); return
    dataframe = pd.DataFrame(records); left, right = st.columns(2)
    left.subheader("Potholes by severity"); left.bar_chart(dataframe["severity"].value_counts())
    right.subheader("Detection confidence"); right.bar_chart(dataframe["confidence"])
    st.subheader("Status distribution"); st.bar_chart(dataframe["status"].value_counts())


def map_page(records):
    st.header("Pothole map")
    located = [record for record in records if record["latitude"] is not None and record["longitude"] is not None]
    if not located: st.info("Mapping is unavailable until a real manual or device GPS location is attached to a detection."); return
    locations = pd.DataFrame(located).rename(columns={"latitude": "lat", "longitude": "lon"})
    st.map(locations[["lat", "lon"]]); st.dataframe(locations[["id", "severity", "confidence", "status", "lat", "lon", "timestamp"]], hide_index=True, use_container_width=True)


def reports_page(records):
    st.header("Inspection report")
    summary = report_summary(records); st.metric("Recommended priority", summary["priority"]); st.write(f"Total: {summary['total']} · Average confidence: {summary['average_confidence']:.1%}")
    st.write(dict(summary["counts"]))
    if records:
        data = pd.DataFrame(records)
        st.download_button("Export CSV", data.to_csv(index=False).encode(), "pothole_report.csv", "text/csv")
        from io import BytesIO
        workbook = BytesIO()
        with pd.ExcelWriter(workbook, engine="openpyxl") as writer: data.to_excel(writer, index=False, sheet_name="Potholes")
        st.download_button("Export Excel", workbook.getvalue(), "pothole_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Export PDF summary", pdf_report(records), "pothole_inspection_report.pdf", "application/pdf")


def evaluation_page():
    st.header("Model evaluation")
    st.caption("Upload labelled ground truth and detector predictions to calculate actual metrics. No metrics are fabricated when labels are unavailable.")
    prediction_file = st.file_uploader("Predictions CSV", type="csv", key="predictions")
    truth_file = st.file_uploader("Ground-truth CSV", type="csv", key="ground_truth")
    st.code("Required columns: image_id,x,y,width,height   (plus confidence for predictions)", language="text")
    if prediction_file and truth_file and st.button("Calculate evaluation metrics"):
        try:
            predictions, truths = pd.read_csv(prediction_file), pd.read_csv(truth_file)
            required = {"image_id", "x", "y", "width", "height"}
            if not required.issubset(predictions.columns) or not required.issubset(truths.columns): raise ValueError("Both CSV files must include image_id, x, y, width, and height.")
            if "confidence" not in predictions: raise ValueError("Predictions CSV must include confidence.")
            as_boxes = lambda frame, predicted=False: [{"image_id": str(row.image_id), "bbox": [int(row.x), int(row.y), int(row.width), int(row.height)], **({"confidence": float(row.confidence)} if predicted else {})} for row in frame.itertuples()]
            result = evaluate_boxes(as_boxes(predictions, True), as_boxes(truths), iou)
            columns = st.columns(4)
            for column, (name, value) in zip(columns, [("Precision", result["precision"]), ("Recall", result["recall"]), ("F1", result["f1"]), ("mAP@50", result["map50"])]): column.metric(name, f"{value:.1%}")
            st.json({key: value for key, value in result.items() if key.endswith("positives") or key == "false_negatives"})
        except (ValueError, pd.errors.ParserError) as error: st.error(f"Evaluation could not run: {error}")


mode, confidence, iou, image_size = detection_controls()
st.sidebar.title("🛣️ Smart Pothole Monitoring")
page = st.sidebar.radio("Navigation", ["Dashboard", "Image Detection", "Video Detection", "Live Camera", "Pothole Map", "Records", "Analytics", "Reports", "Model Evaluation", "Settings"])
records = DB.records()
if page == "Dashboard":
    st.title("Road condition command centre"); metrics(records); st.caption("Project-defined road score — not an official road-quality standard.")
elif page == "Image Detection": image_page(mode, confidence, iou, image_size)
elif page == "Video Detection": video_page(mode, confidence, iou, image_size)
elif page == "Live Camera":
    st.header("Live camera capture"); shot = st.camera_input("Capture a road frame")
    if shot:
        data = cv2.imdecode(__import__("numpy").frombuffer(shot.getvalue(), __import__("numpy").uint8), cv2.IMREAD_COLOR)
        detections = detect(data, mode, confidence, iou, image_size); save_records(detections, "camera capture"); st.image(cv2.cvtColor(annotate(data, detections), cv2.COLOR_BGR2RGB)); st.metric("Potholes visible", len(detections))
elif page == "Pothole Map": map_page(records)
elif page == "Records": records_page()
elif page == "Analytics": analytics_page(records)
elif page == "Reports": reports_page(records)
elif page == "Model Evaluation": evaluation_page()
else:
    st.header("Settings"); st.json(CONFIG); st.info("Edit config.yaml to change persistent model, severity, database, and road-score settings. GPU selection falls back to the device supported by Ultralytics.")
