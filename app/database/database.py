from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


VALID_STATUSES = ("Detected", "Verified", "Reported", "Under Repair", "Resolved", "False Positive")


class PotholeDatabase:
    def __init__(self, database_path: str) -> None:
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self.path = database_path
        self.initialize()

    def _connection(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS potholes (
                id INTEGER PRIMARY KEY AUTOINCREMENT, latitude REAL, longitude REAL,
                timestamp TEXT NOT NULL, severity TEXT NOT NULL, confidence REAL NOT NULL,
                width_px INTEGER, height_px INTEGER, area REAL, detector_type TEXT,
                image_path TEXT, video_source TEXT, status TEXT NOT NULL DEFAULT 'Detected',
                tracking_id INTEGER, feedback TEXT)""")

    def add_detection(self, detection: dict, latitude=None, longitude=None, video_source=None, image_path=None) -> int:
        with self._connection() as connection:
            cursor = connection.execute("""INSERT INTO potholes
                (latitude,longitude,timestamp,severity,confidence,width_px,height_px,area,detector_type,image_path,video_source,status,tracking_id)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                latitude, longitude, datetime.now(timezone.utc).isoformat(), detection["severity"], detection["confidence"],
                detection["width_px"], detection["height_px"], detection["area"], detection["source"], image_path, video_source,
                "Detected", detection.get("tracking_id")))
            return cursor.lastrowid

    def records(self, status: str | None = None) -> list[dict]:
        query, params = "SELECT * FROM potholes", []
        if status and status != "All": query += " WHERE status=?"; params.append(status)
        query += " ORDER BY id DESC"
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def update_status(self, record_id: int, status: str) -> None:
        if status not in VALID_STATUSES: raise ValueError("Invalid pothole status")
        with self._connection() as connection: connection.execute("UPDATE potholes SET status=? WHERE id=?", (status, record_id))

    def delete(self, record_id: int) -> None:
        with self._connection() as connection: connection.execute("DELETE FROM potholes WHERE id=?", (record_id,))
