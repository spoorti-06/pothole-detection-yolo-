import os
import tempfile
import unittest

from app.analysis.road_score import road_condition_score
from app.analysis.severity import severity_for_area
from app.database.database import PotholeDatabase
from app.evaluation import evaluate_boxes
from app.reports import pdf_report


class CoreTests(unittest.TestCase):
    def test_severity_thresholds(self):
        thresholds = {"medium_area": 100, "high_area": 200, "critical_area": 300}
        self.assertEqual(severity_for_area(99, thresholds), "LOW")
        self.assertEqual(severity_for_area(250, thresholds), "HIGH")

    def test_database_lifecycle(self):
        file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        file.close()
        try:
            database = PotholeDatabase(file.name)
            record_id = database.add_detection({"severity": "LOW", "confidence": 0.6, "width_px": 20, "height_px": 10, "area": 200, "source": "OpenCV"})
            database.update_status(record_id, "Verified")
            self.assertEqual(database.records()[0]["status"], "Verified")
        finally:
            os.unlink(file.name)

    def test_road_score(self):
        score, label = road_condition_score([{"severity": "CRITICAL"}], {"base_score": 100, "low_penalty": 2, "medium_penalty": 5, "high_penalty": 10, "critical_penalty": 20})
        self.assertEqual((score, label), (80, "Good"))

    def test_evaluation_and_pdf(self):
        predictions = [{"image_id": "road.jpg", "bbox": [0, 0, 10, 10], "confidence": 0.9}]
        truths = [{"image_id": "road.jpg", "bbox": [0, 0, 10, 10]}]
        self.assertEqual(evaluate_boxes(predictions, truths)["f1"], 1.0)
        self.assertTrue(pdf_report([]).startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
