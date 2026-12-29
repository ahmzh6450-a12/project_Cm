import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import ImageFont

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from exporter import export_detections_csv, save_annotated_image
from labels_ar import is_noise_label, translate_label
from main import annotate_with_labels, try_read_training_map
from ruler_measure import auto_detect_ruler_points, oriented_object_length_cm
from settings_store import AppSettings, load_settings, save_settings


class OrientedMeasurementTests(unittest.TestCase):
    def test_measures_tilted_tool_closer_to_true_length_than_axis_bbox(self):
        # Create a clean white canvas with a dark 200x24 bar rotated 45 degrees.
        canvas = np.full((360, 360, 3), 245, dtype=np.uint8)
        rect = ((180.0, 180.0), (200.0, 24.0), 45.0)
        box = np.int32(cv2.boxPoints(rect))
        cv2.fillPoly(canvas, [box], (30, 30, 30))

        xs = box[:, 0]
        ys = box[:, 1]
        x1, y1, x2, y2 = float(xs.min() - 6), float(ys.min() - 6), float(xs.max() + 6), float(ys.max() + 6)

        scale = 0.1  # 10 px = 1 cm -> true length = 20.0 cm
        length_cm, rotated_box, method = oriented_object_length_cm(
            canvas, x1, y1, x2, y2, scale
        )

        self.assertEqual(method, "oriented")
        self.assertIsNotNone(rotated_box)
        self.assertEqual(len(rotated_box), 4)
        # Axis bbox at 45 deg is ~15.8 cm; oriented measurement should stay near 20.0 cm.
        self.assertTrue(math.isclose(length_cm, 20.0, abs_tol=1.2), f"Got {length_cm}")

    def test_falls_back_to_bbox_when_roi_is_uniform_or_tiny(self):
        canvas = np.full((100, 100, 3), 200, dtype=np.uint8)
        length_cm, rotated_box, method = oriented_object_length_cm(
            canvas, 10, 10, 70, 30, 0.5
        )
        self.assertEqual(method, "bbox")
        self.assertIsNone(rotated_box)
        self.assertAlmostEqual(length_cm, 30.0)

        tiny_length, tiny_box, tiny_method = oriented_object_length_cm(
            canvas, 10, 10, 18, 16, 0.5
        )
        self.assertEqual(tiny_method, "bbox")
        self.assertIsNone(tiny_box)
        self.assertAlmostEqual(tiny_length, 4.0)

    def test_auto_detect_ruler_points_uses_highest_confidence_ruler(self):
        detections = [
            {"eng_label": "Hammer", "conf": 0.9, "x1": 10, "y1": 10, "x2": 90, "y2": 40},
            {"eng_label": "Ruler", "conf": 0.4, "x1": 0, "y1": 0, "x2": 100, "y2": 20},
            {
                "eng_label": "Ruler",
                "conf": 0.85,
                "x1": 20,
                "y1": 50,
                "x2": 320,
                "y2": 80,
            },
        ]
        points = auto_detect_ruler_points(detections)
        self.assertIsNotNone(points)
        self.assertEqual(points[0], (20.0, 65.0))
        self.assertEqual(points[1], (320.0, 65.0))

    def test_auto_detect_ruler_points_handles_tilted_rotated_box(self):
        # 200x20 ruler tilted by 45 degrees centered at (200, 200)
        rect = ((200.0, 200.0), (200.0, 20.0), 45.0)
        pts = [(float(x), float(y)) for x, y in cv2.boxPoints(rect)]
        detections = [
            {
                "eng_label": "Ruler",
                "conf": 0.92,
                "x1": 100,
                "y1": 100,
                "x2": 300,
                "y2": 300,
                "rotated_box": pts,
            }
        ]
        points = auto_detect_ruler_points(detections)
        self.assertIsNotNone(points)
        self.assertAlmostEqual(math.dist(points[0], points[1]), 200.0, delta=1.0)


class LabelsAndMetricsTests(unittest.TestCase):
    def test_noise_filtering_and_translation(self):
        self.assertTrue(is_noise_label("0"))
        self.assertTrue(is_noise_label("1"))
        self.assertFalse(is_noise_label("Hammer"))
        self.assertEqual(translate_label("Hammer"), "مطرقة")
        self.assertEqual(translate_label("hammer"), "مطرقة")
        self.assertEqual(translate_label("Unknown Tool"), "Unknown Tool")

    def test_reads_training_metrics_from_training_artifacts(self):
        metrics = try_read_training_map()
        self.assertIsNotNone(metrics)
        self.assertIn("mAP50", metrics)
        self.assertIn("mAP50-95", metrics)


class ExporterAndSettingsTests(unittest.TestCase):
    def test_save_annotated_image_and_export_csv_with_arabic_paths(self):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        detections = [
            {
                "x1": 10,
                "y1": 15,
                "x2": 110,
                "y2": 55,
                "eng_label": "Hammer",
                "ar_label": "مطرقة",
                "conf": 0.88,
                "length_cm": 24.5,
                "measure_method": "oriented",
            }
        ]
        annotated = annotate_with_labels(img, detections, ImageFont.load_default())
        self.assertEqual(annotated.shape, img.shape)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "مخرجات"
            img_path = save_annotated_image(annotated, base / "نتيجة.png")
            self.assertTrue(img_path.is_file())
            self.assertGreater(img_path.stat().st_size, 0)

            csv_path = export_detections_csv(
                detections,
                base / "تقرير.csv",
                reference_length_cm=30.0,
                cm_per_pixel=0.1,
                source_name="sample.jpg",
            )
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][0], "مطرقة")
            self.assertEqual(rows[1][1], "Hammer")
            self.assertEqual(rows[1][3], "24.50")

    def test_settings_round_trip_and_corrupt_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "settings.json"
            original = AppSettings(
                reference_length_cm=25.0,
                confidence=0.4,
                camera_index=1,
                measurement_mode="bbox",
                filter_noise_classes=False,
                keep_calibration=True,
                saved_cm_per_pixel=0.05,
                saved_frame_size=[1280, 720],
            )
            save_settings(cfg_path, original)
            loaded = load_settings(cfg_path)
            self.assertEqual(loaded, original)

            cfg_path.write_text("{broken json", encoding="utf-8")
            fallback = load_settings(cfg_path)
            self.assertEqual(fallback, AppSettings())


if __name__ == "__main__":
    unittest.main()
