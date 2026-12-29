import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ruler_measure import (
    bounding_box_length_cm,
    centimeters_per_pixel,
)


class RulerMeasureTests(unittest.TestCase):
    def test_default_reference_length_is_30_centimeters(self):
        scale = centimeters_per_pixel((0, 0), (300, 0))

        self.assertAlmostEqual(scale, 0.1)

    def test_calculates_centimeters_per_pixel_from_reference_points(self):
        scale = centimeters_per_pixel((0, 0), (300, 400), 30.0)

        self.assertAlmostEqual(scale, 0.06)

    def test_calculates_scale_for_custom_reference_length(self):
        scale = centimeters_per_pixel((10, 20), (210, 20), 25.0)

        self.assertAlmostEqual(scale, 0.125)

    def test_calculates_scale_from_fractional_click_coordinates(self):
        scale = centimeters_per_pixel((1.25, 2.5), (4.25, 6.5), 10.0)

        self.assertAlmostEqual(scale, 2.0)

    def test_rejects_calibration_points_with_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((0, 0, 0), (10, 0, 0))

    def test_rejects_non_numeric_or_non_finite_calibration_values(self):
        invalid_points = [
            (None, (10, 0)),
            ((0, 0), ("bad", 0)),
            ((0, 0), (float("inf"), 0)),
            ((0, 0), (float("nan"), 0)),
        ]
        for start, end in invalid_points:
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    centimeters_per_pixel(start, end)

    def test_rejects_zero_pixel_distance(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((5, 5), (5, 5), 30.0)

    def test_rejects_non_positive_reference_length(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((0, 0), (10, 0), 0)

    def test_rejects_non_numeric_or_non_finite_reference_length(self):
        for reference_length in ("invalid", float("nan"), float("inf")):
            with self.subTest(reference_length=reference_length):
                with self.assertRaises(ValueError):
                    centimeters_per_pixel((0, 0), (10, 0), reference_length)

    def test_rejects_boolean_calibration_values(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((False, 0), (10, 0))
        with self.assertRaises(ValueError):
            centimeters_per_pixel((0, 0), (10, 0), True)

    def test_rejects_calibration_distance_that_overflows(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((-1e308, 0), (1e308, 0), 30.0)

    def test_rejects_scale_that_underflows_to_zero(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((0, 0), (1e308, 0), 5e-324)

    def test_measures_longest_bounding_box_dimension(self):
        length = bounding_box_length_cm(10, 20, 110, 70, 0.25)

        self.assertEqual(length, 25.0)

    def test_measures_vertical_box_in_centimeters(self):
        length = bounding_box_length_cm(10, 20, 30, 120, 0.2)

        self.assertEqual(length, 20.0)

    def test_preserves_fractional_bounding_box_precision(self):
        length = bounding_box_length_cm(2.25, 10.1, 22.75, 20.1, 0.1)

        self.assertAlmostEqual(length, 2.05)

    def test_rejects_missing_or_non_finite_scale(self):
        for scale in (None, float("nan"), float("inf"), -0.1):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    bounding_box_length_cm(0, 0, 10, 5, scale)

    def test_rejects_degenerate_or_reversed_bounding_boxes(self):
        for box in ((1, 1, 1, 10), (1, 1, 10, 1), (10, 1, 1, 10)):
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    bounding_box_length_cm(*box, 0.1)

    def test_rejects_non_finite_bounding_box_coordinates(self):
        with self.assertRaises(ValueError):
            bounding_box_length_cm(0, 0, float("inf"), 5, 0.1)

    def test_rejects_measurement_that_overflows(self):
        with self.assertRaises(ValueError):
            bounding_box_length_cm(0, 0, 1e308, 1, 1e308)

    def test_rejects_boolean_as_measurement_input(self):
        with self.assertRaises(ValueError):
            bounding_box_length_cm(0, 0, 10, 5, True)

    def test_rejects_non_positive_scale(self):
        with self.assertRaises(ValueError):
            bounding_box_length_cm(0, 0, 10, 5, 0)


if __name__ == "__main__":
    unittest.main()
