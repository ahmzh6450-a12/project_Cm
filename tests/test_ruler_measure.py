import unittest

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

    def test_rejects_zero_pixel_distance(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((5, 5), (5, 5), 30.0)

    def test_rejects_non_positive_reference_length(self):
        with self.assertRaises(ValueError):
            centimeters_per_pixel((0, 0), (10, 0), 0)

    def test_measures_longest_bounding_box_dimension(self):
        length = bounding_box_length_cm(10, 20, 110, 70, 0.25)

        self.assertEqual(length, 25.0)

    def test_rejects_non_positive_scale(self):
        with self.assertRaises(ValueError):
            bounding_box_length_cm(0, 0, 10, 5, 0)


if __name__ == "__main__":
    unittest.main()
