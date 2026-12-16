import math


def centimeters_per_pixel(start, end, reference_length_cm=30.0):
    """Return the calibrated centimeter-per-pixel scale for two ruler points."""
    coordinates = (*start, *end, reference_length_cm)
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Calibration coordinates and reference length must be finite.")
    if reference_length_cm <= 0:
        raise ValueError("Reference length must be greater than zero.")

    pixel_distance = math.dist(start, end)
    if pixel_distance <= 0:
        raise ValueError("Calibration points must be different.")

    return reference_length_cm / pixel_distance


def bounding_box_length_cm(x1, y1, x2, y2, cm_per_pixel):
    """Estimate an object's length from its longest bounding-box dimension."""
    values = (x1, y1, x2, y2, cm_per_pixel)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Bounding-box coordinates and scale must be finite.")
    if cm_per_pixel <= 0:
        raise ValueError("Scale must be greater than zero.")

    return max(abs(x2 - x1), abs(y2 - y1)) * cm_per_pixel
