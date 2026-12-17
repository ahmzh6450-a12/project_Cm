import math


def _finite_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def _point_coordinates(point, name):
    if isinstance(point, (str, bytes)):
        raise ValueError(f"{name} must contain exactly two coordinates.")
    try:
        coordinates = tuple(point)
    except TypeError as exc:
        raise ValueError(f"{name} must contain exactly two coordinates.") from exc
    if len(coordinates) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates.")
    return tuple(
        _finite_number(coordinate, f"{name} coordinate")
        for coordinate in coordinates
    )


def centimeters_per_pixel(start, end, reference_length_cm=30.0):
    """Return the calibrated centimeter-per-pixel scale for two ruler points."""
    start_x, start_y = _point_coordinates(start, "Start point")
    end_x, end_y = _point_coordinates(end, "End point")
    reference_length_cm = _finite_number(reference_length_cm, "Reference length")
    if reference_length_cm <= 0:
        raise ValueError("Reference length must be greater than zero.")

    pixel_distance = math.dist((start_x, start_y), (end_x, end_y))
    if not math.isfinite(pixel_distance):
        raise ValueError("Calibration distance must be finite.")
    if pixel_distance <= 0:
        raise ValueError("Calibration points must be different.")

    scale = reference_length_cm / pixel_distance
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Calibration scale must be a finite positive value.")
    return scale


def bounding_box_length_cm(x1, y1, x2, y2, cm_per_pixel):
    """Estimate an object's length from its longest bounding-box dimension."""
    x1, y1, x2, y2, cm_per_pixel = (
        _finite_number(value, name)
        for value, name in (
            (x1, "x1"),
            (y1, "y1"),
            (x2, "x2"),
            (y2, "y2"),
            (cm_per_pixel, "Scale"),
        )
    )
    if cm_per_pixel <= 0:
        raise ValueError("Scale must be greater than zero.")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive width and height.")

    length_cm = max(x2 - x1, y2 - y1) * cm_per_pixel
    if not math.isfinite(length_cm) or length_cm <= 0:
        raise ValueError("Measured length must be a finite positive value.")
    return length_cm
