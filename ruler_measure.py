"""Calibration and object-length measurement helpers."""

import math
import cv2
import numpy as np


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


def point_to_point_distance_cm(start, end, cm_per_pixel):
    """Measure the Euclidean distance in centimeters between two image points."""
    start_x, start_y = _point_coordinates(start, "Start point")
    end_x, end_y = _point_coordinates(end, "End point")
    scale = _finite_number(cm_per_pixel, "Scale")
    if scale <= 0:
        raise ValueError("Scale must be greater than zero.")

    pixel_distance = math.dist((start_x, start_y), (end_x, end_y))
    if not math.isfinite(pixel_distance) or pixel_distance <= 0:
        raise ValueError("Measurement points must be different.")

    distance_cm = pixel_distance * scale
    if not math.isfinite(distance_cm) or distance_cm <= 0:
        raise ValueError("Measured distance must be a finite positive value.")
    return distance_cm


def _border_background_color(roi):
    """Estimate background color from a thin border strip around the ROI."""
    height, width = roi.shape[:2]
    margin = max(1, min(3, height // 10, width // 10))
    strips = [
        roi[:margin, :].reshape(-1, roi.shape[2]) if roi.ndim == 3 else roi[:margin, :].ravel(),
        roi[-margin:, :].reshape(-1, roi.shape[2]) if roi.ndim == 3 else roi[-margin:, :].ravel(),
        roi[:, :margin].reshape(-1, roi.shape[2]) if roi.ndim == 3 else roi[:, :margin].ravel(),
        roi[:, -margin:].reshape(-1, roi.shape[2]) if roi.ndim == 3 else roi[:, -margin:].ravel(),
    ]
    samples = np.concatenate(strips, axis=0)
    return np.median(samples, axis=0).astype(np.float32)


def oriented_object_length_px(frame_bgr, x1, y1, x2, y2):
    """
    Estimate the true major-axis pixel length of a possibly tilted object inside
    its bounding box using foreground contour minAreaRect, falling back cleanly
    to axis-aligned bounding box length when segmentation is unreliable.

    Returns (length_px, rotated_box_points_or_none, method_name).
    """
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise ValueError("Frame must be a non-empty image array.")
    if frame_bgr.ndim not in (2, 3):
        raise ValueError("Frame must be a 2D or 3D image array.")

    x1, y1, x2, y2 = (
        _finite_number(value, name)
        for value, name in ((x1, "x1"), (y1, "y1"), (x2, "x2"), (y2, "y2"))
    )
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive width and height.")

    axis_fallback = float(max(x2 - x1, y2 - y1))
    frame_h, frame_w = frame_bgr.shape[:2]
    ix1 = max(0, min(frame_w - 1, int(math.floor(x1))))
    iy1 = max(0, min(frame_h - 1, int(math.floor(y1))))
    ix2 = max(ix1 + 1, min(frame_w, int(math.ceil(x2))))
    iy2 = max(iy1 + 1, min(frame_h, int(math.ceil(y2))))

    roi_w = ix2 - ix1
    roi_h = iy2 - iy1
    if roi_w < 12 or roi_h < 12:
        return axis_fallback, None, "bbox"

    roi = frame_bgr[iy1:iy2, ix1:ix2]
    bg_color = _border_background_color(roi)

    if roi.ndim == 3:
        diff = np.linalg.norm(roi.astype(np.float32) - bg_color, axis=2)
    else:
        diff = np.abs(roi.astype(np.float32) - float(bg_color))

    max_diff = float(np.max(diff))
    if max_diff < 12.0:
        return axis_fallback, None, "bbox"

    norm_diff = np.clip((diff / max_diff) * 255.0, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(norm_diff, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel_close = np.ones((5, 5), np.uint8)
    kernel_open = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return axis_fallback, None, "bbox"

    largest = max(contours, key=cv2.contourArea)
    roi_area = float(roi_w * roi_h)
    if cv2.contourArea(largest) < 0.08 * roi_area:
        return axis_fallback, None, "bbox"

    rect = cv2.minAreaRect(largest)
    _, (rect_w, rect_h), _ = rect
    major_px = float(max(rect_w, rect_h))
    if not math.isfinite(major_px) or major_px < 0.35 * max(roi_w, roi_h):
        return axis_fallback, None, "bbox"

    box_pts = cv2.boxPoints(rect)
    box_pts[:, 0] += ix1
    box_pts[:, 1] += iy1
    frame_points = [(float(px), float(py)) for px, py in box_pts]
    return major_px, frame_points, "oriented"


def oriented_object_length_cm(frame_bgr, x1, y1, x2, y2, cm_per_pixel):
    """
    Estimate an object's length in centimeters using oriented contour fitting,
    falling back to bounding_box_length_cm when needed.

    Returns (length_cm, rotated_box_points_or_none, method_name).
    """
    scale = _finite_number(cm_per_pixel, "Scale")
    if scale <= 0:
        raise ValueError("Scale must be greater than zero.")

    length_px, rotated_box, method = oriented_object_length_px(
        frame_bgr, x1, y1, x2, y2
    )
    length_cm = length_px * scale
    if not math.isfinite(length_cm) or length_cm <= 0:
        raise ValueError("Measured length must be a finite positive value.")
    return length_cm, rotated_box, method


def auto_detect_ruler_points(detections):
    """
    Locate a detected 'Ruler' object and return two endpoints along its major
    axis for semi-automatic calibration, or None if no ruler was detected.
    """
    ruler_candidates = [
        det
        for det in detections
        if str(det.get("eng_label", "")).strip().lower() == "ruler"
    ]
    if not ruler_candidates:
        return None

    best = max(ruler_candidates, key=lambda det: float(det.get("conf", 0.0)))
    rotated_box = best.get("rotated_box")
    if rotated_box and len(rotated_box) == 4:
        pts = [(float(x), float(y)) for x, y in rotated_box]
        edges = [
            (pts[i], pts[(i + 1) % 4], math.dist(pts[i], pts[(i + 1) % 4]))
            for i in range(4)
        ]
        # Opposite short edges define the two ends along the major axis.
        shortest_idx = min(range(4), key=lambda idx: edges[idx][2])
        opposite_idx = (shortest_idx + 2) % 4
        p1a, p1b, _ = edges[shortest_idx]
        p2a, p2b, _ = edges[opposite_idx]
        start = ((p1a[0] + p1b[0]) / 2.0, (p1a[1] + p1b[1]) / 2.0)
        end = ((p2a[0] + p2b[0]) / 2.0, (p2a[1] + p2b[1]) / 2.0)
        if math.dist(start, end) > 0:
            return start, end

    x1 = float(best["x1"])
    y1 = float(best["y1"])
    x2 = float(best["x2"])
    y2 = float(best["y2"])
    if (x2 - x1) >= (y2 - y1):
        mid_y = (y1 + y2) / 2.0
        return (x1, mid_y), (x2, mid_y)
    mid_x = (x1 + x2) / 2.0
    return (mid_x, y1), (mid_x, y2)
