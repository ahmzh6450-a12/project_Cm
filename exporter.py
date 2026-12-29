"""Export helpers for saving annotated images and detection CSV reports."""

import csv
from pathlib import Path

import cv2
import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def save_annotated_image(image_bgr, output_path):
    """Save an OpenCV BGR image safely to paths containing Unicode characters."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("No annotated image is available to save.")

    target = Path(output_path)
    ext = target.suffix.lower() or ".png"
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {ext}")

    target.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(ext, image_bgr)
    if not ok:
        raise OSError(f"Failed to encode image as {ext}.")

    target.write_bytes(encoded.tobytes())
    return target


def export_detections_csv(
    detections,
    output_path,
    reference_length_cm=None,
    cm_per_pixel=None,
    source_name=None,
):
    """Export tool detection and length measurement results to UTF-8-SIG CSV."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    headers = [
        "الاسم بالعربي",
        "الاسم بالإنجليزي",
        "نسبة الثقة (%)",
        "الطول (سم)",
        "طريقة القياس",
        "x1",
        "y1",
        "x2",
        "y2",
        "المصدر",
        "طول المسطرة المرجعي (سم)",
        "معامل المعايرة (سم/بكسل)",
    ]

    with target.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for det in detections:
            length_val = (
                f"{det['length_cm']:.2f}" if "length_cm" in det else ""
            )
            method = det.get("measure_method", "")
            writer.writerow(
                [
                    det.get("ar_label", ""),
                    det.get("eng_label", ""),
                    f"{float(det.get('conf', 0.0)) * 100:.1f}",
                    length_val,
                    method,
                    det.get("x1", ""),
                    det.get("y1", ""),
                    det.get("x2", ""),
                    det.get("y2", ""),
                    source_name or "",
                    f"{reference_length_cm:g}" if reference_length_cm is not None else "",
                    f"{cm_per_pixel:.6f}" if cm_per_pixel is not None else "",
                ]
            )

    return target
