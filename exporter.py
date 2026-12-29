"""Export helpers for saving annotated images and detection CSV reports."""

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})

CSV_HEADERS = [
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


def _detection_row(det, source_name, reference_length_cm, cm_per_pixel):
    length_val = f"{det['length_cm']:.2f}" if "length_cm" in det else ""
    return [
        det.get("ar_label", ""),
        det.get("eng_label", ""),
        f"{float(det.get('conf', 0.0)) * 100:.1f}",
        length_val,
        det.get("measure_method", ""),
        det.get("x1", ""),
        det.get("y1", ""),
        det.get("x2", ""),
        det.get("y2", ""),
        source_name or "",
        f"{reference_length_cm:g}" if reference_length_cm is not None else "",
        f"{cm_per_pixel:.6f}" if cm_per_pixel is not None else "",
    ]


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

    with target.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)
        for det in detections:
            writer.writerow(
                _detection_row(det, source_name, reference_length_cm, cm_per_pixel)
            )

    return target


def export_all_snapshots_csv(snapshots, output_path, reference_length_cm=None):
    """Export every detection across all captured session snapshots into one CSV."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["وقت اللقطة", *CSV_HEADERS])
        for snap in snapshots:
            snap_time = snap.get("time", "")
            src = snap.get("source_name")
            scale = snap.get("cm_per_pixel")
            for det in snap.get("detections", ()):
                writer.writerow(
                    [
                        snap_time,
                        *_detection_row(det, src, reference_length_cm, scale),
                    ]
                )

    return target


def auto_save_snapshot(annotated_bgr, detections, export_dir: Path, source_name=None, reference_length_cm=None, cm_per_pixel=None):
    """Save an annotated snapshot image and matching CSV into export_dir."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    img_path = save_annotated_image(annotated_bgr, export_dir / f"snapshot_{stamp}.png")
    csv_path = export_detections_csv(
        detections,
        export_dir / f"snapshot_{stamp}.csv",
        reference_length_cm=reference_length_cm,
        cm_per_pixel=cm_per_pixel,
        source_name=source_name,
    )
    return img_path, csv_path
