"""JSON-backed user settings persistence for the measurement app."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Optional


@dataclass
class AppSettings:
    reference_length_cm: float = 30.0
    confidence: float = 0.25
    camera_index: int = 0
    measurement_mode: str = "oriented"  # "oriented" | "bbox"
    filter_noise_classes: bool = True
    keep_calibration: bool = False
    auto_save_snapshots: bool = False
    saved_cm_per_pixel: Optional[float] = None
    saved_frame_size: Optional[list] = None


def _valid_positive_float(value, default):
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) and num > 0 else default


def load_settings(path: Path) -> AppSettings:
    """Load persisted settings, falling back to safe defaults on any error."""
    defaults = AppSettings()
    if not path.is_file():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defaults
    if not isinstance(raw, dict):
        return defaults

    confidence = _valid_positive_float(raw.get("confidence"), defaults.confidence)
    confidence = min(0.95, max(0.05, confidence))

    try:
        camera_index = int(raw.get("camera_index", defaults.camera_index))
        if camera_index < 0 or camera_index > 10:
            camera_index = defaults.camera_index
    except (TypeError, ValueError):
        camera_index = defaults.camera_index

    mode = raw.get("measurement_mode", defaults.measurement_mode)
    if mode not in ("oriented", "bbox"):
        mode = defaults.measurement_mode

    saved_scale = raw.get("saved_cm_per_pixel")
    if saved_scale is not None:
        saved_scale = _valid_positive_float(saved_scale, None)

    saved_size = raw.get("saved_frame_size")
    if (
        not isinstance(saved_size, list)
        or len(saved_size) != 2
        or not all(isinstance(v, int) and v > 0 for v in saved_size)
    ):
        saved_size = None

    return AppSettings(
        reference_length_cm=_valid_positive_float(
            raw.get("reference_length_cm"), defaults.reference_length_cm
        ),
        confidence=confidence,
        camera_index=camera_index,
        measurement_mode=mode,
        filter_noise_classes=bool(
            raw.get("filter_noise_classes", defaults.filter_noise_classes)
        ),
        keep_calibration=bool(
            raw.get("keep_calibration", defaults.keep_calibration)
        ),
        auto_save_snapshots=bool(
            raw.get("auto_save_snapshots", defaults.auto_save_snapshots)
        ),
        saved_cm_per_pixel=saved_scale,
        saved_frame_size=saved_size,
    )


def save_settings(path: Path, settings: AppSettings) -> None:
    """Persist settings to JSON without raising fatal UI errors."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(settings), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
