"""Image rendering helpers for Arabic labels, measurement badges, and overlays."""

from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_SIZE = 22


def font_candidates(project_dir: Path) -> list[str]:
    return [
        str(project_dir / "assets" / "fonts" / "tahoma.ttf"),
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\trado.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]


def pick_font_path(project_dir: Path) -> str | None:
    for path in font_candidates(project_dir):
        if Path(path).is_file():
            return path
    return None


def load_ui_font(project_dir: Path, size: int = FONT_SIZE):
    font_path = pick_font_path(project_dir)
    if font_path:
        return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()


def prepare_arabic(text: str) -> str:
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def _draw_text_badge(draw, anchor_x, box_y1, box_y2, lines, font, img_w, img_h):
    """Draw a dark high-contrast badge behind label text, clamped inside image bounds."""
    if not lines:
        return

    padding_x = 8
    padding_y = 5
    line_gap = 4

    line_sizes = []
    for text, _color in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        line_w = max(1, bbox[2] - bbox[0])
        line_h = max(FONT_SIZE, bbox[3] - bbox[1])
        line_sizes.append((line_w, line_h))

    badge_w = max(w for w, _ in line_sizes) + padding_x * 2
    badge_h = sum(h for _, h in line_sizes) + line_gap * (len(lines) - 1) + padding_y * 2

    bx1 = max(2, min(anchor_x, max(2, img_w - badge_w - 2)))
    if box_y1 - badge_h - 4 >= 2:
        by1 = box_y1 - badge_h - 4
    elif box_y2 + badge_h + 4 <= img_h - 2:
        by1 = box_y2 + 4
    else:
        by1 = max(2, min(box_y1 + 4, max(2, img_h - badge_h - 2)))

    bx2 = min(img_w - 2, bx1 + badge_w)
    by2 = min(img_h - 2, by1 + badge_h)

    draw.rectangle((bx1, by1, bx2, by2), fill=(18, 24, 34), outline=(22, 163, 74), width=2)

    cursor_y = by1 + padding_y
    for (text, color), (_lw, lh) in zip(lines, line_sizes):
        draw.text((bx1 + padding_x, cursor_y), text, font=font, fill=color)
        cursor_y += lh + line_gap


def annotate_with_labels(frame_bgr, detections, font, manual_line=None):
    """Render bounding boxes, oriented contours, Arabic labels, and optional manual tape."""
    out = frame_bgr.copy()
    img_h, img_w = out.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (34, 197, 94), 2)

        rotated_box = det.get("rotated_box")
        if rotated_box and len(rotated_box) == 4:
            pts = np.array(rotated_box, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=True, color=(255, 191, 0), thickness=2)

    if manual_line and len(manual_line) == 3:
        p1, p2, dist_cm = manual_line
        ip1 = (int(round(p1[0])), int(round(p1[1])))
        ip2 = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(out, ip1, ip2, (255, 100, 255), 3)
        cv2.circle(out, ip1, 6, (255, 100, 255), -1)
        cv2.circle(out, ip2, 6, (255, 100, 255), -1)

    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img_pil)

    for det in detections:
        x1, y1, y2 = det["x1"], det["y1"], det["y2"]
        ar_text = prepare_arabic(str(det["ar_label"]))
        en_text = f"{det['eng_label']} ({det['conf'] * 100:.1f}%)"

        lines = [
            (ar_text, (255, 255, 255)),
            (en_text, (203, 213, 225)),
        ]
        if "length_cm" in det:
            method_tag = "مائل" if det.get("measure_method") == "oriented" else "صندوق"
            length_text = prepare_arabic(f"{det['length_cm']:.1f} سم ({method_tag})")
            lines.append((length_text, (56, 239, 178)))

        _draw_text_badge(draw, x1, y1, y2, lines, font, img_w, img_h)

    if manual_line and len(manual_line) == 3:
        p1, p2, dist_cm = manual_line
        mid_x = int(round((p1[0] + p2[0]) / 2.0))
        mid_y = int(round((p1[1] + p2[1]) / 2.0))
        manual_label = prepare_arabic(f"قياس يدوي: {dist_cm:.2f} سم")
        _draw_text_badge(
            draw,
            mid_x,
            mid_y,
            mid_y,
            [(manual_label, (255, 180, 255))],
            font,
            img_w,
            img_h,
        )

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def render_source_overlay(
    frame_bgr,
    ruler_points=None,
    calibration_mode=False,
    manual_points=None,
    manual_mode=False,
    manual_distance_cm=None,
):
    """Render ruler calibration markers and manual tape overlay on a source preview."""
    preview = frame_bgr.copy()

    for pt in ruler_points or ():
        cv2.circle(preview, (int(round(pt[0])), int(round(pt[1]))), 6, (0, 255, 255), -1)
    if ruler_points and len(ruler_points) == 2:
        cv2.line(
            preview,
            (int(round(ruler_points[0][0])), int(round(ruler_points[0][1]))),
            (int(round(ruler_points[1][0])), int(round(ruler_points[1][1]))),
            (0, 255, 255),
            2,
        )

    for pt in manual_points or ():
        cv2.circle(preview, (int(round(pt[0])), int(round(pt[1]))), 6, (255, 100, 255), -1)
    if manual_points and len(manual_points) == 2:
        ip1 = (int(round(manual_points[0][0])), int(round(manual_points[0][1])))
        ip2 = (int(round(manual_points[1][0])), int(round(manual_points[1][1])))
        cv2.line(preview, ip1, ip2, (255, 100, 255), 3)
        if manual_distance_cm is not None:
            mid = ((ip1[0] + ip2[0]) // 2, max(25, (ip1[1] + ip2[1]) // 2 - 10))
            cv2.putText(
                preview,
                f"{manual_distance_cm:.2f} cm",
                mid,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 100, 255),
                2,
            )

    if calibration_mode:
        cv2.putText(
            preview,
            "Calibration: Click 2 points on ruler (ESC to cancel)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
    elif manual_mode:
        cv2.putText(
            preview,
            "Manual Tape: Click 2 points to measure (ESC to cancel)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 100, 255),
            2,
        )

    return preview
