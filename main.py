import csv
import logging
import math
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import arabic_reshaper
from bidi.algorithm import get_display
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
from ultralytics import YOLO

from exporter import export_detections_csv, save_annotated_image
from labels_ar import ARABIC_LABELS, is_noise_label, translate_label
from ruler_measure import (
    auto_detect_ruler_points,
    bounding_box_length_cm,
    centimeters_per_pixel,
    oriented_object_length_cm,
)
from settings_store import AppSettings, load_settings, save_settings

# Keep backward-compatible symbol name
arabic_labels = ARABIC_LABELS

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best.pt"
SETTINGS_PATH = PROJECT_DIR / "settings.json"
CONF = 0.25
DEFAULT_RULER_LENGTH_CM = 30.0
LOGGER = logging.getLogger(__name__)

FONT_CANDIDATES = [
    str(PROJECT_DIR / "assets" / "fonts" / "tahoma.ttf"),
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\trado.ttf",
]
FONT_SIZE = 22

CAPTURE_COOLDOWN_MS = 1200
INFER_EVERY_N_FRAMES = 2
MAX_LOG_ITEMS = 50


def pick_font_path():
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return path
    return None


def prepare_arabic(text: str) -> str:
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def _metric_columns_from_row(row):
    map50_key = None
    map5095_key = None
    for key in row.keys():
        lowered = key.lower()
        if "map50-95" in lowered or "map50_95" in lowered:
            map5095_key = key
        elif "map50" in lowered and map50_key is None:
            map50_key = key
    out = {}
    if map50_key and row.get(map50_key):
        out["mAP50"] = row[map50_key]
    if map5095_key and row.get(map5095_key):
        out["mAP50-95"] = row[map5095_key]
    return out


def try_read_training_map():
    candidates = []
    runs_base = PROJECT_DIR / "runs" / "detect"
    if runs_base.is_dir():
        candidates.extend(runs_base.rglob("results.csv"))

    artifacts_base = PROJECT_DIR / "training_artifacts"
    if artifacts_base.is_dir():
        candidates.extend(artifacts_base.glob("*.csv"))

    if not candidates:
        return None

    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    results_path = candidates[0]

    try:
        with results_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
            if not rows:
                return None
            out = _metric_columns_from_row(rows[-1])
        return out if out else None
    except (OSError, csv.Error, UnicodeError) as exc:
        LOGGER.warning("Could not read training metrics from %s: %s", results_path, exc)
        return None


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


def annotate_with_labels(frame_bgr, detections, font):
    out = frame_bgr.copy()
    img_h, img_w = out.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (34, 197, 94), 2)

        rotated_box = det.get("rotated_box")
        if rotated_box and len(rotated_box) == 4:
            pts = np.array(rotated_box, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=True, color=(255, 191, 0), thickness=2)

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

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("قياس الأدوات بالمسطرة")
        self.root.geometry("1480x920")
        self.root.minsize(1160, 740)

        self.settings = load_settings(SETTINGS_PATH)
        self.model = None

        font_path = pick_font_path()
        self.font = (
            ImageFont.truetype(font_path, FONT_SIZE)
            if font_path
            else ImageFont.load_default()
        )

        self.camera_running = False
        self.camera_starting = False
        self.camera_frozen = False
        self.auto_frozen_for_calibration = False
        self.camera_thread = None
        self.camera_frames = queue.Queue(maxsize=1)
        self.after_id = None
        self.conf_debounce_id = None
        self.frame_count = 0
        self.next_capture_allowed_at = 0
        self.snapshots = []

        self.reference_length_var = tk.StringVar(
            value=f"{self.settings.reference_length_cm:g}"
        )
        self.conf_var = tk.DoubleVar(value=self.settings.confidence)
        self.camera_index_var = tk.StringVar(value=str(self.settings.camera_index))
        self.measure_mode_var = tk.StringVar(value=self.settings.measurement_mode)
        self.filter_noise_var = tk.BooleanVar(
            value=self.settings.filter_noise_classes
        )
        self.keep_calibration_var = tk.BooleanVar(
            value=self.settings.keep_calibration
        )

        self.ruler_points = []
        self.cm_per_pixel = None
        self.calibration_mode = False
        self.calibration_frame_size = None
        self.latest_source_frame = None
        self.latest_annotated_frame = None
        self.latest_detections = []
        self.latest_source_name = None
        self.displayed_image_geometry = {}
        self.active_source = None
        self.background_results = queue.Queue()
        self.worker_busy = False
        self.request_id = 0
        self.closing = False
        self.poll_after_id = None

        self.build_ui()
        self.root.bind_all("<KeyPress-r>", self.handle_recalibration_key)
        self.root.bind_all("<KeyPress-R>", self.handle_recalibration_key)
        self.root.bind_all("<Escape>", self.handle_escape_key)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.training_map = try_read_training_map()
        self.update_accuracy_label()
        self.set_status("جارٍ تحميل نموذج الكشف…", "blue")
        self._update_calibration_status()
        self._update_controls()
        self._load_model_async()
        self.poll_after_id = self.root.after(40, self._poll_background_results)

    def build_ui(self):
        self.colors = {
            "background": "#f2f4f7",
            "surface": "#ffffff",
            "text": "#182230",
            "muted": "#667085",
            "border": "#d0d5dd",
            "primary": "#176b5b",
            "primary_active": "#105647",
            "danger": "#b42318",
            "success": "#067647",
            "warning": "#b54708",
        }
        self.root.configure(bg=self.colors["background"])
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 7),
            background=self.colors["primary"],
            foreground="white",
        )
        style.map(
            "Primary.TButton",
            background=[
                ("disabled", "#d0d5dd"),
                ("active", self.colors["primary_active"]),
            ],
            foreground=[("disabled", "#667085"), ("!disabled", "white")],
        )
        style.configure("Secondary.TButton", font=("Segoe UI", 9), padding=(9, 7))
        style.configure(
            "Danger.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(9, 7),
            foreground=self.colors["danger"],
        )
        style.configure(
            "Treeview",
            rowheight=26,
            font=("Segoe UI", 9),
            background=self.colors["surface"],
            fieldbackground=self.colors["surface"],
        )
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 9, "bold"),
            background="#eaecf0",
            foreground=self.colors["text"],
        )

        # Header
        header = tk.Frame(self.root, bg=self.colors["background"])
        header.pack(fill="x", padx=16, pady=(12, 6))
        title_block = tk.Frame(header, bg=self.colors["background"])
        title_block.pack(side="left", anchor="w")
        tk.Label(
            title_block,
            text="قياس الأدوات بالمسطرة",
            font=("Segoe UI", 18, "bold"),
            fg=self.colors["text"],
            bg=self.colors["background"],
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="كشف العدد والأدوات وحساب أطوالها بدقة مع دعم القياس المائل والتصدير",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["background"],
        ).pack(anchor="w")
        self.lbl_accuracy = tk.Label(
            header,
            text="",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["background"],
        )
        self.lbl_accuracy.pack(side="right", anchor="e", padx=5)

        # Toolbar 1: Source & Inference Settings
        toolbar = tk.Frame(
            self.root,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
        )
        toolbar.pack(fill="x", padx=16, pady=(0, 6))
        controls = tk.Frame(toolbar, bg=self.colors["surface"])
        controls.pack(side="left", padx=10, pady=7)

        self.upload_button = ttk.Button(
            controls,
            text="تحميل صورة",
            command=self.upload_image,
            style="Primary.TButton",
        )
        self.upload_button.pack(side="left", padx=(0, 5))

        self.start_camera_button = ttk.Button(
            controls,
            text="تشغيل الكاميرا",
            command=self.start_camera,
            style="Secondary.TButton",
        )
        self.start_camera_button.pack(side="left", padx=4)

        self.freeze_camera_button = ttk.Button(
            controls,
            text="تجميد البث",
            command=self.toggle_camera_freeze,
            style="Secondary.TButton",
        )
        self.freeze_camera_button.pack(side="left", padx=4)

        self.stop_camera_button = ttk.Button(
            controls,
            text="إيقاف الكاميرا",
            command=self.stop_camera,
            style="Danger.TButton",
        )
        self.stop_camera_button.pack(side="left", padx=4)

        tk.Label(
            controls,
            text="الكاميرا:",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=(10, 3))
        self.camera_combo = ttk.Combobox(
            controls,
            textvariable=self.camera_index_var,
            values=["0", "1", "2", "3"],
            width=3,
            state="readonly",
        )
        self.camera_combo.pack(side="left", padx=(0, 8))

        tk.Label(
            controls,
            text="الثقة:",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=(6, 3))
        self.conf_scale = ttk.Scale(
            controls,
            from_=0.10,
            to=0.90,
            variable=self.conf_var,
            length=110,
            command=self._on_confidence_changed,
        )
        self.conf_scale.pack(side="left", padx=2)
        self.lbl_conf_value = tk.Label(
            controls,
            text=f"{int(round(self.conf_var.get() * 100))}%",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["primary"],
            bg=self.colors["surface"],
            width=4,
        )
        self.lbl_conf_value.pack(side="left", padx=(2, 8))

        self.retry_model_button = ttk.Button(
            controls,
            text="إعادة تحميل النموذج",
            command=self._load_model_async,
            style="Secondary.TButton",
        )
        self.retry_model_button.pack(side="left", padx=4)

        self.lbl_status = tk.Label(
            toolbar,
            text="جاهز",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
            anchor="e",
            wraplength=360,
        )
        self.lbl_status.pack(side="right", fill="x", expand=True, padx=12)

        # Toolbar 2: Calibration & Measurement Options
        ruler_controls = tk.Frame(
            self.root,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
        )
        ruler_controls.pack(fill="x", padx=16, pady=(0, 8))

        tk.Label(
            ruler_controls,
            text="طول المسطرة المرجعي",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=(10, 4), pady=8)
        self.reference_length_entry = tk.Entry(
            ruler_controls,
            textvariable=self.reference_length_var,
            width=7,
            font=("Segoe UI", 9),
            relief="solid",
            bd=1,
        )
        self.reference_length_entry.pack(side="left", padx=3, ipady=3)
        tk.Label(
            ruler_controls,
            text="سم",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=(0, 8))

        self.calibrate_button = ttk.Button(
            ruler_controls,
            text="ابدأ المعايرة",
            command=self.begin_ruler_calibration,
            style="Secondary.TButton",
        )
        self.calibrate_button.pack(side="left", padx=3, pady=5)

        self.auto_calibrate_button = ttk.Button(
            ruler_controls,
            text="معايرة تلقائية (مسطرة)",
            command=self.auto_calibrate_from_ruler,
            style="Secondary.TButton",
        )
        self.auto_calibrate_button.pack(side="left", padx=3, pady=5)

        self.apply_length_button = ttk.Button(
            ruler_controls,
            text="تطبيق الطول",
            command=self.apply_reference_length,
            style="Secondary.TButton",
        )
        self.apply_length_button.pack(side="left", padx=3, pady=5)

        self.cancel_calibrate_button = ttk.Button(
            ruler_controls,
            text="إلغاء",
            command=self.cancel_calibration,
            style="Secondary.TButton",
        )
        self.cancel_calibrate_button.pack(side="left", padx=3, pady=5)

        tk.Label(
            ruler_controls,
            text="القياس:",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=(10, 3))
        self.measure_mode_combo = ttk.Combobox(
            ruler_controls,
            values=["ذكي للمائل", "صندوق الكشف"],
            width=12,
            state="readonly",
        )
        self.measure_mode_combo.set(
            "ذكي للمائل" if self.measure_mode_var.get() == "oriented" else "صندوق الكشف"
        )
        self.measure_mode_combo.bind("<<ComboboxSelected>>", self._on_measure_mode_changed)
        self.measure_mode_combo.pack(side="left", padx=3)

        self.filter_noise_check = tk.Checkbutton(
            ruler_controls,
            text="تجاهل (0/1)",
            variable=self.filter_noise_var,
            command=self._on_filter_changed,
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 9),
        )
        self.filter_noise_check.pack(side="left", padx=6)

        self.keep_calibration_check = tk.Checkbutton(
            ruler_controls,
            text="حفظ المعايرة",
            variable=self.keep_calibration_var,
            command=self._on_keep_calibration_changed,
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=("Segoe UI", 9),
        )
        self.keep_calibration_check.pack(side="left", padx=4)

        self.lbl_calibration = tk.Label(
            ruler_controls,
            text="المعايرة: غير معاير — الأطوال غير متاحة",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["danger"],
            bg=self.colors["surface"],
        )
        self.lbl_calibration.pack(side="right", padx=10)

        # Workspace
        workspace = tk.Frame(self.root, bg=self.colors["background"])
        workspace.pack(fill="both", expand=True, padx=16, pady=(0, 14))

        preview_area = tk.Frame(workspace, bg=self.colors["background"])
        preview_area.pack(side="left", fill="both", expand=True)

        original_card = tk.LabelFrame(
            preview_area,
            text="المعاينة (انقر نقطتين على المسطرة للمعايرة · R لإعادة المعايرة)",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
            padx=8,
            pady=8,
        )
        original_card.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.lbl_orig_img = tk.Label(
            original_card,
            text="حمّل صورة أو شغّل الكاميرا للبدء",
            font=("Segoe UI", 11),
            fg=self.colors["muted"],
            bg="#f8fafc",
            anchor="nw",
        )
        self.lbl_orig_img.pack(fill="both", expand=True)
        self.lbl_orig_img.bind("<Button-1>", self.on_calibration_click)

        result_card = tk.LabelFrame(
            preview_area,
            text="نتيجة الكشف والقياس",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
            padx=8,
            pady=8,
        )
        result_card.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.lbl_result_img = tk.Label(
            result_card,
            text="ستظهر الصورة المحللة هنا",
            font=("Segoe UI", 11),
            fg=self.colors["muted"],
            bg="#f8fafc",
            anchor="nw",
        )
        self.lbl_result_img.pack(fill="both", expand=True)

        # Right Info Panel
        info_panel = tk.Frame(
            workspace,
            bg=self.colors["surface"],
            width=450,
            highlightbackground=self.colors["border"],
            highlightthickness=1,
        )
        info_panel.pack(side="right", fill="y", padx=(10, 0))
        info_panel.pack_propagate(False)

        tk.Label(
            info_panel,
            text="الأجسام المكتشفة",
            font=("Segoe UI", 11, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(anchor="w", padx=12, pady=(10, 2))
        self.lbl_summary = tk.Label(
            info_panel,
            text="لا توجد نتائج بعد",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
            anchor="w",
            wraplength=415,
        )
        self.lbl_summary.pack(fill="x", padx=12, pady=(0, 6))

        export_bar = tk.Frame(info_panel, bg=self.colors["surface"])
        export_bar.pack(fill="x", padx=10, pady=(0, 8))
        self.save_image_button = ttk.Button(
            export_bar,
            text="حفظ الصورة",
            command=self.save_current_image,
            style="Secondary.TButton",
        )
        self.save_image_button.pack(side="left", padx=(0, 5))
        self.export_csv_button = ttk.Button(
            export_bar,
            text="تصدير CSV",
            command=self.export_current_csv,
            style="Secondary.TButton",
        )
        self.export_csv_button.pack(side="left", padx=4)
        self.clear_history_button = ttk.Button(
            export_bar,
            text="مسح السجل",
            command=self.clear_snapshots,
            style="Secondary.TButton",
        )
        self.clear_history_button.pack(side="right")

        table_frame = tk.Frame(info_panel, bg=self.colors["surface"])
        table_frame.pack(fill="x", padx=8)
        columns = ("arabic", "english", "conf", "length", "method", "x1", "y1", "x2", "y2")
        self.tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=9
        )
        self.tree.heading("arabic", text="الاسم بالعربي")
        self.tree.heading("english", text="الاسم بالإنجليزي")
        self.tree.heading("conf", text="الثقة %")
        self.tree.heading("length", text="الطول سم")
        self.tree.heading("method", text="الطريقة")
        self.tree.heading("x1", text="x1")
        self.tree.heading("y1", text="y1")
        self.tree.heading("x2", text="x2")
        self.tree.heading("y2", text="y2")

        self.tree.column("arabic", width=118, minwidth=95)
        self.tree.column("english", width=115, minwidth=90)
        self.tree.column("conf", width=52, minwidth=46)
        self.tree.column("length", width=62, minwidth=55)
        self.tree.column("method", width=52, minwidth=46)
        for col in ("x1", "y1", "x2", "y2"):
            self.tree.column(col, width=32, minwidth=28)

        vertical_scroll = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.tree.yview
        )
        horizontal_scroll = ttk.Scrollbar(
            table_frame, orient="horizontal", command=self.tree.xview
        )
        self.tree.configure(
            yscrollcommand=vertical_scroll.set,
            xscrollcommand=horizontal_scroll.set,
        )
        self.tree.grid(row=0, column=0, sticky="nsew")
        vertical_scroll.grid(row=0, column=1, sticky="ns")
        horizontal_scroll.grid(row=1, column=0, sticky="ew")
        table_frame.grid_columnconfigure(0, weight=1)
        table_frame.grid_rowconfigure(0, weight=1)

        history_header = tk.Frame(info_panel, bg=self.colors["surface"])
        history_header.pack(fill="x", padx=12, pady=(12, 4))
        tk.Label(
            history_header,
            text="سجل اللقطات",
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(side="left")
        self.lbl_snapshot_count = tk.Label(
            history_header,
            text="0",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
        )
        self.lbl_snapshot_count.pack(side="right")

        history_frame = tk.Frame(info_panel, bg=self.colors["surface"])
        history_frame.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.list_log = tk.Listbox(
            history_frame,
            height=8,
            font=("Segoe UI", 9),
            relief="solid",
            bd=1,
            selectbackground=self.colors["primary"],
        )
        history_scroll = ttk.Scrollbar(
            history_frame, orient="vertical", command=self.list_log.yview
        )
        self.list_log.configure(yscrollcommand=history_scroll.set)
        self.list_log.pack(side="left", fill="both", expand=True)
        history_scroll.pack(side="right", fill="y")
        self.list_log.bind("<<ListboxSelect>>", self.on_select_snapshot)

    def _current_conf(self):
        return round(float(self.conf_var.get()), 2)

    def _current_camera_index(self):
        try:
            return int(self.camera_index_var.get())
        except ValueError:
            return 0

    def _persist_settings(self):
        try:
            ref_len = self._reference_length_cm()
        except ValueError:
            ref_len = self.settings.reference_length_cm

        keep = bool(self.keep_calibration_var.get())
        self.settings = AppSettings(
            reference_length_cm=ref_len,
            confidence=self._current_conf(),
            camera_index=self._current_camera_index(),
            measurement_mode=self.measure_mode_var.get(),
            filter_noise_classes=bool(self.filter_noise_var.get()),
            keep_calibration=keep,
            saved_cm_per_pixel=self.cm_per_pixel if keep else None,
            saved_frame_size=(
                list(self.calibration_frame_size)
                if keep and self.cm_per_pixel is not None and self.calibration_frame_size
                else None
            ),
        )
        save_settings(SETTINGS_PATH, self.settings)

    def _on_confidence_changed(self, _value=None):
        self.lbl_conf_value.config(text=f"{int(round(self._current_conf() * 100))}%")
        if self.conf_debounce_id is not None:
            self.root.after_cancel(self.conf_debounce_id)
        self.conf_debounce_id = self.root.after(250, self._apply_live_option_change)

    def _on_measure_mode_changed(self, _event=None):
        selected = self.measure_mode_combo.get()
        self.measure_mode_var.set("oriented" if selected == "ذكي للمائل" else "bbox")
        self._apply_live_option_change()

    def _on_filter_changed(self):
        self._apply_live_option_change()

    def _on_keep_calibration_changed(self):
        self._persist_settings()
        if self.keep_calibration_var.get() and self.cm_per_pixel is not None:
            self.set_status("سيتم الاحتفاظ بالمعايرة الحالية للأبعاد المطابقة.", "green")

    def _apply_live_option_change(self):
        self.conf_debounce_id = None
        self._persist_settings()
        if self.latest_source_frame is not None and not self.camera_running and not self.calibration_mode:
            self._refresh_static_measurement()

    def set_status(self, txt, color="blue"):
        color_map = {
            "blue": self.colors["primary"],
            "green": self.colors["success"],
            "red": self.colors["danger"],
            "orange": self.colors["warning"],
        }
        self.lbl_status.config(text=txt, fg=color_map.get(color, self.colors["muted"]))

    def update_accuracy_label(self):
        if self.training_map:
            parts = []
            if "mAP50" in self.training_map:
                parts.append(f"mAP50: {self.training_map['mAP50']}")
            if "mAP50-95" in self.training_map:
                parts.append(f"mAP50-95: {self.training_map['mAP50-95']}")
            self.lbl_accuracy.config(text=" | ".join(parts))
        else:
            self.lbl_accuracy.config(text="مؤشرات التدريب: غير متاحة")

    def _update_controls(self):
        ready = self.model is not None
        idle = not self.worker_busy
        thread_alive = (
            self.camera_thread is not None and self.camera_thread.is_alive()
        )
        has_frame = self.latest_source_frame is not None

        self.upload_button.configure(state="normal" if ready and idle else "disabled")
        self.start_camera_button.configure(
            state=(
                "normal"
                if ready
                and idle
                and not self.camera_running
                and not self.camera_starting
                and not thread_alive
                else "disabled"
            )
        )
        self.freeze_camera_button.configure(
            state="normal" if self.camera_running else "disabled",
            text="استئناف البث" if self.camera_frozen else "تجميد البث",
        )
        self.stop_camera_button.configure(
            state="normal" if self.camera_running or self.camera_starting else "disabled"
        )
        self.camera_combo.configure(
            state="disabled" if self.camera_running or self.camera_starting else "readonly"
        )
        self.retry_model_button.configure(
            state="normal" if self.model is None and idle else "disabled"
        )

        # Calibration stays accessible even while camera inference runs in background.
        calib_state = "normal" if ready and has_frame else "disabled"
        self.reference_length_entry.configure(state=calib_state)
        self.calibrate_button.configure(state=calib_state)
        self.auto_calibrate_button.configure(
            state="normal" if ready and has_frame and (idle or self.camera_running) else "disabled"
        )
        self.apply_length_button.configure(state=calib_state)
        self.cancel_calibrate_button.configure(
            state="normal" if self.calibration_mode else "disabled"
        )

        self.save_image_button.configure(
            state="normal" if self.latest_annotated_frame is not None else "disabled"
        )
        self.export_csv_button.configure(
            state="normal" if bool(self.latest_detections) else "disabled"
        )
        self.clear_history_button.configure(
            state="normal" if bool(self.snapshots) else "disabled"
        )

    def _load_model_async(self):
        if self.worker_busy or self.model is not None:
            return
        self.worker_busy = True
        request_id = self.request_id
        self.set_status("جارٍ تحميل نموذج الكشف…", "blue")
        self._update_controls()

        def load_model():
            try:
                model = YOLO(str(MODEL_PATH))
            except Exception as exc:
                LOGGER.exception("Failed to load model from %s", MODEL_PATH)
                self.background_results.put(
                    ("model", request_id, None, f"{type(exc).__name__}: {exc}")
                )
            else:
                self.background_results.put(("model", request_id, model, None))

        threading.Thread(target=load_model, name="model-loader", daemon=True).start()

    def _open_camera_async(self, request_id, camera_index):
        self.camera_starting = True
        self.worker_busy = True
        self._update_controls()
        self.set_status(f"جارٍ الاتصال بالكاميرا ({camera_index})…", "blue")

        def open_camera():
            cap = None
            opened = False
            try:
                cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(camera_index)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    self.background_results.put(
                        (
                            "camera_open",
                            request_id,
                            None,
                            f"تعذر فتح الكاميرا رقم {camera_index}. تحقق من التوصيل والصلاحيات.",
                        )
                    )
                    return
                opened = True
                if self.closing:
                    return
                self.background_results.put(("camera_open", request_id, True, None))
                while not self.closing and request_id == self.request_id:
                    ret, frame = cap.read()
                    if not ret:
                        self.background_results.put(
                            (
                                "camera_error",
                                request_id,
                                None,
                                "تعذر قراءة إطار من الكاميرا.",
                            )
                        )
                        return
                    self._queue_camera_frame(request_id, frame)
            except Exception as exc:
                LOGGER.exception("Failed to initialize camera")
                if self.closing:
                    return
                task = "camera_error" if opened else "camera_open"
                self.background_results.put(
                    (task, request_id, None, f"{type(exc).__name__}: {exc}")
                )
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except cv2.error:
                        LOGGER.exception("Failed to release camera")

        self.camera_thread = threading.Thread(
            target=open_camera, name="camera-capture", daemon=True
        )
        self.camera_thread.start()

    def _queue_camera_frame(self, request_id, frame):
        while True:
            try:
                self.camera_frames.get_nowait()
            except queue.Empty:
                break
        self.camera_frames.put_nowait((request_id, frame))

    def _start_analysis(self, frame, source, save_snapshot=True, auto_calibrate=False):
        if self.worker_busy or self.model is None:
            return False

        self.worker_busy = True
        request_id = self.request_id
        self.active_source = source
        frame_copy = frame.copy()
        conf_threshold = self._current_conf()
        measure_mode = self.measure_mode_var.get()
        filter_noise = bool(self.filter_noise_var.get())
        scale = self.cm_per_pixel
        self._update_controls()
        status = "جارٍ تحليل الصورة…" if source == "image" else "جارٍ تحليل بث الكاميرا…"
        self.set_status(status, "blue")

        def analyze():
            try:
                detections, warnings = self.run_inference(
                    frame_copy,
                    conf_threshold=conf_threshold,
                    scale=scale,
                    measure_mode=measure_mode,
                    filter_noise=filter_noise,
                )
                annotated = annotate_with_labels(frame_copy, detections, self.font)
                result = {
                    "frame": frame_copy,
                    "annotated": annotated,
                    "detections": detections,
                    "warnings": warnings,
                    "source": source,
                    "save_snapshot": save_snapshot,
                    "auto_calibrate": auto_calibrate,
                }
            except Exception as exc:
                LOGGER.exception("Image analysis failed")
                result = None
                error = f"{type(exc).__name__}: {exc}"
            else:
                error = None
            self.background_results.put(("analysis", request_id, result, error))

        threading.Thread(target=analyze, name="image-analysis", daemon=True).start()
        return True

    def _poll_background_results(self):
        if self.closing:
            return
        try:
            task, request_id, result, error = self.background_results.get_nowait()
        except queue.Empty:
            self._update_controls()
            self.poll_after_id = self.root.after(40, self._poll_background_results)
            return

        self.worker_busy = False
        if task == "model":
            if request_id == self.request_id:
                if error:
                    self.set_status(f"تعذر تحميل النموذج: {error}", "red")
                    messagebox.showerror("تعذر تحميل النموذج", error)
                else:
                    self.model = result
                    self.set_status("النموذج جاهز — حمّل صورة أو شغّل الكاميرا.", "green")
        elif task == "camera_open":
            self.camera_starting = False
            if request_id == self.request_id:
                if error:
                    self.set_status(error, "red")
                    messagebox.showerror("تعذر تشغيل الكاميرا", error)
                else:
                    self.camera_running = True
                    self.camera_frozen = False
                    self.auto_frozen_for_calibration = False
                    self.active_source = "camera"
                    self.latest_source_name = f"camera_{self._current_camera_index()}"
                    self.frame_count = 0
                    self.next_capture_allowed_at = 0
                    self._update_calibration_status()
                    self.set_status("الكاميرا تعمل — ضع المسطرة ثم ابدأ المعايرة.", "green")
                    self.update_camera()
        elif task == "camera_error":
            if request_id == self.request_id:
                self.set_status(error, "red")
                self.stop_camera(set_status=False)
        elif request_id == self.request_id:
            if error:
                self.set_status(f"تعذر التحليل: {error}", "red")
                if self.active_source == "image":
                    messagebox.showerror("تعذر تحليل الصورة", error)
                elif self.camera_running:
                    self.stop_camera(set_status=False)
            else:
                self._show_analysis_result(result)

        self._update_controls()
        self.poll_after_id = self.root.after(40, self._poll_background_results)

    def _show_analysis_result(self, result):
        detections = result["detections"]
        frame = result["frame"]
        annotated = result["annotated"]
        source = result["source"]

        self.latest_annotated_frame = annotated
        self.latest_detections = detections

        if source == "image" and not self.calibration_mode:
            self._render_source_with_ruler_overlay(frame)
        self.show_on_label(self.lbl_result_img, annotated)
        self.fill_table(detections)
        if detections and result["save_snapshot"]:
            self.add_snapshot(frame, annotated, detections)

        if result.get("auto_calibrate"):
            self._finish_auto_calibration_from_detections(frame, detections)
            return

        warnings = result["warnings"]
        if warnings:
            self.set_status(f"تعذر قياس بعض الأجسام: {warnings[0]}", "orange")
        elif source == "camera":
            if detections or warnings:
                now_ms = int(self.root.tk.call("clock", "milliseconds"))
                self.next_capture_allowed_at = now_ms + CAPTURE_COOLDOWN_MS
            message = (
                f"الكاميرا تعمل — تم اكتشاف {len(detections)} جسم"
                if detections
                else "الكاميرا تعمل — لا توجد أجسام مكتشفة"
            )
            self.set_status(message, "green")
        elif detections:
            self.set_status(f"اكتمل التحليل — {len(detections)} جسم", "green")
        else:
            self.set_status("اكتمل التحليل — لم تُكتشف أدوات", "blue")

    def close(self):
        self.closing = True
        self._persist_settings()
        self.stop_camera(set_status=False)
        if self.conf_debounce_id is not None:
            self.root.after_cancel(self.conf_debounce_id)
            self.conf_debounce_id = None
        if self.poll_after_id is not None:
            self.root.after_cancel(self.poll_after_id)
            self.poll_after_id = None
        if self.camera_thread is not None and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=0.5)
        while True:
            try:
                self.background_results.get_nowait()
            except queue.Empty:
                break
        self.root.destroy()

    def clear_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

    def fill_table(self, detections):
        self.clear_table()
        if not detections:
            self.lbl_summary.config(text="لم تُكتشف أدوات في الإطار الحالي")
            return

        confs = []
        measured_count = 0
        for det in detections:
            conf_pct = det["conf"] * 100
            confs.append(conf_pct)
            if "length_cm" in det:
                length_text = f"{det['length_cm']:.1f}"
                measured_count += 1
            elif "length_error" in det:
                length_text = "خطأ"
            else:
                length_text = "—"

            method = det.get("measure_method")
            method_text = (
                "مائل" if method == "oriented" else ("صندوق" if method == "bbox" else "—")
            )
            self.tree.insert(
                "",
                "end",
                values=(
                    det["ar_label"],
                    det["eng_label"],
                    f"{conf_pct:.1f}",
                    length_text,
                    method_text,
                    det["x1"],
                    det["y1"],
                    det["x2"],
                    det["y2"],
                ),
            )

        avg = sum(confs) / len(confs)
        self.lbl_summary.config(
            text=(
                f"{len(detections)} كشف · ثقة متوسطة {avg:.1f}% · "
                f"{measured_count} قياس بالسنتيمتر"
            )
        )

    def show_on_label(self, label_widget, frame_bgr, max_size=(640, 520)):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        source_size = img.size
        available_width = label_widget.winfo_width()
        available_height = label_widget.winfo_height()
        max_width = (
            max_size[0]
            if available_width < 40
            else min(max_size[0], available_width - 16)
        )
        max_height = (
            max_size[1]
            if available_height < 40
            else min(max_size[1], available_height - 16)
        )
        img.thumbnail(
            (max(1, max_width), max(1, max_height)),
            Image.Resampling.LANCZOS,
        )

        if available_width < 40 or available_height < 40:
            offset = (0, 0)
            anchor = "nw"
        else:
            offset = (
                max(0, (available_width - img.width) // 2),
                max(0, (available_height - img.height) // 2),
            )
            anchor = "center"
        tk_img = ImageTk.PhotoImage(img)
        label_widget.config(image=tk_img, text="", anchor=anchor)
        label_widget.image = tk_img
        self.displayed_image_geometry[label_widget] = (source_size, img.size, offset)

    def _render_source_with_ruler_overlay(self, frame_bgr):
        preview = frame_bgr.copy()
        for selected_point in self.ruler_points:
            cv2.circle(preview, tuple(map(int, selected_point)), 6, (0, 255, 255), -1)
        if len(self.ruler_points) == 2:
            cv2.line(
                preview,
                tuple(map(int, self.ruler_points[0])),
                tuple(map(int, self.ruler_points[1])),
                (0, 255, 255),
                2,
            )
        if self.calibration_mode:
            cv2.putText(
                preview,
                "Click 2 points on ruler (ESC to cancel)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
        self.show_on_label(self.lbl_orig_img, preview)

    def _reference_length_cm(self):
        try:
            length = float(self.reference_length_var.get())
        except ValueError as exc:
            raise ValueError("أدخل طول المسطرة بالسنتيمتر كرقم صالح.") from exc
        if not math.isfinite(length) or length <= 0:
            raise ValueError("يجب أن يكون طول المسطرة أكبر من صفر.")
        return length

    def _update_calibration_status(self, error=None):
        if error:
            text = f"المعايرة: خطأ — {error}"
            color = self.colors["danger"]
        elif self.calibration_mode:
            text = "المعايرة: اختر نقطتين على المسطرة"
            color = self.colors["primary"]
        elif self.cm_per_pixel is None:
            text = "المعايرة: غير معاير — الأطوال غير متاحة"
            color = self.colors["danger"]
        else:
            text = f"المعايرة: جاهز ({self.cm_per_pixel:.4f} سم/بكسل)"
            color = self.colors["success"]
        self.lbl_calibration.config(text=text, fg=color)

    def _maybe_restore_saved_calibration(self, frame):
        h, w = frame.shape[:2]
        frame_size = (w, h)
        if (
            self.keep_calibration_var.get()
            and self.settings.saved_cm_per_pixel is not None
            and self.settings.saved_frame_size == [w, h]
        ):
            self.cm_per_pixel = self.settings.saved_cm_per_pixel
            self.calibration_frame_size = frame_size
            self.ruler_points = []
            self._update_calibration_status()
            return True

        if (
            self.keep_calibration_var.get()
            and self.cm_per_pixel is not None
            and self.calibration_frame_size == frame_size
        ):
            self._update_calibration_status()
            return True

        self.ruler_points = []
        self.cm_per_pixel = None
        self.calibration_frame_size = None
        self._update_calibration_status()
        return False

    def toggle_camera_freeze(self):
        if not self.camera_running:
            return
        self.camera_frozen = not self.camera_frozen
        self.auto_frozen_for_calibration = False
        if self.camera_frozen:
            self.set_status("تم تجميد بث الكاميرا — يمكنك المعايرة أو حفظ اللقطة.", "blue")
        else:
            self.set_status("تم استئناف بث الكاميرا.", "green")
        self._update_controls()

    def begin_ruler_calibration(self):
        if self.latest_source_frame is None:
            self.set_status("حمّل صورة أو شغّل الكاميرا أولاً.", "red")
            return
        try:
            self._reference_length_cm()
        except ValueError as exc:
            messagebox.showerror("طول المسطرة غير صالح", str(exc))
            return

        if self.camera_running and not self.camera_frozen:
            self.camera_frozen = True
            self.auto_frozen_for_calibration = True

        self.ruler_points = []
        self.cm_per_pixel = None
        self.calibration_mode = True
        self._render_source_with_ruler_overlay(self.latest_source_frame)
        self._update_calibration_status()
        self._update_controls()
        self.set_status("انقر نقطتين على طرفي المسطرة في الصورة المعروضة (ESC للإلغاء).", "blue")

    def cancel_calibration(self):
        if not self.calibration_mode:
            return
        self.calibration_mode = False
        self.ruler_points = []
        if self.auto_frozen_for_calibration and self.camera_running:
            self.camera_frozen = False
        self.auto_frozen_for_calibration = False
        if self.latest_source_frame is not None:
            self._render_source_with_ruler_overlay(self.latest_source_frame)
        self._update_calibration_status()
        self._update_controls()
        self.set_status("تم إلغاء المعايرة.", "orange")

    def auto_calibrate_from_ruler(self):
        if self.model is None or self.latest_source_frame is None:
            self.set_status("حمّل صورة أو شغّل الكاميرا أولاً.", "red")
            return
        try:
            self._reference_length_cm()
        except ValueError as exc:
            messagebox.showerror("طول المسطرة غير صالح", str(exc))
            return

        points = auto_detect_ruler_points(self.latest_detections)
        if points is not None:
            self._finish_auto_calibration_from_detections(
                self.latest_source_frame, self.latest_detections
            )
            return

        if self.worker_busy:
            self.set_status("انتظر اكتمال التحليل الحالي ثم أعد المحاولة.", "orange")
            return

        self._start_analysis(
            self.latest_source_frame,
            "camera" if self.camera_running else "image",
            save_snapshot=False,
            auto_calibrate=True,
        )

    def _finish_auto_calibration_from_detections(self, frame, detections):
        points = auto_detect_ruler_points(detections)
        if points is None:
            self.set_status(
                "لم يتم اكتشاف مسطرة (Ruler) تلقائياً — استخدم المعايرة اليدوية بنقرتين.",
                "orange",
            )
            return
        try:
            ref_len = self._reference_length_cm()
            scale = centimeters_per_pixel(points[0], points[1], ref_len)
        except ValueError as exc:
            self.set_status(str(exc), "red")
            return

        h, w = frame.shape[:2]
        self.ruler_points = [points[0], points[1]]
        self.cm_per_pixel = scale
        self.calibration_frame_size = (w, h)
        self.calibration_mode = False
        self._render_source_with_ruler_overlay(frame)
        self._update_calibration_status()
        self._persist_settings()
        self.set_status(f"تمت المعايرة التلقائية من المسطرة ({ref_len:g} سم).", "green")
        if not self.camera_running:
            self._refresh_static_measurement()
        else:
            self.next_capture_allowed_at = 0

    def apply_reference_length(self):
        if len(self.ruler_points) != 2:
            self.begin_ruler_calibration()
            return
        try:
            ref_len = self._reference_length_cm()
            self.cm_per_pixel = centimeters_per_pixel(
                self.ruler_points[0],
                self.ruler_points[1],
                ref_len,
            )
        except ValueError as exc:
            messagebox.showerror("تعذر تطبيق طول المسطرة", str(exc))
            return

        if self.latest_source_frame is not None:
            h, w = self.latest_source_frame.shape[:2]
            self.calibration_frame_size = (w, h)
        self._persist_settings()
        self.set_status(f"تم تحديث المعايرة: {ref_len:g} سم.", "green")
        self._update_calibration_status()
        self._refresh_static_measurement()

    def handle_recalibration_key(self, event):
        if event.widget is self.reference_length_entry:
            return None
        self.begin_ruler_calibration()
        return "break"

    def handle_escape_key(self, _event):
        if self.calibration_mode:
            self.cancel_calibration()
            return "break"
        return None

    def on_calibration_click(self, event):
        if not self.calibration_mode or self.latest_source_frame is None:
            return
        geometry = self.displayed_image_geometry.get(self.lbl_orig_img)
        if geometry is None:
            return

        (source_width, source_height), (display_width, display_height), offset = geometry
        label_width = self.lbl_orig_img.winfo_width()
        label_height = self.lbl_orig_img.winfo_height()
        if label_width >= 40 and label_height >= 40:
            offset = (
                max(0, (label_width - display_width) // 2),
                max(0, (label_height - display_height) // 2),
            )
        image_x = event.x - offset[0]
        image_y = event.y - offset[1]
        if not (0 <= image_x < display_width and 0 <= image_y < display_height):
            return
        point = (
            image_x * source_width / display_width,
            image_y * source_height / display_height,
        )
        self.ruler_points.append(point)
        self._render_source_with_ruler_overlay(self.latest_source_frame)

        if len(self.ruler_points) < 2:
            self._update_calibration_status()
            self.set_status("تم اختيار النقطة الأولى؛ انقر النقطة الثانية.", "blue")
            return

        try:
            ref_len = self._reference_length_cm()
            self.cm_per_pixel = centimeters_per_pixel(
                self.ruler_points[0],
                self.ruler_points[1],
                ref_len,
            )
        except ValueError as exc:
            self.ruler_points = []
            self._render_source_with_ruler_overlay(self.latest_source_frame)
            self._update_calibration_status(error=str(exc))
            self.set_status(str(exc), "red")
            return

        h, w = self.latest_source_frame.shape[:2]
        self.calibration_frame_size = (w, h)
        self.calibration_mode = False
        if self.auto_frozen_for_calibration and self.camera_running:
            self.camera_frozen = False
        self.auto_frozen_for_calibration = False

        self._update_calibration_status()
        self._persist_settings()
        self._update_controls()
        self.set_status(f"اكتملت المعايرة: {ref_len:g} سم.", "green")

        if self.camera_running:
            self.next_capture_allowed_at = 0
            if not self.worker_busy:
                self._start_analysis(self.latest_source_frame, "camera", save_snapshot=False)
        else:
            self._refresh_static_measurement()

    def _refresh_static_measurement(self):
        if self.latest_source_frame is None or self.camera_running:
            return
        if self.worker_busy:
            self.request_id += 1
            self.worker_busy = False
        self._start_analysis(
            self.latest_source_frame,
            "image",
            save_snapshot=False,
        )

    def run_inference(
        self,
        frame_bgr,
        conf_threshold=None,
        scale=None,
        measure_mode=None,
        filter_noise=None,
    ):
        conf_val = self._current_conf() if conf_threshold is None else conf_threshold
        active_scale = self.cm_per_pixel if scale is None else scale
        mode = self.measure_mode_var.get() if measure_mode is None else measure_mode
        hide_noise = (
            bool(self.filter_noise_var.get()) if filter_noise is None else filter_noise
        )

        results = self.model(frame_bgr, conf=conf_val, verbose=False)[0]
        detections = []
        warnings = []

        for box in results.boxes:
            box_coordinates = tuple(float(value) for value in box.xyxy[0])
            x1, y1, x2, y2 = map(int, box_coordinates)
            class_id = int(box.cls[0])
            conf = float(box.conf[0])

            eng_label = self.model.names.get(class_id, str(class_id))
            if hide_noise and is_noise_label(eng_label):
                continue

            ar_label = translate_label(eng_label)

            detection = {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "eng_label": eng_label,
                "ar_label": ar_label,
                "conf": conf,
            }
            if active_scale is not None:
                try:
                    if mode == "oriented":
                        length_cm, rotated_box, method = oriented_object_length_cm(
                            frame_bgr, *box_coordinates, active_scale
                        )
                        detection["length_cm"] = length_cm
                        detection["measure_method"] = method
                        if rotated_box is not None:
                            detection["rotated_box"] = rotated_box
                    else:
                        detection["length_cm"] = bounding_box_length_cm(
                            *box_coordinates, active_scale
                        )
                        detection["measure_method"] = "bbox"
                except ValueError as exc:
                    detection["length_error"] = str(exc)
                    warnings.append(str(exc))
            detections.append(detection)
        return detections, warnings

    # ============ Export ============
    def save_current_image(self):
        if self.latest_annotated_frame is None:
            messagebox.showinfo("لا توجد صورة", "حلّل صورة أولاً قبل الحفظ.")
            return
        path = filedialog.asksaveasfilename(
            title="حفظ الصورة المحللة",
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg;*.jpeg"),
                ("BMP Image", "*.bmp"),
            ],
        )
        if not path:
            return
        try:
            saved = save_annotated_image(self.latest_annotated_frame, path)
        except (ValueError, OSError) as exc:
            messagebox.showerror("تعذر حفظ الصورة", str(exc))
            return
        self.set_status(f"تم حفظ الصورة في: {saved.name}", "green")

    def export_current_csv(self):
        if not self.latest_detections:
            messagebox.showinfo("لا توجد بيانات", "لا توجد كشوفات لتصديرها.")
            return
        path = filedialog.asksaveasfilename(
            title="تصدير نتائج القياس (CSV)",
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
        )
        if not path:
            return
        try:
            ref_len = self._reference_length_cm()
        except ValueError:
            ref_len = None
        try:
            saved = export_detections_csv(
                self.latest_detections,
                path,
                reference_length_cm=ref_len,
                cm_per_pixel=self.cm_per_pixel,
                source_name=self.latest_source_name,
            )
        except OSError as exc:
            messagebox.showerror("تعذر التصدير", str(exc))
            return
        self.set_status(f"تم تصدير النتائج إلى: {saved.name}", "green")

    # ============ Snapshots log ============
    def add_snapshot(self, orig_bgr, annotated_bgr, detections):
        timestamp = self.root.tk.call(
            "clock",
            "format",
            self.root.tk.call("clock", "seconds"),
            "-format",
            "%H:%M:%S",
        )
        summary = f"{timestamp} · {len(detections)} اكتشاف"

        self.snapshots.append(
            {
                "time": timestamp,
                "summary": summary,
                "orig": orig_bgr.copy(),
                "annotated": annotated_bgr.copy(),
                "detections": detections,
                "cm_per_pixel": self.cm_per_pixel,
                "ruler_points": list(self.ruler_points),
                "source_name": self.latest_source_name,
            }
        )

        if len(self.snapshots) > MAX_LOG_ITEMS:
            self.snapshots.pop(0)
            self.list_log.delete(0)

        self.list_log.insert("end", summary)
        self.list_log.selection_clear(0, "end")
        self.list_log.selection_set("end")
        self.list_log.see("end")
        self.lbl_snapshot_count.config(text=str(len(self.snapshots)))
        self._update_controls()

    def clear_snapshots(self):
        self.snapshots.clear()
        self.list_log.delete(0, "end")
        self.lbl_snapshot_count.config(text="0")
        self._update_controls()
        self.set_status("تم مسح سجل اللقطات.", "blue")

    def on_select_snapshot(self, _event):
        if not self.snapshots:
            return
        sel = self.list_log.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx < 0 or idx >= len(self.snapshots):
            return

        if self.camera_running and not self.camera_frozen:
            self.camera_frozen = True

        snap = self.snapshots[idx]
        self.calibration_mode = False
        self.auto_frozen_for_calibration = False
        self.latest_source_frame = snap["orig"].copy()
        self.latest_annotated_frame = snap["annotated"].copy()
        self.latest_detections = snap["detections"]
        self.latest_source_name = snap.get("source_name")
        self.cm_per_pixel = snap.get("cm_per_pixel")
        self.ruler_points = list(snap.get("ruler_points", []))
        h, w = self.latest_source_frame.shape[:2]
        self.calibration_frame_size = (w, h) if self.cm_per_pixel is not None else None

        self._update_calibration_status()
        self._render_source_with_ruler_overlay(snap["orig"])
        self.show_on_label(self.lbl_result_img, snap["annotated"])
        self.fill_table(snap["detections"])
        self._update_controls()
        self.set_status(f"عرض لقطة: {snap['time']}", "blue")

    # ============ Image ============
    def upload_image(self):
        if self.model is None or self.worker_busy:
            return
        self.stop_camera()
        path = filedialog.askopenfilename(
            title="اختر صورة",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not path:
            return

        try:
            image_data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        except (OSError, cv2.error) as exc:
            LOGGER.exception("Failed to read selected image: %s", path)
            messagebox.showerror("تعذر فتح الصورة", str(exc))
            return
        if img is None:
            messagebox.showerror("تعذر فتح الصورة", "تنسيق الصورة غير مدعوم أو الملف تالف.")
            return

        self.request_id += 1
        self.calibration_mode = False
        self.auto_frozen_for_calibration = False
        self._maybe_restore_saved_calibration(img)
        self.latest_source_frame = img.copy()
        self.latest_annotated_frame = None
        self.latest_detections = []
        self.latest_source_name = Path(path).name
        self.active_source = "image"
        self._render_source_with_ruler_overlay(img)
        self.clear_table()
        self.lbl_summary.config(text="جارٍ تحليل الصورة…")
        self.lbl_result_img.config(image="", text="جارٍ تحليل الصورة…")
        self.lbl_result_img.image = None
        self._start_analysis(img, "image")

    # ============ Camera ============
    def start_camera(self):
        if (
            self.camera_running
            or self.camera_starting
            or self.model is None
            or self.worker_busy
        ):
            return

        self.request_id += 1
        self.ruler_points = []
        self.cm_per_pixel = None
        self.calibration_frame_size = None
        self.calibration_mode = False
        self.camera_frozen = False
        self.auto_frozen_for_calibration = False
        self._update_calibration_status()
        self.frame_count = 0
        self.next_capture_allowed_at = 0
        while True:
            try:
                self.camera_frames.get_nowait()
            except queue.Empty:
                break
        camera_index = self._current_camera_index()
        self._persist_settings()
        self._open_camera_async(self.request_id, camera_index)

    def stop_camera(self, set_status=True):
        self.request_id += 1
        was_running = self.camera_running or self.camera_starting
        self.camera_running = False
        self.camera_starting = False
        self.camera_frozen = False
        self.auto_frozen_for_calibration = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        if was_running and self.active_source == "camera":
            self.active_source = None
        if set_status and was_running:
            self.set_status("تم إيقاف الكاميرا", "red")
        self._update_controls()

    def update_camera(self):
        if not self.camera_running:
            return
        self.after_id = None

        if self.camera_frozen:
            self.after_id = self.root.after(60, self.update_camera)
            return

        frame = None
        while True:
            try:
                frame_request_id, candidate = self.camera_frames.get_nowait()
            except queue.Empty:
                break
            if frame_request_id == self.request_id:
                frame = candidate
        if frame is None:
            self.after_id = self.root.after(30, self.update_camera)
            return

        if self.cm_per_pixel is None:
            self._maybe_restore_saved_calibration(frame)

        self.latest_source_frame = frame.copy()
        self._render_source_with_ruler_overlay(frame)

        self.frame_count += 1
        run_now = self.frame_count % INFER_EVERY_N_FRAMES == 0

        if run_now and not self.worker_busy and not self.calibration_mode:
            now_ms = int(self.root.tk.call("clock", "milliseconds"))
            if now_ms >= self.next_capture_allowed_at:
                self._start_analysis(frame, "camera")

        self.after_id = self.root.after(30, self.update_camera)


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
