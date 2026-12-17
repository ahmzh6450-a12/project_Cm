import os
import csv
import math
import logging
import queue
import threading
from pathlib import Path
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ultralytics import YOLO
import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageFont, ImageDraw, ImageTk

from ruler_measure import bounding_box_length_cm, centimeters_per_pixel


# ======================
# قاموس الترجمة (نفس قاموسك)
arabic_labels = {
    '0': 'فئة 0', '1': 'فئة 1',
    'Adjustable Vise grips': 'ملزمة يدوية قابلة للضبط',
    'Adjustable Wrench old': 'مفتاح إنجليزي قديم',
    'Adjustable Wrench': 'مفتاح إنجليزي قابل للضبط',
    'Adjustable wrench': 'مفتاح ربط قابل للضبط',
    'Alan Wrench Set': 'طقم مفاتيح ألن',
    'Alen Wrench Black': 'مفتاح ألن أسود',
    'Alen Wrench Set': 'طقم مفاتيح ألن',
    'Alen Wrench T handle': 'مفتاح ألن بمقبض T',
    'Alen Wrench metal': 'مفتاح ألن معدني',
    'Alen Wrench red metal': 'مفتاح ألن معدني أحمر',
    'Allen Wrench set': 'طقم مفاتيح ألن سداسية',
    'Alligator Wrench': 'مفتاح التمساح',
    'Ball Point Hammer Black': 'مطرقة كروية سوداء',
    'Ball Point Hammer Wood Handle': 'مطرقة كروية بمقبض خشبي',
    'Basin Wrench': 'مفتاح حوض',
    'Bent Nose Pliers': 'زردية معقوفة الأنف',
    'Bionic Wrench': 'مفتاح بايونيك المتطور',
    'Box end wrench Black': 'مفتاح حلقي أسود',
    'Box end wrench': 'مفتاح حلقي',
    'Bung Wrench': 'مفتاح سدادات البراميل',
    'C Clamp Black': 'مرابط C أسود',
    'C Clamp': 'مرابط على شكل C',
    'Caliper': 'قدمة ذات ورنية (فرجار)',
    'Chain Nose Pliers': 'زردية أنف سلسلة',
    'Chave_Inglesa': 'مفتاح إنجليزي',
    'Combination Wrench': 'مفتاح ربط مشترك',
    'Cone Wrench': 'مفتاح مخروطي',
    'Dead Blow Hammer Wood Handle': 'مطرقة غير ارتدادية بمقبض خشبي',
    'Die Stock Holder Wrench': 'مفتاح حامل لقم القلاووظ',
    'Die': 'لقمة تسنين (داي)',
    'Double Box-end Wrench': 'مفتاح حلقي طرفين',
    'Double Open-end Wrench': 'مفتاح مفتوح الطرفين',
    'Drill': 'مثقاب (دريل)',
    'Driver': 'مفك / سائق براغي',
    'End Nipper Black': 'قاطعة أسلاك طرفية',
    'Face Spanner Wrench': 'مفتاح وجهي (سبانر)',
    'Flare Nut Wrench': 'مفتاح صواميل الأنابيب',
    'Flat Head Screwdriver': 'مفك براغي عادي (مسطح)',
    'Hammer Black': 'مطرقة سوداء',
    'Hammer Plastic Handle': 'مطرقة بمقبض بلاستيكي',
    'Hammer Wood Handle': 'مطرقة بمقبض خشبي',
    'Hammer Wrench': 'مفتاح مطرقة',
    'Hammer': 'مطرقة',
    'Hardhat': 'خوذة سلامة',
    'Hook Wrench': 'مفتاح خطافي',
    'Level': 'ميزان استواء (ميزان مياه)',
    'Line wrench Black': 'مفتاح خطوط أسود',
    'Linesman-s Pliers Black': 'زردية فني كهرباء سوداء',
    'Mallet Black': 'مطرقة مطاطية سوداء',
    'Mallet': 'مطرقة خشبية/مطاطية',
    'Measuring Tape': 'شريط قياس (متر)',
    'Needle Nose Pliers': 'زردية طويلة الأنف',
    'Nipper Pliers': 'زردية قاطعة',
    'Nuts': 'صواميل',
    'PARK TOOL BBT-9 BB BOTTOM BRACKET WRENCH': 'مفتاح دراجات بارك توول',
    'Paint Brush': 'فرشاة طلاء',
    'PaintBrush Black': 'فرشاة طلاء سوداء',
    'Philips Screwdriver': 'مفك صليبة (مصلب)',
    'Pipe Wrench': 'مفتاح مواسير',
    'Plaster Trowel': 'مسطرين لياسة',
    'Pliers Wrench': 'مفتاح زردية',
    'Pliers': 'زردية (كماشة)',
    'Ratcheting Wrench': 'مفتاح ربط بسقاطة (راشيت)',
    'Rope': 'حبل',
    'Ruler': 'مسطرة',
    'Saw Black': 'منشار أسود',
    'Screw Driver': 'مفك براغي',
    'Screw': 'برغي',
    'Screwdriver': 'مفك',
    'Shimano Pro HG Chain Tool': 'أداة سلسلة شيمانو',
    'Single Open-end Wrench': 'مفتاح مفتوح الطرف الواحد',
    'Socket Screwdriver': 'مفك لقم',
    'Socket Set': 'طقم لقم (طقم حبة)',
    'Socket Wrench': 'مفتاح لقم (مفتاح حبة)',
    'Socket set': 'طقم حبة',
    'Socket': 'لقمة (حبة)',
    'Spanner Wrench Black': 'مفتاح سبانر أسود',
    'Spanner Wrench double sided': 'مفتاح سبانر ثنائي الطرف',
    'Spanner Wrench': 'مفتاح سبانر',
    'Spring Joint Caliper': 'فرجار ذو مفصل نابض',
    'Straight Peen Hammer Black': 'مطرقة مستقيمة الرأس',
    'Tap Wrench': 'مفتاح ذكر القلاووظ',
    'Tap': 'ذكر قلاووظ',
    'Tape Measure': 'شريط قياس',
    'Tape mesure': 'مقياس شريط',
    'Tongue and Groove Pliers': 'زردية لسان وأخدود (كلابة)',
    'Tongue and groove wrench Black': 'مفتاح لسان وأخدود أسود',
    'Tool Box': 'صندوق أدوات',
    'Toolbox': 'صندوق العدة',
    'Torque Wrench': 'مفتاح عزم',
    'Triangular Socket Wrench': 'مفتاح لقم مثلث',
    'Wire Cutter Black': 'قاطع أسلاك أسود',
    'Wire Cutter': 'قاطع أسلاك',
    'Wrench and spanner wrench': 'مفتاح ربط وسبانر',
    'Wrench': 'مفتاح ربط',
    'chain wrench': 'مفتاح جنزير',
    'charuco board': 'لوحة معايرة تشاروكو',
    'compass': 'بوصلة / فرجار رسم',
    'hammer Black': 'مطرقة سوداء',
    'hammer': 'مطرقة',
    'phillips head screwdriver Black': 'مفك مصلب أسود',
    'plier': 'زردية',
    'pliers': 'كماشة',
    'rivet gun': 'فرد برشام',
    'scissors': 'مقص',
    'screw driver': 'مفك براغي',
    'screwdriver': 'مفك',
    'vise grip pliers': 'زردية ملزمة',
    'washer': 'حلقة معدنية (وردة)',
    'wrench 1-2': 'مفتاح 1/2 بوصة',
    'wrench 1-4': 'مفتاح 1/4 بوصة',
    'wrench 10mm': 'مفتاح 10 مم',
    'wrench 11-16': 'مفتاح 11/16 بوصة',
    'wrench 11mm': 'مفتاح 11 مم',
    'wrench 12mm': 'مفتاح 12 مم',
    'wrench 13-16': 'مفتاح 13/16 بوصة',
    'wrench 13mm': 'مفتاح 13 مم',
    'wrench 14mm': 'مفتاح 14 مم',
    'wrench 15mm': 'مفتاح 15 مم',
    'wrench 16mm': 'مفتاح 16 مم',
    'wrench 17mm': 'مفتاح 17 مم',
    'wrench 18mm': 'مفتاح 18 مم',
    'wrench 19mm': 'مفتاح 19 مم',
    'wrench 20mm': 'مفتاح 20 مم',
    'wrench 21mm': 'مفتاح 21 مم',
    'wrench 22mm': 'مفتاح 22 مم',
    'wrench 23mm': 'مفتاح 23 مم',
    'wrench 24mm': 'مفتاح 24 مم',
    'wrench 3-4': 'مفتاح 3/4 بوصة',
    'wrench 3-8': 'مفتاح 3/8 بوصة',
    'wrench 5-16': 'مفتاح 5/16 بوصة',
    'wrench 5-8': 'مفتاح 5/8 بوصة',
    'wrench 7-16': 'مفتاح 7/16 بوصة',
    'wrench 7-8': 'مفتاح 7/8 بوصة',
    'wrench 8-16': 'مفتاح 8/16 بوصة',
    'wrench 9-16': 'مفتاح 9/16 بوصة',
    'wrench Black': 'مفتاح ربط أسود',
    'wrench Double ended 1 1': 'مفتاح مزدوج الطرف 1 1',
    'wrench Double ended 10 11': 'مفتاح مزدوج 10-11',
    'wrench Double ended 11 10': 'مفتاح مزدوج 11-10',
    'wrench Double ended 12 13': 'مفتاح مزدوج 12-13',
    'wrench Double ended 13 12': 'مفتاح مزدوج 13-12',
    'wrench Double ended 14 15': 'مفتاح مزدوج 14-15',
    'wrench Double ended 15 14': 'مفتاح مزدوج 15-14',
    'wrench Double ended 16 17': 'مفتاح مزدوج 16-17',
    'wrench Double ended 17 16': 'مفتاح مزدوج 17-16',
    'wrench Double ended 18 19': 'مفتاح مزدوج 18-19',
    'wrench Double ended 20 18': 'مفتاح مزدوج 20-18',
    'wrench Double ended 20 22': 'مفتاح مزدوج 20-22',
    'wrench Double ended 22 19': 'مفتاح مزدوج 22-19',
    'wrench Double ended 3-4': 'مفتاح مزدوج 3/4',
    'wrench Double ended 5-8': 'مفتاح مزدوج 5/8',
    'wrench Double ended 6 7': 'مفتاح مزدوج 6-7',
    'wrench Double ended 7 6': 'مفتاح مزدوج 7-6',
    'wrench Double ended 7-16': 'مفتاح مزدوج 7/16',
    'wrench Double ended 7-8': 'مفتاح مزدوج 7/8',
    'wrench Double ended 8 9': 'مفتاح مزدوج 8-9',
    'wrench Double ended 9 8': 'مفتاح مزدوج 9-8',
    'wrench Double ended 9-16 1-2': 'مفتاح مزدوج 9/16-1/2',
    'wrench Double ended Black': 'مفتاح مزدوج أسود',
    'wrench Double ended': 'مفتاح مزدوج الطرف',
    'wrench': 'مفتاح ربط'
}
# ======================


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best.pt"
CONF = 0.25
DEFAULT_RULER_LENGTH_CM = 30.0
LOGGER = logging.getLogger(__name__)

# خط يدعم العربية (ويندوز)
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\trado.ttf",
]
FONT_SIZE = 24

# ✅ إعدادات الالتقاط المتتابع
CAPTURE_COOLDOWN_MS = 1200   # بعد كل لقطة انتظر 1.2 ثانية قبل لقطة جديدة
INFER_EVERY_N_FRAMES = 2     # حلّل كل فريمين لتخفيف الحمل
MAX_LOG_ITEMS = 50           # عدد اللقطات المحفوظة في السجل


def pick_font_path():
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def prepare_arabic(text: str) -> str:
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def try_read_training_map():
    base = PROJECT_DIR / "runs" / "detect"
    if not base.is_dir():
        return None

    candidates = list(base.rglob("results.csv"))

    if not candidates:
        return None

    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    results_path = candidates[0]

    try:
        with results_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return None
            last = rows[-1]

        map50_key = None
        map5095_key = None
        for k in last.keys():
            lk = k.lower()
            if "map50-95" in lk or "map50_95" in lk:
                map5095_key = k
            elif "map50" in lk and map50_key is None:
                map50_key = k

        out = {}
        if map50_key and last.get(map50_key):
            out["mAP50"] = last[map50_key]
        if map5095_key and last.get(map5095_key):
            out["mAP50-95"] = last[map5095_key]
        return out if out else None
    except (OSError, csv.Error, UnicodeError) as exc:
        LOGGER.warning("Could not read training metrics from %s: %s", results_path, exc)
        return None


def annotate_with_labels(frame_bgr, detections, font):
    out = frame_bgr.copy()

    # rectangles
    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # text via PIL
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img_pil)

    for det in detections:
        x1, y1 = det["x1"], det["y1"]
        ar_label = det["ar_label"]
        eng_label = det["eng_label"]
        conf = det["conf"]

        ar_text = prepare_arabic(f"{ar_label}")
        en_text = f"{eng_label} ({conf*100:.1f}%)"

        ty = max(0, y1 - (FONT_SIZE * 2 + 14))
        draw.text((x1, ty), ar_text, font=font, fill=(255, 255, 255))
        draw.text((x1, ty + FONT_SIZE + 4), en_text, font=font, fill=(255, 255, 255))
        if "length_cm" in det:
            draw.text(
                (x1, ty + (FONT_SIZE + 4) * 2),
                f"{det['length_cm']:.1f} cm",
                font=font,
                fill=(255, 255, 255),
            )

    out = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return out


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("قياس الأدوات بالمسطرة")
        self.root.geometry("1440x900")
        self.root.minsize(1120, 720)

        self.model = None

        font_path = pick_font_path()
        if font_path:
            self.font = ImageFont.truetype(font_path, FONT_SIZE)
        else:
            self.font = ImageFont.load_default()

        self.camera_running = False
        self.camera_starting = False
        self.camera_thread = None
        self.camera_frames = queue.Queue(maxsize=1)
        self.after_id = None
        self.frame_count = 0
        self.next_capture_allowed_at = 0
        self.snapshots = []
        self.reference_length_var = tk.StringVar(value=str(DEFAULT_RULER_LENGTH_CM))
        self.ruler_points = []
        self.cm_per_pixel = None
        self.calibration_mode = False
        self.latest_source_frame = None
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
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.training_map = try_read_training_map()
        self.update_accuracy_label()
        self.set_status("جارٍ تحميل نموذج الكشف…", "blue")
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
            padding=(12, 8),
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
        style.configure(
            "Secondary.TButton",
            font=("Segoe UI", 10),
            padding=(10, 8),
        )
        style.configure(
            "Danger.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(10, 8),
            foreground=self.colors["danger"],
        )
        style.configure(
            "Treeview",
            rowheight=28,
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

        header = tk.Frame(self.root, bg=self.colors["background"])
        header.pack(fill="x", padx=18, pady=(14, 8))
        title_block = tk.Frame(header, bg=self.colors["background"])
        title_block.pack(side="left", anchor="w")
        tk.Label(
            title_block,
            text="قياس الأدوات",
            font=("Segoe UI", 20, "bold"),
            fg=self.colors["text"],
            bg=self.colors["background"],
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="اكتشف الأدوات وقدّر طولها بعد معايرة المسطرة",
            font=("Segoe UI", 10),
            fg=self.colors["muted"],
            bg=self.colors["background"],
        ).pack(anchor="w", pady=(2, 0))
        self.lbl_accuracy = tk.Label(
            header,
            text="",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["background"],
        )
        self.lbl_accuracy.pack(side="right", anchor="e", padx=5)

        toolbar = tk.Frame(
            self.root,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
        )
        toolbar.pack(fill="x", padx=18, pady=(0, 8))
        controls = tk.Frame(toolbar, bg=self.colors["surface"])
        controls.pack(side="left", padx=10, pady=8)
        self.upload_button = ttk.Button(
            controls,
            text="تحميل صورة",
            command=self.upload_image,
            style="Primary.TButton",
        )
        self.upload_button.pack(side="left", padx=(0, 6))
        self.start_camera_button = ttk.Button(
            controls,
            text="تشغيل الكاميرا",
            command=self.start_camera,
            style="Secondary.TButton",
        )
        self.start_camera_button.pack(side="left", padx=6)
        self.stop_camera_button = ttk.Button(
            controls,
            text="إيقاف الكاميرا",
            command=self.stop_camera,
            style="Danger.TButton",
        )
        self.stop_camera_button.pack(side="left", padx=6)
        self.retry_model_button = ttk.Button(
            controls,
            text="إعادة تحميل النموذج",
            command=self._load_model_async,
            style="Secondary.TButton",
        )
        self.retry_model_button.pack(side="left", padx=6)
        self.lbl_status = tk.Label(
            toolbar,
            text="جاهز",
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
            anchor="e",
            wraplength=420,
        )
        self.lbl_status.pack(side="right", fill="x", expand=True, padx=14)

        ruler_controls = tk.Frame(
            self.root,
            bg=self.colors["surface"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
        )
        ruler_controls.pack(fill="x", padx=18, pady=(0, 10))
        tk.Label(
            ruler_controls,
            text="طول المسطرة المرجعي",
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=(12, 5), pady=9)
        self.reference_length_entry = tk.Entry(
            ruler_controls,
            textvariable=self.reference_length_var,
            width=8,
            font=("Segoe UI", 10),
            relief="solid",
            bd=1,
        )
        self.reference_length_entry.pack(side="left", padx=5, ipady=4)
        tk.Label(
            ruler_controls,
            text="سم",
            font=("Segoe UI", 10),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=(0, 10))
        self.calibrate_button = ttk.Button(
            ruler_controls,
            text="ابدأ المعايرة",
            command=self.begin_ruler_calibration,
            style="Secondary.TButton",
        )
        self.calibrate_button.pack(side="left", padx=5, pady=6)
        self.apply_length_button = ttk.Button(
            ruler_controls,
            text="تطبيق الطول",
            command=self.apply_reference_length,
            style="Secondary.TButton",
        )
        self.apply_length_button.pack(side="left", padx=5, pady=6)
        tk.Label(
            ruler_controls,
            text="انقر نقطتين على طرفي المسطرة · R لإعادة المعايرة",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
        ).pack(side="left", padx=10)
        self.lbl_calibration = tk.Label(
            ruler_controls,
            text="المعايرة: غير معاير — الأطوال غير متاحة",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["danger"],
            bg=self.colors["surface"],
        )
        self.lbl_calibration.pack(side="right", padx=12)

        workspace = tk.Frame(self.root, bg=self.colors["background"])
        workspace.pack(fill="both", expand=True, padx=18, pady=(0, 16))

        preview_area = tk.Frame(workspace, bg=self.colors["background"])
        preview_area.pack(side="left", fill="both", expand=True)
        original_card = tk.LabelFrame(
            preview_area,
            text="المعاينة",
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
            padx=8,
            pady=8,
        )
        original_card.pack(side="left", fill="both", expand=True, padx=(0, 7))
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
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
            padx=8,
            pady=8,
        )
        result_card.pack(side="left", fill="both", expand=True, padx=(7, 0))
        self.lbl_result_img = tk.Label(
            result_card,
            text="ستظهر الصورة المحللة هنا",
            font=("Segoe UI", 11),
            fg=self.colors["muted"],
            bg="#f8fafc",
            anchor="nw",
        )
        self.lbl_result_img.pack(fill="both", expand=True)

        info_panel = tk.Frame(
            workspace,
            bg=self.colors["surface"],
            width=430,
            highlightbackground=self.colors["border"],
            highlightthickness=1,
        )
        info_panel.pack(side="right", fill="y", padx=(12, 0))
        info_panel.pack_propagate(False)

        tk.Label(
            info_panel,
            text="الأجسام المكتشفة",
            font=("Segoe UI", 12, "bold"),
            fg=self.colors["text"],
            bg=self.colors["surface"],
        ).pack(anchor="w", padx=12, pady=(12, 3))
        self.lbl_summary = tk.Label(
            info_panel,
            text="لا توجد نتائج بعد",
            font=("Segoe UI", 9),
            fg=self.colors["muted"],
            bg=self.colors["surface"],
            anchor="w",
            wraplength=390,
        )
        self.lbl_summary.pack(fill="x", padx=12, pady=(0, 8))

        table_frame = tk.Frame(info_panel, bg=self.colors["surface"])
        table_frame.pack(fill="x", padx=8)
        columns = ("arabic", "english", "conf", "length", "x1", "y1", "x2", "y2")
        self.tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=9
        )
        self.tree.heading("arabic", text="الاسم بالعربي")
        self.tree.heading("english", text="الاسم بالإنجليزي")
        self.tree.heading("conf", text="الثقة %")
        self.tree.heading("length", text="الطول سم")
        self.tree.heading("x1", text="x1")
        self.tree.heading("y1", text="y1")
        self.tree.heading("x2", text="x2")
        self.tree.heading("y2", text="y2")

        self.tree.column("arabic", width=125, minwidth=100)
        self.tree.column("english", width=125, minwidth=100)
        self.tree.column("conf", width=58, minwidth=50)
        self.tree.column("length", width=70, minwidth=65)
        for c in ("x1", "y1", "x2", "y2"):
            self.tree.column(c, width=34, minwidth=30)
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
        history_header.pack(fill="x", padx=12, pady=(14, 4))
        tk.Label(
            history_header,
            text="سجل اللقطات",
            font=("Segoe UI", 11, "bold"),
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
        self.upload_button.configure(state="normal" if ready and idle else "disabled")
        self.start_camera_button.configure(
            state=(
                "normal"
                if ready
                and idle
                and not self.camera_running
                and not self.camera_starting
                and not (
                    self.camera_thread is not None
                    and self.camera_thread.is_alive()
                )
                else "disabled"
            )
        )
        self.stop_camera_button.configure(
            state="normal" if self.camera_running or self.camera_starting else "disabled"
        )
        self.retry_model_button.configure(
            state="normal" if self.model is None and idle else "disabled"
        )
        ruler_state = (
            "normal"
            if ready and idle and self.latest_source_frame is not None
            else "disabled"
        )
        self.reference_length_entry.configure(state=ruler_state)
        self.calibrate_button.configure(state=ruler_state)
        self.apply_length_button.configure(state=ruler_state)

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
                self.background_results.put(
                    ("model", request_id, model, None)
                )

        threading.Thread(target=load_model, name="model-loader", daemon=True).start()

    def _open_camera_async(self, request_id):
        self.camera_starting = True
        self.worker_busy = True
        self._update_controls()
        self.set_status("جارٍ الاتصال بالكاميرا…", "blue")

        def open_camera():
            cap = None
            opened = False
            try:
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    self.background_results.put(
                        (
                            "camera_open",
                            request_id,
                            None,
                            "لم يتم فتح الكاميرا. تحقق من الصلاحيات وأغلق البرامج "
                            "الأخرى التي تستخدمها.",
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

    def _start_analysis(self, frame, source, save_snapshot=True):
        if self.worker_busy or self.model is None:
            return False

        self.worker_busy = True
        request_id = self.request_id
        self.active_source = source
        frame_copy = frame.copy()
        self._update_controls()
        status = "جارٍ تحليل الصورة…" if source == "image" else "جارٍ تحليل بث الكاميرا…"
        self.set_status(status, "blue")

        def analyze():
            try:
                detections, warnings = self.run_inference(frame_copy)
                annotated = annotate_with_labels(frame_copy, detections, self.font)
                result = {
                    "frame": frame_copy,
                    "annotated": annotated,
                    "detections": detections,
                    "warnings": warnings,
                    "source": source,
                    "save_snapshot": save_snapshot,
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
                    self.active_source = "camera"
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

        if source == "image":
            self.show_on_label(self.lbl_orig_img, frame)
        self.show_on_label(self.lbl_result_img, annotated)
        self.fill_table(detections)
        if detections and result["save_snapshot"]:
            self.add_snapshot(frame, annotated, detections)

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
        self.stop_camera(set_status=False)
        if self.poll_after_id is not None:
            self.root.after_cancel(self.poll_after_id)
        while True:
            try:
                task, _, result, _ = self.background_results.get_nowait()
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
            self.tree.insert("", "end", values=(
                det["ar_label"],
                det["eng_label"],
                f"{conf_pct:.1f}",
                length_text,
                det["x1"], det["y1"], det["x2"], det["y2"]
            ))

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
        max_width = max_size[0] if available_width < 40 else min(
            max_size[0], available_width - 16
        )
        max_height = max_size[1] if available_height < 40 else min(
            max_size[1], available_height - 16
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
            color = "red"
        elif self.calibration_mode:
            text = "المعايرة: اختر نقطتين على المسطرة"
            color = "blue"
        elif self.cm_per_pixel is None:
            text = "المعايرة: غير معاير — الأطوال غير متاحة"
            color = "red"
        else:
            text = f"المعايرة: جاهز ({self.cm_per_pixel:.4f} سم/بكسل)"
            color = "green"
        self.lbl_calibration.config(text=text, fg=color)

    def begin_ruler_calibration(self):
        if self.worker_busy:
            return
        if self.latest_source_frame is None:
            self.set_status("حمّل صورة أو شغّل الكاميرا أولاً.", "red")
            return
        try:
            self._reference_length_cm()
        except ValueError as exc:
            messagebox.showerror("طول المسطرة غير صالح", str(exc))
            return

        self.ruler_points = []
        self.cm_per_pixel = None
        self.calibration_mode = True
        self.show_on_label(self.lbl_orig_img, self.latest_source_frame)
        self._update_calibration_status()
        self.set_status("انقر نقطتين على طرفي المسطرة في الصورة المعروضة.", "blue")

    def apply_reference_length(self):
        if len(self.ruler_points) != 2:
            self.begin_ruler_calibration()
            return
        try:
            self.cm_per_pixel = centimeters_per_pixel(
                self.ruler_points[0],
                self.ruler_points[1],
                self._reference_length_cm(),
            )
        except ValueError as exc:
            messagebox.showerror("تعذر تطبيق طول المسطرة", str(exc))
            return

        self.set_status(
            f"تم تحديث المعايرة: {self._reference_length_cm():g} سم.", "green"
        )
        self._update_calibration_status()
        self._refresh_static_measurement()

    def handle_recalibration_key(self, event):
        if event.widget is self.reference_length_entry:
            return None
        if self.worker_busy:
            return "break"
        self.begin_ruler_calibration()
        return "break"

    def on_calibration_click(self, event):
        if not self.calibration_mode or self.worker_busy:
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
        if not (
            0 <= image_x < display_width and 0 <= image_y < display_height
        ):
            return
        point = (
            image_x * source_width / display_width,
            image_y * source_height / display_height,
        )
        self.ruler_points.append(point)
        preview = self.latest_source_frame.copy()
        for selected_point in self.ruler_points:
            cv2.circle(
                preview, tuple(map(int, selected_point)), 6, (0, 255, 255), -1
            )
        if len(self.ruler_points) == 2:
            cv2.line(
                preview,
                tuple(map(int, self.ruler_points[0])),
                tuple(map(int, self.ruler_points[1])),
                (0, 255, 255),
                2,
            )
        self.show_on_label(self.lbl_orig_img, preview)
        if len(self.ruler_points) < 2:
            self._update_calibration_status()
            self.set_status("تم اختيار النقطة الأولى؛ انقر النقطة الثانية.", "blue")
            return

        try:
            self.cm_per_pixel = centimeters_per_pixel(
                self.ruler_points[0],
                self.ruler_points[1],
                self._reference_length_cm(),
            )
        except ValueError as exc:
            self.ruler_points = []
            self.show_on_label(self.lbl_orig_img, self.latest_source_frame)
            self._update_calibration_status(error=str(exc))
            self.set_status(str(exc), "red")
            return

        self.calibration_mode = False
        self._update_calibration_status()
        self.set_status(
            f"اكتملت المعايرة: {self._reference_length_cm():g} سم.", "green"
        )
        self._refresh_static_measurement()

    def _refresh_static_measurement(self):
        if self.latest_source_frame is None or self.camera_running:
            return
        self._start_analysis(
            self.latest_source_frame,
            "image",
            save_snapshot=False,
        )

    def run_inference(self, frame_bgr):
        results = self.model(frame_bgr, conf=CONF, verbose=False)[0]
        detections = []
        warnings = []
        scale = self.cm_per_pixel
        for box in results.boxes:
            box_coordinates = tuple(float(value) for value in box.xyxy[0])
            x1, y1, x2, y2 = map(int, box_coordinates)
            class_id = int(box.cls[0])
            conf = float(box.conf[0])

            eng_label = self.model.names.get(class_id, str(class_id))
            ar_label = arabic_labels.get(eng_label, eng_label)

            detection = {
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "eng_label": eng_label,
                "ar_label": ar_label,
                "conf": conf
            }
            if scale is not None:
                try:
                    detection["length_cm"] = bounding_box_length_cm(
                        *box_coordinates, scale
                    )
                except ValueError as exc:
                    detection["length_error"] = str(exc)
                    warnings.append(str(exc))
            detections.append(detection)
        return detections, warnings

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

        self.snapshots.append({
            "time": timestamp,
            "summary": summary,
            "orig": orig_bgr.copy(),
            "annotated": annotated_bgr.copy(),
            "detections": detections
        })

        # limit log
        if len(self.snapshots) > MAX_LOG_ITEMS:
            self.snapshots.pop(0)
            self.list_log.delete(0)

        self.list_log.insert("end", summary)
        self.list_log.selection_clear(0, "end")
        self.list_log.selection_set("end")
        self.list_log.see("end")
        self.lbl_snapshot_count.config(text=str(len(self.snapshots)))

    def on_select_snapshot(self, _event):
        if not self.snapshots:
            return
        sel = self.list_log.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx < 0 or idx >= len(self.snapshots):
            return

        snap = self.snapshots[idx]
        self.latest_source_frame = snap["orig"].copy()
        self.show_on_label(self.lbl_orig_img, snap["orig"])
        self.show_on_label(self.lbl_result_img, snap["annotated"])
        self.fill_table(snap["detections"])
        self.set_status(f"📌 عرض لقطة: {snap['time']}", "blue")

    # ============ Image ============
    def upload_image(self):
        if self.model is None or self.worker_busy:
            return
        self.stop_camera()
        path = filedialog.askopenfilename(
            title="اختر صورة",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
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
        self.ruler_points = []
        self.cm_per_pixel = None
        self.calibration_mode = False
        self._update_calibration_status()
        self.latest_source_frame = img.copy()
        self.active_source = "image"
        self.show_on_label(self.lbl_orig_img, img)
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
        self.calibration_mode = False
        self._update_calibration_status()
        self.frame_count = 0
        self.next_capture_allowed_at = 0
        while True:
            try:
                self.camera_frames.get_nowait()
            except queue.Empty:
                break
        self._open_camera_async(self.request_id)

    def stop_camera(self, set_status=True):
        self.request_id += 1
        was_running = self.camera_running or self.camera_starting
        self.camera_running = False
        self.camera_starting = False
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

        self.latest_source_frame = frame.copy()
        preview = frame.copy()
        for point in self.ruler_points:
            cv2.circle(
                preview, tuple(map(int, point)), 6, (0, 255, 255), -1
            )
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
                "Click 2 points on ruler",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
        self.show_on_label(self.lbl_orig_img, preview)

        self.frame_count += 1
        run_now = (self.frame_count % INFER_EVERY_N_FRAMES == 0)

        if run_now and not self.worker_busy:
            now_ms = int(self.root.tk.call("clock", "milliseconds"))
            if now_ms >= self.next_capture_allowed_at:
                self._start_analysis(frame, "camera")

        self.after_id = self.root.after(30, self.update_camera)


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
