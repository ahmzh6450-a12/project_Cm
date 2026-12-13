import os
import csv
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ultralytics import YOLO
import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageFont, ImageDraw, ImageTk


# ======================
# 1) ضع قاموسك هنا (نفس القاموس الطويل عندك)
arabic_labels = {
    # ضع قاموسك كامل هنا...
    "Adjustable Wrench": "مفتاح إنجليزي قابل للضبط",
    "Hammer": "مطرقة",
}
# ======================

MODEL_PATH = "best.pt"
CONF = 0.25

# خط يدعم العربية (ويندوز)
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\trado.ttf",  # Traditional Arabic (إن وجد)
]
FONT_SIZE = 24


def pick_font_path():
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def prepare_arabic(text: str) -> str:
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def try_read_training_map():
    """
    يحاول قراءة mAP من ملفات تدريب Ultralytics إن وجدت داخل runs/detect/*/results.csv
    هذه ليست "دقة" للصورة الحالية، بل دقة نموذجك على داتا التقييم (إن كانت موجودة).
    """
    base = os.path.join(os.getcwd(), "runs", "detect")
    if not os.path.isdir(base):
        return None

    candidates = []
    for root, dirs, files in os.walk(base):
        if "results.csv" in files:
            path = os.path.join(root, "results.csv")
            candidates.append(path)

    if not candidates:
        return None

    # اختر أحدث ملف
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    results_path = candidates[0]

    try:
        with open(results_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return None
            last = rows[-1]

        # أسماء أعمدة شائعة في Ultralytics (قد تختلف حسب الإصدار)
        # نجرب التقاط أي عمود يحتوي mAP50 و mAP50-95
        map50_key = None
        map5095_key = None
        for k in last.keys():
            lk = k.lower()
            if "map50-95" in lk or "map50_95" in lk:
                map5095_key = k
            elif "map50" in lk and map50_key is None:
                map50_key = k

        out = {}
        if map50_key and last.get(map50_key) not in (None, ""):
            out["mAP50"] = last[map50_key]
        if map5095_key and last.get(map5095_key) not in (None, ""):
            out["mAP50-95"] = last[map5095_key]

        return out if out else None
    except Exception:
        return None


def annotate_with_arabic(frame_bgr, detections, font):
    """
    detections: list of dict {x1,y1,x2,y2, ar_label, conf, eng_label}
    يرسم المستطيلات بـ OpenCV ويكتب النص العربي بـ PIL مرة واحدة لكل فريم.
    """
    out = frame_bgr.copy()

    # 1) rectangles (OpenCV)
    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 2) Arabic text (PIL) once
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img_pil)

    for det in detections:
        x1, y1 = det["x1"], det["y1"]
        ar_label = det["ar_label"]
        conf = det["conf"]

        text = f"{ar_label}  ({conf*100:.1f}%)"
        text = prepare_arabic(text)

        ty = max(0, y1 - (FONT_SIZE + 10))
        draw.text((x1, ty), text, font=font, fill=(255, 255, 255))

    out = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return out


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("نظام التعرف على الأدوات - صورة / كاميرا")
        self.root.geometry("1200x700")

        # Model
        self.model = YOLO(MODEL_PATH)

        # Font
        font_path = pick_font_path()
        if font_path:
            self.font = ImageFont.truetype(font_path, FONT_SIZE)
            self.font_info = f"الخط: {os.path.basename(font_path)}"
        else:
            self.font = ImageFont.load_default()
            self.font_info = "الخط: Default (قد لا يدعم العربية بالكامل)"

        # Camera
        self.cap = None
        self.camera_running = False
        self.after_id = None

        # Images cache for Tkinter
        self.tk_orig = None
        self.tk_result = None

        # UI
        self.build_ui()

        # Try read training accuracy
        self.training_map = try_read_training_map()
        self.update_accuracy_label()

    def build_ui(self):
        top = tk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=10)

        btn_upload = tk.Button(top, text="📷 رفع صورة وتحليل", command=self.upload_image)
        btn_upload.pack(side="left", padx=5)

        btn_start = tk.Button(top, text="🎥 تشغيل الكاميرا", command=self.start_camera)
        btn_start.pack(side="left", padx=5)

        btn_stop = tk.Button(top, text="⛔ إيقاف الكاميرا", command=self.stop_camera)
        btn_stop.pack(side="left", padx=5)

        self.lbl_status = tk.Label(top, text="جاهز", fg="blue")
        self.lbl_status.pack(side="left", padx=15)

        self.lbl_accuracy = tk.Label(top, text="", fg="green")
        self.lbl_accuracy.pack(side="right")

        mid = tk.Frame(self.root)
        mid.pack(fill="both", expand=True, padx=10, pady=10)

        # Original image
        left = tk.LabelFrame(mid, text="الصورة الأصلية / بث الكاميرا")
        left.pack(side="left", fill="both", expand=True, padx=5)

        self.lbl_orig_img = tk.Label(left)
        self.lbl_orig_img.pack(fill="both", expand=True)

        # Result image
        right = tk.LabelFrame(mid, text="الصورة بعد التحليل")
        right.pack(side="left", fill="both", expand=True, padx=5)

        self.lbl_result_img = tk.Label(right)
        self.lbl_result_img.pack(fill="both", expand=True)

        bottom = tk.LabelFrame(self.root, text="النتائج (الاسم - الثقة - الإحداثيات)")
        bottom.pack(fill="both", expand=False, padx=10, pady=10)

        columns = ("arabic", "english", "conf", "x1", "y1", "x2", "y2")
        self.tree = ttk.Treeview(bottom, columns=columns, show="headings", height=8)
        self.tree.heading("arabic", text="الاسم بالعربي")
        self.tree.heading("english", text="الاسم بالإنجليزي")
        self.tree.heading("conf", text="الثقة %")
        self.tree.heading("x1", text="x1")
        self.tree.heading("y1", text="y1")
        self.tree.heading("x2", text="x2")
        self.tree.heading("y2", text="y2")

        self.tree.column("arabic", width=220)
        self.tree.column("english", width=220)
        self.tree.column("conf", width=80)
        for c in ("x1", "y1", "x2", "y2"):
            self.tree.column(c, width=60)

        self.tree.pack(fill="x", padx=5, pady=5)

        self.lbl_summary = tk.Label(bottom, text=f"ملخص: 0 كائن | متوسط الثقة: 0%", fg="purple")
        self.lbl_summary.pack(anchor="w", padx=5, pady=5)

        self.lbl_font = tk.Label(bottom, text=self.font_info, fg="gray")
        self.lbl_font.pack(anchor="w", padx=5)

    def set_status(self, txt, color="blue"):
        self.lbl_status.config(text=txt, fg=color)

    def update_accuracy_label(self):
        if self.training_map:
            parts = []
            if "mAP50" in self.training_map:
                parts.append(f"mAP50: {self.training_map['mAP50']}")
            if "mAP50-95" in self.training_map:
                parts.append(f"mAP50-95: {self.training_map['mAP50-95']}")
            self.lbl_accuracy.config(text=" | ".join(parts))
        else:
            self.lbl_accuracy.config(text="الدقة (mAP): غير متاحة (لا يوجد runs/detect/results.csv)")

    def clear_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

    def fill_table(self, detections):
        self.clear_table()
        if not detections:
            self.lbl_summary.config(text="ملخص: 0 كائن | متوسط الثقة: 0%")
            return

        confs = []
        for det in detections:
            conf_pct = det["conf"] * 100
            confs.append(conf_pct)
            self.tree.insert("", "end", values=(
                det["ar_label"],
                det["eng_label"],
                f"{conf_pct:.1f}",
                det["x1"], det["y1"], det["x2"], det["y2"]
            ))

        avg = sum(confs) / len(confs)
        self.lbl_summary.config(text=f"ملخص: {len(detections)} كائن | متوسط الثقة: {avg:.1f}%")

    def show_on_la
