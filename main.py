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


MODEL_PATH = "best.pt"
CONF = 0.25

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
    base = os.path.join(os.getcwd(), "runs", "detect")
    if not os.path.isdir(base):
        return None

    candidates = []
    for root, _, files in os.walk(base):
        if "results.csv" in files:
            candidates.append(os.path.join(root, "results.csv"))

    if not candidates:
        return None

    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    results_path = candidates[0]

    try:
        with open(results_path, "r", newline="", encoding="utf-8") as f:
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
    except Exception:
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

    out = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return out


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("نظام التعرف على الأدوات - صورة / كاميرا")
        self.root.geometry("1200x780")

        self.model = YOLO(MODEL_PATH)

        font_path = pick_font_path()
        if font_path:
            self.font = ImageFont.truetype(font_path, FONT_SIZE)
            self.font_info = f"الخط: {os.path.basename(font_path)}"
        else:
            self.font = ImageFont.load_default()
            self.font_info = "الخط: Default (قد لا يدعم العربية بالكامل)"

        self.cap = None
        self.camera_running = False
        self.after_id = None

        # ✅ جديد: التقاط متتابع بدون إيقاف الكاميرا
        self.frame_count = 0
        self.next_capture_allowed_at = 0  # وقت مسموح فيه الالتقاط (ms)
        self.snapshots = []  # list of dicts {time, detections, orig, annotated}

        self.build_ui()

        self.training_map = try_read_training_map()
        self.update_accuracy_label()

    def build_ui(self):
        top = tk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=10)

        tk.Button(top, text="📷 رفع صورة وتحليل", command=self.upload_image).pack(side="left", padx=5)
        tk.Button(top, text="🎥 تشغيل الكاميرا", command=self.start_camera).pack(side="left", padx=5)
        tk.Button(top, text="⛔ إيقاف الكاميرا", command=self.stop_camera).pack(side="left", padx=5)

        self.lbl_status = tk.Label(top, text="جاهز", fg="blue")
        self.lbl_status.pack(side="left", padx=15)

        self.lbl_accuracy = tk.Label(top, text="", fg="green")
        self.lbl_accuracy.pack(side="right")

        mid = tk.Frame(self.root)
        mid.pack(fill="both", expand=True, padx=10, pady=10)

        left = tk.LabelFrame(mid, text="الصورة الأصلية / بث الكاميرا")
        left.pack(side="left", fill="both", expand=True, padx=5)
        self.lbl_orig_img = tk.Label(left)
        self.lbl_orig_img.pack(fill="both", expand=True)

        right = tk.LabelFrame(mid, text="الصورة بعد التحليل")
        right.pack(side="left", fill="both", expand=True, padx=5)
        self.lbl_result_img = tk.Label(right)
        self.lbl_result_img.pack(fill="both", expand=True)

        bottom = tk.LabelFrame(self.root, text="النتائج (عربي + إنجليزي + الثقة + الإحداثيات)")
        bottom.pack(fill="both", expand=False, padx=10, pady=10)

        cols = ("arabic", "english", "conf", "x1", "y1", "x2", "y2")
        self.tree = ttk.Treeview(bottom, columns=cols, show="headings", height=7)
        self.tree.heading("arabic", text="الاسم بالعربي")
        self.tree.heading("english", text="الاسم بالإنجليزي")
        self.tree.heading("conf", text="الثقة %")
        self.tree.heading("x1", text="x1")
        self.tree.heading("y1", text="y1")
        self.tree.heading("x2", text="x2")
        self.tree.heading("y2", text="y2")

        self.tree.column("arabic", width=240)
        self.tree.column("english", width=240)
        self.tree.column("conf", width=80)
        for c in ("x1", "y1", "x2", "y2"):
            self.tree.column(c, width=60)

        self.tree.pack(fill="x", padx=5, pady=5)

        self.lbl_summary = tk.Label(bottom, text="ملخص: 0 كائن | متوسط الثقة: 0%", fg="purple")
        self.lbl_summary.pack(anchor="w", padx=5, pady=5)

        # ✅ سجل اللقطات تحت (بتتابع)
        log_frame = tk.Frame(bottom)
        log_frame.pack(fill="x", padx=5, pady=5)

        tk.Label(log_frame, text="سجل اللقطات (اضغط لعرض لقطة):").pack(anchor="w")

        self.list_log = tk.Listbox(log_frame, height=4)
        self.list_log.pack(fill="x")
        self.list_log.bind("<<ListboxSelect>>", self.on_select_snapshot)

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

    def show_on_label(self, label_widget, frame_bgr, target_width=560):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        w, h = img.size
        if w > target_width:
            scale = target_width / w
            img = img.resize((int(w * scale), int(h * scale)))

        tk_img = ImageTk.PhotoImage(img)
        label_widget.config(image=tk_img)
        label_widget.image = tk_img

    def run_inference(self, frame_bgr):
        results = self.model(frame_bgr, conf=CONF, verbose=False)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0])
            conf = float(box.conf[0])

            eng_label = self.model.names.get(class_id, str(class_id))
            ar_label = arabic_labels.get(eng_label, eng_label)

            detections.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "eng_label": eng_label,
                "ar_label": ar_label,
                "conf": conf
            })
        return detections

    # ============ Snapshots log ============
    def add_snapshot(self, orig_bgr, annotated_bgr, detections):
        t = self.root.winfo_fpixels('1i')  # dummy just to avoid unused? not needed
        # time string
        ts = self.root.tk.call('clock', 'format', self.root.tk.call('clock', 'seconds'),
                               '-format', '%H:%M:%S')
        summary = f"{ts} | objects: {len(detections)}"

        self.snapshots.append({
            "time": ts,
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

    def on_select_snapshot(self, event):
        if not self.snapshots:
            return
        sel = self.list_log.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx < 0 or idx >= len(self.snapshots):
            return

        snap = self.snapshots[idx]
        self.show_on_label(self.lbl_orig_img, snap["orig"])
        self.show_on_label(self.lbl_result_img, snap["annotated"])
        self.fill_table(snap["detections"])
        self.set_status(f"📌 عرض لقطة: {snap['time']}", "blue")

    # ============ Image ============
    def upload_image(self):
        self.stop_camera()
        path = filedialog.askopenfilename(
            title="اختر صورة",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("خطأ", "لم أستطع قراءة الصورة.")
            return

        self.set_status("🔎 جاري تحليل الصورة...", "blue")
        self.show_on_label(self.lbl_orig_img, img)

        detections = self.run_inference(img)
        annotated = annotate_with_labels(img, detections, self.font)

        self.show_on_label(self.lbl_result_img, annotated)
        self.fill_table(detections)

        if detections:
            self.add_snapshot(img, annotated, detections)

        self.set_status("✅ تم التحليل", "green")

    # ============ Camera ============
    def start_camera(self):
        if self.camera_running:
            return

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

        if not cap.isOpened():
            messagebox.showerror("خطأ", "❌ لا يمكن فتح الكاميرا (index 0). أغلق البرامج التي تستخدم الكاميرا وتأكد من الصلاحيات.")
            return

        self.cap = cap
        self.camera_running = True
        self.frame_count = 0
        self.next_capture_allowed_at = 0

        self.set_status("🎥 الكاميرا تعمل - سيتم الالتقاط عند اكتشاف أداة...", "green")
        self.update_camera()

    def stop_camera(self, set_status=True):
        self.camera_running = False
        if self.after_id:
            try:
                self.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        if set_status:
            self.set_status("⛔ تم إيقاف الكاميرا", "red")

    def update_camera(self):
        if not self.camera_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.set_status("⚠️ تعذر قراءة فريم من الكاميرا", "red")
            self.stop_camera()
            return

        # عرض بث الكاميرا
        self.show_on_label(self.lbl_orig_img, frame)

        self.frame_count += 1
        run_now = (self.frame_count % INFER_EVERY_N_FRAMES == 0)

        if run_now:
            now_ms = int(self.root.tk.call('clock', 'milliseconds'))

            # لا تلتقط إذا ما زال وقت الانتظار شغال
            if now_ms >= self.next_capture_allowed_at:
                detections = self.run_inference(frame)

                if detections:
                    annotated = annotate_with_labels(frame, detections, self.font)

                    # اعرض النتيجة
                    self.show_on_label(self.lbl_result_img, annotated)
                    self.fill_table(detections)

                    # أضف للسجل
                    self.add_snapshot(frame, annotated, detections)

                    self.set_status("✅ تم اكتشاف أداة - تم الالتقاط وعرض النتيجة (الكاميرا مستمرة)", "blue")

                    # ✅ فعل فترة انتظار قبل لقطة جديدة
                    self.next_capture_allowed_at = now_ms + CAPTURE_COOLDOWN_MS
                else:
                    # لا يوجد اكتشاف
                    self.clear_table()
                    self.lbl_summary.config(text="ملخص: 0 كائن | متوسط الثقة: 0%")

        self.after_id = self.root.after(30, self.update_camera)


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
