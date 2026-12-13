import cv2
import math
from ultralytics import YOLO

# 1️⃣ تحميل النموذج
model = YOLO("best.pt")

# 2️⃣ قراءة الصورة
img = cv2.imread("test2.jpg")
if img is None:
    raise FileNotFoundError("لم يتم العثور على test.jpg داخل نفس المجلد")

# 🔹 تصغير الصورة لو كانت كبيرة (صور الجوال)
max_w = 1280
h, w = img.shape[:2]
if w > max_w:
    scale = max_w / w
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

points = []

# 3️⃣ دالة الماوس لاختيار نقطتين على المسطرة
def mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))

# 4️⃣ عرض الصورة
cv2.namedWindow("image", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("image", mouse)

print("👉 اضغط نقطتين على طرفي المسطرة (30 سم) ثم اضغط S للمتابعة")

# 5️⃣ انتظار اختيار النقطتين
while True:
    show = img.copy()

    # ارسم النقاط المختارة
    for p in points:
        cv2.circle(show, p, 6, (0, 255, 255), -1)

    # تعليمات على الشاشة
    cv2.putText(show, "Click 2 points on the ruler, then press S",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # إذا نقطتين ارسم خط بينهم
    if len(points) == 2:
        cv2.line(show, points[0], points[1], (0, 255, 255), 2)
        cv2.putText(show, "Now press S",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("image", show)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s') and len(points) == 2:  # زر S
        break
    if key == 27:  # ESC للخروج
        cv2.destroyAllWindows()
        exit()

# 6️⃣ طول المسطرة الحقيقي
REAL_LENGTH_CM = 25

pixel_length = math.dist(points[0], points[1])
cm_per_pixel = REAL_LENGTH_CM / pixel_length

# 7️⃣ تشغيل YOLO على الصورة
result = model(img)[0]

# 8️⃣ حساب الطول وكتابة النتيجة
for box in result.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    length_pixel = max(x2 - x1, y2 - y1)
    length_cm = length_pixel * cm_per_pixel

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f"{length_cm:.1f} cm",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

# 9️⃣ عرض النتيجة النهائية
cv2.imshow("result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
