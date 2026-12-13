import cv2
import math
from ultralytics import YOLO

# ===== إعدادات =====
MODEL_PATH = "best.pt"
REFERENCE_LENGTH_CM = 30  # ✏️ غيّرها حسب طول المسطرة
CONF = 0.15
# ===================

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("❌ لا يمكن فتح الكاميرا")

points = []
cm_per_pixel = None

# اختيار نقطتين على المسطرة
def mouse(event, x, y, flags, param):
    global points, cm_per_pixel
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))
        if len(points) == 2:
            pixel_len = math.dist(points[0], points[1])
            cm_per_pixel = REFERENCE_LENGTH_CM / pixel_len
            print("✅ تم تحديد المقياس")

cv2.namedWindow("camera")
cv2.setMouseCallback("camera", mouse)

print("📌 ضع المسطرة أمام الكاميرا")
print("📌 اضغط نقطتين على طرفي المسطرة")
print("📌 بعد ذلك يبدأ القياس تلقائيًا")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    show = frame.copy()

    # رسم نقاط المسطرة
    for p in points:
        cv2.circle(show, p, 6, (0, 255, 255), -1)
    if len(points) == 2:
        cv2.line(show, points[0], points[1], (0, 255, 255), 2)

    if cm_per_pixel is not None:
        results = model(frame, conf=CONF)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            length_pixel = max(x2 - x1, y2 - y1)
            length_cm = length_pixel * cm_per_pixel

            cv2.rectangle(show, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(show, f"{length_cm:.1f} cm",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(show, f"Scale ready ({cm_per_pixel:.4f} cm/px)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    else:
        cv2.putText(show, "Click 2 points on the ruler",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.imshow("camera", show)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    if key == ord('r'):  # إعادة ضبط المسطرة
        points = []
        cm_per_pixel = None

cap.release()
cv2.destroyAllWindows()
