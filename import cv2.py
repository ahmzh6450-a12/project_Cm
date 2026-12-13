import cv2

for backend_name, backend in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", 0)]:
    print("\n==", backend_name, "==")
    for i in range(6):
        cap = cv2.VideoCapture(i, backend) if backend != 0 else cv2.VideoCapture(i)
        ok = cap.isOpened()
        print(f"index {i}: {'OK' if ok else 'NO'}")
        cap.release()
