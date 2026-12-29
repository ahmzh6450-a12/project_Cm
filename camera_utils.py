"""Camera discovery and cross-backend capture opening helpers."""

import cv2


def open_camera_capture(camera_index: int):
    """Try common OpenCV backends on Windows/Linux and return an opened VideoCapture."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
    for backend in backends:
        cap = (
            cv2.VideoCapture(camera_index)
            if backend is None
            else cv2.VideoCapture(camera_index, backend)
        )
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            cap.release()
    return None


def discover_cameras(max_index: int = 4) -> list[int]:
    """Return available camera indices in [0, max_index)."""
    found = []
    for idx in range(max(1, max_index)):
        cap = open_camera_capture(idx)
        if cap is not None:
            found.append(idx)
            cap.release()
    return found
