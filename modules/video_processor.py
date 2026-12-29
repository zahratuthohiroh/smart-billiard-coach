import cv2
import numpy as np
import tempfile
import os

def _video_bytes_to_tempfile(video_bytes: bytes) -> str:
    """Simpan bytes video ke file sementara agar OpenCV dapat membacanya."""
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp.write(video_bytes)
    temp.close()
    return temp.name

def get_video_info(video_bytes: bytes):
    """Ambil metadata video: resolusi, FPS, jumlah frame, dan durasi."""
    path = _video_bytes_to_tempfile(video_bytes)
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return None

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0.0

        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration": duration,
        }
    finally:
        cap.release()
        if os.path.exists(path):
            os.remove(path)

def read_frame(video_bytes: bytes, frame_number: int):
    """Ekstrak satu frame dan kembalikan dalam format RGB."""
    path = _video_bytes_to_tempfile(video_bytes)
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return None

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        success, frame = cap.read()
        if not success:
            return None

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
        if os.path.exists(path):
            os.remove(path)
