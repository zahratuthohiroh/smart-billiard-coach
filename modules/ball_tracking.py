def update_tracks(tracker, detections):
    """
    Titik integrasi tracking antar-frame.
    Implementasi tracker akan ditentukan setelah format deteksi YOLO diuji.
    """
    return tracker.update(detections)
