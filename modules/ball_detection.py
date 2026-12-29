from pathlib import Path

def load_segmentation_model(weights_path="models/billiard_yolo11_seg.pt"):
    """
    Muat model YOLO11-Seg setelah file bobot tersedia.
    Mengembalikan model Ultralytics.
    """
    weights = Path(weights_path)
    if not weights.exists():
        raise FileNotFoundError(
            f"Bobot model belum ditemukan: {weights}. "
            "Siapkan atau latih model YOLO11-Seg terlebih dahulu."
        )

    from ultralytics import YOLO
    return YOLO(str(weights))

def detect_balls(model, frame, confidence=0.25):
    """Jalankan prediksi segmentasi pada satu frame."""
    return model.predict(frame, conf=confidence, verbose=False)
