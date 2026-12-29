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


def identify_ball_role(class_name, class_id=None):
    name = str(class_name).lower().replace("-", "_").replace(" ", "_")
    if "cue" in name or "white" in name:
        return "cue"
    if "ball" in name:
        return "object"
    return "unknown"


def extract_ball_detections(result, confidence=0.25):
    detections = []
    if result is None:
        return detections
    names = getattr(result, "names", {}) or {}
    boxes = getattr(result, "boxes", None)
    masks = getattr(result, "masks", None)
    if boxes is None:
        return detections
    import cv2
    import numpy as np

    for index, box in enumerate(boxes):
        conf = float(box.conf.item()) if getattr(box, "conf", None) is not None else 1.0
        if conf < confidence:
            continue
        class_id = int(box.cls.item()) if getattr(box, "cls", None) is not None else -1
        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
        role = identify_ball_role(class_name, class_id)
        if role == "unknown":
            continue

        centroid = None
        if masks is not None:
            try:
                mask = masks.data[index].detach().cpu().numpy()
                mask = cv2.resize(mask.astype(np.uint8), (result.orig_shape[1], result.orig_shape[0]))
                moments = cv2.moments(mask)
                if moments["m00"] > 0:
                    centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
            except Exception:
                centroid = None
        if centroid is None:
            xyxy = box.xyxy[0].detach().cpu().numpy()
            centroid = ((xyxy[0] + xyxy[2]) / 2.0, (xyxy[1] + xyxy[3]) / 2.0)

        track_id = None
        ids = getattr(boxes, "id", None)
        if ids is not None and index < len(ids):
            track_id = int(ids[index].item())
        detections.append({
            "centroid": tuple(map(float, centroid)),
            "class_id": class_id,
            "class_name": str(class_name),
            "role": role,
            "confidence": conf,
            "track_id": track_id,
        })
    return detections
