import threading
import time


_depth_model = None
_depth_model_name = None
_depth_model_lock = threading.Lock()


def load_depth_model(model_name="depth-anything/Depth-Anything-V2-Small-hf"):
    """Muat satu pipeline Depth Anything V2 dan gunakan kembali instance tersebut."""
    global _depth_model, _depth_model_name
    try:
        from transformers import pipeline
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Dependensi Depth Anything belum tersedia. Instal transformers dan torch "
            "sebelum memuat model."
        ) from error

    with _depth_model_lock:
        if _depth_model is not None and _depth_model_name == model_name:
            return _depth_model
        started = time.perf_counter()
        device = "cpu"
        _depth_model = pipeline(
            task="depth-estimation",
            model=model_name,
            device=-1,
        )
        _depth_model_name = model_name
        _depth_model.load_seconds = time.perf_counter() - started
        _depth_model.model_name = model_name
        _depth_model.device_name = device
        return _depth_model


def estimate_depth(depth_pipeline, image, inference_size=384, color_format="RGB"):
    """Jalankan inference depth dan kembalikan map relatif plus visualisasi."""
    import cv2
    import numpy as np
    from PIL import Image

    if depth_pipeline is None:
        raise ValueError("Depth pipeline belum dimuat.")
    if image is None:
        raise ValueError("Gambar depth tidak boleh kosong.")

    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Frame harus berupa array RGB/BGR dengan 3 channel.")
        if color_format.upper() == "BGR":
            rgb_array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        else:
            rgb_array = array
        pil_image = Image.fromarray(np.asarray(rgb_array, dtype=np.uint8))
        original_height, original_width = array.shape[:2]
    else:
        pil_image = image.convert("RGB")
        original_width, original_height = pil_image.size

    inference_size = max(128, int(inference_size))
    scale = inference_size / max(original_width, original_height)
    resized_width = max(32, int(round(original_width * scale)))
    resized_height = max(32, int(round(original_height * scale)))
    pil_image = pil_image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)

    started = time.perf_counter()
    output = depth_pipeline(pil_image)
    inference_seconds = time.perf_counter() - started

    depth_image = output["depth"] if isinstance(output, dict) else output
    if hasattr(depth_image, "convert"):
        depth_array = np.asarray(depth_image.convert("F"), dtype=np.float32)
    else:
        depth_array = np.asarray(depth_image, dtype=np.float32)

    depth_array = cv2.resize(
        depth_array,
        (original_width, original_height),
        interpolation=cv2.INTER_LINEAR,
    )
    minimum = float(np.min(depth_array))
    maximum = float(np.max(depth_array))
    if maximum - minimum > 1e-6:
        normalized = (depth_array - minimum) / (maximum - minimum)
    else:
        normalized = np.zeros_like(depth_array, dtype=np.float32)

    depth_gray = np.asarray(normalized * 255.0, dtype=np.uint8)
    depth_color = cv2.applyColorMap(depth_gray, cv2.COLORMAP_TURBO)
    depth_color = cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB)

    return {
        "depth": Image.fromarray(depth_gray),
        "depth_relative": normalized,
        "depth_gray": depth_gray,
        "depth_color": depth_color,
        "shape": (original_height, original_width),
        "inference_seconds": inference_seconds,
        "load_seconds": getattr(depth_pipeline, "load_seconds", None),
        "model_name": getattr(depth_pipeline, "model_name", None),
        "device": getattr(depth_pipeline, "device_name", "cpu"),
        "inference_size": (resized_height, resized_width),
    }
