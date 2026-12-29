def load_depth_model(model_name="depth-anything/Depth-Anything-V2-Small-hf"):
    """
    Muat Depth Anything V2 melalui Transformers.
    Memerlukan dependensi transformers dan konfigurasi model yang sesuai.
    """
    from transformers import pipeline
    return pipeline(task="depth-estimation", model=model_name)

def estimate_depth(depth_pipeline, image):
    """Hasilkan estimasi depth untuk satu gambar."""
    return depth_pipeline(image)
