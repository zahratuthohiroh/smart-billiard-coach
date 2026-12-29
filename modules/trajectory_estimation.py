import numpy as np

def estimate_direction(previous_point, current_point):
    """Hitung perpindahan dan sudut arah dalam derajat."""
    dx = float(current_point[0] - previous_point[0])
    dy = float(current_point[1] - previous_point[1])
    angle = float(np.degrees(np.arctan2(-dy, dx)))
    distance = float(np.hypot(dx, dy))
    return {"dx": dx, "dy": dy, "distance_px": distance, "angle_deg": angle}

def estimate_velocity(previous_point, current_point, fps, frame_gap=1):
    """Estimasi kecepatan dalam piksel/detik."""
    if fps <= 0 or frame_gap <= 0:
        raise ValueError("FPS dan frame_gap harus lebih besar dari nol.")
    movement = estimate_direction(previous_point, current_point)
    movement["speed_px_s"] = movement["distance_px"] * fps / frame_gap
    return movement
