from collections import deque

import numpy as np


class TrajectoryEstimator:
    def __init__(self, smoothing_window=5, max_history=300):
        self.smoothing_window = max(1, int(smoothing_window))
        self.history = {}
        self.max_history = max_history

    def update(self, track_id, point, frame_index, timestamp=None):
        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.max_history)
        self.history[track_id].append({
            "point": tuple(map(float, point)),
            "frame": int(frame_index),
            "timestamp": float(timestamp if timestamp is not None else frame_index),
        })
        return self.get_position(track_id)

    def get_position(self, track_id):
        entries = list(self.history.get(track_id, []))
        if not entries:
            return None
        points = np.asarray([entry["point"] for entry in entries[-self.smoothing_window:]], dtype=float)
        return tuple(np.mean(points, axis=0))

    def get_history(self, track_id):
        return [entry["point"] for entry in self.history.get(track_id, [])]


def estimate_direction(previous_point, current_point):
    dx = float(current_point[0] - previous_point[0])
    dy = float(current_point[1] - previous_point[1])
    angle = (float(np.degrees(np.arctan2(dy, dx))) + 360.0) % 360.0
    distance = float(np.hypot(dx, dy))
    return {"dx": dx, "dy": dy, "distance_px": distance, "angle_deg": angle}


def estimate_velocity(previous_point, current_point, fps, frame_gap=1, scale_x=1.0, scale_y=1.0):
    if fps <= 0 or frame_gap <= 0:
        raise ValueError("FPS dan frame_gap harus lebih besar dari nol.")
    previous = np.asarray(previous_point, dtype=float)
    current = np.asarray(current_point, dtype=float)
    displacement = (current - previous) * np.asarray([scale_x, scale_y], dtype=float)
    distance = float(np.linalg.norm(displacement))
    angle = (float(np.degrees(np.arctan2(displacement[1], displacement[0]))) + 360.0) % 360.0
    return {
        "dx": float(displacement[0]),
        "dy": float(displacement[1]),
        "distance_px": distance,
        "angle_deg": angle,
        "direction_deg": angle,
        "speed_px_s": distance * fps / frame_gap,
        "speed": distance * fps / frame_gap,
    }


def smooth_points(points, window=5):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or len(points) == 0:
        return np.empty((0, 2), dtype=float)
    window = max(1, int(window))
    kernel = np.ones(window, dtype=float) / window
    smoothed = np.empty_like(points)
    smoothed[:, 0] = np.convolve(points[:, 0], kernel, mode="same")
    smoothed[:, 1] = np.convolve(points[:, 1], kernel, mode="same")
    return smoothed


def predict_next_points(points, steps=20):
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return np.empty((0, 2), dtype=float)
    if len(points) == 1:
        return np.repeat(points[-1:].copy(), steps, axis=0)
    recent = points[-min(5, len(points)):]
    velocity = np.mean(np.diff(recent, axis=0), axis=0)
    return np.asarray([points[-1] + velocity * i for i in range(1, steps + 1)])


def estimate_calibrated_velocity(previous_point, current_point, fps,
                                  previous_frame, current_frame,
                                  table_width_cm=None, table_height_cm=None,
                                  table_width_units=284.0, table_height_units=142.0):
    previous = np.asarray(previous_point, dtype=float)
    current = np.asarray(current_point, dtype=float)
    frame_gap = int(current_frame) - int(previous_frame)
    if fps <= 0 or frame_gap <= 0:
        raise ValueError("FPS dan selisih frame harus lebih besar dari nol.")

    displacement_units = current - previous
    distance_units = float(np.linalg.norm(displacement_units))
    elapsed_seconds = frame_gap / float(fps)
    direction = (float(np.degrees(np.arctan2(displacement_units[1], displacement_units[0]))) + 360.0) % 360.0

    result = {
        "distance_units": distance_units,
        "speed_units_per_s": distance_units / elapsed_seconds,
        "direction_deg": direction,
        "frame_gap": frame_gap,
        "elapsed_seconds": elapsed_seconds,
    }
    if table_width_cm is not None and table_height_cm is not None:
        scale_x = float(table_width_cm) / float(table_width_units)
        scale_y = float(table_height_cm) / float(table_height_units)
        displacement_cm = displacement_units * np.asarray([scale_x, scale_y], dtype=float)
        distance_cm = float(np.linalg.norm(displacement_cm))
        result.update({
            "displacement_cm": tuple(displacement_cm),
            "distance_cm": distance_cm,
            "speed_cm_s": distance_cm / elapsed_seconds,
            "speed_m_s": (distance_cm / 100.0) / elapsed_seconds,
            "scale_cm_per_unit": (scale_x, scale_y),
        })
    else:
        result.update({
            "displacement_cm": None,
            "distance_cm": None,
            "speed_cm_s": None,
            "speed_m_s": None,
            "scale_cm_per_unit": None,
        })
    return result
