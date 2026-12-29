import numpy as np


def detect_cushion_contact(previous_distance, current_distance, threshold=8.0):
    return float(previous_distance) > float(threshold) and float(current_distance) <= float(threshold)


def detect_ball_collision(history_a, history_b, ball_radius=14.0,
                          proximity_factor=1.15, direction_change_threshold=20.0,
                          speed_change_threshold=0.15, cooldown_frames=12):
    history_a = list(history_a)
    history_b = list(history_b)
    if len(history_a) < 5 or len(history_b) < 5:
        return None

    a = np.asarray(history_a[-5:], dtype=float)
    b = np.asarray(history_b[-5:], dtype=float)
    va_before = a[-2] - a[-4]
    vb_before = b[-2] - b[-4]
    va_after = a[-1] - a[-3]
    vb_after = b[-1] - b[-3]

    pa_old = a[-3]
    pb_old = b[-3]
    pa_before = a[-2]
    pb_before = b[-2]
    pa = a[-1]
    pb = b[-1]

    old_distance = float(np.linalg.norm(pa_old - pb_old))
    before_distance = float(np.linalg.norm(pa_before - pb_before))
    distance = float(np.linalg.norm(pa - pb))
    if distance > 2.0 * ball_radius * proximity_factor:
        return None
    if before_distance > 2.0 * ball_radius * 1.8:
        return None
    if distance > before_distance or before_distance >= old_distance:
        return None

    speed_a_before = float(np.linalg.norm(va_before))
    speed_b_before = float(np.linalg.norm(vb_before))
    speed_a_after = float(np.linalg.norm(va_after))
    speed_b_after = float(np.linalg.norm(vb_after))
    if speed_a_before < 1e-3 and speed_b_before < 1e-3:
        return None
    speed_change = max(
        abs(speed_a_before - speed_a_after) / max(speed_a_before, 1e-6),
        abs(speed_b_before - speed_b_after) / max(speed_b_before, 1e-6),
    )
    if speed_change < speed_change_threshold:
        return None

    def angle_change(before, after):
        before_norm = np.linalg.norm(before)
        after_norm = np.linalg.norm(after)
        if before_norm < 1e-6:
            return 0.0
        if after_norm < 1e-6:
            return 180.0
        cosine = np.dot(before, after) / (np.linalg.norm(before) * np.linalg.norm(after))
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    ca = angle_change(va_before, va_after)
    cb = angle_change(vb_before, vb_after)
    if max(ca, cb) < direction_change_threshold:
        return None
    return {
        "point": tuple(((pa + pb) / 2.0).tolist()),
        "distance": distance,
        "a_direction_change_deg": ca,
        "b_direction_change_deg": cb,
    }


def detect_cushion_event(history, table_bounds, ball_radius=28.5,
                         direction_change_threshold=20.0, cooldown_frames=12):
    history = list(history)
    if len(history) < 5:
        return None
    points = np.asarray(history[-5:], dtype=float)
    minimum_x, minimum_y, maximum_x, maximum_y = table_bounds

    incoming = points[-2] - points[-3]
    outgoing = points[-1] - points[-2]
    current = points[-2]
    if np.linalg.norm(incoming) < 1e-3 or np.linalg.norm(outgoing) < 1e-3:
        return None

    side = None
    normal = None
    if current[0] <= minimum_x + ball_radius:
        side, normal = "left", np.asarray([-1.0, 0.0])
    elif current[0] >= maximum_x - ball_radius:
        side, normal = "right", np.asarray([1.0, 0.0])
    elif current[1] <= minimum_y + ball_radius:
        side, normal = "top", np.asarray([0.0, -1.0])
    elif current[1] >= maximum_y - ball_radius:
        side, normal = "bottom", np.asarray([0.0, 1.0])
    if side is None:
        return None

    incoming_towards = float(np.dot(incoming, normal))
    outgoing_away = float(np.dot(outgoing, normal))
    if incoming_towards <= 0 or outgoing_away >= 0:
        return None

    cosine = np.dot(incoming, outgoing) / (
        np.linalg.norm(incoming) * np.linalg.norm(outgoing)
    )
    direction_change = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    if direction_change < direction_change_threshold:
        return None

    return {
        "point": tuple(current.tolist()),
        "side": side,
        "direction_change_deg": direction_change,
        "incoming_vector": tuple(incoming.tolist()),
        "outgoing_vector": tuple(outgoing.tolist()),
    }
