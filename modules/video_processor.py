import cv2
import numpy as np
import tempfile
import os
import time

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


def process_video_bytes(video_bytes, model, confidence=0.25, homography=None,
                        table_size=(284.0, 142.0), progress_callback=None,
                        max_frames=None, output_path=None, depth_pipeline=None,
                        depth_stride=5, depth_size=384, ball_diameter_cm=None,
                        table_width_cm=None, table_height_cm=None,
                        calibrated_units=None):
    """Proses video offline dengan YOLO tracking dan analisis lintasan."""
    processing_started = time.perf_counter()
    from modules.ball_detection import extract_ball_detections
    from modules.ball_tracking import CentroidTracker
    from modules.table_calibration import transform_point
    from modules.trajectory_estimation import predict_next_points
    from modules.collision_detection import detect_ball_collision, detect_cushion_event
    from modules.visualization import draw_analysis
    from modules.trajectory_estimation import estimate_calibrated_velocity

    path = _video_bytes_to_tempfile(video_bytes)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("Video tidak dapat dibaca.")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    track_roles = {}
    collision_events = []
    cushion_events = []
    table_histories = {}
    pixel_histories = {}
    pair_cooldowns = {}
    cushion_cooldowns = {}
    cooldown_frames = 12
    depth_events = []
    position_rows = []
    previous_track_positions = {}
    fallback_tracker = CentroidTracker(max_disappeared=12, max_distance=max(width, height) * 0.12)
    frame_index = 0

    try:
        while True:
            success, frame_bgr = cap.read()
            if not success:
                break
            if max_frames is not None and frame_index >= max_frames:
                break

            if depth_pipeline is not None and frame_index % max(1, int(depth_stride)) == 0:
                from modules.depth_estimation import estimate_depth
                depth_result = estimate_depth(
                    depth_pipeline,
                    frame_bgr,
                    inference_size=int(depth_size),
                    color_format="BGR",
                )
                depth_events.append({
                    "frame": frame_index,
                    "shape": depth_result["shape"],
                    "inference_seconds": depth_result["inference_seconds"],
                    "inference_size": depth_result["inference_size"],
                    "model_name": depth_result["model_name"],
                    "device": depth_result["device"],
                    "depth_gray": depth_result["depth_gray"],
                    "depth_color": depth_result["depth_color"],
                })

            results = model.track(frame_bgr, conf=confidence, iou=0.5,
                                  persist=True, tracker="bytetrack.yaml", verbose=False)
            result = results[0] if results else None
            detections = extract_ball_detections(result, confidence)

            tracked = {}
            for detection in detections:
                track_id = detection.get("track_id")
                if track_id is not None:
                    tracked[int(track_id)] = {
                        "centroid": detection["centroid"],
                        "class_id": detection["class_id"],
                        "role": detection["role"],
                    }
                    track_roles.setdefault(track_id, detection["role"])
            if detections and not tracked:
                fallback_detections = [
                    {"centroid": detection["centroid"], "class_id": detection["class_id"]}
                    for detection in detections
                ]
                fallback_objects = fallback_tracker.update(fallback_detections)
                for fallback_id, data in fallback_objects.items():
                    nearest = min(
                        detections,
                        key=lambda detection: np.linalg.norm(
                            np.asarray(detection["centroid"]) - np.asarray(data["centroid"])
                        ),
                    )
                    tracked[fallback_id] = {
                        "centroid": data["centroid"],
                        "class_id": data["class_id"],
                        "role": nearest["role"],
                    }
                    track_roles.setdefault(fallback_id, nearest["role"])

            for track_id, data in tracked.items():
                pixel_point = data["centroid"]
                if homography is not None:
                    table_point = transform_point(pixel_point, homography)
                else:
                    table_point = (pixel_point[0] / max(width, 1) * table_size[0],
                                   pixel_point[1] / max(height, 1) * table_size[1])
                if track_id not in table_histories:
                    table_histories[track_id] = []
                    pixel_histories[track_id] = []
                table_histories[track_id].append(tuple(table_point))
                table_histories[track_id] = table_histories[track_id][-300:]
                pixel_histories[track_id].append(tuple(map(float, pixel_point)))
                pixel_histories[track_id] = pixel_histories[track_id][-300:]

                velocity = None
                previous = previous_track_positions.get(track_id)
                if previous is not None:
                    try:
                        velocity = estimate_calibrated_velocity(
                            previous["position"], table_point, fps,
                            previous["frame"], frame_index,
                            table_width_cm=table_width_cm,
                            table_height_cm=table_height_cm,
                            table_width_units=table_size[0],
                            table_height_units=table_size[1],
                        )
                    except ValueError:
                        velocity = None
                previous_track_positions[track_id] = {
                    "position": tuple(table_point),
                    "frame": frame_index,
                }
                position_rows.append({
                    "frame": frame_index,
                    "time_s": round(frame_index / fps, 6),
                    "track_id": track_id,
                    "identity": data.get("role", "unknown"),
                    "pixel_x": round(float(pixel_point[0]), 3),
                    "pixel_y": round(float(pixel_point[1]), 3),
                    "table_x": round(float(table_point[0]), 3),
                    "table_y": round(float(table_point[1]), 3),
                    "unit": "cm" if table_width_cm is not None and table_height_cm is not None else "relative",
                    "speed_units_per_s": None if velocity is None else round(velocity["speed_units_per_s"], 6),
                    "speed_cm_s": None if velocity is None or velocity["speed_cm_s"] is None else round(velocity["speed_cm_s"], 6),
                    "speed_m_s": None if velocity is None or velocity["speed_m_s"] is None else round(velocity["speed_m_s"], 6),
                    "direction_deg": None if velocity is None else round(velocity["direction_deg"], 3),
                    "frame_gap": None if velocity is None else velocity["frame_gap"],
                })

            collision_point_ids = []
            if homography is not None and ball_diameter_cm is not None:
                collision_radius = (
                    float(ball_diameter_cm) / 2.0
                )
                for index_a, track_id_a in enumerate(sorted(table_histories)):
                    for track_id_b in sorted(table_histories)[index_a + 1:]:
                        pair = tuple(sorted((track_id_a, track_id_b)))
                        if frame_index - pair_cooldowns.get(pair, -cooldown_frames) < cooldown_frames:
                            continue
                        event = detect_ball_collision(
                            table_histories[track_id_a],
                            table_histories[track_id_b],
                            ball_radius=collision_radius if collision_radius is not None else float(table_size[0]) * 0.01,
                            proximity_factor=1.15,
                            direction_change_threshold=20.0,
                            speed_change_threshold=0.15,
                        )
                        if event is not None:
                            pair_cooldowns[pair] = frame_index
                            event["frame"] = frame_index
                            event["time_s"] = round(frame_index / fps, 6)
                            event["track_ids"] = pair
                            collision_events.append(event)
                            collision_point_ids.append(event["point"])

            for track_id, data in tracked.items():
                history = table_histories.get(track_id, [])
                if len(history) < 5:
                    continue
                if homography is None:
                    continue
                if ball_diameter_cm is None or table_width_cm is None or table_height_cm is None:
                    continue
                if frame_index - cushion_cooldowns.get(track_id, -cooldown_frames) < cooldown_frames:
                    continue
                table_width, table_height = table_size
                radius = float(ball_diameter_cm) / 2.0
                event = detect_cushion_event(
                    history,
                    table_bounds=(0, 0, table_width, table_height),
                    ball_radius=radius,
                    direction_change_threshold=20.0,
                )
                if event is not None:
                    cushion_cooldowns[track_id] = frame_index
                    incoming = np.asarray(event["incoming_vector"], dtype=float)
                    outgoing = np.asarray(event["outgoing_vector"], dtype=float)
                    from modules.angle_calculation import calculate_cushion_angles
                    angles = calculate_cushion_angles(incoming, outgoing, event["side"])
                    cushion_events.append({
                        "frame": frame_index,
                        "time_s": round(frame_index / fps, 6),
                        "track_id": track_id,
                        "point": data["centroid"],
                        "side": event["side"],
                        **angles,
                    })

            pixel_history = {
                track_id: [inverse_point(point, homography, width, height, table_size)
                           for point in table_histories[track_id]]
                for track_id in table_histories
            }
            predicted = {}
            for track_id, points in pixel_history.items():
                if len(points) >= 2:
                    predicted[track_id] = predict_next_points(np.asarray(points), steps=12)

            collision_pixels = [
                inverse_point(point, homography, width, height, table_size)
                for point in collision_point_ids
            ]
            annotated = draw_analysis(
                frame_bgr,
                tracked,
                pixel_history,
                predicted=predicted,
                collision_points=collision_pixels,
                cushion_events=cushion_events,
            )
            writer.write(annotated)

            if progress_callback:
                progress_callback(frame_index + 1, frame_count)
            frame_index += 1
    finally:
        cap.release()
        writer.release()
        if os.path.exists(path):
            os.remove(path)

    return {
        "output_path": output_path,
        "fps": fps,
        "frame_count": frame_index,
        "processing_seconds": round(time.perf_counter() - processing_started, 6),
        "position_rows": position_rows,
        "collision_events": collision_events,
        "cushion_events": cushion_events,
        "track_roles": track_roles,
        "track_history": pixel_histories,
        "depth_events": depth_events,
        "last_tracks": tracked if "tracked" in locals() else {},
    }


def inverse_point(point, homography, width, height, table_size):
    point = np.asarray(point, dtype=float)
    if homography is not None:
        import cv2
        try:
            matrix = np.linalg.inv(homography)
            array = np.asarray([[[point[0], point[1]]]], dtype=np.float32)
            return tuple(cv2.perspectiveTransform(array, matrix)[0, 0].tolist())
        except Exception:
            pass
    return (
        point[0] / table_size[0] * width,
        point[1] / table_size[1] * height,
    )
