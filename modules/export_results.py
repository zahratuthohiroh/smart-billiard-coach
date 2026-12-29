import csv
import io


def position_csv(position_rows, metadata=None):
    metadata = metadata or {}
    output = io.StringIO(newline="")
    fieldnames = [
        "frame", "time_s", "track_id", "identity", "pixel_x", "pixel_y",
        "table_x", "table_y", "unit", "speed_units_per_s", "speed_cm_s",
        "speed_m_s", "direction_deg", "frame_gap", "video", "calibration_status",
        "table_width_cm", "table_height_cm", "ball_diameter_cm", "depth_enabled",
        "depth_stride", "depth_size",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in position_rows:
        exported = {key: row.get(key) for key in fieldnames}
        exported.update({
            "video": metadata.get("video"),
            "calibration_status": metadata.get("calibration_status", "none"),
            "table_width_cm": metadata.get("table_width_cm"),
            "table_height_cm": metadata.get("table_height_cm"),
            "ball_diameter_cm": metadata.get("ball_diameter_cm"),
            "depth_enabled": metadata.get("depth_enabled", False),
            "depth_stride": metadata.get("depth_stride"),
            "depth_size": metadata.get("depth_size"),
        })
        writer.writerow(exported)
    return output.getvalue()


def event_csv(collision_events, cushion_events, metadata=None):
    metadata = metadata or {}
    output = io.StringIO(newline="")
    fieldnames = [
        "event_type", "frame", "time_s", "track_ids", "track_id", "side",
        "position_x", "position_y", "distance", "direction_change_deg",
        "incident_angle_deg", "reflection_angle_deg", "absolute_difference_deg",
        "video", "calibration_status",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for event in collision_events:
        point = event.get("point", (None, None))
        writer.writerow({
            "event_type": "collision",
            "frame": event.get("frame"),
            "time_s": event.get("time_s"),
            "track_ids": "|".join(map(str, event.get("track_ids", ()))),
            "position_x": point[0],
            "position_y": point[1],
            "distance": event.get("distance"),
            "direction_change_deg": max(
                event.get("a_direction_change_deg", 0.0),
                event.get("b_direction_change_deg", 0.0),
            ),
            "video": metadata.get("video"),
            "calibration_status": metadata.get("calibration_status", "none"),
        })
    for event in cushion_events:
        point = event.get("point", (None, None))
        writer.writerow({
            "event_type": "cushion",
            "frame": event.get("frame"),
            "time_s": event.get("time_s"),
            "track_id": event.get("track_id"),
            "side": event.get("side"),
            "position_x": point[0],
            "position_y": point[1],
            "incident_angle_deg": event.get("incident_angle_deg"),
            "reflection_angle_deg": event.get("reflection_angle_deg"),
            "absolute_difference_deg": event.get("absolute_difference_deg"),
            "video": metadata.get("video"),
            "calibration_status": metadata.get("calibration_status", "none"),
        })
    return output.getvalue()
