import cv2
import numpy as np

def draw_trajectory(frame, points, color=(0, 255, 255), thickness=2):
    """Gambar garis lintasan dari daftar titik (x, y)."""
    output = frame.copy()
    for index in range(1, len(points)):
        p1 = tuple(map(int, points[index - 1]))
        p2 = tuple(map(int, points[index]))
        cv2.line(output, p1, p2, color, thickness)
    return output


def draw_analysis(frame, tracked_objects, history, predicted=None, collision_points=None,
                  cushion_events=None, homography=None):
    output = frame.copy()
    role_colors = {"cue": (245, 240, 230), "object": (75, 175, 95), "unknown": (220, 180, 70)}

    for track_id, data in tracked_objects.items():
        centroid = tuple(map(int, data["centroid"]))
        role = data.get("role", "unknown")
        color = role_colors.get(role, role_colors["unknown"])
        cv2.circle(output, centroid, 7, color, -1)
        cv2.circle(output, centroid, 9, (20, 20, 20), 1)
        cv2.putText(output, f"ID {track_id} {role}", (centroid[0] + 10, centroid[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        points = list(history.get(track_id, []))
        if len(points) > 1:
            pixel_points = points if homography is None else [
                inverse_transform_point(point, homography) for point in points
            ]
            for index in range(1, len(pixel_points)):
                cv2.line(output, tuple(map(int, pixel_points[index - 1])),
                         tuple(map(int, pixel_points[index])), color, 2)

    if predicted:
        for track_id, points in predicted.items():
            if len(points) > 1:
                cv2.polylines(output, [np.asarray(points, dtype=np.int32)], False, (80, 180, 255), 2)

    for point in collision_points or []:
        cv2.drawMarker(output, tuple(map(int, point)), (0, 80, 255),
                       cv2.MARKER_CROSS, 18, 2)
    for event in cushion_events or []:
        point = tuple(map(int, event["point"]))
        cv2.circle(output, point, 10, (255, 255, 0), 2)
        cv2.putText(output, f'{event["side"]} | {event["incident_angle_deg"]:.1f}/{event["reflection_angle_deg"]:.1f}',
                    (point[0] + 12, point[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return output


def inverse_transform_point(point, homography):
    import cv2
    import numpy as np
    try:
        inverse = np.linalg.inv(homography)
        array = np.asarray([[[point[0], point[1]]]], dtype=np.float32)
        return tuple(cv2.perspectiveTransform(array, inverse)[0, 0].tolist())
    except Exception:
        return tuple(map(float, point))
