import csv
import io

import numpy as np


def precision_recall(predicted, reference, frame_tolerance=2):
    predicted = list(predicted)
    reference = list(reference)
    if not reference and not predicted:
        return {"precision": 1.0, "recall": 1.0, "tp": 0, "fp": 0, "fn": 0}
    matched = set()
    tp = 0
    for prediction in predicted:
        frame = int(prediction["frame"])
        candidates = [
            index for index, ground_truth in enumerate(reference)
            if index not in matched
            and abs(int(ground_truth["frame"]) - frame) <= frame_tolerance
        ]
        if candidates:
            matched.add(candidates[0])
            tp += 1
    fp = len(predicted) - tp
    fn = len(reference) - len(matched)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}


def mean_absolute_angle(predicted_angles, reference_angles):
    predicted_angles = np.asarray(predicted_angles, dtype=float)
    reference_angles = np.asarray(reference_angles, dtype=float)
    if predicted_angles.size == 0 or reference_angles.size == 0:
        return None
    if predicted_angles.size != reference_angles.size:
        return None
    return float(np.mean(np.abs(predicted_angles - reference_angles)))


def centroid_position_error(predicted_points, reference_points):
    predicted_points = np.asarray(predicted_points, dtype=float)
    reference_points = np.asarray(reference_points, dtype=float)
    if predicted_points.shape != reference_points.shape:
        return None
    if predicted_points.size == 0:
        return None
    return float(np.mean(np.linalg.norm(predicted_points - reference_points, axis=1)))


def tracking_id_switches(track_rows):
    switches = 0
    previous = {}
    for row in sorted(track_rows, key=lambda item: (item["frame"], item["track_id"])):
        identity = row.get("identity")
        track_id = row["track_id"]
        if identity is not None:
            previous_identity = previous.get(track_id)
            if previous_identity is not None and previous_identity != identity:
                switches += 1
            previous[track_id] = identity
    return switches


MANUAL_ANNOTATION_FIELDS = [
    "video",
    "frame",
    "time_s",
    "event_type",
    "track_id",
    "side",
    "x",
    "y",
    "incident_angle_deg",
    "reflection_angle_deg",
]


def manual_annotation_template():
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=MANUAL_ANNOTATION_FIELDS)
    writer.writeheader()
    return output.getvalue()
