
import numpy as np
from scipy.spatial.distance import cdist
from collections import deque


class CentroidTracker:
    def __init__(self, max_disappeared=10, max_distance=80, history_length=300):
        self.next_object_id = 1
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.history_length = history_length
        self.history = {}
        self.identities = {}

    def register(self, centroid, class_id):
        self.objects[self.next_object_id] = {
            "centroid": centroid,
            "class_id": class_id
        }
        self.disappeared[self.next_object_id] = 0
        self.history[self.next_object_id] = deque([tuple(centroid)], maxlen=self.history_length)
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, detections):
        # detections: [{"centroid": (x,y), "class_id": int}]
        if len(detections) == 0:
            for object_id in list(self.disappeared):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.array(
            [d["centroid"] for d in detections], dtype=float
        )
        input_classes = [d["class_id"] for d in detections]

        if len(self.objects) == 0:
            for centroid, class_id in zip(input_centroids, input_classes):
                self.register(centroid, class_id)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = np.array(
            [self.objects[i]["centroid"] for i in object_ids],
            dtype=float
        )

        distances = cdist(object_centroids, input_centroids)

        used_rows = set()
        used_cols = set()

        candidates = sorted(
            (distances[i, j], i, j)
            for i in range(len(object_ids))
            for j in range(len(input_centroids))
            if distances[i, j] <= self.max_distance
            and self.objects[object_ids[i]]["class_id"] == input_classes[j]
        )

        for distance, row, col in candidates:
            if row in used_rows or col in used_cols:
                continue

            object_id = object_ids[row]
            self.objects[object_id] = {
                "centroid": tuple(input_centroids[col]),
                "class_id": input_classes[col]
            }
            self.disappeared[object_id] = 0
            self.history.setdefault(object_id, deque(maxlen=self.history_length)).append(
                tuple(input_centroids[col])
            )

            used_rows.add(row)
            used_cols.add(col)

        for row, object_id in enumerate(object_ids):
            if row not in used_rows:
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

        for col, centroid in enumerate(input_centroids):
            if col not in used_cols:
                self.register(centroid, input_classes[col])

        return self.objects


def update_tracks(tracker, detections):
    return tracker.update(detections)
