import unittest

import numpy as np

from modules.angle_calculation import calculate_cushion_angles, calculate_incident_and_reflection
from modules.ball_detection import identify_ball_role
from modules.ball_tracking import CentroidTracker
from modules.collision_detection import (
    detect_ball_collision,
    detect_cushion_contact,
    detect_cushion_event,
)
from modules.table_calibration import (
    compute_homography,
    transform_point,
    validate_calibration_points,
    validate_physical_size,
)
from modules.trajectory_estimation import estimate_velocity, predict_next_points, smooth_points
from modules.depth_estimation import estimate_depth
from modules.evaluation import (
    centroid_position_error,
    mean_absolute_angle,
    precision_recall,
)
from modules.export_results import position_csv, event_csv
from modules.trajectory_estimation import estimate_calibrated_velocity


class TrajectoryTests(unittest.TestCase):
    def test_estimate_velocity(self):
        result = estimate_velocity((0, 0), (30, 40), fps=30)
        self.assertAlmostEqual(result["distance_px"], 50.0)
        self.assertAlmostEqual(result["speed_px_s"], 1500.0)

    def test_smooth_and_predict(self):
        points = np.asarray([[0, 0], [10, 10], [20, 20], [30, 30]])
        smoothed = smooth_points(points, window=3)
        predicted = predict_next_points(smoothed, steps=3)
        self.assertEqual(smoothed.shape, (4, 2))
        self.assertEqual(predicted.shape, (3, 2))
        self.assertGreater(predicted[-1][0], predicted[0][0])

    def test_calibrated_velocity_with_frame_gap(self):
        result = estimate_calibrated_velocity(
            (0, 0), (100, 0), fps=50,
            previous_frame=10, current_frame=12,
            table_width_cm=284.0, table_height_cm=142.0,
            table_width_units=284.0, table_height_units=142.0,
        )
        self.assertAlmostEqual(result["distance_cm"], 100.0)
        self.assertAlmostEqual(result["elapsed_seconds"], 0.04)
        self.assertAlmostEqual(result["speed_cm_s"], 2500.0)
        self.assertAlmostEqual(result["speed_m_s"], 25.0)


class TrackingTests(unittest.TestCase):
    def test_tracking_keeps_id_for_moving_ball(self):
        tracker = CentroidTracker(max_disappeared=3, max_distance=20)
        first = tracker.update([{"centroid": (10, 10), "class_id": 0}])
        first_id = next(iter(first))
        second = tracker.update([{"centroid": (14, 11), "class_id": 0}])
        self.assertEqual(next(iter(second)), first_id)
        self.assertIn(first_id, tracker.history)

    def test_tracking_history_survives_missing_frame(self):
        tracker = CentroidTracker(max_disappeared=3, max_distance=20)
        tracker.update([{"centroid": (10, 10), "class_id": 0}])
        tracker_id = next(iter(tracker.objects))
        tracker.update([])
        self.assertIn(tracker_id, tracker.objects)


class DetectionAndCalibrationTests(unittest.TestCase):
    def test_ball_roles(self):
        self.assertEqual(identify_ball_role("white-ball"), "cue")
        self.assertEqual(identify_ball_role("cue_ball"), "cue")
        self.assertEqual(identify_ball_role("4-purple-ball"), "object")

    def test_homography_identity(self):
        source = np.asarray([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=np.float32)
        homography, _ = compute_homography(source, source)
        point = transform_point((50, 25), homography)
        self.assertLess(np.linalg.norm(np.asarray(point) - np.asarray((50, 25))), 0.01)

    def test_oblique_homography_round_trip(self):
        source = np.asarray([[120, 80], [640, 150], [590, 520], [70, 430]], dtype=np.float32)
        target = np.asarray([[0, 0], [284, 0], [284, 142], [0, 142]], dtype=np.float32)
        homography, _ = compute_homography(source, target)
        point = (350, 280)
        table_point = transform_point(point, homography)
        inverse = np.linalg.inv(homography)
        import cv2
        restored = cv2.perspectiveTransform(
            np.asarray([[[table_point[0], table_point[1]]]], dtype=np.float32),
            inverse,
        )[0, 0]
        self.assertLess(np.linalg.norm(restored - np.asarray(point)), 0.01)

    def test_invalid_calibration_points_rejected(self):
        image = np.asarray([[10, 10], [10, 10], [100, 100], [100, 100]], dtype=np.float32)
        table = np.asarray([[0, 0], [284, 0], [284, 142], [0, 142]], dtype=np.float32)
        valid, _ = validate_calibration_points(image, table)
        self.assertFalse(valid)

    def test_physical_size_validation_rejected(self):
        valid, _ = validate_physical_size(0.0, 142.0, 5.7)
        self.assertFalse(valid)


class EventTests(unittest.TestCase):
    def test_cushion_contact(self):
        self.assertTrue(detect_cushion_contact(9.0, 7.0, threshold=8.0))
        self.assertFalse(detect_cushion_contact(7.0, 6.0, threshold=8.0))

    def test_ball_collision_direction_change(self):
        event = detect_ball_collision(
            [(0, 0), (5, 0), (10, 0), (15, 0), (20, 0)],
            [(20, 20), (20, 15), (20, 10), (20, 10), (20, 10)],
            ball_radius=10,
            proximity_factor=1.15,
            direction_change_threshold=20,
        )
        self.assertIsNotNone(event)

    def test_no_ball_collision_when_separate(self):
        event = detect_ball_collision(
            [(0, 0), (5, 0), (10, 0), (15, 0), (20, 0)],
            [(200, 200), (205, 200), (210, 200), (215, 200), (220, 200)],
            ball_radius=10,
        )
        self.assertIsNone(event)

    def test_cushion_event_synthetic(self):
        event = detect_cushion_event(
            [(40, 50), (35, 50), (30, 50), (28, 50), (30, 50)],
            table_bounds=(0, 0, 284, 142),
            ball_radius=28.5,
            direction_change_threshold=20,
        )
        self.assertEqual(event["side"], "left")

    def test_reflection_angles(self):
        result = calculate_incident_and_reflection((1, 1), (-1, 1), (0, 1))
        self.assertAlmostEqual(result["incident_angle_deg"], 45.0, places=1)
        self.assertAlmostEqual(result["reflection_angle_deg"], 45.0, places=1)

    def test_cushion_side_normal(self):
        result = calculate_cushion_angles((1, 1), (1, -1), "top")
        self.assertIn("incident_angle_deg", result)

    def test_close_balls_without_direction_change_not_collision(self):
        event = detect_ball_collision(
            [(0, 0), (5, 0), (10, 0), (15, 0), (20, 0)],
            [(19, 0), (24, 0), (29, 0), (34, 0), (39, 0)],
            ball_radius=10,
        )
        self.assertIsNone(event)

    def test_cushion_approach_without_bounce_not_event(self):
        event = detect_cushion_event(
            [(40, 50), (38, 50), (36, 50), (34, 50), (32, 50)],
            table_bounds=(0, 0, 284, 142),
            ball_radius=28.5,
            direction_change_threshold=20,
        )
        self.assertIsNone(event)

    def test_known_reflection_angles_on_right_cushion(self):
        result = calculate_cushion_angles((1, 1), (-1, 1), "right")
        self.assertAlmostEqual(result["incident_angle_deg"], 45.0, places=1)
        self.assertAlmostEqual(result["reflection_angle_deg"], 45.0, places=1)


class DepthTests(unittest.TestCase):
    def test_depth_output_dimension_and_formats(self):
        from PIL import Image

        class FakeDepthPipeline:
            model_name = "fake-depth"
            device_name = "cpu"
            load_seconds = 0.1

            def __call__(self, image):
                return {"depth": Image.fromarray(np.arange(image.height * image.width, dtype=np.uint16).astype(np.uint8).reshape(image.height, image.width))}

        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        bgr = rgb[..., ::-1].copy()
        for frame, color_format in ((rgb, "RGB"), (bgr, "BGR")):
            result = estimate_depth(
                FakeDepthPipeline(),
                frame,
                inference_size=32,
                color_format=color_format,
            )
            self.assertEqual(result["shape"], (48, 64))
            self.assertEqual(result["depth_gray"].shape, (48, 64))
            self.assertEqual(result["depth_color"].shape, (48, 64, 3))
            self.assertGreaterEqual(float(result["depth_relative"].min()), 0.0)
            self.assertLessEqual(float(result["depth_relative"].max()), 1.0)


class EvaluationTests(unittest.TestCase):
    def test_precision_recall_with_frame_tolerance(self):
        result = precision_recall(
            [{"frame": 10}, {"frame": 30}],
            [{"frame": 11}, {"frame": 25}],
            frame_tolerance=2,
        )
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)

    def test_centroid_error_and_angle_mae(self):
        position_error = centroid_position_error(
            [[10, 10], [20, 20]],
            [[11, 10], [22, 21]],
        )
        angle_mae = mean_absolute_angle([42.0, 50.0], [40.0, 52.0])
        self.assertAlmostEqual(position_error, 1.618034, places=5)
        self.assertAlmostEqual(angle_mae, 2.0)


class ExportTests(unittest.TestCase):
    def test_position_and_event_csv_headers(self):
        positions = position_csv([{
            "frame": 1, "time_s": 0.02, "track_id": 7, "identity": "object",
            "pixel_x": 10, "pixel_y": 20, "table_x": 50, "table_y": 60,
            "unit": "cm", "speed_units_per_s": 10, "speed_cm_s": 10,
            "speed_m_s": 0.1, "direction_deg": 20, "frame_gap": 1,
        }], {"video": "test.mp4", "calibration_status": "physical"})
        events = event_csv([], [{
            "frame": 2, "time_s": 0.04, "track_id": 7, "side": "left",
            "point": (10, 20), "incident_angle_deg": 30,
            "reflection_angle_deg": 31, "absolute_difference_deg": 1,
        }], {"video": "test.mp4", "calibration_status": "physical"})
        self.assertIn("calibration_status", positions)
        self.assertIn("test.mp4", positions)
        self.assertIn("cushion", events)


if __name__ == "__main__":
    unittest.main()
