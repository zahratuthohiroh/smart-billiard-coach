import cv2
import numpy as np

def compute_homography(image_points, table_points):
    """
    Hitung homography dari empat atau lebih titik korespondensi.
    image_points: koordinat piksel pada video, shape (N, 2).
    table_points: koordinat bidang meja, shape (N, 2).
    """
    image_points = np.asarray(image_points, dtype=np.float32)
    table_points = np.asarray(table_points, dtype=np.float32)

    if image_points.shape != table_points.shape or image_points.shape[0] < 4:
        raise ValueError("Diperlukan minimal 4 pasang titik korespondensi.")

    matrix, inliers = cv2.findHomography(image_points, table_points)
    if matrix is None:
        raise ValueError("Homography gagal dihitung. Periksa titik kalibrasi.")
    return matrix, inliers

def transform_point(point, homography):
    point_array = np.array([[[point[0], point[1]]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point_array, homography)
    return tuple(transformed[0, 0].tolist())
