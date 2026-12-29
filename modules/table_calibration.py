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


def order_table_corners(points):
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError("Diperlukan tepat empat titik sudut meja.")
    center = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    sums = ordered[:, 0] + ordered[:, 1]
    diffs = ordered[:, 1] - ordered[:, 0]
    return np.asarray([
        ordered[np.argmin(sums)],
        ordered[np.argmax(diffs)],
        ordered[np.argmax(sums)],
        ordered[np.argmin(diffs)],
    ], dtype=np.float32)


def detect_table_corners(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = frame.shape[:2]
    candidates = []
    for contour in contours:
        if cv2.contourArea(contour) < 0.15 * height * width:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) == 4:
            candidates.append(polygon.reshape(4, 2).astype(np.float32))
    if not candidates:
        return None
    candidates.sort(key=cv2.contourArea, reverse=True)
    return order_table_corners(candidates[0])


def validate_calibration_points(image_points, table_points):
    image_points = np.asarray(image_points, dtype=np.float32)
    table_points = np.asarray(table_points, dtype=np.float32)
    if image_points.shape != (4, 2) or table_points.shape != (4, 2):
        return False, "Kalibrasi harus terdiri dari tepat empat titik untuk setiap bidang."
    if np.unique(image_points, axis=0).shape[0] != 4:
        return False, "Titik piksel memiliki titik yang berimpit."
    if np.unique(table_points, axis=0).shape[0] != 4:
        return False, "Titik meja memiliki titik yang berimpit."

    def polygon_area(points):
        x = points[:, 0]
        y = points[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    image_area = polygon_area(image_points)
    table_area = polygon_area(table_points)
    if image_area < 100.0 or table_area < 100.0:
        return False, "Salah satu bidang memiliki luas terlalu kecil."
    if np.linalg.matrix_rank(np.column_stack([
        image_points[:, 0], image_points[:, 1], np.ones(4)
    ])) < 3:
        return False, "Empat titik piksel tidak membentuk bidang yang valid."
    return True, "Kalibrasi valid."


def validate_physical_size(table_width_cm, table_height_cm, ball_diameter_cm):
    try:
        width = float(table_width_cm)
        height = float(table_height_cm)
        diameter = float(ball_diameter_cm)
    except (TypeError, ValueError):
        return False, "Ukuran meja dan bola harus berupa angka."
    if width <= 0 or height <= 0:
        return False, "Panjang dan lebar meja harus lebih besar dari nol."
    if diameter <= 0:
        return False, "Diameter bola harus lebih besar dari nol."
    if diameter >= min(width, height):
        return False, "Diameter bola tidak boleh melebihi sisi meja."
    return True, "Ukuran fisik valid."
