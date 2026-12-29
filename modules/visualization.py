import cv2

def draw_trajectory(frame, points, color=(0, 255, 255), thickness=2):
    """Gambar garis lintasan dari daftar titik (x, y)."""
    output = frame.copy()
    for index in range(1, len(points)):
        p1 = tuple(map(int, points[index - 1]))
        p2 = tuple(map(int, points[index]))
        cv2.line(output, p1, p2, color, thickness)
    return output
