
import cv2
from pathlib import Path

VIDEOS = {
    "Moving Ball.mp4": "moving",
    "fast Ball.mp4": "fast"
}

OUTPUT = Path("dataset/raw_images")
OUTPUT.mkdir(parents=True, exist_ok=True)

INTERVAL = 10

for filename, prefix in VIDEOS.items():
    video_path = Path("input") / filename

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Gagal membaca: {filename}")
        continue

    frame_number = 0
    saved = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_number % INTERVAL == 0:
            output_name = f"{prefix}_{frame_number:06d}.jpg"
            cv2.imwrite(str(OUTPUT / output_name), frame)
            saved += 1

        frame_number += 1

    cap.release()
    print(f"{filename}: {saved} frame diekstrak")

print("EKSTRAKSI SELESAI!")
