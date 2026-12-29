# Format Anotasi dan Evaluasi

Kolom CSV anotasi manual:

```text
video,frame,time_s,event_type,track_id,side,x,y,incident_angle_deg,reflection_angle_deg
```

Definisi:

- `video`: nama file video.
- `frame`: indeks frame OpenCV, mulai dari nol.
- `time_s`: frame dibagi FPS.
- `event_type`: `collision` atau `cushion`.
- `track_id`: ID track yang relevan.
- `side`: `left`, `right`, `top`, atau `bottom`.
- `x`, `y`: koordinat pusat bola pada frame atau koordinat meja.
- `incident_angle_deg`, `reflection_angle_deg`: sudut referensi manual.

Toleransi pencocokan rekomendasi: 2 frame. Pencocokan akhir harus ditentukan
setelah ground truth tersedia.

Metrik evaluasi:

- Precision dan recall collision.
- Precision dan recall cushion.
- Mean Absolute Error sudut datang.
- Mean Absolute Error sudut pantul.
- Galat posisi centroid.
- ID switch tracking.
- FPS dan waktu pemrosesan.

Metrik hanya dihitung jika data pembanding memadai. Gunakan satuan centimeter
untuk koordinat fisik dan meter/detik untuk kecepatan.
