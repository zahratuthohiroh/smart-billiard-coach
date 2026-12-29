# Dataset Smart Billiard Coach

## Struktur
- `images/train`: gambar training.
- `images/val`: gambar validasi.
- `images/test`: gambar pengujian.
- `labels/train`, `labels/val`, `labels/test`: anotasi segmentasi format YOLO.

## Kelas awal
0: cue_ball
1: object_ball
2: pocket
3: cushion
4: table

Pastikan urutan class pada `data.yaml` sama dengan ID kelas pada file label.
Pisahkan data berdasarkan video/sesi pengambilan, bukan membagi frame berdekatan
secara acak, agar train dan test tidak berisi frame yang hampir identik.
