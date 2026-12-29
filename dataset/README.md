# Dataset Smart Billiard Coach

## Struktur
- `images/train`: gambar training.
- `images/val`: gambar validasi.
- `images/test`: gambar pengujian.
- `labels/train`, `labels/val`, `labels/test`: anotasi segmentasi format YOLO.

## Pemetaan kelas bobot

Bobot `billiard_yolo11_seg.pt` menggunakan 17 kelas dari dataset eksternal:
class 16 (`white-ball`) dipetakan sebagai cue ball; kelas 0-9 yang mengandung
nama bola dipetakan sebagai object ball. Kelas meja dan cushion tidak dipakai
sebagai identitas bola dan hanya dapat dipakai sebagai kandidat kalibrasi batas meja.

Pastikan urutan class pada `data.yaml` sama dengan ID kelas pada file label.
Pisahkan data berdasarkan video/sesi pengambilan, bukan membagi frame berdekatan
secara acak, agar train dan test tidak berisi frame yang hampir identik.
