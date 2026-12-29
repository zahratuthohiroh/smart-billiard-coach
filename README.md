# Smart Billiard Coach

Sistem estimasi trajektori bola dan analisis sudut pantulan pada rekaman video meja biliar.

## Tahap awal yang sudah tersedia
- Dashboard Streamlit.
- Upload dan preview video.
- Pembacaan metadata video.
- Ekstraksi frame berdasarkan nomor frame.
- Kerangka modul untuk deteksi, tracking, kalibrasi, trajektori, tumbukan, sudut, depth, dan visualisasi.

## 1. Persiapan environment (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Instal PyTorch sesuai perangkat dan versi CUDA dari:
https://pytorch.org/get-started/locally/

## 2. Jalankan aplikasi

```powershell
streamlit run app.py
```

## 3. Dataset

Baca `dataset/README.md`. Dataset segmentasi harus memiliki anotasi polygon format YOLO Segmentation.
Jangan memasukkan frame yang hampir identik ke train dan test secara acak.

## Catatan
Model YOLO belum disertakan. Letakkan bobot hasil training di:
`models/billiard_yolo11_seg.pt`

Depth Anything V2 belum dijalankan otomatis pada dashboard awal. Integrasinya dilakukan setelah
pipeline video dan model deteksi diuji.
