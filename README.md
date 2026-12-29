# Smart Billiard Coach

Sistem estimasi trajektori bola dan analisis sudut pantulan pada rekaman video meja biliar.

## Tahap awal yang sudah tersedia
- Dashboard Streamlit.
- Upload dan preview video.
- Pembacaan metadata video.
- Ekstraksi frame berdasarkan nomor frame.
- Deteksi YOLO11-Seg pada satu frame.
- Tracking menggunakan Ultralytics ByteTrack untuk pemrosesan video offline.
- Identifikasi cue ball dan object ball berdasarkan nama kelas YOLO.
- Tracker centroid cadangan dengan riwayat posisi.
- Homography dan transformasi koordinat piksel ke koordinat meja.
- Estimasi trajektori, kecepatan, arah, pelurusan noise, dan prediksi lintasan.
- Kandidat deteksi tabrakan antarbola dan pantulan cushion.
- Perhitungan sudut datang dan sudut pantul.
- Visualisasi tracking, trajektori aktual, prediksi lintasan, tabrakan, dan pantulan.
- Integrasi pemrosesan video offline ke dashboard Streamlit.
- Dukungan opsional Depth Anything V2 melalui Transformers.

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

## 4. Pengujian ringan

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app.py extract_frames.py modules ui tests
```

Pengujian saat ini mencakup tracking, trajektori, homography, identitas bola,
kontak cushion, tabrakan, dan sudut pantulan. Pengujian end-to-end pada video
belum dapat dinilai sebagai berhasil sampai dilakukan dengan bobot dan dataset
yang relevan.

## Perbaikan integrasi Phase 2

- Konfigurasi project `dataset/data.yaml` diselaraskan dengan 17 kelas bobot model.
- `white-ball` dipetakan sebagai cue ball; kelas yang mengandung nama bola lain dipetakan sebagai object ball.
- ByteTrack menjadi sumber utama ID; Centroid Tracker hanya dipakai sebagai fallback jika model tidak mengembalikan ID.
- Deteksi collision/cushion menggunakan cooldown, lintasan temporal, radius, dan perubahan arah.
- Collision dan cushion tidak diproses tanpa homography aktual agar false positive tidak ditampilkan.
- Tab trajectory dan sudut dashboard menggunakan hasil pemrosesan; tidak lagi menampilkan SVG hasil demo sebagai output eksperimen.
- Depth Anything memakai pemuatan lazy dan menampilkan error jelas jika `transformers` belum tersedia.

## Depth Anything V2 Phase 3

Modul [modules/depth_estimation.py](modules/depth_estimation.py) mendukung:

- pemuatan lazy satu kali pada CPU;
- frame RGB maupun BGR;
- resolusi inferensi yang dapat dipilih;
- normalisasi depth relatif;
- depth grayscale dan depth berwarna;
- pengukuran waktu pemuatan dan inferensi.

Model yang digunakan:

```text
depth-anything/Depth-Anything-V2-Small-hf
```

Dashboard menyediakan toggle Depth Anything, resolusi inferensi, dan sampling frame.
Sampling depth dapat mengurangi beban CPU tanpa menghentikan YOLO11-Seg.

Hasil depth bersifat relatif dan belum dikalibrasi menjadi meter. Depth map tidak
digunakan sebagai pengganti homography atau untuk menghitung sudut pantulan.

## Kalibrasi, ekspor, dan evaluasi

1. Unggah video dan pilih frame referensi.
2. Buka bagian Kalibrasi meja pada Settings.
3. Masukkan panjang, lebar, dan diameter bola dalam sentimeter.
4. Tandai TL, TR, BR, dan BL pada sisi dalam bantalan.
5. Simpan kalibrasi; setiap kalibrasi hanya berlaku untuk nama video tersebut.
6. Jalankan pemrosesan dari tab Tracking.
7. Unduh CSV posisi bola dan CSV collision/cushion pada tab Lintasan.

CSV posisi memakai kolom frame, waktu, ID, identitas, koordinat piksel, koordinat
meja, satuan, kecepatan, arah, dan frame_gap. CSV event memakai frame, waktu,
jenis event, ID, sisi, posisi, jarak, dan sudut.

Format anotasi manual:

```text
video,frame,time_s,event_type,track_id,side,x,y,incident_angle_deg,reflection_angle_deg
```

Template dapat dibuat melalui `manual_annotation_template()` pada
`modules/evaluation.py`. Gunakan frame sebagai satuan pencocokan utama dan toleransi
waktu default dua frame untuk collision/cushion.

Kalibrasi dengan kamera miring hanya menyelesaikan homography bidang meja pada
frame kerja. Titik tengah bola dapat berada di luar bidang permukaan ketika bola
bergerak atau terangkat. Pemetaan fisik mengasumsikan kamera tetap dan tidak
memodelkan elevasi bola.

## Catatan
Model YOLO belum disertakan. Letakkan bobot hasil training di:
`models/billiard_yolo11_seg.pt`

Depth Anything V2 belum dijalankan otomatis pada dashboard awal. Integrasinya dilakukan setelah
pipeline video dan model deteksi diuji.
