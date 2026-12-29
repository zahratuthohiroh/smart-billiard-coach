# Panduan Kalibrasi Meja

Kalibrasi dilakukan pada satu frame yang dipilih untuk setiap video.

1. Unggah video dan buka **Settings**.
2. Pilih frame yang jelas menampilkan empat sisi dalam bantalan.
3. Masukkan panjang dan lebar area permainan dalam sentimeter.
4. Masukkan diameter bola dalam sentimeter.
5. Tandai titik **TL, TR, BR, BL**.
6. Koreksi koordinat pada pasangan X/Y jika perlu.
7. Simpan homography.

Empat titik harus unik, membentuk bidang, dan berurutan. Kalibrasi disimpan per
nama video dan tidak otomatis dipakai untuk video lain.

Kalibrasi asumsi kamera tetap. Titik piksel dipetakan ke bidang horizontal meja.
Titik tengah bola dapat berbeda dari titik kontak permukaan jika kamera miring atau
bola terangkat.
