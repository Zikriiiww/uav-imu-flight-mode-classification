# Metodologi Awal

## 1. Sumber data dan ekstraksi

Sumber data adalah satu file ArduPilot DataFlash `.bin` dengan pesan firmware `ArduPlane V4.6.1`. Decoder membaca definisi FMT dari log dan mengurai record IMU, MODE, ARM, STAT, serta MSG. Dataset utama mempertahankan seluruh 35.884 record IMU, termasuk instance 0 dan 1.

## 2. Dataset berlapis

- **Full IMU:** seluruh record dua instance untuk eksplorasi dan analisis.
- **Per-instance:** stream IMU instance 0 dan instance 1 disimpan terpisah.
- **Armed period:** record pada interval ARM aktif.
- **Model candidate:** instance 0 pada seluruh interval ARM aktif; kandidat awal untuk menguji pipeline, belum final untuk klaim ilmiah.
- **Critical windows:** 10 detik sebelum anchor pesan takeoff, transisi menuju `isFlying`, rentang `isFlying`, dan 10 detik sesudah kandidat touchdown.

## 3. Event takeoff dan touchdown

Log memuat beberapa pesan `Mission: 1 Takeoff`. Pesan yang berada pada interval ARM fokus terpilih terjadi pada 917,562977 detik. Ini adalah anchor pesan misi, bukan bukti waktu fisik roda terangkat. `STAT.isFlying` berubah menjadi 1 pada 919,224830 detik.

Transisi `STAT.isFlying` dari 1 ke 0 terjadi pada 963,025341 detik. Transisi ini dipakai sebagai **kandidat touchdown** karena field tersebut adalah status internal firmware, bukan sensor kontak tanah. Waktu disarm pada 975,625178 detik tidak dipakai sebagai touchdown.

Jendela pra-takeoff mencakup 10 detik sebelum anchor pesan. Jendela pasca-touchdown kandidat mencakup 10 detik setelah transisi `isFlying` 1 ke 0. Sebelum artikel final, validasi peristiwa touchdown menggunakan data GPS/BARO, pesan lain, video, atau catatan penerbangan.

## 4. Label mode

Label tiap record IMU diambil dari event MODE paling baru dengan `TimeUS <= timestamp IMU`. Pada log ini, kelas teramati adalah FBWA, AUTO, RTL, dan UNKNOWN. `UNKNOWN` muncul ketika belum ada event MODE sebelumnya. Untuk model, `UNKNOWN` dikeluarkan dari label target; mapping numerik dipertahankan di `mode_num`.

## 5. Fitur dan target

Enam fitur baseline adalah `gyr_x`, `gyr_y`, `gyr_z`, `acc_x`, `acc_y`, dan `acc_z`. Target adalah `mode_label`. Magnitudo gyro dan accelerometer adalah fitur turunan untuk EDA. Fitur statistik berbasis sliding window dapat ditambahkan dalam eksperimen lanjutan.

## 6. Arsitektur Big Data

Sumber BIN → ekstraksi CSV → HDFS → Apache Spark DataFrame/Spark SQL → preprocessing dan analisis → Spark MLlib Random Forest → evaluasi → draf artikel. Penyimpanan MongoDB bersifat opsional sesuai panduan proyek akhir.

## 7. Validasi eksperimen

Karena data saat ini hanya memiliki satu `flight_id`, belum ada holdout lintas penerbangan. Row-split boleh digunakan untuk memeriksa apakah pipeline MLlib berjalan, tetapi skor tidak boleh dianggap estimasi generalisasi yang kuat. Setelah beberapa log tersedia, pisahkan data train dan test berdasarkan `flight_id`.

## 8. Keterbatasan

1. Satu file log dan satu penerbangan fokus belum mewakili variasi kondisi UAV.
2. Transisi `STAT.isFlying` 1→0 belum mengonfirmasi kontak fisik dengan tanah.
3. Dua instance IMU adalah stream paralel dari log yang sama, bukan dua penerbangan.
4. Sampel berurutan memiliki ketergantungan temporal.
5. Distribusi label tidak seimbang, terutama FBWA yang dominan.
6. Satuan dan skala sensor harus dikonfirmasi dari metadata firmware/perangkat sebelum dibahas secara kuantitatif dalam artikel.
