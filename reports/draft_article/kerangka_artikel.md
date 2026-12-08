# Kerangka Draf Artikel Ilmiah

## Judul

Analisis Data IMU Fase Takeoff hingga Landing pada UAV untuk Klasifikasi Mode Terbang dengan Random Forest

## Abstrak (diisi setelah eksperimen final)

Tuliskan latar belakang singkat, tujuan, sumber dan jumlah data, proses ekstraksi DataFlash, penyimpanan HDFS, pemrosesan Apache Spark, Random Forest Spark MLlib, metrik evaluasi, hasil utama, dan kesimpulan. Jangan memasukkan skor model sebelum eksperimen final dilakukan.

**Kata kunci:** UAV, IMU, DataFlash, Big Data, Apache Spark, Random Forest.

## 1. Pendahuluan

Uraikan peran data Inertial Measurement Unit (IMU) untuk memahami dinamika gerak UAV. Jelaskan bahwa log penerbangan mengandung banyak jenis pesan sehingga dibutuhkan proses ekstraksi dan pengolahan data yang sistematis. Rumuskan tujuan penelitian: menganalisis keseluruhan data IMU dan menyoroti pola sensor pada jendela pra-takeoff dan pasca-kandidat touchdown, serta menguji Random Forest untuk klasifikasi mode terbang.

## 2. Metode Penelitian

### 2.1 Sumber data

Deskripsikan platform UAV, firmware ArduPlane V4.6.1, format ArduPilot DataFlash BIN, serta jumlah file penerbangan. Saat ini dataset awal terdiri dari satu log dengan 35.884 record IMU dari dua instance.

### 2.2 Ekstraksi dan pembentukan dataset

Jelaskan pembacaan FMT, pemilihan record IMU, MODE, ARM, STAT, dan MSG, serta forward-fill status berdasarkan timestamp. Sebutkan bahwa kedua instance disimpan, tetapi baseline model menggunakan satu instance secara konsisten.

### 2.3 Segmentasi kejadian

Paparkan anchor pesan Mission: Takeoff (917,562977 detik), transisi STAT.isFlying menjadi 1 (919,224830 detik), transisi 1 menjadi 0 (963,025341 detik) sebagai kandidat touchdown, serta jendela 10 detik sebelum dan sesudah anchor terkait. Jelaskan validasi dan keterbatasannya.

### 2.4 Arsitektur Big Data

Uraikan penyimpanan data mentah/hasil ekstraksi di HDFS, pengolahan dan analisis menggunakan Spark SQL/DataFrame, serta training menggunakan Spark MLlib.

### 2.5 Fitur dan model

Fitur baseline: GyrX, GyrY, GyrZ, AccX, AccY, AccZ. Target: mode_label (FBWA, AUTO, RTL jika tersedia dan mencukupi). Jelaskan encoding label, VectorAssembler, RandomForestClassifier, dan pembagian data berbasis flight_id setelah tersedia beberapa penerbangan.

### 2.6 Rancangan eksperimen

Bandingkan konfigurasi jumlah tree dan maxDepth serta raw IMU vs fitur statistik sliding window. Catat waktu preprocessing, training, dan evaluasi. Hindari row split sebagai evaluasi generalisasi jika hanya satu log tersedia.

## 3. Hasil dan Pembahasan

### 3.1 Karakteristik dataset

Masukkan jumlah record, distribusi instance, distribusi mode, missing values, dan statistik deskriptif.

### 3.2 Analisis keseluruhan IMU

Bahas distribusi enam kanal sensor dan perbedaan statistik menurut mode.

### 3.3 Analisis jendela takeoff dan pasca-touchdown kandidat

Sisipkan grafik time series gyro/accelerometer, statistik jendela PRE_TAKEOFF_10S, AIRBORNE_WINDOW dan POST_TOUCHDOWN_10S. Tegaskan bahwa touchdown belum dikonfirmasi independen.

### 3.4 Hasil Random Forest

Isi confusion matrix, accuracy, precision, recall, F1-score, waktu komputasi, konfigurasi parameter, dan interpretasi setelah dataset multi-penerbangan tersedia.

### 3.5 Keterbatasan

Bahas satu file log, satu penerbangan fokus, ketidakseimbangan label, korelasi temporal, kemungkinan perbedaan antar-IMU, dan ketidakpastian event touchdown.

## 4. Kesimpulan

Jawab tujuan penelitian berdasarkan hasil aktual. Jangan menyatakan model berhasil menggeneralisasi sebelum diuji pada penerbangan yang tidak digunakan saat training.

## Daftar Pustaka

Tambahkan dokumentasi resmi ArduPilot DataFlash logs, Hadoop HDFS, Apache Spark, Spark MLlib, serta penelitian ilmiah terkait analisis IMU/UAV dan Random Forest.
