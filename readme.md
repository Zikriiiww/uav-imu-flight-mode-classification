# UAV flight quality classification using Big Data Analytics

Big Data Analytics, Docker, Hadoop HDFS, Apache Spark SQL, and Spark MLlib.

## 1. Project overview

Proyek ini mengimplementasikan Big Data Analytics untuk menganalisis dan mengklasifikasikan kualitas penerbangan Unmanned Aerial Vehicle (UAV) berdasarkan data sensor Inertial Measurement Unit (IMU).

Dataset yang digunakan terdiri dari sekitar 168.000 baris data IMU yang merepresentasikan aktivitas penerbangan UAV selama kurang lebih 21 menit.

Data IMU mencakup informasi pergerakan dan orientasi UAV melalui sensor gyroscope dan accelerometer. Informasi tersebut diproses untuk mengidentifikasi karakteristik kestabilan penerbangan dan mengategorikannya ke dalam dua kelas utama, yaitu `GOOD FLIGHT` dan `BAD FLIGHT`.

## 2. Project objectives

Tujuan utama proyek ini adalah:

- Mengolah sekitar 168.000 baris data sensor IMU UAV.
- Mengidentifikasi karakteristik pergerakan UAV selama penerbangan.
- Menganalisis pola gyroscope dan accelerometer.
- Mengidentifikasi tingkat kestabilan penerbangan.
- Mengklasifikasikan kualitas penerbangan menggunakan Machine Learning.
- Mengimplementasikan ekosistem Big Data menggunakan Docker, Hadoop, dan Apache Spark.

## 3. Technology stack

| Technology | Function |
| --- | --- |
| Docker | Containerization dan pengelolaan lingkungan Big Data |
| Hadoop HDFS | Distributed storage untuk dataset |
| Apache Spark | Distributed data processing |
| Spark SQL | Data cleaning, transformation, dan analytical queries |
| Spark MLlib | Machine Learning dan flight quality classification |
| Python | Bahasa pemrograman utama |
| PySpark | Integrasi Python dengan Apache Spark |
| Jupyter Notebook (Optional) | Eksplorasi dan visualisasi data |

## 4. Dataset description

Dataset yang digunakan berisi sekitar 168.000 baris data sensor IMU dari aktivitas penerbangan UAV selama kurang lebih 21 menit.

### IMU parameters

| Sensor | Parameter | Description |
| --- | --- | --- |
| Gyroscope | `GYR_X` | Rotational movement on X-axis |
| Gyroscope | `GYR_Y` | Rotational movement on Y-axis |
| Gyroscope | `GYR_Z` | Rotational movement on Z-axis |
| Accelerometer | `ACC_X` | Acceleration on X-axis |
| Accelerometer | `ACC_Y` | Acceleration on Y-axis |
| Accelerometer | `ACC_Z` | Acceleration on Z-axis |

*Catatan: Nama kolom di atas merupakan contoh. Sesuaikan dengan nama kolom sebenarnya pada dataset.*

## 5. Flight quality classification

Sistem klasifikasi mengidentifikasi kualitas penerbangan UAV berdasarkan karakteristik data IMU.

| Classification | Description |
| --- | --- |
| `GOOD FLIGHT` | Penerbangan dengan karakteristik pergerakan dan kestabilan yang memenuhi kriteria. |
| `BAD FLIGHT` | Penerbangan dengan karakteristik ketidakstabilan atau penyimpangan yang memenuhi kriteria. |

Penentuan label dilakukan melalui analisis karakteristik sensor dan kriteria kestabilan penerbangan yang ditetapkan dalam proses preprocessing.

## 6. Project workflow

### Phase 1: Data ingestion

- Memuat dataset IMU dari file CSV.
- Memeriksa struktur dan jumlah observasi.
- Mengidentifikasi missing values dan duplikasi data.

### Phase 2: Data storage

- Menyiapkan Hadoop menggunakan Docker.
- Mengonfigurasi Hadoop NameNode dan DataNode.
- Memasukkan dataset ke Hadoop Distributed File System (HDFS).

### Phase 3: Data processing with Spark SQL

- Membaca dataset dari HDFS menggunakan PySpark.
- Melakukan data cleaning.
- Melakukan transformasi data menggunakan Spark SQL.
- Menganalisis distribusi dan karakteristik sensor IMU.

### Phase 4: Feature engineering

- Membentuk fitur berdasarkan nilai gyroscope dan accelerometer.
- Menghitung magnitude sensor.
- Menyiapkan feature vector untuk proses klasifikasi.
- Menentukan target label kualitas penerbangan.

### Phase 5: Machine Learning with Spark MLlib

- Membagi dataset menjadi training dan testing data.
- Membangun model klasifikasi menggunakan Random Forest.
- Melakukan proses training dan prediction.
- Mengevaluasi performa model.

### Phase 6: Model evaluation

Evaluasi model menggunakan metrik berikut:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 7. Installation and setup

### Prerequisites

Pastikan perangkat telah memiliki:

- Docker Engine
- Docker Compose
- Python
- Git


#### 1. Build dan jalankan Docker

Jalankan dari direktori root repository:

```powershell
docker compose up -d --build
docker compose ps
```

Perintah `--build` membangun custom image Spark yang didefinisikan pada `docker/spark/Dockerfile`. Image tersebut memasang Pandas, NumPy, dan PyArrow yang dibutuhkan oleh `applyInPandas`.

Pastikan dependensi tersedia pada Spark Master dan Worker:

```powershell
docker compose exec spark-master python3 -c "import pandas, numpy, pyarrow; print('Pandas:', pandas.__version__); print('NumPy:', numpy.__version__); print('PyArrow:', pyarrow.__version__)"

docker compose exec spark-worker python3 -c "import pandas, numpy, pyarrow; print('Pandas:', pandas.__version__); print('NumPy:', numpy.__version__); print('PyArrow:', pyarrow.__version__)"
```

Versi yang digunakan pada pengujian:

| Component | Version |
| --- | --- |
| Apache Spark | 3.5.6 |
| Python | 3.8.10 |
| Pandas | 2.0.3 |
| NumPy | 1.24.4 |
| PyArrow | 12.0.1 |

#### 2. Siapkan direktori HDFS

```powershell
docker compose exec namenode hdfs dfs -mkdir -p /uav-imu/source
```

#### 3. Upload dataset ke HDFS

Pastikan kedua file CSV tersedia pada lokasi lokal berikut:

```text
data/
├── processed/
│   └── imu_full_all_instances.csv
└── processed_att_error/
    └── att_decoded.csv
```

Salin file ke container NameNode:

```powershell
docker compose cp .\data\processed\imu_full_all_instances.csv namenode:/tmp/imu_full_all_instances.csv
docker compose cp .\data\processed_att_error\att_decoded.csv namenode:/tmp/att_decoded.csv
```

Upload kedua file ke HDFS:

```powershell
docker compose exec namenode hdfs dfs -put -f /tmp/imu_full_all_instances.csv /uav-imu/source/
docker compose exec namenode hdfs dfs -put -f /tmp/att_decoded.csv /uav-imu/source/
```

Verifikasi dataset:

```powershell
docker compose exec namenode hdfs dfs -ls -h /uav-imu/source
```

#### 4. Jalankan preprocessing

Script preprocessing berada di `src/preprocessing/preprocessing.py`. Jalankan melalui Spark Master dari root repository:

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  /workspace/src/preprocessing/preprocessing.py `
  --imu-input hdfs://namenode:9000/uav-imu/source/imu_full_all_instances.csv `
  --att-input hdfs://namenode:9000/uav-imu/source/att_decoded.csv `
  --output hdfs://namenode:9000/uav-imu/processed/phase2 `
  --expected-imus 3 `
  --keep-exact-duplicates `
  --overwrite
```

#### 5. Verifikasi hasil preprocessing

Periksa direktori output pada HDFS:

```powershell
docker compose exec namenode hdfs dfs -ls -R /uav-imu/processed/phase2
```

#### 6. Preprocessing outputs

Hasil preprocessing disimpan pada `/uav-imu/processed/phase2/` dengan struktur berikut:

```text
phase2/
├── imu_cleaned_parquet/
├── imu_flight_quality_1s_combined_parquet/
├── imu_flight_quality_1s_combined_csv/
├── imu_flight_quality_1s_combined_excluded_windows_parquet/
├── imu_flight_quality_1s_combined_excluded_windows_csv/
├── imu_flight_quality_1s_combined_thresholds_csv/
└── imu_flight_quality_1s_combined_summary_json/
```

| Output | Description |
| --- | --- |
| `imu_cleaned_parquet` | Data IMU setelah cleaning |
| `imu_flight_quality_1s_combined_parquet` | Dataset utama berlabel dalam format Parquet |
| `imu_flight_quality_1s_combined_csv` | Dataset utama berlabel dalam format CSV |
| `imu_flight_quality_1s_combined_excluded_windows_*` | Window yang dikecualikan dari proses labeling |
| `imu_flight_quality_1s_combined_thresholds_csv` | Threshold yang digunakan untuk deteksi anomali |
| `imu_flight_quality_1s_combined_summary_json` | Ringkasan proses preprocessing |

**Hasil pengujian pada dataset saat ini:**

| Metric | Result |
| --- | ---: |
| Raw IMU records | 201.999 |
| Cleaned IMU records | 201.999 |
| Total windows | 1.348 |
| Labeled windows | 1.292 |
| Excluded windows | 56 |
| `STABLE` | 947 |
| `NOT_STABLE` | 345 |
| Main output columns | 60 |

*Catatan: Output Spark disimpan sebagai direktori yang berisi part files, bukan satu file tunggal. Jumlah di atas merupakan hasil pengujian dataset saat ini dan dapat berubah ketika memproses log penerbangan lain.*

### Phase 3: Feature engineering

Instruksi menjalankan Phase 3 akan ditambahkan pada bagian ini setelah script Feature Engineering tersedia.

### Phase 4: Machine Learning with Spark MLlib

Instruksi menjalankan Phase 4 akan ditambahkan setelah pipeline Machine Learning tersedia.

### Phase 5: Model evaluation

Instruksi menjalankan Phase 5 akan ditambahkan setelah proses training dan prediksi selesai.


*Sesuaikan lokasi file dan konfigurasi container dengan Docker Compose yang digunakan.*

## 8. Progress tracker (Panduan Proyek Akhir Big Data 2026)

Checklist progres proyek mengacu pada arsitektur wajib: Sumber Data, HDFS, Apache Spark, Spark MLlib, Evaluasi Hasil, dan Draf Artikel.

### Tahap 1: Pengumpulan data (Bobot: 10%)

- [x] Mengumpulkan log penerbangan UAV ArduPilot (`data/00000219.BIN`, 201.999 baris IMU, memenuhi syarat minimal 20.000 sampai 50.000 data).
- [x] Ekstraksi `.BIN` ke CSV (`data/processed/imu_full_all_instances.csv` dan `data/processed_att_error/att_decoded.csv`).
- [ ] Mendokumentasikan sumber, lisensi/kepemilikan data, jumlah, kualitas, dan keterbatasan dataset secara lengkap untuk laporan.

### Tahap 2: Penyimpanan data di HDFS (Bagian dari Bobot: 20%)

- [x] Menyiapkan konfigurasi cluster Hadoop HDFS di Docker (`docker-compose.yml` dan `hdfs-implementation.md`).
- [x] Menyiapkan direktori penyimpanan di HDFS dan mengunggah dataset terbaru (`imu_full_all_instances.csv` dan `imu_flight_quality_1s_combined.csv`).
- [x] Memverifikasi penyimpanan di HDFS (`Verification` di `hdfs-implementation.md` sudah dilengkapi, tinggal mengambil screenshot perintah `hdfs dfs -ls` untuk laporan).

### Tahap 3: Pengolahan dan analisis data dengan Apache Spark (Bagian dari Bobot: 20%)

- [x] Menjalankan preprocessing menggunakan PySpark dari dataset HDFS (`src/preprocessing/preprocessing.py`).
- [x] Melakukan cleaning dan penggabungan data IMU + ATT berdasarkan window 1 detik.
- [x] Menghasilkan label `STABLE` dan `NOT_STABLE` serta output utama 60 kolom untuk tiga IMU.
- [x] Menjalankan analisis Spark DataFrame terhadap distribusi record IMU, fase penerbangan, distribusi label, dan statistik sensor.
- [x] Menyimpan hasil preprocessing ke HDFS dalam format Parquet, CSV, dan summary.

### Tahap 4: Analisis data dengan Spark SQL / DataFrame API (Bagian dari Bobot: 20%)

- [ ] Memperbarui `src/spark/analyze_imu.py` agar melakukan minimal 3 analisis terhadap dataset `GOOD_FLIGHT` vs `BAD_FLIGHT` (distribusi kelas dan fase terbang, statistik deskriptif sensor IMU, dan perbandingan karakteristik gyro/accel antar kelas).
- [ ] Menyimpan output dan screenshot hasil analisis Spark SQL / DataFrame API.

### Tahap 5: Machine Learning dengan Spark MLlib (Bobot: 20%)

- [x] Prototipe dan benchmark awal di lokal menggunakan `scikit-learn` (`src/modeling/benchmark_flight_quality_sampling.py`, split kronologis 80/20, perbandingan baseline, class weight, random oversample, dan SMOTE).
- [ ] Membangun pipeline klasifikasi menggunakan Spark MLlib (`VectorAssembler`, transformasi fitur, pembagian train/test, pelatihan minimal 1 algoritma seperti `RandomForestClassifier`, `GBTClassifier`, atau `LogisticRegression`).
- [ ] Menghasilkan prediksi kelas `GOOD_FLIGHT` / `BAD_FLIGHT` dari Spark MLlib.

### Tahap 6: Evaluasi dan eksperimen (Bobot: 20%)

- [ ] Mengevaluasi performa model Spark MLlib (Accuracy, Precision, Recall, F1-Score, Confusion Matrix).
- [ ] Mencatat waktu pemrosesan dan/atau eksperimen skala data serta menyusun interpretasi hasil dan keterbatasannya.

### Tahap 7: Penyajian hasil, draf artikel, dan presentasi (Bobot: 30%)

- [ ] (Opsional) Integrasi NoSQL (MongoDB) untuk menyimpan ringkasan analisis atau hasil prediksi JSON (minimal 1 operasi simpan dan 1 operasi baca).
- [ ] Menyusun Draf Artikel Ilmiah dalam Bahasa Indonesia (Judul, Abstrak, Pendahuluan, Metode Penelitian, Hasil dan Pembahasan beserta screenshot bukti HDFS, Spark, dan MLlib, Kesimpulan, dan Daftar Pustaka).
- [ ] Menyiapkan dokumen pembagian kontribusi setiap anggota kelompok.
- [ ] Menyiapkan slide presentasi dan demonstrasi program secara langsung.
