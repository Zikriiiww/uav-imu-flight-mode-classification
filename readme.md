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

Bagian ini berisi langkah instalasi, menjalankan container, menyiapkan HDFS, mengunggah dataset, serta mengeksekusi proses preprocessing dan analisis menggunakan Apache Spark. Seluruh perintah Docker dijalankan dari direktori root repository melalui PowerShell, kecuali disebutkan lain.

### 7.1. Prerequisites

Pastikan perangkat telah memiliki:

- Git
- Docker Desktop dengan Docker Compose
- Koneksi internet untuk mengunduh image Docker

### 7.2. Clone repository

Clone repository dan masuk ke direktori proyek:

```powershell
git clone https://github.com/Zikriiiww/uav-imu-flight-mode-classification.git
cd uav-imu-flight-mode-classification
```

### 7.3. Build dan jalankan Docker services

Build custom image Spark sekaligus menjalankan seluruh service:

```powershell
docker compose up -d --build
```

Periksa status container:

```powershell
docker compose ps
```

Untuk memantau log seluruh service:

```powershell
docker compose logs -f
```

Untuk memantau log service tertentu, misalnya Spark Master:

```powershell
docker compose logs -f spark-master
```

Verifikasi dependensi pada Spark Master dan Worker:

```powershell
docker compose exec spark-master python3 -c "import pandas, numpy, pyarrow; print('Pandas:', pandas.__version__); print('NumPy:', numpy.__version__); print('PyArrow:', pyarrow.__version__)"

docker compose exec spark-worker python3 -c "import pandas, numpy, pyarrow; print('Pandas:', pandas.__version__); print('NumPy:', numpy.__version__); print('PyArrow:', pyarrow.__version__)"
```

Versi yang digunakan pada konfigurasi pengujian:

| Component | Version |
| --- | --- |
| Apache Spark | 3.5.6 |
| Python | 3.8.10 |
| Pandas | 2.0.3 |
| NumPy | 1.24.4 |
| PyArrow | 12.0.1 |

### 7.5. Siapkan direktori HDFS

Buat direktori sumber data UAV pada HDFS:

```powershell
docker compose exec namenode hdfs dfs -mkdir -p /uav-imu/source
```

### 7.6. Upload dataset ke HDFS

Pastikan file CSV hasil ingestion tersedia pada direktori lokal berikut:

```text
data/
├── processed/
│   └── imu_full_all_instances.csv
└── processed_att_error/
    └── att_decoded.csv
```

Salin kedua file dari komputer lokal ke container NameNode:

```powershell
docker compose cp .\data\processed\imu_full_all_instances.csv namenode:/tmp/imu_full_all_instances.csv

docker compose cp .\data\processed_att_error\att_decoded.csv namenode:/tmp/att_decoded.csv
```

Upload file dari container NameNode ke HDFS:

```powershell
docker compose exec namenode hdfs dfs -put -f /tmp/imu_full_all_instances.csv /uav-imu/source/

docker compose exec namenode hdfs dfs -put -f /tmp/att_decoded.csv /uav-imu/source/
```

Verifikasi file yang telah tersimpan:

```powershell
docker compose exec namenode hdfs dfs -ls -h /uav-imu/source
```

### 7.7. Jalankan data preprocessing dengan PySpark

Jalankan script preprocessing melalui Spark Master:

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  /workspace/src/preprocessing/preprocessing.py `
  --imu-input hdfs://namenode:9000/uav-imu/source/imu_full_all_instances.csv `
  --att-input hdfs://namenode:9000/uav-imu/source/att_decoded.csv `
  --output hdfs://namenode:9000/uav-imu/processed/cleaned `
  --expected-imus 3 `
  --window-seconds 1 `
  --keep-exact-duplicates `
  --overwrite
```

Verifikasi hasil preprocessing pada HDFS:

```powershell
docker compose exec namenode hdfs dfs -ls -R /uav-imu/processed/cleaned
```

Hasil preprocessing disimpan pada direktori berikut:

```text
/uav-imu/processed/cleaned/
├── imu_parquet/
├── att_parquet/
└── preprocessing_summary_json/
```

| Output | Description |
| --- | --- |
| `imu_parquet` | Data IMU yang telah dibersihkan dalam format Parquet |
| `att_parquet` | Data attitude (ATT) yang telah dibersihkan dalam format Parquet |
| `preprocessing_summary_json` | Ringkasan hasil preprocessing |

### 7.8. Jalankan feature engineering dan labeling

Tahap Feature Engineering menggabungkan informasi hasil preprocessing IMU dan ATT berdasarkan window waktu, membentuk fitur sensor, mengevaluasi kriteria kestabilan, dan menghasilkan label `STABLE` serta `NOT_STABLE`.

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  /workspace/src/feature_engineering/feature_engineering.py `
  --imu-input hdfs://namenode:9000/uav-imu/processed/cleaned/imu_parquet `
  --att-input hdfs://namenode:9000/uav-imu/processed/cleaned/att_parquet `
  --output hdfs://namenode:9000/uav-imu/processed/feature_engineered `
  --expected-imus 3 `
  --window-seconds 1 `
  --phase AIRBORNE_WINDOW `
  --overwrite
```

Verifikasi output Feature Engineering:

```powershell
docker compose exec namenode hdfs dfs -ls -R /uav-imu/processed/feature_engineered
```

| Output | Description |
| --- | --- |
| `labelled_parquet` | Dataset utama berlabel dalam format Parquet |
| `labelled_csv` | Dataset utama berlabel dalam format CSV |
| `excluded_windows_parquet` | Window yang dikecualikan dalam format Parquet |
| `excluded_windows_csv` | Window yang dikecualikan dalam format CSV |
| `thresholds_csv` | Threshold untuk proses deteksi anomali |
| `feature_engineering_summary_json` | Ringkasan proses Feature Engineering |

### 7.9. Jalankan analisis Spark SQL dan DataFrame API

Analisis menggunakan dataset hasil Feature Engineering dalam format Parquet. Script menjalankan analisis distribusi label, distribusi fase penerbangan, statistik deskriptif fitur sensor IMU, serta perbandingan karakteristik sensor antara kelompok `STABLE` dan `NOT_STABLE`.

Jalankan script analisis:

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  /workspace/src/spark/analyze_imu.py `
  --input hdfs://namenode:9000/uav-imu/processed/feature_engineered/labelled_parquet `
  --output hdfs://namenode:9000/uav-imu/processed/spark_analysis `
  --overwrite `
  --show-rows 50
```

Verifikasi hasil analisis pada HDFS:

```powershell
docker compose exec namenode hdfs dfs -ls -R /uav-imu/processed/spark_analysis
```

Periksa ukuran direktori hasil analisis:

```powershell
docker compose exec namenode hdfs dfs -du -h /uav-imu/processed/spark_analysis
```

Output analisis disimpan dalam beberapa direktori CSV, yaitu:

- `class_distribution`
- `phase_distribution`
- `imu_descriptive_statistics`
- `stable_vs_not_stable`

Setiap output Spark CSV merupakan direktori yang berisi satu atau lebih `part-*` files dan file `_SUCCESS`, bukan satu file CSV tunggal.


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
