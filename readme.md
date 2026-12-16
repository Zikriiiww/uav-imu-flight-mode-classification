# UAV flight quality classification using Big Data Analytics

Big Data Analytics, Docker, Hadoop HDFS, Apache Spark SQL, and Spark MLlib.

## 1. Project overview

Proyek ini mengimplementasikan Big Data Analytics untuk menganalisis dan mengklasifikasikan kualitas penerbangan Unmanned Aerial Vehicle (UAV) berdasarkan data sensor Inertial Measurement Unit (IMU) dan data attitude (ATT) dari log ArduPilot.

Dataset yang digunakan diekstrak dari log penerbangan ArduPlane (`data/00000219.BIN`, firmware ArduPlane V4.5.7) dan terdiri dari 201.999 baris data IMU dari tiga instance sensor (`IMU 0`, `IMU 1`, `IMU 2`, masing-masing 67.333 baris) serta 33.668 baris data attitude (`ATT`). Rentang log mencakup 1.440,24 detik (sekitar 24 menit), dengan interval penerbangan utama (`FOCUS_FLIGHT_ARMED`) selama 1.298,80 detik (sekitar 21,6 menit).

Data gyroscope dan accelerometer dari ketiga IMU digabungkan dengan data error sikap (roll dan pitch) pada window 1 detik untuk mengidentifikasi kestabilan penerbangan dan mengategorikannya ke dalam dua kelas utama, yaitu `STABLE` dan `NOT_STABLE`.

## 2. Project objectives

Tujuan utama proyek ini adalah:

- Mengolah 201.999 baris data sensor IMU dan 33.668 baris data attitude (ATT) UAV.
- Mengidentifikasi karakteristik pergerakan UAV selama penerbangan pada window 1 detik.
- Menganalisis pola gyroscope, accelerometer, dan error sikap (roll/pitch) dari tiga instance IMU.
- Mengidentifikasi tingkat kestabilan penerbangan (`STABLE` vs `NOT_STABLE`).
- Mengklasifikasikan kualitas penerbangan menggunakan Machine Learning berbasis Spark MLlib.
- Mengimplementasikan ekosistem Big Data menggunakan Docker, Hadoop HDFS, dan Apache Spark.

## 3. Technology stack

| Technology | Function |
| --- | --- |
| Docker & Docker Compose | Containerization dan pengelolaan lingkungan Big Data |
| Hadoop HDFS | Distributed storage untuk dataset mentah dan hasil pemrosesan |
| Apache Spark | Distributed data processing |
| Spark SQL & DataFrame API | Data cleaning, transformation, dan analytical queries |
| Spark MLlib | Machine Learning dan klasifikasi kualitas penerbangan |
| Python | Bahasa pemrograman utama (3.11+ lokal, 3.8.10 di container Spark) |
| PySpark | Integrasi Python dengan Apache Spark |
| Pandas, NumPy, PyArrow | Komputasi metrik window dan Arrow-backed UDF (`applyInPandas`) |
| scikit-learn | Prototipe dan benchmark lokal strategi imbalance (`src/modeling/`) |
| JupyterLab (Optional) | Eksplorasi dan visualisasi data |

## 4. Dataset description

Dataset berasal dari ekstraksi log DataFlash ArduPilot `data/00000219.BIN` (ArduPlane V4.5.7) ke dua file CSV utama:

- `data/processed/imu_full_all_instances.csv`: 201.999 baris data IMU dari tiga instance sensor paralel (`imu_instance` 0, 1, dan 2, masing-masing 67.333 baris) dengan rentang log 1.440,24 detik (~24 menit).
- `data/processed_att_error/att_decoded.csv`: 33.668 baris data attitude (`ATT`) yang mencakup sudut target dan aktual (`DesRoll`, `Roll`, `DesPitch`, `Pitch`) serta error sikap dan penanda kondisi perintah steady.

### IMU parameters (`imu_full_all_instances.csv`)

| Sensor | Column | Description |
| --- | --- | --- |
| Gyroscope | `gyr_x` | Kecepatan sudut pada sumbu X (rad/s) |
| Gyroscope | `gyr_y` | Kecepatan sudut pada sumbu Y (rad/s) |
| Gyroscope | `gyr_z` | Kecepatan sudut pada sumbu Z (rad/s) |
| Accelerometer | `acc_x` | Percepatan pada sumbu X (m/s^2) |
| Accelerometer | `acc_y` | Percepatan pada sumbu Y (m/s^2) |
| Accelerometer | `acc_z` | Percepatan pada sumbu Z (m/s^2) |

Selain keenam kolom sensor tersebut, dataset IMU memuat kolom konteks seperti `flight_id`, `timestamp_us`, `imu_instance`, `mode_label`, `is_armed`, `is_flying_stat`, `flight_period`, `critical_window`, `gyro_magnitude`, dan `accel_magnitude`.

## 5. Flight quality classification

Sistem klasifikasi mengidentifikasi kualitas penerbangan UAV pada setiap window 1 detik di fase `AIRBORNE_WINDOW` berdasarkan kombinasi metrik IMU dan error attitude.

| Classification | Binary label | Description |
| --- | --- | --- |
| `STABLE` | `0` | Window penerbangan dengan pergerakan IMU dan error sikap (roll/pitch) dalam batas threshold. |
| `NOT_STABLE` | `1` | Window penerbangan yang memicu anomali gyroscope berbasis MAD pada minimal 1 IMU atau melewati threshold error steady roll/pitch. |

Penentuan label dilakukan pada tahap Feature Engineering (`src/feature_engineering/feature_engineering.py`) menggunakan aturan gabungan (OR) antara anomali IMU (4 metrik gyroscope berbasis median + scaled MAD pada 3 IMU) dan error steady attitude (`roll_err > 15°` atau `pitch_err > 6°`). Dari 1.348 window pada dataset saat ini, terdapat 1.292 window berlabel (947 `STABLE` dan 345 `NOT_STABLE`) serta 56 window yang dikecualikan (54 di luar fase `AIRBORNE_WINDOW` dan 2 window transisi fase).

## 6. Project workflow

### Phase 1: Data ingestion

- Mendekode log biner ArduPilot (`data/00000219.BIN`) menjadi dataset CSV IMU (`data/processed/imu_full_all_instances.csv`) dan attitude (`data/processed_att_error/att_decoded.csv`).
- Memeriksa struktur kolom, jumlah observasi, dan distribusi fase penerbangan.

### Phase 2: Data storage

- Menyiapkan cluster Hadoop HDFS (`namenode`, `datanode`, dan init container `hdfs-init`) menggunakan Docker Compose.
- Menyinkronkan direktori `./data` ke HDFS (`hdfs://namenode:9000/uav-imu/data`) secara otomatis melalui `hdfs-init` (`docker/hadoop/sync-data.sh`).

### Phase 3: Data preprocessing with PySpark

- Membaca dataset mentah IMU dan ATT dari HDFS menggunakan `src/preprocessing/preprocessing.py`.
- Memvalidasi skema, membersihkan baris tidak valid, menangani duplikat penuh (opsional dengan `--keep-exact-duplicates`), dan menyelaraskan `window_id` 1 detik berdasarkan titik awal waktu IMU yang sama.
- Menyimpan hasil pembersihan dalam format Parquet (`imu_parquet`, `att_parquet`) beserta ringkasan JSON.

### Phase 4: Feature engineering and labeling

- Menjalankan `src/feature_engineering/feature_engineering.py` (atau varian khusus format `feature_engineering_parquet.py` dan `feature_engineering_csv.py`).
- Membentuk 6 metrik sinyal per IMU (total 18 fitur IMU untuk IMU 0, 1, dan 2) serta agregasi error attitude per window 1 detik.
- Menghitung threshold robust (median + scaled MAD) dan menetapkan label `STABLE` / `NOT_STABLE` ke dalam skema output 60 kolom.

### Phase 5: Data analysis with Spark SQL and DataFrame API

- Menjalankan `src/spark/analyze_imu.py` pada dataset Parquet berlabel (`labelled_parquet`).
- Menganalisis distribusi kelas (`STABLE` vs `NOT_STABLE`) dengan Spark SQL, statistik deskriptif serta rata-rata 18 fitur IMU per sensor, dan perbandingan karakteristik sensor antar kelas.

### Phase 6: Machine Learning with Spark MLlib

- Melakukan benchmark awal di lokal dengan `scikit-learn` (`src/modeling/benchmark_flight_quality_sampling.py`) menggunakan split kronologis 80/20 pada 18 fitur IMU.
- Membangun pipeline klasifikasi `STABLE` / `NOT_STABLE` di Spark MLlib menggunakan `VectorAssembler` dan model klasifikasi seperti Random Forest, GBT, atau Logistic Regression.

### Phase 7: Model evaluation

Evaluasi model menggunakan metrik berikut:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC & PR-AUC
- Confusion Matrix

## 7. Installation and setup

Bagian ini berisi langkah instalasi, menjalankan container beserta sinkronisasi otomatis dataset ke HDFS, serta mengeksekusi proses preprocessing, feature engineering, dan analisis menggunakan Apache Spark. Seluruh perintah Docker dijalankan dari direktori root repository melalui PowerShell, kecuali disebutkan lain.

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

Build custom image Spark (`docker/spark/Dockerfile`) sekaligus menjalankan seluruh service (`namenode`, `datanode`, `hdfs-init`, `spark-master`, dan `spark-worker`):

```powershell
docker compose up -d --build
```

Service `hdfs-init` menjalankan `docker/hadoop/sync-data.sh` secara otomatis saat startup untuk menyinkronkan direktori lokal `./data` ke `hdfs://namenode:9000/uav-imu/data`, lalu berhenti dengan status exited (0) setelah selesai.

Periksa status container:

```powershell
docker compose ps
```

Untuk memantau log seluruh service:

```powershell
docker compose logs -f
```

Untuk memantau log service tertentu, misalnya Spark Master atau proses sinkronisasi HDFS:

```powershell
docker compose logs -f spark-master
docker compose logs hdfs-init
```

Web UI yang tersedia secara lokal:

- Hadoop NameNode UI: `http://localhost:9871`
- Hadoop DataNode UI: `http://localhost:9865`
- Spark Master UI: `http://localhost:8080`
- Spark Worker UI: `http://localhost:8081`

Verifikasi dependensi pada Spark Master dan Worker:

```powershell
docker compose exec spark-master python3 -c "import pandas, numpy, pyarrow; print('Pandas:', pandas.__version__); print('NumPy:', numpy.__version__); print('PyArrow:', pyarrow.__version__)"

docker compose exec spark-worker python3 -c "import pandas, numpy, pyarrow; print('Pandas:', pandas.__version__); print('NumPy:', numpy.__version__); print('PyArrow:', pyarrow.__version__)"
```

Versi di dalam container Spark (`docker/spark/Dockerfile`):

| Component | Version |
| --- | --- |
| Apache Spark | 3.5.6 |
| Python (container) | 3.8.10 |
| Pandas | 2.0.3 |
| NumPy | 1.24.4 |
| PyArrow | 12.0.1 |

*Catatan: Lingkungan lokal Python (`pyproject.toml` / `.python-version`) menggunakan Python 3.11+.*

### 7.4. Verifikasi dataset di HDFS

Pastikan file CSV hasil ekstraksi tersedia pada direktori lokal berikut sebelum menjalankan `docker compose up`:

```text
data/
├── processed/
│   └── imu_full_all_instances.csv
└── processed_att_error/
    └── att_decoded.csv
```

Karena `hdfs-init` (`docker/hadoop/sync-data.sh`) sudah menyinkronkan `./data` ke `/uav-imu/data` secara otomatis, tidak perlu menjalankan `hdfs dfs -put` secara manual. Verifikasi hasil sinkronisasi di HDFS:

```powershell
docker compose logs hdfs-init

docker compose exec namenode hdfs dfs -ls -h /uav-imu/data/processed /uav-imu/data/processed_att_error
```

Jika isi direktori lokal `./data` berubah, jalankan ulang sinkronisasi dengan:

```powershell
docker compose up hdfs-init
```

### 7.5. Jalankan data preprocessing dengan PySpark

Jalankan script preprocessing melalui Spark Master menggunakan dataset yang sudah disinkronkan oleh `hdfs-init`:

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  /workspace/src/preprocessing/preprocessing.py `
  --imu-input hdfs://namenode:9000/uav-imu/data/processed/imu_full_all_instances.csv `
  --att-input hdfs://namenode:9000/uav-imu/data/processed_att_error/att_decoded.csv `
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

### 7.6. Jalankan feature engineering dan labeling

Tahap Feature Engineering menggabungkan hasil preprocessing IMU dan ATT berdasarkan window 1 detik, membentuk 18 fitur sensor IMU dan metrik error ATT, mengevaluasi kriteria kestabilan, dan menghasilkan label `STABLE` serta `NOT_STABLE` (60 kolom output).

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

Tersedia juga dua varian script dengan argumen CLI yang sama jika hanya membutuhkan salah satu format output:

- `src/feature_engineering/feature_engineering_parquet.py`: menyimpan `labelled_parquet`, `excluded_windows_parquet`, `thresholds_csv`, dan `feature_engineering_summary_json`.
- `src/feature_engineering/feature_engineering_csv.py`: menyimpan `labelled_csv`, `excluded_windows_csv`, `thresholds_csv`, dan `feature_engineering_summary_json`.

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

### 7.7. Jalankan analisis Spark SQL dan DataFrame API

Analisis menggunakan dataset hasil Feature Engineering dalam format Parquet (`labelled_parquet`). Script `src/spark/analyze_imu.py` menjalankan tiga analisis utama:

1. Distribusi kelas kualitas penerbangan (`STABLE` vs `NOT_STABLE`) menggunakan Spark SQL.
2. Statistik deskriptif untuk 18 fitur sensor IMU beserta ringkasan rata-rata per sensor (`IMU 0`, `IMU 1`, `IMU 2`).
3. Perbandingan karakteristik sensor antara kelompok `STABLE` dan `NOT_STABLE` beserta ringkasan dua fitur pilihan (`gyro_rate_p95_dps` dan `accel_norm_std_ms2`).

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

Output analisis disimpan dalam lima direktori CSV, yaitu:

- `class_distribution`
- `imu_descriptive_statistics`
- `imu_mean_by_sensor`
- `stable_vs_not_stable`
- `stable_vs_not_stable_key_features`

Setiap output Spark CSV merupakan direktori yang berisi satu atau lebih `part-*` files dan file `_SUCCESS`, bukan satu file CSV tunggal.

### 7.8. Jalankan klasifikasi Machine Learning dengan Spark MLlib

Tahap pemodelan menggunakan dataset hasil Feature Engineering (`labelled_parquet` atau `labelled_csv`) untuk melatih model klasifikasi `STABLE` vs `NOT_STABLE` menggunakan Spark MLlib (`Imputer`, `VectorAssembler`, dan `RandomForestClassifier`). Script `src/modeling/benchmark_flight_quality_sampling.py` menggunakan 18 fitur sinyal IMU (6 metrik per IMU pada IMU 0, 1, dan 2) dengan pembagian kronologis 80/20 berdasarkan `window_id` tanpa kompensasi class imbalance (baseline).

Jalankan script pemodelan dan simpan hasil evaluasi serta prediksi ke HDFS:

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  /workspace/src/modeling/benchmark_flight_quality_sampling.py `
  --input hdfs://namenode:9000/uav-imu/processed/feature_engineered/labelled_parquet `
  --output hdfs://namenode:9000/uav-imu/processed/modeling/rf_baseline `
  --overwrite
```

Argumen opsional yang tersedia:

- `--input-format auto|csv|parquet`: format dataset input (default `auto`, mendeteksi otomatis dari path).
- `--train-frac`: proporsi data latih kronologis (default `0.80`).
- `--rf-trees`: jumlah pohon pada `RandomForestClassifier` (default `100`).
- `--seed`: random seed untuk reproduksibilitas (default `42`).
- `--output` / `--overwrite`: opsional; jika `--output` tidak disertakan, metrik evaluasi hanya dicetak ke terminal tanpa menulis ke HDFS.

Verifikasi hasil pemodelan pada HDFS:

```powershell
docker compose exec namenode hdfs dfs -ls -R /uav-imu/processed/modeling/rf_baseline
```

Output pemodelan disimpan dalam tiga direktori berikut:

| Output | Description |
| --- | --- |
| `metrics_csv` | Ringkasan metrik evaluasi (`accuracy`, `precision_bad`, `recall_bad`, `f1_bad`, `pr_auc`, `roc_auc`, `tn`, `fp`, `fn`, `tp`) dalam format CSV |
| `metrics_json` | Ringkasan metrik evaluasi dalam format JSON |
| `predictions_csv` | Prediksi pada data uji (`window_id`, label aktual, label prediksi, dan probabilitas `NOT_STABLE`) dalam format CSV |

## 8. Progress tracker (Panduan Proyek Akhir Big Data 2026)

Checklist progres proyek mengacu pada arsitektur wajib: Sumber Data, HDFS, Apache Spark, Spark MLlib, Evaluasi Hasil, dan Draf Artikel.

### Tahap 1: Pengumpulan data (Bobot: 10%)

- [x] Mengumpulkan log penerbangan UAV ArduPilot (`data/00000219.BIN`, 201.999 baris IMU dan 33.668 baris ATT, memenuhi syarat minimal 20.000 sampai 50.000 data).
- [x] Ekstraksi `.BIN` ke CSV (`data/processed/imu_full_all_instances.csv` dan `data/processed_att_error/att_decoded.csv`).
- [ ] Mendokumentasikan sumber, lisensi/kepemilikan data, jumlah, kualitas, dan keterbatasan dataset secara lengkap untuk laporan.

### Tahap 2: Penyimpanan data di HDFS (Bagian dari Bobot: 20%)

- [x] Menyiapkan konfigurasi cluster Hadoop HDFS di Docker (`docker-compose.yml`, `docker/hadoop/sync-data.sh`, dan `hdfs-implementation.md`).
- [x] Menyiapkan sinkronisasi otomatis dataset lokal (`./data`) ke HDFS (`/uav-imu/data`) melalui service `hdfs-init` (`docker/hadoop/sync-data.sh`).
- [x] Memverifikasi penyimpanan di HDFS (`Verification` di `hdfs-implementation.md` sudah dilengkapi, tinggal mengambil screenshot perintah `hdfs dfs -ls` untuk laporan).

### Tahap 3: Pengolahan data dan feature engineering dengan Apache Spark (Bagian dari Bobot: 20%)

- [x] Menjalankan preprocessing menggunakan PySpark dari dataset HDFS (`src/preprocessing/preprocessing.py`) dan menyimpan hasil bersih (`imu_parquet`, `att_parquet`, `preprocessing_summary_json`).
- [x] Melakukan penggabungan data IMU + ATT berdasarkan window 1 detik serta pembentukan 18 fitur IMU melalui `src/feature_engineering/feature_engineering.py` (serta varian `feature_engineering_parquet.py` dan `feature_engineering_csv.py`).
- [x] Menghasilkan label `STABLE` dan `NOT_STABLE` (947 `STABLE`, 345 `NOT_STABLE`, 56 excluded) dengan output utama 60 kolom untuk tiga IMU.
- [x] Menyimpan hasil feature engineering ke HDFS dalam format Parquet, CSV, threshold CSV, dan ringkasan JSON.

### Tahap 4: Analisis data dengan Spark SQL / DataFrame API (Bagian dari Bobot: 20%)

- [x] Memperbarui `src/spark/analyze_imu.py` untuk menjalankan 3 analisis terhadap dataset `STABLE` vs `NOT_STABLE` (distribusi kelas melalui Spark SQL, statistik deskriptif serta rata-rata 18 fitur IMU per sensor, dan perbandingan karakteristik sensor antar kelas) dan menyimpan 5 direktori output CSV ke HDFS.
- [ ] Mengambil screenshot output dan hasil analisis Spark SQL / DataFrame API untuk laporan.

### Tahap 5: Machine Learning dengan Spark MLlib (Bobot: 20%)

- [x] Prototipe dan benchmark awal di lokal menggunakan `scikit-learn` (`src/modeling/benchmark_flight_quality_sampling.py`, split kronologis 80/20, perbandingan baseline, class weight, random oversample, dan SMOTE).
- [ ] Membangun pipeline klasifikasi menggunakan Spark MLlib (`VectorAssembler`, transformasi fitur, pembagian train/test, pelatihan minimal 1 algoritma seperti `RandomForestClassifier`, `GBTClassifier`, atau `LogisticRegression`).
- [ ] Menghasilkan prediksi kelas `STABLE` / `NOT_STABLE` dari Spark MLlib.

### Tahap 6: Evaluasi dan eksperimen (Bobot: 20%)

- [ ] Mengevaluasi performa model Spark MLlib (Accuracy, Precision, Recall, F1-Score, Confusion Matrix).
- [ ] Mencatat waktu pemrosesan dan/atau eksperimen skala data serta menyusun interpretasi hasil dan keterbatasannya.

### Tahap 7: Penyajian hasil, draf artikel, dan presentasi (Bobot: 30%)

- [ ] (Opsional) Integrasi NoSQL (MongoDB) untuk menyimpan ringkasan analisis atau hasil prediksi JSON (minimal 1 operasi simpan dan 1 operasi baca).
- [ ] Menyusun Draf Artikel Ilmiah dalam Bahasa Indonesia (Judul, Abstrak, Pendahuluan, Metode Penelitian, Hasil dan Pembahasan beserta screenshot bukti HDFS, Spark, dan MLlib, Kesimpulan, dan Daftar Pustaka).
- [ ] Menyiapkan dokumen pembagian kontribusi setiap anggota kelompok.
- [ ] Menyiapkan slide presentasi dan demonstrasi program secara langsung.
