# UAV IMU Big Data Analysis & Flight-Mode Classification

**Judul proyek:** *Analisis Data IMU Fase Takeoff hingga Landing pada UAV untuk Klasifikasi Mode Terbang dengan Random Forest*

Repository ini berisi dataset hasil ekstraksi satu log ArduPilot DataFlash (`.bin`), skrip untuk mereproduksi ekstraksi, eksplorasi data, rancangan penyimpanan HDFS, analisis Apache Spark, dan baseline klasifikasi Random Forest menggunakan Spark MLlib.

> **Status: dataset awal dari satu file log.** File ini cukup untuk membangun dan memvalidasi alur pengolahan data, tetapi belum cukup untuk menyimpulkan kemampuan generalisasi model pada penerbangan lain.

## Ringkasan hasil ekstraksi

| Item | Hasil |
|---|---:|
| Ukuran file sumber | 15,139,597 byte |
| Firmware | ArduPlane V4.6.1 |
| Record IMU keseluruhan | **35.884** |
| IMU instance 0 | 17.942 |
| IMU instance 1 | 17.942 |
| Record IMU dalam interval armed | 28.390 |
| Kandidat data model (instance 0, armed) | 14.195 |
| Rentang timestamp IMU | 54,402494–990,622889 detik pada clock log |

Distribusi label untuk keseluruhan record IMU:

| Mode | Record |
|---|---:|
| FBWA | 34.472 |
| AUTO | 1.162 |
| RTL | 112 |
| UNKNOWN | 138 |

Label diberikan dengan mengambil event `MODE` terakhir pada atau sebelum timestamp IMU. `UNKNOWN` berarti belum ada event MODE sebelumnya pada bagian awal log.

## Penanda kejadian untuk analisis khusus

| Kejadian | Timestamp log (detik) | Interpretasi |
|---|---:|---|
| Pesan `Mission: 1 Takeoff` terpilih | 917,562977 | Anchor pesan misi, bukan bukti tepat saat roda terangkat |
| `STAT.isFlying` berubah menjadi 1 | 919,224830 | Indikator firmware mulai menganggap UAV terbang |
| `STAT.isFlying` berubah dari 1 ke 0 | 963,025341 | **Kandidat touchdown**, belum terverifikasi secara fisik |
| Disarmed pada akhir interval fokus | 975,625178 | ARM berubah ke 0; bukan otomatis waktu touchdown |

Jendela analisis yang dibuat:

- `PRE_TAKEOFF_10S`: 10 detik sebelum pesan Mission: Takeoff.
- `TAKEOFF_EVENT_WINDOW`: dari pesan Mission: Takeoff sampai indikator `STAT.isFlying` berubah menjadi 1.
- `AIRBORNE_WINDOW`: dari `STAT.isFlying = 1` sampai transisi 1 ke 0 pada interval fokus.
- `POST_TOUCHDOWN_10S`: 10 detik sesudah kandidat touchdown berbasis `STAT.isFlying`.

Jumlah record per kelompok pada CSV keseluruhan:

| Window | Record (dua instance) |
|---|---:|
| Di luar jendela khusus | 29.338 |
| Sebelum takeoff (10 detik) | 1.000 |
| Takeoff event window | 166 |
| Airborne window | 4.380 |
| Setelah kandidat touchdown (10 detik) | 1.000 |

**Penting:** label `POST_TOUCHDOWN_10S` bersifat provisional karena titik awalnya adalah transisi `STAT.isFlying: 1 → 0`, bukan konfirmasi independen bahwa UAV telah menyentuh tanah. Validasi silang dengan GPS, BARO, pesan log, video, atau catatan pilot diperlukan sebelum publikasi.

## Struktur repository

```text
uav-imu-bigdata/
├── data/
│   ├── interim/       # Event MODE, ARM, STAT, MSG dan anchor kejadian
│   ├── processed/     # Dataset CSV hasil ekstraksi dan turunan
│   └── samples/       # Sampel kecil untuk preview GitHub
├── docs/              # Metodologi, kamus data, dan catatan eksperimen
├── notebooks/         # Notebook eksplorasi dan implementasi
├── reports/
│   ├── figures/       # Grafik hasil analisis
│   └── draft_article/ # Kerangka draf artikel
├── scripts/           # Perintah bantu HDFS
├── src/
│   ├── pipeline/      # Decoder dan pembentuk dataset
│   ├── analysis/      # Analisis Apache Spark
│   └── models/        # Baseline Spark MLlib Random Forest
└── artifacts/         # Metrik dan model hasil eksperimen
```

## Dataset yang disediakan

| File | Baris data | Penggunaan |
|---|---:|---|
| `data/processed/imu_full_all_instances.csv` | 35.884 | Seluruh data IMU; dataset utama untuk EDA |
| `data/processed/imu_instance_0.csv` | 17.942 | Stream sensor instance 0 |
| `data/processed/imu_instance_1.csv` | 17.942 | Stream sensor instance 1 |
| `data/processed/imu_armed_periods_all_instances.csv` | 28.390 | Baris IMU pada interval ARM aktif |
| `data/processed/imu_model_candidate_instance0_armed.csv` | 14.195 | Kandidat luas dari seluruh interval ARM (termasuk interval lain dalam log) |
| `data/processed/imu_focus_flight_all_instances.csv` | 7.080 | Interval ARM fokus yang memuat pesan takeoff terpilih, kedua instance |
| `data/processed/imu_focus_flight_instance0.csv` | 3.540 | Interval fokus, IMU instance 0 |
| `data/processed/imu_model_candidate_instance0_focus.csv` | 3.540 | Kandidat utama model untuk interval fokus takeoff–landing |
| `data/processed/imu_focus_airborne_all_instances.csv` | 4.380 | Record dengan STAT.isFlying=1 pada interval fokus |
| `data/processed/imu_critical_windows_flight01.csv` | 6.546 | Jendela pra-takeoff, takeoff, airborne, dan pasca-kandidat touchdown |
| `data/processed/record_type_counts.csv` | — | Jumlah record tiap tipe DataFlash |
| `data/processed/dataset_summary.json` | — | Ringkasan dan batasan hasil ekstraksi |

CSV `imu_full_all_instances.csv` mempertahankan dua instance IMU. Jangan menganggap 35.884 record sebagai 35.884 sampel independen: dua instance merupakan dua stream sensor yang tercatat dalam penerbangan yang sama.

## Menjalankan ulang ekstraksi

File BIN sumber tidak disertakan dalam repository Git agar repository tetap ringan. Letakkan file sumber secara lokal, misalnya di `data/raw/flight_01.bin` (folder `data/raw` diabaikan oleh Git), lalu jalankan:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/pipeline/build_dataset_from_bin.py \
  data/raw/flight_01.bin \
  --flight-id flight_01 \
  --out-dir data/processed/flight_01 \
  --interim-dir data/interim/flight_01
```

Skrip membaca definisi FMT dari DataFlash, mengekstrak IMU/MODE/ARM/STAT/MSG, melakukan forward-fill status pada timestamp IMU, dan membangun dataset turunan. Gunakan `--flight-id` yang unik untuk setiap log. Untuk beberapa sortie dalam satu log, anchor takeoff yang dipilih adalah pesan `Mission: Takeoff` terakhir yang berada pada interval ARM aktif; pemilihan ini tetap perlu ditinjau oleh peneliti.

Untuk menggabungkan beberapa hasil ekstraksi (setiap log harus disimpan dalam folder output tersendiri):

```bash
python src/pipeline/merge_flight_datasets.py \
  data/processed/flight_01 data/processed/flight_02 \
  --out-dir data/processed/combined
```

Script gabungan akan membuat dataset pooled dengan `flight_id` berbeda. Setelah itu, gunakan folder `combined` sebagai sumber upload ke HDFS. Untuk training final, tetap lakukan holdout berdasarkan `flight_id`.

## Alur Hadoop HDFS dan Apache Spark

Buat direktori HDFS:

```bash
hdfs dfs -mkdir -p /uav_imu/processed/imu_full
hdfs dfs -mkdir -p /uav_imu/processed/imu_model
hdfs dfs -mkdir -p /uav_imu/interim/events
```

Upload dataset:

```bash
hdfs dfs -put data/processed/imu_full_all_instances.csv /uav_imu/processed/imu_full/
hdfs dfs -put data/processed/imu_model_candidate_instance0_focus.csv /uav_imu/processed/imu_model/
hdfs dfs -put data/interim/*.csv /uav_imu/interim/events/
hdfs dfs -ls -R /uav_imu
```

Sesuaikan alamat HDFS pada script Spark dengan konfigurasi cluster. Contoh pembacaan Spark ada di `src/analysis/spark_analysis.py`, sedangkan baseline MLlib ada di `src/models/random_forest_spark.py`.

## Rencana analisis dan machine learning

1. Audit jumlah baris, tipe data, missing value, duplikasi, dan distribusi mode.
2. Analisis statistik gyroscope dan accelerometer pada keseluruhan data.
3. Bandingkan karakteristik IMU menurut mode penerbangan.
4. Highlight pola sensor pada 10 detik sebelum takeoff dan 10 detik sesudah kandidat touchdown.
5. Klasifikasikan `mode_label` menggunakan enam sumbu raw IMU sebagai fitur baseline.
6. Evaluasi accuracy, precision, recall, F1-score, confusion matrix, dan waktu komputasi.

**Target model adalah `mode_label`, bukan fase penerbangan.** Pada dataset interval fokus yang paling relevan dengan judul saat ini, kelas yang teramati adalah FBWA (3.225 baris) dan AUTO (315 baris); RTL tidak muncul pada interval fokus tersebut. RTL hanya muncul pada interval ARM lain dalam log. `critical_window`, `flight_period`, `is_armed`, dan `is_flying_stat` merupakan atribut bantu analisis/segmentasi, bukan target klasifikasi utama.

## Validitas evaluasi

Saat ini seluruh data berasal dari satu file log dan satu `flight_id`. Random split per baris dapat membuat sampel temporal yang berdekatan masuk ke train dan test sehingga performa menjadi terlalu optimistis. Evaluasi generalisasi yang lebih layak membutuhkan beberapa penerbangan independen dan pembagian train/test berdasarkan `flight_id`.

Skrip model menyediakan row-split hanya untuk smoke test pipeline dan menandainya bukan hasil evaluasi ilmiah. Jangan melaporkan skor smoke test sebagai bukti bahwa model dapat menggeneralisasi ke penerbangan lain.

MongoDB tidak diimplementasikan pada baseline ini karena panduan proyek akhir menempatkannya sebagai komponen opsional. Fokus implementasi repository adalah HDFS, Apache Spark, Spark SQL/DataFrame API, dan Spark MLlib.

## Lisensi dan penggunaan data

Sumber dataset adalah log penerbangan yang diberikan pemilik proyek untuk tugas mata kuliah. Cantumkan sumber, konteks pengumpulan, izin penggunaan, dan detail perangkat UAV pada laporan akhir. Jangan memasukkan identitas sensitif atau data penerbangan pihak lain tanpa izin.
