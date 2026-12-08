# Reproducibility Notes

## Lingkungan yang disarankan

- Python 3.10 atau 3.11
- pandas dan NumPy untuk ekstraksi/EDA
- Apache Hadoop HDFS untuk penyimpanan terdistribusi
- Apache Spark 3.5.x dengan PySpark 3.5.x untuk DataFrame, SQL, dan MLlib
- Java yang kompatibel dengan distribusi Spark yang digunakan

## Mengulang ekstraksi

Simpan BIN asli secara lokal di `data/raw/flight_01.bin` (tidak di-commit karena di-ignore). Jalankan skrip `src/pipeline/build_dataset_from_bin.py`. Skrip menulis dataset full, per-instance, armed-period, candidate model, critical windows, event tables, dan `dataset_summary.json`.

## Pemeriksaan hasil ekstraksi sumber saat ini

- 35.884 IMU records, 17.942 per instance.
- 28.390 IMU records ketika ARM aktif, dua instance.
- 14.195 record instance 0 pada seluruh interval ARM.
- 3.540 record pada interval ARM fokus, instance 0 (kandidat utama model untuk rentang proyek).
- 4.380 record pada periode `STAT.isFlying = 1` di interval fokus, dua instance.
- 6.546 record pada seluruh critical windows, dua instance.
- Kelas pada full data: FBWA 34.472, AUTO 1.162, RTL 112, UNKNOWN 138.

## Pengulangan Spark

Jalankan `scripts/upload_to_hdfs.sh`, sesuaikan `HDFS_NN` dan alamat HDFS pada script, kemudian:

```bash
spark-submit src/analysis/spark_analysis.py --input hdfs:///uav_imu/processed/imu_full/imu_full_all_instances.csv
```

Model:

```bash
spark-submit src/models/random_forest_spark.py \
  --input hdfs:///uav_imu/processed/imu_model/imu_model_candidate_instance0_focus.csv
```

Perintah model di atas akan berhenti jika hanya satu flight_id yang tersedia. Ini disengaja agar evaluasi final tidak menggunakan pemisahan baris yang rawan temporal leakage. Untuk sekadar menguji pipeline, pengguna dapat menambahkan `--allow-row-split-demo`; skor tersebut hanya smoke test.
