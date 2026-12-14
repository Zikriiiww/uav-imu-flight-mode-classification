# HDFS Implementation

## 1. Objective
Mengimplementasikan Hadoop Distributed File System (HDFS)
sebagai media penyimpanan dataset UAV IMU.

## 2. Cluster Configuration

- NameNode: 1
- DataNode: 1
- Replication Factor: 1
- Hadoop Version: 3.2.1

## 3. HDFS Directory Structure

```text
/uav-imu/
├── source/
│   └── flight_01/
│       └── imu_full_all_instances.csv
├── processed/
│   └── imu_flight_quality_1s_combined.csv
├── analysis/
└── results/
```

## 4. Dataset

Dataset berasal dari hasil ekstraksi log DataFlash UAV ArduPilot (`data/00000219.BIN`) yang telah dikonversi menjadi CSV:

- `imu_full_all_instances.csv` (46,5 MB): data mentah IMU hasil ekstraksi seluruh instance.
- `imu_flight_quality_1s_combined.csv` (754,5 KB): dataset window 1 detik dengan 18 fitur IMU dan label `GOOD_FLIGHT` / `BAD_FLIGHT`.

## 5. Upload Process

Pembuatan direktori dan unggah dataset dijalankan di dalam container `uav-imu-namenode`:

```bash
docker exec uav-imu-namenode bash -c '
hdfs dfs -mkdir -p /uav-imu/source/flight_01 /uav-imu/processed /uav-imu/analysis /uav-imu/results &&
hdfs dfs -put -f /workspace/data/processed/imu_full_all_instances.csv /uav-imu/source/flight_01/ &&
hdfs dfs -put -f /workspace/data/processed_combined/imu_flight_quality_1s_combined.csv /uav-imu/processed/
'
```

## 6. Verification

Verifikasi menggunakan `docker compose ps`, `hdfs dfs -ls -h -R /uav-imu`, `hdfs dfs -du -s -h /uav-imu`, dan `hdfs dfsadmin -report`:

- NameNode Status: Up (healthy), Web UI aktif di `http://localhost:9871`
- DataNode Status: Up (healthy), 1 Live DataNode (`Normal`), 0 missing/corrupt/under-replicated blocks
- Number of CSV Files: 2 (`imu_full_all_instances.csv` dan `imu_flight_quality_1s_combined.csv`)
- Total Dataset Size: 47,2 MB (46,5 MB di `/uav-imu/source/flight_01/` + 754,5 KB di `/uav-imu/processed/`)
- HDFS Upload Status: Berhasil

## 7. Conclusion

Cluster Hadoop HDFS di Docker (`uav-imu-namenode` dan `uav-imu-datanode`) berjalan normal dengan 1 live DataNode dan tanpa block rusak. Kedua dataset CSV terbaru sudah tersimpan di `/uav-imu/source/flight_01/` dan `/uav-imu/processed/` sehingga siap dibaca oleh Apache Spark pada tahap pemrosesan berikutnya.