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

/uav-imu/
├── source/
│   └── flight_01/
├── processed/
├── analysis/
└── results/

## 4. Dataset

Dataset berasal dari hasil ekstraksi DataFlash UAV
yang sebelumnya telah dikonversi menjadi CSV.

## 5. Upload Process

Dataset diunggah menggunakan perintah:

hdfs dfs -put

## 6. Verification

- NameNode Status:
- DataNode Status:
- Number of CSV Files:
- Total Dataset Size:
- HDFS Upload Status:

## 7. Conclusion

Tuliskan kesimpulan berdasarkan hasil pengujian.