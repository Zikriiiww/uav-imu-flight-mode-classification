# UAV Flight Quality Classification Using Big Data Analytics

**Big Data Analytics | Docker | Hadoop HDFS | Apache Spark SQL | Spark MLlib**

## 1. Project Overview

Proyek ini merupakan implementasi Big Data Analytics untuk menganalisis dan mengklasifikasikan kualitas penerbangan Unmanned Aerial Vehicle (UAV) berdasarkan data sensor Inertial Measurement Unit (IMU).

Dataset yang digunakan terdiri dari sekitar **168.000 baris data IMU** yang merepresentasikan aktivitas penerbangan UAV selama kurang lebih 21 menit.

Data IMU mencakup informasi pergerakan dan orientasi UAV melalui sensor gyroscope dan accelerometer. Informasi tersebut diproses untuk mengidentifikasi karakteristik kestabilan penerbangan dan mengategorikannya ke dalam dua kelas utama, yaitu GOOD FLIGHT dan BAD FLIGHT.

Proyek ini mengintegrasikan teknologi Big Data untuk membangun alur pengolahan data berskala besar, mulai dari penyimpanan, pemrosesan, analisis, hingga klasifikasi menggunakan Machine Learning.

## 2. Project Objectives

Tujuan utama proyek ini adalah:

- Mengolah sekitar 168.000 baris data sensor IMU UAV.
- Mengidentifikasi karakteristik pergerakan UAV selama penerbangan.
- Menganalisis pola gyroscope dan accelerometer.
- Mengidentifikasi tingkat kestabilan penerbangan.
- Mengklasifikasikan kualitas penerbangan menggunakan Machine Learning.
- Mengimplementasikan ekosistem Big Data menggunakan Docker, Hadoop, dan Apache Spark.

## 3. Technology Stack

| Technology | Function |
|---|---|
| Docker | Containerization dan pengelolaan lingkungan Big Data |
| Hadoop HDFS | Distributed storage untuk dataset |
| Apache Spark | Distributed data processing |
| Spark SQL | Data cleaning, transformation, dan analytical queries |
| Spark MLlib | Machine Learning dan flight quality classification |
| Python | Bahasa pemrograman utama |
| PySpark | Integrasi Python dengan Apache Spark |
| Jupyter Notebook (Optional) | Eksplorasi dan visualisasi data |

## 4. Dataset Description

Dataset yang digunakan berisi sekitar 168.000 baris data sensor IMU dari aktivitas penerbangan UAV selama kurang lebih 21 menit.

### IMU Parameters

| Sensor | Parameter | Description |
|---|---|---|
| Gyroscope | GYR_X | Rotational movement on X-axis |
| Gyroscope | GYR_Y | Rotational movement on Y-axis |
| Gyroscope | GYR_Z | Rotational movement on Z-axis |
| Accelerometer | ACC_X | Acceleration on X-axis |
| Accelerometer | ACC_Y | Acceleration on Y-axis |
| Accelerometer | ACC_Z | Acceleration on Z-axis |

*Catatan: Nama kolom di atas merupakan contoh. Sesuaikan dengan nama kolom sebenarnya pada dataset.*

## 5. Flight Quality Classification

Sistem klasifikasi dirancang untuk mengidentifikasi kualitas penerbangan UAV berdasarkan karakteristik data IMU.

| Classification | Description |
|---|---|
| GOOD FLIGHT | Penerbangan dengan karakteristik pergerakan dan kestabilan yang memenuhi kriteria yang ditentukan. |
| BAD FLIGHT | Penerbangan dengan karakteristik ketidakstabilan atau penyimpangan yang memenuhi kriteria yang ditentukan. |

Penentuan label dilakukan melalui pendekatan analisis karakteristik sensor dan kriteria kestabilan penerbangan yang ditetapkan dalam proses preprocessing.

## 6. Big Data Architecture

Alur pengolahan data dalam proyek ini:

```text
             UAV IMU DATA
             (168K Rows)
                   |
                   v
          +------------------+
          |    Data Source   |
          |       CSV        |
          +------------------+
                   |
                   v
          +------------------+
          |     Docker       |
          | Container Setup  |
          +------------------+
                   |
                   v
          +------------------+
          |    Hadoop HDFS   |
          |   Data Storage   |
          +------------------+
                   |
                   v
          +------------------+
          |   Apache Spark   |
          |    Processing    |
          +------------------+
                   |
                   v
          +------------------+
          |    Spark SQL     |
          | Data Processing  |
          | & Data Analysis  |
          +------------------+
                   |
                   v
          +------------------+
          |  Feature         |
          |  Engineering     |
          +------------------+
                   |
                   v
          +------------------+
          |   Spark MLlib    |
          | Random Forest    |
          | Classification   |
          +------------------+
                   |
                   v
          +------------------+
          | Model Evaluation |
          +------------------+
                   |
                   v
          +------------------+
          | GOOD FLIGHT /    |
          | BAD FLIGHT       |
          +------------------+
```

## 7. Project Workflow

### Phase 1 — Data Ingestion
- Memuat dataset IMU dari file CSV.
- Memeriksa struktur dan jumlah observasi.
- Mengidentifikasi missing values dan duplikasi data.

### Phase 2 — Data Storage
- Menyiapkan Hadoop menggunakan Docker.
- Mengonfigurasi Hadoop NameNode dan DataNode.
- Memasukkan dataset ke Hadoop Distributed File System (HDFS).

### Phase 3 — Data Processing with Spark SQL
- Membaca dataset dari HDFS menggunakan PySpark.
- Melakukan data cleaning.
- Melakukan transformasi data menggunakan Spark SQL.
- Menganalisis distribusi dan karakteristik sensor IMU.

### Phase 4 — Feature Engineering
- Membentuk fitur berdasarkan nilai gyroscope dan accelerometer.
- Menghitung magnitude sensor.
- Menyiapkan feature vector untuk proses klasifikasi.
- Menentukan target label kualitas penerbangan.

### Phase 5 — Machine Learning with Spark MLlib
- Membagi dataset menjadi training dan testing data.
- Membangun model klasifikasi menggunakan Random Forest.
- Melakukan proses training dan prediction.
- Mengevaluasi performa model.

### Phase 6 — Model Evaluation
Evaluasi model menggunakan beberapa metrik:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 8. Installation and Setup

### Prerequisites

Pastikan perangkat telah memiliki:

- Docker Engine
- Docker Compose
- Python
- Git

### Clone Repository

```bash
git clone <repository-url>
cd uav-flight-quality-classification
```

### Start Docker Containers

```bash
docker compose up -d
```

### Check Running Containers

```bash
docker compose ps
```

### Access Hadoop HDFS

```bash
docker compose exec namenode bash
```

### Upload Dataset to HDFS

```bash
hdfs dfs -mkdir -p /uav/data
hdfs dfs -put /path/to/dataset.csv /uav/data/
```

*Sesuaikan lokasi file dan konfigurasi container dengan Docker Compose yang digunakan.*

## 9. Expected Results

Hasil akhir yang diharapkan dari proyek ini meliputi:

1. Dataset IMU berhasil disimpan dan diproses melalui Hadoop HDFS.
2. Data berhasil dianalisis menggunakan Spark SQL.
3. Karakteristik kestabilan penerbangan berhasil diidentifikasi.
4. Model klasifikasi berhasil dibangun menggunakan Spark MLlib.
5. Sistem dapat memberikan prediksi kategori GOOD FLIGHT dan BAD FLIGHT.
6. Performa model dapat dievaluasi menggunakan metrik klasifikasi.

## 10. Project Team

**Big Data Final Examination Project**

Developed as part of the Big Data course final examination.

## 11. Conclusion

Proyek ini mengimplementasikan teknologi Big Data untuk mengolah dan menganalisis data sensor IMU pada UAV. Dengan memanfaatkan Docker, Hadoop HDFS, Apache Spark SQL, dan Spark MLlib, proyek ini bertujuan membangun sistem analisis dan klasifikasi kualitas penerbangan berdasarkan karakteristik pergerakan UAV.

Melalui pendekatan ini, data sensor yang berjumlah besar dapat dimanfaatkan untuk memperoleh informasi mengenai kestabilan penerbangan dan mendukung proses evaluasi performa UAV.