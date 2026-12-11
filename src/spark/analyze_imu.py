from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    count,
    col,
    avg,
    stddev,
    min,
    max,
    round
)

# =====================================================
# 1. MEMBUAT SPARK SESSION
# =====================================================

spark = (
    SparkSession.builder
    .appName("UAV-IMU-Data-Analysis")
    .getOrCreate()
)

# =====================================================
# 2. MEMBACA DATASET DARI HDFS
# =====================================================

DATA_PATH = (
    "hdfs://namenode:9000/"
    "uav-imu/processed/"
    "imu_classification_dataset.csv"
)

df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(DATA_PATH)
)

# Daftar fitur sensor IMU
FEATURE_COLUMNS = [
    "gyr_x",
    "gyr_y",
    "gyr_z",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_magnitude",
    "accel_magnitude"
]

# =====================================================
# ANALISIS 1: DISTRIBUSI MODE PENERBANGAN
# =====================================================

print("\n" + "=" * 70)
print("ANALISIS 1: DISTRIBUSI MODE PENERBANGAN")
print("=" * 70)

total_rows = df.count()

mode_distribution = (
    df.groupBy("mode_label")
    .agg(count("*").alias("total_data"))
    .withColumn(
        "percentage",
        round(col("total_data") / total_rows * 100, 2)
    )
    .orderBy("mode_label")
)

print("Total observasi:", total_rows)
mode_distribution.show(truncate=False)

# =====================================================
# ANALISIS 2: STATISTIK DESKRIPTIF SENSOR IMU
# =====================================================

print("\n" + "=" * 70)
print("ANALISIS 2: STATISTIK DESKRIPTIF SENSOR IMU")
print("=" * 70)

sensor_statistics = df.select(
    *[
        col(feature).cast("double").alias(feature)
        for feature in FEATURE_COLUMNS
    ]
).describe()

sensor_statistics.show(truncate=False)

# =====================================================
# ANALISIS 3: PERBANDINGAN SENSOR BERDASARKAN MODE
# =====================================================

print("\n" + "=" * 70)
print("ANALISIS 3: KARAKTERISTIK SENSOR BERDASARKAN MODE")
print("=" * 70)

mode_sensor_analysis = (
    df.groupBy("mode_label")
    .agg(
        *[
            avg(col(feature)).alias(f"{feature}_mean")
            for feature in FEATURE_COLUMNS
        ],
        *[
            stddev(col(feature)).alias(f"{feature}_stddev")
            for feature in FEATURE_COLUMNS
        ]
    )
    .orderBy("mode_label")
)

mode_sensor_analysis.show(truncate=False)

# =====================================================
# 4. MENUTUP SPARK SESSION
# =====================================================

spark.stop()

print("\nAnalisis dataset IMU selesai.")