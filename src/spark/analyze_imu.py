from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, count, round, stddev

# =====================================================
# 1. MEMBUAT SPARK SESSION
# =====================================================

spark = (
    SparkSession.builder
    .appName("UAV-IMU-Flight-Quality-Analysis")
    .getOrCreate()
)

# =====================================================
# 2. MEMBACA DATASET DARI HDFS
# =====================================================

DATA_PATH = (
    "hdfs://namenode:9000/"
    "uav-imu/processed/"
    "imu_flight_quality_1s_combined.csv"
)

df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(DATA_PATH)
)

# Fitur sinyal IMU utama (IMU 0 per window 1 detik)
FEATURE_COLUMNS = [
    "imu0_rotation_path_deg",
    "imu0_gyro_rate_p95_dps",
    "imu0_gyro_delta_p95_dps2",
    "imu0_gyro_axis_change_p95_deg",
    "imu0_accel_norm_std_ms2",
    "imu0_accel_norm_p95_ms2",
]

# =====================================================
# ANALISIS 1: DISTRIBUSI KELAS KUALITAS PENERBANGAN
# =====================================================

print("\n" + "=" * 70)
print("ANALISIS 1: DISTRIBUSI KELAS KUALITAS PENERBANGAN")
print("=" * 70)

total_rows = df.count()

quality_distribution = (
    df.groupBy("quality_label")
    .agg(count("*").alias("total_windows"))
    .withColumn(
        "percentage",
        round(col("total_windows") / total_rows * 100, 2),
    )
    .orderBy("quality_label")
)

print("Total window 1 detik:", total_rows)
quality_distribution.show(truncate=False)

print("Rincian sumber pelabelan (bad_source):")
(
    df.groupBy("quality_label", "bad_source")
    .agg(count("*").alias("total_windows"))
    .withColumn(
        "percentage",
        round(col("total_windows") / total_rows * 100, 2),
    )
    .orderBy("quality_label", "bad_source")
    .show(truncate=False)
)

# =====================================================
# ANALISIS 2: STATISTIK DESKRIPTIF FITUR SENSOR IMU
# =====================================================

print("\n" + "=" * 70)
print("ANALISIS 2: STATISTIK DESKRIPTIF FITUR SENSOR IMU (IMU 0)")
print("=" * 70)

sensor_statistics = df.select(
    *[
        col(feature).cast("double").alias(feature)
        for feature in FEATURE_COLUMNS
    ]
).describe()

sensor_statistics.show(truncate=False)

# =====================================================
# ANALISIS 3: PERBANDINGAN SENSOR STABLE VS NOT_STABLE
# =====================================================

print("\n" + "=" * 70)
print("ANALISIS 3: KARAKTERISTIK SENSOR STABLE VS NOT_STABLE")
print("=" * 70)

quality_sensor_analysis = (
    df.groupBy("quality_label")
    .agg(
        *[
            round(avg(col(feature)), 4).alias(f"{feature}_mean")
            for feature in FEATURE_COLUMNS
        ],
        *[
            round(stddev(col(feature)), 4).alias(f"{feature}_stddev")
            for feature in FEATURE_COLUMNS
        ],
    )
    .orderBy("quality_label")
)

quality_sensor_analysis.show(vertical=True, truncate=False)

# =====================================================
# 4. MENUTUP SPARK SESSION
# =====================================================

spark.stop()

print("\nAnalisis dataset kualitas penerbangan IMU selesai.")
