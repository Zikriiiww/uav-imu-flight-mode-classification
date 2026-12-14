from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, isnan

# 1. Membuat Spark Session
spark = (
    SparkSession.builder
    .appName("UAV-IMU-Read-HDFS")
    .getOrCreate()
)

# 2. Menentukan lokasi dataset kualitas penerbangan di HDFS
DATA_PATH = (
    "hdfs://namenode:9000/"
    "uav-imu/processed/"
    "imu_flight_quality_1s_combined.csv"
)

# 3. Membaca dataset CSV dari HDFS
df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(DATA_PATH)
)

IMU_FEATURE_COLUMNS = [
    f"imu{imu}_{metric}"
    for imu in range(3)
    for metric in (
        "rotation_path_deg",
        "gyro_rate_p95_dps",
        "gyro_delta_p95_dps2",
        "gyro_axis_change_p95_deg",
        "accel_norm_std_ms2",
        "accel_norm_p95_ms2",
    )
]

# 4. Menampilkan struktur kolom dan tipe data
print("\n========== DATASET SCHEMA ==========")
df.printSchema()

# 5. Menampilkan jumlah data dan duplikasi
total_rows = df.count()
duplicate_rows = total_rows - df.dropDuplicates().count()
print("\n========== DATASET INFORMATION ==========")
print("Total rows    :", total_rows)
print("Total columns :", len(df.columns))
print("Duplicate rows:", duplicate_rows)

# 6. Memeriksa nilai kosong pada fitur IMU dan target
print("\n========== MISSING VALUES (IMU FEATURES & TARGET) ==========")
missing_exprs = [
    count(
        when(col(c).isNull() | isnan(col(c)), c)
    ).alias(c)
    for c in IMU_FEATURE_COLUMNS
] + [
    count(when(col("quality_label").isNull(), "quality_label")).alias("quality_label")
]
df.select(missing_exprs).show(vertical=True, truncate=False)

# 7. Menampilkan lima baris pertama (kolom ringkas)
print("\n========== FIRST 5 ROWS ==========")
preview_cols = [
    "flight_id",
    "window_id",
    "phase",
    "imu0_rotation_path_deg",
    "imu0_gyro_rate_p95_dps",
    "imu0_accel_norm_std_ms2",
    "bad_source",
    "quality_label",
]
df.select(preview_cols).show(5, truncate=False)

# 8. Menampilkan distribusi target
print("\n========== TARGET DISTRIBUTION ==========")
df.groupBy("quality_label").count().orderBy("quality_label").show(truncate=False)

# 9. Menghentikan Spark Session
spark.stop()
