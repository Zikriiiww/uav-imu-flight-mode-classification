from pyspark.sql import SparkSession

# 1. Membuat Spark Session
spark = (
    SparkSession.builder
    .appName("UAV-IMU-Read-HDFS")
    .getOrCreate()
)

# 2. Menentukan lokasi dataset di HDFS
DATA_PATH = (
    "hdfs://namenode:9000/"
    "uav-imu/processed/"
    "imu_classification_dataset.csv"
)

# 3. Membaca dataset CSV dari HDFS
df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(DATA_PATH)
)

# 4. Menampilkan struktur kolom dan tipe data
print("\n========== DATASET SCHEMA ==========")
df.printSchema()

# 5. Menampilkan jumlah data
print("\n========== DATASET INFORMATION ==========")
print("Total rows   :", df.count())
print("Total columns:", len(df.columns))

# 6. Menampilkan lima baris pertama
print("\n========== FIRST 5 ROWS ==========")
df.show(5, truncate=False)

# 7. Menampilkan distribusi target
print("\n========== TARGET DISTRIBUTION ==========")
df.groupBy("mode_label").count().orderBy("mode_label").show()

# 8. Menghentikan Spark Session
spark.stop()