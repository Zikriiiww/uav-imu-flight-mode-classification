
from pyspark.sql import SparkSession

# 1. Membuat Spark Session
spark = (
    SparkSession.builder
    .appName("UAV-IMU-Read-Raw-HDFS")
    .getOrCreate()
)

# 2. Mengatur level log Spark agar hanya menampilkan ERROR
spark.sparkContext.setLogLevel("ERROR")

# 3. Menentukan lokasi dataset mentah di HDFS
DATA_PATHS = {
    "IMU": (
        "hdfs://namenode:9000/"
        "uav-imu/source/imu_full_all_instances.csv"
    ),
    "ATT": (
        "hdfs://namenode:9000/"
        "uav-imu/source/att_decoded.csv"
    )
}

# 4. Membaca dataset CSV dari HDFS
datasets = {}

for name, path in DATA_PATHS.items():
    datasets[name] = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )

# 5. Menampilkan struktur kolom dan tipe data
for name, df in datasets.items():
    print(f"\n========== {name} DATASET SCHEMA ==========")
    df.printSchema()

# 6. Menampilkan jumlah data dan kolom
for name, df in datasets.items():
    print(f"\n========== {name} DATASET INFORMATION ==========")
    print("Total rows    :", df.count())
    print("Total columns :", len(df.columns))

# 7. Menampilkan nama seluruh kolom
for name, df in datasets.items():
    print(f"\n========== {name} COLUMN NAMES ==========")
    print(df.columns)

# 8. Menampilkan lima baris pertama
for name, df in datasets.items():
    print(f"\n========== {name} FIRST 5 ROWS ==========")
    df.show(5, truncate=False)

# 9. Menghentikan Spark Session
spark.stop()
