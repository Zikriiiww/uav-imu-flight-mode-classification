from __future__ import annotations

import argparse

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# =====================================================
# DAFTAR FITUR SENSOR IMU
# =====================================================

# Enam metrik yang dianalisis untuk setiap IMU (0, 1, dan 2).
METRICS = [
    "rotation_path_deg",
    "gyro_rate_p95_dps",
    "gyro_delta_p95_dps2",
    "gyro_axis_change_p95_deg",
    "accel_norm_std_ms2",
    "accel_norm_p95_ms2",
]

# Total terdapat 18 fitur: enam metrik dikalikan tiga IMU.
FEATURE_COLUMNS = [f"imu{imu}_{metric}" for imu in range(3) for metric in METRICS]


# =====================================================
# 1. MEMBACA ARGUMEN PROGRAM
# =====================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analisis dataset kualitas penerbangan UAV menggunakan Apache Spark."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Lokasi direktori dataset Parquet hasil feature engineering di HDFS.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Lokasi direktori untuk menyimpan hasil analisis dalam format CSV.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Mengizinkan penimpaan direktori hasil analisis yang sudah ada.",
    )
    parser.add_argument(
        "--show-rows",
        type=int,
        default=50,
        help="Jumlah baris maksimum yang ditampilkan pada tabel hasil analisis.",
    )
    return parser.parse_args()


# =====================================================
# 2. MEMVALIDASI STRUKTUR DATASET
# =====================================================

def check_schema(df: DataFrame) -> None:
    # Memastikan kolom label, fase penerbangan, dan seluruh fitur IMU tersedia.
    required = ["quality_label", "binary_label", "phase", *FEATURE_COLUMNS]
    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan pada dataset hasil feature engineering: {missing}"
        )


# =====================================================
# 3. MENYIMPAN HASIL ANALISIS
# =====================================================

def save_csv(df: DataFrame, output_root: str | None, name: str, mode: str) -> None:
    # Simpan hasil sebagai direktori CSV di HDFS jika lokasi output ditentukan.
    # Spark menghasilkan direktori yang berisi satu atau beberapa part-files.
    if output_root:
        output_path = f"{output_root.rstrip('/')}/{name}"
        df.write.mode(mode).option("header", True).csv(output_path)


# =====================================================
# 4. MENJALANKAN ANALISIS DATA IMU
# =====================================================

def main() -> int:
    args = parse_args()

    if args.show_rows < 1:
        raise ValueError("--show-rows harus minimal 1.")

    # Membuat Spark Session sebagai lingkungan pemrosesan dataset.
    spark = (
        SparkSession.builder
        .appName("UAV-IMU-Flight-Quality-Analysis")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Membaca dataset final hasil feature engineering dari HDFS.
        df = spark.read.parquet(args.input)

        # Memeriksa ketersediaan seluruh kolom yang dibutuhkan dalam analisis.
        check_schema(df)

        # Menggunakan window yang sudah memiliki label STABLE atau NOT_STABLE.
        # Window yang dikecualikan pada proses labeling tidak disertakan.
        labelled = df.filter(F.col("quality_label").isin("STABLE", "NOT_STABLE"))
        total = labelled.count()

        if total == 0:
            raise ValueError("Dataset tidak memiliki window berlabel STABLE/NOT_STABLE.")

        # Menampilkan informasi umum dataset yang dianalisis.
        print("\n========== DATASET INFORMATION ==========")
        print(f"Input path       : {args.input}")
        print(f"Labelled windows : {total:,}")
        print(f"Columns          : {len(df.columns)}")
        df.printSchema()

        output_mode = "overwrite" if args.overwrite else "errorifexists"

        # =====================================================
        # ANALISIS 1: DISTRIBUSI KELAS KUALITAS PENERBANGAN
        # =====================================================

        # Menggunakan Spark SQL untuk menghitung jumlah dan persentase
        # window pada setiap kelas STABLE dan NOT_STABLE.
        labelled.createOrReplaceTempView("uav_flight_quality")

        class_distribution = spark.sql("""
            WITH label_counts AS (
                SELECT
                    quality_label,
                    COUNT(*) AS total_windows
                FROM uav_flight_quality
                GROUP BY quality_label
            ),
            total_counts AS (
                SELECT SUM(total_windows) AS total
                FROM label_counts
            )
            SELECT
                l.quality_label,
                l.total_windows,
                ROUND(l.total_windows * 100.0 / t.total, 2) AS percentage
            FROM label_counts l
            CROSS JOIN total_counts t
            ORDER BY l.quality_label
        """)

        print("\n" + "=" * 78)
        print("ANALISIS 1: DISTRIBUSI KELAS KUALITAS PENERBANGAN")
        print("=" * 78)
        class_distribution.show(args.show_rows, truncate=False)
        save_csv(class_distribution, args.output, "class_distribution", output_mode)

        # Menghitung jumlah dan persentase masing-masing label pada setiap fase.
        phase_distribution = spark.sql("""
            SELECT
                phase,
                quality_label,
                COUNT(*) AS total_windows,
                ROUND(
                    COUNT(*) * 100.0
                    / SUM(COUNT(*)) OVER (PARTITION BY phase),
                    2
                ) AS percentage_within_phase
            FROM uav_flight_quality
            GROUP BY phase, quality_label
            ORDER BY phase, quality_label
        """)

        print("\nDISTRIBUSI LABEL BERDASARKAN FASE PENERBANGAN")
        phase_distribution.show(args.show_rows, truncate=False)
        save_csv(phase_distribution, args.output, "phase_distribution", output_mode)

        # =====================================================
        # ANALISIS 2: STATISTIK DESKRIPTIF FITUR SENSOR IMU
        # =====================================================

        # Menghitung jumlah nilai valid, rata-rata, standar deviasi,
        # nilai minimum, dan maksimum dari 18 fitur sensor IMU.
        # Nilai null, NaN, dan tak hingga tidak disertakan dalam perhitungan.
        expressions = []
        finite_features = {}

        for feature in FEATURE_COLUMNS:
            numeric = F.col(feature).cast("double")
            finite_value = F.when(
                numeric.isNotNull()
                & (~F.isnan(numeric))
                & (F.abs(numeric) < F.lit(float("inf"))),
                numeric,
            )
            finite_features[feature] = finite_value

            expressions.extend([
                F.count(finite_value).alias(f"{feature}_finite_n"),
                F.round(F.avg(finite_value), 6).alias(f"{feature}_mean"),
                F.round(F.stddev(finite_value), 6).alias(f"{feature}_stddev"),
                F.round(F.min(finite_value), 6).alias(f"{feature}_min"),
                F.round(F.max(finite_value), 6).alias(f"{feature}_max"),
            ])

        descriptive_statistics = labelled.agg(*expressions)

        print("\n" + "=" * 78)
        print("ANALISIS 2: STATISTIK DESKRIPTIF FITUR SENSOR IMU")
        print("=" * 78)
        descriptive_statistics.show(truncate=False, vertical=True)
        save_csv(
            descriptive_statistics,
            args.output,
            "imu_descriptive_statistics",
            output_mode,
        )

        # =====================================================
        # ANALISIS 3: PERBANDINGAN SENSOR STABLE VS NOT_STABLE
        # =====================================================

        # Membandingkan rata-rata dan standar deviasi setiap fitur sensor
        # antara window STABLE dan NOT_STABLE.
        # Label merupakan hasil aturan (rule-based) pada feature engineering.
        comparison_expressions = [F.count("*").alias("total_windows")]

        for feature in FEATURE_COLUMNS:
            numeric = finite_features[feature]
            comparison_expressions.extend([
                F.round(F.avg(numeric), 6).alias(f"{feature}_mean"),
                F.round(F.stddev(numeric), 6).alias(f"{feature}_stddev"),
            ])

        stable_comparison = (
            labelled.groupBy("quality_label")
            .agg(*comparison_expressions)
            .orderBy("quality_label")
        )

        print("\n" + "=" * 78)
        print("ANALISIS 3: PERBANDINGAN KARAKTERISTIK SENSOR STABLE VS NOT_STABLE")
        print("=" * 78)
        stable_comparison.show(truncate=False, vertical=True)
        save_csv(
            stable_comparison,
            args.output,
            "stable_vs_not_stable",
            output_mode,
        )

        # Menampilkan lokasi penyimpanan seluruh hasil analisis jika digunakan.
        if args.output:
            print(f"\nHasil analisis CSV disimpan di: {args.output}")
            print("Setiap output Spark CSV merupakan direktori berisi part-files.")

        print("\nAnalisis dataset kualitas penerbangan IMU selesai.")
        return 0

    finally:
        # Menutup Spark Session setelah seluruh analisis selesai dijalankan.
        spark.stop()


# =====================================================
# 5. MENJALANKAN PROGRAM UTAMA
# =====================================================

if __name__ == "__main__":
    raise SystemExit(main())
