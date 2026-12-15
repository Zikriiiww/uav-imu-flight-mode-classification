from __future__ import annotations

import argparse
import json
from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

GYRO_COLUMNS = ["gyr_x", "gyr_y", "gyr_z"]
ACCEL_COLUMNS = ["acc_x", "acc_y", "acc_z"]
SENSOR_COLUMNS = GYRO_COLUMNS + ACCEL_COLUMNS
PHASE_COLUMN = "critical_window"
PREPARED_ATT_COLUMNS = {
    "window_id", "roll_err_deg", "pitch_err_deg",
    "is_steady_roll_cmd", "is_steady_pitch_cmd",
    "des_roll_rate_dps", "des_pitch_rate_dps",
}
RAW_ATT_COLUMNS = ["TimeUS", "DesRoll", "Roll", "DesPitch", "Pitch"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu-input", required=True, help="HDFS CSV path for decoded IMU rows")
    parser.add_argument("--att-input", required=True, help="HDFS CSV path for decoded/prepared ATT rows")
    parser.add_argument("--output", required=True, help="HDFS output root for cleaned Parquet")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--expected-imus", type=int, default=3)
    parser.add_argument(
        "--keep-exact-duplicates", action="store_true",
        help="Keep exact full-row IMU duplicates. Default: remove full-row duplicates.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directories")
    return parser.parse_args()


def finite_condition(column_name: str):
    value = F.col(column_name)
    return value.isNotNull() & (~F.isnan(value)) & (F.abs(value) < F.lit(float("inf")))


def read_csv(spark: SparkSession, path: str) -> DataFrame:
    return (
        spark.read.option("header", True)
        .option("inferSchema", False)
        .option("mode", "PERMISSIVE")
        .csv(path)
    )


def clean_imu(
    spark: SparkSession,
    path: str,
    expected_imus: int,
    keep_exact_duplicates: bool,
    window_seconds: float,
) -> tuple[DataFrame, dict[str, Any], int]:
    raw = read_csv(spark, path)
    required = ["timestamp_us", "imu_instance", *SENSOR_COLUMNS, PHASE_COLUMN]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Kolom wajib IMU tidak ditemukan: {missing}")
    if "flight_id" not in raw.columns:
        raw = raw.withColumn("flight_id", F.lit("flight_01"))

    raw_count = raw.count()
    print("\n========== IMU: RAW SCHEMA ==========")
    raw.printSchema()
    print(f"IMU rows before cleaning: {raw_count:,}")

    typed = raw.withColumn("flight_id", F.col("flight_id").cast("string"))
    for name in ["timestamp_us", "imu_instance", *SENSOR_COLUMNS]:
        typed = typed.withColumn(name, F.col(name).cast("double"))

    valid_key = (
        F.col("flight_id").isNotNull()
        & finite_condition("timestamp_us")
        & finite_condition("imu_instance")
    )
    invalid_key_count = typed.filter(~valid_key).count()
    cleaned = (
        typed.filter(valid_key)
        .withColumn("timestamp_us", F.col("timestamp_us").cast("long"))
        .withColumn("imu_instance", F.col("imu_instance").cast("int"))
    )

    before_dedup = cleaned.count()
    if keep_exact_duplicates:
        duplicate_rows_removed = 0
    else:
        deduplicated = cleaned.dropDuplicates()
        after_dedup = deduplicated.count()
        duplicate_rows_removed = before_dedup - after_dedup
        cleaned = deduplicated
    cleaned_count = cleaned.count()
    if cleaned_count == 0:
        raise ValueError("Tidak ada baris IMU valid setelah cleaning.")

    imu_ids = sorted(int(row[0]) for row in cleaned.select("imu_instance").distinct().collect())
    expected_ids = list(range(expected_imus))
    if not set(expected_ids).issubset(set(imu_ids)):
        raise ValueError(f"IMU instance ditemukan {imu_ids}; membutuhkan ID {expected_ids}.")

    any_finite_sensor = None
    for name in SENSOR_COLUMNS:
        condition = finite_condition(name)
        any_finite_sensor = condition if any_finite_sensor is None else (any_finite_sensor | condition)
    no_finite_sensor_count = cleaned.filter(~any_finite_sensor).count()
    if no_finite_sensor_count == cleaned_count:
        raise ValueError("Tidak ditemukan nilai sensor numerik yang valid pada seluruh data IMU.")

    # Do not drop individual rows with partially missing sensor values. The
    # feature stage evaluates finite gyro/accelerometer samples independently.
    start_us = cleaned.agg(F.min("timestamp_us").alias("start_us")).first()["start_us"]
    if start_us is None:
        raise ValueError("Tidak dapat menentukan timestamp awal IMU.")

    cleaned = (
        cleaned.withColumn(
            "elapsed_seconds",
            (F.col("timestamp_us") - F.lit(int(start_us))) / F.lit(1_000_000.0),
        )
        .withColumn(
            "window_id",
            F.floor(F.col("elapsed_seconds") / F.lit(window_seconds)).cast("long"),
        )
        .withColumn("phase", F.coalesce(F.col(PHASE_COLUMN).cast("string"), F.lit("UNKNOWN")))
    )

    stats = {
        "raw_rows": raw_count,
        "invalid_timestamp_or_imu_rows_removed": invalid_key_count,
        "rows_before_exact_deduplication": before_dedup,
        "exact_duplicate_rows_removed": duplicate_rows_removed,
        "cleaned_rows": cleaned_count,
        "rows_with_no_finite_sensor_value": no_finite_sensor_count,
        "imu_instances": imu_ids,
        "time_origin_us": int(start_us),
    }
    print("\n========== IMU: CLEANING SUMMARY ==========")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\n========== IMU: CLEANED SCHEMA ==========")
    cleaned.printSchema()
    return cleaned, stats, int(start_us)


def parse_boolean_column(df: DataFrame, name: str) -> DataFrame:
    """Normalize boolean-like CSV values without treating arbitrary text as true."""
    normalized = F.lower(F.trim(F.col(name).cast("string")))
    value = (
        F.when(normalized.isin("true", "1", "t", "yes"), F.lit(True))
        .when(normalized.isin("false", "0", "f", "no"), F.lit(False))
        .otherwise(F.lit(None).cast("boolean"))
    )
    return df.withColumn(name, value)


def clean_att(
    spark: SparkSession,
    path: str,
    imu_time_origin_us: int,
    window_seconds: float,
) -> tuple[DataFrame, dict[str, Any]]:
    raw = read_csv(spark, path)
    raw_count = raw.count()
    print("\n========== ATT: RAW SCHEMA ==========")
    raw.printSchema()
    print(f"ATT rows before cleaning: {raw_count:,}")

    if PREPARED_ATT_COLUMNS.issubset(set(raw.columns)):
        # Prepared row-level ATT data already has window_id. Preserve it; this
        # matches the original script's prepared-ATT branch.
        att = raw
        for name in [
            "window_id", "roll_err_deg", "pitch_err_deg",
            "des_roll_rate_dps", "des_pitch_rate_dps",
        ]:
            att = att.withColumn(name, F.col(name).cast("double"))
        att = parse_boolean_column(att, "is_steady_roll_cmd")
        att = parse_boolean_column(att, "is_steady_pitch_cmd")
        valid = finite_condition("window_id")
        invalid_count = att.filter(~valid).count()
        att = att.filter(valid).withColumn("window_id", F.col("window_id").cast("long"))
        mode = "prepared_row_level"
    else:
        missing = sorted(set(RAW_ATT_COLUMNS) - set(raw.columns))
        if missing:
            raise ValueError(
                "ATT harus memiliki kolom prepared row-level atau kolom raw "
                f"{RAW_ATT_COLUMNS}; kolom tidak ditemukan: {missing}"
            )
        att = raw
        for name in RAW_ATT_COLUMNS:
            att = att.withColumn(name, F.col(name).cast("double"))
        valid = finite_condition("TimeUS")
        invalid_count = att.filter(~valid).count()
        att = (
            att.filter(valid)
            .withColumn("timestamp_us", F.col("TimeUS").cast("long"))
            .withColumn(
                "elapsed_seconds",
                (F.col("timestamp_us") - F.lit(int(imu_time_origin_us))) / F.lit(1_000_000.0),
            )
            .withColumn(
                "window_id",
                F.floor(F.col("elapsed_seconds") / F.lit(window_seconds)).cast("long"),
            )
        )
        mode = "raw_dataflash_decoded"

    cleaned_count = att.count()
    if cleaned_count == 0:
        raise ValueError("Tidak ada baris ATT valid setelah cleaning.")

    # This field documents the shared clock origin and makes the alignment
    # choice auditable from the cleaned Parquet itself.
    att = att.withColumn("imu_time_origin_us", F.lit(int(imu_time_origin_us)).cast("long"))
    stats = {
        "raw_rows": raw_count,
        "invalid_timestamp_or_window_rows_removed": invalid_count,
        "cleaned_rows": cleaned_count,
        "input_format": mode,
        "shared_imu_time_origin_us": int(imu_time_origin_us),
    }
    print("\n========== ATT: CLEANING SUMMARY ==========")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\n========== ATT: CLEANED SCHEMA ==========")
    att.printSchema()
    return att, stats


def main() -> int:
    args = parse_args()
    if args.window_seconds <= 0:
        raise ValueError("--window-seconds harus lebih besar dari 0.")
    if args.expected_imus != 3:
        raise ValueError("Dataset dan output referensi proyek menggunakan tiga IMU (ID 0, 1, 2).")

    spark = SparkSession.builder.appName("UAV-IMU-ATT-Preprocessing").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    root = args.output.rstrip("/")
    paths = {
        "imu_parquet": f"{root}/imu_parquet",
        "att_parquet": f"{root}/att_parquet",
        "summary_json": f"{root}/preprocessing_summary_json",
    }
    mode = "overwrite" if args.overwrite else "errorifexists"

    try:
        imu, imu_stats, time_origin = clean_imu(
            spark, args.imu_input, args.expected_imus,
            args.keep_exact_duplicates, args.window_seconds,
        )
        att, att_stats = clean_att(spark, args.att_input, time_origin, args.window_seconds)

        imu.write.mode(mode).parquet(paths["imu_parquet"])
        att.write.mode(mode).parquet(paths["att_parquet"])

        summary = {
            "imu_input": args.imu_input,
            "att_input": args.att_input,
            "output_root": args.output,
            "parameters": {
                "window_seconds": args.window_seconds,
                "expected_imus": args.expected_imus,
                "exact_duplicate_policy": "keep" if args.keep_exact_duplicates else "remove_full_row_duplicates",
            },
            "imu": imu_stats,
            "att": att_stats,
            "outputs": paths,
        }
        summary_df = spark.createDataFrame(
            [(json.dumps(summary, ensure_ascii=False),)], ["value"]
        )
        summary_df.write.mode(mode).text(paths["summary_json"])

        print("\n========== PREPROCESSING FINISHED ==========")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("\nOutput HDFS:")
        for label, path in paths.items():
            print(f"- {label}: {path}")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
