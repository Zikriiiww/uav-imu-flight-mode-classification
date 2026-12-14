#!/usr/bin/env python3
"""PySpark adaptation of label_uav_flight_quality_1s_combined.py.

Preserves the original IMU + ATT labeling rules and the 60-column main output.
The script reads decoded IMU and ATT CSV files from HDFS, inspects and cleans
records, performs Spark DataFrame analyses, creates the original 1-second
STABLE / NOT_STABLE labels, and writes Parquet/CSV outputs to HDFS.

Important:
- The ATT input must be a decoded ATT CSV. It may contain either:
  (a) prepared row-level columns: window_id, roll_err_deg, pitch_err_deg,
      is_steady_roll_cmd, is_steady_pitch_cmd, des_roll_rate_dps,
      des_pitch_rate_dps; or
  (b) raw DataFlash decoded columns: TimeUS, DesRoll, Roll, DesPitch, Pitch.
- Raw .BIN decoding remains an ingestion step. Decode it first, then upload
  the decoded ATT CSV to HDFS.
- Sensor-window metrics are retained for label generation and diagnostics.
  They are not standardized here and this script does not perform ML feature
  selection or Z-score normalization.
- pandas, numpy and pyarrow are required on the Spark Python environment for
  applyInPandas. Quantile/MAD calculations use Pandas to preserve the original
  script's exact median and interpolation semantics as closely as possible.

Example (adapt HDFS paths and Spark service/container names):
  spark-submit --master spark://spark-master:7077 \
    src/preprocessing/label_uav_flight_quality_1s_combined.py \
    --imu-input hdfs://namenode:9000/uav-imu/source/imu_full_all_instances.csv \
    --att-input hdfs://namenode:9000/uav-imu/source/att_decoded.csv \
    --output hdfs://namenode:9000/uav-imu/processed/phase2

Main output schema: exactly 60 columns for --expected-imus 3, matching the
original combined labeling script. Spark CSV output is a directory containing
part files; the Parquet output is also a directory.
"""
from __future__ import annotations

import argparse
import json
import math
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

GYRO_COLUMNS = ["gyr_x", "gyr_y", "gyr_z"]
ACCEL_COLUMNS = ["acc_x", "acc_y", "acc_z"]
SENSOR_COLUMNS = GYRO_COLUMNS + ACCEL_COLUMNS
GYRO_METRICS = [
    "rotation_path_deg",
    "gyro_rate_p95_dps",
    "gyro_delta_p95_dps2",
    "gyro_axis_change_p95_deg",
]
ALL_METRICS = GYRO_METRICS + ["accel_norm_std_ms2", "accel_norm_p95_ms2"]
PHASE_COLUMN = "critical_window"
PHASE_DESCRIPTIONS = {
    "PRE_TAKEOFF_10S": "PRE_TAKEOFF",
    "TAKEOFF_EVENT_WINDOW": "TAKEOFF",
    "AIRBORNE_WINDOW": "AIRBORNE",
    "POST_TOUCHDOWN_10S": "POST_TOUCHDOWN_CANDIDATE",
    "OUTSIDE_CRITICAL_WINDOWS": "OTHER_OR_UNMARKED",
}

# Exact column order from the original Pandas implementation.
MAIN_OUTPUT_COLUMNS = [
    "flight_id", "window_id", "window_start_s", "window_end_s", "phase",
    "phase_name", "phase_purity", "phase_is_pure", "raw_rows_in_window",
]
for _imu in range(3):
    MAIN_OUTPUT_COLUMNS.extend([
        f"imu{_imu}_sample_count",
        f"imu{_imu}_sensor_valid",
        f"imu{_imu}_anomaly_vote",
        f"imu{_imu}_metric_exceed_count",
        *[f"imu{_imu}_{metric}" for metric in ALL_METRICS],
    ])
MAIN_OUTPUT_COLUMNS.extend([
    "valid_imu_count", "bad_imu_votes",
    "att_sample_count", "att_steady_roll_samples", "att_steady_pitch_samples",
    "att_roll_err_med_deg", "att_roll_err_p95_deg",
    "att_pitch_err_med_deg", "att_pitch_err_p95_deg",
    "att_steady_roll_err_med_deg", "att_steady_roll_err_p95_deg",
    "att_steady_pitch_err_med_deg", "att_steady_pitch_err_p95_deg",
    "att_des_roll_rate_max_dps", "att_des_pitch_rate_max_dps",
    "excluded_reason", "imu_bad_flag", "att_bad_flag", "bad_source",
    "quality_label", "binary_label",
])
assert len(MAIN_OUTPUT_COLUMNS) == 60, f"Expected 60 columns, got {len(MAIN_OUTPUT_COLUMNS)}"

ATT_AGG_NUMERIC_COLUMNS = [
    "att_roll_err_med_deg", "att_roll_err_p95_deg",
    "att_pitch_err_med_deg", "att_pitch_err_p95_deg",
    "att_steady_roll_err_med_deg", "att_steady_roll_err_p95_deg",
    "att_steady_pitch_err_med_deg", "att_steady_pitch_err_p95_deg",
    "att_des_roll_rate_max_dps", "att_des_pitch_rate_max_dps",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu-input", "--imu-csv", dest="imu_input", required=True,
                        help="HDFS path to imu_full_all_instances.csv")
    parser.add_argument("--att-input", "--att-csv", dest="att_input", required=True,
                        help="HDFS path to decoded/prepared ATT CSV")
    parser.add_argument("--output", "--out-dir", dest="output", required=True,
                        help="HDFS output root directory")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--phase", action="append", dest="phase_list", default=None,
                        help="Critical-window value to label; repeat to select multiple phases")
    parser.add_argument("--phases", default=None,
                        help="Comma-separated critical_window values (alternative to --phase)")
    parser.add_argument("--mad-multiplier", type=float, default=1.0)
    parser.add_argument("--min-phase-windows", type=int, default=30)
    parser.add_argument("--min-samples-per-imu", type=int, default=30)
    parser.add_argument("--phase-purity", type=float, default=0.80)
    parser.add_argument("--min-gyro-rad-s-for-axis-angle", type=float, default=0.05)
    parser.add_argument("--expected-imus", type=int, default=3)
    parser.add_argument("--roll-err-threshold-deg", type=float, default=15.0)
    parser.add_argument("--pitch-err-threshold-deg", type=float, default=6.0)
    parser.add_argument("--max-des-roll-rate-dps", type=float, default=10.0)
    parser.add_argument("--max-des-pitch-rate-dps", type=float, default=5.0)
    parser.add_argument("--settle-seconds", type=float, default=1.5)
    parser.add_argument("--min-steady-samples", type=int, default=5)
    parser.add_argument("--partitions", type=int, default=4,
                        help="Partitions used before grouped Spark calculations")
    parser.add_argument("--keep-exact-duplicates", action="store_true",
                        help="Keep exact duplicate IMU rows; by default full-row duplicates are removed")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite output paths if they already exist")
    return parser.parse_args()


def finite_condition(column_name: str):
    c = F.col(column_name)
    return c.isNotNull() & (~F.isnan(c)) & (F.abs(c) < F.lit(float("inf")))


def sensor_metrics_schema() -> StructType:
    return StructType([
        StructField("flight_id", StringType(), False),
        StructField("window_id", LongType(), False),
        StructField("imu_instance", IntegerType(), False),
        StructField("sample_count", IntegerType(), False),
        *[StructField(metric, DoubleType(), True) for metric in ALL_METRICS],
        StructField("valid_interval_count", IntegerType(), False),
        StructField("sensor_valid", BooleanType(), False),
    ])


def calculate_sensor_window_metrics(
    pdf: pd.DataFrame,
    min_samples: int,
    min_gyro_rad_s_for_axis_angle: float,
) -> pd.DataFrame:
    """Equivalent of the original calculate_sensor_window_metrics()."""
    pdf = pdf.sort_values("timestamp_us")
    flight_id = str(pdf["flight_id"].iloc[0])
    window_id = int(pdf["window_id"].iloc[0])
    imu_instance = int(pdf["imu_instance"].iloc[0])
    result: dict[str, Any] = {
        "flight_id": flight_id,
        "window_id": window_id,
        "imu_instance": imu_instance,
        "sample_count": int(len(pdf)),
        **{metric: math.nan for metric in ALL_METRICS},
        "valid_interval_count": 0,
        "sensor_valid": False,
    }
    if len(pdf) < min_samples:
        return pd.DataFrame([result])

    gyro = pdf[GYRO_COLUMNS].to_numpy(dtype=float)
    accel = pdf[ACCEL_COLUMNS].to_numpy(dtype=float)
    timestamps = pdf["timestamp_us"].to_numpy(dtype=np.int64) / 1_000_000.0
    finite_gyro = np.isfinite(gyro).all(axis=1)
    finite_accel = np.isfinite(accel).all(axis=1)
    if int(finite_gyro.sum()) < min_samples:
        return pd.DataFrame([result])

    gyro = gyro[finite_gyro]
    gyro_times = timestamps[finite_gyro]
    gyro_norm = np.linalg.norm(gyro, axis=1)
    result["gyro_rate_p95_dps"] = float(np.quantile(gyro_norm, 0.95) * 180.0 / np.pi)

    dt = np.diff(gyro_times)
    valid_dt = (dt > 0) & (dt <= 0.10)
    if valid_dt.any():
        gyro_mid = 0.5 * (gyro[:-1][valid_dt] + gyro[1:][valid_dt])
        dt_valid = dt[valid_dt]
        delta_angle_vectors = gyro_mid * dt_valid[:, None]
        result["rotation_path_deg"] = float(
            np.linalg.norm(gyro_mid, axis=1).dot(dt_valid) * 180.0 / np.pi
        )
        # Keep the same net-rotation calculation as the original for parity,
        # although net_rotation_deg is not part of its 60-column output.
        _net_rotation_deg = float(np.linalg.norm(np.sum(delta_angle_vectors, axis=0)) * 180.0 / np.pi)
        result["valid_interval_count"] = int(valid_dt.sum())
        gyro_delta = np.diff(gyro, axis=0)[valid_dt] / dt_valid[:, None]
        result["gyro_delta_p95_dps2"] = float(
            np.quantile(np.linalg.norm(gyro_delta, axis=1), 0.95) * 180.0 / np.pi
        )
        g0, g1 = gyro[:-1][valid_dt], gyro[1:][valid_dt]
        n0, n1 = np.linalg.norm(g0, axis=1), np.linalg.norm(g1, axis=1)
        direction_valid = (n0 >= min_gyro_rad_s_for_axis_angle) & (n1 >= min_gyro_rad_s_for_axis_angle)
        if direction_valid.any():
            dot = np.sum(g0[direction_valid] * g1[direction_valid], axis=1)
            cosine = dot / (n0[direction_valid] * n1[direction_valid])
            angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
            result["gyro_axis_change_p95_deg"] = float(np.quantile(angles, 0.95))

    if finite_accel.any():
        accel_norm = np.linalg.norm(accel[finite_accel], axis=1)
        result["accel_norm_std_ms2"] = float(np.std(accel_norm, ddof=1)) if len(accel_norm) > 1 else 0.0
        result["accel_norm_p95_ms2"] = float(np.quantile(accel_norm, 0.95))

    result["sensor_valid"] = bool(
        result["valid_interval_count"] >= max(10, min_samples - 2)
        and np.isfinite([result[metric] for metric in GYRO_METRICS]).sum() >= 3
    )
    return pd.DataFrame([result])


def threshold_schema() -> StructType:
    return StructType([
        StructField("phase", StringType(), False),
        StructField("imu_instance", IntegerType(), False),
        StructField("metric", StringType(), False),
        StructField("n", LongType(), False),
        StructField("median", DoubleType(), True),
        StructField("mad", DoubleType(), True),
        StructField("robust_sigma", DoubleType(), True),
        StructField("threshold", DoubleType(), True),
        StructField("method", StringType(), False),
        StructField("enough_baseline", BooleanType(), False),
    ])


def calculate_thresholds_for_group(
    pdf: pd.DataFrame,
    mad_multiplier: float,
    min_phase_windows: int,
) -> pd.DataFrame:
    """Pandas-exact robust thresholds, grouped/distributed by Spark."""
    phase = str(pdf["phase"].iloc[0])
    imu = int(pdf["imu_instance"].iloc[0])
    rows: list[dict[str, Any]] = []
    for metric in GYRO_METRICS:
        values = pd.to_numeric(pdf[metric], errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        n = int(len(values))
        if n == 0:
            median = mad = robust_sigma = threshold = math.nan
            method = "no_data"
        else:
            median = float(values.median())
            mad = float((values - median).abs().median())
            robust_sigma = 1.4826 * mad
            if robust_sigma > 1e-12:
                threshold = median + mad_multiplier * robust_sigma
                method = "median_plus_scaled_MAD"
            else:
                threshold = max(float(values.quantile(0.995)), median + 1e-9)
                method = "q995_fallback_when_MAD_zero"
        rows.append({
            "phase": phase,
            "imu_instance": imu,
            "metric": metric,
            "n": n,
            "median": median,
            "mad": mad,
            "robust_sigma": robust_sigma,
            "threshold": threshold,
            "method": method,
            "enough_baseline": n >= min_phase_windows,
        })
    return pd.DataFrame(rows)


def att_window_schema() -> StructType:
    return StructType([
        StructField("window_id", LongType(), False),
        StructField("att_sample_count", LongType(), False),
        StructField("att_steady_roll_samples", LongType(), False),
        StructField("att_steady_pitch_samples", LongType(), False),
        *[StructField(column, DoubleType(), True) for column in ATT_AGG_NUMERIC_COLUMNS],
    ])


def _pandas_quantile(series: pd.Series, q: float) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.quantile(q)) if len(values) else math.nan


def _pandas_median(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.median()) if len(values) else math.nan


def _pandas_max(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.max()) if len(values) else math.nan


def aggregate_att_window(pdf: pd.DataFrame, min_steady_samples: int) -> pd.DataFrame:
    """Equivalent ATT aggregation with exact Pandas median/quantile semantics."""
    window_id = int(pdf["window_id"].iloc[0])
    roll_steady = pdf[pdf["is_steady_roll_cmd"].fillna(False).astype(bool)]
    pitch_steady = pdf[pdf["is_steady_pitch_cmd"].fillna(False).astype(bool)]
    row: dict[str, Any] = {
        "window_id": window_id,
        "att_sample_count": int(len(pdf)),
        "att_steady_roll_samples": int(len(roll_steady)),
        "att_steady_pitch_samples": int(len(pitch_steady)),
        "att_roll_err_med_deg": _pandas_median(pdf["roll_err_deg"]),
        "att_roll_err_p95_deg": _pandas_quantile(pdf["roll_err_deg"], 0.95),
        "att_pitch_err_med_deg": _pandas_median(pdf["pitch_err_deg"]),
        "att_pitch_err_p95_deg": _pandas_quantile(pdf["pitch_err_deg"], 0.95),
        "att_steady_roll_err_med_deg": (
            _pandas_median(roll_steady["roll_err_deg"]) if len(roll_steady) >= min_steady_samples else math.nan
        ),
        "att_steady_roll_err_p95_deg": (
            _pandas_quantile(roll_steady["roll_err_deg"], 0.95) if len(roll_steady) >= min_steady_samples else math.nan
        ),
        "att_steady_pitch_err_med_deg": (
            _pandas_median(pitch_steady["pitch_err_deg"]) if len(pitch_steady) >= min_steady_samples else math.nan
        ),
        "att_steady_pitch_err_p95_deg": (
            _pandas_quantile(pitch_steady["pitch_err_deg"], 0.95) if len(pitch_steady) >= min_steady_samples else math.nan
        ),
        "att_des_roll_rate_max_dps": _pandas_max(pdf["des_roll_rate_dps"]),
        "att_des_pitch_rate_max_dps": _pandas_max(pdf["des_pitch_rate_dps"]),
    }
    return pd.DataFrame([row])


def inspect_and_clean_imu(spark: SparkSession, path: str, expected_imus: int,
                          keep_exact_duplicates: bool) -> tuple[DataFrame, dict[str, int]]:
    raw0 = (spark.read.option("header", True).option("inferSchema", False)
            .option("mode", "PERMISSIVE").csv(path))
    required = ["timestamp_us", "imu_instance", *SENSOR_COLUMNS, PHASE_COLUMN]
    missing = sorted(set(required) - set(raw0.columns))
    if missing:
        raise ValueError(f"Kolom wajib IMU tidak ditemukan: {missing}")
    if "flight_id" not in raw0.columns:
        raw0 = raw0.withColumn("flight_id", F.lit("flight_01"))

    raw_count = raw0.count()
    print("\n===== INSPEKSI DATASET IMU =====")
    raw0.printSchema()
    print(f"Jumlah baris IMU sebelum cleaning: {raw_count}")

    numeric_columns = ["timestamp_us", "imu_instance", *SENSOR_COLUMNS]
    typed = raw0
    for column in numeric_columns:
        typed = typed.withColumn(column, F.col(column).cast("double"))
    typed = typed.withColumn("flight_id", F.col("flight_id").cast("string"))

    essential_valid = (
        F.col("flight_id").isNotNull()
        & finite_condition("timestamp_us")
        & finite_condition("imu_instance")
    )
    invalid_key_rows = typed.filter(~essential_valid).count()
    cleaned = (typed.filter(essential_valid)
               .withColumn("imu_instance", F.col("imu_instance").cast("int"))
               .withColumn("timestamp_us", F.col("timestamp_us").cast("long")))

    before_dedup = cleaned.count()
    duplicate_rows_removed = 0
    if not keep_exact_duplicates:
        deduplicated = cleaned.dropDuplicates()
        after_dedup = deduplicated.count()
        duplicate_rows_removed = before_dedup - after_dedup
        cleaned = deduplicated
    else:
        after_dedup = before_dedup

    imu_ids = sorted(int(row[0]) for row in cleaned.select("imu_instance").distinct().collect())
    expected_ids = list(range(expected_imus))
    if not set(expected_ids).issubset(set(imu_ids)):
        raise ValueError(f"IMU instance ditemukan {imu_ids}; membutuhkan ID {expected_ids}.")
    if after_dedup == 0:
        raise ValueError("Tidak ada baris IMU valid setelah cleaning.")

    # Sensor NaN/Inf/missing values are not dropped wholesale: the original
    # labeling method evaluates finite gyro and accelerometer samples separately.
    any_finite_sensor = None
    for column in SENSOR_COLUMNS:
        condition = finite_condition(column)
        any_finite_sensor = condition if any_finite_sensor is None else (any_finite_sensor | condition)
    invalid_sensor_rows = cleaned.filter(~any_finite_sensor).count()
    if invalid_sensor_rows == after_dedup:
        raise ValueError("Tidak ditemukan nilai sensor numerik yang valid pada seluruh data IMU.")

    stats = {
        "raw_rows": raw_count,
        "invalid_timestamp_or_imu_rows_removed": invalid_key_rows,
        "rows_before_exact_deduplication": before_dedup,
        "exact_duplicate_rows_removed": duplicate_rows_removed,
        "cleaned_rows": after_dedup,
        "rows_with_no_finite_sensor_value": invalid_sensor_rows,
    }
    print("Ringkasan cleaning IMU:", json.dumps(stats, indent=2))
    print("Schema IMU setelah konversi tipe dan cleaning:")
    cleaned.printSchema()
    print(f"Jumlah baris IMU setelah cleaning: {after_dedup}")
    return cleaned, stats


def build_att_windows(spark: SparkSession, att_path: str, start_us: int,
                      args: argparse.Namespace) -> DataFrame:
    att0 = (spark.read.option("header", True).option("inferSchema", False)
            .option("mode", "PERMISSIVE").csv(att_path))
    prepared = {
        "window_id", "roll_err_deg", "pitch_err_deg",
        "is_steady_roll_cmd", "is_steady_pitch_cmd",
        "des_roll_rate_dps", "des_pitch_rate_dps",
    }
    if prepared.issubset(set(att0.columns)):
        print("ATT terdeteksi sebagai data decoded/prepared per sampel.")
        att = att0
        for column in ["window_id", "roll_err_deg", "pitch_err_deg",
                       "des_roll_rate_dps", "des_pitch_rate_dps"]:
            att = att.withColumn(column, F.col(column).cast("double"))
        for column in ["is_steady_roll_cmd", "is_steady_pitch_cmd"]:
            att = att.withColumn(column, F.col(column).cast("boolean"))
        att = att.filter(finite_condition("window_id"))
        att = att.withColumn("window_id", F.col("window_id").cast("long"))
    else:
        required = ["TimeUS", "DesRoll", "Roll", "DesPitch", "Pitch"]
        missing = sorted(set(required) - set(att0.columns))
        if missing:
            raise ValueError(
                "ATT harus berupa data prepared atau memiliki kolom raw "
                f"{required}; kolom tidak ditemukan: {missing}"
            )
        print("ATT terdeteksi sebagai raw decoded DataFlash; menghitung error dan steady command di Spark.")
        att = att0
        for column in required:
            att = att.withColumn(column, F.col(column).cast("double"))
        att = att.filter(finite_condition("TimeUS"))
        att = att.withColumn("timestamp_us", F.col("TimeUS").cast("long"))
        att = att.withColumn(
            "elapsed_seconds",
            (F.col("timestamp_us") - F.lit(start_us)) / F.lit(1_000_000.0),
        )
        att = att.withColumn(
            "window_id",
            F.floor(F.col("elapsed_seconds") / F.lit(args.window_seconds)).cast("long"),
        )
        att = (att.withColumn("desroll_deg", F.col("DesRoll") / 100.0)
               .withColumn("roll_deg", F.col("Roll") / 100.0)
               .withColumn("despitch_deg", F.col("DesPitch") / 100.0)
               .withColumn("pitch_deg", F.col("Pitch") / 100.0))
        time_window = Window.orderBy("timestamp_us")
        att = att.withColumn("dt", F.col("elapsed_seconds") - F.lag("elapsed_seconds").over(time_window))
        att = (att.withColumn(
                    "des_roll_rate_dps",
                    F.when((F.col("dt") > 0) & (F.col("dt") <= 0.5),
                           F.abs((F.col("desroll_deg") - F.lag("desroll_deg").over(time_window)) / F.col("dt"))),
                )
                .withColumn(
                    "des_pitch_rate_dps",
                    F.when((F.col("dt") > 0) & (F.col("dt") <= 0.5),
                           F.abs((F.col("despitch_deg") - F.lag("despitch_deg").over(time_window)) / F.col("dt"))),
                )
                .withColumn("roll_err_deg", F.abs(F.col("desroll_deg") - F.col("roll_deg")))
                .withColumn("pitch_err_deg", F.abs(F.col("despitch_deg") - F.col("pitch_deg"))))
        settle_us = int(args.settle_seconds * 1_000_000)
        settle_window = Window.orderBy("timestamp_us").rangeBetween(-settle_us, 0)
        att = (att.withColumn(
                    "roll_transient_recent",
                    F.max(F.when(F.col("des_roll_rate_dps") > args.max_des_roll_rate_dps, 1).otherwise(0)).over(settle_window),
                )
                .withColumn(
                    "pitch_transient_recent",
                    F.max(F.when(F.col("des_pitch_rate_dps") > args.max_des_pitch_rate_dps, 1).otherwise(0)).over(settle_window),
                )
                .withColumn(
                    "is_steady_roll_cmd",
                    F.col("des_roll_rate_dps").isNotNull()
                    & (F.col("des_roll_rate_dps") <= args.max_des_roll_rate_dps)
                    & (F.col("roll_transient_recent") == 0),
                )
                .withColumn(
                    "is_steady_pitch_cmd",
                    F.col("des_pitch_rate_dps").isNotNull()
                    & (F.col("des_pitch_rate_dps") <= args.max_des_pitch_rate_dps)
                    & (F.col("pitch_transient_recent") == 0),
                ))

    # Spark handles grouping/distribution; Pandas calculates exact medians and
    # linear-interpolated 95th percentiles to mirror the original script.
    return (att.select("window_id", "roll_err_deg", "pitch_err_deg",
                       "is_steady_roll_cmd", "is_steady_pitch_cmd",
                       "des_roll_rate_dps", "des_pitch_rate_dps")
            .repartition(args.partitions, "window_id")
            .groupBy("window_id")
            .applyInPandas(
                partial(aggregate_att_window, min_steady_samples=args.min_steady_samples),
                schema=att_window_schema(),
            ))


def output_paths(root: str) -> dict[str, str]:
    root = root.rstrip("/")
    return {
        "cleaned_imu_parquet": f"{root}/imu_cleaned_parquet",
        "labelled_parquet": f"{root}/imu_flight_quality_1s_combined_parquet",
        "labelled_csv": f"{root}/imu_flight_quality_1s_combined_csv",
        "excluded_parquet": f"{root}/imu_flight_quality_1s_combined_excluded_windows_parquet",
        "excluded_csv": f"{root}/imu_flight_quality_1s_combined_excluded_windows_csv",
        "thresholds_csv": f"{root}/imu_flight_quality_1s_combined_thresholds_csv",
        "summary_json": f"{root}/imu_flight_quality_1s_combined_summary_json",
    }


def main() -> int:
    args = parse_args()
    if args.window_seconds <= 0:
        raise ValueError("--window-seconds harus lebih besar dari 0.")
    if args.expected_imus != 3:
        raise ValueError(
            "Struktur output dipertahankan tepat 60 kolom untuk tiga IMU. "
            "Gunakan --expected-imus 3 agar sesuai dengan dataset referensi."
        )
    if args.partitions < 1:
        raise ValueError("--partitions minimal 1.")

    phases_to_evaluate = args.phase_list or (
        [value.strip() for value in args.phases.split(",") if value.strip()]
        if args.phases else ["AIRBORNE_WINDOW"]
    )
    spark = (SparkSession.builder.appName("UAV-IMU-ATT-Combined-Phase2-Preprocessing")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    paths = output_paths(args.output)
    write_mode = "overwrite" if args.overwrite else "errorifexists"

    try:
        # 1. Load, inspect, and clean the IMU data from HDFS.
        raw, cleaning_stats = inspect_and_clean_imu(
            spark, args.imu_input, args.expected_imus, args.keep_exact_duplicates
        )

        # Original behavior: the time origin is the minimum timestamp across
        # the complete input, not a per-flight origin.
        start_us = raw.agg(F.min("timestamp_us").alias("start_us")).first()["start_us"]
        if start_us is None:
            raise ValueError("Tidak dapat menentukan timestamp awal IMU.")
        raw = raw.withColumn(
            "elapsed_seconds",
            (F.col("timestamp_us") - F.lit(int(start_us))) / F.lit(1_000_000.0),
        )
        raw = raw.withColumn(
            "window_id",
            F.floor(F.col("elapsed_seconds") / F.lit(args.window_seconds)).cast("long"),
        )
        raw = raw.withColumn(
            "phase",
            F.coalesce(F.col(PHASE_COLUMN).cast("string"), F.lit("UNKNOWN")),
        )

        # 2. Required Spark DataFrame analyses on cleaned IMU records.
        print("\n===== ANALISIS SPARK DATA IMU =====")
        print("Analisis 1 - distribusi jumlah record per IMU")
        raw.groupBy("imu_instance").count().orderBy("imu_instance").show(20, False)
        print("Analisis 2 - distribusi fase penerbangan")
        raw.groupBy("critical_window").count().orderBy(F.desc("count")).show(30, False)
        print("Analisis 3 - statistik sensor per IMU")
        raw.groupBy("imu_instance").agg(
            *[F.avg(column).alias(f"mean_{column}") for column in SENSOR_COLUMNS],
            *[F.stddev(column).alias(f"std_{column}") for column in SENSOR_COLUMNS],
        ).orderBy("imu_instance").show(20, False)

        # Persist the cleaned/time-transformed raw IMU for HDFS evidence/reuse.
        (raw.write.mode(write_mode).parquet(paths["cleaned_imu_parquet"]))

        # 3. Dominant phase and phase purity, following original grouping logic.
        phase_counts = (raw.groupBy("flight_id", "window_id", "phase")
                        .agg(F.count("*").alias("phase_rows")))
        phase_order = Window.partitionBy("flight_id", "window_id").orderBy(
            F.desc("phase_rows"), F.asc("phase")
        )
        dominant = (phase_counts.withColumn("phase_rank", F.row_number().over(phase_order))
                    .filter(F.col("phase_rank") == 1)
                    .select("flight_id", "window_id", "phase", "phase_rows"))
        totals = raw.groupBy("flight_id", "window_id").agg(
            F.count("*").alias("raw_rows_in_window")
        )
        phase_map = F.create_map(*[
            item for pair in PHASE_DESCRIPTIONS.items()
            for item in (F.lit(pair[0]), F.lit(pair[1]))
        ])
        phase_meta = (dominant.join(totals, ["flight_id", "window_id"], "inner")
                      .withColumn("window_start_s", F.col("window_id") * F.lit(args.window_seconds))
                      .withColumn("window_end_s", (F.col("window_id") + 1) * F.lit(args.window_seconds))
                      .withColumn("phase_purity", F.col("phase_rows") / F.col("raw_rows_in_window"))
                      .withColumn("phase_is_pure", F.col("phase_purity") >= F.lit(args.phase_purity))
                      .withColumn("phase_name", F.coalesce(F.element_at(phase_map, F.col("phase")), F.col("phase")))
                      .select("flight_id", "window_id", "window_start_s", "window_end_s",
                              "phase", "phase_name", "phase_purity", "phase_is_pure",
                              "raw_rows_in_window"))

        # 4. Calculate the original per-window/per-IMU metrics. For pure windows,
        # only rows matching the dominant phase are included; impure windows use
        # all rows, just like build_one_second_sensor_table() in the original.
        metric_source = (raw.join(
            phase_meta.select(
                "flight_id", "window_id",
                F.col("phase").alias("dominant_phase"),
                "phase_is_pure",
            ),
            ["flight_id", "window_id"], "inner"
        ).filter((~F.col("phase_is_pure")) | (F.col("phase") == F.col("dominant_phase"))))
        metric_input = metric_source.select(
            "flight_id", "window_id", "imu_instance", "timestamp_us", *GYRO_COLUMNS, *ACCEL_COLUMNS
        ).repartition(args.partitions, "flight_id", "window_id", "imu_instance")
        metrics = (metric_input.groupBy("flight_id", "window_id", "imu_instance")
                   .applyInPandas(
                       partial(
                           calculate_sensor_window_metrics,
                           min_samples=args.min_samples_per_imu,
                           min_gyro_rad_s_for_axis_angle=args.min_gyro_rad_s_for_axis_angle,
                       ),
                       schema=sensor_metrics_schema(),
                   ))
        metrics = metrics.join(
            phase_meta.select("flight_id", "window_id", "phase"),
            ["flight_id", "window_id"], "left"
        )

        # 5. Fit phase/IMU-specific robust thresholds using Spark group execution
        # and exact Pandas statistics to preserve the source implementation.
        valid_metrics = metrics.filter(
            (F.col("sensor_valid") == F.lit(True))
            & F.col("phase").isin(phases_to_evaluate)
        )
        calculated_thresholds = (valid_metrics.select("phase", "imu_instance", *GYRO_METRICS)
                           .repartition(args.partitions, "phase", "imu_instance")
                           .groupBy("phase", "imu_instance")
                           .applyInPandas(
                               partial(
                                   calculate_thresholds_for_group,
                                   mad_multiplier=args.mad_multiplier,
                                   min_phase_windows=args.min_phase_windows,
                               ),
                               schema=threshold_schema(),
                           ))
        # The original Pandas implementation writes a threshold row for every
        # selected phase x expected IMU x gyro metric, even when no baseline
        # values exist. Build that full grid so the diagnostic CSV stays compatible.
        phase_imu_grid = spark.createDataFrame(
            [(phase, imu_id) for phase in phases_to_evaluate for imu_id in range(args.expected_imus)],
            ["phase", "imu_instance"],
        )
        metric_grid = spark.createDataFrame([(metric,) for metric in GYRO_METRICS], ["metric"])
        threshold_grid = phase_imu_grid.crossJoin(metric_grid)
        thresholds_long = (threshold_grid.join(
            calculated_thresholds, ["phase", "imu_instance", "metric"], "left"
        ).withColumn("n", F.coalesce(F.col("n"), F.lit(0).cast("long")))
         .withColumn("method", F.coalesce(F.col("method"), F.lit("no_data")))
         .withColumn("enough_baseline", F.coalesce(F.col("enough_baseline"), F.lit(False)))
         .select("phase", "imu_instance", "metric", "n", "median", "mad",
                 "robust_sigma", "threshold", "method", "enough_baseline"))
        thresholds_wide_aggs = []
        for metric in GYRO_METRICS:
            thresholds_wide_aggs.extend([
                F.max(F.when(F.col("metric") == metric, F.col("threshold"))).alias(f"threshold_{metric}"),
                F.max(F.when(F.col("metric") == metric, F.col("enough_baseline").cast("int")).otherwise(0)).alias(f"enough_{metric}"),
            ])
        thresholds_wide = thresholds_long.groupBy("phase", "imu_instance").agg(*thresholds_wide_aggs)
        metrics = metrics.join(thresholds_wide, ["phase", "imu_instance"], "left")

        available_expressions = []
        exceed_expressions = []
        for metric in GYRO_METRICS:
            enough = (F.coalesce(F.col(f"enough_{metric}"), F.lit(0)) == 1) & finite_condition(metric)
            available_expressions.append(F.when(enough, 1).otherwise(0))
            exceed_expressions.append(F.when(
                enough & (F.col(metric) > F.col(f"threshold_{metric}")), 1
            ).otherwise(0))
        metrics = (metrics
                   .withColumn("available_metric_count", sum(available_expressions))
                   .withColumn("metric_exceed_count", sum(exceed_expressions))
                   .withColumn("thresholds_available", F.col("available_metric_count") >= 2)
                   .withColumn("imu_anomaly_vote", F.col("thresholds_available") & (F.col("metric_exceed_count") >= 2)))

        # 6. Build IMU per-window diagnostics and wide output columns exactly as
        # the original result record did for IMU IDs 0, 1 and 2.
        imu_aggregate = metrics.groupBy("flight_id", "window_id").agg(
            F.sum(F.when(F.col("sensor_valid"), 1).otherwise(0)).alias("valid_imu_count"),
            F.sum(F.when(F.col("thresholds_available"), 1).otherwise(0)).alias("imu_threshold_count"),
            F.sum(F.when(F.col("thresholds_available") & F.col("imu_anomaly_vote"), 1).otherwise(0)).alias("bad_imu_votes"),
        )
        wide_expressions = []
        per_imu_columns = ["sample_count", "sensor_valid", "imu_anomaly_vote", "metric_exceed_count", *ALL_METRICS]
        for imu_id in range(args.expected_imus):
            for source_column in per_imu_columns:
                target_column = "anomaly_vote" if source_column == "imu_anomaly_vote" else source_column
                if source_column == "imu_anomaly_vote":
                    # Original output uses NaN when that IMU has no usable
                    # threshold; do not turn that missing vote into False.
                    source_value = F.when(F.col("thresholds_available"), F.col(source_column))
                    value = F.when(F.col("imu_instance") == imu_id, source_value.cast("int"))
                    expression = F.max(value).cast("boolean")
                else:
                    value = F.when(F.col("imu_instance") == imu_id, F.col(source_column))
                    if source_column == "sensor_valid":
                        expression = F.max(value.cast("int")).cast("boolean")
                    else:
                        expression = F.max(value)
                wide_expressions.append(expression.alias(f"imu{imu_id}_{target_column}"))
        metrics_wide = metrics.groupBy("flight_id", "window_id").agg(*wide_expressions)

        # 7. Read/prepare ATT, then aggregate the same diagnostics as the original.
        att_windows = build_att_windows(spark, args.att_input, int(start_us), args)

        # 8. Combine phase, IMU and ATT exactly using the original exclusion and
        # OR-label rules. ATT aligns by window_id, as in the original script.
        labelled_all = (phase_meta.join(imu_aggregate, ["flight_id", "window_id"], "left")
                        .join(metrics_wide, ["flight_id", "window_id"], "left")
                        .join(att_windows, "window_id", "left"))
        fill_values: dict[str, Any] = {
            "valid_imu_count": 0, "imu_threshold_count": 0, "bad_imu_votes": 0,
            "att_sample_count": 0, "att_steady_roll_samples": 0,
            "att_steady_pitch_samples": 0,
        }
        for imu_id in range(args.expected_imus):
            fill_values[f"imu{imu_id}_sample_count"] = 0
            fill_values[f"imu{imu_id}_sensor_valid"] = False
            fill_values[f"imu{imu_id}_metric_exceed_count"] = 0
        for column, default_value in fill_values.items():
            labelled_all = labelled_all.withColumn(
                column, F.coalesce(F.col(column), F.lit(default_value))
            )

        exclusion_reason = (
            F.when(~F.col("phase_is_pure"), F.lit("PHASE_TRANSITION_WINDOW"))
             .when(~F.col("phase").isin(phases_to_evaluate), F.lit("PHASE_NOT_SELECTED"))
             .when(F.col("valid_imu_count") < args.expected_imus, F.lit("MISSING_OR_INVALID_IMU"))
             .when(F.col("imu_threshold_count") < args.expected_imus, F.lit("INSUFFICIENT_PHASE_BASELINE"))
             .otherwise(F.lit(""))
        )
        labelled_all = labelled_all.withColumn("excluded_reason", exclusion_reason)
        roll_bad = F.coalesce(F.col("att_steady_roll_err_med_deg") > args.roll_err_threshold_deg, F.lit(False))
        pitch_bad = F.coalesce(F.col("att_steady_pitch_err_med_deg") > args.pitch_err_threshold_deg, F.lit(False))
        labelled_all = (labelled_all
                        .withColumn("imu_bad_flag", F.when(F.col("excluded_reason") != "", F.lit(None).cast("boolean"))
                                    .otherwise(F.col("bad_imu_votes") >= 1))
                        .withColumn("att_bad_flag", F.when(F.col("excluded_reason") != "", F.lit(None).cast("boolean"))
                                    .otherwise(roll_bad | pitch_bad)))
        labelled_all = (labelled_all
                        .withColumn("quality_label", F.when(F.col("excluded_reason") != "", F.lit(None).cast("string"))
                                    .when(F.col("imu_bad_flag") | F.col("att_bad_flag"), F.lit("NOT_STABLE"))
                                    .otherwise(F.lit("STABLE")))
                        .withColumn("binary_label", F.when(F.col("quality_label") == "NOT_STABLE", F.lit(1))
                                    .when(F.col("quality_label") == "STABLE", F.lit(0)).otherwise(F.lit(None).cast("int")))
                        .withColumn("bad_source", F.when(F.col("quality_label").isNull(), F.lit(None).cast("string"))
                                    .when(F.col("imu_bad_flag") & F.col("att_bad_flag"), F.lit("BOTH_IMU_AND_ATT"))
                                    .when(F.col("imu_bad_flag"), F.lit("IMU_ONLY"))
                                    .when(F.col("att_bad_flag"), F.lit("ATT_ONLY"))
                                    .otherwise(F.lit("NONE"))))

        # ATT summary columns remain present even when there is no matching ATT window.
        for column in ATT_AGG_NUMERIC_COLUMNS:
            if column not in labelled_all.columns:
                labelled_all = labelled_all.withColumn(column, F.lit(None).cast("double"))
        for column in ["att_roll_err_med_deg", "att_roll_err_p95_deg", "att_pitch_err_med_deg",
                       "att_pitch_err_p95_deg", "att_steady_roll_err_med_deg",
                       "att_steady_roll_err_p95_deg", "att_steady_pitch_err_med_deg",
                       "att_steady_pitch_err_p95_deg", "att_des_roll_rate_max_dps",
                       "att_des_pitch_rate_max_dps"]:
            labelled_all = labelled_all.withColumn(column, F.col(column).cast("double"))

        # Ensure main labelled/excluded datasets have precisely the original
        # 60-column names and ordering. Hidden Spark-only helper columns do not leak.
        labelled_all = labelled_all.select(*MAIN_OUTPUT_COLUMNS).orderBy("flight_id", "window_id")
        labelled = labelled_all.filter(F.col("excluded_reason") == "")
        excluded = labelled_all.filter(F.col("excluded_reason") != "")
        print("\n===== VALIDASI SKEMA OUTPUT =====")
        print(f"Jumlah kolom output utama: {len(labelled_all.columns)} (target: 60)")
        labelled_all.printSchema()
        if len(labelled_all.columns) != 60:
            raise AssertionError(f"Skema output harus 60 kolom, ditemukan {len(labelled_all.columns)}")

        # 9. Additional required Spark analyses on the combined/labelled dataset.
        print("\n===== ANALISIS SPARK DATASET GABUNGAN IMU + ATT =====")
        print("Analisis 1 - distribusi label STABLE / NOT_STABLE")
        labelled.groupBy("quality_label").count().orderBy(F.desc("count")).show(10, False)
        print("Analisis 2 - distribusi label berdasarkan fase")
        labelled.groupBy("phase", "quality_label").count().orderBy("phase", "quality_label").show(30, False)
        print("Analisis 3 - statistik sensor dan ATT berdasarkan label")
        labelled.groupBy("quality_label").agg(
            F.count("*").alias("windows"),
            F.avg("raw_rows_in_window").alias("avg_raw_rows"),
            F.avg("valid_imu_count").alias("avg_valid_imus"),
            F.avg("att_steady_roll_err_med_deg").alias("avg_steady_roll_error_deg"),
            F.avg("att_steady_pitch_err_med_deg").alias("avg_steady_pitch_error_deg"),
        ).orderBy("quality_label").show(20, False)

        # 10. Persist the 60-column main output and diagnostics to HDFS.
        thresholds = thresholds_long.orderBy("phase", "imu_instance", "metric")
        labelled.write.mode(write_mode).parquet(paths["labelled_parquet"])
        labelled.write.mode(write_mode).option("header", True).csv(paths["labelled_csv"])
        excluded.write.mode(write_mode).parquet(paths["excluded_parquet"])
        excluded.write.mode(write_mode).option("header", True).csv(paths["excluded_csv"])
        thresholds.write.mode(write_mode).option("header", True).csv(paths["thresholds_csv"])

        label_counts = {
            row["quality_label"]: int(row["count"])
            for row in labelled.groupBy("quality_label").count().collect()
        }
        bad_source_counts = {
            row["bad_source"]: int(row["count"])
            for row in labelled.groupBy("bad_source").count().collect()
        }
        exclusion_counts = {
            row["excluded_reason"]: int(row["count"])
            for row in excluded.groupBy("excluded_reason").count().collect()
        }
        summary = {
            "imu_input": args.imu_input,
            "att_input": args.att_input,
            "output": args.output,
            "parameters": {
                "window_seconds": args.window_seconds,
                "mad_multiplier": args.mad_multiplier,
                "roll_err_threshold_deg": args.roll_err_threshold_deg,
                "pitch_err_threshold_deg": args.pitch_err_threshold_deg,
                "max_des_roll_rate_dps": args.max_des_roll_rate_dps,
                "max_des_pitch_rate_dps": args.max_des_pitch_rate_dps,
                "settle_seconds": args.settle_seconds,
                "min_steady_samples": args.min_steady_samples,
                "phases_evaluated": phases_to_evaluate,
                "phase_purity": args.phase_purity,
                "min_phase_windows": args.min_phase_windows,
                "min_samples_per_imu": args.min_samples_per_imu,
                "exact_duplicate_policy": "keep" if args.keep_exact_duplicates else "remove_full_row_duplicates",
            },
            "cleaning": cleaning_stats,
            "counts": {
                "all_windows": labelled_all.count(),
                "labelled_windows": labelled.count(),
                "excluded_windows": excluded.count(),
                "quality_label": label_counts,
                "bad_source": bad_source_counts,
                "excluded_reason": exclusion_counts,
            },
            "output_columns": len(MAIN_OUTPUT_COLUMNS),
        }
        summary_df = spark.createDataFrame([(json.dumps(summary, ensure_ascii=False),)], ["value"])
        summary_df.write.mode(write_mode).text(paths["summary_json"])

        print("\n===== RINGKASAN OUTPUT =====")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("\nOutput HDFS:")
        for name, path in paths.items():
            print(f"- {name}: {path}")
        print("\nCatatan: CSV dan JSON Spark berupa direktori berisi part files, bukan satu file tunggal.")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
