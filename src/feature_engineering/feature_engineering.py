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
    BooleanType, DoubleType, IntegerType, LongType, StringType,
    StructField, StructType,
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
ATT_AGG_NUMERIC_COLUMNS = [
    "att_roll_err_med_deg", "att_roll_err_p95_deg",
    "att_pitch_err_med_deg", "att_pitch_err_p95_deg",
    "att_steady_roll_err_med_deg", "att_steady_roll_err_p95_deg",
    "att_steady_pitch_err_med_deg", "att_steady_pitch_err_p95_deg",
    "att_des_roll_rate_max_dps", "att_des_pitch_rate_max_dps",
]

MAIN_OUTPUT_COLUMNS = [
    "flight_id", "window_id", "window_start_s", "window_end_s", "phase",
    "phase_name", "phase_purity", "phase_is_pure", "raw_rows_in_window",
]
for _imu in range(3):
    MAIN_OUTPUT_COLUMNS.extend([
        f"imu{_imu}_sample_count", f"imu{_imu}_sensor_valid",
        f"imu{_imu}_anomaly_vote", f"imu{_imu}_metric_exceed_count",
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
assert len(MAIN_OUTPUT_COLUMNS) == 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu-input", required=True, help="Cleaned IMU Parquet directory")
    parser.add_argument("--att-input", required=True, help="Cleaned ATT Parquet directory")
    parser.add_argument("--output", required=True, help="HDFS output root")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--phase", action="append", dest="phase_list", default=None)
    parser.add_argument("--phases", default=None, help="Comma-separated critical_window values")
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
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def finite_condition(column_name: str):
    value = F.col(column_name)
    return value.isNotNull() & (~F.isnan(value)) & (F.abs(value) < F.lit(float("inf")))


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
    """Calculate the original per-window/per-IMU six sensor metrics."""
    pdf = pdf.sort_values("timestamp_us")
    result: dict[str, Any] = {
        "flight_id": str(pdf["flight_id"].iloc[0]),
        "window_id": int(pdf["window_id"].iloc[0]),
        "imu_instance": int(pdf["imu_instance"].iloc[0]),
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
        result["rotation_path_deg"] = float(
            np.linalg.norm(gyro_mid, axis=1).dot(dt_valid) * 180.0 / np.pi
        )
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
    """Keep original median + scaled MAD and q99.5 fallback behaviour."""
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
            "phase": phase, "imu_instance": imu, "metric": metric, "n": n,
            "median": median, "mad": mad, "robust_sigma": robust_sigma,
            "threshold": threshold, "method": method,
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


def _pandas_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def _pandas_quantile(series: pd.Series, q: float) -> float:
    values = _pandas_numeric(series)
    return float(values.quantile(q)) if len(values) else math.nan


def _pandas_median(series: pd.Series) -> float:
    values = _pandas_numeric(series)
    return float(values.median()) if len(values) else math.nan


def _pandas_max(series: pd.Series) -> float:
    values = _pandas_numeric(series)
    return float(values.max()) if len(values) else math.nan


def aggregate_att_window(pdf: pd.DataFrame, min_steady_samples: int) -> pd.DataFrame:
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
        "att_steady_roll_err_med_deg": _pandas_median(roll_steady["roll_err_deg"]) if len(roll_steady) >= min_steady_samples else math.nan,
        "att_steady_roll_err_p95_deg": _pandas_quantile(roll_steady["roll_err_deg"], 0.95) if len(roll_steady) >= min_steady_samples else math.nan,
        "att_steady_pitch_err_med_deg": _pandas_median(pitch_steady["pitch_err_deg"]) if len(pitch_steady) >= min_steady_samples else math.nan,
        "att_steady_pitch_err_p95_deg": _pandas_quantile(pitch_steady["pitch_err_deg"], 0.95) if len(pitch_steady) >= min_steady_samples else math.nan,
        "att_des_roll_rate_max_dps": _pandas_max(pdf["des_roll_rate_dps"]),
        "att_des_pitch_rate_max_dps": _pandas_max(pdf["des_pitch_rate_dps"]),
    }
    return pd.DataFrame([row])


def normalize_boolean(df: DataFrame, name: str) -> DataFrame:
    normalized = F.lower(F.trim(F.col(name).cast("string")))
    value = (
        F.when(normalized.isin("true", "1", "t", "yes"), F.lit(True))
        .when(normalized.isin("false", "0", "f", "no"), F.lit(False))
        .otherwise(F.lit(None).cast("boolean"))
    )
    return df.withColumn(name, value)


def build_att_windows(spark: SparkSession, att_path: str, args: argparse.Namespace) -> DataFrame:
    """Read preprocessed ATT Parquet, derive row metrics when raw ATT was supplied."""
    att = spark.read.parquet(att_path)
    prepared = {
        "window_id", "roll_err_deg", "pitch_err_deg",
        "is_steady_roll_cmd", "is_steady_pitch_cmd",
        "des_roll_rate_dps", "des_pitch_rate_dps",
    }
    if prepared.issubset(set(att.columns)):
        for name in ["window_id", "roll_err_deg", "pitch_err_deg", "des_roll_rate_dps", "des_pitch_rate_dps"]:
            att = att.withColumn(name, F.col(name).cast("double"))
        att = normalize_boolean(att, "is_steady_roll_cmd")
        att = normalize_boolean(att, "is_steady_pitch_cmd")
        att = att.filter(finite_condition("window_id"))
        att = att.withColumn("window_id", F.col("window_id").cast("long"))
        print("ATT: menggunakan kolom row-level prepared yang sudah tersedia.")
    else:
        raw_required = {"window_id", "timestamp_us", "elapsed_seconds", "DesRoll", "Roll", "DesPitch", "Pitch"}
        missing = sorted(raw_required - set(att.columns))
        if missing:
            raise ValueError(
                "ATT Parquet tidak memiliki kolom prepared maupun kolom raw hasil preprocessing: "
                f"{missing}"
            )
        for name in ["timestamp_us", "elapsed_seconds", "DesRoll", "Roll", "DesPitch", "Pitch", "window_id"]:
            att = att.withColumn(name, F.col(name).cast("double"))
        att = att.filter(finite_condition("window_id") & finite_condition("timestamp_us"))
        att = att.withColumn("window_id", F.col("window_id").cast("long"))
        att = (
            att.withColumn("desroll_deg", F.col("DesRoll") / 100.0)
            .withColumn("roll_deg", F.col("Roll") / 100.0)
            .withColumn("despitch_deg", F.col("DesPitch") / 100.0)
            .withColumn("pitch_deg", F.col("Pitch") / 100.0)
        )
        time_order = Window.orderBy("timestamp_us")
        att = att.withColumn("dt", F.col("elapsed_seconds") - F.lag("elapsed_seconds").over(time_order))
        att = (
            att.withColumn(
                "des_roll_rate_dps",
                F.when((F.col("dt") > 0) & (F.col("dt") <= 0.5),
                       F.abs((F.col("desroll_deg") - F.lag("desroll_deg").over(time_order)) / F.col("dt"))),
            )
            .withColumn(
                "des_pitch_rate_dps",
                F.when((F.col("dt") > 0) & (F.col("dt") <= 0.5),
                       F.abs((F.col("despitch_deg") - F.lag("despitch_deg").over(time_order)) / F.col("dt"))),
            )
            .withColumn("roll_err_deg", F.abs(F.col("desroll_deg") - F.col("roll_deg")))
            .withColumn("pitch_err_deg", F.abs(F.col("despitch_deg") - F.col("pitch_deg")))
        )
        settle_us = int(args.settle_seconds * 1_000_000)
        settle_window = Window.orderBy("timestamp_us").rangeBetween(-settle_us, 0)
        att = (
            att.withColumn(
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
            )
        )

    return (
        att.select(
            "window_id", "roll_err_deg", "pitch_err_deg",
            "is_steady_roll_cmd", "is_steady_pitch_cmd",
            "des_roll_rate_dps", "des_pitch_rate_dps",
        )
        .repartition(args.partitions, "window_id")
        .groupBy("window_id")
        .applyInPandas(
            partial(aggregate_att_window, min_steady_samples=args.min_steady_samples),
            schema=att_window_schema(),
        )
    )


def make_output_paths(root: str) -> dict[str, str]:
    root = root.rstrip("/")
    return {
        "labelled_parquet": f"{root}/labelled_parquet",
        "labelled_csv": f"{root}/labelled_csv",
        "excluded_parquet": f"{root}/excluded_windows_parquet",
        "excluded_csv": f"{root}/excluded_windows_csv",
        "thresholds_csv": f"{root}/thresholds_csv",
        "summary_json": f"{root}/feature_engineering_summary_json",
    }


def run_feature_engineering(spark: SparkSession, args: argparse.Namespace) -> dict[str, Any]:
    phases = args.phase_list or (
        [value.strip() for value in args.phases.split(",") if value.strip()]
        if args.phases else ["AIRBORNE_WINDOW"]
    )
    paths = make_output_paths(args.output)
    write_mode = "overwrite" if args.overwrite else "errorifexists"

    raw = spark.read.parquet(args.imu_input)
    required = [
        "flight_id", "window_id", "timestamp_us", PHASE_COLUMN,
        *SENSOR_COLUMNS, "phase",
    ]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada IMU Parquet: {missing}")
    raw = raw.withColumn("phase", F.coalesce(F.col(PHASE_COLUMN).cast("string"), F.lit("UNKNOWN")))
    print("\n========== FEATURE ENGINEERING: INPUT IMU ==========")
    raw.printSchema()
    print(f"Jumlah baris IMU: {raw.count():,}")

    # 1. Dominant phase and purity for each 1-second window.
    phase_counts = (
        raw.groupBy("flight_id", "window_id", "phase")
        .agg(F.count("*").alias("phase_rows"))
    )
    phase_order = Window.partitionBy("flight_id", "window_id").orderBy(
        F.desc("phase_rows"), F.asc("phase")
    )
    dominant = (
        phase_counts.withColumn("phase_rank", F.row_number().over(phase_order))
        .filter(F.col("phase_rank") == 1)
        .select("flight_id", "window_id", "phase", "phase_rows")
    )
    totals = raw.groupBy("flight_id", "window_id").agg(
        F.count("*").alias("raw_rows_in_window")
    )
    phase_map = F.create_map(*[
        item for pair in PHASE_DESCRIPTIONS.items()
        for item in (F.lit(pair[0]), F.lit(pair[1]))
    ])
    phase_meta = (
        dominant.join(totals, ["flight_id", "window_id"], "inner")
        .withColumn("window_start_s", F.col("window_id") * F.lit(args.window_seconds))
        .withColumn("window_end_s", (F.col("window_id") + 1) * F.lit(args.window_seconds))
        .withColumn("phase_purity", F.col("phase_rows") / F.col("raw_rows_in_window"))
        .withColumn("phase_is_pure", F.col("phase_purity") >= F.lit(args.phase_purity))
        .withColumn("phase_name", F.coalesce(F.element_at(phase_map, F.col("phase")), F.col("phase")))
        .select(
            "flight_id", "window_id", "window_start_s", "window_end_s",
            "phase", "phase_name", "phase_purity", "phase_is_pure", "raw_rows_in_window",
        )
    )

    # 2. Per-window/per-IMU signal metrics. For a pure window, keep only rows
    # belonging to its dominant phase; for a transition window, keep all rows.
    metric_source = (
        raw.join(
            phase_meta.select(
                "flight_id", "window_id",
                F.col("phase").alias("dominant_phase"), "phase_is_pure",
            ),
            ["flight_id", "window_id"], "inner",
        )
        .filter((~F.col("phase_is_pure")) | (F.col("phase") == F.col("dominant_phase")))
    )
    metric_input = metric_source.select(
        "flight_id", "window_id", "imu_instance", "timestamp_us",
        *GYRO_COLUMNS, *ACCEL_COLUMNS,
    ).repartition(args.partitions, "flight_id", "window_id", "imu_instance")
    metrics = (
        metric_input.groupBy("flight_id", "window_id", "imu_instance")
        .applyInPandas(
            partial(
                calculate_sensor_window_metrics,
                min_samples=args.min_samples_per_imu,
                min_gyro_rad_s_for_axis_angle=args.min_gyro_rad_s_for_axis_angle,
            ),
            schema=sensor_metrics_schema(),
        )
        .join(phase_meta.select("flight_id", "window_id", "phase"), ["flight_id", "window_id"], "left")
    )

    # 3. Fit phase/IMU-specific robust thresholds.
    valid_metrics = metrics.filter(
        (F.col("sensor_valid") == F.lit(True)) & F.col("phase").isin(phases)
    )
    calculated_thresholds = (
        valid_metrics.select("phase", "imu_instance", *GYRO_METRICS)
        .repartition(args.partitions, "phase", "imu_instance")
        .groupBy("phase", "imu_instance")
        .applyInPandas(
            partial(
                calculate_thresholds_for_group,
                mad_multiplier=args.mad_multiplier,
                min_phase_windows=args.min_phase_windows,
            ),
            schema=threshold_schema(),
        )
    )
    phase_imu_grid = spark.createDataFrame(
        [(phase, imu_id) for phase in phases for imu_id in range(args.expected_imus)],
        ["phase", "imu_instance"],
    )
    metric_grid = spark.createDataFrame([(metric,) for metric in GYRO_METRICS], ["metric"])
    threshold_grid = phase_imu_grid.crossJoin(metric_grid)
    thresholds_long = (
        threshold_grid.join(calculated_thresholds, ["phase", "imu_instance", "metric"], "left")
        .withColumn("n", F.coalesce(F.col("n"), F.lit(0).cast("long")))
        .withColumn("method", F.coalesce(F.col("method"), F.lit("no_data")))
        .withColumn("enough_baseline", F.coalesce(F.col("enough_baseline"), F.lit(False)))
        .select(
            "phase", "imu_instance", "metric", "n", "median", "mad",
            "robust_sigma", "threshold", "method", "enough_baseline",
        )
    )
    threshold_wide_aggs = []
    for metric in GYRO_METRICS:
        threshold_wide_aggs.extend([
            F.max(F.when(F.col("metric") == metric, F.col("threshold"))).alias(f"threshold_{metric}"),
            F.max(F.when(F.col("metric") == metric, F.col("enough_baseline").cast("int")).otherwise(0)).alias(f"enough_{metric}"),
        ])
    threshold_wide = thresholds_long.groupBy("phase", "imu_instance").agg(*threshold_wide_aggs)
    metrics = metrics.join(threshold_wide, ["phase", "imu_instance"], "left")

    # 4. Keep the existing rule: at least two usable metrics and at least two
    # metric exceedances are required for an individual IMU anomaly vote.
    available_exprs = []
    exceed_exprs = []
    for metric in GYRO_METRICS:
        enough = (F.coalesce(F.col(f"enough_{metric}"), F.lit(0)) == 1) & finite_condition(metric)
        available_exprs.append(F.when(enough, 1).otherwise(0))
        exceed_exprs.append(F.when(enough & (F.col(metric) > F.col(f"threshold_{metric}")), 1).otherwise(0))
    metrics = (
        metrics.withColumn("available_metric_count", sum(available_exprs))
        .withColumn("metric_exceed_count", sum(exceed_exprs))
        .withColumn("thresholds_available", F.col("available_metric_count") >= 2)
        .withColumn("imu_anomaly_vote", F.col("thresholds_available") & (F.col("metric_exceed_count") >= 2))
    )

    # 5. Aggregate IMU votes and create one wide record per flight/window.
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
            value = F.when(F.col("imu_instance") == imu_id, F.col(source_column))
            if source_column == "imu_anomaly_vote":
                value = F.when(F.col("imu_instance") == imu_id,
                               F.when(F.col("thresholds_available"), F.col(source_column).cast("int")))
                expression = F.max(value).cast("boolean")
            elif source_column == "sensor_valid":
                expression = F.max(value.cast("int")).cast("boolean")
            else:
                expression = F.max(value)
            wide_expressions.append(expression.alias(f"imu{imu_id}_{target_column}"))
    metrics_wide = metrics.groupBy("flight_id", "window_id").agg(*wide_expressions)

    # 6. Aggregate ATT within the exact window_id created from the same IMU
    # time origin by preprocessing.py.
    att_windows = build_att_windows(spark, args.att_input, args)

    # 7. Apply existing exclusion rules and OR-label logic.
    labelled_all = (
        phase_meta.join(imu_aggregate, ["flight_id", "window_id"], "left")
        .join(metrics_wide, ["flight_id", "window_id"], "left")
        .join(att_windows, "window_id", "left")
    )
    fill_values: dict[str, Any] = {
        "valid_imu_count": 0, "imu_threshold_count": 0, "bad_imu_votes": 0,
        "att_sample_count": 0, "att_steady_roll_samples": 0,
        "att_steady_pitch_samples": 0,
    }
    for imu_id in range(args.expected_imus):
        fill_values[f"imu{imu_id}_sample_count"] = 0
        fill_values[f"imu{imu_id}_sensor_valid"] = False
        fill_values[f"imu{imu_id}_metric_exceed_count"] = 0
    for column, default in fill_values.items():
        labelled_all = labelled_all.withColumn(column, F.coalesce(F.col(column), F.lit(default)))

    exclusion_reason = (
        F.when(~F.col("phase_is_pure"), F.lit("PHASE_TRANSITION_WINDOW"))
        .when(~F.col("phase").isin(phases), F.lit("PHASE_NOT_SELECTED"))
        .when(F.col("valid_imu_count") < args.expected_imus, F.lit("MISSING_OR_INVALID_IMU"))
        .when(F.col("imu_threshold_count") < args.expected_imus, F.lit("INSUFFICIENT_PHASE_BASELINE"))
        .otherwise(F.lit(""))
    )
    labelled_all = labelled_all.withColumn("excluded_reason", exclusion_reason)
    roll_bad = F.coalesce(F.col("att_steady_roll_err_med_deg") > args.roll_err_threshold_deg, F.lit(False))
    pitch_bad = F.coalesce(F.col("att_steady_pitch_err_med_deg") > args.pitch_err_threshold_deg, F.lit(False))
    labelled_all = (
        labelled_all
        .withColumn(
            "imu_bad_flag",
            F.when(F.col("excluded_reason") != "", F.lit(None).cast("boolean"))
            .otherwise(F.col("bad_imu_votes") >= 1),
        )
        .withColumn(
            "att_bad_flag",
            F.when(F.col("excluded_reason") != "", F.lit(None).cast("boolean"))
            .otherwise(roll_bad | pitch_bad),
        )
        .withColumn(
            "quality_label",
            F.when(F.col("excluded_reason") != "", F.lit(None).cast("string"))
            .when(F.col("imu_bad_flag") | F.col("att_bad_flag"), F.lit("NOT_STABLE"))
            .otherwise(F.lit("STABLE")),
        )
        .withColumn(
            "binary_label",
            F.when(F.col("quality_label") == "NOT_STABLE", F.lit(1))
            .when(F.col("quality_label") == "STABLE", F.lit(0))
            .otherwise(F.lit(None).cast("int")),
        )
        .withColumn(
            "bad_source",
            F.when(F.col("quality_label").isNull(), F.lit(None).cast("string"))
            .when(F.col("imu_bad_flag") & F.col("att_bad_flag"), F.lit("BOTH_IMU_AND_ATT"))
            .when(F.col("imu_bad_flag"), F.lit("IMU_ONLY"))
            .when(F.col("att_bad_flag"), F.lit("ATT_ONLY"))
            .otherwise(F.lit("NONE")),
        )
    )

    for column in ATT_AGG_NUMERIC_COLUMNS:
        if column not in labelled_all.columns:
            labelled_all = labelled_all.withColumn(column, F.lit(None).cast("double"))
        else:
            labelled_all = labelled_all.withColumn(column, F.col(column).cast("double"))

    labelled_all = labelled_all.select(*MAIN_OUTPUT_COLUMNS).orderBy("flight_id", "window_id")
    labelled = labelled_all.filter(F.col("excluded_reason") == "")
    excluded = labelled_all.filter(F.col("excluded_reason") != "")

    print("\n========== VALIDASI DATASET LABEL ==========")
    print(f"Jumlah kolom output utama: {len(labelled_all.columns)} (target: 60)")
    labelled_all.printSchema()
    if len(labelled_all.columns) != 60:
        raise AssertionError(f"Skema output harus 60 kolom, ditemukan {len(labelled_all.columns)}")

    # Persist every stage output independently for inspection/reporting.
    labelled.write.mode(write_mode).parquet(paths["labelled_parquet"])
    labelled.write.mode(write_mode).option("header", True).csv(paths["labelled_csv"])
    excluded.write.mode(write_mode).parquet(paths["excluded_parquet"])
    excluded.write.mode(write_mode).option("header", True).csv(paths["excluded_csv"])
    thresholds_long.orderBy("phase", "imu_instance", "metric").write.mode(write_mode).option("header", True).csv(paths["thresholds_csv"])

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
        "output_root": args.output,
        "parameters": {
            "window_seconds": args.window_seconds,
            "mad_multiplier": args.mad_multiplier,
            "roll_err_threshold_deg": args.roll_err_threshold_deg,
            "pitch_err_threshold_deg": args.pitch_err_threshold_deg,
            "max_des_roll_rate_dps": args.max_des_roll_rate_dps,
            "max_des_pitch_rate_dps": args.max_des_pitch_rate_dps,
            "settle_seconds": args.settle_seconds,
            "min_steady_samples": args.min_steady_samples,
            "phases_evaluated": phases,
            "phase_purity": args.phase_purity,
            "min_phase_windows": args.min_phase_windows,
            "min_samples_per_imu": args.min_samples_per_imu,
        },
        "counts": {
            "all_windows": labelled_all.count(),
            "labelled_windows": labelled.count(),
            "excluded_windows": excluded.count(),
            "quality_label": label_counts,
            "bad_source": bad_source_counts,
            "excluded_reason": exclusion_counts,
        },
        "output_columns": len(MAIN_OUTPUT_COLUMNS),
        "outputs": paths,
    }
    spark.createDataFrame(
        [(json.dumps(summary, ensure_ascii=False),)], ["value"]
    ).write.mode(write_mode).text(paths["summary_json"])
    print("\n========== FEATURE ENGINEERING SUMMARY ==========")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nOutput HDFS:")
    for name, path in paths.items():
        print(f"- {name}: {path}")
    return summary


def main() -> int:
    args = parse_args()
    if args.window_seconds <= 0:
        raise ValueError("--window-seconds harus lebih besar dari 0.")
    if args.expected_imus != 3:
        raise ValueError("Skema output 60 kolom dipertahankan untuk tiga IMU; gunakan --expected-imus 3.")
    if args.partitions < 1:
        raise ValueError("--partitions minimal 1.")
    if args.min_samples_per_imu < 1 or args.min_phase_windows < 1:
        raise ValueError("Parameter jumlah minimum sampel/window harus minimal 1.")

    spark = (
        SparkSession.builder.appName("UAV-IMU-ATT-Feature-Engineering")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        run_feature_engineering(spark, args)
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
