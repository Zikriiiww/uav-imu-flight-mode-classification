#!/usr/bin/env python3
"""Combine lowered-MAD IMU gyro anomaly voting with ATT steady-command error.

A 1-second window is labeled NOT_STABLE if EITHER:
1. IMU rule (from label_uav_flight_quality_1s_any_imu.py):
   At least 1 of the 3 IMUs has >= 2 gyro metrics exceeding its phase-specific
   robust threshold (median + mad_multiplier * 1.4826 * MAD). Default
   mad_multiplier is lowered to 1.0.
2. ATT rule (from label_uav_flight_quality_1s_att_error.py):
   Steady-command median |DesRoll - Roll| > roll_err_threshold_deg OR
   steady-command median |DesPitch - Pitch| > pitch_err_threshold_deg
   (evaluated on windows with enough steady-command ATT samples).

Transient-command windows (where steady ATT is unavailable) are still kept and
evaluated by the IMU rule, so all valid airborne windows receive a label.

Example:
    uv run python src/preprocessing/label_uav_flight_quality_1s_combined.py \
      --mad-multiplier 1.0 \
      --roll-err-threshold-deg 15.0 \
      --pitch-err-threshold-deg 6.0 \
      --out-dir data/processed_combined
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "ingestion"))
from bin_to_csv import decode_dataflash  # noqa: E402


GYRO_COLUMNS = ["gyr_x", "gyr_y", "gyr_z"]
ACCEL_COLUMNS = ["acc_x", "acc_y", "acc_z"]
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

CENTIDEGREE_ATT_COLS = ["DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"]


def validate_input(df: pd.DataFrame, expected_imus: int) -> pd.DataFrame:
    required = {
        "timestamp_us",
        "imu_instance",
        *GYRO_COLUMNS,
        *ACCEL_COLUMNS,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Pastikan memakai imu_full_all_instances.csv dari repository."
        )

    if "flight_id" not in df.columns:
        df["flight_id"] = "flight_01"

    if PHASE_COLUMN not in df.columns:
        raise ValueError(
            f"Kolom '{PHASE_COLUMN}' tidak ditemukan. Dataset repository yang "
            "digunakan untuk script ini harus berasal dari converter yang menyimpan critical_window."
        )

    numeric_cols = ["timestamp_us", "imu_instance"] + GYRO_COLUMNS + ACCEL_COLUMNS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["timestamp_us", "imu_instance"]).copy()
    df["imu_instance"] = df["imu_instance"].astype(int)

    found = sorted(df["imu_instance"].dropna().unique().tolist())
    required_ids = set(range(expected_imus))
    if not required_ids.issubset(set(found)):
        raise ValueError(
            f"IMU instance yang ditemukan: {found}. Script mengharapkan ID "
            f"{sorted(required_ids)}. Gunakan file all_instances, bukan "
            "file imu_instance_0 saja."
        )

    if not np.isfinite(df[GYRO_COLUMNS + ACCEL_COLUMNS].to_numpy(dtype=float)).any():
        raise ValueError("Tidak ditemukan nilai sensor numerik yang valid.")

    return df


def add_phase_and_time_columns(df: pd.DataFrame, window_seconds: float) -> pd.DataFrame:
    df = df.copy()
    df["timestamp_us"] = df["timestamp_us"].astype("int64")
    start_us = int(df["timestamp_us"].min())
    df["elapsed_seconds"] = (df["timestamp_us"] - start_us) / 1_000_000.0
    df["window_id"] = np.floor(df["elapsed_seconds"] / window_seconds).astype("int64")

    raw_phase = df[PHASE_COLUMN].fillna("UNKNOWN").astype(str)
    df["phase"] = raw_phase
    df["phase_name"] = raw_phase.map(PHASE_DESCRIPTIONS).fillna(raw_phase)
    return df


def robust_upper_threshold(values: pd.Series, mad_multiplier: float) -> dict[str, float]:
    """Return a high-side robust threshold and the summary used to derive it."""
    x = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if x.empty:
        return {"n": 0, "median": math.nan, "mad": math.nan, "threshold": math.nan,
                "method": "no_data"}

    median = float(x.median())
    mad = float((x - median).abs().median())
    robust_sigma = 1.4826 * mad

    if robust_sigma > 1e-12:
        threshold = median + mad_multiplier * robust_sigma
        method = "median_plus_scaled_MAD"
    else:
        threshold = max(float(x.quantile(0.995)), median + 1e-9)
        method = "q995_fallback_when_MAD_zero"

    return {
        "n": int(len(x)),
        "median": median,
        "mad": mad,
        "robust_sigma": robust_sigma,
        "threshold": float(threshold),
        "method": method,
    }


def calculate_sensor_window_metrics(
    group: pd.DataFrame,
    min_samples: int,
    min_gyro_rad_s_for_axis_angle: float,
) -> dict[str, Any]:
    """Calculate one-second signal features for one IMU instance."""
    g = group.sort_values("timestamp_us").copy()
    result: dict[str, Any] = {
        "sample_count": int(len(g)),
        **{metric: math.nan for metric in ALL_METRICS},
        "valid_interval_count": 0,
    }

    if len(g) < min_samples:
        result["sensor_valid"] = False
        return result

    gyro = g[GYRO_COLUMNS].to_numpy(dtype=float)
    accel = g[ACCEL_COLUMNS].to_numpy(dtype=float)
    timestamps = g["timestamp_us"].to_numpy(dtype=np.int64) / 1_000_000.0

    finite_gyro = np.isfinite(gyro).all(axis=1)
    finite_accel = np.isfinite(accel).all(axis=1)
    if finite_gyro.sum() < min_samples:
        result["sensor_valid"] = False
        return result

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
        net_rotation = np.sum(delta_angle_vectors, axis=0)
        result["net_rotation_deg"] = float(np.linalg.norm(net_rotation) * 180.0 / np.pi)
        result["valid_interval_count"] = int(valid_dt.sum())

        gyro_delta = np.diff(gyro, axis=0)[valid_dt] / dt_valid[:, None]
        gyro_delta_norm = np.linalg.norm(gyro_delta, axis=1)
        result["gyro_delta_p95_dps2"] = float(
            np.quantile(gyro_delta_norm, 0.95) * 180.0 / np.pi
        )

        g0 = gyro[:-1][valid_dt]
        g1 = gyro[1:][valid_dt]
        n0 = np.linalg.norm(g0, axis=1)
        n1 = np.linalg.norm(g1, axis=1)
        direction_valid = (n0 >= min_gyro_rad_s_for_axis_angle) & (
            n1 >= min_gyro_rad_s_for_axis_angle
        )
        if direction_valid.any():
            dot = np.sum(g0[direction_valid] * g1[direction_valid], axis=1)
            cosine = dot / (n0[direction_valid] * n1[direction_valid])
            angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
            result["gyro_axis_change_p95_deg"] = float(np.quantile(angles, 0.95))

    if finite_accel.any():
        accel_valid = accel[finite_accel]
        accel_norm = np.linalg.norm(accel_valid, axis=1)
        result["accel_norm_std_ms2"] = float(np.std(accel_norm, ddof=1)) if len(accel_norm) > 1 else 0.0
        result["accel_norm_p95_ms2"] = float(np.quantile(accel_norm, 0.95))

    result["sensor_valid"] = bool(
        result["valid_interval_count"] >= max(10, min_samples - 2)
        and np.isfinite([result[m] for m in GYRO_METRICS]).sum() >= 3
    )
    return result


def build_one_second_sensor_table(
    df: pd.DataFrame,
    window_seconds: float,
    min_samples: int,
    phase_purity: float,
    min_gyro_rad_s_for_axis_angle: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-IMU window features and per-window phase metadata."""
    phase_rows: list[dict[str, Any]] = []
    for (flight_id, window_id), group in df.groupby(["flight_id", "window_id"], sort=True):
        counts = group["phase"].value_counts(dropna=False)
        dominant_phase = str(counts.index[0]) if len(counts) else "UNKNOWN"
        purity = float(counts.iloc[0] / len(group)) if len(group) else 0.0
        phase_rows.append({
            "flight_id": flight_id,
            "window_id": int(window_id),
            "window_start_s": float(window_id * window_seconds),
            "window_end_s": float((window_id + 1) * window_seconds),
            "phase": dominant_phase,
            "phase_name": PHASE_DESCRIPTIONS.get(dominant_phase, dominant_phase),
            "phase_purity": purity,
            "phase_is_pure": purity >= phase_purity,
            "raw_rows_in_window": int(len(group)),
        })

    phase_meta = pd.DataFrame(phase_rows)
    sensor_rows: list[dict[str, Any]] = []

    for (flight_id, window_id, imu_instance), group in df.groupby(
        ["flight_id", "window_id", "imu_instance"], sort=True
    ):
        phase_meta_row = phase_meta[
            (phase_meta["flight_id"] == flight_id)
            & (phase_meta["window_id"] == window_id)
        ].iloc[0]
        if bool(phase_meta_row["phase_is_pure"]):
            group = group[group["phase"] == phase_meta_row["phase"]]

        metrics = calculate_sensor_window_metrics(
            group,
            min_samples=min_samples,
            min_gyro_rad_s_for_axis_angle=min_gyro_rad_s_for_axis_angle,
        )
        sensor_rows.append({
            "flight_id": flight_id,
            "window_id": int(window_id),
            "imu_instance": int(imu_instance),
            "phase": phase_meta_row["phase"],
            **metrics,
        })

    return pd.DataFrame(sensor_rows), phase_meta


def fit_phase_thresholds(
    sensor_windows: pd.DataFrame,
    phases_to_evaluate: list[str],
    expected_imus: int,
    min_phase_windows: int,
    mad_multiplier: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    thresholds: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    valid = sensor_windows[sensor_windows["sensor_valid"] == True].copy()  # noqa: E712
    for phase in phases_to_evaluate:
        thresholds[phase] = {}
        for imu in range(expected_imus):
            thresholds[phase][str(imu)] = {}
            subset = valid[
                (valid["phase"] == phase)
                & (valid["imu_instance"] == imu)
            ]
            for metric in GYRO_METRICS:
                summary = robust_upper_threshold(subset[metric], mad_multiplier)
                enough = summary["n"] >= min_phase_windows
                summary["enough_baseline"] = bool(enough)
                thresholds[phase][str(imu)][metric] = summary
                rows.append({
                    "phase": phase,
                    "imu_instance": imu,
                    "metric": metric,
                    **summary,
                })

    return thresholds, pd.DataFrame(rows)


def apply_sensor_votes(
    sensor_windows: pd.DataFrame,
    thresholds: dict[str, Any],
    phases_to_evaluate: list[str],
    expected_imus: int,
) -> pd.DataFrame:
    result = sensor_windows.copy()
    result["metric_exceed_count"] = 0
    result["imu_anomaly_vote"] = False
    result["thresholds_available"] = False

    for idx, row in result.iterrows():
        phase = row["phase"]
        imu = int(row["imu_instance"])
        if phase not in phases_to_evaluate or not bool(row["sensor_valid"]):
            continue
        sensor_thresholds = thresholds.get(phase, {}).get(str(imu), {})
        exceeded = 0
        available_metric_count = 0
        for metric in GYRO_METRICS:
            info = sensor_thresholds.get(metric, {})
            threshold = info.get("threshold", math.nan)
            if not info.get("enough_baseline", False) or not np.isfinite(threshold):
                continue
            value = row[metric]
            if np.isfinite(value):
                available_metric_count += 1
                exceeded += int(value > threshold)

        result.at[idx, "metric_exceed_count"] = int(exceeded)
        result.at[idx, "thresholds_available"] = bool(available_metric_count >= 2)
        result.at[idx, "imu_anomaly_vote"] = bool(
            available_metric_count >= 2 and exceeded >= 2
        )

    return result


def decode_and_prepare_att(
    bin_path: Path,
    start_us: int,
    window_seconds: float,
    max_des_roll_rate_dps: float,
    max_des_pitch_rate_dps: float,
    settle_seconds: float,
) -> pd.DataFrame:
    """Decode ATT messages from .BIN, convert to degrees, and mark steady-command samples."""
    decoded, _ = decode_dataflash(bin_path)
    if "ATT" not in decoded or not decoded["ATT"]:
        raise ValueError(f"No ATT records found in {bin_path}")

    att = pd.DataFrame(decoded["ATT"])
    att["TimeUS"] = pd.to_numeric(att["TimeUS"], errors="coerce")
    att = att.dropna(subset=["TimeUS"]).sort_values("TimeUS").reset_index(drop=True)
    att["timestamp_us"] = att["TimeUS"].astype("int64")
    att["elapsed_seconds"] = (att["timestamp_us"] - start_us) / 1_000_000.0
    att["window_id"] = np.floor(att["elapsed_seconds"] / window_seconds).astype("int64")

    for col in CENTIDEGREE_ATT_COLS:
        if col in att.columns:
            att[col.lower() + "_deg"] = pd.to_numeric(att[col], errors="coerce") / 100.0

    dt = att["elapsed_seconds"].diff()
    valid_dt = (dt > 0) & (dt <= 0.5)
    att["des_roll_rate_dps"] = np.where(
        valid_dt, (att["desroll_deg"].diff() / dt).abs(), np.nan
    )
    att["des_pitch_rate_dps"] = np.where(
        valid_dt, (att["despitch_deg"].diff() / dt).abs(), np.nan
    )

    att["roll_err_deg"] = (att["desroll_deg"] - att["roll_deg"]).abs()
    att["pitch_err_deg"] = (att["despitch_deg"] - att["pitch_deg"]).abs()

    times = att["elapsed_seconds"].to_numpy(dtype=float)

    def build_steady_mask(rate_series: pd.Series, max_rate: float) -> np.ndarray:
        rates = rate_series.to_numpy(dtype=float)
        is_transient = np.isfinite(rates) & (rates > max_rate)
        if not is_transient.any() or settle_seconds <= 0:
            return np.isfinite(rates) & (~is_transient)
        transient_times = times[is_transient]
        idx = np.searchsorted(transient_times, times, side="right") - 1
        in_settle = np.zeros(len(times), dtype=bool)
        has_prev = idx >= 0
        in_settle[has_prev] = (times[has_prev] - transient_times[idx[has_prev]]) <= settle_seconds
        return np.isfinite(rates) & (~is_transient) & (~in_settle)

    att["is_steady_roll_cmd"] = build_steady_mask(att["des_roll_rate_dps"], max_des_roll_rate_dps)
    att["is_steady_pitch_cmd"] = build_steady_mask(att["des_pitch_rate_dps"], max_des_pitch_rate_dps)
    return att


def aggregate_att_windows(
    att: pd.DataFrame,
    min_steady_samples: int,
) -> pd.DataFrame:
    """Aggregate ATT tracking-error diagnostics per 1-second window_id."""
    rows: list[dict[str, Any]] = []
    for window_id, g in att.groupby("window_id", sort=True):
        sr = g[g["is_steady_roll_cmd"]]
        sp = g[g["is_steady_pitch_cmd"]]

        rows.append({
            "window_id": int(window_id),
            "att_sample_count": int(len(g)),
            "att_steady_roll_samples": int(len(sr)),
            "att_steady_pitch_samples": int(len(sp)),
            "att_roll_err_med_deg": float(g["roll_err_deg"].median()),
            "att_roll_err_p95_deg": float(g["roll_err_deg"].quantile(0.95)),
            "att_pitch_err_med_deg": float(g["pitch_err_deg"].median()),
            "att_pitch_err_p95_deg": float(g["pitch_err_deg"].quantile(0.95)),
            "att_steady_roll_err_med_deg": (
                float(sr["roll_err_deg"].median()) if len(sr) >= min_steady_samples else math.nan
            ),
            "att_steady_roll_err_p95_deg": (
                float(sr["roll_err_deg"].quantile(0.95)) if len(sr) >= min_steady_samples else math.nan
            ),
            "att_steady_pitch_err_med_deg": (
                float(sp["pitch_err_deg"].median()) if len(sp) >= min_steady_samples else math.nan
            ),
            "att_steady_pitch_err_p95_deg": (
                float(sp["pitch_err_deg"].quantile(0.95)) if len(sp) >= min_steady_samples else math.nan
            ),
            "att_des_roll_rate_max_dps": (
                float(g["des_roll_rate_dps"].max()) if g["des_roll_rate_dps"].notna().any() else math.nan
            ),
            "att_des_pitch_rate_max_dps": (
                float(g["des_pitch_rate_dps"].max()) if g["des_pitch_rate_dps"].notna().any() else math.nan
            ),
        })
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Label 1-second UAV windows as STABLE / NOT_STABLE by "
            "combining (OR) lowered-MAD IMU gyro anomaly voting and "
            "ATT steady-command attitude tracking error."
        )
    )
    parser.add_argument(
        "--imu-csv",
        type=Path,
        default=Path("data/processed/imu_full_all_instances.csv"),
        help="Path to IMU all-instances CSV.",
    )
    parser.add_argument(
        "--att-csv",
        type=Path,
        default=Path("data/processed_att_error/att_decoded.csv"),
        help="Path to previously decoded ATT CSV (falls back to decoding --bin-file if absent).",
    )
    parser.add_argument(
        "--bin-file",
        type=Path,
        default=Path("data/00000219.BIN"),
        help="Fallback .BIN file to decode ATT from if --att-csv does not exist.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed_combined"),
        help="Output directory for combined labeled dataset.",
    )
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--phase", action="append", dest="phases", default=None)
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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.imu_csv.exists():
        raise FileNotFoundError(f"IMU CSV not found: {args.imu_csv}")

    print(f"[1/5] Reading IMU dataset: {args.imu_csv}")
    raw = pd.read_csv(args.imu_csv)
    raw = validate_input(raw, expected_imus=args.expected_imus)
    raw = add_phase_and_time_columns(raw, args.window_seconds)
    start_us = int(raw["timestamp_us"].min())
    phases_to_evaluate = args.phases or ["AIRBORNE_WINDOW"]

    print("[2/5] Computing 1-second IMU features and MAD gyro anomaly votes")
    sensor_windows, phase_meta = build_one_second_sensor_table(
        raw,
        window_seconds=args.window_seconds,
        min_samples=args.min_samples_per_imu,
        phase_purity=args.phase_purity,
        min_gyro_rad_s_for_axis_angle=args.min_gyro_rad_s_for_axis_angle,
    )
    thresholds, threshold_table = fit_phase_thresholds(
        sensor_windows,
        phases_to_evaluate=phases_to_evaluate,
        expected_imus=args.expected_imus,
        min_phase_windows=args.min_phase_windows,
        mad_multiplier=args.mad_multiplier,
    )
    sensor_windows = apply_sensor_votes(
        sensor_windows,
        thresholds=thresholds,
        phases_to_evaluate=phases_to_evaluate,
        expected_imus=args.expected_imus,
    )

    if args.att_csv.exists():
        print(f"[3/5] Loading decoded ATT CSV: {args.att_csv}")
        att = pd.read_csv(args.att_csv)
    else:
        print(f"[3/5] Decoding ATT messages from: {args.bin_file}")
        att = decode_and_prepare_att(
            args.bin_file,
            start_us=start_us,
            window_seconds=args.window_seconds,
            max_des_roll_rate_dps=args.max_des_roll_rate_dps,
            max_des_pitch_rate_dps=args.max_des_pitch_rate_dps,
            settle_seconds=args.settle_seconds,
        )

    att_windows = aggregate_att_windows(att, min_steady_samples=args.min_steady_samples)
    att_lookup = {int(r.window_id): r._asdict() for r in att_windows.itertuples(index=False)}
    sensor_lookup = {
        (r.flight_id, int(r.window_id), int(r.imu_instance)): r
        for r in sensor_windows.itertuples(index=False)
    }

    print("[4/5] Combining IMU MAD votes and ATT steady-command error (OR rule)")
    records: list[dict[str, Any]] = []
    for meta in phase_meta.itertuples(index=False):
        rec: dict[str, Any] = meta._asdict()
        valid_imu_votes: list[bool] = []
        valid_imu_count = 0
        enough_thresholds_for_all = True

        for imu in range(args.expected_imus):
            r = sensor_lookup.get((meta.flight_id, int(meta.window_id), imu))
            prefix = f"imu{imu}_"
            if r is None:
                rec[prefix + "sample_count"] = 0
                rec[prefix + "sensor_valid"] = False
                rec[prefix + "anomaly_vote"] = np.nan
                rec[prefix + "metric_exceed_count"] = 0
                for metric in ALL_METRICS:
                    rec[prefix + metric] = math.nan
                enough_thresholds_for_all = False
                continue

            rec[prefix + "sample_count"] = int(r.sample_count)
            rec[prefix + "sensor_valid"] = bool(r.sensor_valid)
            rec[prefix + "anomaly_vote"] = (
                bool(r.imu_anomaly_vote) if bool(r.thresholds_available) else np.nan
            )
            rec[prefix + "metric_exceed_count"] = int(r.metric_exceed_count)
            for metric in ALL_METRICS:
                rec[prefix + metric] = getattr(r, metric)

            if bool(r.sensor_valid):
                valid_imu_count += 1
            if bool(r.thresholds_available):
                valid_imu_votes.append(bool(r.imu_anomaly_vote))
            else:
                enough_thresholds_for_all = False

        bad_imu_votes = int(sum(valid_imu_votes))
        rec["valid_imu_count"] = valid_imu_count
        rec["bad_imu_votes"] = bad_imu_votes

        att_info = att_lookup.get(int(meta.window_id))
        if att_info is None:
            rec["att_sample_count"] = 0
            rec["att_steady_roll_samples"] = 0
            rec["att_steady_pitch_samples"] = 0
            for k in [
                "att_roll_err_med_deg",
                "att_roll_err_p95_deg",
                "att_pitch_err_med_deg",
                "att_pitch_err_p95_deg",
                "att_steady_roll_err_med_deg",
                "att_steady_roll_err_p95_deg",
                "att_steady_pitch_err_med_deg",
                "att_steady_pitch_err_p95_deg",
                "att_des_roll_rate_max_dps",
                "att_des_pitch_rate_max_dps",
            ]:
                rec[k] = math.nan
        else:
            for k, v in att_info.items():
                if k != "window_id":
                    rec[k] = v

        if not bool(meta.phase_is_pure):
            exclusion_reason = "PHASE_TRANSITION_WINDOW"
        elif meta.phase not in phases_to_evaluate:
            exclusion_reason = "PHASE_NOT_SELECTED"
        elif valid_imu_count < args.expected_imus:
            exclusion_reason = "MISSING_OR_INVALID_IMU"
        elif not enough_thresholds_for_all:
            exclusion_reason = "INSUFFICIENT_PHASE_BASELINE"
        else:
            exclusion_reason = ""

        rec["excluded_reason"] = exclusion_reason
        if exclusion_reason:
            rec["imu_bad_flag"] = pd.NA
            rec["att_bad_flag"] = pd.NA
            rec["bad_source"] = pd.NA
            rec["quality_label"] = pd.NA
            rec["binary_label"] = math.nan
        else:
            imu_bad = bad_imu_votes >= 1
            steady_roll_ok = np.isfinite(rec["att_steady_roll_err_med_deg"])
            steady_pitch_ok = np.isfinite(rec["att_steady_pitch_err_med_deg"])
            att_roll_bad = bool(
                steady_roll_ok and rec["att_steady_roll_err_med_deg"] > args.roll_err_threshold_deg
            )
            att_pitch_bad = bool(
                steady_pitch_ok and rec["att_steady_pitch_err_med_deg"] > args.pitch_err_threshold_deg
            )
            att_bad = att_roll_bad or att_pitch_bad

            if imu_bad and att_bad:
                bad_source = "BOTH_IMU_AND_ATT"
            elif imu_bad:
                bad_source = "IMU_ONLY"
            elif att_bad:
                bad_source = "ATT_ONLY"
            else:
                bad_source = "NONE"

            is_bad = imu_bad or att_bad
            rec["imu_bad_flag"] = imu_bad
            rec["att_bad_flag"] = att_bad
            rec["bad_source"] = bad_source
            rec["quality_label"] = "NOT_STABLE" if is_bad else "STABLE"
            rec["binary_label"] = 1 if is_bad else 0

        records.append(rec)

    all_windows = pd.DataFrame(records).sort_values(
        ["flight_id", "window_id"]
    ).reset_index(drop=True)
    labelled = all_windows[all_windows["excluded_reason"] == ""].copy()
    excluded = all_windows[all_windows["excluded_reason"] != ""].copy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "imu_flight_quality_1s_combined.csv"
    excluded_csv = args.out_dir / "imu_flight_quality_1s_combined_excluded_windows.csv"
    thr_csv = args.out_dir / "imu_flight_quality_1s_combined_thresholds.csv"
    summary_json = args.out_dir / "imu_flight_quality_1s_combined_summary.json"

    labelled.to_csv(out_csv, index=False)
    excluded.to_csv(excluded_csv, index=False)
    threshold_table.to_csv(thr_csv, index=False)

    summary = {
        "imu_csv": str(args.imu_csv),
        "att_source": str(args.att_csv if args.att_csv.exists() else args.bin_file),
        "out_dir": str(args.out_dir),
        "parameters": {
            "mad_multiplier": args.mad_multiplier,
            "roll_err_threshold_deg": args.roll_err_threshold_deg,
            "pitch_err_threshold_deg": args.pitch_err_threshold_deg,
            "max_des_roll_rate_dps": args.max_des_roll_rate_dps,
            "max_des_pitch_rate_dps": args.max_des_pitch_rate_dps,
            "settle_seconds": args.settle_seconds,
            "min_steady_samples": args.min_steady_samples,
            "phases_evaluated": phases_to_evaluate,
        },
        "counts": {
            "labelled_windows": int(len(labelled)),
            "excluded_windows": int(len(excluded)),
            "quality_label": {
                str(k): int(v) for k, v in labelled["quality_label"].value_counts().items()
            },
            "bad_source": {
                str(k): int(v) for k, v in labelled["bad_source"].value_counts().items()
            },
            "excluded_reason": {
                str(k): int(v) for k, v in excluded["excluded_reason"].value_counts().items()
            },
        },
    }
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[5/5] Saved outputs")
    print(f"      Combined CSV : {out_csv}")
    print(f"      Excluded CSV : {excluded_csv}")
    print(f"      Thresholds   : {thr_csv}")
    print(f"      Summary JSON : {summary_json}")

    print("\n=== COMBINED LABEL SUMMARY ===")
    for k, v in labelled["quality_label"].value_counts().items():
        print(f"  {k:12s}: {v:5d} ({v / len(labelled) * 100:5.2f}%)")
    print("\n=== BAD SOURCE BREAKDOWN ===")
    for k, v in labelled["bad_source"].value_counts().items():
        print(f"  {k:20s}: {v:5d}")
    print("\n=== EXCLUDED WINDOWS ===")
    for k, v in excluded["excluded_reason"].value_counts().items():
        print(f"  {k:26s}: {v:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
