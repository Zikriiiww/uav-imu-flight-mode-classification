#!/usr/bin/env python3
"""Create 1-second GOOD_FLIGHT / BAD_FLIGHT labels from ArduPilot ATT error.

Method:
1. Decode ATT (Desired vs Actual Roll/Pitch/Yaw) directly from the ArduPilot
   DataFlash .BIN file and save the decoded CSV into a separate output folder.
2. Convert centidegree ATT fields (DesRoll, Roll, DesPitch, Pitch, DesYaw, Yaw)
   to degrees (divide by 100.0) and align timestamps to the exact same 1-second
   window_id grid as imu_full_all_instances.csv.
3. Compute steady-command attitude tracking errors by gating out samples where
   the autopilot command is rapidly changing (|dDesRoll/dt| or |dDesPitch/dt|
   above threshold) plus a short settle buffer, avoiding false positives during
   normal fixed-wing bank reversals.
4. Compute per-IMU (0, 1, 2) 1-second IMU features (gyro + accel) as model
   input features (X), while deriving GOOD_FLIGHT / BAD_FLIGHT labels (y)
   solely from ATT steady-command tracking error.

IMPORTANT (Zero Data Leakage):
- Columns prefixed with `att_` are label-generation diagnostics ONLY.
- When training a flight-quality classifier, use only `imu0_*`, `imu1_*`,
  `imu2_*` features as X and `quality_label` / `binary_label` as y.

Example:
    uv run python src/preprocessing/label_uav_flight_quality_1s_att_error.py \
      --bin-file data/00000219.BIN \
      --imu-csv data/processed/imu_full_all_instances.csv \
      --out-dir data/processed_att_error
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

# Allow importing decode_dataflash from src/ingestion/bin_to_csv.py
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
ALL_IMU_METRICS = GYRO_METRICS + ["accel_norm_std_ms2", "accel_norm_p95_ms2"]
PHASE_COLUMN = "critical_window"

PHASE_DESCRIPTIONS = {
    "PRE_TAKEOFF_10S": "PRE_TAKEOFF",
    "TAKEOFF_EVENT_WINDOW": "TAKEOFF",
    "AIRBORNE_WINDOW": "AIRBORNE",
    "POST_TOUCHDOWN_10S": "POST_TOUCHDOWN_CANDIDATE",
    "OUTSIDE_CRITICAL_WINDOWS": "OTHER_OR_UNMARKED",
}

CENTIDEGREE_ATT_COLS = ["DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Decode ATT from an ArduPilot .BIN log and label 1-second UAV "
            "windows as GOOD_FLIGHT / BAD_FLIGHT using steady-command "
            "desired-vs-actual attitude tracking error."
        )
    )
    parser.add_argument(
        "--bin-file",
        type=Path,
        default=Path("data/00000219.BIN"),
        help="Path to source ArduPilot DataFlash .BIN file.",
    )
    parser.add_argument(
        "--imu-csv",
        type=Path,
        default=Path("data/processed/imu_full_all_instances.csv"),
        help="Path to existing IMU all-instances CSV for feature extraction and window alignment.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed_att_error"),
        help="Separate output directory for newly decoded ATT CSV and labeled datasets.",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=1.0,
        help="Window duration in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--phase",
        action="append",
        dest="phases",
        default=None,
        help="Phase(s) to evaluate. Repeatable. Default: AIRBORNE_WINDOW.",
    )
    parser.add_argument(
        "--roll-err-threshold-deg",
        type=float,
        default=15.0,
        help="Steady-command median |DesRoll - Roll| threshold in degrees (default: 15.0).",
    )
    parser.add_argument(
        "--pitch-err-threshold-deg",
        type=float,
        default=6.0,
        help="Steady-command median |DesPitch - Pitch| threshold in degrees (default: 6.0).",
    )
    parser.add_argument(
        "--max-des-roll-rate-dps",
        type=float,
        default=10.0,
        help="Max |dDesRoll/dt| (deg/s) considered a steady roll command (default: 10.0).",
    )
    parser.add_argument(
        "--max-des-pitch-rate-dps",
        type=float,
        default=5.0,
        help="Max |dDesPitch/dt| (deg/s) considered a steady pitch command (default: 5.0).",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=1.5,
        help=(
            "Seconds after a rapid command change excluded from steady-command "
            "evaluation to avoid flagging normal bank-reversal inertia (default: 1.5)."
        ),
    )
    parser.add_argument(
        "--min-steady-samples",
        type=int,
        default=5,
        help="Minimum steady-command ATT samples in a window to evaluate an axis (default: 5).",
    )
    parser.add_argument(
        "--min-samples-per-imu",
        type=int,
        default=30,
        help="Minimum sensor samples per IMU per window (default: 30).",
    )
    parser.add_argument(
        "--phase-purity",
        type=float,
        default=0.80,
        help="Minimum fraction of samples from the dominant phase (default: 0.80).",
    )
    parser.add_argument(
        "--min-gyro-rad-s-for-axis-angle",
        type=float,
        default=0.05,
        help="Minimum gyro norm (rad/s) for axis-direction angle calculation (default: 0.05).",
    )
    parser.add_argument(
        "--expected-imus",
        type=int,
        default=3,
        help="Required number of IMU instances (default: 3).",
    )
    return parser.parse_args()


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

    # ArduPilot ATT c/C fields are centidegrees; divide by 100.0 for degrees.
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

    # Mark samples that occur during or within `settle_seconds` after a rapid command change.
    times = att["elapsed_seconds"].to_numpy(dtype=float)

    def build_steady_mask(rate_series: pd.Series, max_rate: float) -> np.ndarray:
        rates = rate_series.to_numpy(dtype=float)
        is_transient = np.isfinite(rates) & (rates > max_rate)
        if not is_transient.any() or settle_seconds <= 0:
            return np.isfinite(rates) & (~is_transient)
        transient_times = times[is_transient]
        # For each sample time t, find the most recent transient time <= t.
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


def calculate_sensor_window_metrics(
    group: pd.DataFrame,
    min_samples: int,
    min_gyro_rad_s_for_axis_angle: float,
) -> dict[str, Any]:
    """Calculate one-second IMU signal features for one IMU instance."""
    g = group.sort_values("timestamp_us").copy()
    result: dict[str, Any] = {
        "sample_count": int(len(g)),
        **{metric: math.nan for metric in ALL_IMU_METRICS},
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
        result["rotation_path_deg"] = float(
            np.linalg.norm(gyro_mid, axis=1).dot(dt_valid) * 180.0 / np.pi
        )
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
        result["accel_norm_std_ms2"] = (
            float(np.std(accel_norm, ddof=1)) if len(accel_norm) > 1 else 0.0
        )
        result["accel_norm_p95_ms2"] = float(np.quantile(accel_norm, 0.95))

    result["sensor_valid"] = bool(
        result["valid_interval_count"] >= max(10, min_samples - 2)
        and np.isfinite([result[m] for m in GYRO_METRICS]).sum() >= 3
    )
    return result


def build_imu_windows(
    df: pd.DataFrame,
    window_seconds: float,
    min_samples: int,
    phase_purity: float,
    min_gyro_rad_s_for_axis_angle: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-IMU 1-second feature rows and per-window phase metadata."""
    phase_rows: list[dict[str, Any]] = []
    for (flight_id, window_id), group in df.groupby(["flight_id", "window_id"], sort=True):
        counts = group["phase"].value_counts(dropna=False)
        dominant_phase = str(counts.index[0]) if len(counts) else "UNKNOWN"
        purity = float(counts.iloc[0] / len(group)) if len(group) else 0.0
        mode_label = (
            str(group["mode_label"].mode().iloc[0])
            if "mode_label" in group.columns and not group["mode_label"].dropna().empty
            else "UNKNOWN"
        )
        phase_rows.append({
            "flight_id": flight_id,
            "window_id": int(window_id),
            "window_start_s": float(window_id * window_seconds),
            "window_end_s": float((window_id + 1) * window_seconds),
            "phase": dominant_phase,
            "phase_name": PHASE_DESCRIPTIONS.get(dominant_phase, dominant_phase),
            "phase_purity": purity,
            "phase_is_pure": purity >= phase_purity,
            "dominant_mode": mode_label,
            "raw_rows_in_window": int(len(group)),
        })

    phase_meta = pd.DataFrame(phase_rows)
    phase_lookup = {
        (r.flight_id, int(r.window_id)): r
        for r in phase_meta.itertuples(index=False)
    }

    sensor_rows: list[dict[str, Any]] = []
    for (flight_id, window_id, imu_instance), group in df.groupby(
        ["flight_id", "window_id", "imu_instance"], sort=True
    ):
        meta_row = phase_lookup[(flight_id, int(window_id))]
        if bool(meta_row.phase_is_pure):
            group = group[group["phase"] == meta_row.phase]
        metrics = calculate_sensor_window_metrics(
            group,
            min_samples=min_samples,
            min_gyro_rad_s_for_axis_angle=min_gyro_rad_s_for_axis_angle,
        )
        sensor_rows.append({
            "flight_id": flight_id,
            "window_id": int(window_id),
            "imu_instance": int(imu_instance),
            **metrics,
        })

    return pd.DataFrame(sensor_rows), phase_meta


def assemble_and_label(
    phase_meta: pd.DataFrame,
    sensor_windows: pd.DataFrame,
    att_windows: pd.DataFrame,
    phases_to_evaluate: list[str],
    expected_imus: int,
    roll_err_threshold_deg: float,
    pitch_err_threshold_deg: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join IMU features with ATT window diagnostics and assign ATT-error labels."""
    sensor_lookup = {
        (r.flight_id, int(r.window_id), int(r.imu_instance)): r
        for r in sensor_windows.itertuples(index=False)
    }
    att_lookup = {
        int(r.window_id): r._asdict()
        for r in att_windows.itertuples(index=False)
    }

    records: list[dict[str, Any]] = []
    for meta in phase_meta.itertuples(index=False):
        rec: dict[str, Any] = meta._asdict()
        valid_imu_count = 0

        for imu in range(expected_imus):
            r = sensor_lookup.get((meta.flight_id, int(meta.window_id), imu))
            prefix = f"imu{imu}_"
            if r is None:
                rec[prefix + "sample_count"] = 0
                rec[prefix + "sensor_valid"] = False
                for metric in ALL_IMU_METRICS:
                    rec[prefix + metric] = math.nan
            else:
                rec[prefix + "sample_count"] = int(r.sample_count)
                rec[prefix + "sensor_valid"] = bool(r.sensor_valid)
                for metric in ALL_IMU_METRICS:
                    rec[prefix + metric] = getattr(r, metric)
                if bool(r.sensor_valid):
                    valid_imu_count += 1

        rec["valid_imu_count"] = valid_imu_count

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

        steady_roll_ok = np.isfinite(rec["att_steady_roll_err_med_deg"])
        steady_pitch_ok = np.isfinite(rec["att_steady_pitch_err_med_deg"])

        if not bool(meta.phase_is_pure):
            exclusion_reason = "PHASE_TRANSITION_WINDOW"
        elif meta.phase not in phases_to_evaluate:
            exclusion_reason = "PHASE_NOT_SELECTED"
        elif valid_imu_count < expected_imus:
            exclusion_reason = "MISSING_OR_INVALID_IMU"
        elif rec["att_sample_count"] == 0:
            exclusion_reason = "MISSING_ATT_DATA"
        elif not (steady_roll_ok or steady_pitch_ok):
            exclusion_reason = "TRANSIENT_COMMAND_ONLY"
        else:
            exclusion_reason = ""

        rec["excluded_reason"] = exclusion_reason
        if exclusion_reason:
            rec["bad_reason"] = pd.NA
            rec["quality_label"] = pd.NA
            rec["binary_label"] = math.nan
        else:
            roll_bad = bool(
                steady_roll_ok and rec["att_steady_roll_err_med_deg"] > roll_err_threshold_deg
            )
            pitch_bad = bool(
                steady_pitch_ok and rec["att_steady_pitch_err_med_deg"] > pitch_err_threshold_deg
            )
            if roll_bad and pitch_bad:
                bad_reason = "ROLL_AND_PITCH_ERROR"
            elif roll_bad:
                bad_reason = "ROLL_ERROR"
            elif pitch_bad:
                bad_reason = "PITCH_ERROR"
            else:
                bad_reason = "NONE"

            rec["bad_reason"] = bad_reason
            is_bad = roll_bad or pitch_bad
            rec["quality_label"] = "BAD_FLIGHT" if is_bad else "GOOD_FLIGHT"
            rec["binary_label"] = 1 if is_bad else 0

        records.append(rec)

    all_windows = pd.DataFrame(records).sort_values(
        ["flight_id", "window_id"]
    ).reset_index(drop=True)
    labelled = all_windows[all_windows["excluded_reason"] == ""].copy()
    excluded = all_windows[all_windows["excluded_reason"] != ""].copy()
    return labelled, excluded


def main() -> int:
    args = parse_args()
    if not args.bin_file.exists():
        raise FileNotFoundError(f"BIN file not found: {args.bin_file}")
    if not args.imu_csv.exists():
        raise FileNotFoundError(f"IMU CSV not found: {args.imu_csv}")

    print(f"[1/5] Reading IMU dataset: {args.imu_csv}")
    raw_imu = pd.read_csv(args.imu_csv)
    raw_imu["timestamp_us"] = pd.to_numeric(raw_imu["timestamp_us"], errors="coerce")
    raw_imu = raw_imu.dropna(subset=["timestamp_us", "imu_instance"]).copy()
    raw_imu["timestamp_us"] = raw_imu["timestamp_us"].astype("int64")
    raw_imu["imu_instance"] = raw_imu["imu_instance"].astype(int)
    if "flight_id" not in raw_imu.columns:
        raw_imu["flight_id"] = args.bin_file.stem

    start_us = int(raw_imu["timestamp_us"].min())
    raw_imu["elapsed_seconds"] = (raw_imu["timestamp_us"] - start_us) / 1_000_000.0
    raw_imu["window_id"] = np.floor(raw_imu["elapsed_seconds"] / args.window_seconds).astype("int64")
    raw_imu["phase"] = raw_imu[PHASE_COLUMN].fillna("UNKNOWN").astype(str)

    phases_to_evaluate = args.phases or ["AIRBORNE_WINDOW"]

    print(f"[2/5] Decoding ATT messages from: {args.bin_file}")
    att = decode_and_prepare_att(
        args.bin_file,
        start_us=start_us,
        window_seconds=args.window_seconds,
        max_des_roll_rate_dps=args.max_des_roll_rate_dps,
        max_des_pitch_rate_dps=args.max_des_pitch_rate_dps,
        settle_seconds=args.settle_seconds,
    )
    print(f"      Decoded ATT rows   : {len(att):,}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    att_csv_path = args.out_dir / "att_decoded.csv"
    att.to_csv(att_csv_path, index=False)

    print("[3/5] Computing 1-second IMU features and ATT tracking-error windows")
    sensor_windows, phase_meta = build_imu_windows(
        raw_imu,
        window_seconds=args.window_seconds,
        min_samples=args.min_samples_per_imu,
        phase_purity=args.phase_purity,
        min_gyro_rad_s_for_axis_angle=args.min_gyro_rad_s_for_axis_angle,
    )
    att_windows = aggregate_att_windows(att, min_steady_samples=args.min_steady_samples)

    print("[4/5] Labeling windows using steady-command desired-vs-actual attitude error")
    labelled, excluded = assemble_and_label(
        phase_meta=phase_meta,
        sensor_windows=sensor_windows,
        att_windows=att_windows,
        phases_to_evaluate=phases_to_evaluate,
        expected_imus=args.expected_imus,
        roll_err_threshold_deg=args.roll_err_threshold_deg,
        pitch_err_threshold_deg=args.pitch_err_threshold_deg,
    )

    out_csv_path = args.out_dir / "imu_flight_quality_1s_att_error.csv"
    excluded_csv_path = args.out_dir / "imu_flight_quality_1s_att_error_excluded_windows.csv"
    summary_json_path = args.out_dir / "imu_flight_quality_1s_att_error_summary.json"

    labelled.to_csv(out_csv_path, index=False)
    excluded.to_csv(excluded_csv_path, index=False)

    label_counts = {str(k): int(v) for k, v in labelled["quality_label"].value_counts().items()}
    bad_reason_counts = {str(k): int(v) for k, v in labelled["bad_reason"].value_counts().items()}
    excluded_counts = {str(k): int(v) for k, v in excluded["excluded_reason"].value_counts().items()}

    summary = {
        "bin_file": str(args.bin_file),
        "imu_csv": str(args.imu_csv),
        "out_dir": str(args.out_dir),
        "outputs": {
            "att_decoded_csv": str(att_csv_path),
            "labelled_csv": str(out_csv_path),
            "excluded_csv": str(excluded_csv_path),
        },
        "parameters": {
            "window_seconds": args.window_seconds,
            "phases_evaluated": phases_to_evaluate,
            "roll_err_threshold_deg": args.roll_err_threshold_deg,
            "pitch_err_threshold_deg": args.pitch_err_threshold_deg,
            "max_des_roll_rate_dps": args.max_des_roll_rate_dps,
            "max_des_pitch_rate_dps": args.max_des_pitch_rate_dps,
            "settle_seconds": args.settle_seconds,
            "min_steady_samples": args.min_steady_samples,
            "min_samples_per_imu": args.min_samples_per_imu,
            "phase_purity": args.phase_purity,
            "expected_imus": args.expected_imus,
        },
        "counts": {
            "att_rows_decoded": int(len(att)),
            "labelled_windows": int(len(labelled)),
            "excluded_windows": int(len(excluded)),
            "quality_label": label_counts,
            "bad_reason": bad_reason_counts,
            "excluded_reason": excluded_counts,
        },
        "leakage_note": (
            "Columns prefixed with 'att_' were used to derive quality_label/binary_label "
            "and MUST be excluded from model input features (X). Train models on imu0_*, "
            "imu1_*, imu2_* features only."
        ),
    }
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[5/5] Saved outputs")
    print(f"      Decoded ATT CSV : {att_csv_path}")
    print(f"      Labelled CSV    : {out_csv_path}")
    print(f"      Excluded CSV    : {excluded_csv_path}")
    print(f"      Summary JSON    : {summary_json_path}")

    print("\n=== LABEL SUMMARY ===")
    if labelled.empty:
        print("No eligible windows.")
    else:
        vc = labelled["quality_label"].value_counts()
        for k, v in vc.items():
            print(f"  {k:12s}: {v:5d} ({v / len(labelled) * 100:5.2f}%)")
        print("\n=== BAD REASON BREAKDOWN ===")
        for k, v in labelled["bad_reason"].value_counts().items():
            print(f"  {k:22s}: {v:5d}")
    print("\n=== EXCLUDED WINDOWS ===")
    if excluded.empty:
        print("  None")
    else:
        for k, v in excluded["excluded_reason"].value_counts().items():
            print(f"  {k:26s}: {v:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
