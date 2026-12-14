#!/usr/bin/env python3
"""Create 1-second GOOD_FLIGHT / BAD_FLIGHT pseudo-labels from 3 UAV IMUs.

Input expected from this repository:
    data/processed/imu_full_all_instances.csv

Method:
1. Split the log into non-overlapping 1-second windows.
2. Calculate gyroscope-change features separately for IMU 0, 1, and 2.
3. Learn robust, phase-specific anomaly thresholds for each IMU.
4. An IMU votes anomalous when at least 2 gyroscope metrics exceed their
   phase-specific thresholds.
5. Majority vote across the three IMUs: 2 or 3 anomaly votes = BAD_FLIGHT;
   0 or 1 anomaly vote = GOOD_FLIGHT. Thus, one anomalous IMU and two normal
   IMUs is labelled GOOD_FLIGHT.
6. Windows that cannot be assessed reliably (phase boundary, unselected
   phase, invalid/missing IMU, or insufficient threshold baseline) are saved
   to a separate excluded-windows CSV. They are not silently labelled GOOD.

IMPORTANT:
- These labels are rule-based pseudo-labels, not independently verified
  flight-quality ground truth. Validate representative BAD and GOOD windows.
- The current repository's IMU CSV does not include desired-vs-actual attitude
  (ATT) fields. This script detects unusual gyroscope behaviour, not confirmed
  deviation from the flight controller's intended direction.
- ArduPilot DataFlash IMU GyrX/Y/Z values are radians/second; exported angular
  rate metrics are converted to degrees/second.

Example:
    python label_uav_flight_quality_1s.py \
      --input data/processed/imu_full_all_instances.csv \
      --output data/processed/imu_flight_quality_1s.csv \
      --phase AIRBORNE_WINDOW

Dependencies: pandas, numpy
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Buat pseudo-label GOOD/BAD FLIGHT per 1 detik dari tiga IMU."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/imu_full_all_instances.csv"),
        help="CSV hasil ekstraksi IMU lengkap dari repository.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/imu_flight_quality_1s.csv"),
        help="Lokasi CSV hasil windowing dan labeling.",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=1.0,
        help="Durasi satu window dalam detik (default: 1.0).",
    )
    parser.add_argument(
        "--phase",
        action="append",
        dest="phases",
        default=None,
        help=(
            "Fase yang akan dinilai. Bisa diulang. Default hanya AIRBORNE_WINDOW. "
            "Contoh: --phase AIRBORNE_WINDOW --phase TAKEOFF_EVENT_WINDOW"
        ),
    )
    parser.add_argument(
        "--mad-multiplier",
        type=float,
        default=4.5,
        help="Pengali robust MAD untuk ambang anomali (default: 4.5).",
    )
    parser.add_argument(
        "--min-phase-windows",
        type=int,
        default=30,
        help="Minimum window per fase dan IMU untuk menghitung ambang.",
    )
    parser.add_argument(
        "--min-samples-per-imu",
        type=int,
        default=30,
        help="Minimum sampel sensor per IMU dalam satu window.",
    )
    parser.add_argument(
        "--phase-purity",
        type=float,
        default=0.80,
        help="Proporsi minimal sampel window yang harus berasal dari fase dominan.",
    )
    parser.add_argument(
        "--min-gyro-rad-s-for-axis-angle",
        type=float,
        default=0.05,
        help="Batas bawah laju gyro agar sudut antar-arah vektor gyro dihitung.",
    )
    parser.add_argument(
        "--expected-imus",
        type=int,
        default=3,
        help="Jumlah instance IMU yang diwajibkan (default: 3).",
    )
    return parser.parse_args()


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
        # If most values are identical, MAD can be zero. Use a high quantile
        # as a fallback while keeping a tiny tolerance above the median.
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

    # IMU GyrX/Y/Z are stored in rad/s; output metrics are converted to degrees.
    result["gyro_rate_p95_dps"] = float(np.quantile(gyro_norm, 0.95) * 180.0 / np.pi)

    dt = np.diff(gyro_times)
    valid_dt = (dt > 0) & (dt <= 0.10)  # allow occasional missed sample; reject large gaps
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

        # Magnitude of change in the 3D angular-velocity vector per second.
        gyro_delta = np.diff(gyro, axis=0)[valid_dt] / dt_valid[:, None]
        gyro_delta_norm = np.linalg.norm(gyro_delta, axis=1)
        result["gyro_delta_p95_dps2"] = float(
            np.quantile(gyro_delta_norm, 0.95) * 180.0 / np.pi
        )

        # Direction change between adjacent gyro vectors. Ignore near-zero vectors,
        # where direction is dominated by sensor noise.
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
        # For a clean phase window, only use records belonging to the dominant phase.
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
        # Axis-direction change can be undefined when gyro magnitude is near zero.
        # A sensor is therefore assessable when at least 2 indicators are available.
        result.at[idx, "thresholds_available"] = bool(available_metric_count >= 2)
        # At least 2 available gyro indicators must exceed their phase-specific limits.
        result.at[idx, "imu_anomaly_vote"] = bool(
            available_metric_count >= 2 and exceeded >= 2
        )

    return result


def assemble_one_row_per_second(
    phase_meta: pd.DataFrame,
    sensor_windows: pd.DataFrame,
    phases_to_evaluate: list[str],
    expected_imus: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, Any]] = []
    sensor_lookup = {
        (r.flight_id, int(r.window_id), int(r.imu_instance)): r
        for r in sensor_windows.itertuples(index=False)
    }

    for meta in phase_meta.itertuples(index=False):
        rec: dict[str, Any] = meta._asdict()
        valid_imu_votes: list[bool] = []
        valid_imu_count = 0
        enough_thresholds_for_all = True
        missing_or_invalid_imus: list[int] = []

        for imu in range(expected_imus):
            r = sensor_lookup.get((meta.flight_id, int(meta.window_id), imu))
            prefix = f"imu{imu}_"
            if r is None:
                rec[prefix + "sample_count"] = 0
                rec[prefix + "sensor_valid"] = False
                rec[prefix + "anomaly_vote"] = np.nan
                for metric in ALL_METRICS:
                    rec[prefix + metric] = np.nan
                enough_thresholds_for_all = False
                missing_or_invalid_imus.append(imu)
                continue

            rec[prefix + "sample_count"] = int(r.sample_count)
            rec[prefix + "sensor_valid"] = bool(r.sensor_valid)
            rec[prefix + "anomaly_vote"] = bool(r.imu_anomaly_vote) if bool(r.thresholds_available) else np.nan
            rec[prefix + "metric_exceed_count"] = int(r.metric_exceed_count)
            for metric in ALL_METRICS:
                rec[prefix + metric] = getattr(r, metric)

            if bool(r.sensor_valid):
                valid_imu_count += 1
            else:
                missing_or_invalid_imus.append(imu)
            if bool(r.thresholds_available):
                valid_imu_votes.append(bool(r.imu_anomaly_vote))
            else:
                enough_thresholds_for_all = False

        bad_votes = int(sum(valid_imu_votes))
        rec["valid_imu_count"] = valid_imu_count
        rec["bad_imu_votes"] = bad_votes
        rec["sensor_consensus"] = (
            "BAD_2_OR_MORE_IMUS_FLAGGED" if bad_votes >= 2
            else "GOOD_ONLY_1_IMU_FLAGGED" if bad_votes == 1
            else "GOOD_NO_IMUS_FLAGGED"
        )

        # Eligibility is handled separately from the binary class decision.
        # Never silently treat missing sensor data or an unavailable threshold
        # as evidence that the flight is good.
        if not bool(meta.phase_is_pure):
            exclusion_reason = "PHASE_TRANSITION_WINDOW"
        elif meta.phase not in phases_to_evaluate:
            exclusion_reason = "PHASE_NOT_SELECTED"
        elif valid_imu_count < expected_imus:
            exclusion_reason = "MISSING_OR_INVALID_IMU"
        elif not enough_thresholds_for_all:
            exclusion_reason = "INSUFFICIENT_PHASE_BASELINE"
        else:
            exclusion_reason = ""

        rec["excluded_reason"] = exclusion_reason
        if exclusion_reason:
            rec["quality_label"] = pd.NA
            rec["binary_label"] = np.nan
        else:
            # Majority voting: 2 or 3 anomalous IMUs => BAD; 0 or 1 => GOOD.
            label = "BAD_FLIGHT" if bad_votes >= 2 else "GOOD_FLIGHT"
            rec["quality_label"] = label
            rec["binary_label"] = 1 if label == "BAD_FLIGHT" else 0
        records.append(rec)

    all_windows = pd.DataFrame(records).sort_values(
        ["flight_id", "window_id"]
    ).reset_index(drop=True)
    labelled = all_windows[all_windows["excluded_reason"] == ""].copy()
    excluded = all_windows[all_windows["excluded_reason"] != ""].copy()
    return labelled, excluded


def main() -> int:
    args = parse_args()

    if args.window_seconds <= 0:
        raise ValueError("--window-seconds harus lebih besar dari 0.")
    if args.min_phase_windows < 5:
        raise ValueError("--min-phase-windows sebaiknya minimal 5.")
    if not 0 < args.phase_purity <= 1:
        raise ValueError("--phase-purity harus berada pada rentang (0, 1].")

    if not args.input.exists():
        raise FileNotFoundError(
            f"File input tidak ditemukan: {args.input}\n"
            "Jalankan converter BIN-to-CSV pada repository terlebih dahulu."
        )

    print(f"[1/6] Membaca dataset: {args.input}")
    raw = pd.read_csv(args.input)
    raw = validate_input(raw, expected_imus=args.expected_imus)
    raw = add_phase_and_time_columns(raw, args.window_seconds)

    phases_to_evaluate = args.phases or ["AIRBORNE_WINDOW"]
    missing_phases = sorted(set(phases_to_evaluate) - set(raw["phase"].unique()))
    if missing_phases:
        print(
            "[PERINGATAN] Fase berikut tidak ditemukan di dataset dan akan "
            f"diabaikan: {missing_phases}",
            file=sys.stderr,
        )
        phases_to_evaluate = [p for p in phases_to_evaluate if p in set(raw["phase"].unique())]

    found_imus = sorted(raw["imu_instance"].unique().tolist())
    print(f"      Total baris mentah : {len(raw):,}")
    print(f"      IMU instance       : {found_imus}")
    print(f"      Fase dinilai       : {phases_to_evaluate}")

    print("[2/6] Membuat fitur per 1 detik untuk setiap IMU")
    sensor_windows, phase_meta = build_one_second_sensor_table(
        raw,
        window_seconds=args.window_seconds,
        min_samples=args.min_samples_per_imu,
        phase_purity=args.phase_purity,
        min_gyro_rad_s_for_axis_angle=args.min_gyro_rad_s_for_axis_angle,
    )

    print("[3/6] Menghitung ambang anomali robust per fase dan IMU")
    thresholds, threshold_table = fit_phase_thresholds(
        sensor_windows,
        phases_to_evaluate=phases_to_evaluate,
        expected_imus=args.expected_imus,
        min_phase_windows=args.min_phase_windows,
        mad_multiplier=args.mad_multiplier,
    )

    print("[4/6] Memberikan voting anomali dari ketiga IMU")
    sensor_windows = apply_sensor_votes(
        sensor_windows,
        thresholds=thresholds,
        phases_to_evaluate=phases_to_evaluate,
        expected_imus=args.expected_imus,
    )
    output, excluded = assemble_one_row_per_second(
        phase_meta,
        sensor_windows,
        phases_to_evaluate=phases_to_evaluate,
        expected_imus=args.expected_imus,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    excluded_path = args.output.with_name(args.output.stem + "_excluded_windows.csv")
    excluded.to_csv(excluded_path, index=False)

    threshold_path = args.output.with_name(args.output.stem + "_thresholds.json")
    with threshold_path.open("w", encoding="utf-8") as f:
        json.dump({
            "input_file": str(args.input),
            "output_file": str(args.output),
            "window_seconds": args.window_seconds,
            "phases_evaluated": phases_to_evaluate,
            "mad_multiplier": args.mad_multiplier,
            "min_phase_windows": args.min_phase_windows,
            "min_samples_per_imu": args.min_samples_per_imu,
            "phase_purity": args.phase_purity,
            "expected_imus": args.expected_imus,
            "thresholds": thresholds,
            "method_note": (
                "Pseudo-label berbasis outlier gyro per fase. Ambang dihitung "
                "dari median + MAD; setiap IMU memberi suara anomali jika "
                "minimal 2 indikator gyro melewati threshold. Majority voting: "
                "BAD jika minimal 2 dari 3 IMU anomali; GOOD jika 0 atau 1 "
                "IMU anomali. Window yang tidak layak dinilai disimpan terpisah."
            ),
        }, f, indent=2, allow_nan=True)

    threshold_csv_path = args.output.with_name(args.output.stem + "_thresholds.csv")
    threshold_table.to_csv(threshold_csv_path, index=False)

    print("[5/6] Menyimpan hasil")
    print(f"      Dataset berlabel : {args.output}")
    print(f"      Window dikecualikan: {excluded_path}")
    print(f"      Threshold JSON  : {threshold_path}")
    print(f"      Threshold CSV   : {threshold_csv_path}")

    print("[6/6] Ringkasan label biner")
    if output.empty:
        print("Tidak ada window yang memenuhi syarat untuk diberi label.")
    else:
        print(output["quality_label"].value_counts(dropna=False).to_string())
        print("\nDistribusi label per fase:")
        print(pd.crosstab(output["phase"], output["quality_label"]).to_string())
    print("\nAlasan window dikecualikan:")
    if excluded.empty:
        print("Tidak ada window yang dikecualikan.")
    else:
        print(excluded["excluded_reason"].value_counts(dropna=False).to_string())
    print(
        "\nAturan voting: 0/1 IMU anomali = GOOD_FLIGHT; "
        "2/3 IMU anomali = BAD_FLIGHT. Kolom quality_label pada dataset "
        "utama hanya berisi dua kelas tersebut. Window yang tidak layak "
        "dinilai berada di file excluded terpisah. Pseudo-label tetap perlu "
        "dijelaskan dan divalidasi dalam laporan."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
