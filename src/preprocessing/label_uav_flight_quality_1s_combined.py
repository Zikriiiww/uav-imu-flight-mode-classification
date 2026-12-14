#!/usr/bin/env python3
"""Combine lowered-MAD IMU gyro anomaly voting with ATT steady-command error.

A 1-second window is labeled BAD_FLIGHT if EITHER:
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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from label_uav_flight_quality_1s_any_imu import (  # noqa: E402
    ALL_METRICS,
    GYRO_METRICS,
    add_phase_and_time_columns,
    apply_sensor_votes,
    build_one_second_sensor_table,
    fit_phase_thresholds,
    validate_input,
)
from label_uav_flight_quality_1s_att_error import (  # noqa: E402
    aggregate_att_windows,
    decode_and_prepare_att,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Label 1-second UAV windows as GOOD_FLIGHT / BAD_FLIGHT by "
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
            rec["quality_label"] = "BAD_FLIGHT" if is_bad else "GOOD_FLIGHT"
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
