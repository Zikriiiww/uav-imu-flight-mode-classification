#!/usr/bin/env python3
"""Decode an ArduPilot DataFlash .BIN and build reusable IMU CSV datasets.

The script keeps every IMU record and both IMU instances. It forward-fills
MODE, ARM and STAT state from the most recent event at or before each IMU
sample. The final ARM interval containing the selected Mission: Takeoff
message is marked as the focus interval. A STAT.isFlying 1->0 transition is
exported only as a *candidate* touchdown, not physical ground truth.

Usage:
  python src/pipeline/build_dataset_from_bin.py path/to/flight.bin --out-dir data/processed --interim-dir data/interim
"""
from __future__ import annotations
import argparse
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FMT_TYPES = {
    "a": "64s", "b": "b", "B": "B", "h": "h", "H": "H",
    "i": "i", "I": "I", "f": "f", "n": "i", "N": "16s",
    "Z": "64s", "c": "h", "C": "H", "e": "i", "E": "I",
    "L": "i", "M": "B", "q": "q", "Q": "Q", "d": "d",
}
MODE_MAP = {5: "FBWA", 10: "AUTO", 11: "RTL"}


def clean_value(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return value.split(b"\0", 1)[0].decode("utf-8", "replace").strip()
    return value


def decode_dataflash(path: Path) -> tuple[dict[str, list[dict]], Counter]:
    raw = path.read_bytes()
    definitions: dict[int, tuple[int, str, str, str]] = {}
    i = 0
    while i <= len(raw) - 89:
        if raw[i:i+2] == b"\xA3\x95" and raw[i+2] == 0x80:
            payload = raw[i+3:i+89]
            msg_id, msg_len = payload[0], payload[1]
            name = clean_value(payload[2:6])
            fmt = clean_value(payload[6:22])
            columns = clean_value(payload[22:86])
            if fmt and all(ch in FMT_TYPES for ch in fmt):
                definitions[msg_id] = (msg_len, name, fmt, columns)
            i += 89
        else:
            i += 1

    decoded: dict[str, list[dict]] = defaultdict(list)
    counts: Counter = Counter()
    malformed = 0
    i = 0
    while i <= len(raw) - 3:
        if raw[i:i+2] != b"\xA3\x95":
            i += 1
            continue
        msg_id = raw[i+2]
        definition = definitions.get(msg_id)
        if definition is None:
            i += 1
            continue
        msg_len, name, fmt, columns = definition
        if msg_len < 3 or i + msg_len > len(raw):
            malformed += 1
            i += 1
            continue
        try:
            parser = struct.Struct("<" + "".join(FMT_TYPES[ch] for ch in fmt))
            if parser.size + 3 > msg_len:
                malformed += 1
                i += 1
                continue
            values = parser.unpack(raw[i+3:i+3+parser.size])
            row = {key: clean_value(value) for key, value in zip(columns.split(","), values)}
            decoded[name].append(row)
            counts[name] += 1
            i += msg_len
        except (KeyError, struct.error, ValueError):
            malformed += 1
            i += 1
    counts["_malformed_skipped"] = malformed
    counts["_fmt_definitions"] = len(definitions)
    counts["_source_bytes"] = len(raw)
    return decoded, counts


def asof_values(sample_times: np.ndarray, events: pd.DataFrame, time_col: str, value_col: str,
                default: Any = np.nan) -> np.ndarray:
    if events.empty or time_col not in events or value_col not in events:
        return np.full(len(sample_times), default, dtype=object)
    e = events[[time_col, value_col]].copy()
    e[time_col] = pd.to_numeric(e[time_col], errors="coerce")
    e = e.dropna(subset=[time_col]).sort_values(time_col).drop_duplicates(time_col, keep="last")
    if e.empty:
        return np.full(len(sample_times), default, dtype=object)
    idx = np.searchsorted(e[time_col].to_numpy(dtype=np.int64), sample_times, side="right") - 1
    vals = e[value_col].to_numpy()
    out = np.full(len(sample_times), default, dtype=object)
    valid = idx >= 0
    out[valid] = vals[idx[valid]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bin_file", type=Path)
    ap.add_argument(
    "--out-dir",
    type=Path,
    default=Path("data/processed")
    )
    ap.add_argument("--flight-id", default=None, help="ID unik penerbangan/log; default: nama file BIN tanpa ekstensi")
    args = ap.parse_args()
    if not args.bin_file.exists():
        raise FileNotFoundError(args.bin_file)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    flight_id = args.flight_id or args.bin_file.stem

    decoded, record_counts = decode_dataflash(args.bin_file)
    imu = pd.DataFrame(decoded.get("IMU", []))
    mode = pd.DataFrame(decoded.get("MODE", []))
    arm = pd.DataFrame(decoded.get("ARM", []))
    stat = pd.DataFrame(decoded.get("STAT", []))
    msg = pd.DataFrame(decoded.get("MSG", []))
    if imu.empty:
        raise RuntimeError("Tidak ada record IMU yang berhasil didekode.")
    required = ["TimeUS", "I", "GyrX", "GyrY", "GyrZ", "AccX", "AccY", "AccZ"]
    missing = [c for c in required if c not in imu.columns]
    if missing:
        raise RuntimeError(f"Kolom IMU tidak ditemukan: {missing}")

    imu["TimeUS"] = pd.to_numeric(imu["TimeUS"], errors="coerce")
    imu = imu.dropna(subset=["TimeUS"]).copy()
    imu["TimeUS"] = imu["TimeUS"].astype("int64")
    imu = imu.sort_values(["TimeUS", "I"]).reset_index(drop=True)
    ts = imu["TimeUS"].to_numpy(dtype=np.int64)
    log_start = int(ts.min())

    # Save source event tables for traceability.


    mode_num = pd.to_numeric(pd.Series(asof_values(ts, mode, "TimeUS", "ModeNum")), errors="coerce")
    labels = mode_num.map(lambda x: MODE_MAP.get(int(x), f"MODE_{int(x)}") if pd.notna(x) else "UNKNOWN")
    arm_state = pd.to_numeric(pd.Series(asof_values(ts, arm, "TimeUS", "ArmState", 0)), errors="coerce").fillna(0).astype(int)
    flying_state = pd.to_numeric(pd.Series(asof_values(ts, stat, "TimeUS", "isFlying", 0)), errors="coerce").fillna(0).astype(int)

    # Resolve a takeoff marker from MSG text. It is a log marker, not exact wheels-off time.
    takeoff_event = None
    takeoff_candidates = []
    firmware_name = None
    if not msg.empty and "TimeUS" in msg:
        msg_col = next((c for c in msg.columns if c.lower() in {"message", "msg"}), None)
        if msg_col:
            for _, row in msg.iterrows():
                text = str(clean_value(row[msg_col]))
                if firmware_name is None and re.search(r"Ardu(?:Plane|Copter|Rover)\s+V[0-9.]+", text, re.I):
                    firmware_name = text
                if re.search(r"Mission:\s*\d+\s+Takeoff", text, re.I):
                    takeoff_candidates.append((int(row["TimeUS"]), text))

    # ARM intervals from state changes.
    arm_intervals = []
    if not arm.empty and {"TimeUS", "ArmState"}.issubset(arm.columns):
        a = arm[["TimeUS", "ArmState"]].copy().sort_values("TimeUS")
        active = False
        start = None
        for _, row in a.iterrows():
            t, state = int(row.TimeUS), int(row.ArmState)
            if state == 1 and not active:
                start, active = t, True
            elif state == 0 and active:
                arm_intervals.append((start, t))
                start, active = None, False
        if active and start is not None:
            arm_intervals.append((start, int(ts.max())))

    # Select the takeoff message inside the final ARM interval when several
    # missions/takeoff messages exist in the same BIN. This log has repeated
    # mission messages; choosing the first one would select a different sortie.
    matching_takeoffs = [ev for ev in takeoff_candidates
                         if any(a <= ev[0] <= b for a, b in arm_intervals)]
    if matching_takeoffs:
        takeoff_event = matching_takeoffs[-1]
    elif takeoff_candidates:
        takeoff_event = takeoff_candidates[-1]

    # Focus is the armed interval containing the selected takeoff message.
    focus_interval = None
    if takeoff_event:
        focus_interval = next(((a, b) for a, b in arm_intervals if a <= takeoff_event[0] <= b), None)

    # Candidate touchdown: first STAT isFlying 1->0 transition after takeoff.
    flying_on = None
    touchdown_candidate = None
    if not stat.empty and {"TimeUS", "isFlying"}.issubset(stat.columns):
        s = stat[["TimeUS", "isFlying"]].copy().sort_values("TimeUS")
        s["isFlying"] = pd.to_numeric(s["isFlying"], errors="coerce")
        prev = None
        for _, row in s.iterrows():
            if pd.isna(row.isFlying):
                continue
            state, t = int(row.isFlying), int(row.TimeUS)
            if takeoff_event and t < takeoff_event[0]:
                prev = state
                continue
            if prev is not None and prev == 0 and state == 1 and flying_on is None:
                flying_on = t
            if prev == 1 and state == 0 and flying_on is not None and touchdown_candidate is None:
                touchdown_candidate = t
                break
            prev = state

    full = pd.DataFrame({
        "flight_id": flight_id,
        "timestamp_us": ts,
        "time_seconds_from_log_start": (ts - log_start) / 1_000_000.0,
        "imu_instance": pd.to_numeric(imu["I"], errors="coerce").astype(int),
        "gyr_x": pd.to_numeric(imu["GyrX"], errors="coerce"),
        "gyr_y": pd.to_numeric(imu["GyrY"], errors="coerce"),
        "gyr_z": pd.to_numeric(imu["GyrZ"], errors="coerce"),
        "acc_x": pd.to_numeric(imu["AccX"], errors="coerce"),
        "acc_y": pd.to_numeric(imu["AccY"], errors="coerce"),
        "acc_z": pd.to_numeric(imu["AccZ"], errors="coerce"),
        "mode_num": mode_num,
        "mode_label": labels.astype(str),
        "is_armed": arm_state,
        "is_flying_stat": flying_state,
    })
    full["flight_period"] = np.where(full.is_armed == 0, "DISARMED", "ARMED_OTHER_PERIOD")
    full["is_focus_flight"] = 0
    if focus_interval:
        a, b = focus_interval
        mask = full.timestamp_us.between(a, b)
        full.loc[mask, "flight_period"] = "FOCUS_FLIGHT_ARMED"
        full.loc[mask, "is_focus_flight"] = 1
    full["critical_window"] = "OUTSIDE_CRITICAL_WINDOWS"
    if takeoff_event:
        t = takeoff_event[0]
        full.loc[full.timestamp_us.between(t - 10_000_000, t, inclusive="left"), "critical_window"] = "PRE_TAKEOFF_10S"
        if flying_on:
            full.loc[full.timestamp_us.between(t, flying_on, inclusive="left"), "critical_window"] = "TAKEOFF_EVENT_WINDOW"
    if flying_on and touchdown_candidate:
        full.loc[full.timestamp_us.between(flying_on, touchdown_candidate, inclusive="both"), "critical_window"] = "AIRBORNE_WINDOW"
    if touchdown_candidate:
        full.loc[full.timestamp_us.between(touchdown_candidate, touchdown_candidate + 10_000_000, inclusive="right"), "critical_window"] = "POST_TOUCHDOWN_10S"
    full["gyro_magnitude"] = np.sqrt(full.gyr_x**2 + full.gyr_y**2 + full.gyr_z**2)
    full["accel_magnitude"] = np.sqrt(full.acc_x**2 + full.acc_y**2 + full.acc_z**2)
    full = full.sort_values(["timestamp_us", "imu_instance"]).reset_index(drop=True)

        # ============================================================
    # SAVE FULL FLIGHT DATASET
    # ============================================================

    # Sort all IMU records by timestamp and instance
    full = full.sort_values(
        ["timestamp_us", "imu_instance"]
    ).reset_index(drop=True)

    # Output file
    output_file = args.out_dir / "imu_full_flight.csv"

    # Save only one complete flight dataset
    full.to_csv(
        output_file,
        index=False
    )

    # ============================================================
    # FINAL REPORT
    # ============================================================

    print("\n" + "=" * 60)
    print("FULL UAV FLIGHT DATASET GENERATED")
    print("=" * 60)

    print(f"Flight ID       : {flight_id}")
    print(f"Source File     : {args.bin_file.name}")
    print(f"Total IMU Rows  : {len(full):,}")
    print(f"Total Columns   : {len(full.columns)}")

    print("\nIMU Instance Distribution:")
    print(full["imu_instance"].value_counts().sort_index())

    print("\nFlight Mode Distribution:")
    print(full["mode_label"].value_counts())

    print("\nFlight Period Distribution:")
    print(full["flight_period"].value_counts())

    print("\nCritical Window Distribution:")
    print(full["critical_window"].value_counts())

    print("\nDataset Duration:")
    print(
        f"{full['time_seconds_from_log_start'].max():.2f} seconds"
    )

    print("\nOutput File:")
    print(output_file.resolve())

    print("\nDataset Preview:")
    print(full.head())

    print("\nSUCCESS: Only one full-flight CSV has been generated.")
    print("=" * 60)


if __name__ == "__main__":
    main()

