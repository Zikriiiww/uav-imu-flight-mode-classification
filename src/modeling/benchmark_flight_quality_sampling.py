#!/usr/bin/env python3
"""Benchmark flight-quality classifiers under chronological 80/20 split.

Compares 4 imbalance strategies (applied to the TRAINING split only):
  1. baseline           : no class weights, no oversampling
  2. class_weight       : balanced class/sample weights
  3. random_oversample  : random duplication of NOT_STABLE rows in train to 50/50
  4. smote_oversample   : k-NN synthetic minority oversampling (SMOTE, k=5) in train to 50/50

Input features (X):
  18 raw 1-second IMU signal features across IMU 0, 1, 2 ONLY.
  All label-derivation columns (att_*, *_anomaly_vote, *_metric_exceed_count,
  bad_imu_votes, bad_source, etc.) are strictly excluded from X.

Example:
    uv run python src/modeling/benchmark_flight_quality_sampling.py \
      --input data/processed_combined/imu_flight_quality_1s_combined.csv \
      --out-dir data/processed_combined
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


IMU_SIGNAL_METRICS = [
    "rotation_path_deg",
    "gyro_rate_p95_dps",
    "gyro_delta_p95_dps2",
    "gyro_axis_change_p95_deg",
    "accel_norm_std_ms2",
    "accel_norm_p95_ms2",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed_combined/imu_flight_quality_1s_combined.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed_combined"),
    )
    parser.add_argument("--train-frac", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def random_oversample(
    X: np.ndarray, y: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_maj = np.where(y == 0)[0]
    idx_min = np.where(y == 1)[0]
    n_needed = len(idx_maj) - len(idx_min)
    if n_needed <= 0 or len(idx_min) == 0:
        return X, y
    extra = rng.choice(idx_min, size=n_needed, replace=True)
    idx = np.concatenate([idx_maj, idx_min, extra])
    rng.shuffle(idx)
    return X[idx], y[idx]


def smote_oversample(
    X: np.ndarray, y: np.ndarray, seed: int, k: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Minimal k-NN SMOTE operating on imputed/standardized train features."""
    rng = np.random.default_rng(seed)
    idx_maj = np.where(y == 0)[0]
    idx_min = np.where(y == 1)[0]
    n_needed = len(idx_maj) - len(idx_min)
    if n_needed <= 0 or len(idx_min) < 2:
        return X, y

    X_min = X[idx_min]
    scaler = StandardScaler()
    X_min_scaled = scaler.fit_transform(X_min)

    k_eff = min(k, len(idx_min) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_min_scaled)
    _, neighbors = nn.kneighbors(X_min_scaled)
    neighbors = neighbors[:, 1:]  # exclude self

    base_choices = rng.integers(0, len(idx_min), size=n_needed)
    nbr_cols = rng.integers(0, k_eff, size=n_needed)
    nbr_choices = neighbors[base_choices, nbr_cols]
    alphas = rng.uniform(0.0, 1.0, size=(n_needed, 1))

    X_syn = X_min[base_choices] + alphas * (X_min[nbr_choices] - X_min[base_choices])
    y_syn = np.ones(n_needed, dtype=y.dtype)

    X_out = np.vstack([X, X_syn])
    y_out = np.concatenate([y, y_syn])
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def build_models(strategy: str, seed: int) -> dict[str, Any]:
    cw = "balanced" if strategy == "class_weight" else None
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight=cw,
            random_state=seed,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            class_weight=cw,
            random_state=seed,
        ),
    }


def main() -> int:
    args = parse_args()
    df = pd.read_csv(args.input).sort_values("window_id").reset_index(drop=True)

    feature_cols = [
        f"imu{imu}_{metric}"
        for imu in range(3)
        for metric in IMU_SIGNAL_METRICS
        if f"imu{imu}_{metric}" in df.columns
    ]
    if not feature_cols:
        raise ValueError("No IMU feature columns found.")

    X_raw = df[feature_cols].to_numpy(dtype=float)
    y = df["binary_label"].astype(int).to_numpy()

    split_idx = int(len(df) * args.train_frac)
    X_train_raw, X_test_raw = X_raw[:split_idx], X_raw[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Fit imputer strictly on train
    imputer = SimpleImputer(strategy="median")
    X_train_base = imputer.fit_transform(X_train_raw)
    X_test = imputer.transform(X_test_raw)

    print(f"Dataset        : {args.input} ({len(df)} windows, {len(feature_cols)} IMU features)")
    print(
        f"Chrono Train   : {len(y_train)} rows "
        f"(STABLE={(y_train == 0).sum()}, NOT_STABLE={(y_train == 1).sum()}, "
        f"NOT_STABLE%={(y_train == 1).mean() * 100:.2f}%)"
    )
    print(
        f"Chrono Test    : {len(y_test)} rows "
        f"(STABLE={(y_test == 0).sum()}, NOT_STABLE={(y_test == 1).sum()}, "
        f"NOT_STABLE%={(y_test == 1).mean() * 100:.2f}%)"
    )
    print(
        f"Split boundary : train window_id <= {int(df.loc[split_idx - 1, 'window_id'])}, "
        f"test window_id >= {int(df.loc[split_idx, 'window_id'])}\n"
    )

    strategies = ["baseline", "class_weight", "random_oversample", "smote_oversample"]
    rows: list[dict[str, Any]] = []

    for strategy in strategies:
        if strategy == "random_oversample":
            X_tr, y_tr = random_oversample(X_train_base, y_train, seed=args.seed)
        elif strategy == "smote_oversample":
            X_tr, y_tr = smote_oversample(X_train_base, y_train, seed=args.seed)
        else:
            X_tr, y_tr = X_train_base, y_train

        models = build_models(strategy, seed=args.seed)
        for model_name, model in models.items():
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

            rows.append({
                "model": model_name,
                "strategy": strategy,
                "train_n": int(len(y_tr)),
                "train_bad": int((y_tr == 1).sum()),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision_bad": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall_bad": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1_bad": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_prob)),
                "pr_auc": float(average_precision_score(y_test, y_prob)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            })

    res_df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "benchmark_sampling_results.csv"
    json_out = args.out_dir / "benchmark_sampling_results.json"
    res_df.to_csv(csv_out, index=False)
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "input": str(args.input),
                "feature_cols": feature_cols,
                "train_rows": int(len(y_train)),
                "test_rows": int(len(y_test)),
                "train_bad": int((y_train == 1).sum()),
                "test_bad": int((y_test == 1).sum()),
                "results": rows,
            },
            f,
            indent=2,
        )

    display_cols = [
        "model", "strategy", "precision_bad", "recall_bad", "f1_bad", "pr_auc", "roc_auc", "fp", "fn", "tp"
    ]
    print(res_df[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved: {csv_out}")
    print(f"Saved: {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
