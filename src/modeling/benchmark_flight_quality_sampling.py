#!/usr/bin/env python3
"""Train and evaluate a PySpark MLlib RandomForest flight-quality classifier.

Uses a chronological 80/20 split on the 18 raw 1-second IMU signal features
across IMU 0, 1, and 2 with no imbalance compensation (baseline).
All label-derivation columns (att_*, *_anomaly_vote, *_metric_exceed_count,
bad_imu_votes, bad_source, etc.) are strictly excluded from X.

Example:
    docker compose exec spark-master /opt/spark/bin/spark-submit \
      --master spark://spark-master:7077 \
      /workspace/src/modeling/benchmark_flight_quality_sampling.py \
      --input hdfs://namenode:9000/uav-imu/processed/feature_engineered/labelled_csv \
      --output hdfs://namenode:9000/uav-imu/processed/modeling/rf_baseline \
      --overwrite
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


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
        required=True,
        help="Input CSV or Parquet dataset path (HDFS or local).",
    )
    parser.add_argument(
        "--input-format",
        choices=["auto", "csv", "parquet"],
        default="auto",
        help="Input dataset format (default: auto-detect from path).",
    )
    parser.add_argument(
        "--output",
        "--out-dir",
        dest="output",
        default=None,
        help="Optional output directory (HDFS or local) for CSV/JSON metrics and predictions.",
    )
    parser.add_argument(
        "--plots-dir",
        default=None,
        help=(
            "Optional local directory to save evaluation graphs (PNG). "
            "If omitted and --output is a local path, defaults to <output>/plots."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output directories.",
    )
    parser.add_argument("--train-frac", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rf-trees", type=int, default=100)
    return parser.parse_args()


def load_dataset(spark: SparkSession, input_path: str, input_format: str) -> DataFrame:
    fmt = input_format.lower()
    if fmt == "auto":
        tail = input_path.rstrip("/").lower().rsplit("/", 1)[-1]
        fmt = "parquet" if (tail.endswith(".parquet") or "parquet" in tail) else "csv"

    if fmt == "parquet":
        return spark.read.parquet(input_path)
    return (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(input_path)
    )


def evaluate_predictions(preds: DataFrame) -> dict[str, Any]:
    roc_eval = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    pr_eval = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR",
    )
    roc_auc = float(roc_eval.evaluate(preds))
    pr_auc = float(pr_eval.evaluate(preds))

    cm = preds.agg(
        F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("fn"),
        F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("tp"),
    ).collect()[0]

    tn = int(cm["tn"] or 0)
    fp = int(cm["fp"] or 0)
    fn = int(cm["fn"] or 0)
    tp = int(cm["tp"] or 0)

    total = tn + fp + fn + tp
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "precision_bad": float(precision),
        "recall_bad": float(recall),
        "f1_bad": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def format_results_table(rows: list[dict[str, Any]]) -> str:
    cols = [
        ("model", "s"),
        ("accuracy", ".4f"),
        ("precision_bad", ".4f"),
        ("recall_bad", ".4f"),
        ("f1_bad", ".4f"),
        ("pr_auc", ".4f"),
        ("roc_auc", ".4f"),
        ("tn", "d"),
        ("fp", "d"),
        ("fn", "d"),
        ("tp", "d"),
    ]
    formatted = [[format(row[name], fmt) for name, fmt in cols] for row in rows]
    headers = [name for name, _ in cols]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in formatted))
        for i in range(len(cols))
    ]
    lines = ["  ".join(headers[i].rjust(widths[i]) for i in range(len(cols)))]
    for r in formatted:
        lines.append("  ".join(r[i].rjust(widths[i]) for i in range(len(cols))))
    return "\n".join(lines)


def _is_remote_uri(path: str) -> bool:
    return "://" in path and not path.startswith("file://")


def _compute_roc_pr_curves(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ROC (fpr, tpr) and PR (recall, precision) curves using NumPy."""
    order = np.argsort(-y_score, kind="mergesort")
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]

    # Only evaluate at indices where score changes (handles ties identically to sklearn)
    distinct_idx = np.where(np.diff(y_score_sorted))[0]
    threshold_idx = np.r_[distinct_idx, y_true_sorted.size - 1]

    tps = np.cumsum(y_true_sorted)[threshold_idx].astype(float)
    fps = (1 + threshold_idx - tps).astype(float)

    total_pos = float(y_true_sorted.sum())
    total_neg = float(y_true_sorted.size - total_pos)

    # ROC curve
    tpr = np.r_[0.0, tps / total_pos] if total_pos > 0 else np.array([0.0, 1.0])
    fpr = np.r_[0.0, fps / total_neg] if total_neg > 0 else np.array([0.0, 1.0])

    # PR curve
    if total_pos > 0:
        recall = np.r_[0.0, tps / total_pos]
        precision = np.r_[1.0, tps / np.maximum(tps + fps, 1.0)]
    else:
        recall = np.array([0.0, 1.0])
        precision = np.array([1.0, 0.0])

    return fpr, tpr, recall, precision


def generate_plots(
    plots_dir: Path,
    metrics: dict[str, Any],
    window_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    feature_cols: list[str],
    feature_importances: np.ndarray,
) -> list[Path]:
    """Generate and save evaluation plots as PNG files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })

    # 1. Confusion Matrix
    cm = np.array(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
        dtype=int,
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Window Count")

    labels = ["STABLE (0)", "NOT_STABLE (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=8)
    ax.set_ylabel("Actual Label", fontweight="bold", labelpad=8)
    ax.set_title(
        "Confusion Matrix — RandomForest Baseline\n"
        f"Acc={metrics['accuracy']:.3f}  |  Prec={metrics['precision_bad']:.3f}  |  "
        f"Rec={metrics['recall_bad']:.3f}  |  F1={metrics['f1_bad']:.3f}",
        fontsize=11,
        pad=12,
    )

    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#1f2937"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]}\n{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    cm_path = plots_dir / "confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(cm_path)

    # 2. ROC & Precision-Recall Curves
    fpr, tpr, recall, precision = _compute_roc_pr_curves(y_true, y_score)
    prevalence = float(y_true.mean()) if y_true.size > 0 else 0.0

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    ax_roc.plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"RandomForest (AUC = {metrics['roc_auc']:.4f})")
    ax_roc.plot([0, 1], [0, 1], color="#9ca3af", lw=1.2, linestyle="--", label="Random (AUC = 0.5000)")
    ax_roc.fill_between(fpr, tpr, alpha=0.12, color="#2563eb")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("ROC Curve", fontweight="bold")
    ax_roc.grid(True, linestyle=":", alpha=0.5)
    ax_roc.legend(loc="lower right", frameon=True)

    ax_pr.step(
        recall,
        precision,
        where="post",
        color="#dc2626",
        lw=2.2,
        label=f"RandomForest (PR-AUC = {metrics['pr_auc']:.4f})",
    )
    ax_pr.axhline(
        prevalence,
        color="#9ca3af",
        lw=1.2,
        linestyle="--",
        label=f"Baseline prevalence ({prevalence:.3f})",
    )
    ax_pr.fill_between(recall, precision, step="post", alpha=0.12, color="#dc2626")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.02)
    ax_pr.set_xlabel("Recall (NOT_STABLE)")
    ax_pr.set_ylabel("Precision (NOT_STABLE)")
    ax_pr.set_title("Precision-Recall Curve", fontweight="bold")
    ax_pr.grid(True, linestyle=":", alpha=0.5)
    ax_pr.legend(loc="lower left", frameon=True)

    fig.suptitle("RandomForest Classifier — ROC & Precision-Recall Curves", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    curves_path = plots_dir / "roc_pr_curves.png"
    fig.savefig(curves_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(curves_path)

    # 3. Feature Importances
    order = np.argsort(feature_importances)
    sorted_names = [feature_cols[i] for i in order]
    sorted_vals = feature_importances[order]

    imu_palette = {"imu0": "#2563eb", "imu1": "#059669", "imu2": "#d97706"}
    bar_colors = [imu_palette.get(name.split("_", 1)[0], "#6b7280") for name in sorted_names]

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    y_pos = np.arange(len(sorted_names))
    bars = ax.barh(y_pos, sorted_vals, color=bar_colors, edgecolor="none", height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names, fontsize=9)
    ax.set_xlabel("Gini Feature Importance", fontweight="bold")
    ax.set_title("RandomForest Feature Importances (18 Raw IMU Features)", fontweight="bold", pad=10)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)

    max_val = float(sorted_vals.max()) if sorted_vals.size > 0 else 1.0
    ax.set_xlim(0, max_val * 1.18)
    for bar, val in zip(bars, sorted_vals):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#374151",
        )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2563eb", label="IMU 0"),
        Patch(facecolor="#059669", label="IMU 1"),
        Patch(facecolor="#d97706", label="IMU 2"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", title="Sensor", frameon=True)

    fig.tight_layout()
    fi_path = plots_dir / "feature_importances.png"
    fig.savefig(fi_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(fi_path)

    # 4. Predicted Probability Distribution & Chronological Test Timeline
    fig, (ax_hist, ax_time) = plt.subplots(
        2, 1, figsize=(11.5, 7.2), gridspec_kw={"height_ratios": [1.0, 1.35]}
    )

    bins = np.linspace(0.0, 1.0, 26)
    ax_hist.hist(
        y_score[y_true == 0],
        bins=bins,
        alpha=0.65,
        color="#2563eb",
        label=f"Actual STABLE (n={(y_true == 0).sum()})",
        edgecolor="white",
    )
    ax_hist.hist(
        y_score[y_true == 1],
        bins=bins,
        alpha=0.65,
        color="#dc2626",
        label=f"Actual NOT_STABLE (n={(y_true == 1).sum()})",
        edgecolor="white",
    )
    ax_hist.axvline(0.5, color="#111827", linestyle="--", lw=1.4, label="Decision threshold (0.50)")
    ax_hist.set_xlabel("Predicted Probability P(NOT_STABLE)")
    ax_hist.set_ylabel("Window Count")
    ax_hist.set_title("Predicted Probability Distribution by Actual Class", fontweight="bold")
    ax_hist.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_hist.legend(loc="upper center", frameon=True)

    # Chronological timeline on test windows
    ax_time.plot(
        window_ids,
        y_score,
        color="#374151",
        lw=1.3,
        alpha=0.85,
        label="P(NOT_STABLE)",
        zorder=2,
    )
    ax_time.axhline(0.5, color="#111827", linestyle="--", lw=1.2, alpha=0.8)

    # Shade actual NOT_STABLE windows
    bad_mask = y_true == 1
    if np.any(bad_mask):
        ax_time.fill_between(
            window_ids,
            0.0,
            1.0,
            where=bad_mask,
            color="#fca5a5",
            alpha=0.35,
            step="mid",
            label="Actual NOT_STABLE window",
            zorder=1,
        )

    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    if np.any(fp_mask):
        ax_time.scatter(
            window_ids[fp_mask],
            y_score[fp_mask],
            color="#f59e0b",
            edgecolor="#78350f",
            s=42,
            marker="^",
            zorder=4,
            label=f"False Positive (n={fp_mask.sum()})",
        )
    if np.any(fn_mask):
        ax_time.scatter(
            window_ids[fn_mask],
            y_score[fn_mask],
            color="#dc2626",
            edgecolor="#7f1d1d",
            s=42,
            marker="v",
            zorder=4,
            label=f"False Negative (n={fn_mask.sum()})",
        )

    ax_time.set_ylim(-0.04, 1.04)
    ax_time.set_xlabel("Chronological Test Window ID (1s windows)")
    ax_time.set_ylabel("P(NOT_STABLE)")
    ax_time.set_title("Chronological Test-Set Predictions & Misclassifications", fontweight="bold")
    ax_time.grid(True, linestyle=":", alpha=0.5)
    ax_time.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)

    fig.tight_layout()
    timeline_path = plots_dir / "prediction_timeline.png"
    fig.savefig(timeline_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(timeline_path)

    return saved


def main() -> int:
    args = parse_args()

    spark = (
        SparkSession.builder
        .appName("UAV-IMU-Flight-Quality-RandomForest")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        raw_df = load_dataset(spark, args.input, args.input_format)

        feature_cols = [
            f"imu{imu}_{metric}"
            for imu in range(3)
            for metric in IMU_SIGNAL_METRICS
            if f"imu{imu}_{metric}" in raw_df.columns
        ]
        if not feature_cols:
            raise ValueError("No IMU feature columns found.")
        if "binary_label" not in raw_df.columns or "window_id" not in raw_df.columns:
            raise ValueError("Dataset must contain 'window_id' and 'binary_label' columns.")

        df = (
            raw_df.filter(F.col("binary_label").isNotNull())
            .select(
                F.col("window_id").cast("long").alias("window_id"),
                *[F.col(c).cast("double").alias(c) for c in feature_cols],
                F.col("binary_label").cast("double").alias("label"),
            )
        )

        w = Window.orderBy(F.col("window_id").asc())
        indexed = df.withColumn("_row_num", F.row_number().over(w))
        total_rows = indexed.count()
        if total_rows < 2:
            raise ValueError(f"Not enough labelled rows to split: {total_rows}")

        split_idx = int(total_rows * args.train_frac)
        train_raw = indexed.filter(F.col("_row_num") <= split_idx).drop("_row_num")
        test_raw = indexed.filter(F.col("_row_num") > split_idx).drop("_row_num")

        # Fit median imputer strictly on train
        imputed_cols = [f"{c}__imp" for c in feature_cols]
        imputer = Imputer(
            strategy="median",
            inputCols=feature_cols,
            outputCols=imputed_cols,
        )
        imputer_model = imputer.fit(train_raw)
        train_df = (
            imputer_model.transform(train_raw)
            .select("window_id", *imputed_cols, "label")
            .cache()
        )
        test_df = (
            imputer_model.transform(test_raw)
            .select("window_id", *imputed_cols, "label")
            .cache()
        )

        train_stats = train_df.agg(
            F.count("*").alias("n"),
            F.sum(F.when(F.col("label") == 0.0, 1).otherwise(0)).alias("n_stable"),
            F.sum(F.when(F.col("label") == 1.0, 1).otherwise(0)).alias("n_bad"),
            F.max("window_id").alias("max_wid"),
        ).collect()[0]
        test_stats = test_df.agg(
            F.count("*").alias("n"),
            F.sum(F.when(F.col("label") == 0.0, 1).otherwise(0)).alias("n_stable"),
            F.sum(F.when(F.col("label") == 1.0, 1).otherwise(0)).alias("n_bad"),
            F.min("window_id").alias("min_wid"),
        ).collect()[0]

        n_train = int(train_stats["n"])
        n_train_stable = int(train_stats["n_stable"])
        n_train_bad = int(train_stats["n_bad"])
        n_test = int(test_stats["n"])
        n_test_stable = int(test_stats["n_stable"])
        n_test_bad = int(test_stats["n_bad"])

        print(f"Dataset        : {args.input} ({total_rows} windows, {len(feature_cols)} IMU features)")
        print(
            f"Chrono Train   : {n_train} rows "
            f"(STABLE={n_train_stable}, NOT_STABLE={n_train_bad}, "
            f"NOT_STABLE%={(n_train_bad / n_train) * 100:.2f}%)"
        )
        print(
            f"Chrono Test    : {n_test} rows "
            f"(STABLE={n_test_stable}, NOT_STABLE={n_test_bad}, "
            f"NOT_STABLE%={(n_test_bad / n_test) * 100:.2f}%)"
        )
        print(
            f"Split boundary : train window_id <= {int(train_stats['max_wid'])}, "
            f"test window_id >= {int(test_stats['min_wid'])}\n"
        )

        pipeline = Pipeline(stages=[
            VectorAssembler(
                inputCols=imputed_cols,
                outputCol="features",
                handleInvalid="keep",
            ),
            RandomForestClassifier(
                featuresCol="features",
                labelCol="label",
                numTrees=args.rf_trees,
                seed=args.seed,
            ),
        ])

        model = pipeline.fit(train_df)
        preds = model.transform(test_df)
        metrics = evaluate_predictions(preds)

        row = {
            "model": "RandomForest",
            "train_n": n_train,
            "train_bad": n_train_bad,
            "test_n": n_test,
            "test_bad": n_test_bad,
            **metrics,
        }
        print(format_results_table([row]))

        if args.output:
            mode = "overwrite" if args.overwrite else "error"
            out_root = args.output.rstrip("/")
            res_df = spark.createDataFrame([row])
            csv_out = f"{out_root}/metrics_csv"
            json_out = f"{out_root}/metrics_json"
            pred_out = f"{out_root}/predictions_csv"

            res_df.coalesce(1).write.mode(mode).option("header", True).csv(csv_out)
            res_df.coalesce(1).write.mode(mode).json(json_out)

            pred_export = preds.select(
                F.col("window_id"),
                F.col("label").cast("int").alias("binary_label"),
                F.when(F.col("label") == 1.0, F.lit("NOT_STABLE"))
                .otherwise(F.lit("STABLE"))
                .alias("actual_quality_label"),
                F.col("prediction").cast("int").alias("predicted_binary_label"),
                F.when(F.col("prediction") == 1.0, F.lit("NOT_STABLE"))
                .otherwise(F.lit("STABLE"))
                .alias("predicted_quality_label"),
                vector_to_array(F.col("probability"))[1].alias("prob_not_stable"),
            )
            pred_export.orderBy("window_id").coalesce(1).write.mode(mode).option("header", True).csv(pred_out)

            print(f"\nSaved CSV  : {csv_out}")
            print(f"Saved JSON : {json_out}")
            print(f"Saved Pred : {pred_out}")

        plots_dir: Path | None = None
        if args.plots_dir:
            plots_dir = Path(args.plots_dir)
        elif args.output and not _is_remote_uri(args.output):
            plots_dir = Path(args.output.rstrip("/")) / "plots"

        if plots_dir is not None:
            plot_rows = (
                preds.select(
                    F.col("window_id").cast("long").alias("window_id"),
                    F.col("label").cast("int").alias("y_true"),
                    F.col("prediction").cast("int").alias("y_pred"),
                    vector_to_array(F.col("probability"))[1].cast("double").alias("y_score"),
                )
                .orderBy("window_id")
                .collect()
            )
            window_ids = np.array([r["window_id"] for r in plot_rows], dtype=np.int64)
            y_true = np.array([r["y_true"] for r in plot_rows], dtype=np.int32)
            y_pred = np.array([r["y_pred"] for r in plot_rows], dtype=np.int32)
            y_score = np.array([r["y_score"] for r in plot_rows], dtype=np.float64)
            importances = np.array(model.stages[-1].featureImportances.toArray(), dtype=np.float64)

            saved_plots = generate_plots(
                plots_dir=plots_dir,
                metrics=metrics,
                window_ids=window_ids,
                y_true=y_true,
                y_pred=y_pred,
                y_score=y_score,
                feature_cols=feature_cols,
                feature_importances=importances,
            )
            print("\nSaved Plots:")
            for p in saved_plots:
                print(f"  - {p}")

        train_df.unpersist()
        test_df.unpersist()
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
