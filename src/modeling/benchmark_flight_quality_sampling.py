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
from typing import Any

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

        train_df.unpersist()
        test_df.unpersist()
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
