#!/usr/bin/env python3
"""Spark MLlib Random Forest baseline for UAV flight-mode classification.

Default behavior requires >=2 independent flight_id values and performs a
flight-level holdout. For this single-log project starter, --allow-row-split-demo
allows a random row split solely to check that the ML pipeline executes. Its
metrics must NOT be presented as generalization performance.
"""
import argparse
import json
import random
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

FEATURES = ['gyr_x', 'gyr_y', 'gyr_z', 'acc_x', 'acc_y', 'acc_z']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='hdfs:///uav_imu/processed/imu_model/imu_model_candidate_instance0_focus.csv')
    parser.add_argument('--allow-row-split-demo', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--trees', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=10)
    parser.add_argument('--metrics-out', default='artifacts/metrics/random_forest_baseline.json')
    args = parser.parse_args()

    spark = SparkSession.builder.appName('UAV-IMU-RandomForest').getOrCreate()
    df = spark.read.option('header', True).option('inferSchema', True).csv(args.input)
    # Use one consistent IMU stream and exclude rows before first known MODE.
    df = df.filter((F.col('imu_instance') == 0) & (F.col('is_armed') == 1) &
                   F.col('mode_label').isNotNull() & (F.col('mode_label') != 'UNKNOWN'))
    df = df.dropna(subset=FEATURES + ['mode_label', 'flight_id'])
    n_rows = df.count()
    flight_ids = [r['flight_id'] for r in df.select('flight_id').distinct().collect()]

    split_method = 'flight_id_holdout'
    if len(flight_ids) >= 2:
        random.Random(args.seed).shuffle(flight_ids)
        n_train_flights = max(1, min(len(flight_ids)-1, round(len(flight_ids)*0.8)))
        train_ids, test_ids = flight_ids[:n_train_flights], flight_ids[n_train_flights:]
        train = df.filter(F.col('flight_id').isin(train_ids))
        test = df.filter(F.col('flight_id').isin(test_ids))
    elif args.allow_row_split_demo:
        split_method = 'random_row_split_demo_NOT_FOR_GENERALIZATION_CLAIMS'
        train, test = df.randomSplit([0.8, 0.2], seed=args.seed)
    else:
        spark.stop()
        raise SystemExit(
            f'Hanya ditemukan {len(flight_ids)} flight_id. Kumpulkan beberapa log penerbangan '
            'independen untuk evaluasi yang sah, atau gunakan --allow-row-split-demo hanya '
            'untuk smoke test pipeline (bukan hasil ilmiah).'
        )

    indexer = StringIndexer(inputCol='mode_label', outputCol='label', handleInvalid='skip')
    assembler = VectorAssembler(inputCols=FEATURES, outputCol='features', handleInvalid='skip')
    rf = RandomForestClassifier(labelCol='label', featuresCol='features',
                                numTrees=args.trees, maxDepth=args.max_depth, seed=args.seed)
    pipeline = Pipeline(stages=[indexer, assembler, rf])
    model = pipeline.fit(train)
    predictions = model.transform(test).cache()

    metrics = {'rows_used': n_rows, 'flight_ids': flight_ids, 'split_method': split_method,
               'train_rows': train.count(), 'test_rows': test.count(),
               'num_trees': args.trees, 'max_depth': args.max_depth, 'seed': args.seed}
    for name in ['accuracy', 'f1', 'weightedPrecision', 'weightedRecall']:
        evaluator = MulticlassClassificationEvaluator(labelCol='label', predictionCol='prediction', metricName=name)
        metrics[name] = float(evaluator.evaluate(predictions))

    print('=== EVALUATION ===')
    print(json.dumps(metrics, indent=2))
    print('=== CONFUSION COUNTS ===')
    predictions.groupBy('mode_label', 'prediction').count().orderBy('mode_label', 'prediction').show(100, truncate=False)
    print('=== SAMPLE PREDICTIONS ===')
    predictions.select('flight_id', 'timestamp_us', 'mode_label', 'prediction', 'probability').show(20, truncate=False)

    out = Path(args.metrics_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    predictions.unpersist()
    spark.stop()

if __name__ == '__main__':
    main()
