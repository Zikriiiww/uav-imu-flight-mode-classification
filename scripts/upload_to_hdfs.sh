#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Configure HDFS_NN for your cluster, e.g.
# HDFS_NN=hdfs://namenode:9000 ./scripts/upload_to_hdfs.sh
HDFS_NN="${HDFS_NN:-hdfs:///}"
ROOT="${HDFS_NN%/}/uav_imu"

hdfs dfs -mkdir -p "$ROOT/processed/imu_full"
hdfs dfs -mkdir -p "$ROOT/processed/imu_model"
hdfs dfs -mkdir -p "$ROOT/interim/events"

hdfs dfs -put -f data/processed/imu_full_all_instances.csv "$ROOT/processed/imu_full/"
hdfs dfs -put -f data/processed/imu_model_candidate_instance0_focus.csv "$ROOT/processed/imu_model/"
hdfs dfs -put -f data/interim/*.csv "$ROOT/interim/events/"

hdfs dfs -ls -R "$ROOT"
