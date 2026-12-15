#!/usr/bin/env bash
set -euo pipefail

hdfs dfsadmin -safemode wait

until hdfs dfsadmin -report 2>/dev/null | grep -q "Live datanodes ("; do
  echo "Waiting for a live DataNode..."
  sleep 2
done

hdfs dfs -mkdir -p /uav-imu
hdfs dfs -rm -r -f /uav-imu/data
hdfs dfs -put /workspace/data /uav-imu/data

echo "Synced /workspace/data to hdfs://namenode:9000/uav-imu/data"
