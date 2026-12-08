#!/usr/bin/env python3
"""Run the required Spark DataFrame/Spark SQL analyses on the full IMU CSV."""
import argparse
from pyspark.sql import SparkSession, functions as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='hdfs:///uav_imu/processed/imu_full/imu_full_all_instances.csv')
    args = parser.parse_args()

    spark = SparkSession.builder.appName('UAV-IMU-BigData-Analysis').getOrCreate()
    df = spark.read.option('header', True).option('inferSchema', True).csv(args.input)
    print('=== SCHEMA ===')
    df.printSchema()
    print('=== ROW COUNT ===', df.count())
    df.createOrReplaceTempView('imu')

    print('\n=== ANALYSIS 1: Distribusi mode dan instance IMU ===')
    spark.sql('''
        SELECT mode_label, imu_instance, COUNT(*) AS n
        FROM imu
        GROUP BY mode_label, imu_instance
        ORDER BY mode_label, imu_instance
    ''').show(100, truncate=False)

    print('\n=== ANALYSIS 2: Statistik sensor per mode ===')
    df.groupBy('mode_label').agg(
        F.count('*').alias('n'),
        F.avg('gyr_x').alias('mean_gyr_x'), F.stddev('gyr_x').alias('std_gyr_x'),
        F.avg('gyr_y').alias('mean_gyr_y'), F.stddev('gyr_y').alias('std_gyr_y'),
        F.avg('gyr_z').alias('mean_gyr_z'), F.stddev('gyr_z').alias('std_gyr_z'),
        F.avg('acc_x').alias('mean_acc_x'), F.stddev('acc_x').alias('std_acc_x'),
        F.avg('acc_y').alias('mean_acc_y'), F.stddev('acc_y').alias('std_acc_y'),
        F.avg('acc_z').alias('mean_acc_z'), F.stddev('acc_z').alias('std_acc_z'),
    ).orderBy('mode_label').show(truncate=False)

    print('\n=== ANALYSIS 3: Magnitudo IMU per critical window ===')
    df.groupBy('critical_window').agg(
        F.count('*').alias('n'),
        F.avg('gyro_magnitude').alias('mean_gyro_magnitude'),
        F.stddev('gyro_magnitude').alias('std_gyro_magnitude'),
        F.avg('accel_magnitude').alias('mean_accel_magnitude'),
        F.stddev('accel_magnitude').alias('std_accel_magnitude'),
    ).orderBy('critical_window').show(truncate=False)

    print('\n=== ANALYSIS 4: Mode selama interval fokus ===')
    df.filter(F.col('is_focus_flight') == 1).groupBy('mode_label').agg(
        F.count('*').alias('n'),
        F.avg('gyro_magnitude').alias('mean_gyro_magnitude'),
        F.avg('accel_magnitude').alias('mean_accel_magnitude'),
    ).orderBy('mode_label').show(truncate=False)

    print('\n=== ANALYSIS 5: Perbandingan sebelum takeoff / airborne / pasca kandidat touchdown ===')
    df.filter(F.col('critical_window') != 'OUTSIDE_CRITICAL_WINDOWS').groupBy('critical_window').agg(
        F.count('*').alias('n'), F.avg('gyr_x').alias('mean_gyr_x'),
        F.avg('gyr_y').alias('mean_gyr_y'), F.avg('gyr_z').alias('mean_gyr_z'),
        F.avg('accel_magnitude').alias('mean_accel_magnitude')
    ).orderBy('critical_window').show(truncate=False)
    spark.stop()

if __name__ == '__main__':
    main()
