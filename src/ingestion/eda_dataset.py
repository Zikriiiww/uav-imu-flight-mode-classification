from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/source/imu_full_all_instances.csv")
REPORT_DIR = Path("reports/evidence")


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load the main IMU dataset."""

    return pd.read_csv(file_path)


def inspect_mode_distribution(df: pd.DataFrame) -> None:
    """Display flight mode distribution."""

    print("\n" + "=" * 70)
    print("FLIGHT MODE DISTRIBUTION")
    print("=" * 70)

    mode_counts = df["mode_label"].value_counts(dropna=False)
    mode_percentage = df["mode_label"].value_counts(
        normalize=True,
        dropna=False
    ) * 100

    result = pd.DataFrame({
        "count": mode_counts,
        "percentage": mode_percentage
    })

    print(result)


def inspect_imu_distribution(df: pd.DataFrame) -> None:
    """Display IMU instance distribution."""

    print("\n" + "=" * 70)
    print("IMU INSTANCE DISTRIBUTION")
    print("=" * 70)

    print(df["imu_instance"].value_counts().sort_index())


def inspect_sensor_statistics(df: pd.DataFrame) -> None:
    """Display descriptive statistics of IMU sensors."""

    sensor_columns = [
        "gyr_x",
        "gyr_y",
        "gyr_z",
        "acc_x",
        "acc_y",
        "acc_z",
        "gyro_magnitude",
        "accel_magnitude"
    ]

    print("\n" + "=" * 70)
    print("SENSOR DESCRIPTIVE STATISTICS")
    print("=" * 70)

    print(df[sensor_columns].describe().T)


def inspect_flight_period(df: pd.DataFrame) -> None:
    """Display flight period distribution."""

    print("\n" + "=" * 70)
    print("FLIGHT PERIOD DISTRIBUTION")
    print("=" * 70)

    print(df["flight_period"].value_counts(dropna=False))

    print("\nCritical window distribution:")
    print(df["critical_window"].value_counts(dropna=False))


def main() -> None:
    if not DATA_PATH.exists():
        print(f"Dataset not found: {DATA_PATH}")
        return

    df = load_dataset(DATA_PATH)

    print(f"Dataset loaded: {DATA_PATH}")
    print(f"Total observations: {len(df)}")

    inspect_mode_distribution(df)
    inspect_imu_distribution(df)
    inspect_sensor_statistics(df)
    inspect_flight_period(df)


if __name__ == "__main__":
    main()