from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/source/imu_full_all_instances.csv")


def analyze_missing_mode(df: pd.DataFrame) -> None:
    """Compare missing mode_num with mode_label."""

    print("\n" + "=" * 70)
    print("MISSING MODE ANALYSIS")
    print("=" * 70)

    print(
        pd.crosstab(
            df["mode_label"],
            df["mode_num"].isna(),
            margins=True
        )
    )


def analyze_mode_by_flight_period(df: pd.DataFrame) -> None:
    """Analyze flight mode distribution in each flight period."""

    print("\n" + "=" * 70)
    print("MODE BY FLIGHT PERIOD")
    print("=" * 70)

    result = pd.crosstab(
        df["flight_period"],
        df["mode_label"]
    )

    print(result)


def analyze_mode_by_critical_window(df: pd.DataFrame) -> None:
    """Analyze flight mode distribution in critical windows."""

    print("\n" + "=" * 70)
    print("MODE BY CRITICAL WINDOW")
    print("=" * 70)

    result = pd.crosstab(
        df["critical_window"],
        df["mode_label"]
    )

    print(result)


def analyze_mode_by_imu(df: pd.DataFrame) -> None:
    """Analyze flight mode distribution by IMU instance."""

    print("\n" + "=" * 70)
    print("MODE BY IMU INSTANCE")
    print("=" * 70)

    result = pd.crosstab(
        df["imu_instance"],
        df["mode_label"]
    )

    print(result)


def analyze_timestamp(df: pd.DataFrame) -> None:
    """Check timestamp characteristics."""

    print("\n" + "=" * 70)
    print("TIMESTAMP ANALYSIS")
    print("=" * 70)

    print("Unique timestamps:", df["timestamp_us"].nunique())

    print(
        "Duplicate timestamp and IMU combinations:",
        df.duplicated(
            subset=["flight_id", "timestamp_us", "imu_instance"]
        ).sum()
    )

    print("\nTimestamp range:")

    print("Minimum:", df["timestamp_us"].min())
    print("Maximum:", df["timestamp_us"].max())


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    print("Dataset:", DATA_PATH)
    print("Total observations:", len(df))

    analyze_missing_mode(df)
    analyze_mode_by_flight_period(df)
    analyze_mode_by_critical_window(df)
    analyze_mode_by_imu(df)
    analyze_timestamp(df)


if __name__ == "__main__":
    main()