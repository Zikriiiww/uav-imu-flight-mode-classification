from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/source/imu_full_all_instances.csv")


SENSOR_COLUMNS = [
    "gyr_x",
    "gyr_y",
    "gyr_z",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_magnitude",
    "accel_magnitude",
]


def check_timestamp_pair(df: pd.DataFrame) -> None:
    """Check timestamp alignment between IMU instances."""

    print("\n" + "=" * 70)
    print("TIMESTAMP PAIR VALIDATION")
    print("=" * 70)

    timestamp_counts = df.groupby("timestamp_us")[
        "imu_instance"
    ].nunique()

    print("Total unique timestamps:", len(timestamp_counts))

    print(
        "Timestamps with both IMU instances:",
        (timestamp_counts == 2).sum()
    )

    print(
        "Timestamps without both IMU instances:",
        (timestamp_counts != 2).sum()
    )


def check_numeric_validity(df: pd.DataFrame) -> None:
    """Check infinite and non-finite sensor values."""

    print("\n" + "=" * 70)
    print("NUMERIC VALIDATION")
    print("=" * 70)

    sensor_data = df[SENSOR_COLUMNS]

    print("\nNon-finite values:")
    print((~sensor_data.apply(
        lambda column: pd.Series(
            pd.notna(column) & column.abs().ne(float("inf")),
            index=column.index
        )
    )).sum())

    print("\nMinimum sensor values:")
    print(sensor_data.min())

    print("\nMaximum sensor values:")
    print(sensor_data.max())


def check_sensor_quantiles(df: pd.DataFrame) -> None:
    """Inspect sensor distribution using quantiles."""

    print("\n" + "=" * 70)
    print("SENSOR QUANTILES")
    print("=" * 70)

    print(
        df[SENSOR_COLUMNS].quantile(
            [0.01, 0.25, 0.50, 0.75, 0.99]
        )
    )


def check_focus_dataset(df: pd.DataFrame) -> None:
    """Inspect observations in the focus flight period."""

    print("\n" + "=" * 70)
    print("FOCUS FLIGHT VALIDATION")
    print("=" * 70)

    focus_df = df[
        df["flight_period"] == "FOCUS_FLIGHT_ARMED"
    ]

    print("Total observations:", len(focus_df))

    print("\nMode distribution:")
    print(focus_df["mode_label"].value_counts())

    print("\nIMU distribution:")
    print(focus_df["imu_instance"].value_counts())


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    print("Dataset:", DATA_PATH)
    print("Total rows:", len(df))

    check_timestamp_pair(df)
    check_numeric_validity(df)
    check_sensor_quantiles(df)
    check_focus_dataset(df)


if __name__ == "__main__":
    main()