from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/source/imu_model_candidate_instance0_focus.csv"
)

SENSOR_COLUMNS = [
    "gyr_x", "gyr_y", "gyr_z",
    "acc_x", "acc_y", "acc_z",
    "gyro_magnitude", "accel_magnitude",
]


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values("timestamp_us").reset_index(drop=True)

    # Menemukan indeks ketika mode berubah
    transition_indices = df.index[
        df["mode_label"] != df["mode_label"].shift()
    ].tolist()

    print("=" * 70)
    print("MODE TRANSITION ANALYSIS")
    print("=" * 70)

    for index in transition_indices[1:]:
        previous_mode = df.loc[index - 1, "mode_label"]
        current_mode = df.loc[index, "mode_label"]

        print(f"\nTransition: {previous_mode} -> {current_mode}")
        print("-" * 70)

        # Mengambil 10 observasi sebelum dan sesudah transisi
        start = max(0, index - 10)
        end = min(len(df), index + 10)

        window = df.loc[
            start:end - 1,
            ["timestamp_us", "mode_label"] + SENSOR_COLUMNS
        ]

        print(window.to_string(index=False))

        print("\nAverage sensor values before transition:")
        print(
            df.loc[index - 10:index - 1, SENSOR_COLUMNS]
            .mean()
            .round(4)
        )

        print("\nAverage sensor values after transition:")
        print(
            df.loc[index:index + 9, SENSOR_COLUMNS]
            .mean()
            .round(4)
        )


if __name__ == "__main__":
    main()