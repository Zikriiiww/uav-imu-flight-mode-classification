from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/source/imu_model_candidate_instance0_focus.csv"
)


def main():
    df = pd.read_csv(DATA_PATH)

    print("=" * 70)
    print("CANDIDATE DATASET INSPECTION")
    print("=" * 70)

    print(f"Total rows    : {len(df)}")
    print(f"Total columns : {len(df.columns)}")

    print("\n1. IMU INSTANCE DISTRIBUTION")
    print(df["imu_instance"].value_counts())

    print("\n2. FLIGHT PERIOD DISTRIBUTION")
    print(df["flight_period"].value_counts())

    print("\n3. MODE LABEL DISTRIBUTION")
    print(df["mode_label"].value_counts())

    print("\n4. CRITICAL WINDOW DISTRIBUTION")
    print(df["critical_window"].value_counts())

    print("\n5. TIMESTAMP RANGE")
    print("Minimum:", df["timestamp_us"].min())
    print("Maximum:", df["timestamp_us"].max())

    print("\n6. MISSING VALUES")
    print(df.isnull().sum())

    print("\n7. DUPLICATE ROWS")
    print(df.duplicated().sum())

    print("\n8. FIRST 5 ROWS")
    print(df.head())


if __name__ == "__main__":
    main()