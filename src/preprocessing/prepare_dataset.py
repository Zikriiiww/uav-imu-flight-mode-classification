from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "data/source/imu_model_candidate_instance0_focus.csv"
)

OUTPUT_PATH = Path(
    "data/processed/imu_classification_dataset.csv"
)

FEATURE_COLUMNS = [
    "gyr_x",
    "gyr_y",
    "gyr_z",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_magnitude",
    "accel_magnitude",
]

TARGET_COLUMN = "mode_label"


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():
    print("Loading dataset...")

    df = pd.read_csv(INPUT_PATH)

    print("Original rows:", len(df))

    return df


# ============================================================
# 3. DATA SELECTION
# ============================================================

def select_data(df):
    print("\nSelecting relevant observations...")

    df = df[
        (df["imu_instance"] == 0)
        & (df["flight_period"] == "FOCUS_FLIGHT_ARMED")
    ].copy()

    print("Selected rows:", len(df))

    return df


# ============================================================
# 4. FEATURE SELECTION
# ============================================================

def select_features(df):
    print("\nSelecting sensor features and target...")

    selected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    df = df[selected_columns].copy()

    print("Selected columns:", df.columns.tolist())

    return df


# ============================================================
# 5. DATA CLEANING
# ============================================================

def clean_data(df):
    print("\nCleaning dataset...")

    before = len(df)

    df = df.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    removed = before - len(df)

    print("Removed rows:", removed)
    print("Remaining rows:", len(df))

    return df


# ============================================================
# 6. DATA VALIDATION
# ============================================================

def validate_data(df):
    print("\nValidating processed dataset...")

    print("Missing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nTarget distribution:")
    print(df[TARGET_COLUMN].value_counts())

    assert df.isnull().sum().sum() == 0, (
        "Dataset still contains missing values."
    )

    assert set(df[TARGET_COLUMN].unique()) == {
        "FBWA",
        "AUTO"
    }, "Unexpected target labels found."

    assert len(df) > 0, "Processed dataset is empty."

    print("\nDataset validation successful.")


# ============================================================
# 7. SAVE DATASET
# ============================================================

def save_dataset(df):
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nProcessed dataset saved to:")
    print(OUTPUT_PATH)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    df = load_dataset()

    df = select_data(df)

    df = select_features(df)

    df = clean_data(df)

    validate_data(df)

    save_dataset(df)

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()