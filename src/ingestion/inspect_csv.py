from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/source")


def inspect_csv(file_path: Path) -> None:
    """Display basic information about a CSV dataset."""

    print("=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    try:
        df = pd.read_csv(file_path)

        print(f"Number of rows    : {len(df)}")
        print(f"Number of columns : {len(df.columns)}")

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nMissing values:")
        print(df.isnull().sum())

        print(f"\nDuplicate rows    : {df.duplicated().sum()}")

        print("\nFirst 5 rows:")
        print(df.head())

    except Exception as error:
        print(f"Failed to read {file_path.name}: {error}")


def main() -> None:
    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
        return

    print(f"Total CSV files found: {len(csv_files)}")

    for file_path in csv_files:
        inspect_csv(file_path)


if __name__ == "__main__":
    main()