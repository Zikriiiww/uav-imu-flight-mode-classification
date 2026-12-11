from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/source/imu_model_candidate_instance0_focus.csv"
)


def main():
    df = pd.read_csv(DATA_PATH)

    # Urutkan data berdasarkan waktu
    df = df.sort_values("timestamp_us").reset_index(drop=True)

    # Membagi DataFrame menjadi lima bagian berurutan
    blocks = [
        df.iloc[start:end]
        for start, end in zip(
            range(0, len(df), len(df) // 5),
            [len(df) // 5 * i for i in range(1, 5)] + [len(df)]
        )
    ]

    print("=" * 70)
    print("TEMPORAL LABEL DISTRIBUTION")
    print("=" * 70)

    for index, block in enumerate(blocks, start=1):
        print(f"\nTIME BLOCK {index}")
        print("-" * 50)

        print("Rows:", len(block))

        print(
            "Timestamp range:",
            block["timestamp_us"].min(),
            "-",
            block["timestamp_us"].max()
        )

        print("\nMode distribution:")
        print(block["mode_label"].value_counts())

        print("\nMode percentage:")
        print(
            block["mode_label"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )


if __name__ == "__main__":
    main()