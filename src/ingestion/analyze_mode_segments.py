from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/source/imu_model_candidate_instance0_focus.csv"
)


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values("timestamp_us").reset_index(drop=True)

    # Membuat ID segmen setiap kali mode berubah
    df["mode_segment"] = (
        df["mode_label"] != df["mode_label"].shift()
    ).cumsum()

    segments = (
        df.groupby("mode_segment")
        .agg(
            mode=("mode_label", "first"),
            total_rows=("mode_label", "size"),
            start_timestamp=("timestamp_us", "min"),
            end_timestamp=("timestamp_us", "max"),
        )
        .reset_index()
    )

    print("=" * 70)
    print("MODE SEGMENT ANALYSIS")
    print("=" * 70)

    print("\nTotal mode segments:", len(segments))

    print("\nSegment distribution:")
    print(segments["mode"].value_counts())

    print("\nDetailed segments:")
    print(segments.to_string(index=False))


if __name__ == "__main__":
    main()
    