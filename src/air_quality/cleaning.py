from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/raw/train.csv"
OUTPUT_PATH = ROOT / "data/processed/cleaned_train.csv"


def remove_leakage(df):
    return df.drop(columns=["pm25_measured_next_day"])


def correct_units(df):
    df = df.copy()
    df["wind_kmph"] = df["wind_kmph"].astype(float)

    mask = df["station_zone"] == "Residential"
    df.loc[mask, "wind_kmph"] /= 1000

    return df


def handle_sentinel(df):
    df = df.copy()

    df["traffic_index"] = df["traffic_index"].replace(
        999, np.nan
    )

    return df


def handle_stuck_sensor(df):
    df = df.copy()

    dates = pd.to_datetime(df["date"])

    mask = (
        dates.between("2026-03-22", "2026-04-13")
        & (df["stubble_fires"] == 70)
    )

    df.loc[mask, "stubble_fires"] = np.nan

    return df


def correct_spellings(df):
    df = df.copy()

    df["day_type"] = (
        df["day_type"]
        .str.strip()
        .str.lower()
    )

    df["day_type"] = df["day_type"].replace({
        "fes.": "festival"
    })

    mask = df["day_type"] == "wee."

    days = pd.to_datetime(
        df.loc[mask, "date"]
    ).dt.dayofweek

    df.loc[mask, "day_type"] = np.where(
        days >= 5,
        "weekend",
        "weekday"
    )

    return df


def remove_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)


def clean_data(df):
    cleaned = df.copy()

    cleaned = remove_leakage(cleaned)
    cleaned = correct_units(cleaned)
    cleaned = handle_sentinel(cleaned)
    cleaned = handle_stuck_sensor(cleaned)
    cleaned = correct_spellings(cleaned)
    cleaned = remove_duplicates(cleaned)

    return cleaned


def validate_data(df):
    assert "pm25_measured_next_day" not in df.columns

    assert df["wind_kmph"].between(0, 30).all()

    assert df.duplicated().sum() == 0

    assert (df["traffic_index"] == 999).sum() == 0

    assert set(df["day_type"].unique()) == {
        "weekday", "weekend", "festival"
    }

    dates = pd.to_datetime(df["date"])

    mask = (
        dates.between("2026-03-22", "2026-04-13")
        & (df["stubble_fires"] == 70)
    )

    assert mask.sum() == 0

    print("All validation checks passed.")


def main():
    df = pd.read_csv(INPUT_PATH)

    cleaned = clean_data(df)

    validate_data(cleaned)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cleaned.to_csv(OUTPUT_PATH, index=False)

    print("=" * 60)
    print("MP004 - DATA CLEANING REPORT")
    print("=" * 60)

    print("\nOriginal shape:", df.shape)
    print("Cleaned shape:", cleaned.shape)

    print("\nOriginal missing values:")
    print(df.isnull().sum())

    print("\nCleaned missing values:")
    print(cleaned.isnull().sum())

    print("\nOriginal day type categories:")
    print(df["day_type"].nunique())

    print("\nCleaned day type categories:")
    print(cleaned["day_type"].nunique())

    print("\nFinal category distribution:")
    print(cleaned["day_type"].value_counts())

    print("\nCorrected wind speed statistics:")
    print(
        cleaned.groupby("station_zone")["wind_kmph"]
        .agg(["min", "mean", "max"])
    )

    print("\nDuplicate rows:", cleaned.duplicated().sum())

    print("\nDataset saved:", OUTPUT_PATH)

    print("\nDATA CLEANING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
