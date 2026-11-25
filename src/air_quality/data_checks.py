from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

NUMERIC_COLUMNS = [
    "pm25_today",
    "wind_kmph",
    "humidity_pct",
    "temp_c",
    "traffic_index",
    "stubble_fires"
]

TARGET = "pm25_next_day"


def load_data():
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    later = pd.read_csv(ROOT / "data/raw/later.csv")
    holdout = pd.read_csv(ROOT / "data/raw/holdout_features.csv")

    return train, later, holdout


def check_leakage(df, holdout):
    print("\n1. DATA LEAKAGE")

    candidates = set(df.columns) - set(holdout.columns) - {TARGET}

    print("Suspected leaking columns:", candidates)

    correlations = df.select_dtypes(include=np.number).corr()

    print(correlations[TARGET].sort_values(ascending=False))


def check_unit_mixup(df, later):
    print("\n2. UNIT MIXUP")

    for col in NUMERIC_COLUMNS:
        print(f"\nColumn: {col}")

        train_stats = df.groupby("station_zone")[col].agg(
            ["min", "mean", "median", "max"]
        )

        later_stats = later.groupby("station_zone")[col].agg(
            ["min", "mean", "median", "max"]
        )

        print("Train statistics:")
        print(train_stats)

        print("Reference statistics:")
        print(later_stats)

        ratio = (
            train_stats["median"]
            / later_stats["median"].replace(0, np.nan)
        )

        print("Median ratios:")
        print(ratio)


def check_sentinel(df):
    print("\n3. SENTINEL VALUES")

    found = False

    for col in NUMERIC_COLUMNS:
        for value in [-1, -999, 999, 9999]:
            count = int((df[col] == value).sum())

            if count > 0:
                found = True

                print("Column:", col)
                print("Suspicious value:", value)
                print("Count:", count)

    if not found:
        print("No candidate sentinel values found.")


def check_duplicates(df):
    print("\n4. DUPLICATE ROWS")

    count = int(df.duplicated().sum())

    print("Present:", count > 0)
    print("Duplicate count:", count)


def check_stuck_sensor(df):
    print("\n5. STUCK SENSOR")

    for col in NUMERIC_COLUMNS:
        daily = df.groupby("date")[col].agg(
            ["min", "max", "count"]
        )

        daily.index = pd.to_datetime(daily.index)
        daily = daily.sort_index()

        constant = daily[
            (daily["min"] == daily["max"])
            & (daily["count"] > 1)
        ].copy()

        if constant.empty:
            continue

        new_run = (
            constant["min"].ne(constant["min"].shift())
            | constant.index.to_series().diff().ne(
                pd.Timedelta(days=1)
            )
        )

        constant["run"] = new_run.cumsum()

        for _, group in constant.groupby("run"):
            if len(group) >= 7:
                print("Column:", col)
                print("Stuck value:", group["min"].iloc[0])
                print("Start date:", group.index.min().date())
                print("End date:", group.index.max().date())
                print("Affected days:", len(group))
                print("Affected rows:", group["count"].sum())


def check_target_typos(df, later):
    print("\n6. TARGET TYPOS")

    print("Target statistics:")
    print(df[TARGET].describe())

    print("\nLargest target values:")
    print(df[TARGET].nlargest(20))

    print("\nReference target statistics:")
    print(later[TARGET].describe())

    threshold = later[TARGET].max() * 3

    suspicious = df[df[TARGET] > threshold]

    print("\nScreening threshold:", threshold)
    print("Suspicious target count:", len(suspicious))

    if not suspicious.empty:
        print(suspicious[["record_id", TARGET]])
    else:
        print("No extreme target typo candidates detected.")


def check_spelling(df, later):
    print("\n7. SPELLING VARIANTS")

    for col in ["day_type", "station_zone"]:
        train_levels = set(df[col].dropna().unique())
        true_levels = set(later[col].dropna().unique())

        variants = train_levels - true_levels

        print("\nColumn:", col)
        print("Present:", bool(variants))
        print("Train unique levels:", len(train_levels))
        print("True levels:", len(true_levels))
        print("Correct categories:", sorted(true_levels))
        print("Spelling variants:", sorted(variants))


def main():
    df, later, holdout = load_data()

    print("=" * 60)
    print("MP004 - AIR QUALITY DATA QUALITY REPORT")
    print("=" * 60)

    print("Train shape:", df.shape)
    print("Later shape:", later.shape)
    print("Holdout shape:", holdout.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    check_leakage(df, holdout)
    check_unit_mixup(df, later)
    check_sentinel(df)
    check_duplicates(df)
    check_stuck_sensor(df)
    check_target_typos(df, later)
    check_spelling(df, later)

    print("\n" + "=" * 60)
    print("ALL SEVEN DATA CHECKS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
