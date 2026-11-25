import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from air_quality.cleaning import (
    remove_leakage,
    correct_units,
    handle_sentinel,
    handle_stuck_sensor,
    correct_spellings,
    remove_duplicates,
    clean_data
)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "record_id": ["R001", "R002", "R003"],
        "date": [
            "2026-03-23",
            "2026-04-18",
            "2026-04-19"
        ],
        "pm25_today": [100, 120, 130],
        "wind_kmph": [15000, 20, 10],
        "humidity_pct": [50, 60, 70],
        "temp_c": [25, 30, 28],
        "traffic_index": [999, 50, 60],
        "stubble_fires": [70, 70, 40],
        "day_type": ["wee.", "wee.", " FES. "],
        "station_zone": [
            "Residential",
            "Central",
            "Industrial"
        ],
        "pm25_measured_next_day": [110, 125, 140],
        "pm25_next_day": [112, 127, 142]
    })


def test_remove_leakage(sample_data):
    result = remove_leakage(sample_data)

    assert "pm25_measured_next_day" not in result.columns
    assert "pm25_next_day" in result.columns


def test_correct_units(sample_data):
    result = correct_units(sample_data)

    assert result.loc[0, "wind_kmph"] == 15
    assert result.loc[1, "wind_kmph"] == 20
    assert result.loc[2, "wind_kmph"] == 10


def test_handle_sentinel(sample_data):
    result = handle_sentinel(sample_data)

    assert pd.isna(result.loc[0, "traffic_index"])
    assert result.loc[1, "traffic_index"] == 50


def test_handle_stuck_sensor(sample_data):
    result = handle_stuck_sensor(sample_data)

    assert pd.isna(result.loc[0, "stubble_fires"])
    assert result.loc[1, "stubble_fires"] == 70
    assert result.loc[2, "stubble_fires"] == 40


def test_correct_spellings(sample_data):
    result = correct_spellings(sample_data)

    assert result.loc[0, "day_type"] == "weekday"
    assert result.loc[1, "day_type"] == "weekend"
    assert result.loc[2, "day_type"] == "festival"


def test_remove_duplicates(sample_data):
    duplicate_data = pd.concat(
        [sample_data, sample_data],
        ignore_index=True
    )

    result = remove_duplicates(duplicate_data)

    assert len(result) == 3
    assert result.duplicated().sum() == 0


def test_complete_cleaning(sample_data):
    result = clean_data(sample_data)

    assert result.shape == (3, 11)
    assert "pm25_measured_next_day" not in result.columns
    assert result["traffic_index"].isna().sum() == 1
    assert result["stubble_fires"].isna().sum() == 1
    assert result["day_type"].nunique() == 3
    assert result.duplicated().sum() == 0

    pd.testing.assert_series_equal(
        result["pm25_next_day"],
        sample_data["pm25_next_day"]
    )


def test_original_data_unchanged(sample_data):
    original = sample_data.copy(deep=True)

    clean_data(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)
