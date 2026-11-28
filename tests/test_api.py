import json
import logging
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app, logger


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    return {
        "pm25_today": 120.5,
        "wind_kmph": 8.0,
        "humidity_pct": 65.0,
        "temp_c": 28.0,
        "traffic_index": 110.0,
        "stubble_fires": 250.0,
        "day_type": "weekday",
        "station_zone": "Central",
    }


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_sample(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], (int, float))


@pytest.mark.parametrize(
    "invalid_updates",
    [
        {"temp_c": 75.0},
        {"wind_kmph": -5.0},
    ],
)
def test_predict_rejects_invalid_input(client, valid_payload, invalid_updates):
    payload = {**valid_payload, **invalid_updates}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_logs_single_json_line(client, valid_payload, capsys):
    # Redirect the logger handler temporarily to current stdout captured by capsys
    original_stream = logger.handlers[0].stream
    logger.handlers[0].setStream(sys.stdout)
    try:
        response = client.post("/predict", json=valid_payload)
        assert response.status_code == 200
    finally:
        logger.handlers[0].setStream(original_stream)

    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) >= 1
    log_obj = json.loads(captured[-1])
    assert log_obj["request"] == valid_payload
    assert isinstance(log_obj["prediction"], (int, float))
