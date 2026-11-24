import joblib
import pandas as pd

# 1. Load your champion model
model = joblib.load("models/model.joblib")

# 2. Put any test data you want to try
test_cases = pd.DataFrame([
    {
        "pm25_today": 120.5,
        "wind_kmph": 8.0,
        "humidity_pct": 65.0,
        "temp_c": 28.0,
        "traffic_index": 110.0,
        "stubble_fires": 250.0,
        "day_type": "weekday",
        "station_zone": "Central"
    },
    {
        "pm25_today": 35.0,
        "wind_kmph": 22.0,
        "humidity_pct": 40.0,
        "temp_c": 32.0,
        "traffic_index": 25.0,
        "stubble_fires": 5.0,
        "day_type": "weekend",
        "station_zone": "Residential"
    }
])

# 3. Predict tomorrow's PM2.5
predictions = model.predict(test_cases)

for i, pred in enumerate(predictions):
    print(f"Scenario {i + 1}: Predicted tomorrow's PM2.5 = {pred:.2f} µg/m³")