"""One-hour-ahead power forecasts, evaluated as new meter readings arrive."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .features import build_forecasting_feature_matrix
from .models import build_stacking_forecaster, cluster_occupancy_gmm

TARGET = "Total_Power"
SENSORS = (
    "Indoor_CO2",
    "Indoor_Temp",
    "Outdoor_Temp",
    "Outdoor_CO2",
    "Indoor_RH",
    "Outdoor_RH",
    "Temperature (Indoor)",
    "CO2 (Indoor)",
)


def prepare(frame):
    """Return training and evaluation frames indexed by the predicted hour."""
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique:
        raise ValueError("Expected unique hourly timestamps")
    data = frame.sort_index()
    if not data.index.equals(
        pd.date_range(data.index.min(), periods=len(data), freq="h")
    ):
        raise ValueError("Expected consecutive hourly readings")
    if len(data) < 240:
        raise ValueError("Provide at least 240 hours for weekly lags and evaluation")
    if not np.isfinite(data[TARGET]).all():
        raise ValueError("Resolve missing meter readings before evaluating the model")
    split = data.index[int(len(data) * 0.8)]
    sensors = [
        s
        for s in SENSORS
        if s in data and data.loc[data.index < split, s].notna().any()
    ]
    # Use only previous readings. The feature builder shifts the target itself.
    inputs = data[sensors].ffill().shift(1).copy()
    inputs[TARGET] = data[TARGET]
    cols = [s for s in ("Indoor_CO2", "Indoor_Temp", "Outdoor_Temp") if s in sensors]
    if cols:
        observed = inputs[cols].dropna()
        history = observed.loc[observed.index < split]
        if len(history) >= 3:
            gmm, _, scaler = cluster_occupancy_gmm(history, cols)
            inputs.loc[observed.index, "Occupancy_Cluster"] = gmm.predict(
                scaler.transform(observed)
            )
    features = build_forecasting_feature_matrix(inputs, TARGET)
    train, test = (
        features.loc[features.index < split],
        features.loc[features.index >= split],
    )
    if len(train) < 20 or len(test) < 2:
        raise ValueError(
            "Too few complete rows after lagging sensor and meter readings"
        )
    return train, test


def evaluate(frame, stack=False):
    train, test = prepare(frame)
    model = (
        build_stacking_forecaster()
        if stack
        else HistGradientBoostingRegressor(
            max_iter=120, max_leaf_nodes=15, early_stopping=False, random_state=42
        )
    )
    model.fit(train.drop(columns=TARGET), train[TARGET])
    predictions = pd.DataFrame(
        {
            "Actual": test[TARGET],
            "Last hour": test[f"{TARGET}_lag1"],
            "Same hour yesterday": test[f"{TARGET}_lag24"],
            "Same hour last week": test[f"{TARGET}_lag168"],
            "Stack" if stack else "Gradient boosting": model.predict(
                test.drop(columns=TARGET)
            ),
        }
    )
    rows = {}
    for name, forecast in predictions.iloc[:, 1:].items():
        actual = predictions["Actual"]
        rows[name] = {
            "MAE (kW)": mean_absolute_error(actual, forecast),
            "RMSE (kW)": np.sqrt(mean_squared_error(actual, forecast)),
            "R²": r2_score(actual, forecast),
        }
    return predictions, pd.DataFrame.from_dict(rows, orient="index")
