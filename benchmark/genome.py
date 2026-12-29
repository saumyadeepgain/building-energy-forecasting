"""Compare next-hour forecasts at 40 meters using only information available by each origin."""
import argparse
import csv
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SOURCE = ("https://raw.githubusercontent.com/buds-lab/the-building-data-genome-project/"
          "master/data/raw/temp_open_utc.csv")
START = "2014-12-01"
END = "2015-12-01"
LAGS = {"last_hour": 1, "last_day": 24, "last_week": 168}


def download(target):
    """Stream the original data. Retain the timestamp and first 40 meters only."""
    with urlopen(SOURCE, timeout=180) as response:
        rows = csv.reader(io.TextIOWrapper(response, encoding="utf-8-sig", newline=""))
        names = next(rows)[:41]
        values = [r[:41] for r in rows if r and START <= r[0] < END]
    if len(values) != 8760 or names[1] != "PrimClass_Jolie":
        raise ValueError("Unexpected source layout. Inspect upstream data before using it.")
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("x", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([names] + values)


def prepare(load, cutoff):
    scale = load.loc[load.index < cutoff].mean()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{load.name} needs positive mean load in training")
    frame = pd.DataFrame({"actual": load, "scale": scale, "meter": load.name})
    for key, lag in LAGS.items():
        frame[key] = load.shift(lag)
    frame["hour"] = load.index.hour
    frame["weekday"] = load.index.weekday
    # Shift before dropping gaps. Missing hours must not change the meaning of a lag.
    return frame.dropna()


def evaluate(data):
    expected = pd.date_range(START, periods=8760, freq="h", tz="UTC")
    if data.shape != (8760, 40) or not data.index.equals(expected):
        raise ValueError("Expected 40 meters on a complete UTC hourly index")
    cutoff = expected[7008]
    df = pd.concat([prepare(series, cutoff) for _, series in data.items()])
    train = df.index < cutoff
    x = df[[*LAGS, "hour", "weekday"]].copy()
    for key in LAGS:
        x[key] = x[key] / df.scale
    model = HistGradientBoostingRegressor(
        learning_rate=0.075, max_iter=110, max_leaf_nodes=25, random_state=7, early_stopping=False
    )
    model.fit(x[train], (df.actual / df.scale)[train])
    test = df[~train].copy()
    test["boost"] = model.predict(x[~train]) * test.scale
    stats = []
    for name, rows in test.groupby("meter"):
        limit = data[name].loc[: cutoff - pd.Timedelta(hours=1)].quantile(0.95)
        peak = rows.actual >= limit
        alert = rows.boost >= limit
        row = dict(meter=name, hours=len(rows), alerts=int(alert.sum()),
                   actual_peaks=int(peak.sum()), true_alerts=int((alert & peak).sum()))
        for key in [*LAGS, "boost"]:
            row[key] = (rows[key] - rows.actual).abs().mean()
        stats.append(row)
    report = pd.DataFrame(stats)
    print(f"Fit {train.sum():,} / evaluation {len(test):,} / sites {len(report)}")
    for key in [*LAGS, "boost"]:
        print(f"{key:<11} pooled MAE {np.average(report[key], weights=report.hours):.6f}")
    print("Inspect meters where a simple rule tied or won")
    print(report.loc[report.boost >= report[list(LAGS)].min(axis=1)].to_string(index=False))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("output/energy40.csv"))
    cli.add_argument("--output", type=Path, default=Path("output/meter_summary.csv"))
    cli.add_argument("--download", action="store_true", help="Fetch source only if --input does not exist")
    args = cli.parse_args()
    if args.download and not args.input.exists():
        download(args.input)
    result = evaluate(pd.read_csv(args.input, index_col=0, parse_dates=True))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False, float_format="%.7f")
