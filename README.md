# Building energy forecasting

[Open Meterdesk](https://meterdesk-sgain.onrender.com/) · [Web calculations](meter/meter.js) · [Project portfolio](https://saumyadeep-gain.onrender.com/)

Use Meterdesk to backtest the three simple rules on your own hourly meter export. Start with **Import meter CSV** to download the sample or choose your own file. The browser runs the calculation locally. Select a method, compare the errors and export a CSV sorted by the largest absolute misses. The Python workflow below also evaluates two trained models.

**Can hourly sensor data improve the next electricity demand forecast?** This building science study compares three simple rules with two machine learning models. The load combines cooling, lighting and fans, computers, and plug loads.

[Run the backtest](#run-the-backtest) · [Forecasting code](src/backtest.py) · [Exploratory notebook](Building_Energy_Forecasting_Complete.ipynb)

![First week of simulated holdout demand in kW with one-hour-ahead gradient boosting forecasts](docs/week.svg)

## What the simulation shows

Reusing yesterday’s demand at the same hour gives the **lowest mean absolute error, 0.496 kW**. Reusing the last hour gives the lowest root mean squared error, which penalizes large misses more heavily. Neither trained model beats these simple rules on this split.

| Method | MAE (kW) ↓ | RMSE (kW) ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Last hour | 0.513 | **0.934** | **0.186** |
| Same hour yesterday | **0.496** | 0.952 | 0.153 |
| Same hour last week | 0.613 | 1.167 | −0.271 |
| Histogram gradient boosting | 0.970 | 1.371 | −0.756 |
| Stacked ensemble | 0.671 | 1.013 | 0.042 |

These are **simulated** results from 6,000 hourly intervals with seed 42. The holdout covers 20 July through 7 September 2023. A negative R² means greater squared error than predicting the holdout mean. That mean is a reference for scoring and is unknown at prediction time.

**Operational takeaway.** Start with the daily baseline for absolute error. Before using a model to schedule cooling, evaluate several seasons of metered demand, inspect peak-hour errors and validate indoor conditions independently. This experiment cannot estimate energy savings or establish actual room occupancy.

## Run the backtest

Use Python 3.11 or 3.12 in a fresh virtual environment. Run from the repository root without Excel files to reproduce the simulation.

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
python -m unittest discover -s tests
```

The script writes predictions, scores and a first-week chart to `results/`. To compare the slower ensemble on the same hours, run the following commands.

```bash
python -m pip install "xgboost>=2.1"
python run_pipeline.py --stack --out results/stack
```

The example used Python 3.12, pandas 2.2.3, scikit-learn 1.8.0 and XGBoost 3.5.0. Package versions can affect scores.

## What the model knows

1. Reserve the last 20% of hours for evaluation. Fit the scaler, Gaussian mixture and regressor on earlier observations only.
2. Predict each hour using calendar features, lagged demand and readings through the preceding hour. The first week supplies history for the weekly lag. Never include same-hour component loads.
3. After each hour, use its observed readings for the next prediction. This is a rolling one-hour forecast with a fixed model. The chart shows 168 successive predictions.
4. Treat clusters as sensor patterns. No measured occupancy labels enter this evaluation.

## Use measured data

Place both workbooks in the repository root. The [loader](src/data_processing.py) maps their columns and takes hourly means. Use matching local timestamps and continuous hourly coverage.

| Workbook | Required fields |
| --- | --- |
| `DataBedroom + a6 (1).xlsx` | `DateTime` or separate `Date` and `Time`. Recognized readings include `Indoor_CO2`, `Indoor_Temp` and `Outdoor_Temp`. |
| `ENERGYDATA.xlsx` | `Time Bucket (Asia/Calcutta)` or `DateTime`, with `Computer_kW`, `Light_Fan_kW`, `AC_kW` and `PlugLoad_kW` or their source aliases. |

The backtest rejects missing hourly targets. Keep site data and generated forecasts local. The older notebooks and root PNGs document exploratory runs with different feature timing. Use the script above for the comparison in this table.

## Use an hourly meter export

Supply 240 to 35,040 consecutive hourly average power readings with a header of `timestamp,kw`. Use a single fixed time offset, ascending whole hours and nonnegative values. Convert cumulative meter totals to hourly demand before export. A valid row looks like `2026-01-01 00:00,2.504`.

The browser evaluates one hour ahead across the final 20% of readings. A positive error means actual demand was greater than predicted. Inspect timestamps with large misses alongside schedules and maintenance records. The next-hour value is a baseline estimate. The built-in sample is the Python simulation rounded to the nearest watt.

Run `node --test tests/meter.test.js` to check the three published baseline errors, CSV validation and forecasting lags. Serve the app locally with `python -m http.server 8000 --directory meter --bind 127.0.0.1`.


## Separate historical benchmark (optional)

The simulated result above remains unchanged. See [Historical meter benchmark](historical_benchmark/README.md) for a distinct, chronologically held-out 40-meter Building Data Genome evaluation. On 64,091 matched historical meter-hours, pooled one-hour-ahead MAE is 0.906 versus 1.604 native meter units for the previous-hour baseline (43.5% lower). This is an error comparison, not measured energy savings; two series favor persistence. The saved-output verification and full retraining instructions live in that separate folder, with no historical meter rows distributed.
