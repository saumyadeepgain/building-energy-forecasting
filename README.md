# Building energy forecasting

[**Open the separate indoor air quality study**](https://saumyadeep-gain.onrender.com/architecture/occupancy.html) · [Analysis and assumptions](https://github.com/saumyadeepgain/feature-prioritization-engine/tree/main/studies/architecture)

That study uses 4,604 complete coursework hours and compares two Gaussian mixtures built from indoor CO₂ and temperature, with and without relative humidity. Assignments differed in 10.5% of 1,944 later hours. Those clusters are proxies without headcounts. The historical forecasting backtest below retains its own indoor CO₂, indoor temperature and outdoor temperature feature set.

[Open Meterdesk](https://meterdesk-sgain.onrender.com/) · [Web calculations](meter/meter.js) · [Project portfolio](https://saumyadeep-gain.onrender.com/)

Use Meterdesk to backtest the three simple rules on your own hourly meter export. Start with **Import meter CSV** to download the sample or choose your own file. The browser runs the calculation locally. Select a method, compare the errors and export a CSV sorted by the largest absolute misses. The Python workflow below also evaluates two trained models.

**Can hourly sensor data improve the next electricity demand forecast?** This building science study compares three simple rules with two machine learning models. The load combines cooling, lighting and fans, computers, and plug loads.

[Run the backtest](#run-the-backtest) · [Forecasting code](src/backtest.py) · [Exploratory notebook](Building_Energy_Forecasting_Complete.ipynb)

![First week of simulated holdout demand in kW with one-hour-ahead gradient boosting forecasts](docs/week.svg)

## Monitoring hourly demand across 40 historical meter series

[Reproduce the benchmark](benchmark/genome.py) · [Inspect all 40 meters](benchmark/meter_summary.csv) · [Open aggregate historical evidence](benchmark/historical_summary.html) · [Upstream notice](benchmark/BDG1-NOTICE.txt)

How much does a single pooled model improve on the best simple rule? On **64,091 matched test hours**, gradient boosting reduced mean absolute error by **43.5%** relative to the previous hour. The last hour still won at Office Jerry and Office Jett. Review them before choosing a default for all meter series.

| Forecast | Mean absolute error |
| --- | ---: |
| Previous hour | 1.6045 |
| Yesterday at this hour | 3.1712 |
| Last week at this hour | 2.4067 |
| Gradient boosting | **0.9059** |

The [Building Data Genome 1 dataset](https://github.com/buds-lab/the-building-data-genome-project) by Clayton Miller and Forrest Meggers supplies the first 40 electricity meters, December 2014 through November 2015 UTC. The calendar split reserves the final 20% of hours. All models see the same eligible rows. The previous 1, 24 and 168 hours must be observed. Each meter is normalised using its training mean. The forecaster uses those three lags, weekday and hour. The table pools absolute errors in original meter units across all eligible hours.

For each meter series, the training period's 95th percentile defines peak demand. The saved full-precision evaluation reports 2,464 of 3,942 peaks flagged with 736 false alarms. The [rounded-row audit](https://github.com/saumyadeepgain/building-energy-forecasting/tree/portfolio/refinement-2026-12-30/historical_benchmark) differs slightly because the exported readings are rounded. These are pseudonymized meter series, not independently verified distinct physical sites. This is a retrospective forecast, with no measured effect on operating costs. Meter names and aggregate errors are published here. Source readings stay local.

~~~sh
python -m pip install -r requirements.txt
python benchmark/genome.py --download
python -m unittest discover -s benchmark -p 'test_*.py'
~~~

The first command for data acquisition streams the source CSV into a local subset. If you already have the subset, supply `--input path/to/energy40.csv`. The browser tool below uses a separate simulation and CSV imports.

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

The standalone historical visual contains only study-level aggregates already reported here, regenerated from the checked-in meter summary. The upstream MIT notice applies to the software/documentation by its wording; dataset-specific redistribution rights require separate review before expanding use or commercial deployment. No source readings are included.
