# Historical Meterdesk benchmark: 40 selected Building Data Genome meter series

**Scope:** independent retrospective comparison of one-hour-ahead forecasts on measured historical electrical meter data. Separate from the 6,000-hour **simulation** in the main README. Portfolio claim supported: **43.5% lower pooled MAE** versus last-hour persistence on **64,091 matched held-out meter-hours**, spanning **40 distinct meter series**. The saved series are pseudonymized; a distinct series is not independent proof of a unique site. This is not an energy-saving measurement, intervention study, or claim of general performance across all buildings.

## Evidence, verified from saved holdout

The prior Project Studio report records 333,157 nonmissing observations from 40 selected meter series and 241,920 eligible training rows. The original raw source was not available in the current review, so these initial counts are reported, not remeasured. The supplied six-decimal holdout CSV was rechecked independently, confirming 64,091 distinct meter-hour rows, 40 series and evaluation dates 2015-09-19 through 2015-11-30 (UTC). The following errors were recomputed from those matched rows:

| Method | Pooled MAE (native meter units) ↓ | Pooled RMSE ↓ |
|---|---:|---:|
| Previous hour | 1.604479 | 3.890541 |
| Same hour yesterday | 3.171228 | 9.418765 |
| Same hour last week | 2.406662 | 7.366458 |
| Pooled histogram gradient boosting | **0.905914** | **2.110919** |

MAE reduction = (1 − 0.9059135255 / 1.6044787855) × 100 = **43.538%**. All methods are scored on identical eligible rows. This is a **pooled per-observation error**, not a building-normalized or equal-weighted average. Boosting had the lowest MAE on 38 series; persistence won on two. The split is neither cross-site external validation nor unseen-building prediction.

### Peak alerts: preserve the precision distinction

The peak definition is per-series pre-cutoff 95th-percentile load. The supplied older reference JSON stores thresholds and counts from predictions/actuals at full precision. The saved CSV is rounded to six decimal places; reapplying exact thresholds to those rounded values is not identical.

| Count / measure | Original saved full-precision report | Rounded-row audit |
|---|---:|---:|
| Actual peak intervals | 3,942 | 3,921 |
| Alert intervals | 3,200 | 3,200 |
| True positives | 2,464 | 2,462 |
| False alarms | 736 | 738 |
| Missed peaks | 1,478 | 1,459 |
| Precision | 77.00% | 76.94% |
| Recall | 62.51% | 62.79% |

There are 151 rounded actual readings within half a micro-unit of their original threshold and no similarly ambiguous forecast. The rounded-row audit derives conservative possible ranges: 3,832–3,983 peaks and 2,438–2,475 true positives, containing the saved full-precision totals. It does not silently round the reference or assert the original classification was independently reproduced.

[Aggregate audit evidence](audit_results.json) includes error, peak and rounding checks. No row-wise actuals, forecast values, meter identifiers, thresholds or source data are included in this patch. The only published timestamps describe the study window.

## How the historical experiment works

Source is version **1** of the Building Data Genome project, original file `data/raw/temp_open_utc.csv`, not BDG2. Select the timestamp and the first 40 meter columns in source order from 2014-12-01 00:00 UTC to 2015-11-30 23:00 UTC, 8,760 possible hours per series. The 7,008-hour split precedes 2015-09-19 at midnight UTC.

- Construct 1h, 24h and 168h observed lags. Exclude a row if any lag or its target is missing. Use a shared test row for each method. Missing-window exclusion may introduce bias.
- Normalize each load and lag by that series' **training-period mean only**. Model features are the three normalized lags, hour and weekday. Fit a pooled histogram gradient booster on rows before the cutoff only, with 110 iterations, learning rate 0.075, up to 25 leaves, seed 7 and early stopping disabled.
- Rolling one-hour forecasting: once an hour passes, its actual reading may contribute to later forecasts. No same-hour or future load enters its features. No model refit after cutoff.
- Recover native meter units by reversing training normalization and score MAE and RMSE on matching timestamps. Pooled absolute errors weight larger loads more strongly than a scale-free score.
- Apply per-series training 95th percentile to subsequent observed and predicted loads to study high-load alerts. Thresholds are not operational demand limits.

## Reproduce and verify locally

### 1. Audit the existing saved outputs (no retraining)

The user’s local Project Studio source package contains `reports/energy_holdout.csv` and `reports/energy.json`. Keep both outside this public repository. Run from repository root:

```sh
python -m historical_benchmark.audit /path/to/energy_holdout.csv /path/to/energy.json --observation-end 2015-12-01T00:00:00Z --out /path/to/verified_summary.json
```

The audit uses only Python standard library, performs count, missing/non-finite, UTC chronological split and optional exclusive observation-end, duplicate, meter coverage, rounding and aggregate-error checks, and writes only aggregate evidence.

### 2. Optional retraining on separately acquired raw source

Obtain the matching original source file independently from [BDG1 raw data](https://github.com/buds-lab/the-building-data-genome-project/tree/master/data/raw) after reviewing its terms. Exact original Git blob SHA-1 recorded by the previous study is `3db3934e0591592e6e207874faafc4bbc4e1f7c0`. The script rejects differing bytes or meter/time selection.

```sh
python -m pip install -r historical_benchmark/requirements.txt
python -m historical_benchmark.benchmark /path/to/temp_open_utc.csv --out /path/to/retrained_aggregate.json
```

The separate benchmark runner reproduces the recorded preprocessing, split and model configuration and emits aggregate outputs only. **The full raw training was not repeated in this packaging review**; script exercises use invented small fixtures. The original source blob hash is carried from Project Studio provenance; no raw file was retrieved for this review and no current source-version claim is made.

### 3. Tests

```sh
python -m unittest discover -s tests -p 'test_historical_benchmark.py' -v
```

For the optional private local saved-row test set `METERDESK_HOLDOUT_CSV` and `METERDESK_REFERENCE_JSON` to the authorized files above before running. Shell on Windows PowerShell: assign both with `$env:VARIABLE = 'C:\path\file'`. The training test uses two fully invented time series to exercise model and time-boundary checks; it does not invent historical findings.

## Source, attribution and license

Historical data by Clayton Miller and Forrest Meggers, **The Building Data Genome Project: An open, public data set from non-residential building electrical meters**, *Energy Procedia* 122 (2017), 439–444. [DOI](https://doi.org/10.1016/j.egypro.2017.07.400) | [Original project](https://github.com/buds-lab/the-building-data-genome-project). Upstream repository [MIT LICENSE](https://github.com/buds-lab/the-building-data-genome-project/blob/master/LICENSE), copyright Clayton Miller (2016), is stated for its software and associated documentation. This is not an assertion that every contributor meter series has identical redistribution rights; review applicable data-specific terms before any distribution. The patch contains neither raw input nor row-level derived records. New analysis code is the user's AI-assisted portfolio material; no new licensing permission is inferred by this packaging step.

## Limits and next evidence

Raw provenance and the original thresholds are prior-report inputs, not independently reconstructed from the raw historical file. Building types, sample selection, usage patterns, and missingness can change; the first 40 source columns are not a random or representative sample. 86 boosting estimates are negative in the saved holdout, while no actual reading is negative (unclipped original model); assess the count and impact of any physical bounds in a new fair comparison rather than silently change the reported baseline. Verify source units before labeling results kW; native meter units are used here. Test a later season and an independent series before deploying, and compare against normalized errors. Forecast errors or peak detections cannot quantify real energy savings, cost reduction, or causal interventions.
