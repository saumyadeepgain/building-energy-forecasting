"""Verify historical benchmark output using local saved holdout and reference JSON.

This CLI emits only aggregate numbers, never meter names, timestamps per row or
individual readings. No dataset is shipped or downloaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

METHODS = ("previous", "yesterday", "weekly", "boost")
ROUNDING_RADIUS = 0.500001e-6  # Original exporter used six decimal places.

def _ratio(num, den):
    return num / den if den else None

def _metric(errors):
    n = len(errors)
    return {"mae": math.fsum(abs(e) for e in errors)/n,
            "rmse": math.sqrt(math.fsum(e*e for e in errors)/n)}

def audit_holdout(rows, reference, *, rounding_radius=ROUNDING_RADIUS, observation_end=None):
    """Recompute errors and peak metrics; report interval bounds for rounded input."""
    if not math.isfinite(rounding_radius) or rounding_radius < 0:
        raise ValueError("Invalid rounding radius")
    thresholds = {s["site"]: float(s["threshold"]) for s in reference["sites"]}
    if len(thresholds) != len(reference["sites"]) or any(not math.isfinite(t) for t in thresholds.values()):
        raise ValueError("Duplicate or invalid site thresholds")
    n=0; pooled={k: [] for k in METHODS}
    site_errors=defaultdict(lambda:{k:[] for k in METHODS})
    counts=Counter(); low=Counter(); high=Counter(); seen=set()
    source_counts={s["site"]:s for s in reference["sites"]}
    site_totals=Counter()
    first=None;last=None;negative_forecasts=negative_actuals=0
    split=datetime.fromisoformat(reference["split"].replace("Z","+00:00"))
    if split.tzinfo is None: raise ValueError("Expected UTC split")
    end = datetime.fromisoformat(observation_end.replace("Z","+00:00")) if observation_end else None
    if end is not None and (end.tzinfo is None or end.utcoffset().total_seconds()!=0 or end<=split): raise ValueError("Invalid observation end")
    for row in rows:
        meter=row["meter"]
        if meter not in thresholds: raise ValueError("Meter not in saved reference")
        stamp=datetime.fromisoformat(row["timestamp"].replace("Z","+00:00"))
        if stamp.tzinfo is None or stamp.utcoffset().total_seconds()!=0 or stamp<split or (end is not None and stamp>=end) or stamp.minute or stamp.second or stamp.microsecond:
            raise ValueError("Invalid holdout timestamp")
        key=(meter,stamp)
        if key in seen: raise ValueError("Duplicate meter-hour")
        seen.add(key);first=stamp if first is None else min(first,stamp);last=stamp if last is None else max(last,stamp)
        vals={k:float(row[k]) for k in ("actual",*METHODS)}
        if not all(math.isfinite(v) for v in vals.values()):raise ValueError("Non-finite reading or forecast")
        for k in METHODS:
            err=vals[k]-vals["actual"];pooled[k].append(err);site_errors[meter][k].append(err)
        n+=1;site_totals[meter]+=1
        negative_forecasts+=int(vals["boost"]<0);negative_actuals+=int(vals["actual"]<0)
        threshold=thresholds[meter]
        a,p=vals["actual"],vals["boost"]
        ad,pd=a-threshold,p-threshold
        actual_peak=ad>=0; alert=pd>=0
        counts.update(peaks=int(actual_peak),alerts=int(alert),hits=int(actual_peak and alert),
                      false_alarms=int(alert and not actual_peak),missed_peaks=int(actual_peak and not alert),
                      true_negatives=int(not alert and not actual_peak),
                      ambiguous_actual=int(rounding_radius>0 and abs(ad)<=rounding_radius),
                      ambiguous_forecast=int(rounding_radius>0 and abs(pd)<=rounding_radius))
        # True if definitely >= threshold / possibly >= threshold, accounting for six-decimal CSV rounding.
        if rounding_radius==0:
            al=au=actual_peak;pl=pu=alert
        else:
            al,au=ad>=rounding_radius,ad>=-rounding_radius
            pl,pu=pd>=rounding_radius,pd>=-rounding_radius
        pairs={"peaks":(al,au),"alerts":(pl,pu),"hits":(al and pl,au and pu),
               "false_alarms":(not au and pl,not al and pu),"missed_peaks":(al and not pu,au and not pl),
               "true_negatives":(not au and not pu,not al and not pl)}
        for kind,(l,u) in pairs.items():low[kind]+=int(l);high[kind]+=int(u)
    if not n: raise ValueError("Empty holdout")
    if set(site_totals)!=set(thresholds):raise ValueError("Incomplete meter coverage")
    if n!=reference["n"] or len(site_totals)!=reference["meters"] or any(site_totals[m]!=source_counts[m]["n"] for m in site_totals):
        raise ValueError("Holdout count mismatch")
    metrics={k:_metric(errs) for k,errs in pooled.items()}
    winners=Counter()
    for errors in site_errors.values():
        scores={k:_metric(errs)["mae"] for k,errs in errors.items()}
        winners[min(METHODS,key=lambda k:scores[k])]+=1
    original={k:sum(int(s[k]) for s in reference["sites"]) for k in ("hits","alerts","peaks")}
    original |= {"false_alarms":original["alerts"]-original["hits"],"missed_peaks":original["peaks"]-original["hits"],
                 "true_negatives":n-original["alerts"]-original["peaks"]+original["hits"]}
    ranges={k:{"low":low[k],"high":high[k]} for k in low}
    for k,v in original.items():
        if not low[k]<=v<=high[k]:raise ValueError(f"Reference {k} outside rounding bounds")
    for k, m in metrics.items():
        for stat,val in m.items():
            if not math.isclose(val,float(reference["metrics"][k][stat]),rel_tol=0,abs_tol=2*rounding_radius+1e-10):
                raise ValueError(f"Reference {k}.{stat} incompatible with saved rows")
    for group in (counts,original):
        group["precision"]=_ratio(group["hits"],group["alerts"])
        group["recall"]=_ratio(group["hits"],group["peaks"])
        group["f1"]=_ratio(2*group["hits"],group["alerts"]+group["peaks"])
    return {"holdout_rows":n,"meter_series":len(site_totals),"first_utc":first.isoformat(),"last_utc":last.isoformat(),
            "metrics":metrics,"mae_reduction_vs_previous_pct":100*(1-metrics["boost"]["mae"]/metrics["previous"]["mae"]) if metrics["previous"]["mae"] else None,
            "best_mae_by_series_count":dict(winners),"saved_precision_report_aggregate":original,
            "rounded_csv_peak_metrics":dict(counts),"possible_peak_count_bounds":ranges,
            "negative_boost_forecasts":negative_forecasts,"negative_actuals":negative_actuals,
            "rounding_radius":rounding_radius,"metric_validation":"Matches source within export rounding tolerance"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout_csv",type=Path)
    parser.add_argument("reference_json",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--observation-end",help="Exclusive verified UTC coverage endpoint, e.g. 2015-12-01T00:00:00Z")
    args=parser.parse_args()
    reference=json.loads(args.reference_json.read_text())
    with args.holdout_csv.open(newline="") as f:summary=audit_holdout(csv.DictReader(f),reference,observation_end=args.observation_end)
    data=json.dumps(summary,indent=2,allow_nan=False)+"\n"
    if args.out:args.out.write_text(data)
    else:print(data,end="")

if __name__=="__main__":main()
