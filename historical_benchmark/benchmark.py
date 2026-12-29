"""Reproduce the 40-meter historical run from an independently acquired source file.

The CLI defaults to the exact upstream Git blob snapshot and writes only aggregate
metrics. No data download, raw meter export or individual predictions by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from historical_benchmark.audit import METHODS

SOURCE_BLOB_SHA1="3db3934e0591592e6e207874faafc4bbc4e1f7c0"
START="2014-12-01"
END="2015-12-01"

def verify_source(path):
    h=hashlib.sha1()
    h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    if h.hexdigest()!=SOURCE_BLOB_SHA1:raise ValueError("Upstream source snapshot does not match the original run")

def load_source(path):
    verify_source(path)
    # First timestamp and 40 meter columns, preserving original column ordering.
    raw=pd.read_csv(path,usecols=range(41),index_col=0)
    raw.index=pd.to_datetime(raw.index,utc=True)
    meters=raw.loc[(raw.index>=pd.Timestamp(START,tz="UTC"))&(raw.index<pd.Timestamp(END,tz="UTC"))]
    expected=pd.date_range(START,periods=8760,freq="h",tz="UTC")
    if meters.shape!=(8760,40) or not meters.index.equals(expected):
        raise ValueError("Source timestamp sequence or first-40-meter selection changed")
    return meters

def metrics(g):
    return {k:{"mae":float((g[k]-g.actual).abs().mean()),
               "rmse":float(np.sqrt(((g[k]-g.actual)**2).mean()))} for k in METHODS}

def run_model(meters, *, split_pos=7008, lags=(1,24,168), max_iter=110):
    """Fit on pre-cutoff rows, evaluate one-step rolling forecasts at identical times."""
    if not meters.index.equals(pd.date_range(meters.index[0],periods=len(meters),freq="h")) or not meters.index.is_unique:
        raise ValueError("Expected unique continuous hourly timestamps")
    if not (max(lags)<split_pos<len(meters)):
        raise ValueError("Training window too short")
    if not meters.columns.is_unique:
        raise ValueError("Duplicate meter names")
    if np.isinf(meters.to_numpy(dtype=float)).any():
        raise ValueError("Non-finite load outside missing-value handling")
    split=meters.index[split_pos]
    series=[]
    thresholds={}
    for name,load in meters.items():
        history=load[load.index<split]
        scale=history.mean()
        if not np.isfinite(scale) or scale<=0:raise ValueError("Invalid pre-cutoff normalisation")
        thresholds[name]=float(history.quantile(.95))
        df=pd.DataFrame(dict(actual=load,previous=load.shift(lags[0]),yesterday=load.shift(lags[1]),weekly=load.shift(lags[2]),
                             hour=load.index.hour,weekday=load.index.weekday,meter=name,scale=scale))
        series.append(df.dropna())
    df=pd.concat(series)
    x=df[["previous","yesterday","weekly","hour","weekday"]].copy()
    for col in x.columns[:3]:x[col]=x[col]/df.scale
    fit=df.index<split
    if not fit.any() or fit.all():raise ValueError("No eligible fit or holdout rows")
    test=df[~fit].copy()
    if set(test.meter)!=set(meters.columns):raise ValueError("Excluded all holdout rows for a meter")
    model=HistGradientBoostingRegressor(learning_rate=.075,max_iter=max_iter,max_leaf_nodes=25,random_state=7,early_stopping=False)
    model.fit(x[fit],(df.actual/df.scale)[fit])
    test["boost"]=model.predict(x[~fit])*test.scale
    s=metrics(test)
    hits=peaks=alerts=0;winners={k:0 for k in METHODS}
    for name,g in test.groupby("meter"):
        threshold=thresholds[name]
        flag=g.boost>=threshold;peak=g.actual>=threshold
        hits+=int((flag&peak).sum());alerts+=int(flag.sum());peaks+=int(peak.sum())
        site_metrics=metrics(g);winners[min(METHODS,key=lambda k:site_metrics[k]["mae"])]+=1
    summary={"meter_series":len(meters.columns),"non_missing_source_readings":int(meters.count().sum()),
             "training_rows":int(fit.sum()),"holdout_rows":len(test),"split_utc":str(split),
             "metrics":s,"mae_reduction_vs_previous_pct":100*(1-s["boost"]["mae"]/s["previous"]["mae"]) if s["previous"]["mae"] else None,
             "best_mae_by_series_count":winners,"peak_metrics":{"threshold":"per-series pre-cutoff 95th percentile",
             "hits":hits,"alerts":alerts,"peaks":peaks,"false_alarms":alerts-hits,"missed_peaks":peaks-hits,
             "precision":hits/alerts if alerts else None,"recall":hits/peaks if peaks else None,
             "f1":2*hits/(alerts+peaks) if alerts+peaks else None}}
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="Exact original temp_open_utc.csv (obtain separately)")
    p.add_argument("--out",type=Path,required=True,help="Aggregate JSON output only")
    a=p.parse_args()
    summary=run_model(load_source(a.source))
    summary["source_git_blob_sha1"]=SOURCE_BLOB_SHA1
    summary["scope"]="40 selected historical meter series; one-hour-ahead rolling forecast"
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
