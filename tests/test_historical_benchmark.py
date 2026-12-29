import csv
import json
import math
import os
from pathlib import Path
import unittest

from historical_benchmark.audit import METHODS, audit_holdout

ROOT=Path(__file__).resolve().parents[1]

def fixture():
    # Invented three rows with one actual value whose rounding straddles the threshold.
    rows=[dict(timestamp=f"2020-01-01T0{i}:00:00+00:00",meter="dummy",
              actual=a,previous=b,yesterday=b,weekly=b,boost=p)
          for i,(a,b,p) in enumerate([(1.0,.9,.9),(1.000001,1.2,1.1),(2.0,1.7,1.2)])]
    metrics={k:{"mae":sum(abs(x[k]-x["actual"]) for x in rows)/3,
                "rmse":math.sqrt(sum((x[k]-x["actual"])**2 for x in rows)/3)} for k in METHODS}
    ref=dict(split="2020-01-01T00:00:00+00:00",meters=1,n=3,metrics=metrics,
             sites=[dict(site="dummy",threshold=1.0000002,n=3,peaks=3,alerts=2,hits=2)])
    return rows,ref

class Audit(unittest.TestCase):
    def test_rounding_boundary(self):
        rows,ref=fixture();o=audit_holdout(rows,ref)
        self.assertEqual(o["saved_precision_report_aggregate"]["peaks"],3)
        self.assertEqual(o["rounded_csv_peak_metrics"]["peaks"],2)
        self.assertEqual(o["possible_peak_count_bounds"]["peaks"],{"low":2,"high":3})
        self.assertAlmostEqual(o["metrics"]["boost"]["mae"],ref["metrics"]["boost"]["mae"])
        self.assertEqual(o["rounded_csv_peak_metrics"]["ambiguous_actual"],1)
    def test_reject(self):
        rows,ref=fixture()
        self.assertRaises(ValueError,audit_holdout,rows+[rows[0]],ref)
        self.assertRaises(ValueError,audit_holdout,rows[:-1],ref)
        bad=[dict(r) for r in rows];bad[0]["actual"]=float("nan")
        self.assertRaises(ValueError,audit_holdout,bad,ref)
        bad=[dict(r) for r in rows];bad[0]["timestamp"]="2019-12-31T23:00:00+00:00"
        self.assertRaises(ValueError,audit_holdout,bad,ref)
        self.assertRaises(ValueError,audit_holdout,rows,ref,observation_end="2020-01-01T02:00:00Z")
        self.assertEqual(audit_holdout(rows,ref,observation_end="2020-01-01T03:00:00Z")["holdout_rows"],3)
        badref={**ref,"sites":[{**ref["sites"][0],"peaks":1}]}
        self.assertRaises(ValueError,audit_holdout,rows,badref)
    def test_saved_aggregate_consistency(self):
        o=json.loads((ROOT/"historical_benchmark/audit_results.json").read_text())
        self.assertEqual((o["meter_series"],o["holdout_rows"]),(40,64091))
        self.assertEqual(round(o["mae_reduction_vs_previous_pct"],1),43.5)
        self.assertEqual(sum(o["best_mae_by_series_count"].values()),40)
        self.assertEqual((o["negative_boost_forecasts"],o["negative_actuals"]),(86,0))
        for k,v in o["saved_precision_report_aggregate"].items():
            if k in o["possible_peak_count_bounds"]:
                b=o["possible_peak_count_bounds"][k]
                self.assertLessEqual(b["low"],v);self.assertLessEqual(v,b["high"])
        for n in ["saved_precision_report_aggregate","rounded_csv_peak_metrics"]:
            p=o[n];self.assertEqual(p["hits"]+p["false_alarms"],p["alerts"])
            self.assertEqual(p["hits"]+p["missed_peaks"],p["peaks"])
            self.assertEqual(p["hits"]+p["false_alarms"]+p["missed_peaks"]+p["true_negatives"],64091)
    @unittest.skipUnless(os.getenv("METERDESK_HOLDOUT_CSV") and os.getenv("METERDESK_REFERENCE_JSON"),"Private saved outputs not supplied")
    def test_private_saved_rows(self):
        reference=json.loads(Path(os.environ["METERDESK_REFERENCE_JSON"]).read_text())
        with open(os.environ["METERDESK_HOLDOUT_CSV"],newline="") as f:
            replay=audit_holdout(csv.DictReader(f),reference)
        self.assertEqual(replay,json.loads((ROOT/"historical_benchmark/audit_results.json").read_text()))

class Training(unittest.TestCase):
    def test_synthetic_training_and_heldout_counts(self):
        import numpy as np
        import pandas as pd
        from historical_benchmark.benchmark import run_model
        ix=pd.date_range("2020-01-01",periods=420,freq="h",tz="UTC")
        a=np.arange(420)
        meters=pd.DataFrame({"synthetic1":2+np.sin(a*.1),"synthetic2":12+3*np.cos(a*.05)},index=ix)
        o=run_model(meters,split_pos=340,max_iter=3)
        self.assertEqual(o["non_missing_source_readings"],840)
        self.assertEqual(o["training_rows"],2*(340-168))
        self.assertEqual(o["holdout_rows"],160)
        self.assertEqual(sum(o["best_mae_by_series_count"].values()),2)
        self.assertTrue(all(math.isfinite(v["mae"]) for v in o["metrics"].values()))
        self.assertEqual(o["peak_metrics"]["alerts"],o["peak_metrics"]["hits"]+o["peak_metrics"]["false_alarms"])
        with self.assertRaises(ValueError):run_model(meters.drop(ix[5]),split_pos=340,max_iter=3)

if __name__=="__main__":unittest.main()
