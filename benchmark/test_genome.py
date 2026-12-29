"""Regression checks for rolling forecast features and saved aggregate metrics."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from genome import LAGS, prepare


class TestGenome(unittest.TestCase):
    def test_future_does_not_change_scale_or_lags(self):
        index = pd.date_range("2024-01-01", periods=250, freq="h", tz="UTC")
        load = pd.Series(np.arange(250.0), index=index, name="m")
        load.iloc[4] = np.nan
        features = prepare(load, index[200])
        self.assertNotIn(index[172], features.index)
        self.assertEqual(features.loc[index[200], "last_week"], 32)
        load.iloc[200:] = 10000
        changed = prepare(load, index[200])
        self.assertEqual(features.scale.iloc[0], changed.scale.iloc[0])
        self.assertEqual(features.loc[index[200], "last_hour"], changed.loc[index[200], "last_hour"])

    def test_saved_evidence(self):
        saved = pd.read_csv(Path(__file__).with_name("meter_summary.csv"))
        self.assertEqual(saved.hours.sum(), 64091)
        self.assertEqual(saved.true_alerts.sum(), 2464)
        self.assertEqual(saved.alerts.sum() - saved.true_alerts.sum(), 736)
        self.assertEqual(int((saved.boost < saved[list(LAGS)].min(axis=1)).sum()), 38)
        gain = 1 - (saved.hours * saved.boost).sum() / (saved.hours * saved.last_hour).sum()
        self.assertEqual(round(100 * gain, 1), 43.5)
