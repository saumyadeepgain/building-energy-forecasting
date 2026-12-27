import unittest

import pandas as pd

from src.backtest import TARGET, evaluate, prepare
from src.data_processing import load_or_generate_dataset


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.data = load_or_generate_dataset(
            "__missing_sensor__", "__missing_meter__", n_hours=600
        )

    def test_future_cannot_change_training_or_first_test_features(self):
        train, test = prepare(self.data)
        changed = self.data.copy()
        changed.loc[test.index[0] :, :] += 500
        train2, test2 = prepare(changed)
        pd.testing.assert_frame_equal(train, train2)
        pd.testing.assert_series_equal(
            test.iloc[0].drop(TARGET), test2.iloc[0].drop(TARGET)
        )

    def test_all_methods_share_holdout(self):
        predicted, scores = evaluate(self.data)
        self.assertEqual(predicted.shape, (120, 5))
        self.assertTrue(scores.notna().all().all())
        self.assertEqual(predicted["Last hour"].iloc[0], self.data[TARGET].iloc[479])

    def test_hourly_gaps_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            prepare(self.data.drop(self.data.index[20]))

    def test_missing_targets_are_rejected(self):
        self.data.loc[self.data.index[300], TARGET] = float("nan")
        with self.assertRaisesRegex(ValueError, "meter"):
            prepare(self.data)
