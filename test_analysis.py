import unittest

import numpy as np
import pandas as pd

import run_analysis


class AnalysisTests(unittest.TestCase):
    def test_features_use_only_known_demand_lags(self):
        index = pd.date_range(
            "2025-01-01", periods=24 * 25, freq="h", tz="UTC"
        )
        demand = pd.Series(np.arange(len(index), dtype=float), index=index)
        features = run_analysis.build_features(demand)
        self.assertIn("demand_lag_168h_mw", features.columns)
        self.assertIn("demand_lag_336h_mw", features.columns)
        self.assertNotIn("wind_mw", features.columns)
        self.assertTrue(
            (
                pd.to_datetime(features["forecast_issue_utc"], utc=True)
                >= features.index - pd.Timedelta(hours=168)
            ).all()
        )
        self.assertTrue(
            (
                pd.to_datetime(features["forecast_issue_utc"], utc=True)
                >= features.index - pd.Timedelta(hours=336)
            ).all()
        )

    def test_tariff_shifts_conserve_kwh_and_respect_flexibility_cap(self):
        scenarios, best, hourly, _ = run_analysis.calculate_tariffs()
        self.assertEqual(len(scenarios), 9)
        self.assertEqual(set(best["requested_shift_percent"]), {0, 10, 20})
        self.assertTrue(
            np.allclose(scenarios["annual_consumption_kwh"], 3600.0)
        )
        self.assertTrue(
            (
                scenarios["actual_shift_percent_of_peak"]
                <= scenarios["flexible_peak_cap_percent"]
            ).all()
        )
        self.assertEqual(len(hourly), 9 * 24)

    def test_utc_hourly_aggregation_rejects_incomplete_hours(self):
        index = pd.date_range(
            "2025-01-01", periods=8, freq="15min", tz="UTC"
        ).delete(3)
        raw = pd.DataFrame(
            {
                "timestamp_utc": index,
                "demand_mw": np.arange(len(index), dtype=float),
                "wind_mw": np.arange(len(index), dtype=float) * 2,
            }
        )
        hourly = run_analysis._hourly_mean(
            raw, "demand_mw", pd.date_range(
                "2025-01-01", periods=2, freq="h", tz="UTC"
            )
        )
        self.assertTrue(np.isnan(hourly.loc[index[0].floor("h"), "demand_mw"]))
        self.assertEqual(hourly.iloc[1]["demand_mw"], 4.5)


if __name__ == "__main__":
    unittest.main()
