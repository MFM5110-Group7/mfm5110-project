"""Regression tests for the nine-page report's archived sample and comparisons."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from report import comparisons, diagnostics, evidence, sensitivity
from src.evaluation import dm


class ReportTests(unittest.TestCase):
    def test_error_adjustment_only_uses_past_returns(self):
        rng = np.random.default_rng(7)
        train = rng.normal(size=300)
        actual = rng.normal(size=60)
        base = rng.normal(size=60)
        original = sensitivity.adjust(train, actual, base)
        altered = actual.copy()
        altered[25:] += 10
        revised = sensitivity.adjust(train, altered, base)
        np.testing.assert_allclose(revised[:26], original[:26])
        self.assertNotAlmostEqual(revised[26], original[26])

    def test_paired_inference_uses_daily_losses(self):
        x = np.random.default_rng(2).normal(size=(100, 2))
        with patch.object(evidence, "REPS", 200):
            results = evidence.interval(x)
        for i in range(2):
            np.testing.assert_allclose(results.loc[i, ["DM", "p"]], dm(x[:, i]))
            self.assertGreaterEqual(results.Holm[i], results.p[i])

    def test_clark_west_adjustment_is_paired_by_day(self):
        r, arma, _ = comparisons.inputs()
        result = diagnostics.clark_west(arma)
        for i, col in enumerate(["yhat_arma", "yhat_bic"]):
            adjusted = arma.actual**2 - (arma.actual - arma[col]) ** 2 + arma[col] ** 2
            daily = adjusted.groupby(arma.date).mean()
            self.assertEqual(len(daily), len(r) - comparisons.N)
            self.assertAlmostEqual(result.loc[i, "CW_HAC"], dm(daily.to_numpy())[0])
        np.testing.assert_allclose(result.one_sided_p, [0.36431705, 0.23702083], atol=1e-8)

    def test_mz_uses_second_moments_and_corrects_sixteen_tests(self):
        _, a, g = comparisons.inputs()
        table = diagnostics.calibration_tests(a, g)
        self.assertEqual(len(table), 16)
        self.assertAlmostEqual(table.Holm_p.min(), 0.18948711)
        self.assertTrue(table.Holm_p.gt(0.05).all())
        second = table[table.target == "r2"]
        self.assertEqual(len(second), 8)
        self.assertTrue(second.variance_only_p.gt(0.05).all())
        self.assertFalse(np.allclose(second.p, second.variance_only_p))

    def test_rebuild_from_archived_inputs(self):
        r, arma, garch = comparisons.inputs()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            with (
                patch.object(comparisons, "OUT", out),
                patch.object(sensitivity, "OUT", out),
                patch.object(evidence, "OUT", out),
                patch.object(evidence, "REPS", 100),
            ):
                comparisons.main(r, garch)
                sensitivity.run(r, arma, garch)
                evidence.main(r, arma, garch)
            self.assertEqual(len(list(out.glob("*.csv"))), 20)
            vol = pd.read_csv(out / "volatility_proxies.csv")
            var = pd.read_csv(out / "variance_proxies.csv")
            for frame, n in [(vol, 4), (var, 3)]:
                self.assertEqual(len(frame), n * 7)
                for _, sample in frame.groupby("proxy"):
                    self.assertEqual(set(sample.method), set(evidence.models))
            self.assertEqual(vol.Holm_p.notna().sum(), 24)
            leaders = var.loc[var.groupby("proxy").QLIKE.idxmin()].set_index("proxy")
            self.assertEqual(
                leaders.method.to_dict(), {"RS": "EWMA", "Parkinson": "GJR-GARCH", "r2": "GARCH"}
            )
            self.assertEqual((vol.loc[vol.groupby("proxy").MAE.idxmin()].method == "EWMA").sum(), 3)
            effects = pd.read_csv(out / "market_effects.csv").set_index("sample")
            self.assertEqual(len(effects), 9)
            self.assertAlmostEqual(effects.loc["Ex ChiNext", "gain_pct"], 0.20805125)
            self.assertAlmostEqual(
                effects.loc["All", "delta"],
                effects.loc[list(comparisons.names.values()), "delta"].mean(),
            )
            portfolio = pd.read_csv(out / "implementation.csv")
            self.assertTrue(portfolio.gross_CAGR_pct.ge(portfolio.CAGR_pct).all())
            scores = (
                pd.read_csv(out / "time_scores.csv").query("period == 'Full'").set_index("model")
            )
            self.assertEqual(set(scores.index), set(evidence.models))
            self.assertTrue(scores.days.eq(486).all())
            self.assertAlmostEqual(scores.loc["EGARCH", "RMSE"], 1.15698135)
            self.assertAlmostEqual(scores.loc["EWMA", "MAE"], 0.79200844)
            paths = pd.read_csv(out / "figure_paths.csv")
            self.assertAlmostEqual(paths.cum_gain.iloc[-1], 15.765715)
            intervals = pd.read_csv(out / "paired_intervals.csv").set_index("comparison")
            self.assertAlmostEqual(
                paths.daily_gain.mean(), intervals.loc["EGARCH vs EWMA", "delta"]
            )
            mcs = pd.read_csv(out / "expanded_mcs.csv")
            self.assertEqual(len(mcs), 2 * 3 * 7)
            self.assertFalse(mcs.duplicated(["loss", "block", "model"]).any())
            self.assertTrue(mcs.in90.eq(mcs.p > 0.1).all())
