"""Regression tests for the nine-page report's archived sample and comparisons."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from report import comparisons, evidence, sensitivity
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
                evidence.main(r, arma)
            self.assertEqual(len(list(out.glob("*.csv"))), 16)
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
