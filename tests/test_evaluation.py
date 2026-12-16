import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".vendor"))
from src.config import DATA_PROCESSED, OUT_FORECASTS, TRAIN_FRAC
from src.evaluation import calibration, compare, daily_losses, dm, qlike, validate_forecasts


class EvaluationTests(unittest.TestCase):
    def test_dm_matches_hac_regression(self):
        d = np.random.default_rng(8).normal(size=90)
        fit = sm.OLS(d, np.ones((len(d), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
        np.testing.assert_allclose(dm(d), [fit.tvalues[0], fit.pvalues[0]])
        self.assertTrue(np.isnan(dm(np.zeros(90))[1]))

    def test_qlike_keeps_zero_observations(self):
        np.testing.assert_allclose(qlike(np.array([0., 2.]), np.array([2., 2.])), [np.log(2), 0])

    def test_mz_constant_and_variable(self):
        x = np.arange(80, dtype=float)
        y = x + np.random.default_rng(7).normal(size=80)
        constant = calibration(y, np.zeros_like(x))
        self.assertTrue(np.isnan(constant["beta"]))
        self.assertAlmostEqual(constant["alpha"], y.mean())
        fit = calibration(y, x)
        self.assertAlmostEqual(fit["beta"], np.polyfit(x, y, 1)[0])
        self.assertGreaterEqual(fit["p"], 0)

    def test_validate_saved_grid(self):
        ret = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", index_col="date", parse_dates=["date"])
        def read(name):
            return pd.read_csv(OUT_FORECASTS / name, parse_dates=["date"], dtype={"index": str})
        a, g = read("arma_forecasts.csv"), read("garch_forecasts.csv")
        split = int(TRAIN_FRAC * len(ret))
        validate_forecasts(ret, split, a, g)
        with self.assertRaises(ValueError):
            validate_forecasts(ret, split, a.iloc[1:], g)
        with self.assertRaises(ValueError):
            validate_forecasts(ret, split, a, pd.concat([g, g.iloc[:1]]))
        with self.assertRaises(ValueError):
            validate_forecasts(ret, split, a, g.assign(actual=g.actual + 1))
        with self.assertRaises(ValueError):
            validate_forecasts(ret, split, a, g.assign(convergence_flag=1))

    def test_equal_orders_share_mcs_membership(self):
        x = np.random.default_rng(2).uniform(size=60)
        frame = pd.DataFrame({"ARMA-AIC": x, "ARMA-BIC": x})
        for panel in (frame, frame.assign(zero=1-x)):
            dm_table, conf, _ = compare({("a", "return", "abs"): panel}, reps=100, blocks=[5])
            self.assertTrue(pd.isna(dm_table.DM_p.iloc[0]))
            self.assertEqual(conf.p_MCS.iloc[0], conf.p_MCS.iloc[1])

    def test_daily_pooling_and_mcs(self):
        rng = np.random.default_rng(23)
        dates = pd.date_range("2024-08-01", periods=75)
        returns, vol = [], []
        for code in ["a", "b"]:
            returns.append(pd.DataFrame(dict(index=code, date=dates, actual=rng.normal(size=75),
                                             yhat_arma=rng.normal(size=75), yhat_bic=rng.normal(size=75),
                                             yhat_const=0.01, yhat_zero=0.)))
            for m in ["GARCH", "EGARCH", "GJR-GARCH", "Constant variance"]:
                vol.append(pd.DataFrame(dict(index=code, date=dates, model=m, h=rng.uniform(.3, 3, 75))))
        panels, mz = daily_losses(pd.concat(returns), pd.concat(vol))
        self.assertEqual(len(mz), 16)
        for (code, market, loss), pooled in panels.items():
            if code == "Pooled":
                pd.testing.assert_frame_equal(pooled, (panels["a", market, loss] + panels["b", market, loss]) / 2)
        tests, conf, event = compare(panels, reps=100, blocks=[10])
        self.assertTrue(tests.H.eq(len(dates)).all())
        self.assertTrue((tests.Holm_p >= tests.DM_p).all())
        self.assertTrue(conf.groupby(["index", "market", "loss"]).in90.any().all())
        self.assertTrue((conf.in95 | ~conf.in90).all())
        self.assertTrue(event.event_days.eq(44).all())


if __name__ == "__main__":
    unittest.main()
