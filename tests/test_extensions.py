"""Regression checks for the exploratory extensions."""
import importlib
import unittest

import numpy as np
import pandas as pd
from scipy.stats import t

from src.config import DATA_PROCESSED, OUT_FORECASTS, OUT_TABLES, TRAIN_FRAC
from src.robustness import joint_test, quote_frames, range_proxy, ridge_path

joint = importlib.import_module("scripts.04b_joint")


class JointTests(unittest.TestCase):
    def test_independent_recursion_and_likelihood(self):
        y = np.random.default_rng(4).normal(size=100)
        x = np.array([.05, .4, -.3, .1, .95, .13, 5.])
        mu, phi, theta, omega, alpha, beta, nu = params = joint.unpack(x)
        e, h = joint.filter_series(y, params)
        last, error, variance, ll = mu, 0., omega/(1-alpha-beta), 0.
        for i, obs in enumerate(y):
            error = obs - mu - phi*(last-mu) - theta*error
            self.assertAlmostEqual(error, e[i])
            self.assertAlmostEqual(variance, h[i])
            ll += t.logpdf(error, df=nu, scale=np.sqrt(variance*(nu-2)/nu))
            variance = omega + alpha*error**2 + beta*variance
            last = obs
        self.assertAlmostEqual(joint.objective(x, y), -ll, places=8)

    def test_joint_no_lookahead_across_refit(self):
        y = np.random.default_rng(191).normal(size=170)
        base, fits = joint.rolling(y, 150)
        y[160:] *= -2
        changed, _ = joint.rolling(y, 150)
        self.assertEqual(list(fits.n_obs), [150, 160])
        np.testing.assert_allclose(base.loc[:10, ["yhat_joint", "h"]], changed.loc[:10, ["yhat_joint", "h"]])

    def test_shrinkage_constraints(self):
        for ratio, result in [(-.1, 0.), (.6, .6), (2., 1.)]:
            part = pd.DataFrame({"yhat_joint":[1., 2.], "actual":[ratio, 2*ratio]})
            self.assertAlmostEqual(joint.shrink_weight(part), result)
        self.assertEqual(joint.shrink_weight(part.assign(yhat_joint=0.)), 0.)


class ProxyTests(unittest.TestCase):
    def test_gap_in_both_proxies(self):
        df = pd.DataFrame(dict(open=[100., 102.], close=[100., 103.],
                               high=[100., 105.], low=[100., 101.]))
        row = range_proxy(df).iloc[0]
        g = np.log(102/100)**2
        self.assertAlmostEqual(row.Parkinson_gap, 10000*(g+np.log(105/101)**2/(4*np.log(2))))
        self.assertAlmostEqual(row.RS_gap, 10000*(g+np.log(105/102)*np.log(105/103)
                                                   + np.log(101/102)*np.log(101/103)))
        with self.assertRaisesRegex(ValueError, "OHLC"):
            range_proxy(df.assign(high=100.))

    def test_no_ridge_lookahead(self):
        rng = np.random.default_rng(99)
        dates = pd.date_range("2019-01-01", periods=161)
        y = pd.Series(rng.normal(size=160), index=dates[1:])
        quotes = pd.DataFrame(dict(open=1., high=1.1, low=.9, close=1.), index=dates)
        f, scores = ridge_path(y, quotes, 120, 95)
        y.iloc[130:] += 20
        quotes.iloc[131:, :] *= 2
        f2, scores2 = ridge_path(y, quotes, 120, 95)
        pd.testing.assert_frame_equal(scores, scores2)
        np.testing.assert_allclose(f[:11], f2[:11])


class ArtifactTests(unittest.TestCase):
    def test_joint_forecasts_and_ranges(self):
        ret = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", parse_dates=["date"], index_col="date")
        split = int(len(ret)*TRAIN_FRAC)
        fc = joint_test(ret, split)
        self.assertEqual(len(fc), len(ret.columns)*(len(ret)-split))
        proxies = pd.read_csv(OUT_FORECASTS / "range_proxies.csv", parse_dates=["date"], dtype={"index":str})
        for code, quotes in quote_frames(ret).items():
            actual = proxies[proxies["index"] == code].set_index("date")[["RS_gap", "Parkinson_gap"]]
            pd.testing.assert_frame_equal(actual, range_proxy(quotes).iloc[split:])

    def test_joint_predictions_match_saved_refits(self):
        ret = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", index_col="date")
        fc = pd.read_csv(OUT_FORECASTS / "joint_forecasts.csv", dtype={"index":str})
        fits = pd.read_csv(OUT_FORECASTS / "joint_refits.csv", dtype={"index":str})
        for code in ret:
            sub = fc[fc["index"] == code].set_index("n_obs")
            for _, row in fits[fits["index"] == code].iterrows():
                i = row.n_obs
                y = ret[code].to_numpy()[:i]
                params = row[joint.NAMES].to_numpy(float)
                e, h = joint.filter_series(y, params)
                mu, phi, theta, omega, a, b, _ = params
                self.assertAlmostEqual(sub.loc[i, "h"], omega + a*e[-1]**2 + b*h[-1])
                self.assertAlmostEqual(sub.loc[i, "yhat_joint"], mu + phi*(y[-1]-mu) + theta*e[-1])

    def test_pooled_scores(self):
        panel = pd.read_csv(OUT_FORECASTS / "return_panel.csv")
        scores = pd.read_csv(OUT_TABLES / "table11_return_forecast_eval.csv")
        pool = scores[scores["index"].eq("Pooled")].set_index("model")
        for model, col in [("Joint-t", "joint"), ("Shrink", "shrink"), ("Ridge-ARX", "ridge"),
                           ("Zero (RW)", "zero"), ("ARMA-AIC", "arma"), ("ARMA-BIC", "bic")]:
            error = panel.actual - panel["yhat_"+col]
            self.assertAlmostEqual(pool.loc[model, "MAE"], error.abs().mean())
            self.assertAlmostEqual(pool.loc[model, "RMSE"], np.sqrt((error**2).mean()))
        vol = pd.read_csv(OUT_TABLES / "table12_vol_forecast_eval.csv", dtype={"index":str})
        alt = pd.read_csv(OUT_TABLES / "table19_proxy_scores.csv", dtype={"index":str})
        for metric in ["RMSE_vol", "MAE_vol", "RMSE_var", "MAE_var", "QLIKE"]:
            pd.testing.assert_series_equal(vol.set_index(["index","model"])[metric].sort_index(),
                alt[alt.proxy == "r2"].set_index(["index","model"])[metric].sort_index())
