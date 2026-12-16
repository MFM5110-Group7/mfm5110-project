"""Reproduce residual and proxy checks directly from the archived forecasts and OHLC data."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.arima.model import ARIMA

from src.config import OUT_TABLES
from src.evaluation import HAC_LAG, dm
from src.robustness import quote_frames, range_proxy

from .comparisons import OUT, TEST_DAYS, N, names

LAGS = 20
FAMILIES = ("GARCH", "GJR-GARCH", "EGARCH")


def lag_rows(e):
    # Row t is [1, e(t-1), ..., e(t-20)]. Never use the current error.
    return sm.add_constant(
        np.lib.stride_tricks.sliding_window_view(e, LAGS + 1)[:, :-1][:, ::-1], has_constant="add"
    )


def adjust(train, actual, forecast):
    x = lag_rows(train)
    b = np.linalg.lstsq(x, train[LAGS:], rcond=None)[0]
    past = np.r_[train[-LAGS:], actual - forecast]
    return forecast + lag_rows(past) @ b


def test_errors(e):
    fit = sm.OLS(e[LAGS:], lag_rows(e)).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAG, "use_correction": True}
    )
    return float(fit.wald_test(np.eye(LAGS + 1)[1:], use_f=False, scalar=True).pvalue)


def scores(e):
    return np.mean(np.abs(e)), np.sqrt(np.mean(e**2))


def run(ret, arma, garch):
    param = pd.read_csv(OUT_TABLES / "table06_arma_params.csv", dtype={"index": str})
    quotes = quote_frames(ret)
    diagnostics, paths, volatility, scale = [], [], [], []
    for code, name in names.items():
        y = ret[code].to_numpy()
        dates = ret.index[N:]
        a = arma[arma["index"] == code].sort_values("date")
        forecasts = {
            family: frame.sort_values("date")
            for family, frame in garch[garch["index"] == code].groupby("model")
        }
        scale_forecast = forecasts["GARCH"].sigma.to_numpy()
        for rule, col in [("AIC", "yhat_arma"), ("BIC", "yhat_bic")]:
            rows = param[(param["index"] == code) & (param.criterion == rule)]
            p, q = int(rows.p.iloc[0]), int(rows.q.iloc[0])
            model = ARIMA(y[:N], order=(p, 0, q), trend="c")
            fit = model.filter(rows.set_index("param").loc[model.param_names, "coef"].to_numpy())
            np.testing.assert_allclose(fit.forecast()[0], a[col].iloc[0], atol=1e-7)
            lb = acorr_ljungbox(fit.resid, lags=[LAGS], model_df=p + q).lb_pvalue.iloc[0]
            base = a[col].to_numpy()
            revised = adjust(fit.resid, y[N:], base)
            e0, e1 = y[N:] - base, y[N:] - revised
            diagnostics.append(
                [
                    name,
                    rule,
                    lb,
                    test_errors(e0),
                    test_errors(e1),
                    test_errors(e0 / scale_forecast),
                    *scores(e0),
                    *scores(e1),
                ]
            )
            paths.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "market": name,
                        "rule": rule,
                        "actual": y[N:],
                        "base": base,
                        "adjusted": revised,
                    }
                )
            )
        ranges = range_proxy(quotes[code])
        rs = ranges.RS_gap.to_numpy()
        pk = ranges.Parkinson_gap.to_numpy()
        mean = ret[code].expanding().mean().shift().to_numpy()[N:]
        k = np.std(y[:N], ddof=1) / np.mean(abs(y[:N] - np.mean(y[:N])))
        scale.append([name, k])
        panel = pd.DataFrame(
            {
                "date": dates,
                "market": name,
                "absolute": abs(y[N:]),
                "scaled": k * abs(y[N:] - mean),
                "RS": np.sqrt(rs[N:]),
                "Parkinson": np.sqrt(pk[N:]),
                "historical": ret[code].expanding().std().shift().to_numpy()[N:],
            }
        )
        for family in FAMILIES:
            panel[family] = forecasts[family].sigma.to_numpy()
        volatility.append(panel)
    err = pd.DataFrame(
        diagnostics,
        columns=[
            "market",
            "rule",
            "train_LB_p",
            "raw_p",
            "adjusted_p",
            "standardized_p",
            "MAE_base",
            "RMSE_base",
            "MAE_adj",
            "RMSE_adj",
        ],
    )
    corrected = multipletests(
        err[["raw_p", "adjusted_p", "standardized_p"]].to_numpy().ravel(), method="holm"
    )[1]
    err[["base_Holm", "adj_Holm", "std_Holm"]] = corrected.reshape(-1, 3)
    err.to_csv(OUT / "residual_tests.csv", index=False)
    paths = pd.concat(paths, ignore_index=True)
    paths.to_csv(OUT / "correction_paths.csv", index=False)
    pooled = []
    for rule, f in paths.groupby("rule"):
        e0, e1 = f.actual - f.base, f.actual - f.adjusted
        diff = (e1**2 - e0**2).groupby(f.date).mean().to_numpy()
        np.testing.assert_equal(len(diff), TEST_DAYS)
        pooled.append([rule, *scores(e0), *scores(e1), *dm(diff)])
    pool = pd.DataFrame(
        pooled, columns=["rule", "MAE_base", "RMSE_base", "MAE_adj", "RMSE_adj", "DM", "p"]
    )
    pool["Holm_p"] = multipletests(pool.p, method="holm")[1]
    pool.to_csv(OUT / "correction_scores.csv", index=False)
    pd.DataFrame(scale, columns=["market", "factor"]).to_csv(OUT / "scale_factors.csv", index=False)
    panel = pd.concat(volatility, ignore_index=True)
    if len(panel) != TEST_DAYS * len(names) or panel.isna().any().any():
        raise ValueError("Incomplete volatility proxy panel")
    panel.to_csv(OUT / "proxy_paths.csv", index=False)
    results, tests = [], []
    for proxy in ["absolute", "scaled", "RS", "Parkinson"]:
        for method in ["historical", *FAMILIES]:
            loss = panel[proxy] - panel[method]
            results.append([proxy, method, *scores(loss)])
            if method != "historical":
                delta = loss**2 - (panel[proxy] - panel.historical) ** 2
                tests.append([proxy, method, *dm(delta.groupby(panel.date).mean().to_numpy())])
    results = pd.DataFrame(results, columns=["proxy", "method", "MAE", "RMSE"])
    tests = pd.DataFrame(tests, columns=["proxy", "method", "DM", "p"])
    tests["Holm_p"] = multipletests(tests.p, method="holm")[1]
    out = results.merge(tests, how="left", on=["proxy", "method"], validate="1:1")
    out.to_csv(OUT / "volatility_proxies.csv", index=False)
    for frame in [err, pool, out]:
        print(frame.round(6).to_string(index=False))
