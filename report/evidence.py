"""Paired model comparisons and implementation checks for Group 7."""

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from src.config import OUT_FORECASTS, SEED
from src.evaluation import BLOCKS, HAC_LAG
from src.evaluation import MCS_REPS as REPS

from . import diagnostics
from .comparisons import DAYS, OUT, TARGET, TEST_DAYS, N, names, performance

models = ["Historical", "Rolling22", "EWMA", "GARCH", "GJR-GARCH", "EGARCH", "Joint-t"]
keys = ["date", "market"]


def read(name, directory=None):
    directory = directory or OUT
    return pd.read_csv(directory / (name + ".csv"), dtype={"index": str}, parse_dates=["date"])


def load(r, a):
    v = read("variance_paths").rename(columns={"index": "market"})
    p = read("proxy_paths")
    j = read("joint_forecasts", OUT_FORECASTS).query("sample=='test'").copy()
    a = a.copy()
    a["market"] = a["index"].map(names)
    j["market"] = j["index"].map(names)
    for code in names:
        x = j[j["index"] == code].sort_values("date")
        if not pd.DatetimeIndex(x.date).equals(r.index[N:]):
            raise ValueError(f"Joint forecast dates differ for {code}")
        np.testing.assert_array_equal(x.n_obs, np.arange(N, len(r)))
        np.testing.assert_allclose(x.actual, r[code].iloc[N:], atol=1e-10)
    j["Joint-t"] = np.sqrt(j.h)
    for frame in [
        p,
        j[keys + ["Joint-t"]],
        a[keys + ["yhat_bic", "actual"]].rename(columns={"actual": "check"}),
    ]:
        v = v.merge(frame, how="outer", on=keys, validate="1:1")
    if (
        len(v) != TEST_DAYS * len(names)
        or v.isna().any().any()
        or v.groupby("date").size().ne(len(names)).any()
    ):
        raise ValueError("Incomplete or misaligned daily forecast panel")
    np.testing.assert_allclose(v.check, v.actual, atol=1e-10)
    np.testing.assert_allclose(v.absolute, v.actual.abs())
    np.testing.assert_allclose(v.GARCH**2, v["GARCH-t"])
    for m in models[:3]:
        v[m] = np.sqrt(v[m])
    np.testing.assert_allclose(v.Historical, v.historical)
    if not np.isfinite(v[models]).all().all() or (v[models] <= 0).any().any():
        raise ValueError("Expected positive finite volatility forecasts")
    return v.sort_values(keys)


def periodic(errors):
    out = []
    for label, x in [
        ("Full", errors),
        ("2023", errors.loc["2023"]),
        ("2024", errors.loc["2024"]),
        (
            "Ex Sep-Oct 2024",
            errors.loc[~((errors.index.year == 2024) & errors.index.month.isin([9, 10]))],
        ),
    ]:
        for m in models:
            out.append(
                [label, m, x.index.nunique(), x[m].abs().mean(), np.sqrt((x[m] ** 2).mean())]
            )
    return pd.DataFrame(out, columns=["period", "model", "days", "MAE", "RMSE"])


def interval(x):
    # Keep all four markets together. Each row is a trading date.
    n = len(x)
    diff = x.mean(axis=0)
    z = x - diff
    v = (z * z).sum(axis=0) + 2 * sum(
        (1 - k / (HAC_LAG + 1)) * (z[k:] * z[:-k]).sum(axis=0) for k in range(1, HAC_LAG + 1)
    )
    se = np.sqrt(v) / n
    p = 2 * norm.sf(abs(diff / se))
    res = pd.DataFrame(
        {
            "delta": diff,
            "SE": se,
            "HAC_lo": diff - 1.96 * se,
            "HAC_hi": diff + 1.96 * se,
            "DM": diff / se,
            "p": p,
            "Holm": multipletests(p, method="holm")[1],
        }
    )
    # Circular moving blocks. The same sampled dates apply to all series.
    for block in sorted(BLOCKS):
        rng = np.random.default_rng(SEED)
        starts = rng.integers(0, n, size=(REPS, int(np.ceil(n / block))))
        idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(REPS, -1)[:, :n]
        for i in range(x.shape[1]):
            res.loc[i, [f"lo{block}", f"hi{block}"]] = np.quantile(
                x[:, i][idx].mean(axis=1), [0.025, 0.975]
            )
    return res


def strategies(v, r):
    out = []
    for code, name in names.items():
        x = v.loc[v.market == name].sort_values("date")
        ret = np.expm1(x.actual.to_numpy() / 100)
        w = np.minimum(1, 100 * TARGET / (np.sqrt(DAYS) * x.GARCH.to_numpy()))
        fixed = min(1, 100 * TARGET / (np.sqrt(DAYS) * r[code].iloc[:N].std()))
        rules = {
            "Passive": np.ones_like(w),
            "Same close": w,
            "Matched ex post": np.full_like(w, w.mean()),
            "Training constant": np.full_like(w, fixed),
            "Delayed": np.r_[0.0, w[:-1]],
        }
        for rule, weights in rules.items():
            exposure, vol, cagr, *_ = performance(ret, weights)
            gross = 100 * ((1 + ret * weights).prod() ** (DAYS / len(ret)) - 1)
            out.append([name, rule, 100 * exposure, vol, cagr, gross])
    df = pd.DataFrame(
        out, columns=["market", "rule", "weight_pct", "vol_pct", "CAGR_pct", "gross_CAGR_pct"]
    )
    mean = df.groupby("rule", as_index=False).mean(numeric_only=True)
    mean["market"] = "Mean"
    return pd.concat([df, mean], ignore_index=True)


def main(r, arma, garch):
    v = load(r, arma)
    diagnostics.volatility_scores(v, models).to_csv(OUT / "volatility_proxies.csv", index=False)
    diagnostics.variance_scores(v, models).to_csv(OUT / "variance_proxies.csv", index=False)
    diagnostics.market_effects(v).to_csv(OUT / "market_effects.csv", index=False)
    diagnostics.calibration_tests(arma, garch).to_csv(OUT / "calibration.csv", index=False)
    diagnostics.clark_west(arma).to_csv(OUT / "clark_west.csv", index=False)
    errors = v[models].sub(v.absolute, axis=0)
    errors.index = v.date
    scores = periodic(errors)
    scores.to_csv(OUT / "time_scores.csv", index=False)
    print(scores.pivot(index="model", columns="period", values="RMSE").round(5))
    rows = []
    for loss, series in [("AE", abs(errors)), ("SE", errors**2)]:
        panel = series.groupby(level=0).mean()
        for b in BLOCKS:
            m = MCS(
                panel,
                size=0.10,
                reps=REPS,
                block_size=b,
                method="r",
                bootstrap="stationary",
                seed=SEED,
            )
            m.compute()
            for key, val in m.pvalues.iloc[:, 0].items():
                rows.append([loss, b, key, val, val > 0.10])
    conf = pd.DataFrame(rows, columns=["loss", "block", "model", "p", "in90"])
    print(conf.pivot(index="model", columns=["loss", "block"], values="p"))
    conf.to_csv(OUT / "expanded_mcs.csv", index=False)
    daily = (errors**2).groupby(level=0).mean()
    z = pd.DataFrame(index=daily.index)
    z["BIC vs zero"] = ((v.actual - v.yhat_bic) ** 2 - v.actual**2).groupby(v.date).mean()
    z["EGARCH vs historical"] = daily.EGARCH - daily.Historical
    z["EGARCH vs EWMA"] = daily.EGARCH - daily.EWMA
    z["GARCH vs EWMA QLIKE"] = (
        (v.actual**2 * (1 / v["GARCH-t"] - 1 / v.EWMA**2) + np.log(v["GARCH-t"] / v.EWMA**2))
        .groupby(v.date)
        .mean()
    )
    if len(z) != TEST_DAYS or not np.isfinite(z.to_numpy()).all():
        raise ValueError("Invalid paired daily losses")
    # Record loss reductions so that positive values favor the fitted model.
    ci = interval(-z.to_numpy())
    ci.insert(0, "comparison", z.columns)
    print(ci.round(6).to_string(index=False))
    ci.to_csv(OUT / "paired_intervals.csv", index=False)
    out = np.sqrt(daily.rolling(22).mean()).add_prefix("RMSE_")
    out["daily_gain"] = -z["EGARCH vs EWMA"]
    out["cum_gain"] = out.daily_gain.cumsum()
    out["relative_RMSE"] = out.RMSE_EWMA - out.RMSE_EGARCH
    out.to_csv(OUT / "figure_paths.csv")
    print(out.groupby(out.index.to_period("M")).daily_gain.agg(["sum"]).round(3).T.to_string())
    print(out.cum_gain.agg(["min", "max"]), out.iloc[-1].cum_gain)
    lead = out.cum_gain[out.cum_gain > 0].first_valid_index()
    low = out.cum_gain.idxmin()
    if lead is None or not pd.Timestamp("2024-09-30") <= low < lead:
        raise ValueError("The report's trough and recovery windows no longer match the data")
    pairs = []
    for label, period in [
        ("Through trough", v.date.between("2024-09-30", low)),
        ("Recovery", (v.date > low) & (v.date <= lead)),
    ]:
        sub = v.loc[period]
        pairs.append(
            [
                label,
                sub.date.min(),
                sub.date.max(),
                sub.date.nunique(),
                sub.absolute.mean(),
                sub.EWMA.mean(),
                sub.EGARCH.mean(),
            ]
        )
    pd.DataFrame(
        pairs, columns=["window", "first", "last", "sessions", "abs_return", "EWMA", "EGARCH"]
    ).to_csv(OUT / "shock_windows.csv", index=False)
    strat = strategies(v, r)
    print(strat.tail())
    strat.to_csv(OUT / "implementation.csv", index=False)
