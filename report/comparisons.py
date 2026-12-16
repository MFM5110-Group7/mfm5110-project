"""Compare dynamic variance benchmarks on the fixed 2015–2024 sample."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.config import DATA_PROCESSED, INDICES, OUT_FORECASTS, ROOT
from src.evaluation import dm, qlike, validate_forecasts

OUT = ROOT / "outputs" / "report"
N, TEST_DAYS = 1944, 486
LAMBDA, DAYS, COST, TARGET = 0.94, 252, 0.001, 0.15
names = {code: info["name_en"] for code, info in INDICES.items()}


def overlay(log_r, h, target):
    # Exposures chosen from past information. Cash earns zero.
    ret = np.expm1(log_r / 100)
    w = np.minimum(1.0, TARGET / (np.sqrt(DAYS * h) / 100)) if target else np.ones_like(ret)
    return performance(ret, w)


def performance(ret, w):
    """Apply one-way costs to changes from the previous post-return holding."""
    net, pre = [], 0.0
    for signal, r in zip(w, ret, strict=True):
        # Charge the purchase from cash and subsequent changes in the risky holding.
        day = signal * r - COST * abs(signal - pre)
        net.append(day)
        pre = signal * (1 + r) / (1 + day)
    net = np.array(net)
    wealth = np.r_[1.0, (1 + net).cumprod()]
    vol = net.std(ddof=1) * np.sqrt(DAYS)
    return [
        w.mean(),
        100 * vol,
        100 * (wealth[-1] ** (DAYS / len(ret)) - 1),
        net.mean() * DAYS / vol,
        100 * (1 - wealth / np.maximum.accumulate(wealth)).max(),
    ]


def inputs():
    """Fail before scoring if a forecast is missing or the report sample changed."""
    r = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", index_col=0, parse_dates=True)
    if (
        len(r) != N + TEST_DAYS
        or set(r) != set(names)
        or r.index[N] != pd.Timestamp("2022-12-29")
        or r.index[-1] != pd.Timestamp("2024-12-31")
    ):
        raise ValueError("Expected the four-index sample with 486 test dates ending in 2024")
    arma, garch = (
        pd.read_csv(OUT_FORECASTS / file, dtype={"index": str}, parse_dates=["date"])
        for file in ("arma_forecasts.csv", "garch_forecasts.csv")
    )
    validate_forecasts(r, N, arma, garch)
    if not garch.dist.eq("t").all():
        raise ValueError("The report uses Student-t innovations for all three GARCH families")
    return r, arma, garch


def main(r, g):
    data = {}
    sims = []
    for key, name in names.items():
        path = g[(g["index"] == key) & (g.model == "GARCH")].set_index("date").sort_index()
        y = r[key].to_numpy()
        h = path.h.to_numpy()
        # At t, both dynamic benchmarks stop at t-1.
        ew = np.empty(len(y))
        ew[0] = np.nan
        ew[1] = y[0] ** 2
        for t in range(2, len(y)):
            ew[t] = LAMBDA * ew[t - 1] + (1 - LAMBDA) * y[t - 1] ** 2
        hist = r[key].expanding().var(ddof=1).shift().iloc[N:].to_numpy()
        roll = r[key].rolling(22).var(ddof=1).shift().iloc[N:].to_numpy()
        np.testing.assert_allclose(roll, [np.var(y[t - 22 : t], ddof=1) for t in range(N, len(y))])
        data[name] = pd.DataFrame(
            {
                "date": path.index,
                "index": name,
                "actual": y[N:],
                "Historical": hist,
                "EWMA": ew[N:],
                "Rolling22": roll,
                "GARCH-t": h,
            }
        )
        for target in (False, True):
            sims.append([name, "Target" if target else "Passive", *overlay(y[N:], h, target)])
    panel = pd.concat(data.values(), ignore_index=True)
    panel.to_csv(OUT / "variance_paths.csv", index=False)
    sims = pd.DataFrame(
        sims,
        columns=[
            "index",
            "rule",
            "exposure",
            "ann_vol_pct",
            "CAGR_pct",
            "Sharpe",
            "max_drawdown_pct",
        ],
    )
    sims.to_csv(OUT / "risk_sizing.csv", index=False)
    scores, tests = [], []
    for name, df in [*data.items(), ("Pooled", panel)]:
        losses = {}
        for method in ["Historical", "EWMA", "Rolling22", "GARCH-t"]:
            y2, h = df.actual**2, df[method]
            if not np.isfinite(h).all() or (h <= 0).any():
                raise ValueError(f"Invalid variance for {name} / {method}")
            loss = qlike(y2, h)
            losses[method] = pd.Series(loss, index=df.date).groupby(level=0).mean().to_numpy()
            scores.append(
                [
                    name,
                    method,
                    len(df),
                    (y2 - h).abs().mean(),
                    np.sqrt(((y2 - h) ** 2).mean()),
                    loss.mean(),
                ]
            )
        for base in ["EWMA", "Rolling22"]:
            d = losses["GARCH-t"] - losses[base]
            np.testing.assert_equal(len(d), TEST_DAYS)
            tests.append([name, base, len(d), d.mean(), *dm(d)])
    scores = pd.DataFrame(scores, columns=["index", "method", "N", "MAE_var", "RMSE_var", "QLIKE"])
    tests = pd.DataFrame(tests, columns=["index", "benchmark", "dates", "difference", "DM", "p"])
    tests["Holm_p"] = multipletests(tests.p, method="holm")[1]
    scores.to_csv(OUT / "variance_scores.csv", index=False)
    tests.to_csv(OUT / "qlike_tests.csv", index=False)
    print(
        scores.round(5).to_string(index=False),
        tests.round(5).to_string(index=False),
        sims.round(4).to_string(index=False),
        sep="\n",
    )
