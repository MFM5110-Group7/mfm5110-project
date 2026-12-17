"""Supplementary comparisons on the same out-of-sample dates as the main tables."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from src.evaluation import calibration, dm, qlike

from .comparisons import TEST_DAYS, names


def volatility_scores(panel, models):
    """Compare all seven forecasts on every volatility proxy, in percentage points."""
    rows = []
    for proxy in ("absolute", "scaled", "RS", "Parkinson"):
        errors = panel[models].sub(panel[proxy], axis=0)
        for model in models:
            e = errors[model]
            statistic, p = np.nan, np.nan
            if model != "Historical":
                d = (e**2 - errors.Historical**2).groupby(panel.date).mean()
                statistic, p = dm(d.to_numpy())
            rows.append([proxy, model, e.abs().mean(), np.sqrt((e**2).mean()), statistic, p])
    scores = pd.DataFrame(rows, columns=["proxy", "method", "MAE", "RMSE", "DM", "p"])
    mask = scores.method != "Historical"
    scores.loc[mask, "Holm_p"] = multipletests(scores.loc[mask, "p"], method="holm")[1]
    return scores


def variance_scores(panel, models):
    """Square the range measures, which already include the overnight component."""
    rows = []
    for proxy in ("absolute", "RS", "Parkinson"):
        target = panel[proxy].to_numpy() ** 2
        for model in models:
            h = panel[model].to_numpy() ** 2
            e = target - h
            rows.append(
                [
                    "r2" if proxy == "absolute" else proxy,
                    model,
                    np.abs(e).mean(),
                    np.sqrt((e**2).mean()),
                    qlike(target, h).mean(),
                ]
            )
    return pd.DataFrame(rows, columns=["proxy", "method", "MAE", "RMSE", "QLIKE"])


def market_effects(panel):
    """Calculate a pooled comparison, each market and all four leave-one-out samples."""
    rows = []
    samples = [("All", panel)]
    for name in names.values():
        samples.extend(
            [(name, panel[panel.market == name]), ("Ex " + name, panel[panel.market != name])]
        )
    for name, frame in samples:
        loss = frame[["EWMA", "EGARCH"]].sub(frame.absolute, axis=0) ** 2
        daily = (loss.EWMA - loss.EGARCH).groupby(frame.date).mean()
        if len(daily) != TEST_DAYS:
            raise ValueError(f"Incomplete comparison for {name}")
        first, second = np.sqrt(loss.mean())
        rows.append(
            [
                name,
                len(daily),
                first,
                second,
                100 * (1 - second / first),
                daily.mean(),
                *dm(daily.to_numpy()),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=["sample", "days", "EWMA_RMSE", "EGARCH_RMSE", "gain_pct", "delta", "DM", "raw_p"],
    )


def calibration_tests(arma, garch):
    """Score the conditional second moment against r². Retain the variance-only sensitivity."""
    rows = []
    for code, name in names.items():
        a = arma[arma["index"] == code].sort_values("date")
        for model, col in [("ARMA-AIC", "yhat_arma"), ("ARMA-BIC", "yhat_bic")]:
            fit = calibration(a.actual.to_numpy(), a[col].to_numpy())
            rows.append(dict(market=name, model=model, target="r", **fit))
        for model in ("GARCH", "EGARCH"):
            g = garch[(garch["index"] == code) & (garch.model == model)].sort_values("date")
            if (
                not g.date.reset_index(drop=True).equals(a.date.reset_index(drop=True))
                or not np.isfinite(g.mu).all()
            ):
                raise ValueError("Missing or misaligned GARCH conditional means")
            target = g.actual.to_numpy() ** 2
            h = g.h.to_numpy()
            fit = calibration(target, h + g.mu.to_numpy() ** 2)
            rows.append(
                dict(
                    market=name,
                    model=model,
                    target="r2",
                    variance_only_p=calibration(target, h)["p"],
                    **fit,
                )
            )
    table = pd.DataFrame(rows)
    table["Holm_p"] = multipletests(table.p, method="holm")[1]
    return table


def clark_west(arma):
    """One-sided adjusted MSPE test against zero, conditional on the selected orders."""
    rows = []
    for rule, col in [("AIC", "yhat_arma"), ("BIC", "yhat_bic")]:
        # e0² - e1² + (f0 - f1)² simplifies to 2*r*f1 when f0 = 0.
        daily = (2 * arma.actual * arma[col]).groupby(arma.date).mean().to_numpy()
        statistic, _ = dm(daily)
        rows.append([rule, len(daily), daily.mean(), statistic, norm.sf(statistic)])
    table = pd.DataFrame(rows, columns=["rule", "days", "adjusted_gain", "CW_HAC", "one_sided_p"])
    table["Holm_p"] = multipletests(table.one_sided_p, method="holm")[1]
    return table
