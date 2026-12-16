"""Training-only ARMA grid, robust diagnostics and expanding AIC/BIC forecasts."""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tables import markdown as md  # noqa: E402
from src.config import (  # noqa: E402
    ARMA_MAX_P, ARMA_MAX_Q, ARMA_MAXITER, ARMA_REFIT_EVERY,
    DATA_PROCESSED, OUT_FORECASTS, OUT_TABLES, TRAIN_FRAC,
)


def fit_model(y, order, start_params=None):
    """Fit without expensive covariance calculations until an order is selected."""
    return ARIMA(y, order=order, trend="c").fit(
        start_params=start_params, cov_type="none", method_kwargs={"maxiter": ARMA_MAXITER})


def valid_fit(res):
    return (res.mle_retvals.get("converged", False)
            and np.isfinite([res.llf, res.aic, res.bic, *res.params]).all())


def select_orders(y_train):
    rows, params = [], {}
    for p in range(ARMA_MAX_P + 1):
        for q in range(ARMA_MAX_Q + 1):
            row = dict(p=p, q=q, n_params=p+q+2, converged=False)
            starts = {"default": None}
            if p and q:
                # Mixed ARMA likelihoods can have multiple local maxima.
                starts["zero"] = np.r_[np.mean(y_train), np.zeros(p + q), np.var(y_train)]
            messages = []
            for name, start in starts.items():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        res = fit_model(y_train, (p, 0, q), start)
                        valid = bool(valid_fit(res))
                        row[f"{name}_llf"] = res.llf
                        row[f"{name}_converged"] = valid
                        if valid and (not row["converged"] or res.llf > row["llf"]):
                            row.update(aic=res.aic, bic=res.bic, llf=res.llf,
                                       iterations=res.mle_retvals.get("iterations"),
                                       converged=True, selected_start=name,
                                       min_ar_root=min(abs(res.arroots), default=np.nan),
                                       min_ma_root=min(abs(res.maroots), default=np.nan))
                            params[p, q] = res.params.copy()
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                        row[f"{name}_converged"] = False
                        messages.append(f"{name}: {exc}")
                messages.extend(f"{name}: {w.message}" for w in caught)
            row["warnings"] = " / ".join(messages)
            rows.append(row)
    grid = pd.DataFrame(rows)
    valid = grid[grid.converged]
    if valid.empty:
        raise RuntimeError("No finite converged ARMA candidates, check data and optimization")
    info = dict(n_grid=len(grid), n_converged=len(valid))
    selected = {}
    for criterion in ("aic", "bic"):
        best = valid.sort_values([criterion, "p", "q"]).iloc[0]
        key = int(best.p), int(best.q)
        info.update({f"best_{criterion}_p": key[0], f"best_{criterion}_q": key[1],
                     f"best_{criterion}": best[criterion]})
        selected[criterion] = key
    info.update(chosen_p=selected["aic"][0], chosen_q=selected["aic"][1],
                criterion_used="AIC", aic_bic_agree=selected["aic"] == selected["bic"])
    return grid, info, selected, {key: params[key] for key in selected.values()}


def param_frame(res):
    ci = np.asarray(res.conf_int())
    frame = pd.DataFrame(dict(param=res.model.param_names, coef=res.params, std_err=res.bse,
                              t=res.tvalues, p_value=res.pvalues, ci_low=ci[:, 0], ci_high=ci[:, 1],
                              cov_type=res.cov_type))
    frame["sig"] = np.select([frame.p_value < level for level in (.01, .05, .10)],
                             ["***", "**", "*"], default="")
    return frame


def diagnostics(res):
    resid = np.asarray(res.resid)
    p, _, q = res.model.order
    # Only the linear residual portmanteau test subtracts p+q from the lag.
    lb = acorr_ljungbox(resid, lags=[10, 20], model_df=p+q)
    squared = acorr_ljungbox(resid**2, lags=[10, 20])
    lm, prob, _, _ = het_arch(resid, nlags=10, ddof=p+q)
    row = dict(model_df=p+q, ARCHLM10_stat=lm, ARCHLM10_p=prob)
    for name, result in [("resid", lb), ("resid2", squared)]:
        for lag in (10, 20):
            row[f"LB_{name}_Q{lag}"] = result.loc[lag, "lb_stat"]
            row[f"LB_{name}_p{lag}"] = result.loc[lag, "lb_pvalue"]
    return row


def rolling_forecast(y, n_train, initial):
    """Use predicted (one-step) values from the filter, never smoothed estimates."""
    res = initial
    forecasts = []
    for i in range(n_train, len(y), ARMA_REFIT_EVERY):
        if i > n_train:
            for start in (res.params, None):
                try:
                    candidate = fit_model(y[:i], res.model.order, start)
                    if valid_fit(candidate):
                        res = candidate
                        break
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                    print(f"[ARMA] refit at {i} failed: {exc}", flush=True)
            else:
                raise RuntimeError(f"No converged ARMA{res.model.order} refit at {i}")
        block = y[i:i + ARMA_REFIT_EVERY]
        # statsmodels computes fittedvalues[t] before updating with block[t].
        forecasts.extend(res.extend(block).fittedvalues)
    if not np.isfinite(forecasts).all():
        raise RuntimeError(f"Invalid forecasts for {res.model.order}")
    return np.asarray(forecasts)


def analyze(series):
    code = series.name
    n_train = int(TRAIN_FRAC * len(series))
    y = series.to_numpy(dtype=float)
    train = y[:n_train]
    grid, info, selected, params = select_orders(train)
    grid.insert(0, "index", code)
    dates = series.index
    info.update(index=code, n_train=n_train, n_test=len(y)-n_train,
                train_start=dates[0].date(), train_end=dates[n_train-1].date(),
                test_start=dates[n_train].date(), test_end=dates[-1].date())
    pf, diag, forecasts = [], [], {}
    for (p, q), values in params.items():
        # Evaluate robust standard errors at the exact optimum used for selection.
        fit = ARIMA(train, order=(p, 0, q), trend="c").filter(values, cov_type="robust")
        forecasts[p, q] = rolling_forecast(y, n_train, fit)
        if (p, q) == selected["aic"]:
            info.update(loglik=fit.llf, aic=fit.aic, bic=fit.bic, params=fit.model.param_names)
        for criterion, key in selected.items():
            if key != (p, q):
                continue
            tags = dict(index=code, criterion=criterion.upper(), p=p, q=q)
            frame = param_frame(fit)
            for col, value in reversed(list(tags.items())):
                frame.insert(0, col, value)
            pf.append(frame)
            diag.append(dict(**tags, **diagnostics(fit)))
    idx = np.arange(n_train, len(y))
    fc = pd.DataFrame(dict(date=dates[n_train:], index=code, actual=y[n_train:],
                           yhat_arma=forecasts[selected["aic"]], yhat_bic=forecasts[selected["bic"]],
                           n_obs=idx, refit=(idx-n_train) % ARMA_REFIT_EVERY == 0))
    print(f"[ARMA] {code} {selected}, converged {info['n_converged']}/{len(grid)}", flush=True)
    return grid, pd.DataFrame([info]), pd.concat(pf), pd.DataFrame(diag), fc


def main():
    ret = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", parse_dates=["date"], index_col="date")
    with ProcessPoolExecutor(max_workers=min(4, len(ret.columns))) as pool:
        results = list(pool.map(analyze, [ret[c] for c in ret]))
    tables = ["table04_arma_grid", "table05_arma_selection", "table06_arma_params",
              "table07_arma_diagnostics", "arma_forecasts"]
    for name, parts in zip(tables, zip(*results)):
        frame = pd.concat(parts, ignore_index=True)
        folder = OUT_FORECASTS if name == "arma_forecasts" else OUT_TABLES
        frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
        if folder == OUT_TABLES:
            (folder / f"{name}.md").write_text(md(frame), encoding="utf-8")


if __name__ == "__main__":
    main()
