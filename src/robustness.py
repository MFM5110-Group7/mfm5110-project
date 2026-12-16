"""Additional checks using the same forecast dates as the original comparison."""
import importlib
from io import BytesIO

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.config import ARMA_REFIT_EVERY, OUT_FORECASTS, OUT_TABLES, RET_SCALE
from src.evaluation import qlike


def joint_test(ret, split):
    def load(path):
        return pd.read_csv(path, dtype={"index": str})

    fc = load(OUT_FORECASTS / "joint_forecasts.csv")
    fc["date"] = pd.to_datetime(fc.date)
    fits = load(OUT_FORECASTS / "joint_refits.csv")
    info = load(OUT_TABLES / "table17_joint.csv").set_index("index")
    if not info.index.is_unique or set(info.index) != set(ret.columns):
        raise ValueError("Joint model index mismatch")
    if set(fc["index"]) != set(ret.columns) or set(fc["sample"]) != {"test", "validation"}:
        raise ValueError("Unexpected joint forecast groups")
    for code in ret:
        start = split - int(info.loc[code, "n_validation"])
        if not 0 < start < split:
            raise ValueError("Invalid validation length")
        for sample, lo, hi in [("validation", start, split), ("test", split, len(ret))]:
            part = fc[(fc["index"] == code) & (fc["sample"] == sample)]
            fitted = fits[(fits["index"] == code) & (fits["sample"] == sample)]
            if (not pd.DatetimeIndex(part.date).equals(ret.index[lo:hi])
                    or not np.array_equal(part.n_obs, np.arange(lo, hi))
                    or not np.allclose(part.actual, ret[code].iloc[lo:hi], atol=1e-12, rtol=1e-10)
                    or not np.array_equal(fitted.n_obs, np.arange(lo, hi, ARMA_REFIT_EVERY))
                    or not fitted.converged.eq(True).all()
                    or not np.isfinite(part[["h", "yhat_joint"]]).all().all() or (part.h <= 0).any()):
                raise ValueError(f"Invalid joint forecasts for {code} {sample}")
            if sample == "validation":
                f = part.yhat_joint.to_numpy()
                weight = np.clip((f @ part.actual.to_numpy())/(f @ f), 0, 1) if f @ f else 0.
                if not np.isclose(weight, info.loc[code, "weight"]):
                    raise ValueError("Weight differs from validation estimate")
            elif not np.allclose(part.yhat_shrink, part.yhat_joint * weight, atol=1e-12):
                raise ValueError("Wrong shrinkage forecasts")
    return fc[fc["sample"] == "test"].copy()


def error_tests(forecasts, lags=20):
    """Joint HAC Wald test on the lags of actual out-of-sample errors."""
    rows = []
    for code, df in forecasts.groupby("index"):
        df = df.sort_values("date")
        for name in ["arma", "bic", "joint", "shrink", "ridge", "zero"]:
            err = (df.actual - df["yhat_" + name]).to_numpy()
            x = np.column_stack([err[lags-j:-j] for j in range(1, lags+1)])
            fit = sm.OLS(err[lags:], sm.add_constant(x)).fit(
                cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": True})
            test = fit.wald_test(np.eye(lags+1)[1:], use_f=False, scalar=True)
            rows.append(dict(index=code, model=name, lags=lags, n=len(x),
                             HAC_Wald=float(test.statistic), HAC_p=float(test.pvalue)))
    out = pd.DataFrame(rows)
    out["Holm_p"] = multipletests(out.HAC_p, method="holm")[1]
    return out


def range_proxy(df):
    """Overnight squared log move plus intraday Rogers-Satchell / Parkinson variance."""
    o, h, l, c = (df[k].astype(float) for k in ["open", "high", "low", "close"])
    if (not np.isfinite([o, h, l, c]).all() or (l <= 0).any() or (h < np.maximum(o, c)).any()
            or (l > np.minimum(o, c)).any()):
        raise ValueError("Invalid OHLC data")
    gap = np.log(o/c.shift(1))**2
    rs = np.log(h/o)*np.log(h/c) + np.log(l/o)*np.log(l/c)
    pk = np.log(h/l)**2 / (4*np.log(2))
    return RET_SCALE**2 * pd.DataFrame({"RS_gap": gap+rs, "Parkinson_gap": gap+pk}).iloc[1:]


def quote_frames(ret):
    """Use the same validated OHLC snapshot for lagged predictors and scoring."""
    source = importlib.import_module("scripts.01_download")
    files, _ = source.snapshot(True)
    frames = {}
    for code in ret:
        quotes, _ = source.clean_one(pd.read_csv(BytesIO(files[code])), code)
        quotes = quotes.set_index("date")
        if (not quotes.index[1:].equals(ret.index) or not np.allclose(
                RET_SCALE*np.log(quotes.close).diff().iloc[1:], ret[code], atol=1e-12, rtol=1e-10)):
            raise ValueError("OHLC and return samples differ")
        frames[code] = quotes
    return frames


def ridge_path(returns, quotes, split, inner):
    """Compare increasing penalties, including the zero-forecast limit, on validation only."""
    penalties = np.array([np.inf, 100., 10., 1., .1, .01, .001])
    gap = RET_SCALE*np.log(quotes.open/quotes.close.shift())
    location = RET_SCALE*np.log(quotes.close**2/(quotes.high*quotes.low))
    features = [returns.shift(j) for j in range(1, 21)] + [gap.shift(), location.shift()]
    x = pd.concat(features, axis=1).loc[returns.index].to_numpy()[20:]
    y = returns.to_numpy()[20:]
    if not 20 < inner < split < len(returns) or not np.isfinite(x).all():
        raise ValueError("Invalid ridge features or split")
    start = inner-20
    gram, rhs = x[:start].T @ x[:start], x[:start].T @ y[:start]
    eye = np.eye(x.shape[1])

    def predict(i, penalty):
        if np.isinf(penalty):
            return 0.
        return x[i] @ np.linalg.solve(gram + i*penalty*eye, rhs)

    validation = []
    for i in range(start, split-20):
        validation.append([predict(i, p) for p in penalties])
        gram += np.outer(x[i], x[i])
        rhs += x[i]*y[i]
    mse = np.mean((np.asarray(validation)-y[start:split-20, None])**2, axis=0)
    best = np.argmin(mse)
    test = []
    for i in range(split-20, len(y)):
        test.append(predict(i, penalties[best]))
        gram += np.outer(x[i], x[i])
        rhs += x[i]*y[i]
    scores = pd.DataFrame(dict(penalty=["zero" if np.isinf(p) else str(p) for p in penalties],
                               validation_RMSE=np.sqrt(mse), selected=np.arange(len(mse)) == best))
    return test, scores


def proxy_scores(ret, split, vol, quotes):
    frames = []
    for code in ret:
        v = range_proxy(quotes[code])
        frames.append(v.iloc[split:].assign(index=code).reset_index())
    proxies = pd.concat(frames, ignore_index=True)
    panel = vol.merge(proxies, on=["date", "index"], how="left", validate="many_to_one")
    if panel[["RS_gap", "Parkinson_gap"]].isna().any().any():
        raise ValueError("Unmatched proxy dates")
    rows = []
    for code in [*ret.columns, "Pooled"]:
        sub = panel if code == "Pooled" else panel[panel["index"] == code]
        for model, df in sub.groupby("model"):
            for proxy in ["r2", "RS_gap", "Parkinson_gap"]:
                obs, h = df[proxy].to_numpy(), df.h.to_numpy()
                d, s = obs - h, np.sqrt(obs) - np.sqrt(h)
                rows.append(dict(index=code, model=model, proxy=proxy, H=len(d),
                                 MAE_var=np.abs(d).mean(), RMSE_var=np.sqrt((d*d).mean()),
                                 MAE_vol=np.abs(s).mean(), RMSE_vol=np.sqrt((s*s).mean()),
                                 QLIKE=qlike(obs, h).mean()))
    return proxies, pd.DataFrame(rows)
