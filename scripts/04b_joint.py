"""Joint Student-t ARMA(1,1)-GARCH(1,1) and training-only shrinkage."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARMA_REFIT_EVERY, DATA_PROCESSED, OUT_FORECASTS, OUT_TABLES, TRAIN_FRAC
from src.tables import markdown

VALID_FRAC = 0.2  # final fifth of the training sample only
NAMES = ["mean", "phi", "theta", "omega", "alpha", "beta", "nu"]


def unpack(x):
    # Persistence and ARCH share keep the conditional variance positive.
    mean, phi, theta, omega, persistence, share, nu = x
    return mean, phi, theta, omega, persistence * share, persistence * (1-share), nu


def filter_series(y, params):
    mean, phi, theta, omega, alpha, beta, _ = params
    # Initialize the previous observation at the long-run mean and innovation at 0.
    e = lfilter([1., -phi], [1., theta], y - mean)
    h0 = omega / (1-alpha-beta)
    # h[t] depends on e[t-1], never e[t].
    h, _ = lfilter([1.], [1., -beta], omega + alpha * np.r_[0., e[:-1]**2], zi=[h0-omega])
    return e, h


def objective(x, y):
    params = unpack(x)
    nu = params[-1]
    e, h = filter_series(y, params)
    const = gammaln((nu+1)/2) - gammaln(nu/2) - .5*np.log(np.pi*(nu-2))
    return .5*np.sum(np.log(h) + (nu+1)*np.log1p(e**2 / ((nu-2)*h))) - len(y)*const


def fit(y, previous=None):
    bounds = [(None, None), (-.995, .995), (-.995, .995), (1e-8, None),
              (.0001, .99999), (.0001, .9999), (2.05, 200.)]
    starts = [[np.mean(y), phi, -phi, .03*np.var(y), .97, .08, 7.] for phi in (-.5, .5)]
    best = None
    for start in ([previous] if previous is not None else []) + starts:
        res = minimize(objective, start, args=(y,), method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 500, "maxls": 50, "ftol": 1e-11})
        if res.success and np.isfinite([res.fun, *res.x]).all():
            if best is None or res.fun < best.fun:
                best = res
            if previous is not None and start is previous:
                break
    if best is None:
        raise RuntimeError(f"ARMA-GARCH optimization failed at {len(y)}")
    return best


def rolling(y, begin):
    """Refit on prefixes. Each conditional mean/variance precedes the day's update."""
    prev = None
    forecasts, fits = [], []
    for i in range(begin, len(y), ARMA_REFIT_EVERY):
        res = fit(y[:i], prev)
        prev = res.x
        params = unpack(prev)
        mean, phi, theta, omega, alpha, beta, nu = params
        e, h = filter_series(y[:i], params)
        error, var = e[-1], h[-1]
        fits.append(dict(n_obs=i, loglik=-res.fun, iterations=res.nit, converged=res.success,
                         **dict(zip(NAMES, params))))
        for t in range(i, min(i + ARMA_REFIT_EVERY, len(y))):
            pred = mean + phi*(y[t-1]-mean) + theta*error
            var = omega + alpha*error**2 + beta*var
            forecasts.append(dict(n_obs=t, yhat_joint=pred, h=var, actual=y[t], refit=t == i))
            error = y[t]-pred
    return pd.DataFrame(forecasts), pd.DataFrame(fits)


def shrink_weight(validation):
    f, y = validation.yhat_joint.to_numpy(), validation.actual.to_numpy()
    return float(np.clip((f @ y)/(f @ f), 0., 1.)) if f @ f else 0.


def analyze(series):
    split = int(len(series) * TRAIN_FRAC)
    inner = int(split * (1-VALID_FRAC))
    y = series.to_numpy()
    val, val_fits = rolling(y[:split], inner)
    weight = shrink_weight(val)
    test, test_fits = rolling(y, split)
    fc = pd.concat([val.assign(sample="validation"), test.assign(sample="test")], ignore_index=True)
    fc["date"] = series.index[fc.n_obs]
    fc["index"] = series.name
    fc["yhat_shrink"] = np.where(fc["sample"] == "test", weight*fc.yhat_joint, np.nan)
    fits = pd.concat([val_fits.assign(sample="validation"), test_fits.assign(sample="test")])
    fits["index"] = series.name
    params = test_fits.loc[0, NAMES].to_numpy(float)
    e, h = filter_series(y[:split], params)
    z = e / np.sqrt(h)
    lb = acorr_ljungbox(z, lags=[20], model_df=2)
    lb2 = acorr_ljungbox(z**2, lags=[20])
    info = dict(index=series.name, validation_start=series.index[inner], validation_end=series.index[split-1],
                n_validation=len(val), weight=weight, LB_z_p20=lb.lb_pvalue.iloc[0],
                LB_z2_p20=lb2.lb_pvalue.iloc[0], ARCHLM10_p=het_arch(z, nlags=10)[1],
                **dict(zip(NAMES, params)))
    print(series.name, info, flush=True)
    return fc, fits, info


def main():
    y = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", parse_dates=["date"], index_col="date")
    with ProcessPoolExecutor(max_workers=min(len(y.columns), 4)) as pool:
        forecasts, fits, info = zip(*pool.map(analyze, [y[c] for c in y]))
    pd.concat(forecasts).to_csv(OUT_FORECASTS / "joint_forecasts.csv", index=False, encoding="utf-8-sig")
    pd.concat(fits).to_csv(OUT_FORECASTS / "joint_refits.csv", index=False, encoding="utf-8-sig")
    table = pd.DataFrame(info)
    table.to_csv(OUT_TABLES / "table17_joint.csv", index=False, encoding="utf-8-sig")
    (OUT_TABLES / "table17_joint.md").write_text(markdown(table), encoding="utf-8")


if __name__ == "__main__":
    main()
