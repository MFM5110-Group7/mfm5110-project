"""Out-of-sample losses, forecast calibration and model comparisons."""
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch.bootstrap import MCS
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from src.config import GARCH_SPECS, SEED

HAC_LAG = 5
MCS_REPS = 10_000
BLOCKS = (10, 5, 20)


def validate_forecasts(ret, split, arma, garch):
    """Require exactly one genuine one-step forecast per model, date and index."""
    if not ret.index.is_monotonic_increasing or not ret.index.is_unique or not np.isfinite(ret).all().all():
        raise ValueError("Returns must be finite, chronological and unique")
    actual = ret.iloc[split:].stack().sort_index()
    n_obs = np.repeat(np.arange(split, len(ret)), ret.shape[1])

    def check(frame, name):
        grid = frame.set_index(["date", "index"]).sort_index()
        if not grid.index.equals(actual.index) or not np.array_equal(grid.n_obs, n_obs):
            raise ValueError(f"{name}: unexpected forecast dates, indices or training lengths")
        if not np.allclose(grid.actual, actual, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{name}: actual returns differ from the input data")

    check(arma, "ARMA")
    if not np.isfinite(arma[["yhat_arma", "yhat_bic"]]).all().all():
        raise ValueError("Non-finite ARMA forecast")
    if set(garch.model) != set(GARCH_SPECS):
        raise ValueError("Incomplete or unknown GARCH specifications")
    for spec, frame in garch.groupby("model"):
        check(frame, spec)
    if not (garch.fit_ok.eq(True) & garch.convergence_flag.eq(0)).all():
        raise ValueError("GARCH fallback or failed convergence in test set")
    if (not np.isfinite(garch[["h", "sigma"]]).all().all() or (garch.h <= 0).any()
            or not np.allclose(garch.sigma, np.sqrt(garch.h), rtol=1e-10, atol=1e-12)):
        raise ValueError("Invalid variance or volatility forecasts")
    if garch.dist.isna().any() or garch.groupby(["index", "model"]).dist.nunique().ne(1).any():
        raise ValueError("Expected a fixed innovation distribution per index and specification")


def qlike(y2, h):
    """Normalized QLIKE. At zero use the finite forecast-dependent term log(h)."""
    ratio = y2 / h
    return np.where(y2 > 0, ratio - np.log(np.where(y2 > 0, ratio, 1)) - 1, np.log(h))


def dm(d, lag=HAC_LAG):
    """Two-sided DM on paired daily loss differences, Bartlett HAC with divisor n."""
    n = len(d)
    if not 0 <= lag < n or not np.isfinite(d).all():
        raise ValueError("Invalid loss series or HAC lag")
    z = d - d.mean()
    v = z @ z
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (z[k:] @ z[:-k])
    if v <= 0 or np.ptp(d) == 0:
        return np.nan, np.nan
    stat = d.sum() / np.sqrt(v)
    return stat, 2 * norm.sf(abs(stat))


def calibration(y, f):
    """HAC Wald test of (alpha, beta) = (0, 1), or mean error for a constant."""
    constant = np.ptp(f) == 0
    x = np.ones((len(y), 1)) if constant else sm.add_constant(f)
    fit = sm.OLS(y - f if constant else y, x).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAG, "use_correction": True})
    rhs = np.array([0.]) if constant else np.array([0., 1.])
    test = fit.wald_test((np.eye(len(rhs)), rhs), use_f=False, scalar=True)
    return dict(test="Mean error=0" if constant else "MZ (0,1)",
                alpha=fit.params[0], alpha_se=fit.bse[0],
                beta=np.nan if constant else fit.params[1],
                beta_se=np.nan if constant else fit.bse[1],
                R2=np.nan if constant else fit.rsquared,
                Wald=float(test.statistic), p=float(test.pvalue))


def daily_losses(ret_fc, vol_all):
    """Yield losses by date, keeping the four markets together in pooled inference."""
    panels, mz = {}, []
    for code, sub in ret_fc.groupby("index", sort=False):
        a = sub.set_index("date").sort_index()
        y = a.actual.to_numpy()
        r = a[["yhat_arma", "yhat_bic", "yhat_const", "yhat_zero"]].copy()
        r.columns = ["ARMA-AIC", "ARMA-BIC", "Constant mean", "Zero (RW)"]
        if "yhat_joint" in a:
            r.insert(2, "Joint-t", a.yhat_joint)
            r.insert(3, "Shrink", a.yhat_shrink)
            r.insert(4, "Ridge-ARX", a.yhat_ridge)
        vol = vol_all[vol_all["index"] == code]
        specs = list(GARCH_SPECS)
        if "Joint-t" in vol.model.values:
            specs.append("Joint-t")
        h = vol.pivot(index="date", columns="model", values="h").loc[
            a.index, [*specs, "Constant variance"]]
        sigma = np.sqrt(h).rename(columns={"Constant variance": "Historical std"})
        for market, obs, f in [("return", y, r), ("volatility", abs(y), sigma), ("variance", y**2, h)]:
            err = f.sub(obs, axis=0)
            panels[code, market, "abs"] = err.abs()
            panels[code, market, "sq"] = err**2
            if market == "variance":
                panels[code, market, "QLIKE"] = pd.DataFrame(
                    qlike(obs[:, None], h.to_numpy()), index=h.index, columns=h.columns)
            # Absolute returns are not unbiased observations of conditional sigma.
            if market != "volatility":
                for model in f:
                    mz.append(dict(index=code, market=market, model=model, H=len(obs),
                                   **calibration(obs, f[model].to_numpy())))
    codes = ret_fc["index"].unique()
    for market, loss in sorted({(m, l) for _, m, l in panels}):
        panels["Pooled", market, loss] = sum(panels[c, market, loss] for c in codes) / len(codes)
    return panels, pd.DataFrame(mz)


def compare(panels, reps=MCS_REPS, blocks=BLOCKS):
    tests, conf, sensitivity = [], [], []
    for (code, market, loss), panel in panels.items():
        keys = dict(index=code, market=market, loss=loss, H=len(panel))
        if market == "variance" and loss == "sq":
            event = (panel.index.year == 2024) & panel.index.month.isin([9, 10])
            for model, sq in panel.items():
                sensitivity.append(dict(index=code, model=model, H=len(panel), event_days=event.sum(),
                                        RMSE_full=np.sqrt(sq.mean()), RMSE_ex_event=np.sqrt(sq[~event].mean()),
                                        event_SSE_share=sq[event].sum()/sq.sum() if sq.sum() else np.nan))
        for left, right in combinations(panel.columns, 2):
            d = (panel[left] - panel[right]).to_numpy()
            stat, p = dm(d)
            tests.append(dict(**keys, model_1=left, model_2=right, mean_loss_diff=d.mean(),
                              DM_stat=stat, DM_p=p, p_lag10=dm(d, 10)[1], p_lag20=dm(d, 20)[1]))
        # The two criteria may select the same order. Bootstrap distinct losses
        # once, then give identical models the same confidence-set membership.
        representatives = {}
        for model in panel:
            representatives[model] = next(
                (m for m in representatives if panel[m].equals(panel[model])), model)
        distinct = panel[list(dict.fromkeys(representatives.values()))]
        for block in blocks:
            if distinct.shape[1] == 1:
                pvalues = {distinct.columns[0]: 1.0}
            else:
                mcs = MCS(distinct, size=0.10, reps=reps, block_size=block, method="r",
                          bootstrap="stationary", seed=SEED)
                mcs.compute()
                pvalues = mcs.pvalues.iloc[:, 0]
            for model, representative in representatives.items():
                p = pvalues[representative]
                conf.append(dict(**keys, model=model, block=block, reps=reps, seed=SEED,
                                 p_MCS=p, in90=p > 0.10, in95=p > 0.05))

    tests = pd.DataFrame(tests)
    # Keep the original 72 tests as a declared family, separate from new comparisons.
    tests["family"] = np.select(
        [tests.model_1.isin(["Joint-t", "Shrink", "Ridge-ARX"]) | tests.model_2.isin(["Joint-t", "Shrink", "Ridge-ARX"]),
         tests["index"].eq("Pooled"), tests.market.eq("volatility"), tests.loss.eq("QLIKE"),
         tests.model_1.eq("ARMA-BIC") | tests.model_2.eq("ARMA-BIC")],
        ["extension", "pooled", "volatility", "QLIKE", "BIC"], default="original")
    tests["Holm_p"] = tests.groupby("family").DM_p.transform(
        lambda p: multipletests(p.fillna(1), method="holm")[1]).where(tests.DM_p.notna())
    return tests, pd.DataFrame(conf), pd.DataFrame(sensitivity)
