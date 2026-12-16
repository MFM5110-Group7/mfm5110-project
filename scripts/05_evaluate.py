"""Out-of-sample evaluation of return and volatility forecasts.

All models are compared on the identical chronological test set (last 20%),
using one-step-ahead forecasts from expanding windows.

Tables 11–16 report return, volatility and variance errors, DM comparisons,
MZ calibration, model confidence sets and event-window sensitivity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".vendor"))
from src.evaluation import compare, daily_losses, qlike, validate_forecasts
from src.robustness import joint_test, error_tests, proxy_scores, quote_frames, ridge_path
from src.tables import markdown as md  # noqa: E402
from src.config import DATA_PROCESSED, OUT_FIGURES, OUT_FORECASTS, OUT_TABLES, TRAIN_FRAC  # noqa: E402
from src.plots import COLORS, label, save, style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402


# ---------------------------------------------------------------------------
# Metrics and tests
# ---------------------------------------------------------------------------
def err_metrics(y: np.ndarray, f: np.ndarray) -> dict:
    e = y - f
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MSE": float(np.mean(e ** 2)), "H": int(len(e))}


def save_table(frame, name):
    frame.to_csv(OUT_TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")
    (OUT_TABLES / f"{name}.md").write_text(
        md(frame), encoding="utf-8")


# Data assembly
# ---------------------------------------------------------------------------
def main() -> None:
    ret = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", parse_dates=["date"], index_col="date")
    n = len(ret)
    n_train = int(np.floor(TRAIN_FRAC * n))

    arma = pd.read_csv(OUT_FORECASTS / "arma_forecasts.csv", parse_dates=["date"], dtype={"index": str})
    garch = pd.read_csv(OUT_FORECASTS / "garch_forecasts.csv", parse_dates=["date"], dtype={"index": str})

    validate_forecasts(ret, n_train, arma, garch)

    comp = pd.read_csv(OUT_TABLES / "table08_garch_comparison.csv", dtype={"index": str})
    comp = comp[comp.convergence_flag.eq(0)]
    group = ["index", "model"]
    chosen = comp.loc[comp.groupby(group).bic.idxmin()].set_index(group).dist.sort_index()
    actual_dist = garch.groupby(group).dist.first().sort_index()
    if not actual_dist.equals(chosen):
        raise ValueError("Forecast distributions do not match training BIC selection")

    # Constant-mean and random-walk benchmarks on exactly the same dates.
    bench = []
    for code in ret.columns:
        y = ret[code].to_numpy(dtype=float)
        for i in range(n_train, n):
            bench.append({"date": ret.index[i], "index": code, "actual_bench": y[i],
                          "yhat_const": float(np.mean(y[:i])), "yhat_zero": 0.0})
    bench = pd.DataFrame(bench)
    ret_fc = arma.merge(bench, on=["date", "index"], how="left", validate="one_to_one")
    if not np.allclose(ret_fc["actual"], ret_fc["actual_bench"]):
        raise ValueError("actual return mismatch between ARMA forecasts and benchmark grid")

    joint = joint_test(ret, n_train)
    ret_fc = ret_fc.merge(joint[["date", "index", "yhat_joint", "yhat_shrink"]],
                          on=["date", "index"], how="left", validate="one_to_one")
    quotes = quote_frames(ret)
    joint_info = pd.read_csv(OUT_TABLES / "table17_joint.csv", dtype={"index": str}).set_index("index")
    forecasts, grid = [], []
    for code in ret:
        inner = n_train - int(joint_info.loc[code, "n_validation"])
        pred, scores = ridge_path(ret[code], quotes[code], n_train, inner)
        forecasts.append(pd.DataFrame(dict(index=code, date=ret.index[n_train:], yhat_ridge=pred)))
        grid.append(scores.assign(index=code))
    save_table(pd.concat(grid), "table20_ridge_validation")
    ret_fc = ret_fc.merge(pd.concat(forecasts), on=["date", "index"], validate="one_to_one")
    ret_fc.to_csv(OUT_FORECASTS / "return_panel.csv", index=False, encoding="utf-8-sig")
    save_table(error_tests(ret_fc), "table18_error_tests")

    # Sample split table.
    split_rows = []
    for code in ret.columns:
        split_rows.append({
            "index": code, "name": label(code), "n_prices": len(ret) + 1,
            "n_returns": len(ret), "n_train": n_train, "n_test": n - n_train,
            "train_start": str(ret.index[0].date()), "train_end": str(ret.index[n_train - 1].date()),
            "test_start": str(ret.index[n_train].date()), "test_end": str(ret.index[-1].date()),
        })
    split = pd.DataFrame(split_rows)
    split.to_csv(OUT_TABLES / "table00_sample_split.csv", index=False, encoding="utf-8-sig")
    (OUT_TABLES / "table00_sample_split.md").write_text(md(split), encoding="utf-8")

    # ------------------------------------------------------------------
    # Return forecast evaluation
    # ------------------------------------------------------------------
    arma_orders = pd.read_csv(OUT_TABLES / "table05_arma_selection.csv", dtype={"index": str})
    if (not arma_orders["index"].is_unique or set(arma_orders["index"]) != set(ret.columns)
            or not arma_orders.n_train.eq(n_train).all()
            or not arma_orders.train_end.eq(str(ret.index[n_train - 1].date())).all()
            or not arma_orders.test_end.eq(str(ret.index[-1].date())).all()):
        raise ValueError("ARMA selection and forecast samples do not match")
    order_map = {r["index"]: f"AIC ARMA({int(r['best_aic_p'])},{int(r['best_aic_q'])})"
                 for _, r in arma_orders.iterrows()}

    bic_order_map = {r["index"]: f"BIC ARMA({int(r['best_bic_p'])},{int(r['best_bic_q'])})"
                     for _, r in arma_orders.iterrows()}
    ret_rows = []
    for code in ret.columns:
        sub = ret_fc[ret_fc["index"] == code].sort_values("date")
        y = sub["actual"].to_numpy()
        models = {
            "Zero (RW)": sub["yhat_zero"].to_numpy(),
            "Constant mean": sub["yhat_const"].to_numpy(),
            "Ridge-ARX": sub.yhat_ridge.to_numpy(),
            "Joint-t": sub.yhat_joint.to_numpy(),
            "Shrink": sub.yhat_shrink.to_numpy(),
            bic_order_map[code]: sub["yhat_bic"].to_numpy(),
            order_map[code]: sub["yhat_arma"].to_numpy(),
        }
        for name, f in models.items():
            row = {"index": code, "model": name}
            row.update(err_metrics(y, f))
            ret_rows.append(row)
    ret_eval = pd.DataFrame(ret_rows)
    ret_eval["rank_MAE"] = ret_eval.groupby("index")["MAE"].rank(method="min")
    ret_eval["rank_RMSE"] = ret_eval.groupby("index")["RMSE"].rank(method="min")

    # Pooled (all index-day observations, equal weight per observation).
    pooled_rows = []
    for name, grp in ret_fc.melt(id_vars=["date", "index", "actual"],
                                 value_vars=["yhat_zero", "yhat_const", "yhat_arma", "yhat_bic", "yhat_joint", "yhat_shrink", "yhat_ridge"],
                                 var_name="model", value_name="yhat").groupby("model"):
        mapping = {"yhat_zero": "Zero (RW)", "yhat_const": "Constant mean", "yhat_arma": "ARMA-AIC", "yhat_bic": "ARMA-BIC",
                   "yhat_joint": "Joint-t", "yhat_shrink": "Shrink", "yhat_ridge": "Ridge-ARX"}
        row = {"index": "Pooled", "model": mapping[name]}
        row.update(err_metrics(grp["actual"].to_numpy(), grp["yhat"].to_numpy()))
        pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows)
    pooled["rank_MAE"] = pooled["MAE"].rank(method="min")
    pooled["rank_RMSE"] = pooled["RMSE"].rank(method="min")
    ret_eval_full = pd.concat([ret_eval, pooled], ignore_index=True)
    ret_eval_full.to_csv(OUT_TABLES / "table11_return_forecast_eval.csv", index=False, encoding="utf-8-sig")
    (OUT_TABLES / "table11_return_forecast_eval.md").write_text(
        md(ret_eval_full), encoding="utf-8")

    # ------------------------------------------------------------------
    # Volatility forecast evaluation
    # ------------------------------------------------------------------
    joint_vol = joint.assign(model="Joint-t", dist="t", mu=joint.yhat_joint, sigma=np.sqrt(joint.h),
                             fit_ok=True, convergence_flag=0)
    vol = pd.concat([garch, joint_vol[garch.columns]], ignore_index=True)
    vol["r2"] = vol["actual"] ** 2
    vol["abs_r"] = vol["actual"].abs()

    # Constant-variance benchmark: expanding sample variance using y[:i].
    var_bench = []
    for code in ret.columns:
        y = ret[code].to_numpy(dtype=float)
        for i in range(n_train, n):
            var_bench.append({"date": ret.index[i], "index": code,
                              "h_const": float(np.var(y[:i], ddof=1))})
    var_bench = pd.DataFrame(var_bench)
    base_cols = vol[["date", "index", "actual", "r2", "abs_r"]].drop_duplicates(["date", "index"])
    cv = base_cols.merge(var_bench, on=["date", "index"], how="left", validate="one_to_one")
    cv["model"] = "Constant variance"
    cv["dist"] = "-"
    cv["h"] = cv["h_const"]
    cv["sigma"] = np.sqrt(cv["h_const"])
    cv["mu"] = np.nan
    cv["n_obs"] = cv["date"].map(pd.Series(range(n), index=ret.index))
    cv["fit_ok"] = True
    cv["convergence_flag"] = 0
    vol_all = pd.concat([vol, cv[vol.columns]], ignore_index=True)

    # Pool by specification even if the training BIC selects different distributions.
    rows = []
    for code in [*ret.columns, "Pooled"]:
        subset = vol_all if code == "Pooled" else vol_all[vol_all["index"] == code]
        for model, sub in subset.groupby("model"):
            h, y2 = sub.h.to_numpy(), sub.r2.to_numpy()
            var = err_metrics(y2, h)
            sigma = err_metrics(sub.abs_r.to_numpy(), sub.sigma.to_numpy())
            rows.append(dict(index=code, model=model, dist=",".join(sorted(sub.dist.unique())),
                             H=len(sub), MAE_vol=sigma["MAE"], RMSE_vol=sigma["RMSE"],
                             MAE_var=var["MAE"], RMSE_var=var["RMSE"], QLIKE=qlike(y2, h).mean()))
    vol_eval_full = pd.DataFrame(rows)
    for metric in ["MAE_vol", "RMSE_vol", "MAE_var", "RMSE_var", "QLIKE"]:
        vol_eval_full["rank_" + metric] = vol_eval_full.groupby("index")[metric].rank(method="min")
    vol_eval = vol_eval_full[vol_eval_full["index"] != "Pooled"]
    save_table(vol_eval_full, "table12_vol_forecast_eval")

    proxies, scores = proxy_scores(ret, n_train, vol_all, quotes)
    proxies.to_csv(OUT_FORECASTS / "range_proxies.csv", index=False, encoding="utf-8-sig")
    save_table(scores, "table19_proxy_scores")
    panels, mz = daily_losses(ret_fc, vol_all)
    dm_df, mcs, sensitivity = compare(panels)
    save_table(dm_df, "table13_dm_tests")
    save_table(mz, "table14_mz_calibration")
    save_table(mcs, "table15_model_confidence_set")
    save_table(sensitivity, "table16_event_sensitivity")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4), sharex=True)
    for ax, code in zip(axes.ravel(), ret.columns):
        sub = ret_fc[ret_fc["index"] == code].sort_values("date")
        ax.plot(sub["date"], sub["actual"], color="0.65", lw=0.6, label="Actual")
        ax.plot(sub["date"], sub["yhat_arma"], color=COLORS.get(code, "C3"), lw=0.9, label=order_map[code])
        ax.plot(sub["date"], sub["yhat_bic"], color="#d18b34", lw=0.85, label=bic_order_map[code])
        ax.plot(sub["date"], sub["yhat_joint"], color="#732e80", lw=.75, label="Joint-t")
        ax.axhline(0.0, color="black", lw=0.6, ls="--", label="Zero / RW")
        ax.set_title(label(code))
        ax.set_ylabel("Return (%)")
        ax.legend(loc="lower left", ncol=2, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Date")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
    fig.suptitle("Test-set return forecasts (one-step-ahead, expanding window)", fontsize=12, y=0.995)
    save(fig, OUT_FIGURES / "fig04_return_forecasts.png", tight=False)

    # Volatility: conditional sigma vs |r|.
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4), sharex=True)
    for ax, code in zip(axes.ravel(), ret.columns):
        sub = vol[vol["index"] == code]
        first = sub[sub["model"] == "GARCH"].sort_values("date")
        ax.plot(first["date"], first["abs_r"], color="0.75", lw=0.55, label="|r_t|")
        for model, color in zip(["GARCH", "EGARCH", "GJR-GARCH", "Joint-t"], ["#1f77b4", "#d62728", "#2ca02c", "#732e80"]):
            s = sub[sub["model"] == model].sort_values("date")
            ax.plot(s["date"], s["sigma"], color=color, lw=0.9, label=model)
        ax.set_title(label(code))
        ax.set_ylabel("Volatility (% per day)")
        if code == list(ret.columns)[0]:
            ax.legend(loc="upper left", ncol=2, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Date")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
    fig.suptitle("Test-set conditional volatility forecasts", fontsize=12, y=0.995)
    save(fig, OUT_FIGURES / "fig05_volatility_forecasts.png", tight=False)

    # Keep percentage points and squared percentage points on separate axes.
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, layout="constrained")
    for ax, metric, title, unit in [
        (axes[0], "RMSE_vol", "Volatility vs absolute returns", "RMSE (pp)"),
        (axes[1], "RMSE_var", "Variance vs squared returns", "RMSE (pp²)"),
    ]:
        matrix = vol_eval.pivot(index="index", columns="model", values=metric).loc[ret.columns]
        matrix.rename(columns={"Constant variance": "Historical baseline"}, index=label).plot.bar(
            ax=ax, rot=0, legend=False, color=["#adbaca", "#d18b34", "#1f4e79", "#248579", "#732e80"])
        ax.set(title=title, ylabel=unit, xlabel="")
    axes[0].legend(ncol=5, fontsize=8, loc="upper left")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.2)
    save(fig, OUT_FIGURES / "fig06_volatility_rmse.png", tight=False)

    # ------------------------------------------------------------------
    # Compact JSON for the report
    # ------------------------------------------------------------------
    best_ret = {}
    for code in list(ret.columns) + ["Pooled"]:
        sub = ret_eval_full[ret_eval_full["index"] == code].sort_values("RMSE")
        best_ret[code] = {"best_by_RMSE": ", ".join(sub.loc[sub.rank_RMSE.eq(1), "model"]), "RMSE": float(sub.iloc[0]["RMSE"]),
                          "MAE": float(sub.iloc[0]["MAE"])}
    best_vol = {}
    for code in list(ret.columns) + ["Pooled"]:
        sub = vol_eval_full[vol_eval_full["index"] == code].sort_values("RMSE_var")
        best_vol[code] = {"best_by_RMSE_var": sub.iloc[0]["model"], "dist": sub.iloc[0]["dist"],
                          "RMSE_var": float(sub.iloc[0]["RMSE_var"]), "QLIKE": float(sub.iloc[0]["QLIKE"])}
    leaders = {}
    for code, group in vol_eval_full.groupby("index"):
        leaders[code] = {metric: group.loc[group[metric].idxmin(), "model"]
                         for metric in ["MAE_vol", "RMSE_vol", "MAE_var", "RMSE_var", "QLIKE"]}
    summary = {
        "leaders_by_metric": leaders,
        "n_returns": n, "n_train": n_train, "n_test": n - n_train,
        "train": [str(ret.index[0].date()), str(ret.index[n_train - 1].date())],
        "test": [str(ret.index[n_train].date()), str(ret.index[-1].date())],
        "arma_orders": order_map,
        "arma_bic_orders": bic_order_map,
        "best_return_model": best_ret,
        "best_vol_model": best_vol,
        "garch_comparison_best": {},
    }
    for code, sub in comp.groupby("index"):
        a = sub.sort_values("aic").iloc[0]
        b = sub.sort_values("bic").iloc[0]
        summary["garch_comparison_best"][code] = {
            "AIC": f"{a['model']}-{a['dist']} ({a['aic']:.2f})",
            "BIC": f"{b['model']}-{b['dist']} ({b['bic']:.2f})",
        }
    (OUT_FORECASTS.parent / "results_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(ret_eval_full.round(4).to_string(index=False))
    print("\n" + vol_eval_full.round(4).to_string(index=False))
    print("\n" + dm_df.round(4).to_string(index=False))
    print("\n[summary]", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
