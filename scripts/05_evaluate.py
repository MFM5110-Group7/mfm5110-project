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
        frame.round(6).fillna("").to_markdown(index=False), encoding="utf-8")


# Data assembly
# ---------------------------------------------------------------------------
def main() -> None:
    ret = pd.read_csv(DATA_PROCESSED / "returns_wide.csv", parse_dates=["date"], index_col="date")
    n = len(ret)
    n_train = int(np.floor(TRAIN_FRAC * n))

    arma = pd.read_csv(OUT_FORECASTS / "arma_forecasts.csv", parse_dates=["date"], dtype={"index": str})
    garch = pd.read_csv(OUT_FORECASTS / "garch_forecasts.csv", parse_dates=["date"], dtype={"index": str})

    validate_forecasts(ret, n_train, arma, garch)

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
    (OUT_TABLES / "table00_sample_split.md").write_text(split.to_markdown(index=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Return forecast evaluation
    # ------------------------------------------------------------------
    arma_orders = pd.read_csv(OUT_TABLES / "table05_arma_selection.csv", dtype={"index": str})
    order_map = {r["index"]: f"ARMA({int(r['chosen_p'])},{int(r['chosen_q'])})" for _, r in arma_orders.iterrows()}

    ret_rows = []
    for code in ret.columns:
        sub = ret_fc[ret_fc["index"] == code].sort_values("date")
        y = sub["actual"].to_numpy()
        models = {
            "Zero (RW)": sub["yhat_zero"].to_numpy(),
            "Constant mean": sub["yhat_const"].to_numpy(),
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
                                 value_vars=["yhat_zero", "yhat_const", "yhat_arma"],
                                 var_name="model", value_name="yhat").groupby("model"):
        mapping = {"yhat_zero": "Zero (RW)", "yhat_const": "Constant mean", "yhat_arma": "ARMA"}
        row = {"index": "Pooled", "model": mapping[name]}
        row.update(err_metrics(grp["actual"].to_numpy(), grp["yhat"].to_numpy()))
        pooled_rows.append(row)
    # Rename pooled ARMA to a generic label (orders differ by index).
    pooled = pd.DataFrame(pooled_rows)
    pooled["model"] = pooled["model"].replace({"ARMA": "ARMA (index-specific order)"})
    pooled["rank_MAE"] = pooled["MAE"].rank(method="min")
    pooled["rank_RMSE"] = pooled["RMSE"].rank(method="min")
    ret_eval_full = pd.concat([ret_eval, pooled], ignore_index=True)
    ret_eval_full.to_csv(OUT_TABLES / "table11_return_forecast_eval.csv", index=False, encoding="utf-8-sig")
    (OUT_TABLES / "table11_return_forecast_eval.md").write_text(
        ret_eval_full.round(4).to_markdown(index=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Volatility forecast evaluation
    # ------------------------------------------------------------------
    vol = garch.copy()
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
        ax.axhline(0.0, color="black", lw=0.6, ls="--", label="Zero / RW")
        ax.set_title(label(code))
        ax.set_ylabel("Return (%)")
        if code == list(ret.columns)[0]:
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
        for model, color in zip(["GARCH", "EGARCH", "GJR-GARCH"], ["#1f77b4", "#d62728", "#2ca02c"]):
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
            ax=ax, rot=0, legend=False, color=["#adbaca", "#d18b34", "#1f4e79", "#248579"])
        ax.set(title=title, ylabel=unit, xlabel="")
    axes[0].legend(ncol=4, fontsize=8, loc="upper left")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.2)
    save(fig, OUT_FIGURES / "fig06_volatility_rmse.png", tight=False)

    # ------------------------------------------------------------------
    # Compact JSON for the report
    # ------------------------------------------------------------------
    best_ret = {}
    for code in list(ret.columns) + ["Pooled"]:
        sub = ret_eval_full[ret_eval_full["index"] == code].sort_values("RMSE")
        best_ret[code] = {"best_by_RMSE": sub.iloc[0]["model"], "RMSE": float(sub.iloc[0]["RMSE"]),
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
        "best_return_model": best_ret,
        "best_vol_model": best_vol,
        "garch_comparison_best": {},
    }
    comp = pd.read_csv(OUT_TABLES / "table08_garch_comparison.csv", dtype={"index": str})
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
