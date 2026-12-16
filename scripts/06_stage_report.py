"""Build the stage report from the generated tables (single source of truth).

The report intentionally contains only results that were produced by the
pipeline.  Run after ``05_evaluate.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".vendor"))
from src.tables import markdown as md  # noqa: E402
from src.config import ARMA_MAX_P, ARMA_MAX_Q, ARMA_MAXITER, ARMA_REFIT_EVERY, INDICES  # noqa: E402

T = ROOT / "outputs" / "tables"
OUT = ROOT / "STAGE_REPORT.md"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(T / name, dtype={"index": str})


def shock_direction(model, gamma):
    if model not in ("EGARCH", "GJR-GARCH"):
        raise ValueError(model)
    if pd.isna(gamma):
        return "缺失"
    effect = gamma if model == "GJR-GARCH" else -gamma
    return "负冲击" if effect > 0 else "正冲击" if effect < 0 else "相同"


def fig(name: str, caption: str) -> str:
    return f"![{caption}](outputs/figures/{name})\n\n*{caption}*\n"


def main() -> None:
    meta = json.loads((ROOT / "data" / "processed" / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    desc = read("table01_descriptives.csv")
    adf = read("table02_adf.csv")
    dep = read("table03_serial_dependence.csv")
    sel = read("table05_arma_selection.csv")
    arma_diag = read("table07_arma_diagnostics.csv")
    garch = read("table08_garch_comparison.csv")
    garch_par = read("table09_garch_params.csv")
    ret_eval = read("table11_return_forecast_eval.csv")
    vol_eval = read("table12_vol_forecast_eval.csv")
    dm = read("table13_dm_tests.csv")
    split = read("table00_sample_split.csv")

    mz = read("table14_mz_calibration.csv")
    mcs = read("table15_model_confidence_set.csv")
    event = read("table16_event_sensitivity.csv")
    joint = read("table17_joint.csv")
    errors = read("table18_error_tests.csv")
    proxies = read("table19_proxy_scores.csv")
    ridge = read("table20_ridge_validation.csv")
    pool = vol_eval[vol_eval["index"] == "Pooled"]
    pooled_returns = ret_eval[ret_eval["index"] == "Pooled"]

    lines: list[str] = []
    add = lines.append
    add("# A 股宽基指数的收益率与波动率预测")
    add("")
    add("## 1. 研究问题")
    add("")
    add("指数日收益难以预测，但大幅波动往往集中发生。本文分别检验两个问题。"
        "利用过去的收益能否降低下一交易日的预测误差？引入非对称冲击能否改善风险预测？")
    add("")
    add("Engle（1982）和 Bollerslev（1986）用条件异方差模型描述波动聚集。"
        "Nelson（1991）及 Glosten 等（1993）允许等幅涨跌产生不同影响。"
        "本文在相同交易日比较两种 ARMA 定阶规则和三种波动率模型，并检验误差排名的不确定性。")
    add("")
    add("## 2. 数据与样本划分")
    add("")
    add(f"来源为 {meta['source']}，AKShare {meta['akshare_version']}，下载日期为 {meta['download_date']}。"
        "使用日收盘点位 P 计算百分比对数收益率，rₜ = 100 × (ln Pₜ − ln Pₜ₋₁)。")
    add("")
    add("、".join(f"{c} {v['name_cn']}" for c, v in INDICES.items()) + "。")
    add("")
    add(md(pd.DataFrame(meta["quality_checks"]), ["code", "raw_rows", "raw_duplicate_dates",
           "rows", "start", "end", "duplicate_dates", "missing_close", "nonpositive_close", "zero_volume_days"]))
    add("")
    if meta["format"].startswith("legacy"):
        add("随库 CSV 已经清洗过。上表的清洗前行数与重复数仅针对随库文件，无法还原首次下载时的重复数。")
        add("")
    add("代码核对各指数交易日期，遇到冲突记录、缺失或非正收盘价会停止。保留极端收益。")
    add("")
    add(md(split, ["index", "n_prices", "n_returns", "n_train", "n_test",
                   "train_start", "train_end", "test_start", "test_end"]))
    add("")
    add("## 3. 描述统计与训练期检验")
    add("")
    add("全样本收益率描述统计如下。超额峰度以正态分布为零点，JB 检验正态性。")
    add("")
    add(md(desc, ["index", "N", "mean", "std", "skew", "excess_kurt", "min", "max", "JB", "JB_p"]))
    add("")
    train_adf = adf[adf["sample"].eq("train")]
    train_dep = dep[dep["sample"].eq("train")]
    add("建模依据仅使用训练期。ADF 在常数和常数加趋势两种设定下按 AIC 选滞后。"
        "表 2 和表 3 另存全样本检验供对照。")
    add("")
    add(md(train_adf, ["index", "series", "regression", "lag_AIC", "stat", "p_value", "crit_5pct"]))
    add("")
    for series, name in [("price", "价格"), ("return", "收益率")]:
        part = train_adf[train_adf.series.eq(series)]
        add(f"- {name}在 {len(part)} 项检验中有 {part.p_value.lt(.05).sum()} 项在 5% 水平拒绝单位根假设。")
    add("")
    add(md(train_dep, ["index", "LB_r_p10", "LB_r_p20", "LB_r2_p10", "LB_r2_p20", "ARCHLM10_p"]))
    add("")
    add(f"收益率的 Ljung–Box(20) 在 {train_dep.LB_r_p20.lt(.05).sum()} 个指数上拒绝无自相关假设。"
        f"ARCH-LM(10) 在 {train_dep.ARCHLM10_p.lt(.05).sum()} 个指数上拒绝无 ARCH 效应假设。"
        "各诊断使用单项 5% 阈值。")
    add("")
    add("## 4. ARMA 定阶与一步预测")
    add("")
    add(f"对去均值收益使用 p 个自回归项、q 个移动平均项和当期创新。"
        f"训练期遍历 p = 0…{ARMA_MAX_P} 和 q = 0…{ARMA_MAX_Q}，优化上限为 {ARMA_MAXITER} 次。"
        "同时含 AR 和 MA 项时，比较默认初值与系数全零初值，在有效收敛结果中保留对数似然较高者。"
        "再分别最小化 AIC 与 BIC。不同数值平台仍可能给出不同的高阶解。")
    add("")
    add(md(sel, ["index", "n_grid", "n_converged", "best_aic_p", "best_aic_q", "best_aic",
                 "best_bic_p", "best_bic_q", "best_bic"]))
    add("")
    add(f"固定两套训练期阶数，每 {ARMA_REFIT_EVERY} 个交易日用扩展窗口重估。"
        "每天先预测再用当日收益更新状态。重估失败时更换初值重试，仍失败则终止。"
        "表 6 使用稳健协方差估计系数标准误。")
    add("")
    grid = read("table04_arma_grid.csv")
    diagnostics = arma_diag.merge(grid[["index", "p", "q", "min_ar_root", "min_ma_root"]],
                                  on=["index", "p", "q"], validate="many_to_one")
    add(md(diagnostics, ["index", "criterion", "p", "q", "min_ar_root", "min_ma_root",
                         "LB_resid_p10", "LB_resid_p20", "LB_resid2_p20", "ARCHLM10_p"]))
    add("")
    add("线性残差 Ljung–Box 检验使用 k−p−q 个自由度，非正时留空。平方残差检验使用 k 个自由度。"
        "残差存在异方差时，常规卡方近似应谨慎解释。")
    add("")
    for rule, rows in diagnostics.groupby("criterion"):
        rejected = rows[rows.LB_resid_p20.lt(.05)]
        add(f"- {rule} 方案中，残差 LB(20) 在 5% 水平拒绝无自相关的指数为"
            + ("、".join(rejected["index"]) or "无") + "。")
    nearest = diagnostics.loc[diagnostics.min_ma_root.idxmin()] if diagnostics.min_ma_root.notna().any() else None
    if nearest is not None and nearest.min_ma_root < 1.01:
        add(f"- {nearest['index']} 的 {nearest.criterion} 方案最小 MA 根模为 {nearest.min_ma_root:.6f}，"
            "接近可逆性边界，需谨慎解释高阶参数。收敛标志不能保证全局最优。")
    add("")
    add("## 5. 条件方差建模")
    add("")
    add("各模型单独估计常数均值 μ，创新 εₜ = rₜ − μ，条件方差 hₜ，标准化创新 zₜ = εₜ / √hₜ。"
        "在正态与标准化 Student-t 创新下分别估计以下模型。")
    add("")
    add("- GARCH 令 hₜ = ω + αεₜ₋₁² + βhₜ₋₁。")
    add("- GJR-GARCH 在上式中加入 γ εₜ₋₁² I(εₜ₋₁ < 0)。")
    add("- EGARCH 令 ln hₜ = ω + α(|zₜ₋₁| − √(2/π)) + γzₜ₋₁ + β ln hₜ₋₁。")
    add("")
    valid = garch[garch.convergence_flag.eq(0)]
    chosen = valid.loc[valid.groupby(["index", "model"]).bic.idxmin()].copy()
    add("表 8 给出全部有效估计。下表按各指数、各模型的训练期 BIC 选择分布。"
        "固定分布后每日扩展窗口重估，预测下一交易日方差。分布间的比较仅限训练期。")
    add("")
    add(md(chosen, ["index", "model", "dist", "aic", "bic", "persistence", "LB_z_p20", "LB_z2_p20", "ARCHLM10_p"]))
    add("")
    add("持续性在 GARCH 中为 α + β，在 GJR-GARCH 中为 α + β + γ/2，在 EGARCH 中为对数方差系数 β。"
        "表中 LB 检验分别针对标准化残差及其平方。")
    add("")
    gamma = chosen[["index", "model", "dist"]].merge(
        garch_par[garch_par.param.eq("gamma[1]")], on=["index", "model", "dist"], validate="one_to_one")
    gamma["等幅冲击中影响较大的一侧"] = [shock_direction(row.model, row.coef) for row in gamma.itertuples()]
    add(md(gamma, ["index", "model", "dist", "coef", "p_value", "等幅冲击中影响较大的一侧"]))
    add("")
    add("对等幅冲击，负冲击相对正冲击在 GJR 中增加 γ ε² 的方差，在 EGARCH 中增加 −2γ|z| 的对数方差。"
        "因此 GJR 的正系数和 EGARCH 的负系数指向相同的非对称方向。")
    add("")
    evidence = (f"{len(gamma)} 个非对称项中，{gamma.p_value.lt(.05).sum()} 个在 5% 水平显著，"
                f"{gamma.p_value.lt(.10).sum()} 个在 10% 水平显著。")
    add(evidence)
    add("")
    add("### 5.1 联合估计与训练期验证")
    add("")
    add("新增方案属于探索性分析。原测试期的基准结果已知，扩展方案的权重与惩罚强度仅由训练期确定。"
        "Joint-t 将 ARMA(1,1) 均值与 GARCH(1,1) 方差联合估计，采用单位方差的 Student-t 创新。"
        "均值预测为 μ + φ(rₜ₋₁ − μ) + θεₜ₋₁，约束 |φ|、|θ| < 1，α + β < 1。"
        f"每 {ARMA_REFIT_EVERY} 天重估，每天更新创新和条件方差。")
    add("")
    add(md(joint, ["index", "phi", "theta", "alpha", "beta", "nu", "LB_z_p20", "LB_z2_p20", "ARCHLM10_p"]))
    add("")
    add("标准化残差 LB(20) 扣除两个均值动态参数，平方残差不扣除。检验为近似诊断。"
        "Shrink 取联合均值预测乘以权重 w，限定在 [0,1] 内并最小化训练期最后五分之一的滚动预测均方误差。")
    add("")
    add(md(joint, ["index", "validation_start", "validation_end", "n_validation", "weight"]))
    add("")
    add("Ridge-ARX 每日用扩展窗口估计无截距岭回归，以过去 20 日收益、前一交易日隔夜跳空和收盘位置为解释变量。"
        "同一验证期选取使均方误差最低的惩罚系数，zero 表示无限惩罚下的零预测。表 20 保存所有候选。")
    add("")
    add(md(ridge[ridge.selected], ["index", "penalty", "validation_RMSE"]))
    add("")
    add("## 6. 样本外预测评价")
    add("")
    add(f"测试期为 {summary['test'][0]} 至 {summary['test'][1]}，每个指数有 {summary['n_test']} 个预测日。"
        "所有模型使用同一测试日期、同一扩展窗口规则。")
    add("")
    add("### 6.1 收益率预测")
    add("")
    add(md(ret_eval, ["index", "model", "H", "MAE", "RMSE", "MSE", "rank_MAE", "rank_RMSE"]))
    add("")
    add("MAE 是绝对误差的均值，RMSE 是平方误差均值的平方根。收益率按百分点计。零预测和扩展历史均值为基准。GARCH 族的常数均值由似然估计，"
        "可能与历史均值不同。同时列出两套 ARMA、联合模型、收缩与岭回归结果。")
    add("")
    add("### 6.2 波动率与方差预测")
    add("")
    add("波动率以条件标准差预测，对照当日绝对收益。基准为扩展历史标准差。"
        "绝对收益通常低估条件标准差，误差仅衡量与该代理的距离。")
    add("")
    add(md(vol_eval.replace({"model": {"Constant variance": "Historical std"}}),
           ["index", "model", "dist", "H", "MAE_vol", "RMSE_vol", "rank_MAE_vol", "rank_RMSE_vol"]))
    add("")
    add("方差预测的代理为平方收益，单位为百分点的平方。QLIKE 采用 r²/h − ln(r²/h) − 1，零收益日保留 ln h。"
        "平方收益的条件期望还包括条件均值的平方，均值较小时近似更好。")
    add("")
    add(md(vol_eval, ["index", "model", "dist", "H", "MAE_var", "RMSE_var", "QLIKE",
                      "rank_MAE_var", "rank_RMSE_var", "rank_QLIKE"]))
    add("")
    add("Pooled 对所有指数日等权，RMSE 先平均平方误差再开方。以下为合并样本中各指标的最低值。")
    add("")
    winners = []
    for target, frame, metrics in [
        ("收益率", pooled_returns, ["MAE", "RMSE"]),
        ("波动率", pool, ["MAE_vol", "RMSE_vol"]),
        ("方差", pool, ["MAE_var", "RMSE_var", "QLIKE"]),
    ]:
        for metric in metrics:
            best = frame[frame[metric] == frame[metric].min()]
            model = "、".join(best.model)
            if target == "波动率":
                model = model.replace("Constant variance", "Historical std")
            winners.append(f"{target} {metric} 最低为 {model}（{best[metric].iloc[0]:.4f}）")
            add("- " + winners[-1])
    add("")
    add("### 6.3 Diebold–Mariano 检验")
    add("")
    add("按 Diebold 和 Mariano（1995）的方法，损失差按模型 1 减模型 2，负值表示模型 1 平均损失更小。"
        "abs 和 sq 分别表示绝对损失与平方损失。合并检验先平均同日各指数的损失，再按交易日做双侧 HAC(5) 检验。"
        "嵌套模型和厚尾分布下需谨慎解释渐近 p 值。")
    add("")
    add(md(dm[dm["index"] == "Pooled"], ["market", "loss", "model_1", "model_2",
                                        "mean_loss_diff", "DM_stat", "DM_p", "Holm_p"]))
    add("")
    original = dm[dm.family == "original"]
    add(f"按指数的收益率和方差绝对、平方损失检验共 {len(original)} 项，"
        f"5% 水平下原始显著数为 {(original.DM_p < .05).sum()}，"
        f"Holm 校正后为 {(original.Holm_p < .05).sum()}。"
        "本组收益率包含 AIC 和两个基准。涉及 Joint-t、Shrink 或 Ridge-ARX 的所有比较归为扩展组。其余 BIC、波动率、QLIKE 分指数检验与合并检验分组校正。表 13 另列 HAC(10/20) 结果。")
    add("")
    add("### 6.4 Mincer–Zarnowitz 回归")
    add("")
    add("参照 Mincer 和 Zarnowitz（1969），用实际收益或平方收益对预测值回归，以 HAC(5) 协方差联合检验截距为 0、斜率为 1。"
        "预测值恒定时仅检验平均误差为零。未拒绝校准假设不能证明预测准确。")
    add("")
    add(md(mz, ["index", "market", "model", "test", "alpha", "beta", "R2", "Wald", "p"]))
    add("")
    add("### 6.5 模型置信集（MCS）")
    add("")
    main = mcs[(mcs["index"] == "Pooled") & (mcs.block == 10)]
    add(f"依照 Hansen 等（2011），合并检验使用极差统计量和平均区块长 10 日的平稳自助抽样，重复 {main.reps.iloc[0]} 次。"
        "90% 集合保留当前损失下不能排除的模型。表 15 同时列出 5 日、20 日区块与 95% 集合。")
    add("")
    included = main[main.in90].groupby(["market", "loss"]).model.agg("、".join).reset_index()
    add(md(included.rename(columns={"model": "90% MCS"})))
    add("")
    add("### 6.6 极端行情敏感性")
    add("")
    add("仅在方差评分时排除 2024 年 9–10 月，模型及其输入保持不变。"
        "event_SSE_share 为这两个月占全期平方误差的比例。主结果保留全部日期。")
    add("")
    add(md(event[event["index"] == "Pooled"]))
    add("")
    add("### 6.7 样本外误差与波动率代理")
    add("")
    add("将样本外预测误差对常数及自身 20 个滞后回归，HAC(5) Wald 检验所有滞后项系数是否同时为零。"
        "表 18 对全部指数与方案做 Holm 校正。该检验与训练期标准化残差检验的样本与对象均不同。")
    add("")
    add(md(errors, ["index", "model", "n", "HAC_p", "Holm_p"]))
    add("")
    add("以开、高、低、收盘价构造 Rogers–Satchell 和 Parkinson 两种日内方差，"
        "分别加上隔夜对数收益的平方，使用相同预测重新评分。两种近似均忽略隔夜与日内收益的协方差。"
        "表中各代理单独比较排名，不能直接比较不同代理的损失水平。")
    add("")
    add(md(proxies[proxies["index"] == "Pooled"].sort_values(["proxy","RMSE_var"]),
           ["proxy", "model", "RMSE_vol", "MAE_var", "RMSE_var", "QLIKE"]))
    add("")
    add("## 7. 图表")
    add("")
    add(fig("fig01_prices.png", "图1 四只宽基指数收盘点位"))
    add(fig("fig02_returns.png", "图2 日对数收益率"))
    add(fig("fig03_acf_pacf_000300.png", "图3 沪深300 收益率/平方收益率 ACF、PACF（其余指数同结构）"))
    add(fig("fig04_return_forecasts.png", "图4 测试集实际收益率与 ARMA/零预测"))
    add(fig("fig05_volatility_forecasts.png", "图5 测试集条件波动率预测"))
    add(fig("fig06_volatility_rmse.png", "图6 波动率与方差预测 RMSE"))
    add("")
    add("## 8. 结论与局限")
    add("")
    add("。".join(winners) + "。")
    add("")
    pairs = dm[(dm["index"] == "Pooled") & dm.market.eq("return") & dm.loss.eq("sq")
               & dm.model_2.eq("Zero (RW)") & dm.model_1.str.startswith("ARMA")]
    wins = (pairs.Holm_p.lt(.05) & pairs.mean_loss_diff.lt(0)).sum()
    add(f"在合并收益率平方损失下，与零预测的 {len(pairs)} 项比较中，"
        f"{wins} 项支持 ARMA 在 Holm 校正后显著降低误差（5% 水平）。" + evidence)
    add("")
    add("基础模型分别估计条件均值与方差，扩展模型联合估计。各方案重估频率存在差异。"
        "绝对收益和平方收益含有观测噪声，极端行情会影响排名。结果仅适用于本次样本与预测规则。")
    add("")
    adjusted = errors[errors.model.eq("joint") & errors.Holm_p.lt(.05)]
    add(f"联合模型训练期标准化残差 LB(20) 有 {joint.LB_z_p20.lt(.05).sum()} 组在 5% 水平拒绝。"
        f"样本外误差经多重校正后有 {len(adjusted)} 组拒绝无滞后预测力假设。"
        "训练期诊断良好无法保证样本外预测更准。")
    add("")
    add("## 9. 参考文献")
    add("")
    add("- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics, 31*(3), 307–327.")
    add("- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263.")
    add("- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica, 50*(4), 987–1007.")
    add("- Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance, 48*(5), 1779–1801.")
    add("- Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. *Econometrica, 79*(2), 453–497.")
    add("- Mincer, J., & Zarnowitz, V. (1969). The evaluation of economic forecasts. In J. Mincer (Ed.), *Economic forecasts and expectations* (pp. 3–46). NBER.")
    add("- Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns. *Econometrica, 59*(2), 347–370.")
    add("")
    add("- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business, 53*(1), 61–65.")
    add("- Rogers, L. C. G., & Satchell, S. E. (1991). Estimating variance from high, low and closing prices. *Annals of Applied Probability, 1*(4), 504–512.")
    add("")
    add("## 附录　复现")
    add("")
    add("```bash")
    add("python -m pip install -r requirements.txt")
    add("python run_all.py            # 已有 data/raw 时跳过下载")
    add("python -m unittest discover -s tests -v")
    add("```")
    add("")
    add("输出结构、字段说明见 `README.md`。"
        "预测明细在 `outputs/forecasts/`，表格在 `outputs/tables/`，"
        "图为 `outputs/figures/`。")
    add("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
