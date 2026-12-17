# MFM5110 Group 7 | Replication supplement

This package accompanies the nine-page English report (eight pages plus Appendix A) *Forecasting Returns and Volatility in China’s A-Share Market*, including the expanded model comparison and Figures 5 and 6. The table numbers below refer to the report. The file names in the main repository use a different numbering system.

## Run the supplement

From the repository root, use Python 3.12 and the pinned dependencies.

```sh
python -m pip install -r requirements.txt
python report/run.py
```

The command reads the archived one-step forecasts, training parameters and price snapshots offline.
It regenerates 20 CSV files and two PNGs in `outputs/report/`. To re-estimate the models first,
run `python run_all.py` before the supplement. For Figures 5 and 6, install Times New Roman
or point `TNR_DIR` to its TrueType files. Otherwise the plots use DejaVu Serif.

The **Main project** entries below refer to file prefixes under `outputs/tables/`.
All additional CSV and PNG names refer to `outputs/report/`.

## Report table guide

| Report table | Calculation | Where to find the results |
|---|---|---|
| 1 | Main project | Descriptive statistics in table01. |
| 2 | Main project | Training rows in table02 (constant) and table03. |
| 3 | Main project | ARMA orders and residuals in table05 and table07. |
| 4 | Main project | Student-t rows of table08, table09 and table10. |
| 5 | Main project | ARMA-AIC, ARMA-BIC and zero from table11. Pooled RMSE takes the square root after pooling daily squared errors. |
| 6 | `evidence.py` | `time_scores.csv` and the SE rows with block 10 in `expanded_mcs.csv`. |
| 7 | `diagnostics.py` | Use the r2 rows in `variance_proxies.csv`. RS and Parkinson rows use the same seven models. |
| 8 | `evidence.py` | `paired_intervals.csv` contains loss reductions, DM tests and intervals. |
| 9 | `diagnostics.py` | `calibration.csv` contains raw and Holm-adjusted tests for returns and conditional second moments. |
| A1 | `sensitivity.py` | Group `residual_tests.csv` by rule and count values below 0.05 in base_Holm, std_Holm and adj_Holm. Use RMSE_base, RMSE_adj and Holm_p from `correction_scores.csv`. |
| A2 | `diagnostics.py` | Minimize MAE and RMSE separately over all seven forecasts per proxy in `volatility_proxies.csv`. |
| A3 | `evidence.py` | Use the Mean rows of `implementation.csv`. The columns are weight_pct, vol_pct and CAGR_pct. The exposure-matched comparison is retrospective. |
| Figures 5–6 | `plots.py` | `figure_paths.csv` and `shock_windows.csv` supply daily series and the event summaries. |

For the detailed checks behind Sections 4–6, see table13 (DM), table15 (baseline confidence sets), table16 (event sensitivity), table19 (range proxies), `correction_scores.csv` (residual correction), `volatility_proxies.csv` (alternative measures), and `implementation.csv` (portfolio comparisons).

## Archived inputs

The four series are CSI 300 (000300), ChiNext (399006), CSI 500 (000905) and CSI 1000 (000852). The first 1,944 daily log returns per index are training data. The final 486 dates run from 29 December 2022 through 31 December 2024. Returns are in percentage points.

| File | Repository source |
|---|---|
| `returns_wide.csv` | `data/processed/returns_wide.csv` |
| `arma_forecasts.csv`, `garch_forecasts.csv`, `joint_forecasts.csv` | `outputs/forecasts/` |
| `table06_arma_params.csv` | `outputs/tables/` |
| OHLC prices | `data/raw/<index>.csv` checked against the snapshot manifest and returns by `src.robustness.quote_frames`. |

## Interpretation and checks

- **Dynamic benchmarks.** The EWMA decay is 0.94. Its first variance uses the first squared return. The 22-day variance uses the prior 22 returns with divisor 21. See `variance_paths.csv` for the daily series. QLIKE comparisons use squared returns. Holm adjustment covers ten tests across the two benchmarks and five samples.
- **Volatility targeting.** Each strategy starts in cash. Portfolio returns use simple returns, 252 days per year, zero cash interest and a cost of 10 basis points per unit of absolute turnover, including the initial purchase. The volatility target is 15% with exposure capped at 100%. Each index is simulated separately.
- **Residual analysis.** Training residuals come from filtering the first 1,944 observations with the stored ARMA estimates. Fit an intercept and 20 lags once. Each correction uses only earlier errors of the original model. The first 20 lagged values come from the end of training and are progressively replaced with realized forecast errors. See `correction_paths.csv`. The scaled diagnostic divides original errors by the one-day GARCH-t standard deviation. It leaves the forecasts unchanged. Each of 24 HAC(5) Wald tests uses 466 observations. Holm adjustment applies jointly to 8 original, 8 standardized and 8 corrected series. This family is separate from the baseline tests in table18. Pooled squared-loss DM tests compare corrected with original paths, with Holm adjustment across the two order-selection rules.
- **Volatility proxies.** The absolute return, a scaled absolute deviation from the expanding prior mean and two daily range proxies are measured on identical dates. `scale_factors.csv` contains training-only scale factors. `proxy_paths.csv` contains the daily volatility proxies and forecasts. Each range proxy includes the squared overnight gap before taking the square root. Model rankings apply within each row. The 24 squared-loss tests against historical volatility form one Holm family. This family is distinct from Table 8.
- **Paired tests.** For pooled DM statistics in the original comparisons, average model-minus-benchmark loss differences across the four indices each day, then use 486 daily observations with Bartlett HAC(5) variance and a two-sided normal reference. The new checks are exploratory and leave the original set of models unchanged.

## Expanded evaluation

- **Table 6.** Volatility means daily forecast standard deviation. Score all seven rules on absolute daily log returns. The 2023 and 2024 subsamples each contain 242 sessions. The two remaining dates in 2022 count only toward the full test window. Date-level losses average the four indices, preserving shared events. The expanded model confidence sets use the range statistic, 10,000 stationary bootstrap draws, mean block lengths 10, 5 and 20, and seed 20241120. The loss labels AE and SE denote absolute and squared errors. Compare the seven-candidate analysis with the original five-candidate volatility analysis in outputs/tables/table15.
- **Figures 5–6.** Subtract EGARCH-t losses from EWMA losses. Figure 5 takes the difference between the two trailing 22-session RMSEs. Figure 6 accumulates daily mean squared-error differences from the first test day. The trough on 9 October and the crossover on 13 November 2024 are descriptive dates chosen after observing the results.
- **Table 8.** Positive values indicate lower loss for the first model. This gain convention reverses the DM sign convention in outputs/tables/table13 without changing the two-sided p-value. Use HAC(5) and 10,000 circular moving-block draws with each date kept intact. Percentile intervals are pointwise. Columns lo10 and hi10 use 10-day blocks. Analogous columns report 5- and 20-day checks. The CSV also provides exploratory Holm-adjusted p-values across these four contrasts, separate from the original test families. These intervals condition on the archived forecasts. They do not rerun model selection.
- **Implementation checks.** The fixed matched weights use each index's mean realized target weight. They are retrospective and cannot guide trades in advance. The training-only rule holds the weight computed from the first 1,944 returns throughout the test. The delayed rule uses the previous session's target weight and starts with a zero weight on the first test date. The simulated index returns exclude fund tracking errors and market impact.

## Additional checks in the revised report

- `market_effects.csv` compares EGARCH-t with EWMA on the full panel, individual indices and all four leave-one-out panels. Each trading date has equal weight. A positive gain favors EGARCH-t. The index comparisons are descriptive, with unadjusted two-sided p-values.
- `clark_west.csv` tests improvement over zero with an approximate one-sided Clark–West test for each ARMA rule. Average the adjusted squared-error gain 2 × realized return × forecast across markets before applying the Bartlett HAC(5) standard error. Holm adjustment covers the two rules. Inference conditions on the selected training orders.
- Table 9 uses the return forecast for returns and the conditional variance plus the squared conditional mean for squared returns. The 16 reported tests form one Holm family. The separate variance-only sensitivity in `calibration.csv` matches the original table14 specification.
- Table A3 reports net compound growth. The additional `gross_CAGR_pct` column repeats each weight path at zero cost. Both columns average growth rates across four separate investments.
