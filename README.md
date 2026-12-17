# A股宽基指数收益率与波动率时间序列研究（可复现管道）

本目录包含一项针对沪深300、创业板指、中证500、中证1000的日频收益率/波动率
建模与样本外预测研究。数据、代码、表格、图形和运行日志均可复现。

## 1. 环境

- Python 3.12（本次离线复算使用 3.12.14）
- 依赖版本见 `requirements.txt`
- 主要库：`akshare==1.19.1`、`statsmodels==0.14.2`、`arch==9.0.0`、
  `numpy==1.26.4`、`pandas==2.2.2`、`scipy==1.13.1`、`matplotlib==3.9.2`

安装：

```bash
python -m pip install -r requirements.txt
# 若 arch 安装受网络/临时目录限制，也可将 wheel 解压到 .vendor，
# 代码会自动把 .vendor 加入 sys.path（见 scripts/04_garch.py）。
```

### 九页英文报告的补充分析（8 页正文 + 1 页附录）

安装上述依赖后，在仓库根目录运行 `python report/run.py`。脚本离线读取仓库中的
行情快照、ARMA 参数和一步预测，向 `outputs/report/` 写入 20 份 CSV 和图 5、图 6。
该目录可重新生成。若需从行情重新拟合，先运行 `python run_all.py`。
详见[报告表格与代码对照](report/README.md)。

## 2. 数据

- 来源：AKShare `index_zh_a_hist`（东方财富日频指数行情）
- 底层接口：`https://push2his.eastmoney.com/api/qt/stock/kline/get`，
  `fqt=0`（不复权）
- 接口：`ak.index_zh_a_hist(symbol=code, period="daily",
  start_date="20150101", end_date="20241231")`
- 指数代码：`000300` 沪深300、`399006` 创业板指、`000905` 中证500、
  `000852` 中证1000
- 下载日期：2026-11-20（记录于 `data/processed/metadata.json`）
- 复权：指数收盘点位，无复权；不使用个股调整后收盘价
- 字段：日期、开盘、收盘、最高、最低、成交量、成交额、振幅、涨跌幅、
  涨跌额、换手率；基础模型用日期和收盘价。岭回归与区间代理另用开、高、低价
- 对齐：逐日检查各指数日历，发现不一致时中止，避免跨日计算收益
- 缺失/停牌：随库快照有 2431 个共同交易日，无缺失收盘、重复日期或零成交量
- 异常值：保留（2015 股灾、2020-02-03、2024-09/10 行情均保留）；
  主结果不做缩尾或删除，另检验排除 2024 年 9–10 月评分日期的影响

原始文件：`data/raw/<code>.csv`；处理后：
`data/processed/prices_wide.csv`、`returns_wide.csv`、`metadata.json`。

随库 CSV 是旧版程序保存的已清洗数据，无法追溯当时接口返回的重复记录。
新版下载先检查四份行情，全部通过后保存清洗前的 AKShare 表格。
`data/raw/manifest.json` 记录来源、下载区间和 SHA-256（统一换行符）。
离线运行会核验文件并重建价格、收益与元数据，保留下载时间。
清洗前统计重复日期，只合并完全相同的重复行。日期冲突或无效收盘价会中止运行。
如果快照不完整、校验失败或请求超出下载区间，可恢复仓库快照或显式重新下载。

收益率定义：

```
r_t = 100 * [ln(P_t) - ln(P_{t-1})]
```

## 3. 样本划分与预测规则

- 全样本：2015-01-06 至 2024-12-31，共 2430 个收益率观测
- 训练集：前 80%，1944 个观测（2015-01-06 至 2022-12-28）
- 测试集：后 20%，486 个观测（2022-12-29 至 2024-12-31）
- 所有模型使用完全相同的测试日期
- 滚动一步向前预测，扩展窗口；预测 t 日仅使用 t-1 及之前的信息
- ARMA：每 10 个交易日重新 MLE 估计参数；两次重估之间用最后一次参数
  用 `extend` 按顺序滤波，每天先预测再更新状态，预测仍为一步向前
- GARCH 族：每个预测起点都重新估计参数（以上一次估计为初值）
- 参数是否重估、波动率代理定义均在报告中明确说明

## 4. 目录结构

```
.
├─ data/
│  ├─ raw/                     # 行情快照与校验清单
│  └─ processed/               # 对齐后的价格、收益率、元数据
├─ src/
│  ├─ config.py                # 路径、样本、模型网格等配置
│  ├─ robustness.py            # 训练期验证、岭回归、误差诊断与 OHLC 代理
│  ├─ evaluation.py            # 预测对齐、每日损失、DM、MZ、MCS
│  └─ plots.py                 # 统一绘图样式
├─ scripts/
│  ├─ 01_download.py           # 下载 + 清洗 + 对齐 + 收益率
│  ├─ 02_descriptives.py       # 描述统计、ADF、LB、ARCH-LM、ACF/PACF
│  ├─ 03_arma.py               # ARMA 6x6 定阶、诊断、滚动预测
│  ├─ 04_garch.py              # GARCH/EGARCH/GJR × normal/t、滚动预测
│  ├─ 04b_joint.py             # 联合估计、内层验证与收缩
│  ├─ 05_evaluate.py           # MAE/RMSE/QLIKE、DM、MZ、MCS、图表
│  └─ 06_stage_report.py       # 从表格自动生成 STAGE_REPORT.md
├─ outputs/
│  ├─ tables/                  # table00–table20（csv + md）
│  ├─ figures/                 # fig01–fig06
│  ├─ forecasts/               # arma_forecasts.csv, garch_forecasts.csv
│  ├─ logs/                    # 运行日志
│  └─ results_summary.json     # 关键结果索引
├─ STAGE_REPORT.md             # 第一阶段结果（自动生成，含表与图）
├─ run_all.py                  # 一键运行（可跳过已下载数据）
├─ requirements.txt
└─ README.md
```

## 5. 运行

```bash
# 全流程（默认核验并复用随库行情）
python run_all.py

# 强制重新下载
python run_all.py --redownload

# 或分步运行
python scripts/01_download.py --cached
python scripts/02_descriptives.py
python scripts/03_arma.py
python scripts/04_garch.py
python scripts/04b_joint.py
python scripts/05_evaluate.py
python scripts/06_stage_report.py
```

ARMA 按指数并行估计，最多使用四个进程。入口脚本限制每个进程的数值计算线程数。
不同平台和数值库可能导致高阶模型收敛至不同的局部最优值。

## 6. 输出文件与预期结构

### 表格

| 文件 | 内容 |
|---|---|
| `table00_sample_split.csv` | 样本区间、训练/测试观测数 |
| `table01_descriptives.csv` | N、均值、标准差、偏度、超额峰度、JB、最小/最大 |
| `table02_adf.csv` | 训练期与全样本价格/收益率 ADF（常数、常数+趋势）、滞后、统计量、p |
| `table03_serial_dependence.csv` | 训练期与全样本收益率/平方收益率 LB(10,20)、ARCH-LM(10) |
| `table04_arma_grid.csv` | 4 指数 × 36 个 ARMA(p,q) 的 AIC/BIC、初值、收敛状态、迭代次数及根模 |
| `table05_arma_selection.csv` | AIC/BIC 最优阶数、最终选择、样本区间、对数似然 |
| `table06_arma_params.csv` | AIC 和 BIC 方案的系数、稳健标准误、t、p、置信区间 |
| `table07_arma_diagnostics.csv` | ARMA 残差 LB、平方残差 LB、ARCH-LM |
| `table08_garch_comparison.csv` | 6 个 GARCH 模型的 llf/AIC/BIC/持续性/诊断 |
| `table09_garch_params.csv` | GARCH 族参数、标准误、t、p、显著性 |
| `table10_garch_diagnostics.csv` | 标准化残差 LB、平方 LB、ARCH-LM |
| `table11_return_forecast_eval.csv` | 收益率预测 MAE/RMSE/MSE（分指数与 Pooled） |
| `table12_vol_forecast_eval.csv` | σ 对绝对收益、h 对平方收益的 MAE、RMSE 与排名，另列方差 QLIKE |
| `table13_dm_tests.csv` | 收益率、波动率和方差的 DM 检验与 Holm 校正 |
| `table14_mz_calibration.csv` | 分指数的 Mincer–Zarnowitz 回归与联合检验 |
| `table15_model_confidence_set.csv` | 90% 和 95% 模型置信集及区块长度敏感性 |
| `table16_event_sensitivity.csv` | 极端行情对方差 RMSE 和平方误差总和的影响 |
| `table17_joint.csv` | 联合模型的训练期诊断、内层验证区间与权重 |
| `table18_error_tests.csv` | 样本外误差滞后项 HAC 联合检验 |
| `table19_proxy_scores.csv` | 三种日频方差代理下的同日重评 |
| `table20_ridge_validation.csv` | 每个指数的完整岭回归惩罚网格与验证 RMSE |

### 图形

- `fig01_prices.png`：四指数收盘点位
- `fig02_returns.png`：四指数日对数收益率
- `fig03_acf_pacf_<code>.png`：收益率/平方收益率 ACF、PACF
- `fig04_return_forecasts.png`：测试集实际收益率 vs ARMA/零预测
- `fig05_volatility_forecasts.png`：测试集绝对收益与 GARCH 族 σ̂
- `fig06_volatility_rmse.png`：波动率和方差 RMSE 分面比较

### 预测明细

- `outputs/forecasts/arma_forecasts.csv`：
  `date,index,actual,yhat_arma,yhat_bic,n_obs,refit`
- `outputs/forecasts/garch_forecasts.csv`：
  `date,index,model,dist,actual,mu,h,sigma,n_obs,fit_ok,convergence_flag`

- `joint_forecasts.csv` 和 `joint_refits.csv` 保存验证、测试两期的逐日预测与重估参数。收缩预测仅对测试期填值。
- `return_panel.csv` 对齐全部收益率预测，`range_proxies.csv` 给出两种含隔夜项的方差代理。

### 阶段报告

- `STAGE_REPORT.md`：由 `scripts/06_stage_report.py` 从上述表格自动生成，
  包含数据、检验、模型比较、样本外评价、图表、结论、局限与参考文献。
- `outputs/results_summary.json`：关键结果索引（样本划分、ARMA 阶数、
  最优模型、GARCH AIC/BIC 选择）。

## 7. 方法要点

- 训练期单独做 ADF、Ljung–Box 与 ARCH-LM，完整样本统计用于描述。
- ARMA 使用常数项，p 和 q 各从 0 到 5，每次优化最多 500 次迭代。
  对同时含 AR 和 MA 项的候选，分别使用默认初值与 AR、MA 系数全零的初值，
  取收敛且参数、似然、信息准则均有限的最高似然结果。初值比较只用训练集。
  AIC 与 BIC 各自定阶并预测，分别对应 `yhat_arma`、`yhat_bic`。
  表 5 的 chosen_p、chosen_q 保留 AIC 口径。表 6 使用稳健协方差。
  表 7 的线性残差 LB 使用 k−p−q 个自由度，非正时留空。平方残差 LB 使用 k 个自由度。
- ARMA 和 GARCH 滚动重估均要求收敛且估计值有限，重试后仍失败则中止。
- GARCH 族：GARCH(1,1)、GJR-GARCH(1,1)、EGARCH(1,1) × normal/t，
  常数均值；按 AIC/BIC 与残差诊断比较；样本外用 BIC 选定的分布。

### 探索性扩展

原测试期的表现已被查看。扩展方案采用最后 389 个训练日做逐日验证，测试期用于统一比较。
`04b_joint.py` 以标准化 Student-t 似然联合估计 ARMA(1,1) 与 GARCH(1,1)，
每十日重估，日间递推。首次尝试两组初值，后续使用上期参数，失败时回到两组初值。
Shrink 以验证期预测 f 和实际值 y 计算权重 clip(Σfy/Σf², 0, 1)，零分母取 0。

Ridge-ARX 的自变量是过去 20 个收益、上一个交易日的 100 ln(O/前收) 和 100 ln(C²/HL)。
模型不含截距，每天用历史样本最小化平均平方误差加 λ 倍系数平方和。
惩罚按验证 RMSE 选择，包含零预测极限，测试期不再调整 λ。
表 18 使用常数和 20 个滞后误差解释当前样本外误差，对滞后系数做 HAC(5) Wald 检验，
24 项共同做 Holm 校正。该检验与表 17 对训练期标准化残差的 LB 检验不同。

表 19 用平方收益、隔夜收益平方加 Rogers–Satchell 或 Parkinson 日内方差分别评分。
仅使用测试日的 OHLC 做事后评价。替代代理的波动率口径为方差代理开平方。
全体模型使用相同日期和观测代理，按代理分别解释结果。

### D 部分复现

已有仓库中的预测和训练表格时，可从项目根目录直接运行，无需再次下载行情或拟合模型。

```bash
python scripts/05_evaluate.py
python scripts/06_stage_report.py
python -m unittest discover -s tests -v
```

- 逐个核对日期、实际收益、历史样本量、GARCH 拟合状态以及 σ² = h。
  如果出现缺行、重复、回退或未收敛预测，先检查预测文件并重新拟合对应模型。
- 收益率、波动率、方差分别使用 r、|r|、r² 评分。绝对收益通常低估条件标准差，
  平方收益的条件期望还含均值的平方。两者都是日频代理。
  已移除后向五日均值评分，其中四天在预测时已知。表 12 的历史方差行同时报告其平方根的波动率误差。
- QLIKE 使用 r²/h − log(r²/h) − 1。r 为零时保留 log(h)，
  省去仅依赖观测值的常数以保留配对损失差。合并 RMSE 先平均所有平方误差再开方。
- DM 用模型 1 减模型 2 的逐日损失差。负数表示模型 1 平均损失较小。
  表中 abs、sq 对应 MAE、RMSE 的损失函数。双侧 Newey–West HAC 使用 Bartlett 权重、
  分母 n 和 5 阶滞后，另报 10、20 阶。常数损失差的统计量留空。嵌套模型的渐近结果仅供参考。
- Holm 分六组校正。涉及 Joint-t、Shrink 或 Ridge-ARX 的 250 项统一归入 extension。
  其余比较中，original 为 72 项分指数收益率（AIC 与两基准）和方差比较，
  BIC 为 24 项涉及 BIC 的分指数比较，volatility 和 QLIKE
  分别为新增的分指数检验，pooled 为原有合并检验。合并 DM 和 MCS 先对同日四个指数的损失等权平均，
  按 486 个交易日推断，避免把同日指数当成独立样本。
- MZ 按指数回归实际值对预测值，使用 HAC(5) 联合检验截距为 0 且斜率为 1。
  恒定预测仅检验平均误差为零。绝对收益不是条件标准差的无偏代理，因此不对 σ 作 MZ 校准检验。
- MCS 使用 arch.bootstrap.MCS 的极差统计量和 10,000 次平稳区块自助抽样，
  固定种子 20241120，主区块平均长 10 日，另报 5、20 日。入选表示无法排除，不能证明模型等效。
  完全相同的损失序列共用一个自助抽样结果，其相互比较的 DM 统计量留空。
- 表 16 仅在评分时排除 2024 年 9 月和 10 月，保持历史信息和预测不变。
  主要结果仍使用完整测试期。

## 8. 复现注意事项

- `arch==9.0.0` 的 `ARCHModel.fit` 使用 `starting_values` 而非旧版的
  `start_params`；代码已按 9.0.0 编写。
- 若本机无法联网，`data/raw` 与 `data/processed` 已包含本次运行的数据，
  可直接从 `scripts/02_descriptives.py` 开始复现；下载脚本会记录失败信息。
- 分析表格与阶段报告由脚本重新计算。课程论文是本次分析的定稿快照，换数据后需重新核对文稿。

## 9. 课程论文

[PDF](paper/REPORT.pdf) · [可编辑 Word 文件](paper/REPORT.docx) · [论文原稿](paper/REPORT.md)

如需重新排版，安装 Pandoc、Noto CJK 字体和 WeasyPrint 系统依赖，在项目根目录执行以下命令。
论文导出独立于模型流程，`run_all.py` 不会覆盖人工编辑的论文。

```bash
python -m pip install -r paper/requirements.txt
python paper/render.py
```
