# 预算约束下的广告增量评估与分层投放决策

**[▶ 在线体验交互式决策沙盘（Streamlit Live Demo）](https://criteo-uplift-budget-decision-jjo6eck2zxa6t2kqtazhfy.streamlit.app/)**

基于 [Criteo Uplift v2.1](https://huggingface.co/datasets/criteo/criteo-uplift) 公开随机实验数据（13,979,592 条记录），回答一个完整的广告预算问题：

1. 开放广告投放资格，整体能带来多少额外转化？
2. 预算只够覆盖 20% 的用户时，应该按什么规则选人？
3. 第一批投完后，继续扩量到 50% 值不值得？
4. 广告涨价或毛利变化时，什么时候应该换渠道？
5. 企业上线前，应该怎样设计实验来验证真实净贡献？

> 本项目为个人公开数据分析项目。转化差及置信区间来自公开测试样本；毛利、渠道报价与渠道效果保留比例均为情景假设，不代表任何企业的真实 ROI。

## 核心结论

| 问题 | 结论（90 万条锁定测试集） |
|---|---|
| 整体 A/B（ITT 口径） | 每万名入组用户多 **+11.66** 名转化（95% CI 9.00～14.32） |
| 固定 20% 名额怎么选 | 转化概率模型 **+50.31** 人/万名被选用户，比随机选人高 **+38.65**（CI 27.89～49.41） |
| T-Learner 是否更好 | 相对转化模型 **−1.63**（CI −4.23～+0.96），无显著优势 |
| 是否扩量到 50% | 新增的 20%～50% 人群仅 **+0.54**（CI −1.54～+2.63），区间跨零 |
| 基础情景预算（毛利 100 元，竞价 1,200 元/万人） | 前 20% 净贡献 **+3,831 元/万人**；后续 30% **−1,146 元/万人** → 只投前 20% |
| 何时换渠道 | 竞价超过 **1,709 元/万人** 时，前 20% 改用低价渠道（200 元、保留 70% 效果）净贡献更高 |

### 分段边际增量断崖与分段净贡献

![分段边际断崖与净贡献](outputs/figures/01_marginal_cliff_and_budget.png)

### 四种选人策略对比与 Qini 曲线

![四策略对比与 Qini 曲线](outputs/figures/02_policy_comparison_curves.png)

### 前 20% 人群的竞价涨价敏感性与换渠道拐点

![渠道切换敏感性](outputs/figures/03_channel_switch_sensitivity.png)

## 交互式决策沙盘

- **在线访问**：https://criteo-uplift-budget-decision-jjo6eck2zxa6t2kqtazhfy.streamlit.app/

`app.py` 是一个 Streamlit 看板，只读取预聚合结果 `outputs/dashboard_summary.json`，无需原始数据即可运行：

- **左侧参数**：一键载入基础 / 竞价涨价 / 高毛利情景，或自由调节毛利、竞价报价、低价渠道费用与效果保留比例；
- **分段盈亏**：十分位 / 二十分位边际增量断崖图、竞价涨价敏感性曲线、分段净贡献决策表；
- **策略对比**：四策略单位效率曲线、Qini / 累计增量曲线，以及考虑名单重叠的成对差值检验；
- **线上验证**：A/B/C 三组分流方案与基于净贡献方差的样本量估算器。

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 方法要点

- **零泄漏分样**：按原始行号、固定随机种子无放回抽样，得到 5 份互不重叠的样本（30 万探索 / 150 万规则留出 / 80 万训练 / 30 万验证 / 90 万测试），共 380 万条。
- **ITT 口径**：可投放组实际曝光率仅 3.56%，评估时保留未曝光用户，估计「开放投放资格」的效应；`exposure`、`visit` 不进入模型。
- **模型只负责排序**：逻辑回归转化模型 p₁(x) 与双模型 T-Learner p₁(x) − p₀(x)；效果一律用名单内部原始分组的实际转化率差结算。
- **成对比较**：两份名单高度重叠（验证集约 89%），策略差值的标准误由行级残差作差后合成，保留重叠带来的相关性。
- **看新增人群而不是累计均值**：扩量决策只在 20%～50% 的新增人群上重新估计 A/B 差值。
- **线上口径切换**：离线用「每万名被选用户转化差」，线上主指标改为「每名入组用户净贡献」（含未被选中与未曝光者）。

## 项目结构

```text
├── app.py                     交互式决策沙盘
├── requirements.txt
├── sources.json               数据来源与校验信息
├── data/README.md             原始数据下载与 SHA-256 校验说明
├── scripts/
│   ├── download_criteo.ps1            下载并校验原始文件
│   ├── build_practice_db.py           30 万探索样本
│   ├── build_validation_db.py         150 万规则留出样本
│   ├── build_model_splits.py          训练 / 验证 / 测试分样
│   ├── audit_experiment_data.py       数据审计
│   ├── validate_f0_rule.sql           单特征规则留出验证
│   ├── estimate_break_even.py         早期盈亏平衡测算
│   ├── train_conversion_baseline.py   转化概率模型
│   ├── train_uplift_baseline.py       T-Learner 增量模型
│   ├── evaluate_conversion_baseline.py / evaluate_uplift_baseline.py   验证集评估
│   ├── evaluate_coverage_test.py      测试集多覆盖率与分段评估
│   ├── summarize_ranking_curves.py    AUUC / Qini
│   ├── estimate_segment_budget.py     分段预算与渠道情景
│   ├── export_dashboard_data.py       导出沙盘预聚合数据
│   └── generate_report_charts.py      生成报告图表
├── outputs/                   模型、评估结果 JSON 与图表
└── docs/
    ├── 01_数据来源与适用性核验.md
    ├── 03_线上验证实验方案.md
    ├── 05_分段预算与投放决策.md
    ├── 06_项目分析报告.md
    └── 08_项目全流程复盘.md
```

## 完整复现

原始数据约 311 MB，未包含在仓库中。环境：Python 3.10+，需 `numpy`、`pandas`、`scikit-learn`、`joblib`、`threadpoolctl`、`matplotlib`。

```bash
# 1. 下载并校验原始文件（见 data/README.md）
powershell -File scripts/download_criteo.ps1

# 2. 构建互斥样本
python scripts/build_practice_db.py
python scripts/build_validation_db.py
python scripts/build_model_splits.py

# 3. 审计、训练与评估
python scripts/audit_experiment_data.py
python scripts/train_conversion_baseline.py
python scripts/train_uplift_baseline.py
python scripts/evaluate_conversion_baseline.py
python scripts/evaluate_uplift_baseline.py
python scripts/evaluate_coverage_test.py
python scripts/summarize_ranking_curves.py
python scripts/estimate_segment_budget.py

# 4. 导出沙盘数据与图表
python scripts/export_dashboard_data.py
python scripts/generate_report_charts.py
```

## 阅读顺序

1. [项目分析报告](docs/06_项目分析报告.md)：整体 A/B、模型测试、分段预算和线上验证的完整结论。
2. [项目全流程复盘](docs/08_项目全流程复盘.md)：每一步的决策依据、计算口径与对应代码。
3. [分段预算与投放决策](docs/05_分段预算与投放决策.md)：毛利、报价与渠道情景表。
4. [线上验证实验方案](docs/03_线上验证实验方案.md)：A/B/C 三组设计、主指标与上线判据。
5. [数据来源与适用性核验](docs/01_数据来源与适用性核验.md)：数据选择依据与解释边界。

## 局限

- Criteo 发布前做过匿名随机投影与非均匀子采样，原活动的真实增量水平无法从公开数据恢复。
- 留出为同一公开文件内的行级留出，未检验跨时间、跨渠道泛化。
- 置信区间以锁定的模型和名单为条件，未计入重训波动和多重比较校正。
- 数据许可为 CC BY-NC-SA 4.0，仅用于非商业研究。
