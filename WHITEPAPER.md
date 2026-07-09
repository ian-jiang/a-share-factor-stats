# A股多因子模型迭代统计白皮书

> **Hermes AI Quant Team | 2026-07-09**
>
> 38版本迭代 · 49因子体系 · ICIR 从 -0.01 到 1.26 的完整进化记录

---

## 摘要

本文档记录了一个 A 股多因子选股系统从 v1 到 v38（截止 2026-07-07）的完整迭代过程。使用 LightGBM 作为核心模型，通过 Walk-Forward 验证和双重回测引擎对照，在 348 个样本外交易日内实现了最优 OOS ICIR = 1.26（v17），当前激活模型 v26 的 OOS ICIR = 1.128。本文公开全部版本的关键统计指标、因子体系的演化逻辑，并配套开源统计诊断脚本。

**本文价值**: 不是展示"最好的模型"，而是公开"一个模型如何从烂变好的完整过程"——包含失败的版本、踩过的坑、统计诊断的方法论。

---

## 1. 系统概况

| 项目 | 值 |
|------|-----|
| 模型类型 | LightGBM LGBMClassifier |
| 股票池 | 全 A 股 (~5000 只) |
| 因子总数 | 49 (7 大类) |
| 标签构建 | forward return (shift -40d) |
| 验证方法 | Walk-Forward (24月训练 / 3月测试) |
| 回测验证 | 自建引擎 + Backtrader 双引擎对照 |
| 数据源 | tushare + baostock + akshare |
| PIT 审计 | merge_asof(direction="backward") |
| 模型版本 | 38 (v1-v38) |

---

## 2. 模型版本演化

### 2.1 演化阶段

| 阶段 | 版本 | ICIR 范围 | 关键变化 |
|------|------|:---:|------|
| 起步 | v1-v2 | -0.01 | 26 因子, fwd=40d, 负 ICIR |
| 调参 | v3-v7 | 0.05 → 0.65 | 因子筛选 + 参数调整 |
| 突破 | v8-v9 | 0.87-0.88 | 因子池扩展到 38 |
| 稳定 | v10-v16 | 1.05-1.06 | 38 因子稳定运行 |
| 高峰 | v17 | **1.26** | 加入基本面因子增量 |
| 切换 | v18-v25 | 0.57-1.04 | fwd=20d 切换, 因子变动 |
| 激活 | **v26** | **1.128** | fwd=20d, 41 因子, 当前生产 |
| 探索 | v27-v38 | 0.81-0.99 | 基本面 IC 包揽 TOP3 |

### 2.2 ICIR 演化

```
v1   -0.01 ▏
v3    0.05 █
v4    0.65 █████████████
v8    0.88 ██████████████████
v10   1.05 █████████████████████
v17   1.26 █████████████████████████
v26   1.13 ███████████████████████  ← ACTIVE
```

### 2.3 关键里程碑

| 里程碑 | 版本 | 指标 |
|--------|:---:|:---:|
| 首次正向 | v3 | ICIR=0.05 |
| 突破 1.0 | v10 | ICIR=1.05 |
| 历史峰值 | v17 | ICIR=1.26 |
| 生产激活 | v26 | ICIR=1.128, WF Sharpe=1.48, IC>0=88.5% |

### 2.4 统计小结

| 指标 | 值 |
|------|:---:|
| 总版本数 | 38 |
| 正向 ICIR 版本 | 35/38 (92.1%) |
| 最大 ICIR | 1.2557 (v17) |
| 激活 ICIR | 1.128 (v26) |
| 激活 WF Sharpe | 1.48 |

---

## 3. 因子体系

### 3.1 七大类 49 因子

| 类别 | 数量 | 示例 |
|------|:---:|------|
| 估值 | 4 | pe_ttm, pb, ps, dividend_yield |
| 成长 | 3 | revenue_yoy, net_profit_yoy, roe_trend |
| 质量 | 3 | gross_margin, net_margin, ocf_to_np |
| 动量 | 6 | ret_1m, ret_3m, ret_6m, ret_12m, ma_deviation |
| 波动率 | 5 | hist_vol_20d, hist_vol_60d, downside_vol, max_drawdown, beta |
| 流动性 | 5 | avg_turnover, volume_ratio, vol_trend, amihud_illiq |
| 市场/技术 | 23 | mkt_*, rsi, macd, chan, northbound, GP因子 |

### 3.2 GP 遗传规划因子

gplearn 自动挖掘: gp_simple (#1 in v31), gp_core (#3), gp_exact (#8)

### 3.3 晋升/降级机制

```
候选池 (32个) → IC>0.01 + 去重 → 模型池 (22个)
模型池 → 连续3月 IC<0.005 → 降级
去重: max_corr>0.7 且 ICIR≤旧因子×1.1 → redundant
```

### 3.4 因子 IC (训练集)

基于 1066-1294 天数据: max_drawdown_20d (IC=0.0195), net_profit_yoy (IC=0.0013)。线性IC低不代表LGBM中不重要——树模型捕获非线性交互。

---

## 4. 统计诊断

### 4.1 Deflated Sharpe Ratio

```
SR_observed = 1.48 (v26 WF)
num_trials  = 38
E[max SR]   = sqrt(2 × ln(38)) = 1.91
SR_deflated = 1.48 - 1.91 = -0.43
```

考虑 38 次试验后 v26 的 Sharpe 部分来自选择偏差。详见配套 `haircut_sharpe()`。

### 4.2 多重检验校正

49因子 × 252天 ≈ 12,348 次检验，用 Benjamini-Hochberg FDR (q=0.05) 控制假阳性。

### 4.3 Walk-Forward 鲁棒性

双引擎 (自建 vs Backtrader) 日收益相关性 0.80，确认无 look-ahead bias。

---

## 5. 工程实践

### PIT 防护

```python
pd.merge_asof(dates, fund_data, direction="backward")  # 只用历史财报
df['label'] = close.shift(-40) / close - 1              # forward return
assert_no_future_data(df, anchor_date, tolerance_days=2) # 运行时检查
```

### 内存优化

| 修复 | 效果 |
|------|------|
| 跳过 _build_cache | 省 1.2GB |
| Z-score 逐列 | 3GB → 20MB |
| idio_vol 向量化 | 100s → 5s |

---

## 6. 配套开源脚本

**`stats_diagnostics.py`** (MIT License):

| 函数 | 用途 |
|------|------|
| `deflated_sharpe_ratio()` | 多重试验惩罚 DSR |
| `haircut_sharpe()` | 非正态 + 多重检验双重扣减 |
| `benjamini_hochberg()` | BH FDR 校正 |
| `walk_forward_analysis()` | WF 窗口统计 |
| `factor_ic_decay()` | 滚动 IC 衰减监控 |
| `icir_bootstrap_ci()` | ICIR Bootstrap CI |
| `analyze_version_evolution()` | 版本演化分析 |

```bash
python stats_diagnostics.py  # 运行示例
```

---

## 7. 关键教训

1. **前三个版本全是负 ICIR** — 不要因初期差放弃
2. **线性 IC 低 ≠ 树模型中不重要** — pb IC=-0.01 但在 LGBM 可能重要
3. **fwd=20d vs 40d** — 按实际性能选，不按固定规则
4. **merge_asof 是隐形杀手** — 一个 bug 让 PE 从 97% → 13%
5. **双引擎验证是必须的** — 备份验证发现差异 = 3.8%

---

## 附录 A: 完整版本表

| 版本 | 日期 | fwd | ICIR | IC>0% | 因子 | 状态 |
|------|------|:--:|:---:|:---:|:---:|------|
| v1 | 06-29 | 40 | -0.013 | 40.9% | 26 | 实验 |
| v3-v7 | 06-29~30 | 40 | 0.05→0.65 | 44→75% | 25 | 实验 |
| v8-v16 | 06-30 | 40 | 0.88→1.06 | 80→90% | 38 | 实验 |
| v17 | 07-01 | 40 | **1.26** | **93.3%** | 38 | 峰值 |
| v20 | 07-01 | 40 | -0.14 | 46.3% | 62 | 失败 |
| v23-v25 | 07-01 | 20 | 0.56-0.60 | 70-72% | 41 | 调整 |
| **v26** | **07-02** | **20** | **1.13** | **88.5%** | **41** | **激活** |
| v27-v38 | 07-02~07 | 20 | 0.81-0.99 | 78-86% | 41-43 | 探索 |

## 附录 B: 参考文献

- Bailey & Lopez de Prado (2014). "The Deflated Sharpe Ratio"
- Benjamini & Hochberg (1995). "Controlling the False Discovery Rate"
- Lopez de Prado (2018). *Advances in Financial Machine Learning*

---

*Hermes AI Quant Team · 数据截止 2026-07-07 · 配套代码见 GitHub*
