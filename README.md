# A-Share Multi-Factor Model — Statistical Diagnostics

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)

Open-source statistical diagnostics toolkit for quantitative equity models. Born from **38 iterations** of a production A-share multi-factor model.

## Quick Start

```bash
pip install numpy pandas scipy
python stats_diagnostics.py
```

## What's Inside

### `stats_diagnostics.py` — 6 functions

| Function | What it does |
|----------|-------------|
| `deflated_sharpe_ratio()` | DSR — is your Sharpe real or just multiple testing? |
| `haircut_sharpe()` | Penalizes Sharpe for non-normal returns + trial count |
| `benjamini_hochberg()` | BH FDR correction for factor p-values |
| `walk_forward_analysis()` | Aggregate stats across WF windows |
| `factor_ic_decay()` | Rolling window IC decay monitor |
| `icir_bootstrap_ci()` | Bootstrap CI for Information Coefficient IR |
| `analyze_version_evolution()` | Model version improvement analysis |

### `WHITEPAPER.md` — Full paper

38-version evolution of an A-share multi-factor model: ICIR from -0.01 to 1.26, 49 factors across 7 categories, PIT audit, engineering practices, and lessons learned.

## Background

| Metric | Value |
|--------|-------|
| Model | LightGBM LGBMClassifier |
| Universe | ~5,000 A-share stocks |
| Factors | 49 (7 categories) |
| Versions | 38 (v1-v38) |
| Active | v26 (OOS ICIR=1.128, IC>0=88.5%, WF Sharpe=1.48) |
| Validation | Dual-engine: custom + Backtrader (daily return corr=0.80) |

## Dependencies

```
numpy >= 1.24, pandas >= 2.0, scipy >= 1.10
```

## References

- Bailey & Lopez de Prado (2014). "The Deflated Sharpe Ratio"
- Benjamini & Hochberg (1995). "Controlling the False Discovery Rate"
- Lopez de Prado (2018). *Advances in Financial Machine Learning*

## License

MIT
