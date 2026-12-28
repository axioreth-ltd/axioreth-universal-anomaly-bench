# AXIORETH Universal 11-Industry & Real-World Multi-Dataset Anomaly Benchmark (v1.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-0B1F3A.svg)](LICENSE)
[![Real Data: 52,584 Obs](https://img.shields.io/badge/Public%20Data-52%2C584%20Real%20NAB%20%2B%20Open--Meteo-0284C7.svg)](#)
[![Industries: 11 Unified](https://img.shields.io/badge/Cross--Domain-11%20Industries%20Zero--Tuning-059669.svg)](#)
[![Merkle: SHA-256 Verified](https://img.shields.io/badge/Evidence-SHA--256%20Merkle%20Manifest-D97706.svg)](results/evidence_manifest.json)

**Author:** Bilal Razzaq — **AXIORETH LTD** (UK Company No. 17652441, 124–128 City Road, London EC1V 2NX) | [axioreth.com/research](https://axioreth.com/research)

![AXIORETH Universal 11-Industry & Real Numenta NAB Benchmark](figures/fig4_universal_11_industries.png)

Reproducible open-source benchmark testing **one single self-calibrating CPU-only engine** (`AxiorethUniversalEngine`, zero per-domain hyperparameter tuning) across **three independent evaluation tracks**:
1. **Track 1 — 7 Real-World Numenta Anomaly Benchmark (NAB) Streams (51,852 real timestamped observations):** AWS EC2 CPU, AWS RDS CPU, Industrial Machine Temperature, Building Ambient HVAC, NYC Taxi Demand, Rogue Agent Key-Hold, and Ad Exchange CPC.
2. **Track 2 — Real Open-Meteo European Grid Extreme Weather (2024, 732 real daily observations):** London UK & Berlin Germany solar irradiance, wind storm, and freeze/heatwave extremes.
3. **Track 3 — Unified 11-Industry Cross-Domain Transfer Matrix:** All 11 Axioreth industries (`freight`, `invoices`, `ap`, `robotics`, `manufacturing`, `energy`, `satellite`, `cloud`, `telecom`, `claims`, `agriculture`) scored by the exact same engine with Online Adaptive Conformal Inference (ACI, $\alpha=0.05$).

> **Strict Public Dataset Attribution:** Uses independent public benchmark datasets from the Numenta Anomaly Benchmark (NAB, `github.com/numenta/NAB`) and Open-Meteo Historical Weather API (`archive-api.open-meteo.com`). **AXIORETH LTD has no institutional partnership or endorsement from Numenta or Open-Meteo.** Zero proprietary AXIORETH PFX core internals are disclosed.

## Verified Empirical Results (1,000 Bootstrap Resamples, 95% CIs)

### Track 3: Unified 11-Industry Cross-Domain Transfer (Mean across all 11 Industries)
| Detector | Mean PR-AUC | Mean ROC-AUC | Mean F1 | Mean ACI Coverage ($\alpha=0.05$) | Mean CPU Energy (J/1M) |
|---|---:|---:|---:|---:|---:|
| **AxiorethUniversalEngine** | **0.8723** | **0.9700** | **0.8011** | **0.968** | **9.0** *(24.3× lower than IF)* |
| LocalOutlierFactor | 0.7844 | 0.9523 | 0.7300 | 0.966 | 124.1 |
| PCA-Reconstruction | 0.7652 | 0.9263 | 0.7088 | 0.957 | 6.3 |
| IsolationForest | 0.4430 | 0.8853 | 0.4758 | 0.951 | 218.3 |

### Track 1: 7 Real Public Numenta NAB Streams (51,852 Real Observations)
| Detector | Mean ROC-AUC | Mean F1 | Mean PR-AUC | Mean CPU Energy (J/1M) |
|---|---:|---:|---:|---:|
| **AxiorethUniversalEngine** | **0.6565** | **0.2368** | 0.1464 | **6.4** *(18.9× lower than IF)* |
| LocalOutlierFactor | 0.6385 | 0.2365 | **0.1596** | 69.9 |
| IsolationForest | 0.6364 | 0.2066 | 0.1173 | 121.2 |
| OneClassSVM | 0.6327 | 0.2182 | 0.1411 | 33.4 |
| RollingZScore | 0.6119 | 0.1890 | 0.1239 | 0.6 |
| PCA-Reconstruction | 0.5469 | 0.1496 | 0.0872 | 2.3 |

### Track 2: Real Open-Meteo European Grid Extreme Weather (2024, Honest Nuanced Finding)
On non-convex multimodal seasonal weather, nonlinear kernel/density baselines (`OneClassSVM` PR-AUC **0.6354**, `LocalOutlierFactor` **0.5770**) outperform linear-whitened scoring (`AxiorethUniversalEngine` **0.3825 [0.3062, 0.4674]**, ACI coverage **0.942** vs `IsolationForest` **0.3810** at **50.8× lower energy**, **7.86 J/1M** vs **399.14 J/1M**).

![Cross-Benchmark CPU Energy Efficiency](figures/fig5_energy_pareto_master.png)

## Quick Start & Verification
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m axioreth_universal_bench.runner
PYTHONPATH=src pytest -v
```

## Citation
```bibtex
@software{razzaq2026_axioreth_universal_bench,
  author       = {Razzaq, Bilal},
  title        = {{AXIORETH Universal 11-Industry \& Multi-Dataset Anomaly Benchmark Suite}},
  year         = 2026,
  publisher    = {AXIORETH LTD},
  version      = {1.0.0},
  url          = {https://github.com/axioreth-ltd/axioreth-universal-anomaly-bench}
}
```
