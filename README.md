# AXIORETH Universal Anomaly Benchmark (v1.2.0)

Deterministic, single-core CPU anomaly detection benchmark evaluating **`AxiorethUniversalEngine`** (robust whitened residual detector) and **`AxiorethAdaptiveCascade`** (compute-adaptive two-stage conformal cascade) against **7 open-source baselines** (`RegMahalanobis`, `IsolationForest`, `ECOD`, `COPOD`, `LocalOutlierFactor`, `OneClassSVM`, `PCA-Reconstruction`) across **4 real third-party public datasets with independent labels (323,445 real observations total)**.

## Evaluation Protocol
- **Zero Test-Label Sweeping:** All F1 scores use strictly unsupervised split-conformal calibration thresholds ($q_{0.95}$ on held-out normal calibration splits).
- **Repeated Stratified Splits:** Tabular and trajectory datasets are evaluated across 5 repeated stratified random splits (seeds `11, 22, 33, 44, 55`), reporting mean ± SD alongside **chance-level PR-AUC** (test positive-class prevalence $\pi$).
- **Holm-Bonferroni Significance:** On all 46 post-warmup Numenta NAB streams, two-sided Wilcoxon signed-rank tests are corrected for family-wise error across all 7 baselines using Holm-Bonferroni adjustment for both ROC-AUC and PR-AUC.
- **Fair Batched CPU Timing:** Primary compute metrics are **5-repeat median batched single-core CPU latency (µs/obs)** and throughput. CPU energy figures are derived estimates (`process_time × 15W` assumed single-core TDP).
- **Fairness (German Credit):** Protected attributes (`personal_status_sex`, `age`, `foreign_worker`) are strictly excluded; positive class is verified as Bad Credit (label 2).
- **Leak-Free Financial Audit (UCI Audit Data):** All derived risk-formula columns (`Score_*`, `Risk_*`, `Inherent_Risk`, `CONTROL_RISK`, `Detection_Risk`, `Audit_Risk`) are excluded; only the 8 raw accounting discrepancy features are used.

## Verified Results Summary (v1.2.0, Merkle `23f5c4ca50e6bcc2`)

### Track 1 — All 46 Real Numenta NAB Streams (321,206 obs; Static Batched; Chance PR-AUC = 0.0558)
| Detector | Mean ROC-AUC | Mean PR-AUC (Chance 0.0558) | Holm $p$ vs Universal (PR) | Holm $p$ vs Cascade (PR) | Unsup. Cal-F1 | Batched Latency (µs/obs) | Est. Energy (@15W TDP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AxiorethUniversalEngine** | 0.6224 | 0.1780 | ref | — | **0.1694** | 0.12 µs (8.3M/s) | 1.9 J/1M |
| **AxiorethAdaptiveCascade** | 0.6235 | 0.1734 | — | ref | 0.1633 | 1.27 µs (787K/s) | 19.6 J/1M |
| RegMahalanobis | 0.6202 | **0.1812** | 0.2485 | 0.1085 | 0.1688 | **0.09 µs** (11.1M/s) | 1.4 J/1M |
| IsolationForest | **0.6243** | 0.1481 | **0.0036** | **0.0011** | 0.1520 | 7.38 µs (136K/s) | 112.9 J/1M |
| ECOD | 0.6123 | 0.1502 | **0.0222** | **0.0146** | 0.1579 | 0.27 µs (3.7M/s) | 4.2 J/1M |
| LocalOutlierFactor | 0.6067 | 0.1649 | 0.1934 | 0.4143 | 0.1651 | 3.52 µs (284K/s) | 54.0 J/1M |
| OneClassSVM | 0.5954 | 0.1749 | 0.2485 | 0.7951 | 0.1569 | 0.98 µs (1.0M/s) | 15.0 J/1M |
| PCA-Reconstruction | 0.5888 | 0.1614 | 0.0649 | 0.3567 | 0.1633 | 0.10 µs (10.0M/s) | 1.6 J/1M |
| COPOD | 0.5986 | 0.1246 | **0.000003** | **0.000008** | 0.1397 | 0.27 µs (3.7M/s) | 4.2 J/1M |

*Comparative Trade-offs:* Under strictly static batched scoring across all 46 NAB streams, both Axioreth engines achieve Holm-Bonferroni statistically significant PR-AUC gains over `IsolationForest`, `ECOD`, and `COPOD`, and significant ROC-AUC gains over `PCA-Reconstruction` ($p_{\text{Holm}}=0.0268$ Universal, $0.0071$ Cascade; plus `COPOD` $p_{\text{Holm}}=0.0297$ Cascade). They are statistically indistinguishable from `RegMahalanobis` (which is slightly faster at 0.09 µs/obs) and `IsolationForest` on ROC-AUC (while running 61× faster than `IsolationForest`).

### Track 2 — Real Public UCI Financial Audit Data (776 government firm audits; 5 splits; Chance PR-AUC = 0.6689)
- **`AxiorethUniversalEngine`**: ROC-AUC **0.9933 ± 0.0028**, PR-AUC **0.9948 ± 0.0029** (vs chance 0.6689), Unsup. Cal-F1 **0.9843**, Normal Coverage **0.960**, Batched Latency **0.22 µs/firm** (4.55M firms/s; fastest of all 9 detectors, 86× faster than IsolationForest's 18.88 µs/firm). `RegMahalanobis` achieves PR-AUC 0.9958 ± 0.0017 (within 1 SD) with lower Cal-F1 (0.9502).

### Track 3 — Real Public UCI Robot Execution Failures (`lp1`–`lp5`, 463 trajectories; 5 splits; Chance PR-AUC = 0.8954)
- **`AxiorethUniversalEngine`**: PR-AUC **0.9982 ± 0.0018** (vs chance 0.8954), ROC-AUC **0.9859 ± 0.0144**, Cal-F1 **0.9066**, Normal Coverage **0.969**, **0.39 µs/traj** (fastest of all 9 detectors). `RegMahalanobis` (0.9986 ± 0.0015) and `OneClassSVM` (0.9986 ± 0.0013, Cal-F1 0.9290) sit within 1 SD with higher point accuracy.

### Track 4 — Real Public UCI Statlog German Credit (1,000 records, protected attributes excluded; 5 splits; Chance PR-AUC = 0.6000)
- **Comparative Limitation:** On this credit-scoring task with protected attributes excluded, `RegMahalanobis` (PR 0.7343 ± 0.0197, ROC 0.6473 ± 0.0145, 0.62 µs), `LOF` (ROC 0.6515 ± 0.0141, 104 µs), and `IsolationForest` (ROC 0.6431 ± 0.0138, 21.1 µs) outperform `AxiorethUniversalEngine` (PR 0.7071 ± 0.0176, ROC 0.6093 ± 0.0153, 0.35 µs) and `AxiorethAdaptiveCascade` (PR 0.7078 ± 0.0261, ROC 0.6247 ± 0.0289).

Licensed under MIT (AXIORETH LTD, UK Company No. 17652441).
