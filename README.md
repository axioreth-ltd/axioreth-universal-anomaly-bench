# AXIORETH Universal Anomaly Benchmark (v1.1.0)

Deterministic, CPU-only anomaly detection benchmark evaluating **`AxiorethAdaptiveCascade`** (Compute-Adaptive Two-Stage Conformal Cascade) and **`AxiorethUniversalEngine`** (Stage-1 robust whitened gate) against **7 strong open-source baselines** (`ECOD`, `COPOD`, `RegMahalanobis`, `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`, `PCA-Reconstruction`) across **3 real third-party public datasets with independent labels (322,669 real observations total)**, with strictly unsupervised calibration-split thresholding (zero test-label F1 sweeping) and SHA-256 Merkle reproducibility manifests.

## Key Verified Results (Frozen Hyperparameters, Unsupervised Calibration-Split Thresholding)

### Track 1 — All 46 Real Numenta NAB Streams (321,206 real observations; zero cherry-picking)
Evaluated across all 46 real NAB streams that contain post-warmup anomalies (out of 47 real NAB streams; 1 stream has zero anomalies after the 20% warmup split). Two-sided Wilcoxon signed-rank $p$-values compare each detector's 46-stream ROC-AUC against `AxiorethAdaptiveCascade`.

| Detector | Mean ROC-AUC | Wilcoxon $p$ vs Cascade | Mean PR-AUC | Unsup. Cal-F1 ($\alpha=0.05$) | Median Latency (µs/obs) | Est. CPU Energy (J/1M @ 15W TDP) |
|---|---:|---:|---:|---:|---:|---:|
| **AxiorethAdaptiveCascade** | **0.6492** | ref | 0.1925 | 0.1812 | 1.60 µs (625K/s) | 24.9 J |
| **AxiorethUniversalEngine** (Stage-1) | 0.6445 | 0.2380 | **0.1984** | **0.1975** | 0.41 µs (2.44M/s) | 6.6 J |
| RegMahalanobis | 0.6314 | 0.0004 | 0.1882 | 0.1506 | **0.10 µs** (9.7M/s) | 1.7 J |
| IsolationForest | 0.6279 | 0.0028 | 0.1536 | 0.1570 | 8.04 µs (124K/s) | 132.7 J |
| ECOD | 0.6195 | 0.0027 | 0.1532 | 0.1731 | 0.28 µs (3.6M/s) | 4.8 J |
| LocalOutlierFactor | 0.6161 | 0.0002 | 0.1676 | 0.1575 | 3.73 µs (268K/s) | 61.7 J |
| OneClassSVM | 0.6094 | 0.0004 | 0.1819 | 0.1636 | 0.91 µs (1.1M/s) | 15.0 J |
| PCA-Reconstruction | 0.6025 | 0.0001 | 0.1686 | 0.1567 | 0.11 µs (9.0M/s) | 1.8 J |
| COPOD | 0.6013 | 0.0002 | 0.1286 | 0.1631 | 0.28 µs (3.6M/s) | 4.8 J |

*Honest latency note:* `RegMahalanobis` (0.10 µs) and `PCA-Reconstruction` (0.11 µs) have lower raw per-observation latency than `AxiorethUniversalEngine` (0.41 µs) and `AxiorethAdaptiveCascade` (1.60 µs), while both Axioreth engines achieve statistically significantly higher ROC-AUC ($p \le 0.0028$) and PR-AUC across all 46 streams. CPU energy values are estimates derived from `time.process_time() × 15W` assumed single-core TDP; measured latency and throughput are the primary compute metrics.

### Track 2 — Real UCI Robot Execution Failures (`lp1`–`lp5`, 463 real trajectories, independent human labels)
- **`AxiorethUniversalEngine`**: PR-AUC **0.9982 [0.9968, 0.9993]**, ROC-AUC **0.9842**, Unsup. Cal-F1 **0.9138**, Normal Coverage **1.000**, **0.58 µs/trajectory** (fastest of all 9 detectors).
- **Honest comparison & failure-mode note:** On this 18-feature trajectory dataset, `OneClassSVM` (PR 0.9997, Cal-F1 0.9879, 1.23 µs) and `RegMahalanobis` (PR 0.9996, Cal-F1 0.9894, 1.60 µs) achieve higher point accuracy. Because 89.5% of the test split consists of failure trajectories, `AxiorethAdaptiveCascade` routes 86.6% of trajectories to Stage 2 (223.4 µs/traj), confirming that cascade routing is beneficial only under low-to-moderate anomaly prevalence.

### Track 3 — Real UCI Statlog German Credit (1,000 real bank records, independent labels)
- **`AxiorethUniversalEngine`**: **#1 ROC-AUC (0.6277)**, **#1 Unsup. Cal-F1 (0.2486)**, PR-AUC **0.6649 [0.6106, 0.7261]** (within 0.0016 of `COPOD` 0.6665), Normal Coverage **0.931**, **0.63 µs/record** (tied with PCA for fastest).

## Reproduce
```bash
pip install -e .
python -m axioreth_universal_bench.runner
pytest -q
```
Licensed under MIT (AXIORETH LTD, UK Company No. 17652441).
