# AXIORETH Universal Anomaly & Split-Conformal Triage Benchmark (v1.3.0)

Deterministic single-core CPU anomaly detection and unsupervised split-conformal calibration suite evaluated across **4 public real-world/domain tracks** (10 detectors including a trivial 1-feature leakage-canary baseline `SingleFeatureMaxZ`), with zero test-label threshold tuning and Holm-Bonferroni corrected two-sided Wilcoxon signed-rank tests.

## Methodological Integrity Note (v1.3.0)
- **Removed Track:** UCI Audit Data (`audit_risk.csv`, Hooda et al., 2018) was removed from headline and independent-label evidence in v1.3.0 after verification showed `Risk == (Audit_Risk > 1.0)` holds for **100.0% (776/776)** of rows where `Audit_Risk` is a deterministic formula over the raw discrepancy inputs (single-feature `TOTAL` ROC-AUC = 0.8816; `TOTAL + Money_Value` = 0.9325).
- **Replacement Track:** Public **Auto Insurance Claims Fraud** (1,000 claims, 247 independently labelled frauds, 38 non-protected numeric + one-hot incident features; protected/ID fields excluded) plus an unsupervised **`SingleFeatureMaxZ`** leakage-canary baseline across every track.

## Headline Results (v1.3.0, Merkle `ce50103e73bc30d3`)
1. **All 46 Real Public NAB Streams (321,206 obs; chance PR-AUC = 0.0558):**
   - `AxiorethUniversalEngine`: ROC-AUC **0.6224**, PR-AUC **0.1780**, Cal-F1 **0.1694**, batched single-core CPU latency **0.12 µs/obs** (8.33M obs/s).
   - `AxiorethAdaptiveCascade`: ROC-AUC **0.6235**, PR-AUC **0.1734**, Cal-F1 **0.1633**, latency **1.37 µs/obs**.
   - **Plain statistical comparison:** Both AXIORETH variants **statistically tie `RegMahalanobis`** (ROC 0.6202, PR 0.1812; Holm-Bonferroni adjusted p = 1.00 on ROC, p = 0.37 on PR) and `SingleFeatureMaxZ` (ROC 0.6190, PR 0.1788) on univariate causal NAB features, while significantly outperforming `COPOD` (PR 0.1246, p = 3e-6), `IsolationForest` (PR 0.1481, p = 0.0042, 66x slower at 7.92 µs/obs), `ECOD` (PR 0.1502, p = 0.0266), and `PCA-Reconstruction` (ROC 0.5888, p = 0.0306).
2. **Public Auto Insurance Claims Fraud (1,000 claims, 5 splits; chance PR-AUC = 0.5489):**
   - `SingleFeatureMaxZ` canary: PR **0.5896 ± 0.0059**, ROC **0.5436 ± 0.0167** (confirms no formula leakage).
   - `AxiorethUniversalEngine`: PR **0.6152 ± 0.0174**, ROC **0.5795 ± 0.0162**, Normal Coverage **0.942**, latency **0.82 µs/claim** (outperforms `SingleFeatureMaxZ`, `COPOD` 0.5788, `OneClassSVM` 0.5774, `ECOD` 0.5433; trails `PCA-Reconstruction` 0.6914, `RegMahalanobis` 0.6467, and `IsolationForest` 0.6426).
3. **Real Public UCI Robot Execution Failures (lp1–lp5, 463 trajectories, 5 splits; chance PR-AUC = 0.8954):**
   - `AxiorethUniversalEngine`: PR **0.9982 ± 0.0018**, ROC **0.9859 ± 0.0144**, Cal-F1 **0.9066**, Normal Coverage **0.969**, latency **0.40 µs/traj** (2x faster than `RegMahalanobis` 0.83 µs and 52x faster than `IsolationForest` 20.78 µs; well above `SingleFeatureMaxZ` ROC 0.9324).
4. **Real Public UCI Statlog German Credit (1,000 records, protected attributes excluded, 5 splits; chance PR-AUC = 0.6000):**
   - Honest limitation: `RegMahalanobis` (PR 0.7343) and `LocalOutlierFactor` (PR 0.7271) lead; `AxiorethUniversalEngine` scores PR **0.7071 ± 0.0176**, ROC **0.6093 ± 0.0153**, Normal Coverage **0.957**, latency **0.40 µs/rec**.

Licensed under MIT — AXIORETH LTD (UK Company No. 17652441).
