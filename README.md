# AXIORETH Universal Anomaly & Split-Conformal Triage Benchmark (v1.3.1)

Deterministic single-core CPU anomaly detection and unsupervised split-conformal calibration suite evaluated strictly on **documented, peer-reviewed public datasets** (46 Numenta NAB streams, UCI Robot Execution Failures, and fair UCI Statlog German Credit) across 10 detectors including a trivial 1-feature leakage canary (`SingleFeatureMaxZ`).

- **All 46 Real Numenta NAB Streams (321,206 obs; mean prevalence 0.0558):** `AxiorethUniversalEngine` achieves ROC-AUC **0.6224**, PR-AUC **0.1780**, Cal-F1 **0.1694** at **0.12 µs/obs** (8.33M obs/s)—statistically tying `RegMahalanobis` (PR 0.1812, Holm-Bonferroni p = 0.37) while significantly outperforming `COPOD` (p = 3e-6), `IsolationForest` (p = 0.0042, 66× slower), and `ECOD` (p = 0.0266).
- **UCI Robot Execution Failures (lp1–lp5; 463 traj; natural failure rate 76.2%, held-out test-split prevalence 89.5%):** `AxiorethUniversalEngine` reaches PR **0.9982 ± 0.0018**, ROC **0.9859 ± 0.0144**, Normal Coverage **0.969**, at **0.40 µs/traj** (2× faster than `RegMahalanobis`, 52× faster than `IsolationForest`).
- **UCI Statlog German Credit (1,000 rec; natural bad-credit rate 30.0%, held-out test-split prevalence 60.0%; protected attributes excluded):** Comparative boundary where `RegMahalanobis` (PR 0.7343) and `LocalOutlierFactor` (PR 0.7271) lead `AxiorethUniversalEngine` (PR 0.7071, Normal Cov 0.957, 0.40 µs/rec).
- **Removed Datasets:** UCI Audit Data (`Risk == (Audit_Risk > 1.0)` 100% deterministic formula) and Kaggle `insurance_claims.csv` (unverified provenance) were both excluded so only documented public benchmarks remain.

Licensed under MIT — AXIORETH LTD (UK Company No. 17652441).
