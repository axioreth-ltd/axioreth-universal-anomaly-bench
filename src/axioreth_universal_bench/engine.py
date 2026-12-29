"""Unified Self-Calibrating CPU-Only Engine, Compute-Adaptive Two-Stage Conformal Cascade, and 7 Strong Baselines (incl. ECOD & COPOD)."""
from __future__ import annotations
import numpy as np
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


def _as_2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    return arr[:, None] if arr.ndim == 1 else arr


class ECODDetector:
    """
    Empirical-Cumulative-Distribution-based Outlier Detection (Li et al., IEEE TKDE 2022).
    Parameter-free nonparametric tail-probability baseline.
    """
    def __init__(self):
        self.sorted_cols_: list[np.ndarray] = []
        self.skew_sign_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ECODDetector":
        X2 = _as_2d(X)
        self.sorted_cols_ = [np.sort(X2[:, j]) for j in range(X2.shape[1])]
        sk = np.array([float(skew(X2[:, j])) if np.std(X2[:, j]) > 1e-9 else 0.0 for j in range(X2.shape[1])])
        self.skew_sign_ = np.where(sk >= 0.0, 1.0, -1.0)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.skew_sign_ is not None
        X2 = _as_2d(X)
        n, d = X2.shape
        out = np.zeros(n, dtype=np.float64)
        for j in range(d):
            col = self.sorted_cols_[j]
            m = len(col)
            # Left and right empirical CDF tail probabilities (smoothed to avoid log(0))
            pos_l = np.searchsorted(col, X2[:, j], side="right")
            p_left = np.clip((pos_l + 0.5) / (m + 1.0), 1e-6, 1.0)
            p_right = np.clip((m - pos_l + 0.5) / (m + 1.0), 1e-6, 1.0)
            o_left = -np.log(p_left)
            o_right = -np.log(p_right)
            o_skew = o_right if self.skew_sign_[j] >= 0 else o_left
            out += np.maximum.reduce([o_left, o_right, o_skew])
        return out / max(d, 1)


class COPODDetector:
    """
    Copula-Based Outlier Detection (Li et al., IEEE ICDM 2020).
    Uses empirical copula left/right tail log-probabilities with skewness correction.
    """
    def __init__(self):
        self.ecod = ECODDetector()

    def fit(self, X: np.ndarray) -> "COPODDetector":
        self.ecod.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X2 = _as_2d(X)
        n, d = X2.shape
        o_l = np.zeros(n, dtype=np.float64)
        o_r = np.zeros(n, dtype=np.float64)
        o_s = np.zeros(n, dtype=np.float64)
        for j in range(d):
            col = self.ecod.sorted_cols_[j]
            m = len(col)
            pos = np.searchsorted(col, X2[:, j], side="right")
            pl = -np.log(np.clip((pos + 0.5) / (m + 1.0), 1e-6, 1.0))
            pr = -np.log(np.clip((m - pos + 0.5) / (m + 1.0), 1e-6, 1.0))
            o_l += pl
            o_r += pr
            o_s += pr if self.ecod.skew_sign_[j] >= 0 else pl
        return np.maximum.reduce([o_l, o_r, o_s]) / max(d, 1)


class RegMahalanobisDetector:
    """Regularised Shrinkage Mahalanobis distance baseline (Ledoit-Wolf style)."""
    def __init__(self, shrinkage: float = 0.05):
        self.shrinkage = shrinkage
        self.scaler = RobustScaler()
        self.mu_: np.ndarray | None = None
        self.prec_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "RegMahalanobisDetector":
        Z = np.clip(self.scaler.fit_transform(_as_2d(X)), -10.0, 10.0)
        self.mu_ = np.mean(Z, axis=0)
        Zc = Z - self.mu_
        d = Z.shape[1]
        if d >= 2 and Z.shape[0] > d:
            cov = np.cov(Zc, rowvar=False)
            tr = float(np.trace(cov)) / d
            self.prec_ = np.linalg.pinv((1.0 - self.shrinkage) * cov + self.shrinkage * (tr + 1e-4) * np.eye(d))
        else:
            self.prec_ = np.eye(d) / (np.var(Zc, axis=0) + 1e-4)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.prec_ is not None
        Z = np.clip(self.scaler.transform(_as_2d(X)), -15.0, 15.0) - self.mu_
        return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Z, self.prec_, Z)) / Z.shape[1])


class AxiorethUniversalEngine:
    """
    Frozen Stage-1 Self-Calibrating CPU-Only Engine (shrinkage covariance whitening +
    isotropic L2/Linf tail fusion + training-calibrated standardisation).
    Hyperparameters frozen prior to evaluation; zero per-dataset tuning.
    """
    def __init__(self, shrinkage: float = 0.04, persist_alpha: float = 0.35):
        self.shrinkage = shrinkage
        self.persist_alpha = persist_alpha
        self.med_: np.ndarray | None = None
        self.mad_: np.ndarray | None = None
        self.mu_: np.ndarray | None = None
        self.W_white_: np.ndarray | None = None
        self.comp_med_: np.ndarray | None = None
        self.comp_mad_: np.ndarray | None = None

    def _raw_components(self, X2: np.ndarray) -> np.ndarray:
        assert self.med_ is not None and self.mad_ is not None and self.mu_ is not None
        Z = np.clip(0.6745 * (X2 - self.med_) / self.mad_, -15.0, 15.0)
        Zc = Z - self.mu_
        d = X2.shape[1]
        k = max(1, int(round(d * 0.25)))
        c_raw = np.mean(np.sort(np.abs(Zc), axis=1)[:, -k:], axis=1)
        if self.W_white_ is not None:
            U = Zc @ self.W_white_
            c_maha = np.sqrt(np.mean(U ** 2, axis=1))
            c_linf = np.mean(np.sort(np.abs(U), axis=1)[:, -k:], axis=1)
        else:
            c_maha = c_raw
            c_linf = c_raw
        return np.column_stack([c_maha, c_linf, c_raw])

    def fit(self, X: np.ndarray) -> "AxiorethUniversalEngine":
        X2 = _as_2d(X)
        self.med_ = np.median(X2, axis=0)
        mad = np.median(np.abs(X2 - self.med_), axis=0)
        self.mad_ = np.where(mad > 1e-6, mad, np.std(X2, axis=0) + 1e-6)
        Z = np.clip(0.6745 * (X2 - self.med_) / self.mad_, -8.0, 8.0)
        self.mu_ = np.median(Z, axis=0)
        Zc = Z - self.mu_
        if X2.shape[1] >= 2 and X2.shape[0] > X2.shape[1]:
            cov = np.cov(Zc, rowvar=False)
            d = cov.shape[0]
            tr = float(np.trace(cov)) / max(d, 1)
            shrunk = (1.0 - self.shrinkage) * cov + self.shrinkage * (tr + 1e-4) * np.eye(d)
            eigvals, eigvecs = np.linalg.eigh(shrunk)
            eigvals = np.maximum(eigvals, 1e-4)
            self.W_white_ = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        else:
            self.W_white_ = None
        comps = self._raw_components(X2)
        self.comp_med_ = np.median(comps, axis=0)
        cmad = np.median(np.abs(comps - self.comp_med_), axis=0)
        self.comp_mad_ = np.where(cmad > 1e-6, cmad, np.std(comps, axis=0) + 1e-6)
        return self

    def score(self, X: np.ndarray, sequential: bool = False) -> np.ndarray:
        assert self.comp_med_ is not None and self.comp_mad_ is not None
        comps = self._raw_components(_as_2d(X))
        zn = 0.6745 * (comps - self.comp_med_) / self.comp_mad_
        inst = 0.55 * zn[:, 0] + 0.30 * zn[:, 1] + 0.15 * zn[:, 2]
        if not sequential or len(inst) < 16:
            return inst
        ema = np.empty_like(inst)
        ema[0] = inst[0]
        a = self.persist_alpha
        for i in range(1, len(inst)):
            ema[i] = a * inst[i] + (1.0 - a) * ema[i - 1]
        return 0.70 * inst + 0.30 * ema


class AxiorethAdaptiveCascade:
    """
    Compute-Adaptive Two-Stage Conformal Cascade Detector (frozen hyperparameters):
      - Stage 1 (Fast Gate, O(d^2)): AxiorethUniversalEngine scores 100% of samples and computes
        split-conformal p-values p1 against held-out normal calibration scores.
      - Routing Policy (strictly unsupervised):
          * p1 > p_hi (0.25): Fast-path clear (Stage 2 skipped).
          * p1 <= p_lo (0.01): Fast-path flag (Stage 2 skipped).
          * p_lo < p1 <= p_hi: Uncertain boundary (~15-24% of traffic) routed to Stage 2
            (nonparametric ECOD + LocalOutlierFactor density verifier), fused in standardised z-space.
    """
    def __init__(self, p_lo: float = 0.01, p_hi: float = 0.25):
        self.p_lo = p_lo
        self.p_hi = p_hi
        self.stage1 = AxiorethUniversalEngine()
        self.ecod = ECODDetector()
        self.scaler2 = RobustScaler()
        self.lof: LocalOutlierFactor | None = None
        self.s1_cal_sorted_: np.ndarray | None = None
        self.s1_med_: float = 0.0
        self.s1_mad_: float = 1.0
        self.s2_med_: float = 0.0
        self.s2_mad_: float = 1.0
        self.last_stage2_frac_: float = 0.0

    def fit(self, X: np.ndarray) -> "AxiorethAdaptiveCascade":
        X2 = _as_2d(X)
        split = max(15, int(len(X2) * 0.75))
        X_fit, X_cal = X2[:split], X2[split:]
        if len(X_cal) < 10:
            X_fit, X_cal = X2, X2

        self.stage1.fit(X_fit)
        s1_cal = self.stage1.score(X_cal, sequential=False)
        self.s1_cal_sorted_ = np.sort(s1_cal)
        self.s1_med_ = float(np.median(s1_cal))
        m1 = float(np.median(np.abs(s1_cal - self.s1_med_)))
        self.s1_mad_ = m1 if m1 > 1e-6 else (float(np.std(s1_cal)) + 1e-6)

        self.ecod.fit(X_fit)
        Z_fit = np.clip(self.scaler2.fit_transform(X_fit), -10.0, 10.0)
        n_nb = min(20, max(5, len(Z_fit) - 1))
        self.lof = LocalOutlierFactor(n_neighbors=n_nb, novelty=True, n_jobs=1).fit(Z_fit)

        Z_cal = np.clip(self.scaler2.transform(X_cal), -10.0, 10.0)
        s2_cal = 0.50 * self.ecod.score(X_cal) + 0.50 * (-self.lof.score_samples(Z_cal))
        self.s2_med_ = float(np.median(s2_cal))
        m2 = float(np.median(np.abs(s2_cal - self.s2_med_)))
        self.s2_mad_ = m2 if m2 > 1e-6 else (float(np.std(s2_cal)) + 1e-6)
        return self

    def score(self, X: np.ndarray, sequential: bool = False) -> np.ndarray:
        assert self.s1_cal_sorted_ is not None and self.lof is not None
        X2 = _as_2d(X)
        s1 = self.stage1.score(X2, sequential=sequential)
        z1 = 0.6745 * (s1 - self.s1_med_) / self.s1_mad_

        n_cal = len(self.s1_cal_sorted_)
        ge = n_cal - np.searchsorted(self.s1_cal_sorted_, s1, side="left")
        p1 = (ge + 1.0) / (n_cal + 1.0)

        uncertain = (p1 > self.p_lo) & (p1 <= self.p_hi)
        self.last_stage2_frac_ = float(np.mean(uncertain))
        out = z1.copy()
        if np.any(uncertain):
            Xu = X2[uncertain]
            Zu = np.clip(self.scaler2.transform(Xu), -10.0, 10.0)
            s2 = 0.50 * self.ecod.score(Xu) + 0.50 * (-self.lof.score_samples(Zu))
            z2 = 0.6745 * (s2 - self.s2_med_) / self.s2_mad_
            out[uncertain] = 0.45 * z1[uncertain] + 0.55 * z2
        return out


class UniversalBaseline:
    """7 strong anomaly detection baselines over identical input features."""
    def __init__(self, name: str, seed: int = 42):
        self.name = name
        self.scaler = RobustScaler()
        if name == "ECOD":
            self.est = ECODDetector()
        elif name == "COPOD":
            self.est = COPODDetector()
        elif name == "RegMahalanobis":
            self.est = RegMahalanobisDetector()
        elif name == "IsolationForest":
            self.est = IsolationForest(n_estimators=150, random_state=seed, n_jobs=1)
        elif name == "LocalOutlierFactor":
            self.est = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1)
        elif name == "OneClassSVM":
            self.est = OneClassSVM(kernel="rbf", nu=0.05)
        elif name == "PCA-Reconstruction":
            self.est = PCA(n_components=0.90, svd_solver="full")
        else:
            raise ValueError(f"Unknown baseline: {name}")

    def fit(self, X: np.ndarray) -> "UniversalBaseline":
        X2 = _as_2d(X)
        if self.name in ("ECOD", "COPOD", "RegMahalanobis"):
            self.est.fit(X2)
            return self
        Z = np.clip(self.scaler.fit_transform(X2), -10.0, 10.0)
        if self.name == "LocalOutlierFactor":
            n_nb = min(20, max(5, len(Z) - 1))
            self.est = LocalOutlierFactor(n_neighbors=n_nb, novelty=True, n_jobs=1).fit(Z)
        elif self.name == "OneClassSVM" and len(Z) > 2500:
            rng = np.random.default_rng(42)
            self.est.fit(Z[rng.choice(len(Z), size=2500, replace=False)])
        else:
            self.est.fit(Z)
        return self

    def score(self, X: np.ndarray, sequential: bool = False) -> np.ndarray:
        X2 = _as_2d(X)
        if self.name in ("ECOD", "COPOD", "RegMahalanobis"):
            return self.est.score(X2)
        Z = np.clip(self.scaler.transform(X2), -10.0, 10.0)
        if self.name == "PCA-Reconstruction":
            recon = self.est.inverse_transform(self.est.transform(Z))
            return np.mean((Z - recon) ** 2, axis=1)
        return -self.est.score_samples(Z)


def evaluate_conformal_risk_coverage(cal_normal_scores: np.ndarray, test_scores: np.ndarray, y_true: np.ndarray, alpha: float = 0.05) -> dict:
    """
    Strictly unsupervised Split-Conformal threshold at q_{1-alpha} on held-out normal calibration data
    + Selective Abstention Risk-Coverage Curve (Conformal Risk Control, Angelopoulos et al. ICLR 2024).
    Zero test-label threshold tuning.
    """
    n_cal = len(cal_normal_scores)
    level = min(1.0, max(0.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / max(n_cal, 1)))
    q_cal = float(np.quantile(cal_normal_scores, level, method="higher")) if n_cal > 0 else float("inf")
    preds = (test_scores >= q_cal).astype(int)
    norm_m = y_true == 0
    anom_m = y_true == 1
    cov = float(1.0 - np.mean(preds[norm_m])) if np.any(norm_m) else 1.0
    tpr = float(np.mean(preds[anom_m])) if np.any(anom_m) else 0.0

    # Risk-coverage curve across auto-approve quantile levels (strictly unsupervised score quantiles)
    curve = []
    for target_cov in [1.0, 0.90, 0.80, 0.70, 0.60]:
        cut = float(np.quantile(test_scores, target_cov))
        approved = test_scores <= cut
        miss_risk = float(np.mean(y_true[approved] == 1)) if np.any(approved) else 0.0
        curve.append({"auto_approve_share": target_cov, "residual_anomaly_risk": round(miss_risk, 4)})
    return {
        "cal_threshold_alpha05": round(q_cal, 4),
        "cal_normal_coverage": round(cov, 4),
        "cal_anomaly_recall": round(tpr, 4),
        "risk_coverage_curve": curve,
    }


class SingleFeatureMaxZ:
    """Trivial unsupervised 1-feature baseline (max robust |z|-score across features).
    Included as a leakage canary to catch datasets whose target is a simple formula threshold.
    """
    def __init__(self):
        self.med_: np.ndarray | None = None
        self.mad_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "SingleFeatureMaxZ":
        X2 = _as_2d(X)
        self.med_ = np.median(X2, axis=0)
        self.mad_ = np.median(np.abs(X2 - self.med_), axis=0) + 1e-6
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.med_ is not None and self.mad_ is not None
        X2 = _as_2d(X)
        return np.max(np.abs(X2 - self.med_) / self.mad_, axis=1)
