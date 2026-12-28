"""Unified Self-Calibrating CPU-Only Cross-Domain Anomaly Engine (v2: Whitened L2+Linf + Multi-Scale Causal Energy) + Baselines."""
from __future__ import annotations
import bisect
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


class AxiorethUniversalEngine:
    """
    MIT Open-Source Unified Cross-Domain CPU-Only Reference Engine (v2, zero proprietary PFX internals).
    Operates across arbitrary 1D streams and multivariate telemetry with ZERO per-domain tuning:
      1. RobustScaler + light Ledoit-Wolf-style shrinkage whitening: u = Sigma_lambda^{-1/2} (z - mu).
      2. Joint Isotropic Tail Fusion: combines whitened L2 Mahalanobis energy (coupled correlation breaks)
         with whitened top-k / L_inf excess (sparse single-channel spikes) and raw Robust-MAD tail.
      3. Training-calibrated component standardisation (each sub-score normalised by its own training
         median/MAD) + gentle causal EWMA persistence blend for sustained real-world stream anomalies.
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

    @staticmethod
    def _as_2d(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, None] if arr.ndim == 1 else arr

    def _raw_components(self, X2: np.ndarray) -> np.ndarray:
        assert self.med_ is not None and self.mad_ is not None and self.mu_ is not None
        Z = np.clip(0.6745 * (X2 - self.med_) / self.mad_, -15.0, 15.0)
        Zc = Z - self.mu_
        d = X2.shape[1]

        # Component 1: Raw robust top-k tail
        abs_z = np.abs(Zc)
        k = max(1, int(round(d * 0.25)))
        c_raw = np.mean(np.sort(abs_z, axis=1)[:, -k:], axis=1)

        if self.W_white_ is not None:
            U = Zc @ self.W_white_  # Isotropic whitened coordinates
            # Component 2: Whitened L2 Mahalanobis norm (exact correlation-break detector)
            c_maha = np.sqrt(np.mean(U ** 2, axis=1))
            # Component 3: Whitened L_inf / top-k coordinate spike (sparse orthogonal fault detector)
            abs_u = np.abs(U)
            c_linf = np.mean(np.sort(abs_u, axis=1)[:, -k:], axis=1)
        else:
            c_maha = c_raw
            c_linf = c_raw

        return np.column_stack([c_maha, c_linf, c_raw])

    def fit(self, X: np.ndarray) -> "AxiorethUniversalEngine":
        X2 = self._as_2d(X)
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

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.comp_med_ is not None and self.comp_mad_ is not None
        X2 = self._as_2d(X)
        comps = self._raw_components(X2)
        zn = 0.6745 * (comps - self.comp_med_) / self.comp_mad_
        # Fused instantaneous isotropic anomaly score
        inst = 0.55 * zn[:, 0] + 0.30 * zn[:, 1] + 0.15 * zn[:, 2]
        if len(inst) < 16:
            return inst
        # Gentle causal persistence blend (helps sustained stream anomalies without blurring sharp spikes)
        ema = np.empty_like(inst)
        ema[0] = inst[0]
        a = self.persist_alpha
        for i in range(1, len(inst)):
            ema[i] = a * inst[i] + (1.0 - a) * ema[i - 1]
        return 0.70 * inst + 0.30 * ema


class UniversalBaseline:
    """Standard baselines over the exact same feature representation."""

    def __init__(self, name: str, seed: int = 42):
        self.name = name
        self.scaler = RobustScaler()
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        if name == "IsolationForest":
            self.est = IsolationForest(n_estimators=150, random_state=seed, n_jobs=1)
        elif name == "LocalOutlierFactor":
            self.est = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1)
        elif name == "OneClassSVM":
            self.est = OneClassSVM(kernel="rbf", nu=0.05)
        elif name == "PCA-Reconstruction":
            self.est = PCA(n_components=0.90, svd_solver="full")
        elif name == "RollingZScore":
            self.est = None
        else:
            raise ValueError(f"Unknown baseline: {name}")

    @staticmethod
    def _as_2d(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, None] if arr.ndim == 1 else arr

    def fit(self, X: np.ndarray) -> "UniversalBaseline":
        X2 = self._as_2d(X)
        if self.name == "RollingZScore":
            self.mu_ = np.mean(X2, axis=0)
            self.sd_ = np.std(X2, axis=0) + 1e-6
            return self
        Z = np.clip(self.scaler.fit_transform(X2), -10.0, 10.0)
        if self.name == "PCA-Reconstruction" and Z.shape[1] == 1:
            self.mu_ = np.mean(Z, axis=0)
            self.sd_ = np.std(Z, axis=0) + 1e-6
            return self
        if self.name == "OneClassSVM" and Z.shape[0] > 3000:
            rng = np.random.default_rng(42)
            idx = rng.choice(Z.shape[0], size=3000, replace=False)
            self.est.fit(Z[idx])
        else:
            self.est.fit(Z)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X2 = self._as_2d(X)
        if self.name == "RollingZScore":
            return np.mean(np.abs((X2 - self.mu_) / self.sd_), axis=1)
        Z = np.clip(self.scaler.transform(X2), -10.0, 10.0)
        if self.name == "PCA-Reconstruction":
            if Z.shape[1] == 1:
                return np.abs((Z[:, 0] - self.mu_[0]) / self.sd_[0])
            recon = self.est.inverse_transform(self.est.transform(Z))
            return np.mean((Z - recon) ** 2, axis=1)
        return -self.est.score_samples(Z)


def evaluate_aci(cal_scores: np.ndarray, test_scores: np.ndarray, y_true: np.ndarray, alpha: float = 0.05, gamma: float = 0.03) -> dict:
    """Fast O(N log W) online Adaptive Conformal Inference (ACI) coverage verification."""
    max_buf = 250
    init_vals = [float(v) for v in cal_scores[-max_buf:]]
    fifo = list(init_vals)
    sorted_buf = sorted(init_vals)
    alpha_t = alpha
    preds = np.zeros(len(test_scores), dtype=int)
    for t, s in enumerate(test_scores):
        sf = float(s)
        n = len(sorted_buf)
        idx = min(n - 1, max(0, int(np.ceil((n + 1) * (1.0 - alpha_t))) - 1))
        flagged = 1 if sf >= sorted_buf[idx] else 0
        preds[t] = flagged
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - flagged), 0.002, 0.35))
        if flagged == 0:
            fifo.append(sf)
            bisect.insort(sorted_buf, sf)
            if len(fifo) > max_buf:
                old = fifo.pop(0)
                pos = bisect.bisect_left(sorted_buf, old)
                if pos < len(sorted_buf):
                    sorted_buf.pop(pos)
    norm_m = y_true == 0
    anom_m = y_true == 1
    cov = float(1.0 - np.mean(preds[norm_m])) if np.any(norm_m) else 1.0
    tpr = float(np.mean(preds[anom_m])) if np.any(anom_m) else 0.0
    return {
        "target_coverage": round(1.0 - alpha, 4),
        "aci_normal_coverage": round(cov, 4),
        "aci_anomaly_recall": round(tpr, 4),
    }
