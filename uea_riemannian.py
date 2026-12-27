"""
Riemannian Log-Euclidean SPD Channel-Covariance & Cross-Spectral Coherence
Tangent-Space Feature & MDM Geodesic Geometry Engine (View 2 of BW-UEA-MTSC-PRISM).

Mathematical Foundation (Arsigny et al., 2006; Barachant et al., 2012):
  1. For each multivariate series X_i in R^{D x L}, construct strictly Symmetric
     Positive Definite (SPD) covariance matrices on Sym^+(D) via Ledoit-Wolf shrinkage:
       - Spatial Covariance Sigma_raw(i) on standardized channels
       - Temporal-Velocity Covariance Sigma_diff(i) on first-difference channels
     (When D > max_d = 32, deterministically select top-32 channels by strictly
     train-only mean variance to bound tangent space dimensionality cleanly!)
  2. Exact Matrix Logarithm map onto Euclidean Tangent Space at Identity:
       L_i = log(Sigma_i) = V diag(log(lambda)) V^T
     with isometric half-vectorization vech_iso(L_i) scaling off-diagonals by sqrt(2)
     so ||vech_iso(L_i) - vech_iso(L_j)||_2 == d_LE(Sigma_i, Sigma_j) = ||log(Sigma_i) - log(Sigma_j)||_F!
  3. Multi-Band Cross-Spectral Log-Power & Coherence (Low / Mid / High frequency bands).
  4. Strictly Fold-Inside Riemannian Log-Euclidean Frechet Mean (MDM) Geodesic
     Distances to each class c centroid M_c = mean_{i in tr_fold, y_i=c} log(Sigma_i)!
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Tuple
import numpy as np


def _ledoit_wolf_spd(X_dl: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Compute strictly SPD Ledoit-Wolf shrunk covariance for a single [D, L] series."""
    D, L = X_dl.shape
    Xc = X_dl - np.mean(X_dl, axis=1, keepdims=True)
    S = (Xc @ Xc.T) / float(max(1, L - 1))
    # Analytical Ledoit-Wolf shrinkage intensity toward scaled identity mu * I
    mu = float(np.trace(S)) / float(D)
    delta2 = float(np.sum((S - mu * np.eye(D)) ** 2))
    if delta2 < 1e-12 or L < 3:
        lam = 0.25
    else:
        # Mean squared Frobenius norm of outer products minus S
        norms2 = np.sum(Xc * Xc, axis=0)
        beta2_num = float(np.mean(norms2 * norms2)) - float(np.sum(S * S))
        beta2 = max(0.0, beta2_num / float(L))
        lam = float(np.clip(beta2 / delta2, 0.05, 0.65))
    Sigma = (1.0 - lam) * S + lam * mu * np.eye(D) + eps * np.eye(D)
    return 0.5 * (Sigma + Sigma.T)


def _spd_log_vech(Sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (log_Sigma [D, D], isometric vech [D*(D+1)//2])."""
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, 1e-6)
    log_S = (vecs * np.log(vals)[None, :]) @ vecs.T
    log_S = 0.5 * (log_S + log_S.T)
    D = Sigma.shape[0]
    iu = np.triu_indices(D)
    vec = log_S[iu].copy()
    # Scale strictly upper-triangular entries by sqrt(2) for exact Frobenius isometry
    off = iu[0] != iu[1]
    vec[off] *= np.sqrt(2.0)
    return log_S, vec


def _cross_spectral_features(X_dl: np.ndarray) -> np.ndarray:
    """Multi-band log-power + mean normalized cross-spectral coherence (3 bands)."""
    D, L = X_dl.shape
    F = np.fft.rfft(X_dl, axis=1)  # [D, K]
    K = F.shape[1]
    psd = (F.real * F.real + F.imag * F.imag) / float(max(1, L))
    log_psd = np.log1p(psd)

    b1 = max(1, K // 6)
    b2 = max(b1 + 1, K // 2)
    bands = [(0, b1), (b1, b2), (b2, K)]

    feats = []
    for lo, hi in bands:
        if hi <= lo:
            feats.append(np.zeros(D, dtype=np.float64))
            feats.append(np.zeros(3, dtype=np.float64))
            continue
        bp = np.mean(log_psd[:, lo:hi], axis=1)
        feats.append(bp)
        # Cross-spectral coherence matrix summary (mean/max/std off-diagonal magnitude)
        Fb = F[:, lo:hi]
        cross = Fb @ np.conj(Fb).T  # [D, D]
        diag = np.maximum(np.real(np.diag(cross)), 1e-10)
        denom = np.sqrt(np.outer(diag, diag))
        coh = np.abs(cross) / denom
        if D > 1:
            iu = np.triu_indices(D, k=1)
            off_c = coh[iu]
            feats.append(np.array([float(np.mean(off_c)), float(np.max(off_c)), float(np.std(off_c))], dtype=np.float64))
        else:
            feats.append(np.zeros(3, dtype=np.float64))

    # Temporal-half shift: difference between second-half and first-half log-variance per channel
    half = max(1, L // 2)
    v1 = np.log1p(np.var(X_dl[:, :half], axis=1))
    v2 = np.log1p(np.var(X_dl[:, half:], axis=1))
    feats.append(v2 - v1)
    feats.append(np.mean(X_dl, axis=1))
    return np.concatenate(feats)


def extract_riemannian_base_features(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    max_d: int = 28,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly series-intrinsic Riemannian Log-Euclidean tangent vectors
    (Raw SPD + Diff SPD + Multi-Band Cross-Spectral Coherence) AND raw log-SPD matrices
    for strictly fold-inside MDM geodesic distances.
    Selects top-max_d channels strictly on X_tr variance if D > max_d.
    """
    N_tr, D, L = X_tr.shape
    N_te = X_te.shape[0]

    if D > max_d:
        ch_var = np.mean(np.var(X_tr, axis=2), axis=0)
        sel = np.sort(np.argsort(-ch_var)[:max_d])
        X_tr_u = X_tr[:, sel, :]
        X_te_u = X_te[:, sel, :]
    else:
        X_tr_u = X_tr
        X_te_u = X_te
    Du = X_tr_u.shape[1]

    def _compute_set(X_arr: np.ndarray):
        n = X_arr.shape[0]
        feat_rows = []
        log_mats = np.zeros((n, Du, Du), dtype=np.float64)
        for i in range(n):
            xi = X_arr[i]
            # Per-channel z-norm strictly inside series i (preserving relative scale in separate spec)
            mu = np.mean(xi, axis=1, keepdims=True)
            sd = np.std(xi, axis=1, keepdims=True)
            sd_safe = np.where(sd > 1e-8, sd, 1.0)
            xz = (xi - mu) / sd_safe
            # Raw covariance (with amplitude info!) + standardized correlation SPD + diff SPD
            S_raw = _ledoit_wolf_spd(xi, eps=1e-3)
            log_S_raw, vec_raw = _spd_log_vech(S_raw)
            log_mats[i] = log_S_raw

            S_corr = _ledoit_wolf_spd(xz, eps=1e-3)
            _, vec_corr = _spd_log_vech(S_corr)

            if xi.shape[1] >= 3:
                S_diff = _ledoit_wolf_spd(np.diff(xz, axis=1), eps=1e-3)
                _, vec_diff = _spd_log_vech(S_diff)
            else:
                vec_diff = np.zeros_like(vec_corr)

            spec = _cross_spectral_features(xi)
            feat_rows.append(np.concatenate([vec_raw, vec_corr, vec_diff, spec]))
        return np.vstack(feat_rows), log_mats

    R_tr, logS_tr = _compute_set(X_tr_u)
    R_te, logS_te = _compute_set(X_te_u)
    return (
        np.nan_to_num(R_tr, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(R_te, nan=0.0, posinf=0.0, neginf=0.0),
        logS_tr,
        logS_te,
    )


def compute_fold_mdm_geodesic_dists(
    logS_ref: np.ndarray,
    y_ref: np.ndarray,
    logS_query: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Strictly fold-inside Riemannian Log-Euclidean Frechet Mean (MDM) geodesic distances:
    d_LE(Sigma_q, M_c) = ||log(Sigma_q) - mean_{i in ref, y_i=c} log(Sigma_i)||_F.
    """
    D = logS_ref.shape[1]
    means = np.zeros((n_classes, D, D), dtype=np.float64)
    g_mean = np.mean(logS_ref, axis=0)
    for c in range(n_classes):
        m = y_ref == c
        means[c] = np.mean(logS_ref[m], axis=0) if np.any(m) else g_mean

    Nq = logS_query.shape[0]
    dists = np.zeros((Nq, n_classes), dtype=np.float64)
    for c in range(n_classes):
        diff = logS_query - means[c][None, :, :]
        dists[:, c] = np.sqrt(np.sum(diff * diff, axis=(1, 2)))
    return dists
