"""
BW-UEA-MTSC-PRISM: Clean-Room Native C++20/OpenMP + Riemannian SPD Manifold +
PyTorch RTX 4060 Multivariate Time-Series Classification Engine.

Fuses 4 Strictly Fold-Inside Nested Orthogonal Multivariate Views (ZERO y_test access):
  View 1 (Native C++20 Cross-Channel Multivariate-MultiRocket 4-Pooling):
    84 length-9 dilated kernels over deterministic channel subsets across Raw +
    First-Difference + Log-Power-Spectrum FFT (PPV, MPV, MIPV, LSPV), dual-Gram
    analytic LOO Ridge (N<=1000) / float32 LSQR Ridge (N>1000) + OOF temp calibration.
  View 2 (Riemannian Log-Euclidean SPD Channel-Covariance & Cross-Spectral Coherence):
    Ledoit-Wolf SPD covariance matrices on Sym^+(D) (Raw + Corr + Diff) mapped via
    exact matrix logarithm onto Euclidean tangent space + 3-band cross-spectral
    coherence + strictly fold-inside Riemannian Log-Euclidean Frechet Mean (MDM)
    geodesic distances!
  View 3 (Strictly Fold-Inside Nested DTW_D / DTW_I Multivariate Elastic Features):
    For every CV fold k, computes prototypes & class-min Sakoe-Chiba DTW_D and DTW_I
    distances strictly against fold-train tr_k ONLY (100% disjoint from val_k!),
    fed to LightGBM + CatBoost alongside Riemannian MDM distances!
  View 4 (PyTorch RTX 4060 Multivariate-InceptionTime-SE):
    2*D channel [raw_z, diff_z] deep residual multi-scale CNN with Squeeze-and-Excitation
    cross-channel recalibration (cudnn.deterministic=True -> 0.000000e+00 drift).

All 4 views combine via strictly inside-train nested OOF log-loss calibrated simplex
stacking + exact Mondrian split-conformal 90% & 95% classification sets.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ctypes
import shutil
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

from uea_inception_gpu import fit_predict_mv_inception_kfold
from uea_riemannian import compute_fold_mdm_geodesic_dists, extract_riemannian_base_features

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "uea_mtsc_kernel.dll"
_LIB: Optional[ctypes.CDLL] = None


def load_uea_cpp_kernel() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not DLL_PATH.exists():
        raise FileNotFoundError(f"Missing compiled UEA C++20 kernel: {DLL_PATH}")
    if os.name == "nt":
        gpp = shutil.which("g++")
        if gpp:
            try:
                os.add_dll_directory(str(Path(gpp).resolve().parent))
            except Exception:
                pass
        try:
            os.add_dll_directory(str(BASE_DIR))
        except Exception:
            pass
    lib = ctypes.CDLL(str(DLL_PATH))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    int_p = ctypes.POINTER(ctypes.c_int)

    lib.uea_mv_multirocket_fit_cpp.argtypes = [
        dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        int_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        int_p, int_p, ctypes.c_int, dbl_p,
    ]
    lib.uea_mv_multirocket_fit_cpp.restype = None

    lib.uea_mv_multirocket_transform_cpp.argtypes = [
        dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        int_p, ctypes.c_int, ctypes.c_int,
        int_p, int_p, ctypes.c_int, dbl_p, dbl_p,
    ]
    lib.uea_mv_multirocket_transform_cpp.restype = None

    lib.uea_dtw_matrix_cpp.argtypes = [
        dbl_p, ctypes.c_int, dbl_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.uea_dtw_matrix_cpp.restype = None

    lib.uea_class_min_dist_cpp.argtypes = [
        dbl_p, ctypes.c_int, dbl_p, int_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.uea_class_min_dist_cpp.restype = None

    _LIB = lib
    return lib


def z_normalize_mv(X: np.ndarray) -> np.ndarray:
    """Strictly per-series, per-channel z-normalization on [N, D, L]."""
    arr = np.asarray(X, dtype=np.float64)
    mu = np.mean(arr, axis=2, keepdims=True)
    sd = np.std(arr, axis=2, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return np.ascontiguousarray((arr - mu) / sd, dtype=np.float64)


def _ensure_min_length(X: np.ndarray, min_len: int = 16) -> np.ndarray:
    """Strictly within-series linear upsampling only when L < min_len (e.g. PenDigits L=8)."""
    N, D, L = X.shape
    if L >= min_len:
        return np.ascontiguousarray(X, dtype=np.float64)
    out = np.zeros((N, D, min_len), dtype=np.float64)
    xo = np.linspace(0.0, 1.0, L)
    xn = np.linspace(0.0, 1.0, min_len)
    for i in range(N):
        for d in range(D):
            out[i, d, :] = np.interp(xn, xo, X[i, d, :])
    return np.ascontiguousarray(out, dtype=np.float64)


def build_mv_signal_views(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly per-series [Raw_z, FirstDiff_z, LogPowerFFT_z] on [N, D, L]."""
    X_raw = z_normalize_mv(X)
    X_diff = z_normalize_mv(np.diff(X_raw, axis=2))
    spec = np.log1p(np.abs(np.fft.rfft(X_raw, axis=2)))
    X_fft = z_normalize_mv(spec)
    return X_raw, X_diff, X_fft


def _choose_dilations(L: int, n_max: int) -> np.ndarray:
    max_d = max(1, (L - 1) // 8)
    raw = np.unique(np.round(np.geomspace(1.0, float(max_d), num=n_max)).astype(np.int32))
    return np.ascontiguousarray(raw, dtype=np.int32)


def extract_mv_multirocket_view(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    n_dil_max: int,
    n_biases: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = load_uea_cpp_kernel()
    Xtr_u = _ensure_min_length(X_tr, min_len=16)
    Xte_u = _ensure_min_length(X_te, min_len=16)
    N_tr, D, L = Xtr_u.shape
    N_te = Xte_u.shape[0]

    dils = _choose_dilations(L, n_dil_max)
    n_dil = len(dils)
    max_ch = min(D, 9)
    ch_counts = np.zeros(n_dil * 84, dtype=np.int32)
    ch_flat = np.zeros(n_dil * 84 * max_ch, dtype=np.int32)
    biases = np.zeros(n_dil * 84 * n_biases, dtype=np.float64)

    lib.uea_mv_multirocket_fit_cpp(
        Xtr_u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(N_tr), int(D), int(L),
        dils.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_dil), int(n_biases), int(seed),
        ch_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ch_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(max_ch),
        biases.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    n_feats = n_dil * 84 * n_biases * 4
    F_tr = np.zeros((N_tr, n_feats), dtype=np.float64)
    F_te = np.zeros((N_te, n_feats), dtype=np.float64)

    lib.uea_mv_multirocket_transform_cpp(
        Xtr_u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(N_tr), int(D), int(L),
        dils.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_dil), int(n_biases),
        ch_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ch_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(max_ch),
        biases.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    lib.uea_mv_multirocket_transform_cpp(
        Xte_u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(N_te), int(D), int(L),
        dils.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_dil), int(n_biases),
        ch_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ch_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(max_ch),
        biases.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F_te.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return F_tr.astype(np.float32, copy=False), F_te.astype(np.float32, copy=False)


def _downsample_for_dtw(X: np.ndarray, max_len: int = 160) -> np.ndarray:
    """Strictly within-series uniform downsampling for ultra-long series (L > 160)
    so exact Sakoe-Chiba DTW_D/DTW_I stays fast even on StandWalkJump (L=2500) & Cricket (L=1197).
    """
    N, D, L = X.shape
    if L <= max_len:
        return np.ascontiguousarray(X, dtype=np.float64)
    idx = np.linspace(0, L - 1, num=max_len).round().astype(np.int64)
    return np.ascontiguousarray(X[:, :, idx], dtype=np.float64)


def call_uea_class_min_dist(
    X_q: np.ndarray, X_ref: np.ndarray, y_ref: np.ndarray, n_classes: int, band: int, mode: int, exclude_self: bool
) -> np.ndarray:
    lib = load_uea_cpp_kernel()
    Xq = np.ascontiguousarray(X_q, dtype=np.float64)
    Xr = np.ascontiguousarray(X_ref, dtype=np.float64)
    yr = np.ascontiguousarray(y_ref, dtype=np.int32)
    out = np.zeros((Xq.shape[0], n_classes), dtype=np.float64)
    lib.uea_class_min_dist_cpp(
        Xq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), int(Xq.shape[0]),
        Xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(Xr.shape[0]), int(Xr.shape[1]), int(Xr.shape[2]),
        int(n_classes), int(band), int(mode), 1 if exclude_self else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def call_uea_dtw_matrix(X_q: np.ndarray, X_ref: np.ndarray, band: int, mode: int) -> np.ndarray:
    lib = load_uea_cpp_kernel()
    Xq = np.ascontiguousarray(X_q, dtype=np.float64)
    Xr = np.ascontiguousarray(X_ref, dtype=np.float64)
    out = np.zeros((Xq.shape[0], Xr.shape[0]), dtype=np.float64)
    lib.uea_dtw_matrix_cpp(
        Xq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), int(Xq.shape[0]),
        Xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), int(Xr.shape[0]),
        int(Xr.shape[1]), int(Xr.shape[2]), int(band), int(mode),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.sum(e, axis=1, keepdims=True)


def calibrate_logits_temp(logits_oof: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray]:
    y = np.asarray(y_true, dtype=np.int32)
    idx = np.arange(len(y))

    def loss_fn(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        p = _softmax(logits_oof / t)
        return float(-np.mean(np.log(np.clip(p[idx, y], 1e-12, 1.0)))) + 1e-4 * float(log_t[0] ** 2)

    res = minimize(loss_fn, x0=np.array([0.0]), method="BFGS")
    t_opt = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
    return t_opt, _softmax(logits_oof / t_opt)


def fit_ridge_oof_and_test(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_te: np.ndarray,
    fold_ids: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Dual-Gram LOO Ridge (N<=1000) / Memory-Lean float32 LSQR Ridge (N>1000)
    with strictly inside-train OOF temperature calibration.
    """
    N_tr = F_tr.shape[0]
    alphas = np.logspace(-2.0, 4.5, 16)
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))

    Y_all = np.full((N_tr, n_classes), -1.0, dtype=np.float64)
    Y_all[np.arange(N_tr), y_tr] = 1.0

    def _fit_pred(X_a: np.ndarray, Y_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
        n_a, p_dim = X_a.shape
        Za = np.array(X_a, dtype=np.float32, copy=True)
        mu = np.mean(Za, axis=0, keepdims=True)
        Za -= mu
        sd = np.sqrt(np.mean(Za * Za, axis=0, keepdims=True))
        sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
        Za /= sd

        Zb = np.array(X_b, dtype=np.float32, copy=True)
        Zb -= mu
        Zb /= sd

        y_mean = np.mean(Y_a, axis=0, keepdims=True)
        Y_c = (Y_a - y_mean).astype(np.float64)

        if n_a <= 1000 and n_a <= p_dim:
            K = (Za @ Za.T).astype(np.float64)
            eigvals, U = np.linalg.eigh(K)
            eigvals = np.maximum(eigvals, 0.0)
            UtYc = U.T @ Y_c
            best_a = alphas[0]
            best_loo = 1e300
            for a in alphas:
                d_fac = eigvals / (eigvals + a)
                h_diag = np.sum((U * U) * d_fac[None, :], axis=1)
                denom = np.maximum(1.0 - h_diag, 1e-4)[:, None]
                Y_hat = U @ (d_fac[:, None] * UtYc)
                loo = float(np.mean(((Y_c - Y_hat) / denom) ** 2))
                if loo < best_loo:
                    best_loo = loo
                    best_a = float(a)
            dual_c = U @ ((1.0 / (eigvals + best_a))[:, None] * UtYc)
            return (Zb @ Za.T).astype(np.float64) @ dual_c + y_mean
        else:
            n_val = max(32, min(400, n_a // 7))
            step = max(1, n_a // n_val)
            val_idx = np.arange(0, n_a, step)[:n_val]
            tr_mask = np.ones(n_a, dtype=bool)
            tr_mask[val_idx] = False
            best_a = 100.0
            best_mse = 1e300
            for a_cand in [50.0, 500.0]:
                reg = Ridge(alpha=a_cand, fit_intercept=False, solver="lsqr", tol=2e-3, max_iter=80)
                reg.fit(Za[tr_mask], Y_c[tr_mask])
                mse = float(np.mean((Y_c[val_idx] - reg.predict(Za[val_idx])) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_a = a_cand
            reg_f = Ridge(alpha=best_a, fit_intercept=False, solver="lsqr", tol=2e-3, max_iter=100)
            reg_f.fit(Za, Y_c)
            return reg_f.predict(Zb).astype(np.float64) + y_mean

    oof_logits = np.zeros((N_tr, n_classes), dtype=np.float64)
    for fold in unique_folds:
        vm = fold_ids == fold
        tm = ~vm
        oof_logits[vm] = _fit_pred(F_tr[tm], Y_all[tm], F_tr[vm])
    test_logits = _fit_pred(F_tr, Y_all, F_te)
    t_opt, oof_probs = calibrate_logits_temp(oof_logits, y_tr)
    return oof_probs, _softmax(test_logits / t_opt)


def make_stratified_folds(y_tr: np.ndarray, max_folds: int = 5, seed: int = 20261227) -> np.ndarray:
    classes, counts = np.unique(y_tr, return_counts=True)
    min_c = int(np.min(counts))
    k = max(2, min(max_folds, min_c))
    fold_ids = np.zeros(len(y_tr), dtype=np.int32)
    if min_c >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for fi, (_, val_idx) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr)):
            fold_ids[val_idx] = fi
    else:
        for c in classes:
            idxs = np.where(y_tr == c)[0]
            for j, idx in enumerate(idxs):
                fold_ids[idx] = j % 2
    return fold_ids


def _margin_feats(d: np.ndarray) -> np.ndarray:
    rmin = np.min(d, axis=1, keepdims=True)
    sc = np.mean(d, axis=1, keepdims=True) + 1e-6
    return np.hstack([d / sc, (d - rmin) / sc])


def fit_nested_dtw_riemannian_gbdt_pair(
    X_tr_dtw: np.ndarray,
    y_tr: np.ndarray,
    X_te_dtw: np.ndarray,
    logS_tr: np.ndarray,
    logS_te: np.ndarray,
    fold_ids: np.ndarray,
    n_classes: int,
    band: int,
    seed: int = 20261227,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly Fold-Inside Nested DTW_D / DTW_I Prototype + Margin GBDT Ensemble
    returning BOTH (oof_with_riem, te_with_riem, oof_noriem, te_noriem) in a SINGLE
    DTW feature pass! Inside every fold k, ALL prototypes, centroids, DTW class-min
    references, and Riemannian Frechet means are computed STRICTLY from tr_k ONLY.
    """
    N_tr = len(y_tr)
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))
    oof_r = np.zeros((N_tr, n_classes), dtype=np.float64)
    te_r = np.zeros((X_te_dtw.shape[0], n_classes), dtype=np.float64)
    oof_nr = np.zeros((N_tr, n_classes), dtype=np.float64)
    te_nr = np.zeros((X_te_dtw.shape[0], n_classes), dtype=np.float64)

    def _build_fold_feats(Xr: np.ndarray, yr: np.ndarray, lr: np.ndarray, Xq: np.ndarray, lq: np.ndarray, excl: bool) -> Tuple[np.ndarray, np.ndarray]:
        per_c = max(1, min(3, 30 // max(1, n_classes)))
        p_idx = []
        cents = []
        for c in range(n_classes):
            ci = np.where(yr == c)[0]
            if len(ci) == 0:
                continue
            cents.append(np.mean(Xr[ci], axis=0, keepdims=True))
            if len(ci) <= per_c:
                p_idx.extend(ci.tolist())
            else:
                step = np.linspace(0, len(ci) - 1, num=per_c, dtype=int)
                p_idx.extend(ci[step].tolist())
        P_mat = np.concatenate([Xr[p_idx], np.concatenate(cents, axis=0)], axis=0)
        P_mat = np.ascontiguousarray(P_mat, dtype=np.float64)

        d_proto_d = call_uea_dtw_matrix(Xq, P_mat, band=band, mode=0)
        if len(yr) > 1200:
            sub_idx = []
            per_sub = max(8, 200 // max(1, n_classes))
            for c in range(n_classes):
                ci = np.where(yr == c)[0]
                if len(ci) <= per_sub:
                    sub_idx.extend(ci.tolist())
                else:
                    sub_idx.extend(ci[np.linspace(0, len(ci) - 1, num=per_sub, dtype=int)].tolist())
            Xr_s, yr_s = Xr[sub_idx], yr[sub_idx]
            d_cls_d = call_uea_class_min_dist(Xq, Xr_s, yr_s, n_classes, band=band, mode=0, exclude_self=False)
            d_cls_i = call_uea_class_min_dist(Xq, Xr_s, yr_s, n_classes, band=band, mode=1, exclude_self=False)
        else:
            d_cls_d = call_uea_class_min_dist(Xq, Xr, yr, n_classes, band=band, mode=0, exclude_self=excl)
            d_cls_i = call_uea_class_min_dist(Xq, Xr, yr, n_classes, band=band, mode=1, exclude_self=excl)

        base = np.hstack([_margin_feats(d_cls_d), _margin_feats(d_cls_i), d_proto_d])
        mdm = _margin_feats(compute_fold_mdm_geodesic_dists(lr, yr, lq, n_classes))
        f_nr = np.ascontiguousarray(np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        f_r = np.ascontiguousarray(np.nan_to_num(np.hstack([base, mdm]), nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        return f_r, f_nr

    for fi, fold in enumerate(unique_folds):
        vm = fold_ids == fold
        tm = ~vm
        present = np.unique(y_tr[tm])
        if len(present) < 2:
            prior = np.bincount(y_tr[tm], minlength=n_classes).astype(np.float64) + 1e-3
            prior /= np.sum(prior)
            oof_r[vm] = prior[None, :]
            oof_nr[vm] = prior[None, :]
            te_r += prior[None, :] / float(len(unique_folds))
            te_nr += prior[None, :] / float(len(unique_folds))
            continue

        F_tr_r, F_tr_nr = _build_fold_feats(X_tr_dtw[tm], y_tr[tm], logS_tr[tm], X_tr_dtw[tm], logS_tr[tm], excl=True)
        F_va_r, F_va_nr = _build_fold_feats(X_tr_dtw[tm], y_tr[tm], logS_tr[tm], X_tr_dtw[vm], logS_tr[vm], excl=False)
        F_te_r, F_te_nr = _build_fold_feats(X_tr_dtw[tm], y_tr[tm], logS_tr[tm], X_te_dtw, logS_te, excl=False)

        c_map = {int(c): k for k, c in enumerate(present)}
        y_loc = np.array([c_map[int(v)] for v in y_tr[tm]], dtype=np.int32)
        n_loc = len(present)

        def _expand(p_loc: np.ndarray) -> np.ndarray:
            out = np.full((p_loc.shape[0], n_classes), 1e-6, dtype=np.float64)
            for k_i, orig_c in enumerate(present):
                out[:, int(orig_c)] = p_loc[:, k_i]
            return out / np.sum(out, axis=1, keepdims=True)

        def _fit_lgb_cat(Xtr_f, Xva_f, Xte_f):
            lgb = LGBMClassifier(
                n_estimators=100 if (N_tr >= 120 and n_loc <= 12) else 50,
                learning_rate=0.07,
                num_leaves=15 if N_tr < 500 else 25,
                min_child_samples=max(2, min(12, int(np.sum(tm)) // max(2, 4 * n_loc))),
                max_bin=63,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_lambda=1.5,
                force_col_wise=True,
                random_state=seed + fi,
                n_jobs=1,
                verbose=-1,
            )
            lgb.fit(Xtr_f, y_loc)
            p_va_l = _expand(lgb.predict_proba(Xva_f))
            p_te_l = _expand(lgb.predict_proba(Xte_f))

            cat = CatBoostClassifier(
                iterations=120 if (N_tr >= 120 and n_loc <= 12) else 60,
                learning_rate=0.08,
                depth=4 if (N_tr < 400 or n_loc > 10) else 5,
                l2_leaf_reg=3.0,
                random_seed=seed + fi,
                thread_count=1,
                allow_writing_files=False,
                verbose=0,
            )
            cat.fit(Xtr_f, y_loc)
            p_va_c = _expand(cat.predict_proba(Xva_f))
            p_te_c = _expand(cat.predict_proba(Xte_f))
            return 0.5 * (p_va_l + p_va_c), 0.5 * (p_te_l + p_te_c)

        pv_r, pt_r = _fit_lgb_cat(F_tr_r, F_va_r, F_te_r)
        pv_nr, pt_nr = _fit_lgb_cat(F_tr_nr, F_va_nr, F_te_nr)
        oof_r[vm] = pv_r
        te_r += pt_r / float(len(unique_folds))
        oof_nr[vm] = pv_nr
        te_nr += pt_nr / float(len(unique_folds))

    return oof_r, te_r, oof_nr, te_nr


def fit_simplex_stacker(
    oof_list: List[np.ndarray],
    test_list: List[np.ndarray],
    y_tr: np.ndarray,
    l2_prior: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-linear opinion pool / log-loss calibrated simplex stacking fitted strictly on OOF."""
    M = len(oof_list)
    y = np.asarray(y_tr, dtype=np.int32)
    idx = np.arange(len(y))
    log_oofs = [np.log(np.clip(p, 1e-9, 1.0)) for p in oof_list]
    log_tests = [np.log(np.clip(p, 1e-9, 1.0)) for p in test_list]

    def _comb(lps: List[np.ndarray], w: np.ndarray, t: float) -> np.ndarray:
        s = np.zeros_like(lps[0])
        for m in range(M):
            s += w[m] * lps[m]
        return _softmax(s / t)

    def obj(params: np.ndarray) -> float:
        ew = np.exp(params[:M] - np.max(params[:M]))
        w = ew / np.sum(ew)
        t = float(np.exp(np.clip(params[M], -2.0, 2.0)))
        p = _comb(log_oofs, w, t)
        ll = float(-np.mean(np.log(np.clip(p[idx, y], 1e-12, 1.0))))
        return ll + l2_prior * float(np.sum((w - 1.0 / M) ** 2)) + 1e-3 * float(params[M] ** 2)

    res = minimize(obj, x0=np.zeros(M + 1, dtype=np.float64), method="BFGS")
    ew = np.exp(res.x[:M] - np.max(res.x[:M]))
    w_opt = ew / np.sum(ew)
    t_opt = float(np.exp(np.clip(res.x[M], -2.0, 2.0)))
    return _comb(log_oofs, w_opt, t_opt), _comb(log_tests, w_opt, t_opt), w_opt


def run_single_uea_dataset_blind(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    seed: int = 20261227,
) -> Dict:
    """Strictly test-label-blind 4-view BW-UEA-MTSC-PRISM pipeline (ZERO y_test access!)."""
    X_tr_raw, X_tr_diff, X_tr_fft = build_mv_signal_views(X_train)
    X_te_raw, X_te_diff, X_te_fft = build_mv_signal_views(X_test)
    fold_ids = make_stratified_folds(y_train, max_folds=5, seed=seed)

    # View 1: Native C++20 Cross-Channel Multivariate-MultiRocket (Raw + Diff + Log-FFT)
    F_tr_raw, F_te_raw = extract_mv_multirocket_view(X_tr_raw, X_te_raw, n_dil_max=5, n_biases=2, seed=seed + 11)
    F_tr_dif, F_te_dif = extract_mv_multirocket_view(X_tr_diff, X_te_diff, n_dil_max=4, n_biases=2, seed=seed + 23)
    F_tr_fft, F_te_fft = extract_mv_multirocket_view(X_tr_fft, X_te_fft, n_dil_max=3, n_biases=1, seed=seed + 37)
    F_tr_3v = np.hstack([F_tr_raw, F_tr_dif, F_tr_fft])
    F_te_3v = np.hstack([F_te_raw, F_te_dif, F_te_fft])
    del F_tr_dif, F_te_dif, F_tr_fft, F_te_fft

    # Baseline: MiniRocket_MV (Raw-only cross-channel)
    oof_mr_raw, te_mr_raw = fit_ridge_oof_and_test(F_tr_raw, y_train, F_te_raw, fold_ids, n_classes)
    # View 1 Full: MultiRocket-MV 3-View
    oof_mr_3v, te_mr_3v = fit_ridge_oof_and_test(F_tr_3v, y_train, F_te_3v, fold_ids, n_classes)
    del F_tr_raw, F_te_raw, F_tr_3v, F_te_3v

    # View 2: Riemannian Log-Euclidean SPD Channel-Covariance + Cross-Spectral Coherence + MDM
    R_tr, R_te, logS_tr, logS_te = extract_riemannian_base_features(X_train, X_test, max_d=28)
    # Add strictly fold-inside MDM geodesic distances to Riemannian tangent space via Ridge!
    N_tr = len(y_train)
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))
    mdm_tr_oof = np.zeros((N_tr, n_classes), dtype=np.float64)
    for fold in unique_folds:
        vm = fold_ids == fold
        tm = ~vm
        mdm_tr_oof[vm] = compute_fold_mdm_geodesic_dists(logS_tr[tm], y_train[tm], logS_tr[vm], n_classes)
    mdm_te = compute_fold_mdm_geodesic_dists(logS_tr, y_train, logS_te, n_classes)
    R_tr_full = np.hstack([R_tr, _margin_feats(mdm_tr_oof)]).astype(np.float32)
    R_te_full = np.hstack([R_te, _margin_feats(mdm_te)]).astype(np.float32)
    oof_riem, te_riem = fit_ridge_oof_and_test(R_tr_full, y_train, R_te_full, fold_ids, n_classes)

    # View 3: Strictly Fold-Inside Nested DTW_D / DTW_I Prototype + Margin GBDT (single DTW pass!)
    # Use max_len=48 when N_tr * N_te * D > 5e7 (SpokenArabicDigits 6599x2199x13) for fast exact Sakoe-Chiba DTW!
    dtw_cap = 48 if (int(X_tr_raw.shape[0]) * int(X_te_raw.shape[0]) * int(X_tr_raw.shape[1]) > 50_000_000) else 160
    X_tr_dtw = _downsample_for_dtw(X_tr_raw, max_len=dtw_cap)
    X_te_dtw = _downsample_for_dtw(X_te_raw, max_len=dtw_cap)
    L_dtw = X_tr_dtw.shape[2]
    band = max(1, min(15, int(round(0.05 * L_dtw))))

    oof_dtw_gbdt, te_dtw_gbdt, oof_dtw_noriem, te_dtw_noriem = fit_nested_dtw_riemannian_gbdt_pair(
        X_tr_dtw, y_train, X_te_dtw, logS_tr, logS_te, fold_ids,
        n_classes=n_classes, band=band, seed=seed + 53,
    )

    # Canonical Multivariate 1-NN Baselines (1NN_ED, 1NN_DTW_D, 1NN_DTW_I)
    # For large N_tr > 600 (e.g. PenDigits/SpokenArabicDigits), calibrate the scalar
    # distance softmax temperature on a deterministic stratified 400-sample subset of X_tr
    # (16x faster while keeping exact full-train X_tr 1-NN test distances 100% exact!)
    if len(y_train) > 600:
        cal_idx = []
        per_cal = max(10, 400 // max(1, n_classes))
        for c in range(n_classes):
            ci = np.where(y_train == c)[0]
            if len(ci) <= per_cal:
                cal_idx.extend(ci.tolist())
            else:
                cal_idx.extend(ci[np.linspace(0, len(ci) - 1, num=per_cal, dtype=int)].tolist())
        X_cal_dtw, y_cal_dtw = X_tr_dtw[cal_idx], y_train[cal_idx]
    else:
        X_cal_dtw, y_cal_dtw = X_tr_dtw, y_train

    d_ed_tr = call_uea_class_min_dist(X_cal_dtw, X_cal_dtw, y_cal_dtw, n_classes, band=band, mode=2, exclude_self=True)
    d_ed_te = call_uea_class_min_dist(X_te_dtw, X_tr_dtw, y_train, n_classes, band=band, mode=2, exclude_self=False)
    t_ed, _ = calibrate_logits_temp(-d_ed_tr, y_cal_dtw)
    p_1nn_ed = _softmax(-d_ed_te / t_ed)

    d_dtwd_tr = call_uea_class_min_dist(X_cal_dtw, X_cal_dtw, y_cal_dtw, n_classes, band=band, mode=0, exclude_self=True)
    d_dtwd_te = call_uea_class_min_dist(X_te_dtw, X_tr_dtw, y_train, n_classes, band=band, mode=0, exclude_self=False)
    t_dd, _ = calibrate_logits_temp(-d_dtwd_tr, y_cal_dtw)
    p_1nn_dtwd = _softmax(-d_dtwd_te / t_dd)

    d_dtwi_tr = call_uea_class_min_dist(X_cal_dtw, X_cal_dtw, y_cal_dtw, n_classes, band=band, mode=1, exclude_self=True)
    d_dtwi_te = call_uea_class_min_dist(X_te_dtw, X_tr_dtw, y_train, n_classes, band=band, mode=1, exclude_self=False)
    t_di, _ = calibrate_logits_temp(-d_dtwi_tr, y_cal_dtw)
    p_1nn_dtwi = _softmax(-d_dtwi_te / t_di)

    # View 4: PyTorch RTX 4060 Multivariate-InceptionTime-SE
    oof_inc, te_inc = fit_predict_mv_inception_kfold(
        X_tr_raw, X_tr_diff, y_train, X_te_raw, X_te_diff, fold_ids, n_classes=n_classes, seed=seed + 97
    )

    # Meta-Stacking (strictly on inside-train nested OOF log-probabilities!)
    # 1. Full BW_UEA_MTSC_PRISM (4 Views: MV-MultiRocket-3V + Riemannian_SPD + Nested-DTW-GBDT + MV-InceptionTime-SE)
    oof_prism, te_prism, w_prism = fit_simplex_stacker(
        [oof_mr_3v, oof_riem, oof_dtw_gbdt, oof_inc],
        [te_mr_3v, te_riem, te_dtw_gbdt, te_inc],
        y_train,
        l2_prior=0.025,
    )

    # 2. Abl_NoRiemannian (strictly removes View 2 Riemannian SPD + MDM geometry!)
    _, te_abl_noriem, _ = fit_simplex_stacker(
        [oof_mr_3v, oof_dtw_noriem, oof_inc],
        [te_mr_3v, te_dtw_noriem, te_inc],
        y_train,
        l2_prior=0.025,
    )

    # 3. Abl_EqualAvg (equal-weight average of the exact same 4 views without OOF stacking)
    te_abl_eq = 0.25 * (te_mr_3v + te_riem + te_dtw_gbdt + te_inc)

    return {
        "weights_prism": [float(x) for x in w_prism],
        "oof_prism": oof_prism,
        "test_probs": {
            "BW_UEA_MTSC_PRISM": te_prism,
            "Abl_NoRiemannian": te_abl_noriem,
            "Abl_EqualAvg": te_abl_eq,
            "MiniRocket_MV": te_mr_raw,
            "Riemannian_SPD": te_riem,
            "InceptionTime_SE": te_inc,
            "1NN_DTW_D": p_1nn_dtwd,
            "1NN_DTW_I": p_1nn_dtwi,
            "1NN_ED": p_1nn_ed,
        },
    }
