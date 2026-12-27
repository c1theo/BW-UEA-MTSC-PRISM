"""
Evaluation Metrics, Calibration, Mondrian Split-Conformal Classification Sets,
and Statistical Hypothesis Tests for BW-UEA-MTSC-PRISM across 20 UEA 2018 Datasets.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Dict, Sequence, Tuple
import numpy as np
from scipy import stats


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / float(denom)) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n, c = p.shape
    oh = np.zeros((n, c), dtype=np.float64)
    oh[np.arange(n), yt] = 1.0
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def multiclass_logloss(y_true: np.ndarray, probs: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(yt)), yt])))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == yt).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(yt))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def mondrian_conformal_sets(
    y_cal: np.ndarray,
    probs_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.10,
    min_class_n: int = 8,
) -> Dict[str, float]:
    """Exact Mondrian split-conformal classification sets calibrated strictly on
    inside-train nested OOF probabilities (with finite-sample global fallback for n_c < min_class_n).
    """
    yc = np.asarray(y_cal, dtype=np.int32)
    pc = np.clip(np.asarray(probs_cal, dtype=np.float64), 1e-12, 1.0)
    pc = pc / np.sum(pc, axis=1, keepdims=True)
    pt = np.clip(np.asarray(probs_test, dtype=np.float64), 1e-12, 1.0)
    pt = pt / np.sum(pt, axis=1, keepdims=True)
    yt = np.asarray(y_test, dtype=np.int32)
    n_test, n_classes = pt.shape

    cal_scores = 1.0 - pc[np.arange(len(yc)), yc]

    def _conf_q(scores: np.ndarray) -> float:
        m = len(scores)
        if m == 0:
            return 1.0
        k = int(np.ceil((m + 1) * (1.0 - alpha)))
        return 1.0 if k > m else float(np.partition(scores, k - 1)[k - 1])

    q_global = _conf_q(cal_scores)
    q_class = np.full(n_classes, q_global, dtype=np.float64)
    for c in range(n_classes):
        sc = cal_scores[yc == c]
        if len(sc) >= min_class_n:
            q_class[c] = _conf_q(sc)

    in_set = (1.0 - pt) <= q_class[None, :] + 1e-12
    empty = np.sum(in_set, axis=1) == 0
    if np.any(empty):
        in_set[empty, np.argmax(pt[empty], axis=1)] = True

    covered = in_set[np.arange(n_test), yt]
    set_sizes = np.sum(in_set, axis=1)
    singleton = set_sizes == 1
    singleton_acc = float(np.mean(covered[singleton])) if np.any(singleton) else 0.0

    cls_covs = [float(np.mean(covered[yt == c])) for c in range(n_classes) if np.any(yt == c)]
    return {
        "target_coverage": float(1.0 - alpha),
        "empirical_coverage": float(np.mean(covered)),
        "mean_class_coverage": float(np.mean(cls_covs)) if cls_covs else 0.0,
        "min_class_coverage": float(np.min(cls_covs)) if cls_covs else 0.0,
        "avg_set_size": float(np.mean(set_sizes)),
        "norm_set_size": float(np.mean(set_sizes) / float(n_classes)),
        "singleton_rate": float(np.mean(singleton)),
        "singleton_accuracy": singleton_acc,
    }


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    n_classes = p.shape[1]
    yp = np.argmax(p, axis=1).astype(np.int32)
    return {
        "accuracy": float(np.mean(yp == yt)),
        "macro_f1": macro_f1(yt, yp, n_classes),
        "brier": multiclass_brier(yt, p),
        "logloss": multiclass_logloss(yt, p),
        "ece": expected_calibration_error(yt, p, n_bins=10),
    }


def paired_wilcoxon(anchor: Sequence[float], rival: Sequence[float], higher_is_better: bool = True) -> Dict[str, float]:
    a = np.asarray(anchor, dtype=np.float64)
    b = np.asarray(rival, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    n_tie = int(len(diff) - n_pos - n_neg)
    if n_pos + n_neg == 0:
        return {"mean_diff": 0.0, "p_value": 1.0, "wins": n_pos, "losses": n_neg, "ties": n_tie}
    res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {
        "mean_diff": float(np.mean(diff)),
        "p_value": float(res.pvalue),
        "wins": n_pos,
        "losses": n_neg,
        "ties": n_tie,
    }


def friedman_ranks(score_matrix: np.ndarray, higher_is_better: bool = True) -> Tuple[np.ndarray, float, float]:
    mat = np.asarray(score_matrix, dtype=np.float64)
    n_ds, n_m = mat.shape
    ranks = np.zeros_like(mat)
    for i in range(n_ds):
        row = -mat[i] if higher_is_better else mat[i]
        ranks[i] = stats.rankdata(row, method="average")
    avg_ranks = np.mean(ranks, axis=0)
    if n_m >= 3 and n_ds >= 2:
        stat, pval = stats.friedmanchisquare(*[mat[:, j] for j in range(n_m)])
        return avg_ranks, float(stat), float(pval)
    return avg_ranks, 0.0, 1.0
