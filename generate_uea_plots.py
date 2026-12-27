"""
Generate crisp 300-DPI 4-panel dashboard (results/uea_mtsc_prism_dashboard.png)
strictly from persisted results/uea_mtsc_prism_summary.json.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
SUMMARY_PATH = RESULTS_DIR / "uea_mtsc_prism_summary.json"
OUT_PNG = RESULTS_DIR / "uea_mtsc_prism_dashboard.png"


def main() -> None:
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    lb = s["leaderboard"]
    arms = s["arm_order"]
    rows = s["per_dataset"]
    c90 = s["mondrian_conformal"]["alpha_010"]
    c95 = s["mondrian_conformal"]["alpha_005"]
    prism = lb["BW_UEA_MTSC_PRISM"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.6, 10.6), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.25, left=0.11, right=0.97, top=0.86, bottom=0.07)

    fig.suptitle(
        f"BW-UEA-MTSC-PRISM on Official UEA 2018 20-Dataset Multivariate Archive ({s['total_series']:,} Locked Series)\n"
        f"Mean Acc = {prism['mean_accuracy']*100:.2f}% | Pooled Acc = {prism['pooled_accuracy']*100:.2f}% | "
        f"Macro-F1 = {prism['mean_macro_f1']*100:.2f}% | Brier = {prism['mean_brier']:.4f} | "
        f"Friedman Rk = {prism['friedman_rank_acc']:.2f} | Mondrian 90% Cov = {c90['mean_empirical_coverage']*100:.1f}%",
        fontsize=11.4,
        fontweight="bold",
        y=0.96,
    )

    # Panel A: 9-Arm Mean Accuracy & Macro-F1 Leaderboard
    ax_a = fig.add_subplot(gs[0, 0])
    disp = sorted(arms, key=lambda a: lb[a]["mean_accuracy"], reverse=True)
    y_pos = np.arange(len(disp))
    accs = [lb[a]["mean_accuracy"] * 100.0 for a in disp]
    f1s = [lb[a]["mean_macro_f1"] * 100.0 for a in disp]
    h = 0.36
    b1 = ax_a.barh(y_pos - h / 2, accs, height=h, color=["#0B5394" if a == "BW_UEA_MTSC_PRISM" else "#5B9BD5" for a in disp], label="Mean Accuracy (%)")
    b2 = ax_a.barh(y_pos + h / 2, f1s, height=h, color=["#1E8449" if a == "BW_UEA_MTSC_PRISM" else "#A9DFBF" for a in disp], label="Mean Macro-F1 (%)")

    for b in b1:
        w = b.get_width()
        ax_a.text(w + 0.5, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=7.4, fontweight="bold")
    for b in b2:
        w = b.get_width()
        ax_a.text(w + 0.5, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=7.2, color="#145A32")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([a.replace("_", " ") for a in disp], fontsize=8.2)
    ax_a.invert_yaxis()
    min_x = max(35.0, min(f1s) - 6.0)
    ax_a.set_xlim(min_x, max(accs) + 10.0)
    ax_a.set_xlabel("Official Locked Test Score Across 20 UEA 2018 Datasets (%)")
    ax_a.set_title("A. 9-Arm Accuracy & Macro-F1 Leaderboard (20/20 Datasets)")
    ax_a.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.94)
    ax_a.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Probabilistic Calibration (Brier & ECE)
    ax_b = fig.add_subplot(gs[0, 1])
    disp_b = sorted(arms, key=lambda a: lb[a]["mean_brier"])
    xb = np.arange(len(disp_b))
    brs = [lb[a]["mean_brier"] for a in disp_b]
    eces = [lb[a]["mean_ece"] for a in disp_b]
    wb = 0.38
    bb1 = ax_b.bar(xb - wb / 2, brs, width=wb, color=["#0B5394" if a == "BW_UEA_MTSC_PRISM" else "#7F8C8D" for a in disp_b], label="Multi-Class Brier (lower=better)")
    bb2 = ax_b.bar(xb + wb / 2, eces, width=wb, color=["#D35400" if a == "BW_UEA_MTSC_PRISM" else "#F5B041" for a in disp_b], label="Top-Label ECE (lower=better)")
    for b in bb1:
        v = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([a.replace("BW_UEA_MTSC_PRISM", "PRISM").replace("_", " ") for a in disp_b], rotation=24, ha="right", fontsize=7.8)
    ax_b.set_ylim(0.0, max(brs) * 1.18)
    ax_b.set_ylabel("Probabilistic Error (Lower is Better)")
    ax_b.set_title("B. Probabilistic Calibration: Multi-Class Brier & ECE")
    ax_b.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Per-Dataset Accuracy Gains vs MiniRocket_MV & 1NN_DTW_D
    ax_c = fig.add_subplot(gs[1, 0])
    x_mr = np.array([r["MiniRocket_MV_acc"] * 100.0 for r in rows])
    y_pr = np.array([r["BW_UEA_MTSC_PRISM_acc"] * 100.0 for r in rows])
    x_dtw = np.array([r["1NN_DTW_D_acc"] * 100.0 for r in rows])

    ax_c.scatter(x_dtw, y_pr, color="#95A5A6", alpha=0.65, s=44, marker="^", label="vs 1NN_DTW_D")
    ax_c.scatter(x_mr, y_pr, color="#0B5394", edgecolors="#1B2631", linewidths=0.5, s=58, zorder=4, label="vs MiniRocket_MV")
    ax_c.plot([15, 102], [15, 102], "k--", linewidth=1.0, alpha=0.7)

    gains = y_pr - x_mr
    top_idx = np.argsort(-gains)[:4]
    # Place each callout cleanly in open whitespace with zero dot/line overlap
    custom_pos = {
        "JapaneseVowels": (46.0, 96.5),
        "SelfRegulationSCP1": (48.0, 86.0),
        "LSST": (33.0, 75.5),
        "FingerMovements": (24.0, 62.5),
    }
    for idx in top_idx:
        if gains[idx] > 1.0:
            ds_name = rows[idx]["dataset"]
            tx, ty = custom_pos.get(ds_name, (x_mr[idx] - 18.0, y_pr[idx] + 6.0))
            ax_c.annotate(
                ds_name,
                (x_mr[idx], y_pr[idx]),
                xytext=(tx, ty),
                textcoords="data",
                fontsize=7.4,
                fontweight="bold",
                color="#0B5394",
                arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.65),
            )

    w_mr = lb["MiniRocket_MV"]["wilcoxon_acc_vs_prism"]
    w_dtw = lb["1NN_DTW_D"]["wilcoxon_acc_vs_prism"]
    ax_c.text(
        0.97, 0.05,
        f"vs MiniRocket_MV: {w_mr['wins']}W-{w_mr['ties']}T-{w_mr['losses']}L (p={w_mr['p_value']:.2e})\n"
        f"vs 1NN_DTW_D:     {w_dtw['wins']}W-{w_dtw['ties']}T-{w_dtw['losses']}L (p={w_dtw['p_value']:.2e})",
        transform=ax_c.transAxes,
        ha="right", va="bottom",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF5FB", edgecolor="#0B5394", alpha=0.94),
    )
    ax_c.set_xlim(15, 103)
    ax_c.set_ylim(20, 103)
    ax_c.set_xlabel("Baseline Locked Test Accuracy (%)")
    ax_c.set_ylabel("BW-UEA-MTSC-PRISM Locked Test Accuracy (%)")
    ax_c.set_title("C. Per-Dataset Gains Across All 20 UEA 2018 Benchmarks")
    ax_c.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax_c.grid(True, linestyle="--", alpha=0.35)

    # Panel D: Mondrian Split-Conformal Coverage vs Singleton Rate
    ax_d = fig.add_subplot(gs[1, 1])
    cov90s = np.array([r["conf90_cov"] * 100.0 for r in rows])
    sing90s = np.array([r["conf90_singleton"] * 100.0 for r in rows])
    cov95s = np.array([r["conf95_cov"] * 100.0 for r in rows])
    sing95s = np.array([r["conf95_singleton"] * 100.0 for r in rows])

    ax_d.scatter(sing90s, cov90s, color="#0B5394", s=54, edgecolors="#1B2631", linewidths=0.5, label=f"90% Target (Mean Cov={c90['mean_empirical_coverage']*100:.1f}%, Sing={c90['mean_singleton_rate']*100:.1f}%)")
    ax_d.scatter(sing95s, cov95s, color="#1E8449", s=46, marker="s", alpha=0.80, label=f"95% Target (Mean Cov={c95['mean_empirical_coverage']*100:.1f}%, Sing={c95['mean_singleton_rate']*100:.1f}%)")
    ax_d.axhline(90.0, color="#0B5394", linestyle="--", linewidth=1.1, alpha=0.75)
    ax_d.axhline(95.0, color="#1E8449", linestyle=":", linewidth=1.1, alpha=0.75)

    ax_d.set_xlim(-3, 104)
    ax_d.set_ylim(70, 103)
    ax_d.set_xlabel("Conformal Singleton Rate |C(x)| == 1 (%)")
    ax_d.set_ylabel("Empirical Locked Test Coverage (%)")
    ax_d.set_title("D. Exact Mondrian Split-Conformal Coverage vs Singleton Efficiency")
    ax_d.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.94)
    ax_d.grid(True, linestyle="--", alpha=0.35)

    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[generate_uea_plots] Saved crisp 300-DPI dashboard to {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
