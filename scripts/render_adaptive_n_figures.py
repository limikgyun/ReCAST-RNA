#!/usr/bin/env python3
"""Render publication-quality 4-panel figure for Track B Adaptive-n Test-Time Scaling."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
RES_DIR = ROOT / "results" / "trackB_adaptive_n_scaling"
SUMMARY_PATH = RES_DIR / "adaptive_n_master_summary.json"
CSV_3SEED = RES_DIR / "adaptive_n_3seed_68targets.csv"

# Colorblind-safe academic palette
C_BASE = "#6C757D"   # Slate gray: Baseline v2.0 (n=5)
C_NAIVE = "#D55E00"  # Vermilion: Naive Overwrite
C_MICRO = "#56B4E9"  # Sky blue: Adaptive Micro-Only
C_MB100 = "#0072B2"  # Strong blue: Adaptive Two-Level (MB-100)
C_MB400 = "#009E73"  # Bluish green: Adaptive Full-Pool (MB-400)


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    with CSV_3SEED.open("r", encoding="utf-8") as f:
        seed_rows = list(csv.DictReader(f))

    fig = plt.figure(figsize=(14.8, 9.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.38,
                           left=0.06, right=0.96, top=0.90, bottom=0.08)

    fig.suptitle(
        "ReCAST-RNA Track B: Adaptive-n Test-Time Scaling & Wet-Lab Budget Analysis (PanRBP-300, 68 Targets)",
        fontsize=13.5, fontweight="bold", y=0.965, color="#1A1A2E",
    )
    fig.text(
        0.5, 0.933,
        "Zero-oracle refinement & selection | 3 locked training seeds (11, 22, 33) x 68 targets = 204 paired runs | Tight-length forward (fp32 diff = 2.5e-5, peak VRAM 5.5 GB)",
        ha="center", fontsize=8.8, color="#4A5568",
    )

    # ------------------------------------------------------------------
    # PANEL A: Split vertically into A1 (CompPass@10) & A2 (CompHit@10)
    # ------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.24)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)

    hs = summary["horizon_summary_seed11"]
    ns = [p["horizon_n"] for p in hs["Naive_Overwrite_MB100"]]
    arms_a = [
        ("Naive_Overwrite_MB100", "Naive Overwrite (MB-100)", C_NAIVE, "--", "s"),
        ("Adaptive_MicroOnly_MB100_Debiased", "Adaptive Micro-Only (MB-100)", C_MICRO, ":", "^"),
        ("Adaptive_TwoLevel_MB100_Debiased", "Adaptive Two-Level (MB-100)", C_MB100, "-", "o"),
    ]
    for key, label, color, ls, mk in arms_a:
        cp = [p["comp_pass10_pct"] for p in hs[key]]
        ch = [p["comp_hit10_pct"] for p in hs[key]]
        ax_a1.plot(ns, cp, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.2, label=label)
        ax_a2.plot(ns, ch, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.2, label=label)

    ax_a1.set_title("A. Horizon Scaling (n = 0..20, Seed 11, All 68 Targets)", loc="left", pad=8)
    ax_a1.set_ylabel("CompPass@10 (%)")
    ax_a1.set_ylim(53, 106)
    ax_a1.grid(axis="y", alpha=0.25, linestyle="--")
    ax_a1.tick_params(labelbottom=False)
    ax_a1.annotate(
        "69.1% (-30.5 pp\ncollapse!)",
        xy=(12, 69.12), xytext=(12.3, 55.8),
        fontsize=7.6, color=C_NAIVE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAIVE, lw=1.0),
    )
    ax_a1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E0")

    ax_a2.set_ylabel("CompHit@10 (%)")
    ax_a2.set_xlabel("Refinement Horizon n (Max Review Steps)")
    ax_a2.set_xticks(ns)
    ax_a2.set_ylim(6.0, 12.8)
    ax_a2.grid(axis="y", alpha=0.25, linestyle="--")
    ax_a2.annotate(
        "11.18% (Pass@10: 58.8%)",
        xy=(16, 11.18), xytext=(10.5, 11.95),
        fontsize=7.6, color=C_MB100, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_MB100, lw=1.0),
    )

    # ------------------------------------------------------------------
    # PANEL B: 3-Seed 68-Target Cohort Comparison @ K=10
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    cs = summary["cohort_summary"]
    cohorts = [
        ("All_68", "All 68\nTargets"),
        ("Eval_Tier1_Seen", "Tier 1\n(Seen, n=16)"),
        ("Eval_Tier2A", "Tier 2A\n(Paralog, n=27)"),
        ("Eval_Tier3", "Tier 3\n(Unseen, n=22)"),
    ]
    methods_b = [
        ("Baseline_v200_MB100_n5", "Baseline v2.0 (n=5)", C_BASE),
        ("Naive_Overwrite_MB100_n16", "Naive Overwrite (n=16)", C_NAIVE),
        ("Adaptive_TwoLevel_MB100_n16", "Adaptive MB-100 (n≤16)", C_MB100),
        ("TestTimeScaled_MB400_n16", "Adaptive MB-400 (n≤16)", C_MB400),
    ]
    x = np.arange(len(cohorts))
    w = 0.19
    for idx, (mkey, mlabel, col) in enumerate(methods_b):
        vals = [cs[mkey][ck]["comp_hit10_pct"] for ck, _ in cohorts]
        bars = ax_b.bar(x + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=mlabel)
        for bar, val in zip(bars, vals):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0, val + 0.25,
                f"{val:.1f}", ha="center", va="bottom", fontsize=6.6, color="#2D3748", rotation=0,
            )

    ax_b.set_title("B. 3-Seed Cohort CompHit@10 (%) Comparison", loc="left", pad=8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([cl for _, cl in cohorts])
    ax_b.set_ylabel("CompHit@10 (%, 3-Seed Mean)")
    ax_b.set_ylim(0, 19.6)
    ax_b.grid(axis="y", alpha=0.25, linestyle="--")
    ax_b.legend(loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E0")
    ax_b.text(
        0.99, 0.96,
        "MB-100 vs Naive (n=16):\nCompPass: +28.3 pp (p<1e-6)\nPass@10: +12.8 pp (p=0.025)",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0F7FF", edgecolor=C_MB100, alpha=0.94, lw=0.8),
        color="#1A365D",
    )

    # ------------------------------------------------------------------
    # PANEL C: Wet-Lab Assay Budget Curve K in {10, 25, 50, 96}
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    ks_400 = [10, 25, 50, 96]
    ks_100 = [10, 25, 50]
    m400_all = cs["TestTimeScaled_MB400_n16"]["All_68"]
    m100_all = cs["Adaptive_TwoLevel_MB100_n16"]["All_68"]
    mbas_all = cs["Baseline_v200_MB100_n5"]["All_68"]

    ch_400 = [m400_all[f"comp_hit{k}_pct"] for k in ks_400]
    ps_400 = [m400_all[f"pass{k}_pct"] for k in ks_400]
    ch_100 = [m100_all[f"comp_hit{k}_pct"] for k in ks_100]
    ps_100 = [m100_all[f"pass{k}_pct"] for k in ks_100]
    ps_bas = [mbas_all[f"pass{k}_pct"] for k in ks_100]

    xpos = np.arange(len(ks_400))
    bw = 0.34
    ax_c.bar(xpos, ch_400, width=bw, color=C_MB400, alpha=0.86, edgecolor="white", label="MB-400 CompHit@K (%) [left]")
    ax_c.plot(xpos[:3], ch_100, color=C_MB100, marker="s", linestyle="-", linewidth=1.9, markersize=5.6, label="MB-100 CompHit@K (%) [left]", zorder=5)
    for xi, val in zip(xpos, ch_400):
        ax_c.text(xi, val - 1.55, f"{val:.1f}%", ha="center", va="top", fontsize=7.5, color="white", fontweight="bold", zorder=6)

    ax_c.set_ylim(0, 19.2)
    ax_c.set_ylabel("Top-K Precision: CompHit@K (%)", color="#00664B")
    ax_c.tick_params(axis="y", labelcolor="#00664B")
    ax_c.set_xticks(xpos)
    ax_c.set_xticklabels([
        "K = 10\n(EMSA / SPR)",
        "K = 25\n(Mini-Panel)",
        "K = 50\n(Half-Plate)",
        "K = 96\n(96-Well Plate)",
    ])
    ax_c.set_title("C. Nested Wet-Lab Panel Budget (Precision vs Pass@K)", loc="left", pad=8)
    ax_c.grid(axis="y", alpha=0.22, linestyle="--")

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.plot(xpos, ps_400, color="#1A365D", marker="o", linewidth=2.2, markersize=6.5, label="MB-400 Pass@K (≥1 hit) [right]", zorder=6)
    ax_c2.plot(xpos[:3], ps_bas, color=C_BASE, marker="D", linestyle="--", linewidth=1.6, markersize=4.8, label="Baseline n=5 Pass@K [right]", zorder=5)
    ax_c2.set_ylim(25, 112)
    ax_c2.set_ylabel("Campaign Success: Pass@K (%)", color="#1A365D")
    ax_c2.tick_params(axis="y", labelcolor="#1A365D")

    label_offsets = [(0, 4.2, "bottom"), (0, 6.2, "bottom"), (0, 4.0, "bottom"), (0, 4.2, "bottom")]
    for xi, pv, (dx, dy, va_pos) in zip(xpos, ps_400, label_offsets):
        ax_c2.text(xi + dx, pv + dy, f"{pv:.1f}%", ha="center", va=va_pos, fontsize=7.8, color="#1A365D", fontweight="bold")

    # Combined legend
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E0", fontsize=7.4)

    ax_c.text(
        0.02, 0.96,
        "Base-2 share@10 restored:\n0.6% (v2.0) → 8.0% (MB-100) / 12.8% (MB-400)",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EDFBF5", edgecolor=C_MB400, alpha=0.92, lw=0.8),
        color="#1A4731",
    )

    # ------------------------------------------------------------------
    # PANEL D: Spotlight Targets 3-Seed CompHit@10 (%)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    spot_specs = [
        ("PABPC4_RNCMPT00043", "PABPC4\n(Tier 2A)"),
        ("SRSF1", "SRSF1\n(Tier 1)*"),
        ("PUM2_706_1059", "PUM2\n(Tier 2A)"),
        ("CSDE1_RBNS", "CSDE1\n(Tier 3)"),
        ("ELAVL1_HuR", "ELAVL1 / HuR\n(Tier 1)"),
        ("PUM1_MUT3_1", "PUM1 C935N\n(Tier 2A)"),
        ("PUM1_828_1176", "PUM1 WT\n(Tier 2A)"),
        ("NELFE_70nt", "NELFE_70nt\n(Tier 3, 5.1 nM)"),
    ]
    # Reverse for top-to-bottom plotting
    spot_specs = spot_specs[::-1]

    def _mean_ch10(cid: str, mname: str) -> float:
        vals = [float(r["comp_hit@10"]) * 100.0 for r in seed_rows if r["construct_id"] == cid and r["method"] == mname]
        return float(np.mean(vals)) if vals else 0.0

    y = np.arange(len(spot_specs))
    bh_d = 0.20
    for idx, (mkey, mlabel, col) in enumerate(methods_b):
        vals = [_mean_ch10(cid, mkey) for cid, _ in spot_specs]
        offset = (1.5 - idx) * bh_d
        ax_d.barh(y + offset, vals, height=bh_d, color=col, edgecolor="white", linewidth=0.4, label=mlabel)

    ax_d.set_yticks(y)
    ax_d.set_yticklabels([lbl for _, lbl in spot_specs], fontsize=8.1)
    ax_d.set_xlabel("3-Seed Mean CompHit@10 (%)")
    ax_d.set_xlim(0, 86)
    ax_d.set_title("D. Spotlight Targets (3-Seed Mean, avg NFE 13.0–16.5)", loc="left", pad=8)
    ax_d.grid(axis="x", alpha=0.25, linestyle="--")

    # Targeted annotations for key highlights
    ax_d.text(64.2, 7 - 0.15, "60.0% (MB-400)", va="center", fontsize=6.6, color="#00664B", fontweight="bold")
    ax_d.text(57.8, 6 - 0.25, "56.7% (Naive: 0% valid / 80% raw*)", va="center", fontsize=6.4, color="#1A202C")
    ax_d.text(44.5, 5 - 0.08, "43.3% (2.6x Base)", va="center", fontsize=6.6, color=C_MB100, fontweight="bold")
    ax_d.text(14.5, 2 - 0.25, "13.3% (Pass@10: 100%)", va="center", fontsize=6.5, color="#00664B")
    ax_d.text(1.5, 0, "0.0% cold-start wall (MB-400 CompPass: 100%)", va="center", fontsize=6.6, color="#718096", style="italic")

    ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E0", fontsize=7.5)

    out_pdf = RES_DIR / "fig_adaptive_n_test_time_scaling.pdf"
    out_png = RES_DIR / "fig_adaptive_n_test_time_scaling.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf} ({out_pdf.stat().st_size} B)")
    print(f"Saved: {out_png} ({out_png.stat().st_size} B)")


if __name__ == "__main__":
    main()
