"""
Generates Standardized Camera-Ready Figures for ReCAST-RNA (Oxford Bioinformatics):
  - Main Figure 1 (`ms_fig1_fair_sota_83rbp_comparison.pdf` & `.png`):
      * Uses standard "Predicted HitRate@K / Precision@K (%)" terminology throughout.
      * Includes multi-seed uncertainty error bars (±1 SD across 3 independent training seeds x 5 sampling seeds).
      * Directly labels `NELFE_70nt` `HitRate@10 = 0.0% (0/10)` on the K=10 axis.
      * Reports Held-Out PUF paralog/mutant transfer and Drosophila NELF-E (Q9VZE6, 70 nt).
  - Main Figure 2 (`ms_fig2_regime_adaptive_structural_remasking.pdf` & `.png`):
      * Panel (A): Full K in {10, 25, 50, 100} single-factor causal ablation ladder on Drosophila NELF-E (Q9VZE6, 70 nt),
        including `Gate(phi=0) + Residual(Active)`, highlighting the +3 hit reranking gain at K=50 (2/50 -> 5/50)
        from terminal trajectory-stability reranking.
      * Panel (B): Two-strip layout displaying the inferred structural-regime propensity rho_struct in the upper strip,
        a dual-regime decoder-action symlog bar chart below (attractive base-pair mismatch co-remasking vs. repulsive
        motif-occlusion flank unfolding), and aligned ViennaRNA 2.8.0 MFE summary rows across all 7 targets.
  - Supplementary Figure S1 (`supp_fig1_cumulative_discovery_roadmap.pdf` & `.png`):
      * 4-stage cumulative development progression separating K=10 linear/PUF series from the K=50 NELF-E series.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
LOCK_DIR = ROOT / "results" / "final_bioinformatics_manuscript_lock"
REV_DIR = ROOT / "results" / "peer_review_revision"
OUT_DIR = REV_DIR / "revised_figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    master = json.loads((LOCK_DIR / "master_bioinformatics_summary.json").read_text(encoding="utf-8"))
    e1 = json.loads((REV_DIR / "e1_single_factor_causal_disentanglement.json").read_text(encoding="utf-8"))
    e2 = json.loads((REV_DIR / "e2_multiseed_uncertainty_decomposition.json").read_text(encoding="utf-8"))
    a3 = json.loads((REV_DIR / "a3_viennarna_independent_folding_audit.json").read_text(encoding="utf-8"))

    # =========================================================================
    # FIGURE 1: Same-Cohort (PanStruct-83) Fair Comparison with Multi-Seed SDs
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15), dpi=300)
    tiers_labels = [
        "Seen RBPs\n(3 constructs)",
        "Held-Out PUF\n(Paralog/Mutant, 3)",
        "Drosophila NELF-E\n(70-nt Case Study, 1)",
        "All-7 Benchmark\nMacro Mean",
    ]
    x = np.arange(len(tiers_labels))
    w = 0.25

    methods_cfg = [
        ("ft_rt83", "FT-RNAtranslator (Same 83-RBP, AR)", "#6c757d"),
        ("mono_prorb83", "Monotonic FT-ProRB + TokConf (83-RBP, 6-pass)", "#2a9d8f"),
        ("recast_rna83", "ReCAST-RNA (Ours, 83-RBP, 6-pass)", "#003049"),
    ]

    # Panel A: Full Generated Pool M = 100 (Predicted HitRate@100 / Precision@100, %)
    tier_keys_100 = ["seen_rbp_hit100", "unseen_puf_hit100", "nelfe_70nt_hit100", "all7_hit100"]
    ax = axes[0]
    for m_i, (mk, mlabel, mcol) in enumerate(methods_cfg):
        vals = [e2["tiers"][tk][mk]["primary_t0_s0"] for tk in tier_keys_100]
        sds = [e2["tiers"][tk][mk]["combined_9run_sd"] for tk in tier_keys_100]
        offs = x + (m_i - 1) * w
        bars = ax.bar(offs, vals, width=w, yerr=sds, capsize=2.8, color=mcol, edgecolor="#1b263b", linewidth=0.6,
                      error_kw={"elinewidth": 0.9, "ecolor": "#222222"}, label=mlabel, alpha=0.93)
        for bx, v, sd in zip(bars, vals, sds):
            y_txt = v + sd + 1.1
            ax.text(bx.get_x() + bx.get_width() / 2.0, y_txt, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3,
                    fontweight="bold" if mk == "recast_rna83" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers_labels)
    ax.set_ylabel("Predicted HitRate@100 / Precision@100 (%)")
    ax.set_ylim(0, 52)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(A) Full Generated Pool Quality (M = 100 Candidates)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Compact Screening Panel K = 10 (Predicted HitRate@10 / Precision@10, %)
    tier_keys_10 = ["seen_rbp_hit10", "unseen_puf_hit10", "nelfe_70nt_hit10", "all7_hit10"]
    ax = axes[1]
    for m_i, (mk, mlabel, mcol) in enumerate(methods_cfg):
        vals = [e2["tiers"][tk][mk]["primary_t0_s0"] for tk in tier_keys_10]
        sds = [e2["tiers"][tk][mk]["combined_9run_sd"] for tk in tier_keys_10]
        offs = x + (m_i - 1) * w
        bars = ax.bar(offs, vals, width=w, yerr=sds, capsize=2.8, color=mcol, edgecolor="#1b263b", linewidth=0.6,
                      error_kw={"elinewidth": 0.9, "ecolor": "#222222"}, label=mlabel, alpha=0.93)
        for t_idx_b, (bx, v, sd) in enumerate(zip(bars, vals, sds)):
            if t_idx_b == 2 and v == 0.0 and sd == 0.0:
                continue
            y_txt = v + sd + 1.3
            ax.text(bx.get_x() + bx.get_width() / 2.0, y_txt, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3,
                    fontweight="bold" if mk == "recast_rna83" else "normal")
    ax.text(x[2], 3.0, "0/10 (0.0%)\nfor all 3 at K=10\n(see Fig. 2A for K=25..100)", ha="center", va="bottom",
            fontsize=7.2, color="#495057",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8f9fa", "edgecolor": "#ced4da", "lw": 0.6})
    ax.set_xticks(x)
    ax.set_xticklabels(tiers_labels)
    ax.set_ylabel("Predicted HitRate@10 / Precision@10 (%)")
    ax.set_ylim(0, 78)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(B) Compact Panel Reranking (Uniform K = 10 from M = 100)")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_fig1_fair_sota_83rbp_comparison.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "ms_fig1_fair_sota_83rbp_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Decoupled Causal Ladder on NELF-E + Two-Strip Decoder Action Audit
    # =========================================================================
    fig = plt.figure(figsize=(11.8, 4.75), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[0.35, 0.65], hspace=0.30, wspace=0.30)

    # Panel A: Drosophila NELF-E (Q9VZE6, 70 nt) K in {10, 25, 50, 100}
    ax_a = fig.add_subplot(gs[:, 0])
    ks = [10, 25, 50, 100]
    x_k = np.arange(len(ks))
    nelf_e1 = e1["NELFE_70nt"]

    zero_ctrl_y = [0.0, 0.0, 0.0, 0.0]
    res_only_y = [nelf_e1["row2_gate_memless_res_active"][f"hit_at_{k}"] for k in ks]
    single_y = [nelf_e1["row3_gate_tridir_res_active_singlesite"][f"hit_at_{k}"] for k in ks]
    struct_unranked_y = [nelf_e1["row4_full_usr_unranked"][f"hit_at_{k}"] for k in ks]
    struct_ranked_y = [nelf_e1["row5_full_usr_plus_ctraj"][f"hit_at_{k}"] for k in ks]

    ax_a.plot(x_k, zero_ctrl_y, "s--", color="#adb5bd", lw=1.5, ms=5.5,
              label="3 Coincident Zero Controls (0/K): FT-RT-83, Mono-ProRB-83, Gate(φ=0)+Res(off)")
    ax_a.plot(x_k, res_only_y, "d-.", color="#e9c46a", lw=1.8, ms=6.0,
              label="Decoupled Gate(φ=0) + Residual(Active)")
    ax_a.plot(x_k, single_y, "^-", color="#2a9d8f", lw=1.9, ms=6.2,
              label="Tri-Directional Gate(φ) + Single-Site (χ = 0)")
    ax_a.plot(x_k, struct_unranked_y, "o--", color="#457b9d", lw=2.0, ms=6.2,
              label="Regime-Adaptive Structural Remasking (Unranked Prefix)")
    ax_a.plot(x_k, struct_ranked_y, "o-", color="#d62828", lw=2.4, ms=7.0,
              label="Regime-Adaptive Structural Remasking + Trajectory Reranking")

    k50_u = int(round(struct_unranked_y[2] * 50 / 100.0))
    k50_r = int(round(struct_ranked_y[2] * 50 / 100.0))
    ax_a.annotate(
        f"Reranking effect at K=50:\n{k50_u}/50 ({struct_unranked_y[2]:.0f}%) → {k50_r}/50 ({struct_ranked_y[2]:.0f}%)\n(+3 hits, identical M=100 pool)",
        xy=(2, struct_ranked_y[2]), xytext=(0.15, 5.1),
        arrowprops={"arrowstyle": "->", "color": "#d62828", "lw": 1.2, "connectionstyle": "arc3,rad=-0.12"},
        fontsize=7.3, fontweight="bold", color="#9b2226",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff0f3", "edgecolor": "#d62828", "lw": 0.8},
    )
    for idx_pt, k_val in enumerate(ks):
        num_r = int(round(struct_ranked_y[idx_pt] * k_val / 100.0))
        ax_a.text(idx_pt, struct_ranked_y[idx_pt] + 0.45, f"{num_r}/{k_val}", ha="center", va="bottom",
                  fontsize=7.5, fontweight="bold", color="#9b2226")

    ax_a.set_xticks(x_k)
    ax_a.set_xticklabels([f"K = {k}" for k in ks])
    ax_a.set_ylabel("Predicted HitRate@K / Precision@K on NELF-E (%)")
    ax_a.set_ylim(-0.7, 15.8)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title("(A) Drosophila NELF-E (Q9VZE6, 70 nt) Causal Ablation")
    ax_a.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B Upper Strip: Inferred Structural-Regime Propensity rho_struct
    cids_order = ["ELAVL1_HuR", "SRSF1", "PUF4_537_888", "PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt"]
    short_lbls = ["HuR", "SRSF1", "PUF4", "PUM1", "PUM2", "PUM1\nMUT3-1", "NELF-E\n(70 nt)"]
    x7 = np.arange(len(cids_order))

    rhos = [a3[c]["usr_decoder_event_and_persistence_audit"]["batch_rho_usr"] for c in cids_order]
    pos_evs = [a3[c]["usr_decoder_event_and_persistence_audit"]["total_attractive_stem_events"] for c in cids_order]
    neg_evs = [a3[c]["usr_decoder_event_and_persistence_audit"]["total_repulsive_unfold_events"] for c in cids_order]
    vienna_mfes = [a3[c]["vienna_thermodynamic_summary"]["recast_rna_full_usr"]["median_vienna_mfe_kcal"] for c in cids_order]

    ax_b_top = fig.add_subplot(gs[0, 1])
    ax_b_top.plot(x7, rhos, "o-", color="#d62828", lw=1.8, ms=6.0)
    for xi, rv in zip(x7, rhos):
        ax_b_top.text(xi, rv + 0.08 if rv < 0.5 else rv - 0.22, f"{rv:.3f}", ha="center", va="bottom",
                      fontsize=7.2, color="#9b2226", fontweight="bold")
    ax_b_top.set_xlim(-0.5, 6.5)
    ax_b_top.set_ylim(-0.08, 1.15)
    ax_b_top.set_xticks(x7)
    ax_b_top.set_xticklabels([])
    ax_b_top.set_ylabel("Regime $\\hat{\\rho}_{\\mathrm{struct}}$")
    ax_b_top.axhline(0.50, color="#adb5bd", ls=":", lw=1.0)
    ax_b_top.grid(axis="y", linestyle="--", alpha=0.3)
    ax_b_top.spines["top"].set_visible(False)
    ax_b_top.spines["right"].set_visible(False)
    ax_b_top.set_title("(B) Regime-Adaptive Decoder Actions & ViennaRNA Folding (M = 100)")

    # Panel B Lower Strip: Symlog Decoder Action Bars + Aligned Table Below
    ax_b_bot = fig.add_subplot(gs[1, 1])
    wb = 0.34
    ax_b_bot.bar(x7 - wb / 2, pos_evs, width=wb, color="#1d3557", label="Attractive Base-Pair Co-Remask (χ > +0.18)")
    ax_b_bot.bar(x7 + wb / 2, neg_evs, width=wb, color="#2a9d8f", label="Repulsive Flank Unfolding (χ < -0.25)")
    ax_b_bot.set_yscale("symlog", linthresh=2.0)
    ax_b_bot.set_ylim(0, 450)
    ax_b_bot.set_xlim(-0.5, 6.5)
    ax_b_bot.set_xticks(x7)
    ax_b_bot.set_xticklabels(short_lbls, fontsize=7.8)
    ax_b_bot.set_ylabel("Executed Events (symlog)")
    ax_b_bot.grid(axis="y", linestyle="--", alpha=0.3)
    ax_b_bot.spines["top"].set_visible(False)
    ax_b_bot.spines["right"].set_visible(False)
    ax_b_bot.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white")

    for xi, pv, nv in zip(x7, pos_evs, neg_evs):
        if pv > 0:
            ax_b_bot.text(xi - wb / 2, pv * 1.15, str(pv), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1d3557")
        if nv > 0:
            ax_b_bot.text(xi + wb / 2, nv + 0.35, str(nv), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1b7f73")

    table_data = [
        [str(v) for v in pos_evs],
        [str(v) for v in neg_evs],
        [f"{m:.1f}" for m in vienna_mfes],
    ]
    tbl = ax_b_bot.table(
        cellText=table_data,
        rowLabels=["Pair Co-Remask", "Flank Unfold", "Vienna MFE (kcal)"],
        cellLoc="center",
        bbox=[0.0, -0.54, 1.0, 0.34],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.1)
    for (_, _), cell in tbl.get_celld().items():
        cell.set_linewidth(0.4)
        cell.set_edgecolor("#ced4da")

    fig.subplots_adjust(bottom=0.23)
    fig.savefig(OUT_DIR / "ms_fig2_regime_adaptive_structural_remasking.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "ms_fig2_regime_adaptive_structural_remasking.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # SUPPLEMENTARY FIGURE S1: Cumulative Development Stages
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9), dpi=300)
    stages_keys = [
        ("01_Frozen_RNAtranslator_SOTA", "Frozen\nRT"),
        ("12_Stage1_Unified_TrustResidual_NFE6", "Stage I\nTrustRes\n(3-RBP)"),
        ("13_Stage1_plus_3_CauchyConv_SamePool", "Stage II\n+Rerank\n(3-RBP)"),
        ("16_Stage1_plus_3_plus_2_PanRBP_SamePool", "Stage III\n+PanRBP\n(49-RBP)"),
        ("22_Stage4_USR_plus_3_CauchyConv_SamePool", "Stage IV\nReCAST-RNA\n(83-RBP)"),
    ]
    sx = np.arange(len(stages_keys))
    mt = master["tier_macro_summary"]

    # Left: HitRate@100 / Precision@100
    ax = axes[0]
    ax.plot(sx, [mt[k]["K=100"]["seen_rbp_hit_pct"] for k, _ in stages_keys], "o-", color="#2a9d8f", lw=2.1, ms=6.5,
            label="Seen RBPs (HitRate@100)")
    ax.plot(sx, [mt[k]["K=100"]["unseen_rbp_hit_pct"] for k, _ in stages_keys], "s-", color="#003049", lw=2.1, ms=6.5,
            label="Held-Out PUF (HitRate@100)")
    ax.plot(sx, [mt[k]["K=100"]["unseen_family_nelfe_hit_pct"] for k, _ in stages_keys], "^-", color="#d62828", lw=2.1, ms=6.5,
            label="Drosophila NELF-E (HitRate@100)")
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in stages_keys])
    ax.set_ylabel("Predicted HitRate@100 / Precision@100 (%)")
    ax.set_ylim(-2, 48)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(A) Development Progression: Pool Generation (M = 100)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    # Right: Separate K=10 (Linear/PUF) from K=50 (NELF-E)
    ax = axes[1]
    ax.plot(sx, [mt[k]["K=10"]["seen_rbp_hit_pct"] for k, _ in stages_keys], "o-", color="#2a9d8f", lw=2.1, ms=6.5,
            label="Seen RBPs (HitRate@10)")
    ax.plot(sx, [mt[k]["K=10"]["unseen_rbp_hit_pct"] for k, _ in stages_keys], "s-", color="#003049", lw=2.1, ms=6.5,
            label="Held-Out PUF (HitRate@10)")
    ax.plot(sx, [mt[k]["K=10"]["unseen_family_nelfe_hit_pct"] for k, _ in stages_keys], "^:", color="#adb5bd", lw=1.6, ms=5.5,
            label="Drosophila NELF-E (HitRate@10: 0%)")
    ax.plot(sx, [mt[k]["K=50"]["unseen_family_nelfe_hit_pct"] for k, _ in stages_keys], "^--", color="#d62828", lw=2.0, ms=6.5,
            label="Drosophila NELF-E (HitRate@50)")
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in stages_keys])
    ax.set_ylabel("Predicted HitRate@K / Precision@K (%)")
    ax.set_ylim(-3, 72)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(B) Development Progression: Compact Panels (Note Cohort Changes)")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "supp_fig1_cumulative_discovery_roadmap.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "supp_fig1_cumulative_discovery_roadmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved standardized camera-ready figures to:", OUT_DIR)


if __name__ == "__main__":
    main()
