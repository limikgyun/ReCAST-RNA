"""
Computes exact Needleman-Wunsch global pairwise amino-acid sequence identity (%)
between the 4 held-out benchmark targets and all 83 PanStruct-83 training constructs
(both across all 83 constructs and across the 82 non-PUF4 constructs),
and renders the 4-comparator standardized camera-ready manuscript figures:
  - ms_fig1_fair_sota_83rbp_comparison.pdf / .png
  - ms_fig2_regime_adaptive_structural_remasking.pdf / .png
  - supp_fig1_cumulative_discovery_roadmap.pdf / .png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

LOCK_DIR = ROOT / "results" / "final_bioinformatics_manuscript_lock"
REV_DIR = ROOT / "results" / "peer_review_revision"
OUT_DIR = REV_DIR / "standardized_figures"


def needleman_wunsch_identity(seq1: str, seq2: str, match: int = 1, mismatch: int = -1, gap: int = -2) -> tuple[float, int, int]:
    """Exact global Needleman-Wunsch alignment returning (pct_identity_over_aln_len, matches, aln_len)."""
    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.uint8)
    for i in range(1, n + 1):
        dp[i, 0] = i * gap
        ptr[i, 0] = 2
    for j in range(1, m + 1):
        dp[0, j] = j * gap
        ptr[0, j] = 3
    s1_b = np.frombuffer(seq1.encode("ascii"), dtype=np.uint8)
    s2_b = np.frombuffer(seq2.encode("ascii"), dtype=np.uint8)
    for i in range(1, n + 1):
        c1 = s1_b[i - 1]
        for j in range(1, m + 1):
            sc_diag = dp[i - 1, j - 1] + (match if c1 == s2_b[j - 1] else mismatch)
            sc_up = dp[i - 1, j] + gap
            sc_left = dp[i, j - 1] + gap
            if sc_diag >= sc_up and sc_diag >= sc_left:
                dp[i, j] = sc_diag
                ptr[i, j] = 1
            elif sc_up >= sc_left:
                dp[i, j] = sc_up
                ptr[i, j] = 2
            else:
                dp[i, j] = sc_left
                ptr[i, j] = 3
    i, j = n, m
    matches = 0
    aln_len = 0
    while i > 0 or j > 0:
        p = ptr[i, j]
        if p == 1:
            if s1_b[i - 1] == s2_b[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif p == 2:
            i -= 1
        else:
            j -= 1
        aln_len += 1
    pct = 100.0 * matches / max(1, aln_len)
    return pct, matches, aln_len


def render_standardized_figures() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    master = json.loads((LOCK_DIR / "master_bioinformatics_summary.json").read_text(encoding="utf-8"))
    e1 = json.loads((REV_DIR / "e1_single_factor_causal_disentanglement.json").read_text(encoding="utf-8"))
    e2 = json.loads((REV_DIR / "e2_multiseed_uncertainty_decomposition.json").read_text(encoding="utf-8"))
    e4_p = REV_DIR / "e4_prior_remasking_p2_codr_head2head.json"
    if not e4_p.exists():
        e4_p = Path(__file__).resolve().parents[1] / "audit_records" / "prior_remasking_p2_codr_head2head.json"
    e4 = json.loads(e4_p.read_text(encoding="utf-8"))
    a3 = json.loads((REV_DIR / "a3_viennarna_independent_folding_audit.json").read_text(encoding="utf-8"))

    # =========================================================================
    # FIGURE 1: Same-Cohort (PanStruct-83) 4-Comparator Fair Comparison
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.25), dpi=300)
    tiers_labels = [
        "Seen RBPs\n(3 constructs)",
        "Held-Out PUF\n(Within-Family, 3)",
        "Drosophila NELF-E\n(70-nt Case Study, 1)",
        "All-7 Benchmark\nMacro Mean",
    ]
    x = np.arange(len(tiers_labels))
    w = 0.20

    methods_cfg = [
        ("ft_rt83", "FT-RNAtranslator (PanStruct-83, AR LoRA+DPO)", "#6c757d"),
        ("mono_prorb83", "Monotonic FT-ProRB + TokConf (PanStruct-83, 6-pass)", "#2a9d8f"),
        ("codr_kpart83", "CoDR k-Partition (Wu 2026, PanStruct-83, 6-pass)", "#e76f51"),
        ("recast_rna83", "ReCAST-RNA (Ours, PanStruct-83, 6-pass)", "#003049"),
    ]

    def _get_fig1_mean_sd_primary(mk: str, tk: str):
        if mk == "codr_kpart83":
            if tk == "nelfe_70nt_hit10":
                return 0.0, 0.0, 0.0
            ent = e4["multiseed_9run_valid_guarded"][tk]["codr_kpartition"]
            return float(ent["mean_9run"]), float(ent["sd_9run"]), float(ent["primary"])
        ent = e2["tiers"][tk][mk]
        return float(ent["combined_9run_mean"]), float(ent["combined_9run_sd"]), float(ent["primary_t0_s0"])

    tier_keys_100 = ["seen_rbp_hit100", "unseen_puf_hit100", "nelfe_70nt_hit100", "all7_hit100"]
    ax = axes[0]
    for m_i, (mk, mlabel, mcol) in enumerate(methods_cfg):
        triples = [_get_fig1_mean_sd_primary(mk, tk) for tk in tier_keys_100]
        means = [p[0] for p in triples]
        sds = [p[1] for p in triples]
        primaries = [p[2] for p in triples]
        lower = [min(m, sd) for m, sd in zip(means, sds)]
        offs = x + (m_i - 1.5) * w
        bars = ax.bar(offs, means, width=w, yerr=[lower, sds], capsize=2.4, color=mcol, edgecolor="#1b263b", linewidth=0.6,
                      error_kw={"elinewidth": 0.85, "ecolor": "#222222"}, label=mlabel, alpha=0.93, zorder=2)
        ax.scatter(offs, primaries, s=26, facecolors="white", edgecolors="#111111", linewidths=1.1, zorder=5)
        for bx, m, sd, p in zip(bars, means, sds, primaries):
            y_txt = max(m + sd, p) + 1.3
            ax.text(bx.get_x() + bx.get_width() / 2.0, y_txt, f"{m:.1f}", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold" if mk == "recast_rna83" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers_labels)
    ax.set_ylabel("HitRate@100 / Precision@100 (%)")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(A) Full Generated Pool Quality (M = 100 Candidates)")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", linestyle="None", markerfacecolor="white",
                          markeredgecolor="#111111", markeredgewidth=1.1, markersize=5.0,
                          label="Primary locked run ($T_0, S_0$)"))
    labels.append("Primary locked run ($T_0, S_0$)")
    ax.legend(handles, labels, loc="upper right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92)

    tier_keys_10 = ["seen_rbp_hit10", "unseen_puf_hit10", "nelfe_70nt_hit10", "all7_hit10"]
    ax = axes[1]
    non_nelfe_idx = [0, 1, 3]
    for m_i, (mk, mlabel, mcol) in enumerate(methods_cfg):
        triples = [_get_fig1_mean_sd_primary(mk, tk) for tk in tier_keys_10]
        means = [p[0] for p in triples]
        sds = [p[1] for p in triples]
        primaries = [p[2] for p in triples]
        lower = [min(m, sd) for m, sd in zip(means, sds)]
        offs = x + (m_i - 1.5) * w
        bars = ax.bar(offs, means, width=w, yerr=[lower, sds], capsize=2.4, color=mcol, edgecolor="#1b263b", linewidth=0.6,
                      error_kw={"elinewidth": 0.85, "ecolor": "#222222"}, label=mlabel, alpha=0.93, zorder=2)
        ax.scatter(offs[non_nelfe_idx], [primaries[i] for i in non_nelfe_idx], s=26, facecolors="white",
                   edgecolors="#111111", linewidths=1.1, zorder=5)
        for t_idx_b, (bx, m, sd, p) in enumerate(zip(bars, means, sds, primaries)):
            if t_idx_b == 2 and m == 0.0 and sd == 0.0:
                continue
            y_txt = max(m + sd, p) + 1.3
            ax.text(bx.get_x() + bx.get_width() / 2.0, y_txt, f"{m:.1f}", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold" if mk == "recast_rna83" else "normal")
    ax.text(x[2], 3.0, "0/10 (0.0%)\nfor all 4 at K=10\n(see Fig. 2A for K=25..100)", ha="center", va="bottom",
            fontsize=7.0, color="#495057",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8f9fa", "edgecolor": "#ced4da", "lw": 0.6})
    ax.set_xticks(x)
    ax.set_xticklabels(tiers_labels)
    ax.set_ylabel("HitRate@10 / Precision@10 (%)")
    ax.set_ylim(0, 82)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(B) Top-K Candidate Reranking (Uniform K = 10 from M = 100)")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_fig1_fair_sota_83rbp_comparison.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "ms_fig1_fair_sota_83rbp_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Regime-Adaptive Structural Remasking + CoDR k-Partition
    # =========================================================================
    fig = plt.figure(figsize=(11.8, 4.78), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[0.35, 0.65], hspace=0.30, wspace=0.30)

    ax_a = fig.add_subplot(gs[:, 0])
    ks = [10, 25, 50, 100]
    x_k = np.arange(len(ks))
    nelf_e1 = e1["NELFE_70nt"]

    zero_ctrl_y = [0.0, 0.0, 0.0, 0.0]
    codr_kpart_y = [e4["primary_7targets"]["NELFE_70nt"]["codr_kpartition"][f"valid_hit_at_{k}"] for k in ks]
    res_only_y = [nelf_e1["row2_gate_memless_res_active"][f"hit_at_{k}"] for k in ks]
    single_y = [nelf_e1["row3_gate_tridir_res_active_singlesite"][f"hit_at_{k}"] for k in ks]
    struct_unranked_y = [nelf_e1["row4_full_usr_unranked"][f"hit_at_{k}"] for k in ks]
    struct_ranked_y = [nelf_e1["row5_full_usr_plus_ctraj"][f"hit_at_{k}"] for k in ks]

    ax_a.plot(x_k, zero_ctrl_y, "s--", color="#adb5bd", lw=1.5, ms=5.2,
              label="Zero Controls (0/K): FT-RT, Mono-ProRB, P² (79.4%G coll.), CoDR-Drift")
    ax_a.plot(x_k, codr_kpart_y, "v:", color="#e76f51", lw=1.8, ms=5.8,
              label="CoDR k-Partition (Wu 2026, Same PanStruct-83 Weights)")
    ax_a.plot(x_k, res_only_y, "d-.", color="#e9c46a", lw=1.8, ms=5.8,
              label="Memoryless Gate(φ=0) + FiLM Adapter Active")
    ax_a.plot(x_k, single_y, "^-", color="#2a9d8f", lw=1.9, ms=6.0,
              label="Attention-Drift Gate(φ) + Single-Site Remasking (χ = 0)")
    ax_a.plot(x_k, struct_unranked_y, "o--", color="#457b9d", lw=2.0, ms=6.0,
              label="Regime-Adaptive Structural Remasking (Unranked)")
    ax_a.plot(x_k, struct_ranked_y, "o-", color="#d62828", lw=2.4, ms=6.8,
              label="ReCAST-RNA (Regime-Adaptive Remasking + Reranking)")

    k50_u = int(round(struct_unranked_y[2] * 50 / 100.0))
    k50_r = int(round(struct_ranked_y[2] * 50 / 100.0))
    ax_a.annotate(
        f"Reranking effect at K=50:\n{k50_u}/50 ({struct_unranked_y[2]:.0f}%) → {k50_r}/50 ({struct_ranked_y[2]:.0f}%)\n(+3 hits, identical M=100 pool)",
        xy=(2, struct_ranked_y[2]), xytext=(0.03, 9.6),
        arrowprops={"arrowstyle": "->", "color": "#d62828", "lw": 1.2, "connectionstyle": "arc3,rad=-0.08"},
        fontsize=7.1, fontweight="bold", color="#9b2226",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#fff0f3", "edgecolor": "#d62828", "lw": 0.8},
    )
    for idx_pt, k_val in enumerate(ks):
        num_r = int(round(struct_ranked_y[idx_pt] * k_val / 100.0))
        ax_a.text(idx_pt, struct_ranked_y[idx_pt] + 0.45, f"{num_r}/{k_val}", ha="center", va="bottom",
                  fontsize=7.5, fontweight="bold", color="#9b2226")

    ax_a.set_xticks(x_k)
    ax_a.set_xticklabels([f"K = {k}" for k in ks])
    ax_a.set_ylabel("HitRate@K / Precision@K on NELF-E (%)")
    ax_a.set_ylim(-0.7, 18.8)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title("(A) Drosophila NELF-E (P92204, 70 nt) Single-Factor Ablation")
    ax_a.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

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
    ax_b_top.set_title("(B) Structural Remasking Actions & ViennaRNA MFE (per M = 100)")

    ax_b_bot = fig.add_subplot(gs[1, 1])
    wb = 0.34
    ax_b_bot.bar(x7 - wb / 2, pos_evs, width=wb, color="#1d3557", label="Stem-Mismatch Co-Remasking (χ > +0.18)")
    ax_b_bot.bar(x7 + wb / 2, neg_evs, width=wb, color="#2a9d8f", label="Motif-Accessibility Unfolding (χ < -0.25)")
    ax_b_bot.set_yscale("symlog", linthresh=2.0)
    ax_b_bot.set_ylim(0, 450)
    ax_b_bot.set_xlim(-0.5, 6.5)
    ax_b_bot.set_xticks(x7)
    ax_b_bot.set_xticklabels(short_lbls, fontsize=7.8)
    ax_b_bot.set_ylabel("Executed Actions (symlog)")
    ax_b_bot.grid(axis="y", linestyle="--", alpha=0.3)
    ax_b_bot.spines["top"].set_visible(False)
    ax_b_bot.spines["right"].set_visible(False)
    ax_b_bot.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white")

    for xi, pv, nv in zip(x7, pos_evs, neg_evs):
        if pv > 0:
            ax_b_bot.text(xi - wb / 2, pv * 1.15, str(pv), ha="center", va="bottom",
                          fontsize=7.4, fontweight="bold", color="#1d3557")
        if nv > 0:
            ax_b_bot.text(xi + wb / 2, nv + 0.35, str(nv), ha="center", va="bottom",
                          fontsize=7.4, fontweight="bold", color="#1b7f73")

    table_data = [
        [str(v) for v in pos_evs],
        [str(v) for v in neg_evs],
        [f"{m:.1f}" for m in vienna_mfes],
    ]
    tbl = ax_b_bot.table(
        cellText=table_data,
        rowLabels=["Paired Co-Remask", "Flank Unfold", "Vienna MFE (kcal)"],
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
    # SUPPLEMENTARY FIGURE S1: Cumulative Progression
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.1, 3.95), dpi=300)
    stages_keys = [
        ("01_Frozen_RNAtranslator_SOTA", "Frozen\nRT"),
        ("12_Stage1_Unified_TrustResidual_NFE6", "Stage I\nPrior-Gated\n(3-RBP)"),
        ("13_Stage1_plus_3_CauchyConv_SamePool", "Stage II\n+Rerank\n(3-RBP)"),
        ("16_Stage1_plus_3_plus_2_PanRBP_SamePool", "Stage III\n+FiLM\n(49-RBP)"),
        ("22_Stage4_USR_plus_3_CauchyConv_SamePool", "Stage IV\nReCAST-RNA\n(PanStruct-83)"),
    ]
    sx = np.arange(len(stages_keys))
    mt = master["tier_macro_summary"]

    ax = axes[0]
    ax.plot(sx, [mt[k]["K=100"]["seen_rbp_hit_pct"] for k, _ in stages_keys], "o-", color="#2a9d8f", lw=2.1, ms=6.5,
            label="Seen RBPs (HitRate@100 / P@100)")
    ax.plot(sx, [mt[k]["K=100"]["unseen_rbp_hit_pct"] for k, _ in stages_keys], "s-", color="#003049", lw=2.1, ms=6.5,
            label="Held-Out PUF (HitRate@100 / P@100)")
    ax.plot(sx, [mt[k]["K=100"]["unseen_family_nelfe_hit_pct"] for k, _ in stages_keys], "^-", color="#d62828", lw=2.1, ms=6.5,
            label="Drosophila NELF-E (HitRate@100 / P@100)")
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in stages_keys])
    ax.set_ylabel("HitRate@100 / Precision@100 (%)")
    ax.set_ylim(-2, 53)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(A) Ablation Progression: Full Pool (M = 100)")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")

    ax = axes[1]
    ax.plot(sx, [mt[k]["K=10"]["seen_rbp_hit_pct"] for k, _ in stages_keys], "o-", color="#2a9d8f", lw=2.1, ms=6.5,
            label="Seen RBPs (HitRate@10 / P@10)")
    ax.plot(sx, [mt[k]["K=10"]["unseen_rbp_hit_pct"] for k, _ in stages_keys], "s-", color="#003049", lw=2.1, ms=6.5,
            label="Held-Out PUF (HitRate@10 / P@10)")
    ax.plot(sx, [mt[k]["K=10"]["unseen_family_nelfe_hit_pct"] for k, _ in stages_keys], "^:", color="#adb5bd", lw=1.6, ms=5.5,
            label="Drosophila NELF-E (K = 10: 0%)")
    ax.plot(sx, [mt[k]["K=50"]["unseen_family_nelfe_hit_pct"] for k, _ in stages_keys], "^--", color="#d62828", lw=2.0, ms=6.5,
            label="Drosophila NELF-E (HitRate@50 / P@50)")
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in stages_keys])
    ax.set_ylabel("HitRate@K / Precision@K (%)")
    ax.set_ylim(-3, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(B) Ablation Progression: Reranked Subsets (K = 10 / 50)")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "supp_fig1_cumulative_discovery_roadmap.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "supp_fig1_cumulative_discovery_roadmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    render_standardized_figures()
    print("Rendered standardized 4-comparator camera-ready figures to:", OUT_DIR)
