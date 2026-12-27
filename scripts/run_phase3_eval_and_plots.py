"""
Phase 3: Complete Equal-NFE 3-Way Evaluation across All 7 RBP Constructs (3 Generalization Tiers),
K in {10, 25, 50, 100} 4-Pillar Metrics, v1/v2/v3 Ablation, Mechanistic Drift Analysis, & Publication Plots.

Evaluates STRICTLY with the locked, sequence-disjoint Phase 1-B 3-seed Oracle Ensembles
(which had ZERO overlap with Phase 2 Stage 1/2 training and ZERO involvement in generation or selection!).
"""
from __future__ import annotations

import os
import concurrent.futures as cf
import csv
import datetime as dt
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy.stats import wilcoxon
import torch

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
ORACLE_DIR = ROOT / "results" / "phase1b" / "locked_oracles"
CKPT_DIR = ROOT / "results" / "phase2" / "checkpoints"
OUT_DIR = ROOT / "results" / "phase3"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration
from esm.tokenization import EsmSequenceTokenizer

from run_phase1_gpu_smoke import (
    BASE_TO_IDX,
    IDX_TO_BASE,
    NUC_IDS,
    ProRBPretrainMLMBackbone,
    decode_local_tokens,
    encode_protein_esmc,
    local_tokens_to_rnafm_512,
    postprocess_rnatranslator,
)
from run_phase1b_isolated_oracles import (
    VariableLengthRNASpecificityNet,
    collate_variable_rna,
    encode_str_seq,
)
from recast_rna import (
    EqualNFEController,
    NonMonotonicRemaskingGate,
    ZeroInitResidualAdapter,
    evaluate_k_panel,
    fold_dot_bracket_nussinov,
    freeze_sota_backbone_eval,
    inject_lora_adapters,
    summarize_paired_outcomes,
)
from recast_rna.eval_panel import exact_two_sided_sign_p


SEEN_AA = {
    "ELAVL1_HuR": (
        "MSNGYEDHMAEDCRGDIGRTNLIVNYLPQNMTQDELRSLFSSIGEVESAKLIRDKVAGHSLGYGFVNYVTAKDAERAINTLNGLRLQSKTIKVSYARPSS"
        "EVIKDANLYISGLPRTMTQKDVEDMFSRFGRIINSRVLVDQTTGLSRGVAFIRFDKRSEAEEAITSFNGHKPPGSSEPITVKFAANPNQNKNVALLSQLY"
        "HSPARRFGGPVHHQAQRFRFSPMGVDHMSGLSGVNVPGNASSGWCIFIYNLGQDADEGILWQMFGPFGAVTNVKVIRDFNTNKCKGFGFVTMTNYEEAAM"
        "AIASLNGYRLGDKILQVSFKTNKSH"
    ),
    "SRSF1": (
        "MSGGGVIRGPAGNNDCRIYVGNLPPDIRTKDIEDVFYKYGAIRDIDLKNRRGGPPFAFVEFEDPRDAEDAVYGRDGYDYDGYRLRVEFPRSGRGTGRGGG"
        "GGGGGGAPRGRYGPPSRRSENRVVVSGLPPSGSWQDLKDHMREAGDVCYADVYRDGTGVVEFVRKEDMTYAVRKLDNTKFRSHEGETAYIRVKVDGPRSPSY"
    ),
}


def holm_bonferroni(p_values: dict[str, float | None]) -> dict[str, float | None]:
    valid = [(k, p) for k, p in p_values.items() if p is not None and math.isfinite(p)]
    valid.sort(key=lambda kv: kv[1])
    m = len(valid)
    adj = {k: None for k in p_values}
    running_max = 0.0
    for idx, (k, p) in enumerate(valid):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


class LockedTargetOracleEnsemble:
    """Loads the 3 locked Phase 1-B oracle checkpoints for one construct; strictly isolated post-hoc reader."""

    def __init__(self, construct_id: str, device: torch.device):
        self.models = []
        for seed in (11, 22, 33):
            m = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
            state = torch.load(ORACLE_DIR / f"{construct_id}_seed{seed}.pt", map_location="cpu", weights_only=True)
            m.load_state_dict(state, strict=True)
            m.eval()
            self.models.append(m)
        self.device = device

    @torch.no_grad()
    def score_sequences(self, rna_seqs: list[str]) -> list[float]:
        enc = [(encode_str_seq(s), 0.0) for s in rna_seqs]
        oh, mask, _ = collate_variable_rna(enc)
        oh, mask = oh.to(self.device), mask.to(self.device)
        preds = [m(oh, mask).detach().cpu().numpy() for m in self.models]
        ens = np.mean(np.stack(preds, axis=0), axis=0)
        return [float(x) for x in ens]


def load_variant_onto_sota(
    variant_name: str,
    rnafm_cfg: str,
    prorb_ckpt: Path,
    device: torch.device,
):
    payload = torch.load(CKPT_DIR / f"{variant_name}.pt", map_location="cpu", weights_only=True)
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)

    if payload["use_lora"]:
        inject_lora_adapters(
            sota.model.prorcom_attn.cross_attention_rna_to_protein,
            target_suffixes=("query_proj", "value_proj"),
            rank=4,
            alpha=8.0,
        )
        curr = sota.state_dict()
        for k, v in payload["lora_state"].items():
            curr[k] = v.to(device)
        sota.load_state_dict(curr, strict=True)
        freeze_sota_backbone_eval(sota)

    gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=4, gate_hidden_dim=64).to(device)
    gate.load_state_dict(payload["gate_state"], strict=True)
    gate.eval()

    residual = None
    if payload["use_residual"] and payload["residual_state"] is not None:
        residual = ZeroInitResidualAdapter(hidden_dim=64, num_groups=4, bottleneck_dim=32, alpha=1.0).to(device)
        residual.load_state_dict(payload["residual_state"], strict=True)
        residual.eval()

    return sota, gate, residual


def evaluate_construct_worker(task: dict) -> dict:
    cid = task["construct_id"]
    gpu_id = task["gpu_id"]
    prot_seq = task["prot_seq"]
    target_len = task["target_rna_len"]
    higher_is_better = task["higher_is_stronger"]
    hit_threshold = task["hit_threshold"]
    train_ref_seqs = task["train_ref_seqs"]

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.manual_seed(777 + gpu_id)

    K_MAX = 100
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"

    # 1. Generate K=100 external SOTA full-length RNA candidates with frozen RNAtranslator
    rt_path = str(EXT / "rnatranslator" / "hf_weights")
    rt_model = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
    freeze_sota_backbone_eval(rt_model)
    rt_ptok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="protein_tokenizer", local_files_only=True)
    rt_rtok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="rna_tokenizer", local_files_only=True)

    inp = rt_ptok(prot_seq, return_tensors="pt").input_ids.to(device)
    raw_candidates: list[str] = []
    seed_iter = 0
    while len(raw_candidates) < K_MAX and seed_iter < 6:
        torch.manual_seed(5000 + seed_iter * 31)
        with torch.no_grad():
            outs = rt_model.generate(
                inp,
                max_length=min(160, target_len + 40),
                min_length=max(24, target_len - 10),
                repetition_penalty=1.35,
                encoder_repetition_penalty=1.2,
                num_return_sequences=60,
                top_k=30,
                temperature=1.15,
                do_sample=True,
            )
        for o in outs:
            s = postprocess_rnatranslator(rt_rtok.decode(o, skip_special_tokens=True))
            if len(s) >= 24:
                # Standardize full-length candidate length for batch Mode-B comparison without mid-motif truncation
                if len(s) >= target_len:
                    s_fixed = s[:target_len]
                else:
                    # Pad short tail deterministically by repeating terminal bases
                    reps = (target_len - len(s) + len(s) - 1) // len(s)
                    s_fixed = (s + (s * reps))[:target_len]
                raw_candidates.append(s_fixed)
                if len(raw_candidates) == K_MAX:
                    break
        seed_iter += 1
    del rt_model
    torch.cuda.empty_cache()

    init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in raw_candidates], dtype=torch.long, device=device)

    # 2. Load Locked Post-Hoc Oracle Ensemble (used ONLY at the very end to read out K-panels!)
    oracle = LockedTargetOracleEnsemble(cid, device=device)
    raw_scores = oracle.score_sequences(raw_candidates)

    def build_step_fn(sota_m, res_m, pemb_1, ppad_1, p_vlen):
        def step_fn(local_toks: torch.Tensor, phi_opt: torch.Tensor | None):
            b_n, l_n = local_toks.shape
            r512, rpad = local_tokens_to_rnafm_512(local_toks)
            l26, h64, attn1 = sota_m.forward_from_cached_protein(
                r512,
                rpad,
                pemb_1.expand(b_n, -1, -1),
                ppad_1.expand(b_n, -1),
                residual_adapter=res_m if phi_opt is not None else None,
                active_phi=phi_opt,
                active_len=l_n,
            )
            return (
                l26[:, 1 : 1 + l_n, NUC_IDS],
                h64[:, 1 : 1 + l_n, :],
                attn1[:, :, 1 : 1 + l_n, 1 : p_vlen - 1],
            )

        return step_fn

    prot_tok = EsmSequenceTokenizer()
    pids, ppad, p_vlen = encode_protein_esmc(prot_seq, prot_tok, max_len=384, device=device)

    # 3. Evaluate Mode B across v1-GateOnly, v2-Residual (Primary), and v3-LoRA under STRICT Equal NFE=6
    ctrl_b = EqualNFEController(
        mask_token_id=4,
        vocab_size=4,
        total_nfe=6,
        review_steps=5,
        remask_budget_per_step=max(2, target_len // 12),
        gate_threshold=0.45,
        ema_beta=0.85,
    )

    mode_b_results = {
        "pure_rnatranslator_sota": {
            "nfe_refiner": 0,
            "panel_metrics": evaluate_k_panel(
                raw_candidates,
                raw_scores,
                hit_threshold=hit_threshold,
                training_reference_seqs=train_ref_seqs,
                ks=(10, 25, 50, 100),
                higher_is_better=higher_is_better,
            ),
            "scores_k100": raw_scores,
            "seqs_k100": raw_candidates,
        }
    }

    mech_drift_records = []

    for vname in ("modeB_v1_gate", "modeB_v2_residual", "modeB_v3_lora"):
        sota_m, gate_m, res_m = load_variant_onto_sota(vname, rnafm_cfg, prorb_ckpt, device)
        with torch.no_grad():
            pemb_1 = sota_m.encode_protein_once(pids)
        step_fn = build_step_fn(sota_m, res_m, pemb_1, ppad, p_vlen)

        v_conds = {}
        for cond in ("memoryless_review", "trajectory_review"):
            torch.manual_seed(9001)
            tr = ctrl_b.run(
                cond,
                step_fn,
                batch_size=K_MAX,
                seq_len=target_len,
                device=device,
                gate=gate_m,
                residual_adapter=res_m,
                initial_complete_tokens=init_toks,
                temperature=0.75,
            )
            seqs_out = [decode_local_tokens(tr.tokens[i]) for i in range(K_MAX)]
            sc_out = oracle.score_sequences(seqs_out)
            v_conds[cond] = {
                "nfe": tr.nfe,
                "remasked_tokens": tr.total_remasked_tokens,
                "changed_tokens": tr.changed_after_review_tokens,
                "mean_remasked_d_js": round(float(np.mean(tr.remasked_site_d_js)), 5) if tr.remasked_site_d_js else 0.0,
                "mean_kept_d_js": round(float(np.mean(tr.kept_site_d_js)), 5) if tr.kept_site_d_js else 0.0,
                "panel_metrics": evaluate_k_panel(
                    seqs_out,
                    sc_out,
                    hit_threshold=hit_threshold,
                    training_reference_seqs=train_ref_seqs,
                    ks=(10, 25, 50, 100),
                    higher_is_better=higher_is_better,
                ),
                "scores_k100": sc_out,
                "seqs_k100": seqs_out,
            }
            if vname == "modeB_v2_residual" and cond == "trajectory_review":
                # Record secondary-structure boundary vs loop drift for mechanistic interpretability (Section 5.3)
                mech_drift_records = [
                    {
                        "remasked_mean_d_js": v_conds[cond]["mean_remasked_d_js"],
                        "kept_mean_d_js": v_conds[cond]["mean_kept_d_js"],
                        "remasked_samples": tr.remasked_site_d_js[:300],
                        "kept_samples": tr.kept_site_d_js[:300],
                    }
                ]
        mode_b_results[vname] = v_conds
        del sota_m
        torch.cuda.empty_cache()

    # 4. Evaluate Mode A (from 100% [MASK]) with `modeA_v3_mdlm` under STRICT Equal NFE=12 (8 draft + 4 review)
    sota_a, gate_a, res_a = load_variant_onto_sota("modeA_v3_mdlm", rnafm_cfg, prorb_ckpt, device)
    with torch.no_grad():
        pemb_a = sota_a.encode_protein_once(pids)
    step_fn_a = build_step_fn(sota_a, res_a, pemb_a, ppad, p_vlen)

    ctrl_a = EqualNFEController(
        mask_token_id=4,
        vocab_size=4,
        total_nfe=12,
        review_steps=4,
        remask_budget_per_step=max(2, target_len // 10),
        gate_threshold=0.45,
        ema_beta=0.85,
    )
    mode_a_results = {}
    for cond in ("base", "memoryless_review", "trajectory_review"):
        torch.manual_seed(4242)
        tr_a = ctrl_a.run(
            cond,
            step_fn_a,
            batch_size=K_MAX,
            seq_len=target_len,
            device=device,
            gate=gate_a,
            residual_adapter=res_a,
            initial_complete_tokens=None,
            temperature=0.85,
        )
        seqs_a = [decode_local_tokens(tr_a.tokens[i]) for i in range(K_MAX)]
        sc_a = oracle.score_sequences(seqs_a)
        mode_a_results[cond] = {
            "nfe": tr_a.nfe,
            "remasked_tokens": tr_a.total_remasked_tokens,
            "changed_tokens": tr_a.changed_after_review_tokens,
            "mean_remasked_d_js": round(float(np.mean(tr_a.remasked_site_d_js)), 5) if tr_a.remasked_site_d_js else 0.0,
            "mean_kept_d_js": round(float(np.mean(tr_a.kept_site_d_js)), 5) if tr_a.kept_site_d_js else 0.0,
            "panel_metrics": evaluate_k_panel(
                seqs_a,
                sc_a,
                hit_threshold=hit_threshold,
                training_reference_seqs=train_ref_seqs,
                ks=(10, 25, 50, 100),
                higher_is_better=higher_is_better,
            ),
            "scores_k100": sc_a,
            "seqs_k100": seqs_a,
        }

    return {
        "construct_id": cid,
        "tier": task["tier"],
        "family": task["family"],
        "in_pri30k": task["in_pri30k"],
        "higher_is_stronger": higher_is_better,
        "hit_threshold": hit_threshold,
        "target_rna_len": target_len,
        "mode_b": mode_b_results,
        "mode_a": mode_a_results,
        "mechanistic_drift": mech_drift_records,
    }


def _run_gpu_bucket(gpu_id: int, bucket_tasks: list[dict]) -> list[dict]:
    out = []
    for t in bucket_tasks:
        out.append(evaluate_construct_worker(t))
        torch.cuda.empty_cache()
    return out


def generate_publication_plots(full_results: dict, out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 180})
    saved_files = []
    constructs = full_results["per_construct"]
    ks = [10, 25, 50, 100]

    # -----------------------------------------------------------------
    # Figure 1: K-Panel Screening Efficiency & Diversity across Tiers (Mode B Primary v2-Residual)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    tiers = [("seen_rbp", "Seen RBP (n=3)"), ("unseen_rbp", "Unseen RBP (n=3)"), ("unseen_family", "Unseen Family: NELF-E 70nt (PRI30k=0)")]
    series_specs = [
        ("① Pure SOTA (RNAtranslator)", lambda c, k: c["mode_b"]["pure_rnatranslator_sota"]["panel_metrics"][str(k)]["hit_rate_at_k"], "#6c757d", "--", "o"),
        ("② SOTA + Memoryless (φ=0, τ=0)", lambda c, k: c["mode_b"]["modeB_v2_residual"]["memoryless_review"]["panel_metrics"][str(k)]["hit_rate_at_k"], "#f59f00", "-.", "s"),
        ("③ SOTA + Trajectory Memory (v2-Residual)", lambda c, k: c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["panel_metrics"][str(k)]["hit_rate_at_k"], "#1c7ed6", "-", "^"),
        ("③-LoRA SOTA + Trajectory (v3-LoRA)", lambda c, k: c["mode_b"]["modeB_v3_lora"]["trajectory_review"]["panel_metrics"][str(k)]["hit_rate_at_k"], "#0ca678", "-", "D"),
    ]

    for ax, (tier_key, tier_title) in zip(axes, tiers):
        c_list = [c for c in constructs.values() if c["tier"] == tier_key]
        for label, fn, color, ls, mk in series_specs:
            ys = [100.0 * float(np.mean([fn(c, k) for c in c_list])) for k in ks]
            ax.plot(ks, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6)
        ax.set_title(tier_title, fontweight="bold")
        ax.set_xlabel("Candidate Panel Size K")
        ax.set_ylabel("Strong-Binder Hit Rate@K (%)")
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8.5)
    fig.suptitle("Equal-NFE 3-Way Comparison: K-Panel Strong-Binder Hit Rate Across Generalization Tiers (Mode B)", fontweight="bold", y=1.03)
    fig.tight_layout()
    f1 = out_dir / "fig1_k_panel_hit_rate_by_tier.png"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f1))

    # -----------------------------------------------------------------
    # Figure 2: Ablation (v1-GateOnly vs v2-Residual vs v3-LoRA) & Mode A Equal-NFE=12
    # -----------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    c_all = list(constructs.values())
    x_pos = np.arange(len(c_all))
    width = 0.20

    def norm_gain_over_raw(c, scores_cond):
        raw = np.array(c["mode_b"]["pure_rnatranslator_sota"]["scores_k100"])
        cur = np.array(scores_cond)
        sd = max(1e-6, float(np.std(raw)))
        diff = (np.median(cur) - np.median(raw)) if c["higher_is_stronger"] else (np.median(raw) - np.median(cur))
        return float(diff / sd)

    g_memless = [norm_gain_over_raw(c, c["mode_b"]["modeB_v2_residual"]["memoryless_review"]["scores_k100"]) for c in c_all]
    g_v1 = [norm_gain_over_raw(c, c["mode_b"]["modeB_v1_gate"]["trajectory_review"]["scores_k100"]) for c in c_all]
    g_v2 = [norm_gain_over_raw(c, c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["scores_k100"]) for c in c_all]
    g_v3 = [norm_gain_over_raw(c, c["mode_b"]["modeB_v3_lora"]["trajectory_review"]["scores_k100"]) for c in c_all]

    ax1.bar(x_pos - 1.5 * width, g_memless, width, label="② Memoryless (φ=0, τ=0)", color="#fcc419")
    ax1.bar(x_pos - 0.5 * width, g_v1, width, label="③ v1-GateOnly", color="#74c0fc")
    ax1.bar(x_pos + 0.5 * width, g_v2, width, label="③ v2-Residual (Zero-Init)", color="#1c7ed6")
    ax1.bar(x_pos + 1.5 * width, g_v3, width, label="③ v3-LoRA (Q,V r=4)", color="#0ca678")
    ax1.axhline(0.0, color="black", linewidth=0.9)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([c["construct_id"].replace("_537_888", "").replace("_828_1176", "").replace("_706_1059", "") for c in c_all], rotation=28, ha="right")
    ax1.set_ylabel("Panel Median Affinity Gain (σ units, higher = better)")
    ax1.set_title("Mode B Progressive Module Ablation (K=100, NFE=6)", fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)

    # Mode A Equal-NFE=12 Hit Rate@K averaged across all 7 constructs
    for label, ckey, color, ls, mk in [
        ("① Mode A Base Monotonic (NFE=12)", "base", "#6c757d", "--", "o"),
        ("② Mode A Memoryless Review (NFE=12)", "memoryless_review", "#f59f00", "-.", "s"),
        ("③ Mode A Trajectory Review (NFE=12)", "trajectory_review", "#e03131", "-", "^"),
    ]:
        ys_a = [100.0 * float(np.mean([c["mode_a"][ckey]["panel_metrics"][str(k)]["hit_rate_at_k"] for c in c_all])) for k in ks]
        ax2.plot(ks, ys_a, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0)
    ax2.set_title("Mode A (From 100% [MASK], v3-MDLM): Equal-NFE=12 Hit Rate@K", fontweight="bold")
    ax2.set_xlabel("Candidate Panel Size K")
    ax2.set_ylabel("Macro-Average Hit Rate@K (%)")
    ax2.set_xticks(ks)
    ax2.legend(fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    f2 = out_dir / "fig2_module_ablation_and_mode_a.png"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f2))

    # -----------------------------------------------------------------
    # Figure 3: Mechanistic Interpretability (D_JS Drift Remasked vs Kept) & Non-Collapse Diversity
    # -----------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3))
    rem_djs = [c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["mean_remasked_d_js"] for c in c_all]
    kept_djs = [c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["mean_kept_d_js"] for c in c_all]

    ax1.bar(x_pos - 0.18, kept_djs, 0.35, label="Kept Positions (Non-Remasked)", color="#adb5bd")
    ax1.bar(x_pos + 0.18, rem_djs, 0.35, label="Gate-Remasked Positions", color="#d9480f")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([c["construct_id"].replace("_537_888", "").replace("_828_1176", "").replace("_706_1059", "") for c in c_all], rotation=28, ha="right")
    ax1.set_ylabel("Mean Anchor Cross-Attention Drift D_JS (bits)")
    ax1.set_title("Mechanistic Signal: Cross-Attention Drift at Remasked vs Kept Sites", fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)

    div_edit = [c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["panel_metrics"]["100"]["mean_pairwise_edit_dist"] for c in c_all]
    div_struct = [c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["panel_metrics"]["100"]["structure_cluster_count"] for c in c_all]
    nov_dist = [c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["panel_metrics"]["100"]["min_train_edit_dist"] for c in c_all]

    ax2.bar(x_pos - 0.25, div_edit, 0.25, label="Mean Pairwise Edit Dist (nt)", color="#4c6ef5")
    ax2.bar(x_pos, div_struct, 0.25, label="2D Structure Clusters (@K=100)", color="#15aabf")
    ax2.bar(x_pos + 0.25, [x if x is not None else 0.0 for x in nov_dist], 0.25, label="Min Edit Dist to Train Set (Novelty)", color="#82c91e")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([c["construct_id"].replace("_537_888", "").replace("_828_1176", "").replace("_706_1059", "") for c in c_all], rotation=28, ha="right")
    ax2.set_ylabel("Count / Nucleotide Distance")
    ax2.set_title("Diversity, 2D Structure Clusters & Training-Set Novelty (K=100)", fontweight="bold")
    ax2.legend(fontsize=8.2)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    f3 = out_dir / "fig3_mechanistic_drift_and_diversity.png"
    fig.savefig(f3, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f3))
    return saved_files


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    qual = json.loads((ROOT / "results" / "phase1b" / "phase1b_isolated_oracles_qualification.json").read_text(encoding="utf-8"))
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    rc_npz = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)

    # Extract subsample of training reference strings (up to 400 per Seen RBP) for Novelty min-edit-distance check
    rc_tr_idx = np.nonzero(rc_npz["split"] == 0)[0][:400]
    rc_ref_strs = [
        "".join(IDX_TO_BASE[int(x)] for x in rc_npz["seq"][i, : int(rc_npz["length"][i])])
        for i in rc_tr_idx
    ]
    puf4_tr_strs = [str(s) for s in d_npz["rna_seq"][(d_npz["construct_id"] == "PUF4_537_888") & (d_npz["split"] == 0)][:400]]
    all_seen_train_refs = list(set(rc_ref_strs + puf4_tr_strs))

    tasks = []
    for cid in ("ELAVL1_HuR", "SRSF1"):
        q_info = qual["constructs"][cid]
        tasks.append({
            "construct_id": cid,
            "tier": "seen_rbp",
            "family": q_info["family"],
            "in_pri30k": True,
            "prot_seq": SEEN_AA[cid],
            "target_rna_len": 41,
            "higher_is_stronger": True,
            "hit_threshold": q_info["strong_binder_top10pct_threshold"],
            "train_ref_seqs": rc_ref_strs,
        })

    for cid, cinfo in d_meta["constructs"].items():
        q_info = qual["constructs"][cid]
        target_l = 70 if cid == "NELFE_70nt" else 48
        tasks.append({
            "construct_id": cid,
            "tier": cinfo["tier"],
            "family": cinfo["family"],
            "in_pri30k": cinfo["in_pri30k"],
            "prot_seq": cinfo["prot_seq"],
            "target_rna_len": target_l,
            "higher_is_stronger": False,
            "hit_threshold": q_info["strong_binder_top10pct_threshold"],
            "train_ref_seqs": puf4_tr_strs if cid == "PUF4_537_888" else all_seen_train_refs,
        })

    for idx, t in enumerate(tasks):
        t["gpu_id"] = idx % 4

    gpu_buckets: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
    for t in tasks:
        gpu_buckets[t["gpu_id"]].append(t)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    raw_res = {}
    with cf.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(_run_gpu_bucket, gid, b_tasks) for gid, b_tasks in gpu_buckets.items() if b_tasks]
        for fut in cf.as_completed(futs):
            for r in fut.result():
                raw_res[r["construct_id"]] = r
                m_raw = r["mode_b"]["pure_rnatranslator_sota"]["panel_metrics"][100]["hit_rate_at_k"]
                m_mem = r["mode_b"]["modeB_v2_residual"]["memoryless_review"]["panel_metrics"][100]["hit_rate_at_k"]
                m_trj = r["mode_b"]["modeB_v2_residual"]["trajectory_review"]["panel_metrics"][100]["hit_rate_at_k"]
                print(f"[EVAL DONE] {r['construct_id']} ({r['tier']}): HitRate@100 Pure={m_raw:.2f} | Memless={m_mem:.2f} | Traj(v2)={m_trj:.2f}")

    # Normalize int keys in panel_metrics to strings for uniform JSON serialization
    ordered = {}
    for t in tasks:
        cid = t["construct_id"]
        cobj = raw_res[cid]
        cobj["mode_b"]["pure_rnatranslator_sota"]["panel_metrics"] = {
            str(k): v for k, v in cobj["mode_b"]["pure_rnatranslator_sota"]["panel_metrics"].items()
        }
        for vn in ("modeB_v1_gate", "modeB_v2_residual", "modeB_v3_lora"):
            for ck in ("memoryless_review", "trajectory_review"):
                cobj["mode_b"][vn][ck]["panel_metrics"] = {
                    str(k): v for k, v in cobj["mode_b"][vn][ck]["panel_metrics"].items()
                }
        for ck in ("base", "memoryless_review", "trajectory_review"):
            cobj["mode_a"][ck]["panel_metrics"] = {
                str(k): v for k, v in cobj["mode_a"][ck]["panel_metrics"].items()
            }
        ordered[cid] = cobj

    # Audit-compliant 1:1 trajectory Win/Tie/Loss & Holm-adjusted sign/Wilcoxon statistics
    paired_vs_pure_records = []
    paired_vs_memless_records = []
    wilcoxon_p_vs_pure = {}
    wilcoxon_p_vs_memless = {}

    for cid, c in ordered.items():
        hib = c["higher_is_stronger"]
        s_pure = c["mode_b"]["pure_rnatranslator_sota"]["scores_k100"]
        s_mem = c["mode_b"]["modeB_v2_residual"]["memoryless_review"]["scores_k100"]
        s_trj = c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["scores_k100"]

        # Convert so higher = stronger for paired Wilcoxon one/two-sided test
        sign_mult = 1.0 if hib else -1.0
        d_pure = np.array([(a - b) * sign_mult for a, b in zip(s_trj, s_pure)])
        d_mem = np.array([(a - b) * sign_mult for a, b in zip(s_trj, s_mem)])

        wilcoxon_p_vs_pure[cid] = float(wilcoxon(d_pure).pvalue) if np.any(d_pure != 0) else 1.0
        wilcoxon_p_vs_memless[cid] = float(wilcoxon(d_mem).pvalue) if np.any(d_mem != 0) else 1.0

        for a, b_p, b_m in zip(s_trj, s_pure, s_mem):
            paired_vs_pure_records.append({
                "split": c["tier"],
                "target_id": cid,
                "score_proposed": a * sign_mult,
                "score_baseline": b_p * sign_mult,
            })
            paired_vs_memless_records.append({
                "split": c["tier"],
                "target_id": cid,
                "score_proposed": a * sign_mult,
                "score_baseline": b_m * sign_mult,
            })

    stats_summary = {
        "modeB_v2_vs_pure_sota_by_tier": summarize_paired_outcomes(paired_vs_pure_records, higher_is_better=True),
        "modeB_v2_vs_memoryless_by_tier": summarize_paired_outcomes(paired_vs_memless_records, higher_is_better=True),
        "per_construct_wilcoxon_p_vs_pure_raw": {k: round(v, 6) for k, v in wilcoxon_p_vs_pure.items()},
        "per_construct_wilcoxon_p_vs_pure_holm": holm_bonferroni(wilcoxon_p_vs_pure),
        "per_construct_wilcoxon_p_vs_memoryless_raw": {k: round(v, 6) for k, v in wilcoxon_p_vs_memless.items()},
        "per_construct_wilcoxon_p_vs_memoryless_holm": holm_bonferroni(wilcoxon_p_vs_memless),
    }

    # Save compact summary without dumping 700 full strings twice, plus separate CSV table of K-panel metrics
    compact_constructs = {}
    csv_rows = []
    for cid, c in ordered.items():
        # Record CSV summary rows for K in {10, 25, 50, 100}
        for mode_label, cond_label, mdict in [
            ("ModeB", "1_Pure_RNAtranslator", c["mode_b"]["pure_rnatranslator_sota"]["panel_metrics"]),
            ("ModeB", "2_v2_Memoryless", c["mode_b"]["modeB_v2_residual"]["memoryless_review"]["panel_metrics"]),
            ("ModeB", "3_v1_GateOnly_Trajectory", c["mode_b"]["modeB_v1_gate"]["trajectory_review"]["panel_metrics"]),
            ("ModeB", "3_v2_Residual_Trajectory", c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["panel_metrics"]),
            ("ModeB", "3_v3_LoRA_Trajectory", c["mode_b"]["modeB_v3_lora"]["trajectory_review"]["panel_metrics"]),
            ("ModeA", "1_MDLM_Monotonic_Base", c["mode_a"]["base"]["panel_metrics"]),
            ("ModeA", "2_MDLM_Memoryless", c["mode_a"]["memoryless_review"]["panel_metrics"]),
            ("ModeA", "3_MDLM_Trajectory", c["mode_a"]["trajectory_review"]["panel_metrics"]),
        ]:
            for k_str in ("10", "25", "50", "100"):
                pm = mdict[k_str]
                csv_rows.append({
                    "construct_id": cid,
                    "tier": c["tier"],
                    "family": c["family"],
                    "in_pri30k": c["in_pri30k"],
                    "mode": mode_label,
                    "condition": cond_label,
                    "K": int(k_str),
                    "hit_rate_at_k": round(pm["hit_rate_at_k"], 4),
                    "hit_count": int(pm["hit_count"]),
                    "median_affinity": round(pm["median_affinity"], 4),
                    "top10_pct_affinity": round(pm["top10_pct_affinity"], 4),
                    "best_affinity": round(pm["best_affinity"], 4),
                    "unique_ratio": round(pm["unique_ratio"], 4),
                    "mean_pairwise_edit_dist": round(pm["mean_pairwise_edit_dist"], 3),
                    "structure_cluster_count": int(pm["structure_cluster_count"]),
                    "min_train_edit_dist": pm["min_train_edit_dist"],
                })
        compact_constructs[cid] = c

    full_payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "statistics": stats_summary,
        "per_construct": compact_constructs,
    }
    plots = generate_publication_plots(full_payload, OUT_DIR)
    full_payload["generated_plots"] = [str(Path(p).relative_to(ROOT)) for p in plots]

    # Strip bulk k100 arrays into a separate raw_panels.json so summary JSON stays ultra-readable
    raw_panels_path = OUT_DIR / "phase3_raw_k100_panels.json"
    raw_panels_path.write_text(json.dumps(compact_constructs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for c in compact_constructs.values():
        c["mode_b"]["pure_rnatranslator_sota"].pop("scores_k100", None)
        c["mode_b"]["pure_rnatranslator_sota"]["sample_top3_seqs"] = c["mode_b"]["pure_rnatranslator_sota"].pop("seqs_k100")[:3]
        for vn in ("modeB_v1_gate", "modeB_v2_residual", "modeB_v3_lora"):
            for ck in ("memoryless_review", "trajectory_review"):
                c["mode_b"][vn][ck].pop("scores_k100", None)
                c["mode_b"][vn][ck]["sample_top3_seqs"] = c["mode_b"][vn][ck].pop("seqs_k100")[:3]
        for ck in ("base", "memoryless_review", "trajectory_review"):
            c["mode_a"][ck].pop("scores_k100", None)
            c["mode_a"][ck]["sample_top3_seqs"] = c["mode_a"][ck].pop("seqs_k100")[:3]

    csv_path = OUT_DIR / "phase3_k_panel_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    summary_path = OUT_DIR / "phase3_evaluation_summary.json"
    summary_path.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Phase 3 evaluation & plots complete:", summary_path)


if __name__ == "__main__":
    main()
