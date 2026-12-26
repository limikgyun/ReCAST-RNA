#!/usr/bin/env python3
"""
Step 3C: 4-GPU Live Online Trajectory Refinement & Comprehensive Evaluation Across All 68 Locked Targets.

Loads raw draft pools directly from `results/trackA_step2_multibase_pdb/multibase_raw_drafts_68targets.npz`
and locked 3-seed Step 1 target specificity oracles (`locked_oracles_v2/*.pt`, used STRICTLY post-selection!).

Evaluates (strictly zero-oracle during refinement & Top-K selection, equal NFE = 6):
  1) Scaling Law (`1x -> 2x -> 3x`, S=5 seeds) on MultiBase-100 across all 68 targets:
       DG+Role-MoE vs Dense-ParamMatched vs Role-MoE(No-DG/No-GroupDRO)
  2) Explicit Major-Clan LOCO (`loco_no_PUF`, `loco_no_KH`, `loco_no_CCCH`, 3 seeds each)
  3) Experiment 1: Paired Before-vs-After Universal Attachment Ledger (Base-1..4 x 68 targets x S=5 seeds)
       comparing Raw Base vs Raw+CompFilter (NFE=1) vs Base+ReCAST (Scale-3x DG+Role-MoE, NFE=6)
  4) Experiment 2: MultiBase-100 Iso-Budget Heterogeneous Draft Pool Synergy (4x25 = 100)
       + Adaptive per-base origin shares (linear vs structured) + NELFE_70nt rescue + Role-MoE routing audit
  5) C08 Pure Causal History-On vs History-Off Ablation (same weights, same drafts, equal NFE=6):
       S=5 full 68-target ledger (MultiBase-100 & Base-1) + S=5 x R=3 multi-rollout panel (20 representative targets)
  6) Mechanistic Step 2C->3 pass-by-pass pair_mismatch conflict reduction ledger
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT = ROOT / "external"
STEP1_DIR = ROOT / "results" / "trackA_step1_panrbp300"
ORACLE_DIR = STEP1_DIR / "locked_oracles_v2"
STEP2_DIR = ROOT / "results" / "trackA_step2_multibase_pdb"
STEP3_DIR = ROOT / "results" / "trackA_step3_dg_rolemoe"
CKPT_DIR = STEP3_DIR / "checkpoints"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor

from run_phase1_gpu_smoke import (
    BASE_TO_IDX,
    IDX_TO_BASE,
    NUC_IDS,
    ProRBPretrainMLMBackbone,
    encode_protein_esmc,
    local_tokens_to_rnafm_512,
)
from run_step2_multibase_draft_profiling import (
    VariableLengthRNASpecificityNet,
    comp_stats,
    seqs_to_onehot,
    struct_bin,
)
from recast_rna import (
    DenseParamMatchedResidualAdapter,
    NonMonotonicRemaskingGate,
    RoleMoEResidualAdapter,
    StructureCoupledEqualNFEController,
    TriDirectionalStructureTrajectoryMemory,
    compute_token_uncertainty,
    compute_vienna_bpp_batch,
    extract_top_contact_pocket_tokens,
    freeze_sota_backbone_eval,
    fuse_intramolecular_attention_with_bpp,
    select_convergent_diverse_panel,
)
from recast_rna.trajectory_compression import _robust_z
from recast_rna.trajectory_memory import js_divergence, normalized_distribution, shannon_entropy

BASES_ORDER = ("Base-1", "Base-2", "Base-3", "Base-4")
SEEDS_5 = (11, 22, 33, 44, 55)
SEEDS_3 = (11, 22, 33)
MAX_PROT_LEN = 384
TOP_K_POCKET = 12
MASK_ID = 4
TOTAL_NFE = 6
# Strictly target-agnostic universal RNA complexity thresholds (corpus-derived; zero oracle/target peeking)
UNIV_MAX_BASE_PCT = 55.0
UNIV_MAX_RUN = 6
UNIV_MIN_ENT_BITS = 1.60


def universal_comp_pass(seq: str) -> bool:
    max_pct, max_run, ent = comp_stats(seq)
    return (max_pct <= UNIV_MAX_BASE_PCT) and (max_run <= UNIV_MAX_RUN) and (ent >= UNIV_MIN_ENT_BITS)


def target_emp_comp_pass(seq: str, emp: dict) -> bool:
    max_pct, max_run, ent = comp_stats(seq)
    return (
        max_pct <= float(emp["emp_p99_max_base_pct"])
        and max_run <= int(emp["emp_p99_max_run"])
        and ent >= float(emp["emp_p01_entropy_bits"])
    )


def compute_ece(probs: np.ndarray, hits: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(hits[m].mean()) - float(probs[m].mean()))
    return float(ece)


def decode_tokens(toks: torch.Tensor) -> List[str]:
    arr = toks.detach().cpu().numpy()
    return ["".join(IDX_TO_BASE[int(x)] if 0 <= int(x) < 4 else "A" for x in row) for row in arr]


def encode_seqs(seqs: List[str], device: torch.device) -> torch.Tensor:
    arr = np.array([[BASE_TO_IDX[ch] for ch in s] for s in seqs], dtype=np.int64)
    return torch.from_numpy(arr).to(device=device, dtype=torch.long)


def load_step3_checkpoint(ckpt_path: Path, device: torch.device):
    pay = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=6, gate_hidden_dim=64).to(device)
    gate.load_state_dict(pay["gate_state"], strict=True)
    gate.eval()
    mt = pay["model_type"]
    if mt in ("dg_role_moe", "role_moe_no_dg"):
        res = RoleMoEResidualAdapter(use_dg=(mt == "dg_role_moe"), max_seen_prototypes=512).to(device)
    else:
        res = DenseParamMatchedResidualAdapter(dense_dim=int(pay["dense_dim"]), use_dg=False, max_seen_prototypes=512).to(device)
    res.load_state_dict(pay["residual_state"], strict=True)
    res.eval()
    return gate, res, pay


@torch.no_grad()
def forward_prorb_raw(
    sota: ProRBPretrainMLMBackbone,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    use_bf16: bool = True,
    chunk_b: int = 50,
):
    bsz, l_n = local_toks.shape
    if bsz > chunk_b:
        outs = [
            forward_prorb_raw(sota, local_toks[s : s + chunk_b], pemb_1, ppad_1, p_vlen, use_bf16=use_bf16, chunk_b=chunk_b)
            for s in range(0, bsz, chunk_b)
        ]
        return tuple(torch.cat([o[i] for o in outs], dim=0) for i in range(6))

    r512, rpad = local_tokens_to_rnafm_512(local_toks)
    if use_bf16:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_fm = sota.model.rna_model(r512, rpad, output_attentions=True)
    else:
        out_fm = sota.model.rna_model(r512, rpad, output_attentions=True)
    rna_raw = out_fm.last_hidden_state.to(torch.float32)
    fm_4 = torch.stack(
        [att[:, :, 1 : 1 + l_n, 1 : 1 + l_n].to(torch.float32).mean(dim=1) for att in out_fm.attentions[-4:]],
        dim=1,
    )
    del out_fm
    rna_self = sota.model.rna_norm(rna_raw)
    _, rna_emb, _, _, combo = sota.model.prorcom_attn(
        rna_self, pemb_1.expand(bsz, -1, -1), prot_pad=ppad_1.expand(bsz, -1), rna_pad=rpad
    )
    h_pure = rna_emb[:, 1 : 1 + l_n, :].to(torch.float32)
    pure_l4 = sota.rna_proj(h_pure)[..., NUC_IDS].to(torch.float32)
    attn_rr_cpx = combo[1][:, :, 1 : 1 + l_n, 1 : 1 + l_n].to(torch.float32)
    attn_rp = combo[2][:, :, 1 : 1 + l_n, 1 : p_vlen - 1].to(torch.float32)
    attn_pr = combo[3][:, :, 1 : p_vlen - 1, 1 : 1 + l_n].to(torch.float32)
    return h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4


@torch.no_grad()
def run_refinement_from_pass1(
    init_tokens: torch.Tensor,
    pass1_cache: dict,
    idx_slice: Optional[torch.Tensor],
    sota: ProRBPretrainMLMBackbone,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    esmc_1: torch.Tensor,
    gate: NonMonotonicRemaskingGate,
    residual,
    bpp_cache,
    condition: str,
    seed: int,
    use_bf16: bool = True,
    temperature: float = 0.75,
    chunk_b: int = 50,
    gate_threshold: float = 0.45,
) -> dict:
    """
    Runs 5 live online review passes (total_nfe = 6 exact) starting from cached Pass-1 backbone output.
    Eliminates masked-intermediate ViennaRNA SWIG cache misses by attenuating current unmasked BPP on
    masked rows/cols and recomputing ViennaRNA BPP ONLY on sequences modified after commit.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    def sl(x: torch.Tensor) -> torch.Tensor:
        return x if idx_slice is None else x[idx_slice]

    tokens = sl(init_tokens).clone()
    h_pure = sl(pass1_cache["h_pure"])
    pure_l4 = sl(pass1_cache["pure_l4"])
    attn_rp = sl(pass1_cache["attn_rp"])
    attn_pr = sl(pass1_cache["attn_pr"])
    attn_rr_cpx = sl(pass1_cache["attn_rr_cpx"])
    fm_4 = sl(pass1_cache["fm_4"])
    bpp_curr = sl(pass1_cache["bpp_sym"]).clone()
    bpp_p = sl(pass1_cache["bpp_p"]).clone()
    attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_curr)

    bsz, l_n = tokens.shape
    device = tokens.device
    use_history = condition != "memoryless_review"
    p_res = pemb_1[:, 1 : p_vlen - 1, :].to(torch.float32)
    p_sum = p_res.mean(dim=1).expand(bsz, -1)
    e_b = esmc_1.expand(bsz, -1)

    memory = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
    revision_counts = torch.zeros((bsz, l_n), dtype=torch.long, device=device)

    if use_history:
        memory.register_commits(attn_rp, attn_pr, attn_rr, tokens != MASK_ID, step_t=1)
    step_feats = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=tokens)
    u_feats, p1_max, _ = compute_token_uncertainty(pure_l4)
    rho_struct = residual.query_intrinsic_structural_rho(esmc_1, bpp_paired_opt=bpp_p)
    eff_budget = max(3, int(round((0.072 + 0.134 * rho_struct) * float(l_n))))
    mm_pass1 = float(step_feats.pair_mismatch.mean().item())

    prev_rp = attn_rp.detach()
    last_cauchy = torch.zeros(bsz, device=device)
    last_gate_conf = torch.zeros(bsz, device=device)
    last_adapted_lp = torch.zeros(bsz, device=device)
    router_acc = []
    total_remasked_tokens = 0
    gate_p90_acc = []

    from recast_rna.structure_coupled_memory import select_pair_linked_remask_positions, sample_with_pair_coherence

    nfe = 1
    for _ in range(TOTAL_NFE - 1):
        pre_unmasked_tokens = tokens.clone()
        is_unmasked = tokens != MASK_ID
        phi_eff, tau_eff = step_feats.masked_if_memoryless(use_history=use_history)
        gate_logits = gate(h_pure, u_feats, tau_eff, phi_eff)
        gate_probs = torch.sigmoid(gate_logits)
        gate_p90_acc.append(float(torch.quantile(gate_probs.reshape(-1), 0.90).item()))

        if use_history:
            pr_norm = normalized_distribution(attn_pr)
            s_int_live = torch.sigmoid(2.20 * (float(l_n) * pr_norm.mean(dim=(1, 2)) - 1.12))
            remask_sel, linked_pairs = select_pair_linked_remask_positions(
                gate_logits,
                is_unmasked=is_unmasked,
                revision_counts=revision_counts,
                tokens=tokens,
                pair_coupling=step_feats.pair_coupling,
                pair_mismatch=step_feats.pair_mismatch,
                budget_per_seq=eff_budget,
                threshold=gate_threshold,
                pair_coupling_threshold=0.042,
                rho_struct=rho_struct,
                interface_saliency=s_int_live,
                token_max_prob=p1_max,
                enable_occlusion_unfolding=True,
            )
        else:
            remask_sel = gate.select_remask_positions(
                gate_logits, is_unmasked=is_unmasked, revision_counts=revision_counts,
                budget_per_seq=eff_budget, threshold=gate_threshold,
            )
            linked_pairs = [[] for _ in range(bsz)]

        total_remasked_tokens += int(remask_sel.sum().item())
        tokens = tokens.masked_fill(remask_sel, MASK_ID)
        revision_counts = revision_counts + remask_sel.long()

        # Live forward pass (NFE += 1) with BPP attenuated on masked rows/cols (0 SWIG pf calls on 'N' strings)
        h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4 = forward_prorb_raw(
            sota, tokens, pemb_1, ppad_1, p_vlen, use_bf16=use_bf16, chunk_b=chunk_b
        )
        nfe += 1
        keep_f = (~remask_sel).to(bpp_curr.dtype)
        atten = 0.5 + 0.5 * (keep_f.unsqueeze(-1) * keep_f.unsqueeze(-2))
        bpp_masked = bpp_curr * atten
        attn_rr_masked = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_masked)

        memory.clear_remasked_anchors(remask_sel)
        sf_live = memory.peek_features(attn_rp, attn_pr, attn_rr_masked, step_t=nfe, tokens=tokens)
        phi_live = sf_live.phi if use_history else torch.zeros_like(sf_live.phi)
        pair_mm_live = sf_live.pair_mismatch if use_history else None
        pr_norm_l = normalized_distribution(attn_pr)
        s_int_l = torch.sigmoid(2.20 * (float(l_n) * pr_norm_l.mean(dim=(1, 2)) - 1.12))
        top_res, top_w = extract_top_contact_pocket_tokens(p_res, sf_live.recip_pocket_dist, top_k=TOP_K_POCKET)

        h_adapt = residual(
            h_pure, phi_live, prot_summary=p_sum, active_mask=remask_sel, esmc_summary=e_b,
            nonlocal_contact_dist=sf_live.nonlocal_contact_dist, pair_mismatch=pair_mm_live,
            bpp_paired=bpp_p, interface_saliency=s_int_l, top_res=top_res, top_weights=top_w,
        )
        logits_v = sota.rna_proj(h_adapt)[..., NUC_IDS].to(torch.float32)

        if getattr(residual, "last_router_probs", None) is not None:
            router_acc.append(residual.last_router_probs.mean(dim=(0, 1)).cpu().numpy())

        last_cauchy = js_divergence(attn_rp, prev_rp).mean(dim=(1, 2))
        prev_rp = attn_rp.detach()

        u_feats, p1_max, _ = compute_token_uncertainty(logits_v)
        now_masked = tokens == MASK_ID
        if use_history:
            _, pred = sample_with_pair_coherence(
                logits_v, now_masked=now_masked, linked_pairs=linked_pairs,
                temperature=temperature, pair_wc_bonus=1.35,
                pair_coupling_threshold=0.042, current_tokens=tokens,
            )
        else:
            probs_v = torch.softmax(logits_v / max(temperature, 0.15), dim=-1)
            pred = torch.multinomial(probs_v.reshape(-1, 4), 1).reshape(bsz, l_n)

        tokens = torch.where(now_masked, pred, tokens)
        # Recompute ViennaRNA BPP ONLY on sequences whose unmasked bases actually changed
        changed = (tokens != pre_unmasked_tokens).any(dim=-1)
        if bool(changed.any().item()):
            ch_idx = torch.nonzero(changed, as_tuple=False).squeeze(-1)
            bpp_new, bpp_p_new = compute_vienna_bpp_batch(tokens[ch_idx], mask_token_id=MASK_ID, cache=bpp_cache)
            bpp_curr[ch_idx] = bpp_new
            bpp_p[ch_idx] = bpp_p_new
        attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_curr)

        if use_history and now_masked.any():
            memory.register_commits(attn_rp, attn_pr, attn_rr, now_masked, step_t=nfe)
        step_feats = memory.peek_features(attn_rp, attn_pr, attn_rr, step_t=nfe, tokens=tokens)

        # Full-sequence adapted log-prob & terminal gate alarm (0 extra backbone NFE)
        h_full = residual(
            h_pure, phi_live, prot_summary=p_sum, active_mask=torch.ones((bsz, l_n), dtype=torch.bool, device=device),
            esmc_summary=e_b, nonlocal_contact_dist=step_feats.nonlocal_contact_dist,
            pair_mismatch=(step_feats.pair_mismatch if use_history else None),
            bpp_paired=bpp_p, interface_saliency=s_int_l, top_res=top_res, top_weights=top_w, constant_envelope=True,
        )
        full_l4 = sota.rna_proj(h_full)[..., NUC_IDS].to(torch.float32)
        tok_c = tokens.clamp(0, 3).unsqueeze(-1)
        last_adapted_lp = F.log_softmax(full_l4, dim=-1).gather(-1, tok_c).squeeze(-1).mean(dim=-1)
        u_post, _, _ = compute_token_uncertainty(full_l4)
        phi_p, tau_p = step_feats.masked_if_memoryless(use_history=use_history)
        last_gate_conf = torch.sigmoid(gate(h_pure, u_post, tau_p, phi_p)).mean(dim=-1)

    assert nfe == TOTAL_NFE
    term_attn_ent = shannon_entropy(attn_rp).mean(dim=(1, 2)).cpu().numpy().astype(np.float64)
    term_cauchy = last_cauchy.cpu().numpy().astype(np.float64)
    term_gconf = last_gate_conf.cpu().numpy().astype(np.float64)
    term_alp = last_adapted_lp.cpu().numpy().astype(np.float64)
    term_bpp_m = bpp_p.mean(dim=-1).cpu().numpy().astype(np.float64)
    term_mm = step_feats.pair_mismatch.mean(dim=-1).cpu().numpy().astype(np.float64)
    pr_sal = torch.sigmoid(2.20 * (float(l_n) * normalized_distribution(attn_pr).mean(dim=(1, 2)) - 1.12))
    loop_acc = (((1.0 - bpp_p) * pr_sal).sum(dim=-1) / pr_sal.sum(dim=-1).clamp_min(1e-6)).cpu().numpy().astype(np.float64)
    struct_score = (term_bpp_m - 0.50 * term_mm) if rho_struct >= 0.45 else loop_acc

    seqs = decode_tokens(tokens)
    return {
        "seqs": seqs,
        "adapted_lp": term_alp,
        "cauchy_djs": term_cauchy,
        "gate_conf": term_gconf,
        "attn_ent": term_attn_ent,
        "struct_score": struct_score,
        "bpp_mean": term_bpp_m,
        "mm_pass1": mm_pass1,
        "mm_pass6": float(term_mm.mean()),
        "rho_struct": float(rho_struct),
        "router_mean": np.mean(router_acc, axis=0).tolist() if router_acc else None,
        "mean_remasked_per_seq": float(total_remasked_tokens) / float(max(1, bsz)),
        "gate_prob_p90_mean": float(np.mean(gate_p90_acc)) if gate_p90_acc else 0.0,
        "n_nan": int((~np.isfinite(term_alp)).sum() + (~np.isfinite(term_cauchy)).sum()),
    }


def score_and_select_zero_oracle(seqs: List[str], refined_out: dict, idxs: Optional[List[int]] = None, k: int = 10) -> Tuple[List[int], List[str], np.ndarray]:
    if idxs is not None:
        sub_seqs = [seqs[i] for i in idxs]
        alp = refined_out["adapted_lp"][idxs]
        cdjs = refined_out["cauchy_djs"][idxs]
        gcf = refined_out["gate_conf"][idxs]
        ent = refined_out["attn_ent"][idxs]
        st = refined_out["struct_score"][idxs]
    else:
        sub_seqs = seqs
        alp = refined_out["adapted_lp"]
        cdjs = refined_out["cauchy_djs"]
        gcf = refined_out["gate_conf"]
        ent = refined_out["attn_ent"]
        st = refined_out["struct_score"]

    c_traj = (
        0.85 * _robust_z(alp)
        - 0.90 * _robust_z(cdjs)
        - 0.65 * _robust_z(gcf)
        - 0.55 * _robust_z(ent)
        + 0.45 * _robust_z(st)
    )
    pen = np.array([0.0 if universal_comp_pass(s) else -10.0 for s in sub_seqs], dtype=np.float64)
    util = c_traj + pen
    sel_local = select_convergent_diverse_panel(sub_seqs, util.tolist(), k=min(k, len(sub_seqs)), min_edit_ratio=0.16)
    sel_seqs = [sub_seqs[i] for i in sel_local]
    return sel_local, sel_seqs, util


def load_locked_oracle_models(cid: str, device: torch.device) -> List[nn.Module]:
    mdls = []
    for sd in (11, 22, 33):
        m = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
        m.load_state_dict(torch.load(ORACLE_DIR / f"{cid}_seed{sd}.pt", map_location=device, weights_only=True), strict=True)
        m.eval()
        mdls.append(m)
    return mdls


@torch.no_grad()
def eval_oracle_metrics(seqs: List[str], oracle_mdls: List[nn.Module], audit: dict, device: torch.device) -> dict:
    oh, mask = seqs_to_onehot(seqs, device)
    preds = [m(oh, mask).detach().cpu().numpy().astype(np.float64) for m in oracle_mdls]
    ens = np.mean(np.stack(preds, axis=0), axis=0)
    higher = bool(audit["higher_is_stronger"])
    cut = float(audit["primary_cutoff"])
    hits = (ens >= cut) if higher else (ens <= cut)
    sign = 1.0 if higher else -1.0
    pp = audit["platt_params"]
    z = ((sign * ens) - float(pp["val_mu"])) / max(1e-4, float(pp["val_sd"]))
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(float(pp["a"]) * z + float(pp["b"]), -30.0, 30.0)))
    emp_ok = np.array([target_emp_comp_pass(s, audit["emp_comp"]) for s in seqs], dtype=bool)
    return {
        "hit_rate": float(hits.mean()),
        "comp_valid_hit_rate": float((hits & emp_ok).mean()),
        "emp_comp_pass": float(emp_ok.mean()),
        "mean_p_cal": float(p_cal.mean()),
        "ece": compute_ece(p_cal, hits.astype(np.float64)),
        "unique_ratio": float(len(set(seqs)) / max(1, len(seqs))),
        "ens_raw_mean": float(ens.mean()),
    }


def eval_worker(args: tuple[int, list[dict], set[str], bool, float]) -> dict:
    gpu_id, targets, rep20_cids, use_bf16, gate_threshold = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from recast_rna.dg_role_moe import ViennaBPPCache
    bpp_cache = ViennaBPPCache(max_size=16384, temperature_c=25.0)

    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    # Load all non-LOCO + LOCO checkpoints onto this GPU once (44 * ~2MB = ~88 MB VRAM!)
    ckpts = {}
    for p in sorted(CKPT_DIR.glob("*.pt")):
        ckpts[p.stem] = load_step3_checkpoint(p, device)

    drafts_npz = np.load(STEP2_DIR / "multibase_raw_drafts_68targets.npz", allow_pickle=True)

    scaling_rows = []
    loco_rows = []
    exp1_rows = []
    exp2_rows = []
    c08_rows = []
    mech_rows = []
    router_records = []

    t_w0 = time.perf_counter()
    for ti, t in enumerate(targets):
        t_tgt0 = time.perf_counter()
        cid = t["construct_id"]
        role = t["role"]
        clan = t["pfam_clan"]
        parent_key = t["parent_key"]
        audit = t["audit"]
        oracle_mdls = load_locked_oracle_models(cid, device)

        # Build deduplicated union of Base-1..4 + MultiBase100
        base_seqs = {b: [str(s) for s in drafts_npz[f"{cid}__{b}__seqs"]] for b in BASES_ORDER}
        mb_seqs = [str(s) for s in drafts_npz[f"{cid}__MultiBase100__seqs"]]
        mb_srcs = [str(s) for s in drafts_npz[f"{cid}__MultiBase100__sources"]]
        union_seqs: List[str] = []
        s2i: Dict[str, int] = {}
        for b in BASES_ORDER:
            for s in base_seqs[b]:
                if s not in s2i:
                    s2i[s] = len(union_seqs)
                    union_seqs.append(s)
        for s in mb_seqs:
            if s not in s2i:
                s2i[s] = len(union_seqs)
                union_seqs.append(s)

        base_idx_map = {b: [s2i[s] for s in base_seqs[b]] for b in BASES_ORDER}
        mb_idx_list = [s2i[s] for s in mb_seqs]
        b1_idx_list = base_idx_map["Base-1"]
        mb_idx_t = torch.tensor(mb_idx_list, dtype=torch.long, device=device)
        b1_idx_t = torch.tensor(b1_idx_list, dtype=torch.long, device=device)

        # Encode target protein once
        pids, ppad, p_vlen = encode_protein_esmc(t["prot_seq"], prot_tok, max_len=MAX_PROT_LEN, device=device)
        with torch.no_grad():
            pemb_1 = sota.encode_protein_once(pids).to(torch.float32)
            emb_out = sota.model.prot_model.logits(
                _BatchedESMProteinTensor(sequence=pids),
                LogitsConfig(sequence=False, return_embeddings=True),
            )
            raw_e = emb_out.embeddings[0, 1 : p_vlen - 1, :].to(torch.float32)
            esmc_1 = torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1).unsqueeze(0)

        union_toks = encode_seqs(union_seqs, device)
        h1, l4_1, rp1, pr1, rr_cpx1, fm4_1 = forward_prorb_raw(
            sota, union_toks, pemb_1, ppad, p_vlen, use_bf16=use_bf16, chunk_b=50
        )
        bpp_sym1, bpp1 = compute_vienna_bpp_batch(union_toks, mask_token_id=MASK_ID, cache=bpp_cache)
        pass1_cache = {
            "h_pure": h1, "pure_l4": l4_1, "attn_rp": rp1, "attn_pr": pr1,
            "attn_rr_cpx": rr_cpx1, "fm_4": fm4_1, "bpp_sym": bpp_sym1, "bpp_p": bpp1,
        }

        # --- Raw Base & Raw+ZeroOracleCompFilter (NFE=1, 0 revisions) baselines ---
        p1_tok_c = union_toks.clamp(0, 3).unsqueeze(-1)
        p1_lp = F.log_softmax(l4_1, dim=-1).gather(-1, p1_tok_c).squeeze(-1).mean(dim=-1).cpu().numpy().astype(np.float64)
        p1_ent = shannon_entropy(rp1).mean(dim=(1, 2)).cpu().numpy().astype(np.float64)

        raw_mb_m = eval_oracle_metrics(mb_seqs[:10], oracle_mdls, audit, device)
        # Better raw zero-oracle baseline for each base: exact Step 2B top-10 by raw_scores
        raw_base_m = {}
        raw_filt_m = {}
        for b in BASES_ORDER:
            rs = np.asarray(drafts_npz[f"{cid}__{b}__raw_scores"], dtype=np.float64)
            ord_raw = np.argsort(-rs)[:10]
            raw_base_m[b] = eval_oracle_metrics([base_seqs[b][i] for i in ord_raw], oracle_mdls, audit, device)
            idxs = base_idx_map[b]
            sc_f = 0.85 * _robust_z(p1_lp[idxs]) - 0.55 * _robust_z(p1_ent[idxs])
            pen_f = np.array([0.0 if universal_comp_pass(base_seqs[b][k]) else -10.0 for k in range(100)], dtype=np.float64)
            sel_f = select_convergent_diverse_panel(base_seqs[b], (sc_f + pen_f).tolist(), k=10, min_edit_ratio=0.16)
            raw_filt_m[b] = eval_oracle_metrics([base_seqs[b][i] for i in sel_f], oracle_mdls, audit, device)

        # Stratified raw MultiBase100 baseline (3+3+2+2 matching Step 2B)
        mb_rs = np.asarray(drafts_npz[f"{cid}__MultiBase100__raw_scores"], dtype=np.float64)
        raw_mb_top = []
        for bs_name, q in (("Base-1", 3), ("Base-2", 3), ("Base-3", 2), ("Base-4", 2)):
            cand_i = [i for i, src in enumerate(mb_srcs) if src == bs_name]
            cand_i.sort(key=lambda i: -mb_rs[i])
            raw_mb_top.extend(cand_i[:q])
        raw_mb_m = eval_oracle_metrics([mb_seqs[i] for i in raw_mb_top], oracle_mdls, audit, device)

        # --- Flagship Scale-3x DG+Role-MoE (S=5 seeds) over FULL UNION (~383 seqs) ---
        # Simultaneously yields Experiment 1 (Base-1..4), Experiment 2 (MultiBase-100), Scaling 3x, and C08 History-On r=0!
        flag_refined_mb_cache = {}
        flag_b1_hit = []
        for sd in SEEDS_5:
            rid = f"dg_role_moe_3x_s{sd}"
            gate, res, _ = ckpts[rid]
            run_seed = 20263000 + t["global_idx"] * 37 + sd * 997
            out_u = run_refinement_from_pass1(
                union_toks, pass1_cache, None, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate, res, bpp_cache, condition="regime_adaptive_structural_review",
                seed=run_seed, use_bf16=use_bf16, chunk_b=50, gate_threshold=gate_threshold,
            )
            assert out_u["n_nan"] == 0, f"NaN in {cid} {rid}"
            if out_u["router_mean"] is not None:
                router_records.append({"construct_id": cid, "clan": clan, "rho_struct": out_u["rho_struct"], "probs": out_u["router_mean"]})
            mech_rows.append({
                "construct_id": cid, "role": role, "clan": clan, "seed": sd,
                "rho_struct": round(out_u["rho_struct"], 4),
                "mm_pass1": round(out_u["mm_pass1"], 5),
                "mm_pass6": round(out_u["mm_pass6"], 5),
                "mm_drop": round(out_u["mm_pass1"] - out_u["mm_pass6"], 5),
                "mean_remasked_per_seq": round(out_u["mean_remasked_per_seq"], 3),
                "gate_prob_p90_mean": round(out_u["gate_prob_p90_mean"], 4),
            })

            # Exp 1: Base-1..4 sliced from union
            for b in BASES_ORDER:
                bi = base_idx_map[b]
                sel_loc, sel_seqs, _ = score_and_select_zero_oracle(out_u["seqs"], out_u, idxs=bi, k=10)
                m10 = eval_oracle_metrics(sel_seqs, oracle_mdls, audit, device)
                if b == "Base-1":
                    flag_b1_hit.append(m10["hit_rate"])
                exp1_rows.append({
                    "construct_id": cid, "parent_key": parent_key, "role": role, "clan": clan,
                    "base": b, "seed": sd, "rho_struct": round(out_u["rho_struct"], 4),
                    "raw_hit10": round(raw_base_m[b]["hit_rate"], 4),
                    "raw_comp_hit10": round(raw_base_m[b]["comp_valid_hit_rate"], 4),
                    "raw_pcal10": round(raw_base_m[b]["mean_p_cal"], 4),
                    "raw_ece10": round(raw_base_m[b]["ece"], 4),
                    "raw_comppass10": round(raw_base_m[b]["emp_comp_pass"], 4),
                    "filt_hit10": round(raw_filt_m[b]["hit_rate"], 4),
                    "filt_comp_hit10": round(raw_filt_m[b]["comp_valid_hit_rate"], 4),
                    "recast_hit10": round(m10["hit_rate"], 4),
                    "recast_comp_hit10": round(m10["comp_valid_hit_rate"], 4),
                    "recast_pcal10": round(m10["mean_p_cal"], 4),
                    "recast_ece10": round(m10["ece"], 4),
                    "recast_comppass10": round(m10["emp_comp_pass"], 4),
                    "recast_uniq10": round(m10["unique_ratio"], 4),
                })

            # Exp 2 & Scaling 3x: MultiBase-100 sliced from union
            sel_mb, sel_mb_seqs, _ = score_and_select_zero_oracle(out_u["seqs"], out_u, idxs=mb_idx_list, k=10)
            m_mb = eval_oracle_metrics(sel_mb_seqs, oracle_mdls, audit, device)
            # Also K=25 secondary metric
            _, sel_mb_25, _ = score_and_select_zero_oracle(out_u["seqs"], out_u, idxs=mb_idx_list, k=25)
            m_mb25 = eval_oracle_metrics(sel_mb_25, oracle_mdls, audit, device)
            src_cnt = Counter(mb_srcs[i] for i in sel_mb)
            exp2_rows.append({
                "construct_id": cid, "parent_key": parent_key, "role": role, "clan": clan,
                "seed": sd, "rho_struct": round(out_u["rho_struct"], 4),
                "raw_mb_hit10": round(raw_mb_m["hit_rate"], 4),
                "raw_mb_comp_hit10": round(raw_mb_m["comp_valid_hit_rate"], 4),
                "mb_recast_hit10": round(m_mb["hit_rate"], 4),
                "mb_recast_comp_hit10": round(m_mb["comp_valid_hit_rate"], 4),
                "mb_recast_hit25": round(m_mb25["hit_rate"], 4),
                "mb_recast_pcal10": round(m_mb["mean_p_cal"], 4),
                "mb_recast_ece10": round(m_mb["ece"], 4),
                "mb_recast_comppass10": round(m_mb["emp_comp_pass"], 4),
                "share_base1": round(src_cnt["Base-1"] / 10.0, 3),
                "share_base2": round(src_cnt["Base-2"] / 10.0, 3),
                "share_base3": round(src_cnt["Base-3"] / 10.0, 3),
                "share_base4": round(src_cnt["Base-4"] / 10.0, 3),
                "mean_bpp_top10": round(float(np.mean([out_u["bpp_mean"][mb_idx_list[i]] for i in sel_mb])), 4),
            })
            scaling_rows.append({
                "construct_id": cid, "parent_key": parent_key, "role": role, "clan": clan,
                "model_type": "dg_role_moe", "scale": "3x", "seed": sd,
                "hit10": round(m_mb["hit_rate"], 4), "comp_hit10": round(m_mb["comp_valid_hit_rate"], 4),
                "hit25": round(m_mb25["hit_rate"], 4), "pcal10": round(m_mb["mean_p_cal"], 4),
                "ece10": round(m_mb["ece"], 4), "comppass10": round(m_mb["emp_comp_pass"], 4),
            })
            flag_refined_mb_cache[sd] = m_mb

        # --- Remaining Scaling Models on MultiBase-100 ---
        scale_jobs = []
        for sc in ("1x", "2x"):
            for sd in SEEDS_5:
                scale_jobs.append(("dg_role_moe", sc, sd))
        for sc in ("1x", "2x", "3x"):
            for sd in SEEDS_5:
                scale_jobs.append(("dense_param_matched", sc, sd))
        for sd in SEEDS_5:
            scale_jobs.append(("role_moe_no_dg", "3x", sd))

        for mt, sc, sd in scale_jobs:
            rid = f"{mt}_{sc}_s{sd}"
            gate, res, _ = ckpts[rid]
            run_seed = 20263000 + t["global_idx"] * 37 + sd * 997
            out_m = run_refinement_from_pass1(
                union_toks, pass1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate, res, bpp_cache, condition="regime_adaptive_structural_review",
                seed=run_seed, use_bf16=use_bf16, chunk_b=50, gate_threshold=gate_threshold,
            )
            _, sel_seqs, _ = score_and_select_zero_oracle(out_m["seqs"], out_m, idxs=None, k=10)
            m_mb = eval_oracle_metrics(sel_seqs, oracle_mdls, audit, device)
            _, sel_25, _ = score_and_select_zero_oracle(out_m["seqs"], out_m, idxs=None, k=25)
            m_mb25 = eval_oracle_metrics(sel_25, oracle_mdls, audit, device)
            scaling_rows.append({
                "construct_id": cid, "parent_key": parent_key, "role": role, "clan": clan,
                "model_type": mt, "scale": sc, "seed": sd,
                "hit10": round(m_mb["hit_rate"], 4), "comp_hit10": round(m_mb["comp_valid_hit_rate"], 4),
                "hit25": round(m_mb25["hit_rate"], 4), "pcal10": round(m_mb["mean_p_cal"], 4),
                "ece10": round(m_mb["ece"], 4), "comppass10": round(m_mb["emp_comp_pass"], 4),
            })

        # --- Explicit Major-Clan LOCO (only on PUF / KH / CCCH targets) ---
        if clan in ("PUF", "KH", "CCCH"):
            for sd in SEEDS_3:
                rid = f"loco_no_{clan}_3x_s{sd}"
                gate, res, _ = ckpts[rid]
                run_seed = 20263000 + t["global_idx"] * 37 + sd * 997
                out_l = run_refinement_from_pass1(
                    union_toks, pass1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1,
                    gate, res, bpp_cache, condition="regime_adaptive_structural_review",
                    seed=run_seed, use_bf16=use_bf16, chunk_b=50, gate_threshold=gate_threshold,
                )
                _, sel_l, _ = score_and_select_zero_oracle(out_l["seqs"], out_l, idxs=None, k=10)
                m_l = eval_oracle_metrics(sel_l, oracle_mdls, audit, device)
                loco_rows.append({
                    "construct_id": cid, "role": role, "clan": clan, "seed": sd,
                    "raw_mb_hit10": round(raw_mb_m["hit_rate"], 4),
                    "loco_hit10": round(m_l["hit_rate"], 4),
                    "loco_comp_hit10": round(m_l["comp_valid_hit_rate"], 4),
                    "loco_pcal10": round(m_l["mean_p_cal"], 4),
                    "loco_ece10": round(m_l["ece"], 4),
                })

        # --- C08 Pure Causal History-On vs History-Off (equal NFE=6, identical weights & drafts) ---
        n_rollouts = 3 if (cid in rep20_cids) else 1
        for sd_i, sd in enumerate(SEEDS_5):
            gate, res, _ = ckpts[f"dg_role_moe_3x_s{sd}"]
            for r in range(n_rollouts):
                rseed = 20263000 + t["global_idx"] * 37 + sd * 997 + r * 5003
                # MultiBase-100 History-On (r=0 already computed in flag_refined_mb_cache!)
                if r == 0:
                    m_on = flag_refined_mb_cache[sd]
                else:
                    out_on = run_refinement_from_pass1(
                        union_toks, pass1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1,
                        gate, res, bpp_cache, condition="regime_adaptive_structural_review",
                        seed=rseed, use_bf16=use_bf16, chunk_b=50, gate_threshold=gate_threshold,
                    )
                    _, sq_on, _ = score_and_select_zero_oracle(out_on["seqs"], out_on, idxs=None, k=10)
                    m_on = eval_oracle_metrics(sq_on, oracle_mdls, audit, device)
                out_off = run_refinement_from_pass1(
                    union_toks, pass1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1,
                    gate, res, bpp_cache, condition="memoryless_review",
                    seed=rseed, use_bf16=use_bf16, chunk_b=50, gate_threshold=gate_threshold,
                )
                _, sq_off, _ = score_and_select_zero_oracle(out_off["seqs"], out_off, idxs=None, k=10)
                m_off = eval_oracle_metrics(sq_off, oracle_mdls, audit, device)
                c08_rows.append({
                    "construct_id": cid, "role": role, "clan": clan, "pool": "MultiBase-100",
                    "seed": sd, "rollout": r, "in_rep20": int(cid in rep20_cids),
                    "hist_on_hit10": round(m_on["hit_rate"], 4),
                    "hist_off_hit10": round(m_off["hit_rate"], 4),
                    "delta_hit10": round(m_on["hit_rate"] - m_off["hit_rate"], 4),
                    "hist_on_comp_hit10": round(m_on["comp_valid_hit_rate"], 4),
                    "hist_off_comp_hit10": round(m_off["comp_valid_hit_rate"], 4),
                    "hist_on_pcal10": round(m_on["mean_p_cal"], 4),
                    "hist_off_pcal10": round(m_off["mean_p_cal"], 4),
                })

            # Base-1 History-On (already computed) vs History-Off (r=0 across all 68 targets)
            out_off_b1 = run_refinement_from_pass1(
                union_toks, pass1_cache, b1_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate, res, bpp_cache, condition="memoryless_review",
                seed=20263000 + t["global_idx"] * 37 + sd * 997, use_bf16=use_bf16, chunk_b=50, gate_threshold=gate_threshold,
            )
            _, sq_off_b1, _ = score_and_select_zero_oracle(out_off_b1["seqs"], out_off_b1, idxs=None, k=10)
            m_off_b1 = eval_oracle_metrics(sq_off_b1, oracle_mdls, audit, device)
            c08_rows.append({
                "construct_id": cid, "role": role, "clan": clan, "pool": "Base-1",
                "seed": sd, "rollout": 0, "in_rep20": int(cid in rep20_cids),
                "hist_on_hit10": round(flag_b1_hit[sd_i], 4),
                "hist_off_hit10": round(m_off_b1["hit_rate"], 4),
                "delta_hit10": round(flag_b1_hit[sd_i] - m_off_b1["hit_rate"], 4),
                "hist_on_comp_hit10": "",
                "hist_off_comp_hit10": "",
                "hist_on_pcal10": "",
                "hist_off_pcal10": "",
            })

        print(f"[Eval GPU {gpu_id}] ({ti+1}/{len(targets)}) {cid} [{role}/{clan}] done in {time.perf_counter()-t_tgt0:.1f}s (total {time.perf_counter()-t_w0:.1f}s)", flush=True)

    return {
        "scaling": scaling_rows, "loco": loco_rows, "exp1": exp1_rows,
        "exp2": exp2_rows, "c08": c08_rows, "mech": mech_rows, "router": router_records,
    }


def _safe_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(d, 0.0):
        return 1.0
    try:
        return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    use_bf16 = True
    is_smoke = "--smoke" in sys.argv
    gate_threshold = 0.45
    for idx_a, arg in enumerate(sys.argv):
        if arg == "--gate-threshold" and idx_a + 1 < len(sys.argv):
            gate_threshold = float(sys.argv[idx_a + 1])

    cat = json.loads((ROOT / "datasets" / "panrbp_v2" / "panrbp300_catalog.json").read_text(encoding="utf-8"))
    cat_by_cid = {r["construct_id"]: r for r in cat}
    aud_all = json.loads((STEP1_DIR / "all_candidate_oracles_audit.json").read_text(encoding="utf-8"))
    qual = [r for r in aud_all if r.get("qualified_with_v1_nelfe_caveat")]
    assert len(qual) == 68, f"Expected 68 qualified targets, got {len(qual)}"

    targets = []
    for gi, qa in enumerate(qual):
        cid = qa["construct_id"]
        cm = cat_by_cid[cid]
        targets.append({
            "global_idx": gi, "construct_id": cid, "role": qa["role"], "pfam_clan": qa["pfam_clan"],
            "parent_key": qa["parent_key"], "prot_seq": cm["prot_seq"], "audit": qa,
        })

    if is_smoke:
        smoke_names = ("ELAVL1_HuR", "PUM1_828_1176", "NELFE_70nt")
        smoke_tgts = [t for t in targets if t["construct_id"] in smoke_names]
        print(f"=== Step 3C-SMOKE: {len(smoke_tgts)} targets on GPU 0, gate_threshold={gate_threshold}, bf16={use_bf16} ===", flush=True)
        res = eval_worker((0, smoke_tgts, set(), use_bf16, gate_threshold))
        for nm in smoke_names:
            e2 = [r for r in res["exp2"] if r["construct_id"] == nm]
            mc = [r for r in res["mech"] if r["construct_id"] == nm]
            c8 = [r for r in res["c08"] if r["construct_id"] == nm and r["pool"] == "MultiBase-100"]
            if e2:
                print(
                    f"SMOKE {nm}: raw_mb={100*e2[0]['raw_mb_hit10']:.1f}% | "
                    f"recast_mb={100*np.mean([r['mb_recast_hit10'] for r in e2]):.1f}% | "
                    f"hist_off={100*np.mean([r['hist_off_hit10'] for r in c8]):.1f}% | "
                    f"remasked/seq={np.mean([r['mean_remasked_per_seq'] for r in mc]):.2f} | "
                    f"gate_p90={np.mean([r['gate_prob_p90_mean'] for r in mc]):.4f} | "
                    f"mm_drop={np.mean([r['mm_drop'] for r in mc]):.5f}",
                    flush=True,
                )
        print(f"=== SMOKE DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)
        return

    # Balanced 20-target representative panel for 5x3=15 multi-rollout C08
    must_have = ["ELAVL1_HuR", "SRSF1", "PUF4_537_888", "PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt"]
    rep20 = set(x for x in must_have if any(t["construct_id"] == x for t in targets))
    for role_name, quota in (("Eval_Tier1_Seen", 3), ("Eval_Tier2A", 4), ("Eval_Tier2B_CrossAssay", 2), ("Eval_Tier3", 5)):
        cands = [t["construct_id"] for t in targets if t["role"] == role_name and t["construct_id"] not in rep20]
        for c in cands[:quota]:
            if len(rep20) < 20:
                rep20.add(c)
    print(f"=== Step 3C Evaluation Start: {len(targets)} locked targets, rep20={len(rep20)}, gate_threshold={gate_threshold}, bf16={use_bf16} ===", flush=True)

    mp.set_start_method("spawn", force=True)
    shards = [targets[g::4] for g in range(4)]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        res_list = list(ex.map(eval_worker, [(g, shards[g], rep20, use_bf16, gate_threshold) for g in range(4)]))

    scaling_rows = [r for x in res_list for r in x["scaling"]]
    loco_rows = [r for x in res_list for r in x["loco"]]
    exp1_rows = [r for x in res_list for r in x["exp1"]]
    exp2_rows = [r for x in res_list for r in x["exp2"]]
    c08_rows = [r for x in res_list for r in x["c08"]]
    mech_rows = [r for x in res_list for r in x["mech"]]
    router_recs = [r for x in res_list for r in x["router"]]

    # Write detailed ledgers
    _write_csv(STEP3_DIR / "scaling_curve_per_target.csv", scaling_rows)
    _write_csv(STEP3_DIR / "loco_major_clans_summary.csv", loco_rows)
    _write_csv(STEP3_DIR / "exp1_universal_attachment_ledger.csv", exp1_rows)
    _write_csv(STEP3_DIR / "exp2_multibase_synergy_ledger.csv", exp2_rows)
    _write_csv(STEP3_DIR / "c08_causal_history_on_vs_off.csv", c08_rows)

    # Aggregate 1: Scaling curve summary across tiers
    tiers = ("All_68", "Eval_Tier1_Seen", "Eval_Tier2A", "Eval_Tier2B_CrossAssay", "Eval_Tier3")
    sc_summary = []
    sc_configs = [
        ("dg_role_moe", "1x"), ("dg_role_moe", "2x"), ("dg_role_moe", "3x"),
        ("dense_param_matched", "1x"), ("dense_param_matched", "2x"), ("dense_param_matched", "3x"),
        ("role_moe_no_dg", "3x"),
    ]
    for mt, sc in sc_configs:
        for tr in tiers:
            sub = [r for r in scaling_rows if r["model_type"] == mt and r["scale"] == sc and (tr == "All_68" or r["role"] == tr)]
            by_t = defaultdict(list)
            for r in sub:
                by_t[r["construct_id"]].append(r)
            t_hit = [float(np.mean([x["hit10"] for x in vs])) for vs in by_t.values()]
            t_chit = [float(np.mean([x["comp_hit10"] for x in vs])) for vs in by_t.values()]
            t_hit25 = [float(np.mean([x["hit25"] for x in vs])) for vs in by_t.values()]
            t_pcal = [float(np.mean([x["pcal10"] for x in vs])) for vs in by_t.values()]
            t_ece = [float(np.mean([x["ece10"] for x in vs])) for vs in by_t.values()]
            # Seed-level mean SD across 5 seeds
            sd_means = [float(np.mean([r["hit10"] for r in sub if r["seed"] == sd])) for sd in SEEDS_5]
            sc_summary.append({
                "model_type": mt, "scale": sc, "tier": tr, "n_targets": len(by_t),
                "hit10_mean_pct": round(100.0 * float(np.mean(t_hit)), 2),
                "hit10_seed_sd_pp": round(100.0 * float(np.std(sd_means)), 2),
                "comp_hit10_mean_pct": round(100.0 * float(np.mean(t_chit)), 2),
                "hit25_mean_pct": round(100.0 * float(np.mean(t_hit25)), 2),
                "pcal10_mean": round(float(np.mean(t_pcal)), 4),
                "ece10_mean": round(float(np.mean(t_ece)), 4),
            })
    _write_csv(STEP3_DIR / "scaling_curve_summary.csv", sc_summary)

    # Paired Wilcoxon tests for scaling
    def _tgt_means_sc(mt, sc, role=None):
        d = defaultdict(list)
        for r in scaling_rows:
            if r["model_type"] == mt and r["scale"] == sc and (role is None or r["role"] == role):
                d[r["construct_id"]].append(r["hit10"])
        ks = sorted(d.keys())
        return ks, np.array([np.mean(d[k]) for k in ks], dtype=np.float64)

    _, m_moe3 = _tgt_means_sc("dg_role_moe", "3x")
    _, m_moe1 = _tgt_means_sc("dg_role_moe", "1x")
    _, m_den3 = _tgt_means_sc("dense_param_matched", "3x")
    _, m_nodg3 = _tgt_means_sc("role_moe_no_dg", "3x")
    _, m_moe3_t3 = _tgt_means_sc("dg_role_moe", "3x", "Eval_Tier3")
    _, m_den3_t3 = _tgt_means_sc("dense_param_matched", "3x", "Eval_Tier3")
    scaling_tests = {
        "moe3_vs_dense3_all68_delta_pp": round(100.0 * float((m_moe3 - m_den3).mean()), 2),
        "moe3_vs_dense3_all68_wilcoxon_p": round(_safe_wilcoxon_p(m_moe3, m_den3), 5),
        "moe3_vs_moe1_all68_delta_pp": round(100.0 * float((m_moe3 - m_moe1).mean()), 2),
        "moe3_vs_moe1_all68_wilcoxon_p": round(_safe_wilcoxon_p(m_moe3, m_moe1), 5),
        "moe3_vs_nodg3_all68_delta_pp": round(100.0 * float((m_moe3 - m_nodg3).mean()), 2),
        "moe3_vs_nodg3_all68_wilcoxon_p": round(_safe_wilcoxon_p(m_moe3, m_nodg3), 5),
        "moe3_vs_dense3_tier3_delta_pp": round(100.0 * float((m_moe3_t3 - m_den3_t3).mean()), 2),
        "moe3_vs_dense3_tier3_wilcoxon_p": round(_safe_wilcoxon_p(m_moe3_t3, m_den3_t3), 5),
    }

    # Aggregate 2: Experiment 1 summary by base
    exp1_sum = []
    for b in BASES_ORDER:
        by_t = defaultdict(list)
        for r in exp1_rows:
            if r["base"] == b:
                by_t[r["construct_id"]].append(r)
        raw_h = np.array([vs[0]["raw_hit10"] for vs in by_t.values()])
        raw_ch = np.array([vs[0]["raw_comp_hit10"] for vs in by_t.values()])
        filt_h = np.array([vs[0]["filt_hit10"] for vs in by_t.values()])
        rec_h = np.array([np.mean([v["recast_hit10"] for v in vs]) for vs in by_t.values()])
        rec_ch = np.array([np.mean([v["recast_comp_hit10"] for v in vs]) for vs in by_t.values()])
        raw_ece = np.array([vs[0]["raw_ece10"] for vs in by_t.values()])
        rec_ece = np.array([np.mean([v["recast_ece10"] for v in vs]) for vs in by_t.values()])
        raw_cp = np.array([vs[0]["raw_comppass10"] for vs in by_t.values()])
        rec_cp = np.array([np.mean([v["recast_comppass10"] for v in vs]) for vs in by_t.values()])
        wins = int(np.sum(rec_h > raw_h + 1e-6))
        ties = int(np.sum(np.abs(rec_h - raw_h) <= 1e-6))
        losses = int(np.sum(rec_h < raw_h - 1e-6))
        exp1_sum.append({
            "base": b, "n_targets": len(by_t),
            "raw_hit10_pct": round(100.0 * float(raw_h.mean()), 2),
            "filt_only_hit10_pct": round(100.0 * float(filt_h.mean()), 2),
            "recast_hit10_pct": round(100.0 * float(rec_h.mean()), 2),
            "delta_vs_raw_pp": round(100.0 * float((rec_h - raw_h).mean()), 2),
            "delta_vs_filt_pp": round(100.0 * float((rec_h - filt_h).mean()), 2),
            "raw_comp_hit10_pct": round(100.0 * float(raw_ch.mean()), 2),
            "recast_comp_hit10_pct": round(100.0 * float(rec_ch.mean()), 2),
            "raw_comppass10_pct": round(100.0 * float(raw_cp.mean()), 2),
            "recast_comppass10_pct": round(100.0 * float(rec_cp.mean()), 2),
            "raw_ece10": round(float(raw_ece.mean()), 4),
            "recast_ece10": round(float(rec_ece.mean()), 4),
            "wins_ties_losses_vs_raw": f"{wins}/{ties}/{losses}",
            "wilcoxon_p_vs_raw": round(_safe_wilcoxon_p(rec_h, raw_h), 6),
            "wilcoxon_p_vs_filt": round(_safe_wilcoxon_p(rec_h, filt_h), 6),
        })
    _write_csv(STEP3_DIR / "exp1_summary_by_base.csv", exp1_sum)

    # Aggregate 3: Experiment 2 synergy & adaptive origin shares + NELFE_70nt
    e2_by_t = defaultdict(list)
    for r in exp2_rows:
        e2_by_t[r["construct_id"]].append(r)
    mb_raw_h = np.array([vs[0]["raw_mb_hit10"] for vs in e2_by_t.values()])
    mb_rec_h = np.array([np.mean([v["mb_recast_hit10"] for v in vs]) for vs in e2_by_t.values()])
    lin_rows = [r for r in exp2_rows if r["rho_struct"] < 0.45]
    str_rows = [r for r in exp2_rows if r["rho_struct"] >= 0.45]
    nelfe_rows = [r for r in exp2_rows if r["construct_id"] == "NELFE_70nt"]
    exp2_summary = {
        "raw_mb_hit10_pct": round(100.0 * float(mb_raw_h.mean()), 2),
        "recast_mb_hit10_pct": round(100.0 * float(mb_rec_h.mean()), 2),
        "delta_pp": round(100.0 * float((mb_rec_h - mb_raw_h).mean()), 2),
        "wins_ties_losses": f"{int((mb_rec_h>mb_raw_h+1e-6).sum())}/{int((np.abs(mb_rec_h-mb_raw_h)<=1e-6).sum())}/{int((mb_rec_h<mb_raw_h-1e-6).sum())}",
        "wilcoxon_p_vs_raw_mb": round(_safe_wilcoxon_p(mb_rec_h, mb_raw_h), 6),
        "origin_shares_linear_rho_lt_0.45": {
            b_k: round(100.0 * float(np.mean([r[f"share_base{bi}"] for r in lin_rows])), 2) if lin_rows else 0.0
            for bi, b_k in enumerate(BASES_ORDER, 1)
        },
        "origin_shares_struct_rho_ge_0.45": {
            b_k: round(100.0 * float(np.mean([r[f"share_base{bi}"] for r in str_rows])), 2) if str_rows else 0.0
            for bi, b_k in enumerate(BASES_ORDER, 1)
        },
        "nelfe_70nt_raw_hit10_pct": round(100.0 * float(nelfe_rows[0]["raw_mb_hit10"]), 2) if nelfe_rows else None,
        "nelfe_70nt_recast_hit10_pct": round(100.0 * float(np.mean([r["mb_recast_hit10"] for r in nelfe_rows])), 2) if nelfe_rows else None,
        "nelfe_70nt_recast_hit25_pct": round(100.0 * float(np.mean([r["mb_recast_hit25"] for r in nelfe_rows])), 2) if nelfe_rows else None,
        "nelfe_70nt_recast_pcal10": round(float(np.mean([r["mb_recast_pcal10"] for r in nelfe_rows])), 4) if nelfe_rows else None,
    }

    # Aggregate 4: C08 Causal History-On vs History-Off
    c08_summary = {}
    for pname, subset in (
        ("MultiBase-100_all68_s5_r0", [r for r in c08_rows if r["pool"] == "MultiBase-100" and r["rollout"] == 0]),
        ("MultiBase-100_rep20_s5xr3", [r for r in c08_rows if r["pool"] == "MultiBase-100" and r["in_rep20"] == 1]),
        ("Base-1_all68_s5_r0", [r for r in c08_rows if r["pool"] == "Base-1"]),
    ):
        bt = defaultdict(list)
        for r in subset:
            bt[r["construct_id"]].append(r)
        a_on = np.array([np.mean([v["hist_on_hit10"] for v in vs]) for vs in bt.values()])
        a_off = np.array([np.mean([v["hist_off_hit10"] for v in vs]) for vs in bt.values()])
        c08_summary[pname] = {
            "n_targets": len(bt),
            "n_paired_runs": len(subset),
            "hist_on_hit10_pct": round(100.0 * float(a_on.mean()), 2),
            "hist_off_hit10_pct": round(100.0 * float(a_off.mean()), 2),
            "delta_pp": round(100.0 * float((a_on - a_off).mean()), 2),
            "wins_ties_losses": f"{int((a_on>a_off+1e-6).sum())}/{int((np.abs(a_on-a_off)<=1e-6).sum())}/{int((a_on<a_off-1e-6).sum())}",
            "wilcoxon_p": round(_safe_wilcoxon_p(a_on, a_off), 6),
        }

    # Aggregate 5: LOCO & Mechanistic & Router Specialization
    loco_summary = {}
    for cl in ("PUF", "KH", "CCCH"):
        sub = [r for r in loco_rows if r["clan"] == cl]
        if sub:
            loco_summary[cl] = {
                "n_targets": len({r["construct_id"] for r in sub}),
                "raw_mb_hit10_pct": round(100.0 * float(np.mean([r["raw_mb_hit10"] for r in sub])), 2),
                "loco_hit10_pct": round(100.0 * float(np.mean([r["loco_hit10"] for r in sub])), 2),
                "loco_comp_hit10_pct": round(100.0 * float(np.mean([r["loco_comp_hit10"] for r in sub])), 2),
            }

    mech_lin = [r for r in mech_rows if r["rho_struct"] < 0.45]
    mech_str = [r for r in mech_rows if r["rho_struct"] >= 0.45]
    mech_summary = {
        "step2c_pdb_3d_raw_attn_auroc_baseline": 0.5088,
        "step2c_rmdb_wt_auroc_neural_only": 0.4735,
        "step2c_rmdb_wt_auroc_vienna_bpp_fused": 0.7075,
        "all68_mean_mm_pass1": round(float(np.mean([r["mm_pass1"] for r in mech_rows])), 5),
        "all68_mean_mm_pass6": round(float(np.mean([r["mm_pass6"] for r in mech_rows])), 5),
        "struct_mean_mm_drop": round(float(np.mean([r["mm_drop"] for r in mech_str])), 5) if mech_str else 0.0,
        "linear_mean_mm_drop": round(float(np.mean([r["mm_drop"] for r in mech_lin])), 5) if mech_lin else 0.0,
        "router_expert_utilization_all": [round(float(x), 4) for x in np.mean([r["probs"] for r in router_recs], axis=0)] if router_recs else [],
        "router_expert_utilization_struct": [round(float(x), 4) for x in np.mean([r["probs"] for r in router_recs if r["rho_struct"] >= 0.45], axis=0)] if any(r["rho_struct"] >= 0.45 for r in router_recs) else [],
        "router_expert_utilization_linear": [round(float(x), 4) for x in np.mean([r["probs"] for r in router_recs if r["rho_struct"] < 0.45], axis=0)] if any(r["rho_struct"] < 0.45 for r in router_recs) else [],
    }
    (STEP3_DIR / "step3_mechanistic_summary.json").write_text(json.dumps(mech_summary, indent=2) + "\n", encoding="utf-8")

    # Master summary
    tr_sum = json.loads((STEP3_DIR / "step3b_training_summary.json").read_text(encoding="utf-8"))
    st = shutil.disk_usage("/")
    free_gb = st.free / (1024 ** 3)
    master = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_elapsed_sec": round(time.perf_counter() - t0, 1),
        "pnu141_free_disk_gb": round(free_gb, 2),
        "n_targets": len(targets),
        "n_checkpoints": tr_sum["n_checkpoints_trained"],
        "scaling_paired_tests": scaling_tests,
        "exp1_summary_by_base": exp1_sum,
        "exp2_multibase_synergy": exp2_summary,
        "c08_causal_history_on_vs_off": c08_summary,
        "loco_major_clans": loco_summary,
        "gradient_conflict_summary": tr_sum["gradient_conflict_summary"],
        "mechanistic_summary": mech_summary,
    }
    (STEP3_DIR / "step3_master_summary.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    # SHA-256 manifest
    import hashlib
    manifest = {}
    for p in sorted(STEP3_DIR.rglob("*")):
        if p.is_file() and p.name != "step3_sha256_manifest.json":
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            manifest[str(p.relative_to(STEP3_DIR)).replace("\\", "/")] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    (STEP3_DIR / "step3_sha256_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"=== Step 3C COMPLETE in {master['eval_elapsed_sec']}s | free_disk={free_gb:.2f} GB ===", flush=True)
    print(json.dumps({
        "scaling_tests": scaling_tests,
        "exp1_summary_by_base": exp1_sum,
        "exp2_multibase_synergy": exp2_summary,
        "c08": c08_summary,
        "loco": loco_summary,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
