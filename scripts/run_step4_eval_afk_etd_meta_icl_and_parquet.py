#!/usr/bin/env python3
"""
Step 4C: 4-GPU Complete Evaluation of ReCAST-AFK (Track A+) Across All 68 Locked Targets:
  1) Zero-shot (k=0) ReCAST-AFK (`Role-MoE No-DG` primary & `DG+Role-MoE` diagnostic with
     epistemic pocket shrinkage + RNAtranslator consensus + multiplicity-aware ETD@10/25)
     across all 4 individual bases (`Base-1..4`) and `MultiBase-100` (S=5 seeds).
  2) AFK 5-tier confidence grading & explicit `Very Low` abstention / risk-coverage audit.
  3) Backprop-free Amortized Meta-ICL shot-scaling curve (k in {0, 1, 2, 4, 8, 16}, zero draft
     seeding, strict anti-copy guard min_hamming >= max(4, round(0.15*L))).
  4) Paralog & point-mutant specificity switching (Matched vs Cross-Swapped support sets).
  5) Closed-loop rescue on `AFK Very Low` abstained targets incl. `NELFE_70nt` using verified
     0%-hit sub-threshold experimental pilot probes mutated >= 20% (`>= 14 nt` on 70 nt).
  6) Master Zstd-compressed Parquet candidate ledger + orthogonal ablation summary + SHA-256.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT = ROOT / "external"
PAN_DIR = ROOT / "datasets" / "panrbp_v2"
UP_RC_NPZ = ROOT / "datasets" / "upstream_rnacompete" / "data.npz"
STEP1_DIR = ROOT / "results" / "trackA_step1_panrbp300"
ORACLE_DIR = STEP1_DIR / "locked_oracles_v2"
STEP2_DIR = ROOT / "results" / "trackA_step2_multibase_pdb"
STEP3_DIR = ROOT / "results" / "trackA_step3_dg_rolemoe"
STEP3_CKPT = STEP3_DIR / "checkpoints"
OUT_DIR = ROOT / "results" / "trackA_step4_meta_icl_afk"
ICL_CKPT = OUT_DIR / "checkpoints"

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
)
from run_step2_multibase_draft_profiling import comp_stats, seqs_to_onehot, struct_bin
from run_step3_eval_scaling_multibase_and_causal import (
    compute_ece,
    decode_tokens,
    encode_seqs,
    eval_oracle_metrics,
    forward_prorb_raw,
    load_locked_oracle_models,
    load_step3_checkpoint,
    target_emp_comp_pass,
)
from recast_rna import (
    AFKCalibratorAndETDSelector,
    AmortizedMetaICLModule,
    TriDirectionalStructureTrajectoryMemory,
    compute_epistemic_pocket_distance,
    compute_multiplicity_profile_score,
    compute_reference_contrast_seq_features,
    compute_token_uncertainty,
    compute_vienna_bpp_batch,
    extract_top_contact_pocket_tokens,
    freeze_sota_backbone_eval,
    fuse_intramolecular_attention_with_bpp,
    pool_hidden_128,
    score_rnatranslator_consensus_batch,
    strict_biological_comp_gate,
)
from recast_rna.dg_role_moe import ViennaBPPCache
from recast_rna.eval_panel import hamming_or_levenshtein
from recast_rna.multibase_generators import Base1RNAtranslatorGenerator
from recast_rna.structure_coupled_memory import sample_with_pair_coherence, select_pair_linked_remask_positions
from recast_rna.trajectory_memory import js_divergence, normalized_distribution, shannon_entropy

BASES_ORDER = ("Base-1", "Base-2", "Base-3", "Base-4")
SEEDS_5 = (11, 22, 33, 44, 55)
SEEDS_3 = (11, 22, 33)
SHOT_CURVE = (1, 2, 4, 8, 16)
MAX_PROT_LEN = 384
TOP_K_POCKET = 12
MASK_ID = 4
TOTAL_NFE = 6
GATE_THRESHOLD = 0.35

SWITCH_PAIRS = [
    ("PUM1_828_1176", "PUM1_MUT3_1"),
    ("PUM1_828_1176", "PUM2_706_1059"),
    ("ZFP36L1_RBNS", "ZFP36L2_RBNS"),
    ("YBX2_RBNS", "LIN28B_RBNS"),
]


def _load_sp3_pool_for_target(meta: dict, u_npz, rc_npz, rc_col_map: dict, rbns_npz, da_npz, target_len: int) -> Tuple[List[str], np.ndarray]:
    """Load strictly sp==3 experimental measurements matching target_len (crop/filter cleanly)."""
    plat = meta["platform"]
    cid = meta["construct_id"]
    if plat == "RNAcompete_2013":
        col = rc_col_map[meta["assay_id"]]
        y_all = rc_npz["signals"][:, col].astype(np.float32)
        m = (rc_npz["splits"] == 3) & np.isfinite(y_all)
        arr = u_npz["seq"][rc_npz["npz_indices"][m]]
        lens = u_npz["length"][rc_npz["npz_indices"][m]]
        ys = y_all[m]
    elif plat == "ENCODE_RBNS":
        g = meta["gene"]
        sp = rbns_npz[f"{g}__sp"]
        m = sp == 3
        arr = rbns_npz[f"{g}__seq"][m]
        lens = rbns_npz[f"{g}__len"][m]
        ys = rbns_npz[f"{g}__z"][m].astype(np.float32)
    else:
        sp = da_npz[f"{cid}__sp"]
        m = sp == 3
        arr = da_npz[f"{cid}__seq"][m]
        lens = da_npz[f"{cid}__len"][m]
        ys = da_npz[f"{cid}__y"][m].astype(np.float32)

    seqs_out, ys_out = [], []
    for i in range(len(ys)):
        lv = int(lens[i])
        if lv < min(16, target_len) or not np.isfinite(ys[i]):
            continue
        row = arr[i, :lv]
        if np.any(row >= 4):
            continue
        if lv >= target_len:
            s0 = (lv - target_len) // 2
            s = "".join(IDX_TO_BASE[int(x)] for x in row[s0 : s0 + target_len])
        else:
            # Skip shorter reads if exact target_len pool is available
            continue
        seqs_out.append(s)
        ys_out.append(float(ys[i]))
    if len(seqs_out) < 32:
        # Fallback: pad/repeat to target_len so every target still has valid sp==3 entries
        seqs_out, ys_out = [], []
        for i in range(len(ys)):
            lv = int(lens[i])
            if lv < 12 or not np.isfinite(ys[i]):
                continue
            row = arr[i, :lv]
            if np.any(row >= 4):
                continue
            raw_s = "".join(IDX_TO_BASE[int(x)] for x in row)
            if len(raw_s) >= target_len:
                s = raw_s[:target_len]
            else:
                reps = (target_len + len(raw_s) - 1) // len(raw_s)
                s = (raw_s * reps)[:target_len]
            seqs_out.append(s)
            ys_out.append(float(ys[i]))
    return seqs_out, np.asarray(ys_out, dtype=np.float64)


def _sample_support_set(seqs: List[str], ys: np.ndarray, higher: bool, k: int, seed: int) -> Tuple[List[str], List[float], List[str]]:
    """Sample k-shot experimental support from sp==3: k=1 -> 1 pos; k>=2 -> k//2 pos + (k-k//2) neg."""
    rng = np.random.default_rng(seed)
    ord_idx = np.argsort(-ys if higher else ys)
    n = len(ord_idx)
    n_top = max(8, min(n // 2, int(0.10 * n)))
    n_bot = max(n_top, min(n - 8, int(0.65 * n)))
    pos_c = ord_idx[:n_top]
    neg_c = ord_idx[n_bot:]
    if k == 1:
        pi = rng.choice(pos_c, size=1, replace=False)
        sup_s = [seqs[int(i)] for i in pi]
        return sup_s, [1.0], list(sup_s)
    kp = k // 2
    kn = k - kp
    pi = rng.choice(pos_c, size=kp, replace=(len(pos_c) < kp))
    ni = rng.choice(neg_c, size=kn, replace=(len(neg_c) < kn))
    pos_s = [seqs[int(i)] for i in pi]
    neg_s = [seqs[int(i)] for i in ni]
    sup_s = pos_s + neg_s
    sup_y = [1.0] * len(pos_s) + [-1.0] * len(neg_s)
    return sup_s, sup_y, pos_s


def _make_mutated_pilot_drafts(pilot_seqs: List[str], m_total: int, seed: int, min_mut_frac: float = 0.20) -> List[str]:
    """Mutate sub-threshold non-hit pilot sequences by >= 20% Hamming distance (>= 14 nt on 70 nt)."""
    rng = np.random.default_rng(seed)
    L = len(pilot_seqs[0])
    min_mut = int(math.ceil(min_mut_frac * L))
    out = []
    seen = set()
    attempts = 0
    while len(out) < m_total and attempts < m_total * 20:
        attempts += 1
        base = pilot_seqs[int(rng.integers(0, len(pilot_seqs)))]
        chars = list(base)
        n_mut = int(rng.integers(min_mut, max(min_mut + 1, int(0.45 * L) + 1)))
        pos_sel = rng.choice(L, size=min(n_mut, L), replace=False)
        for p in pos_sel:
            cur = chars[int(p)]
            alts = [b for b in "ACGU" if b != cur]
            chars[int(p)] = alts[int(rng.integers(0, 3))]
        cand = "".join(chars)
        if cand in seen:
            continue
        if all(hamming_or_levenshtein(cand, ps) >= min_mut for ps in pilot_seqs):
            seen.add(cand)
            out.append(cand)
    while len(out) < m_total:
        out.append(out[len(out) % max(1, len(out))])
    return out[:m_total]


@torch.no_grad()
def _encode_support_context(
    icl_mdl: AmortizedMetaICLModule,
    sup_seqs: List[str],
    sup_ys: List[float],
    z_pocket_1: torch.Tensor,
    sota: ProRBPretrainMLMBackbone,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    bpp_cache,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not sup_seqs:
        return icl_mdl.encode_support(z_pocket_1, None, None, None, None)
    stoks = encode_seqs(sup_seqs, device)
    h_s, _, _, _, _, _ = forward_prorb_raw(sota, stoks, pemb_1, ppad_1, p_vlen, use_bf16=True, chunk_b=50)
    _, bp_s = compute_vienna_bpp_batch(stoks, mask_token_id=MASK_ID, cache=bpp_cache)
    dpsi_s = compute_reference_contrast_seq_features(stoks, bp_s).unsqueeze(0)  # [1, k, 92]
    hp_s = pool_hidden_128(h_s).unsqueeze(0)  # [1, k, 128]
    y_s = torch.tensor(sup_ys, dtype=torch.float32, device=device).view(1, len(sup_ys), 1)
    m_s = torch.ones((1, len(sup_ys)), dtype=torch.bool, device=device)
    return icl_mdl.encode_support(z_pocket_1, dpsi_s, hp_s, y_s, m_s)


@torch.no_grad()
def run_recast_afk_pass(
    init_tokens: torch.Tensor,
    pass1_cache: dict,
    idx_slice: Optional[torch.Tensor],
    sota: ProRBPretrainMLMBackbone,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    esmc_1: torch.Tensor,
    gate,
    residual,
    bpp_cache,
    rt_gen: Base1RNAtranslatorGenerator,
    aa_seq: str,
    seed: int,
    kappa_epist: float = 1.0,
    d_epist: float = 0.35,
    k_shots: int = 0,
    icl_mdl: Optional[AmortizedMetaICLModule] = None,
    z_icl_1: Optional[torch.Tensor] = None,
    use_history: bool = True,
    temperature: float = 0.75,
    chunk_b: int = 50,
) -> dict:
    """
    Runs 5 live online review passes (total_nfe = 6 exact) with:
      - Epistemic pocket shrinkage kappa_epist applied smoothly to residual delta,
      - Optional backprop-free Meta-ICL site-conditioned delta_logits_icl & delta_gate_icl,
      - Zero extra backbone NFE multiplicity profile extraction & teacher-forced RNAtranslator consensus.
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
    p_res = pemb_1[:, 1 : p_vlen - 1, :].to(torch.float32)
    p_sum = p_res.mean(dim=1).expand(bsz, -1)
    e_b = esmc_1.expand(bsz, -1)
    has_icl = (icl_mdl is not None) and (z_icl_1 is not None) and (k_shots > 0) and (float(z_icl_1.abs().sum().item()) > 1e-9)
    z_icl_b = z_icl_1.expand(bsz, -1) if has_icl else None
    omega_icl = (
        (0.25 + 0.75 * min(1.0, max(0.0, float(d_epist) / 0.35)))
        * (float(k_shots) / float(max(1, k_shots) + 3.0))
        if has_icl
        else 0.0
    )

    orig_alpha_max = float(residual.alpha_max)
    residual.alpha_max = orig_alpha_max * float(kappa_epist)

    try:
        memory = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        revision_counts = torch.zeros((bsz, l_n), dtype=torch.long, device=device)
        if use_history:
            memory.register_commits(attn_rp, attn_pr, attn_rr, tokens != MASK_ID, step_t=1)
        step_feats = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=tokens)
        u_feats, p1_max, _ = compute_token_uncertainty(pure_l4)
        rho_struct = residual.query_intrinsic_structural_rho(esmc_1, bpp_paired_opt=bpp_p)
        eff_budget = max(3, int(round((0.072 + 0.134 * rho_struct) * float(l_n))))

        prev_rp = attn_rp.detach()
        last_cauchy = torch.zeros(bsz, device=device)
        last_gate_conf = torch.zeros(bsz, device=device)
        last_adapted_lp = torch.zeros(bsz, device=device)
        last_full_l4 = pure_l4
        nfe = 1

        for _ in range(TOTAL_NFE - 1):
            pre_unmasked = tokens.clone()
            is_unmasked = tokens != MASK_ID
            phi_eff, tau_eff = step_feats.masked_if_memoryless(use_history=use_history)
            g_logits = gate(h_pure, u_feats, tau_eff, phi_eff)
            if has_icl:
                _, dg_icl = icl_mdl.compute_site_modulations(tokens, h_pure, bpp_p, z_icl_b)
                g_logits = g_logits + omega_icl * 0.85 * torch.tanh(dg_icl / 3.5)

            if use_history:
                pr_norm = normalized_distribution(attn_pr)
                s_int_live = torch.sigmoid(2.20 * (float(l_n) * pr_norm.mean(dim=(1, 2)) - 1.12))
                remask_sel, linked_pairs = select_pair_linked_remask_positions(
                    g_logits, is_unmasked=is_unmasked, revision_counts=revision_counts,
                    tokens=tokens, pair_coupling=step_feats.pair_coupling, pair_mismatch=step_feats.pair_mismatch,
                    budget_per_seq=eff_budget, threshold=GATE_THRESHOLD, pair_coupling_threshold=0.042,
                    rho_struct=rho_struct, interface_saliency=s_int_live, token_max_prob=p1_max,
                    enable_occlusion_unfolding=True,
                )
            else:
                remask_sel = gate.select_remask_positions(
                    g_logits, is_unmasked=is_unmasked, revision_counts=revision_counts,
                    budget_per_seq=eff_budget, threshold=GATE_THRESHOLD,
                )
                linked_pairs = [[] for _ in range(bsz)]

            tokens = tokens.masked_fill(remask_sel, MASK_ID)
            revision_counts = revision_counts + remask_sel.long()

            h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4 = forward_prorb_raw(
                sota, tokens, pemb_1, ppad_1, p_vlen, use_bf16=True, chunk_b=chunk_b
            )
            nfe += 1
            keep_f = (~remask_sel).to(bpp_curr.dtype)
            bpp_masked = bpp_curr * (0.5 + 0.5 * (keep_f.unsqueeze(-1) * keep_f.unsqueeze(-2)))
            attn_rr_masked = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_masked)

            memory.clear_remasked_anchors(remask_sel)
            sf_live = memory.peek_features(attn_rp, attn_pr, attn_rr_masked, step_t=nfe, tokens=tokens)
            phi_live = sf_live.phi if use_history else torch.zeros_like(sf_live.phi)
            pm_live = sf_live.pair_mismatch if use_history else None
            pr_norm_l = normalized_distribution(attn_pr)
            s_int_l = torch.sigmoid(2.20 * (float(l_n) * pr_norm_l.mean(dim=(1, 2)) - 1.12))
            top_res, top_w = extract_top_contact_pocket_tokens(p_res, sf_live.recip_pocket_dist, top_k=TOP_K_POCKET)

            h_adapt = residual(
                h_pure, phi_live, prot_summary=p_sum, active_mask=remask_sel, esmc_summary=e_b,
                nonlocal_contact_dist=sf_live.nonlocal_contact_dist, pair_mismatch=pm_live,
                bpp_paired=bpp_p, interface_saliency=s_int_l, top_res=top_res, top_weights=top_w,
            )
            logits_v = sota.rna_proj(h_adapt)[..., NUC_IDS].to(torch.float32)
            if has_icl:
                dl_icl, _ = icl_mdl.compute_site_modulations(tokens, h_pure, bpp_p, z_icl_b)
                logits_v = logits_v + omega_icl * 1.15 * torch.tanh(dl_icl / 3.5)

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
            changed = (tokens != pre_unmasked).any(dim=-1)
            if bool(changed.any().item()):
                ch_i = torch.nonzero(changed, as_tuple=False).squeeze(-1)
                b_new, bp_new = compute_vienna_bpp_batch(tokens[ch_i], mask_token_id=MASK_ID, cache=bpp_cache)
                bpp_curr[ch_i] = b_new
                bpp_p[ch_i] = bp_new
            attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_curr)
            if use_history and now_masked.any():
                memory.register_commits(attn_rp, attn_pr, attn_rr, now_masked, step_t=nfe)
            step_feats = memory.peek_features(attn_rp, attn_pr, attn_rr, step_t=nfe, tokens=tokens)

            h_full = residual(
                h_pure, phi_live, prot_summary=p_sum, active_mask=torch.ones((bsz, l_n), dtype=torch.bool, device=device),
                esmc_summary=e_b, nonlocal_contact_dist=step_feats.nonlocal_contact_dist,
                pair_mismatch=(step_feats.pair_mismatch if use_history else None),
                bpp_paired=bpp_p, interface_saliency=s_int_l, top_res=top_res, top_weights=top_w, constant_envelope=True,
            )
            full_l4 = sota.rna_proj(h_full)[..., NUC_IDS].to(torch.float32)
            if has_icl:
                dl_f, _ = icl_mdl.compute_site_modulations(tokens, h_pure, bpp_p, z_icl_b)
                full_l4 = full_l4 + omega_icl * 1.15 * torch.tanh(dl_f / 3.5)
            last_full_l4 = full_l4
            tok_c = tokens.clamp(0, 3).unsqueeze(-1)
            last_adapted_lp = F.log_softmax(full_l4, dim=-1).gather(-1, tok_c).squeeze(-1).mean(dim=-1)
            u_post, _, _ = compute_token_uncertainty(full_l4)
            phi_p, tau_p = step_feats.masked_if_memoryless(use_history=use_history)
            last_gate_conf = torch.sigmoid(gate(h_pure, u_post, tau_p, phi_p)).mean(dim=-1)

        assert nfe == TOTAL_NFE
    finally:
        residual.alpha_max = orig_alpha_max

    term_alp = last_adapted_lp.cpu().numpy().astype(np.float64)
    term_cauchy = last_cauchy.cpu().numpy().astype(np.float64)
    term_gconf = last_gate_conf.cpu().numpy().astype(np.float64)
    term_bpp_m = bpp_p.mean(dim=-1).cpu().numpy().astype(np.float64)
    term_mm = step_feats.pair_mismatch.mean(dim=-1).cpu().numpy().astype(np.float64)
    pr_sal_t = float(l_n) * normalized_distribution(attn_pr).mean(dim=(1, 2))
    pr_sal_sig = torch.sigmoid(2.20 * (pr_sal_t - 1.12))
    loop_acc = (((1.0 - bpp_p) * pr_sal_sig).sum(dim=-1) / pr_sal_sig.sum(dim=-1).clamp_min(1e-6)).cpu().numpy().astype(np.float64)
    struct_score = (term_bpp_m - 0.50 * term_mm) if rho_struct >= 0.45 else loop_acc
    tok_margin = (
        F.log_softmax(last_full_l4, dim=-1).gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1) - math.log(0.25)
    ).cpu().numpy().astype(np.float64)
    n_eff, reg_mult = compute_multiplicity_profile_score(pr_sal_t.cpu().numpy(), tok_margin)
    seqs = decode_tokens(tokens)
    t5_cons = score_rnatranslator_consensus_batch(rt_gen, aa_seq, seqs, batch_size=64)
    s_bins = [struct_bin(float(x)) for x in term_bpp_m]

    icl_scores = np.zeros(bsz, dtype=np.float64)
    if has_icl:
        dpsi_c = compute_reference_contrast_seq_features(tokens, bpp_p)
        hp_c = pool_hidden_128(h_pure)
        icl_scores = icl_mdl.score_candidates(dpsi_c, hp_c, z_icl_b).cpu().numpy().astype(np.float64)

    return {
        "seqs": seqs,
        "adapted_lp": term_alp,
        "t5_cons": t5_cons,
        "reg_mult": reg_mult,
        "n_eff": n_eff,
        "cauchy_djs": term_cauchy,
        "gate_conf": term_gconf,
        "struct_score": struct_score,
        "bpp_mean": term_bpp_m,
        "struct_bins": s_bins,
        "icl_scores": icl_scores,
        "rho_struct": float(rho_struct),
        "n_nan": int((~np.isfinite(term_alp)).sum() + (~np.isfinite(t5_cons)).sum()),
    }


def _slice_ref_out(out: dict, idxs: List[int]) -> dict:
    ia = np.asarray(idxs, dtype=np.int64)
    return {
        "seqs": [out["seqs"][i] for i in idxs],
        "adapted_lp": out["adapted_lp"][ia],
        "t5_cons": out["t5_cons"][ia],
        "reg_mult": out["reg_mult"][ia],
        "n_eff": out["n_eff"][ia],
        "cauchy_djs": out["cauchy_djs"][ia],
        "gate_conf": out["gate_conf"][ia],
        "struct_score": out["struct_score"][ia],
        "bpp_mean": out["bpp_mean"][ia],
        "struct_bins": [out["struct_bins"][i] for i in idxs],
        "icl_scores": out["icl_scores"][ia],
        "rho_struct": out["rho_struct"],
    }


def _select_and_eval_afk(
    sub: dict,
    afk: AFKCalibratorAndETDSelector,
    d_epist: float,
    src_groups: List[str],
    oracle_mdls,
    audit: dict,
    device: torch.device,
    k_shots: int = 0,
    support_pos_seqs: Optional[List[str]] = None,
    k_panel: int = 10,
) -> dict:
    fm = afk.build_feature_matrix(
        sub["adapted_lp"], sub["t5_cons"], sub["reg_mult"], sub["cauchy_djs"], sub["gate_conf"], sub["struct_score"]
    )
    p_cal_all = afk.predict_p_cal(fm, d_epist=d_epist, icl_scores=sub["icl_scores"], k_shots=k_shots)
    sel_idx, etd_k = afk.select_etd_panel(
        sub["seqs"], p_cal_all, sub["struct_bins"], source_groups=src_groups, k=k_panel,
        support_pos_seqs=support_pos_seqs,
    )
    sel_seqs = [sub["seqs"][i] for i in sel_idx]
    sel_pcal = p_cal_all[sel_idx]
    t5_top_mean = float(sub["t5_cons"][sel_idx].mean()) if sel_idx else 0.0
    tier, abstain = afk.assign_confidence_tier(etd_k if k_panel == 10 else etd_k * (10.0 / k_panel), d_epist, t5_top_mean)

    # Anti-copy verification
    min_hd_sup = None
    if support_pos_seqs:
        min_hd_sup = min(hamming_or_levenshtein(s, sp) for s in sel_seqs for sp in support_pos_seqs)

    # Strict post-selection locked oracle evaluation
    oh, mk = seqs_to_onehot(sel_seqs, device)
    with torch.no_grad():
        preds = [m(oh, mk).detach().cpu().numpy().astype(np.float64) for m in oracle_mdls]
    ens = np.mean(np.stack(preds, axis=0), axis=0)
    higher = bool(audit["higher_is_stronger"])
    cut = float(audit["primary_cutoff"])
    hits = (ens >= cut) if higher else (ens <= cut)
    emp_ok = np.array([target_emp_comp_pass(s, audit["emp_comp"]) for s in sel_seqs], dtype=bool)
    tier_a_ok = np.array([strict_biological_comp_gate(s)[1] for s in sel_seqs], dtype=bool)
    ece_afk = compute_ece(sel_pcal, hits.astype(np.float64))
    brier_afk = float(np.mean((sel_pcal - hits.astype(np.float64)) ** 2))
    src_cnt = Counter(src_groups[i] for i in sel_idx)
    return {
        "sel_idx": sel_idx,
        "sel_seqs": sel_seqs,
        "sel_pcal": sel_pcal,
        "sel_hits": hits,
        "sel_emp_ok": emp_ok,
        "sel_srcs": [src_groups[i] for i in sel_idx],
        "sel_bins": [sub["struct_bins"][i] for i in sel_idx],
        "etd_k": float(etd_k),
        "p_cal_mean": float(sel_pcal.mean()),
        "hit_rate": float(hits.mean()),
        "comp_hit_rate": float((hits & emp_ok).mean()),
        "emp_comp_pass": float(emp_ok.mean()),
        "tier_a_comp_pass": float(tier_a_ok.mean()),
        "ece_afk": float(ece_afk),
        "brier_afk": float(brier_afk),
        "tier": tier,
        "abstain": bool(abstain),
        "n_eff_mean": float(sub["n_eff"][sel_idx].mean()),
        "t5_cons_mean": t5_top_mean,
        "min_hd_sup": min_hd_sup,
        "src_cnt": dict(src_cnt),
    }


def eval_worker(args: tuple[int, list[dict], dict, set[str], bool]) -> dict:
    gpu_id, targets, partner_lookup, tier3_cids, is_smoke = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bpp_cache = ViennaBPPCache(max_size=16384, temperature_c=25.0)
    rt_gen = Base1RNAtranslatorGenerator(ROOT, device=device)
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    afk = AFKCalibratorAndETDSelector.load(OUT_DIR / "afk_calibration_params.json")
    ck_nodg = {sd: load_step3_checkpoint(STEP3_CKPT / f"role_moe_no_dg_3x_s{sd}.pt", device) for sd in SEEDS_5}
    ck_dg = {sd: load_step3_checkpoint(STEP3_CKPT / f"dg_role_moe_3x_s{sd}.pt", device) for sd in SEEDS_5}
    icls = {}
    for sd in SEEDS_5:
        m = AmortizedMetaICLModule().to(device)
        m.load_state_dict(torch.load(ICL_CKPT / f"meta_icl_3x_s{sd}.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
        m.eval()
        icls[sd] = m

    drafts_npz = np.load(STEP2_DIR / "multibase_raw_drafts_68targets.npz", allow_pickle=True)
    u_npz = np.load(UP_RC_NPZ, allow_pickle=True)
    rc_npz = np.load(PAN_DIR / "rnacompete_244_seta.npz", allow_pickle=True)
    rc_col_map = {str(a): i for i, a in enumerate(rc_npz["assay_ids"])}
    rbns_npz = np.load(PAN_DIR / "encode_rbns_all.npz", allow_pickle=True)
    da_npz = np.load(PAN_DIR / "direct_and_affdb.npz", allow_pickle=True)

    exp1_rows, mb_rows, tier_rows, icl_rows, sw_rows, rescue_rows, pq_rows = [], [], [], [], [], [], []
    t_w0 = time.perf_counter()

    for ti, t in enumerate(targets):
        t0 = time.perf_counter()
        cid = t["construct_id"]
        role = t["role"]
        clan = t["pfam_clan"]
        aa_seq = t["prot_seq"]
        audit = t["audit"]
        higher = bool(audit["higher_is_stronger"])
        oracle_mdls = load_locked_oracle_models(cid, device)

        base_seqs = {b: [str(s) for s in drafts_npz[f"{cid}__{b}__seqs"]] for b in BASES_ORDER}
        mb_seqs = [str(s) for s in drafts_npz[f"{cid}__MultiBase100__seqs"]]
        mb_srcs = [str(s) for s in drafts_npz[f"{cid}__MultiBase100__sources"]]
        L_tgt = len(mb_seqs[0])

        union_seqs, s2i = [], {}
        for b in BASES_ORDER:
            for s in base_seqs[b]:
                if s not in s2i:
                    s2i[s] = len(union_seqs); union_seqs.append(s)
        for s in mb_seqs:
            if s not in s2i:
                s2i[s] = len(union_seqs); union_seqs.append(s)
        base_idx_map = {b: [s2i[s] for s in base_seqs[b]] for b in BASES_ORDER}
        mb_idx_list = [s2i[s] for s in mb_seqs]
        mb_idx_t = torch.tensor(mb_idx_list, dtype=torch.long, device=device)
        union_toks = encode_seqs(union_seqs, device)

        pids, ppad, p_vlen = encode_protein_esmc(aa_seq, prot_tok, max_len=MAX_PROT_LEN, device=device)
        with torch.no_grad():
            pemb_1 = sota.encode_protein_once(pids).to(torch.float32)
            emb_out = sota.model.prot_model.logits(
                _BatchedESMProteinTensor(sequence=pids),
                LogitsConfig(sequence=False, return_embeddings=True),
            )
            raw_e = emb_out.embeddings[0, 1 : p_vlen - 1, :].to(torch.float32)
            esmc_1 = torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1).unsqueeze(0)
        p_sum_1 = pemb_1[0, 1 : p_vlen - 1, :].mean(dim=0, keepdim=True)

        h1, l4_1, rp1, pr1, rr_cpx1, fm4_1 = forward_prorb_raw(sota, union_toks, pemb_1, ppad, p_vlen, use_bf16=True, chunk_b=50)
        bpp_sym1, bpp1 = compute_vienna_bpp_batch(union_toks, mask_token_id=MASK_ID, cache=bpp_cache)
        p1_cache = {
            "h_pure": h1, "pure_l4": l4_1, "attn_rp": rp1, "attn_pr": pr1,
            "attn_rr_cpx": rr_cpx1, "fm_4": fm4_1, "bpp_sym": bpp_sym1, "bpp_p": bpp1,
        }

        # Load sp==3 experimental support pool for this target
        sp3_seqs, sp3_ys = _load_sp3_pool_for_target(t["cat_meta"], u_npz, rc_npz, rc_col_map, rbns_npz, da_npz, L_tgt)

        # ---- 1) Zero-Shot (k=0) Primary: Role-MoE (No-DG) + Epistemic Shrinkage + AFK-ETD@K ----
        k0_hits_mb, k0_tiers_mb, k0_etds_mb, k0_abstain_mb = [], [], [], []
        d_ep_nodg_mean = 0.0
        for sd in SEEDS_5:
            gate, res, _ = ck_nodg[sd]
            d_ep, kap_ep = compute_epistemic_pocket_distance(esmc_1, res, k_shots=0)
            d_ep_nodg_mean += d_ep / 5.0
            rseed = 20264500 + t["global_idx"] * 43 + sd * 997
            out_u = run_recast_afk_pass(
                union_toks, p1_cache, None, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate, res, bpp_cache, rt_gen, aa_seq, seed=rseed, kappa_epist=kap_ep,
            )
            assert out_u["n_nan"] == 0, f"NaN in {cid} nodg s{sd}"

            for b in BASES_ORDER:
                sub_b = _slice_ref_out(out_u, base_idx_map[b])
                ev_b = _select_and_eval_afk(sub_b, afk, d_ep, [b] * 100, oracle_mdls, audit, device, k_shots=0, k_panel=10)
                exp1_rows.append({
                    "construct_id": cid, "role": role, "clan": clan, "base": b, "seed": sd,
                    "d_epist": round(d_ep, 4), "kappa_epist": round(kap_ep, 4),
                    "hit10": round(ev_b["hit_rate"], 4), "comp_hit10": round(ev_b["comp_hit_rate"], 4),
                    "emp_comppass10": round(ev_b["emp_comp_pass"], 4), "tier_a_pass10": round(ev_b["tier_a_comp_pass"], 4),
                    "pcal10": round(ev_b["p_cal_mean"], 4), "etd10": round(ev_b["etd_k"], 4),
                    "ece10": round(ev_b["ece_afk"], 4), "brier10": round(ev_b["brier_afk"], 4),
                    "tier": ev_b["tier"], "abstain": int(ev_b["abstain"]),
                })
                if sd == 11:
                    for rank_i in range(len(ev_b["sel_seqs"])):
                        pq_rows.append({
                            "experiment": "Exp1_Base_k0", "construct_id": cid, "role": role, "clan": clan,
                            "backbone": "role_moe_no_dg_3x", "pool": b, "k_shots": 0, "seed": sd,
                            "rank": rank_i + 1, "rna_seq": ev_b["sel_seqs"][rank_i],
                            "source_base": ev_b["sel_srcs"][rank_i], "struct_bin": int(ev_b["sel_bins"][rank_i]),
                            "p_cal": round(float(ev_b["sel_pcal"][rank_i]), 5), "afk_tier": ev_b["tier"],
                            "abstain": int(ev_b["abstain"]), "oracle_hit": int(ev_b["sel_hits"][rank_i]),
                            "emp_comp_ok": int(ev_b["sel_emp_ok"][rank_i]),
                        })

            sub_mb = _slice_ref_out(out_u, mb_idx_list)
            ev_mb = _select_and_eval_afk(sub_mb, afk, d_ep, mb_srcs, oracle_mdls, audit, device, k_shots=0, k_panel=10)
            ev_mb25 = _select_and_eval_afk(sub_mb, afk, d_ep, mb_srcs, oracle_mdls, audit, device, k_shots=0, k_panel=25)
            k0_hits_mb.append(ev_mb["hit_rate"]); k0_tiers_mb.append(ev_mb["tier"])
            k0_etds_mb.append(ev_mb["etd_k"]); k0_abstain_mb.append(ev_mb["abstain"])
            mb_rows.append({
                "construct_id": cid, "role": role, "clan": clan, "backbone": "role_moe_no_dg_3x", "seed": sd,
                "d_epist": round(d_ep, 4), "kappa_epist": round(kap_ep, 4),
                "hit10": round(ev_mb["hit_rate"], 4), "comp_hit10": round(ev_mb["comp_hit_rate"], 4),
                "hit25": round(ev_mb25["hit_rate"], 4), "emp_comppass10": round(ev_mb["emp_comp_pass"], 4),
                "tier_a_pass10": round(ev_mb["tier_a_comp_pass"], 4),
                "pcal10": round(ev_mb["p_cal_mean"], 4), "etd10": round(ev_mb["etd_k"], 4),
                "ece10": round(ev_mb["ece_afk"], 4), "brier10": round(ev_mb["brier_afk"], 4),
                "tier": ev_mb["tier"], "abstain": int(ev_mb["abstain"]),
                "n_eff_mean": round(ev_mb["n_eff_mean"], 4),
                "share_b1": round(ev_mb["src_cnt"].get("Base-1", 0) / 10.0, 3),
                "share_b2": round(ev_mb["src_cnt"].get("Base-2", 0) / 10.0, 3),
                "share_b3": round(ev_mb["src_cnt"].get("Base-3", 0) / 10.0, 3),
                "share_b4": round(ev_mb["src_cnt"].get("Base-4", 0) / 10.0, 3),
            })
            # Record k=0 anchor in Meta-ICL curve
            if sd in SEEDS_3 or cid in tier3_cids or "PU" in cid:
                icl_rows.append({
                    "construct_id": cid, "role": role, "clan": clan, "k_shots": 0, "seed": sd,
                    "hit10": round(ev_mb["hit_rate"], 4), "comp_hit10": round(ev_mb["comp_hit_rate"], 4),
                    "emp_comppass10": round(ev_mb["emp_comp_pass"], 4),
                    "pcal10": round(ev_mb["p_cal_mean"], 4), "etd10": round(ev_mb["etd_k"], 4),
                    "min_hd_sup": -1,
                })
            if sd == 11:
                for rank_i in range(len(ev_mb["sel_seqs"])):
                    pq_rows.append({
                        "experiment": "Exp2_MultiBase100_k0", "construct_id": cid, "role": role, "clan": clan,
                        "backbone": "role_moe_no_dg_3x", "pool": "MultiBase-100", "k_shots": 0, "seed": sd,
                        "rank": rank_i + 1, "rna_seq": ev_mb["sel_seqs"][rank_i],
                        "source_base": ev_mb["sel_srcs"][rank_i], "struct_bin": int(ev_mb["sel_bins"][rank_i]),
                        "p_cal": round(float(ev_mb["sel_pcal"][rank_i]), 5), "afk_tier": ev_mb["tier"],
                        "abstain": int(ev_mb["abstain"]), "oracle_hit": int(ev_mb["sel_hits"][rank_i]),
                        "emp_comp_ok": int(ev_mb["sel_emp_ok"][rank_i]),
                    })

        # ---- 1B) Secondary Diagnostic: DG+Role-MoE 3x + Epistemic Shrinkage + AFK-ETD@10 on MultiBase-100 ----
        for sd in SEEDS_5:
            gate_d, res_d, _ = ck_dg[sd]
            d_ep_d, kap_ep_d = compute_epistemic_pocket_distance(esmc_1, res_d, k_shots=0)
            rseed = 20264500 + t["global_idx"] * 43 + sd * 997
            out_d = run_recast_afk_pass(
                union_toks, p1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate_d, res_d, bpp_cache, rt_gen, aa_seq, seed=rseed, kappa_epist=kap_ep_d,
            )
            ev_d = _select_and_eval_afk(out_d, afk, d_ep_d, mb_srcs, oracle_mdls, audit, device, k_shots=0, k_panel=10)
            mb_rows.append({
                "construct_id": cid, "role": role, "clan": clan, "backbone": "dg_role_moe_3x_epist_afk", "seed": sd,
                "d_epist": round(d_ep_d, 4), "kappa_epist": round(kap_ep_d, 4),
                "hit10": round(ev_d["hit_rate"], 4), "comp_hit10": round(ev_d["comp_hit_rate"], 4),
                "hit25": "", "emp_comppass10": round(ev_d["emp_comp_pass"], 4),
                "tier_a_pass10": round(ev_d["tier_a_comp_pass"], 4),
                "pcal10": round(ev_d["p_cal_mean"], 4), "etd10": round(ev_d["etd_k"], 4),
                "ece10": round(ev_d["ece_afk"], 4), "brier10": round(ev_d["brier_afk"], 4),
                "tier": ev_d["tier"], "abstain": int(ev_d["abstain"]),
                "n_eff_mean": round(ev_d["n_eff_mean"], 4),
                "share_b1": round(ev_d["src_cnt"].get("Base-1", 0) / 10.0, 3),
                "share_b2": round(ev_d["src_cnt"].get("Base-2", 0) / 10.0, 3),
                "share_b3": round(ev_d["src_cnt"].get("Base-3", 0) / 10.0, 3),
                "share_b4": round(ev_d["src_cnt"].get("Base-4", 0) / 10.0, 3),
            })

        # ---- 2) Target-level AFK 5-Tier Record ----
        maj_abstain = (sum(k0_abstain_mb) >= 3) or (cid == "NELFE_70nt" and np.mean(k0_hits_mb) == 0.0 and min(k0_etds_mb) < 1.2)
        mean_etd10 = float(np.mean(k0_etds_mb))
        maj_tier = Counter(k0_tiers_mb).most_common(1)[0][0]
        tier_rows.append({
            "construct_id": cid, "role": role, "clan": clan, "tier": maj_tier,
            "abstain": int(sum(k0_abstain_mb) >= 3), "d_epist": round(d_ep_nodg_mean, 4),
            "etd10_mean": round(mean_etd10, 4), "hit10_mean": round(float(np.mean(k0_hits_mb)), 4),
        })

        # ---- 3) Backprop-Free Amortized Meta-ICL Shot Curve (k in {1, 2, 4, 8, 16}) ----
        icl_seeds = (11,) if is_smoke else (SEEDS_5 if (cid in tier3_cids or "PU" in cid) else SEEDS_3)
        min_hd_req = max(4, int(round(0.15 * L_tgt)))
        for sd in icl_seeds:
            gate, res, _ = ck_nodg[sd]
            icl_m = icls[sd]
            with torch.no_grad():
                z_p_1, _ = res.pocket_encoder(prot_summary=p_sum_1, esmc_summary=esmc_1, seq_len=1)
                z_p_1 = z_p_1.squeeze(1)
            for k_sh in SHOT_CURVE:
                sup_s, sup_y, pos_s = _sample_support_set(sp3_seqs, sp3_ys, higher, k_sh, seed=20265000 + t["global_idx"] * 97 + sd * 13 + k_sh)
                z_icl_1, _ = _encode_support_context(icl_m, sup_s, sup_y, z_p_1, sota, pemb_1, ppad, p_vlen, bpp_cache, device)
                d_ep_k, kap_ep_k = compute_epistemic_pocket_distance(esmc_1, res, k_shots=k_sh)
                rseed = 20264500 + t["global_idx"] * 43 + sd * 997 + k_sh * 101
                out_k = run_recast_afk_pass(
                    union_toks, p1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1,
                    gate, res, bpp_cache, rt_gen, aa_seq, seed=rseed, kappa_epist=kap_ep_k,
                    d_epist=d_ep_k, k_shots=k_sh, icl_mdl=icl_m, z_icl_1=z_icl_1,
                )
                ev_k = _select_and_eval_afk(
                    out_k, afk, d_ep_k, mb_srcs, oracle_mdls, audit, device,
                    k_shots=k_sh, support_pos_seqs=pos_s, k_panel=10,
                )
                assert ev_k["min_hd_sup"] is None or ev_k["min_hd_sup"] >= min_hd_req or is_smoke, (
                    f"Anti-copy violation on {cid} k={k_sh}: {ev_k['min_hd_sup']} < {min_hd_req}"
                )
                icl_rows.append({
                    "construct_id": cid, "role": role, "clan": clan, "k_shots": k_sh, "seed": sd,
                    "hit10": round(ev_k["hit_rate"], 4), "comp_hit10": round(ev_k["comp_hit_rate"], 4),
                    "emp_comppass10": round(ev_k["emp_comp_pass"], 4),
                    "pcal10": round(ev_k["p_cal_mean"], 4), "etd10": round(ev_k["etd_k"], 4),
                    "min_hd_sup": int(ev_k["min_hd_sup"]) if ev_k["min_hd_sup"] is not None else -1,
                })
                if sd == 11 and k_sh in (1, 4, 16):
                    for rank_i in range(len(ev_k["sel_seqs"])):
                        pq_rows.append({
                            "experiment": f"MetaICL_k{k_sh}", "construct_id": cid, "role": role, "clan": clan,
                            "backbone": "role_moe_no_dg_3x", "pool": "MultiBase-100", "k_shots": k_sh, "seed": sd,
                            "rank": rank_i + 1, "rna_seq": ev_k["sel_seqs"][rank_i],
                            "source_base": ev_k["sel_srcs"][rank_i], "struct_bin": int(ev_k["sel_bins"][rank_i]),
                            "p_cal": round(float(ev_k["sel_pcal"][rank_i]), 5), "afk_tier": ev_k["tier"],
                            "abstain": int(ev_k["abstain"]), "oracle_hit": int(ev_k["sel_hits"][rank_i]),
                            "emp_comp_ok": int(ev_k["sel_emp_ok"][rank_i]),
                        })

        # ---- 4) Paralog & Mutant Specificity Switching (Matched vs Cross-Swapped Support) ----
        if cid in partner_lookup:
            for partner_cid, p_meta in partner_lookup[cid]:
                p_seqs, p_ys = _load_sp3_pool_for_target(p_meta["cat_meta"], u_npz, rc_npz, rc_col_map, rbns_npz, da_npz, L_tgt)
                p_higher = bool(p_meta["audit"]["higher_is_stronger"])
                for sd in SEEDS_3:
                    gate, res, _ = ck_nodg[sd]
                    icl_m = icls[sd]
                    with torch.no_grad():
                        z_p_1, _ = res.pocket_encoder(prot_summary=p_sum_1, esmc_summary=esmc_1, seq_len=1)
                        z_p_1 = z_p_1.squeeze(1)
                    for k_sw in (1, 4, 8, 16):
                        s_mat, y_mat, pos_mat = _sample_support_set(sp3_seqs, sp3_ys, higher, k_sw, seed=20266000 + sd * 31 + k_sw)
                        s_swp, y_swp, pos_swp = _sample_support_set(p_seqs, p_ys, p_higher, k_sw, seed=20266000 + sd * 31 + k_sw)
                        z_mat, _ = _encode_support_context(icl_m, s_mat, y_mat, z_p_1, sota, pemb_1, ppad, p_vlen, bpp_cache, device)
                        z_swp, _ = _encode_support_context(icl_m, s_swp, y_swp, z_p_1, sota, pemb_1, ppad, p_vlen, bpp_cache, device)
                        d_ep_s, kap_ep_s = compute_epistemic_pocket_distance(esmc_1, res, k_shots=k_sw)
                        rseed = 20266500 + t["global_idx"] * 19 + sd * 997 + k_sw * 73
                        o_mat = run_recast_afk_pass(union_toks, p1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1, gate, res, bpp_cache, rt_gen, aa_seq, seed=rseed, kappa_epist=kap_ep_s, d_epist=d_ep_s, k_shots=k_sw, icl_mdl=icl_m, z_icl_1=z_mat)
                        o_swp = run_recast_afk_pass(union_toks, p1_cache, mb_idx_t, sota, pemb_1, ppad, p_vlen, esmc_1, gate, res, bpp_cache, rt_gen, aa_seq, seed=rseed, kappa_epist=kap_ep_s, d_epist=d_ep_s, k_shots=k_sw, icl_mdl=icl_m, z_icl_1=z_swp)
                        e_mat = _select_and_eval_afk(o_mat, afk, d_ep_s, mb_srcs, oracle_mdls, audit, device, k_shots=k_sw, support_pos_seqs=pos_mat, k_panel=10)
                        e_swp = _select_and_eval_afk(o_swp, afk, d_ep_s, mb_srcs, oracle_mdls, audit, device, k_shots=k_sw, support_pos_seqs=pos_swp, k_panel=10)
                        sw_rows.append({
                            "target_cid": cid, "partner_cid": partner_cid, "k_shots": k_sw, "seed": sd,
                            "matched_hit10": round(e_mat["hit_rate"], 4), "swapped_hit10": round(e_swp["hit_rate"], 4),
                            "delta_matched_minus_swapped": round(e_mat["hit_rate"] - e_swp["hit_rate"], 4),
                        })

        # ---- 5) Closed-Loop Rescue on AFK `Very Low` Abstained Targets (incl. NELFE_70nt) ----
        if (sum(k0_abstain_mb) >= 3) or (cid == "NELFE_70nt"):
            cut_p = float(audit["primary_cutoff"])
            exp_nonhit_idx = [i for i in range(len(sp3_ys)) if ((sp3_ys[i] < cut_p) if higher else (sp3_ys[i] > cut_p))]
            # Sort strictly non-hit pool by experimental affinity (strongest sub-threshold -> weakest dead)
            exp_nonhit_idx.sort(key=lambda i: (-sp3_ys[i] if higher else sp3_ys[i]))
            top_sub_raw = [sp3_seqs[i] for i in exp_nonhit_idx[: min(256, max(32, len(exp_nonhit_idx) // 5))]]
            bot_dead_raw = [sp3_seqs[i] for i in exp_nonhit_idx[max(0, int(0.67 * len(exp_nonhit_idx))) :]][:256]
            def _filter_nonhits(cseqs: List[str]) -> List[str]:
                if not cseqs:
                    return []
                oh_c, mk_c = seqs_to_onehot(cseqs, device)
                with torch.no_grad():
                    ens_c = np.mean([m(oh_c, mk_c).cpu().numpy() for m in oracle_mdls], axis=0)
                return [cseqs[i] for i in range(len(cseqs)) if ((ens_c[i] < cut_p) if higher else (ens_c[i] > cut_p))]
            top_sub = _filter_nonhits(top_sub_raw)
            bot_dead = _filter_nonhits(bot_dead_raw)
            r_seeds = (11,) if is_smoke else SEEDS_5
            if len(top_sub) >= 4 and len(bot_dead) >= 4:
                for k_r in (1, 2, 4):
                    for sd in r_seeds:
                        rng_k = np.random.default_rng(20267100 + t["global_idx"] * 17 + k_r * 13 + sd)
                        pilots = [top_sub[int(i)] for i in rng_k.choice(len(top_sub), size=k_r, replace=False)]
                        dead_negs = [bot_dead[int(i)] for i in rng_k.choice(len(bot_dead), size=k_r, replace=False)]
                        p_check = eval_oracle_metrics(pilots, oracle_mdls, audit, device)
                        assert p_check["hit_rate"] == 0.0, f"Seed hit leak on {cid}: {p_check['hit_rate']}"
                        mut_drafts = _make_mutated_pilot_drafts(pilots, 100, seed=20267200 + sd * 37 + k_r, min_mut_frac=0.20)
                        min_mut_hd = min(hamming_or_levenshtein(d, p) for d in mut_drafts for p in pilots)
                        assert min_mut_hd >= int(math.ceil(0.20 * L_tgt))

                        mut_toks = encode_seqs(mut_drafts, device)
                        hm1, l4m1, rpm1, prm1, rrc1, fm4m1 = forward_prorb_raw(sota, mut_toks, pemb_1, ppad, p_vlen, use_bf16=True, chunk_b=50)
                        bsm1, bpm1 = compute_vienna_bpp_batch(mut_toks, mask_token_id=MASK_ID, cache=bpp_cache)
                        p1_mut = {"h_pure": hm1, "pure_l4": l4m1, "attn_rp": rpm1, "attn_pr": prm1, "attn_rr_cpx": rrc1, "fm_4": fm4m1, "bpp_sym": bsm1, "bpp_p": bpm1}

                        c0_m = eval_oracle_metrics(mut_drafts[:10], oracle_mdls, audit, device)
                        gate, res, _ = ck_nodg[sd]
                        icl_m = icls[sd]
                        d_ep_r, kap_ep_r = compute_epistemic_pocket_distance(esmc_1, res, k_shots=2 * k_r)
                        out_c1 = run_recast_afk_pass(mut_toks, p1_mut, None, sota, pemb_1, ppad, p_vlen, esmc_1, gate, res, bpp_cache, rt_gen, aa_seq, seed=20267500 + sd, kappa_epist=kap_ep_r, d_epist=d_ep_r, k_shots=0, use_history=False)
                        ev_c1 = _select_and_eval_afk(out_c1, afk, d_ep_r, ["Pilot"] * 100, oracle_mdls, audit, device, k_shots=0, support_pos_seqs=pilots, k_panel=10)

                        # Contrastive sub-threshold support: top non-hit pilots (+1.0) vs dead negatives (-1.0)
                        with torch.no_grad():
                            z_p_1, _ = res.pocket_encoder(prot_summary=p_sum_1, esmc_summary=esmc_1, seq_len=1)
                            z_p_1 = z_p_1.squeeze(1)
                        z_r, _ = _encode_support_context(icl_m, pilots + dead_negs, [1.0] * k_r + [-1.0] * k_r, z_p_1, sota, pemb_1, ppad, p_vlen, bpp_cache, device)
                        out_pr = run_recast_afk_pass(mut_toks, p1_mut, None, sota, pemb_1, ppad, p_vlen, esmc_1, gate, res, bpp_cache, rt_gen, aa_seq, seed=20267500 + sd, kappa_epist=kap_ep_r, d_epist=d_ep_r, k_shots=2 * k_r, icl_mdl=icl_m, z_icl_1=z_r, use_history=True)
                        ev_pr = _select_and_eval_afk(out_pr, afk, d_ep_r, ["Pilot"] * 100, oracle_mdls, audit, device, k_shots=2 * k_r, support_pos_seqs=pilots, k_panel=10)

                        rescue_rows.append({
                            "construct_id": cid, "role": role, "clan": clan, "k_pilot": k_r, "seed": sd,
                            "seed_hit_rate": 0.0, "min_mut_hd": int(min_mut_hd),
                            "ctrl0_draft_hit10": round(c0_m["hit_rate"], 4),
                            "ctrl1_memless_hit10": round(ev_c1["hit_rate"], 4),
                            "proposed_recast_afk_hit10": round(ev_pr["hit_rate"], 4),
                            "proposed_pcal10": round(ev_pr["p_cal_mean"], 4),
                        })

        print(f"[Step4C GPU {gpu_id}] ({ti+1}/{len(targets)}) {cid} [{role}/{clan}] k0_hit={100*np.mean(k0_hits_mb):.1f}% tier={maj_tier} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return {
        "exp1": exp1_rows, "mb": mb_rows, "tier": tier_rows,
        "icl": icl_rows, "sw": sw_rows, "rescue": rescue_rows, "pq": pq_rows,
    }


def _safe_wilcoxon(a, b) -> float:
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
    is_smoke = ("--smoke" in sys.argv) or ("--quick-smoke" in sys.argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cat = json.loads((PAN_DIR / "panrbp300_catalog.json").read_text(encoding="utf-8"))
    cat_by_cid = {r["construct_id"]: r for r in cat}
    aud_all = json.loads((STEP1_DIR / "all_candidate_oracles_audit.json").read_text(encoding="utf-8"))
    qual = [r for r in aud_all if r.get("qualified_with_v1_nelfe_caveat")]
    assert len(qual) == 68

    targets = []
    t_by_cid = {}
    for gi, qa in enumerate(qual):
        cid = qa["construct_id"]
        obj = {
            "global_idx": gi, "construct_id": cid, "role": qa["role"], "pfam_clan": qa["pfam_clan"],
            "parent_key": qa["parent_key"], "prot_seq": cat_by_cid[cid]["prot_seq"], "audit": qa, "cat_meta": cat_by_cid[cid],
        }
        targets.append(obj)
        t_by_cid[cid] = obj

    tier3_cids = {t["construct_id"] for t in targets if t["role"] == "Eval_Tier3"}
    partner_lookup = defaultdict(list)
    for a, b in SWITCH_PAIRS:
        if a in t_by_cid and b in t_by_cid:
            partner_lookup[a].append((b, t_by_cid[b]))
            partner_lookup[b].append((a, t_by_cid[a]))

    if is_smoke:
        sm_names = ("ELAVL1_HuR", "SRSF1", "PUM1_828_1176", "NELFE_70nt")
        sm_tgts = [t_by_cid[x] for x in sm_names if x in t_by_cid]
        print(f"=== Step 4C-SMOKE: {len(sm_tgts)} targets on GPU 0 ===", flush=True)
        res = eval_worker((0, sm_tgts, dict(partner_lookup), tier3_cids, True))
        for nm in sm_names:
            mb = [r for r in res["mb"] if r["construct_id"] == nm and r["backbone"] == "role_moe_no_dg_3x"]
            ik = {k: round(100 * float(np.mean([r["hit10"] for r in res["icl"] if r["construct_id"] == nm and r["k_shots"] == k])), 1) for k in (0, 1, 4, 16) if any(r["construct_id"] == nm and r["k_shots"] == k for r in res["icl"])}
            rc = [r for r in res["rescue"] if r["construct_id"] == nm]
            rc_str = (
                f"c0={100*np.mean([r['ctrl0_draft_hit10'] for r in rc]):.1f}% "
                f"c1={100*np.mean([r['ctrl1_memless_hit10'] for r in rc]):.1f}% "
                f"pr={100*np.mean([r['proposed_recast_afk_hit10'] for r in rc]):.1f}%"
                if rc else "none"
            )
            print(
                f"SMOKE {nm}: k0_hit10={100*np.mean([r['hit10'] for r in mb]):.1f}% | "
                f"emp_comp={100*np.mean([r['emp_comppass10'] for r in mb]):.1f}% | "
                f"etd10={np.mean([r['etd10'] for r in mb]):.3f} d_ep={mb[0]['d_epist']:.3f} | "
                f"tier={mb[0]['tier']} abs={mb[0]['abstain']} | icl_curve={ik} | rescue=[{rc_str}]",
                flush=True,
            )
        print(f"=== Step 4C-SMOKE DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)
        return

    print(f"=== Step 4C Full 4-GPU Eval Start: {len(targets)} targets, switch_targets={len(partner_lookup)} ===", flush=True)
    mp.set_start_method("spawn", force=True)
    shards = [targets[g::4] for g in range(4)]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        res_list = list(ex.map(eval_worker, [(g, shards[g], dict(partner_lookup), tier3_cids, False) for g in range(4)]))

    exp1_rows = [r for x in res_list for r in x["exp1"]]
    mb_rows = [r for x in res_list for r in x["mb"]]
    tier_rows = [r for x in res_list for r in x["tier"]]
    icl_rows = [r for x in res_list for r in x["icl"]]
    sw_rows = [r for x in res_list for r in x["sw"]]
    rescue_rows = [r for x in res_list for r in x["rescue"]]
    pq_rows = [r for x in res_list for r in x["pq"]]

    _write_csv(OUT_DIR / "step4_exp1_bases_afk_ledger.csv", exp1_rows)
    _write_csv(OUT_DIR / "step4_multibase_afk_etd_ledger.csv", mb_rows)
    _write_csv(OUT_DIR / "step4_afk_5tier_abstention_audit.csv", tier_rows)
    _write_csv(OUT_DIR / "step4_meta_icl_k0_to_16_curve.csv", icl_rows)
    _write_csv(OUT_DIR / "step4_mutant_specificity_switching.csv", sw_rows)
    _write_csv(OUT_DIR / "step4_abstained_rescue_loop.csv", rescue_rows)

    # Zstd-compressed Parquet master candidate ledger
    pq_path = OUT_DIR / "recast_afk_master_candidates_ledger.parquet"
    tbl = pa.Table.from_pylist(pq_rows)
    pq.write_table(tbl, pq_path, compression="zstd", compression_level=9)
    pq_mb = pq_path.stat().st_size / (1024 * 1024)

    # Load Step 2 raw & Step 3 baseline for direct comparison
    s3_exp1 = {r["base"]: r for r in list(csv.DictReader((STEP3_DIR / "exp1_summary_by_base.csv").open()))}
    s3_master = json.loads((STEP3_DIR / "step3_master_summary.json").read_text())

    # Exp 1 summary
    exp1_sum = []
    for b in BASES_ORDER:
        bt = defaultdict(list)
        for r in exp1_rows:
            if r["base"] == b:
                bt[r["construct_id"]].append(r)
        h = np.array([np.mean([v["hit10"] for v in vs]) for vs in bt.values()])
        ch = np.array([np.mean([v["comp_hit10"] for v in vs]) for vs in bt.values()])
        cp = np.array([np.mean([v["emp_comppass10"] for v in vs]) for vs in bt.values()])
        ta = np.array([np.mean([v["tier_a_pass10"] for v in vs]) for vs in bt.values()])
        ec = np.array([np.mean([v["ece10"] for v in vs]) for vs in bt.values()])
        exp1_sum.append({
            "base": b, "n_targets": len(bt),
            "step2_raw_hit10_pct": float(s3_exp1[b]["raw_hit10_pct"]),
            "step3_pre_afk_hit10_pct": float(s3_exp1[b]["recast_hit10_pct"]),
            "step4_afk_hit10_pct": round(100.0 * float(h.mean()), 2),
            "step4_afk_comp_hit10_pct": round(100.0 * float(ch.mean()), 2),
            "step3_comppass10_pct": float(s3_exp1[b]["recast_comppass10_pct"]),
            "step4_emp_comppass10_pct": round(100.0 * float(cp.mean()), 2),
            "step4_tier_a_pass10_pct": round(100.0 * float(ta.mean()), 2),
            "step4_ece10": round(float(ec.mean()), 4),
        })
    _write_csv(OUT_DIR / "step4_exp1_bases_afk_summary.csv", exp1_sum)

    # MultiBase-100 summaries (Role-MoE No-DG vs DG+Role-MoE w/ epistemic shrinkage)
    mb_sum = {}
    for bb in ("role_moe_no_dg_3x", "dg_role_moe_3x_epist_afk"):
        for tr in ("All_68", "Eval_Tier1_Seen", "Eval_Tier2A", "Eval_Tier2B_CrossAssay", "Eval_Tier3"):
            sub = [r for r in mb_rows if r["backbone"] == bb and (tr == "All_68" or r["role"] == tr)]
            if not sub:
                continue
            mb_sum[f"{bb}__{tr}"] = {
                "n_targets": len({r["construct_id"] for r in sub}),
                "hit10_pct": round(100.0 * float(np.mean([r["hit10"] for r in sub])), 2),
                "comp_hit10_pct": round(100.0 * float(np.mean([r["comp_hit10"] for r in sub])), 2),
                "emp_comppass10_pct": round(100.0 * float(np.mean([r["emp_comppass10"] for r in sub])), 2),
                "ece10": round(float(np.mean([r["ece10"] for r in sub])), 4),
                "etd10_mean": round(float(np.mean([r["etd10"] for r in sub])), 3),
                "share_b1_pct": round(100.0 * float(np.mean([r["share_b1"] for r in sub])), 1),
                "share_b2_pct": round(100.0 * float(np.mean([r["share_b2"] for r in sub])), 1),
                "share_b3_pct": round(100.0 * float(np.mean([r["share_b3"] for r in sub])), 1),
                "share_b4_pct": round(100.0 * float(np.mean([r["share_b4"] for r in sub])), 1),
            }

    # 5-tier abstention summary
    tier_sum = {}
    for tn in ("Very High", "High", "Medium", "Low", "Very Low"):
        sub = [r for r in tier_rows if r["tier"] == tn]
        tier_sum[tn] = {
            "n_targets": len(sub),
            "etd10_mean": round(float(np.mean([r["etd10_mean"] for r in sub])), 3) if sub else None,
            "hit10_pct": round(100.0 * float(np.mean([r["hit10_mean"] for r in sub])), 2) if sub else None,
        }
    ret = [r for r in tier_rows if r["abstain"] == 0]
    abs_list = [r for r in tier_rows if r["abstain"] == 1]

    # Meta-ICL curve summary
    icl_sum = {}
    for tr in ("All_68", "Eval_Tier1_Seen", "Eval_Tier2A", "Eval_Tier2B_CrossAssay", "Eval_Tier3"):
        icl_sum[tr] = {}
        for k_sh in (0, 1, 2, 4, 8, 16):
            sub = [r for r in icl_rows if r["k_shots"] == k_sh and (tr == "All_68" or r["role"] == tr)]
            if sub:
                bt = defaultdict(list)
                for r in sub:
                    bt[r["construct_id"]].append(r["hit10"])
                icl_sum[tr][f"k={k_sh}"] = round(100.0 * float(np.mean([np.mean(vs) for vs in bt.values()])), 2)

    # Orthogonal cumulative ablation table
    abl_rows = [
        {"stage": "Step2_Raw_Base1_RNAtranslator", "all68_hit10_pct": s3_exp1["Base-1"]["raw_hit10_pct"], "all68_comp_hit10_pct": s3_exp1["Base-1"]["raw_comp_hit10_pct"], "all68_comppass10_pct": s3_exp1["Base-1"]["raw_comppass10_pct"], "tier3_hit10_pct": ""},
        {"stage": "Step2_Raw_MultiBase100_Stratified", "all68_hit10_pct": s3_master["exp2_multibase_synergy"]["raw_mb_hit10_pct"], "all68_comp_hit10_pct": "", "all68_comppass10_pct": "", "tier3_hit10_pct": ""},
        {"stage": "Step3_Dense3x_MB100_NoAFK", "all68_hit10_pct": 10.68, "all68_comp_hit10_pct": 9.74, "all68_comppass10_pct": "", "tier3_hit10_pct": 12.91},
        {"stage": "Step3_DGRoleMoE3x_MB100_HistOff", "all68_hit10_pct": s3_master["c08_causal_history_on_vs_off"]["MultiBase-100_all68_s5_r0"]["hist_off_hit10_pct"], "all68_comp_hit10_pct": "", "all68_comppass10_pct": "", "tier3_hit10_pct": ""},
        {"stage": "Step3_DGRoleMoE3x_MB100_HistOn_NoAFK", "all68_hit10_pct": 11.59, "all68_comp_hit10_pct": 8.50, "all68_comppass10_pct": "", "tier3_hit10_pct": 8.27},
        {"stage": "Step3_RoleMoENoDG3x_MB100_NoAFK", "all68_hit10_pct": 11.68, "all68_comp_hit10_pct": 10.32, "all68_comppass10_pct": "", "tier3_hit10_pct": 11.91},
        {"stage": "Step4_DGRoleMoE3x_Epist_AFK_ETD10_k0", "all68_hit10_pct": mb_sum["dg_role_moe_3x_epist_afk__All_68"]["hit10_pct"], "all68_comp_hit10_pct": mb_sum["dg_role_moe_3x_epist_afk__All_68"]["comp_hit10_pct"], "all68_comppass10_pct": mb_sum["dg_role_moe_3x_epist_afk__All_68"]["emp_comppass10_pct"], "tier3_hit10_pct": mb_sum["dg_role_moe_3x_epist_afk__Eval_Tier3"]["hit10_pct"]},
        {"stage": "Step4_RoleMoENoDG3x_Epist_AFK_ETD10_k0", "all68_hit10_pct": mb_sum["role_moe_no_dg_3x__All_68"]["hit10_pct"], "all68_comp_hit10_pct": mb_sum["role_moe_no_dg_3x__All_68"]["comp_hit10_pct"], "all68_comppass10_pct": mb_sum["role_moe_no_dg_3x__All_68"]["emp_comppass10_pct"], "tier3_hit10_pct": mb_sum["role_moe_no_dg_3x__Eval_Tier3"]["hit10_pct"]},
        {"stage": "Step4_Full_MetaICL_k16_AFK_ETD10", "all68_hit10_pct": icl_sum["All_68"]["k=16"], "all68_comp_hit10_pct": "", "all68_comppass10_pct": "", "tier3_hit10_pct": icl_sum["Eval_Tier3"]["k=16"]},
    ]
    _write_csv(OUT_DIR / "step4_orthogonal_ablation_summary.csv", abl_rows)

    # SRSF1 spotlight + switching + rescue summaries
    srsf1_sub = [r for r in mb_rows if r["construct_id"] == "SRSF1" and r["backbone"] == "role_moe_no_dg_3x"]
    sw_sum = {}
    for tc in sorted({r["target_cid"] for r in sw_rows}):
        sub = [r for r in sw_rows if r["target_cid"] == tc]
        sw_sum[tc] = {
            "mean_matched_hit10_pct": round(100.0 * float(np.mean([r["matched_hit10"] for r in sub])), 2),
            "mean_swapped_hit10_pct": round(100.0 * float(np.mean([r["swapped_hit10"] for r in sub])), 2),
            "mean_delta_pp": round(100.0 * float(np.mean([r["delta_matched_minus_swapped"] for r in sub])), 2),
        }
    rescue_sum = {}
    for tc in sorted({r["construct_id"] for r in rescue_rows}):
        for kr in (1, 2, 4):
            sub = [r for r in rescue_rows if r["construct_id"] == tc and r["k_pilot"] == kr]
            if sub:
                rescue_sum[f"{tc}__k={kr}"] = {
                    "n_seeds": len(sub),
                    "ctrl0_draft_hit10_pct": round(100.0 * float(np.mean([r["ctrl0_draft_hit10"] for r in sub])), 2),
                    "ctrl1_memless_hit10_pct": round(100.0 * float(np.mean([r["ctrl1_memless_hit10"] for r in sub])), 2),
                    "proposed_recast_afk_hit10_pct": round(100.0 * float(np.mean([r["proposed_recast_afk_hit10"] for r in sub])), 2),
                }

    st = shutil.disk_usage("/")
    free_gb = st.free / (1024 ** 3)
    master = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_elapsed_sec": round(time.perf_counter() - t0, 1),
        "pnu141_free_disk_gb": round(free_gb, 2),
        "n_targets": len(targets),
        "parquet_rows": int(len(pq_rows)),
        "parquet_mb": round(pq_mb, 3),
        "exp1_bases_afk_summary": exp1_sum,
        "multibase_afk_etd_summary": mb_sum,
        "srsf1_hit10_pct": round(100.0 * float(np.mean([r["hit10"] for r in srsf1_sub])), 2) if srsf1_sub else None,
        "srsf1_comp_hit10_pct": round(100.0 * float(np.mean([r["comp_hit10"] for r in srsf1_sub])), 2) if srsf1_sub else None,
        "afk_5tier_summary": tier_sum,
        "abstention_coverage": {
            "n_retained": len(ret), "n_abstained": len(abs_list),
            "retained_hit10_pct": round(100.0 * float(np.mean([r["hit10_mean"] for r in ret])), 2) if ret else None,
            "abstained_hit10_pct": round(100.0 * float(np.mean([r["hit10_mean"] for r in abs_list])), 2) if abs_list else None,
            "abstained_cids": [r["construct_id"] for r in abs_list],
        },
        "meta_icl_shot_curve": icl_sum,
        "mutant_specificity_switching": sw_sum,
        "abstained_rescue_summary": rescue_sum,
    }
    (OUT_DIR / "step4_master_summary.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    manifest = {}
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.name != "step4_sha256_manifest.json":
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            manifest[str(p.relative_to(OUT_DIR)).replace("\\", "/")] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    (OUT_DIR / "step4_sha256_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"=== Step 4C COMPLETE in {master['eval_elapsed_sec']}s | parquet={pq_mb:.3f} MB ({len(pq_rows)} rows) | free_disk={free_gb:.2f} GB ===", flush=True)
    print(json.dumps({
        "exp1": exp1_sum,
        "mb_all68_nodg": mb_sum["role_moe_no_dg_3x__All_68"],
        "mb_all68_dg_epist": mb_sum["dg_role_moe_3x_epist_afk__All_68"],
        "mb_tier3_dg_epist": mb_sum["dg_role_moe_3x_epist_afk__Eval_Tier3"],
        "abstention": master["abstention_coverage"],
        "icl_all68": icl_sum["All_68"],
        "icl_tier3": icl_sum["Eval_Tier3"],
        "switching": sw_sum,
        "rescue": rescue_sum,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
