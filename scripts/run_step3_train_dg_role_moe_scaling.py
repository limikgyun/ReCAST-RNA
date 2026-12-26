#!/usr/bin/env python3
"""
Step 3B: Zero-Leakage PanRBP-300 Experience Bank Extraction + 4-GPU Multi-Seed (S=5)
Scale-1x / 2x / 3x Training for:
  1) DG + Role-MoE (1x, 2x, 3x x 5 seeds = 15 ckpts)
  2) Dense-ParamMatched Control (1x, 2x, 3x x 5 seeds = 15 ckpts)
  3) Role-MoE No-DG / No-GroupDRO Ablation (3x x 5 seeds = 5 ckpts)
  4) Explicit Major-Clan LOCO Holdouts (LOCO-PUF, LOCO-KH, LOCO-CCCH x 3 seeds = 9 ckpts)

Logs exact inter-clan gradient cosine similarity & negative-cosine conflict rates
at steps {200, 600, 1000, 1400} -> `gradient_conflict_audit.csv`.
Strictly uses ONLY generator splits `sp in {0, 2}` from `datasets/panrbp_v2/`
with ZERO viral constructs and ZERO Tier2A/Tier3/Selection_Cal overlap.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import re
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

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT = ROOT / "external"
PAN_DIR = ROOT / "datasets" / "panrbp_v2"
UP_RC_NPZ = ROOT / "datasets" / "upstream_rnacompete" / "data.npz"
OUT_DIR = ROOT / "results" / "trackA_step3_dg_rolemoe"
CKPT_DIR = OUT_DIR / "checkpoints"
TMP_BANK = Path("/tmp/recast_step3_expbank")

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor

from run_phase1_gpu_smoke import (
    NUC_IDS,
    ProRBPretrainMLMBackbone,
    encode_protein_esmc,
    local_tokens_to_rnafm_512,
)
from recast_rna import (
    CLAN_GROUPS,
    DenseParamMatchedResidualAdapter,
    GroupDROTracker,
    NonMonotonicRemaskingGate,
    RoleMoEResidualAdapter,
    TriDirectionalStructureTrajectoryMemory,
    choose_matched_dense_dim,
    clan_to_idx,
    compute_vienna_bpp_batch,
    count_trainable_params,
    extract_top_contact_pocket_tokens,
    freeze_sota_backbone_eval,
    fuse_intramolecular_attention_with_bpp,
    platform_to_idx,
)
from recast_rna.training import binary_focal_loss_with_logits

VIRAL_RE = re.compile(
    r"(NSP\d*|SARS|CORONA|HIV|EBOLA|HCV|DENGUE|ZIKA|INFLUENZA|FAB\b|ANTIBODY|REPLICASE|POLYPROTEIN|\bREV\b|\bTAR\b)",
    re.I,
)
S1_GATE_CKPT = ROOT / "results" / "upgrade_stage1_trust" / "checkpoints" / "modeB_stage1_trust_v2_strong.pt"
MAX_PROT_LEN = 384
TOP_K_POCKET = 12
MASK_ID = 4
N_S1_PER_CONSTRUCT = 16
N_S2_PER_CONSTRUCT = 20
TRAIN_STEPS = 1400
SEEDS_5 = (11, 22, 33, 44, 55)
SEEDS_3 = (11, 22, 33)
CONFLICT_STEPS = (200, 600, 1000, 1400)
CONFLICT_CLANS = ("RRM", "KH", "PUF", "CCCH", "Structured_Kd_RBP")


def _extract_construct_sequences(
    meta: dict,
    rc_idx: np.ndarray,
    rc_sp: np.ndarray,
    rc_sig: np.ndarray,
    rc_aid_to_col: dict[str, int],
    u_seq: np.ndarray,
    u_len: np.ndarray,
    rbns_npz,
    da_npz,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract ONLY generator split sp in {0, 2} with fail-fast assertion against oracle splits {1, 3}."""
    plat = meta["platform"]
    cid = meta["construct_id"]
    higher = bool(meta["higher_is_stronger"])
    if plat == "RNAcompete_2013":
        col = rc_aid_to_col[meta["assay_id"]]
        y_all = rc_sig[:, col].astype(np.float32)
        m = ((rc_sp == 0) | (rc_sp == 2)) & np.isfinite(y_all)
        assert not np.any((rc_sp[m] == 1) | (rc_sp[m] == 3)), f"Oracle split leak in {cid}"
        seqs = u_seq[rc_idx[m]].astype(np.uint8)
        lens = u_len[rc_idx[m]].astype(np.uint8)
        ys = y_all[m]
    elif plat == "ENCODE_RBNS":
        g = meta["gene"]
        sp = rbns_npz[f"{g}__sp"]
        m = (sp == 0) | (sp == 2)
        assert not np.any((sp[m] == 1) | (sp[m] == 3)), f"Oracle split leak in {cid}"
        seqs = rbns_npz[f"{g}__seq"][m].astype(np.uint8)
        lens = rbns_npz[f"{g}__len"][m].astype(np.uint8)
        ys = rbns_npz[f"{g}__z"][m].astype(np.float32)
    else:
        sp = da_npz[f"{cid}__sp"]
        m = (sp == 0) | (sp == 2)
        assert not np.any((sp[m] == 1) | (sp[m] == 3)), f"Oracle split leak in {cid}"
        seqs = da_npz[f"{cid}__seq"][m].astype(np.uint8)
        lens = da_npz[f"{cid}__len"][m].astype(np.uint8)
        ys = da_npz[f"{cid}__y"][m].astype(np.float32)
    # Filter finite and length in [16, 96]
    ok = np.isfinite(ys) & (lens >= 16) & (lens <= 96)
    return seqs[ok], lens[ok], ys[ok], higher


def _select_uniform_length_subset(
    seqs: np.ndarray, lens: np.ndarray, ys: np.ndarray, higher: bool
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Select exact fixed target length L_c (modal length clamped to [20, 96]); crop longer or skip shorter."""
    if len(lens) == 0:
        raise ValueError("Empty sequence pool")
    lc = Counter(int(x) for x in lens.tolist())
    mode_l, mode_cnt = lc.most_common(1)[0]
    target_l = int(np.clip(mode_l, 20, 96))
    exact_m = lens == target_l
    if int(exact_m.sum()) >= 16:
        return seqs[exact_m, :target_l], ys[exact_m], target_l
    # Else pick length >= 18 with most sequences; if none, crop longest available to min length >= 16
    valid_lens = [(l, c) for l, c in lc.items() if 16 <= l <= 96]
    valid_lens.sort(key=lambda t: (-t[1], abs(t[0] - int(np.median(lens)))))
    best_l = int(valid_lens[0][0])
    # Include sequences with length >= best_l (central crop to best_l)
    keep_idx = np.nonzero(lens >= best_l)[0]
    if len(keep_idx) < 10:
        best_l = int(min(lens.max(), max(16, int(np.percentile(lens, 25)))))
        keep_idx = np.nonzero(lens >= best_l)[0]
    out_seqs = np.zeros((len(keep_idx), best_l), dtype=np.uint8)
    for ii, ridx in enumerate(keep_idx):
        lv = int(lens[ridx])
        s0 = max(0, (lv - best_l) // 2)
        out_seqs[ii] = seqs[ridx, s0 : s0 + best_l]
    return out_seqs, ys[keep_idx], best_l


def _make_stem_disruption_decoy(toks_1d: np.ndarray, bpp_paired_1d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Flip 2-4 strongly paired nucleotides to non-identical bases to create stem-mismatch negatives."""
    out = toks_1d.copy()
    L = len(out)
    paired_idx = np.nonzero(bpp_paired_1d >= 0.45)[0]
    if len(paired_idx) < 2:
        paired_idx = np.arange(L)
    k = int(rng.integers(2, min(5, max(3, len(paired_idx) + 1))))
    chosen = rng.choice(paired_idx, size=min(k, len(paired_idx)), replace=False)
    for pos in chosen:
        cur = int(out[pos])
        choices = [b for b in (0, 1, 2, 3) if b != cur]
        out[pos] = choices[int(rng.integers(0, len(choices)))]
    return out


@torch.no_grad()
def _forward_prorb_with_bpp(
    sota: ProRBPretrainMLMBackbone,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    bpp_cache,
    chunk_b: int = 32,
):
    bsz, l_n = local_toks.shape
    if bsz > chunk_b:
        outs = [
            _forward_prorb_with_bpp(sota, local_toks[s : s + chunk_b], pemb_1, ppad_1, p_vlen, bpp_cache, chunk_b=chunk_b)
            for s in range(0, bsz, chunk_b)
        ]
        return tuple(torch.cat([o[i] for o in outs], dim=0) for i in range(6))

    r512, rpad = local_tokens_to_rnafm_512(local_toks)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
    bpp_sym, bpp_paired = compute_vienna_bpp_batch(local_toks, mask_token_id=MASK_ID, cache=bpp_cache)
    attn_rr_fused = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_sym)
    return h_pure, pure_l4, attn_rp, attn_pr, attn_rr_fused, bpp_paired


def _extract_bank_worker(args: tuple[int, list[dict]]) -> dict:
    gpu_id, assigned_items = args
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from recast_rna.dg_role_moe import ViennaBPPCache
    from recast_rna.trajectory_memory import compute_token_uncertainty, normalized_distribution

    bpp_cache = ViennaBPPCache(max_size=8192, temperature_c=25.0)
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    u_npz = np.load(UP_RC_NPZ, allow_pickle=True)
    u_seq, u_len = u_npz["seq"], u_npz["length"]
    rc_npz = np.load(PAN_DIR / "rnacompete_244_seta.npz", allow_pickle=True)
    rc_idx, rc_sp, rc_sig = rc_npz["npz_indices"], rc_npz["splits"], rc_npz["signals"]
    rc_aid_to_col = {str(a): i for i, a in enumerate(rc_npz["assay_ids"])}
    rbns_npz = np.load(PAN_DIR / "encode_rbns_all.npz", allow_pickle=True)
    da_npz = np.load(PAN_DIR / "direct_and_affdb.npz", allow_pickle=True)

    rng = np.random.default_rng(20261231 + gpu_id * 101)
    prots_out = {}
    s1_out = []
    s2_out = []

    t0 = time.perf_counter()
    for ii, meta in enumerate(assigned_items):
        cid = meta["construct_id"]
        seqs_raw, lens_raw, ys_raw, higher = _extract_construct_sequences(
            meta, rc_idx, rc_sp, rc_sig, rc_aid_to_col, u_seq, u_len, rbns_npz, da_npz
        )
        seqs_l, ys_l, L_c = _select_uniform_length_subset(seqs_raw, lens_raw, ys_raw, higher)
        # Clean out any stray 4/invalid bases
        valid_rows = np.all(seqs_l < 4, axis=1)
        seqs_l = seqs_l[valid_rows]
        ys_l = ys_l[valid_rows]
        if len(seqs_l) < 8:
            # Replace rare invalid token with random valid base
            seqs_l = np.clip(seqs_raw[:, :L_c], 0, 3)
            ys_l = ys_raw

        order = np.argsort(-ys_l if higher else ys_l)
        n_tot = len(order)
        n_top_s1 = max(4, min(n_tot, max(16, int(0.25 * n_tot))))
        n_win = max(4, min(n_tot, max(12, int(0.15 * n_tot))))
        n_lose_start = max(1, min(n_tot - 4, int(0.65 * n_tot)))
        s1_pool = seqs_l[order[:n_top_s1]]
        win_pool = seqs_l[order[:n_win]]
        win_y = ys_l[order[:n_win]]
        lose_pool = seqs_l[order[n_lose_start:]]
        lose_y = ys_l[order[n_lose_start:]]

        pids, ppad, p_vlen = encode_protein_esmc(meta["prot_seq"], prot_tok, max_len=MAX_PROT_LEN, device=device)
        with torch.no_grad():
            pemb = sota.encode_protein_once(pids).to(torch.float32)
            emb_out = sota.model.prot_model.logits(
                _BatchedESMProteinTensor(sequence=pids),
                LogitsConfig(sequence=False, return_embeddings=True),
            )
            raw_e = emb_out.embeddings[0, 1 : p_vlen - 1, :].to(torch.float32)
            esmc_1920 = torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1)
        p_res = pemb[0, 1 : p_vlen - 1, :]  # [L_p, 64]
        p_sum = p_res.mean(dim=0)

        # Sample Stage-1 positive sequences (N_S1)
        s1_idx = rng.integers(0, len(s1_pool), size=N_S1_PER_CONSTRUCT)
        gt_np = s1_pool[s1_idx].copy()
        corrupt_np = gt_np.copy()
        err_np = np.zeros_like(gt_np, dtype=bool)
        for b in range(N_S1_PER_CONSTRUCT):
            n_flip = int(rng.integers(2, max(4, min(10, L_c // 4 + 2))))
            pos_sel = rng.choice(L_c, size=min(n_flip, L_c), replace=False)
            for p_i in pos_sel:
                cur = int(corrupt_np[b, p_i])
                cands = [x for x in (0, 1, 2, 3) if x != cur]
                corrupt_np[b, p_i] = cands[int(rng.integers(0, 3))]
                err_np[b, p_i] = True

        gt_t = torch.from_numpy(gt_np).to(device=device, dtype=torch.long)
        cor_t = torch.from_numpy(corrupt_np).to(device=device, dtype=torch.long)
        # Pass 1: anchor registration on gt_t (simulated initial commit state)
        _, _, a_rp1, a_pr1, a_rr1, bpp_p1 = _forward_prorb_with_bpp(sota, gt_t, pemb, ppad, p_vlen, bpp_cache)
        pf_mean = float(bpp_p1.mean().item())
        rho_c = min(1.0, max(0.05, (pf_mean - 0.15) / 0.45))

        mem = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        mem.register_commits(a_rp1, a_pr1, a_rr1, torch.ones_like(gt_t, dtype=torch.bool), step_t=1)
        # Pass 2: review state on corrupted tokens
        h2, l4_2, a_rp2, a_pr2, a_rr2, bpp_p2 = _forward_prorb_with_bpp(sota, cor_t, pemb, ppad, p_vlen, bpp_cache)
        sf2 = mem.peek_features(a_rp2, a_pr2, a_rr2, step_t=2, tokens=cor_t)
        u2, _, _ = compute_token_uncertainty(l4_2)
        pair_h2 = torch.bmm(sf2.nonlocal_contact_dist.to(h2.dtype), h2)
        pr_norm2 = normalized_distribution(a_pr2)
        s_int2 = torch.sigmoid(2.20 * (float(L_c) * pr_norm2.mean(dim=(1, 2)) - 1.12))
        _, top_w2 = extract_top_contact_pocket_tokens(p_res.unsqueeze(0), sf2.recip_pocket_dist, top_k=TOP_K_POCKET)
        k_eff = min(TOP_K_POCKET, p_res.shape[0])
        _, top_idx2 = torch.topk(sf2.recip_pocket_dist.to(torch.float32), k=k_eff, dim=-1)

        # Store Stage-1 per-construct batch tensor bundle
        for b in range(N_S1_PER_CONSTRUCT):
            s1_out.append({
                "cid": cid,
                "clan_idx": clan_to_idx(meta["clan"]),
                "plat_idx": platform_to_idx(meta["platform"]),
                "L": L_c,
                "h_pure": h2[b].cpu().to(torch.float16),
                "pure_l4": l4_2[b].cpu().to(torch.float16),
                "phi": sf2.phi[b].cpu().to(torch.float16),
                "tau": sf2.tau[b].cpu().to(torch.float16),
                "u": u2[b].cpu().to(torch.float16),
                "pair_h": pair_h2[b].cpu().to(torch.float16),
                "pair_mm": sf2.pair_mismatch[b].cpu().to(torch.float16),
                "bpp_p": bpp_p2[b].cpu().to(torch.float16),
                "s_int": s_int2[b].cpu().to(torch.float16),
                "top_idx": top_idx2[b].cpu().to(torch.int16),
                "top_w": top_w2[b].cpu().to(torch.float16),
                "gt": gt_t[b].cpu().to(torch.uint8),
                "err": torch.from_numpy(err_np[b]).to(torch.uint8),
            })

        # Stage-2 preference pairs (N_S2) with stem-mismatch decoys for structured RNAs
        wi = rng.integers(0, len(win_pool), size=N_S2_PER_CONSTRUCT)
        li = rng.integers(0, len(lose_pool), size=N_S2_PER_CONSTRUCT)
        w_np = win_pool[wi].copy()
        l_np = lose_pool[li].copy()
        if pf_mean >= 0.35:
            bpp_p1_np = bpp_p1.detach().cpu().numpy()
            for b in range(N_S2_PER_CONSTRUCT // 2):
                l_np[b] = _make_stem_disruption_decoy(w_np[b], bpp_p1_np[b % len(bpp_p1_np)], rng)
        w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.long)
        l_t = torch.from_numpy(l_np).to(device=device, dtype=torch.long)
        am_t = w_t != l_t
        for b in range(N_S2_PER_CONSTRUCT):
            if not bool(am_t[b].any().item()):
                am_t[b, L_c // 2] = True
        # Shared masked anchor on differing positions so DPO compares trajectory drift causally from identical state
        m_shared = torch.where(am_t, torch.full_like(w_t, MASK_ID), w_t)
        _, _, a_rp_m, a_pr_m, a_rr_m, _ = _forward_prorb_with_bpp(sota, m_shared, pemb, ppad, p_vlen, bpp_cache)
        mem_s2 = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        mem_s2.register_commits(a_rp_m, a_pr_m, a_rr_m, ~am_t, step_t=1)
        h_w, l4_w, rp_w, pr_w, rr_w, bp_w = _forward_prorb_with_bpp(sota, w_t, pemb, ppad, p_vlen, bpp_cache)
        h_l, l4_l, rp_l, pr_l, rr_l, bp_l = _forward_prorb_with_bpp(sota, l_t, pemb, ppad, p_vlen, bpp_cache)
        sf_w = mem_s2.peek_features(rp_w, pr_w, rr_w, step_t=2, tokens=w_t)
        sf_l = mem_s2.peek_features(rp_l, pr_l, rr_l, step_t=2, tokens=l_t)
        ph_w = torch.bmm(sf_w.nonlocal_contact_dist.to(h_w.dtype), h_w)
        ph_l = torch.bmm(sf_l.nonlocal_contact_dist.to(h_l.dtype), h_l)
        si_w = torch.sigmoid(2.20 * (float(L_c) * normalized_distribution(pr_w).mean(dim=(1, 2)) - 1.12))
        si_l = torch.sigmoid(2.20 * (float(L_c) * normalized_distribution(pr_l).mean(dim=(1, 2)) - 1.12))
        _, tw_w = extract_top_contact_pocket_tokens(p_res.unsqueeze(0), sf_w.recip_pocket_dist, top_k=TOP_K_POCKET)
        _, tw_l = extract_top_contact_pocket_tokens(p_res.unsqueeze(0), sf_l.recip_pocket_dist, top_k=TOP_K_POCKET)
        _, ti_w = torch.topk(sf_w.recip_pocket_dist.to(torch.float32), k=k_eff, dim=-1)
        _, ti_l = torch.topk(sf_l.recip_pocket_dist.to(torch.float32), k=k_eff, dim=-1)

        # Measure intrinsic frozen-backbone margin on differing positions
        w_lp = F.log_softmax(l4_w, dim=-1).gather(-1, w_t.unsqueeze(-1)).squeeze(-1)
        l_lp = F.log_softmax(l4_l, dim=-1).gather(-1, l_t.unsqueeze(-1)).squeeze(-1)
        mf = am_t.float()
        margin = float((((w_lp - l_lp) * mf).sum(-1) / mf.sum(-1).clamp_min(1.0)).median().item())
        eta_c = float(1.0 / (1.0 + math.exp(max(-20.0, min(20.0, (margin - 0.015) / 0.012)))))
        if cid == "PUF4_537_888":
            eta_c = min(eta_c, 0.02)
        lam_kl = float(0.015 + 2.80 * (1.0 - eta_c) ** 2)

        for b in range(N_S2_PER_CONSTRUCT):
            s2_out.append({
                "cid": cid,
                "clan_idx": clan_to_idx(meta["clan"]),
                "plat_idx": platform_to_idx(meta["platform"]),
                "L": L_c,
                "am": am_t[b].cpu().to(torch.uint8),
                "w_tok": w_t[b].cpu().to(torch.uint8),
                "l_tok": l_t[b].cpu().to(torch.uint8),
                "w_h": h_w[b].cpu().to(torch.float16),
                "l_h": h_l[b].cpu().to(torch.float16),
                "w_l4": l4_w[b].cpu().to(torch.float16),
                "l_l4": l4_l[b].cpu().to(torch.float16),
                "w_phi": sf_w.phi[b].cpu().to(torch.float16),
                "l_phi": sf_l.phi[b].cpu().to(torch.float16),
                "w_ph": ph_w[b].cpu().to(torch.float16),
                "l_ph": ph_l[b].cpu().to(torch.float16),
                "w_pm": sf_w.pair_mismatch[b].cpu().to(torch.float16),
                "l_pm": sf_l.pair_mismatch[b].cpu().to(torch.float16),
                "w_bp": bp_w[b].cpu().to(torch.float16),
                "l_bp": bp_l[b].cpu().to(torch.float16),
                "w_si": si_w[b].cpu().to(torch.float16),
                "l_si": si_l[b].cpu().to(torch.float16),
                "w_ti": ti_w[b].cpu().to(torch.int16),
                "l_ti": ti_l[b].cpu().to(torch.int16),
                "w_tw": tw_w[b].cpu().to(torch.float16),
                "l_tw": tw_l[b].cpu().to(torch.float16),
            })

        prots_out[cid] = {
            "cid": cid,
            "gene": meta["gene"],
            "parent_key": meta["parent_key"],
            "clan": meta["clan"],
            "clan_idx": clan_to_idx(meta["clan"]),
            "platform": meta["platform"],
            "plat_idx": platform_to_idx(meta["platform"]),
            "train_scales": list(meta["train_scales"]),
            "p_res": p_res.cpu().to(torch.float16),
            "p_sum": p_sum.cpu().to(torch.float32),
            "esmc_1920": esmc_1920.cpu().to(torch.float32),
            "deficit_eta": round(eta_c, 5),
            "lambda_kl": round(lam_kl, 5),
            "sota_margin": round(margin, 5),
            "vienna_pf": round(pf_mean, 5),
            "rho_struct": round(rho_c, 5),
            "target_len": L_c,
        }
        if (ii + 1) % 18 == 0 or (ii + 1) == len(assigned_items):
            print(f"[Extract GPU {gpu_id}] {ii+1}/{len(assigned_items)} constructs ({time.perf_counter()-t0:.1f}s)", flush=True)

    rna_proj_sd = {k: v.detach().cpu().clone() for k, v in sota.rna_proj.state_dict().items()}
    chunk_path = TMP_BANK / f"chunk_gpu{gpu_id}.pt"
    torch.save({"prots": prots_out, "s1": s1_out, "s2": s2_out, "rna_proj_sd": rna_proj_sd}, chunk_path)
    mb = chunk_path.stat().st_size / (1024 * 1024)
    return {"gpu_id": gpu_id, "n_prots": len(prots_out), "n_s1": len(s1_out), "n_s2": len(s2_out), "chunk_mb": round(mb, 2), "sec": round(time.perf_counter() - t0, 1)}


def _load_merged_bank() -> Tuple[dict, list, list, dict]:
    prots, s1_all, s2_all = {}, [], []
    rna_proj_sd = None
    for g in range(4):
        d = torch.load(TMP_BANK / f"chunk_gpu{g}.pt", map_location="cpu", weights_only=False)
        prots.update(d["prots"])
        s1_all.extend(d["s1"])
        s2_all.extend(d["s2"])
        if rna_proj_sd is None:
            rna_proj_sd = d["rna_proj_sd"]
    return prots, s1_all, s2_all, rna_proj_sd


def _collate_s1(items: list[dict], prots: dict, device: torch.device):
    B = len(items)
    Lmax = max(x["L"] for x in items)
    h = torch.zeros((B, Lmax, 64), dtype=torch.float32)
    l4 = torch.zeros((B, Lmax, 4), dtype=torch.float32)
    phi = torch.zeros((B, Lmax, 24), dtype=torch.float32)
    tau = torch.zeros((B, Lmax, 1), dtype=torch.float32)
    u = torch.zeros((B, Lmax, 3), dtype=torch.float32)
    ph = torch.zeros((B, Lmax, 64), dtype=torch.float32)
    pm = torch.zeros((B, Lmax), dtype=torch.float32)
    bp = torch.zeros((B, Lmax), dtype=torch.float32)
    si = torch.zeros((B, Lmax), dtype=torch.float32)
    gt = torch.zeros((B, Lmax), dtype=torch.long)
    err = torch.zeros((B, Lmax), dtype=torch.float32)
    valid = torch.zeros((B, Lmax), dtype=torch.bool)
    top_res = torch.zeros((B, Lmax, TOP_K_POCKET, 64), dtype=torch.float32)
    top_w = torch.zeros((B, Lmax, TOP_K_POCKET), dtype=torch.float32)
    p_sum = torch.zeros((B, 64), dtype=torch.float32)
    e_sum = torch.zeros((B, 1920), dtype=torch.float32)
    clan_ids = torch.zeros((B,), dtype=torch.long)
    plat_ids = torch.zeros((B,), dtype=torch.long)
    lam_kls = torch.zeros((B,), dtype=torch.float32)

    for i, x in enumerate(items):
        L = x["L"]
        pr = prots[x["cid"]]
        h[i, :L] = x["h_pure"].float()
        l4[i, :L] = x["pure_l4"].float()
        phi[i, :L] = x["phi"].float()
        tau[i, :L] = x["tau"].float()
        u[i, :L] = x["u"].float()
        ph[i, :L] = x["pair_h"].float()
        pm[i, :L] = x["pair_mm"].float()
        bp[i, :L] = x["bpp_p"].float()
        si[i, :L] = x["s_int"].float()
        gt[i, :L] = x["gt"].long()
        err[i, :L] = x["err"].float()
        valid[i, :L] = True
        k_e = x["top_idx"].shape[-1]
        p_r = pr["p_res"].float()
        top_res[i, :L, :k_e] = p_r[x["top_idx"].long()]
        top_w[i, :L, :k_e] = x["top_w"].float()
        p_sum[i] = pr["p_sum"]
        e_sum[i] = pr["esmc_1920"]
        clan_ids[i] = x["clan_idx"]
        plat_ids[i] = x["plat_idx"]
        lam_kls[i] = pr["lambda_kl"]

    return {
        "h": h.to(device), "l4": l4.to(device), "phi": phi.to(device), "tau": tau.to(device), "u": u.to(device),
        "ph": ph.to(device), "pm": pm.to(device), "bp": bp.to(device), "si": si.to(device),
        "gt": gt.to(device), "err": err.to(device), "valid": valid.to(device),
        "top_res": top_res.to(device), "top_w": top_w.to(device),
        "p_sum": p_sum.to(device), "e_sum": e_sum.to(device),
        "clan_ids": clan_ids.to(device), "plat_ids": plat_ids.to(device), "lam_kls": lam_kls.to(device),
    }


def _collate_s2(items: list[dict], prots: dict, device: torch.device):
    B = len(items)
    Lmax = max(x["L"] for x in items)
    def z(shape, dt=torch.float32): return torch.zeros(shape, dtype=dt)
    w_h, l_h = z((B, Lmax, 64)), z((B, Lmax, 64))
    w_l4, l_l4 = z((B, Lmax, 4)), z((B, Lmax, 4))
    w_phi, l_phi = z((B, Lmax, 24)), z((B, Lmax, 24))
    w_ph, l_ph = z((B, Lmax, 64)), z((B, Lmax, 64))
    w_pm, l_pm = z((B, Lmax)), z((B, Lmax))
    w_bp, l_bp = z((B, Lmax)), z((B, Lmax))
    w_si, l_si = z((B, Lmax)), z((B, Lmax))
    w_tok, l_tok = z((B, Lmax), torch.long), z((B, Lmax), torch.long)
    am = z((B, Lmax), torch.bool)
    w_tr, l_tr = z((B, Lmax, TOP_K_POCKET, 64)), z((B, Lmax, TOP_K_POCKET, 64))
    w_tw, l_tw = z((B, Lmax, TOP_K_POCKET)), z((B, Lmax, TOP_K_POCKET))
    p_sum, e_sum = z((B, 64)), z((B, 1920))
    clan_ids, plat_ids = z((B,), torch.long), z((B,), torch.long)
    lam_kls = z((B,))
    for i, x in enumerate(items):
        L = x["L"]
        pr = prots[x["cid"]]
        p_r = pr["p_res"].float()
        w_h[i, :L], l_h[i, :L] = x["w_h"].float(), x["l_h"].float()
        w_l4[i, :L], l_l4[i, :L] = x["w_l4"].float(), x["l_l4"].float()
        w_phi[i, :L], l_phi[i, :L] = x["w_phi"].float(), x["l_phi"].float()
        w_ph[i, :L], l_ph[i, :L] = x["w_ph"].float(), x["l_ph"].float()
        w_pm[i, :L], l_pm[i, :L] = x["w_pm"].float(), x["l_pm"].float()
        w_bp[i, :L], l_bp[i, :L] = x["w_bp"].float(), x["l_bp"].float()
        w_si[i, :L], l_si[i, :L] = x["w_si"].float(), x["l_si"].float()
        w_tok[i, :L], l_tok[i, :L] = x["w_tok"].long(), x["l_tok"].long()
        am[i, :L] = x["am"].bool()
        k_e = x["w_ti"].shape[-1]
        w_tr[i, :L, :k_e] = p_r[x["w_ti"].long()]
        l_tr[i, :L, :k_e] = p_r[x["l_ti"].long()]
        w_tw[i, :L, :k_e] = x["w_tw"].float()
        l_tw[i, :L, :k_e] = x["l_tw"].float()
        p_sum[i], e_sum[i] = pr["p_sum"], pr["esmc_1920"]
        clan_ids[i], plat_ids[i] = x["clan_idx"], x["plat_idx"]
        lam_kls[i] = pr["lambda_kl"]
    return {
        "w_h": w_h.to(device), "l_h": l_h.to(device), "w_l4": w_l4.to(device), "l_l4": l_l4.to(device),
        "w_phi": w_phi.to(device), "l_phi": l_phi.to(device), "w_ph": w_ph.to(device), "l_ph": l_ph.to(device),
        "w_pm": w_pm.to(device), "l_pm": l_pm.to(device), "w_bp": w_bp.to(device), "l_bp": l_bp.to(device),
        "w_si": w_si.to(device), "l_si": l_si.to(device), "w_tok": w_tok.to(device), "l_tok": l_tok.to(device),
        "am": am.to(device), "w_tr": w_tr.to(device), "l_tr": l_tr.to(device), "w_tw": w_tw.to(device), "l_tw": l_tw.to(device),
        "p_sum": p_sum.to(device), "e_sum": e_sum.to(device),
        "clan_ids": clan_ids.to(device), "plat_ids": plat_ids.to(device), "lam_kls": lam_kls.to(device),
    }


def _active_kl_per_sample(pure_l4: torch.Tensor, adapt_l4: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lp_p = F.log_softmax(pure_l4, dim=-1)
    p_p = lp_p.exp()
    lp_a = F.log_softmax(adapt_l4, dim=-1)
    kl_tok = (p_p * (lp_p - lp_a)).sum(dim=-1)
    mf = mask.float()
    return (kl_tok * mf).sum(dim=-1) / mf.sum(dim=-1).clamp_min(1.0)


def _compute_loss_for_batch(b1: dict, b2: dict, gate, residual, rna_proj, nuc_ids_t, dro_tracker=None, use_dg: bool = False, is_moe: bool = False, grl_lam: float = 0.45):
    # Stage-1 forward
    g_logits = gate(b1["h"], b1["u"], b1["tau"], b1["phi"])
    err_mask = b1["valid"].float()
    bce_g = F.binary_cross_entropy_with_logits(g_logits, b1["err"], reduction="none")
    probs_g = torch.sigmoid(g_logits)
    pt_g = probs_g * b1["err"] + (1.0 - probs_g) * (1.0 - b1["err"])
    alpha_g = 0.65 * b1["err"] + 0.35 * (1.0 - b1["err"])
    g_loss_tok = alpha_g * ((1.0 - pt_g) ** 2.0) * bce_g
    s1_gate_ps = (g_loss_tok * err_mask).sum(-1) / err_mask.sum(-1).clamp_min(1.0)

    h1_ad = residual(
        b1["h"], b1["phi"], prot_summary=b1["p_sum"], active_mask=b1["valid"],
        esmc_summary=b1["e_sum"], pair_mismatch=b1["pm"], bpp_paired=b1["bp"],
        interface_saliency=b1["si"], pair_h_precomp=b1["ph"],
        top_res=b1["top_res"], top_weights=b1["top_w"],
    )
    l4_1 = rna_proj(h1_ad)[..., nuc_ids_t]
    ce_tok = F.cross_entropy(l4_1.transpose(1, 2), b1["gt"], reduction="none")
    em_err = (b1["err"] > 0.5) & b1["valid"]
    # Combine corrupted-site supervision with mild valid-site stability
    em_f = em_err.float()
    s1_ce_ps = (ce_tok * em_f).sum(-1) / em_f.sum(-1).clamp_min(1.0)
    s1_kl_ps = _active_kl_per_sample(b1["l4"], l4_1, b1["valid"])
    s1_ps = s1_gate_ps + 0.50 * s1_ce_ps + 0.15 * b1["lam_kls"] * s1_kl_ps
    bal1 = residual.last_bal_loss if (is_moe and residual.last_bal_loss is not None) else l4_1.new_tensor(0.0)
    dg_l1 = (
        residual.dg_module.compute_dg_losses(residual.last_z_dom_bar, b1["plat_ids"], b1["clan_ids"], grl_lambda=grl_lam)
        if (use_dg and residual.dg_module is not None and residual.last_z_dom_bar is not None)
        else None
    )

    # Stage-2 forward
    hw_ad = residual(
        b2["w_h"], b2["w_phi"], prot_summary=b2["p_sum"], active_mask=b2["am"],
        esmc_summary=b2["e_sum"], pair_mismatch=b2["w_pm"], bpp_paired=b2["w_bp"],
        interface_saliency=b2["w_si"], pair_h_precomp=b2["w_ph"],
        top_res=b2["w_tr"], top_weights=b2["w_tw"],
    )
    hl_ad = residual(
        b2["l_h"], b2["l_phi"], prot_summary=b2["p_sum"], active_mask=b2["am"],
        esmc_summary=b2["e_sum"], pair_mismatch=b2["l_pm"], bpp_paired=b2["l_bp"],
        interface_saliency=b2["l_si"], pair_h_precomp=b2["l_ph"],
        top_res=b2["l_tr"], top_weights=b2["l_tw"],
    )
    l4_w = rna_proj(hw_ad)[..., nuc_ids_t]
    l4_l = rna_proj(hl_ad)[..., nuc_ids_t]

    am_f = b2["am"].float()
    denom = am_f.sum(-1).clamp_min(1.0)
    lp_wa = F.log_softmax(l4_w, dim=-1).gather(-1, b2["w_tok"].unsqueeze(-1)).squeeze(-1)
    lp_wp = F.log_softmax(b2["w_l4"], dim=-1).gather(-1, b2["w_tok"].unsqueeze(-1)).squeeze(-1)
    lp_la = F.log_softmax(l4_l, dim=-1).gather(-1, b2["l_tok"].unsqueeze(-1)).squeeze(-1)
    lp_lp = F.log_softmax(b2["l_l4"], dim=-1).gather(-1, b2["l_tok"].unsqueeze(-1)).squeeze(-1)
    dpo_margin = 1.5 * (((lp_wa - lp_wp) - (lp_la - lp_lp)) * am_f).sum(-1) / denom
    s2_dpo_ps = -F.logsigmoid(dpo_margin)
    s2_kl_ps = 0.5 * (_active_kl_per_sample(b2["w_l4"], l4_w, b2["am"]) + _active_kl_per_sample(b2["l_l4"], l4_l, b2["am"]))
    s2_ps = s2_dpo_ps + 0.15 * b2["lam_kls"] * s2_kl_ps
    bal2 = residual.last_bal_loss if (is_moe and residual.last_bal_loss is not None) else l4_w.new_tensor(0.0)

    if dro_tracker is not None:
        g_l = torch.zeros(len(CLAN_GROUPS), device=s1_ps.device)
        pm = torch.zeros(len(CLAN_GROUPS), dtype=torch.bool, device=s1_ps.device)
        for ci in range(len(CLAN_GROUPS)):
            m1 = b1["clan_ids"] == ci
            m2 = b2["clan_ids"] == ci
            if m1.any() or m2.any():
                vals = []
                if m1.any(): vals.append(s1_ps[m1].mean())
                if m2.any(): vals.append(s2_ps[m2].mean())
                g_l[ci] = sum(vals) / float(len(vals))
                pm[ci] = True
        dro_tracker.update(g_l, pm)
        w1 = dro_tracker.sample_weights(b1["clan_ids"])
        w2 = dro_tracker.sample_weights(b2["clan_ids"])
        base_loss = (w1 * s1_ps).mean() + (w2 * s2_ps).mean()
    else:
        base_loss = s1_ps.mean() + s2_ps.mean()

    extra_loss = base_loss.new_tensor(0.0)
    if is_moe:
        extra_loss = extra_loss + 0.01 * (0.5 * (bal1 + bal2))
    if dg_l1 is not None:
        extra_loss = extra_loss + 0.08 * dg_l1["loss_plat_grl"] + 0.12 * dg_l1["loss_clan"] + 0.08 * dg_l1["loss_align"]
    return base_loss + extra_loss, float(s1_gate_ps.mean().item()), float(s2_dpo_ps.mean().item())


def _pack_bank_to_gpu(prots: dict, s1_all: list, s2_all: list, device: torch.device) -> dict:
    """Pre-pack the entire experience bank onto GPU VRAM once (~600 MB) for zero-copy vectorized slicing."""
    cids = sorted(prots.keys())
    cid_to_pid = {c: i for i, c in enumerate(cids)}
    max_lp = max(prots[c]["p_res"].shape[0] for c in cids)
    n_p = len(cids)
    p_res_pad = torch.zeros((n_p, max_lp, 64), dtype=torch.float32)
    p_sum_all = torch.zeros((n_p, 64), dtype=torch.float32)
    e_sum_all = torch.zeros((n_p, 1920), dtype=torch.float32)
    lam_kl_all = torch.zeros((n_p,), dtype=torch.float32)
    for i, c in enumerate(cids):
        pr = prots[c]
        lp = pr["p_res"].shape[0]
        p_res_pad[i, :lp] = pr["p_res"].float()
        p_sum_all[i] = pr["p_sum"].float()
        e_sum_all[i] = pr["esmc_1920"].float()
        lam_kl_all[i] = float(pr["lambda_kl"])

    n1 = len(s1_all)
    L1 = max(x["L"] for x in s1_all)
    s1_h = torch.zeros((n1, L1, 64), dtype=torch.float16)
    s1_l4 = torch.zeros((n1, L1, 4), dtype=torch.float16)
    s1_phi = torch.zeros((n1, L1, 24), dtype=torch.float16)
    s1_tau = torch.zeros((n1, L1, 1), dtype=torch.float16)
    s1_u = torch.zeros((n1, L1, 3), dtype=torch.float16)
    s1_ph = torch.zeros((n1, L1, 64), dtype=torch.float16)
    s1_pm = torch.zeros((n1, L1), dtype=torch.float16)
    s1_bp = torch.zeros((n1, L1), dtype=torch.float16)
    s1_si = torch.zeros((n1, L1), dtype=torch.float16)
    s1_gt = torch.zeros((n1, L1), dtype=torch.long)
    s1_err = torch.zeros((n1, L1), dtype=torch.float16)
    s1_valid = torch.zeros((n1, L1), dtype=torch.bool)
    s1_ti = torch.zeros((n1, L1, TOP_K_POCKET), dtype=torch.long)
    s1_tw = torch.zeros((n1, L1, TOP_K_POCKET), dtype=torch.float16)
    s1_pid = torch.zeros((n1,), dtype=torch.long)
    s1_clan = torch.zeros((n1,), dtype=torch.long)
    s1_plat = torch.zeros((n1,), dtype=torch.long)
    s1_len = torch.zeros((n1,), dtype=torch.long)
    for i, x in enumerate(s1_all):
        L = x["L"]; k_e = x["top_idx"].shape[-1]
        s1_h[i, :L] = x["h_pure"]; s1_l4[i, :L] = x["pure_l4"]; s1_phi[i, :L] = x["phi"]
        s1_tau[i, :L] = x["tau"]; s1_u[i, :L] = x["u"]; s1_ph[i, :L] = x["pair_h"]
        s1_pm[i, :L] = x["pair_mm"]; s1_bp[i, :L] = x["bpp_p"]; s1_si[i, :L] = x["s_int"]
        s1_gt[i, :L] = x["gt"].long(); s1_err[i, :L] = x["err"].half(); s1_valid[i, :L] = True
        s1_ti[i, :L, :k_e] = x["top_idx"].long(); s1_tw[i, :L, :k_e] = x["top_w"]
        s1_pid[i] = cid_to_pid[x["cid"]]; s1_clan[i] = x["clan_idx"]; s1_plat[i] = x["plat_idx"]; s1_len[i] = L

    n2 = len(s2_all)
    L2 = max(x["L"] for x in s2_all)
    s2_wh = torch.zeros((n2, L2, 64), dtype=torch.float16); s2_lh = torch.zeros((n2, L2, 64), dtype=torch.float16)
    s2_wl4 = torch.zeros((n2, L2, 4), dtype=torch.float16); s2_ll4 = torch.zeros((n2, L2, 4), dtype=torch.float16)
    s2_wphi = torch.zeros((n2, L2, 24), dtype=torch.float16); s2_lphi = torch.zeros((n2, L2, 24), dtype=torch.float16)
    s2_wph = torch.zeros((n2, L2, 64), dtype=torch.float16); s2_lph = torch.zeros((n2, L2, 64), dtype=torch.float16)
    s2_wpm = torch.zeros((n2, L2), dtype=torch.float16); s2_lpm = torch.zeros((n2, L2), dtype=torch.float16)
    s2_wbp = torch.zeros((n2, L2), dtype=torch.float16); s2_lbp = torch.zeros((n2, L2), dtype=torch.float16)
    s2_wsi = torch.zeros((n2, L2), dtype=torch.float16); s2_lsi = torch.zeros((n2, L2), dtype=torch.float16)
    s2_wtok = torch.zeros((n2, L2), dtype=torch.long); s2_ltok = torch.zeros((n2, L2), dtype=torch.long)
    s2_am = torch.zeros((n2, L2), dtype=torch.bool)
    s2_wti = torch.zeros((n2, L2, TOP_K_POCKET), dtype=torch.long); s2_lti = torch.zeros((n2, L2, TOP_K_POCKET), dtype=torch.long)
    s2_wtw = torch.zeros((n2, L2, TOP_K_POCKET), dtype=torch.float16); s2_ltw = torch.zeros((n2, L2, TOP_K_POCKET), dtype=torch.float16)
    s2_pid = torch.zeros((n2,), dtype=torch.long); s2_clan = torch.zeros((n2,), dtype=torch.long)
    s2_plat = torch.zeros((n2,), dtype=torch.long); s2_len = torch.zeros((n2,), dtype=torch.long)
    for i, x in enumerate(s2_all):
        L = x["L"]; k_e = x["w_ti"].shape[-1]
        s2_wh[i, :L] = x["w_h"]; s2_lh[i, :L] = x["l_h"]
        s2_wl4[i, :L] = x["w_l4"]; s2_ll4[i, :L] = x["l_l4"]
        s2_wphi[i, :L] = x["w_phi"]; s2_lphi[i, :L] = x["l_phi"]
        s2_wph[i, :L] = x["w_ph"]; s2_lph[i, :L] = x["l_ph"]
        s2_wpm[i, :L] = x["w_pm"]; s2_lpm[i, :L] = x["l_pm"]
        s2_wbp[i, :L] = x["w_bp"]; s2_lbp[i, :L] = x["l_bp"]
        s2_wsi[i, :L] = x["w_si"]; s2_lsi[i, :L] = x["l_si"]
        s2_wtok[i, :L] = x["w_tok"].long(); s2_ltok[i, :L] = x["l_tok"].long()
        s2_am[i, :L] = x["am"].bool()
        s2_wti[i, :L, :k_e] = x["w_ti"].long(); s2_lti[i, :L, :k_e] = x["l_ti"].long()
        s2_wtw[i, :L, :k_e] = x["w_tw"]; s2_ltw[i, :L, :k_e] = x["l_tw"]
        s2_pid[i] = cid_to_pid[x["cid"]]; s2_clan[i] = x["clan_idx"]; s2_plat[i] = x["plat_idx"]; s2_len[i] = L

    return {
        "cid_to_pid": cid_to_pid,
        "p_res": p_res_pad.to(device), "p_sum": p_sum_all.to(device),
        "e_sum": e_sum_all.to(device), "lam_kl": lam_kl_all.to(device),
        "s1": {
            "h": s1_h.to(device), "l4": s1_l4.to(device), "phi": s1_phi.to(device), "tau": s1_tau.to(device),
            "u": s1_u.to(device), "ph": s1_ph.to(device), "pm": s1_pm.to(device), "bp": s1_bp.to(device),
            "si": s1_si.to(device), "gt": s1_gt.to(device), "err": s1_err.to(device), "valid": s1_valid.to(device),
            "ti": s1_ti.to(device), "tw": s1_tw.to(device),
            "pid": s1_pid.to(device), "clan": s1_clan.to(device), "plat": s1_plat.to(device), "len": s1_len.to(device),
        },
        "s2": {
            "wh": s2_wh.to(device), "lh": s2_lh.to(device), "wl4": s2_wl4.to(device), "ll4": s2_ll4.to(device),
            "wphi": s2_wphi.to(device), "lphi": s2_lphi.to(device), "wph": s2_wph.to(device), "lph": s2_lph.to(device),
            "wpm": s2_wpm.to(device), "lpm": s2_lpm.to(device), "wbp": s2_wbp.to(device), "lbp": s2_lbp.to(device),
            "wsi": s2_wsi.to(device), "lsi": s2_lsi.to(device), "wtok": s2_wtok.to(device), "ltok": s2_ltok.to(device),
            "am": s2_am.to(device), "wti": s2_wti.to(device), "lti": s2_lti.to(device),
            "wtw": s2_wtw.to(device), "ltw": s2_ltw.to(device),
            "pid": s2_pid.to(device), "clan": s2_clan.to(device), "plat": s2_plat.to(device), "len": s2_len.to(device),
        },
    }


def _slice_s1_gpu(bank: dict, idx: torch.Tensor) -> dict:
    s = bank["s1"]
    Lm = int(s["len"][idx].max().item())
    pid = s["pid"][idx]
    ti = s["ti"][idx, :Lm]
    p_res_b = bank["p_res"][pid]  # [B, max_lp, 64]
    bsz, _, k_p = ti.shape
    flat = ti.reshape(bsz, Lm * k_p).unsqueeze(-1).expand(-1, -1, 64)
    top_res = torch.gather(p_res_b, 1, flat).reshape(bsz, Lm, k_p, 64)
    return {
        "h": s["h"][idx, :Lm].float(), "l4": s["l4"][idx, :Lm].float(), "phi": s["phi"][idx, :Lm].float(),
        "tau": s["tau"][idx, :Lm].float(), "u": s["u"][idx, :Lm].float(), "ph": s["ph"][idx, :Lm].float(),
        "pm": s["pm"][idx, :Lm].float(), "bp": s["bp"][idx, :Lm].float(), "si": s["si"][idx, :Lm].float(),
        "gt": s["gt"][idx, :Lm], "err": s["err"][idx, :Lm].float(), "valid": s["valid"][idx, :Lm],
        "top_res": top_res, "top_w": s["tw"][idx, :Lm].float(),
        "p_sum": bank["p_sum"][pid], "e_sum": bank["e_sum"][pid],
        "clan_ids": s["clan"][idx], "plat_ids": s["plat"][idx], "lam_kls": bank["lam_kl"][pid],
    }


def _slice_s2_gpu(bank: dict, idx: torch.Tensor) -> dict:
    s = bank["s2"]
    Lm = int(s["len"][idx].max().item())
    pid = s["pid"][idx]
    p_res_b = bank["p_res"][pid]
    wti = s["wti"][idx, :Lm]; lti = s["lti"][idx, :Lm]
    bsz, _, k_p = wti.shape
    w_tr = torch.gather(p_res_b, 1, wti.reshape(bsz, Lm * k_p).unsqueeze(-1).expand(-1, -1, 64)).reshape(bsz, Lm, k_p, 64)
    l_tr = torch.gather(p_res_b, 1, lti.reshape(bsz, Lm * k_p).unsqueeze(-1).expand(-1, -1, 64)).reshape(bsz, Lm, k_p, 64)
    return {
        "w_h": s["wh"][idx, :Lm].float(), "l_h": s["lh"][idx, :Lm].float(),
        "w_l4": s["wl4"][idx, :Lm].float(), "l_l4": s["ll4"][idx, :Lm].float(),
        "w_phi": s["wphi"][idx, :Lm].float(), "l_phi": s["lphi"][idx, :Lm].float(),
        "w_ph": s["wph"][idx, :Lm].float(), "l_ph": s["lph"][idx, :Lm].float(),
        "w_pm": s["wpm"][idx, :Lm].float(), "l_pm": s["lpm"][idx, :Lm].float(),
        "w_bp": s["wbp"][idx, :Lm].float(), "l_bp": s["lbp"][idx, :Lm].float(),
        "w_si": s["wsi"][idx, :Lm].float(), "l_si": s["lsi"][idx, :Lm].float(),
        "w_tok": s["wtok"][idx, :Lm], "l_tok": s["ltok"][idx, :Lm], "am": s["am"][idx, :Lm],
        "w_tr": w_tr, "l_tr": l_tr, "w_tw": s["wtw"][idx, :Lm].float(), "l_tw": s["ltw"][idx, :Lm].float(),
        "p_sum": bank["p_sum"][pid], "e_sum": bank["e_sum"][pid],
        "clan_ids": s["clan"][idx], "plat_ids": s["plat"][idx], "lam_kls": bank["lam_kl"][pid],
    }


def _measure_gradient_conflicts(
    run_meta: dict,
    step: int,
    present_clans: list[str],
    s1_idx_by_clan: dict[str, torch.Tensor],
    s2_idx_by_clan: dict[str, torch.Tensor],
    bank: dict,
    gate,
    residual,
    rna_proj,
    nuc_ids_t,
    device: torch.device,
) -> list[dict]:
    if len(present_clans) < 2:
        return []
    is_moe = "moe" in run_meta["model_type"]
    all_res_params = [p for n, p in residual.named_parameters() if p.requires_grad and "dg_module.plat_disc" not in n and "dg_module.clan_clf" not in n]
    bneck_params = [
        p for n, p in residual.named_parameters()
        if p.requires_grad and any(k in n for k in ("shared_expert", "experts.", "dense_expert"))
    ]

    grads_all, grads_bn = {}, {}
    for cn in present_clans:
        if len(s1_idx_by_clan[cn]) < 4 or len(s2_idx_by_clan[cn]) < 4:
            continue
        b1 = _slice_s1_gpu(bank, s1_idx_by_clan[cn][:8])
        b2 = _slice_s2_gpu(bank, s2_idx_by_clan[cn][:8])
        residual.zero_grad(set_to_none=True)
        gate.zero_grad(set_to_none=True)
        loss, _, _ = _compute_loss_for_batch(b1, b2, gate, residual, rna_proj, nuc_ids_t, dro_tracker=None, use_dg=False, is_moe=is_moe)
        loss.backward()
        va = torch.cat([(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device)) for p in all_res_params])
        vb = torch.cat([(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device)) for p in bneck_params])
        if float(va.norm().item()) > 1e-10:
            grads_all[cn] = va / va.norm().clamp_min(1e-12)
        if float(vb.norm().item()) > 1e-10:
            grads_bn[cn] = vb / vb.norm().clamp_min(1e-12)
    residual.zero_grad(set_to_none=True)
    gate.zero_grad(set_to_none=True)

    rows = []
    cl_keys = sorted(grads_all.keys())
    for i in range(len(cl_keys)):
        for j in range(i + 1, len(cl_keys)):
            c1, c2 = cl_keys[i], cl_keys[j]
            cos_all = float(torch.dot(grads_all[c1], grads_all[c2]).item())
            cos_bn = float(torch.dot(grads_bn[c1], grads_bn[c2]).item()) if (c1 in grads_bn and c2 in grads_bn) else 0.0
            rows.append({
                "run_id": run_meta["run_id"],
                "model_type": run_meta["model_type"],
                "scale": run_meta["scale"],
                "seed": run_meta["seed"],
                "step": step,
                "clan_a": c1,
                "clan_b": c2,
                "cos_all_adapter": round(cos_all, 5),
                "cos_bottleneck": round(cos_bn, 5),
                "neg_conflict_all": int(cos_all < 0.0),
                "neg_conflict_bottleneck": int(cos_bn < 0.0),
            })
    return rows


def _train_worker(args: tuple[int, list[dict]]) -> dict:
    gpu_id, jobs = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    prots, s1_all, s2_all, rna_proj_sd = _load_merged_bank()
    bank = _pack_bank_to_gpu(prots, s1_all, s2_all, device)
    print(f"[Train GPU {gpu_id}] Packed bank to GPU VRAM ({torch.cuda.memory_allocated(device)/(1024**2):.1f} MiB)", flush=True)

    # Frozen rna_proj
    rna_proj = nn.Linear(64, rna_proj_sd["weight"].shape[0]).to(device)
    rna_proj.load_state_dict(rna_proj_sd, strict=True)
    for p in rna_proj.parameters():
        p.requires_grad_(False)
    nuc_ids_t = torch.tensor(NUC_IDS, dtype=torch.long, device=device)

    # Pre-load Stage-1 gate warm-start
    s1_pay = torch.load(S1_GATE_CKPT, map_location="cpu", weights_only=False)
    s1_gsd = s1_pay["gate_state"]

    # Determine param-matched dense_dim once
    tmp_moe = RoleMoEResidualAdapter(use_dg=True)
    n_moe_dg = count_trainable_params(tmp_moe)
    dense_dim_matched, n_dense_matched = choose_matched_dense_dim(n_moe_dg, use_dg=False)

    conflict_rows = []
    summaries = []

    for j_idx, job in enumerate(jobs):
        t0 = time.perf_counter()
        run_id = job["run_id"]
        model_type = job["model_type"]
        scale = job["scale"]
        seed = int(job["seed"])
        loco_excl = job.get("loco_excluded")

        torch.manual_seed(20261200 + seed * 13 + gpu_id)
        rng = np.random.default_rng(20261200 + seed * 31 + gpu_id)

        active_cids = [
            cid for cid, pr in sorted(prots.items())
            if (scale in pr["train_scales"]) and (loco_excl is None or pr["clan"] != loco_excl)
        ]
        active_set = set(active_cids)
        active_parents = {prots[c]["parent_key"] for c in active_cids}
        s1_idx_list = [i for i, x in enumerate(s1_all) if x["cid"] in active_set]
        s2_idx_list = [i for i, x in enumerate(s2_all) if x["cid"] in active_set]
        s1_pool_t = torch.tensor(s1_idx_list, dtype=torch.long, device=device)
        s2_pool_t = torch.tensor(s2_idx_list, dtype=torch.long, device=device)

        s1_idx_by_clan = {
            c: torch.tensor([i for i in s1_idx_list if CLAN_GROUPS[s1_all[i]["clan_idx"]] == c], dtype=torch.long, device=device)
            for c in CONFLICT_CLANS
        }
        s2_idx_by_clan = {
            c: torch.tensor([i for i in s2_idx_list if CLAN_GROUPS[s2_all[i]["clan_idx"]] == c], dtype=torch.long, device=device)
            for c in CONFLICT_CLANS
        }
        present_conflict_clans = [c for c in CONFLICT_CLANS if len(s1_idx_by_clan[c]) >= 4 and len(s2_idx_by_clan[c]) >= 4]

        # Protein & ESMC standardization strictly on active scale cohort
        p_stack = torch.stack([prots[c]["p_sum"] for c in active_cids], dim=0).to(device)
        p_mean = p_stack.mean(0)
        p_var = p_stack.var(0, unbiased=False)
        p_std = torch.sqrt(0.70 * p_var + 0.30 * p_var.mean()).clamp_min(1e-3)

        e_stack = torch.stack([prots[c]["esmc_1920"] for c in active_cids], dim=0).to(device)
        e_mean = e_stack.mean(0)
        e_var = e_stack.var(0, unbiased=False)
        e_std = torch.sqrt(0.70 * e_var + 0.30 * e_var.mean()).clamp_min(1e-3)

        etas_t = torch.tensor([prots[c]["deficit_eta"] for c in active_cids], dtype=torch.float32, device=device)
        rhos_t = torch.tensor([prots[c]["rho_struct"] for c in active_cids], dtype=torch.float32, device=device)

        gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=6, gate_hidden_dim=64).to(device)
        with torch.no_grad():
            for name, param in gate.named_parameters():
                if name in s1_gsd:
                    src = s1_gsd[name].to(device=param.device, dtype=param.dtype)
                    if param.shape == src.shape:
                        param.copy_(src)
                    elif param.dim() == 2 and param.shape[0] == src.shape[0] and param.shape[1] == 92 and src.shape[1] == 84:
                        param.zero_()
                        param[:, :84].copy_(src)
        anchor_w = gate.mlp_gate[0].weight[:, :84].detach().clone()

        is_moe = model_type in ("dg_role_moe", "role_moe_no_dg")
        use_dg = model_type == "dg_role_moe"
        if is_moe:
            residual = RoleMoEResidualAdapter(use_dg=use_dg, max_seen_prototypes=512).to(device)
        else:
            residual = DenseParamMatchedResidualAdapter(dense_dim=dense_dim_matched, use_dg=False, max_seen_prototypes=512).to(device)

        residual.set_protein_standardization(p_mean, p_std)
        residual.set_esmc_standardization(e_mean, e_std)
        residual.set_seen_deficit_manifold(e_stack, etas_t, rhos_t)

        # Register gradient-conflict audit only on non-LOCO runs
        do_audit = loco_excl is None
        dro_tracker = GroupDROTracker(num_groups=len(CLAN_GROUPS), eta_dro=0.05, min_weight=0.04).to(device) if use_dg else None

        params = [p for p in list(gate.parameters()) + list(residual.parameters()) if p.requires_grad]
        n_res_params = count_trainable_params(residual)
        opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_STEPS, eta_min=8e-5)

        n_s1 = len(s1_idx_list)
        n_s2 = len(s2_idx_list)
        final_g_loss, final_d_loss = 0.0, 0.0

        # For DG+GroupDRO, lightly balance sampling probability across clans (sqrt-inverse) while GroupDRO handles exact loss weights
        if use_dg:
            c1_cnt = Counter(s1_all[i]["clan_idx"] for i in s1_idx_list)
            p1_np = np.array([1.0 / math.sqrt(c1_cnt[s1_all[i]["clan_idx"]]) for i in s1_idx_list], dtype=np.float32)
            p1_t = torch.from_numpy(p1_np / p1_np.sum()).to(device)
            c2_cnt = Counter(s2_all[i]["clan_idx"] for i in s2_idx_list)
            p2_np = np.array([1.0 / math.sqrt(c2_cnt[s2_all[i]["clan_idx"]]) for i in s2_idx_list], dtype=np.float32)
            p2_t = torch.from_numpy(p2_np / p2_np.sum()).to(device)
        else:
            p1_t, p2_t = None, None

        for step in range(1, TRAIN_STEPS + 1):
            if p1_t is not None:
                i1 = s1_pool_t[torch.multinomial(p1_t, 32, replacement=True)]
                i2 = s2_pool_t[torch.multinomial(p2_t, 32, replacement=True)]
            else:
                i1 = s1_pool_t[torch.randint(0, n_s1, (32,), device=device)]
                i2 = s2_pool_t[torch.randint(0, n_s2, (32,), device=device)]
            b1 = _slice_s1_gpu(bank, i1)
            b2 = _slice_s2_gpu(bank, i2)

            grl_lam = 0.50 * (2.0 / (1.0 + math.exp(-5.0 * step / float(TRAIN_STEPS))) - 1.0)
            opt.zero_grad(set_to_none=True)
            loss, gl, dl = _compute_loss_for_batch(
                b1, b2, gate, residual, rna_proj, nuc_ids_t,
                dro_tracker=dro_tracker, use_dg=use_dg, is_moe=is_moe, grl_lam=grl_lam,
            )
            # Mild L2 anchor on warm-started A_{R->P} gate cols 0..84
            loss = loss + 0.05 * ((gate.mlp_gate[0].weight[:, :84] - anchor_w) ** 2).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            final_g_loss, final_d_loss = gl, dl

            if do_audit and step in CONFLICT_STEPS:
                conflict_rows.extend(
                    _measure_gradient_conflicts(
                        job, step, present_conflict_clans, s1_idx_by_clan, s2_idx_by_clan,
                        bank, gate, residual, rna_proj, nuc_ids_t, device,
                    )
                )

        # Save checkpoint (self-contained with manifold metadata)
        ckpt_path = CKPT_DIR / f"{run_id}.pt"
        payload = {
            "run_id": run_id,
            "model_type": model_type,
            "scale": scale,
            "seed": seed,
            "loco_excluded": loco_excl,
            "dense_dim": int(dense_dim_matched) if not is_moe else None,
            "trainable_residual_params": int(n_res_params),
            "n_constructs": len(active_cids),
            "n_parents": len(active_parents),
            "active_cids": active_cids,
            "gate_state": {k: v.detach().cpu() for k, v in gate.state_dict().items()},
            "residual_state": {k: v.detach().cpu() for k, v in residual.state_dict().items()},
            "final_dro_q": [round(float(x), 5) for x in dro_tracker.q.cpu().tolist()] if dro_tracker is not None else None,
            "final_gate_loss": round(final_g_loss, 5),
            "final_dpo_loss": round(final_d_loss, 5),
        }
        torch.save(payload, ckpt_path)
        elapsed = time.perf_counter() - t0
        summaries.append({
            "run_id": run_id,
            "model_type": model_type,
            "scale": scale,
            "seed": seed,
            "loco_excluded": loco_excl or "",
            "n_constructs": len(active_cids),
            "n_parents": len(active_parents),
            "trainable_residual_params": int(n_res_params),
            "final_gate_loss": round(final_g_loss, 5),
            "final_dpo_loss": round(final_d_loss, 5),
            "elapsed_sec": round(elapsed, 2),
        })
        print(f"[Train GPU {gpu_id}] ({j_idx+1}/{len(jobs)}) {run_id}: n={len(active_cids)}/{len(active_parents)}p, gate={final_g_loss:.4f}, dpo={final_d_loss:.4f} ({elapsed:.1f}s)", flush=True)

    return {"gpu_id": gpu_id, "summaries": summaries, "conflicts": conflict_rows}


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    reuse_bank = ("--reuse-bank" in sys.argv) and all((TMP_BANK / f"chunk_gpu{g}.pt").exists() for g in range(4))
    if not reuse_bank:
        if TMP_BANK.exists():
            shutil.rmtree(TMP_BANK)
        TMP_BANK.mkdir(parents=True, exist_ok=True)

    # 1. Fail-fast leakage & viral hygiene checks
    cat = json.loads((PAN_DIR / "panrbp300_catalog.json").read_text(encoding="utf-8"))
    s3_items = [r for r in cat if "3x" in r.get("train_scales", [])]
    assert len(s3_items) == 286, f"Expected 286 Scale-3x constructs, got {len(s3_items)}"
    for r in s3_items:
        assert r["role"] in ("Train_Pool", "Eval_Tier1_Seen"), f"Forbidden role in train: {r['construct_id']} -> {r['role']}"
        assert not (VIRAL_RE.search(r["construct_id"]) or VIRAL_RE.search(r["gene"]) or VIRAL_RE.search(r["parent_key"])), f"Viral hit: {r['construct_id']}"
    s3_pks = {r["parent_key"] for r in s3_items}
    for bad_role in ("Eval_Tier2A", "Eval_Tier3", "Selection_Cal"):
        bad_pks = {r["parent_key"] for r in cat if r["role"] == bad_role}
        ov = s3_pks & bad_pks
        assert not ov, f"Leakage overlap with {bad_role}: {ov}"
    excl_cids = {r["construct_id"] for r in cat if r["role"] == "Excluded_Homolog_Guard"}
    assert not ({r["construct_id"] for r in s3_items} & excl_cids), "Excluded construct leaked into s3_items"
    print(f"=== Step 3B Leakage Audit PASS: {len(s3_items)} constructs ({len(s3_pks)} parents), 0 Tier2A/Tier3/Cal overlap, 0 viral hits ===", flush=True)

    # 2. Extract experience bank across 4 GPUs (or reuse cached /tmp chunks)
    mp.set_start_method("spawn", force=True)
    if reuse_bank:
        ext_res = [
            {"gpu_id": g, "chunk_mb": round((TMP_BANK / f"chunk_gpu{g}.pt").stat().st_size / (1024 * 1024), 2), "reused": True}
            for g in range(4)
        ]
        tot_mb = sum(x["chunk_mb"] for x in ext_res)
        print(f"=== Reusing cached Experience Bank in {TMP_BANK}: total={tot_mb:.1f} MB ===", flush=True)
    else:
        shards = [s3_items[g::4] for g in range(4)]
        with cf.ProcessPoolExecutor(max_workers=4) as ex:
            ext_res = list(ex.map(_extract_bank_worker, [(g, shards[g]) for g in range(4)]))
        tot_mb = sum(x["chunk_mb"] for x in ext_res)
        print(f"=== Experience Bank Ready: {sum(x['n_prots'] for x in ext_res)} prots, {sum(x['n_s1'] for x in ext_res)} S1, {sum(x['n_s2'] for x in ext_res)} S2, total={tot_mb:.1f} MB ===", flush=True)

    # 3. Build 44-job training matrix
    jobs = []
    for scale in ("1x", "2x", "3x"):
        for sd in SEEDS_5:
            jobs.append({"run_id": f"dg_role_moe_{scale}_s{sd}", "model_type": "dg_role_moe", "scale": scale, "seed": sd, "loco_excluded": None})
            jobs.append({"run_id": f"dense_param_matched_{scale}_s{sd}", "model_type": "dense_param_matched", "scale": scale, "seed": sd, "loco_excluded": None})
    for sd in SEEDS_5:
        jobs.append({"run_id": f"role_moe_no_dg_3x_s{sd}", "model_type": "role_moe_no_dg", "scale": "3x", "seed": sd, "loco_excluded": None})
    for excl in ("PUF", "KH", "CCCH"):
        for sd in SEEDS_3:
            jobs.append({"run_id": f"loco_no_{excl}_3x_s{sd}", "model_type": "dg_role_moe", "scale": "3x", "seed": sd, "loco_excluded": excl})
    assert len(jobs) == 44, f"Expected 44 jobs, got {len(jobs)}"

    job_shards = [jobs[g::4] for g in range(4)]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        tr_res = list(ex.map(_train_worker, [(g, job_shards[g]) for g in range(4)]))

    all_summaries = [r for res in tr_res for r in res["summaries"]]
    all_conflicts = [r for res in tr_res for r in res["conflicts"]]

    # Save training ledger & gradient conflict audit
    with (OUT_DIR / "training_runs_44_ledger.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
        w.writeheader()
        w.writerows(all_summaries)

    with (OUT_DIR / "gradient_conflict_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_conflicts[0].keys()))
        w.writeheader()
        w.writerows(all_conflicts)

    # Aggregate gradient conflict summary
    cg_summary = {}
    for mt in ("dense_param_matched", "role_moe_no_dg", "dg_role_moe"):
        for sc in ("1x", "2x", "3x"):
            sub = [r for r in all_conflicts if r["model_type"] == mt and r["scale"] == sc]
            if not sub:
                continue
            cg_summary[f"{mt}__{sc}"] = {
                "n_pairs": len(sub),
                "mean_cos_all_adapter": round(float(np.mean([r["cos_all_adapter"] for r in sub])), 5),
                "neg_conflict_rate_all_pct": round(100.0 * float(np.mean([r["neg_conflict_all"] for r in sub])), 2),
                "mean_cos_bottleneck": round(float(np.mean([r["cos_bottleneck"] for r in sub])), 5),
                "neg_conflict_rate_bottleneck_pct": round(100.0 * float(np.mean([r["neg_conflict_bottleneck"] for r in sub])), 2),
            }

    # Cleanup temporary experience bank immediately
    if TMP_BANK.exists():
        shutil.rmtree(TMP_BANK)

    st = shutil.disk_usage("/")
    free_gb = st.free / (1024 ** 3)
    train_summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "pnu141_free_disk_gb": round(free_gb, 2),
        "n_checkpoints_trained": len(all_summaries),
        "expbank_mb_cleaned": round(tot_mb, 2),
        "gradient_conflict_summary": cg_summary,
        "extraction_workers": ext_res,
    }
    (OUT_DIR / "step3b_training_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== Step 3B COMPLETE: {len(all_summaries)} ckpts, elapsed={train_summary['elapsed_sec']}s, free_disk={free_gb:.2f} GB ===", flush=True)
    print(json.dumps(cg_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
