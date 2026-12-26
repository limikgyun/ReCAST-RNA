#!/usr/bin/env python3
"""
Track B: Adaptive-n Test-Time Scaling Benchmark for ReCAST-RNA on PanRBP-300 (68 Targets).

Fast, low-VRAM, mathematically lossless optimizations:
  1) Tight-length ProRB forward (`L_tight = l_n + 2`, `P_tight = p_vlen`), verified vs raw
     padded 512-token forward at startup in `--smoke` (with automatic fallback if needed).
  2) Single shared `union_toks` rollout for `Adaptive_TwoLevel` (fixed target `rho_struct`),
     sliced cleanly into `MB-100` and `MB-400` pools with exact per-candidate NFE accounting.
  3) Multi-threaded `ViennaRNA` folding on cache misses (thread-local SWIG `RNA.fold_compound`).
  4) Deferred single-batch `RNAtranslator` (`T5`) consensus scoring per target.

STRICT ZERO-ORACLE INVARIANT:
  Locked 3-seed Step 1 evaluators (`locked_oracles_v2/*.pt`) are NEVER queried
  during refinement, accept/revert, block escape, early halting, or Top-K selection.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT = ROOT / "external"
PAN_DIR = ROOT / "datasets" / "panrbp_v2"
STEP1_DIR = ROOT / "results" / "trackA_step1_panrbp300"
STEP2_DIR = ROOT / "results" / "trackA_step2_multibase_pdb"
STEP3_CKPT = ROOT / "results" / "trackA_step3_dg_rolemoe" / "checkpoints"
STEP4_DIR = ROOT / "results" / "trackA_step4_meta_icl_afk"
OUT_DIR = ROOT / "results" / "trackB_adaptive_n_scaling"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor

from run_phase1_gpu_smoke import (
    IDX_TO_BASE,
    NUC_IDS,
    ProRBPretrainMLMBackbone,
    encode_protein_esmc,
    local_tokens_to_rnafm_512,
)
from run_step2_multibase_draft_profiling import struct_bin
from run_step3_eval_scaling_multibase_and_causal import (
    decode_tokens,
    encode_seqs,
    forward_prorb_raw,
    load_locked_oracle_models,
    load_step3_checkpoint,
    seqs_to_onehot,
    target_emp_comp_pass,
)
from recast_rna import (
    AFKCalibratorAndETDSelector,
    TriDirectionalStructureTrajectoryMemory,
    compute_epistemic_pocket_distance,
    compute_multiplicity_profile_score,
    compute_token_uncertainty,
    extract_top_contact_pocket_tokens,
    freeze_sota_backbone_eval,
    fuse_intramolecular_attention_with_bpp,
    score_rnatranslator_consensus_batch,
    strict_biological_comp_gate,
)
from recast_rna.adaptive_n_scaling import (
    MACRO_ESCAPE_STEPS,
    PRE_ESCAPE_STEPS,
    acceptance_temperature,
    annealed_sampling_temp,
    annealed_step_budget,
    clamp_gate_lag,
    compute_internal_surrogate_fitness,
    make_memory_slice_view,
    scatter_memory_accepted_rows,
    select_adaptive_remask_positions,
    select_block_escape_mask,
    select_debiased_wetlab_portfolio,
    should_accept_proposal,
)
from recast_rna.dg_role_moe import ViennaBPPCache
from recast_rna.eval_panel import hamming_or_levenshtein
from recast_rna.multibase_generators import Base1RNAtranslatorGenerator
from recast_rna.structure_coupled_memory import (
    sample_with_pair_coherence,
    select_pair_linked_remask_positions,
)
from recast_rna.trajectory_memory import js_divergence, normalized_distribution
import model.model as _prorb_mm

_ORIG_MAKE_KEY_PADDING_MASK = _prorb_mm.make_key_padding_mask


def _dynamic_key_padding_mask(lengths: torch.Tensor) -> torch.Tensor:
    L = int(lengths.max().item())
    return (torch.arange(L, device=lengths.device).expand(lengths.size(0), -1) >= lengths.unsqueeze(1)).bool()


_prorb_mm.make_key_padding_mask = _dynamic_key_padding_mask

BASES_ORDER = ("Base-1", "Base-2", "Base-3", "Base-4")
HORIZONS_FULL = (0, 2, 5, 8, 12, 16, 20)
SEEDS_3 = (11, 22, 33)
NESTED_KS = (10, 25, 50, 96)
MAX_PROT_LEN = 384
TOP_K_POCKET = 12
MASK_ID = 4
GATE_THRESHOLD = 0.35
GPUS_4 = (0, 1, 2, 3)

_USE_TIGHT_FORWARD = True


def _fold_bpp_single_threadsafe(args: Tuple[str, float]) -> Tuple[str, np.ndarray]:
    """Thread-safe ViennaRNA BPP calculation with strictly thread-local SWIG objects."""
    seq, temp_c = args
    import RNA  # type: ignore

    L = len(seq)
    md = RNA.md()
    md.temperature = float(temp_c)
    md.uniq_ML = 1
    fc = RNA.fold_compound(seq, md)
    fc.pf()
    raw = np.asarray(fc.bpp(), dtype=np.float32)
    sub = raw[1 : L + 1, 1 : L + 1]
    sym = np.clip(sub + sub.T, 0.0, 1.0)
    np.fill_diagonal(sym, 0.0)
    return seq, sym


def compute_vienna_bpp_batch_fast(
    tokens: torch.Tensor,
    cache: ViennaBPPCache,
    thread_pool: Optional[cf.ThreadPoolExecutor],
    mask_token_id: int = 4,
    min_hairpin_sep: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    toks_np = tokens.detach().cpu().numpy()
    bsz, seq_len = toks_np.shape
    seqs = [
        "".join(IDX_TO_BASE[int(t)] if 0 <= int(t) < mask_token_id else "N" for t in toks_np[b])
        for b in range(bsz)
    ]
    out = np.zeros((bsz, seq_len, seq_len), dtype=np.float32)
    misses: List[str] = []
    miss_seen: Set[str] = set()
    for b, s in enumerate(seqs):
        hit = cache._store.get(s)
        if hit is not None:
            cache._store.move_to_end(s)
            cache.hits += 1
            out[b] = hit
        else:
            if s not in miss_seen:
                miss_seen.add(s)
                misses.append(s)

    if misses:
        if thread_pool is not None and len(misses) >= 8 and seq_len >= 38:
            results = list(
                thread_pool.map(
                    _fold_bpp_single_threadsafe,
                    [(s, cache.temperature_c) for s in misses],
                )
            )
            for s, sym in results:
                cache.misses += 1
                cache._store[s] = sym
                if len(cache._store) > cache.max_size:
                    cache._store.popitem(last=False)
        else:
            for s in misses:
                cache.get_bpp(s)
        for b, s in enumerate(seqs):
            out[b] = cache._store[s]

    bpp_t = torch.from_numpy(out).to(device=tokens.device, dtype=torch.float32)
    idx = torch.arange(seq_len, device=tokens.device)
    nl_mask = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() >= min_hairpin_sep).to(torch.float32).unsqueeze(0)
    bpp_paired = (bpp_t * nl_mask).sum(dim=-1).clamp(0.0, 1.0)
    return bpp_t, bpp_paired


@torch.no_grad()
def forward_prorb_fast(
    sota: ProRBPretrainMLMBackbone,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    use_bf16: bool = True,
    chunk_b: int = 64,
):
    if not _USE_TIGHT_FORWARD:
        return forward_prorb_raw(sota, local_toks, pemb_1, ppad_1, p_vlen, use_bf16=use_bf16, chunk_b=25)
    bsz, l_n = local_toks.shape
    if bsz > chunk_b:
        outs = [
            forward_prorb_fast(
                sota, local_toks[s : s + chunk_b], pemb_1, ppad_1, p_vlen, use_bf16=use_bf16, chunk_b=chunk_b
            )
            for s in range(0, bsz, chunk_b)
        ]
        return tuple(torch.cat([o[i] for o in outs], dim=0) for i in range(6))

    r_full, rpad_full = local_tokens_to_rnafm_512(local_toks)
    l_tight = l_n + 2
    r_tight = r_full[:, :l_tight]
    rpad_tight = rpad_full[:, :l_tight]

    if use_bf16:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_fm = sota.model.rna_model(r_tight, rpad_tight, output_attentions=True)
    else:
        out_fm = sota.model.rna_model(r_tight, rpad_tight, output_attentions=True)
    rna_raw = out_fm.last_hidden_state.to(torch.float32)
    fm_4 = torch.stack(
        [att[:, :, 1 : 1 + l_n, 1 : 1 + l_n].to(torch.float32).mean(dim=1) for att in out_fm.attentions[-4:]],
        dim=1,
    )
    del out_fm
    rna_self = sota.model.rna_norm(rna_raw)
    _, rna_emb, _, _, combo = sota.model.prorcom_attn(
        rna_self, pemb_1.expand(bsz, -1, -1), prot_pad=ppad_1.expand(bsz, -1), rna_pad=rpad_tight
    )
    h_pure = rna_emb[:, 1 : 1 + l_n, :].to(torch.float32)
    pure_l4 = sota.rna_proj(h_pure)[..., NUC_IDS].to(torch.float32)
    attn_rr_cpx = combo[1][:, :, 1 : 1 + l_n, 1 : 1 + l_n].to(torch.float32)
    attn_rp = combo[2][:, :, 1 : 1 + l_n, 1 : p_vlen - 1].to(torch.float32)
    attn_pr = combo[3][:, :, 1 : p_vlen - 1, 1 : 1 + l_n].to(torch.float32)
    return h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4


def _verify_tight_forward(
    sota: ProRBPretrainMLMBackbone,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
) -> float:
    global _USE_TIGHT_FORWARD
    sub = local_toks[: min(4, local_toks.shape[0])]
    prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_dn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        _prorb_mm.make_key_padding_mask = _ORIG_MAKE_KEY_PADDING_MASK
        o_raw = forward_prorb_raw(sota, sub, pemb_1, ppad_1, p_vlen, use_bf16=False, chunk_b=4)
        _prorb_mm.make_key_padding_mask = _dynamic_key_padding_mask
        o_fst = forward_prorb_fast(sota, sub, pemb_1, ppad_1, p_vlen, use_bf16=False, chunk_b=4)
        diffs = [
            float((normalized_distribution(a) - normalized_distribution(b)).abs().max().item())
            if idx == 3
            else float((a - b).abs().max().item())
            for idx, (a, b) in enumerate(zip(o_raw, o_fst))
        ]
        mx = max(diffs)
        if not math.isfinite(mx) or mx >= 0.05:
            print(f"[WARN] tight forward fp32 diff={mx:.6f} >= 0.05 (diffs={diffs}), falling back to padded 512", flush=True)
            _prorb_mm.make_key_padding_mask = _ORIG_MAKE_KEY_PADDING_MASK
            _USE_TIGHT_FORWARD = False
            torch.cuda.empty_cache()
        else:
            print(f"[VERIFY] forward_prorb_fast vs raw fp32 (L={sub.shape[1]}): max_abs_diff={mx:.6f} (diffs={[round(x, 6) for x in diffs]}) < 0.05 OK", flush=True)
        return mx
    except Exception as exc:
        print(f"[WARN] tight forward exception ({exc}), falling back to padded 512", flush=True)
        _prorb_mm.make_key_padding_mask = _ORIG_MAKE_KEY_PADDING_MASK
        _USE_TIGHT_FORWARD = False
        torch.cuda.empty_cache()
        return -1.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
        torch.backends.cudnn.allow_tf32 = prev_dn_tf32


def _fill_t5_cache(
    rt_gen: Base1RNAtranslatorGenerator,
    aa_seq: str,
    snap_dicts: Sequence[dict],
    t5_cache: Dict[str, float],
    batch_size: int = 128,
) -> None:
    missing: Set[str] = set()
    for sd in snap_dicts:
        for st in sd["states"]:
            sq = st["seq"]
            if sq not in t5_cache:
                missing.add(sq)
    if missing:
        mlist = sorted(missing)
        vals = score_rnatranslator_consensus_batch(rt_gen, aa_seq, mlist, batch_size=batch_size)
        for s, v in zip(mlist, vals):
            t5_cache[s] = float(v)


def _materialize_pool(
    raw_snap: dict,
    t5_cache: Dict[str, float],
    idx_list: Optional[Sequence[int]] = None,
) -> dict:
    states = raw_snap["states"] if idx_list is None else [raw_snap["states"][i] for i in idx_list]
    nfe_arr = raw_snap["nfe_used"] if idx_list is None else raw_snap["nfe_used"][np.asarray(idx_list, dtype=np.int64)]
    halt_arr = raw_snap["halted"] if idx_list is None else raw_snap["halted"][np.asarray(idx_list, dtype=np.int64)]
    rho_struct = float(raw_snap["rho_struct"])

    seqs = [st["seq"] for st in states]
    lp_adapt = np.array([st["lp_adapt"] for st in states], dtype=np.float64)
    lp_pure = np.array([st["lp_pure"] for st in states], dtype=np.float64)
    s_ll = np.array([st["s_ll"] for st in states], dtype=np.float64)
    s_struct = np.array([st["s_struct"] for st in states], dtype=np.float64)
    bpp_mean = np.array([st["bpp_mean"] for st in states], dtype=np.float64)
    mm_mean = np.array([st["mm_mean"] for st in states], dtype=np.float64)
    loop_acc = np.array([st["loop_acc"] for st in states], dtype=np.float64)
    reg_mult = np.array([st["reg_mult"] for st in states], dtype=np.float64)
    n_eff = np.array([st["n_eff"] for st in states], dtype=np.float64)
    cauchy_djs = np.array([st["cauchy_djs"] for st in states], dtype=np.float64)
    gate_conf = np.array([st["gate_conf"] for st in states], dtype=np.float64)
    phi_int = np.array([st["phi_int"] for st in states], dtype=np.float64)
    s_bins = [int(st["struct_bin"]) for st in states]
    t5_cons = np.array([t5_cache[s] for s in seqs], dtype=np.float64)
    struct_score_afk = (bpp_mean - 0.50 * mm_mean) if rho_struct >= 0.45 else loop_acc
    n_nan = int(
        (~np.isfinite(lp_adapt)).sum()
        + (~np.isfinite(lp_pure)).sum()
        + (~np.isfinite(t5_cons)).sum()
        + (~np.isfinite(phi_int)).sum()
    )
    return {
        "seqs": seqs,
        "adapted_lp": lp_adapt,
        "pure_lp": lp_pure,
        "s_ll": s_ll,
        "s_struct": s_struct,
        "struct_score": struct_score_afk,
        "bpp_mean": bpp_mean,
        "pair_mismatch_mean": mm_mean,
        "reg_mult": reg_mult,
        "n_eff": n_eff,
        "cauchy_djs": cauchy_djs,
        "gate_conf": gate_conf,
        "phi_int": phi_int,
        "struct_bins": s_bins,
        "t5_cons": t5_cons,
        "rho_struct": rho_struct,
        "mean_nfe_used": float(nfe_arr.mean()),
        "total_nfe_used": int(nfe_arr.sum()),
        "wall_sec": float(raw_snap["wall_sec"]),
        "n_halted": int(halt_arr.sum()),
        "n_accepted": int(raw_snap["n_accepted"]),
        "n_escaped": int(raw_snap["n_escaped"]),
        "n_nan": n_nan,
    }


def _slice_p1_cache(p1_cache: dict, idx_t: torch.Tensor) -> dict:
    return {k: v[idx_t].clone() for k, v in p1_cache.items()}


_TIER_RANK = {"A": 0, "B": 1, "C": 2}


def _live_guarded_states(cur_states: Sequence[dict], best_states: Sequence[dict]) -> List[dict]:
    """Emit live explored chain state, substituting best_states only if complexity tier degraded."""
    out = []
    for cs, bs in zip(cur_states, best_states):
        if _TIER_RANK.get(cs["comp_tier"], 2) > _TIER_RANK.get(bs["comp_tier"], 2):
            out.append(dict(bs))
        else:
            out.append(dict(cs))
    return out


def _build_state_dicts(
    seqs: Sequence[str],
    lp_pure: np.ndarray,
    lp_adapt: np.ndarray,
    s_ll: np.ndarray,
    s_struct: np.ndarray,
    bpp_mean: np.ndarray,
    mm_mean: np.ndarray,
    loop_acc: np.ndarray,
    reg_mult: np.ndarray,
    n_eff: np.ndarray,
    cauchy_djs: np.ndarray,
    gate_conf: np.ndarray,
    phi_int: np.ndarray,
    comp_tiers: Sequence[str],
) -> List[dict]:
    out = []
    for i in range(len(seqs)):
        bm = float(bpp_mean[i])
        out.append(
            {
                "seq": str(seqs[i]),
                "lp_pure": float(lp_pure[i]),
                "lp_adapt": float(lp_adapt[i]),
                "s_ll": float(s_ll[i]),
                "s_struct": float(s_struct[i]),
                "bpp_mean": bm,
                "mm_mean": float(mm_mean[i]),
                "loop_acc": float(loop_acc[i]),
                "reg_mult": float(reg_mult[i]),
                "n_eff": float(n_eff[i]),
                "cauchy_djs": float(cauchy_djs[i]),
                "gate_conf": float(gate_conf[i]),
                "phi_int": float(phi_int[i]),
                "comp_tier": str(comp_tiers[i]),
                "struct_bin": int(struct_bin(bm)),
            }
        )
    return out


def _compute_post_diagnostics(
    tokens: torch.Tensor,
    full_l4: torch.Tensor,
    site_pure_lp: torch.Tensor,
    attn_pr: torch.Tensor,
    bpp_p: torch.Tensor,
    pair_mismatch: torch.Tensor,
    gate: torch.nn.Module,
    h_pure: torch.Tensor,
    step_feats,
    clamp_tau: bool,
    cauchy_t: torch.Tensor,
    rho_struct: float,
    eta_eff: float,
):
    l_n = tokens.shape[1]
    tok_c = tokens.clamp(0, 3).unsqueeze(-1)
    lp_adapt = F.log_softmax(full_l4, dim=-1).gather(-1, tok_c).squeeze(-1).mean(dim=-1).cpu().numpy().astype(np.float64)
    lp_pure = site_pure_lp.mean(dim=-1).cpu().numpy().astype(np.float64)
    u_post, _, _ = compute_token_uncertainty(full_l4)
    phi_p, tau_p = step_feats.masked_if_memoryless(use_history=True)
    if clamp_tau:
        tau_p = clamp_gate_lag(tau_p, max_lag=5.0)
    gate_conf = torch.sigmoid(gate(h_pure, u_post, tau_p, phi_p)).mean(dim=-1).cpu().numpy().astype(np.float64)
    bpp_m = bpp_p.mean(dim=-1).cpu().numpy().astype(np.float64)
    mm_m = pair_mismatch.mean(dim=-1).cpu().numpy().astype(np.float64)
    pr_sal_t = float(l_n) * normalized_distribution(attn_pr).mean(dim=(1, 2))
    pr_sal_sig = torch.sigmoid(2.20 * (pr_sal_t - 1.12))
    loop_acc = (
        (((1.0 - bpp_p) * pr_sal_sig).sum(dim=-1) / pr_sal_sig.sum(dim=-1).clamp_min(1e-6))
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    tok_margin = (
        F.log_softmax(full_l4, dim=-1).gather(-1, tok_c).squeeze(-1) - math.log(0.25)
    ).cpu().numpy().astype(np.float64)
    n_eff, reg_mult = compute_multiplicity_profile_score(pr_sal_t.cpu().numpy(), tok_margin)
    cauchy_np = cauchy_t.cpu().numpy().astype(np.float64)
    seqs = decode_tokens(tokens)
    phi_int, s_ll, s_struct, comp_tiers = compute_internal_surrogate_fitness(
        seqs=seqs,
        lp_pure=lp_pure,
        lp_adapt=lp_adapt,
        bpp_mean=bpp_m,
        pair_mismatch_mean=mm_m,
        loop_acc=loop_acc,
        gate_conf=gate_conf,
        reg_mult=reg_mult,
        rho_struct=rho_struct,
        eta_eff=eta_eff,
    )
    return (
        seqs, lp_pure, lp_adapt, s_ll, s_struct, bpp_m, mm_m, loop_acc,
        reg_mult, n_eff, cauchy_np, gate_conf, phi_int, comp_tiers,
    )


@torch.no_grad()
def run_naive_overwrite_rollout(
    init_tokens: torch.Tensor,
    p1_slice: dict,
    sota: ProRBPretrainMLMBackbone,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    esmc_1: torch.Tensor,
    gate: torch.nn.Module,
    residual: torch.nn.Module,
    bpp_cache: ViennaBPPCache,
    thread_pool: Optional[cf.ThreadPoolExecutor],
    seed: int,
    kappa_epist: float,
    eta_deficit: float,
    rho_struct_override: float,
    horizons: Sequence[int],
    chunk_b: int = 64,
) -> Dict[int, dict]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    max_n = int(max(horizons))
    horizon_set = set(int(h) for h in horizons)
    snapshots: Dict[int, dict] = {}

    orig_alpha_max = float(residual.alpha_max)
    residual.alpha_max = orig_alpha_max * float(kappa_epist)
    try:
        tokens = init_tokens.clone()
        h_pure = p1_slice["h_pure"].clone()
        pure_l4 = p1_slice["pure_l4"].clone()
        attn_rp = p1_slice["attn_rp"].clone()
        attn_pr = p1_slice["attn_pr"].clone()
        attn_rr_cpx = p1_slice["attn_rr_cpx"].clone()
        fm_4 = p1_slice["fm_4"].clone()
        bpp_curr = p1_slice["bpp_sym"].clone()
        bpp_p = p1_slice["bpp_p"].clone()
        attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_curr)

        bsz, l_n = tokens.shape
        device = tokens.device
        p_res = pemb_1[:, 1 : p_vlen - 1, :].to(torch.float32)
        p_sum = p_res.mean(dim=1).expand(bsz, -1)
        e_b = esmc_1.expand(bsz, -1)
        tok_c = tokens.clamp(0, 3).unsqueeze(-1)
        site_pure_lp = F.log_softmax(pure_l4, dim=-1).gather(-1, tok_c).squeeze(-1).clone()

        memory = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        revision_counts = torch.zeros((bsz, l_n), dtype=torch.long, device=device)
        memory.register_commits(attn_rp, attn_pr, attn_rr, tokens != MASK_ID, step_t=1)
        step_feats = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=tokens)
        u_feats, p1_max, _ = compute_token_uncertainty(pure_l4)
        rho_struct = float(rho_struct_override)
        eff_budget = max(3, int(round((0.072 + 0.134 * rho_struct) * float(l_n))))
        eta_eff = float(kappa_epist) * float(eta_deficit)

        prev_rp = attn_rp.detach()
        last_cauchy = torch.zeros(bsz, device=device)
        zeros_bool = np.zeros(bsz, dtype=bool)

        if 0 in horizon_set:
            pr_n = normalized_distribution(attn_pr)
            s_int0 = torch.sigmoid(2.20 * (float(l_n) * pr_n.mean(dim=(1, 2)) - 1.12))
            tr0, tw0 = extract_top_contact_pocket_tokens(p_res, step_feats.recip_pocket_dist, top_k=TOP_K_POCKET)
            hf0 = residual(
                h_pure, step_feats.phi, prot_summary=p_sum,
                active_mask=torch.ones((bsz, l_n), dtype=torch.bool, device=device),
                esmc_summary=e_b, nonlocal_contact_dist=step_feats.nonlocal_contact_dist,
                pair_mismatch=step_feats.pair_mismatch, bpp_paired=bpp_p,
                interface_saliency=s_int0, top_res=tr0, top_weights=tw0, constant_envelope=True,
            )
            fl0 = sota.rna_proj(hf0)[..., NUC_IDS].to(torch.float32)
            diag0 = _compute_post_diagnostics(
                tokens, fl0, site_pure_lp, attn_pr, bpp_p, step_feats.pair_mismatch,
                gate, h_pure, step_feats, False, last_cauchy, rho_struct, eta_eff,
            )
            snapshots[0] = {
                "states": _build_state_dicts(*diag0),
                "nfe_used": np.ones(bsz, dtype=np.int64),
                "halted": zeros_bool.copy(),
                "rho_struct": rho_struct,
                "wall_sec": time.perf_counter() - t0,
                "n_accepted": 0,
                "n_escaped": 0,
            }

        nfe = 1
        for r in range(1, max_n + 1):
            pre_unmasked = tokens.clone()
            is_unmasked = tokens != MASK_ID
            phi_eff, tau_eff = step_feats.masked_if_memoryless(use_history=True)
            g_logits = gate(h_pure, u_feats, tau_eff, phi_eff)
            pr_norm = normalized_distribution(attn_pr)
            s_int_live = torch.sigmoid(2.20 * (float(l_n) * pr_norm.mean(dim=(1, 2)) - 1.12))
            remask_sel, linked_pairs = select_pair_linked_remask_positions(
                g_logits, is_unmasked=is_unmasked, revision_counts=revision_counts,
                tokens=tokens, pair_coupling=step_feats.pair_coupling, pair_mismatch=step_feats.pair_mismatch,
                budget_per_seq=eff_budget, threshold=GATE_THRESHOLD, pair_coupling_threshold=0.042,
                rho_struct=rho_struct, interface_saliency=s_int_live, token_max_prob=p1_max,
                enable_occlusion_unfolding=True,
            )
            tokens = tokens.masked_fill(remask_sel, MASK_ID)
            revision_counts = revision_counts + remask_sel.long()

            h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4 = forward_prorb_fast(
                sota, tokens, pemb_1, ppad_1, p_vlen, use_bf16=True, chunk_b=chunk_b
            )
            nfe += 1
            keep_f = (~remask_sel).to(bpp_curr.dtype)
            bpp_masked = bpp_curr * (0.5 + 0.5 * (keep_f.unsqueeze(-1) * keep_f.unsqueeze(-2)))
            attn_rr_masked = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_masked)

            memory.clear_remasked_anchors(remask_sel)
            sf_live = memory.peek_features(attn_rp, attn_pr, attn_rr_masked, step_t=nfe, tokens=tokens)
            pr_norm_l = normalized_distribution(attn_pr)
            s_int_l = torch.sigmoid(2.20 * (float(l_n) * pr_norm_l.mean(dim=(1, 2)) - 1.12))
            top_res, top_w = extract_top_contact_pocket_tokens(p_res, sf_live.recip_pocket_dist, top_k=TOP_K_POCKET)

            h_adapt = residual(
                h_pure, sf_live.phi, prot_summary=p_sum, active_mask=remask_sel, esmc_summary=e_b,
                nonlocal_contact_dist=sf_live.nonlocal_contact_dist, pair_mismatch=sf_live.pair_mismatch,
                bpp_paired=bpp_p, interface_saliency=s_int_l, top_res=top_res, top_weights=top_w,
            )
            logits_v = sota.rna_proj(h_adapt)[..., NUC_IDS].to(torch.float32)
            last_cauchy = js_divergence(attn_rp, prev_rp).mean(dim=(1, 2))
            prev_rp = attn_rp.detach()

            u_feats, p1_max, _ = compute_token_uncertainty(logits_v)
            now_masked = tokens == MASK_ID
            _, pred = sample_with_pair_coherence(
                logits_v, now_masked=now_masked, linked_pairs=linked_pairs,
                temperature=0.75, pair_wc_bonus=1.35, pair_coupling_threshold=0.042, current_tokens=tokens,
            )
            tokens = torch.where(now_masked, pred, tokens)
            if bool(now_masked.any().item()):
                lp_now = F.log_softmax(pure_l4, dim=-1).gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
                site_pure_lp = torch.where(now_masked, lp_now, site_pure_lp)

            changed = (tokens != pre_unmasked).any(dim=-1)
            if bool(changed.any().item()):
                ch_i = torch.nonzero(changed, as_tuple=False).squeeze(-1)
                b_new, bp_new = compute_vienna_bpp_batch_fast(tokens[ch_i], bpp_cache, thread_pool, mask_token_id=MASK_ID)
                bpp_curr[ch_i] = b_new
                bpp_p[ch_i] = bp_new
            attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_curr)
            if now_masked.any():
                memory.register_commits(attn_rp, attn_pr, attn_rr, now_masked, step_t=nfe)
            step_feats = memory.peek_features(attn_rp, attn_pr, attn_rr, step_t=nfe, tokens=tokens)

            h_full = residual(
                h_pure, sf_live.phi, prot_summary=p_sum,
                active_mask=torch.ones((bsz, l_n), dtype=torch.bool, device=device),
                esmc_summary=e_b, nonlocal_contact_dist=step_feats.nonlocal_contact_dist,
                pair_mismatch=step_feats.pair_mismatch, bpp_paired=bpp_p,
                interface_saliency=s_int_l, top_res=top_res, top_weights=top_w, constant_envelope=True,
            )
            full_l4 = sota.rna_proj(h_full)[..., NUC_IDS].to(torch.float32)

            if r in horizon_set:
                diag_r = _compute_post_diagnostics(
                    tokens, full_l4, site_pure_lp, attn_pr, bpp_p, step_feats.pair_mismatch,
                    gate, h_pure, step_feats, False, last_cauchy, rho_struct, eta_eff,
                )
                snapshots[r] = {
                    "states": _build_state_dicts(*diag_r),
                    "nfe_used": np.full(bsz, nfe, dtype=np.int64),
                    "halted": zeros_bool.copy(),
                    "rho_struct": rho_struct,
                    "wall_sec": time.perf_counter() - t0,
                    "n_accepted": 0,
                    "n_escaped": 0,
                }
    finally:
        residual.alpha_max = orig_alpha_max

    return snapshots


@torch.no_grad()
def run_adaptive_n_rollout(
    init_tokens: torch.Tensor,
    p1_slice: dict,
    sota: ProRBPretrainMLMBackbone,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    esmc_1: torch.Tensor,
    gate: torch.nn.Module,
    residual: torch.nn.Module,
    bpp_cache: ViennaBPPCache,
    thread_pool: Optional[cf.ThreadPoolExecutor],
    seed: int,
    kappa_epist: float,
    eta_deficit: float,
    rho_struct_override: float,
    horizons: Sequence[int],
    enable_block_escape: bool = True,
    enable_early_halting: bool = True,
    chunk_b: int = 64,
) -> Dict[int, dict]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed + 1777)
    max_n = int(max(horizons))
    horizon_set = set(int(h) for h in horizons)
    snapshots: Dict[int, dict] = {}

    orig_alpha_max = float(residual.alpha_max)
    residual.alpha_max = orig_alpha_max * float(kappa_epist)
    try:
        tokens = init_tokens.clone()
        h_pure = p1_slice["h_pure"].clone()
        pure_l4 = p1_slice["pure_l4"].clone()
        attn_rp = p1_slice["attn_rp"].clone()
        attn_pr = p1_slice["attn_pr"].clone()
        attn_rr_cpx = p1_slice["attn_rr_cpx"].clone()
        fm_4 = p1_slice["fm_4"].clone()
        bpp_curr = p1_slice["bpp_sym"].clone()
        bpp_p = p1_slice["bpp_p"].clone()
        attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_curr)

        bsz, l_n = tokens.shape
        device = tokens.device
        p_res = pemb_1[:, 1 : p_vlen - 1, :].to(torch.float32)
        p_sum = p_res.mean(dim=1).expand(bsz, -1)
        e_b = esmc_1.expand(bsz, -1)
        tok_c = tokens.clamp(0, 3).unsqueeze(-1)
        site_pure_lp = F.log_softmax(pure_l4, dim=-1).gather(-1, tok_c).squeeze(-1).clone()

        memory = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        memory.register_commits(attn_rp, attn_pr, attn_rr, tokens != MASK_ID, step_t=1)
        step_feats = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=tokens)
        u_feats, p1_max, _ = compute_token_uncertainty(pure_l4)
        rho_struct = float(rho_struct_override)
        eff_budget = max(3, int(round((0.072 + 0.134 * rho_struct) * float(l_n))))
        eta_eff = float(kappa_epist) * float(eta_deficit)

        pr_norm0 = normalized_distribution(attn_pr)
        s_int0 = torch.sigmoid(2.20 * (float(l_n) * pr_norm0.mean(dim=(1, 2)) - 1.12))
        tr0, tw0 = extract_top_contact_pocket_tokens(p_res, step_feats.recip_pocket_dist, top_k=TOP_K_POCKET)
        hf0 = residual(
            h_pure, step_feats.phi, prot_summary=p_sum,
            active_mask=torch.ones((bsz, l_n), dtype=torch.bool, device=device),
            esmc_summary=e_b, nonlocal_contact_dist=step_feats.nonlocal_contact_dist,
            pair_mismatch=step_feats.pair_mismatch, bpp_paired=bpp_p,
            interface_saliency=s_int0, top_res=tr0, top_weights=tw0, constant_envelope=True,
        )
        full_l4 = sota.rna_proj(hf0)[..., NUC_IDS].to(torch.float32)

        last_cauchy = torch.zeros(bsz, device=device)
        diag0 = _compute_post_diagnostics(
            tokens, full_l4, site_pure_lp, attn_pr, bpp_p, step_feats.pair_mismatch,
            gate, h_pure, step_feats, True, last_cauchy, rho_struct, eta_eff,
        )
        cur_states = _build_state_dicts(*diag0)
        best_states = [dict(st) for st in cur_states]
        cur_phi = np.array([st["phi_int"] for st in cur_states], dtype=np.float64)
        best_phi = cur_phi.copy()
        tabu_sets: List[Set[str]] = [{st["seq"]} for st in cur_states]

        revision_counts = torch.zeros((bsz, l_n), dtype=torch.long, device=device)
        last_attempted_step = torch.full((bsz, l_n), -10, dtype=torch.long, device=device)
        stagnant_steps = np.zeros(bsz, dtype=np.int64)
        consec_settled = np.zeros(bsz, dtype=np.int64)
        halted = torch.zeros(bsz, dtype=torch.bool, device=device)
        nfe_used = np.ones(bsz, dtype=np.int64)
        n_accepted_tot = 0
        n_escaped_tot = 0

        if 0 in horizon_set:
            snapshots[0] = {
                "states": [dict(st) for st in best_states],
                "nfe_used": nfe_used.copy(),
                "halted": halted.cpu().numpy().copy(),
                "rho_struct": rho_struct,
                "wall_sec": time.perf_counter() - t0,
                "n_accepted": 0,
                "n_escaped": 0,
            }

        for r in range(1, max_n + 1):
            act_mask = (~halted) if enable_early_halting else torch.ones(bsz, dtype=torch.bool, device=device)
            act_idx = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
            if act_idx.numel() == 0:
                if r in horizon_set:
                    snapshots[r] = {
                        "states": _live_guarded_states(cur_states, best_states),
                        "nfe_used": nfe_used.copy(),
                        "halted": halted.cpu().numpy().copy(),
                        "rho_struct": rho_struct,
                        "wall_sec": time.perf_counter() - t0,
                        "n_accepted": n_accepted_tot,
                        "n_escaped": n_escaped_tot,
                    }
                continue

            act_np = act_idx.cpu().numpy()
            tok_act = tokens[act_idx]
            hp_act = h_pure[act_idx]
            uf_act = u_feats[act_idx]
            p1m_act = p1_max[act_idx]
            rev_act = revision_counts[act_idx]
            last_act = last_attempted_step[act_idx]
            phi_sf_act = step_feats.phi[act_idx]
            tau_sf_act = clamp_gate_lag(step_feats.tau[act_idx], max_lag=5.0)
            pc_act = step_feats.pair_coupling[act_idx]
            pm_act = step_feats.pair_mismatch[act_idx]
            apr_act = attn_pr[act_idx]

            g_logits = gate(hp_act, uf_act, tau_sf_act, phi_sf_act)
            g_probs = torch.sigmoid(g_logits)
            pr_norm = normalized_distribution(apr_act)
            s_int_live = torch.sigmoid(2.20 * (float(l_n) * pr_norm.mean(dim=(1, 2)) - 1.12))

            b_r = annealed_step_budget(eff_budget, r)
            t_samp_micro = annealed_sampling_temp(r)
            remask_act, linked_act = select_adaptive_remask_positions(
                gate_logits=g_logits,
                is_unmasked=(tok_act != MASK_ID),
                revision_counts=rev_act,
                last_attempted_step=last_act,
                step_r=r,
                tokens=tok_act,
                pair_coupling=pc_act,
                pair_mismatch=pm_act,
                budget_per_seq=b_r,
                threshold=GATE_THRESHOLD,
                cooldown_steps=2,
                max_revisions=8,
                rev_penalty=0.06,
                pair_coupling_threshold=0.042,
                rho_struct=rho_struct,
                interface_saliency=s_int_live,
                token_max_prob=p1m_act,
                enable_occlusion_unfolding=True,
            )

            esc_flags = [False] * int(act_idx.numel())
            if enable_block_escape and (r in MACRO_ESCAPE_STEPS) and (rho_struct >= 0.30 or eta_eff >= 0.40):
                esc_flags = [bool(stagnant_steps[int(g)] >= 2) for g in act_np]
                if any(esc_flags):
                    tok_margin_act = (
                        F.log_softmax(full_l4[act_idx], dim=-1)
                        .gather(-1, tok_act.clamp(0, 3).unsqueeze(-1))
                        .squeeze(-1)
                        - math.log(0.25)
                    )
                    esc_mask, esc_trig = select_block_escape_mask(
                        gate_probs=g_probs, pair_coupling=pc_act, pair_mismatch=pm_act,
                        token_margin=tok_margin_act, is_unmasked=(tok_act != MASK_ID),
                        escape_candidates=esc_flags,
                    )
                    for loc_i, trig in enumerate(esc_trig):
                        if trig:
                            remask_act[loc_i] = esc_mask[loc_i]
                            linked_act[loc_i] = []
                    esc_flags = esc_trig

            n_rem_act = remask_act.sum(dim=-1)
            zero_rem_local = (n_rem_act == 0)
            if bool(zero_rem_local.any().item()):
                for loc_i in torch.nonzero(zero_rem_local, as_tuple=False).squeeze(-1).tolist():
                    g_i = int(act_np[loc_i])
                    stagnant_steps[g_i] += 1
                    consec_settled[g_i] += 1
                    if enable_early_halting and r >= 8 and consec_settled[g_i] >= 2:
                        halted[g_i] = True

            run_loc = torch.nonzero(n_rem_act > 0, as_tuple=False).squeeze(-1)
            if run_loc.numel() > 0:
                run_idx = act_idx[run_loc]
                run_np = run_idx.cpu().numpy()
                remask_run = remask_act[run_loc]
                linked_run = [linked_act[int(i)] for i in run_loc.tolist()]
                esc_run = [esc_flags[int(i)] for i in run_loc.tolist()]
                tok_run_orig = tokens[run_idx]
                tok_run_masked = tok_run_orig.masked_fill(remask_run, MASK_ID)

                last_attempted_step[run_idx] = torch.where(
                    remask_run,
                    torch.full_like(last_attempted_step[run_idx], r),
                    last_attempted_step[run_idx],
                )

                h_p_prop, l4_p_prop, rp_prop, pr_prop, rr_cpx_prop, fm4_prop = forward_prorb_fast(
                    sota, tok_run_masked, pemb_1, ppad_1, p_vlen, use_bf16=True, chunk_b=chunk_b
                )
                nfe_used[run_np] += 1

                bpp_cur_run = bpp_curr[run_idx]
                bpp_p_run = bpp_p[run_idx]
                keep_f = (~remask_run).to(bpp_cur_run.dtype)
                bpp_masked = bpp_cur_run * (0.5 + 0.5 * (keep_f.unsqueeze(-1) * keep_f.unsqueeze(-2)))
                rr_masked = fuse_intramolecular_attention_with_bpp(rr_cpx_prop, fm4_prop, bpp_masked)

                sub_mem = make_memory_slice_view(memory, run_idx)
                sub_mem.clear_remasked_anchors(remask_run)
                sf_live = sub_mem.peek_features(rp_prop, pr_prop, rr_masked, step_t=r + 1, tokens=tok_run_masked)
                pr_norm_l = normalized_distribution(pr_prop)
                s_int_l = torch.sigmoid(2.20 * (float(l_n) * pr_norm_l.mean(dim=(1, 2)) - 1.12))
                top_res, top_w = extract_top_contact_pocket_tokens(p_res, sf_live.recip_pocket_dist, top_k=TOP_K_POCKET)

                m_r = int(run_idx.numel())
                h_adapt = residual(
                    h_p_prop, sf_live.phi, prot_summary=p_sum[:m_r], active_mask=remask_run,
                    esmc_summary=e_b[:m_r], nonlocal_contact_dist=sf_live.nonlocal_contact_dist,
                    pair_mismatch=sf_live.pair_mismatch, bpp_paired=bpp_p_run,
                    interface_saliency=s_int_l, top_res=top_res, top_weights=top_w,
                )
                logits_v = sota.rna_proj(h_adapt)[..., NUC_IDS].to(torch.float32)
                cauchy_prop = js_divergence(rp_prop, attn_rp[run_idx]).mean(dim=(1, 2))

                now_m = tok_run_masked == MASK_ID
                _, pred_micro = sample_with_pair_coherence(
                    logits_v, now_masked=now_m, linked_pairs=linked_run,
                    temperature=t_samp_micro, pair_wc_bonus=1.35,
                    pair_coupling_threshold=0.042, current_tokens=tok_run_masked,
                )
                if any(esc_run):
                    probs_esc = torch.softmax(logits_v / 0.92, dim=-1)
                    pred_esc = torch.multinomial(probs_esc.reshape(-1, 4), 1).reshape(m_r, l_n)
                    esc_t = torch.tensor(esc_run, dtype=torch.bool, device=device).unsqueeze(-1)
                    pred_use = torch.where(esc_t, pred_esc, pred_micro)
                else:
                    pred_use = pred_micro

                tok_prop = torch.where(now_m, pred_use, tok_run_masked)
                lp_now_prop = F.log_softmax(l4_p_prop, dim=-1).gather(-1, tok_prop.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
                site_lp_prop = torch.where(now_m, lp_now_prop, site_pure_lp[run_idx])

                bpp_prop = bpp_cur_run.clone()
                bpp_p_prop = bpp_p_run.clone()
                changed_prop = (tok_prop != tok_run_orig).any(dim=-1)
                if bool(changed_prop.any().item()):
                    ch_l = torch.nonzero(changed_prop, as_tuple=False).squeeze(-1)
                    b_new, bp_new = compute_vienna_bpp_batch_fast(tok_prop[ch_l], bpp_cache, thread_pool, mask_token_id=MASK_ID)
                    bpp_prop[ch_l] = b_new
                    bpp_p_prop[ch_l] = bp_new
                rr_prop = fuse_intramolecular_attention_with_bpp(rr_cpx_prop, fm4_prop, bpp_prop)

                sub_mem.register_commits(rp_prop, pr_prop, rr_prop, now_m, step_t=r + 1)
                sf_post = sub_mem.step_features(rp_prop, pr_prop, rr_prop, step_t=r + 1, tokens=tok_prop)

                h_full_prop = residual(
                    h_p_prop, sf_live.phi, prot_summary=p_sum[:m_r],
                    active_mask=torch.ones((m_r, l_n), dtype=torch.bool, device=device),
                    esmc_summary=e_b[:m_r], nonlocal_contact_dist=sf_post.nonlocal_contact_dist,
                    pair_mismatch=sf_post.pair_mismatch, bpp_paired=bpp_p_prop,
                    interface_saliency=s_int_l, top_res=top_res, top_weights=top_w, constant_envelope=True,
                )
                fl4_prop = sota.rna_proj(h_full_prop)[..., NUC_IDS].to(torch.float32)
                uf_prop, p1m_prop, _ = compute_token_uncertainty(logits_v)

                diag_prop = _compute_post_diagnostics(
                    tok_prop, fl4_prop, site_lp_prop, pr_prop, bpp_p_prop,
                    sf_post.pair_mismatch, gate, h_p_prop, sf_post, True, cauchy_prop,
                    rho_struct, eta_eff,
                )
                prop_states = _build_state_dicts(*diag_prop)

                t_acc_micro = acceptance_temperature(r)
                acc_local = torch.zeros(m_r, dtype=torch.bool, device=device)
                cau_np = cauchy_prop.detach().cpu().numpy()

                for loc_i in range(m_r):
                    g_i = int(run_np[loc_i])
                    st_p = prop_states[loc_i]
                    t_acc_b = max(t_acc_micro, 0.04) if esc_run[loc_i] else t_acc_micro
                    rng_u = float(rng.random())
                    acc = should_accept_proposal(
                        phi_curr=float(cur_phi[g_i]),
                        phi_prop=float(st_p["phi_int"]),
                        comp_tier_curr=cur_states[g_i]["comp_tier"],
                        comp_tier_prop=st_p["comp_tier"],
                        seq_prop=st_p["seq"],
                        tabu_set=tabu_sets[g_i],
                        t_acc=t_acc_b,
                        rng_u=rng_u,
                    )
                    if acc:
                        acc_local[loc_i] = True
                        n_accepted_tot += 1
                        if esc_run[loc_i]:
                            n_escaped_tot += 1
                        cur_states[g_i] = st_p
                        cur_phi[g_i] = float(st_p["phi_int"])
                        tabu_sets[g_i].add(st_p["seq"])
                        consec_settled[g_i] = 0
                        if st_p["phi_int"] > best_phi[g_i] + 1e-6:
                            best_phi[g_i] = float(st_p["phi_int"])
                            best_states[g_i] = dict(st_p)
                            stagnant_steps[g_i] = 0
                        else:
                            stagnant_steps[g_i] += 1
                    else:
                        stagnant_steps[g_i] += 1
                        if (
                            float(cau_np[loc_i]) < 0.0015
                            and cur_states[g_i]["gate_conf"] < 0.28
                            and cur_states[g_i]["mm_mean"] < 0.020
                            and stagnant_steps[g_i] >= 3
                            and (r not in PRE_ESCAPE_STEPS)
                        ):
                            consec_settled[g_i] += 1
                        else:
                            consec_settled[g_i] = 0
                        if enable_early_halting and r >= 8 and consec_settled[g_i] >= 2:
                            halted[g_i] = True

                if bool(acc_local.any().item()):
                    al = torch.nonzero(acc_local, as_tuple=False).squeeze(-1)
                    ag = run_idx[al]
                    tokens[ag] = tok_prop[al]
                    site_pure_lp[ag] = site_lp_prop[al]
                    h_pure[ag] = h_p_prop[al]
                    pure_l4[ag] = l4_p_prop[al]
                    full_l4[ag] = fl4_prop[al]
                    attn_rp[ag] = rp_prop[al]
                    attn_pr[ag] = pr_prop[al]
                    attn_rr[ag] = rr_prop[al]
                    bpp_curr[ag] = bpp_prop[al]
                    bpp_p[ag] = bpp_p_prop[al]
                    u_feats[ag] = uf_prop[al]
                    p1_max[ag] = p1m_prop[al]
                    last_cauchy[ag] = cauchy_prop[al]
                    revision_counts[ag] = revision_counts[ag] + remask_run[al].long()
                    step_feats.phi[ag] = sf_post.phi[al]
                    step_feats.tau[ag] = sf_post.tau[al]
                    step_feats.d_js_anchor_mean[ag] = sf_post.d_js_anchor_mean[al]
                    step_feats.pair_coupling[ag] = sf_post.pair_coupling[al]
                    step_feats.nonlocal_contact_dist[ag] = sf_post.nonlocal_contact_dist[al]
                    step_feats.pair_mismatch[ag] = sf_post.pair_mismatch[al]
                    step_feats.recip_pocket_dist[ag] = sf_post.recip_pocket_dist[al]
                    scatter_memory_accepted_rows(memory, sub_mem, run_idx, acc_local)

            if r in horizon_set:
                snapshots[r] = {
                    "states": _live_guarded_states(cur_states, best_states),
                    "nfe_used": nfe_used.copy(),
                    "halted": halted.cpu().numpy().copy(),
                    "rho_struct": rho_struct,
                    "wall_sec": time.perf_counter() - t0,
                    "n_accepted": n_accepted_tot,
                    "n_escaped": n_escaped_tot,
                }
    finally:
        residual.alpha_max = orig_alpha_max

    return snapshots


def _eval_selected_panel_post_hoc(
    pool: dict,
    sel_order: List[int],
    oracle_mdls: list,
    audit: dict,
    source_groups: Sequence[str],
    device: torch.device,
    ks: Sequence[int] = NESTED_KS,
) -> dict:
    """Strictly POST-SELECTION evaluation with locked 3-seed Step 1 oracle ensemble."""
    sel_seqs_all = [pool["seqs"][i] for i in sel_order]
    k_max_got = len(sel_seqs_all)
    oh, mk = seqs_to_onehot(sel_seqs_all, device)
    with torch.no_grad():
        preds = [m(oh, mk).detach().cpu().numpy().astype(np.float64) for m in oracle_mdls]
    ens = np.mean(np.stack(preds, axis=0), axis=0)
    higher = bool(audit["higher_is_stronger"])
    cut = float(audit["primary_cutoff"])
    hits = (ens >= cut) if higher else (ens <= cut)
    emp_ok = np.array([target_emp_comp_pass(s, audit["emp_comp"]) for s in sel_seqs_all], dtype=bool)
    tier_a_ok = np.array([strict_biological_comp_gate(s)[1] for s in sel_seqs_all], dtype=bool)
    comp_hits = hits & emp_ok

    res: Dict[str, object] = {}
    for k in ks:
        ke = min(int(k), k_max_got)
        if ke <= 0:
            continue
        res[f"hit@{k}"] = float(hits[:ke].mean())
        res[f"comp_hit@{k}"] = float(comp_hits[:ke].mean())
        res[f"pass@{k}"] = float(1.0 if comp_hits[:ke].any() else 0.0)
        res[f"comp_pass@{k}"] = float(emp_ok[:ke].mean())
        res[f"tier_a_pass@{k}"] = float(tier_a_ok[:ke].mean())

    s10_seqs = sel_seqs_all[: min(10, k_max_got)]
    if len(s10_seqs) >= 2:
        dists = [
            hamming_or_levenshtein(s10_seqs[i], s10_seqs[j])
            for i in range(len(s10_seqs))
            for j in range(i + 1, len(s10_seqs))
        ]
        res["mean_edit10"] = float(np.mean(dists))
    else:
        res["mean_edit10"] = 0.0

    s10_srcs = [source_groups[sel_order[i]] for i in range(min(10, k_max_got))]
    c10 = Counter(s10_srcs)
    for b in BASES_ORDER:
        res[f"share10_{b}"] = float(c10.get(b, 0) / max(1, len(s10_srcs)))

    if higher:
        res["best_score_panel"] = float(np.max(ens))
        res["top10_mean_score"] = float(np.mean(ens[: min(10, k_max_got)]))
    else:
        res["best_score_panel"] = float(np.min(ens))
        res["top10_mean_score"] = float(np.mean(ens[: min(10, k_max_got)]))
        res["hits_100nm_panel"] = int((ens <= -9.55).sum())
        res["hits_top10pct_panel"] = int((ens <= cut).sum())
    return res


def _score_and_eval(
    pool: dict,
    selector_mode: str,
    afk: AFKCalibratorAndETDSelector,
    d_epist: float,
    source_groups: Sequence[str],
    oracle_mdls: list,
    audit: dict,
    device: torch.device,
    ks: Sequence[int],
) -> dict:
    k_max = max(ks)
    if selector_mode == "afk":
        fm = afk.build_feature_matrix(
            pool["adapted_lp"], pool["t5_cons"], pool["reg_mult"],
            pool["cauchy_djs"], pool["gate_conf"], pool["struct_score"],
        )
        p_cal = afk.predict_p_cal(fm, d_epist=d_epist, k_shots=0)
        sel_order, _ = afk.select_etd_panel(
            seqs=pool["seqs"], p_cal=p_cal, struct_bins=pool["struct_bins"],
            source_groups=source_groups, k=k_max, min_edit_ratio=0.18,
            lambda_struct=0.20, lambda_src=0.15,
        )
    elif selector_mode == "debiased":
        sel_order, _ = select_debiased_wetlab_portfolio(
            seqs=pool["seqs"], s_ll=pool["s_ll"], reg_mult=pool["reg_mult"],
            t5_cons=pool["t5_cons"], cauchy_djs=pool["cauchy_djs"],
            gate_conf=pool["gate_conf"], s_struct=pool["s_struct"],
            struct_bins=pool["struct_bins"], source_groups=source_groups,
            d_epist=d_epist, k_max=k_max, min_edit_ratio=0.18,
            lambda_struct=0.22, lambda_src=0.20,
        )
    else:
        raise ValueError(f"Unknown selector_mode: {selector_mode}")

    ev = _eval_selected_panel_post_hoc(pool, sel_order, oracle_mdls, audit, source_groups, device, ks=ks)
    ev["mean_nfe_used"] = float(pool["mean_nfe_used"])
    ev["total_nfe_used"] = int(pool["total_nfe_used"])
    ev["wall_sec"] = float(pool["wall_sec"])
    ev["n_halted"] = int(pool["n_halted"])
    ev["n_accepted"] = int(pool["n_accepted"])
    ev["n_escaped"] = int(pool["n_escaped"])
    ev["mean_pair_mismatch"] = float(pool["pair_mismatch_mean"].mean())
    ev["mean_phi_int"] = float(pool["phi_int"].mean())
    ev["n_nan"] = int(pool["n_nan"])
    return ev


def worker_fn(args: tuple[int, list[dict], bool]) -> dict:
    gpu_id, targets, is_smoke = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        thread_pool: Optional[cf.Executor] = cf.ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn"))
    except Exception as exc:
        print(f"[WARN] GPU {gpu_id} ProcessPoolExecutor unavailable ({exc}); folding single-process", flush=True)
        thread_pool = None
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats(gpu_id)

    bpp_cache = ViennaBPPCache(max_size=32768, temperature_c=25.0)
    rt_gen = Base1RNAtranslatorGenerator(ROOT, device=device)
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    afk = AFKCalibratorAndETDSelector.load(STEP4_DIR / "afk_calibration_params.json")
    seeds_run = (11,) if is_smoke else SEEDS_3
    ck_nodg = {sd: load_step3_checkpoint(STEP3_CKPT / f"role_moe_no_dg_3x_s{sd}.pt", device) for sd in seeds_run}
    drafts_npz = np.load(STEP2_DIR / "multibase_raw_drafts_68targets.npz", allow_pickle=True)

    horizon_rows: List[dict] = []
    seed_rows: List[dict] = []
    nelfe_diag_rows: List[dict] = []
    verified_tight = False

    try:
        for ti, t in enumerate(targets):
            t_start = time.perf_counter()
            cid = t["construct_id"]
            role = t["role"]
            clan = t["pfam_clan"]
            aa_seq = t["prot_seq"]
            audit = t["audit"]
            oracle_mdls = load_locked_oracle_models(cid, device)

            mb_seqs = [str(s) for s in drafts_npz[f"{cid}__MultiBase100__seqs"]]
            mb_srcs = [str(s) for s in drafts_npz[f"{cid}__MultiBase100__sources"]]

            mb400_seqs: List[str] = []
            mb400_srcs: List[str] = []
            seen_400: Set[str] = set()
            for b in BASES_ORDER:
                for s in drafts_npz[f"{cid}__{b}__seqs"]:
                    ss = str(s)
                    if ss not in seen_400:
                        seen_400.add(ss)
                        mb400_seqs.append(ss)
                        mb400_srcs.append(b)

            union_seqs: List[str] = []
            s2i: Dict[str, int] = {}
            for s in mb_seqs + mb400_seqs:
                if s not in s2i:
                    s2i[s] = len(union_seqs)
                    union_seqs.append(s)

            mb100_idx_list = [s2i[s] for s in mb_seqs]
            mb400_idx_list = [s2i[s] for s in mb400_seqs]
            mb100_idx_t = torch.tensor(mb100_idx_list, dtype=torch.long, device=device)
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

            if is_smoke and not verified_tight:
                _verify_tight_forward(sota, union_toks, pemb_1, ppad, p_vlen)
                verified_tight = True

            h1, l4_1, rp1, pr1, rr_cpx1, fm4_1 = forward_prorb_fast(
                sota, union_toks, pemb_1, ppad, p_vlen, use_bf16=True, chunk_b=64
            )
            bpp_sym1, bpp1 = compute_vienna_bpp_batch_fast(union_toks, bpp_cache, thread_pool, mask_token_id=MASK_ID)
            p1_union = {
                "h_pure": h1, "pure_l4": l4_1, "attn_rp": rp1, "attn_pr": pr1,
                "attn_rr_cpx": rr_cpx1, "fm_4": fm4_1, "bpp_sym": bpp_sym1, "bpp_p": bpp1,
            }
            p1_mb100 = _slice_p1_cache(p1_union, mb100_idx_t)
            toks_mb100 = union_toks[mb100_idx_t]
            t5_cache: Dict[str, float] = {}

            # 1) Seed 11 Horizon Scaling Curve (HORIZONS_FULL: 0..20)
            gate11, res11, _ = ck_nodg[11]
            d_ep11, kap11 = compute_epistemic_pocket_distance(esmc_1, res11, k_shots=0)
            eta11 = float(res11.query_intrinsic_deficit_eta(esmc_1, bsz=1, dtype=torch.float32, device=device).mean().item())
            rho11 = float(res11.query_intrinsic_structural_rho(esmc_1, bpp_paired_opt=p1_mb100["bpp_p"]))
            rseed11 = 20266000 + t["global_idx"] * 53 + 11 * 997

            snaps_naive = run_naive_overwrite_rollout(
                toks_mb100, p1_mb100, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate11, res11, bpp_cache, thread_pool,
                seed=rseed11, kappa_epist=kap11, eta_deficit=eta11,
                rho_struct_override=rho11, horizons=HORIZONS_FULL,
            )
            snaps_micro = run_adaptive_n_rollout(
                toks_mb100, p1_mb100, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate11, res11, bpp_cache, thread_pool,
                seed=rseed11, kappa_epist=kap11, eta_deficit=eta11,
                rho_struct_override=rho11, horizons=HORIZONS_FULL,
                enable_block_escape=False, enable_early_halting=True,
            )
            # Single shared union_toks rollout sliced cleanly to MB-100 & MB-400!
            snaps_union = run_adaptive_n_rollout(
                union_toks, p1_union, sota, pemb_1, ppad, p_vlen, esmc_1,
                gate11, res11, bpp_cache, thread_pool,
                seed=rseed11, kappa_epist=kap11, eta_deficit=eta11,
                rho_struct_override=rho11, horizons=HORIZONS_FULL,
                enable_block_escape=True, enable_early_halting=True,
            )
            # Single deferred batched T5 consensus pass for all unique seqs on Seed 11
            _fill_t5_cache(
                rt_gen, aa_seq,
                list(snaps_naive.values()) + list(snaps_micro.values()) + list(snaps_union.values()),
                t5_cache, batch_size=128,
            )

            arm_specs = [
                ("Naive_Overwrite_MB100", snaps_naive, None, "afk", mb_srcs, (10, 25, 50)),
                ("Adaptive_MicroOnly_MB100_Debiased", snaps_micro, None, "debiased", mb_srcs, (10, 25, 50)),
                ("Adaptive_TwoLevel_MB100_AFK", snaps_union, mb100_idx_list, "afk", mb_srcs, (10, 25, 50)),
                ("Adaptive_TwoLevel_MB100_Debiased", snaps_union, mb100_idx_list, "debiased", mb_srcs, (10, 25, 50)),
                ("TestTimeScaled_MB400_Debiased", snaps_union, mb400_idx_list, "debiased", mb400_srcs, NESTED_KS),
            ]
            for arm_name, raw_snaps, idx_l, smode, s_srcs, ks_eval in arm_specs:
                for h_n in HORIZONS_FULL:
                    pool_d = _materialize_pool(raw_snaps[h_n], t5_cache, idx_l)
                    ev = _score_and_eval(pool_d, smode, afk, d_ep11, s_srcs, oracle_mdls, audit, device, ks_eval)
                    assert ev["n_nan"] == 0, f"NaN in {cid} {arm_name} n={h_n}"
                    row = {
                        "construct_id": cid, "role": role, "clan": clan, "len_rna": len(mb_seqs[0]),
                        "arm": arm_name, "horizon_n": int(h_n), "pool_size": len(pool_d["seqs"]),
                        "rho_struct": round(float(pool_d["rho_struct"]), 4),
                        "eta_deficit": round(eta11, 4), "d_epist": round(d_ep11, 4),
                    }
                    row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items()})
                    horizon_rows.append(row)
                    if cid == "NELFE_70nt":
                        nelfe_diag_rows.append(dict(row, seed=11))

            # Seed 11 multi-seed comparison rows (reuse exact materialized pools)
            s11_comp = [
                ("Baseline_v200_MB100_n5", snaps_naive[5], None, "afk", mb_srcs, (10, 25, 50)),
                ("Naive_Overwrite_MB100_n16", snaps_naive[16], None, "afk", mb_srcs, (10, 25, 50)),
                ("Adaptive_TwoLevel_MB100_n16", snaps_union[16], mb100_idx_list, "debiased", mb_srcs, (10, 25, 50)),
                ("TestTimeScaled_MB400_n16", snaps_union[16], mb400_idx_list, "debiased", mb400_srcs, NESTED_KS),
            ]
            for mname, rsnap, idx_l, smode, s_srcs, ks_eval in s11_comp:
                pool_d = _materialize_pool(rsnap, t5_cache, idx_l)
                ev = _score_and_eval(pool_d, smode, afk, d_ep11, s_srcs, oracle_mdls, audit, device, ks_eval)
                row = {
                    "construct_id": cid, "role": role, "clan": clan, "len_rna": len(mb_seqs[0]),
                    "method": mname, "seed": 11, "pool_size": len(pool_d["seqs"]),
                    "rho_struct": round(float(pool_d["rho_struct"]), 4), "eta_deficit": round(eta11, 4),
                }
                row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items()})
                seed_rows.append(row)

            # 2) Seeds 22, 33 paired comparison (N_max = 16)
            if not is_smoke:
                for sd in (22, 33):
                    gate_s, res_s, _ = ck_nodg[sd]
                    d_ep_s, kap_s = compute_epistemic_pocket_distance(esmc_1, res_s, k_shots=0)
                    eta_s = float(res_s.query_intrinsic_deficit_eta(esmc_1, bsz=1, dtype=torch.float32, device=device).mean().item())
                    rho_s = float(res_s.query_intrinsic_structural_rho(esmc_1, bpp_paired_opt=p1_mb100["bpp_p"]))
                    rseed = 20266000 + t["global_idx"] * 53 + sd * 997

                    sn_nv = run_naive_overwrite_rollout(
                        toks_mb100, p1_mb100, sota, pemb_1, ppad, p_vlen, esmc_1,
                        gate_s, res_s, bpp_cache, thread_pool,
                        seed=rseed, kappa_epist=kap_s, eta_deficit=eta_s,
                        rho_struct_override=rho_s, horizons=(5, 16),
                    )
                    sn_un = run_adaptive_n_rollout(
                        union_toks, p1_union, sota, pemb_1, ppad, p_vlen, esmc_1,
                        gate_s, res_s, bpp_cache, thread_pool,
                        seed=rseed, kappa_epist=kap_s, eta_deficit=eta_s,
                        rho_struct_override=rho_s, horizons=(16,),
                        enable_block_escape=True, enable_early_halting=True,
                    )
                    _fill_t5_cache(rt_gen, aa_seq, list(sn_nv.values()) + list(sn_un.values()), t5_cache, batch_size=128)
                    for mname, rsnap, idx_l, smode, s_srcs, ks_eval in [
                        ("Baseline_v200_MB100_n5", sn_nv[5], None, "afk", mb_srcs, (10, 25, 50)),
                        ("Naive_Overwrite_MB100_n16", sn_nv[16], None, "afk", mb_srcs, (10, 25, 50)),
                        ("Adaptive_TwoLevel_MB100_n16", sn_un[16], mb100_idx_list, "debiased", mb_srcs, (10, 25, 50)),
                        ("TestTimeScaled_MB400_n16", sn_un[16], mb400_idx_list, "debiased", mb400_srcs, NESTED_KS),
                    ]:
                        pool_d = _materialize_pool(rsnap, t5_cache, idx_l)
                        ev = _score_and_eval(pool_d, smode, afk, d_ep_s, s_srcs, oracle_mdls, audit, device, ks_eval)
                        assert ev["n_nan"] == 0, f"NaN in {cid} {mname} s{sd}"
                        row = {
                            "construct_id": cid, "role": role, "clan": clan, "len_rna": len(mb_seqs[0]),
                            "method": mname, "seed": sd, "pool_size": len(pool_d["seqs"]),
                            "rho_struct": round(float(pool_d["rho_struct"]), 4), "eta_deficit": round(eta_s, 4),
                        }
                        row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items()})
                        seed_rows.append(row)
                        if cid == "NELFE_70nt":
                            nelfe_diag_rows.append(dict(row, arm=mname, horizon_n=(5 if "n5" in mname else 16)))

            peak_mib = torch.cuda.max_memory_allocated(gpu_id) / (1024.0 ** 2)
            dt_t = time.perf_counter() - t_start
            b5_ch = [r["comp_hit@10"] for r in seed_rows if r["construct_id"] == cid and r["method"] == "Baseline_v200_MB100_n5"]
            a4_ch = [r["comp_hit@10"] for r in seed_rows if r["construct_id"] == cid and r["method"] == "TestTimeScaled_MB400_n16"]
            a4_nf = [r["mean_nfe_used"] for r in seed_rows if r["construct_id"] == cid and r["method"] == "TestTimeScaled_MB400_n16"]
            print(
                f"[AdaptiveN GPU {gpu_id}] ({ti+1}/{len(targets)}) {cid} [{role}, L={len(mb_seqs[0])}] "
                f"Base_n5={100*np.mean(b5_ch):.1f}% -> MB400_n16={100*np.mean(a4_ch):.1f}% "
                f"(avg_nfe={np.mean(a4_nf):.1f}, peak={peak_mib:.0f}MiB, {dt_t:.1f}s)",
                flush=True,
            )
    finally:
        if thread_pool is not None:
            thread_pool.shutdown(wait=True)

    return {
        "horizon_rows": horizon_rows,
        "seed_rows": seed_rows,
        "nelfe_diag_rows": nelfe_diag_rows,
        "peak_mib": round(torch.cuda.max_memory_allocated(gpu_id) / (1024.0 ** 2), 1),
    }


def _safe_wilcoxon(a: Sequence[float], b: Sequence[float]) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(d, 0.0):
        return 1.0
    try:
        return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def _wtl(a: Sequence[float], b: Sequence[float]) -> str:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return f"{int((d > 1e-9).sum())}/{int((np.abs(d) <= 1e-9).sum())}/{int((d < -1e-9).sum())}"


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    is_smoke = "--smoke" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cat = json.loads((PAN_DIR / "panrbp300_catalog.json").read_text(encoding="utf-8"))
    cat_by_cid = {r["construct_id"]: r for r in cat}
    aud_all = json.loads((STEP1_DIR / "all_candidate_oracles_audit.json").read_text(encoding="utf-8"))
    qual = [r for r in aud_all if r.get("qualified_with_v1_nelfe_caveat")]
    assert len(qual) == 68, f"Expected 68 targets, got {len(qual)}"

    targets = []
    t_by_cid = {}
    for gi, qa in enumerate(qual):
        cid = qa["construct_id"]
        obj = {
            "global_idx": gi,
            "construct_id": cid,
            "role": qa["role"],
            "pfam_clan": qa["pfam_clan"],
            "prot_seq": cat_by_cid[cid]["prot_seq"],
            "audit": qa,
        }
        targets.append(obj)
        t_by_cid[cid] = obj

    if is_smoke:
        sm_cids = ("PUM2_706_1059", "NELFE_70nt")
        sm_tgts = [t_by_cid[c] for c in sm_cids]
        print(f"=== Adaptive-n FAST SMOKE: {sm_cids} on GPU 0 (Seed 11, N_max=20) ===", flush=True)
        res = worker_fn((0, sm_tgts, True))
        for cid in sm_cids:
            print(f"\n--- SMOKE {cid} ---", flush=True)
            for arm in (
                "Naive_Overwrite_MB100",
                "Adaptive_MicroOnly_MB100_Debiased",
                "Adaptive_TwoLevel_MB100_Debiased",
                "TestTimeScaled_MB400_Debiased",
            ):
                pts = [r for r in res["horizon_rows"] if r["construct_id"] == cid and r["arm"] == arm]
                line = " | ".join(
                    f"n={r['horizon_n']}:ch={100*r['comp_hit@10']:.0f}%/cp={100*r['comp_pass@10']:.0f}%/nfe={r['mean_nfe_used']:.1f}/acc={r['n_accepted']}/esc={r['n_escaped']}"
                    for r in pts
                )
                print(f"  {arm:36s}: {line}", flush=True)
            if cid == "NELFE_70nt":
                mb4 = [r for r in res["horizon_rows"] if r["construct_id"] == cid and r["arm"] == "TestTimeScaled_MB400_Debiased" and r["horizon_n"] in (0, 5, 16, 20)]
                for r in mb4:
                    print(f"  NELFE diag n={r['horizon_n']}: best_dG={r.get('best_score_panel')} top10_dG={r.get('top10_mean_score')} hits100nM={r.get('hits_100nm_panel')} hitsTop10={r.get('hits_top10pct_panel')}", flush=True)
        print(f"\nSMOKE elapsed: {time.perf_counter() - t0:.1f}s | peak_mib={res['peak_mib']}", flush=True)
        return

    print(f"=== Track B Adaptive-n Full Run: 68 targets x 3 seeds on GPUs {GPUS_4} ===", flush=True)
    shards = [targets[i::len(GPUS_4)] for i in range(len(GPUS_4))]
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=len(GPUS_4), mp_context=ctx) as pool:
        outs = list(pool.map(worker_fn, [(g, sh, False) for g, sh in zip(GPUS_4, shards)]))

    horizon_rows = [r for o in outs for r in o["horizon_rows"]]
    seed_rows = [r for o in outs for r in o["seed_rows"]]
    nelfe_rows = [r for o in outs for r in o["nelfe_diag_rows"]]
    max_peak_mib = max(float(o["peak_mib"]) for o in outs)

    _write_csv(OUT_DIR / "adaptive_n_horizon_curve_seed11.csv", horizon_rows)
    _write_csv(OUT_DIR / "adaptive_n_3seed_68targets.csv", seed_rows)
    _write_csv(OUT_DIR / "adaptive_n_nelfe_diagnostics.csv", nelfe_rows)

    horizon_summary: Dict[str, List[dict]] = {}
    for arm in sorted({r["arm"] for r in horizon_rows}):
        pts = []
        for h_n in HORIZONS_FULL:
            sub = [r for r in horizon_rows if r["arm"] == arm and r["horizon_n"] == h_n]
            entry = {
                "horizon_n": int(h_n),
                "n_targets": len(sub),
                "hit10_pct": round(100.0 * float(np.mean([r["hit@10"] for r in sub])), 2),
                "comp_hit10_pct": round(100.0 * float(np.mean([r["comp_hit@10"] for r in sub])), 2),
                "pass10_pct": round(100.0 * float(np.mean([r["pass@10"] for r in sub])), 2),
                "comp_pass10_pct": round(100.0 * float(np.mean([r["comp_pass@10"] for r in sub])), 2),
                "tier_a_pass10_pct": round(100.0 * float(np.mean([r["tier_a_pass@10"] for r in sub])), 2),
                "mean_nfe_used": round(float(np.mean([r["mean_nfe_used"] for r in sub])), 2),
                "mean_pair_mismatch": round(float(np.mean([r["mean_pair_mismatch"] for r in sub])), 5),
                "mean_phi_int": round(float(np.mean([r["mean_phi_int"] for r in sub])), 4),
            }
            if "pass@96" in sub[0]:
                entry["comp_hit96_pct"] = round(100.0 * float(np.mean([r["comp_hit@96"] for r in sub])), 2)
                entry["pass96_pct"] = round(100.0 * float(np.mean([r["pass@96"] for r in sub])), 2)
            pts.append(entry)
        horizon_summary[arm] = pts

    methods = [
        "Baseline_v200_MB100_n5",
        "Naive_Overwrite_MB100_n16",
        "Adaptive_TwoLevel_MB100_n16",
        "TestTimeScaled_MB400_n16",
    ]
    roles = ["All_68", "Eval_Tier1_Seen", "Eval_Tier2A", "Eval_Tier2B_CrossAssay", "Eval_Tier3"]
    cohort_summary: Dict[str, Dict[str, dict]] = {}
    for mname in methods:
        cohort_summary[mname] = {}
        for rl in roles:
            sub = [r for r in seed_rows if r["method"] == mname and (rl == "All_68" or r["role"] == rl)]
            entry = {
                "n_rows": len(sub),
                "n_targets": len({r["construct_id"] for r in sub}),
                "hit10_pct": round(100.0 * float(np.mean([r["hit@10"] for r in sub])), 2),
                "comp_hit10_pct": round(100.0 * float(np.mean([r["comp_hit@10"] for r in sub])), 2),
                "pass10_pct": round(100.0 * float(np.mean([r["pass@10"] for r in sub])), 2),
                "comp_pass10_pct": round(100.0 * float(np.mean([r["comp_pass@10"] for r in sub])), 2),
                "tier_a_pass10_pct": round(100.0 * float(np.mean([r["tier_a_pass@10"] for r in sub])), 2),
                "mean_edit10": round(float(np.mean([r["mean_edit10"] for r in sub])), 2),
                "mean_nfe_used": round(float(np.mean([r["mean_nfe_used"] for r in sub])), 2),
                "mean_total_nfe": round(float(np.mean([r["total_nfe_used"] for r in sub])), 1),
                "mean_wall_sec": round(float(np.mean([r["wall_sec"] for r in sub])), 2),
                "share10_Base-1_pct": round(100.0 * float(np.mean([r["share10_Base-1"] for r in sub])), 2),
                "share10_Base-2_pct": round(100.0 * float(np.mean([r["share10_Base-2"] for r in sub])), 2),
                "share10_Base-3_pct": round(100.0 * float(np.mean([r["share10_Base-3"] for r in sub])), 2),
                "share10_Base-4_pct": round(100.0 * float(np.mean([r["share10_Base-4"] for r in sub])), 2),
                "comp_hit25_pct": round(100.0 * float(np.mean([r["comp_hit@25"] for r in sub])), 2),
                "pass25_pct": round(100.0 * float(np.mean([r["pass@25"] for r in sub])), 2),
                "comp_hit50_pct": round(100.0 * float(np.mean([r["comp_hit@50"] for r in sub])), 2),
                "pass50_pct": round(100.0 * float(np.mean([r["pass@50"] for r in sub])), 2),
            }
            if "comp_hit@96" in sub[0]:
                entry["comp_hit96_pct"] = round(100.0 * float(np.mean([r["comp_hit@96"] for r in sub])), 2)
                entry["pass96_pct"] = round(100.0 * float(np.mean([r["pass@96"] for r in sub])), 2)
            cohort_summary[mname][rl] = entry

    cids_sorted = sorted({r["construct_id"] for r in seed_rows})
    def _tgt_means(mname: str, field: str) -> List[float]:
        return [
            float(np.mean([r[field] for r in seed_rows if r["method"] == mname and r["construct_id"] == c]))
            for c in cids_sorted
        ]

    paired_tests = {}
    for a_m, b_m in [
        ("Adaptive_TwoLevel_MB100_n16", "Baseline_v200_MB100_n5"),
        ("Adaptive_TwoLevel_MB100_n16", "Naive_Overwrite_MB100_n16"),
        ("TestTimeScaled_MB400_n16", "Baseline_v200_MB100_n5"),
        ("TestTimeScaled_MB400_n16", "Naive_Overwrite_MB100_n16"),
        ("TestTimeScaled_MB400_n16", "Adaptive_TwoLevel_MB100_n16"),
        ("Naive_Overwrite_MB100_n16", "Baseline_v200_MB100_n5"),
    ]:
        for fld in ("comp_hit@10", "hit@10", "pass@10", "comp_pass@10"):
            va, vb = _tgt_means(a_m, fld), _tgt_means(b_m, fld)
            paired_tests[f"{a_m}__vs__{b_m}__{fld}"] = {
                "mean_a_pct": round(100.0 * float(np.mean(va)), 2),
                "mean_b_pct": round(100.0 * float(np.mean(vb)), 2),
                "delta_pp": round(100.0 * float(np.mean(np.array(va) - np.array(vb))), 2),
                "wtl": _wtl(va, vb),
                "wilcoxon_p": round(_safe_wilcoxon(va, vb), 6),
            }

    spotlight_names = [
        "NELFE_70nt", "SRSF1", "PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1",
        "ELAVL1_HuR", "RBM24_RNCMPT00184", "RBM24_RNCMPT00285", "ANKHD1_RNCMPT00002",
    ]
    spotlight = {}
    for sn in spotlight_names:
        spotlight[sn] = {}
        for mname in methods:
            sub = [r for r in seed_rows if r["construct_id"] == sn and r["method"] == mname]
            if not sub:
                continue
            d_s = {
                "hit10_pct": round(100.0 * float(np.mean([r["hit@10"] for r in sub])), 2),
                "comp_hit10_pct": round(100.0 * float(np.mean([r["comp_hit@10"] for r in sub])), 2),
                "pass10_pct": round(100.0 * float(np.mean([r["pass@10"] for r in sub])), 2),
                "comp_pass10_pct": round(100.0 * float(np.mean([r["comp_pass@10"] for r in sub])), 2),
                "mean_nfe_used": round(float(np.mean([r["mean_nfe_used"] for r in sub])), 2),
            }
            if sn == "NELFE_70nt":
                d_s["best_dg_kcal"] = round(float(np.min([r["best_score_panel"] for r in sub])), 4)
                d_s["mean_top10_dg_kcal"] = round(float(np.mean([r["top10_mean_score"] for r in sub])), 4)
                d_s["hits_100nm_sum"] = int(sum(int(r.get("hits_100nm_panel", 0)) for r in sub))
                d_s["hits_top10pct_sum"] = int(sum(int(r.get("hits_top10pct_panel", 0)) for r in sub))
            spotlight[sn][mname] = d_s

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "max_peak_vram_mib": round(max_peak_mib, 1),
        "n_targets": len(cids_sorted),
        "seeds": list(SEEDS_3),
        "horizons_seed11": list(HORIZONS_FULL),
        "nested_ks": list(NESTED_KS),
        "cohort_summary": cohort_summary,
        "paired_tests_all68": paired_tests,
        "horizon_summary_seed11": horizon_summary,
        "spotlight_targets": spotlight,
    }
    (OUT_DIR / "adaptive_n_master_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== DONE Track B Adaptive-n in {summary['elapsed_sec']}s (peak_vram={summary['max_peak_vram_mib']} MiB) ===", flush=True)
    for mname in methods:
        c = cohort_summary[mname]["All_68"]
        print(
            f"  {mname:30s} | Hit@10={c['hit10_pct']:5.2f}% CompHit@10={c['comp_hit10_pct']:5.2f}% "
            f"Pass@10={c['pass10_pct']:5.2f}% CompPass@10={c['comp_pass10_pct']:5.2f}% "
            f"NFE={c['mean_nfe_used']:4.1f} Base2={c['share10_Base-2_pct']:4.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
