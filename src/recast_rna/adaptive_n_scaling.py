"""
Adaptive-n Test-Time Scaling Refinement & De-Biased Wet-Lab Portfolio Selection
for ReCAST-RNA (Track B).

STRICT ZERO-ORACLE INVARIANT:
  - This module contains ZERO references to, imports of, or calls to any external
    binding-affinity evaluator/oracle.
  - All remasking, accept/revert, block-escape, early-halting, and nested Top-K
    portfolio decisions rely exclusively on internal attention trajectories,
    frozen/adapted backbone likelihoods, thermodynamic ViennaRNA BPP features,
    and sequence composition constraints.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .afk_etd import strict_biological_comp_gate
from .eval_panel import hamming_or_levenshtein
from .structure_coupled_memory import (
    TriDirectionalStructureTrajectoryMemory,
    select_pair_linked_remask_positions,
)
from .trajectory_compression import _robust_z

MACRO_ESCAPE_STEPS: Tuple[int, ...] = (6, 12, 17)
PRE_ESCAPE_STEPS: Tuple[int, ...] = (5, 11, 16)
_TIER_ORDER: Dict[str, int] = {"A": 0, "B": 1, "C": 2}
_COMP_PENALTY: Dict[str, float] = {"A": 0.0, "B": -0.75, "C": -5.0}


def clamp_gate_lag(tau: torch.Tensor, max_lag: float = 5.0) -> torch.Tensor:
    """Clamp elapsed commit lag t - tau_i to the training support [0, max_lag]."""
    return tau.clamp(min=0.0, max=float(max_lag))


def annealed_step_budget(eff_budget: int, step_r: int) -> int:
    """Keep full micro-step budget through r=12, then smoothly anneal down to >=50% (min 2)."""
    if step_r <= 12:
        return max(2, int(eff_budget))
    scale = max(0.50, 0.92 ** (int(step_r) - 12))
    return max(2, int(round(float(eff_budget) * scale)))


def annealed_sampling_temp(step_r: int) -> float:
    """Keep 0.75 through r=12 for motif exploration, then cool smoothly to >=0.42 for settling."""
    if step_r <= 12:
        return 0.75
    return max(0.42, 0.75 * (0.93 ** (int(step_r) - 12)))


def acceptance_temperature(step_r: int) -> float:
    """Two-phase horizon-free exploration-to-settling acceptance temperature."""
    r = int(step_r)
    if r <= 12:
        return 0.35
    if r <= 18:
        return 0.12 * (0.80 ** (r - 12))
    return 0.02


def _prob_to_logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pc = p.clamp(min=eps, max=1.0 - eps)
    return torch.log(pc / (1.0 - pc))


def select_adaptive_remask_positions(
    gate_logits: torch.Tensor,
    is_unmasked: torch.Tensor,
    revision_counts: torch.Tensor,
    last_attempted_step: torch.Tensor,
    step_r: int,
    tokens: torch.Tensor,
    pair_coupling: torch.Tensor,
    pair_mismatch: torch.Tensor,
    budget_per_seq: int,
    threshold: float = 0.35,
    cooldown_steps: int = 2,
    max_revisions: int = 8,
    rev_penalty: float = 0.06,
    pair_coupling_threshold: float = 0.042,
    rho_struct: Optional[float] = None,
    interface_saliency: Optional[torch.Tensor] = None,
    token_max_prob: Optional[torch.Tensor] = None,
    enable_occlusion_unfolding: bool = True,
) -> Tuple[torch.Tensor, List[List[Tuple[int, int, float]]]]:
    """
    OOD-safe cooldown-decayed pair-linked remasking selector.
      - Enforces a cooldown gap (step_r - last_attempted_step >= cooldown_steps).
      - Replaces hard max_revisions=2 deadlock with max_revisions=8 + soft linear decay
        (-rev_penalty * revision_counts) on gate priority prior to thresholding.
      - Delegates attractive stem-mismatch co-remasking & repulsive motif-occlusion
        unfolding directly to `select_pair_linked_remask_positions`.
    """
    cooldown_ok = (int(step_r) - last_attempted_step) >= int(cooldown_steps)
    eligible = is_unmasked & cooldown_ok & (revision_counts < int(max_revisions))

    raw_probs = torch.sigmoid(gate_logits.to(torch.float32))
    decayed_probs = (raw_probs - float(rev_penalty) * revision_counts.to(raw_probs.dtype)).clamp(1e-6, 1.0 - 1e-6)
    decayed_logits = _prob_to_logit(decayed_probs)
    zeros_rev = torch.zeros_like(revision_counts)

    return select_pair_linked_remask_positions(
        gate_logits=decayed_logits,
        is_unmasked=eligible,
        revision_counts=zeros_rev,
        tokens=tokens,
        pair_coupling=pair_coupling,
        pair_mismatch=pair_mismatch,
        budget_per_seq=int(budget_per_seq),
        threshold=float(threshold),
        max_revisions=999,
        pair_coupling_threshold=pair_coupling_threshold,
        rho_struct=rho_struct,
        interface_saliency=interface_saliency,
        token_max_prob=token_max_prob,
        enable_occlusion_unfolding=enable_occlusion_unfolding,
    )


def select_block_escape_mask(
    gate_probs: torch.Tensor,
    pair_coupling: torch.Tensor,
    pair_mismatch: torch.Tensor,
    token_margin: torch.Tensor,
    is_unmasked: torch.Tensor,
    escape_candidates: Sequence[bool],
) -> Tuple[torch.Tensor, List[bool]]:
    """
    Macro-level contiguous span/helix block escape for stagnant trajectories.
    Selects a contiguous window of length W = min(16, max(5, round(0.22 * L_R)))
    centered on highest mean (gate_prob + 0.5 * pair_mismatch - 0.2 * token_margin),
    plus dominant non-local paired partners (capped at max(W, int(0.35 * L_R))).
    """
    bsz, l_r = gate_probs.shape
    mask = torch.zeros((bsz, l_r), dtype=torch.bool, device=gate_probs.device)
    triggered = [False] * bsz
    if l_r == 0:
        return mask, triggered

    w_span = min(16, max(5, int(round(0.22 * float(l_r)))))
    w_span = min(w_span, l_r)
    cap_total = max(w_span, int(0.35 * float(l_r)))

    # Dominant non-local partner per position (|i - j| >= 4)
    idx = torch.arange(l_r, device=gate_probs.device)
    nl_mask = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() >= 4
    nl_coup = pair_coupling * nl_mask.to(pair_coupling.dtype).unsqueeze(0)
    top_coup_val, top_partner = nl_coup.max(dim=-1)  # [B, L_R]

    site_score = (
        gate_probs.to(torch.float32)
        + 0.50 * pair_mismatch.to(torch.float32)
        - 0.20 * token_margin.to(torch.float32)
    )

    for b in range(bsz):
        if not bool(escape_candidates[b]):
            continue
        unm_b = is_unmasked[b]
        if int(unm_b.sum().item()) < 2:
            continue
        sc_b = site_score[b].detach().cpu().numpy()
        best_s = 0
        best_val = -1e18
        for s in range(0, l_r - w_span + 1):
            val = float(np.mean(sc_b[s : s + w_span]))
            if val > best_val:
                best_val = val
                best_s = s
        chosen: List[int] = []
        chosen_set: Set[int] = set()
        for pos in range(best_s, best_s + w_span):
            if bool(unm_b[pos].item()):
                chosen.append(pos)
                chosen_set.add(pos)

        # Add dominant non-local paired partners sorted by coupling strength
        partner_cands: List[Tuple[float, int]] = []
        for pos in list(chosen):
            j = int(top_partner[b, pos].item())
            cv = float(top_coup_val[b, pos].item())
            if cv > 0.015 and j not in chosen_set and bool(unm_b[j].item()):
                partner_cands.append((cv, j))
        partner_cands.sort(key=lambda x: x[0], reverse=True)
        for _, j in partner_cands:
            if len(chosen) >= cap_total:
                break
            if j not in chosen_set:
                chosen.append(j)
                chosen_set.add(j)

        if chosen:
            mask[b, chosen] = True
            triggered[b] = True

    return mask, triggered


def compute_internal_surrogate_fitness(
    seqs: Sequence[str],
    lp_pure: np.ndarray,
    lp_adapt: np.ndarray,
    bpp_mean: np.ndarray,
    pair_mismatch_mean: np.ndarray,
    loop_acc: np.ndarray,
    gate_conf: np.ndarray,
    reg_mult: np.ndarray,
    rho_struct: float,
    eta_eff: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Compute edit-count-invariant internal physical/attention fitness Phi_int (ZERO oracle queries):
      s_ll     = lp_adapt (uniform constant-envelope full_l4 mean log-prob at both r=0 and r>=1;
                 `lp_pure` retained strictly for signature backward-compatibility / diagnostics)
      s_struct = (bpp_mean - 0.60 * pair_mismatch_mean) if rho_struct >= 0.45 else 0.40 * loop_acc
      Phi_int  = 0.30 * s_ll + 0.45 * s_struct - 0.45 * gate_conf + 0.15 * clip(reg_mult, -2, 3) + comp_pen
    """
    del lp_pure, eta_eff  # edit-count-invariant across r=0 and r>=1
    n = len(seqs)
    s_ll = np.asarray(lp_adapt, dtype=np.float64)

    bpp_m = np.asarray(bpp_mean, dtype=np.float64)
    mm_m = np.asarray(pair_mismatch_mean, dtype=np.float64)
    la = np.asarray(loop_acc, dtype=np.float64)
    if float(rho_struct) >= 0.45:
        s_struct = bpp_m - 0.60 * mm_m
    else:
        s_struct = 0.40 * la

    gc = np.asarray(gate_conf, dtype=np.float64)
    rm = np.clip(np.asarray(reg_mult, dtype=np.float64), -2.0, 3.0)

    comp_tiers: List[str] = []
    comp_pen = np.zeros(n, dtype=np.float64)
    for i, s in enumerate(seqs):
        tr, _, _ = strict_biological_comp_gate(s)
        comp_tiers.append(tr)
        comp_pen[i] = _COMP_PENALTY[tr]

    phi_int = 0.30 * s_ll + 0.45 * s_struct - 0.45 * gc + 0.15 * rm + comp_pen
    return phi_int, s_ll, s_struct, comp_tiers


def should_accept_proposal(
    phi_curr: float,
    phi_prop: float,
    comp_tier_curr: str,
    comp_tier_prop: str,
    seq_prop: str,
    tabu_set: Set[str],
    t_acc: float,
    rng_u: float,
) -> bool:
    """Two-phase complexity-guarded exploration-to-settling decision with tabu anti-cycling."""
    if not math.isfinite(phi_prop) or seq_prop in tabu_set:
        return False
    # Hard complexity wall against Tier-B/C homopolymer or poly-G drift at ALL steps
    if _TIER_ORDER.get(comp_tier_prop, 2) > _TIER_ORDER.get(comp_tier_curr, 2):
        return False
    delta = float(phi_prop) - float(phi_curr)
    ta = float(t_acc)
    if ta >= 0.20:
        if delta >= -0.25:
            return True
        prob = math.exp(max(-60.0, delta / ta))
        return float(rng_u) < prob
    if delta >= -0.02:
        return True
    prob = math.exp(max(-60.0, delta / max(ta, 1e-4)))
    return float(rng_u) < prob


def make_memory_slice_view(
    memory: TriDirectionalStructureTrajectoryMemory,
    idx: torch.Tensor,
) -> TriDirectionalStructureTrajectoryMemory:
    """Create a sliced read/compute view over `memory` for active batch rows `idx`."""
    sub = TriDirectionalStructureTrajectoryMemory(
        ema_beta=memory.ema_beta,
        min_hairpin_sep=memory.min_hairpin_sep,
        base=memory.base,
        eps=memory.eps,
    )
    if memory._has_anchor is not None:
        sub._has_anchor = memory._has_anchor[idx].clone()
        sub._commit_step = memory._commit_step[idx].clone()
        sub._anc_rp = memory._anc_rp[idx].clone()
        sub._ema_rp = memory._ema_rp[idx].clone()
        sub._anc_pr = memory._anc_pr[idx].clone()
        sub._ema_pr = memory._ema_pr[idx].clone()
        sub._anc_rr = memory._anc_rr[idx].clone()
        sub._ema_rr = memory._ema_rr[idx].clone()
    return sub


def scatter_memory_accepted_rows(
    memory: TriDirectionalStructureTrajectoryMemory,
    sub_mem: TriDirectionalStructureTrajectoryMemory,
    act_idx: torch.Tensor,
    acc_local_mask: torch.Tensor,
) -> None:
    """Scatter ONLY accepted rows from `sub_mem` back into `memory`; rejected rows stay intact."""
    if not bool(acc_local_mask.any().item()):
        return
    if memory._has_anchor is None or sub_mem._has_anchor is None:
        return
    acc_loc = torch.nonzero(acc_local_mask, as_tuple=False).squeeze(-1)
    acc_glb = act_idx[acc_loc]
    memory._has_anchor[acc_glb] = sub_mem._has_anchor[acc_loc]
    memory._commit_step[acc_glb] = sub_mem._commit_step[acc_loc]
    memory._anc_rp[acc_glb] = sub_mem._anc_rp[acc_loc]
    memory._ema_rp[acc_glb] = sub_mem._ema_rp[acc_loc]
    memory._anc_pr[acc_glb] = sub_mem._anc_pr[acc_loc]
    memory._ema_pr[acc_glb] = sub_mem._ema_pr[acc_loc]
    memory._anc_rr[acc_glb] = sub_mem._anc_rr[acc_loc]
    memory._ema_rr[acc_glb] = sub_mem._ema_rr[acc_loc]


def select_debiased_wetlab_portfolio(
    seqs: Sequence[str],
    s_ll: np.ndarray,
    reg_mult: np.ndarray,
    t5_cons: np.ndarray,
    cauchy_djs: np.ndarray,
    gate_conf: np.ndarray,
    s_struct: np.ndarray,
    struct_bins: Sequence[int],
    source_groups: Sequence[str],
    d_epist: float,
    k_max: int = 96,
    min_edit_ratio: float = 0.18,
    lambda_struct: float = 0.22,
    lambda_src: float = 0.20,
    filter_ncrna: bool = False,
) -> Tuple[List[int], np.ndarray]:
    """
    De-biased cross-generator evidence scoring & greedy submodular nested wet-lab portfolio.
      - Fixes global RNAtranslator consensus suppression of non-autoregressive bases (Base-2)
        via z_t5_debiased = 0.65 * z_t5_within_source + 0.35 * z_t5_pool (plus submodular lambda_struct=0.22, lambda_src=0.20).
      - Produces a single strictly nested ordering S_10 subset S_25 subset S_50 subset S_96.
    """
    n = len(seqs)
    if n == 0:
        return [], np.zeros(0, dtype=np.float64)
    k_eff = min(int(k_max), n)
    seq_len = len(seqs[0])

    t5_arr = np.asarray(t5_cons, dtype=np.float64)
    z_t5_pool = np.clip(_robust_z(t5_arr), -3.5, 3.5)
    z_t5_within = z_t5_pool.copy()
    src_list = list(source_groups)
    unique_srcs = sorted(set(src_list))
    for sg in unique_srcs:
        idxs = [i for i, x in enumerate(src_list) if x == sg]
        if len(idxs) >= 5:
            z_t5_within[idxs] = np.clip(_robust_z(t5_arr[idxs]), -3.5, 3.5)
    z_t5_debiased = 0.65 * z_t5_within + 0.35 * z_t5_pool

    z_sll = np.clip(_robust_z(np.asarray(s_ll, dtype=np.float64)), -3.5, 3.5)
    z_reg = np.clip(_robust_z(np.asarray(reg_mult, dtype=np.float64)), -3.5, 3.5)
    z_cau = np.clip(-_robust_z(np.asarray(cauchy_djs, dtype=np.float64)), -3.5, 3.5)
    z_gcf = np.clip(-_robust_z(np.asarray(gate_conf, dtype=np.float64)), -3.5, 3.5)
    z_str = np.clip(_robust_z(np.asarray(s_struct, dtype=np.float64)), -3.5, 3.5)

    score_ev = (
        0.34 * z_t5_debiased
        + 0.22 * z_sll
        + 0.18 * z_reg
        + 0.14 * (0.50 * z_cau + 0.50 * z_gcf)
        + 0.12 * z_str
    )
    epist_shift = 0.55 * max(0.0, float(d_epist) - 0.25)
    logits = np.clip(0.85 * score_ev - epist_shift, -20.0, 20.0)
    u_ev = 1.0 / (1.0 + np.exp(-logits))

    from .trajectory_compression import is_housekeeping_ncrna_like

    comp_tier = [_TIER_ORDER[strict_biological_comp_gate(s)[0]] for s in seqs]
    ncrna_flags = [bool(filter_ncrna and is_housekeeping_ncrna_like(s)) for s in seqs]
    init_dist = max(1, int(round(seq_len * float(min_edit_ratio))))
    base_phases = [
        (0, init_dist),
        (1, init_dist),
        (1, max(1, init_dist // 2)),
        (2, max(1, init_dist // 2)),
        (2, 1),
        (2, 0),
    ]
    # Explicit priority tier barrier: when filter_ncrna=True, fill all non-ncRNA slots first
    # before falling back to housekeeping ncRNA candidates only if pool size requires it.
    phases = (
        [(mt, md, False) for (mt, md) in base_phases] + [(mt, md, True) for (mt, md) in base_phases]
        if filter_ncrna
        else [(mt, md, True) for (mt, md) in base_phases]
    )

    selected: List[int] = []
    selected_set: Set[int] = set()
    seen_strs: Set[str] = set()
    bin_mass = [0.0, 0.0, 0.0, 0.0]
    src_mass: Dict[str, float] = {}

    for max_tier, min_d, allow_ncrna in phases:
        while len(selected) < k_eff:
            best_i = -1
            best_gain = -1e18
            for i in range(n):
                if i in selected_set or comp_tier[i] > max_tier or (ncrna_flags[i] and not allow_ncrna):
                    continue
                s = seqs[i]
                if min_d >= 1 and s in seen_strs:
                    continue
                if min_d > 1 and any(hamming_or_levenshtein(s, seqs[j]) < min_d for j in selected):
                    continue
                ui = float(u_ev[i])
                b_i = int(struct_bins[i]) % 4
                sg = src_list[i]
                sm_cur = src_mass.get(sg, 0.0)
                gain = (
                    ui
                    + float(lambda_struct) * (math.log1p(bin_mass[b_i] + ui) - math.log1p(bin_mass[b_i]))
                    + float(lambda_src) * (math.log1p(sm_cur + ui) - math.log1p(sm_cur))
                )
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            if best_i < 0:
                break
            selected.append(best_i)
            selected_set.add(best_i)
            seen_strs.add(seqs[best_i])
            ub = float(u_ev[best_i])
            bin_mass[int(struct_bins[best_i]) % 4] += ub
            sg_b = src_list[best_i]
            src_mass[sg_b] = src_mass.get(sg_b, 0.0) + ub
        if len(selected) >= k_eff:
            break

    return selected, u_ev
