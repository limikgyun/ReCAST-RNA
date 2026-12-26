"""
Oracle-Free Terminal Trajectory-Stability Reranking & Diversity-Regularized Top-K Panel Selection.

STRICT ORACLE ISOLATION INVARIANT:
  - Uses ZERO external affinity predictors / oracles.
  - Uses ONLY internal 0-extra-NFE round-R trajectory stability diagnostics:
      1) terminal_cauchy_d_js:  D_JS(a^(R), a^(R-1)) final-step cross-attention contraction (rewards converged
                                repairs without penalizing productive early deviations from the t=1 draft)
      2) terminal_attn_entropy: H(a^(R)) residue cross-attention Shannon entropy (interface-residue focus)
      3) terminal_gate_conflict: post-commit gate conflict alarm probability
      4) terminal_adapted_conf: protein-conditioned predictive probability consistency (0 extra backbone NFE)
"""
from __future__ import annotations

from typing import List, Sequence
import numpy as np

from .eval_panel import hamming_or_levenshtein
from .nfe_controller import GenerationTrace


def _robust_z(vals: np.ndarray) -> np.ndarray:
    med = float(np.median(vals))
    q75, q25 = float(np.percentile(vals, 75)), float(np.percentile(vals, 25))
    scale = q75 - q25
    if scale < 1e-8:
        scale = float(np.std(vals))
    if scale < 1e-8:
        return np.zeros_like(vals, dtype=np.float64)
    return (vals - med) / scale


def score_trajectory_convergence(
    trace: GenerationTrace,
    w_cauchy: float = 1.0,
    w_entropy: float = 0.85,
    w_gate: float = 0.65,
    w_adapt_conf: float = 0.0,
    w_step_contraction: float | None = None,
) -> np.ndarray:
    """
    Compute scale-invariant oracle-free terminal trajectory-stability score C_traj(x_m).
    Combines robust IQR-standardized final-step cross-attention contraction D_JS(a^(R), a^(R-1)),
    cross-attention Shannon entropy H(a^(R)), post-commit gate conflict probability g^(R),
    and optional adapted predictive consistency.
    """
    w_step = float(w_step_contraction if w_step_contraction is not None else w_cauchy)
    step_djs = (
        trace.terminal_cauchy_d_js
        if trace.terminal_cauchy_d_js is not None
        else trace.terminal_ema_d_js
    )
    ent = (
        trace.terminal_attn_entropy
        if trace.terminal_attn_entropy is not None
        else trace.terminal_pos_delta_h
    )
    g_conf = trace.terminal_gate_conflict
    a_conf = (
        trace.terminal_adapted_conf
        if trace.terminal_adapted_conf is not None
        else trace.terminal_token_conf
    )
    if step_djs is None or ent is None or g_conf is None or a_conf is None:
        raise ValueError("GenerationTrace missing terminal trajectory-stability tensors")

    c_np = step_djs.numpy().astype(np.float64)
    e_np = ent.numpy().astype(np.float64)
    g_np = g_conf.numpy().astype(np.float64)
    a_np = a_conf.numpy().astype(np.float64)

    return (
        -w_step * _robust_z(c_np)
        - w_entropy * _robust_z(e_np)
        - w_gate * _robust_z(g_np)
        + w_adapt_conf * _robust_z(a_np)
    )


def is_candidate_homopolymer_collapsed(sequence: str, max_base_threshold: float = 0.55) -> bool:
    """Return True if any single nucleotide accounts for >= max_base_threshold of sequence length."""
    s = sequence.strip().upper()
    if not s:
        return True
    L = float(len(s))
    return max(s.count(b) / L for b in ("A", "C", "G", "U")) >= float(max_base_threshold)


def select_convergent_diverse_panel(
    sequences: Sequence[str],
    utility_scores: Sequence[float],
    k: int,
    min_edit_ratio: float = 0.16,
    filter_collapsed: bool = True,
    max_base_threshold: float = 0.55,
) -> List[int]:
    """
    Oracle-free diversity-regularized greedy panel selector returning `k` distinct indices:
      - When `filter_collapsed=True` (v2.2.0 default), strictly prioritizes non-collapsed candidates
        (per-candidate max single-base fraction < `max_base_threshold`, default 55%) before any
        collapsed fallback, preventing low-entropy homopolymer pulls into Top-K subsets.
      - Ranks candidates by descending `utility_scores`.
      - Enforces pairwise edit distance >= round(L * min_edit_ratio) against already-selected sequences,
        smoothly relaxing the radius only if needed to fill all `k` slots without duplicates.
    """
    n = len(sequences)
    if len(utility_scores) != n:
        raise ValueError("sequences and utility_scores lengths must match")
    if k <= 0 or k > n:
        raise ValueError(f"Require 1 <= k <= {n}, got k={k}")

    if filter_collapsed:
        valid_order = sorted(
            [idx for idx in range(n) if not is_candidate_homopolymer_collapsed(sequences[idx], max_base_threshold)],
            key=lambda idx: float(utility_scores[idx]),
            reverse=True,
        )
        coll_order = sorted(
            [idx for idx in range(n) if is_candidate_homopolymer_collapsed(sequences[idx], max_base_threshold)],
            key=lambda idx: float(utility_scores[idx]),
            reverse=True,
        )
        tiers = (valid_order, coll_order)
    else:
        tiers = (sorted(range(n), key=lambda idx: float(utility_scores[idx]), reverse=True),)

    seq_len = len(sequences[0]) if sequences else 0
    init_min_dist = max(1, int(round(seq_len * min_edit_ratio)))

    selected: List[int] = []
    selected_set = set()
    seen_strings = set()

    for tier_order in tiers:
        for min_dist in (init_min_dist, max(1, init_min_dist // 2), 1, 0):
            for idx in tier_order:
                if idx in selected_set:
                    continue
                s = sequences[idx]
                if min_dist >= 1 and s in seen_strings:
                    continue
                if min_dist > 1 and any(hamming_or_levenshtein(s, sequences[j]) < min_dist for j in selected):
                    continue
                selected.append(idx)
                selected_set.add(idx)
                seen_strings.add(s)
                if len(selected) == k:
                    return selected
    return selected
