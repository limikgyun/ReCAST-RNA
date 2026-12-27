"""
Oracle-Free Terminal Trajectory-Stability Reranking & Diversity-Regularized Top-K Panel Selection.

STRICT ORACLE ISOLATION INVARIANT:
  - Uses ZERO external affinity predictors / oracles.
  - Uses ONLY internal 0-extra-NFE round-R trajectory stability diagnostics:
      1) terminal_cauchy_d_js:  D_JS(a^(R), a^(R-1)) final-step cross-attention contraction
      2) terminal_attn_entropy: H(a^(R)) residue cross-attention Shannon entropy
      3) terminal_gate_conflict: post-commit gate conflict alarm probability
      4) terminal_adapted_conf: protein-conditioned predictive probability consistency
"""
from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np

from .eval_panel import hamming_or_levenshtein
from .nfe_controller import GenerationTrace

# Canonical 17 cellular housekeeping ncRNA seed cores (v2.3.0 exact legacy set:
# human U6 snRNA, 5S/5.8S rRNA, tRNA 5'-half) occasionally emitted by seq2seq draft generators.
_HOUSEKEEPING_NCRNA_MOTIFS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("U6_snRNA", ("GUGCUCGCUUCGGCAGCACA", "CGCUUCGGCAGCAC", "AUAUACUAAAAUUGGAACGA")),
    ("5S_rRNA", ("GUCUACGGCCAUACCACCCU", "GGCCAUACCACCCU", "UACGGCCAUACCAC")),
    ("5.8S_rRNA", ("CGACUCUUAGCGGUGGAUCA", "ACUCUUAGCGGUGG", "GCGGUGGAUCACUC")),
    (
        "tRNA_like",
        (
            "GCCCGGAUAGCUCAGUCGGU",
            "GCCCGGCUAGCUCAGUCGGU",
            "GGUUCCGUGGUGUAGUGGUU",
            "GUUUCCGUAGUGUAGUGGUU",
            "AUAGCUCAGUCGGU",
            "CUAGCUCAGUCGGU",
            "AGCUCAGUCGGUAGAGCA",
            "AGCUCAGUGGUAGA",
        ),
    ),
)

# Conserved internal eukaryotic/prokaryotic housekeeping cores (v2.3.3 upgrade):
# detects 5S/5.8S rRNA paralogs and tRNA D-loop/TpsiC-loop fragments missed by 5'-seed substrings.
_HOUSEKEEPING_NCRNA_CORE_MOTIFS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "5S_rRNA",
        (
            "CGAUCUCGUCUGAUCUCG",
            "GUCUGAUCUCGGAAGC",
            "GAAGCUAAGCAGGGU",
            "GAAGUUAAGCAGGGU",
            "CACCUGUUCCCGUGCC",
            "CCGAACACAGAAGUGAAG",
            "ACUCAGAAGUGAAG",
            "CCCAGCAGUGAAG",
            "CUCUGAAGUGAAG",
            "GAUCCCAUCAGAACUCCG",
            "CAUACCAGCACUAAA",
        ),
    ),
    (
        "5.8S_rRNA",
        (
            "CGAUGAAGAACGCAGC",
            "GAUGAAGAACGCAGC",
            "AGAACGCAGCUAGCUGC",
        ),
    ),
    (
        "tRNA_like",
        (
            "GAUCGAAACC",
            "GGAUCGAAAC",
            "UAGCUCCCUCCGCGUAGCCA",
            "GGCGCAGCGGAAGC",
            "GCCCGGAUAGCUCAG",
            "GUCCGAAUCCCCUUCC",
            "GCUAAGGUGGCUCAAUC",
        ),
    ),
)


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
    s = sequence.strip().upper().replace("T", "U")
    if not s:
        return True
    L = float(len(s))
    return max(s.count(b) / L for b in ("A", "C", "G", "U")) >= float(max_base_threshold)


def detect_housekeeping_ncrna_class(
    sequence: str,
    *,
    allow_mismatches: bool = True,
    max_mismatches: int = 2,
) -> str:
    """Return matched housekeeping ncRNA class (U6_snRNA / 5S_rRNA / 5.8S_rRNA / tRNA_like) or empty string.

    When ``allow_mismatches=True`` (v2.3.3 default), combines canonical exact seeds, conserved
    internal 5S/5.8S/tRNA core motifs, and sliding-window Hamming matching (<=1 mismatch on
    14-15 nt seeds, <=2 mismatches on >=16 nt seeds) so 1-2 nt refinement edits on memorized
    housekeeping ncRNA templates are reliably caught. Set ``allow_mismatches=False`` to
    reproduce the legacy v2.3.0 exact 17-seed screen.
    """
    s = sequence.strip().upper().replace("T", "U")
    for label, motifs in _HOUSEKEEPING_NCRNA_MOTIFS:
        if any(m in s for m in motifs):
            return label
    if not allow_mismatches:
        return ""
    for label, motifs in _HOUSEKEEPING_NCRNA_CORE_MOTIFS:
        if any(m in s for m in motifs):
            return label
    for label, motifs in _HOUSEKEEPING_NCRNA_MOTIFS:
        for motif in motifs:
            mlen = len(motif)
            if mlen < 14 or len(s) < mlen:
                continue
            allowed = min(int(max_mismatches), 2 if mlen >= 16 else 1)
            for start in range(len(s) - mlen + 1):
                sub = s[start : start + mlen]
                mm = 0
                for a, b in zip(sub, motif):
                    if a != b:
                        mm += 1
                        if mm > allowed:
                            break
                if mm <= allowed:
                    return label
    return ""


def is_housekeeping_ncrna_like(sequence: str, *, allow_mismatches: bool = True) -> bool:
    """Return True if sequence matches canonical or 1-2 nt edited housekeeping ncRNA motifs."""
    return bool(detect_housekeeping_ncrna_class(sequence, allow_mismatches=allow_mismatches))


def select_convergent_diverse_panel(
    sequences: Sequence[str],
    utility_scores: Sequence[float],
    k: int,
    min_edit_ratio: float = 0.16,
    filter_collapsed: bool = True,
    max_base_threshold: float = 0.55,
    filter_ncrna: bool = False,
) -> List[int]:
    """
    Oracle-free diversity-regularized greedy panel selector returning `k` distinct indices:
      - When `filter_collapsed=True` (default), strictly prioritizes per-candidate non-collapsed
        candidates (< `max_base_threshold`, default 55%) before any collapsed fallback.
      - When `filter_ncrna=True` (optional wet-lab deployment guard), deprioritizes memorized
        housekeeping ncRNA sequences (U6 snRNA, 5S/5.8S rRNA, tRNA) behind non-ncRNA candidates.
      - Enforces pairwise edit distance >= round(L * min_edit_ratio), relaxing only if needed.
    """
    n = len(sequences)
    if len(utility_scores) != n:
        raise ValueError("sequences and utility_scores lengths must match")
    if k <= 0 or k > n:
        raise ValueError(f"Require 1 <= k <= {n}, got k={k}")

    def _is_coll(idx: int) -> bool:
        return is_candidate_homopolymer_collapsed(sequences[idx], max_base_threshold)

    def _is_nc(idx: int) -> bool:
        return is_housekeeping_ncrna_like(sequences[idx])

    tiers: List[List[int]] = []
    if filter_collapsed and filter_ncrna:
        t0 = [i for i in range(n) if (not _is_coll(i)) and (not _is_nc(i))]
        t1 = [i for i in range(n) if (not _is_coll(i)) and _is_nc(i)]
        t2 = [i for i in range(n) if _is_coll(i)]
        tiers = [t0, t1, t2]
    elif filter_collapsed:
        t0 = [i for i in range(n) if not _is_coll(i)]
        t1 = [i for i in range(n) if _is_coll(i)]
        tiers = [t0, t1]
    elif filter_ncrna:
        t0 = [i for i in range(n) if not _is_nc(i)]
        t1 = [i for i in range(n) if _is_nc(i)]
        tiers = [t0, t1]
    else:
        tiers = [list(range(n))]

    tiers = [sorted(t, key=lambda idx: float(utility_scores[idx]), reverse=True) for t in tiers]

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
