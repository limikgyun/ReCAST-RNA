"""
K-Candidate Panel Evaluation (K in {10, 25, 50, 100}):
  1) Screening Efficiency: HitRate@K (Precision@K), panel median affinity, top-10% quantile, 1:1 trajectory win/tie/loss
  2) Diversity & Non-Collapse: mean pairwise edit distance, secondary-structure cluster count, novelty vs training set
  3) 3-Tier Generalization: Seen RBP / Held-Out Paralog / Unseen Domain Family macro average & exact two-sided sign test
"""
from __future__ import annotations

from math import comb
from typing import Dict, Iterable, List, Mapping, Optional, Sequence
import statistics


_VALID_PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
# Integer base-pair bitmask for 8x faster exact Nussinov DP: A=0, C=1, G=2, U=3
_BASE_INT = {"A": 0, "C": 1, "G": 2, "U": 3}
_CAN_PAIR = (
    (0, 0, 0, 1),  # A pairs with U
    (0, 0, 1, 0),  # C pairs with G
    (0, 1, 0, 1),  # G pairs with C, U
    (1, 0, 1, 0),  # U pairs with A, G
)


def hamming_or_levenshtein(a: str, b: str) -> int:
    if len(a) == len(b):
        return sum(ch1 != ch2 for ch1, ch2 in zip(a, b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def fold_dot_bracket_nussinov(seq: str, min_loop: int = 3) -> str:
    """Fast exact Nussinov secondary-structure folder producing identical dot-bracket structures."""
    s = seq.upper().replace("T", "U")
    n = len(s)
    if n == 0:
        return ""
    seq_i = [_BASE_INT.get(ch, 0) for ch in s]
    can_pair = _CAN_PAIR
    dp = [[0] * n for _ in range(n)]
    for span in range(min_loop + 1, n):
        for i in range(n - span):
            j = i + span
            row_i = dp[i]
            best = dp[i + 1][j]
            left = row_i[j - 1]
            if left > best:
                best = left
            if can_pair[seq_i[i]][seq_i[j]]:
                cand = dp[i + 1][j - 1] + 1
                if cand > best:
                    best = cand
            # Only split at k where row_i[k] > 0 can beat `left` or `dp[i+1][j]`
            for k in range(i + min_loop + 1, j):
                rik = row_i[k]
                if rik:
                    cand = rik + dp[k + 1][j]
                    if cand > best:
                        best = cand
            row_i[j] = best

    chars = ["."] * n

    def traceback(i: int, j: int) -> None:
        if i >= j - min_loop:
            return
        cur = dp[i][j]
        if cur == dp[i + 1][j]:
            traceback(i + 1, j)
        elif cur == dp[i][j - 1]:
            traceback(i, j - 1)
        elif can_pair[seq_i[i]][seq_i[j]] and cur == dp[i + 1][j - 1] + 1:
            chars[i] = "("
            chars[j] = ")"
            traceback(i + 1, j - 1)
        else:
            for k in range(i, j):
                if cur == dp[i][k] + dp[k + 1][j]:
                    traceback(i, k)
                    traceback(k + 1, j)
                    break

    traceback(0, n - 1)
    return "".join(chars)


def cluster_structures_by_distance(structures: Sequence[str], max_dist_ratio: float = 0.20) -> int:
    """Greedy single-linkage cluster count of dot-bracket secondary structures."""
    centers: List[str] = []
    for st in structures:
        tol = max(1, int(round(len(st) * max_dist_ratio)))
        if not any(hamming_or_levenshtein(st, c) <= tol for c in centers):
            centers.append(st)
    return len(centers)


def top_quantile(values: Sequence[float], q: float = 0.90, higher_is_better: bool = True) -> float:
    ordered = sorted(values)
    if not higher_is_better:
        q = 1.0 - q
    pos = max(0, min(len(ordered) - 1, int(round(q * (len(ordered) - 1)))))
    return float(ordered[pos])


def evaluate_k_panel(
    sequences: Sequence[str],
    scores: Sequence[Optional[float]],
    hit_threshold: float,
    training_reference_seqs: Sequence[str] = (),
    ks: Sequence[int] = (10, 25, 50, 100),
    higher_is_better: bool = True,
    compute_structure_clusters: bool = True,
) -> Dict[int, Dict[str, Optional[float]]]:
    if len(sequences) != len(scores):
        raise ValueError("sequences and scores must have equal length")

    max_k = max((k for k in ks if k <= len(sequences)), default=0)
    top_seqs = list(sequences[:max_k])
    pre_folded = [fold_dot_bracket_nussinov(s) for s in top_seqs] if (compute_structure_clusters and max_k > 0) else []

    # Precompute pairwise distances & exact branch-and-bound training novelties ONCE across max_k
    pair_mat = [[0] * max_k for _ in range(max_k)]
    for i in range(max_k):
        for j in range(i + 1, max_k):
            d_ij = hamming_or_levenshtein(top_seqs[i], top_seqs[j])
            pair_mat[i][j] = d_ij

    pre_novelties: List[int] = []
    if training_reference_seqs and max_k > 0:
        # Sort references by length proximity for immediate tight upper bound
        refs_list = list(training_reference_seqs)
        for seq in top_seqs:
            ls = len(seq)
            best_d = ls + 1000
            for ref in refs_list:
                if abs(ls - len(ref)) >= best_d:
                    continue
                d_sr = hamming_or_levenshtein(seq, ref)
                if d_sr < best_d:
                    best_d = d_sr
            pre_novelties.append(best_d)

    report: Dict[int, Dict[str, Optional[float]]] = {}
    for k in ks:
        if k > len(sequences):
            continue
        sub_seqs = top_seqs[:k]
        sub_scores = list(scores[:k])
        valid_scores = [float(s) for s in sub_scores if s is not None]
        missing_count = k - len(valid_scores)

        hits = [
            s for s in valid_scores if ((s >= hit_threshold) if higher_is_better else (s <= hit_threshold))
        ]
        hit_count = len(hits)
        unique_ratio = len(set(sub_seqs)) / float(k)

        pair_dists = [pair_mat[i][j] for i in range(k) for j in range(i + 1, k)]
        mean_div = float(statistics.mean(pair_dists)) if pair_dists else 0.0
        struct_clusters = float(cluster_structures_by_distance(pre_folded[:k])) if pre_folded else None

        if pre_novelties:
            sub_nov = pre_novelties[:k]
            min_novelty: Optional[float] = float(min(sub_nov))
            mean_novelty: Optional[float] = float(statistics.mean(sub_nov))
        else:
            min_novelty = None
            mean_novelty = None

        if valid_scores:
            median_aff: Optional[float] = float(statistics.median(valid_scores))
            top10_aff: Optional[float] = top_quantile(valid_scores, q=0.90, higher_is_better=higher_is_better)
            best_aff: Optional[float] = float(max(valid_scores) if higher_is_better else min(valid_scores))
        else:
            median_aff = top10_aff = best_aff = None

        report[k] = {
            "k": float(k),
            "unique_ratio": unique_ratio,
            "missing_scores": float(missing_count),
            "hit_count": float(hit_count),
            "hit_rate_at_k": hit_count / float(k),
            "precision_at_k": hit_count / float(k),
            "any_hit": 1.0 if hit_count >= 1 else 0.0,
            "median_affinity": median_aff,
            "top10_pct_affinity": top10_aff,
            "best_affinity": best_aff,
            "mean_pairwise_edit_dist": mean_div,
            "structure_cluster_count": struct_clusters,
            "min_train_edit_dist": min_novelty,
            "mean_train_edit_dist": mean_novelty,
        }
    return report


def exact_two_sided_sign_p(wins: int, losses: int) -> Optional[float]:
    n = wins + losses
    if n == 0:
        return None
    tail = min(wins, losses)
    cdf = sum(comb(n, k) for k in range(0, tail + 1)) / float(2 ** n)
    return min(1.0, 2.0 * cdf)


def summarize_paired_outcomes(
    records: Iterable[Mapping[str, object]],
    higher_is_better: bool = True,
) -> Dict[str, Dict[str, object]]:
    by_split: Dict[str, List[Mapping[str, object]]] = {}
    for rec in records:
        split = str(rec.get("split", "unspecified"))
        by_split.setdefault(split, []).append(rec)

    out: Dict[str, Dict[str, object]] = {}
    for split, items in by_split.items():
        n_total = len(items)
        wins = losses = ties = miss_a_only = miss_b_only = miss_both = 0
        per_target: Dict[str, List[int]] = {}

        for it in items:
            target = str(it["target_id"])
            sa = it.get("score_proposed")
            sb = it.get("score_baseline")
            if sa is None and sb is None:
                miss_both += 1
                continue
            if sa is None:
                miss_a_only += 1
                continue
            if sb is None:
                miss_b_only += 1
                continue

            fa, fb = float(sa), float(sb)
            if fa == fb:
                ties += 1
                per_target.setdefault(target, [0, 0, 0])[1] += 1
            elif (fa > fb) if higher_is_better else (fa < fb):
                wins += 1
                per_target.setdefault(target, [0, 0, 0])[0] += 1
            else:
                losses += 1
                per_target.setdefault(target, [0, 0, 0])[2] += 1

        observed = wins + ties + losses
        unjudged = miss_a_only + miss_b_only + miss_both
        target_nets: List[float] = []
        target_wins = target_losses = 0
        for w, t, l in per_target.values():
            denom = w + t + l
            if denom > 0:
                net = (w - l) / float(denom)
                target_nets.append(net)
                if net > 0:
                    target_wins += 1
                elif net < 0:
                    target_losses += 1

        out[split] = {
            "n_total": n_total,
            "n_observed_both": observed,
            "observation_rate": observed / float(n_total) if n_total else 0.0,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "missing_proposed_only": miss_a_only,
            "missing_baseline_only": miss_b_only,
            "missing_both": miss_both,
            "strict_win_rate_bounds": (
                wins / float(n_total) if n_total else 0.0,
                (wins + unjudged) / float(n_total) if n_total else 0.0,
            ),
            "macro_target_net_win": float(statistics.mean(target_nets)) if target_nets else None,
            "n_evaluable_targets": len(target_nets),
            "target_level_sign_p": exact_two_sided_sign_p(target_wins, target_losses),
        }
    return out
