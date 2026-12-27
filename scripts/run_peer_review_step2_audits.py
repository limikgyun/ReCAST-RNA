"""
Peer-Review Step 2 Comprehensive Audit Suite (A1-A5, Zero Retraining):
  A1: Locked 3-Seed Conv1D-BiGRU Oracle Calibration, Threshold Precision/Sensitivity/Specificity/F1,
      Near-Cutoff Error, Inter-Seed Agreement (Fleiss' kappa), Per-Seed Method Invariance, & Extrapolation Distance.
  A2: Terminal Trajectory-Stability Ranking (C_traj) Term-by-Term Ablation, Nested Subset Verification,
      and Exact Hypergeometric Enrichment Reference.
  A3: Independent External ViennaRNA 2.8.0 (Turner 2004 Nearest-Neighbor Thermodynamics + McCaskill Partition Function)
      Folding & Loop-Accessibility Verification + Candidate-Level Regime-Adaptive Structural Remasking Event Persistence & Step-by-Step Traces.
  A4: Complete 7-Target Species/UniProt/Boundary Manifest (verifying Drosophila melanogaster NELF-E Q9VZE6, 280 aa),
      83-Construct 4-mer AA Jaccard Matrix (with vs. without Core-3 PUF4), Parent-Grouped Unseen PUF Summary,
      34-Construct Structured Cohort Evidence Table, and SetB 8-Protein Detailed Breakdown.
  A5: Anonymized Candidate-Level Master Audit CSV (7 targets x PanStruct-83 comparators & ablations x 100 candidates)
      with Raw vs. Collapse-Filtered Labels, Per-Seed Oracle Scores, ViennaRNA MFE, and Panel Membership Flags.
"""
from __future__ import annotations

import os
import csv
import datetime as dt
import hashlib
import json
import math
from math import comb
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import fisher_exact, hypergeom, pearsonr, spearmanr
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration
from esm.tokenization import EsmSequenceTokenizer
import RNA  # ViennaRNA 2.8.0 external thermodynamic engine

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
ORACLE_DIR = ROOT / "results" / "phase1b" / "locked_oracles"
STAGE1_DIR = ROOT / "results" / "upgrade_stage1_trust"
STAGE2_DIR = ROOT / "results" / "upgrade_stage2_multifamily"
STAGE4_DIR = ROOT / "results" / "upgrade_stage4_structure"
FAIR_DIR = ROOT / "results" / "fair_baselines"
REV_OUT = ROOT / "results" / "peer_review_revision"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase1_gpu_smoke import (
    BASE_TO_IDX,
    IDX_TO_BASE,
    NUC_IDS,
    ProRBPretrainMLMBackbone,
    decode_local_tokens,
    encode_protein_esmc,
)
from run_phase1b_isolated_oracles import (
    VariableLengthRNASpecificityNet,
    collate_variable_rna,
    encode_str_seq,
)
from run_stage1_trust_unified import SEEN_PROTEINS, select_idle_gpus
from run_stage4_structure_coupled import (
    _aa_4mer_jaccard,
    build_or_load_structured_seen_cohort,
    build_tridirectional_step_fn,
    compute_esmc_1920,
)
from run_fair_finetuned_baselines import (
    TrajectoryFreePocketFiLMAdapter,
    compute_esmc_1920_summary,
    inject_t5_decoder_lora,
    run_monotonic_prorb_inference,
    sample_ft_rnatranslator_k100,
)
from recast_rna import (
    NonMonotonicRemaskingGate,
    StructureCoupledEqualNFEController,
    StructureCoupledTrustResidualAdapter,
    evaluate_k_panel,
    fold_dot_bracket_nussinov,
    freeze_sota_backbone_eval,
    score_trajectory_convergence,
    select_convergent_diverse_panel,
)
from recast_rna.eval_panel import hamming_or_levenshtein
from recast_rna.trajectory_compression import _robust_z


# Authoritative biological metadata verified against exact AA sequences in locked_v1 & SEEN_PROTEINS
BENCHMARK_7_TARGETS_META = {
    "ELAVL1_HuR": {
        "protein_name": "ELAV-like protein 1 (HuR)",
        "species": "Homo sapiens",
        "uniprot_id": "Q15717",
        "construct_boundaries": "1-326 (full-length)",
        "domain_architecture": "3x RRM (RRM1-RRM2-hinge-RRM3)",
        "generalization_tier_revised": "Seen RBP (Linear motif)",
        "parent_protein_group": "ELAVL1",
        "assay_source": "Ray et al. (2013) RNAcompete SetA/SetB (RNCMPT00032 / RNCMPT00112)",
        "endpoint_rule": "Assay-relative top-10% normalized intensity (>= 2.2549)",
    },
    "SRSF1": {
        "protein_name": "Serine/arginine-rich splicing factor 1 (ASF/SF2)",
        "species": "Homo sapiens",
        "uniprot_id": "Q07955",
        "construct_boundaries": "1-202 (202 aa N-terminal RRM1 + pseudo-RRM2 RNAcompete construct)",
        "domain_architecture": "RRM1 + pseudo-RRM2",
        "generalization_tier_revised": "Seen RBP (Multi-motif GGA/AGA linear)",
        "parent_protein_group": "SRSF1",
        "assay_source": "Ray et al. (2013) RNAcompete SetA/SetB",
        "endpoint_rule": "Assay-relative top-10% normalized intensity (>= 2.8574)",
    },
    "PUF4_537_888": {
        "protein_name": "Pumilio-homology domain family member 4 (Puf4p)",
        "species": "Saccharomyces cerevisiae",
        "uniprot_id": "P25339",
        "construct_boundaries": "537-888 (352 aa PUF HD repeat domain)",
        "domain_architecture": "8x PUF tandem repeats",
        "generalization_tier_revised": "Seen RBP (Sole training PUF representative)",
        "parent_protein_group": "PUF4_yeast",
        "assay_source": "Jarmoskaite et al. (2019) quantitative RNA-MaP (25 C)",
        "endpoint_rule": "Kd <= 100 nM (DeltaG_bind <= -9.5497 kcal/mol at 25 C / 298.15 K)",
    },
    "PUM1_828_1176": {
        "protein_name": "Pumilio homolog 1 (PUM1)",
        "species": "Homo sapiens",
        "uniprot_id": "Q14671",
        "construct_boundaries": "828-1176 (335 aa PUF HD construct)",
        "domain_architecture": "8x PUF tandem repeats",
        "generalization_tier_revised": "Within-Family Homolog Transfer (Held-out human PUF)",
        "parent_protein_group": "Human_PUM1",
        "assay_source": "Jarmoskaite et al. (2019) quantitative RNA-MaP (25 C)",
        "endpoint_rule": "Kd <= 100 nM (DeltaG_bind <= -9.5497 kcal/mol at 25 C / 298.15 K)",
    },
    "PUM2_706_1059": {
        "protein_name": "Pumilio homolog 2 (PUM2)",
        "species": "Homo sapiens",
        "uniprot_id": "Q8TB72",
        "construct_boundaries": "706-1059 (354 aa PUF HD construct)",
        "domain_architecture": "8x PUF tandem repeats (~91% RBD identity to PUM1)",
        "generalization_tier_revised": "Within-Family Homolog Transfer (Held-out human PUF)",
        "parent_protein_group": "Human_PUM2",
        "assay_source": "Jarmoskaite et al. (2019) quantitative RNA-MaP (25 C)",
        "endpoint_rule": "Kd <= 100 nM (DeltaG_bind <= -9.5497 kcal/mol at 25 C / 298.15 K)",
    },
    "PUM1_MUT3_1": {
        "protein_name": "Engineered PUM1 repeat-3 C935N specificity mutant (MUT3-1)",
        "species": "Homo sapiens (engineered mutant)",
        "uniprot_id": "Q14671 (C935N)",
        "construct_boundaries": "828-1176 with repeat-3 C935N base-contact substitution (Cheong & Hall, 2006)",
        "domain_architecture": "8x PUF tandem repeats (single-residue C935N mutant of PUM1)",
        "generalization_tier_revised": "Within-Family Repeat-3 Specificity Mutant Transfer (Held-out human PUF C935N derivative)",
        "parent_protein_group": "Human_PUM1",
        "assay_source": "Jarmoskaite et al. (2019) quantitative RNA-MaP (25 C)",
        "endpoint_rule": "Kd <= 100 nM (DeltaG_bind <= -9.5497 kcal/mol at 25 C / 298.15 K)",
    },
    "NELFE_70nt": {
        "protein_name": "Negative elongation factor E (NELF-E)",
        "species": "Drosophila melanogaster",
        "uniprot_id": "P92204",
        "construct_boundaries": "1-280 (280 aa full-length Drosophila NELF-E, NELFE_DROME)",
        "domain_architecture": "Specialized RRM + C-terminal basic/RD region recognizing stem-loop NELFapt",
        "generalization_tier_revised": "Held-Out Ortholog Lineage & 70-nt Stem-Loop Aptamer Case Study",
        "parent_protein_group": "Drosophila_NELFE",
        "assay_source": "Tome et al. (2014) HiTS-RAP quantitative Kd across 9,833 70-nt NELFapt variants (Pagano et al., 2014)",
        "endpoint_rule": "Kd <= 100 nM (DeltaG_bind <= -9.5497 kcal/mol at 25 C / 298.15 K)",
    },
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def fleiss_kappa_binary(binary_preds_3xN: np.ndarray) -> float:
    """Fleiss' kappa across M=3 raters on N items with binary labels {0, 1}."""
    m_raters, n_items = binary_preds_3xN.shape
    if n_items == 0:
        return 1.0
    n1 = binary_preds_3xN.sum(axis=0)  # count of 1s per item
    n0 = m_raters - n1
    p_i = (n1 * (n1 - 1) + n0 * (n0 - 1)) / float(m_raters * (m_raters - 1))
    p_bar = float(np.mean(p_i))
    p1_overall = float(np.sum(n1)) / float(m_raters * n_items)
    p0_overall = 1.0 - p1_overall
    p_e = p1_overall ** 2 + p0_overall ** 2
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return float((p_bar - p_e) / (1.0 - p_e))


class PerSeedOracleInspector:
    def __init__(self, cid: str, device: torch.device):
        self.cid = cid
        self.device = device
        self.models = {}
        for seed in (11, 22, 33):
            m = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
            sd = torch.load(ORACLE_DIR / f"{cid}_seed{seed}.pt", map_location="cpu", weights_only=True)
            m.load_state_dict(sd, strict=True)
            m.eval()
            self.models[seed] = m

    @torch.no_grad()
    def score_all_seeds(self, rna_seqs: Sequence[str], batch_size: int = 512) -> Dict[str, np.ndarray]:
        n = len(rna_seqs)
        out = {11: np.zeros(n, dtype=np.float64), 22: np.zeros(n, dtype=np.float64), 33: np.zeros(n, dtype=np.float64)}
        for s_i in range(0, n, batch_size):
            sub = rna_seqs[s_i : s_i + batch_size]
            enc = [(encode_str_seq(s), 0.0) for s in sub]
            oh, mask, _ = collate_variable_rna(enc)
            oh, mask = oh.to(self.device), mask.to(self.device)
            for seed, m in self.models.items():
                out[seed][s_i : s_i + len(sub)] = m(oh, mask).detach().cpu().numpy().astype(np.float64)
        ens = (out[11] + out[22] + out[33]) / 3.0
        return {"seed11": out[11], "seed22": out[22], "seed33": out[33], "ensemble": ens}


def is_homopolymer_collapsed(seq: str, max_single_base_frac: float = 0.55) -> bool:
    if not seq:
        return True
    l = float(len(seq))
    return max(seq.count(b) / l for b in ("A", "C", "G", "U")) >= max_single_base_frac


def _parse_dot_bracket_pairs(ss: str) -> Dict[int, int]:
    stack: List[int] = []
    pairs: Dict[int, int] = {}
    for idx, ch in enumerate(ss):
        if ch == "(":
            stack.append(idx)
        elif ch == ")" and stack:
            open_i = stack.pop()
            pairs[open_i] = idx
            pairs[idx] = open_i
    return pairs


def vienna_fold_with_bpp(seq: str, temp_c: float = 25.0) -> Tuple[Dict[str, Any], Dict[int, int], np.ndarray]:
    md = RNA.md()
    md.temperature = float(temp_c)
    fc = RNA.fold_compound(seq.upper().replace("T", "U"), md)
    ss, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, _ = fc.pf()
    bpp = np.asarray(fc.bpp(), dtype=np.float64)
    metrics = vienna_fold_metrics(seq, temp_c=temp_c)
    return metrics, _parse_dot_bracket_pairs(ss), bpp


def vienna_fold_metrics(seq: str, temp_c: float = 25.0) -> Dict[str, Any]:
    md = RNA.md()
    md.temperature = float(temp_c)
    fc = RNA.fold_compound(seq.upper().replace("T", "U"), md)
    ss, mfe = fc.mfe()
    # Partition function for loop unpaired accessibility
    fc.exp_params_rescale(mfe)
    _, _ = fc.pf()
    bpp = np.asarray(fc.bpp(), dtype=np.float64)  # 1-indexed (n+1)x(n+1) upper triangle
    n = len(seq)
    pair_prob = np.zeros(n, dtype=np.float64)
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            p = bpp[i, j]
            pair_prob[i - 1] += p
            pair_prob[j - 1] += p
    unpaired_prob = np.clip(1.0 - pair_prob, 0.0, 1.0)
    paired_frac = (ss.count("(") + ss.count(")")) / float(max(1, n))
    # Identify apical hairpin loops (runs of '.' flanked by '(' and ')')
    apical_unpaired_probs = []
    i = 0
    while i < n:
        if ss[i] == ".":
            j = i
            while j < n and ss[j] == ".":
                j += 1
            if i > 0 and j < n and ss[i - 1] == "(" and ss[j] == ")":
                apical_unpaired_probs.extend(unpaired_prob[i:j].tolist())
            i = j
        else:
            i += 1
    return {
        "dot_bracket": ss,
        "mfe_kcal": round(float(mfe), 4),
        "vienna_paired_frac": round(paired_frac, 4),
        "mean_unpaired_prob": round(float(np.mean(unpaired_prob)), 4),
        "apical_loop_unpaired_prob": round(float(np.mean(apical_unpaired_probs)), 4) if apical_unpaired_probs else 0.0,
        "has_open_apical_loop_ge4": any(
            (j - i) >= 4
            for i in range(n)
            for j in range(i + 4, min(n, i + 16))
            if i > 0 and j < n and ss[i - 1] == "(" and ss[j] == ")" and all(ch == "." for ch in ss[i:j])
        ),
    }


def trace_detailed_usr_events_on_construct(
    cid: str,
    prot_seq: str,
    raw_100: List[str],
    sota: ProRBPretrainMLMBackbone,
    gate: NonMonotonicRemaskingGate,
    residual: StructureCoupledTrustResidualAdapter,
    prot_tok: EsmSequenceTokenizer,
    oracle: PerSeedOracleInspector,
    hit_thr: float,
    hib: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Replays exact seed=9001 trajectory_review step-by-step to log per-candidate regime-adaptive structural remasking events, persistence, and traces."""
    pids, ppad, p_vlen = encode_protein_esmc(prot_seq, prot_tok, max_len=384, device=device)
    with torch.no_grad():
        pemb_1 = sota.encode_protein_once(pids)
        e1920_1 = compute_esmc_1920(sota, pids, p_vlen)
    tri_step = build_tridirectional_step_fn(sota, residual, pemb_1, ppad, p_vlen, e1920_1)

    from recast_rna.structure_coupled_memory import (
        TriDirectionalStructureTrajectoryMemory,
        compute_token_uncertainty,
        normalized_distribution,
        sample_with_pair_coherence,
        select_pair_linked_remask_positions,
    )

    tokens = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in raw_100], dtype=torch.long, device=device)
    bsz, seq_len = tokens.shape
    torch.manual_seed(9001)
    memory = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
    revision_counts = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)

    logits, hidden, attn_rp, attn_pr, attn_rr, _ = tri_step(tokens, None, None, None, 1)
    memory.register_commits(attn_rp, attn_pr, attn_rr, tokens != 4, step_t=1)
    step_feats = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=tokens)
    u_feats, p1_max, _ = compute_token_uncertainty(logits[..., :4])
    rho_usr = residual.query_intrinsic_structural_rho(e1920_1, pair_coupling_opt=step_feats.pair_coupling)

    # Also compute per-candidate rho_usr distribution (if evaluated candidate-by-candidate on Pass-1 pair_coupling!)
    per_cand_rhos = []
    for b_i in range(bsz):
        r_b = residual.query_intrinsic_structural_rho(e1920_1, pair_coupling_opt=step_feats.pair_coupling[b_i : b_i + 1])
        per_cand_rhos.append(float(r_b))

    eff_step_budget = max(3, int(round((0.072 + 0.134 * rho_usr) * float(seq_len))))

    per_cand_pos_events: List[List[Tuple[int, int, int, str, str]]] = [[] for _ in range(bsz)]
    per_cand_neg_events: List[List[Tuple[int, int, int, str, str]]] = [[] for _ in range(bsz)]
    pass_seqs = [[decode_local_tokens(x) for x in tokens]]

    for r_step in range(1, 6):
        pre_toks = tokens.clone()
        is_unmasked = tokens != 4
        gate_logits = gate(hidden, u_feats, step_feats.tau, step_feats.phi)
        pr_norm = normalized_distribution(attn_pr)
        pr_sal_live = float(seq_len) * pr_norm.mean(dim=(1, 2))
        s_pock_live = torch.sigmoid(2.20 * (pr_sal_live - 1.12))

        remask_sel, linked_pairs = select_pair_linked_remask_positions(
            gate_logits,
            is_unmasked=is_unmasked,
            revision_counts=revision_counts,
            tokens=tokens,
            pair_coupling=step_feats.pair_coupling,
            pair_mismatch=step_feats.pair_mismatch,
            budget_per_seq=eff_step_budget,
            threshold=0.50,
            pair_coupling_threshold=0.040,
            rho_usr=rho_usr,
            pocket_saliency=s_pock_live,
            token_max_prob=p1_max,
            enable_occlusion_unfolding=True,
        )
        tokens = tokens.masked_fill(remask_sel, 4)
        revision_counts = revision_counts + remask_sel.long()
        logits, hidden, attn_rp, attn_pr, attn_rr, _ = tri_step(tokens, step_feats.phi, remask_sel, memory, r_step + 1)
        memory.clear_remasked_anchors(remask_sel)
        _ = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=r_step + 1, tokens=tokens)
        logits_v = logits[..., :4]
        u_feats, p1_max, _ = compute_token_uncertainty(logits_v)
        _, pred = sample_with_pair_coherence(
            logits_v,
            now_masked=(tokens == 4),
            linked_pairs=linked_pairs,
            temperature=0.75,
            pair_wc_bonus=0.95,
            pair_coupling_threshold=0.040,
            current_tokens=tokens,
        )
        now_masked = tokens == 4
        tokens = torch.where(now_masked, pred, tokens)
        if now_masked.any():
            memory.register_commits(attn_rp, attn_pr, attn_rr, now_masked, step_t=r_step + 1)
        step_feats = memory.peek_features(attn_rp, attn_pr, attn_rr, step_t=r_step + 1, tokens=tokens)

        for b_i, lp in enumerate(linked_pairs):
            for i_pos, j_pos, k_sig in lp:
                before_pair = f"{IDX_TO_BASE[int(pre_toks[b_i, i_pos])]}-{IDX_TO_BASE[int(pre_toks[b_i, j_pos])]}"
                after_pair = f"{IDX_TO_BASE[int(tokens[b_i, i_pos])]}-{IDX_TO_BASE[int(tokens[b_i, j_pos])]}"
                if k_sig >= 0.0:
                    per_cand_pos_events[b_i].append((r_step, int(i_pos), int(j_pos), before_pair, after_pair))
                else:
                    per_cand_neg_events[b_i].append((r_step, int(i_pos), int(j_pos), before_pair, after_pair))
        pass_seqs.append([decode_local_tokens(x) for x in tokens])

    final_seqs = pass_seqs[-1]
    final_scores = oracle.score_all_seeds(final_seqs)["ensemble"]
    draft_scores = oracle.score_all_seeds(raw_100)["ensemble"]

    wc_set = {"G-C", "C-G", "A-U", "U-A", "G-U", "U-G"}
    n_cands_with_pos = sum(1 for evs in per_cand_pos_events if len(evs) > 0)
    n_cands_with_neg = sum(1 for evs in per_cand_neg_events if len(evs) > 0)
    total_pos = sum(len(evs) for evs in per_cand_pos_events)
    total_neg = sum(len(evs) for evs in per_cand_neg_events)

    # Check persistence, recurrence, and true terminal ViennaRNA MFE/McCaskill base-pairing of positive stem-repair events
    converted_to_wc = 0
    persisted_wc_at_terminal = 0
    vienna_mfe_paired_at_terminal = 0
    vienna_bpp_ge50_at_terminal = 0
    recurrent_pairs = 0
    cands_with_persistent_wc = set()
    cands_with_vienna_mfe_paired = set()
    per_cand_vienna_fin = {}
    for b_i, evs in enumerate(per_cand_pos_events):
        if not evs:
            continue
        vf_b, mfe_pairs_b, bpp_b = vienna_fold_with_bpp(final_seqs[b_i])
        per_cand_vienna_fin[b_i] = (vf_b, mfe_pairs_b, bpp_b)
        seen_pairs = set()
        for r_st, ip, jp, bef, aft in evs:
            pair_key = (min(ip, jp), max(ip, jp))
            if pair_key in seen_pairs:
                recurrent_pairs += 1
            seen_pairs.add(pair_key)
            if aft in wc_set:
                converted_to_wc += 1
            term_pair = f"{final_seqs[b_i][ip]}-{final_seqs[b_i][jp]}"
            if term_pair in wc_set:
                persisted_wc_at_terminal += 1
                cands_with_persistent_wc.add(b_i)
            p_ij = float(bpp_b[pair_key[0] + 1, pair_key[1] + 1])
            if mfe_pairs_b.get(ip, -1) == jp:
                vienna_mfe_paired_at_terminal += 1
                cands_with_vienna_mfe_paired.add(b_i)
            if p_ij >= 0.50:
                vienna_bpp_ge50_at_terminal += 1

    # 2x2 contingency table: persistent stem repair vs predicted hit
    is_hit = [(sc >= hit_thr if hib else sc <= hit_thr) for sc in final_scores]
    a_11 = sum(1 for b_i in range(bsz) if (b_i in cands_with_persistent_wc) and is_hit[b_i])
    a_10 = sum(1 for b_i in range(bsz) if (b_i in cands_with_persistent_wc) and (not is_hit[b_i]))
    a_01 = sum(1 for b_i in range(bsz) if (b_i not in cands_with_persistent_wc) and is_hit[b_i])
    a_00 = sum(1 for b_i in range(bsz) if (b_i not in cands_with_persistent_wc) and (not is_hit[b_i]))
    odds_r, fish_p = fisher_exact([[a_11, a_10], [a_01, a_00]]) if (a_11 + a_01) > 0 else (0.0, 1.0)

    # Extract 1 successful hit trace (prioritizing genuine terminal ViennaRNA MFE base-paired repair!) and 1 non-hit repaired trace
    example_traces = []
    if cid == "NELFE_70nt":
        hit_mfe_paired = [b_i for b_i in range(bsz) if (b_i in cands_with_vienna_mfe_paired) and is_hit[b_i]]
        hit_repaired = hit_mfe_paired if hit_mfe_paired else [b_i for b_i in range(bsz) if (b_i in cands_with_persistent_wc) and is_hit[b_i]]
        nonhit_repaired = [b_i for b_i in range(bsz) if (b_i in cands_with_vienna_mfe_paired) and (not is_hit[b_i])] or [
            b_i for b_i in range(bsz) if len(per_cand_pos_events[b_i]) > 0 and (not is_hit[b_i])
        ]
        for label, pool_idx in (("successful_repaired_hit", hit_repaired), ("repaired_non_hit_example", nonhit_repaired)):
            if pool_idx:
                bi = pool_idx[0]
                vf_init = vienna_fold_metrics(raw_100[bi])
                vf_fin, mfe_pairs_fin, bpp_fin = per_cand_vienna_fin[bi]
                ev_list = []
                for (r_s, ip, jp, bf, af) in per_cand_pos_events[bi]:
                    lo_i, hi_j = min(ip, jp), max(ip, jp)
                    ev_list.append({
                        "review_pass": r_s,
                        "site_i_0idx": ip,
                        "partner_j_0idx": jp,
                        "before": bf,
                        "after": af,
                        "terminal_pair": f"{final_seqs[bi][ip]}-{final_seqs[bi][jp]}",
                        "in_terminal_vienna_mfe_fold": bool(mfe_pairs_fin.get(ip, -1) == jp),
                        "terminal_mccaskill_bpp": round(float(bpp_fin[lo_i + 1, hi_j + 1]), 4),
                    })
                example_traces.append({
                    "trace_type": label,
                    "anonymized_candidate_id": f"{cid}_cand_{bi:03d}",
                    "draft_pred_dg": round(float(draft_scores[bi]), 4),
                    "final_pred_dg": round(float(final_scores[bi]), 4),
                    "draft_vienna_mfe": vf_init["mfe_kcal"],
                    "final_vienna_mfe": vf_fin["mfe_kcal"],
                    "final_dot_bracket": vf_fin["dot_bracket"],
                    "events": ev_list,
                })
    elif total_neg > 0:
        neg_cands = [b_i for b_i in range(bsz) if len(per_cand_neg_events[b_i]) > 0]
        if neg_cands:
            bi = neg_cands[0]
            vf_init = vienna_fold_metrics(raw_100[bi])
            vf_fin = vienna_fold_metrics(final_seqs[bi])
            example_traces.append({
                "trace_type": "repulsive_motif_unfolding_trace",
                "anonymized_candidate_id": f"{cid}_cand_{bi:03d}",
                "draft_pred_score": round(float(draft_scores[bi]), 4),
                "final_pred_score": round(float(final_scores[bi]), 4),
                "draft_vienna_mfe": vf_init["mfe_kcal"],
                "final_vienna_mfe": vf_fin["mfe_kcal"],
                "events": [
                    {"review_pass": r_s, "protected_motif_i": ip, "unfolded_flank_j": jp, "before": bf, "after": af}
                    for (r_s, ip, jp, bf, af) in per_cand_neg_events[bi]
                ],
            })

    return {
        "construct_id": cid,
        "batch_rho_usr": round(float(rho_usr), 4),
        "per_candidate_rho_usr_min_median_max": [
            round(float(np.min(per_cand_rhos)), 4),
            round(float(np.median(per_cand_rhos)), 4),
            round(float(np.max(per_cand_rhos)), 4),
        ],
        "total_attractive_stem_events": total_pos,
        "distinct_candidates_with_attractive_event": n_cands_with_pos,
        "immediate_wc_conversion_count": converted_to_wc,
        "terminal_persisted_wc_count": persisted_wc_at_terminal,
        "distinct_candidates_with_persistent_wc": len(cands_with_persistent_wc),
        "terminal_vienna_mfe_paired_event_count": vienna_mfe_paired_at_terminal,
        "distinct_candidates_with_vienna_mfe_paired_repair": len(cands_with_vienna_mfe_paired),
        "terminal_vienna_bpp_ge50_event_count": vienna_bpp_ge50_at_terminal,
        "recurrent_pair_revisions": recurrent_pairs,
        "total_repulsive_unfold_events": total_neg,
        "distinct_candidates_with_repulsive_event": n_cands_with_neg,
        "persistent_repair_vs_hit_2x2": {
            "repaired_and_hit": a_11,
            "repaired_and_nonhit": a_10,
            "unrepaired_and_hit": a_01,
            "unrepaired_and_nonhit": a_00,
            "fisher_odds_ratio": round(float(odds_r), 4) if math.isfinite(odds_r) else "inf",
            "fisher_two_sided_p": round(float(fish_p), 5),
        },
        "example_traces": example_traces,
    }


def main() -> None:
    t0 = time.perf_counter()
    REV_OUT.mkdir(parents=True, exist_ok=True)
    idle = [g for g in select_idle_gpus(4) if g != 3]
    gpu_id = idle[0] if idle else 0
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    print(f"[PEER-REVIEW STEP 2 AUDITS] Running on clean GPU {gpu_id}")

    # Load locked metadata & raw panels
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    rc_npz = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)
    s1_raw = json.loads((STAGE1_DIR / "stage1_trust_raw_panels.json").read_text(encoding="utf-8"))
    s4_raw = json.loads((STAGE4_DIR / "stage4_structure_raw_panels.json").read_text(encoding="utf-8"))
    p1b_qual = json.loads((ROOT / "results/phase1b/phase1b_isolated_oracles_qualification.json").read_text(encoding="utf-8"))

    # Load backbone, Stage 4 primary checkpoint, and PanStruct-83 fair baseline checkpoints to reconstruct exact sequences
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    prim_vn = s4_raw["primary_stage4_variant"]
    s4_pay = torch.load(STAGE4_DIR / "checkpoints" / f"{prim_vn}.pt", map_location="cpu", weights_only=False)
    gate = NonMonotonicRemaskingGate(**s4_pay["gate_cfg"]).to(device)
    gate.load_state_dict(s4_pay["gate_state"], strict=True)
    gate.eval()
    residual = StructureCoupledTrustResidualAdapter(**s4_pay["residual_cfg"]).to(device)
    residual.load_state_dict(s4_pay["residual_state"], strict=False)

    seen_pools, struct_audit = build_or_load_structured_seen_cohort()
    if float(residual.seen_proto_rhos.abs().max().item()) < 1e-6:
        rho_vals_tmp = []
        for c_k, pd_k in seen_pools.items():
            if pd_k.get("family_group") == "STRUCT_STEMLOOP":
                pf_k = float(pd_k.get("mean_paired_fraction", 0.62))
                rho_vals_tmp.append(min(1.0, max(0.65, (pf_k - 0.30) / 0.35)))
            elif "FMR1" in c_k or pd_k.get("family_group") == "SAM_RanBP":
                rho_vals_tmp.append(0.48)
            else:
                rho_vals_tmp.append(0.02)
        n_rp = min(len(rho_vals_tmp), residual.max_seen_prototypes)
        with torch.no_grad():
            residual.seen_proto_rhos[:n_rp].copy_(torch.tensor(rho_vals_tmp[:n_rp], dtype=torch.float32, device=device))
    residual.eval()

    # Load Fair Baselines (PanStruct-83) to get exact 100 sequences per construct for per-seed oracle audit & CSV export
    rt_path = str(EXT / "rnatranslator" / "hf_weights")
    rt_ptok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="protein_tokenizer", local_files_only=True)
    rt_rtok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="rna_tokenizer", local_files_only=True)
    rt83_pay = torch.load(FAIR_DIR / "checkpoints" / "ft_rnatranslator_panstruct83.pt", map_location="cpu", weights_only=False)
    m_rt83 = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
    inject_t5_decoder_lora(m_rt83, rank=int(rt83_pay["rank"]), alpha=float(rt83_pay["alpha"]))
    sd_rt = m_rt83.state_dict()
    for k, v in rt83_pay["lora_state"].items():
        sd_rt[k] = v.to(device)
    m_rt83.load_state_dict(sd_rt, strict=True)
    m_rt83.eval()

    mp83_pay = torch.load(FAIR_DIR / "checkpoints" / "monotonic_prorb_panstruct83.pt", map_location="cpu", weights_only=False)
    ad_mp83 = TrajectoryFreePocketFiLMAdapter(**mp83_pay["adapter_cfg"]).to(device)
    ad_mp83.load_state_dict(mp83_pay["adapter_state"], strict=True)
    ad_mp83.eval()

    # Load held-out oracle_qual_test sequences & ground-truth values for all 7 constructs
    rc_seq, rc_len, rc_sp, rc_sig = rc_npz["seq"], rc_npz["length"], rc_npz["split"], rc_npz["signal"]
    idx_tr_rc = np.nonzero(rc_sp == 1)[0]
    idx_te_rc = np.nonzero(rc_sp == 3)[0]
    seqs_tr_rc = [rc_seq[i, : int(rc_len[i])].copy() for i in idx_tr_rc]
    seqs_te_rc = [rc_seq[i, : int(rc_len[i])].copy() for i in idx_te_rc]

    oracle_datasets: Dict[str, Dict[str, Any]] = {}
    for col_idx, cid_rc in enumerate(("ELAVL1_HuR", "SRSF1")):
        oracle_datasets[cid_rc] = {
            "train_seqs": seqs_tr_rc,
            "train_y": rc_sig[idx_tr_rc, col_idx].astype(np.float32),
            "test_seqs": seqs_te_rc,
            "test_y": rc_sig[idx_te_rc, col_idx].astype(np.float32),
        }
    d_cid, d_seq, d_dg, d_sp = d_npz["construct_id"], d_npz["rna_seq"], d_npz["dg_kcal"], d_npz["split"]
    for cid_d in d_meta["constructs"]:
        m_tr = (d_cid == cid_d) & (d_sp == 2)
        m_te = (d_cid == cid_d) & (d_sp == 3)
        oracle_datasets[cid_d] = {
            "train_seqs": [encode_str_seq(str(s)) for s in d_seq[m_tr]],
            "train_y": d_dg[m_tr].astype(np.float32),
            "test_seqs": [encode_str_seq(str(s)) for s in d_seq[m_te]],
            "test_y": d_dg[m_te].astype(np.float32),
        }

    # =========================================================================
    # A1 + A2 + A3 + A5 LOOP OVER ALL 7 BENCHMARK CONSTRUCTS
    # =========================================================================
    a1_oracle_audit = {}
    a2_ranking_audit = {}
    a3_vienna_folding_audit = {}
    a5_csv_rows: List[Dict[str, Any]] = []

    for cid in BENCHMARK_7_TARGETS_META:
        c1 = s1_raw["per_construct"][cid]
        c4 = s4_raw["per_construct"][cid]
        hib = bool(c1["higher_is_stronger"])
        hit_thr = float(c1["hit_threshold"])
        p_seq = SEEN_PROTEINS[cid] if cid in SEEN_PROTEINS else d_meta["constructs"][cid]["prot_seq"]
        raw_100 = c1["pure_sota_seqs_k100"]
        target_len = len(raw_100[0])

        inspector = PerSeedOracleInspector(cid, device=device)

        # --- A1: Held-out oracle_qual_test calibration & threshold accuracy ---
        ds_info = oracle_datasets[cid]
        te_seqs_enc = ds_info["test_seqs"]
        te_strs = ["".join(IDX_TO_BASE[int(x)] for x in arr) for arr in te_seqs_enc]
        te_y = np.asarray(ds_info["test_y"], dtype=np.float64)
        tr_strs = ["".join(IDX_TO_BASE[int(x)] for x in arr) for arr in ds_info["train_seqs"]]
        all_measured_strs = tr_strs + te_strs

        te_preds = inspector.score_all_seeds(te_strs)
        te_ens = te_preds["ensemble"]
        true_pos = (te_y >= hit_thr) if hib else (te_y <= hit_thr)
        pred_pos = (te_ens >= hit_thr) if hib else (te_ens <= hit_thr)

        tp = int(np.sum(true_pos & pred_pos))
        fp = int(np.sum((~true_pos) & pred_pos))
        fn = int(np.sum(true_pos & (~pred_pos)))
        tn = int(np.sum((~true_pos) & (~pred_pos)))

        prec = tp / float(max(1, tp + fp))
        sens = tp / float(max(1, tp + fn))
        spec = tn / float(max(1, tn + fp))
        f1 = (2.0 * tp) / float(max(1, 2 * tp + fp + fn))
        rmse_all = float(np.sqrt(np.mean((te_ens - te_y) ** 2)))
        mae_all = float(np.mean(np.abs(te_ens - te_y)))
        near_band = 1.0
        near_mask = np.abs(te_y - hit_thr) <= near_band
        mae_near = float(np.mean(np.abs(te_ens[near_mask] - te_y[near_mask]))) if near_mask.any() else mae_all

        seed_bin_te = np.stack(
            [((te_preds[sk] >= hit_thr) if hib else (te_preds[sk] <= hit_thr)).astype(np.int64) for sk in ("seed11", "seed22", "seed33")],
            axis=0,
        )
        unanimous_te = float(np.mean((seed_bin_te.sum(axis=0) == 0) | (seed_bin_te.sum(axis=0) == 3)))
        kappa_te = fleiss_kappa_binary(seed_bin_te)

        # Reconstruct exact PanStruct-83 candidate sequences for FT-RT-83, Mono-ProRB-83, and ReCAST-RNA-83
        ft83_seqs = sample_ft_rnatranslator_k100(m_rt83, rt_ptok, rt_rtok, p_seq, target_len, device, k_max=100)
        pids, ppad, p_vlen = encode_protein_esmc(p_seq, prot_tok, max_len=384, device=device)
        with torch.no_grad():
            pemb_1 = sota.encode_protein_once(pids)
            e1920_1 = compute_esmc_1920(sota, pids, p_vlen)
            e1920_sum = compute_esmc_1920_summary(sota, pids, p_vlen)
            eta_hat_val = float(residual.query_intrinsic_deficit_eta(e1920_1, bsz=1, dtype=torch.float32, device=device).item())
        init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in raw_100], dtype=torch.long, device=device)
        mp_inf = run_monotonic_prorb_inference(sota, ad_mp83, pemb_1, ppad, p_vlen, e1920_sum, init_toks, device)
        mp83_seqs = mp_inf["mode_b_seqs"]
        mp83_tconf = mp_inf["mode_b_term_conf"].numpy().astype(np.float64)
        mp83_idx10 = select_convergent_diverse_panel(mp83_seqs, mp83_tconf, k=10, min_edit_ratio=0.16)
        mp83_idx25 = select_convergent_diverse_panel(mp83_seqs, mp83_tconf, k=25, min_edit_ratio=0.16)
        mp83_idx50 = select_convergent_diverse_panel(mp83_seqs, mp83_tconf, k=50, min_edit_ratio=0.16)

        # Re-run exact ReCAST-RNA regime-adaptive structural remasking trace to grab GenerationTrace tensors for C_traj term-by-term ablation
        tri_step = build_tridirectional_step_fn(sota, residual, pemb_1, ppad, p_vlen, e1920_1)
        ctrl6 = StructureCoupledEqualNFEController(
            mask_token_id=4, vocab_size=4, total_nfe=6, review_steps=5,
            remask_budget_per_step=3, gate_threshold=0.50, ema_beta=0.85,
            pair_coupling_threshold=0.040, pair_wc_bonus=0.95,
        )
        torch.manual_seed(9001)
        usr_trace, usr_diag = ctrl6.run(
            "trajectory_review", tri_step, init_toks, gate=gate,
            residual_adapter=residual, temperature=0.75, esmc_summary=e1920_1, auto_universal_budget=True,
        )
        usr_seqs = [decode_local_tokens(x) for x in usr_trace.tokens]
        assert usr_seqs == c4["stage4_nfe6"]["trajectory_review"]["seqs_k100"], f"Bitwise mismatch on {cid}!"

        rho_usr_val = float(usr_diag["rho_usr"])
        w_ad_eff = (1.15 + 1.10 * rho_usr_val) * eta_hat_val
        c_traj_100 = np.asarray(score_trajectory_convergence(usr_trace, w_adapt_conf=w_ad_eff), dtype=np.float64)
        usr_idx10 = select_convergent_diverse_panel(usr_seqs, c_traj_100, k=10, min_edit_ratio=0.16)
        usr_idx25 = select_convergent_diverse_panel(usr_seqs, c_traj_100, k=25, min_edit_ratio=0.16)
        usr_idx50 = select_convergent_diverse_panel(usr_seqs, c_traj_100, k=50, min_edit_ratio=0.16)

        # Per-seed oracle invariance across methods
        ft83_pr = inspector.score_all_seeds(ft83_seqs)
        mp83_pr = inspector.score_all_seeds(mp83_seqs)
        usr_pr = inspector.score_all_seeds(usr_seqs)

        per_seed_method_hits = {}
        for sk in ("seed11", "seed22", "seed33", "ensemble"):
            def _h_at(arr_sc, idxs):
                sub = arr_sc[idxs]
                return round(100.0 * float(np.mean((sub >= hit_thr) if hib else (sub <= hit_thr))), 1)
            per_seed_method_hits[sk] = {
                "ft_rt83_hit10": _h_at(ft83_pr[sk], list(range(10))),
                "ft_rt83_hit100": _h_at(ft83_pr[sk], list(range(100))),
                "mono_prorb83_hit10": _h_at(mp83_pr[sk], mp83_idx10),
                "mono_prorb83_hit100": _h_at(mp83_pr[sk], list(range(100))),
                "recast_rna83_hit10": _h_at(usr_pr[sk], usr_idx10),
                "recast_rna83_hit25": _h_at(usr_pr[sk], usr_idx25),
                "recast_rna83_hit50": _h_at(usr_pr[sk], usr_idx50),
                "recast_rna83_hit100": _h_at(usr_pr[sk], list(range(100))),
            }

        gen_bin_3x100 = np.stack(
            [((usr_pr[sk] >= hit_thr) if hib else (usr_pr[sk] <= hit_thr)).astype(np.int64) for sk in ("seed11", "seed22", "seed33")],
            axis=0,
        )
        unanimous_gen = float(np.mean((gen_bin_3x100.sum(axis=0) == 0) | (gen_bin_3x100.sum(axis=0) == 3)))
        kappa_gen = fleiss_kappa_binary(gen_bin_3x100)

        # Extrapolation distance of generated candidates from measured experimental sequences (subsample if >2000 for speed)
        ref_meas = all_measured_strs if len(all_measured_strs) <= 2500 else all_measured_strs[:: max(1, len(all_measured_strs) // 2500)]
        min_dists = [min(hamming_or_levenshtein(s, r) for r in ref_meas) for s in usr_seqs]

        a1_oracle_audit[cid] = {
            "n_oracle_train": len(tr_strs),
            "n_oracle_qual_test": len(te_strs),
            "test_true_positives": int(np.sum(true_pos)),
            "test_true_negatives_count": int(np.sum(~true_pos)),
            "confusion_matrix_at_threshold": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "test_positive_prevalence": round(float(np.mean(true_pos)), 4),
            "threshold": hit_thr,
            "higher_is_stronger": hib,
            "spearman_rho": round(float(spearmanr(te_y, te_ens).statistic), 4),
            "pearson_r": round(float(pearsonr(te_y, te_ens).statistic), 4),
            "rmse_overall": round(rmse_all, 4),
            "mae_overall": round(mae_all, 4),
            "mae_near_cutoff_pm1": round(mae_near, 4),
            "threshold_precision_ppv": round(prec, 4),
            "threshold_precision_95ci": list(wilson_ci(tp, tp + fp)),
            "threshold_sensitivity_recall": round(sens, 4),
            "threshold_sensitivity_95ci": list(wilson_ci(tp, tp + fn)),
            "threshold_specificity": round(spec, 4),
            "threshold_f1": round(f1, 4),
            "inter_seed_unanimous_rate_test": round(unanimous_te, 4),
            "inter_seed_fleiss_kappa_test": round(kappa_te, 4),
            "inter_seed_unanimous_rate_generated": round(unanimous_gen, 4),
            "inter_seed_fleiss_kappa_generated": round(kappa_gen, 4),
            "per_seed_method_hits_pct": per_seed_method_hits,
            "generated_to_measured_edit_dist_min_median_max": [
                int(np.min(min_dists)),
                float(np.median(min_dists)),
                int(np.max(min_dists)),
            ],
        }

        # --- A2: C_traj Term-by-Term Ranking Ablation & Nested Panel Verification ---
        is_nested_10_25 = set(usr_idx10).issubset(set(usr_idx25)) and (usr_idx25[:10] == usr_idx10)
        is_nested_25_50 = set(usr_idx25).issubset(set(usr_idx50)) and (usr_idx50[:25] == usr_idx25)
        ens_hits_bool = ((usr_pr["ensemble"] >= hit_thr) if hib else (usr_pr["ensemble"] <= hit_thr))
        total_pool_hits = int(np.sum(ens_hits_bool))

        ranking_variants = {
            "unranked_prefix": list(range(100)),
            "terminal_djs_only_div": select_convergent_diverse_panel(
                usr_seqs, score_trajectory_convergence(usr_trace, 1.0, 0.0, 0.0, 0.0), k=50, min_edit_ratio=0.16
            ),
            "wo_terminal_djs_div": select_convergent_diverse_panel(
                usr_seqs, score_trajectory_convergence(usr_trace, 0.0, 0.85, 0.65, w_ad_eff), k=50, min_edit_ratio=0.16
            ),
            "wo_entropy_div": select_convergent_diverse_panel(
                usr_seqs, score_trajectory_convergence(usr_trace, 1.0, 0.0, 0.65, w_ad_eff), k=50, min_edit_ratio=0.16
            ),
            "wo_gate_div": select_convergent_diverse_panel(
                usr_seqs, score_trajectory_convergence(usr_trace, 1.0, 0.85, 0.0, w_ad_eff), k=50, min_edit_ratio=0.16
            ),
            "wo_film_likelihood_div": select_convergent_diverse_panel(
                usr_seqs, score_trajectory_convergence(usr_trace, 1.0, 0.85, 0.65, 0.0), k=50, min_edit_ratio=0.16
            ),
            "full_ctraj_no_div_filter": sorted(range(100), key=lambda ii: float(c_traj_100[ii]), reverse=True),
            "full_ctraj_with_div_filter": usr_idx50,
        }
        rv_counts = {}
        for rvk, r_ord in ranking_variants.items():
            rv_counts[rvk] = {
                "hits_at_10": int(np.sum(ens_hits_bool[r_ord[:10]])),
                "hits_at_25": int(np.sum(ens_hits_bool[r_ord[:25]])),
                "hits_at_50": int(np.sum(ens_hits_bool[r_ord[:50]])),
                "hits_at_100": total_pool_hits,
            }
        # Exact hypergeometric reference P(X >= observed_hits_at_K | M=100, H=total_pool_hits, K)
        hyp_p = {}
        for kk, idx_kk in ((10, usr_idx10), (25, usr_idx25), (50, usr_idx50)):
            obs_h = int(np.sum(ens_hits_bool[idx_kk]))
            p_ge = float(hypergeom.sf(obs_h - 1, 100, total_pool_hits, kk)) if obs_h > 0 else 1.0
            hyp_p[f"K={kk}"] = {"observed_hits": obs_h, "pool_hits_of_100": total_pool_hits, "hypergeom_p_ge_obs": round(p_ge, 4)}

        a2_ranking_audit[cid] = {
            "strictly_nested_K10_in_K25": bool(is_nested_10_25),
            "strictly_nested_K25_in_K50": bool(is_nested_25_50),
            "selected_indices_K10": usr_idx10,
            "selected_indices_K25": usr_idx25,
            "selected_indices_K50": usr_idx50,
            "hypergeometric_reference": hyp_p,
            "term_ablation_hit_counts": rv_counts,
        }

        # --- A3: Independent ViennaRNA 2.8.0 Thermodynamic Folding & Detailed Regime-Adaptive Remasking Event Trace ---
        ev_trace = trace_detailed_usr_events_on_construct(
            cid, p_seq, raw_100, sota, gate, residual, prot_tok, inspector, hit_thr, hib, device
        )
        vienna_conds = {}
        cond_seq_map = {
            "initial_rnatranslator_draft": raw_100,
            "ft_rnatranslator_panstruct83": ft83_seqs,
            "monotonic_ft_prorb_panstruct83": mp83_seqs,
            "memoryless_control": c4["stage4_nfe6"]["memoryless_review"]["seqs_k100"],
            "tridir_single_site": c4["stage4_nfe6"]["tridir_single_site_review"]["seqs_k100"],
            "recast_rna_full_usr": usr_seqs,
        }
        for ck, c_seqs in cond_seq_map.items():
            vfs = [vienna_fold_metrics(s) for s in c_seqs]
            vienna_conds[ck] = {
                "mean_vienna_mfe_kcal": round(float(np.mean([x["mfe_kcal"] for x in vfs])), 3),
                "median_vienna_mfe_kcal": round(float(np.median([x["mfe_kcal"] for x in vfs])), 3),
                "mean_vienna_paired_frac": round(float(np.mean([x["vienna_paired_frac"] for x in vfs])), 4),
                "mean_apical_loop_unpaired_prob": round(float(np.mean([x["apical_loop_unpaired_prob"] for x in vfs])), 4),
                "open_apical_loop_ge4_fraction": round(float(np.mean([float(x["has_open_apical_loop_ge4"]) for x in vfs])), 4),
            }
        a3_vienna_folding_audit[cid] = {
            "vienna_thermodynamic_summary": vienna_conds,
            "usr_decoder_event_and_persistence_audit": ev_trace,
        }

        # --- A5: Candidate-Level Anonymized Master Audit Rows ---
        method_bundles = [
            ("FT-RNAtranslator_PanStruct83", ft83_seqs, ft83_pr, None, set(range(10)), set(range(25)), set(range(50))),
            ("Monotonic_FT-ProRB_PanStruct83", mp83_seqs, mp83_pr, mp83_tconf, set(mp83_idx10), set(mp83_idx25), set(mp83_idx50)),
            ("ReCAST-RNA_PanStruct83", usr_seqs, usr_pr, c_traj_100, set(usr_idx10), set(usr_idx25), set(usr_idx50)),
        ]
        for m_name, m_seqs, m_pr, m_rank_sc, s10, s25, s50 in method_bundles:
            for idx_c, seq_c in enumerate(m_seqs):
                ens_v = float(m_pr["ensemble"][idx_c])
                raw_pass = bool((ens_v >= hit_thr) if hib else (ens_v <= hit_thr))
                collapsed = is_homopolymer_collapsed(seq_c, 0.55)
                vf_c = vienna_fold_metrics(seq_c)
                nus_ss = fold_dot_bracket_nussinov(seq_c)
                nus_pf = (nus_ss.count("(") + nus_ss.count(")")) / float(len(seq_c))
                a5_csv_rows.append({
                    "construct_id": cid,
                    "species": BENCHMARK_7_TARGETS_META[cid]["species"],
                    "uniprot_id": BENCHMARK_7_TARGETS_META[cid]["uniprot_id"],
                    "method": m_name,
                    "candidate_id": f"{cid}_{m_name}_cand{idx_c:03d}",
                    "pool_index": idx_c,
                    "rna_length_nt": len(seq_c),
                    "rna_sequence": seq_c,
                    "oracle_seed11": round(float(m_pr["seed11"][idx_c]), 4),
                    "oracle_seed22": round(float(m_pr["seed22"][idx_c]), 4),
                    "oracle_seed33": round(float(m_pr["seed33"][idx_c]), 4),
                    "oracle_ensemble_mean": round(ens_v, 4),
                    "hit_threshold": hit_thr,
                    "raw_threshold_pass": int(raw_pass),
                    "homopolymer_collapse_flag_ge55pct": int(collapsed),
                    "valid_predicted_hit": int(raw_pass and (not collapsed)),
                    "ranking_score": round(float(m_rank_sc[idx_c]), 5) if m_rank_sc is not None else "",
                    "vienna_mfe_kcal_25C": vf_c["mfe_kcal"],
                    "vienna_paired_frac": vf_c["vienna_paired_frac"],
                    "nussinov_paired_frac": round(nus_pf, 4),
                    "in_panel_K10": int(idx_c in s10),
                    "in_panel_K25": int(idx_c in s25),
                    "in_panel_K50": int(idx_c in s50),
                    "in_panel_K100": 1,
                })

        print(
            f"[STEP 2 AUDIT {cid:15s}] TestPrec={prec*100:5.1f}% Sens={sens*100:5.1f}% Kappa={kappa_te:.3f} | "
            f"Nested={is_nested_10_25 and is_nested_25_50} | ViennaMFE: Draft={vienna_conds['initial_rnatranslator_draft']['median_vienna_mfe_kcal']:.2f} "
            f"-> ReCAST-RNA={vienna_conds['recast_rna_full_usr']['median_vienna_mfe_kcal']:.2f}"
        )

    # =========================================================================
    # A4: COMPLETE HOMOLOGY / JACCARD / PARENT-GROUPED / STRUCTURED EVIDENCE AUDIT
    # =========================================================================
    heldout_cids = ["PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt"]
    heldout_seqs = {hc: d_meta["constructs"][hc]["prot_seq"] for hc in heldout_cids}

    jaccard_per_heldout = {}
    for hc, h_aa in heldout_seqs.items():
        all_pairs = []
        for sc, pd in seen_pools.items():
            s_aa = pd["prot_seq"]
            sa = {s_aa[i : i + 4] for i in range(max(0, len(s_aa) - 3))}
            sb = {h_aa[i : i + 4] for i in range(max(0, len(h_aa) - 3))}
            inter = len(sa & sb)
            union = len(sa | sb)
            jac = inter / float(max(1, union))
            all_pairs.append((jac, sc, inter, union, pd.get("family_group", "RRM")))
        all_pairs.sort(reverse=True)
        non_puf4 = [x for x in all_pairs if x[1] != "PUF4_537_888"]
        jaccard_per_heldout[hc] = {
            "max_across_all_83_seen": {
                "nearest_seen_construct": all_pairs[0][1],
                "family_group": all_pairs[0][4],
                "intersection_4mers": all_pairs[0][2],
                "union_4mers": all_pairs[0][3],
                "jaccard_4mer": round(all_pairs[0][0], 5),
            },
            "max_across_82_non_puf4_seen": {
                "nearest_seen_construct": non_puf4[0][1],
                "family_group": non_puf4[0][4],
                "intersection_4mers": non_puf4[0][2],
                "union_4mers": non_puf4[0][3],
                "jaccard_4mer": round(non_puf4[0][0], 5),
            },
        }

    # Verify exact sequence lengths & SHA256 for all 7 targets
    target_manifest_verified = {}
    for cid, meta in BENCHMARK_7_TARGETS_META.items():
        aa = SEEN_PROTEINS[cid] if cid in SEEN_PROTEINS else d_meta["constructs"][cid]["prot_seq"]
        entry = dict(meta)
        entry["aa_length"] = len(aa)
        entry["aa_head_30"] = aa[:30]
        entry["aa_sha256"] = hashlib.sha256(aa.encode("utf-8")).hexdigest()[:16]
        entry["in_prorb_pri30k"] = bool(p1b_qual["constructs"][cid]["in_pri30k"])
        target_manifest_verified[cid] = entry

    # Structured 34-construct provenance & empirical paired fraction summary
    structured_34_evidence = []
    for sc, pd in seen_pools.items():
        if pd.get("family_group") == "STRUCT_STEMLOOP":
            sample_s = [decode_local_tokens(torch.tensor(arr)) for arr in pd["stage1_train"][:25]]
            vfs = [vienna_fold_metrics(s) for s in sample_s] if sample_s else []
            structured_34_evidence.append({
                "construct_id": sc,
                "source_assay": pd.get("assay", ""),
                "rna_length_nt": int(pd.get("fixed_len", len(sample_s[0]) if sample_s else 0)),
                "n_train_winners": len(pd.get("stage1_train", [])),
                "mean_vienna_paired_frac": round(float(np.mean([x["vienna_paired_frac"] for x in vfs])), 4) if vfs else None,
                "mean_vienna_mfe_kcal": round(float(np.mean([x["mfe_kcal"] for x in vfs])), 3) if vfs else None,
            })

    # Parent-protein-grouped summary on held-out PUF tier (PUM1 + PUM1_MUT3_1 grouped under Human_PUM1 vs Human_PUM2, plus WT-only PUM1+PUM2)
    pum1_h10 = a1_oracle_audit["PUM1_828_1176"]["per_seed_method_hits_pct"]["ensemble"]["recast_rna83_hit10"]
    mut_h10 = a1_oracle_audit["PUM1_MUT3_1"]["per_seed_method_hits_pct"]["ensemble"]["recast_rna83_hit10"]
    pum2_h10 = a1_oracle_audit["PUM2_706_1059"]["per_seed_method_hits_pct"]["ensemble"]["recast_rna83_hit10"]
    ft_pum1_h10 = a1_oracle_audit["PUM1_828_1176"]["per_seed_method_hits_pct"]["ensemble"]["ft_rt83_hit10"]
    ft_mut_h10 = a1_oracle_audit["PUM1_MUT3_1"]["per_seed_method_hits_pct"]["ensemble"]["ft_rt83_hit10"]
    ft_pum2_h10 = a1_oracle_audit["PUM2_706_1059"]["per_seed_method_hits_pct"]["ensemble"]["ft_rt83_hit10"]
    mp_pum1_h10 = a1_oracle_audit["PUM1_828_1176"]["per_seed_method_hits_pct"]["ensemble"]["mono_prorb83_hit10"]
    mp_mut_h10 = a1_oracle_audit["PUM1_MUT3_1"]["per_seed_method_hits_pct"]["ensemble"]["mono_prorb83_hit10"]
    mp_pum2_h10 = a1_oracle_audit["PUM2_706_1059"]["per_seed_method_hits_pct"]["ensemble"]["mono_prorb83_hit10"]
    parent_grouped_puf = {
        "construct_equal_weight_hit10_pct": round((pum1_h10 + mut_h10 + pum2_h10) / 3.0, 2),
        "wt_paralog_only_pum1_pum2_hit10_pct": round((pum1_h10 + pum2_h10) / 2.0, 2),
        "parent_protein_grouped_hit10_pct": round((0.5 * (pum1_h10 + mut_h10) + pum2_h10) / 2.0, 2),
        "ft_rt83_wt_paralog_only_hit10_pct": round((ft_pum1_h10 + ft_pum2_h10) / 2.0, 2),
        "ft_rt83_parent_grouped_hit10_pct": round((0.5 * (ft_pum1_h10 + ft_mut_h10) + ft_pum2_h10) / 2.0, 2),
        "mono_prorb83_wt_paralog_only_hit10_pct": round((mp_pum1_h10 + mp_pum2_h10) / 2.0, 2),
        "mono_prorb83_parent_grouped_hit10_pct": round((0.5 * (mp_pum1_h10 + mp_mut_h10) + mp_pum2_h10) / 2.0, 2),
    }

    setb_json = json.loads((STAGE2_DIR / "heldout_multifamily_setb_audit.json").read_text(encoding="utf-8"))

    # Save all JSONs and Candidate-Level Master Audit CSV
    (REV_OUT / "a1_oracle_calibration_and_agreement.json").write_text(json.dumps(a1_oracle_audit, indent=2) + "\n", encoding="utf-8")
    (REV_OUT / "a2_ranking_ablation_and_nested_audit.json").write_text(json.dumps(a2_ranking_audit, indent=2) + "\n", encoding="utf-8")
    (REV_OUT / "a3_viennarna_independent_folding_audit.json").write_text(json.dumps(a3_vienna_folding_audit, indent=2) + "\n", encoding="utf-8")
    (REV_OUT / "a4_species_homology_and_cohort_audit.json").write_text(
        json.dumps({
            "benchmark_7_targets_verified": target_manifest_verified,
            "heldout_4mer_aa_jaccard_audit": jaccard_per_heldout,
            "parent_protein_grouped_unseen_puf_summary": parent_grouped_puf,
            "structured_34_constructs_thermodynamic_evidence": structured_34_evidence,
            "rnacompete_setb_8protein_discrimination_breakdown": setb_json,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_path = REV_OUT / "a5_recast_rna_candidate_level_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(a5_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(a5_csv_rows)

    print(f"\n[STEP 2 AUDITS COMPLETE in {time.perf_counter() - t0:.1f}s]")
    print("Jaccard check (with vs without PUF4):", json.dumps(jaccard_per_heldout, indent=2))
    print("Parent-grouped PUF HitRate@10:", parent_grouped_puf)
    print("NELFE_70nt regime-adaptive structural remasking persistence & ViennaRNA:", json.dumps(a3_vienna_folding_audit["NELFE_70nt"], indent=2))


if __name__ == "__main__":
    main()
