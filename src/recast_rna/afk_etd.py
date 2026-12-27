"""
Step 4A (ReCAST-RNA Track A+): AlphaFold Kinome (AFK)-Inspired Calibration,
Multiplicity-Aware Register Scoring, Cross-Backbone RNAtranslator Consensus,
Submodular ETD@K Panel Selection, and 5-Tier Explicit Abstention.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

from .eval_panel import hamming_or_levenshtein
from .trajectory_compression import _robust_z

_RNA_TO_RT = str.maketrans({"A": "b", "C": "j", "G": "z", "U": "u", "T": "u"})
_TIERS_DESC = ("Very High", "High", "Medium", "Low", "Very Low")
_NULL_PROT_CACHE: Dict[int, torch.Tensor] = {}


def rna_to_rnatranslator_str(seq: str) -> str:
    return seq.upper().translate(_RNA_TO_RT)


def _comp_detail(seq: str) -> Tuple[float, int, float, float]:
    L = len(seq)
    if L == 0:
        return 100.0, 0, 0.0, 1.0
    cnt = Counter(seq)
    max_pct = 100.0 * max(cnt.values()) / float(L)
    ent = -sum((v / L) * math.log2(v / L) for v in cnt.values() if v > 0)
    best_r, cur_r, prev = 1, 1, seq[0]
    for ch in seq[1:]:
        if ch == prev:
            cur_r += 1
            if cur_r > best_r:
                best_r = cur_r
        else:
            prev = ch
            cur_r = 1
    if L >= 2:
        di_cnt = Counter(seq[i : i + 2] for i in range(L - 1))
        top2_di = sum(v for _, v in di_cnt.most_common(2)) / float(L - 1)
    else:
        top2_di = 0.0
    return max_pct, best_r, ent, top2_di


def strict_biological_comp_gate(seq: str) -> Tuple[str, bool, float]:
    """
    Target-agnostic corpus-derived RNA complexity gate (zero target oracle peeking):
      - Tier-A (strict pass):   max_pct <= 46.5%, max_run <= 5, ent >= 1.72 bits, top2_dinuc <= 0.55
      - Tier-B (moderate pass): max_pct <= 52.0%, max_run <= 6, ent >= 1.62 bits
      - Tier-C (artifact fail): violates Tier-B
    Returns (tier, strict_pass, utility_penalty).
    """
    max_pct, max_run, ent, top2_di = _comp_detail(seq)
    if max_pct <= 46.5 and max_run <= 5 and ent >= 1.72 and top2_di <= 0.55:
        return "A", True, 0.0
    if max_pct <= 52.0 and max_run <= 6 and ent >= 1.62:
        return "B", False, -0.35
    return "C", False, -5.0


def compute_epistemic_pocket_distance(
    esmc_1: torch.Tensor,
    residual_adapter,
    k_shots: int = 0,
    kappa_min: float = 0.25,
    tau_ep: float = 8.0,
    c0: float = 0.45,
) -> Tuple[float, float]:
    """
    Compute epistemic pocket distance d_epist(P) = 1 - mean(top4_cos) against training prototypes
    and continuous epistemic trust shrinkage kappa_epist(P, k) in [kappa_min, 1.0].
    """
    n_p = int(residual_adapter.seen_proto_count.item())
    if n_p <= 0 or esmc_1 is None:
        return 1.0, float(kappa_min)
    e_q = esmc_1[:1, 0, :] if esmc_1.dim() == 3 else esmc_1[:1]
    e_w = (e_q.to(residual_adapter.pocket_encoder.esmc_mean.dtype) - residual_adapter.pocket_encoder.esmc_mean) / residual_adapter.pocket_encoder.esmc_std
    e_u = F.normalize(e_w, p=2, dim=-1)
    sims = torch.matmul(e_u, residual_adapter.seen_proto_dirs[:n_p].transpose(0, 1))
    k_eff = min(4, n_p)
    top_cos = float(torch.topk(sims, k=k_eff, dim=-1).values.mean().item())
    d_epist = float(max(0.0, min(2.0, 1.0 - top_cos)))
    sig_in = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, tau_ep * (top_cos - c0)))))
    shot_term = float(k_shots) / float(max(0, k_shots) + 3.0)
    kappa = kappa_min + (1.0 - kappa_min) * (sig_in + (1.0 - sig_in) * shot_term)
    return d_epist, float(max(0.15, min(1.0, kappa)))


def compute_multiplicity_profile_score(
    interface_saliency: np.ndarray,
    token_ll_margin: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Distinguishes Clear-Lead single-core pockets (e.g., PUF) from Flat-Plateau multi-register
    pockets (e.g., SRSF1) using normalized effective multiplicity N_eff = exp(H(p_sal)) / L.
      - Low N_eff (< 0.55): emphasizes peak 6-nt binding register enrichment
      - High N_eff (>= 0.55): smoothly blends top-3 non-overlapping 5-nt registers
    Args:
      interface_saliency: [B, L] positive saliency weights
      token_ll_margin:    [B, L] per-position adapted log-prob margin vs uniform (lp - log(0.25))
    Returns:
      (n_eff [B], s_reg [B])
    """
    sal = np.clip(np.asarray(interface_saliency, dtype=np.float64), 1e-8, None)
    marg = np.asarray(token_ll_margin, dtype=np.float64)
    bsz, seq_len = sal.shape
    p_sal = sal / sal.sum(axis=-1, keepdims=True)
    ent = -(p_sal * np.log(np.clip(p_sal, 1e-12, None))).sum(axis=-1)
    n_eff = np.exp(ent) / float(max(1, seq_len))

    s_reg = np.zeros(bsz, dtype=np.float64)
    w_single = min(6, seq_len)
    w_multi = min(5, seq_len)
    for b in range(bsz):
        comb = (0.5 + 0.5 * p_sal[b] * seq_len) * marg[b]
        # Top-1 6-nt window mean
        if seq_len >= w_single:
            cs1 = np.convolve(comb, np.ones(w_single) / float(w_single), mode="valid")
            s_clear = float(cs1.max())
        else:
            s_clear = float(comb.mean())
        # Top-3 non-overlapping 5-nt windows mean
        if seq_len >= w_multi:
            cs3 = np.convolve(comb, np.ones(w_multi) / float(w_multi), mode="valid").copy()
            picked = []
            for _ in range(3):
                idx = int(np.argmax(cs3))
                val = float(cs3[idx])
                if val < -1e5:
                    break
                picked.append(val)
                lo = max(0, idx - w_multi + 1)
                hi = min(len(cs3), idx + w_multi)
                cs3[lo:hi] = -1e9
            s_flat = float(np.mean(picked)) if picked else s_clear
        else:
            s_flat = s_clear
        alpha_flat = 1.0 / (1.0 + math.exp(-10.0 * (float(n_eff[b]) - 0.55)))
        s_reg[b] = (1.0 - alpha_flat) * s_clear + alpha_flat * s_flat
    return n_eff, s_reg


@torch.no_grad()
def score_rnatranslator_consensus_batch(
    rt_gen,
    aa_seq: str,
    rna_seqs: Sequence[str],
    batch_size: int = 64,
) -> np.ndarray:
    """
    Teacher-forced cross-backbone consensus score using Base-1 RNAtranslator T5:
        score(x | P) = mean_tok log P_T5(x | P) - mean_tok log P_T5(x | P_null)
    Uses exact RNAtranslator inverse alphabet mapping (A->b, C->j, G->z, U->u).
    """
    if not rna_seqs:
        return np.zeros((0,), dtype=np.float64)
    model = rt_gen.model
    dev = rt_gen.device
    ptok = rt_gen.ptok
    rtok = rt_gen.rtok

    rt_texts = [rna_to_rnatranslator_str(s) for s in rna_seqs]
    tok_out = rtok(rt_texts, padding=True, truncation=True, max_length=160, return_tensors="pt")
    labels_all = tok_out.input_ids.to(dev)
    pad_id = rtok.pad_token_id if rtok.pad_token_id is not None else 0
    labels_all = labels_all.masked_fill(labels_all == pad_id, -100)

    # Encode target protein & generic poly-GSA null protein once
    p_inp = ptok(aa_seq.strip()[:1024], return_tensors="pt").to(dev)
    enc_p = model.get_encoder()(input_ids=p_inp.input_ids, attention_mask=p_inp.attention_mask).last_hidden_state

    null_key = str(dev)
    if null_key not in _NULL_PROT_CACHE:
        null_aa = "GSAG" * min(80, max(16, len(aa_seq.strip()) // 4))
        n_inp = ptok(null_aa, return_tensors="pt").to(dev)
        _NULL_PROT_CACHE[null_key] = model.get_encoder()(
            input_ids=n_inp.input_ids, attention_mask=n_inp.attention_mask
        ).last_hidden_state.detach()
    enc_null = _NULL_PROT_CACHE[null_key]
    if enc_null.shape[1] != enc_p.shape[1]:
        # Re-encode matched-length null so cross-attention length bias cancels cleanly
        s_aa = aa_seq.strip()[:1024]
        null_aa = "GSAG" * max(8, (len(s_aa) + 3) // 4)
        n_inp = ptok(null_aa[: max(32, len(s_aa))], return_tensors="pt").to(dev)
        enc_null = model.get_encoder()(input_ids=n_inp.input_ids, attention_mask=n_inp.attention_mask).last_hidden_state

    from transformers.modeling_outputs import BaseModelOutput

    n = len(rna_seqs)
    scores = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        lb = labels_all[start:end]
        b_cur = lb.shape[0]
        valid_tok = (lb != -100).float()
        denom = valid_tok.sum(dim=-1).clamp_min(1.0)
        dec_in = model._shift_right(lb.masked_fill(lb == -100, pad_id))

        out_p = model(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_p.expand(b_cur, -1, -1)),
            decoder_input_ids=dec_in,
            use_cache=False,
        ).logits.to(torch.float32)
        nll_p = F.cross_entropy(out_p.transpose(1, 2), lb, ignore_index=-100, reduction="none")
        lp_p = -(nll_p * valid_tok).sum(dim=-1) / denom

        out_n = model(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_null.expand(b_cur, -1, -1)),
            decoder_input_ids=dec_in,
            use_cache=False,
        ).logits.to(torch.float32)
        nll_n = F.cross_entropy(out_n.transpose(1, 2), lb, ignore_index=-100, reduction="none")
        lp_n = -(nll_n * valid_tok).sum(dim=-1) / denom

        scores[start:end] = (lp_p - lp_n).cpu().numpy().astype(np.float64)
    return scores


class AFKCalibratorAndETDSelector:
    """
    AFK-inspired calibrated binding probability P_cal(x | P), submodular ETD@K optimizer,
    and 5-tier confidence grading with explicit Very Low abstention.
    """

    def __init__(self, params: Optional[dict] = None) -> None:
        if params is None:
            params = {
                "beta0": -1.85,
                # [z_lp, z_t5, z_reg, -z_cauchy, -z_gate, z_struct, g_t5, g_lp]
                "w_feat": [0.30, 0.30, 0.25, 0.20, 0.20, 0.15, 0.40, 0.15],
                "t5_global_mu": 1.80,
                "t5_global_sd": 1.20,
                "lp_global_mu": -1.20,
                "lp_global_sd": 0.40,
                "w_epist": -0.75,
                "w_icl": 0.45,
                "tier_cuts_etd10": [2.80, 2.00, 1.40, 0.90],
                "ood_abstain_d_epist": 0.38,
                "ood_abstain_t5_floor": 2.10,
                "cal_ece": None,
            }
        self.params = dict(params)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.params, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AFKCalibratorAndETDSelector":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def build_feature_matrix(
        self,
        adapted_lp: np.ndarray,
        t5_cons: np.ndarray,
        reg_mult: np.ndarray,
        cauchy_djs: np.ndarray,
        gate_conf: np.ndarray,
        struct_score: np.ndarray,
    ) -> np.ndarray:
        """Return [N, 8] matrix: 6 within-pool robust-z ranking features + 2 global cross-target features."""
        t5_mu = float(self.params.get("t5_global_mu", 1.80))
        t5_sd = max(0.25, float(self.params.get("t5_global_sd", 1.20)))
        lp_mu = float(self.params.get("lp_global_mu", -1.20))
        lp_sd = max(0.15, float(self.params.get("lp_global_sd", 0.40)))
        return np.stack(
            [
                np.clip(_robust_z(adapted_lp), -4.0, 4.0),
                np.clip(_robust_z(t5_cons), -4.0, 4.0),
                np.clip(_robust_z(reg_mult), -4.0, 4.0),
                np.clip(-_robust_z(cauchy_djs), -4.0, 4.0),
                np.clip(-_robust_z(gate_conf), -4.0, 4.0),
                np.clip(_robust_z(struct_score), -4.0, 4.0),
                np.clip((t5_cons - t5_mu) / t5_sd, -4.0, 4.0),
                np.clip((adapted_lp - lp_mu) / lp_sd, -4.0, 4.0),
            ],
            axis=-1,
        ).astype(np.float64)

    def fit_on_selection_cal(
        self,
        cal_records: Sequence[dict],
    ) -> dict:
        """
        Fit non-negative 8-feature logistic P_cal (6 within-pool + 2 global cross-target)
        and constrained select_etd_panel ETD@10 tier cuts strictly on Selection_Cal.
        """
        t5_all = np.concatenate([np.asarray(r["t5_cons"], dtype=np.float64) for r in cal_records], axis=0)
        lp_all = np.concatenate([np.asarray(r["adapted_lp"], dtype=np.float64) for r in cal_records], axis=0)
        t5_mu, t5_sd = float(np.mean(t5_all)), max(0.25, float(np.std(t5_all)))
        lp_mu, lp_sd = float(np.mean(lp_all)), max(0.15, float(np.std(lp_all)))
        self.params["t5_global_mu"] = round(t5_mu, 4)
        self.params["t5_global_sd"] = round(t5_sd, 4)
        self.params["lp_global_mu"] = round(lp_mu, 4)
        self.params["lp_global_sd"] = round(lp_sd, 4)

        feat_mats = [
            self.build_feature_matrix(
                r["adapted_lp"], r["t5_cons"], r["reg_mult"], r["cauchy_djs"], r["gate_conf"], r["struct_score"]
            )
            for r in cal_records
        ]
        d_epists = [float(r["d_epist"]) for r in cal_records]
        y_hits = [np.asarray(r["y_hit"], dtype=np.float64) for r in cal_records]

        X = np.concatenate(feat_mats, axis=0)
        de = np.concatenate([np.full(len(m), d, dtype=np.float64) for m, d in zip(feat_mats, d_epists)], axis=0)
        y = np.concatenate(y_hits, axis=0)
        y_rate = float(np.clip(y.mean(), 0.02, 0.90))
        init_b0 = math.log(y_rate / (1.0 - y_rate))

        def obj(theta: np.ndarray) -> float:
            b0 = theta[0]
            w = np.clip(theta[1:9], 0.0, 2.5)
            w_ep = float(np.clip(theta[9], -2.5, -0.35))
            logits = np.clip(b0 + X @ w + w_ep * de, -20.0, 20.0)
            nll = float(np.mean(np.log1p(np.exp(logits)) - y * logits))
            p = 1.0 / (1.0 + np.exp(-logits))
            brier = float(np.mean((p - y) ** 2))
            reg = 0.02 * float(np.sum(w ** 2) + w_ep ** 2)
            return nll + 0.50 * brier + reg

        x0 = np.array([init_b0, 0.25, 0.30, 0.20, 0.15, 0.15, 0.10, 0.40, 0.15, -0.75], dtype=np.float64)
        bounds = [(-6.0, 3.0)] + [(0.05, 1.50)] * 8 + [(-2.50, -0.35)]
        res = minimize(obj, x0=x0, method="L-BFGS-B", bounds=bounds)
        b0 = float(res.x[0])
        w = [round(float(v), 4) for v in res.x[1:9]]
        w_ep = round(float(res.x[9]), 4)

        self.params["beta0"] = round(b0, 4)
        self.params["w_feat"] = w
        self.params["w_epist"] = w_ep
        self.params["w_icl"] = 0.45

        logits = np.clip(b0 + X @ np.array(w) + w_ep * de, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        ece = _compute_ece(probs, y)
        brier = float(np.mean((probs - y) ** 2))

        etd10_vals = []
        t5_top10_vals = []
        for r, fm, d in zip(cal_records, feat_mats, d_epists):
            pr = self.predict_p_cal(fm, d_epist=d, k_shots=0)
            sel_i, etd_v = self.select_etd_panel(r["seqs"], pr, r["struct_bins"], source_groups=r["srcs"], k=10)
            etd10_vals.append(float(etd_v))
            t5_top10_vals.append(float(np.mean(r["t5_cons"][sel_i])))
        arr_e = np.array(etd10_vals, dtype=np.float64)
        arr_t5 = np.array(t5_top10_vals, dtype=np.float64)
        q80, q55, q30, q12 = (float(np.quantile(arr_e, q)) for q in (0.80, 0.55, 0.30, 0.12))
        c_vh = max(1.60, q80)
        c_hi = max(1.15, min(c_vh - 0.18, q55))
        c_md = max(0.80, min(c_hi - 0.15, q30))
        c_lo = max(0.45, min(c_md - 0.15, q12))

        self.params.update({
            "tier_cuts_etd10": [round(c_vh, 4), round(c_hi, 4), round(c_md, 4), round(c_lo, 4)],
            "ood_abstain_d_epist": 0.38,
            "ood_abstain_t5_floor": round(float(np.quantile(arr_t5, 0.25)), 4),
            "cal_n_samples": int(len(y)),
            "cal_base_hit_rate": round(float(y.mean()), 4),
            "cal_ece": round(ece, 4),
            "cal_brier": round(brier, 4),
            "cal_etd10_min_med_max": [round(float(arr_e.min()), 3), round(float(np.median(arr_e)), 3), round(float(arr_e.max()), 3)],
            "cal_t5_top10_q25_med_q75": [round(float(np.quantile(arr_t5, 0.25)), 3), round(float(np.median(arr_t5)), 3), round(float(np.quantile(arr_t5, 0.75)), 3)],
        })
        return self.params

    def predict_p_cal(
        self,
        feat_mat: np.ndarray,
        d_epist: float,
        icl_scores: Optional[np.ndarray] = None,
        k_shots: int = 0,
    ) -> np.ndarray:
        b0 = float(self.params["beta0"])
        w = np.asarray(self.params["w_feat"], dtype=np.float64)
        w_ep = float(self.params["w_epist"])
        logits = b0 + feat_mat @ w + w_ep * float(d_epist)
        if icl_scores is not None and k_shots > 0:
            z_icl = np.clip(_robust_z(np.asarray(icl_scores, dtype=np.float64)), -3.5, 3.5)
            ep_need = 0.30 + 0.70 * min(1.0, max(0.0, float(d_epist) / 0.35))
            shot_w = float(self.params.get("w_icl", 0.45)) * ep_need * (float(k_shots) / float(k_shots + 4.0))
            logits = logits + shot_w * z_icl
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

    def select_etd_panel(
        self,
        seqs: Sequence[str],
        p_cal: np.ndarray,
        struct_bins: Sequence[int],
        source_groups: Optional[Sequence[str]] = None,
        k: int = 10,
        min_edit_ratio: float = 0.18,
        lambda_struct: float = 0.12,
        lambda_src: float = 0.08,
        support_pos_seqs: Optional[Sequence[str]] = None,
    ) -> Tuple[List[int], float]:
        """
        Submodular greedy ETD@K optimizer with:
          1) Tier-A/B/C target-agnostic biological complexity priority,
          2) Structural-bin & source-base diminishing-returns coverage (log(1 + sum P_cal)),
          3) Pairwise edit diversity floor (`min_edit_ratio=0.18`),
          4) Strict anti-copy novelty guard when `support_pos_seqs` is provided
             (`edit_distance >= max(4, round(0.15 * L))` against every positive support sequence).
        Returns (selected_indices, etd_at_k).
        """
        n = len(seqs)
        k_eff = min(int(k), n)
        seq_len = len(seqs[0]) if seqs else 0
        min_sup_dist = max(4, int(round(0.15 * seq_len))) if support_pos_seqs else 0

        comp_tier = []
        novel_ok = []
        for s in seqs:
            tr, _, _ = strict_biological_comp_gate(s)
            comp_tier.append({"A": 0, "B": 1, "C": 2}[tr])
            if support_pos_seqs:
                ok_n = all(hamming_or_levenshtein(s, sp) >= min_sup_dist for sp in support_pos_seqs)
            else:
                ok_n = True
            novel_ok.append(ok_n)

        src_list = list(source_groups) if source_groups is not None else ["Single"] * n
        selected: List[int] = []
        selected_set = set()
        seen_strs = set()
        bin_mass = [0.0, 0.0, 0.0, 0.0]
        src_mass: Dict[str, float] = {}

        # Relax diversity / comp tier smoothly only if needed to fill all k slots; NEVER relax novel_ok if feasible
        init_dist = max(1, int(round(seq_len * min_edit_ratio)))
        phases = [
            (0, init_dist, True),
            (1, init_dist, True),
            (1, max(1, init_dist // 2), True),
            (2, max(1, init_dist // 2), True),
            (2, 1, True),
            (2, 0, True),
            (2, 0, False),
        ]
        for max_tier, min_d, req_novel in phases:
            while len(selected) < k_eff:
                best_i = -1
                best_gain = -1e18
                for i in range(n):
                    if i in selected_set:
                        continue
                    if comp_tier[i] > max_tier:
                        continue
                    if req_novel and not novel_ok[i]:
                        continue
                    s = seqs[i]
                    if min_d >= 1 and s in seen_strs:
                        continue
                    if min_d > 1 and any(hamming_or_levenshtein(s, seqs[j]) < min_d for j in selected):
                        continue
                    pc = float(p_cal[i])
                    b_i = int(struct_bins[i]) % 4
                    sg = src_list[i]
                    sm_cur = src_mass.get(sg, 0.0)
                    gain = (
                        pc
                        + lambda_struct * (math.log1p(bin_mass[b_i] + pc) - math.log1p(bin_mass[b_i]))
                        + lambda_src * (math.log1p(sm_cur + pc) - math.log1p(sm_cur))
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_i = i
                if best_i < 0:
                    break
                selected.append(best_i)
                selected_set.add(best_i)
                seen_strs.add(seqs[best_i])
                pc_b = float(p_cal[best_i])
                bin_mass[int(struct_bins[best_i]) % 4] += pc_b
                sg_b = src_list[best_i]
                src_mass[sg_b] = src_mass.get(sg_b, 0.0) + pc_b
            if len(selected) >= k_eff:
                break

        etd_k = float(sum(float(p_cal[i]) for i in selected))
        return selected, etd_k

    def assign_confidence_tier(
        self,
        etd10: float,
        d_epist: float,
        t5_cons_top10_mean: float = 0.0,
    ) -> Tuple[str, bool]:
        c_vh, c_hi, c_md, c_lo = [float(x) for x in self.params["tier_cuts_etd10"]]
        ood_d = float(self.params["ood_abstain_d_epist"])
        t5_fl = float(self.params["ood_abstain_t5_floor"])
        if etd10 < c_lo or (d_epist > ood_d and t5_cons_top10_mean < t5_fl):
            return "Very Low", True
        if etd10 >= c_vh and d_epist <= ood_d:
            return "Very High", False
        if etd10 >= c_hi:
            return "High", False
        if etd10 >= c_md:
            return "Medium", False
        return "Low", False


def _compute_ece(probs: np.ndarray, hits: np.ndarray, n_bins: int = 10) -> float:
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
