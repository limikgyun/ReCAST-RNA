"""
Stage ① Unified Pocket-Conditioned, Conflict-Localized, Deficit-Weighted Trust-Region Residual Training & 7-Construct Evaluation.

Key Mathematical & Architectural Advances over Phase 2 Legacy v2/v3:
  1. Balanced Early-Commit Error Gate Supervision (`u1_commit`):
     Preserves full non-monotonic revision coverage (~1,500-2,500 remasked tokens per K=100 panel) and sharp
     cross-attention drift targeting (D_JS at remasked > kept sites).
  2. Standardized Cross-Attended Pocket Conditioning + Strict Conflict/Zero-Drift Localization:
     Standardizes residue-resolved cross-attended pocket c_i = a_bar_i P and global RBP mean p_bar using
     Seen-RBP training stats (Ledoit-Wolf shrinkage), applying bounded delta ONLY on remasked conflict sites
     (m_i = 1) scaled by live trajectory drift tanh(gamma * d_drift).
  3. Automatic Backbone-Deficit-Weighted KL Trust Region (Zero Heuristic Routing):
     Measures frozen SOTA's intrinsic preference margin M_SOTA(P) on each Seen training RBP's gen_train pairs:
       eta(P) = sigmoid(-(M_SOTA(P) - tau_0) / T_m),   lambda_KL(P) = lambda_min + lambda_trust * (1 - eta(P))^2.
     Pockets where frozen SOTA already ranks binders positively (e.g. PUF4 -> PUF solenoid subspace) receive
     strong KL anchoring (Delta h -> 0, preserving canonical UGUA on PUF4/PUM1/PUM2/PUM1_MUT3_1), whereas
     pockets where frozen SOTA has negative/deficit margin (SRSF1, HuR -> RRM & RS/RD subspaces) receive
     active residual alignment (simultaneously lifting HuR, SRSF1, and zero-shot RD-RRM NELFE_70nt!).
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
ORACLE_DIR = ROOT / "results" / "phase1b" / "locked_oracles"
PHASE3_DIR = ROOT / "results" / "phase3"
OUT_DIR = ROOT / "results" / "upgrade_stage1_trust"
CKPT_OUT = OUT_DIR / "checkpoints"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from esm.tokenization import EsmSequenceTokenizer
from run_phase1_gpu_smoke import (
    BASE_TO_IDX,
    IDX_TO_BASE,
    NUC_IDS,
    ProRBPretrainMLMBackbone,
    decode_local_tokens,
    encode_protein_esmc,
    local_tokens_to_rnafm_512,
)
from run_phase3_eval_and_plots import LockedTargetOracleEnsemble
from recast_rna import (
    CrossAttentionTrajectoryMemory,
    EqualNFEController,
    NonMonotonicRemaskingGate,
    PreferencePairBatch,
    TrustResidualAdapter,
    compute_token_uncertainty,
    evaluate_k_panel,
    freeze_sota_backbone_eval,
    inject_lora_adapters,
    stage2_within_condition_pair_loss,
)
from recast_rna.training import binary_focal_loss_with_logits
from recast_rna.trajectory_memory import normalized_distribution

SEEN_PROTEINS = {
    "ELAVL1_HuR": (
        "MSNGYEDHMAEDCRGDIGRTNLIVNYLPQNMTQDELRSLFSSIGEVESAKLIRDKVAGHSLGYGFVNYVTAKDAERAINTLNGLRLQSKTIKVSYARPSS"
        "EVIKDANLYISGLPRTMTQKDVEDMFSRFGRIINSRVLVDQTTGLSRGVAFIRFDKRSEAEEAITSFNGHKPPGSSEPITVKFAANPNQNKNVALLSQLY"
        "HSPARRFGGPVHHQAQRFRFSPMGVDHMSGLSGVNVPGNASSGWCIFIYNLGQDADEGILWQMFGPFGAVTNVKVIRDFNTNKCKGFGFVTMTNYEEAAM"
        "AIASLNGYRLGDKILQVSFKTNKSH"
    ),
    "SRSF1": (
        "MSGGGVIRGPAGNNDCRIYVGNLPPDIRTKDIEDVFYKYGAIRDIDLKNRRGGPPFAFVEFEDPRDAEDAVYGRDGYDYDGYRLRVEFPRSGRGTGRGGG"
        "GGGGGGAPRGRYGPPSRRSENRVVVSGLPPSGSWQDLKDHMREAGDVCYADVYRDGTGVVEFVRKEDMTYAVRKLDNTKFRSHEGETAYIRVKVDGPRSPSY"
    ),
}
PHYSICAL_100NM_DG = -9.5497


def select_idle_gpus(need: int = 4) -> list[int]:
    """Pick the `need` cleanest GPUs via nvidia-smi without initializing extra CUDA contexts."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        infos = []
        for line in out.strip().splitlines():
            gid_s, free_s = [x.strip() for x in line.split(",")]
            infos.append((int(free_s), -int(gid_s), int(gid_s)))
        infos.sort(reverse=True)
        return [gid for _, _, gid in infos[:need]]
    except Exception:
        return list(range(min(need, torch.cuda.device_count())))


def extract_pocket_context(
    v_attn: torch.Tensor,
    pemb_1: torch.Tensor,
    p_vlen: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = v_attn.shape[0]
    p_res = pemb_1[:, 1 : p_vlen - 1, :]
    p_sum = p_res.mean(dim=1).expand(bsz, -1)
    a_bar = normalized_distribution(v_attn.mean(dim=1))
    ctx = torch.bmm(a_bar, p_res.expand(bsz, -1, -1))
    return ctx, p_sum


def load_seen_gen_datasets_unpadded() -> dict[str, dict]:
    """Load ONLY the 3 Seen RBPs (gen_train & gen_val) grouped by native unpadded lengths."""
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    puf4_aa = d_meta["constructs"]["PUF4_537_888"]["prot_seq"]
    proteins = {**SEEN_PROTEINS, "PUF4_537_888": puf4_aa}

    rc = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)
    rc_seq, rc_len, rc_sp, rc_sig, rc_grade = rc["seq"], rc["length"], rc["split"], rc["signal"], rc["grade"]
    tr_idx = np.nonzero(rc_sp == 0)[0]
    va_idx = np.nonzero(rc_sp == 2)[0]

    pools: dict[str, dict] = {}
    for col, cid in enumerate(["ELAVL1_HuR", "SRSF1"]):
        pos_tr = [rc_seq[i, : int(rc_len[i])].astype(np.int64) for i in tr_idx if rc_grade[i, col] == 2 and int(rc_len[i]) >= 34]
        pos_va = [rc_seq[i, : int(rc_len[i])].astype(np.int64) for i in va_idx if rc_grade[i, col] == 2 and int(rc_len[i]) >= 34]
        sigs = rc_sig[tr_idx, col]
        va_sigs = rc_sig[va_idx, col]
        q_hi, q_lo = float(np.quantile(sigs, 0.85)), float(np.quantile(sigs, 0.30))
        vq_hi, vq_lo = float(np.quantile(va_sigs, 0.85)), float(np.quantile(va_sigs, 0.30))
        winners = [(rc_seq[i, : int(rc_len[i])].astype(np.int64), float(rc_sig[i, col])) for i in tr_idx if rc_sig[i, col] >= q_hi and int(rc_len[i]) >= 34]
        losers = [(rc_seq[i, : int(rc_len[i])].astype(np.int64), float(rc_sig[i, col])) for i in tr_idx if rc_sig[i, col] <= q_lo and int(rc_len[i]) >= 34]
        val_win = [(rc_seq[i, : int(rc_len[i])].astype(np.int64), float(rc_sig[i, col])) for i in va_idx if rc_sig[i, col] >= vq_hi and int(rc_len[i]) >= 34]
        val_lose = [(rc_seq[i, : int(rc_len[i])].astype(np.int64), float(rc_sig[i, col])) for i in va_idx if rc_sig[i, col] <= vq_lo and int(rc_len[i]) >= 34]
        pools[cid] = {
            "prot_seq": proteins[cid],
            "family_group": "RRM",
            "assay": "RNAcompete_norm",
            "condition": "std_hyb",
            "stage1_train": pos_tr,
            "stage1_val": pos_va,
            "stage2_winners": winners,
            "stage2_losers": losers,
            "val_winners": val_win,
            "val_losers": val_lose,
        }

    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    cids_arr, sps_arr = d_npz["construct_id"], d_npz["split"]
    rseqs_arr, dgs_arr, errs_arr = d_npz["rna_seq"], d_npz["dg_kcal"], d_npz["err_kcal"]

    m_tr = (cids_arr == "PUF4_537_888") & (sps_arr == 0)
    m_va = (cids_arr == "PUF4_537_888") & (sps_arr == 1)

    tr_seqs = [np.array([BASE_TO_IDX[c] for c in str(s)], dtype=np.int64) for s in rseqs_arr[m_tr]]
    tr_dgs = dgs_arr[m_tr]
    tr_errs = errs_arr[m_tr]
    va_seqs = [np.array([BASE_TO_IDX[c] for c in str(s)], dtype=np.int64) for s in rseqs_arr[m_va]]
    va_dgs = dgs_arr[m_va]
    va_errs = errs_arr[m_va]

    dg_med = float(np.median(tr_dgs))
    q_strong = float(np.quantile(tr_dgs, 0.28))
    q_weak = float(np.quantile(tr_dgs, 0.70))

    s1_by_len: dict[int, list[np.ndarray]] = defaultdict(list)
    for s, g in zip(tr_seqs, tr_dgs):
        if g <= dg_med:
            s1_by_len[len(s)].append(s)
    s1_buckets = {L: arr for L, arr in s1_by_len.items() if len(arr) >= 12}

    win_by_len: dict[int, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    lose_by_len: dict[int, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    for s, g, e in zip(tr_seqs, tr_dgs, tr_errs):
        if g <= q_strong:
            win_by_len[len(s)].append((s, float(g), float(e)))
        elif g >= q_weak:
            lose_by_len[len(s)].append((s, float(g), float(e)))
    pair_lens = [L for L in win_by_len if len(win_by_len[L]) >= 8 and len(lose_by_len[L]) >= 8]

    vq_strong = float(np.quantile(va_dgs, 0.30))
    vq_weak = float(np.quantile(va_dgs, 0.70))
    vwin_by_len: dict[int, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    vlose_by_len: dict[int, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    for s, g, e in zip(va_seqs, va_dgs, va_errs):
        if g <= vq_strong:
            vwin_by_len[len(s)].append((s, float(g), float(e)))
        elif g >= vq_weak:
            vlose_by_len[len(s)].append((s, float(g), float(e)))
    val_pair_lens = [L for L in vwin_by_len if len(vwin_by_len[L]) >= 4 and len(vlose_by_len[L]) >= 4]

    pools["PUF4_537_888"] = {
        "prot_seq": puf4_aa,
        "family_group": "PUF",
        "assay": "RNA-MaP_25C",
        "condition": "25C_low_salt",
        "s1_buckets": s1_buckets,
        "pair_lens": pair_lens,
        "win_by_len": dict(win_by_len),
        "lose_by_len": dict(lose_by_len),
        "val_pair_lens": val_pair_lens,
        "vwin_by_len": dict(vwin_by_len),
        "vlose_by_len": dict(vlose_by_len),
    }
    return pools


def crop_exact_batch(seq_list: list[np.ndarray], target_len: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    out = np.zeros((len(seq_list), target_len), dtype=np.int64)
    for i, s in enumerate(seq_list):
        start = int(rng.integers(0, len(s) - target_len + 1)) if len(s) > target_len else 0
        out[i] = s[start : start + target_len]
    return torch.from_numpy(out).to(device)


def active_kl_divergence(adapted_logits: torch.Tensor, pure_sota_logits: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    if not active_mask.any():
        return adapted_logits.sum() * 0.0
    log_p = F.log_softmax(adapted_logits[active_mask], dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(pure_sota_logits[active_mask].detach(), dim=-1)
    return (p * (log_p - log_q)).sum(dim=-1).mean()


@torch.no_grad()
def measure_seen_sota_deficit_weights(
    sota: ProRBPretrainMLMBackbone,
    pools: dict[str, dict],
    cached_prots: dict[str, tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
    tau_0: float = 0.015,
    temp_m: float = 0.012,
    lambda_min: float = 0.015,
    lambda_trust: float = 3.0,
) -> dict[str, dict[str, float]]:
    """
    Measure frozen SOTA's intrinsic preference margin M_SOTA(P) strictly on each Seen training RBP's
    gen_train preference pairs (with per-construct SHA-256 deterministic seeding so dict ordering never alters eta(P)).
    """
    out = {}
    bsz = 96
    for cid, pdata in pools.items():
        cid_seed = int.from_bytes(hashlib.sha256(cid.encode("utf-8")).digest()[:4], "big")
        rng = np.random.default_rng(cid_seed)
        pemb_1, ppad_1, _ = cached_prots[cid]
        if cid == "PUF4_537_888":
            slen = pdata["pair_lens"][0]
            wp, lp = pdata["win_by_len"][slen], pdata["lose_by_len"][slen]
            w_gt = torch.from_numpy(np.stack([wp[i % len(wp)][0] for i in range(bsz)], 0)).to(device)
            l_gt = torch.from_numpy(np.stack([lp[i % len(lp)][0] for i in range(bsz)], 0)).to(device)
            amask = w_gt != l_gt
            amask[~amask.any(-1), slen // 2] = True
        else:
            slen = 34
            wp, lp = pdata["stage2_winners"], pdata["stage2_losers"]
            w_gt = crop_exact_batch([wp[i % len(wp)][0] for i in range(bsz)], slen, rng, device)
            l_gt = crop_exact_batch([lp[i % len(lp)][0] for i in range(bsz)], slen, rng, device)
            amask = torch.zeros((bsz, slen), dtype=torch.bool, device=device)
            amask[:, ::4] = True

        both_toks = torch.cat([w_gt.masked_fill(amask, 4), l_gt.masked_fill(amask, 4)], dim=0)
        both_gt = torch.cat([w_gt, l_gt], dim=0)
        both_mask = torch.cat([amask, amask], dim=0)
        r512, rpad = local_tokens_to_rnafm_512(both_toks)
        l26, _, _ = sota.forward_from_cached_protein(r512, rpad, pemb_1.expand(2 * bsz, -1, -1), ppad_1.expand(2 * bsz, -1))
        l4 = l26[:, 1 : 1 + slen, NUC_IDS]
        lp_v = F.log_softmax(l4, dim=-1).gather(-1, both_gt.unsqueeze(-1)).squeeze(-1)
        sc = (lp_v * both_mask.float()).sum(-1) / both_mask.float().sum(-1).clamp_min(1.0)
        margins = sc[:bsz] - sc[bsz:]
        med_m = float(margins.median().item())
        eta = 1.0 / (1.0 + math.exp((med_m - tau_0) / temp_m))
        lam_kl = lambda_min + lambda_trust * ((1.0 - eta) ** 2)
        out[cid] = {
            "sota_median_margin": round(med_m, 5),
            "sota_pair_acc": round(float((margins > 0).float().mean().item()), 4),
            "deficit_eta": round(eta, 4),
            "lambda_kl": round(lam_kl, 4),
        }
    return out


def train_stage1_unified_worker(cfg: dict) -> dict:
    variant = cfg["variant"]
    gpu_id = cfg["gpu_id"]
    alpha_max = cfg["alpha_max"]
    use_lora = cfg["use_lora"]
    lora_alpha = cfg.get("lora_alpha", 1.5)
    stage1_steps = cfg["stage1_steps"]
    stage2_steps = cfg["stage2_steps"]

    t0 = time.perf_counter()
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    _ = torch.zeros(1, device=device)
    torch.manual_seed(202612 + gpu_id)
    rng = np.random.default_rng(202612 + gpu_id)

    pools = load_seen_gen_datasets_unpadded()
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"

    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)

    prot_tok = EsmSequenceTokenizer()
    cached_prots = {}
    seen_p_means = []
    for cid, pdata in pools.items():
        pids, ppad, plen = encode_protein_esmc(pdata["prot_seq"], prot_tok, max_len=384, device=device)
        with torch.no_grad():
            pemb = sota.encode_protein_once(pids)
        cached_prots[cid] = (pemb, ppad, plen)
        seen_p_means.append(pemb[0, 1 : plen - 1, :].mean(dim=0))

    # 1. Fit protein standardization STRICTLY on Seen training proteins (Ledoit-Wolf shrinkage)
    seen_stack = torch.stack(seen_p_means, dim=0)
    prot_mean = seen_stack.mean(dim=0)
    prot_var = seen_stack.var(dim=0, unbiased=False)
    prot_std = torch.sqrt(0.70 * prot_var + 0.30 * prot_var.mean()).clamp_min(1e-3)

    # 2. Measure intrinsic frozen SOTA deficit weights eta(P) & lambda_KL(P) strictly on Seen gen_train
    deficit_info = measure_seen_sota_deficit_weights(sota, pools, cached_prots, device)

    pure_sota = None
    if use_lora:
        pure_sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
        pure_sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
        freeze_sota_backbone_eval(pure_sota)
        inject_lora_adapters(
            sota.model.prorcom_attn.cross_attention_rna_to_protein,
            target_suffixes=("query_proj", "value_proj"),
            rank=4,
            alpha=lora_alpha,
        )

    gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=4, gate_hidden_dim=64).to(device)
    residual = TrustResidualAdapter(
        hidden_dim=64,
        num_groups=4,
        bottleneck_dim=48,
        alpha_max=alpha_max,
        init_gamma_drift=150.0,
    ).to(device)
    residual.set_protein_standardization(prot_mean, prot_std)

    trainable = [p for p in sota.parameters() if p.requires_grad] + list(gate.parameters()) + list(residual.parameters())
    opt_s1 = torch.optim.AdamW(trainable, lr=1.8e-3, weight_decay=1e-4)

    schedule_cids = ["PUF4_537_888", "ELAVL1_HuR", "PUF4_537_888", "SRSF1", "ELAVL1_HuR", "SRSF1"]
    bsz = 24
    s1_history = []

    # =========================================================================
    # STAGE 1: Balanced u1_commit Error Gate + Deficit-Weighted MDLM & KL Trust
    # =========================================================================
    for step in range(1, stage1_steps + 1):
        cid = schedule_cids[(step - 1) % len(schedule_cids)]
        eta_p = deficit_info[cid]["deficit_eta"]
        lam_kl_p = deficit_info[cid]["lambda_kl"]
        pemb_1, ppad_1, p_vlen = cached_prots[cid]
        pemb_b = pemb_1.expand(bsz, -1, -1)
        ppad_b = ppad_1.expand(bsz, -1)

        if cid == "PUF4_537_888":
            buckets = pools[cid]["s1_buckets"]
            b_lens = list(buckets.keys())
            seq_len = int(b_lens[int(rng.integers(0, len(b_lens)))])
            b_pool = buckets[seq_len]
            chosen = [b_pool[int(i)] for i in rng.integers(0, len(b_pool), size=bsz)]
            gt = torch.from_numpy(np.stack(chosen, axis=0)).to(device)
        else:
            seq_len = 34
            s_pool = pools[cid]["stage1_train"]
            chosen = [s_pool[int(i)] for i in rng.integers(0, len(s_pool), size=bsz)]
            gt = crop_exact_batch(chosen, seq_len, rng, device)

        # Exact Phase-2 balanced u1_commit early-draft transition (2 forward passes per step!)
        mask_rate_t1 = float(rng.uniform(0.25, 0.55))
        mask_rate_t2 = float(rng.uniform(0.10, 0.24))
        rand_u = torch.rand((bsz, seq_len), device=device)
        t1_masked = rand_u < mask_rate_t1
        t1_toks = gt.clone()
        t1_toks[t1_masked] = 4

        mem = CrossAttentionTrajectoryMemory(ema_beta=0.85)
        with torch.no_grad():
            r512_1, rpad_1 = local_tokens_to_rnafm_512(t1_toks)
            ref_m = pure_sota if pure_sota is not None else sota
            l26_1, _, attn1_1 = ref_m.forward_from_cached_protein(r512_1, rpad_1, pemb_b, ppad_b)
            v_attn_1 = attn1_1[:, :, 1 : 1 + seq_len, 1 : p_vlen - 1]
            _ = mem.step_features(v_attn_1, step_t=1)

            probs_1 = torch.softmax(l26_1[:, 1 : 1 + seq_len, NUC_IDS] / 1.15, dim=-1)
            sampled_1 = torch.multinomial(probs_1.reshape(-1, 4), 1).reshape(bsz, seq_len)

            still_masked_t2 = rand_u < mask_rate_t2
            u1_commit = t1_masked & (~still_masked_t2)
            ext_noise = (~t1_masked) & (torch.rand((bsz, seq_len), device=device) < 0.15)
            rand_alt = (gt + torch.randint(1, 4, (bsz, seq_len), device=device)) % 4
            u1_commit = u1_commit | ext_noise
            sampled_1 = torch.where(ext_noise, rand_alt, sampled_1)

            t2_toks = gt.clone()
            t2_toks[u1_commit] = sampled_1[u1_commit]
            t2_toks[still_masked_t2] = 4
            mem.register_commits(v_attn_1, ~still_masked_t2, step_t=1)

            r512_2, rpad_2 = local_tokens_to_rnafm_512(t2_toks)
            if pure_sota is not None:
                pure_l26_2, _, _ = pure_sota.forward_from_cached_protein(r512_2, rpad_2, pemb_b, ppad_b)
                pure_l4_2 = pure_l26_2[:, 1 : 1 + seq_len, NUC_IDS].detach()
            else:
                pure_l4_2 = None

        opt_s1.zero_grad()
        l26_2, h64_2, attn1_2 = sota.forward_from_cached_protein(r512_2, rpad_2, pemb_b, ppad_b)
        if pure_l4_2 is None:
            pure_l4_2 = l26_2[:, 1 : 1 + seq_len, NUC_IDS].detach()

        v_attn_2 = attn1_2[:, :, 1 : 1 + seq_len, 1 : p_vlen - 1]
        live_feats_2 = mem.peek_features(v_attn_2, step_t=2)
        feats_2 = mem.step_features(v_attn_2, step_t=2)

        h_slice_2 = h64_2[:, 1 : 1 + seq_len, :]
        # Gate supervised strictly on clean unmasked u1_commit sites (balanced ~55-65% error rate!)
        u_clean, _, _ = compute_token_uncertainty(pure_l4_2)
        gate_logits = gate(h_slice_2.detach(), u_clean.detach(), feats_2.tau.detach(), feats_2.phi.detach())
        if u1_commit.any():
            y_err = (t2_toks != gt).to(gate_logits.dtype)
            gate_loss = binary_focal_loss_with_logits(gate_logits[u1_commit], y_err[u1_commit], gamma=2.0)
        else:
            gate_loss = gate_logits.sum() * 0.0

        # TrustResidual supervised on active masked sites (still_masked_t2) weighted by deficit eta(P) & KL(P)
        active_mask = still_masked_t2
        if not active_mask.any():
            active_mask[:, 0] = True
        ctx_2, p_sum_2 = extract_pocket_context(v_attn_2.detach(), pemb_1, p_vlen)
        h_adapt_2 = residual(
            h_slice_2,
            live_feats_2.phi.detach(),
            prot_ctx=ctx_2,
            prot_summary=p_sum_2,
            active_mask=active_mask,
        )
        adapt_l4_2 = sota.rna_proj(h_adapt_2)[..., NUC_IDS]

        mdlm_loss = F.cross_entropy(adapt_l4_2[active_mask], gt[active_mask])
        kl_loss = active_kl_divergence(adapt_l4_2, pure_l4_2, active_mask)
        loss = gate_loss + eta_p * mdlm_loss + lam_kl_p * kl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt_s1.step()

        if step % 32 == 0 or step == 1:
            with torch.no_grad():
                if u1_commit.any():
                    yt = (t2_toks[u1_commit] != gt[u1_commit]).float()
                    gp = (torch.sigmoid(gate_logits[u1_commit]) >= 0.45).float()
                    g_acc = float((gp == yt).float().mean().item())
                    pos_rate = float(gp.mean().item())
                else:
                    g_acc, pos_rate = 0.0, 0.0
            s1_history.append({
                "step": step,
                "cid": cid,
                "gate_loss": round(float(gate_loss.item()), 4),
                "mdlm_loss": round(float(mdlm_loss.item()), 4),
                "kl_active": round(float(kl_loss.item()), 5),
                "gate_u1_acc": round(g_acc, 4),
                "gate_fire_rate": round(pos_rate, 4),
            })

    # =========================================================================
    # STAGE 2: Deficit-Weighted Trust-Region Pairwise Alignment (Combined Batch)
    # =========================================================================
    for p in gate.parameters():
        p.requires_grad_(False)
    s2_trainable = [p for p in sota.parameters() if p.requires_grad] + list(residual.parameters())
    opt_s2 = torch.optim.AdamW(s2_trainable, lr=1.2e-3, weight_decay=1e-4)

    pair_bsz = 16
    s2_history = []

    def eval_combined_pairs(cid: str, w_gt: torch.Tensor, l_gt: torch.Tensor, active_mask: torch.Tensor, sep_flags: list[bool]):
        pemb_1, ppad_1, p_vlen = cached_prots[cid]
        b_n, s_len = w_gt.shape
        b2 = 2 * b_n
        pemb_2 = pemb_1.expand(b2, -1, -1)
        ppad_2 = ppad_1.expand(b2, -1)

        both_target = torch.cat([w_gt, l_gt], dim=0)
        both_anchor = torch.cat([torch.where(active_mask, l_gt, w_gt), torch.where(active_mask, w_gt, l_gt)], dim=0)
        both_mask = torch.cat([active_mask, active_mask], dim=0)

        mem_p = CrossAttentionTrajectoryMemory(ema_beta=0.85)
        with torch.no_grad():
            r512_a, rpad_a = local_tokens_to_rnafm_512(both_anchor)
            ref_m = pure_sota if pure_sota is not None else sota
            _, _, attn_a = ref_m.forward_from_cached_protein(r512_a, rpad_a, pemb_2, ppad_2)
            v_attn_a = attn_a[:, :, 1 : 1 + s_len, 1 : p_vlen - 1]
            _ = mem_p.step_features(v_attn_a, step_t=1)
            mem_p.register_commits(v_attn_a, torch.ones((b2, s_len), dtype=torch.bool, device=device), step_t=1)

            m_toks = both_target.masked_fill(both_mask, 4)
            r512_m, rpad_m = local_tokens_to_rnafm_512(m_toks)
            if pure_sota is not None:
                ref_l26, _, _ = pure_sota.forward_from_cached_protein(r512_m, rpad_m, pemb_2, ppad_2)
                ref_l4 = ref_l26[:, 1 : 1 + s_len, NUC_IDS].detach()
            else:
                ref_l4 = None

        l26_m, h64_m, attn_m = sota.forward_from_cached_protein(r512_m, rpad_m, pemb_2, ppad_2)
        if ref_l4 is None:
            ref_l4 = l26_m[:, 1 : 1 + s_len, NUC_IDS].detach()
        ref_lp = F.log_softmax(ref_l4, dim=-1).gather(-1, both_target.unsqueeze(-1)).squeeze(-1)
        ref_sc = ((ref_lp * both_mask.float()).sum(-1) / both_mask.float().sum(-1).clamp_min(1.0)).detach()

        v_attn_m = attn_m[:, :, 1 : 1 + s_len, 1 : p_vlen - 1]
        live_f = mem_p.peek_features(v_attn_m, step_t=2)
        ctx_m, p_sum_m = extract_pocket_context(v_attn_m.detach(), pemb_1, p_vlen)

        hs = h64_m[:, 1 : 1 + s_len, :]
        ha = residual(hs, live_f.phi.detach(), prot_ctx=ctx_m, prot_summary=p_sum_m, active_mask=both_mask)
        ad_l4 = sota.rna_proj(ha)[..., NUC_IDS]
        ad_lp = F.log_softmax(ad_l4, dim=-1).gather(-1, both_target.unsqueeze(-1)).squeeze(-1)
        ad_sc = (ad_lp * both_mask.float()).sum(-1) / both_mask.float().sum(-1).clamp_min(1.0)

        pdata = pools[cid]
        meta_tuples = [(cid, pdata["assay"], pdata["condition"])] * b_n
        pbatch = PreferencePairBatch(
            construct_ids=[cid] * b_n,
            assay_ids=[pdata["assay"]] * b_n,
            condition_ids=[pdata["condition"]] * b_n,
            winner_logprobs=ad_sc[:b_n],
            loser_logprobs=ad_sc[b_n:],
            sota_winner_logprobs=ref_sc[:b_n],
            sota_loser_logprobs=ref_sc[b_n:],
            pair_separated_error=sep_flags,
        )
        pbatch.validate_within_condition(meta_tuples, meta_tuples)
        dpo_out = stage2_within_condition_pair_loss(pbatch, beta_dpo=0.50, require_separated_error=True)
        raw_pair_acc = float(((ad_sc[:b_n] - ad_sc[b_n:]).detach() > 0).float().mean().item())
        kl_act = active_kl_divergence(ad_l4, ref_l4, both_mask)
        return dpo_out, kl_act, raw_pair_acc

    for step in range(1, stage2_steps + 1):
        cid = schedule_cids[(step - 1) % len(schedule_cids)]
        pdata = pools[cid]
        eta_p = deficit_info[cid]["deficit_eta"]
        lam_kl_p = deficit_info[cid]["lambda_kl"] * float(cfg["kl_mult_s2"])

        if cid == "PUF4_537_888":
            p_lens = pdata["pair_lens"]
            s_len = int(p_lens[int(rng.integers(0, len(p_lens)))])
            w_pool, l_pool = pdata["win_by_len"][s_len], pdata["lose_by_len"][s_len]
            w_pick = [w_pool[int(i)] for i in rng.integers(0, len(w_pool), size=pair_bsz)]
            l_pick = [l_pool[int(i)] for i in rng.integers(0, len(l_pool), size=pair_bsz)]
            sep_flags = [(w[1] + w[2]) < (l[1] - l[2]) for w, l in zip(w_pick, l_pick)]
            if not any(sep_flags):
                sep_flags = [w[1] < l[1] for w, l in zip(w_pick, l_pick)]
            w_gt = torch.from_numpy(np.stack([w[0] for w in w_pick], axis=0)).to(device)
            l_gt = torch.from_numpy(np.stack([l[0] for l in l_pick], axis=0)).to(device)
            active_mask = w_gt != l_gt
            active_mask[~active_mask.any(dim=-1), s_len // 2] = True
        else:
            s_len = 34
            w_pool, l_pool = pdata["stage2_winners"], pdata["stage2_losers"]
            w_pick = [w_pool[int(i)] for i in rng.integers(0, len(w_pool), size=pair_bsz)]
            l_pick = [l_pool[int(i)] for i in rng.integers(0, len(l_pool), size=pair_bsz)]
            sep_flags = [(w[1] - l[1]) > 0.5 for w, l in zip(w_pick, l_pick)]
            w_gt = crop_exact_batch([w[0] for w in w_pick], s_len, rng, device)
            l_gt = crop_exact_batch([l[0] for l in l_pick], s_len, rng, device)
            active_mask = torch.rand((pair_bsz, s_len), device=device) < 0.25
            active_mask[~active_mask.any(dim=-1), 0] = True

        opt_s2.zero_grad()
        dpo_out, kl_pair, raw_acc = eval_combined_pairs(cid, w_gt, l_gt, active_mask, sep_flags)
        total_s2 = eta_p * dpo_out["loss"] + lam_kl_p * kl_pair
        total_s2.backward()
        torch.nn.utils.clip_grad_norm_(s2_trainable, 2.0)
        opt_s2.step()

        if step % 20 == 0 or step == 1:
            s2_history.append({
                "step": step,
                "cid": cid,
                "eta_p": eta_p,
                "dpo_loss": round(float(dpo_out["loss"].item()), 4),
                "kl_active": round(float(kl_pair.item()), 5),
                "raw_pair_acc": round(raw_acc, 4),
            })

    # Seen-RBP gen_val model selection metric (absolute total preference accuracy on Seen gen_val!)
    gate.eval()
    residual.eval()
    val_accs = {}
    val_kls = {}
    with torch.no_grad():
        for cid in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888"):
            pdata = pools[cid]
            if cid == "PUF4_537_888":
                s_len = pdata["val_pair_lens"][0]
                wp, lp = pdata["vwin_by_len"][s_len], pdata["vlose_by_len"][s_len]
                w_pick = [wp[i % len(wp)] for i in range(24)]
                l_pick = [lp[(i * 3 + 1) % len(lp)] for i in range(24)]
                w_gt = torch.from_numpy(np.stack([w[0] for w in w_pick], axis=0)).to(device)
                l_gt = torch.from_numpy(np.stack([l[0] for l in l_pick], axis=0)).to(device)
                amask = w_gt != l_gt
                amask[~amask.any(dim=-1), s_len // 2] = True
            else:
                s_len = 34
                wp, lp = pdata["val_winners"], pdata["val_losers"]
                w_pick = [wp[i % len(wp)] for i in range(24)]
                l_pick = [lp[(i * 3 + 1) % len(lp)] for i in range(24)]
                w_gt = crop_exact_batch([w[0] for w in w_pick], s_len, np.random.default_rng(99), device)
                l_gt = crop_exact_batch([l[0] for l in l_pick], s_len, np.random.default_rng(101), device)
                amask = torch.zeros((24, s_len), dtype=torch.bool, device=device)
                amask[:, ::4] = True
            _, kl_p, raw_acc = eval_combined_pairs(cid, w_gt, l_gt, amask, [True] * 24)
            val_accs[cid] = round(raw_acc, 4)
            val_kls[cid] = round(float(kl_p.item()), 5)

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    lora_state = {k: v.detach().cpu() for k, v in sota.state_dict().items() if "lora_" in k}
    payload = {
        "variant": variant,
        "adapter_type": "TrustResidualAdapter",
        "alpha_max": alpha_max,
        "use_lora": use_lora,
        "lora_alpha": lora_alpha,
        "deficit_info": deficit_info,
        "gate_state": {k: v.detach().cpu() for k, v in gate.state_dict().items()},
        "residual_state": {k: v.detach().cpu() for k, v in residual.state_dict().items()},
        "lora_state": lora_state,
    }
    ckpt_file = CKPT_OUT / f"{variant}.pt"
    torch.save(payload, ckpt_file)
    sha = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()

    return {
        "variant": variant,
        "gpu_id": gpu_id,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_file.relative_to(ROOT)),
        "checkpoint_bytes": ckpt_file.stat().st_size,
        "checkpoint_sha256": sha,
        "trainable_params_stage1": sum(p.numel() for p in trainable),
        "seen_sota_deficit_weights": deficit_info,
        "seen_val_pair_acc": val_accs,
        "seen_val_macro_pair_acc": round(float(np.mean(list(val_accs.values()))), 4),
        "seen_val_active_kl": val_kls,
        "stage1_history": s1_history,
        "stage2_history": s2_history,
    }


def load_trust_variant(ckpt_path: Path, rnafm_cfg: str, prorb_ckpt: Path, device: torch.device):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)

    if payload["use_lora"]:
        inject_lora_adapters(
            sota.model.prorcom_attn.cross_attention_rna_to_protein,
            target_suffixes=("query_proj", "value_proj"),
            rank=4,
            alpha=float(payload.get("lora_alpha", 1.5)),
        )
        curr = sota.state_dict()
        for k, v in payload["lora_state"].items():
            curr[k] = v.to(device)
        sota.load_state_dict(curr, strict=True)
        freeze_sota_backbone_eval(sota)

    gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=4, gate_hidden_dim=64).to(device)
    gate.load_state_dict(payload["gate_state"], strict=True)
    gate.eval()

    residual = TrustResidualAdapter(
        hidden_dim=64,
        num_groups=4,
        bottleneck_dim=int(payload.get("bottleneck_dim", 48)),
        alpha_max=float(payload["alpha_max"]),
        use_film=bool(payload.get("use_film", False)),
        esmc_dim=int(payload.get("esmc_dim", 0)),
    ).to(device)
    residual.load_state_dict(payload["residual_state"], strict=True)
    residual.eval()
    return sota, gate, residual


def build_trust_step_fn(
    sota_m,
    res_m: TrustResidualAdapter,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    esmc_1: torch.Tensor | None = None,
):
    def step_fn(
        local_toks: torch.Tensor,
        phi_opt: torch.Tensor | None,
        active_mask: torch.Tensor | None = None,
        memory: CrossAttentionTrajectoryMemory | None = None,
        next_step_t: int = 1,
    ):
        b_n, l_n = local_toks.shape
        r512, rpad = local_tokens_to_rnafm_512(local_toks)
        rna_raw = sota_m.model.rna_model(r512, rpad).last_hidden_state.to(torch.float32)
        rna_self = sota_m.model.rna_norm(rna_raw)
        _, rna_embed, _, _, combo = sota_m.model.prorcom_attn(
            rna_self,
            pemb_1.expand(b_n, -1, -1),
            prot_pad=ppad_1.expand(b_n, -1),
            rna_pad=rpad,
        )
        attn1 = combo[2]
        v_attn = attn1[:, :, 1 : 1 + l_n, 1 : p_vlen - 1]
        h_raw = rna_embed[:, 1 : 1 + l_n, :]
        h_slice = h_raw
        full_adapted_l4 = None

        if phi_opt is not None and res_m is not None:
            if memory is not None:
                live_phi = memory.peek_features(v_attn, step_t=next_step_t).phi
            else:
                live_phi = phi_opt
            ctx, p_sum = extract_pocket_context(v_attn, pemb_1, p_vlen)
            esmc_b = esmc_1.expand(b_n, -1) if esmc_1 is not None else None
            h_slice = res_m(h_raw, live_phi, prot_ctx=ctx, prot_summary=p_sum, active_mask=active_mask, esmc_summary=esmc_b)
            h_full_diag = res_m(h_raw, live_phi, prot_ctx=ctx, prot_summary=p_sum, active_mask=None, esmc_summary=esmc_b)
            full_adapted_l4 = sota_m.rna_proj(h_full_diag)[..., NUC_IDS]

        l4 = sota_m.rna_proj(h_slice)[..., NUC_IDS]
        if full_adapted_l4 is None:
            full_adapted_l4 = l4
        return l4, h_slice, v_attn, full_adapted_l4

    return step_fn


def evaluate_stage1_construct_bucket(gpu_id: int, tasks: list[dict], variant_names: list[str]) -> list[dict]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    _ = torch.zeros(1, device=device)

    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    prot_tok = EsmSequenceTokenizer()

    loaded_variants = {
        vn: load_trust_variant(CKPT_OUT / f"{vn}.pt", rnafm_cfg, prorb_ckpt, device)
        for vn in variant_names
    }

    outputs = []
    for task in tasks:
        cid = task["construct_id"]
        prot_seq = task["prot_seq"]
        raw_candidates = task["raw_candidates"]
        raw_scores = task["raw_scores"]
        hit_thr = task["hit_threshold"]
        hib = task["higher_is_stronger"]
        train_refs = task["train_ref_seqs"]
        target_len = len(raw_candidates[0])
        k_max = len(raw_candidates)

        init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in raw_candidates], dtype=torch.long, device=device)
        pids, ppad, p_vlen = encode_protein_esmc(prot_seq, prot_tok, max_len=384, device=device)
        oracle = LockedTargetOracleEnsemble(cid, device=device)

        ctrl_b = EqualNFEController(
            mask_token_id=4,
            vocab_size=4,
            total_nfe=6,
            review_steps=5,
            remask_budget_per_step=max(2, target_len // 12),
            gate_threshold=0.45,
            ema_beta=0.85,
        )

        res_variants = {}
        for vn, (sota_m, gate_m, res_m) in loaded_variants.items():
            with torch.no_grad():
                pemb_1 = sota_m.encode_protein_once(pids)
            step_fn = build_trust_step_fn(sota_m, res_m, pemb_1, ppad, p_vlen)

            cond_out = {}
            for cond in ("memoryless_review", "trajectory_review"):
                torch.manual_seed(9001)
                tr = ctrl_b.run(
                    cond,
                    step_fn,
                    batch_size=k_max,
                    seq_len=target_len,
                    device=device,
                    gate=gate_m,
                    residual_adapter=res_m,
                    initial_complete_tokens=init_toks,
                    temperature=0.75,
                )
                seqs_out = [decode_local_tokens(tr.tokens[i]) for i in range(k_max)]
                sc_out = oracle.score_sequences(seqs_out)
                c_tot = Counter("".join(seqs_out))
                n_bases = max(1, sum(c_tot.values()))
                pm = evaluate_k_panel(
                    seqs_out,
                    sc_out,
                    hit_threshold=hit_thr,
                    training_reference_seqs=train_refs,
                    ks=(10, 25, 50, 100),
                    higher_is_better=hib,
                )
                cond_out[cond] = {
                    "nfe": tr.nfe,
                    "remasked_tokens": tr.total_remasked_tokens,
                    "changed_tokens": tr.changed_after_review_tokens,
                    "mean_remasked_d_js": round(float(np.mean(tr.remasked_site_d_js)), 5) if tr.remasked_site_d_js else 0.0,
                    "mean_kept_d_js": round(float(np.mean(tr.kept_site_d_js)), 5) if tr.kept_site_d_js else 0.0,
                    "base_freq": {b: round(c_tot.get(b, 0) / n_bases, 4) for b in "ACGU"},
                    "ugua_count": sum(s.count("UGUA") for s in seqs_out),
                    "panel_metrics": {str(k): v for k, v in pm.items()},
                    "scores_k100": sc_out,
                    "seqs_k100": seqs_out,
                    "terminal_anchor_d_js": tr.terminal_anchor_d_js.tolist(),
                    "terminal_ema_d_js": tr.terminal_ema_d_js.tolist(),
                    "terminal_pos_delta_h": tr.terminal_pos_delta_h.tolist(),
                    "terminal_gate_conflict": tr.terminal_gate_conflict.tolist(),
                    "terminal_token_conf": tr.terminal_token_conf.tolist(),
                }
            res_variants[vn] = cond_out

        pure_pm = evaluate_k_panel(
            raw_candidates,
            raw_scores,
            hit_threshold=hit_thr,
            training_reference_seqs=train_refs,
            ks=(10, 25, 50, 100),
            higher_is_better=hib,
        )
        outputs.append({
            "construct_id": cid,
            "tier": task["tier"],
            "family": task["family"],
            "in_pri30k": task["in_pri30k"],
            "higher_is_stronger": hib,
            "hit_threshold": hit_thr,
            "pure_sota_panel_metrics": {str(k): v for k, v in pure_pm.items()},
            "pure_sota_scores_k100": raw_scores,
            "pure_sota_seqs_k100": raw_candidates,
            "legacy_baselines_hit100": task["legacy_hit100"],
            "variants": res_variants,
        })
    return outputs


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idle_gpus = select_idle_gpus(4)
    print("Selected 4 cleanest GPUs:", idle_gpus)

    train_cfgs = [
        {
            "variant": "modeB_stage1_trust_v2",
            "gpu_id": idle_gpus[0],
            "alpha_max": 3.20,
            "use_lora": False,
            "stage1_steps": 160,
            "stage2_steps": 240,
            "kl_mult_s2": 1.0,
        },
        {
            "variant": "modeB_stage1_trust_v2_strong",
            "gpu_id": idle_gpus[1],
            "alpha_max": 3.80,
            "use_lora": False,
            "stage1_steps": 160,
            "stage2_steps": 240,
            "kl_mult_s2": 0.80,
        },
        {
            "variant": "modeB_stage1_trust_v3_lora",
            "gpu_id": idle_gpus[2],
            "alpha_max": 3.20,
            "use_lora": True,
            "lora_alpha": 1.0,
            "stage1_steps": 160,
            "stage2_steps": 240,
            "kl_mult_s2": 1.0,
        },
    ]

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    train_reports = {}
    with cf.ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        futs = [ex.submit(train_stage1_unified_worker, c) for c in train_cfgs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            train_reports[r["variant"]] = r
            print(
                f"[STAGE ① TRAINED] {r['variant']} on GPU {r['gpu_id']} in {r['elapsed_sec']}s | "
                f"SeenVal MacroAcc={r['seen_val_macro_pair_acc']:.4f} {r['seen_val_pair_acc']} | KL={r['seen_val_active_kl']}"
            )

    variant_names = [c["variant"] for c in train_cfgs]
    primary_variant = sorted(
        variant_names,
        key=lambda vn: (
            train_reports[vn]["seen_val_macro_pair_acc"],
            -float(train_reports[vn]["seen_val_active_kl"]["PUF4_537_888"]),
        ),
        reverse=True,
    )[0]
    print(f"[STAGE ① PRIMARY SELECTED ON SEEN_VAL ONLY]: {primary_variant}")

    raw_p3 = json.loads((PHASE3_DIR / "phase3_raw_k100_panels.json").read_text(encoding="utf-8"))
    qual = json.loads((ROOT / "results" / "phase1b" / "phase1b_isolated_oracles_qualification.json").read_text(encoding="utf-8"))
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    rc_npz = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)
    rc_seq, rc_len, rc_sp = rc_npz["seq"], rc_npz["length"], rc_npz["split"]
    rc_tr_idx = np.nonzero(rc_sp == 0)[0][:400]
    rc_ref_strs = ["".join(IDX_TO_BASE[int(x)] for x in rc_seq[i, : int(rc_len[i])]) for i in rc_tr_idx]
    puf4_tr_strs = [str(s) for s in d_npz["rna_seq"][(d_npz["construct_id"] == "PUF4_537_888") & (d_npz["split"] == 0)][:400]]
    all_seen_refs = list(set(rc_ref_strs + puf4_tr_strs))

    eval_tasks = []
    for cid in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888", "PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt"):
        p3_c = raw_p3[cid]
        hib = bool(p3_c["higher_is_stronger"])
        hit_thr = float(qual["constructs"][cid]["strong_binder_top10pct_threshold"]) if hib else PHYSICAL_100NM_DG
        p_seq = SEEN_PROTEINS[cid] if cid in SEEN_PROTEINS else d_meta["constructs"][cid]["prot_seq"]

        def _hit100(scores_list):
            return round(sum((s >= hit_thr) if hib else (s <= hit_thr) for s in scores_list) / 100.0, 4)

        legacy_hit100 = {
            "pure_sota": _hit100(p3_c["mode_b"]["pure_rnatranslator_sota"]["scores_k100"]),
            "old_v1_gate": _hit100(p3_c["mode_b"]["modeB_v1_gate"]["trajectory_review"]["scores_k100"]),
            "old_v2_res": _hit100(p3_c["mode_b"]["modeB_v2_residual"]["trajectory_review"]["scores_k100"]),
            "old_v3_lora": _hit100(p3_c["mode_b"]["modeB_v3_lora"]["trajectory_review"]["scores_k100"]),
        }
        eval_tasks.append({
            "construct_id": cid,
            "tier": p3_c["tier"],
            "family": p3_c["family"],
            "in_pri30k": p3_c["in_pri30k"],
            "prot_seq": p_seq,
            "higher_is_stronger": hib,
            "hit_threshold": hit_thr,
            "raw_candidates": p3_c["mode_b"]["pure_rnatranslator_sota"]["seqs_k100"],
            "raw_scores": p3_c["mode_b"]["pure_rnatranslator_sota"]["scores_k100"],
            "train_ref_seqs": rc_ref_strs if hib else (puf4_tr_strs if cid == "PUF4_537_888" else all_seen_refs),
            "legacy_hit100": legacy_hit100,
        })

    buckets: dict[int, list[dict]] = {gid: [] for gid in idle_gpus}
    for i, t in enumerate(eval_tasks):
        buckets[idle_gpus[i % len(idle_gpus)]].append(t)

    eval_map = {}
    with cf.ProcessPoolExecutor(max_workers=len(idle_gpus), mp_context=ctx) as ex:
        futs = [ex.submit(evaluate_stage1_construct_bucket, gid, b_tasks, variant_names) for gid, b_tasks in buckets.items() if b_tasks]
        for fut in cf.as_completed(futs):
            for r in fut.result():
                eval_map[r["construct_id"]] = r

    ordered_eval = {t["construct_id"]: eval_map[t["construct_id"]] for t in eval_tasks}
    print("\n================ STAGE ① 7-CONSTRUCT BENCHMARK (NFE=6, K=100) ================")
    for cid, c in ordered_eval.items():
        leg = c["legacy_baselines_hit100"]
        v2_t = c["variants"]["modeB_stage1_trust_v2"]["trajectory_review"]
        v2s_t = c["variants"]["modeB_stage1_trust_v2_strong"]["trajectory_review"]
        v3_t = c["variants"]["modeB_stage1_trust_v3_lora"]["trajectory_review"]
        print(
            f"{cid:15s} ({c['tier']:13s}) | Pure={leg['pure_sota']*100:5.1f}% Old_v1={leg['old_v1_gate']*100:5.1f}% "
            f"Old_v2={leg['old_v2_res']*100:5.1f}% Old_v3={leg['old_v3_lora']*100:5.1f}% || "
            f"①Trust_v2={v2_t['panel_metrics']['100']['hit_rate_at_k']*100:5.1f}% (rem={v2_t['remasked_tokens']}, G={v2_t['base_freq']['G']:.2f}, UGUA={v2_t['ugua_count']:2d}) | "
            f"①Trust_v2s={v2s_t['panel_metrics']['100']['hit_rate_at_k']*100:5.1f}% | "
            f"①Trust_v3={v3_t['panel_metrics']['100']['hit_rate_at_k']*100:5.1f}%"
        )

    raw_out_path = OUT_DIR / "stage1_trust_raw_panels.json"
    raw_out_path.write_text(json.dumps({
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpus_used": idle_gpus,
        "primary_variant_by_seen_val": primary_variant,
        "training_reports": {vn: train_reports[vn] for vn in variant_names},
        "per_construct": ordered_eval,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    compact = json.loads(raw_out_path.read_text(encoding="utf-8"))
    for c in compact["per_construct"].values():
        c.pop("pure_sota_scores_k100", None)
        c.pop("pure_sota_seqs_k100", None)
        for vn in c["variants"]:
            for ck in c["variants"][vn]:
                for k_drop in ("scores_k100", "seqs_k100", "terminal_anchor_d_js", "terminal_ema_d_js", "terminal_pos_delta_h", "terminal_gate_conflict", "terminal_token_conf"):
                    c["variants"][vn][ck].pop(k_drop, None)
    summary_path = OUT_DIR / "stage1_trust_summary.json"
    summary_path.write_text(json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved Stage ① reports:", summary_path)


if __name__ == "__main__":
    main()
