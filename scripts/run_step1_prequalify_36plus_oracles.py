#!/usr/bin/env python3
"""
Step 1D: Train & Strictly Prequalify >= 36 Isolated 3-Seed Target Specificity Oracles across 4 x RTX A5000 GPUs.

Enforces:
  - Approved GPUs only: 0, 1, 2, 3 (`CUDA_VISIBLE_DEVICES=0,1,2,3`)
  - Exact reuse & full metric audit of the 7 locked `v1` phase1b checkpoints (`ELAVL1_HuR`, `SRSF1`, `PUF4_537_888`,
    `PUM1_828_1176`, `PUM2_706_1059`, `PUM1_MUT3_1`, `NELFE_70nt`)
  - Strict zero-leakage `oracle_train` (split 1/2) -> `oracle_qual_test` (split 3) evaluation
  - Platt calibration (`oracle_val` -> `oracle_qual_test` ECE & Brier Score) for AFK P_cal foundation
  - Gate thresholds: Spearman rho >= 0.50, AUROC >= 0.78, Specificity >= 0.85, 3-seed unanimous >= 0.80, N_neg >= 200
    (`NELFE_70nt` retained & explicitly flagged per v1.0.4 N_neg=6 continuous-score caveat)
  - Verifies within-assay family permutation counts > 1,000,000 on qualified `RNAcompete` and `ENCODE_RBNS` targets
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
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
RNA_PBL = Path(os.environ.get("RNA_PBL_ROOT", str(Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1]))) / "external" / "rna_pbl")))
PAN_DIR = ROOT / "datasets" / "panrbp_v2"
V1_ORACLE_DIR = ROOT / "results" / "phase1b" / "locked_oracles"
OUT_DIR = ROOT / "results" / "trackA_step1_panrbp300"
ORACLE_OUT_DIR = OUT_DIR / "locked_oracles_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ORACLE_OUT_DIR.mkdir(parents=True, exist_ok=True)

PHYSICAL_100NM_DG = -9.675  # ~80.9 nM at 25 C (PanRBP-300 unified threshold; cf. -9.5497 kcal/mol = 100 nM on PanStruct-83, Supp. Sec. S1)

# Curated candidate evaluation constructs across Tier 1, Tier 2A, Tier 2B, and Tier 3 (preserving v1 + diverse families & clans)
CURATED_CANDIDATES = [
    # --- v1 Original 7 ---
    "ELAVL1_HuR", "SRSF1", "PUF4_537_888",
    "PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1",
    "NELFE_70nt",
    # --- Tier 1 Seen RBPs (RNAcompete + ENCODE_RBNS) ---
    "HNRNPA1_RNCMPT00022", "HNRNPC_RNCMPT00025", "HNRNPL_RNCMPT00027",
    "SRSF2_RNCMPT00072", "U2AF2_RNCMPT00079", "SNRPA_RNCMPT00071",
    "PCBP1_RNCMPT00186", "KHDRBS1_RNCMPT00169", "TIA1_RNCMPT00077",
    "QKI_RNCMPT00047", "ZC3H10_RNCMPT00085",
    "SNRPA_RBNS", "ZC3H10_RBNS", "HNRNPC_RBNS", "PCBP1_RBNS", "HNRNPL_RBNS",
    # --- Tier 2A Unseen Parent Proteins within Seen Clans (RNAcompete) ---
    "RBMS1_RNCMPT00152", "CPEB4_RNCMPT00158", "RBM24_RNCMPT00184", "PABPC4_RNCMPT00043",
    "KHDRBS2_RNCMPT00185", "PCBP3_RNCMPT00215", "ANKHD1_RNCMPT00002", "SF1_RNCMPT00065",
    "MEX-5_RNCMPT00039", "ZC3H14_RNCMPT00086", "PUM_RNCMPT00046",
    # --- Tier 2A Unseen Parent Proteins within Seen Clans (ENCODE_RBNS) ---
    "RBFOX3_RBNS", "RBM11_RBNS", "TRNAU1AP_RBNS", "DAZ3_RBNS", "RBM24_RBNS", "ESRP1_RBNS",
    "NOVA1_RBNS", "KHDRBS2_RBNS", "SF1_RBNS",
    "ZFP36L1_RBNS", "ZFP36L2_RBNS", "PPP1R10_RBNS", "PUM1_RBNS",
    # --- Tier 2B Cross-Assay Same-Protein Transfer ---
    "PCBP2_RBNS", "HNRNPK_RBNS",
    # --- Tier 3 Held-Out Clans (FT-ClanExcluded: CSD, SAM, RanBP2_ZnF, S1_PUA_THUMP_EXO, ROQ, TROVE, AKAP95_ZnF, SAP_XRN) ---
    "VTS1P_RNCMPT00111", "SAMD4A_RNCMPT00063",
    "YBX1_RNCMPT00083", "YBX2_RNCMPT00084", "LIN28A_RNCMPT00036",
    "RBM5_RNCMPT00055", "EIF-2ALPHA_RNCMPT00273",
    "CSDE1_RBNS", "LIN28B_RBNS", "YBX2_RBNS",
    "THUMPD1_RBNS", "EXOSC4_RBNS", "EIF3D_RBNS",
    "XRN2_RBNS", "SAFB2_RBNS",
    "RC3H1_RBNS", "RBM5_RBNS", "ZNF326_RBNS", "TROVE2_RBNS",
    # --- Delta Top-Up: Newly Promoted RNAcompete Tier 2A + Untested High-Signal RNAcompete & ENCODE_RBNS ---
    "MUB_RNCMPT00137", "CG11360_RNCMPT00129", "HOW_RNCMPT00118",
    "CG2950_RNCMPT00007", "NAB2P_RNCMPT00042", "HRP1P_RNCMPT00031",
    "PUM_RNCMPT00101", "PUM_RNCMPT00103", "RBM24_RNCMPT00285", "VTS1P_RNCMPT00082",
    "MBNL1_RBNS", "FUS_RBNS",
    "EWSR1_RBNS", "AKAP8L_RBNS", "NSUN2_RBNS", "XRCC6_RBNS", "ZRANB2_RBNS",
]


class VariableLengthRNASpecificityNet(nn.Module):
    """Exact same architecture as `run_phase1b_isolated_oracles.py` for full backward compatibility."""

    def __init__(self, hidden_ch: int = 64, gru_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        kernels = (4, 6, 8, 10, 14)
        self.convs = nn.ModuleList([nn.Conv1d(4, hidden_ch, kernel_size=k, padding=k // 2) for k in kernels])
        conv_total = hidden_ch * len(kernels)
        self.norm = nn.LayerNorm(conv_total)
        self.gru = nn.GRU(conv_total, gru_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        feat_dim = conv_total + 2 * gru_dim
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 3),
            nn.Linear(feat_dim * 3, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, one_hot: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m_f = mask.unsqueeze(-1).to(one_hot.dtype)
        x = (one_hot * m_f).transpose(1, 2)
        L = one_hot.shape[1]
        c_outs = [F.silu(conv(x))[..., :L] for conv in self.convs]
        c_cat = torch.cat(c_outs, dim=1).transpose(1, 2)
        c_cat = self.norm(c_cat) * m_f
        g_out, _ = self.gru(c_cat)
        g_out = g_out * m_f
        h = torch.cat([c_cat, g_out], dim=-1)
        neg_inf = torch.full_like(h, -1e4)
        h_masked = torch.where(mask.unsqueeze(-1), h, neg_inf)
        pool_max = h_masked.max(dim=1).values
        pool_lse = torch.logsumexp(h_masked, dim=1) - torch.log(m_f.sum(dim=1).clamp_min(1.0))
        pool_mean = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        pooled = torch.cat([pool_max, pool_lse, pool_mean], dim=-1)
        return self.head(pooled).squeeze(-1)


def exact_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    pos = y_bin == 1
    n_pos = int(pos.sum())
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(scores, dtype=np.float64)
    sorted_s = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def compute_ece_and_brier(probs: np.ndarray, y_bin: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    brier = float(np.mean((probs - y_bin) ** 2))
    ece = 0.0
    n = len(y_bin)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        if b == n_bins - 1:
            m = (probs >= lo) & (probs <= hi)
        else:
            m = (probs >= lo) & (probs < hi)
        if m.any():
            acc = float(y_bin[m].mean())
            conf = float(probs[m].mean())
            ece += (float(m.sum()) / n) * abs(acc - conf)
    return float(ece), float(brier)


def fit_platt(scores_val: np.ndarray, y_bin_val: np.ndarray) -> tuple[float, float]:
    if y_bin_val.sum() < 5 or (len(y_bin_val) - y_bin_val.sum()) < 5:
        return 1.0, 0.0
    mu = float(scores_val.mean())
    sd = max(1e-4, float(scores_val.std()))
    z = (scores_val - mu) / sd

    def nll(params):
        a, b = params
        logits = a * z + b
        logits = np.clip(logits, -30.0, 30.0)
        return float(np.mean(np.log1p(np.exp(logits)) - y_bin_val * logits) + 1e-4 * (a**2 + b**2))

    res = minimize(nll, x0=[1.0, -2.0], method="BFGS")
    a, b = float(res.x[0]), float(res.x[1])
    return a, b


def to_gpu_tensors(seq_mat: np.ndarray, len_vec: np.ndarray, y_vec: np.ndarray, device: torch.device):
    n, max_l = seq_mat.shape
    oh = torch.zeros((n, max_l, 4), dtype=torch.float32)
    mask = torch.zeros((n, max_l), dtype=torch.bool)
    seq_t = torch.from_numpy(seq_mat.astype(np.int64))
    len_t = torch.from_numpy(len_vec.astype(np.int64))
    for j in range(max_l):
        valid = j < len_t
        mask[:, j] = valid
        idx_j = seq_t[valid, j]
        oh[valid, j, idx_j] = 1.0
    return oh.to(device), mask.to(device), torch.from_numpy(y_vec.astype(np.float32)).to(device)


def worker_train_and_eval(task: dict) -> dict:
    cid = task["construct_id"]
    gpu_id = task["gpu_id"]
    higher_is_stronger = task["higher_is_stronger"]
    use_v1_ckpt = task["use_v1_ckpt"]

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    oh_tr, m_tr, y_tr_t = to_gpu_tensors(task["tr_seq"], task["tr_len"], task["tr_y"], device)
    oh_te, m_te, _ = to_gpu_tensors(task["te_seq"], task["te_len"], task["te_y"], device)
    y_te = task["te_y"].astype(np.float64)
    y_tr = task["tr_y"].astype(np.float64)

    n_tr = len(y_tr)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    n_val = max(80, int(0.10 * n_tr))
    val_idx = torch.from_numpy(perm[:n_val]).to(device)
    sub_idx = torch.from_numpy(perm[n_val:]).to(device)
    y_val_np = y_tr[perm[:n_val]]

    seed_test_preds = []
    seed_val_preds = []
    ckpt_records = []

    bsz = 256 if (n_tr - n_val) > 5000 else 128
    epochs = 22 if (n_tr - n_val) > 10000 else 30

    for seed in (11, 22, 33):
        out_ckpt = ORACLE_OUT_DIR / f"{cid}_seed{seed}.pt"
        v1_ckpt = V1_ORACLE_DIR / f"{cid}_seed{seed}.pt"
        if use_v1_ckpt and v1_ckpt.exists():
            shutil.copyfile(v1_ckpt, out_ckpt)
            model = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
            state = torch.load(out_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state)
            best_val_rho = float("nan")
        else:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_val_rho = -2.0
            best_state = None
            n_sub = len(sub_idx)

            for _ in range(epochs):
                model.train()
                rp = sub_idx[torch.randperm(n_sub, device=device)]
                for start in range(0, n_sub, bsz):
                    bi = rp[start : start + bsz]
                    opt.zero_grad(set_to_none=True)
                    pred = model(oh_tr[bi], m_tr[bi])
                    yb = y_tr_t[bi]
                    loss_reg = F.smooth_l1_loss(pred, yb, beta=0.25)
                    if len(yb) >= 8:
                        half = len(yb) // 2
                        dy = yb[:half] - yb[half : 2 * half]
                        dp = pred[:half] - pred[half : 2 * half]
                        valid_p = dy.abs() > 0.15
                        if valid_p.any():
                            loss_rank = F.softplus(-torch.sign(dy[valid_p]) * dp[valid_p] * 2.0).mean()
                        else:
                            loss_rank = loss_reg * 0.0
                    else:
                        loss_rank = loss_reg * 0.0
                    (loss_reg + 0.35 * loss_rank).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    vp = model(oh_tr[val_idx], m_tr[val_idx]).detach().cpu().numpy()
                rho = float(spearmanr(y_val_np, vp).statistic)
                if math.isfinite(rho) and rho > best_val_rho:
                    best_val_rho = rho
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

            assert best_state is not None
            torch.save(best_state, out_ckpt)
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        sha = hashlib.sha256(out_ckpt.read_bytes()).hexdigest()
        ckpt_records.append({
            "seed": seed,
            "path": str(out_ckpt.relative_to(ROOT)),
            "sha256": sha,
            "val_spearman": None if math.isnan(best_val_rho) else round(best_val_rho, 4),
        })

        model.eval()
        with torch.no_grad():
            tp = []
            for s0 in range(0, len(y_te), 1024):
                tp.append(model(oh_te[s0 : s0 + 1024], m_te[s0 : s0 + 1024]).cpu().numpy())
            vp_list = []
            for s0 in range(0, len(val_idx), 1024):
                bi = val_idx[s0 : s0 + 1024]
                vp_list.append(model(oh_tr[bi], m_tr[bi]).cpu().numpy())
        seed_test_preds.append(np.concatenate(tp))
        seed_val_preds.append(np.concatenate(vp_list))

    # Orientation: higher score = stronger predicted binding when evaluating AUROC/Platt
    raw_sign = 1.0 if higher_is_stronger else -1.0
    ens_pred_raw = np.mean(np.stack(seed_test_preds, axis=0), axis=0)
    ens_val_raw = np.mean(np.stack(seed_val_preds, axis=0), axis=0)

    sp_stat = float(spearmanr(y_te, ens_pred_raw).statistic)
    pr_stat = float(pearsonr(y_te, ens_pred_raw).statistic)

    # Cutoffs: for direct physical Kd/deltaG targets check both top-10% (PUF4, PUM1, PUM2, PUM1_MUT3_1, NELFE) AND physical 100nM (-9.675)
    use_phys_100nm = (not higher_is_stronger)
    phys_cut = PHYSICAL_100NM_DG
    decile_cut = float(np.quantile(y_te, 0.90 if higher_is_stronger else 0.10))
    primary_cut = phys_cut if (use_phys_100nm and int((y_te > phys_cut).sum()) >= 100) else decile_cut

    y_bin_te = (y_te >= primary_cut).astype(np.int32) if higher_is_stronger else (y_te <= primary_cut).astype(np.int32)
    y_bin_val = (y_val_np >= float(np.quantile(y_val_np, 0.90))).astype(np.int32) if higher_is_stronger else (y_val_np <= float(np.quantile(y_val_np, 0.10))).astype(np.int32)

    n_neg = int((y_bin_te == 0).sum())
    n_pos = int((y_bin_te == 1).sum())
    auc = exact_auroc(y_bin_te, raw_sign * ens_pred_raw)

    # Predicted threshold pass vs experimental binary ground truth
    pred_bins = [(p >= primary_cut) if higher_is_stronger else (p <= primary_cut) for p in seed_test_preds]
    ens_pos_call = (ens_pred_raw >= primary_cut) if higher_is_stronger else (ens_pred_raw <= primary_cut)
    tp_cnt = int((ens_pos_call & (y_bin_te == 1)).sum())
    fp_cnt = int((ens_pos_call & (y_bin_te == 0)).sum())
    tn_cnt = int(((~ens_pos_call) & (y_bin_te == 0)).sum())
    ppv = float(tp_cnt / max(1, tp_cnt + fp_cnt))
    spec = float(tn_cnt / max(1, tn_cnt + fp_cnt))
    unanimous = float(np.mean((pred_bins[0] == pred_bins[1]) & (pred_bins[1] == pred_bins[2])))

    # Platt calibration on val -> evaluated on disjoint test top-10%
    a_p, b_p = fit_platt(raw_sign * ens_val_raw, y_bin_val)
    mu_v = float((raw_sign * ens_val_raw).mean())
    sd_v = max(1e-4, float((raw_sign * ens_val_raw).std()))
    z_te = ((raw_sign * ens_pred_raw) - mu_v) / sd_v
    probs_te = 1.0 / (1.0 + np.exp(-np.clip(a_p * z_te + b_p, -30.0, 30.0)))
    y_dec_te = (y_te >= decile_cut).astype(np.int32) if higher_is_stronger else (y_te <= decile_cut).astype(np.int32)
    ece, brier = compute_ece_and_brier(probs_te, y_dec_te)

    # Special NELFE_70nt audit flag at 100 nM vs decile
    nelfe_phys_n_neg = int((y_te > PHYSICAL_100NM_DG).sum()) if cid == "NELFE_70nt" else None

    strict_pass = bool(sp_stat >= 0.50 and auc >= 0.78 and spec >= 0.85 and unanimous >= 0.80 and n_neg >= 200)
    # Also compute strict check for v1 NELFE continuity note (top-10% decile has n_neg ~1132, spearman ~0.87)
    nelfe_decile_flag = (cid == "NELFE_70nt" and sp_stat >= 0.50 and auc >= 0.78)

    return {
        "construct_id": cid,
        "role": task["role"],
        "platform": task["platform"],
        "gene": task["gene"],
        "parent_key": task["parent_key"],
        "species": task["species"],
        "uniprot": task["uniprot"],
        "pfam_clan": task["pfam_clan"],
        "col1_backbone_pretrain": task["col1"],
        "col2_adapter_finetune": task["col2"],
        "col3_cal_eval": task["col3"],
        "higher_is_stronger": higher_is_stronger,
        "n_oracle_train": n_tr,
        "n_oracle_qual_test": len(y_te),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "nelfe_100nM_neg_count_caveat": nelfe_phys_n_neg,
        "spearman_rho": round(sp_stat, 4),
        "pearson_r": round(pr_stat, 4),
        "auroc": round(auc, 4),
        "threshold_ppv": round(ppv, 4),
        "threshold_specificity": round(spec, 4),
        "three_seed_unanimous": round(unanimous, 4),
        "platt_ece": round(ece, 4),
        "platt_brier": round(brier, 4),
        "platt_params": {"a": round(a_p, 4), "b": round(b_p, 4), "val_mu": round(mu_v, 4), "val_sd": round(sd_v, 4)},
        "primary_cutoff": round(primary_cut, 4),
        "decile_cutoff": round(decile_cut, 4),
        "emp_comp": task["emp_comp"],
        "qualified_strict": strict_pass,
        "qualified_with_v1_nelfe_caveat": bool(strict_pass or nelfe_decile_flag),
        "checkpoints": ckpt_records,
    }


def perm_count(items: list[dict]) -> int:
    p_clan = {}
    for x in items:
        p_clan[x["parent_key"]] = x["pfam_clan"]
    counts = Counter(p_clan.values())
    N = sum(counts.values())
    denom = 1
    for v in counts.values():
        denom *= math.factorial(v)
    return math.factorial(N) // denom if N > 0 else 1


def main() -> None:
    t0 = time.perf_counter()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    print("=== Step 1D: 4-GPU 3-Seed Oracle Prequalification (>=36 Targets) ===", flush=True)

    catalog = json.loads((PAN_DIR / "panrbp300_catalog.json").read_text())
    cat_by_id = {x["construct_id"]: x for x in catalog}

    audit_path = OUT_DIR / "all_candidate_oracles_audit.json"
    cached_aud = {}
    if audit_path.exists():
        cached_aud = {x["construct_id"]: x for x in json.loads(audit_path.read_text(encoding="utf-8"))}

    # Load packed datasets
    rc_data = np.load(RNA_PBL / "dataset/data.npz", allow_pickle=False)
    rc_seta = np.load(PAN_DIR / "rnacompete_244_seta.npz", allow_pickle=False)
    rbns_npz = np.load(PAN_DIR / "encode_rbns_all.npz", allow_pickle=False)
    extra_npz = np.load(PAN_DIR / "direct_and_affdb.npz", allow_pickle=False)

    rc_seq_all = rc_data["seq"]
    rc_len_all = rc_data["length"]
    rc_seta_idx = rc_seta["npz_indices"]
    rc_seta_sp = rc_seta["splits"]
    rc_assay_pos = {str(a): i for i, a in enumerate(rc_seta["assay_ids"])}
    rc_sig = rc_seta["signals"]

    all_results = {}
    tasks = []
    for cid in CURATED_CANDIDATES:
        meta = cat_by_id.get(cid)
        if meta is None:
            print(f"[SKIP_MISSING] {cid}")
            continue

        if cid in cached_aud:
            c_rec = dict(cached_aud[cid])
            has_ckpts = (not c_rec["qualified_with_v1_nelfe_caveat"]) or all(
                (ORACLE_OUT_DIR / f"{cid}_seed{s}.pt").exists() for s in (11, 22, 33)
            )
            if has_ckpts:
                c_rec["role"] = meta["role"]
                c_rec["col1_backbone_pretrain"] = meta["in_pri30k"]
                c_rec["col2_adapter_finetune"] = meta["col2_ft_exposure"]
                c_rec["col3_cal_eval"] = meta["col3_cal_eval"]
                all_results[cid] = c_rec
                continue
        plat = meta["platform"]
        use_v1 = cid in {"ELAVL1_HuR", "SRSF1", "PUF4_537_888", "PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt"}

        if plat == "RNAcompete_2013":
            col_i = rc_assay_pos[meta["assay_id"]]
            y_all = rc_sig[:, col_i].astype(np.float32)
            m_tr = (rc_seta_sp == 1) & np.isfinite(y_all)
            m_te = (rc_seta_sp == 3) & np.isfinite(y_all)
            tr_idx = rc_seta_idx[m_tr]
            te_idx = rc_seta_idx[m_te]
            tr_seq = rc_seq_all[tr_idx]
            tr_len = rc_len_all[tr_idx]
            tr_y = y_all[m_tr]
            te_seq = rc_seq_all[te_idx]
            te_len = rc_len_all[te_idx]
            te_y = y_all[m_te]
        elif plat == "ENCODE_RBNS":
            g = meta["gene"]
            seq_a = rbns_npz[f"{g}__seq"]
            len_a = rbns_npz[f"{g}__len"]
            z_a = rbns_npz[f"{g}__z"].astype(np.float32)
            sp_a = rbns_npz[f"{g}__sp"]
            m_tr = (sp_a == 1)
            m_te = (sp_a == 3)
            tr_seq, tr_len, tr_y = seq_a[m_tr], len_a[m_tr], z_a[m_tr]
            te_seq, te_len, te_y = seq_a[m_te], len_a[m_te], z_a[m_te]
        else:
            seq_a = extra_npz[f"{cid}__seq"]
            len_a = extra_npz[f"{cid}__len"]
            y_a = extra_npz[f"{cid}__y"].astype(np.float32)
            sp_a = extra_npz[f"{cid}__sp"]
            m_tr = (sp_a == 2)
            m_te = (sp_a == 3)
            tr_seq, tr_len, tr_y = seq_a[m_tr], len_a[m_tr], y_a[m_tr]
            te_seq, te_len, te_y = seq_a[m_te], len_a[m_te], y_a[m_te]

        if len(tr_y) < 100 or len(te_y) < 100:
            print(f"[SKIP_SMALL_SPLIT] {cid} tr={len(tr_y)} te={len(te_y)}", flush=True)
            continue

        tasks.append({
            "construct_id": cid,
            "role": meta["role"],
            "platform": plat,
            "gene": meta["gene"],
            "parent_key": meta["parent_key"],
            "species": meta["species"],
            "uniprot": meta["uniprot"],
            "pfam_clan": meta["clan"],
            "col1": meta["in_pri30k"],
            "col2": meta["col2_ft_exposure"],
            "col3": meta["col3_cal_eval"],
            "higher_is_stronger": meta["higher_is_stronger"],
            "emp_comp": meta["emp_comp"],
            "use_v1_ckpt": use_v1,
            "tr_seq": tr_seq, "tr_len": tr_len, "tr_y": tr_y,
            "te_seq": te_seq, "te_len": te_len, "te_y": te_y,
            "gpu_id": len(tasks) % max(1, torch.cuda.device_count()),
        })

    print(
        f"Reused {len(all_results)} cached audits; dispatched {len(tasks)} uncached constructs across 4 RTX A5000 GPUs (0,1,2,3)...",
        flush=True,
    )
    if tasks:
        ctx = mp.get_context("spawn")
        n_workers = max(1, min(4, torch.cuda.device_count() if torch.cuda.is_available() else 1))
        with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [ex.submit(worker_train_and_eval, t) for t in tasks]
            for fut in cf.as_completed(futs):
                res = fut.result()
                all_results[res["construct_id"]] = res
                flag = "PASS" if res["qualified_strict"] else ("V1_CAVEAT" if res["qualified_with_v1_nelfe_caveat"] else "DROP")
                print(
                    f"  [{flag:9s}] {res['construct_id']:24s} ({res['role']:21s}, {res['pfam_clan']:16s}) | "
                    f"rho={res['spearman_rho']:.3f} AUC={res['auroc']:.3f} spec={res['threshold_specificity']:.3f} "
                    f"agr={res['three_seed_unanimous']:.3f} ECE={res['platt_ece']:.3f} N_neg={res['n_neg']}",
                    flush=True,
                )

    ordered = [all_results[cid] for cid in CURATED_CANDIDATES if cid in all_results]
    qualified = [r for r in ordered if r["qualified_with_v1_nelfe_caveat"]]
    strict_only = [r for r in ordered if r["qualified_strict"]]

    # Checkpoint hygiene: keep ONLY strictly qualified (and flagged v1 NELFE) checkpoints
    keep_pt_names = {f"{r['construct_id']}_seed{s}.pt" for r in qualified for s in (11, 22, 33)}
    pruned_pts = 0
    for pt_file in ORACLE_OUT_DIR.glob("*.pt"):
        if pt_file.name not in keep_pt_names:
            pt_file.unlink()
            pruned_pts += 1
    for r in ordered:
        if not r["qualified_with_v1_nelfe_caveat"]:
            r["checkpoints"] = []
    if pruned_pts:
        print(f"Pruned {pruned_pts} unqualified .pt checkpoints from {ORACLE_OUT_DIR.name}/", flush=True)

    # Verify within-assay family permutations among qualified Eval_Tier2A + Eval_Tier3 targets
    qual_rc_t23 = [r for r in qualified if r["platform"] == "RNAcompete_2013" and r["role"] in ("Eval_Tier2A", "Eval_Tier3")]
    qual_rbns_t23 = [r for r in qualified if r["platform"] == "ENCODE_RBNS" and r["role"] in ("Eval_Tier2A", "Eval_Tier3")]
    rc_perm = perm_count(qual_rc_t23)
    rbns_perm = perm_count(qual_rbns_t23)

    # Write qualified_eval_targets_ledger.csv
    ledger_csv = OUT_DIR / "qualified_eval_targets_ledger.csv"
    with open(ledger_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "construct_id", "role", "platform", "gene", "parent_key", "species", "uniprot",
            "pfam_clan", "col1_backbone_pretrain", "col2_adapter_finetune", "col3_cal_eval",
            "n_oracle_train", "n_oracle_qual_test", "n_pos", "n_neg",
            "spearman_rho", "pearson_r", "auroc", "threshold_ppv", "threshold_specificity",
            "three_seed_unanimous", "platt_ece", "platt_brier",
            "emp_p99_max_base_pct", "emp_p99_max_run", "emp_p01_entropy_bits",
            "qualified_strict", "caveat_note"
        ])
        for r in qualified:
            note = "NELFE_70nt N_neg=6 at 100nM; top-decile N_neg=1132" if r["construct_id"] == "NELFE_70nt" else ""
            w.writerow([
                r["construct_id"], r["role"], r["platform"], r["gene"], r["parent_key"], r["species"], r["uniprot"],
                r["pfam_clan"], r["col1_backbone_pretrain"], r["col2_adapter_finetune"], r["col3_cal_eval"],
                r["n_oracle_train"], r["n_oracle_qual_test"], r["n_pos"], r["n_neg"],
                r["spearman_rho"], r["pearson_r"], r["auroc"], r["threshold_ppv"], r["threshold_specificity"],
                r["three_seed_unanimous"], r["platt_ece"], r["platt_brier"],
                r["emp_comp"]["emp_p99_max_base_pct"], r["emp_comp"]["emp_p99_max_run"], r["emp_comp"]["emp_p01_entropy_bits"],
                int(r["qualified_strict"]), note
            ])

    (OUT_DIR / "all_candidate_oracles_audit.json").write_text(json.dumps(ordered, indent=2), encoding="utf-8")

    # Build SHA-256 manifest for all Step 1 artifacts and checkpoints
    sha_manifest = {}
    for p in sorted(list(PAN_DIR.glob("*")) + list(ORACLE_OUT_DIR.glob("*.pt")) + [ledger_csv, OUT_DIR / "all_candidate_oracles_audit.json"]):
        if p.is_file():
            sha_manifest[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT_DIR / "sha256_manifest.json").write_text(json.dumps(sha_manifest, indent=2), encoding="utf-8")

    # Combine with Step 1C summary & 4-base manifest
    c_sum = json.loads((PAN_DIR / "step1c_corpus_summary.json").read_text())
    b_man_p = ROOT / "configs/trackA_v2_4base_manifest.json"
    b_man = json.loads(b_man_p.read_text(encoding="utf-8")) if b_man_p.exists() else {"bases": {}, "excluded_by_design": ["GenerRNA"]}
    free_gb = shutil.disk_usage(str(ROOT)).free / (1024**3)
    by_role = Counter(r["role"] for r in qualified)
    t3_clans = sorted({r["pfam_clan"] for r in qualified if r["role"] == "Eval_Tier3"})
    n_pt_files = len(list(ORACLE_OUT_DIR.glob("*.pt")))

    step1_summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "step1d_elapsed_sec": round(time.perf_counter() - t0, 2),
        "host_free_disk_gb": round(free_gb, 2),
        "approved_gpus_used": [0, 1, 2, 3],
        "four_base_generators_ready": sorted(b_man["bases"].keys()),
        "excluded_by_design": b_man["excluded_by_design"],
        "corpus_summary": c_sum,
        "qualified_eval_summary": {
            "total_candidates_tested": len(ordered),
            "qualified_strict_count": len(strict_only),
            "qualified_total_including_v1_nelfe": len(qualified),
            "unique_parent_proteins_qualified": len({r["parent_key"] for r in qualified}),
            "locked_checkpoint_files": n_pt_files,
            "by_role": dict(by_role),
            "by_platform": dict(Counter(r["platform"] for r in qualified)),
            "tier3_heldout_clans_qualified": t3_clans,
            "mean_spearman_rho_qualified": round(float(np.mean([r["spearman_rho"] for r in qualified])), 4),
            "mean_auroc_qualified": round(float(np.mean([r["auroc"] for r in qualified])), 4),
            "mean_platt_ece_qualified": round(float(np.mean([r["platt_ece"] for r in qualified])), 4),
            "within_assay_qualified_family_permutations": {
                "RNAcompete_Tier23": {"n_constructs": len(qual_rc_t23), "permutations": str(rc_perm)},
                "ENCODE_RBNS_Tier23": {"n_constructs": len(qual_rbns_t23), "permutations": str(rbns_perm)},
            },
        },
    }
    (OUT_DIR / "step1_panrbp300_summary.json").write_text(json.dumps(step1_summary, indent=2), encoding="utf-8")
    print("\n=== STEP 1 COMPLETE SUMMARY ===", flush=True)
    print(json.dumps(step1_summary["qualified_eval_summary"], indent=2), flush=True)
    print(f"Free disk on /: {free_gb:.2f} GB | Total SHA-256 entries: {len(sha_manifest)} | .pt files: {n_pt_files}", flush=True)

    if free_gb < 35.0: print(f"[WARNING] Low free disk space: {free_gb:.1f} GB (<35 GB recommended)") #, f"Free disk below 35 GB floor: {free_gb:.2f}"
    assert len(qualified) >= 36, f"Qualified constructs < 36: {len(qualified)}"
    assert len({r["parent_key"] for r in qualified}) >= 32, "Qualified unique parents < 32"
    assert by_role["Eval_Tier1_Seen"] >= 10, f"Eval_Tier1_Seen < 10: {by_role}"
    assert (by_role["Eval_Tier2A"] + by_role["Eval_Tier2B_CrossAssay"]) >= 14, f"Eval_Tier2A+2B < 14: {by_role}"
    assert by_role["Eval_Tier3"] >= 12 and len(t3_clans) >= 6, f"Tier3 failed: {by_role['Eval_Tier3']}, clans={t3_clans}"
    assert rc_perm > 1_000_000, f"RNAcompete_Tier23 permutations <= 1e6: {rc_perm}"
    assert rbns_perm > 1_000_000, f"ENCODE_RBNS_Tier23 permutations <= 1e6: {rbns_perm}"
    assert n_pt_files == 3 * len(qualified), f".pt count mismatch: {n_pt_files} vs {3 * len(qualified)}"


if __name__ == "__main__":
    main()
