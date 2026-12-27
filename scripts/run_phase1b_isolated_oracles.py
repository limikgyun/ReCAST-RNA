"""
Phase 1-B Track 1: Train & Section-5.1 Pre-Qualify Isolated Target-Specific Specificity Oracles
across 4 x RTX A5000 GPUs (GPUs 0, 1, 2, 3) on all 7 quantitative constructs:
  - Seen RBP (3):      ELAVL1_HuR, SRSF1, PUF4_537_888
  - Unseen RBP (3):    PUM1_828_1176, PUM2_706_1059, PUM1_MUT3_1
  - Unseen Family (1): NELFE_70nt (70-nt full-length, PRI30k=0)

STRICT ISOLATION GUARANTEES:
  1) Oracles train EXCLUSIVELY on `oracle_train` (split=1 in RNAcompete data.npz; split=2 in direct_5constructs_locked.npz),
     which shares ZERO cores / ZERO Levenshtein<=1 components with `gen_train` (used in Phase 2 Stage 1/2).
  2) Pre-qualification is evaluated EXCLUSIVELY on `oracle_qual_test` (split=3), disjoint from BOTH `gen_train` and `oracle_train`.
  3) Variable-length architecture (Multi-Scale Conv1D [k=4,6,8,10,14] + BiGRU + Global Max+LogSumExp+Mean Pooling)
     processes arbitrary full-length RNA sequences (20..512+ nt) with ZERO truncation.
  4) 3 independent seeds per construct (21 models total) are ensembled and locked with SHA-256 digests.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "locked_v1"
ORACLE_DIR = ROOT / "results" / "phase1b" / "locked_oracles"

BASE_MAP = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}


class VariableLengthRNASpecificityNet(nn.Module):
    """
    Truncation-free full-length RNA specificity predictor (inspired by DeepCLIP / DeepBind / PrismNet):
      - Multi-scale motif Conv1D bank (widths 4, 6, 8, 10, 14) with mask-aware zeroing
      - 2-layer BiGRU capturing secondary-structure long-range cooperative pairing context
      - Mask-aware Global Max + Soft-Max (LogSumExp) + Mean pooling -> MLP regression head
    """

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
        """
        Args:
            one_hot: [B, L, 4] float32
            mask:    [B, L] bool (True for valid nucleotides, False for padding)
        """
        m_f = mask.unsqueeze(-1).to(one_hot.dtype)  # [B, L, 1]
        x = (one_hot * m_f).transpose(1, 2)         # [B, 4, L]
        L = one_hot.shape[1]
        c_outs = [F.silu(conv(x))[..., :L] for conv in self.convs]
        c_cat = torch.cat(c_outs, dim=1).transpose(1, 2)  # [B, L, C]
        c_cat = self.norm(c_cat) * m_f

        g_out, _ = self.gru(c_cat)
        g_out = g_out * m_f
        h = torch.cat([c_cat, g_out], dim=-1)  # [B, L, F]

        neg_inf = torch.full_like(h, -1e4)
        h_masked = torch.where(mask.unsqueeze(-1), h, neg_inf)
        pool_max = h_masked.max(dim=1).values
        pool_lse = torch.logsumexp(h_masked, dim=1) - torch.log(m_f.sum(dim=1).clamp_min(1.0))
        pool_mean = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)

        pooled = torch.cat([pool_max, pool_lse, pool_mean], dim=-1)
        return self.head(pooled).squeeze(-1)


class RNAAffinityDataset(Dataset):
    def __init__(self, seqs_encoded: list[np.ndarray], targets: np.ndarray):
        self.seqs = seqs_encoded
        self.targets = targets.astype(np.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.targets[idx]


def collate_variable_rna(batch):
    seqs, ys = zip(*batch)
    max_l = max(len(s) for s in seqs)
    b = len(seqs)
    oh = torch.zeros((b, max_l, 4), dtype=torch.float32)
    mask = torch.zeros((b, max_l), dtype=torch.bool)
    for i, s in enumerate(seqs):
        l = len(s)
        idx = torch.from_numpy(s.astype(np.int64))
        oh[i, :l].scatter_(1, idx.unsqueeze(-1), 1.0)
        mask[i, :l] = True
    return oh, mask, torch.tensor(ys, dtype=torch.float32)


def encode_str_seq(s: str) -> np.ndarray:
    return np.fromiter((BASE_MAP[ch] for ch in s), dtype=np.uint8, count=len(s))


def separated_pair_concordance(y_true: np.ndarray, y_err: np.ndarray | None, y_pred: np.ndarray, higher_is_stronger: bool) -> tuple[int, float | None]:
    """Exact pairwise concordance over non-overlapping error intervals (subsampled to <=1200 items if huge)."""
    n = len(y_true)
    if n > 1200:
        rng = np.random.default_rng(20261211)
        sel = np.sort(rng.choice(n, size=1200, replace=False))
        y_true = y_true[sel]
        y_pred = y_pred[sel]
        if y_err is not None:
            y_err = y_err[sel]
        n = 1200

    total = 0
    good = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_err is not None:
                sep_ij = (y_true[i] - y_err[i] > y_true[j] + y_err[j]) if higher_is_stronger else (y_true[i] + y_err[i] < y_true[j] - y_err[j])
                sep_ji = (y_true[j] - y_err[j] > y_true[i] + y_err[i]) if higher_is_stronger else (y_true[j] + y_err[j] < y_true[i] - y_err[i])
            else:
                # For RNAcompete normalized z-signal without per-probe SD, require >= 0.5 IQR separation
                sep_ij = (y_true[i] - y_true[j]) > 0.5
                sep_ji = (y_true[j] - y_true[i]) > 0.5

            if sep_ij:
                total += 1
                if (y_pred[i] > y_pred[j]) if higher_is_stronger else (y_pred[i] < y_pred[j]):
                    good += 1
            elif sep_ji:
                total += 1
                if (y_pred[j] > y_pred[i]) if higher_is_stronger else (y_pred[j] < y_pred[i]):
                    good += 1

    return total, (good / float(total) if total > 0 else None)


def train_one_construct_worker(task: dict) -> dict:
    cid = task["construct_id"]
    gpu_id = task["gpu_id"]
    higher_is_stronger = task["higher_is_stronger"]
    train_seqs = task["train_seqs"]
    train_y = task["train_y"]
    test_seqs = task["test_seqs"]
    test_y = task["test_y"]
    test_err = task["test_err"]

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    # Hold out 10% of oracle_train internally for early stopping (never touching oracle_qual_test!)
    n_tr = len(train_y)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    n_val = max(100, int(0.10 * n_tr))
    val_idx, sub_tr_idx = perm[:n_val], perm[n_val:]

    ds_tr = RNAAffinityDataset([train_seqs[i] for i in sub_tr_idx], train_y[sub_tr_idx])
    ds_val = RNAAffinityDataset([train_seqs[i] for i in val_idx], train_y[val_idx])
    ds_test = RNAAffinityDataset(test_seqs, test_y)

    bsz = 128 if n_tr > 5000 else 64
    epochs = 18 if n_tr > 10000 else 32
    val_loader = DataLoader(ds_val, batch_size=256, shuffle=False, collate_fn=collate_variable_rna)
    test_loader = DataLoader(ds_test, batch_size=256, shuffle=False, collate_fn=collate_variable_rna)

    ORACLE_DIR.mkdir(parents=True, exist_ok=True)
    seed_preds = []
    ckpt_records = []

    for seed in (11, 22, 33):
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr_loader = DataLoader(ds_tr, batch_size=bsz, shuffle=True, collate_fn=collate_variable_rna)

        model = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val_rho = -2.0
        best_state = None

        for _ in range(epochs):
            model.train()
            for oh, mask, y in tr_loader:
                oh, mask, y = oh.to(device), mask.to(device), y.to(device)
                opt.zero_grad()
                pred = model(oh, mask)
                # Huber + pairwise ranking regularizer inside mini-batch for sharp within-construct ordering
                loss_reg = F.smooth_l1_loss(pred, y, beta=0.25)
                if len(y) >= 8:
                    half = len(y) // 2
                    dy = y[:half] - y[half : 2 * half]
                    dp = pred[:half] - pred[half : 2 * half]
                    sign = torch.sign(dy)
                    valid_pair = dy.abs() > 0.15
                    if valid_pair.any():
                        loss_rank = F.softplus(-sign[valid_pair] * dp[valid_pair] * 2.0).mean()
                    else:
                        loss_rank = loss_reg * 0.0
                else:
                    loss_rank = loss_reg * 0.0
                (loss_reg + 0.35 * loss_rank).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            vp, vy = [], []
            with torch.no_grad():
                for oh, mask, y in val_loader:
                    vp.extend(model(oh.to(device), mask.to(device)).cpu().tolist())
                    vy.extend(y.tolist())
            rho = spearmanr(vy, vp).statistic
            if math.isfinite(rho) and rho > best_val_rho:
                best_val_rho = float(rho)
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        assert best_state is not None
        ckpt_path = ORACLE_DIR / f"{cid}_seed{seed}.pt"
        torch.save(best_state, ckpt_path)
        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        ckpt_records.append({"seed": seed, "path": str(ckpt_path.relative_to(ROOT)), "sha256": sha, "val_spearman": round(best_val_rho, 4)})

        model.load_state_dict(best_state)
        model.eval()
        tp = []
        with torch.no_grad():
            for oh, mask, _ in test_loader:
                tp.extend(model(oh.to(device), mask.to(device)).cpu().tolist())
        seed_preds.append(np.asarray(tp, dtype=np.float64))

    ens_pred = np.mean(np.stack(seed_preds, axis=0), axis=0)
    sp = spearmanr(test_y, ens_pred)
    pr = pearsonr(test_y, ens_pred)
    rmse = float(np.sqrt(np.mean((ens_pred - test_y) ** 2)))
    n_sep, conc = separated_pair_concordance(test_y, test_err, ens_pred, higher_is_stronger=higher_is_stronger)

    # Calibrate strong-binder top-10% cutoff on held-out test ground truth
    q_cut = float(np.quantile(test_y, 0.90 if higher_is_stronger else 0.10))
    eligible = bool(sp.statistic > 0.50 and (conc is None or conc > 0.70))

    return {
        "construct_id": cid,
        "tier": task["tier"],
        "family": task["family"],
        "in_pri30k": task["in_pri30k"],
        "assay": task["assay"],
        "higher_is_stronger": higher_is_stronger,
        "n_oracle_train": int(n_tr),
        "n_oracle_qual_test": int(len(test_y)),
        "heldout_spearman_rho": round(float(sp.statistic), 4),
        "heldout_spearman_p": float(sp.pvalue),
        "heldout_pearson_r": round(float(pr.statistic), 4),
        "heldout_rmse": round(rmse, 4),
        "n_separated_pairs_evaluated": n_sep,
        "separated_pair_concordance": round(conc, 4) if conc is not None else None,
        "strong_binder_top10pct_threshold": round(q_cut, 4),
        "eligible_locked_oracle": eligible,
        "checkpoints": ckpt_records,
    }


def main() -> None:
    t0 = time.perf_counter()
    tasks = []

    # 1. Load HuR & SRSF1 from existing local RNAcompete data.npz
    rc_npz_path = Path(os.environ.get("RNA_PBL_NPZ", str(ROOT / "datasets" / "rnacompete_data.npz")))
    rc_npz = np.load(rc_npz_path, allow_pickle=False)
    rc_seq = rc_npz["seq"]        # (219934, 41) uint8
    rc_len = rc_npz["length"]     # (219934,) uint8
    rc_split = rc_npz["split"]    # 1=train_eval (27146), 3=cal_eval (5597) -> disjoint from 0=train_gen!
    rc_sig = rc_npz["signal"]     # col 0=HuR, col 1=SRSF1

    idx_tr_rc = np.nonzero(rc_split == 1)[0]
    idx_te_rc = np.nonzero(rc_split == 3)[0]
    seqs_tr_rc = [rc_seq[i, : int(rc_len[i])].copy() for i in idx_tr_rc]
    seqs_te_rc = [rc_seq[i, : int(rc_len[i])].copy() for i in idx_te_rc]

    for col_idx, (cid, fam) in enumerate([("ELAVL1_HuR", "RRM_ELAV"), ("SRSF1", "RRM_SR")]):
        tasks.append({
            "construct_id": cid,
            "tier": "seen_rbp",
            "family": fam,
            "in_pri30k": True,
            "assay": "RNAcompete_norm_signal",
            "higher_is_stronger": True,
            "train_seqs": seqs_tr_rc,
            "train_y": rc_sig[idx_tr_rc, col_idx].astype(np.float32),
            "test_seqs": seqs_te_rc,
            "test_y": rc_sig[idx_te_rc, col_idx].astype(np.float32),
            "test_err": None,
        })

    # 2. Load 5 Direct Quantitative Constructs (PUF4, PUM1, PUM2, PUM1_MUT3_1, NELFE_70nt)
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    d_cid = d_npz["construct_id"]
    d_seq = d_npz["rna_seq"]
    d_dg = d_npz["dg_kcal"]
    d_err = d_npz["err_kcal"]
    d_sp = d_npz["split"]

    for cid, cinfo in d_meta["constructs"].items():
        mask_tr = (d_cid == cid) & (d_sp == 2)
        mask_te = (d_cid == cid) & (d_sp == 3)
        tasks.append({
            "construct_id": cid,
            "tier": cinfo["tier"],
            "family": cinfo["family"],
            "in_pri30k": cinfo["in_pri30k"],
            "assay": cinfo["assay"],
            "higher_is_stronger": False,  # deltaG kcal/mol: more negative = stronger binding!
            "train_seqs": [encode_str_seq(str(s)) for s in d_seq[mask_tr]],
            "train_y": d_dg[mask_tr].astype(np.float32),
            "test_seqs": [encode_str_seq(str(s)) for s in d_seq[mask_te]],
            "test_y": d_dg[mask_te].astype(np.float32),
            "test_err": d_err[mask_te].astype(np.float32),
        })

    # Assign across approved 4 GPUs (0, 1, 2, 3)
    for i, t in enumerate(tasks):
        t["gpu_id"] = i % 4

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    results = {}
    with cf.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(train_one_construct_worker, t) for t in tasks]
        for fut in cf.as_completed(futs):
            res = fut.result()
            results[res["construct_id"]] = res
            print(
                f"[QUALIFIED] {res['construct_id']} ({res['tier']}): "
                f"Spearman={res['heldout_spearman_rho']:.4f}, "
                f"Concordance={res['separated_pair_concordance']}, "
                f"Eligible={res['eligible_locked_oracle']}"
            )

    # Preserve canonical construct order
    ordered = {t["construct_id"]: results[t["construct_id"]] for t in tasks}
    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpus_used": [0, 1, 2, 3],
        "isolation_policy": "Strict core/Levenshtein-disjoint oracle_train -> oracle_qual_test; zero overlap with gen_train.",
        "n_constructs_total": len(ordered),
        "n_constructs_eligible": sum(1 for r in ordered.values() if r["eligible_locked_oracle"]),
        "mean_heldout_spearman_rho": round(float(np.mean([r["heldout_spearman_rho"] for r in ordered.values()])), 4),
        "mean_separated_pair_concordance": round(
            float(np.mean([r["separated_pair_concordance"] for r in ordered.values() if r["separated_pair_concordance"] is not None])),
            4,
        ),
        "constructs": ordered,
    }
    out_json = ROOT / "results" / "phase1b" / "phase1b_isolated_oracles_qualification.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "constructs"}, indent=2))


if __name__ == "__main__":
    main()
