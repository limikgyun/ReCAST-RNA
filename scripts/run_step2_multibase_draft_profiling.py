#!/usr/bin/env python3
"""
Step 2B: Generate & Profile Raw Multi-Base Draft Pools Across All 68 Locked Step 1 Targets.

Uses the 4 approved RTX A5000 GPUs (CUDA_VISIBLE_DEVICES=0,1,2,3) with 1 persistent worker per GPU
to load Base-1..4 ONCE per GPU, generate M=100 raw drafts per base (68 x 4 x 100 = 27,200 drafts)
plus iso-budget MultiBase-100 (4 x 25, zero oracle peeking), and profile:
  - Locked 3-seed oracle hit rate (zero-oracle raw Top-10, pool-100, and oracle Top-10 basin ceiling)
  - Platt calibrated P_cal^(0)
  - Empirical top-binder compositional pass rate
  - ViennaRNA 2.8.0 MFE, paired fraction, hairpin fraction, and 4-bin structural diversity
  - Intra-pool diversity & 4 x 4 cross-base nearest-neighbor Hamming orthogonality
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PAN_DIR = ROOT / "datasets" / "panrbp_v2"
STEP1_DIR = ROOT / "results" / "trackA_step1_panrbp300"
ORACLE_DIR = STEP1_DIR / "locked_oracles_v2"
OUT_DIR = ROOT / "results" / "trackA_step2_multibase_pdb"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "U": 3}
BASES_ORDER = ("Base-1", "Base-2", "Base-3", "Base-4")


class VariableLengthRNASpecificityNet(nn.Module):
    """Exact match to locked_oracles_v2 architecture from Step 1D."""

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


def comp_stats(seq: str) -> tuple[float, int, float]:
    L = len(seq)
    cnt = Counter(seq)
    max_pct = 100.0 * max(cnt.values()) / L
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
    return max_pct, best_r, ent


def seqs_to_onehot(seqs: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(seqs)
    L = max(len(s) for s in seqs)
    oh = torch.zeros((n, L, 4), dtype=torch.float32)
    mask = torch.zeros((n, L), dtype=torch.bool)
    for i, s in enumerate(seqs):
        mask[i, : len(s)] = True
        for j, ch in enumerate(s):
            oh[i, j, BASE_TO_IDX[ch]] = 1.0
    return oh.to(device), mask.to(device)


@torch.no_grad()
def score_with_locked_oracle(cid: str, seqs: list[str], audit: dict, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oh, mask = seqs_to_onehot(seqs, device)
    seed_preds = []
    for seed in (11, 22, 33):
        mdl = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
        st = torch.load(ORACLE_DIR / f"{cid}_seed{seed}.pt", map_location=device, weights_only=True)
        mdl.load_state_dict(st, strict=True)
        mdl.eval()
        seed_preds.append(mdl(oh, mask).detach().cpu().numpy().astype(np.float64))
    ens_raw = np.mean(np.stack(seed_preds, axis=0), axis=0)
    higher = bool(audit["higher_is_stronger"])
    prim_cut = float(audit["primary_cutoff"])
    raw_hit = (ens_raw >= prim_cut) if higher else (ens_raw <= prim_cut)
    raw_sign = 1.0 if higher else -1.0
    pp = audit["platt_params"]
    z = ((raw_sign * ens_raw) - float(pp["val_mu"])) / max(1e-4, float(pp["val_sd"]))
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(float(pp["a"]) * z + float(pp["b"]), -30.0, 30.0)))
    return ens_raw, raw_hit, p_cal


def hamming_ratio_matrix(seqs_a: list[str], seqs_b: list[str]) -> np.ndarray:
    L = len(seqs_a[0])
    a_arr = np.array([[BASE_TO_IDX[c] for c in s] for s in seqs_a], dtype=np.uint8)
    b_arr = np.array([[BASE_TO_IDX[c] for c in s] for s in seqs_b], dtype=np.uint8)
    return (a_arr[:, None, :] != b_arr[None, :, :]).mean(axis=-1)


def struct_bin(paired_frac: float) -> int:
    if paired_frac < 0.15:
        return 0
    if paired_frac < 0.35:
        return 1
    if paired_frac < 0.55:
        return 2
    return 3


def resolve_native_rna_len(meta: dict, rc_len_all: np.ndarray, rc_seta_idx: np.ndarray, rc_seta_sp: np.ndarray, rc_assay_pos: dict, rc_sig: np.ndarray, rbns_npz, extra_npz) -> int:
    plat = meta["platform"]
    cid = meta["construct_id"]
    if plat == "RNAcompete_2013":
        col_i = rc_assay_pos[meta["assay_id"]]
        y_all = rc_sig[:, col_i]
        m = (rc_seta_sp == 3) & np.isfinite(y_all)
        return int(round(float(np.median(rc_len_all[rc_seta_idx[m]]))))
    if plat == "ENCODE_RBNS":
        g = meta["gene"]
        lens = rbns_npz[f"{g}__len"]
        sp = rbns_npz[f"{g}__sp"]
        return int(round(float(np.median(lens[sp == 3]))))
    lens = extra_npz[f"{cid}__len"]
    sp = extra_npz[f"{cid}__sp"]
    return int(round(float(np.median(lens[sp == 3]))))


def gpu_worker(args: tuple[int, list[dict], int]) -> dict:
    gpu_id, targets, n_candidates = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    import RNA as ViennaRNA  # type: ignore
    from recast_rna.multibase_generators import (
        Base1RNAtranslatorGenerator,
        Base2ProRBModeAGenerator,
        Base3StructRFMViennaGenerator,
        Base4AptaTransMCTSGenerator,
        build_iso_budget_multibase_pool,
    )

    ViennaRNA.cvar.temperature = 25.0
    t_load = time.perf_counter()
    g1 = Base1RNAtranslatorGenerator(ROOT, device=device)
    g2 = Base2ProRBModeAGenerator(ROOT, device=device)
    g3 = Base3StructRFMViennaGenerator(ROOT, device=device)
    g4 = Base4AptaTransMCTSGenerator(ROOT, device=device)
    print(f"[GPU {gpu_id}] Loaded Base-1..4 in {time.perf_counter()-t_load:.1f}s; assigned {len(targets)} targets", flush=True)

    worker_rows = []
    worker_drafts = {}
    worker_xbase = []

    for idx_in_w, t in enumerate(targets):
        cid = t["construct_id"]
        aa_seq = t["prot_seq"]
        L = t["target_len"]
        audit = t["audit"]
        emp = audit["emp_comp"]
        seed_base = 20261223 + t["global_idx"] * 17

        t0 = time.perf_counter()
        d1 = g1.generate(aa_seq, L, n_candidates=n_candidates, seed=seed_base + 1)
        d2 = g2.generate(aa_seq, L, n_candidates=n_candidates, seed=seed_base + 2)
        d3 = g3.generate(aa_seq, L, n_candidates=n_candidates, seed=seed_base + 3)
        d4 = g4.generate(aa_seq, L, n_candidates=n_candidates, seed=seed_base + 4)
        per_base = {"Base-1": d1, "Base-2": d2, "Base-3": d3, "Base-4": d4}
        d_mix = build_iso_budget_multibase_pool(per_base, total_m=n_candidates)

        # Save raw draft strings + scores
        worker_drafts[cid] = {
            "target_len": L,
            "per_base_seqs": {b: [x["rna_seq"] for x in per_base[b]] for b in BASES_ORDER},
            "per_base_raw_scores": {b: [float(x["raw_score"]) for x in per_base[b]] for b in BASES_ORDER},
            "multibase_seqs": [x["rna_seq"] for x in d_mix],
            "multibase_sources": [x["source_base"] for x in d_mix],
            "multibase_raw_scores": [float(x["raw_score"]) for x in d_mix],
        }

        # Precompute 4 x 4 cross-base NN Hamming distance matrix
        xmat = np.zeros((4, 4), dtype=np.float64)
        for bi, ba in enumerate(BASES_ORDER):
            sa = [x["rna_seq"] for x in per_base[ba]]
            for bj, bb in enumerate(BASES_ORDER):
                sb = [x["rna_seq"] for x in per_base[bb]]
                dm = hamming_ratio_matrix(sa, sb)
                if bi == bj:
                    np.fill_diagonal(dm, 1.0)
                xmat[bi, bj] = float(dm.min(axis=1).mean())
        worker_xbase.append(xmat)

        # Profile all 5 pools: Base-1..4 + MultiBase-100
        all_pools = {b: per_base[b] for b in BASES_ORDER}
        all_pools["MultiBase-100"] = d_mix
        for pname, items in all_pools.items():
            seqs = [x["rna_seq"] for x in items]
            raw_scores = np.array([float(x["raw_score"]) for x in items], dtype=np.float64)
            ens_raw, raw_hit, p_cal = score_with_locked_oracle(cid, seqs, audit, device)

            # Zero-oracle Top-10 selection
            if pname == "MultiBase-100":
                # Stratified zero-oracle top selection across the 4 bases (3+3+2+2 = 10)
                quotas = {"Base-1": 3, "Base-2": 3, "Base-3": 2, "Base-4": 2}
                top10_idx = []
                for b_src, q in quotas.items():
                    idxs = [i for i, x in enumerate(items) if x["source_base"] == b_src]
                    idxs.sort(key=lambda i: -raw_scores[i])
                    top10_idx.extend(idxs[:q])
                top10_idx = top10_idx[:10]
            else:
                top10_idx = np.argsort(-raw_scores)[:10].tolist()

            # Oracle upper-bound Top-10 (strictly diagnostic Basin-Trap ceiling)
            raw_sign = 1.0 if audit["higher_is_stronger"] else -1.0
            oracle_top10_idx = np.argsort(-(raw_sign * ens_raw))[:10].tolist()

            # Empirical compositional pass rate
            passes = 0
            mfes, pfracs, hpins, sbins = [], [], [], set()
            for s in seqs:
                mp, mr, ent = comp_stats(s)
                if mp <= float(emp["emp_p99_max_base_pct"]) and mr <= int(emp["emp_p99_max_run"]) and ent >= float(emp["emp_p01_entropy_bits"]):
                    passes += 1
                db, mfe = ViennaRNA.fold(s)
                n_pairs = db.count("(")
                pf = (2.0 * n_pairs) / float(L)
                mfes.append(float(mfe))
                pfracs.append(pf)
                hpins.append(1.0 if n_pairs >= 3 else 0.0)
                sbins.add(struct_bin(pf))

            dm_self = hamming_ratio_matrix(seqs, seqs)
            tri = dm_self[np.triu_indices(len(seqs), k=1)]

            worker_rows.append({
                "construct_id": cid,
                "role": audit["role"],
                "platform": audit["platform"],
                "pfam_clan": audit["pfam_clan"],
                "target_len": L,
                "pool_name": pname,
                "n_unique_seqs": len(set(seqs)),
                "raw_top10_hit_rate": round(float(raw_hit[top10_idx].mean()), 4),
                "pool100_hit_rate": round(float(raw_hit.mean()), 4),
                "oracle_ceiling_top10_hit_rate": round(float(raw_hit[oracle_top10_idx].mean()), 4),
                "mean_p_cal_top10": round(float(p_cal[top10_idx].mean()), 4),
                "mean_p_cal_pool100": round(float(p_cal.mean()), 4),
                "mean_oracle_score_pool100": round(float(ens_raw.mean()), 4),
                "emp_comp_pass_rate": round(float(passes / len(seqs)), 4),
                "vienna_mean_mfe_kcal": round(float(np.mean(mfes)), 4),
                "mean_paired_frac": round(float(np.mean(pfracs)), 4),
                "hairpin_frac": round(float(np.mean(hpins)), 4),
                "struct_bin_coverage": round(float(len(sbins) / 4.0), 4),
                "intra_pool_edit_diversity": round(float(tri.mean()), 4),
            })

        print(
            f"[GPU {gpu_id}] ({idx_in_w+1:2d}/{len(targets)}) {cid:24s} L={L:2d} ({time.perf_counter()-t0:4.1f}s) | "
            f"pool100 hits: B1={worker_rows[-5]['pool100_hit_rate']:.2f} B2={worker_rows[-4]['pool100_hit_rate']:.2f} "
            f"B3={worker_rows[-3]['pool100_hit_rate']:.2f} B4={worker_rows[-2]['pool100_hit_rate']:.2f} Mix={worker_rows[-1]['pool100_hit_rate']:.2f}",
            flush=True,
        )

    return {"rows": worker_rows, "drafts": worker_drafts, "xbase": worker_xbase}


def main() -> None:
    t0 = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    print("=== Step 2B: 4-GPU 68-Target Multi-Base Draft Generation & Profiling ===", flush=True)

    catalog = json.loads((PAN_DIR / "panrbp300_catalog.json").read_text(encoding="utf-8"))
    cat_by_id = {x["construct_id"]: x for x in catalog}
    audits = {x["construct_id"]: x for x in json.loads((STEP1_DIR / "all_candidate_oracles_audit.json").read_text(encoding="utf-8"))}

    with open(STEP1_DIR / "qualified_eval_targets_ledger.csv", "r", encoding="utf-8") as f:
        qual_ids = [row["construct_id"] for row in csv.DictReader(f)]

    # Resolve native RNA lengths from Step 1 packed stores (prefer portable upstream copy if present)
    rc_data_p = ROOT / "datasets/upstream_rnacompete/data.npz"
    if not rc_data_p.exists():
        rc_data_p = Path(os.environ.get("RNA_PBL_ROOT", str(ROOT / "external" / "rna_pbl"))) / "dataset" / "data.npz"
    rc_data = np.load(rc_data_p, allow_pickle=False)
    rc_seta = np.load(PAN_DIR / "rnacompete_244_seta.npz", allow_pickle=False)
    rbns_npz = np.load(PAN_DIR / "encode_rbns_all.npz", allow_pickle=False)
    extra_npz = np.load(PAN_DIR / "direct_and_affdb.npz", allow_pickle=False)
    rc_assay_pos = {str(a): i for i, a in enumerate(rc_seta["assay_ids"])}

    target_tasks = []
    for gi, cid in enumerate(qual_ids):
        meta = cat_by_id[cid]
        L = resolve_native_rna_len(meta, rc_data["length"], rc_seta["npz_indices"], rc_seta["splits"], rc_assay_pos, rc_seta["signals"], rbns_npz, extra_npz)
        target_tasks.append({
            "global_idx": gi,
            "construct_id": cid,
            "prot_seq": meta["prot_seq"],
            "target_len": L,
            "audit": audits[cid],
        })

    len_dist = Counter(x["target_len"] for x in target_tasks)
    print(f"Prepared {len(target_tasks)} locked targets | native RNA length distribution: {dict(sorted(len_dist.items()))}", flush=True)

    shards = [target_tasks[g::4] for g in range(4)]
    ctx = mp.get_context("spawn")
    all_rows, all_drafts, all_xbase = [], {}, []
    with cf.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(gpu_worker, (g, shards[g], 100)) for g in range(4)]
        for fut in cf.as_completed(futs):
            res = fut.result()
            all_rows.extend(res["rows"])
            all_drafts.update(res["drafts"])
            all_xbase.extend(res["xbase"])

    # Sort deterministically by qualified_eval_targets_ledger order
    id_order = {cid: i for i, cid in enumerate(qual_ids)}
    pool_order = {p: i for i, p in enumerate(("Base-1", "Base-2", "Base-3", "Base-4", "MultiBase-100"))}
    all_rows.sort(key=lambda r: (id_order[r["construct_id"]], pool_order[r["pool_name"]]))

    # Write per-target CSV (68 x 5 = 340 rows)
    csv_path = OUT_DIR / "multibase_draft_profile_per_target.csv"
    cols = list(all_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)

    # Save compressed raw draft archive for direct reuse in Step 3 & Step 4
    packed = {"construct_ids": np.array(qual_ids)}
    for cid in qual_ids:
        dd = all_drafts[cid]
        packed[f"{cid}__target_len"] = np.array([dd["target_len"]], dtype=np.int32)
        for b in BASES_ORDER:
            packed[f"{cid}__{b}__seqs"] = np.array(dd["per_base_seqs"][b])
            packed[f"{cid}__{b}__raw_scores"] = np.array(dd["per_base_raw_scores"][b], dtype=np.float32)
        packed[f"{cid}__MultiBase100__seqs"] = np.array(dd["multibase_seqs"])
        packed[f"{cid}__MultiBase100__sources"] = np.array(dd["multibase_sources"])
        packed[f"{cid}__MultiBase100__raw_scores"] = np.array(dd["multibase_raw_scores"], dtype=np.float32)
    npz_path = OUT_DIR / "multibase_raw_drafts_68targets.npz"
    np.savez_compressed(npz_path, **packed)

    # Aggregate summary metrics
    mean_xbase = np.mean(np.stack(all_xbase, axis=0), axis=0)
    by_pool = {}
    for pname in ("Base-1", "Base-2", "Base-3", "Base-4", "MultiBase-100"):
        sub = [r for r in all_rows if r["pool_name"] == pname]
        by_pool[pname] = {
            "n_targets": len(sub),
            "mean_unique_seqs": round(float(np.mean([r["n_unique_seqs"] for r in sub])), 2),
            "mean_raw_top10_hit_rate": round(float(np.mean([r["raw_top10_hit_rate"] for r in sub])), 4),
            "mean_pool100_hit_rate": round(float(np.mean([r["pool100_hit_rate"] for r in sub])), 4),
            "mean_oracle_ceiling_top10_hit_rate": round(float(np.mean([r["oracle_ceiling_top10_hit_rate"] for r in sub])), 4),
            "mean_p_cal_top10": round(float(np.mean([r["mean_p_cal_top10"] for r in sub])), 4),
            "mean_emp_comp_pass_rate": round(float(np.mean([r["emp_comp_pass_rate"] for r in sub])), 4),
            "mean_vienna_mfe_kcal": round(float(np.mean([r["vienna_mean_mfe_kcal"] for r in sub])), 4),
            "mean_paired_frac": round(float(np.mean([r["mean_paired_frac"] for r in sub])), 4),
            "mean_hairpin_frac": round(float(np.mean([r["hairpin_frac"] for r in sub])), 4),
            "mean_struct_bin_coverage": round(float(np.mean([r["struct_bin_coverage"] for r in sub])), 4),
            "mean_intra_pool_edit_diversity": round(float(np.mean([r["intra_pool_edit_diversity"] for r in sub])), 4),
        }

    # Stratified by Tier
    by_tier_pool = {}
    for role in ("Eval_Tier1_Seen", "Eval_Tier2A", "Eval_Tier2B_CrossAssay", "Eval_Tier3"):
        by_tier_pool[role] = {}
        for pname in ("Base-1", "Base-2", "Base-3", "Base-4", "MultiBase-100"):
            sub = [r for r in all_rows if r["role"] == role and r["pool_name"] == pname]
            by_tier_pool[role][pname] = {
                "n_targets": len(sub),
                "raw_top10_hit": round(float(np.mean([r["raw_top10_hit_rate"] for r in sub])), 4),
                "pool100_hit": round(float(np.mean([r["pool100_hit_rate"] for r in sub])), 4),
                "oracle_top10_ceiling": round(float(np.mean([r["oracle_ceiling_top10_hit_rate"] for r in sub])), 4),
                "hairpin_frac": round(float(np.mean([r["hairpin_frac"] for r in sub])), 4),
                "struct_bin_cov": round(float(np.mean([r["struct_bin_coverage"] for r in sub])), 4),
            }

    # Highlight NELFE_70nt basin-trap diagnostic
    nelfe_rows = {r["pool_name"]: r for r in all_rows if r["construct_id"] == "NELFE_70nt"}

    st = os.statvfs(str(ROOT))
    free_gb = (st.f_bavail * st.f_frsize) / (1024**3)
    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "host_free_disk_gb": round(free_gb, 2),
        "n_targets": len(qual_ids),
        "total_raw_drafts_generated": len(qual_ids) * 4 * 100,
        "native_length_distribution": {str(k): int(v) for k, v in sorted(len_dist.items())},
        "draft_archive_mb": round(npz_path.stat().st_size / (1024**2), 2),
        "overall_by_pool": by_pool,
        "by_tier_and_pool": by_tier_pool,
        "nelfe_70nt_basin_trap_diagnostic": {
            p: {
                "raw_top10_hit": nelfe_rows[p]["raw_top10_hit_rate"],
                "pool100_hit": nelfe_rows[p]["pool100_hit_rate"],
                "oracle_top10_ceiling": nelfe_rows[p]["oracle_ceiling_top10_hit_rate"],
                "mfe_kcal": nelfe_rows[p]["vienna_mean_mfe_kcal"],
                "paired_frac": nelfe_rows[p]["mean_paired_frac"],
                "hairpin_frac": nelfe_rows[p]["hairpin_frac"],
            }
            for p in ("Base-1", "Base-2", "Base-3", "Base-4", "MultiBase-100")
            if p in nelfe_rows
        },
        "cross_base_mean_nn_hamming_matrix": {
            "order": list(BASES_ORDER),
            "matrix": [[round(float(v), 4) for v in row] for row in mean_xbase],
        },
    }
    (OUT_DIR / "multibase_step2b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 2B MULTI-BASE SUMMARY ===", flush=True)
    print(json.dumps(summary["overall_by_pool"], indent=2), flush=True)
    print(f"Draft archive: {npz_path.name} ({summary['draft_archive_mb']:.2f} MB) | Free disk: {free_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
