#!/usr/bin/env python3
"""
Step 4B:
  Part A: 4-GPU Episodic Meta-ICL Training (S=5 seeds: 11, 22, 33, 44, 55) on PanRBP-300
          Scale-3x (286 constructs, sp in {0, 2} ONLY, zero Tier2A/Tier3/Selection_Cal overlap).
          Uses frozen `role_moe_no_dg_3x_s{seed}` backbones & trains AmortizedMetaICLModule
          with Clan-Holdout / Paralog-Contrast episodes across k in {0, 1, 2, 4, 8, 16}.
  Part B: Isolated Selection_Cal (10 valid constructs, zero 68-target test peeking!) AFK P_cal
          calibration, epistemic distance shrinkage, and 5-tier ETD@10 threshold fitting.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT = ROOT / "external"
PAN_DIR = ROOT / "datasets" / "panrbp_v2"
UP_RC_NPZ = ROOT / "datasets" / "upstream_rnacompete" / "data.npz"
STEP3_CKPT_DIR = ROOT / "results" / "trackA_step3_dg_rolemoe" / "checkpoints"
OUT_DIR = ROOT / "results" / "trackA_step4_meta_icl_afk"
CKPT_OUT = OUT_DIR / "checkpoints"
TMP_ICL_BANK = Path("/tmp/recast_step4_iclbanks")

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor

from run_phase1_gpu_smoke import (
    BASE_TO_IDX,
    IDX_TO_BASE,
    NUC_IDS,
    ProRBPretrainMLMBackbone,
    encode_protein_esmc,
    local_tokens_to_rnafm_512,
)
from run_step2_multibase_draft_profiling import VariableLengthRNASpecificityNet, seqs_to_onehot
from run_step3_train_dg_role_moe_scaling import _extract_construct_sequences, _select_uniform_length_subset
from run_step3_eval_scaling_multibase_and_causal import (
    decode_tokens,
    encode_seqs,
    forward_prorb_raw,
    load_step3_checkpoint,
    run_refinement_from_pass1,
)
from recast_rna import (
    AFKCalibratorAndETDSelector,
    AmortizedMetaICLModule,
    compute_epistemic_pocket_distance,
    compute_multiplicity_profile_score,
    compute_reference_contrast_seq_features,
    compute_vienna_bpp_batch,
    freeze_sota_backbone_eval,
    fuse_intramolecular_attention_with_bpp,
    pool_hidden_128,
    score_rnatranslator_consensus_batch,
)
from recast_rna.dg_role_moe import ViennaBPPCache
from recast_rna.multibase_generators import (
    Base1RNAtranslatorGenerator,
    Base2ProRBModeAGenerator,
    Base3StructRFMViennaGenerator,
    Base4AptaTransMCTSGenerator,
    build_iso_budget_multibase_pool,
)
from recast_rna.trajectory_memory import normalized_distribution

VIRAL_RE = re.compile(
    r"(NSP\d*|SARS|CORONA|HIV|EBOLA|HCV|DENGUE|ZIKA|INFLUENZA|FAB\b|ANTIBODY|REPLICASE|POLYPROTEIN|\bREV\b|\bTAR\b)",
    re.I,
)
VALID_CAL_CIDS = (
    "FMR1_RNCMPT00015", "FMR1_RNCMPT00016", "SFPQ_RNCMPT00177",
    "SRSF9_RNCMPT00067", "SRSF9_RNCMPT00074", "TARDBP_RNCMPT00076",
    "SFPQ_RBNS", "SNRPB2_RBNS", "SRSF9_RBNS", "TARDBP_RBNS",
)
SEEDS_5 = (11, 22, 33, 44, 55)
SHOT_CHOICES = (0, 1, 2, 4, 8, 16)
N_POS_PER_C = 24
N_NEG_PER_C = 24
MAX_PROT_LEN = 384
MASK_ID = 4
EPISODE_STEPS = 1600
EPISODE_BATCH = 16


# =============================================================================
# PART A: 4-GPU Experience Extraction & Episodic Meta-ICL Training
# =============================================================================
def _extract_icl_bank_worker(args: tuple[int, list[dict]]) -> dict:
    gpu_id, items = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bpp_cache = ViennaBPPCache(max_size=8192, temperature_c=25.0)
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    u_npz = np.load(UP_RC_NPZ, allow_pickle=True)
    u_seq, u_len = u_npz["seq"], u_npz["length"]
    rc_npz = np.load(PAN_DIR / "rnacompete_244_seta.npz", allow_pickle=True)
    rc_idx, rc_sp, rc_sig = rc_npz["npz_indices"], rc_npz["splits"], rc_npz["signals"]
    rc_aid_to_col = {str(a): i for i, a in enumerate(rc_npz["assay_ids"])}
    rbns_npz = np.load(PAN_DIR / "encode_rbns_all.npz", allow_pickle=True)
    da_npz = np.load(PAN_DIR / "direct_and_affdb.npz", allow_pickle=True)

    rng = np.random.default_rng(20261240 + gpu_id * 71)
    bank_out = {}
    t0 = time.perf_counter()

    for ii, meta in enumerate(items):
        cid = meta["construct_id"]
        seqs_raw, lens_raw, ys_raw, higher = _extract_construct_sequences(
            meta, rc_idx, rc_sp, rc_sig, rc_aid_to_col, u_seq, u_len, rbns_npz, da_npz
        )
        seqs_l, ys_l, L_c = _select_uniform_length_subset(seqs_raw, lens_raw, ys_raw, higher)
        ok_rows = np.all(seqs_l < 4, axis=1)
        seqs_l, ys_l = seqs_l[ok_rows], ys_l[ok_rows]
        if len(seqs_l) < 12:
            seqs_l = np.clip(seqs_raw[:, :L_c], 0, 3)
            ys_l = ys_raw

        order = np.argsort(-ys_l if higher else ys_l)
        n_tot = len(order)
        n_top = max(4, min(n_tot // 2, max(16, int(0.20 * n_tot))))
        n_bot_start = max(n_top, min(n_tot - 4, int(0.65 * n_tot)))
        pos_pool = seqs_l[order[:n_top]]
        neg_pool = seqs_l[order[n_bot_start:]]

        pi = rng.choice(len(pos_pool), size=N_POS_PER_C, replace=(len(pos_pool) < N_POS_PER_C))
        ni = rng.choice(len(neg_pool), size=N_NEG_PER_C, replace=(len(neg_pool) < N_NEG_PER_C))
        all_np = np.concatenate([pos_pool[pi], neg_pool[ni]], axis=0)
        labels_np = np.concatenate([np.ones(N_POS_PER_C, dtype=np.float32), -np.ones(N_NEG_PER_C, dtype=np.float32)], axis=0)

        pids, ppad, p_vlen = encode_protein_esmc(meta["prot_seq"], prot_tok, max_len=MAX_PROT_LEN, device=device)
        with torch.no_grad():
            pemb = sota.encode_protein_once(pids).to(torch.float32)
            emb_out = sota.model.prot_model.logits(
                _BatchedESMProteinTensor(sequence=pids),
                LogitsConfig(sequence=False, return_embeddings=True),
            )
            raw_e = emb_out.embeddings[0, 1 : p_vlen - 1, :].to(torch.float32)
            esmc_1920 = torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1)
        p_sum = pemb[0, 1 : p_vlen - 1, :].mean(dim=0)

        tok_t = torch.from_numpy(all_np).to(device=device, dtype=torch.long)
        h_p, l4_p, _, _, _, _ = forward_prorb_raw(sota, tok_t, pemb, ppad, p_vlen, use_bf16=True, chunk_b=48)
        _, bpp_p = compute_vienna_bpp_batch(tok_t, mask_token_id=MASK_ID, cache=bpp_cache)
        d_psi = compute_reference_contrast_seq_features(tok_t, bpp_p)
        h_pool = pool_hidden_128(h_p)

        bank_out[cid] = {
            "cid": cid,
            "clan": meta["clan"],
            "L": L_c,
            "p_sum": p_sum.cpu().to(torch.float32),
            "esmc_1920": esmc_1920.cpu().to(torch.float32),
            "toks": torch.from_numpy(all_np).to(torch.uint8),
            "labels": torch.from_numpy(labels_np),
            "h_pure": h_p.cpu().to(torch.float16),
            "pure_l4": l4_p.cpu().to(torch.float16),
            "bpp_p": bpp_p.cpu().to(torch.float16),
            "delta_psi": d_psi.cpu().to(torch.float16),
            "h_pool": h_pool.cpu().to(torch.float16),
        }
        if (ii + 1) % 24 == 0 or (ii + 1) == len(items):
            print(f"[ICL Bank GPU {gpu_id}] {ii+1}/{len(items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    p_chunk = TMP_ICL_BANK / f"icl_gpu{gpu_id}.pt"
    torch.save(bank_out, p_chunk)
    return {"gpu_id": gpu_id, "n": len(bank_out), "mb": round(p_chunk.stat().st_size / (1024 * 1024), 2)}


def _train_meta_icl_worker(args: tuple[int, list[int]]) -> list[dict]:
    gpu_id, seeds = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    merged = {}
    for g in range(4):
        merged.update(torch.load(TMP_ICL_BANK / f"icl_gpu{g}.pt", map_location="cpu", weights_only=False))
    cids = sorted(merged.keys())
    n_c = len(cids)
    Lmax = max(merged[c]["L"] for c in cids)
    N_SEQ = N_POS_PER_C + N_NEG_PER_C

    # Pre-pack compact tensors onto GPU VRAM once (< 200 MB!)
    toks_g = torch.zeros((n_c, N_SEQ, Lmax), dtype=torch.long)
    h_g = torch.zeros((n_c, N_SEQ, Lmax, 64), dtype=torch.float16)
    l4_g = torch.zeros((n_c, N_SEQ, Lmax, 4), dtype=torch.float16)
    bp_g = torch.zeros((n_c, N_SEQ, Lmax), dtype=torch.float16)
    valid_g = torch.zeros((n_c, N_SEQ, Lmax), dtype=torch.bool)
    dpsi_g = torch.zeros((n_c, N_SEQ, 92), dtype=torch.float32)
    hpool_g = torch.zeros((n_c, N_SEQ, 128), dtype=torch.float32)
    p_sum_g = torch.zeros((n_c, 64), dtype=torch.float32)
    e_sum_g = torch.zeros((n_c, 1920), dtype=torch.float32)
    len_g = torch.zeros((n_c,), dtype=torch.long)

    non_rrm_idx = []
    for ci, cid in enumerate(cids):
        d = merged[cid]
        L = d["L"]
        toks_g[ci, :, :L] = d["toks"].long()
        h_g[ci, :, :L] = d["h_pure"]
        l4_g[ci, :, :L] = d["pure_l4"]
        bp_g[ci, :, :L] = d["bpp_p"]
        valid_g[ci, :, :L] = True
        dpsi_g[ci] = d["delta_psi"].float()
        hpool_g[ci] = d["h_pool"].float()
        p_sum_g[ci] = d["p_sum"]
        e_sum_g[ci] = d["esmc_1920"]
        len_g[ci] = L
        if d["clan"] != "RRM":
            non_rrm_idx.append(ci)

    toks_g = toks_g.to(device); h_g = h_g.to(device); l4_g = l4_g.to(device)
    bp_g = bp_g.to(device); valid_g = valid_g.to(device)
    dpsi_g = dpsi_g.to(device); hpool_g = hpool_g.to(device)
    p_sum_g = p_sum_g.to(device); e_sum_g = e_sum_g.to(device); len_g = len_g.to(device)
    all_idx_arr = np.arange(n_c)
    div_idx_arr = np.array(non_rrm_idx, dtype=np.int64) if non_rrm_idx else all_idx_arr

    results = []
    for sd in seeds:
        t0 = time.perf_counter()
        torch.manual_seed(20264000 + sd * 17)
        rng = np.random.default_rng(20264000 + sd * 41)

        # Anchor pocket representation from frozen Role-MoE (No-DG) 3x checkpoint of same seed
        _, res_anchor, _ = load_step3_checkpoint(STEP3_CKPT_DIR / f"role_moe_no_dg_3x_s{sd}.pt", device)
        for p in res_anchor.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            z_p_all, _ = res_anchor.pocket_encoder(
                prot_summary=p_sum_g, esmc_summary=e_sum_g, seq_len=1,
            )
            z_p_all = z_p_all.squeeze(1).detach()  # [n_c, 128]

        icl = AmortizedMetaICLModule().to(device)
        opt = torch.optim.AdamW(icl.parameters(), lr=1.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPISODE_STEPS, eta_min=1e-4)

        last_cls_l, last_dpo_l, last_ce_l = 0.0, 0.0, 0.0
        for step in range(1, EPISODE_STEPS + 1):
            # 50% diverse/non-RRM clan-holdout focus, 50% uniform across all 286 constructs
            ep_cids = []
            for _ in range(EPISODE_BATCH):
                if rng.random() < 0.50:
                    ep_cids.append(int(div_idx_arr[rng.integers(0, len(div_idx_arr))]))
                else:
                    ep_cids.append(int(all_idx_arr[rng.integers(0, n_c)]))

            max_k = 16
            sup_dpsi = torch.zeros((EPISODE_BATCH, max_k, 92), device=device)
            sup_hpool = torch.zeros((EPISODE_BATCH, max_k, 128), device=device)
            sup_y = torch.zeros((EPISODE_BATCH, max_k, 1), device=device)
            sup_m = torch.zeros((EPISODE_BATCH, max_k), dtype=torch.bool, device=device)
            has_k_t = torch.zeros((EPISODE_BATCH,), dtype=torch.bool, device=device)

            # 4 positive + 4 negative disjoint queries per episode
            q_seq_idx = torch.zeros((EPISODE_BATCH, 8), dtype=torch.long, device=device)
            q_labels = torch.zeros((EPISODE_BATCH, 8), dtype=torch.float32, device=device)
            for bi, ci in enumerate(ep_cids):
                k = int(SHOT_CHOICES[rng.integers(0, len(SHOT_CHOICES))])
                p_perm = rng.permutation(N_POS_PER_C)
                n_perm = rng.permutation(N_NEG_PER_C) + N_POS_PER_C
                if k == 1:
                    s_pos, s_neg = p_perm[:1], np.array([], dtype=np.int64)
                    q_pos, q_neg = p_perm[1:5], n_perm[:4]
                elif k >= 2:
                    kp = k // 2
                    kn = k - kp
                    s_pos, s_neg = p_perm[:kp], n_perm[:kn]
                    q_pos, q_neg = p_perm[kp : kp + 4], n_perm[kn : kn + 4]
                else:
                    s_pos, s_neg = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
                    q_pos, q_neg = p_perm[:4], n_perm[:4]

                idx_s = np.concatenate([s_pos, s_neg])
                if len(idx_s) > 0:
                    ys_s = np.concatenate([np.ones(len(s_pos)), -np.ones(len(s_neg))])
                    perm_s = rng.permutation(len(idx_s))
                    idx_s, ys_s = idx_s[perm_s], ys_s[perm_s]
                    it = torch.from_numpy(idx_s).to(device)
                    sup_dpsi[bi, : len(idx_s)] = dpsi_g[ci, it]
                    sup_hpool[bi, : len(idx_s)] = hpool_g[ci, it]
                    sup_y[bi, : len(idx_s), 0] = torch.from_numpy(ys_s).to(device, dtype=torch.float32)
                    sup_m[bi, : len(idx_s)] = True
                    has_k_t[bi] = True

                q_all = np.concatenate([q_pos, q_neg])
                q_seq_idx[bi] = torch.from_numpy(q_all).to(device)
                q_labels[bi, :4] = 1.0

            ep_c_t = torch.tensor(ep_cids, dtype=torch.long, device=device)
            z_p_ep = z_p_all[ep_c_t]
            z_icl, p_shift = icl.encode_support(z_p_ep, sup_dpsi, sup_hpool, sup_y, sup_m)

            # Flatten [B_ep, 8] queries -> [B_ep*8]
            Lm = int(len_g[ep_c_t].max().item())
            ci_flat = ep_c_t.unsqueeze(1).expand(-1, 8).reshape(-1)
            si_flat = q_seq_idx.reshape(-1)
            z_icl_flat = z_icl.unsqueeze(1).expand(-1, 8, -1).reshape(-1, 128)
            has_k_flat = has_k_t.unsqueeze(1).expand(-1, 8).reshape(-1)
            qlab_flat = q_labels.reshape(-1)

            q_tok = toks_g[ci_flat, si_flat, :Lm]
            q_h = h_g[ci_flat, si_flat, :Lm].float()
            q_l4 = l4_g[ci_flat, si_flat, :Lm].float()
            q_bp = bp_g[ci_flat, si_flat, :Lm].float()
            q_val = valid_g[ci_flat, si_flat, :Lm]
            q_dpsi = dpsi_g[ci_flat, si_flat]
            q_hp = hpool_g[ci_flat, si_flat]

            # 1) Prototype classification loss (k > 0 only)
            sc = icl.score_candidates(q_dpsi, q_hp, z_icl_flat)
            if bool(has_k_flat.any().item()):
                l_cls = F.binary_cross_entropy_with_logits(sc[has_k_flat], qlab_flat[has_k_flat])
            else:
                l_cls = sc.new_tensor(0.0)

            # 2) Site-conditioned generative modulation losses (25% masked/corrupted query positions)
            rand_m = (torch.rand((ci_flat.shape[0], Lm), device=device) < 0.25) & q_val
            rand_flip = torch.randint(1, 4, (ci_flat.shape[0], Lm), device=device)
            cor_tok = torch.where(rand_m, (q_tok + rand_flip) % 4, q_tok)
            dl_icl, dg_icl = icl.compute_site_modulations(cor_tok, q_h, q_bp, z_icl_flat)
            adapt_l4 = q_l4 + dl_icl

            # Preference DPO-style margin on active site log-probs (pos vs neg within episode)
            lp_a = F.log_softmax(adapt_l4, dim=-1).gather(-1, q_tok.unsqueeze(-1)).squeeze(-1)
            lp_b = F.log_softmax(q_l4, dim=-1).gather(-1, q_tok.unsqueeze(-1)).squeeze(-1)
            qf = q_val.float()
            dlp = ((lp_a - lp_b) * qf).sum(-1) / qf.sum(-1).clamp_min(1.0)
            dlp_2d = dlp.reshape(EPISODE_BATCH, 8)
            dpo_m = 2.0 * (dlp_2d[:, :4].mean(dim=1) - dlp_2d[:, 4:].mean(dim=1))
            if bool(has_k_t.any().item()):
                l_dpo = -F.logsigmoid(dpo_m[has_k_t]).mean()
            else:
                l_dpo = dlp.new_tensor(0.0)

            # Positive binder masked restoration CE
            pos_m = (qlab_flat > 0.5) & has_k_flat
            if bool(pos_m.any().item()):
                ce_tok = F.cross_entropy(adapt_l4[pos_m].transpose(1, 2), q_tok[pos_m], reduction="none")
                rm_p = rand_m[pos_m].float()
                l_ce = (ce_tok * rm_p).sum() / rm_p.sum().clamp_min(1.0)
                l_gate = F.binary_cross_entropy_with_logits(dg_icl[pos_m][q_val[pos_m]], rand_m[pos_m][q_val[pos_m]].float())
            else:
                l_ce = dlp.new_tensor(0.0)
                l_gate = dlp.new_tensor(0.0)

            # Gentle regularization on pocket_shift magnitude
            l_reg = 0.01 * (p_shift ** 2).mean()
            loss = l_cls + 0.80 * l_dpo + 0.40 * l_ce + 0.25 * l_gate + l_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(icl.parameters(), 1.0)
            opt.step()
            sched.step()
            last_cls_l = float(l_cls.item())
            last_dpo_l = float(l_dpo.item())
            last_ce_l = float(l_ce.item())

        # Verify exact k=0 zero identity before saving
        with torch.no_grad():
            z0, ps0 = icl.encode_support(z_p_all[:2], None, None, None, None)
            assert float(z0.abs().max()) == 0.0 and float(ps0.abs().max()) == 0.0

        ck_p = CKPT_OUT / f"meta_icl_3x_s{sd}.pt"
        torch.save({
            "seed": sd,
            "anchor_backbone": f"role_moe_no_dg_3x_s{sd}",
            "episode_steps": EPISODE_STEPS,
            "n_constructs": n_c,
            "state_dict": {k: v.detach().cpu() for k, v in icl.state_dict().items()},
            "final_cls_loss": round(last_cls_l, 5),
            "final_dpo_loss": round(last_dpo_l, 5),
            "final_ce_loss": round(last_ce_l, 5),
        }, ck_p)
        dt_s = time.perf_counter() - t0
        rec = {
            "seed": sd, "final_cls_loss": round(last_cls_l, 4),
            "final_dpo_loss": round(last_dpo_l, 4), "final_ce_loss": round(last_ce_l, 4),
            "sec": round(dt_s, 1),
        }
        results.append(rec)
        print(f"[Meta-ICL GPU {gpu_id}] seed={sd} done in {dt_s:.1f}s | cls={last_cls_l:.4f} dpo={last_dpo_l:.4f} ce={last_ce_l:.4f}", flush=True)
    return results


# =============================================================================
# PART B: Isolated Selection_Cal (10 valid constructs) AFK Calibration
# =============================================================================
def _fit_val_oracle_in_mem(tr_seq, tr_len, tr_y, te_seq, te_len, te_y, device):
    n_tr, max_l = tr_seq.shape
    def to_oh(sm, lv):
        oh = torch.zeros((len(sm), max_l, 4), dtype=torch.float32)
        mk = torch.zeros((len(sm), max_l), dtype=torch.bool)
        sm_t = torch.from_numpy(sm.astype(np.int64))
        lv_t = torch.from_numpy(lv.astype(np.int64))
        for j in range(max_l):
            v = j < lv_t
            mk[:, j] = v
            idx_j = sm_t[v, j].clamp(0, 3)
            oh[v, j, idx_j] = 1.0
        return oh.to(device), mk.to(device)
    oh_tr, m_tr = to_oh(tr_seq, tr_len)
    oh_te, m_te = to_oh(te_seq, te_len)
    y_tr_t = torch.from_numpy(tr_y.astype(np.float32)).to(device)

    torch.manual_seed(11)
    model = VariableLengthRNASpecificityNet(hidden_ch=64, gru_dim=64, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    bsz = 256
    for _ in range(20):
        model.train()
        rp = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, bsz):
            bi = rp[st : st + bsz]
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
                    loss_reg = loss_reg + 0.35 * loss_rank
            loss_reg.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        preds_te = model(oh_te, m_te).cpu().numpy().astype(np.float64)
    rho = float(spearmanr(te_y, preds_te).statistic)
    cut = float(np.quantile(te_y, 0.90))
    return model, rho, cut


def _calibrate_afk_worker(args: tuple[int, list[dict]]) -> list[dict]:
    gpu_id, cal_items = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bpp_cache = ViennaBPPCache(max_size=8192, temperature_c=25.0)
    g1 = Base1RNAtranslatorGenerator(ROOT, device=device)
    g2 = Base2ProRBModeAGenerator(ROOT, device=device)
    g3 = Base3StructRFMViennaGenerator(ROOT, device=device)
    g4 = Base4AptaTransMCTSGenerator(ROOT, device=device)
    sota = g2.sota
    prot_tok = g2.prot_tok
    gate, res, _ = load_step3_checkpoint(STEP3_CKPT_DIR / "role_moe_no_dg_3x_s11.pt", device)

    u_npz = np.load(UP_RC_NPZ, allow_pickle=True)
    rc_npz = np.load(PAN_DIR / "rnacompete_244_seta.npz", allow_pickle=True)
    rc_aid_to_col = {str(a): i for i, a in enumerate(rc_npz["assay_ids"])}
    rbns_npz = np.load(PAN_DIR / "encode_rbns_all.npz", allow_pickle=True)

    out_records = []
    for meta in cal_items:
        cid = meta["construct_id"]
        plat = meta["platform"]
        if plat == "RNAcompete_2013":
            col = rc_aid_to_col[meta["assay_id"]]
            y_all = rc_npz["signals"][:, col].astype(np.float32)
            m1 = (rc_npz["splits"] == 1) & np.isfinite(y_all)
            m3 = (rc_npz["splits"] == 3) & np.isfinite(y_all)
            tr_seq = u_npz["seq"][rc_npz["npz_indices"][m1]]
            tr_len = u_npz["length"][rc_npz["npz_indices"][m1]]
            tr_y = y_all[m1]
            te_seq = u_npz["seq"][rc_npz["npz_indices"][m3]]
            te_len = u_npz["length"][rc_npz["npz_indices"][m3]]
            te_y = y_all[m3]
            L_nat = int(round(float(np.median(te_len))))
        else:
            g = meta["gene"]
            sp = rbns_npz[f"{g}__sp"]
            m1, m3 = (sp == 1), (sp == 3)
            tr_seq, tr_len, tr_y = rbns_npz[f"{g}__seq"][m1], rbns_npz[f"{g}__len"][m1], rbns_npz[f"{g}__z"][m1].astype(np.float32)
            te_seq, te_len, te_y = rbns_npz[f"{g}__seq"][m3], rbns_npz[f"{g}__len"][m3], rbns_npz[f"{g}__z"][m3].astype(np.float32)
            L_nat = int(round(float(np.median(te_len))))

        val_mdl, val_rho, val_cut = _fit_val_oracle_in_mem(tr_seq, tr_len, tr_y, te_seq, te_len, te_y, device)
        if val_rho < 0.50:
            print(f"[Cal SKIP] {cid} val_rho={val_rho:.3f} < 0.50", flush=True)
            continue

        # Generate MultiBase-100 (4 x 25) drafts
        sd_b = 20264100 + abs(hash(cid)) % 10000
        per_b = {
            "Base-1": g1.generate(meta["prot_seq"], L_nat, n_candidates=25, seed=sd_b + 1),
            "Base-2": g2.generate(meta["prot_seq"], L_nat, n_candidates=25, seed=sd_b + 2),
            "Base-3": g3.generate(meta["prot_seq"], L_nat, n_candidates=25, seed=sd_b + 3),
            "Base-4": g4.generate(meta["prot_seq"], L_nat, n_candidates=25, seed=sd_b + 4),
        }
        d_mix = build_iso_budget_multibase_pool(per_b, total_m=100)
        init_seqs = [x["rna_seq"] for x in d_mix]
        init_toks = encode_seqs(init_seqs, device)

        pids, ppad, p_vlen = encode_protein_esmc(meta["prot_seq"], prot_tok, max_len=MAX_PROT_LEN, device=device)
        with torch.no_grad():
            pemb_1 = sota.encode_protein_once(pids).to(torch.float32)
            emb_out = sota.model.prot_model.logits(
                _BatchedESMProteinTensor(sequence=pids),
                LogitsConfig(sequence=False, return_embeddings=True),
            )
            raw_e = emb_out.embeddings[0, 1 : p_vlen - 1, :].to(torch.float32)
            esmc_1 = torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1).unsqueeze(0)

        h1, l4_1, rp1, pr1, rr_cpx1, fm4_1 = forward_prorb_raw(sota, init_toks, pemb_1, ppad, p_vlen, use_bf16=True, chunk_b=50)
        bpp_sym1, bpp1 = compute_vienna_bpp_batch(init_toks, mask_token_id=MASK_ID, cache=bpp_cache)
        p1_cache = {
            "h_pure": h1, "pure_l4": l4_1, "attn_rp": rp1, "attn_pr": pr1,
            "attn_rr_cpx": rr_cpx1, "fm_4": fm4_1, "bpp_sym": bpp_sym1, "bpp_p": bpp1,
        }
        ref = run_refinement_from_pass1(
            init_toks, p1_cache, None, sota, pemb_1, ppad, p_vlen, esmc_1,
            gate, res, bpp_cache, condition="regime_adaptive_structural_review",
            seed=sd_b, use_bf16=True, chunk_b=50, gate_threshold=0.35,
        )
        ref_seqs = ref["seqs"]
        t5_cons = score_rnatranslator_consensus_batch(g1, meta["prot_seq"], ref_seqs, batch_size=64)
        # Recompute final-pass saliency & token margin for multiplicity feature
        rtoks = encode_seqs(ref_seqs, device)
        with torch.no_grad():
            hf, l4f, _, prf, _, _ = forward_prorb_raw(sota, rtoks, pemb_1, ppad, p_vlen, use_bf16=True, chunk_b=50)
            sal_np = (float(L_nat) * normalized_distribution(prf).mean(dim=(1, 2))).cpu().numpy()
            tok_lp = F.log_softmax(l4f, dim=-1).gather(-1, rtoks.unsqueeze(-1)).squeeze(-1).cpu().numpy() - math.log(0.25)
        _, reg_mult = compute_multiplicity_profile_score(sal_np, tok_lp)
        d_epist, _ = compute_epistemic_pocket_distance(esmc_1, res, k_shots=0)

        from run_step2_multibase_draft_profiling import struct_bin
        oh_r, mk_r = seqs_to_onehot(ref_seqs, device)
        with torch.no_grad():
            preds = val_mdl(oh_r, mk_r).cpu().numpy().astype(np.float64)
        y_hit = (preds >= val_cut).astype(np.float64)
        out_records.append({
            "cid": cid, "platform": plat, "val_rho": round(val_rho, 4),
            "d_epist": round(d_epist, 4), "y_hit_rate": round(float(y_hit.mean()), 4),
            "adapted_lp": ref["adapted_lp"], "t5_cons": t5_cons, "reg_mult": reg_mult,
            "cauchy_djs": ref["cauchy_djs"], "gate_conf": ref["gate_conf"], "struct_score": ref["struct_score"],
            "y_hit": y_hit, "seqs": ref_seqs,
            "struct_bins": [struct_bin(float(x)) for x in ref["bpp_mean"]],
            "srcs": [x["source_base"] for x in d_mix],
        })
        print(f"[Cal GPU {gpu_id}] {cid} rho={val_rho:.3f} d_ep={d_epist:.3f} hit_rate={100*y_hit.mean():.1f}%", flush=True)
    return out_records


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    reuse_bank = ("--reuse-bank" in sys.argv) and all((TMP_ICL_BANK / f"icl_gpu{g}.pt").exists() for g in range(4))
    if not reuse_bank:
        if TMP_ICL_BANK.exists():
            shutil.rmtree(TMP_ICL_BANK)
        TMP_ICL_BANK.mkdir(parents=True, exist_ok=True)

    cat = json.loads((PAN_DIR / "panrbp300_catalog.json").read_text(encoding="utf-8"))
    s3_items = [r for r in cat if "3x" in r.get("train_scales", [])]
    assert len(s3_items) == 286
    for r in s3_items:
        assert r["role"] in ("Train_Pool", "Eval_Tier1_Seen")
        assert not (VIRAL_RE.search(r["construct_id"]) or VIRAL_RE.search(r["gene"]))
    cal_items = [r for r in cat if r["construct_id"] in VALID_CAL_CIDS]
    assert len(cal_items) == 10, f"Expected 10 valid Selection_Cal items, got {len(cal_items)}"

    cal_only = ("--cal-only" in sys.argv) and all((CKPT_OUT / f"meta_icl_3x_s{s}.pt").exists() for s in SEEDS_5)
    mp.set_start_method("spawn", force=True)
    if cal_only:
        bank_mb = 0.0
        tr_summary = [{"seed": s, "reused": True} for s in SEEDS_5]
        print("=== Reusing all 5 saved Meta-ICL checkpoints (--cal-only) ===", flush=True)
    else:
        if reuse_bank:
            bank_mb = sum((TMP_ICL_BANK / f"icl_gpu{g}.pt").stat().st_size for g in range(4)) / (1024 * 1024)
            print(f"=== Reusing cached Meta-ICL Bank: {bank_mb:.1f} MB ===", flush=True)
        else:
            print(f"=== Step 4B Part A: Extracting Meta-ICL Bank for {len(s3_items)} Scale-3x constructs ===", flush=True)
            shards = [s3_items[g::4] for g in range(4)]
            with cf.ProcessPoolExecutor(max_workers=4) as ex:
                ext_res = list(ex.map(_extract_icl_bank_worker, [(g, shards[g]) for g in range(4)]))
            bank_mb = sum(x["mb"] for x in ext_res)
            print(f"=== Meta-ICL Bank Ready: {bank_mb:.1f} MB ===", flush=True)

        print("=== Step 4B Part A: Training 5-Seed AmortizedMetaICLModule ===", flush=True)
        seed_shards = [list(SEEDS_5[g::4]) for g in range(4)]
        with cf.ProcessPoolExecutor(max_workers=4) as ex:
            tr_lists = list(ex.map(_train_meta_icl_worker, [(g, seed_shards[g]) for g in range(4) if seed_shards[g]]))
        tr_summary = [r for lst in tr_lists for r in lst]
        if TMP_ICL_BANK.exists():
            shutil.rmtree(TMP_ICL_BANK)

    print(f"=== Step 4B Part B: Isolated Selection_Cal ({len(cal_items)} constructs) AFK Calibration ===", flush=True)
    cal_shards = [cal_items[g::4] for g in range(4)]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        cal_lists = list(ex.map(_calibrate_afk_worker, [(g, cal_shards[g]) for g in range(4) if cal_shards[g]]))
    cal_recs = [r for lst in cal_lists for r in lst]
    assert len(cal_recs) >= 6, f"Too few qualified Selection_Cal constructs: {len(cal_recs)}"

    afk = AFKCalibratorAndETDSelector()
    params = afk.fit_on_selection_cal(cal_recs)
    afk.save(OUT_DIR / "afk_calibration_params.json")

    st = shutil.disk_usage("/")
    free_gb = st.free / (1024 ** 3)
    step4b_sum = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "pnu141_free_disk_gb": round(free_gb, 2),
        "icl_bank_mb_cleaned": round(bank_mb, 2),
        "meta_icl_runs": tr_summary,
        "selection_cal_constructs": [
            {"cid": r["cid"], "platform": r["platform"], "val_rho": r["val_rho"], "d_epist": r["d_epist"], "y_hit_rate": r["y_hit_rate"]}
            for r in cal_recs
        ],
        "afk_calibration_params": params,
    }
    (OUT_DIR / "step4b_training_and_cal_summary.json").write_text(json.dumps(step4b_sum, indent=2) + "\n", encoding="utf-8")
    print(f"=== Step 4B COMPLETE in {step4b_sum['elapsed_sec']}s | free_disk={free_gb:.2f} GB ===", flush=True)
    print(json.dumps(params, indent=2), flush=True)


if __name__ == "__main__":
    main()
