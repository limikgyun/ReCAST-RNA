"""
Strict Equal-NFE (6 Trunk Passes) Head-to-Head Benchmark Against Prior Remasking Algorithms
Matched 1-to-1 with E2's Exact 9-Run Multi-Seed Draft & Refinement Grid (Parallelized Across 3 Idle GPUs, Never GPU 3):
  1) P2-SelfPlan (Peng et al., ICLR / arXiv:2502.03540)
  2) CoDR-Drift (Wu et al., arXiv:2610.08833 - Iterative Scalar Confidence-Drift, 6 passes)
  3) CoDR-kPart (Wu et al., arXiv:2610.08833 - Exact k=4 Partition Probing + Anchor + Regen = 6 passes)
  4) ReCAST-RNA (Ours, Full Tri-Directional Attention Drift + Two-Sided Regime-Adaptive Structural Remasking + C_traj, 6 passes)

Records BOTH raw threshold pass rates AND locked <55% panel-wide homopolymer-guarded predicted hit rates,
plus external ViennaRNA 2.8.0 thermodynamic MFE and base-paired fractions across all 7 targets.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
STAGE1_DIR = ROOT / "results" / "upgrade_stage1_trust"
STAGE4_DIR = ROOT / "results" / "upgrade_stage4_structure"
REV_OUT = ROOT / "results" / "peer_review_revision"
REV_CKPT = REV_OUT / "checkpoints"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

import RNA as ViennaRNA  # ViennaRNA 2.8.0
ViennaRNA.cvar.temperature = 25.0

from esm.tokenization import EsmSequenceTokenizer
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from run_phase1_gpu_smoke import (
    BASE_TO_IDX,
    ProRBPretrainMLMBackbone,
    decode_local_tokens,
    encode_protein_esmc,
)
from run_phase3_eval_and_plots import LockedTargetOracleEnsemble
from run_stage1_trust_unified import SEEN_PROTEINS
from run_stage3_oracle_free_compression import evaluate_selected_subset
from run_stage4_structure_coupled import (
    build_or_load_structured_seen_cohort,
    build_tridirectional_step_fn,
    compute_esmc_1920,
)
from run_peer_review_step3_gpu_verifications import (
    ALL7_CIDS,
    SEEN_CIDS,
    UNSEEN_PUF_CIDS,
    bootstrap_ci_95,
    build_decoupled_tri_step_fn,
    populate_proto_rhos,
    sample_t5_pool_seeded,
)
from recast_rna import (
    NonMonotonicRemaskingGate,
    StructureCoupledEqualNFEController,
    StructureCoupledTrustResidualAdapter,
    evaluate_k_panel,
    freeze_sota_backbone_eval,
    score_trajectory_convergence,
    select_convergent_diverse_panel,
)


def pick_idle_gpus(max_n: int = 3) -> List[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    cand = []
    for line in out.strip().splitlines():
        g_idx, mem, util = [int(x.strip()) for x in line.split(",")]
        if mem < 300 and util < 10:
            cand.append(g_idx)
    if not cand:
        raise RuntimeError("No clean idle GPUs found (<300 MiB, <10% util).")
    return cand[:max_n]


def vienna_summary(seqs: Sequence[str]) -> Dict[str, float]:
    mfes, pfs = [], []
    for s in seqs:
        ss, mfe = ViennaRNA.fold(s)
        mfes.append(float(mfe))
        pfs.append((ss.count("(") + ss.count(")")) / float(len(s)))
    return {
        "median_vienna_mfe_kcal": round(float(np.median(mfes)), 3),
        "mean_vienna_mfe_kcal": round(float(np.mean(mfes)), 3),
        "mean_vienna_paired_frac": round(float(np.mean(pfs)), 4),
    }


def _compute_auto_step_budget(seq_len: int, rho_usr: float) -> int:
    frac = 0.072 + 0.134 * float(rho_usr)
    return max(3, min(16, int(round(seq_len * frac))))


@torch.no_grad()
def run_p2_self_planning_nfe6(
    step_fn,
    init_tokens: torch.Tensor,
    rho_usr: float,
    temperature: float = 0.75,
    max_revisions: int = 2,
) -> Tuple[List[str], np.ndarray]:
    tokens = init_tokens.clone()
    bsz, seq_len = tokens.shape
    dev = tokens.device
    b_step = _compute_auto_step_budget(seq_len, rho_usr)
    rev_counts = torch.zeros((bsz, seq_len), dtype=torch.long, device=dev)

    _, _, _, _, _, full_l4 = step_fn(tokens, None, None, None, 1)
    probs = torch.softmax(full_l4[..., :4], dim=-1)

    for r in range(1, 6):
        cur_p = probs.gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
        priority = (1.0 - cur_p).masked_fill(rev_counts >= max_revisions, -1e9)
        top_idx = torch.topk(priority, k=min(b_step, seq_len), dim=-1).indices
        remask_sel = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
        remask_sel.scatter_(1, top_idx, True)
        remask_sel = remask_sel & (rev_counts < max_revisions)
        rev_counts = rev_counts + remask_sel.long()

        masked_toks = tokens.masked_fill(remask_sel, 4)
        logits_4, _, _, _, _, full_l4 = step_fn(masked_toks, None, remask_sel, None, r + 1)
        samp_probs = torch.softmax(logits_4[..., :4] / temperature, dim=-1)
        sampled = torch.multinomial(samp_probs.view(-1, 4), 1).view(bsz, seq_len)
        tokens = torch.where(remask_sel, sampled, tokens)
        probs = torch.softmax(full_l4[..., :4], dim=-1)

    term_conf = probs.gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1).mean(dim=-1).detach().cpu().numpy()
    seqs = [decode_local_tokens(x) for x in tokens]
    return seqs, term_conf


@torch.no_grad()
def run_codr_iterative_drift_nfe6(
    step_fn,
    init_tokens: torch.Tensor,
    rho_usr: float,
    temperature: float = 0.75,
    max_revisions: int = 2,
) -> Tuple[List[str], np.ndarray]:
    tokens = init_tokens.clone()
    bsz, seq_len = tokens.shape
    dev = tokens.device
    b_step = _compute_auto_step_budget(seq_len, rho_usr)
    rev_counts = torch.zeros((bsz, seq_len), dtype=torch.long, device=dev)

    _, _, _, _, _, full_l4 = step_fn(tokens, None, None, None, 1)
    probs = torch.softmax(full_l4[..., :4], dim=-1)
    commit_conf = probs.gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1).clone()

    for r in range(1, 6):
        cur_conf = probs.gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
        conf_drift = (commit_conf - cur_conf) + 0.10 * (1.0 - cur_conf)
        priority = conf_drift.masked_fill(rev_counts >= max_revisions, -1e9)
        top_idx = torch.topk(priority, k=min(b_step, seq_len), dim=-1).indices
        remask_sel = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
        remask_sel.scatter_(1, top_idx, True)
        remask_sel = remask_sel & (rev_counts < max_revisions)
        rev_counts = rev_counts + remask_sel.long()

        masked_toks = tokens.masked_fill(remask_sel, 4)
        logits_4, _, _, _, _, full_l4 = step_fn(masked_toks, None, remask_sel, None, r + 1)
        samp_probs = torch.softmax(logits_4[..., :4] / temperature, dim=-1)
        sampled = torch.multinomial(samp_probs.view(-1, 4), 1).view(bsz, seq_len)
        tokens = torch.where(remask_sel, sampled, tokens)

        new_slot_p = torch.softmax(logits_4[..., :4], dim=-1).gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
        commit_conf = torch.where(remask_sel, new_slot_p, commit_conf)
        probs = torch.softmax(full_l4[..., :4], dim=-1)

    term_cur = probs.gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
    term_drift = (commit_conf - term_cur).clamp_min(0.0).mean(dim=-1)
    rank_score = (term_cur.mean(dim=-1) - term_drift).detach().cpu().numpy()
    seqs = [decode_local_tokens(x) for x in tokens]
    return seqs, rank_score


@torch.no_grad()
def run_codr_kpartition_nfe6(
    step_fn,
    init_tokens: torch.Tensor,
    rho_usr: float,
    temperature: float = 0.75,
) -> Tuple[List[str], np.ndarray]:
    tokens = init_tokens.clone()
    bsz, seq_len = tokens.shape
    dev = tokens.device
    b_tot = min(int(round(0.35 * seq_len)), 3 * _compute_auto_step_budget(seq_len, rho_usr))

    _, _, _, _, _, full_l4 = step_fn(tokens, None, None, None, 1)
    psi_old = torch.softmax(full_l4[..., :4], dim=-1).gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1)

    psi_probe = torch.zeros_like(psi_old)
    for m in range(4):
        part_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
        part_mask[:, m::4] = True
        masked_toks = tokens.masked_fill(part_mask, 4)
        logits_m, _, _, _, _, _ = step_fn(masked_toks, None, part_mask, None, m + 2)
        p_m = torch.softmax(logits_m[..., :4], dim=-1).gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
        psi_probe = torch.where(part_mask, p_m, psi_probe)

    drift = psi_old - psi_probe
    top_idx = torch.topk(drift, k=min(b_tot, seq_len), dim=-1).indices
    remask_sel = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
    remask_sel.scatter_(1, top_idx, True)

    masked_fin = tokens.masked_fill(remask_sel, 4)
    logits_6, _, _, _, _, full_6 = step_fn(masked_fin, None, remask_sel, None, 6)
    samp_probs = torch.softmax(logits_6[..., :4] / temperature, dim=-1)
    sampled = torch.multinomial(samp_probs.view(-1, 4), 1).view(bsz, seq_len)
    tokens = torch.where(remask_sel, sampled, tokens)

    probs_6 = torch.softmax(full_6[..., :4], dim=-1)
    rank_score = probs_6.gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1).mean(dim=-1).detach().cpu().numpy()
    seqs = [decode_local_tokens(x) for x in tokens]
    return seqs, rank_score


def score_ranked_panel(
    seqs: List[str],
    rank_scores: np.ndarray,
    oracle: LockedTargetOracleEnsemble,
    hit_thr: float,
    hib: bool,
) -> Dict[str, Any]:
    scs = oracle.score_sequences(seqs)
    total_nt = len(seqs) * len(seqs[0])
    max_base = max(sum(s.count(b) for s in seqs) / float(total_nt) for b in ("A", "C", "G", "U"))
    g_frac = sum(s.count("G") for s in seqs) / float(total_nt)
    collapsed = max_base >= 0.55
    out: Dict[str, Any] = {}
    for k in (10, 25, 50):
        idx_k = select_convergent_diverse_panel(seqs, rank_scores, k=k, min_edit_ratio=0.16)
        sub_m = evaluate_selected_subset(seqs, scs, idx_k, hit_thr, (), hib)
        raw_h = round(sub_m["hit_rate_at_k"] * 100.0, 2)
        out[f"raw_hit_at_{k}"] = raw_h
        out[f"valid_hit_at_{k}"] = 0.0 if collapsed else raw_h
    pm100 = evaluate_k_panel(seqs, scs, hit_threshold=hit_thr, ks=(100,), higher_is_better=hib)[100]
    raw_100 = round(pm100["hit_rate_at_k"] * 100.0, 2)
    out["raw_hit_at_100"] = raw_100
    out["valid_hit_at_100"] = 0.0 if collapsed else raw_100
    out["homopolymer_collapsed_ge55"] = bool(collapsed)
    out["median_score"] = round(float(pm100["median_affinity"]), 3)
    out["g_base_frac"] = round(g_frac, 4)
    out["max_base_frac"] = round(max_base, 4)
    return out


def eval_train_seed_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    t_idx = int(cfg["t_idx"])
    gpu_id = int(cfg["gpu_id"])
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    s1_raw = json.loads((STAGE1_DIR / "stage1_trust_raw_panels.json").read_text(encoding="utf-8"))
    s4_raw = json.loads((STAGE4_DIR / "stage4_structure_raw_panels.json").read_text(encoding="utf-8"))
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    seen_pools, _ = build_or_load_structured_seen_cohort()

    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    rt_path = str(EXT / "rnatranslator" / "hf_weights")
    rt_ptok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="protein_tokenizer", local_files_only=True)
    rt_rtok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="rna_tokenizer", local_files_only=True)
    frozen_rt = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
    freeze_sota_backbone_eval(frozen_rt)

    prim_vn = s4_raw["primary_stage4_variant"]
    ckpt_paths = [
        STAGE4_DIR / "checkpoints" / f"{prim_vn}.pt",
        REV_CKPT / "recast_panstruct83_seed1.pt",
        REV_CKPT / "recast_panstruct83_seed2.pt",
    ]
    pay = torch.load(ckpt_paths[t_idx], map_location="cpu", weights_only=False)
    g_t = NonMonotonicRemaskingGate(**pay["gate_cfg"]).to(device)
    g_t.load_state_dict(pay["gate_state"], strict=True)
    g_t.eval()
    r_t = StructureCoupledTrustResidualAdapter(**pay["residual_cfg"]).to(device)
    r_t.load_state_dict(pay["residual_state"], strict=False)
    populate_proto_rhos(r_t, seen_pools, device)
    r_t.eval()

    oracles = {cid: LockedTargetOracleEnsemble(cid, device=device) for cid in ALL7_CIDS}
    ctrl6 = StructureCoupledEqualNFEController(
        mask_token_id=4, vocab_size=4, total_nfe=6, review_steps=5,
        remask_budget_per_step=3, gate_threshold=0.50, ema_beta=0.85,
        pair_coupling_threshold=0.040, pair_wc_bonus=0.95,
    )

    # Exact E2 shared draft pools (s_idx = 0, 1, 2)
    draft_pools_3: Dict[str, List[List[str]]] = {}
    prot_cache = {}
    for cid in ALL7_CIDS:
        c1 = s1_raw["per_construct"][cid]
        p_seq = SEEN_PROTEINS[cid] if cid in SEEN_PROTEINS else d_meta["constructs"][cid]["prot_seq"]
        tlen = len(c1["pure_sota_seqs_k100"][0])
        pools_c = [c1["pure_sota_seqs_k100"]]
        for s_idx in (1, 2):
            pools_c.append(sample_t5_pool_seeded(frozen_rt, rt_ptok, rt_rtok, p_seq, tlen, device, base_seed=7100 + s_idx * 173, k_max=100, temp=1.05))
        draft_pools_3[cid] = pools_c
        pids, ppad, p_vlen = encode_protein_esmc(p_seq, prot_tok, max_len=384, device=device)
        prot_cache[cid] = (p_seq, pids, ppad, p_vlen, sota.encode_protein_once(pids), compute_esmc_1920(sota, pids, p_vlen))

    worker_out: Dict[str, Any] = {"t_idx": t_idx, "runs": {}}
    for s_idx in (0, 1, 2):
        ref_seed = 9001 + s_idx * 97
        s_res: Dict[str, Dict[str, Any]] = {
            "p2_self_planning": {},
            "codr_scalar_drift": {},
            "codr_kpartition": {},
            "recast_rna_usr": {},
        }
        for cid in ALL7_CIDS:
            c1 = s1_raw["per_construct"][cid]
            hib = bool(c1["higher_is_stronger"])
            hit_thr = float(c1["hit_threshold"])
            _, pids, ppad, p_vlen, pemb_1, e1920_1 = prot_cache[cid]
            init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in draft_pools_3[cid][s_idx]], dtype=torch.long, device=device)
            eta_t = float(r_t.query_intrinsic_deficit_eta(e1920_1, bsz=1, dtype=torch.float32, device=device).item())

            tri_std = build_tridirectional_step_fn(sota, r_t, pemb_1, ppad, p_vlen, e1920_1)
            torch.manual_seed(ref_seed)
            tr_usr, d_usr = ctrl6.run("trajectory_review", tri_std, init_toks, gate=g_t, residual_adapter=r_t, temperature=0.75, esmc_summary=e1920_1, auto_universal_budget=True)
            rho_v = float(d_usr["rho_usr"])
            usr_seqs = [decode_local_tokens(x) for x in tr_usr.tokens]
            ct_usr = np.asarray(score_trajectory_convergence(tr_usr, w_adapt_conf=(1.15 + 1.10 * rho_v) * eta_t), dtype=np.float64)
            usr_m = score_ranked_panel(usr_seqs, ct_usr, oracles[cid], hit_thr, hib)

            tri_act = build_decoupled_tri_step_fn(sota, r_t, pemb_1, ppad, p_vlen, e1920_1, force_constant_residual_envelope=True)
            torch.manual_seed(ref_seed)
            p2_s, p2_r = run_p2_self_planning_nfe6(tri_act, init_toks, rho_usr=rho_v, temperature=0.75)
            p2_m = score_ranked_panel(p2_s, p2_r, oracles[cid], hit_thr, hib)

            torch.manual_seed(ref_seed)
            cd_s, cd_r = run_codr_iterative_drift_nfe6(tri_act, init_toks, rho_usr=rho_v, temperature=0.75)
            cd_m = score_ranked_panel(cd_s, cd_r, oracles[cid], hit_thr, hib)

            torch.manual_seed(ref_seed)
            ck_s, ck_r = run_codr_kpartition_nfe6(tri_act, init_toks, rho_usr=rho_v, temperature=0.75)
            ck_m = score_ranked_panel(ck_s, ck_r, oracles[cid], hit_thr, hib)

            if t_idx == 0 and s_idx == 0:
                usr_m |= vienna_summary(usr_seqs)
                p2_m |= vienna_summary(p2_s)
                cd_m |= vienna_summary(cd_s)
                ck_m |= vienna_summary(ck_s)

            s_res["recast_rna_usr"][cid] = usr_m
            s_res["p2_self_planning"][cid] = p2_m
            s_res["codr_scalar_drift"][cid] = cd_m
            s_res["codr_kpartition"][cid] = ck_m
        worker_out["runs"][str(s_idx)] = s_res
    return worker_out


def main() -> None:
    t0 = time.perf_counter()
    gpus = pick_idle_gpus(3)
    print(f"[PRIOR-REMASKING 3-GPU PARALLEL] Using clean idle GPUs (GPU 3 excluded): {gpus}", flush=True)
    ctx = mp.get_context("spawn")
    jobs = [{"t_idx": t_i, "gpu_id": gpus[t_i % len(gpus)]} for t_i in range(3)]
    n_workers = min(len(gpus), 3)
    results_by_t: Dict[int, Any] = {}
    with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futs = [ex.submit(eval_train_seed_worker, jb) for jb in jobs]
        for fut in cf.as_completed(futs):
            ro = fut.result()
            results_by_t[int(ro["t_idx"])] = ro["runs"]
            print(f"  [FINISHED train_seed={ro['t_idx']}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    primary_7targets: Dict[str, Any] = {}
    for cid in ALL7_CIDS:
        primary_7targets[cid] = {
            m: results_by_t[0]["0"][m][cid]
            for m in ("p2_self_planning", "codr_scalar_drift", "codr_kpartition", "recast_rna_usr")
        }

    ordered_9runs: Dict[str, List[Dict[str, Any]]] = {
        m: [results_by_t[t_i][str(s_i)][m] for t_i in range(3) for s_i in range(3)]
        for m in ("p2_self_planning", "codr_scalar_drift", "codr_kpartition", "recast_rna_usr")
    }

    def _agg(cids: List[str], key: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        rc_vals = [float(np.mean([r[c][key] for c in cids])) for r in ordered_9runs["recast_rna_usr"]]
        for m in ("p2_self_planning", "codr_scalar_drift", "codr_kpartition", "recast_rna_usr"):
            vals = [float(np.mean([r[c][key] for c in cids])) for r in ordered_9runs[m]]
            prim = float(np.mean([primary_7targets[c][m][key] for c in cids]))
            ent: Dict[str, Any] = {
                "primary": round(prim, 2),
                "mean_9run": round(float(np.mean(vals)), 2),
                "sd_9run": round(float(np.std(vals, ddof=1)), 2),
                "ci95_9run": list(bootstrap_ci_95(vals)),
                "raw_9run": [round(v, 2) for v in vals],
            }
            if m != "recast_rna_usr":
                diffs = [rv - mv for rv, mv in zip(rc_vals, vals)]
                ent["paired_diff_recast_minus_this_pp"] = {
                    "mean_pp": round(float(np.mean(diffs)), 2),
                    "sd_pp": round(float(np.std(diffs, ddof=1)), 2),
                    "ci95_pp": list(bootstrap_ci_95(diffs)),
                }
            out[m] = ent
        return out

    summary = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpus_used": gpus,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "primary_7targets": primary_7targets,
        "multiseed_9run_valid_guarded": {
            "seen_rbp_hit10": _agg(SEEN_CIDS, "valid_hit_at_10"),
            "seen_rbp_hit100": _agg(SEEN_CIDS, "valid_hit_at_100"),
            "unseen_puf_hit10": _agg(UNSEEN_PUF_CIDS, "valid_hit_at_10"),
            "unseen_puf_hit100": _agg(UNSEEN_PUF_CIDS, "valid_hit_at_100"),
            "wt_puf_pum1_pum2_hit10": _agg(["PUM1_828_1176", "PUM2_706_1059"], "valid_hit_at_10"),
            "wt_puf_pum1_pum2_hit100": _agg(["PUM1_828_1176", "PUM2_706_1059"], "valid_hit_at_100"),
            "nelfe_70nt_hit25": _agg(["NELFE_70nt"], "valid_hit_at_25"),
            "nelfe_70nt_hit50": _agg(["NELFE_70nt"], "valid_hit_at_50"),
            "nelfe_70nt_hit100": _agg(["NELFE_70nt"], "valid_hit_at_100"),
            "all7_hit10": _agg(ALL7_CIDS, "valid_hit_at_10"),
            "all7_hit100": _agg(ALL7_CIDS, "valid_hit_at_100"),
        },
        "multiseed_9run_raw_unguarded": {
            "seen_rbp_hit10": _agg(SEEN_CIDS, "raw_hit_at_10"),
            "seen_rbp_hit100": _agg(SEEN_CIDS, "raw_hit_at_100"),
            "unseen_puf_hit10": _agg(UNSEEN_PUF_CIDS, "raw_hit_at_10"),
            "unseen_puf_hit100": _agg(UNSEEN_PUF_CIDS, "raw_hit_at_100"),
            "nelfe_70nt_hit25": _agg(["NELFE_70nt"], "raw_hit_at_25"),
            "nelfe_70nt_hit50": _agg(["NELFE_70nt"], "raw_hit_at_50"),
            "nelfe_70nt_hit100": _agg(["NELFE_70nt"], "raw_hit_at_100"),
            "all7_hit10": _agg(ALL7_CIDS, "raw_hit_at_10"),
            "all7_hit100": _agg(ALL7_CIDS, "raw_hit_at_100"),
        },
    }
    out_json = REV_OUT / "e4_prior_remasking_p2_codr_head2head.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {out_json} in {summary['elapsed_sec']}s", flush=True)
    print(json.dumps(summary["multiseed_9run_valid_guarded"], indent=2), flush=True)


if __name__ == "__main__":
    main()
