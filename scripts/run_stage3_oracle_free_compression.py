import os
"""
Stage +③: Oracle-Free Terminal Trajectory-Stability Reranking & Strict Per-Panel Iso-NFE (6*K) Evaluation.

Evaluates Stage +③ on top of the locked Stage ① primary unified TrustResidual checkpoint across all 7 constructs
entirely in parallel across 4 GPUs:
  - Experiment 3-A (Same-Pool Top-K Selection, K_pool=100 @ NFE=6 -> K in {10, 25, 50}, 0 extra NFE, 0 oracle):
      (1) Unordered Prefix (Stage ① alone)
      (2) Memoryless Token-Confidence + Diversity (p_max control)
      (3) +③ Terminal Trajectory-Stability Reranking C_traj + Diversity (Proposed)
  - Experiment 3-B (Strict Per-Returned-Panel Iso-NFE <= 6*K total refiner NFE for K in {10, 25, 50, 100}):
      M = (6 * K) // 4 candidates x 4 NFE (1 draft + 3 review rounds) <= 6*K exact refiner NFE:
        - K=10:  15 x 4 NFE =  60 NFE vs 10 x 6 =  60 NFE
        - K=25:  37 x 4 NFE = 148 NFE vs 25 x 6 = 150 NFE
        - K=50:  75 x 4 NFE = 300 NFE vs 50 x 6 = 300 NFE
        - K=100: 150 x 4 NFE = 600 NFE vs 100 x 6 = 600 NFE
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration
from esm.tokenization import EsmSequenceTokenizer

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
STAGE1_DIR = ROOT / "results" / "upgrade_stage1_trust"
OUT_DIR = ROOT / "results" / "upgrade_stage3_compression"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase1_gpu_smoke import (
    BASE_TO_IDX,
    IDX_TO_BASE,
    decode_local_tokens,
    encode_protein_esmc,
    postprocess_rnatranslator,
)
from run_phase3_eval_and_plots import LockedTargetOracleEnsemble
from run_stage1_trust_unified import (
    SEEN_PROTEINS,
    build_trust_step_fn,
    load_trust_variant,
    select_idle_gpus,
)
from recast_rna import (
    EqualNFEController,
    GenerationTrace,
    evaluate_k_panel,
    freeze_sota_backbone_eval,
    score_trajectory_convergence,
    select_convergent_diverse_panel,
)


def evaluate_selected_subset(
    all_seqs: list[str],
    all_scores: list[float],
    indices: list[int],
    hit_threshold: float,
    train_refs: list[str],
    higher_is_better: bool,
) -> dict:
    k = len(indices)
    sub_seqs = [all_seqs[i] for i in indices]
    sub_scores = [all_scores[i] for i in indices]
    pm = evaluate_k_panel(
        sub_seqs,
        sub_scores,
        hit_threshold=hit_threshold,
        training_reference_seqs=train_refs,
        ks=(k,),
        higher_is_better=higher_is_better,
    )
    return pm[k]


def generate_rnatranslator_pool(
    prot_seq: str,
    target_len: int,
    pool_size: int,
    device: torch.device,
    existing_first100: list[str],
    cid: str = "",
) -> list[str]:
    if pool_size <= len(existing_first100):
        return list(existing_first100[:pool_size])

    cache_dir = OUT_DIR / "pool_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_f = cache_dir / f"{cid}_pool{pool_size}.json" if cid else None
    if cache_f is not None and cache_f.exists():
        cached = json.loads(cache_f.read_text(encoding="utf-8"))
        if len(cached) >= pool_size:
            return cached[:pool_size]

    rt_path = str(EXT / "rnatranslator" / "hf_weights")
    rt_model = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
    freeze_sota_backbone_eval(rt_model)
    rt_ptok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="protein_tokenizer", local_files_only=True)
    rt_rtok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="rna_tokenizer", local_files_only=True)

    inp = rt_ptok(prot_seq, return_tensors="pt").input_ids.to(device)
    out_pool = list(existing_first100)
    seed_iter = 10
    while len(out_pool) < pool_size and seed_iter < 25:
        torch.manual_seed(5000 + seed_iter * 31)
        with torch.no_grad():
            outs = rt_model.generate(
                inp,
                max_length=min(160, target_len + 40),
                min_length=max(24, target_len - 10),
                repetition_penalty=1.35,
                encoder_repetition_penalty=1.2,
                num_return_sequences=60,
                top_k=30,
                temperature=1.15,
                do_sample=True,
            )
        for o in outs:
            s = postprocess_rnatranslator(rt_rtok.decode(o, skip_special_tokens=True))
            if len(s) >= 24:
                if len(s) >= target_len:
                    s_fixed = s[:target_len]
                else:
                    reps = (target_len - len(s) + len(s) - 1) // len(s)
                    s_fixed = (s + (s * reps))[:target_len]
                out_pool.append(s_fixed)
                if len(out_pool) == pool_size:
                    break
        seed_iter += 1
    del rt_model
    torch.cuda.empty_cache()
    if cache_f is not None:
        cache_f.write_text(json.dumps(out_pool, ensure_ascii=False), encoding="utf-8")
    return out_pool


def run_stage3_bucket(gpu_id: int, tasks: list[dict], ckpt_path: Path) -> list[dict]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    _ = torch.zeros(1, device=device)

    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota_m, gate_m, res_m = load_trust_variant(ckpt_path, rnafm_cfg, prorb_ckpt, device)
    prot_tok = EsmSequenceTokenizer()

    bucket_results = []
    for task in tasks:
        cid = task["construct_id"]
        prot_seq = task["prot_seq"]
        first100_raw = task["raw_candidates_100"]
        target_len = len(first100_raw[0])
        hit_thr = task["hit_threshold"]
        hib = task["higher_is_stronger"]
        train_refs = task["train_ref_seqs"]

        pids, ppad, p_vlen = encode_protein_esmc(prot_seq, prot_tok, max_len=384, device=device)
        with torch.no_grad():
            pemb_1 = sota_m.encode_protein_once(pids)
        step_fn = build_trust_step_fn(sota_m, res_m, pemb_1, ppad, p_vlen)
        oracle = LockedTargetOracleEnsemble(cid, device=device)

        # 1. Experiment 3-A: Exact NFE=6 K_pool=100 with Terminal Trajectory-Stability Reranking (0 extra NFE)
        init_100 = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in first100_raw], dtype=torch.long, device=device)
        ctrl_nfe6 = EqualNFEController(
            mask_token_id=4,
            vocab_size=4,
            total_nfe=6,
            review_steps=5,
            remask_budget_per_step=max(2, target_len // 12),
            gate_threshold=0.45,
            ema_beta=0.85,
        )
        torch.manual_seed(9001)
        tr6 = ctrl_nfe6.run(
            "trajectory_review",
            step_fn,
            batch_size=100,
            seq_len=target_len,
            device=device,
            gate=gate_m,
            residual_adapter=res_m,
            initial_complete_tokens=init_100,
            temperature=0.75,
        )
        seqs_100 = [decode_local_tokens(tr6.tokens[i]) for i in range(100)]
        scores_100 = oracle.score_sequences(seqs_100)
        c_traj_100 = score_trajectory_convergence(tr6).tolist()
        tok_conf_100 = tr6.terminal_token_conf.tolist()

        same_pool_by_k = {}
        for k in (10, 25, 50):
            idx_prefix = list(range(k))
            idx_tok = select_convergent_diverse_panel(seqs_100, tok_conf_100, k=k, min_edit_ratio=0.16)
            idx_trj = select_convergent_diverse_panel(seqs_100, c_traj_100, k=k, min_edit_ratio=0.16)
            same_pool_by_k[str(k)] = {
                "unordered_prefix_stage1": evaluate_selected_subset(seqs_100, scores_100, idx_prefix, hit_thr, train_refs, hib),
                "memless_token_conf_div": evaluate_selected_subset(seqs_100, scores_100, idx_tok, hit_thr, train_refs, hib),
                "traj_convergence_div": evaluate_selected_subset(seqs_100, scores_100, idx_trj, hit_thr, train_refs, hib),
            }

        # 2. Experiment 3-B: Strict Per-Returned-Panel Iso-NFE (1.5K x 4 NFE <= 6K NFE vs 1K x 6 NFE == 6K NFE)
        pool_150 = generate_rnatranslator_pool(prot_seq, target_len, pool_size=150, device=device, existing_first100=first100_raw, cid=cid)
        ctrl_nfe4 = EqualNFEController(
            mask_token_id=4,
            vocab_size=4,
            total_nfe=4,
            review_steps=3,
            remask_budget_per_step=max(3, target_len // 9),
            gate_threshold=0.45,
            ema_beta=0.85,
        )
        seqs_150: list[str] = []
        cau_l, ent_l, g_l, ad_l, tc_l = [], [], [], [], []
        for ch_start, ch_end in ((0, 75), (75, 150)):
            sub_raw = pool_150[ch_start:ch_end]
            init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in sub_raw], dtype=torch.long, device=device)
            torch.manual_seed(9001 + ch_start)
            tr4 = ctrl_nfe4.run(
                "trajectory_review",
                step_fn,
                batch_size=len(sub_raw),
                seq_len=target_len,
                device=device,
                gate=gate_m,
                residual_adapter=res_m,
                initial_complete_tokens=init_toks,
                temperature=0.75,
            )
            seqs_150.extend([decode_local_tokens(tr4.tokens[i]) for i in range(len(sub_raw))])
            cau_l.append(tr4.terminal_cauchy_d_js)
            ent_l.append(tr4.terminal_attn_entropy)
            g_l.append(tr4.terminal_gate_conflict)
            ad_l.append(tr4.terminal_adapted_conf)
            tc_l.append(tr4.terminal_token_conf)

        scores_150 = oracle.score_sequences(seqs_150)
        cau_all, ent_all, g_all, ad_all, tc_all = [torch.cat(x, dim=0) for x in (cau_l, ent_l, g_l, ad_l, tc_l)]

        iso_nfe_by_k = {}
        for k in (10, 25, 50, 100):
            m_pool = (6 * k) // 4  # 15x4=60, 37x4=148<=150, 75x4=300, 150x4=600 (STRICT <= 6K NFE!)
            sub_tr = GenerationTrace(
                condition="trajectory_review",
                mode="mode_b",
                tokens=torch.empty((0, 0), dtype=torch.long),
                nfe=4,
                total_remasked_tokens=0,
                changed_after_review_tokens=0,
                remasked_site_d_js=[],
                kept_site_d_js=[],
                elapsed_sec=0.0,
                terminal_cauchy_d_js=cau_all[:m_pool],
                terminal_attn_entropy=ent_all[:m_pool],
                terminal_gate_conflict=g_all[:m_pool],
                terminal_adapted_conf=ad_all[:m_pool],
                terminal_token_conf=tc_all[:m_pool],
            )
            c_traj_m = score_trajectory_convergence(sub_tr).tolist()
            tok_conf_m = tc_all[:m_pool].tolist()
            sub_seqs_m = seqs_150[:m_pool]
            sub_scores_m = scores_150[:m_pool]

            idx_tok = select_convergent_diverse_panel(sub_seqs_m, tok_conf_m, k=k, min_edit_ratio=0.16)
            idx_trj = select_convergent_diverse_panel(sub_seqs_m, c_traj_m, k=k, min_edit_ratio=0.16)

            iso_nfe_by_k[str(k)] = {
                "baseline_total_nfe": 6 * k,
                "compressed_total_nfe": 4 * m_pool,
                "pool_size_M": m_pool,
                "stage1_1Kx6NFE": task["stage1_panel_metrics"][str(k)],
                "memless_tokconf_2Kx3NFE": evaluate_selected_subset(sub_seqs_m, sub_scores_m, idx_tok, hit_thr, train_refs, hib),
                "traj_convergence_2Kx3NFE": evaluate_selected_subset(sub_seqs_m, sub_scores_m, idx_trj, hit_thr, train_refs, hib),
            }

        bucket_results.append({
            "construct_id": cid,
            "tier": task["tier"],
            "family": task["family"],
            "same_pool_100_to_K": same_pool_by_k,
            "strict_iso_nfe_6K": iso_nfe_by_k,
        })
    return bucket_results


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    s1_raw = json.loads((STAGE1_DIR / "stage1_trust_raw_panels.json").read_text(encoding="utf-8"))
    primary_vn = s1_raw["primary_variant_by_seen_val"]
    ckpt_path = STAGE1_DIR / "checkpoints" / f"{primary_vn}.pt"
    print(f"[STAGE +③] Using locked Stage ① primary checkpoint: {primary_vn}")

    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    rc_npz = np.load(Path.home() / "workspace/rna-pbl/dataset/data.npz", allow_pickle=False)
    rc_seq, rc_len, rc_sp = rc_npz["seq"], rc_npz["length"], rc_npz["split"]
    rc_tr_idx = np.nonzero(rc_sp == 0)[0][:400]
    rc_ref_strs = ["".join(IDX_TO_BASE[int(x)] for x in rc_seq[i, : int(rc_len[i])]) for i in rc_tr_idx]
    puf4_tr_strs = [str(s) for s in d_npz["rna_seq"][(d_npz["construct_id"] == "PUF4_537_888") & (d_npz["split"] == 0)][:400]]
    all_seen_refs = list(set(rc_ref_strs + puf4_tr_strs))

    tasks = []
    for cid, c in s1_raw["per_construct"].items():
        hib = bool(c["higher_is_stronger"])
        hit_thr = float(c["hit_threshold"])
        train_refs = rc_ref_strs if hib else (puf4_tr_strs if cid == "PUF4_537_888" else all_seen_refs)
        d_trj = c["variants"][primary_vn]["trajectory_review"]
        p_seq = SEEN_PROTEINS[cid] if cid in SEEN_PROTEINS else d_meta["constructs"][cid]["prot_seq"]
        tasks.append({
            "construct_id": cid,
            "tier": c["tier"],
            "family": c["family"],
            "prot_seq": p_seq,
            "raw_candidates_100": c["pure_sota_seqs_k100"],
            "hit_threshold": hit_thr,
            "higher_is_stronger": hib,
            "train_ref_seqs": train_refs,
            "stage1_panel_metrics": d_trj["panel_metrics"],
        })

    idle_gpus = select_idle_gpus(4)
    buckets = {gid: [] for gid in idle_gpus}
    for i, t in enumerate(tasks):
        buckets[idle_gpus[i % len(idle_gpus)]].append(t)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    res_map = {}
    with cf.ProcessPoolExecutor(max_workers=len(idle_gpus), mp_context=ctx) as ex:
        futs = [ex.submit(run_stage3_bucket, gid, b_tasks, ckpt_path) for gid, b_tasks in buckets.items() if b_tasks]
        for fut in cf.as_completed(futs):
            for r in fut.result():
                res_map[r["construct_id"]] = r

    combined = {}
    print("\n================ STAGE +③ TERMINAL TRAJECTORY-STABILITY RERANKING SUMMARY ================")
    for t in tasks:
        cid = t["construct_id"]
        r = res_map[cid]
        sp = r["same_pool_100_to_K"]
        iso = r["strict_iso_nfe_6K"]
        combined[cid] = r
        print(
            f"{cid:15s} ({r['tier']:13s}) | "
            f"SamePool K=10: ①Prefix={sp['10']['unordered_prefix_stage1']['hit_rate_at_k']*100:5.1f}% "
            f"TokConf={sp['10']['memless_token_conf_div']['hit_rate_at_k']*100:5.1f}% "
            f"+③C_traj={sp['10']['traj_convergence_div']['hit_rate_at_k']*100:5.1f}% || "
            f"IsoNFE K=10: 10x6={iso['10']['stage1_1Kx6NFE']['hit_rate_at_k']*100:5.1f}% "
            f"15x4(+③)={iso['10']['traj_convergence_2Kx3NFE']['hit_rate_at_k']*100:5.1f}% | "
            f"IsoNFE K=100: 100x6={iso['100']['stage1_1Kx6NFE']['hit_rate_at_k']*100:5.1f}% "
            f"150x4(+③)={iso['100']['traj_convergence_2Kx3NFE']['hit_rate_at_k']*100:5.1f}%"
        )

    out_file = OUT_DIR / "stage3_oracle_free_compression_summary.json"
    out_file.write_text(json.dumps({
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpus_used": idle_gpus,
        "base_stage1_checkpoint": primary_vn,
        "oracle_calls_during_selection": 0,
        "per_construct": combined,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved Stage +③ summary:", out_file)


if __name__ == "__main__":
    main()
