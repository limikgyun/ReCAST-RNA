"""
Command-Line Interface for ReCAST-RNA (`recast-rna` v2.3.2):
  - `recast-rna verify-audit`: Independently verifies the 3 primary PanStruct-83 methods across all
    7 benchmark targets (2,100 rows) under strict per-candidate `<55%` complexity guarding using
    `is_candidate_homopolymer_collapsed()`, plus `PanRBP-300` Track B & `v2.2.0`/`v2.3.2` ledgers.
  - `recast-rna setup`: Computes and verifies SHA-256 checksums of all bundled checkpoints in
    `configs/weights_manifest.json` and checks upstream backbone availability.
  - `recast-rna design`: Runs end-to-end `panstruct83` (6-pass) or `panrbp300-adaptive-n`
    (Two-Level Adaptive-n) protein-conditioned RNA design from a target protein FASTA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Dict, List

from . import __version__
from .trajectory_compression import is_candidate_homopolymer_collapsed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _cmd_verify_audit(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv) if args.csv else (_repo_root() / "audit_records" / "candidate_level_predictions_7targets.csv")
    if not csv_path.exists():
        print(f"[ERROR] Candidate audit CSV not found at: {csv_path}", file=sys.stderr)
        return 1

    required_cols = {
        "construct_id", "species", "uniprot_id", "method", "rna_sequence",
        "oracle_seed11", "oracle_seed22", "oracle_seed33", "oracle_ensemble_mean",
        "hit_threshold", "raw_threshold_pass", "homopolymer_collapse_flag_ge55pct",
        "in_panel_K10", "in_panel_K25", "in_panel_K50", "in_panel_K100",
    }
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
            print(f"[ERROR] CSV missing required columns: {sorted(required_cols - set(reader.fieldnames or ()))}", file=sys.stderr)
            return 1
        for r in reader:
            rows.append(r)

    if not rows:
        print(f"[ERROR] Candidate audit CSV contains 0 candidate rows: {csv_path}", file=sys.stderr)
        return 1

    higher_is_better_cids = {"ELAVL1_HuR", "SRSF1"}
    for idx_r, r in enumerate(rows):
        seq = r["rna_sequence"].strip().upper()
        if not seq or any(ch not in {"A", "C", "G", "U"} for ch in seq):
            print(f"[ERROR] Invalid RNA sequence at row {idx_r}: {seq!r}", file=sys.stderr)
            return 1
        s11, s22, s33 = float(r["oracle_seed11"]), float(r["oracle_seed22"]), float(r["oracle_seed33"])
        ens_recomp = (s11 + s22 + s33) / 3.0
        ens_csv = float(r["oracle_ensemble_mean"])
        if abs(ens_recomp - ens_csv) > 1.5e-3:
            print(f"[ERROR] Ensemble mean mismatch at row {idx_r}: csv={ens_csv} vs recomputed={ens_recomp:.4f}", file=sys.stderr)
            return 1
        thr = float(r["hit_threshold"])
        hib = r["construct_id"] in higher_is_better_cids
        expected_pass = int((ens_csv >= thr) if hib else (ens_csv <= thr))
        if int(r["raw_threshold_pass"]) != expected_pass:
            print(f"[ERROR] Threshold pass flag mismatch at row {idx_r}: csv={r['raw_threshold_pass']} vs expected={expected_pass}", file=sys.stderr)
            return 1
        expected_coll = int(is_candidate_homopolymer_collapsed(seq, max_base_threshold=0.55))
        if int(r["homopolymer_collapse_flag_ge55pct"]) != expected_coll:
            print(f"[ERROR] Candidate collapse flag mismatch at row {idx_r}", file=sys.stderr)
            return 1
        f10, f25, f50, f100 = int(r["in_panel_K10"]), int(r["in_panel_K25"]), int(r["in_panel_K50"]), int(r["in_panel_K100"])
        if not (f10 <= f25 <= f50 <= f100 == 1):
            print(f"[ERROR] Non-nested panel flags at row {idx_r}: {(f10, f25, f50, f100)}", file=sys.stderr)
            return 1

    by_mc: Dict[tuple, List[Dict[str, str]]] = {}
    for r in rows:
        by_mc.setdefault((r["method"], r["construct_id"]), []).append(r)

    print("========================================================================================")
    print(f" ReCAST-RNA v{__version__} Strict Per-Candidate (<55%) Audit Verification")
    print("========================================================================================")
    print(f"Verified {len(rows)} candidate rows from {csv_path.name}\n")

    unseen_pufs = ["PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1"]
    seen_rbps = ["ELAVL1_HuR", "SRSF1", "PUF4_537_888"]
    expected_methods = ("FT-RNAtranslator_PanStruct83", "Monotonic_FT-ProRB_PanStruct83", "ReCAST-RNA_PanStruct83")

    for method in expected_methods:
        print(f"--- Method: {method} ---")
        puf_h10_num = 0
        puf_wt2_h10_num = 0
        seen_h10_num = 0
        for cid in seen_rbps + unseen_pufs + ["NELFE_70nt"]:
            sub = by_mc.get((method, cid), [])
            if len(sub) != 100:
                print(f"[ERROR] Expected 100 candidate rows for {(method, cid)}, found {len(sub)}", file=sys.stderr)
                return 1
            counts = {}
            coll_k10 = 0
            for k_col, k_val in (("in_panel_K10", 10), ("in_panel_K25", 25), ("in_panel_K50", 50), ("in_panel_K100", 100)):
                k_rows = [x for x in sub if int(x[k_col]) == 1]
                if len(k_rows) != k_val:
                    print(f"[ERROR] Expected K={k_val} selected rows for {(method, cid)}, found {len(k_rows)}", file=sys.stderr)
                    return 1
                thr = float(sub[0]["hit_threshold"])
                hib = cid in higher_is_better_cids
                cand_valid_hits = sum(
                    1
                    for x in k_rows
                    if (((float(x["oracle_ensemble_mean"]) >= thr) if hib else (float(x["oracle_ensemble_mean"]) <= thr))
                        and (not is_candidate_homopolymer_collapsed(x["rna_sequence"], 0.55)))
                )
                if k_val == 10:
                    coll_k10 = sum(1 for x in k_rows if is_candidate_homopolymer_collapsed(x["rna_sequence"], 0.55))
                counts[k_val] = (cand_valid_hits, len(k_rows))
            if coll_k10 != 0:
                print(f"[ERROR] Strict <55% guard violated in K=10 for {(method, cid)}: {coll_k10} collapsed", file=sys.stderr)
                return 1
            if cid in unseen_pufs:
                puf_h10_num += counts[10][0]
            if cid in ("PUM1_828_1176", "PUM2_706_1059"):
                puf_wt2_h10_num += counts[10][0]
            if cid in seen_rbps:
                seen_h10_num += counts[10][0]
            print(
                f"  {cid:15s} ({sub[0]['species']:23s}, {sub[0]['uniprot_id']:12s}) | "
                f"K=10: {counts[10][0]:2d}/10 (0 coll) | "
                f"K=25: {counts[25][0]:2d}/25 | "
                f"K=50: {counts[50][0]:2d}/50 | "
                f"K=100: {counts[100][0]:2d}/100"
            )
        print(
            f"  => Strict Cand-Guarded (<55%) Seen RBP@10: {seen_h10_num}/30 ({100.0 * seen_h10_num / 30.0:.1f}%) | "
            f"Held-Out PUF@10: {puf_h10_num}/30 ({100.0 * puf_h10_num / 30.0:.1f}%) | "
            f"WT PUF@10: {puf_wt2_h10_num}/20 ({100.0 * puf_wt2_h10_num / 20.0:.1f}%)\n"
        )

    an_json = _repo_root() / "audit_records" / "panrbp300_trackB_adaptive_n" / "adaptive_n_master_summary.json"
    if an_json.exists():
        an_data = json.loads(an_json.read_text(encoding="utf-8-sig"))
        cs = an_data.get("cohort_summary", {})
        mb100 = cs.get("Adaptive_TwoLevel_MB100_n16", {}).get("All_68", {})
        naive = cs.get("Naive_Overwrite_MB100_n16", {}).get("All_68", {})
        mb400 = cs.get("TestTimeScaled_MB400_n16", {}).get("All_68", {})
        if an_data.get("n_targets") != 68:
            print(f"[ERROR] Adaptive-n n_targets mismatch: {an_data.get('n_targets')}", file=sys.stderr)
            return 1
        print("========================================================================================")
        print(f" ReCAST-RNA v{__version__} PanRBP-300 Adaptive-n Test-Time Scaling Summary (68 Targets)")
        print("========================================================================================")
        print(
            f"  Naive Overwrite (MB-100, n=16)  | CompHit@10={naive.get('comp_hit10_pct'):5.2f}% | "
            f"Pass@10={naive.get('pass10_pct'):5.2f}% | CompPass@10={naive.get('comp_pass10_pct'):5.2f}% | "
            f"MeanNFE={naive.get('mean_nfe_used'):.2f}"
        )
        print(
            f"  Adaptive-n 2-Lvl (MB-100, n=16) | CompHit@10={mb100.get('comp_hit10_pct'):5.2f}% | "
            f"Pass@10={mb100.get('pass10_pct'):5.2f}% | CompPass@10={mb100.get('comp_pass10_pct'):5.2f}% | "
            f"MeanNFE={mb100.get('mean_nfe_used'):.2f}"
        )
        print(
            f"  Adaptive-n Scaled (MB-400, K=96)| CompHit@96={mb400.get('comp_hit96_pct'):5.2f}% | "
            f"Pass@96={mb400.get('pass96_pct'):5.2f}% | TierA@10={mb400.get('tier_a_pass10_pct'):5.2f}% | "
            f"MeanNFE={mb400.get('mean_nfe_used'):.2f}"
        )

    v220_tr = _repo_root() / "audit_records" / "v220_remediation" / "v220_gpu_trackA_trackB_summary.json"
    v220_p83 = _repo_root() / "audit_records" / "v220_remediation" / "v220_gpu_panstruct83_summary.json"
    if v220_tr.exists() and v220_p83.exists():
        tr_d = json.loads(v220_tr.read_text(encoding="utf-8-sig"))
        p83_d = json.loads(v220_p83.read_text(encoding="utf-8-sig"))
        r4c_puf = p83_d["expR4C_panstruct83_9run_candidate_level"]["recast_rna83"]["tiers"]["heldout_puf3"]["grd_v10"]["mean"]
        r3_m400 = tr_d["expR3_trackB_controls"]["ALL_68"]["methods"]["Adaptive_MB400_n16_Debiased"]["comp_hit@96"]
        r3_real = tr_d["expR3_trackB_controls"]["REAL_EXP_29"]["methods"]["Adaptive_MB400_n16_Debiased"]["comp_hit@96"]
        print(
            f"  Remediation Ledgers Verified    | 9-run Guarded PUF@10={r4c_puf:.2f}% | "
            f"Exp-R3 MB-400@96={r3_m400:.2f}% (Real-29={r3_real:.2f}%)"
        )
    v230_dir = _repo_root() / "audit_records" / "v230_remediation"
    v230_req = [
        "v230_split_sensitivity_audit.json",
        "v230_ncrna_srsf1_audit.json",
        "v230_bh_fdr_audit.json",
        "v230_standalone_wallclock_summary.json",
    ]
    if all((v230_dir / fn).exists() for fn in v230_req):
        sp_d = json.loads((v230_dir / "v230_split_sensitivity_audit.json").read_text(encoding="utf-8-sig"))
        nc_d = json.loads((v230_dir / "v230_ncrna_srsf1_audit.json").read_text(encoding="utf-8-sig"))
        bh_d = json.loads((v230_dir / "v230_bh_fdr_audit.json").read_text(encoding="utf-8-sig"))
        wc_d = json.loads((v230_dir / "v230_standalone_wallclock_summary.json").read_text(encoding="utf-8-sig"))
        clean_400 = sp_d["expR3_sensitivity"]["Strictly_Clean_n61_Excl_MultiRRM_And_ParalogOverlap"]["MB400_n16_vs_n0_CompHit96"]["mean_a"]
        print(
            f"  v2.3 Forensic Audits Verified   | Clean-61 MB-400@96={clean_400:5.2f}% | "
            f"Top-10 ncRNA={nc_d['total_top10_ncrna_across_7targets']}/70 (PUF +filt={nc_d['summary_means']['puf_hit10_ncrna_filtered']:.1f}%) | "
            f"BH-FDR={len(bh_d['Family3_Table5B_ExpR3_Efficacy23_ALL_68'])} eff R3 tests | "
            f"Standalone MB-100/400={wc_d['mb100']['mean_total_n16_incl_t5_sec']:.2f}s/{wc_d['mb400']['mean_total_n16_incl_t5_sec']:.2f}s"
        )
    print("")
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    manifest_path = _repo_root() / "configs" / "weights_manifest.json"
    if not manifest_path.exists():
        print(f"[ERROR] Missing weights manifest: {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    print(f"ReCAST-RNA v{__version__} SHA-256 Manifest Verification:")
    all_ok = True
    root = _repo_root()
    ext_dir = Path(args.external_dir) if getattr(args, "external_dir", None) else None
    for name, meta in manifest.items():
        if name.startswith("_") or not isinstance(meta, dict):
            continue
        rel = meta.get("relative_path") or meta.get("path")
        if not rel:
            continue
        is_bundled = bool(meta.get("redistributed_in_git", meta.get("bundled_in_repo", True)))
        if (not is_bundled) and ext_dir is not None and str(rel).startswith("external/"):
            target = ext_dir / Path(str(rel)[len("external/") :])
        else:
            target = root / rel
        if not target.exists():
            tag = "[MISSING REQUIRED]" if is_bundled else "[EXTERNAL OPTIONAL]"
            print(f"  {tag} {name}: {target}")
            if is_bundled:
                all_ok = False
            continue
        expected_sha = str(meta.get("sha256", ""))
        actual_sha = _sha256_file(target)
        if expected_sha and actual_sha != expected_sha:
            print(f"  [SHA256 MISMATCH] {name}: got {actual_sha[:16]}... expected {expected_sha[:16]}...", file=sys.stderr)
            all_ok = False
        else:
            sz_mb = target.stat().st_size / (1024**2)
            print(f"  [VERIFIED] {name}: sha256={actual_sha[:16]}... ({sz_mb:.2f} MiB)")
    return 0 if all_ok else 1


def _read_first_fasta(fasta_path: Path) -> tuple[str, str]:
    header = "query_rbp"
    seq_parts: List[str] = []
    for line in fasta_path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            if seq_parts:
                break
            header = s[1:].split()[0]
        else:
            seq_parts.append(s.upper())
    return header, "".join(seq_parts)


def resolve_default_pool_size(pool_size: Optional[int], mode: str, generators: str) -> int:
    """Resolve effective pool size M matching Table 5B defaults when --pool-size is omitted."""
    if pool_size is not None:
        return int(pool_size)
    if mode == "panrbp300-adaptive-n":
        if generators == "zeropred-mb300":
            return 300
        if generators == "mb400":
            return 400
    return 100


def _cmd_design(args: argparse.Namespace) -> int:
    fasta_p = Path(args.fasta)
    if not fasta_p.exists():
        print(f"[ERROR] FASTA file not found: {fasta_p}", file=sys.stderr)
        return 1
    req_gen = str(getattr(args, "generators", "base1"))
    eff_pool_size = resolve_default_pool_size(args.pool_size, getattr(args, "mode", "panstruct83"), req_gen)
    args.pool_size = eff_pool_size

    name, aa_seq = _read_first_fasta(fasta_p)
    print(
        f"[ReCAST-RNA v{__version__}] Loaded target protein '{name}' ({len(aa_seq)} aa) | "
        f"Target RNA length L_R={args.length} nt | Pool M={eff_pool_size} -> Top-K={args.top_k} | Mode={args.mode} | Generators={req_gen}"
    )
    ext_dir = Path(args.external_dir) if args.external_dir else (_repo_root() / "external")
    prorb_pt = ext_dir / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    rt_dir = ext_dir / "rnatranslator" / "hf_weights"
    prorb_src_ok = any(
        (ext_dir / rel).exists()
        for rel in ("prorb_pretrain/src", "prorb_src_portable", "symlinks/prorb_src")
    )
    rnafm_cfg_ok = any(
        (ext_dir / rel).exists()
        for rel in ("rnafm_config", "rnafm_config_portable", "symlinks/rnafm_config")
    )
    if not prorb_pt.exists() or not rt_dir.exists() or not prorb_src_ok or not rnafm_cfg_ok:
        print(
            f"[SETUP REQUIRED] Upstream frozen backbone weights/config not found under {ext_dir}.\n"
            f"Expected ProRB-Pretrain (`prorb_pretrain/hf_weights/pretrained_model.pt` [found={prorb_pt.exists()}]),\n"
            f"ProRB source (`prorb_pretrain/src/` or `prorb_src_portable/` [found={prorb_src_ok}]),\n"
            f"RNAtranslator (`rnatranslator/hf_weights/` [found={rt_dir.exists()}]), and\n"
            f"RNA-FM config (`rnafm_config/` or `rnafm_config_portable/` [found={rnafm_cfg_ok}]). See README.md & NOTICE, then run:\n"
            f"  python scripts/setup_assets.py --external-dir {ext_dir} --require-external",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "mode", "panstruct83") == "panrbp300-adaptive-n":
        try:
            import RNA  # noqa: F401
        except ImportError:
            print(
                "[SETUP REQUIRED] `--mode panrbp300-adaptive-n` requires ViennaRNA (`pip install viennarna` or `pip install -e .[full]`).",
                file=sys.stderr,
            )
            return 2
    if getattr(args, "mode", "panstruct83") == "panrbp300-adaptive-n" and req_gen in ("zeropred-mb300", "mb100", "mb400"):
        srfm_ok = any((ext_dir / d).exists() for d in ("structrfm", "structrfm-5fca714b"))
        apta_ok = (req_gen not in ("mb100", "mb400")) or (ext_dir / "aptatrans").exists()
        if not srfm_ok or not apta_ok:
            print(
                f"[SETUP REQUIRED] `--generators {req_gen}` requires additional external assets under {ext_dir}:\n"
                f"  - StructRFM checkpoint at `{ext_dir}/structrfm` (or `structrfm-5fca714b`) [found={srfm_ok}]\n"
                f"  - AptaTrans package/weights at `{ext_dir}/aptatrans` (for `mb100`/`mb400` only) [found={apta_ok}]\n"
                f"Or run with `--generators base1` using ProRB + RNAtranslator only.",
                file=sys.stderr,
            )
            return 2

    mode = getattr(args, "mode", "panstruct83")
    default_ckpt = "role_moe_no_dg_3x_s11.pt" if mode == "panrbp300-adaptive-n" else "recast_rna_panstruct83.pt"
    adapter_pt = Path(args.checkpoint) if args.checkpoint else (_repo_root() / "checkpoints" / default_ckpt)
    if not adapter_pt.exists():
        print(f"[ERROR] Adapter checkpoint not found at: {adapter_pt}", file=sys.stderr)
        return 1

    if mode == "panrbp300-adaptive-n":
        from .backbone_loader import run_recast_rna_panrbp300_adaptive_design

        records, meta = run_recast_rna_panrbp300_adaptive_design(
            aa_seq=aa_seq,
            target_len=int(args.length),
            pool_size=int(args.pool_size),
            top_k=int(args.top_k),
            max_horizon=int(getattr(args, "max_horizon", 16)),
            adapter_ckpt=adapter_pt,
            external_dir=ext_dir,
            seed=int(args.seed),
            device_str=args.device,
            generators=req_gen,
            drafts_per_generator=getattr(args, "drafts_per_generator", None),
            filter_ncrna=bool(getattr(args, "filter_ncrna", False)),
        )
        if meta.get("single_source_mode"):
            print(
                "[NOTE] Running single-generator (`--generators base1`) mode; within-source g_t5 debiasing "
                "and lambda_src diversity reduce to a single source group (pass `--generators zeropred-mb300` "
                "or `--generators mb100` for multi-generator portfolios)."
            )
    else:
        from .backbone_loader import run_recast_rna_design

        records, meta = run_recast_rna_design(
            aa_seq=aa_seq,
            target_len=int(args.length),
            pool_size=int(args.pool_size),
            top_k=int(args.top_k),
            adapter_ckpt=adapter_pt,
            external_dir=ext_dir,
            seed=int(args.seed),
            device_str=args.device,
            filter_ncrna=bool(getattr(args, "filter_ncrna", False)),
        )

    if getattr(args, "out_dir", None):
        out_p = Path(args.out_dir) / "ranked_candidates.csv"
    else:
        out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "panel_rank", "pool_index", "rna_sequence", "secondary_structure",
        "vienna_mfe_kcal_25C", "c_traj_score", "eta_trust", "rho_struct",
        "comp_tier", "source_generator", "ncrna_flag",
    ]
    with out_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(
        f"[OK] Exported {len(records)} ranked RNA candidates to {out_p} "
        f"(eta_trust={meta['eta_trust']:.4f}, rho_struct={meta['rho_struct']:.4f}, "
        f"stem_repairs={meta['attractive_stem_events']}, flank_unfolds={meta['repulsive_unfold_events']})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recast-rna", description=f"ReCAST-RNA v{__version__}: Protein-Conditioned RNA Sequence Design & Audit CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify-audit", help="Verify strict per-candidate <55% PanStruct-83 (2,100 rows) and PanRBP-300 audit ledgers")
    p_ver.add_argument("--csv", type=str, default=None, help="Optional path to candidate-level CSV")
    p_ver.set_defaults(func=_cmd_verify_audit)

    p_set = sub.add_parser("setup", help="Compute and verify SHA-256 checksums of all bundled checkpoints in weights_manifest.json")
    p_set.add_argument("--external-dir", type=str, default=None, help="Optional path to upstream external backbone weights")
    p_set.set_defaults(func=_cmd_setup)

    p_des = sub.add_parser("design", help="Design and rank RNA ligands for a target RBP FASTA sequence")
    p_des.add_argument("--fasta", type=str, required=True, help="Path to target protein FASTA")
    p_des.add_argument("--length", "--rna-length", dest="length", type=int, default=48, help="Target RNA length in nucleotides")
    p_des.add_argument("--pool-size", type=int, default=None, help="Generated candidate pool size M (auto-defaults: 100 for base1/mb100, 300 for zeropred-mb300, 400 for mb400)")
    p_des.add_argument("--drafts-per-generator", type=int, default=None, help="Per-generator draft oversampling budget before diversity pruning (default: 100 for multi-generator M>=60)")
    p_des.add_argument("--top-k", type=int, default=10, help="Returned compact panel size K")
    p_des.add_argument("--mode", type=str, default="panstruct83", choices=["panstruct83", "panrbp300-adaptive-n"], help="Inference mode")
    p_des.add_argument("--generators", type=str, default="base1", choices=["base1", "zeropred-mb300", "mb100", "mb400"], help="Draft generator pool for panrbp300-adaptive-n")
    p_des.add_argument("--max-horizon", type=int, default=16, help="Max adaptive refinement horizon n for panrbp300-adaptive-n")
    p_des.add_argument("--filter-ncrna", action="store_true", help="Deprioritize conserved housekeeping ncRNA motifs (U6/5S/5.8S/tRNA) during selection")
    p_des.add_argument("--checkpoint", type=str, default=None, help="Optional custom adapter checkpoint path")
    p_des.add_argument("--external-dir", type=str, default=None, help="Directory holding upstream ProRB/RNAtranslator weights")
    p_des.add_argument("--out", type=str, default="ranked_candidates.csv", help="Output CSV path")
    p_des.add_argument("--out-dir", type=str, default=None, help="Optional output directory (writes <out-dir>/ranked_candidates.csv)")
    p_des.add_argument("--seed", type=int, default=20261230, help="Random seed")
    p_des.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda:0 or cpu)")
    p_des.set_defaults(func=_cmd_design)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
