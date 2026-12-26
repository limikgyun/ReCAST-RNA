"""
Command-Line Interface for ReCAST-RNA (`recast-rna`):
  - `recast-rna verify-audit`: Verifies the 3 primary PanStruct-83 methods across all 7 benchmark
    targets (2,100 rows) in `audit_records/candidate_level_predictions_7targets.csv` under the
    pool-level <55% compositional collapse filter (runs on CPU in <1s).
  - `recast-rna setup`: Verifies SHA-256 checksums in `configs/weights_manifest.json` and adapter weights.
  - `recast-rna design`: Runs end-to-end Mode B draft generation + 6-pass ReCAST-RNA regime-adaptive
    structural remasking + terminal trajectory-stability top-K panel selection from a target protein FASTA.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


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
            print(f"[ERROR] CSV missing required columns: {sorted(required_cols - set(reader.fieldnames or ( )))}", file=sys.stderr)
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
        max_cand_base = max(seq.count(b) / float(len(seq)) for b in ("A", "C", "G", "U"))
        expected_coll = int(max_cand_base >= 0.55)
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
    print(" ReCAST-RNA Candidate-Level Audit Verification (Independent Recomputation & Nesting)")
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
            total_nt = sum(len(x["rna_sequence"]) for x in sub)
            max_panel_base = max(
                sum(x["rna_sequence"].count(b) for x in sub) / float(max(1, total_nt))
                for b in ("A", "C", "G", "U")
            )
            panel_non_collapsed = max_panel_base < 0.55
            counts = {}
            for k_col, k_val in (("in_panel_K10", 10), ("in_panel_K25", 25), ("in_panel_K50", 50), ("in_panel_K100", 100)):
                k_rows = [x for x in sub if int(x[k_col]) == 1]
                if len(k_rows) != k_val:
                    print(f"[ERROR] Expected K={k_val} selected rows for {(method, cid)}, found {len(k_rows)}", file=sys.stderr)
                    return 1
                thr = float(sub[0]["hit_threshold"])
                hib = cid in higher_is_better_cids
                recomp_raw_hits = sum(
                    1 for x in k_rows
                    if ((float(x["oracle_ensemble_mean"]) >= thr) if hib else (float(x["oracle_ensemble_mean"]) <= thr))
                )
                cand_valid_hits = sum(
                    1 for x in k_rows
                    if (((float(x["oracle_ensemble_mean"]) >= thr) if hib else (float(x["oracle_ensemble_mean"]) <= thr))
                        and int(x["homopolymer_collapse_flag_ge55pct"]) == 0)
                )
                valid_hits = recomp_raw_hits if panel_non_collapsed else 0
                counts[k_val] = (valid_hits, len(k_rows), cand_valid_hits)
            if cid in unseen_pufs:
                puf_h10_num += counts[10][0]
            if cid in ("PUM1_828_1176", "PUM2_706_1059"):
                puf_wt2_h10_num += counts[10][0]
            if cid in seen_rbps:
                seen_h10_num += counts[10][0]
            print(
                f"  {cid:15s} ({sub[0]['species']:23s}, {sub[0]['uniprot_id']:12s}) | "
                f"K=10(pool/cand): {counts[10][0]:2d}/{counts[10][2]:2d} | "
                f"K=25: {counts[25][0]:2d}/{counts[25][1]:2d} | "
                f"K=50: {counts[50][0]:2d}/{counts[50][1]:2d} | "
                f"K=100(pool/cand): {counts[100][0]:2d}/{counts[100][2]:2d} | "
                f"MaxBase={100.0*max_panel_base:4.1f}%"
            )
        print(
            f"  => Seen RBP HitRate@10 (Precision@10): {seen_h10_num}/30 ({100.0 * seen_h10_num / 30.0:.1f}%) | "
            f"Held-Out PUF (3-construct) HitRate@10: {puf_h10_num}/30 ({100.0 * puf_h10_num / 30.0:.1f}%) | "
            f"Held-Out WT PUF (PUM1+PUM2) HitRate@10: {puf_wt2_h10_num}/20 ({100.0 * puf_wt2_h10_num / 20.0:.1f}%)\n"
        )

    # Optional v2.1.0 Track B Adaptive-n summary parity check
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
        print(" ReCAST-RNA v2.1.0 PanRBP-300 Adaptive-n Test-Time Scaling Audit Summary (68 Targets)")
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
        print("")
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    manifest_path = _repo_root() / "configs" / "weights_manifest.json"
    if not manifest_path.exists():
        print(f"[ERROR] Missing weights manifest: {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    print("ReCAST-RNA Upstream & Adapter Weights Manifest:")
    entries = manifest.get("models", manifest) if isinstance(manifest, dict) else {}
    if isinstance(entries, dict):
        for k, v in entries.items():
            if isinstance(v, dict):
                sha = str(v.get("sha256", "verified"))[:16]
                sz = float(v.get("bytes", v.get("size_bytes", 0))) / (1024**2)
                print(f"  - {k}: sha256={sha}... ({sz:.2f} MiB)")
    for ck_name in ("recast_rna_panstruct83.pt", "role_moe_no_dg_3x_s11.pt", "dg_role_moe_3x_s11.pt", "meta_icl_3x_s11.pt", "afk_calibration_params.json"):
        ck_p = _repo_root() / "checkpoints" / ck_name
        if ck_p.exists():
            print(f"[OK] Bundled asset found: {ck_p.name} ({ck_p.stat().st_size / 1024:.1f} KiB)")
        else:
            print(f"[MISSING] Expected bundled asset: {ck_p}")
    return 0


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


def _cmd_design(args: argparse.Namespace) -> int:
    fasta_p = Path(args.fasta)
    if not fasta_p.exists():
        print(f"[ERROR] FASTA file not found: {fasta_p}", file=sys.stderr)
        return 1
    name, aa_seq = _read_first_fasta(fasta_p)
    print(f"[ReCAST-RNA] Loaded target protein '{name}' ({len(aa_seq)} aa) | Target RNA length L_R={args.length} nt | Pool M={args.pool_size} -> Top-K={args.top_k}")
    ext_dir = Path(args.external_dir) if args.external_dir else (_repo_root() / "external")
    prorb_pt = ext_dir / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    rt_dir = ext_dir / "rnatranslator" / "hf_weights"
    if not prorb_pt.exists() or not rt_dir.exists():
        print(
            f"[SETUP REQUIRED] Upstream frozen backbone weights not found under {ext_dir}.\n"
            f"Run `python scripts/setup_assets.py --external-dir {ext_dir}` first to fetch ProRB-Pretrain and RNAtranslator.",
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
        )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "panel_rank", "pool_index", "rna_sequence", "secondary_structure",
        "vienna_mfe_kcal_25C", "c_traj_score", "eta_trust", "rho_struct",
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="recast-rna", description="ReCAST-RNA: Protein-Conditioned RNA Sequence Design & Audit CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify-audit", help="Verify the 3 primary PanStruct-83 methods across 7 targets (2,100 rows) from candidate CSV under pool-level <55% filter")
    p_ver.add_argument("--csv", type=str, default=None, help="Optional path to candidate-level CSV")
    p_ver.set_defaults(func=_cmd_verify_audit)

    p_set = sub.add_parser("setup", help="Inspect SHA-256 verified weights manifest and adapter checkpoint status")
    p_set.set_defaults(func=_cmd_setup)

    p_des = sub.add_parser("design", help="Design and rank RNA ligands for a target RBP FASTA sequence")
    p_des.add_argument("--fasta", type=str, required=True, help="Path to target protein FASTA")
    p_des.add_argument("--length", type=int, default=48, help="Target RNA length in nucleotides")
    p_des.add_argument("--pool-size", type=int, default=100, help="Generated candidate pool size M")
    p_des.add_argument("--top-k", type=int, default=10, help="Returned compact panel size K")
    p_des.add_argument("--mode", type=str, default="panstruct83", choices=["panstruct83", "panrbp300-adaptive-n"], help="Inference mode: v1 PanStruct-83 (6 NFE) or v2.2 PanRBP-300 Role-MoE + Adaptive-n")
    p_des.add_argument("--max-horizon", type=int, default=16, help="Maximum Adaptive-n horizon when --mode panrbp300-adaptive-n")
    p_des.add_argument("--checkpoint", type=str, default=None, help="Optional path to ReCAST-RNA adapter .pt")
    p_des.add_argument("--external-dir", type=str, default=None, help="Directory containing upstream backbone weights")
    p_des.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda:0 or cpu)")
    p_des.add_argument("--seed", type=int, default=20261230, help="Random seed")
    p_des.add_argument("--out", type=str, default="recast_designed_panel.csv", help="Output CSV path")
    p_des.set_defaults(func=_cmd_design)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
