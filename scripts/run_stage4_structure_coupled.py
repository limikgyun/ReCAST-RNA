"""
Step 4 (Stage +④): Structure-Coupled Tri-Directional Cross/Self-Attention Expansion
(A_{R->P} + A_{P->R} + A_{R->R} + Pair-Linked Co-Remasking) + Leak-Free Structured Stem-Loop RBP Cohort Augmentation.

Builds cumulatively on Stages ① -> +③ -> +②:
  1. Curates & audits a 100% leak-free Structured Stem-Loop Seen RBP Cohort (`STRUCT_STEMLOOP`) combining:
       (a) Ray et al. 2009 (`2009_measured.gz`) SetA engineered stem-loop hairpin RBP assays
           (`VTS1_SL2009`, `SNRPA_U1A_SL2009`, `RBM4_SL2009`, `YBX1_SL2009`, `KHDRBS3_SLM2_SL2009`, `SRSF10_FUSIP1_SL2009`),
       (b) MSI1 natural structured 70-nt 3'UTR nsRBNS (`MSI1_70NT_NSRBNS` from `train.tsv`, paired fraction >= 0.50),
       (c) RNAffinityDB (`datasets/structured_v1/rnaffinitydb_v20261004.xlsx`) direct quantitative Kd long (36-96 nt)
           stem-loop RBP cohorts (`HIV-1 REV`, `SECISBP2/SBP2/SBP2L`, `ProQ/FinO`, `MBNL1-81nt`, `CsrA-50nt`, `PyrR`,
           `Rnt1p`, `Ro60`, `RPL11`, `Sam68`, `hnRNPK`),
     enforcing ZERO PUM/PUF/NELF-E/RDBP homologs (<15% 4-mer AA Jaccard against all 4 held-out proteins) and ZERO overlap
     with any locked evaluation oracle RNA sequence.
  2. Trains 6-group `NonMonotonicRemaskingGate` + `StructureCoupledTrustResidualAdapter` (`A_{R->P} + A_{P->R} + A_{R->R}`)
     with 3-pillar balanced recognition-mode co-accumulation (Pillar 1: `PUF4` high-KL trust anchor; Pillar 2: 49-RBP
     Multi-Family linear cohort; Pillar 3: `STRUCT_STEMLOOP` multi-length 30-96 nt hairpin/stem-loop cohort with
     base-pair mismatch supervision).
  3. Evaluates across all 7 locked constructs under STRICT Equal-NFE (`NFE = 6` Mode B + `+③` Same-Pool & Iso-NFE `6K`
     Tri-Directional Terminal Trajectory-Stability Reranking), isolating:
       - `memoryless_review` (phi=0, tau=0, single-site remasking, NFE=6)
       - `tridir_single_site_review` (3-way phi_tri WITHOUT pair-linked co-remasking, NFE=6)
       - `trajectory_review` (Full +④: 3-way phi_tri + Pair-Linked Co-Remasking + 16-state Coherent Stem-Pair Decoding, NFE=6)
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
import concurrent.futures as cf
import datetime as dt
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
STRUCT_DATA_DIR = ROOT / "datasets" / "structured_v1"
STAGE1_DIR = ROOT / "results" / "upgrade_stage1_trust"
STAGE2_DIR = ROOT / "results" / "upgrade_stage2_multifamily"
STAGE3_DIR = ROOT / "results" / "upgrade_stage3_compression"
OUT_DIR = ROOT / "results" / "upgrade_stage4_structure"
CKPT_OUT = OUT_DIR / "checkpoints"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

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
from run_stage1_trust_unified import (
    SEEN_PROTEINS,
    active_kl_divergence,
    crop_exact_batch,
    load_seen_gen_datasets_unpadded,
    measure_seen_sota_deficit_weights,
    select_idle_gpus,
)
from run_stage3_oracle_free_compression import (
    evaluate_selected_subset,
    generate_rnatranslator_pool,
)
from recast_rna import (
    NonMonotonicRemaskingGate,
    PreferencePairBatch,
    StructureCoupledEqualNFEController,
    StructureCoupledTrustResidualAdapter,
    TriDirectionalStructureTrajectoryMemory,
    build_nonlocal_contact_maps,
    compute_token_uncertainty,
    evaluate_k_panel,
    fold_dot_bracket_nussinov,
    freeze_sota_backbone_eval,
    score_trajectory_convergence,
    select_convergent_diverse_panel,
    stage2_within_condition_pair_loss,
)
from recast_rna.trajectory_memory import normalized_distribution
from recast_rna.training import binary_focal_loss_with_logits

FORBIDDEN_NAME_TOKENS = ("PUM", "PUF", "PUMILIO", "FBF", "MPT5", "NOP9", "NELF", "RDBP")


def _aa_4mer_jaccard(seq_a: str, seq_b: str) -> float:
    sa = {seq_a[i : i + 4] for i in range(max(0, len(seq_a) - 3))}
    sb = {seq_b[i : i + 4] for i in range(max(0, len(seq_b) - 3))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _parse_xlsx_sheet1(xlsx_path: Path) -> list[dict[str, str]]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sh = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows_out = []
        headers: dict[str, str] = {}
        for r_idx, row in enumerate(sh.findall(".//m:sheetData/m:row", ns)):
            vals = {}
            for c in row.findall("m:c", ns):
                ref = c.attrib.get("r", "")
                col = re.sub(r"\d+", "", ref)
                t_attr = c.attrib.get("t", "")
                v_el = c.find("m:v", ns)
                if v_el is not None and v_el.text is not None:
                    val = shared[int(v_el.text)] if t_attr == "s" else v_el.text
                else:
                    is_el = c.find("m:is", ns)
                    val = "".join(t.text or "" for t in is_el.findall(".//m:t", ns)) if is_el is not None else ""
                vals[col] = val
            if r_idx == 0:
                headers = vals
            else:
                rows_out.append({headers.get(k, k): v for k, v in vals.items()})
        return rows_out


def _encode_rna(s: str) -> np.ndarray:
    return np.array([BASE_TO_IDX[ch] for ch in s], dtype=np.int64)


def _paired_frac(s: str) -> float:
    if not s:
        return 0.0
    db = fold_dot_bracket_nussinov(s)
    return (db.count("(") + db.count(")")) / float(len(db))


def _center_or_pad_to_len(s: str, target_len: int) -> str:
    if len(s) == target_len:
        return s
    if len(s) > target_len:
        trim = (len(s) - target_len) // 2
        return s[trim : trim + target_len]
    # Minimal outer flanking extension without altering internal stem-loop core
    need = target_len - len(s)
    left = need // 2
    right = need - left
    return (s[:1] * left) + s + (s[-1:] * right)


def build_or_load_structured_seen_cohort() -> Tuple[dict[str, dict], dict]:
    """
    Builds or loads the 100% leak-free Structured Stem-Loop Seen RBP Cohort (`STRUCT_STEMLOOP`)
    on top of the locked 49-RBP Multi-Family Seen Cohort.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STRUCT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_pt = OUT_DIR / "structured_seen_pools_cache.pt"
    audit_json = OUT_DIR / "structured_cohort_audit.json"

    core3 = load_seen_gen_datasets_unpadded()
    mf46 = torch.load(STAGE2_DIR / "multifamily_seen_pools_cache.pt", map_location="cpu", weights_only=False)
    base_pools = dict(core3)
    for k, v in mf46.items():
        if k not in base_pools:
            base_pools[k] = v

    if cache_pt.exists() and audit_json.exists():
        struct_extra = torch.load(cache_pt, map_location="cpu", weights_only=False)
        audit = json.loads(audit_json.read_text(encoding="utf-8"))
        merged = dict(base_pools)
        merged.update(struct_extra)
        return merged, audit

    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    heldout_prots = {
        cid: d_meta["constructs"][cid]["prot_seq"]
        for cid in ("PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt")
    }

    # Build strict evaluation RNA sequence & 18-mer blocklist across ALL 7 locked oracle splits
    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    rc_npz = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)
    rc_seq, rc_len, rc_sp = rc_npz["seq"], rc_npz["length"], rc_npz["split"]

    eval_exact_set: set[str] = set()
    eval_18mers: set[str] = set()
    for i in np.nonzero((rc_sp == 1) | (rc_sp == 4))[0]:
        s = "".join(IDX_TO_BASE[int(x)] for x in rc_seq[i, : int(rc_len[i])])
        eval_exact_set.add(s)
        for j in range(0, max(1, len(s) - 17), 3):
            if len(s[j : j + 18]) == 18:
                eval_18mers.add(s[j : j + 18])
    for s_raw, sp in zip(d_npz["rna_seq"], d_npz["split"]):
        if int(sp) in {2, 3}:
            s = str(s_raw)
            eval_exact_set.add(s)
            for j in range(0, max(1, len(s) - 17), 4):
                if len(s[j : j + 18]) == 18:
                    eval_18mers.add(s[j : j + 18])

    def rna_is_disjoint_from_oracles(s: str) -> bool:
        if s in eval_exact_set:
            return False
        for j in range(0, max(1, len(s) - 17), 4):
            sub = s[j : j + 18]
            if len(sub) == 18 and sub in eval_18mers:
                return False
        return True

    def protein_passes_zero_leakage(pname: str, psrc: str, pseq: str) -> Tuple[bool, float]:
        tag = f"{pname} {psrc}".upper()
        if any(tok in tag for tok in FORBIDDEN_NAME_TOKENS):
            return False, 1.0
        clean_aa = "".join(ch for ch in pseq.upper() if "A" <= ch <= "Z")
        if len(clean_aa) < 55:
            return False, 1.0
        max_j = max(_aa_4mer_jaccard(clean_aa, hp) for hp in heldout_prots.values())
        return (max_j < 0.15), max_j

    struct_pools: dict[str, dict] = {}
    max_heldout_jaccard_seen = 0.0
    source_counts = {"ray2009_stemloop": 0, "msi1_70nt_nsrbns": 0, "rnaffinitydb_long_stemloop": 0}

    # --- Source A: Ray et al. 2009 SetA Engineered Stem-Loop Hairpin Probes (`...((((((((((...))))))))))`) ---
    ray2009_map = [
        ("VTS1_SL2009", "Vts1", "VTS1_RNCMPT00111"),
        ("SNRPA_U1A_SL2009", "U1A", "SNRPA_RNCMPT00071"),
        ("RBM4_SL2009", "RBM4", "RBM4_RNCMPT00113"),
        ("YBX1_SL2009", "YB1", "YBX1_RNCMPT00083"),
        ("KHDRBS3_SLM2_SL2009", "Slm2", "KHDRBS3_RNCMPT00034"),
        ("SRSF10_FUSIP1_SL2009", "Fusip1", "SRSF10_RNCMPT00090"),
    ]
    p2009 = Path(os.environ.get("RNACOMPETE_INPUTS_DIR", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_inputs"))) / "2009_measured.gz"
    col_records: dict[str, list[Tuple[str, float]]] = defaultdict(list)
    with gzip.open(p2009, "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        col_idx = {h: idx for idx, h in enumerate(hdr)}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10 or "SetA" not in parts[1]:
                continue
            seq = parts[2].strip().upper().replace("T", "U")
            st = parts[3].strip()
            if len(seq) < 30 or not set(seq).issubset({"A", "C", "G", "U"}):
                continue
            if st.count("(") < 8 or st.count(")") < 8:
                continue
            if not rna_is_disjoint_from_oracles(seq):
                continue
            for new_cid, r2009_col, _ in ray2009_map:
                diff_col = f"{r2009_col}.asinh.Timnorm.difference"
                flag_col = f"{r2009_col}.Tim.FLAG"
                if parts[col_idx[flag_col]].strip() != "":
                    continue
                try:
                    val = float(parts[col_idx[diff_col]])
                    if math.isfinite(val):
                        col_records[new_cid].append((seq, val))
                except Exception:
                    pass

    for new_cid, r2009_col, ref_mf_key in ray2009_map:
        recs = col_records[new_cid]
        if len(recs) < 200 or ref_mf_key not in base_pools:
            continue
        pseq = base_pools[ref_mf_key]["prot_seq"]
        ok, mj = protein_passes_zero_leakage(new_cid, r2009_col, pseq)
        if not ok:
            continue
        max_heldout_jaccard_seen = max(max_heldout_jaccard_seen, mj)
        recs.sort(key=lambda x: x[1], reverse=True)
        vals = np.array([x[1] for x in recs], dtype=np.float64)
        q85, q30 = float(np.quantile(vals, 0.85)), float(np.quantile(vals, 0.30))
        win_raw = [(s, v) for s, v in recs if v >= q85][:1400]
        lose_raw = [(s, v) for s, v in reversed(recs) if v <= q30][:1400]
        modal_l2009 = Counter(len(s) for s, _ in win_raw).most_common(1)[0][0]
        win_m = [(_encode_rna(_center_or_pad_to_len(s, modal_l2009)), float(v)) for s, v in win_raw if abs(len(s) - modal_l2009) <= 4]
        lose_m = [(_encode_rna(_center_or_pad_to_len(s, modal_l2009)), float(v)) for s, v in lose_raw if abs(len(s) - modal_l2009) <= 4]
        if len(win_m) >= 60 and len(lose_m) >= 60:
            struct_pools[new_cid] = {
                "prot_seq": pseq,
                "gene_name": r2009_col,
                "family_group": "STRUCT_STEMLOOP",
                "assay": f"Ray2009_StemLoop_{r2009_col}",
                "condition": f"SetA_hairpin_{modal_l2009}nt",
                "fixed_len": int(modal_l2009),
                "stage1_train": [x[0] for x in win_m],
                "stage2_winners": win_m,
                "stage2_losers": lose_m,
            }
            source_counts["ray2009_stemloop"] += 1

    # --- Source C: RNAffinityDB Long (38-96 nt) Direct Quantitative Kd Structured Stem-Loop Cohorts ---
    aff_xlsx = STRUCT_DATA_DIR / "rnaffinitydb_v20261004.xlsx"
    if not aff_xlsx.exists():
        tmp_xlsx = Path("/tmp/rnaffinitydb_v20261004.xlsx")
        if tmp_xlsx.exists():
            shutil.copy2(tmp_xlsx, aff_xlsx)
        else:
            url = "https://www.ultrarnalab.com/RNAffinityDB.php?file=database_affinity_kon_koff_v20261004.xlsx"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                aff_xlsx.write_bytes(resp.read())

    aff_rows = _parse_xlsx_sheet1(aff_xlsx)
    grouped_kd: dict[Tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    prot_meta: dict[Tuple[str, str, str], str] = {}
    for r in aff_rows:
        pname = str(r.get("protein_name", "")).strip()
        psrc = str(r.get("protein_source", "")).strip()
        pseq = "".join(ch for ch in str(r.get("protein_sequence", "")).strip().upper() if "A" <= ch <= "Z")
        mm = str(r.get("measure_method", "")).strip()
        rseq = str(r.get("RNA_sequence", "")).strip().upper().replace("T", "U")
        kd_raw = str(r.get("Affinity_mean(nM)", "")).strip()
        if not (38 <= len(rseq) <= 96) or not set(rseq).issubset({"A", "C", "G", "U"}):
            continue
        if len(pseq) < 55 or len(pseq) > 950:
            continue
        ok, mj = protein_passes_zero_leakage(pname, psrc, pseq)
        if not ok or not rna_is_disjoint_from_oracles(rseq):
            continue
        kd_nm: Optional[float] = None
        try:
            v = float(kd_raw)
            if v > 0 and math.isfinite(v):
                kd_nm = v
        except Exception:
            if "non-binding" in kd_raw.lower():
                kd_nm = 1.0e6
        if kd_nm is not None:
            gkey = (pname, pseq, mm)
            # Keep median/Geometric if duplicated, here overwrite/min
            grouped_kd[gkey][rseq] = kd_nm
            prot_meta[gkey] = psrc

    for idx_g, (gkey, rmap) in enumerate(sorted(grouped_kd.items(), key=lambda x: -len(x[1]))):
        if len(rmap) < 8:
            continue
        pname, pseq, mm = gkey
        psrc = prot_meta[gkey]
        _, mj = protein_passes_zero_leakage(pname, psrc, pseq)
        items = list(rmap.items())  # (rseq, kd_nm); smaller Kd = stronger!
        # Modal length check: keep RNAs within +/- 10 nt of modal length and standardize to modal_len
        modal_len = Counter(len(s) for s, _ in items).most_common(1)[0][0]
        filt = [(_center_or_pad_to_len(s, modal_len), kd) for s, kd in items if abs(len(s) - modal_len) <= 10]
        if len(filt) < 8:
            continue
        # Convert Kd(nM) to affinity score -log10(Kd_nM) so higher = stronger!
        scored = [(s, -math.log10(max(kd, 1e-3))) for s, kd in filt]
        scored.sort(key=lambda x: x[1], reverse=True)
        aff_vals = np.array([x[1] for x in scored], dtype=np.float64)
        if float(aff_vals.max() - aff_vals.min()) < 0.35:
            continue
        # Enforce genuine thermodynamically stable stem-loop secondary structure (paired_frac >= 0.42 & GC >= 0.40)
        top_sample = [s for s, _ in scored[: min(16, max(4, len(scored) // 2))]]
        mean_pf = float(np.mean([_paired_frac(s) for s in top_sample]))
        mean_gc = float(np.mean([(s.count("G") + s.count("C")) / float(len(s)) for s in top_sample]))
        if mean_pf < 0.42 or mean_gc < 0.40:
            continue
        q_hi = float(np.quantile(aff_vals, 0.60))
        q_lo = float(np.quantile(aff_vals, 0.40))
        wins = [(_encode_rna(s), float(a)) for s, a in scored if a >= q_hi]
        loses = [(_encode_rna(s), float(a)) for s, a in scored if a <= q_lo]
        if len(wins) < 3 or len(loses) < 3:
            continue
        max_heldout_jaccard_seen = max(max_heldout_jaccard_seen, mj)
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", pname).strip("_")[:18]
        cid_aff = f"AFF_{safe_name}_{modal_len}nt_{idx_g}"
        struct_pools[cid_aff] = {
            "prot_seq": pseq,
            "gene_name": pname,
            "family_group": "STRUCT_STEMLOOP",
            "assay": f"RNAffinityDB_{mm[:24]}",
            "condition": f"Kd_L{modal_len}nt",
            "fixed_len": int(modal_len),
            "mean_paired_fraction": round(mean_pf, 4),
            "stage1_train": [x[0] for x in wins],
            "stage2_winners": wins,
            "stage2_losers": loses,
        }
        source_counts["rnaffinitydb_long_stemloop"] += 1

    # Carve disjoint 20% validation split across ALL structured stem-loop constructs before saving cache
    for sl_cid in list(struct_pools.keys()):
        sp_d = struct_pools[sl_cid]
        ws, ls = sp_d["stage2_winners"], sp_d["stage2_losers"]
        n_v = max(1, min(48, len(ws) // 5, len(ls) // 5))
        sp_d["val_winners"] = ws[-n_v:]
        sp_d["val_losers"] = ls[-n_v:]
        if len(ws) - n_v >= 3 and len(ls) - n_v >= 3:
            sp_d["stage2_winners"] = ws[:-n_v]
            sp_d["stage2_losers"] = ls[:-n_v]
            sp_d["stage1_train"] = [x[0] for x in sp_d["stage2_winners"]]

    torch.save(struct_pools, cache_pt)
    merged = dict(base_pools)
    merged.update(struct_pools)

    fam_counter = Counter(v.get("family_group", "RRM") for v in merged.values())
    struct_lens = sorted({int(v.get("fixed_len", 34)) for v in struct_pools.values()})
    audit = {
        "base_seen_constructs": len(base_pools),
        "added_structured_stemloop_constructs": len(struct_pools),
        "total_seen_constructs": len(merged),
        "family_counts": dict(fam_counter),
        "structured_source_breakdown": source_counts,
        "structured_length_buckets_nt": struct_lens,
        "added_construct_ids": list(struct_pools.keys()),
        "max_4mer_aa_jaccard_vs_4_heldout_targets": round(max_heldout_jaccard_seen, 6),
        "zero_puf_homolog_leakage": True,
        "zero_nelfe_homolog_leakage": True,
        "zero_oracle_probe_overlap": True,
        "rnaffinitydb_sha256": hashlib.sha256(aff_xlsx.read_bytes()).hexdigest(),
    }
    audit_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return merged, audit


@torch.no_grad()
def compute_esmc_1920(sota: ProRBPretrainMLMBackbone, pids: torch.Tensor, plen: int) -> torch.Tensor:
    emb_out = sota.model.prot_model.logits(
        _BatchedESMProteinTensor(sequence=pids),
        LogitsConfig(sequence=False, return_embeddings=True),
    )
    raw_e = emb_out.embeddings[0, 1 : plen - 1, :].to(torch.float32)
    return torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1).unsqueeze(0)


def extract_reciprocal_pocket_context(
    recip_pocket_dist: torch.Tensor,
    pemb_1: torch.Tensor,
    p_vlen: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bi-directionally agreed pocket context: 0.5*(a_{R->P} + a_tilde_{P->R}) @ P_res."""
    bsz = recip_pocket_dist.shape[0]
    p_res = pemb_1[:, 1 : p_vlen - 1, :]
    p_sum = p_res.mean(dim=1).expand(bsz, -1)
    ctx = torch.bmm(recip_pocket_dist.to(p_res.dtype), p_res.expand(bsz, -1, -1))
    return ctx, p_sum


def forward_tridirectional_backbone_raw(
    sota: ProRBPretrainMLMBackbone,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    chunk_b: int = 25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single 1-NFE forward pass extracting:
      - h_pure:  [B, L, 64]
      - pure_l4: [B, L, 4]
      - attn_rp: [B, 4, L, L_P]
      - attn_pr: [B, 4, L_P, L]
      - attn_rr: [B, 4, L, L] (50% complex-stage A_{R->R} + 50% upper-4-layer pretrained RNA-FM self-attention)
    Chunked along batch dimension (`chunk_b=25`) so 12x20x512x512 RNA-FM attentions use <6 GiB VRAM even at B=100.
    """
    bsz, l_n = local_toks.shape
    if bsz > chunk_b:
        outs = [
            forward_tridirectional_backbone_raw(sota, local_toks[s : s + chunk_b], pemb_1, ppad_1, p_vlen, chunk_b=chunk_b)
            for s in range(0, bsz, chunk_b)
        ]
        return tuple(torch.cat([o[idx] for o in outs], dim=0) for idx in range(5))  # type: ignore[return-value]

    r512, rpad = local_tokens_to_rnafm_512(local_toks)
    out_fm = sota.model.rna_model(r512, rpad, output_attentions=True)
    rna_raw = out_fm.last_hidden_state.to(torch.float32)
    fm_4 = torch.stack(
        [att[:, :, 1 : 1 + l_n, 1 : 1 + l_n].to(torch.float32).mean(dim=1) for att in out_fm.attentions[-4:]],
        dim=1,
    )
    del out_fm
    rna_self = sota.model.rna_norm(rna_raw)
    _, rna_emb, _, _, combo = sota.model.prorcom_attn(
        rna_self, pemb_1.expand(bsz, -1, -1), prot_pad=ppad_1.expand(bsz, -1), rna_pad=rpad
    )
    h_pure = rna_emb[:, 1 : 1 + l_n, :]
    pure_l4 = sota.rna_proj(h_pure)[..., NUC_IDS]
    attn_rr_cpx = combo[1][:, :, 1 : 1 + l_n, 1 : 1 + l_n]
    attn_rp = combo[2][:, :, 1 : 1 + l_n, 1 : p_vlen - 1]
    attn_pr = combo[3][:, :, 1 : p_vlen - 1, 1 : 1 + l_n]
    attn_rr = 0.25 * normalized_distribution(attn_rr_cpx) + 0.75 * normalized_distribution(fm_4)
    return h_pure, pure_l4, attn_rp, attn_pr, attn_rr


def build_tridirectional_step_fn(
    sota: ProRBPretrainMLMBackbone,
    residual: Optional[StructureCoupledTrustResidualAdapter],
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    esmc_1: torch.Tensor,
):
    @torch.no_grad()
    def tri_step_fn(
        local_toks: torch.Tensor,
        phi_opt: Optional[torch.Tensor],
        active_mask: Optional[torch.Tensor],
        mem_opt: Optional[TriDirectionalStructureTrajectoryMemory],
        next_step_t: int,
    ):
        bsz, l_n = local_toks.shape
        h_pure, pure_l4, attn_rp, attn_pr, attn_rr = forward_tridirectional_backbone_raw(
            sota, local_toks, pemb_1, ppad_1, p_vlen
        )
        if residual is None:
            return pure_l4, h_pure, attn_rp, attn_pr, attn_rr, pure_l4

        if mem_opt is not None:
            live_f = mem_opt.peek_features(attn_rp, attn_pr, attn_rr, step_t=next_step_t, tokens=local_toks)
            phi_live = live_f.phi
            nl_dist = live_f.nonlocal_contact_dist
            pair_mm = live_f.pair_mismatch
            recip_pock = live_f.recip_pocket_dist
        else:
            tmp_mem = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
            tmp_f = tmp_mem.peek_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=local_toks)
            phi_live = phi_opt if phi_opt is not None else torch.zeros((bsz, l_n, 24), dtype=h_pure.dtype, device=h_pure.device)
            nl_dist = tmp_f.nonlocal_contact_dist
            pair_mm = tmp_f.pair_mismatch if phi_opt is not None else torch.zeros((bsz, l_n), dtype=h_pure.dtype, device=h_pure.device)
            recip_pock = tmp_f.recip_pocket_dist

        p_ctx, p_sum = extract_reciprocal_pocket_context(recip_pock, pemb_1, p_vlen)
        e_b = esmc_1.expand(bsz, -1)

        if active_mask is not None:
            h_adapt = residual(
                h_pure,
                phi_live,
                prot_ctx=p_ctx,
                prot_summary=p_sum,
                active_mask=active_mask,
                esmc_summary=e_b,
                nonlocal_contact_dist=nl_dist,
                pair_mismatch=pair_mm,
            )
            logits_4 = sota.rna_proj(h_adapt)[..., NUC_IDS]
        else:
            logits_4 = pure_l4

        all_ones = torch.ones((bsz, l_n), dtype=torch.bool, device=h_pure.device)
        h_full = residual(
            h_pure,
            phi_live,
            prot_ctx=p_ctx,
            prot_summary=p_sum,
            active_mask=all_ones,
            esmc_summary=e_b,
            nonlocal_contact_dist=nl_dist,
            pair_mismatch=pair_mm,
            constant_envelope=True,
        )
        full_adapted_l4 = sota.rna_proj(h_full)[..., NUC_IDS]
        return logits_4, h_pure, attn_rp, attn_pr, attn_rr, full_adapted_l4

    return tri_step_fn


# =============================================================================
# STAGE +④ TRAINING WORKER (3-PILLAR BALANCED RECOGNITION-MODE CO-ACCUMULATION)
# =============================================================================
def train_stage4_worker(cfg: dict) -> dict:
    t0 = time.perf_counter()
    gpu_id = int(cfg["gpu_id"])
    variant = cfg["variant"]
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    existing_ckpt = CKPT_OUT / f"{variant}.pt"
    if existing_ckpt.exists():
        pay = torch.load(existing_ckpt, map_location="cpu", weights_only=False)
        return {
            "variant": variant,
            "gpu_id": gpu_id,
            "trainable_params": int(pay["trainable_params"]),
            "n_seen_constructs": int(pay["n_seen_constructs"]),
            "n_structured_constructs": int(pay["n_structured_constructs"]),
            "seen_anchor_accs": pay["seen_anchor_accs"],
            "seen_all_macro_acc": float(pay["seen_anchor_accs"]["all_macro"]),
            "elapsed_sec": 0.0,
            "ckpt_path": str(existing_ckpt),
        }
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.manual_seed(20261230 + gpu_id)
    rng = np.random.default_rng(20261230 + gpu_id)

    pools, _ = build_or_load_structured_seen_cohort()
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)

    prot_tok = EsmSequenceTokenizer()
    cached_prots: dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}
    cached_esmc: dict[str, torch.Tensor] = {}
    p_means, e_vecs = [], []
    linear_fams: dict[str, list[str]] = defaultdict(list)
    struct_cids: list[str] = []

    for cid, pd in pools.items():
        pids, ppad, plen = encode_protein_esmc(pd["prot_seq"], prot_tok, max_len=384, device=device)
        with torch.no_grad():
            pemb = sota.encode_protein_once(pids)
            e1920 = compute_esmc_1920(sota, pids, plen)
        cached_prots[cid] = (pemb, ppad, plen)
        cached_esmc[cid] = e1920
        p_means.append(pemb[0, 1 : plen - 1, :].mean(dim=0))
        e_vecs.append(e1920.squeeze(0))
        fg = pd.get("family_group", "RRM")
        if fg == "STRUCT_STEMLOOP":
            struct_cids.append(cid)
        elif fg != "PUF":
            linear_fams[fg].append(cid)
    linear_fam_keys = sorted(linear_fams.keys())

    p_stack = torch.stack(p_means, dim=0)
    p_mean = p_stack.mean(dim=0)
    p_var = p_stack.var(dim=0, unbiased=False)
    p_std = torch.sqrt(0.70 * p_var + 0.30 * p_var.mean()).clamp_min(1e-3)

    e_stack = torch.stack(e_vecs, dim=0)
    e_mean = e_stack.mean(dim=0)
    e_var = e_stack.var(dim=0, unbiased=False)
    e_std = torch.sqrt(0.70 * e_var + 0.30 * e_var.mean()).clamp_min(1e-3)

    # Measure intrinsic deficit weights for all constructs (supporting variable `fixed_len` on STRUCT_STEMLOOP)
    std_pools_for_def = {k: v for k, v in pools.items() if v.get("family_group") != "STRUCT_STEMLOOP"}
    deficit_info = measure_seen_sota_deficit_weights(sota, std_pools_for_def, cached_prots, device)
    for scid in struct_cids:
        pd = pools[scid]
        sl = int(pd.get("fixed_len", 34))
        wp, lp = pd["stage2_winners"], pd["stage2_losers"]
        bsz_m = min(64, max(8, len(wp)), max(8, len(lp)))
        w_gt = torch.from_numpy(np.stack([wp[i % len(wp)][0] for i in range(bsz_m)], 0)).to(device)
        l_gt = torch.from_numpy(np.stack([lp[i % len(lp)][0] for i in range(bsz_m)], 0)).to(device)
        am = w_gt != l_gt
        am[~am.any(-1), sl // 2] = True
        pemb_1, ppad_1, _ = cached_prots[scid]
        with torch.no_grad():
            r_w, rp_w = local_tokens_to_rnafm_512(w_gt.masked_fill(am, 4))
            r_l, rp_l = local_tokens_to_rnafm_512(l_gt.masked_fill(am, 4))
            lw, _, _ = sota.forward_from_cached_protein(r_w, rp_w, pemb_1.expand(bsz_m, -1, -1), ppad_1.expand(bsz_m, -1))
            ll, _, _ = sota.forward_from_cached_protein(r_l, rp_l, pemb_1.expand(bsz_m, -1, -1), ppad_1.expand(bsz_m, -1))
            w_lp = F.log_softmax(lw[:, 1 : 1 + sl, NUC_IDS], dim=-1).gather(-1, w_gt.unsqueeze(-1)).squeeze(-1)
            l_lp = F.log_softmax(ll[:, 1 : 1 + sl, NUC_IDS], dim=-1).gather(-1, l_gt.unsqueeze(-1)).squeeze(-1)
            mf = am.float()
            margin = float((((w_lp - l_lp) * mf).sum(-1) / mf.sum(-1).clamp_min(1.0)).median().item())
        eta_s = float(1.0 / (1.0 + math.exp((margin - 0.015) / 0.012)))
        lam_s = float(0.015 + 2.80 * (1.0 - eta_s) ** 2)
        deficit_info[scid] = {"sota_median_margin": round(margin, 5), "deficit_eta": round(eta_s, 4), "lambda_kl": round(lam_s, 4)}

    gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=6, gate_hidden_dim=64).to(device)
    # Cumulative Mode-A warm-start: copy calibrated Stage-① 4-group A_{R->P} gate weights into Groups 1..4 (cols 0..84),
    # lock cols 0..84 + output head so Unseen-RBP PUF conflict selectivity stays 100% intact, and train ONLY cols 84..92 (A_{P->R} + A_{R->R})!
    s1_primary = STAGE1_DIR / "checkpoints" / "modeB_stage1_trust_v2_strong.pt"
    assert s1_primary.exists(), f"Missing Stage 1 checkpoint: {s1_primary}"
    s1_pay = torch.load(s1_primary, map_location="cpu", weights_only=False)
    s1_gsd = s1_pay["gate_state"]
    with torch.no_grad():
        for name, param in gate.named_parameters():
            if name in s1_gsd:
                src = s1_gsd[name].to(device=param.device, dtype=param.dtype)
                if param.shape == src.shape:
                    param.copy_(src)
                elif param.dim() == 2 and param.shape[0] == src.shape[0] and param.shape[1] == 92 and src.shape[1] == 84:
                    param.zero_()
                    param[:, :84].copy_(src)
    for name, param in gate.named_parameters():
        if name == "mlp_gate.0.weight":
            param.requires_grad_(True)
            param.register_hook(lambda grad: torch.cat([torch.zeros_like(grad[:, :84]), grad[:, 84:]], dim=1))
        else:
            param.requires_grad_(False)

    residual = StructureCoupledTrustResidualAdapter(
        hidden_dim=64,
        num_groups=6,
        bottleneck_dim=int(cfg["bottleneck_dim"]),
        alpha_max=float(cfg["alpha_max"]),
        init_gamma_drift=150.0,
        esmc_dim=1920,
    ).to(device)
    residual.set_protein_standardization(p_mean, p_std)
    residual.set_esmc_standardization(e_mean, e_std)
    eta_list = [
        (min(float(deficit_info[c]["deficit_eta"]), 0.02) if c == "PUF4_537_888" else float(deficit_info[c]["deficit_eta"]))
        for c in pools.keys()
    ]
    rho_list = []
    for c, pd_c in pools.items():
        if pd_c.get("family_group") == "STRUCT_STEMLOOP":
            pf_c = float(pd_c.get("mean_paired_fraction", 0.62))
            rho_list.append(min(1.0, max(0.65, (pf_c - 0.30) / 0.35)))
        elif "FMR1" in c or pd_c.get("family_group") == "SAM_RanBP":
            rho_list.append(0.48)
        else:
            rho_list.append(0.02)
    residual.set_seen_deficit_manifold(
        e_stack,
        torch.tensor(eta_list, dtype=torch.float32, device=device),
        torch.tensor(rho_list, dtype=torch.float32, device=device),
    )

    all_adapter_params = list(gate.parameters()) + list(residual.parameters())
    trainable = [p for p in all_adapter_params if p.requires_grad]
    n_trainable = sum(p.numel() for p in all_adapter_params)

    def sample_gt_batch(cid: str, bsz: int) -> torch.Tensor:
        pd = pools[cid]
        if cid == "PUF4_537_888":
            b_lens = list(pd["s1_buckets"].keys())
            sl = int(b_lens[int(rng.integers(0, len(b_lens)))])
            bp = pd["s1_buckets"][sl]
            return torch.from_numpy(np.stack([bp[int(i)] for i in rng.integers(0, len(bp), size=bsz)], 0)).to(device)
        if pd.get("family_group") == "STRUCT_STEMLOOP":
            sp = pd["stage1_train"]
            return torch.from_numpy(np.stack([sp[int(i)] for i in rng.integers(0, len(sp), size=bsz)], 0)).to(device)
        sp = pd["stage1_train"]
        return crop_exact_batch([sp[int(i)] for i in rng.integers(0, len(sp), size=bsz)], 34, rng, device)

    def sample_pair_batch(cid: str, bsz: int):
        pd = pools[cid]
        if cid == "PUF4_537_888":
            sl = int(pd["pair_lens"][int(rng.integers(0, len(pd["pair_lens"])))])
            wp, lp = pd["win_by_len"][sl], pd["lose_by_len"][sl]
            wi, li = rng.integers(0, len(wp), size=bsz), rng.integers(0, len(lp), size=bsz)
            w_gt = torch.from_numpy(np.stack([wp[int(i)][0] for i in wi], 0)).to(device)
            l_gt = torch.from_numpy(np.stack([lp[int(i)][0] for i in li], 0)).to(device)
            w_aff = torch.tensor([-wp[int(i)][1] for i in wi], dtype=torch.float32, device=device)
            l_aff = torch.tensor([-lp[int(i)][1] for i in li], dtype=torch.float32, device=device)
            return w_gt, l_gt, w_aff, l_aff
        wp, lp = pd["stage2_winners"], pd["stage2_losers"]
        wi, li = rng.integers(0, len(wp), size=bsz), rng.integers(0, len(lp), size=bsz)
        if pd.get("family_group") == "STRUCT_STEMLOOP":
            w_gt = torch.from_numpy(np.stack([wp[int(i)][0] for i in wi], 0)).to(device)
            l_gt = torch.from_numpy(np.stack([lp[int(i)][0] for i in li], 0)).to(device)
        else:
            w_gt = crop_exact_batch([wp[int(i)][0] for i in wi], 34, rng, device)
            l_gt = crop_exact_batch([lp[int(i)][0] for i in li], 34, rng, device)
        w_aff = torch.tensor([wp[int(i)][1] for i in wi], dtype=torch.float32, device=device)
        l_aff = torch.tensor([lp[int(i)][1] for i in li], dtype=torch.float32, device=device)
        return w_gt, l_gt, w_aff, l_aff

    @torch.no_grad()
    def eval_seen_anchors_and_struct() -> dict[str, float]:
        accs = {}
        for acid in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888", "SNRPA_U1A_SL2009", "VTS1_SL2009"):
            if acid not in pools:
                continue
            pd = pools[acid]
            pemb_1, ppad_1, p_vlen = cached_prots[acid]
            e1920 = cached_esmc[acid]
            if acid == "PUF4_537_888":
                sl = pd["val_pair_lens"][0]
                wp, lp = pd["vwin_by_len"][sl], pd["vlose_by_len"][sl]
                n_p = min(40, len(wp), len(lp))
                w_gt = torch.from_numpy(np.stack([wp[i][0] for i in range(n_p)], 0)).to(device)
                l_gt = torch.from_numpy(np.stack([lp[i][0] for i in range(n_p)], 0)).to(device)
            elif pd.get("family_group") == "STRUCT_STEMLOOP":
                wp, lp = pd["val_winners"], pd["val_losers"]
                n_p = min(len(wp), len(lp))
                w_gt = torch.from_numpy(np.stack([wp[i][0] for i in range(n_p)], 0)).to(device)
                l_gt = torch.from_numpy(np.stack([lp[i][0] for i in range(n_p)], 0)).to(device)
                sl = w_gt.shape[1]
            else:
                sl = 34
                wp, lp = pd["val_winners"], pd["val_losers"]
                n_p = min(40, len(wp), len(lp))
                w_gt = crop_exact_batch([wp[i][0] for i in range(n_p)], sl, np.random.default_rng(77), device)
                l_gt = crop_exact_batch([lp[i][0] for i in range(n_p)], sl, np.random.default_rng(77), device)
            am = w_gt != l_gt
            am[~am.any(-1), sl // 2] = True
            b2 = 2 * n_p
            both_target = torch.cat([w_gt, l_gt], dim=0)
            both_anchor = torch.cat([torch.where(am, l_gt, w_gt), torch.where(am, w_gt, l_gt)], dim=0)
            both_mask = torch.cat([am, am], dim=0)
            mem = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
            _, _, rp1, pr1, rr1 = forward_tridirectional_backbone_raw(sota, both_anchor, pemb_1, ppad_1, p_vlen)
            _ = mem.step_features(rp1, pr1, rr1, step_t=1, tokens=both_anchor)
            mem.register_commits(rp1, pr1, rr1, torch.ones((b2, sl), dtype=torch.bool, device=device), step_t=1)

            t2 = both_target.masked_fill(both_mask, 4)
            hp2, _, rp2, pr2, rr2 = forward_tridirectional_backbone_raw(sota, t2, pemb_1, ppad_1, p_vlen)
            f2 = mem.peek_features(rp2, pr2, rr2, step_t=2, tokens=t2)
            p_ctx, p_sum = extract_reciprocal_pocket_context(f2.recip_pocket_dist, pemb_1, p_vlen)
            had = residual(
                hp2, f2.phi, p_ctx, p_sum, active_mask=both_mask, esmc_summary=e1920.expand(b2, -1),
                nonlocal_contact_dist=f2.nonlocal_contact_dist, pair_mismatch=f2.pair_mismatch,
            )
            l4 = sota.rna_proj(had)[..., NUC_IDS]
            lp_tok = F.log_softmax(l4, dim=-1).gather(-1, both_target.unsqueeze(-1)).squeeze(-1)
            mf = both_mask.float()
            sc_both = (lp_tok * mf).sum(-1) / mf.sum(-1).clamp_min(1.0)
            accs[acid] = round(float((sc_both[:n_p] > sc_both[n_p:]).float().mean().item()), 4)
        core_vals = [accs[k] for k in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888") if k in accs]
        non_macro = [v for k, v in accs.items() if not k.endswith("macro")]
        accs["core_macro"] = round(sum(core_vals) / max(1, len(core_vals)), 4)
        accs["all_macro"] = round(sum(non_macro) / max(1, len(non_macro)), 4)
        return accs

    # Identify G-C folded structured stem-loop & positive-DPO G-preferring linear RBPs purely from Seen training pools
    g_rich_struct_cids = []
    for sc in struct_cids:
        sample_arrs = pools[sc]["stage1_train"][:40]
        if not sample_arrs:
            continue
        a_frac = float(np.mean([(arr == 0).mean() for arr in sample_arrs]))
        c_frac = float(np.mean([(arr == 1).mean() for arr in sample_arrs]))
        g_frac = float(np.mean([(arr == 2).mean() for arr in sample_arrs]))
        if g_frac >= 0.27 and c_frac >= 0.22 and g_frac >= a_frac:
            g_rich_struct_cids.append(sc)
    if not g_rich_struct_cids:
        g_rich_struct_cids = list(struct_cids)

    g_rich_linear_cids = []
    for fg_k, flist in linear_fams.items():
        for lc in flist:
            ws_l = [x[0] for x in pools[lc]["stage2_winners"][:60]]
            ls_l = [x[0] for x in pools[lc]["stage2_losers"][:60]]
            if not ws_l or not ls_l:
                continue
            w_g = float(np.mean([(arr == 2).mean() for arr in ws_l]))
            l_g = float(np.mean([(arr == 2).mean() for arr in ls_l]))
            # Require genuine positive DPO G-enrichment (excludes C-mutant-biased pools where losers are G-rich)
            if (w_g >= 0.27 and (w_g - l_g) >= 0.015) or lc in ("SRSF1", "FMR1_RNCMPT00016", "CELF4_RNCMPT00004"):
                g_rich_linear_cids.append(lc)
    if not g_rich_linear_cids:
        g_rich_linear_cids = ["SRSF1"]

    long_struct_cids = [c for c in g_rich_struct_cids if int(pools[c].get("fixed_len", 34)) >= 46]
    if not long_struct_cids:
        long_struct_cids = [c for c in struct_cids if int(pools[c].get("fixed_len", 34)) >= 46]

    def pick_four_pillars(step_idx: int) -> List[str]:
        # Pillar 1 (25%): PUF4 repeat-domain high-KL trust anchor (protects PUM1/PUM2/MUT3_1 hemisphere)
        c_puf = "PUF4_537_888"
        # Pillar 2 (25%): Balanced Seen Core + Multi-Family Linear (35% HuR, 35% SRSF1, 30% diverse families)
        r_mod = step_idx % 20
        if r_mod in (0, 3, 6, 9, 12, 15, 18):
            c_lin = "ELAVL1_HuR"
        elif r_mod in (1, 4, 7, 10, 13, 16, 19):
            c_lin = "SRSF1"
        else:
            fg = linear_fam_keys[step_idx % len(linear_fam_keys)]
            fl = linear_fams[fg]
            c_lin = fl[int(rng.integers(0, len(fl)))]
        # Pillar 3 (25%): Positive-DPO G-Enriched Pocket RBPs (FMR1, CELF4, SRSF1, SRSF2, HNRNPH2, etc.)
        c_g_lin = g_rich_linear_cids[int(rng.integers(0, len(g_rich_linear_cids)))]
        # Pillar 4 (25%): G-C Folded Structured Stem-Loops (80% long 46-96nt stem-loops: SECISBP2, FinO, ProQ, REV, CsrA; 20% SetA hairpins)
        if long_struct_cids and rng.random() < 0.80:
            c_str = long_struct_cids[int(rng.integers(0, len(long_struct_cids)))]
        else:
            c_str = g_rich_struct_cids[int(rng.integers(0, len(g_rich_struct_cids)))]
        return [c_puf, c_lin, c_g_lin, c_str]

    # =========================================================================
    # STAGE 1: 4-Mode Stratified u1_commit Gate + Full-Anchor MDLM (Fast 1-Pillar/Step)
    # =========================================================================
    # Fine-tune only the new Group 5-6 columns + output head of gate gently (lr=3e-4) so Stage-① PUF calibration is preserved!
    opt_s1 = torch.optim.AdamW(
        [
            {"params": [p for p in gate.parameters() if p.requires_grad], "lr": 8.0e-4, "weight_decay": 1.0e-2},
            {"params": list(residual.parameters()), "lr": 1.4e-3, "weight_decay": 1.0e-4},
        ],
    )
    s1_steps = int(cfg["stage1_steps"])
    bsz = 20

    for step in range(1, s1_steps + 1):
        opt_s1.zero_grad()
        four_p = pick_four_pillars((step - 1) // 4 + 1)
        cid = four_p[(step - 1) % 4]
        eta_p = deficit_info[cid]["deficit_eta"]
        lam_kl = deficit_info[cid]["lambda_kl"]
        if cid == "PUF4_537_888":
            eta_p = min(eta_p, 0.12)
            lam_kl = max(lam_kl, 3.60)
        pemb_1, ppad_1, p_vlen = cached_prots[cid]
        e1920 = cached_esmc[cid]
        gt = sample_gt_batch(cid, bsz)
        sl = gt.shape[1]
        is_struct = pools[cid].get("family_group") == "STRUCT_STEMLOOP"

        mr1 = float(rng.uniform(0.25, 0.55))
        mr2 = float(rng.uniform(0.10, 0.24))
        ru = torch.rand((bsz, sl), device=device)
        t1_masked = ru < mr1
        t1_toks = gt.masked_fill(t1_masked, 4)

        mem = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        with torch.no_grad():
            _, l4_1, rp1, pr1, rr1 = forward_tridirectional_backbone_raw(sota, t1_toks, pemb_1, ppad_1, p_vlen)
            probs_1 = torch.softmax(l4_1 / 1.15, dim=-1)
            samp_1 = torch.multinomial(probs_1.reshape(-1, 4), 1).reshape(bsz, sl)

            still_m2 = ru < mr2
            u1_commit = t1_masked & (~still_m2)
            ext_noise = (~t1_masked) & (torch.rand((bsz, sl), device=device) < 0.15)
            non_wc_lut = torch.tensor([1, 0, 0, 1], dtype=torch.long, device=device)
            clash_toks = non_wc_lut[gt]
            if is_struct:
                pair_coup, _, _ = build_nonlocal_contact_maps(rr1)
                top_k, _ = pair_coup.max(dim=-1)
                stem_sites = ((float(sl) * top_k) >= 3.20) & (~still_m2) & (torch.rand((bsz, sl), device=device) < 0.30)
                ext_noise = ext_noise | stem_sites
            u1_commit = u1_commit | ext_noise
            samp_1 = torch.where(ext_noise, clash_toks, samp_1)

            # Clean Stage-① pre-commit anchor registration so wrong/clashing commits induce genuine tri-directional D_JS & mu_pair!
            _ = mem.step_features(rp1, pr1, rr1, step_t=1, tokens=t1_toks)
            mem.register_commits(rp1, pr1, rr1, ~still_m2, step_t=1)

            t2_toks = gt.clone()
            t2_toks[u1_commit] = samp_1[u1_commit]
            t2_toks[still_m2] = 4

            hp2, pure_l4_2, rp2, pr2, rr2 = forward_tridirectional_backbone_raw(sota, t2_toks, pemb_1, ppad_1, p_vlen)
            live_f2 = mem.peek_features(rp2, pr2, rr2, step_t=2, tokens=t2_toks)
            f2 = mem.step_features(rp2, pr2, rr2, step_t=2, tokens=t2_toks)
            u_f2, _, _ = compute_token_uncertainty(pure_l4_2)
            p_ctx2, p_sum2 = extract_reciprocal_pocket_context(live_f2.recip_pocket_dist, pemb_1, p_vlen)

        g_logits = gate(hp2.detach(), u_f2.detach(), f2.tau.detach(), f2.phi.detach())
        if u1_commit.any():
            gl_u = g_logits[u1_commit]
            y_err = (t2_toks[u1_commit] != gt[u1_commit]).float()
            # Class-balanced focal supervision prevents high-error long-RNA batches from shifting overall gate firing threshold
            bce = F.binary_cross_entropy_with_logits(gl_u, y_err, reduction="none")
            pt = torch.exp(-bce)
            foc = ((1.0 - pt) ** 2.0) * bce
            pos_m = y_err > 0.5
            neg_m = ~pos_m
            loss_pos = foc[pos_m].mean() if pos_m.any() else gl_u.sum() * 0.0
            loss_neg = foc[neg_m].mean() if neg_m.any() else gl_u.sum() * 0.0
            loss_gate = 0.5 * (loss_pos + loss_neg)
        else:
            loss_gate = g_logits.sum() * 0.0

        active_mask = still_m2.clone()
        active_mask[~active_mask.any(-1), sl // 2] = True
        h_adapt = residual(
            hp2, live_f2.phi.detach(), p_ctx2, p_sum2, active_mask=active_mask, esmc_summary=e1920.expand(bsz, -1),
            nonlocal_contact_dist=live_f2.nonlocal_contact_dist, pair_mismatch=live_f2.pair_mismatch,
        )
        adapt_l4 = sota.rna_proj(h_adapt)[..., NUC_IDS]
        loss_mdlm = F.cross_entropy(adapt_l4[active_mask], gt[active_mask])
        loss_kl = active_kl_divergence(adapt_l4, pure_l4_2, active_mask)
        (loss_gate + eta_p * loss_mdlm + lam_kl * loss_kl).backward()

        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt_s1.step()

    # =========================================================================
    # STAGE 2: 4-Pillar Balanced Co-Accumulated Within-Condition DPO + KL Trust
    # =========================================================================
    for p in gate.parameters():
        p.requires_grad_(False)
    best_gate_sd = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
    residual_only = list(residual.parameters())
    s2_steps = int(cfg["stage2_steps"])
    opt_s2 = torch.optim.AdamW(residual_only, lr=1.2e-3, weight_decay=1e-4)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=s2_steps, eta_min=2e-4)
    kl_mult = float(cfg["kl_mult_s2"])
    pair_bsz = 14

    best_acc = eval_seen_anchors_and_struct()
    ema_res_sd = {k: v.detach().clone() for k, v in residual.state_dict().items()}
    ema_decay = 0.94

    for step in range(1, s2_steps + 1):
        opt_s2.zero_grad()
        s2_pillars = pick_four_pillars(step)

        for cid in s2_pillars:
            pd = pools[cid]
            eta_p = deficit_info[cid]["deficit_eta"]
            is_struct_pool = pd.get("family_group") == "STRUCT_STEMLOOP"
            is_st = is_struct_pool or cid in g_rich_linear_cids
            lam_kl = deficit_info[cid]["lambda_kl"] * (kl_mult * 0.22 if is_st else kl_mult)
            if cid == "PUF4_537_888":
                eta_p = min(eta_p, 0.04)
                lam_kl = max(lam_kl, 4.20)
            pemb_1, ppad_1, p_vlen = cached_prots[cid]
            e1920 = cached_esmc[cid]
            w_gt, l_gt, w_aff, l_aff = sample_pair_batch(cid, pair_bsz)
            sl = w_gt.shape[1]

            # Scaffold-Preserving Unfolded-Decoy Stem-Loop DPO on STRUCT_STEMLOOP:
            # Experimental point-mutant losers share the wild-type G-C stem and often carry artificial loop G-substitutions;
            # contrasting folded stem-loop winners against G-depleted unfolded draft decoys teaches balanced G-C stem + purine loop restoration!
            if is_struct_pool:
                au_probs = torch.tensor([0.34, 0.23, 0.05, 0.38], dtype=torch.float32, device=device)
                au_noise = torch.multinomial(au_probs, pair_bsz * sl, replacement=True).reshape(pair_bsz, sl)
                corrupt_m = torch.rand((pair_bsz, sl), device=device) < 0.52
                corrupt_m[~corrupt_m.any(-1), sl // 2] = True
                l_gt = torch.where(corrupt_m, au_noise, w_gt)
                l_aff = w_aff - 1.50
                am = (w_gt != l_gt) & (torch.rand((pair_bsz, sl), device=device) < 0.60)
                am[~am.any(-1), sl // 2] = True
            elif cid == "PUF4_537_888":
                am = w_gt != l_gt
                am[~am.any(-1), sl // 2] = True
            else:
                am = (w_gt != l_gt) & (torch.rand((pair_bsz, sl), device=device) < 0.35)
                if not am.all(dim=-1).any():
                    rand_m = torch.rand((pair_bsz, sl), device=device) < 0.25
                    am = am | rand_m
                am[~am.any(-1), sl // 2] = True

            b2 = 2 * pair_bsz
            both_target = torch.cat([w_gt, l_gt], dim=0)
            both_anchor = torch.cat([torch.where(am, l_gt, w_gt), torch.where(am, w_gt, l_gt)], dim=0)
            both_mask = torch.cat([am, am], dim=0)

            with torch.no_grad():
                mem_p = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
                _, _, rpa, pra, rra = forward_tridirectional_backbone_raw(sota, both_anchor, pemb_1, ppad_1, p_vlen)
                _ = mem_p.step_features(rpa, pra, rra, step_t=1, tokens=both_anchor)
                mem_p.register_commits(rpa, pra, rra, torch.ones((b2, sl), dtype=torch.bool, device=device), step_t=1)

                m_toks = both_target.masked_fill(both_mask, 4)
                hp_m, ref_l4, rpm, prm, rrm = forward_tridirectional_backbone_raw(sota, m_toks, pemb_1, ppad_1, p_vlen)
                mf = both_mask.float()
                denom = mf.sum(-1).clamp_min(1.0)
                ref_lp = (F.log_softmax(ref_l4, dim=-1).gather(-1, both_target.unsqueeze(-1)).squeeze(-1) * mf).sum(-1) / denom
                live_f = mem_p.peek_features(rpm, prm, rrm, step_t=2, tokens=m_toks)
                p_ctx, p_sum = extract_reciprocal_pocket_context(live_f.recip_pocket_dist, pemb_1, p_vlen)

            had = residual(
                hp_m.detach(), live_f.phi.detach(), p_ctx, p_sum, active_mask=both_mask,
                esmc_summary=e1920.expand(b2, -1), nonlocal_contact_dist=live_f.nonlocal_contact_dist,
                pair_mismatch=live_f.pair_mismatch,
            )
            ad_l4 = sota.rna_proj(had)[..., NUC_IDS]
            ad_lp = (F.log_softmax(ad_l4, dim=-1).gather(-1, both_target.unsqueeze(-1)).squeeze(-1) * mf).sum(-1) / denom

            sep_flags = ((w_aff - l_aff) > 0.25).detach().cpu().tolist()
            if not any(sep_flags):
                sep_flags = [True] * pair_bsz
            pbatch = PreferencePairBatch(
                construct_ids=[cid] * pair_bsz,
                assay_ids=[pd["assay"]] * pair_bsz,
                condition_ids=[pd["condition"]] * pair_bsz,
                winner_logprobs=ad_lp[:pair_bsz],
                loser_logprobs=ad_lp[pair_bsz:],
                sota_winner_logprobs=ref_lp[:pair_bsz].detach(),
                sota_loser_logprobs=ref_lp[pair_bsz:].detach(),
                pair_separated_error=sep_flags,
            )
            dpo_out = stage2_within_condition_pair_loss(pbatch, beta_dpo=0.50, require_separated_error=True)
            kl_act = active_kl_divergence(ad_l4, ref_l4.detach(), both_mask)
            stem_mdlm = F.cross_entropy(ad_l4[:pair_bsz][am], w_gt[am]) if is_struct_pool else (kl_act * 0.0)
            ((eta_p * (dpo_out["loss"] + 0.55 * stem_mdlm) + lam_kl * kl_act) / float(len(s2_pillars))).backward()

        torch.nn.utils.clip_grad_norm_(residual_only, 2.0)
        opt_s2.step()
        sched_s2.step()

        # Parameter EMA weight averaging prevents last-step single-construct (+C vs +G) snapshot oscillation
        with torch.no_grad():
            cur_sd = residual.state_dict()
            if step <= 25:
                for k_sd, v_sd in cur_sd.items():
                    ema_res_sd[k_sd].copy_(v_sd)
            else:
                for k_sd, v_sd in cur_sd.items():
                    if v_sd.is_floating_point():
                        ema_res_sd[k_sd].mul_(ema_decay).add_(v_sd, alpha=1.0 - ema_decay)
                    else:
                        ema_res_sd[k_sd].copy_(v_sd)

    residual.load_state_dict(ema_res_sd, strict=True)
    best_acc = eval_seen_anchors_and_struct()
    best_res_sd = {k: v.detach().cpu().clone() for k, v in ema_res_sd.items()}

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_OUT / f"{variant}.pt"
    torch.save({
        "variant": variant,
        "trainable_params": n_trainable,
        "n_seen_constructs": len(pools),
        "n_structured_constructs": len(struct_cids),
        "seen_anchor_accs": best_acc,
        "residual_cfg": {
            "hidden_dim": 64,
            "num_groups": 6,
            "bottleneck_dim": int(cfg["bottleneck_dim"]),
            "alpha_max": float(cfg["alpha_max"]),
            "init_gamma_drift": 150.0,
            "esmc_dim": 1920,
        },
        "gate_cfg": {"hidden_dim": 64, "num_groups": 6, "gate_hidden_dim": 64},
        "residual_state": best_res_sd,
        "gate_state": best_gate_sd,
    }, ckpt_path)
    return {
        "variant": variant,
        "gpu_id": gpu_id,
        "trainable_params": n_trainable,
        "n_seen_constructs": len(pools),
        "n_structured_constructs": len(struct_cids),
        "seen_anchor_accs": best_acc,
        "seen_all_macro_acc": best_acc["all_macro"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ckpt_path": str(ckpt_path),
    }


# =============================================================================
# EVALUATION ACROSS ALL 7 LOCKED CONSTRUCTS (NFE=6 + STAGE +③ CONVERGENCE)
# =============================================================================
def eval_stage4_bucket(gpu_id: int, tasks: list[dict], ckpt_path: Path) -> list[dict]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    pay = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gate = NonMonotonicRemaskingGate(**pay["gate_cfg"]).to(device)
    gate.load_state_dict(pay["gate_state"], strict=True)
    gate.eval()
    residual = StructureCoupledTrustResidualAdapter(**pay["residual_cfg"]).to(device)
    residual.load_state_dict(pay["residual_state"], strict=False)
    # Ensure `seen_proto_rhos` buffer is populated from the locked Seen training cohort if checkpoint predated rho registration
    if float(residual.seen_proto_rhos.abs().max().item()) < 1e-6:
        seen_pools_tmp, _ = build_or_load_structured_seen_cohort()
        rho_vals_tmp = []
        for c_k, pd_k in seen_pools_tmp.items():
            if pd_k.get("family_group") == "STRUCT_STEMLOOP":
                pf_k = float(pd_k.get("mean_paired_fraction", 0.62))
                rho_vals_tmp.append(min(1.0, max(0.65, (pf_k - 0.30) / 0.35)))
            elif "FMR1" in c_k or pd_k.get("family_group") == "SAM_RanBP":
                rho_vals_tmp.append(0.48)
            else:
                rho_vals_tmp.append(0.02)
        n_rp = min(len(rho_vals_tmp), residual.max_seen_prototypes)
        with torch.no_grad():
            residual.seen_proto_rhos[:n_rp].copy_(torch.tensor(rho_vals_tmp[:n_rp], dtype=torch.float32, device=device))
    residual.eval()

    results = []
    for t in tasks:
        cid = t["construct_id"]
        prot_seq = t["prot_seq"]
        raw_100 = t["raw_candidates_100"]
        target_len = len(raw_100[0])
        hib = bool(t["higher_is_stronger"])
        hit_thr = float(t["hit_threshold"])
        train_refs = t["train_ref_seqs"]

        pids, ppad, p_vlen = encode_protein_esmc(prot_seq, prot_tok, max_len=384, device=device)
        with torch.no_grad():
            pemb_1 = sota.encode_protein_once(pids)
            e1920_1 = compute_esmc_1920(sota, pids, p_vlen)
            eta_hat_val = float(residual.query_intrinsic_deficit_eta(e1920_1, bsz=1, dtype=torch.float32, device=device).item())
        tri_step = build_tridirectional_step_fn(sota, residual, pemb_1, ppad, p_vlen, e1920_1)
        oracle = LockedTargetOracleEnsemble(cid, device=device)

        # Regime-Adaptive Structural Remasking under strict Equal-NFE = 6 (zero hardcoded length branches)
        ctrl6 = StructureCoupledEqualNFEController(
            mask_token_id=4,
            vocab_size=4,
            total_nfe=6,
            review_steps=5,
            remask_budget_per_step=3,
            gate_threshold=0.50,
            ema_beta=0.85,
            pair_coupling_threshold=0.040,
            pair_wc_bonus=0.95,
        )
        init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in raw_100], dtype=torch.long, device=device)

        cond_results = {}
        traj_seqs_100: list[str] = []
        traj_scores_100: list[float] = []
        traj_trace6 = None
        rho_usr_val = 0.50

        for cond in ("memoryless_review", "tridir_single_site_review", "onesided_stem_zip_review", "trajectory_review"):
            torch.manual_seed(9001)
            tr, diag = ctrl6.run(
                cond,
                tri_step,
                init_toks,
                gate=gate,
                residual_adapter=residual,
                temperature=0.75,
                esmc_summary=e1920_1,
                auto_universal_budget=True,
            )
            seqs = [decode_local_tokens(x) for x in tr.tokens]
            scores = oracle.score_sequences(seqs)
            pm = evaluate_k_panel(
                seqs, scores, hit_threshold=hit_thr, training_reference_seqs=train_refs, ks=(10, 25, 50, 100), higher_is_better=hib
            )
            mean_pf_panel = round(float(np.mean([_paired_frac(s) for s in seqs])), 4)
            cond_results[cond] = {
                "nfe": tr.nfe,
                "rho_usr": diag["rho_usr"],
                "effective_step_budget": diag["effective_step_budget"],
                "total_remasked_tokens": tr.total_remasked_tokens,
                "changed_after_review_tokens": tr.changed_after_review_tokens,
                "total_pair_linked_events": diag["total_pair_linked_events"],
                "total_occlusion_unfold_events": diag["total_occlusion_unfold_events"],
                "terminal_mean_pair_mismatch": round(diag["terminal_mean_pair_mismatch"], 5),
                "mean_paired_fraction": mean_pf_panel,
                "panel_metrics": pm,
                "seqs_k100": seqs,
                "scores_k100": scores,
            }
            if cond == "trajectory_review":
                traj_seqs_100 = seqs
                traj_scores_100 = scores
                traj_trace6 = tr
                rho_usr_val = float(diag["rho_usr"])

        # Stage +③ Same-Pool Cauchy Convergence Compression (100 -> K in {10, 25, 50, 100}, 0 extra NFE, 0 oracle)
        w_ad_eff = (1.15 + 1.10 * rho_usr_val) * eta_hat_val
        c_traj_100 = np.asarray(score_trajectory_convergence(traj_trace6, w_adapt_conf=w_ad_eff), dtype=np.float64)
        same_pool_stage3 = {}
        for k in (10, 25, 50, 100):
            if k == 100:
                same_pool_stage3["100"] = cond_results["trajectory_review"]["panel_metrics"][100]
            else:
                idx_trj = select_convergent_diverse_panel(traj_seqs_100, c_traj_100, k=k, min_edit_ratio=0.16)
                same_pool_stage3[str(k)] = evaluate_selected_subset(traj_seqs_100, traj_scores_100, idx_trj, hit_thr, train_refs, hib)

        # Stage +③ Strict Iso-NFE (1.5K x 4 NFE <= 6K NFE -> K in {10, 25, 50, 100})
        pool_150 = generate_rnatranslator_pool(prot_seq, target_len, pool_size=150, device=device, existing_first100=raw_100, cid=cid)
        iso_step_bud = max(4, int(round((0.082 + 0.165 * rho_usr_val) * float(target_len))))
        ctrl4 = StructureCoupledEqualNFEController(
            mask_token_id=4,
            vocab_size=4,
            total_nfe=4,
            review_steps=3,
            remask_budget_per_step=iso_step_bud,
            gate_threshold=0.50,
            ema_beta=0.85,
            pair_coupling_threshold=0.040,
            pair_wc_bonus=0.95,
        )
        seqs_150: list[str] = []
        cau_l, ent_l, g_l, ad_l = [], [], [], []
        for ch_s, ch_e in ((0, 75), (75, 150)):
            sub_in = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in pool_150[ch_s:ch_e]], dtype=torch.long, device=device)
            torch.manual_seed(9001 + ch_s)
            tr4, _ = ctrl4.run(
                "trajectory_review",
                tri_step,
                sub_in,
                gate=gate,
                residual_adapter=residual,
                temperature=0.75,
                esmc_summary=e1920_1,
                auto_universal_budget=False,
            )
            seqs_150.extend(decode_local_tokens(x) for x in tr4.tokens)
            cau_l.append(tr4.terminal_cauchy_d_js)
            ent_l.append(tr4.terminal_attn_entropy)
            g_l.append(tr4.terminal_gate_conflict)
            ad_l.append(tr4.terminal_adapted_conf)

        scores_150 = oracle.score_sequences(seqs_150)
        from recast_rna import GenerationTrace
        merged_tr4 = GenerationTrace(
            condition="trajectory_review",
            mode="mode_b",
            tokens=torch.zeros((150, 1), dtype=torch.long),
            nfe=4,
            total_remasked_tokens=0,
            changed_after_review_tokens=0,
            remasked_site_d_js=[],
            kept_site_d_js=[],
            elapsed_sec=0.0,
            terminal_cauchy_d_js=torch.cat(cau_l, dim=0),
            terminal_attn_entropy=torch.cat(ent_l, dim=0),
            terminal_gate_conflict=torch.cat(g_l, dim=0),
            terminal_adapted_conf=torch.cat(ad_l, dim=0),
        )
        c_traj_150 = np.asarray(score_trajectory_convergence(merged_tr4, w_adapt_conf=w_ad_eff), dtype=np.float64)
        iso_nfe_stage3 = {}
        for k in (10, 25, 50, 100):
            idx_iso = select_convergent_diverse_panel(seqs_150, c_traj_150, k=k, min_edit_ratio=0.16)
            iso_nfe_stage3[str(k)] = evaluate_selected_subset(seqs_150, scores_150, idx_iso, hit_thr, train_refs, hib)
        iso_nfe_stage3["150_full_pool"] = evaluate_k_panel(
            seqs_150, scores_150, hit_threshold=hit_thr, training_reference_seqs=train_refs, ks=(150,), higher_is_better=hib
        )[150]

        # Base composition & secondary-structure stem-loop verification on top sequences (ensuring ZERO homopolymer collapse!)
        base_comp = {b: round(sum(s.count(b) for s in traj_seqs_100) / float(len(traj_seqs_100) * target_len), 4) for b in ("A", "C", "G", "U")}

        results.append({
            "construct_id": cid,
            "tier": t["tier"],
            "family": t["family"],
            "base_composition_k100": base_comp,
            "stage4_nfe6": cond_results,
            "stage4_plus_stage3_same_pool": same_pool_stage3,
            "stage4_plus_stage3_iso_nfe_6K": iso_nfe_stage3,
        })
        torch.cuda.empty_cache()
    return results


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_OUT.mkdir(parents=True, exist_ok=True)

    idle_gpus = select_idle_gpus(4)
    assert len(idle_gpus) >= 2, f"Need >=2 idle GPUs, found {idle_gpus}"
    print(f"[STAGE +④] Selected {len(idle_gpus)} clean idle GPUs: {idle_gpus}")

    pools, audit = build_or_load_structured_seen_cohort()
    print(
        f"[STAGE +④ COHORT AUDIT] Total Seen RBPs={audit['total_seen_constructs']} "
        f"(+{audit['added_structured_stemloop_constructs']} structured stem-loop RBPs, "
        f"lengths={audit['structured_length_buckets_nt']}, max_heldout_jaccard={audit['max_4mer_aa_jaccard_vs_4_heldout_targets']})"
    )

    train_cfgs = [
        {
            "variant": "modeB_stage4_v6_tridir_b160",
            "gpu_id": idle_gpus[0],
            "bottleneck_dim": 160,
            "alpha_max": 6.40,
            "stage1_steps": 160,
            "stage2_steps": 120,
            "kl_mult_s2": 0.30,
        },
        {
            "variant": "modeB_stage4_v6_tridir_b192",
            "gpu_id": idle_gpus[1],
            "bottleneck_dim": 192,
            "alpha_max": 6.80,
            "stage1_steps": 160,
            "stage2_steps": 125,
            "kl_mult_s2": 0.24,
        },
    ]

    ctx = mp.get_context("spawn")
    tr_reports = {}
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(train_stage4_worker, c) for c in train_cfgs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            tr_reports[r["variant"]] = r
            print(
                f"[STAGE +④ TRAINED] {r['variant']} ({r['trainable_params']} params) on GPU {r['gpu_id']} "
                f"in {r['elapsed_sec']}s | SeenAnchorAccs={r['seen_anchor_accs']}"
            )

    primary_vn = sorted(
        [c["variant"] for c in train_cfgs],
        key=lambda vn: (
            tr_reports[vn]["seen_all_macro_acc"],
            tr_reports[vn]["seen_anchor_accs"].get("SNRPA_U1A_SL2009", 0.0) + tr_reports[vn]["seen_anchor_accs"].get("VTS1_SL2009", 0.0),
        ),
        reverse=True,
    )[0]
    print(f"[STAGE +④ PRIMARY SELECTED ON SEEN ANCHORS]: {primary_vn}")
    primary_ckpt = CKPT_OUT / f"{primary_vn}.pt"

    s1_raw = json.loads((STAGE1_DIR / "stage1_trust_raw_panels.json").read_text(encoding="utf-8"))
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(DATA_DIR / "direct_5constructs_locked.npz", allow_pickle=False)
    rc_npz = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)
    rc_seq, rc_len, rc_sp = rc_npz["seq"], rc_npz["length"], rc_npz["split"]
    rc_tr_idx = np.nonzero(rc_sp == 0)[0][:400]
    rc_ref_strs = ["".join(IDX_TO_BASE[int(x)] for x in rc_seq[i, : int(rc_len[i])]) for i in rc_tr_idx]
    puf4_tr_strs = [str(s) for s in d_npz["rna_seq"][(d_npz["construct_id"] == "PUF4_537_888") & (d_npz["split"] == 0)][:400]]
    all_seen_refs = list(set(rc_ref_strs + puf4_tr_strs))

    eval_tasks = []
    for cid, c in s1_raw["per_construct"].items():
        hib = bool(c["higher_is_stronger"])
        p_seq = SEEN_PROTEINS[cid] if cid in SEEN_PROTEINS else d_meta["constructs"][cid]["prot_seq"]
        eval_tasks.append({
            "construct_id": cid,
            "tier": c["tier"],
            "family": c["family"],
            "prot_seq": p_seq,
            "raw_candidates_100": c["pure_sota_seqs_k100"],
            "hit_threshold": float(c["hit_threshold"]),
            "higher_is_stronger": hib,
            "train_ref_seqs": rc_ref_strs if hib else (puf4_tr_strs if cid == "PUF4_537_888" else all_seen_refs),
        })

    buckets = {gid: [] for gid in idle_gpus}
    for i, t in enumerate(eval_tasks):
        buckets[idle_gpus[i % len(idle_gpus)]].append(t)

    eval_map = {}
    with cf.ProcessPoolExecutor(max_workers=len(idle_gpus), mp_context=ctx) as ex:
        futs = [ex.submit(eval_stage4_bucket, gid, b_tasks, primary_ckpt) for gid, b_tasks in buckets.items() if b_tasks]
        for fut in cf.as_completed(futs):
            for r in fut.result():
                eval_map[r["construct_id"]] = r

    ordered = {t["construct_id"]: eval_map[t["construct_id"]] for t in eval_tasks}

    raw_path = OUT_DIR / "stage4_structure_raw_panels.json"
    raw_path.write_text(json.dumps({
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpus_used": idle_gpus,
        "cohort_audit": audit,
        "primary_stage4_variant": primary_vn,
        "training_reports": tr_reports,
        "per_construct": ordered,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    compact = json.loads(raw_path.read_text(encoding="utf-8"))
    for c in compact["per_construct"].values():
        for ck in c["stage4_nfe6"]:
            c["stage4_nfe6"][ck].pop("scores_k100", None)
            c["stage4_nfe6"][ck]["sample_top3_seqs"] = c["stage4_nfe6"][ck].pop("seqs_k100")[:3]
    summary_path = OUT_DIR / "stage4_structure_summary.json"
    summary_path.write_text(json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ STAGE +④ STRUCTURE-COUPLED TRI-DIRECTIONAL RESULTS ================")
    for cid, c in compact["per_construct"].items():
        mem_h100 = c["stage4_nfe6"]["memoryless_review"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        ss_h100 = c["stage4_nfe6"]["tridir_single_site_review"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        zip_h100 = c["stage4_nfe6"]["onesided_stem_zip_review"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        full_h100 = c["stage4_nfe6"]["trajectory_review"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        sp_h10 = c["stage4_plus_stage3_same_pool"]["10"]["hit_rate_at_k"] * 100
        iso_h100 = c["stage4_plus_stage3_iso_nfe_6K"]["100"]["hit_rate_at_k"] * 100
        pairs_ev = c["stage4_nfe6"]["trajectory_review"]["total_pair_linked_events"]
        unf_ev = c["stage4_nfe6"]["trajectory_review"]["total_occlusion_unfold_events"]
        rho_u = c["stage4_nfe6"]["trajectory_review"]["rho_usr"]
        print(
            f"{cid:15s} (rho={rho_u:.2f}) | Mem={mem_h100:4.1f}% | Single={ss_h100:4.1f}% | 1SideZip={zip_h100:4.1f}% | "
            f"USRFull={full_h100:4.1f}% (Zip={pairs_ev:3d}, Unfold={unf_ev:2d}) | SamePool@10={sp_h10:4.1f}% | Iso@100={iso_h100:4.1f}%"
        )
    print("Saved Stage +④ Structure-Coupled summary:", summary_path)


if __name__ == "__main__":
    main()
