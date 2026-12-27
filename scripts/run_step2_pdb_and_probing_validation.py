#!/usr/bin/env python3
"""
Step 2C: Real Experimental PDB 3D Protein-RNA Complex Interface (N >= 30) &
Stanford DasLab RMDB DMS/SHAPE Chemical Probing Mechanistic Validation.

Strictly non-viral cellular datasets only. Evaluates:
  - Test 1: Tri-directional reciprocal cross-attention (A_{R->P}, A_{P->R}) vs exact 3D heavy-atom
            protein-RNA contacts (<= 4.5 A) across N >= 30 curated RCSB PDB complexes.
  - Test 2: Intramolecular RNA A_{R->R} coupling kappa(i,j) vs true 3D non-local RNA contacts,
            plus perturbation-induced attention JS drift (D_JS) on contact vs non-contact sites.
  - Test 3: RMDB experimental DMS/SHAPE 1D unpairedness concordance (including human RBP target CSDE1)
            and 2D Mutate-and-Map (M2) mutation-induced D_JS vs |Delta R_exp(i | m)|.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import math
import os
import shutil
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
import torch

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATA_DIR = ROOT / "datasets" / "pdb_probing_v2"
PDB_DIR = DATA_DIR / "pdb_cifs"
RMDB_DIR = DATA_DIR / "rmdb_rdat"
OUT_DIR = ROOT / "results" / "trackA_step2_multibase_pdb"
for d in (PDB_DIR, RMDB_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

VIRAL_PAT = re.compile(
    r"(HIV|SARS|CORONA|\bCOV\b|COV2|COVSL|HCV|HEPATITIS|EBOLA|INFLUENZA|\bFLU\b|ZIKA|DENGUE|"
    r"ROTAVIRUS|POLIO|VSV|LENTI|RETROVIR|VIRUS|VIRAL|PHAGE|\bNS3\b|\bNS5\b|\bNSP\d+|MERS|NL63|\bTAT\b|\bREV\b)",
    re.I,
)

# Curated non-viral cellular RBP-RNA co-crystal / NMR candidates across diverse RBD families
CANDIDATE_PDBS = [
    "1URN", "4ED5", "2MGZ", "6GBM", "2ERR", "4CIO", "4N0T", "1CVJ", "5MPG", "3K49",
    "1M8Y", "3Q0P", "1EC6", "2PY9", "3VKE", "4C4W", "3TS0", "5ANR", "2ESE", "1RGO",
    "5EL3", "1YVP", "4ERD", "2Y9H", "1DI2", "3MOJ", "4PMI", "5DET", "5WWE", "6FZ0",
    "6HTU", "6Q57", "7JNH", "2XNR", "3BSX", "4JVH", "5UDZ", "6Y0G", "4F02", "5B63",
    "6R7G", "5Z9X", "3RW6", "4KZD", "5IM0", "6D12", "3SXL", "4PKD", "1M8V", "1B7F",
    "1G2E", "1KNZ", "1FJE", "1JID", "1P6V", "1SDS", "1WPU", "2C4Q", "2G4B", "2IHX",
    "2J0S", "2KH9", "2KM8", "2LC8", "2LEB", "2N2O", "2RRA", "3ADI", "3B0U", "3D2V",
    "3HHN", "3IAB", "3N1I", "3NNC", "3PF4", "3R2C", "3S19", "3V6Y", "4BS2", "4F1N",
    "4J1G", "4K31", "4L8R", "4M4O", "4QOZ", "4W5N", "5AOR", "5D8H", "5E54", "5EV4",
    "5F9I", "5G5S", "5K77", "5N52", "5O2R", "5UZZ", "6E8S", "6G90", "6H0R", "6M0U",
    "6QZP", "6R5K", "6S0X", "6W9C", "1M8X", "1AUD", "1HQ1", "1KQ2", "1UVI", "2A8V",
]

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C",
}
RNA_RES_TO_1 = {
    "A": "A", "C": "C", "G": "G", "U": "U",
    "ADE": "A", "CYT": "C", "GUA": "G", "URA": "U",
    "PSU": "U", "5MU": "U", "H2U": "U", "OMU": "U", "4SU": "U",
    "5MC": "C", "OMC": "C", "CBV": "C",
    "2MG": "G", "7MG": "G", "OMG": "G", "1MG": "G", "M2G": "G", "GDP": "G", "GTP": "G",
    "1MA": "A", "A2M": "A", "M6A": "A", "ADP": "A", "ATP": "A",
}
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "U": 3}
TRANSVERSION = {0: 1, 1: 0, 2: 3, 3: 2}


def exact_auroc(y_bin: np.ndarray, scores: np.ndarray) -> Optional[float]:
    pos = y_bin == 1
    n_pos = int(pos.sum())
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(scores, dtype=np.float64)
    sorted_s = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def http_get(url: str, timeout: int = 12) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_pdb_complex(cif_gz: Path, pdb_id: str) -> Optional[dict]:
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.PDB.MMCIFParser import MMCIFParser

    try:
        with gzip.open(cif_gz, "rt", encoding="utf-8", errors="ignore") as f:
            mm = MMCIF2Dict(f)
        title = " ".join(mm.get("_struct.title", [])) if isinstance(mm.get("_struct.title"), list) else str(mm.get("_struct.title", ""))
        kw = " ".join(mm.get("_struct_keywords.text", [])) if isinstance(mm.get("_struct_keywords.text"), list) else str(mm.get("_struct_keywords.text", ""))
        pk = " ".join(mm.get("_struct_keywords.pdbx_keywords", [])) if isinstance(mm.get("_struct_keywords.pdbx_keywords"), list) else str(mm.get("_struct_keywords.pdbx_keywords", ""))
        ent_desc = " ".join(mm.get("_entity.pdbx_description", [])) if isinstance(mm.get("_entity.pdbx_description"), list) else str(mm.get("_entity.pdbx_description", ""))
        full_meta = f"{title} {kw} {pk} {ent_desc}"
        if VIRAL_PAT.search(full_meta):
            return None

        parser = MMCIFParser(QUIET=True)
        with gzip.open(cif_gz, "rt", encoding="utf-8", errors="ignore") as f:
            struct = parser.get_structure(pdb_id, f)
    except Exception:
        return None

    model = next(struct.get_models(), None)
    if model is None:
        return None

    prot_chains = []
    rna_chains = []
    for ch in model:
        p_res, p_aa = [], []
        r_res, r_nt = [], []
        for res in ch:
            rn = res.get_resname().strip().upper()
            atoms = [a.get_coord() for a in res.get_atoms() if a.element != "H"]
            if not atoms:
                continue
            if rn in AA3_TO_1:
                p_res.append(np.asarray(atoms, dtype=np.float32))
                p_aa.append(AA3_TO_1[rn])
            elif rn in RNA_RES_TO_1:
                r_res.append(np.asarray(atoms, dtype=np.float32))
                r_nt.append(RNA_RES_TO_1[rn])
        if 40 <= len(p_aa) <= 900 and len(p_aa) >= len(r_nt):
            prot_chains.append((ch.id, "".join(p_aa), p_res))
        elif 10 <= len(r_nt) <= 120:
            rna_chains.append((ch.id, "".join(r_nt), r_res))

    if not prot_chains or not rna_chains:
        return None

    # Select chain pair with maximum RNA-protein heavy-atom contacts (<= 4.5 A)
    best_pair = None
    best_n_contacts = 0
    for pid, paa, pres in prot_chains[:4]:
        p_all = np.concatenate(pres, axis=0)
        p_owner = np.concatenate([np.full(len(arr), ri, dtype=np.int32) for ri, arr in enumerate(pres)])
        for rid, rnt, rres in rna_chains[:4]:
            r_all = np.concatenate(rres, axis=0)
            r_owner = np.concatenate([np.full(len(arr), ri, dtype=np.int32) for ri, arr in enumerate(rres)])
            # Fast bounding-box pre-check
            if np.any(r_all.max(axis=0) + 4.6 < p_all.min(axis=0)) or np.any(p_all.max(axis=0) + 4.6 < r_all.min(axis=0)):
                continue
            L_R, L_P = len(rnt), len(paa)
            d_inter = np.full((L_R, L_P), 99.0, dtype=np.float32)
            # Chunk RNA atoms for low RAM
            for s0 in range(0, len(r_all), 128):
                ra = r_all[s0 : s0 + 128]
                ro = r_owner[s0 : s0 + 128]
                diff = ra[:, None, :] - p_all[None, :, :]
                d2 = np.sum(diff * diff, axis=-1)
                hits = np.argwhere(d2 <= 100.0)  # <= 10 A
                for hi, hj in hits:
                    ri_m, pi_m = int(ro[hi]), int(p_owner[hj])
                    dist = math.sqrt(float(d2[hi, hj]))
                    if dist < d_inter[ri_m, pi_m]:
                        d_inter[ri_m, pi_m] = dist

            contact_mat = d_inter <= 4.5
            r_hits = int(contact_mat.any(axis=1).sum())
            p_hits = int(contact_mat.any(axis=0).sum())
            total_pairs = int(contact_mat.sum())
            if r_hits >= 3 and (L_R - r_hits) >= 2 and p_hits >= 3 and (L_P - p_hits) >= 5 and total_pairs > best_n_contacts:
                best_n_contacts = total_pairs
                # Also compute intramolecular RNA heavy-atom distance matrix (min atom-atom dist)
                d_intra = np.full((L_R, L_R), 99.0, dtype=np.float32)
                for i in range(L_R):
                    ai = rres[i]
                    for j in range(i + 1, L_R):
                        aj = rres[j]
                        diff = ai[:, None, :] - aj[None, :, :]
                        dm = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
                        d_intra[i, j] = d_intra[j, i] = dm
                best_pair = {
                    "pdb_id": pdb_id,
                    "title": title[:140],
                    "prot_chain": pid,
                    "rna_chain": rid,
                    "prot_seq": paa,
                    "rna_seq": rnt,
                    "d_inter": d_inter,
                    "d_intra": d_intra,
                    "n_rna_contacts": r_hits,
                    "n_prot_contacts": p_hits,
                    "n_pair_contacts": total_pairs,
                }
    return best_pair


def parse_rdat(path: Path) -> Optional[dict]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    seq = ""
    struct = ""
    offset = 0
    seqpos: List[int] = []
    annotations: Dict[int, str] = {}
    reactivities: Dict[int, List[float]] = {}
    for ln in lines:
        s_ln = ln.strip()
        if not s_ln:
            continue
        parts = re.split(r"\s+", s_ln, maxsplit=1)
        if len(parts) < 2:
            continue
        tag, payload = parts[0], parts[1].strip()
        if tag == "SEQUENCE":
            seq = re.sub(r"\s+", "", payload).upper().replace("T", "U")
        elif tag == "STRUCTURE":
            struct = re.sub(r"\s+", "", payload)
        elif tag == "OFFSET":
            try:
                offset = int(round(float(payload.split()[0])))
            except Exception:
                offset = 0
        elif tag == "SEQPOS":
            seqpos = [int(m.group(1)) for tok in payload.split() if (m := re.search(r"(-?\d+)$", tok))]
        else:
            m_ad = re.fullmatch(r"(?:ANNOTATION_DATA|DATA_ANNOTATION):(\d+)", tag)
            if m_ad:
                annotations[int(m_ad.group(1))] = payload
                continue
            m_re = re.fullmatch(r"(?:REACTIVITY|DATA):(\d+)", tag)
            if m_re:
                vals = []
                for x in payload.split():
                    try:
                        v = float(x)
                        vals.append(v if (math.isfinite(v) and v > -100.0) else float("nan"))
                    except Exception:
                        vals.append(float("nan"))
                reactivities[int(m_re.group(1))] = vals

    if not seq or not (15 <= len(seq) <= 320) or not set(seq) <= {"A", "C", "G", "U"} or not reactivities:
        return None
    if not seqpos:
        seqpos = list(range(1 + offset, len(seq) + 1 + offset))

    # Map sequence indices (0-based into seq) corresponding to seqpos
    wc_comp = {"A": "U", "U": "A", "G": "C", "C": "G"}
    pos_to_idx = [p - offset - 1 for p in seqpos]
    wt_idx = None
    muts: List[Tuple[int, str, int, List[float]]] = []  # (row_idx, label, 0-based mut_pos, values)
    for ri, vals in sorted(reactivities.items()):
        ann = annotations.get(ri, "")
        if "badquality" in ann.lower():
            continue
        m_mut = re.search(r"mutation:([^\s;]+)", ann)
        if not m_mut or m_mut.group(1).strip().upper() in ("WT", "NONE", ""):
            if wt_idx is None:
                wt_idx = ri
            continue
        ms = m_mut.group(1).strip().upper()
        # Support both explicit single-point substitutions (A12U) and DasLab M2seq complement notation (A12X)
        m_single = re.fullmatch(r"([ACGTU])(\d+)([ACGTUX])", ms)
        if m_single:
            orig_b = m_single.group(1).replace("T", "U")
            p_raw = int(m_single.group(2))
            new_tok = m_single.group(3).replace("T", "U")
            new_b = wc_comp[orig_b] if new_tok == "X" else new_tok
            p0 = p_raw - offset - 1
            if 0 <= p0 < len(seq) and seq[p0] == orig_b and new_b != orig_b:
                muts.append((ri, f"{orig_b}{p_raw}{new_b}", p0, vals))

    if wt_idx is None:
        # Fallback to first row if no explicit WT tag exists
        wt_idx = sorted(reactivities.keys())[0]

    wt_vec = np.full(len(seq), np.nan, dtype=np.float64)
    for p0, v in zip(pos_to_idx, reactivities[wt_idx]):
        if 0 <= p0 < len(seq):
            wt_vec[p0] = v
    if int(np.isfinite(wt_vec).sum()) < 12:
        return None

    return {
        "name": path.stem,
        "seq": seq,
        "struct": struct if (len(struct) == len(seq) and "(" in struct) else "",
        "offset": offset,
        "pos_to_idx": pos_to_idx,
        "wt_react": wt_vec,
        "single_muts": muts,
    }


def js_div_rows(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, 0.0, None)
    q = np.clip(q, 0.0, None)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), eps)
    q = q / np.maximum(q.sum(axis=-1, keepdims=True), eps)
    m = 0.5 * (p + q)
    kl_pm = np.sum(np.where(p > eps, p * np.log((p + eps) / (m + eps)), 0.0), axis=-1)
    kl_qm = np.sum(np.where(q > eps, q * np.log((q + eps) / (m + eps)), 0.0), axis=-1)
    return 0.5 * (kl_pm + kl_qm)


def main() -> None:
    t0 = time.perf_counter()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=== Step 2C: PDB 3D Interface (N>=30) & RMDB DMS/SHAPE Mechanistic Validation ===", flush=True)

    # ------------------------------------------------------------------
    # 1. Fetch & Parse Non-Viral Cellular RCSB PDB Complexes
    # ------------------------------------------------------------------
    complexes: List[dict] = []
    seen_seqs = set()
    for pid in CANDIDATE_PDBS:
        if len(complexes) >= 42:
            break
        cif_p = PDB_DIR / f"{pid}.cif.gz"
        if not cif_p.exists():
            try:
                blob = http_get(f"https://files.rcsb.org/download/{pid}.cif.gz", timeout=12)
                if len(blob) < 500:
                    continue
                cif_p.write_bytes(blob)
            except Exception:
                continue
        parsed = parse_pdb_complex(cif_p, pid)
        if parsed is None:
            cif_p.unlink(missing_ok=True)
            continue
        sig_key = (parsed["prot_seq"][:60], parsed["rna_seq"][:20])
        if sig_key in seen_seqs:
            continue
        seen_seqs.add(sig_key)
        complexes.append(parsed)
    print(f"[1/4 PDB] Parsed {len(complexes)} valid non-viral cellular protein-RNA complexes", flush=True)
    assert len(complexes) >= 30, f"Expected >= 30 valid PDB complexes, got {len(complexes)}"

    # ------------------------------------------------------------------
    # 2. Fetch & Parse Non-Viral DasLab RMDB DMS/SHAPE (.rdat) Files
    # ------------------------------------------------------------------
    rel = json.loads(http_get("https://api.github.com/repos/DasLab/rmdb.github.io/releases/tags/data-rna-structures", timeout=15).decode("utf-8"))
    assets = rel.get("assets", [])
    priority_names = [
        "CSDE1_DMS_0000.rdat", "CSDE1_DMS_0001.rdat",
        "5SRRNA_1M7_0001.rdat", "5SRRNA_DMS_0001.rdat", "5SRRNA_SHP_0001.rdat",
        "16SFWJ_1M7_0001.rdat", "16SFWJ_DMS_0001.rdat",
        "TRP4P6_SHP_0002.rdat", "5SSC__1M7_0001.rdat",
        "5SRRNA_1M7_0002.rdat", "5SRRNA_1M7_0003.rdat", "5SRRNA_SHP_0002.rdat",
        "5SRRNA_DMS_0005.rdat", "5SRRNA_DMS_0006.rdat",
    ]
    asset_map = {a["name"]: a["browser_download_url"] for a in assets if not VIRAL_PAT.search(a["name"])}
    ordered_names = [n for n in priority_names if n in asset_map]
    # Add up to 10 more clean DMS/1M7/SHP files for diversity
    for name in sorted(asset_map.keys()):
        if name not in ordered_names and name.endswith(".rdat") and any(t in name for t in ("_DMS_", "_1M7_", "_SHP_")):
            ordered_names.append(name)
        if len(ordered_names) >= 28:
            break

    rdat_records: List[dict] = []
    for name in ordered_names:
        if len(rdat_records) >= 18:
            break
        rp = RMDB_DIR / name
        if not rp.exists():
            try:
                blob = http_get(asset_map[name], timeout=15)
                if len(blob) > 5_000_000:
                    continue
                rp.write_bytes(blob)
            except Exception:
                continue
        rec = parse_rdat(rp)
        if rec is None:
            rp.unlink(missing_ok=True)
            continue
        rdat_records.append(rec)
    print(f"[2/4 RMDB] Parsed {len(rdat_records)} valid non-viral DMS/SHAPE .rdat datasets ({sum(1 for r in rdat_records if r['single_muts'])} with M2 single mutants)", flush=True)

    # ------------------------------------------------------------------
    # 3. Load Frozen ProRB-Pretrain & Run PDB 3D Validation (Tests 1 & 2)
    # ------------------------------------------------------------------
    import RNA as ViennaRNA  # type: ignore
    from recast_rna.backbone_loader import build_prorb_backbone, encode_protein_esmc, forward_tridirectional_raw, local_tokens_to_rnafm_512
    from recast_rna.multibase_generators import ensure_portable_prorb_symlinks
    from recast_rna.trajectory_memory import normalized_distribution

    ViennaRNA.cvar.temperature = 25.0
    ensure_portable_prorb_symlinks(ROOT)
    sota, prot_tok = build_prorb_backbone(ROOT / "external", device)

    pdb_rows = []
    with torch.no_grad():
        for cx in complexes:
            pid = cx["pdb_id"]
            paa, rnt = cx["prot_seq"], cx["rna_seq"]
            d_inter, d_intra = cx["d_inter"], cx["d_intra"]
            L_R, L_P = len(rnt), len(paa)

            max_p = max(384, min(1024, L_P + 4))
            pids, ppad, p_vlen = encode_protein_esmc(paa, prot_tok, max_len=max_p, device=device)
            pemb_1 = sota.encode_protein_once(pids)
            toks_wt = torch.tensor([[BASE_TO_IDX[c] for c in rnt]], dtype=torch.long, device=device)
            _, _, attn_rp, attn_pr, attn_rr = forward_tridirectional_raw(sota, toks_wt, pemb_1, ppad, p_vlen, chunk_b=1)

            # Handle any length mismatch if ESMC truncated beyond max_p (shouldn't happen for L_P <= 900)
            lp_eff = min(L_P, attn_rp.shape[-1])
            d_inter_eff = d_inter[:, :lp_eff]
            a_rp = attn_rp[0, :, :, :lp_eff].mean(dim=0).cpu().numpy()  # [L_R, L_P]
            a_pr = attn_pr[0, :, :lp_eff, :].mean(dim=0).cpu().numpy()  # [L_P, L_R]
            a_rp_n = a_rp / np.maximum(a_rp.sum(axis=-1, keepdims=True), 1e-12)
            a_pr_col = a_pr.T  # [L_R, L_P]
            a_pr_n = a_pr_col / np.maximum(a_pr_col.sum(axis=-1, keepdims=True), 1e-12)
            a_recip = 0.5 * (a_rp_n + a_pr_n)  # [L_R, L_P]
            # Symmetric raw mean for residue/nucleotide peak saliency
            a_recip_raw = 0.5 * (a_rp + a_pr.T)

            y_rna_bin = (d_inter_eff.min(axis=1) <= 4.5).astype(np.int32)
            y_prot_bin = (d_inter_eff.min(axis=0) <= 4.5).astype(np.int32)
            y_pair_bin = (d_inter_eff <= 4.5).astype(np.int32).ravel()

            s_rna = a_recip_raw.max(axis=1)
            s_rna_top5 = np.sort(a_recip_raw, axis=1)[:, -min(5, lp_eff):].mean(axis=1)
            s_prot = a_recip_raw.max(axis=0)
            center_r = -np.abs(np.arange(L_R) - 0.5 * (L_R - 1))

            rna_auc = exact_auroc(y_rna_bin, s_rna)
            rna_top5_auc = exact_auroc(y_rna_bin, s_rna_top5)
            rna_cent_auc = exact_auroc(y_rna_bin, center_r)
            rna_rho = float(spearmanr(-d_inter_eff.min(axis=1), s_rna).statistic)
            prot_auc = exact_auroc(y_prot_bin, s_prot)
            pair_auc = exact_auroc(y_pair_bin, a_recip_raw.ravel())

            # Test 2a: 3D RNA intramolecular non-local contacts (|i-j| >= 4, <= 4.5 A)
            rr_mat = attn_rr[0].mean(dim=0).cpu().numpy()
            rr_sym = 0.5 * (rr_mat + rr_mat.T)
            iu, ju = np.triu_indices(L_R, k=4)
            y_intra = (d_intra[iu, ju] <= 4.5).astype(np.int32)
            intra_auc = exact_auroc(y_intra, rr_sym[iu, ju]) if int(y_intra.sum()) >= 3 and int((y_intra == 0).sum()) >= 5 else None

            # Test 2b: In-silico point transversion drift D_JS at true contact vs non-contact RNA sites
            c_idx = np.nonzero(y_rna_bin == 1)[0][:3]
            nc_idx = np.nonzero(y_rna_bin == 0)[0][:3]
            c_drifts, nc_drifts = [], []
            for m_pos in c_idx:
                mt = toks_wt.clone()
                mt[0, int(m_pos)] = TRANSVERSION[int(mt[0, int(m_pos)].item())]
                _, _, mrp, mpr, _ = forward_tridirectional_raw(sota, mt, pemb_1, ppad, p_vlen, chunk_b=1)
                mr_a = 0.5 * (mrp[0, :, :, :lp_eff].mean(dim=0).cpu().numpy() + mpr[0, :, :lp_eff, :].mean(dim=0).cpu().numpy().T)
                c_drifts.append(float(js_div_rows(a_recip_raw, mr_a).mean()))
            for m_pos in nc_idx:
                mt = toks_wt.clone()
                mt[0, int(m_pos)] = TRANSVERSION[int(mt[0, int(m_pos)].item())]
                _, _, mrp, mpr, _ = forward_tridirectional_raw(sota, mt, pemb_1, ppad, p_vlen, chunk_b=1)
                mr_a = 0.5 * (mrp[0, :, :, :lp_eff].mean(dim=0).cpu().numpy() + mpr[0, :, :lp_eff, :].mean(dim=0).cpu().numpy().T)
                nc_drifts.append(float(js_div_rows(a_recip_raw, mr_a).mean()))

            pdb_rows.append({
                "pdb_id": pid,
                "title": cx["title"],
                "prot_chain": cx["prot_chain"],
                "rna_chain": cx["rna_chain"],
                "len_prot": lp_eff,
                "len_rna": L_R,
                "n_rna_contacts": cx["n_rna_contacts"],
                "n_prot_contacts": cx["n_prot_contacts"],
                "rna_interface_auroc": "" if rna_auc is None else round(rna_auc, 4),
                "rna_interface_top5_auroc": "" if rna_top5_auc is None else round(rna_top5_auc, 4),
                "rna_centrality_baseline_auroc": "" if rna_cent_auc is None else round(rna_cent_auc, 4),
                "rna_neg_dist_spearman": round(rna_rho, 4) if math.isfinite(rna_rho) else "",
                "prot_pocket_auroc": "" if prot_auc is None else round(prot_auc, 4),
                "pairwise_contact_auroc": "" if pair_auc is None else round(pair_auc, 4),
                "rna_intra_3d_auroc": "" if intra_auc is None else round(intra_auc, 4),
                "mean_djs_contact_mut": round(float(np.mean(c_drifts)), 6) if c_drifts else "",
                "mean_djs_noncontact_mut": round(float(np.mean(nc_drifts)), 6) if nc_drifts else "",
            })

    # Write PDB validation CSV
    pdb_csv = OUT_DIR / "pdb_3d_interface_validation.csv"
    with open(pdb_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pdb_rows[0].keys()))
        w.writeheader()
        w.writerows(pdb_rows)
    print(f"[3/4 PDB Eval] Finished {len(pdb_rows)} complexes -> {pdb_csv.name}", flush=True)

    # ------------------------------------------------------------------
    # 4. RMDB Experimental DMS / SHAPE 1D & 2D M2 Validation (Test 3)
    # ------------------------------------------------------------------
    rmdb_rows = []
    with torch.no_grad():
        for rec in rdat_records:
            seq = rec["seq"]
            L = len(seq)
            wt_r = rec["wt_react"]
            fin_m = np.isfinite(wt_r)
            toks_wt = torch.tensor([[BASE_TO_IDX[c] for c in seq]], dtype=torch.long, device=device)
            r512, rpad = local_tokens_to_rnafm_512(toks_wt)
            out_fm = sota.model.rna_model(r512, rpad, output_attentions=True)
            fm_4 = torch.stack(
                [att[:, :, 1 : 1 + L, 1 : 1 + L].to(torch.float32).mean(dim=1) for att in out_fm.attentions[-4:]],
                dim=1,
            ).mean(dim=1)[0].cpu().numpy()  # [L, L]
            fm_p = fm_4 / np.maximum(fm_4.sum(axis=-1, keepdims=True), 1e-12)
            idx_a = np.arange(L)
            nl_mask = (np.abs(idx_a[:, None] - idx_a[None, :]) >= 4).astype(np.float64)
            nl_mass = (fm_p * nl_mask).sum(axis=-1)
            unpaired_attn = 1.0 - nl_mass
            kappa_wt = 0.5 * (fm_p * nl_mask + (fm_p * nl_mask).T)

            # ViennaRNA partition function unpaired probability
            fc = ViennaRNA.fold_compound(seq)
            fc.pf()
            bpp = np.asarray(fc.bpp(), dtype=np.float64)[1 : L + 1, 1 : L + 1]
            vienna_pair_p = np.clip((bpp + bpp.T).sum(axis=-1), 0.0, 1.0)
            unpaired_vienna = 1.0 - vienna_pair_p
            unpaired_fused = 0.5 * unpaired_attn + 0.5 * unpaired_vienna

            r_fin = wt_r[fin_m]
            rho_attn = float(spearmanr(r_fin, unpaired_attn[fin_m]).statistic)
            rho_vienna = float(spearmanr(r_fin, unpaired_vienna[fin_m]).statistic)
            rho_fused = float(spearmanr(r_fin, unpaired_fused[fin_m]).statistic)

            # High (top-tercile) vs low (bottom-tercile) experimental DMS/SHAPE reactivity AUROC
            q33, q67 = float(np.quantile(r_fin, 0.33)), float(np.quantile(r_fin, 0.67))
            hl_m = fin_m & ((wt_r <= q33) | (wt_r >= q67))
            y_hl = (wt_r[hl_m] >= q67).astype(np.int32)
            auc_attn_hl = exact_auroc(y_hl, unpaired_attn[hl_m])
            auc_fused_hl = exact_auroc(y_hl, unpaired_fused[hl_m])

            # Annotated dot-bracket unpaired AUROC (if present)
            auc_db_attn = None
            if rec["struct"]:
                y_db = np.array([1 if ch == "." else 0 for ch in rec["struct"]], dtype=np.int32)
                auc_db_attn = exact_auroc(y_db, unpaired_attn)

            # 2D Mutate-and-Map perturbation concordance
            m2_n = 0
            m2_aucs, m2_rhos = [], []
            if rec["single_muts"]:
                sampled_muts = rec["single_muts"][:24]
                for _, m_label, m_pos, m_vals in sampled_muts:
                    new_b = m_label[-1]
                    m_seq = seq[:m_pos] + new_b + seq[m_pos + 1 :]
                    m_vec = np.full(L, np.nan, dtype=np.float64)
                    for p0, v in zip(rec["pos_to_idx"], m_vals):
                        if 0 <= p0 < L:
                            m_vec[p0] = v
                    delta_r = np.abs(m_vec - wt_r)
                    valid_i = np.isfinite(delta_r) & (np.abs(idx_a - m_pos) >= 4)
                    if int(valid_i.sum()) < 10:
                        continue
                    mt = torch.tensor([[BASE_TO_IDX[c] for c in m_seq]], dtype=torch.long, device=device)
                    mr512, mrpad = local_tokens_to_rnafm_512(mt)
                    mout = sota.model.rna_model(mr512, mrpad, output_attentions=True)
                    mfm = torch.stack(
                        [att[:, :, 1 : 1 + L, 1 : 1 + L].to(torch.float32).mean(dim=1) for att in mout.attentions[-4:]],
                        dim=1,
                    ).mean(dim=1)[0].cpu().numpy()
                    mfm_p = mfm / np.maximum(mfm.sum(axis=-1, keepdims=True), 1e-12)
                    djs_vec = js_div_rows(fm_p, mfm_p)
                    # Combine D_JS shift + WT non-local coupling to mutated base m_pos
                    sig = (djs_vec / max(1e-6, djs_vec[valid_i].max())) + (kappa_wt[m_pos] / max(1e-6, kappa_wt[m_pos, valid_i].max()))
                    dr_v = delta_r[valid_i]
                    rho_m = float(spearmanr(dr_v, sig[valid_i]).statistic)
                    if math.isfinite(rho_m):
                        m2_rhos.append(rho_m)
                    q90 = float(np.quantile(dr_v, 0.90))
                    y_burst = (dr_v >= q90).astype(np.int32)
                    am = exact_auroc(y_burst, sig[valid_i])
                    if am is not None:
                        m2_aucs.append(am)
                    m2_n += 1

            rmdb_rows.append({
                "rdat_name": rec["name"],
                "len_rna": L,
                "n_valid_wt_nt": int(fin_m.sum()),
                "has_ref_struct": int(bool(rec["struct"])),
                "wt_unpaired_rho_attn": round(rho_attn, 4) if math.isfinite(rho_attn) else "",
                "wt_unpaired_rho_vienna": round(rho_vienna, 4) if math.isfinite(rho_vienna) else "",
                "wt_unpaired_rho_fused": round(rho_fused, 4) if math.isfinite(rho_fused) else "",
                "wt_high_vs_low_auroc_attn": "" if auc_attn_hl is None else round(auc_attn_hl, 4),
                "wt_high_vs_low_auroc_fused": "" if auc_fused_hl is None else round(auc_fused_hl, 4),
                "ref_struct_unpaired_auroc_attn": "" if auc_db_attn is None else round(auc_db_attn, 4),
                "m2_n_mutants_eval": m2_n,
                "m2_mean_delta_rho": round(float(np.mean(m2_rhos)), 4) if m2_rhos else "",
                "m2_mean_burst_auroc": round(float(np.mean(m2_aucs)), 4) if m2_aucs else "",
            })

    rmdb_csv = OUT_DIR / "rmdb_dms_shape_validation.csv"
    with open(rmdb_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rmdb_rows[0].keys()))
        w.writeheader()
        w.writerows(rmdb_rows)

    # Aggregate statistics & transparent falsification verdicts
    def _vals(rows, k):
        return [float(r[k]) for r in rows if r[k] != ""]

    rna_aucs = _vals(pdb_rows, "rna_interface_auroc")
    rna_top5 = _vals(pdb_rows, "rna_interface_top5_auroc")
    rna_cent = _vals(pdb_rows, "rna_centrality_baseline_auroc")
    prot_aucs = _vals(pdb_rows, "prot_pocket_auroc")
    pair_aucs = _vals(pdb_rows, "pairwise_contact_auroc")
    intra_aucs = _vals(pdb_rows, "rna_intra_3d_auroc")
    djs_c = _vals(pdb_rows, "mean_djs_contact_mut")
    djs_nc = _vals(pdb_rows, "mean_djs_noncontact_mut")

    p_rna_vs_rand = float(wilcoxon(np.array(rna_aucs) - 0.5, alternative="greater").pvalue) if len(rna_aucs) >= 10 else 1.0
    p_prot_vs_rand = float(wilcoxon(np.array(prot_aucs) - 0.5, alternative="greater").pvalue) if len(prot_aucs) >= 10 else 1.0
    p_pair_vs_rand = float(wilcoxon(np.array(pair_aucs) - 0.5, alternative="greater").pvalue) if len(pair_aucs) >= 10 else 1.0
    p_intra_vs_rand = float(wilcoxon(np.array(intra_aucs) - 0.5, alternative="greater").pvalue) if len(intra_aucs) >= 5 else 1.0
    paired_djs = [(float(r["mean_djs_contact_mut"]), float(r["mean_djs_noncontact_mut"])) for r in pdb_rows if r["mean_djs_contact_mut"] != "" and r["mean_djs_noncontact_mut"] != ""]
    p_djs_c_gt_nc = float(wilcoxon([a - b for a, b in paired_djs], alternative="greater").pvalue) if len(paired_djs) >= 10 else 1.0

    r_wt_attn = _vals(rmdb_rows, "wt_unpaired_rho_attn")
    r_wt_fused = _vals(rmdb_rows, "wt_unpaired_rho_fused")
    r_hl_attn = _vals(rmdb_rows, "wt_high_vs_low_auroc_attn")
    r_hl_fused = _vals(rmdb_rows, "wt_high_vs_low_auroc_fused")
    r_m2_auc = _vals(rmdb_rows, "m2_mean_burst_auroc")
    r_m2_rho = _vals(rmdb_rows, "m2_mean_delta_rho")

    st = os.statvfs(str(ROOT))
    free_gb = (st.f_bavail * st.f_frsize) / (1024**3)
    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "host_free_disk_gb": round(free_gb, 2),
        "pdb_3d_validation": {
            "n_complexes": len(pdb_rows),
            "mean_rna_interface_auroc": round(float(np.mean(rna_aucs)), 4),
            "mean_rna_interface_top5_auroc": round(float(np.mean(rna_top5)), 4),
            "mean_rna_centrality_baseline_auroc": round(float(np.mean(rna_cent)), 4),
            "wilcoxon_p_rna_gt_0.5": float(f"{p_rna_vs_rand:.3e}"),
            "mean_prot_pocket_auroc": round(float(np.mean(prot_aucs)), 4),
            "wilcoxon_p_prot_gt_0.5": float(f"{p_prot_vs_rand:.3e}"),
            "mean_pairwise_contact_auroc": round(float(np.mean(pair_aucs)), 4),
            "wilcoxon_p_pair_gt_0.5": float(f"{p_pair_vs_rand:.3e}"),
            "n_structured_intra_complexes": len(intra_aucs),
            "mean_rna_intra_3d_auroc": round(float(np.mean(intra_aucs)), 4) if intra_aucs else None,
            "wilcoxon_p_intra_gt_0.5": float(f"{p_intra_vs_rand:.3e}"),
            "mean_djs_contact_mut": round(float(np.mean(djs_c)), 6),
            "mean_djs_noncontact_mut": round(float(np.mean(djs_nc)), 6),
            "djs_contact_gt_noncontact_wilcoxon_p": float(f"{p_djs_c_gt_nc:.3e}"),
            "verdicts": {
                "rna_interface_above_chance": bool(np.mean(rna_aucs) > 0.55 and p_rna_vs_rand < 0.05),
                "pairwise_contact_above_chance": bool(np.mean(pair_aucs) > 0.55 and p_pair_vs_rand < 0.05),
                "rna_intra_3d_above_chance": bool(intra_aucs and np.mean(intra_aucs) > 0.60 and p_intra_vs_rand < 0.05),
                "contact_mut_induces_larger_djs": bool(np.mean(djs_c) > np.mean(djs_nc) and p_djs_c_gt_nc < 0.05),
            },
        },
        "rmdb_dms_shape_validation": {
            "n_datasets": len(rmdb_rows),
            "n_with_m2_mutants": sum(1 for r in rmdb_rows if r["m2_n_mutants_eval"] > 0),
            "mean_wt_unpaired_rho_attn": round(float(np.mean(r_wt_attn)), 4) if r_wt_attn else None,
            "mean_wt_unpaired_rho_fused": round(float(np.mean(r_wt_fused)), 4) if r_wt_fused else None,
            "mean_wt_high_vs_low_auroc_attn": round(float(np.mean(r_hl_attn)), 4) if r_hl_attn else None,
            "mean_wt_high_vs_low_auroc_fused": round(float(np.mean(r_hl_fused)), 4) if r_hl_fused else None,
            "mean_m2_delta_rho": round(float(np.mean(r_m2_rho)), 4) if r_m2_rho else None,
            "mean_m2_burst_auroc": round(float(np.mean(r_m2_auc)), 4) if r_m2_auc else None,
            "csde1_entries": [r for r in rmdb_rows if r["rdat_name"].startswith("CSDE1")],
        },
    }
    (OUT_DIR / "step2c_mechanistic_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 2C SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
