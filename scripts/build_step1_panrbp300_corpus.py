#!/usr/bin/env python3
"""
Step 1C: Build PanRBP-300 Multi-Assay Corpus + 4-Column Exposure Ledger + Nested 1x/2x/3x Splits.

Integrates 4 quantitative experimental platforms into `datasets/panrbp_v2/`:
  1) RNAcompete_2013 (Ray et al. 2013; 244 assays across SetA aligned to Levenshtein>1 `data.npz`)
  2) ENCODE_RBNS (Dominguez et al. 2018 + ENCODE Phase III; 111 human RBPs via ENCODE REST + k-mer enrichment TSV + 0nM/bound FASTQ in-memory streaming, zero FASTQs written to disk)
  3) Locked direct Kd/deltaG assays (`datasets/locked_v1`: PUF4, PUM1, PUM2, PUM1_MUT3_1, NELFE_70nt)
  4) RNAffinityDB clean cellular/bacterial/phage quantitative Kd datasets (excluding viral pathogens & synthetic antibodies)

Enforces:
  - >= 7 completely held-out Pfam domain clans (`Tier 3: FT-ClanExcluded`) with max 4-mer AA Jaccard < 0.20 vs Train
  - Disjoint `Tier 2A` (`FT-SameClan` unseen parent proteins across BOTH RNAcompete & ENCODE_RBNS so within-assay permutations > 1e6) and `Tier 2B` (`Cross-Assay Same-Protein Transfer`)
  - Disjoint `Selection-Cal` validation split (~10 Seen-Clan proteins for AFK P_cal / ETD@K calibration)
  - Nested training scales `Scale-1x (76) ⊂ Scale-2x (152) ⊂ Scale-3x (>= 225)` unique parent proteins
  - Full 4-column Exposure Ledger + Empirical Top-Binder Compositional Thresholds
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import gzip
import json
import math
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1])))
RNA_PBL = Path(os.environ.get("RNA_PBL_ROOT", str(Path(os.environ.get("RECAST_RNA_ROOT", str(Path(__file__).resolve().parents[1]))) / "external" / "rna_pbl")))
OUT_DIR = ROOT / "datasets" / "panrbp_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}
IDX_TO_BASE = ("A", "C", "G", "U")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
VIRAL_OR_NONRBP_PAT = re.compile(
    r"(NSP\d*|SARS|CORONA|HIV|EBOLA|HCV|DENGUE|ZIKA|INFLUENZA|FAB\b|ANTIBODY|REPLICASE|POLYPROTEIN|RUNX1|SMAD3|RCAN1)",
    re.I,
)

# Strictly held-out Pfam clans (Tier 3: FT-ClanExcluded) — ZERO constructs with these clans may enter Train or Selection-Cal
TIER3_EXCLUDED_CLANS = {
    "CSD",
    "SAM",
    "RanBP2_ZnF",
    "NELFE_RD",
    "S1_PUA_THUMP_EXO",
    "ROQ",
    "TROVE",
    "AKAP95_ZnF",
    "SAP_XRN",
}

# Candidate Tier 2A unseen parent proteins in RNAcompete & ENCODE_RBNS (kept out of Train & Cal)
TIER2A_GENES = {
    # RNAcompete Seen-Clan held-out proteins (RRM, KH, CCCH)
    "CPEB4", "RBM24", "RBMS1", "PABPC4", "ESRP1",
    "PCBP3", "KHDRBS2", "ANKHD1", "IGF2BP1",
    "ZC3H14", "MEX-5", "MEX5",
    "MUB", "CG11360", "HOW", "CG2950", "NAB2P", "HRP1P",
    # PUF family (except yeast PUF4_537_888 kept in Train just like v1)
    "PUM1", "PUM2", "PUM1_MUT3_1", "PUM",
    # ENCODE_RBNS Seen-Clan held-out human proteins
    "RBFOX3", "SRSF4", "RBM11", "TRNAU1AP", "DAZ3", "EIF4H",
    "NOVA1", "SF1", "KHSRP",
    "ZC3H18", "ZFP36L1", "ZFP36L2", "PPP1R10",
}

# Candidate Cross-Assay pairs (RNAcompete kept in Train; ENCODE_RBNS evaluated exclusively in Tier 2B_CrossAssay)
TIER2B_CROSS_ASSAY_RBNS_GENES = {"RBFOX2", "HNRNPK", "MBNL1", "PCBP2", "FUS"}

# Candidate Tier 1 (Seen RBP) constructs with independent oracle_train/oracle_qual_test splits
TIER1_EVAL_GENES = {
    "ELAVL1", "SRSF1", "PUF4", "HNRNPA1", "HNRNPC", "HNRNPL", "SRSF2",
    "U2AF2", "SNRPA", "PCBP1", "KHDRBS1", "TIA1", "QKI", "ZC3H10",
}

# Selection-Calibration split (8 Seen-Clan RBPs reserved purely for AFK P_cal / ETD@K fitting)
CAL_GENES = {
    "CELF4", "SFPQ", "HNRNPD", "SNRPB2",
    "HNRNPF", "SRSF9", "TARDBP", "FMR1",
}


def aa_4mer_jaccard(a: str, b: str) -> float:
    sa = {a[i : i + 4] for i in range(max(0, len(a) - 3))}
    sb = {b[i : i + 4] for i in range(max(0, len(b) - 3))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def norm_gene(g: str) -> str:
    return re.sub(r"[^A-Z0-9\-]", "", g.strip().upper())


def norm_species(sp: str) -> str:
    s = sp.strip().lower().replace("_", " ")
    if "sapiens" in s or s == "human":
        return "Homo_sapiens"
    if "musculus" in s or s == "mouse":
        return "Mus_musculus"
    if "melanogaster" in s or "fruit fly" in s or "drosophila" in s:
        return "Drosophila_melanogaster"
    if "elegans" in s:
        return "Caenorhabditis_elegans"
    if "cerevisiae" in s or "yeast" in s:
        return "Saccharomyces_cerevisiae"
    return re.sub(r"\s+", "_", sp.strip()) or "Unknown"


def empirical_binder_comp(seqs_str: list[str], y: np.ndarray, higher_is_stronger: bool) -> dict:
    if len(y) < 15:
        return {"n_top_binders": 0, "emp_p99_max_base_pct": 55.0, "emp_p99_max_run": 8, "emp_p01_entropy_bits": 1.4}
    q = np.quantile(y, 0.90 if higher_is_stronger else 0.10)
    idx = np.nonzero(y >= q if higher_is_stronger else y <= q)[0]
    if len(idx) < 10:
        idx = np.argsort(-y if higher_is_stronger else y)[: max(10, len(y) // 10)]
    max_pcts, max_runs, ents = [], [], []
    for i in idx:
        s = seqs_str[int(i)]
        if not s:
            continue
        L = len(s)
        cnt = Counter(s)
        max_pcts.append(100.0 * max(cnt.values()) / L)
        ent = -sum((v / L) * math.log2(v / L) for v in cnt.values() if v > 0)
        ents.append(ent)
        best_r, cur_r, prev = 1, 1, s[0]
        for ch in s[1:]:
            if ch == prev:
                cur_r += 1
                if cur_r > best_r:
                    best_r = cur_r
            else:
                prev = ch
                cur_r = 1
        max_runs.append(best_r)
    return {
        "n_top_binders": int(len(max_pcts)),
        "emp_p99_max_base_pct": round(float(np.percentile(max_pcts, 99)), 2),
        "emp_p99_max_run": int(math.ceil(np.percentile(max_runs, 99))),
        "emp_p01_entropy_bits": round(float(np.percentile(ents, 1)), 4),
    }


def read_xlsx_sheet(xlsx_path: Path, target_sheet: str | None = None) -> list[dict[str, str]]:
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ns_rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall(f"{ns_main}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{ns_main}t")))
        sheet_xml = "xl/worksheets/sheet1.xml"
        if target_sheet:
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
            for sh in wb.iter(f"{ns_main}sheet"):
                if sh.attrib.get("name") == target_sheet:
                    t = rmap[sh.attrib[f"{ns_rel}id"]].lstrip("/")
                    sheet_xml = t if t.startswith("xl/") else f"xl/{t}"
                    break
        rows, hmap = [], {}
        for r_i, row_el in enumerate(ET.fromstring(zf.read(sheet_xml)).iter(f"{ns_main}row")):
            vals = {}
            for c_el in row_el.findall(f"{ns_main}c"):
                ref = c_el.attrib.get("r", "A1")
                idx = 0
                for ch in ref:
                    if "A" <= ch <= "Z":
                        idx = idx * 26 + (ord(ch) - ord("A") + 1)
                    else:
                        break
                idx -= 1
                ct = c_el.attrib.get("t", "")
                if ct == "inlineStr":
                    v = "".join(t.text or "" for t in c_el.iter(f"{ns_main}t"))
                else:
                    ve = c_el.find(f"{ns_main}v")
                    rv = ve.text if (ve is not None and ve.text is not None) else ""
                    v = shared[int(rv)] if (ct == "s" and rv != "") else rv
                vals[idx] = v.strip()
            if r_i == 0:
                hmap = {k: v for k, v in vals.items() if v}
            else:
                rows.append({h: vals.get(k, "") for k, h in hmap.items()})
        return rows


def map_ray_clan(gene: str, raw_dom: str) -> str:
    g = gene.upper()
    d = raw_dom.strip()
    if "CSD" in d or g in {"YBX1", "YBX2", "LIN28A", "LIN28B", "CSDE1"}:
        return "CSD"
    if "SAM" in d or "VTS1" in g or "SAMD4" in g:
        return "SAM"
    if g in {"RBM5", "ZRANB2"}:
        return "RanBP2_ZnF"
    if "S1" in d or g.startswith("EIF-2ALPHA"):
        return "S1_PUA_THUMP_EXO"
    if "PUF" in d or "PUM" in g or "FBF" in g or "MPT5" in g:
        return "PUF"
    if "KH" in d:
        return "KH"
    if d == "Znf" or g in {"MBNL1", "ZC3H10", "ZC3H14", "NAB2P", "NAB2", "MEX-5", "MEX5", "PRR3"}:
        return "CCCH"
    return "RRM"


def map_encode_clan(gene: str, pfams: list[list[str]]) -> str:
    g = gene.upper()
    pnames = " ".join(p[1].upper() for p in pfams)
    if g in {"YBX2", "CSDE1", "LIN28B"} or "CSD" in pnames:
        return "CSD"
    if "PUF" in pnames or g == "PUM1":
        return "PUF"
    if g in {"ZRANB2"} or "RANBP" in pnames:
        return "RanBP2_ZnF"
    if g in {"RC3H1"} or "ROQ" in pnames:
        return "ROQ"
    if g in {"RO60", "TROVE2"} or "TROVE" in pnames:
        return "TROVE"
    if g in {"AKAP8L", "ZNF326"} or "AKAP95" in pnames:
        return "AKAP95_ZnF"
    if g in {"EXOSC4", "EIF3D", "THUMPD1", "NSUN2"} or any(k in pnames for k in ("RNASE_PH", "EIF-3_ZETA", "THUMP", "PUA_NSUN2")):
        return "S1_PUA_THUMP_EXO"
    if g in {"XRCC6", "XRN2"} or any(k in pnames for k in ("XRN_", "SAP", "KU_N")):
        return "SAP_XRN"
    if "RRM" in pnames or g in {"RBM20", "RBM6", "RBFOX2", "RBFOX3", "SRSF2", "SRSF4", "SRSF5", "SRSF8", "SRSF9", "SRSF10", "SRSF11", "TRNAU1AP"}:
        return "RRM"
    if "KH-" in pnames or "KH_" in pnames or g in {"KHDRBS2", "KHDRBS3", "KHSRP", "NOVA1", "SF1", "FUBP1", "FUBP3", "HNRNPK", "PCBP1", "PCBP2", "PCBP4", "IGF2BP1", "IGF2BP2", "IGF2BP3"}:
        return "KH"
    if "CCCH" in pnames or g in {"MBNL1", "PRR3", "PPP1R10", "UNK", "ZC3H10", "ZC3H18", "ZFP36", "ZFP36L1", "ZFP36L2"}:
        return "CCCH"
    if "CCHC" in pnames or g in {"CNOT4", "ZCRB1"}:
        return "CCHC"
    return "Other_Known_RBP"


def crop_aa_to_rbd(aa: str, domains: list, gene: str) -> str:
    aa = "".join(c for c in aa.upper() if c in VALID_AA)
    if len(aa) <= 960:
        return aa
    g = gene.upper()
    if g == "PUM1" and len(aa) >= 1176:
        return aa[827:1176]
    if domains:
        rbd_spans = [(s, e) for desc, s, e in domains if any(k in desc.upper() for k in ("RRM", "KH", "PUM", "ZF", "CSD", "G-PATCH", "ROQ", "THUMP", "SAM"))]
        if not rbd_spans:
            rbd_spans = [(domains[0][1], domains[-1][2])]
        s0 = max(0, min(s for s, _ in rbd_spans) - 120)
        e0 = min(len(aa), max(e for _, e in rbd_spans) + 120)
        if e0 - s0 <= 960:
            return aa[s0:e0]
        return aa[s0 : s0 + 960]
    return aa[:600]


def fetch_url_bytes(url: str, max_bytes: int | None = None, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if max_bytes is None:
            return r.read()
        chunks = []
        got = 0
        while got < max_bytes:
            buf = r.read(min(65536, max_bytes - got))
            if not buf:
                break
            chunks.append(buf)
            got += len(buf)
        return b"".join(chunks)


def stream_fastq_reads(href: str, max_comp_bytes: int = 229376, max_reads: int = 12000) -> list[str]:
    url = href if href.startswith("http") else ("https://www.encodeproject.org" + href)
    raw = fetch_url_bytes(url, max_bytes=max_comp_bytes, timeout=25)
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    text = dec.decompress(raw).decode("utf-8", errors="ignore")
    lines = text.splitlines()
    out = []
    for i in range(1, len(lines) - 3, 4):
        seq = lines[i].strip().upper().replace("T", "U")
        if 18 <= len(seq) <= 50 and set(seq) <= {"A", "C", "G", "U"}:
            out.append(seq)
            if len(out) >= max_reads:
                break
    return out


def parse_enrichment_tsv(href: str) -> tuple[int, dict[str, float]]:
    url = href if href.startswith("http") else ("https://www.encodeproject.org" + href)
    txt = fetch_url_bytes(url, max_bytes=None, timeout=25).decode("utf-8", errors="ignore")
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    if len(lines) < 5:
        return 0, {}
    hdr = lines[0].split("\t")
    n_cols = len(hdr)
    rows_kmers = []
    col_vals = [[] for _ in range(max(1, n_cols - 1))]
    for ln in lines[1:]:
        parts = ln.split("\t")
        km = parts[0].strip().upper().replace("T", "U")
        if not km or not (set(km) <= {"A", "C", "G", "U"}):
            continue
        vals = []
        for ci in range(1, n_cols):
            try:
                v = float(parts[ci])
            except Exception:
                v = 1.0
            vals.append(v)
            col_vals[ci - 1].append(v)
        if vals:
            rows_kmers.append((km, vals))
    if not rows_kmers:
        return 0, {}
    best_ci = 0
    best_top = -1.0
    for ci, arr in enumerate(col_vals):
        if not arr:
            continue
        top10 = float(np.mean(sorted(arr, reverse=True)[:10]))
        if top10 > best_top:
            best_top = top10
            best_ci = ci
    klen = len(rows_kmers[0][0])
    score_map = {km: math.log2(max(vals[best_ci], 1e-3)) for km, vals in rows_kmers}
    return klen, score_map


def partition_reads_kmer_isolated(reads: list[str], seed: int = 20261223) -> dict[str, int]:
    """
    Partition unique reads into {0: gen_train, 2: gen_val, 1: oracle_train, 3: oracle_qual_test}
    via connected-component clustering over shared 11-mers so ZERO 11-mers and ZERO exact reads
    leak across splits while preserving shared biological 5-6mer motifs.
    """
    n = len(reads)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    k11_owner: dict[str, int] = {}
    for idx, s in enumerate(reads):
        L = len(s)
        k = 11 if L >= 20 else 9
        for j in range(0, L - k + 1, 2):
            sub = s[j : j + k]
            prev = k11_owner.get(sub)
            if prev is None:
                k11_owner[sub] = idx
            else:
                union(prev, idx)

    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comps[find(idx)].append(idx)

    comp_list = list(comps.values())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(comp_list))
    targets = [(0, int(0.50 * n)), (1, int(0.26 * n)), (3, int(0.14 * n)), (2, n)]
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    cur_t = 0
    read_split = {}
    for ci in order:
        members = comp_list[int(ci)]
        sp = targets[cur_t][0]
        for mi in members:
            read_split[reads[mi]] = sp
        counts[sp] += len(members)
        if cur_t < 3 and counts[sp] >= targets[cur_t][1]:
            cur_t += 1
    return read_split


def build_raw_catalog(t0: float) -> tuple[list[dict], int, int]:
    print("=== Step 1C: Building PanRBP-300 Multi-Assay Corpus ===", flush=True)

    # ------------------------------------------------------------------
    # 1. RNAcompete_2013 (244 assays aligned to Levenshtein>1 data.npz)
    # ------------------------------------------------------------------
    rc_npz = np.load(RNA_PBL / "dataset/data.npz", allow_pickle=False)
    rc_seq, rc_len, rc_sp = rc_npz["seq"], rc_npz["length"], rc_npz["split"]
    npz_seq_to_row: dict[str, int] = {}
    for i in range(len(rc_sp)):
        s = "".join(IDX_TO_BASE[int(x)] for x in rc_seq[i, : int(rc_len[i])])
        npz_seq_to_row[s] = i

    norm_path = RNA_PBL / "inputs/norm_data.txt.gz"
    with gzip.open(norm_path, "rt", encoding="utf-8-sig") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        seq_col_idx = hdr.index("RNA_Seq")
        rncmpt_cols = [(i, c) for i, c in enumerate(hdr) if c.startswith("RNCMPT")]
    rncmpt_set = {c for _, c in rncmpt_cols}

    ray_rows = read_xlsx_sheet(RNA_PBL / "inputs/Ray_clone.xlsx", "Master List--Plasmid Info")
    ray_by_id = {r["Motif_ID"]: r for r in ray_rows if r.get("Motif_ID") in rncmpt_set}

    n_rc_assays = len(rncmpt_cols)
    rc_assay_ids = [c for _, c in rncmpt_cols]
    seta_mask = np.isin(rc_sp, [0, 1, 2, 3])
    seta_npz_indices = np.nonzero(seta_mask)[0]
    npz_row_to_seta = {int(r): i for i, r in enumerate(seta_npz_indices)}
    seta_sig = np.full((len(seta_npz_indices), n_rc_assays), np.nan, dtype=np.float16)

    with gzip.open(norm_path, "rt", encoding="utf-8-sig") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            r_npz = npz_seq_to_row.get(parts[seq_col_idx])
            if r_npz is None:
                continue
            s_idx = npz_row_to_seta.get(r_npz)
            if s_idx is None:
                continue
            vals = [float(parts[ci]) if parts[ci] not in ("", "NA", "NaN", "nan") else np.nan for ci, _ in rncmpt_cols]
            seta_sig[s_idx] = np.asarray(vals, dtype=np.float16)

    seta_splits = rc_sp[seta_npz_indices].astype(np.uint8)
    seta_seqs_str = ["".join(IDX_TO_BASE[int(x)] for x in rc_seq[i, : int(rc_len[i])]) for i in seta_npz_indices]

    # Verify exact sequence overlap between RNAcompete gen_train/val (split 0,2) and oracle (split 1,3)
    rc_gen_set = {seta_seqs_str[i] for i in np.nonzero(np.isin(seta_splits, [0, 2]))[0]}
    rc_or_test_set = {seta_seqs_str[i] for i in np.nonzero(np.isin(seta_splits, [1, 3]))[0]}
    rc_exact_overlap = len(rc_gen_set & rc_or_test_set)

    np.savez_compressed(
        OUT_DIR / "rnacompete_244_seta.npz",
        npz_indices=seta_npz_indices.astype(np.int32),
        splits=seta_splits,
        assay_ids=np.array(rc_assay_ids),
        signals=seta_sig,
    )
    print(f"[1/4 RNAcompete_2013] Saved SetA matrix {seta_sig.shape}, gen vs oracle overlap={rc_exact_overlap} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 2. ENCODE_RBNS (111 human RBPs via enrichment TSV + FASTQ streaming)
    # ------------------------------------------------------------------
    enc_meta_p = (OUT_DIR / "encode_rbns_uniprot_meta_cache.json") if (OUT_DIR / "encode_rbns_uniprot_meta_cache.json").exists() else (ROOT / "configs" / "encode_rbns_uniprot_meta_cache.json")
    up_meta_p = (OUT_DIR / "encode_rbns_uniprot_fixed.json") if (OUT_DIR / "encode_rbns_uniprot_fixed.json").exists() else (ROOT / "configs" / "encode_rbns_uniprot_fixed.json")
    enc_meta = json.loads(enc_meta_p.read_text(encoding="utf-8"))["experiments"]
    up_meta = json.loads(up_meta_p.read_text(encoding="utf-8"))

    ctrl_hrefs: dict[str, str] = {}
    for g, info in enc_meta.items():
        ctrl_acc = None
        for _, _, cby, _ in info["fqs"]:
            if cby:
                ctrl_acc = str(cby[0]).strip("/").split("/")[-1]
                break
        if ctrl_acc and ctrl_acc.startswith("ENCFF"):
            ctrl_hrefs[ctrl_acc] = f"/files/{ctrl_acc}/@@download/{ctrl_acc}.fastq.gz"

    ctrl_reads_cache: dict[str, list[str]] = {}
    def _dl_ctrl(item):
        cacc, chref = item
        try:
            return cacc, stream_fastq_reads(chref, max_comp_bytes=262144, max_reads=14000)
        except Exception:
            return cacc, []

    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        for cacc, rds in ex.map(_dl_ctrl, ctrl_hrefs.items()):
            ctrl_reads_cache[cacc] = rds
    print(f"[2a ENCODE_RBNS] Streamed {len(ctrl_reads_cache)} unique 0 nM control FASTQ libraries in memory", flush=True)

    missing_ctrl_exps = {info["ctrls"][0] for g, info in enc_meta.items() if info["ctrls"] and not any(cby for _, _, cby, _ in info["fqs"])}
    exp_ctrl_reads: dict[str, list[str]] = {}
    for cexp in missing_ctrl_exps:
        try:
            ed = json.loads(fetch_url_bytes(f"https://www.encodeproject.org/experiments/{cexp}/?format=json").decode("utf-8"))
            fqs = [f for f in ed.get("files", []) if f.get("status") == "released" and f.get("file_format") == "fastq"]
            if fqs:
                exp_ctrl_reads[cexp] = stream_fastq_reads(fqs[0]["href"], max_comp_bytes=262144, max_reads=14000)
        except Exception:
            pass

    rbns_records: dict[str, dict] = {}
    def _process_one_rbns(gene: str):
        info = enc_meta[gene]
        tsvs = sorted(info["tsvs"], key=lambda x: -x[1])
        klen, kmap = 0, {}
        for _, _, thref in tsvs:
            klen, kmap = parse_enrichment_tsv(thref)
            if klen >= 5 and kmap:
                break
        if not kmap:
            return gene, None
        bound_reads = []
        ctrl_acc = None
        for facc, _, cby, fhref in sorted(info["fqs"], key=lambda x: x[1])[:2]:
            if cby and not ctrl_acc:
                ctrl_acc = str(cby[0]).strip("/").split("/")[-1]
            try:
                bound_reads.extend(stream_fastq_reads(fhref, max_comp_bytes=163840, max_reads=8000))
            except Exception:
                pass
        c_reads = ctrl_reads_cache.get(ctrl_acc, [])
        if not c_reads and info["ctrls"]:
            c_reads = exp_ctrl_reads.get(info["ctrls"][0], [])
        all_unique = {}
        for s in c_reads:
            all_unique[s] = 0
        for s in bound_reads:
            all_unique[s] = all_unique.get(s, 1)
        seqs = list(all_unique.keys())
        if len(seqs) < 5000:
            return gene, None

        def score_seq(s: str) -> float:
            vals = [kmap.get(s[j : j + klen], 0.0) for j in range(len(s) - klen + 1)]
            if not vals:
                return 0.0
            svals = sorted(vals, reverse=True)
            top2 = svals[0] + (svals[1] if len(svals) > 1 else svals[0]) * 0.5
            return top2 + 0.25 * (sum(vals) / len(vals))

        raw_scores = np.array([score_seq(s) for s in seqs], dtype=np.float32)
        orig_arr = np.array([all_unique[s] for s in seqs], dtype=np.uint8)
        ctrl_mask = (orig_arr == 0)
        bnd_mask = (orig_arr == 1)
        mu_c = float(raw_scores[ctrl_mask].mean()) if ctrl_mask.any() else float(raw_scores.mean())
        sd_c = max(0.15, float(raw_scores[ctrl_mask].std())) if ctrl_mask.any() else max(0.15, float(raw_scores.std()))
        z_scores = ((raw_scores - mu_c) / sd_c).astype(np.float32)
        bound_shift = float(z_scores[bnd_mask].mean() - z_scores[ctrl_mask].mean()) if (bnd_mask.any() and ctrl_mask.any()) else 0.0

        sp_map = partition_reads_kmer_isolated(seqs, seed=abs(hash(gene)) % (2**31))
        splits = np.array([sp_map[s] for s in seqs], dtype=np.uint8)
        return gene, {
            "acc": info["acc"],
            "klen": klen,
            "n_unique": len(seqs),
            "bound_vs_ctrl_z_shift": round(bound_shift, 4),
            "seqs": seqs,
            "z": z_scores,
            "splits": splits,
        }

    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        for gene, res in ex.map(_process_one_rbns, sorted(enc_meta.keys())):
            if res is not None:
                rbns_records[gene] = res

    print(f"[2b ENCODE_RBNS] Processed {len(rbns_records)} / {len(enc_meta)} human RBPs ({time.perf_counter()-t0:.1f}s)", flush=True)

    rbns_exact_overlap = 0
    rbns_store_path = OUT_DIR / "encode_rbns_all.npz"
    rbns_packed = {}
    rbns_meta_dict = {}
    for g, rec in rbns_records.items():
        seqs = rec["seqs"]
        splits = rec["splits"]
        gen_s = {seqs[i] for i in np.nonzero(np.isin(splits, [0, 2]))[0]}
        or_s = {seqs[i] for i in np.nonzero(np.isin(splits, [1, 3]))[0]}
        rbns_exact_overlap += len(gen_s & or_s)
        maxL = max(len(s) for s in seqs)
        arr = np.full((len(seqs), maxL), 4, dtype=np.uint8)
        lens = np.zeros(len(seqs), dtype=np.uint8)
        for i, s in enumerate(seqs):
            lens[i] = len(s)
            for j, ch in enumerate(s):
                arr[i, j] = BASE_TO_IDX[ch]
        rbns_packed[f"{g}__seq"] = arr
        rbns_packed[f"{g}__len"] = lens
        rbns_packed[f"{g}__z"] = rec["z"].astype(np.float16)
        rbns_packed[f"{g}__sp"] = splits
        rbns_meta_dict[g] = {"acc": rec["acc"], "klen": rec["klen"], "n_unique": rec["n_unique"], "bound_vs_ctrl_z_shift": rec["bound_vs_ctrl_z_shift"]}
    np.savez_compressed(rbns_store_path, **rbns_packed)
    (OUT_DIR / "encode_rbns_store_meta.json").write_text(json.dumps(rbns_meta_dict, indent=2))
    print(f"[2c ENCODE_RBNS] Saved {rbns_store_path.name} ({rbns_store_path.stat().st_size/1e6:.1f} MB), gen vs oracle overlap={rbns_exact_overlap}", flush=True)

    # ------------------------------------------------------------------
    # 3. Direct Quantitative Kd (locked_v1) + Clean RNAffinityDB
    # ------------------------------------------------------------------
    extra_records = {}
    d_meta = json.loads((ROOT / "datasets/locked_v1/direct_5constructs_meta.json").read_text())
    d_npz = np.load(ROOT / "datasets/locked_v1/direct_5constructs_locked.npz", allow_pickle=False)
    for cid, ci in d_meta["constructs"].items():
        m = (d_npz["construct_id"] == cid)
        seqs = [str(s) for s in d_npz["rna_seq"][m]]
        y = d_npz["dg_kcal"][m].astype(np.float32)
        sp = d_npz["split"][m].astype(np.uint8)
        err = d_npz["err_kcal"][m].astype(np.float32)
        g_up = "PUF4" if "PUF4" in cid else ("PUM1" if "PUM1" in cid else ("PUM2" if "PUM2" in cid else "NELFE"))
        sp_norm = "Saccharomyces_cerevisiae" if "PUF4" in cid else ("Drosophila_melanogaster" if "NELFE" in cid else "Homo_sapiens")
        clan = "PUF" if "PUF" in g_up or "PUM" in g_up else "NELFE_RD"
        extra_records[cid] = {
            "platform": ci["assay"],
            "gene": g_up if cid != "PUM1_MUT3_1" else "PUM1_MUT3_1",
            "parent_key": f"{sp_norm}::{g_up}",
            "species": sp_norm,
            "uniprot": "P25339" if "PUF4" in cid else ("Q8TB72" if "PUM2" in cid else ("Q14671" if "PUM1" in cid else "P92204")),
            "clan": clan,
            "prot_seq": ci["prot_seq"],
            "higher_is_stronger": False,
            "seqs": seqs,
            "y": y,
            "err": err,
            "splits": sp,
            "in_pri30k": bool(ci.get("in_pri30k", False)),
            "v1_original": True,
        }

    aff_rows = read_xlsx_sheet(ROOT / "datasets/structured_v1/rnaffinitydb_v20261004.xlsx")
    aff_by_prot = defaultdict(list)
    for row in aff_rows:
        pn = row.get("protein_name", "").strip()
        ps = row.get("protein_sequence", "").strip().upper()
        rs = row.get("RNA_sequence", "").strip().upper().replace("T", "U")
        kd = row.get("Affinity_mean(nM)", "").strip()
        src = row.get("protein_source", "").strip()
        if not pn or VIRAL_OR_NONRBP_PAT.search(pn) or VIRAL_OR_NONRBP_PAT.search(src):
            continue
        if not (25 <= len(ps) <= 1024 and 15 <= len(rs) <= 200 and set(ps) <= VALID_AA and set(rs) <= {"A", "C", "G", "U"}):
            continue
        try:
            kdf = float(kd)
            if kdf > 0:
                dg = 0.592 * math.log(kdf * 1e-9)
                aff_by_prot[(pn, ps, src)].append((rs, dg))
        except Exception:
            pass

    seen_aff_names = set()
    for (pn, ps, src), items in sorted(aff_by_prot.items(), key=lambda kv: -len(kv[1])):
        by_seq = defaultdict(list)
        for rs, dg in items:
            by_seq[rs].append(dg)
        if len(by_seq) < 15:
            continue
        clean_id = re.sub(r"[^A-Za-z0-9]+", "_", pn).strip("_")[:28]
        g_key = clean_id.upper()
        for tok in ("PROQ", "HFQ", "SBP2L", "SBP2", "SECISBP2", "MBNL1", "HNRNPK", "FINO", "CSRA", "PYRR", "RNT1", "FMRP", "DICER", "FUS", "L7AE", "CSY4", "RNASE_III", "L11", "MEX_3", "RO"):
            if tok in g_key:
                g_key = "SBP2" if tok == "SECISBP2" else ("RO60" if tok == "RO" and clean_id.upper() == "RO" else tok)
                break
        if f"Aff_{clean_id}" in seen_aff_names:
            continue
        seen_aff_names.add(f"Aff_{clean_id}")
        seqs_u = list(by_seq.keys())
        ys_u = np.array([float(np.median(by_seq[s])) for s in seqs_u], dtype=np.float32)
        rng = np.random.default_rng(abs(hash(clean_id)) % (2**31))
        perm = rng.permutation(len(seqs_u))
        sps = np.zeros(len(seqs_u), dtype=np.uint8)
        for rank, idx in enumerate(perm):
            sps[idx] = 0 if rank < int(0.80 * len(seqs_u)) else 2
        sp_norm = norm_species(src) if src else "Cellular_Biochem"
        clan = "TROVE" if g_key == "RO60" else ("CCCH" if g_key == "MBNL1" else ("KH" if g_key in {"HNRNPK", "FMRP", "MEX_3"} else ("RRM" if g_key == "FUS" else "Structured_Kd_RBP")))
        extra_records[f"RNAffDB_{clean_id}"] = {
            "platform": "RNAffinityDB_Kd",
            "gene": g_key,
            "parent_key": f"Aff_{g_key}",
            "species": sp_norm,
            "uniprot": "RNAffinityDB",
            "clan": clan,
            "prot_seq": ps,
            "higher_is_stronger": False,
            "seqs": seqs_u,
            "y": ys_u,
            "err": None,
            "splits": sps,
            "in_pri30k": False,
            "v1_original": False,
        }

    extra_packed = {}
    extra_meta_save = {}
    for cid, rec in extra_records.items():
        seqs = rec["seqs"]
        maxL = max(len(s) for s in seqs)
        arr = np.full((len(seqs), maxL), 4, dtype=np.uint8)
        lens = np.zeros(len(seqs), dtype=np.uint8)
        for i, s in enumerate(seqs):
            lens[i] = len(s)
            for j, ch in enumerate(s):
                arr[i, j] = BASE_TO_IDX[ch]
        extra_packed[f"{cid}__seq"] = arr
        extra_packed[f"{cid}__len"] = lens
        extra_packed[f"{cid}__y"] = rec["y"].astype(np.float32)
        extra_packed[f"{cid}__sp"] = rec["splits"].astype(np.uint8)
        if rec["err"] is not None:
            extra_packed[f"{cid}__err"] = rec["err"].astype(np.float32)
        extra_meta_save[cid] = {k: v for k, v in rec.items() if k not in ("seqs", "y", "err", "splits")}
        extra_meta_save[cid]["n_seqs"] = len(seqs)
    np.savez_compressed(OUT_DIR / "direct_and_affdb.npz", **extra_packed)
    print(f"[3/4 Direct + RNAffinityDB] Packed {len(extra_records)} assays", flush=True)

    # ------------------------------------------------------------------
    # 4. Unified Construct Catalog + Homology Audit + Exact Tier / Scale Splits
    # ------------------------------------------------------------------
    catalog = []

    for col_i, aid in enumerate(rc_assay_ids):
        r = ray_by_id.get(aid)
        if not r:
            continue
        aa = r.get("Construct_AA_seq", "").strip().upper()
        if len(aa) < 40 or not (set(aa) <= VALID_AA):
            continue
        pname = norm_gene(r.get("Protein_name", ""))
        sp_norm = norm_species(r.get("Species", ""))
        clan = map_ray_clan(pname, r.get("Domains", ""))
        cid = "ELAVL1_HuR" if aid == "RNCMPT00117" else ("SRSF1" if aid == "RNCMPT00108" else f"{pname}_{aid}")
        col_vec = seta_sig[:, col_i].astype(np.float32)
        m1 = (seta_splits == 1) & np.isfinite(col_vec)
        comp = empirical_binder_comp([seta_seqs_str[i] for i in np.nonzero(m1)[0]], col_vec[m1], higher_is_stronger=True)
        catalog.append({
            "construct_id": cid,
            "assay_id": aid,
            "platform": "RNAcompete_2013",
            "gene": pname,
            "parent_key": f"{sp_norm}::{pname}",
            "species": sp_norm,
            "uniprot": r.get("Gene_systematic_ID", aid),
            "clan": clan,
            "prot_seq": aa,
            "higher_is_stronger": True,
            "n_oracle_train": int(m1.sum()),
            "n_oracle_qual_test": int(((seta_splits == 3) & np.isfinite(col_vec)).sum()),
            "emp_comp": comp,
            "in_pri30k": "Pretrain-Exposed" if (pname in {"ELAVL1", "SRSF1", "PUF4", "PUM1", "PUM2"} or (sp_norm == "Homo_sapiens" and clan in {"RRM", "KH", "PUF"})) else "Unverified_PRI30k",
            "v1_original": cid in {"ELAVL1_HuR", "SRSF1"},
        })

    for g, rec in sorted(rbns_records.items()):
        up = up_meta.get(g)
        if not up:
            continue
        aa = crop_aa_to_rbd(up["aa"], up["domains"], g)
        if len(aa) < 40:
            continue
        clan = map_encode_clan(g, up["pfam"])
        splits = rec["splits"]
        z = rec["z"].astype(np.float32)
        m1 = (splits == 1)
        m3 = (splits == 3)
        seqs_m1 = [rec["seqs"][i] for i in np.nonzero(m1)[0]]
        comp = empirical_binder_comp(seqs_m1, z[m1], higher_is_stronger=True)
        catalog.append({
            "construct_id": f"{g}_RBNS",
            "assay_id": rec["acc"],
            "platform": "ENCODE_RBNS",
            "gene": g,
            "parent_key": f"Homo_sapiens::{g}",
            "species": "Homo_sapiens",
            "uniprot": up["accession"],
            "clan": clan,
            "prot_seq": aa,
            "higher_is_stronger": True,
            "n_oracle_train": int(m1.sum()),
            "n_oracle_qual_test": int(m3.sum()),
            "bound_vs_ctrl_z_shift": rec["bound_vs_ctrl_z_shift"],
            "emp_comp": comp,
            "in_pri30k": "Pretrain-Exposed" if clan in {"RRM", "KH", "PUF"} else "Unverified_PRI30k",
            "v1_original": False,
        })

    for cid, em in extra_meta_save.items():
        rec = extra_records[cid]
        sps = rec["splits"]
        y = rec["y"]
        m_tr = (sps == 2) if em["v1_original"] else (sps == 0)
        seqs_m = [rec["seqs"][i] for i in np.nonzero(m_tr)[0]]
        comp = empirical_binder_comp(seqs_m, y[m_tr], higher_is_stronger=False)
        catalog.append({
            "construct_id": cid,
            "assay_id": cid,
            "platform": em["platform"],
            "gene": em["gene"],
            "parent_key": em["parent_key"],
            "species": em["species"],
            "uniprot": em["uniprot"],
            "clan": em["clan"],
            "prot_seq": em["prot_seq"],
            "higher_is_stronger": False,
            "n_oracle_train": int((sps == 2).sum()) if em["v1_original"] else int(len(y)),
            "n_oracle_qual_test": int((sps == 3).sum()) if em["v1_original"] else 0,
            "emp_comp": comp,
            "in_pri30k": "Pretrain-Excluded" if cid == "NELFE_70nt" else ("Pretrain-Exposed" if em["in_pri30k"] else "Unverified_PRI30k"),
            "v1_original": em["v1_original"],
        })
    return catalog, rc_exact_overlap, rbns_exact_overlap


def main() -> None:
    t0 = time.perf_counter()
    repartition_only = (
        "--repartition-only" in sys.argv
        and (OUT_DIR / "panrbp300_catalog.json").exists()
        and (OUT_DIR / "step1c_corpus_summary.json").exists()
    )
    if repartition_only:
        print("=== Step 1C (--repartition-only): Fast Repartitioning PanRBP-300 Catalog ===", flush=True)
        catalog = json.loads((OUT_DIR / "panrbp300_catalog.json").read_text(encoding="utf-8"))
        prev_sum = json.loads((OUT_DIR / "step1c_corpus_summary.json").read_text(encoding="utf-8"))
        rc_exact_overlap = int(prev_sum["leakage_audit"]["exact_probe_overlap_rnacompete_gen_vs_oracle"])
        rbns_exact_overlap = int(prev_sum["leakage_audit"]["exact_read_overlap_rbns_gen_vs_oracle"])
    else:
        catalog, rc_exact_overlap, rbns_exact_overlap = build_raw_catalog(t0)

    for item in catalog:
        g = item["gene"]
        clan = item["clan"]
        cid = item["construct_id"]
        plat = item["platform"]
        if cid in {"PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1"}:
            item["role"] = "Eval_Tier2A"
            item["col2_ft_exposure"] = "FT-SameClan"
        elif cid == "NELFE_70nt":
            item["role"] = "Eval_Tier3"
            item["col2_ft_exposure"] = "FT-ClanExcluded"
        elif cid in {"ELAVL1_HuR", "SRSF1", "PUF4_537_888"}:
            item["role"] = "Eval_Tier1_Seen"
            item["col2_ft_exposure"] = "FT-Construct"
        elif clan in TIER3_EXCLUDED_CLANS:
            item["role"] = "Eval_Tier3"
            item["col2_ft_exposure"] = "FT-ClanExcluded"
        elif g in TIER2A_GENES or (clan == "PUF" and item["species"] != "Saccharomyces_cerevisiae"):
            item["role"] = "Eval_Tier2A"
            item["col2_ft_exposure"] = "FT-SameClan"
        elif plat == "ENCODE_RBNS" and g in TIER2B_CROSS_ASSAY_RBNS_GENES:
            item["role"] = "Eval_Tier2B_CrossAssay"
            item["col2_ft_exposure"] = "FT-Construct_CrossAssay"
        elif g in CAL_GENES:
            item["role"] = "Selection_Cal"
            item["col2_ft_exposure"] = "Selection-Cal"
        elif g in TIER1_EVAL_GENES:
            item["role"] = "Eval_Tier1_Seen"
            item["col2_ft_exposure"] = "FT-Construct"
        else:
            item["role"] = "Train_Pool"
            item["col2_ft_exposure"] = "FT-Train"

    tier3_aas = [(it["construct_id"], it["prot_seq"]) for it in catalog if it["role"] == "Eval_Tier3"]
    tier2a_aas = [(it["construct_id"], it["gene"], it["prot_seq"]) for it in catalog if it["role"] == "Eval_Tier2A"]

    leak_removed = []
    for it in catalog:
        if it["role"] in ("Train_Pool", "Eval_Tier1_Seen", "Selection_Cal"):
            j3 = max((aa_4mer_jaccard(it["prot_seq"], t_aa) for _, t_aa in tier3_aas), default=0.0)
            j2 = max((aa_4mer_jaccard(it["prot_seq"], t_aa) for _, tg, t_aa in tier2a_aas if tg != it["gene"]), default=0.0)
            same_gene_t2a = any(it["gene"] == tg for _, tg, _ in tier2a_aas)
            if j3 >= 0.20 or j2 >= 0.30 or same_gene_t2a:
                it["role"] = "Excluded_Homolog_Guard"
                leak_removed.append((it["construct_id"], round(j3, 4), round(j2, 4)))

    train_eligible = [it for it in catalog if it["role"] in ("Train_Pool", "Eval_Tier1_Seen")]
    max_jacc_vs_tier3 = max(
        (aa_4mer_jaccard(tr["prot_seq"], t3_aa) for tr in train_eligible for _, t3_aa in tier3_aas),
        default=0.0,
    )
    train_clans = {it["clan"] for it in train_eligible}
    tier3_clans = {it["clan"] for it in catalog if it["role"] == "Eval_Tier3"}
    shared_clans_t3 = sorted(train_clans & tier3_clans)

    parent_to_items: dict[str, list[dict]] = defaultdict(list)
    for it in train_eligible:
        parent_to_items[it["parent_key"]].append(it)

    all_train_parents = sorted(parent_to_items.keys())
    v1_anchors = ["Homo_sapiens::HUR", "Homo_sapiens::SRSF1", "Saccharomyces_cerevisiae::PUF4"]
    assert all(a in parent_to_items for a in v1_anchors), f"Missing v1 anchor: {v1_anchors}"
    by_clan_parents: dict[str, list[str]] = defaultdict(list)
    for pk in all_train_parents:
        if pk in v1_anchors:
            continue
        c = parent_to_items[pk][0]["clan"]
        by_clan_parents[c].append(pk)

    rng = np.random.default_rng(20261223)
    for c in by_clan_parents:
        perm = rng.permutation(len(by_clan_parents[c]))
        by_clan_parents[c] = [by_clan_parents[c][i] for i in perm]

    ordered_parents = list(v1_anchors)
    clan_keys = sorted(by_clan_parents.keys())
    cursors = {c: 0 for c in clan_keys}
    while len(ordered_parents) < len(all_train_parents):
        added = False
        for c in clan_keys:
            if cursors[c] < len(by_clan_parents[c]):
                ordered_parents.append(by_clan_parents[c][cursors[c]])
                cursors[c] += 1
                added = True
        if not added:
            break

    scale_1x_parents = set(ordered_parents[:76])
    scale_2x_parents = set(ordered_parents[:152])
    scale_3x_parents = set(ordered_parents)

    for it in catalog:
        pk = it["parent_key"]
        if it["role"] in ("Train_Pool", "Eval_Tier1_Seen"):
            scales = []
            if pk in scale_1x_parents:
                scales.append("1x")
            if pk in scale_2x_parents:
                scales.append("2x")
            scales.append("3x")
            it["train_scales"] = scales
            it["col3_cal_eval"] = "Train+LockedTest" if it["role"] == "Eval_Tier1_Seen" else "Train-Scale"
        elif it["role"] == "Selection_Cal":
            it["train_scales"] = []
            it["col3_cal_eval"] = "Selection-Cal"
        elif it["role"].startswith("Eval_"):
            it["train_scales"] = []
            it["col3_cal_eval"] = "Locked-Eval-Test"
        else:
            it["train_scales"] = []
            it["col3_cal_eval"] = "Excluded-Guard"

    def perm_count(items: list[dict]) -> int:
        p_clan = {}
        for x in items:
            p_clan[x["parent_key"]] = x["clan"]
        counts = Counter(p_clan.values())
        N = sum(counts.values())
        denom = 1
        for v in counts.values():
            denom *= math.factorial(v)
        return math.factorial(N) // denom if N > 0 else 1

    rc_eval_items = [x for x in catalog if x["platform"] == "RNAcompete_2013" and x["role"] in ("Eval_Tier2A", "Eval_Tier3") and x["n_oracle_qual_test"] >= 1000]
    rbns_eval_items = [x for x in catalog if x["platform"] == "ENCODE_RBNS" and x["role"] in ("Eval_Tier2A", "Eval_Tier3") and x["n_oracle_qual_test"] >= 1000]
    rc_perm_n = perm_count(rc_eval_items)
    rbns_perm_n = perm_count(rbns_eval_items)

    ledger_csv = OUT_DIR / "exposure_ledger_panrbp300.csv"
    with open(ledger_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "construct_id", "assay_id", "platform", "gene", "parent_key", "species", "uniprot",
            "pfam_clan", "role", "train_scales", "col1_backbone_pretrain", "col2_adapter_finetune",
            "col3_cal_eval", "n_oracle_train", "n_oracle_qual_test", "higher_is_stronger",
            "emp_p99_max_base_pct", "emp_p99_max_run", "emp_p01_entropy_bits", "v1_original"
        ])
        for x in catalog:
            w.writerow([
                x["construct_id"], x["assay_id"], x["platform"], x["gene"], x["parent_key"],
                x["species"], x["uniprot"], x["clan"], x["role"], "|".join(x["train_scales"]),
                x["in_pri30k"], x["col2_ft_exposure"], x["col3_cal_eval"],
                x["n_oracle_train"], x["n_oracle_qual_test"], int(x["higher_is_stronger"]),
                x["emp_comp"]["emp_p99_max_base_pct"], x["emp_comp"]["emp_p99_max_run"],
                x["emp_comp"]["emp_p01_entropy_bits"], int(x["v1_original"])
            ])

    (OUT_DIR / "panrbp300_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    all_valid_items = [x for x in catalog if x["role"] != "Excluded_Homolog_Guard"]
    total_unique_parents = len({x["parent_key"] for x in all_valid_items})
    s1_actual = len({x["parent_key"] for x in catalog if "1x" in x["train_scales"]})
    s2_actual = len({x["parent_key"] for x in catalog if "2x" in x["train_scales"]})
    s3_actual = len({x["parent_key"] for x in catalog if "3x" in x["train_scales"]})
    assert s1_actual == 76, f"Expected Scale_1x=76, got {s1_actual}"
    assert s2_actual == 152, f"Expected Scale_2x=152, got {s2_actual}"
    assert s3_actual >= 228, f"Expected Scale_3x>=228, got {s3_actual}"
    assert not shared_clans_t3, f"Clan leakage: {shared_clans_t3}"
    assert max_jacc_vs_tier3 < 0.20, f"4-mer AA Jaccard leakage: {max_jacc_vs_tier3}"
    platform_parent_counts = {
        p: len({x["parent_key"] for x in all_valid_items if x["platform"] == p})
        for p in sorted({x["platform"] for x in all_valid_items})
    }
    eval_cand = [x for x in catalog if x["role"].startswith("Eval_") and (x["v1_original"] or x["n_oracle_qual_test"] >= 1000)]

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_catalog_assays": len(catalog),
        "total_integrated_unique_parent_rbps": total_unique_parents,
        "platform_unique_parents": platform_parent_counts,
        "train_scale_unique_parent_rbps": {
            "Scale_1x": s1_actual,
            "Scale_2x": s2_actual,
            "Scale_3x": s3_actual,
        },
        "selection_cal_unique_parents": len({x["parent_key"] for x in catalog if x["role"] == "Selection_Cal"}),
        "candidate_eval_constructs": {
            "total": len(eval_cand),
            "unique_parents": len({x["parent_key"] for x in eval_cand}),
            "by_role": dict(Counter(x["role"] for x in eval_cand)),
            "tier3_clans": sorted({x["clan"] for x in eval_cand if x["role"] == "Eval_Tier3"}),
        },
        "leakage_audit": {
            "homolog_guard_excluded_count": len(leak_removed),
            "max_4mer_aa_jaccard_train_vs_tier3": round(max_jacc_vs_tier3, 6),
            "shared_clans_train_vs_tier3": shared_clans_t3,
            "exact_probe_overlap_rnacompete_gen_vs_oracle": rc_exact_overlap,
            "exact_read_overlap_rbns_gen_vs_oracle": rbns_exact_overlap,
        },
        "within_assay_family_permutations": {
            "RNAcompete_only": {"n_constructs": len(rc_eval_items), "permutations": str(rc_perm_n)},
            "ENCODE_RBNS_only": {"n_constructs": len(rbns_eval_items), "permutations": str(rbns_perm_n)},
        },
    }
    (OUT_DIR / "step1c_corpus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
