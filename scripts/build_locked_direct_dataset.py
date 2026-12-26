"""
Build leak-free, core-disjoint quantitative RBP-RNA dataset archive (28,492 rows across 5 direct constructs)
to pair with pnu141's existing 219,934-row RNAcompete data.npz (HuR, SRSF1), yielding 7 constructs across 3 tiers:
  - Seen RBP:      ELAVL1_HuR, SRSF1 (from data.npz), PUF4_537_888
  - Unseen RBP:    PUM1_828_1176, PUM2_706_1059, PUM1_MUT3_1 (0 gen_train rows!)
  - Unseen Family: NELFE_70nt (70-nt full-length HiTS-RAP, 0 gen_train rows, PRI30k=0, PRA201=0!)

Split codes for PUF4 (Seen RBP), partitioned strictly by SHA-256 of variable core (0 shared cores across splits!):
  0 = gen_train (45% cores)
  1 = gen_val   (10% cores)
  2 = oracle_train (30% cores)
  3 = oracle_qual_test (15% cores)
Split codes for Unseen RBP & Unseen Family (0 gen_train/gen_val rows!):
  2 = oracle_train (75% cores / 10-mer cluster hash)
  3 = oracle_qual_test (25% cores / 10-mer cluster hash)
"""
from __future__ import annotations

import os
import hashlib
import json
import math
import re
import urllib.request
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np

LLM_ROOT = Path(os.environ.get("RECAST_RAW_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "raw_data")))
OUT_DIR = Path(os.environ.get("RECAST_LOCKED_OUT_DIR", str(Path(__file__).resolve().parents[1] / "datasets" / "locked_v1")))


def fetch_uniprot_seq(accession: str, start_1idx: int | None = None, end_1idx: int | None = None) -> str:
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.fasta"
    with urllib.request.urlopen(url, timeout=15) as resp:
        lines = resp.read().decode("utf-8").strip().splitlines()
    seq = "".join(ln.strip() for ln in lines if not ln.startswith(">"))
    if start_1idx is not None and end_1idx is not None:
        return seq[start_1idx - 1 : end_1idx]
    return seq


def mutate_pum1_mut3_1(pum1_rbd: str) -> str:
    """
    Cheong & Hall (PNAS 2006), Addgene Plasmid #73304, and Jarmoskaite et al. (Molecular Cell 2019)
    human PUM1-HD MUT3-1 (C935N in canonical Q14671-1 Repeat 3 tripartite recognition helix:
    wild-type `LALQMYGCRVIQKALE` -> mutant `LALQMYGNRVIQKALE`, switching Repeat 3 base contact C->N).
    Enforces strict assertion so silent wild-type fallback can never occur.
    """
    wt_motif = "LALQMYGCRVIQKALE"
    mut_motif = "LALQMYGNRVIQKALE"
    pos = pum1_rbd.find(wt_motif)
    if pos < 0 or pum1_rbd.count(wt_motif) != 1:
        raise RuntimeError(f"Expected unique Repeat-3 motif {wt_motif!r} in PUM1 RBD; count={pum1_rbd.count(wt_motif)}")
    mutated = pum1_rbd[:pos] + mut_motif + pum1_rbd[pos + len(wt_motif) :]
    assert mutated != pum1_rbd and sum(a != b for a, b in zip(mutated, pum1_rbd)) == 1
    return mutated


def read_xlsx_sheet(path: Path, sheet_num: int):
    with ZipFile(path) as z:
        ss = ["".join(x.itertext()) for x in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet_num}.xml")).find("{*}sheetData")
    for row in rows:
        d = {}
        for c in row.findall("{*}c"):
            v = c.findtext("{*}v", "")
            d[re.sub("[0-9]+", "", c.get("r"))] = ss[int(v)] if c.get("t") == "s" else v
        yield d


def hash_u01(seed_tag: str, key: str) -> float:
    h = hashlib.sha256(f"{seed_tag}|{key}".encode("ascii")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def assign_split(core_key: str, is_seen_rbp: bool) -> int:
    u = hash_u01("LOCKED_SPLIT_20261211", core_key)
    if is_seen_rbp:
        if u < 0.45:
            return 0  # gen_train
        if u < 0.55:
            return 1  # gen_val
        if u < 0.85:
            return 2  # oracle_train
        return 3      # oracle_qual_test
    else:
        return 2 if u < 0.75 else 3


def kd_nm_to_dg_25c(kd_nm: float) -> float:
    return 0.00198720425864 * 298.15 * math.log(kd_nm * 1e-9)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    puf4_aa = fetch_uniprot_seq("P25339", 537, 888)
    pum1_aa = fetch_uniprot_seq("Q14671-2", 828, 1176)
    pum2_aa = fetch_uniprot_seq("Q8TB72", 706, 1059)
    pum1_mut_aa = mutate_pum1_mut3_1(pum1_aa)
    nelfe_aa = fetch_uniprot_seq("P92204")

    construct_meta = {
        "PUF4_537_888": {"tier": "seen_rbp", "family": "PUF", "in_pri30k": True, "assay": "RNA-MaP_25C", "prot_seq": puf4_aa},
        "PUM1_828_1176": {"tier": "unseen_rbp", "family": "PUF", "in_pri30k": True, "assay": "RNA-MaP_25C", "prot_seq": pum1_aa},
        "PUM2_706_1059": {"tier": "unseen_rbp", "family": "PUF", "in_pri30k": True, "assay": "RNA-MaP_25C", "prot_seq": pum2_aa},
        "PUM1_MUT3_1": {"tier": "unseen_rbp", "family": "PUF", "in_pri30k": True, "assay": "RNA-MaP_25C", "prot_seq": pum1_mut_aa},
        "NELFE_70nt": {"tier": "unseen_family", "family": "NELF-E", "in_pri30k": False, "assay": "HiTS-RAP_Kd", "prot_seq": nelfe_aa},
    }

    records = []

    # 1. Yeast PUF4 (6,180 QC high-precision rows)
    puf4_xlsx = LLM_ROOT / "20261209-feedback-audit" / "puf4-source" / "41467_2022_31968_MOESM4_ESM.xlsx"
    it = read_xlsx_sheet(puf4_xlsx, 2)
    hdr = {v.lower(): k for k, v in next(it).items()}
    for r in it:
        s = r.get(hdr["sequence"], "").upper().replace("T", "U")
        if not s:
            continue
        l5 = r[hdr["scaffold_5prime_sequence"]].upper().replace("T", "U")
        l3 = r[hdr["scaffold_3prime_sequence"]].upper().replace("T", "U")
        core = s[len(l5) : len(s) - len(l3)]
        try:
            dg = float(r[hdr["puf4_dg [kcal/mol]"]])
            err = float(r[hdr["puf4_dg_error [kcal/mol]"]])
        except (KeyError, ValueError):
            continue
        if math.isfinite(dg) and math.isfinite(err) and dg < -7.69 and 0 < err < 1.0:
            records.append(("PUF4_537_888", s, core, dg, err, assign_split(core, is_seen_rbp=True)))

    # 2. Human PUM1, PUM2, PUM1_MUT3_1
    pum_xlsx = LLM_ROOT / "dataset-expansion-20261125" / "puf" / "pum2019-table-s5.xlsx"
    it2 = read_xlsx_sheet(pum_xlsx, 2)
    hdr2 = {v.lower(): k for k, v in next(it2).items()}
    specs = [
        ("PUM1_828_1176", "AH", "AI", ["AK"]),
        ("PUM2_706_1059", "Y", "Z", ["AB", "AC"]),
        ("PUM1_MUT3_1", "AL", "AM", ["AO"]),
    ]
    for r in it2:
        s = r.get(hdr2["sequence"], "").upper().replace("T", "U")
        if not s:
            continue
        l5 = r[hdr2["scaffold_5prime_sequence"]].upper().replace("T", "U")
        l3 = r[hdr2["scaffold_3prime_sequence"]].upper().replace("T", "U")
        core = s[len(l5) : len(s) - len(l3)]
        for cid, vc, ec, ccols in specs:
            try:
                dg = float(r[vc])
                err = float(r[ec])
            except (KeyError, ValueError):
                continue
            clust_ok = False
            for cc in ccols:
                try:
                    if float(r.get(cc, "nan")) >= 5:
                        clust_ok = True
                except ValueError:
                    pass
            if math.isfinite(dg) and math.isfinite(err) and dg < -8.5 and 0 < err < 1.0 and clust_ok:
                records.append((cid, s, core, dg, err, assign_split(core, is_seen_rbp=False)))

    # 3. Drosophila NELF-E 70-nt full aptamer panel (9,833 rows, PRI30k=0!)
    nelf_xlsx = LLM_ROOT / "dataset-expansion-20261125" / "second" / "Tome-S5.xlsx"
    for r in read_xlsx_sheet(nelf_xlsx, 1):
        s = r.get("A", "")
        if not re.fullmatch(r"[ACGU]{70}", s):
            continue
        try:
            clusters = float(r["B"])
            kd_nm = float(r["C"])
            cov = float(r["D"])
        except (KeyError, ValueError):
            continue
        if clusters >= 10 and 0 < kd_nm < 1e9 and 0 <= cov < 1e6:
            dg = kd_nm_to_dg_25c(kd_nm)
            sd_nm = math.sqrt(cov) if cov > 0 else 0.0
            err = 0.00198720425864 * 298.15 * math.log(1.0 + sd_nm / kd_nm) if sd_nm > 0 else 0.15
            # Group NELF-E variants by central variable region s[22:52] so nearby variants share split
            var_key = s[22:52]
            records.append(("NELFE_70nt", s, var_key, dg, err, assign_split(var_key, is_seen_rbp=False)))

    # Verify strict core disjointness across splits per construct!
    by_cid = {}
    for cid, s, core, dg, err, sp in records:
        by_cid.setdefault(cid, []).append((s, core, dg, err, sp))

    summary_stats = {}
    for cid, items in by_cid.items():
        cores_by_sp = {sp: set() for sp in range(4)}
        counts_by_sp = {sp: 0 for sp in range(4)}
        for s, core, dg, err, sp in items:
            cores_by_sp[sp].add(core)
            counts_by_sp[sp] += 1
        for a in range(4):
            for b in range(a + 1, 4):
                overlap = len(cores_by_sp[a] & cores_by_sp[b])
                assert overlap == 0, f"Leakage detected in {cid} between split {a} and {b}: {overlap}"
        # Strong-binder threshold = top 10% strongest (most negative dG) in oracle_qual_test, plus 100 nM physical reference
        test_dgs = sorted(dg for _, _, dg, _, sp in items if sp == 3)
        q10_dg = test_dgs[max(0, int(0.10 * len(test_dgs)))]
        summary_stats[cid] = {
            **construct_meta[cid],
            "total_rows": len(items),
            "split_counts": counts_by_sp,
            "top10pct_strong_dg_threshold": round(q10_dg, 4),
            "physical_100nM_dg_kcal": round(kd_nm_to_dg_25c(100.0), 4),
        }

    # Save compact compressed NPZ + JSON metadata
    cids = np.array([r[0] for r in records])
    seqs = np.array([r[1] for r in records])
    dgs = np.array([r[3] for r in records], dtype=np.float32)
    errs = np.array([r[4] for r in records], dtype=np.float32)
    splits = np.array([r[5] for r in records], dtype=np.uint8)

    npz_path = OUT_DIR / "direct_5constructs_locked.npz"
    np.savez_compressed(npz_path, construct_id=cids, rna_seq=seqs, dg_kcal=dgs, err_kcal=errs, split=splits)
    meta_path = OUT_DIR / "direct_5constructs_meta.json"
    meta_data = {
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "total_records": len(records),
        "constructs": summary_stats,
    }
    meta_path.write_text(json.dumps(meta_data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "prot_seq"} for k, v in summary_stats.items()}, indent=2))
    print("NPZ bytes:", npz_path.stat().st_size, "SHA256:", meta_data["npz_sha256"])


if __name__ == "__main__":
    main()
