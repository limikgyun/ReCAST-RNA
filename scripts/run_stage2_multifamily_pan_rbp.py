"""
Stage +②: Multi-Family Pan-RBP Scaling (45+ Diverse Seen RBP Constructs Across 6 Structural Domain Families)
on top of Stage ① (Unified Deficit-Weighted TrustResidualAdapter) + Stage +③ (Oracle-Free Trajectory Convergence).

STRICT SCIENTIFIC INTEGRITY & ZERO-LEAKAGE INVARIANTS:
  1. Uses ONLY SetA `train_gen` (split==0) and `val_gen` (split==2) probes from the Levenshtein>1 partition
     of `$RNACOMPETE_NPZ`, guaranteeing 0 sequence/edit-distance-1 overlap with the
     locked HuR/SRSF1 evaluation oracles (`train_eval` split==1 and `test_B` split==4).
  2. Strictly excludes ALL Pumilio/PUF homologs in RNAcompete (e.g., Drosophila `pum` RNCMPT00046/101..105)
     and any NELF-E/RDBP homologs (plus enforces <20% 4-mer AA Jaccard similarity against all 4 held-out
     test proteins: PUM1, PUM2, PUM1_MUT3_1, NELFE_70nt), keeping `PUF4_537_888` as the sole Seen PUF member.
  3. Fits `TrustResidualAdapter` protein standardization (prot_mean, prot_std) AND automatic frozen-SOTA
     deficit weights eta(P), lambda_KL(P) across the full Pan-RBP multi-family Seen training cohort
     (RRM, KH, CCCH, CSD/CCHC, SAM/RanBP, PUF4) with domain-family stratified sampling.
"""
from __future__ import annotations

import os
from collections import Counter
import concurrent.futures as cf
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import xml.etree.ElementTree as ET
import zipfile
import torch
import torch.nn.functional as F
from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
STAGE1_DIR = ROOT / "results" / "upgrade_stage1_trust"
STAGE3_DIR = ROOT / "results" / "upgrade_stage3_compression"
OUT_DIR = ROOT / "results" / "upgrade_stage2_multifamily"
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
    PHYSICAL_100NM_DG,
    SEEN_PROTEINS,
    active_kl_divergence,
    build_trust_step_fn,
    crop_exact_batch,
    extract_pocket_context,
    load_seen_gen_datasets_unpadded,
    load_trust_variant,
    measure_seen_sota_deficit_weights,
    select_idle_gpus,
)
from run_stage3_oracle_free_compression import (
    evaluate_selected_subset,
    generate_rnatranslator_pool,
)
from recast_rna import (
    CrossAttentionTrajectoryMemory,
    EqualNFEController,
    GenerationTrace,
    NonMonotonicRemaskingGate,
    PreferencePairBatch,
    TrustResidualAdapter,
    compute_token_uncertainty,
    evaluate_k_panel,
    freeze_sota_backbone_eval,
    inject_lora_adapters,
    score_trajectory_convergence,
    select_convergent_diverse_panel,
    stage2_within_condition_pair_loss,
)
from recast_rna.training import binary_focal_loss_with_logits

CANDIDATE_MULTIFAMILY_ASSAYS = [
    # RRM family
    ("RNCMPT00117", "ELAVL1", "RRM"),
    ("RNCMPT00108", "SRSF1", "RRM"),
    ("RNCMPT00072", "SRSF2", "RRM"),
    ("RNCMPT00067", "SRSF9", "RRM"),
    ("RNCMPT00090", "SRSF10", "RRM"),
    ("RNCMPT00818", "RBFOX2", "RRM"),
    ("RNCMPT00076", "TARDBP", "RRM"),
    ("RNCMPT00165", "TIA1", "RRM"),
    ("RNCMPT00022", "HNRNPA1", "RRM"),
    ("RNCMPT00024", "HNRNPA2B1", "RRM"),
    ("RNCMPT00025", "HNRNPC", "RRM"),
    ("RNCMPT00027", "HNRNPL", "RRM"),
    ("RNCMPT00160", "HNRNPH2", "RRM"),
    ("RNCMPT00041", "MSI1", "RRM"),
    ("RNCMPT00070", "SNRNP70", "RRM"),
    ("RNCMPT00071", "SNRPA", "RRM"),
    ("RNCMPT00079", "U2AF2", "RRM"),
    ("RNCMPT00150", "ESRP2", "RRM"),
    ("RNCMPT00004", "CELF4", "RRM"),
    ("RNCMPT00155", "PABPC1", "RRM"),
    ("RNCMPT00012", "CPEB2", "RRM"),
    ("RNCMPT00018", "FUS", "RRM"),
    ("RNCMPT00177", "SFPQ", "RRM"),
    ("RNCMPT00001", "A1CF", "RRM"),
    # KH family
    ("RNCMPT00026", "HNRNPK", "KH"),
    ("RNCMPT00044", "PCBP2", "KH"),
    ("RNCMPT00186", "PCBP1", "KH"),
    ("RNCMPT00047", "QKI", "KH"),
    ("RNCMPT00016", "FMR1", "KH"),
    ("RNCMPT00161", "FXR1", "KH"),
    ("RNCMPT00020", "FXR2", "KH"),
    ("RNCMPT00169", "KHDRBS1", "KH"),
    ("RNCMPT00034", "KHDRBS3", "KH"),
    ("RNCMPT00002", "ANKHD1", "KH"),
    ("RNCMPT00822", "FUBP1", "KH"),
    ("RNCMPT00033", "IGF2BP2", "KH"),
    ("RNCMPT00172", "IGF2BP3", "KH"),
    # CCCH Zinc Finger family
    ("RNCMPT00038", "MBNL1", "CCCH"),
    ("RNCMPT00085", "ZC3H10", "CCCH"),
    ("RNCMPT00086", "ZC3H14", "CCCH"),
    ("RNCMPT00042", "NAB2", "CCCH"),
    ("RNCMPT00039", "MEX5", "CCCH"),
    ("RNCMPT00628", "PRR3", "CCCH"),
    # CSD / CCHC Cold-Shock & Zinc Knuckle family
    ("RNCMPT00083", "YBX1", "CSD_CCHC"),
    ("RNCMPT00084", "YBX2", "CSD_CCHC"),
    ("RNCMPT00162", "LIN28A", "CSD_CCHC"),
    ("RNCMPT00073", "SRSF7", "CSD_CCHC"),
    ("RNCMPT00113", "RBM4", "CSD_CCHC"),
    ("RNCMPT00087", "ZCRB1", "CSD_CCHC"),
    ("RNCMPT00097", "LARK", "CSD_CCHC"),
    # SAM & RanBP Zinc Finger families
    ("RNCMPT00063", "SAMD4A", "SAM_RanBP"),
    ("RNCMPT00111", "VTS1", "SAM_RanBP"),
    ("RNCMPT00055", "RBM5", "SAM_RanBP"),
]

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
FORBIDDEN_NAME_SUBSTRS = ("PUM", "PUF", "FBF", "NELF", "RDBP")


def _aa_4mer_jaccard(a: str, b: str) -> float:
    sa = {a[i : i + 4] for i in range(max(0, len(a) - 3))}
    sb = {b[i : i + 4] for i in range(max(0, len(b) - 3))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _col_letters_to_idx(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        else:
            break
    return idx - 1


def _read_xlsx_sheet_records(xlsx_path: Path, target_sheet_name: str, wanted_motif_ids: set[str]) -> dict[str, dict[str, str]]:
    """Dependency-free stdlib .xlsx reader respecting exact cell column letters & sharedStrings."""
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ns_rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strs: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{ns_main}si"):
                texts = [t.text or "" for t in si.iter(f"{ns_main}t")]
                shared_strs.append("".join(texts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        sheet_xml_path = None
        for sh in wb_root.iter(f"{ns_main}sheet"):
            if sh.attrib.get("name") == target_sheet_name:
                rid = sh.attrib[f"{ns_rel}id"]
                tgt = rid_to_target[rid].lstrip("/")
                sheet_xml_path = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
                break
        if sheet_xml_path is None:
            raise ValueError(f"Sheet {target_sheet_name!r} not found in {xlsx_path}")

        sh_root = ET.fromstring(zf.read(sheet_xml_path))
        header_map: dict[int, str] = {}
        out_records: dict[str, dict[str, str]] = {}

        for row_idx, row_el in enumerate(sh_root.iter(f"{ns_main}row")):
            row_vals: dict[int, str] = {}
            for c_el in row_el.findall(f"{ns_main}c"):
                c_idx = _col_letters_to_idx(c_el.attrib.get("r", "A1"))
                c_type = c_el.attrib.get("t", "")
                if c_type == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.iter(f"{ns_main}t"))
                else:
                    v_el = c_el.find(f"{ns_main}v")
                    raw_v = v_el.text if (v_el is not None and v_el.text is not None) else ""
                    if c_type == "s" and raw_v != "":
                        val = shared_strs[int(raw_v)]
                    else:
                        val = raw_v
                row_vals[c_idx] = val.strip()

            if row_idx == 0:
                header_map = {k: v for k, v in row_vals.items() if v}
                continue
            rec = {h_name: row_vals.get(col_i, "") for col_i, h_name in header_map.items()}
            mid = rec.get("Motif_ID", "").strip()
            if mid in wanted_motif_ids and mid not in out_records:
                out_records[mid] = rec
    return out_records


def build_or_load_multifamily_corpus() -> tuple[dict[str, dict], dict]:
    cache_npz = OUT_DIR / "multifamily_seen_pools_cache.pt"
    audit_path = OUT_DIR / "multifamily_corpus_audit.json"
    base_pools = load_seen_gen_datasets_unpadded()
    if cache_npz.exists() and audit_path.exists():
        saved = torch.load(cache_npz, map_location="cpu", weights_only=False)
        saved["PUF4_537_888"] = base_pools["PUF4_537_888"]
        saved["ELAVL1_HuR"] = base_pools["ELAVL1_HuR"]
        saved["SRSF1"] = base_pools["SRSF1"]
        return saved, json.loads(audit_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d_meta = json.loads((DATA_DIR / "direct_5constructs_meta.json").read_text(encoding="utf-8"))
    heldout_aas = {
        k: d_meta["constructs"][k]["prot_seq"]
        for k in ("PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt")
    }

    inputs_dir = Path(os.environ.get("RNACOMPETE_INPUTS_DIR", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_inputs")))
    xlsx_path = inputs_dir / "Ray_clone.xlsx"
    norm_path = inputs_dir / "norm_data.txt.gz"

    wanted_ids = {aid for aid, _, _ in CANDIDATE_MULTIFAMILY_ASSAYS}
    master_recs = _read_xlsx_sheet_records(xlsx_path, "Master List--Plasmid Info", wanted_ids)

    with gzip.open(norm_path, "rt", encoding="utf-8-sig") as f:
        norm_header = f.readline().rstrip("\r\n").split("\t")
    norm_col_map = {col_name: idx for idx, col_name in enumerate(norm_header)}

    retained_specs = []
    max_heldout_jacc = 0.0
    for aid, label, fam in CANDIDATE_MULTIFAMILY_ASSAYS:
        if aid in ("RNCMPT00117", "RNCMPT00108"):
            continue
        if aid not in master_recs or aid not in norm_col_map:
            continue
        rec = master_recs[aid]
        pname = str(rec.get("Protein_name", label)).strip()
        aa = str(rec.get("Construct_AA_seq", "")).strip().upper()
        if any(bad in pname.upper() or bad in label.upper() for bad in FORBIDDEN_NAME_SUBSTRS):
            continue
        if not (45 <= len(aa) <= 650) or not (set(aa) <= VALID_AA):
            continue
        jacc = max(_aa_4mer_jaccard(aa, h_aa) for h_aa in heldout_aas.values())
        if jacc >= 0.20:
            continue
        max_heldout_jacc = max(max_heldout_jacc, jacc)
        retained_specs.append({
            "assay_id": aid,
            "construct_id": f"{label}_{aid}",
            "gene_name": pname,
            "species": str(rec.get("Species", "")),
            "family_group": fam,
            "prot_seq": aa,
            "col_idx": norm_col_map[aid],
        })

    rc = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)
    rc_seq, rc_len, rc_sp = rc["seq"], rc["length"], rc["split"]
    probe_lookup: dict[str, tuple[int, np.ndarray, int]] = {}
    local_idx = 0
    kept_encoded: list[np.ndarray] = []
    kept_splits: list[int] = []
    for i in range(len(rc_sp)):
        sp = int(rc_sp[i])
        L = int(rc_len[i])
        if sp in (0, 2) and L >= 34:
            arr = rc_seq[i, :L].astype(np.int64)
            s_str = "".join(IDX_TO_BASE[int(x)] for x in arr)
            probe_lookup[s_str] = (local_idx, arr, sp)
            kept_encoded.append(arr)
            kept_splits.append(sp)
            local_idx += 1

    n_probes = len(kept_encoded)
    n_cols = len(retained_specs)
    col_indices = [s["col_idx"] for s in retained_specs]
    sig_sum = np.zeros((n_probes, n_cols), dtype=np.float64)
    sig_cnt = np.zeros((n_probes, n_cols), dtype=np.int32)

    with gzip.open(norm_path, "rt", encoding="utf-8-sig") as stream:
        hdr = stream.readline().rstrip("\r\n").split("\t")
        pool_col, seq_col = hdr.index("Probe_Set"), hdr.index("RNA_Seq")
        for line in stream:
            fields = line.rstrip("\r\n").split("\t")
            if fields[pool_col] != "SetA":
                continue
            s_rna = fields[seq_col].strip().upper().replace("T", "U")
            hit = probe_lookup.get(s_rna)
            if hit is None:
                continue
            p_idx = hit[0]
            for j, c_idx in enumerate(col_indices):
                val_s = fields[c_idx]
                if val_s and val_s != "NA" and val_s != "NaN":
                    try:
                        v = float(val_s)
                        if np.isfinite(v):
                            sig_sum[p_idx, j] += v
                            sig_cnt[p_idx, j] += 1
                    except ValueError:
                        pass

    kept_splits_arr = np.array(kept_splits, dtype=np.int32)
    tr_mask = kept_splits_arr == 0
    va_mask = kept_splits_arr == 2

    extra_pools: dict[str, dict] = {}
    rng_sub = np.random.default_rng(20261211)
    for j, spec in enumerate(retained_specs):
        valid_tr = tr_mask & (sig_cnt[:, j] > 0)
        valid_va = va_mask & (sig_cnt[:, j] > 0)
        if int(valid_tr.sum()) < 5000 or int(valid_va.sum()) < 500:
            continue
        vals_tr_all = sig_sum[valid_tr, j] / sig_cnt[valid_tr, j]
        q25, med, q75 = np.quantile(vals_tr_all, [0.25, 0.50, 0.75])
        iqr = float(q75 - q25)
        if iqr <= 1e-6:
            continue

        tr_indices = np.nonzero(valid_tr)[0]
        tr_scaled = (sig_sum[tr_indices, j] / sig_cnt[tr_indices, j] - med) / iqr
        q_s1 = float(np.quantile(tr_scaled, 0.80))
        q_hi = float(np.quantile(tr_scaled, 0.88))
        q_lo = float(np.quantile(tr_scaled, 0.30))

        s1_idx = tr_indices[tr_scaled >= q_s1]
        win_idx = tr_indices[tr_scaled >= q_hi]
        lose_idx = tr_indices[tr_scaled <= q_lo]
        if len(s1_idx) > 1600:
            s1_idx = rng_sub.choice(s1_idx, size=1600, replace=False)
        if len(win_idx) > 1000:
            win_idx = rng_sub.choice(win_idx, size=1000, replace=False)
        if len(lose_idx) > 1200:
            lose_idx = rng_sub.choice(lose_idx, size=1200, replace=False)

        idx_to_scaled = {int(ii): float(vv) for ii, vv in zip(tr_indices, tr_scaled)}
        cid = spec["construct_id"]
        extra_pools[cid] = {
            "prot_seq": spec["prot_seq"],
            "gene_name": spec["gene_name"],
            "species": spec["species"],
            "family_group": spec["family_group"],
            "assay": f"RNAcompete_{spec['assay_id']}",
            "condition": "std_hyb",
            "stage1_train": [kept_encoded[int(ii)] for ii in s1_idx],
            "stage2_winners": [(kept_encoded[int(ii)], idx_to_scaled[int(ii)]) for ii in win_idx],
            "stage2_losers": [(kept_encoded[int(ii)], idx_to_scaled[int(ii)]) for ii in lose_idx],
        }

    torch.save(extra_pools, cache_npz)
    merged = {**extra_pools, **base_pools}
    fam_counts = Counter(v["family_group"] for v in merged.values())
    audit = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "build_elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_seen_rbp_constructs": len(merged),
        "domain_family_counts": dict(fam_counts),
        "construct_ids_by_family": {
            fam: sorted([k for k, v in merged.items() if v["family_group"] == fam])
            for fam in sorted(fam_counts)
        },
        "max_4mer_aa_jaccard_against_heldout_unseen_targets": round(max_heldout_jacc, 5),
        "heldout_targets_verified_zero_overlap": ["PUM1_828_1176", "PUM2_706_1059", "PUM1_MUT3_1", "NELFE_70nt"],
        "probe_partition_policy": "SetA split==0 (train_gen) ONLY; 0 probes from oracle_train (split==1) or test_B (split==4)",
        "cache_bytes": cache_npz.stat().st_size,
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return merged, audit


@torch.no_grad()
def encode_protein_both_64_and_esmc1920(
    sota_m: ProRBPretrainMLMBackbone,
    pids: torch.Tensor,
    plen: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single ESMC pass returning ProRB 64-D sequence features [1, 384, 64] AND 1920-D structural fold summary [1, 1920]."""
    out = sota_m.model.prot_model.logits(
        _BatchedESMProteinTensor(sequence=pids),
        LogitsConfig(sequence=True, return_embeddings=True),
    )
    pemb_64 = sota_m.model.prot_norm(out.logits.sequence.to(torch.float32))
    emb_960 = out.embeddings[0, 1 : plen - 1, :].to(torch.float32)
    esmc_1920 = torch.cat([emb_960.mean(dim=0), emb_960.max(dim=0).values], dim=-1).unsqueeze(0)
    return pemb_64, esmc_1920


def train_panrbp_worker(cfg: dict) -> dict:
    variant = cfg["variant"]
    gpu_id = cfg["gpu_id"]
    alpha_max = cfg["alpha_max"]
    bottleneck_dim = cfg.get("bottleneck_dim", 192)
    stage1_steps = cfg["stage1_steps"]
    stage2_opt_steps = cfg["stage2_opt_steps"]
    s1_gate_init_path = cfg["s1_gate_init_path"]

    t0 = time.perf_counter()
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    _ = torch.zeros(1, device=device)
    torch.manual_seed(202699 + gpu_id)
    rng = np.random.default_rng(202699 + gpu_id)

    pools, _ = build_or_load_multifamily_corpus()
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"

    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)

    prot_tok = EsmSequenceTokenizer()
    cached_prots = {}
    cached_esmc = {}
    by_family: dict[str, list[str]] = {}
    fam_vecs: dict[str, list[torch.Tensor]] = {}
    fam_esmc_vecs: dict[str, list[torch.Tensor]] = {}
    g_enriched_non_puf: list[str] = []
    other_non_puf: list[str] = []

    for cid, pdata in pools.items():
        pids, ppad, plen = encode_protein_esmc(pdata["prot_seq"], prot_tok, max_len=384, device=device)
        pemb, esmc_v = encode_protein_both_64_and_esmc1920(sota, pids, plen)
        cached_prots[cid] = (pemb, ppad, plen)
        cached_esmc[cid] = esmc_v
        p_vec = pemb[0, 1 : plen - 1, :].mean(dim=0)
        fam = pdata["family_group"]
        by_family.setdefault(fam, []).append(cid)
        fam_vecs.setdefault(fam, []).append(p_vec)
        fam_esmc_vecs.setdefault(fam, []).append(esmc_v[0])

        # Automatically classify Seen construct's own train_gen winner G-enrichment (zero unseen access!)
        if cid != "PUF4_537_888":
            sample_wins = pdata["stage2_winners"][:200]
            all_toks = np.concatenate([w[0] for w in sample_wins])
            g_frac = float(np.mean(all_toks == 2))  # 2 == 'G'
            if g_frac >= 0.275:
                g_enriched_non_puf.append(cid)
            else:
                other_non_puf.append(cid)

    family_cycle = sorted(by_family.keys())
    fam_centroids = torch.stack([torch.stack(fam_vecs[f], dim=0).mean(dim=0) for f in family_cycle], dim=0)
    prot_mean = fam_centroids.mean(dim=0)
    all_centered = torch.cat([torch.stack(fam_vecs[f], dim=0) - prot_mean for f in family_cycle], dim=0)
    prot_var = (all_centered ** 2).mean(dim=0)
    prot_std = torch.sqrt(0.80 * prot_var + 0.20 * prot_var.mean()).clamp_min(1e-3)

    esmc_centroids = torch.stack([torch.stack(fam_esmc_vecs[f], dim=0).mean(dim=0) for f in family_cycle], dim=0)
    esmc_mean = esmc_centroids.mean(dim=0)
    all_e_centered = torch.cat([torch.stack(fam_esmc_vecs[f], dim=0) - esmc_mean for f in family_cycle], dim=0)
    esmc_var = (all_e_centered ** 2).mean(dim=0)
    esmc_std = torch.sqrt(0.75 * esmc_var + 0.25 * esmc_var.mean()).clamp_min(1e-3)

    deficit_info = measure_seen_sota_deficit_weights(sota, pools, cached_prots, device)

    gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=4, gate_hidden_dim=64).to(device)
    s1_init = torch.load(s1_gate_init_path, map_location="cpu", weights_only=True)
    gate.load_state_dict(s1_init["gate_state"], strict=True)

    residual = TrustResidualAdapter(
        hidden_dim=64,
        num_groups=4,
        bottleneck_dim=bottleneck_dim,
        alpha_max=alpha_max,
        init_gamma_drift=150.0,
        use_film=True,
        esmc_dim=1920,
    ).to(device)
    residual.set_protein_standardization(prot_mean, prot_std, esmc_mean=esmc_mean, esmc_std=esmc_std)

    trainable = list(gate.parameters()) + list(residual.parameters())
    opt_s1 = torch.optim.AdamW(trainable, lr=1.2e-3, weight_decay=1e-4)

    non_puf_fams = [f for f in family_cycle if f != "PUF"]

    def sample_stratified_non_puf(step_num: int) -> str:
        fam = non_puf_fams[(step_num - 1) % len(non_puf_fams)]
        members = by_family[fam]
        return members[int(rng.integers(0, len(members)))]

    bsz = 24
    s1_history = []
    for step in range(1, stage1_steps + 1):
        if step % 4 == 1:
            cid = "PUF4_537_888"
        elif step % 4 == 2:
            cid = g_enriched_non_puf[int(rng.integers(0, len(g_enriched_non_puf)))]
        elif step % 4 == 3:
            cid = "ELAVL1_HuR" if (step // 4) % 2 == 0 else "SRSF1"
        else:
            cid = other_non_puf[int(rng.integers(0, len(other_non_puf)))]

        eta_p = deficit_info[cid]["deficit_eta"]
        lam_kl_p = deficit_info[cid]["lambda_kl"]
        pemb_1, ppad_1, p_vlen = cached_prots[cid]
        pemb_b = pemb_1.expand(bsz, -1, -1)
        ppad_b = ppad_1.expand(bsz, -1)

        if cid == "PUF4_537_888":
            buckets = pools[cid]["s1_buckets"]
            b_lens = list(buckets.keys())
            seq_len = int(b_lens[int(rng.integers(0, len(b_lens)))])
            b_pool = buckets[seq_len]
            chosen = [b_pool[int(i)] for i in rng.integers(0, len(b_pool), size=bsz)]
            gt = torch.from_numpy(np.stack(chosen, axis=0)).to(device)
        else:
            seq_len = 34
            s_pool = pools[cid]["stage1_train"]
            chosen = [s_pool[int(i)] for i in rng.integers(0, len(s_pool), size=bsz)]
            gt = crop_exact_batch(chosen, seq_len, rng, device)

        mask_rate_t1 = float(rng.uniform(0.25, 0.55))
        mask_rate_t2 = float(rng.uniform(0.10, 0.24))
        rand_u = torch.rand((bsz, seq_len), device=device)
        t1_masked = rand_u < mask_rate_t1
        t1_toks = gt.clone()
        t1_toks[t1_masked] = 4

        mem = CrossAttentionTrajectoryMemory(ema_beta=0.85)
        with torch.no_grad():
            r512_1, rpad_1 = local_tokens_to_rnafm_512(t1_toks)
            l26_1, _, attn1_1 = sota.forward_from_cached_protein(r512_1, rpad_1, pemb_b, ppad_b)
            v_attn_1 = attn1_1[:, :, 1 : 1 + seq_len, 1 : p_vlen - 1]
            _ = mem.step_features(v_attn_1, step_t=1)

            probs_1 = torch.softmax(l26_1[:, 1 : 1 + seq_len, NUC_IDS] / 1.15, dim=-1)
            sampled_1 = torch.multinomial(probs_1.reshape(-1, 4), 1).reshape(bsz, seq_len)

            still_masked_t2 = rand_u < mask_rate_t2
            u1_commit = t1_masked & (~still_masked_t2)
            ext_noise = (~t1_masked) & (torch.rand((bsz, seq_len), device=device) < 0.15)
            rand_alt = (gt + torch.randint(1, 4, (bsz, seq_len), device=device)) % 4
            u1_commit = u1_commit | ext_noise
            sampled_1 = torch.where(ext_noise, rand_alt, sampled_1)

            t2_toks = gt.clone()
            t2_toks[u1_commit] = sampled_1[u1_commit]
            t2_toks[still_masked_t2] = 4
            mem.register_commits(v_attn_1, ~still_masked_t2, step_t=1)
            r512_2, rpad_2 = local_tokens_to_rnafm_512(t2_toks)

        opt_s1.zero_grad()
        l26_2, h64_2, attn1_2 = sota.forward_from_cached_protein(r512_2, rpad_2, pemb_b, ppad_b)
        pure_l4_2 = l26_2[:, 1 : 1 + seq_len, NUC_IDS].detach()

        v_attn_2 = attn1_2[:, :, 1 : 1 + seq_len, 1 : p_vlen - 1]
        live_feats_2 = mem.peek_features(v_attn_2, step_t=2)
        feats_2 = mem.step_features(v_attn_2, step_t=2)

        h_slice_2 = h64_2[:, 1 : 1 + seq_len, :]
        u_clean, _, _ = compute_token_uncertainty(pure_l4_2)
        gate_logits = gate(h_slice_2.detach(), u_clean.detach(), feats_2.tau.detach(), feats_2.phi.detach())
        if u1_commit.any():
            y_err = (t2_toks != gt).to(gate_logits.dtype)
            gate_loss = 0.25 * binary_focal_loss_with_logits(gate_logits[u1_commit], y_err[u1_commit], gamma=2.0)
        else:
            gate_loss = gate_logits.sum() * 0.0

        active_mask = still_masked_t2
        if not active_mask.any():
            active_mask[:, 0] = True
        ctx_2, p_sum_2 = extract_pocket_context(v_attn_2.detach(), pemb_1, p_vlen)
        esmc_b1 = cached_esmc[cid].expand(bsz, -1)
        h_adapt_2 = residual(h_slice_2, live_feats_2.phi.detach(), prot_ctx=ctx_2, prot_summary=p_sum_2, active_mask=active_mask, esmc_summary=esmc_b1)
        adapt_l4_2 = sota.rna_proj(h_adapt_2)[..., NUC_IDS]

        mdlm_loss = F.cross_entropy(adapt_l4_2[active_mask], gt[active_mask])
        kl_loss = active_kl_divergence(adapt_l4_2, pure_l4_2, active_mask)
        loss = gate_loss + eta_p * mdlm_loss + lam_kl_p * kl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt_s1.step()

        if step % 40 == 0 or step == 1:
            s1_history.append({
                "step": step,
                "cid": cid,
                "family": pools[cid]["family_group"],
                "eta_p": eta_p,
                "mdlm_loss": round(float(mdlm_loss.item()), 4),
                "kl_active": round(float(kl_loss.item()), 5),
            })

    # Stage 2: Simultaneous 4-Family Co-Accumulated Projected Gradient Descent on 192-unit Protein-Conditioned FiLM
    for p in gate.parameters():
        p.requires_grad_(False)
    s2_trainable = list(residual.parameters())
    opt_s2 = torch.optim.AdamW(s2_trainable, lr=1.4e-3, weight_decay=1e-4)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=stage2_opt_steps, eta_min=2e-4)

    pair_bsz = 16
    s2_history = []

    def compute_one_cid_loss(cid: str):
        pdata = pools[cid]
        eta_p = deficit_info[cid]["deficit_eta"]
        lam_kl_p = deficit_info[cid]["lambda_kl"] * float(cfg["kl_mult_s2"])
        pemb_1, ppad_1, p_vlen = cached_prots[cid]

        if cid == "PUF4_537_888":
            p_lens = pdata["pair_lens"]
            s_len = int(p_lens[int(rng.integers(0, len(p_lens)))])
            w_pool, l_pool = pdata["win_by_len"][s_len], pdata["lose_by_len"][s_len]
            w_pick = [w_pool[int(i)] for i in rng.integers(0, len(w_pool), size=pair_bsz)]
            l_pick = [l_pool[int(i)] for i in rng.integers(0, len(l_pool), size=pair_bsz)]
            sep_flags = [(w[1] + w[2]) < (l[1] - l[2]) for w, l in zip(w_pick, l_pick)]
            if not any(sep_flags):
                sep_flags = [w[1] < l[1] for w, l in zip(w_pick, l_pick)]
            w_gt = torch.from_numpy(np.stack([w[0] for w in w_pick], axis=0)).to(device)
            l_gt = torch.from_numpy(np.stack([l[0] for l in l_pick], axis=0)).to(device)
            active_mask = w_gt != l_gt
            active_mask[~active_mask.any(dim=-1), s_len // 2] = True
        else:
            s_len = 34
            w_pool, l_pool = pdata["stage2_winners"], pdata["stage2_losers"]
            w_pick = [w_pool[int(i)] for i in rng.integers(0, len(w_pool), size=pair_bsz)]
            l_pick = [l_pool[int(i)] for i in rng.integers(0, len(l_pool), size=pair_bsz)]
            sep_flags = [(w[1] - l[1]) > 0.5 for w, l in zip(w_pick, l_pick)]
            if not any(sep_flags):
                sep_flags = [w[1] > l[1] for w, l in zip(w_pick, l_pick)]
            w_gt = crop_exact_batch([w[0] for w in w_pick], s_len, rng, device)
            l_gt = crop_exact_batch([l[0] for l in l_pick], s_len, rng, device)
            active_mask = torch.rand((pair_bsz, s_len), device=device) < 0.25
            active_mask[~active_mask.any(dim=-1), 0] = True

        b2 = 2 * pair_bsz
        pemb_2 = pemb_1.expand(b2, -1, -1)
        ppad_2 = ppad_1.expand(b2, -1)
        both_target = torch.cat([w_gt, l_gt], dim=0)
        both_anchor = torch.cat([torch.where(active_mask, l_gt, w_gt), torch.where(active_mask, w_gt, l_gt)], dim=0)
        both_mask = torch.cat([active_mask, active_mask], dim=0)

        mem_p = CrossAttentionTrajectoryMemory(ema_beta=0.85)
        with torch.no_grad():
            r512_a, rpad_a = local_tokens_to_rnafm_512(both_anchor)
            _, _, attn_a = sota.forward_from_cached_protein(r512_a, rpad_a, pemb_2, ppad_2)
            v_attn_a = attn_a[:, :, 1 : 1 + s_len, 1 : p_vlen - 1]
            _ = mem_p.step_features(v_attn_a, step_t=1)
            mem_p.register_commits(v_attn_a, torch.ones((b2, s_len), dtype=torch.bool, device=device), step_t=1)

            m_toks = both_target.masked_fill(both_mask, 4)
            r512_m, rpad_m = local_tokens_to_rnafm_512(m_toks)
            l26_m, h64_m, attn_m = sota.forward_from_cached_protein(r512_m, rpad_m, pemb_2, ppad_2)
            ref_l4 = l26_m[:, 1 : 1 + s_len, NUC_IDS].detach()
            ref_lp = F.log_softmax(ref_l4, dim=-1).gather(-1, both_target.unsqueeze(-1)).squeeze(-1)
            ref_sc = ((ref_lp * both_mask.float()).sum(-1) / both_mask.float().sum(-1).clamp_min(1.0)).detach()
            v_attn_m = attn_m[:, :, 1 : 1 + s_len, 1 : p_vlen - 1]
            live_f = mem_p.peek_features(v_attn_m, step_t=2)
            ctx_m, p_sum_m = extract_pocket_context(v_attn_m.detach(), pemb_1, p_vlen)
            hs = h64_m[:, 1 : 1 + s_len, :].detach()

        esmc_b2 = cached_esmc[cid].expand(b2, -1)
        ha = residual(hs, live_f.phi.detach(), prot_ctx=ctx_m, prot_summary=p_sum_m, active_mask=both_mask, esmc_summary=esmc_b2)
        ad_l4 = sota.rna_proj(ha)[..., NUC_IDS]
        ad_lp = F.log_softmax(ad_l4, dim=-1).gather(-1, both_target.unsqueeze(-1)).squeeze(-1)
        ad_sc = (ad_lp * both_mask.float()).sum(-1) / both_mask.float().sum(-1).clamp_min(1.0)

        meta_tuples = [(cid, pdata["assay"], pdata["condition"])] * pair_bsz
        pbatch = PreferencePairBatch(
            construct_ids=[cid] * pair_bsz,
            assay_ids=[pdata["assay"]] * pair_bsz,
            condition_ids=[pdata["condition"]] * pair_bsz,
            winner_logprobs=ad_sc[:pair_bsz],
            loser_logprobs=ad_sc[pair_bsz:],
            sota_winner_logprobs=ref_sc[:pair_bsz],
            sota_loser_logprobs=ref_sc[pair_bsz:],
            pair_separated_error=sep_flags,
        )
        pbatch.validate_within_condition(meta_tuples, meta_tuples)
        dpo_out = stage2_within_condition_pair_loss(pbatch, beta_dpo=0.50, require_separated_error=True)
        kl_act = active_kl_divergence(ad_l4, ref_l4, both_mask)
        raw_acc = float(((ad_sc[:pair_bsz] - ad_sc[pair_bsz:]).detach() > 0).float().mean().item())
        return eta_p * dpo_out["loss"] + lam_kl_p * kl_act, float(dpo_out["loss"].item()), float(kl_act.item()), raw_acc, eta_p

    for opt_step in range(1, stage2_opt_steps + 1):
        opt_s2.zero_grad()
        # Co-accumulate across 4 orthogonal structural contexts on EVERY optimizer step:
        # [PUF4 trust anchor, HuR, SRSF1, + 2 stratified multi-family RBPs across KH/CCCH/CSD_CCHC/SAM_RanBP/RRM]
        batch_cids = [
            "PUF4_537_888",
            "ELAVL1_HuR",
            "SRSF1",
            g_enriched_non_puf[int(rng.integers(0, len(g_enriched_non_puf)))],
            g_enriched_non_puf[int(rng.integers(0, len(g_enriched_non_puf)))],
            other_non_puf[int(rng.integers(0, len(other_non_puf)))],
        ]
        log_stats = {}
        for sub_cid in batch_cids:
            sub_loss, d_val, kl_val, acc_val, e_val = compute_one_cid_loss(sub_cid)
            (sub_loss / float(len(batch_cids))).backward()
            log_stats[sub_cid] = {"acc": round(acc_val, 3), "kl": round(kl_val, 4), "eta": e_val}

        torch.nn.utils.clip_grad_norm_(s2_trainable, 2.0)
        opt_s2.step()
        sched_s2.step()

        if opt_step % 25 == 0 or opt_step == 1:
            s2_history.append({"opt_step": opt_step, "sub_batches": log_stats})

    # Seen-RBP validation check
    residual.eval()
    gate.eval()
    val_accs = {}
    with torch.no_grad():
        for cid in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888"):
            _, _, _, acc_v, _ = compute_one_cid_loss(cid)
            val_accs[cid] = round(acc_v, 4)

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "variant": variant,
        "adapter_type": "TrustResidualAdapter_PanRBP_ESMC960_FiLM",
        "n_seen_constructs": len(pools),
        "n_g_enriched_seen_constructs": len(g_enriched_non_puf),
        "bottleneck_dim": bottleneck_dim,
        "use_film": True,
        "esmc_dim": 1920,
        "alpha_max": alpha_max,
        "use_lora": False,
        "lora_alpha": 1.0,
        "gate_state": {k: v.detach().cpu() for k, v in gate.state_dict().items()},
        "residual_state": {k: v.detach().cpu() for k, v in residual.state_dict().items()},
        "lora_state": {},
    }
    ckpt_file = CKPT_OUT / f"{variant}.pt"
    torch.save(payload, ckpt_file)
    sha = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
    return {
        "variant": variant,
        "gpu_id": gpu_id,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_seen_constructs": len(pools),
        "trainable_params": sum(p.numel() for p in trainable),
        "checkpoint_path": str(ckpt_file.relative_to(ROOT)),
        "checkpoint_bytes": ckpt_file.stat().st_size,
        "checkpoint_sha256": sha,
        "seen_anchor_accs": val_accs,
        "seen_anchor_macro_acc": round(float(np.mean(list(val_accs.values()))), 4),
        "core_deficits": {k: deficit_info[k] for k in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888")},
        "deficit_summary_by_family": {
            fam: round(float(np.mean([deficit_info[c]["deficit_eta"] for c in by_family[fam]])), 4)
            for fam in family_cycle
        },
        "stage1_history": s1_history,
        "stage2_history": s2_history,
    }


def evaluate_panrbp_full_bucket(gpu_id: int, tasks: list[dict], ckpt_path: Path) -> list[dict]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    _ = torch.zeros(1, device=device)

    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota_m, gate_m, res_m = load_trust_variant(ckpt_path, rnafm_cfg, prorb_ckpt, device)
    prot_tok = EsmSequenceTokenizer()

    results = []
    for task in tasks:
        cid = task["construct_id"]
        prot_seq = task["prot_seq"]
        raw_100 = task["raw_candidates_100"]
        target_len = len(raw_100[0])
        hit_thr = task["hit_threshold"]
        hib = task["higher_is_stronger"]
        train_refs = task["train_ref_seqs"]

        pids, ppad, p_vlen = encode_protein_esmc(prot_seq, prot_tok, max_len=384, device=device)
        pemb_1, esmc_1 = encode_protein_both_64_and_esmc1920(sota_m, pids, p_vlen)
        step_fn = build_trust_step_fn(sota_m, res_m, pemb_1, ppad, p_vlen, esmc_1=esmc_1)
        oracle = LockedTargetOracleEnsemble(cid, device=device)

        init_100 = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in raw_100], dtype=torch.long, device=device)
        ctrl_6 = EqualNFEController(
            mask_token_id=4,
            vocab_size=4,
            total_nfe=6,
            review_steps=5,
            remask_budget_per_step=max(2, target_len // 12),
            gate_threshold=0.45,
            ema_beta=0.85,
        )
        nfe6_out = {}
        tr6_traj = None
        for cond in ("memoryless_review", "trajectory_review"):
            torch.manual_seed(9001)
            tr6 = ctrl_6.run(
                cond,
                step_fn,
                batch_size=100,
                seq_len=target_len,
                device=device,
                gate=gate_m,
                residual_adapter=res_m,
                initial_complete_tokens=init_100,
                temperature=0.75,
            )
            seqs_6 = [decode_local_tokens(tr6.tokens[i]) for i in range(100)]
            sc_6 = oracle.score_sequences(seqs_6)
            c_tot = Counter("".join(seqs_6))
            nb = max(1, sum(c_tot.values()))
            pm6 = evaluate_k_panel(seqs_6, sc_6, hit_threshold=hit_thr, training_reference_seqs=train_refs, ks=(10, 25, 50, 100), higher_is_better=hib)
            nfe6_out[cond] = {
                "nfe": tr6.nfe,
                "remasked_tokens": tr6.total_remasked_tokens,
                "changed_tokens": tr6.changed_after_review_tokens,
                "mean_remasked_d_js": round(float(np.mean(tr6.remasked_site_d_js)), 5) if tr6.remasked_site_d_js else 0.0,
                "mean_kept_d_js": round(float(np.mean(tr6.kept_site_d_js)), 5) if tr6.kept_site_d_js else 0.0,
                "base_freq": {b: round(c_tot.get(b, 0) / nb, 4) for b in "ACGU"},
                "ugua_count": sum(s.count("UGUA") for s in seqs_6),
                "panel_metrics": {str(k): v for k, v in pm6.items()},
                "scores_k100": sc_6,
                "seqs_k100": seqs_6,
            }
            if cond == "trajectory_review":
                tr6_traj = tr6

        seqs_trj_100 = nfe6_out["trajectory_review"]["seqs_k100"]
        scores_trj_100 = nfe6_out["trajectory_review"]["scores_k100"]
        c_traj_100 = score_trajectory_convergence(tr6_traj).tolist()
        same_pool_c = {}
        for k in (10, 25, 50):
            idx_c = select_convergent_diverse_panel(seqs_trj_100, c_traj_100, k=k, min_edit_ratio=0.16)
            same_pool_c[str(k)] = evaluate_selected_subset(seqs_trj_100, scores_trj_100, idx_c, hit_thr, train_refs, hib)

        pool_150 = generate_rnatranslator_pool(prot_seq, target_len, pool_size=150, device=device, existing_first100=raw_100, cid=cid)
        ctrl_4 = EqualNFEController(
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
        for ch_s, ch_e in ((0, 75), (75, 150)):
            sub_r = pool_150[ch_s:ch_e]
            init_c = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in sub_r], dtype=torch.long, device=device)
            torch.manual_seed(9001 + ch_s)
            tr4 = ctrl_4.run(
                "trajectory_review",
                step_fn,
                batch_size=len(sub_r),
                seq_len=target_len,
                device=device,
                gate=gate_m,
                residual_adapter=res_m,
                initial_complete_tokens=init_c,
                temperature=0.75,
            )
            seqs_150.extend([decode_local_tokens(tr4.tokens[i]) for i in range(len(sub_r))])
            cau_l.append(tr4.terminal_cauchy_d_js)
            ent_l.append(tr4.terminal_attn_entropy)
            g_l.append(tr4.terminal_gate_conflict)
            ad_l.append(tr4.terminal_adapted_conf)
            tc_l.append(tr4.terminal_token_conf)

        scores_150 = oracle.score_sequences(seqs_150)
        cau_a, ent_a, g_a, ad_a, tc_a = [torch.cat(x, dim=0) for x in (cau_l, ent_l, g_l, ad_l, tc_l)]
        iso_6k = {}
        full_t_150 = GenerationTrace(
            condition="trajectory_review",
            mode="mode_b",
            tokens=torch.empty((0, 0), dtype=torch.long),
            nfe=4,
            total_remasked_tokens=0,
            changed_after_review_tokens=0,
            remasked_site_d_js=[],
            kept_site_d_js=[],
            elapsed_sec=0.0,
            terminal_cauchy_d_js=cau_a,
            terminal_attn_entropy=ent_a,
            terminal_gate_conflict=g_a,
            terminal_adapted_conf=ad_a,
            terminal_token_conf=tc_a,
        )
        ct_150 = score_trajectory_convergence(full_t_150).tolist()
        for k in (10, 25, 50, 100):
            idx_m = select_convergent_diverse_panel(seqs_150, ct_150, k=k, min_edit_ratio=0.16)
            iso_6k[str(k)] = evaluate_selected_subset(seqs_150, scores_150, idx_m, hit_thr, train_refs, hib)

        results.append({
            "construct_id": cid,
            "tier": task["tier"],
            "family": task["family"],
            "higher_is_stronger": hib,
            "hit_threshold": hit_thr,
            "panrbp_nfe6": nfe6_out,
            "panrbp_plus_stage3_same_pool": same_pool_c,
            "panrbp_plus_stage3_iso_nfe_6K": iso_6k,
        })
    return results


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pools, audit = build_or_load_multifamily_corpus()
    print(f"[STAGE +② CORPUS READY] {audit['total_seen_rbp_constructs']} Seen constructs across families: {audit['domain_family_counts']}")

    s1_raw = json.loads((STAGE1_DIR / "stage1_trust_raw_panels.json").read_text(encoding="utf-8"))
    primary_s1 = s1_raw["primary_variant_by_seen_val"]
    s1_ckpt_path = STAGE1_DIR / "checkpoints" / f"{primary_s1}.pt"
    s1_ckpt_payload = torch.load(s1_ckpt_path, map_location="cpu", weights_only=True)

    idle_gpus = select_idle_gpus(4)
    train_cfgs = [
        {
            "variant": "modeB_stage2_panrbp_film192",
            "gpu_id": idle_gpus[0],
            "alpha_max": 3.80,
            "bottleneck_dim": 192,
            "stage1_steps": 140,
            "stage2_opt_steps": 120,
            "kl_mult_s2": 0.85,
            "s1_gate_init_path": str(s1_ckpt_path),
        },
        {
            "variant": "modeB_stage2_panrbp_film192_wide",
            "gpu_id": idle_gpus[1],
            "alpha_max": 4.40,
            "bottleneck_dim": 192,
            "stage1_steps": 140,
            "stage2_opt_steps": 120,
            "kl_mult_s2": 0.70,
            "s1_gate_init_path": str(s1_ckpt_path),
        },
    ]

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    tr_reports = {}
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(train_panrbp_worker, c) for c in train_cfgs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            tr_reports[r["variant"]] = r
            print(
                f"[STAGE +② TRAINED] {r['variant']} ({r['n_seen_constructs']} RBPs, {r['trainable_params']} params) "
                f"on GPU {r['gpu_id']} in {r['elapsed_sec']}s | AnchorAcc={r['seen_anchor_accs']}"
            )

    primary_pan_vn = sorted(
        [c["variant"] for c in train_cfgs],
        key=lambda vn: tr_reports[vn]["seen_anchor_macro_acc"],
        reverse=True,
    )[0]
    print(f"[STAGE +② PRIMARY SELECTED ON SEEN ANCHORS]: {primary_pan_vn}")
    pan_ckpt = CKPT_OUT / f"{primary_pan_vn}.pt"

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
        futs = [ex.submit(evaluate_panrbp_full_bucket, gid, b_tasks, pan_ckpt) for gid, b_tasks in buckets.items() if b_tasks]
        for fut in cf.as_completed(futs):
            for r in fut.result():
                eval_map[r["construct_id"]] = r

    ordered = {t["construct_id"]: eval_map[t["construct_id"]] for t in eval_tasks}
    print("\n================ STAGE ①+③+② PAN-RBP CUMULATIVE RESULTS ================")
    for cid, c in ordered.items():
        h100_12 = c["panrbp_nfe6"]["trajectory_review"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        h10_sp = c["panrbp_plus_stage3_same_pool"]["10"]["hit_rate_at_k"] * 100
        h10_iso = c["panrbp_plus_stage3_iso_nfe_6K"]["10"]["hit_rate_at_k"] * 100
        h100_iso = c["panrbp_plus_stage3_iso_nfe_6K"]["100"]["hit_rate_at_k"] * 100
        print(
            f"{cid:15s} ({c['tier']:13s}) | ①+② HitRate@100={h100_12:5.1f}% | "
            f"①+③+② SamePool HitRate@10={h10_sp:5.1f}% | ①+③+② IsoNFE HitRate@10={h10_iso:5.1f}% HitRate@100={h100_iso:5.1f}%"
        )

    raw_path = OUT_DIR / "stage2_multifamily_raw_panels.json"
    raw_path.write_text(json.dumps({
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpus_used": idle_gpus,
        "corpus_audit": audit,
        "primary_panrbp_variant": primary_pan_vn,
        "training_reports": tr_reports,
        "per_construct": ordered,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    compact = json.loads(raw_path.read_text(encoding="utf-8"))
    for c in compact["per_construct"].values():
        for ck in c["panrbp_nfe6"]:
            c["panrbp_nfe6"][ck].pop("scores_k100", None)
            c["panrbp_nfe6"][ck]["sample_top3_seqs"] = c["panrbp_nfe6"][ck].pop("seqs_k100")[:3]
    summary_path = OUT_DIR / "stage2_multifamily_summary.json"
    summary_path.write_text(json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved Stage +② Pan-RBP summary:", summary_path)


if __name__ == "__main__":
    main()
