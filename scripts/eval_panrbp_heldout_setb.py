"""
Direct Wet-Lab SetB (split==4, Levenshtein>1 disjoint probes) Unseen Multi-Family RBP Generalization Audit:
Compares Frozen SOTA vs Stage ① (3-RBP Unified TrustResidual) vs Stage +② (49-RBP Pan-RBP ESMC-FiLM TrustResidual)
on completely held-out eukaryotic RBP constructs NEVER included in the 49 Seen constructs, evaluated directly
against real experimental RNAcompete SetB probe binding intensities (top-10% strong binders vs bottom-30% non-binders).
"""
from __future__ import annotations

import os
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from esm.tokenization import EsmSequenceTokenizer

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
S1_DIR = ROOT / "results" / "upgrade_stage1_trust"
S2_DIR = ROOT / "results" / "upgrade_stage2_multifamily"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase1_gpu_smoke import IDX_TO_BASE, NUC_IDS, encode_protein_esmc, local_tokens_to_rnafm_512
from run_stage1_trust_unified import crop_exact_batch, extract_pocket_context, load_trust_variant
from run_stage2_multifamily_pan_rbp import (
    VALID_AA,
    _read_xlsx_sheet_records,
    encode_protein_both_64_and_esmc1920,
)
from recast_rna import CrossAttentionTrajectoryMemory

# Strictly held-out eukaryotic RBPs NOT in the 49 Seen training constructs!
HELDOUT_SETB_RBPS = [
    ("RNCMPT00215", "Pcbp3_Mouse", "Unseen_KH"),
    ("RNCMPT00185", "KHDRBS2_Human", "Unseen_KH"),
    ("RNCMPT00808", "ESRP1_Human", "Unseen_RRM_G_rich"),
    ("RNCMPT00158", "CPEB4_Human", "Unseen_RRM_U_rich"),
    ("RNCMPT00184", "RBM24_Human", "Unseen_RRM_G_rich"),
    ("RNCMPT00152", "RBMS1_Human", "Unseen_RRM"),
    ("RNCMPT00834", "Tb927_CCCH", "Unseen_CCCH"),
    ("RNCMPT00840", "CBG00421_KH_CCHC", "Unseen_KH_CCHC"),
]


def main() -> None:
    device = torch.device("cuda:0")
    audit = json.loads((S2_DIR / "multifamily_corpus_audit.json").read_text(encoding="utf-8"))
    seen_all = {cid for fam_list in audit["construct_ids_by_family"].values() for cid in fam_list}
    seen_aids = {cid.split("_")[-1] for cid in seen_all}

    inputs_dir = Path(os.environ.get("RNACOMPETE_INPUTS_DIR", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_inputs")))
    wanted = {aid for aid, _, _ in HELDOUT_SETB_RBPS}
    assert len(wanted & seen_aids) == 0, f"Overlap detected: {wanted & seen_aids}"

    recs = _read_xlsx_sheet_records(inputs_dir / "Ray_clone.xlsx", "Master List--Plasmid Info", wanted)
    norm_path = inputs_dir / "norm_data.txt.gz"
    with gzip.open(norm_path, "rt", encoding="utf-8-sig") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
    col_map = {c: i for i, c in enumerate(hdr)}

    valid_targets = []
    for aid, name, fam in HELDOUT_SETB_RBPS:
        if aid in recs and aid in col_map:
            aa = recs[aid].get("Construct_AA_seq", "").strip().upper()
            if len(aa) >= 45 and set(aa) <= VALID_AA:
                valid_targets.append((aid, name, fam, aa, col_map[aid]))

    # Load STRICTLY SetB probes (split == 4 AND near_a == False -> Levenshtein > 1 from ALL SetA training probes!)
    rc = np.load(Path(os.environ.get("RNACOMPETE_NPZ", str(Path(__file__).resolve().parents[1] / "datasets" / "rnacompete_data.npz"))), allow_pickle=False)
    rc_seq, rc_len, rc_sp, rc_near = rc["seq"], rc["length"], rc["split"], rc["near_a"]
    setb_lookup = {}
    setb_arrs = []
    idx = 0
    for i in range(len(rc_sp)):
        if int(rc_sp[i]) == 4 and not bool(rc_near[i]) and int(rc_len[i]) >= 34:
            arr = rc_seq[i, : int(rc_len[i])].astype(np.int64)
            s_str = "".join(IDX_TO_BASE[int(x)] for x in arr)
            setb_lookup[s_str] = idx
            setb_arrs.append(arr)
            idx += 1

    sig_val = np.full((len(setb_arrs), len(valid_targets)), np.nan, dtype=np.float64)
    with gzip.open(norm_path, "rt", encoding="utf-8-sig") as f:
        h = f.readline().rstrip("\r\n").split("\t")
        p_col, s_col = h.index("Probe_Set"), h.index("RNA_Seq")
        for line in f:
            fl = line.rstrip("\r\n").split("\t")
            if fl[p_col] != "SetB":
                continue
            hit = setb_lookup.get(fl[s_col].strip().upper().replace("T", "U"))
            if hit is None:
                continue
            for j, (_, _, _, _, c_i) in enumerate(valid_targets):
                vs = fl[c_i]
                if vs and vs not in ("NA", "NaN"):
                    try:
                        v = float(vs)
                        if np.isfinite(v):
                            sig_val[hit, j] = v
                    except ValueError:
                        pass

    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    s1_raw = json.loads((S1_DIR / "stage1_trust_raw_panels.json").read_text(encoding="utf-8"))
    s2_sum = json.loads((S2_DIR / "stage2_multifamily_summary.json").read_text(encoding="utf-8"))
    s1_ckpt = S1_DIR / "checkpoints" / f"{s1_raw['primary_variant_by_seen_val']}.pt"
    s2_ckpt = S2_DIR / "checkpoints" / f"{s2_sum['primary_panrbp_variant']}.pt"

    sota_m, _, res_s1 = load_trust_variant(s1_ckpt, rnafm_cfg, prorb_ckpt, device)
    _, _, res_s2 = load_trust_variant(s2_ckpt, rnafm_cfg, prorb_ckpt, device)
    ptok = EsmSequenceTokenizer()

    rows_out = []
    for j, (aid, name, fam, aa, _) in enumerate(valid_targets):
        col_v = sig_val[:, j]
        ok = np.isfinite(col_v)
        if int(ok.sum()) < 2000:
            continue
        idxs = np.nonzero(ok)[0]
        vals = col_v[idxs]
        q90, q25 = float(np.quantile(vals, 0.90)), float(np.quantile(vals, 0.25))
        wins = [setb_arrs[int(ii)] for ii, vv in zip(idxs, vals) if vv >= q90][:128]
        loses = [setb_arrs[int(ii)] for ii, vv in zip(idxs, vals) if vv <= q25][:128]
        b_n = min(len(wins), len(loses), 96)
        rng = np.random.default_rng(77 + j)
        w_gt = crop_exact_batch(wins[:b_n], 34, rng, device)
        l_gt = crop_exact_batch(loses[:b_n], 34, rng, device)

        amask = torch.zeros((b_n, 34), dtype=torch.bool, device=device)
        amask[:, ::3] = True
        b2 = 2 * b_n
        both_t = torch.cat([w_gt, l_gt], dim=0)
        both_a = torch.cat([torch.where(amask, l_gt, w_gt), torch.where(amask, w_gt, l_gt)], dim=0)
        both_m = torch.cat([amask, amask], dim=0)

        pids, ppad, pvlen = encode_protein_esmc(aa, ptok, max_len=384, device=device)
        pemb_1, esmc_1 = encode_protein_both_64_and_esmc1920(sota_m, pids, pvlen)

        with torch.no_grad():
            mem = CrossAttentionTrajectoryMemory(ema_beta=0.85)
            r512_a, rpad_a = local_tokens_to_rnafm_512(both_a)
            _, _, attn_a = sota_m.forward_from_cached_protein(r512_a, rpad_a, pemb_1.expand(b2, -1, -1), ppad.expand(b2, -1))
            va_a = attn_a[:, :, 1:35, 1 : pvlen - 1]
            _ = mem.step_features(va_a, step_t=1)
            mem.register_commits(va_a, torch.ones((b2, 34), dtype=torch.bool, device=device), step_t=1)

            r512_m, rpad_m = local_tokens_to_rnafm_512(both_t.masked_fill(both_m, 4))
            l26_m, h64_m, attn_m = sota_m.forward_from_cached_protein(r512_m, rpad_m, pemb_1.expand(b2, -1, -1), ppad.expand(b2, -1))
            va_m = attn_m[:, :, 1:35, 1 : pvlen - 1]
            live_f = mem.peek_features(va_m, step_t=2)
            ctx_m, psum_m = extract_pocket_context(va_m, pemb_1, pvlen)
            hs = h64_m[:, 1:35, :]

            def _pair_acc(l4_pred):
                lp = F.log_softmax(l4_pred, dim=-1).gather(-1, both_t.unsqueeze(-1)).squeeze(-1)
                sc = (lp * both_m.float()).sum(-1) / both_m.float().sum(-1)
                return round(float(((sc[:b_n] - sc[b_n:]) > 0).float().mean().item()), 4)

            acc_pure = _pair_acc(l26_m[:, 1:35, NUC_IDS])
            acc_s1 = _pair_acc(sota_m.rna_proj(res_s1(hs, live_f.phi, prot_ctx=ctx_m, prot_summary=psum_m, active_mask=both_m))[..., NUC_IDS])
            acc_s2 = _pair_acc(sota_m.rna_proj(res_s2(hs, live_f.phi, prot_ctx=ctx_m, prot_summary=psum_m, active_mask=both_m, esmc_summary=esmc_1.expand(b2, -1)))[..., NUC_IDS])

        rows_out.append({
            "assay_id": aid,
            "name": name,
            "family": fam,
            "n_setb_pairs": b_n,
            "pure_sota_acc": acc_pure,
            "stage1_3rbp_acc": acc_s1,
            "stage2_49rbp_acc": acc_s2,
        })
        print(f"{name:20s} ({fam:18s}) | SetB PairAcc: Pure={acc_pure*100:5.1f}% | ①(3-RBP)={acc_s1*100:5.1f}% | ①+②(49-RBP)={acc_s2*100:5.1f}%")

    macro_pure = round(float(np.mean([r["pure_sota_acc"] for r in rows_out])), 4)
    macro_s1 = round(float(np.mean([r["stage1_3rbp_acc"] for r in rows_out])), 4)
    macro_s2 = round(float(np.mean([r["stage2_49rbp_acc"] for r in rows_out])), 4)
    print(f"\n[UNSEEN MULTI-FAMILY SET-B MACRO] Pure={macro_pure*100:.2f}% | ①(3-RBP)={macro_s1*100:.2f}% | ①+②(49-RBP)={macro_s2*100:.2f}%")
    (S2_DIR / "heldout_multifamily_setb_audit.json").write_text(
        json.dumps({"macro_pure": macro_pure, "macro_stage1_3rbp": macro_s1, "macro_stage2_49rbp": macro_s2, "per_target": rows_out}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
