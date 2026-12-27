"""
Step 2: Fair Same-Data Fine-Tuned Baselines (2 Types, Strict Equal-NFE across Seen / Unseen RBP / Unseen Family)

Constructs, trains, and evaluates two strong, regularized, zero-leakage same-data fine-tuned baselines:
  1. Fair Baseline 1 (`FT-RNAtranslator`):
     - Backbone: `T5ForConditionalGeneration` (`external/rnatranslator/hf_weights`, 41.4M params).
     - Parameter-matched LoRA (`rank=6, alpha=12.0` on decoder self-attention & cross-attention `q, k, v, o` -> 294,912 params,
       matched to our ~272K adapter budget).
     - Exact same Seen RBP training data (evaluated under BOTH Core-3 Seen [Stage ① parity] and Pan-RBP 49 Seen [Stage +② parity]):
       Stage 1 Conditional SFT on `stage1_train` positive binders + Stage 2 Within-Condition DPO on `(stage2_winners, stage2_losers)`
       regularized against frozen pretrained `RNAtranslator` reference pi_ref.
     - Sampled K=100 full-length candidates per construct across all 7 targets and evaluated at K in {10, 25, 50, 100}.

  2. Fair Baseline 2 (`Monotonic FT-ProRB-Pretrain`, Trajectory-Free):
     - Backbone: Frozen `ProRB-Pretrain` + parameter-matched `TrajectoryFreePocketFiLMAdapter`
       (`hidden_dim=64, bottleneck_dim=192, esmc_dim=1920`, ~260K params, phi === 0, unconditional active mask w_i = m_i).
     - Trained on the exact same Seen RBP Stage 1 (MDLM + deficit-weighted KL trust region) + Stage 2 (within-assay DPO + KL trust region)
       for BOTH Core-3 Seen and Pan-RBP 49 Seen cohorts.
     - Evaluated under STRICT Equal-NFE monotonic (one-way, zero-trajectory-memory, zero revisitation) decoding:
         * Mode B (`NFE = 6`): 1 initial confidence scoring pass + 5 disjoint one-way lowest-confidence replacement passes
           (each position touched at most once; exact same per-step token budget B_step = max(2, L // 12)).
         * Mode B + Memoryless Token-Confidence Compression (`100 -> K in {10, 25, 50}`, 0 extra NFE).
         * Mode A (`NFE = 12`): 12-step strictly monotonic top-confidence unmasking from 100% `[MASK]`.

STRICT ZERO-LEAKAGE GUARANTEE:
  - `PUM1_828_1176`, `PUM2_706_1059`, `PUM1_MUT3_1` (Unseen RBP), `NELFE_70nt` (Unseen Family), and ALL `oracle_train` /
    `oracle_qual_test` splits are 100% excluded from all training and checkpoint selection.
  - `LockedTargetOracleEnsemble` is invoked ONLY post-hoc to score the final generated K-panels.
"""
from __future__ import annotations

import os
import concurrent.futures as cf
import copy
import csv
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration
from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
DATA_DIR = ROOT / "datasets" / "locked_v1"
STAGE1_DIR = ROOT / "results" / "upgrade_stage1_trust"
STAGE2_DIR = ROOT / "results" / "upgrade_stage2_multifamily"
STAGE4_DIR = ROOT / "results" / "upgrade_stage4_structure"
OUT_DIR = ROOT / "results" / "fair_baselines"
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
    postprocess_rnatranslator,
)
from run_phase3_eval_and_plots import LockedTargetOracleEnsemble
from run_stage1_trust_unified import (
    SEEN_PROTEINS,
    active_kl_divergence,
    crop_exact_batch,
    extract_pocket_context,
    load_seen_gen_datasets_unpadded,
    measure_seen_sota_deficit_weights,
    select_idle_gpus,
)
from run_stage3_oracle_free_compression import evaluate_selected_subset
from recast_rna import (
    LoRALinear,
    PreferencePairBatch,
    evaluate_k_panel,
    freeze_sota_backbone_eval,
    select_convergent_diverse_panel,
    stage2_within_condition_pair_loss,
)

# Inverse cipher of postprocess_rnatranslator: A->b, C->j, U->u, G->z
_RNA_TO_RT_CIPHER = str.maketrans({"A": "b", "C": "j", "G": "z", "U": "u", "T": "u"})


def encode_for_rnatranslator(rna_seq: str) -> str:
    return rna_seq.strip().upper().translate(_RNA_TO_RT_CIPHER)


def tokens_to_rna_str(arr: np.ndarray) -> str:
    return "".join(IDX_TO_BASE[int(x)] for x in arr)


def inject_t5_decoder_lora(model: T5ForConditionalGeneration, rank: int = 6, alpha: float = 12.0) -> List[str]:
    """Freeze T5 and inject LoRA onto decoder SelfAttention & EncDecAttention (q, k, v, o) (~295K params)."""
    freeze_sota_backbone_eval(model)
    replaced: List[str] = []
    targets: List[Tuple[nn.Module, str, nn.Linear, str]] = []
    for full_name, child in model.named_modules():
        if isinstance(child, nn.Linear) and full_name.startswith("decoder.block.") and full_name.endswith((".q", ".k", ".v", ".o")):
            parent_path, attr = full_name.rsplit(".", 1)
            parent = model.get_submodule(parent_path)
            targets.append((parent, attr, child, full_name))
    for parent, attr, linear, full_name in targets:
        setattr(parent, attr, LoRALinear(linear, rank=rank, alpha=alpha))
        replaced.append(full_name)
    return replaced


class TrajectoryFreePocketFiLMAdapter(nn.Module):
    """
    Trajectory-free (Monotonic) counterpart to TrustResidualAdapter:
      - Identical protein-conditioned FiLM + 30-layer ESMC conditioning architecture & parameter budget (~260K params),
      - ZERO cross-attention trajectory memory (no phi, no commit-anchor/EMA drift envelope),
      - Active strictly on currently masked tokens (w_i = 1_{i in active_mask}, 0 on unmasked context).
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        bottleneck_dim: int = 192,
        alpha_max: float = 4.0,
        esmc_dim: int = 1920,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.alpha_max = alpha_max
        self.esmc_dim = esmc_dim

        self.register_buffer("prot_mean", torch.zeros(hidden_dim))
        self.register_buffer("prot_std", torch.ones(hidden_dim))
        self.register_buffer("esmc_mean", torch.zeros(max(1, esmc_dim)))
        self.register_buffer("esmc_std", torch.ones(max(1, esmc_dim)))

        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.ctx_norm = nn.LayerNorm(hidden_dim)
        self.prot_norm = nn.LayerNorm(hidden_dim)
        if esmc_dim > 0:
            self.esmc_norm = nn.LayerNorm(esmc_dim)

        self.w_down = nn.Linear(hidden_dim, bottleneck_dim)
        film_in = 2 * hidden_dim + (esmc_dim if esmc_dim > 0 else 0)
        self.film_net = nn.Sequential(
            nn.Linear(film_in, bottleneck_dim),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, 2 * bottleneck_dim),
        )
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)
        self.act = nn.SiLU()
        self.w_up = nn.Linear(bottleneck_dim, hidden_dim)
        nn.init.zeros_(self.w_up.weight)
        nn.init.zeros_(self.w_up.bias)

    def set_protein_standardization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.prot_mean.copy_(mean.detach().to(self.prot_mean.dtype).view(-1))
        self.prot_std.copy_(std.detach().to(self.prot_std.dtype).view(-1).clamp_min(1e-3))

    def set_esmc_standardization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.esmc_dim > 0:
            self.esmc_mean.copy_(mean.detach().to(self.esmc_mean.dtype).view(-1))
            self.esmc_std.copy_(std.detach().to(self.esmc_std.dtype).view(-1).clamp_min(1e-3))

    def forward(
        self,
        hidden_states: torch.Tensor,
        prot_ctx: torch.Tensor,
        prot_summary: torch.Tensor,
        active_mask: torch.Tensor,
        esmc_summary: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = hidden_states.shape
        c_ln = self.ctx_norm((prot_ctx - self.prot_mean) / self.prot_std)
        if prot_summary.dim() == 2:
            prot_summary = prot_summary.unsqueeze(1)
        p_ln = self.prot_norm((prot_summary.expand(bsz, seq_len, dim) - self.prot_mean) / self.prot_std)
        h_ln = self.hidden_norm(hidden_states)
        u = self.w_down(h_ln)

        if self.esmc_dim > 0:
            if esmc_summary is None:
                e_ln = torch.zeros((bsz, seq_len, self.esmc_dim), dtype=hidden_states.dtype, device=hidden_states.device)
            else:
                if esmc_summary.dim() == 2:
                    esmc_summary = esmc_summary.unsqueeze(1)
                e_ln = self.esmc_norm((esmc_summary.expand(bsz, seq_len, self.esmc_dim) - self.esmc_mean) / self.esmc_std)
            pocket_in = torch.cat([c_ln, p_ln, e_ln], dim=-1)
        else:
            pocket_in = torch.cat([c_ln, p_ln], dim=-1)

        gamma_p, beta_p = self.film_net(pocket_in).chunk(2, dim=-1)
        m = self.act((1.0 + torch.tanh(gamma_p)) * u + beta_p)
        delta = torch.tanh(self.w_up(m))
        w = active_mask.to(hidden_states.dtype).unsqueeze(-1)
        return hidden_states + self.alpha_max * w * delta


@torch.no_grad()
def compute_esmc_1920_summary(sota: ProRBPretrainMLMBackbone, pids: torch.Tensor, plen: int) -> torch.Tensor:
    emb_out = sota.model.prot_model.logits(
        _BatchedESMProteinTensor(sequence=pids),
        LogitsConfig(sequence=False, return_embeddings=True),
    )
    raw_e = emb_out.embeddings[0, 1 : plen - 1, :].to(torch.float32)  # [L_p, 960]
    return torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1).unsqueeze(0)  # [1, 1920]


def load_combined_seen_pools(mode: str) -> dict[str, dict]:
    """Load Core-3 Seen (`core3`), 49-construct Multi-Family (`panrbp49`), or 83-construct Structured Cohort (`panstruct83`)."""
    core3 = load_seen_gen_datasets_unpadded()
    if mode == "core3":
        return core3
    mf_cache = STAGE2_DIR / "multifamily_seen_pools_cache.pt"
    mf_extra = torch.load(mf_cache, map_location="cpu", weights_only=False)
    merged = dict(core3)
    for k, v in mf_extra.items():
        if k not in merged:
            merged[k] = v
    if mode == "panrbp49":
        return merged
    if mode == "panstruct83":
        st_cache = STAGE4_DIR / "structured_seen_pools_cache.pt"
        st_extra = torch.load(st_cache, map_location="cpu", weights_only=False)
        for k, v in st_extra.items():
            if k not in merged:
                merged[k] = v
        return merged
    raise ValueError(f"Unknown cohort mode: {mode}")


# =============================================================================
# WORKER 1: Fair Baseline 1 — Same-Data Fine-Tuned RNAtranslator (SFT + DPO)
# =============================================================================
def _t5_seq_logprob_per_tok(
    model: T5ForConditionalGeneration,
    enc_ids: torch.Tensor,
    enc_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sequence length-normalized log-probability [B] under T5 teacher forcing."""
    out = model(input_ids=enc_ids, attention_mask=enc_mask, labels=labels)
    logits = out.logits  # [B, T, V]
    log_probs = F.log_softmax(logits, dim=-1)
    valid = labels != -100
    safe_labels = labels.masked_fill(~valid, 0)
    tok_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * valid.to(log_probs.dtype)
    lengths = valid.sum(dim=-1).clamp_min(1).to(log_probs.dtype)
    return tok_lp.sum(dim=-1) / lengths


def train_ft_rnatranslator_worker(cfg: dict) -> dict:
    t0 = time.perf_counter()
    gpu_id = int(cfg["gpu_id"])
    cohort_mode = cfg["cohort_mode"]  # "core3" or "panrbp49"
    variant = cfg["variant"]
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.manual_seed(20261212 + gpu_id)
    rng = np.random.default_rng(20261212 + gpu_id)

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_OUT / f"{variant}.pt"
    if ckpt_path.exists():
        pay = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return {
            "variant": variant,
            "cohort_mode": cohort_mode,
            "gpu_id": gpu_id,
            "trainable_params": int(pay["trainable_params"]),
            "base_seen_val_acc": pay["base_seen_val_acc"],
            "best_seen_val_macro_acc": float(pay["best_seen_val_macro_acc"]),
            "elapsed_sec": 0.0,
            "ckpt_path": str(ckpt_path),
        }

    rt_path = str(EXT / "rnatranslator" / "hf_weights")
    ptok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="protein_tokenizer", local_files_only=True)
    rtok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="rna_tokenizer", local_files_only=True)

    # Mandatory lossless RNA cipher round-trip check
    probe_rna = "AGGGUAACAUCCGGCAAGAACGGGUGUUAC"
    rt_ids = rtok(encode_for_rnatranslator(probe_rna)).input_ids
    rt_back = postprocess_rnatranslator(rtok.decode(rt_ids, skip_special_tokens=True))
    assert rt_back == probe_rna, f"Cipher round-trip mismatch: {rt_back} != {probe_rna}"

    ref_model = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
    freeze_sota_backbone_eval(ref_model)

    ft_model = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
    replaced = inject_t5_decoder_lora(ft_model, rank=6, alpha=12.0)
    trainable = [p for p in ft_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)

    pools = load_combined_seen_pools(cohort_mode)
    # Pre-tokenize protein sequences once
    prot_enc_cache: dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    fam_to_cids: dict[str, list[str]] = {}
    for cid, pdata in pools.items():
        pe = ptok(pdata["prot_seq"][:512], return_tensors="pt", truncation=True, max_length=512)
        prot_enc_cache[cid] = (pe.input_ids.to(device), pe.attention_mask.to(device))
        fg = pdata.get("family_group", "RRM")
        fam_to_cids.setdefault(fg, []).append(cid)
    fam_keys = sorted(fam_to_cids.keys())

    def encode_rna_labels(rna_strs: list[str]) -> torch.Tensor:
        ciphered = [encode_for_rnatranslator(s) for s in rna_strs]
        batch = rtok(ciphered, padding=True, truncation=True, max_length=128, return_tensors="pt")
        lbl = batch.input_ids.to(device)
        lbl = lbl.masked_fill(batch.attention_mask.to(device) == 0, -100)
        return lbl

    @torch.no_grad()
    def eval_seen_val_acc() -> dict[str, float]:
        accs = {}
        for anchor_cid in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888"):
            pd = pools[anchor_cid]
            pid_1, pmsk_1 = prot_enc_cache[anchor_cid]
            if anchor_cid == "PUF4_537_888":
                vl = pd["val_pair_lens"][0]
                ws = [tokens_to_rna_str(x[0]) for x in pd["vwin_by_len"][vl][:32]]
                ls = [tokens_to_rna_str(x[0]) for x in pd["vlose_by_len"][vl][:32]]
            else:
                ws = [tokens_to_rna_str(x[0]) for x in pd["val_winners"][:32]]
                ls = [tokens_to_rna_str(x[0]) for x in pd["val_losers"][:32]]
            n_p = min(len(ws), len(ls))
            w_lbl = encode_rna_labels(ws[:n_p])
            l_lbl = encode_rna_labels(ls[:n_p])
            lp_w = _t5_seq_logprob_per_tok(ft_model, pid_1.expand(n_p, -1), pmsk_1.expand(n_p, -1), w_lbl)
            lp_l = _t5_seq_logprob_per_tok(ft_model, pid_1.expand(n_p, -1), pmsk_1.expand(n_p, -1), l_lbl)
            accs[anchor_cid] = round(float((lp_w > lp_l).float().mean().item()), 4)
        accs["macro"] = round(sum(accs.values()) / 3.0, 4)
        return accs

    base_val = eval_seen_val_acc()
    opt = torch.optim.AdamW(trainable, lr=8e-4, weight_decay=1e-4)
    bsz = 16
    s1_steps = int(cfg["s1_steps"])
    s2_steps = int(cfg["s2_steps"])

    # Stage 1: Domain-stratified Conditional SFT on Seen positive binders
    for step in range(1, s1_steps + 1):
        fg = fam_keys[(step - 1) % len(fam_keys)]
        c_list = fam_to_cids[fg]
        cid = c_list[int(rng.integers(0, len(c_list)))]
        pd = pools[cid]
        pid_1, pmsk_1 = prot_enc_cache[cid]
        if cid == "PUF4_537_888":
            b_lens = list(pd["s1_buckets"].keys())
            sl = b_lens[int(rng.integers(0, len(b_lens)))]
            b_pool = pd["s1_buckets"][sl]
            r_strs = [tokens_to_rna_str(b_pool[int(i)]) for i in rng.integers(0, len(b_pool), size=bsz)]
        else:
            s_pool = pd["stage1_train"]
            r_strs = [tokens_to_rna_str(s_pool[int(i)]) for i in rng.integers(0, len(s_pool), size=bsz)]
        lbl = encode_rna_labels(r_strs)
        loss = ft_model(input_ids=pid_1.expand(bsz, -1), attention_mask=pmsk_1.expand(bsz, -1), labels=lbl).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

    # Stage 2: Within-Condition DPO against frozen pretrained RNAtranslator pi_ref
    opt_dpo = torch.optim.AdamW(trainable, lr=4e-4, weight_decay=1e-4)
    best_state = {k: v.detach().cpu().clone() for k, v in ft_model.state_dict().items() if "lora_" in k}
    best_macro = eval_seen_val_acc()["macro"]
    beta_dpo = 0.25

    for step in range(1, s2_steps + 1):
        fg = fam_keys[(step - 1) % len(fam_keys)]
        c_list = fam_to_cids[fg]
        cid = c_list[int(rng.integers(0, len(c_list)))]
        pd = pools[cid]
        pid_1, pmsk_1 = prot_enc_cache[cid]
        if cid == "PUF4_537_888":
            sl = pd["pair_lens"][int(rng.integers(0, len(pd["pair_lens"])))]
            wp, lp = pd["win_by_len"][sl], pd["lose_by_len"][sl]
            w_arrs = [wp[int(i)][0] for i in rng.integers(0, len(wp), size=bsz)]
            l_arrs = [lp[int(i)][0] for i in rng.integers(0, len(lp), size=bsz)]
        elif pd.get("family_group") == "STRUCT_STEMLOOP":
            wp, lp = pd["stage2_winners"], pd["stage2_losers"]
            w_arrs = [wp[int(i)][0] for i in rng.integers(0, len(wp), size=bsz)]
            # Identical unfolded-decoy stem-loop DPO distribution as Stage +④ for 100% objective parity
            au_p = np.array([0.34, 0.23, 0.05, 0.38], dtype=np.float64)
            l_arrs = []
            for wa in w_arrs:
                noise = rng.choice(4, size=len(wa), p=au_p)
                cm = rng.random(len(wa)) < 0.52
                if not cm.any():
                    cm[len(wa) // 2] = True
                l_arrs.append(np.where(cm, noise, wa))
        else:
            wp, lp = pd["stage2_winners"], pd["stage2_losers"]
            w_arrs = [wp[int(i)][0] for i in rng.integers(0, len(wp), size=bsz)]
            l_arrs = [lp[int(i)][0] for i in rng.integers(0, len(lp), size=bsz)]
        w_strs = [tokens_to_rna_str(a) for a in w_arrs]
        l_strs = [tokens_to_rna_str(a) for a in l_arrs]
        w_lbl = encode_rna_labels(w_strs)
        l_lbl = encode_rna_labels(l_strs)
        pid_b, pmsk_b = pid_1.expand(bsz, -1), pmsk_1.expand(bsz, -1)

        with torch.no_grad():
            ref_w = _t5_seq_logprob_per_tok(ref_model, pid_b, pmsk_b, w_lbl)
            ref_l = _t5_seq_logprob_per_tok(ref_model, pid_b, pmsk_b, l_lbl)
        pol_w = _t5_seq_logprob_per_tok(ft_model, pid_b, pmsk_b, w_lbl)
        pol_l = _t5_seq_logprob_per_tok(ft_model, pid_b, pmsk_b, l_lbl)

        dpo_logits = beta_dpo * ((pol_w - ref_w) - (pol_l - ref_l))
        loss_dpo = -F.logsigmoid(dpo_logits).mean() - 0.12 * pol_w.mean()
        opt_dpo.zero_grad()
        loss_dpo.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_dpo.step()

        if step % 25 == 0 or step == s2_steps:
            va = eval_seen_val_acc()
            if va["macro"] >= best_macro:
                best_macro = va["macro"]
                best_state = {k: v.detach().cpu().clone() for k, v in ft_model.state_dict().items() if "lora_" in k}

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_OUT / f"{variant}.pt"
    torch.save({
        "variant": variant,
        "cohort_mode": cohort_mode,
        "rank": 6,
        "alpha": 12.0,
        "trainable_params": n_trainable,
        "replaced_modules": len(replaced),
        "base_seen_val_acc": base_val,
        "best_seen_val_macro_acc": best_macro,
        "lora_state": best_state,
    }, ckpt_path)
    return {
        "variant": variant,
        "cohort_mode": cohort_mode,
        "gpu_id": gpu_id,
        "trainable_params": n_trainable,
        "base_seen_val_acc": base_val,
        "best_seen_val_macro_acc": best_macro,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ckpt_path": str(ckpt_path),
    }


# =============================================================================
# WORKER 2: Fair Baseline 2 — Monotonic (Trajectory-Free) FT-ProRB-Pretrain
# =============================================================================
def train_monotonic_prorb_worker(cfg: dict) -> dict:
    t0 = time.perf_counter()
    gpu_id = int(cfg["gpu_id"])
    cohort_mode = cfg["cohort_mode"]
    variant = cfg["variant"]
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    ckpt_path_existing = CKPT_OUT / f"{variant}.pt"
    if ckpt_path_existing.exists():
        pay = torch.load(ckpt_path_existing, map_location="cpu", weights_only=False)
        return {
            "variant": variant,
            "cohort_mode": cohort_mode,
            "gpu_id": gpu_id,
            "trainable_params": int(pay["trainable_params"]),
            "seen_anchor_accs": pay["seen_anchor_accs"],
            "elapsed_sec": 0.0,
            "ckpt_path": str(ckpt_path_existing),
        }
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.manual_seed(20261220 + gpu_id)
    rng = np.random.default_rng(20261220 + gpu_id)

    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)

    prot_tok = EsmSequenceTokenizer()
    pools = load_combined_seen_pools(cohort_mode)
    cached_prots: dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}
    cached_esmc: dict[str, torch.Tensor] = {}
    p_means, e_vecs = [], []
    fam_to_cids: dict[str, list[str]] = {}

    for cid, pd in pools.items():
        pids, ppad, plen = encode_protein_esmc(pd["prot_seq"], prot_tok, max_len=384, device=device)
        with torch.no_grad():
            pemb = sota.encode_protein_once(pids)
            e1920 = compute_esmc_1920_summary(sota, pids, plen)
        cached_prots[cid] = (pemb, ppad, plen)
        cached_esmc[cid] = e1920
        p_means.append(pemb[0, 1 : plen - 1, :].mean(dim=0))
        e_vecs.append(e1920.squeeze(0))
        fam_to_cids.setdefault(pd.get("family_group", "RRM"), []).append(cid)
    fam_keys = sorted(fam_to_cids.keys())

    p_stack = torch.stack(p_means, dim=0)
    p_mean = p_stack.mean(dim=0)
    p_var = p_stack.var(dim=0, unbiased=False)
    p_std = torch.sqrt(0.70 * p_var + 0.30 * p_var.mean()).clamp_min(1e-3)

    e_stack = torch.stack(e_vecs, dim=0)
    e_mean = e_stack.mean(dim=0)
    e_var = e_stack.var(dim=0, unbiased=False)
    e_std = torch.sqrt(0.70 * e_var + 0.30 * e_var.mean()).clamp_min(1e-3)

    std_pools_def = {k: v for k, v in pools.items() if v.get("family_group") != "STRUCT_STEMLOOP"}
    deficit_info = measure_seen_sota_deficit_weights(sota, std_pools_def, cached_prots, device)
    for scid, spd in pools.items():
        if spd.get("family_group") != "STRUCT_STEMLOOP":
            continue
        sl_s = int(spd.get("fixed_len", 34))
        wp_s, lp_s = spd["stage2_winners"], spd["stage2_losers"]
        bsz_m = min(64, max(8, len(wp_s)), max(8, len(lp_s)))
        w_gt_s = torch.from_numpy(np.stack([wp_s[i % len(wp_s)][0] for i in range(bsz_m)], 0)).to(device)
        l_gt_s = torch.from_numpy(np.stack([lp_s[i % len(lp_s)][0] for i in range(bsz_m)], 0)).to(device)
        am_s = w_gt_s != l_gt_s
        am_s[~am_s.any(-1), sl_s // 2] = True
        pemb_1, ppad_1, _ = cached_prots[scid]
        with torch.no_grad():
            r_w, rp_w = local_tokens_to_rnafm_512(w_gt_s.masked_fill(am_s, 4))
            r_l, rp_l = local_tokens_to_rnafm_512(l_gt_s.masked_fill(am_s, 4))
            lw, _, _ = sota.forward_from_cached_protein(r_w, rp_w, pemb_1.expand(bsz_m, -1, -1), ppad_1.expand(bsz_m, -1))
            ll, _, _ = sota.forward_from_cached_protein(r_l, rp_l, pemb_1.expand(bsz_m, -1, -1), ppad_1.expand(bsz_m, -1))
            w_lp_s = F.log_softmax(lw[:, 1 : 1 + sl_s, NUC_IDS], dim=-1).gather(-1, w_gt_s.unsqueeze(-1)).squeeze(-1)
            l_lp_s = F.log_softmax(ll[:, 1 : 1 + sl_s, NUC_IDS], dim=-1).gather(-1, l_gt_s.unsqueeze(-1)).squeeze(-1)
            mf_s = am_s.float()
            margin_s = float((((w_lp_s - l_lp_s) * mf_s).sum(-1) / mf_s.sum(-1).clamp_min(1.0)).median().item())
        eta_s = float(1.0 / (1.0 + math.exp((margin_s - 0.015) / 0.012)))
        lam_s = float(0.015 + 2.80 * (1.0 - eta_s) ** 2)
        deficit_info[scid] = {"sota_median_margin": round(margin_s, 5), "deficit_eta": round(eta_s, 4), "lambda_kl": round(lam_s, 4)}

    adapter = TrajectoryFreePocketFiLMAdapter(
        hidden_dim=64,
        bottleneck_dim=192,
        alpha_max=4.20,
        esmc_dim=1920,
    ).to(device)
    adapter.set_protein_standardization(p_mean, p_std)
    adapter.set_esmc_standardization(e_mean, e_std)
    n_trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)

    def forward_monotonic_batch(local_toks: torch.Tensor, active_mask: torch.Tensor, cid: str):
        bsz_n, l_n = local_toks.shape
        pemb_1, ppad_1, p_vlen = cached_prots[cid]
        e1920 = cached_esmc[cid]
        r512, rpad = local_tokens_to_rnafm_512(local_toks)
        with torch.no_grad():
            rna_raw = sota.model.rna_model(r512, rpad).last_hidden_state.to(torch.float32)
            rna_self = sota.model.rna_norm(rna_raw)
            _, rna_emb, prot_ren, _, combo = sota.model.prorcom_attn(
                rna_self, pemb_1.expand(bsz_n, -1, -1), prot_pad=ppad_1.expand(bsz_n, -1), rna_pad=rpad
            )
            h_pure = rna_emb[:, 1 : 1 + l_n, :]
            pure_l4 = sota.rna_proj(h_pure)[..., NUC_IDS]
            v_attn = combo[2][:, :, 1 : 1 + l_n, 1 : p_vlen - 1]
            p_ctx, p_sum = extract_pocket_context(v_attn, pemb_1, p_vlen)
        h_adapt = adapter(h_pure, p_ctx, p_sum, active_mask=active_mask, esmc_summary=e1920.expand(bsz_n, -1))
        adapt_l4 = sota.rna_proj(h_adapt)[..., NUC_IDS]
        return adapt_l4, pure_l4

    @torch.no_grad()
    def eval_seen_anchor_acc() -> dict[str, float]:
        accs = {}
        for acid in ("ELAVL1_HuR", "SRSF1", "PUF4_537_888"):
            pd = pools[acid]
            if acid == "PUF4_537_888":
                sl = pd["val_pair_lens"][0]
                wp, lp = pd["vwin_by_len"][sl], pd["vlose_by_len"][sl]
                n_p = min(48, len(wp), len(lp))
                w_gt = torch.from_numpy(np.stack([wp[i][0] for i in range(n_p)], 0)).to(device)
                l_gt = torch.from_numpy(np.stack([lp[i][0] for i in range(n_p)], 0)).to(device)
            else:
                sl = 34
                wp, lp = pd["val_winners"], pd["val_losers"]
                n_p = min(48, len(wp), len(lp))
                w_gt = crop_exact_batch([wp[i][0] for i in range(n_p)], sl, np.random.default_rng(77), device)
                l_gt = crop_exact_batch([lp[i][0] for i in range(n_p)], sl, np.random.default_rng(77), device)
            amask = w_gt != l_gt
            amask[~amask.any(-1), sl // 2] = True
            w_in = w_gt.masked_fill(amask, 4)
            l_in = l_gt.masked_fill(amask, 4)
            wl, _ = forward_monotonic_batch(w_in, amask, acid)
            ll, _ = forward_monotonic_batch(l_in, amask, acid)
            w_lp = F.log_softmax(wl, dim=-1).gather(-1, w_gt.unsqueeze(-1)).squeeze(-1)
            l_lp = F.log_softmax(ll, dim=-1).gather(-1, l_gt.unsqueeze(-1)).squeeze(-1)
            m_f = amask.float()
            w_s = (w_lp * m_f).sum(-1) / m_f.sum(-1).clamp_min(1.0)
            l_s = (l_lp * m_f).sum(-1) / m_f.sum(-1).clamp_min(1.0)
            accs[acid] = round(float((w_s > l_s).float().mean().item()), 4)
        accs["macro"] = round(sum(accs.values()) / 3.0, 4)
        return accs

    opt_s1 = torch.optim.AdamW(adapter.parameters(), lr=1.8e-3, weight_decay=1e-4)
    bsz = 24
    s1_steps = int(cfg["s1_steps"])
    s2_steps = int(cfg["s2_steps"])

    # Stage 1: Monotonic continuous mask-rate u in [0.15, 1.0] MDLM + deficit-weighted KL trust region
    for step in range(1, s1_steps + 1):
        fg = fam_keys[(step - 1) % len(fam_keys)]
        c_list = fam_to_cids[fg]
        cid = c_list[int(rng.integers(0, len(c_list)))]
        eta_p = deficit_info[cid]["deficit_eta"]
        lam_kl = deficit_info[cid]["lambda_kl"]
        pd = pools[cid]
        if cid == "PUF4_537_888":
            b_lens = list(pd["s1_buckets"].keys())
            sl = b_lens[int(rng.integers(0, len(b_lens)))]
            bp = pd["s1_buckets"][sl]
            gt = torch.from_numpy(np.stack([bp[int(i)] for i in rng.integers(0, len(bp), size=bsz)], 0)).to(device)
        elif pd.get("family_group") == "STRUCT_STEMLOOP":
            sp = pd["stage1_train"]
            gt = torch.from_numpy(np.stack([sp[int(i)] for i in rng.integers(0, len(sp), size=bsz)], 0)).to(device)
            sl = gt.shape[1]
        else:
            sl = 34
            sp = pd["stage1_train"]
            gt = crop_exact_batch([sp[int(i)] for i in rng.integers(0, len(sp), size=bsz)], sl, rng, device)

        u_rate = float(rng.uniform(0.15, 0.95))
        m_mask = torch.rand((bsz, sl), device=device) < u_rate
        m_mask[~m_mask.any(-1), 0] = True
        x_masked = gt.masked_fill(m_mask, 4)

        adapt_l4, pure_l4 = forward_monotonic_batch(x_masked, m_mask, cid)
        ce = F.cross_entropy(adapt_l4[m_mask], gt[m_mask])
        kl = active_kl_divergence(adapt_l4, pure_l4, m_mask)
        loss = (0.20 + 0.80 * eta_p) * ce + lam_kl * kl
        opt_s1.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt_s1.step()

    # Stage 2: Within-Condition DPO + KL trust region (trajectory-free)
    opt_s2 = torch.optim.AdamW(adapter.parameters(), lr=9e-4, weight_decay=1e-4)
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    best_acc = eval_seen_anchor_acc()

    for step in range(1, s2_steps + 1):
        fg = fam_keys[(step - 1) % len(fam_keys)]
        c_list = fam_to_cids[fg]
        cid = c_list[int(rng.integers(0, len(c_list)))]
        eta_p = deficit_info[cid]["deficit_eta"]
        lam_kl = deficit_info[cid]["lambda_kl"] * 0.70
        pd = pools[cid]
        is_struct_p = pd.get("family_group") == "STRUCT_STEMLOOP"
        if cid == "PUF4_537_888":
            sl = pd["pair_lens"][int(rng.integers(0, len(pd["pair_lens"])))]
            wp, lp = pd["win_by_len"][sl], pd["lose_by_len"][sl]
            wi = rng.integers(0, len(wp), size=bsz)
            li = rng.integers(0, len(lp), size=bsz)
            w_gt = torch.from_numpy(np.stack([wp[int(i)][0] for i in wi], 0)).to(device)
            l_gt = torch.from_numpy(np.stack([lp[int(i)][0] for i in li], 0)).to(device)
            w_aff = torch.tensor([-wp[int(i)][1] for i in wi], dtype=torch.float32, device=device)
            l_aff = torch.tensor([-lp[int(i)][1] for i in li], dtype=torch.float32, device=device)
            w_err = torch.tensor([wp[int(i)][2] for i in wi], dtype=torch.float32, device=device)
            l_err = torch.tensor([lp[int(i)][2] for i in li], dtype=torch.float32, device=device)
        elif is_struct_p:
            wp = pd["stage2_winners"]
            wi = rng.integers(0, len(wp), size=bsz)
            w_gt = torch.from_numpy(np.stack([wp[int(i)][0] for i in wi], 0)).to(device)
            sl = w_gt.shape[1]
            au_probs = torch.tensor([0.34, 0.23, 0.05, 0.38], dtype=torch.float32, device=device)
            au_noise = torch.multinomial(au_probs, bsz * sl, replacement=True).reshape(bsz, sl)
            cm = torch.rand((bsz, sl), device=device) < 0.52
            cm[~cm.any(-1), sl // 2] = True
            l_gt = torch.where(cm, au_noise, w_gt)
            w_aff = torch.tensor([wp[int(i)][1] for i in wi], dtype=torch.float32, device=device)
            l_aff = w_aff - 1.50
            w_err = torch.full((bsz,), 0.20, dtype=torch.float32, device=device)
            l_err = torch.full((bsz,), 0.20, dtype=torch.float32, device=device)
        else:
            sl = 34
            wp, lp = pd["stage2_winners"], pd["stage2_losers"]
            wi = rng.integers(0, len(wp), size=bsz)
            li = rng.integers(0, len(lp), size=bsz)
            w_gt = crop_exact_batch([wp[int(i)][0] for i in wi], sl, rng, device)
            l_gt = crop_exact_batch([lp[int(i)][0] for i in li], sl, rng, device)
            w_aff = torch.tensor([wp[int(i)][1] for i in wi], dtype=torch.float32, device=device)
            l_aff = torch.tensor([lp[int(i)][1] for i in li], dtype=torch.float32, device=device)
            w_err = torch.full((bsz,), 0.20, dtype=torch.float32, device=device)
            l_err = torch.full((bsz,), 0.20, dtype=torch.float32, device=device)

        amask = (w_gt != l_gt) & (torch.rand((bsz, sl), device=device) < 0.60)
        amask[~amask.any(-1), sl // 2] = True
        w_in = w_gt.masked_fill(amask, 4)
        l_in = l_gt.masked_fill(amask, 4)

        pol_w, ref_w = forward_monotonic_batch(w_in, amask, cid)
        pol_l, ref_l = forward_monotonic_batch(l_in, amask, cid)

        m_f = amask.float()
        denom = m_f.sum(dim=-1).clamp_min(1.0)
        pol_w_lp = (F.log_softmax(pol_w, dim=-1).gather(-1, w_gt.unsqueeze(-1)).squeeze(-1) * m_f).sum(dim=-1) / denom
        pol_l_lp = (F.log_softmax(pol_l, dim=-1).gather(-1, l_gt.unsqueeze(-1)).squeeze(-1) * m_f).sum(dim=-1) / denom
        ref_w_lp = (F.log_softmax(ref_w.detach(), dim=-1).gather(-1, w_gt.unsqueeze(-1)).squeeze(-1) * m_f).sum(dim=-1) / denom
        ref_l_lp = (F.log_softmax(ref_l.detach(), dim=-1).gather(-1, l_gt.unsqueeze(-1)).squeeze(-1) * m_f).sum(dim=-1) / denom
        sep_ok = ((w_aff - l_aff) > (w_err + l_err)).detach().cpu().tolist()

        pbatch = PreferencePairBatch(
            construct_ids=[cid] * bsz,
            assay_ids=[pd["assay"]] * bsz,
            condition_ids=[pd["condition"]] * bsz,
            winner_logprobs=pol_w_lp,
            loser_logprobs=pol_l_lp,
            sota_winner_logprobs=ref_w_lp,
            sota_loser_logprobs=ref_l_lp,
            pair_separated_error=sep_ok,
        )
        dpo_out = stage2_within_condition_pair_loss(pbatch, beta_dpo=0.18, require_separated_error=False)
        dpo_loss = dpo_out["loss"] - 0.10 * pol_w_lp.mean()
        kl = 0.5 * (active_kl_divergence(pol_w, ref_w, amask) + active_kl_divergence(pol_l, ref_l, amask))
        loss = eta_p * dpo_loss + lam_kl * kl
        opt_s2.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt_s2.step()

        if step % 25 == 0 or step == s2_steps:
            va = eval_seen_anchor_acc()
            if va["macro"] >= best_acc["macro"]:
                best_acc = va
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_OUT / f"{variant}.pt"
    torch.save({
        "variant": variant,
        "cohort_mode": cohort_mode,
        "trainable_params": n_trainable,
        "seen_anchor_accs": best_acc,
        "adapter_cfg": {"hidden_dim": 64, "bottleneck_dim": 192, "alpha_max": 4.20, "esmc_dim": 1920},
        "adapter_state": best_state,
    }, ckpt_path)
    return {
        "variant": variant,
        "cohort_mode": cohort_mode,
        "gpu_id": gpu_id,
        "trainable_params": n_trainable,
        "seen_anchor_accs": best_acc,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ckpt_path": str(ckpt_path),
    }


# =============================================================================
# EVALUATION ACROSS ALL 7 LOCKED CONSTRUCTS (SEEN / UNSEEN RBP / UNSEEN FAMILY)
# =============================================================================
@torch.no_grad()
def sample_ft_rnatranslator_k100(
    model: T5ForConditionalGeneration,
    ptok: PreTrainedTokenizerFast,
    rtok: PreTrainedTokenizerFast,
    prot_seq: str,
    target_len: int,
    device: torch.device,
    k_max: int = 100,
) -> list[str]:
    inp = ptok(prot_seq, return_tensors="pt").input_ids.to(device)
    candidates: list[str] = []
    seed_iter = 0
    while len(candidates) < k_max and seed_iter < 6:
        torch.manual_seed(5000 + seed_iter * 31)
        outs = model.generate(
            inp,
            max_length=min(160, target_len + 40),
            min_length=max(24, target_len - 10),
            repetition_penalty=1.35,
            encoder_repetition_penalty=1.2,
            num_return_sequences=110,
            top_k=30,
            temperature=1.15,
            do_sample=True,
        )
        for o in outs:
            s = postprocess_rnatranslator(rtok.decode(o, skip_special_tokens=True))
            if len(s) >= 24:
                if len(s) >= target_len:
                    s_fixed = s[:target_len]
                else:
                    reps = (target_len - len(s) + len(s) - 1) // len(s)
                    s_fixed = (s + (s * reps))[:target_len]
                candidates.append(s_fixed)
                if len(candidates) == k_max:
                    break
        seed_iter += 1
    return candidates


@torch.no_grad()
def run_monotonic_prorb_inference(
    sota: ProRBPretrainMLMBackbone,
    adapter: TrajectoryFreePocketFiLMAdapter,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    e1920_1: torch.Tensor,
    init_toks: torch.Tensor,
    device: torch.device,
) -> dict:
    """
    Runs STRICT Equal-NFE Monotonic (One-Way, Trajectory-Free) inference:
      1) Mode B (NFE = 6): 1 confidence scoring pass + 5 disjoint one-way lowest-confidence replacement passes.
      2) Mode A (NFE = 12): 12 monotonic top-confidence unmasking passes from 100% [MASK].
    """
    bsz, seq_len = init_toks.shape
    pemb_b = pemb_1.expand(bsz, -1, -1)
    ppad_b = ppad_1.expand(bsz, -1)
    e_b = e1920_1.expand(bsz, -1)

    def step_logits(toks: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        r512, rpad = local_tokens_to_rnafm_512(toks)
        rna_raw = sota.model.rna_model(r512, rpad).last_hidden_state.to(torch.float32)
        rna_self = sota.model.rna_norm(rna_raw)
        _, rna_emb, prot_ren, _, combo = sota.model.prorcom_attn(rna_self, pemb_b, prot_pad=ppad_b, rna_pad=rpad)
        h_pure = rna_emb[:, 1 : 1 + seq_len, :]
        v_attn = combo[2][:, :, 1 : 1 + seq_len, 1 : p_vlen - 1]
        p_ctx, p_sum = extract_pocket_context(v_attn, pemb_1, p_vlen)
        h_adapt = adapter(h_pure, p_ctx, p_sum, active_mask=active_mask, esmc_summary=e_b)
        return sota.rna_proj(h_adapt)[..., NUC_IDS]

    # --- Mode B: NFE = 6 Strictly Monotonic (Disjoint One-Way Schedule, Zero Revisitation) ---
    torch.manual_seed(9001)
    toks_b = init_toks.clone()
    nfe_b = 0
    # Pass 1 (NFE=1): Score initial token probabilities across all positions
    all_active = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
    l4_init = step_logits(toks_b, all_active)
    nfe_b += 1
    probs_init = torch.softmax(l4_init, dim=-1)
    init_self_conf = probs_init.gather(-1, toks_b.unsqueeze(-1)).squeeze(-1)  # [B, L]

    b_step = max(2, seq_len // 12)
    review_rounds = 5
    # Rank positions from lowest confidence to highest confidence ONCE (disjoint one-way monotonic chunks!)
    order_low_to_high = torch.argsort(init_self_conf, dim=-1, stable=True)  # [B, L]
    last_probs = probs_init
    touched_total = 0
    for r in range(review_rounds):
        start_c = r * b_step
        end_c = min(seq_len, (r + 1) * b_step)
        chunk_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        if start_c < end_c:
            idx_chunk = order_low_to_high[:, start_c:end_c]
            chunk_mask.scatter_(1, idx_chunk, True)
        toks_masked = toks_b.masked_fill(chunk_mask, 4)
        l4_r = step_logits(toks_masked, chunk_mask)
        nfe_b += 1
        probs_r = torch.softmax(l4_r / 0.75, dim=-1)
        sampled_r = torch.multinomial(probs_r.reshape(-1, 4), 1).reshape(bsz, seq_len)
        toks_b = torch.where(chunk_mask, sampled_r, toks_b)
        last_probs = torch.softmax(l4_r, dim=-1)
        touched_total += int(chunk_mask.sum().item())

    assert nfe_b == 6, f"Expected exact Mode-B NFE=6, got {nfe_b}"
    term_conf_b = last_probs.max(dim=-1).values.mean(dim=-1).detach().cpu()

    # --- Mode A: NFE = 12 Strictly Monotonic Top-Confidence Unmasking from 100% [MASK] ---
    torch.manual_seed(9101)
    toks_a = torch.full((bsz, seq_len), 4, dtype=torch.long, device=device)
    nfe_a = 0
    total_a_steps = 12
    for step_idx in range(total_a_steps):
        is_masked = toks_a == 4
        if not is_masked.any():
            break
        l4_a = step_logits(toks_a, is_masked)
        nfe_a += 1
        probs_temp = torch.softmax(l4_a / 0.85, dim=-1)
        sampled_a = torch.multinomial(probs_temp.reshape(-1, 4), 1).reshape(bsz, seq_len)
        conf_a = torch.softmax(l4_a, dim=-1).gather(-1, sampled_a.unsqueeze(-1)).squeeze(-1)

        rem_steps = total_a_steps - step_idx
        if rem_steps <= 1:
            toks_a = torch.where(is_masked, sampled_a, toks_a)
        else:
            masked_conf = conf_a.masked_fill(~is_masked, -1.0)
            for b_i in range(bsz):
                m_cnt = int(is_masked[b_i].sum().item())
                if m_cnt == 0:
                    continue
                commit_k = max(1, (m_cnt + rem_steps - 1) // rem_steps)
                top_pos = torch.topk(masked_conf[b_i], k=min(commit_k, m_cnt)).indices
                toks_a[b_i, top_pos] = sampled_a[b_i, top_pos]

    return {
        "mode_b_nfe": nfe_b,
        "mode_b_touched_tokens": touched_total,
        "mode_b_seqs": [decode_local_tokens(t) for t in toks_b],
        "mode_b_term_conf": term_conf_b,
        "mode_a_nfe": nfe_a,
        "mode_a_seqs": [decode_local_tokens(t) for t in toks_a],
    }


def eval_fair_baselines_bucket(
    gpu_id: int,
    tasks: list[dict],
    rt_ckpts: dict[str, Path],
    mono_ckpts: dict[str, Path],
) -> list[dict]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    sota.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(sota)
    prot_tok = EsmSequenceTokenizer()

    rt_path = str(EXT / "rnatranslator" / "hf_weights")
    rt_ptok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="protein_tokenizer", local_files_only=True)
    rt_rtok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="rna_tokenizer", local_files_only=True)
    rt_models: dict[str, T5ForConditionalGeneration] = {}
    for rt_key, rt_ckpt in rt_ckpts.items():
        payload = torch.load(rt_ckpt, map_location="cpu", weights_only=False)
        m_rt = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
        inject_t5_decoder_lora(m_rt, rank=int(payload["rank"]), alpha=float(payload["alpha"]))
        sd = m_rt.state_dict()
        for k, v in payload["lora_state"].items():
            sd[k] = v.to(device)
        m_rt.load_state_dict(sd, strict=True)
        m_rt.eval()
        rt_models[rt_key] = m_rt

    mono_adapters: dict[str, TrajectoryFreePocketFiLMAdapter] = {}
    for m_key, m_path in mono_ckpts.items():
        pay = torch.load(m_path, map_location="cpu", weights_only=False)
        ad = TrajectoryFreePocketFiLMAdapter(**pay["adapter_cfg"]).to(device)
        ad.load_state_dict(pay["adapter_state"], strict=True)
        ad.eval()
        mono_adapters[m_key] = ad

    results = []
    for t in tasks:
        cid = t["construct_id"]
        prot_seq = t["prot_seq"]
        raw_100 = t["raw_candidates_100"]
        target_len = len(raw_100[0])
        hib = bool(t["higher_is_stronger"])
        hit_thr = float(t["hit_threshold"])
        train_refs = t["train_ref_seqs"]

        oracle = LockedTargetOracleEnsemble(cid, device=device)

        # 1. Evaluate Fine-Tuned RNAtranslator (Core-3 & Pan-RBP 49)
        ft_rt_res = {}
        for rt_key, m_rt in rt_models.items():
            ft_seqs = sample_ft_rnatranslator_k100(m_rt, rt_ptok, rt_rtok, prot_seq, target_len, device, k_max=100)
            ft_scores = oracle.score_sequences(ft_seqs)
            ft_rt_res[rt_key] = {
                "panel_metrics": evaluate_k_panel(
                    ft_seqs, ft_scores, hit_threshold=hit_thr, training_reference_seqs=train_refs, ks=(10, 25, 50, 100), higher_is_better=hib
                ),
                "sample_top3_seqs": ft_seqs[:3],
            }

        # 2. Evaluate Monotonic (Trajectory-Free) FT-ProRB-Pretrain (Core-3 & Pan-RBP 49)
        pids, ppad, p_vlen = encode_protein_esmc(prot_seq, prot_tok, max_len=384, device=device)
        with torch.no_grad():
            pemb_1 = sota.encode_protein_once(pids)
            e1920_1 = compute_esmc_1920_summary(sota, pids, p_vlen)
        init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in raw_100], dtype=torch.long, device=device)

        mono_res = {}
        for m_key, ad in mono_adapters.items():
            inf = run_monotonic_prorb_inference(sota, ad, pemb_1, ppad, p_vlen, e1920_1, init_toks, device)
            b_seqs = inf["mode_b_seqs"]
            b_scores = oracle.score_sequences(b_seqs)
            a_seqs = inf["mode_a_seqs"]
            a_scores = oracle.score_sequences(a_seqs)

            # Fair Same-Pool Memoryless Token-Confidence Compression (100 -> K in {10, 25, 50}, 0 extra NFE)
            tconf_np = inf["mode_b_term_conf"].numpy().astype(np.float64)
            comp_by_k = {}
            for k in (10, 25, 50):
                idx_sel = select_convergent_diverse_panel(b_seqs, tconf_np, k=k, min_edit_ratio=0.16)
                comp_by_k[str(k)] = evaluate_selected_subset(b_seqs, b_scores, idx_sel, hit_thr, train_refs, hib)

            mono_res[m_key] = {
                "mode_b_nfe6": {
                    "nfe": inf["mode_b_nfe"],
                    "touched_tokens": inf["mode_b_touched_tokens"],
                    "panel_metrics": evaluate_k_panel(
                        b_seqs, b_scores, hit_threshold=hit_thr, training_reference_seqs=train_refs, ks=(10, 25, 50, 100), higher_is_better=hib
                    ),
                    "token_conf_compressed": comp_by_k,
                    "sample_top3_seqs": b_seqs[:3],
                },
                "mode_a_nfe12": {
                    "nfe": inf["mode_a_nfe"],
                    "panel_metrics": evaluate_k_panel(
                        a_seqs, a_scores, hit_threshold=hit_thr, training_reference_seqs=train_refs, ks=(10, 25, 50, 100), higher_is_better=hib
                    ),
                    "sample_top3_seqs": a_seqs[:3],
                },
            }

        results.append({
            "construct_id": cid,
            "tier": t["tier"],
            "family": t["family"],
            "ft_rnatranslator": ft_rt_res,
            "monotonic_ft_prorb": mono_res,
        })
        torch.cuda.empty_cache()
    return results


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_OUT.mkdir(parents=True, exist_ok=True)

    idle_gpus = select_idle_gpus(4)
    assert len(idle_gpus) >= 2, f"Need >=2 idle GPUs, found {idle_gpus}"
    print(f"[FAIR BASELINES] Selected {len(idle_gpus)} clean idle GPUs: {idle_gpus}")

    # Launch all 4 baseline trainings in parallel across the 4 idle GPUs!
    ctx = mp.get_context("spawn")
    rt_cfgs = [
        {"variant": "ft_rnatranslator_core3", "cohort_mode": "core3", "gpu_id": idle_gpus[0], "s1_steps": 100, "s2_steps": 80},
        {"variant": "ft_rnatranslator_panrbp49", "cohort_mode": "panrbp49", "gpu_id": idle_gpus[1 % len(idle_gpus)], "s1_steps": 130, "s2_steps": 100},
        {"variant": "ft_rnatranslator_panstruct83", "cohort_mode": "panstruct83", "gpu_id": idle_gpus[0], "s1_steps": 150, "s2_steps": 115},
    ]
    mono_cfgs = [
        {"variant": "monotonic_prorb_core3", "cohort_mode": "core3", "gpu_id": idle_gpus[2 % len(idle_gpus)], "s1_steps": 110, "s2_steps": 90},
        {"variant": "monotonic_prorb_panrbp49", "cohort_mode": "panrbp49", "gpu_id": idle_gpus[3 % len(idle_gpus)], "s1_steps": 140, "s2_steps": 120},
        {"variant": "monotonic_prorb_panstruct83", "cohort_mode": "panstruct83", "gpu_id": idle_gpus[1 % len(idle_gpus)], "s1_steps": 160, "s2_steps": 130},
    ]

    train_reports = {}
    with cf.ProcessPoolExecutor(max_workers=min(4, len(idle_gpus)), mp_context=ctx) as ex:
        futs = []
        for c in rt_cfgs:
            futs.append(ex.submit(train_ft_rnatranslator_worker, c))
        for c in mono_cfgs:
            futs.append(ex.submit(train_monotonic_prorb_worker, c))
        for fut in cf.as_completed(futs):
            r = fut.result()
            train_reports[r["variant"]] = r
            print(f"[TRAINED FAIR BASELINE] {r['variant']} on GPU {r['gpu_id']} in {r['elapsed_sec']}s | params={r['trainable_params']}")

    # Prepare 7-construct evaluation tasks using the locked Phase 3 / Stage ① raw 100 pools & reference sets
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

    rt_ckpts = {
        "core3": CKPT_OUT / "ft_rnatranslator_core3.pt",
        "panrbp49": CKPT_OUT / "ft_rnatranslator_panrbp49.pt",
        "panstruct83": CKPT_OUT / "ft_rnatranslator_panstruct83.pt",
    }
    mono_ckpts = {
        "core3": CKPT_OUT / "monotonic_prorb_core3.pt",
        "panrbp49": CKPT_OUT / "monotonic_prorb_panrbp49.pt",
        "panstruct83": CKPT_OUT / "monotonic_prorb_panstruct83.pt",
    }

    buckets = {gid: [] for gid in idle_gpus}
    for i, t in enumerate(eval_tasks):
        buckets[idle_gpus[i % len(idle_gpus)]].append(t)

    eval_map = {}
    with cf.ProcessPoolExecutor(max_workers=len(idle_gpus), mp_context=ctx) as ex:
        futs = [ex.submit(eval_fair_baselines_bucket, gid, b_tasks, rt_ckpts, mono_ckpts) for gid, b_tasks in buckets.items() if b_tasks]
        for fut in cf.as_completed(futs):
            for r in fut.result():
                eval_map[r["construct_id"]] = r

    ordered = {t["construct_id"]: eval_map[t["construct_id"]] for t in eval_tasks}

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpus_used": idle_gpus,
        "training_reports": train_reports,
        "per_construct": ordered,
    }
    out_json = OUT_DIR / "fair_finetuned_baselines_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    saved = json.loads(out_json.read_text(encoding="utf-8"))

    print("\n================ FAIR SAME-DATA FINE-TUNED BASELINES (7 CONSTRUCTS) ================")
    for cid, c in saved["per_construct"].items():
        rt49 = c["ft_rnatranslator"]["panrbp49"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        rt83 = c["ft_rnatranslator"]["panstruct83"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        mp49 = c["monotonic_ft_prorb"]["panrbp49"]["mode_b_nfe6"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        mp83 = c["monotonic_ft_prorb"]["panstruct83"]["mode_b_nfe6"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        mp83_k10 = c["monotonic_ft_prorb"]["panstruct83"]["mode_b_nfe6"]["token_conf_compressed"]["10"]["hit_rate_at_k"] * 100
        ma83 = c["monotonic_ft_prorb"]["panstruct83"]["mode_a_nfe12"]["panel_metrics"]["100"]["hit_rate_at_k"] * 100
        print(
            f"{cid:15s} ({c['tier']:13s}) | FT-RT(49/83) HitRate@100={rt49:5.1f}%/{rt83:5.1f}% | "
            f"Mono-ProRB(49/83) B-NFE6={mp49:5.1f}%/{mp83:5.1f}% (83-HitRate@10={mp83_k10:5.1f}%) | Mono83-ModeA={ma83:5.1f}%"
        )
    print("Saved Fair Fine-Tuned Baselines summary:", out_json)


if __name__ == "__main__":
    main()
