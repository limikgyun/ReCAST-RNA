"""
Standalone Upstream Backbone Loader and End-to-End Inference Runner for ReCAST-RNA.

Supports both manuscript inference modes under one unified, zero-evaluator interface:
  1. `panstruct83`: Frozen `RNAtranslator` draft + 6-pass regime-adaptive structural remasking
     (`StructureCoupledTrustResidualAdapter` + `NonMonotonicRemaskingGate`) + per-candidate `<55%`
     guarded terminal trajectory-stability (`C_traj`) top-K selection.
  2. `panrbp300-adaptive-n`: `PanRBP-300` Sparse Role-MoE + nucleotide-level `ViennaRNA` BPP fusion +
     faithful Two-Level `Adaptive-n` refinement (`Phi_int`, annealed threshold-relaxed Metropolis
     accept/revert, hard `Tier-A` non-degradation barrier, `tabu_set`, macro block escape at
     `r in {6, 12, 17}`, active-slice early halting for `r >= 8`, real two-pass `RNAtranslator`
     consensus scoring, and debiased submodular nested wet-lab portfolio selection).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_n_scaling import (
    MACRO_ESCAPE_STEPS,
    PRE_ESCAPE_STEPS,
    acceptance_temperature,
    annealed_sampling_temp,
    annealed_step_budget,
    clamp_gate_lag,
    compute_internal_surrogate_fitness,
    make_memory_slice_view,
    scatter_memory_accepted_rows,
    select_adaptive_remask_positions,
    select_block_escape_mask,
    select_debiased_wetlab_portfolio,
    should_accept_proposal,
)
from .afk_etd import (
    compute_epistemic_pocket_distance,
    compute_multiplicity_profile_score,
    score_rnatranslator_consensus_batch,
)
from .dg_role_moe import (
    RoleMoEResidualAdapter,
    ViennaBPPCache,
    compute_vienna_bpp_batch,
    extract_top_contact_pocket_tokens,
    fuse_intramolecular_attention_with_bpp,
)
from .eval_panel import fold_dot_bracket_nussinov
from .remasking_gate import NonMonotonicRemaskingGate, ZeroInitResidualAdapter, freeze_sota_backbone_eval
from .structure_coupled_memory import (
    StructureCoupledEqualNFEController,
    StructureCoupledTrustResidualAdapter,
    TriDirectionalStructureTrajectoryMemory,
    sample_with_pair_coherence,
)
from .trajectory_compression import (
    is_housekeeping_ncrna_like,
    score_trajectory_convergence,
    select_convergent_diverse_panel,
)
from .trajectory_memory import compute_token_uncertainty, js_divergence, normalized_distribution

NUC_IDS = [6, 7, 8, 9]
IDX_TO_BASE = {0: "A", 1: "C", 2: "G", 3: "U"}
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "U": 3}
RNAFM_CLS, RNAFM_EOS, RNAFM_PAD, RNAFM_MASK = 1, 2, 0, 4
LOCAL_MASK_ID = 4


def postprocess_rnatranslator(text: str) -> str:
    s = (
        text.replace("b", "A")
        .replace("j", "C")
        .replace("u", "U")
        .replace("z", "G")
        .replace("B", "A")
        .replace("J", "C")
        .replace("U", "U")
        .replace("Z", "G")
        .replace("T", "U")
        .replace(" ", "")
    )
    return "".join(ch for ch in s.upper() if ch in {"A", "C", "G", "U"})


def local_tokens_to_rnafm_512(local_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len = local_tokens.shape
    dev = local_tokens.device
    lut = torch.tensor([6, 7, 8, 9, RNAFM_MASK], dtype=torch.long, device=dev)
    mapped = lut[local_tokens]
    full = torch.full((bsz, 512), RNAFM_PAD, dtype=torch.long, device=dev)
    full[:, 0] = RNAFM_CLS
    full[:, 1 : 1 + seq_len] = mapped
    full[:, 1 + seq_len] = RNAFM_EOS
    pad_mask = full != RNAFM_PAD
    return full, pad_mask


def decode_local_tokens(tokens_1d: torch.Tensor) -> str:
    return "".join(IDX_TO_BASE[int(x)] for x in tokens_1d.detach().cpu().tolist())


def _struct_bin(bpp_mean: float) -> int:
    if bpp_mean < 0.25:
        return 0
    if bpp_mean < 0.45:
        return 1
    if bpp_mean < 0.65:
        return 2
    return 3


def _fold_vienna_or_nussinov(seq: str, temperature_c: float = 25.0) -> Tuple[str, float]:
    """Fold RNA secondary structure & MFE (kcal/mol) via ViennaRNA at 25 C (Nussinov fallback)."""
    try:
        import RNA  # type: ignore

        md = RNA.md()
        md.temperature = float(temperature_c)
        fc = RNA.fold_compound(seq, md)
        ss, mfe = fc.mfe()
        return str(ss), float(mfe)
    except Exception:
        return fold_dot_bracket_nussinov(seq), 0.0


def resolve_external_subdir(external_dir: Path, candidates: Sequence[str]) -> Path:
    """Resolve the first existing external asset subdirectory among portable/standard layouts."""
    ext = Path(external_dir)
    for rel in candidates:
        cand = ext / rel
        if cand.exists():
            return cand
    return ext / candidates[0]


def build_prorb_backbone(external_dir: Path, device: torch.device) -> Tuple[nn.Module, Any]:
    """Instantiates and freezes the 597-key ProRB-Pretrain bidirectional backbone."""
    prorb_src = resolve_external_subdir(
        external_dir,
        ("symlinks/prorb_src", "prorb_pretrain/src", "prorb_src_portable"),
    )
    if prorb_src.exists() and str(prorb_src) not in sys.path:
        sys.path.insert(0, str(prorb_src))

    from esm.models.esmc import ESMC
    from esm.sdk.api import LogitsConfig
    from esm.tokenization import EsmSequenceTokenizer
    from esm.utils.sampling import _BatchedESMProteinTensor
    from multimolecule import RnaFmConfig, RnaFmModel
    from model.model import ProRComAttnModule

    rnafm_cfg_dir = resolve_external_subdir(
        external_dir,
        ("symlinks/rnafm_config", "rnafm_config", "rnafm_config_portable"),
    )

    class _ProRBBackbone(nn.Module):
        class _Inner(nn.Module):
            def __init__(self, cfg_path: str, hidden_dim: int = 64, alpha: float = 0.4):
                super().__init__()
                cfg = RnaFmConfig.from_pretrained(cfg_path, local_files_only=True)
                cfg.emb_layer_norm_after = False
                cfg.vocab_size = 26
                self.rna_model = RnaFmModel(cfg, add_pooling_layer=False)
                self.prot_model = ESMC(d_model=960, n_heads=12, n_layers=30, tokenizer=EsmSequenceTokenizer())
                self.prot_norm = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.LayerNorm(64), nn.Linear(64, 64))
                self.rna_norm = nn.Sequential(nn.Linear(640, 256), nn.ReLU(), nn.LayerNorm(256), nn.Linear(256, 64))
                self.alpha = alpha
                self.prorcom_attn = ProRComAttnModule(dim=hidden_dim, alpha=alpha)
                self.token_emb = nn.Embedding(26, hidden_dim)

        def __init__(self, cfg_path: str, hidden_dim: int = 64, alpha: float = 0.4):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.alpha = alpha
            self.prot_proj = nn.Linear(hidden_dim, 33)
            self.rna_proj = nn.Linear(hidden_dim, 26)
            self.rna_decode = nn.Linear(hidden_dim, 26)
            self.model = self._Inner(cfg_path, hidden_dim=hidden_dim, alpha=alpha)

        def encode_protein_once(self, prot_ids: torch.Tensor) -> torch.Tensor:
            batched = _BatchedESMProteinTensor(sequence=prot_ids)
            out = self.model.prot_model.logits(batched, LogitsConfig(sequence=True, return_embeddings=True))
            return self.model.prot_norm(out.logits.sequence.to(torch.float32))

        def compute_esmc_1920(self, prot_ids: torch.Tensor, plen: int) -> torch.Tensor:
            batched = _BatchedESMProteinTensor(sequence=prot_ids)
            emb_out = self.model.prot_model.logits(batched, LogitsConfig(sequence=False, return_embeddings=True))
            raw_e = emb_out.embeddings[0, 1 : plen - 1, :].to(torch.float32)
            return torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1).unsqueeze(0)

    prorb_ckpt = external_dir / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    backbone = _ProRBBackbone(str(rnafm_cfg_dir)).to(device)
    backbone.load_state_dict(torch.load(prorb_ckpt, map_location="cpu", weights_only=True), strict=True)
    freeze_sota_backbone_eval(backbone)
    return backbone, EsmSequenceTokenizer()


def _resolve_protein_max_len(aa_seq: str) -> int:
    clean_len = len(aa_seq.strip())
    if clean_len > 1022:
        print(
            f"[WARNING] Target protein length ({clean_len} aa) exceeds ESMC 1,022-aa limit and will be truncated; "
            "crop to the RNA-binding domain (RBD) for optimal fidelity.",
            file=sys.stderr,
        )
    elif clean_len > 500:
        print(
            f"[NOTE] Target protein length is {clean_len} aa; using dynamic ESMC window up to 1,024 tokens "
            "(cropping full-length proteins to the RBD construct is recommended when boundaries are known).",
            file=sys.stderr,
        )
    return max(384, min(1024, clean_len + 4))


def encode_protein_esmc(seq: str, tokenizer: Any, max_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Encode protein sequence into padded ESMC IDs and valid-token boolean mask (`True` = non-PAD)."""
    ids = tokenizer.encode(seq, max_length=max_len, truncation=True)
    valid_len = len(ids)
    padded = ids + [tokenizer.pad_token_id] * (max_len - len(ids))
    pad_mask = [pid != tokenizer.pad_token_id for pid in padded]
    return (
        torch.tensor([padded], dtype=torch.long, device=device),
        torch.tensor([pad_mask], dtype=torch.bool, device=device),
        valid_len,
    )


def forward_tridirectional_components(
    sota: nn.Module,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    chunk_b: int = 25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Forward pass returning all 6 un-fused complex & RNA-FM components:
      (h_pure [B,L,64], pure_l4 [B,L,4], attn_rp [B,H,L,P], attn_pr [B,H,P,L],
       attn_rr_cpx [B,H,L,L], fm_4 [B,4,L,L]).
    Uses `NUC_IDS = [6, 7, 8, 9]` and valid-token boolean mask convention (`ppad_1`: True = non-PAD).
    """
    bsz, l_n = local_toks.shape
    if bsz > chunk_b:
        outs = [
            forward_tridirectional_components(
                sota, local_toks[s : s + chunk_b], pemb_1, ppad_1, p_vlen, chunk_b=chunk_b
            )
            for s in range(0, bsz, chunk_b)
        ]
        return tuple(torch.cat([o[idx] for o in outs], dim=0) for idx in range(6))  # type: ignore[return-value]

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
    h_pure = rna_emb[:, 1 : 1 + l_n, :].to(torch.float32)
    pure_l4 = sota.rna_proj(h_pure)[..., NUC_IDS].to(torch.float32)
    attn_rr_cpx = combo[1][:, :, 1 : 1 + l_n, 1 : 1 + l_n].to(torch.float32)
    attn_rp = combo[2][:, :, 1 : 1 + l_n, 1 : p_vlen - 1].to(torch.float32)
    attn_pr = combo[3][:, :, 1 : p_vlen - 1, 1 : 1 + l_n].to(torch.float32)
    return h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4


def forward_tridirectional_raw(
    sota: nn.Module,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    chunk_b: int = 25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4 = forward_tridirectional_components(
        sota, local_toks, pemb_1, ppad_1, p_vlen, chunk_b=chunk_b
    )
    attn_rr = 0.25 * normalized_distribution(attn_rr_cpx) + 0.75 * normalized_distribution(fm_4)
    return h_pure, pure_l4, attn_rp, attn_pr, attn_rr


@torch.no_grad()
def run_recast_rna_design(
    aa_seq: str,
    target_len: int,
    pool_size: int,
    top_k: int,
    adapter_ckpt: Path,
    external_dir: Path,
    seed: int = 20261230,
    device_str: Optional[str] = None,
    filter_ncrna: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Runs end-to-end Mode B draft generation + 6-pass regime-adaptive structural remasking + guarded C_traj top-K selection."""
    from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

    device = torch.device(device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    rt_dir = str(external_dir / "rnatranslator" / "hf_weights")
    ptok = PreTrainedTokenizerFast.from_pretrained(rt_dir, subfolder="protein_tokenizer", local_files_only=True)
    rtok = PreTrainedTokenizerFast.from_pretrained(rt_dir, subfolder="rna_tokenizer", local_files_only=True)
    rt_model = T5ForConditionalGeneration.from_pretrained(rt_dir, local_files_only=True).to(device)
    freeze_sota_backbone_eval(rt_model)

    aa_clean = aa_seq.strip()
    if len(aa_clean) > 1024:
        print(
            f"[WARN] Truncating protein sequence from {len(aa_clean)} to 1024 aa for RNAtranslator encoder.",
            file=sys.stderr,
        )
        aa_clean = aa_clean[:1024]
    inp = ptok(aa_clean, return_tensors="pt").input_ids.to(device)
    drafts: List[str] = []
    it = 0
    while len(drafts) < pool_size and it < 40:
        torch.manual_seed(seed + it * 97)
        gen = rt_model.generate(
            inp,
            do_sample=True,
            top_p=0.95,
            temperature=1.05,
            max_new_tokens=target_len + 12,
            num_return_sequences=min(25, pool_size - len(drafts)),
        )
        for seq_ids in gen:
            s = postprocess_rnatranslator(rtok.decode(seq_ids, skip_special_tokens=True))
            if len(s) >= target_len:
                drafts.append(s[:target_len])
            elif len(s) >= 12:
                drafts.append(((s * (target_len // len(s) + 1))[:target_len]))
            if len(drafts) >= pool_size:
                break
        it += 1
    del rt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sota, prot_tok = build_prorb_backbone(external_dir, device)
    ckpt = torch.load(adapter_ckpt, map_location="cpu", weights_only=False)
    gate = NonMonotonicRemaskingGate(**ckpt["gate_cfg"]).to(device)
    gate.load_state_dict(ckpt["gate_state"], strict=True)
    gate.eval()
    residual = StructureCoupledTrustResidualAdapter(**ckpt["residual_cfg"]).to(device)
    r_state = dict(ckpt["residual_state"])
    if "seen_proto_rhos" not in r_state:
        buf = torch.zeros_like(residual.seen_proto_rhos, device="cpu")
        if "seen_proto_rhos" in ckpt:
            src_rho = torch.as_tensor(ckpt["seen_proto_rhos"], dtype=buf.dtype, device="cpu").flatten()
            n_copy = min(buf.numel(), src_rho.numel())
            buf[:n_copy] = src_rho[:n_copy]
        r_state["seen_proto_rhos"] = buf
    residual.load_state_dict(r_state, strict=True)
    residual.eval()

    pids, ppad, p_vlen = encode_protein_esmc(aa_seq.strip(), prot_tok, max_len=_resolve_protein_max_len(aa_seq), device=device)
    pemb_1 = sota.encode_protein_once(pids).to(torch.float32)
    esmc_1 = sota.compute_esmc_1920(pids, p_vlen)
    p_res = pemb_1[:, 1 : p_vlen - 1, :].to(torch.float32)
    p_sum = p_res.mean(dim=1).expand(len(drafts), -1)
    e_b = esmc_1.expand(len(drafts), -1)

    init_toks = torch.tensor(
        [[BASE_TO_IDX.get(ch, 0) for ch in s] for s in drafts],
        dtype=torch.long,
        device=device,
    )

    p_res_b = p_res.expand(len(drafts), -1, -1)

    def tri_backbone_step(
        tok_b: torch.Tensor,
        phi_prev: Optional[torch.Tensor],
        remask_sel: Optional[torch.Tensor],
        memory: Optional[Any],
        step_t: int,
    ):
        h_pure, pure_l4, attn_rp, attn_pr, attn_rr = forward_tridirectional_raw(
            sota, tok_b, pemb_1, ppad, p_vlen, chunk_b=25
        )
        if phi_prev is None or remask_sel is None:
            return pure_l4, h_pure, attn_rp, attn_pr, attn_rr, None

        sf_live = memory.peek_features(attn_rp, attn_pr, attn_rr, step_t=step_t, tokens=tok_b) if memory is not None else None
        pocket_dist = sf_live.recip_pocket_dist if sf_live is not None else normalized_distribution(attn_rp).mean(dim=1)
        prot_ctx = torch.bmm(pocket_dist.to(p_res_b.dtype), p_res_b)
        nl_dist = sf_live.nonlocal_contact_dist if sf_live is not None else None
        pm_live = sf_live.pair_mismatch if sf_live is not None else None

        h_loc = residual(
            h_pure,
            phi_prev,
            prot_ctx=prot_ctx,
            prot_summary=p_sum,
            active_mask=remask_sel,
            esmc_summary=e_b,
            nonlocal_contact_dist=nl_dist,
            pair_mismatch=pm_live,
            constant_envelope=False,
        )
        l4_loc = sota.rna_proj(h_loc)[..., NUC_IDS].to(torch.float32)

        h_full = residual(
            h_pure,
            phi_prev,
            prot_ctx=prot_ctx,
            prot_summary=p_sum,
            active_mask=None,
            esmc_summary=e_b,
            nonlocal_contact_dist=nl_dist,
            pair_mismatch=pm_live,
            constant_envelope=True,
        )
        full_l4 = sota.rna_proj(h_full)[..., NUC_IDS].to(torch.float32)
        return l4_loc, h_pure, attn_rp, attn_pr, attn_rr, full_l4

    ctrl = StructureCoupledEqualNFEController(
        total_nfe=6,
        review_steps=5,
        remask_budget_per_step=3,
        gate_threshold=0.50,
        ema_beta=0.85,
        pair_coupling_threshold=0.040,
        pair_wc_bonus=0.95,
    )
    torch.manual_seed(seed + 999)
    trace, extra_diag = ctrl.run(
        condition="regime_adaptive_structural_review",
        tri_backbone_step=tri_backbone_step,
        initial_complete_tokens=init_toks,
        gate=gate,
        residual_adapter=residual,
        temperature=0.75,
        enable_pair_remask=True,
        esmc_summary=e_b,
        auto_universal_budget=True,
    )
    eta_val = float(residual.query_intrinsic_deficit_eta(esmc_1, bsz=1, dtype=torch.float32, device=device).mean().item())
    rho_val = float(extra_diag.get("rho_struct", 0.0))
    w_ad_dynamic = (1.15 + 1.10 * rho_val) * eta_val

    final_seqs = [decode_local_tokens(trace.tokens[i]) for i in range(len(drafts))]
    c_scores = score_trajectory_convergence(
        trace,
        w_cauchy=1.0,
        w_entropy=0.85,
        w_gate=0.65,
        w_adapt_conf=w_ad_dynamic,
    )
    sel_idx = select_convergent_diverse_panel(
        final_seqs,
        c_scores,
        k=min(top_k, len(final_seqs)),
        min_edit_ratio=0.16,
        filter_collapsed=True,
        filter_ncrna=bool(filter_ncrna),
    )

    records: List[Dict[str, Any]] = []
    for rank_i, pool_i in enumerate(sel_idx, start=1):
        seq = final_seqs[pool_i]
        ss, mfe = _fold_vienna_or_nussinov(seq, temperature_c=25.0)
        records.append(
            {
                "panel_rank": rank_i,
                "pool_index": int(pool_i),
                "rna_sequence": seq,
                "secondary_structure": ss,
                "vienna_mfe_kcal_25C": round(float(mfe), 3),
                "c_traj_score": round(float(c_scores[pool_i]), 4),
                "eta_trust": round(eta_val, 4),
                "rho_struct": round(rho_val, 4),
                "ncrna_flag": int(is_housekeeping_ncrna_like(seq)),
            }
        )
    meta = {
        "eta_trust": eta_val,
        "rho_struct": rho_val,
        "effective_step_budget": int(extra_diag.get("effective_step_budget", 3)),
        "attractive_stem_events": int(extra_diag.get("total_pair_linked_events", 0)),
        "repulsive_unfold_events": int(extra_diag.get("total_occlusion_unfold_events", 0)),
    }
    return records, meta


def _live_guarded_states(cur_states: Sequence[dict], best_states: Sequence[dict]) -> List[dict]:
    """Return live state unless it degraded in complexity tier relative to best seen state."""
    tier_ord = {"A": 0, "B": 1, "C": 2}
    out: List[dict] = []
    for cs, bs in zip(cur_states, best_states):
        if tier_ord.get(cs["comp_tier"], 2) <= tier_ord.get(bs["comp_tier"], 2):
            out.append(dict(cs))
        else:
            out.append(dict(bs))
    return out


def _compute_adaptive_state_dicts(
    tokens: torch.Tensor,
    full_l4: torch.Tensor,
    site_pure_lp: torch.Tensor,
    attn_pr: torch.Tensor,
    bpp_p: torch.Tensor,
    pair_mismatch: torch.Tensor,
    gate: nn.Module,
    h_pure: torch.Tensor,
    step_feats: Any,
    cauchy_t: torch.Tensor,
    rho_struct: float,
    eta_eff: float,
) -> List[dict]:
    l_n = tokens.shape[1]
    tok_c = tokens.clamp(0, 3).unsqueeze(-1)
    lp_adapt = F.log_softmax(full_l4, dim=-1).gather(-1, tok_c).squeeze(-1).mean(dim=-1).cpu().numpy().astype(np.float64)
    lp_pure = site_pure_lp.mean(dim=-1).cpu().numpy().astype(np.float64)
    u_post, _, _ = compute_token_uncertainty(full_l4)
    phi_p, tau_p = step_feats.masked_if_memoryless(use_history=True)
    tau_p = clamp_gate_lag(tau_p, max_lag=5.0)
    gate_conf = torch.sigmoid(gate(h_pure, u_post, tau_p, phi_p)).mean(dim=-1).cpu().numpy().astype(np.float64)
    bpp_m = bpp_p.mean(dim=-1).cpu().numpy().astype(np.float64)
    mm_m = pair_mismatch.mean(dim=-1).cpu().numpy().astype(np.float64)
    pr_sal_t = float(l_n) * normalized_distribution(attn_pr).mean(dim=(1, 2))
    pr_sal_sig = torch.sigmoid(2.20 * (pr_sal_t - 1.12))
    loop_acc = (
        (((1.0 - bpp_p) * pr_sal_sig).sum(dim=-1) / pr_sal_sig.sum(dim=-1).clamp_min(1e-6))
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    tok_margin = (
        F.log_softmax(full_l4, dim=-1).gather(-1, tok_c).squeeze(-1) - math.log(0.25)
    ).cpu().numpy().astype(np.float64)
    n_eff, reg_mult = compute_multiplicity_profile_score(pr_sal_t.cpu().numpy(), tok_margin)
    cauchy_np = cauchy_t.cpu().numpy().astype(np.float64)
    seqs = [decode_local_tokens(tokens[i]) for i in range(tokens.shape[0])]
    phi_int, s_ll, s_struct, comp_tiers = compute_internal_surrogate_fitness(
        seqs=seqs,
        lp_pure=lp_pure,
        lp_adapt=lp_adapt,
        bpp_mean=bpp_m,
        pair_mismatch_mean=mm_m,
        loop_acc=loop_acc,
        gate_conf=gate_conf,
        reg_mult=reg_mult,
        rho_struct=rho_struct,
        eta_eff=eta_eff,
    )
    out: List[dict] = []
    for i in range(len(seqs)):
        bm = float(bpp_m[i])
        out.append(
            {
                "seq": seqs[i],
                "lp_pure": float(lp_pure[i]),
                "lp_adapt": float(lp_adapt[i]),
                "s_ll": float(s_ll[i]),
                "s_struct": float(s_struct[i]),
                "bpp_mean": bm,
                "mm_mean": float(mm_m[i]),
                "loop_acc": float(loop_acc[i]),
                "reg_mult": float(reg_mult[i]),
                "n_eff": float(n_eff[i]),
                "cauchy_djs": float(cauchy_np[i]),
                "gate_conf": float(gate_conf[i]),
                "phi_int": float(phi_int[i]),
                "comp_tier": str(comp_tiers[i]),
                "struct_bin": _struct_bin(bm),
            }
        )
    return out


@torch.no_grad()
def _run_adaptive_n_refinement_core(
    init_tokens: torch.Tensor,
    forward_components_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    proj_nuc4_fn: Callable[[torch.Tensor], torch.Tensor],
    bpp_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    p_res: torch.Tensor,
    esmc_1: torch.Tensor,
    gate: nn.Module,
    residual: RoleMoEResidualAdapter,
    max_horizon: int = 16,
    seed: int = 20261230,
    enable_block_escape: bool = True,
    enable_early_halting: bool = True,
    gate_threshold: float = 0.35,
    top_k_pocket: int = 12,
) -> Tuple[List[dict], Dict[str, Any]]:
    """
    Core Two-Level Adaptive-n Level-1 refinement engine (decoupled from backbone loading
    for deterministic CPU/GPU end-to-end testing and exact paper parity).
    """
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    rng = np.random.default_rng(int(seed) + 1777)

    device = init_tokens.device
    bsz, l_n = init_tokens.shape
    tokens = init_tokens.clone()
    p_sum = p_res.mean(dim=1).expand(bsz, -1)
    e_b = esmc_1.expand(bsz, -1)

    d_epist, kappa_epist = compute_epistemic_pocket_distance(esmc_1, residual, k_shots=0)
    eta_def = float(residual.query_intrinsic_deficit_eta(esmc_1, bsz=1, dtype=torch.float32, device=device).mean().item())
    eta_eff = float(kappa_epist) * eta_def

    h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm_4 = forward_components_fn(tokens)
    bpp_curr, bpp_p = bpp_fn(tokens)
    rho_struct = float(residual.query_intrinsic_structural_rho(esmc_1, bpp_paired_opt=bpp_p))
    attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm_4, bpp_curr)

    tok_c = tokens.clamp(0, 3).unsqueeze(-1)
    site_pure_lp = F.log_softmax(pure_l4, dim=-1).gather(-1, tok_c).squeeze(-1).clone()

    memory = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
    memory.register_commits(attn_rp, attn_pr, attn_rr, tokens != LOCAL_MASK_ID, step_t=1)
    step_feats = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=tokens)
    u_feats, p1_max, _ = compute_token_uncertainty(pure_l4)
    eff_budget = max(3, int(round((0.072 + 0.134 * rho_struct) * float(l_n))))

    orig_alpha = float(residual.alpha_max)
    residual.alpha_max = orig_alpha * float(kappa_epist)
    n_accepted_tot = 0
    n_escaped_tot = 0
    attractive_stem_events = 0
    repulsive_unfold_events = 0
    try:
        pr_norm0 = normalized_distribution(attn_pr)
        s_int0 = torch.sigmoid(2.20 * (float(l_n) * pr_norm0.mean(dim=(1, 2)) - 1.12))
        tr0, tw0 = extract_top_contact_pocket_tokens(p_res, step_feats.recip_pocket_dist, top_k=top_k_pocket)
        hf0 = residual(
            h_pure,
            step_feats.phi,
            prot_summary=p_sum,
            active_mask=torch.ones((bsz, l_n), dtype=torch.bool, device=device),
            esmc_summary=e_b,
            nonlocal_contact_dist=step_feats.nonlocal_contact_dist,
            pair_mismatch=step_feats.pair_mismatch,
            bpp_paired=bpp_p,
            interface_saliency=s_int0,
            top_res=tr0,
            top_weights=tw0,
            constant_envelope=True,
        )
        full_l4 = proj_nuc4_fn(hf0).to(torch.float32)

        last_cauchy = torch.zeros(bsz, device=device)
        cur_states = _compute_adaptive_state_dicts(
            tokens, full_l4, site_pure_lp, attn_pr, bpp_p, step_feats.pair_mismatch,
            gate, h_pure, step_feats, last_cauchy, rho_struct, eta_eff,
        )
        best_states = [dict(st) for st in cur_states]
        cur_phi = np.array([st["phi_int"] for st in cur_states], dtype=np.float64)
        best_phi = cur_phi.copy()
        tabu_sets: List[Set[str]] = [{st["seq"]} for st in cur_states]

        revision_counts = torch.zeros((bsz, l_n), dtype=torch.long, device=device)
        last_attempted_step = torch.full((bsz, l_n), -10, dtype=torch.long, device=device)
        stagnant_steps = np.zeros(bsz, dtype=np.int64)
        consec_settled = np.zeros(bsz, dtype=np.int64)
        halted = torch.zeros(bsz, dtype=torch.bool, device=device)
        nfe_used = np.ones(bsz, dtype=np.int64)

        for r in range(1, int(max_horizon) + 1):
            act_mask = (~halted) if enable_early_halting else torch.ones(bsz, dtype=torch.bool, device=device)
            act_idx = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
            if act_idx.numel() == 0:
                break

            act_np = act_idx.cpu().numpy()
            tok_act = tokens[act_idx]
            hp_act = h_pure[act_idx]
            uf_act = u_feats[act_idx]
            p1m_act = p1_max[act_idx]
            rev_act = revision_counts[act_idx]
            last_act = last_attempted_step[act_idx]
            phi_sf_act = step_feats.phi[act_idx]
            tau_sf_act = clamp_gate_lag(step_feats.tau[act_idx], max_lag=5.0)
            pc_act = step_feats.pair_coupling[act_idx]
            pm_act = step_feats.pair_mismatch[act_idx]
            apr_act = attn_pr[act_idx]

            g_logits = gate(hp_act, uf_act, tau_sf_act, phi_sf_act)
            g_probs = torch.sigmoid(g_logits)
            pr_norm = normalized_distribution(apr_act)
            s_int_live = torch.sigmoid(2.20 * (float(l_n) * pr_norm.mean(dim=(1, 2)) - 1.12))

            b_r = annealed_step_budget(eff_budget, r)
            t_samp_micro = annealed_sampling_temp(r)
            remask_act, linked_act = select_adaptive_remask_positions(
                gate_logits=g_logits,
                is_unmasked=(tok_act != LOCAL_MASK_ID),
                revision_counts=rev_act,
                last_attempted_step=last_act,
                step_r=r,
                tokens=tok_act,
                pair_coupling=pc_act,
                pair_mismatch=pm_act,
                budget_per_seq=b_r,
                threshold=gate_threshold,
                cooldown_steps=2,
                max_revisions=8,
                rev_penalty=0.06,
                pair_coupling_threshold=0.042,
                rho_struct=rho_struct,
                interface_saliency=s_int_live,
                token_max_prob=p1m_act,
                enable_occlusion_unfolding=True,
            )
            for pairs_b in linked_act:
                for _, _, coup in pairs_b:
                    if float(coup) > 0.0:
                        attractive_stem_events += 1
                    else:
                        repulsive_unfold_events += 1

            esc_flags = [False] * int(act_idx.numel())
            if enable_block_escape and (r in MACRO_ESCAPE_STEPS) and (rho_struct >= 0.30 or eta_eff >= 0.40):
                esc_flags = [bool(stagnant_steps[int(g)] >= 2) for g in act_np]
                if any(esc_flags):
                    tok_margin_act = (
                        F.log_softmax(full_l4[act_idx], dim=-1)
                        .gather(-1, tok_act.clamp(0, 3).unsqueeze(-1))
                        .squeeze(-1)
                        - math.log(0.25)
                    )
                    esc_mask, esc_trig = select_block_escape_mask(
                        gate_probs=g_probs,
                        pair_coupling=pc_act,
                        pair_mismatch=pm_act,
                        token_margin=tok_margin_act,
                        is_unmasked=(tok_act != LOCAL_MASK_ID),
                        escape_candidates=esc_flags,
                    )
                    for loc_i, trig in enumerate(esc_trig):
                        if trig:
                            remask_act[loc_i] = esc_mask[loc_i]
                            linked_act[loc_i] = []
                    esc_flags = esc_trig

            n_rem_act = remask_act.sum(dim=-1)
            zero_rem_local = n_rem_act == 0
            if bool(zero_rem_local.any().item()):
                for loc_i in torch.nonzero(zero_rem_local, as_tuple=False).squeeze(-1).tolist():
                    g_i = int(act_np[loc_i])
                    stagnant_steps[g_i] += 1
                    consec_settled[g_i] += 1
                    if enable_early_halting and r >= 8 and consec_settled[g_i] >= 2:
                        halted[g_i] = True

            run_loc = torch.nonzero(n_rem_act > 0, as_tuple=False).squeeze(-1)
            if run_loc.numel() == 0:
                continue

            run_idx = act_idx[run_loc]
            run_np = run_idx.cpu().numpy()
            remask_run = remask_act[run_loc]
            linked_run = [linked_act[int(i)] for i in run_loc.tolist()]
            esc_run = [esc_flags[int(i)] for i in run_loc.tolist()]
            tok_run_orig = tokens[run_idx]
            tok_run_masked = tok_run_orig.masked_fill(remask_run, LOCAL_MASK_ID)

            last_attempted_step[run_idx] = torch.where(
                remask_run,
                torch.full_like(last_attempted_step[run_idx], r),
                last_attempted_step[run_idx],
            )

            h_p_prop, l4_p_prop, rp_prop, pr_prop, rr_cpx_prop, fm4_prop = forward_components_fn(tok_run_masked)
            nfe_used[run_np] += 1

            bpp_cur_run = bpp_curr[run_idx]
            bpp_p_run = bpp_p[run_idx]
            keep_f = (~remask_run).to(bpp_cur_run.dtype)
            bpp_masked = bpp_cur_run * (0.5 + 0.5 * (keep_f.unsqueeze(-1) * keep_f.unsqueeze(-2)))
            rr_masked = fuse_intramolecular_attention_with_bpp(rr_cpx_prop, fm4_prop, bpp_masked)

            sub_mem = make_memory_slice_view(memory, run_idx)
            sub_mem.clear_remasked_anchors(remask_run)
            sf_live = sub_mem.peek_features(rp_prop, pr_prop, rr_masked, step_t=r + 1, tokens=tok_run_masked)
            pr_norm_l = normalized_distribution(pr_prop)
            s_int_l = torch.sigmoid(2.20 * (float(l_n) * pr_norm_l.mean(dim=(1, 2)) - 1.12))
            top_res, top_w = extract_top_contact_pocket_tokens(p_res, sf_live.recip_pocket_dist, top_k=top_k_pocket)

            m_r = int(run_idx.numel())
            h_adapt = residual(
                h_p_prop,
                sf_live.phi,
                prot_summary=p_sum[:m_r],
                active_mask=remask_run,
                esmc_summary=e_b[:m_r],
                nonlocal_contact_dist=sf_live.nonlocal_contact_dist,
                pair_mismatch=sf_live.pair_mismatch,
                bpp_paired=bpp_p_run,
                interface_saliency=s_int_l,
                top_res=top_res,
                top_weights=top_w,
            )
            logits_v = proj_nuc4_fn(h_adapt).to(torch.float32)
            cauchy_prop = js_divergence(rp_prop, attn_rp[run_idx]).mean(dim=(1, 2))

            now_m = tok_run_masked == LOCAL_MASK_ID
            _, pred_micro = sample_with_pair_coherence(
                logits_v,
                now_masked=now_m,
                linked_pairs=linked_run,
                temperature=t_samp_micro,
                pair_wc_bonus=1.35,
                pair_coupling_threshold=0.042,
                current_tokens=tok_run_masked,
            )
            if any(esc_run):
                probs_esc = torch.softmax(logits_v / 0.92, dim=-1)
                pred_esc = torch.multinomial(probs_esc.reshape(-1, 4), 1).reshape(m_r, l_n)
                esc_t = torch.tensor(esc_run, dtype=torch.bool, device=device).unsqueeze(-1)
                pred_use = torch.where(esc_t, pred_esc, pred_micro)
            else:
                pred_use = pred_micro

            tok_prop = torch.where(now_m, pred_use, tok_run_masked)
            lp_now_prop = F.log_softmax(l4_p_prop, dim=-1).gather(-1, tok_prop.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
            site_lp_prop = torch.where(now_m, lp_now_prop, site_pure_lp[run_idx])

            bpp_prop = bpp_cur_run.clone()
            bpp_p_prop = bpp_p_run.clone()
            changed_prop = (tok_prop != tok_run_orig).any(dim=-1)
            if bool(changed_prop.any().item()):
                ch_l = torch.nonzero(changed_prop, as_tuple=False).squeeze(-1)
                b_new, bp_new = bpp_fn(tok_prop[ch_l])
                bpp_prop[ch_l] = b_new
                bpp_p_prop[ch_l] = bp_new
            rr_prop = fuse_intramolecular_attention_with_bpp(rr_cpx_prop, fm4_prop, bpp_prop)

            sub_mem.register_commits(rp_prop, pr_prop, rr_prop, now_m, step_t=r + 1)
            sf_post = sub_mem.step_features(rp_prop, pr_prop, rr_prop, step_t=r + 1, tokens=tok_prop)

            # Matches locked Track B harness: pre-commit sf_live.phi + post-commit sf_post under constant_envelope=True
            h_full_prop = residual(
                h_p_prop,
                sf_live.phi,
                prot_summary=p_sum[:m_r],
                active_mask=torch.ones((m_r, l_n), dtype=torch.bool, device=device),
                esmc_summary=e_b[:m_r],
                nonlocal_contact_dist=sf_post.nonlocal_contact_dist,
                pair_mismatch=sf_post.pair_mismatch,
                bpp_paired=bpp_p_prop,
                interface_saliency=s_int_l,
                top_res=top_res,
                top_weights=top_w,
                constant_envelope=True,
            )
            fl4_prop = proj_nuc4_fn(h_full_prop).to(torch.float32)
            uf_prop, p1m_prop, _ = compute_token_uncertainty(logits_v)

            prop_states = _compute_adaptive_state_dicts(
                tok_prop, fl4_prop, site_lp_prop, pr_prop, bpp_p_prop, sf_post.pair_mismatch,
                gate, h_p_prop, sf_post, cauchy_prop, rho_struct, eta_eff,
            )

            t_acc_micro = acceptance_temperature(r)
            acc_local = torch.zeros(m_r, dtype=torch.bool, device=device)
            cau_np = cauchy_prop.detach().cpu().numpy()

            for loc_i in range(m_r):
                g_i = int(run_np[loc_i])
                st_p = prop_states[loc_i]
                t_acc_b = max(t_acc_micro, 0.04) if esc_run[loc_i] else t_acc_micro
                rng_u = float(rng.random())
                acc = should_accept_proposal(
                    phi_curr=float(cur_phi[g_i]),
                    phi_prop=float(st_p["phi_int"]),
                    comp_tier_curr=cur_states[g_i]["comp_tier"],
                    comp_tier_prop=st_p["comp_tier"],
                    seq_prop=st_p["seq"],
                    tabu_set=tabu_sets[g_i],
                    t_acc=t_acc_b,
                    rng_u=rng_u,
                )
                if acc:
                    acc_local[loc_i] = True
                    n_accepted_tot += 1
                    if esc_run[loc_i]:
                        n_escaped_tot += 1
                    cur_states[g_i] = st_p
                    cur_phi[g_i] = float(st_p["phi_int"])
                    tabu_sets[g_i].add(st_p["seq"])
                    consec_settled[g_i] = 0
                    if st_p["phi_int"] > best_phi[g_i] + 1e-6:
                        best_phi[g_i] = float(st_p["phi_int"])
                        best_states[g_i] = dict(st_p)
                        stagnant_steps[g_i] = 0
                    else:
                        stagnant_steps[g_i] += 1
                else:
                    stagnant_steps[g_i] += 1
                    if (
                        float(cau_np[loc_i]) < 0.0015
                        and cur_states[g_i]["gate_conf"] < 0.28
                        and cur_states[g_i]["mm_mean"] < 0.020
                        and stagnant_steps[g_i] >= 3
                        and (r not in PRE_ESCAPE_STEPS)
                    ):
                        consec_settled[g_i] += 1
                    else:
                        consec_settled[g_i] = 0
                    if enable_early_halting and r >= 8 and consec_settled[g_i] >= 2:
                        halted[g_i] = True

            if bool(acc_local.any().item()):
                al = torch.nonzero(acc_local, as_tuple=False).squeeze(-1)
                ag = run_idx[al]
                tokens[ag] = tok_prop[al]
                site_pure_lp[ag] = site_lp_prop[al]
                h_pure[ag] = h_p_prop[al]
                pure_l4[ag] = l4_p_prop[al]
                full_l4[ag] = fl4_prop[al]
                attn_rp[ag] = rp_prop[al]
                attn_pr[ag] = pr_prop[al]
                attn_rr[ag] = rr_prop[al]
                bpp_curr[ag] = bpp_prop[al]
                bpp_p[ag] = bpp_p_prop[al]
                u_feats[ag] = uf_prop[al]
                p1_max[ag] = p1m_prop[al]
                last_cauchy[ag] = cauchy_prop[al]
                revision_counts[ag] = revision_counts[ag] + remask_run[al].long()
                step_feats.phi[ag] = sf_post.phi[al]
                step_feats.tau[ag] = sf_post.tau[al]
                step_feats.d_js_anchor_mean[ag] = sf_post.d_js_anchor_mean[al]
                step_feats.pair_coupling[ag] = sf_post.pair_coupling[al]
                step_feats.nonlocal_contact_dist[ag] = sf_post.nonlocal_contact_dist[al]
                step_feats.pair_mismatch[ag] = sf_post.pair_mismatch[al]
                step_feats.recip_pocket_dist[ag] = sf_post.recip_pocket_dist[al]
                scatter_memory_accepted_rows(memory, sub_mem, run_idx, acc_local)
    finally:
        residual.alpha_max = orig_alpha

    final_states = _live_guarded_states(cur_states, best_states)
    meta = {
        "eta_trust": eta_def,
        "rho_struct": rho_struct,
        "d_epist": float(d_epist),
        "kappa_epist": float(kappa_epist),
        "mean_nfe_used": float(np.mean(nfe_used)),
        "n_accepted": int(n_accepted_tot),
        "n_escaped": int(n_escaped_tot),
        "attractive_stem_events": int(attractive_stem_events),
        "repulsive_unfold_events": int(repulsive_unfold_events),
    }
    return final_states, meta




def load_panrbp300_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[NonMonotonicRemaskingGate, RoleMoEResidualAdapter, Dict[str, Any]]:
    """
    Load a bundled PanRBP-300 Sparse Role-MoE checkpoint with strict=True parameter checking.
    Supports both PanRBP-300 release checkpoints (identified by `model_type` in
    {'role_moe_no_dg', 'dg_role_moe'}) and explicit `gate_cfg`/`residual_cfg` checkpoints.
    """
    pay = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if "gate_cfg" in pay:
        gate = NonMonotonicRemaskingGate(**pay["gate_cfg"]).to(device)
    else:
        gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=6, gate_hidden_dim=64).to(device)
    gate.load_state_dict(pay["gate_state"], strict=True)
    gate.eval()

    if "residual_cfg" in pay:
        residual = RoleMoEResidualAdapter(**pay["residual_cfg"]).to(device)
    else:
        model_type = str(pay.get("model_type", "role_moe_no_dg"))
        residual = RoleMoEResidualAdapter(
            hidden_dim=64,
            num_groups=6,
            use_dg=(model_type == "dg_role_moe"),
            max_seen_prototypes=512,
        ).to(device)
    residual.load_state_dict(pay["residual_state"], strict=True)
    residual.eval()
    return gate, residual, pay


@torch.no_grad()
def run_recast_rna_panrbp300_adaptive_design(
    aa_seq: str,
    target_len: int,
    pool_size: int = 100,
    top_k: int = 10,
    max_horizon: int = 16,
    adapter_ckpt: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    seed: int = 20261230,
    device_str: Optional[str] = None,
    lambda_src: float = 0.20,
    generators: str = "base1",
    drafts_per_generator: Optional[int] = None,
    filter_ncrna: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    End-to-end PanRBP-300 Sparse Role-MoE + ViennaRNA BPP + Two-Level Adaptive-n design CLI runner.
    ZERO external target-assay evaluator queries.
    """
    device = torch.device(device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    repo_root = Path(__file__).resolve().parents[2]
    ext_dir = Path(external_dir) if external_dir else (repo_root / "external")
    ckpt_p = Path(adapter_ckpt) if adapter_ckpt else (repo_root / "checkpoints" / "role_moe_no_dg_3x_s11.pt")

    sota, prot_tok = build_prorb_backbone(ext_dir, device)
    gate, residual, pay = load_panrbp300_checkpoint(ckpt_p, device=device)

    from .multibase_generators import Base1RNAtranslatorGenerator, build_iso_budget_multibase_pool

    rt_root = ext_dir.parent if (ext_dir.name == "external") else repo_root
    rt_gen = Base1RNAtranslatorGenerator(rt_root, device=device, external_dir=ext_dir)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))

    def _extract_seq(item: Any) -> str:
        if isinstance(item, dict):
            return str(item.get("rna_seq", item.get("sequence", ""))).upper().replace("T", "U")
        return str(item).upper().replace("T", "U")

    raw_seqs: List[str] = []
    source_groups: List[str] = []
    if generators == "base1":
        gen_items = rt_gen.generate(aa_seq.strip(), target_len=int(target_len), n_candidates=int(pool_size), seed=int(seed))
        raw_seqs = [_extract_seq(x) for x in gen_items]
        source_groups = ["Base-1"] * len(raw_seqs)
    else:
        from .multibase_generators import (
            Base2ProRBModeAGenerator,
            Base3StructRFMViennaGenerator,
            Base4AptaTransMCTSGenerator,
        )

        g_list: List[Tuple[str, Any]] = [
            ("Base-1", rt_gen),
            ("Base-2", Base2ProRBModeAGenerator(rt_root, device=device, external_dir=ext_dir, sota=sota, prot_tok=prot_tok)),
            ("Base-3", Base3StructRFMViennaGenerator(rt_root, device=device, external_dir=ext_dir)),
        ]
        if generators in ("mb100", "mb400"):
            g_list.append(("Base-4", Base4AptaTransMCTSGenerator(rt_root, device=device, external_dir=ext_dir)))
        if drafts_per_generator is not None and int(drafts_per_generator) > 0:
            per_g = int(drafts_per_generator)
        else:
            # Match Table S13/5B oversampling headroom (100 drafts/base for M>=60) so min_hamming_ratio=0.08 pruning is active
            min_quota = int(math.ceil(float(pool_size) / float(len(g_list))))
            per_g = max(min_quota, 100 if pool_size >= 60 else min_quota)
        per_gen_map: Dict[str, List[Dict[str, Any]]] = {}
        for gi, (g_name, g_obj) in enumerate(g_list):
            gs = g_obj.generate(aa_seq.strip(), target_len=int(target_len), n_candidates=per_g, seed=int(seed) + gi * 31)
            norm_items: List[Dict[str, Any]] = []
            for item in gs:
                if isinstance(item, dict):
                    d_copy = dict(item)
                    d_copy["rna_seq"] = _extract_seq(item)
                    d_copy.setdefault("base_id", g_name)
                    d_copy.setdefault("raw_score", 0.0)
                    norm_items.append(d_copy)
                else:
                    norm_items.append({"rna_seq": _extract_seq(item), "base_id": g_name, "raw_score": 0.0})
            per_gen_map[g_name] = norm_items
        pooled = build_iso_budget_multibase_pool(
            per_gen_map,
            total_m=int(pool_size),
            min_hamming_ratio=0.08,
        )
        raw_seqs = [str(it["rna_seq"]) for it in pooled][: int(pool_size)]
        source_groups = [str(it.get("base_id", "Base-1")) for it in pooled][: int(pool_size)]

    tokens = torch.tensor(
        [[BASE_TO_IDX.get(c, 0) for c in s] for s in raw_seqs],
        dtype=torch.long,
        device=device,
    )

    pids, ppad, p_vlen = encode_protein_esmc(aa_seq.strip(), prot_tok, max_len=_resolve_protein_max_len(aa_seq), device=device)
    pemb_1 = sota.encode_protein_once(pids).to(torch.float32)
    esmc_1 = sota.compute_esmc_1920(pids, p_vlen)
    p_res = pemb_1[:, 1 : p_vlen - 1, :].to(torch.float32)

    bpp_cache = ViennaBPPCache(max_size=8192, temperature_c=25.0)

    def _fwd_components(tok_b: torch.Tensor):
        return forward_tridirectional_components(sota, tok_b, pemb_1, ppad, p_vlen, chunk_b=32)

    def _proj_nuc4(h_b: torch.Tensor) -> torch.Tensor:
        return sota.rna_proj(h_b)[..., NUC_IDS].to(torch.float32)

    def _bpp_fn(tok_b: torch.Tensor):
        return compute_vienna_bpp_batch(tok_b, mask_token_id=LOCAL_MASK_ID, cache=bpp_cache)

    final_states, meta = _run_adaptive_n_refinement_core(
        init_tokens=tokens,
        forward_components_fn=_fwd_components,
        proj_nuc4_fn=_proj_nuc4,
        bpp_fn=_bpp_fn,
        p_res=p_res,
        esmc_1=esmc_1,
        gate=gate,
        residual=residual,
        max_horizon=int(max_horizon),
        seed=int(seed),
        enable_block_escape=True,
        enable_early_halting=True,
    )

    final_seqs = [st["seq"] for st in final_states]
    uniq_seqs = list(dict.fromkeys(final_seqs))
    t5_scores_uniq = score_rnatranslator_consensus_batch(rt_gen, aa_seq.strip(), uniq_seqs, batch_size=32)
    t5_map = {s: float(v) for s, v in zip(uniq_seqs, t5_scores_uniq)}
    t5_cons = np.array([t5_map[s] for s in final_seqs], dtype=np.float64)

    s_ll = np.array([st["s_ll"] for st in final_states], dtype=np.float64)
    reg_mult = np.array([st["reg_mult"] for st in final_states], dtype=np.float64)
    cauchy_djs = np.array([st["cauchy_djs"] for st in final_states], dtype=np.float64)
    gate_conf = np.array([st["gate_conf"] for st in final_states], dtype=np.float64)
    s_struct = np.array([st["s_struct"] for st in final_states], dtype=np.float64)
    struct_bins = [int(st["struct_bin"]) for st in final_states]

    sel_idx, u_ev = select_debiased_wetlab_portfolio(
        seqs=final_seqs,
        s_ll=s_ll,
        reg_mult=reg_mult,
        t5_cons=t5_cons,
        cauchy_djs=cauchy_djs,
        gate_conf=gate_conf,
        s_struct=s_struct,
        struct_bins=struct_bins,
        source_groups=source_groups,
        d_epist=float(meta["d_epist"]),
        k_max=min(int(top_k), len(final_seqs)),
        min_edit_ratio=0.18,
        lambda_struct=0.22,
        lambda_src=float(lambda_src),
        filter_ncrna=bool(filter_ncrna),
    )

    records: List[Dict[str, Any]] = []
    for rk, i in enumerate(sel_idx, start=1):
        seq = final_seqs[i]
        ss, mfe = _fold_vienna_or_nussinov(seq, temperature_c=25.0)
        records.append(
            {
                "panel_rank": rk,
                "pool_index": int(i),
                "rna_sequence": seq,
                "secondary_structure": ss,
                "vienna_mfe_kcal_25C": round(float(mfe), 3),
                "c_traj_score": round(float(u_ev[i]), 4),
                "eta_trust": round(float(meta["eta_trust"]), 4),
                "rho_struct": round(float(meta["rho_struct"]), 4),
                "comp_tier": final_states[i]["comp_tier"],
                "source_generator": source_groups[i],
                "ncrna_flag": int(is_housekeeping_ncrna_like(seq)),
            }
        )
    meta["generators_mode"] = generators
    meta["single_source_mode"] = len(set(source_groups)) <= 1
    return records, meta
