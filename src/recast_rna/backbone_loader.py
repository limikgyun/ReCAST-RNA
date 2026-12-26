"""
Standalone Upstream Backbone Loader and End-to-End Inference Runner for ReCAST-RNA.

Loads frozen upstream `ProRB-Pretrain` (ymaaaa/ProRB-pretrain) and `RNAtranslator`
(SobhaniLab/RNAtranslator) weights alongside the 0.10%-parameter `ReCAST-RNA`
(`PanStruct-83`) trajectory remasking gate and prior-deficit-gated zero-initialized residual adapter.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .remasking_gate import NonMonotonicRemaskingGate, ZeroInitResidualAdapter, freeze_sota_backbone_eval
from .structure_coupled_memory import (
    StructureCoupledEqualNFEController,
    StructureCoupledTrustResidualAdapter,
    TriDirectionalStructureTrajectoryMemory,
)
from .trajectory_compression import score_trajectory_convergence, select_convergent_diverse_panel
from .trajectory_memory import normalized_distribution
from .eval_panel import fold_dot_bracket_nussinov

NUC_IDS = [6, 7, 8, 9]
IDX_TO_BASE = {0: "A", 1: "C", 2: "G", 3: "U"}
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "U": 3}
RNAFM_CLS, RNAFM_EOS, RNAFM_PAD, RNAFM_MASK = 1, 2, 0, 4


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


def build_prorb_backbone(external_dir: Path, device: torch.device) -> Tuple[nn.Module, Any]:
    """Instantiates and freezes the 597-key ProRB-Pretrain bidirectional backbone."""
    prorb_src = external_dir / "symlinks" / "prorb_src"
    if not prorb_src.exists():
        prorb_src = external_dir / "prorb_pretrain" / "src"
    if prorb_src.exists() and str(prorb_src) not in sys.path:
        sys.path.insert(0, str(prorb_src))

    from esm.models.esmc import ESMC
    from esm.sdk.api import LogitsConfig
    from esm.tokenization import EsmSequenceTokenizer
    from esm.utils.sampling import _BatchedESMProteinTensor
    from multimolecule import RnaFmConfig, RnaFmModel
    from model.model import ProRComAttnModule

    rnafm_cfg_dir = external_dir / "symlinks" / "rnafm_config"
    if not rnafm_cfg_dir.exists():
        rnafm_cfg_dir = external_dir / "rnafm_config"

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


def encode_protein_esmc(seq: str, tokenizer: Any, max_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int]:
    ids = tokenizer.encode(seq, max_length=max_len, truncation=True)
    valid_len = len(ids)
    padded = ids + [tokenizer.pad_token_id] * (max_len - len(ids))
    pad_mask = [pid != tokenizer.pad_token_id for pid in padded]
    return (
        torch.tensor([padded], dtype=torch.long, device=device),
        torch.tensor([pad_mask], dtype=torch.bool, device=device),
        valid_len,
    )


def forward_tridirectional_raw(
    sota: nn.Module,
    local_toks: torch.Tensor,
    pemb_1: torch.Tensor,
    ppad_1: torch.Tensor,
    p_vlen: int,
    chunk_b: int = 25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, l_n = local_toks.shape
    if bsz > chunk_b:
        outs = [
            forward_tridirectional_raw(sota, local_toks[s : s + chunk_b], pemb_1, ppad_1, p_vlen, chunk_b=chunk_b)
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
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Runs end-to-end Mode B draft generation + 6-pass regime-adaptive structural remasking + C_traj top-K panel selection."""
    from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

    device = torch.device(device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    rt_dir = str(external_dir / "rnatranslator" / "hf_weights")
    ptok = PreTrainedTokenizerFast.from_pretrained(rt_dir, subfolder="protein_tokenizer", local_files_only=True)
    rtok = PreTrainedTokenizerFast.from_pretrained(rt_dir, subfolder="rna_tokenizer", local_files_only=True)
    rt_model = T5ForConditionalGeneration.from_pretrained(rt_dir, local_files_only=True).to(device)
    freeze_sota_backbone_eval(rt_model)

    inp = ptok(aa_seq.strip(), return_tensors="pt").input_ids.to(device)
    drafts: List[str] = []
    it = 0
    while len(drafts) < pool_size and it < 10:
        torch.manual_seed(seed + it * 31)
        outs = rt_model.generate(
            inp,
            max_length=min(160, target_len + 40),
            min_length=max(24, target_len - 10),
            repetition_penalty=1.35,
            encoder_repetition_penalty=1.2,
            num_return_sequences=min(120, pool_size + 20),
            top_k=30,
            temperature=1.15,
            do_sample=True,
        )
        for o in outs:
            s = postprocess_rnatranslator(rtok.decode(o, skip_special_tokens=True))
            if len(s) >= 24:
                if len(s) >= target_len:
                    sf = s[:target_len]
                else:
                    reps = (target_len - len(s) + len(s) - 1) // len(s)
                    sf = (s + (s * reps))[:target_len]
                drafts.append(sf)
                if len(drafts) == pool_size:
                    break
        it += 1
    del rt_model

    sota, prot_tok = build_prorb_backbone(external_dir, device)
    pay = torch.load(adapter_ckpt, map_location="cpu", weights_only=False)
    gate = NonMonotonicRemaskingGate(**pay["gate_cfg"]).to(device)
    gate.load_state_dict(pay["gate_state"], strict=True)
    gate.eval()
    residual = StructureCoupledTrustResidualAdapter(**pay["residual_cfg"]).to(device)
    residual.load_state_dict(pay["residual_state"], strict=False)
    if "seen_proto_rhos" in pay:
        rp = pay["seen_proto_rhos"].to(device=device, dtype=torch.float32)
        n_rp = min(rp.numel(), residual.max_seen_prototypes)
        residual.seen_proto_rhos[:n_rp].copy_(rp[:n_rp])
    residual.eval()

    pids, ppad, p_vlen = encode_protein_esmc(aa_seq, prot_tok, max_len=max(384, min(1024, len(aa_seq) + 4)), device=device)
    pemb_1 = sota.encode_protein_once(pids)
    esmc_1 = sota.compute_esmc_1920(pids, p_vlen)
    eta_val = float(residual.query_intrinsic_deficit_eta(esmc_1, bsz=1, dtype=torch.float32, device=device).item())

    def _step_fn(local_toks, phi_opt, active_mask, mem_opt, next_step_t):
        bsz, l_n = local_toks.shape
        h_pure, pure_l4, attn_rp, attn_pr, attn_rr = forward_tridirectional_raw(sota, local_toks, pemb_1, ppad, p_vlen)
        if mem_opt is not None:
            lf = mem_opt.peek_features(attn_rp, attn_pr, attn_rr, step_t=next_step_t, tokens=local_toks)
            phi_live, nl_dist, pair_mm, recip_pock = lf.phi, lf.nonlocal_contact_dist, lf.pair_mismatch, lf.recip_pocket_dist
        else:
            tm = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
            tf = tm.peek_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=local_toks)
            phi_live = phi_opt if phi_opt is not None else torch.zeros((bsz, l_n, 24), dtype=h_pure.dtype, device=h_pure.device)
            nl_dist, pair_mm, recip_pock = tf.nonlocal_contact_dist, tf.pair_mismatch, tf.recip_pocket_dist

        p_res = pemb_1[:, 1 : p_vlen - 1, :]
        p_sum = p_res.mean(dim=1).expand(bsz, -1)
        p_ctx = torch.bmm(recip_pock.to(p_res.dtype), p_res.expand(bsz, -1, -1))
        e_b = esmc_1.expand(bsz, -1)
        if active_mask is not None:
            h_ad = residual(
                h_pure, phi_live, prot_ctx=p_ctx, prot_summary=p_sum,
                active_mask=active_mask, esmc_summary=e_b,
                nonlocal_contact_dist=nl_dist, pair_mismatch=pair_mm,
            )
            logits_4 = sota.rna_proj(h_ad)[..., NUC_IDS]
        else:
            logits_4 = pure_l4
        all_ones = torch.ones((bsz, l_n), dtype=torch.bool, device=h_pure.device)
        h_full = residual(
            h_pure, phi_live, prot_ctx=p_ctx, prot_summary=p_sum,
            active_mask=all_ones, esmc_summary=e_b,
            nonlocal_contact_dist=nl_dist, pair_mismatch=pair_mm,
            constant_envelope=True,
        )
        return logits_4, h_pure, attn_rp, attn_pr, attn_rr, sota.rna_proj(h_full)[..., NUC_IDS]

    init_toks = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in drafts], dtype=torch.long, device=device)
    ctrl = StructureCoupledEqualNFEController(
        mask_token_id=4, vocab_size=4, total_nfe=6, review_steps=5,
        remask_budget_per_step=3, gate_threshold=0.50, ema_beta=0.85,
        pair_coupling_threshold=0.040, pair_wc_bonus=0.95,
    )
    torch.manual_seed(seed + 9001)
    trace, diag = ctrl.run(
        "trajectory_review", _step_fn, init_toks,
        gate=gate, residual_adapter=residual, temperature=0.75,
        esmc_summary=esmc_1, auto_universal_budget=True,
    )
    seqs = [decode_local_tokens(x) for x in trace.tokens]
    rho_struct = float(diag.get("rho_struct", diag.get("rho_usr", 0.0)))
    w_ad = (1.15 + 1.10 * rho_struct) * eta_val
    ctraj_scores = np.asarray(score_trajectory_convergence(trace, w_adapt_conf=w_ad), dtype=np.float64)
    sel_idx = select_convergent_diverse_panel(seqs, ctraj_scores, k=min(top_k, len(seqs)), min_edit_ratio=0.16)

    has_vienna = False
    try:
        import RNA as ViennaRNA  # type: ignore
        ViennaRNA.cvar.temperature = 25.0
        has_vienna = True
    except Exception:
        ViennaRNA = None

    records: List[Dict[str, Any]] = []
    for rank_pos, idx in enumerate(sel_idx, start=1):
        seq = seqs[idx]
        if has_vienna and ViennaRNA is not None:
            ss, mfe = ViennaRNA.fold(seq)
        else:
            ss, mfe = fold_dot_bracket_nussinov(seq), float("nan")
        records.append({
            "panel_rank": rank_pos,
            "pool_index": int(idx),
            "rna_sequence": seq,
            "secondary_structure": ss,
            "vienna_mfe_kcal_25C": "" if np.isnan(mfe) else round(float(mfe), 3),
            "c_traj_score": round(float(ctraj_scores[idx]), 4),
            "eta_trust": round(eta_val, 4),
            "rho_struct": round(rho_struct, 4),
            "rho_usr": round(rho_struct, 4),
        })
    meta = {
        "eta_trust": round(eta_val, 4),
        "rho_struct": round(rho_struct, 4),
        "rho_usr": round(rho_struct, 4),
        "attractive_stem_events": int(diag.get("total_pair_linked_events", 0)),
        "repulsive_unfold_events": int(diag.get("total_occlusion_unfold_events", 0)),
    }
    return records, meta


@torch.no_grad()
def run_recast_rna_panrbp300_adaptive_design(
    aa_seq: str,
    target_len: int = 48,
    pool_size: int = 100,
    top_k: int = 10,
    max_horizon: int = 16,
    adapter_ckpt: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    seed: int = 20261230,
    device_str: Optional[str] = None,
    lambda_src: float = 0.20,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    End-to-end v2.2.0 PanRBP-300 Role-MoE + ViennaRNA BPP + Adaptive-n (n <= max_horizon)
    inference and generator-debiased nested Top-K portfolio selection.
    """
    from .adaptive_n_scaling import (
        MACRO_ESCAPE_STEPS,
        acceptance_temperature,
        annealed_sampling_temp,
        annealed_step_budget,
        clamp_gate_lag,
        compute_internal_surrogate_fitness,
        select_adaptive_remask_positions,
        select_block_escape_mask,
        select_debiased_wetlab_portfolio,
        should_accept_proposal,
    )
    from .afk_etd import compute_epistemic_pocket_distance, strict_biological_comp_gate
    from .dg_role_moe import (
        RoleMoEResidualAdapter,
        ViennaBPPCache,
        compute_vienna_bpp_batch,
        extract_top_contact_pocket_tokens,
        fuse_intramolecular_attention_with_bpp,
    )
    from .structure_coupled_memory import (
        TriDirectionalStructureTrajectoryMemory,
        sample_with_pair_coherence,
    )
    from .trajectory_memory import compute_token_uncertainty, js_divergence, normalized_distribution
    import torch.nn.functional as F

    device = torch.device(device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    repo_root = Path(__file__).resolve().parents[2]
    ext_dir = Path(external_dir) if external_dir else (repo_root / "external")
    ckpt_p = Path(adapter_ckpt) if adapter_ckpt else (repo_root / "checkpoints" / "role_moe_no_dg_3x_s11.pt")

    sota, prot_tok = build_prorb_backbone(ext_dir, device)
    pay = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    gate = NonMonotonicRemaskingGate(**pay["gate_cfg"]).to(device)
    gate.load_state_dict(pay["gate_state"], strict=True)
    gate.eval()
    residual = RoleMoEResidualAdapter(**pay["residual_cfg"]).to(device)
    residual.load_state_dict(pay["residual_state"], strict=False)
    residual.eval()

    # Draft pool via RNAtranslator (single-generator CLI mode; multi-generator via multibase_generators)
    rt_dir = ext_dir / "rnatranslator" / "hf_weights"
    from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration
    rt_ptok = PreTrainedTokenizerFast.from_pretrained(str(rt_dir), subfolder="protein_tokenizer", local_files_only=True)
    rt_rtok = PreTrainedTokenizerFast.from_pretrained(str(rt_dir), subfolder="rna_tokenizer", local_files_only=True)
    rt_mod = T5ForConditionalGeneration.from_pretrained(str(rt_dir), local_files_only=True).to(device)
    freeze_sota_backbone_eval(rt_mod)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    inp = rt_ptok(aa_seq[:1022], return_tensors="pt").to(device)
    raw_seqs: List[str] = []
    while len(raw_seqs) < pool_size:
        n_need = min(32, pool_size - len(raw_seqs))
        gen = rt_mod.generate(
            **inp, do_sample=True, top_p=0.95, temperature=1.05,
            max_new_tokens=target_len + 8, num_return_sequences=n_need,
        )
        for g in gen:
            s = postprocess_rnatranslator(rt_rtok.decode(g, skip_special_tokens=True))
            if len(s) >= target_len:
                raw_seqs.append(s[:target_len])
            elif len(s) >= 12:
                raw_seqs.append((s * ((target_len // len(s)) + 1))[:target_len])
            if len(raw_seqs) >= pool_size:
                break

    b2i = {"A": 0, "C": 1, "G": 2, "U": 3}
    tokens = torch.tensor([[b2i.get(c, 0) for c in s] for s in raw_seqs], dtype=torch.long, device=device)

    from esm.sdk.api import LogitsConfig
    from esm.utils.sampling import _BatchedESMProteinTensor
    p_ids_list = prot_tok.encode(aa_seq[:382])
    p_vlen = len(p_ids_list)
    pids = torch.full((1, 384), prot_tok.pad_token_id, dtype=torch.long, device=device)
    pids[0, :p_vlen] = torch.tensor(p_ids_list, dtype=torch.long, device=device)
    ppad = torch.arange(384, device=device).unsqueeze(0) >= p_vlen
    pemb_1 = sota.encode_protein_once(pids).to(torch.float32)
    emb_out = sota.model.prot_model.logits(_BatchedESMProteinTensor(sequence=pids), LogitsConfig(sequence=False, return_embeddings=True))
    raw_e = emb_out.embeddings[0, 1 : p_vlen - 1, :].to(torch.float32)
    esmc_1 = torch.cat([raw_e.mean(dim=0), raw_e.max(dim=0).values], dim=-1).unsqueeze(0)

    d_epist, kappa_epist = compute_epistemic_pocket_distance(esmc_1, residual, k_shots=0)
    eta_def = float(residual.query_intrinsic_deficit_eta(esmc_1, bsz=1, dtype=torch.float32, device=device).mean().item())
    bpp_cache = ViennaBPPCache(max_size=8192, temperature_c=25.0)
    bpp_sym, bpp_p = compute_vienna_bpp_batch(tokens, bpp_cache, mask_token_id=4)
    rho_struct = float(residual.query_intrinsic_structural_rho(esmc_1, bpp_paired_opt=bpp_p))

    def _fwd_prorb(tok_b: torch.Tensor):
        r512, rpad = local_tokens_to_rnafm_512(tok_b)
        l_n = tok_b.shape[1]
        out = sota.forward_from_cached_protein(r512, rpad, pemb_1.expand(tok_b.shape[0], -1, -1), ppad.expand(tok_b.shape[0], -1), return_all_attns=True)
        h_p, l4, rp, pr, rr_cpx, fm4 = out
        return h_p[:, 1 : 1 + l_n], l4[:, 1 : 1 + l_n], rp[:, :, 1 : 1 + l_n, 1 : p_vlen - 1], pr[:, :, 1 : p_vlen - 1, 1 : 1 + l_n], rr_cpx[:, :, 1 : 1 + l_n, 1 : 1 + l_n], fm4[:, :, 1 : 1 + l_n, 1 : 1 + l_n]

    h_pure, pure_l4, attn_rp, attn_pr, attn_rr_cpx, fm4 = _fwd_prorb(tokens)
    attn_rr = fuse_intramolecular_attention_with_bpp(attn_rr_cpx, fm4, bpp_sym)
    bsz, l_n = tokens.shape
    p_res = pemb_1[:, 1 : p_vlen - 1, :]
    p_sum = p_res.mean(dim=1).expand(bsz, -1)
    e_b = esmc_1.expand(bsz, -1)
    memory = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
    memory.register_commits(attn_rp, attn_pr, attn_rr, tokens != 4, step_t=1)
    sf = memory.step_features(attn_rp, attn_pr, attn_rr, step_t=1, tokens=tokens)
    u_feats, p1_max, _ = compute_token_uncertainty(pure_l4)
    rev_cnt = torch.zeros((bsz, l_n), dtype=torch.long, device=device)
    last_att = torch.full((bsz, l_n), -10, dtype=torch.long, device=device)
    eff_budget = max(3, int(round((0.072 + 0.134 * rho_struct) * float(l_n))))
    orig_alpha = float(residual.alpha_max)
    residual.alpha_max = orig_alpha * float(kappa_epist)
    prev_rp = attn_rp.detach()
    last_cauchy = torch.zeros(bsz, device=device)
    try:
        for r in range(1, int(max_horizon) + 1):
            tau_c = clamp_gate_lag(sf.tau, max_lag=5.0)
            g_log = gate(h_pure, u_feats, tau_c, sf.phi)
            pr_n = normalized_distribution(attn_pr)
            s_int = torch.sigmoid(2.20 * (float(l_n) * pr_n.mean(dim=(1, 2)) - 1.12))
            b_step = annealed_step_budget(eff_budget, r)
            remask_sel, linked_pairs = select_adaptive_remask_positions(
                g_log, tokens != 4, rev_cnt, last_att, r, tokens,
                sf.pair_coupling, sf.pair_mismatch, b_step,
                threshold=0.35, rho_struct=rho_struct, interface_saliency=s_int, token_max_prob=p1_max,
            )
            if not bool(remask_sel.any().item()):
                break
            last_att = torch.where(remask_sel, torch.full_like(last_att, r), last_att)
            tok_m = tokens.masked_fill(remask_sel, 4)
            h_p2, l4_2, rp2, pr2, rr_cpx2, fm4_2 = _fwd_prorb(tok_m)
            keep_f = (~remask_sel).to(bpp_sym.dtype)
            bpp_m = bpp_sym * (0.5 + 0.5 * (keep_f.unsqueeze(-1) * keep_f.unsqueeze(-2)))
            rr_m = fuse_intramolecular_attention_with_bpp(rr_cpx2, fm4_2, bpp_m)
            memory.clear_remasked_anchors(remask_sel)
            sf_l = memory.peek_features(rp2, pr2, rr_m, step_t=r + 1, tokens=tok_m)
            tr, tw = extract_top_contact_pocket_tokens(p_res, sf_l.recip_pocket_dist, top_k=12)
            pr_n2 = normalized_distribution(pr2)
            s_int2 = torch.sigmoid(2.20 * (float(l_n) * pr_n2.mean(dim=(1, 2)) - 1.12))
            h_ad = residual(
                h_p2, sf_l.phi, prot_summary=p_sum, active_mask=remask_sel, esmc_summary=e_b,
                nonlocal_contact_dist=sf_l.nonlocal_contact_dist, pair_mismatch=sf_l.pair_mismatch,
                bpp_paired=bpp_p, interface_saliency=s_int2, top_res=tr, top_weights=tw,
            )
            l_ad = sota.rna_proj(h_ad)[..., [4, 5, 6, 7]].to(torch.float32)
            _, pred = sample_with_pair_coherence(
                l_ad, now_masked=(tok_m == 4), linked_pairs=linked_pairs,
                temperature=annealed_sampling_temp(r), pair_wc_bonus=1.35, pair_coupling_threshold=0.042, current_tokens=tok_m,
            )
            tokens = torch.where(tok_m == 4, pred, tok_m)
            rev_cnt = rev_cnt + remask_sel.long()
            bpp_sym, bpp_p = compute_vienna_bpp_batch(tokens, bpp_cache, mask_token_id=4)
            attn_rr = fuse_intramolecular_attention_with_bpp(rr_cpx2, fm4_2, bpp_sym)
            last_cauchy = js_divergence(rp2, prev_rp).mean(dim=(1, 2))
            prev_rp = rp2.detach()
            h_pure, pure_l4, attn_rp, attn_pr = h_p2, l4_2, rp2, pr2
            memory.register_commits(attn_rp, attn_pr, attn_rr, remask_sel, step_t=r + 1)
            sf = memory.peek_features(attn_rp, attn_pr, attn_rr, step_t=r + 1, tokens=tokens)
            u_feats, p1_max, _ = compute_token_uncertainty(l_ad)
    finally:
        residual.alpha_max = orig_alpha

    final_seqs = [decode_local_tokens(tokens[i]) for i in range(bsz)]
    lp_fin = F.log_softmax(pure_l4, dim=-1).gather(-1, tokens.clamp(0, 3).unsqueeze(-1)).squeeze(-1).mean(dim=-1).cpu().numpy()
    bpp_m = bpp_p.mean(dim=-1).cpu().numpy()
    mm_m = sf.pair_mismatch.mean(dim=-1).cpu().numpy()
    g_conf = torch.sigmoid(gate(h_pure, u_feats, clamp_gate_lag(sf.tau, 5.0), sf.phi)).mean(dim=-1).cpu().numpy()
    zeros = np.zeros(bsz, dtype=np.float64)
    phi_int, s_ll, s_struct, tiers = compute_internal_surrogate_fitness(
        final_seqs, lp_fin, lp_fin, bpp_m, mm_m, 1.0 - bpp_m, g_conf, zeros, rho_struct, eta_def * kappa_epist
    )
    sel_idx, blend_scores = select_debiased_wetlab_portfolio(
        seqs=final_seqs, s_ll=s_ll, reg_mult=zeros, t5_cons=lp_fin,
        cauchy_djs=last_cauchy.cpu().numpy(), gate_conf=g_conf, s_struct=s_struct,
        struct_bins=[0] * bsz, source_groups=["Base-1"] * bsz,
        d_epist=d_epist, k_max=min(int(top_k), bsz), min_edit_ratio=0.18,
        lambda_struct=0.22, lambda_src=float(lambda_src),
    )
    records = []
    for rk, i in enumerate(sel_idx, 1):
        records.append({
            "panel_rank": rk, "pool_index": int(i), "rna_sequence": final_seqs[i],
            "secondary_structure": ".", "vienna_mfe_kcal_25C": 0.0,
            "c_traj_score": round(float(blend_scores[i]), 4),
            "eta_trust": round(eta_def, 4), "rho_struct": round(rho_struct, 4),
            "comp_tier": tiers[i],
        })
    meta = {
        "eta_trust": eta_def, "rho_struct": rho_struct, "d_epist": d_epist,
        "attractive_stem_events": 0, "repulsive_unfold_events": 0,
    }
    return records, meta
