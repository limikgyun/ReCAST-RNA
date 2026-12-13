"""
Standalone Upstream Backbone Loader and End-to-End Inference Runner for ReCAST-RNA.

Loads frozen upstream `ProRB-Pretrain` (ymaaaa/ProRB-pretrain) and `RNAtranslator`
(SobhaniLab/RNAtranslator) weights alongside the 0.06%-parameter `ReCAST-RNA`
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
