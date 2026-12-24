"""
Step 4A (ReCAST-RNA Track A+): Backprop-Free Amortized Meta-ICL Module (k = 0..16).

Key design guarantees:
  1) Analytical uniform-background reference contrast Delta_psi(s) = psi(s) - M_ref(L) in R^92
     (4-D 1-mer + 16-D 2-mer + 64-D 3-mer + 8-D ViennaRNA BPP stem/loop & complexity contrast)
     so even k=1 single positive observation carries a sharp, non-degenerate motif/structure signal.
  2) Exact k=0 Zero-Shot Identity: returns exact zeros for (z_icl, pocket_shift, delta_logits_icl,
     delta_gate_icl, seq_icl_score) whenever k == 0 or no valid support item exists.
  3) Zero Test-Time Backpropagation & Zero-Init Output Heads: pocket_shift_proj, logit_head, and
     gate_head are strictly zero-initialized so training starts from exact frozen Role-MoE behavior.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_reference_contrast_seq_features(
    tokens: torch.Tensor,
    bpp_paired: Optional[torch.Tensor] = None,
    mask_token_id: int = 4,
) -> torch.Tensor:
    """
    Compute length-normalized analytical reference-contrast features Delta_psi(s) in R^92:
      - [0:4]   1-mer frequency deviation (f_b - 0.25)
      - [4:20]  2-mer frequency deviation (f_ab - 1/16)
      - [20:84] 3-mer frequency deviation (f_abc - 1/64)
      - [84:92] 8-D structural/complexity contrast:
                  [mean_paired, loop_frac, loop_A/C/G/U_dev (4-D), stem_GC_minus_AU, homopolymer_run_ratio]
    Args:
      tokens: [B, L] integer tokens in {0:A, 1:C, 2:G, 3:U, 4:MASK}
      bpp_paired: optional [B, L] ViennaRNA non-local base-pair probabilities in [0, 1]
    Returns:
      [B, 92] float32 tensor
    """
    dev = tokens.device
    bsz, seq_len = tokens.shape
    valid_1 = (tokens >= 0) & (tokens < mask_token_id)
    tok_c = tokens.clamp(0, 3)
    oh = F.one_hot(tok_c, num_classes=4).to(torch.float32) * valid_1.unsqueeze(-1).to(torch.float32)  # [B, L, 4]
    denom_1 = valid_1.to(torch.float32).sum(dim=-1, keepdim=True).clamp_min(1.0)
    f1 = oh.sum(dim=1) / denom_1  # [B, 4]
    d1 = f1 - 0.25

    if seq_len >= 2:
        v2 = (valid_1[:, :-1] & valid_1[:, 1:]).to(torch.float32)
        idx2 = tok_c[:, :-1] * 4 + tok_c[:, 1:]
        oh2 = F.one_hot(idx2, num_classes=16).to(torch.float32) * v2.unsqueeze(-1)
        f2 = oh2.sum(dim=1) / v2.sum(dim=-1, keepdim=True).clamp_min(1.0)
        d2 = f2 - (1.0 / 16.0)
    else:
        d2 = torch.zeros((bsz, 16), dtype=torch.float32, device=dev)

    if seq_len >= 3:
        v3 = (valid_1[:, :-2] & valid_1[:, 1:-1] & valid_1[:, 2:]).to(torch.float32)
        idx3 = tok_c[:, :-2] * 16 + tok_c[:, 1:-1] * 4 + tok_c[:, 2:]
        oh3 = F.one_hot(idx3, num_classes=64).to(torch.float32) * v3.unsqueeze(-1)
        f3 = oh3.sum(dim=1) / v3.sum(dim=-1, keepdim=True).clamp_min(1.0)
        d3 = f3 - (1.0 / 64.0)
    else:
        d3 = torch.zeros((bsz, 64), dtype=torch.float32, device=dev)

    # 8-D structural & complexity contrast
    s_feat = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)
    if bpp_paired is not None:
        bp = bpp_paired.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0) * valid_1.to(torch.float32)
        unp = (1.0 - bp) * valid_1.to(torch.float32)
        mean_paired = bp.sum(dim=-1) / denom_1.squeeze(-1)
        loop_frac = unp.sum(dim=-1) / denom_1.squeeze(-1)
        loop_freq = (oh * unp.unsqueeze(-1)).sum(dim=1) / denom_1  # [B, 4]
        loop_dev = loop_freq - 0.25 * loop_frac.unsqueeze(-1)
        stem_freq = (oh * bp.unsqueeze(-1)).sum(dim=1) / bp.sum(dim=-1, keepdim=True).clamp_min(1.0)
        stem_gc_minus_au = (stem_freq[:, 1] + stem_freq[:, 2]) - (stem_freq[:, 0] + stem_freq[:, 3])
        s_feat[:, 0] = mean_paired - 0.35
        s_feat[:, 1] = loop_frac - 0.65
        s_feat[:, 2:6] = loop_dev
        s_feat[:, 6] = stem_gc_minus_au

    # Adjacent identical-base fraction (proxy for homopolymer run ratio minus uniform 0.25)
    if seq_len >= 2:
        v2 = (valid_1[:, :-1] & valid_1[:, 1:]).to(torch.float32)
        same_adj = ((tok_c[:, :-1] == tok_c[:, 1:]).to(torch.float32) * v2).sum(dim=-1) / v2.sum(dim=-1).clamp_min(1.0)
        s_feat[:, 7] = same_adj - 0.25

    return torch.cat([d1, d2, d3, s_feat], dim=-1)


def pool_hidden_128(h_pure: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Pool [B, L, 64] ProRB hidden states -> [B, 128] (mean || max)."""
    if valid_mask is None:
        h_mean = h_pure.mean(dim=1)
        h_max = h_pure.max(dim=1).values
    else:
        mf = valid_mask.unsqueeze(-1).to(h_pure.dtype)
        h_mean = (h_pure * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        h_m = h_pure.masked_fill(~valid_mask.unsqueeze(-1), -1e4)
        h_max = h_m.max(dim=1).values
    return torch.cat([h_mean, h_max], dim=-1)


class AmortizedMetaICLModule(nn.Module):
    """
    Permutation-invariant backprop-free Meta-ICL encoder + site-conditioned generative modulation heads.
    Produces:
      - z_icl:            [B, 128] amortized task context vector (exact 0 at k=0)
      - pocket_shift:     [B, 128] zero-init additive shift to Role-MoE pocket embedding
      - delta_logits_icl: [B, L, 4] zero-init site restoration log-potential adjustment
      - delta_gate_icl:   [B, L] zero-init site remasking gate logit adjustment
      - seq_icl_score:    [B] scalar support-conditioned sequence binding preference score
    """

    def __init__(
        self,
        psi_dim: int = 92,
        h_dim: int = 64,
        ctx_dim: int = 128,
        num_heads: int = 2,
    ) -> None:
        super().__init__()
        self.psi_dim = int(psi_dim)
        self.h_dim = int(h_dim)
        self.h_pool_dim = 2 * int(h_dim)
        self.ctx_dim = int(ctx_dim)

        sup_in_dim = self.psi_dim + self.h_pool_dim + 2  # delta_psi(92) + h_pool(128) + y(1) + 1/sqrt(k)(1)
        self.sup_encoder = nn.Sequential(
            nn.Linear(sup_in_dim, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
            nn.Linear(ctx_dim, ctx_dim),
            nn.LayerNorm(ctx_dim),
        )
        self.query_proj = nn.Sequential(
            nn.Linear(2 * ctx_dim, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=ctx_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
        self.ctx_norm = nn.LayerNorm(ctx_dim)
        self.ctx_fuse = nn.Sequential(
            nn.Linear(2 * ctx_dim, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
        )

        # Zero-init pocket shift into Role-MoE FiLM & router
        self.pocket_shift_proj = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim),
            nn.SiLU(),
            nn.Linear(ctx_dim, ctx_dim),
        )
        nn.init.zeros_(self.pocket_shift_proj[-1].weight)
        nn.init.zeros_(self.pocket_shift_proj[-1].bias)

        # Site-conditioned multi-kernel conv head (k=3, 5, 7) with FiLM(z_icl)
        site_ch = 4 + 1 + h_dim  # one_hot(4) + bpp_paired(1) + h_pure(64)
        self.conv3 = nn.Conv1d(site_ch, 32, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(site_ch, 32, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(site_ch, 32, kernel_size=7, padding=3)
        self.site_norm = nn.LayerNorm(96)
        self.site_film = nn.Linear(ctx_dim, 192)
        nn.init.zeros_(self.site_film.weight)
        nn.init.zeros_(self.site_film.bias)

        self.logit_head = nn.Linear(96, 4)
        nn.init.zeros_(self.logit_head.weight)
        nn.init.zeros_(self.logit_head.bias)

        self.gate_head = nn.Linear(96, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

        # Support-conditioned sequence prototype scorer (used in episodic loss & AFK P_cal)
        self.proto_head = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim),
            nn.SiLU(),
            nn.Linear(ctx_dim, ctx_dim),
        )
        self.cand_proj = nn.Sequential(
            nn.Linear(self.psi_dim + self.h_pool_dim, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
            nn.Linear(ctx_dim, ctx_dim),
        )
        self.score_bias = nn.Parameter(torch.zeros(1))
        self.raw_score_scale = nn.Parameter(torch.tensor(math.log(math.expm1(1.5))))

    def encode_support(
        self,
        z_pocket: torch.Tensor,
        sup_delta_psi: Optional[torch.Tensor],
        sup_h_pool: Optional[torch.Tensor],
        sup_y: Optional[torch.Tensor],
        sup_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a batch of support sets into permutation-invariant z_icl [B, 128] and pocket_shift [B, 128].
        Guarantees exact zeros whenever k == 0 or sup_mask has zero valid entries for a batch item.
        """
        bsz = z_pocket.shape[0]
        dev = z_pocket.device
        dt = z_pocket.dtype
        zeros_ctx = torch.zeros((bsz, self.ctx_dim), dtype=dt, device=dev)

        if sup_delta_psi is None or sup_h_pool is None or sup_y is None or sup_mask is None:
            return zeros_ctx, zeros_ctx
        if sup_delta_psi.shape[1] == 0:
            return zeros_ctx, zeros_ctx

        sm_bool = sup_mask.to(device=dev, dtype=torch.bool)
        k_counts = sm_bool.to(dt).sum(dim=1)  # [B]
        has_any = k_counts > 0.0
        if not bool(has_any.any().item()):
            return zeros_ctx, zeros_ctx

        # Build safe non-empty mask for attention so all-false rows never produce NaN
        safe_mask = sm_bool.clone()
        empty_rows = ~has_any
        if bool(empty_rows.any().item()):
            safe_mask[empty_rows, 0] = True

        k_inv_sqrt = (1.0 / k_counts.clamp_min(1.0).sqrt()).view(bsz, 1, 1).expand(-1, sup_delta_psi.shape[1], 1)
        y_t = sup_y.to(device=dev, dtype=dt)
        if y_t.dim() == 2:
            y_t = y_t.unsqueeze(-1)
        sup_in = torch.cat([sup_delta_psi.to(dt), sup_h_pool.to(dt), y_t, k_inv_sqrt], dim=-1)
        s_emb = self.sup_encoder(sup_in)  # [B, k, D]

        # Signed contrast summary: mean(pos) - mean(neg)
        pos_w = ((y_t.squeeze(-1) > 0.0) & sm_bool).to(dt).unsqueeze(-1)
        neg_w = ((y_t.squeeze(-1) <= 0.0) & sm_bool).to(dt).unsqueeze(-1)
        pos_mean = (s_emb * pos_w).sum(dim=1) / pos_w.sum(dim=1).clamp_min(1.0)
        neg_mean = (s_emb * neg_w).sum(dim=1) / neg_w.sum(dim=1).clamp_min(1.0)
        signed_mean = pos_mean - neg_mean

        q = self.query_proj(torch.cat([z_pocket.to(dt), signed_mean], dim=-1)).unsqueeze(1)  # [B, 1, D]
        attn_out, _ = self.cross_attn(q, s_emb, s_emb, key_padding_mask=~safe_mask, need_weights=False)
        attn_vec = self.ctx_norm(attn_out.squeeze(1))

        alpha_shot = (k_counts / (k_counts + 2.0)).unsqueeze(-1)  # [B, 1]
        z_raw = self.ctx_fuse(torch.cat([attn_vec, signed_mean], dim=-1))
        z_icl = torch.where(has_any.unsqueeze(-1), alpha_shot * z_raw, zeros_ctx)
        p_shift = torch.where(has_any.unsqueeze(-1), self.pocket_shift_proj(z_icl), zeros_ctx)
        return z_icl, p_shift

    def compute_site_modulations(
        self,
        tokens: torch.Tensor,
        h_pure: torch.Tensor,
        bpp_paired: torch.Tensor,
        z_icl: torch.Tensor,
        mask_token_id: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return zero-init (delta_logits_icl [B, L, 4], delta_gate_icl [B, L]). Exact 0 when z_icl == 0."""
        bsz, seq_len = tokens.shape
        dev = tokens.device
        dt = h_pure.dtype
        active = z_icl.abs().sum(dim=-1) > 1e-9
        if not bool(active.any().item()):
            return (
                torch.zeros((bsz, seq_len, 4), dtype=dt, device=dev),
                torch.zeros((bsz, seq_len), dtype=dt, device=dev),
            )
        valid_tok = (tokens >= 0) & (tokens < mask_token_id)
        oh = F.one_hot(tokens.clamp(0, 3), num_classes=4).to(dt) * valid_tok.unsqueeze(-1).to(dt)
        bp = bpp_paired.to(dt).unsqueeze(-1)
        x = torch.cat([oh, bp, h_pure], dim=-1).transpose(1, 2)  # [B, C, L]
        c_cat = torch.cat([self.conv3(x), self.conv5(x), self.conv7(x)], dim=1).transpose(1, 2)  # [B, L, 96]
        c_ln = self.site_norm(c_cat)
        gamma, beta = self.site_film(z_icl).unsqueeze(1).chunk(2, dim=-1)
        m = F.silu((1.0 + torch.tanh(gamma)) * c_ln + beta)
        d_logits = self.logit_head(m) * active.to(dt).view(bsz, 1, 1)
        d_gate = self.gate_head(m).squeeze(-1) * active.to(dt).view(bsz, 1)
        return d_logits, d_gate

    def score_candidates(
        self,
        cand_delta_psi: torch.Tensor,
        cand_h_pool: torch.Tensor,
        z_icl: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute support-conditioned binding logit score [B] for each candidate.
        Returns exact zeros when z_icl == 0 (k=0).
        """
        active = (z_icl.abs().sum(dim=-1) > 1e-9).to(z_icl.dtype)
        proto = self.proto_head(z_icl)  # [B, D]
        c_vec = self.cand_proj(torch.cat([cand_delta_psi.to(z_icl.dtype), cand_h_pool.to(z_icl.dtype)], dim=-1))
        scale = F.softplus(self.raw_score_scale).clamp(0.1, 10.0)
        dot = (proto * c_vec).sum(dim=-1) / math.sqrt(float(self.ctx_dim))
        return active * (scale * dot + self.score_bias)
