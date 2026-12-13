"""
Section 2.1-2.3: Cross-Attention Trajectory Memory (Commit Anchor + EMA) & 4G Drift Features.
Graph-detached O(1)-step buffers prevent multi-step BPTT memory explosion.
Includes read-only `peek_features` so active remasking steps measure exact live drift against
their prior commit anchor before re-anchoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math
import torch


@dataclass
class TrajectoryStepFeatures:
    """
    Per-position features at step t:
      - phi: [B, L_R, 4 * G] -> (d_anchor, d_ema, delta_H_anchor, H_curr) across G layer/head groups,
        where H denotes Shannon entropy and d_* denotes Jensen-Shannon divergence D_JS
      - tau: [B, L_R, 1]     -> elapsed steps (t - t_i^*) since position i was committed
      - d_js_anchor_mean: [B, L_R] -> group-averaged anchor Jensen-Shannon divergence (for interpretability logging)
    """
    phi: torch.Tensor
    tau: torch.Tensor
    d_js_anchor_mean: torch.Tensor

    def masked_if_memoryless(self, use_history: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Section 5.2 Condition 2: when use_history=False, mask BOTH phi_i^(t) and tau_i^(t) to zero."""
        if use_history:
            return self.phi, self.tau
        return torch.zeros_like(self.phi), torch.zeros_like(self.tau)


def normalized_distribution(attn: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = torch.clamp(attn, min=0.0)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(eps)


def shannon_entropy(p: torch.Tensor, base: float = 2.0, eps: float = 1e-12) -> torch.Tensor:
    p_n = normalized_distribution(p, eps=eps)
    inv_log = 1.0 / math.log(base)
    return -(p_n * torch.log(p_n + eps) * inv_log).sum(dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, base: float = 2.0, eps: float = 1e-12) -> torch.Tensor:
    p_n = normalized_distribution(p, eps=eps)
    q_n = normalized_distribution(q, eps=eps)
    m = 0.5 * (p_n + q_n)
    inv_log = 1.0 / math.log(base)
    kl_pm = (p_n * (torch.log(p_n.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1) * inv_log
    kl_qm = (q_n * (torch.log(q_n.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1) * inv_log
    return torch.clamp(0.5 * (kl_pm + kl_qm), min=0.0)


def compute_token_uncertainty(logits: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Section 2.3 token uncertainty features u_i^(t) in R^3:
      1) 1 - p_max
      2) top-1 vs top-2 probability margin (p_(1) - p_(2))
      3) token predictive Shannon entropy H_tok
    Returns (u_features [B, L_R, 3], p_max [B, L_R], argmax_tokens [B, L_R]).
    """
    probs = torch.softmax(logits, dim=-1)
    k = min(2, probs.shape[-1])
    top_vals, top_idx = torch.topk(probs, k=k, dim=-1)
    p1 = top_vals[..., 0]
    p2 = top_vals[..., 1] if k > 1 else torch.zeros_like(p1)
    one_minus_pmax = 1.0 - p1
    margin = p1 - p2
    tok_entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
    u = torch.stack([one_minus_pmax, margin, tok_entropy], dim=-1)
    return u, p1, top_idx[..., 0]


class CrossAttentionTrajectoryMemory:
    """
    Section 2.1-2.2 Trajectory Memory maintaining detached buffers per group g in {1..G}:
      1) Commit anchor a_i^commit at commit step t_i^* (re-anchored when remasked and re-committed)
      2) EMA distribution a_bar_i^(t) = beta * a_bar_i^(t-1) + (1 - beta) * a_i^(t), beta in [0.8, 0.95]
    """

    def __init__(self, ema_beta: float = 0.85, base: float = 2.0, eps: float = 1e-12) -> None:
        if not (0.0 <= ema_beta < 1.0):
            raise ValueError(f"ema_beta must be in [0, 1), got {ema_beta}")
        self.ema_beta = ema_beta
        self.base = base
        self.eps = eps
        self._commit_anchor: Optional[torch.Tensor] = None  # [B, G, L_R, L_P]
        self._has_anchor: Optional[torch.Tensor] = None     # [B, L_R] bool
        self._commit_step: Optional[torch.Tensor] = None    # [B, L_R] long
        self._ema_attn: Optional[torch.Tensor] = None       # [B, G, L_R, L_P]

    def reset(self) -> None:
        self._commit_anchor = None
        self._has_anchor = None
        self._commit_step = None
        self._ema_attn = None

    def _canonicalize_attn(self, attn_weights: torch.Tensor) -> torch.Tensor:
        if attn_weights.dim() == 3:
            attn_weights = attn_weights.unsqueeze(1)  # G=1 -> [B, 1, L_R, L_P]
        if attn_weights.dim() != 4:
            raise ValueError(f"Expected 3D or 4D cross-attention tensor, got {tuple(attn_weights.shape)}")
        return normalized_distribution(attn_weights, eps=self.eps)

    def register_commits(self, attn_weights: torch.Tensor, newly_committed_mask: torch.Tensor, step_t: int) -> None:
        """Record/refresh commit anchor a_i^commit and t_i^* for newly unmasked (or re-committed) sites."""
        curr = self._canonicalize_attn(attn_weights).detach()
        bsz, groups, l_r, l_p = curr.shape
        if self._commit_anchor is None:
            self._commit_anchor = curr.clone()
            self._has_anchor = torch.zeros((bsz, l_r), dtype=torch.bool, device=curr.device)
            self._commit_step = torch.zeros((bsz, l_r), dtype=torch.long, device=curr.device)

        expand_mask = newly_committed_mask.unsqueeze(1).unsqueeze(-1).expand(bsz, groups, l_r, l_p)
        self._commit_anchor = torch.where(expand_mask, curr, self._commit_anchor)
        self._has_anchor = self._has_anchor | newly_committed_mask
        self._commit_step = torch.where(
            newly_committed_mask,
            torch.full_like(self._commit_step, step_t),
            self._commit_step,
        )

    def clear_remasked_anchors(self, remasked_mask: torch.Tensor) -> None:
        """Clear commit flag on remasked sites so their next unmasking records a fresh anchor."""
        if self._has_anchor is not None:
            self._has_anchor = self._has_anchor & (~remasked_mask)

    def peek_features(self, attn_weights: torch.Tensor, step_t: int) -> TrajectoryStepFeatures:
        """Read-only drift calculation against current commit anchor and EMA without mutating buffers."""
        curr = self._canonicalize_attn(attn_weights)
        bsz, groups, l_r, _ = curr.shape
        h_curr = shannon_entropy(curr, base=self.base, eps=self.eps)

        if self._ema_attn is None:
            d_ema = torch.zeros_like(h_curr)
        else:
            d_ema = js_divergence(curr, self._ema_attn, base=self.base, eps=self.eps)

        if self._commit_anchor is None or self._has_anchor is None or self._commit_step is None:
            d_anchor = torch.zeros_like(h_curr)
            delta_h = torch.zeros_like(h_curr)
            tau = torch.zeros((bsz, l_r, 1), dtype=curr.dtype, device=curr.device)
        else:
            valid = self._has_anchor.unsqueeze(1)
            raw_d_anchor = js_divergence(curr, self._commit_anchor, base=self.base, eps=self.eps)
            h_anchor = shannon_entropy(self._commit_anchor, base=self.base, eps=self.eps)
            d_anchor = torch.where(valid, raw_d_anchor, torch.zeros_like(raw_d_anchor))
            delta_h = torch.where(valid, h_curr - h_anchor, torch.zeros_like(h_curr))
            raw_tau = (step_t - self._commit_step).clamp_min(0).to(curr.dtype)
            tau = torch.where(self._has_anchor, raw_tau, torch.zeros_like(raw_tau)).unsqueeze(-1)

        stacked = torch.stack([d_anchor, d_ema, delta_h, h_curr], dim=-1)
        phi = stacked.permute(0, 2, 1, 3).reshape(bsz, l_r, 4 * groups)
        return TrajectoryStepFeatures(phi=phi, tau=tau, d_js_anchor_mean=d_anchor.mean(dim=1))

    def step_features(self, attn_weights: torch.Tensor, step_t: int) -> TrajectoryStepFeatures:
        """
        Compute phi_i^(t) in R^{4G} = [d_anchor, d_ema, delta_H_anchor, H_curr] and tau_i^(t) = t - t_i^*,
        then advance the detached EMA buffer a_bar^(t).
        """
        feats = self.peek_features(attn_weights, step_t=step_t)
        curr = self._canonicalize_attn(attn_weights).detach()
        if self._ema_attn is None:
            self._ema_attn = curr
        else:
            self._ema_attn = normalized_distribution(
                self.ema_beta * self._ema_attn + (1.0 - self.ema_beta) * curr,
                eps=self.eps,
            )
        return feats
