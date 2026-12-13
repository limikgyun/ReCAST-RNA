"""
Equal-NFE 3-way controller for Mode A (masked diffusion from scratch) & Mode B (post-hoc iterative refinement).
Records 0-extra-NFE terminal trajectory-stability diagnostics at round R:
  - terminal_cauchy_d_js:  D_JS(a^(R), a^(R-1)) step-to-step cross-attention contraction in final round
  - terminal_attn_entropy: H(a^(R)) cross-attention Shannon entropy across protein residues
  - terminal_gate_conflict: post-commit gate conflict alarm probability
  - terminal_adapted_conf: protein-conditioned predictive consistency (0 extra backbone NFE)
  - terminal_token_conf:   memoryless unadapted predictive confidence control
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Callable, List, Optional, Union
import time
import torch

from .trajectory_memory import (
    CrossAttentionTrajectoryMemory,
    compute_token_uncertainty,
    js_divergence,
    shannon_entropy,
)
from .remasking_gate import NonMonotonicRemaskingGate, TrustResidualAdapter, ZeroInitResidualAdapter


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass
class GenerationTrace:
    condition: str  # "base" | "memoryless_review" | "trajectory_review"
    mode: str       # "mode_a" | "mode_b"
    tokens: torch.Tensor
    nfe: int
    total_remasked_tokens: int
    changed_after_review_tokens: int
    remasked_site_d_js: List[float]
    kept_site_d_js: List[float]
    elapsed_sec: float
    # 0-extra-NFE per-candidate terminal trajectory-stability diagnostics ([B] tensors on CPU)
    terminal_anchor_d_js: Optional[torch.Tensor] = None
    terminal_ema_d_js: Optional[torch.Tensor] = None
    terminal_pos_delta_h: Optional[torch.Tensor] = None
    terminal_gate_conflict: Optional[torch.Tensor] = None
    terminal_token_conf: Optional[torch.Tensor] = None
    terminal_cauchy_d_js: Optional[torch.Tensor] = None
    terminal_attn_entropy: Optional[torch.Tensor] = None
    terminal_adapted_conf: Optional[torch.Tensor] = None

    @property
    def terminal_step_d_js(self) -> Optional[torch.Tensor]:
        """Standard alias for final-round step-to-step cross-attention contraction D_JS(a^(R), a^(R-1))."""
        return self.terminal_cauchy_d_js


ResidualModule = Union[ZeroInitResidualAdapter, TrustResidualAdapter]


def _sample_or_argmax(logits_v: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature <= 0.0:
        probs = torch.softmax(logits_v, dim=-1)
        conf, pred = probs.max(dim=-1)
        return conf, pred
    probs = torch.softmax(logits_v / temperature, dim=-1)
    bsz, seq_len, vocab = probs.shape
    pred = torch.multinomial(probs.reshape(-1, vocab), 1).reshape(bsz, seq_len)
    conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
    return conf, pred


def _invoke_backbone_step(
    backbone_step: Callable,
    tokens: torch.Tensor,
    phi_opt: Optional[torch.Tensor],
    active_mask: Optional[torch.Tensor] = None,
    memory: Optional[CrossAttentionTrajectoryMemory] = None,
    use_history: bool = False,
    next_step_t: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Backward-compatible dispatcher supporting 2-arg legacy step_fn and 5-arg Stage ① step_fn."""
    sig = inspect.signature(backbone_step)
    if len(sig.parameters) >= 3:
        out = backbone_step(tokens, phi_opt, active_mask, memory if use_history else None, next_step_t)
    else:
        out = backbone_step(tokens, phi_opt)
    if len(out) == 4:
        return out[0], out[1], out[2], out[3]
    return out[0], out[1], out[2], None


class EqualNFEController:
    def __init__(
        self,
        mask_token_id: int,
        vocab_size: int,
        total_nfe: int = 12,
        review_steps: int = 4,
        remask_budget_per_step: int = 2,
        gate_threshold: float = 0.5,
        ema_beta: float = 0.85,
    ) -> None:
        if total_nfe <= 0 or review_steps < 0 or review_steps >= total_nfe:
            raise ValueError("Require 0 <= review_steps < total_nfe and total_nfe > 0")
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size
        self.total_nfe = total_nfe
        self.review_steps = review_steps
        self.draft_steps = total_nfe - review_steps
        self.remask_budget_per_step = remask_budget_per_step
        self.gate_threshold = gate_threshold
        self.ema_beta = ema_beta

    @torch.no_grad()
    def run(
        self,
        condition: str,
        backbone_step: Callable,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        gate: Optional[NonMonotonicRemaskingGate] = None,
        residual_adapter: Optional[ResidualModule] = None,
        initial_complete_tokens: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
    ) -> GenerationTrace:
        if condition not in {"base", "memoryless_review", "trajectory_review"}:
            raise ValueError(f"Unknown condition: {condition}")
        if condition != "base" and gate is None:
            raise ValueError(f"Gate is required for {condition}")

        t0 = time.perf_counter()
        mode = "mode_b" if initial_complete_tokens is not None else "mode_a"
        use_history = condition == "trajectory_review"
        is_trust_res = isinstance(residual_adapter, TrustResidualAdapter)
        memory = CrossAttentionTrajectoryMemory(ema_beta=self.ema_beta)

        if initial_complete_tokens is None:
            tokens = torch.full((batch_size, seq_len), self.mask_token_id, dtype=torch.long, device=device)
        else:
            tokens = initial_complete_tokens.clone().to(device)

        revision_counts = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
        nfe = 0
        total_remasked = 0
        changed_tokens = 0
        remasked_d_js: List[float] = []
        kept_d_js: List[float] = []

        draft_budget = self.total_nfe if condition == "base" else (1 if mode == "mode_b" else self.draft_steps)
        review_budget = self.total_nfe - draft_budget

        prev_cross_attn: Optional[torch.Tensor] = None
        last_adapted_conf: Optional[torch.Tensor] = None

        for step_idx in range(draft_budget):
            prev_masked = tokens == self.mask_token_id
            logits, hidden, cross_attn, _ = _invoke_backbone_step(backbone_step, tokens, None)
            nfe += 1
            prev_cross_attn = cross_attn.detach()
            step_feats = memory.step_features(cross_attn, step_t=nfe)
            logits_v = logits[..., : self.vocab_size]
            u_feats, p1_max, _ = compute_token_uncertainty(logits_v)
            conf, pred = _sample_or_argmax(logits_v, temperature=temperature)

            if mode == "mode_b" and step_idx == 0:
                memory.register_commits(cross_attn, tokens != self.mask_token_id, step_t=nfe)
            elif prev_masked.any():
                remaining = draft_budget - step_idx
                newly_committed = torch.zeros_like(prev_masked)
                for b in range(batch_size):
                    masked_idx = torch.nonzero(prev_masked[b], as_tuple=False).squeeze(-1)
                    if masked_idx.numel() == 0:
                        continue
                    reveal_k = masked_idx.numel() if remaining == 1 else max(1, _ceil_div(masked_idx.numel(), remaining))
                    _, top_local = torch.topk(conf[b, masked_idx], k=min(reveal_k, masked_idx.numel()))
                    chosen = masked_idx[top_local]
                    tokens[b, chosen] = pred[b, chosen]
                    newly_committed[b, chosen] = True
                if newly_committed.any():
                    memory.register_commits(cross_attn, newly_committed, step_t=nfe)

        last_gate_conflict = torch.zeros((batch_size,), dtype=torch.float32)
        last_cauchy_djs = torch.zeros((batch_size,), dtype=torch.float32)

        for _ in range(review_budget):
            pre_review_tokens = tokens.clone()
            is_unmasked = tokens != self.mask_token_id
            phi_eff, tau_eff = step_feats.masked_if_memoryless(use_history=use_history)

            if residual_adapter is not None and not is_trust_res:
                gated_hidden = residual_adapter(hidden, phi_eff)
            else:
                gated_hidden = hidden

            gate_logits = gate(gated_hidden, u_feats, tau_eff, phi_eff)
            remask_sel = gate.select_remask_positions(
                gate_logits,
                is_unmasked=is_unmasked,
                revision_counts=revision_counts,
                budget_per_seq=self.remask_budget_per_step,
                threshold=self.gate_threshold,
            )

            if remask_sel.any():
                remasked_d_js.extend(step_feats.d_js_anchor_mean[remask_sel].detach().cpu().tolist())
            kept_mask = is_unmasked & (~remask_sel)
            if kept_mask.any():
                kept_d_js.extend(step_feats.d_js_anchor_mean[kept_mask].detach().cpu().tolist())

            tokens = tokens.masked_fill(remask_sel, self.mask_token_id)
            revision_counts = revision_counts + remask_sel.long()
            total_remasked += int(remask_sel.sum().item())

            logits, hidden, cross_attn, full_adapted_l4 = _invoke_backbone_step(
                backbone_step,
                tokens,
                phi_eff if residual_adapter is not None else None,
                active_mask=remask_sel,
                memory=memory,
                use_history=use_history,
                next_step_t=nfe + 1,
            )
            nfe += 1

            # Step-to-step cross-attention contraction D_JS(a^(t), a^(t-1)) before overwriting prev_cross_attn
            if prev_cross_attn is not None:
                c_curr = cross_attn if cross_attn.dim() == 4 else cross_attn.unsqueeze(1)
                c_prev = prev_cross_attn if prev_cross_attn.dim() == 4 else prev_cross_attn.unsqueeze(1)
                last_cauchy_djs = js_divergence(c_curr, c_prev).mean(dim=(1, 2)).detach().cpu()
            prev_cross_attn = cross_attn.detach()

            memory.clear_remasked_anchors(remask_sel)
            step_feats = memory.step_features(cross_attn, step_t=nfe)
            logits_v = logits[..., : self.vocab_size]
            u_feats, p1_max, _ = compute_token_uncertainty(logits_v)
            conf, pred = _sample_or_argmax(logits_v, temperature=temperature)

            now_masked = tokens == self.mask_token_id
            tokens = torch.where(now_masked, pred, tokens)
            if now_masked.any():
                memory.register_commits(cross_attn, now_masked, step_t=nfe)
            changed_tokens += int(((tokens != pre_review_tokens) & remask_sel).sum().item())

            # Post-commit gate conflict readout (freshly committed sites are now properly re-anchored!)
            post_feats = memory.peek_features(cross_attn, step_t=nfe)
            phi_post, tau_post = post_feats.masked_if_memoryless(use_history=use_history)
            if full_adapted_l4 is not None:
                u_post, p_adapt_max, _ = compute_token_uncertainty(full_adapted_l4[..., : self.vocab_size])
                last_adapted_conf = p_adapt_max.mean(dim=-1).detach().cpu()
            else:
                u_post = u_feats
                last_adapted_conf = p1_max.mean(dim=-1).detach().cpu()
            term_g_logits = gate(hidden, u_post, tau_post, phi_post)
            last_gate_conflict = torch.sigmoid(term_g_logits).mean(dim=-1).detach().cpu()

        c_term = cross_attn if cross_attn.dim() == 4 else cross_attn.unsqueeze(1)
        term_attn_ent = shannon_entropy(c_term).mean(dim=(1, 2)).detach().cpu()
        term_anc_djs = step_feats.phi[..., 0::4].mean(dim=(-1, -2)).detach().cpu()
        term_ema_djs = step_feats.phi[..., 1::4].mean(dim=(-1, -2)).detach().cpu()
        term_pos_dh = step_feats.phi[..., 2::4].mean(dim=-1).clamp_min(0.0).mean(dim=-1).detach().cpu()
        term_tok_conf = p1_max.mean(dim=-1).detach().cpu()
        if last_adapted_conf is None:
            last_adapted_conf = term_tok_conf

        return GenerationTrace(
            condition=condition,
            mode=mode,
            tokens=tokens,
            nfe=nfe,
            total_remasked_tokens=total_remasked,
            changed_after_review_tokens=changed_tokens,
            remasked_site_d_js=remasked_d_js,
            kept_site_d_js=kept_d_js,
            elapsed_sec=time.perf_counter() - t0,
            terminal_anchor_d_js=term_anc_djs,
            terminal_ema_d_js=term_ema_djs,
            terminal_pos_delta_h=term_pos_dh,
            terminal_gate_conflict=last_gate_conflict,
            terminal_token_conf=term_tok_conf,
            terminal_cauchy_d_js=last_cauchy_djs,
            terminal_attn_entropy=term_attn_ent,
            terminal_adapted_conf=last_adapted_conf,
        )
