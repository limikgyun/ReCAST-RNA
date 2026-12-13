"""
Section 4.1 & 4.2 Two-Stage Training Objectives:
  - Stage 1: Early-commit error detection (BCE/Focal) + lambda_rec * L_MDLM + lambda_KL * non-revised KL trust region
  - Stage 2: Within-assay / within-construct / within-condition pairwise Diffusion-DPO alignment against frozen SOTA
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import torch
import torch.nn.functional as F


@dataclass
class PreferencePairBatch:
    construct_ids: Sequence[str]
    assay_ids: Sequence[str]
    condition_ids: Sequence[str]
    winner_logprobs: torch.Tensor       # log p_{theta+psi}(x^+ | P)
    loser_logprobs: torch.Tensor        # log p_{theta+psi}(x^- | P)
    sota_winner_logprobs: torch.Tensor  # log p_{theta_SOTA}(x^+ | P)
    sota_loser_logprobs: torch.Tensor   # log p_{theta_SOTA}(x^- | P)
    pair_separated_error: Sequence[bool]

    def validate_within_condition(
        self,
        winner_meta: Sequence[tuple[str, str, str]],
        loser_meta: Sequence[tuple[str, str, str]],
    ) -> None:
        if len(winner_meta) != len(loser_meta):
            raise ValueError("Winner and loser metadata lengths must match")
        for idx, (wm, lm) in enumerate(zip(winner_meta, loser_meta)):
            if wm != lm:
                raise ValueError(
                    f"Cross-assay/condition preference pair forbidden at index {idx}: winner={wm} vs loser={lm}"
                )


def binary_focal_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if gamma <= 0.0:
        return bce.mean()
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    return (((1.0 - p_t) ** gamma) * bce).mean()


def stage1_trajectory_loss(
    adapted_logits: torch.Tensor,
    target_tokens: torch.Tensor,
    revised_or_masked_positions: torch.Tensor,
    gate_logits_t2: torch.Tensor,
    early_draft_tokens_u1: torch.Tensor,
    early_commit_positions_u1: torch.Tensor,
    pure_sota_logits: Optional[torch.Tensor] = None,
    lambda_rec: float = 1.0,
    lambda_kl: float = 0.1,
    focal_gamma: float = 2.0,
) -> dict[str, torch.Tensor]:
    """
    Section 4.1 exact equation:
      L_Stage1 = L_BCE/Focal(g_i^(t_2), y_i) + lambda_rec * L_MDLM
                 + lambda_KL * sum_{i not in M_rev} D_KL(p_{theta+psi}(.|h_tilde_i) || p_{theta_SOTA}(.|h_i))
    """
    vocab_size = adapted_logits.shape[-1]

    if early_commit_positions_u1.any():
        y_err = (early_draft_tokens_u1 != target_tokens).to(gate_logits_t2.dtype)
        gate_loss = binary_focal_loss_with_logits(
            gate_logits_t2[early_commit_positions_u1],
            y_err[early_commit_positions_u1],
            gamma=focal_gamma,
        )
    else:
        gate_loss = gate_logits_t2.sum() * 0.0

    if revised_or_masked_positions.any():
        mdlm_loss = F.cross_entropy(
            adapted_logits[revised_or_masked_positions].view(-1, vocab_size),
            target_tokens[revised_or_masked_positions].view(-1),
        )
    else:
        mdlm_loss = adapted_logits.sum() * 0.0

    non_revised = ~revised_or_masked_positions
    if pure_sota_logits is not None and lambda_kl > 0.0 and non_revised.any():
        log_p_adapt = F.log_softmax(adapted_logits[non_revised], dim=-1)
        p_adapt = log_p_adapt.exp()
        log_p_sota = F.log_softmax(pure_sota_logits[non_revised].detach(), dim=-1)
        kl_trust = (p_adapt * (log_p_adapt - log_p_sota)).sum(dim=-1).mean()
    else:
        kl_trust = adapted_logits.sum() * 0.0

    total = gate_loss + lambda_rec * mdlm_loss + lambda_kl * kl_trust
    return {
        "loss": total,
        "gate_loss": gate_loss,
        "mdlm_loss": mdlm_loss,
        "kl_trust_loss": kl_trust,
    }


def stage2_within_condition_pair_loss(
    batch: PreferencePairBatch,
    beta_dpo: float = 0.1,
    require_separated_error: bool = True,
) -> dict[str, torch.Tensor]:
    """Section 4.2 exact within-assay pairwise Diffusion-DPO loss regularized against frozen SOTA."""
    mask = torch.tensor(
        [bool(ok) if require_separated_error else True for ok in batch.pair_separated_error],
        dtype=torch.bool,
        device=batch.winner_logprobs.device,
    )
    if not mask.any():
        raise ValueError("No valid error-separated within-condition preference pairs in batch")

    win_ratio = batch.winner_logprobs[mask] - batch.sota_winner_logprobs[mask]
    lose_ratio = batch.loser_logprobs[mask] - batch.sota_loser_logprobs[mask]
    margins = beta_dpo * (win_ratio - lose_ratio)
    loss = -F.logsigmoid(margins).mean()
    accuracy = (margins.detach() > 0).to(loss.dtype).mean()
    return {"loss": loss, "pair_accuracy": accuracy, "num_valid_pairs": mask.sum()}
