"""ReCAST-RNA: Tri-Directional Trajectory Memory, Regime-Adaptive Structural Remasking, and Prior-Deficit-Gated Residual Adaptation."""
from .trajectory_memory import CrossAttentionTrajectoryMemory, TrajectoryStepFeatures, compute_token_uncertainty
from .remasking_gate import (
    NonMonotonicRemaskingGate,
    ZeroInitResidualAdapter,
    TrustResidualAdapter,
    LoRALinear,
    freeze_sota_backbone_eval,
    inject_lora_adapters,
)
from .nfe_controller import EqualNFEController, GenerationTrace
from .training import PreferencePairBatch, stage1_trajectory_loss, stage2_within_condition_pair_loss
from .eval_panel import evaluate_k_panel, fold_dot_bracket_nussinov, summarize_paired_outcomes
from .trajectory_compression import score_trajectory_convergence, select_convergent_diverse_panel
from .structure_coupled_memory import (
    StructureCoupledEqualNFEController,
    StructureCoupledTrustResidualAdapter,
    TriDirectionalStepFeatures,
    TriDirectionalStructureTrajectoryMemory,
    build_nonlocal_contact_maps,
    compute_stem_pair_mismatch,
    sample_with_pair_coherence,
    select_pair_linked_remask_positions,
)

__all__ = [
    "CrossAttentionTrajectoryMemory",
    "TrajectoryStepFeatures",
    "compute_token_uncertainty",
    "NonMonotonicRemaskingGate",
    "ZeroInitResidualAdapter",
    "TrustResidualAdapter",
    "LoRALinear",
    "freeze_sota_backbone_eval",
    "inject_lora_adapters",
    "EqualNFEController",
    "GenerationTrace",
    "PreferencePairBatch",
    "stage1_trajectory_loss",
    "stage2_within_condition_pair_loss",
    "evaluate_k_panel",
    "fold_dot_bracket_nussinov",
    "summarize_paired_outcomes",
    "score_trajectory_convergence",
    "select_convergent_diverse_panel",
    "TriDirectionalStepFeatures",
    "TriDirectionalStructureTrajectoryMemory",
    "StructureCoupledTrustResidualAdapter",
    "StructureCoupledEqualNFEController",
    "build_nonlocal_contact_maps",
    "compute_stem_pair_mismatch",
    "select_pair_linked_remask_positions",
    "sample_with_pair_coherence",
]
