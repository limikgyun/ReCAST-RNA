"""
Non-Monotonic Remasking Gate & Prior-Deficit-Gated Zero-Initialized Residual Adapters:
  - v1-GateOnly (`NonMonotonicRemaskingGate`): g_i^(t) = sigmoid(MLP([LN(h_i); u_i; tau_i; phi_i]))
  - v2-Residual (`ZeroInitResidualAdapter`):   h_tilde_i = h_i + alpha * W_up(act(W_down([LN(h_i); phi_i]))), W_up = 0
  - `TrustResidualAdapter`:
      Protein-conditioned FiLM & conflict-localized trust-region residual adapter:
      w_i(m_i, phi_i) = m_i * tanh(gamma_drift * (d_anchor_mean + d_ema_mean))
      h_tilde_i = h_i + alpha_max * w_i * tanh(W_up(SiLU(W_down([LN_h(h_i); LN_c(c_std_i); LN_p(p_std); s_phi * phi_i]))))
  - v3-LoRA (`LoRALinear`):                    low-rank (r in {4, 8}) adapters on cross-attention Q, V projections
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def freeze_sota_backbone_eval(backbone: nn.Module) -> nn.Module:
    """Section 3: 100% freeze SOTA parameters and lock eval() mode to eliminate dropout attention noise."""
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    return backbone


class NonMonotonicRemaskingGate(nn.Module):
    """Section 2.3: Feedback gate g_i^(t) = sigmoid(MLP_gate([LN(h_i^(t)); u_i^(t); tau_i^(t); phi_i^(t)]))."""

    def __init__(
        self,
        hidden_dim: int,
        num_groups: int = 1,
        uncertainty_dim: int = 3,
        gate_hidden_dim: int = 64,
        max_revisions_per_pos: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.phi_dim = 4 * num_groups
        self.max_revisions_per_pos = max_revisions_per_pos
        in_dim = hidden_dim + uncertainty_dim + 1 + self.phi_dim  # LN(h) + u(3) + tau(1) + phi(4G)
        self.mlp_gate = nn.Sequential(
            nn.Linear(in_dim, gate_hidden_dim),
            nn.SiLU(),
            nn.Linear(gate_hidden_dim, 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        u_features: torch.Tensor,
        tau: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        """Return raw gate logits [B, L_R] (apply torch.sigmoid for g_i^(t) in (0, 1))."""
        h_ln = self.hidden_norm(hidden_states)
        gate_in = torch.cat([h_ln, u_features, tau, phi], dim=-1)
        return self.mlp_gate(gate_in).squeeze(-1)

    def select_remask_positions(
        self,
        gate_logits: torch.Tensor,
        is_unmasked: torch.Tensor,
        revision_counts: torch.Tensor,
        budget_per_seq: int,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        probs = torch.sigmoid(gate_logits)
        eligible = is_unmasked & (revision_counts < self.max_revisions_per_pos) & (probs >= threshold)
        selected = torch.zeros_like(is_unmasked, dtype=torch.bool)
        if budget_per_seq <= 0:
            return selected

        scores = probs.masked_fill(~eligible, -1.0)
        k = min(budget_per_seq, gate_logits.shape[-1])
        top_vals, top_idx = torch.topk(scores, k=k, dim=-1)
        valid_top = top_vals >= threshold
        for b in range(gate_logits.shape[0]):
            idx_b = top_idx[b][valid_top[b]]
            if idx_b.numel() > 0:
                selected[b, idx_b] = True
        return selected


class ZeroInitResidualAdapter(nn.Module):
    """
    Legacy Phase-2 Section 3 v2-Residual exact equation (preserved for checkpoint compatibility):
      h_tilde_i^(t) = h_i^(t) + alpha * W_up(phi_act(W_down([LN(h_i^(t)); phi_i^(t)]))), W_up = 0
    """

    def __init__(
        self,
        hidden_dim: int,
        num_groups: int = 1,
        bottleneck_dim: int = 64,
        alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        phi_dim = 4 * num_groups
        self.w_down = nn.Linear(hidden_dim + phi_dim, bottleneck_dim)
        self.act = nn.SiLU()
        self.w_up = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.w_up.weight)

    def forward(self, hidden_states: torch.Tensor, phi: torch.Tensor, **_: object) -> torch.Tensor:
        h_ln = self.hidden_norm(hidden_states)
        z = torch.cat([h_ln, phi], dim=-1)
        return hidden_states + self.alpha * self.w_up(self.act(self.w_down(z)))


class TrustResidualAdapter(nn.Module):
    """
    Protein-Conditioned, Conflict-Localized Zero-Initialized Trust-Region Residual Adapter.

    Eliminates protein-blind nucleotide bias and cross-family interference in a single unified model:
      1) Strict conflict-site & drift localization:
           w_i(m_i, phi_i) = 1[i in M_rev] * tanh(gamma_drift * (d_anchor_mean_i + d_ema_mean_i))
         -> Exact 0 perturbation on kept tokens (m_i = 0) and zero-drift / memoryless states (phi_i = 0).
      2) Standardized cross-attended interface-residue conditioning:
           Standardizes residue-resolved cross-attended protein context c_i = a_bar_i P and global RBP mean p_bar
           using Seen-RBP training statistics (prot_mean, prot_std) before LayerNorm, removing the common
           uncentered ESMC background offset so PUF vs RRM vs RS/RD/KH domains occupy distinct directions.
      3) Bounded L_inf trust radius:
           h_tilde_i = h_i + alpha_max * w_i * tanh(W_up(SiLU(W_down(z_i)))), with W_up initialized to 0.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_groups: int = 4,
        bottleneck_dim: int = 48,
        alpha_max: float = 0.55,
        init_gamma_drift: float = 150.0,
        use_film: bool = False,
        esmc_dim: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_groups = num_groups
        self.bottleneck_dim = bottleneck_dim
        self.alpha_max = alpha_max
        self.use_film = use_film
        self.esmc_dim = esmc_dim
        phi_dim = 4 * num_groups

        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.ctx_norm = nn.LayerNorm(hidden_dim)
        self.prot_norm = nn.LayerNorm(hidden_dim)

        self.register_buffer("prot_mean", torch.zeros(hidden_dim))
        self.register_buffer("prot_std", torch.ones(hidden_dim))
        if esmc_dim > 0:
            self.esmc_norm = nn.LayerNorm(esmc_dim)
            self.register_buffer("esmc_mean", torch.zeros(esmc_dim))
            self.register_buffer("esmc_std", torch.ones(esmc_dim))
        scale_unit = torch.tensor([100.0, 100.0, 20.0, 0.125], dtype=torch.float32).repeat(num_groups)
        self.register_buffer("phi_scale", scale_unit)

        raw_g = math.log(math.expm1(init_gamma_drift)) if init_gamma_drift < 30.0 else init_gamma_drift
        self.raw_gamma = nn.Parameter(torch.tensor(float(raw_g), dtype=torch.float32))

        if use_film:
            # Multiplicative protein-conditioned FiLM modulation with optional 30-layer ESMC sequence summary
            self.w_down = nn.Linear(hidden_dim + phi_dim, bottleneck_dim)
            pocket_in_dim = 2 * hidden_dim + esmc_dim
            film_hid = 96 if esmc_dim > 0 else hidden_dim
            self.film_net = nn.Sequential(
                nn.Linear(pocket_in_dim, film_hid),
                nn.SiLU(),
                nn.Linear(film_hid, 2 * bottleneck_dim),
            )
        else:
            in_dim = 3 * hidden_dim + phi_dim
            self.w_down = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.SiLU()
        self.w_up = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.w_up.weight)

    @torch.no_grad()
    def set_protein_standardization(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        esmc_mean: Optional[torch.Tensor] = None,
        esmc_std: Optional[torch.Tensor] = None,
    ) -> None:
        """Store feature standardization stats fitted STRICTLY on training Seen RBP protein embeddings."""
        self.prot_mean.copy_(mean.detach().to(self.prot_mean.device, dtype=self.prot_mean.dtype))
        self.prot_std.copy_(std.detach().clamp_min(1e-4).to(self.prot_std.device, dtype=self.prot_std.dtype))
        if self.esmc_dim > 0 and esmc_mean is not None and esmc_std is not None:
            self.esmc_mean.copy_(esmc_mean.detach().to(self.esmc_mean.device, dtype=self.esmc_mean.dtype))
            self.esmc_std.copy_(esmc_std.detach().clamp_min(1e-4).to(self.esmc_std.device, dtype=self.esmc_std.dtype))

    def drift_envelope(
        self,
        phi: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = phi.shape[1]
        len_scale = float(seq_len) / 34.0
        d_anc = phi[..., 0::4].mean(dim=-1)
        d_ema = phi[..., 1::4].mean(dim=-1)
        d_drift = ((d_anc + d_ema) * len_scale).clamp_min(0.0)
        gamma = F.softplus(self.raw_gamma).clamp(20.0, 400.0)
        w = torch.tanh(gamma * d_drift)
        if active_mask is not None:
            w = w * active_mask.to(phi.dtype)
        return w

    def forward(
        self,
        hidden_states: torch.Tensor,
        phi: torch.Tensor,
        prot_ctx: Optional[torch.Tensor] = None,
        prot_summary: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        esmc_summary: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = hidden_states.shape
        w = self.drift_envelope(phi, active_mask=active_mask)

        if prot_ctx is None:
            c_ln = torch.zeros_like(hidden_states)
        else:
            c_white = (prot_ctx - self.prot_mean) / self.prot_std
            c_ln = self.ctx_norm(c_white)

        if prot_summary is None:
            p_ln = torch.zeros_like(hidden_states)
        else:
            if prot_summary.dim() == 2:
                prot_summary = prot_summary.unsqueeze(1)
            p_exp = prot_summary.expand(bsz, seq_len, dim)
            p_white = (p_exp - self.prot_mean) / self.prot_std
            p_ln = self.prot_norm(p_white)

        h_ln = self.hidden_norm(hidden_states)
        phi_scaled = phi * self.phi_scale.to(phi.dtype)
        if self.use_film:
            u = self.w_down(torch.cat([h_ln, phi_scaled], dim=-1))
            if self.esmc_dim > 0:
                if esmc_summary is None:
                    e_ln = torch.zeros((bsz, seq_len, self.esmc_dim), dtype=hidden_states.dtype, device=hidden_states.device)
                else:
                    if esmc_summary.dim() == 2:
                        esmc_summary = esmc_summary.unsqueeze(1)
                    e_exp = esmc_summary.expand(bsz, seq_len, self.esmc_dim)
                    e_ln = self.esmc_norm((e_exp - self.esmc_mean) / self.esmc_std)
                pocket_in = torch.cat([c_ln, p_ln, e_ln], dim=-1)
            else:
                pocket_in = torch.cat([c_ln, p_ln], dim=-1)
            gb = self.film_net(pocket_in)
            gamma_p, beta_p = gb.chunk(2, dim=-1)
            m = self.act((1.0 + torch.tanh(gamma_p)) * u + beta_p)
            delta = torch.tanh(self.w_up(m))
        else:
            z = torch.cat([h_ln, c_ln, p_ln, phi_scaled], dim=-1)
            delta = torch.tanh(self.w_up(self.act(self.w_down(z))))
        return hidden_states + self.alpha_max * w.unsqueeze(-1) * delta


class LoRALinear(nn.Module):
    """Section 3 v3-LoRA: ultra-low-rank (r in {4, 8}) adapter for cross-attention Q, V matrices."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be > 0")
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_a = nn.Parameter(
            torch.empty(
                (rank, base_linear.in_features),
                dtype=base_linear.weight.dtype,
                device=base_linear.weight.device,
            )
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                (base_linear.out_features, rank),
                dtype=base_linear.weight.dtype,
                device=base_linear.weight.device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_linear(x) + self.scaling * ((x @ self.lora_a.t()) @ self.lora_b.t())


def inject_lora_adapters(
    module: nn.Module,
    target_suffixes: Sequence[str] = ("q_proj", "v_proj"),
    rank: int = 4,
    alpha: float = 8.0,
) -> List[str]:
    """Freeze SOTA backbone in eval mode and inject LoRA onto cross-attention Q, V projections."""
    freeze_sota_backbone_eval(module)
    replaced: List[str] = []
    targets: List[Tuple[nn.Module, str, nn.Linear, str]] = []
    for full_name, child in module.named_modules():
        if isinstance(child, nn.Linear) and any(full_name.endswith(sfx) for sfx in target_suffixes):
            if "." in full_name:
                parent_path, attr = full_name.rsplit(".", 1)
                parent = module.get_submodule(parent_path)
            else:
                parent, attr = module, full_name
            targets.append((parent, attr, child, full_name))

    for parent, attr, linear, full_name in targets:
        setattr(parent, attr, LoRALinear(linear, rank=rank, alpha=alpha))
        replaced.append(full_name)
    return replaced
