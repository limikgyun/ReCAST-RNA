"""
Step 3A (ReCAST-RNA Track A+):
  1) Live ViennaRNA 2.8.0 base-pair probability (BPP) fusion into intramolecular A_{R->R}
     (grounded by Step 2C RMDB DMS/SHAPE validation: AUROC 0.4735 -> 0.7075).
  2) TopContactPocketEncoder (preserves unpooled pocket-residue sensitivity for point mutants/paralogs).
  3) AssayInvariantDGModule (conditional GRL platform-invariance + cross-assay cosine alignment +
     Pfam-clan preservation) & GroupDROTracker (exponentiated-gradient minority-clan balancing).
  4) RoleMoEResidualAdapter (1 Shared E_0 + M=6 Top-2 Sparse Role Experts, strictly Zero-Init,
     max_seen_prototypes=512 fixing legacy 128 cap, Nadaraya-Watson eta_hat & rho_struct scaling).
  5) DenseParamMatchedResidualAdapter (exact parameter-count-matched dense bottleneck control).
"""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .trajectory_memory import normalized_distribution

CLAN_GROUPS: Tuple[str, ...] = (
    "RRM",
    "KH",
    "PUF",
    "CCCH",
    "Structured_Kd_RBP",
    "Other_Known_RBP",
)
CLAN_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLAN_GROUPS)}

PLATFORM_NAMES: Tuple[str, ...] = (
    "RNAcompete_2013",
    "ENCODE_RBNS",
    "RNA-MaP_25C",
    "RNAffinityDB_Kd",
)
PLATFORM_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(PLATFORM_NAMES)}

_IDX_TO_BASE = ("A", "C", "G", "U", "N")


def clan_to_idx(clan: str) -> int:
    return CLAN_TO_IDX.get(clan, CLAN_TO_IDX["Other_Known_RBP"])


def platform_to_idx(platform: str) -> int:
    return PLATFORM_TO_IDX.get(platform, 0)


# =============================================================================
# 1. ViennaRNA 2.8.0 BPP Extractor & Intramolecular Attention Fusion (0 neural NFE)
# =============================================================================
class ViennaBPPCache:
    """Bounded LRU cache mapping RNA strings (A/C/G/U/N) to symmetric BPP matrices [L, L]."""

    def __init__(self, max_size: int = 8192, temperature_c: float = 25.0) -> None:
        self.max_size = int(max_size)
        self.temperature_c = float(temperature_c)
        self._store: OrderedDict[str, np.ndarray] = OrderedDict()
        self._rna_mod = None
        self.hits = 0
        self.misses = 0

    def _get_rna_mod(self):
        if self._rna_mod is None:
            import RNA  # type: ignore

            self._rna_mod = RNA
        return self._rna_mod

    def get_bpp(self, seq: str) -> np.ndarray:
        hit = self._store.get(seq)
        if hit is not None:
            self._store.move_to_end(seq)
            self.hits += 1
            return hit
        self.misses += 1
        RNA = self._get_rna_mod()
        L = len(seq)
        md = RNA.md()
        md.temperature = self.temperature_c
        md.uniq_ML = 1
        fc = RNA.fold_compound(seq, md)
        fc.pf()
        raw = np.asarray(fc.bpp(), dtype=np.float32)
        sub = raw[1 : L + 1, 1 : L + 1]
        sym = np.clip(sub + sub.T, 0.0, 1.0)
        np.fill_diagonal(sym, 0.0)
        self._store[seq] = sym
        if len(self._store) > self.max_size:
            self._store.popitem(last=False)
        return sym


_GLOBAL_BPP_CACHE: Optional[ViennaBPPCache] = None


def get_global_bpp_cache(max_size: int = 8192, temperature_c: float = 25.0) -> ViennaBPPCache:
    global _GLOBAL_BPP_CACHE
    if _GLOBAL_BPP_CACHE is None:
        _GLOBAL_BPP_CACHE = ViennaBPPCache(max_size=max_size, temperature_c=temperature_c)
    return _GLOBAL_BPP_CACHE


def compute_vienna_bpp_batch(
    tokens: torch.Tensor,
    mask_token_id: int = 4,
    cache: Optional[ViennaBPPCache] = None,
    min_hairpin_sep: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute symmetric ViennaRNA 2.8.0 base-pair probability matrices [B, L, L]
    and marginal non-local paired probabilities [B, L] in [0, 1] at T=25.0 C.
    """
    c_obj = cache if cache is not None else get_global_bpp_cache()
    toks_np = tokens.detach().cpu().numpy()
    bsz, seq_len = toks_np.shape
    out = np.zeros((bsz, seq_len, seq_len), dtype=np.float32)
    for b in range(bsz):
        seq = "".join(_IDX_TO_BASE[int(t)] if 0 <= int(t) < mask_token_id else "N" for t in toks_np[b])
        out[b] = c_obj.get_bpp(seq)
    bpp_t = torch.from_numpy(out).to(device=tokens.device, dtype=torch.float32)
    idx = torch.arange(seq_len, device=tokens.device)
    nl_mask = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() >= min_hairpin_sep).to(torch.float32).unsqueeze(0)
    bpp_paired = (bpp_t * nl_mask).sum(dim=-1).clamp(0.0, 1.0)
    return bpp_t, bpp_paired


def fuse_intramolecular_attention_with_bpp(
    prorb_rr: torch.Tensor,
    rnafm_upper: torch.Tensor,
    vienna_bpp: torch.Tensor,
    w_prorb: float = 0.20,
    w_rnafm: float = 0.40,
    w_bpp: float = 0.40,
) -> torch.Tensor:
    """
    Fuse complex-stage ProRB A_{R->R}, upper-4-layer RNA-FM self-attention, and live ViennaRNA BPP:
        A_{R->R}^{fused} = normalize(0.20 * p_prorb + 0.40 * p_rnafm + 0.40 * r * p_bpp)
    where r = clamp(sum_j BPP_{ij}, 0, 1) prevents normalizing zero-pair noise on unpaired loop sites.
    Returns [B, 4, L, L] float32.
    """
    p_cpx = normalized_distribution(prorb_rr.to(torch.float32))
    p_fm = normalized_distribution(rnafm_upper.to(torch.float32))
    if p_cpx.dim() == 3:
        p_cpx = p_cpx.unsqueeze(1)
    if p_fm.dim() == 3:
        p_fm = p_fm.unsqueeze(1)
    if p_cpx.shape[1] == 1 and p_fm.shape[1] > 1:
        p_cpx = p_cpx.expand(-1, p_fm.shape[1], -1, -1)
    elif p_fm.shape[1] == 1 and p_cpx.shape[1] > 1:
        p_fm = p_fm.expand(-1, p_cpx.shape[1], -1, -1)
    if p_cpx.shape[1] != p_fm.shape[1]:
        p_cpx = p_cpx.mean(dim=1, keepdim=True).expand_as(p_fm)

    bpp_f = vienna_bpp.to(device=p_fm.device, dtype=torch.float32).clamp(0.0, 1.0)
    bpp_sum = bpp_f.sum(dim=-1, keepdim=True)  # [B, L, 1]
    pair_gate = bpp_sum.clamp(0.0, 1.0).unsqueeze(1)  # [B, 1, L, 1]
    p_bpp_cond = torch.where(
        bpp_sum > 1e-6,
        bpp_f / bpp_sum.clamp_min(1e-6),
        torch.zeros_like(bpp_f),
    ).unsqueeze(1)  # [B, 1, L, L]

    num = w_prorb * p_cpx + w_rnafm * p_fm + (w_bpp * pair_gate) * p_bpp_cond
    denom = (w_prorb + w_rnafm + w_bpp * pair_gate).clamp_min(1e-6)
    return normalized_distribution(num / denom)


# =============================================================================
# 2. Top-Contact Residue Pocket Encoder
# =============================================================================
def extract_top_contact_pocket_tokens(
    pemb_res: torch.Tensor,
    recip_pocket_dist: torch.Tensor,
    top_k: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gather the top-K highest-attention protein residues per RNA position i without global averaging.
      - pemb_res: [1 or B, L_P, D] (valid protein residues excluding BOS/EOS)
      - recip_pocket_dist: [B, L_R, L_P]
    Returns:
      - top_res: [B, L_R, K_eff, D]
      - top_w:   [B, L_R, K_eff] (normalized weights summing to 1)
    """
    bsz, l_r, l_p = recip_pocket_dist.shape
    k_eff = min(int(top_k), l_p)
    top_vals, top_idx = torch.topk(recip_pocket_dist.to(torch.float32), k=k_eff, dim=-1)  # [B, L_R, K]
    top_w = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    if pemb_res.shape[0] == 1 and bsz > 1:
        p_exp = pemb_res.expand(bsz, -1, -1)
    else:
        p_exp = pemb_res
    dim = p_exp.shape[-1]
    flat_idx = top_idx.reshape(bsz, l_r * k_eff).unsqueeze(-1).expand(-1, -1, dim)
    gathered = torch.gather(p_exp, dim=1, index=flat_idx).reshape(bsz, l_r, k_eff, dim)
    return gathered, top_w


class TopContactPocketEncoder(nn.Module):
    """
    Local-residue-sensitive pocket encoder combining:
      1) Top-K_p contact residue embeddings + residual difference (top_res - p_sum) via learned attention
      2) Standardized global ProRB protein summary p_std [64]
      3) Projected whitened unit-sphere ESMC-1920 embedding e_dir_proj [128]
    Produces site-level pocket vector z_dom [B, L_R, 128] and sequence-level z_dom_bar [B, 128].
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        esmc_dim: int = 1920,
        dom_dim: int = 128,
        top_k: int = 12,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.esmc_dim = esmc_dim
        self.dom_dim = dom_dim
        self.top_k = top_k

        self.register_buffer("prot_mean", torch.zeros(hidden_dim))
        self.register_buffer("prot_std", torch.ones(hidden_dim))
        self.register_buffer("esmc_mean", torch.zeros(max(1, esmc_dim)))
        self.register_buffer("esmc_std", torch.ones(max(1, esmc_dim)))

        self.res_norm = nn.LayerNorm(hidden_dim)
        self.res_attn_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.prot_norm = nn.LayerNorm(hidden_dim)
        self.esmc_proj = nn.Sequential(
            nn.LayerNorm(esmc_dim),
            nn.Linear(esmc_dim, dom_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(2 * hidden_dim + dom_dim, dom_dim),
            nn.LayerNorm(dom_dim),
            nn.SiLU(),
        )

    def set_protein_standardization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.prot_mean.copy_(mean.detach().to(self.prot_mean.dtype))
        self.prot_std.copy_(std.detach().to(self.prot_std.dtype).clamp_min(1e-3))

    def set_esmc_standardization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.esmc_mean.copy_(mean.detach().to(self.esmc_mean.dtype))
        self.esmc_std.copy_(std.detach().to(self.esmc_std.dtype).clamp_min(1e-3))

    def forward(
        self,
        prot_summary: torch.Tensor,
        esmc_summary: torch.Tensor,
        seq_len: int,
        prot_ctx: Optional[torch.Tensor] = None,
        top_res: Optional[torch.Tensor] = None,
        top_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = prot_summary.shape[0]
        p_sum_2d = prot_summary[:, 0, :] if prot_summary.dim() == 3 else prot_summary
        p_white = (p_sum_2d - self.prot_mean) / self.prot_std
        p_ln = self.prot_norm(p_white).unsqueeze(1).expand(bsz, seq_len, self.hidden_dim)

        if top_res is not None and top_weights is not None:
            # top_res: [B, L, K, D], top_weights: [B, L, K]
            tr_w = (top_res.to(self.prot_mean.dtype) - self.prot_mean) / self.prot_std
            tr_diff = tr_w - p_white.unsqueeze(1).unsqueeze(2)
            # Combine physical attention prior log(w) with learned mutation-sensitive residue contrast
            logits = torch.log(top_weights.to(tr_w.dtype).clamp_min(1e-6)) + self.res_attn_mlp(
                torch.cat([tr_w, tr_diff], dim=-1)
            ).squeeze(-1)
            alpha = torch.softmax(logits, dim=-1).unsqueeze(-1)  # [B, L, K, 1]
            c_local = (alpha * self.res_norm(tr_w + tr_diff)).sum(dim=2)  # [B, L, D]
        elif prot_ctx is not None:
            c_white = (prot_ctx - self.prot_mean) / self.prot_std
            c_local = self.res_norm(c_white)
        else:
            c_local = torch.zeros((bsz, seq_len, self.hidden_dim), dtype=p_ln.dtype, device=p_ln.device)
        c_ln = self.local_norm(c_local)

        e_2d = esmc_summary[:, 0, :] if esmc_summary.dim() == 3 else esmc_summary
        e_white = (e_2d.to(self.esmc_mean.dtype) - self.esmc_mean) / self.esmc_std
        e_dir = F.normalize(e_white, p=2, dim=-1) * math.sqrt(float(self.esmc_dim))
        e_proj = self.esmc_proj(e_dir).unsqueeze(1).expand(bsz, seq_len, self.dom_dim)

        z_dom = self.out_proj(torch.cat([c_ln, p_ln, e_proj], dim=-1))  # [B, L, dom_dim]
        z_dom_bar = z_dom.mean(dim=1)  # [B, dom_dim]
        return z_dom, z_dom_bar


# =============================================================================
# 3. Assay-Invariant Domain Generalization (GRL + Cross-Assay Align) & GroupDRO
# =============================================================================
class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 0.5) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


class AssayInvariantDGModule(nn.Module):
    """
    Maps pocket code z_dom -> assay-invariant, clan-preserving code z_tilde:
      1) Conditional 4-platform GRL discriminator D_plat([GRL(z_tilde_bar); one_hot(clan)])
      2) Cross-platform same-clan cosine alignment loss L_align
      3) Clan-preservation linear classifier C_clan(z_tilde_bar)
    """

    def __init__(
        self,
        dom_dim: int = 128,
        num_platforms: int = 4,
        num_clans: int = 6,
    ) -> None:
        super().__init__()
        self.dom_dim = dom_dim
        self.num_platforms = num_platforms
        self.num_clans = num_clans

        self.inv_mlp = nn.Sequential(
            nn.Linear(dom_dim, dom_dim),
            nn.SiLU(),
            nn.Linear(dom_dim, dom_dim),
        )
        nn.init.zeros_(self.inv_mlp[-1].weight)
        nn.init.zeros_(self.inv_mlp[-1].bias)
        self.inv_norm = nn.LayerNorm(dom_dim)

        self.plat_disc = nn.Sequential(
            nn.Linear(dom_dim + num_clans, 64),
            nn.SiLU(),
            nn.Linear(64, num_platforms),
        )
        self.clan_clf = nn.Linear(dom_dim, num_clans)

    def project(self, z_dom: torch.Tensor) -> torch.Tensor:
        return self.inv_norm(z_dom + self.inv_mlp(z_dom))

    def compute_dg_losses(
        self,
        z_bar: torch.Tensor,
        platform_ids: torch.Tensor,
        clan_ids: torch.Tensor,
        grl_lambda: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        clan_oh = F.one_hot(clan_ids.clamp(0, self.num_clans - 1), num_classes=self.num_clans).to(z_bar.dtype)
        z_rev = grad_reverse(z_bar, lambd=grl_lambda)
        plat_logits = self.plat_disc(torch.cat([z_rev, clan_oh], dim=-1))
        l_plat = F.cross_entropy(plat_logits, platform_ids.clamp(0, self.num_platforms - 1))

        clan_logits = self.clan_clf(z_bar)
        l_clan = F.cross_entropy(clan_logits, clan_ids.clamp(0, self.num_clans - 1))

        # Cross-platform same-clan cosine alignment
        z_u = F.normalize(z_bar, p=2, dim=-1)
        cos_mat = torch.matmul(z_u, z_u.transpose(0, 1))
        same_clan = clan_ids.unsqueeze(1) == clan_ids.unsqueeze(0)
        diff_plat = platform_ids.unsqueeze(1) != platform_ids.unsqueeze(0)
        pair_mask = same_clan & diff_plat
        if pair_mask.any():
            l_align = (1.0 - cos_mat[pair_mask]).mean()
        else:
            l_align = z_bar.new_tensor(0.0)

        return {
            "loss_plat_grl": l_plat,
            "loss_clan": l_clan,
            "loss_align": l_align,
        }


class GroupDROTracker:
    """Exponentiated-gradient GroupDRO over Pfam clans with minimum weight floor."""

    def __init__(self, num_groups: int = 6, eta_dro: float = 0.05, min_weight: float = 0.04) -> None:
        self.num_groups = int(num_groups)
        self.eta_dro = float(eta_dro)
        self.min_weight = float(min_weight)
        self.q = torch.full((self.num_groups,), 1.0 / float(self.num_groups), dtype=torch.float32)

    def to(self, device: torch.device) -> "GroupDROTracker":
        self.q = self.q.to(device)
        return self

    def update(self, group_losses: torch.Tensor, present_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            g_l = group_losses.detach().to(self.q.device, dtype=torch.float32).clamp(0.0, 20.0)
            pm = present_mask.to(self.q.device, dtype=torch.bool)
            if pm.any():
                log_q = torch.log(self.q.clamp_min(1e-8))
                log_q = torch.where(pm, log_q + self.eta_dro * g_l, log_q)
                raw_q = torch.softmax(log_q, dim=0)
                q_floor = raw_q.clamp_min(self.min_weight)
                self.q = q_floor / q_floor.sum()
        return self.q

    def sample_weights(self, group_ids: torch.Tensor) -> torch.Tensor:
        w = self.q[group_ids.clamp(0, self.num_groups - 1)]
        return w / w.mean().clamp_min(1e-6)


# =============================================================================
# 4. Shared Manifold Base + RoleMoEResidualAdapter & DenseParamMatched Control
# =============================================================================
class _ManifoldResidualBase(nn.Module):
    """Shared prototype deficit manifold (capacity 512), drift envelope, and encoder interface."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_groups: int = 6,
        alpha_max: float = 4.40,
        init_gamma_drift: float = 150.0,
        esmc_dim: int = 1920,
        dom_dim: int = 128,
        max_seen_prototypes: int = 512,
        top_k_pocket: int = 12,
        use_dg: bool = True,
        num_platforms: int = 4,
        num_clans: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_groups = num_groups
        self.phi_dim = 4 * num_groups
        self.alpha_max = float(alpha_max)
        self.esmc_dim = esmc_dim
        self.dom_dim = dom_dim
        self.max_seen_prototypes = int(max_seen_prototypes)
        self.tau_esmc_manifold = 24.0
        self.knn_esmc_manifold = 4
        self.use_dg = bool(use_dg)

        self.register_buffer("seen_proto_dirs", torch.zeros(self.max_seen_prototypes, max(1, esmc_dim)))
        self.register_buffer("seen_proto_etas", torch.ones(self.max_seen_prototypes))
        self.register_buffer("seen_proto_rhos", torch.zeros(self.max_seen_prototypes))
        self.register_buffer("seen_proto_count", torch.zeros(1, dtype=torch.long))
        self.register_buffer(
            "phi_scale",
            torch.tensor([100.0, 100.0, 20.0, 0.125] * num_groups, dtype=torch.float32),
        )
        init_raw = math.log(math.expm1(max(init_gamma_drift, 1.0)))
        self.raw_gamma = nn.Parameter(torch.tensor(float(init_raw)))

        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.pair_hidden_norm = nn.LayerNorm(hidden_dim)
        self.pocket_encoder = TopContactPocketEncoder(
            hidden_dim=hidden_dim,
            esmc_dim=esmc_dim,
            dom_dim=dom_dim,
            top_k=top_k_pocket,
        )
        self.dg_module: Optional[AssayInvariantDGModule] = (
            AssayInvariantDGModule(dom_dim=dom_dim, num_platforms=num_platforms, num_clans=num_clans)
            if self.use_dg
            else None
        )
        self.site_dim = 2 * hidden_dim + self.phi_dim
        self.last_z_dom_bar: Optional[torch.Tensor] = None

    def set_protein_standardization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.pocket_encoder.set_protein_standardization(mean, std)

    def set_esmc_standardization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.pocket_encoder.set_esmc_standardization(mean, std)

    def set_seen_deficit_manifold(
        self,
        seen_esmc_raw: torch.Tensor,
        seen_etas: torch.Tensor,
        seen_rhos: Optional[torch.Tensor] = None,
    ) -> None:
        n_total = int(seen_esmc_raw.shape[0])
        if n_total > self.max_seen_prototypes:
            raise ValueError(
                f"Prototype bank overflow: got {n_total} > max_seen_prototypes={self.max_seen_prototypes}"
            )
        e_w = (seen_esmc_raw.detach().to(self.pocket_encoder.esmc_mean.dtype) - self.pocket_encoder.esmc_mean) / self.pocket_encoder.esmc_std
        e_u = F.normalize(e_w, p=2, dim=-1)
        self.seen_proto_dirs.zero_()
        self.seen_proto_dirs[:n_total].copy_(e_u)
        self.seen_proto_etas.fill_(1.0)
        self.seen_proto_etas[:n_total].copy_(seen_etas.detach().to(self.seen_proto_etas.dtype).clamp(0.02, 1.0))
        self.seen_proto_rhos.zero_()
        if seen_rhos is not None:
            self.seen_proto_rhos[:n_total].copy_(seen_rhos.detach().to(self.seen_proto_rhos.dtype).clamp(0.02, 1.0))
        self.seen_proto_count.fill_(n_total)

    def query_intrinsic_structural_rho(
        self,
        esmc_summary: Optional[torch.Tensor],
        pair_coupling_opt: Optional[torch.Tensor] = None,
        bpp_paired_opt: Optional[torch.Tensor] = None,
    ) -> float:
        n_p = int(self.seen_proto_count.item())
        rho_e = 0.25
        if self.esmc_dim > 0 and esmc_summary is not None and n_p > 0:
            e_q = esmc_summary[:1, 0, :] if esmc_summary.dim() == 3 else esmc_summary[:1]
            e_w = (e_q.to(self.pocket_encoder.esmc_mean.dtype) - self.pocket_encoder.esmc_mean) / self.pocket_encoder.esmc_std
            e_u = F.normalize(e_w, p=2, dim=-1)
            sims = torch.matmul(e_u, self.seen_proto_dirs[:n_p].transpose(0, 1))
            k_eff = min(self.knn_esmc_manifold, n_p)
            top_sims, top_idx = torch.topk(sims, k=k_eff, dim=-1)
            weights = torch.softmax(12.0 * top_sims, dim=-1)
            rho_e = float((weights * self.seen_proto_rhos[:n_p][top_idx]).sum(dim=-1).mean().item())

        if bpp_paired_opt is not None:
            pf_q = float(bpp_paired_opt.to(torch.float32).mean().item())
            logit_rho = 4.20 * (pf_q - 0.42) + 3.00 * (rho_e - 0.35)
            return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_rho)))))
        if pair_coupling_opt is None:
            return float(1.0 / (1.0 + math.exp(-4.0 * (rho_e - 0.35))))
        l_r = pair_coupling_opt.shape[-1]
        helix = pair_coupling_opt.clone()
        if l_r >= 12:
            helix[:, 1:, :-1] = helix[:, 1:, :-1] + 0.5 * pair_coupling_opt[:, :-1, 1:]
            helix[:, :-1, 1:] = helix[:, :-1, 1:] + 0.5 * pair_coupling_opt[:, 1:, :-1]
        idx_r = torch.arange(l_r, device=helix.device)
        loop_sep_mask = (idx_r.unsqueeze(0) - idx_r.unsqueeze(1)).abs() >= 4
        helix = helix * loop_sep_mask.unsqueeze(0).to(helix.dtype)
        top_hk = float(l_r) * helix.max(dim=-1).values
        h_q90 = float(torch.quantile(top_hk.reshape(-1).to(torch.float32), 0.90).item())
        logit_rho = 3.20 * (h_q90 - 5.15) + 3.00 * (rho_e - 0.32)
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_rho)))))

    def query_intrinsic_deficit_eta(
        self,
        esmc_summary: Optional[torch.Tensor],
        bsz: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        n_p = int(self.seen_proto_count.item())
        if self.esmc_dim <= 0 or esmc_summary is None or n_p <= 0:
            return torch.ones((bsz, 1, 1), dtype=dtype, device=device)
        e_q = esmc_summary[:, 0, :] if esmc_summary.dim() == 3 else esmc_summary
        e_w = (e_q.to(self.pocket_encoder.esmc_mean.dtype) - self.pocket_encoder.esmc_mean) / self.pocket_encoder.esmc_std
        e_u = F.normalize(e_w, p=2, dim=-1)
        sims = torch.matmul(e_u, self.seen_proto_dirs[:n_p].transpose(0, 1))
        k_eff = min(self.knn_esmc_manifold, n_p)
        top_sims, top_idx = torch.topk(sims, k=k_eff, dim=-1)
        weights = torch.softmax(self.tau_esmc_manifold * top_sims, dim=-1)
        eta_hat = (weights * self.seen_proto_etas[:n_p][top_idx]).sum(dim=-1).view(bsz, 1, 1)
        return eta_hat.to(device=device, dtype=dtype)

    def drift_envelope(
        self,
        phi: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        pair_mismatch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = phi.shape[1]
        len_scale = float(seq_len) / 34.0
        d_anc = phi[..., 0::4].mean(dim=-1)
        d_ema = phi[..., 1::4].mean(dim=-1)
        mm_term = 0.015 * pair_mismatch if pair_mismatch is not None else 0.0
        d_drift = (((d_anc + d_ema) + mm_term) * len_scale).clamp_min(0.0)
        gamma = F.softplus(self.raw_gamma).clamp(20.0, 400.0)
        w = torch.tanh(gamma * d_drift)
        if active_mask is not None:
            w = w * active_mask.to(phi.dtype)
        return w

    def _encode_inputs(
        self,
        hidden_states: torch.Tensor,
        phi: torch.Tensor,
        prot_ctx: Optional[torch.Tensor],
        prot_summary: Optional[torch.Tensor],
        esmc_summary: Optional[torch.Tensor],
        nonlocal_contact_dist: Optional[torch.Tensor],
        pair_h_precomp: Optional[torch.Tensor],
        top_res: Optional[torch.Tensor],
        top_weights: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        h_ln = self.hidden_norm(hidden_states)
        if pair_h_precomp is not None:
            pair_h_ln = self.pair_hidden_norm(pair_h_precomp)
        elif nonlocal_contact_dist is not None:
            pair_h = torch.bmm(nonlocal_contact_dist.to(hidden_states.dtype), hidden_states)
            pair_h_ln = self.pair_hidden_norm(pair_h)
        else:
            pair_h_ln = torch.zeros_like(h_ln)

        phi_scaled = phi * self.phi_scale.to(phi.dtype)
        site_in = torch.cat([h_ln, pair_h_ln, phi_scaled], dim=-1)  # [B, L, site_dim]

        if prot_summary is None:
            p_sum = torch.zeros((bsz, self.hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device)
        else:
            p_sum = prot_summary
        if esmc_summary is None:
            e_sum = torch.zeros((bsz, self.esmc_dim), dtype=hidden_states.dtype, device=hidden_states.device)
        else:
            e_sum = esmc_summary

        z_dom, z_dom_bar = self.pocket_encoder(
            prot_summary=p_sum,
            esmc_summary=e_sum,
            seq_len=seq_len,
            prot_ctx=prot_ctx,
            top_res=top_res,
            top_weights=top_weights,
        )
        if self.dg_module is not None:
            z_tilde = self.dg_module.project(z_dom)
            z_bar = z_tilde.mean(dim=1)
        else:
            z_tilde = z_dom
            z_bar = z_dom_bar
        self.last_z_dom_bar = z_bar
        return site_in, z_tilde, z_bar


class _FiLMExpert(nn.Module):
    """Single zero-initialized FiLM bottleneck expert."""

    def __init__(self, site_dim: int, dom_dim: int, hidden_dim: int, bottleneck_dim: int) -> None:
        super().__init__()
        self.w_down = nn.Linear(site_dim, bottleneck_dim)
        self.film = nn.Linear(dom_dim, 2 * bottleneck_dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.act = nn.SiLU()
        self.w_up = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.w_up.weight)

    def forward(self, site_in: torch.Tensor, z_tilde: torch.Tensor) -> torch.Tensor:
        u = self.w_down(site_in)
        gamma_p, beta_p = self.film(z_tilde).chunk(2, dim=-1)
        m = self.act((1.0 + torch.tanh(gamma_p)) * u + beta_p)
        return self.w_up(m)


class RoleMoEResidualAdapter(_ManifoldResidualBase):
    """
    1 Always-On Shared Expert E_0 (d_sh=64) + M=6 Top-2 Sparse Role Experts {E_1..E_6} (d_ex=32 each),
    routed per RNA nucleotide position by [z_tilde_i (128); bpp_paired_i; pair_mismatch_i; s_int_i; d_js_i].
    Strictly zero-initialized (w_up == 0 on E_0 and all E_1..E_6).
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_groups: int = 6,
        shared_dim: int = 64,
        num_experts: int = 6,
        expert_dim: int = 32,
        top_k_experts: int = 2,
        alpha_max: float = 4.40,
        init_gamma_drift: float = 150.0,
        esmc_dim: int = 1920,
        dom_dim: int = 128,
        max_seen_prototypes: int = 512,
        top_k_pocket: int = 12,
        use_dg: bool = True,
        num_platforms: int = 4,
        num_clans: int = 6,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            num_groups=num_groups,
            alpha_max=alpha_max,
            init_gamma_drift=init_gamma_drift,
            esmc_dim=esmc_dim,
            dom_dim=dom_dim,
            max_seen_prototypes=max_seen_prototypes,
            top_k_pocket=top_k_pocket,
            use_dg=use_dg,
            num_platforms=num_platforms,
            num_clans=num_clans,
        )
        self.shared_dim = int(shared_dim)
        self.num_experts = int(num_experts)
        self.expert_dim = int(expert_dim)
        self.top_k_experts = int(top_k_experts)

        self.shared_expert = _FiLMExpert(self.site_dim, dom_dim, hidden_dim, shared_dim)
        self.experts = nn.ModuleList(
            [_FiLMExpert(self.site_dim, dom_dim, hidden_dim, expert_dim) for _ in range(self.num_experts)]
        )
        router_in = dom_dim + 4  # [z_tilde; bpp_paired; pair_mismatch; s_int; d_js]
        self.router = nn.Sequential(
            nn.Linear(router_in, 64),
            nn.SiLU(),
            nn.Linear(64, self.num_experts),
        )
        self.last_router_probs: Optional[torch.Tensor] = None
        self.last_bal_loss: Optional[torch.Tensor] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        phi: torch.Tensor,
        prot_ctx: Optional[torch.Tensor] = None,
        prot_summary: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        esmc_summary: Optional[torch.Tensor] = None,
        nonlocal_contact_dist: Optional[torch.Tensor] = None,
        pair_mismatch: Optional[torch.Tensor] = None,
        bpp_paired: Optional[torch.Tensor] = None,
        interface_saliency: Optional[torch.Tensor] = None,
        pair_h_precomp: Optional[torch.Tensor] = None,
        top_res: Optional[torch.Tensor] = None,
        top_weights: Optional[torch.Tensor] = None,
        constant_envelope: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if constant_envelope:
            w = torch.ones((bsz, seq_len), dtype=hidden_states.dtype, device=hidden_states.device)
            if active_mask is not None:
                w = w * active_mask.to(hidden_states.dtype)
        else:
            w = self.drift_envelope(phi, active_mask=active_mask, pair_mismatch=pair_mismatch)

        site_in, z_tilde, _ = self._encode_inputs(
            hidden_states=hidden_states,
            phi=phi,
            prot_ctx=prot_ctx,
            prot_summary=prot_summary,
            esmc_summary=esmc_summary,
            nonlocal_contact_dist=nonlocal_contact_dist,
            pair_h_precomp=pair_h_precomp,
            top_res=top_res,
            top_weights=top_weights,
        )

        # Router features [B, L, dom_dim + 4]
        zeros_1 = hidden_states.new_zeros((bsz, seq_len, 1))
        f_bpp = bpp_paired.unsqueeze(-1).to(hidden_states.dtype) if bpp_paired is not None else zeros_1
        f_mm = pair_mismatch.unsqueeze(-1).to(hidden_states.dtype) if pair_mismatch is not None else zeros_1
        f_sal = interface_saliency.unsqueeze(-1).to(hidden_states.dtype) if interface_saliency is not None else zeros_1
        f_djs = (phi[..., 0::4].mean(dim=-1, keepdim=True) * 100.0).clamp(0.0, 10.0).to(hidden_states.dtype)
        r_in = torch.cat([z_tilde, f_bpp, f_mm, f_sal, f_djs], dim=-1)
        r_logits = self.router(r_in)
        r_probs = torch.softmax(r_logits, dim=-1)  # [B, L, M]

        top_vals, top_idx = torch.topk(r_probs, k=self.top_k_experts, dim=-1)  # [B, L, K]
        top_gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Switch load-balance loss L_bal = M * sum_m f_m * P_bar_m
        hard_mask = torch.zeros_like(r_probs)
        hard_mask.scatter_(-1, top_idx, 1.0)
        f_m = hard_mask.mean(dim=(0, 1)) / float(self.top_k_experts)
        p_bar_m = r_probs.mean(dim=(0, 1))
        self.last_bal_loss = float(self.num_experts) * (f_m.detach() * p_bar_m).sum()
        self.last_router_probs = r_probs.detach()

        delta_shared = self.shared_expert(site_in, z_tilde)
        expert_outs = torch.stack([ex(site_in, z_tilde) for ex in self.experts], dim=2)  # [B, L, M, H]
        sparse_w = torch.zeros_like(r_probs).scatter_(-1, top_idx, top_gates)  # [B, L, M]
        delta_routed = (sparse_w.unsqueeze(-1) * expert_outs).sum(dim=2)  # [B, L, H]

        delta = torch.tanh(delta_shared + delta_routed)
        eta_hat = self.query_intrinsic_deficit_eta(
            esmc_summary, bsz=bsz, dtype=hidden_states.dtype, device=hidden_states.device
        )
        return hidden_states + (self.alpha_max * eta_hat) * w.unsqueeze(-1) * delta


class DenseParamMatchedResidualAdapter(_ManifoldResidualBase):
    """
    Single dense bottleneck control matched in trainable parameter count to RoleMoEResidualAdapter.
    Strictly zero-initialized (w_up == 0).
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_groups: int = 6,
        dense_dim: int = 256,
        alpha_max: float = 4.40,
        init_gamma_drift: float = 150.0,
        esmc_dim: int = 1920,
        dom_dim: int = 128,
        max_seen_prototypes: int = 512,
        top_k_pocket: int = 12,
        use_dg: bool = False,
        num_platforms: int = 4,
        num_clans: int = 6,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            num_groups=num_groups,
            alpha_max=alpha_max,
            init_gamma_drift=init_gamma_drift,
            esmc_dim=esmc_dim,
            dom_dim=dom_dim,
            max_seen_prototypes=max_seen_prototypes,
            top_k_pocket=top_k_pocket,
            use_dg=use_dg,
            num_platforms=num_platforms,
            num_clans=num_clans,
        )
        self.dense_dim = int(dense_dim)
        self.dense_expert = _FiLMExpert(self.site_dim, dom_dim, hidden_dim, self.dense_dim)
        self.last_router_probs: Optional[torch.Tensor] = None
        self.last_bal_loss: Optional[torch.Tensor] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        phi: torch.Tensor,
        prot_ctx: Optional[torch.Tensor] = None,
        prot_summary: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        esmc_summary: Optional[torch.Tensor] = None,
        nonlocal_contact_dist: Optional[torch.Tensor] = None,
        pair_mismatch: Optional[torch.Tensor] = None,
        bpp_paired: Optional[torch.Tensor] = None,
        interface_saliency: Optional[torch.Tensor] = None,
        pair_h_precomp: Optional[torch.Tensor] = None,
        top_res: Optional[torch.Tensor] = None,
        top_weights: Optional[torch.Tensor] = None,
        constant_envelope: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if constant_envelope:
            w = torch.ones((bsz, seq_len), dtype=hidden_states.dtype, device=hidden_states.device)
            if active_mask is not None:
                w = w * active_mask.to(hidden_states.dtype)
        else:
            w = self.drift_envelope(phi, active_mask=active_mask, pair_mismatch=pair_mismatch)

        site_in, z_tilde, _ = self._encode_inputs(
            hidden_states=hidden_states,
            phi=phi,
            prot_ctx=prot_ctx,
            prot_summary=prot_summary,
            esmc_summary=esmc_summary,
            nonlocal_contact_dist=nonlocal_contact_dist,
            pair_h_precomp=pair_h_precomp,
            top_res=top_res,
            top_weights=top_weights,
        )
        delta = torch.tanh(self.dense_expert(site_in, z_tilde))
        eta_hat = self.query_intrinsic_deficit_eta(
            esmc_summary, bsz=bsz, dtype=hidden_states.dtype, device=hidden_states.device
        )
        return hidden_states + (self.alpha_max * eta_hat) * w.unsqueeze(-1) * delta


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def choose_matched_dense_dim(
    target_moe_params: int,
    hidden_dim: int = 64,
    num_groups: int = 6,
    esmc_dim: int = 1920,
    dom_dim: int = 128,
    use_dg: bool = False,
) -> Tuple[int, int]:
    """Find dense_dim so DenseParamMatchedResidualAdapter matches target_moe_params within < 0.5%."""
    best_d = 256
    best_p = 0
    best_diff = 10**12
    for d in range(128, 640, 2):
        m = DenseParamMatchedResidualAdapter(
            hidden_dim=hidden_dim,
            num_groups=num_groups,
            dense_dim=d,
            esmc_dim=esmc_dim,
            dom_dim=dom_dim,
            use_dg=use_dg,
        )
        p = count_trainable_params(m)
        diff = abs(p - target_moe_params)
        if diff < best_diff:
            best_diff = diff
            best_d = d
            best_p = p
    return best_d, best_p
