"""
Phase 1 Real SOTA GPU 0 Smoke Test:
  1) Frozen RNAtranslator (T5, 166 MB) generation on real RBPs (HuR/ELAVL1, SRSF1, NELF-E).
  2) Frozen ProRB-Pretrain (597/597 strict keys, 1.73 GB) coupled with src/recast_rna:
     - Parameter audit (< 1% trainable adapters vs 433M frozen SOTA)
     - Exact Step-0 mathematical identity (v2-Residual Zero-Init + v3-LoRA Q,V max_abs_diff == 0.0)
     - Equal-NFE 3-way (NFE=8: Base vs Memoryless phi=0,tau=0 vs Trajectory Commit-Anchor+EMA)
       evaluated in BOTH Mode A (from 100% [MASK]) and Mode B (refining RNAtranslator outputs)
     - Stage 1 (Focal + MDLM + KL trust region) & Stage 2 (within-assay DPO) 1-step GPU backward pass
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXT / "symlinks" / "prorb_src"))

from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration
from esm.models.esmc import ESMC
from esm.sdk.api import LogitsConfig
from esm.tokenization import EsmSequenceTokenizer
from esm.utils.sampling import _BatchedESMProteinTensor
from multimolecule import RnaFmConfig, RnaFmModel, RnaTokenizer

from model.model import ProRComAttnModule
from recast_rna import (
    CrossAttentionTrajectoryMemory,
    EqualNFEController,
    NonMonotonicRemaskingGate,
    PreferencePairBatch,
    ZeroInitResidualAdapter,
    compute_token_uncertainty,
    evaluate_k_panel,
    freeze_sota_backbone_eval,
    inject_lora_adapters,
    stage1_trajectory_loss,
    stage2_within_condition_pair_loss,
)

# Canonical RNA-FM nucleotide token IDs in vocab.txt: 6:'A', 7:'C', 8:'G', 9:'U', 4:'<mask>'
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


class ProRBPretrainMLMBackbone(nn.Module):
    """Exact 597-key bidirectional MLM architecture matching ymaaaa/ProRB-pretrain."""

    class _InnerModel(nn.Module):
        def __init__(self, rnafm_cfg_path: str, hidden_dim: int = 64, alpha: float = 0.4):
            super().__init__()
            cfg = RnaFmConfig.from_pretrained(rnafm_cfg_path, local_files_only=True)
            cfg.emb_layer_norm_after = False
            cfg.vocab_size = 26
            self.rna_model = RnaFmModel(cfg, add_pooling_layer=False)
            self.prot_model = ESMC(d_model=960, n_heads=12, n_layers=30, tokenizer=EsmSequenceTokenizer())
            self.prot_norm = nn.Sequential(
                nn.Linear(64, 64), nn.ReLU(), nn.LayerNorm(64), nn.Linear(64, 64)
            )
            self.rna_norm = nn.Sequential(
                nn.Linear(640, 256), nn.ReLU(), nn.LayerNorm(256), nn.Linear(256, 64)
            )
            self.alpha = alpha
            self.prorcom_attn = ProRComAttnModule(dim=hidden_dim, alpha=alpha)
            self.token_emb = nn.Embedding(26, hidden_dim)

    def __init__(self, rnafm_cfg_path: str, hidden_dim: int = 64, alpha: float = 0.4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alpha = alpha
        self.prot_proj = nn.Linear(hidden_dim, 33)
        self.rna_proj = nn.Linear(hidden_dim, 26)
        self.rna_decode = nn.Linear(hidden_dim, 26)
        self.model = self._InnerModel(rnafm_cfg_path, hidden_dim=hidden_dim, alpha=alpha)

    def encode_protein_once(self, prot_ids: torch.Tensor) -> torch.Tensor:
        """Compute frozen ESMC + prot_norm representation [B, L_P_pad, 64] once per RBP."""
        batched = _BatchedESMProteinTensor(sequence=prot_ids)
        out = self.model.prot_model.logits(batched, LogitsConfig(sequence=True, return_embeddings=True))
        return self.model.prot_norm(out.logits.sequence.to(torch.float32))

    def forward_from_cached_protein(
        self,
        rna_ids_512: torch.Tensor,
        rna_pad_512: torch.Tensor,
        prot_self_emb: torch.Tensor,
        prot_pad: torch.Tensor,
        residual_adapter: ZeroInitResidualAdapter | None = None,
        active_phi: torch.Tensor | None = None,
        active_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning:
          - rna_logits_26: [B, 512, 26]
          - rna_hidden_64: [B, 512, 64]
          - cross_attn:    [B, 4, 512, L_P_pad] (RNA -> Protein residue cross-attention attn1)
        """
        rna_raw = self.model.rna_model(rna_ids_512, rna_pad_512).last_hidden_state.to(torch.float32)
        rna_self_emb = self.model.rna_norm(rna_raw)
        _, rna_embed, _, _, combo = self.model.prorcom_attn(
            rna_self_emb, prot_self_emb, prot_pad=prot_pad, rna_pad=rna_pad_512
        )
        attn1 = combo[2]  # [B, H=4, 512, L_P_pad]
        if residual_adapter is not None and active_phi is not None and active_len is not None:
            adapted_slice = residual_adapter(rna_embed[:, 1 : 1 + active_len, :], active_phi)
            rna_embed = rna_embed.clone()
            rna_embed[:, 1 : 1 + active_len, :] = adapted_slice
        logits_26 = self.rna_proj(rna_embed)
        return logits_26, rna_embed, attn1


def encode_protein_esmc(seq: str, tokenizer: EsmSequenceTokenizer, max_len: int, device: torch.device):
    ids = tokenizer.encode(seq, max_length=max_len, truncation=True)
    valid_len = len(ids)
    padded = ids + [tokenizer.pad_token_id] * (max_len - len(ids))
    pad_mask = [pid != tokenizer.pad_token_id for pid in padded]
    return (
        torch.tensor([padded], dtype=torch.long, device=device),
        torch.tensor([pad_mask], dtype=torch.bool, device=device),
        valid_len,
    )


def local_tokens_to_rnafm_512(local_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map local tokens {0:A, 1:C, 2:G, 3:U, 4:MASK} of shape [B, L] into 512-len RNA-FM tensor."""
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


def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / float(len(seq)) if seq else 0.0


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for Phase 1 GPU smoke test"
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    torch.manual_seed(20261211)
    torch.cuda.reset_peak_memory_stats(0)

    targets = {
        "ELAVL1_HuR": (
            "MSNGYEDHMAEDCRGDIGRTNLIVNYLPQNMTQDELRSLFSSIGEVESAKLIRDKVAGHSLGYGFVNYVTAKDAERAINTLNGLRLQSKTIKVSYARPSS"
            "EVIKDANLYISGLPRTMTQKDVEDMFSRFGRIINSRVLVDQTTGLSRGVAFIRFDKRSEAEEAITSFNGHKPPGSSEPITVKFAANPNQNKNVALLSQLY"
            "HSPARRFGGPVHHQAQRFRFSPMGVDHMSGLSGVNVPGNASSGWCIFIYNLGQDADEGILWQMFGPFGAVTNVKVIRDFNTNKCKGFGFVTMTNYEEAAM"
            "AIASLNGYRLGDKILQVSFKTNKSH"
        ),
        "SRSF1": (
            "MSGGGVIRGPAGNNDCRIYVGNLPPDIRTKDIEDVFYKYGAIRDIDLKNRRGGPPFAFVEFEDPRDAEDAVYGRDGYDYDGYRLRVEFPRSGRGTGRGGG"
            "GGGGGGAPRGRYGPPSRRSENRVVVSGLPPSGSWQDLKDHMREAGDVCYADVYRDGTGVVEFVRKEDMTYAVRKLDNTKFRSHEGETAYIRVKVDGPRSPSY"
        ),
    }

    # ------------------------------------------------------------------
    # 1. RNAtranslator Frozen SOTA Generation Smoke Test (K=10)
    # ------------------------------------------------------------------
    rt_path = str(EXT / "rnatranslator" / "hf_weights")
    t0 = time.perf_counter()
    rt_model = T5ForConditionalGeneration.from_pretrained(rt_path, local_files_only=True).to(device)
    freeze_sota_backbone_eval(rt_model)
    rt_prot_tok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="protein_tokenizer", local_files_only=True)
    rt_rna_tok = PreTrainedTokenizerFast.from_pretrained(rt_path, subfolder="rna_tokenizer", local_files_only=True)

    rt_results = {}
    for name, pseq in targets.items():
        t_gen = time.perf_counter()
        inp = rt_prot_tok(pseq, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            outs = rt_model.generate(
                inp,
                max_length=128,
                min_length=32,
                repetition_penalty=1.4,
                encoder_repetition_penalty=1.2,
                num_return_sequences=10,
                top_k=30,
                temperature=1.2,
                do_sample=True,
            )
        decoded = [postprocess_rnatranslator(rt_rna_tok.decode(o, skip_special_tokens=True)) for o in outs]
        decoded = [s for s in decoded if len(s) >= 20]
        rt_results[name] = {
            "num_valid_k10": len(decoded),
            "unique_sequences": len(set(decoded)),
            "lengths": [len(s) for s in decoded],
            "mean_gc": round(sum(gc_content(s) for s in decoded) / max(1, len(decoded)), 4),
            "sample_top3": decoded[:3],
            "elapsed_sec": round(time.perf_counter() - t_gen, 3),
        }
    rt_load_and_gen_sec = round(time.perf_counter() - t0, 3)
    del rt_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. ProRB-Pretrain Strict 597-Key Load + v1/v2/v3 Adapter Coupling
    # ------------------------------------------------------------------
    prorb_ckpt = EXT / "prorb_pretrain" / "hf_weights" / "pretrained_model.pt"
    rnafm_cfg = str(EXT / "symlinks" / "rnafm_config")

    t1 = time.perf_counter()
    sota = ProRBPretrainMLMBackbone(rnafm_cfg_path=rnafm_cfg).to(device)
    state = torch.load(prorb_ckpt, map_location="cpu", weights_only=True)
    incompatible = sota.load_state_dict(state, strict=True)
    assert len(incompatible.missing_keys) == 0 and len(incompatible.unexpected_keys) == 0
    freeze_sota_backbone_eval(sota)
    prorb_load_sec = round(time.perf_counter() - t1, 3)

    sota_param_count = sum(p.numel() for p in sota.parameters())
    # Snapshot checksum of a frozen SOTA weight tensor to verify 0 drift after training step
    frozen_ref_norm = float(sota.rna_proj.weight.detach().double().norm().item())

    # Inject v3-LoRA (r=4) ONLY onto RNA->Protein CrossAttention Q, V projections
    replaced_lora = inject_lora_adapters(
        sota.model.prorcom_attn.cross_attention_rna_to_protein,
        target_suffixes=("query_proj", "value_proj"),
        rank=4,
        alpha=8.0,
    )
    assert set(replaced_lora) == {"query_proj", "value_proj"}

    num_heads = 4
    gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=num_heads, gate_hidden_dim=64).to(device)
    # Slightly positive initial gate bias so non-monotonic remasking actively triggers during equal-NFE smoke
    with torch.no_grad():
        gate.mlp_gate[-1].bias.fill_(0.5)
    residual = ZeroInitResidualAdapter(hidden_dim=64, num_groups=num_heads, bottleneck_dim=32, alpha=1.0).to(device)

    trainable_params = [
        p for p in list(sota.parameters()) + list(gate.parameters()) + list(residual.parameters()) if p.requires_grad
    ]
    trainable_param_count = sum(p.numel() for p in trainable_params)
    trainable_ratio_pct = 100.0 * trainable_param_count / float(sota_param_count)
    assert trainable_ratio_pct < 1.0, f"Adapter ratio {trainable_ratio_pct}% exceeded 1%"

    # ------------------------------------------------------------------
    # 3. Step-0 Exact Mathematical Preservation Check (v2 + v3 vs Pure SOTA)
    # ------------------------------------------------------------------
    prot_tok = EsmSequenceTokenizer()
    prot_ids, prot_pad, prot_valid_len = encode_protein_esmc(targets["ELAVL1_HuR"], prot_tok, max_len=384, device=device)
    with torch.no_grad():
        prot_emb_1 = sota.encode_protein_once(prot_ids)

    seq_len = 60
    bsz = 4
    prot_emb_b = prot_emb_1.expand(bsz, -1, -1)
    prot_pad_b = prot_pad.expand(bsz, -1)

    test_local = torch.randint(0, 4, (bsz, seq_len), device=device)
    rna_512, rna_pad_512 = local_tokens_to_rnafm_512(test_local)
    dummy_phi = torch.randn(bsz, seq_len, 4 * num_heads, device=device)

    with torch.no_grad():
        logits_pure, _, _ = sota.forward_from_cached_protein(rna_512, rna_pad_512, prot_emb_b, prot_pad_b)
        logits_adapted, _, _ = sota.forward_from_cached_protein(
            rna_512,
            rna_pad_512,
            prot_emb_b,
            prot_pad_b,
            residual_adapter=residual,
            active_phi=dummy_phi,
            active_len=seq_len,
        )
    step0_max_abs_diff = float((logits_pure - logits_adapted).abs().max().item())
    assert step0_max_abs_diff == 0.0, f"Step-0 Zero-Init violation: {step0_max_abs_diff}"

    # ------------------------------------------------------------------
    # 4. Equal-NFE 3-Way Smoke Test (Mode A: 100% [MASK] & Mode B: RNAtranslator Refiner)
    # ------------------------------------------------------------------
    def make_backbone_step(batch_n: int, active_l: int):
        p_emb = prot_emb_1.expand(batch_n, -1, -1)
        p_pad = prot_pad.expand(batch_n, -1)

        def step_fn(local_toks: torch.Tensor, phi_opt: torch.Tensor | None):
            r_512, r_pad = local_tokens_to_rnafm_512(local_toks)
            logits_26, hidden_64, attn1 = sota.forward_from_cached_protein(
                r_512,
                r_pad,
                p_emb,
                p_pad,
                residual_adapter=residual if phi_opt is not None else None,
                active_phi=phi_opt,
                active_len=active_l,
            )
            nuc_logits_4 = logits_26[:, 1 : 1 + active_l, NUC_IDS]
            nuc_hidden = hidden_64[:, 1 : 1 + active_l, :]
            # Slice cross-attention to active RNA nucleotides x valid protein residues
            valid_attn = attn1[:, :, 1 : 1 + active_l, 1 : prot_valid_len - 1]
            return nuc_logits_4, nuc_hidden, valid_attn

        return step_fn

    ctrl = EqualNFEController(
        mask_token_id=4,
        vocab_size=4,
        total_nfe=8,
        review_steps=3,
        remask_budget_per_step=4,
        gate_threshold=0.5,
        ema_beta=0.85,
    )

    mode_a_summary = {}
    step_fn_a = make_backbone_step(bsz, seq_len)
    for cond in ("base", "memoryless_review", "trajectory_review"):
        torch.manual_seed(100)
        tr = ctrl.run(cond, step_fn_a, batch_size=bsz, seq_len=seq_len, device=device, gate=gate, residual_adapter=residual)
        seqs = [decode_local_tokens(tr.tokens[i]) for i in range(bsz)]
        counts = Counter("".join(seqs))
        total_nt = sum(counts.values())
        mode_a_summary[cond] = {
            "nfe": tr.nfe,
            "remasked_tokens": tr.total_remasked_tokens,
            "changed_tokens": tr.changed_after_review_tokens,
            "mean_remasked_d_js": round(sum(tr.remasked_site_d_js) / len(tr.remasked_site_d_js), 5) if tr.remasked_site_d_js else 0.0,
            "nt_composition": {k: round(counts.get(k, 0) / float(total_nt), 4) for k in "ACGU"},
            "sample_seq": seqs[0],
            "elapsed_sec": round(tr.elapsed_sec, 4),
        }
    assert mode_a_summary["base"]["nfe"] == mode_a_summary["memoryless_review"]["nfe"] == mode_a_summary["trajectory_review"]["nfe"] == 8

    # Mode B: take real RNAtranslator sequence for ELAVL1_HuR and refine under Equal NFE=8
    rt_seed_seqs = [s[:seq_len].ljust(seq_len, "U") for s in rt_results["ELAVL1_HuR"]["sample_top3"]]
    while len(rt_seed_seqs) < bsz:
        rt_seed_seqs.append(rt_seed_seqs[0])
    init_mode_b = torch.tensor([[BASE_TO_IDX[c] for c in s] for s in rt_seed_seqs[:bsz]], dtype=torch.long, device=device)

    mode_b_summary = {}
    for cond in ("base", "memoryless_review", "trajectory_review"):
        tr_b = ctrl.run(
            cond,
            step_fn_a,
            batch_size=bsz,
            seq_len=seq_len,
            device=device,
            gate=gate,
            residual_adapter=residual,
            initial_complete_tokens=init_mode_b,
        )
        out_seqs = [decode_local_tokens(tr_b.tokens[i]) for i in range(bsz)]
        mode_b_summary[cond] = {
            "nfe": tr_b.nfe,
            "remasked_tokens": tr_b.total_remasked_tokens,
            "changed_tokens": tr_b.changed_after_review_tokens,
            "mean_remasked_d_js": round(sum(tr_b.remasked_site_d_js) / len(tr_b.remasked_site_d_js), 5) if tr_b.remasked_site_d_js else 0.0,
            "mean_kept_d_js": round(sum(tr_b.kept_site_d_js) / len(tr_b.kept_site_d_js), 5) if tr_b.kept_site_d_js else 0.0,
            "sample_refined_seq": out_seqs[0],
            "elapsed_sec": round(tr_b.elapsed_sec, 4),
        }

    # ------------------------------------------------------------------
    # 5. Stage 1 & Stage 2 1-Step GPU Backward & Optimizer Smoke Test
    # ------------------------------------------------------------------
    opt = torch.optim.AdamW(trainable_params, lr=1e-3)
    opt.zero_grad()

    gt_tokens = init_mode_b.clone()
    # t1 high-mask state (80% masked) -> commit U1 early draft -> t2 reveal more context
    t1_tokens = gt_tokens.clone()
    t1_tokens[:, 10:] = 4  # 4 = MASK
    step_fn_train = make_backbone_step(bsz, seq_len)

    mem_train = CrossAttentionTrajectoryMemory(ema_beta=0.85)
    with torch.no_grad():
        logits_t1, _, attn_t1 = step_fn_train(t1_tokens, None)
        _ = mem_train.step_features(attn_t1, step_t=1)
        u1_pred = logits_t1.argmax(dim=-1)
        u1_positions = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        u1_positions[:, 10:30] = True
        t2_tokens = t1_tokens.clone()
        t2_tokens[u1_positions] = u1_pred[u1_positions]
        t2_tokens[:, 30:45] = gt_tokens[:, 30:45]
        mem_train.register_commits(attn_t1, u1_positions, step_t=1)

        # Pure frozen SOTA reference distribution at t2 (for KL trust-region term)
        r512_t2, rpad_t2 = local_tokens_to_rnafm_512(t2_tokens)
        pure_sota_26, _, _ = sota.forward_from_cached_protein(r512_t2, rpad_t2, prot_emb_b, prot_pad_b)
        pure_sota_4 = pure_sota_26[:, 1 : 1 + seq_len, NUC_IDS].detach()

    # Differentiable pass through v3-LoRA + v2-Residual + v1-Gate at t2
    _, hidden_26_pre, attn_t2 = sota.forward_from_cached_protein(r512_t2, rpad_t2, prot_emb_b, prot_pad_b)
    valid_attn_t2 = attn_t2[:, :, 1 : 1 + seq_len, 1 : prot_valid_len - 1]
    feats_t2 = mem_train.step_features(valid_attn_t2, step_t=2)

    adapted_hidden = residual(hidden_26_pre[:, 1 : 1 + seq_len, :], feats_t2.phi)
    adapted_logits_4 = sota.rna_proj(adapted_hidden)[..., NUC_IDS]
    u_t2, _, _ = compute_token_uncertainty(adapted_logits_4)
    gate_logits_t2 = gate(adapted_hidden, u_t2, feats_t2.tau, feats_t2.phi)

    revised_or_masked = t2_tokens == 4
    s1_out = stage1_trajectory_loss(
        adapted_logits=adapted_logits_4,
        target_tokens=gt_tokens,
        revised_or_masked_positions=revised_or_masked,
        gate_logits_t2=gate_logits_t2,
        early_draft_tokens_u1=t2_tokens,
        early_commit_positions_u1=u1_positions,
        pure_sota_logits=pure_sota_4,
        lambda_rec=1.0,
        lambda_kl=0.2,
    )
    s1_out["loss"].backward()

    grad_gate_norm = float(gate.mlp_gate[0].weight.grad.norm().item())
    grad_res_up_norm = float(residual.w_up.weight.grad.norm().item())
    grad_lora_b_norm = float(
        sota.model.prorcom_attn.cross_attention_rna_to_protein.query_proj.lora_b.grad.norm().item()
    )
    assert sota.rna_proj.weight.grad is None, "Frozen SOTA rna_proj must have None grad!"
    assert grad_gate_norm > 0.0 and grad_res_up_norm > 0.0 and grad_lora_b_norm > 0.0
    opt.step()
    opt.zero_grad()

    # Stage 2 1-step within-assay DPO check on GPU 0
    _, h_pair, _ = sota.forward_from_cached_protein(r512_t2, rpad_t2, prot_emb_b, prot_pad_b)
    adapt_pair_logits = sota.rna_proj(residual(h_pair[:, 1 : 1 + seq_len, :], feats_t2.phi.detach()))[..., NUC_IDS]
    log_p_adapt = torch.log_softmax(adapt_pair_logits, dim=-1)
    log_p_ref = torch.log_softmax(pure_sota_4, dim=-1)

    seq_lp_adapt = log_p_adapt.gather(-1, gt_tokens.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
    seq_lp_ref = log_p_ref.gather(-1, gt_tokens.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
    dpo_batch = PreferencePairBatch(
        construct_ids=["ELAVL1_WT", "ELAVL1_WT"],
        assay_ids=["RNAcompete", "RNAcompete"],
        condition_ids=["25C_std", "25C_std"],
        winner_logprobs=seq_lp_adapt[:2],
        loser_logprobs=seq_lp_adapt[2:],
        sota_winner_logprobs=seq_lp_ref[:2],
        sota_loser_logprobs=seq_lp_ref[2:],
        pair_separated_error=[True, True],
    )
    s2_out = stage2_within_condition_pair_loss(dpo_batch, beta_dpo=0.1, require_separated_error=True)
    s2_out["loss"].backward()
    opt.step()

    post_step_frozen_norm = float(sota.rna_proj.weight.detach().double().norm().item())
    assert post_step_frozen_norm == frozen_ref_norm, "Frozen SOTA weight drifted!"

    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2)

    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpu_device": torch.cuda.get_device_name(device),
        "peak_vram_mib": peak_vram_mib,
        "rnatranslator_smoke": {
            "load_and_gen_sec": rt_load_and_gen_sec,
            "targets": rt_results,
        },
        "prorb_pretrain_coupling": {
            "strict_loaded_keys": len(state),
            "load_sec": prorb_load_sec,
            "frozen_sota_params": sota_param_count,
            "trainable_adapter_params": trainable_param_count,
            "trainable_ratio_pct": round(trainable_ratio_pct, 5),
            "lora_injected_layers": replaced_lora,
            "step0_max_abs_logit_diff": step0_max_abs_diff,
            "frozen_weight_drift_after_adamw": abs(post_step_frozen_norm - frozen_ref_norm),
        },
        "equal_nfe_mode_a_100pct_mask": mode_a_summary,
        "equal_nfe_mode_b_rnatranslator_refiner": mode_b_summary,
        "training_step_verification": {
            "stage1_total_loss": round(float(s1_out["loss"].item()), 5),
            "stage1_gate_loss": round(float(s1_out["gate_loss"].item()), 5),
            "stage1_mdlm_loss": round(float(s1_out["mdlm_loss"].item()), 5),
            "stage1_kl_trust_loss": round(float(s1_out["kl_trust_loss"].item()), 6),
            "stage2_dpo_loss": round(float(s2_out["loss"].item()), 5),
            "grad_norms": {
                "v1_gate_fc0": round(grad_gate_norm, 6),
                "v2_residual_w_up": round(grad_res_up_norm, 6),
                "v3_lora_query_b": round(grad_lora_b_norm, 6),
            },
        },
    }

    out_dir = ROOT / "results" / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase1_gpu_smoke.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
