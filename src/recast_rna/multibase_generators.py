"""
Unified Multi-Base RNA Draft Generator Suite for Track A+ (ReCAST-AFK).

Provides four paradigm-orthogonal draft generators under one deterministic interface
(excluding GenerRNA by design):
  - Base-1: RNAtranslator (Autoregressive Seq2Seq T5)
  - Base-2: ProRB-Pretrain Mode-A (Bidirectional Masked Diffusion, NFE=12 cosine unmasking)
  - Base-3: StructRFM + ViennaRNA 2.8.0 (Secondary-Structure-Conditioned RNA LM + Thermodynamic Inverse Folding)
  - Base-4: AptaTrans / Batched Apta-MCTS (Protein-RNA Interaction-Guided Bidirectional UCT MCTS)
Plus iso-budget heterogeneous pool assembly (`MultiBase-100`: 4 x 25 drafts, zero oracle peeking).
"""
from __future__ import annotations

import math
import pickle
import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone_loader import (
    BASE_TO_IDX,
    IDX_TO_BASE,
    NUC_IDS,
    build_prorb_backbone,
    decode_local_tokens,
    encode_protein_esmc,
    local_tokens_to_rnafm_512,
    postprocess_rnatranslator,
)
from .remasking_gate import freeze_sota_backbone_eval

DEFAULT_ROOT = Path(os.environ.get("RECAST_RNA_ROOT", os.environ.get("RECAST_RNA_HOME", str(Path(__file__).resolve().parents[2]))))
BASES_ORDER = ("Base-1", "Base-2", "Base-3", "Base-4")
BASE_TO_SRFM_ID = {"A": 5, "U": 6, "C": 7, "G": 8}
SRFM_NUC_IDS = [5, 7, 8, 6]  # Order matching {0:A, 1:C, 2:G, 3:U}
APTA_CHAR_MAP = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3, "N": 4}
APTA_ACTIONS = ("A_", "C_", "G_", "U_", "_A", "_C", "_G", "_U")


def resolve_structrfm_dir(root: Path) -> Path:
    cand1 = root / "external" / "structrfm-5fca714b"
    if (cand1 / "model.safetensors").exists():
        return cand1
    cand2 = Path(os.environ.get("STRUCTRFM_CACHE_DIR", str(root / "external" / "structrfm")))
    if (cand2 / "model.safetensors").exists():
        return cand2
    raise FileNotFoundError(f"StructRFM checkpoint not found at {cand1} or {cand2}")


def ensure_portable_prorb_symlinks(root: Path) -> None:
    sym_dir = root / "external" / "symlinks"
    sym_dir.mkdir(parents=True, exist_ok=True)
    for link_name, portable_name in (
        ("prorb_src", "prorb_src_portable"),
        ("rnafm_config", "rnafm_config_portable"),
    ):
        link_p = sym_dir / link_name
        port_p = root / "external" / portable_name
        if not link_p.exists() and port_p.exists():
            link_p.symlink_to(Path("..") / portable_name)


def normalize_rna_length(seq: str, target_len: int, min_keep: int = 12) -> Optional[str]:
    clean = "".join(ch for ch in seq.upper().replace("T", "U") if ch in "ACGU")
    if len(clean) < min_keep:
        return None
    if len(clean) >= target_len:
        return clean[:target_len]
    reps = (target_len - len(clean) + len(clean) - 1) // len(clean)
    return (clean + clean * reps)[:target_len]


def _edit_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == lb:
        # Fast Hamming fallback when lengths match
        return sum(1 for x, y in zip(a, b) if x != y)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


# ---------------------------------------------------------------------------
# Base-1: RNAtranslator (Autoregressive T5 Seq2Seq)
# ---------------------------------------------------------------------------
def _resolve_ext_dir(root: Path, external_dir: Optional[Path] = None) -> Path:
    return Path(external_dir) if external_dir is not None else (Path(root) / "external")


class Base1RNAtranslatorGenerator:
    base_id = "Base-1"

    def __init__(self, root: Path = DEFAULT_ROOT, device: torch.device = torch.device("cuda:0"), external_dir: Optional[Path] = None):
        from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

        self.device = device
        ext = _resolve_ext_dir(root, external_dir)
        rt_dir = str(ext / "rnatranslator" / "hf_weights")
        self.ptok = PreTrainedTokenizerFast.from_pretrained(rt_dir, subfolder="protein_tokenizer", local_files_only=True)
        self.rtok = PreTrainedTokenizerFast.from_pretrained(rt_dir, subfolder="rna_tokenizer", local_files_only=True)
        self.model = T5ForConditionalGeneration.from_pretrained(rt_dir, local_files_only=True).to(device)
        freeze_sota_backbone_eval(self.model)

    @torch.no_grad()
    def generate(self, aa_seq: str, target_len: int, n_candidates: int = 100, seed: int = 42) -> List[Dict[str, Any]]:
        inp = self.ptok(aa_seq.strip()[:1024], return_tensors="pt").input_ids.to(self.device)
        collected: List[Dict[str, Any]] = []
        seen: set[str] = set()
        fallback: List[Dict[str, Any]] = []
        min_len = max(12, target_len - 8)
        max_len = min(160, max(target_len + 28, min_len + 8))

        for it in range(5):
            if len(collected) >= n_candidates:
                break
            torch.manual_seed(seed + it * 37)
            need = max(32, min(120, n_candidates - len(collected) + 24))
            gen_out = self.model.generate(
                inp,
                max_length=max_len,
                min_length=min_len,
                repetition_penalty=1.35,
                encoder_repetition_penalty=1.2,
                num_return_sequences=need,
                top_k=30,
                temperature=1.15,
                do_sample=True,
                return_dict_in_generate=True,
                output_scores=True,
            )
            seqs = gen_out.sequences
            scores = self.model.compute_transition_scores(seqs, gen_out.scores, normalize_logits=True)
            for row_i in range(seqs.shape[0]):
                txt = self.rtok.decode(seqs[row_i], skip_special_tokens=True)
                norm_s = normalize_rna_length(postprocess_rnatranslator(txt), target_len, min_keep=10)
                if norm_s is None:
                    continue
                sc_row = scores[row_i]
                fin = torch.isfinite(sc_row)
                raw_lp = float(sc_row[fin].mean().item()) if fin.any() else -2.0
                rec = {
                    "rna_seq": norm_s,
                    "base_id": self.base_id,
                    "raw_score": round(raw_lp, 6),
                    "target_scaffold": "",
                }
                if norm_s not in seen:
                    seen.add(norm_s)
                    collected.append(rec)
                    if len(collected) == n_candidates:
                        break
                else:
                    fallback.append(rec)

        rng = np.random.default_rng(seed + 101)
        idx = 0
        while len(collected) < n_candidates:
            if idx < len(fallback):
                collected.append(fallback[idx])
                idx += 1
            elif collected:
                # Perturb 1-2 nt if extreme mode collapse prevents filling M
                base_rec = dict(collected[int(rng.integers(0, len(collected)))])
                chars = list(base_rec["rna_seq"])
                for _ in range(int(rng.integers(1, 3))):
                    pos = int(rng.integers(0, target_len))
                    chars[pos] = IDX_TO_BASE[int(rng.integers(0, 4))]
                base_rec["rna_seq"] = "".join(chars)
                collected.append(base_rec)
            else:
                seq = "".join(IDX_TO_BASE[int(x)] for x in rng.integers(0, 4, size=target_len))
                collected.append({"rna_seq": seq, "base_id": self.base_id, "raw_score": -3.0, "target_scaffold": ""})
        return collected[:n_candidates]


# ---------------------------------------------------------------------------
# Base-2: ProRB-Pretrain Mode-A (Bidirectional Masked Diffusion, NFE=12)
# ---------------------------------------------------------------------------
class Base2ProRBModeAGenerator:
    base_id = "Base-2"

    def __init__(self, root: Path = DEFAULT_ROOT, device: torch.device = torch.device("cuda:0"), external_dir: Optional[Path] = None, sota: Optional[Any] = None, prot_tok: Optional[Any] = None):
        self.device = device
        if sota is not None and prot_tok is not None:
            self.sota, self.prot_tok = sota, prot_tok
        else:
            ext = _resolve_ext_dir(root, external_dir)
            if external_dir is None:
                ensure_portable_prorb_symlinks(root)
            self.sota, self.prot_tok = build_prorb_backbone(ext, device)
        self._prot_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}

    @torch.no_grad()
    def encode_protein(self, aa_seq: str) -> Tuple[torch.Tensor, torch.Tensor, int]:
        key = aa_seq.strip()[:1020]
        if key not in self._prot_cache:
            max_len = max(384, min(1024, len(key) + 4))
            pids, ppad, p_vlen = encode_protein_esmc(key, self.prot_tok, max_len=max_len, device=self.device)
            pemb_1 = self.sota.encode_protein_once(pids)
            if len(self._prot_cache) > 80:
                self._prot_cache.clear()
            self._prot_cache[key] = (pemb_1, ppad, p_vlen)
        return self._prot_cache[key]

    @torch.no_grad()
    def _logits_only(
        self,
        local_toks: torch.Tensor,
        pemb_1: torch.Tensor,
        ppad_1: torch.Tensor,
        chunk_b: int = 25,
    ) -> torch.Tensor:
        bsz, l_n = local_toks.shape
        if bsz > chunk_b:
            outs = [self._logits_only(local_toks[s : s + chunk_b], pemb_1, ppad_1, chunk_b=chunk_b) for s in range(0, bsz, chunk_b)]
            return torch.cat(outs, dim=0)
        r512, rpad = local_tokens_to_rnafm_512(local_toks)
        out_fm = self.sota.model.rna_model(r512, rpad, output_attentions=False)
        rna_raw = out_fm.last_hidden_state.to(torch.float32)
        rna_self = self.sota.model.rna_norm(rna_raw)
        _, rna_emb, _, _, _ = self.sota.model.prorcom_attn(
            rna_self, pemb_1.expand(bsz, -1, -1), prot_pad=ppad_1.expand(bsz, -1), rna_pad=rpad
        )
        h_pure = rna_emb[:, 1 : 1 + l_n, :]
        return self.sota.rna_proj(h_pure)[..., NUC_IDS]

    @torch.no_grad()
    def generate(
        self,
        aa_seq: str,
        target_len: int,
        n_candidates: int = 100,
        seed: int = 42,
        nfe_steps: int = 12,
        temperature: float = 0.85,
        gumbel_conf_noise: float = 0.14,
    ) -> List[Dict[str, Any]]:
        torch.manual_seed(seed)
        pemb_1, ppad_1, _ = self.encode_protein(aa_seq)
        toks = torch.full((n_candidates, target_len), 4, dtype=torch.long, device=self.device)
        commit_lp = torch.zeros((n_candidates, target_len), dtype=torch.float32, device=self.device)

        for step in range(1, nfe_steps + 1):
            masked = toks == 4
            if not masked.any():
                break
            logits = self._logits_only(toks, pemb_1, ppad_1, chunk_b=25)
            log_probs = F.log_softmax(logits / temperature, dim=-1)
            probs = log_probs.exp()
            # Sample candidate bases independently at every masked site
            sampled = torch.multinomial(probs.view(-1, 4), num_samples=1).view(n_candidates, target_len)
            samp_lp = log_probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

            # Gumbel noise on unmasking priority ensures diverse trajectories across M=100
            u = torch.rand_like(samp_lp).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u)) * gumbel_conf_noise
            conf = samp_lp + gumbel
            conf = conf.masked_fill(~masked, -1e9)

            target_rem = 0 if step == nfe_steps else int(round(target_len * math.cos(0.5 * math.pi * step / nfe_steps)))
            cur_rem = masked.sum(dim=1)
            max_commit = int((cur_rem - target_rem).clamp_min(0).max().item())
            if max_commit <= 0:
                continue
            topk_idx = conf.topk(k=min(max_commit, target_len), dim=1).indices
            for bi in range(n_candidates):
                n_c = int(max(0, int(cur_rem[bi].item()) - target_rem))
                if n_c <= 0:
                    continue
                pos = topk_idx[bi, :n_c]
                toks[bi, pos] = sampled[bi, pos]
                commit_lp[bi, pos] = samp_lp[bi, pos]

        # Safety fill if any position remained masked
        rem = toks == 4
        if rem.any():
            toks[rem] = 0
        results: List[Dict[str, Any]] = []
        mean_lps = commit_lp.mean(dim=1).detach().cpu().tolist()
        for bi in range(n_candidates):
            results.append({
                "rna_seq": decode_local_tokens(toks[bi]),
                "base_id": self.base_id,
                "raw_score": round(float(mean_lps[bi]), 6),
                "target_scaffold": "",
            })
        return results


# ---------------------------------------------------------------------------
# Base-3: StructRFM + ViennaRNA 2.8.0 (Structure-Conditioned RNA LM + Inverse Folding)
# ---------------------------------------------------------------------------
class Base3StructRFMViennaGenerator:
    base_id = "Base-3"

    def __init__(self, root: Path = DEFAULT_ROOT, device: torch.device = torch.device("cuda:0"), external_dir: Optional[Path] = None):
        import RNA as ViennaRNA  # type: ignore
        from transformers import BertForMaskedLM, logging as hf_logging

        hf_logging.set_verbosity_error()
        ViennaRNA.cvar.temperature = 25.0
        self.vienna = ViennaRNA
        self.device = device
        ext = _resolve_ext_dir(root, external_dir)
        srfm_cands = [ext / "structrfm-5fca714b", ext / "structrfm"]
        srfm_hit = next((c for c in srfm_cands if c.exists()), None)
        srfm_dir = str(srfm_hit) if srfm_hit is not None else str(resolve_structrfm_dir(root))
        self.model = BertForMaskedLM.from_pretrained(srfm_dir, local_files_only=True).to(device)
        freeze_sota_backbone_eval(self.model)

    @staticmethod
    def _sample_scaffold(target_len: int, idx: int, rng: np.random.Generator) -> str:
        L = target_len
        if L < 16:
            stem = max(3, (L - 4) // 2)
            loop = max(3, L - 2 * stem)
            fl = L - 2 * stem - loop
            return "(" * stem + "." * loop + ")" * stem + "." * fl

        archetype = idx % 3
        if archetype == 0:
            # Apical stem-loop placed across 5', center, or 3'
            max_stem = min(9, (L - 5) // 2)
            stem = int(rng.integers(4, max(5, max_stem + 1)))
            max_loop = min(10, L - 2 * stem)
            loop = int(rng.integers(4, max(5, max_loop + 1)))
            rem = L - 2 * stem - loop
            pos_mode = (idx // 3) % 3
            if pos_mode == 0:
                fl5 = int(rng.integers(0, max(1, rem // 4 + 1)))
            elif pos_mode == 1:
                fl5 = rem // 2
            else:
                fl5 = max(0, rem - int(rng.integers(0, max(1, rem // 4 + 1))))
            fl3 = rem - fl5
            return "." * fl5 + "(" * stem + "." * loop + ")" * stem + "." * fl3

        if archetype == 1 and L >= 24:
            # Bulged / internal-loop stem-loop
            s1 = int(rng.integers(3, min(6, (L - 10) // 2) + 1))
            s2 = int(rng.integers(2, min(4, (L - 2 * s1 - 6) // 2) + 1))
            rem = L - 2 * (s1 + s2)
            loop = int(rng.integers(4, min(7, max(4, rem - 2)) + 1))
            iloop_tot = max(2, min(6, rem - loop))
            il5 = int(rng.integers(1, iloop_tot))
            il3 = iloop_tot - il5
            fl_tot = L - (2 * s1 + 2 * s2 + il5 + il3 + loop)
            fl5 = fl_tot // 2
            fl3 = fl_tot - fl5
            return "." * fl5 + "(" * s1 + "." * il5 + "(" * s2 + "." * loop + ")" * s2 + "." * il3 + ")" * s1 + "." * fl3

        if L >= 32:
            # Double stem-loop motif
            h1 = int(rng.integers(3, min(6, (L // 2 - 4) // 2) + 1))
            lp1 = int(rng.integers(4, 7))
            len1 = 2 * h1 + lp1
            h2 = int(rng.integers(3, min(6, (L - len1 - 5) // 2) + 1))
            lp2 = int(rng.integers(4, min(7, max(4, L - len1 - 2 * h2)) + 1))
            rem = L - (len1 + 2 * h2 + lp2)
            link = max(1, rem // 2)
            fl5 = (rem - link) // 2
            fl3 = rem - link - fl5
            return "." * fl5 + "(" * h1 + "." * lp1 + ")" * h1 + "." * link + "(" * h2 + "." * lp2 + ")" * h2 + "." * fl3

        # Compact hairpin + extended ssRNA tail for 20-31 nt
        stem = int(rng.integers(3, min(5, (L - 6) // 2) + 1))
        loop = int(rng.integers(4, min(7, L - 2 * stem) + 1))
        rem = L - 2 * stem - loop
        fl5 = int(rng.integers(0, rem + 1))
        fl3 = rem - fl5
        return "." * fl5 + "(" * stem + "." * loop + ")" * stem + "." * fl3

    @staticmethod
    def _fallback_paired_seq(db: str, rng: np.random.Generator) -> str:
        pairs = [("G", "C"), ("C", "G"), ("A", "U"), ("U", "A"), ("G", "U"), ("U", "G")]
        stack: List[int] = []
        chars = [IDX_TO_BASE[int(x)] for x in rng.integers(0, 4, size=len(db))]
        for i, ch in enumerate(db):
            if ch == "(":
                stack.append(i)
            elif ch == ")" and stack:
                j = stack.pop()
                p = pairs[int(rng.integers(0, 4 if rng.random() < 0.85 else 6))]
                chars[j], chars[i] = p[0], p[1]
        return "".join(chars)

    @torch.no_grad()
    def generate(
        self,
        aa_seq: str,
        target_len: int,
        n_candidates: int = 100,
        seed: int = 42,
        temperature: float = 0.95,
    ) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        scaffolds: List[str] = []
        seqs_init: List[str] = []
        for idx in range(n_candidates):
            db = self._sample_scaffold(target_len, idx, rng)
            scaffolds.append(db)
            start_s = self._fallback_paired_seq(db, rng)
            try:
                inv_s, _ = self.vienna.inverse_fold(start_s, db)
                if len(inv_s) == target_len and set(inv_s) <= {"A", "C", "G", "U"}:
                    seqs_init.append(inv_s)
                else:
                    seqs_init.append(start_s)
            except Exception:
                seqs_init.append(start_s)

        # Build StructRFM token matrix: [CLS]=1, seq, [SEP]=2
        toks = torch.full((n_candidates, target_len + 2), 3, dtype=torch.long, device=self.device)
        toks[:, 0] = 1
        toks[:, target_len + 1] = 2
        for bi, s in enumerate(seqs_init):
            toks[bi, 1 : 1 + target_len] = torch.tensor([BASE_TO_SRFM_ID[c] for c in s], dtype=torch.long, device=self.device)

        # Two-pass StructRFM MLM infilling over unpaired nucleotides (keeps stem Watson-Crick stability)
        lp_acc = torch.zeros((n_candidates, target_len), dtype=torch.float32, device=self.device)
        lp_cnt = torch.zeros((n_candidates, target_len), dtype=torch.float32, device=self.device)
        unpaired_masks = np.array([[1 if ch == "." else 0 for ch in db] for db in scaffolds], dtype=np.bool_)
        half_sel = rng.random(unpaired_masks.shape) < 0.5
        nuc_id_tensor = torch.tensor(SRFM_NUC_IDS, dtype=torch.long, device=self.device)

        for r_idx in range(2):
            m_np = unpaired_masks & (half_sel if r_idx == 0 else (~half_sel))
            m_t = torch.from_numpy(m_np).to(self.device)
            if not m_t.any():
                continue
            inp = toks.clone()
            inp[:, 1 : 1 + target_len][m_t] = 4  # [MASK]
            logits = self.model(input_ids=inp).logits[:, 1 : 1 + target_len, :]
            nuc_logits = logits[..., SRFM_NUC_IDS]  # [B, L, 4] matching A,C,G,U
            log_probs = F.log_softmax(nuc_logits / temperature, dim=-1)
            probs = log_probs.exp()
            sampled_local = torch.multinomial(probs.view(-1, 4), num_samples=1).view(n_candidates, target_len)
            sampled_lp = log_probs.gather(-1, sampled_local.unsqueeze(-1)).squeeze(-1)
            sampled_srfm = nuc_id_tensor[sampled_local]
            toks[:, 1 : 1 + target_len] = torch.where(m_t, sampled_srfm, toks[:, 1 : 1 + target_len])
            lp_acc = torch.where(m_t, sampled_lp, lp_acc)
            lp_cnt = torch.where(m_t, torch.ones_like(lp_cnt), lp_cnt)

        # Evaluate full-sequence StructRFM pseudo-likelihood across all positions for raw ranking
        full_logits = self.model(input_ids=toks).logits[:, 1 : 1 + target_len, :][..., SRFM_NUC_IDS]
        full_lp = F.log_softmax(full_logits, dim=-1)
        id_to_local = {5: 0, 7: 1, 8: 2, 6: 3}
        tok_cpu = toks[:, 1 : 1 + target_len].detach().cpu().tolist()
        results: List[Dict[str, Any]] = []
        for bi in range(n_candidates):
            seq = "".join(IDX_TO_BASE[id_to_local[tid]] for tid in tok_cpu[bi])
            seq_idx = torch.tensor([BASE_TO_IDX[c] for c in seq], dtype=torch.long, device=self.device)
            mean_lp = float(full_lp[bi, torch.arange(target_len, device=self.device), seq_idx].mean().item())
            mfe_db, _ = self.vienna.fold(seq)
            bp_d = float(self.vienna.bp_distance(scaffolds[bi], mfe_db))
            raw_score = mean_lp - 0.50 * (bp_d / max(1.0, float(target_len)))
            results.append({
                "rna_seq": seq,
                "base_id": self.base_id,
                "raw_score": round(raw_score, 6),
                "target_scaffold": scaffolds[bi],
            })
        return results


# ---------------------------------------------------------------------------
# Base-4: Batched AptaTrans (Apta-MCTS, PNUMLB/AptaTrans)
# ---------------------------------------------------------------------------
class _MCTSNode:
    __slots__ = ("letter", "parent", "depth", "visits", "score_sum", "children")

    def __init__(self, letter: str = "", parent: Optional["_MCTSNode"] = None, depth: int = 0):
        self.letter = letter
        self.parent = parent
        self.depth = depth
        self.visits = 0
        self.score_sum = 0.0
        self.children: List[Optional["_MCTSNode"]] = [None] * 8

    def backprop(self, score: float) -> None:
        node: Optional[_MCTSNode] = self
        while node is not None:
            node.visits += 1
            node.score_sum += score
            node = node.parent


class Base4AptaTransMCTSGenerator:
    base_id = "Base-4"

    def __init__(self, root: Path = DEFAULT_ROOT, device: torch.device = torch.device("cuda:0"), external_dir: Optional[Path] = None):
        self.device = device
        apta_dir = _resolve_ext_dir(root, external_dir) / "aptatrans"
        if str(apta_dir) not in sys.path:
            sys.path.insert(0, str(apta_dir))
        from encoders import AptaTransWrapper, CONVBlocks, Encoders, Predictor, To_IteractionMap  # type: ignore

        with (apta_dir / "data" / "protein_word_freq_3.pickle").open("rb") as fr:
            words_df = pickle.load(fr)
            words = words_df[words_df["freq"] > words_df.freq.mean()].seq.values
            self.prot_words = {w: i + 1 for i, w in enumerate(words)}

        self.apta_max_len = 275
        self.prot_max_len = 867
        dim, mult_ff, n_layers, n_heads, dropout, ch = 128, 2, 6, 8, 0.1, 64
        enc_apta = Encoders(127, dim=dim, n_layers=n_layers, mult_ff=mult_ff, n_heads=n_heads, dropout=dropout, max_len=self.apta_max_len).to(device)
        enc_prot = Encoders(715, dim=dim, n_layers=n_layers, mult_ff=mult_ff, n_heads=n_heads, dropout=dropout, max_len=self.prot_max_len).to(device)
        to_im = To_IteractionMap().to(device)
        conv = CONVBlocks(out_channels=ch).to(device)
        pred = Predictor(channel_size=ch).to(device)

        m_dir = apta_dir / "models" / "default"
        enc_apta.load_state_dict(torch.load(m_dir / "encoder_apta_best_auc.pt", map_location=device, weights_only=True))
        enc_prot.load_state_dict(torch.load(m_dir / "encoder_prot_best_auc.pt", map_location=device, weights_only=True))
        to_im.load_state_dict(torch.load(m_dir / "to_im_best_auc.pt", map_location=device, weights_only=True))
        conv.load_state_dict(torch.load(m_dir / "conv_best_auc.pt", map_location=device, weights_only=True))
        pred.load_state_dict(torch.load(m_dir / "predictor_best_auc.pt", map_location=device, weights_only=True))

        self.wrapper = AptaTransWrapper(enc_apta, enc_prot, to_im, conv, pred).to(device)
        freeze_sota_backbone_eval(self.wrapper)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self._prot_emb_cache: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _encode_protein_cached(self, aa_seq: str) -> torch.Tensor:
        key = aa_seq.strip().upper()[: self.prot_max_len + 2]
        if key not in self._prot_emb_cache:
            ids = [self.prot_words.get(key[i : i + 3], 0) for i in range(max(0, len(key) - 2))][: self.prot_max_len]
            arr = np.zeros((1, self.prot_max_len), dtype=np.int64)
            if ids:
                arr[0, : len(ids)] = ids
            t = torch.from_numpy(arr).to(self.device)
            emb = self.wrapper.encoder_prot(t)  # [1, 867, 128]
            if len(self._prot_emb_cache) > 80:
                self._prot_emb_cache.clear()
            self._prot_emb_cache[key] = emb
        return self._prot_emb_cache[key]

    @torch.no_grad()
    def _score_batch(self, seqs: List[str], prot_emb_1: torch.Tensor, chunk_b: int = 16) -> np.ndarray:
        b = len(seqs)
        if b > chunk_b:
            parts = [self._score_batch(seqs[s : s + chunk_b], prot_emb_1, chunk_b=chunk_b) for s in range(0, b, chunk_b)]
            return np.concatenate(parts, axis=0)
        assert b <= self.apta_max_len, f"AptaTrans batch {b} exceeds max_len={self.apta_max_len}"
        arr = np.zeros((b, self.apta_max_len), dtype=np.int64)
        for bi, s in enumerate(seqs):
            n_k = min(self.apta_max_len, max(0, len(s) - 2))
            if n_k > 0:
                codes = [APTA_CHAR_MAP.get(ch, 4) for ch in s]
                for j in range(n_k):
                    arr[bi, j] = 1 + 25 * codes[j] + 5 * codes[j + 1] + codes[j + 2]
        apta_t = torch.from_numpy(arr).to(self.device)
        out_a = self.wrapper.encoder_apta(apta_t)
        im = self.wrapper.to_interaction_map(out_a, prot_emb_1.expand(b, -1, -1))
        feat = self.wrapper.convblocks(im)
        scores = self.wrapper.predictor(feat).view(-1)
        out_np = scores.float().detach().cpu().numpy().astype(np.float64)
        return np.nan_to_num(out_np, nan=0.0, posinf=1.0, neginf=0.0)

    @staticmethod
    def _reconstruct(tokens: str) -> str:
        r_seq = ""
        for i in range(0, len(tokens), 2):
            if tokens[i] == "_":
                r_seq = r_seq + tokens[i + 1]
            else:
                r_seq = tokens[i] + r_seq
        return r_seq

    @torch.no_grad()
    def generate(
        self,
        aa_seq: str,
        target_len: int,
        n_candidates: int = 100,
        seed: int = 42,
        c_uct: float = 0.707,
        n_trees: int = 16,
        rollouts_per_round: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(seed)
        prot_emb_1 = self._encode_protein_cached(aa_seq)
        # Each bidirectional action ("X_" or "_X") appends exactly 1 nucleotide (reconstruct skips '_')
        n_steps = target_len
        if rollouts_per_round is None:
            rollouts_per_round = 2 if target_len >= 45 else 4

        # Run n_trees independent bidirectional UCT MCTS trees in TF32 FP32 GPU batches,
        # archiving every full-length MCTS rollout evaluated by AptaTrans and harvesting
        # top distinct candidates round-robin across trees for high affinity & diversity.
        bases = [APTA_ACTIONS[bi % 8] for bi in range(n_trees)]
        per_tree_archive: List[Dict[str, float]] = [{} for _ in range(n_trees)]

        for round_idx in range(1, n_steps):
            roots = [_MCTSNode("", None, round_idx) for _ in range(n_trees)]
            rem_steps = n_steps - round_idx
            for _ in range(rollouts_per_round):
                exp_nodes: List[_MCTSNode] = []
                rollout_seqs: List[str] = []
                for bi in range(n_trees):
                    node = roots[bi]
                    prefix_toks: List[str] = []
                    while node.depth < n_steps:
                        unexp = [a for a in range(8) if node.children[a] is None]
                        if unexp:
                            act = int(unexp[int(rng.integers(0, len(unexp)))])
                            child = _MCTSNode(APTA_ACTIONS[act], node, node.depth + 1)
                            node.children[act] = child
                            node = child
                            prefix_toks.append(child.letter)
                            break
                        best_uct = -1e9
                        best_act = 0
                        pv = max(2, node.visits)
                        for a in range(8):
                            ch = node.children[a]
                            assert ch is not None
                            uct = (ch.score_sum / max(1, ch.visits)) + c_uct * math.sqrt(math.log(pv) / max(1, ch.visits))
                            uct += float(rng.uniform(0.0, 1e-3))
                            if uct > best_uct:
                                best_uct = uct
                                best_act = a
                        node = node.children[best_act]  # type: ignore[assignment]
                        prefix_toks.append(node.letter)

                    exp_nodes.append(node)
                    tail_n = max(0, rem_steps - len(prefix_toks))
                    tail = "".join(APTA_ACTIONS[int(x)] for x in rng.integers(0, 8, size=tail_n))
                    full_r = self._reconstruct(bases[bi] + "".join(prefix_toks) + tail)
                    assert len(full_r) == target_len, f"Expected {target_len} nt, got {len(full_r)}"
                    rollout_seqs.append(full_r)

                scores = self._score_batch(rollout_seqs, prot_emb_1)
                for bi in range(n_trees):
                    sc_val = float(scores[bi])
                    exp_nodes[bi].backprop(sc_val)
                    rs = rollout_seqs[bi]
                    prev = per_tree_archive[bi].get(rs)
                    if prev is None or sc_val > prev:
                        per_tree_archive[bi][rs] = sc_val

            for bi in range(n_trees):
                best_act = 0
                best_val = -1e9
                for a in range(8):
                    ch = roots[bi].children[a]
                    if ch is None:
                        continue
                    v = ch.score_sum / max(1, ch.visits)
                    if v > best_val:
                        best_val = v
                        best_act = a
                bases[bi] += APTA_ACTIONS[best_act]

        # Score the final committed leaves of each tree as well
        final_leaves = [self._reconstruct(b) for b in bases]
        assert all(len(s) == target_len for s in final_leaves)
        leaf_scores = self._score_batch(final_leaves, prot_emb_1)
        for bi, (s, sc_val) in enumerate(zip(final_leaves, leaf_scores)):
            per_tree_archive[bi][s] = float(sc_val)

        # Round-robin harvest top distinct MCTS candidates across all 16 trees
        sorted_trees = [sorted(d.items(), key=lambda kv: -kv[1]) for d in per_tree_archive]
        results: List[Dict[str, Any]] = []
        seen_global: set[str] = set()
        rank = 0
        while len(results) < n_candidates and rank < 300:
            added_any = False
            for bi in range(n_trees):
                if rank < len(sorted_trees[bi]):
                    s, sc_val = sorted_trees[bi][rank]
                    if s not in seen_global:
                        seen_global.add(s)
                        results.append({
                            "rna_seq": s,
                            "base_id": self.base_id,
                            "raw_score": round(float(sc_val), 6),
                            "target_scaffold": "",
                        })
                        added_any = True
                        if len(results) == n_candidates:
                            break
            if not added_any:
                break
            rank += 1

        while len(results) < n_candidates:
            results.append(dict(results[len(results) % max(1, len(results))]))
        return results[:n_candidates]


# ---------------------------------------------------------------------------
# Iso-Budget Heterogeneous Draft Pool Assembly (MultiBase-100, Zero Oracle)
# ---------------------------------------------------------------------------
def build_iso_budget_multibase_pool(
    per_base_drafts: Dict[str, List[Dict[str, Any]]],
    total_m: int = 100,
    min_hamming_ratio: float = 0.08,
    total_budget: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Assembles an exact iso-budget heterogeneous pool across all supplied base generators
    (e.g., 4 x 25 = 100 for mb100, or 3-base zeropred-mb300 with remainder-safe allocation)
    using ONLY each base generator's own `raw_score` and sequence diversity — zero target-oracle peeking.
    """
    budget = int(total_budget) if total_budget is not None else int(total_m)
    active_bases = [b for b in BASES_ORDER if b in per_base_drafts]
    for b in per_base_drafts:
        if b not in active_bases:
            active_bases.append(b)
    if not active_bases or budget <= 0:
        return []
    base_k, rem = divmod(budget, len(active_bases))
    mixed: List[Dict[str, Any]] = []

    for idx_b, bid in enumerate(active_bases):
        per_base_k = base_k + (1 if idx_b < rem else 0)
        if per_base_k <= 0:
            continue
        items = sorted(per_base_drafts[bid], key=lambda x: -float(x["raw_score"]))
        chosen: List[Dict[str, Any]] = []
        chosen_seqs: List[str] = []
        leftover: List[Dict[str, Any]] = []
        min_d = max(1, int(round(len(items[0]["rna_seq"]) * min_hamming_ratio))) if items else 1

        for it in items:
            s = it["rna_seq"]
            if len(chosen) < per_base_k and all(_edit_dist(s, prev) >= min_d for prev in chosen_seqs):
                rec = dict(it)
                rec["source_base"] = bid
                rec["rank_in_base"] = len(chosen) + 1
                chosen.append(rec)
                chosen_seqs.append(s)
            else:
                leftover.append(it)

        # Fill remainder by raw score (preferring unseen exact sequences first)
        seen_exact = set(chosen_seqs)
        for it in leftover:
            if len(chosen) >= per_base_k:
                break
            if it["rna_seq"] not in seen_exact:
                rec = dict(it)
                rec["source_base"] = bid
                rec["rank_in_base"] = len(chosen) + 1
                chosen.append(rec)
                seen_exact.add(it["rna_seq"])
        for it in leftover:
            if len(chosen) >= per_base_k:
                break
            rec = dict(it)
            rec["source_base"] = bid
            rec["rank_in_base"] = len(chosen) + 1
            chosen.append(rec)
        mixed.extend(chosen)

    return mixed
