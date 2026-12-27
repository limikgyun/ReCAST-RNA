# ReCAST-RNA (`v2.3.3`): Non-Monotonic Structural Remasking and Adaptive-$n$ Test-Time Scaling for Protein-Conditioned RNA Design

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/limikgyun/ReCAST-RNA/actions/workflows/ci.yml/badge.svg)](https://github.com/limikgyun/ReCAST-RNA/actions/workflows/ci.yml)

**ReCAST-RNA** (*Remasking via Cross-Attention and Structural Trajectories*) is a parameter-efficient non-monotonic sequence refinement and test-time scaling framework for designing protein-binding RNA sequences directly from a target RNA-binding protein (RBP) amino acid sequence, operating over frozen pretrained protein–RNA backbones (`424,578` adapter parameters = `0.10%` of the frozen `433.0M`-parameter `ProRB-Pretrain` backbone) with **zero target-assay evaluator queries** during generation or selection.

> **Evaluation Metric Definition (`HitRate@K` / `Precision@K`):** In `v2.3.3`, `HitRate@K` (`Precision@K`) on `PanStruct-83` enforces a **strict per-candidate `< 55%` single-base collapse guard** ($\max_b f_b(\mathbf{x}) < 0.55$ for every individual candidate; `0.0%` collapsed candidates in top-10), while `PanRBP-300` enforces empirical sequence-complexity (`CompHit@K` / `CompPass@K`) and `Tier-A` validity gates and reports **stratified metrics across the 29 real sequence-level experimental assays vs. 39 `ENCODE_RBNS` $k$-mer proxy assays**.

---

## Release `v2.3.3` Highlights (Peer-Review Remediation & Independent Reproducibility)

Version `v2.3.3` addresses every methodological, experimental, mathematical, software, and packaging concern from two independent zero-prior-context blind peer reviews:

1. **Strict Per-Candidate `<55%` Guard & 9-Run Re-Evaluation (`Exp-R1`, `Exp-R4C`):** Embedded `is_candidate_homopolymer_collapsed()` directly into `select_convergent_diverse_panel()` (`src/recast_rna/trajectory_compression.py`) and `recast-rna verify-audit` (`src/recast_rna/cli.py`). Across $9$ paired `PanStruct-83` runs ($T=3\times S=3$), candidate-guarded `ReCAST-RNA` achieves **`50.0 ± 5.5%`** Held-Out PUF `HitRate@10` ($T=3$ cluster 95% CI `[37.4, 62.7]%`; WT human PUF **`62.8 ± 6.2%`**, `UGUA@10 = 35.6%`) vs. `FT-RNAtranslator` (`4.4 ± 5.5%`, `UGUA 15.6%`) and `Monotonic FT-ProRB` (`10.0 ± 6.9%`, `UGUA 24.1%`).
2. **Fair Multi-Envelope `P²` / `CoDR` Head-to-Head (`Exp-R4A`) & Unclamped `PUF4` Ablation (`Exp-R4B`):** Across frozen ($w=0$, `20–26%` G), matched ($w=0.50$), and constant ($w=1.00$) residual envelopes with identical per-candidate `<55%` guards, `P²`/`CoDR` max out at `4.4–10.0%` Held-Out PUF@10 vs. `54.4%` for `ReCAST-RNA`. Removing the defensive `PUF4` clamp confirms natural unclamped $\eta_{\mathrm{PUF4}} = 3.4\times 10^{-11} \approx 0.0000 \le 0.02$ (no-op; unclamped PUF@10 `52.2%`, `PUM2 UGUA@10 = 56.7%`).
3. **True $2\times 2$ Causal History Disentanglement (`Exp-R2`):** Decoupling active adapter scaling ($w_i \equiv \bar{w}_{\mathrm{active}}$) from attention-trajectory history across $68$ targets $\times$ $3$ seeds confirms `Full (D)` beats adapter-active memoryless `B` by **`+2.70 pp` (`p = 0.00416`; `Real-29 +3.45 pp, p = 0.00842`)** on `DG+Role-MoE 3x` and **`+2.16 pp` (`p = 0.04535`)** on `Role-MoE no-GRL 3x`.
4. **Fair Same-Selector `Adaptive-n` Controls, Assay Stratification & Zero-Predictor `Base-1/2/3` (`Exp-R3`):**
   - Same-selector `MB-100` (`debiased`): `Adaptive (n<=16)` **`11.37%`** vs. `Fixed (n=5)` `8.58%` (**`+2.79 pp`, `p = 0.0150`**; `CompHit@50` `+2.68 pp`, `p = 0.0086`).
   - Same-selector `MB-400`: cleanly decouples pool-driven `Pass@96` (`87.8% [n=0] -> 89.7% [n=5] -> 89.2% [n<=16]`) from refinement-driven **`+54%` valid hit-yield density (`CompHit@96`: `7.88% -> 10.13% -> 12.14%`, `p = 0.00268`; `Real-29: 8.88% -> 15.35%`, `p = 0.0179`)**.
   - Strictly predictor-free **`ZeroPred Base-1/2/3` (`MB-300`, excluding `Base-4 AptaTrans`)**: **`CompHit@96 = 12.24%`** (`+4.12 pp`, `p = 0.00813`), **`Pass@96 = 92.16%`** (`Real-29: 15.51%`, `Pass@96 = 93.10%`).
   - Source-quota ablation ($\lambda_{\mathrm{src}} = 0$): preserves precision (`p = 0.743`) and proves `~75%` of `Base-2` recovery (`0.59% -> 6.23%`) is pure $g_{t5}$ within-source debiasing.
5. **Full Bundled Checkpoints, Unified CLI & Portability:** All `5` adapter/calibration checkpoints (`15.7 MiB` total, SHA-256 verified) are bundled in `checkpoints/`, `--mode panrbp300-adaptive-n` is integrated into `recast-rna design`, all hardcoded personal paths are removed (`RECAST_RNA_HOME` / package-relative), and all **`45/45` unit tests** pass.

---

## 1. Repository Layout & Licensing (`Apache-2.0` Source + Upstream Terms)

Original software source code (`src/recast_rna/`, `scripts/`, `tests/`, `pyproject.toml`) is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Upstream foundation model weights (`RNAtranslator` `CC BY-NC-SA 2.0`, `ESMC` Cambrian release terms, `ProRB-Pretrain`, `RNA-FM`, `StructRFM`, `AptaTrans`) and public experimental datasets remain governed by their upstream licenses detailed in [`NOTICE`](NOTICE).

```text
ReCAST-RNA/
├── LICENSE                                  # Apache License 2.0
├── NOTICE                                   # Upstream model & dataset notices (no HTR-SELEX)
├── CITATION.cff                             # Citation metadata (v2.3.3)
├── pyproject.toml                           # Python package & `recast-rna` CLI (v2.3.3)
├── environment.yml                          # Reproducible Conda / pip lock
├── .github/workflows/ci.yml                 # Automated CPU unit tests (45/45) & verify-audit
├── checkpoints/                             # All 5 bundled adapter & calibration assets (~15.7 MiB)
│   ├── recast_rna_panstruct83.pt            # PanStruct-83 Stage-IV adapter (b=160, alpha_max=6.40)
│   ├── role_moe_no_dg_3x_s11.pt             # PanRBP-300 Sparse Role-MoE (no GRL, 422,344 params)
│   ├── dg_role_moe_3x_s11.pt                # PanRBP-300 Sparse Role-MoE + GRL/DRO (465,298 params)
│   ├── meta_icl_3x_s11.pt                   # Amortized DeepSets Meta-ICL module (347,943 params)
│   └── afk_calibration_params.json          # Isolated Selection_Cal logistic calibration parameters
├── configs/
│   └── weights_manifest.json                # SHA-256 checksums for all 5 bundled & upstream weights
├── src/recast_rna/                          # Core library (zero hardcoded personal paths)
│   ├── adaptive_n_scaling.py                # Level-1 Phi_int/Metropolis/Tier-A & Level-2 debiased selector
│   ├── afk_etd.py                           # Whitened-cosine epistemic distance & ETD@K calibrator
│   ├── backbone_loader.py                   # PanStruct-83 & PanRBP-300 Adaptive-n inference entrypoints
│   ├── cli.py                               # `recast-rna` CLI (setup, design, verify-audit)
│   ├── dg_role_moe.py                       # Nucleotide BPP fusion & zero-init Sparse Role-MoE adapter
│   ├── meta_icl.py                          # Permutation-invariant k=0-exact DeepSets set conditioner
│   ├── multibase_generators.py              # 4-generator draft interface (Base-1..4)
│   ├── structure_coupled_memory.py          # Bidirectional cross/self-attention trajectory memory
│   └── trajectory_compression.py            # Per-candidate <55% guarded C_traj panel selection
├── scripts/                                 # Training, evaluation, and figure generation pipelines
├── audit_records/               # Locked PanStruct-83, PanRBP-300, v220_remediation/, & v230_remediation/ JSON/CSV ledgers

│   ├── candidate_level_predictions_7targets.csv  # 2,100 PanStruct-83 candidates + collapse flags
│   ├── panrbp300_trackA/                    # 388-assay PanRBP-300 & PDB/RMDB grounding ledgers
│   ├── panrbp300_trackB_adaptive_n/         # 204-run Adaptive-n 3-seed & horizon ledgers
│   └── v220_remediation/                    # Exp-R1/R2/R3/R4A/R4B/R4C full JSON & CSV ledgers
└── tests/                                   # 45/45 CPU unit & invariance tests (6 modules)
```

---

## 2. Quickstart & Verification

```bash
pip install -e .

# 1. Verify all unit, CLI, SHA-256, zero-init, candidate-guard, and Adaptive-n E2E tests (CPU, ~3 s)
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Verify SHA-256 manifest of all 5 bundled checkpoints
recast-rna setup

# 3. Independently audit PanStruct-83 (both pool & strict per-candidate <55%) and PanRBP-300 ledgers
recast-rna verify-audit

# 4. Run design CLI (GPU + upstream ProRB/RNAtranslator weights required)
recast-rna design --fasta examples/PUM2_human_Q8TB72.fasta --length 48 --mode panstruct83 --out out_pum2/ranked_candidates.csv
recast-rna design --fasta examples/PUM2_human_Q8TB72.fasta --length 48 --mode panrbp300-adaptive-n --out out_pum2_v23/ranked_candidates.csv
# Multi-generator predictor-free MB-300 (auto-defaults --pool-size 300, 100 drafts/generator) or 4-generator MB-400:
recast-rna design --fasta examples/PUM2_human_Q8TB72.fasta --length 48 --mode panrbp300-adaptive-n --generators zeropred-mb300 --top-k 96 --filter-ncrna --out out_pum2_mb300/ranked_candidates.csv
```

Set `RECAST_RNA_ROOT` (or `RECAST_RNA_HOME`) and pass `--external-dir` to `recast-rna design` / `scripts/setup_assets.py` when running outside the repository root. Pass `--filter-ncrna` to deprioritize canonical and 1–2 nt edited cellular housekeeping ncRNA motifs (5S/5.8S rRNA, U6 snRNA, tRNA) in wet-lab panels. In the output `ranked_candidates.csv`, column `c_traj_score` stores Eq. (6) $\mathcal{C}_{\mathrm{traj}}$ under `--mode panstruct83` (leaving `comp_tier`/`source_generator` blank) and Eq. (10) Level-2 utility $U(\mathbf{x})\in(0,1)$ under `--mode panrbp300-adaptive-n`.

---

## 3. Summary of Locked Benchmark Results (`v2.3.3`)

### A. `PanStruct-83` Strict Per-Candidate `<55%` 9-Run Comparison ($T=3\times S=3$)

| Method (`PanStruct-83`, Candidate-Guarded `<55%`) | Seen RBP `@10` | Held-Out PUF `@10` (`T=3` CI) | WT PUF `@10` | PUF `@100` | PUF `UGUA@10` | All-7 `@10` |
|---|---:|---:|---:|---:|---:|---:|
| `FT-RNAtranslator` (Same-Data, 9-run) | `22.6 ± 5.5%` | `4.4 ± 5.5%` (`[0.0, 15.5]`) | `5.0%` | `6.6%` | `15.6%` | `11.6%` |
| `Monotonic FT-ProRB + Guard` (9-run) | `19.3 ± 7.0%` | `10.0 ± 6.9%` (`[0.0, 26.8]`) | `11.7%` | `9.5%` | `24.1%` | `12.5%` |
| `Fair P² / CoDR` ($w \in \{0, 0.5, 1\}$ + Guard) | `11.1–66.7%` | `4.4–10.0%` | `6.7–15.0%` | `6.2–12.7%` | — | `8.1–31.4%` |
| **`ReCAST-RNA + Cand-Guard` (Ours, 9-run)** | **`33.0 ± 5.1%`** | **`50.0 ± 5.5%`** (**`[37.4, 62.7]`**) | **`62.8%`** | **`26.5%`** | **`35.6%`** | **`35.6%`** |

### B. `PanRBP-300` Stratified & Same-Selector Fair Controls ($68$ targets $\times$ $3$ seeds $= 204$ runs)

| Control Arm (`Exp-R3`, Debiased Selector) | `CompHit@10` (All 68) | `CompHit@50` | `CompHit@96` | `Pass@96` | `Real-29` (`@50` / `@96`) | `RBNS-39` (`@50` / `@96`) |
|---|---:|---:|---:|---:|---:|---:|
| `Raw_MB100_n0_Unselected` | `8.97%` | `5.00%` | — | — | `4.48%` (`@50`) | `5.38%` (`@50`) |
| `Baseline_MB100_n5_Debiased` | `8.58%` | `9.61%` | — | — | `11.20%` (`@50`) | `8.43%` (`@50`) |
| **`Adaptive_MB100_n16_Debiased`** | **`11.37%`** (`p=0.015`) | **`12.28%`** (`p=0.0086`) | — | — | **`16.16%`** (`p=0.0047`) | `9.40%` (`@50`) |
| `Unrefined_MB400_n0_Debiased` | `7.70%` | `8.24%` | `7.88%` | `87.75%` | `8.88%` (`@96`) | `7.14%` (`@96`) |
| `Baseline_MB400_n5_Debiased` | `8.63%` | `9.80%` | `10.13%` | `89.71%` | `12.88%` (`@96`) | `8.08%` (`@96`) |
| **`Adaptive_MB400_n16_Debiased`** | **`11.52%`** (`p=0.029`) | **`11.79%`** | **`12.14%`** (`p=0.0027`) | `89.22%` | **`15.35%`** (`p=0.0179`) | `9.75%` (`@96`) |
| **`ZeroPred Base1–3 (MB-300, n<=16)`** | **`11.03%`** | **`12.05%`** | **`12.24%`** (`p=0.0081`) | **`92.16%`** | **`15.51%`** (`p=0.0174`) | `9.82%` (`@96`) |

---

## 4. Citation

If you build upon `ReCAST-RNA`, please cite our manuscript (see [`CITATION.cff`](CITATION.cff)).

### Upstream External Backbones (Required Only for GPU `recast-rna design`)

Place the frozen upstream checkpoints under `external/` (or pass `--external-dir <path>`):
- **ProRB-Pretrain** (Xue et al., *NAR* 2026; DOI: `10.1093/nar/gkag870`): place `pretrained_model.pt` at `<external-dir>/prorb_pretrain/hf_weights/pretrained_model.pt` and the ProRB source tree under `<external-dir>/prorb_pretrain/src/`.
- **RNAtranslator** (Tabrizi et al., *PLOS Comput. Biol.* 2025; DOI: `10.1371/journal.pcbi.1013541`): place HuggingFace T5 weights (`model.safetensors`, `protein_tokenizer/`, `rna_tokenizer/`) at `<external-dir>/rnatranslator/hf_weights/`.
- **RNA-FM Config & Optional Multi-Generator Assets**: place the RNA-FM config folder at `<external-dir>/rnafm_config/` (or `rnafm_config_portable/`); for `--generators zeropred-mb300` or `--generators mb100`, additionally place StructRFM at `<external-dir>/structrfm/` and (for `mb100`) AptaTrans (`encoders.py`, `data/protein_word_freq_3.pickle`, `models/default/*.pt`) at `<external-dir>/aptatrans/`.
- **ESMC-300M (333.0M parameters) & RNA-FM**: loaded via `esm` and `multimolecule>=0.0.6` (bundled in `pip install -e ".[full]"` and `environment.yml`).
- **Recommended deployment options**: crop full-length RBPs (>500 aa) to their RNA-binding domain construct when boundaries are known (dynamic ESMC window supports up to 1,022 aa), and pass `--filter-ncrna` for prospective wet-lab panels to deprioritize memorized housekeeping ncRNA drafts.
