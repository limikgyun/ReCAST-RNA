# ReCAST-RNA: Non-Monotonic Remasking via Cross-Attention and Structural Trajectories for Protein-Conditioned RNA Sequence Design

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/limikgyun/ReCAST-RNA/actions/workflows/ci.yml/badge.svg)](https://github.com/limikgyun/ReCAST-RNA/actions/workflows/ci.yml)

**ReCAST-RNA** (*Remasking via Cross-Attention and Structural Trajectories*) is a parameter-efficient non-monotonic sequence refinement and predictor-free trajectory-stability reranking framework for designing protein-binding RNA sequences directly from a target RNA-binding protein (RBP) amino acid sequence. Operating over frozen pretrained protein–RNA backbones (`424,578` total adapter parameters = `0.10%` of the frozen `433.0M`-parameter `ProRB-Pretrain` backbone; `418,945` updated in Stage IV alongside an upstream `41.4M`-parameter `RNAtranslator` draft generator) without querying external binding predictors during decoding or subset selection, ReCAST-RNA integrates four components:

1. **Cross- and Self-Attention Trajectory Memory** ($\mathbf{A}_{R\to P}, \mathbf{A}_{P\to R}, \mathbf{A}_{R\to R}$) tracking post-commit reference and exponential moving average (EMA) Jensen–Shannon drift across bidirectional intermolecular cross-attention and intramolecular RNA self-attention pathways at zero extra refiner backbone passes.
2. **Regime-Adaptive Structural Remasking** ($\chi_i \in [-1, 1]$), governed by an inferred continuous structural regime index $\hat{\rho}_{\mathrm{struct}} \in (0, 1)$ free of sequence-length thresholds, unifying **16-state dinucleotide pairwise Boltzmann (Markov random field, MRF) stem-mismatch co-remasking** ($\chi_i > +0.18$) with **repulsive motif-accessibility unfolding** of sequestering flanking base pairs ($\chi_i < -0.25$) without a prescribed target fold.
3. **Prior-Deficit-Gated Zero-Initialized Residual Adapter** ($\hat{\eta}(P)$), combining protein-conditioned feature-wise linear modulation (FiLM) with Nadaraya–Watson kernel smoothing of frozen-backbone prior margin deficits in `ESMC` embedding space (imposing an implicit output-distribution KL bound on low-deficit repeat domains) and **Unfolded-Decoy Stem-Loop Direct Preference Optimization (DPO)** across an audited corpus of 83 construct/assay datasets spanning 76 unique RBPs (`PanStruct-83`).
4. **Terminal Trajectory-Stability Reranking** ($\mathcal{C}_{\mathrm{traj}}$), a zero-extra-pass intrinsic reranking score coupled with greedy edit-distance diversity filtering ($d_{\mathrm{edit}} \ge 0.16 L_R$) to select strictly nested top-$K$ candidate subsets ($\mathcal{S}_{10} \subset \mathcal{S}_{25} \subset \mathcal{S}_{50} \subset \mathcal{S}_{100}$) from generated pools ($M = 100$).

> **Evaluation Metric Definition (`HitRate@K` / `Precision@K`):** Throughout all audit tables, scripts, and figures, `HitRate@K` denotes **top-$K$ candidate precision (`Precision@K`, `%`)**—the percentage of the $K$ selected candidates meeting the target's locked affinity cutoff while the $M = 100$ pool passes the unified compositional collapse filter (maximum aggregate single-base fraction `< 55%`)—rather than binary information-retrieval `Hits@K`. Both `< 55%`-filtered primary metrics and raw unfiltered pass rates are archived in `audit_records/`.

---

## 1. Repository Layout & Licensing (`Apache-2.0` Source + Upstream Third-Party Terms)

Original software source code (`src/recast_rna/`, `scripts/`, `tests/`, `pyproject.toml`) is licensed under the **Apache License 2.0** (full official text in [`LICENSE`](LICENSE)). Combined use with upstream foundation model weights (`RNAtranslator` under `CC BY-NC-SA 2.0`, `ESMC` weights embedded in `ProRB-Pretrain` under EvolutionaryScale/Biohub `ESMC` Cambrian release terms, `ProRB-Pretrain`, `RNA-FM`) and public experimental binding datasets remains governed by the upstream terms accompanying the specific downloaded releases detailed in [`NOTICE`](NOTICE) and verified via SHA-256 checksums (`configs/weights_manifest.json`).

```text
ReCAST-RNA/
├── LICENSE                              # Official verbatim Apache License 2.0 text
├── NOTICE                               # Upstream model (CC BY-NC-SA 2.0, ESMC/Cambrian) & dataset notices
├── CITATION.cff                         # BibTeX / GitHub citation metadata (v2.1.0)
├── pyproject.toml                       # Python package & `recast-rna` CLI definition
├── environment.yml                      # Reproducible Conda / pip environment lock
├── .github/workflows/ci.yml             # Automated CPU unit tests & strict audit table verification
├── checkpoints/
│   └── recast_rna_panstruct83.pt        # Bundled 424,578-param ReCAST-RNA adapter (~2.6 MiB; see NOTICE)
├── configs/
│   └── weights_manifest.json            # SHA-256 checksums for upstream backbones & adapter
├── audit_records/                       # Complete auditable records for all manuscript tables/figures
│   ├── candidate_level_predictions_7targets.csv
│   ├── pairwise_nw_identity_audit.json
│   ├── oracle_calibration_and_interseed_agreement.json
│   ├── ranking_ablation_and_nested_audit.json
│   ├── viennarna_independent_folding_audit.json
│   ├── species_homology_and_cohort_audit.json
│   ├── single_factor_causal_disentanglement.json
│   ├── multiseed_uncertainty_decomposition.json
│   ├── prior_remasking_p2_codr_head2head.json
│   ├── computational_cost_and_vram_profile.json
│   ├── remediation_deep_audits.json
│   └── panrbp300_trackB_adaptive_n/     # v2.1.0 Adaptive-n 3-seed 68-target audit ledger
├── examples/
│   ├── PUM2_human_Q8TB72.fasta          # Held-out human Pumilio homolog 2 (Q8TB72, 706-1059)
│   └── NELFE_drosophila_P92204.fasta    # Held-out Drosophila NELF-E (Swiss-Prot P92204, 1-280)
├── src/recast_rna/                      # Core algorithmic package
│   ├── adaptive_n_scaling.py            # v2.1.0 Adaptive-n two-level test-time scaling & K=10/96 portfolio
│   ├── cli.py                           # `recast-rna` CLI (`verify-audit`, `setup`, `design`)
│   ├── trajectory_memory.py             # Post-commit reference & EMA cross-attention drift memory
│   ├── structure_coupled_memory.py      # Cross/self-attention memory & regime-adaptive structural remasking
│   ├── remasking_gate.py                # Non-monotonic gate & prior-deficit-gated FiLM residual adapter
│   ├── trajectory_compression.py        # Terminal trajectory-stability reranking (C_traj)
│   ├── nfe_controller.py                # Strict refiner-backbone NFE controller
│   ├── training.py                      # Two-stage masked CE + Unfolded-Decoy DPO objectives
│   └── eval_panel.py                    # Top-K precision (HitRate@K / Precision@K), diversity, & folding metrics
├── scripts/
│   ├── setup_assets.py                  # SHA-256 verification of upstream & adapter weights
│   ├── build_locked_direct_dataset.py   # Locked dataset builder incl. PUM1_MUT3_1 Repeat-3 C935N
│   ├── generate_bioinformatics_revised_figures.py
│   └── run_prior_remasking_head2head.py # Equal-NFE head-to-head vs P² (2025) & CoDR (2026)
└── tests/
    ├── test_trajectory_and_trust_region.py
    └── test_regime_adaptive_structural_remasking.py
```

---

## 2. Instant CPU Verification (Zero External Backbone Download Required)

Reviewers and readers can run the full unit test suite (including negative tampered-value and incomplete-CSV checks) and independently recompute all numerators, denominators, 3-seed predictor means, strict subset nesting relations, and primary `HitRate@K` (`Precision@K`) cells for the **3 primary `PanStruct-83` methods** (`FT-RNAtranslator`, `Monotonic FT-ProRB`, `ReCAST-RNA`) across all 7 benchmark targets directly from `audit_records/candidate_level_predictions_7targets.csv` (`2,100` candidate rows) on any CPU laptop in under 10 seconds. Note the distinction between the CSV column `valid_predicted_hit` (row-level: `raw_threshold_pass == 1` and single-candidate max base fraction `< 55%`) and the manuscript's unified **pool-level** compositional collapse filter (max aggregate base fraction across all `M = 100` candidates `< 55%`) recomputed by `recast-rna verify-audit`; repeated-run (`9`-run multi-seed), `P²`/`CoDR` head-to-head, modal-length (`25/63 nt`), and ablation tables are archived and verified separately in `audit_records/*.json`.

```bash
pip install -e .
python -m unittest discover -s tests -p "test_*.py" -v
recast-rna verify-audit
```

---

## 3. Designing Protein-Binding RNA Sequences for Custom RBPs (GPU Inference)

1. Verify upstream frozen backbones (`ProRB-Pretrain` and `RNAtranslator`) against `configs/weights_manifest.json`:
   ```bash
   python scripts/setup_assets.py
   recast-rna setup
   ```
2. Run Draft-and-Refine decoding with regime-adaptive structural remasking and predictor-free trajectory-stability reranking:
   ```bash
   # Single-stranded repeat domain example (Human PUM2, UniProt Q8TB72)
   recast-rna design --fasta examples/PUM2_human_Q8TB72.fasta --length 48 --pool-size 100 --top-k 10 --out pum2_top10.csv

   # Structured 70-nt stem-loop example (Drosophila melanogaster NELF-E, Swiss-Prot P92204)
   recast-rna design --fasta examples/NELFE_drosophila_P92204.fasta --length 70 --pool-size 100 --top-k 25 --out nelfe_top25.csv
   ```

---

## 4. Benchmark Targets, Sequence-Identity Audit, & Species Concordance Summary

Across all 82 non-`PUF4` training datasets in `PanStruct-83` (83 construct/assay datasets across 76 unique protein sequences), global Needleman–Wunsch pairwise amino acid sequence identity to every held-out target remains strictly within the `<= 25.0%` twilight-zone baseline (`24.29%` maximum for `NELFE_70nt` across all 83 datasets; alignment-free 4-mer Jaccard similarity `<= 0.00881`), while distant yeast–human homolog `PUF4_537_888` shares `30.19%` global sequence identity with `PUM1` (`0.01520` 4-mer Jaccard; `0.01513` for `PUM1_MUT3_1`) and `31.78%` (`0.01778`) with `PUM2` (`audit_records/pairwise_nw_identity_audit.json`, `audit_records/remediation_deep_audits.json`).

| Construct ID | Species | UniProt Accession (Boundaries) | Generalization Tier | Primary Assay Source |
|---|---|---|---|---|
| `ELAVL1_HuR` | *Homo sapiens* | `Q15717` (`1–325`, 325 aa; excl. C-term. K326) | Seen RBP | Ray *et al.* (2013) RNAcompete |
| `SRSF1` | *Homo sapiens* | `Q07955` (`1–202` RRM1+RRM2, 202 aa) | Seen RBP | Ray *et al.* (2013) RNAcompete |
| `PUF4_537_888` | *Saccharomyces cerevisiae* | `P25339` (`537–888`, 352 aa) | Seen RBP (sole training PUF) | Sadée *et al.* (2022) / Jarmoskaite *et al.* (2019) RNA-MaP |
| `PUM1_828_1176` | *Homo sapiens* | `Q14671-2` (`828–1162`, 335 aa; assay label `PUM1_828_1176`) | Within-Family PUF Homolog Transfer | Jarmoskaite *et al.* (2019) RNA-MaP |
| `PUM2_706_1059` | *Homo sapiens* | `Q8TB72` (`706–1059`, 354 aa) | Within-Family PUF Homolog Transfer | Jarmoskaite *et al.* (2019) RNA-MaP |
| `PUM1_MUT3_1` | *Homo sapiens* (C935N) | `Q14671 (C935N)` (Repeat-3 C935N mutant, 335 aa) | Within-Family Specificity-Mutant Transfer | Cheong & Hall (2006) / Jarmoskaite *et al.* (2019) RNA-MaP |
| `NELFE_70nt` | *Drosophila melanogaster* | `P92204` (`1–280`, 280 aa) | Held-Out Stem-Loop Case Study | Tome *et al.* (2014) HiTS-RAP (70 nt) |

---

## 5. Citation

If you build upon `ReCAST-RNA`, please cite our manuscript (see [`CITATION.cff`](CITATION.cff)).

---

## Release `v2.0.0`: Large-Scale `PanRBP-300` & Multi-Generator Expansion

Version `v2.0.0` adds the full 388-assay / 299-RBP `PanRBP-300` benchmark (68 pre-qualified 3-seed evaluation constructs across 8 held-out Pfam clans, plus 7 isolated `Selection_Cal` constructs), 4-generator universal refinement (`RNAtranslator`, `ProRB` de novo MLM, `StructRFM` + `ViennaRNA 2.8.0`, `AptaTrans` MCTS), thermodynamic BPP-augmented intramolecular attention, zero-initialized sparse mixture-of-experts (`MoE`) residual adaptation (`src/recast_rna/dg_role_moe.py`), amortized few-shot in-context set conditioning (`src/recast_rna/meta_icl.py`), calibrated expected top-$K$ discovery selection (`src/recast_rna/afk_etd.py`), and complete audit records in `audit_records/panrbp300_trackA/`.

---

## Release `v2.1.0`: Adaptive-$n$ Two-Level Test-Time Scaling & Dual Wet-Lab Operating Points

Version `v2.1.0` matches the locked `bioRxiv` preprint (`BIORXIV/2026/773502`) and *Bioinformatics* submission package verbatim. It introduces **predictor-free Adaptive-$n$ two-level test-time scaling** (`src/recast_rna/adaptive_n_scaling.py`, `tests/test_adaptive_n_scaling.py`) over the `PanRBP-300` multi-generator ensemble (`68` pre-qualified 3-seed targets, `204` paired runs):

- **Level 1 — Adaptive-$n$ Refinement ($n \le 16$)**: Clamps elapsed commit lag ($\tau \le 5$), evaluates internal thermodynamic/likelihood acceptance vs. reversion to prevent homopolymer collapse, applies macro-step structural block escape at $r \in \{6, 12, 17\}$, and halts early upon convergence (`mean N_eff = 14.84` on `MB-100`, `15.20` on `MB-400`).
- **Level 2 — Generator-Debiased Diversity-Constrained Portfolio Selector**: Restores minority-generator coverage (`Base-2` share from `0.6%` to `12.8%`) and `Tier-A` compositional validity while supporting two practical experimental operating points:

| Method (`PanRBP-300`, 68 targets $\times$ 3 seeds) | Pool / Budget | `CompHit@10` | `Pass@10` | `CompPass@10` | `CompHit@96` | `Pass@96` | Mean NFE |
|---|---|---|---|---|---|---|---|
| `Baseline_v200_MB100_n5` | `MB-100`, $n=5$ | `10.88%` | `53.92%` | `98.58%` | — | — | `6.00` |
| `Naive_Overwrite_MB100_n16` | `MB-100`, $n=16$ | `8.77%` | `38.24%` | `68.43%` | — | — | `17.00` |
| **`Adaptive_TwoLevel_MB100_n16`** ($K=10$ operating point) | `MB-100`, $n\le 16$ | **`11.42%`** | **`50.98%`** | **`96.76%`** | — | — | `14.84` |
| **`TestTimeScaled_MB400_n16`** ($K=96$ plate operating point) | `MB-400`, $n\le 16$ | `10.10%` | `50.98%` | `97.06%` | **`12.24%`** | **`89.71%`** | `15.20` |

Against naive $n=16$ iteration, Adaptive-$n$ prevents compositional collapse (`CompPass@10`: `+28.33 pp`, Wilcoxon $p < 10^{-6}$), lifts `Pass@10` (`+12.75 pp`, $p = 0.0246$), and scales `MB-400` single 96-well plate screening to **`Pass@96 = 89.71%`**.

```bash
# Re-run Adaptive-n benchmark & figures (GPU required for rollout; CPU works for unit tests & audit)
python -m unittest discover -s tests -p "test_*.py" -v
recast-rna verify-audit
python scripts/run_adaptive_n_test_time_scaling.py
python scripts/render_adaptive_n_figures.py
```
