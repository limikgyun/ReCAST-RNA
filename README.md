# ReCAST-RNA: Non-Monotonic Remasking via Cross-Attention and Structural Trajectories for Protein-Conditioned RNA Sequence Design

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/limikgyun/ReCAST-RNA/actions/workflows/ci.yml/badge.svg)](https://github.com/limikgyun/ReCAST-RNA/actions/workflows/ci.yml)

**ReCAST-RNA** (*Remasking via Cross-Attention and Structural Trajectories*) is a parameter-efficient non-monotonic sequence refinement and predictor-free trajectory-stability reranking framework for designing protein-binding RNA sequences directly from a target RNA-binding protein (RBP) amino acid sequence. Operating over frozen pretrained protein–RNA backbones (`424,578` trainable parameters; `0.061%` of the 699M backbone) without querying external binding predictors during decoding or subset selection, ReCAST-RNA integrates four components:

1. **Cross- and Self-Attention Trajectory Memory** ($\mathbf{A}_{R\to P}, \mathbf{A}_{P\to R}, \mathbf{A}_{R\to R}$) tracking post-commit reference and exponential moving average (EMA) Jensen–Shannon drift across bidirectional intermolecular cross-attention and intramolecular RNA self-attention pathways at zero extra refiner backbone passes.
2. **Regime-Adaptive Structural Remasking** ($\chi_i \in [-1, 1]$), governed by an inferred continuous structural regime index $\hat{\rho}_{\mathrm{struct}} \in (0, 1)$ free of sequence-length thresholds, unifying **16-state dinucleotide pairwise Boltzmann (Markov random field, MRF) stem-mismatch co-remasking** ($\chi_i > +0.18$) with **repulsive motif-accessibility unfolding** of sequestering flanking base pairs ($\chi_i < -0.25$) without a prescribed target fold.
3. **Prior-Deficit-Gated Zero-Initialized Residual Adapter** ($\hat{\eta}(P)$), combining protein-conditioned feature-wise linear modulation (FiLM) with Nadaraya–Watson kernel smoothing of frozen-backbone prior margin deficits in `ESMC` embedding space (imposing an implicit output-distribution KL bound on low-deficit repeat domains) and **Unfolded-Decoy Stem-Loop Direct Preference Optimization (DPO)** across an audited 83-RBP corpus (`PanStruct-83`).
4. **Terminal Trajectory-Stability Reranking** ($\mathcal{C}_{\mathrm{traj}}$), a zero-extra-pass intrinsic reranking score coupled with greedy edit-distance diversity filtering ($d_{\mathrm{edit}} \ge 0.16 L_R$) to select nested top-$K$ candidate subsets ($\mathcal{S}_{10} \subset \mathcal{S}_{25} \subset \mathcal{S}_{50} \subset \mathcal{S}_{100}$) from generated pools ($M = 100$).

> **Evaluation Metric Definition (`HitRate@K` / `Precision@K`):** Throughout all audit tables, scripts, and figures, `HitRate@K` denotes **top-$K$ candidate precision (`Precision@K`, `%`)**—the percentage of the $K$ selected candidates meeting the target's locked affinity cutoff while the $M = 100$ pool passes the compositional collapse filter (maximum aggregate single-base fraction `< 55%`)—rather than binary information-retrieval `Hits@K`.

---

## 1. Repository Layout & Licensing (`Apache-2.0`)

Original source code (`src/recast_rna/`), unit tests (`tests/`), reproduction scripts (`scripts/`), bundled lightweight adapter weights (`checkpoints/recast_rna_panstruct83.pt`, `~1.7 MB`), and anonymized benchmark audit records (`configs/`, `audit_records/`) are released under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Upstream foundation model weights (`ProRB-Pretrain`, `RNAtranslator`, `RNA-FM`, `ESMC`) and public experimental binding datasets remain governed by their respective upstream licenses and are verified via SHA-256 checksums (`configs/weights_manifest.json`).

```text
ReCAST-RNA/
├── LICENSE                              # Apache License 2.0
├── NOTICE                               # Upstream model & dataset license notices
├── CITATION.cff                         # BibTeX / GitHub citation metadata
├── pyproject.toml                       # Python package & `recast-rna` CLI definition
├── environment.yml                      # Reproducible Conda / pip environment lock
├── .github/workflows/ci.yml             # Automated CPU unit tests & audit table verification
├── checkpoints/
│   └── recast_rna_panstruct83.pt        # Bundled 424.6K-param ReCAST-RNA adapter (~1.7 MB)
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
│   └── computational_cost_and_vram_profile.json
├── examples/
│   ├── PUM2_human_Q8TB72.fasta          # Held-out human Pumilio homolog 2 (Q8TB72, 706-1059)
│   └── NELFE_drosophila_P92204.fasta    # Held-out Drosophila NELF-E (Swiss-Prot P92204, 1-280)
├── src/recast_rna/                      # Core algorithmic package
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
│   ├── generate_bioinformatics_revised_figures.py
│   └── run_prior_remasking_head2head.py # Equal-NFE head-to-head vs P² (2025) & CoDR (2026)
└── tests/
    ├── test_trajectory_and_trust_region.py
    └── test_regime_adaptive_structural_remasking.py
```

---

## 2. Instant CPU Verification (Zero External Backbone Download Required)

Reviewers and readers can run the full unit test suite and independently recompute every numerator, denominator, and `HitRate@K` (`Precision@K`) entry in Manuscript Tables 1–3 directly from the anonymized candidate-level audit sheet (`2,100` candidate rows across all 7 benchmark targets) on any CPU laptop in under 10 seconds:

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

Across all 82 non-`PUF4` training constructs in `PanStruct-83`, global Needleman–Wunsch pairwise amino acid sequence identity to every held-out target remains strictly within the `<= 25.0%` twilight-zone baseline (`24.29%` maximum for `NELFE_70nt` across all 83 constructs; alignment-free 4-mer Jaccard similarity `<= 0.00881`), while distant yeast–human homolog `PUF4_537_888` shares `30.19%` global sequence identity with `PUM1` and `31.78%` with `PUM2` (`audit_records/pairwise_nw_identity_audit.json`).

| Construct ID | Species | UniProt Accession (Boundaries) | Generalization Tier | Primary Assay Source |
|---|---|---|---|---|
| `ELAVL1_HuR` | *Homo sapiens* | `Q15717` (`1–326`, 325 aa) | Seen RBP | Ray *et al.* (2013) RNAcompete |
| `SRSF1` | *Homo sapiens* | `Q07955` (`1–202` RRM1+RRM2, 202 aa) | Seen RBP | Ray *et al.* (2013) RNAcompete |
| `PUF4_537_888` | *Saccharomyces cerevisiae* | `P25339` (`537–888`, 352 aa) | Seen RBP (sole training PUF) | Jarmoskaite *et al.* (2019) RNA-MaP |
| `PUM1_828_1176` | *Homo sapiens* | `Q14671-2` (`828–1162`, 335 aa) | Within-Family PUF Homolog Transfer | Jarmoskaite *et al.* (2019) RNA-MaP |
| `PUM2_706_1059` | *Homo sapiens* | `Q8TB72` (`706–1059`, 354 aa) | Within-Family PUF Homolog Transfer | Jarmoskaite *et al.* (2019) RNA-MaP |
| `PUM1_MUT3_1` | *Homo sapiens* (mutant) | `Q14671-mutR3` (repeat-3 specificity mutant, 335 aa) | Within-Family Specificity-Mutant Transfer | Jarmoskaite *et al.* (2019) RNA-MaP |
| `NELFE_70nt` | *Drosophila melanogaster* | `P92204` (`1–280`, 280 aa) | Held-Out Stem-Loop Case Study | Tome *et al.* (2014) HiTS-RAP (70 nt) |

---

## 5. Citation

If you build upon `ReCAST-RNA`, please cite our manuscript (see [`CITATION.cff`](CITATION.cff)).
