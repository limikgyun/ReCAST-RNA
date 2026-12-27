"""Permanent v2.3.3 regression tests covering CLI, SHA-256 manifest, Adaptive-n E2E, ncRNA guard & portability."""
from __future__ import annotations

import inspect
import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _subproc_env() -> dict:
    env = dict(os.environ)
    src_str = str(REPO_ROOT / "src")
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_str if not prev else (src_str + os.pathsep + prev)
    return env


class TestV230CLIAndAdaptiveE2E(unittest.TestCase):
    def test_version_parity_across_package_metadata(self) -> None:
        import recast_rna

        pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        cit = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertEqual(recast_rna.__version__, "2.3.3")
        self.assertIn('version = "2.3.3"', pyproj)
        self.assertIn('version: "2.3.3"', cit)

    def test_setup_assets_and_cli_setup_verify_sha256(self) -> None:
        r1 = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "setup_assets.py")], capture_output=True, text=True, env=_subproc_env())
        self.assertEqual(r1.returncode, 0, msg=f"setup_assets.py failed:\n{r1.stdout}\n{r1.stderr}")
        self.assertIn("[VERIFIED] recast_rna_panstruct83_adapter", r1.stdout)
        self.assertIn("[VERIFIED] role_moe_no_dg_3x_s11", r1.stdout)

        r2 = subprocess.run([sys.executable, "-m", "recast_rna.cli", "setup"], capture_output=True, text=True, env=_subproc_env())
        self.assertEqual(r2.returncode, 0, msg=f"recast-rna setup failed:\n{r2.stdout}\n{r2.stderr}")
        self.assertIn("[VERIFIED] afk_calibration_params", r2.stdout)

    def test_cli_verify_audit_matches_strict_guarded_table1(self) -> None:
        r = subprocess.run([sys.executable, "-m", "recast_rna.cli", "verify-audit"], capture_output=True, text=True, env=_subproc_env())
        self.assertEqual(r.returncode, 0, msg=f"verify-audit failed:\n{r.stdout}\n{r.stderr}")
        self.assertIn("Held-Out PUF@10: 15/30 (50.0%)", r.stdout)
        self.assertIn("WT PUF@10: 13/20 (65.0%)", r.stdout)
        self.assertIn("Seen RBP@10: 11/30 (36.7%)", r.stdout)
        self.assertIn("(0 coll)", r.stdout)

    def test_cli_design_accepts_canonical_and_alias_flags(self) -> None:
        from recast_rna.cli import build_parser

        p = build_parser()
        a1 = p.parse_args(["design", "--fasta", "x.fa", "--length", "48", "--mode", "panrbp300-adaptive-n", "--out", "out.csv", "--filter-ncrna"])
        self.assertEqual(a1.length, 48)
        self.assertEqual(a1.out, "out.csv")
        self.assertTrue(a1.filter_ncrna)

        a2 = p.parse_args(["design", "--fasta", "x.fa", "--rna-length", "48", "--mode", "panstruct83", "--out-dir", "out_dir"])
        self.assertEqual(a2.length, 48)
        self.assertEqual(a2.out_dir, "out_dir")

    def test_multibase_default_root_and_no_personal_paths(self) -> None:
        from recast_rna import multibase_generators

        self.assertTrue((multibase_generators.DEFAULT_ROOT / "src").is_dir())
        self.assertTrue((multibase_generators.DEFAULT_ROOT / "configs").is_dir())

        forbidden = (("/home/" + "LLM_" + "202690515"), ("C:\\Users\\" + "limik"), ("workspace/" + "rna-pbl"))
        for sub in ("src", "scripts"):
            for fp in (REPO_ROOT / sub).rglob("*.py"):
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                for bad in forbidden:
                    self.assertNotIn(bad, txt, msg=f"Found forbidden personal path {bad!r} in {fp}")

    def test_backbone_loader_uses_nuc_ids_and_valid_bpp_signature(self) -> None:
        from recast_rna import backbone_loader

        src = inspect.getsource(backbone_loader)
        self.assertNotIn("[4, 5, 6, 7]", src, msg="Wrong RNA-FM vocab slice [4,5,6,7] found!")
        self.assertNotIn("forward_from_cached_protein", src, msg="Non-existent method reference found!")
        self.assertIn("NUC_IDS = [6, 7, 8, 9]", src)
        self.assertIn("compute_vienna_bpp_batch(tok_b, mask_token_id=LOCAL_MASK_ID, cache=bpp_cache)", src)

    def test_adaptive_n_core_end_to_end_mock_backbone(self) -> None:
        from recast_rna.backbone_loader import _run_adaptive_n_refinement_core
        from recast_rna.dg_role_moe import RoleMoEResidualAdapter
        from recast_rna.remasking_gate import NonMonotonicRemaskingGate

        torch.manual_seed(7)
        bsz, l_r, l_p = 6, 24, 16
        init_tokens = torch.randint(0, 4, (bsz, l_r), dtype=torch.long)
        p_res = torch.randn(1, l_p, 64)
        esmc_1 = torch.randn(1, 1920)
        from recast_rna.backbone_loader import load_panrbp300_checkpoint
        gate, residual, pay = load_panrbp300_checkpoint(
            REPO_ROOT / "checkpoints" / "role_moe_no_dg_3x_s11.pt",
            device=torch.device("cpu"),
        )
        g_dg, r_dg, _ = load_panrbp300_checkpoint(
            REPO_ROOT / "checkpoints" / "dg_role_moe_3x_s11.pt",
            device=torch.device("cpu"),
        )
        self.assertTrue(r_dg.use_dg)
        self.assertFalse(residual.use_dg)
        proj = torch.nn.Linear(64, 4)

        def mock_fwd(tok_b: torch.Tensor):
            b, l = tok_b.shape
            h = torch.randn(b, l, 64) * 0.1 + tok_b.clamp(0, 3).float().unsqueeze(-1) * 0.05
            l4 = proj(h)
            rp = torch.softmax(torch.randn(b, 4, l, l_p), dim=-1)
            pr = torch.softmax(torch.randn(b, 4, l_p, l), dim=-1)
            rr = torch.softmax(torch.randn(b, 4, l, l), dim=-1)
            fm4 = torch.softmax(torch.randn(b, 4, l, l), dim=-1)
            return h, l4, rp, pr, rr, fm4

        def mock_bpp(tok_b: torch.Tensor):
            b, l = tok_b.shape
            mat = torch.zeros(b, l, l)
            for i in range(0, l - 6, 2):
                j = l - 1 - i
                if abs(i - j) >= 4:
                    mat[:, i, j] = 0.6
                    mat[:, j, i] = 0.6
            return mat, mat.sum(dim=-1).clamp(0.0, 1.0)

        states, meta = _run_adaptive_n_refinement_core(
            init_tokens=init_tokens,
            forward_components_fn=mock_fwd,
            proj_nuc4_fn=proj,
            bpp_fn=mock_bpp,
            p_res=p_res,
            esmc_1=esmc_1,
            gate=gate,
            residual=residual,
            max_horizon=8,
            seed=42,
        )
        self.assertEqual(len(states), bsz)
        self.assertGreaterEqual(meta["mean_nfe_used"], 1.0)
        for st in states:
            self.assertEqual(len(st["seq"]), l_r)
            self.assertTrue(set(st["seq"]).issubset({"A", "C", "G", "U"}))
            self.assertIn(st["comp_tier"], {"A", "B", "C"})

    def test_housekeeping_ncrna_guard(self) -> None:
        from recast_rna.trajectory_compression import (
            is_housekeeping_ncrna_like,
            select_convergent_diverse_panel,
        )

        u6 = "GUGCUCGCUUCGGCAGCACAUAUACUAAAAUUGGAACGAUACAGAGAA"
        trna = "GCCCGGAUAGCUCAGUCGGUAGAGCAUUGGAUCUCAGCAUCCGCAUGC"
        clean1 = "ACGUACGUUGUAUAUAGCGCAUCGUGCAUGCUAGCUAGCUAGCUAGCU"
        clean2 = "UGUAUAUAACGUACGUGCAUGCUGACGUAGCUAGCUAGCUAGCUAGCA"
        self.assertTrue(is_housekeeping_ncrna_like(u6))
        self.assertTrue(is_housekeeping_ncrna_like(trna))
        self.assertFalse(is_housekeeping_ncrna_like(clean1))

        sel = select_convergent_diverse_panel(
            [u6, trna, clean1, clean2],
            [10.0, 9.0, 1.0, 0.5],
            k=2,
            filter_collapsed=True,
            filter_ncrna=True,
        )
        self.assertEqual(sel, [2, 3])


    def test_panstruct83_checkpoint_buffer_strict_load(self) -> None:
        from recast_rna.structure_coupled_memory import StructureCoupledTrustResidualAdapter
        from recast_rna.remasking_gate import NonMonotonicRemaskingGate

        ckpt = torch.load(REPO_ROOT / "checkpoints" / "recast_rna_panstruct83.pt", map_location="cpu", weights_only=False)
        gate = NonMonotonicRemaskingGate(**ckpt["gate_cfg"])
        gate.load_state_dict(ckpt["gate_state"], strict=True)
        residual = StructureCoupledTrustResidualAdapter(**ckpt["residual_cfg"])
        r_state = dict(ckpt["residual_state"])
        if "seen_proto_rhos" not in r_state:
            buf = torch.zeros_like(residual.seen_proto_rhos, device="cpu")
            src_rho = torch.as_tensor(ckpt["seen_proto_rhos"], dtype=buf.dtype, device="cpu").flatten()
            buf[: min(buf.numel(), src_rho.numel())] = src_rho[: min(buf.numel(), src_rho.numel())]
            r_state["seen_proto_rhos"] = buf
        residual.load_state_dict(r_state, strict=True)
        self.assertGreater(float(residual.seen_proto_rhos.sum().item()), 10.0)

    def test_panstruct83_cli_equation_parity(self) -> None:
        src = (REPO_ROOT / "src" / "recast_rna" / "backbone_loader.py").read_text(encoding="utf-8")
        self.assertIn("pair_coupling_threshold=0.040", src)
        self.assertIn("pair_wc_bonus=0.95", src)
        self.assertIn("sf_live.recip_pocket_dist", src)
        self.assertIn("w_ad_dynamic = (1.15 + 1.10 * rho_val) * eta_val", src)
        self.assertIn("build_iso_budget_multibase_pool(", src)
        self.assertNotIn("max_len=384, device=device", src)

    def test_packaging_multimolecule_and_version_floors(self) -> None:
        pyp = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        env = (REPO_ROOT / "environment.yml").read_text(encoding="utf-8")
        self.assertIn("multimolecule>=0.0.6", pyp)
        self.assertIn("multimolecule>=0.0.6", env)
        self.assertIn("torch>=2.2.0", pyp)
        self.assertIn("viennarna>=2.7.0", pyp)

    def test_adaptive_portfolio_explicit_ncrna_tier_barrier(self) -> None:
        import numpy as np
        from recast_rna.adaptive_n_scaling import select_debiased_wetlab_portfolio

        u6 = "GUGCUCGCUUCGGCAGCACAUAUACUAAAAUUGGAACGAUACAGAGAA"
        clean1 = "ACGUACGUUGUAUAUAGCGCAUCGUGCAUGCUAGCUAGCUAGCUAGCU"
        clean2 = "UGUAUAUAACGUACGUGCAUGCUGACGUAGCUAGCUAGCUAGCUAGCA"
        seqs = [u6, clean1, clean2]
        # Give U6 much higher raw T5 and s_ll scores; filter_ncrna=True must STILL exclude it from top-2!
        t5 = np.array([10.0, 0.0, -0.5])
        sll = np.array([-0.1, -2.0, -2.5])
        zeros = np.zeros(3)
        sel, _ = select_debiased_wetlab_portfolio(
            seqs=seqs, s_ll=sll, reg_mult=zeros, t5_cons=t5,
            cauchy_djs=zeros, gate_conf=zeros, s_struct=zeros,
            struct_bins=[0, 1, 2], source_groups=["Base-1"] * 3,
            d_epist=0.2, k_max=2, min_edit_ratio=0.10, filter_ncrna=True,
        )
        self.assertEqual(len(sel), 2)
        self.assertNotIn(0, sel)

    def test_external_dir_arbitrary_basename_and_v230_verify_audit(self) -> None:
        from recast_rna.multibase_generators import _resolve_ext_dir

        custom = Path("/tmp/custom_recast_assets_dir")
        self.assertEqual(_resolve_ext_dir(REPO_ROOT, custom), custom)
        cli_src = (REPO_ROOT / "src" / "recast_rna" / "cli.py").read_text(encoding="utf-8")
        self.assertIn("v230_split_sensitivity_audit.json", cli_src)
        self.assertIn("v230_standalone_wallclock_summary.json", cli_src)

    def test_build_iso_budget_multibase_pool_3base_4base_and_odd_budgets(self) -> None:
        from recast_rna.multibase_generators import build_iso_budget_multibase_pool

        def _mk(prefix: str, n: int) -> list:
            bases = ["A", "C", "G", "U"]
            out = []
            for i in range(n):
                seq = "".join(bases[(i * 7 + j * 3 + len(prefix)) % 4] for j in range(30))
                out.append({"rna_seq": seq, "raw_score": float(n - i), "base_id": prefix})
            return out

        # 3-generator ZeroPred (zeropred-mb300) with both divisible (300, 12) and non-divisible (100) budgets
        p3 = {"Base-1": _mk("B1", 120), "Base-2": _mk("B2", 120), "Base-3": _mk("B3", 120)}
        for m in (12, 50, 100, 300):
            res = build_iso_budget_multibase_pool(p3, total_m=m, min_hamming_ratio=0.08)
            self.assertEqual(len(res), m)
            self.assertEqual({x["source_base"] for x in res}, {"Base-1", "Base-2", "Base-3"})
        # 4-generator mb100 with both divisible (100, 96) and non-divisible (50) budgets + backward alias
        p4 = {**p3, "Base-4": _mk("B4", 60)}
        for m in (50, 96, 100):
            res4 = build_iso_budget_multibase_pool(p4, total_m=m, min_hamming_ratio=0.08)
            self.assertEqual(len(res4), m)
            self.assertEqual({x["source_base"] for x in res4}, {"Base-1", "Base-2", "Base-3", "Base-4"})
        res_alias = build_iso_budget_multibase_pool(p3, total_budget=15, min_hamming_ratio=0.08)
        self.assertEqual(len(res_alias), 15)

    def test_backbone_loader_uses_total_m_and_dg_role_moe_loop_mask(self) -> None:
        bl_src = (REPO_ROOT / "src" / "recast_rna" / "backbone_loader.py").read_text(encoding="utf-8")
        dg_src = (REPO_ROOT / "src" / "recast_rna" / "dg_role_moe.py").read_text(encoding="utf-8")
        pyp = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        env = (REPO_ROOT / "environment.yml").read_text(encoding="utf-8")
        rm = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("total_m=int(pool_size)", bl_src)
        self.assertNotIn("total_budget=int(pool_size)", bl_src)
        self.assertIn("loop_sep_mask = (idx_r.unsqueeze(0) - idx_r.unsqueeze(1)).abs() >= 4", dg_src)
        self.assertIn("pandas>=2.0.0", pyp)
        self.assertIn("pandas>=2.0.0", env)
        self.assertNotIn("ESMC-600M", rm)
        self.assertIn("ESMC-300M", rm)

    def test_oracle_scripts_cross_platform_and_configs_bundled(self) -> None:
        s1_src = (REPO_ROOT / "scripts" / "run_step1_prequalify_36plus_oracles.py").read_text(encoding="utf-8")
        self.assertNotIn("os.statvfs", s1_src)
        self.assertTrue((REPO_ROOT / "configs" / "trackA_v2_4base_manifest.json").exists())
        self.assertTrue((REPO_ROOT / "configs" / "encode_rbns_uniprot_fixed.json").exists())
        self.assertTrue((REPO_ROOT / "configs" / "encode_rbns_uniprot_meta_cache.json").exists())
        self.assertTrue((REPO_ROOT / ".github" / "workflows" / "ci.yml").exists())

    def test_v232_efficacy_only_bh_fdr_and_parent_key_audit(self) -> None:
        import json
        bh = json.loads((REPO_ROOT / "audit_records" / "v230_remediation" / "v230_bh_fdr_audit.json").read_text(encoding="utf-8"))
        sp = json.loads((REPO_ROOT / "audit_records" / "v230_remediation" / "v230_split_sensitivity_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(len(bh["Family3_Table5B_ExpR3_Efficacy23_ALL_68"]), 23)
        self.assertEqual(len(bh["Family3b_QuotaCheck_ShareBase2_ALL_68"]), 2)
        self.assertEqual(sp["expR3_sensitivity"]["Unique_ParentKey_n61_Averaged"]["n"], 61)

if __name__ == "__main__":
    unittest.main()
