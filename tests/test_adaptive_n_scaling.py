"""
CPU-only unit tests for ReCAST-RNA Track B Adaptive-n Test-Time Scaling
and De-Biased Wet-Lab Portfolio Selection.
"""
from __future__ import annotations

import ast
from pathlib import Path
import random
import unittest

import numpy as np
import torch

from recast_rna.adaptive_n_scaling import (
    acceptance_temperature,
    annealed_sampling_temp,
    annealed_step_budget,
    clamp_gate_lag,
    compute_internal_surrogate_fitness,
    make_memory_slice_view,
    scatter_memory_accepted_rows,
    select_adaptive_remask_positions,
    select_block_escape_mask,
    select_debiased_wetlab_portfolio,
    should_accept_proposal,
)
from recast_rna.structure_coupled_memory import TriDirectionalStructureTrajectoryMemory


def _rand_seq(length: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("ACGU") for _ in range(length))


class TestAdaptiveNScaling(unittest.TestCase):
    def test_zero_oracle_imports(self) -> None:
        mod_path = Path(__file__).resolve().parents[1] / "src" / "recast_rna" / "adaptive_n_scaling.py"
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                text = ast.unparse(node).lower()
                self.assertNotIn("oracle", text)
                self.assertNotIn("locked_oracles", text)

    def test_tau_clamping_and_schedules(self) -> None:
        tau = torch.tensor([-2.0, 0.0, 3.5, 25.0])
        clamped = clamp_gate_lag(tau, max_lag=5.0)
        self.assertLessEqual(float(clamped.max().item()), 5.0)
        self.assertGreaterEqual(float(clamped.min().item()), 0.0)

        self.assertEqual(annealed_step_budget(10, 12), 10)
        self.assertLess(annealed_step_budget(10, 20), 10)
        self.assertGreaterEqual(annealed_step_budget(10, 100), 2)
        self.assertEqual(annealed_sampling_temp(1), 0.75)
        self.assertGreater(annealed_sampling_temp(1), annealed_sampling_temp(20))
        self.assertGreaterEqual(annealed_sampling_temp(100), 0.42)
        self.assertEqual(acceptance_temperature(1), 0.35)
        self.assertGreater(acceptance_temperature(15), 0.02)
        self.assertEqual(acceptance_temperature(20), 0.02)

    def test_cooldown_and_soft_revision_decay(self) -> None:
        bsz, l_r = 1, 20
        gate_logits = torch.full((bsz, l_r), 1.5)  # prob ~0.818
        is_unmasked = torch.ones((bsz, l_r), dtype=torch.bool)
        rev_counts = torch.zeros((bsz, l_r), dtype=torch.long)
        rev_counts[0, 0] = 7  # high revision count -> decayed below untouched sites
        rev_counts[0, 1] = 8  # hits max_revisions=8 cap
        last_att = torch.full((bsz, l_r), -10, dtype=torch.long)
        last_att[0, 2] = 4  # attempted at step 4 -> cooldown blocks at step 5

        tokens = torch.zeros((bsz, l_r), dtype=torch.long)
        pair_coup = torch.zeros((bsz, l_r, l_r), dtype=torch.float32)
        pair_mm = torch.zeros((bsz, l_r), dtype=torch.float32)

        sel, _ = select_adaptive_remask_positions(
            gate_logits=gate_logits,
            is_unmasked=is_unmasked,
            revision_counts=rev_counts,
            last_attempted_step=last_att,
            step_r=5,
            tokens=tokens,
            pair_coupling=pair_coup,
            pair_mismatch=pair_mm,
            budget_per_seq=3,
            threshold=0.35,
            cooldown_steps=2,
            max_revisions=8,
            rev_penalty=0.06,
            rho_struct=0.20,
        )
        self.assertFalse(bool(sel[0, 1].item()), "max_revisions=8 site must be blocked")
        self.assertFalse(bool(sel[0, 2].item()), "cooldown site must be blocked")
        self.assertFalse(bool(sel[0, 0].item()), "soft-decayed site must lose to untouched sites")
        self.assertEqual(int(sel.sum().item()), 3)

    def test_best_so_far_monotonicity_and_poly_g_rejection(self) -> None:
        good_seq = "ACGUACGUACGUACGUACGUACGUACGUACGU"
        polyg_seq = "G" * 32
        phi, _, _, tiers = compute_internal_surrogate_fitness(
            seqs=[good_seq, polyg_seq],
            lp_pure=np.array([-1.0, -0.5]),
            lp_adapt=np.array([-1.0, -0.5]),
            bpp_mean=np.array([0.4, 0.4]),
            pair_mismatch_mean=np.array([0.05, 0.05]),
            loop_acc=np.array([0.5, 0.5]),
            gate_conf=np.array([0.2, 0.2]),
            reg_mult=np.array([1.0, 1.0]),
            rho_struct=0.60,
            eta_eff=0.50,
        )
        self.assertEqual(tiers[0], "A")
        self.assertEqual(tiers[1], "C")
        self.assertGreater(phi[0], phi[1] + 3.0)

        # Simulated annealing must reject worse-tier poly-G moves and keep best-so-far monotonic
        self.assertFalse(
            should_accept_proposal(
                phi_curr=float(phi[0]),
                phi_prop=float(phi[1]),
                comp_tier_curr="A",
                comp_tier_prop="C",
                seq_prop=polyg_seq,
                tabu_set=set(),
                t_acc=0.06,
                rng_u=0.0,
            )
        )
        best_phi = float(phi[0])
        cur_phi = best_phi
        for r in range(1, 25):
            prop_phi = cur_phi + (0.05 if r in (3, 9) else -0.08)
            acc = should_accept_proposal(
                cur_phi, prop_phi, "A", "A", f"SEQ_{r}", set(), acceptance_temperature(r), rng_u=0.5
            )
            if acc:
                cur_phi = prop_phi
            best_phi = max(best_phi, cur_phi)
        self.assertGreaterEqual(best_phi, float(phi[0]))

    def test_block_escape_span_and_partners(self) -> None:
        bsz, l_r = 2, 70
        gp = torch.full((bsz, l_r), 0.1)
        gp[0, 20:30] = 0.9
        pm = torch.zeros((bsz, l_r))
        pm[0, 22:28] = 0.8
        tm = torch.ones((bsz, l_r))
        pc = torch.zeros((bsz, l_r, l_r))
        for k in range(5):
            pc[0, 22 + k, 50 + k] = 0.12
            pc[0, 50 + k, 22 + k] = 0.12
        is_unm = torch.ones((bsz, l_r), dtype=torch.bool)
        mask, trig = select_block_escape_mask(
            gp, pc, pm, tm, is_unm, escape_candidates=[True, False]
        )
        self.assertTrue(trig[0])
        self.assertFalse(trig[1])
        self.assertEqual(int(mask[1].sum().item()), 0)
        n_sel = int(mask[0].sum().item())
        w_expected = min(16, max(5, int(round(0.22 * 70))))
        self.assertGreaterEqual(n_sel, w_expected)
        self.assertLessEqual(n_sel, int(0.35 * 70))

    def test_memory_slice_scatter_isolation(self) -> None:
        mem = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        bsz, l_r, l_p = 4, 12, 16
        rp = torch.softmax(torch.randn(bsz, 4, l_r, l_p), dim=-1)
        pr = torch.softmax(torch.randn(bsz, 4, l_p, l_r), dim=-1)
        rr = torch.softmax(torch.randn(bsz, 4, l_r, l_r), dim=-1)
        mem.register_commits(rp, pr, rr, torch.ones((bsz, l_r), dtype=torch.bool), step_t=1)
        _ = mem.step_features(rp, pr, rr, step_t=1)
        anc_before = mem._anc_rp.clone()

        act_idx = torch.tensor([1, 3], dtype=torch.long)
        sub = make_memory_slice_view(mem, act_idx)
        rp2 = torch.softmax(torch.randn(2, 4, l_r, l_p), dim=-1)
        pr2 = torch.softmax(torch.randn(2, 4, l_p, l_r), dim=-1)
        rr2 = torch.softmax(torch.randn(2, 4, l_r, l_r), dim=-1)
        sub.register_commits(rp2, pr2, rr2, torch.ones((2, l_r), dtype=torch.bool), step_t=2)
        scatter_memory_accepted_rows(mem, sub, act_idx, torch.tensor([True, False]))

        self.assertTrue(torch.allclose(mem._anc_rp[0], anc_before[0]))
        self.assertTrue(torch.allclose(mem._anc_rp[2], anc_before[2]))
        self.assertTrue(torch.allclose(mem._anc_rp[3], anc_before[3]), "rejected row must remain intact")
        self.assertFalse(torch.allclose(mem._anc_rp[1], anc_before[1]), "accepted row must update")

    def test_debiased_portfolio_nested_and_base2_fairness(self) -> None:
        n = 120
        seqs = [_rand_seq(38, 1000 + i) for i in range(n)]
        srcs = [f"Base-{(i % 4) + 1}" for i in range(n)]
        rng = np.random.default_rng(7)
        s_ll = rng.normal(-1.0, 0.2, size=n)
        reg = rng.normal(0.5, 0.5, size=n)
        # Base-2 has a huge raw negative offset in RNAtranslator teacher-forced score
        t5 = rng.normal(2.0, 0.4, size=n)
        for i, sg in enumerate(srcs):
            if sg == "Base-2":
                t5[i] -= 4.0
        cau = rng.uniform(0.0, 0.05, size=n)
        gc = rng.uniform(0.1, 0.6, size=n)
        s_st = rng.uniform(0.0, 0.5, size=n)
        bins = [i % 4 for i in range(n)]

        order, u_ev = select_debiased_wetlab_portfolio(
            seqs, s_ll, reg, t5, cau, gc, s_st, bins, srcs, d_epist=0.30, k_max=96
        )
        self.assertEqual(len(order), 96)
        self.assertEqual(len(set(order)), 96)
        self.assertTrue(np.all(np.isfinite(u_ev)))
        # Strict nestedness by construction
        s10, s25, s50, s96 = order[:10], order[:25], order[:50], order[:96]
        self.assertTrue(set(s10).issubset(s25))
        self.assertTrue(set(s25).issubset(s50))
        self.assertTrue(set(s50).issubset(s96))
        # Base-2 must NOT be suppressed despite -4.0 global t5_cons offset
        b2_share_96 = sum(1 for idx in s96 if srcs[idx] == "Base-2") / 96.0
        self.assertGreaterEqual(b2_share_96, 0.15, f"Base-2 unfairly suppressed: {b2_share_96:.3f}")




class TestV233CameraReadyRegression(unittest.TestCase):
    def test_ncrna_detector_catches_1_to_2nt_mutated_fragments(self) -> None:
        from recast_rna.trajectory_compression import detect_housekeeping_ncrna_class

        cand093_5s = "GGGUCCGGCCAUACCAGCCUGAACGCGCCCGAUCUCGUCUGAUCUCGGAAGCUAAGCAGGGUCGGGCCUG"
        cand098_58s = "CGACUCUCAGCGAUGGAUGUCUUGGCUCGCGCGACGAUGAAGAACGCAGCGAAGUGCGAGACGCAGUGUG"
        cand087_trna = "GCCCGGAUAGCUCAGCUGUAGAGUAUGAUUCUUAAAACUCAGUCCCUU"
        cand071_trna = "AGCGGGGUGGCGCAGCGGAAGCGUGCUGGGCCCAUAACCCAGAGGUCGAUGGAUCGAAACCAUCGUCUAC"
        cand007_5s = "GGAUUCGAUCAUACCAGCACUAAACCACCGGAUCCCAUCAGAACUCCG"
        self.assertEqual(detect_housekeeping_ncrna_class(cand093_5s), "5S_rRNA")
        self.assertEqual(detect_housekeeping_ncrna_class(cand098_58s), "5.8S_rRNA")
        self.assertEqual(detect_housekeeping_ncrna_class(cand087_trna), "tRNA_like")
        self.assertEqual(detect_housekeeping_ncrna_class(cand071_trna), "tRNA_like")
        self.assertEqual(detect_housekeeping_ncrna_class(cand007_5s), "5S_rRNA")
        self.assertEqual(detect_housekeeping_ncrna_class(cand093_5s, allow_mismatches=False), "")
        real_puf4 = "AUGUUAGUGAAAAAUUGUAGUUUCUAUUAAGUGUUAACUUUUCUACAG"
        real_nelfe = "AUGUUAGAGGGAAUGAGGAGGAUGUGGUGAAGGUUGAGGUAAAGUUGCAGCAGGAGGAUGGUAGAUCGAU"
        self.assertEqual(detect_housekeeping_ncrna_class(real_puf4), "")
        self.assertEqual(detect_housekeeping_ncrna_class(real_nelfe), "")

    def test_portable_external_dir_resolution(self) -> None:
        import tempfile
        from recast_rna.backbone_loader import resolve_external_subdir

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "rnafm_config_portable").mkdir()
            (root / "prorb_src_portable").mkdir()
            r_cfg = resolve_external_subdir(root, ("symlinks/rnafm_config", "rnafm_config", "rnafm_config_portable"))
            p_src = resolve_external_subdir(root, ("symlinks/prorb_src", "prorb_pretrain/src", "prorb_src_portable"))
            self.assertEqual(r_cfg.name, "rnafm_config_portable")
            self.assertEqual(p_src.name, "prorb_src_portable")

    def test_cli_generator_auto_pool_size_defaults(self) -> None:
        from recast_rna.cli import build_parser, resolve_default_pool_size

        self.assertEqual(resolve_default_pool_size(None, "panrbp300-adaptive-n", "base1"), 100)
        self.assertEqual(resolve_default_pool_size(None, "panrbp300-adaptive-n", "mb100"), 100)
        self.assertEqual(resolve_default_pool_size(None, "panrbp300-adaptive-n", "zeropred-mb300"), 300)
        self.assertEqual(resolve_default_pool_size(None, "panrbp300-adaptive-n", "mb400"), 400)
        self.assertEqual(resolve_default_pool_size(64, "panrbp300-adaptive-n", "zeropred-mb300"), 64)
        parser = build_parser()
        ns = parser.parse_args(["design", "--fasta", "x.fa", "--mode", "panrbp300-adaptive-n", "--generators", "mb400"])
        self.assertIsNone(ns.pool_size)
        self.assertEqual(ns.generators, "mb400")

    def test_afk_etd_null_device_key_and_length(self) -> None:
        afk_src = (Path(__file__).resolve().parents[1] / "src/recast_rna/afk_etd.py").read_text(encoding="utf-8")
        self.assertIn("null_key = str(dev)", afk_src)
        self.assertIn("(len(s_aa) + 3) // 4", afk_src)

    def test_structure_coupled_residual_default_param_count(self) -> None:
        from recast_rna.remasking_gate import NonMonotonicRemaskingGate
        from recast_rna.structure_coupled_memory import StructureCoupledTrustResidualAdapter

        gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=6, gate_hidden_dim=64)
        res = StructureCoupledTrustResidualAdapter()
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 6145)
        self.assertEqual(sum(p.numel() for p in res.parameters()), 418433)
        self.assertEqual(sum(p.numel() for p in gate.parameters()) + sum(p.numel() for p in res.parameters()), 424578)


if __name__ == "__main__":
    unittest.main()
