"""Unit tests for tri-directional trajectory memory, regime-adaptive structural remasking, and 16-state coherent base-pair decoding."""
from __future__ import annotations

import unittest
import torch

from recast_rna.remasking_gate import NonMonotonicRemaskingGate
from recast_rna.structure_coupled_memory import (
    StructureCoupledEqualNFEController,
    StructureCoupledTrustResidualAdapter,
    TriDirectionalStructureTrajectoryMemory,
    build_nonlocal_contact_maps,
    compute_stem_pair_mismatch,
    sample_with_pair_coherence,
    select_pair_linked_remask_positions,
)


class TestRegimeAdaptiveStructuralRemasking(unittest.TestCase):
    def test_tridirectional_memory_and_stem_mismatch(self) -> None:
        torch.manual_seed(42)
        bsz, l_r, l_p = 2, 24, 30
        rp1 = torch.rand(bsz, 4, l_r, l_p)
        pr1 = torch.rand(bsz, 4, l_p, l_r)
        rr1 = torch.eye(l_r).unsqueeze(0).unsqueeze(0).repeat(bsz, 4, 1, 1) * 0.25
        for i in range(6):
            j = l_r - 1 - i
            rr1[:, :, i, j] = 0.75
            rr1[:, :, j, i] = 0.75

        toks = torch.zeros((bsz, l_r), dtype=torch.long)
        for i in range(6):
            j = l_r - 1 - i
            toks[0, i], toks[0, j] = 2, 1  # G-C valid pair
            toks[1, i], toks[1, j] = 0, 1  # A-C base-pair mismatch

        pair_coup, nl_dist, nl_mass = build_nonlocal_contact_maps(rr1, min_hairpin_sep=4)
        mu, top_j, top_k = compute_stem_pair_mismatch(toks, pair_coup, nl_mass)
        self.assertEqual(int(top_j[0, 1].item()), l_r - 2)
        self.assertGreater(float(top_k[0, 1].item()), 0.20)
        self.assertAlmostEqual(float(mu[0, 1].item()), 0.0, places=5)
        self.assertGreater(float(mu[1, 1].item()), 0.50)

        mem = TriDirectionalStructureTrajectoryMemory(ema_beta=0.85)
        mem.register_commits(rp1, pr1, rr1, torch.ones((bsz, l_r), dtype=torch.bool), step_t=1)
        f1 = mem.step_features(rp1, pr1, rr1, step_t=1, tokens=toks)
        self.assertEqual(tuple(f1.phi.shape), (bsz, l_r, 24))
        self.assertAlmostEqual(float(f1.d_js_anchor_mean.max().item()), 0.0, places=6)

        rp2 = torch.roll(rp1, shifts=3, dims=-1)
        pr2 = torch.roll(pr1, shifts=2, dims=-2)
        f2 = mem.step_features(rp2, pr2, rr1, step_t=2, tokens=toks)
        self.assertGreater(float(f2.d_js_anchor_mean.mean().item()), 0.01)
        phi_zero, tau_zero = f2.masked_if_memoryless(use_history=False)
        self.assertEqual(float(phi_zero.abs().max().item()), 0.0)
        self.assertEqual(float(tau_zero.abs().max().item()), 0.0)

    def test_pair_linked_co_remasking_and_coherent_sampling(self) -> None:
        torch.manual_seed(7)
        bsz, l_r = 1, 20
        rr = torch.eye(l_r).unsqueeze(0).unsqueeze(0) * 0.15
        rr[0, 0, 2, 17] = 0.85
        rr[0, 0, 17, 2] = 0.85
        pair_coup, _, nl_mass = build_nonlocal_contact_maps(rr)
        toks = torch.zeros((bsz, l_r), dtype=torch.long)
        mu, _, _ = compute_stem_pair_mismatch(toks, pair_coup, nl_mass)

        gate_logits = torch.full((bsz, l_r), -2.0)
        gate_logits[0, 2] = 2.0
        sel, linked = select_pair_linked_remask_positions(
            gate_logits,
            is_unmasked=torch.ones((bsz, l_r), dtype=torch.bool),
            revision_counts=torch.zeros((bsz, l_r), dtype=torch.long),
            tokens=toks,
            pair_coupling=pair_coup,
            pair_mismatch=mu,
            budget_per_seq=4,
            threshold=0.45,
            rho_struct=0.88,
        )
        self.assertTrue(bool(sel[0, 2].item()))
        self.assertTrue(bool(sel[0, 17].item()))
        self.assertEqual(len(linked[0]), 1)
        self.assertEqual(linked[0][0][:2], (2, 17))
        self.assertGreater(linked[0][0][2], 0.0)

        sym_logits = torch.full((1, l_r, 4), -10.0)
        sym_logits[0, 2, 1] = 2.0
        sym_logits[0, 2, 2] = 2.0
        sym_logits[0, 17, 1] = 2.0
        sym_logits[0, 17, 2] = 2.0
        wc_hits = 0
        for s in range(50):
            torch.manual_seed(100 + s)
            _, pred = sample_with_pair_coherence(
                sym_logits, now_masked=sel, linked_pairs=linked, temperature=0.5, pair_wc_bonus=2.0
            )
            pair = (int(pred[0, 2].item()), int(pred[0, 17].item()))
            if pair in {(1, 2), (2, 1)}:
                wc_hits += 1
        self.assertGreaterEqual(wc_hits, 45)

    def test_regime_adaptive_structural_remasking_two_sided_unfolding(self) -> None:
        """Verifies repulsive motif-occlusion unfolding (chi_i < 0) preserves motif x_i and unfolds occluding flank j*."""
        torch.manual_seed(23)
        bsz, l_r = 1, 24
        rr = torch.eye(l_r).unsqueeze(0).unsqueeze(0) * 0.15
        for d in (-1, 0, 1):
            rr[0, 0, 3 + d, 20 - d] = 0.85
            rr[0, 0, 20 - d, 3 + d] = 0.85
        pair_coup, _, nl_mass = build_nonlocal_contact_maps(rr)
        toks = torch.zeros((bsz, l_r), dtype=torch.long)
        # Position 3 is recognized motif G (2), occluded by flanking position 20 C (1) in a spurious G-C stem
        toks[0, 3] = 2
        toks[0, 20] = 1
        mu, _, _ = compute_stem_pair_mismatch(toks, pair_coup, nl_mass)

        gate_logits = torch.full((bsz, l_r), -2.0)
        gate_logits[0, 3] = 2.0
        s_int = torch.full((bsz, l_r), 0.20)
        s_int[0, 3] = 0.88  # High interface-attention saliency at motif i=3, low (0.20) at flank j=20
        p_max = torch.full((bsz, l_r), 0.85)

        sel, linked = select_pair_linked_remask_positions(
            gate_logits,
            is_unmasked=torch.ones((bsz, l_r), dtype=torch.bool),
            revision_counts=torch.zeros((bsz, l_r), dtype=torch.long),
            tokens=toks,
            pair_coupling=pair_coup,
            pair_mismatch=mu,
            budget_per_seq=2,
            threshold=0.50,
            rho_struct=0.05,  # Single-stranded motif recognizer regime
            interface_saliency=s_int,
            token_max_prob=p_max,
            enable_occlusion_unfolding=True,
        )
        # Motif i=3 must be preserved (not remasked), while occluding flank j=20 is remasked with negative -kap
        self.assertFalse(bool(sel[0, 3].item()))
        self.assertTrue(bool(sel[0, 20].item()))
        self.assertEqual(len(linked[0]), 1)
        self.assertEqual(linked[0][0][:2], (3, 20))
        self.assertLess(linked[0][0][2], 0.0)

        # Equal logits for C (1, pairs with G) and A (0, unfolds G-C stem) at j=20 -> repulsive potential strongly chooses A
        flank_logits = torch.full((1, l_r, 4), -10.0)
        flank_logits[0, 20, 0] = 2.0  # A (non-pairing with G)
        flank_logits[0, 20, 1] = 2.0  # C (occluding pair with G)
        unfolded_hits = 0
        for s in range(50):
            torch.manual_seed(300 + s)
            _, pred = sample_with_pair_coherence(
                flank_logits, now_masked=sel, linked_pairs=linked, temperature=0.5, current_tokens=toks, unfold_repulsion_bonus=1.8
            )
            if int(pred[0, 20].item()) == 0:
                unfolded_hits += 1
        self.assertGreaterEqual(unfolded_hits, 45)

    def test_zero_init_adapter_and_equal_nfe_controller(self) -> None:
        torch.manual_seed(11)
        bsz, l_r, l_p = 3, 28, 32
        ad = StructureCoupledTrustResidualAdapter(hidden_dim=64, num_groups=6, bottleneck_dim=64, esmc_dim=128)
        h = torch.randn(bsz, l_r, 64)
        phi = torch.rand(bsz, l_r, 24)
        ctx = torch.randn(bsz, l_r, 64)
        psum = torch.randn(bsz, 64)
        esmc = torch.randn(bsz, 128)
        nl = torch.full((bsz, l_r, l_r), 1.0 / l_r)
        am = torch.ones((bsz, l_r), dtype=torch.bool)
        out0 = ad(h, phi, ctx, psum, active_mask=am, esmc_summary=esmc, nonlocal_contact_dist=nl)
        self.assertTrue(torch.allclose(out0, h, atol=1e-7))

        gate = NonMonotonicRemaskingGate(hidden_dim=64, num_groups=6, gate_hidden_dim=32)
        ctrl = StructureCoupledEqualNFEController(total_nfe=6, review_steps=5, remask_budget_per_step=3, gate_threshold=0.40)
        init_toks = torch.randint(0, 4, (bsz, l_r))

        def dummy_tri_step(toks, phi_opt, active_mask, mem_opt, next_t):
            b, l = toks.shape
            logits = torch.randn(b, l, 4)
            hid = torch.randn(b, l, 64)
            rp = torch.rand(b, 4, l, l_p)
            pr = torch.rand(b, 4, l_p, l)
            rr = torch.rand(b, 4, l, l)
            return logits, hid, rp, pr, rr, logits

        for cond in (
            "memoryless_review",
            "tridir_single_site_review",
            "onesided_stem_zip_review",
            "regime_adaptive_structural_review",
        ):
            tr, diag = ctrl.run(cond, dummy_tri_step, init_toks, gate=gate, residual_adapter=ad, esmc_summary=esmc, auto_universal_budget=True)
            self.assertEqual(tr.nfe, 6)
            self.assertEqual(tuple(tr.tokens.shape), (bsz, l_r))
            self.assertIn("rho_struct", diag)
            self.assertIn("total_pair_linked_events", diag)
            self.assertIn("total_occlusion_unfold_events", diag)


if __name__ == "__main__":
    unittest.main()
