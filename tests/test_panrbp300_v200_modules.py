"""CPU-only unit tests for ReCAST-RNA v2.0.0 PanRBP-300 modules and audit records."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import torch

from recast_rna.afk_etd import rna_to_rnatranslator_str, strict_biological_comp_gate
from recast_rna.dg_role_moe import (
    DenseParamMatchedResidualAdapter,
    RoleMoEResidualAdapter,
    count_trainable_params,
)
from recast_rna.meta_icl import AmortizedMetaICLModule


class TestPanRBP300V200Modules(unittest.TestCase):
    def test_sparse_moe_and_dense_zero_init_and_param_parity(self) -> None:
        torch.manual_seed(0)
        moe_dg = RoleMoEResidualAdapter(use_dg=True)
        moe_nodg = RoleMoEResidualAdapter(use_dg=False)
        dense = DenseParamMatchedResidualAdapter(dense_dim=366, use_dg=False)

        n_dg = count_trainable_params(moe_dg)
        n_nodg = count_trainable_params(moe_nodg)
        n_dense = count_trainable_params(dense)
        self.assertEqual(n_dg, 465298)
        self.assertEqual(n_nodg, 422344)
        self.assertEqual(n_dense, 465692)
        self.assertLess(abs(n_dg - n_dense) / float(n_dense), 0.001)

        bsz, seq_len = 2, 16
        h = torch.randn(bsz, seq_len, 64)
        phi = torch.randn(bsz, seq_len, 24)
        mask = torch.ones(bsz, seq_len)
        out_moe = moe_dg(h, phi, active_mask=mask)
        out_dense = dense(h, phi, active_mask=mask)
        self.assertEqual(float((out_moe - h).abs().max().item()), 0.0)
        self.assertEqual(float((out_dense - h).abs().max().item()), 0.0)

    def test_meta_icl_k0_exact_zero_and_permutation_invariance(self) -> None:
        torch.manual_seed(1)
        mod = AmortizedMetaICLModule()
        mod.eval()
        z_pocket = torch.randn(2, 128)
        z0, p0 = mod.encode_support(z_pocket, None, None, None, None)
        self.assertEqual(float(z0.abs().max().item()), 0.0)
        self.assertEqual(float(p0.abs().max().item()), 0.0)

        tokens = torch.randint(0, 4, (2, 12))
        h_pure = torch.randn(2, 12, 64)
        bpp = torch.rand(2, 12)
        dl0, dg0 = mod.compute_site_modulations(tokens, h_pure, bpp, z0)
        self.assertEqual(float(dl0.abs().max().item()), 0.0)
        self.assertEqual(float(dg0.abs().max().item()), 0.0)

        sup_psi = torch.randn(2, 4, 92)
        sup_h = torch.randn(2, 4, 128)
        sup_y = torch.tensor([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]])
        sup_mask = torch.ones(2, 4, dtype=torch.bool)
        z_a, p_a = mod.encode_support(z_pocket, sup_psi, sup_h, sup_y, sup_mask)
        perm = torch.tensor([2, 0, 3, 1])
        z_b, p_b = mod.encode_support(
            z_pocket, sup_psi[:, perm], sup_h[:, perm], sup_y[:, perm], sup_mask[:, perm]
        )
        self.assertLess(float((z_a - z_b).abs().max().item()), 1e-6)
        self.assertLess(float((p_a - p_b).abs().max().item()), 1e-6)

    def test_afk_alphabet_and_comp_gate(self) -> None:
        self.assertEqual(rna_to_rnatranslator_str("ACGU"), "bjzu")
        tier_bad, pass_bad, _ = strict_biological_comp_gate("GGGGGGGGGGGGGGGGGGGG")
        self.assertEqual(tier_bad, "C")
        self.assertFalse(pass_bad)
        tier_ok, pass_ok, _ = strict_biological_comp_gate("ACGUACGUACGUACGUACGU")
        self.assertEqual(tier_ok, "A")
        self.assertTrue(pass_ok)

    def test_panrbp300_audit_records_present(self) -> None:
        aud_dir = Path(__file__).resolve().parents[1] / "audit_records" / "panrbp300_trackA"
        s1 = json.loads((aud_dir / "step1_panrbp300_summary.json").read_text(encoding="utf-8"))
        s3 = json.loads((aud_dir / "step3_master_summary.json").read_text(encoding="utf-8"))
        s4 = json.loads((aud_dir / "step4_master_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s1["corpus_summary"]["total_integrated_unique_parent_rbps"], 299)
        self.assertEqual(s1["qualified_eval_summary"]["qualified_total_including_v1_nelfe"], 68)
        self.assertAlmostEqual(
            s3["c08_causal_history_on_vs_off"]["MultiBase-100_all68_s5_r0"]["delta_pp"], 3.62, places=2
        )
        self.assertAlmostEqual(s4["srsf1_hit10_pct"], 24.0, places=1)


if __name__ == "__main__":
    unittest.main()
