"""Unit tests for v2.2.0 peer-review remediation invariants."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
import numpy as np

from recast_rna.trajectory_compression import (
    is_candidate_homopolymer_collapsed,
    select_convergent_diverse_panel,
)
from recast_rna.adaptive_n_scaling import select_debiased_wetlab_portfolio


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV220RemediationInvariants(unittest.TestCase):
    def test_candidate_level_homopolymer_guard_in_panel_selection(self) -> None:
        seqs = [
            "UUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUAAAA",  # 89.7% U -> collapsed, highest score
            "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGAAAA",  # 89.7% G -> collapsed, 2nd highest
            "AUGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAG",  # valid
            "CGUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCU",  # valid
            "UAGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAG",  # valid
        ]
        scores = [10.0, 9.0, 2.0, 1.5, 1.0]
        self.assertTrue(is_candidate_homopolymer_collapsed(seqs[0]))
        self.assertFalse(is_candidate_homopolymer_collapsed(seqs[2]))

        sel_guarded = select_convergent_diverse_panel(seqs, scores, k=3, min_edit_ratio=0.05, filter_collapsed=True)
        self.assertEqual(set(sel_guarded), {2, 3, 4})

        sel_unguarded = select_convergent_diverse_panel(seqs, scores, k=3, min_edit_ratio=0.05, filter_collapsed=False)
        self.assertIn(0, sel_unguarded)

    def test_debiased_portfolio_lambda_src_zero_and_positive(self) -> None:
        seqs = [
            "AUGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAG",
            "GCAUGCAUGCAUGCAUGCAUGCAUGCAUGCAUGCA",
            "CUAGCUAGCUAGCUAGCUAGCUAGCUAGCUAGCUA",
            "UGCAUGCAUGCAUGCAUGCAUGCAUGCAUGCAUGC",
            "ACGUGCAUCGACGUGCAUCGACGUGCAUCGACGUG",
            "UAGCGUAUCGUAGCGUAUCGUAGCGUAUCGUAGCG",
        ]
        n = len(seqs)
        arr = np.linspace(1.0, 2.0, n)
        srcs = ["Base-1", "Base-1", "Base-2", "Base-2", "Base-3", "Base-4"]
        sel_pos, _ = select_debiased_wetlab_portfolio(
            seqs=seqs, s_ll=arr, reg_mult=np.zeros(n), t5_cons=arr,
            cauchy_djs=np.zeros(n), gate_conf=np.zeros(n), s_struct=arr,
            struct_bins=[0, 1, 0, 1, 2, 2], source_groups=srcs, d_epist=0.2,
            k_max=4, lambda_src=0.20,
        )
        sel_zero, _ = select_debiased_wetlab_portfolio(
            seqs=seqs, s_ll=arr, reg_mult=np.zeros(n), t5_cons=arr,
            cauchy_djs=np.zeros(n), gate_conf=np.zeros(n), s_struct=arr,
            struct_bins=[0, 1, 0, 1, 2, 2], source_groups=srcs, d_epist=0.2,
            k_max=4, lambda_src=0.0,
        )
        self.assertEqual(len(sel_pos), 4)
        self.assertEqual(len(sel_zero), 4)
        self.assertEqual(len(set(sel_pos)), 4)
        self.assertEqual(len(set(sel_zero)), 4)

    def test_zero_hardcoded_personal_paths(self) -> None:
        banned = (("LLM_" + "202690515"), "Users\\limik", "OneDrive")
        for sub in ("src", "scripts"):
            for fp in (REPO_ROOT / sub).rglob("*.py"):
                txt = fp.read_text(encoding="utf-8")
                for b in banned:
                    self.assertNotIn(b, txt, f"Hardcoded personal path {b!r} found in {fp}")

    def test_bundled_v220_checkpoints_and_manifest_sha256(self) -> None:
        man = json.loads((REPO_ROOT / "configs/weights_manifest.json").read_text(encoding="utf-8"))
        by_rel = {
            v["relative_path"]: v
            for k, v in man.items()
            if (not k.startswith("_")) and isinstance(v, dict) and "relative_path" in v
        }
        for name in ("recast_rna_panstruct83.pt", "role_moe_no_dg_3x_s11.pt", "dg_role_moe_3x_s11.pt", "meta_icl_3x_s11.pt", "afk_calibration_params.json"):
            p = REPO_ROOT / "checkpoints" / name
            self.assertTrue(p.exists(), f"Missing bundled checkpoint: {p}")
            entry = by_rel[f"checkpoints/{name}"]
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(h, entry["sha256"], f"SHA-256 mismatch for {name}")


if __name__ == "__main__":
    unittest.main()
