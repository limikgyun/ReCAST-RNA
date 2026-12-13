"""Unit tests for ReCAST-RNA zero-initialized trust-region residual adapter invariants, terminal trajectory-stability reranking, and HitRate@K / Precision@K evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import unittest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recast_rna import (
    EqualNFEController,
    NonMonotonicRemaskingGate,
    TrustResidualAdapter,
    evaluate_k_panel,
    score_trajectory_convergence,
    select_convergent_diverse_panel,
)


class TestTrajectoryAndTrustRegion(unittest.TestCase):
    def test_trust_residual_exact_invariants(self) -> None:
        torch.manual_seed(7)
        adapter = TrustResidualAdapter(hidden_dim=16, num_groups=2, bottleneck_dim=12, alpha_max=0.5)
        h = torch.randn(4, 10, 16)
        c = torch.randn(4, 10, 16)
        p = torch.randn(4, 16)
        phi = torch.abs(torch.randn(4, 10, 8)) * 0.02
        mask = torch.zeros(4, 10, dtype=torch.bool)
        mask[:, 2:5] = True

        out0 = adapter(h, phi, prot_ctx=c, prot_summary=p, active_mask=mask)
        self.assertEqual(float((out0 - h).abs().max().item()), 0.0)

        nn.init.normal_(adapter.w_up.weight, std=0.5)
        adapter.set_protein_standardization(mean=torch.randn(16), std=torch.rand(16) + 0.2)

        out_tr = adapter(h, phi, prot_ctx=c, prot_summary=p, active_mask=mask)
        self.assertEqual(float((out_tr[~mask] - h[~mask]).abs().max().item()), 0.0)
        self.assertGreater(float((out_tr[mask] - h[mask]).abs().max().item()), 1e-4)

        phi_zero = torch.zeros_like(phi)
        out_memless = adapter(h, phi_zero, prot_ctx=c, prot_summary=p, active_mask=mask)
        self.assertEqual(float((out_memless - h).abs().max().item()), 0.0)
        self.assertLessEqual(float((out_tr - h).abs().max().item()), 0.5 + 1e-6)

    def test_equal_nfe_and_oracle_free_ranking(self) -> None:
        torch.manual_seed(19)
        bsz, seq_len, p_len, dim = 12, 16, 20, 16
        proj = nn.Linear(dim, 4)
        emb = nn.Embedding(5, dim)
        p_bank = torch.randn(1, p_len, dim)

        adapter = TrustResidualAdapter(hidden_dim=dim, num_groups=2, bottleneck_dim=8, alpha_max=0.4)
        nn.init.normal_(adapter.w_up.weight, std=0.3)
        gate = NonMonotonicRemaskingGate(hidden_dim=dim, num_groups=2, gate_hidden_dim=16)

        def step_fn(toks, phi_opt, active_mask=None, memory=None, next_step_t=1):
            b = toks.shape[0]
            h = emb(toks)
            q = h.view(b, seq_len, 2, dim // 2).permute(0, 2, 1, 3)
            k = p_bank.expand(b, -1, -1).view(b, p_len, 2, dim // 2).permute(0, 2, 3, 1)
            attn = torch.softmax((q @ k) / 2.0, dim=-1)
            ctx = attn.mean(dim=1) @ p_bank.expand(b, -1, -1)
            p_sum = p_bank.mean(dim=1).expand(b, -1)
            if phi_opt is not None:
                live_phi = memory.peek_features(attn, step_t=next_step_t).phi if memory is not None else phi_opt
                h = adapter(h, live_phi, prot_ctx=ctx, prot_summary=p_sum, active_mask=active_mask)
            return proj(h), h, attn

        ctrl = EqualNFEController(mask_token_id=4, vocab_size=4, total_nfe=4, review_steps=3, remask_budget_per_step=2, gate_threshold=0.3)
        init_toks = torch.randint(0, 4, (bsz, seq_len))
        tr_mem = ctrl.run("memoryless_review", step_fn, bsz, seq_len, torch.device("cpu"), gate=gate, residual_adapter=adapter, initial_complete_tokens=init_toks)
        tr_trj = ctrl.run("trajectory_review", step_fn, bsz, seq_len, torch.device("cpu"), gate=gate, residual_adapter=adapter, initial_complete_tokens=init_toks)
        self.assertEqual(tr_mem.nfe, 4)
        self.assertEqual(tr_trj.nfe, 4)

        c_scores = score_trajectory_convergence(tr_trj)
        self.assertEqual(c_scores.shape, (bsz,))
        idx2base = {0: "A", 1: "C", 2: "G", 3: "U"}
        seqs = ["".join(idx2base[int(x)] for x in row.tolist()) for row in tr_trj.tokens]
        picked = select_convergent_diverse_panel(seqs, c_scores.tolist(), k=5, min_edit_ratio=0.2)
        self.assertEqual(len(picked), 5)
        self.assertEqual(len(set(picked)), 5)

        panel_rep = evaluate_k_panel(seqs, c_scores.tolist(), hit_threshold=0.0, ks=(5, 10))
        self.assertIn("precision_at_k", panel_rep[10])
        self.assertEqual(panel_rep[10]["precision_at_k"], panel_rep[10]["hit_rate_at_k"])

    def test_verify_audit_rejects_empty_or_incomplete_csv(self) -> None:
        from recast_rna.cli import _cmd_verify_audit

        with tempfile.TemporaryDirectory() as td:
            empty_csv = Path(td) / "empty.csv"
            empty_csv.write_text(
                "construct_id,species,uniprot_id,method,rna_sequence,oracle_seed11,oracle_seed22,oracle_seed33,"
                "oracle_ensemble_mean,hit_threshold,raw_threshold_pass,homopolymer_collapse_flag_ge55pct,"
                "in_panel_K10,in_panel_K25,in_panel_K50,in_panel_K100\n",
                encoding="utf-8",
            )
            rc = _cmd_verify_audit(argparse.Namespace(csv=str(empty_csv)))
            self.assertEqual(rc, 1)

    def test_verify_audit_rejects_tampered_values(self) -> None:
        import csv
        from recast_rna.cli import _cmd_verify_audit

        orig_csv = ROOT / "audit_records" / "candidate_level_predictions_7targets.csv"
        with orig_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            orig_rows = list(reader)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Untouched copy must pass (rc == 0)
            clean_csv = td_path / "clean.csv"
            with clean_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(orig_rows)
            self.assertEqual(_cmd_verify_audit(argparse.Namespace(csv=str(clean_csv))), 0)

            # Tampered oracle_ensemble_mean (+0.5) must fail (rc == 1)
            bad_mean_rows = [dict(r) for r in orig_rows]
            bad_mean_rows[0]["oracle_ensemble_mean"] = f"{float(bad_mean_rows[0]['oracle_ensemble_mean']) + 0.5:.4f}"
            bad_mean_csv = td_path / "tampered_mean.csv"
            with bad_mean_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(bad_mean_rows)
            self.assertEqual(_cmd_verify_audit(argparse.Namespace(csv=str(bad_mean_csv))), 1)

            # Tampered raw_threshold_pass flag (0 <-> 1) must fail (rc == 1)
            bad_flag_rows = [dict(r) for r in orig_rows]
            bad_flag_rows[0]["raw_threshold_pass"] = "0" if int(bad_flag_rows[0]["raw_threshold_pass"]) == 1 else "1"
            bad_flag_csv = td_path / "tampered_flag.csv"
            with bad_flag_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(bad_flag_rows)
            self.assertEqual(_cmd_verify_audit(argparse.Namespace(csv=str(bad_flag_csv))), 1)


if __name__ == "__main__":
    unittest.main()
