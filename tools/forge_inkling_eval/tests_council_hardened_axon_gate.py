import hashlib
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import council_hardened_axon_gate as g


def cert(**over):
    base = dict(format_version=1, target_triple="t", compiler_digest="c", ir_digest="i",
                artifact_or_adapter_digest="a", abi_layout_hash="l", escape_proof_dag_nodes=("n0", "n1"),
                escape_proof_dag_edges=(("n0", "n1"),), capability_mask=0, signer_kid="k", policy_epoch=1,
                min_verifier_version=1, signature_hex="ab")
    base.update(over)
    return g.AxmCertificate(**base)


class TestRegionPromotion(unittest.TestCase):
    def test_valid_param(self):
        ok, msg = g.validate_region_promotion(g.RegionSummary(non_escaping_mask=0b1, param_count=1), 0)
        self.assertTrue(ok)

    def test_param_out_of_bounds(self):
        ok, reason = g.validate_region_promotion(g.RegionSummary(non_escaping_mask=0b11, param_count=1), 1)
        self.assertFalse(ok); self.assertEqual(reason, "param_idx_out_of_bounds")

    def test_negative_param_rejected(self):
        self.assertFalse(g.validate_region_promotion(g.RegionSummary(param_count=2), -1)[0])

    def test_escape_bit_zero_rejected(self):
        ok, reason = g.validate_region_promotion(g.RegionSummary(non_escaping_mask=0, param_count=2), 0)
        self.assertEqual(reason, "param_may_escape")

    def test_aliasing_overflow_rejected(self):
        s = g.RegionSummary(non_escaping_mask=1, param_count=1, aliasing_matrix_overflow=True)
        self.assertEqual(g.validate_region_promotion(s, 0)[1], "aliasing_matrix_overflow")

    def test_aliasing_edge_touching_param_rejected(self):
        s = g.RegionSummary(non_escaping_mask=0b11, param_count=2, aliasing_edges=((0, 1),))
        self.assertEqual(g.validate_region_promotion(s, 1)[1], "param_aliased")

    def test_aliasing_edge_not_touching_param_allowed(self):
        s = g.RegionSummary(non_escaping_mask=0b111, param_count=3, aliasing_edges=((0, 1),))
        self.assertTrue(g.validate_region_promotion(s, 2)[0])

    def test_indirect_call_rejected(self):
        s = g.RegionSummary(non_escaping_mask=1, param_count=1)
        self.assertEqual(g.validate_region_promotion(s, 0, is_indirect_call=True)[1], "indirect_call")

    def test_affine_drop_requires_safe_plan(self):
        s = g.RegionSummary(non_escaping_mask=1, param_count=1, has_affine_drop=True)
        self.assertEqual(g.validate_region_promotion(s, 0)[1], "affine_drop_without_safe_plan")
        s2 = g.RegionSummary(non_escaping_mask=1, param_count=1, has_affine_drop=True, destructor_safe_drop_plan=True)
        self.assertTrue(g.validate_region_promotion(s2, 0)[0])

    def test_effects_rejected(self):
        s = g.RegionSummary(non_escaping_mask=1, param_count=1, effect_mask=g.EFFECT_FFI)
        self.assertFalse(g.validate_region_promotion(s, 0)[0])

    def test_bad_format_version_rejected(self):
        s = g.RegionSummary(non_escaping_mask=1, param_count=1, format_version=99)
        self.assertEqual(g.validate_region_promotion(s, 0)[1], "unsupported_format_version")


class TestCguInvalidator(unittest.TestCase):
    def test_transitive_callers(self):
        inv = g.TransitiveCguInvalidator()
        inv.add_dependency("a", "b"); inv.add_dependency("c", "a"); inv.add_dependency("d", "c")
        inv.set_summary_digest("b", "d1")
        self.assertEqual(inv.invalidated_cgus("b", "d2"), {"a", "c", "d"})

    def test_unchanged_digest_empty(self):
        inv = g.TransitiveCguInvalidator()
        inv.add_dependency("a", "b")
        inv.set_summary_digest("b", "d1")
        self.assertEqual(inv.invalidated_cgus("b", "d1"), set())

    def test_cycle_safe(self):
        inv = g.TransitiveCguInvalidator()
        inv.add_dependency("a", "b"); inv.add_dependency("b", "a")
        inv.set_summary_digest("a", "d1")
        self.assertEqual(inv.invalidated_cgus("a", "d2"), {"b"})

    def test_changed_cgu_not_in_result(self):
        inv = g.TransitiveCguInvalidator()
        inv.add_dependency("a", "b")
        self.assertEqual(inv.invalidated_cgus("b", "d0"), {"a"})


class TestCanonicalTranscript(unittest.TestCase):
    def test_domain_tag_prefix(self):
        self.assertTrue(cert().canonical_transcript().startswith(b"AXM-CERT-v1"))

    def test_length_prefixed_fields(self):
        tr = cert(target_triple="ABC").canonical_transcript()
        self.assertIn(b"\x00\x00\x00\x03ABC", tr)

    def test_deterministic_distinct_inputs_distinct_transcripts(self):
        self.assertNotEqual(cert(ir_digest="x").canonical_transcript(),
                            cert(ir_digest="y").canonical_transcript())

    def test_signature_excluded_from_transcript(self):
        self.assertEqual(cert(signature_hex="00").canonical_transcript(),
                         cert(signature_hex="ff").canonical_transcript())


class TestFuelGate(unittest.TestCase):
    def test_happy_path(self):
        r = g.FuelBoundedVerifyGate().verify(cert(), "a")
        self.assertTrue(r.ok); self.assertGreater(r.fuel_used, 0)

    def test_self_modifying_gate_patch_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate().verify(cert(), "a", True).reason, "self_modifying_gate_patch")

    def test_artifact_mismatch_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate().verify(cert(), "zzz").reason, "artifact_digest_mismatch")

    def test_revoked_kid_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate(revoked_kids=frozenset({"k"})).verify(cert(), "a").reason, "revoked_signer")

    def test_stale_policy_epoch_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate(min_policy_epoch=5).verify(cert(), "a").reason, "stale_policy_epoch")

    def test_verifier_too_old_rejected(self):
        gate = g.FuelBoundedVerifyGate(verifier_version=1)
        self.assertEqual(gate.verify(cert(min_verifier_version=2), "a").reason, "verifier_too_old")

    def test_uncertified_ffi_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate().verify(cert(capability_mask=1), "a").reason, "uncertified_ffi_capability")

    def test_trusted_ffi_allowed(self):
        r = g.FuelBoundedVerifyGate().verify(cert(capability_mask=1), "a", trusted_ffi=True)
        self.assertTrue(r.ok)

    def test_fuel_exhaustion_rejected(self):
        gate = g.FuelBoundedVerifyGate(max_fuel_steps=1)
        self.assertEqual(gate.verify(cert(), "a").reason, "fuel_exhausted")

    def test_cyclic_dag_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate().verify(cert(escape_proof_dag_edges=(("n0", "n1"), ("n1", "n0"))), "a").reason,
                         "cyclic_escape_proof_dag")

    def test_dangling_edge_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate().verify(cert(escape_proof_dag_edges=(("n0", "ghost"),)), "a").reason,
                         "dangling_dag_edge")

    def test_duplicate_nodes_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate().verify(cert(escape_proof_dag_nodes=("n0", "n0")), "a").reason,
                         "duplicate_dag_node")

    def test_malformed_signature_rejected(self):
        self.assertEqual(g.FuelBoundedVerifyGate().verify(cert(signature_hex="zz"), "a").reason, "malformed_signature")

    def test_empty_dag_ok(self):
        self.assertTrue(g.FuelBoundedVerifyGate().verify(cert(escape_proof_dag_nodes=(), escape_proof_dag_edges=()), "a").ok)


class TestQuarantineQueue(unittest.TestCase):
    def test_stage_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            q = g.QuarantinedDpoStagingQueue(os.path.join(d, "s.jsonl"))
            self.assertTrue(q.stage({"a": 1}, "1"))
            self.assertFalse(q.stage({"a": 1}, "1"))

    def test_promote_requires_approval_or_audit(self):
        with tempfile.TemporaryDirectory() as d:
            q = g.QuarantinedDpoStagingQueue(os.path.join(d, "s.jsonl"))
            q.stage({"a": 1}, "1")
            self.assertEqual(q.promote_verified_to_dpo(os.path.join(d, "o.jsonl")), 0)
            h = g.counterexample_hash({"a": 1})
            self.assertEqual(q.promote_verified_to_dpo(os.path.join(d, "o.jsonl"), {h}), 1)

    def test_audited_item_promotes_without_hash(self):
        with tempfile.TemporaryDirectory() as d:
            q = g.QuarantinedDpoStagingQueue(os.path.join(d, "s.jsonl"))
            q.stage({"a": 1, "audited": True}, "1")
            self.assertEqual(q.promote_verified_to_dpo(os.path.join(d, "o.jsonl")), 1)

    def test_promoted_items_removed_from_staging(self):
        with tempfile.TemporaryDirectory() as d:
            q = g.QuarantinedDpoStagingQueue(os.path.join(d, "s.jsonl"))
            q.stage({"a": 1, "audited": True}, "1")
            q.promote_verified_to_dpo(os.path.join(d, "o.jsonl"))
            with open(q.staging_path) as fh:
                self.assertEqual([l for l in fh.read().splitlines() if l.strip()], [])


if __name__ == "__main__":
    unittest.main()
