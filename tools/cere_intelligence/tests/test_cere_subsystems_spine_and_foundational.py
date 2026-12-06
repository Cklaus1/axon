"""Tests for the CERE Portable Intelligence Spine and the four foundational subsystems.

Deterministic, ``tmp_path``-isolated; never contacts production GPU 1 (``:18307``) or reads the live
telemetry baseline. Prod identifiers appear only as *negative* inputs to the fail-closed guards.
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.cere_intelligence import subsystems as subs  # noqa: E402
from tools.cere_intelligence.subsystems import concepts as cn  # noqa: E402
from tools.cere_intelligence.subsystems import multimodal as mm  # noqa: E402
from tools.cere_intelligence.subsystems import representation as rp  # noqa: E402
from tools.cere_intelligence.subsystems import semantics as sm  # noqa: E402
from tools.cere_intelligence.subsystems import spine as sp  # noqa: E402

PROD_PORT_TEXT = str(sp.PROD_PORT)  # 18307 - never used as a live endpoint here
ET_OFFSET_RE = re.compile(r"[+-]0[45]:00$")


def assert_et(ts: str) -> None:
    assert not ts.endswith("Z")
    assert ET_OFFSET_RE.search(ts), ts
    sp.ensure_et_timestamp(ts)


def make_asset(
    name: str = "a1", family: str = "conceptual", *, status: str = "behavioral_observed", score: float = 0.5,
    payload: dict | None = None, provenance: dict | None = None, asset_id: str | None = None,
) -> sp.PortableIntelligenceAsset:
    return sp.build_asset(
        family=family, name=name, asset_id=asset_id or f"id-{name}", payload=payload or {"k": 1},
        causal_evidence_status=status, transfer_score=score, donor_provenance=provenance or {"donor": "toy"},
    )


# ---------------------------------------------------------------------------
# Families / layers / ET helpers
# ---------------------------------------------------------------------------

EXPECTED_FAMILIES = (
    "conceptual", "semantic", "representation", "multimodal", "knowledge", "procedural", "experiential",
    "mathematical", "reasoning", "world_modeling", "spatiotemporal", "abstraction", "intuition", "creativity",
    "learning", "social", "metacognition", "internal_control", "evaluation", "alignment",
)


def test_five_layers_exact():
    assert sp.INTELLIGENCE_LAYERS == ("knowledge", "computation", "cognition", "control", "learning")
    assert [l.value for l in sp.IntelligenceLayer] == list(sp.INTELLIGENCE_LAYERS)
    assert all(isinstance(l, str) for l in sp.IntelligenceLayer)


def test_twenty_families_exact_and_unique():
    assert sp.INTELLIGENCE_FAMILIES == EXPECTED_FAMILIES
    assert len(set(sp.INTELLIGENCE_FAMILIES)) == 20
    assert {f.value for f in sp.IntelligenceFamily} == set(EXPECTED_FAMILIES)


def test_family_layer_mapping_is_total_and_every_layer_used():
    assert set(sp.FAMILY_TO_LAYER) == set(sp.INTELLIGENCE_FAMILIES)
    assert set(sp.FAMILY_TO_LAYER.values()) == set(sp.INTELLIGENCE_LAYERS)
    for fam in ("conceptual", "semantic", "representation", "multimodal"):
        assert sp.FAMILY_TO_LAYER[fam] == "knowledge"
    with pytest.raises(TypeError):
        sp.FAMILY_TO_LAYER["conceptual"] = "control"  # type: ignore[index]


def test_et_helpers():
    now = sp.now_et_iso()
    assert_et(now)
    assert sp.ET_ZONE.key == "America/New_York"
    assert sp.ensure_et_timestamp("2026-01-15T10:00:00-05:00")
    assert sp.ensure_et_timestamp("2026-07-15T10:00:00-04:00")
    for bad in ("2026-07-15T10:00:00-05:00", "2026-01-15T10:00:00Z", "2026-01-15T10:00:00+00:00",
                "2026-01-15T10:00:00", "not-a-time", ""):
        with pytest.raises(ValueError):
            sp.ensure_et_timestamp(bad)
    assert datetime.fromisoformat(now).utcoffset() is not None


# ---------------------------------------------------------------------------
# Prod guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("endpoint", [
    "http://localhost:18307", "https://gpu1.internal:18307/v1/chat/completions", "127.0.0.1:18307",
    "[::1]:18307", "http://[::1]:18307/health", ":18307", 18307, "cere-t4.service",
    "systemctl restart cere-t4.service", "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",
    "axon_tools_perf_baseline.json", "http://host:018307/x", "http%3A%2F%2Fhost%3A18307",
])
def test_prod_endpoint_blocked(endpoint):
    with pytest.raises(sp.ProdEndpointBlockedError):
        sp.assert_not_prod_endpoint(endpoint)


def test_prod_error_is_permission_error_and_safe_endpoints_pass():
    assert issubclass(sp.ProdEndpointBlockedError, PermissionError)
    for ok in (None, 8080, 18308, "http://localhost:18308", "127.0.0.1:8000", "http://x:1830", "id-183070"):
        sp.assert_not_prod_endpoint(ok)
    assert sp.PROD_PORT == 18307
    assert sp.BLOCKED_PROD_IDENTIFIERS == ("cere-t4.service", "axon_tools_perf_baseline.json")


def test_safe_metadata_recursive_scan():
    sp.assert_safe_metadata({"a": [1, 2, {"b": "fine", "port": 8000}], "n": 18308})
    for bad in (
        {"a": {"b": ["http://h:18307/x"]}},
        {"endpoint": 18307},
        {"nested": [{"unit": "cere-t4.service"}]},
        {"path": "/x/axon_tools_perf_baseline.json"},
        {"cmd": "curl localhost:18307"},
        {"axon_tools_perf_baseline.json": 1},
    ):
        with pytest.raises(sp.ProdEndpointBlockedError):
            sp.assert_safe_metadata(bad)
    sp.assert_safe_metadata({"samples": 18307})  # a plain number is not an endpoint


def test_provenance_registry_and_asset_block_prod():
    with pytest.raises(sp.ProdEndpointBlockedError):
        make_asset(provenance={"served_from": "http://gpu1:18307"})
    reg = sp.UniversalIntelligenceRegistry()
    with pytest.raises(sp.ProdEndpointBlockedError):
        reg.register(make_asset(), endpoint="http://localhost:18307")
    with pytest.raises(sp.ProdEndpointBlockedError):
        reg.register(make_asset(), endpoint=18307)
    assert len(reg) == 0


# ---------------------------------------------------------------------------
# Asset ABI + registry
# ---------------------------------------------------------------------------

def test_asset_fields_and_enums():
    names = [f for f in sp.PortableIntelligenceAsset.__dataclass_fields__]
    assert names == ["asset_id", "family", "layer", "name", "version", "portability", "input_schema",
                     "output_schema", "preconditions", "donor_provenance", "causal_evidence_status",
                     "transfer_score", "compute_cost_usd", "sha256_digest", "created_at_et", "payload"]
    assert [p.value for p in sp.PortabilityTier] == ["universal", "adapted", "neural"]
    assert [c.value for c in sp.CausalEvidenceStatus] == [
        "static_clue", "behavioral_observed", "causally_verified", "rejected"]


def test_asset_validation_rules():
    a = make_asset()
    assert a.layer == sp.IntelligenceLayer.knowledge and a.family == sp.IntelligenceFamily.conceptual
    assert_et(a.created_at_et)
    base = a.to_dict()

    def mutate(**kw):
        d = {**base, **kw}
        d.pop("sha256_digest")
        return sp.PortableIntelligenceAsset.from_dict(d, verify=False)

    with pytest.raises(ValueError):
        mutate(family="telepathy")
    with pytest.raises(ValueError):
        mutate(layer="mystery")
    with pytest.raises(ValueError):  # family/layer mismatch is enforced
        mutate(layer="control")
    with pytest.raises(ValueError):
        mutate(portability="quantum")
    with pytest.raises(ValueError):
        mutate(causal_evidence_status="vibes")
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mutate(transfer_score=bad)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mutate(compute_cost_usd=bad)
    with pytest.raises(ValueError):
        mutate(created_at_et="2026-01-15T10:00:00Z")


def test_asset_digest_deterministic_and_excludes_timestamp():
    a, b = make_asset(), make_asset()
    b.created_at_et = "2020-01-15T10:00:00-05:00"
    assert a.sha256_digest == b.sha256_digest and len(a.sha256_digest) == 64
    assert a.compute_sha256() == a.sha256_digest and a.verify_integrity()
    assert make_asset(payload={"k": 2}).sha256_digest != a.sha256_digest
    assert make_asset(payload={"b": 1, "a": 2}).sha256_digest == make_asset(payload={"a": 2, "b": 1}).sha256_digest


def test_asset_roundtrip_and_tamper_detection():
    a = make_asset()
    rt = sp.PortableIntelligenceAsset.from_dict(json.loads(json.dumps(a.to_dict())))
    assert rt == a and rt.verify_integrity()
    d = a.to_dict()
    d["transfer_score"] = 0.99
    with pytest.raises(sp.AssetIntegrityError):
        sp.PortableIntelligenceAsset.from_dict(d)
    a.payload["k"] = 999
    assert not a.verify_integrity()
    with pytest.raises(ValueError):
        sp.PortableIntelligenceAsset.from_dict({"asset_id": "x"})


def test_registry_crud_query_and_digest():
    reg = sp.UniversalIntelligenceRegistry()
    a1 = make_asset("a1", "conceptual", score=0.9)
    a2 = make_asset("a2", "mathematical", status="causally_verified", score=0.4)
    a3 = sp.build_asset(family="semantic", name="a3", payload={"z": 1}, portability="universal", transfer_score=0.7)
    for a in (a2, a1, a3):
        reg.register(a)
    assert len(reg) == 3 and "id-a1" in reg
    assert reg.get("id-a1").sha256_digest == a1.sha256_digest
    assert [x.asset_id for x in reg.list_assets()] == sorted(x.asset_id for x in reg.list_assets())
    assert [x.name for x in reg.query(family="mathematical")] == ["a2"]
    assert {x.name for x in reg.query(layer="knowledge")} == {"a1", "a3"}
    assert [x.name for x in reg.query(portability="universal")] == ["a3"]
    assert [x.name for x in reg.query(causal_evidence_status="causally_verified")] == ["a2"]
    assert {x.name for x in reg.query(min_transfer_score=0.7)} == {"a1", "a3"}
    assert reg.query(family="conceptual", min_transfer_score=0.95) == []
    reg2 = sp.UniversalIntelligenceRegistry()
    for a in (a1, a2, a3):
        reg2.register(a)
    assert reg.registry_digest() == reg2.registry_digest() and len(reg.registry_digest()) == 64
    with pytest.raises(KeyError):
        reg.get("missing")
    reg.register(a1)  # idempotent
    assert len(reg) == 3
    with pytest.raises(ValueError):
        reg.register(sp.build_asset(family="conceptual", name="a1", asset_id="id-a1", payload={"other": 1}))
    s = reg.summary()
    assert s["asset_count"] == 3 and s["by_layer"]["knowledge"] == 2
    assert_et(s["generated_at_et"])


def test_registry_rejects_rejected_and_tampered_assets():
    reg = sp.UniversalIntelligenceRegistry()
    bad = make_asset("rej", status="rejected")
    with pytest.raises(sp.RejectedAssetError):
        reg.register(bad)
    reg.register(bad, allow_rejected=True)
    assert len(reg) == 1
    tampered = make_asset("t")
    tampered.transfer_score = 0.01
    with pytest.raises(sp.AssetIntegrityError):
        reg.register(tampered)


def test_registry_save_load_roundtrip_and_fail_closed(tmp_path):
    reg = sp.UniversalIntelligenceRegistry()
    reg.register(make_asset("a1"))
    reg.register(make_asset("a2", "alignment", status="static_clue"))
    path = reg.save_json(tmp_path / "reg.json")
    loaded = sp.UniversalIntelligenceRegistry.load_json(path)
    assert loaded.registry_digest() == reg.registry_digest() and len(loaded) == 2
    doc = json.loads(path.read_text())
    assert_et(doc["saved_at_et"])
    # tampered asset content
    doc["assets"][0]["transfer_score"] = 0.123
    (tmp_path / "t1.json").write_text(json.dumps(doc))
    with pytest.raises(sp.AssetIntegrityError):
        sp.UniversalIntelligenceRegistry.load_json(tmp_path / "t1.json")
    # dropped asset -> registry digest mismatch
    doc = json.loads(path.read_text())
    doc["assets"].pop()
    (tmp_path / "t2.json").write_text(json.dumps(doc))
    with pytest.raises(sp.AssetIntegrityError):
        sp.UniversalIntelligenceRegistry.load_json(tmp_path / "t2.json")
    # blocked prod metadata smuggled into the file
    doc = json.loads(path.read_text())
    doc["assets"][0]["donor_provenance"] = {"src": "http://gpu1:" + PROD_PORT_TEXT}
    (tmp_path / "t3.json").write_text(json.dumps(doc))
    with pytest.raises(sp.ProdEndpointBlockedError):
        sp.UniversalIntelligenceRegistry.load_json(tmp_path / "t3.json")
    with pytest.raises(sp.ProdEndpointBlockedError):
        reg.save_json(tmp_path / "axon_tools_perf_baseline.json")


# ---------------------------------------------------------------------------
# Fingerprint + donor comparison
# ---------------------------------------------------------------------------

def fp(model_id: str, strengths: dict[str, float], base: float = 0.2, **kw) -> sp.ModelIntelligenceFingerprint:
    scores = {f: base for f in sp.INTELLIGENCE_FAMILIES}
    scores.update(strengths)
    return sp.ModelIntelligenceFingerprint.from_scores(model_id, "dense", 70.0, scores, **kw)


def test_fingerprint_covers_20_families_x_12_metrics():
    f = fp("m", {})
    assert list(f.profiles) == list(sp.INTELLIGENCE_FAMILIES)
    assert len(sp.PROFILE_METRICS) == 12
    for prof in f.profiles.values():
        d = prof.to_dict()
        assert set(d) == set(sp.PROFILE_METRICS)
        assert isinstance(prof.causal_evidence, sp.CausalEvidenceStatus)
    assert_et(f.profiled_at_et) and f.verify_integrity()
    avgs = f.layer_averages()
    assert set(avgs) == set(sp.INTELLIGENCE_LAYERS) and all(math.isclose(v, 0.2) for v in avgs.values())


def test_fingerprint_validation():
    scores = {f: 0.5 for f in sp.INTELLIGENCE_FAMILIES}
    del scores["alignment"]
    with pytest.raises(ValueError):
        sp.ModelIntelligenceFingerprint.from_scores("m", "a", 1.0, scores)
    full = {f: 0.5 for f in sp.INTELLIGENCE_FAMILIES}
    with pytest.raises(ValueError):
        sp.ModelIntelligenceFingerprint.from_scores("m", "a", 1.0, {**full, "alignment": {"capability_strength": 1.5}})
    with pytest.raises(ValueError):
        sp.ModelIntelligenceFingerprint.from_scores("m", "a", 1.0, {**full, "alignment": {"capability_strength": 0.5, "bogus": 1}})
    with pytest.raises(ValueError):
        sp.ModelIntelligenceFingerprint.from_scores("m", "a", 1.0, {**full, "alignment": {"capability_strength": 0.5, "runtime_cost": -1}})
    with pytest.raises(ValueError):
        sp.ModelIntelligenceFingerprint.from_scores("m", "a", 1.0, {**full, "telepathy": 0.5})
    with pytest.raises(ValueError):
        sp.ModelIntelligenceFingerprint.from_scores("m", "a", 0.0, full)


def test_extraction_priority_uses_strength_and_extractability():
    f = fp("m", {"reasoning": {"capability_strength": 0.9, "extractability": 0.9, "transferability": 0.9,
                               "causal_evidence": "causally_verified", "interference_risk": 0.0},
                 "social": {"capability_strength": 0.9, "extractability": 0.1}})
    prio = f.extraction_priority()
    assert len(prio) == 20 and prio[0][0] == "reasoning"
    scores = dict(prio)
    assert scores["reasoning"] > scores["social"] > 0


def test_donor_marginal_gain_complementary_vs_redundant():
    target = fp("target", {}, base=0.2)
    math_fams = {"mathematical": 0.9, "reasoning": 0.9, "procedural": 0.9}
    soc_fams = {"social": 0.9, "creativity": 0.9, "alignment": 0.9}
    d_math = fp("math", math_fams)
    d_math_clone = fp("math_clone", {k: v - 0.01 for k, v in math_fams.items()})
    d_social = fp("social", soc_fams)
    rep = sp.compare_donor_fingerprints(target, [d_math, d_math_clone, d_social])
    assert rep.acquisition_order[-1] == "math_clone"  # the redundant donor is acquired last
    clone = rep.gains["math_clone"]
    social = rep.gains["social"]
    # standalone gains look equally attractive...
    assert clone.standalone_gain == pytest.approx(3 * 0.69) and social.standalone_gain == pytest.approx(3 * 0.7)
    # ...but the greedy frontier reveals that the clone is redundant.
    assert clone.marginal_gain == pytest.approx(0.0, abs=1e-9)
    assert social.marginal_gain > 2.0
    assert set(rep.acquisition_order[:2]) == {"social", "math"} and rep.gains["math"].marginal_gain > 2.0
    assert rep.best_donor_by_family["mathematical"] == "math"
    assert rep.best_donor_by_family["social"] == "social"
    assert rep.best_donor_by_family["knowledge"] is None
    assert rep.total_frontier_gain == pytest.approx(6 * 0.7)
    assert set(rep.frontier) == set(sp.INTELLIGENCE_FAMILIES)
    assert_et(rep.generated_at_et) and len(rep.sha256_digest) == 64


def test_donor_report_is_risk_adjusted_and_deterministic():
    target = fp("t", {})
    risky = fp("risky", {"reasoning": {"capability_strength": 0.9, "extractability": 0.9, "transferability": 0.9,
                                        "interference_risk": 0.9, "causal_evidence": "static_clue"}})
    clean = fp("clean", {"reasoning": {"capability_strength": 0.8, "extractability": 0.9, "transferability": 0.9,
                                        "interference_risk": 0.0, "causal_evidence": "causally_verified"}})
    r1 = sp.compare_donor_fingerprints(target, [risky, clean])
    r2 = sp.compare_donor_fingerprints(target, [clean, risky])
    assert r1.gains["risky"].standalone_gain > r1.gains["clean"].standalone_gain
    assert r1.gains["clean"].standalone_value > r1.gains["risky"].standalone_value
    assert r1.acquisition_order[0] == "clean" == r2.acquisition_order[0]
    assert r1.sha256_digest == r2.sha256_digest
    with pytest.raises(ValueError):
        sp.compare_donor_fingerprints(target, [clean, clean])
    with pytest.raises(ValueError):
        sp.compare_donor_fingerprints(target, [target])
    assert sp.compare_donor_fingerprints(target, []).acquisition_order == ()


# ---------------------------------------------------------------------------
# Extraction engine
# ---------------------------------------------------------------------------

def request(**kw) -> sp.ExtractionRequest:
    base = dict(asset_id="ext-1", family="mathematical", name="gcd-circuit", payload={"circuit": [1, 2]},
                donor_provenance={"donor": "toy-70b"}, transfer_score=0.6)
    base.update(kw)
    return sp.ExtractionRequest(**base)


def ok(**kw):
    return lambda ctx: sp.StageOutcome(passed=True, **kw)


ALL_PASS = {s: ok() for s in sp.EXTRACTION_STAGES[:-1]}
ALL_PASS["causal_intervene"] = ok(causal_effect_size=0.4)


def test_pipeline_constants():
    assert sp.EXTRACTION_STAGES == ("static_weight_analyze", "checkpoint_diff", "activation_probe", "feature_discover",
                                    "cross_model_align", "causal_intervene", "verify", "register")
    assert sp.STATIC_STAGES == {"static_weight_analyze", "checkpoint_diff"}
    assert sp.BEHAVIORAL_STAGES == {"activation_probe", "feature_discover", "cross_model_align"}
    assert sp.CAUSAL_STAGES == {"causal_intervene", "verify"}
    assert sp.STATIC_STAGES | sp.BEHAVIORAL_STAGES | sp.CAUSAL_STAGES | {"register"} == set(sp.EXTRACTION_STAGES)


def test_full_live_pipeline_reaches_causally_verified_and_registers():
    reg = sp.UniversalIntelligenceRegistry()
    rep = sp.CommonExtractionEngine(ALL_PASS).run(request(), live_execution=True, registry=reg)
    assert [r.stage for r in rep.stage_records] == list(sp.EXTRACTION_STAGES)
    assert all(r.status == "executed" for r in rep.stage_records)
    assert rep.final_evidence_status == sp.CausalEvidenceStatus.causally_verified
    assert rep.registered and rep.asset is not None and rep.asset.verify_integrity()
    assert rep.asset.causal_evidence_status == sp.CausalEvidenceStatus.causally_verified
    assert reg.get("ext-1").layer == sp.IntelligenceLayer.computation
    assert rep.violations == [] and rep.requires_live_execution == []
    assert_et(rep.created_at_et) and len(rep.sha256_digest) == 64


def test_static_only_ceiling_is_static_clue():
    reg = sp.UniversalIntelligenceRegistry()
    eng = sp.CommonExtractionEngine(ALL_PASS, require_causal_verification=False)
    rep = eng.run(request(), live_execution=False, registry=reg)
    assert rep.final_evidence_status == sp.CausalEvidenceStatus.static_clue
    assert rep.proven_by_static_only == ["static_weight_analyze", "checkpoint_diff"]
    assert set(rep.requires_live_execution) == (sp.BEHAVIORAL_STAGES | sp.CAUSAL_STAGES)
    for stage in sp.BEHAVIORAL_STAGES | sp.CAUSAL_STAGES:
        assert rep.record(stage).status == "blocked"
    assert rep.asset.causal_evidence_status == sp.CausalEvidenceStatus.static_clue


def test_max_stage_stops_after_checkpoint_diff():
    calls = []
    handlers = {s: (lambda ctx, s=s: calls.append(s) or sp.StageOutcome()) for s in sp.EXTRACTION_STAGES[:-1]}
    rep = sp.CommonExtractionEngine(handlers).run(request(), live_execution=True, max_stage="checkpoint_diff")
    assert calls == ["static_weight_analyze", "checkpoint_diff"]
    assert rep.final_evidence_status == sp.CausalEvidenceStatus.static_clue
    assert rep.record("activation_probe").reason == "beyond_max_stage"
    assert not rep.registered
    with pytest.raises(ValueError):
        sp.CommonExtractionEngine().run(request(), max_stage="nonsense")


def test_behavioral_ceiling_without_causal_stages():
    handlers = {k: v for k, v in ALL_PASS.items() if k not in ("causal_intervene", "verify")}
    rep = sp.CommonExtractionEngine(handlers).run(request(), live_execution=True)
    assert rep.final_evidence_status == sp.CausalEvidenceStatus.behavioral_observed
    assert rep.record("causal_intervene").status in ("skipped", "blocked")
    assert not rep.registered and rep.registration_blocked_reason == "causal_verification_required"
    soft = sp.CommonExtractionEngine(handlers, require_causal_verification=False).run(request(), live_execution=True)
    assert soft.registered and soft.asset.causal_evidence_status == sp.CausalEvidenceStatus.behavioral_observed


def test_causal_needs_effect_size_and_verify():
    weak = dict(ALL_PASS, causal_intervene=ok(causal_effect_size=0.01))
    rep = sp.CommonExtractionEngine(weak, min_effect_size=0.05).run(request(), live_execution=True)
    assert rep.record("causal_intervene").reason == "effect_size_below_threshold"
    assert rep.final_evidence_status == sp.CausalEvidenceStatus.behavioral_observed and not rep.registered
    missing = dict(ALL_PASS, causal_intervene=ok())
    assert sp.CommonExtractionEngine(missing).run(request(), live_execution=True).final_evidence_status \
        == sp.CausalEvidenceStatus.behavioral_observed


def test_failed_verify_rejects_and_blocks_registration():
    reg = sp.UniversalIntelligenceRegistry()
    handlers = dict(ALL_PASS, verify=lambda ctx: sp.StageOutcome(passed=False, notes="holdout_regression"))
    rep = sp.CommonExtractionEngine(handlers).run(request(), live_execution=True, registry=reg)
    assert rep.final_evidence_status == sp.CausalEvidenceStatus.rejected
    assert rep.record("verify").status == "failed"
    assert rep.record("register").status == "blocked" and not rep.registered and rep.asset is None
    assert len(reg) == 0 and rep.registration_blocked_reason == "evidence_rejected"


def test_handler_claiming_causal_from_static_is_clamped_and_logged():
    handlers = {"static_weight_analyze": ok(claimed_status="causally_verified")}
    rep = sp.CommonExtractionEngine(handlers, require_causal_verification=False).run(request(), live_execution=False)
    assert rep.final_evidence_status == sp.CausalEvidenceStatus.static_clue
    assert rep.violations and rep.violations[0]["kind"] == "causal_gating_violation"
    assert rep.violations[0]["stage"] == "static_weight_analyze" and rep.violations[0]["clamped_to"] == "static_clue"
    assert rep.asset.causal_evidence_status == sp.CausalEvidenceStatus.static_clue
    beh = dict(ALL_PASS, activation_probe=ok(claimed_status="causally_verified"))
    beh.pop("causal_intervene")
    rep2 = sp.CommonExtractionEngine(beh).run(request(), live_execution=True)
    assert rep2.final_evidence_status == sp.CausalEvidenceStatus.behavioral_observed
    assert rep2.violations[0]["clamped_to"] == "behavioral_observed"
    # a verify handler cannot skip the live check either
    rep3 = sp.CommonExtractionEngine({"verify": ok()}).run(request(), live_execution=False)
    assert rep3.final_evidence_status == sp.CausalEvidenceStatus.static_clue
    assert rep3.record("verify").status == "blocked"


def test_handler_exception_fails_closed_and_prod_in_evidence_blocked():
    def boom(ctx):
        raise RuntimeError("nope")

    rep = sp.CommonExtractionEngine({"static_weight_analyze": boom}).run(request(), live_execution=True)
    assert rep.record("static_weight_analyze").status == "failed"
    assert rep.record("checkpoint_diff").reason.startswith("upstream_failure")
    leaky = {"static_weight_analyze": ok(evidence={"served": "http://gpu1:" + PROD_PORT_TEXT})}
    with pytest.raises(sp.ProdEndpointBlockedError):
        sp.CommonExtractionEngine(leaky).run(request(), live_execution=True)


def test_engine_blocks_prod_endpoint_before_any_stage():
    calls = []
    eng = sp.CommonExtractionEngine({"static_weight_analyze": lambda ctx: calls.append(1) or sp.StageOutcome()})
    for ep in ("http://localhost:" + PROD_PORT_TEXT, sp.PROD_PORT, "cere-t4.service"):
        with pytest.raises(sp.ProdEndpointBlockedError):
            eng.run(request(), live_execution=True, endpoint=ep)
    with pytest.raises(sp.ProdEndpointBlockedError):
        eng.run(request(donor_provenance={"x": "axon_tools_perf_baseline.json"}), live_execution=True)
    assert calls == []
    eng.run(request(), live_execution=True, endpoint="http://localhost:18999")
    assert calls == [1]


def test_extraction_report_deterministic():
    a = sp.CommonExtractionEngine(ALL_PASS).run(request(), live_execution=True)
    b = sp.CommonExtractionEngine(ALL_PASS).run(request(), live_execution=True)
    assert a.sha256_digest == b.sha256_digest
    assert a.to_dict()["final_evidence_status"] == "causally_verified"


# ---------------------------------------------------------------------------
# __init__ lazy exports
# ---------------------------------------------------------------------------

def test_package_eager_and_lazy_exports():
    assert subs.PortableIntelligenceAsset is sp.PortableIntelligenceAsset
    assert subs.CommonExtractionEngine is sp.CommonExtractionEngine
    assert subs.compare_donor_fingerprints is sp.compare_donor_fingerprints
    assert subs.FOUNDATIONAL_SUBSYSTEMS == ("concepts", "semantics", "representation", "multimodal")
    assert len(subs.ALL_SUBSYSTEM_NAMES) == 35 == len(set(subs.ALL_SUBSYSTEM_NAMES))
    assert subs.SUBSYSTEM_MODULES == subs.ALL_SUBSYSTEM_NAMES
    assert "SUBSYSTEM_MODULES" in subs.__all__
    assert all(name in subs.__all__ for name in subs.ALL_SUBSYSTEM_NAMES)
    assert set(subs.FOUNDATIONAL_SUBSYSTEMS) <= set(subs.ALL_SUBSYSTEM_NAMES)
    installed = subs.list_installed_subsystems()
    assert len(installed) == 35
    assert set(subs.FOUNDATIONAL_SUBSYSTEMS) <= set(installed)
    assert installed == [n for n in subs.ALL_SUBSYSTEM_NAMES if n in installed]
    assert subs.load_subsystem("concepts") is cn and subs.concepts is cn
    assert subs.multimodal is mm
    for name in subs.ALL_SUBSYSTEM_NAMES:  # never fails, whether or not a sibling PR has landed
        if name in installed:
            assert subs.load_subsystem(name).__name__.endswith(name)
        else:
            with pytest.raises(ModuleNotFoundError):
                subs.load_subsystem(name)
            with pytest.raises(AttributeError):
                getattr(subs, name)
    with pytest.raises(KeyError):
        subs.load_subsystem("telepathy")
    with pytest.raises(AttributeError):
        subs.telepathy  # noqa: B018


def test_uninstalled_subsystem_is_graceful(monkeypatch):
    monkeypatch.setattr(subs, "_is_installed", lambda name: name != "concepts")
    assert "concepts" not in subs.list_installed_subsystems()
    with pytest.raises(ModuleNotFoundError):
        subs.load_subsystem("concepts")
    with pytest.raises(AttributeError):
        subs.__getattr__("concepts")


# ---------------------------------------------------------------------------
# cere/concepts
# ---------------------------------------------------------------------------

def test_twenty_universal_concepts_with_rich_records():
    assert cn.CONCEPT_NAMES == tuple(cn.UNIVERSAL_CONCEPTS) and len(cn.UNIVERSAL_CONCEPTS) == 20
    assert set(cn.UNIVERSAL_CONCEPTS) == {
        "identity", "hierarchy", "ownership", "dependency", "similarity", "contradiction", "competition",
        "cooperation", "causation", "recursion", "symmetry", "conservation", "equilibrium", "change", "growth",
        "risk", "constraints", "composition", "part_whole", "necessary_sufficient"}
    onto = cn.ConceptOntology()
    assert len(onto) == 20 and onto.names() == list(cn.CONCEPT_NAMES)
    for c in cn.UNIVERSAL_CONCEPTS.values():
        assert c.definition and c.formal_properties and set(c.instantiations) == {"software", "economics", "biology", "planning"}
        assert all(r in onto for r in (*c.related, *c.opposites))
    assert onto.related("dependency")[0].name in cn.UNIVERSAL_CONCEPTS
    assert [c.name for c in onto.opposites("cooperation")] == ["competition", "contradiction"]
    with pytest.raises(KeyError):
        onto.get("telepathy")


def concept_data(seed=0, n=40, d=24, shift=10.0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    pos = rng.normal(size=(n, d)) + shift * direction
    neg = rng.normal(size=(n, d))
    return direction, pos, neg


@pytest.mark.parametrize("method", ["difference_of_means", "ridge_linear"])
def test_cav_unit_norm_and_separation(method):
    direction, pos, neg = concept_data()
    cav = cn.fit_cav("risk", pos, neg, method=method, l2_reg=1e-2)
    assert float(np.linalg.norm(cav.vector)) == pytest.approx(1.0, abs=1e-12)
    assert cav.separability_accuracy >= 0.98
    assert abs(float(cav.vector @ direction)) > 0.8
    assert cav.dim == 24 and cav.n_positive == 40 and cav.method == method
    assert cav.project(pos).mean() > cav.project(neg).mean()
    assert not cav.vector.flags.writeable


def test_cav_validation_errors():
    _, pos, neg = concept_data()
    with pytest.raises(ValueError):
        cn.fit_cav("risk", pos, neg[:, :10])
    with pytest.raises(ValueError):
        cn.fit_cav("risk", pos, pos)  # zero separation
    bad = pos.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        cn.fit_cav("risk", bad, neg)
    with pytest.raises(ValueError):
        cn.fit_cav("risk", pos[0], neg)
    with pytest.raises(ValueError):
        cn.fit_cav("risk", pos, neg, method="magic")
    with pytest.raises(KeyError):
        cn.fit_cav("telepathy", pos, neg)


def test_cav_alignment_and_directional_sensitivity():
    direction, pos, neg = concept_data()
    cav = cn.fit_cav("growth", pos, neg)
    assert cav.cosine_alignment(pos).mean() > cav.cosine_alignment(neg).mean()
    assert float(cav.cosine_alignment(cav.vector * 5.0)) == pytest.approx(1.0)
    assert np.all(np.abs(cav.cosine_alignment(pos)) <= 1.0)
    grads_up = np.tile(cav.vector, (10, 1)) + 0.01
    grads_down = -np.tile(cav.vector, (10, 1))
    up = cav.directional_sensitivity(grads_up)
    down = cav.directional_sensitivity(grads_down)
    assert up["tcav_score"] == 1.0 and up["mean_directional_derivative"] > 0
    assert down["tcav_score"] == 0.0 and down["mean_directional_derivative"] < 0
    mixed = cav.directional_sensitivity(np.vstack([grads_up[:3], grads_down[:7]]))
    assert mixed["tcav_score"] == pytest.approx(0.3) and 0.0 <= mixed["tcav_score"] <= 1.0
    with pytest.raises(ValueError):
        cav.directional_sensitivity(np.ones((3, 5)))


@pytest.mark.parametrize("target", ["software", "economics", "biology", "planning"])
def test_cross_domain_dependency_mapping(target):
    mapper = cn.CrossDomainConceptMapper()
    t = mapper.map_concept("dependency", "software", target)
    assert t.concept == "dependency" and t.source_domain == "software" and t.target_domain == target
    assert t.source_instantiation == cn.UNIVERSAL_CONCEPTS["dependency"].instantiations["software"]
    assert t.target_instantiation == cn.UNIVERSAL_CONCEPTS["dependency"].instantiations[target]
    assert t.structural_invariants and t.correspondences and 0.0 < t.transfer_confidence <= 1.0
    assert (t.transfer_confidence == 1.0) == (target == "software")
    assert_et(t.generated_at_et)


def test_cross_domain_mapping_specifics_and_errors():
    mapper = cn.CrossDomainConceptMapper()
    t = mapper.map_concept("dependency", "software", "biology")
    assert t.correspondences[0] == ("module", "organism")
    assert len(mapper.map_all_domains("risk", "planning")) == 3
    for c in cn.CONCEPT_NAMES:
        mapper.map_concept(c, "economics", "biology")
    with pytest.raises(ValueError):
        mapper.map_concept("dependency", "software", "alchemy")
    with pytest.raises(KeyError):
        mapper.map_concept("telepathy", "software", "biology")


def test_concept_asset_export():
    _, pos, neg = concept_data()
    cav_asset = cn.export_concept_asset(cn.fit_cav("risk", pos, neg), donor_provenance={"donor": "toy"})
    xmap_asset = cn.export_concept_asset(cn.CrossDomainConceptMapper().map_concept("dependency", "software", "planning"))
    for a in (cav_asset, xmap_asset):
        assert a.family == sp.IntelligenceFamily.conceptual and a.layer == sp.IntelligenceLayer.knowledge
        assert a.verify_integrity() and a.layer.value == sp.FAMILY_TO_LAYER["conceptual"]
        assert_et(a.created_at_et)
    assert cav_asset.portability == sp.PortabilityTier.neural and xmap_asset.portability == sp.PortabilityTier.universal
    reg = sp.UniversalIntelligenceRegistry()
    reg.register(cav_asset)
    reg.register(xmap_asset)
    assert len(reg.query(family="conceptual")) == 2
    with pytest.raises(TypeError):
        cn.export_concept_asset("nope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# cere/semantics
# ---------------------------------------------------------------------------

NORM = sm.SemanticNormalizer()

ADULTS = {
    "en": "Find all users whose age is at least 18",
    "es": "Encuentra todos los usuarios cuya edad es al menos 18",
    "fr": "Trouve tous les utilisateurs dont l'âge est au moins 18",
    "de": "Finde alle Benutzer deren Alter mindestens 18 ist",
    "zh": "查找年龄至少为18的所有用户",
}


def test_semantic_frame_ir_structure():
    f = NORM.normalize(ADULTS["en"])
    assert f.intent == "filter" and f.entities == ("user",) and f.source_language == "en"
    assert [c.to_list() for c in f.constraints] == [["age", ">=", 18.0]]
    assert sm.SemanticRelation("user", "constrained_by", "age") in f.relations
    assert len(f.canonical_digest) == 64 and f.ambiguities == ()
    assert set(f.to_dict()) == {"intent", "actors", "entities", "relations", "constraints", "ambiguities",
                                "source_language", "canonical_digest"}
    assert set(sm.INTENTS) == {"filter", "sort", "aggregate", "create", "update", "delete", "transfer", "verify",
                               "compute", "query", "restrict"}
    with pytest.raises(ValueError):
        sm.SemanticFrame(intent="dance")
    with pytest.raises(ValueError):
        NORM.normalize("   ")


def test_cross_lingual_frames_identical():
    frames = {lang: NORM.normalize(text) for lang, text in ADULTS.items()}
    assert {l: f.source_language for l, f in frames.items()} == {l: l for l in ADULTS}
    assert len({f.canonical_digest for f in frames.values()}) == 1
    en = frames["en"]
    for lang, f in frames.items():
        rep = sm.score_semantic_equivalence(en, f)
        assert rep.score == 1.0 and rep.digests_equal and rep.equivalent, lang


@pytest.mark.parametrize("sources", [
    ["Sort the users by age", "Ordena los usuarios por edad", "Trie les utilisateurs par âge",
     "Sortiere die Benutzer nach Alter", "按年龄对用户排序", "sorted(users, key=lambda u: u.age)",
     "SELECT * FROM users ORDER BY age"],
    ["Verify that latency is below 100 ms", "Verifica que la latencia es menor que 100 ms",
     "Prüfe, dass die Latenz unter 100 ms liegt", "assert latency < 100"],
    ["Alice transfers 100 dollars to Bob", "Alice transfiere 100 dólares a Bob", "Alice überweist 100 Dollar an Bob",
     "Alice向Bob转账100美元", "transfer(alice, bob, 100)"],
    ["Compute the average price of all orders", "Calcula el precio promedio de todos los pedidos",
     "计算所有订单的平均价格", "SELECT AVG(price) FROM orders", "statistics.mean(o.price for o in orders)"],
    ["Delete all users whose age is below 18", "Elimina todos los usuarios cuya edad es menor que 18",
     "DELETE FROM users WHERE age < 18"],
])
def test_nl_and_code_equivalence_groups(sources):
    frames = [NORM.normalize(s) for s in sources]
    assert len({f.canonical_digest for f in frames}) == 1, [(s, f.to_dict()) for s, f in zip(sources, frames)]


def test_nl_to_python_ast_and_sql_equivalence():
    nl = NORM.normalize(ADULTS["en"])
    comp = NORM.normalize("[u for u in users if u.age >= 18]")
    func = NORM.normalize("def adults(users):\n    return [u for u in users if u.age >= 18]")
    sql = NORM.normalize("SELECT * FROM users WHERE age >= 18")
    assert (comp.source_language, func.source_language, sql.source_language) == ("python", "python", "sql")
    for other in (comp, func, sql):
        assert sm.score_semantic_equivalence(nl, other).score == 1.0
    ast.parse("[u for u in users if u.age >= 18]")  # the code operand really is Python
    flipped = NORM.normalize("[u for u in users if 18 <= u.age]")
    assert flipped.canonical_digest == nl.canonical_digest


def test_equivalence_scoring_is_graded_and_bounded():
    a = NORM.normalize(ADULTS["en"])
    strict = NORM.normalize("Find users older than 18")
    other = NORM.normalize("Delete all orders whose price is at most 50")
    s_strict = sm.score_semantic_equivalence(a, strict)
    s_other = sm.score_semantic_equivalence(a, other)
    assert 0.0 <= s_other.score < s_strict.score < 1.0
    assert not s_strict.digests_equal and s_strict.breakdown["intent"] == 1.0 and s_strict.breakdown["entities"] == 1.0
    assert 0.0 < s_strict.breakdown["constraints"] < 1.0
    assert set(s_strict.breakdown) == {"intent", "entities", "actors", "relations", "constraints"}
    assert sm.score_semantic_equivalence(a, other).score == pytest.approx(sm.score_semantic_equivalence(other, a).score)
    assert not s_other.equivalent
    with pytest.raises(ValueError):
        sm.score_semantic_equivalence(a, a, threshold=2.0)


def test_coreference_resolution():
    res = sm.CoreferenceResolver()
    r = res.resolve("The server restarted. It was slow.")
    assert r.antecedent_of("It") == "server" and r.ambiguities == ()
    plural = res.resolve("The users filed requests. They were slow.")
    assert plural.antecedent_of("They") is None  # users and requests are equally salient
    assert [a.kind for a in plural.ambiguities] == ["referential"]
    person = res.resolve("Alice paid the account. She left.")
    assert person.antecedent_of("She") == "alice"
    definite = res.resolve("The user opened the account. The account was closed.")
    assert [l.antecedent for l in definite.links if l.surface == "account"] == ["account", "account"]
    assert definite.ambiguities == ()


def test_coreference_emits_referential_ambiguity():
    res = sm.CoreferenceResolver()
    tie = res.resolve("The server called the database. It failed.")
    assert tie.antecedent_of("It") is None
    amb = tie.ambiguities[0]
    assert amb.kind == "referential" and set(amb.candidates) == {"server", "database"}
    none = res.resolve("It failed.")
    assert none.ambiguities[0].kind == "referential" and none.ambiguities[0].candidates == ()
    two_people = res.resolve("Alice paid Bob. She left.")
    assert two_people.ambiguities[0].kind == "referential" and set(two_people.ambiguities[0].candidates) == {"alice", "bob"}
    assert any(a.kind == "referential" for a in NORM.normalize("The server called the database. It failed.").ambiguities)


def test_ambiguity_detector_kinds():
    det = sm.AmbiguityDetector()
    kinds = lambda t: {a.kind for a in det.detect(t)}  # noqa: E731
    assert kinds("Find bank accounts") == {"lexical"}
    for word in ("fast", "soon", "large", "reasonable", "appropriate"):
        assert any(a.kind == "vague" and a.text == word for a in det.detect(f"Return a {word} result")), word
    assert "vague" in kinds("请找出大的文件") and "vague" in kinds("Cherche un serveur rapide")
    assert "scope" in kinds("Find users not all active")
    assert "scope" in kinds("Show users who are not admins and guests")
    assert "scope" in kinds("Show orders that are paid and shipped or refunded")
    assert kinds("Find all users whose age is at least 18") == set()
    sensed = det.lexical("bank")[0]
    assert len(sensed.candidates) >= 2
    with pytest.raises(ValueError):
        sm.SemanticAmbiguity("bogus", "x")
    assert {a.kind for a in NORM.normalize("Find a fast server").ambiguities} == {"vague"}


def test_semantic_asset_export():
    frame = NORM.normalize(ADULTS["es"])
    asset = sm.export_semantic_asset(frame, donor_provenance={"donor": "toy"})
    rep_asset = sm.export_semantic_asset(sm.score_semantic_equivalence(frame, NORM.normalize(ADULTS["en"])))
    for a in (asset, rep_asset):
        assert a.family == sp.IntelligenceFamily.semantic and a.layer == sp.IntelligenceLayer.knowledge
        assert a.verify_integrity() and a.layer.value == sp.FAMILY_TO_LAYER["semantic"]
    assert asset.payload["canonical_digest"] == frame.canonical_digest and rep_asset.transfer_score == 1.0
    assert sm.export_semantic_asset(frame, donor_provenance={"donor": "toy"}).sha256_digest == asset.sha256_digest
    sp.UniversalIntelligenceRegistry().register(asset)
    with pytest.raises(TypeError):
        sm.export_semantic_asset(42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# cere/representation
# ---------------------------------------------------------------------------

def rand_orth(d, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q


def test_procrustes_exact_rotation_recovery():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12))
    q = rand_orth(12, 1)
    al = rp.fit_procrustes_alignment(x, x @ q, center=False)
    np.testing.assert_allclose(al.R, q, atol=1e-10)
    assert al.orthogonality_error < 1e-10 and al.reconstruction_mse < 1e-20
    assert al.mean_cosine == pytest.approx(1.0) and al.scale == 1.0
    np.testing.assert_allclose(al.transform(x), x @ q, atol=1e-10)
    centered = rp.fit_procrustes_alignment(x, x @ q + 5.0)  # translation recovered by centering
    assert centered.reconstruction_mse < 1e-20
    np.testing.assert_allclose(centered.transform(x[:3]), x[:3] @ q + 5.0, atol=1e-9)
    scaled = rp.fit_procrustes_alignment(x, 2.5 * x @ q, center=False, allow_scaling=True)
    assert scaled.scale == pytest.approx(2.5) and scaled.reconstruction_mse < 1e-20


def test_procrustes_unequal_dimensions_and_noise_optimality():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 6))
    emb = rand_orth(10, 3)[:6, :]  # (6, 10) orthonormal rows -> embedding
    y = x @ emb
    up = rp.fit_procrustes_alignment(x, y, center=False)
    assert up.rotation.shape == (10, 10) and up.transform(x).shape == (200, 10) and up.reconstruction_mse < 1e-20
    down = rp.fit_procrustes_alignment(y, x, center=False)
    assert down.transform(y).shape == (200, 6) and down.reconstruction_mse < 1e-20 and down.orthogonality_error < 1e-10
    noisy_x = rng.normal(size=(100, 5))
    noisy_y = noisy_x @ rand_orth(5, 4) + 0.1 * rng.normal(size=(100, 5))
    best = rp.fit_procrustes_alignment(noisy_x, noisy_y, center=False)
    for seed in range(5):  # no other orthogonal map does better
        other = float(np.mean((noisy_x @ rand_orth(5, 10 + seed) - noisy_y) ** 2))
        assert best.reconstruction_mse <= other + 1e-12
    with pytest.raises(ValueError):
        rp.fit_procrustes_alignment(x, y[:10])
    with pytest.raises(ValueError):
        up.transform(np.ones((2, 7)))


def test_ridge_affine_stitcher_unequal_dims():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(400, 8))
    w, b = rng.normal(size=(8, 14)), rng.normal(size=14)
    y = x @ w + b
    st = rp.fit_ridge_affine_stitcher(x, y, alpha=1e-8)
    assert st.weights.shape == (8, 14) and st.bias.shape == (14,) and (st.source_dim, st.target_dim) == (8, 14)
    np.testing.assert_allclose(st.weights, w, atol=1e-5)
    np.testing.assert_allclose(st.transform(x[:5]), y[:5], atol=1e-5)
    assert st.mse < 1e-10 and st.r2 == pytest.approx(1.0) and st.mean_cosine == pytest.approx(1.0)
    shrunk = rp.fit_ridge_affine_stitcher(x, y, alpha=1e3)
    assert np.linalg.norm(shrunk.weights) < np.linalg.norm(st.weights) and shrunk.r2 < st.r2
    down = rp.fit_ridge_affine_stitcher(y, x, alpha=1e-6)  # 14 -> 8
    assert down.transform(y).shape == (400, 8) and down.r2 > 0.999
    assert st.transform(x[0]).shape == (14,)
    with pytest.raises(ValueError):
        rp.fit_ridge_affine_stitcher(x, y, alpha=-1)
    with pytest.raises(ValueError):
        rp.fit_ridge_affine_stitcher(x[:1], y[:1])


def test_linear_cka_invariances_and_bounds():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(500, 16))
    assert rp.linear_cka(x, x) == pytest.approx(1.0)
    assert rp.linear_cka(x, 7.3 * x @ rand_orth(16, 8)) == pytest.approx(1.0, abs=1e-9)
    assert rp.linear_cka(x, x @ rand_orth(16, 9)) == pytest.approx(rp.linear_cka(x, x), abs=1e-9)
    assert rp.linear_cka(x, x + 100.0) == pytest.approx(1.0, abs=1e-9)  # centering
    indep = rp.linear_cka(x, rng.normal(size=(500, 16)))
    assert 0.0 <= indep < 0.2
    assert rp.linear_cka(x, rng.normal(size=(500, 3))) < 0.1
    assert rp.linear_cka(np.zeros((10, 4)), x[:10]) == 0.0 and rp.linear_cka(x[:10], np.zeros((10, 4))) == 0.0
    assert 0.0 <= rp.linear_cka(x, x[:, :4]) <= 1.0
    assert rp.linear_cka(x, 2 * x @ rand_orth(16, 3), debiased=True) == pytest.approx(1.0, abs=1e-6)
    assert abs(rp.linear_cka(x[:60], rng.normal(size=(60, 16)), debiased=True)) < rp.linear_cka(x[:60], rng.normal(size=(60, 16)))
    with pytest.raises(ValueError):
        rp.linear_cka(x, x[:10])
    with pytest.raises(ValueError):
        rp.linear_cka(x[:3], x[:3], debiased=True)


def exact_rank_k(n, d, k, seed, sv=None):
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.normal(size=(n, k)))
    v, _ = np.linalg.qr(rng.normal(size=(d, k)))
    s = np.asarray(sv if sv is not None else np.ones(k), dtype=float)
    return (u * s) @ v.T, s


def test_spectrum_effective_rank_and_participation_ratio_flat():
    for k in (1, 3, 8):
        x, _ = exact_rank_k(120, 32, k, seed=k)
        sp_ = rp.analyze_subspace_spectrum(x)
        assert sp_.effective_rank == pytest.approx(k, rel=1e-9)
        assert sp_.participation_ratio == pytest.approx(k, rel=1e-9)
        assert sp_.numerical_rank == k
        assert all(r <= k for r in sp_.rank_at_energy.values()) and sp_.rank_at_energy[0.99] == k or k == 1
        assert sp_.compression_ratio == pytest.approx(32 / sp_.rank_at_energy[0.95])
        assert sp_.singular_values.shape == (32,)


def test_spectrum_closed_forms_for_decaying_spectrum():
    s = np.array([4.0, 2.0, 1.0, 0.5])
    x, _ = exact_rank_k(50, 10, 4, seed=3, sv=s)
    sp_ = rp.analyze_subspace_spectrum(x, energy_thresholds=(0.5, 0.9, 0.95, 0.99))
    p = s / s.sum()
    assert sp_.effective_rank == pytest.approx(math.exp(-np.sum(p * np.log(p))))
    assert sp_.participation_ratio == pytest.approx(np.sum(s**2) ** 2 / np.sum(s**4))
    cum = np.cumsum(s**2) / np.sum(s**2)
    for t, r in sp_.rank_at_energy.items():
        assert cum[r - 1] >= t - 1e-12 and (r == 1 or cum[r - 2] < t)
    np.testing.assert_allclose(sp_.singular_values[:4], s, atol=1e-10)
    assert sp_.total_energy == pytest.approx(np.sum(s**2))
    with pytest.raises(ValueError):
        rp.analyze_subspace_spectrum(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        rp.analyze_subspace_spectrum(x, energy_thresholds=(1.5,))


def test_kv_compressor_exact_eckart_young_mse():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(80, 24)) @ np.diag(np.linspace(3.0, 0.1, 24))
    for rank in (1, 4, 12, 24):
        comp = rp.KVSubspaceCompressor().fit(x, rank=rank)
        z = comp.compress(x)
        assert z.shape == (80, rank) and comp.decompress(z).shape == x.shape
        s = np.linalg.svd(x, compute_uv=False)
        tail = float(np.sum(s[rank:] ** 2)) / x.size
        empirical = float(np.mean((x - comp.decompress(z)) ** 2))
        assert empirical == pytest.approx(tail, abs=1e-12, rel=1e-9)
        assert comp.theoretical_mse() == pytest.approx(tail, rel=1e-9, abs=1e-15)
        rep = comp.verify_bounds(x)
        assert rep.mse_identity_holds and rep.cosine_bound_holds and rep.mse_abs_error < 1e-12
        assert rep.empirical_cosine == pytest.approx(math.sqrt(comp.energy_retention()), abs=1e-9)
        assert rep.compression_ratio == pytest.approx(24 / rank)
    assert rp.KVSubspaceCompressor().fit(x, rank=24).theoretical_mse() < 1e-25


def test_kv_compressor_energy_selection_cosine_and_generalisation():
    x, _ = exact_rank_k(100, 32, 5, seed=4, sv=[10, 6, 3, 2, 1])
    comp = rp.KVSubspaceCompressor().fit(x, min_energy=0.95)
    assert comp.rank == rp._rank_for_energy(np.linalg.svd(x, compute_uv=False), 0.95)
    assert comp.energy_retention() >= 0.95
    rep = comp.verify_bounds(x)
    assert rep.theoretical_cosine >= math.sqrt(0.95) - 1e-9 and rep.empirical_cosine >= math.sqrt(0.95) - 1e-9
    assert rep.min_row_cosine <= rep.mean_row_cosine <= 1.0
    full = rp.KVSubspaceCompressor().fit(x, rank=5)
    np.testing.assert_allclose(full.decompress(full.compress(x)), x, atol=1e-10)
    fresh, _ = exact_rank_k(100, 32, 5, seed=99, sv=[10, 6, 3, 2, 1])  # unseen data can only do worse than optimal
    held = comp.verify_bounds(fresh)
    assert held.empirical_mse >= held.theoretical_mse - 1e-12 and held.cosine_bound_holds
    assert_et(held.generated_at_et)
    with pytest.raises(RuntimeError):
        rp.KVSubspaceCompressor().compress(x)
    with pytest.raises(ValueError):
        rp.KVSubspaceCompressor().fit(x, rank=0)
    with pytest.raises(ValueError):
        comp.compress(np.ones((2, 7)))


def test_representation_asset_export():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(50, 6)), rng.normal(size=(50, 9))
    items = [rp.fit_procrustes_alignment(x, y), rp.fit_ridge_affine_stitcher(x, y),
             rp.analyze_subspace_spectrum(x), rp.KVSubspaceCompressor().fit(x, rank=3),
             rp.KVSubspaceCompressor().fit(x, rank=3).verify_bounds(x)]
    reg = sp.UniversalIntelligenceRegistry()
    for item in items:
        a = rp.export_representation_asset(item)
        assert a.family == sp.IntelligenceFamily.representation and a.layer.value == sp.FAMILY_TO_LAYER["representation"]
        assert a.verify_integrity() and 0.0 <= a.transfer_score <= 1.0
        json.dumps(a.to_dict(), allow_nan=False)
        reg.register(a)
    assert len(reg.query(family="representation")) == 5
    with pytest.raises(TypeError):
        rp.export_representation_asset("nope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# cere/multimodal
# ---------------------------------------------------------------------------

def test_six_modalities():
    assert mm.MODALITIES == ("text", "code", "diagram_graph", "ui_tree", "audio_events", "video_timeline")
    assert [m.value for m in mm.Modality] == list(mm.MODALITIES) and all(isinstance(m, str) for m in mm.Modality)
    for m in mm.Modality:
        assert mm.ModalityEmbedding(m, [1.0, 0.0]).modality is m


def test_modality_embedding_validation():
    e = mm.ModalityEmbedding("text", [3, 4])
    assert e.vector.dtype == np.float64 and e.modality == mm.Modality.text and e.dim == 2
    np.testing.assert_allclose(e.unit(), [0.6, 0.8])
    assert float(np.linalg.norm(e.unit())) == pytest.approx(1.0) and e.norm == pytest.approx(5.0)
    assert_et(e.created_at_et)
    assert not e.vector.flags.writeable
    np.testing.assert_array_equal(mm.ModalityEmbedding("code", [0, 0]).unit(), [0, 0])
    for bad in ([], [[1, 2]], [1.0, float("nan")], [1.0, float("inf")]):
        with pytest.raises(ValueError):
            mm.ModalityEmbedding("text", bad)
    with pytest.raises(ValueError):
        mm.ModalityEmbedding("smell", [1.0])
    with pytest.raises(ValueError):
        mm.ModalityEmbedding("text", [1.0], created_at_et="2026-01-15T10:00:00Z")
    assert e.cosine(mm.ModalityEmbedding("code", [3, 4])) == pytest.approx(1.0)


def paired_embeddings(n=40, ds=16, dt=12, seed=0, src="text", tgt="code"):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n, ds))
    t = s @ rng.normal(size=(ds, dt))
    return ([mm.ModalityEmbedding(src, v, source_id=str(i)) for i, v in enumerate(s)],
            [mm.ModalityEmbedding(tgt, v, source_id=str(i)) for i, v in enumerate(t)])


@pytest.mark.parametrize("method", ["ridge", "procrustes"])
def test_cross_modal_bridge_projection_and_retrieval(method):
    s, t = paired_embeddings()
    bridge = mm.CrossModalBridge("text", "code", method=method).fit(s, t)
    assert bridge.fitted
    p = bridge.project(s[0])
    assert p.modality == mm.Modality.code and p.dim == 12 and p.source_id == "0"
    top = bridge.retrieve_top_k(s[7], t, k=3)
    assert len(top) == 3 and top == sorted(top, key=lambda it: -it[1])
    if method == "ridge":
        assert top[0][0] == 7 and top[0][1] > 0.999
        hits = sum(bridge.retrieve_top_k(s[i], t, k=1)[0][0] == i for i in range(len(s)))
        assert hits == len(s)
    assert len(bridge.retrieve_top_k(s[0], t, k=500)) == len(t)


def test_cross_modal_bridge_enforces_modality_contract():
    s, t = paired_embeddings()
    with pytest.raises(ValueError):
        mm.CrossModalBridge("text", "code").fit(t, s)  # swapped modalities
    bridge = mm.CrossModalBridge("text", "code").fit(s, t)
    with pytest.raises(ValueError):
        bridge.project(t[0])  # code embedding into a text->code bridge
    ui = mm.ModalityEmbedding("ui_tree", np.ones(16))
    with pytest.raises(ValueError):
        bridge.project(ui)
    with pytest.raises(ValueError):
        bridge.retrieve_top_k(s[0], s)  # candidates must be target modality
    with pytest.raises(TypeError):
        bridge.project(np.ones(16))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bridge.project(mm.ModalityEmbedding("text", np.ones(3)))
    with pytest.raises(RuntimeError):
        mm.CrossModalBridge("text", "code").project(s[0])
    with pytest.raises(ValueError):
        mm.CrossModalBridge("text", "smell")
    with pytest.raises(ValueError):
        mm.CrossModalBridge("text", "code", method="magic")
    with pytest.raises(ValueError):
        bridge.retrieve_top_k(s[0], t, k=0)
    # every ordered modality pair is constructible
    pairs = {(a, b) for a in mm.Modality for b in mm.Modality if a != b}
    assert len(pairs) == 30 and all(mm.CrossModalBridge(a, b) for a, b in pairs)


MERMAID = """flowchart TD
    A[Start] --> B[Validate]
    B --> C{Valid?}
    C -->|yes| D[Process]
    C -->|no| E[Reject]
    D --> F(Done)
    E --> F
"""


def test_mermaid_to_executable_graph_and_topological_execution():
    g = mm.convert_diagram_to_executable_graph(MERMAID)
    assert [n.node_id for n in g.nodes] == ["A", "B", "C", "D", "E", "F"]
    assert g.node("A").label == "Start" and g.node("C").kind == "decision" and g.node("F").kind == "terminal"
    assert [(e.source, e.target, e.label) for e in g.edges][2:4] == [("C", "D", "yes"), ("C", "E", "no")]
    order = g.topological_order()
    assert order == ["A", "B", "C", "D", "E", "F"] and not g.has_cycle() and g.find_cycle() is None
    pos = {n: i for i, n in enumerate(order)}
    assert all(pos[e.source] < pos[e.target] for e in g.edges)
    res = g.execute({"count": 0}, {
        "start": lambda st, n: {"count": st["count"] + 1},
        "validate": lambda st, n: {"valid": True},
        "process": lambda st, n: {"count": st["count"] * 10},
    })
    assert res.final_state == {"count": 10, "valid": True}
    assert [t["node"] for t in res.trace] == order and [t["step"] for t in res.trace] == list(range(6))
    assert [t["status"] for t in res.trace] == ["ok", "ok", "noop", "ok", "noop", "noop"]
    assert res.trace[0]["changed"] == ["count"]
    again = g.execute({"count": 0}, {"start": lambda st, n: {"count": st["count"] + 1},
                                       "validate": lambda st, n: {"valid": True},
                                       "process": lambda st, n: {"count": st["count"] * 10}})
    assert again.sha256_digest == res.sha256_digest
    assert g.execute({"count": 0}).final_state == {"count": 0}


def test_dict_diagram_matches_mermaid_and_digest_is_deterministic():
    d = {"nodes": [{"id": "A", "label": "Start"}, {"id": "B", "label": "Validate"}, {"id": "C", "label": "Valid?", "kind": "decision"},
                   {"id": "D", "label": "Process"}, {"id": "E", "label": "Reject"}, {"id": "F", "label": "Done", "kind": "terminal"}],
         "edges": [["A", "B"], ["B", "C"], {"source": "C", "target": "D", "label": "yes"},
                   {"from": "C", "to": "E", "label": "no"}, ["D", "F"], ["E", "F"]]}
    gd = mm.convert_diagram_to_executable_graph(d)
    gm = mm.convert_diagram_to_executable_graph(MERMAID)
    assert gd.topological_order() == gm.topological_order()
    assert len(gd.sha256_digest) == 64 and gd.sha256_digest == mm.convert_diagram_to_executable_graph(d).sha256_digest
    assert gd.sha256_digest != mm.convert_diagram_to_executable_graph(MERMAID + "    F --> G[Archive]\n").sha256_digest
    shuffled = dict(d, nodes=list(reversed(d["nodes"])))
    assert mm.convert_diagram_to_executable_graph(shuffled).sha256_digest == gd.sha256_digest
    with pytest.raises(ValueError):
        mm.convert_diagram_to_executable_graph({"nodes": ["a"], "edges": [["a", "ghost"]]})
    with pytest.raises(ValueError):
        mm.convert_diagram_to_executable_graph({"nodes": []})
    with pytest.raises(ValueError):
        mm.convert_diagram_to_executable_graph("flowchart TD\n this is not mermaid")
    with pytest.raises(ValueError):
        mm.convert_diagram_to_executable_graph({"nodes": ["a", "a"]})


def test_cycle_detection_blocks_execution():
    g = mm.convert_diagram_to_executable_graph("graph LR\n A[x] --> B[y]\n B --> C[z]\n C --> A")
    assert g.has_cycle() and g.find_cycle() == ["A", "B", "C", "A"]
    with pytest.raises(mm.CycleDetectedError) as exc:
        g.topological_order()
    assert exc.value.cycle == ["A", "B", "C", "A"] and issubclass(mm.CycleDetectedError, ValueError)
    with pytest.raises(mm.CycleDetectedError):
        g.execute({})
    selfloop = mm.convert_diagram_to_executable_graph({"nodes": ["a"], "edges": [["a", "a"]]})
    assert selfloop.has_cycle()
    tail = mm.convert_diagram_to_executable_graph({"nodes": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"], ["c", "b"]]})
    assert tail.find_cycle() == ["b", "c", "b"]


UI_TREE = {
    "id": "root", "role": "window", "label": "Checkout", "children": [
        {"id": "email", "role": "textbox", "label": "Email", "action": "type_email"},
        {"id": "form", "role": "form", "label": "Payment", "children": [
            {"id": "card", "role": "textbox", "label": "Card", "action": "type_card"},
            {"id": "pay", "role": "button", "label": "Pay", "action": "click_pay"},
        ]},
        {"id": "help", "role": "link", "label": "Help"},
    ],
}


def test_ui_tree_to_executable_graph_and_execution():
    g = mm.convert_ui_tree_to_executable_graph(UI_TREE)
    assert g.kind == "ui_tree" and {n.node_id for n in g.nodes} == {"root", "email", "form", "card", "pay", "help"}
    child = {(e.source, e.target) for e in g.edges if e.kind == "child"}
    assert child == {("root", "email"), ("root", "form"), ("root", "help"), ("form", "card"), ("form", "pay")}
    flow = [(e.source, e.target) for e in g.edges if e.kind == "flow"]
    assert flow == [("email", "card"), ("card", "pay")]
    assert g.node("pay").action == "click_pay" and g.node("help").action is None and g.node("pay").kind == "button"
    assert not g.has_cycle()
    order = g.topological_order()
    pos = {n: i for i, n in enumerate(order)}
    assert pos["root"] < pos["form"] < pos["card"] < pos["pay"] and pos["email"] < pos["card"]
    res = g.execute({"log": []}, {
        "type_email": lambda st, n: {"log": st["log"] + ["email"]},
        "type_card": lambda st, n: {"log": st["log"] + ["card"]},
        "click_pay": lambda st, n: {"log": st["log"] + ["pay"]},
    })
    assert res.final_state["log"] == ["email", "card", "pay"]
    assert g.sha256_digest == mm.convert_ui_tree_to_executable_graph(UI_TREE).sha256_digest
    flow_only = g.topological_order(["flow"])
    assert flow_only.index("email") < flow_only.index("card") < flow_only.index("pay")
    with pytest.raises(ValueError):
        mm.convert_ui_tree_to_executable_graph({"role": "x"})
    with pytest.raises(ValueError):
        mm.convert_ui_tree_to_executable_graph({"id": "a", "children": [{"id": "a"}]})


def test_cross_modal_alignment_metrics():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(30, 20))
    src = [mm.ModalityEmbedding("text", v) for v in base]
    perfect = mm.evaluate_cross_modal_alignment(src, [mm.ModalityEmbedding("code", v) for v in base])
    assert perfect.positive_cosine_mean == pytest.approx(1.0) and perfect.recall_at_1 == 1.0
    assert perfect.recall_at_5 == 1.0 and perfect.mrr == 1.0
    assert perfect.negative_cosine_mean == pytest.approx(-1.0 / 29, abs=0.15) and perfect.margin > 0.9
    assert perfect.infonce_loss < 1e-2 and perfect.n_pairs == 30
    assert (perfect.source_modality, perfect.target_modality) == ("text", "code")
    noisy = base + 1.5 * rng.normal(size=base.shape)
    mid = mm.evaluate_cross_modal_alignment(src, [mm.ModalityEmbedding("code", v) for v in noisy])
    assert mid.margin < perfect.margin and mid.infonce_loss > perfect.infonce_loss and mid.mrr < 1.0
    assert mid.recall_at_1 <= mid.recall_at_5 <= 1.0 and 0.0 < mid.mrr <= 1.0
    shuffled = mm.evaluate_cross_modal_alignment(src, [mm.ModalityEmbedding("code", v) for v in rng.normal(size=base.shape)])
    assert shuffled.recall_at_1 < 0.3 and shuffled.infonce_loss > mid.infonce_loss and shuffled.margin < 0.2
    assert_et(perfect.generated_at_et)


def test_cross_modal_alignment_exact_small_case_and_errors():
    s = [mm.ModalityEmbedding("text", v) for v in ([1.0, 0.0], [0.0, 1.0])]
    t = [mm.ModalityEmbedding("audio_events", v) for v in ([0.0, 1.0], [1.0, 0.0])]  # swapped -> both wrong
    rep = mm.evaluate_cross_modal_alignment(s, t, temperature=1.0)
    assert rep.recall_at_1 == 0.0 and rep.recall_at_5 == 1.0 and rep.mrr == pytest.approx(0.5)
    assert rep.positive_cosine_mean == 0.0 and rep.negative_cosine_mean == 1.0
    expected = -math.log(math.exp(0) / (math.exp(0) + math.exp(1)))
    assert rep.infonce_loss == pytest.approx(expected)
    with pytest.raises(ValueError):
        mm.evaluate_cross_modal_alignment(s, t[:1])
    with pytest.raises(ValueError):
        mm.evaluate_cross_modal_alignment(s, t, temperature=0.0)
    with pytest.raises(ValueError):
        mm.evaluate_cross_modal_alignment([], [])
    with pytest.raises(ValueError):
        mm.evaluate_cross_modal_alignment(s, s + [mm.ModalityEmbedding("code", [1.0, 0.0])])


def test_find_cycle_with_downstream_sink_sorting_before_cycle():
    nodes = [mm.GraphNode(n) for n in "ABC"]
    edges = [mm.GraphEdge("B", "C"), mm.GraphEdge("C", "B"), mm.GraphEdge("B", "A")]
    g = mm.ExecutableGraph(nodes, edges)
    assert g.find_cycle() == ["B", "C", "B"] and g.has_cycle()
    with pytest.raises(mm.CycleDetectedError) as exc:
        g.topological_order()
    assert exc.value.cycle == ["B", "C", "B"]
    with pytest.raises(mm.CycleDetectedError):
        g.execute({})


def test_find_cycle_flowchart_retry_loop_feeding_terminal():
    g = mm.convert_diagram_to_executable_graph(
        "flowchart TD\n  S[Start] --> T[Try]\n  T --> D{OK?}\n  D -->|no| T\n  D -->|yes| E(End)\n"
    )
    cyc = g.find_cycle()
    assert cyc is not None and cyc[0] == cyc[-1] and len(cyc) >= 3 and len(set(cyc[:-1])) == len(cyc) - 1
    edge_pairs = {(e.source, e.target) for e in g.edges}
    assert all((u, v) in edge_pairs for u, v in zip(cyc, cyc[1:]))
    with pytest.raises(mm.CycleDetectedError):
        g.topological_order()
    with pytest.raises(mm.CycleDetectedError):
        g.execute({})


def test_find_cycle_is_simple_and_deterministic_on_larger_cyclic_graph():
    nodes = [mm.GraphNode(n) for n in "ABCDEF"]
    pairs = [("C", "D"), ("D", "E"), ("E", "C"), ("C", "A"), ("D", "B"), ("F", "C"), ("A", "B")]
    g = mm.ExecutableGraph(nodes, [mm.GraphEdge(a, b) for a, b in pairs])
    cyc = g.find_cycle()
    assert cyc == ["C", "D", "E", "C"] and g.find_cycle() == cyc


def test_fit_cav_ridge_linear_zero_l2_rank_deficient():
    rng = np.random.default_rng(7)
    # fewer samples than dimensions
    pos = rng.normal(1.0, 0.1, size=(3, 12))
    neg = rng.normal(-1.0, 0.1, size=(3, 12))
    cav = cn.fit_cav("risk", pos, neg, method="ridge_linear", l2_reg=0.0)
    assert np.all(np.isfinite(cav.vector)) and abs(float(np.linalg.norm(cav.vector)) - 1.0) < 1e-9
    assert cav.separability_accuracy == 1.0
    # duplicate columns
    base_p, base_n = rng.normal(1.0, 0.1, size=(8, 2)), rng.normal(-1.0, 0.1, size=(8, 2))
    dup_p, dup_n = np.hstack([base_p, base_p]), np.hstack([base_n, base_n])
    cav = cn.fit_cav("risk", dup_p, dup_n, method="ridge_linear", l2_reg=0.0)
    assert np.all(np.isfinite(cav.vector)) and abs(float(np.linalg.norm(cav.vector)) - 1.0) < 1e-9
    assert cav.separability_accuracy == 1.0


def test_multimodal_asset_export():
    s, t = paired_embeddings()
    bridge = mm.CrossModalBridge("text", "code").fit(s, t)
    graph = mm.convert_diagram_to_executable_graph(MERMAID)
    cyc = mm.convert_diagram_to_executable_graph({"nodes": ["a", "b"], "edges": [["a", "b"], ["b", "a"]]})
    same_dim = [mm.ModalityEmbedding("code", e.vector) for e in s]
    rep = mm.evaluate_cross_modal_alignment(s, same_dim)
    reg = sp.UniversalIntelligenceRegistry()
    for item in (bridge, graph, cyc, rep):
        a = mm.export_multimodal_asset(item, donor_provenance={"donor": "toy"})
        assert a.family == sp.IntelligenceFamily.multimodal and a.layer.value == sp.FAMILY_TO_LAYER["multimodal"]
        assert a.verify_integrity()
        reg.register(a)
    assert mm.export_multimodal_asset(cyc).transfer_score == 0.0 and mm.export_multimodal_asset(graph).transfer_score == 1.0
    assert len(reg.query(family="multimodal")) == 4
    with pytest.raises(TypeError):
        mm.export_multimodal_asset("nope")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        mm.export_multimodal_asset(mm.CrossModalBridge("text", "code"))


# ---------------------------------------------------------------------------
# End-to-end: foundational assets flow through the extraction engine + registry
# ---------------------------------------------------------------------------

def test_foundational_assets_in_one_registry_and_hygiene():
    rng = np.random.default_rng(0)
    reg = sp.UniversalIntelligenceRegistry()
    _, pos, neg = concept_data()
    reg.register(cn.export_concept_asset(cn.fit_cav("risk", pos, neg)))
    reg.register(sm.export_semantic_asset(NORM.normalize(ADULTS["de"])))
    reg.register(rp.export_representation_asset(rp.KVSubspaceCompressor().fit(rng.normal(size=(30, 8)), rank=4)))
    reg.register(mm.export_multimodal_asset(mm.convert_diagram_to_executable_graph(MERMAID)))
    assert {a.family.value for a in reg.list_assets()} == {"conceptual", "semantic", "representation", "multimodal"}
    assert {a.layer for a in reg.list_assets()} == {sp.IntelligenceLayer.knowledge}
    assert reg.summary()["asset_count"] == 4


def test_module_sources_hygiene():
    root = Path(sp.__file__).parent
    own = ("__init__.py", "spine.py", "concepts.py", "semantics.py", "representation.py", "multimodal.py")
    for path in (root / n for n in own):
        text = path.read_text(encoding="utf-8")
        assert text.count("from __future__ import annotations") == 1, path.name
        assert "datetime.utcnow" not in text and "timezone.utc" not in text and "ZoneInfo(\"UTC\")" not in text, path.name
        assert not re.search(r"(?i)bearer\s+[a-z0-9._-]{12,}|sk-[A-Za-z0-9]{16,}", text), path.name


_MASKED_SPINE_SCRIPT = """
import sys
sys.path.insert(0, {root!r})
sys.modules["tools.cere_intelligence.subsystems.spine"] = None
from tools.cere_intelligence.subsystems import dynamics, plasticity, synthesis  # standalone siblings still import
assert all(m._spine is None and m.SPINE_AVAILABLE is False for m in (dynamics, plasticity, synthesis))
import tools.cere_intelligence.subsystems as pkg
try:
    from tools.cere_intelligence.subsystems import spine
except ImportError:
    pass
else:
    raise SystemExit("masked spine import unexpectedly succeeded")
try:
    pkg.spine
except AttributeError:
    pass
else:
    raise SystemExit("pkg.spine resolved despite mask")
print("OK")
"""


def test_spine_masked_in_sys_modules_keeps_sibling_imports_working():
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-c", _MASKED_SPINE_SCRIPT.format(root=str(_ROOT))],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("OK")
