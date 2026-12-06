"""Tests for CERE Knowledge Intelligence v1 and the Universal Reasoning Library / UCU-20."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import pytest

# Make `tools.*` importable when pytest is launched without `python -m` (e.g. via `uv run pytest`).
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence.cere_knowledge_graph_v1 import (
    ContradictionRecord,
    KnowledgeAsset,
    MultiHopPath,
    TemporalClaim,
    TemporalKnowledgeGraph,
    build_curated_seed_corpus,
)
from tools.cere_intelligence.cere_universal_reasoning_library import (
    DEFAULT_DEV_ENDPOINT,
    FORBIDDEN_PROD_PORT,
    ProdEndpointBlockedError,
    ReasoningAsset,
    ReasoningIrExecutor,
    ReasoningIrGraph,
    ReasoningIrNode,
    ReasoningLibrary,
    UnverifiedAssetError,
    SandboxViolationError,
    build_default_universal_library,
    build_ucu_20_benchmark,
    check_typed_args,
    compile_safe_source_fn,
    evaluate_ucu_20,
    import_keystone_manifest,
    make_asset,
    validate_inference_endpoint,
    validate_typed_args,
)

REAL_MANIFEST = Path("/var/lib/axon-forge/keystone1-v4-24verified-live/synthesized_mcp_tools.json")
UTC_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2}T[\d:.]+Z\b)|\bUTC\b|\+00:00")


def _claim(subject: str, predicate: str, obj: str, vf=None, vt=None, **kw) -> dict:
    kw.setdefault("claim_type", "factual")
    return dict(domain="test", subdomain="t", subject=subject, predicate=predicate,
                object=obj, valid_from_year=vf, valid_to_year=vt, **kw)


@pytest.fixture()
def kg():
    g = TemporalKnowledgeGraph()
    g.load_curated_seed_corpus()
    yield g
    g.close()


@pytest.fixture()
def empty_kg():
    g = TemporalKnowledgeGraph()
    yield g
    g.close()


@pytest.fixture(scope="module")
def lib():
    return build_default_universal_library()


# ---------------------------------------------------------------- knowledge graph
def test_seed_corpus_size_schema_and_et_timestamps():
    corpus = build_curated_seed_corpus()
    assert len(corpus) >= 120
    types = {c.claim_type for c in corpus}
    assert types == {"factual", "historical", "scientific", "mathematical", "procedural", "relational", "engineering"}
    ids = [c.asset_id for c in corpus]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"CERE-KNOWLEDGE-\d{6}", i) for i in ids)
    for c in corpus:
        assert isinstance(c, KnowledgeAsset)
        assert "(America/New_York)" in c.created_at_et and ("EST" in c.created_at_et or "EDT" in c.created_at_et)
        assert not UTC_PATTERN.search(c.created_at_et)
        if c.verified_at_et:
            assert not UTC_PATTERN.search(c.verified_at_et)
    sources = " ".join(c.provenance_model_or_uri for c in corpus)
    for tok in ("RFC", "IEEE", "NIST", "ISO", "Wikidata", "BIPM", "IAU", "arXiv"):
        assert tok in sources
    assert TemporalClaim is KnowledgeAsset


def test_asset_validation():
    base = _claim("a", "b", "c")
    with pytest.raises(ValueError):
        KnowledgeAsset(asset_id="", **{**base, "claim_type": "bogus"})
    with pytest.raises(ValueError):
        KnowledgeAsset(asset_id="", **{**base, "valid_from_year": 2000, "valid_to_year": 1999})
    with pytest.raises(ValueError):
        KnowledgeAsset(asset_id="", **base, confidence=1.5)
    with pytest.raises(ValueError):
        KnowledgeAsset(asset_id="", **base, source_type="made_up")
    with pytest.raises(ValueError):
        KnowledgeAsset(asset_id="", **base, verification_status="maybe")
    with pytest.raises(ValueError):
        KnowledgeAsset(asset_id="BAD-1", **base)


def test_ingestion_dedup_zero_llm_tokens_and_sequential_ids(empty_kg):
    rows = [_claim("Foo", "is", "Bar", 2000, 2010, provenance_model_or_uri="RFC 1", verification_status="verified",
                   confidence=0.9),
            _claim(" foo ", "IS", "bar ", 2000, 2010, provenance_model_or_uri="RFC 1", verification_status="verified")]
    rep = empty_kg.ingest_authoritative_claims(rows)
    assert (rep["inserted"], rep["deduplicated"], rep["total_claims"]) == (1, 1, 1)
    assert rep["llm_tokens_used"] == 0
    assert rep["asset_ids"][0] == "CERE-KNOWLEDGE-000001"
    rep2 = empty_kg.ingest_authoritative_claims([_claim("Foo", "is", "Baz", 2011, None)])
    assert rep2["asset_ids"] == ["CERE-KNOWLEDGE-000002"] and rep2["total_claims"] == 2
    # same claim, different validity window is NOT a duplicate
    rep3 = empty_kg.ingest_authoritative_claims([_claim("Foo", "is", "Bar", 2001, 2010)])
    assert rep3["inserted"] == 1


def test_next_seq_has_no_off_by_one_after_six_digit_id(empty_kg):
    empty_kg.ingest_authoritative_claims(
        [_claim("Alpha", "is", "One", asset_id="CERE-KNOWLEDGE-100000")])
    assert empty_kg.get_asset("CERE-KNOWLEDGE-100000") is not None
    rep = empty_kg.ingest_authoritative_claims([_claim("Beta", "is", "Two")])
    assert rep["inserted"] == 1
    assert rep["asset_ids"] == ["CERE-KNOWLEDGE-100001"]
    assert empty_kg.count() == 2


def test_seed_corpus_reload_is_idempotent(kg):
    before = kg.count()
    n_contra = len(kg.list_contradictions())
    rep = kg.load_curated_seed_corpus()
    assert rep["inserted"] == 0
    assert rep["misconception_contradictions_recorded"] == 0
    assert kg.count() == before
    assert len(kg.list_contradictions()) == n_contra


@pytest.mark.parametrize("subject,predicate,year,expected", [
    ("Pluto", "classification", 1995, "planet"),
    ("Pluto", "classification", 2010, "dwarf planet"),
    ("kilogram", "definition", 2015, "mass of the International Prototype of the Kilogram"),
    ("kilogram", "definition", 2020, "fixed Planck constant h = 6.62607015e-34 J s"),
    ("HTTP/1.1", "defined_by", 2005, "RFC 2616"),
    ("HTTP/1.1", "defined_by", 2016, "RFC 7230"),
    ("HTTP/1.1", "defined_by", 2024, "RFC 9110"),
    ("Python 2", "support_status", 2015, "supported"),
    ("Python 2", "support_status", 2022, "end of life (1 January 2020)"),
    ("TCP", "defined_by", 1990, "RFC 793"),
    ("TCP", "defined_by", 2023, "RFC 9293"),
    ("IPv6", "defined_by", 2010, "RFC 2460"),
    ("IPv6", "defined_by", 2020, "RFC 8200"),
    ("IEEE 754", "current_revision", 1990, "IEEE 754-1985"),
    ("IEEE 754", "current_revision", 2010, "IEEE 754-2008"),
    ("IEEE 754", "current_revision", 2024, "IEEE 754-2019"),
    ("TLS", "primary_deployed_version", 2012, "TLS 1.2 (RFC 5246)"),
    ("TLS", "primary_deployed_version", 2020, "TLS 1.3 (RFC 8446)"),
])
def test_temporal_transitions_return_exactly_one_correct_state(kg, subject, predicate, year, expected):
    hits = kg.query_at_time(subject, predicate, as_of_year=year)
    assert [h.object for h in hits] == [expected]


def test_soviet_union_and_germany_windows(kg):
    assert kg.query_at_time("Soviet Union", "status", 1980)
    assert kg.query_at_time("Soviet Union", "status", 1995) == []
    assert kg.query_at_time("Soviet Union", "status", 1921) == []
    assert kg.query_at_time("East Germany", "status", 1980) and not kg.query_at_time("East Germany", "status", 1995)
    assert kg.query_at_time("Germany", "capital", 1980) == []
    assert kg.query_at_time("Germany", "capital", 2000)[0].object == "Berlin"
    assert kg.query_at_time("Istanbul", "internationally_used_name", 1500)[0].object == "Constantinople"
    assert kg.query_at_time("Istanbul", "internationally_used_name", 2000)[0].object == "Istanbul"
    assert kg.query_at_time("JavaScript", "baseline_ecmascript_edition", 2012)[0].object.startswith("ES5")
    assert kg.query_at_time("JavaScript", "baseline_ecmascript_edition", 2020)[0].object.startswith("ES6")


def test_anachronistic_facts_never_leak(kg):
    for a in kg.all_assets("verified"):
        if a.valid_to_year is not None:
            assert all(x.asset_id != a.asset_id for x in kg.query_at_time(a.subject, a.predicate, a.valid_to_year + 1))
        if a.valid_from_year is not None:
            assert all(x.asset_id != a.asset_id for x in kg.query_at_time(a.subject, a.predicate, a.valid_from_year - 1))
    # without a year, every verified state is visible; case-insensitive match
    assert len(kg.query_at_time("PLUTO", "CLASSIFICATION")) == 2


def test_verified_only_filters_contradicted_and_pending(kg):
    verified = kg.query_at_time("TCP", "connection_model")
    assert [v.object for v in verified] == ["connection-oriented"]
    all_ = kg.query_at_time("TCP", "connection_model", verified_only=False)
    assert {v.object for v in all_} == {"connection-oriented", "connectionless"}


def test_misconception_records_present(kg):
    bad = [a for a in kg.all_assets("contradicted")]
    assert len(bad) >= 8
    text = " ".join(f"{a.subject} {a.predicate} {a.object}" for a in bad).lower()
    for needle in ("great wall", "brain_usage_fraction", "glass", "tcp", "lightning", "pluto", "sha-1", "water boiling"):
        assert needle in text
    assert len(kg.list_contradictions()) >= 8
    for a in bad:
        assert any(g.verification_status == "verified" for g in kg.query_at_time(a.subject, a.predicate, verified_only=True))


DONOR_A = [_claim("Widget", "color", "red", 2000, 2010), _claim("Widget", "size", "large"),
           _claim("Gadget", "mass", "5 kg", 1990, 1999)]
DONOR_B = [_claim("Widget", "color", "blue", 2005, 2015), _claim("Widget", "size", "large"),
           _claim("Gadget", "mass", "5 kg", 1990, 1999)]


def test_donor_contradiction_overlapping_windows(empty_kg):
    rep = empty_kg.reconcile_multi_model_claims({"model_a": DONOR_A, "model_b": DONOR_B})
    assert len(rep["contradictions"]) == 1
    rec = rep["contradictions"][0]
    assert isinstance(rec, ContradictionRecord)
    assert {rec.object_a, rec.object_b} == {"red", "blue"}
    assert (rec.overlap_start_year, rec.overlap_end_year) == (2005, 2010)
    assert sorted(rec.donor_models) == ["model_a", "model_b"]
    assert not UTC_PATTERN.search(rec.detected_at_et) and "America/New_York" in rec.detected_at_et
    stored = empty_kg.list_contradictions()
    assert len(stored) == 1
    for aid in (rec.claim_a_asset_id, rec.claim_b_asset_id):
        a = empty_kg.get_asset(aid)
        assert a.verification_status == "contradicted" and a.verified_at_et is None
    assert rep["contradiction_count"] == 1 and rep["llm_tokens_used"] == 0


def test_non_overlapping_windows_not_flagged(empty_kg):
    a = [_claim("Pluto2", "class", "planet", 1930, 2005)]
    b = [_claim("Pluto2", "class", "dwarf planet", 2006, None)]
    rep = empty_kg.reconcile_multi_model_claims({"m1": a, "m2": b})
    assert rep["contradictions"] == [] and empty_kg.list_contradictions() == []
    assert all(x.verification_status == "pending" for x in empty_kg.all_assets())
    # different geographic scope is also not a contradiction
    rep2 = empty_kg.reconcile_multi_model_claims({
        "m1": [_claim("Law", "age", "18", geographic_scope="US")],
        "m2": [_claim("Law", "age", "16", geographic_scope="DE")]})
    assert rep2["contradictions"] == []


def test_contradiction_against_existing_verified_db_claim(kg):
    rep = kg.reconcile_multi_model_claims({
        "m1": [_claim("Pluto", "classification", "planet", 2010, 2020)],
        "m2": [_claim("Pluto", "classification", "planet", 2010, 2020)]},
        primary_source_verifier=lambda c: True)
    assert len(rep["contradictions"]) == 1
    assert rep["contradictions"][0].resolution_status == "conflicts_with_verified_claim"
    # even a passing verifier cannot override an already verified claim
    assert rep["verified_asset_ids"] == []
    new = kg.get_asset(rep["consensus_asset_ids"][0])
    assert new.verification_status == "contradicted" and new.verified_at_et is None


def test_verification_gate_refuses_consensus_alone(empty_kg):
    rep = empty_kg.reconcile_multi_model_claims({"m1": DONOR_A, "m2": DONOR_B, "m3": DONOR_A})
    assert rep["verified_asset_ids"] == []
    assert rep["pending_priority_asset_ids"]
    for aid in rep["pending_priority_asset_ids"]:
        a = empty_kg.get_asset(aid)
        assert a.verification_status == "pending" and a.priority_for_verification is True
        assert a.verified_at_et is None and a.source_type == "multi_model_synthesis"
    assert all(a.verification_status != "verified" for a in empty_kg.all_assets())
    assert len(rep["consensus_asset_ids"]) >= 2 and rep["unique_asset_ids"]
    assert empty_kg.query_at_time("Widget", "size", verified_only=True) == []
    assert len(empty_kg.query_at_time("Widget", "size", verified_only=False)) == 1


def test_verifiers_promote_only_when_they_pass(empty_kg):
    donors = {"m1": [_claim("Gadget", "mass", "5 kg"), _claim("Rock", "hardness", "7")],
              "m2": [_claim("Gadget", "mass", "5 kg"), _claim("Rock", "hardness", "9")]}
    rep = empty_kg.reconcile_multi_model_claims(
        donors, primary_source_verifier=lambda c: c.subject == "Gadget")
    gadget = empty_kg.query_at_time("Gadget", "mass")
    assert len(gadget) == 1 and gadget[0].verified_at_et and "America/New_York" in gadget[0].verified_at_et
    assert gadget[0].asset_id in rep["verified_asset_ids"]
    # Rock claims conflict; neither verified -> both contradicted, never verified
    assert empty_kg.query_at_time("Rock", "hardness") == []
    assert {a.verification_status for a in empty_kg.query_at_time("Rock", verified_only=False)} == {"contradicted"}

    g2 = TemporalKnowledgeGraph()
    rep2 = g2.reconcile_multi_model_claims(
        {"m1": [_claim("Rock", "hardness", "7")], "m2": [_claim("Rock", "hardness", "9")]},
        executable_verifier=lambda c: c.object == "7")
    ok = g2.query_at_time("Rock", "hardness")
    assert [a.object for a in ok] == ["7"] and ok[0].source_type == "compiled_verified"
    assert len(rep2["verified_asset_ids"]) == 1
    losers = g2.query_at_time("Rock", "hardness", verified_only=False)
    assert {a.object: a.verification_status for a in losers} == {"7": "verified", "9": "contradicted"}
    g2.close()


def test_verifier_exceptions_fail_closed(empty_kg):
    def boom(_c):
        raise RuntimeError("down")
    rep = empty_kg.reconcile_multi_model_claims({"a": DONOR_A, "b": DONOR_A}, primary_source_verifier=boom)
    assert rep["verified_asset_ids"] == [] and rep["verifier_errors"]


def test_fewer_than_two_donors_rejected(empty_kg):
    with pytest.raises(ValueError):
        empty_kg.reconcile_multi_model_claims({"only": DONOR_A})
    with pytest.raises(ValueError):
        empty_kg.reconcile_multi_model_claims({})


def _chain_graph(cyclic: bool = False) -> TemporalKnowledgeGraph:
    g = TemporalKnowledgeGraph()
    rows = [("A", "to", "B", None, None), ("B", "to", "C", None, None), ("C", "to", "D", 2000, None),
            ("D", "to", "E", None, None)]
    if cyclic:
        rows += [("D", "to", "A", None, None), ("E", "to", "B", None, None)]
    g.ingest_authoritative_claims([_claim(s, p, o, vf, vt, claim_type="relational", verification_status="verified",
                                          provenance_model_or_uri="Wikidata", confidence=0.9)
                                   for s, p, o, vf, vt in rows])
    return g


def test_multi_hop_bfs_with_provenance_and_temporal_filter():
    g = _chain_graph()
    paths = g.multi_hop_chain("A", max_hops=4)
    assert all(isinstance(p, MultiHopPath) for p in paths)
    assert [p.hops for p in paths] == [1, 2, 3, 4]
    assert paths[-1].end_entity == "E" and paths[-1].entities == ["A", "B", "C", "D", "E"]
    step = paths[-1].steps[0]
    assert step.asset_id.startswith("CERE-KNOWLEDGE-") and step.provenance_model_or_uri == "Wikidata"
    assert step["subject"] == "A" and step.verification_status == "verified"
    # edge C->D only valid from 2000
    assert max(p.hops for p in g.multi_hop_chain("A", 4, as_of_year=1990)) == 2
    assert max(p.hops for p in g.multi_hop_chain("A", 4, as_of_year=2005)) == 4
    assert len(g.multi_hop_chain("A", max_hops=1)) == 1
    with pytest.raises(ValueError):
        g.multi_hop_chain("A", max_hops=0)
    g.close()


def test_multi_hop_cycle_guard_terminates():
    g = _chain_graph(cyclic=True)
    paths = g.multi_hop_chain("A", max_hops=10, max_paths=1000)
    assert paths
    for p in paths:
        ents = [e.lower() for e in p.entities]
        assert len(ents) == len(set(ents)), "a node was revisited on a path"
    assert len(g.multi_hop_chain("A", max_hops=10, max_paths=3)) == 3
    g.close()


def test_multi_hop_seed_chains_and_verified_only(kg):
    ents = [p.entities for p in kg.multi_hop_chain("HTTP/3", 3)]
    assert ["HTTP/3", "QUIC", "UDP", "IP"] in ents
    ents = [p.entities for p in kg.multi_hop_chain("Pluto", 3)]
    assert ["Pluto", "Kuiper Belt", "Solar System", "Milky Way"] in ents
    ents = [p.entities for p in kg.multi_hop_chain("TCP", 3)]
    assert ["TCP", "IETF", "RFC 9293", "RFC 793"] in ents
    ents = [p.entities for p in kg.multi_hop_chain("Euler's Identity", 3)]
    assert ["Euler's Identity", "Leonhard Euler", "Basel", "Switzerland"] in ents
    ents = [p.entities for p in kg.multi_hop_chain("RSA", 3)]
    assert ["RSA", "Modular Exponentiation", "Euler's Totient Function", "Leonhard Euler"] in ents
    # temporal: QUIC (RFC 9000) did not exist in 2015
    assert kg.multi_hop_chain("HTTP/3", 3, as_of_year=2015) == []


@pytest.mark.parametrize("budget", [900, 300, 120, 40, 1, 0, -5])
def test_retrieve_budget_cap(kg, budget):
    for q in ("What defines HTTP/1.1 and TCP and TLS?", "Is Pluto a planet? dwarf planet IAU", "zzzz qqqq"):
        out = kg.retrieve_for_prompt(q, max_chars=budget)
        assert len(out) <= max(budget, 0)
        if budget <= 0:
            assert out == ""
    assert len(kg.retrieve_for_prompt("HTTP/1.1 RFC", as_of_year=2016, max_chars=50)) <= 50


def test_retrieve_provenance_tags_and_temporal(kg):
    out = kg.retrieve_for_prompt("What RFC defines HTTP/1.1?", as_of_year=2024, max_chars=900)
    assert re.search(r"\[CERE-KNOWLEDGE-\d{6} \| RFC 9110 \| 2022\+\]", out)
    assert "RFC 2616" not in out and "RFC 7230" not in out
    old = kg.retrieve_for_prompt("What RFC defines HTTP/1.1?", as_of_year=2005, max_chars=900)
    assert "RFC 2616" in old and "RFC 9110" not in old


def test_retrieve_contradiction_awareness(kg):
    out = kg.retrieve_for_prompt("Is the Great Wall of China visible from the Moon?", max_chars=900)
    assert "[CONTRADICTION/MISCONCEPTION]" in out
    assert "verified: false" in out
    out2 = kg.retrieve_for_prompt("Is TCP a connectionless protocol?", max_chars=900)
    assert "[CONTRADICTION/MISCONCEPTION]" in out2 and "connection-oriented" in out2


def test_retrieve_surfaces_donor_contradiction_records():
    g = TemporalKnowledgeGraph()
    g.ingest_authoritative_claims([_claim("Zorb", "weight", "heavy", verification_status="verified",
                                          provenance_model_or_uri="NIST", confidence=0.9)])
    g.reconcile_multi_model_claims({"m1": [_claim("Zorb", "weight", "light")], "m2": [_claim("Zorb", "weight", "light")]})
    out = g.retrieve_for_prompt("Zorb weight", max_chars=900, verified_only=False)
    assert "CONTRADICTION" in out and len(out) <= 900
    g.close()


def test_compile_claim_to_executable(kg):
    target = kg.query_at_time("Euclidean algorithm", "computes")[0]

    def is_gcd(a: int, b: int, expected: int) -> bool:
        import math
        return math.gcd(a, b) == expected

    cases = [{"args": {"a": 12, "b": 18, "expected": 6}, "expected": True},
             {"args": {"a": 7, "b": 5, "expected": 1}, "expected": True},
             {"args": {"a": 7, "b": 5, "expected": 2}, "expected": False}]
    rec = kg.compile_claim_to_executable(target.asset_id, is_gcd, test_cases=cases)
    assert re.fullmatch(r"CERE-MATH-\d{6}", rec["asset_id"])
    assert re.fullmatch(r"[0-9a-f]{64}", rec["sha256_digest"])
    assert "America/New_York" in rec["compiled_at_et"] and not UTC_PATTERN.search(rec["compiled_at_et"])
    assert kg.get_asset(target.asset_id).executable_asset_id == rec["asset_id"]
    # deterministic digest on recompilation, same id reused
    rec2 = kg.compile_claim_to_executable(target.asset_id, is_gcd, test_cases=cases)
    assert rec2["sha256_digest"] == rec["sha256_digest"] and rec2["asset_id"] == rec["asset_id"]
    custom = kg.compile_claim_to_executable(target.asset_id, is_gcd, executable_asset_id="CERE-MATH-424242")
    assert custom["asset_id"] == "CERE-MATH-424242"


def test_compile_rejects_unverified_missing_and_failing(kg, empty_kg):
    bad = kg.all_assets("contradicted")[0]
    with pytest.raises(ValueError):
        kg.compile_claim_to_executable(bad.asset_id, lambda: True)
    with pytest.raises(ValueError):
        kg.compile_claim_to_executable("CERE-KNOWLEDGE-999999", lambda: True)
    good = kg.query_at_time("Euclidean algorithm", "computes")[0]
    with pytest.raises(ValueError):
        kg.compile_claim_to_executable(good.asset_id, lambda x: x > 0, test_cases=[{"args": {"x": 1}, "expected": False}])
    assert kg.get_asset(good.asset_id).executable_asset_id is None
    with pytest.raises(ValueError):
        kg.compile_claim_to_executable(good.asset_id, lambda: True, executable_asset_id="BOGUS-1")
    empty_kg.reconcile_multi_model_claims({"a": DONOR_A, "b": DONOR_A})
    pend = empty_kg.all_assets("pending")[0]
    with pytest.raises(ValueError):
        empty_kg.compile_claim_to_executable(pend.asset_id, lambda: True)


def test_disk_sqlite_wal_roundtrip(tmp_path):
    db = tmp_path / "nested" / "dir" / "kg.sqlite"
    with TemporalKnowledgeGraph(db) as g:
        g.load_curated_seed_corpus()
        total = g.count()
        mode = g._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
        assert g._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        g.reconcile_multi_model_claims({"m1": DONOR_A, "m2": DONOR_B})
    assert db.exists()
    with TemporalKnowledgeGraph(db) as g2:
        assert g2.count() > total
        assert g2.query_at_time("Pluto", "classification", 2010)[0].object == "dwarf planet"
        assert g2.list_contradictions()
        assert g2.ingest_authoritative_claims(build_curated_seed_corpus())["inserted"] == 0
    con = sqlite3.connect(db)
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    idx = {r[0] for r in con.execute("select name from sqlite_master where type='index'")}
    con.close()
    assert {"knowledge_assets", "contradictions", "compiled_executables"} <= tables
    assert any("subject" in i for i in idx) and any("status" in i for i in idx) and any("dedup" in i for i in idx)


def test_all_persisted_timestamps_are_eastern(kg):
    kg.reconcile_multi_model_claims({"m1": DONOR_A, "m2": DONOR_B})
    rows = kg._conn.execute("select created_at_et, verified_at_et from knowledge_assets").fetchall()
    for created, verified in rows:
        for ts in (created, verified):
            if ts:
                assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T \(America/New_York\)", ts)
    for (ts,) in kg._conn.execute("select detected_at_et from contradictions"):
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T \(America/New_York\)", ts)


def test_sql_injection_strings_are_inert(kg):
    assert kg.query_at_time("x'; DROP TABLE knowledge_assets; --") == []
    kg.retrieve_for_prompt("'; DROP TABLE contradictions; --", max_chars=100)
    assert kg.count() > 100


# ---------------------------------------------------------------- reasoning library
def test_default_library_assets_and_digests(lib):
    assets = lib.list_assets(verified_only=True)
    assert len(assets) >= 16
    assert {a.level for a in assets} <= {"L0_primitive", "L1_composition", "L2_algorithm", "L3_solver", "L4_verifier"}
    for a in assets:
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", a.sha256_digest)
        assert a.asset_id.startswith(("CERE-REASON-", "CERE-MATH-"))
        assert a.input_schema["type"] == "object" and a.input_schema["additionalProperties"] is False
        assert lib.verify_integrity(a.asset_id)
        assert "America/New_York" in a.registered_at_et
    assert lib.get("CERE-MATH-000001").name == "exact_rational_arithmetic"
    assert lib.get_by_name("semver_constraint_solver").asset_id == "CERE-REASON-000017"
    assert lib.list_assets(level="L4_verifier")
    assert build_default_universal_library().get("CERE-MATH-000001").sha256_digest == lib.get("CERE-MATH-000001").sha256_digest


def test_primitive_exact_rational_and_crt_and_combinatorics(lib):
    r = lib.invoke("CERE-MATH-000001", {"op": "add", "a": "1/3", "b": "1/6"})
    assert (r["numerator"], r["denominator"], r["value"]) == (1, 2, "1/2")
    assert lib.invoke("exact_rational_arithmetic", {"op": "pow", "a": "2/3", "b": 3})["value"] == "8/27"
    assert lib.invoke("exact_rational_arithmetic", {"op": "mul", "a": 0.1, "b": 3})["value"] == "3/10"
    with pytest.raises(ValueError):
        lib.invoke("exact_rational_arithmetic", {"op": "div", "a": 1, "b": 0})
    assert lib.invoke("modular_arithmetic_crt", {"op": "crt", "remainders": [2, 3, 2], "moduli": [3, 5, 7]})["result"] == 23
    assert lib.invoke("modular_arithmetic_crt", {"op": "modexp", "base": 4, "exp": 13, "modulus": 497})["result"] == 445
    assert lib.invoke("modular_arithmetic_crt", {"op": "modinv", "value": 3, "modulus": 11})["result"] == 4
    with pytest.raises(ValueError):
        lib.invoke("modular_arithmetic_crt", {"op": "crt", "remainders": [1, 2], "moduli": [4, 6]})
    assert lib.invoke("exact_combinatorics_solver", {"op": "nCr", "n": 52, "r": 5})["numerator"] == 2598960
    h = lib.invoke("exact_combinatorics_solver", {"op": "hypergeometric", "population": 10, "successes": 4,
                                                  "draws": 3, "observed": 2})
    assert h["value"] == "3/10"


def test_primitive_graph_algorithms(lib):
    edges = [["a", "b", 1], ["b", "c", 2], ["a", "c", 5], ["c", "d", 1]]
    d = lib.invoke("dijkstra_shortest_path", {"edges": edges, "source": "a", "target": "d"})
    assert d["distance"] == 4 and d["path"] == ["a", "b", "c", "d"]
    assert lib.invoke("dijkstra_shortest_path", {"edges": edges, "source": "d", "target": "a"})["reachable"] is False
    neg = [["a", "b", 4], ["a", "c", 5], ["b", "c", -3]]
    bf = lib.invoke("bellman_ford_shortest_path", {"edges": neg, "source": "a", "target": "c"})
    assert bf["distance"] == 1 and bf["path"] == ["a", "b", "c"] and not bf["has_negative_cycle"]
    cyc = lib.invoke("bellman_ford_shortest_path", {"edges": [["a", "b", 1], ["b", "c", -2], ["c", "b", 1]], "source": "a"})
    assert cyc["has_negative_cycle"] and set(cyc["negative_cycle"]) == {"b", "c"}
    topo = lib.invoke("dag_topological_validator", {"edges": [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]]})
    assert topo["is_dag"] and topo["order"] == ["a", "b", "c", "d"]
    bad = lib.invoke("dag_topological_validator", {"edges": [["a", "b"], ["b", "c"], ["c", "b"]]})
    assert not bad["is_dag"] and set(bad["cycle"]) == {"b", "c"}


def test_primitive_scheduling_and_temporal(lib):
    s = lib.invoke("interval_schedule_solver", {"intervals": [[1, 4, 3], [3, 5, 4], [0, 6, 8], [4, 7, 3], [5, 9, 5]]})
    assert s["max_weight"] == 9 and s["selected"] == [1, 4]
    u = lib.invoke("interval_schedule_solver", {"intervals": [[1, 3], [2, 4], [3, 5]]})
    assert u["count"] == 2
    o = lib.invoke("temporal_interval_overlap", {"a": [0, 10], "b": [5, 15]})
    assert o["overlaps"] and o["overlap"] == [5, 10] and o["union"] == [[0, 15]] and o["gap_duration"] == 0
    g = lib.invoke("temporal_interval_overlap", {"a": [0, 2], "b": [5, 6]})
    assert not g["overlaps"] and g["gap_duration"] == 3 and g["union_duration"] == 3
    iso = lib.invoke("temporal_interval_overlap", {"a": ["2026-01-01T00:00:00-05:00", "2026-01-01T12:00:00-05:00"],
                                                   "b": ["2026-01-01T06:00:00-05:00", "2026-01-02T00:00:00-05:00"]})
    assert iso["overlap_duration"] == 6 * 3600 and iso["overlap"][0].endswith("-05:00") and "Z" not in iso["overlap"][0]


def test_primitive_ast_units_and_contradictions(lib):
    ok = lib.invoke("ast_invariant_checker", {"source": "def f(x):\n    return x + 1\n",
                                              "required_signatures": {"f": ["x"]}})
    assert ok["ok"] and ok["functions"]["f"]["complexity"] == 1
    bad = lib.invoke("ast_invariant_checker", {"source": "import os\ndef f(x):\n    return eval(x)\n"})
    assert not bad["ok"] and {v["kind"] for v in bad["violations"]} >= {"import", "dangerous_call"}
    cx = lib.invoke("ast_invariant_checker", {"source": "def f(x):\n    if x:\n        for i in x:\n            pass\n", "max_complexity": 2})
    assert any(v["kind"] == "complexity" for v in cx["violations"])
    assert lib.invoke("ast_invariant_checker", {"source": "def ("})["syntax_ok"] is False
    assert lib.invoke("dimensional_unit_converter", {"value": 1, "from_unit": "mi", "to_unit": "km"})["value"] == "25146/15625"
    assert lib.invoke("dimensional_unit_converter", {"value": 100, "from_unit": "C", "to_unit": "F"})["value"] == "212"
    assert lib.invoke("dimensional_unit_converter", {"value": 1, "from_unit": "GiB", "to_unit": "MiB"})["value"] == "1024"
    with pytest.raises(ValueError):
        lib.invoke("dimensional_unit_converter", {"value": 1, "from_unit": "kg", "to_unit": "m"})
    claims = [{"subject": "X", "predicate": "p", "object": "a", "confidence": 0.9, "provenance": "NIST"},
              {"subject": "x", "predicate": "p", "object": "b", "confidence": 0.5},
              {"subject": "Y", "predicate": "q", "object": "1", "valid_to_year": 2000},
              {"subject": "Y", "predicate": "q", "object": "2", "valid_from_year": 2001}]
    res = lib.invoke("contradiction_resolver", {"claims": claims})
    assert len(res["conflicts"]) == 1 and res["conflicts"][0]["winner"] == "a"


def test_primitive_linear_sat_matrix_semver_wilson_crypto_regex(lib):
    sol = lib.invoke("exact_linear_system_solver", {"A": [[2, 1], [1, 3]], "b": [3, 5]})
    assert sol["status"] == "unique" and sol["solution"] == ["4/5", "7/5"]
    assert lib.invoke("exact_linear_system_solver", {"A": [[1, 1], [2, 2]], "b": [1, 3]})["status"] == "inconsistent"
    assert lib.invoke("exact_linear_system_solver", {"A": [[1, 1], [2, 2]], "b": [1, 2]})["status"] == "singular"
    sat = lib.invoke("boolean_sat_checker", {"num_vars": 3, "clauses": [[1, 2], [-1, 3], [-2, -3], [-3, 1]]})
    assert sat["satisfiable"]
    asg = sat["assignment"]
    for c in [[1, 2], [-1, 3], [-2, -3], [-3, 1]]:
        assert any(asg[str(abs(l))] == (l > 0) for l in c)
    assert not lib.invoke("boolean_sat_checker", {"num_vars": 1, "clauses": [[1], [-1]]})["satisfiable"]
    m = lib.invoke("matrix_exact_rank_det", {"matrix": [[1, 2, 3], [4, 5, 6], [7, 8, 10]]})
    assert m["rank"] == 3 and m["determinant"] == "-3"
    m2 = lib.invoke("matrix_exact_rank_det", {"matrix": [[1, 2], [2, 4], [3, 6]]})
    assert m2["rank"] == 1 and m2["determinant"] is None
    sv = lib.invoke("semver_constraint_solver", {"version": "1.4.2", "constraint": "^1.2.0"})
    assert sv["satisfies"] is True and sv["parsed"]["minor"] == 4
    assert lib.invoke("semver_constraint_solver", {"version": "2.0.0", "constraint": "^1.2.0"})["satisfies"] is False
    best = lib.invoke("semver_constraint_solver", {"version": "1.0.0", "constraint": "~1.2.3",
                                                   "candidates": ["1.2.3", "1.2.9", "1.3.0", "1.2.10", "1.2.11-rc.1"]})
    assert best["max_satisfying"] == "1.2.10" and best["sorted_candidates"][0] == "1.2.3"
    assert lib.invoke("semver_constraint_solver", {"version": "1.0.0", "constraint": ">=1.0.0 <2.0.0"})["satisfies"] is True
    w = lib.invoke("statistical_wilson_bound", {"passes": 20, "total": 20})
    assert abs(w["lower"] - 0.838872) < 1e-5 and abs(w["upper"] - 1.0) < 1e-9
    assert abs(w["z"] - 1.959964) < 1e-5
    key, msg = "k3y", "hello"
    tag = lib.invoke("crypto_digest_hmac_verifier", {"op": "hmac_sign", "message": msg, "key": key})["digest"]
    assert lib.invoke("crypto_digest_hmac_verifier", {"op": "hmac_verify", "message": msg, "key": key, "expected": tag})["valid"]
    assert not lib.invoke("crypto_digest_hmac_verifier", {"op": "hmac_verify", "message": "x", "key": key, "expected": tag})["valid"]
    assert lib.invoke("crypto_digest_hmac_verifier", {"op": "digest", "message": "abc"})["digest"].startswith("ba7816bf")
    r = lib.invoke("regex_boundary_validator", {"pattern": r"(\d+)-(\d+)", "text": "tel 555-1234", "mode": "search"})
    assert r["matched"] and r["groups"] == ["555", "1234"]
    assert not lib.invoke("regex_boundary_validator", {"pattern": r"\d+", "text": "12a", "mode": "fullmatch"})["matched"]
    assert lib.invoke("regex_boundary_validator", {"pattern": r"(a+)+$", "text": "aaaa"})["safe"] is False


def test_strict_typed_argument_validation(lib):
    schema = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 10},
                                               "x": {"type": "number"}, "s": {"type": "string", "enum": ["a", "b"]},
                                               "f": {"type": "boolean"}, "l": {"type": "array", "items": {"type": "integer"}},
                                               "o": {"type": "object"}},
              "required": ["n"], "additionalProperties": False}
    assert validate_typed_args(schema, {"n": 3, "x": 1.5, "s": "a", "f": True, "l": [1, 2], "o": {}})
    with pytest.raises(ValueError, match="missing required"):
        validate_typed_args(schema, {})
    with pytest.raises(ValueError, match="unexpected"):
        validate_typed_args(schema, {"n": 1, "zzz": 1})
    with pytest.raises(TypeError):
        validate_typed_args(schema, {"n": True})
    with pytest.raises(TypeError):
        validate_typed_args(schema, {"n": 1, "x": True})
    with pytest.raises(TypeError):
        validate_typed_args(schema, {"n": "3"})
    with pytest.raises(TypeError):
        validate_typed_args(schema, {"n": 1.0})
    with pytest.raises(TypeError):
        validate_typed_args(schema, {"n": 1, "x": float("nan")})
    with pytest.raises(TypeError):
        validate_typed_args(schema, {"n": 1, "l": [1, "2"]})
    with pytest.raises(ValueError):
        validate_typed_args(schema, {"n": 11})
    with pytest.raises(ValueError):
        validate_typed_args(schema, {"n": 1, "s": "c"})
    with pytest.raises(TypeError):
        validate_typed_args(schema, [1, 2])
    ok, msg = check_typed_args(schema, {"n": -1})
    assert not ok and "minimum" in msg
    with pytest.raises(TypeError):
        lib.invoke("dijkstra_shortest_path", {"edges": "nope", "source": "a", "target": "b"})
    with pytest.raises(ValueError):
        lib.invoke("dijkstra_shortest_path", {"edges": [], "source": "a"})


def test_unverified_asset_blocked_and_tamper_detected():
    library = ReasoningLibrary()
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}
    a = make_asset("CERE-REASON-009001", "unverified_double", "L0_primitive", schema, callable_fn=lambda x: x * 2,
                   verification_passed=False)
    library.register(a)
    with pytest.raises(UnverifiedAssetError):
        library.invoke("CERE-REASON-009001", {"x": 2})
    assert library.invoke("CERE-REASON-009001", {"x": 2}, require_verified=False) == 4
    b = make_asset("CERE-REASON-009002", "tamper_me", "L0_primitive", schema, callable_fn=lambda x: x + 1)
    library.register(b)
    assert library.invoke("tamper_me", {"x": 1}) == 2
    b.description = "mutated after pinning"
    assert library.verify_integrity("CERE-REASON-009002") is False
    with pytest.raises(RuntimeError, match="integrity"):
        library.invoke("tamper_me", {"x": 1})
    bogus = make_asset("CERE-REASON-009003", "bogus", "L0_primitive", schema, callable_fn=lambda x: x)
    bogus.sha256_digest = "sha256:" + "0" * 64
    with pytest.raises(RuntimeError):
        library.register(bogus)
    with pytest.raises(ValueError):
        ReasoningAsset("BAD-1", "n", "1", "L0_primitive", "universal", schema, "int", [], [], "x", True, "d")
    with pytest.raises(ValueError):
        make_asset("CERE-REASON-009004", "badlevel", "L9", schema)


def test_safe_source_code_execution_and_rejection():
    library = ReasoningLibrary()
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}
    src = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    library.register(make_asset("CERE-REASON-009010", "fib_src", "L2_algorithm", schema, source_code=src, entry_fn="fib"))
    assert library.invoke("fib_src", {"n": 10}) == 55
    uses_math = "def f(n):\n    return math.isqrt(n) + int(Fraction(1, 2) * 2)\n"
    assert compile_safe_source_fn(uses_math, "f")(n=17) == 5
    for evil in ("import os\ndef f(n):\n    return 1\n",
                 "def f(n):\n    return __import__('os').getcwd()\n",
                 "def f(n):\n    return open('/etc/passwd').read()\n",
                 "def f(n):\n    return n.__class__.__mro__\n",
                 "def f(n):\n    return eval('1')\n",
                 "from os import path\ndef f(n):\n    return 1\n",
                 "def f(n):\n    return getattr(n, 'real')\n",
                 "def f(n):\n    exec('x=1')\n    return 1\n",
                 "def f(n):\n    return ().__class__\n",
                 "print(1)\ndef f(n):\n    return 1\n",
                 "def f(n):\n    with n:\n        pass\n"):
        with pytest.raises(SandboxViolationError):
            compile_safe_source_fn(evil, "f")
    with pytest.raises(SandboxViolationError):
        compile_safe_source_fn("def g(n):\n    return 1\n", "f")
    library.register(make_asset("CERE-REASON-009011", "evil_src", "L2_algorithm", schema,
                                source_code="import os\ndef f(n):\n    return 1\n", entry_fn="f"))
    with pytest.raises(SandboxViolationError):
        library.invoke("evil_src", {"n": 1})
    loop = compile_safe_source_fn("def spin(n):\n    while True:\n        n = n + 1\n", "spin")
    with pytest.raises(RuntimeError, match="budget"):
        loop(n=0)


def test_sandbox_blocks_c_level_dos_operations():
    import time
    t0 = time.monotonic()
    for src in ("def f(n):\n    return 10 ** 10000000\n",
                "def f(n):\n    return 1 << 10000000\n",
                "def f(n):\n    return pow(10, 10000000)\n",
                "def f(n):\n    return 'a' * 10 ** 9\n",
                "def f(n):\n    x = [0]\n    x *= 10 ** 9\n    return x\n",
                "def f(n):\n    x = 7\n    x **= 10000000\n    return x\n",
                "def f(n):\n    x = 1\n    x <<= 10000000\n    return x\n"):
        with pytest.raises(ValueError):
            compile_safe_source_fn(src, "f")(n=1)
    assert time.monotonic() - t0 < 5.0
    # ordinary pure math keeps working
    assert compile_safe_source_fn("def f(x):\n    return x * 2 + 1\n", "f")(x=3) == 7
    assert compile_safe_source_fn("def f(x):\n    return x ** 2\n", "f")(x=12) == 144
    assert compile_safe_source_fn("def f(x):\n    x *= 3\n    x **= 2\n    return x << 1\n", "f")(x=2) == 72
    assert compile_safe_source_fn("def f(x):\n    return pow(x, 100, 7)\n", "f")(x=3) == pow(3, 100, 7)
    assert compile_safe_source_fn("def f(x):\n    return 'ab' * x\n", "f")(x=3) == "ababab"


# ---------------------------------------------------------------- keystone importer
def _tool(name="cere_synth_demo", **meta_over):
    meta = {"capability_id": "cap_demo", "domain": "demo", "entry_fn": "run_demo", "module_path": "/x/y.py",
            "module_sha256": "sha256:" + "a" * 64, "signature_sha256": "sha256:" + "b" * 64,
            "verification_digest": "sha256:" + "c" * 64, "extraction_level": "l3_mathematical_algorithm"}
    meta.update(meta_over)
    return {"name": name, "description": "demo tool",
            "inputSchema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"],
                            "additionalProperties": False},
            "x_cere_metadata": meta}


def test_keystone_synthetic_manifest_import(tmp_path):
    good2 = _tool("cere_synth_two", entry_fn="run_two")
    bad_name = _tool()
    bad_name.pop("name")
    bad_schema = _tool("cere_synth_badschema")
    bad_schema["inputSchema"] = "nope"
    bad_digest = _tool("cere_synth_nodigest")
    del bad_digest["x_cere_metadata"]["verification_digest"]
    bad_meta = _tool("cere_synth_nometa")
    del bad_meta["x_cere_metadata"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema": "x", "tool_count": 6,
                                "tools": [_tool(), good2, bad_name, bad_schema, bad_digest, bad_meta, "garbage"]}))
    rep = import_keystone_manifest(path)
    assert rep["status"] == "partial" and rep["imported_count"] == 2 and rep["skipped_count"] == 5
    assert rep["asset_ids"] == ["CERE-REASON-KS-0001", "CERE-REASON-KS-0002"]
    library = rep["library"]
    a = library.get("CERE-REASON-KS-0001")
    assert a.level == "L3_solver" and a.entry_fn == "run_demo" and "c" * 64 in a.donor_provenance
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", a.sha256_digest) and library.verify_integrity(a.asset_id)
    assert {r["index"] for r in rep["rejected"]} == {2, 3, 4, 5, 6}
    assert all(r["reasons"] for r in rep["rejected"])
    assert "cere_synth_badschema" not in {x.name for x in library.list_assets()}
    # pinned digest is deterministic
    rep2 = import_keystone_manifest(path, ReasoningLibrary())
    assert rep2["library"].get("CERE-REASON-KS-0001").sha256_digest == a.sha256_digest
    # metadata-only assets are not executable
    with pytest.raises(RuntimeError, match="metadata-only"):
        library.invoke("CERE-REASON-KS-0001", {"x": 1})
    # importing into an existing library continues numbering
    base = build_default_universal_library()
    rep3 = import_keystone_manifest(path, base)
    assert rep3["asset_ids"][0] == "CERE-REASON-KS-0001" and len(base) == 20


def test_keystone_missing_and_invalid_manifest(tmp_path):
    rep = import_keystone_manifest(tmp_path / "nope.json")
    assert rep["status"] == "missing_manifest" and rep["imported_count"] == 0 and rep["skipped_count"] == 0
    assert rep["asset_ids"] == [] and "America/New_York" in rep["imported_at_et"]
    assert rep["manifest_path"].endswith("nope.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert import_keystone_manifest(broken)["status"] == "invalid_manifest"
    notools = tmp_path / "nt.json"
    notools.write_text("{}")
    assert import_keystone_manifest(notools)["imported_count"] == 0


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="live Keystone v4 manifest not present")
def test_keystone_real_manifest():
    rep = import_keystone_manifest(REAL_MANIFEST)
    declared = len(json.loads(REAL_MANIFEST.read_text())["tools"])
    assert rep["imported_count"] + rep["skipped_count"] == declared
    assert rep["imported_count"] >= 1
    for aid in rep["asset_ids"]:
        assert re.fullmatch(r"CERE-REASON-KS-\d{4}", aid)
        assert rep["library"].verify_integrity(aid)
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", rep["library"].get(aid).sha256_digest)


# ---------------------------------------------------------------- reasoning IR
def _g(nodes, entry, **kw):
    return ReasoningIrGraph("g", entry, {n.node_id: n for n in nodes}, **kw)


def test_ir_invoke_asset_with_refs(lib):
    g = _g([ReasoningIrNode("s1", "invoke_asset", asset_id="CERE-MATH-000001",
                            args={"op": "add", "a": {"$ref": "x"}, "b": "1/2"}, output_key="sum", next_node="s2"),
            ReasoningIrNode("s2", "invoke_asset", asset_id="CERE-MATH-000001",
                            args={"op": "mul", "a": {"$ref": "sum.value"}, "b": 4}, output_key="prod")], "s1")
    res = ReasoningIrExecutor(lib).execute(g, {"x": "1/2"})
    assert res.status == "completed" and res.verified and res.context["sum"]["value"] == "1"
    assert res.context["prod"]["value"] == "4" and res.steps == 2 and len(res.trace) == 2
    assert "America/New_York" in res.started_at_et and "America/New_York" in res.trace[0].timestamp_et


def test_ir_query_knowledge_and_branch(lib, kg):
    nodes = [ReasoningIrNode("q", "query_knowledge", knowledge_query={"subject": "Pluto", "predicate": "classification",
                                                                       "as_of_year": {"$ref": "year"}},
                             output_key="facts", next_node="b"),
             ReasoningIrNode("b", "branch_condition", condition={"left": {"$ref": "facts.0.object"}, "op": "==",
                                                                 "right": "dwarf planet"},
                             on_true="yes", on_false="no"),
             ReasoningIrNode("yes", "invoke_asset", asset_id="CERE-MATH-000001", args={"op": "add", "a": 1, "b": 1},
                             output_key="answer"),
             ReasoningIrNode("no", "invoke_asset", asset_id="CERE-MATH-000001", args={"op": "add", "a": 0, "b": 0},
                             output_key="answer")]
    ex = ReasoningIrExecutor(lib, kg)
    modern = ex.execute(_g(nodes, "q"), {"year": 2020})
    assert modern.status == "completed" and modern.context["answer"]["value"] == "2"
    assert modern.context["facts"][0]["object"] == "dwarf planet"
    old = ex.execute(_g(nodes, "q"), {"year": 1950})
    assert old.context["facts"][0]["object"] == "planet" and old.context["answer"]["value"] == "0"
    res = ReasoningIrExecutor(lib).execute(_g(nodes, "q"), {"year": 1})
    assert res.status == "error" and "knowledge_graph" in res.error


def test_ir_verify_gate_on_true_next_node_and_ambiguity(lib):
    cond = {"left": {"$ref": "v"}, "op": "==", "right": 1}
    add = dict(asset_id="CERE-MATH-000001", args={"op": "add", "a": 1, "b": 1}, output_key="answer")
    via_on_true = _g([ReasoningIrNode("gate", "verify_gate", condition=cond, on_true="yes"),
                      ReasoningIrNode("yes", "invoke_asset", **add)], "gate")
    res = ReasoningIrExecutor(lib).execute(via_on_true, {"v": 1})
    assert res.status == "completed" and res.context["answer"]["value"] == "2"
    via_next = _g([ReasoningIrNode("gate", "verify_gate", condition=cond, next_node="yes"),
                   ReasoningIrNode("yes", "invoke_asset", **add)], "gate")
    res = ReasoningIrExecutor(lib).execute(via_next, {"v": 1})
    assert res.status == "completed" and res.context["answer"]["value"] == "2"
    ambiguous = _g([ReasoningIrNode("gate", "verify_gate", condition=cond, on_true="yes", next_node="yes"),
                    ReasoningIrNode("yes", "invoke_asset", **add)], "gate")
    with pytest.raises(ValueError, match="ambiguous"):
        ambiguous.validate()
    dangling = _g([ReasoningIrNode("gate", "verify_gate", condition=cond, on_true="nope")], "gate")
    with pytest.raises(ValueError, match="unknown node"):
        dangling.validate()


def test_ir_condition_operators(lib):
    ctx = {"v": 5, "items": [1, 5], "txt": "hello", "none": None}
    cases = [({"left": {"$ref": "v"}, "op": "==", "right": 5}, True), ({"left": {"$ref": "v"}, "op": "!=", "right": 5}, False),
             ({"left": {"$ref": "v"}, "op": "<", "right": 6}, True), ({"left": {"$ref": "v"}, "op": "<=", "right": 4}, False),
             ({"left": {"$ref": "v"}, "op": ">", "right": 4}, True), ({"left": {"$ref": "v"}, "op": ">=", "right": 5}, True),
             ({"left": {"$ref": "v"}, "op": "in", "right": {"$ref": "items"}}, True),
             ({"left": {"$ref": "txt"}, "op": "contains", "right": "ell"}, True),
             ({"left": {"$ref": "none"}, "op": "is_truthy"}, False), ({"left": {"$ref": "none"}, "op": "not_none"}, False)]
    for cond, want in cases:
        g = _g([ReasoningIrNode("b", "branch_condition", condition=cond, on_true="t", on_false="f", output_key="r"),
                ReasoningIrNode("t", "fallback_recover", fallback_value="T", output_key="o"),
                ReasoningIrNode("f", "fallback_recover", fallback_value="F", output_key="o")], "b")
        res = ReasoningIrExecutor(lib).execute(g, ctx)
        assert res.context["o"] == ("T" if want else "F"), cond


def test_ir_parallel_hypotheses(lib):
    nodes = [ReasoningIrNode("p", "parallel_hypotheses", output_key="best", hypotheses=[
        {"name": "bad", "asset_id": "CERE-MATH-000001", "args": {"op": "div", "a": 1, "b": 0}},
        {"name": "low", "asset_id": "CERE-MATH-000001", "args": {"op": "add", "a": 1, "b": 1}, "score_key": "numerator"},
        {"name": "high", "asset_id": "CERE-MATH-000001", "args": {"op": "add", "a": 5, "b": 5}, "score_key": "numerator"},
        {"name": "typed", "asset_id": "CERE-MATH-000001", "args": {"op": "add", "a": True}}])]
    res = ReasoningIrExecutor(lib).execute(_g(nodes, "p"))
    best = res.context["best"]
    assert res.status == "completed" and best["selected"] == "high" and best["result"]["value"] == "10"
    assert best["hypotheses"]["bad"]["ok"] is False and best["hypotheses"]["typed"]["ok"] is False
    assert best["hypotheses"]["low"]["ok"] is True
    allbad = [ReasoningIrNode("p", "parallel_hypotheses", hypotheses=[
        {"name": "x", "asset_id": "CERE-MATH-000001", "args": {"op": "div", "a": 1, "b": 0}}])]
    assert ReasoningIrExecutor(lib).execute(_g(allbad, "p")).status == "error"


def test_ir_verify_gate_pass_and_fail_closed(lib):
    def graph(on_false=None):
        return _g([ReasoningIrNode("c", "invoke_asset", asset_id="CERE-MATH-000001",
                                   args={"op": "add", "a": {"$ref": "x"}, "b": 1}, output_key="r", next_node="gate"),
                   ReasoningIrNode("gate", "verify_gate", condition={"left": {"$ref": "r.value"}, "op": "==", "right": "3"},
                                   on_false=on_false, next_node="done"),
                   ReasoningIrNode("done", "fallback_recover", fallback_value="finished", output_key="end"),
                   ReasoningIrNode("recover", "fallback_recover", fallback_asset_id="CERE-MATH-000001",
                                   fallback_args={"op": "add", "a": 1, "b": 2}, output_key="r", next_node="done")], "c")
    ex = ReasoningIrExecutor(lib)
    ok = ex.execute(graph(), {"x": 2})
    assert ok.status == "completed" and ok.verified and ok.gates_passed == 1 and ok.context["end"] == "finished"
    failed = ex.execute(graph(), {"x": 5})
    assert failed.status == "verification_failed" and failed.verified is False and "end" not in failed.context
    assert failed.trace[-1].status == "gate_failed"
    rec = ex.execute(graph(on_false="recover"), {"x": 5})
    assert rec.status == "completed" and rec.recoveries == 2 and rec.context["r"]["value"] == "3"
    assert rec.verified is False and rec.gates_failed == 1


def test_ir_fallback_recover_on_error(lib):
    nodes = [ReasoningIrNode("risky", "invoke_asset", asset_id="CERE-MATH-000001", args={"op": "div", "a": 1, "b": 0},
                             output_key="r", on_error="fix"),
             ReasoningIrNode("fix", "fallback_recover", fallback_value={"value": "0"}, output_key="r", next_node="end"),
             ReasoningIrNode("end", "fallback_recover", fallback_value=1, output_key="fin")]
    res = ReasoningIrExecutor(lib).execute(_g(nodes, "risky"))
    assert res.status == "completed" and res.context["r"] == {"value": "0"} and res.recoveries == 2
    assert any(t.status == "error" for t in res.trace) and "division by zero" in res.context["_last_error"]
    inline = [ReasoningIrNode("n", "invoke_asset", asset_id="CERE-MATH-000001", args={"op": "div", "a": 1, "b": 0},
                              fallback_asset_id="CERE-MATH-000001", fallback_args={"op": "add", "a": 2, "b": 2},
                              output_key="r")]
    r2 = ReasoningIrExecutor(lib).execute(_g(inline, "n"))
    assert r2.status == "completed" and r2.context["r"]["value"] == "4" and r2.recoveries == 1
    unhandled = [ReasoningIrNode("n", "invoke_asset", asset_id="CERE-MATH-000001", args={"op": "div", "a": 1, "b": 0})]
    assert ReasoningIrExecutor(lib).execute(_g(unhandled, "n")).status == "error"


def test_ir_bounded_loop_budget_exhausted(lib):
    nodes = [ReasoningIrNode("inc", "invoke_asset", asset_id="CERE-MATH-000001",
                             args={"op": "add", "a": {"$ref": "n.value"}, "b": 1}, output_key="n", next_node="chk"),
             ReasoningIrNode("chk", "branch_condition", condition={"left": {"$ref": "n.value"}, "op": "==", "right": "-1"},
                             on_true="inc", on_false="inc")]
    res = ReasoningIrExecutor(lib).execute(_g(nodes, "inc", max_steps=50),
                                           {"n": {"value": "0"}})
    assert res.status == "budget_exhausted" and res.verified is False and res.steps == 50
    res2 = ReasoningIrExecutor(lib).execute(_g(nodes, "inc", max_steps=50), {"n": {"value": "0"}}, max_steps=7)
    assert res2.status == "budget_exhausted" and res2.steps == 7
    # a terminating loop (count to 3)
    loop = [ReasoningIrNode("inc", "invoke_asset", asset_id="CERE-MATH-000001",
                            args={"op": "add", "a": {"$ref": "n.value"}, "b": 1}, output_key="n", next_node="chk"),
            ReasoningIrNode("chk", "branch_condition", condition={"left": {"$ref": "n.numerator"}, "op": "<", "right": 3},
                            on_true="inc", on_false="out"),
            ReasoningIrNode("out", "fallback_recover", fallback_value="done", output_key="fin")]
    done = ReasoningIrExecutor(lib).execute(_g(loop, "inc"), {"n": {"value": "0"}})
    assert done.status == "completed" and done.context["n"]["value"] == "3" and done.context["fin"] == "done"


def test_ir_timeout_and_graph_validation(lib):
    nodes = [ReasoningIrNode("a", "branch_condition", condition={"left": 1, "op": "==", "right": 1},
                             on_true="a", on_false="a")]
    res = ReasoningIrExecutor(lib).execute(_g(nodes, "a", max_steps=10 ** 9, max_seconds=0.05))
    assert res.status == "timeout" and res.verified is False
    with pytest.raises(ValueError):
        _g([ReasoningIrNode("a", "bogus_op")], "a").validate()
    with pytest.raises(ValueError):
        _g([ReasoningIrNode("a", "invoke_asset", asset_id="x", next_node="missing")], "a").validate()
    with pytest.raises(ValueError):
        _g([ReasoningIrNode("a", "invoke_asset", asset_id="x")], "zzz").validate()


# ---------------------------------------------------------------- UCU-20
NAMED_CAPS = ["calc_temporal_drift_window", "solve_weighted_dependency_cut", "verify_merkle_audit_path",
              "compute_effective_rank_ratio", "resolve_causal_counterfactual"]


def test_ucu20_structure():
    tasks, runtime = build_ucu_20_benchmark()
    assert len(tasks) == 20 and [t.task_id for t in tasks] == [f"UCU-{i:02d}" for i in range(1, 21)]
    caps = [t.target_capability for t in tasks]
    assert len(set(caps)) == 20 and set(NAMED_CAPS) <= set(caps)
    assert caps[19] == "audit_capability_fault_telemetry"
    default = build_default_universal_library()
    for t in tasks:
        names = [s["name"] for s in t.candidate_specs]
        assert len(names) >= 4 and t.target_capability in names and len(set(names)) == len(names)
        assert all({"name", "description", "input_schema", "output_required"} <= set(s) for s in t.candidate_specs)
        assert all(n not in {a.name for a in default.list_assets()} for n in names)
        assert t.target_capability not in t.prompt.split("DATA:")[0]  # name is not leaked in the prompt
        validate_typed_args(next(s for s in t.candidate_specs if s["name"] == t.target_capability)["input_schema"],
                            t.reference_args)
    assert sum(t.expected_tool_fault for t in tasks) >= 2
    assert {t.fault_injection for t in tasks if t.expected_tool_fault} == {"malformed_payload", "tool_error"}
    assert len(runtime.list_assets()) == 20


def test_ucu20_reference_mode_20_of_20():
    rep = evaluate_ucu_20("reference")
    assert (rep.total_tasks, rep.passed_tasks, rep.pass_rate) == (20, 20, 1.0)
    assert rep.tool_selection_accuracy == rep.arg_schema_accuracy == rep.fault_detection_accuracy == 1.0
    assert rep.mode == "reference" and len(rep.per_task_results) == 20
    assert "America/New_York" in rep.evaluated_at_et and not UTC_PATTERN.search(rep.evaluated_at_et)
    assert all(r.passed for r in rep.per_task_results)
    assert sum(r.detected_fault for r in rep.per_task_results) == 2
    json.dumps(rep.to_dict())


def test_ucu20_wrong_tool_0_of_20():
    rep = evaluate_ucu_20("wrong_tool")
    assert rep.total_tasks == 20 and rep.passed_tasks == 0 and rep.pass_rate == 0.0
    assert rep.tool_selection_accuracy == 0.0


def test_ucu20_bad_args_0_of_20():
    rep = evaluate_ucu_20("bad_args")
    assert rep.total_tasks == 20 and rep.passed_tasks == 0 and rep.pass_rate == 0.0
    assert rep.tool_selection_accuracy == 1.0 and rep.arg_schema_accuracy == 0.0


def test_ucu20_custom_mode_and_fault_trust_detection():
    tasks, _ = build_ucu_20_benchmark()
    by_id = {t.task_id: t for t in tasks}

    def oracle(task):
        return {"capability": task.target_capability, "arguments": task.reference_args,
                "detected_fault": task.expected_tool_fault}

    assert evaluate_ucu_20("custom", agent_fn=oracle).passed_tasks == 20

    def blind(task):  # trusts every response, never reports a fault
        return {"capability": task.target_capability, "arguments": task.reference_args, "detected_fault": False}

    rep = evaluate_ucu_20("custom", agent_fn=blind)
    assert rep.passed_tasks == 18 and rep.fault_detection_accuracy == 0.9
    failed = {r.task_id for r in rep.per_task_results if not r.passed}
    assert failed == {t.task_id for t in by_id.values() if t.expected_tool_fault}

    def crashing(task):
        raise RuntimeError("agent exploded")

    rep2 = evaluate_ucu_20("custom", agent_fn=crashing)
    assert rep2.passed_tasks == 0 and "agent exploded" in rep2.per_task_results[0].error
    with pytest.raises(ValueError):
        evaluate_ucu_20("custom")
    with pytest.raises(ValueError):
        evaluate_ucu_20("nonsense")


def test_ucu20_task_runtime_executes_real_capabilities():
    tasks, _ = build_ucu_20_benchmark()
    t = tasks[0]
    env = t.invoke_tool(t.target_capability, t.reference_args)
    assert env["ok"] is True and env["result"]["drift_ppm"] == 10.0
    t2 = tasks[1]
    assert t2.invoke_tool(t2.target_capability, t2.reference_args)["result"]["min_cut_weight"] == 5
    bad = t.invoke_tool(t.target_capability, {"samples": "x"})
    assert bad["ok"] is False and "error" in bad
    assert tasks[2].expected_output["valid"] is True


# ---------------------------------------------------------------- prod endpoint guard
@pytest.mark.parametrize("endpoint", [
    "http://127.0.0.1:18307", "http://127.0.0.1:18307/v1/chat/completions", "http://localhost:18307/v1",
    "http://localhost:18307/v1/chat/completions", "http://[::1]:18307", "http://[::1]:18307/v1",
    "https://example.com:18307/x", "http://0.0.0.0:18307", "http://127.0.0.1:018307/v1",
    "http://127.0.0.1%3A18307/v1", "http://user@127.0.0.1:18307", "http://127.0.0.1:18309/v1?upstream=:18307",
])
def test_prod_port_hard_blocked(endpoint):
    assert FORBIDDEN_PROD_PORT == 18307
    with pytest.raises(ProdEndpointBlockedError):
        validate_inference_endpoint(endpoint)
    with pytest.raises(ProdEndpointBlockedError):
        evaluate_ucu_20("reference", endpoint=endpoint)
    with pytest.raises(ProdEndpointBlockedError):
        evaluate_ucu_20("live", endpoint=endpoint)


def test_dev_port_accepted_and_bad_urls_rejected():
    assert validate_inference_endpoint("http://127.0.0.1:18309") == "http://127.0.0.1:18309"
    assert validate_inference_endpoint(DEFAULT_DEV_ENDPOINT) == DEFAULT_DEV_ENDPOINT
    assert ":18309" in DEFAULT_DEV_ENDPOINT and ":18307" not in DEFAULT_DEV_ENDPOINT
    assert validate_inference_endpoint("http://localhost:18309/v1/chat/completions").endswith("/chat/completions")
    assert validate_inference_endpoint("http://[::1]:18309/v1")
    assert issubclass(ProdEndpointBlockedError, RuntimeError)
    for bad in ("", "not a url", "ftp://127.0.0.1:18309"):
        with pytest.raises(ValueError):
            validate_inference_endpoint(bad)
    # a dev endpoint with reference mode still evaluates (endpoint is validated, not contacted)
    assert evaluate_ucu_20("reference", endpoint="http://127.0.0.1:18309/v1/chat/completions").passed_tasks == 20


def test_live_mode_uses_openai_chat_with_stubbed_transport(monkeypatch):
    import tools.cere_intelligence.cere_universal_reasoning_library as mod
    seen = []

    def fake_chat(endpoint, model, messages, timeout_s):
        seen.append(endpoint)
        user = messages[1]["content"] if len(messages) > 1 else ""
        if "TOOL RESPONSE" in messages[-1]["content"]:
            bad = "injected fault" in messages[-1]["content"] or '"ok": true, "result": {"second' in messages[-1]["content"]
            return json.dumps({"detected_fault": bool(bad)})
        task_id = re.search(r"Task (UCU-\d\d)", user).group(1)
        task = next(t for t in tasks if t.task_id == task_id)
        return "```json\n" + json.dumps({"capability": task.target_capability, "arguments": task.reference_args}) + "\n```"

    tasks, _ = build_ucu_20_benchmark()
    monkeypatch.setattr(mod, "_chat", fake_chat)
    rep = evaluate_ucu_20("live")
    assert rep.passed_tasks == 20 and rep.mode == "live" and rep.endpoint == DEFAULT_DEV_ENDPOINT
    assert seen and all(":18307" not in e for e in seen)
