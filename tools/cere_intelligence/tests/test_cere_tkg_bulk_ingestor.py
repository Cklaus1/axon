"""Tests for the CERE TKG v2 bulk ingestor (store, FTS5, adapters, pack, publisher, CLI)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

# Make `tools.*` importable when pytest is launched without `python -m` (e.g. via `uv run pytest`).
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence import cere_tkg_bulk_ingestor as tkg  # noqa: E402
from tools.cere_intelligence.cere_knowledge_graph_v1 import (  # noqa: E402
    KnowledgeAsset,
    TemporalKnowledgeGraph,
    build_curated_seed_corpus,
    now_et,
)
from tools.cere_intelligence.cere_tkg_bulk_ingestor import (  # noqa: E402
    REQUIRED_PACK_DOMAINS,
    SnapshotVerificationError,
    TemporalKnowledgeStoreV2,
    assert_local_wal_safe,
    build_expanded_authoritative_pack,
    canonical_dedup_hash,
    iter_cve_nvd_claims,
    iter_mitre_attack_stix_claims,
    iter_wikidata_jsonl_claims,
    main,
    publish_nas_snapshot,
)

UTC_RE = re.compile(r"\bUTC\b")


def no_utc(text: str) -> None:
    assert not UTC_RE.search(text), "UTC token leaked"
    assert "+00:00" not in text


def claim(subject="Widget", predicate="size", obj="big", vf=None, vt=None, status="verified",
          domain="testing", **kw) -> KnowledgeAsset:
    return KnowledgeAsset(
        asset_id=kw.pop("asset_id", ""), domain=domain, subdomain=kw.pop("subdomain", "unit"),
        claim_type="factual", subject=subject, predicate=predicate, object=obj,
        valid_from_year=vf, valid_to_year=vt, verification_status=status,
        provenance_model_or_uri=kw.pop("prov", "Wikidata"), confidence=0.9, **kw)


@pytest.fixture
def store(tmp_path):
    s = TemporalKnowledgeStoreV2(tmp_path / "tkg.sqlite")
    yield s
    s.close()


@pytest.fixture
def mem():
    s = TemporalKnowledgeStoreV2(":memory:")
    yield s
    s.close()


@pytest.fixture(scope="module")
def pack():
    return build_expanded_authoritative_pack()


@pytest.fixture(scope="module")
def pack_store(tmp_path_factory, pack):
    s = TemporalKnowledgeStoreV2(tmp_path_factory.mktemp("packdb") / "pack.sqlite")
    s.ingest_stream(pack)
    yield s
    s.close()


@pytest.fixture(scope="module")
def big_store(tmp_path_factory):
    s = TemporalKnowledgeStoreV2(tmp_path_factory.mktemp("bigdb") / "big.sqlite")
    s.ingest_stream(tkg.iter_synthetic_claims(10000, 7), chunk_size=2500)
    s.analyze()
    yield s
    s.close()


# --------------------------------------------------------------------------------------
# Store / schema / v1 compatibility
# --------------------------------------------------------------------------------------
def test_schema_has_indexes_fts_triggers_and_user_version(store):
    names = {r[0] for r in store._conn.execute("SELECT name FROM sqlite_master")}
    for n in ("idx_ka_subject_temporal", "idx_ka_subject_key_temporal", "idx_ka_domain_status",
              "idx_ka_dedup_hash", "claims_fts", "ka_fts_ai", "ka_fts_ad", "ka_fts_au"):
        assert n in names
    assert store._conn.execute("PRAGMA user_version").fetchone()[0] == 2
    assert store._conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_v1_database_is_upgraded_with_hash_backfill_and_fts_rebuild(tmp_path):
    path = tmp_path / "legacy.sqlite"
    v1 = TemporalKnowledgeGraph(path)
    v1.ingest_authoritative_claims([claim("Pluto", "classification", "planet", 1930, 2005),
                                    claim("Pluto", "classification", "dwarf planet", 2006)])
    v1.close()
    s = TemporalKnowledgeStoreV2(path)
    try:
        assert s._conn.execute(
            "SELECT COUNT(*) FROM knowledge_assets WHERE dedup_hash IS NULL").fetchone()[0] == 0
        assert s.fts_in_sync()
        assert [r["object"] for r in s.search_fts("Pluto", as_of_year=2010)] == ["dwarf planet"]
    finally:
        s.close()


def test_v1_methods_still_work_on_v2_store(store):
    rep = store.ingest_authoritative_claims([claim("Gadget", "color", "red")])
    assert rep["inserted"] == 1 and rep["llm_tokens_used"] == 0
    assert store._conn.execute(
        "SELECT COUNT(*) FROM knowledge_assets WHERE dedup_hash IS NULL").fetchone()[0] == 0
    assert store.get_asset(rep["asset_ids"][0]).object == "red"
    assert store.count() == 1
    assert store.fts_in_sync()
    report = store.load_curated_seed_corpus()
    assert report["inserted"] > 100
    assert store.fts_in_sync()


def test_in_memory_store_works(mem):
    mem.ingest_stream([claim()])
    assert mem.count_claims() == 1


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "5"])
def test_chunk_size_validation(mem, bad):
    with pytest.raises(ValueError):
        mem.ingest_stream([claim()], chunk_size=bad)


# --------------------------------------------------------------------------------------
# Dedup hash and bulk ingest accounting
# --------------------------------------------------------------------------------------
def test_dedup_hash_normalizes_case_and_whitespace_but_is_sensitive():
    h = canonical_dedup_hash("Pluto", "classification", "planet", 1930, 2005)
    assert h == canonical_dedup_hash("  PLUTO ", "Classification", " Planet", 1930, 2005, "GLOBAL")
    assert re.fullmatch(r"[0-9a-f]{64}", h)
    assert h != canonical_dedup_hash("Pluto", "classification", "planet", 1930, 2006)
    assert h != canonical_dedup_hash("Pluto", "classification", "planet", 1930, 2005, "mars")
    assert h != canonical_dedup_hash("Pluto", "classification", "dwarf planet", 1930, 2005)


def test_ingest_is_idempotent_and_uses_zero_llm_tokens(store):
    items = [claim(f"S{i}", "p", f"o{i}") for i in range(25)]
    first = store.ingest_stream(items, chunk_size=7)
    second = store.ingest_stream(items, chunk_size=7)
    assert (first.read, first.inserted, first.deduplicated) == (25, 25, 0)
    assert (second.read, second.inserted, second.deduplicated) == (25, 0, 25)
    assert first.chunks == 4 and first.chunk_size == 7 and first.total_claims == 25
    assert store.stats()["llm_tokens_used"] == 0
    assert first["llm_tokens_used"] == 0 and first.get("nope", 5) == 5
    assert store.fts_in_sync()
    no_utc(json.dumps(first.to_dict()))


def test_in_stream_duplicates_are_counted_and_ids_are_sequential(store):
    items = [claim("A", "p", "x"), claim("A", "p", "x"), claim("B", "p", "y", asset_id="CERE-KNOWLEDGE-000001")]
    st = store.ingest_stream(items)
    assert (st.read, st.inserted, st.deduplicated) == (3, 2, 1)
    assert [a.asset_id for a in store.all_assets()] == ["CERE-KNOWLEDGE-000001", "CERE-KNOWLEDGE-000002"]


def test_colliding_incoming_ids_are_reassigned_by_default(store):
    a = claim("A", "p", "x", asset_id="CERE-KNOWLEDGE-000005")
    b = claim("B", "p", "y", asset_id="CERE-KNOWLEDGE-000005")
    st = store.ingest_stream([a, b])
    assert st.inserted == 2 and store.count() == 2


def test_ingest_accepts_dicts_and_skip_invalid(store):
    items = [{"subject": "D1", "predicate": "p", "object": "o"}, {"subject": "", "predicate": "p", "object": "o"},
             {"predicate": "p"}, claim("D2", "p", "o")]
    with pytest.raises(ValueError):
        store.ingest_stream(items)
    assert store.count() == 0  # first chunk rolled back before any insert
    st = store.ingest_stream(items, skip_invalid=True)
    assert (st.read, st.inserted, st.invalid) == (4, 2, 2)


def test_partial_failure_keeps_earlier_chunks_and_rerun_is_idempotent(store):
    good = [claim(f"G{i}", "p", "o") for i in range(10)]

    def gen():
        yield from good
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        store.ingest_stream(gen(), chunk_size=5)
    # the failing chunk read raised before the 3rd chunk could commit; the two full chunks persisted
    assert store.count() == 10
    st = store.ingest_stream(good, chunk_size=5)
    assert st.inserted == 0 and st.deduplicated == 10


def test_integrity_error_falls_back_to_row_inserts(store):
    # a row written through the raw v1 path has a NULL dedup_hash: the hash prefilter cannot see it,
    # but v1's UNIQUE dedup_key still collides, so the chunk falls back to per-row INSERT OR IGNORE
    legacy = claim("Legacy", "p", "o", asset_id="CERE-KNOWLEDGE-000001")
    with store._conn:
        TemporalKnowledgeGraph._insert(store, legacy)
    assert store._conn.execute("SELECT dedup_hash FROM knowledge_assets").fetchone()[0] is None
    st = store.ingest_stream([claim("Legacy", "p", "o"), claim("Fresh1", "p", "o"), claim("Fresh2", "p", "o")])
    assert (st.read, st.inserted, st.deduplicated) == (3, 2, 1)
    assert store.count_claims() == 3 and store.fts_in_sync()


# --------------------------------------------------------------------------------------
# FTS search
# --------------------------------------------------------------------------------------
def test_fts_ranking_prefers_subject_hits(store):
    store.ingest_stream([claim("Quasar", "kind", "bright object"), claim("Telescope", "observes", "quasar light"),
                         claim("Rock", "kind", "stone")])
    hits = store.search_fts("quasar")
    assert [h["subject"] for h in hits][0] == "Quasar"
    assert len(hits) == 2 and hits[0]["bm25"] <= hits[1]["bm25"]


@pytest.mark.parametrize("q", [
    "HTTP/1.1", "CVE-2024-3094", "CWE-787", "T1059.001", 'say "hello"', "a:b", "(paren)", "star*", "^caret",
    "--", "AND", "OR", "NOT", "NEAR", "foo AND bar OR baz", "naïve café", "日本語", "'; DROP TABLE x; --",
    "NEAR(a b)", "col:val", "{x}", "",  "   ", "!!!", "_",
])
def test_fts_special_characters_never_raise(pack_store, q):
    res = pack_store.search_fts(q)
    assert isinstance(res, list)


def test_fts_match_query_shapes():
    f = tkg._fts_match_query
    assert f("HTTP/1.1") == '"HTTP 1 1"'
    assert f("T1059.001 PowerShell") == '"T1059 001" "PowerShell"'
    assert f("AND NOT") == '"AND" "NOT"'
    assert f("") is None and f("  --  ") is None
    assert f('a "b"', "OR") == '"a" OR "b"'


def test_fts_exact_hits_do_not_cross_match(pack_store):
    hits = pack_store.search_fts("T1059.001", limit=50)
    assert hits and all("T1059.001" in (h["subject"], h["object"]) for h in hits)
    assert not any("T1059.002" in (h["subject"], h["object"]) for h in hits)
    assert {h["subject"] for h in hits} >= {"T1059.001"}
    assert any(h["subject"] == "T1059.002" for h in pack_store.search_fts("T1059.002"))
    assert pack_store.search_fts("CVE-2024-3094")[0]["subject"] in ("CVE-2024-3094", "xz backdoor")


def test_fts_fallback_any(store):
    store.ingest_stream([claim("Zorbal", "has", "wings")])
    assert store.search_fts("zorbal nonexistentword") == []
    assert len(store.search_fts("zorbal nonexistentword", fallback_any=True)) == 1


def test_fts_filters_and_argument_validation(pack_store):
    only = pack_store.search_fts("Execution", domain="cybersecurity", limit=5)
    assert only and {h["domain"] for h in only} == {"cybersecurity"}
    assert len(pack_store.search_fts("Execution", limit=3)) <= 3
    for bad in (dict(limit=0), dict(limit=True), dict(as_of_year="1999"), dict(as_of_year=True),
                dict(verification_status="bogus")):
        with pytest.raises(ValueError):
            pack_store.search_fts("x", **bad)


def test_search_default_hides_contradicted_and_deprecated(store):
    store.ingest_stream([claim("Mythic", "claim", "flat", status="contradicted"),
                         claim("Mythic", "claim", "round"),
                         claim("Mythic", "claim", "old", status="deprecated")])
    assert [h["object"] for h in store.search_fts("mythic")] == ["round"]
    assert [h["object"] for h in store.search_fts("mythic", verification_status="contradicted")] == ["flat"]
    assert [h["object"] for h in store.search_fts("mythic", verification_status="deprecated")] == ["old"]


# --------------------------------------------------------------------------------------
# Temporal correctness
# --------------------------------------------------------------------------------------
def test_pluto_temporal_no_leak_through_both_paths(pack_store):
    for fn in (lambda y: [r["object"] for r in pack_store.search_fts("Pluto classification", as_of_year=y)],
               lambda y: [a.object for a in pack_store.query_at_time("Pluto", "classification", y)]):
        assert fn(1950) == ["planet"]
        assert fn(2010) == ["dwarf planet"]
        assert fn(1900) == []


def test_temporal_boundaries_are_inclusive(store):
    store.ingest_stream([claim("Edge", "state", "a", 1990, 2000), claim("Edge", "state", "b", 2001, None)])
    got = lambda y: [a.object for a in store.query_at_time("Edge", as_of_year=y)]  # noqa: E731
    assert got(1989) == [] and got(1990) == ["a"] and got(2000) == ["a"]
    assert got(2001) == ["b"] and got(3000) == ["b"]
    assert [h["object"] for h in store.search_fts("edge", as_of_year=2000)] == ["a"]
    assert [h["object"] for h in store.search_fts("edge", as_of_year=2001)] == ["b"]


def test_query_at_time_v1_signature_filters_and_status_semantics(store):
    store.ingest_stream([claim("Rocky", "hardness", "soft", status="contradicted"),
                         claim("Rocky", "hardness", "hard"), claim("Rocky", "hardness", "maybe", status="pending"),
                         claim("Rocky", "hardness", "gone", status="deprecated"),
                         claim("Rocky", "origin", "volcano", domain="geo")])
    assert [a.object for a in store.query_at_time("Rocky", "hardness")] == ["hard"]
    assert {a.object for a in store.query_at_time("rocky", "hardness", None, False)} == {"hard", "maybe", "gone"}
    assert "soft" in {a.object for a in store.query_at_time("Rocky", "hardness", None, False,
                                                            include_contradicted=True)}
    assert [a.object for a in store.query_at_time("Rocky", domain="geo")] == ["volcano"]
    assert store.query_at_time("Nobody") == []
    with pytest.raises(ValueError):
        store.query_at_time("Rocky", as_of_year="x")


def test_explain_query_plan_uses_composite_index(pack_store):
    plan = " ".join(r[3] for r in pack_store._conn.execute(
        "EXPLAIN QUERY PLAN SELECT * FROM knowledge_assets WHERE subject_key = ? "
        "AND (valid_from_year IS NULL OR valid_from_year <= ?)", ("pluto", 2000)))
    assert "idx_ka_subject_key_temporal" in plan or "idx_ka_subject_predicate" in plan
    plan2 = " ".join(r[3] for r in pack_store._conn.execute(
        "EXPLAIN QUERY PLAN SELECT * FROM knowledge_assets WHERE domain = ? AND verification_status = ?",
        ("chemistry", "verified")))
    assert "idx_ka_domain_status" in plan2


def test_fts_stays_in_sync_on_update_delete_and_rebuild(store):
    store.ingest_stream([claim("Sync", "p", "alpha"), claim("Other", "p", "beta")])
    with store._conn:
        store._conn.execute("UPDATE knowledge_assets SET object = 'gamma' WHERE subject = 'Sync'")
    assert [h["object"] for h in store.search_fts("gamma")] == ["gamma"]
    assert store.search_fts("alpha") == []
    with store._conn:
        store._conn.execute("DELETE FROM knowledge_assets WHERE subject = 'Other'")
    assert store.search_fts("beta") == [] and store.fts_in_sync()
    store.rebuild_fts()
    assert store.fts_in_sync() and len(store.search_fts("sync")) == 1


# --------------------------------------------------------------------------------------
# Aggregates
# --------------------------------------------------------------------------------------
def test_histogram_stats_and_counts(store):
    store.ingest_stream([claim("A", "p", "1", domain="zeta"), claim("B", "p", "1", domain="alpha"),
                         claim("C", "p", "1", domain="alpha"), claim("D", "p", "1", domain="beta", status="pending"),
                         claim("E", "p", "1", domain="beta", status="contradicted")])
    assert list(store.domain_histogram().items()) == [("alpha", 2), ("beta", 2), ("zeta", 1)]
    s = store.stats()
    assert (s["claim_count"], s["verified_count"], s["pending_count"], s["contradicted_count"]) == (5, 3, 1, 1)
    assert s["deprecated_count"] == 0 and s["fts_rows"] == 5 and s["schema_version"] == 2
    assert s["llm_tokens_used"] == 0
    assert store.count_claims() == 5 and store.count_claims("alpha") == 2
    assert store.count_claims("beta", "pending") == 1 and store.count_claims(verification_status="verified") == 3
    assert "EST" in s["generated_at_et"] or "EDT" in s["generated_at_et"]
    no_utc(json.dumps(s))


def test_checkpoint_and_measure_latency(pack_store):
    ck = pack_store.checkpoint_truncate()
    assert set(ck) == {"busy", "log", "checkpointed"} and ck["busy"] == 0
    lat = pack_store.measure_latency(samples=20, seed=1)
    assert lat["samples"] == 20 and lat["p50_ms"] <= lat["p95_ms"] <= lat["max_ms"]
    assert pack_store.measure_latency(samples=0)["samples"] == 0
    with pytest.raises(ValueError):
        pack_store.measure_latency(samples=-1)


def test_ten_thousand_row_latency_and_correctness(big_store):
    assert big_store.count_claims() == 10000
    assert big_store.fts_in_sync()
    lat = big_store.measure_latency(samples=200)
    assert lat["p50_ms"] < 15 and lat["p95_ms"] < 50
    import time
    subj = "Ent0000042"
    times = []
    for y in range(1990, 2010):
        t = time.perf_counter()
        q = big_store.query_at_time(subj, "status", y)
        f = big_store.search_fts(subj, as_of_year=y)
        times.append((time.perf_counter() - t) * 1000 / 2)
        assert len(q) == 1 and len(f) == 1 and q[0].object == f[0]["object"]
    assert sorted(times)[int(len(times) * 0.95) - 1] < 50


def test_benchmark_scale_shape_accuracy_and_cleanup(tmp_path):
    res = tkg.benchmark_scale(2000, samples=50, db_dir=tmp_path)
    assert res["n"] == 2000 and res["temporal_accuracy"] == 1.0
    assert res["scratch_removed"] is True and res["llm_tokens_used"] == 0
    for k in ("ingest", "query_at_time", "search_fts", "meets_5ms_p95", "benchmarked_at_et"):
        assert k in res
    assert res["ingest"]["inserted"] == 2000 and res["query_at_time"]["samples"] == 50
    assert not list(tmp_path.glob("tkg-bench-*"))
    no_utc(json.dumps(res))
    with pytest.raises(ValueError):
        tkg.benchmark_scale(0)


# --------------------------------------------------------------------------------------
# Wikidata adapter
# --------------------------------------------------------------------------------------
def _snak(value, typ="string", prop="P1"):
    return {"snaktype": "value", "property": prop, "datavalue": {"value": value, "type": typ}}


def _time(t):
    return _snak({"time": t, "precision": 9}, "time")


def _entity_snak(qid):
    return _snak({"entity-type": "item", "id": qid}, "wikibase-entityid")


def _write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def _full_entity():
    return {
        "id": "Q64", "labels": {"en": {"language": "en", "value": "Berlin"}},
        "claims": {
            "P17": [{"mainsnak": _entity_snak("Q183"), "rank": "normal",
                     "qualifiers": {"P580": [_time("+1990-10-03T00:00:00Z")]},
                     "references": [{"snaks": {"P248": [_entity_snak("Q36578")]}}]},
                    {"mainsnak": _entity_snak("Q16957"), "rank": "normal",
                     "qualifiers": {"P580": [_time("+1949-10-07T00:00:00Z")], "P582": [_time("+1990-10-02T00:00:00Z")]}},
                    {"mainsnak": _entity_snak("Q999"), "rank": "deprecated"}],
            "P571": [{"mainsnak": _time("+1237-01-01T00:00:00Z"), "rank": "normal"}],
            "P1082": [{"mainsnak": _snak({"amount": "+3677472", "unit": "http://www.wikidata.org/entity/Q11573"}, "quantity")}],
            "P1448": [{"mainsnak": _snak({"text": "Berlin", "language": "de"}, "monolingualtext")}],
            "P625": [{"mainsnak": _snak({"latitude": 52.52, "longitude": 13.405}, "globecoordinate")}],
            "P856": [{"mainsnak": _snak("https://berlin.de")}],
            "P6": [{"mainsnak": {"snaktype": "somevalue", "property": "P6"}}],
            "P9999": [{"mainsnak": _snak("custom")}],
        },
    }


def test_wikidata_full_entity(tmp_path):
    f = _write_jsonl(tmp_path / "wd.jsonl", [_full_entity()])
    claims = list(iter_wikidata_jsonl_claims(f, labels={"Q183": "Germany", "Q16957": "East Germany"}))
    by = {(c.predicate, c.object): c for c in claims}
    assert ("country", "Germany") in by and by[("country", "Germany")].valid_from_year == 1990
    east = by[("country", "East Germany")]
    assert (east.valid_from_year, east.valid_to_year) == (1949, 1990)
    assert east.claim_type == "relational"
    assert not any(c.object == "Q999" for c in claims)  # deprecated rank skipped
    assert by[("inception", "1237-01-01")].claim_type == "factual"
    assert by[("population", "3677472 Q11573")]
    assert by[("official_name", "Berlin")]
    assert by[("coordinate_location", "52.52, 13.405")]
    assert by[("P9999", "custom")].subject == "Berlin"
    assert not any(c.predicate == "head_of_government" for c in claims)  # somevalue skipped
    prov = by[("country", "Germany")].provenance_model_or_uri
    assert prov.startswith("Wikidata Q64") and "Q36578" in prov
    assert by[("country", "Germany")].external_sources == ["https://www.wikidata.org/wiki/Q64"]
    assert all(c.source_type == "authoritative_direct" and c.verification_status == "verified" for c in claims)
    assert all(is_auth for is_auth in [tkg.is_authoritative_provenance(c.provenance_model_or_uri) for c in claims])
    no_utc(json.dumps([c.to_dict() for c in claims]))


def test_wikidata_bce_point_in_time_and_ingest_plus_query(tmp_path, store):
    ent = {"id": "Q1", "labels": {"en": {"value": "Battle"}}, "claims": {
        "P31": [{"mainsnak": _entity_snak("Q178561"), "rank": "normal",
                 "qualifiers": {"P580": [_time("-0490-09-12T00:00:00Z")], "P582": [_time("-0480-01-01T00:00:00Z")]}}],
        "P1082": [{"mainsnak": _snak("5"), "qualifiers": {"P585": [_time("+2001-01-01T00:00:00Z")]}}]}}
    f = _write_jsonl(tmp_path / "bce.jsonl", [ent])
    claims = list(iter_wikidata_jsonl_claims(f))
    c = next(x for x in claims if x.predicate == "instance_of")
    assert (c.valid_from_year, c.valid_to_year) == (-490, -480)
    pit = next(x for x in claims if x.predicate == "population")
    assert (pit.valid_from_year, pit.valid_to_year) == (2001, 2001)
    st = store.ingest_stream(iter_wikidata_jsonl_claims(f))
    assert st.inserted == 2
    assert [a.object for a in store.query_at_time("Battle", "instance_of", -485)] == ["Q178561"]
    assert store.query_at_time("Battle", "instance_of", -479) == []
    assert [h["object"] for h in store.search_fts("Battle", as_of_year=-485, domain="wikidata")] == ["Q178561"]


def test_wikidata_simplified_variants_and_dump_array(tmp_path):
    recs = [
        {"qid": "Q1", "subject": "Ceylon", "predicate": "official_name", "object": "Dominion of Ceylon",
         "qualifiers": {"P580": "+1948-02-04T00:00:00Z", "P582": {"time": "+1971-12-31T00:00:00Z"}}},
        {"qid": "Q2", "subject": "Alpha", "predicate": "p", "object": "o", "valid_from_year": 1900, "valid_to_year": 1950},
        {"qid": "Q3", "subject": "Beta", "predicate": "p", "object": "o", "start_time": "+1800-01-01T00:00:00Z",
         "end_time": "+1810-01-01T00:00:00Z"},
        {"qid": "Q4", "subject": "Gamma", "predicate": "p", "object": "o", "qualifiers": {"P585": [1999]}},
        {"qid": "Q5", "subject": "Delta", "predicate": "p", "object": "o"},
    ]
    f = tmp_path / "dump.json"
    f.write_text("[\n" + ",\n".join(json.dumps(r) for r in recs) + "\n]\n", encoding="utf-8")
    got = {c.subject: (c.valid_from_year, c.valid_to_year, c.claim_type) for c in iter_wikidata_jsonl_claims(f)}
    assert got["Ceylon"] == (1948, 1971, "historical")
    assert got["Alpha"] == (1900, 1950, "historical")
    assert got["Beta"] == (1800, 1810, "historical")
    assert got["Gamma"] == (1999, 1999, "historical")
    assert got["Delta"] == (None, None, "factual")
    # the whole document form and JSONL form agree
    whole = tmp_path / "whole.json"
    whole.write_text(json.dumps(recs), encoding="utf-8")
    jl = _write_jsonl(tmp_path / "x.jsonl", recs)
    assert len(list(iter_wikidata_jsonl_claims(whole))) == len(list(iter_wikidata_jsonl_claims(jl))) == 5


def test_wikidata_invalid_window_and_malformed_lines_lenient_vs_strict(tmp_path):
    lines = [json.dumps({"qid": "Q1", "subject": "Ok", "predicate": "p", "object": "o"}), "{not json",
             json.dumps({"qid": "Q2", "subject": "Bad", "predicate": "p", "object": "o",
                         "valid_from_year": 2000, "valid_to_year": 1900})]
    f = tmp_path / "bad.jsonl"
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert [c.subject for c in iter_wikidata_jsonl_claims(f)] == ["Ok"]
    with pytest.raises(ValueError, match="line 2"):
        list(iter_wikidata_jsonl_claims(f, strict=True))
    f2 = _write_jsonl(tmp_path / "w.jsonl", [{"qid": "Q2", "subject": "Bad", "predicate": "p",
                                                         "object": "o", "valid_from_year": 2000, "valid_to_year": 1900}])
    with pytest.raises(ValueError):
        list(iter_wikidata_jsonl_claims(f2, strict=True))


def test_year_from_time_helper():
    y = tkg._year_from_time
    assert y("+2001-01-01T00:00:00Z") == 2001 and y("-0490-09-12T00:00:00Z") == -490
    assert y(1999) == 1999 and y({"time": "+0044-03-15T00:00:00Z"}) == 44 and y(["+1900-01-01"]) == 1900
    assert y(None) is None and y(True) is None and y("n/a") is None


# --------------------------------------------------------------------------------------
# MITRE ATT&CK adapter
# --------------------------------------------------------------------------------------
def _stix_bundle():
    def ref(i, src="mitre-attack"):
        return [{"source_name": src, "external_id": i, "url": f"https://attack.mitre.org/{i}"}]
    return {"type": "bundle", "objects": [
        {"type": "x-mitre-tactic", "id": "x-mitre-tactic--1", "name": "Execution", "x_mitre_shortname": "execution",
         "external_references": ref("TA0002"), "created": "2018-10-17T00:14:20.652Z", "modified": "2019-07-19T17:42:06.087Z"},
        {"type": "attack-pattern", "id": "attack-pattern--1", "name": "Command and Scripting Interpreter",
         "external_references": ref("T1059"), "created": "2017-05-31T21:30:19.735Z", "modified": "2023-03-30T21:01:06.120Z",
         "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "execution"}],
         "x_mitre_platforms": ["Windows", "Linux"]},
        {"type": "attack-pattern", "id": "attack-pattern--2", "name": "PowerShell", "external_references": ref("T1059.001"),
         "created": "2020-01-01T00:00:00Z", "modified": "2023-01-01T00:00:00Z",
         "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "execution"}],
         "x_mitre_platforms": ["Windows"]},
        {"type": "attack-pattern", "id": "attack-pattern--3", "name": "Old Technique", "revoked": True,
         "external_references": ref("T1001"), "created": "2010-01-01T00:00:00Z", "modified": "2015-06-01T00:00:00Z"},
        {"type": "attack-pattern", "id": "attack-pattern--4", "name": "Deprecated Thing", "x_mitre_deprecated": True,
         "external_references": ref("T1002", "mitre-mobile-attack"), "created": "2011-01-01T00:00:00Z",
         "modified": "2016-06-01T00:00:00Z"},
        {"type": "course-of-action", "id": "course-of-action--1", "name": "Execution Prevention",
         "external_references": ref("M1038"), "created": "2018-10-17T00:14:20.652Z", "modified": "2019-07-19T17:42:06.087Z"},
        {"type": "relationship", "relationship_type": "mitigates", "source_ref": "course-of-action--1",
         "target_ref": "attack-pattern--2", "created": "2018-10-17T00:14:20.652Z", "modified": "2019-07-19T17:42:06.087Z"},
        {"type": "relationship", "relationship_type": "mitigates", "source_ref": "course-of-action--1",
         "target_ref": "attack-pattern--missing", "created": "2018-10-17T00:14:20.652Z"},
        {"type": "relationship", "relationship_type": "subtechnique-of", "source_ref": "attack-pattern--2",
         "target_ref": "attack-pattern--1", "created": "2020-01-01T00:00:00Z"},
        {"type": "identity", "id": "identity--1", "name": "MITRE"},
    ]}


def test_mitre_adapter_claims(tmp_path):
    f = tmp_path / "attack.json"
    f.write_text(json.dumps(_stix_bundle()), encoding="utf-8")
    claims = list(iter_mitre_attack_stix_claims(f))
    idx = {(c.subject, c.predicate, c.object): c for c in claims}
    assert ("TA0002", "tactic_name", "Execution") in idx and ("TA0002", "tactic_shortname", "execution") in idx
    assert ("T1059.001", "technique_name", "PowerShell") in idx
    assert ("T1059.001", "tactic", "Execution") in idx
    assert ("T1059", "platform", "Linux") in idx and ("T1059.001", "platform", "Windows") in idx
    assert ("T1059.001", "subtechnique_of", "T1059") in idx
    assert ("M1038", "mitigation_name", "Execution Prevention") in idx
    assert ("M1038", "mitigates", "T1059.001") in idx and ("T1059.001", "mitigated_by", "M1038") in idx
    assert not any("missing" in c.object for c in claims)  # orphan edge skipped
    assert len([c for c in claims if c.predicate in ("mitigates", "mitigated_by")]) == 2
    assert not any(c.subject == "T1059.001" and c.predicate == "subtechnique_of" and c.object != "T1059" for c in claims)
    c = idx[("T1059.001", "technique_name", "PowerShell")]
    assert c.valid_from_year == 2020 and c.verification_status == "verified"
    assert c.provenance_model_or_uri == "MITRE ATT&CK T1059.001" and c.domain == "cybersecurity"
    assert c.external_sources == ["https://attack.mitre.org/T1059.001"]
    for sid, vf, vt in (("T1001", 2010, 2015), ("T1002", 2011, 2016)):
        d = idx[(sid, "technique_name", "Old Technique" if sid == "T1001" else "Deprecated Thing")]
        assert d.verification_status == "deprecated" and (d.valid_from_year, d.valid_to_year) == (vf, vt)
    assert not any(c.verification_status == "verified" and c.subject in ("T1001", "T1002") for c in claims)


def test_mitre_input_forms_and_fts_hit(tmp_path, store):
    bundle = _stix_bundle()
    jl = _write_jsonl(tmp_path / "objs.jsonl", bundle["objects"])
    arr = tmp_path / "arr.json"
    arr.write_text(json.dumps(bundle["objects"]), encoding="utf-8")
    a = list(iter_mitre_attack_stix_claims(jl))
    b = list(iter_mitre_attack_stix_claims(arr))
    assert len(a) == len(b) > 10
    store.ingest_stream(iter_mitre_attack_stix_claims(arr))
    hits = store.search_fts("T1059.001")
    assert hits and hits[0]["subject"] in ("T1059.001",) or any(h["subject"] == "T1059.001" for h in hits)
    assert not any(h["subject"] == "T1059" and h["object"] == "PowerShell" for h in hits)


# --------------------------------------------------------------------------------------
# CVE / NVD adapter
# --------------------------------------------------------------------------------------
def _nvd_doc():
    return {"format": "NVD_CVE", "vulnerabilities": [
        {"cve": {"id": "CVE-2024-3094", "published": "2024-03-29T17:15:21.150", "lastModified": "2024-04-10T00:00:00",
                 "vulnStatus": "Analyzed",
                 "metrics": {"cvssMetricV2": [{"cvssData": {"version": "2.0", "baseScore": 5.0}, "baseSeverity": "MEDIUM"}],
                             "cvssMetricV31": [{"cvssData": {"version": "3.1", "baseScore": 10.0, "baseSeverity": "CRITICAL"}}]},
                 "weaknesses": [{"description": [{"lang": "en", "value": "CWE-506"}, {"lang": "en", "value": "NVD-CWE-Other"}]}],
                 "configurations": [{"nodes": [{"cpeMatch": [
                     {"vulnerable": True, "criteria": "cpe:2.3:a:tukaani:xz:*:*:*:*:*:*:*:*",
                      "versionStartIncluding": "5.6.0", "versionEndExcluding": "5.6.2"},
                     {"vulnerable": True, "criteria": "cpe:2.3:a:tukaani:xz:5.6.0:*:*:*:*:*:*:*"},
                     {"vulnerable": False, "criteria": "cpe:2.3:o:debian:debian_linux:12.0:*:*:*:*:*:*:*"}]}]}]}},
        {"cve": {"id": "CVE-2019-0001", "published": "2019-01-01T00:00:00", "vulnStatus": "Rejected",
                 "lastModified": "2020-02-02T00:00:00", "metrics": {}}},
        {"cve": {"id": "CVE-2021-1111", "published": "2021-05-05T00:00:00",
                 "metrics": {"cvssMetricV40": [{"cvssData": {"version": "4.0", "baseScore": 9.3, "baseSeverity": "CRITICAL"}}],
                             "cvssMetricV31": [{"cvssData": {"version": "3.1", "baseScore": 7.0, "baseSeverity": "HIGH"}}]}}},
    ]}


def test_cve_nvd20_adapter(tmp_path):
    f = tmp_path / "nvd.json"
    f.write_text(json.dumps(_nvd_doc()), encoding="utf-8")
    claims = list(iter_cve_nvd_claims(f))
    idx = {(c.subject, c.predicate): c for c in claims}
    assert idx[("CVE-2024-3094", "cvss_base_score")].object == "10.0"
    assert idx[("CVE-2024-3094", "cvss_version")].object == "3.1"
    assert idx[("CVE-2024-3094", "cvss_severity")].object == "CRITICAL"
    assert idx[("CVE-2021-1111", "cvss_version")].object == "4.0"  # v4.0 preferred over v3.1
    assert idx[("CVE-2021-1111", "cvss_base_score")].object == "9.3"
    xz = [c for c in claims if c.subject == "CVE-2024-3094"]
    assert {c.object for c in xz if c.predicate == "weakness"} == {"CWE-506"}
    assert {c.object for c in xz if c.predicate == "fixed_in_version"} == {"tukaani xz 5.6.2"}
    assert any(c.predicate == "affects" and "5.6.0" in c.object for c in xz)
    assert not any("debian" in c.object for c in xz)
    assert all(c.valid_from_year == 2024 and c.provenance_model_or_uri == "NIST NVD CVE-2024-3094" for c in xz)
    assert all(c.external_sources == ["https://nvd.nist.gov/vuln/detail/CVE-2024-3094"] for c in xz)
    assert all(c.verification_status == "verified" for c in xz)
    rejected = [c for c in claims if c.subject == "CVE-2019-0001"]
    assert not rejected  # no metrics/weaknesses/cpe -> nothing to claim
    assert not any(c.predicate == "description" for c in claims)


def test_cve_rejected_status_is_deprecated(tmp_path):
    doc = {"vulnerabilities": [{"cve": {"id": "CVE-2019-0002", "published": "2019-01-01T00:00:00",
                                         "lastModified": "2020-02-02T00:00:00", "vulnStatus": "Rejected",
                                         "weaknesses": [{"description": [{"value": "CWE-79"}]}]}}]}
    f = tmp_path / "rej.json"
    f.write_text(json.dumps(doc), encoding="utf-8")
    cs = list(iter_cve_nvd_claims(f))
    assert cs and all(c.verification_status == "deprecated" and c.valid_to_year == 2020 for c in cs)


def test_cve5_simplified_and_jsonl_inputs(tmp_path, store):
    cve5 = {"cveMetadata": {"cveId": "CVE-2021-44228", "datePublished": "2021-12-10T10:00:00.000Z", "state": "PUBLISHED"},
            "containers": {"cna": {
                "problemTypes": [{"descriptions": [{"cweId": "CWE-502", "lang": "en"}]}],
                "affected": [{"vendor": "Apache", "product": "Log4j2", "versions": [
                    {"version": "2.0-beta9", "status": "affected", "lessThan": "2.15.0", "versionType": "custom"},
                    {"version": "2.15.0", "status": "unaffected"}]}],
                "metrics": [{"cvssV3_1": {"baseScore": 10.0, "baseSeverity": "CRITICAL"}}]}}}
    simple = {"cve_id": "CVE-2014-0160", "published": "2014-04-07", "cwe": "CWE-125", "cvss": {"score": 7.5, "severity": "high"},
              "patched_versions": ["1.0.1g"], "product": "OpenSSL", "vendor": "OpenSSL"}
    f = tmp_path / "mixed.jsonl"
    _write_jsonl(f, [cve5, simple])
    claims = list(iter_cve_nvd_claims(f))
    idx = {(c.subject, c.predicate, c.object) for c in claims}
    assert ("CVE-2021-44228", "weakness", "CWE-502") in idx
    assert ("CVE-2021-44228", "cvss_base_score", "10.0") in idx
    assert any(s == "CVE-2021-44228" and p == "fixed_in_version" and "2.15.0" in o for s, p, o in idx)
    assert ("CVE-2014-0160", "cvss_severity", "HIGH") in idx
    assert ("CVE-2014-0160", "fixed_in_version", "OpenSSL OpenSSL 1.0.1g") in idx
    assert all(c.valid_from_year in (2021, 2014) for c in claims)
    arr = tmp_path / "arr.json"
    arr.write_text(json.dumps([simple]), encoding="utf-8")
    obj = tmp_path / "obj.json"
    obj.write_text(json.dumps(simple), encoding="utf-8")
    assert len(list(iter_cve_nvd_claims(arr))) == len(list(iter_cve_nvd_claims(obj))) > 0
    nvd = tmp_path / "nvd.json"
    nvd.write_text(json.dumps(_nvd_doc()), encoding="utf-8")
    store.ingest_stream(iter_cve_nvd_claims(nvd))
    hits = store.search_fts("CVE-2024-3094")
    assert hits and all(h["subject"] == "CVE-2024-3094" for h in hits)
    assert store.search_fts("CVE-2024-3095") == []


# --------------------------------------------------------------------------------------
# Expanded authoritative pack
# --------------------------------------------------------------------------------------
def test_pack_size_domains_and_zero_tokens(pack):
    verified = [a for a in pack if a.verification_status == "verified"]
    assert len(verified) >= 1500
    assert set(REQUIRED_PACK_DOMAINS) <= {a.domain for a in pack}
    assert len(REQUIRED_PACK_DOMAINS) == 8
    assert all(a.source_type == "authoritative_direct" for a in pack)


def test_pack_has_no_duplicates_and_is_deterministic(pack):
    keys = [a.dedup_key() for a in pack]
    assert len(keys) == len(set(keys))
    ids = [a.asset_id for a in pack]
    assert ids == [f"CERE-KNOWLEDGE-{i:06d}" for i in range(1, len(pack) + 1)]
    second = build_expanded_authoritative_pack()
    assert [(a.asset_id, a.dedup_key()) for a in second] == list(zip(ids, keys))


def test_pack_has_no_utc_token(pack):
    blob = json.dumps([a.to_dict() for a in pack])
    no_utc(blob)
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", blob)


def test_pack_duplicate_inside_tables_raises():
    pk = tkg._Pack()
    pk.add("d", "s", "factual", "A", "p", "o", "RFC 1")
    with pytest.raises(ValueError, match="duplicate"):
        pk.add("d", "s", "factual", " a ", "P", "O", "RFC 1")


def test_pack_elements_cover_118_with_six_required_properties(pack_store):
    for pred in ("atomic_number", "chemical_symbol", "element_category", "period", "group", "block"):
        n = pack_store._conn.execute(
            "SELECT COUNT(DISTINCT subject_key) FROM knowledge_assets WHERE domain='chemistry' "
            "AND predicate_key = ?", (pred,)).fetchone()[0]
        assert n == 118, pred
    assert len(tkg._ELEMENT_TABLE) == 118


@pytest.mark.parametrize("name,pred,expected", [
    ("Iron", "atomic_number", "26"), ("Iron", "chemical_symbol", "Fe"), ("Iron", "group", "8"),
    ("Iron", "block", "d"), ("Iron", "element_category", "transition metal"), ("Iron", "state_at_stp", "solid"),
    ("Gold", "atomic_number", "79"), ("Gold", "period", "6"), ("Gold", "group", "11"),
    ("Mercury", "state_at_stp", "liquid"), ("Bromine", "state_at_stp", "liquid"),
    ("Helium", "block", "s"), ("Helium", "group", "18"), ("Helium", "element_category", "noble gas"),
    ("Hydrogen", "group", "1"), ("Hydrogen", "element_category", "nonmetal"),
    ("Oganesson", "atomic_number", "118"), ("Oganesson", "group", "18"), ("Oganesson", "period", "7"),
    ("Uranium", "atomic_number", "92"), ("Uranium", "element_category", "actinide"),
    ("Uranium", "group", "f-block series (no group number)"), ("Lutetium", "block", "f"),
    ("Lutetium", "element_category", "lanthanide"), ("Aluminium", "chemical_symbol", "Al"),
    ("Caesium", "group", "1"), ("Sulfur", "element_category", "nonmetal"),
    ("Silicon", "element_category", "metalloid"), ("Chlorine", "element_category", "halogen"),
    ("Chlorine", "state_at_stp", "gas"), ("Sodium", "element_category", "alkali metal"),
    ("Calcium", "element_category", "alkaline earth metal"), ("Lead", "element_category", "post-transition metal"),
    ("Astatine", "element_category", "halogen"), ("Carbon", "group", "14"), ("Neon", "period", "2"),
])
def test_pack_element_spot_facts(pack_store, name, pred, expected):
    got = [a.object for a in pack_store.query_at_time(name, pred, 2030)]
    assert expected in got


def test_pack_state_at_stp_omitted_where_unknown(pack_store):
    for el in ("Astatine", "Francium", "Oganesson", "Rutherfordium", "Tennessine"):
        assert pack_store.query_at_time(el, "state_at_stp", 2030) == []


def test_pack_element_naming_window_dedups_against_seed(pack):
    og = [a for a in pack if a.subject == "Oganesson" and a.predicate == "atomic_number"]
    assert len(og) == 1 and og[0].valid_from_year == 2016
    ds = [a for a in pack if a.subject == "Darmstadtium" and a.predicate == "atomic_number"]
    assert ds[0].valid_from_year == 2003


def _obj(store, subj, pred, year):
    return sorted(a.object for a in store.query_at_time(subj, pred, year))


def test_pack_tls_deprecation_boundary(pack_store):
    assert _obj(pack_store, "TLS 1.0", "status", 2020) == ["permitted"]
    assert _obj(pack_store, "TLS 1.0", "status", 2021) == ["deprecated by RFC 8996"]
    assert _obj(pack_store, "TLS 1.1", "standards_status", 2020) == []
    assert _obj(pack_store, "TLS 1.1", "standards_status", 2021) == ["deprecated (RFC 8996)"]
    assert _obj(pack_store, "SSL 3.0", "standards_status", 2014) == []
    assert _obj(pack_store, "SSL 3.0", "standards_status", 2015) == ["prohibited (RFC 7568)"]


def test_pack_http_413_rename_chain(pack_store):
    name = lambda y: _obj(pack_store, "HTTP status 413", "official_name", y)  # noqa: E731
    assert name(1998) == []
    assert name(2005) == ["Request Entity Too Large"]
    assert name(2013) == ["Request Entity Too Large"] and name(2014) == ["Payload Too Large"]
    assert name(2021) == ["Payload Too Large"] and name(2022) == ["Content Too Large"]
    assert _obj(pack_store, "HTTP status 404", "reason_phrase", 2024) == ["Not Found"]
    assert _obj(pack_store, "HTTP status 404", "status_class", 2024) == ["4xx"]


def test_pack_si_planck_and_kilogram_boundaries(pack_store):
    assert _obj(pack_store, "kilogram", "definition", 2018) == ["mass of the International Prototype of the Kilogram"]
    assert _obj(pack_store, "kilogram", "definition", 2019) == ["fixed Planck constant h = 6.62607015e-34 J s"]
    planck = lambda y: _obj(pack_store, "Planck constant", "recommended_value", y)  # noqa: E731
    assert planck(2014) == ["6.62606957e-34 J s"] and planck(2016) == ["6.626070040e-34 J s"]
    assert planck(2019) == ["6.62607015e-34 J s (exact)"]
    e = lambda y: _obj(pack_store, "Elementary charge", "recommended_value", y)  # noqa: E731
    assert e(2013) == ["1.602176565e-19 C"] and e(2019) == ["1.602176634e-19 C (exact)"]
    assert _obj(pack_store, "Newtonian constant of gravitation", "recommended_value", 2020) == ["6.67430e-11 m^3 kg^-1 s^-2"]
    assert _obj(pack_store, "International System of Units", "number_of_base_units", 1965) == ["6"]
    assert _obj(pack_store, "International System of Units", "number_of_base_units", 1971) == ["7"]
    assert _obj(pack_store, "unit of thermodynamic temperature", "name", 1960) == ["degree Kelvin (symbol degK)"]
    assert _obj(pack_store, "unit of thermodynamic temperature", "name", 1967) == ["kelvin (symbol K)"]
    assert _obj(pack_store, "IUPAC standard pressure (STP)", "value", 1975) == ["101.325 kPa (1 atm)"]
    assert _obj(pack_store, "IUPAC standard pressure (STP)", "value", 1982) == ["100 kPa (1 bar)"]


def test_pack_crypto_and_pqc_facts(pack_store):
    assert _obj(pack_store, "SHA-1", "first_public_collision", 2016) == []
    assert _obj(pack_store, "SHA-1", "first_public_collision", 2017) == ["SHAttered (CWI and Google)"]
    assert _obj(pack_store, "SHA-1", "specified_in", 1995) == ["FIPS 180-1"]
    assert _obj(pack_store, "RSA-1024", "status", 2013) == ["acceptable"]
    assert _obj(pack_store, "RSA-1024", "status", 2014)[0].startswith("disallowed")
    assert _obj(pack_store, "AES-256", "rounds", 2024) == ["14"]
    assert _obj(pack_store, "ML-KEM-768", "ciphertext_size_bytes", 2024) == ["1088"]
    assert _obj(pack_store, "ML-DSA-65", "signature_size_bytes", 2024) == ["3309"]
    assert _obj(pack_store, "ChaCha20-Poly1305", "specified_in", 2016) == ["RFC 7539"]
    assert _obj(pack_store, "ChaCha20-Poly1305", "specified_in", 2018) == ["RFC 8439"]
    assert _obj(pack_store, "HQC", "selected_by_nist", 2024) == []
    assert _obj(pack_store, "HQC", "selected_by_nist", 2025) != []


def test_pack_history_boundaries(pack_store):
    assert _obj(pack_store, "West Germany", "capital", 1989) == ["Bonn"]
    assert _obj(pack_store, "West Germany", "capital", 1991) == []
    assert _obj(pack_store, "Germany", "constitutional_order", 1989) == ["two states (FRG and GDR)"]
    assert _obj(pack_store, "Germany", "constitutional_order", 1991) == ["reunified Federal Republic"]
    assert _obj(pack_store, "Germany", "political_form", 1989) == ["two states: FRG and GDR"]  # curated seed
    assert _obj(pack_store, "Germany", "political_form", 1991) == ["single unified federal republic"]
    assert _obj(pack_store, "Germany", "seat_of_government", 1990) == ["Bonn (West Germany)"]
    assert _obj(pack_store, "Germany", "seat_of_government", 1991) == ["Berlin"]
    assert _obj(pack_store, "Pluto", "classification", 1950) == ["planet"]  # from the curated seed
    assert _obj(pack_store, "Pluto", "classification", 2010) == ["dwarf planet"]
    assert _obj(pack_store, "Soviet Union", "existence_period", 1991) == ["existed 1922 to 1991"]
    assert _obj(pack_store, "Soviet Union", "existence_period", 1992) == []
    assert _obj(pack_store, "Saint Petersburg", "name", 1930) == ["Leningrad"]
    assert _obj(pack_store, "Saint Petersburg", "name", 1991) == ["Saint Petersburg"]
    assert _obj(pack_store, "Myanmar", "country_name", 1988) == ["Burma"]
    assert _obj(pack_store, "Myanmar", "country_name", 1989) == ["Myanmar"]
    assert _obj(pack_store, "Eswatini", "name", 2017) == ["Swaziland"] and _obj(pack_store, "Eswatini", "name", 2018) == ["Eswatini"]
    assert _obj(pack_store, "United States", "seat_of_government", 1795) == ["Philadelphia"]
    assert _obj(pack_store, "Japan", "imperial_court_seat", 1867) == ["Kyoto"]
    assert _obj(pack_store, "Japan", "imperial_court_seat", 1868) == ["Tokyo"]


def test_pack_chain_helper_is_gap_free():
    pk = tkg._Pack()
    pk.chain("d", "s", "historical", "X", "p", [("a", 1900, "Wikidata"), ("b", 1950, "Wikidata"), ("c", 2000, "Wikidata")])
    assert [(c.object, c.valid_from_year, c.valid_to_year) for c in pk.claims] == [
        ("a", 1900, 1949), ("b", 1950, 1999), ("c", 2000, None)]


def test_pack_security_and_algorithm_facts(pack_store):
    assert _obj(pack_store, "CWE-787", "cwe_top25_rank", 2023) == ["1"]
    assert _obj(pack_store, "CWE-79", "cwe_top25_rank", 2024) == ["1"]
    assert _obj(pack_store, "CWE-79", "cwe_top25_rank", 2022) == []
    assert _obj(pack_store, "CVE-2021-44228", "weakness", 2022) == ["CWE-502"]
    assert _obj(pack_store, "CVE-2024-3094", "fixed_in_version", 2024) == ["xz 5.6.2"]
    assert _obj(pack_store, "Quicksort", "time_complexity_worst", 2024) == ["O(n^2)"]
    assert _obj(pack_store, "Merge sort", "time_complexity_worst", 2024) == ["O(n log n)"]
    mm = lambda y: _obj(pack_store, "Matrix multiplication exponent", "best_known_upper_bound", y)  # noqa: E731
    assert mm(1968) == ["omega <= 3 (naive)"] and mm(1969) == ["omega < 2.8074 (Strassen)"]
    assert mm(1995) == ["omega < 2.376 (Coppersmith-Winograd)"] and len(mm(2024)) == 1
    assert _obj(pack_store, "T1059.001", "technique_name", 2024) == ["PowerShell"]
    assert "Execution" in _obj(pack_store, "T1059.001", "tactic", 2024)
    assert "T1059.001" in _obj(pack_store, "M1038", "mitigates", 2024)
    assert "M1038" in _obj(pack_store, "T1059.001", "mitigated_by", 2024)


def test_pack_ingest_into_store_and_idempotent_rerun(pack, store):
    first = store.ingest_stream(pack)
    again = store.ingest_stream(pack)
    assert first.inserted == len(pack) and first.llm_tokens_used == 0
    assert again.inserted == 0 and again.deduplicated == len(pack)
    assert store.fts_in_sync() and store.stats()["llm_tokens_used"] == 0
    # the curated seed's contradicted misconceptions are carried along
    assert store.count_claims(verification_status="contradicted") > 0


def test_pack_ingest_next_to_seed_is_idempotent(pack, store):
    store.ingest_authoritative_claims(build_curated_seed_corpus(), reassign_conflicting_ids=True)
    n_seed = store.count()
    st = store.ingest_stream(pack)
    assert st.inserted == len(pack) - n_seed
    assert store.count() == len(pack)


# --------------------------------------------------------------------------------------
# NAS guard + publisher
# --------------------------------------------------------------------------------------
def test_assert_local_wal_safe_paths(tmp_path):
    assert_local_wal_safe(":memory:")
    assert_local_wal_safe(tmp_path / "ok.sqlite")
    assert_local_wal_safe("/mnt/nas2/db.sqlite")  # component-aware: not under /mnt/nas
    for bad in ("/mnt/nas", "/mnt/nas/x.sqlite", "/mnt/nas/Models/cere/x.sqlite", "/mnt/nas/../nas/y", "/mnt/./nas/z"):
        with pytest.raises(ValueError, match="NAS"):
            assert_local_wal_safe(bad)


def test_assert_local_wal_safe_refuses_network_fs_mounts(tmp_path, monkeypatch):
    mnt = str(tmp_path / "share")
    monkeypatch.setattr(tkg, "_read_proc_mounts", lambda: [("/", "ext4"), (mnt, "cifs")])
    with pytest.raises(ValueError, match="network filesystem"):
        assert_local_wal_safe(tmp_path / "share" / "sub" / "db.sqlite")
    assert_local_wal_safe(tmp_path / "other.sqlite")
    monkeypatch.setattr(tkg, "_read_proc_mounts", lambda: [(str(tmp_path), "nfs4"), (mnt, "ext4")])
    with pytest.raises(ValueError):
        assert_local_wal_safe(tmp_path / "x.sqlite")
    assert_local_wal_safe(tmp_path / "share" / "x.sqlite")  # longest-prefix mount wins


def test_read_proc_mounts_parses_and_unescapes(tmp_path, monkeypatch):
    mounts = tmp_path / "mounts"
    mounts.write_text("srv:/x /mnt/my\\040share nfs4 rw 0 0\nbad\n/dev/sda1 / ext4 rw 0 0\n")
    real_open = open

    def fake_open(path, *a, **k):
        return real_open(mounts if path == "/proc/mounts" else path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    got = tkg._read_proc_mounts()
    assert ("/mnt/my share", "nfs4") in got and ("/", "ext4") in got
    monkeypatch.undo()
    assert isinstance(tkg._read_proc_mounts(), list)


def test_store_and_publish_refuse_nas_before_any_filesystem_op(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(os, "makedirs", lambda *a, **k: called.append(a))
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: called.append(a))
    with pytest.raises(ValueError):
        TemporalKnowledgeStoreV2("/mnt/nas/Models/live.sqlite")
    with pytest.raises(ValueError):
        publish_nas_snapshot("/mnt/nas/Models/live.sqlite", tmp_path / "t.sqlite")
    assert called == []


def test_publish_roundtrip(tmp_path, pack):
    db = tmp_path / "live" / "tkg.sqlite"
    store = TemporalKnowledgeStoreV2(db)
    store.ingest_stream(pack[:600])
    target = tmp_path / "nas" / "kg" / "snap.sqlite"
    man = publish_nas_snapshot(db, target, tmp_path / "nas" / "kg" / "m.json", store=store,
                               benchmark={"samples": 30, "seed": 5})
    expected = store.count_claims()
    store.close()
    assert man["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert man["size_bytes"] == target.stat().st_size
    assert man["claim_count"] == expected == 600
    assert man["verified_count"] <= 600 and man["llm_tokens_used"] == 0
    for k in ("schema", "published_at_et", "wal_checkpoint", "domain_histogram", "latency_benchmark",
              "target_path", "source_path", "reader_hint"):
        assert k in man
    assert man["latency_benchmark"]["samples"] == 30
    assert man["wal_checkpoint"]["mode"] == "TRUNCATE" and man["wal_checkpoint"]["busy"] == 0
    assert json.loads((tmp_path / "nas" / "kg" / "m.json").read_text()) == man
    wal = Path(str(db) + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    ro = sqlite3.connect(f"file:{target}?mode=ro&immutable=1", uri=True)
    try:
        assert ro.execute("SELECT COUNT(*) FROM knowledge_assets").fetchone()[0] == 600
        assert ro.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        ro.close()
    assert not [p for p in target.parent.iterdir() if p.name.startswith(".tkg-snapshot-")]
    assert (target.stat().st_mode & 0o777) == 0o644
    no_utc(json.dumps(man))
    assert "EST" in man["published_at_et"] or "EDT" in man["published_at_et"]


def test_publish_default_manifest_is_sibling_and_opens_its_own_store(tmp_path):
    db = tmp_path / "live.sqlite"
    s = TemporalKnowledgeStoreV2(db)
    s.ingest_stream([claim("A", "p", "o")])
    s.close()
    target = tmp_path / "out" / "x.sqlite"
    man = publish_nas_snapshot(db, target, benchmark={"samples": 0})
    assert (tmp_path / "out" / "cere_tkg_v2.manifest.json").exists()
    assert man["latency_benchmark"]["samples"] == 0 and man["claim_count"] == 1


def test_publish_corrupt_copy_raises_cleans_temp_and_keeps_old_target(tmp_path, monkeypatch):
    db = tmp_path / "live.sqlite"
    s = TemporalKnowledgeStoreV2(db)
    s.ingest_stream([claim("A", "p", "o")])
    target = tmp_path / "out" / "snap.sqlite"
    target.parent.mkdir()
    target.write_bytes(b"previous good snapshot")
    real = tkg._sha256_file
    calls = {"n": 0}

    def flaky(path):
        calls["n"] += 1
        return real(path) if calls["n"] == 1 else "0" * 64  # destination re-read disagrees

    monkeypatch.setattr(tkg, "_sha256_file", flaky)
    with pytest.raises(SnapshotVerificationError):
        publish_nas_snapshot(db, target, store=s)
    s.close()
    assert target.read_bytes() == b"previous good snapshot"
    assert [p.name for p in target.parent.iterdir()] == ["snap.sqlite"]


def test_publish_refuses_same_file_and_missing_source(tmp_path):
    db = tmp_path / "live.sqlite"
    s = TemporalKnowledgeStoreV2(db)
    s.close()
    with pytest.raises(ValueError, match="same file"):
        publish_nas_snapshot(db, db)
    link = tmp_path / "alias.sqlite"
    link.symlink_to(db)
    with pytest.raises(ValueError, match="same file"):
        publish_nas_snapshot(db, link)
    with pytest.raises(FileNotFoundError):
        publish_nas_snapshot(tmp_path / "nope.sqlite", tmp_path / "t.sqlite")


def test_publish_gives_up_when_wal_cannot_be_emptied(tmp_path, monkeypatch):
    db = tmp_path / "live.sqlite"
    s = TemporalKnowledgeStoreV2(db)
    s.ingest_stream([claim("A", "p", "o")])
    monkeypatch.setattr(s, "checkpoint_truncate", lambda: {"busy": 1, "log": 5, "checkpointed": 2})
    monkeypatch.setattr(tkg.time, "sleep", lambda *_: None)
    with pytest.raises(RuntimeError, match="5 attempts"):
        publish_nas_snapshot(db, tmp_path / "t" / "x.sqlite", store=s)
    assert not (tmp_path / "t" / "x.sqlite").exists()
    s.ingest_stream([claim("B", "p", "o")])  # write lock was released
    s.close()


# --------------------------------------------------------------------------------------
# ET + CLI
# --------------------------------------------------------------------------------------
def test_now_et_format():
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (EST|EDT) \(America/New_York\)", now_et())


def _run_main(capsys, argv):
    rc = main(argv)
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_cli_build_expanded_and_stats(tmp_path, capsys):
    rc, out, err = _run_main(capsys, ["--db", str(tmp_path / "c.sqlite"), "--build-expanded"])
    assert rc == 0 and err == ""
    doc = json.loads(out)
    assert doc["ingest"]["expanded_pack"]["inserted"] >= 1500
    assert doc["stats"]["verified_count"] >= 1500 and doc["stats"]["llm_tokens_used"] == 0
    no_utc(out)
    rc, out, _ = _run_main(capsys, ["--db", str(tmp_path / "c.sqlite")])  # no action flags -> stats only
    assert rc == 0 and json.loads(out)["stats"]["claim_count"] == doc["stats"]["claim_count"]
    assert json.loads(out)["ingest"] == {}


def test_cli_ingest_files_benchmark_and_publish(tmp_path, capsys):
    wd = _write_jsonl(tmp_path / "wd.jsonl", [{"qid": "Q1", "subject": "Ceylon", "predicate": "name", "object": "Ceylon",
                                               "valid_from_year": 1948, "valid_to_year": 1971}])
    mitre = tmp_path / "m.json"
    mitre.write_text(json.dumps(_stix_bundle()), encoding="utf-8")
    cve = tmp_path / "c.json"
    cve.write_text(json.dumps(_nvd_doc()), encoding="utf-8")
    target = tmp_path / "nas" / "snap.sqlite"
    rc, out, err = _run_main(capsys, [
        "--db", str(tmp_path / "cli.sqlite"), "--ingest-wikidata", str(wd), "--ingest-mitre", str(mitre),
        "--ingest-cve", str(cve), "--benchmark-scale", "500", "--publish-nas", "--nas-target", str(target),
        "--manifest", str(tmp_path / "man.json"), "--chunk-size", "50"])
    assert rc == 0, err
    doc = json.loads(out)
    assert len(doc["ingest"]) == 3 and all(v["llm_tokens_used"] == 0 for v in doc["ingest"].values())
    assert doc["benchmark"]["n"] == 500 and doc["benchmark"]["scratch_removed"] is True
    assert doc["benchmark"]["temporal_accuracy"] == 1.0
    assert doc["publish"]["claim_count"] == doc["stats"]["claim_count"]
    assert target.exists() and (tmp_path / "man.json").exists()
    no_utc(out)
    assert not list(Path("/tmp").glob("tkg-bench-*"))


def test_cli_refuses_nas_db_with_json_error_and_rc2(capsys):
    rc, out, err = _run_main(capsys, ["--db", "/mnt/nas/Models/live.sqlite", "--build-expanded"])
    assert rc == 2 and out == ""
    doc = json.loads(err)
    assert "NAS" in doc["error"] and "generated_at_et" in doc
    no_utc(err)


def test_cli_publish_to_same_file_is_refused(tmp_path, capsys):
    db = tmp_path / "x.sqlite"
    rc, _out, err = _run_main(capsys, ["--db", str(db), "--publish-nas", "--nas-target", str(db)])
    assert rc == 2 and "same file" in json.loads(err)["error"]


def test_cli_subprocess_smoke(tmp_path):
    res = subprocess.run(
        [sys.executable, "-m", "tools.cere_intelligence.cere_tkg_bulk_ingestor", "--db", str(tmp_path / "s.sqlite"),
         "--build-expanded", "--benchmark-scale", "300"],
        cwd=_REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    doc = json.loads(res.stdout)
    assert doc["stats"]["claim_count"] >= 1500 and doc["benchmark"]["scratch_removed"] is True
    no_utc(res.stdout + res.stderr)
