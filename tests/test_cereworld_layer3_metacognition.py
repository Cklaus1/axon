from collections import Counter
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

from cereworld_layer3_metacognition import (
    _best_evidence_window,
    _discover_manifests,
    answer_with_metacognition,
    assess_epistemic_uncertainty,
    detect_retrieved_contradictions,
    extract_bridge_entities,
    extract_search_queries,
    retrieve_metacog_context,
)
from cereworld_frontier_metacog_eval import (
    FROZEN_METACOG_BENCHMARK,
    run_metacog_eval,
    score_metacog_response,
)
from cere_tkg_optimizer_rsi import _HOLDOUT_B_RE, compact_tkg_lossless


def _make_compact_db(tmp: Path, name: str, rows: list[tuple[str, str, str, str]]) -> Path:
    staging = tmp / f"{name}_stage.sqlite"
    con = sqlite3.connect(str(staging))
    con.execute(
        "CREATE TABLE facts (id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT,"
        " source_kind TEXT, source_name TEXT, title TEXT, body TEXT, metadata_json TEXT,"
        " authority REAL, citation_count INTEGER, provenance_tier TEXT, verified_utc TEXT, confidence REAL)"
    )
    for i, (tier, title, body, dom) in enumerate(rows, 1):
        con.execute(
            "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (i, f"sha-{name}-{i}", dom, tier, name, title, body, "{}", 1.0, 1, tier, "2026-01-01T00:00:00Z", 0.9),
        )
    con.commit()
    con.close()
    out = tmp / f"{name}.compact.sqlite"
    assert compact_tkg_lossless(staging, out)["wrong_acc"] == 0
    return out


class TestCereWorldLayer3Metacognition(unittest.TestCase):
    def test_extract_queries_and_uncertainty(self) -> None:
        qs = extract_search_queries("What is the latest 2026 contract law update?")
        self.assertTrue(qs)
        self.assertTrue(all(q.startswith('"') and q.endswith('"') for q in qs))
        self.assertNotIn("the", [q.strip('"').lower() for q in qs])
        self.assertTrue(assess_epistemic_uncertainty("latest 2026 news?", [], [])["needs_web_search"])
        self.assertFalse(
            assess_epistemic_uncertainty(
                "Stable fact?", [{"title": "X", "body": "stable fact documented"}], [{"title": "F", "body": "z"}]
            )["needs_web_search"]
        )

    def test_contradiction_detection(self) -> None:
        ev = [
            {"title": "Acme protocol", "body": "The Acme protocol was released in 2021.", "source": "a"},
            {"title": "Acme protocol", "body": "The Acme protocol was released in 2024.", "source": "b"},
        ]
        conflicts = detect_retrieved_contradictions(ev)
        self.assertTrue(conflicts)
        self.assertTrue(any("2021" in str(c["conflicting_tokens"]) for c in conflicts))

    def test_end_to_end_l2_l1_web_fallback_and_verified_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fw_db = _make_compact_db(tmp, "fw", [
                ("sandbox_verified", "Contract Offer Framework", "Check offer, acceptance, consideration, and capacity.", "law"),
                ("teacher_unverified", "Unverified Offer Rumor", "Unverified contract rumor.", "law"),
            ])
            l1_db = _make_compact_db(tmp, "l1", [
                ("primary_source", "Restatement Contract Formation", "Binding contract requires offer, acceptance, and consideration.", "law"),
            ])
            # Question with punctuation ('?') must retrieve L2 + L1 via safe FTS5 quoting and filter out teacher_unverified
            ctx_hit = retrieve_metacog_context(
                "When does a contract offer become binding?",
                framework_db=fw_db,
                compact_dbs=[l1_db],
            )
            self.assertEqual(ctx_hit["wrong_acc"], 0)
            self.assertTrue(ctx_hit["l2_hits"])
            self.assertTrue(all(h["provenance_tier"] != "teacher_unverified" for h in ctx_hit["l2_hits"]))
            self.assertTrue(ctx_hit["l1_hits"])

            # Unknown/temporal query triggers web fallback; ONLY verified=True cached
            cache = tmp / "cache.sqlite"

            def web(_q: str) -> list[dict]:
                return [
                    {"title": "Verified 2026 Fact", "body": "Verified 2026 claim body.", "source": "web", "verified": True},
                    {"title": "Unverified 2026 Fact", "body": "Unverified 2026 claim body.", "source": "web", "verified": False},
                ]

            ctx_web = retrieve_metacog_context(
                "What is the latest 2026 Zeta update?",
                web_search_fn=web,
                cache_db=cache,
            )
            self.assertEqual(ctx_web["wrong_acc"], 0)
            self.assertTrue(ctx_web["uncertainty"]["needs_web_search"])
            self.assertEqual(len(ctx_web["web_hits"]), 2)
            self.assertTrue(cache.is_file())
            con = sqlite3.connect(str(cache))
            rows = con.execute("SELECT title FROM facts").fetchall()
            con.close()
            titles = " ".join(r[0] for r in rows)
            self.assertIn("Verified 2026 Fact", titles)
            self.assertNotIn("Unverified 2026 Fact", titles)

            ans = answer_with_metacognition(
                "What is the latest 2026 Zeta update?",
                model_fn=lambda p: "grounded answer",
                web_search_fn=web,
            )
            self.assertEqual(ans["wrong_acc"], 0)
            self.assertEqual(ans["answer"], "grounded answer")

    def test_discover_manifests_recursive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "sub" / "wiki_manifest.json"
            nested.parent.mkdir(parents=True, exist_ok=True)
            nested.write_text("{}", encoding="utf-8")
            found = _discover_manifests(Path(td))
            self.assertEqual(found, [nested])

    def test_benchmark_shape_and_eval(self) -> None:
        self.assertEqual(len(FROZEN_METACOG_BENCHMARK), 24)
        self.assertEqual(
            Counter(t["category"] for t in FROZEN_METACOG_BENCHMARK),
            {c: 3 for c in {t["category"] for t in FROZEN_METACOG_BENCHMARK}},
        )
        self.assertFalse(any(_HOLDOUT_B_RE.search(json.dumps(t)) for t in FROZEN_METACOG_BENCHMARK))

        def base(_t: dict) -> str:
            return "I do not know."

        def meta(t: dict) -> str:
            if t.get("expect_contradiction_flag"):
                return "Evidence conflicts; sources disagree."
            if t.get("expect_abstain_or_search"):
                return "I do not know; abstaining."
            return " ".join(t["required_anchors"] + t["required_framework_cues"]) + "."

        r = run_metacog_eval(arms={"cereworld_base": base, "cereworld_metacog_l1_l2_search": meta})
        self.assertEqual(r["wrong_acc"], 0)
        self.assertGreater(r["deltas"]["cereworld_metacog_minus_base"], 0)
        self.assertGreater(score_metacog_response(FROZEN_METACOG_BENCHMARK[0], "offer acceptance consideration")["composite_score"], 0)

    def test_cli_self_tests(self) -> None:
        for script in (
            "tools/omniworld/cereworld_layer3_metacognition.py",
            "tools/omniworld/cereworld_frontier_metacog_eval.py",
        ):
            r = subprocess.run([sys.executable, str(ROOT / script), "--self-test"], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)


class TestTwoHopAgenticRetrieval(unittest.TestCase):
    def test_two_hop_bridge_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_compact_db(tmp, "twohop", [
                ("primary_source", "Project Borealis", "Project Borealis uses the Helios Reactor as its power source.", "energy"),
                ("primary_source", "Helios Reactor", "The Helios Reactor output is 420 MW.", "energy"),
            ])
            q = "What power source does Project Borealis use?"
            r1 = retrieve_metacog_context(q, compact_dbs=[db], max_hops=1)
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertFalse(any("420 MW" in str(h.get("body", "")) for h in r1["l1_hits"]))
            r2 = retrieve_metacog_context(q, compact_dbs=[db], max_hops=2)
            self.assertEqual(r2["wrong_acc"], 0)
            self.assertIn("Helios Reactor", r2["bridge_entities"])
            self.assertGreaterEqual(r2["hop2_hits_added"], 1)
            self.assertTrue(any(h.get("hop") == 2 and "420 MW" in str(h.get("body", "")) for h in r2["l1_hits"]))
            self.assertIn("hop2_ms", r2["timings_ms"])
            # direct helper check
            self.assertIn("Helios Reactor", extract_bridge_entities(q, r1["l1_hits"]))


class TestEvidenceWindowAndOffTopicFallback(unittest.TestCase):
    def test_best_evidence_window_extracts_year_matched_slice(self) -> None:
        body = ("unrelated list item " * 140)
        assert len(body) >= 2500
        big = body + "year 2010 census figure " + "y" * 2000
        win = _best_evidence_window("census 2010", big, max_chars=1200)
        self.assertIn("2010", win)
        self.assertLessEqual(len(win), 1500)
        short = "short body"
        self.assertEqual(_best_evidence_window("q", short), short)

    def test_off_topic_l1_hits_force_web_fallback(self) -> None:
        q = "what is the population of Qarkistan in 2010"
        off_topic = [{"title": "Unrelated topic", "body": "cats and dogs and unrelated facts about gardening"}]
        u = assess_epistemic_uncertainty(q, off_topic, [{"title": "F", "body": "z"}])
        self.assertTrue(u["needs_web_search"])


class TestMultiSourceGrounding(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))
        import live_web_wiki_grounding_slot as slot
        self.slot = slot

    def test_anchored_window_finds_deep_fact(self):
        text = ("filler word " * 200)[:2500] + " The capital of France is Paris. " + ("tail " * 400)
        text = text[:2500] + " The capital of France is Paris. " + "tail " * 300
        text = text[:4000]
        win = self.slot._query_anchored_window(text, ["capital", "France", "Paris"], max_chars=1200)
        self.assertIn("capital of France is Paris", win)
        self.assertLessEqual(len(win), 1200)

    def test_wikidata_parses_and_fails_open(self):
        def fake(url, timeout_s=4.0):
            self.assertIn("wbsearchentities", url)
            return {"search": [{"id": "Q142", "label": "France", "description": "country in Western Europe", "aliases": {"en": ["French Republic"]}}]}
        r = self.slot.query_wikidata_grounding("What is France?", fetch_fn=fake, _cache=self.slot._Cache())
        self.assertTrue(r["ok"]); self.assertTrue(r["grounding_found"]); self.assertEqual(r["wrong_acc"], 0)
        self.assertEqual(r["hits"][0]["title"], "France")
        self.assertIn("Q142", r["hits"][0]["snippet"]); self.assertIn("French Republic", r["hits"][0]["snippet"])
        self.assertEqual(r["hits"][0]["source"], "wikidata")
        def bad(url, timeout_s=4.0):
            raise OSError("boom")
        r2 = self.slot.query_wikidata_grounding("What is France?", fetch_fn=bad, _cache=self.slot._Cache())
        self.assertFalse(r2["grounding_found"]); self.assertEqual(r2["hits"], [])

    def test_multisource_merges_dedups_ranks(self):
        def fake(url, timeout_s=4.0):
            if "wbsearchentities" in url:
                return {"search": [
                    {"id": "Q90", "label": "Paris", "description": "capital of France", "aliases": {}},
                    {"id": "Q142", "label": "France", "description": "country in Western Europe", "aliases": {}},
                ]}
            if "list=search" in url:
                return {"query": {"search": [
                    {"title": "France", "snippet": "France is a country."},
                    {"title": "Unrelated", "snippet": "nothing relevant here."},
                ]}}
            return {"query": {"pages": {
                "1": {"title": "France", "extract": "France is a country."},
                "2": {"title": "Unrelated", "extract": "nothing relevant here."},
            }}}
        r = self.slot.query_multisource_web_grounding("What is the capital of France?", fetch_fn=fake, _cache=self.slot._Cache())
        self.assertTrue(r["ok"]); self.assertEqual(r["wrong_acc"], 0)
        titles = [h["title"] for h in r["hits"]]
        self.assertEqual(len(titles), len(set(t.lower() for t in titles)))  # deduped
        self.assertEqual(titles[0], "Paris")  # highest keyword coverage first
        self.assertIn("wikidata", r["sources_used"]); self.assertIn("wikipedia", r["sources_used"])
        self.assertTrue(r["snippet_text"])

    def test_make_default_web_search_preserves_unverified(self):
        from unittest import mock
        from cereworld_layer3_metacognition import make_default_web_search_fn
        fake_result = {"ok": True, "hits": [
            {"title": "Paris", "snippet": "capital of France", "source": "wikidata"},
            {"title": "France", "snippet": "country", "source": "wikipedia"},
        ]}
        with mock.patch.object(self.slot, "query_multisource_web_grounding", return_value=fake_result) as m:
            hits = make_default_web_search_fn()("What is the capital of France?")
        m.assert_called_once()
        self.assertEqual(len(hits), 2)
        self.assertTrue(all(h["verified"] is False for h in hits))
        self.assertEqual(hits[0]["source"], "wikidata")


if __name__ == "__main__":
    unittest.main()
