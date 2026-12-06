"""Isolated tmp_path unit & end-to-end tests for Priorities #4 & #5:

- tools.cere_intelligence.temporal_knowledge_graph
- tools.cere_intelligence.trajectory_and_moe_localization

Strictly avoids any writes outside ``tmp_path`` and never reads or writes ``/mnt/nas/Models``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.cere_intelligence.temporal_knowledge_graph import (
    STATUS_COMPILATION_FAILED,
    STATUS_COMPILED_AND_VERIFIED,
    STATUS_CONTRADICTION_FLAGGED,
    STATUS_MULTI_MODEL_AGREEMENT_ONLY,
    STATUS_UNVERIFIED,
    STATUS_VERIFIED_EXTERNAL_OR_PROOF,
    TemporalKnowledgeClaim,
    TemporalKnowledgeGraph,
    build_seed_temporal_knowledge_graph,
    compile_claim_to_executable,
    evaluate_acquisition_economics,
    main as temporal_kg_main,
)
from tools.cere_intelligence.trajectory_and_moe_localization import (
    CAPABILITY_DOMAINS,
    CanaryLeakageError,
    CausalMoeExpertLocalizer,
    RawDonorTrace,
    StudentAwareTrajectoryCompiler,
    build_seed_raw_donor_traces,
    main as traj_moe_main,
    scan_nas_moe_profiles,
)


def _sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _make_mock_static_profile(
    path: Path,
    *,
    family: str,
    num_layers: int,
    experts_per_layer: int,
    hidden_dim: int = 2304,
    redundant_per_layer: int = 4,
) -> Path:
    routers = []
    if experts_per_layer > 0:
        for l_idx in range(num_layers):
            routers.append(
                {
                    "tensor_name": f"model.llm.layers.{l_idx}.mlp.gate.weight",
                    "layer_index": l_idx,
                    "num_experts": experts_per_layer,
                    "hidden_dim": hidden_dim,
                    "dtype": "BF16",
                    "precision_mode": "bf16",
                    "mean_abs_cosine": 0.21,
                    "max_abs_cosine": 0.94,
                    "redundant_expert_pairs": redundant_per_layer,
                }
            )
    payload = {
        "schema": "cere.math.checkpoint_static_profile/v1",
        "architecture": {
            "inferred_family": family,
            "text_layer_count": num_layers,
            "precision_zones": {
                "nvfp4": list(range(0, max(1, num_layers - 4))),
                "mxfp8": list(range(max(1, num_layers - 4), num_layers)),
            },
        },
        "moe_router_profiles": routers,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Priority #4: Temporal Knowledge Graph, Contradiction Manager, Executable Compiler, Economics
# ---------------------------------------------------------------------------


def test_temporal_claim_contract_and_sha256_integrity() -> None:
    claim = TemporalKnowledgeClaim(
        id="CERE-KNOWLEDGE-000001",
        version="1.0.0",
        domain="algorithms",
        subdomain="searching",
        claim_type="algorithmic_invariant",
        subject="binary_search",
        predicate="worst_case_complexity",
        object="O(log n)",
        preconditions=["sorted input"],
        valid_from="1946-01-01",
        valid_to=None,
        geographic_scope="global",
        provenance={
            "discovery_model": "DeepSeek-V4.1-Flash",
            "checkpoint": "deepseek-v4.1-flash-1017",
            "extraction_method": "executable_invariant_synthesis",
        },
        verification={
            "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
            "external_sources": ["Knuth TAOCP"],
            "mathematical_proof": "Interval halving",
        },
        confidence=0.98,
    )
    d = claim.to_dict()
    expected_keys = {
        "id",
        "version",
        "domain",
        "subdomain",
        "claim_type",
        "subject",
        "predicate",
        "object",
        "preconditions",
        "valid_from",
        "valid_to",
        "geographic_scope",
        "provenance",
        "verification",
        "confidence",
        "contradictory_evidence",
        "relationships",
        "executable_assets",
        "record_sha256",
    }
    assert expected_keys.issubset(d.keys())
    assert d["record_sha256"].startswith("sha256:")
    assert claim.model_family == "DeepSeek"
    assert claim.is_independently_verified is True

    old_sha = claim.record_sha256
    claim.confidence = 0.85
    assert claim.refresh_sha256() != old_sha

    with pytest.raises(ValueError):
        TemporalKnowledgeClaim(
            id="INVALID-1",
            version="1.0.0",
            domain="d",
            subdomain="s",
            claim_type="t",
            subject="a",
            predicate="p",
            object="o",
        )
    with pytest.raises(ValueError):
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000002",
            version="1.0.0",
            domain="d",
            subdomain="s",
            claim_type="t",
            subject="a",
            predicate="p",
            object="o",
            valid_from="2026-01-01",
            valid_to="2024-01-01",
        )


def test_point_in_time_temporal_queries_exact_windows() -> None:
    graph = build_seed_temporal_knowledge_graph(nas_profiles_dir=None)

    # Hardware evolution: Hopper (2022-09..2024-09) vs Blackwell (2024-10..present)
    q_2020 = graph.query_at_time(
        "nvidia_datacenter_flagship_low_precision_tensor_core",
        "lowest_native_floating_point_format",
        2020,
    )
    assert q_2020 == []

    q_2023 = graph.query_at_time(
        "nvidia_datacenter_flagship_low_precision_tensor_core",
        "lowest_native_floating_point_format",
        2023,
    )
    assert [c.id for c in q_2023] == ["CERE-KNOWLEDGE-000005"]
    assert "Hopper" in str(q_2023[0].object)

    q_2025 = graph.query_at_time(
        "nvidia_datacenter_flagship_low_precision_tensor_core",
        "lowest_native_floating_point_format",
        2025,
    )
    assert [c.id for c in q_2025] == ["CERE-KNOWLEDGE-000006"]
    assert "NVFP4" in str(q_2025[0].object)

    # Rust edition boundary: 2025-02-19 vs 2025-02-20
    rust_before = graph.query_at_time("rust_gen_token", "lexical_status", "2025-02-19")
    rust_after = graph.query_at_time("rust_gen_token", "lexical_status", "2025-02-20")
    assert len(rust_before) == 1 and rust_before[0].object == "valid_non_reserved_identifier"
    assert len(rust_after) == 1 and rust_after[0].object == "reserved_keyword"


def test_contradiction_manager_flags_overlapping_cross_family_conflicts() -> None:
    graph = TemporalKnowledgeGraph(
        [
            # Non-overlapping historical evolution -> must NOT be flagged as contradiction
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000101",
                version="1.0.0",
                domain="hw",
                subdomain="gpu",
                claim_type="hardware_contract",
                subject="gpu_flagship",
                predicate="fp_mode",
                object="FP8",
                valid_from="2022-01-01",
                valid_to="2024-09-30",
                provenance={"discovery_model": "DeepSeek-V4"},
                verification={"status": STATUS_VERIFIED_EXTERNAL_OR_PROOF},
            ),
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000102",
                version="1.0.0",
                domain="hw",
                subdomain="gpu",
                claim_type="hardware_contract",
                subject="gpu_flagship",
                predicate="fp_mode",
                object="NVFP4",
                valid_from="2024-10-01",
                valid_to=None,
                provenance={"discovery_model": "Qwen4-35B"},
                verification={"status": STATUS_VERIFIED_EXTERNAL_OR_PROOF},
            ),
            # Overlapping unverified conflict across DeepSeek vs Kimi -> BOTH flagged CONTRADICTION_FLAGGED
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000103",
                version="1.0.0",
                domain="moe",
                subdomain="routing",
                claim_type="empirical_finding",
                subject="moe_top_k",
                predicate="optimal_k",
                object=8,
                valid_from="2026-01-01",
                valid_to="2026-12-31",
                provenance={"discovery_model": "DeepSeek-V4.1-Flash"},
                verification={"status": STATUS_UNVERIFIED},
            ),
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000104",
                version="1.0.0",
                domain="moe",
                subdomain="routing",
                claim_type="empirical_finding",
                subject="moe_top_k",
                predicate="optimal_k",
                object=2,
                valid_from="2026-06-01",
                valid_to="2026-12-31",
                provenance={"discovery_model": "Kimi-Linear-48B"},
                verification={"status": STATUS_UNVERIFIED},
            ),
            # Overlapping conflict where one is independently verified -> only unverified claim flagged
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000105",
                version="1.0.0",
                domain="hw",
                subdomain="quant",
                claim_type="hardware_contract",
                subject="inkling_mxfp8",
                predicate="tail_layers",
                object=[20, 21, 22, 23],
                valid_from="2026-01-01",
                valid_to=None,
                provenance={"discovery_model": "Inkling-2-Mini"},
                verification={"status": STATUS_VERIFIED_EXTERNAL_OR_PROOF, "external_sources": ["static_profile"]},
            ),
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000106",
                version="1.0.0",
                domain="hw",
                subdomain="quant",
                claim_type="hardware_contract",
                subject="inkling_mxfp8",
                predicate="tail_layers",
                object=[16, 17, 18, 19, 20, 21, 22, 23],
                valid_from="2026-01-01",
                valid_to=None,
                provenance={"discovery_model": "Qwen38-Flash-Next"},
                verification={"status": STATUS_UNVERIFIED},
            ),
        ]
    )

    audit = graph.detect_and_resolve_contradictions()
    assert audit["summary"]["total_contradictions_detected"] == 2
    assert audit["summary"]["cross_family_contradictions"] == 2
    assert graph.get_claim("CERE-KNOWLEDGE-000101").verification_status == STATUS_VERIFIED_EXTERNAL_OR_PROOF
    assert graph.get_claim("CERE-KNOWLEDGE-000102").verification_status == STATUS_VERIFIED_EXTERNAL_OR_PROOF
    assert graph.get_claim("CERE-KNOWLEDGE-000103").verification_status == STATUS_CONTRADICTION_FLAGGED
    assert graph.get_claim("CERE-KNOWLEDGE-000104").verification_status == STATUS_CONTRADICTION_FLAGGED
    assert graph.get_claim("CERE-KNOWLEDGE-000105").verification_status == STATUS_VERIFIED_EXTERNAL_OR_PROOF
    assert graph.get_claim("CERE-KNOWLEDGE-000106").verification_status == STATUS_CONTRADICTION_FLAGGED


def test_multi_model_agreement_is_prioritization_only_never_proof() -> None:
    graph = TemporalKnowledgeGraph(
        [
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000201",
                version="1.0.0",
                domain="opt",
                subdomain="spec",
                claim_type="empirical_finding",
                subject="mtp_depth",
                predicate="best_k",
                object=3,
                valid_from="2026-01-01",
                valid_to="2026-12-31",
                provenance={"discovery_model": "DeepSeek-V4"},
                verification={"status": STATUS_UNVERIFIED},
            ),
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000202",
                version="1.0.0",
                domain="opt",
                subdomain="spec",
                claim_type="empirical_finding",
                subject="mtp_depth",
                predicate="best_k",
                object=3,
                valid_from="2026-01-01",
                valid_to="2026-12-31",
                provenance={"discovery_model": "Olmo-3.1-32B"},
                verification={"status": STATUS_UNVERIFIED},
            ),
            TemporalKnowledgeClaim(
                id="CERE-KNOWLEDGE-000203",
                version="1.0.0",
                domain="opt",
                subdomain="spec",
                claim_type="empirical_finding",
                subject="mtp_depth",
                predicate="best_k",
                object=3,
                valid_from="2026-01-01",
                valid_to="2026-12-31",
                provenance={"discovery_model": "Qwen4-35B"},
                verification={"status": STATUS_UNVERIFIED},
            ),
        ]
    )

    audit = graph.detect_and_resolve_contradictions()
    assert audit["policy_invariants"]["multi_model_agreement_is_proof"] is False
    assert len(audit["agreement_clusters"]) == 1
    cluster = audit["agreement_clusters"][0]
    assert cluster["independent_family_count"] == 3
    assert cluster["agreement_is_proof"] is False
    assert cluster["independently_verified"] is False
    assert len(audit["verification_priority_queue"]) == 1

    # Agreement MUST NEVER promote any claim to independently verified
    for cid in ("CERE-KNOWLEDGE-000201", "CERE-KNOWLEDGE-000202", "CERE-KNOWLEDGE-000203"):
        c = graph.get_claim(cid)
        assert c.verification_status == STATUS_MULTI_MODEL_AGREEMENT_ONLY
        assert c.is_independently_verified is False


def test_executable_compiler_promotes_all_seed_executables_in_subprocess() -> None:
    graph = build_seed_temporal_knowledge_graph(nas_profiles_dir=None)
    results = graph.compile_all_executables(timeout_seconds=10.0)
    assert len(results) >= 4
    for res in results:
        assert res.passed is True, f"Expected pass for {res.claim_id}, got {res.failure_reason}: {res.stderr}"
        assert res.verification_status == STATUS_COMPILED_AND_VERIFIED
        assert res.tests_total >= 2
        assert res.tests_passed == res.tests_total
        assert res.tests_failed == 0
        claim = graph.get_claim(res.claim_id)
        assert claim.verification_status == STATUS_COMPILED_AND_VERIFIED
        assert claim.is_independently_verified is True


def test_executable_compiler_fails_closed_on_buggy_or_empty_implementation() -> None:
    buggy = TemporalKnowledgeClaim(
        id="CERE-KNOWLEDGE-000301",
        version="1.0.0",
        domain="algorithms",
        subdomain="math",
        claim_type="algorithmic_invariant",
        subject="buggy_add",
        predicate="exact_sum",
        object="a + b",
        executable_assets={
            "reference_implementation": "def buggy_add(a, b):\n    return a + b + 1\n",
            "regression_tests": "def test_sum():\n    assert buggy_add(2, 3) == 5\n",
        },
    )
    res_bug = compile_claim_to_executable(buggy, timeout_seconds=5.0)
    assert res_bug.passed is False
    assert res_bug.verification_status == STATUS_COMPILATION_FAILED
    assert buggy.verification_status == STATUS_COMPILATION_FAILED
    assert buggy.is_independently_verified is False

    no_tests = TemporalKnowledgeClaim(
        id="CERE-KNOWLEDGE-000302",
        version="1.0.0",
        domain="algorithms",
        subdomain="math",
        claim_type="algorithmic_invariant",
        subject="no_test_fn",
        predicate="noop",
        object="noop",
        executable_assets={
            "reference_implementation": "def noop():\n    return 1\n",
            "regression_tests": "x = noop()\n",  # zero test_* functions -> fail-closed!
        },
    )
    res_empty = compile_claim_to_executable(no_tests, timeout_seconds=5.0)
    assert res_empty.passed is False
    assert res_empty.verification_status == STATUS_COMPILATION_FAILED
    assert res_empty.failure_reason == "no_test_functions_discovered"


def test_economic_acquisition_guard_prefers_direct_ingest_for_public_datasets() -> None:
    wiki = evaluate_acquisition_economics(
        dataset_name="Wikidata",
        source_type="wikidata",
        fact_count=25_000,
        structured_available=True,
    )
    assert wiki.recommended_channel == "direct_structured_ingest"
    assert wiki.block_llm_extraction is True
    assert wiki.direct_cost_per_verified_fact_usd < wiki.llm_cost_per_verified_fact_usd
    assert wiki.cost_ratio_llm_over_direct > 50.0

    novel = evaluate_acquisition_economics(
        dataset_name="Implicit Debugging Heuristics",
        source_type="novel_implicit_heuristic",
        fact_count=200,
        structured_available=False,
    )
    assert novel.recommended_channel == "frontier_llm_extraction"
    assert novel.block_llm_extraction is False


# ---------------------------------------------------------------------------
# Priority #5: Student-Aware Trajectory Compiler & Causal MoE Expert Localization
# ---------------------------------------------------------------------------


def test_student_aware_trajectory_compiler_enforces_mix_ratio_and_contract() -> None:
    compiler = StudentAwareTrajectoryCompiler(
        student_model="Inkling-2-Mini",
        max_student_cot_tokens=512,
        target_reasoning_ratio=0.35,
        auto_check_builtin_split_c=False,
    )
    # Build skewed raw traces: 10 reasoning + 6 instruction (raw ratio = 62.5% > 50%)
    raw = build_seed_raw_donor_traces()
    extra_reasoning = [
        RawDonorTrace(
            trace_id=f"TRAJ-EXTRA-R{i}",
            trace_kind="reasoning",
            donor_model="DeepSeek-V4.1-Flash",
            domain="math_proofs",
            task_id=f"TASK-EXTRA-R{i}",
            prompt=f"Prove bound #{i} for nonnegative sequence sum.",
            problem_class="inequality_proof",
            constraints=["exact algebraic step"],
            available_capabilities=["sympy_algebra"],
            selected_capability="sympy_algebra",
            applicability="algebraic inequalities",
            reasoning_steps=[
                {"kind": "plan", "text": "Apply Cauchy-Schwarz inequality."},
                {"kind": "verification", "text": "Verified equality case holds on constant vectors."},
            ],
            verifier="sympy_check",
            verification_passed=True,
            verification_checks=["inequality_proved"],
            final_answer="Proven via Cauchy-Schwarz.",
        )
        for i in range(1, 6)
    ]
    res = compiler.compile_dataset(raw + extra_reasoning)
    summary = res["summary"]
    assert 0.25 <= summary["actual_reasoning_ratio"] <= 0.50
    assert summary["within_reasoning_mix_bounds"] is True
    assert summary["split_c_canary_leakage_count"] == 0
    assert summary["all_within_student_cot_budget"] is True

    # Validate exact ExecutableTrajectory contract fields
    required_fields = {
        "trajectory_id",
        "task",
        "abstraction",
        "available_capabilities",
        "decisions",
        "execution",
        "verification",
        "alternatives",
        "outcome",
        "resource_usage",
        "record_sha256",
    }
    for traj in res["trajectories"]:
        assert required_fields.issubset(traj.keys())
        assert "problem_class" in traj["abstraction"] and "constraints" in traj["abstraction"]
        assert "selected_capability" in traj["decisions"] and "applicability" in traj["decisions"]


def test_student_capacity_filter_compresses_bloated_cot_preserving_verification() -> None:
    compiler = StudentAwareTrajectoryCompiler(
        student_model="Inkling-2-Mini",
        max_student_cot_tokens=160,
        auto_check_builtin_split_c=False,
    )
    seed_traces = build_seed_raw_donor_traces()
    bloated = seed_traces[0]  # TRAJ-0001 has huge exploratory monologue + invariant_check + verification
    compiled = compiler.compile_single_trace(bloated)

    assert compiled.execution["raw_cot_tokens"] > 512
    assert compiled.execution["was_compressed"] is True
    assert compiled.execution["compiled_cot_tokens"] <= 160
    assert compiled.resource_usage["within_student_budget"] is True
    assert compiled.verification["preserved_all_verification_and_repair_steps"] is True

    step_kinds = {s["kind"] for s in compiled.execution["steps"]}
    assert "invariant_check" in step_kinds
    assert "verification" in step_kinds
    assert "exploratory_monologue" not in step_kinds


def test_error_driven_negative_trajectories_preserved_and_tagged() -> None:
    compiler = StudentAwareTrajectoryCompiler(
        student_model="Inkling-2-Mini",
        max_student_cot_tokens=512,
        auto_check_builtin_split_c=False,
    )
    res = compiler.compile_dataset(build_seed_raw_donor_traces())
    negatives = [t for t in res["trajectories"] if t["outcome"]["is_error_driven_negative"]]
    assert len(negatives) >= 2
    for neg in negatives:
        assert neg["outcome"]["self_correction_tag"] == "error_driven_repair"
        alt = neg["alternatives"][0]
        assert alt["type"] == "error_driven_negative_trajectory"
        assert alt["failed_approach"]
        assert alt["root_cause"]
        assert alt["verified_repair"]
        step_kinds = {s["kind"] for s in neg["execution"]["steps"]}
        assert "error_diagnosis" in step_kinds
        assert "repair" in step_kinds


def test_split_c_canary_leakage_blocked_and_strict_mode() -> None:
    canary_prompt = "SEALED SPLIT-C CANARY: compute secret zeta invariant for hidden audit bench 99123"
    base_traces = build_seed_raw_donor_traces()
    leaked_trace = RawDonorTrace(
        trace_id="TRAJ-CANARY-LEAK",
        trace_kind="instruction",
        donor_model="DeepSeek-V4.1-Flash",
        domain="security",
        task_id="SPLIT-C-0099",
        prompt=canary_prompt,
        problem_class="canary_test",
        constraints=[],
        available_capabilities=["none"],
        selected_capability="none",
        applicability="never",
        reasoning_steps=[{"kind": "verification", "text": "Verified canary."}],
        verifier="none",
        verification_passed=True,
        verification_checks=[],
        final_answer="leaked",
    )

    compiler = StudentAwareTrajectoryCompiler(
        sealed_canary_prompts=[canary_prompt],
        sealed_canary_ids=["SPLIT-C-0099"],
        auto_check_builtin_split_c=False,
        strict_raise_on_canary=False,
    )
    res = compiler.compile_dataset(base_traces + [leaked_trace])
    assert res["summary"]["blocked_split_c_canaries"] == 1
    assert res["summary"]["split_c_canary_leakage_count"] == 0
    assert all(t["trajectory_id"] != "TRAJ-CANARY-LEAK" for t in res["trajectories"])

    strict_compiler = StudentAwareTrajectoryCompiler(
        sealed_canary_prompts=[canary_prompt],
        auto_check_builtin_split_c=False,
        strict_raise_on_canary=True,
    )
    with pytest.raises(CanaryLeakageError):
        strict_compiler.compile_dataset(base_traces + [leaked_trace])


def test_nas_static_profile_scanner_tmp_dir_and_fallback(tmp_path: Path) -> None:
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    _make_mock_static_profile(
        profiles_dir / "inkling-2-mini.static_profile.json",
        family="inkling2_loop",
        num_layers=24,
        experts_per_layer=128,
        redundant_per_layer=14,
    )
    _make_mock_static_profile(
        profiles_dir / "kimi-linear-48b.static_profile.json",
        family="kimi_linear",
        num_layers=27,
        experts_per_layer=256,
        redundant_per_layer=8,
    )
    _make_mock_static_profile(
        profiles_dir / "olmo-3.1-32b.static_profile.json",
        family="olmo_dense",
        num_layers=64,
        experts_per_layer=0,
    )

    scanned = scan_nas_moe_profiles(profiles_dir)
    assert scanned["data_source"] == "real_nas_profiles"
    assert scanned["total_profiles_scanned"] == 3
    assert scanned["moe_model_count"] == 2
    assert scanned["dense_model_count"] == 1
    assert scanned["total_routed_experts_across_fleet"] == (24 * 128) + (27 * 256)

    # Empty dir cleanly falls back to synthetic Inkling-2-Mini topology
    fallback = scan_nas_moe_profiles(tmp_path / "does_not_exist")
    assert fallback["data_source"] == "synthetic_fallback"
    assert fallback["moe_model_count"] == 1
    assert fallback["total_routed_experts_across_fleet"] == 3072


def test_causal_moe_localizer_sub_1pct_ablation_and_low_collateral(tmp_path: Path) -> None:
    localizer = CausalMoeExpertLocalizer(
        num_layers=24,
        experts_per_layer=128,
        top_k=8,
        seed=20261205,
    )
    report = localizer.localize_and_verify(profiles_dir=tmp_path / "missing_profiles")
    assert report["architecture"]["total_experts"] == 3072
    assert report["summary"]["all_causal_ablation_gates_passed"] is True

    for dom in CAPABILITY_DOMAINS:
        d = report["domain_localizations"][dom]
        assert d["discovered_expert_count"] <= 20
        assert d["discovered_expert_fraction_pct"] < 1.0
        assert d["under_1pct_expert_budget"] is True
        assert d["targeted_recall_drop"] >= 0.40, f"{dom} drop too small: {d['targeted_recall_drop']}"
        assert d["max_unrelated_collateral_drop"] <= 0.03, f"{dom} collateral too high: {d['max_unrelated_collateral_drop']}"
        assert d["meets_causal_drop_threshold_40pct"] is True
        assert d["meets_collateral_threshold_3pct"] is True
        # Ensure discovered experts genuinely had positive delta_route_prob
        assert all(e["delta_route_prob"] > 0.0 for e in d["discovered_experts"])


def test_emo_selective_deployment_25pct_and_12_5pct_outperforms_random(tmp_path: Path) -> None:
    localizer = CausalMoeExpertLocalizer(
        num_layers=24,
        experts_per_layer=128,
        top_k=8,
        seed=20261205,
    )
    report = localizer.localize_and_verify(profiles_dir=tmp_path / "missing_profiles")
    emo = report["emo_selective_deployment"]

    for label, expected_active, expected_saved in (("25.0%", 768, 75.0), ("12.5%", 384, 87.5)):
        tier = emo[label]
        assert tier["active_experts_retained"] == expected_active
        assert tier["expert_weight_memory_reduction_pct"] == expected_saved
        assert tier["emo_selective"]["causal_circuit_preservation_pct"] >= 95.0
        assert tier["emo_selective"]["recall_retention_ratio"] >= 0.90
        assert tier["emo_advantage_over_random_recall"] >= 0.25


# ---------------------------------------------------------------------------
# End-to-End CLI Tests (JSON/JSONL, ET-Only Markdown, Zero UTC, SHA-256 Manifests)
# ---------------------------------------------------------------------------


def test_temporal_kg_cli_end_to_end_et_only_and_sha256_manifest(tmp_path: Path) -> None:
    out_dir = tmp_path / "kg_out"
    empty_profiles = tmp_path / "no_profiles"
    rc = temporal_kg_main(["--out", str(out_dir), "--nas-profiles-dir", str(empty_profiles)])
    assert rc == 0

    kg_json = out_dir / "temporal_knowledge_graph.json"
    audit_json = out_dir / "contradiction_audit.json"
    report_md = out_dir / "TEMPORAL_KNOWLEDGE_GRAPH_REPORT.md"
    manifest_json = out_dir / "temporal_knowledge_graph_manifest.json"

    for p in (kg_json, audit_json, report_md, manifest_json):
        assert p.is_file(), f"Missing expected artifact: {p}"

    kg_data = json.loads(kg_json.read_text(encoding="utf-8"))
    assert kg_data["claim_count"] >= 12
    audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit_data["summary"]["claims_compiled_and_verified"] >= 4
    assert audit_data["summary"]["total_contradictions_detected"] >= 2

    md_text = report_md.read_text(encoding="utf-8")
    assert "UTC" not in md_text
    assert ("EST" in md_text) or ("EDT" in md_text)

    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert manifest["artifact_count"] == 3
    for rel_name, meta in manifest["artifacts"].items():
        art_path = out_dir / rel_name
        assert art_path.is_file()
        assert meta["sha256"] == _sha256_file(art_path)
        assert meta["bytes"] == art_path.stat().st_size


def test_trajectory_and_moe_cli_end_to_end_et_only_and_sha256_manifest(tmp_path: Path) -> None:
    out_dir = tmp_path / "p5_out"
    mock_profiles = tmp_path / "mock_profiles"
    mock_profiles.mkdir()
    _make_mock_static_profile(
        mock_profiles / "inkling-2-mini.static_profile.json",
        family="inkling2_loop",
        num_layers=24,
        experts_per_layer=128,
    )

    rc = traj_moe_main(["--out", str(out_dir), "--nas-profiles-dir", str(mock_profiles)])
    assert rc == 0

    traj_jsonl = out_dir / "student_aware_trajectories.jsonl"
    moe_json = out_dir / "causal_moe_expert_localization.json"
    report_md = out_dir / "TRAJECTORY_AND_MOE_LOCALIZATION_REPORT.md"
    manifest_json = out_dir / "trajectory_and_moe_localization_manifest.json"

    for p in (traj_jsonl, moe_json, report_md, manifest_json):
        assert p.is_file(), f"Missing expected artifact: {p}"

    traj_rows = [json.loads(line) for line in traj_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(traj_rows) >= 10
    assert all(r["resource_usage"]["within_student_budget"] for r in traj_rows)

    moe_data = json.loads(moe_json.read_text(encoding="utf-8"))
    assert moe_data["summary"]["all_causal_ablation_gates_passed"] is True
    assert moe_data["nas_moe_router_inventory"]["data_source"] == "real_nas_profiles"

    md_text = report_md.read_text(encoding="utf-8")
    assert "UTC" not in md_text
    assert ("EST" in md_text) or ("EDT" in md_text)

    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert manifest["artifact_count"] == 3
    for rel_name, meta in manifest["artifacts"].items():
        art_path = out_dir / rel_name
        assert art_path.is_file()
        assert meta["sha256"] == _sha256_file(art_path)
        assert meta["bytes"] == art_path.stat().st_size
