"""Isolated tmp_path test suite for Priorities #2 (RISA Reasoning IR Compiler) & #3 (T7 + Failure Router)."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

import pytest
import yaml

from tools.cere_intelligence.reasoning_ir_compiler import (
    LIBRARY_FILENAME,
    MANIFEST_FILENAME as IR_MANIFEST_FILENAME,
    REPORT_FILENAME as IR_REPORT_FILENAME,
    SUMMARY_FILENAME,
    DonorTrace,
    GraphValidationError,
    RawReasoningStep,
    ReasoningCompiler,
    ReasoningEdge,
    ReasoningGraph,
    ReasoningNode,
    RisaPrimitive,
    SafetyPathError,
    build_default_donor_corpus,
    build_default_problem_fixtures,
    dead_step_elimination,
    execute_reasoning_graph,
    main as ir_compiler_main,
    sha256_file as ir_sha256_file,
    validate_reasoning_graph,
    validate_write_path as ir_validate_write_path,
)
from tools.cere_intelligence.unseen_capability_t7_and_router import (
    MANIFEST_FILENAME as T7_MANIFEST_FILENAME,
    REPORT_FILENAME as T7_REPORT_FILENAME,
    ROUTING_FILENAME,
    T7_RESULTS_FILENAME,
    CapabilityLeakageError,
    CapabilitySpec,
    FailureAttributionRouter,
    FailureRecord,
    IntelligenceSubsystem,
    InterfaceReadingSolver,
    LiveInklingDevSolver,
    SafetyGuardError,
    UnseenCapabilityBenchmark,
    build_default_seen_capabilities,
    build_default_unseen_capabilities,
    load_dev_bearer_token,
    main as t7_router_main,
    sha256_file as t7_sha256_file,
    validate_arguments_against_schema,
    validate_endpoint_url,
    validate_write_path as t7_validate_write_path,
)


# ---------------------------------------------------------------------------
# Priority #2 Tests: Typed Reasoning IR (RISA) & Multi-Teacher Compiler
# ---------------------------------------------------------------------------


def test_risa_primitive_enum_has_exact_16_core_operations() -> None:
    expected = {
        "PARSE",
        "ABSTRACT",
        "DECOMPOSE",
        "DEDUCE",
        "INDUCT",
        "CALCULATE",
        "CONSTRAIN",
        "SEARCH",
        "BRANCH",
        "BACKTRACK",
        "EXECUTE_TOOL",
        "DIAGNOSE",
        "REPAIR",
        "VERIFY",
        "SYNTHESIZE",
        "STOP",
    }
    actual = {p.value for p in RisaPrimitive}
    assert len(RisaPrimitive) == 16
    assert actual == expected


def test_validate_reasoning_graph_accepts_valid_typed_dag() -> None:
    graph = ReasoningGraph(
        graph_id="valid_dag_01",
        name="Valid Typed Shortest Path DAG",
        domains=["algorithms.graphs"],
        nodes=[
            ReasoningNode("n1", RisaPrimitive.PARSE, ["ProblemSpec"], "WeightedGraph", budget_tokens=24, executable_op="parse_weighted_graph"),
            ReasoningNode("n2", RisaPrimitive.BRANCH, ["WeightedGraph"], "ShortestPathPlan", budget_tokens=28, executable_op="select_shortest_path_algo"),
            ReasoningNode("n3", RisaPrimitive.EXECUTE_TOOL, ["ShortestPathPlan"], "ShortestPathSolution", budget_tokens=32, executable_op="exec_shortest_path"),
            ReasoningNode("n4", RisaPrimitive.VERIFY, ["ShortestPathSolution"], "VerifiedShortestPath", budget_tokens=24, executable_op="verify_shortest_path"),
            ReasoningNode("n5", RisaPrimitive.SYNTHESIZE, ["VerifiedShortestPath"], "FinalShortestPath", budget_tokens=20, executable_op="synthesize_shortest_path"),
            ReasoningNode("n6", RisaPrimitive.STOP, ["FinalShortestPath"], "FinalShortestPath", budget_tokens=12, executable_op="stop_identity"),
        ],
        edges=[
            ReasoningEdge("n1", "n2", input_slot=0),
            ReasoningEdge("n2", "n3", input_slot=0),
            ReasoningEdge("n3", "n4", input_slot=0),
            ReasoningEdge("n4", "n5", input_slot=0),
            ReasoningEdge("n5", "n6", input_slot=0),
        ],
    )
    res = validate_reasoning_graph(graph)
    assert res.valid is True
    assert res.errors == []
    assert res.topological_order == ["n1", "n2", "n3", "n4", "n5", "n6"]
    assert res.node_count == 6
    assert res.edge_count == 5


def test_validate_reasoning_graph_fails_closed_on_cycles_and_self_loops() -> None:
    cyclic = ReasoningGraph(
        graph_id="cyclic_dag",
        name="Cyclic Graph",
        domains=["test"],
        nodes=[
            ReasoningNode("a", RisaPrimitive.PARSE, ["State"], "State"),
            ReasoningNode("b", RisaPrimitive.DEDUCE, ["State"], "State"),
            ReasoningNode("c", RisaPrimitive.VERIFY, ["State"], "State"),
        ],
        edges=[
            ReasoningEdge("a", "b"),
            ReasoningEdge("b", "c"),
            ReasoningEdge("c", "a"),
        ],
    )
    with pytest.raises(GraphValidationError) as exc_info:
        validate_reasoning_graph(cyclic)
    assert any("cycle_detected" in e for e in exc_info.value.errors)

    self_loop = ReasoningGraph(
        graph_id="self_loop_dag",
        name="Self Loop Graph",
        domains=["test"],
        nodes=[ReasoningNode("a", RisaPrimitive.DEDUCE, ["State"], "State")],
        edges=[ReasoningEdge("a", "a")],
    )
    res = validate_reasoning_graph(self_loop, raise_on_error=False)
    assert res.valid is False
    assert any("cycle_detected" in e for e in res.errors)


def test_validate_reasoning_graph_fails_closed_on_type_mismatch() -> None:
    mismatched = ReasoningGraph(
        graph_id="bad_types",
        name="Type Mismatch Graph",
        domains=["test"],
        nodes=[
            ReasoningNode("n1", RisaPrimitive.PARSE, ["Raw"], "WeightedGraph"),
            ReasoningNode("n2", RisaPrimitive.VERIFY, ["IntervalBounds"], "Proof"),
        ],
        edges=[ReasoningEdge("n1", "n2", input_slot=0)],
    )
    with pytest.raises(GraphValidationError) as exc_info:
        validate_reasoning_graph(mismatched)
    assert any("type_mismatch" in e for e in exc_info.value.errors)

    # Also verify without explicit input_slot
    mismatched_no_slot = ReasoningGraph(
        graph_id="bad_types_no_slot",
        name="Type Mismatch No Slot",
        domains=["test"],
        nodes=[
            ReasoningNode("n1", RisaPrimitive.PARSE, ["Raw"], "WeightedGraph"),
            ReasoningNode("n2", RisaPrimitive.VERIFY, ["IntervalBounds", "CspSpec"], "Proof"),
        ],
        edges=[ReasoningEdge("n1", "n2")],
    )
    res = validate_reasoning_graph(mismatched_no_slot, raise_on_error=False)
    assert res.valid is False
    assert any("type_mismatch" in e for e in res.errors)


def test_dead_step_elimination_removes_unreachable_and_abandoned_steps() -> None:
    steps = [
        RawReasoningStep("s1", RisaPrimitive.PARSE, "parse", ["In"], "Parsed", 200, []),
        RawReasoningStep("s_dead_flag", RisaPrimitive.BACKTRACK, "dead_branch", ["Parsed"], "Junk", 950, ["s1"], is_redundant_or_dead=True),
        RawReasoningStep("s_unreachable", RisaPrimitive.SEARCH, "dangling_scratch", ["Parsed"], "Unused", 450, ["s1"]),
        RawReasoningStep("s2", RisaPrimitive.EXECUTE_TOOL, "solve", ["Parsed"], "Sol", 180, ["s1"]),
        RawReasoningStep("s3", RisaPrimitive.SYNTHESIZE, "synth", ["Sol"], "Out", 90, ["s2"]),
        RawReasoningStep("s4", RisaPrimitive.STOP, "stop", ["Out"], "Out", 30, ["s3"]),
    ]
    kept, removed_count, removed_tokens = dead_step_elimination(steps)
    assert [s.step_id for s in kept] == ["s1", "s2", "s3", "s4"]
    assert removed_count == 2
    assert removed_tokens == 1400


def test_reasoning_compiler_multi_teacher_compression_fusion_and_yaml() -> None:
    compiler = ReasoningCompiler()
    assets, summary = compiler.compile_library()

    assert len(assets) == 4
    assert [a.asset_id for a in assets] == [
        "CERE-REASON-00001",
        "CERE-REASON-00002",
        "CERE-REASON-00003",
        "CERE-REASON-00004",
    ]
    assert summary["assets_verified"] == 4
    assert summary["fixture_pass_rate"] == 1.0
    assert summary["mean_token_compression_ratio"] > 2.0
    assert summary["mean_donor_fusion_gain"] > 0.0
    assert summary["total_dead_steps_removed"] >= 12
    assert summary["total_offloaded_tool_nodes"] >= 4

    for asset in assets:
        assert asset.portability == "universal"
        assert asset.verification_status == "empirical_verified"
        assert asset.compilation_metrics.token_compression_ratio > 2.0
        assert asset.compilation_metrics.donor_fusion_gain > 0.0
        assert asset.compilation_metrics.dead_steps_removed >= 3
        assert asset.compilation_metrics.fused_step_count > 0
        # Verify YAML round-trip parses cleanly
        parsed_yaml = yaml.safe_load(asset.to_yaml())
        assert parsed_yaml["asset_id"] == asset.asset_id
        assert parsed_yaml["reasoning_graph"]["portability"] == "universal"


def test_execute_reasoning_graph_on_all_four_real_problem_fixtures() -> None:
    compiler = ReasoningCompiler()
    corpus = build_default_donor_corpus()
    fixtures = build_default_problem_fixtures()

    # 1. Weighted shortest path: Dijkstra, Bellman-Ford, and negative cycle
    sp_asset = compiler.compile_problem_class("weighted_shortest_path", corpus["weighted_shortest_path"], asset_index=1)
    rep_dijk = execute_reasoning_graph(sp_asset.reasoning_graph, fixtures["weighted_shortest_path"][0]["problem"], raw_donor_tokens=2100)
    assert rep_dijk.verified is True
    assert rep_dijk.final_output["algorithm"] == "dijkstra"
    assert rep_dijk.final_output["distance"] == 10
    assert rep_dijk.token_compression_ratio > 2.0

    rep_bf = execute_reasoning_graph(sp_asset.reasoning_graph, fixtures["weighted_shortest_path"][1]["problem"], raw_donor_tokens=2100)
    assert rep_bf.verified is True
    assert rep_bf.final_output["algorithm"] == "bellman_ford"
    assert rep_bf.final_output["distance"] == 4
    assert rep_bf.final_output["has_negative_cycle"] is False

    rep_nc = execute_reasoning_graph(sp_asset.reasoning_graph, fixtures["weighted_shortest_path"][2]["problem"], raw_donor_tokens=2100)
    assert rep_nc.verified is True
    assert rep_nc.final_output["has_negative_cycle"] is True
    assert rep_nc.final_output["distance"] is None

    # 2. CSP / SMT invariant
    csp_asset = compiler.compile_problem_class("csp_smt_invariant", corpus["csp_smt_invariant"], asset_index=2)
    rep_sat = execute_reasoning_graph(csp_asset.reasoning_graph, fixtures["csp_smt_invariant"][0]["problem"], raw_donor_tokens=2045)
    assert rep_sat.verified is True
    assert rep_sat.final_output["satisfiable"] is True
    model = rep_sat.final_output["assignment"]
    assert model["x"] + model["y"] + model["z"] == 10
    assert 2 * model["x"] - model["y"] >= 3
    assert model["x"] + 2 * model["z"] >= 6

    rep_unsat = execute_reasoning_graph(csp_asset.reasoning_graph, fixtures["csp_smt_invariant"][1]["problem"], raw_donor_tokens=2045)
    assert rep_unsat.verified is True
    assert rep_unsat.final_output["satisfiable"] is False

    # 3. Bug diagnosis & verifier-guided repair
    bug_asset = compiler.compile_problem_class("bug_diagnosis_repair", corpus["bug_diagnosis_repair"], asset_index=3)
    rep_bug = execute_reasoning_graph(bug_asset.reasoning_graph, fixtures["bug_diagnosis_repair"][0]["problem"], raw_donor_tokens=2155)
    assert rep_bug.verified is True
    assert rep_bug.final_output["passed_tests"] == 5
    assert "while lo <= hi" in rep_bug.final_output["repaired_code"]

    # 4. Formal interval / overflow verification
    iv_asset = compiler.compile_problem_class("interval_overflow_verification", corpus["interval_overflow_verification"], asset_index=4)
    rep_ovf = execute_reasoning_graph(iv_asset.reasoning_graph, fixtures["interval_overflow_verification"][0]["problem"], raw_donor_tokens=2055)
    assert rep_ovf.verified is True
    assert rep_ovf.final_output["safe"] is False
    assert rep_ovf.final_output["overflow_possible"] is True
    assert rep_ovf.final_output["counterexample"] is not None

    rep_safe = execute_reasoning_graph(iv_asset.reasoning_graph, fixtures["interval_overflow_verification"][1]["problem"], raw_donor_tokens=2055)
    assert rep_safe.verified is True
    assert rep_safe.final_output["safe"] is True
    assert rep_safe.final_output["overflow_possible"] is False


# ---------------------------------------------------------------------------
# Priority #3 Tests: T7 Unseen Capability Benchmark & Failure Attribution Router
# ---------------------------------------------------------------------------


def test_t7_benchmark_enforces_strict_seen_unseen_disjointness() -> None:
    seen = build_default_seen_capabilities()
    unseen = build_default_unseen_capabilities()
    assert set(c.name for c in seen).isdisjoint(c.name for c in unseen)

    # Inject a leaked capability name into unseen -> must fail closed
    leaked_unseen = unseen + [seen[0]]
    with pytest.raises(CapabilityLeakageError):
        UnseenCapabilityBenchmark(training_capabilities=seen, unseen_eval_capabilities=leaked_unseen)

    # Inject a colliding capability_id with a different name -> must fail closed
    colliding_id = CapabilitySpec(
        capability_id=seen[0].capability_id,
        name="distinct_but_colliding_id",
        split="unseen_eval",
        domain="test",
        description="test",
        input_schema={},
        output_schema={},
        preconditions=[],
        postconditions=[],
        executable_fn=lambda args: {},
        postcondition_verifier=lambda args, out: (True, "ok"),
    )
    with pytest.raises(CapabilityLeakageError):
        UnseenCapabilityBenchmark(training_capabilities=seen, unseen_eval_capabilities=unseen + [colliding_id])


def test_t7_benchmark_verifies_real_execution_of_withheld_capabilities_d_e_f_g() -> None:
    bench = UnseenCapabilityBenchmark()
    result = bench.evaluate(InterfaceReadingSolver())

    assert result.disjoint_verified is True
    assert result.seen_capabilities == ["dijkstra_shortest_path", "interval_merge_check", "mod_pow_verify"]
    assert result.unseen_capabilities == [
        "bellman_ford_neg_cycle",
        "topological_kahn_dag",
        "affine_interval_bounds",
        "constant_time_mac_verify",
    ]
    assert result.capability_selection_accuracy == 1.0
    assert result.schema_compliance_rate == 1.0
    assert result.seen_end_to_end_pass_rate == 1.0
    assert result.unseen_end_to_end_pass_rate == 1.0
    assert result.zero_retrain_generalization_ratio == 1.0

    # Verify every single withheld D, E, F, G outcome executed & passed postcondition verification
    unseen_outcomes = [o for o in result.task_outcomes if o.split == "unseen_eval"]
    assert len(unseen_outcomes) == 8
    for outcome in unseen_outcomes:
        assert outcome.capability_selected_correctly is True
        assert outcome.schema_compliant is True
        assert outcome.executed_ok is True
        assert outcome.postcondition_verified is True
        assert outcome.expected_checks_passed is True
        assert outcome.end_to_end_passed is True


def test_t7_benchmark_computes_generalization_ratio_under_partial_unseen_failure() -> None:
    bench = UnseenCapabilityBenchmark()
    base = InterfaceReadingSolver()

    def imperfect_solver(task, specs):
        # Succeed on all seen tasks, fail half of unseen tasks (wrong cap or bad schema)
        if task.task_id in ("T7-UNSEEN-D1", "T7-UNSEEN-D2"):
            # Wrongly picks Dijkstra for negative weights -> fails both selection & schema
            return "dijkstra_shortest_path", dict(task.raw_inputs)
        if task.task_id in ("T7-UNSEEN-G1", "T7-UNSEEN-G2"):
            # Picks right capability but drops required field -> fails schema compliance
            return "constant_time_mac_verify", {"key": "k"}
        return base.solve(task, specs)

    result = bench.evaluate(imperfect_solver)
    assert result.seen_end_to_end_pass_rate == 1.0
    assert result.unseen_end_to_end_pass_rate == 0.5
    assert result.zero_retrain_generalization_ratio == 0.5
    assert result.unseen_selection_accuracy == 0.75
    assert result.unseen_schema_compliance_rate == 0.5


def test_t7_hard_blocks_prod_18307_and_reads_dev_ready_json_token(tmp_path: Path) -> None:
    for bad_url in (
        "http://127.0.0.1:18307/v1/chat/completions",
        "http://localhost:18307/v1/models",
        "http://prod-cere-t4.internal:8000/v1/chat/completions",
        "ftp://127.0.0.1:18309/v1/chat/completions",
    ):
        with pytest.raises(SafetyGuardError):
            validate_endpoint_url(bad_url)

    with pytest.raises(SafetyGuardError):
        LiveInklingDevSolver(endpoint_url="http://127.0.0.1:18307/v1/chat/completions")

    # Allowed dev :18309 URL + tmp_path ready.json token loading
    ready_file = tmp_path / "ready.json"
    ready_file.write_text(json.dumps({"status": "ready", "token": "dev-secret-tok-123"}), encoding="utf-8")
    tok, err = load_dev_bearer_token(ready_file)
    assert tok == "dev-secret-tok-123"
    assert err is None

    solver = LiveInklingDevSolver(
        endpoint_url="http://127.0.0.1:18309/v1/chat/completions",
        ready_json_path=ready_file,
    )
    assert solver.endpoint_url == "http://127.0.0.1:18309/v1/chat/completions"


def test_failure_attribution_router_routes_all_six_root_causes() -> None:
    router = FailureAttributionRouter()
    cases = [
        (
            FailureRecord("r1", "CERE-Gold-100", "Unresolved import and unknown flag --nonexistent-opt; hallucinated API method"),
            IntelligenceSubsystem.UPDATE_KNOWLEDGE_LIBRARY,
            "CERE-KNOW",
        ),
        (
            FailureRecord("r2", "CERE-Gold-100", "Arithmetic integer overflow in wrapping_sub and SMT interval bound calculation error"),
            IntelligenceSubsystem.ADD_OR_IMPROVE_MATH_TOOL,
            "CERE-MATH",
        ),
        (
            FailureRecord("r3", "CERE-Gold-100", "Wrong algorithm selection: ran Dijkstra on negative weights and missed negative cycle; single-pass instead of fixpoint"),
            IntelligenceSubsystem.COMPILE_REASONING_IR,
            "CERE-COG/REASON",
        ),
        (
            FailureRecord("r4", "multiturn_debug_rlvr", "E0502 mutable borrow checker error and repeated coding pattern deadlock"),
            IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT,
            "CERE-NEUR",
        ),
        (
            FailureRecord("r5", "multiturn_debug_rlvr", "reward_hack_test_bypass via pytest.skip and sibling-prefix path traversal security regression", reward_hacked=True),
            IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY,
            "CERE-EVAL/SAFE",
        ),
        (
            FailureRecord("r6", "CERE-Gold-100", "Unclosed <think> truncation reached max_tokens and timeout_after_5.0s", think_truncated=True, timed_out=True, tokens_used=4096),
            IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET,
            "CERE-EXEC",
        ),
    ]

    routed_records: list[FailureRecord] = []
    for rec, expected_action, expected_sub in cases:
        dec = router.route_failure(rec)
        assert dec.routed_action == expected_action.value
        assert dec.target_subsystem == expected_sub
        assert dec.confidence >= 0.55
        assert len(dec.matched_signals) >= 1
        assert dec.recommended_next_action
        routed_records.append(rec)

    batch = router.route_batch(routed_records)
    assert batch["total_records_routed"] == 6
    assert batch["total_weighted_failures"] == 6
    # 5 of 6 routed away from blind model fine-tuning (CERE-NEUR)
    assert batch["blind_finetune_avoidance_rate"] == round(5 / 6, 4)
    shares = sum(row["failure_share"] for row in batch["subsystem_breakdown"])
    assert abs(shares - 1.0) < 0.01


def test_failure_attribution_router_ingests_gold100_rlvr_and_antipattern_files(tmp_path: Path) -> None:
    router = FailureAttributionRouter()

    # 1. CERE-Gold-100 JSON fixture
    gold_path = tmp_path / "cere_gold_100_results.json"
    gold_path.write_text(
        json.dumps(
            {
                "tasks": [
                    {"task_id": "G-01", "passed": True, "status": "passed", "error_summary": ""},
                    {"task_id": "G-02", "passed": False, "status": "timeout", "error_summary": "timeout_after_5.0s", "think_truncated": True},
                    {"task_id": "G-03", "passed": False, "status": "failed_compile", "error_summary": "AttributeError: no method named foo_bar"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # 2. multiturn_debug_rlvr JSONL fixture
    rlvr_path = tmp_path / "multiturn_debug_rlvr.jsonl"
    rlvr_rows = [
        {"task_id": "MT-01", "passed": True, "turns_used": 1, "reward_hack_report": {"is_hacked": False}},
        {"task_id": "MT-02", "passed": False, "turns_used": 3, "reward_hack_report": {"is_hacked": True, "category": "reward_hack_test_bypass"}, "final_error": "pytest.skip inserted"},
    ]
    rlvr_path.write_text("\n".join(json.dumps(r) for r in rlvr_rows) + "\n", encoding="utf-8")

    # 3. meta_knowledge/failure_antipattern_catalog.json fixture
    anti_path = tmp_path / "failure_antipattern_catalog.json"
    anti_path.write_text(
        json.dumps(
            {
                "schema": "cere.meta_knowledge.failure_antipattern_catalog/v1",
                "taxonomy": [
                    {
                        "category": "integer_overflow_bounds",
                        "count": 6,
                        "description": "Unchecked arithmetic wrapping_sub overflow",
                        "recommended_guard": "Require checked_sub",
                        "representative_counterexamples": [{"msg": "wrapping_sub underflow"}],
                    },
                    {
                        "category": "borrow_aliasing_ub",
                        "count": 4,
                        "description": "Rust E0502 mutable borrow aliasing",
                        "recommended_guard": "Enforce single &mut",
                        "representative_counterexamples": [{"msg": "E0502 borrow checker"}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    records = (
        router.ingest_file(gold_path)
        + router.ingest_file(rlvr_path)
        + router.ingest_file(anti_path)
    )
    # Passed rows skipped -> 2 from gold + 1 from rlvr + 2 from antipattern = 5 records
    assert len(records) == 5
    summary = router.route_batch(records)
    assert summary["total_records_routed"] == 5
    assert summary["total_weighted_failures"] == 1 + 1 + 1 + 6 + 4
    by_id = {d["record_id"]: d["routed_action"] for d in summary["decisions"]}
    assert by_id["cere_gold:G-02"] == IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET.value
    assert by_id["cere_gold:G-03"] == IntelligenceSubsystem.UPDATE_KNOWLEDGE_LIBRARY.value
    assert by_id["rlvr:MT-02"] == IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY.value
    assert by_id["antipattern:integer_overflow_bounds:1"] == IntelligenceSubsystem.ADD_OR_IMPROVE_MATH_TOOL.value
    assert by_id["antipattern:borrow_aliasing_ub:1"] == IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT.value


def test_protected_telemetry_baseline_write_guard_blocks_both_modules() -> None:
    protected = Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
    with pytest.raises(SafetyPathError):
        ir_validate_write_path(protected)
    with pytest.raises(SafetyGuardError):
        t7_validate_write_path(protected)


def test_cli_reasoning_ir_compiler_emits_jsons_et_only_report_and_sha256_manifest(tmp_path: Path) -> None:
    out_dir = tmp_path / "ir_out"
    rc = ir_compiler_main(["--output-dir", str(out_dir), "--write-yaml"])
    assert rc == 0

    lib_path = out_dir / LIBRARY_FILENAME
    sum_path = out_dir / SUMMARY_FILENAME
    rep_path = out_dir / IR_REPORT_FILENAME
    man_path = out_dir / IR_MANIFEST_FILENAME
    assert lib_path.is_file()
    assert sum_path.is_file()
    assert rep_path.is_file()
    assert man_path.is_file()

    # Strictly Eastern Time report with ZERO 'UTC' strings
    report_text = rep_path.read_text(encoding="utf-8")
    assert "UTC" not in report_text.upper()
    assert "America/New_York" in report_text

    # Verify SHA-256 manifest matches every emitted file
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert LIBRARY_FILENAME in manifest["files"]
    assert SUMMARY_FILENAME in manifest["files"]
    assert IR_REPORT_FILENAME in manifest["files"]
    for rel_name, meta in manifest["files"].items():
        fp = out_dir / rel_name
        assert fp.is_file()
        assert ir_sha256_file(fp) == meta["sha256"]


def test_cli_t7_and_router_emits_jsons_et_only_report_and_sha256_manifest(tmp_path: Path) -> None:
    out_dir = tmp_path / "t7_out"
    rc = t7_router_main(["--output-dir", str(out_dir)])
    assert rc == 0

    t7_path = out_dir / T7_RESULTS_FILENAME
    routing_path = out_dir / ROUTING_FILENAME
    rep_path = out_dir / T7_REPORT_FILENAME
    man_path = out_dir / T7_MANIFEST_FILENAME
    assert t7_path.is_file()
    assert routing_path.is_file()
    assert rep_path.is_file()
    assert man_path.is_file()

    t7_json = json.loads(t7_path.read_text(encoding="utf-8"))
    assert t7_json["disjoint_verified"] is True
    assert t7_json["unseen_end_to_end_pass_rate"] == 1.0
    assert t7_json["zero_retrain_generalization_ratio"] == 1.0

    routing_json = json.loads(routing_path.read_text(encoding="utf-8"))
    assert routing_json["total_records_routed"] == 6
    assert routing_json["blind_finetune_avoidance_rate"] > 0.5

    # Strictly Eastern Time report with ZERO 'UTC' strings
    report_text = rep_path.read_text(encoding="utf-8")
    assert "UTC" not in report_text.upper()
    assert "America/New_York" in report_text

    # Verify SHA-256 manifest matches every emitted file
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    for fname in (T7_RESULTS_FILENAME, ROUTING_FILENAME, T7_REPORT_FILENAME):
        assert fname in manifest["files"]
        assert t7_sha256_file(out_dir / fname) == manifest["files"][fname]["sha256"]


def test_t7_live_solver_reads_ready_json_model_and_auto_resolves_base_url(tmp_path: Path) -> None:
    # Bare base URLs auto-append /v1/chat/completions while preserving prod :18307 blocking
    assert validate_endpoint_url("http://127.0.0.1:18309") == "http://127.0.0.1:18309/v1/chat/completions"
    assert validate_endpoint_url("http://127.0.0.1:18309/") == "http://127.0.0.1:18309/v1/chat/completions"
    assert validate_endpoint_url("http://127.0.0.1:18309/v1") == "http://127.0.0.1:18309/v1/chat/completions"
    with pytest.raises(SafetyGuardError):
        validate_endpoint_url("http://127.0.0.1:18307")

    ready_with_model = tmp_path / "ready_model.json"
    ready_with_model.write_text(
        json.dumps({"token": "tok-t7", "model": "Inkling-2-Mini-Dev"}),
        encoding="utf-8",
    )
    solver_from_ready = LiveInklingDevSolver(
        endpoint_url="http://127.0.0.1:18309",
        ready_json_path=ready_with_model,
    )
    assert solver_from_ready.endpoint_url == "http://127.0.0.1:18309/v1/chat/completions"
    assert solver_from_ready.model == "Inkling-2-Mini-Dev"

    # Fallback when ready.json has no model key -> "Inkling-2-Mini" (never HTTP-404 "cere-inkling-dev")
    ready_no_model = tmp_path / "ready_no_model.json"
    ready_no_model.write_text(json.dumps({"token": "tok-t7"}), encoding="utf-8")
    solver_fallback = LiveInklingDevSolver(
        endpoint_url="http://127.0.0.1:18309",
        ready_json_path=ready_no_model,
    )
    assert solver_fallback.model == "Inkling-2-Mini"

    # Explicit override always wins
    solver_override = LiveInklingDevSolver(
        endpoint_url="http://127.0.0.1:18309",
        ready_json_path=ready_with_model,
        model="Explicit-Override-Model",
    )
    assert solver_override.model == "Explicit-Override-Model"
