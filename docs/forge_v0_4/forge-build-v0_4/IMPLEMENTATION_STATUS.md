# Implementation status (Forge v0.4 Intelligence profile)

This file records what the Axon repository implements of this package. It is informative. The specifications in
this package stay normative and stay DRAFT.

- Implementation: crate `crates/axon-forge-intel` (library and the `forge-intel` binary), built to
  `tasks/forge-intel-spec.md` items FI-0..FI-11. Two owner rows were built afterwards outside that crate: the
  attachment verbs of `axon-loop` (FI-96) and the adapter crate `crates/axon-forge-fabric` (FI-97, receipt half).
- Nothing in the product calls the crate. It holds no authority and mints no CX-32 evidence identity and no CX-13
  execution receipt; the receipt the adapter cites is issued by Compute Fabric. `production_proof` is `false`.
- No model, GPU or paid service was run. Every measurement the tests make uses offline stub generators, and a report
  built from them is `HOLD` with a `mock_generator` limitation.
- Test paths below are relative to `crates/axon-forge-intel/`, in the form `file::test name`. Run them with
  `cargo test --locked -p axon-forge-intel`.
- Owner rows FI-90..FI-98 are the `needs-human` table in `tasks/forge-intel-spec.md` section 4.

## What is built

| package part | built | not built (owner row) |
|---|---|---|
| Nine `forge.intel.*` schemas | typed contracts with a schema layer equal to the package schemas on the fixtures, a semantic layer, canonical bytes and the `cl22` document reference | binding identity by the `FORGE-WSB` construction (FI-94) |
| MicroMachine contract (ISPEC 3; P0.1, P0.2) | the interface, the `id@revision` table, three native MicroMachines with checked-in manifests: answer normalizer, exact equivalence checker, consensus reducer | registration through CX-11 into the CX-34 registry (FI-91); learned candidates (FI-93) |
| Verification engine (ISPEC 4; P0.3) | plan, run, reduce; observations; the payload rule. A registered check run through `crates/axon-forge-fabric` cites the content reference of Compute Fabric's `acf-execution-receipt/1` (FI-97, receipt half) | evidence identity issuance (FI-97) is open. A check run by this crate's own child process has no receipt and stops at class E2. A receipt does not lift a class by itself: E3-E5 also need a hardware-isolated execution. Every run the adapter can make is on `process_scoped/local-interpreter`, which isolates nothing and which Fabric labels `evidence-class:development`, so those observations stop at E2 too; the hardware-isolated profile is not reachable through the adapter |
| Canonical attachment (P0.4) | evidence payload and experiment profile builders around references the caller supplies. `axon-loop forge attach/show` records the built profile and paired results against a registered experiment as a side record (`forge_attachment` ledger event, documents by `cl22:` digest); it carries no authority and is read by no decision (FI-96) | an attachment is not CX-33 evidence and is not an input to evaluation or admission; evidence payloads are stored as given, since their schema carries no experiment reference |
| Loop strategy profile (P0.5) | the profile builder, a closed mapping to `cortex repair`, a two-arm bench harness with durable rows, resume and concurrent jobs, the direct native baseline as a third arm when a `cmd:` program is given, and an optional salvage arm | a run with a frozen model (FI-90) |
| Performance Compiler (ISPEC 8; P0.6, P2.3) | the report with all-task denominators, exact break-even, a Pareto view, three recommendations; variant enumeration without a model | - |
| Guard (ISPEC 5; P1.1) | classification of reproducers the caller supplies, with repeats and deadlines | reproducer generation, SemanticDiff, the independent relevance check (FI-98) |
| Pathway graphs (ISPEC 6; P1.2) | a source document, the compiler to `PathwayGraph`, six rewrites with refusals | registry resolution of capabilities (FI-91) |
| Weight-space (ISPEC 7; P3.1) | core compiler: typed circuit, bounds certificate, native-integer and sparse-tensor lowerings, three-way qualification, one worked example | bindings on a host (FI-94); `fit_binding` exists only as its refusal rule |
| Runtime seam (P1.4, P2.2) | the capability projection contract | the seam in CERE and its runtime vectors (FI-92) |
| Cortex amendments | - | owner acceptance (FI-95) |

## Conformance vectors

29 of the 32 vectors are checked by tests of the crate. 3 (I028-I030) need a runtime and belong to FI-92.

`parity` below is `tests/contracts.rs::fixture_parity_on_the_schema_layer`. It runs every case of
`conformance/fixtures.json` (9 bases, 51 cases, 40 of them rejecting) through the crate's schema layer and asserts
that the vectors exercised are exactly I001-I023.

| vector | test |
|---|---|
| I001 | parity |
| I002 | parity (`learned` is the constant `false` on input and output; the typed implementation has no such field) |
| I003 | parity; `tests/micromachine.rs::unsupported_and_unknown_input_never_yields_a_partial_answer`; `tests/micromachine.rs::mixed_and_undeclared_types_are_answered_by_the_guard_never_by_execute` |
| I004 | parity; `tests/attach.rs::i004_a_missing_or_malformed_evidence_ref_is_refused`; `tests/verify.rs::a_payload_is_built_only_with_a_caller_supplied_canonical_evidence_reference`; `tests/perf_report.rs::the_canonical_references_are_required_i004_i008` |
| I005 | parity; `tests/contracts.rs::a_value_built_in_code_cannot_emit_non_conforming_bytes`; `tests/perf_report.rs::every_reachable_advice_is_one_of_three_on_seeded_rows` |
| I006 | parity; `tests/attach.rs::i006_a_pass_needs_a_successful_execution`; `tests/verify.rs::execution_to_verification_is_total_and_only_success_can_pass`; `tests/verify.rs::a_timeout_error_cancellation_or_exhausted_budget_is_never_a_pass`; `tests/guard.rs::a_timeout_is_never_a_pass`; `tests/bench.rs::generated_outcomes_never_turn_a_non_success_into_a_pass` |
| I007 | parity; `tests/attach.rs::i007_classes_e3_to_e5_need_the_callers_oracle_and_receipt`; `tests/attach.rs::classes_e3_to_e5_need_an_execution_the_caller_states_was_hardware_isolated`; `tests/verify.rs::an_observation_is_capped_at_e2_without_caller_references`; `tests/verify.rs::a_receipt_from_a_non_isolated_execution_does_not_lift_a_class_above_e2`; `tests/contracts.rs::semantic_classified_verdict_needs_a_non_empty_independent_oracle` |
| I008 | parity; `tests/attach.rs::i008_a_missing_or_malformed_experiment_ref_is_refused`; `tests/perf_report.rs::the_canonical_references_are_required_i004_i008` |
| I009 | parity; `tests/attach.rs::i009_baselines_without_the_direct_native_implementation_are_refused`; `tests/perf_report.rs::the_direct_native_baseline_is_named_and_reported_when_not_measured`; `tests/perf_report.rs::a_measured_direct_native_baseline_takes_part_in_the_advice`; `tests/bench.rs::the_direct_program_gets_the_prompt_once_and_the_same_hidden_check`; `tests/smoke.rs::smoke_bench_run_perf_report_validate` |
| I010 | parity; `tests/strategy.rs::i010_the_builder_reproduces_the_package_fixture`; `tests/strategy.rs::i010_a_profile_without_a_strategy_ref_is_refused` |
| I011 | parity; `tests/strategy.rs::i011_every_bound_is_required_and_within_its_minimum`; `tests/strategy.rs::i011_mandatory_obligations_are_kept_and_no_ledger_or_state_is_carried` |
| I012 | parity; `tests/pathway.rs::compile_refuses_a_node_without_a_bound_i012`; `tests/pathway.rs::compile_allows_a_cycle_only_through_a_declared_loop_head_i012`; `tests/pathway.rs::compile_requires_entry_fallback_and_obligations_i012_i013` |
| I013 | parity; `tests/pathway.rs::compile_requires_entry_fallback_and_obligations_i012_i013`; `tests/pathway.rs::every_rewrite_cites_canonical_evidence_i013` |
| I014 | parity; `tests/ws.rs::i014_a_core_is_immutable_and_proved_or_empirically_qualified` |
| I015 | parity; `tests/ws.rs::i015_a_core_always_has_a_native_integer_lowering` |
| I016 | parity (schema layer only: no binding is built, FI-94) |
| I017 | parity; `tests/contracts.rs::binding_conditional_rules` (schema layer only, FI-94) |
| I018 | parity; `tests/contracts.rs::binding_conditional_rules` (schema layer only, FI-94) |
| I019 | parity; `tests/contracts.rs::binding_conditional_rules` (schema layer only, FI-94) |
| I020 | parity; `tests/perf_report.rs::every_lifecycle_cost_category_is_present_i020` |
| I021 | parity; `tests/perf_report.rs::an_unknown_metric_is_null_with_a_reason_and_quantities_are_decimal_strings_i021` |
| I022 | parity; `tests/perf_report.rs::every_arm_reports_the_all_task_denominator_and_both_cancellation_counts_i022`; `tests/perf_report.rs::denominators_equal_the_assigned_tasks_on_seeded_rows`; `tests/smoke.rs::smoke_bench_run_perf_report_validate` |
| I023 | parity; `tests/ws.rs::fit_binding_is_its_refusal_rule_and_nothing_else` (the projection is read, never produced: FI-92) |
| I024 | `tests/verify.rs::every_permutation_of_every_batch_up_to_six_events_gives_one_state`; `tests/verify.rs::a_cancel_before_a_completed_result_still_counts_the_result`; `tests/micromachine.rs::the_consensus_reducer_micromachine_is_the_engine_reducer` |
| I025 | `tests/verify.rs::conflicting_eligible_results_block_fast_acceptance`; `tests/verify.rs::a_conflict_is_resolved_only_by_an_oracle_independent_of_every_candidate` |
| I026 | `tests/guard.rs::i026_classify_matches_the_table_in_every_cell`; `tests/guard.rs::i026_every_cell_is_reached_by_running_reproducers` |
| I027 | `tests/pathway.rs::no_rewrite_touches_an_effect_an_obligation_an_audit_record_or_an_unstable_node_i027`; `tests/pathway.rs::exhaustive_sources_up_to_four_nodes_keep_their_meaning_under_every_rewrite` |
| I028 | needs-human: FI-92 (runtime seam in CERE) |
| I029 | needs-human: FI-92 |
| I030 | needs-human: FI-92. The reducer and the report carry the inputs (a cancel without a confirmed stop is counted apart; an arm reports cancel requests and acknowledgements), but no runtime charges work here |
| I031 | `tests/contracts_package.rs::i031_no_authority_operation_in_functions_or_cli_verbs`; `tests/contracts_package.rs::i031_the_scan_itself_detects_what_it_must` |
| I032 | `tests/contracts_package.rs::i032_no_v0_4_schema_reuses_a_v0_3_name_or_id` |

`tests/contracts_package.rs::sha256sums_matches_the_package` fails when a file of this package changes without
`SHA256SUMS.txt`.

## Deviations from the package

Each is a difference between the implementation and a text of this package. None changes a schema.

1. **Evidence is never minted.** `forge.intel.verify.run` returns observations, a crate-local record, not
   `IntelligenceEvidencePayload[]`. A payload is built from an observation only under an `axon_evidence_ref` the
   caller supplies. Classes E3-E5 also need the caller's `oracle_ref` and `external_execution_ref` and an execution
   stated to be hardware-isolated; without them the class is reported as E2 and the observation's `limits` name
   what was missing. The isolation statement is a field of the crate's observation
   (`execution_hardware_isolated`, default not isolated). The payload schema has no property for it, so it is not
   written into a payload, and the payload's own check (`forge-intel validate`) still accepts an E3-E5 document
   that names an oracle and a receipt: the isolation rule binds the builder and the engine, not a document written
   by hand.
2. **Overflow policy.** The weight-space core compiler builds `overflow_policy: reject` only. `saturate` and
   `wrap_declared` are refused.
3. **Unbuilt wire types and lowerings.** Wire types `one_hot_symbol`, `register` and `tensor`, and lowerings
   `fused_kernel` and `layerwise_residual`, are in the schema and are refused by the compiler.
4. **`compile_core`.** It takes a circuit source and a native reference and returns a core body and a qualification
   observation. The `WeightSpaceCore` document is a second step that needs the caller's evidence references. From
   JSON the reference is named, and one exists: `bracket_depth`.
5. **`fit_binding` is its refusal rule only.** It takes the `RuntimeSeamCapabilities` document, not three
   references, and never returns a binding: a needed operation that is `unsupported` or `unknown` is a refusal, and
   everything else is "host required".
6. **`perf.report` input.** It takes a `MeasurementSet` (rows, assigned tasks, the two arm names, three references,
   baselines, lifecycle costs, and the run record's own `limitations`), not bare measurements: rows carry none of
   the references or costs the payload requires. A missing, repeated or unassigned row is refused, and so is a
   negative quantity in a row or in a lifecycle cost, and a run record that lists `missing` pairs or says it is
   `incomplete:`.
7. **Recommendation rule order.** The cost is not claimed when `device_ms_total` of any arm, or the `discovery` or
   `maintenance` lifecycle cost the break-even reads, is unknown (owner decision 2026-11-29): the report writes
   `cost_not_claimed: <reason>`, `break_even_requests` is `null` with its `break_even:` line, and every comparison
   reads verified successes and latency only; an unknown cost is no reason to hold. `HOLD` on a limitation that
   marks stub data, on any other unknown required metric or lifecycle cost, or on a named baseline with no arm in
   the rows (`baseline_not_measured: <name>`); else `STOP` on fewer verified successes or when the incumbent
   dominates (on verified successes, cost and latency; on verified successes and latency without a cost claim);
   else `SUBMIT` when the candidate shows a measured benefit over every measured baseline at matched correctness (it
   verifies every task the baseline verifies, accepts no more wrong results, and is better on at least one of
   verified successes, cost and latency, or of verified successes and latency without a cost claim; otherwise
   `baseline_not_beaten: <name>: <why>`) and either a break-even exists or, without a cost claim, correctness is
   matched against the incumbent and the candidate has strictly more verified successes; else `HOLD`. Without a
   cost, a latency gain alone over the incumbent never submits: a strategy can buy latency with device work the
   report cannot see. A literal reading of "hold when correctness is not matched" first would make that `STOP`
   unreachable. A limitation marks stub data when its text, after leading white space and in any letter case,
   starts with `mock` (`mock_generator: <name>`, `mock_executor: <detail>`); the package names only
   `mock_generator`. The latency is not claimed either when a row or the run record carries
   `latency_not_claimed: <reason>` (`bench run --jobs N` with N above 1: overlapping runs' wall times measure
   their neighbours): unknown wall-time metrics then hold nothing, and the comparisons read verified successes
   and the cost (the break-even decides as before), or verified successes alone when the cost is not claimed
   either.
8. **`perf.variants` input.** No registry exists, so the contract is the manifest itself and the incumbent is an
   implementation id or a compiled pathway, not references to resolve. `partial_evaluation` is never proposed.
9. **Crate-local documents.** The package has no schema for them: the MicroMachine resource model
   (`axon-forge-intel.resource-model/1`), the pathway source (`axon.forge-intel.pathway-source/1`), the bounds
   certificate (`forge.intel.ws-bounds-certificate/1`), the rewrite request, the candidate reference forms and the
   measurement row.
10. **Pathway rewrites.** `pathway.rewrite` takes a compiled pathway and one targeted site, not a graph reference.
    Constant folding evaluates six built-in pure operations and refuses any other capability.
11. **Contract layers.** The strict parser refuses a number written `6.0` where JSON Schema reads an integer. It
    also refuses an integer above 2^53-1 (9007199254740991), the safe-integer rule of `axon-canonical`, in every
    document: the package schemas declare `"type": "integer"` with a `minimum` and no `maximum`
    (`bounds.max_retries`, `max_iterations`, `max_register_bytes`, `timed_out` and the other counts), so JSON Schema
    accepts such a value and this implementation does not
    (`tests/contracts.rs::an_integer_past_2_53_minus_1_is_refused_though_the_schema_accepts_it`). The semantic layer
    refuses the placeholder references (`fixture:*`) that four fixture bases carry; parity with the fixtures is
    asserted on the schema layer.
12. **Bench rows.** A row does not embed the `cortex-repair/1` document: `claim.report` names the copy kept in the
    output directory by relative path and SHA-256, so a run record stays under the 1 MiB canonical cap however
    many tasks it covers. The kept copy is the document as printed, floats included. A run keeps its rows in
    `<out>/rows.jsonl` as it goes (a header line `forge-intel-bench-rows/1`, then one canonical line per finished
    row, synced to disk), so a run that dies keeps them: `forge-intel bench assemble --out <dir>` prints its record
    with the unfinished pairs under `missing` and `incomplete: N of M rows missing`, which a report refuses, and
    `bench run --resume` runs only those pairs and refuses a run whose header differs. `--jobs N` runs N
    (task, arm) units at once; rows stay in run order. `--salvage-arm` adds the arm `salvage` (the supplied profile
    and generator, `AXON_CORTEX_AI_SALVAGE=1` for its `cortex` children only); a report compares it as a second
    candidate through the comparison document's `candidate_arm`. A row keeps the `model_usage` block an `ai:`
    generator's `cortex-repair/1` document carries (calls, calls cut at the reply cap, salvage follow-ups, token and
    time totals, `null` when unknown), and takes `tokens_generated` and `device_ms` from its totals; a report adds
    descriptive arm metrics no comparison reads (throughput per minute, unknown when the latency is not claimed, and
    the truncation and salvage counts and rates). `--stop-before <unix-seconds>` starts no unit projected to end past
    that time and exits 4 with an incomplete, resumable record. These are harness records, not package documents.
13. **Process containment is a process group plus child-subreaper re-parenting, not isolation.** Guard reproducers
    and bench children run as plain child processes in their own process group. On Linux the process that runs
    them becomes a child subreaper (`PR_SET_CHILD_SUBREAPER`) at its first run and starts every child as one too
    (`axon-jobctl`): a descendant whose parent exits stays with the child while the child lives, and is
    re-parented to the runner's process once the child has ended. However a run ends (deadline, cancellation, or
    the child exiting by itself) the runner kills the group, reaps the child, then kills and reaps what was
    re-parented to it, and again what those had started, until a reading of `/proc` finds none. A descendant that
    left the group with `setsid` and one that double-forked are killed this way, and the end of one run does not
    kill the descendants of another run still live in the same process (`tests/proc.rs`). Any it could not confirm
    ended are listed in the run record and named in the guard report's `limits` or the bench row's `limitations`.
    Not contained: a process the user may not signal, and whatever is below it; a descendant that moved itself
    into the process group of the runner's own process (it is taken for a child that process started itself);
    work handed to a process that is not a descendant (a service already running); and, where the process cannot
    become a subreaper or there is no `/proc` (not Linux, or `prctl` refused), everything outside the group. One
    wrong attribution remains: a child that gives up being a subreaper, or clones a child as its own parent's
    (`CLONE_PARENT`), hands processes to the runner's process while its run still lives, and the end of another
    run on another thread kills them early. An empty survivor list is therefore not a containment proof.
    Containment that holds is a hardware-isolated Fabric backend behind the CX-13 seam (FI-97). The
    `axon-forge-fabric` adapter runs registered checks only on the process-scoped backend, so it adds a receipt
    and no containment.
14. **Paired results are attached, not submitted as CX-33 evidence (FI-96).** `axon-loop forge attach` records them
    as a side record of a registered experiment. An `axon-loop` binary built before FI-96 refuses every store verb
    (exit 2, `unknown variant`) on a store that holds a `forge_attachment` entry, because the ledger's `Event` is a
    closed enum; a store with no attachment reads as before.
15. **The direct native baseline is a generator call, not native code.** The package's mandatory baseline (I009,
    `profiles/intelligence/SPEC.md` section 8) is "the direct native implementation" of a deterministic function.
    A repair task has no native implementation to compare with; the closest measurable arm is the generator
    called directly, once per task, with no `cortex` and no strategy. `bench run --direct-generator cmd:PATH` runs
    it: the program reads the task file with the hidden check cut out and prints the whole corrected file; the
    harness appends the hidden check and runs the same check as the other arms. Only `cmd:` is accepted: the crate
    has no model client, so that the program reaches the model the `cortex` arms use is the operator's statement,
    recorded in each row's `limitations`. `crates/axon-forge-intel/tools/direct_openai.py` is such a program for
    an OpenAI-compatible endpoint: one chat-completions call to `$AXON_AI_BASE_URL/v1/chat/completions` with
    `$AXON_AI_API_KEY`, model `$FORGE_DIRECT_MODEL` and the cap `$AXON_CORTEX_AI_MAX_TOKENS` (default 1024), the
    reply unwrapped from one code fence as `cortex` unwraps its own; a failed call, an empty reply or
    `finish_reason` `length` exits non-zero with nothing printed. Without the flag the arm is absent and a report
    is `HOLD` with `baseline_not_measured: direct_native`.
