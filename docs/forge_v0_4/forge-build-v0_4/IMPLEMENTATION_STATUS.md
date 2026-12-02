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
| Nine `forge.intel.*` schemas | typed contracts with a schema layer equal to the package schemas on the fixtures, a semantic layer, canonical bytes, `cl22` document references, and `FORGE-WSB/v1` binding identity | - |
| ForgePrimitive contract (ISPEC 3; P0.1, P0.2) | the interface, the `id@revision` table (plus extensible `Table::with_machine`), nine native Forge Primitives with checked-in manifests & content-addressed schemas (54 pinned manifest files): answer normalizer, exact equivalence checker, consensus reducer, exact rational/decimal calculator (`forge.intel.exact_calculator@1`), speedup-ranked differential comparator (`forge.intel.differential_comparator@1`), static invariant checker (`forge.intel.static_invariant_checker@1`), property/fuzz generator (`forge.intel.property_fuzz_generator@1`), constraint/SAT/interval/CIDR/linear-int solver (`forge.intel.constraint_solver@1`), and equivalence-gated statistical benchmark oracle (`forge.intel.perf_bench_oracle@1`) | live authority admission into CX-34 (FI-91); learned candidates (FI-93) |
| Verification engine (ISPEC 4; P0.3) | plan, run, reduce (including per-run `CancelRun` and method-provenance oracle independence); Cortex Wave v2 multi-wave verification orchestrator (`orchestrate.rs`) with waves 0–5, per-wave reasoning-budget governor, shared-prefix KV reuse, C4-pinned EditSwap specialist routing, early mid-stream sibling cancellation, compact failure graveyard with adversarial counterexamples, and termination guards; observations; payload rule; `crates/axon-forge-fabric` (`FabricRunner::run_recorded` + `run_operator_suite` + `FabricSuiteCheckRunner` targeting `linux-microvm-protected` PSV-6 operator suites over published `WorkspaceVersion`s for E3/E4 receipts); E2 -> E3/E4 host qualification & graduation runner (`tools/forge_inkling_eval/qualify_e3_e4.py`) | CX-32 evidence identity minting (FI-97) stays with Axon; host-level Firecracker guest image (`dist/guest-linux/`) & signed `b263-evidence` required to execute `linux-microvm-protected` on live runs |
| Canonical attachment & CX-33 intake (P0.4) | evidence payload and experiment profile builders around references the caller supplies. `axon-loop forge attach/show` records profiles and paired results as a durable side record (`forge_attachment`), and `axon-loop forge evaluate` runs CX-33 paired evaluation intake under `PreregisteredBars` (holding research-tier/E2/limited runs at `HOLD`, rejecting regressions/wrong-accepts/`FAIL`, and producing a content-addressed `SUBMIT_READY` intake record for protected E3+ wins) | CX-11 admission authority remains with the operator admitter |
| Loop strategy profile & RSI closed loop (P0.5) | the profile builder, closed mapping to `cortex repair`, two-arm bench harness with durable rows, resume, concurrent jobs, per-call `model_usage` (`axon-ai`/`cortex` `9910bcc4`, `28215b46`), direct native baseline (`cmd:`), salvage arm, Cortex Wave v2 multi-wave orchestrator (`orchestrate.rs`), RSI failure-miner (`forge-intel rsi mine`), bounded EVO strategy auto-tuner (`forge-intel rsi tune` preserving mandatory obligations + Pareto selection), live CERE SSE `BranchExecutor` multi-bucket Inkling harness (`tools/forge_inkling_eval/{tasks.json,run_eval.py,incumbent_strategy.json}` across `dev`, `heldout`, and `stress` splits), and equivalence-gated evolutionary code-performance optimizer (`tools/forge_inkling_eval/{perf_tasks.json,run_perf_opt.py}`); live FI-90 smoke + phase 2b run D2 passed (`PATH-OK`) | full held-out live GPU run H' |
| Performance Compiler (ISPEC 8; P0.6, P2.3) | the report with all-task denominators (`accepted + abstained == tasks_total`), full lifecycle break-even (`discovery + compilation + evaluation + maintenance`), Pareto view (including `wrong_accepted` and `wall_ms_p95`), three recommendations; variant enumeration without a model | - |
| Guard (ISPEC 5; P1.1) | classification of caller-supplied reproducers with repeats and deadlines (`guard::check`), plus pluggable `guard::check_pipeline` (`ReproducerSynthesizer`, `RelevanceVerifier`, `SemanticDiffSummary` v0.3 hook), and MiCode bridge (`micode-verify::forge_guard`) with RAII git worktree isolation driving `forge-intel guard check` | live LLM reproducer synthesis & Forge Semantic v0.3 producer (FI-98) |
| Pathway graphs & CX-34 projection (ISPEC 6; P1.2) | source document, compiler to `PathwayGraph`, six rewrites with refusals (including full `on_cycle` memoization refusal), typed runtime executor (`pathway::exec::execute_pathway`) with IPO-08 verified memoization, cancellation points, fallback dispatch & CX-26 composition states, and read-only CX-34 `CapabilityProjection` (`registry.rs`) with dependency closure verification | live CX-34 authority registry mutation (FI-91) |
| Weight-space (ISPEC 7; P3.1) | core compiler: typed circuit, bounds certificate (plus `HostPrecision` BF16/FP16 bounds & rounding simulation), native-integer and sparse-tensor lowerings, three-way qualification, one worked example, `FORGE-WSB/v1` binding identity | bindings on a host (FI-94); `fit_binding` exists only as its refusal rule |
| Runtime seam (P1.4, P2.2) | capability projection contract; in `ai-cere`: C1 (`seam_operations`), C2 (`cancel_ack` + usage up to confirmed stop), C3a (`usage.cere.queue_ms`), C3b server-side per-choice `n > 1` `usage.cere.choices`, C4 dynamic LoRA & EditSwap `expected_sha256` pin check before executor load/switch + `usage.cere.edit_stack_digest` provenance, C5 (LoRA prefix cache isolation), C6 optional `X-Axon-*` `ScopeBinding` trace headers (C9 zero-cost when absent), C11 (`wl_forge.py` canonical projector), and offline WeightLab -> EditSwap PEFT LoRA trainer (`scripts/research/forge_editswap_train.py`) | executor-level GPU `device_ms` accounting (separate CUDA relock train), C7/C8/C12 (FI-92) |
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
| I003 | parity; `tests/primitive.rs::unsupported_and_unknown_input_never_yields_a_partial_answer`; `tests/primitive.rs::mixed_and_undeclared_types_are_answered_by_the_guard_never_by_execute` |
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
| I024 | `tests/verify.rs::every_permutation_of_every_batch_up_to_six_events_gives_one_state`; `tests/verify.rs::a_cancel_before_a_completed_result_still_counts_the_result`; `tests/primitive.rs::the_consensus_reducer_primitive_is_the_engine_reducer` |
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
9. **Crate-local documents.** The package has no schema for them: the ForgePrimitive resource model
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
16. **Forge Primitives v2 (all 5 pillars).** The deterministic capability layer uses the **Forge Primitives**
    contracts and CLI (`forge-intel primitive ...`, `forge.intel.primitive/1`, `forge-primitive-manifest.schema.json`),
    and v2 adds five zero-authority extensions in `axon-forge-intel` plus live CX-34 admission in `axon-loop`:
    - **Dynamic sandboxed WASM / MicroVM plugins & live CX-34 registry:** `src/primitive/wasm.rs` provides a
      zero-dependency deterministic WebAssembly MVP sandbox (`WasmPluginPrimitive`, exact instruction fuel and
      linear-memory bounds, content-addressed `artifact_digest` verification) and `MicroVmPluginSpec` for
      `linux-microvm-protected` checks. Admission authority remains solely in `axon-loop` (`src/primitives.rs`,
      `axon-loop primitive admit | list | show`), gated on CX-11 / `SUBMIT_READY` + `I002`.
    - **Neural -> Primitive auto-compilation:** `src/primitive/compile.rs` (`synthesize_wasm_primitive`,
      `forge-intel primitive compile <spec> <out-dir>`) compiles pure deterministic integer/conditional expressions
      into `.wasm` + `ForgePrimitiveManifest`, fuzz-verified via `PropertyFuzzGenerator`.
    - **Automatic mid-thought interception:** `src/primitive/router.rs` (`PrimitiveRouter`,
      `forge-intel primitive intercept`) automatically detects exact-math, CNF/SAT, and dynamic WASM plugin
      subproblems directly from prompts using `supports(input)` guards, falling back cleanly to neural waves when
      `Unsupported`.
    - **Proof-carrying witnesses:** `src/primitive/witness.rs` (`ProofWitness`, `verify_witness`) emits and
      independently verifies compact certificates for SAT models, exact rationals, perf IQR speedups, fuzz seeds,
      and WASM executions.
    - **Zero-copy pathways, persistent IPO-08 cache, and Weight-Space lowering:** `src/pathway/exec.rs` adds
      `TypedArena` + `execute_pathway_arena` and durable `MemoCache::save_jsonl`/`load_jsonl`;
      `src/pathway/ws_lower.rs` (`lower_pathway_to_weight_space`) lowers hot pure affine pathways directly into
      three-way qualified `WeightSpaceCore` circuits (`tests/primitives_v2.rs`).
17. **Cortex Loop v2 (Autonomous Multi-Generation Compounding RSI).** Coordinates all five recursive-loop pillars
    across `axon-forge-intel` (zero-authority under `I031`), `axon-loop` (durable ledger authority), and
    `tools/forge_inkling_eval/run_cortex_loop.py`:
    - **Multi-Surface 4-Lever Generation Planner (`src/cortex_loop.rs`, `forge-intel loop plan`):** co-evolves
      Strategy profiles, System 2 -> System 1 WASM Forge Primitive synthesis specs, permanent Guard reproducers,
      and offline-only EditSwap training pairs while honoring negative hypothesis memory (`rejected_mutations`).
    - **Adversarial Frontier Curriculum (`forge-intel loop frontier`):** deterministically synthesizes harder
      exact-math, CNF SAT, and scoring-kernel tasks when a split saturates, refusing any collision with
      `frozen_heldout_digests`.
    - **Multi-Objective Pareto Selection & Stacking (`forge-intel loop pareto`):** enforces the hard
      `wrong_accepted == 0` invariant, extracts the non-dominated frontier over `(pass_rate_bps, p50_speedup_x100,
      tokens_per_solve, wall_ms)`, and identifies orthogonal multi-lever stacks and prunable candidates.
    - **Budget-Aware Stopping & Canary Health Governor (`forge-intel loop governor`):** handles budget caps,
      diminishing-returns plateaus, target stabilization, and top-priority `rollback_required` verdicts on
      post-deployment canary regression or latency spikes.
    - **Durable Ratchet Ledger, Pareto Archive & Atomic CAS Rollback (`axon-loop/src/cortex_loop.rs`,
      `axon-loop cortex-loop record | archive | rollback`):** journals `Event::CortexLoopGeneration` and
      `Event::CortexLoopRollback` with content-addressed receipts in `cortex-loop-receipts/`, enforces epoch
      fencing, hard `WrongAcc == 0`, monotonic accuracy ratchet, permanent negative hypothesis memory, and
      compounding Ratchet Curve telemetry across `G_0 -> G_k`.
18. **System v3 (Forge Primitives v3 + Cortex Wave v3 + Cortex Loop v3 + External RSI Accelerators).**
    - **Forge Primitives v3 (`src/primitive/compile_v3.rs`, `src/primitive/wasm.rs`, `src/primitive/witness.rs`,
      `src/pathway/ws_lower.rs`, `tests/primitives_v3.rs`):** structured imperative subset (`let`, `if/else`,
      `while`, linear-memory `mem[i]` arrays) compiled to `.wasm` MVP (`forge-intel primitive compile-v3`),
      zero-spec trace-to-primitive mining (`forge-intel primitive mine`), Stage-1 inline JSON & `<<EXACT:...>>`
      mid-thought interception, exhaustive universal domain equivalence proofs
      (`universal_domain_equivalence_certificate`), and piecewise-linear ReLU/Abs/Clamp `WeightSpaceCore`
      lowering + batched `eval_weight_space_batch`.
    - **Cortex Wave v3 (`tools/forge_inkling_eval/cortex_wave_v3.py`):** mid-thought KV-fork tree search,
      Pause->Execute->Resume mid-stream witness injection, deterministic PRM early-abort pruning, Cross-Branch
      AST Patch Fusion, and unified `Primitives -> Inkling -> StrongerExecutor` teacher-rescue cascade.
    - **Cortex Loop v3 (`src/cortex_loop_v3.rs`, `axon-loop/src/cortex_loop.rs`, `forge-intel loop consolidate |
      red-blue | islands | prune`, `axon-loop cortex-loop consolidate | prune`):** offline WeightLab EditSwap
      consolidation with held-out anti-leakage + C4 `sha256:` ledger graduation (`WrongAcc == 0`), Red-Team /
      Blue-Team adversarial co-evolution, Multi-Island MAP-Elites + marginal-return FLOP allocation, and
      counterfactual leave-one-out pruning.
    - **External RSI Velocity Accelerators (`tools/forge_inkling_eval/rsi_accelerators.py`,
      `run_cortex_loop_v3.py`):** persistent content-digest `WarmCheckDaemon` (Python + MiCode Code Mode
      TypeScript static/async verifier), `CowSnapshotSandbox` (`cp --reflink=auto`), low-noise `taskset`
      pinned-core perf bench harness, and durable `AsyncDistillationQueue`.
19. **System v4 & Live Cross-Repo Bridges (`axon` + `ai-cere` + `micode`).**
    - **Forge Primitives v4 (`src/primitive/v4.rs`, `tests/primitives_v4.rs`):** typed Python-subset -> Axon-IR
      -> dual `.wasm` + fuel-metered C99 AOT native (`cc -O3`) meta-compiler (`forge-intel primitive compile-py`),
      unbounded symbolic multivariate polynomial equivalence prover (`forge-intel primitive prove-symbolic`,
      `symbolic_algebraic_equivalence_certificate` over `Z^d`), and composable `SkillGraph` chaining dynamic
      WASM primitives with end-to-end verified witnesses.
    - **Live Cross-Repo Bridges:**
      - `micode/crates/micode-verify/src/code_mode_bridge.rs`: pre-execution TS/Python Code Mode static/async
        verifier, digest cache, and anti-leakage `CodeModeTrajectorySink` feeding Axon's distillation queue.
      - `ai-cere/crates/cere-runtime/src/kv_tree.rs` & `server.rs`: engine-level `/v1/cere/kv/branches`,
        `/{id}/inject`, and `/{id}/prm` routes for mid-thought KV-tree witness injection and PRM pruning.
      - `axon/crates/axon-forge-fabric/src/snapshot.rs`: digest-verified `FirecrackerSnapshotPool` preparing
        `linux-microvm-protected` `/snapshot/load` + OverlayFS CoW restore plans.
    - **Cortex Wave v4 & Cortex Loop v4 (`cortex_wave_v4.py`, `cortex_loop_v4.py`, `oracle_synthesizer.py`,
      `self_hosting_tasks.json`, `run_system_v4.py`):** online-trained `LearnedPrmModel` + UCT MCTS search,
      adaptive test-time compute allocator, multi-file interface-contract DAG waves, autonomous metamorphic +
      fuzz + differential oracle synthesizer, 1ms `ExecutionWorldModel` patch surrogate, MDL compression-driven
      abstraction discovery, isolated `git worktree` self-hosting runner, and real WeightLab safetensors closure
      (`ai-cere/scripts/research/forge_editswap_train.py` -> `axon-loop cortex-loop consolidate`).
20. **Live Wiring Closure & System v5 (`axon` + `ai-cere` + `micode`).**
    - **Live Wiring Closure:**
      - `micode/crates/micode/src/assembly.rs` (`run_code_mode_gate_and_record`): composition-root hook wiring
        MiCode Code Mode execution directly into `micode_verify::code_mode_bridge` pre-execution verification
        and `CodeModeTrajectorySink` distillation capture.
      - `axon/crates/axon-vm/src/firecracker.rs` (`create_snapshot_via_socket`, `restore_snapshot_via_socket`):
        real HTTP-over-UNIX-socket Firecracker snapshot control (`PATCH /vm`, `PUT /snapshot/create`,
        `PUT /snapshot/load`) verified against a local `UnixListener` test harness.
      - Persistent JSON weights (`.save`/`.load`) for `LearnedPrmModel` (`cortex_wave_v4.py`),
        `ExecutionWorldModel` (`cortex_loop_v4.py`), and `LearnedSearchController` (`cortex_wave_v5.py`), plus
        PyTorch+CUDA venv auto-discovery (`discover_torch_python`, `mode="auto"`) in `run_real_weightlab_closure`.
    - **Forge Primitives v5 (`src/primitive/v5.rs`, `tests/primitives_v5.rs`, `forge-intel primitive superopt |
      simd-cuda | bundle-verify`):** Whole-Graph Superoptimizer (algebraic fusion + dead-node elimination +
      unbounded symbolic equivalence proof + `.wasm` synthesis), SIMD (`cc -O3 -ftree-vectorize`) + CUDA `.cu`
      hardware-native batched kernel synthesis, `CalibratedSurrogate` with exact fallback, and zero-trust
      content-addressed `FederatedSkillBundle` verification.
    - **Cortex Wave v5 (`tools/forge_inkling_eval/cortex_wave_v5.py`):** `ConstrainedMaskEngine` (AST/grammar +
      symbol + Guard decode masking), `run_speculative_subtree_decode`, `run_latent_plan_refinement`,
      `collect_perf_telemetry_dossier` (`cProfile` + `tracemalloc` hotspot dossier), and persistent
      `LearnedSearchController`.
    - **Cortex Loop v5 (`src/cortex_loop_v5.rs`, `forge-intel loop memory-tier | check-spec | milestones |
      arch-evolve`, `axon-loop cortex-loop import-bundle`, `tools/forge_inkling_eval/run_system_v5.py`):**
      automatic 4-tier memory router (`ipo08_cache` / `compiled_forge_primitive` / `retrieval_repo_graph` /
      `parametric_editswap_weights`), SAT-backed formal spec consistency & anti-gaming checker, multi-day
      hierarchical milestone DAG planner, proxy scaling-law architecture evolution, and zero-trust federated
      multi-node skill bundle import (`Event::CortexLoopFederatedImport`) into `axon-loop`'s hash-chained ledger.
