#!/usr/bin/env python3
"""Apply all upgrade edits to micode_first_runner.py atomically."""

import re

SRC = 'tools/forge_inkling_eval/micode_first_runner.py'

with open(SRC, 'r') as f:
    content = f.read()

original_len = len(content)
edits_applied = 0

def edit(old, new, desc=""):
    global content, edits_applied
    n = content.count(old)
    if n != 1:
        print(f"FAIL [{desc}]: pattern found {n} times (expected 1)")
        print(f"  Pattern starts: {repr(old[:80])}")
        return False
    content = content.replace(old, new)
    edits_applied += 1
    print(f"OK   [{desc}]")
    return True

# ---- EDIT 1: Already done (concurrent.futures import) ----
# Verify it's there
assert 'from concurrent.futures import ThreadPoolExecutor, as_completed' in content, \
    "Edit 1 not applied yet"
print("OK   [concurrent.futures import already applied]")

# ---- EDIT 2: Add _extract_exact_traceback_repair_prompt ----
INSERT_BEFORE = 'def _cereworld_rank_candidate_diffs('

NEW_FN = r'''def _extract_exact_traceback_repair_prompt(
    prompt: str,
    attempt: int,
    verify_cmd: str,
    verify_out: str,
) -> str:
    """Extract exact failing File/line/Exception/AssertionError from verify output
    and build a targeted repair prompt for retry after Top-2 sandbox execution fails.

    Parses common Python traceback formats (File "...", line N, ...) and pytest
    assertion summaries to produce a compact, actionable repair directive.
    """
    import re as _re

    lines = verify_out.splitlines()

    # --- Extract file:line references from tracebacks ---
    file_line_pairs: list[tuple[str, str]] = []
    for line in lines:
        m = _re.search(r'File\s+["\']([^"\']+)["\'],\s*line\s+(\d+)', line)
        if m:
            file_line_pairs.append((m.group(1), m.group(2)))

    # --- Extract exception type and message ---
    exception_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if (_re.match(r'^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Warning|AssertionError)', stripped)
                or 'AssertionError' in stripped
                or stripped.startswith('E ')):
            exception_lines.append(stripped)

    # --- Extract pytest-style failure summary lines ---
    pytest_fails: list[str] = []
    in_failed_section = False
    for line in lines:
        if 'FAILED' in line or 'ERRORS' in line or 'FAILURES' in line:
            in_failed_section = True
        if in_failed_section and line.startswith(('FAILED', 'ERROR')):
            pytest_fails.append(line.strip())
        if in_failed_section and (line.startswith('===') or not line.strip()):
            in_failed_section = False

    # --- Build the repair prompt ---
    parts: list[str] = []
    parts.append(
        f"[TRACEBACK AUTO-REPAIR attempt={attempt}] "
        f"The previous diff failed verification."
    )

    if file_line_pairs:
        parts.append("Exact failure locations:")
        for fpath, lineno in file_line_pairs[:8]:
            parts.append(f"  {fpath}:{lineno}")

    if exception_lines:
        parts.append("Exceptions raised:")
        for el in exception_lines[:5]:
            parts.append(f"  {el}")

    if pytest_fails:
        parts.append("Pytest failure summary:")
        for pf in pytest_fails[:5]:
            parts.append(f"  {pf}")

    # Include a trimmed verify output snippet for context
    tail = verify_out[-800:] if len(verify_out) > 800 else verify_out
    parts.append("Verification output (tail):")
    parts.append(tail)

    parts.append(
        "INSTRUCTION: Produce a corrected diff that fixes the above failures. "
        "Focus on the exact file:line locations listed above. "
        "Do NOT introduce new files unless absolutely required. "
        "Preserve all passing behaviour."
    )

    return "\n".join(parts)


'''

edit(INSERT_BEFORE, NEW_FN + INSERT_BEFORE, "add _extract_exact_traceback_repair_prompt")

# ---- EDIT 3: Update _cereworld_rank_candidate_diffs docstring ----
edit(
    'Returns dicts {index, diff, prescreen} sorted descending by (fast_rejected ascending, pass_prob).',
    'Returns dicts {index, diff, prescreen, record_prescreen_ms} sorted descending by (fast_rejected ascending, pass_prob, record_prescreen_ms ascending).',
    "update ranking docstring",
)

# ---- EDIT 4: Add timing to _cereworld_rank_candidate_diffs ----
edit(
    """    scored = []
    for i, cand in enumerate(candidates):
        ps = _cereworld_prescreen_diff(cand, repo, target_files, task_class, prompt,
                                        merkle_cone_filter=merkle_cone_filter)
        scored.append({'index': i, 'diff': cand, 'prescreen': ps})""",
    """    scored = []
    for i, cand in enumerate(candidates):
        _t_ps = time.monotonic()
        ps = _cereworld_prescreen_diff(cand, repo, target_files, task_class, prompt,
                                        merkle_cone_filter=merkle_cone_filter)
        _ps_ms = round((time.monotonic() - _t_ps) * 1000.0, 2)
        scored.append({'index': i, 'diff': cand, 'prescreen': ps, 'record_prescreen_ms': _ps_ms})""",
    "add record_prescreen_ms timing",
)

# ---- EDIT 5: Update sort key ----
edit(
    "    scored.sort(key=lambda x: (not x['prescreen']['fast_rejected'], x['prescreen']['pass_prob'], -x['index']), reverse=True)",
    "    scored.sort(key=lambda x: (not x['prescreen']['fast_rejected'], x['prescreen']['pass_prob'], x['record_prescreen_ms'], -x['index']), reverse=True)",
    "update sort key with record_prescreen_ms",
)

# ---- EDIT 6: Add new kwargs to run_micode_first ----
edit(
    '''    cereworld_graft_url: str | None = None,
) -> dict[str, Any]:
    """Run `micode` first''',
    '''    cereworld_graft_url: str | None = None,
    k_candidates: int = 1,
    top_m_sandbox: int = 2,
    max_traceback_repairs: int = 2,
    enable_parallel_search: bool = False,
    candidate_gen_fn: Any = None,
    repair_prompt_fn: Any = None,
) -> dict[str, Any]:
    """Run `micode` first''',
    "add K-parallel search kwargs to signature",
)

# ---- EDIT 7: Insert K-Parallel Search block before retry loop ----
edit(
    '''    # Compute active graft URL: explicit kwarg takes precedence over the env var.
    active_graft_url = cereworld_graft_url or os.environ.get('CEREWORLD_GRAFT_URL') or None

    for retry in range(max_attempts):
        diff = invoke_micode(prompt, repo, target_files, attempt=retry,
                             auto_failfast=not no_auto_failfast)''',
    '''    # Compute active graft URL: explicit kwarg takes precedence over the env var.
    active_graft_url = cereworld_graft_url or os.environ.get('CEREWORLD_GRAFT_URL') or None

    # ---------------------------------------------------------------------------
    # K-Parallel Test-Time Search (CereWorld Graft & PRM Ranking)
    # ---------------------------------------------------------------------------
    k_candidates = max(1, min(int(k_candidates), 8))
    top_m_sandbox = max(1, min(int(top_m_sandbox), k_candidates))
    _parallel_search_enabled = enable_parallel_search or k_candidates > 1
    _candidates_summary: list[dict[str, Any]] = []
    _rank_ms = 0.0
    _traceback_repairs_performed = 0

    if _parallel_search_enabled:
        # Phase 1: generate k_candidates candidates
        if candidate_gen_fn is not None:
            try:
                gen_result = candidate_gen_fn(
                    prompt=prompt, repo=repo, target_files=target_files,
                    task_class=task_class, k_candidates=k_candidates,
                )
                if isinstance(gen_result, list) and len(gen_result) > 0:
                    k_raw = [str(c) for c in gen_result if str(c).strip()]
                else:
                    k_raw = []
            except Exception:
                k_raw = []
        else:
            # Default strategy prompts: one per candidate with slight variations
            k_raw = []
            strategy_suffixes = [
                "",
                " Focus on minimal, surgical changes.",
                " Consider the simplest possible fix first.",
                " Prefer changes that preserve existing interfaces.",
                " Think about edge cases and boundary conditions.",
                " Optimize for clarity and maintainability.",
                " Consider the root cause rather than symptoms.",
                " Apply the smallest change that addresses the failure.",
            ]
            with ThreadPoolExecutor(max_workers=min(k_candidates, 8)) as pool:
                futures = {}
                for ki in range(k_candidates):
                    suffix = strategy_suffixes[ki % len(strategy_suffixes)]
                    _prompt_variant = prompt + suffix if suffix else prompt
                    fut = pool.submit(
                        invoke_micode, _prompt_variant, repo, target_files, attempt=0,
                        auto_failfast=True,
                    )
                    futures[fut] = ki
                for fut in as_completed(futures):
                    ki = futures[fut]
                    try:
                        _diff_text = fut.result()
                        if _diff_text and _diff_text.strip():
                            k_raw.append(_diff_text)
                    except Exception:
                        pass

        if not k_raw:
            # Fallback: use the normal single-invocation path
            _parallel_search_enabled = False
            k_candidates = 1
        else:
            # Phase 2: rank all K with CereWorld PRM ranking
            _t_rank = time.monotonic()
            ranked = _cereworld_rank_candidate_diffs(
                k_raw, repo, target_files, task_class, prompt,
                merkle_cone_filter=merkle_cone_filter,
            )
            _rank_ms = round((time.monotonic() - _t_rank) * 1000.0, 2)

            # Phase 3: try top_m_sandbox candidates with verify commands
            _executed_count = 0
            _winning_diff = ''
            _winning_rank = -1
            for _ri, _entry in enumerate(ranked):
                if _executed_count >= top_m_sandbox:
                    break
                _cand_diff = _entry['diff']
                _cand_ps = _entry['prescreen']
                if _cand_ps.get('fast_rejected'):
                    _candidates_summary.append({
                        'rank': _ri,
                        'index': _entry['index'],
                        'pass_prob': _cand_ps.get('pass_prob', 0.0),
                        'fast_rejected': True,
                        'executed': False,
                        'record_prescreen_ms': _entry.get('record_prescreen_ms', 0.0),
                    })
                    continue

                # Try verification on this candidate
                _executed_count += 1
                _cand_verify_ok = False
                _cand_verify_out = ''
                _cand_review_ok = False
                _cand_evex_ok = False
                _cand_evex_issues: list[str] = []

                # Run emit.rs EVEX checks first
                _cand_evex_issues = _check_emit_rs_evex_invariants(_cand_diff)
                if not _cand_evex_issues:
                    _cand_evex_ok = True
                else:
                    _cand_verify_ok = False

                if _cand_evex_ok and verify_cmd:
                    _cand_verify_ok, _cand_verify_out = _run_verify(
                        repo, verify_cmd, target_files, _cand_diff
                    )
                elif _cand_evex_ok:
                    _cand_verify_ok = True

                # Stage B diff risk check
                _cand_risk_ok, _cand_findings = _stage_b_diff_risk_check(_cand_diff)

                if _cand_evex_ok and _cand_verify_ok and _cand_risk_ok and _cand_diff.strip():
                    _winning_diff = _cand_diff
                    _winning_rank = _ri
                    last_verify = _cand_verify_out
                    verify_ok = _cand_verify_ok
                    review_ok = _cand_risk_ok
                    break

                _candidates_summary.append({
                    'rank': _ri,
                    'index': _entry['index'],
                    'pass_prob': _cand_ps.get('pass_prob', 0.0),
                    'fast_rejected': False,
                    'executed': True,
                    'verify_ok': _cand_verify_ok,
                    'risk_findings': _cand_findings,
                    'evex_issues': _cand_evex_issues,
                    'record_prescreen_ms': _entry.get('record_prescreen_ms', 0.0),
                })

            if _winning_diff:
                # We have a winner from parallel search — skip retry loop
                last_diff = _winning_diff
                cereworld_graft_backend = 'local_ast_heuristic'
                cereworld_graft_signals_used = ['ranked_parallel_search']
                _candidates_summary.append({
                    'rank': _winning_rank,
                    'index': _winning_rank,
                    'pass_prob': ranked[_winning_rank]['prescreen'].get('pass_prob', 0.0),
                    'fast_rejected': False,
                    'executed': True,
                    'verify_ok': True,
                    'winning': True,
                    'record_prescreen_ms': ranked[_winning_rank].get('record_prescreen_ms', 0.0),
                })
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                local_resolved = bool(verify_ok and review_ok and last_diff.strip())

                if local_resolved:
                    status_str = 'resolved'
                    resolved_local = True
                    _sha = _sha256(prompt, last_diff)
                    _write_sft_record(_sha, prompt, last_diff, str(repo), forge_dir)
                    _append_router_receipt(status_str, str(repo), last_diff, str(repo),
                                           prompt, forge_dir, domain)
                    attempts_used = 1
                else:
                    status_str = 'unresolved'
                    resolved_local = False
                    _sha = _sha256(prompt, last_diff)
                    _append_router_receipt(status_str, str(repo), last_diff, str(repo),
                                           prompt, forge_dir, domain)
                    attempts_used = 1

                return {
                    'id': _sha,
                    'ok': True,
                    'status': status_str,
                    'domain': domain,
                    'repo': str(repo),
                    'files': files or [],
                    'prompt': prompt,
                    'diff': last_diff,
                    'verify_cmd': verify_cmd,
                    'verify_out': last_verify,
                    'verify_ok': verify_ok,
                    'review_ok': review_ok,
                    'attempts_used': attempts_used,
                    'max_attempts': max_attempts,
                    'auto_failfast': not no_auto_failfast,
                    'escalation': {
                        'required': not resolved_local,
                        'reason': 'parallel_search_' + status_str if not resolved_local else '',
                        'cereworld_ref': 'parallel_search_' + status_str if not resolved_local else '',
                    },
                    'receipt_id': f'micode-first-{_sha[:16]}',
                    'resolved_local': resolved_local,
                    'latency_ms': latency_ms,
                    'timestamp_et': datetime.now(ET).isoformat(),
                    'cereworld_graft_backend': cereworld_graft_backend,
                    'cereworld_graft_signals_used': cereworld_graft_signals_used,
                    'cereworld_prescreen': {
                        'enabled': True,
                        'total_candidates': k_candidates,
                        'ranked_count': len(ranked),
                        'top_m_executed': _executed_count,
                        'winning_rank': _winning_rank,
                        'rank_ms': _rank_ms,
                    },
                    'k_generated': len(k_raw),
                    'top_m_executed': _executed_count,
                    'candidates_summary': _candidates_summary,
                    'traceback_repairs': _traceback_repairs_performed,
                }
            else:
                # All top_m candidates failed — fall through to traceback auto-repair
                verify_out_last = last_verify if 'last_verify' in dir() else ''
                if max_traceback_repairs > 0 and verify_out_last:
                    for _repair_attempt in range(max_traceback_repairs):
                        if repair_prompt_fn is not None:
                            _repair_prompt = repair_prompt_fn(
                                prompt=prompt, attempt=_repair_attempt,
                                verify_cmd=verify_cmd, verify_out=verify_out_last,
                            )
                        else:
                            _repair_prompt = _extract_exact_traceback_repair_prompt(
                                prompt=prompt, attempt=_repair_attempt,
                                verify_cmd=verify_cmd, verify_out=verify_out_last,
                            )
                        _traceback_repairs_performed += 1
                        try:
                            _repair_diff = invoke_micode(
                                _repair_prompt, repo, target_files,
                                attempt=0, auto_failfast=True,
                            )
                        except Exception:
                            _repair_diff = ''
                        if not _repair_diff or not _repair_diff.strip():
                            break
                        # Verify the repair
                        _repair_evex = _check_emit_rs_evex_invariants(_repair_diff)
                        if _repair_evex:
                            break
                        if verify_cmd:
                            _repair_ok, _repair_out = _run_verify(
                                repo, verify_cmd, target_files, _repair_diff
                            )
                        else:
                            _repair_ok = True
                            _repair_out = ''
                        _repair_risk_ok, _repair_findings = _stage_b_diff_risk_check(_repair_diff)
                        if _repair_ok and _repair_risk_ok and _repair_diff.strip():
                            last_diff = _repair_diff
                            last_verify = _repair_out
                            verify_ok = _repair_ok
                            review_ok = _repair_risk_ok
                            cereworld_graft_backend = 'local_ast_heuristic'
                            cereworld_graft_signals_used = ['traceback_auto_repair']
                            break

    for retry in range(max_attempts):
        diff = invoke_micode(prompt, repo, target_files, attempt=retry,
                             auto_failfast=not no_auto_failfast)''',
    "insert K-parallel search orchestration block",
)

# ---- EDIT 8: Add K-parallel fields to the escalation return dict ----
# The escalation return dict is the second return in run_micode_first (after the resolved one)
# It ends with "cereworld_prescreen": cereworld_prescreen, followed by }
# We need to add the parallel search fields after cereworld_prescreen

edit(
    '''        "cereworld_prescreen": cereworld_prescreen,
    }
    _append_jsonl(p["receipts"], receipt)
    return {
        "ok": False,
        "local_resolved": False,
        "escalation_id": esc_id,''',
    '''        "cereworld_prescreen": cereworld_prescreen,
        "k_generated": k_candidates if _parallel_search_enabled else 0,
        "top_m_executed": 0,
        "candidates_summary": _candidates_summary,
        "traceback_repairs": _traceback_repairs_performed,
        "rank_ms": _rank_ms,
    }
    _append_jsonl(p["receipts"], receipt)
    return {
        "ok": False,
        "local_resolved": False,
        "escalation_id": esc_id,''',
    "add K-parallel fields to receipt dict",
)

edit(
    '''        "cereworld_prescreen": cereworld_prescreen,
    }


def record_escalation(''',
    '''        "cereworld_prescreen": cereworld_prescreen,
        "k_generated": k_candidates if _parallel_search_enabled else 0,
        "top_m_executed": 0,
        "candidates_summary": _candidates_summary,
        "traceback_repairs": _traceback_repairs_performed,
        "rank_ms": _rank_ms,
    }


def record_escalation(''',
    "add K-parallel fields to escalation return dict",
)

# ---- EDIT 9: Add CLI args for K-parallel search ----
edit(
    '''    p_run.add_argument("--merkle-cone-filter", dest="merkle_cone_filter", action="store_true",
                       help="Enable MERKLE CONE filtering for AST impact analysis")''',
    '''    p_run.add_argument("--merkle-cone-filter", dest="merkle_cone_filter", action="store_true",
                       help="Enable MERKLE CONE filtering for AST impact analysis")
    p_run.add_argument("--k-candidates", type=int, default=1, dest="k_candidates",
                       help="Number of parallel candidates to generate (1-8, clamped)")
    p_run.add_argument("--top-m-sandbox", type=int, default=2, dest="top_m_sandbox",
                       help="Number of top-ranked candidates to execute in sandbox (1-8)")
    p_run.add_argument("--max-traceback-repairs", type=int, default=2, dest="max_traceback_repairs",
                       help="Maximum traceback auto-repair attempts after sandbox failure")
    p_run.add_argument("--enable-parallel-search", action="store_true", dest="enable_parallel_search",
                       help="Enable K-Parallel Test-Time Search even with k_candidates=1")''',
    "add CLI args for K-parallel search",
)

# ---- EDIT 10: Pass new CLI args to run_micode_first in main() ----
edit(
    '''        merkle_cone_filter=args.merkle_cone_filter,
        )''',
    '''        merkle_cone_filter=args.merkle_cone_filter,
        k_candidates=args.k_candidates,
        top_m_sandbox=args.top_m_sandbox,
        max_traceback_repairs=args.max_traceback_repairs,
        enable_parallel_search=args.enable_parallel_search,
        )''',
    "pass K-parallel CLI args to run_micode_first",
)

# ---- EDIT 11: Add test for _extract_exact_traceback_repair_prompt ----
edit(
    '''            self.assertTrue(cp['ast_ok'])
            self.assertFalse(cp['fast_rejected'])
            self.assertGreater(cp['prescreen_ms'], 0.0)

    def test_cereworld_ast_impact_cone_targets_file_and_caller(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            target_rel = 'crates/axon-codegen/src/lib.rs'
            caller_rel = 'crates/axon-core/src/main.rs'
            (repo / 'crates' / 'axon-codegen' / 'src').mkdir(parents=True)
            (repo / 'crates' / 'axon-core' / 'src').mkdir(parents=True)
            (repo / target_rel).write_text(
                'pub fn compute(a: i32, b: i32) -> i32 { a + b }\\n', encoding='utf-8'
            )
            (repo / caller_rel).write_text(
                'fn main() { let x = axon_codegen::compute(1, 2); println!("{x}"); }\\n',
                encoding='utf-8',
            )
            diff = f'--- a/{target_rel}\\n+++ b/{target_rel}\\n@@ -1 +1 @@\\n-pub fn compute(a: i32, b: i32) -> i32 {{ a + b }}\\n+pub fn compute(a: i32, b: i32) -> i32 {{ a.wrapping_add(b) }}\\n'
            result = _cereworld_ast_impact_cone(target_rel, 'compute', diff, repo)
            self.assertTrue(result['ok'])
            self.assertIn('axon_codegen::compute', result['hints'])
            self.assertIn('crates/axon-core/src/main.rs', result['callers'])
            self.assertEqual(result['backend'], 'local_ast_heuristic')
            self.assertIn('axon_codegen::compute', result['signals_used'])


def main(argv: list[str] | None = None) -> int:''',
    '''            self.assertTrue(cp['ast_ok'])
            self.assertFalse(cp['fast_rejected'])
            self.assertGreater(cp['prescreen_ms'], 0.0)

    def test_cereworld_ast_impact_cone_targets_file_and_caller(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            target_rel = 'crates/axon-codegen/src/lib.rs'
            caller_rel = 'crates/axon-core/src/main.rs'
            (repo / 'crates' / 'axon-codegen' / 'src').mkdir(parents=True)
            (repo / 'crates' / 'axon-core' / 'src').mkdir(parents=True)
            (repo / target_rel).write_text(
                'pub fn compute(a: i32, b: i32) -> i32 { a + b }\\n', encoding='utf-8'
            )
            (repo / caller_rel).write_text(
                'fn main() { let x = axon_codegen::compute(1, 2); println!("{x}"); }\\n',
                encoding='utf-8',
            )
            diff = f'--- a/{target_rel}\\n+++ b/{target_rel}\\n@@ -1 +1 @@\\n-pub fn compute(a: i32, b: i32) -> i32 {{ a + b }}\\n+pub fn compute(a: i32, b: i32) -> i32 {{ a.wrapping_add(b) }}\\n'
            result = _cereworld_ast_impact_cone(target_rel, 'compute', diff, repo)
            self.assertTrue(result['ok'])
            self.assertIn('axon_codegen::compute', result['hints'])
            self.assertIn('crates/axon-core/src/main.rs', result['callers'])
            self.assertEqual(result['backend'], 'local_ast_heuristic')
            self.assertIn('axon_codegen::compute', result['signals_used'])

    def test_extract_exact_traceback_repair_prompt(self):
        """Verify traceback repair prompt extracts File/line/exception and builds directive."""
        verify_out = (
            'Traceback (most recent call last):\\n'
            '  File "/app/crates/axon-core/src/interp.rs", line 42, in eval\\n'
            '    raise ValueError("unexpected token")\\n'
            'ValueError: unexpected token\\n'
            'FAILED test_interpreter::test_eval - AssertionError\\n'
        )
        result = _extract_exact_traceback_repair_prompt(
            prompt="fix the eval bug", attempt=0,
            verify_cmd="cargo test", verify_out=verify_out,
        )
        self.assertIn("TRACEBACK AUTO-REPAIR attempt=0", result)
        self.assertIn("interp.rs:42", result)
        self.assertIn("ValueError", result)
        self.assertIn("INSTRUCTION", result)
        self.assertIn("fix the eval bug", result)

    def test_k_parallel_search_disabled_by_default(self):
        """Verify k_candidates=1 and enable_parallel_search=False use normal path."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            forge = Path(tmp) / "forge"
            (repo / "a.py").write_text("x = 1\\n")
            def _invoke(p, r, f, attempt=0, auto_failfast=False):
                return "--- a/a.py\\n+++ b/a.py\\n@@ -1 +1 @@\\n-x = 1\\n+x = 2\\n"
            result = run_micode_first(
                prompt="change x", files=["a.py"], repo=repo, domain="test",
                forge_dir=forge, invoke_micode=_invoke,
                verify_cmd="true",
            )
            self.assertTrue(result["ok"])
            # No parallel search fields when disabled
            self.assertNotIn("k_generated", result)
            self.assertNotIn("candidates_summary", result)

    def test_k_parallel_search_with_candidate_gen_fn(self):
        """Verify K-parallel search with custom candidate_gen_fn and ranking."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            forge = Path(tmp) / "forge"
            (repo / "a.py").write_text("x = 1\\n")
            def _gen(prompt, repo, target_files, task_class, k_candidates):
                return [
                    "--- a/a.py\\n+++ b/a.py\\n@@ -1 +1 @@\\n-x = 1\\n+x = 2\\n",
                    "--- a/a.py\\n+++ b/a.py\\n@@ -1 +1 @@\\n-x = 1\\n+x = 3\\n",
                ]
            def _invoke(p, r, f, attempt=0, auto_failfast=False):
                return "--- a/a.py\\n+++ b/a.py\\n@@ -1 +1 @@\\n-x = 1\\n+x = 2\\n"
            result = run_micode_first(
                prompt="change x", files=["a.py"], repo=repo, domain="test",
                forge_dir=forge, invoke_micode=_invoke,
                verify_cmd="true",
                k_candidates=2, candidate_gen_fn=_gen,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result.get("k_generated"), 2)
            self.assertIn("candidates_summary", result)
            self.assertIn("traceback_repairs", result)

    def test_traceback_repair_prompt_extraction(self):
        """Verify _extract_exact_traceback_repair_prompt handles various formats."""
        # Test with pytest-style output
        pytest_out = (
            "=========================== FAILURES ===================================\\n"
            "_____________________ test_example[py3-none-any] ______________________\\n"
            "E       AssertionError: assert 1 == 2\\n"
            "FAILED tests/test_example.py::test_example - AssertionError\\n"
        )
        result = _extract_exact_traceback_repair_prompt(
            prompt="fix test", attempt=1, verify_cmd="pytest", verify_out=pytest_out,
        )
        self.assertIn("attempt=1", result)
        self.assertIn("AssertionError", result)
        self.assertIn("INSTRUCTION", result)

        # Test with empty verify output
        result2 = _extract_exact_traceback_repair_prompt(
            prompt="fix", attempt=0, verify_cmd="true", verify_out="",
        )
        self.assertIn("TRACEBACK AUTO-REPAIR", result2)
        self.assertIn("INSTRUCTION", result2)


def main(argv: list[str] | None = None) -> int:''',
    "add K-parallel and traceback repair tests",
)

# Write the result
with open(SRC, 'w') as f:
    f.write(content)

print(f"\nDone: {edits_applied} edits applied, file size {original_len} -> {len(content)} bytes")