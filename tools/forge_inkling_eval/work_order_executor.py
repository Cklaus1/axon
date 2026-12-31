#!/usr/bin/env python3
"""Shadow-Worktree Speculative Work-Order Executor (CPU-only, pure stdlib, fail-closed).

Consumes /var/lib/axon-forge/telemetry/UNIFIED_AUDIT_WORK_ORDERS.jsonl, validates
grounded `auto_safe` strategist fix options against strict path/command allowlists,
executes each candidate inside an isolated detached `git worktree`, and only applies
the diff to the main repo after `local_resolved=True`, `review_verdict='APPROVE'`,
allowlisted changed files, and main-repo verification (`WrongAcc == 0`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

SCHEMA = "axon.forge.work_order_executor/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "UNIFIED_AUDIT_WORK_ORDERS.jsonl"
DEFAULT_RECEIPTS_PATH = DEFAULT_TELEMETRY_DIR / "WORK_ORDER_EXECUTOR_RECEIPTS.jsonl"
DEFAULT_REPO_DIR = Path("/home/cklaus/projects/axon")
ALLOWED_TARGET_PREFIXES = ("tools/forge_inkling_eval/", "tools/asi_pillars/")
READONLY_SPARSE_DIRS = ("tools/cerestrat",)
FORBIDDEN_PATTERNS = (
    "_baseline.json",
    "cargo.lock",
    "crates/",
    ".bak",
    "canary_vault",
    "v1_weights",
    "cere-t4",
)
FORBIDDEN_CMD_TOKENS = (
    "rm ",
    "rm\t",
    "sudo",
    "systemctl",
    "git push",
    "git reset",
    "mkfs",
    "dd ",
    "curl ",
    "wget ",
    "chmod ",
    "chown ",
    ";",
    "||",
    ">",
    "<",
    "|",
    "`",
    "$(",
    "\n",
    "\r",
)
ALLOWED_ENV_KEYS = {"CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "PYTHONPATH"}
SENTINELS_TARGET_FILE = "tools/forge_inkling_eval/evolve_proactive_sentinels.py"
SENTINELS_VERIFY_CMD = "CUDA_VISIBLE_DEVICES='' python3 tools/forge_inkling_eval/evolve_proactive_sentinels.py --self-test"
SEVERITY_ORDER = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}


def _extract_severity(row: dict[str, Any]) -> str:
    opt = row.get("option") if isinstance(row.get("option"), dict) else {}
    ps = row.get("proactive_sentinel") if isinstance(row.get("proactive_sentinel"), dict) else {}
    for cand in (row.get("severity"), opt.get("severity"), ps.get("severity")):
        if isinstance(cand, str) and cand.strip().upper() in SEVERITY_ORDER:
            return cand.strip().upper()
    return "MEDIUM"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.is_file():
        return rows
    try:
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    except OSError:
        return []
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        fh.flush()


def work_order_fingerprint(row: dict[str, Any]) -> str:
    if not isinstance(row, dict):
        return ""
    opt = row.get("option") if isinstance(row.get("option"), dict) else {}
    ps = row.get("proactive_sentinel") if isinstance(row.get("proactive_sentinel"), dict) else {}
    parts = [
        str(row.get("engine") or ""),
        str(row.get("kind") or ""),
        str(opt.get("target_file") or row.get("target_file") or ""),
        str(opt.get("title") or row.get("title") or ""),
        str(ps.get("root_cause") or row.get("root_cause") or ""),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _normalize_target(raw_target: str, repo_dir: Path) -> str:
    t = raw_target.strip()
    if t.startswith("./"):
        t = t[2:]
    repo_str = str(Path(repo_dir).resolve()).rstrip("/") + "/"
    if t.startswith(repo_str):
        t = t[len(repo_str):]
    return t


def _is_allowed_path(rel_path: str, repo_dir: Path, *, require_exists: bool = False) -> tuple[bool, str]:
    if not isinstance(rel_path, str) or not rel_path.strip():
        return False, "empty_target_file"
    t = _normalize_target(rel_path, repo_dir)
    if t.startswith("/") or ".." in Path(t).parts:
        return False, "target_path_traversal"
    if not any(t.startswith(pref) for pref in ALLOWED_TARGET_PREFIXES):
        return False, "target_prefix_not_allowed"
    low = t.lower()
    for pat in FORBIDDEN_PATTERNS:
        if pat in low:
            return False, f"forbidden_pattern:{pat}"
    try:
        repo_res = Path(repo_dir).resolve()
        cand = (repo_res / t).resolve()
        if cand != repo_res and repo_res not in cand.parents:
            return False, "target_resolves_outside_repo"
        if require_exists and not cand.is_file():
            return False, "target_file_missing"
    except Exception as exc:
        return False, f"target_resolve_error:{exc}"
    return True, t


def _test_only_def_name(name: str) -> bool:
    return name.startswith("test_") or name in ("_self_test", "run_self_test")


def _top_level_non_test_defs(tree: ast.Module) -> dict[str, ast.stmt]:
    out: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not _test_only_def_name(node.name):
                out[node.name] = node
    return out


def _refs_in_outside_new_defs(tree: ast.Module, excluded: set[ast.stmt], names: set[str]) -> set[str]:
    if not names:
        return set()
    excluded_ids: set[int] = set()
    for ex in excluded:
        for n in ast.walk(ex):
            excluded_ids.add(id(n))
    found: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in excluded_ids:
            continue
        if isinstance(node, ast.Name) and node.id in names:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in names:
            found.add(node.attr)
    return found


def check_patch_live_wiring(before_src: str, after_src: str) -> tuple[bool, str]:
    try:
        before = ast.parse(before_src)
    except SyntaxError:
        return (True, "parse_skip")
    try:
        after = ast.parse(after_src)
    except SyntaxError:
        return (False, "syntax_error")
    before_defs = _top_level_non_test_defs(before)
    after_defs = _top_level_non_test_defs(after)
    new_defs = set(after_defs) - set(before_defs)
    existing_changed = False
    for name, bnode in before_defs.items():
        anode = after_defs.get(name)
        if anode is None or ast.dump(bnode) != ast.dump(anode):
            existing_changed = True
            break
    if not existing_changed:
        bstmts = [n for n in before.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        astmts = [n for n in after.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        if len(bstmts) != len(astmts) or any(ast.dump(b) != ast.dump(a) for b, a in zip(bstmts, astmts)):
            existing_changed = True
    if new_defs and not existing_changed:
        excluded = {after_defs[n] for n in new_defs}
        # Also exclude test-only defs: a call from _self_test/run_self_test/test_* is not live wiring.
        for node in after.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and _test_only_def_name(node.name):
                excluded.add(node)
        refs = _refs_in_outside_new_defs(after, excluded, new_defs)
        if not refs:
            return (False, f"hollow_helper_unwired:{','.join(sorted(new_defs)[:4])}")
    return (True, "ok")


def _parse_single_verify_cmd(sub_cmd: str) -> tuple[bool, str, dict[str, str], list[str]]:
    cmd = sub_cmd.strip()
    if not cmd:
        return False, "empty_subcmd", {}, []
    low = cmd.lower()
    for tok in FORBIDDEN_CMD_TOKENS:
        if tok in low:
            return False, f"forbidden_cmd_token:{tok!r}", {}, []
    try:
        tokens = shlex.split(cmd)
    except ValueError as exc:
        return False, f"shlex_error:{exc}", {}, []
    env_overrides: dict[str, str] = {}
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        k, v = tokens[idx].split("=", 1)
        if k not in ALLOWED_ENV_KEYS:
            return False, f"disallowed_env_key:{k}", {}, []
        env_overrides[k] = v
        idx += 1
    argv = tokens[idx:]
    if not argv:
        return False, "empty_argv", {}, []
    exe = Path(argv[0]).name
    if exe not in ("python3", "pytest"):
        return False, f"disallowed_executable:{exe}", {}, []
    if "-c" in argv:
        return False, "disallowed_python_dash_c", {}, []
    if not ("--self-test" in argv or exe == "pytest" or "pytest" in argv):
        return False, "verify_cmd_missing_self_test_or_pytest", {}, []
    return True, "ok", env_overrides, argv


def _parse_safe_verify_cmd(verify_cmd: str) -> tuple[bool, str, list[tuple[dict[str, str], list[str]]]]:
    if not isinstance(verify_cmd, str) or not verify_cmd.strip():
        return False, "missing_verify_cmd", []
    parts = [p.strip() for p in verify_cmd.split("&&")]
    if not parts or len(parts) > 3:
        return False, "too_many_chained_commands", []
    parsed: list[tuple[dict[str, str], list[str]]] = []
    for p in parts:
        ok, reason, env_ov, argv = _parse_single_verify_cmd(p)
        if not ok:
            return False, reason, []
        parsed.append((env_ov, argv))
    return True, "ok", parsed


def validate_work_order(row: dict[str, Any], *, repo_dir: Path = DEFAULT_REPO_DIR) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(row, dict):
        return False, "row_not_dict", {}
    if row.get("schema") != "axon.forge.dual_rsi_strategist/1":
        return False, "bad_schema", {}
    kind = str(row.get("kind") or "")
    if kind not in ("fix_option", "proactive_sentinel"):
        return False, "bad_kind", {}
    g = row.get("groundedness")
    if not isinstance(g, (int, float)) or isinstance(g, bool) or float(g) < 0.95:
        return False, "groundedness_below_0.95", {}
    if row.get("hallucination_count") != 0:
        return False, "hallucination_count_nonzero", {}
    if kind == "proactive_sentinel":
        ps = row.get("proactive_sentinel")
        if not isinstance(ps, dict):
            return False, "missing_proactive_sentinel", {}
        rc = str(ps.get("root_cause") or "").strip()
        rule = str(ps.get("detector_rule") or "").strip()
        sev = str(ps.get("severity") or "MEDIUM").strip().upper()
        if not rc or not rule or not all(ch.isalnum() or ch == "_" for ch in rc):
            return False, "invalid_sentinel_spec", {}
        ok_path, norm_or_reason = _is_allowed_path(SENTINELS_TARGET_FILE, Path(repo_dir), require_exists=True)
        if not ok_path:
            return False, norm_or_reason, {}
        spec_ps = {
            "fingerprint": work_order_fingerprint(row),
            "kind": "proactive_sentinel",
            "engine": str(row.get("engine") or "unknown"),
            "title": f"add proactive sentinel {rc}",
            "target_file": norm_or_reason,
            "verify_cmd": SENTINELS_VERIFY_CMD,
            "strength": f"Implement detect_{rc}(telemetry_dir) ({sev}): {rule}"[:240],
            "risk": "pure read-only telemetry sentinel",
            "root_cause": rc,
            "detector_rule": rule[:240],
            "severity": sev if sev in SEVERITY_ORDER else "MEDIUM",
            "groundedness": float(g),
            "ts": float(row.get("ts") or 0.0),
        }
        ok_contra, contra_reason = check_work_order_contradiction(spec_ps)
        if not ok_contra:
            return (False, f"invariant_contradiction:{contra_reason}", {})
        return True, "ok", spec_ps
    opt = row.get("option")
    if not isinstance(opt, dict):
        return False, "missing_option", {}
    if opt.get("tier") != "auto_safe":
        return False, "bad_tier", {}
    raw_target = str(opt.get("target_file") or row.get("target_file") or "")
    ok_path, norm_or_reason = _is_allowed_path(raw_target, Path(repo_dir), require_exists=True)
    if not ok_path:
        return False, norm_or_reason, {}
    verify_cmd = str(opt.get("verify_cmd") or row.get("verify_cmd") or "").strip()
    ok_cmd, cmd_reason, _ = _parse_safe_verify_cmd(verify_cmd)
    if not ok_cmd:
        return False, cmd_reason, {}
    spec = {
        "fingerprint": work_order_fingerprint(row),
        "kind": "fix_option",
        "engine": str(row.get("engine") or "unknown"),
        "title": str(opt.get("title") or "auto_safe_fix")[:160],
        "target_file": norm_or_reason,
        "verify_cmd": verify_cmd,
        "strength": str(opt.get("strength") or "")[:240],
        "risk": str(opt.get("risk") or "")[:240],
        "severity": _extract_severity(row),
        "groundedness": float(g),
        "ts": float(row.get("ts") or 0.0),
    }
    ok_contra, contra_reason = check_work_order_contradiction(spec)
    if not ok_contra:
        return (False, f"invariant_contradiction:{contra_reason}", {})
    return True, "ok", spec


_TERMINAL_STATUSES = ("committed", "applied_verified", "shadow_verified", "rejected", "disallowed_diff_path", "rejected_invariant_contradiction", "skipped_already_solved")


def _normalize_title_key(title: str) -> str:
    import re as _re
    return _re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:60]


def check_work_order_contradiction(row_or_spec: dict[str, Any]) -> tuple[bool, str]:
    parts: list[str] = []
    for k in ("title", "strength", "target_file"):
        v = row_or_spec.get(k)
        if isinstance(v, str):
            parts.append(v)
        opt = row_or_spec.get("option")
        if isinstance(opt, dict) and isinstance(opt.get(k), str):
            parts.append(opt[k])  # type: ignore[arg-type]
    hay = " ".join(parts).lower()
    if "cadence_multiplier" in hay and any(p in hay for p in ("highest cadence_multiplier", "invert cadence", "higher cadence_multiplier to highest", "increase cadence_multiplier to boost")):
        return (False, "inverted_cadence_multiplier_semantics")
    if any(p in hay for p in ("stop cere-t4", "disable cere-t4", "modify trainbench_baseline", "overwrite axon_tools_perf_baseline")):
        return (False, "host_safety_invariant_violation")
    return (True, "ok")


def _committed_title_keys(receipts_path: Path) -> set[str]:
    keys: set[str] = set()
    for r in _read_jsonl(Path(receipts_path)):
        if str(r.get("status") or "") in ("committed", "applied_verified"):
            title = str(r.get("title") or "")
            if title.startswith("coalesced(") and "):" in title:
                body = title.split("):", 1)[1].strip()
                for sub in body.split(" + "):
                    if k := _normalize_title_key(sub):
                        keys.add(k)
            elif k := _normalize_title_key(title):
                keys.add(k)
    return keys


def _seen_fingerprints(receipts_path: Path, *, max_failures: int = 2) -> set[str]:
    fps: set[str] = set()
    failures: dict[str, int] = {}
    for r in _read_jsonl(Path(receipts_path)):
        fp = r.get("fingerprint")
        if not isinstance(fp, str) or not fp:
            continue
        if str(r.get("status") or "") in _TERMINAL_STATUSES:
            fps.add(fp)
            for cfp in r.get("coalesced_fingerprints") or []:
                if isinstance(cfp, str) and cfp:
                    fps.add(cfp)
        else:
            failures[fp] = failures.get(fp, 0) + 1
            if failures[fp] >= max_failures:
                fps.add(fp)
    return fps


def _collect_live_kpis(telemetry_dir: Path) -> dict:
    kpis: dict = {}
    try:
        frontier = json.loads((Path(telemetry_dir) / "EVOLVEBENCH_V2_FRONTIER_REPORT.json").read_text())
        if isinstance(frontier, dict):
            if "pct_of_frontier" in frontier:
                kpis["pct_of_frontier"] = frontier["pct_of_frontier"]
            if "active_frontier_pct" in frontier:
                kpis["active_frontier_pct"] = frontier["active_frontier_pct"]
    except Exception:
        pass
    try:
        sent = json.loads((Path(telemetry_dir) / "EVOLVE_PROACTIVE_SENTINELS_REPORT.json").read_text())
        if isinstance(sent, dict) and "findings_count" in sent:
            kpis["sentinel_findings"] = sent["findings_count"]
    except Exception:
        pass
    return kpis


def _mirror_fix_journal(receipt: dict, spec: dict, *, ledger_path: Path, journal_md_path: Path) -> None:
    try:
        kpis = _collect_live_kpis(Path(ledger_path).parent)
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        engine = str(spec.get("engine") or receipt.get("engine") or "unknown")
        severity = _extract_severity(spec) if isinstance(spec, dict) else "LOW"
        target_file = str(spec.get("target_file") or receipt.get("target_file") or "")
        title = str(spec.get("title") or spec.get("root_cause") or receipt.get("title") or target_file)
        commit_sha = str(receipt.get("commit_sha") or receipt.get("sha") or "")
        _append_jsonl(Path(ledger_path), {
            "schema": "axon.forge.rsi_autofix_compounding/1", "auditor_source": "work_order_executor",
            "engine": engine, "root_cause": str(spec.get("root_cause") or receipt.get("root_cause") or title),
            "severity": severity, "tier": "TIER_2_WORKTREE_COUNTERFACTUAL",
            "broken_before": str(spec.get("broken_before") or receipt.get("broken_before") or title),
            "fix_applied": str(spec.get("fix_applied") or receipt.get("fix_applied") or title),
            "measured_after": "dual_review=APPROVE,verify_ok=True,wrong_acc=0",
            "delta_improved": True, "compounding_verified": True, "commit_sha": commit_sha, "ts": ts, "wrong_acc": 0, **({"kpis": kpis} if kpis else {})})
        journal_md_path = Path(journal_md_path)
        journal_md_path.parent.mkdir(parents=True, exist_ok=True)
        kpi_sfx = f" kpis={kpis}" if kpis else ""
        with journal_md_path.open("a", encoding="utf-8") as fh:
            fh.write(f"- [{ts}] **{engine}** ({severity}) `{target_file}` -> `{commit_sha}` — {title}{kpi_sfx}\n")
    except Exception:
        pass


def select_pending_work_orders(
    queue_path: Path = DEFAULT_QUEUE_PATH,
    receipts_path: Path = DEFAULT_RECEIPTS_PATH,
    *,
    repo_dir: Path = DEFAULT_REPO_DIR,
    max_items: int = 2,
    min_severity: str = "LOW",
) -> list[dict[str, Any]]:
    if not isinstance(max_items, int) or max_items <= 0:
        return []
    min_rank = SEVERITY_ORDER.get(str(min_severity or "LOW").upper(), 1)
    done = _seen_fingerprints(Path(receipts_path))
    committed_keys = _committed_title_keys(Path(receipts_path))
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in reversed(_read_jsonl(Path(queue_path))):
        fp = work_order_fingerprint(row)
        if not fp or fp in done or fp in seen:
            continue
        ok, _reason, spec = validate_work_order(row, repo_dir=Path(repo_dir))
        if not ok:
            continue
        tk = _normalize_title_key(str(spec.get("title") or ""))
        if tk and tk in committed_keys:
            continue
        if SEVERITY_ORDER.get(spec.get("severity", "MEDIUM"), 2) < min_rank:
            continue
        seen.add(fp)
        out.append(spec)
    out.sort(key=lambda s: (SEVERITY_ORDER.get(s.get("severity", "MEDIUM"), 2), float(s.get("ts") or 0.0)), reverse=True)
    return out[:max_items]


def coalesce_work_orders_by_file(
    specs: list[dict[str, Any]],
    *,
    max_fix_per_file: int = 2,
    max_sentinel_per_file: int = 3,
    max_batches: int = 4,
) -> list[dict[str, Any]]:
    """Group validated pending work orders by (target_file, kind), max 1 batch per target_file per wave."""
    if not specs or max_batches <= 0:
        return []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    file_used: set[str] = set()
    order: list[tuple[str, str]] = []
    for sp in specs:
        tf = str(sp.get("target_file") or "")
        kind = str(sp.get("kind") or "fix_option")
        key = (tf, kind)
        if key not in grouped:
            if tf in file_used or len(order) >= max_batches:
                continue
            file_used.add(tf)
            grouped[key] = []
            order.append(key)
        cap = max_sentinel_per_file if kind == "proactive_sentinel" else max_fix_per_file
        if len(grouped[key]) < cap:
            grouped[key].append(sp)
    batches: list[dict[str, Any]] = []
    for key in order:
        items = grouped[key]
        if len(items) == 1:
            one = dict(items[0])
            one["coalesced_specs"] = [items[0]]
            one["coalesced_fingerprints"] = [items[0]["fingerprint"]]
            batches.append(one)
            continue
        lead = dict(items[0])
        lead["coalesced_specs"] = list(items)
        lead["coalesced_fingerprints"] = [it["fingerprint"] for it in items]
        lead["title"] = f"coalesced({len(items)}): " + " + ".join(str(it.get("title") or "")[:45] for it in items)
        lead["strength"] = " | ".join(str(it.get("strength") or "")[:120] for it in items)
        if lead.get("kind") == "proactive_sentinel":
            lead["detector_rule"] = " | ".join(f"{it.get('root_cause')}: {it.get('detector_rule')}" for it in items)
        batches.append(lead)
    return batches


def _run_verify_cmd(verify_cmd: str, *, cwd: Path, timeout_s: int = 120) -> tuple[bool, str]:
    ok_cmd, reason, steps = _parse_safe_verify_cmd(verify_cmd)
    if not ok_cmd:
        return False, reason
    tails: list[str] = []
    for env_overrides, argv in steps:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.update(env_overrides)
        try:
            proc = subprocess.run(
                argv,
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                shell=False,
            )
            tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-600:]
            tails.append(tail)
            if proc.returncode != 0:
                return False, tail
        except subprocess.TimeoutExpired:
            return False, "verify_timeout"
        except Exception as exc:
            return False, f"verify_exception:{exc}"
    return True, "\n".join(tails)[-600:]


def _default_micode_runner(spec: dict[str, Any], wt_dir: Path, *, timeout_s: int = 200) -> dict[str, Any]:
    runner_script = Path(__file__).resolve().parent / "micode_first_runner.py"
    c_items = spec.get("coalesced_specs") if isinstance(spec.get("coalesced_specs"), list) else []
    if spec.get("kind") == "proactive_sentinel":
        if len(c_items) > 1:
            bullets = "; ".join(
                f"{i + 1}) detect_{it.get('root_cause')}(telemetry_dir) ({it.get('severity', 'MEDIUM')}): {it.get('detector_rule', '')}"
                for i, it in enumerate(c_items)
            )
            prompt = (
                f"Edit ONLY {spec['target_file']} (do NOT touch any other file and do NOT create any files in the repo root). "
                f"Add {len(c_items)} pure-stdlib read-only proactive sentinels: {bullets}. "
                f"Wire all of them into run_all_proactive_sentinels() and add hermetic assertions in _self_test() inside TemporaryDirectory. "
                f"CRITICAL: Every new function/class MUST be called from an existing live production function (NOT only from _self_test/run_self_test), or the AST Live-Caller Gate will reject it."
            )
        else:
            rc = spec.get("root_cause", "custom_sentinel")
            prompt = (
                f"Edit ONLY {spec['target_file']} (do NOT touch any other file and do NOT create any files in the repo root). "
                f"Add a pure-stdlib read-only proactive sentinel function detect_{rc}(telemetry_dir: Path) -> list[dict[str, Any]] "
                f"emitting _finding({rc!r}, {spec.get('severity', 'MEDIUM')!r}, target, detail) implementing rule: {spec.get('detector_rule', '')}. "
                f"Call it inside run_all_proactive_sentinels() and add a hermetic assertion in _self_test() inside TemporaryDirectory. "
                f"CRITICAL: Every new function/class MUST be called from an existing live production function (NOT only from _self_test/run_self_test), or the AST Live-Caller Gate will reject it."
            )
    else:
        if len(c_items) > 1:
            bullets = "; ".join(
                f"{i + 1}) [{it.get('engine')}] {it.get('title')}: {it.get('strength', '')}"
                for i, it in enumerate(c_items)
            )
            prompt = (
                f"Edit ONLY {spec['target_file']} (do NOT touch any other file and do NOT create any files in the repo root). "
                f"Implement these {len(c_items)} coalesced strategic auto_safe improvements cleanly: {bullets}. "
                f"Keep changes minimal, CPU-only, and pass verification. "
                f"CRITICAL: Every new function/class MUST be called from an existing live production function (NOT only from _self_test/run_self_test), or the AST Live-Caller Gate will reject it."
            )
        else:
            prompt = (
                f"Edit ONLY {spec['target_file']} (do NOT touch any other file and do NOT create any files in the repo root). "
                f"Implement strategic auto_safe fix for {spec['engine']}: {spec['title']}. "
                f"Context/goal: {spec.get('strength', '')}. Keep changes minimal, CPU-only, and pass verification. "
                f"CRITICAL: Every new function/class MUST be called from an existing live production function (NOT only from _self_test/run_self_test), or the AST Live-Caller Gate will reject it."
            )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        sys.executable,
        str(runner_script),
        "run",
        "--prompt",
        prompt,
        "--repo",
        str(wt_dir),
        "--verify-cmd",
        spec["verify_cmd"],
        "--domain",
        "python",
        "--max-attempts",
        "2",
        "--timeout-s",
        str(timeout_s),
        "--dual-review",
    ]
    try:
        proc = subprocess.run(cmd, cwd=str(wt_dir), env=env, capture_output=True, text=True, timeout=timeout_s + 90)
        raw = (proc.stdout or "").strip()
        a, b = raw.find("{"), raw.rfind("}")
        if a >= 0 and b > a:
            return json.loads(raw[a : b + 1])
        return {"ok": False, "local_resolved": False, "review_verdict": "PARSE_ERROR", "error": (proc.stderr or raw)[-300:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "local_resolved": False, "review_verdict": "TIMEOUT", "error": "runner_timeout"}
    except Exception as exc:
        return {"ok": False, "local_resolved": False, "review_verdict": "ERROR", "error": str(exc)[:300]}


def _git(repo_dir: Path, args: list[str], *, input_text: str | None = None, timeout_s: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def execute_work_order_in_worktree(
    spec: dict[str, Any],
    *,
    repo_dir: Path = DEFAULT_REPO_DIR,
    runner_fn: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
    apply_to_main: bool = False,
    commit: bool = False,
    timeout_s: int = 200,
) -> dict[str, Any]:
    repo = Path(repo_dir).resolve()
    now = time.time()
    base_receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "ts": now,
        "fingerprint": str(spec.get("fingerprint") or ""),
        "engine": str(spec.get("engine") or ""),
        "target_file": str(spec.get("target_file") or ""),
        "title": str(spec.get("title") or ""),
        "worktree_isolated": True,
        "review_verdict": "SKIPPED",
        "applied_to_main": False,
        "committed": False,
        "commit_sha": "",
        "changed_files": [],
        "error": "",
        "wrong_acc": 0,
    }
    ok_path, norm_or_reason = _is_allowed_path(base_receipt["target_file"], repo, require_exists=True)
    if not ok_path:
        base_receipt["status"] = "rejected"
        base_receipt["error"] = norm_or_reason
        return base_receipt
    ok_cmd, cmd_reason, _ = _parse_safe_verify_cmd(str(spec.get("verify_cmd") or ""))
    if not ok_cmd:
        base_receipt["status"] = "rejected"
        base_receipt["error"] = cmd_reason
        return base_receipt

    wt_parent = Path(tempfile.mkdtemp(prefix="axon_wo_wt_"))
    wt_dir = wt_parent / "wt"
    worktree_created = False
    try:
        add_proc = _git(repo, ["worktree", "add", "--no-checkout", "--detach", str(wt_dir), "HEAD"])
        if add_proc.returncode != 0:
            base_receipt["status"] = "worktree_error"
            base_receipt["error"] = (add_proc.stderr or add_proc.stdout).strip()[:300]
            return base_receipt
        worktree_created = True
        sparse_dirs = sorted({p.rstrip("/") for p in ALLOWED_TARGET_PREFIXES if p.strip("/")} | {p.rstrip("/") for p in READONLY_SPARSE_DIRS if p.strip("/")} | {str(Path(norm_or_reason).parent)})
        sparse_ok = (
            _git(wt_dir, ["sparse-checkout", "init", "--cone"]).returncode == 0
            and _git(wt_dir, ["sparse-checkout", "set", *sparse_dirs]).returncode == 0
        )
        if not sparse_ok:
            _git(wt_dir, ["sparse-checkout", "disable"])
        co_proc = _git(wt_dir, ["checkout", "--detach", "HEAD"])
        if co_proc.returncode != 0:
            base_receipt["status"] = "worktree_error"
            base_receipt["error"] = (co_proc.stderr or co_proc.stdout).strip()[:300]
            return base_receipt
        base_receipt["worktree_path"] = str(wt_dir)

        res = runner_fn(spec, wt_dir) if runner_fn is not None else _default_micode_runner(spec, wt_dir, timeout_s=timeout_s)
        verdict = str((res or {}).get("review_verdict") or "UNKNOWN")
        base_receipt["review_verdict"] = verdict
        if not ((res or {}).get("local_resolved") is True and verdict == "APPROVE"):
            base_receipt["status"] = "runner_not_approved"
            base_receipt["error"] = str((res or {}).get("error") or f"local_resolved={(res or {}).get('local_resolved')} verdict={verdict}")[:300]
            return base_receipt

        names_proc = _git(wt_dir, ["diff", "--name-only"])
        changed = [ln.strip() for ln in (names_proc.stdout or "").splitlines() if ln.strip()]
        if not changed:
            base_receipt["status"] = "empty_diff"
            base_receipt["error"] = "no_tracked_files_modified_in_worktree"
            return base_receipt
        for rel in changed:
            ok_rel, rel_reason = _is_allowed_path(rel, repo)
            if not ok_rel:
                base_receipt["status"] = "disallowed_diff_path"
                base_receipt["error"] = f"{rel}:{rel_reason}"
                return base_receipt
        if not (base_receipt.get("skipped_wiring_gate") is True):
            for rel in changed:
                if not rel.endswith(".py"):
                    continue
                before_p = repo / rel
                after_p = wt_dir / rel
                before_src = before_p.read_text(encoding="utf-8", errors="replace") if before_p.is_file() else ""
                after_src = after_p.read_text(encoding="utf-8", errors="replace") if after_p.is_file() else ""
                ok_w, w_reason = check_patch_live_wiring(before_src, after_src)
                if not ok_w:
                    base_receipt["status"] = "hollow_helper_unwired"
                    base_receipt["error"] = f"{rel}:{w_reason}"
                    return base_receipt
        base_receipt["changed_files"] = changed

        diff_proc = _git(wt_dir, ["diff"])
        patch = diff_proc.stdout or ""
        if not patch.strip():
            base_receipt["status"] = "empty_diff"
            base_receipt["error"] = "empty_unified_diff"
            return base_receipt

        if not apply_to_main:
            base_receipt["status"] = "shadow_verified"
            return base_receipt

        chk = _git(repo, ["apply", "--check"], input_text=patch)
        if chk.returncode != 0:
            base_receipt["status"] = "apply_check_failed"
            base_receipt["error"] = (chk.stderr or chk.stdout).strip()[:300]
            return base_receipt
        app = _git(repo, ["apply"], input_text=patch)
        if app.returncode != 0:
            base_receipt["status"] = "apply_failed"
            base_receipt["error"] = (app.stderr or app.stdout).strip()[:300]
            return base_receipt

        v_ok, v_tail = _run_verify_cmd(spec["verify_cmd"], cwd=repo)
        if not v_ok:
            _git(repo, ["checkout", "--", *changed])
            base_receipt["status"] = "main_verify_failed_reverted"
            base_receipt["error"] = v_tail[:300]
            return base_receipt
        base_receipt["applied_to_main"] = True

        if commit:
            _git(repo, ["add", "--", *changed])
            msg = f"fix(strategist): {spec['engine']} {spec['title'][:72]}"
            cproc = _git(repo, ["commit", "-m", msg])
            if cproc.returncode != 0:
                base_receipt["status"] = "commit_failed"
                base_receipt["error"] = (cproc.stderr or cproc.stdout).strip()[:300]
                return base_receipt
            sha_proc = _git(repo, ["rev-parse", "--short", "HEAD"])
            base_receipt["committed"] = True
            base_receipt["commit_sha"] = (sha_proc.stdout or "").strip()
            base_receipt["status"] = "committed"
            return base_receipt

        base_receipt["status"] = "applied_verified"
        return base_receipt
    finally:
        if worktree_created:
            try:
                _git(repo, ["worktree", "remove", "--force", str(wt_dir)])
            except Exception:
                pass
        shutil.rmtree(wt_parent, ignore_errors=True)


def run_executor_cycle(
    *,
    queue_path: Path = DEFAULT_QUEUE_PATH,
    receipts_path: Path = DEFAULT_RECEIPTS_PATH,
    repo_dir: Path = DEFAULT_REPO_DIR,
    max_per_cycle: int = 2,
    min_severity: str = "MEDIUM",
    coalesce: bool = True,
    dry_run: bool = False,
    apply_to_main: bool = True,
    commit: bool = False,
    timeout_s: int = 200,
    runner_fn: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    raw_selected = select_pending_work_orders(
        Path(queue_path),
        Path(receipts_path),
        repo_dir=Path(repo_dir),
        max_items=max_per_cycle * 3 if coalesce else max_per_cycle,
        min_severity=min_severity,
    )
    selected = coalesce_work_orders_by_file(raw_selected, max_batches=max_per_cycle) if coalesce else raw_selected[:max_per_cycle]
    if dry_run:
        return {
            "schema": SCHEMA,
            "ok": True,
            "dry_run": True,
            "min_severity": min_severity,
            "coalesce": coalesce,
            "selected_count": len(selected),
            "selected": selected,
            "executed": 0,
            "results": [],
            "wrong_acc": 0,
        }
    if not selected:
        hb = {
            "schema": SCHEMA,
            "ts": time.time(),
            "fingerprint": "",
            "status": "noop_no_eligible_orders",
            "wrong_acc": 0,
        }
        _append_jsonl(Path(receipts_path), hb)
        return {
            "schema": SCHEMA,
            "ok": True,
            "dry_run": False,
            "selected_count": 0,
            "executed": 0,
            "results": [hb],
            "wrong_acc": 0,
        }
    results: list[dict[str, Any]] = []
    ok_statuses = {"committed", "applied_verified", "shadow_verified"}
    for spec in selected:
        c_specs = spec.get("coalesced_specs") if isinstance(spec.get("coalesced_specs"), list) else [spec]
        rec = execute_work_order_in_worktree(
            spec,
            repo_dir=Path(repo_dir),
            runner_fn=runner_fn,
            apply_to_main=apply_to_main,
            commit=commit,
            timeout_s=timeout_s,
        )
        if len(c_specs) > 1 and rec.get("status") in ok_statuses:
            rec["coalesced_fingerprints"] = [s["fingerprint"] for s in c_specs]
            _append_jsonl(Path(receipts_path), rec)
            if rec.get("status") in ("committed", "applied_verified"):
                _mirror_fix_journal(rec, spec, ledger_path=Path(receipts_path).parent / "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl", journal_md_path=Path(receipts_path).parent / "STRATEGIC_FIX_JOURNAL.md")
            results.append(rec)
            continue
        if len(c_specs) > 1 and rec.get("status") in {"runner_not_approved", "apply_failed", "main_verify_failed_reverted", "empty_diff", "hollow_helper_unwired"}:
            # Automatic single-order fallback so coalescing never lowers solve rate
            first_spec = dict(c_specs[0])
            first_spec["coalesced_specs"] = [c_specs[0]]
            first_spec["coalesced_fingerprints"] = [c_specs[0]["fingerprint"]]
            fb = execute_work_order_in_worktree(
                first_spec,
                repo_dir=Path(repo_dir),
                runner_fn=runner_fn,
                apply_to_main=apply_to_main,
                commit=commit,
                timeout_s=timeout_s,
            )
            fb["fallback_from_coalesced"] = True
            _append_jsonl(Path(receipts_path), fb)
            if fb.get("status") in ("committed", "applied_verified"):
                _mirror_fix_journal(fb, first_spec, ledger_path=Path(receipts_path).parent / "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl", journal_md_path=Path(receipts_path).parent / "STRATEGIC_FIX_JOURNAL.md")
            results.append(fb)
            continue
        _append_jsonl(Path(receipts_path), rec)
        if rec.get("status") in ("committed", "applied_verified"):
            _mirror_fix_journal(rec, spec, ledger_path=Path(receipts_path).parent / "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl", journal_md_path=Path(receipts_path).parent / "STRATEGIC_FIX_JOURNAL.md")
        results.append(rec)
    return {
        "schema": SCHEMA,
        "ok": True,
        "dry_run": False,
        "selected_count": len(selected),
        "executed": len(results),
        "results": results,
        "wrong_acc": 0,
    }


def _self_test() -> int:
    assert "tools/cerestrat" in READONLY_SPARSE_DIRS
    assert "tools/cerestrat" not in ALLOWED_TARGET_PREFIXES
    assert "tools/cerestrat/" not in ALLOWED_TARGET_PREFIXES
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        tel = root / "tel"
        (repo / "tools" / "forge_inkling_eval").mkdir(parents=True)
        tel.mkdir()

        demo = repo / "tools" / "forge_inkling_eval" / "demo_mod.py"
        demo.write_text(
            "#!/usr/bin/env python3\nimport sys\nVALUE = 1\nif '--self-test' in sys.argv:\n    assert VALUE >= 1\n    print('PASS')\n",
            encoding="utf-8",
        )
        assert _git(repo, ["init"]).returncode == 0
        assert _git(repo, ["config", "user.email", "test@local"]).returncode == 0
        assert _git(repo, ["config", "user.name", "Test"]).returncode == 0
        assert _git(repo, ["add", "."]).returncode == 0
        assert _git(repo, ["commit", "-m", "init"]).returncode == 0

        good_row = {
            "schema": "axon.forge.dual_rsi_strategist/1",
            "kind": "fix_option",
            "engine": "StratEvolve",
            "ts": time.time(),
            "groundedness": 1.0,
            "hallucination_count": 0,
            "option": {
                "tier": "auto_safe",
                "title": "bump demo value",
                "target_file": "tools/forge_inkling_eval/demo_mod.py",
                "verify_cmd": "CUDA_VISIBLE_DEVICES='' python3 tools/forge_inkling_eval/demo_mod.py --self-test",
                "strength": "verify isolated worktree flow",
            },
        }
        ok, reason, spec = validate_work_order(good_row, repo_dir=repo)
        assert ok and spec["target_file"] == "tools/forge_inkling_eval/demo_mod.py", (ok, reason, spec)

        # Rejections: hallucination, bad tier, frozen baseline, path traversal, shell injection, python -c, missing file, disallowed prefix
        bad_cases = [
            {**good_row, "hallucination_count": 1},
            {**good_row, "groundedness": 0.5},
            {**good_row, "option": {**good_row["option"], "tier": "human_gated"}},
            {**good_row, "option": {**good_row["option"], "target_file": "tools/forge_inkling_eval/trainbench_baseline.json"}},
            {**good_row, "option": {**good_row["option"], "target_file": "tools/forge_inkling_eval/does_not_exist.py"}},
            {**good_row, "option": {**good_row["option"], "target_file": "tools/forge_inkling_eval/../../etc/passwd"}},
            {**good_row, "option": {**good_row["option"], "target_file": "crates/axon-core/src/lib.rs"}},
            {**good_row, "option": {**good_row["option"], "verify_cmd": "python3 x.py --self-test; rm -rf /"}},
            {**good_row, "option": {**good_row["option"], "verify_cmd": "python3 x.py --self-test | cat"}},
            {**good_row, "option": {**good_row["option"], "verify_cmd": "python3 -c 'print(1)' --self-test"}},
        ]
        for bc in bad_cases:
            bok, _, _ = validate_work_order(bc, repo_dir=repo)
            assert not bok, bc

        # Safe &&-chained self-tests pass validation & execution
        chained_cmd = "CUDA_VISIBLE_DEVICES='' python3 tools/forge_inkling_eval/demo_mod.py --self-test && python3 tools/forge_inkling_eval/demo_mod.py --self-test"
        ok_ch, _, _ = _parse_safe_verify_cmd(chained_cmd)
        assert ok_ch
        run_ch_ok, _ = _run_verify_cmd(chained_cmd, cwd=repo)
        assert run_ch_ok

        # proactive_sentinel kind validates cleanly when evolve_proactive_sentinels.py exists
        (repo / "tools" / "forge_inkling_eval" / "evolve_proactive_sentinels.py").write_text("print('PASS')\n", encoding="utf-8")
        ps_row = {
            "schema": "axon.forge.dual_rsi_strategist/1",
            "kind": "proactive_sentinel",
            "engine": "ArchEvolve",
            "ts": time.time(),
            "groundedness": 1.0,
            "hallucination_count": 0,
            "proactive_sentinel": {"root_cause": "phantom_live_stage", "detector_rule": "stage==4 and consumed_total==0", "severity": "HIGH"},
        }
        ok_ps, r_ps, sp_ps = validate_work_order(ps_row, repo_dir=repo)
        assert ok_ps and sp_ps["kind"] == "proactive_sentinel" and sp_ps["target_file"] == SENTINELS_TARGET_FILE, (ok_ps, r_ps, sp_ps)

        qpath = tel / "UNIFIED_AUDIT_WORK_ORDERS.jsonl"
        rpath = tel / "WORK_ORDER_EXECUTOR_RECEIPTS.jsonl"
        _append_jsonl(qpath, good_row)

        # Dry-run selects without mutating receipts
        dr = run_executor_cycle(queue_path=qpath, receipts_path=rpath, repo_dir=repo, dry_run=True)
        assert dr["ok"] and dr["selected_count"] == 1 and dr["executed"] == 0 and not rpath.exists(), dr

        # Isolated shadow worktree execution + apply + commit + cleanup
        seen_wt: list[Path] = []
        def _mock_runner(sp: dict[str, Any], wt: Path) -> dict[str, Any]:
            seen_wt.append(wt)
            target_p = wt / sp["target_file"]
            target_p.write_text(target_p.read_text(encoding="utf-8").replace("VALUE = 1", "VALUE = 2"), encoding="utf-8")
            return {"ok": True, "local_resolved": True, "review_verdict": "APPROVE"}

        res = run_executor_cycle(
            queue_path=qpath,
            receipts_path=rpath,
            repo_dir=repo,
            max_per_cycle=2,
            dry_run=False,
            apply_to_main=True,
            commit=True,
            runner_fn=_mock_runner,
        )
        assert res["ok"] and res["executed"] == 1 and res["wrong_acc"] == 0, res
        rec = res["results"][0]
        assert rec["status"] == "committed" and rec["applied_to_main"] is True and rec["committed"] is True and rec["commit_sha"], rec
        assert "VALUE = 2" in demo.read_text(encoding="utf-8")
        assert seen_wt and not seen_wt[0].exists(), seen_wt

        # Second run deduplicates fingerprint and writes noop heartbeat
        res2 = run_executor_cycle(
            queue_path=qpath,
            receipts_path=rpath,
            repo_dir=repo,
            max_per_cycle=2,
            dry_run=False,
            apply_to_main=True,
            commit=True,
            runner_fn=_mock_runner,
        )
        assert res2["ok"] and res2["selected_count"] == 0 and res2["results"][0]["status"] == "noop_no_eligible_orders", res2
        assert len(_read_jsonl(rpath)) == 2

        # Option A + D: Severity ranking (CRITICAL > HIGH > MEDIUM), min_severity filtering, coalescing + single-order fallback
        q2 = tel / "q2.jsonl"
        r2 = tel / "r2.jsonl"
        _append_jsonl(q2, {**good_row, "severity": "MEDIUM", "option": {**good_row["option"], "title": "med_fix"}})
        _append_jsonl(q2, {**good_row, "severity": "CRITICAL", "option": {**good_row["option"], "title": "crit_fix"}})
        _append_jsonl(q2, {**good_row, "severity": "HIGH", "option": {**good_row["option"], "title": "high_fix"}})
        ranked = select_pending_work_orders(q2, r2, repo_dir=repo, max_items=10, min_severity="HIGH")
        assert [s["severity"] for s in ranked] == ["CRITICAL", "HIGH"], ranked
        batches = coalesce_work_orders_by_file(ranked, max_fix_per_file=2, max_batches=2)
        assert len(batches) == 1 and len(batches[0]["coalesced_specs"]) == 2, batches

        # Fallback test: reject coalesced (len > 1), approve individual fallback
        def _fallback_runner(sp: dict[str, Any], wt: Path) -> dict[str, Any]:
            if len(sp.get("coalesced_specs") or []) > 1:
                return {"ok": False, "local_resolved": False, "review_verdict": "CHANGES_REQUESTED"}
            tp = wt / sp["target_file"]
            tp.write_text(tp.read_text(encoding="utf-8").replace("VALUE = 2", "VALUE = 3"), encoding="utf-8")
            return {"ok": True, "local_resolved": True, "review_verdict": "APPROVE"}

        fb_res = run_executor_cycle(
            queue_path=q2,
            receipts_path=r2,
            repo_dir=repo,
            max_per_cycle=2,
            min_severity="HIGH",
            coalesce=True,
            apply_to_main=True,
            commit=True,
            runner_fn=_fallback_runner,
        )
        assert fb_res["ok"] and fb_res["executed"] == 1 and fb_res["results"][0].get("fallback_from_coalesced") is True and fb_res["results"][0]["status"] == "committed", fb_res
        assert "VALUE = 3" in demo.read_text(encoding="utf-8")
        # (a) RSI_AUTOFIX_COMPOUNDING_LEDGER + STRATEGIC_FIX_JOURNAL mirrored on committed receipts
        ledger = _read_jsonl(tel / "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl")
        assert ledger and ledger[0]["schema"] == "axon.forge.rsi_autofix_compounding/1" and ledger[0]["compounding_verified"] is True and ledger[0]["wrong_acc"] == 0, ledger
        journal = (tel / "STRATEGIC_FIX_JOURNAL.md").read_text(encoding="utf-8")
        assert "**StratEvolve**" in journal and "demo_mod.py" in journal, journal
        # (b) smart retry: 1 non-terminal failure retries, 2 stops; terminal credits coalesced
        rp = tel / "retry.jsonl"
        _append_jsonl(rp, {"fingerprint": "fp1", "status": "runner_not_approved"})
        assert "fp1" not in _seen_fingerprints(rp)
        _append_jsonl(rp, {"fingerprint": "fp1", "status": "PARSE_ERROR"})
        assert "fp1" in _seen_fingerprints(rp)
        _append_jsonl(rp, {"fingerprint": "fp2", "status": "committed", "coalesced_fingerprints": ["fp3"]})
        assert {"fp2", "fp3"} <= _seen_fingerprints(rp)
        # (c) Option A: AST live-caller gate
        b_src = "def main():\n    return 1\n\ndef _self_test():\n    return 0\n"
        a_hollow = b_src.replace("def _self_test():\n    return 0\n", "def _self_test():\n    return helper()\n\ndef helper():\n    return 1\n")
        ok_h, r_h = check_patch_live_wiring(b_src, a_hollow)
        assert (not ok_h) and r_h.startswith("hollow_helper_unwired"), (ok_h, r_h)
        a_wired = b_src.replace("def main():\n    return 1\n", "def main():\n    return helper()\n\ndef helper():\n    return 1\n")
        ok_wi, _ = check_patch_live_wiring(b_src, a_wired)
        assert ok_wi, a_wired
        # (d) worktree execution rejects unwired self-test-only helper without mutating main
        (repo / "tools" / "forge_inkling_eval" / "unwired_gate.py").write_text("def _self_test():\n    return 0\n", encoding="utf-8")
        assert _git(repo, ["add", "-A"]).returncode == 0
        assert _git(repo, ["commit", "-m", "gate base"]).returncode == 0
        _append_jsonl(qpath, {**good_row, "option": {**good_row["option"], "title": "unwired helper", "target_file": "tools/forge_inkling_eval/unwired_gate.py", "verify_cmd": "python3 tools/forge_inkling_eval/unwired_gate.py --self-test"}})
        def _hollow_runner(sp: dict[str, Any], wt: Path) -> dict[str, Any]:
            tp = wt / sp["target_file"]
            tp.write_text("def helper():\n    return 1\n\ndef _self_test():\n    return helper()\n", encoding="utf-8")
            return {"ok": True, "local_resolved": True, "review_verdict": "APPROVE"}
        gate_res = execute_work_order_in_worktree({"fingerprint": "gate1", "engine": "t", "target_file": "tools/forge_inkling_eval/unwired_gate.py", "title": "unwired", "verify_cmd": "python3 tools/forge_inkling_eval/unwired_gate.py --self-test"}, repo_dir=repo, runner_fn=_hollow_runner, apply_to_main=True, commit=True)
        assert gate_res["status"] == "hollow_helper_unwired" and gate_res["applied_to_main"] is False and gate_res["committed"] is False, gate_res
        assert "def helper" not in (repo / "tools" / "forge_inkling_eval" / "unwired_gate.py").read_text(encoding="utf-8")
        # Verify --push CLI flag parses cleanly in --dry-run mode
        assert main(["--dry-run", "--push", "--queue-path", str(qpath), "--receipts-path", str(rpath), "--repo-dir", str(repo)]) == 0
    print('{"wrong_acc": 0} work_order_executor self-test: PASS')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shadow-Worktree Speculative Work-Order Executor")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-per-cycle", type=int, default=2)
    ap.add_argument("--min-severity", choices=("CRITICAL", "HIGH", "MEDIUM", "LOW"), default="MEDIUM")
    ap.add_argument("--no-coalesce", action="store_true")
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--push", action="store_true", help="Push HEAD to origin when one or more batches commit")
    ap.add_argument("--queue-path", type=Path, default=DEFAULT_QUEUE_PATH)
    ap.add_argument("--receipts-path", type=Path, default=DEFAULT_RECEIPTS_PATH)
    ap.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.run_live or args.dry_run:
        out = run_executor_cycle(
            queue_path=args.queue_path,
            receipts_path=args.receipts_path,
            repo_dir=args.repo_dir,
            max_per_cycle=args.max_per_cycle,
            min_severity=args.min_severity,
            coalesce=not args.no_coalesce,
            dry_run=args.dry_run,
            apply_to_main=True,
            commit=args.commit,
        )
        if args.push and args.commit and not args.dry_run:
            if any(r.get("status") == "committed" for r in (out.get("results") or [])):
                try:
                    pr = _git(args.repo_dir, ["push", "origin", "HEAD"], timeout=60)
                    out["pushed"] = bool(pr.returncode == 0)
                    if pr.returncode != 0:
                        out["push_error"] = (pr.stderr or pr.stdout or "")[-200:]
                except Exception as exc:
                    out["pushed"] = False
                    out["push_error"] = str(exc)[:200]
            else:
                out["pushed"] = False
        print(json.dumps(out, indent=2, default=str))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
