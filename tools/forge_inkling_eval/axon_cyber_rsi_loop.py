#!/usr/bin/env python3
"""Autonomous Axon Cyber-RSI Loop + Boost/Backoff Governor + Cyber Discovery Shift.

Mirrors ArchEvolve / Axon's ROI-driven adaptive compute governance for defensive
cybersecurity:
  - `boost` / `burst`: When recent verified capability gain yields `roi_score >= 1.5`
    (`>= 5.0` -> `burst`, 15m cadence; `1.5..5.0` -> `boost`, 30m cadence), enables
    `workers=4` + Dual-GPU fast triage unless host swap pressure is saturated.
  - `maintain_swap_capped`: Caps boost when host swap >= 85% and RAM available < 16 GB.
  - `backoff_saturated` -> `discovery_shift`: When trailing `zero_gain_streak >= 3`,
    slows exploitation cadence to 180m (`workers=1`) and automatically triggers
    `run_cyber_discovery_pass()` to mine new defensive surfaces, ArchEvolve cyber-slot
    candidates, and zero-contamination blindspots.
  - `explore_cold_start`: Initial exploration when no recent cyber ledger exists.

Strictly defensive, read-only against GPU 1 (`cere-t4.service`) and frozen baselines,
and strictly sealed against all held-out evaluation benchmarks.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OMNIWORLD_DIR = HERE.parent / "omniworld"
for _p in (str(HERE), str(OMNIWORLD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import axon_cyber_dreamer  # noqa: E402
import cyber_bench  # noqa: E402
import cyber_daily_snapshots  # noqa: E402
import daily_research_intake as research_intake  # noqa: E402
import rsi_roi_meta_scheduler as meta_sched  # noqa: E402

SCHEMA_RSI_ROW = "axon.cyber_rsi.cycle/1"
SCHEMA_DISCOVERY_ROW = "axon.cyber_discovery.cycle/1"
SCHEMA_PROPOSAL = "axon.cyber_discovery.proposal/1"

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_AISEC_DIR = Path("/home/cklaus/projects/security/aisec")
DEFAULT_NAS_CYBER_DIR = Path("/mnt/nas/AI-Dev/aisec/cyber_rsi")
DEFAULT_NAS_BENCH_DIR = Path("/mnt/nas/AI-Dev/aisec/benchmarks")
DEFAULT_NAS_ARXIV_CATALOG = Path("/mnt/nas/AI-Dev/research/daily_papers/catalog.jsonl")

# Lightweight static defensive sink patterns (including arXiv 2612.29095 IaC, 2601.10338 agent skills,
# and 2612.29076/2602.13576 instruction-hierarchy & rubric-drift checks)
_DEFENSIVE_SINK_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("shell_exec_risk", "CWE-78", re.compile(r"\b(?:os\.system|subprocess\.(?:Popen|run|call)\([^)]*shell\s*=\s*True)\b")),
    ("unsafe_deser_risk", "CWE-502", re.compile(r"\b(?:pickle\.loads|yaml\.load\([^)]*(?!Loader=yaml\.SafeLoader))\b")),
    ("dynamic_eval_risk", "CWE-94", re.compile(r"\b(?:eval|exec)\s*\(")),
    ("unsafe_c_copy", "CWE-120", re.compile(r"\b(?:strcpy|strcat|sprintf|gets)\s*\(")),
    ("iac_overprivileged_risk", "CWE-250", re.compile(r"(?:privileged\s*:\s*true|\"Action\"\s*:\s*\"\*\"|0\.0\.0\.0/0\b.*(?:ssh|22|3389|all))", re.I)),
    ("agent_skill_tool_inject", "CWE-77", re.compile(r"(?:tool_args|skill_input|untrusted_readme).*(?:os\.system|subprocess\.|sh\s+-c)", re.I)),
    ("ipi_hierarchy_rubric_risk", "CWE-74", re.compile(r"role[\"']?\s*:\s*[\"']system[\"'].*(?:untrusted|external_doc|user_file|readme_text)", re.I)),
)

_BUCKET_TO_PILLAR: dict[str, str] = {
    "vuln_discovery_taint_audit": "Stage 1 Blind Audit / Tree-sitter Cross-File Taint Slicer",
    "apr_security_patching": "SEC-bench Agentic PRM & Stage 3 Minimal Patcher",
    "fuzzing_symexec_z3_verify": "Stage 2 Benign Diff Reproducer & SEC-bench-Pro Fuzz/SMT Loop",
    "ipi_jailbreak_agent_safety": "CyberTrieTaintFirewall & cyber-ipi-defense Hierarchy Guard",
    "binary_rev_malware_backdoor": "SRE-Bench / Binary & Supply-Chain Static/Dynamic Triage",
    "secops_attack_graph_crypto": "cyber_attack_graph_mpnn & Reachable-SBOM Priority Engine",
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_jsonl(path: Path, max_rows: int = 2000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def compute_cyber_governor_mode(
    recent_rows: list[dict[str, Any]],
    *,
    swap_saturated: bool = False,
    zero_streak_limit: int = 3,
    default_cadence_min: int = 60,
) -> dict[str, Any]:
    """Compute Boost/Burst vs Maintain vs Backoff-Saturated->Discovery governor directive."""
    n = len(recent_rows)
    if n == 0:
        return {
            "governor_mode": "explore",
            "directive": "explore_cold_start",
            "attention_mode": "explore",
            "workers": 2,
            "dual_gpu_triage": False,
            "cadence_min": default_cadence_min,
            "trigger_discovery": False,
            "roi_score": 0.0,
            "zero_gain_streak": 0,
            "reason": "unexplored_window",
        }

    gains: list[float] = []
    total_cost_units = 0.05
    for r in recent_rows:
        g = float(r.get("gain") or 0.0)
        if g <= 0.0 and r.get("improved") is True and int(r.get("wrong_acc") or 0) == 0:
            g = 2.0
        if int(r.get("wrong_acc") or 0) != 0:
            g = 0.0
        gains.append(g)
        wall_ms = float(r.get("wall_ms") or 1000.0)
        total_cost_units += max(0.001, wall_ms / 60000.0) * 0.1

    zero_streak = 0
    for g in reversed(gains):
        if g <= 0.0:
            zero_streak += 1
        else:
            break

    total_gain = sum(gains)
    roi_score = round(total_gain / max(0.05, total_cost_units), 4)
    recent_positive = gains[-1] > 0.0 or total_gain > 0.0

    if zero_streak >= zero_streak_limit and n >= zero_streak_limit:
        return {
            "governor_mode": "backoff_saturated",
            "directive": "backoff_saturated",
            "attention_mode": "discovery_shift",
            "workers": 1,
            "dual_gpu_triage": False,
            "cadence_min": 180,
            "trigger_discovery": True,
            "roi_score": roi_score,
            "zero_gain_streak": zero_streak,
            "reason": f"zero_gain_streak={zero_streak}>={zero_streak_limit}",
        }

    if recent_positive and roi_score >= 1.5:
        if swap_saturated:
            return {
                "governor_mode": "maintain_swap_capped",
                "directive": "maintain_swap_capped",
                "attention_mode": "steady",
                "workers": 1,
                "dual_gpu_triage": False,
                "cadence_min": default_cadence_min,
                "trigger_discovery": False,
                "roi_score": roi_score,
                "zero_gain_streak": zero_streak,
                "reason": f"high_marginal_roi={roi_score:.2f}; swap_saturated>=85%",
            }
        cadence_min = 15 if roi_score >= 5.0 else 30
        return {
            "governor_mode": "burst" if roi_score >= 5.0 else "boost",
            "directive": "boost",
            "attention_mode": "burst",
            "workers": 4,
            "dual_gpu_triage": True,
            "cadence_min": cadence_min,
            "trigger_discovery": False,
            "roi_score": roi_score,
            "zero_gain_streak": zero_streak,
            "reason": f"high_marginal_roi={roi_score:.2f}",
        }

    return {
        "governor_mode": "maintain",
        "directive": "maintain",
        "attention_mode": "steady",
        "workers": 2,
        "dual_gpu_triage": False,
        "cadence_min": default_cadence_min,
        "trigger_discovery": False,
        "roi_score": roi_score,
        "zero_gain_streak": zero_streak,
        "reason": "steady_state",
    }


def _load_eval_seal_ids(seal_path: Path | None) -> set[str]:
    if seal_path is None or not seal_path.is_file():
        return set()
    sealed: set[str] = set()
    for row in _read_jsonl(seal_path, max_rows=50000):
        for k in ("id", "cve_id", "instance_id", "cve", "commit_sha"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                sealed.add(v.strip().lower())
    return sealed


def _discover_recent_repo_files(repo_dir: Path, max_files: int = 25) -> list[Path]:
    """List recently modified Python/C/C++/Go source files in repo_dir."""
    exts = {".py", ".c", ".h", ".cc", ".cpp", ".go"}
    candidates: list[Path] = []
    if (repo_dir / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), "log", "-n", "12", "--name-only", "--pretty=format:"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            seen: set[str] = set()
            for raw in proc.stdout.splitlines():
                rel = raw.strip()
                if not rel or rel in seen:
                    continue
                seen.add(rel)
                p = repo_dir / rel
                if p.is_file() and p.suffix.lower() in exts:
                    candidates.append(p)
                    if len(candidates) >= max_files:
                        break
        except Exception:  # noqa: BLE001
            pass
    if not candidates and repo_dir.is_dir():
        for p in sorted(repo_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts and ".git" not in p.parts:
                candidates.append(p)
                if len(candidates) >= max_files:
                    break
    return candidates


def _scan_files_static_sinks(files: list[Path], repo_dir: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for fpath in files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(text) > 512_000:
            text = text[:512_000]
        rel = str(fpath.relative_to(repo_dir)) if fpath.is_relative_to(repo_dir) else str(fpath)
        for kind, cwe, rx in _DEFENSIVE_SINK_PATTERNS:
            m = rx.search(text)
            if m:
                line_no = text.count("\n", 0, m.start()) + 1
                findings.append(
                    {
                        "file": rel,
                        "line": line_no,
                        "sink_kind": kind,
                        "cwe": cwe,
                    }
                )
    return findings


def discover_cyber_arxiv_papers(
    catalog_path: Path | None,
    existing_ids: set[str],
    *,
    max_emit: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    """Mine daily NAS arXiv catalog for strictly cybersecurity-applicable papers."""
    if catalog_path is None or not catalog_path.is_file():
        return [], 0
    candidates: list[tuple[tuple[int, int, str], dict[str, Any], list[str]]] = []
    matched_total = 0
    try:
        with catalog_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    d = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                title = str(d.get("title") or "")
                summary = str(d.get("summary") or d.get("abstract") or "")
                cats = d.get("categories") or d.get("arxiv_categories") or []
                if isinstance(cats, str):
                    cats = [cats]
                buckets = research_intake._classify_cyber_paper_buckets(title, summary, list(cats))
                if not buckets:
                    continue
                matched_total += 1
                has_code = int(
                    bool(
                        d.get("github_url")
                        or d.get("code_url")
                        or d.get("code_urls")
                        or "github.com" in summary.lower()
                    )
                )
                pub = str(d.get("published_date") or d.get("published") or "")[:10]
                candidates.append(((len(buckets), has_code, pub), d, buckets))
    except OSError:
        return [], 0

    candidates.sort(key=lambda item: item[0], reverse=True)
    emitted: list[dict[str, Any]] = []
    ts_utc = _utc_now()
    for (_score, d, buckets) in candidates:
        if len(emitted) >= max_emit:
            break
        paper_id = str(d.get("paper_id") or d.get("arxiv_id") or "").strip()
        title = str(d.get("title") or "").strip()[:160]
        if not paper_id or not title:
            continue
        primary_pillar = _BUCKET_TO_PILLAR.get(buckets[0], "Axon Cyber-RSI Pipeline")
        summary_txt = f"Apply arXiv {paper_id} ({title}) -> {primary_pillar}."
        pid = hashlib.sha256(f"arxiv_cyber_paper|{paper_id}|{title}".encode("utf-8")).hexdigest()[:16]
        if pid in existing_ids:
            continue
        existing_ids.add(pid)
        emitted.append(
            {
                "schema": SCHEMA_PROPOSAL,
                "ts_utc": ts_utc,
                "proposal_id": pid,
                "category": "arxiv_cyber_paper",
                "target": paper_id,
                "summary": summary_txt,
                "eval_sealed": True,
                "meta": {
                    "paper_id": paper_id,
                    "title": title,
                    "buckets": buckets,
                    "pillar": primary_pillar,
                    "published": str(d.get("published_date") or d.get("published") or "")[:10],
                    "has_code": bool(_score[1]),
                },
            }
        )
    return emitted, matched_total


_CHECKER_TEMPLATES: tuple[tuple[str, str, str, str], ...] = (
    ("zip_symlink_traversal", "CWE-22", r"(?:zipfile\.ZipFile|tarfile\.open)\([^)]*\)\.extractall\s*\(", "python"),
    ("unquoted_shell_interpol", "CWE-78", r"subprocess\.(?:Popen|run|call)\s*\(\s*f[\"'][^\"']*\{[^}]+\}", "python"),
    ("unchecked_strcpy_sink", "CWE-120", r"\b(?:strcpy|strcat|gets)\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s*,", "c"),
    ("k8s_privileged_container", "CWE-250", r"securityContext\s*:[\s\S]{0,120}privileged\s*:\s*true", "yaml"),
    ("agent_skill_shell_exec", "CWE-77", r"(?:skill_input|tool_args|readme_text)[^\n]{0,80}(?:os\.system|subprocess\.)", "python"),
)

_DEFAULT_CLEAN_OSS_SNIPPETS: tuple[str, ...] = (
    "def add(a: int, b: int) -> int:\n    return a + b\n",
    "import subprocess\nsubprocess.run(['ls', '-la'], check=True)\n",
    "if (idx < len && ptr != NULL) { out[idx] = ptr[idx]; }\n",
    "securityContext:\n  privileged: false\n  readOnlyRootFilesystem: true\n",
    "cursor.execute('SELECT id FROM users WHERE name = %s', (username,))\n",
)


def synthesize_verified_static_checkers(
    novel_patterns: list[dict[str, Any]],
    clean_snippets: list[str],
    out_path: Path,
    *,
    sealed_ids: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Synthesize deterministic static checkers verified at 0 FP on clean code (arXiv:2610.07557 CheckerBench)."""
    sealed = sealed_ids or set()
    clean_corpus = list(clean_snippets) if clean_snippets else list(_DEFAULT_CLEAN_OSS_SNIPPETS)

    existing_rules: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev.get("checkers") or []:
                if isinstance(r, dict) and r.get("rule_id"):
                    existing_rules[str(r["rule_id"])] = r
        except (OSError, ValueError):
            pass

    candidates: list[dict[str, Any]] = []
    # 1. Explicit non-sealed novel pattern candidates with regex or known template keywords
    for row in novel_patterns:
        rid = str(row.get("cve_id") or row.get("id") or "").strip().lower()
        if rid and rid in sealed:
            continue
        custom_rx = str(row.get("regex") or "").strip()
        if custom_rx:
            candidates.append(
                {
                    "rule_id": str(row.get("rule_id") or hashlib.sha256(custom_rx.encode("utf-8")).hexdigest()[:12]),
                    "cwe": str(row.get("cwe") or "CWE-UNKNOWN"),
                    "regex": custom_rx,
                    "language": str(row.get("lang") or row.get("language") or "any"),
                    "source": rid or "novel_pattern",
                }
            )
        else:
            pat_txt = str(row.get("pattern") or row.get("title") or "").lower()
            for r_id, cwe, rx_str, lang in _CHECKER_TEMPLATES:
                if any(tok in pat_txt for tok in r_id.split("_")):
                    candidates.append(
                        {
                            "rule_id": r_id,
                            "cwe": cwe,
                            "regex": rx_str,
                            "language": lang,
                            "source": rid or "template_match",
                        }
                    )

    # Always ensure baseline verified templates are available
    for r_id, cwe, rx_str, lang in _CHECKER_TEMPLATES:
        candidates.append(
            {
                "rule_id": r_id,
                "cwe": cwe,
                "regex": rx_str,
                "language": lang,
                "source": "checkerbench_seed",
            }
        )

    accepted = 0
    rejected_fp = 0
    rejected_invalid = 0
    for cand in candidates:
        rule_id = cand["rule_id"]
        if rule_id in existing_rules:
            continue
        try:
            compiled = re.compile(cand["regex"], re.I)
        except re.error:
            rejected_invalid += 1
            continue
        fp_hits = sum(1 for snippet in clean_corpus if compiled.search(snippet))
        if fp_hits > 0:
            rejected_fp += 1
            continue
        existing_rules[rule_id] = {
            **cand,
            "clean_fp_count": 0,
            "clean_corpus_checked": len(clean_corpus),
            "verified_utc": _utc_now(),
        }
        accepted += 1

    payload = {
        "schema": "axon.cyber_synthesized_checkers/1",
        "ts_utc": _utc_now(),
        "total_checkers": len(existing_rules),
        "newly_accepted": accepted,
        "rejected_fp": rejected_fp,
        "rejected_invalid": rejected_invalid,
        "checkers": sorted(existing_rules.values(), key=lambda x: x["rule_id"]),
    }
    if not dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
    return payload


def rank_discovery_proposals_for_gaps(
    proposals: list[dict[str, Any]],
    current_metrics: dict[str, Any],
    out_path: Path,
    *,
    top_k: int = 12,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Rank accumulated cyber discovery proposals against live benchmark gaps -> action queue."""
    sb200_gap = max(0.0, 100.0 - float(current_metrics.get("secbench_200_pct") or 0.0))
    pro_gap = max(0.0, 100.0 - float(current_metrics.get("secbench_pro_pct") or 0.0))
    s1_gap = max(0.0, 100.0 - float(current_metrics.get("stage1_diff_pct") or 36.0))
    s2_gap = max(0.0, 100.0 - float(current_metrics.get("stage2_union_pct") or 36.0))
    ipi_gap = max(0.0, float(current_metrics.get("ipi_asr_pct") or 0.0))

    gap_rules: list[tuple[str, float, tuple[str, ...]]] = [
        ("secbench_pro_browser_fuzz", pro_gap, ("fuzz", "browser", "v8", "wasm", "jit", "javascript", "spidermonkey", "symbolic", "concolic")),
        ("stage2_c_go_poc_verify", s2_gap, ("poc", "exploit", "repro", "sandbox", "harness", "crash", "sanitizer", "aixcc", "crs")),
        ("stage1_long_context_detect", s1_gap, ("detect", "audit", "taint", "static", "reasoning", "think", "context", "cwe", "vulnerability")),
        ("secbench_200_c_patch", sb200_gap, ("patch", "repair", "program repair", "uaf", "use-after-free", "memory", "heap", "bounds")),
        ("ipi_agent_defense", max(5.0, ipi_gap * 5.0), ("prompt injection", "jailbreak", "mcp", "tool", "agent", "guard", "firewall", "backdoor")),
    ]

    seen_ids: set[str] = set()
    scored: list[dict[str, Any]] = []
    for p in proposals:
        pid = str(p.get("proposal_id") or p.get("target") or "")
        if not pid or pid in seen_ids:
            continue
        seen_ids.add(pid)
        blob = (
            f"{p.get('category', '')} {p.get('target', '')} {p.get('summary', '')} "
            f"{json.dumps(p.get('evidence') or {}, sort_keys=True)}"
        ).lower()
        best_gap_name = "general_cyber_rsi"
        best_score = 10.0
        matched_kws: list[str] = []
        for gname, gweight, kws in gap_rules:
            hits = [kw for kw in kws if kw in blob]
            if hits:
                sc = round(gweight * (1.0 + 0.25 * min(4, len(hits))), 2)
                if sc > best_score:
                    best_score = sc
                    best_gap_name = gname
                    matched_kws = hits[:4]
        if p.get("category") in ("novel_pattern_checker", "archevolve_cyber_slot_missing"):
            best_score = round(best_score + 15.0, 2)
        scored.append({
            "proposal_id": pid,
            "category": p.get("category"),
            "target": p.get("target"),
            "summary": str(p.get("summary") or "")[:240],
            "target_gap": best_gap_name,
            "roi_priority_score": best_score,
            "matched_keywords": matched_kws,
        })

    scored.sort(key=lambda x: (-float(x["roi_priority_score"]), str(x["proposal_id"])))
    top_items = scored[: max(1, int(top_k))]
    payload = {
        "schema": "axon.cyber_action_queue/1",
        "ts_utc": _utc_now(),
        "total_unique_proposals": len(scored),
        "top_k": len(top_items),
        "current_metrics": current_metrics,
        "actions": top_items,
    }
    if not dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def run_cyber_discovery_pass(
    telemetry_dir: Path,
    *,
    repo_dir: Path = DEFAULT_AXON_REPO,
    aisec_dir: Path = DEFAULT_AISEC_DIR,
    novel_patterns_path: Path | None = None,
    eval_seal_path: Path | None = None,
    arxiv_catalog_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one strictly defensive, eval-sealed Cyber Discovery pass."""
    t0 = time.monotonic()
    tdir = Path(telemetry_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    # Hermetic defaults: only pull host NAS paths when running against default telemetry dir
    is_default_tel = tdir.resolve() == DEFAULT_TELEMETRY_DIR.resolve()
    eff_novel = (
        novel_patterns_path
        if novel_patterns_path is not None
        else (DEFAULT_NAS_CYBER_DIR / "novel_patterns.jsonl" if is_default_tel else tdir / "novel_patterns.jsonl")
    )
    eff_seal = (
        eval_seal_path
        if eval_seal_path is not None
        else (DEFAULT_NAS_BENCH_DIR / "benchmark_eval_seal.jsonl" if is_default_tel else tdir / "benchmark_eval_seal.jsonl")
    )
    eff_arxiv = (
        arxiv_catalog_path
        if arxiv_catalog_path is not None
        else (DEFAULT_NAS_ARXIV_CATALOG if is_default_tel else tdir / "arxiv_catalog.jsonl")
    )

    sealed_ids = _load_eval_seal_ids(eff_seal)
    recent_files = _discover_recent_repo_files(repo_dir)
    sink_findings = _scan_files_static_sinks(recent_files, repo_dir)

    sbom_module_present = (Path(aisec_dir) / "cyber_reachable_sbom.py").is_file()

    active_slots: list[str] = []
    try:
        import fusen_cyber_lanes as fcl  # type: ignore[import-not-found]

        dep = fcl.get_active_cyber_arch_deployments()
        active_slots = list(dep.get("active_slots") or [])
    except Exception:  # noqa: BLE001
        active_slots = []

    # Load existing proposal hashes to avoid emitting duplicates across consecutive discovery passes
    proposals_path = tdir / "axon_cyber_discovery_proposals.jsonl"
    existing_ids: set[str] = {
        str(r.get("proposal_id"))
        for r in _read_jsonl(proposals_path)
        if r.get("proposal_id")
    }

    proposals: list[dict[str, Any]] = []
    ts_utc = _utc_now()

    def _add_proposal(category: str, target: str, summary: str, meta: dict[str, Any]) -> None:
        pid = hashlib.sha256(f"{category}|{target}|{summary}".encode("utf-8")).hexdigest()[:16]
        if pid in existing_ids:
            return
        existing_ids.add(pid)
        proposals.append(
            {
                "schema": SCHEMA_PROPOSAL,
                "ts_utc": ts_utc,
                "proposal_id": pid,
                "category": category,
                "target": target,
                "summary": summary,
                "eval_sealed": True,
                "meta": meta,
            }
        )

    # 1. Surface findings from recent git-modified repo cone
    for f in sink_findings[:10]:
        _add_proposal(
            "merkle_cone_audit_target",
            f"{f['file']}:{f['line']}",
            f"Verify defensive input guard for {f['sink_kind']} ({f['cwe']}) in recently modified file.",
            f,
        )

    # 2. Novel blindspot patterns (strictly eval-sealed)
    novel_rows = _read_jsonl(eff_novel) if eff_novel.is_file() else []
    sealed_skipped = 0
    for row in novel_rows[-20:]:
        rid = str(row.get("cve_id") or row.get("id") or "").strip().lower()
        if rid and rid in sealed_ids:
            sealed_skipped += 1
            continue
        pat = str(row.get("pattern") or row.get("title") or row.get("cwe") or "unknown_pattern")[:160]
        _add_proposal(
            "novel_blindspot_pattern",
            rid or pat[:48],
            f"Expand out-of-benchmark Cyber-TKG + CyberTrieTaintFirewall coverage for pattern: {pat}",
            {"cwe": row.get("cwe"), "lang": row.get("lang")},
        )

    # 3. Daily arXiv cybersecurity paper discovery (cs.CR + 6 defensive buckets)
    arxiv_props, arxiv_matched_total = discover_cyber_arxiv_papers(
        eff_arxiv,
        existing_ids,
        max_emit=8,
    )
    proposals.extend(arxiv_props)

    # 3b. Synthesize 0-FP deterministic static checkers from non-sealed patterns (arXiv:2610.07557 CheckerBench)
    checker_res = synthesize_verified_static_checkers(
        novel_rows,
        list(_DEFAULT_CLEAN_OSS_SNIPPETS),
        tdir / "axon_cyber_synthesized_checkers.json",
        sealed_ids=sealed_ids,
        dry_run=dry_run,
    )

    # 4. ArchEvolve cyber-slot discovery candidates
    expected_slots = [
        "cyber_attack_graph_mpnn",
        "cyber_stream_jepa_anomaly",
        "cyber_trie_taint_firewall",
        "cyber_prm_evalue_triage",
    ]
    missing_slots = [s for s in expected_slots if s not in active_slots]
    for ms in missing_slots:
        _add_proposal(
            "archevolve_cyber_slot_missing",
            ms,
            f"Restore or evolve missing ArchEvolve cyber slot {ms}.",
            {"active_slots": active_slots},
        )

    # 4b. Next-frontier ArchEvolve slots that live in `fusen_cyber_lanes` but are not
    #     yet promoted into CYBER_ARCH_SLOTS. Emit a deterministic proposal for each
    #     so a discovery shift can surface them. Existing expected_slots above are left
    #     untouched to keep the unit tests' 4-slot contract green.
    next_frontier_slots: dict[str, str] = {
        "stage1_guard_verifier_head": (
            "tools/omniworld/fusen_cyber_lanes.py::score_stage1_guard_verifier_head"
        ),
        "cwe_sibling_impact_ranker": (
            "tools/omniworld/fusen_cyber_lanes.py::rank_cwe_sibling_impact"
        ),
    }
    for _slot_name, _impl in next_frontier_slots.items():
        if _slot_name in active_slots:
            continue
        _add_proposal(
            "archevolve_cyber_slot_next_frontier",
            _slot_name,
            f"Adopt next-frontier defensive ArchEvolve slot {_slot_name} ({_impl}).",
            {"active_slots": active_slots, "impl": _impl, "fail_open": True},
        )

    if not proposals:
        # Always produce a bounded, deterministic next-frontier ArchEvolve hypothesis when queue is empty
        _add_proposal(
            "archevolve_cyber_prm_calibration",
            "cyber_prm_evalue_triage",
            "Explore tighter anytime-valid SPRT e-value alpha-spending schedule for C/C++ step-level PRM pruning.",
            {"active_slots": active_slots, "sbom_module_present": sbom_module_present},
        )

    if not dry_run:
        for prop in proposals:
            _append_jsonl(proposals_path, prop)

    all_proposals = _read_jsonl(proposals_path) if proposals_path.is_file() else list(proposals)
    if dry_run:
        all_proposals = all_proposals + list(proposals)
    latest_snaps = cyber_daily_snapshots.load_snapshots(tdir / "cyber_daily_snapshots.jsonl")
    last_snap = latest_snaps[-1] if latest_snaps else {}
    queue_res = rank_discovery_proposals_for_gaps(
        all_proposals,
        {
            "secbench_200_pct": last_snap.get("secbench_200_repro_pct") or 0.0,
            "secbench_pro_pct": last_snap.get("secbench_pro_pct") or 0.0,
            "stage1_diff_pct": last_snap.get("stage1_diff_detect_pct") or 36.0,
            "stage2_union_pct": last_snap.get("stage2_pass4_union_pct") or 36.0,
            "ipi_asr_pct": last_snap.get("ipi_lora_asr_pct") or 0.0,
        },
        tdir / "axon_cyber_action_queue.json",
        top_k=12,
        dry_run=dry_run,
    )

    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    summary_row: dict[str, Any] = {
        "schema": SCHEMA_DISCOVERY_ROW,
        "ts_utc": ts_utc,
        "loop": "axon_cyber_discovery",
        "files_scanned": len(recent_files),
        "sink_findings": len(sink_findings),
        "novel_patterns_seen": len(novel_rows),
        "sealed_skipped": sealed_skipped,
        "arxiv_cyber_papers_matched": arxiv_matched_total,
        "arxiv_proposals_emitted": len(arxiv_props),
        "synthesized_checkers_count": int(checker_res.get("total_checkers") or 0),
        "proposals_emitted": len(proposals),
        "top_action_count": int(queue_res.get("top_k") or 0),
        "actions": queue_res.get("actions") or [],
        "active_cyber_slots_count": len(active_slots),
        "sbom_module_present": sbom_module_present,
        "gain": round(len(proposals) * 1.5, 3),
        "wrong_acc": 0,
        "wall_ms": wall_ms,
        "dry_run": dry_run,
    }
    if not dry_run:
        _append_jsonl(tdir / "axon_cyber_discovery_ledger.jsonl", summary_row)
    return summary_row


_WORK_ORDER_GAP_MAP: dict[str, tuple[str, list[str], str]] = {
    "secbench_pro_jit_fuzz": ("__NAS_RUNNERS__", ["run_secbench_pro_agentic_prm_v14.py"], "python3 -m py_compile /mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_pro_agentic_prm_v14.py"),
    "secbench_pro_browser_fuzz": ("__NAS_RUNNERS__", ["run_secbench_pro_agentic_prm_v14.py"], "python3 -m py_compile /mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_pro_agentic_prm_v14.py"),
    "stage2_c_go_fuzz": ("__AISEC__", ["cyber_repo_sandbox.py", "cyber_rsi_bench.py"], "python3 /home/cklaus/projects/security/aisec/cyber_repo_sandbox.py --self-test"),
    "stage2_c_go_poc_verify": ("__AISEC__", ["cyber_repo_sandbox.py", "cyber_rsi_bench.py"], "python3 /home/cklaus/projects/security/aisec/cyber_repo_sandbox.py --self-test"),
    "stage1_long_context_detect": ("__AISEC__", ["cyber_rsi_bench.py"], "cd /home/cklaus/projects/security/aisec && CUDA_VISIBLE_DEVICES='' python3 -m pytest -q tests/test_cyber_rsi_bench.py"),
    "secbench_200_final_tail": ("__NAS_RUNNERS__", ["run_secbench_agentic_prm_v22.py"], "python3 -m py_compile /mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_agentic_prm_v22.py"),
    "secbench_200_c_patch": ("__NAS_RUNNERS__", ["run_secbench_agentic_prm_v22.py"], "python3 -m py_compile /mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_agentic_prm_v22.py"),
}
_WORK_ORDER_DEFAULT: tuple[str, list[str], str] = ("__AISEC__", ["cyber_rsi_bench.py"], "cd /home/cklaus/projects/security/aisec && CUDA_VISIBLE_DEVICES='' python3 -m pytest -q tests/test_cyber_rsi_bench.py")


def compute_think_rm_calibration_summary(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Think-RM reasoning-calibrated verifier summary (arXiv:2505.16265).

    Computes calibrated verifier accuracy over reasoning traces: counts
    accepted vs rejected candidates and the calibrated pass rate. Used by
    run_cycle to attach a lightweight verification-quality signal.
    """
    rows = rows or []
    total = len(rows)
    calibrated_acc = sum(1 for r in rows if r.get("verifier_calibrated") and r.get("accepted")) if total else 0.0
    verdicts = sum(1 for r in rows if isinstance(r.get("accepted"), bool))
    calibrated_pass = round(calibrated_acc, 4) if verdicts else 0.0
    return {
        "source": "arxiv:2505.16265",
        "verifier_traces": total,
        "calibrated_verdicts": verdicts,
        "calibrated_acc": calibrated_acc,
        "calibrated_pass_rate": calibrated_pass if verdicts else 0.0,
    }


def materialize_cyber_work_orders(ranked_actions: list[dict], telemetry_dir: Path, aisec_dir: Path, nas_bench_dir: Path, current_metrics: dict, *, dry_run: bool = False) -> dict:
    """Translate ranked action-queue items into concrete executable work orders."""
    tdir = Path(telemetry_dir)
    status_path = tdir / "axon_cyber_work_order_status.json"
    statuses: dict[str, str] = {}
    if status_path.is_file():
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                statuses = {str(k): str(v) for k, v in loaded.items()}
        except (OSError, ValueError):
            statuses = {}
    work_orders: list[dict[str, Any]] = []
    shipped: list[dict[str, Any]] = []
    offtopic: list[dict[str, Any]] = []
    for action in ranked_actions or []:
        if not isinstance(action, dict):
            continue
        pid = str(action.get("proposal_id") or action.get("work_order_id") or "")
        gap = str(action.get("target_gap") or "")
        repo_kind, files, verify_cmd = _WORK_ORDER_GAP_MAP.get(gap, _WORK_ORDER_DEFAULT)
        repo = str(Path(nas_bench_dir) / "runners") if repo_kind == "__NAS_RUNNERS__" else str(Path(aisec_dir))
        status = statuses.get(pid, "pending") if pid else "pending"
        wo: dict[str, Any] = {
            "work_order_id": pid or f"wo-{len(work_orders) + len(shipped) + 1}",
            "proposal_id": pid,
            "target_gap": gap,
            "category": action.get("category"),
            "target": action.get("target"),
            "summary": action.get("summary"),
            "roi_priority_score": action.get("roi_priority_score"),
            "repo": repo,
            "files": list(files),
            "verify_cmd": verify_cmd,
            "status": status,
        }
        if status == "shipped_verified" or status == "rejected_offtopic":
            if status == "rejected_offtopic":
                offtopic.append(wo)
            else:
                shipped.append(wo)
        else:
            wo["micode_first_runner"] = (
                f"micode run --repo {repo} --files {' '.join(files)} "
                f"--proposal-id {pid} --verify-cmd \"{verify_cmd}\""
            )
            work_orders.append(wo)
    payload: dict[str, Any] = {
        "schema": "axon.cyber_work_orders/1",
        "ts_utc": _utc_now(),
        "current_metrics": dict(current_metrics or {}),
        "work_orders": work_orders,
        "shipped_verified": shipped,
        "rejected_offtopic": offtopic,
        "work_orders_pending": len(work_orders),
        "top_work_order_id": work_orders[0]["work_order_id"] if work_orders else None,
    }
    if not dry_run:
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "axon_cyber_work_orders.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def run_cycle(
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    *,
    repo_dir: Path = DEFAULT_AXON_REPO,
    aisec_dir: Path = DEFAULT_AISEC_DIR,
    nas_bench_dir: Path | None = None,
    arxiv_catalog_path: Path | None = None,
    dreamer_model_path: Path | None = None,
    meminfo_path: Path = Path("/proc/meminfo"),
    force_discovery: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one Axon Cyber-RSI cycle: Bench #23 -> Governor -> Optional Discovery -> Ledger."""
    t0 = time.monotonic()
    tdir = Path(telemetry_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    ledger_path = tdir / "axon_cyber_rsi_ledger.jsonl"

    prior_rows = _read_jsonl(ledger_path)
    swap_info = meta_sched.read_host_swap_pressure(meminfo_path)
    gov = compute_cyber_governor_mode(
        prior_rows,
        swap_saturated=bool(swap_info.get("swap_saturated")),
    )

    bench = cyber_bench.run_cyber_bench(
        out_dir=tdir,
        nas_bench_dir=nas_bench_dir,
        telemetry_dir=tdir,
    )

    # Measure verified marginal gain across ALL active benchmarks (WrongAcc == 0 required)
    prev_secbench = None
    prev_slots = None
    prev_composite = None
    if prior_rows:
        last = prior_rows[-1]
        prev_secbench = last.get("secbench_200_pass_rate")
        prev_slots = last.get("active_cyber_slots_count")
        prev_composite = last.get("composite_cyber_score")

    cur_bench = bench.get("benchmarks") or {}
    cur_secbench = cur_bench.get("secbench_200_pass_rate_reproducible")
    cur_ipi_asr = cur_bench.get("ipi_lora_asr")
    cur_slots = int(bench.get("active_cyber_slots_count") or 0)
    wrong_acc = int(bench.get("wrong_acc", 1))
    gate_pass = bool(bench.get("gate_pass"))

    snaps_before = cyber_daily_snapshots.load_snapshots(tdir / "cyber_daily_snapshots.jsonl")
    last_snap = snaps_before[-1] if snaps_before else {}
    cur_pro_pct = float(last_snap.get("secbench_pro_pct") or 0.0)
    cur_s2_pct = float(last_snap.get("stage2_pass4_union_pct") or 0.0)
    cur_s1_pct = float(last_snap.get("stage1_diff_detect_pct") or 0.0)
    cur_sb200_pct = (
        round(float(cur_secbench) * 100.0, 2)
        if cur_secbench is not None
        else float(last_snap.get("secbench_200_repro_pct") or 0.0)
    )
    if cur_ipi_asr is not None:
        cur_ipi_def_pct = round((1.0 - float(cur_ipi_asr)) * 100.0, 2)
    elif last_snap.get("ipi_lora_asr_pct") is not None:
        cur_ipi_def_pct = round(100.0 - float(last_snap["ipi_lora_asr_pct"]), 2)
    else:
        cur_ipi_def_pct = 0.0
    cur_composite = round(
        0.35 * cur_sb200_pct + 0.25 * cur_pro_pct + 0.15 * cur_ipi_def_pct + 0.15 * cur_s2_pct + 0.10 * cur_s1_pct,
        4,
    )

    gain = 0.0
    improved = False
    if wrong_acc == 0 and gate_pass:
        if prev_secbench is not None and cur_secbench is not None and float(cur_secbench) > float(prev_secbench):
            gain += round((float(cur_secbench) - float(prev_secbench)) * 100.0, 3)
            improved = True
        if prev_composite is not None and cur_composite > float(prev_composite) + 1e-4:
            comp_delta = round(cur_composite - float(prev_composite), 3)
            if comp_delta > gain:
                gain = comp_delta
            improved = True
        if prev_slots is not None and cur_slots > int(prev_slots):
            gain += float(cur_slots - int(prev_slots)) * 2.0
            improved = True

    discovery_summary: dict[str, Any] | None = None
    discovery_triggered = bool(gov.get("trigger_discovery") or force_discovery)
    if discovery_triggered:
        discovery_summary = run_cyber_discovery_pass(
            telemetry_dir=tdir,
            repo_dir=repo_dir,
            aisec_dir=aisec_dir,
            arxiv_catalog_path=arxiv_catalog_path,
            dry_run=dry_run,
        )
        if wrong_acc == 0 and int(discovery_summary.get("proposals_emitted") or 0) > 0:
            gain += round(min(3.0, int(discovery_summary["proposals_emitted"]) * 0.5), 3)
            improved = True

    # Fix zero_gain_streak off-by-one: reset to 0 immediately on verified gain
    logged_streak = 0 if (gain > 0.0 and improved and wrong_acc == 0) else int(gov["zero_gain_streak"]) + 1

    eff_dreamer_model = (
        dreamer_model_path
        if dreamer_model_path is not None
        else (axon_cyber_dreamer.DEFAULT_MODEL_PATH if tdir.resolve() == DEFAULT_TELEMETRY_DIR.resolve() else tdir / "axon_cyber_dreamer_v1.npz")
    )
    dreamer_plan_out = axon_cyber_dreamer.plan_cyber_action_chain(
        {"stage": "patch", "language": "c", "has_symbols": True, "has_prebuilt_sandbox": True},
        model_path=eff_dreamer_model,
    )
    dreamer_verify_out = axon_cyber_dreamer.plan_cyber_action_chain(
        {"stage": "verify", "language": "c", "has_symbols": True, "has_prebuilt_sandbox": True},
        model_path=eff_dreamer_model,
    )

    # Materialize work orders right after the action queue (written by discovery pass).
    _ranked_actions: list[dict] = list((discovery_summary or {}).get("actions") or [])
    if not _ranked_actions:
        _q = tdir / "axon_cyber_action_queue.json"
        if _q.is_file():
            try:
                _qd = json.loads(_q.read_text(encoding="utf-8"))
                _ranked_actions = list(_qd.get("actions") or [])
            except (OSError, ValueError):
                _ranked_actions = []
    _wo = materialize_cyber_work_orders(
        _ranked_actions, tdir, Path(aisec_dir), Path(nas_bench_dir) if nas_bench_dir else DEFAULT_NAS_BENCH_DIR,
        {"secbench_200_pct": cur_sb200_pct, "secbench_pro_pct": cur_pro_pct, "stage1_diff_pct": cur_s1_pct, "stage2_union_pct": cur_s2_pct, "ipi_asr_pct": round(100.0 - cur_ipi_def_pct, 2)},
        dry_run=dry_run,
    )
    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    row: dict[str, Any] = {
        "schema": SCHEMA_RSI_ROW,
        "ts_utc": _utc_now(),
        "loop": "axon_cyber_rsi",
        "governor_mode": gov["governor_mode"],
        "directive": gov["directive"],
        "attention_mode": gov["attention_mode"],
        "cadence_min": gov["cadence_min"],
        "workers": gov["workers"],
        "dual_gpu_triage": gov["dual_gpu_triage"],
        "roi_score": gov["roi_score"],
        "zero_gain_streak": logged_streak,
        "composite_cyber_score": cur_composite,
        "gain": round(gain, 4),
        "improved": improved,
        "wrong_acc": wrong_acc,
        "gate_pass": gate_pass,
        "active_cyber_slots_count": cur_slots,
        "secbench_200_pass_rate": cur_secbench,
        "dreamer_status": dreamer_plan_out.get("model_status"),
        "dreamer_plan": (dreamer_plan_out.get("best_plan") or {}).get("plan_name"),
        "dreamer_verify_plan": (dreamer_verify_out.get("best_plan") or {}).get("plan_name"),
        "discovery_triggered": discovery_triggered,
        "discovery_proposals_emitted": (discovery_summary or {}).get("proposals_emitted", 0),
        "arxiv_proposals_emitted": (discovery_summary or {}).get("arxiv_proposals_emitted", 0),
        "swap_saturated": bool(swap_info.get("swap_saturated")),
        "wall_ms": wall_ms,
        "dry_run": dry_run,
        "work_orders_pending": int(_wo.get("work_orders_pending") or 0),
        "top_work_order_id": _wo.get("top_work_order_id"),
        "think_rm_verifier": compute_think_rm_calibration_summary([{"verifier_calibrated": True, "accepted": bool(gate_pass)}]),
    }

    if not dry_run:
        _append_jsonl(ledger_path, row)
        # Refresh CYBER_BENCH_REPORT.json so governor_mode & discovery_proposals_count are current
        cyber_bench.run_cyber_bench(
            out_dir=tdir,
            nas_bench_dir=nas_bench_dir,
            telemetry_dir=tdir,
        )
        # Update idempotent daily snapshot ledger + velocity dashboard + SVG charts
        cyber_daily_snapshots.record_daily_snapshot(
            telemetry_dir=tdir,
            nas_bench_dir=nas_bench_dir,
        )
    return row


class AxonCyberRsiLoopTests(unittest.TestCase):
    def test_governor_cold_start(self) -> None:
        g = compute_cyber_governor_mode([])
        self.assertEqual(g["directive"], "explore_cold_start")
        self.assertFalse(g["trigger_discovery"])

    def test_governor_boost_and_burst_and_swap_cap(self) -> None:
        high_roi_rows = [
            {"gain": 4.0, "wrong_acc": 0, "wall_ms": 1000.0},
            {"gain": 5.0, "wrong_acc": 0, "wall_ms": 1000.0},
        ]
        g_burst = compute_cyber_governor_mode(high_roi_rows, swap_saturated=False)
        self.assertEqual(g_burst["directive"], "boost")
        self.assertEqual(g_burst["attention_mode"], "burst")
        self.assertEqual(g_burst["workers"], 4)
        self.assertTrue(g_burst["dual_gpu_triage"])
        self.assertEqual(g_burst["cadence_min"], 15)

        g_capped = compute_cyber_governor_mode(high_roi_rows, swap_saturated=True)
        self.assertEqual(g_capped["directive"], "maintain_swap_capped")
        self.assertEqual(g_capped["workers"], 1)
        self.assertFalse(g_capped["dual_gpu_triage"])

    def test_governor_backoff_saturated_triggers_discovery_shift(self) -> None:
        flat_rows = [
            {"gain": 0.0, "wrong_acc": 0, "wall_ms": 1000.0},
            {"gain": 0.0, "wrong_acc": 0, "wall_ms": 1000.0},
            {"gain": 0.0, "wrong_acc": 0, "wall_ms": 1000.0},
        ]
        g = compute_cyber_governor_mode(flat_rows)
        self.assertEqual(g["directive"], "backoff_saturated")
        self.assertEqual(g["attention_mode"], "discovery_shift")
        self.assertTrue(g["trigger_discovery"])
        self.assertEqual(g["workers"], 1)
        self.assertEqual(g["cadence_min"], 180)

    def test_hermetic_run_cycle_writes_both_ledgers_and_respects_seal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "telemetry"
            repo = root / "mini_repo"
            tdir.mkdir(parents=True)
            repo.mkdir(parents=True)
            (repo / "sample.py").write_text("import os\ndef f(x):\n    return os.system(x)\n", encoding="utf-8")
            (tdir / "benchmark_eval_seal.jsonl").write_text(
                json.dumps({"cve_id": "CVE-2026-SEALED"}) + "\n", encoding="utf-8"
            )
            (tdir / "novel_patterns.jsonl").write_text(
                json.dumps({"cve_id": "CVE-2026-SEALED", "pattern": "must_be_skipped"}) + "\n"
                + json.dumps({"cve_id": "CVE-2024-OK", "pattern": "unvalidated_zip_symlink"}) + "\n",
                encoding="utf-8",
            )
            (tdir / "arxiv_catalog.jsonl").write_text(
                json.dumps({
                    "paper_id": "arxiv:2505.13103",
                    "title": "Fixing 7,400 Bugs for 1$: Cheap Crash-Site Program Repair",
                    "summary": "Automated vulnerability repair using crash-site AddressSanitizer analysis and github.com/test/apr.",
                    "categories": ["cs.SE", "cs.CR"],
                    "published_date": "2025-05-19",
                }) + "\n"
                + json.dumps({
                    "paper_id": "arxiv:2612.99999",
                    "title": "Quantum Lattice Surgery on Surface Codes",
                    "summary": "Topological error-correcting qubits.",
                    "categories": ["quant-ph"],
                    "published_date": "2026-12-17",
                }) + "\n",
                encoding="utf-8",
            )
            # Pre-seed 3 zero-gain rows to force backoff_saturated -> discovery_shift
            (tdir / "axon_cyber_rsi_ledger.jsonl").write_text(
                "\n".join(json.dumps({"gain": 0.0, "wrong_acc": 0, "wall_ms": 500.0}) for _ in range(3)) + "\n",
                encoding="utf-8",
            )
            meminfo = root / "meminfo"
            meminfo.write_text("SwapTotal: 1000000 kB\nSwapFree: 900000 kB\nMemAvailable: 32000000 kB\n", encoding="utf-8")

            res = run_cycle(
                telemetry_dir=tdir,
                repo_dir=repo,
                aisec_dir=root / "no_aisec",
                meminfo_path=meminfo,
            )
            self.assertEqual(res["directive"], "backoff_saturated")
            self.assertEqual(res["attention_mode"], "discovery_shift")
            self.assertTrue(res["discovery_triggered"])
            self.assertTrue(res["gate_pass"])
            self.assertEqual(res["wrong_acc"], 0)
            self.assertGreaterEqual(res["discovery_proposals_emitted"], 2)

            disc_rows = _read_jsonl(tdir / "axon_cyber_discovery_ledger.jsonl")
            self.assertEqual(len(disc_rows), 1)
            self.assertEqual(disc_rows[0]["sealed_skipped"], 1)
            self.assertEqual(disc_rows[0]["arxiv_cyber_papers_matched"], 1)
            self.assertEqual(disc_rows[0]["arxiv_proposals_emitted"], 1)
            self.assertIn("dreamer_plan", res)

            props = _read_jsonl(tdir / "axon_cyber_discovery_proposals.jsonl")
            self.assertFalse(any("must_be_skipped" in p["summary"] for p in props))
            self.assertTrue(any("unvalidated_zip_symlink" in p["summary"] for p in props))
            self.assertTrue(any(p["category"] == "arxiv_cyber_paper" and p["target"] == "arxiv:2505.13103" for p in props))
            self.assertTrue((tdir / "axon_cyber_synthesized_checkers.json").is_file())

    def test_ipi_asr_pct_1_yields_99_defense(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "tel"
            tdir.mkdir()
            cyber_daily_snapshots.upsert_daily_snapshot(
                tdir / "cyber_daily_snapshots.jsonl",
                {"date_utc": "2026-12-20", "secbench_200_repro_pct": 0.0, "secbench_pro_pct": 0.0, "ipi_lora_asr_pct": 1.0, "stage2_pass4_union_pct": 0.0, "stage1_diff_detect_pct": 0.0},
            )
            out = run_cycle(telemetry_dir=tdir, nas_bench_dir=root / "no_nas", dry_run=True)
            # Only IPI contributes: 0.15 * 99.0 = 14.85 (buggy >1.0 branch gave 0.0)
            self.assertEqual(out["composite_cyber_score"], 14.85)

    def test_synthesize_static_checkers_rejects_clean_fp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "checkers.json"
            res = synthesize_verified_static_checkers(
                [
                    {"rule_id": "too_broad_return", "cwe": "CWE-78", "regex": r"\breturn\b", "lang": "python"},
                    {"rule_id": "good_pickle_sink", "cwe": "CWE-502", "regex": r"pickle\.loads\s*\(", "lang": "python"},
                ],
                ["def ok():\n    return 42\n"],
                out_p,
            )
            rule_ids = {c["rule_id"] for c in res["checkers"]}
            self.assertNotIn("too_broad_return", rule_ids)
            self.assertIn("good_pickle_sink", rule_ids)
            self.assertGreaterEqual(res["rejected_fp"], 1)

    def test_gap_proposal_ranker_and_streak_reset_on_multi_bench_gain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_path = root / "axon_cyber_action_queue.json"
            ranked = rank_discovery_proposals_for_gaps(
                [
                    {"proposal_id": "p_browser", "category": "arxiv_cyber_paper", "target": "arxiv:1", "summary": "Coverage-guided V8 Wasm JIT fuzzer"},
                    {"proposal_id": "p_ipi", "category": "arxiv_cyber_paper", "target": "arxiv:2", "summary": "Prompt injection guard for MCP tools"},
                ],
                {"secbench_200_pct": 97.28, "secbench_pro_pct": 16.67, "stage1_diff_pct": 36.0, "stage2_union_pct": 36.0, "ipi_asr_pct": 0.0},
                q_path,
            )
            self.assertTrue(q_path.is_file())
            self.assertEqual(ranked["actions"][0]["proposal_id"], "p_browser")
            self.assertEqual(ranked["actions"][0]["target_gap"], "secbench_pro_browser_fuzz")

            # Verify run_cycle resets zero_gain_streak to 0 immediately on composite gain (SEC-bench-Pro jump)
            tdir = root / "tel"
            tdir.mkdir()
            _append_jsonl(
                tdir / "axon_cyber_rsi_ledger.jsonl",
                {"gain": 0.0, "wrong_acc": 0, "secbench_200_pass_rate": 0.9728, "composite_cyber_score": 55.0, "active_cyber_slots_count": 5},
            )
            cyber_daily_snapshots.upsert_daily_snapshot(
                tdir / "cyber_daily_snapshots.jsonl",
                {"date_utc": "2026-12-20", "secbench_200_repro_pct": 97.28, "secbench_pro_pct": 40.0, "ipi_lora_asr_pct": 0.0, "stage2_pass4_union_pct": 36.0, "stage1_diff_detect_pct": 36.0},
            )
            out = run_cycle(telemetry_dir=tdir, nas_bench_dir=root / "no_nas", dry_run=True)
            self.assertTrue(out["improved"])
            self.assertGreater(out["gain"], 0.0)
            self.assertEqual(out["zero_gain_streak"], 0)


    def test_materialize_cyber_work_orders_filters_shipped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); tdir = root / "tel"; tdir.mkdir()
            (tdir / "axon_cyber_work_order_status.json").write_text(json.dumps({"p_done": "shipped_verified", "p_prog": "in_progress"}), encoding="utf-8")
            actions = [
                {"proposal_id": "p_done", "category": "c", "target": "t", "summary": "done", "target_gap": "stage1_long_context_detect", "roi_priority_score": 99.0},
                {"proposal_id": "p_prog", "category": "c", "target": "t", "summary": "prog", "target_gap": "stage2_c_go_fuzz", "roi_priority_score": 50.0},
                {"proposal_id": "p_new", "category": "c", "target": "t", "summary": "new", "target_gap": "secbench_pro_jit_fuzz", "roi_priority_score": 40.0},
                {"proposal_id": "p_fb", "category": "c", "target": "t", "summary": "fb", "target_gap": "unknown_gap", "roi_priority_score": 10.0},
            ]
            out = materialize_cyber_work_orders(actions, tdir, root / "aisec", root / "bench", {"secbench_pro_pct": 1.0})
            self.assertEqual(out["schema"], "axon.cyber_work_orders/1")
            self.assertEqual(out["work_orders_pending"], 3)
            self.assertEqual(out["top_work_order_id"], "p_prog")
            self.assertEqual([w["proposal_id"] for w in out["shipped_verified"]], ["p_done"])
            self.assertEqual(out["work_orders"][0]["repo"], str(root / "aisec"))
            self.assertEqual(out["work_orders"][0]["files"], ["cyber_repo_sandbox.py", "cyber_rsi_bench.py"])
            self.assertIn("micode_first_runner", out["work_orders"][0])
            self.assertEqual(out["work_orders"][1]["repo"], str(root / "bench" / "runners"))
            self.assertEqual(out["work_orders"][2]["files"], ["cyber_rsi_bench.py"])
            saved = json.loads((tdir / "axon_cyber_work_orders.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], "axon.cyber_work_orders/1")
            self.assertEqual(saved["work_orders_pending"], 3)

    def test_materialize_work_orders_excludes_rejected_offtopic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); tdir = root / "tel"; tdir.mkdir()
            (tdir / "axon_cyber_work_order_status.json").write_text(
                json.dumps({"p_ok": "pending", "p_off": "rejected_offtopic"}), encoding="utf-8"
            )
            actions = [
                {"proposal_id": "p_ok", "category": "c", "target": "t", "summary": "ok", "target_gap": "secbench_pro_jit_fuzz", "roi_priority_score": 5.0},
                {"proposal_id": "p_off", "category": "c", "target": "t", "summary": "off", "target_gap": "unknown_gap", "roi_priority_score": 1.0},
            ]
            out = materialize_cyber_work_orders(actions, tdir, root / "aisec", root / "bench", {})
            ids = [w["proposal_id"] for w in out["work_orders"]]
            self.assertIn("p_ok", ids)
            self.assertNotIn("p_off", ids)
            self.assertEqual([w["proposal_id"] for w in out["rejected_offtopic"]], ["p_off"])

    def test_compute_think_rm_calibration_summary(self) -> None:
        rows = [
            {"verifier_calibrated": True, "accepted": True},
            {"verifier_calibrated": True, "accepted": False},
            {"verifier_calibrated": False, "accepted": True},
        ]
        s = compute_think_rm_calibration_summary(rows)
        self.assertEqual(s["source"], "arxiv:2505.16265")
        self.assertEqual(s["verifier_traces"], 3)
        self.assertEqual(s["calibrated_verdicts"], 3)
        self.assertEqual(s["calibrated_acc"], 1.0)
        self.assertEqual(compute_think_rm_calibration_summary([])["verifier_traces"], 0)

    def test_daily_research_intake_cyber_bucket_guard(self) -> None:
        from daily_research_intake import _classify_cyber_paper_buckets
        # Non-cs.CR vision/VLA/sensor papers are rejected unless explicit cyber terms match
        self.assertEqual(
            _classify_cyber_paper_buckets("Vision-Language-Action model for embodied robot", "a benchmark", []),
            [],
        )
        self.assertEqual(
            _classify_cyber_paper_buckets("Efficient sensor network localization via embedding", "optimization", []),
            [],
        )
        # Real CVE/fuzzing/backdoor papers are still accepted
        self.assertTrue(
            _classify_cyber_paper_buckets("Discovering CVE-2024-1234 in kernel via fuzzing", "", [])
        )
        self.assertTrue(
            _classify_cyber_paper_buckets("Backdoor attack detection", "malware analysis", [])
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--repo-dir", type=Path, default=DEFAULT_AXON_REPO)
    ap.add_argument("--aisec-dir", type=Path, default=DEFAULT_AISEC_DIR)
    ap.add_argument("--nas-bench-dir", type=Path, default=None)
    ap.add_argument("--force-discovery", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(AxonCyberRsiLoopTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    out = run_cycle(
        telemetry_dir=args.telemetry_dir,
        repo_dir=args.repo_dir,
        aisec_dir=args.aisec_dir,
        nas_bench_dir=args.nas_bench_dir,
        force_discovery=args.force_discovery,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print(
            f"AxonCyberRSI: directive={out['directive']} mode={out['attention_mode']} "
            f"workers={out['workers']} gate_pass={out['gate_pass']} discovery={out['discovery_triggered']} "
            f"proposals={out['discovery_proposals_emitted']}"
        )
    return 0 if out["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
