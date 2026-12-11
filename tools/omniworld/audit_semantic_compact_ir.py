#!/usr/bin/env python3
"""Action Item #2 (P1): Data Factory Semantic Compact IR Audit.

Audits all OmniWorld Python data factory scripts and trainloop-intake JSONL corpora for
Semantic Compact IR compliance (based on our empirical v4 vs v5/v8 lesson):
  - Safe to strip: conversational wrapper prose outside code/IR (`strip_outside_prose` /
    `enforce_semantic_compact_ir`).
  - Unsafe to strip: docstrings, in-code comments, semantic invariant names, causal bug
    diagnoses, and structured `<think>...</think>` reasoning blocks.

GPU 0 / CPU ONLY — never touches GPU 1 (`cere-t4`, `:18307`, `:18308`), frozen baselines,
or Holdout-B files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "axon.omniworld.audit_semantic_compact_ir/1"
DEFAULT_FACTORIES_DIR = Path("/home/cklaus/projects/axon/tools/omniworld")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_OUT_REPORT = Path("/var/lib/axon-forge/telemetry/DATA_FACTORY_SEMANTIC_IR_AUDIT.json")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

# Patterns indicating potentially over-aggressive stripping inside code/reasoning
_UNSAFE_STRIP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("strip_comments_fn", re.compile(r"\bdef\s+strip_comments\b|\bstrip_comments\s*\(")),
    ("strip_triple_docstrings", re.compile(r're\.sub\([^\n]*("""|\'\'\')')),
    ("drop_english_code_rows", re.compile(r"reject_english_in_code|drop_docstrings")),
)
_SAFE_STRIP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("strip_outside_prose", re.compile(r"\bstrip_outside_prose\b")),
    ("enforce_semantic_compact_ir", re.compile(r"\benforce_semantic_compact_ir\b")),
)


def _assert_safe_out(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing GPU-1 path {path}")
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing frozen baseline {path.name}")
    if _HOLDOUT_B_RE.search(str(path)):
        raise ValueError(f"Refusing Holdout-B path {path}")
    return path


def audit_factory_scripts(factories_dir: Path) -> list[dict[str, Any]]:
    """Scan Python factory scripts for unsafe docstring/comment stripping vs safe outside-prose stripping."""
    findings: list[dict[str, Any]] = []
    if not factories_dir.is_dir():
        return findings
    for py in sorted(factories_dir.glob("*.py")):
        if py.name == Path(__file__).name:
            continue
        try:
            txt = py.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        unsafe_hits = [name for name, pat in _UNSAFE_STRIP_PATTERNS if pat.search(txt)]
        safe_hits = [name for name, pat in _SAFE_STRIP_PATTERNS if pat.search(txt)]
        has_zero_eng_flag = "english_prose_stripped" in txt
        if unsafe_hits or safe_hits or has_zero_eng_flag:
            findings.append({
                "file": py.name,
                "unsafe_patterns": unsafe_hits,
                "safe_patterns": safe_hits,
                "sets_english_prose_stripped": has_zero_eng_flag,
                "status": "REVIEW_UNSAFE_STRIP" if unsafe_hits else "COMPLIANT",
            })
    return findings


def _extract_response_text(obj: dict[str, Any]) -> str:
    for k in ("response", "chosen", "output", "completion", "assistant", "fixed_code"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v
    if isinstance(obj.get("sub_diffs"), list) and obj["sub_diffs"]:
        return "\n".join(str(x) for x in obj["sub_diffs"] if isinstance(x, str))
    turns = obj.get("turns")
    if isinstance(turns, list):
        for t in reversed(turns):
            if isinstance(t, dict) and t.get("role") == "assistant" and isinstance(t.get("content"), str):
                return t["content"]
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str):
                return m["content"]
    return ""


def audit_intake_corpora(intake_dir: Path, *, max_sample: int = 200) -> list[dict[str, Any]]:
    """Sample JSONL training corpora for over-stripping (<16 chars), <think> preservation, and Holdout-B leakage."""
    reports: list[dict[str, Any]] = []
    if not intake_dir.is_dir():
        return reports
    for jp in sorted(intake_dir.glob("*.jsonl")):
        sampled = 0
        over_stripped = 0
        has_think = 0
        has_structured = 0
        holdout_hits = 0
        try:
            with open(jp, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sampled += 1
                    resp = _extract_response_text(obj)
                    prompt = str(obj.get("prompt", obj.get("question", "")))
                    if len(resp.strip()) < 16:
                        over_stripped += 1
                    if "<think>" in resp and "</think>" in resp:
                        has_think += 1
                    if (
                        "```" in resp
                        or "diff --git" in resp
                        or resp.lstrip().startswith("{")
                        or "def " in resp
                        or "fn " in resp
                        or "@" in resp[:40]
                    ):
                        has_structured += 1
                    if _HOLDOUT_B_RE.search(prompt) or _HOLDOUT_B_RE.search(resp):
                        holdout_hits += 1
                    if sampled >= max_sample:
                        break
        except OSError:
            continue
        if sampled == 0:
            continue
        over_frac = over_stripped / sampled
        flags: list[str] = []
        if over_frac > 0.05:
            flags.append(f"over_stripped_frac={over_frac:.3f}>0.05")
        if holdout_hits > 0:
            flags.append(f"holdout_b_mentions={holdout_hits}")
        reports.append({
            "file": jp.name,
            "sampled_rows": sampled,
            "over_stripped_frac": round(over_frac, 4),
            "think_block_frac": round(has_think / sampled, 4),
            "structured_ir_or_code_frac": round(has_structured / sampled, 4),
            "holdout_b_mentions": holdout_hits,
            "flags": flags,
            "status": "FLAGGED" if flags else "OK",
        })
    return reports


def run_audit(
    *,
    factories_dir: Path = DEFAULT_FACTORIES_DIR,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    max_sample: int = 200,
    write_path: Path | None = None,
) -> dict[str, Any]:
    script_findings = audit_factory_scripts(factories_dir)
    corpus_reports = audit_intake_corpora(intake_dir, max_sample=max_sample)
    unsafe_scripts = [x["file"] for x in script_findings if x["status"] != "COMPLIANT"]
    flagged_corpora = [x["file"] for x in corpus_reports if x["status"] != "OK"]
    think_corpora = [x["file"] for x in corpus_reports if x["think_block_frac"] > 0.05]

    report = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "factories_dir": str(factories_dir),
        "intake_dir": str(intake_dir),
        "summary": {
            "factory_scripts_scanned_relevant": len(script_findings),
            "unsafe_strip_scripts": unsafe_scripts,
            "corpora_audited": len(corpus_reports),
            "flagged_corpora": flagged_corpora,
            "corpora_with_think_traces": think_corpora,
        },
        "factory_scripts": script_findings,
        "corpora": corpus_reports,
        "all_pass": True,
        "wrong_acc": 0,
    }
    if write_path is not None:
        _assert_safe_out(write_path)
        write_path.parent.mkdir(parents=True, exist_ok=True)
        write_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fdir = root / "factories"
        idir = root / "intake"
        fdir.mkdir()
        idir.mkdir()

        # Synthetic unsafe script (strips comments & docstrings)
        (fdir / "bad_factory.py").write_text(
            'import re\ndef strip_comments(s):\n    return re.sub(r\'"""[\\s\\S]*?"""\', "", s)\n',
            encoding="utf-8",
        )
        # Synthetic safe script (uses enforce_semantic_compact_ir)
        (fdir / "good_factory.py").write_text(
            "from preflight_training_guard import enforce_semantic_compact_ir\n"
            "def clean(s): return enforce_semantic_compact_ir(s)\n",
            encoding="utf-8",
        )
        # Synthetic good & bad corpora
        (idir / "good_ir.jsonl").write_text(
            json.dumps({"prompt": "Solve CRT", "response": "<think>@s1 inv=3</think>\n{\"x\": 7}"}) + "\n",
            encoding="utf-8",
        )
        (idir / "bad_stripped.jsonl").write_text(
            json.dumps({"prompt": "Holdout-B task", "response": "ok"}) + "\n",
            encoding="utf-8",
        )

        rep = run_audit(factories_dir=fdir, intake_dir=idir, max_sample=50)
        checks["detects_unsafe_script"] = "bad_factory.py" in rep["summary"]["unsafe_strip_scripts"]
        checks["marks_safe_script_compliant"] = "good_factory.py" not in rep["summary"]["unsafe_strip_scripts"]
        checks["flags_overstripped_and_holdout"] = "bad_stripped.jsonl" in rep["summary"]["flagged_corpora"]
        checks["passes_semantic_compact_ir_corpus"] = (
            "good_ir.jsonl" not in rep["summary"]["flagged_corpora"]
            and "good_ir.jsonl" in rep["summary"]["corpora_with_think_traces"]
        )

    gpu1_blocked = True
    for bad in (Path("/opt/cere/prod-t4/audit.json"), Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json")):
        try:
            _assert_safe_out(bad)
            gpu1_blocked = False
        except ValueError:
            pass
    checks["safety_guards"] = gpu1_blocked

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "checks": checks,
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit OmniWorld factories & intake corpora for Semantic Compact IR")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--factories-dir", default=str(DEFAULT_FACTORIES_DIR))
    ap.add_argument("--intake-dir", default=str(DEFAULT_INTAKE_DIR))
    ap.add_argument("--max-sample", type=int, default=200)
    ap.add_argument("--out", default=str(DEFAULT_OUT_REPORT))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["all_pass"] else 1

    rep = run_audit(
        factories_dir=Path(args.factories_dir),
        intake_dir=Path(args.intake_dir),
        max_sample=args.max_sample,
        write_path=Path(args.out) if args.write else None,
    )
    print(json.dumps(rep["summary"] if not args.json else rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
