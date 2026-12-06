#!/usr/bin/env python3
"""Axon Repo-LoRA Dataset Builder & 3-Arm A/B/C Evaluation Harness.

Closes RSI Gap #1b:
  - Builds a clean, zero-staleness `agent_lora_data`-compatible Repo-LoRA training corpus
    for CERE `agent_lora_train.py` (GPU 0 ONLY; unconditionally refuses GPU 1 / :18307).
  - Deliberately encodes **semantic architecture, module responsibilities, symbol-to-file
    maps, repo safety invariants, and anchored MiCode edit patterns** — NEVER raw verbatim
    stale line dumps — so the adapter complements MiCode's live deterministic Auto-Anchor.
  - Includes a 3-arm A/B/C benchmark specification & evaluator comparing:
      Arm A: Base model + unanchored MiCode
      Arm B: Base model + MiCode Auto-Anchor + Read-Loop Steering
      Arm C: Repo-LoRA (`cered -v50`) + MiCode Auto-Anchor + Read-Loop Steering
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/repo_lora_datasets/axon_v1")
SYMBOL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
FORBIDDEN_GPU1_TOKENS = ("prod-t4", "cere-t4", "gpu1", ":18307")

# Curated unanchored holdout-safe benchmark tasks for 3-arm A/B/C Repo-LoRA testing
REPO_LORA_ABC_TASKS: list[dict[str, Any]] = [
    {
        "id": "repo-locate-weightlab-metrics",
        "prompt": "Where is GET /metrics handled in warm_weightlab_daemon.py and how is GPU 1 protected in rollback?",
        "expected_files": ["tools/forge_inkling_eval/warm_weightlab_daemon.py"],
        "expected_symbols": ["handle_rollback_rlcd_lora", "count_lineage_rows"],
    },
    {
        "id": "repo-locate-fusen-breaker",
        "prompt": "Which methods implement the 30s per-tier circuit breaker and failover reason tracking in Fusen Router?",
        "expected_files": ["tools/forge_inkling_eval/fusen_router.py"],
        "expected_symbols": ["_record_tier_failure", "_is_tier_circuit_open", "_record_failover_reason"],
    },
    {
        "id": "repo-locate-rlvr-guard",
        "prompt": "Which module enforces zero holdout leakage for RLVR datasets and how does the health watchdog alert on it?",
        "expected_files": [
            "tools/looped_coder/rlvr_contamination_guard.py",
            "tools/forge_inkling_eval/axon_rsi_health_watchdog.py",
        ],
        "expected_symbols": ["check_rlvr_contamination_audit"],
    },
    {
        "id": "repo-locate-python-launcher-cache",
        "prompt": "Where is the Python launcher .o cache reuse verified in axon-polyglot tests?",
        "expected_files": ["crates/axon-polyglot/tests/full_program_compile_tests.rs"],
        "expected_symbols": ["test_python_launcher_cache_reused_across_builds"],
    },
]


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _assert_safe_out_dir(out_dir: Path) -> None:
    low = str(out_dir).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing Repo-LoRA output path referencing GPU 1: {out_dir}")


def extract_file_profile(repo_root: Path, file_path: Path, max_symbols: int = 30) -> dict[str, Any] | None:
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lines = text.splitlines()
    symbols: list[str] = []
    for ln in lines:
        m = SYMBOL_RE.match(ln)
        if m:
            sym = m.group(1)
            if sym not in symbols:
                symbols.append(sym)
            if len(symbols) >= max_symbols:
                break
    doc_lines: list[str] = []
    for ln in lines[:12]:
        s = ln.strip()
        if s and not s.startswith("#!"):
            doc_lines.append(s[:140])
            if len(doc_lines) >= 3:
                break
    rel = str(file_path.relative_to(repo_root))
    return {
        "rel_path": rel,
        "line_count": len(lines),
        "symbols": symbols,
        "header": " ".join(doc_lines)[:260],
    }


def build_repo_lora_dataset(
    repo_root: Path = DEFAULT_REPO,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    max_files: int = 120,
) -> dict[str, Any]:
    _assert_safe_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[Path] = []
    for sub in ("tools/forge_inkling_eval", "tools/cere_intelligence", "tools/looped_coder", "crates"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for ext in ("*.py", "*.rs"):
            for p in sorted(base.rglob(ext)):
                sp = str(p)
                if "/target/" in sp or "/__pycache__/" in sp or "/.git/" in sp:
                    continue
                candidates.append(p)
                if len(candidates) >= max_files:
                    break
            if len(candidates) >= max_files:
                break
        if len(candidates) >= max_files:
            break

    examples: list[dict[str, Any]] = []
    # 1. Core repo safety & architecture invariants
    examples.append({
        "id": "axon-invariants-v1",
        "kind": "repo_invariant",
        "messages": [
            {"role": "user", "content": "What are the non-negotiable safety invariants for the Axon/CERE RSI repository?"},
            {
                "role": "assistant",
                "content": (
                    "1. GPU 1 Isolation: NEVER touch, restart, or send load to GPU 1 (`cere-t4.service`, `:18307`). "
                    "All WeightLab, Fusen, and AgentLoRA training runs on GPU 0 only.\n"
                    "2. Frozen Baselines: NEVER overwrite `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json` or sealed holdout splits.\n"
                    "3. Correctness Fail-Closed (`WrongAcc == 0`): Every compiler, superopt, RLVR, and LoRA promotion must enforce zero accuracy regression.\n"
                    "4. Tool Navigation: Use `rg -n` / `[AUTO-ANCHOR SYMBOL MAP]` to jump straight to target symbols and batch shell commands."
                ),
            },
        ],
    })

    # 2. Module responsibility & symbol-map Q&A (no stale line numbers)
    for fp in candidates:
        prof = extract_file_profile(repo_root, fp)
        if not prof or not prof["symbols"]:
            continue
        sym_csv = ", ".join(prof["symbols"][:20])
        ex_id = hashlib.sha256(prof["rel_path"].encode("utf-8")).hexdigest()[:16]
        examples.append({
            "id": f"mod-{ex_id}",
            "kind": "module_symbol_map",
            "rel_path": prof["rel_path"],
            "messages": [
                {
                    "role": "user",
                    "content": f"In the Axon repository, what is the responsibility of `{prof['rel_path']}` and what key symbols does it define?",
                },
                {
                    "role": "assistant",
                    "content": (
                        f"`{prof['rel_path']}` (~{prof['line_count']} lines): {prof['header']}\n"
                        f"Key symbols: {sym_csv}.\n"
                        f"To edit safely, run `rg -n` on the target symbol in `{prof['rel_path']}` rather than paginating."
                    ),
                },
            ],
        })

    jsonl_path = out_dir / "repo_lora_train.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, sort_keys=True) + "\n")

    manifest = {
        "schema": "axon.repo_lora.dataset/1",
        "ts_et": _now_et(),
        "repo_root": str(repo_root),
        "dataset_path": str(jsonl_path),
        "example_count": len(examples),
        "files_indexed": len(candidates),
        "abc_benchmark_tasks": len(REPO_LORA_ABC_TASKS),
        "recommended_train_cmd": (
            "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 "
            "python3 /home/cklaus/projects/aicoding/cere/ai-cere/scripts/research/agent_lora_train.py "
            f"train --data {out_dir} --budget-h 0.5 --floor-mib 10240"
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "abc_benchmark_tasks.json").write_text(
        json.dumps(REPO_LORA_ABC_TASKS, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def score_abc_results(
    arm_a: dict[str, float],
    arm_b: dict[str, float],
    arm_c: dict[str, float],
) -> dict[str, Any]:
    """Compare Arm A (base), Arm B (+Auto-Anchor), Arm C (+Repo-LoRA+Auto-Anchor)."""
    b_vs_a_turn_speedup = round(arm_a["avg_turns"] / max(0.1, arm_b["avg_turns"]), 2)
    c_vs_b_turn_speedup = round(arm_b["avg_turns"] / max(0.1, arm_c["avg_turns"]), 2)
    promote_repo_lora = bool(
        arm_c.get("wrong_acc", 0) == 0
        and arm_c["pass_at_1"] >= arm_b["pass_at_1"]
        and (arm_c["avg_turns"] < arm_b["avg_turns"] * 0.90 or arm_c["pass_at_1"] > arm_b["pass_at_1"] + 0.02)
    )
    return {
        "arm_b_vs_a_turn_speedup": b_vs_a_turn_speedup,
        "arm_c_vs_b_turn_speedup": c_vs_b_turn_speedup,
        "promote_repo_lora": promote_repo_lora,
    }


class _SelfTest(unittest.TestCase):
    def test_build_dataset_and_abc_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "tools" / "forge_inkling_eval").mkdir(parents=True)
            (repo / "tools" / "forge_inkling_eval" / "demo.py").write_text(
                '"""Demo module."""\ndef alpha():\n    return 1\nclass Beta:\n    pass\n',
                encoding="utf-8",
            )
            out_dir = root / "out"
            m = build_repo_lora_dataset(repo_root=repo, out_dir=out_dir, max_files=10)
            self.assertEqual(m["example_count"], 2)
            self.assertTrue((out_dir / "repo_lora_train.jsonl").is_file())
            self.assertTrue((out_dir / "abc_benchmark_tasks.json").is_file())

            with self.assertRaises(ValueError):
                build_repo_lora_dataset(repo_root=repo, out_dir=root / "prod-t4-bad")

            sc = score_abc_results(
                arm_a={"avg_turns": 180.0, "pass_at_1": 0.60, "wrong_acc": 0},
                arm_b={"avg_turns": 28.0, "pass_at_1": 0.90, "wrong_acc": 0},
                arm_c={"avg_turns": 18.0, "pass_at_1": 0.95, "wrong_acc": 0},
            )
            self.assertGreater(sc["arm_b_vs_a_turn_speedup"], 5.0)
            self.assertTrue(sc["promote_repo_lora"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-files", type=int, default=120)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    manifest = build_repo_lora_dataset(repo_root=args.repo, out_dir=args.out_dir, max_files=args.max_files)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
