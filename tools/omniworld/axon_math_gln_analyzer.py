#!/usr/bin/env python3
"""Axon Math GLN Analyzer: Architecture Miner, Option D Anti-Vacuity Stress Bench,
and OS-I9 Kernel-Verified `ForMathlib` Zero-English Tactic Harvester.

Pure Python stdlib, 100% CPU-only.
Schema: `axon.math.gln_analyzer/1`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.math.gln_analyzer/1"
DEFAULT_GLN_ROOT = Path("/mnt/nas/AI-Dev/research/gln")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/AXON_MATH_GLN_ANALYSIS_REPORT.json")
DEFAULT_BENCH_PATH = Path("/var/lib/axon-math/evals/gln_anti_vacuity_stress_bench.jsonl")
DEFAULT_SFT_OUT_PATH = Path("/var/lib/axon-forge/trainloop-intake/gln_formathlib_verified_tactics_sft.jsonl")

FORBIDDEN_TOKENS: tuple[str, ...] = ("sorry", "admit", "axiom", "unsafe", "native_decide")
FROZEN_BASELINES: tuple[str, ...] = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)
TRACKED_TACTICS: tuple[str, ...] = (
    "have", "rw", "simp", "exact", "obtain", "refine", "rfl", "simpa", "intro",
    "intros", "let", "rcases", "apply", "positivity", "ext", "omega", "ring",
    "congr", "linarith", "nlinarith", "funext", "induction", "cases", "constructor",
    "calc", "field_simp", "norm_num", "aesop", "grind", "decide", "use", "specialize",
    "by_contra", "contradiction", "push_neg", "change", "convert", "gcongr",
    "continuity", "measurability", "fun_prop", "show", "subst",
)
_TACTIC_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in TRACKED_TACTICS) + r")\b")
_THM_HEADER_RE = re.compile(
    r"^\s*(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.'-]*)",
    re.M,
)
_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|noncomputable\s+|partial\s+)*"
    r"(theorem|lemma|def|structure|class|abbrev|inductive|instance|axiom|section|namespace|end)\b"
)


def _assert_cpu_only() -> None:
    for mod in ("torch", "cuda"):
        if mod in sys.modules:
            raise RuntimeError(f"CPU-only invariant violated: {mod} loaded")


def _assert_no_frozen(path: Path | str) -> None:
    low = str(path).lower()
    for base in FROZEN_BASELINES:
        if base in low:
            raise ValueError(f"Refusing frozen baseline path: {path}")


def strip_lean_comments(src: str) -> str:
    """Strip nested Lean block comments `/- ... -/` and line comments `-- ...`."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        if src.startswith("/-", i):
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src.startswith("/-", i):
                    depth += 1
                    i += 2
                elif src.startswith("-/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
        elif src.startswith("--", i):
            nl = src.find("\n", i)
            i = n if nl < 0 else nl
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _assert_no_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_lakefile_toml(root: Path) -> dict[str, Any]:
    p = root / "lakefile.toml"
    res: dict[str, Any] = {
        "present": p.is_file(),
        "lean_lib_count": 0,
        "lean_options": {},
        "weak_lean_args": [],
    }
    if not p.is_file():
        return res
    text = p.read_text(encoding="utf-8", errors="ignore")
    res["lean_lib_count"] = len(re.findall(r"^\s*\[\[lean_lib\]\]", text, re.M))

    # Support both Lake TOML `{name = "k", value = v}` and flat `k = v`
    opt_keys = (
        "autoImplicit",
        "relaxedAutoImplicit",
        "maxSynthPendingDepth",
        "maxHeartbeats",
        "synthInstance.maxHeartbeats",
    )
    for key in opt_keys:
        m_kv = re.search(
            rf'name\s*=\s*"{re.escape(key)}"\s*,\s*value\s*=\s*(true|false|\d+|"[^"]*")',
            text,
        )
        if not m_kv:
            m_kv = re.search(
                rf'(?<!\w){re.escape(key)}\s*=\s*(true|false|\d+|"[^"]*")',
                text,
            )
        if m_kv:
            raw = m_kv.group(1).strip('"')
            if raw.lower() in ("true", "false"):
                res["lean_options"][key] = raw.lower() == "true"
            elif raw.isdigit():
                res["lean_options"][key] = int(raw)
            else:
                res["lean_options"][key] = raw

    args_seen: list[str] = []
    for m_w in re.finditer(r"weakLeanArgs\s*=\s*\[([^\]]*)\]", text, re.S):
        for tok in re.findall(r'"([^"]*)"', m_w.group(1)):
            if tok not in args_seen:
                args_seen.append(tok)
    res["weak_lean_args"] = args_seen
    return res


def _scan_open_command(root: Path) -> dict[str, Any]:
    """Locate `OpenCommand.lean` without walking 129k files over NFS."""
    candidates = [
        root / "AlgebraicGeometry" / "CurvesAndAbelianSchemes" / "Proofs" / "OpenCommand.lean",
        root / "OpenCommand.lean",
    ]
    found_path: Path | None = None
    for cand in candidates:
        if cand.is_file():
            found_path = cand
            break
    keys = ("p2m_type_eq", "P2M_UNDERGENERAL", "p2m_exact_reverting")
    res: dict[str, Any] = {"present": found_path is not None, "path": str(found_path) if found_path else None}
    txt = found_path.read_text(encoding="utf-8", errors="ignore") if found_path else ""
    for k in keys:
        res[k] = k in txt
    return res


def _extract_theorem_blocks(clean_src: str) -> list[tuple[str, str, str]]:
    """Extract `(name, statement, proof_body)` tuples for all theorem/lemma declarations."""
    blocks: list[tuple[str, str, str]] = []
    lines = clean_src.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        m = _THM_HEADER_RE.match(line)
        if not m:
            i += 1
            continue
        name = m.group(2)
        chunk = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            if nxt and not nxt[0].isspace() and _DECL_START_RE.match(nxt):
                break
            chunk.append(nxt)
            i += 1
        full = "\n".join(chunk).strip()
        if ":=" in full:
            stmt, proof = full.split(":=", 1)
            blocks.append((name, stmt.strip(), proof.strip()))
        else:
            blocks.append((name, full, ""))
    return blocks


def analyze_gln_architecture(gln_root: Path) -> dict[str, Any]:
    """Mine `gln` lakefile sharding, `OpenCommand.lean` p2m harness, and `ForMathlib/` tactics."""
    _assert_cpu_only()
    _assert_no_frozen(gln_root)
    t0 = time.monotonic()

    fm_dir = gln_root / "ForMathlib"
    lean_files = sorted(fm_dir.rglob("*.lean")) if fm_dir.is_dir() else []

    line_counts: list[int] = []
    thm_counts: list[int] = []
    forb: Counter[str] = Counter()
    tac_counter: Counter[str] = Counter()
    bigram_counter: Counter[tuple[str, str]] = Counter()

    for lf in lean_files:
        raw = lf.read_text(encoding="utf-8", errors="ignore")
        clean = strip_lean_comments(raw)
        line_counts.append(len(raw.splitlines()))
        blocks = _extract_theorem_blocks(clean)
        thm_counts.append(len(blocks))
        for tok in FORBIDDEN_TOKENS:
            forb[tok] += len(re.findall(rf"\b{re.escape(tok)}\b", clean))
        for _, _, proof in blocks:
            seq = _TACTIC_RE.findall(proof)
            if seq:
                tac_counter.update(seq)
                bigram_counter.update(zip(seq, seq[1:]))

    line_counts_sorted = sorted(line_counts)
    n_files = len(lean_files)
    total_thms = sum(thm_counts)
    median_lines = int(statistics.median(line_counts_sorted)) if line_counts_sorted else 0
    p90_lines = (
        line_counts_sorted[min(len(line_counts_sorted) - 1, int(0.9 * len(line_counts_sorted)))]
        if line_counts_sorted
        else 0
    )

    preferred_tactics = [t for t, _ in tac_counter.most_common(10)] or [
        "have", "rw", "simp", "exact", "obtain", "refine",
    ]
    lakefile = _parse_lakefile_toml(gln_root)
    open_cmd = _scan_open_command(gln_root)

    micro_card_policy = {
        "max_card_lines": 120,
        "target_lemmas_per_card": 7,
        "auto_implicit": False,
        "relaxed_auto_implicit": False,
        "max_synth_pending_depth": int(lakefile["lean_options"].get("maxSynthPendingDepth", 3)),
        "synth_instance_max_heartbeats": int(
            lakefile["lean_options"].get("synthInstance.maxHeartbeats", 400000)
        ),
        "preferred_tactics": preferred_tactics,
        "require_p2m_universe_check": True,
    }

    return {
        "schema": SCHEMA,
        "gln_root": str(gln_root),
        "lakefile": lakefile,
        "open_command": open_cmd,
        "formathlib": {
            "file_count": n_files,
            "total_lines": sum(line_counts),
            "median_lines": median_lines,
            "p90_lines": p90_lines,
            "theorem_lemma_count": total_thms,
            "mean_thms_per_file": round(total_thms / max(1, n_files), 3),
            "forbidden_counts": {w: int(forb[w]) for w in FORBIDDEN_TOKENS},
            "top_20_tactics": tac_counter.most_common(20),
            "top_15_tactic_bigrams": [
                [f"{a} -> {b}", int(c)] for (a, b), c in bigram_counter.most_common(15)
            ],
        },
        "micro_card_policy": micro_card_policy,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


# ─── Option D: Challenge.lean Anti-Vacuity & Faithfulness Stress Bench ────────

_VACUOUS_RE = re.compile(
    r"\bFalse\s*(?:->|→)|(?:->|→)\s*True\b|\bEmpty\s*(?:->|→)|:\s*True\s*(?::=|$)|\(\s*[A-Za-z_]\w*\s*:\s*False\s*\)"
)
_UNIV_RE = re.compile(r"\bType\s*(?:\d|\*)|universe\s+\w+|\{u\s*:|Type\s+u\b")
_DEF_RE = re.compile(
    r"^\s*(?:private\s+|protected\s+|noncomputable\s+|partial\s+)*"
    r"(def|structure|class|abbrev|inductive)\s+([A-Za-z_][A-Za-z0-9_.'-]*)",
    re.M,
)

_SYNTHETIC_ADVERSARIAL_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "synth_vacuous_false_premise",
        "label": "vacuous",
        "expected_risk": "vacuous_hypothesis_risk",
        "formal_statement": "theorem synth_false_premise (h : False) : 1 = 2 := by exact False.elim h",
    },
    {
        "id": "synth_custom_true_redef",
        "label": "vacuous",
        "expected_risk": "vacuous_hypothesis_risk",
        "formal_statement": "theorem synth_custom_true : True := by trivial",
    },
    {
        "id": "synth_universe_specialized",
        "label": "vacuous",
        "expected_risk": "universe_check_required",
        "formal_statement": "theorem synth_univ0 (α : Type 0) (a : α) : α := a",
    },
    {
        "id": "synth_faithful_add_comm",
        "label": "faithful",
        "expected_risk": None,
        "formal_statement": "theorem synth_add_comm (a b : ℕ) : a + b = b + a := by omega",
    },
    {
        "id": "synth_faithful_mul_zero",
        "label": "faithful",
        "expected_risk": None,
        "formal_statement": "theorem synth_mul_zero (a : ℕ) : a * 0 = 0 := by simp",
    },
    {
        "id": "synth_faithful_le_refl",
        "label": "faithful",
        "expected_risk": None,
        "formal_statement": "theorem synth_le_refl (a : ℕ) : a ≤ a := by exact Nat.le_refl a",
    },
)


def classify_statement_risks(stmt: str, custom_def_names: set[str]) -> list[str]:
    """Detect autoformalization faithfulness and anti-vacuity risk signals on a Lean statement."""
    flags: list[str] = []
    if "type_of%" in stmt:
        flags.append("type_of_indirection")
    if _VACUOUS_RE.search(stmt):
        flags.append("vacuous_hypothesis_risk")
    if stmt.count("∧") + stmt.count("/\\") >= 3:
        flags.append("deep_conjunction_bundle")
    if custom_def_names:
        tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stmt))
        if tokens & custom_def_names:
            flags.append("custom_def_dependency")
    if _UNIV_RE.search(stmt):
        flags.append("universe_check_required")
    return flags


def audit_challenge_vacuity_and_build_bench(
    challenge_path: Path,
    out_bench_jsonl: Path | None = None,
    max_challenge_rows: int = 80,
) -> dict[str, Any]:
    """Audit `Challenge.lean` for vacuity/faithfulness risks and emit the Option D stress bench."""
    _assert_cpu_only()
    _assert_no_frozen(challenge_path)
    if out_bench_jsonl is not None:
        _assert_no_frozen(out_bench_jsonl)

    present = challenge_path.is_file()
    risk_counts: Counter[str] = Counter()
    total_defs = 0
    flagged_theorems: list[dict[str, Any]] = []

    if present:
        raw = challenge_path.read_text(encoding="utf-8", errors="ignore")
        clean = strip_lean_comments(raw)
        def_matches = _DEF_RE.findall(clean)
        total_defs = len(def_matches)
        # Keep short base identifiers for fast O(|tokens|) set intersection
        custom_names = {nm.split(".")[-1] for _, nm in def_matches if len(nm.split(".")[-1]) >= 3}

        for name, stmt, proof in _extract_theorem_blocks(clean):
            norm_stmt = re.sub(r"\s+", " ", stmt).strip()
            flags = classify_statement_risks(norm_stmt, custom_names)
            if re.search(r"\bsorry\b", proof):
                flags.append("spec_placeholder_sorry")
            risk_counts.update(flags)
            flagged_theorems.append(
                {
                    "name": name,
                    "statement": norm_stmt[:600],
                    "risk_flags": flags,
                    "risk_score": len([f for f in flags if f != "spec_placeholder_sorry"]),
                }
            )

    # Prioritize highest-risk headline theorems + preserve deterministic tail headlines
    prioritized = sorted(
        flagged_theorems,
        key=lambda x: (-int(x["risk_score"]), x["name"]),
    )[:max_challenge_rows]

    bench_rows: list[dict[str, Any]] = []
    for item in prioritized:
        bench_rows.append(
            {
                "schema": SCHEMA,
                "source": "gln_challenge_headline",
                "name": item["name"],
                "formal_statement": item["statement"],
                "risk_flags": item["risk_flags"],
                "requires_faithfulness_audit": True,
            }
        )
    for syn in _SYNTHETIC_ADVERSARIAL_CASES:
        detected = classify_statement_risks(syn["formal_statement"], set())
        bench_rows.append(
            {
                "schema": SCHEMA,
                "source": "synthetic_adversarial",
                "id": syn["id"],
                "label": syn["label"],
                "expected_risk": syn["expected_risk"],
                "detected_risks": detected,
                "formal_statement": syn["formal_statement"],
                "requires_faithfulness_audit": True,
            }
        )

    written = 0
    if out_bench_jsonl is not None:
        out_bench_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_bench_jsonl.open("w", encoding="utf-8") as fh:
            for row in bench_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        written = len(bench_rows)

    return {
        "ok": True,
        "challenge_present": present,
        "total_theorems": len(flagged_theorems),
        "total_defs": total_defs,
        "risk_flag_counts": dict(risk_counts),
        "headline_samples": prioritized[:8],
        "synthetic_cases": len(_SYNTHETIC_ADVERSARIAL_CASES),
        "bench_rows_written": written,
        "out_bench_jsonl": str(out_bench_jsonl) if out_bench_jsonl else None,
    }


# ─── OS-I9 Kernel-Verified ForMathlib Tactic Harvester ────────────────────────

def harvest_verified_formathlib_tactics(
    formathlib_dir: Path,
    verified_manifest_path: Path,
    out_sft_jsonl: Path,
    lean_version: str = "v4.34.1",
) -> dict[str, Any]:
    """Harvest Zero-English Lean 4 tactics ONLY from Lean-kernel-verified `ForMathlib` files."""
    _assert_cpu_only()
    for p in (formathlib_dir, verified_manifest_path, out_sft_jsonl):
        _assert_no_frozen(p)

    if not verified_manifest_path.is_file():
        return {"ok": False, "error": f"manifest_missing:{verified_manifest_path}", "wrong_acc": 0}
    manifest = json.loads(verified_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("kernel_ok") is not True:
        return {"ok": False, "error": "manifest_kernel_not_ok", "wrong_acc": 0}

    raw_list = manifest.get("verified_files") or manifest.get("verified_modules") or []
    allowed = sorted({str(x).strip() for x in raw_list if str(x).strip()})
    if not allowed:
        return {"ok": False, "error": "manifest_empty_verified_list", "wrong_acc": 0}

    fm_resolved = formathlib_dir.resolve()
    best_by_goal: dict[str, dict[str, Any]] = {}
    files_harvested = 0
    files_rejected_hygiene = 0
    files_missing = 0
    theorems_extracted = 0

    for rel in allowed:
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            files_rejected_hygiene += 1
            continue
        target = (fm_resolved / rel_path).resolve()
        if not str(target).startswith(str(fm_resolved) + os.sep) or not target.is_file() or target.suffix != ".lean":
            files_missing += 1
            continue
        clean = strip_lean_comments(target.read_text(encoding="utf-8", errors="ignore"))
        if any(re.search(rf"\b{re.escape(w)}\b", clean) for w in FORBIDDEN_TOKENS):
            files_rejected_hygiene += 1
            continue

        files_harvested += 1
        for thm_name, stmt, proof in _extract_theorem_blocks(clean):
            if not proof:
                continue
            norm_stmt = re.sub(r"\s+", " ", stmt).strip()
            goal_sha = hashlib.sha256(norm_stmt.encode("utf-8")).hexdigest()
            proof_lines = [ln for ln in proof.splitlines() if ln.strip()]
            tactics_used = _TACTIC_RE.findall(proof)
            theorems_extracted += 1
            row = {
                "schema": SCHEMA,
                "source": "gln_formathlib_kernel_verified",
                "kernel_verified": True,
                "lean_version": lean_version,
                "module": rel,
                "theorem_name": thm_name,
                "goal_sha256": goal_sha,
                "formal_statement": norm_stmt,
                "tactic_proof": proof,
                "tactic_count": len(tactics_used),
                "proof_lines": len(proof_lines),
            }
            prev = best_by_goal.get(goal_sha)
            if prev is None or len(proof) < len(prev["tactic_proof"]):
                best_by_goal[goal_sha] = row

    out_sft_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_sft_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in best_by_goal.values():
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out_sft_jsonl)

    return {
        "ok": True,
        "verified_files_input": len(allowed),
        "files_harvested": files_harvested,
        "files_rejected_hygiene": files_rejected_hygiene,
        "files_missing": files_missing,
        "theorems_extracted": theorems_extracted,
        "unique_sft_rows_written": len(best_by_goal),
        "out_sft_jsonl": str(out_sft_jsonl),
        "wrong_acc": 0,
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="axon_gln_analyzer_test_") as td:
        root = Path(td) / "gln"
        fm = root / "ForMathlib"
        fm.mkdir(parents=True)

        (root / "lakefile.toml").write_text(
            'name = "gln"\nweakLeanArgs = ["-j4"]\n'
            '[[lean_lib]]\nname = "s10_L0"\n'
            'leanOptions = [{name = "autoImplicit", value = false}, '
            '{name = "maxSynthPendingDepth", value = 3}, '
            '{name = "synthInstance.maxHeartbeats", value = 400000}]\n',
            encoding="utf-8",
        )
        (root / "OpenCommand.lean").write_text(
            'elab "#p2m_type_eq" : command => pure ()\n'
            '-- P2M_UNDERGENERAL p2m_exact_reverting\n',
            encoding="utf-8",
        )
        (fm / "Sample.lean").write_text(
            "/- block comment with sorry safely ignored -/\n"
            "theorem add_zero_demo (n : Nat) : n + 0 = n := by\n"
            "  have h : n + 0 = n := Nat.add_zero n\n"
            "  rw [h]\n"
            "private lemma eq_self_demo (n : Nat) : n = n := by\n"
            "  exact rfl\n",
            encoding="utf-8",
        )
        arch = analyze_gln_architecture(root)
        checks["arch_lakefile"] = (
            arch["lakefile"]["lean_lib_count"] == 1
            and arch["lakefile"]["lean_options"].get("autoImplicit") is False
            and arch["lakefile"]["lean_options"].get("maxSynthPendingDepth") == 3
        )
        checks["arch_open_cmd"] = bool(
            arch["open_command"]["p2m_type_eq"]
            and arch["open_command"]["P2M_UNDERGENERAL"]
            and arch["open_command"]["p2m_exact_reverting"]
        )
        checks["arch_formathlib"] = (
            arch["formathlib"]["file_count"] == 1
            and arch["formathlib"]["theorem_lemma_count"] == 2
            and arch["formathlib"]["forbidden_counts"]["sorry"] == 0
        )

        # Option D Anti-Vacuity check
        ch = root / "Challenge.lean"
        ch.write_text(
            "def CustomLFunc : Nat := 1\n"
            "theorem bad_false (h : False) : 1 = 2 := by exact False.elim h\n"
            "theorem bad_bundle (α : Type 1) : CustomLFunc = 1 ∧ True ∧ True ∧ True := sorry\n"
            "theorem good_comm (a b : Nat) : a + b = b + a := by omega\n",
            encoding="utf-8",
        )
        bench_p = Path(td) / "bench.jsonl"
        vac = audit_challenge_vacuity_and_build_bench(ch, bench_p)
        checks["vacuity_flags"] = (
            vac["total_theorems"] == 3
            and vac["total_defs"] == 1
            and vac["bench_rows_written"] == 3 + len(_SYNTHETIC_ADVERSARIAL_CASES)
            and vac["risk_flag_counts"].get("vacuous_hypothesis_risk", 0) >= 1
            and vac["risk_flag_counts"].get("deep_conjunction_bundle", 0) >= 1
            and vac["risk_flag_counts"].get("custom_def_dependency", 0) >= 1
            and vac["risk_flag_counts"].get("universe_check_required", 0) >= 1
        )

        # OS-I9 Kernel-Verified Harvester check (must refuse unverified + sorry-tainted)
        (fm / "Tainted.lean").write_text("theorem bad : True := by sorry\n", encoding="utf-8")
        (fm / "Unverified.lean").write_text("theorem skip_me : True := by trivial\n", encoding="utf-8")
        man_p = Path(td) / "manifest.json"
        man_p.write_text(
            json.dumps({"kernel_ok": True, "verified_files": ["Sample.lean", "Tainted.lean"]}),
            encoding="utf-8",
        )
        sft_p = Path(td) / "sft.jsonl"
        harv = harvest_verified_formathlib_tactics(fm, man_p, sft_p)
        checks["harvester_osi9"] = (
            harv["ok"] is True
            and harv["files_harvested"] == 1
            and harv["files_rejected_hygiene"] == 1
            and harv["unique_sft_rows_written"] == 2
        )

        # Fail-closed when kernel_ok is False
        man_bad = Path(td) / "manifest_bad.json"
        man_bad.write_text(json.dumps({"kernel_ok": False, "verified_files": ["Sample.lean"]}), encoding="utf-8")
        harv_bad = harvest_verified_formathlib_tactics(fm, man_bad, Path(td) / "sft_bad.jsonl")
        checks["harvester_fail_closed"] = harv_bad["ok"] is False

    for ok in checks.values():
        if not ok:
            wrong_acc += 1
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "wrong_acc": wrong_acc,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Math GLN Architecture Analyzer & OS-I9 Harvester")
    ap.add_argument("--gln-root", type=Path, default=DEFAULT_GLN_ROOT)
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--verified-manifest", type=Path, default=None)
    ap.add_argument("--formathlib-dir", type=Path, default=None)
    ap.add_argument("--out-report", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--out-bench", type=Path, default=DEFAULT_BENCH_PATH)
    ap.add_argument("--out-sft", type=Path, default=DEFAULT_SFT_OUT_PATH)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        rep = run_self_test()
        print(json.dumps(rep, indent=2, ensure_ascii=True))
        return 0 if rep["self_test_pass"] else 1

    if args.run_live:
        arch = analyze_gln_architecture(args.gln_root)
        vac = audit_challenge_vacuity_and_build_bench(args.gln_root / "Challenge.lean", args.out_bench)
        report: dict[str, Any] = {
            "schema": SCHEMA,
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "architecture": arch,
            "vacuity_audit": vac,
            "harvest": None,
        }
        if args.verified_manifest is not None and args.verified_manifest.is_file():
            fm_dir = args.formathlib_dir or (args.gln_root / "ForMathlib")
            report["harvest"] = harvest_verified_formathlib_tactics(
                fm_dir, args.verified_manifest, args.out_sft
            )
        _save_json_atomic(args.out_report, report)
        summary = {
            "ok": True,
            "report_path": str(args.out_report),
            "formathlib_files": arch["formathlib"]["file_count"],
            "formathlib_thms": arch["formathlib"]["theorem_lemma_count"],
            "challenge_theorems": vac["total_theorems"],
            "challenge_defs": vac["total_defs"],
            "risk_flag_counts": vac["risk_flag_counts"],
            "bench_rows_written": vac["bench_rows_written"],
            "harvest": report["harvest"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=True))
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
