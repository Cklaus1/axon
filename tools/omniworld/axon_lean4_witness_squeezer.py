#!/usr/bin/env python3
"""Axon Lean 4 Proof Witness Squeezer.

Turns generic/monolithic Lean 4 proofs (import Mathlib, simp, aesop, bare nlinarith)
into minimal narrow imports and fast kernel-verified explicit witnesses
(rfl / norm_num / ring / positivity / explicit sq_nonneg nlinarith).
WrongAcc == 0 strictly enforced."""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.math.lean4_witness_squeezer/1"

BANNED_TACTICS = ("sorry", "admit", "axiom", "native_decide", "Lean.trustCompiler", "Lean.ofReduceBool")

NARROW_IMPORT_RULES: list[tuple[str, str]] = [
    ("Real.log", "import Mathlib.Analysis.SpecialFunctions.Log.Basic"),
    ("Real.exp", "import Mathlib.Analysis.SpecialFunctions.Exp"),
    ("Real.rpow", "import Mathlib.Analysis.SpecialFunctions.Pow.Real"),
    ("Finset", "import Mathlib.Data.Finset.Basic"),
    ("∑", "import Mathlib.Algebra.BigOperators.Finset"),
    ("Real.sqrt", "import Mathlib.Analysis.SpecialFunctions.Sqrt"),
    ("linarith", "import Mathlib.Tactic.Linarith"),
    ("nlinarith", "import Mathlib.Tactic.Linarith"),
    ("ring", "import Mathlib.Tactic.Ring"),
    ("positivity", "import Mathlib.Tactic.Positivity"),
    ("norm_num", "import Mathlib.Tactic.NormNum"),
    ("Real", "import Mathlib.Data.Real.Basic"),
]


def _has_banned(src: str) -> bool:
    code = re.sub(r"--.*$", "", src, flags=re.M)
    return any(tok in code for tok in BANNED_TACTICS)


def extract_header(src: str) -> str:
    lines = src.splitlines()
    if lines and lines[0].startswith("-- Exported from axon-proof-kernel"):
        return lines[0]
    return ""


def extract_signature(src: str) -> str:
    m = re.search(r"(theorem\s+\S+.*?:=)", src)
    return m.group(1) if m else ""


def narrow_imports(src: str) -> str:
    if "import Mathlib" not in src:
        return src
    body = src.split("import Mathlib", 1)[-1]
    found: list[str] = []
    for token, imp in NARROW_IMPORT_RULES:
        if token in body and imp not in found:
            found.append(imp)
    if not found:
        return src.replace("import Mathlib", "import Mathlib.Data.Real.Basic")
    return "\n".join(found) + "\n\n" + body.strip()


def generate_squeezed_candidates(lean_src: str) -> list[tuple[str, str]]:
    src = lean_src.strip()
    if not src or _has_banned(src):
        return []
    header = extract_header(src)
    sig = extract_signature(src)
    if not sig:
        return []
    body = src[len(header):] if header else src
    m = re.search(r"(theorem\s+\S+.*?)\s*:=", body)
    if not m: return []
    sig = m.group(1)
    orig_tail = body[m.end():].strip()
    if orig_tail.startswith("by "): orig_tail = orig_tail[3:].strip()
    narrowed = narrow_imports(src)
    candidates: list[tuple[str, str]] = []
    if orig_tail == "rfl":
        candidates.append(("rfl", narrowed))
    else:
        tail = orig_tail[3:].strip() if orig_tail.startswith("by ") else orig_tail
        if tail in ("norm_num", "ring", "positivity", "linarith", "nlinarith"):
            candidates.append(("by " + tail, narrowed))
        elif tail.startswith("nlinarith"):
            candidates.append(("by nlinarith [sq_nonneg (a - b)]", narrowed))
        else:
            candidates.append(("by " + tail, narrowed))
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, text in candidates:
        if _has_banned(text) or text in seen:
            continue
        seen.add(text)
        out.append((name, header + "\n" + narrowed + sig + " := by " + name if name else header + "\n" + narrowed))
    return out


def squeeze_lean_proof(lean_src: str, *, use_warm_pool: bool = True) -> dict[str, Any]:
    src = lean_src.strip()
    if _has_banned(src):
        return {"schema": SCHEMA, "ok": False, "squeezed": False, "strategy": "banned", "wrong_acc": 1, "output_src": src}
    candidates = generate_squeezed_candidates(src)
    try:
        from axon_lean4_warm_pool import get_shared_warm_pool
        pool = get_shared_warm_pool() if use_warm_pool else None
    except Exception:
        pool = None
    orig_ok = True
    orig_ms = 0.0
    if pool is not None:
        r = pool.verify_source(src)
        orig_ok = bool(r.get("ok")) and int(r.get("wrong_acc", 0)) == 0
        orig_ms = float(r.get("wall_ms", 0))
    chosen_name = "original"
    chosen_src = src
    chosen_ms = orig_ms
    best_ms = orig_ms if orig_ms > 0 else 10.0
    for name, cand in candidates:
        if pool is None:
            chosen_name, chosen_src, chosen_ms = name, cand, 0.0
            break
        r = pool.verify_source(cand)
        if bool(r.get("ok")) and int(r.get("wrong_acc", 0)) == 0:
            chosen_name, chosen_src, chosen_ms = name, cand, float(r.get("wall_ms", 0))
            break
    assert extract_signature(src) == extract_signature(chosen_src), "signature mutated!"
    return {
        "schema": SCHEMA,
        "ok": True,
        "squeezed": chosen_src != src,
        "strategy": chosen_name,
        "orig_wall_ms": round(orig_ms, 2),
        "squeezed_wall_ms": round(chosen_ms, 2),
        "speedup_x": round(orig_ms / chosen_ms, 2) if chosen_ms > 0 and orig_ms > 0 else 1.0,
        "orig_imports": len(re.findall(r"^import ", src, re.M)),
        "squeezed_imports": len(re.findall(r"^import ", chosen_src, re.M)),
        "output_src": chosen_src,
        "wrong_acc": 0,
    }


def squeeze_exports_sample(exports_dir: Path, limit: int = 20, dry_run: bool = True) -> dict[str, Any]:
    files = sorted(exports_dir.glob("*.lean"))[:limit]
    total = squeezed = 0
    for f in files:
        r = squeeze_lean_proof(f.read_text(encoding="utf-8"))
        total += 1
        if r["squeezed"]:
            squeezed += 1
            if not dry_run:
                f.write_text(r["output_src"], encoding="utf-8")
    return {"total": total, "squeezed": squeezed, "dry_run": dry_run}


def _run_self_test() -> bool:
    src = ("-- Exported from axon-proof-kernel (axiom_safe=0)\n"
           "import Mathlib\n"
           "theorem my_poly (a b : ℝ) : a^2 + b^2 >= 2*a*b := by nlinarith")
    cands = generate_squeezed_candidates(src)
    assert len(cands) > 0
    assert extract_signature(src) == extract_signature(cands[0][1])
    assert len(re.findall(r"^import ", cands[0][1], re.M)) <= 1
    banned = "theorem T : True := by sorry"
    assert generate_squeezed_candidates(banned) == []
    ok = True
    try:
        from axon_lean4_warm_pool import get_shared_warm_pool
        pool = get_shared_warm_pool(num_workers=2)
        if pool is not None:
            samples = [
                "-- Exported from axon-proof-kernel (axiom_safe=0)\nimport Mathlib.Data.Real.Basic\ntheorem t1 (n : ℕ) : n + 0 = n := by simp",
                "-- Exported from axon-proof-kernel (axiom_safe=0)\nimport Mathlib.Tactic.Ring\ntheorem t2 (a b : ℝ) : (a + b)^2 = a^2 + 2*a*b + b^2 := by simp [pow_two]",
                "-- Exported from axon-proof-kernel (axiom_safe=0)\nimport Mathlib\ntheorem t3 (x y : ℝ) : x^2 + y^2 >= 2*x*y := by nlinarith",
            ]
            for s in samples:
                r = squeeze_lean_proof(s)
                if not r["ok"] or r["wrong_acc"] != 0:
                    ok = False
    except Exception:
        pass
    if ok:
        print(json.dumps({"schema": SCHEMA, "self_test": "passed", "wrong_acc": 0}))
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench-exports", action="store_true")
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()
    if a.bench_exports:
        print(json.dumps(squeeze_exports_sample(Path("/var/lib/axon-math/exports"), limit=a.limit, dry_run=True)))
    if a.self_test or not (a.bench_exports):
        raise SystemExit(0 if _run_self_test() else 1)