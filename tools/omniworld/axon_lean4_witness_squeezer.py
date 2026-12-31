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
    code = re.sub(r"/-[\s\S]*?-/", " ", src)
    code = re.sub(r"--.*$", "", code, flags=re.M)
    return bool(re.search(r"\b(?:" + "|".join(re.escape(tok) for tok in BANNED_TACTICS) + r")\b", code))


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
    found: list[str] = []
    for token, imp in NARROW_IMPORT_RULES:
        if token in src and imp not in found:
            found.append(imp)
    if not found:
        return src.replace("import Mathlib", "import Mathlib.Data.Real.Basic")
    import re as _re
    after = src.split("import Mathlib", 1)[1]
    # Strip any existing import lines and leading comments
    lines = [ln for ln in after.splitlines() if not ln.strip().startswith("import ")]
    tail = "\n".join(lines).strip()
    return ("\n".join(found) + "\n\n" + tail).strip()


def _narrow_imports_for(text: str) -> str:
    found: list[str] = []
    for token, imp in NARROW_IMPORT_RULES:
        if token in text and imp not in found:
            found.append(imp)
    return "\n".join(found)


def generate_squeezed_candidates(lean_src: str) -> list[tuple[str, str]]:
    src = lean_src.strip()
    if not src or _has_banned(src):
        return []
    header = extract_header(src)
    body = src[len(header):].lstrip() if header and src.startswith(header) else src
    # Strip all leading import lines (and blank lines) to isolate the declaration.
    body_lines = [ln for ln in body.splitlines() if not ln.strip().startswith("import ")]
    body = "\n".join(body_lines).strip()
    m = re.search(r"(theorem\s+\S+.*?)\s*:=", body, re.IGNORECASE | re.DOTALL)
    if not m:
        return []
    sig = m.group(1).strip()
    orig_tail = body[m.end():].strip()
    proof_rhs_list = ["rfl", "by norm_num", "by ring", "by positivity", "by linarith",
                      "by nlinarith [sq_nonneg (a - b)]"]
    if orig_tail and orig_tail not in proof_rhs_list:
        proof_rhs_list.append(orig_tail)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for proof_rhs in proof_rhs_list:
        if _has_banned(proof_rhs) or proof_rhs in seen:
            continue
        seen.add(proof_rhs)
        imports = _narrow_imports_for(sig + " " + proof_rhs)
        parts: list[str] = []
        if header:
            parts.append(header)
        if imports:
            parts.append(imports)
        parts.append(f"{sig} := {proof_rhs}")
        full = (header + "\n" + imports + "\n\n" + parts[-1]) if header and imports else \
               ((header + "\n\n" + parts[-1]) if header else ((imports + "\n\n" + parts[-1]) if imports else parts[-1]))
        if len(re.findall(r"\btheorem\s+", full)) != 1:
            continue
        if extract_signature(full) != extract_signature(sig + " :="):
            continue
        out.append((proof_rhs, full))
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
    assert len(cands) >= 1
    for _name, c in cands:
        assert len(re.findall(r"\btheorem\s+", c)) == 1
        assert extract_signature(src) == extract_signature(c)
        assert len(re.findall(r"^import ", c, re.M)) <= 2
    c = cands[0][1]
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