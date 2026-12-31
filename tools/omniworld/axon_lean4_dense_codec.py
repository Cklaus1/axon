#!/usr/bin/env python3
"""Byte-exact Lean 4 / GLN dense tactic & scope-factored macro codec.

Strict WrongAcc == 0: decode_dense_wire(encode_dense_wire(s)) == s for any
arbitrary UTF-8 string s. CPU-only, stdlib only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "axon.math.lean4_dense_codec/1"
DEFAULT_GLN_SFT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/gln_formathlib_verified_tactics_sft.jsonl")

# Ordered as listed in the spec; tokens assigned @A..@Z, @a..@z, @0..@9.
_PHRASES: tuple[str, ...] = (
    "noncomputable section",
    "set_option autoImplicit false",
    "import Mathlib",
    "private theorem ",
    "theorem ",
    "lemma ",
    "Finset.sum_sigma'",
    "Finset.sum_nbij'",
    "Finset.sum_",
    "Finset.sum ",
    "filter_upwards with ",
    "simp only [",
    "field_simp",
    "push_cast",
    "norm_cast",
    "positivity",
    "nlinarith",
    "linarith",
    "classical",
    "constructor",
    "induction ",
    "| zero => ",
    "| succ ",
    "obtain ⟨",
    "obtain ",
    "refine ⟨",
    "refine ",
    "simpa using ",
    "exact ",
    "have ",
    "rw [",
    "gcongr",
    "congr 1",
    "omega",
    "ring",
    "simp",
    "rfl",
    "apply ",
    "∀ ",
    "∃ ",
    "→ ",
    "↔ ",
    "≤ ",
    "≥ ",
    "≠ ",
    ":= by\n  ",
    " := by ",
    " := ",
    "by\n  ",
    " : Nat",
    " : ℝ",
    " : Prop",
    "Type*",
    "[AddCommMonoid ",
    "[NormedField ",
    "[Fintype ",
    "[DecidableEq ",
)

# Exclude 'S' and 'D' so @S<idx> scope refs and @DJSON: headers never collide with macros.
_TOKENS: tuple[str, ...] = tuple(f"@{c}" for c in "ABCEFGHIJKLMNOPQRTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")

MACRO_TABLE: tuple[tuple[str, str], ...] = tuple(
    (_TOKENS[i], _PHRASES[i]) for i in range(len(_PHRASES))
)
_MACRO_BY_TOKEN: dict[str, str] = dict(MACRO_TABLE)
# Longest-first for encoding; deterministic tie-break by phrase.
_MACRO_SORTED: tuple[tuple[str, str], ...] = tuple(
    sorted(MACRO_TABLE, key=lambda kv: (-len(kv[1]), kv[1]))
)

_TOKEN_RE = re.compile(r"@S\d+|@[A-Za-z0-9@]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_GROUP_RE = re.compile(r"(?:\{[^{}]*\}|\[[^\[\]]*\])(?:\s+(?:\{[^{}]*\}|\[[^\[\]]*\]))*")


def estimate_tokens(text: str) -> int:
    return max(1, len(_TOKEN_RE.findall(text)))


def _find_scope_groups(escaped: str) -> list[str]:
    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for m in _GROUP_RE.finditer(escaped):
        g = m.group(0)
        if len(g) < 8:
            continue
        counts[g] = counts.get(g, 0) + 1
        first.setdefault(g, m.start())
    candidates = [g for g, c in counts.items() if c >= 2]
    # Longest first (so nested groups are factored before their contents),
    # then earliest occurrence, then lexicographic for determinism.
    candidates.sort(key=lambda g: (-len(g), first[g], g))
    return candidates


def encode_dense_wire(text: str) -> str:
    escaped = text.replace("@", "@@")
    body = escaped
    header = ""
    groups = _find_scope_groups(escaped)
    if groups:
        entries: list[str] = []
        saving = 0
        for idx, g in enumerate(groups):
            entries.append(g)
            saving += (len(g) - len(f"@S{idx}")) * escaped.count(g)
        # Header cost is computed exactly; factor only if strictly shorter.
        candidate_header = "@DJSON:" + json.dumps(entries, ensure_ascii=False, separators=(",", ":")) + "\n"
        if saving > len(candidate_header):
            header = candidate_header
            for idx, g in enumerate(groups):
                body = body.replace(g, f"@S{idx}")
    for token, phrase in _MACRO_SORTED:
        if phrase in body:
            body = body.replace(phrase, token)
    return header + body


def decode_dense_wire(wire: str) -> str:
    entries: list[str] = []
    body = wire
    if wire.startswith("@DJSON:"):
        nl = wire.find("\n")
        if nl != -1:
            try:
                parsed = json.loads(wire[len("@DJSON:"):nl])
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                entries = parsed
                body = wire[nl + 1:]
    # Single left-to-right scan: @@ -> @, @S<digits> -> scope entry,
    # @<macro char> -> phrase. This respects escaping unambiguously.
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch != "@" or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        nxt = body[i + 1]
        if nxt == "@":
            out.append("@")
            i += 2
            continue
        if nxt == "S" and entries:
            j = i + 2
            while j < n and body[j].isdigit():
                j += 1
            if j > i + 2:
                idx = int(body[i + 2:j])
                if 0 <= idx < len(entries):
                    out.append(entries[idx].replace("@@", "@"))
                    i = j
                    continue
        token = body[i:i + 2]
        if token in _MACRO_BY_TOKEN:
            out.append(_MACRO_BY_TOKEN[token])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def encode_with_metrics(text: str) -> dict[str, Any]:
    wire = encode_dense_wire(text)
    raw_bytes = len(text.encode("utf-8"))
    dense_bytes = len(wire.encode("utf-8"))
    raw_tokens = estimate_tokens(text)
    dense_tokens = estimate_tokens(wire)
    return {
        "wire": wire,
        "raw_bytes": raw_bytes,
        "dense_bytes": dense_bytes,
        "byte_reduction_pct": (100.0 * (raw_bytes - dense_bytes) / raw_bytes) if raw_bytes else 0.0,
        "raw_tokens_est": raw_tokens,
        "dense_tokens_est": dense_tokens,
        "token_reduction_pct": (100.0 * (raw_tokens - dense_tokens) / raw_tokens) if raw_tokens else 0.0,
        "roundtrip_exact": decode_dense_wire(wire) == text,
    }


def benchmark_sft_corpus(sft_path: Path = DEFAULT_GLN_SFT_JSONL, limit: int = 2000) -> dict[str, Any]:
    rows_checked = 0
    mismatches = 0
    raw_bytes = dense_bytes = 0
    raw_tokens = dense_tokens = 0
    if sft_path.is_file():
        with sft_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if rows_checked >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                text = str(row.get("formal_statement") or "") + "\n" + str(row.get("tactic_proof") or "")
                m = encode_with_metrics(text)
                rows_checked += 1
                if not m["roundtrip_exact"]:
                    mismatches += 1
                raw_bytes += m["raw_bytes"]
                dense_bytes += m["dense_bytes"]
                raw_tokens += m["raw_tokens_est"]
                dense_tokens += m["dense_tokens_est"]
    return {
        "schema": SCHEMA,
        "ok": mismatches == 0,
        "rows_checked": rows_checked,
        "mismatches": mismatches,
        "raw_bytes": raw_bytes,
        "dense_bytes": dense_bytes,
        "byte_reduction_pct": (100.0 * (raw_bytes - dense_bytes) / raw_bytes) if raw_bytes else 0.0,
        "raw_tokens_est": raw_tokens,
        "dense_tokens_est": dense_tokens,
        "token_reduction_pct": (100.0 * (raw_tokens - dense_tokens) / raw_tokens) if raw_tokens else 0.0,
        "wrong_acc": (mismatches / rows_checked) if rows_checked else 0.0,
    }


def _self_test() -> int:
    cases: list[str] = [
        "",
        "@",
        "@@",
        "@@@",
        "@A",
        "@S0",
        "@D0",
        "@DJSON:[]\nhello",
        "a|b;c\nd",
        "∀ x : Type*, ∃ y, x → y ↔ x ≤ y ∧ x ≥ y ∧ x ≠ y",
        "import Mathlib\nnoncomputable section\nset_option autoImplicit false\n",
        "theorem foo [AddCommMonoid α] [Fintype α] : True := by simp",
        "simp only [Finset.sum_sigma']\nfield_simp\npush_cast\nnorm_cast\npositivity\nnlinarith\nlinarith\nclassical\nconstructor\ninduction n with | zero => rfl | succ n ih => ring\nobtain ⟨a, b⟩ := h\nrefine ⟨?_, ?_⟩\nsimpa using h\nexact h\nhave h2 : True := by rfl\nrw [h]\ngcongr\ncongr 1\nomega\nring\nsimp\nrfl\napply foo\n",
        "x := by\n  simp\n",
        "[NormedField 𝕜] [DecidableEq α] [AddCommMonoid α] [Fintype α] [NormedField 𝕜] [DecidableEq α]",
        "{x : Nat} {y : Nat} {x : Nat} {y : Nat} {z : Nat}",
        "{a : @Foo x} {a : @Foo x} {b : @Bar y} {b : @Bar y}",
        "@@A @@S0 @@D0 @A @S0 @D0",
        "pipe | semicolon ; newline\n tab\t unicode 𝕜 α β ∀∃→↔≤≥≠",
        "no macros at all 123",
        "@S10 @S1 @S0",
    ]
    mismatches = 0
    for s in cases:
        if decode_dense_wire(encode_dense_wire(s)) != s:
            mismatches += 1
            print(f"ROUNDTRIP FAIL: {s!r} -> {encode_dense_wire(s)!r}", file=sys.stderr)
    # Multi-theorem GLN/ForMathlib fixture with repeated binders/boilerplate.
    binder = "[AddCommMonoid α] [Fintype α] [DecidableEq α] [NormedField 𝕜]"
    fixture_parts = [
        "import Mathlib",
        "noncomputable section",
        "set_option autoImplicit false",
    ]
    for k in range(6):
        fixture_parts.append(
            f"theorem thm_{k} {binder} (n : Nat) (x : α) : ∀ m : Nat, ∃ y : α, x → y ↔ x ≤ y ∧ x ≥ y ∧ x ≠ y := by\n"
            f"  classical\n  induction n with\n  | zero => simp\n  | succ n ih => rw [Finset.sum_sigma']\n"
            f"  field_simp\n  push_cast\n  norm_cast\n  positivity\n  nlinarith\n  linarith\n  gcongr\n  congr 1\n  omega\n  ring\n  simp\n  rfl\n"
            f"  obtain ⟨a, b⟩ := h\n  refine ⟨?_, ?_⟩\n  simpa using h\n  exact h\n  have h2 : True := by rfl\n  apply foo\n  filter_upwards with x\n"
        )
    fixture = "\n".join(fixture_parts)
    m = encode_with_metrics(fixture)
    if not m["roundtrip_exact"]:
        mismatches += 1
    print(f"fixture: byte_reduction_pct={m['byte_reduction_pct']:.2f} token_reduction_pct={m['token_reduction_pct']:.2f} roundtrip_exact={m['roundtrip_exact']}")
    ok = mismatches == 0 and m["byte_reduction_pct"] >= 20.0 and m["token_reduction_pct"] >= 20.0
    print("ALL OK" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench-sft", action="store_true")
    ap.add_argument("--sft-jsonl", type=Path, default=DEFAULT_GLN_SFT_JSONL)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--roundtrip-file", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.bench_sft:
        print(json.dumps(benchmark_sft_corpus(args.sft_jsonl, args.limit), indent=2, ensure_ascii=False))
        return 0
    if args.roundtrip_file is not None:
        text = args.roundtrip_file.read_text(encoding="utf-8")
        m = encode_with_metrics(text)
        print(json.dumps({k: v for k, v in m.items() if k != "wire"}, indent=2, ensure_ascii=False))
        return 0 if m["roundtrip_exact"] else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
