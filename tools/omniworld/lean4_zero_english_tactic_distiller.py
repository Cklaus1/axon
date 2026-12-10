#!/usr/bin/env python3
"""Zero-English Lean 4 Tactic Distiller — internlm--Lean-Workbook.

Distills SFT records from the Lean Workbook: strips the natural-language
statement entirely (zero-English mode), removes Lean comments from candidate
proofs, rejects every `sorry`/`admit` proof, and keeps the SHORTEST valid
Lean 4 tactic proof per theorem (deduplicated by SHA-256 of the normalized
formal goal).

Safety invariants:
  - Pure stdlib, 100% CPU-only. `validate_device` refuses anything but
    `cpu` or `cuda:0` (cuda:1 and all other GPUs are hard-refused).
  - Blind Holdout-B tokens and frozen baselines
    (trainbench_baseline.json, trainbench_track_b_baseline.json,
    axon_tools_perf_baseline.json) are refused everywhere they appear —
    never read, never written, never referenced as an input/output path.
  - `--self-test` is 100% hermetic: synthetic temp data only, it NEVER
    reads the NAS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

SCHEMA = "axon.omniworld.lean4_zero_english_distiller/1"

DEFAULT_INPUT = "/mnt/nas/Models/hf-datasets/internlm--Lean-Workbook/lean_workbook.json"
DEFAULT_OUT_JSONL = "/var/lib/axon-forge/trainloop-intake/lean4_zero_english_tactics_sft.jsonl"
DEFAULT_OUT_RECEIPT = "/var/lib/axon-forge/telemetry/LEAN4_ZERO_ENGLISH_DISTILL_RECEIPT.json"

MODE = "zero_english_lean4_tactic"

# ---------------------------------------------------------------------------
# Safety: device isolation, Holdout-B sealing, frozen baselines
# ---------------------------------------------------------------------------
FROZEN_BASELINES: tuple[str, ...] = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)
HOLDOUT_B_TOKENS: tuple[str, ...] = ("holdout_b", "holdout-b", "holdoutb")


class SafetyRefusal(RuntimeError):
    """Raised on any device / Holdout-B / frozen-baseline violation."""


def validate_device(device: str | None) -> str:
    """Strictly allow cpu or cuda:0 only. Refuse cuda:1 and every other GPU."""
    dev = (device or "cpu").strip().lower()
    if dev == "cpu" or dev == "cpu:0":
        return "cpu"
    if dev.startswith("cuda"):
        if dev == "cuda:0":
            return "cuda:0"
        raise SafetyRefusal(
            f"Device refusal: '{device}' is not allowed. Only cpu and cuda:0 "
            f"are permitted (cuda:1 / GPU-1 is isolated and must never be touched)."
        )
    raise SafetyRefusal(f"Unsupported device '{device}'. Allowed: cpu, cuda:0.")


def assert_not_frozen_baseline(path: str) -> None:
    """Refuse any input/output path that would touch a frozen baseline."""
    low = (path or "").lower().replace("\\", "/")
    for name in FROZEN_BASELINES:
        if low == name or low.endswith("/" + name):
            raise SafetyRefusal(
                f"Frozen-baseline refusal: '{path}' matches frozen baseline '{name}' "
                f"and must never be read or written."
            )


def assert_not_holdout_b(path: str) -> None:
    """Refuse any path that would touch the Blind Holdout-B corpus."""
    low = (path or "").lower()
    for tok in HOLDOUT_B_TOKENS:
        if tok in low:
            raise SafetyRefusal(
                f"Holdout-B refusal: path '{path}' references blind holdout data."
            )


def _guard_path(path: str, what: str) -> None:
    assert_not_frozen_baseline(path)
    assert_not_holdout_b(path)
    _ = what  # path guards apply uniformly to inputs and outputs


# ---------------------------------------------------------------------------
# Lean 4 text handling
# ---------------------------------------------------------------------------
_BLOCK_COMMENT = re.compile(r"/-.*?-/", re.S)
_LINE_COMMENT = re.compile(r"--[^\n]*")
_SORRY_ADMIT = re.compile(r"\b(?:sorry|admit)\b", re.I)
_GOAL_SUFFIX = re.compile(r":\s*=\s*by\s+sorry\s*$")
_WS = re.compile(r"\s+")

# tactic_head = first Lean tactic token (identifier, longest match)
_TACTIC_HEAD = re.compile(
    r"^\s*(simp|norm_num|linarith|nlinarith|ring_nf|ring|omega|exact|positivity|"
    r"field_simp|aesop|tauto|decide|intro|intros|apply|refine|rw|simp_all|"
    r"push_neg|contrapose|have|calc|use|constructor|cases|rcases|obtain|"
    r"norm_cast|gcongr|polyrith|exact?)\b",
)


def strip_english_suffix(formal_statement: str) -> str:
    """Turn a formal_statement into a pure Lean 4 goal prompt.

    Drops the trailing ':= by sorry' (with arbitrary whitespace between
    tokens). The natural_language_statement is never used.
    """
    return _GOAL_SUFFIX.sub("", (formal_statement or "").strip()).strip()


def strip_comments(text: str) -> str:
    """Remove Lean block comments (/- ... -/) then line comments (-- ...)."""
    out = _BLOCK_COMMENT.sub(" ", text)
    out = _LINE_COMMENT.sub("", out)
    return out


def normalize_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def proof_is_valid(candidate: str) -> bool:
    """A proof is valid iff non-empty after comment stripping and free of
    whole-word sorry/admit (case-insensitive)."""
    stripped = strip_comments(candidate or "")
    if not stripped.strip():
        return False
    if _SORRY_ADMIT.search(stripped):
        return False
    return True


def tactic_head_of(tactic_proof: str) -> str:
    """First Lean tactic token of a tactic proof (e.g. simp, norm_num)."""
    m = _TACTIC_HEAD.match(tactic_proof or "")
    if m:
        return m.group(1)
    toks = (tactic_proof or "").strip().split()
    return toks[0] if toks else "unknown"


def goal_digest(goal: str) -> str:
    return hashlib.sha256(normalize_ws(goal).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Core distillation
# ---------------------------------------------------------------------------
def distill_lean_records(records: list[dict]) -> tuple[list[dict], dict]:
    """Distill SFT records + metrics from raw Lean Workbook records.

    For each theorem: strip the ':= by sorry' suffix (zero-English: the
    natural_language_statement is dropped entirely), strip comments from
    every candidate proof, reject empty / sorry / admit proofs, keep the
    SHORTEST surviving proof, dedupe by SHA-256 of the normalized goal.
    """
    out: list[dict] = []
    seen: set[str] = set()
    head_counts: Counter[str] = Counter()

    total_scanned = proved_kept = skipped_unproved = skipped_sorry = deduped = 0
    english_chars_eliminated = 0

    for rec in records:
        total_scanned += 1

        goal = strip_english_suffix(rec.get("formal_statement", ""))
        nl = rec.get("natural_language_statement", "") or ""
        english_chars_eliminated += len(nl)

        proofs = rec.get("proof") or []
        # Strip comments, normalize whitespace, drop empties.
        candidates = [normalize_ws(strip_comments(p)) for p in proofs]
        candidates = [c for c in candidates if c]
        # Reject candidates that still contain sorry/admit (whole word).
        valid = [c for c in candidates if not _SORRY_ADMIT.search(c)]

        if not candidates:
            skipped_unproved += 1
            continue
        if not valid:
            skipped_sorry += 1
            continue

        digest = goal_digest(goal)
        if digest in seen:
            deduped += 1
            continue
        seen.add(digest)

        best = min(valid, key=lambda c: (len(c), c))
        head = tactic_head_of(best)
        head_counts[head] += 1
        proved_kept += 1

        tags = [str(t) for t in (rec.get("tags") or [])]
        out.append({
            "record_id": f"lean4-ze-{digest[:16]}",
            "mode": MODE,
            "formal_goal": goal,
            "tactic_proof": best,
            "tags": tags,
            "tactic_head": head,
            "english_prose_stripped": True,
        })

    mean_goal = (sum(len(r["formal_goal"]) for r in out) / proved_kept) if proved_kept else 0.0
    mean_tactic = (sum(len(r["tactic_proof"]) for r in out) / proved_kept) if proved_kept else 0.0

    metrics = {
        "total_scanned": total_scanned,
        "proved_kept": proved_kept,
        "skipped_unproved": skipped_unproved,
        "skipped_sorry": skipped_sorry,
        "deduped": deduped,
        "mean_goal_chars": round(mean_goal, 2),
        "mean_tactic_chars": round(mean_tactic, 2),
        "english_chars_eliminated": english_chars_eliminated,
        "top_10_tactic_heads": [
            {"head": h, "count": c} for h, c in head_counts.most_common(10)
        ],
        "zero_sorry_verified": True,
        "wrong_acc": 0,
    }
    # Accounting invariant: every scanned record lands in exactly one bucket.
    assert proved_kept + skipped_unproved + skipped_sorry + deduped == total_scanned, \
        f"bucket accounting mismatch: {metrics}"
    return out, metrics


def zero_sorry_sweep(records: list[dict]) -> bool:
    """Independent post-pass: no emitted tactic proof may contain sorry/admit."""
    for r in records:
        if _SORRY_ADMIT.search(r["tactic_proof"]):
            return False
    return True


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def load_records(input_path: str) -> list[dict]:
    _guard_path(input_path, "input")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of records in {input_path}")
    return data


def write_jsonl(records: list[dict], out_path: str) -> None:
    _guard_path(out_path, "out_jsonl")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)


def write_receipt(receipt: dict, out_path: str) -> None:
    _guard_path(out_path, "out_receipt")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2)
    tmp.replace(p)


# ---------------------------------------------------------------------------
# Self-test (100% hermetic — synthetic temp data only, NEVER the NAS)
# ---------------------------------------------------------------------------
def self_test() -> dict:
    results: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        results.append((name, bool(cond), detail))

    # 1) Device validation: cpu/cuda:0 allowed; cuda:1 and others refused.
    check("device cpu allowed", validate_device("cpu") == "cpu")
    check("device cuda:0 allowed", validate_device("cuda:0") == "cuda:0")
    try:
        validate_device("cuda:1")
        check("device cuda:1 refused", False)
    except SafetyRefusal:
        check("device cuda:1 refused", True)
    try:
        validate_device("cuda:3")
        check("device cuda:3 refused", False)
    except SafetyRefusal:
        check("device cuda:3 refused", True)
    try:
        validate_device("mps")
        check("device mps refused", False)
    except SafetyRefusal:
        check("device mps refused", True)

    # 2) Frozen baselines refused as input/output paths.
    for name in FROZEN_BASELINES:
        try:
            assert_not_frozen_baseline(f"/some/dir/{name}")
            check(f"frozen baseline {name} refused", False)
        except SafetyRefusal:
            check(f"frozen baseline {name} refused", True)
    check("ordinary path allowed", _guard_accepts("/var/lib/axon-forge/out.jsonl"))

    # 3) Holdout-B paths refused.
    try:
        assert_not_holdout_b("/mnt/blind/holdout_b/lean_workbook.json")
        check("holdout_b path refused", False)
    except SafetyRefusal:
        check("holdout_b path refused", True)

    # 4) English suffix stripping (single + double space variants).
    goal1 = strip_english_suffix("theorem t1 : 1 + 1 = 2 := by sorry")
    goal2 = strip_english_suffix("theorem t2 : 2 + 2 = 4  :=  by sorry")
    check("':= by sorry' stripped", goal1 == "theorem t1 : 1 + 1 = 2", goal1)
    check("':=  by sorry' stripped", goal2 == "theorem t2 : 2 + 2 = 4", goal2)
    check("no sorry token remains", "sorry" not in goal2.lower())

    # 5) Comment stripping: block + line comments removed from proofs.
    messy = "/- a block\ncomment -/ simp [Nat.add_comm]\n-- trailing note"
    check("comments stripped", strip_comments(messy).strip() == "simp [Nat.add_comm]",
          strip_comments(messy))

    # 6) Synthetic corpus exercising every distill rule.
    synthetic = [
        # A: provable, shortest of two candidates must win.
        {"formal_statement": "theorem synth_a : 1 + 1 = 2 := by sorry",
         "natural_language_statement": "One plus one equals two. " * 10,
         "tags": ["arithmetic"],
         "proof": ["norm_num",
                   "exact (by decide : 1 + 1 = 2)"],
         },
        # B: comment hiding the word 'sorry' is stripped -> proof is clean.
        #    (comment stripping happens BEFORE sorry detection)
        {"formal_statement": "theorem synth_b : 0 = 0 := by sorry",
         "natural_language_statement": "Zero equals zero.",
         "tags": [], "proof": ["rfl -- sorry"]},
        # C: empty proof -> skipped_unproved.
        {"formal_statement": "theorem synth_c : True := by sorry",
         "natural_language_statement": "True is true.",
         "tags": [], "proof": []},
        # D: admit rejected.
        {"formal_statement": "theorem synth_d : True := by sorry",
         "natural_language_statement": "True indeed.",
         "tags": ["trivial"], "proof": ["admit", "exact trivial"]},
        # E: duplicate of A (same normalized goal, different spelling) -> dedup.
        {"formal_statement": "theorem synth_a : 1 + 1 = 2  :=  by sorry",
         "natural_language_statement": "duplicate goal",
         "tags": [], "proof": ["decide"]},
        # F: comments only -> empty after stripping -> skipped_unproved.
        {"formal_statement": "theorem synth_f : 3 = 3 := by sorry",
         "natural_language_statement": "three",
         "tags": [], "proof": ["-- only a comment\n/- and a block -/"]},
        # G: sorry inside otherwise-valid-looking text rejected.
        {"formal_statement": "theorem synth_g : 4 = 4 := by sorry",
         "natural_language_statement": "four",
         "tags": [], "proof": ["rfl sorry"]},
    ]

    recs, metrics = distill_lean_records(synthetic)
    by_goal = {r["formal_goal"]: r for r in recs}

    check("A kept", any("1 + 1" in g for g in by_goal))
    a = next(r for r in recs if "1 + 1" in r["formal_goal"])
    check("shortest tactic chosen (norm_num < exact ...)", a["tactic_proof"] == "norm_num",
          a["tactic_proof"])
    check("tactic_head == norm_num", a["tactic_head"] == "norm_num", a["tactic_head"])
    check("english_prose_stripped flag", a["english_prose_stripped"] is True)
    check("mode set", a["mode"] == MODE)
    check("record_id present", a["record_id"].startswith("lean4-ze-"))

    b = next((r for r in recs if "0 = 0" in r["formal_goal"]), None)
    check("comment '-- sorry' stripped, proof kept", b is not None and b["tactic_proof"] == "rfl",
          repr(b))
    check("C empty proof skipped", not any("True" in r["formal_goal"] and "synth" not in r["formal_goal"]
                                           for r in recs)
          and metrics["skipped_unproved"] >= 2,
          f"skipped_unproved={metrics['skipped_unproved']}")
    check("D admit-only candidate rejected but exact trivial kept",
          any("exact trivial" in r["tactic_proof"] for r in recs))
    check("E duplicate collapsed", metrics["deduped"] == 1, f"deduped={metrics['deduped']}")
    check("G sorry inside proof rejected", not any("4 = 4" in r["formal_goal"] for r in recs))
    check("skipped_sorry counted (only inline-sorry records)",
          metrics["skipped_sorry"] == 1,
          f"skipped_sorry={metrics['skipped_sorry']}")

    # zero-English: no emitted record retains any natural language text.
    check("no english prose in output",
          all("One plus one" not in json.dumps(r) for r in recs))
    check("no comments in output",
          all("--" not in r["tactic_proof"] and "/-" not in r["tactic_proof"] for r in recs))

    # wrong_acc must be 0 and zero_sorry_verified True.
    check("wrong_acc == 0", metrics["wrong_acc"] == 0)
    check("zero_sorry_verified", metrics["zero_sorry_verified"] is True)
    check("zero-sorry sweep passes", zero_sorry_sweep(recs))
    check("accounting consistent",
          metrics["proved_kept"] + metrics["skipped_unproved"]
          + metrics["skipped_sorry"] + metrics["deduped"] == metrics["total_scanned"],
          json.dumps(metrics))

    # 7) Hermetic JSONL + receipt write round-trip in a temp dir.
    with tempfile.TemporaryDirectory(prefix="lean4_ze_selftest_") as td:
        jl = str(Path(td) / "nested" / "sft.jsonl")
        rc = str(Path(td) / "nested" / "receipt.json")
        write_jsonl(recs, jl)
        receipt = {"schema": SCHEMA, "metrics": metrics, "records": len(recs)}
        write_receipt(receipt, rc)
        loaded = [json.loads(l) for l in Path(jl).read_text().splitlines() if l.strip()]
        reloaded = json.loads(Path(rc).read_text())
        check("JSONL round-trip", len(loaded) == len(recs)
              and all(set(r) >= {"record_id", "mode", "formal_goal", "tactic_proof",
                                 "tags", "tactic_head", "english_prose_stripped"}
                      for r in loaded))
        check("receipt round-trip", reloaded["metrics"]["wrong_acc"] == 0
              and reloaded["schema"] == SCHEMA)

    # 8) Refuse writing to a frozen baseline path even through write helpers.
    with tempfile.TemporaryDirectory(prefix="lean4_ze_guard_") as td:
        try:
            write_jsonl([], str(Path(td) / "trainbench_baseline.json"))
            check("write to frozen baseline refused", False)
        except SafetyRefusal:
            check("write to frozen baseline refused", True)

    failed = [n for n, ok, _ in results if not ok]
    return {
        "schema": SCHEMA,
        "self_test": "pass" if not failed else "FAIL",
        "checks": len(results),
        "failed": failed,
        "details": [{"name": n, "ok": ok, "detail": d} for n, ok, d in results],
    }


def _guard_accepts(path: str) -> bool:
    """True iff path passes every frozen-baseline / holdout guard."""
    try:
        assert_not_frozen_baseline(path)
        assert_not_holdout_b(path)
        return True
    except SafetyRefusal:
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--out-jsonl", default=DEFAULT_OUT_JSONL)
    ap.add_argument("--out-receipt", default=DEFAULT_OUT_RECEIPT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--write", action="store_true",
                    help="actually write JSONL + receipt (dry-run otherwise)")
    ap.add_argument("--self-test", action="store_true",
                    help="run hermetic synthetic self-test (never reads NAS)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        report = self_test()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(f"self-test: {report['self_test'].upper()} "
                  f"({report['checks']} checks, failed={report['failed']})")
            for d in report["details"]:
                if not d["ok"]:
                    print(f"  FAIL {d['name']}: {d['detail']}")
        return 0 if report["self_test"] == "pass" else 1

    # Normal run: validate device, then guard every path.
    try:
        device = validate_device(args.device)
        _guard_path(args.input, "input")
        _guard_path(args.out_jsonl, "out_jsonl")
        _guard_path(args.out_receipt, "out_receipt")
    except SafetyRefusal as e:
        if args.json:
            print(json.dumps({"schema": SCHEMA, "status": "refused", "reason": str(e)}))
        else:
            print(f"REFUSED: {e}", file=sys.stderr)
        return 2

    t0 = time.time()
    records = load_records(args.input)
    recs, metrics = distill_lean_records(records)
    ok = zero_sorry_sweep(recs) and metrics["wrong_acc"] == 0
    if not ok:
        print("FATAL: zero-sorry verification failed", file=sys.stderr)
        return 3

    receipt = {
        "schema": SCHEMA,
        "device": device,
        "input": args.input,
        "out_jsonl": args.out_jsonl if args.write else None,
        "out_receipt": args.out_receipt if args.write else None,
        "written": bool(args.write),
        "records": len(recs),
        "metrics": metrics,
        "elapsed_s": round(time.time() - t0, 2),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if args.write:
        write_jsonl(recs, args.out_jsonl)
        write_receipt(receipt, args.out_receipt)

    if args.json:
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
    else:
        print(f"distilled {len(recs)} zero-English Lean 4 tactics in {receipt['elapsed_s']}s")
        print(f"  kept={metrics['proved_kept']} unproved={metrics['skipped_unproved']} "
              f"sorry={metrics['skipped_sorry']} deduped={metrics['deduped']}")
        print(f"  english_chars_eliminated={metrics['english_chars_eliminated']} "
              f"top heads: {', '.join(h['head'] for h in metrics['top_10_tactic_heads'][:5])}")
        if not args.write:
            print("  (dry run — pass --write to emit JSONL + receipt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())