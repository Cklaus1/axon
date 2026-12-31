#!/usr/bin/env python3
"""Axon Math Honest Impact Rubric (`I0–I5`) & High-Impact Discovery Ledger (`I3+`).

Grades every Axon Math discovery with deterministic, non-inflatable gates so routine
synthetic mutations and finite-size instances (`I0`) never masquerade as system-level
engineering wins (`I3`), external publishable proofs/audits (`I4`), or frontier
breakthroughs (`I5`).

Tiers:
  I0 (0.00-0.25): Training / Instance — vacuous, disproved, unsolved OPEN_*, synthetic,
                  or finite-size witnesses (e.g. `graceful.prufer_n12_*`, small `decide`).
  I1 (0.30-0.45): Known / Routine — trivial 1-step tactic (`Rfl`/`NormNum`/`Positivity`/
                  `Tauto`/basic `Linarith`) or textbook/benchmark exercises (`minif2f`,
                  `lean_workbook`, `mathd_*`, `amc12*`, `aime*`, `imo_*`, base suite).
  I2 (0.50-0.65): Novel Internal Lemma — non-synthetic, Layer-0 verified, universal,
                  non-benchmark lemma proved by a non-trivial engine (SOS/Putinar/LDLT/
                  Gröbner/C3/LRAT/Induction/O5/O6), e.g., cross-domain `dream.*` or
                  arXiv helper lemmas without proven downstream impact yet.
  I3 (0.70-0.84): Actionable System Impact — Layer-0 verified `METAL_CERTIFIED`,
                  `CRYPTO_HOLE_FOUND` on reference/internal audit suite, sharp extremal
                  constant with matching `O1` tightness witness, or explicit downstream
                  artifact/bound tightening (`downstream_artifact` / `tightens_bound_for`).
  I4 (0.85-0.94): Publishable / External Audit Finding — Layer-0 verified non-trivial
                  proof of external `google-deepmind/formal-conjectures` or `PutnamBench`
                  (`lean_pull.*` / `github:`), deep arXiv proof with `independent_lean4_ok`,
                  or `CRYPTO_HOLE_FOUND` on an external third-party target (`external_target`).
  I5 (0.95-1.00): Frontier Breakthrough — Layer-0 verified AND independently checked by
                  the Lean 4 kernel (`lean_kernel_verified=True`) AND explicitly linked to
                  a recognized open conjecture (`open_conjecture_ref`).
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.impact_rubric/1"

DEFAULT_DISCOVERIES_DIR = Path("/var/lib/axon-math/discoveries")
DEFAULT_FRONTIER_THEOREMS = DEFAULT_DISCOVERIES_DIR / "frontier_theorems.jsonl"
DEFAULT_DREAMED_THEOREMS = DEFAULT_DISCOVERIES_DIR / "dreamed_theorems.jsonl"
DEFAULT_FRONTIER_EXTREMAL = DEFAULT_DISCOVERIES_DIR / "frontier_extremal_and_open.jsonl"
DEFAULT_HIGH_IMPACT_LEDGER = DEFAULT_DISCOVERIES_DIR / "HIGH_IMPACT_LEDGER.jsonl"
DEFAULT_IMPACT_SUMMARY = Path("/var/lib/axon-forge/telemetry/AXON_MATH_IMPACT_SUMMARY.json")

TIER_LABELS: dict[str, str] = {
    "I0": "Training / Instance",
    "I1": "Known / Routine",
    "I2": "Novel Internal Lemma",
    "I3": "Actionable System Impact",
    "I4": "Publishable / External Audit Finding",
    "I5": "Frontier Breakthrough",
}

_BENCHMARK_PREFIXES = (
    "mathd_",
    "amc12",
    "amc10",
    "aime",
    "imo_",
    "algebra_",
    "induction_",
    "numbertheory_",
    "lean_workbook",
    "minif2f",
)

_BASE_SUITE_PREFIXES = (
    "ai.",
    "rsi.",
    "crypto.base.",
    "crypto.sbox.",
    "std.",
)

_NONTRIVIAL_METHOD_TOKENS = (
    "sos",
    "ldlt",
    "putinar",
    "nlinarith",
    "groebner",
    "cofactor",
    "c3",
    "c2",
    "c1",
    "lrat",
    "lll",
    "induction",
    "o5:",
    "o5b",
    "o5c",
    "o6",
    "o3b",
    "bigrat",
    "fieldsimp",
    "univariatepolydiv",
    "extremal",
    "r1cs",
    "pqc",
    "lipmaamoriai",
    "wiener",
    "fermat",
    "metal",
    "divisorenum",
    "ring",
    "poly_cofactor",
    "geometrypartition",
    "statemachine",
)

SFT_PRIORITY_WEIGHTS: dict[str, int] = {
    "I0": 0,
    "I1": 1,
    "I2": 2,
    "I3": 4,
    "I4": 8,
    "I5": 16,
}

IMPACT_STEERING_WEIGHTS: dict[str, float] = {
    "I0": 0.0,
    "I1": 0.25,
    "I2": 1.0,
    "I3": 3.0,
    "I4": 6.0,
    "I5": 10.0,
}

ECOSYSTEM_SUBSYSTEMS: tuple[str, ...] = (
    "loopgate",
    "meta_exec",
    "axon_os",
    "axon_cyber",
    "axon_lang",
    "axon_gfx",
    "cerebuild",
    "cereworld",
    "archevolve",
    "cere",
    "axon_metal",
    "cyber_crypto",
    "compression",
)


def sft_priority_weight(tier: str) -> int:
    """Training sample priority weight derived from `I0..I5` impact tier."""
    return int(SFT_PRIORITY_WEIGHTS.get(str(tier or "I0").upper(), 1))


def impact_steering_weight(tier: str) -> float:
    """Search/dreaming UCB steering weight derived from `I0..I5` impact tier."""
    return float(IMPACT_STEERING_WEIGHTS.get(str(tier or "I0").upper(), 0.25))


def intake_candidate_priority_key(cand: dict[str, Any]) -> tuple[int, int, str]:
    """Sort key putting `I4`-eligible external formal-conjectures/Putnam/Lean-backed papers first."""
    name = str(cand.get("name") or "")
    paper_id = str(cand.get("paper_id") or "")
    tags = {str(t).lower() for t in (cand.get("lab_tags") or [])}
    if name.startswith("lean_pull.mathlib4.") or paper_id.startswith("mathlib4:"):
        bucket = 1  # mathlib4 library lemmas: capped at I2, below I4 open conjectures/Putnam
    elif name.startswith("lean_pull.") or paper_id.startswith("github:"):
        bucket = 0  # I4-eligible formal-conjectures / PutnamBench direct Lean theorems
    elif paper_id.startswith("arxiv:") and (tags & {"deepmind", "anthropic", "openai", "lean", "putnam"}):
        bucket = 1  # Frontier lab / Lean-tagged arXiv conjectures
    elif paper_id.startswith("arxiv:"):
        bucket = 2
    else:
        bucket = 3
    return (bucket, -len(tags), name)

_TRIVIAL_METHOD_TOKENS = (
    "rfl",
    "norm_num",
    "normnum",
    "positivity",
    "tauto",
    "exact_farkas_linarith",
    "linarith_trivial",
)


def _save_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _save_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _record_dedup_key(rec: dict[str, Any]) -> str:
    sh = str(rec.get("statement_sha256") or "").strip()
    if sh:
        return f"sha:{sh}"
    rid = str(rec.get("id") or rec.get("name") or "").strip()
    stmt = str(rec.get("statement") or rec.get("goal") or "").strip()
    return f"id:{rid}|stmt:{stmt}"


def _is_finite_instance(rec_id: str, statement: str, method: str) -> bool:
    rid_l = rec_id.lower()
    stmt_l = statement.lower()
    meth_l = method.lower()
    if rid_l.startswith("graceful.") or "gracefultree(" in stmt_l:
        return True
    if "prufer_n" in rid_l or "spider_2_2_2" in rid_l or "lobster_n" in rid_l:
        return True
    if "bounded_nat_decide" in meth_l and "all " not in stmt_l:
        return True
    return False


def _is_nontrivial_method(method: str) -> bool:
    ml = method.lower()
    return any(tok in ml for tok in _NONTRIVIAL_METHOD_TOKENS)


def _is_trivial_method(method: str) -> bool:
    ml = method.lower()
    if not ml:
        return False
    if _is_nontrivial_method(ml):
        return False
    return any(tok in ml for tok in _TRIVIAL_METHOD_TOKENS)


def _is_benchmark_or_base(rec_id: str, domain: str) -> bool:
    rid_l = rec_id.lower()
    dom_l = domain.lower()
    if dom_l in ("minif2f_validation", "minif2f_test", "lean_workbook"):
        return True
    if rid_l.startswith(_BENCHMARK_PREFIXES):
        return True
    if rid_l.startswith(_BASE_SUITE_PREFIXES):
        return True
    return False


def grade_discovery_impact(rec: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade a discovery record into strict tiers `I0..I5`."""
    rec_id = str(rec.get("id") or rec.get("name") or "").strip()
    kind = str(rec.get("kind") or "THEOREM_PROVED").strip().upper()
    domain = str(rec.get("domain") or "frontier_math").strip()
    statement = str(rec.get("statement") or rec.get("goal") or "").strip()
    method = str(rec.get("method") or rec.get("verified_method") or "").strip()
    paper_id = str(rec.get("paper_id") or "").strip()
    is_synth = bool(rec.get("is_synthetic")) or rec_id.lower().startswith("synth.")
    layer0_ok = bool(rec.get("layer0_verified", False))
    non_trivial = bool(rec.get("non_trivial", True))
    lean_kernel_ok = bool(rec.get("lean_kernel_verified", False))
    independent_lean4_ok = bool(rec.get("independent_lean4_ok", False))
    external_target = bool(rec.get("external_target", False))
    open_conjecture_ref = str(rec.get("open_conjecture_ref") or "").strip()
    downstream_artifact = str(rec.get("downstream_artifact") or rec.get("tightens_bound_for") or "").strip()

    reasons: list[str] = []

    def _pack(tier: str, score: float) -> dict[str, Any]:
        rank = int(tier[1])
        return {
            "impact_tier": tier,
            "impact_rank": rank,
            "impact_label": TIER_LABELS[tier],
            "impact_score": round(max(0.0, min(1.0, score)), 3),
            "impact_reasons": reasons,
            "high_impact": rank >= 3,
        }

    # --- Hard I0 Gates (Vacuous / Unverified / Disproved / Open / Synthetic / Finite Witness) ---
    if kind == "VACUOUS_REJECTED" or not non_trivial:
        reasons.append("vacuous_or_trivial_rejected")
        return _pack("I0", 0.0)

    if kind.startswith("OPEN_") or kind == "UNSOLVED":
        reasons.append("unsolved_open_conjecture")
        return _pack("I0", 0.10)

    if kind == "CONJECTURE_DISPROVED":
        reasons.append("o1_counterexample_training_signal")
        return _pack("I0", 0.15)

    if not layer0_ok:
        reasons.append("not_layer0_verified")
        return _pack("I0", 0.05)

    if is_synth:
        reasons.append("synthetic_curriculum_mutation")
        return _pack("I0", 0.18)

    if _is_finite_instance(rec_id, statement, method):
        reasons.append("finite_size_instance_witness")
        return _pack("I0", 0.25)

    nontrivial_m = _is_nontrivial_method(method)
    trivial_m = _is_trivial_method(method)

    # --- I5: Frontier Breakthrough (strictest gate: Layer-0 + Lean 4 kernel + open conjecture ref) ---
    if lean_kernel_ok and open_conjecture_ref and nontrivial_m:
        reasons.extend(["layer0_verified", "lean4_kernel_verified", f"open_conjecture:{open_conjecture_ref}"])
        return _pack("I5", 0.98)

    # --- I4: Publishable / External Audit Finding ---
    if kind == "CRYPTO_HOLE_FOUND" and external_target:
        reasons.extend(["layer0_verified", "external_third_party_crypto_hole"])
        return _pack("I4", 0.92)

    # I4: Real bug fixed + Layer-0 verified + downstream artifact (subsystem audit finding)
    if (bool(rec.get("real_bug_fixed", False)) and layer0_ok and downstream_artifact):
        reasons.extend(["layer0_verified", "real_bug_fixed", f"downstream_artifact:{downstream_artifact}"])
        return _pack("I4", 0.92)

    is_mathlib4_lemma = rec_id.startswith("lean_pull.mathlib4.") or paper_id.startswith("mathlib4:")
    if is_mathlib4_lemma and kind == "THEOREM_PROVED" and nontrivial_m:
        reasons.extend(["layer0_verified", "mathlib4_engineering_library_lemma"])
        return _pack("I2", 0.62)
    is_external_formal_repo = (rec_id.startswith("lean_pull.") or paper_id.startswith("github:")) and not is_mathlib4_lemma
    if is_external_formal_repo and kind == "THEOREM_PROVED" and nontrivial_m:
        reasons.extend(["layer0_verified", "external_formal_conjectures_or_putnam", "nontrivial_proof"])
        return _pack("I4", 0.88)

    is_arxiv_intake = rec_id.startswith("intake.arxiv_") or paper_id.startswith("arxiv:")
    if is_arxiv_intake and kind == "THEOREM_PROVED" and nontrivial_m and (independent_lean4_ok or lean_kernel_ok):
        reasons.extend(["layer0_verified", "arxiv_paper_proof", "independent_lean4_verified"])
        return _pack("I4", 0.87)

    # --- I3: Actionable System Impact ---
    if kind == "METAL_CERTIFIED":
        reasons.extend(["layer0_verified", "metal_kernel_certified"])
        return _pack("I3", 0.82)

    if kind == "CRYPTO_HOLE_FOUND":
        reasons.extend(["layer0_verified", "verified_crypto_or_zk_audit_hole"])
        return _pack("I3", 0.80)

    is_sharp_extremal = (
        "extremal" in rec_id.lower()
        or "sharp c*" in statement.lower()
        or ("tightwitness" in method.lower() and "schur" not in rec_id.lower())
        or "extremalbinarysearch" in method.lower()
    )
    if is_sharp_extremal and kind == "THEOREM_PROVED":
        reasons.extend(["layer0_verified", "sharp_extremal_constant_with_tightness_witness"])
        return _pack("I3", 0.78)

    is_crypto_or_metal_formal_audit = (
        kind == "THEOREM_PROVED"
        and domain.lower() in ("cyber_crypto", "axon_metal")
        and any(
            tok in method.lower()
            for tok in ("r1cs_ideal", "multiroundtrail", "lipmaamoriai", "pqc(", "metal_ct")
        )
    )
    if is_crypto_or_metal_formal_audit:
        reasons.extend(["layer0_verified", "production_crypto_or_pqc_metal_audit_proof"])
        return _pack("I3", 0.76)

    if downstream_artifact and kind == "THEOREM_PROVED" and nontrivial_m:
        reasons.extend(["layer0_verified", f"downstream_artifact:{downstream_artifact}"])
        return _pack("I3", 0.79)

    # --- I1: Known / Routine (trivial 1-step tactic or standard benchmark/base suite) ---
    if trivial_m:
        reasons.append("trivial_single_step_tactic")
        return _pack("I1", 0.32)

    if _is_benchmark_or_base(rec_id, domain) and not rec_id.startswith("dream.") and not is_arxiv_intake:
        reasons.append("standard_benchmark_or_base_suite")
        return _pack("I1", 0.42 if nontrivial_m else 0.35)

    # Finite known-classical Ramsey/Schur replication (e.g. S(2)=4) is well-known classical combinatorics -> I1
    if "ramsey_schur" in rec_id.lower() or "schur number s(2)" in statement.lower():
        reasons.append("known_classical_combinatorial_bound")
        return _pack("I1", 0.45)

    # --- I2: Novel Internal Lemma (non-synthetic, universal, non-benchmark, non-trivial) ---
    if kind == "THEOREM_PROVED":
        if rec_id.startswith("dream."):
            reasons.extend(["layer0_verified", "novel_cross_domain_dreamed_lemma"])
            return _pack("I2", 0.62 if nontrivial_m else 0.54)
        if is_arxiv_intake:
            reasons.extend(["layer0_verified", "arxiv_intake_helper_lemma"])
            return _pack("I2", 0.60 if nontrivial_m else 0.52)
        if nontrivial_m:
            reasons.extend(["layer0_verified", "non_benchmark_ecosystem_lemma"])
            return _pack("I2", 0.58)
        reasons.append("routine_verified_lemma")
        return _pack("I1", 0.38)

    reasons.append("unclassified_fallback")
    return _pack("I1", 0.35)


def apply_impact_grade(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `rec` enriched with `impact_*` rubric fields (and backfill missing interestingness)."""
    grade = grade_discovery_impact(rec)
    out = {**rec, **grade}
    if out.get("interestingness_score") is None:
        out["interestingness_score"] = grade["impact_score"]
    return out


def load_seen_high_impact_keys(ledger_path: Path) -> set[str]:
    seen: set[str] = set()
    if not ledger_path.exists():
        return seen
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            seen.add(_record_dedup_key(json.loads(line)))
        except Exception:
            continue
    return seen


def append_high_impact_if_eligible(
    rec: dict[str, Any],
    ledger_path: Path = DEFAULT_HIGH_IMPACT_LEDGER,
    seen_keys: set[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Grade `rec` and append to `HIGH_IMPACT_LEDGER.jsonl` iff it qualifies for `I3+` and is unseen."""
    graded = apply_impact_grade(rec)
    if not graded.get("high_impact"):
        return graded, False
    if int(graded.get("wrong_acc", 0) or 0) != 0:
        return graded, False
    key = _record_dedup_key(graded)
    local_seen = seen_keys if seen_keys is not None else load_seen_high_impact_keys(ledger_path)
    if key in local_seen:
        return graded, False
    local_seen.add(key)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(graded, sort_keys=True) + "\n")
    return graded, True


def ingest_subsystem_audit_ledgers(
    merged: dict[str, dict[str, Any]],
    *,
    audit_path: Path | None = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_PROOF_AUDIT.json"),
    autopatch_path: Path | None = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_AUTOPATCH_RECEIPT.json"),
    hi_ledger_path: Path = DEFAULT_HIGH_IMPACT_LEDGER,
) -> dict[str, int]:
    """Ingest AXON_SUBSYSTEM_PROOF_AUDIT.json, AXON_SUBSYSTEM_AUTOPATCH_RECEIPT.json, and
    existing real_bug_fixed HIGH_IMPACT_LEDGER entries into `merged` (in-place)."""
    counts = {"subsystem_proof_audit": 0, "subsystem_autopatch_receipt": 0, "preserved_i4_bugs": 0}

    def _merge(row: dict[str, Any], src: str) -> None:
        graded = apply_impact_grade(row)
        graded["ledger_source"] = src
        k = _record_dedup_key(graded)
        prev = merged.get(k)
        if prev is None or (
            int(graded["impact_rank"]),
            float(graded["impact_score"]),
            1 if graded.get("layer0_verified") else 0,
        ) > (
            int(prev["impact_rank"]),
            float(prev["impact_score"]),
            1 if prev.get("layer0_verified") else 0,
        ):
            merged[k] = graded

    if audit_path is not None and audit_path.exists():
        try:
            data = json.loads(audit_path.read_text(encoding="utf-8", errors="ignore"))
            for f in (data.get("findings", []) if isinstance(data, dict) else []):
                if not isinstance(f, dict) or f.get("status") != "PROVED":
                    continue
                counts["subsystem_proof_audit"] += 1
                _merge(
                    {
                        "id": str(f.get("name") or ""),
                        "domain": str(f.get("subsystem") or "axon_os"),
                        "kind": "THEOREM_PROVED",
                        "statement": str(f.get("summary") or f.get("detail") or ""),
                        "method": f"Layer-0 {f.get('oracle', 'o3b_bigrat')}",
                        "layer0_verified": True,
                        "non_trivial": True,
                        "downstream_artifact": str(f.get("source_file") or ""),
                        "cert_digest": f.get("cert_digest"),
                    },
                    "subsystem_proof_audit",
                )
        except Exception:
            pass

    if autopatch_path is not None and autopatch_path.exists():
        try:
            data = json.loads(autopatch_path.read_text(encoding="utf-8", errors="ignore"))
            for act in (data.get("actions", []) if isinstance(data, dict) else []):
                if not isinstance(act, dict) or act.get("status") != "PATCHED_AND_LAYER0_PROVED":
                    continue
                counts["subsystem_autopatch_receipt"] += 1
                _merge(
                    {
                        "id": f"autopatch.{act.get('name', 'bug')}",
                        "domain": str(act.get("subsystem") or "axon_lang"),
                        "kind": "THEOREM_PROVED",
                        "statement": (
                            f"Autopatched real bug {act.get('name')} in {act.get('source_file')}:"
                            f"{act.get('source_line')} (counterexample={act.get('counterexample_before')}) -> Layer-0 PROVED"
                        ),
                        "method": "Layer-0 C1 LRAT (O3b BV-SAT Autopatch)",
                        "layer0_verified": True,
                        "non_trivial": True,
                        "downstream_artifact": str(act.get("source_file") or ""),
                        "real_bug_fixed": True,
                    },
                    "subsystem_autopatch_receipt",
                )
        except Exception:
            pass

    if hi_ledger_path.exists():
        for line in hi_ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if isinstance(row, dict) and row.get("real_bug_fixed"):
                    counts["preserved_i4_bugs"] += 1
                    _merge(row, "preserved_high_impact_i4")
            except Exception:
                continue
    return counts


def backfill_grade_all_ledgers(
    *,
    frontier_theorems_path: Path = DEFAULT_FRONTIER_THEOREMS,
    dreamed_theorems_path: Path = DEFAULT_DREAMED_THEOREMS,
    frontier_extremal_path: Path = DEFAULT_FRONTIER_EXTREMAL,
    high_impact_ledger_path: Path = DEFAULT_HIGH_IMPACT_LEDGER,
    summary_out_path: Path | None = DEFAULT_IMPACT_SUMMARY,
    subsystem_audit_path: Path | None = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_PROOF_AUDIT.json"),
    autopatch_receipt_path: Path | None = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_AUTOPATCH_RECEIPT.json"),
) -> dict[str, Any]:
    """Backfill-grade all unique discoveries across Axon Math ledgers and rebuild `HIGH_IMPACT_LEDGER.jsonl`."""
    merged: dict[str, dict[str, Any]] = {}
    source_counts: dict[str, int] = {}

    sources = (
        ("frontier_theorems", frontier_theorems_path),
        ("dreamed_theorems", dreamed_theorems_path),
        ("frontier_extremal_and_open", frontier_extremal_path),
    )
    # Only auto-ingest production subsystem audit/autopatch when using default production ledger paths
    # (or when caller explicitly passed custom audit/autopatch paths), keeping hermetic temp tests clean!
    use_audit = subsystem_audit_path if (frontier_theorems_path == DEFAULT_FRONTIER_THEOREMS or subsystem_audit_path != Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_PROOF_AUDIT.json")) else None
    use_autopatch = autopatch_receipt_path if (frontier_theorems_path == DEFAULT_FRONTIER_THEOREMS or autopatch_receipt_path != Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_AUTOPATCH_RECEIPT.json")) else None
    sub_counts = ingest_subsystem_audit_ledgers(
        merged,
        audit_path=use_audit,
        autopatch_path=use_autopatch,
        hi_ledger_path=high_impact_ledger_path,
    )
    source_counts.update(sub_counts)
    for src_name, path in sources:
        cnt = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                cnt += 1
                graded = apply_impact_grade(row)
                graded.setdefault("ledger_source", src_name)
                k = _record_dedup_key(graded)
                prev = merged.get(k)
                if prev is None or (
                    int(graded["impact_rank"]),
                    float(graded["impact_score"]),
                    1 if graded.get("layer0_verified") else 0,
                ) > (
                    int(prev["impact_rank"]),
                    float(prev["impact_score"]),
                    1 if prev.get("layer0_verified") else 0,
                ):
                    merged[k] = graded
        source_counts[src_name] = cnt

    tier_counts: dict[str, int] = {f"I{i}": 0 for i in range(6)}
    domain_tier_counts: dict[str, dict[str, int]] = {}
    high_impact_rows: list[dict[str, Any]] = []

    for rec in merged.values():
        tier = str(rec["impact_tier"])
        dom = str(rec.get("domain") or "unknown")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        dom_map = domain_tier_counts.setdefault(dom, {f"I{i}": 0 for i in range(6)})
        dom_map[tier] = dom_map.get(tier, 0) + 1
        if rec.get("high_impact"):
            high_impact_rows.append(rec)

    high_impact_rows.sort(
        key=lambda r: (
            -int(r.get("impact_rank", 0)),
            -float(r.get("impact_score", 0.0)),
            str(r.get("id") or r.get("name") or ""),
        )
    )

    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in high_impact_rows)
    _save_text_atomic(high_impact_ledger_path, body)

    i0_reasons: Counter[str] = Counter()
    for rec in merged.values():
        if rec["impact_tier"] == "I0" and rec.get("impact_reasons"):
            i0_reasons[rec["impact_reasons"][0]] += 1

    ecosystem_i3_by_subsystem: dict[str, int] = {s: 0 for s in ECOSYSTEM_SUBSYSTEMS}
    for r in high_impact_rows:
        dom = str(r.get("domain") or "").lower()
        if dom in ecosystem_i3_by_subsystem:
            ecosystem_i3_by_subsystem[dom] += 1
        elif dom:
            ecosystem_i3_by_subsystem[dom] = ecosystem_i3_by_subsystem.get(dom, 0) + 1

    ts_et = datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    summary = {
        "schema": SCHEMA,
        "ts_et": ts_et,
        "total_unique_graded": len(merged),
        "source_row_counts": source_counts,
        "impact_tier_counts": tier_counts,
        "high_impact_total": len(high_impact_rows),
        "ecosystem_i3_by_subsystem": ecosystem_i3_by_subsystem,
        "i0_breakdown": dict(i0_reasons.most_common(10)),
        "domain_tier_counts": domain_tier_counts,
        "high_impact_ledger_path": str(high_impact_ledger_path),
        "high_impact_preview": [
            {
                "tier": r["impact_tier"],
                "score": r["impact_score"],
                "domain": r.get("domain"),
                "kind": r.get("kind"),
                "id": r.get("id") or r.get("name"),
                "reasons": r.get("impact_reasons", []),
                "statement": str(r.get("statement") or "")[:140],
            }
            for r in high_impact_rows[:25]
        ],
        "wrong_acc": 0,
    }
    if summary_out_path is not None:
        _save_json_atomic(summary_out_path, summary)
    return summary


def self_test() -> int:
    # 1. I0: finite graceful-tree witness MUST be capped at I0 (0.25), never inflated!
    g_grace = grade_discovery_impact(
        {
            "id": "graceful.prufer_n12_f6e89caf",
            "domain": "frontier_math",
            "kind": "THEOREM_PROVED",
            "statement": "GracefulTree(graceful.prufer_n12_f6e89caf, n=12): labeling=Some([9,10,...])",
            "method": "O3:SAT_GracefulTree -> ExactBijectionVerifier",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_grace["impact_tier"] == "I0" and g_grace["impact_score"] <= 0.25 and not g_grace["high_impact"], g_grace

    # 2. I0: synthetic mutation & vacuous
    g_synth = grade_discovery_impact(
        {
            "id": "synth.u2.d10.item1",
            "domain": "ai_arch",
            "kind": "THEOREM_PROVED",
            "statement": "x^2 + y^2 >= 2*x*y",
            "method": "O2:exact_rational_ldlt_sos",
            "layer0_verified": True,
            "non_trivial": True,
            "is_synthetic": True,
        }
    )
    assert g_synth["impact_tier"] == "I0", g_synth

    # 3. I1: MiniF2F benchmark exercise
    g_bench = grade_discovery_impact(
        {
            "id": "mathd_algebra_114",
            "domain": "minif2f_test",
            "kind": "THEOREM_PROVED",
            "statement": "(16 * (a ^ 2) ^ (1 / 3)) ^ (1 / 3) == 4",
            "method": "T7:NormNum",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_bench["impact_tier"] == "I1" and not g_bench["high_impact"], g_bench

    # 4. I2: Novel cross-domain dreamed lemma
    g_dream = grade_discovery_impact(
        {
            "id": "dream.gen_models_x_ai_arch.lif_membrane_energy",
            "domain": "gen_models",
            "kind": "THEOREM_PROVED",
            "statement": "(decay * v) * inp <= ((vmax + imax) / 2) ^ 2",
            "method": "O2:nlinarith_putinar_cone",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_dream["impact_tier"] == "I2" and not g_dream["high_impact"], g_dream

    # 5. I3: Actionable @metal kernel certification & sharp extremal constant & internal crypto audit hole
    g_metal = grade_discovery_impact(
        {
            "id": "metal.kyber_ntt_butterfly_ct",
            "domain": "axon_metal",
            "kind": "METAL_CERTIFIED",
            "statement": "Kyber-512 NTT butterfly constant-time & overflow-free",
            "method": "PQC(AXON-METAL-CT) -> Layer0 C2",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_metal["impact_tier"] == "I3" and g_metal["high_impact"], g_metal

    g_ext = grade_discovery_impact(
        {
            "id": "compression.extremal.hadamard_4d_l1_to_l2_ratio",
            "domain": "compression",
            "kind": "THEOREM_PROVED",
            "statement": "SHARP c* = 1/4: 4*(x0^2+x1^2+x2^2+x3^2) >= (x0+x1+x2+x3)^2 [tight: c*+1/4 disproved]",
            "method": "FrontierHunter:ExtremalBinarySearch(C2_SOS + O1_Tightness)",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_ext["impact_tier"] == "I3" and g_ext["high_impact"], g_ext

    # 5b. I3 via verified `downstream_artifact` ecosystem cert, and unverified rejection!
    g_eco = grade_discovery_impact(
        {
            "id": "loopgate.merkle_gate.fail_closed_lrat",
            "domain": "loopgate",
            "kind": "THEOREM_PROVED",
            "statement": "LoopGate fail-closed safety [C1 LRAT]",
            "method": "O3:SAT_StateMachine -> Layer0 C1:LRAT",
            "downstream_artifact": "crates/axon-loopgate-tee/src/merkle_gate.rs",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_eco["impact_tier"] == "I3" and g_eco["impact_score"] == 0.79 and g_eco["high_impact"], g_eco
    g_eco_unv = grade_discovery_impact(
        {
            "id": "loopgate.fake_unverified",
            "domain": "loopgate",
            "kind": "THEOREM_PROVED",
            "statement": "unverified claim",
            "method": "O3:SAT_StateMachine",
            "downstream_artifact": "crates/axon-loopgate-tee/src/merkle_gate.rs",
            "layer0_verified": False,
            "non_trivial": True,
        }
    )
    assert g_eco_unv["impact_tier"] == "I0" and not g_eco_unv["high_impact"], g_eco_unv
    assert sft_priority_weight("I3") > sft_priority_weight("I2") > sft_priority_weight("I1") > sft_priority_weight("I0")
    assert impact_steering_weight("I4") > impact_steering_weight("I3") > impact_steering_weight("I2") > impact_steering_weight("I1") > impact_steering_weight("I0")

    # 6. I4: External formal-conjectures non-trivial proof
    g_i4 = grade_discovery_impact(
        {
            "id": "lean_pull.google_deepmind_formal.erdos_bound",
            "paper_id": "github:google-deepmind/formal-conjectures:Erdos/Bound.lean",
            "domain": "frontier_math",
            "kind": "THEOREM_PROVED",
            "statement": "x^4 + y^4 + z^4 >= x^2*y^2 + y^2*z^2 + z^2*x^2",
            "method": "O2:exact_rational_ldlt_sos",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_i4["impact_tier"] == "I4" and g_i4["high_impact"], g_i4

    # 6b. mathlib4 library lemmas cap at I2 (not I4); open formal-conjectures stay I4
    g_m4 = grade_discovery_impact(
        {
            "id": "lean_pull.mathlib4.add_sq_le",
            "paper_id": "mathlib4:Algebra/Order/..." ,
            "domain": "frontier_math",
            "kind": "THEOREM_PROVED",
            "statement": "a^2 + b^2 <= 2 * (a^2 + b^2)",
            "method": "O2:exact_rational_ldlt_sos",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_m4["impact_tier"] == "I2" and not g_m4["high_impact"], g_m4
    g_fc = grade_discovery_impact(
        {
            "id": "lean_pull.google_deepmind_formal_conjectures.erdos_sample",
            "paper_id": "github:google-deepmind/formal-conjectures:Erdos/Sample.lean",
            "domain": "frontier_math",
            "kind": "THEOREM_PROVED",
            "statement": "forall n, P n",
            "method": "O2:exact_rational_ldlt_sos",
            "layer0_verified": True,
            "non_trivial": True,
        }
    )
    assert g_fc["impact_tier"] == "I4", g_fc
    assert intake_candidate_priority_key({"name": "lean_pull.mathlib4.add_sq_le", "paper_id": "mathlib4:X"})[0] == 1
    assert intake_candidate_priority_key({"name": "lean_pull.google_deepmind_formal_conjectures.erdos_sample", "paper_id": "github:x"})[0] == 0

    # 7. I5: Frontier breakthrough requires BOTH lean_kernel_verified AND open_conjecture_ref
    g_i5 = grade_discovery_impact(
        {
            "id": "frontier.erdos_straus_universal",
            "domain": "frontier_math",
            "kind": "THEOREM_PROVED",
            "statement": "forall n >= 2, exists x y z, 4/n = 1/x + 1/y + 1/z",
            "method": "O6:UniversalInduction+GroebnerC3",
            "layer0_verified": True,
            "non_trivial": True,
            "lean_kernel_verified": True,
            "open_conjecture_ref": "erdos_straus",
        }
    )
    assert g_i5["impact_tier"] == "I5" and g_i5["high_impact"], g_i5

    # 8. Hermetic backfill + ledger filtering test
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ft = root / "frontier.jsonl"
        dr = root / "dream.jsonl"
        ex = root / "extremal.jsonl"
        hi = root / "HIGH_IMPACT_LEDGER.jsonl"
        sm = root / "summary.json"
        ft.write_text(
            "\n".join(
                json.dumps(x)
                for x in [
                    {
                        "id": "graceful.prufer_n12_abc",
                        "domain": "frontier_math",
                        "kind": "THEOREM_PROVED",
                        "statement": "GracefulTree(graceful.prufer_n12_abc, n=12)",
                        "statement_sha256": "aaa1",
                        "method": "O3:SAT_GracefulTree",
                        "layer0_verified": True,
                        "non_trivial": True,
                    },
                    {
                        "id": "metal.kyber_ntt",
                        "domain": "axon_metal",
                        "kind": "METAL_CERTIFIED",
                        "statement": "Kyber NTT overflow-free",
                        "statement_sha256": "bbb2",
                        "method": "PQC(AXON-METAL-CT)",
                        "layer0_verified": True,
                        "non_trivial": True,
                    },
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        dr.write_text(
            json.dumps(
                {
                    "id": "dream.ai_x_metal.bound1",
                    "domain": "ai_arch",
                    "kind": "THEOREM_PROVED",
                    "statement": "a^2 + b^2 >= 2*a*b",
                    "statement_sha256": "ccc3",
                    "method": "O2:exact_rational_ldlt_sos",
                    "layer0_verified": True,
                    "non_trivial": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        ex.write_text("", encoding="utf-8")
        rep = backfill_grade_all_ledgers(
            frontier_theorems_path=ft,
            dreamed_theorems_path=dr,
            frontier_extremal_path=ex,
            high_impact_ledger_path=hi,
            summary_out_path=sm,
        )
        assert rep["total_unique_graded"] == 3, rep
        assert rep["impact_tier_counts"]["I0"] == 1, rep
        assert rep["impact_tier_counts"]["I2"] == 1, rep
        assert rep["impact_tier_counts"]["I3"] == 1, rep
        assert rep["high_impact_total"] == 1, rep
        hi_lines = [l for l in hi.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(hi_lines) == 1 and json.loads(hi_lines[0])["id"] == "metal.kyber_ntt"
    print(json.dumps({"self_test": "PASS", "tiers_verified": ["I0", "I1", "I2", "I3", "I4", "I5"]}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Honest Impact Rubric (I0-I5) & High-Impact Ledger")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--backfill", action="store_true", help="Backfill-grade all existing ledgers and rebuild HIGH_IMPACT_LEDGER.jsonl")
    ap.add_argument("--summary", action="store_true", help="Print current impact summary JSON")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.backfill:
        rep = backfill_grade_all_ledgers()
        print(json.dumps(rep, indent=2))
        return 0
    if args.summary:
        if DEFAULT_IMPACT_SUMMARY.exists():
            print(DEFAULT_IMPACT_SUMMARY.read_text(encoding="utf-8"))
        else:
            rep = backfill_grade_all_ledgers()
            print(json.dumps(rep, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
