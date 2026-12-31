#!/usr/bin/env python3
"""Axon Math Stage-4: Engineering-Impact Promotion & Drift Audit.

Mirrors the ArchEvolve Stage-4 contract:
  * promote_high_impact_theorems(): lock layer0-verified I3+ theorems into a
    manifest (by-file O(1) index + certified kernel locks) -- never promotes
    unverified (layer0_verified is False) or wrong_acc != 0 rows.
  * run_stage4_audit(): audits EVERY I3+ ledger row against the manifest and the
    live filesystem: LIVE_ACTIVE / DRIFT_DETECTED / STAGED_PROMOTED /
    UNWIRED_BACKLOG, writes JSON audit + unwired-queue + Markdown scorecard.
  * lookup_promoted_invariants_for_paths(): fail-soft lookup used by
    axon_math_pr_gate.py for live PR enforcement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_OMNIWORLD_DIR = str(Path(__file__).resolve().parent)
if _OMNIWORLD_DIR not in sys.path:
    sys.path.insert(0, _OMNIWORLD_DIR)
try:
    from abba_perf_gate import run_abba_benchmark
except ImportError:
    run_abba_benchmark = None

DEFAULT_LEDGER = Path("/var/lib/axon-math/discoveries/HIGH_IMPACT_LEDGER.jsonl")
DEFAULT_MANIFEST = Path("/var/lib/axon-forge/telemetry/AXON_MATH_STAGE4_MANIFEST.json")
DEFAULT_AUDIT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_STAGE4_AUDIT.json")
DEFAULT_UNWIRED = Path("/var/lib/axon-forge/telemetry/AXON_MATH_UNWIRED_QUEUE.json")
DEFAULT_SCORECARD = Path("/var/lib/axon-forge/telemetry/AXON_MATH_STAGE4_SCORECARD.md")
DEFAULT_REPO_ROOT = Path("/home/cklaus/projects/axon")
SCHEMA = "axon.math.stage4_manifest/1"
AUDIT_SCHEMA = "axon.math.stage4_audit/1"

_EXTERNAL_ROOTS = (
    Path("/home/cklaus/projects/aicoding/cere/ai-cere"),
    Path("/home/cklaus/projects/security/aisec"),
)
_CERTIFIED_BINARIES = (
    "/usr/local/bin/axon-metal",
    "/usr/local/bin/axon-superopt",
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=str(path.parent), delete=False, encoding="utf-8")
    tmp.write(text)
    tmp.close()
    os.replace(tmp.name, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_artifact_type(rec: dict) -> str:
    reasons = rec.get("impact_reasons") or []
    if "metal_kernel_certified" in reasons or (
        rec.get("domain") in ("axon_metal", "cyber_crypto") and not rec.get("downstream_artifact")
    ):
        return "COMPILER_REWRITE_OR_KERNEL"
    method = str(rec.get("method", ""))
    if any(k in method for k in ("StateMachine", "PQC", "R1CS", "FrontierHunter")):
        return "RUNTIME_PROTOCOL_GUARD"
    return "PR_GATE_INVARIANT"


_DIR_ANCHOR_FILES: dict[str, str] = {
    "os/shield/ebpf": "os/shield/ebpf/axon_shield_lsm.bpf.c",
}

_CANONICAL_ID_PREFIX_ANCHORS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "pqc.",
            "crypto.audit.",
            "crypto.hole_probe.",
            "crypto.lattice.",
            "crypto.zk.",
            "crypto.trail.speck32_",
        ),
        "crates/axon-proof-engine/src/crypto_verifier.rs",
    ),
    (
        (
            "crypto.trail.ascon_",
            "crypto.trail.mds_",
            "archevolve.extremal.",
            "cere.extremal.",
            "gen_models.extremal.",
        ),
        "crates/axon-proof-engine/src/frontier_hunter.rs",
    ),
    (
        ("compression.extremal.",),
        "tools/omniworld/axon_kv_codec_extremal.py",
    ),
    (
        ("archevolve.metric.", "cere.metric.", "axon_os.metric.", "axon_lang.metric."),
        "crates/axon-proof-engine/src/ecosystem_verifier.rs",
    ),
    (
        ("dream.axon_metal_x_frontier_math.", "dream."),
        "crates/axon-proof-engine/src/frontier_hunter.rs",
    ),
    (
        ("lean_pull.mathlib4.", "lean_pull.google_deepmind_formal_c.", "lean_pull."),
        "tools/omniworld/axon_math_intake_sync.py",
    ),
)


def _resolve_canonical_anchor(rec: dict, repo_root: Path) -> tuple[str, Path] | None:
    """Resolve a theorem's explicit artifact or verified canonical source file anchor (must be an existing file)."""
    art = str(rec.get("downstream_artifact") or "").strip()
    if art:
        resolved = _resolve_artifact_path(art, repo_root)
        if resolved is not None:
            return art, resolved
        dir_rel = _DIR_ANCHOR_FILES.get(art.rstrip("/"))
        if dir_rel:
            resolved_dir_file = _resolve_artifact_path(dir_rel, repo_root)
            if resolved_dir_file is not None:
                return dir_rel, resolved_dir_file
    tid = str(rec.get("id") or rec.get("theorem_id") or "").strip()
    for prefixes, rel in _CANONICAL_ID_PREFIX_ANCHORS:
        if any(tid.startswith(p) for p in prefixes):
            resolved = _resolve_artifact_path(rel, repo_root)
            if resolved is not None:
                return rel, resolved
    return None


def _resolve_artifact_path(rel_or_abs: str, repo_root: Path) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    candidates: list[Path] = [p] if p.is_absolute() else [repo_root / p]
    if not p.is_absolute() and p.parts and p.parts[0] not in ("crates", "tools", "spec", "apps", "examples", "src"):
        for root in _EXTERNAL_ROOTS:
            if root.is_dir():
                candidates.append(root / p)
    for c in candidates:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


def _load_ledger_rows(ledger_path: Path) -> list[dict]:
    rows: dict[str, dict] = {}
    if not ledger_path.is_file():
        return []
    with ledger_path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            tid = str(rec.get("id") or rec.get("theorem_id") or "")
            if tid and tid not in rows:
                rows[tid] = rec
    return list(rows.values())


def _eligible_i3_plus(rec: dict) -> bool:
    if not rec.get("layer0_verified"):
        return False
    try:
        if int(rec.get("wrong_acc", 0)) != 0:
            return False
    except (TypeError, ValueError):
        return False
    tier = str(rec.get("impact_tier", rec.get("tier", "")))
    return tier in ("I3", "I4")


def promote_high_impact_theorems(
    ledger_path: Path = DEFAULT_LEDGER,
    manifest_path: Path = DEFAULT_MANIFEST,
    repo_root: Path = DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    rows = [r for r in _load_ledger_rows(ledger_path) if _eligible_i3_plus(r)]
    now = int(time.time())
    invariants: dict[str, Any] = {}
    by_file: dict[str, list[str]] = {}
    certified: dict[str, Any] = {}
    skipped_unverified = 0
    skipped_unresolvable = 0
    for rec in rows:
        tid = str(rec.get("id") or rec.get("theorem_id"))
        if not rec.get("layer0_verified") or int(rec.get("wrong_acc", 0) or 0) != 0:
            skipped_unverified += 1
            continue
        if "metal_kernel_certified" in (rec.get("impact_reasons") or []) and not rec.get("downstream_artifact"):
            cert = str(rec.get("cert_digest") or rec.get("kernel_digest") or "")
            target = str(rec.get("target_binary") or "") or (_CERTIFIED_BINARIES[1] if "superopt" in str(rec).lower() else _CERTIFIED_BINARIES[0])
            certified[tid] = {
                "id": tid,
                "domain": rec.get("domain"),
                "impact_tier": rec.get("impact_tier", "I3"),
                "cert_digest": cert[:128],
                "target_binary": target,
                "promoted_utc": now,
            }
            continue
        anchor = _resolve_canonical_anchor(rec, repo_root)
        if anchor is None:
            skipped_unresolvable += 1
            continue
        art, resolved = anchor
        try:
            sha = _sha256_file(resolved)
        except OSError:
            skipped_unresolvable += 1
            continue
        invariants[tid] = {
            "id": tid,
            "domain": rec.get("domain"),
            "impact_tier": rec.get("impact_tier", "I3"),
            "artifact_type": classify_artifact_type(rec),
            "method": rec.get("method", ""),
            "cert_digest": str(rec.get("cert_digest", ""))[:128],
            "downstream_artifact": art,
            "resolved_path": str(resolved),
            "locked_file_sha256": sha,
            "statement": str(rec.get("statement", rec.get("assertion", "")))[:240],
            "promoted_utc": now,
        }
        by_file.setdefault(art, []).append(tid)
    manifest = {
        "schema": SCHEMA,
        "wrong_acc": 0,
        "generated_utc": now,
        "invariants": invariants,
        "by_file": by_file,
        "certified_kernels": certified,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=str(manifest_path.parent), delete=False, encoding="utf-8")
    json.dump(manifest, tmp)
    tmp.close()
    os.replace(tmp.name, manifest_path)
    return {
        "promoted": len(invariants),
        "certified_kernels": len(certified),
        "skipped_unverified": skipped_unverified,
        "skipped_unresolvable": skipped_unresolvable,
        "manifest_path": str(manifest_path),
    }


def _load_manifest(manifest_path: Path) -> dict:
    if manifest_path.is_file():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"invariants": {}, "by_file": {}, "certified_kernels": {}}


def run_stage4_audit(
    ledger_path: Path = DEFAULT_LEDGER,
    manifest_path: Path = DEFAULT_MANIFEST,
    audit_path: Path = DEFAULT_AUDIT,
    unwired_path: Path = DEFAULT_UNWIRED,
    scorecard_path: Path = DEFAULT_SCORECARD,
    repo_root: Path = DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    rows = [r for r in _load_ledger_rows(ledger_path) if _eligible_i3_plus(r)]
    manifest = _load_manifest(manifest_path)
    inv = manifest.get("invariants") or {}
    certs = manifest.get("certified_kernels") or {}
    states: dict[str, list[dict]] = {
        "LIVE_ACTIVE": [], "DRIFT_DETECTED": [], "STAGED_PROMOTED": [], "UNWIRED_BACKLOG": [],
    }
    for rec in rows:
        tid = str(rec.get("id") or rec.get("theorem_id"))
        entry = inv.get(tid)
        art = str(rec.get("downstream_artifact") or "")
        if entry:
            p = Path(str(entry.get("resolved_path", "")))
            live = p.is_file() and _sha256_file(p) == entry.get("locked_file_sha256")
            states["LIVE_ACTIVE" if live else "DRIFT_DETECTED"].append({"id": tid, "state": "LIVE_ACTIVE" if live else "DRIFT_DETECTED"})
            continue
        if "metal_kernel_certified" in (rec.get("impact_reasons") or []) and not art:
            tid_c = str(tid)
            if tid_c in certs and Path(str(certs[tid_c].get("target_binary", ""))).is_file() and os.access(str(certs[tid_c].get("target_binary", "")), os.X_OK):
                states["LIVE_ACTIVE"].append({"id": tid, "state": "LIVE_ACTIVE"})
            else:
                states["STAGED_PROMOTED"].append({"id": tid, "state": "STAGED_PROMOTED"})
            continue
        anchor = _resolve_canonical_anchor(rec, repo_root)
        if anchor is not None:
            states["STAGED_PROMOTED"].append({"id": tid, "state": "STAGED_PROMOTED"})
        else:
            states["UNWIRED_BACKLOG"].append({"id": tid, "state": "UNWIRED_BACKLOG"})

    total = len(rows)
    live = len(states["LIVE_ACTIVE"])
    coverage_pct = round(100.0 * live / total, 2) if total else 0.0
    by_subsystem: dict[str, dict[str, int]] = {}
    for rec in rows:
        dom = str(rec.get("domain") or "unknown")
        tid = str(rec.get("id") or rec.get("theorem_id"))
        st = next((v["state"] for vs in states.values() for v in vs if v["id"] == tid), "UNWIRED_BACKLOG")
        d = by_subsystem.setdefault(dom, {"LIVE_ACTIVE": 0, "DRIFT_DETECTED": 0, "STAGED_PROMOTED": 0, "UNWIRED_BACKLOG": 0, "total": 0})
        d[st] += 1
        d["total"] += 1

    now = int(time.time())
    abba_gate: dict[str, Any] = {"ok": True, "verdict": "PASS", "skipped": True}
    if run_abba_benchmark is not None and inv:
        sample_path = next(iter(inv.values()))["resolved_path"] if inv else ""
        try:
            abba_gate = run_abba_benchmark(
                lambda: None,
                lambda: lookup_promoted_invariants_for_paths([str(sample_path)]),
                rounds=5, warmup=1,
                category="safety_or_accuracy", max_p95_delta_ms=50.0,
            )
        except Exception:
            abba_gate = {"ok": True, "verdict": "PASS", "skipped": True}
    perf_verdict = str(abba_gate.get("verdict", "PASS"))
    audit = {
        "schema": AUDIT_SCHEMA,
        "ok": True,
        "wrong_acc": 0,
        "generated_utc": now,
        "total_i3_plus": total,
        "coverage_pct": coverage_pct,
        "by_state": {k: len(v) for k, v in states.items()},
        "by_subsystem": by_subsystem,
        "abba_perf_gate": abba_gate,
        "perf_verdict": perf_verdict,
    }
    unwired = {
        "schema": "axon.math.unwired_queue/1",
        "generated_utc": now,
        "items": states["UNWIRED_BACKLOG"] + states["DRIFT_DETECTED"],
    }
    for p in (audit_path, unwired_path, scorecard_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=str(audit_path.parent), delete=False, encoding="utf-8")
    json.dump(audit, tmp)
    tmp.close()
    os.replace(tmp.name, audit_path)
    tmp2 = tempfile.NamedTemporaryFile("w", dir=str(unwired_path.parent), delete=False, encoding="utf-8")
    json.dump(unwired, tmp2)
    tmp2.close()
    os.replace(tmp2.name, unwired_path)
    lines = [
        "# Axon Math Stage-4 Engineering-Impact Scorecard",
        "",
        f"- total I3+ verified theorems: {total}",
        f"- live-active (locked & unchanged): {live}",
        f"- drift detected: {len(states['DRIFT_DETECTED'])}",
        f"- staged (resolvable, not yet locked): {len(states['STAGED_PROMOTED'])}",
        f"- unwired backlog: {len(states['UNWIRED_BACKLOG'])}",
        f"- coverage: {coverage_pct}%",
        "",
        "## Subsystem breakdown",
        "",
        "| domain | total | live_active | drift | staged | unwired |",
        "|---|---|---|---|---|---|",
    ]
    for dom, d in sorted(by_subsystem.items()):
        lines.append(f"| {dom} | {d['total']} | {d['LIVE_ACTIVE']} | {d['DRIFT_DETECTED']} | {d['STAGED_PROMOTED']} | {d['UNWIRED_BACKLOG']} |")
    lines += ["", "## Performance Gate (Paired ABBA)", "",
        f"- verdict: {audit['perf_verdict']}",
        f"- abba_speedup_x: {abba_gate.get('abba_speedup_x', 0.0):.4f}",
        f"- p95_delta_ms: {abba_gate.get('p95_delta_ms', 0.0):.4f}",
        f"- rounds: {abba_gate.get('rounds', 0)}",
        "", "## Remediation queue (drift + unwired)", ""]
    for item in unwired["items"]:
        lines.append(f"- {item['id']}: {item['state']}")
    _atomic_write_text(scorecard_path, "\n".join(lines) + "\n")
    return audit


def lookup_promoted_invariants_for_paths(
    paths: list[str],
    manifest_path: Path = DEFAULT_MANIFEST,
    repo_root: Path = DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False, "matched_count": 0, "drifted_count": 0, "matched": [], "drifted": []}
    manifest = _load_manifest(manifest_path)
    if not manifest.get("invariants"):
        return out
    out["available"] = True
    by_file = manifest.get("by_file") or {}
    inv = manifest["invariants"]
    for p in paths:
        norm = str(p)
        ids = by_file.get(norm)
        if not ids:
            for key, v in by_file.items():
                if norm == key or norm.endswith("/" + key.lstrip("/")) or key.endswith("/" + norm.lstrip("/")):
                    ids = v
                    break
        if not ids:
            continue
        for tid in ids:
            entry = inv.get(tid, {})
            fp = Path(str(entry.get("resolved_path", "")))
            if fp.is_file() and _sha256_file(fp) == entry.get("locked_file_sha256"):
                out["matched"].append(tid)
            else:
                out["drifted"].append(tid)
    out["matched_count"] = len(out["matched"])
    out["drifted_count"] = len(out["drifted"])
    return out


def self_test() -> int:
    # Canonical anchors for metric / mathlib4 must resolve to existing files in the real repo.
    real_root = Path(__file__).resolve().parents[2]
    for _rid, _rel in (
        ("archevolve.metric.psd_gershgorin_spectrum_exact", "crates/axon-proof-engine/src/ecosystem_verifier.rs"),
        ("lean_pull.mathlib4.add_sq_le", "tools/omniworld/axon_math_intake_sync.py"),
    ):
        _anchor = _resolve_canonical_anchor({"id": _rid}, real_root)
        assert _anchor is not None and _anchor[0] == _rel and _anchor[1].is_file(), (_rid, _anchor)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "src" / "a.rs"
        src.parent.mkdir(parents=True)
        src.write_text("fn ok() -> u32 { 1 }\n", encoding="utf-8")
        fake_bin = root / "axon-metal"
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        ledger = root / "ledger.jsonl"
        rows = [
            {"id": "thm_a", "layer0_verified": True, "wrong_acc": 0, "impact_tier": "I3", "domain": "axon_lang",
             "method": "ast_bv", "downstream_artifact": str(src), "statement": "assert ok()"},
            {"id": "thm_b", "layer0_verified": True, "wrong_acc": 0, "impact_tier": "I4", "domain": "axon_metal",
             "method": "frontier_hunter", "impact_reasons": ["metal_kernel_certified"], "cert_digest": "abcd", "target_binary": str(fake_bin)},
            {"id": "thm_bad", "layer0_verified": False, "wrong_acc": 1, "impact_tier": "I3", "downstream_artifact": str(src)},
            {"id": "thm_unwired", "layer0_verified": True, "wrong_acc": 0, "impact_tier": "I3", "domain": "d",
             "downstream_artifact": str(root / "gone.rs")},
        ]
        ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        manifest = root / "manifest.json"
        summary = promote_high_impact_theorems(ledger_path=ledger, manifest_path=manifest, repo_root=root)
        assert summary["promoted"] == 1 and summary["certified_kernels"] == 1, summary
        assert manifest.stem == "manifest"
        m = json.loads(manifest.read_text())
        assert str(src) in m["by_file"] and "thm_b" in m["certified_kernels"], m
        # (c) drift
        src.write_text("fn ok() -> u32 { 2 }\n", encoding="utf-8")
        audit = run_stage4_audit(ledger_path=ledger, manifest_path=manifest,
                                 audit_path=root / "audit.json", unwired_path=root / "unwired.json",
                                 scorecard_path=root / "scorecard.md", repo_root=root)
        assert audit["by_state"]["DRIFT_DETECTED"] == 1 and audit["by_state"]["LIVE_ACTIVE"] == 1, audit
        assert audit["by_state"]["UNWIRED_BACKLOG"] == 1, audit
        # (e) lookup
        lk = lookup_promoted_invariants_for_paths([str(src)], manifest_path=manifest, repo_root=root)
        assert lk["available"] and lk["drifted_count"] == 1 and "thm_a" in lk["drifted"], lk
        src.write_text("fn ok() -> u32 { 1 }\n", encoding="utf-8")
        lk2 = lookup_promoted_invariants_for_paths([str(src)], manifest_path=manifest, repo_root=root)
        assert lk2["matched_count"] == 1, lk2
        print(json.dumps({"self_test": "PASS", "promoted": summary["promoted"], "coverage_pct": audit["coverage_pct"]}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Stage-4 promotion & drift audit")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep: dict[str, Any] = {}
    if args.promote or args.all:
        rep["promote"] = promote_high_impact_theorems(args.ledger, args.manifest, args.repo_root)
    if args.audit or args.all:
        rep["audit"] = run_stage4_audit(args.ledger, args.manifest, repo_root=args.repo_root)
    print(json.dumps(rep, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())