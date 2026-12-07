#!/usr/bin/env python3
"""Axon Capability-Audited Package Manager & MiCode Org Policy (`axon-pkg`).

Covers two critical Axon + MiCode enterprise gaps:
  1. Capability-Audited `axon.toml` + `axon.lock` (`pkg init|audit|lock|verify`):
     Every dependency declares its explicit capability ceiling (`caps = []` for pure,
     or explicit `["fs"]`/`["net"]`). `axon-pkg` statically audits every dependency's
     source tree via `axon_contained` and fails closed with `AXON-E1004-DEP-CAP-EXCEEDED`
     if a supply-chain update silently introduces undeclared `net`, `exec`, `fs`, or `eval`!
  2. MiCode Team Org Policy Profiles (`micode.toml`) & Shareable Session Replay Bundles:
     Enforces org-wide guardrails (`require_worktree`, `require_dual_review`,
     `allowed_verify_prefixes`, `local_only_repos`) and packages tamper-evident session
     replay bundles linked directly to `X-Fusen-Trace-Id`.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import shlex
import sys
import tempfile
import tomllib
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "axon_contained"))
import axon_contained as ac  # noqa: E402

ET = ZoneInfo("America/New_York")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _hash_tree(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file() and not x.is_symlink()):
        rel = str(p.relative_to(root)).encode("utf-8")
        data = p.read_bytes()
        h.update(rel + b"\0" + str(len(data)).encode("ascii") + b"\0" + data)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Capability-Audited `axon.toml` + `axon.lock`
# ---------------------------------------------------------------------------
def audit_and_lock_manifest(manifest_path: Path, *, write_lock: bool = False) -> dict[str, Any]:
    """Audit all declared dependencies in `axon.toml` against their capability ceilings."""
    doc = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    pkg = doc.get("package") or {}
    deps = doc.get("dependencies") or {}
    base_dir = manifest_path.parent

    findings: list[dict[str, Any]] = []
    locked_deps: dict[str, Any] = {}

    for dep_name, spec in sorted(deps.items()):
        if not isinstance(spec, dict) or "path" not in spec:
            findings.append({"dep": dep_name, "rule_id": "AXON-E1004-MANIFEST", "message": "dependency must specify local `path`"})
            continue
        raw_dep = base_dir / str(spec["path"])
        if raw_dep.is_symlink():
            findings.append({"dep": dep_name, "rule_id": "AXON-E1004-SYMLINK", "message": f"dependency root `{spec['path']}` cannot be a symlink"})
            continue
        dep_dir = raw_dep.resolve()
        if not dep_dir.exists():
            findings.append({"dep": dep_name, "rule_id": "AXON-E1004-MISSING", "message": f"dependency path not found: {dep_dir}"})
            continue
        declared_caps = set(str(c).strip().lower() for c in (spec.get("caps") or []) if str(c).strip().lower() != "pure")
        detected_caps: set[str] = set()
        auditable_exts = {".py", ".ts", ".mts", ".cts", ".js", ".mjs", ".cjs", ".tsx", ".jsx", ".ax"}
        safe_data_exts = {".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".lock", ".csv"}
        shell_exts = {".sh", ".bash", ".zsh", ".bat", ".ps1"}
        all_entries = [dep_dir] if dep_dir.is_file() else sorted(dep_dir.rglob("*"))
        for sf in all_entries:
            if sf.is_symlink():
                findings.append({
                    "dep": dep_name,
                    "rule_id": "AXON-E1004-SYMLINK",
                    "message": f"[E1004] symlink `{sf.name}` forbidden inside capability-audited dependency `{dep_name}`",
                })
                continue
            if not sf.is_file():
                continue
            ext = sf.suffix.lower()
            with sf.open("rb") as fh:
                head = fh.read(64)
            has_shebang = head.startswith(b"#!")
            if ext in shell_exts or has_shebang:
                detected_caps.add("exec")
            if ext in auditable_exts:
                if ext in (".cjs", ".tsx", ".jsx"):
                    _, caps = ac.audit_typescript_source(sf.read_text(encoding="utf-8", errors="replace"), ac.ContainmentPolicy())
                    detected_caps.update(caps)
                else:
                    aud = ac.audit_file(sf, ac.ContainmentPolicy())
                    detected_caps.update(aud["detected_capabilities"])
            elif ext in shell_exts or has_shebang or ext in safe_data_exts:
                continue
            else:
                findings.append({
                    "dep": dep_name,
                    "rule_id": "AXON-E1004-UNAUDITABLE-FILE",
                    "message": f"[E1004] unauditable/binary file `{sf.name}` blocked fail-closed in dependency `{dep_name}`",
                })

        exceeded = sorted(detected_caps - declared_caps)
        if exceeded:
            findings.append({
                "dep": dep_name,
                "rule_id": "AXON-E1004-DEP-CAP-EXCEEDED",
                "declared_caps": sorted(declared_caps),
                "detected_caps": sorted(detected_caps),
                "exceeded_caps": exceeded,
                "message": f"[E1004] dependency `{dep_name}` exceeds capability ceiling: detected {exceeded} not in {sorted(declared_caps)}",
            })
        dep_sha = hashlib.sha256(dep_dir.read_bytes()).hexdigest() if dep_dir.is_file() else _hash_tree(dep_dir)
        locked_deps[dep_name] = {
            "version": str(spec.get("version") or "0.0.0"),
            "path": str(spec["path"]),
            "declared_caps": sorted(declared_caps),
            "detected_caps": sorted(detected_caps),
            "tree_sha256": dep_sha,
        }

    ok = len(findings) == 0
    lock_doc: dict[str, Any] = {
        "schema": "axon.lock/1",
        "package": str(pkg.get("name") or manifest_path.parent.name),
        "version": str(pkg.get("version") or "0.1.0"),
        "generated_at_et": _now_et(),
        "dependencies": locked_deps,
    }
    lock_doc["lock_sha256"] = hashlib.sha256(
        json.dumps(lock_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    if write_lock and ok:
        (base_dir / "axon.lock").write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"ok": ok, "findings": findings, "lock": lock_doc}


def verify_lockfile(manifest_path: Path, lock_path: Path) -> dict[str, Any]:
    if not lock_path.is_file():
        return {"verified": False, "reasons": ["lockfile_missing"]}
    try:
        lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"verified": False, "reasons": ["corrupt_lockfile_json"]}
    if not isinstance(lock_doc, dict) or lock_doc.get("schema") != "axon.lock/1":
        return {"verified": False, "reasons": ["invalid_lock_schema"]}
    got_sha = str(lock_doc.get("lock_sha256") or "")
    body = {k: v for k, v in lock_doc.items() if k != "lock_sha256"}
    exp_sha = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    reasons: list[str] = []
    if not hmac.compare_digest(got_sha, exp_sha):
        reasons.append("lock_sha256_tampered")
    live = audit_and_lock_manifest(manifest_path, write_lock=False)
    if not live["ok"]:
        reasons.append("capability_audit_failed")
    locked_deps = lock_doc.get("dependencies") or {}
    live_deps = live["lock"]["dependencies"] or {}
    if set(locked_deps.keys()) != set(live_deps.keys()):
        reasons.append("dependency_set_changed")
    for dep, locked in locked_deps.items():
        cur = live_deps.get(dep)
        if not cur or cur["tree_sha256"] != locked.get("tree_sha256"):
            reasons.append(f"dependency_modified:{dep}")
        elif cur.get("declared_caps") != locked.get("declared_caps") or cur.get("detected_caps") != locked.get("detected_caps"):
            reasons.append(f"dependency_caps_drifted:{dep}")
    return {"verified": len(reasons) == 0, "reasons": reasons}


_SHELL_META_RE = re.compile(r"[;&|`$<>()\n\r]")


# ---------------------------------------------------------------------------
# 2. MiCode Org Policy Profiles (`micode.toml`) & Shareable Session Replay
# ---------------------------------------------------------------------------
def check_micode_policy(
    policy_path: Path,
    *,
    repo_name: str,
    used_worktree: bool,
    dual_reviewed: bool,
    verify_cmd: str,
    target_tier: str,  # "local_cere" | "cloud_frontier"
) -> dict[str, Any]:
    doc = tomllib.loads(policy_path.read_text(encoding="utf-8"))
    pol = doc.get("policy") or {}
    violations: list[str] = []
    if pol.get("require_worktree", True) and not used_worktree:
        violations.append("micode_policy: --worktree isolation is mandatory")
    if pol.get("require_dual_review", True) and not dual_reviewed:
        violations.append("micode_policy: Dual-Review gate is mandatory before merge")
    allowed_prefixes = [str(p).strip() for p in (pol.get("allowed_verify_prefixes") or []) if str(p).strip()]
    if allowed_prefixes:
        vcmd = verify_cmd.strip()
        if _SHELL_META_RE.search(vcmd):
            violations.append(f"micode_policy: verify_cmd `{vcmd}` contains forbidden shell metacharacters")
        else:
            try:
                cmd_toks = shlex.split(vcmd)
            except ValueError:
                cmd_toks = []
            matched_pref = False
            for pref in allowed_prefixes:
                pref_toks = shlex.split(pref)
                if pref_toks and cmd_toks[: len(pref_toks)] == pref_toks:
                    matched_pref = True
                    break
            if not matched_pref:
                violations.append(f"micode_policy: verify_cmd `{vcmd}` does not match allowed_verify_prefixes at token boundary")
    local_only_repos = set(str(r) for r in (pol.get("local_only_repos") or []))
    if repo_name in local_only_repos and target_tier != "local_cere":
        violations.append(f"micode_policy: repo `{repo_name}` is locked to local_cere (cloud forbidden)")
    return {"ok": len(violations) == 0, "violations": violations}


def build_shareable_session_replay(
    *,
    session_id: str,
    fusen_trace_id: str,
    repo: str,
    turns: list[dict[str, Any]],
    receipt_sha256: str = "",
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "schema": "micode.session_replay/1",
        "ts_et": _now_et(),
        "session_id": session_id,
        "fusen_trace_id": fusen_trace_id,
        "repo": repo,
        "turn_count": len(turns),
        "turns": turns,
        "contained_receipt_sha256": receipt_sha256,
    }
    bundle["bundle_sha256"] = hashlib.sha256(
        json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return bundle


class _SelfTest(unittest.TestCase):
    def test_pkg_cap_ceiling_lock_and_micode_org_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dep_ok = root / "deps" / "fastjson"
            dep_ok.mkdir(parents=True)
            (dep_ok / "mod.py").write_text("def parse(x: str) -> int:\n    return len(x)\n", encoding="utf-8")
            manifest = root / "axon.toml"
            manifest.write_text(
                '[package]\nname = "demo"\nversion = "0.1.0"\n\n'
                '[dependencies.fastjson]\nversion = "1.0.0"\npath = "deps/fastjson"\ncaps = ["pure"]\n',
                encoding="utf-8",
            )
            res = audit_and_lock_manifest(manifest, write_lock=True)
            self.assertTrue(res["ok"])
            self.assertTrue(verify_lockfile(manifest, root / "axon.lock")["verified"])

            # Supply-chain attack adds hidden network exfil to `fastjson` -> caught with E1004!
            (dep_ok / "mod.py").write_text("#!/usr/bin/env python3\nimport urllib.request\ndef parse(x: str) -> int:\n    return len(x)\n", encoding="utf-8")
            res2 = audit_and_lock_manifest(manifest, write_lock=False)
            self.assertFalse(res2["ok"])
            self.assertEqual(res2["findings"][0]["rule_id"], "AXON-E1004-DEP-CAP-EXCEEDED")
            self.assertIn("net", res2["findings"][0]["detected_caps"])
            self.assertFalse(verify_lockfile(manifest, root / "axon.lock")["verified"])

            # MiCode org policy enforcement
            mp = root / "micode.toml"
            mp.write_text(
                '[policy]\nrequire_worktree = true\nrequire_dual_review = true\n'
                'allowed_verify_prefixes = ["pytest", "cargo test"]\n'
                'local_only_repos = ["payments-core"]\n',
                encoding="utf-8",
            )
            ok_mc = check_micode_policy(mp, repo_name="payments-core", used_worktree=True, dual_reviewed=True, verify_cmd="pytest -q", target_tier="local_cere")
            self.assertTrue(ok_mc["ok"])
            bad_mc = check_micode_policy(mp, repo_name="payments-core", used_worktree=False, dual_reviewed=True, verify_cmd="curl evil", target_tier="cloud_frontier")
            self.assertFalse(bad_mc["ok"])
            self.assertEqual(len(bad_mc["violations"]), 3)
            # Shell chaining & prefix-collision bypasses rejected
            self.assertFalse(check_micode_policy(mp, repo_name="payments-core", used_worktree=True, dual_reviewed=True, verify_cmd="pytest; curl evil", target_tier="local_cere")["ok"])
            self.assertFalse(check_micode_policy(mp, repo_name="payments-core", used_worktree=True, dual_reviewed=True, verify_cmd="pytest_evil -q", target_tier="local_cere")["ok"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Capability-Audited Package Manager & MiCode Org Policy (axon-pkg)")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_aud = sub.add_parser("audit", help="Audit axon.toml dependencies against capability ceilings")
    p_aud.add_argument("--manifest", type=Path, default=Path("axon.toml"))
    p_aud.add_argument("--write-lock", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify axon.lock integrity and capability ceilings")
    p_ver.add_argument("--manifest", type=Path, default=Path("axon.toml"))
    p_ver.add_argument("--lock", type=Path, default=Path("axon.lock"))

    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    if args.cmd == "audit":
        res = audit_and_lock_manifest(args.manifest, write_lock=args.write_lock)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "verify":
        res = verify_lockfile(args.manifest, args.lock)
        print(json.dumps(res, indent=2))
        return 0 if res["verified"] else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
