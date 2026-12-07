#!/usr/bin/env python3
"""Axon Capability-Diff CI Gate & SARIF 2.1.0 Exporter (`axon-ci-gate`).

Scans files or a git PR range (`--base <ref> --head <ref>`) for `@[contained]`
capability violations (`E1001`) and capability expansions (`base` -> `head`), emitting:
  - Standard **SARIF 2.1.0** (`--sarif out.sarif`) for GitHub Code Scanning / Security tab
  - PR Comment **Markdown** capability-diff table (`--markdown out.md`)
  - Signed SHA-256 CI gate receipt (`--receipt out.json`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_contained as ac  # noqa: E402

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"

SARIF_RULES = [
    {"id": "AXON-E1000-SYNTAX", "shortDescription": {"text": "Syntax or unsupported-language error during @[contained] audit"}},
    {"id": "AXON-E1001-FS", "shortDescription": {"text": "Unauthorized filesystem capability under @[contained]"}},
    {"id": "AXON-E1001-NET", "shortDescription": {"text": "Unauthorized network capability under @[contained]"}},
    {"id": "AXON-E1001-EXEC", "shortDescription": {"text": "Unauthorized process execution capability under @[contained]"}},
    {"id": "AXON-E1001-EVAL", "shortDescription": {"text": "Dynamic eval/reflection sandbox escape under @[contained]"}},
    {"id": "AXON-E1001-ENV", "shortDescription": {"text": "Unauthorized environment variable read under @[contained]"}},
    {"id": "AXON-E1001-TRAVERSAL", "shortDescription": {"text": "Path traversal (`..`) refused under @[contained]"}},
    {"id": "AXON-E1001-AX", "shortDescription": {"text": "Axon compiler E1001 @[contained] capability escape"}},
    {"id": "AXON-CHECK-FAIL", "shortDescription": {"text": "Axon check failure"}},
    {"id": "AXON-E1002-CAP-EXPAND", "shortDescription": {"text": "PR expands file capabilities beyond base revision"}},
]


def _git_show(repo: Path, ref: str, rel_path: str) -> str | None:
    p = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{rel_path}"], capture_output=True, text=True, check=False)
    return p.stdout if p.returncode == 0 else None


def _git_changed_files(repo: Path, base: str, head: str) -> list[str]:
    p = subprocess.run(
        ["git", "-C", str(repo), "diff", "--diff-filter=ACMR", "--name-only", f"{base}...{head}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode != 0:
        raise RuntimeError(f"git diff failed for {base}...{head} (rc={p.returncode}): {(p.stderr or '').strip()}")
    exts = (".py", ".ts", ".mts", ".cts", ".js", ".mjs", ".cjs", ".ax")
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip().endswith(exts)]


def _git_verify_ref(repo: Path, ref: str) -> None:
    p = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", ref], capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"invalid git ref `{ref}`: {(p.stderr or '').strip()}")


def _git_merge_base(repo: Path, base: str, head: str = "HEAD") -> str:
    p = subprocess.run(["git", "-C", str(repo), "merge-base", base, head], capture_output=True, text=True, check=False)
    if p.returncode != 0 or not p.stdout.strip():
        return base
    return p.stdout.strip()


def scan_paths_and_diff(
    *,
    repo: Path,
    paths: list[Path],
    policy: ac.ContainmentPolicy,
    base_ref: str | None = None,
    fail_on_expansion: bool = True,
) -> dict[str, Any]:
    """Audit target files against policy and optional `base_ref` merge-base capability-diff."""
    effective_base: str | None = None
    if base_ref:
        _git_verify_ref(repo, base_ref)
        effective_base = _git_merge_base(repo, base_ref, "HEAD")
    file_reports: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []

    for fp in paths:
        if not fp.is_file():
            continue
        try:
            rel = str(fp.resolve().relative_to(repo.resolve()))
        except ValueError:
            rel = str(fp)
        audit = ac.audit_file(fp, policy)
        added_caps: list[str] = []
        base_caps: list[str] = []
        if effective_base:
            base_src = _git_show(repo, effective_base, rel)
            if base_src is not None:
                lang = audit["language"]
                if lang == "python":
                    _, bc = ac.audit_python_source(base_src, ac.ContainmentPolicy())
                elif lang == "typescript":
                    _, bc = ac.audit_typescript_source(base_src, ac.ContainmentPolicy())
                else:
                    bc = set()
                base_caps = sorted(bc)
                added_caps = sorted(set(audit["detected_capabilities"]) - bc)
            else:
                added_caps = sorted(audit["detected_capabilities"])

        for v in audit["violations"]:
            all_findings.append({"file": rel, **v})
        if fail_on_expansion and added_caps:
            all_findings.append({
                "file": rel,
                "rule_id": "AXON-E1002-CAP-EXPAND",
                "capability": ",".join(added_caps),
                "line": 1,
                "col": 1,
                "message": f"[E1002] PR expanded capabilities on `{rel}`: added {added_caps} (base={base_caps}, head={audit['detected_capabilities']})",
                "remediation": "Remove new capability usage or explicitly approve capability grant in policy.",
            })

        file_reports.append({
            "file": rel,
            "language": audit["language"],
            "base_capabilities": base_caps,
            "head_capabilities": audit["detected_capabilities"],
            "added_capabilities": added_caps,
            "violation_count": len(audit["violations"]),
            "ok": len(audit["violations"]) == 0 and (not fail_on_expansion or not added_caps),
        })

    passed = len(all_findings) == 0
    summary = {
        "schema": "axon.ci_gate.report/1",
        "passed": passed,
        "files_scanned": len(file_reports),
        "finding_count": len(all_findings),
        "policy": policy.to_dict(),
        "policy_sha256": policy.digest_sha256(),
        "files": file_reports,
        "findings": all_findings,
    }
    summary["receipt_sha256"] = hashlib.sha256(
        json.dumps(summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return summary


def build_sarif(report: dict[str, Any]) -> dict[str, Any]:
    """Convert CI gate findings into GitHub Code Scanning SARIF 2.1.0 JSON."""
    results: list[dict[str, Any]] = []
    for f in report.get("findings") or []:
        results.append({
            "ruleId": f["rule_id"],
            "level": "error",
            "message": {"text": f"{f['message']} — Fix: {f['remediation']}"},
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": {"uri": f["file"]},
                    "region": {"startLine": max(1, int(f.get("line", 1))), "startColumn": max(1, int(f.get("col", 1)))},
                }
            }],
        })
    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "Axon Contained CI Gate",
                    "version": "0.1.0",
                    "rules": SARIF_RULES,
                }
            },
            "results": results,
        }],
    }


def render_pr_markdown(report: dict[str, Any]) -> str:
    badge = "PASS" if report["passed"] else "FAIL (`E1001` / Capability Escape Detected)"
    lines = [
        f"## Axon `@[contained]` Capability-Diff CI Gate — **{badge}**",
        "",
        f"- **Files Scanned:** `{report['files_scanned']}` | **Findings:** `{report['finding_count']}` | **Receipt SHA-256:** `{report['receipt_sha256'][:16]}...`",
        "",
        "| File | Lang | Base Caps | Head Caps | Added Caps | Violations | Status |",
        "|---|---|---|---|---|---:|---|",
    ]
    for f in report.get("files") or []:
        st = "PASS" if f["ok"] else "BLOCKED"
        lines.append(
            f"| `{f['file']}` | `{f['language']}` | `{f['base_capabilities']}` | `{f['head_capabilities']}` | "
            f"`{f['added_capabilities']}` | `{f['violation_count']}` | **{st}** |"
        )
    if report.get("findings"):
        lines.extend(["", "### Blocking Findings", ""])
        for fd in report["findings"][:20]:
            lines.append(f"- `{fd['file']}:{fd['line']}` `{fd['rule_id']}`: {fd['message']}")
    return "\n".join(lines) + "\n"


class _SelfTest(unittest.TestCase):
    def test_capability_diff_gate_and_sarif_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.email", "ci@axon.local"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "Axon CI"], cwd=str(repo), check=True)
            f = repo / "agent.py"
            f.write_text("def score(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "agent.py"], cwd=str(repo), check=True)
            subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "base"], cwd=str(repo), check=True)

            # Clean edit -> PASS, 0 SARIF results
            rep_ok = scan_paths_and_diff(repo=repo, paths=[f], policy=ac.ContainmentPolicy(), base_ref="HEAD")
            self.assertTrue(rep_ok["passed"])
            sarif_ok = build_sarif(rep_ok)
            self.assertEqual(sarif_ok["version"], "2.1.0")
            self.assertEqual(len(sarif_ok["runs"][0]["results"]), 0)

            # Capability expansion -> BLOCKED with E1001-NET + E1002-CAP-EXPAND in SARIF + PR Markdown
            f.write_text("import urllib.request\ndef score(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
            rep_bad = scan_paths_and_diff(repo=repo, paths=[f], policy=ac.ContainmentPolicy(), base_ref="HEAD")
            self.assertFalse(rep_bad["passed"])
            sarif_bad = build_sarif(rep_bad)
            rids = {r["ruleId"] for r in sarif_bad["runs"][0]["results"]}
            self.assertIn("AXON-E1001-NET", rids)
            self.assertIn("AXON-E1002-CAP-EXPAND", rids)
            md = render_pr_markdown(rep_bad)
            self.assertIn("BLOCKED", md)
            self.assertIn("AXON-E1001-NET", md)

            # Fail-closed when git ref does not exist
            with self.assertRaises(RuntimeError):
                _git_changed_files(repo, "nonexistent-ref-xyz", "HEAD")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Capability-Diff CI Gate & SARIF 2.1.0 Exporter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--base", default=None, help="Base git ref for capability-diff (e.g. origin/main)")
    ap.add_argument("--head", default="HEAD", help="Head git ref when auto-discovering changed files")
    ap.add_argument("--paths", nargs="*", type=Path, default=[])
    ap.add_argument("--include-prefix", default="", help="Comma-separated repo-relative path prefixes to scope diff scanning (e.g. contained/,agents/)")
    ap.add_argument("--fs", default="none")
    ap.add_argument("--net", default="none")
    ap.add_argument("--exec", dest="exec_allow", default="none")
    ap.add_argument("--allow-expansion", action="store_true")
    ap.add_argument("--sarif", type=Path, default=None)
    ap.add_argument("--markdown", type=Path, default=None)
    ap.add_argument("--receipt", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    policy = ac.ContainmentPolicy(
        fs_allow=ac._parse_csv_list(args.fs),
        net_allow=ac._parse_csv_list(args.net),
        exec_allow=ac._parse_csv_list(args.exec_allow),
    )
    target_paths = list(args.paths)
    if not target_paths and args.base:
        if args.head != "HEAD":
            print("[ERROR] --head must be HEAD when auditing working-tree files", file=sys.stderr)
            return 2
        try:
            changed = _git_changed_files(args.repo, args.base, args.head)
        except RuntimeError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        prefixes = tuple(x.strip() for x in (args.include_prefix or "").split(",") if x.strip())
        if prefixes:
            changed = [rel for rel in changed if rel.startswith(prefixes)]
        target_paths = [args.repo / rel for rel in changed]

    try:
        rep = scan_paths_and_diff(
            repo=args.repo,
            paths=target_paths,
            policy=policy,
            base_ref=args.base,
            fail_on_expansion=not args.allow_expansion,
        )
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    if args.sarif:
        args.sarif.parent.mkdir(parents=True, exist_ok=True)
        args.sarif.write_text(json.dumps(build_sarif(rep), indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_pr_markdown(rep), encoding="utf-8")
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(render_pr_markdown(rep))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
