#!/usr/bin/env python3
"""Axon RSI Dispatch — End-to-End Autonomous Spec -> MiCode -> Test -> Neon Verify Pipeline.

Closes RSI Gap #4: turns manual orchestration into a first-class unattended RSI runner:
  1. Auto-Anchor Spec: extracts live symbol + line-number anchors for every target file.
  2. MiCode Execute: invokes `/usr/local/bin/micode --model claude-fusen-local exec --mode auto`.
  3. Local Test Gate: executes required verification commands (`WrongAcc == 0`, exit 0).
  4. Live Neon Diff Verification: submits `git diff` + test summary to
     `POST http://127.0.0.1:18498/v1/agy/escalate` via `neon_diff_verifier.py`.
  5. Receipt & Optional Auto-Commit: appends structured receipt to
     `/var/lib/axon-forge/telemetry/rsi_dispatch_history.jsonl`; only commits when
     `--auto-commit` is passed AND both local tests AND Neon `VERDICT == APPROVE` pass.
Never touches GPU 1 (`:18307` / `cere-t4.service`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import best_of_n_verifier as bon  # noqa: E402
import dual_code_reviewer as dcr  # noqa: E402
import neon_diff_verifier as ndv  # noqa: E402
import neon_review_rlvr_harvester as nrh  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_MICODE_BIN = "/usr/local/bin/micode"
DEFAULT_HISTORY_PATH = Path("/var/lib/axon-forge/telemetry/rsi_dispatch_history.jsonl")
SYMBOL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def extract_symbol_anchors(file_path: Path, max_symbols: int = 35) -> list[str]:
    if not file_path.is_file():
        return []
    anchors: list[str] = []
    try:
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for idx, line in enumerate(lines, start=1):
        m = SYMBOL_RE.match(line)
        if m:
            anchors.append(f"L{idx}: {line.strip()[:96]}")
            if len(anchors) >= max_symbols:
                break
    return anchors


def build_anchored_prompt(task: str, target_files: list[Path], test_cmds: list[str]) -> str:
    sections = [task.strip(), "", "[AUTO-ANCHOR SYMBOL MAP]"]
    for p in target_files:
        syms = extract_symbol_anchors(p)
        if syms:
            sections.append(f"File: {p} ({len(syms)} symbols indexed)")
            sections.extend(f"  {s}" for s in syms)
        else:
            sections.append(f"File: {p}")
    if test_cmds:
        sections.append("")
        sections.append("[REQUIRED VERIFICATION COMMANDS]")
        sections.extend(f"- {c}" for c in test_cmds)
    sections.append("")
    sections.append(
        "Constraints: Batch independent commands, jump straight to anchored lines, "
        "do not run git commit, and NEVER touch GPU 1 (:18307 / cere-t4.service)."
    )
    return "\n".join(sections)


FORBIDDEN_GPU1_TOKENS = (":18307", "cere-t4", "prod-t4", "gpu1")


def _assert_not_gpu1(val: str | None) -> None:
    if not val:
        return
    low = str(val).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing forbidden GPU 1 reference ({tok}): {val}")


def run_rsi_dispatch(
    *,
    repo_dir: Path,
    task: str,
    target_files: list[Path],
    test_cmds: list[str],
    micode_bin: str = DEFAULT_MICODE_BIN,
    micode_model: str = "cereworld",
    neon_endpoint: str = ndv.DEFAULT_ENDPOINT,
    neon_timeout_s: int = 240,
    dual_review: bool = False,
    best_of_n: int = 1,
    max_local_retries: int = 1,
    use_worktree: bool = False,
    history_path: Path | None = DEFAULT_HISTORY_PATH,
    auto_commit: bool = False,
    commit_message: str | None = None,
    exec_fn: Any | None = None,
    allowed_prefixes: list[str] | None = None,
    immutable_tests: bool = False,
) -> dict[str, Any]:
    _assert_not_gpu1(neon_endpoint)
    _assert_not_gpu1(os.environ.get("MICODE_PROVIDER_BASE_URL"))
    if auto_commit and not test_cmds:
        raise ValueError("auto_commit=True requires at least one non-empty verification command in test_cmds")

    wt_dir: Path | None = None
    work_repo = repo_dir
    if use_worktree:
        wt_dir = Path(tempfile.mkdtemp(prefix="axon_dispatch_wt_"))
        wt_add = subprocess.run(
            ["git", "-C", str(repo_dir), "worktree", "add", "--detach", str(wt_dir), "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if wt_add.returncode != 0:
            shutil.rmtree(wt_dir, ignore_errors=True)
            raise RuntimeError(f"git worktree add failed: {(wt_add.stderr or wt_add.stdout).strip()[:200]}")
        work_repo = wt_dir

    def _to_rel(p: Path) -> Path:
        try:
            return p.resolve().relative_to(repo_dir.resolve()) if p.is_absolute() else p
        except ValueError:
            return p

    rel_targets = [_to_rel(p) for p in target_files]
    resolved_targets = [
        (work_repo / p) if not p.is_absolute() else p
        for p in rel_targets
    ]
    orig_resolved_targets = [
        (repo_dir / p) if not p.is_absolute() else p
        for p in rel_targets
    ]
    t0 = time.perf_counter()
    try:
        return _run_rsi_dispatch_inner(
            repo_dir=repo_dir,
            work_repo=work_repo,
            task=task,
            resolved_targets=resolved_targets,
            orig_resolved_targets=orig_resolved_targets,
            test_cmds=test_cmds,
            micode_bin=micode_bin,
            micode_model=micode_model,
            neon_endpoint=neon_endpoint,
            neon_timeout_s=neon_timeout_s,
            dual_review=dual_review,
            best_of_n=best_of_n,
            max_local_retries=max_local_retries,
            use_worktree=use_worktree,
            history_path=history_path,
            auto_commit=auto_commit,
            commit_message=commit_message,
            exec_fn=exec_fn,
            t0=t0,
            allowed_prefixes=allowed_prefixes,
            immutable_tests=immutable_tests,
        )
    finally:
        if wt_dir is not None:
            subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(wt_dir)],
                capture_output=True,
                check=False,
            )
            shutil.rmtree(wt_dir, ignore_errors=True)


def _run_rsi_dispatch_inner(
    *,
    repo_dir: Path,
    work_repo: Path,
    task: str,
    resolved_targets: list[Path],
    orig_resolved_targets: list[Path],
    test_cmds: list[str],
    micode_bin: str,
    micode_model: str,
    neon_endpoint: str,
    neon_timeout_s: int,
    dual_review: bool,
    best_of_n: int,
    max_local_retries: int,
    use_worktree: bool,
    history_path: Path | None,
    auto_commit: bool,
    commit_message: str | None,
    exec_fn: Any | None,
    t0: float,
    allowed_prefixes: list[str] | None = None,
    immutable_tests: bool = False,
) -> dict[str, Any]:
    anchored_prompt = build_anchored_prompt(task, resolved_targets, test_cmds)

    def _invoke_local(prompt_text: str) -> tuple[int, str]:
        if exec_fn is not None:
            return exec_fn(prompt_text, work_repo)
        env = dict(os.environ)
        env.setdefault("MICODE_PROVIDER", "openai")
        env.setdefault("MICODE_PROVIDER_BASE_URL", "http://127.0.0.1:18496")
        env.setdefault("MICODE_PROVIDER_MODEL", micode_model)
        env.setdefault("MICODE_SESSION_LOG", "0")
        env.setdefault("MICODE_SKILLS_BUILTINS", "off")
        env.setdefault("MICODE_CAPTURE_TRUST_CASES", "off")
        proc = subprocess.run(
            [micode_bin, "--no-skills", "--no-mcp", "--model", micode_model, "exec", "--mode", "auto", "--format", "jsonl", prompt_text],
            cwd=str(work_repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        return proc.returncode, (proc.stdout or "")[-4000:]

    def _run_tests() -> tuple[bool, list[dict[str, Any]]]:
        results: list[dict[str, Any]] = []
        all_ok = True
        for cmd in test_cmds:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(work_repo),
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            ok = proc.returncode == 0
            all_ok = all_ok and ok
            results.append({
                "cmd": cmd,
                "returncode": proc.returncode,
                "ok": ok,
                "tail": ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-600:],
            })
        return all_ok, results

    # 1. Execute via MiCode (single shot OR Parallel Best-of-N Verifier-Guided Search)
    bon_report: dict[str, Any] | None = None
    if best_of_n > 1:
        bon_exec = (lambda p, d, _i: exec_fn(p, d)) if exec_fn is not None else None
        bon_report = bon.run_best_of_n(
            repo_dir=work_repo,
            task=task,
            anchored_prompt=anchored_prompt,
            target_files=resolved_targets,
            test_cmds=test_cmds,
            n=best_of_n,
            micode_bin=micode_bin,
            micode_model=micode_model,
            exec_fn=bon_exec,
            apply_winner=True,
            harvest_grpo=True,
        )
        micode_rc = 0 if bon_report.get("pass_at_n") else 1
        micode_out = f"best_of_n={best_of_n} passing={bon_report.get('passing_count')} winner={bon_report.get('winner_idx')}"
    else:
        micode_rc, micode_out = _invoke_local(anchored_prompt)

    # 2. Run local verification test commands (with bounded self-repair retry before escalation)
    cmds_ok, test_results = _run_tests()
    tests_ok = micode_rc == 0 and cmds_ok
    local_retries_used = 0
    retry_budget = min(3, max(0, int(max_local_retries)))
    while not tests_ok and best_of_n <= 1 and local_retries_used < retry_budget:
        local_retries_used += 1
        failed_blocks = [
            f"FAILED CMD (rc={t['returncode']}): {t['cmd']}\nERROR TAIL:\n{t['tail']}"
            for t in test_results
            if not t["ok"]
        ]
        if not failed_blocks and micode_rc != 0:
            failed_blocks.append(f"PREVIOUS EXECUTOR FAILED (rc={micode_rc}):\n{micode_out[-600:]}")
        repair_prompt = (
            build_anchored_prompt(task, resolved_targets, test_cmds)
            + f"\n\nSELF-REPAIR RETRY {local_retries_used}/{retry_budget}:\n"
            + "Fix the exact verification failure below without breaking existing behavior:\n"
            + "\n\n".join(failed_blocks)
        )
        micode_rc, micode_out = _invoke_local(repair_prompt)
        cmds_ok, test_results = _run_tests()
        tests_ok = micode_rc == 0 and cmds_ok

    # 3. Collect git diff against HEAD (intent-to-add new target files so worktree mode captures new files too)
    if use_worktree:
        new_targets = [str(p) for p in resolved_targets if p.is_file()]
        if new_targets:
            subprocess.run(["git", "-C", str(work_repo), "add", "-N", "--", *new_targets], capture_output=True, check=False)
    diff_proc = subprocess.run(
        ["git", "-C", str(work_repo), "diff", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    diff_text = diff_proc.stdout or ""
    neon_res: dict[str, Any] = {"skipped": True, "verdict": "SKIPPED"}
    dual_res: dict[str, Any] | None = None
    if tests_ok and diff_text.strip():
        summary = (
            f"RSI Dispatch task: {task[:200]} | micode_rc={micode_rc} | "
            f"tests={sum(1 for t in test_results if t['ok'])}/{len(test_results)} PASS. "
            "End your review with VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED."
        )
        if dual_review:
            eff_prefixes = list(allowed_prefixes) if allowed_prefixes else []
            if not eff_prefixes:
                for tp in resolved_targets:
                    try:
                        eff_prefixes.append(tp.resolve().relative_to(work_repo.resolve()).as_posix())
                    except ValueError:
                        eff_prefixes.append(tp.as_posix())
            dual_res = dcr.run_dual_review(
                diff_text,
                summary,
                neon_endpoint=neon_endpoint,
                neon_timeout_s=neon_timeout_s,
                allowed_prefixes=(eff_prefixes or None),
                immutable_tests=immutable_tests,
            )
            dr = dual_res["receipt"]
            neon_res = {
                "ok": dr["neon_ok"],
                "verdict": dr["final_verdict"],
                "response": {"response": dual_res.get("neon_response", "")},
            }
        else:
            payload = ndv.build_payload(diff_text, summary, timeout_s=neon_timeout_s)
            neon_res = ndv.submit_escalate(payload, endpoint=neon_endpoint, timeout_s=neon_timeout_s)

    approved = bool(tests_ok and neon_res.get("verdict") == ndv.VERDICT_APPROVE)
    neon_harvest: dict[str, Any] | None = None
    pending_dir = (history_path.parent / "neon_pending_reviews") if history_path is not None else None
    if pending_dir is not None and diff_text.strip():
        target_key = f"{repo_dir}|{'|'.join(sorted(str(p) for p in resolved_targets))}"
        import hashlib
        key_file = pending_dir / f"{hashlib.sha256(target_key.encode('utf-8')).hexdigest()[:16]}.json"
        if neon_res.get("verdict") == ndv.VERDICT_CHANGES_REQUESTED:
            pending_dir.mkdir(parents=True, exist_ok=True)
            critique = str((neon_res.get("response") or {}).get("response") or neon_res.get("raw") or "")
            key_file.write_text(
                json.dumps({"task": task, "rejected_diff": diff_text, "neon_critique": critique}, sort_keys=True),
                encoding="utf-8",
            )
        elif approved and key_file.is_file():
            try:
                prev = json.loads(key_file.read_text(encoding="utf-8"))
                pair = nrh.build_neon_review_rlvr_pair(
                    task=str(prev.get("task") or task),
                    rejected_diff=str(prev.get("rejected_diff") or ""),
                    neon_critique=str(prev.get("neon_critique") or ""),
                    approved_diff=diff_text,
                    repo=repo_dir.name,
                )
                rlvr_sink = history_path.parent / "neon_review_rlvr.jsonl"
                neon_harvest = nrh.append_neon_review_pair(pair, out_jsonl=rlvr_sink)
                key_file.unlink(missing_ok=True)
            except Exception as exc:
                neon_harvest = {"written": False, "error": str(exc)[:160]}

    applied_from_worktree = False
    if approved and use_worktree and diff_text.strip():
        ap_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "apply", "--whitespace=nowarn", "-"],
            input=diff_text,
            capture_output=True,
            text=True,
            check=False,
        )
        applied_from_worktree = ap_proc.returncode == 0
        if not applied_from_worktree:
            approved = False

    committed = False
    if approved and auto_commit:
        msg = commit_message or f"rsi-dispatch: {task[:60].strip()}"
        add_files = [str(p) for p in orig_resolved_targets if p.exists()]
        if add_files:
            subprocess.run(["git", "-C", str(repo_dir), "add", "--", *add_files], check=False)
            cproc = subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", msg], capture_output=True, text=True, check=False)
            committed = cproc.returncode == 0

    receipt = {
        "schema": "axon.rsi_dispatch.receipt/1",
        "ts_et": _now_et(),
        "repo_dir": str(repo_dir),
        "use_worktree": bool(use_worktree),
        "applied_from_worktree": applied_from_worktree,
        "task": task[:240],
        "target_files": [str(p) for p in orig_resolved_targets],
        "micode_rc": micode_rc,
        "tests_ok": tests_ok,
        "test_results": test_results,
        "diff_bytes": len(diff_text.encode("utf-8")),
        "neon_verdict": neon_res.get("verdict"),
        "neon_ok": bool(neon_res.get("ok", False)),
        "dual_review": dual_res["receipt"] if dual_res is not None else None,
        "best_of_n": bon_report,
        "approved": approved,
        "neon_rlvr_harvest": neon_harvest,
        "committed": committed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "local_retries_used": local_retries_used,
        "local_resolved": bool(micode_rc == 0 and tests_ok),
    }
    if history_path is not None:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(receipt, sort_keys=True) + "\n")
    return receipt


class _SelfTest(unittest.TestCase):
    def test_end_to_end_hermetic_dispatch_with_mock_neon(self) -> None:
        class MockNeon(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                raw = json.dumps({"ok": True, "status": "SUCCESS", "response": "Clean diff.\nVERDICT: APPROVE"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockNeon)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                repo = Path(td) / "repo"
                repo.mkdir()
                subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
                subprocess.run(["git", "config", "user.email", "test@axon.local"], cwd=str(repo), check=True)
                subprocess.run(["git", "config", "user.name", "Axon Test"], cwd=str(repo), check=True)
                target = repo / "sample.py"
                target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
                subprocess.run(["git", "add", "sample.py"], cwd=str(repo), check=True)
                subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

                def fake_micode(prompt: str, rdir: Path) -> tuple[int, str]:
                    assert "L1: def add(a, b):" in prompt
                    (rdir / "sample.py").write_text("def add(a, b):\n    return int(a) + int(b)\n", encoding="utf-8")
                    return 0, "ok"

                hist = Path(td) / "dispatch_history.jsonl"
                res = run_rsi_dispatch(
                    repo_dir=repo,
                    task="Coerce add args to int",
                    target_files=[target],
                    test_cmds=["python3 -c 'import sample; assert sample.add(2, 3) == 5'"],
                    neon_endpoint=f"http://127.0.0.1:{port}/v1/agy/escalate",
                    history_path=hist,
                    auto_commit=True,
                    exec_fn=fake_micode,
                )
                self.assertTrue(res["tests_ok"])
                self.assertEqual(res["neon_verdict"], "APPROVE")
                self.assertTrue(res["approved"])
                self.assertTrue(res["committed"])
                self.assertEqual(res["local_retries_used"], 0)
                self.assertTrue(hist.is_file())

                # Verify bounded self-repair retry recovers a failing first attempt with error tail injected
                attempts: list[str] = []

                def flaky_micode(prompt: str, rdir: Path) -> tuple[int, str]:
                    attempts.append(prompt)
                    if len(attempts) == 1:
                        (rdir / "sample.py").write_text("def add(a, b):\n    return int(a) - int(b) - 99\n", encoding="utf-8")
                    else:
                        self.assertIn("SELF-REPAIR RETRY 1/1", prompt)
                        self.assertIn("AssertionError", prompt)
                        (rdir / "sample.py").write_text("def add(a, b):\n    return int(a) + int(b) + 0\n", encoding="utf-8")
                    return 0, "ok"

                res2 = run_rsi_dispatch(
                    repo_dir=repo,
                    task="Keep add summing integers",
                    target_files=[target],
                    test_cmds=["python3 -B -c 'import sample; assert sample.add(2, 3) == 5'"],
                    neon_endpoint=f"http://127.0.0.1:{port}/v1/agy/escalate",
                    max_local_retries=1,
                    history_path=hist,
                    auto_commit=False,
                    exec_fn=flaky_micode,
                )
                self.assertEqual(len(attempts), 2)
                self.assertEqual(res2["local_retries_used"], 1)
                self.assertTrue(res2["tests_ok"])
                self.assertTrue(res2["local_resolved"])
                self.assertTrue(res2["approved"])

                # Verify --worktree isolates failing edits (main repo stays untouched) and applies approved edits cleanly
                subprocess.run(["git", "-C", str(repo), "checkout", "--", "sample.py"], check=True)
                res_wt_fail = run_rsi_dispatch(
                    repo_dir=repo,
                    task="Failing worktree edit must not dirty main repo",
                    target_files=[target],
                    test_cmds=["python3 -B -c 'import sample; assert sample.add(2, 3) == 5'"],
                    neon_endpoint=f"http://127.0.0.1:{port}/v1/agy/escalate",
                    max_local_retries=0,
                    use_worktree=True,
                    history_path=hist,
                    auto_commit=False,
                    exec_fn=lambda _p, rdir: ((rdir / "sample.py").write_text("def add(a, b):\n    return -999\n", encoding="utf-8") and False) or (0, "ok"),
                )
                self.assertFalse(res_wt_fail["tests_ok"])
                self.assertEqual(
                    subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip(),
                    "",
                )
                res_wt_ok = run_rsi_dispatch(
                    repo_dir=repo,
                    task="Approved worktree edit applies cleanly",
                    target_files=[target],
                    test_cmds=["python3 -B -c 'import sample; assert sample.add(2, 3) == 5'"],
                    neon_endpoint=f"http://127.0.0.1:{port}/v1/agy/escalate",
                    max_local_retries=0,
                    use_worktree=True,
                    history_path=hist,
                    auto_commit=True,
                    exec_fn=lambda _p, rdir: ((rdir / "sample.py").write_text("def add(a, b):\n    return int(a) + int(b)  # wt\n", encoding="utf-8") and False) or (0, "ok"),
                )
                self.assertTrue(res_wt_ok["approved"])
                self.assertTrue(res_wt_ok["applied_from_worktree"])
                self.assertTrue(res_wt_ok["committed"])
                self.assertIn("# wt", (repo / "sample.py").read_text(encoding="utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", type=Path, default=Path("/home/cklaus/projects/axon"))
    ap.add_argument("--task", default="")
    ap.add_argument("--file", dest="files", action="append", type=Path, default=[])
    ap.add_argument("--test-cmd", dest="test_cmds", action="append", default=[])
    ap.add_argument("--neon-endpoint", default=ndv.DEFAULT_ENDPOINT)
    ap.add_argument("--no-dual-review", action="store_true", help="Disable parallel Local Fusen + Neon dual review")
    ap.add_argument("--best-of-n", type=int, default=1, help="Parallel Best-of-N isolated worktree candidates (1..8)")
    ap.add_argument("--max-local-retries", type=int, default=1, help="Bounded local self-repair retries on test failure (0..3)")
    ap.add_argument("--worktree", action="store_true", help="Run MiCode + tests inside an ephemeral git worktree; apply only if approved")
    ap.add_argument("--allowed-prefix", dest="allowed_prefixes", action="append", default=None)
    ap.add_argument("--immutable-tests", action="store_true")
    ap.add_argument("--auto-commit", action="store_true")
    ap.add_argument("--commit-message", default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if not args.task.strip():
        ap.error("--task is required unless --self-test is passed")
    res = run_rsi_dispatch(
        repo_dir=args.repo,
        task=args.task,
        target_files=args.files,
        test_cmds=args.test_cmds,
        neon_endpoint=args.neon_endpoint,
        dual_review=not args.no_dual_review,
        best_of_n=args.best_of_n,
        max_local_retries=args.max_local_retries,
        use_worktree=args.worktree,
        auto_commit=args.auto_commit,
        commit_message=args.commit_message,
        allowed_prefixes=args.allowed_prefixes,
        immutable_tests=args.immutable_tests,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["approved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
