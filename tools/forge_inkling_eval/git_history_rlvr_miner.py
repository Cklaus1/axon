#!/usr/bin/env python3
"""Real Git-History Multi-Turn On-Policy RLVR Miner (#2).

Mines genuine bugfix commits from a real repo (git log), materialises
reproducible before/after regression-test tasks in an isolated temp git
sandbox, and runs multi-turn on-policy GRPO/DAPO rollouts (verified
WrongAcc == 0) via `multiturn_git_sandbox_rlvr`.

Key property: `build_verified_git_sandbox_task` writes the *buggy*
pre-commit state (files_before), attaches the post-commit regression test
(only when distinct from the implementation file), and strictly asserts
that verification FAILS on the buggy state and PASSES on the fixed state.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).parent))
try:
    import multiturn_git_sandbox_rlvr as gts
    HAVE_GTS = True
except Exception:  # pragma: no cover
    HAVE_GTS = False

SCHEMA = "axon.git_history_rlvr_miner/1"
DEFAULT_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/GIT_HISTORY_RLVR_MINER_RECEIPT.json")
DEFAULT_MODEL = "qwen4-35b-a3b-loopgate-council-dpo-v1"

FORBIDDEN_PATH_TOKENS = ("holdout-b", "holdout_b", "split-c", ".env", "secret", "credentials")
BUG_KEYWORDS = ("fix", "bug", "regression", "error", "guard", "timeout", "patch", "leak", "parity", "deadline", "salvage", "grace", "fallback", "wiring")
MAX_FILE_BYTES = 80_000
MAX_FILES = 5


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_rel(rel: str) -> bool:
    low = rel.lower()
    if any(tok in low for tok in FORBIDDEN_PATH_TOKENS):
        return False
    return "baseline.json" not in rel and not rel.startswith("..") and not Path(rel).is_absolute()


def _is_test_file(rel: str) -> bool:
    name = Path(rel).name
    return name.startswith("test_") or name.endswith("_test.py")


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, timeout=30)
    return r.stdout if r.returncode == 0 else ""


def _blob(repo: Path, ref: str, rel: str) -> str | None:
    r = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=str(repo), capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        return None
    text = r.stdout
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        return None
    return text


def _has_selftest(content: str) -> bool:
    return ("--self-test" in content) or ("import unittest" in content) or ("unittest.TestCase" in content) or ("assert " in content)


def _extract_postcommit_selftest_wrapper(module_rel: str, after_src: str) -> str | None:
    """Extract `def run_self_test` from a single-file commit and wrap it as a unittest script."""
    try:
        tree = ast.parse(after_src)
    except SyntaxError:
        return None
    func_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_self_test":
            func_node = node
            break
    if func_node is None or func_node.end_lineno is None:
        return None
    func_src = ast.get_source_segment(after_src, func_node)
    if func_src is None:
        lines = after_src.splitlines()
        start = func_node.lineno - 1
        end = func_node.end_lineno
        func_src = "\n".join(lines[start:end])
    tmp = f"{module_rel.replace('/', '_').replace('.', '_')}_mod"
    return (
        "import importlib.util, unittest, sys\n"
        f"spec = importlib.util.spec_from_file_location('{tmp}', {module_rel!r})\n"
        f"mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        f"exec(compile({func_src!r}, 'run_self_test', 'exec'), mod.__dict__)\n"
        "class TestRegression(unittest.TestCase):\n"
        "    def test_self_test_passes(self):\n"
        "        mod.run_self_test()\n"
        "if __name__ == '__main__': unittest.main()\n"
    )


def mine_bugfix_commits(repo: Path = DEFAULT_REPO, *, max_commits: int = 120, max_tasks: int = 6) -> list[dict[str, Any]]:
    """Mine recent non-merge bugfix commits touching 1..3 self-contained .py files."""
    log = _git(repo, "log", "--no-merges", "--pretty=format:%H\t%s", "-n", str(max_commits))
    tasks: list[dict[str, Any]] = []
    for line in log.splitlines():
        if len(tasks) >= max_tasks:
            break
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        sha, subject = parts[0].strip(), parts[1].strip()
        if not any(k in subject.lower() for k in BUG_KEYWORDS):
            continue
        files = [f for f in _git(repo, "show", "--name-only", "--pretty=format:", sha).splitlines() if f]
        if not files or len(files) > MAX_FILES:
            continue
        if any(not f.endswith(".py") or not _safe_rel(f) for f in files):
            continue
        before: dict[str, str] = {}
        after: dict[str, str] = {}
        for f in files:
            b = _blob(repo, f"{sha}~1", f)
            a = _blob(repo, sha, f)
            if a is None:
                continue
            if b is not None:
                before[f] = b
            after[f] = a
        if not before or not after:
            continue

        # Prefer an explicit test file if present; otherwise pick a file with --self-test / unittest.
        test_candidates = [f for f in sorted(after.keys()) if _is_test_file(f)]
        if test_candidates:
            test_rel = test_candidates[0]
        else:
            self_test_candidates = [f for f in sorted(before.keys()) if _has_selftest(after.get(f, ""))]
            if not self_test_candidates:
                continue
            test_rel = self_test_candidates[0]

        after_test = after.get(test_rel, "")
        if not _has_selftest(after_test):
            continue

        uses_unittest = ("import unittest" in after_test) or ("unittest.TestCase" in after_test)
        if uses_unittest:
            verify = [sys.executable, "-m", "unittest", test_rel]
        else:
            verify = [sys.executable, test_rel, "--self-test"]

        tasks.append({
            "task_id": f"git-hist-{sha[:10]}",
            "commit_sha": sha,
            "subject": subject,
            "files_before": before,
            "files_after": after,
            "test_file": test_rel,
            "verify_cmd": verify,
        })
    return tasks


def _run_verify(repo_dir: Path, verify: list[str], *, timeout_s: float = 12.0) -> bool:
    try:
        r = subprocess.run(verify, cwd=str(repo_dir), capture_output=True, text=True, timeout=timeout_s)
        return r.returncode == 0
    except Exception:
        return False


def build_verified_git_sandbox_task(
    repo: Path,
    cand: dict[str, Any],
    *,
    timeout_s: float = 6.0,
) -> dict[str, Any] | None:
    """Materialise buggy state + regression check; require FAIL-before and PASS-after."""
    _ = repo
    before = dict(cand["files_before"])
    after = dict(cand["files_after"])
    test_rel = str(cand["test_file"])
    verify = list(cand["verify_cmd"])

    with tempfile.TemporaryDirectory(prefix="axon_ghrlvr_") as td:
        repo_dir = Path(td)
        files = dict(before)
        # Only overlay the post-commit test file when it is a separate test file,
        # never overwriting a single-file implementation with its own fix.
        if test_rel in after and _is_test_file(test_rel) and any(f != test_rel for f in before):
            files[test_rel] = after[test_rel]
        elif test_rel not in files:
            return None

        for rel, content in files.items():
            p = repo_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "rlvr@axon.local"], cwd=str(repo_dir), capture_output=True)
        subprocess.run(["git", "config", "user.name", "Axon RLVR"], cwd=str(repo_dir), capture_output=True)

        # Strict polarity gate 1: buggy pre-commit state MUST FAIL verification.
        gate1_before_fail = not _run_verify(repo_dir, verify, timeout_s=timeout_s)

        # Apply post-commit fix files and assert strict polarity gate 2: fixed state MUST PASS.
        for rel, content in after.items():
            p = repo_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        gate2_after_pass = _run_verify(repo_dir, verify, timeout_s=timeout_s)

        # If both gates already pass (single-file commit with regression assertion
        # added inside the same file), try the postcommit selftest wrapper approach.
        if gate1_before_fail and gate2_after_pass:
            pass  # standard path: FAIL on before, PASS on after
        elif len(before) == 1 and test_rel in after and test_rel in before and before[test_rel] != after[test_rel]:
            # Single-file commit where test and impl are the same file:
            # try extracting run_self_test from the post-commit version
            wrapper = _extract_postcommit_selftest_wrapper(test_rel, after[test_rel])
            if wrapper is not None:
                # Rewrite: write before-state, then overlay test file with extracted wrapper
                # Re-check gate 1: FAIL on before-state + wrapper test
                for rel, content in before.items():
                    p = repo_dir / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content, encoding="utf-8")
                tfile = repo_dir / "test_regression.py"
                tfile.write_text(wrapper, encoding="utf-8")
                if not _run_verify(repo_dir, [sys.executable, "-m", "unittest", "test_regression.py"], timeout_s=timeout_s):
                    # FAIL on before -> check PASS on after
                    for rel, content in after.items():
                        p = repo_dir / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(content, encoding="utf-8")
                    if _run_verify(repo_dir, [sys.executable, "-m", "unittest", "test_regression.py"], timeout_s=timeout_s):
                        fallback_files = dict(before)
                        fallback_files["test_regression.py"] = wrapper
                        fallback_verify = [sys.executable, "-m", "unittest", "test_regression.py"]
                        hidden_test_code = (
                            "import subprocess\n"
                            f"cp = subprocess.run({fallback_verify!r}, capture_output=True, text=True, timeout=6)\n"
                            "assert cp.returncode == 0, (cp.stdout + '\\n' + cp.stderr)[-800:]\n"
                        )
                        return {
                            "task_id": cand["task_id"],
                            "domain": "real_repo_coding",
                            "prompt": (
                                f"Fix the bug in {test_rel} so `test_regression.py` passes cleanly. "
                                f"Commit context: {cand['subject'][:160]}"
                            ),
                            "files": fallback_files,
                            "visible_test_file": "test_regression.py",
                            "hidden_test_code": hidden_test_code,
                            "commit_sha": cand["commit_sha"],
                            "verify_cmd": fallback_verify,
                        }
            # fall through: return None if no valid wrapper
            return None
        else:
            # Standard path: require both polarity gates
            if not (gate1_before_fail and gate2_after_pass):
                return None

    # Ensure multiturn_git_sandbox_rlvr (`python3 -m unittest <visible_test_file>`)
    # executes the exact repo verification command even for `--self-test` scripts.
    uses_unittest = len(verify) >= 3 and verify[1:3] == ["-m", "unittest"]
    if uses_unittest:
        visible_test_file = test_rel
    else:
        visible_test_file = "test_regression.py"
        wrapper_code = (
            "import subprocess\n"
            "import sys\n"
            "import unittest\n\n"
            "class TestGitRegression(unittest.TestCase):\n"
            "    def test_verify_command_passes(self):\n"
            f"        cp = subprocess.run({verify!r}, capture_output=True, text=True, timeout=6)\n"
            "        self.assertEqual(cp.returncode, 0, (cp.stdout + '\\n' + cp.stderr)[-800:])\n"
        )
        files[visible_test_file] = wrapper_code

    hidden_test_code = (
        "import subprocess\n"
        f"cp = subprocess.run({verify!r}, capture_output=True, text=True, timeout=6)\n"
        "assert cp.returncode == 0, (cp.stdout + '\\n' + cp.stderr)[-800:]\n"
    )
    target_files = [f for f in sorted(before.keys()) if f != visible_test_file]
    target_hint = ", ".join(target_files) if target_files else test_rel
    return {
        "task_id": cand["task_id"],
        "domain": "real_repo_coding",
        "prompt": (
            f"Fix the bug in {target_hint} so `{visible_test_file}` passes cleanly. "
            f"Commit context: {cand['subject'][:160]}"
        ),
        "files": files,
        "visible_test_file": visible_test_file,
        "hidden_test_code": hidden_test_code,
        "commit_sha": cand["commit_sha"],
        "verify_cmd": verify,
    }


def run_git_history_rlvr_cycle(
    repo: Path = DEFAULT_REPO,
    *,
    max_tasks: int = 3,
    max_commits: int = 120,
    group_size: int = 3,
    max_turns: int = 4,
    model: str = DEFAULT_MODEL,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    receipt_out: Path = DEFAULT_RECEIPT,
    chat_fn: Callable | None = None,
) -> dict[str, Any]:
    cands = mine_bugfix_commits(repo, max_commits=max(max_commits, max_tasks * 25), max_tasks=max_tasks * 5)
    skip_reasons: dict[str, int] = {"sandbox_unverified": 0, "uninformative_group": 0}
    verified = 0
    pairs_emitted = 0
    wrong_acc = 0
    rollouts_total = 0
    verified_task_ids: list[str] = []
    for cand in cands:
        if verified >= max_tasks:
            break
        task = build_verified_git_sandbox_task(repo, cand)
        if task is None:
            skip_reasons["sandbox_unverified"] += 1
            continue
        verified += 1
        verified_task_ids.append(str(task["task_id"]))
        if not HAVE_GTS:
            break
        rollouts = []
        for ri in range(max(1, group_size)):
            ro = gts.run_multiturn_sandbox_rollout(
                task,
                rollout_idx=ri,
                max_turns=max_turns,
                model=model,
                chat_fn=chat_fn,
            )
            rollouts.append(ro)
            rollouts_total += 1
            if ro.get("wrong_accepted"):
                wrong_acc += 1
        grp = gts.compute_grpo_dapo_pairs(task, rollouts)
        if not grp.get("informative"):
            skip_reasons["uninformative_group"] += 1
            continue
        for pair in grp.get("pairs", []):
            if pair.get("wrong_acc", -1) != 0:
                continue
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
            pairs_emitted += 1

    receipt = {
        "schema": f"{SCHEMA}.receipt",
        "ok": wrong_acc == 0,
        "mined": len(cands),
        "verified_tasks": verified,
        "verified_task_ids": verified_task_ids,
        "rollouts": rollouts_total,
        "pairs_emitted": pairs_emitted,
        "wrong_acc": wrong_acc,
        "skip_reasons": skip_reasons,
        "ts_utc": _utc_now(),
    }
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_out.with_suffix(receipt_out.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(receipt_out)
    return receipt


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="axon_ghselftest_") as td:
        repo = Path(td) / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.email", "a@b.c"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
        mod = repo / "buggy.py"
        # Commit 1: buggy (self-test fails)
        mod.write_text(
            "def add(a, b):\n    return a - b  # BUG\n\n"
            "def run_self_test():\n    assert add(2, 3) == 5, 'fail'\n\n"
            "if __name__ == '__main__':\n"
            "    run_self_test()\n"
            "    print('self-test ok')\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-q", "-m", "feat: add module"], cwd=str(repo), check=True, capture_output=True)
        # Commit 2: fix (self-test passes + new assertion inside run_self_test)
        mod.write_text(
            "def add(a, b):\n    return a + b\n\n"
            "def run_self_test():\n    assert add(2, 3) == 5, 'fail'\n    assert add(4, 5) == 9, 'fail2'\n\n"
            "if __name__ == '__main__':\n"
            "    run_self_test()\n"
            "    print('self-test ok')\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-q", "-m", "fix: correct add regression and add new assertion"], cwd=str(repo), check=True, capture_output=True)

        cands = mine_bugfix_commits(repo, max_commits=5, max_tasks=4)
        assert len(cands) == 1, f"expected 1 mined commit, got {len(cands)}"
        task = build_verified_git_sandbox_task(repo, cands[0])
        assert task is not None, "reproducible sandbox task not verified"
        assert task["domain"] == "real_repo_coding"
        assert task["visible_test_file"] == "test_regression.py"

        # Polarity guard check: a commit whose before-state ALREADY passes must be rejected.
        already_passing = dict(cands[0])
        already_passing["files_before"] = dict(cands[0]["files_after"])
        assert build_verified_git_sandbox_task(repo, already_passing) is None, "already-passing commit must be rejected"

        # Fallback path: Commit 1 passes its own (weak) run_self_test despite the bug;
        # Commit 2 fixes it and adds a new assertion inside run_self_test.
        before2 = {"buggy2.py": "def add(a, b):\n    return a - b\n\ndef run_self_test():\n    assert add(0, 0) == 0\n\nif __name__ == '__main__':\n    run_self_test()\n"}
        after2 = {"buggy2.py": "def add(a, b):\n    return a + b\n\ndef run_self_test():\n    assert add(0, 0) == 0\n    assert add(2, 3) == 5\n\nif __name__ == '__main__':\n    run_self_test()\n"}
        cand2 = {"task_id": "t-fallback", "commit_sha": "deadbeef", "subject": "fix add", "test_file": "buggy2.py", "verify_cmd": [sys.executable, "buggy2.py"], "files_before": before2, "files_after": after2}
        task2 = build_verified_git_sandbox_task(repo, cand2)
        assert task2 is not None, "post-commit self-test fallback must verify (FAIL before, PASS after)"
        assert task2["visible_test_file"] == "test_regression.py"
        assert task2["verify_cmd"] == [sys.executable, "-m", "unittest", "test_regression.py"]
        assert "test_regression.py" in task2["files"]
        assert build_verified_git_sandbox_task(repo, {**cand2, "files_before": dict(after2)}) is None, "fallback must reject already-passing before-state"

        def _mock_chat(_messages: list[dict[str, str]], rollout_idx: int, turn: int) -> str:
            if rollout_idx == 0:
                if turn == 1:
                    return '<tool_call>{"name":"edit_file","arguments":{"path":"buggy.py","old":"return a - b  # BUG","new":"return a + b"}}</tool_call>'
                return '<tool_call>{"name":"run_tests","arguments":{"test_file":"test_regression.py"}}</tool_call>'
            # Rollout 1 stalls reading without fixing -> guarantees informative GRPO/DAPO contrast
            return '<tool_call>{"name":"read_file","arguments":{"path":"buggy.py"}}</tool_call>'

        out_jsonl = Path(td) / "pairs.jsonl"
        rec = run_git_history_rlvr_cycle(
            repo,
            max_tasks=2,
            max_commits=5,
            group_size=2,
            max_turns=2,
            out_jsonl=out_jsonl,
            receipt_out=Path(td) / "rec.json",
            chat_fn=_mock_chat,
        )
        assert rec["ok"] is True, rec
        assert rec["mined"] >= 1 and rec["verified_tasks"] == 1, rec
        assert rec["wrong_acc"] == 0, rec
        assert rec["pairs_emitted"] == 1, rec
        assert "skip_reasons" in rec and rec["skip_reasons"]["sandbox_unverified"] == 0, rec
        lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1 and lines[0]["wrong_acc"] == 0, lines
        return {
            "mined": len(cands),
            "verified": rec["verified_tasks"],
            "pairs_emitted": rec["pairs_emitted"],
            "wrong_acc": rec["wrong_acc"],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Real Git-History Multi-Turn On-Policy RLVR Miner")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live-cycle", action="store_true")
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--out", default=str(DEFAULT_OUT_JSONL))
    ap.add_argument("--receipt", default=str(DEFAULT_RECEIPT))
    ap.add_argument("--max-tasks", type=int, default=3)
    ap.add_argument("--max-commits", type=int, default=120)
    ap.add_argument("--group-size", type=int, default=3)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps({"schema": f"{SCHEMA}.selftest", "ok": True, **res}, ensure_ascii=False))
        return 0
    if args.run_live_cycle:
        rec = run_git_history_rlvr_cycle(
            Path(args.repo),
            max_tasks=args.max_tasks,
            max_commits=args.max_commits,
            group_size=args.group_size,
            out_jsonl=Path(args.out),
            receipt_out=Path(args.receipt),
        )
        print(json.dumps(rec, ensure_ascii=False))
        return 0 if rec.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
