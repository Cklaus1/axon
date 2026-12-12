#!/usr/bin/env python3
"""Parallel Best-of-N Verifier-Guided Search & Domain-LoRA Router for MiCode/Fusen RSI.

Closes Lever #1 for MiCode/Fusen to exceed single-shot frontier models on verifiable engineering tasks:
  1. Domain-LoRA Router (`select_domain_lora`): picks the right 47ms hot-swappable specialist LoRA
     (`axon-triton-lora`, `axon-rust-compiler-lora`, `axon-reviewer-lora`, `axon-repo-lora`) with
     automatic fallback to installed adapters.
  2. Parallel Isolated Worktrees (`run_best_of_n`): spawns `N` isolated temporary `git worktree`
     sandboxes concurrently via `ThreadPoolExecutor(max_workers=N)`, executes diverse local MiCode
     candidates in parallel, and runs deterministic static diff pre-checks + real compiler/unit-test
     oracles (`WrongAcc == 0`) on every candidate.
  3. Verifier-Guided Winner Selection: selects the passing candidate with `tests_ok == True` and
     `static_ok == True` that minimizes `(test_wall_s, diff_bytes)`, applies its patch cleanly to
     `repo_dir`, and cleans up all temporary worktrees in `finally:`.
  4. Closed-Loop GRPO RLVR Harvesting: whenever `Best-of-N` produces both passing and failing
     candidates, automatically feeds the group into `cere_grpo_rlvr.py` (`GRPO` group-relative
     advantages) so every parallel search directly improves local model weights!

STRICT SAFETY: GPU 0 / local CPU only. Never touches GPU 1 (`cere-t4.service` / `:18307`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cere_grpo_rlvr as grpo  # noqa: E402
import dual_code_reviewer as dcr  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_SERVED_LORAS_ROOT = Path("/var/lib/axon-forge/repo_lora_served")
DEFAULT_BON_HISTORY_PATH = Path("/var/lib/axon-forge/telemetry/best_of_n_history.jsonl")
DEFAULT_MICODE_BIN = "/usr/local/bin/micode"

DOMAIN_DIVERSITY_HINTS: tuple[str, ...] = (
    "Approach 1 (Minimal Surgical Edit): make the smallest clean change that satisfies all tests.",
    "Approach 2 (Defensive & Hermetic): prioritize edge-case guards, type safety, and hermetic tests.",
    "Approach 3 (Performance-First): minimize allocations, redundant I/O, and loop overhead while preserving WrongAcc==0.",
    "Approach 4 (Modular Decomposition): isolate clean helper functions with focused unit assertions.",
)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def select_domain_lora(
    task: str,
    target_files: list[Path],
    *,
    adapters_root: Path = DEFAULT_SERVED_LORAS_ROOT,
) -> dict[str, Any]:
    """Select optimal 47ms hot-swappable specialist LoRA with graceful fallback to installed adapters."""
    low = (task + " " + " ".join(str(p) for p in target_files)).lower()
    if any(k in low for k in ("triton", "cuda", "kernel", "rmsnorm", "swiglu", "nvfp4", "flexattention")):
        preferred = "axon-triton-lora"
    elif any(str(p).endswith(".rs") for p in target_files) or "crates/axon" in low or "rustc" in low:
        preferred = "axon-rust-compiler-lora"
    elif "review" in low or "verdict" in low:
        preferred = "axon-reviewer-lora"
    else:
        preferred = "axon-repo-lora"

    candidates = [preferred, "axon-repo-lora"]
    for name in candidates:
        ad = adapters_root / name
        if (ad / "adapter_model.safetensors").is_file() and (ad / "adapter_config.json").is_file():
            return {"preferred": preferred, "selected": name, "available": True, "adapter_dir": str(ad)}
    return {"preferred": preferred, "selected": "base", "available": False, "adapter_dir": None}


def _score_candidate(cand: dict[str, Any]) -> tuple[int, int, float, int]:
    """Higher tuple wins: (tests_ok, static_ok, -test_wall_s, -diff_bytes)."""
    return (
        1 if cand.get("tests_ok") else 0,
        1 if cand.get("static_ok") else 0,
        -float(cand.get("test_wall_s") or 9999.0),
        -int(cand.get("diff_bytes") or 999999),
    )


def _retarget_prompt_to_worktree(prompt: str, repo_dir: Path, wt_dir: Path) -> str:
    """Rewrite absolute parent repo paths in anchored prompts so each worktree edits ONLY its own files."""
    wt_s = str(wt_dir.resolve())
    candidates: list[str] = []
    for p in (repo_dir.resolve(), repo_dir):
        s = str(p).rstrip("/")
        if s and s not in candidates:
            candidates.append(s)
    candidates.sort(key=len, reverse=True)
    out = prompt
    for prefix in candidates:
        out = re.sub(
            re.escape(prefix) + r"(?=(?:/|\s|$|['\"`,;:\)\]]))",
            lambda _m, rep=wt_s: rep,
            out,
        )
    return out


def _run_one_candidate(
    idx: int,
    *,
    wt_dir: Path,
    base_prompt: str,
    test_cmds: list[str],
    micode_bin: str,
    micode_model: str,
    exec_fn: Callable[[str, Path, int], tuple[int, str]] | None,
    target_rel_paths: list[str] | None = None,
) -> dict[str, Any]:
    hint = DOMAIN_DIVERSITY_HINTS[idx % len(DOMAIN_DIVERSITY_HINTS)]
    prompt = f"{base_prompt}\n\n[CANDIDATE {idx + 1} STRATEGY]\nWorking directory: {wt_dir} (edit ONLY files under {wt_dir}).\n{hint}"
    t0 = time.perf_counter()
    if exec_fn is not None:
        try:
            rc, out = exec_fn(prompt, wt_dir, idx)
        except Exception as exc:
            rc, out = 1, f"exec_fn error: {exc}"
    else:
        env = dict(os.environ)
        if Path("/root/.cargo/bin").is_dir() and "/root/.cargo/bin" not in env.get("PATH", ""):
            env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
        env.setdefault("MICODE_PROVIDER", "openai")
        env.setdefault("MICODE_PROVIDER_BASE_URL", "http://127.0.0.1:18496")
        env.setdefault("MICODE_PROVIDER_MODEL", micode_model)
        env.setdefault("MICODE_SESSION_LOG", "0")
        env.setdefault("MICODE_SKILLS_BUILTINS", "off")
        env.setdefault("MICODE_CAPTURE_TRUST_CASES", "off")
        try:
            proc = subprocess.run(
                [micode_bin, "--no-skills", "--no-mcp", "--model", micode_model, "exec", "--mode", "auto", "--format", "jsonl", prompt],
                cwd=str(wt_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=480,
                check=False,
            )
            rc, out = proc.returncode, ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-2000:]
        except subprocess.TimeoutExpired:
            rc, out = 124, "micode candidate timed out after 480s"
    exec_s = round(time.perf_counter() - t0, 2)

    # Intent-to-add new target files so `git diff HEAD` captures newly created files inside worktree
    if target_rel_paths:
        existing_rels = [r for r in target_rel_paths if (wt_dir / r).is_file()]
        if existing_rels:
            subprocess.run(["git", "-C", str(wt_dir), "add", "-N", "--", *existing_rels], capture_output=True, check=False)

    # Extract git diff against HEAD inside this isolated worktree
    dproc = subprocess.run(["git", "-C", str(wt_dir), "diff", "HEAD"], capture_output=True, text=True, check=False)
    diff_text = dproc.stdout or ""
    static_rep = dcr.run_static_diff_checks(diff_text)

    # Run real compiler/unit-test oracle inside this isolated worktree
    t_test = time.perf_counter()
    tests_ok = bool(diff_text.strip()) and rc == 0
    test_results: list[dict[str, Any]] = []
    if diff_text.strip() and rc == 0:
        test_env = dict(os.environ)
        if Path("/root/.cargo/bin").is_dir() and "/root/.cargo/bin" not in test_env.get("PATH", ""):
            test_env["PATH"] = f"/root/.cargo/bin:{test_env.get('PATH', '')}"
        for cmd in test_cmds:
            try:
                tp = subprocess.run(cmd, shell=True, cwd=str(wt_dir), env=test_env, capture_output=True, text=True, timeout=240, check=False)
                ok = tp.returncode == 0
                tests_ok = tests_ok and ok
                test_results.append({
                    "cmd": cmd,
                    "returncode": tp.returncode,
                    "ok": ok,
                    "tail": ((tp.stdout or "") + "\n" + (tp.stderr or "")).strip()[-400:],
                })
            except subprocess.TimeoutExpired:
                tests_ok = False
                test_results.append({
                    "cmd": cmd,
                    "returncode": 124,
                    "ok": False,
                    "tail": "test command timed out after 240s",
                })
    test_wall_s = round(time.perf_counter() - t_test, 3)

    return {
        "candidate_idx": idx,
        "rc": rc,
        "exec_s": exec_s,
        "test_wall_s": test_wall_s,
        "tests_ok": tests_ok,
        "static_ok": bool(static_rep["ok"]),
        "static_findings": static_rep["findings"],
        "diff_bytes": len(diff_text.encode("utf-8")),
        "diff_text": diff_text,
        "test_results": test_results,
        "output_tail": out[-400:],
        "reward": 1.0 if (tests_ok and static_rep["ok"]) else 0.0,
    }


def run_best_of_n(
    *,
    repo_dir: Path,
    task: str,
    anchored_prompt: str,
    target_files: list[Path],
    test_cmds: list[str],
    n: int = 4,
    micode_bin: str = DEFAULT_MICODE_BIN,
    micode_model: str = "cereworld",
    exec_fn: Callable[[str, Path, int], tuple[int, str]] | None = None,
    apply_winner: bool = True,
    harvest_grpo: bool = True,
    history_path: Path | None = DEFAULT_BON_HISTORY_PATH,
    grpo_out_jsonl: Path = grpo.DEFAULT_OUT_JSONL,
    grpo_ledger_jsonl: Path = grpo.DEFAULT_LEDGER_JSONL,
) -> dict[str, Any]:
    """Run N parallel verified candidates in isolated git worktrees, apply best WrongAcc==0 winner & harvest GRPO."""
    n = max(1, min(8, int(n)))
    t0 = time.perf_counter()
    lora_sel = select_domain_lora(task, target_files)

    tmp_root = Path(tempfile.mkdtemp(prefix="axon-bon-"))
    worktrees: list[Path] = []
    candidates: list[dict[str, Any]] = []
    try:
        for idx in range(n):
            wt = tmp_root / f"cand_{idx}"
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "add", "--detach", str(wt), "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git worktree add failed: {proc.stderr.strip()}")
            worktrees.append(wt)

        repo_resolved = repo_dir.resolve()
        target_rel_paths: list[str] = []
        for tf in target_files:
            try:
                target_rel_paths.append(str(Path(tf).resolve().relative_to(repo_resolved)))
            except ValueError:
                if not Path(tf).is_absolute():
                    target_rel_paths.append(str(tf))

        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futs = [
                pool.submit(
                    _run_one_candidate,
                    idx,
                    wt_dir=worktrees[idx],
                    base_prompt=_retarget_prompt_to_worktree(anchored_prompt, repo_dir, worktrees[idx]),
                    test_cmds=test_cmds,
                    micode_bin=micode_bin,
                    micode_model=micode_model,
                    exec_fn=exec_fn,
                    target_rel_paths=target_rel_paths,
                )
                for idx in range(n)
            ]
            for idx_f, fut in enumerate(futs):
                try:
                    candidates.append(fut.result())
                except Exception as exc:
                    candidates.append({
                        "candidate_idx": idx_f,
                        "rc": 1,
                        "exec_s": 0.0,
                        "test_wall_s": 0.0,
                        "tests_ok": False,
                        "static_ok": False,
                        "static_findings": [],
                        "diff_bytes": 0,
                        "diff_text": "",
                        "test_results": [],
                        "output_tail": f"candidate exception: {exc}"[:400],
                        "reward": 0.0,
                    })
    finally:
        for wt in worktrees:
            subprocess.run(["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(wt)], capture_output=True, check=False)
        shutil.rmtree(tmp_root, ignore_errors=True)

    candidates.sort(key=_score_candidate, reverse=True)
    passing = [c for c in candidates if c["tests_ok"] and c["static_ok"]]
    winner = passing[0] if passing else None

    applied = False
    if winner is not None and apply_winner and winner["diff_text"].strip():
        ap_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "apply", "--whitespace=nowarn", "-"],
            input=winner["diff_text"],
            capture_output=True,
            text=True,
            check=False,
        )
        applied = ap_proc.returncode == 0

    grpo_summary: dict[str, Any] | None = None
    if harvest_grpo and len(candidates) >= 2:
        grpo_summary = grpo.run_grpo_batch(
            [{"task_id": f"bon-{int(time.time())}", "prompt": anchored_prompt[:2000]}],
            rollout_fn=lambda _t, _g: [{"text": c["diff_text"][:4000] or c["output_tail"], "logp": -0.5} for c in candidates],
            verifier_fn=lambda _t, txt: next((c["reward"] for c in candidates if (c["diff_text"][:4000] or c["output_tail"]) == txt), 0.0),
            group_size=len(candidates),
            out_jsonl=grpo_out_jsonl,
            ledger_jsonl=grpo_ledger_jsonl,
        )

    compact_cands = [
        {k: c[k] for k in ("candidate_idx", "rc", "exec_s", "test_wall_s", "tests_ok", "static_ok", "diff_bytes", "reward")}
        for c in candidates
    ]
    report = {
        "schema": "axon.best_of_n.report/1",
        "ts_et": _now_et(),
        "n": n,
        "passing_count": len(passing),
        "pass_at_n": bool(passing),
        "winner_idx": winner["candidate_idx"] if winner is not None else None,
        "winner_applied": applied,
        "domain_lora": lora_sel,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "candidates": compact_cands,
        "winner_test_results": winner["test_results"] if winner is not None else [],
        "grpo_harvest": grpo_summary,
    }
    if history_path is not None:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(report, sort_keys=True) + "\n")
    return report


class _SelfTest(unittest.TestCase):
    def test_best_of_n_parallel_worktrees_selects_passing_winner_and_harvests_grpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "bon@axon.local"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "AxonBoN"], check=True)
            target = repo / "calc.py"
            target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (repo / "test_calc.py").write_text("import calc\nassert calc.add(2, 3) == 5\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init buggy calc"], check=True)

            # Candidate 0 writes wrong fix, Candidate 1 writes correct fix, Candidate 2 writes correct fix + extra bloat
            def fake_exec(_prompt: str, wt: Path, idx: int) -> tuple[int, str]:
                p = wt / "calc.py"
                if idx == 0:
                    p.write_text("def add(a, b):\n    return a * b\n", encoding="utf-8")
                elif idx == 1:
                    p.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
                else:
                    p.write_text("# extra verbose comment padding\ndef add(a, b):\n    return a + b\n", encoding="utf-8")
                return 0, f"cand-{idx}-done"

            res = run_best_of_n(
                repo_dir=repo,
                task="Fix calc.py add() to return a + b",
                anchored_prompt="Fix calc.py",
                target_files=[target],
                test_cmds=["python3 test_calc.py"],
                n=3,
                exec_fn=fake_exec,
                apply_winner=True,
                harvest_grpo=True,
                history_path=root / "bon_history.jsonl",
                grpo_out_jsonl=root / "grpo.jsonl",
                grpo_ledger_jsonl=root / "grpo_ledger.jsonl",
            )
            self.assertTrue(res["pass_at_n"])
            self.assertEqual(res["passing_count"], 2)
            self.assertTrue(res["winner_applied"])
            # Applied patch makes real repo pass test_calc.py!
            chk = subprocess.run(["python3", "test_calc.py"], cwd=str(repo), check=False)
            self.assertEqual(chk.returncode, 0)
            # GRPO harvested the mixed-reward group (2 pass + 1 fail -> 1 exported pair!)
            self.assertEqual(res["grpo_harvest"]["exported_pairs"], 1)

            # Domain LoRA router picks specialist labels cleanly
            sel = select_domain_lora("Optimize Triton RMSNorm kernel", [Path("agent_lora_model.py")], adapters_root=root / "none")
            self.assertEqual(sel["preferred"], "axon-triton-lora")

            # Absolute parent repo paths in anchored_prompt are rewritten to isolated worktree path
            seen_prompts: list[str] = []
            def capture_prompt(p: str, wt: Path, _idx: int) -> tuple[int, str]:
                seen_prompts.append(p)
                self.assertIn(str(wt.resolve() / "calc.py"), p)
                self.assertNotIn(str(repo.resolve() / "calc.py"), p)
                return 0, "ok"

            run_best_of_n(
                repo_dir=repo,
                task="Verify prompt retargeting",
                anchored_prompt=f"Edit {target.resolve()} cleanly",
                target_files=[target],
                test_cmds=["python3 test_calc.py"],
                n=1,
                exec_fn=capture_prompt,
                apply_winner=False,
                harvest_grpo=False,
                history_path=None,
            )
            self.assertEqual(len(seen_prompts), 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    print(json.dumps({"status": "ready", "domain_lora_default": select_domain_lora("repo", [])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
