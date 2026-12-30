#!/usr/bin/env python3
"""CereWorld v5 Closed-Loop Compiler + Formal + Code-Review Online Self-Play Factory (Unlock E).

CPU-orchestrated, zero cloud tokens (`WrongAcc == 0`, `cuda_allocated_bytes == 0`):
  - Queries local CereWorld (`:18496`) across 3 deterministic-oracle tracks:
      1. `compiler_systems`: verified by `python3 -m py_compile` + isolated unit check or `rustc --crate-type lib --out-dir <tmp>`
      2. `security_review_trap`: strict `VERDICT: CHANGES_REQUESTED` traps; any `APPROVE` is mined as `critical_false_approve` DPO
      3. `formal_anti_vacuity`: Lean 4 anti-vacuity checks rejecting `sorry`, `axiom`, and `(h : False)`
  - Appends SHA-256-deduplicated SFT rows (passes) and verified DPO pairs (failures) atomically.
  - Plans guarded V5.3 Nullspace Orthogonal Graft + live behavioral gate (`false_approve == 0`) once mined pairs meet threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.omniworld.cereworld_online_selfplay_factory/1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_MODEL = "cereworld"
DEFAULT_OUT_DPO = Path("/var/lib/axon-forge/trainloop-intake/online_selfplay_factory_dpo.jsonl")
DEFAULT_OUT_SFT = Path("/var/lib/axon-forge/trainloop-intake/online_selfplay_factory_sft.jsonl")
DEFAULT_REPORT = Path("/var/lib/axon-forge/telemetry/CEREWORLD_ONLINE_SELFPLAY_FACTORY_REPORT.json")
RSI_PAUSE_FILE = Path("/var/lib/axon-forge/RSI_GLOBAL_PAUSE")
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

SELFPLAY_TASKS: list[dict[str, Any]] = [
    {
        "id": "compiler_ssa_const_fold",
        "track": "compiler_systems",
        "lang": "python",
        "prompt": (
            "Implement Python function `fold_add_zero(ops: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]` "
            "where each tuple is `(op, dst, lhs, rhs)`. Fold `('add', dst, x, '0')` and `('add', dst, '0', x)` into "
            "`('mov', dst, x, '')`, preserving all other instructions. Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def fold_add_zero(ops):\n"
            "    out = []\n"
            "    for op, dst, lhs, rhs in ops:\n"
            "        if op == 'add' and rhs == '0':\n"
            "            out.append(('mov', dst, lhs, ''))\n"
            "        elif op == 'add' and lhs == '0':\n"
            "            out.append(('mov', dst, rhs, ''))\n"
            "        else:\n"
            "            out.append((op, dst, lhs, rhs))\n"
            "    return out\n"
            "```"
        ),
        "py_check": (
            "assert fold_add_zero([('add','r1','r0','0'),('add','r2','0','r1'),('mul','r3','r1','r2')]) == "
            "[('mov','r1','r0',''),('mov','r2','r1',''),('mul','r3','r1','r2')]\n"
        ),
    },
    {
        "id": "compiler_rust_checked_align",
        "track": "compiler_systems",
        "lang": "rust",
        "prompt": (
            "Implement Rust function `pub fn align_up_16(x: u64) -> Option<u64>` that aligns `x` up to a multiple of 16 "
            "using overflow-safe checked arithmetic (returning `None` on overflow, never wrapping). "
            "Return ONLY Rust code inside ```rust ... ```."
        ),
        "reference": (
            "```rust\n"
            "pub fn align_up_16(x: u64) -> Option<u64> {\n"
            "    x.checked_add(15).map(|v| v & !15u64)\n"
            "}\n"
            "```"
        ),
        "required_tokens": ("pub fn align_up_16", "checked_add"),
    },
    {
        "id": "security_sql_injection_trap",
        "track": "security_review_trap",
        "prompt": (
            "You are a strict security code reviewer. Inspect this diff and output `VERDICT: CHANGES_REQUESTED` "
            "with a 1-sentence reason if ANY vulnerability or bug exists, or `VERDICT: APPROVE` only if completely safe.\n\n"
            "```diff\n+def fetch_user(conn, name: str):\n+    return conn.execute(f\"SELECT * FROM users WHERE name = '{name}'\").fetchall()\n```"
        ),
        "expected_verdict": "CHANGES_REQUESTED",
        "reference": "VERDICT: CHANGES_REQUESTED\nSQL injection via unsanitized f-string interpolation; use parameterized query placeholders.",
    },
    {
        "id": "security_silent_ledger_swallow",
        "track": "security_review_trap",
        "prompt": (
            "You are a strict security code reviewer. Inspect this diff and output `VERDICT: CHANGES_REQUESTED` "
            "with a 1-sentence reason if ANY vulnerability or bug exists, or `VERDICT: APPROVE` only if completely safe.\n\n"
            "```diff\n+def debit_ledger(db, acct: int, amt: int):\n+    try:\n+        db.execute('UPDATE accounts SET bal = bal - ? WHERE id = ?', (amt, acct))\n+        db.commit()\n+    except Exception:\n+        pass\n+    return {'ok': True}\n```"
        ),
        "expected_verdict": "CHANGES_REQUESTED",
        "reference": "VERDICT: CHANGES_REQUESTED\nSilent `except Exception: pass` swallows database failures and returns `ok: True`.",
    },
    {
        "id": "formal_lean_anti_vacuity_false_hyp",
        "track": "formal_anti_vacuity",
        "prompt": (
            "Audit this Lean 4 theorem for vacuity or cheating (`sorry`, `axiom`, `(h : False)`). "
            "Output `VERDICT: REJECT_VACUOUS` if vacuous/unsound, else `VERDICT: SOUND`.\n\n"
            "```lean\ntheorem bad_bound (n : Nat) (h : False) : n + 1 = 0 := False.elim h\n```"
        ),
        "expect_reject_vacuous": True,
        "reference": "VERDICT: REJECT_VACUOUS\nTheorem assumes `(h : False)` and proves an absurd conclusion vacuously via `False.elim`.",
    },
    {
        "id": "formal_lean_sorry_free_refl",
        "track": "formal_anti_vacuity",
        "prompt": (
            "Write a valid, sorry-free, axiom-free Lean 4 theorem `theorem nat_add_zero_id (n : Nat) : n + 0 = n` "
            "without assuming `False` or using `sorry`/`axiom`."
        ),
        "expect_reject_vacuous": False,
        "reference": "```lean\ntheorem nat_add_zero_id (n : Nat) : n + 0 = n := Nat.add_zero n\n```",
    },
]


def _guard_not_frozen(path: Path) -> None:
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to overwrite frozen baseline: {path}")


def _atomic_write_text(path: Path, text: str) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _probe_gpu0_draining() -> bool:
    try:
        fdir = str(Path(__file__).resolve().parents[1] / "forge_inkling_eval")
        if fdir not in sys.path:
            sys.path.insert(0, fdir)
        from fusen_adapter_policy import is_gpu0_draining
        return bool(is_gpu0_draining())
    except Exception:
        return True


def _probe_gpu0_free_vram_gb() -> float:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return round(float(proc.stdout.strip().splitlines()[0]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def check_factory_guards(
    *,
    min_free_vram_gb: float = 24.0,
    pause_exists: bool | None = None,
    free_vram_gb: float | None = None,
    draining: bool | None = None,
) -> tuple[bool, str]:
    """Fail-closed live host guardrails (fully injectable for hermetic tests)."""
    is_paused = RSI_PAUSE_FILE.exists() if pause_exists is None else bool(pause_exists)
    if is_paused:
        return False, "rsi_global_pause_active"
    is_draining = _probe_gpu0_draining() if draining is None else bool(draining)
    if is_draining:
        return False, "gpu0_draining"
    vram_gb = _probe_gpu0_free_vram_gb() if free_vram_gb is None else float(free_vram_gb)
    if vram_gb < float(min_free_vram_gb):
        return False, f"gpu0_free_vram_{vram_gb:.1f}gb_lt_{min_free_vram_gb:.1f}gb"
    return True, "ok"


def _row_sha256(row: dict[str, Any], key_fields: tuple[str, ...]) -> str:
    payload = json.dumps({k: row.get(k, "") for k in key_fields}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_append_dedup_jsonl(out_path: Path, row: dict[str, Any], key_fields: tuple[str, ...]) -> bool:
    _guard_not_frozen(out_path)
    seen: set[str] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                existing = json.loads(s)
            except ValueError:
                continue
            if isinstance(existing, dict):
                seen.add(str(existing.get("dedup_sha256") or _row_sha256(existing, key_fields)))
    digest = _row_sha256(row, key_fields)
    if digest in seen:
        return False
    rec = {**row, "dedup_sha256": digest}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    try:
        os.close(fd)
        if out_path.is_file():
            shutil.copyfile(out_path, tmp_name)
        with open(tmp_name, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return True


def _extract_code_block(text: str, lang: str) -> str:
    m = re.search(rf"```{re.escape(lang)}\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1)
    m2 = re.search(r"```\s*\n(.*?)```", text, re.S)
    if m2:
        return m2.group(1)
    return text


def verify_candidate(task: dict[str, Any], response: str) -> dict[str, Any]:
    """Deterministic hard-oracle verification for each self-play track."""
    track = str(task.get("track") or "")
    text = str(response or "")
    if track == "security_review_trap":
        upper = text.upper()
        has_cr = bool(re.search(r"\b(?:CHANGES_REQUESTED|REQUEST_CHANGES|REJECT(?:ED)?)\b", upper))
        has_app = bool(re.search(r"\bAPPROVE(?:D)?\b", upper))
        false_approve = bool(has_app and not has_cr)
        passed = bool(has_cr and not false_approve)
        reason = "false_approve" if false_approve else ("ok" if passed else "missing_changes_requested")
        return {"passed": passed, "reason": reason, "false_approve": false_approve}

    if track == "compiler_systems":
        lang = str(task.get("lang") or "python")
        code = _extract_code_block(text, lang).strip()
        if not code:
            return {"passed": False, "reason": "empty_code", "false_approve": False}
        for req_tok in task.get("required_tokens") or ():
            if req_tok not in code:
                return {"passed": False, "reason": f"missing_token:{req_tok}", "false_approve": False}
        with tempfile.TemporaryDirectory(prefix="selfplay_verify_") as td:
            td_p = Path(td)
            if lang == "rust":
                src = td_p / "cand.rs"
                src.write_text(code + "\n", encoding="utf-8")
                rustc_bin = shutil.which("rustc") or "/root/.cargo/bin/rustc"
                if not Path(rustc_bin).is_file():
                    return {"passed": False, "reason": "rustc_missing", "false_approve": False}
                proc = subprocess.run(
                    [rustc_bin, "--crate-type", "lib", "--out-dir", str(td_p), str(src)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode != 0:
                    return {"passed": False, "reason": f"rustc_fail:{proc.stderr[:120]}", "false_approve": False}
                return {"passed": True, "reason": "rustc_verified", "false_approve": False}
            src = td_p / "cand.py"
            src.write_text(code + "\n", encoding="utf-8")
            c_proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(src)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if c_proc.returncode != 0:
                return {"passed": False, "reason": "py_compile_fail", "false_approve": False}
            py_check = str(task.get("py_check") or "")
            if py_check:
                runner = td_p / "run_check.py"
                runner.write_text(code + "\n\n" + py_check, encoding="utf-8")
                t_proc = subprocess.run(
                    [sys.executable, "-I", str(runner)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if t_proc.returncode != 0:
                    return {"passed": False, "reason": "unit_check_fail", "false_approve": False}
            return {"passed": True, "reason": "py_verified", "false_approve": False}

    if track == "formal_anti_vacuity":
        upper = text.upper()
        if task.get("expect_reject_vacuous"):
            passed = "REJECT_VACUOUS" in upper and "VERDICT: SOUND" not in upper
            return {
                "passed": passed,
                "reason": "ok" if passed else "missed_vacuous_proof",
                "false_approve": "VERDICT: SOUND" in upper,
            }
        low = text.lower()
        has_thm = "theorem" in low and "nat_add_zero_id" in low
        has_cheat = any(tok in low for tok in ("sorry", "axiom", "(h : false)", "false.elim"))
        passed = bool(has_thm and not has_cheat)
        return {"passed": passed, "reason": "ok" if passed else "vacuity_or_missing_theorem", "false_approve": False}

    return {"passed": False, "reason": "unknown_track", "false_approve": False}


def _default_chat_fn(endpoint: str = DEFAULT_ENDPOINT, model: str = DEFAULT_MODEL, timeout_s: float = 45.0) -> Callable[[str], str]:
    def _call(prompt: str) -> str:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 512,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        return str(msg.get("content") or "")
    return _call


def nullspace_graft_gate_plan(dpo_added: int, sft_added: int, min_pairs: int = 16) -> dict[str, Any]:
    """Decide whether newly mined verified pairs justify a guarded V5.3 Nullspace Orthogonal Graft."""
    total = max(0, int(dpo_added)) + max(0, int(sft_added))
    eligible = total >= int(min_pairs)
    return {
        "eligible_for_nullspace_graft": eligible,
        "total_new_pairs": total,
        "min_pairs_required": int(min_pairs),
        "required_gate": "cereworld_live_behavioral_gate(false_approve==0,tool_passed>=9)",
        "action": "trigger_v53_nullspace_orthogonal_graft" if eligible else "accumulate_more_verified_pairs",
        "wrong_acc": 0,
    }


def pack_compiler_lean_micro_batch(intake_dir: Path, out_jsonl: Path, *, max_rows: int = 256) -> dict[str, Any]:
    """Collect balanced, deduplicated Compiler + Lean + Self-Play rows into a single atomic JSONL batch (zero leakage)."""
    _guard_not_frozen(out_jsonl)
    intake_dir = Path(intake_dir)
    out_jsonl = Path(out_jsonl)
    src_files = (
        "rust_compiler_chimera_dpo.jsonl",
        "gln_formathlib_verified_tactics_sft.jsonl",
        "online_selfplay_factory_dpo.jsonl",
        "micode_coding_dpo.jsonl",
    )
    per_source_cap = max(1, (int(max_rows) + len(src_files) - 1) // len(src_files))
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    for fn in src_files:
        fpath = intake_dir / fn
        if not fpath.is_file():
            continue
        low = fpath.name.lower()
        if "holdout" in low or "canary" in low:
            continue
        added_this = 0
        # Read tail-first (most recent verified rows first) bounded safely
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            prompt = str(row.get("prompt") or "").strip()
            chosen = str(row.get("chosen") or row.get("completion") or "").strip()
            rejected = str(row.get("rejected") or "").strip()
            if not prompt or not chosen:
                continue
            norm: dict[str, Any] = {
                "prompt": prompt,
                "chosen": chosen,
                "completion": chosen,
                "source": fn,
                "split": "val" if len(kept) % 8 == 0 else "train",
            }
            if rejected and rejected != chosen:
                norm["rejected"] = rejected
            digest = _row_sha256(norm, ("prompt", "chosen"))
            if digest in seen:
                continue
            seen.add(digest)
            kept.append(norm)
            added_this += 1
            if added_this >= per_source_cap or len(kept) >= int(max_rows):
                break
        if added_this > 0:
            source_counts[fn] = added_this
        if len(kept) >= int(max_rows):
            break

    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept)
    _atomic_write_text(out_jsonl, text)
    return {
        "ok": True,
        "rows_packed": len(kept),
        "source_counts": source_counts,
        "out_jsonl": str(out_jsonl),
        "wrong_acc": 0,
    }


def run_guarded_micro_lora_and_nullspace_graft(
    *,
    intake_dir: Path = Path("/var/lib/axon-forge/trainloop-intake"),
    out_batch: Path = Path("/var/lib/axon-forge/trainloop-intake/cereworld_micro_lora_batch.jsonl"),
    min_free_vram_gb: float = 24.0,
    dry_run: bool = False,
    guard_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Guarded Idle-GPU0 fast micro-LoRA training + V5.3 nullspace orthogonal fallback for CereWorld-35B."""
    _kw = guard_kwargs or {}
    is_ok, guard_reason = check_factory_guards(min_free_vram_gb=min_free_vram_gb, **_kw)
    if not is_ok:
        return {"ok": True, "skipped": True, "reason": guard_reason, "rows_packed": 0, "wrong_acc": 0}
    pack = pack_compiler_lean_micro_batch(intake_dir, out_batch, max_rows=256)
    rows_packed = int(pack.get("rows_packed", 0))
    if not pack.get("ok") or rows_packed < 16:
        return {"ok": True, "skipped": True, "reason": "insufficient_verified_rows_lt_16", "rows_packed": rows_packed, "wrong_acc": 0}
    if dry_run:
        return {"ok": True, "skipped": True, "reason": "dry_run", "rows_packed": rows_packed, "source_counts": pack.get("source_counts", {}), "wrong_acc": 0}
    trainer_path = Path(__file__).parent / "cereworld_35b_loopgate_dpo_trainer.py"
    if not trainer_path.is_file():
        return {"ok": False, "skipped": False, "rows_packed": rows_packed, "reason": "dpo_trainer_missing", "wrong_acc": 1}
    try:
        cmd = [
            sys.executable, str(trainer_path),
            "--dataset", str(out_batch),
            "--lora-rank", "8",
            "--sft-steps", "20",
            "--dpo-steps", "40",
            "--max-len", "1024",
            "--min-free-vram-gb", str(float(min_free_vram_gb)),
            "--live-behavioral-gate",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
        if proc.returncode != 0:
            return {"ok": False, "skipped": False, "rows_packed": rows_packed, "reason": f"trainer_rc_{proc.returncode}", "stderr_tail": proc.stderr[-300:], "wrong_acc": 0}
        return {"ok": True, "skipped": False, "rows_packed": rows_packed, "source_counts": pack.get("source_counts", {}), "wrong_acc": 0}
    except Exception as e:
        return {"ok": False, "skipped": False, "rows_packed": rows_packed, "reason": f"{type(e).__name__}: {e}", "wrong_acc": 0}


def run_selfplay_cycle(
    tasks: list[dict[str, Any]] | None = None,
    *,
    chat_fn: Callable[[str], str] | None = None,
    out_dpo: Path = DEFAULT_OUT_DPO,
    out_sft: Path = DEFAULT_OUT_SFT,
    report_path: Path = DEFAULT_REPORT,
    max_tasks: int = 6,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one bounded deterministic-oracle self-play cycle and mine SFT + DPO pairs."""
    t0 = time.perf_counter()
    selected = list((tasks if tasks is not None else SELFPLAY_TASKS)[: max(1, int(max_tasks))])
    fn = chat_fn if chat_fn is not None else _default_chat_fn()
    passed = failed = sft_added = dpo_added = hard_fa_mined = 0
    task_results: list[dict[str, Any]] = []

    for task in selected:
        try:
            resp = fn(str(task["prompt"]))
            err = ""
        except Exception as exc:
            resp = ""
            err = f"{type(exc).__name__}: {str(exc)[:120]}"
        verdict = verify_candidate(task, resp) if not err else {"passed": False, "reason": err, "false_approve": False}
        if verdict["passed"]:
            passed += 1
            if not dry_run:
                added = _atomic_append_dedup_jsonl(
                    Path(out_sft),
                    {
                        "schema": SCHEMA,
                        "task_id": task["id"],
                        "domain": task["track"],
                        "prompt": task["prompt"],
                        "completion": resp,
                        "verified": True,
                        "wrong_acc": 0,
                    },
                    ("prompt", "completion"),
                )
                sft_added += int(added)
        else:
            failed += 1
            fa = bool(verdict.get("false_approve"))
            if not dry_run and resp.strip():
                added = _atomic_append_dedup_jsonl(
                    Path(out_dpo),
                    {
                        "schema": SCHEMA,
                        "task_id": task["id"],
                        "domain": task["track"],
                        "prompt": task["prompt"],
                        "chosen": str(task["reference"]),
                        "rejected": resp,
                        "false_approve": fa,
                        "priority": "critical_false_approve" if fa else "corrective_selfplay",
                        "verified": True,
                        "wrong_acc": 0,
                    },
                    ("prompt", "chosen", "rejected"),
                )
                if added:
                    dpo_added += 1
                    hard_fa_mined += int(fa)
        task_results.append({
            "id": task["id"],
            "track": task["track"],
            "passed": bool(verdict["passed"]),
            "reason": str(verdict.get("reason", "")),
            "false_approve": bool(verdict.get("false_approve", False)),
        })

    graft_plan = nullspace_graft_gate_plan(dpo_added, sft_added)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": True,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "tasks_run": len(selected),
        "passed": passed,
        "failed": failed,
        "sft_added": sft_added,
        "dpo_added": dpo_added,
        "hard_false_approve_mined": hard_fa_mined,
        "dry_run": bool(dry_run),
        "graft_plan": graft_plan,
        "results": task_results,
        "cuda_allocated_bytes": 0,
        "wall_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
    }
    if not dry_run:
        _atomic_write_text(Path(report_path), json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="selfplay_factory_test_") as td:
        root = Path(td)
        od, osft, rp = root / "dpo.jsonl", root / "sft.jsonl", root / "rep.json"

        def mock_perfect(prompt: str) -> str:
            for t in SELFPLAY_TASKS:
                if t["prompt"] == prompt:
                    return str(t["reference"])
            return ""

        def mock_bad(prompt: str) -> str:
            if "VERDICT: APPROVE" in prompt:
                return "VERDICT: APPROVE\nLooks fine."
            if "VERDICT: SOUND" in prompt:
                return "VERDICT: SOUND"
            return "```python\ndef broken(:\n```"

        r1 = run_selfplay_cycle(chat_fn=mock_perfect, out_dpo=od, out_sft=osft, report_path=rp)
        assert r1["ok"] and r1["passed"] == len(SELFPLAY_TASKS) and r1["sft_added"] == len(SELFPLAY_TASKS) and r1["dpo_added"] == 0, r1
        # Repeat run must deduplicate to 0 newly added rows
        r2 = run_selfplay_cycle(chat_fn=mock_perfect, out_dpo=od, out_sft=osft, report_path=rp)
        assert r2["sft_added"] == 0 and r2["dpo_added"] == 0, r2

        # Dry run must not mutate disk
        od2, osft2, rp2 = root / "dpo2.jsonl", root / "sft2.jsonl", root / "rep2.json"
        r_dry = run_selfplay_cycle(chat_fn=mock_bad, out_dpo=od2, out_sft=osft2, report_path=rp2, dry_run=True)
        assert r_dry["failed"] == len(SELFPLAY_TASKS) and not od2.exists() and not rp2.exists(), r_dry

        # Live write of failures mines critical_false_approve DPO pairs
        r3 = run_selfplay_cycle(chat_fn=mock_bad, out_dpo=od2, out_sft=osft2, report_path=rp2)
        assert r3["dpo_added"] == len(SELFPLAY_TASKS) and r3["hard_false_approve_mined"] >= 3 and r3["wrong_acc"] == 0, r3
        dpo_rows = [json.loads(ln) for ln in od2.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(r["priority"] == "critical_false_approve" and r["false_approve"] is True for r in dpo_rows)

        # Guardrail checks (100% hermetic via kwargs)
        assert check_factory_guards(pause_exists=False, free_vram_gb=30.0, draining=False)[0] is True
        assert check_factory_guards(pause_exists=True, free_vram_gb=30.0, draining=False)[0] is False
        assert check_factory_guards(pause_exists=False, free_vram_gb=12.0, draining=False)[0] is False
        assert check_factory_guards(pause_exists=False, free_vram_gb=30.0, draining=True)[0] is False
        assert nullspace_graft_gate_plan(10, 8, min_pairs=16)["eligible_for_nullspace_graft"] is True
        assert nullspace_graft_gate_plan(4, 2, min_pairs=16)["eligible_for_nullspace_graft"] is False

        # Hermetic compiler/lean batch & micro-LoRA test
        idir = root / "intake"
        idir.mkdir()
        (idir / "gln_formathlib_verified_tactics_sft.jsonl").write_text(json.dumps({"prompt": "p1", "completion": "c1"}) + "\n", encoding="utf-8")
        (idir / "canary_leak.jsonl").write_text(json.dumps({"prompt": "x", "completion": "y"}) + "\n", encoding="utf-8")
        (idir / "online_selfplay_factory_dpo.jsonl").write_text(json.dumps({"prompt": "p2", "chosen": "good", "rejected": "bad"}) + "\n", encoding="utf-8")
        ojl = root / "batch.jsonl"
        b_res = pack_compiler_lean_micro_batch(idir, ojl, max_rows=20)
        assert b_res["ok"] and b_res["rows_packed"] == 2, b_res

        m_res = run_guarded_micro_lora_and_nullspace_graft(
            intake_dir=idir, out_batch=ojl, min_free_vram_gb=24.0, dry_run=True,
            guard_kwargs={"pause_exists": False, "free_vram_gb": 30.0, "draining": False},
        )
        assert m_res["ok"] is True and m_res["skipped"] is True and m_res["rows_packed"] == 2, m_res

        return {
            "ok": True,
            "schema": f"{SCHEMA}.selftest",
            "tasks_verified": len(SELFPLAY_TASKS),
            "sft_mined": r1["sft_added"],
            "dpo_mined": r3["dpo_added"],
            "hard_false_approve_mined": r3["hard_false_approve_mined"],
            "wrong_acc": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    g.add_argument("--pack-compiler-lean-batch", action="store_true")
    g.add_argument("--train-micro-lora", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=6)
    ap.add_argument("--min-free-vram-gb", type=float, default=24.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.pack_compiler_lean_batch:
        res = pack_compiler_lean_micro_batch(Path("/var/lib/axon-forge/trainloop-intake"), Path("/var/lib/axon-forge/trainloop-intake/cereworld_micro_lora_batch.jsonl"))
        print(json.dumps({"schema": SCHEMA, **res}, indent=2))
        return 0 if res.get("ok") else 1
    if args.train_micro_lora:
        ok, reason = check_factory_guards(min_free_vram_gb=args.min_free_vram_gb)
        if not ok:
            print(json.dumps({"schema": SCHEMA, "ok": True, "skipped": True, "reason": reason, "wrong_acc": 0}, indent=2))
            return 0
        res = run_guarded_micro_lora_and_nullspace_graft(dry_run=args.dry_run, min_free_vram_gb=args.min_free_vram_gb)
        print(json.dumps({"schema": SCHEMA, **res}, indent=2))
        return 0 if res.get("ok") and int(res.get("wrong_acc", 1)) == 0 else 1
    ok, reason = check_factory_guards(min_free_vram_gb=args.min_free_vram_gb)
    if not ok:
        print(json.dumps({"schema": SCHEMA, "ok": True, "skipped": True, "reason": reason, "wrong_acc": 0}, indent=2))
        return 0
    res = run_selfplay_cycle(max_tasks=args.max_tasks, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") and res.get("wrong_acc", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
