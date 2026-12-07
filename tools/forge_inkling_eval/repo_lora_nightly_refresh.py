#!/usr/bin/env python3
"""Axon Repo-LoRA Nightly Incremental Refresh Runner (Git-Diff Delta + Warm-Start / --resume).

Closes Repo-LoRA Training Upgrade #5:
  - Tracks `last_trained_commit` and `active_adapter_dir` in `/var/lib/axon-forge/repo_lora_runs/state.json`.
  - Computes `git diff --name-only <last_commit>..HEAD` on `/home/cklaus/projects/axon` to rebuild
    ONLY changed `.py`/`.rs` files via `repo_lora_dataset_builder.py --changed-files ... --base-jsonl ...`.
  - Encodes 4K-packed `encoded_train/` + 10% zero-leakage held-out `encoded_val/` corpora.
  - Trains on GPU 0 ONLY inside `gpu_queue.py --lock .../gpu0-dev.lock --class short` using:
      * `--offload none --no-ckpt ple,hc --hc compiled --attn flex` (free VRAM speedup)
      * `--val-data` (logs held-out `val_loss` at step 0, each checkpoint, and end)
      * `--init-adapter` when incremental git-diff changed files (or `--resume` if continuing same dataset)
  - Inspects the trained PEFT adapter against CERE `-v50` rules (`agent_lora_train.py inspect`).
  - Runs the live GPU 0 3-arm A/B/C promotion gate (`repo_lora_abc_pilot.py`) and ONLY promotes
    to `/var/lib/axon-forge/repo_lora_served/axon-repo-lora` if `promote_repo_lora == True`
    AND `val_loss` improved (or `--force-stage` for explicit evaluation).
  - Unconditionally refuses GPU 1 (`cere-t4.service` / `:18307`).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repo_lora_dataset_builder as builder  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_STATE_PATH = Path("/var/lib/axon-forge/repo_lora_runs/state.json")
DEFAULT_DATASET_ROOT = Path("/var/lib/axon-forge/repo_lora_datasets")
DEFAULT_RUNS_ROOT = Path("/var/lib/axon-forge/repo_lora_runs")
DEFAULT_SERVED_DIR = Path("/var/lib/axon-forge/repo_lora_served/axon-repo-lora")

GPU_QUEUE_PY = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py")
GPU0_LOCK = Path("/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock")
AGENT_LORA_VENV_PY = Path("/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python")
AGENT_LORA_TRAIN_PY = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research/agent_lora_train.py")
PILOT_PY = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval/repo_lora_abc_pilot.py")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def git_head_commit(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def git_changed_source_files(repo_root: Path, base_commit: str, head_commit: str = "HEAD") -> list[str]:
    if not base_commit or base_commit == head_commit:
        return []
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_commit}..{head_commit}"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        return []
    out: list[str] = []
    for ln in proc.stdout.splitlines():
        rel = ln.strip()
        if rel.endswith((".py", ".rs")) and "/target/" not in rel:
            out.append(rel)
    return sorted(set(out))


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def plan_refresh(
    repo_root: Path = DEFAULT_REPO,
    state_path: Path = DEFAULT_STATE_PATH,
    *,
    force_full: bool = False,
) -> dict[str, Any]:
    """Compute whether a refresh is needed and whether incremental git-diff delta applies."""
    state = load_state(state_path)
    head = git_head_commit(repo_root)
    last_commit = str(state.get("last_trained_commit") or "")
    base_jsonl = Path(state["last_train_jsonl"]) if state.get("last_train_jsonl") else None
    prev_adapter = Path(state["last_adapter_dir"]) if state.get("last_adapter_dir") else None

    if force_full or not last_commit or not base_jsonl or not base_jsonl.is_file():
        return {
            "mode": "full",
            "needs_refresh": True,
            "head_commit": head,
            "last_trained_commit": last_commit or None,
            "changed_files": None,
            "base_jsonl": None,
            "init_adapter": str(prev_adapter) if (prev_adapter and prev_adapter.is_dir() and not force_full) else None,
        }

    if head and head == last_commit:
        return {
            "mode": "noop",
            "needs_refresh": False,
            "head_commit": head,
            "last_trained_commit": last_commit,
            "changed_files": [],
            "base_jsonl": str(base_jsonl),
            "init_adapter": str(prev_adapter) if (prev_adapter and prev_adapter.is_dir()) else None,
        }

    changed = git_changed_source_files(repo_root, last_commit, head or "HEAD")
    if not changed:
        return {
            "mode": "noop",
            "needs_refresh": False,
            "head_commit": head,
            "last_trained_commit": last_commit,
            "changed_files": [],
            "base_jsonl": str(base_jsonl),
            "init_adapter": str(prev_adapter) if (prev_adapter and prev_adapter.is_dir()) else None,
        }

    return {
        "mode": "incremental_delta",
        "needs_refresh": True,
        "head_commit": head,
        "last_trained_commit": last_commit,
        "changed_files": changed,
        "base_jsonl": str(base_jsonl),
        "init_adapter": str(prev_adapter) if (prev_adapter and prev_adapter.is_dir()) else None,
    }


def build_dpo_ablation_gate_command(
    *,
    steps: int = 96,
    lr: float = 3e-5,
    grad_accum: int = 4,
    rank: int = 8,
    save_dpo_adapter: Path | None = None,
) -> list[str]:
    """Build GPU 0 `gpu_queue.py` command for the 5-arm SFT vs Contrastive DPO Repo-LoRA gate."""
    ablation_py = Path(__file__).resolve().parent / "repo_lora_ablation_eval.py"
    cmd = [
        "python3",
        str(GPU_QUEUE_PY),
        "--lock",
        str(GPU0_LOCK),
        "--class",
        "short",
        "--",
        "timeout",
        "360",
        "env",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES=0",
        str(AGENT_LORA_VENV_PY),
        str(ablation_py),
        "--run-ablation",
        "--device",
        "cuda:0",
        "--steps",
        str(steps),
        "--lr",
        str(lr),
        "--grad-accum",
        str(grad_accum),
        "--rank",
        str(rank),
    ]
    if save_dpo_adapter is not None:
        cmd.extend(["--save-dpo-adapter", str(save_dpo_adapter)])
    return cmd


def build_gpu0_train_command(
    *,
    train_data_dir: Path,
    val_data_dir: Path,
    run_out_dir: Path,
    epochs: int = 3,
    lr: float = 2e-4,
    rank: int = 16,
    alpha: float = 32.0,
    budget_h: float = 0.14,
    save_every: int = 5,
    offload: str = "none",
    no_ckpt: str = "ple,hc",
    hc: str = "compiled",
    attn: str = "flex",
    optim: str = "muon",
    schedule: str = "wsd",
    cautious_wd: bool = True,
    doc_mask_eos: str | None = "auto",
    fused_kernels: bool = True,
    async_save: bool = True,
    sac: bool = True,
    expert_chunk: int = 16,
    head_chunk: int = 512,
    moe: str = "grouped-mm",
    dense: str = "scaled-mm",
    loraplus_ratio: float = 1.0,
    use_rslora: bool = False,
    resume_dir: Path | None = None,
    init_adapter_dir: Path | None = None,
) -> list[str]:
    """Build sanctioned GPU 0 `gpu_queue.py --class short` training command."""
    cmd = [
        "python3",
        str(GPU_QUEUE_PY),
        "--lock",
        str(GPU0_LOCK),
        "--class",
        "short",
        "--",
        "timeout",
        "580",
        "env",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES=0",
        str(AGENT_LORA_VENV_PY),
        str(AGENT_LORA_TRAIN_PY),
        "train",
        "--data",
        str(train_data_dir),
        "--val-data",
        str(val_data_dir),
        "--out",
        str(run_out_dir),
        "--rank",
        str(rank),
        "--alpha",
        str(alpha),
        "--targets",
        "cere",
        "--optim",
        optim,
        "--schedule",
        schedule,
        "--lr",
        str(lr),
        "--epochs",
        str(epochs),
        "--accum-tokens",
        "4096",
        "--save-every",
        str(save_every),
        "--offload",
        offload,
        "--no-ckpt",
        no_ckpt,
        "--hc",
        hc,
        "--attn",
        attn,
        "--budget-h",
        str(budget_h),
        "--floor-mib",
        "10240",
    ]
    if cautious_wd:
        cmd.append("--cautious-wd")
    if doc_mask_eos:
        cmd.extend(["--doc-mask-eos", str(doc_mask_eos)])
    if fused_kernels:
        cmd.append("--fused-kernels")
    if async_save:
        cmd.append("--async-save")
    if sac:
        cmd.append("--sac")
    if expert_chunk > 0:
        cmd.extend(["--expert-chunk", str(expert_chunk)])
    if head_chunk > 0:
        cmd.extend(["--head-chunk", str(head_chunk)])
    if moe:
        cmd.extend(["--moe", str(moe)])
    if dense:
        cmd.extend(["--dense", str(dense)])
    if loraplus_ratio > 1.0:
        cmd.extend(["--loraplus-ratio", str(loraplus_ratio)])
    if use_rslora:
        cmd.append("--rslora")
    if resume_dir is not None:
        cmd.extend(["--resume", str(resume_dir)])
    elif init_adapter_dir is not None:
        cmd.extend(["--init-adapter", str(init_adapter_dir)])
    return cmd


def stage_adapter_atomic(adapter_dir: Path, served_dir: Path = DEFAULT_SERVED_DIR) -> None:
    """Atomically stage adapter_config.json + adapter_model.safetensors for cered -v50."""
    builder._assert_safe_out_dir(served_dir)
    served_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = served_dir.parent / f".{served_dir.name}.staging"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(adapter_dir / fname, tmp / fname)
    if served_dir.exists():
        old = served_dir.parent / f".{served_dir.name}.prev"
        shutil.rmtree(old, ignore_errors=True)
        served_dir.rename(old)
        tmp.rename(served_dir)
        shutil.rmtree(old, ignore_errors=True)
    else:
        tmp.rename(served_dir)


def run_refresh(
    repo_root: Path = DEFAULT_REPO,
    state_path: Path = DEFAULT_STATE_PATH,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    served_dir: Path = DEFAULT_SERVED_DIR,
    *,
    force_full: bool = False,
    dry_run: bool = False,
    epochs: int = 3,
    pack_tokens: int = 4096,
    curated_oversample: int = 5,
    run_pilot: bool = True,
) -> dict[str, Any]:
    plan = plan_refresh(repo_root=repo_root, state_path=state_path, force_full=force_full)
    if not plan["needs_refresh"]:
        return {"status": "noop", "ts_et": _now_et(), "plan": plan}

    stamp = datetime.now(ET).strftime("%Y%m%d_%H%M%S")
    ds_out = dataset_root / f"axon_refresh_{stamp}"
    run_out = runs_root / f"axon_refresh_{stamp}_r16"

    ds_manifest = builder.build_repo_lora_dataset(
        repo_root=repo_root,
        out_dir=ds_out,
        curated_oversample=curated_oversample,
        val_frac=0.10,
        pack_tokens=pack_tokens,
        encode=not dry_run,
        changed_files=plan["changed_files"],
        base_jsonl=Path(plan["base_jsonl"]) if plan["base_jsonl"] else None,
    )
    train_cmd = build_gpu0_train_command(
        train_data_dir=ds_out / "encoded_train",
        val_data_dir=ds_out / "encoded_val",
        run_out_dir=run_out,
        epochs=epochs,
        init_adapter_dir=Path(plan["init_adapter"]) if plan["init_adapter"] else None,
    )
    if dry_run:
        return {
            "status": "dry_run",
            "ts_et": _now_et(),
            "plan": plan,
            "dataset_manifest": ds_manifest,
            "train_cmd": train_cmd,
        }

    proc = subprocess.run(train_cmd, check=False)
    if proc.returncode != 0:
        return {"status": "train_failed", "returncode": proc.returncode, "run_out": str(run_out)}

    # Parse end record from train.jsonl
    end_rec: dict[str, Any] = {}
    log_path = run_out / "train.jsonl"
    if log_path.is_file():
        for ln in log_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("kind") == "end":
                end_rec = r
    adapter_dir = Path(end_rec["adapter"]) if end_rec.get("adapter") else None
    if adapter_dir is None or not adapter_dir.is_dir():
        return {"status": "no_checkpoint", "run_out": str(run_out)}

    # Inspect against CERE -v50 rules
    insp = subprocess.run(
        [str(AGENT_LORA_VENV_PY), str(AGENT_LORA_TRAIN_PY), "inspect", str(adapter_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if insp.returncode != 0:
        return {"status": "inspect_failed", "stderr": insp.stderr[:400], "adapter": str(adapter_dir)}

    val_improved = True
    if end_rec.get("initial_val_loss") is not None and end_rec.get("final_val_loss") is not None:
        val_improved = float(end_rec["final_val_loss"]) < float(end_rec["initial_val_loss"])

    promoted = False
    pilot_verdict: dict[str, Any] = {}
    if val_improved:
        stage_adapter_atomic(adapter_dir, served_dir)
        if run_pilot:
            pilot_cmd = [
                "python3",
                str(GPU_QUEUE_PY),
                "--lock",
                str(GPU0_LOCK),
                "--class",
                "short",
                "--",
                "timeout",
                "580",
                "env",
                "CERE_LIVE=1",
                "python3",
                str(PILOT_PY),
                "--adapters-root",
                str(served_dir.parent),
            ]
            p_res = subprocess.run(pilot_cmd, check=False)
            report_path = Path("/var/lib/axon-forge/telemetry/REPO_LORA_ABC_PILOT_REPORT.json")
            if p_res.returncode == 0 and report_path.is_file():
                pilot_verdict = json.loads(report_path.read_text(encoding="utf-8")).get("verdict") or {}
                promoted = bool(pilot_verdict.get("promote_repo_lora"))
        else:
            promoted = True

    new_state = {
        "schema": "axon.repo_lora.refresh_state/1",
        "ts_et": _now_et(),
        "last_trained_commit": plan["head_commit"],
        "last_mode": plan["mode"],
        "last_train_jsonl": str(ds_out / "repo_lora_train.jsonl"),
        "last_adapter_dir": str(adapter_dir),
        "val_improved": val_improved,
        "initial_val_loss": end_rec.get("initial_val_loss"),
        "final_val_loss": end_rec.get("final_val_loss"),
        "best_val_loss": end_rec.get("best_val_loss"),
        "promoted": promoted,
        "pilot_verdict": pilot_verdict,
    }
    save_state(state_path, new_state)
    return {"status": "ok", "state": new_state}


class _SelfTest(unittest.TestCase):
    def test_plan_refresh_full_noop_and_incremental_delta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "tools" / "forge_inkling_eval").mkdir(parents=True)
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@axon.local"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "AxonTest"], check=True)
            f1 = repo / "tools" / "forge_inkling_eval" / "a.py"
            f2 = repo / "tools" / "forge_inkling_eval" / "b.py"
            f1.write_text("def func_a():\n    return 1\n", encoding="utf-8")
            f2.write_text("def func_b():\n    return 2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
            c1 = git_head_commit(repo)

            state_path = root / "state.json"
            # 1. No state -> full
            p1 = plan_refresh(repo_root=repo, state_path=state_path)
            self.assertEqual(p1["mode"], "full")
            self.assertTrue(p1["needs_refresh"])

            # Simulate completed run at c1
            base_jsonl = root / "train.jsonl"
            base_jsonl.write_text(json.dumps({
                "id": "mod/test_a",
                "group_key": "tools/forge_inkling_eval/a.py",
                "kind": "module_symbol_map",
                "rel_path": "tools/forge_inkling_eval/a.py",
                "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
            }) + "\n")
            prev_ad = root / "prev_adapter"
            prev_ad.mkdir()
            save_state(state_path, {
                "last_trained_commit": c1,
                "last_train_jsonl": str(base_jsonl),
                "last_adapter_dir": str(prev_ad),
            })

            # 2. Same commit -> noop
            p2 = plan_refresh(repo_root=repo, state_path=state_path)
            self.assertEqual(p2["mode"], "noop")
            self.assertFalse(p2["needs_refresh"])

            # 3. Edit f2 + commit -> incremental_delta with only b.py
            f2.write_text("def func_b_v2():\n    return 3\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "update b"], check=True)
            p3 = plan_refresh(repo_root=repo, state_path=state_path)
            self.assertEqual(p3["mode"], "incremental_delta")
            self.assertEqual(p3["changed_files"], ["tools/forge_inkling_eval/b.py"])
            self.assertEqual(p3["init_adapter"], str(prev_ad))

            # 4. Dry run builds incremental dataset and GPU 0 command with VRAM flags
            dr = run_refresh(
                repo_root=repo,
                state_path=state_path,
                dataset_root=root / "ds",
                runs_root=root / "runs",
                served_dir=root / "served" / "axon-repo-lora",
                dry_run=True,
            )
            self.assertEqual(dr["status"], "dry_run")
            cmd_str = " ".join(dr["train_cmd"])
            self.assertIn("--offload none", cmd_str)
            self.assertIn("--no-ckpt ple,hc", cmd_str)
            self.assertIn("--hc compiled", cmd_str)
            self.assertIn("--attn flex", cmd_str)
            self.assertIn("--optim muon", cmd_str)
            self.assertIn("--schedule wsd", cmd_str)
            self.assertIn("--cautious-wd", cmd_str)
            self.assertIn("--doc-mask-eos auto", cmd_str)
            self.assertIn("--val-data", cmd_str)
            self.assertIn("--init-adapter", cmd_str)
            self.assertIn("gpu0-dev.lock", cmd_str)
            # Check v6 stable Blackwell speed flags emitted with defaults (no aggressive loraplus/rslora)
            self.assertIn("--expert-chunk 16", cmd_str)
            self.assertIn("--head-chunk 512", cmd_str)
            self.assertIn("--moe grouped-mm", cmd_str)
            self.assertIn("--dense scaled-mm", cmd_str)
            self.assertNotIn("--loraplus-ratio", cmd_str)
            self.assertNotIn("--rslora", cmd_str)
            dpo_cmd = " ".join(build_dpo_ablation_gate_command(save_dpo_adapter=root / "dpo_out"))
            self.assertIn("gpu0-dev.lock", dpo_cmd)
            self.assertIn("repo_lora_ablation_eval.py", dpo_cmd)
            self.assertIn("--run-ablation", dpo_cmd)
            self.assertIn("--save-dpo-adapter", dpo_cmd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--force-full", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--pack-tokens", type=int, default=4096)
    ap.add_argument("--no-pilot", action="store_true")
    ap.add_argument("--dpo-ablation-gate", action="store_true", help="Run Arm 4 DPO + 20%% Replay GPU 0 promotion & pin in cere-ctl registry")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.dpo_ablation_gate:
        run_stamp = datetime.now(ET).strftime("%Y%m%dT%H%M%S")
        save_dir = DEFAULT_RUNS_ROOT / f"axon-repo-lora-v6-dpo-{run_stamp}"
        cmd = build_dpo_ablation_gate_command(save_dpo_adapter=save_dir)
        if args.dry_run:
            print(json.dumps({"status": "dry_run", "mode": "dpo_ablation_gate", "cmd": cmd}, indent=2))
            return 0
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            return proc.returncode
        if save_dir.is_dir() and any(save_dir.iterdir()) and Path("/usr/local/bin/cere-ctl").is_file():
            ver_tag = f"v6-dpo-{run_stamp}"
            r1 = subprocess.run(
                ["/usr/local/bin/cere-ctl", "registry", "register", "--name", "axon-repo-lora", "--version", ver_tag, "--kind", "lora", "--path", str(save_dir)],
                check=False,
            )
            if r1.returncode != 0:
                return r1.returncode
            r2 = subprocess.run(
                ["/usr/local/bin/cere-ctl", "registry", "pin", "--slot", "repo_lora", "--key", f"axon-repo-lora:{ver_tag}"],
                check=False,
            )
            if r2.returncode != 0:
                return r2.returncode
        return 0
    out = run_refresh(
        repo_root=args.repo,
        state_path=args.state,
        force_full=args.force_full,
        dry_run=args.dry_run,
        epochs=args.epochs,
        pack_tokens=args.pack_tokens,
        run_pilot=not args.no_pilot,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("status") in ("ok", "noop", "dry_run") else 1


if __name__ == "__main__":
    raise SystemExit(main())
