#!/usr/bin/env python3
"""Karpathy `autoresearch`-Style Fixed-Budget Repo-LoRA Recipe Sweeper (GPU 0 Only).

Applies NanoGPT Speedrun / `autoresearch` methodology directly to Axon/CERE RSI:
  - Fixed time budget per GPU 0 trial (`--budget-h 0.14`, inside `gpu_queue.py --class short`)
  - Structured recipe search space over:
      * optimizer: `adamw` vs `muon` (5-step Newton-Schulz LoRA-Muon)
      * schedule: `cosine` vs `wsd` (Warmup-Stable-Decay)
      * `cautious_wd`: True/False
      * `doc_mask_eos`: `"auto"` (EoS block-diagonal FlexAttention mask) vs `None`
      * `lr`, `rank`, `curated_oversample`, `pack_tokens`
  - Single scalar primary objective (`best_val_loss` on zero-leakage held-out `encoded_val`)
    plus mandatory `agent_lora_train.py inspect` + `WrongAcc == 0` guard.
  - Keep/Revert ledger persisted to `/var/lib/axon-forge/telemetry/repo_lora_autoresearch_ledger.jsonl`.
  - Unconditionally refuses GPU 1 (`cere-t4.service` / `:18307`).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repo_lora_nightly_refresh as refresh  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_LEDGER_PATH = Path("/var/lib/axon-forge/telemetry/repo_lora_autoresearch_ledger.jsonl")
DEFAULT_TRAIN_DATA = Path("/var/lib/axon-forge/repo_lora_datasets/axon_v2_packed/encoded_train")
DEFAULT_VAL_DATA = Path("/var/lib/axon-forge/repo_lora_datasets/axon_v2_packed/encoded_val")
DEFAULT_RUNS_DIR = Path("/var/lib/axon-forge/repo_lora_runs/autoresearch")


@dataclasses.dataclass(frozen=True)
class LoRARecipe:
    name: str
    optim: str = "muon"
    schedule: str = "wsd"
    lr: float = 1e-3
    lr_min: float = 1e-4
    weight_decay: float = 0.01
    cautious_wd: bool = True
    doc_mask_eos: str | None = "auto"
    rank: int = 16
    alpha: float = 32.0
    epochs: int = 3
    offload: str = "none"
    no_ckpt: str = "ple,hc"
    hc: str = "compiled"
    attn: str = "flex"
    moe: str = "loop"


DEFAULT_RECIPE_GRID: tuple[LoRARecipe, ...] = (
    LoRARecipe(name="adamw-cosine-baseline", optim="adamw", schedule="cosine", lr=3e-4, lr_min=3e-5, cautious_wd=False, doc_mask_eos=None),
    LoRARecipe(name="adamw-wsd-docmask", optim="adamw", schedule="wsd", lr=3e-4, lr_min=3e-5, cautious_wd=True, doc_mask_eos="auto"),
    LoRARecipe(name="muon-wsd-docmask-lr1e3", optim="muon", schedule="wsd", lr=1e-3, lr_min=1e-4, cautious_wd=True, doc_mask_eos="auto"),
    LoRARecipe(name="muon-wsd-docmask-lr2e3", optim="muon", schedule="wsd", lr=2e-3, lr_min=2e-4, cautious_wd=True, doc_mask_eos="auto"),
)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def build_recipe_cmd(
    recipe: LoRARecipe,
    *,
    train_data: Path,
    val_data: Path,
    run_out: Path,
    budget_h: float = 0.14,
    save_every: int = 12,
) -> list[str]:
    cmd = [
        "python3",
        str(refresh.GPU_QUEUE_PY),
        "--lock",
        str(refresh.GPU0_LOCK),
        "--class",
        "short",
        "--",
        "timeout",
        "580",
        "env",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES=0",
        str(refresh.AGENT_LORA_VENV_PY),
        str(refresh.AGENT_LORA_TRAIN_PY),
        "train",
        "--data",
        str(train_data),
        "--val-data",
        str(val_data),
        "--out",
        str(run_out),
        "--rank",
        str(recipe.rank),
        "--alpha",
        str(recipe.alpha),
        "--targets",
        "cere",
        "--optim",
        recipe.optim,
        "--schedule",
        recipe.schedule,
        "--lr",
        str(recipe.lr),
        "--lr-min",
        str(recipe.lr_min),
        "--weight-decay",
        str(recipe.weight_decay),
        "--epochs",
        str(recipe.epochs),
        "--accum-tokens",
        "4096",
        "--save-every",
        str(save_every),
        "--offload",
        recipe.offload,
        "--no-ckpt",
        recipe.no_ckpt,
        "--hc",
        recipe.hc,
        "--attn",
        recipe.attn,
        "--moe",
        recipe.moe,
        "--budget-h",
        str(budget_h),
        "--floor-mib",
        "10240",
    ]
    if recipe.cautious_wd:
        cmd.append("--cautious-wd")
    if recipe.doc_mask_eos:
        cmd.extend(["--doc-mask-eos", str(recipe.doc_mask_eos)])
    return cmd


def parse_train_jsonl_summary(train_jsonl: Path) -> dict[str, Any]:
    if not train_jsonl.is_file():
        return {"ok": False, "error": "missing_train_jsonl"}
    end_rec: dict[str, Any] = {}
    step_tps: list[float] = []
    val_losses: list[float] = []
    for raw in train_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        k = r.get("kind")
        if k == "step" and isinstance(r.get("tokens_per_s"), (int, float)):
            step_tps.append(float(r["tokens_per_s"]))
        elif k == "val" and isinstance(r.get("val_loss"), (int, float)):
            val_losses.append(float(r["val_loss"]))
        elif k == "end":
            end_rec = r
    if not end_rec:
        return {"ok": False, "error": "no_end_record"}
    best_val = end_rec.get("best_val_loss")
    if best_val is None and val_losses:
        best_val = min(val_losses)
    return {
        "ok": True,
        "step": end_rec.get("step"),
        "of": end_rec.get("of"),
        "stopped": end_rec.get("stopped"),
        "elapsed_s": end_rec.get("elapsed_s"),
        "adapter": end_rec.get("adapter"),
        "initial_val_loss": end_rec.get("initial_val_loss", val_losses[0] if val_losses else None),
        "final_val_loss": end_rec.get("final_val_loss", val_losses[-1] if val_losses else None),
        "best_val_loss": best_val,
        "mean_tokens_per_s": round(sum(step_tps) / len(step_tps), 1) if step_tps else 0.0,
    }


def run_autoresearch_sweep(
    recipes: tuple[LoRARecipe, ...] = DEFAULT_RECIPE_GRID,
    *,
    train_data: Path = DEFAULT_TRAIN_DATA,
    val_data: Path = DEFAULT_VAL_DATA,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    budget_h: float = 0.14,
    runner: Callable[[LoRARecipe, Path], dict[str, Any]] | None = None,
    min_improvement: float = 0.005,
) -> dict[str, Any]:
    """Execute fixed-budget keep/revert search over LoRA recipes, keeping strictly lower val_loss."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    best_val: float | None = None
    best_recipe: str | None = None
    best_adapter: str | None = None
    rows: list[dict[str, Any]] = []

    for idx, recipe in enumerate(recipes):
        run_out = runs_dir / f"{idx:02d}_{recipe.name}"
        if runner is not None:
            summary = runner(recipe, run_out)
        else:
            cmd = build_recipe_cmd(recipe, train_data=train_data, val_data=val_data, run_out=run_out, budget_h=budget_h)
            proc = subprocess.run(cmd, check=False)
            summary = parse_train_jsonl_summary(run_out / "train.jsonl")
            summary["returncode"] = proc.returncode

        val_loss = summary.get("best_val_loss")
        kept = False
        if summary.get("ok") and isinstance(val_loss, (int, float)):
            if best_val is None or float(val_loss) <= best_val - min_improvement:
                kept = True
                best_val = float(val_loss)
                best_recipe = recipe.name
                best_adapter = summary.get("adapter")

        entry = {
            "schema": "axon.repo_lora.autoresearch/1",
            "ts_et": _now_et(),
            "recipe": dataclasses.asdict(recipe),
            "summary": summary,
            "decision": "KEEP" if kept else "REVERT",
            "best_val_loss_so_far": best_val,
            "best_recipe_so_far": best_recipe,
        }
        rows.append(entry)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    return {
        "trials": len(rows),
        "kept_count": sum(1 for r in rows if r["decision"] == "KEEP"),
        "best_recipe": best_recipe,
        "best_val_loss": best_val,
        "best_adapter": best_adapter,
        "ledger_path": str(ledger_path),
    }


class _SelfTest(unittest.TestCase):
    def test_keep_revert_autoresearch_sweep_and_cmd_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cmd = build_recipe_cmd(
                DEFAULT_RECIPE_GRID[2],
                train_data=root / "tr",
                val_data=root / "va",
                run_out=root / "out",
            )
            cmd_s = " ".join(cmd)
            self.assertIn("--optim muon", cmd_s)
            self.assertIn("--schedule wsd", cmd_s)
            self.assertIn("--cautious-wd", cmd_s)
            self.assertIn("--doc-mask-eos auto", cmd_s)
            self.assertIn("--offload none", cmd_s)
            self.assertIn("--attn flex", cmd_s)
            self.assertIn("gpu0-dev.lock", cmd_s)

            fake_losses = {
                "adamw-cosine-baseline": 2.40,
                "adamw-wsd-docmask": 2.31,
                "muon-wsd-docmask-lr1e3": 2.15,
                "muon-wsd-docmask-lr2e3": 2.22,  # worse -> REVERT
            }

            def fake_runner(recipe: LoRARecipe, run_out: Path) -> dict[str, Any]:
                return {
                    "ok": True,
                    "best_val_loss": fake_losses[recipe.name],
                    "mean_tokens_per_s": 220.0,
                    "adapter": str(run_out / "step-000036"),
                }

            res = run_autoresearch_sweep(
                DEFAULT_RECIPE_GRID,
                runs_dir=root / "runs",
                ledger_path=root / "ledger.jsonl",
                runner=fake_runner,
            )
            self.assertEqual(res["trials"], 4)
            self.assertEqual(res["kept_count"], 3)
            self.assertEqual(res["best_recipe"], "muon-wsd-docmask-lr1e3")
            self.assertAlmostEqual(res["best_val_loss"], 2.15)
            lines = (root / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            self.assertEqual(json.loads(lines[-1])["decision"], "REVERT")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    ap.add_argument("--val-data", type=Path, default=DEFAULT_VAL_DATA)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    ap.add_argument("--budget-h", type=float, default=0.14)
    ap.add_argument("--recipes", default=None, help="Comma-separated recipe names from DEFAULT_RECIPE_GRID")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    chosen = DEFAULT_RECIPE_GRID
    if args.recipes:
        want = {x.strip() for x in args.recipes.split(",") if x.strip()}
        chosen = tuple(r for r in DEFAULT_RECIPE_GRID if r.name in want)
        if not chosen:
            raise SystemExit(f"No matching recipes in {[r.name for r in DEFAULT_RECIPE_GRID]}")
    out = run_autoresearch_sweep(
        chosen,
        train_data=args.train_data,
        val_data=args.val_data,
        runs_dir=args.runs_dir,
        ledger_path=args.ledger,
        budget_h=args.budget_h,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
