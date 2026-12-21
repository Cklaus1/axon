#!/usr/bin/env python3
"""cereworld_35b_loopgate_dpo_trainer — GPU-0 QLoRA DPO Trainer for 35B CereWorld from LoopGate + Council.

Upgrades LoopGate's distillation target from 4B WeightLab (`Qwen3.5-4B`) to the live
35B `CereWorld` backbone (`Qwen4-35B-A3B`) using `Qwen4BackboneQLoRA` (exact `cered`
PEFT ABI: 10 full-attention/MLP layers `[3,7,11,15,19,23,27,31,35,39]`, `r=8`, `alpha=16`).

Consumes `/var/lib/axon-forge/trainloop-intake/cereworld_35b_loopgate_dpo_master.jsonl`
(Neon code-review pairs from LoopGate + Neon/Fable spec-review council pairs + AGY DAPO).

Safety invariants:
  - GPU 0 ONLY (`validate_device("cuda:0")` — NEVER touches GPU 1 `prod-cere-t4`).
  - Refuses the `evo` blackout window (`07:00Z-10:00Z`) unless `--allow-blackout`.
  - Checks GPU 0 free VRAM before loading (`--min-free-vram-gb`, default 24 GiB) so it
    never OOMs live GPU-0 `cered` (:18309) or WeightLab (:18495).
  - Zero-regression promotion gate: requires `val_dpo_after.dpo_pref_acc > val_dpo_before.dpo_pref_acc`
    AND `val_dpo_after.mean_margin > val_dpo_before.mean_margin` AND `abi_ok == True`
    before mirroring to `/root/cere/lora/qwen4-35b-a3b-loopgate-council-dpo-v1`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as _st_load_file, save_file as _st_save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_loopgate_council_harvester import (  # noqa: E402
    DEFAULT_MASTER_DPO,
    harvest_loopgate_master_dataset,
)
from qwen4_35b_qlora_sft_grpo_trainer import (  # type: ignore[import-not-found]  # noqa: E402
    CEREPACK_DIR,
    Qwen4BackboneQLoRA,
    Qwen4Geom,
    Qwen4Tokenizer,
    _pack_batch,
    assert_safe_output_path,
    evaluate_sft_val,
    run_qlora_sft,
    validate_device,
)

SCHEMA = "cereworld.35b_loopgate_council_dpo.v1"
DEFAULT_ADAPTER_DIR = Path("/var/lib/axon-forge/adapters/qwen4-35b-a3b-loopgate-council-dpo-v1")
DEFAULT_CERE_MIRROR = Path("/root/cere/lora/qwen4-35b-a3b-loopgate-council-dpo-v1")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_evo_blackout_utc(now: datetime | None = None) -> bool:
    t = now or datetime.now(timezone.utc)
    return 7 <= t.hour < 10


def query_gpu0_free_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def evaluate_dpo_preference(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    max_len: int = 256,
    max_eval: int = 64,
) -> dict[str, float]:
    model.eval()
    sub = list(pairs[:max_eval])
    if not sub:
        return {"dpo_pref_acc": 0.0, "mean_margin": 0.0, "evaluated": 0}
    wins = 0
    margins: list[float] = []
    with torch.no_grad():
        for pair in sub:
            bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=device)
            br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=device)
            _, lpc, _ = model.sequence_logprob_and_loss(bc, pc)
            _, lpr, _ = model.sequence_logprob_and_loss(br, pr)
            margin = float(lpc[0].item() - lpr[0].item())
            margins.append(margin)
            if margin > 0.0:
                wins += 1
    return {
        "dpo_pref_acc": round(wins / len(sub), 4),
        "mean_margin": round(sum(margins) / len(margins), 4),
        "evaluated": len(sub),
    }


def check_promotion_gate(
    before: dict[str, float],
    after: dict[str, float],
    *,
    abi_ok: bool,
) -> dict[str, Any]:
    reasons: list[str] = []
    if not abi_ok:
        reasons.append("cered_abi_check_failed")
    if int(after.get("evaluated", 0)) == 0:
        reasons.append("no_val_pairs_evaluated")
    if after.get("dpo_pref_acc", 0.0) < before.get("dpo_pref_acc", 0.0):
        reasons.append("dpo_pref_acc_regressed")
    if after.get("mean_margin", 0.0) <= before.get("mean_margin", 0.0):
        reasons.append("dpo_margin_did_not_improve")
    return {
        "promoted": len(reasons) == 0,
        "reasons": reasons,
        "delta_pref_acc": round(after.get("dpo_pref_acc", 0.0) - before.get("dpo_pref_acc", 0.0), 4),
        "delta_margin": round(after.get("mean_margin", 0.0) - before.get("mean_margin", 0.0), 4),
    }


def run_loopgate_council_qlora_dpo(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    train_pairs: Sequence[dict[str, Any]],
    val_pairs: Sequence[dict[str, Any]],
    *,
    sft_steps: int = 40,
    dpo_steps: int = 100,
    dpo_beta: float = 0.12,
    lr: float = 2e-4,
    max_len: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified SFT warmup + Contrastive DPO weighting Fable/Neon spec reviews & safety catches."""
    dev = next(model.parameters()).device
    rng = random.Random(seed)

    spec_pool = [p for p in train_pairs if "spec_review" in str(p.get("category", ""))]
    safety_pool = [p for p in train_pairs if "safety" in str(p.get("category", ""))]
    code_pool = [p for p in train_pairs if p not in spec_pool and p not in safety_pool]

    dpo_before = evaluate_dpo_preference(model, tok, val_pairs, dev, max_len=max_len)

    # Upweight spec_review + safety pairs 2x in SFT warmup so architectural & safety discipline sticks
    sft_train = [
        {"prompt": p["prompt"], "response": p["chosen"], "weight": 1.0}
        for p in (list(train_pairs) + spec_pool + safety_pool)
    ]
    sft_val = [{"prompt": p["prompt"], "response": p["chosen"], "weight": 1.0} for p in val_pairs]
    sft_res = run_qlora_sft(
        model, tok, sft_train, sft_val,
        steps=sft_steps, batch_size=2 if max_len >= 256 else 4, max_len=max_len, lr=lr, seed=seed,
    )

    opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr * 0.6, weight_decay=0.01)
    dpo_losses: list[float] = []
    model.train()
    for _ in range(dpo_steps):
        u = rng.random()
        if u < 0.35 and spec_pool:
            bucket = spec_pool
        elif u < 0.55 and safety_pool:
            bucket = safety_pool
        elif code_pool:
            bucket = code_pool
        else:
            bucket = list(train_pairs)
        pair = bucket[rng.randrange(len(bucket))]
        bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=dev)
        br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=dev)
        loss_c, lpc, _ = model.sequence_logprob_and_loss(bc, pc)
        _, lpr, _ = model.sequence_logprob_and_loss(br, pr)
        margin = (lpc[0] - lpr[0]).clamp(-20.0, 20.0)
        dpo_loss = -F.logsigmoid(dpo_beta * margin) + 0.15 * loss_c
        opt.zero_grad(set_to_none=True)
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
        opt.step()
        dpo_losses.append(float(dpo_loss.item()))

    dpo_after = evaluate_dpo_preference(model, tok, val_pairs, dev, max_len=max_len)
    val_sft_after = evaluate_sft_val(model, tok, sft_val, dev, max_len=max_len)
    return {
        "sft_warmup": sft_res,
        "val_sft_final": val_sft_after,
        "dpo_steps": dpo_steps,
        "dpo_loss_start": round(dpo_losses[0], 4) if dpo_losses else 0.0,
        "dpo_loss_end": round(sum(dpo_losses[-8:]) / max(1, len(dpo_losses[-8:])), 4) if dpo_losses else 0.0,
        "val_dpo_before": dpo_before,
        "val_dpo_after": dpo_after,
    }


def _atomic_mirror_adapter_dir(src_dir: Path, dst_dir: Path) -> None:
    """Atomically mirror exported/blended adapter files from `src_dir` into `dst_dir`."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src_p = src_dir / fname
        if not src_p.is_file():
            continue
        dst_p = dst_dir / fname
        tmp_p = dst_p.with_suffix(dst_p.suffix + f".tmp.{os.getpid()}")
        shutil.copy2(src_p, tmp_p)
        os.replace(tmp_p, dst_p)


def merge_lora_ema_soup(prev_dir: Path, new_dir: Path, alpha: float = 0.7) -> dict[str, Any]:
    """Blend prev adapter into new adapter (EMA/model-soup) in-place on new_dir. Fail-soft."""
    try:
        prev_p, new_p = Path(prev_dir) / "adapter_model.safetensors", Path(new_dir) / "adapter_model.safetensors"
        if not prev_p.is_file():
            return {"applied": False, "reason": f"prev adapter missing: {prev_p}"}
        if not new_p.is_file():
            return {"applied": False, "reason": f"new adapter missing: {new_p}"}
        prev, new = _st_load_file(str(prev_p)), _st_load_file(str(new_p))
        if set(prev) != set(new):
            return {"applied": False, "reason": "key mismatch"}
        if any(prev[k].shape != new[k].shape for k in new):
            return {"applied": False, "reason": "shape mismatch"}
        merged = {k: (alpha * new[k].float() + (1.0 - alpha) * prev[k].float()).to(new[k].dtype) for k in new}
        tmp = new_p.with_suffix(new_p.suffix + f".tmp.{os.getpid()}")
        _st_save_file(merged, str(tmp))
        os.replace(tmp, new_p)
        return {"applied": True, "alpha": alpha, "tensors_blended": len(merged)}
    except Exception as e:
        return {"applied": False, "reason": f"{type(e).__name__}: {e}"}


def train_35b_gpu0(
    *,
    dataset_path: Path = DEFAULT_MASTER_DPO,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    mirror_dir: Path = DEFAULT_CERE_MIRROR,
    receipt_path: Path = DEFAULT_RECEIPT,
    device: str = "cuda:0",
    sft_steps: int = 40,
    dpo_steps: int = 100,
    max_len: int = 256,
    min_free_vram_gb: float = 24.0,
    allow_blackout: bool = False,
    dry_run: bool = False,
    lora_rank: int = 32,
    lora_alpha: float | None = None,
    ema_soup_alpha: float = 0.7,
) -> dict[str, Any]:
    if not (1 <= int(lora_rank) <= 64): raise ValueError(f"lora_rank must be 1..64, got {lora_rank}")
    eff_alpha = float(lora_alpha) if lora_alpha is not None else float(lora_rank*2)
    dev_str = validate_device(device)
    assert_safe_output_path(adapter_dir)
    assert_safe_output_path(receipt_path)

    if not dataset_path.is_file():
        harvest_loopgate_master_dataset(out_jsonl=dataset_path)
    rows = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_pairs = [r for r in rows if r.get("split") == "train"]
    val_pairs = [r for r in rows if r.get("split") == "val"]

    free_mib = query_gpu0_free_mib()
    blackout = is_evo_blackout_utc()
    vram_ok = (free_mib is not None) and (free_mib >= int(min_free_vram_gb * 1024))
    cerepack_ok = (CEREPACK_DIR / "tokenizer.json").is_file()

    preflight = {
        "schema": SCHEMA,
        "ts_utc": _now_utc(),
        "dry_run": dry_run,
        "device": dev_str,
        "cerepack_dir": str(CEREPACK_DIR),
        "cerepack_ready": cerepack_ok,
        "dataset_path": str(dataset_path),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "gpu0_free_mib": free_mib,
        "min_free_vram_mib": int(min_free_vram_gb * 1024),
        "vram_ok": vram_ok,
        "evo_blackout": blackout,
        "adapter_dir": str(adapter_dir),
        "mirror_dir": str(mirror_dir),
        "activation_env": f"FUSEN_GPU0_CEREWORLD_ADAPTER={mirror_dir.name}",
    }
    if dry_run:
        return preflight

    if blackout and not allow_blackout:
        return {**preflight, "ok": False, "status": "skipped_blackout"}
    if not vram_ok:
        return {**preflight, "ok": False, "status": "skipped_insufficient_gpu0_vram"}

    t0 = time.perf_counter()
    tok = Qwen4Tokenizer(CEREPACK_DIR / "tokenizer.json")
    geom = Qwen4Geom(lora_rank=lora_rank, lora_alpha=eff_alpha)
    model = Qwen4BackboneQLoRA(geom, cerepack_dir=CEREPACK_DIR, device=dev_str)
    train_res = run_loopgate_council_qlora_dpo(
        model, tok, train_pairs, val_pairs,
        sft_steps=sft_steps, dpo_steps=dpo_steps, max_len=max_len,
    )
    # Export to staging first; mirror to /root/cere/lora ONLY if promotion gate passes
    abi_res = model.export_cered_peft_adapter(adapter_dir, mirror_dir=None)
    gate = check_promotion_gate(
        train_res["val_dpo_before"],
        train_res["val_dpo_after"],
        abi_ok=bool(abi_res.get("abi_ok")),
    )
    ema_soup: dict[str, Any] = {"applied": False, "reason": "not_promoted_or_no_prev"}
    if gate["promoted"]:
        if 0.0 < ema_soup_alpha < 1.0 and (mirror_dir / "adapter_model.safetensors").is_file():
            ema_soup = merge_lora_ema_soup(mirror_dir, adapter_dir, alpha=ema_soup_alpha)
        _atomic_mirror_adapter_dir(adapter_dir, mirror_dir)
        abi_res = {**abi_res, "mirrored_to": str(mirror_dir)}

    receipt = {
        **preflight,
        "ok": gate["promoted"],
        "wall_s": round(time.perf_counter() - t0, 2),
        "training": train_res,
        "cered_abi": abi_res,
        "promotion_gate": gate,
        "ema_soup": ema_soup,
        "lora_rank": lora_rank,
        "lora_alpha": eff_alpha,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def run_self_test() -> dict[str, Any]:
    # 1. Verify safety guards
    try:
        validate_device("cuda:1")
        raise AssertionError("cuda:1 should be rejected")
    except (ValueError, RuntimeError):
        pass
    assert is_evo_blackout_utc(datetime(2026, 12, 18, 8, 30, tzinfo=timezone.utc)) is True
    assert is_evo_blackout_utc(datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc)) is False

    # 2. Verify promotion gate blocks regression and approves lift
    bad = check_promotion_gate(
        {"dpo_pref_acc": 0.6, "mean_margin": 0.1, "evaluated": 10},
        {"dpo_pref_acc": 0.5, "mean_margin": 0.2, "evaluated": 10},
        abi_ok=True,
    )
    assert bad["promoted"] is False and "dpo_pref_acc_regressed" in bad["reasons"]
    good = check_promotion_gate(
        {"dpo_pref_acc": 0.5, "mean_margin": 0.0, "evaluated": 10},
        {"dpo_pref_acc": 0.8, "mean_margin": 1.2, "evaluated": 10},
        abi_ok=True,
    )
    assert good["promoted"] is True

    # 3. Hermetic CPU mini-model DPO test (no GPU contention)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        torch.manual_seed(42)
        tok = Qwen4Tokenizer(tokenizer_json=None, vocab_size=512)
        geom = Qwen4Geom(
            vocab_size=512,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            shared_expert_intermediate=32,
            full_attention_layers=(3, 7),
            total_layers=8,
            lora_rank=4,
            lora_alpha=8.0,
        )
        model = Qwen4BackboneQLoRA(geom, cerepack_dir=None, device="cpu")
        pairs = [
            {
                "category": "fable_spec_review",
                "prompt": "Review Django choices removal and sync_type_agents.",
                "chosen": "Django choices emits zero DB CHECK; replace sync with runtime file plus nullable prompt_override.",
                "rejected": "Dropping choices removes DB CHECK; add pg_advisory_lock to sync_type_agents.",
            }
            for _ in range(6)
        ]
        res = run_loopgate_council_qlora_dpo(
            model, tok, pairs[:4], pairs[4:],
            sft_steps=6, dpo_steps=12, max_len=48, lr=4e-3,
        )
        assert res["val_dpo_after"]["mean_margin"] > res["val_dpo_before"]["mean_margin"], res
        out_dir = tmp / "adapter"
        abi = model.export_cered_peft_adapter(out_dir, mirror_dir=None)
        assert abi["abi_ok"], abi
        abi_files = sorted(p.name for p in out_dir.iterdir())
    # 4. EMA soup: matching blends, mismatched skips
    with tempfile.TemporaryDirectory() as td:
        from safetensors.torch import save_file as _sf
        prev, new = Path(td)/"prev", Path(td)/"new"; prev.mkdir(); new.mkdir()
        _sf({"w": torch.ones(2,2)}, str(prev/"adapter_model.safetensors"))
        _sf({"w": torch.full((2,2), 3.0)}, str(new/"adapter_model.safetensors"))
        r1 = merge_lora_ema_soup(prev, new, alpha=0.7)
        assert r1["applied"] and r1["tensors_blended"] == 1, r1
        assert torch.allclose(_st_load_file(str(new / "adapter_model.safetensors"))["w"], torch.full((2, 2), 2.4)), "blend wrong"
        (new / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
        mir = Path(td) / "mirror"
        _atomic_mirror_adapter_dir(new, mir)
        assert torch.allclose(_st_load_file(str(mir / "adapter_model.safetensors"))["w"], torch.full((2, 2), 2.4)), "mirror lost blend"
        assert (mir / "adapter_config.json").is_file()
        _sf({"w": torch.ones(3,3)}, str(prev/"adapter_model.safetensors"))
        assert merge_lora_ema_soup(prev, new)["applied"] is False
        assert merge_lora_ema_soup(Path(td)/"nope", new)["applied"] is False
    return {
            "ok": True,
            "self_test": "passed",
            "mini_dpo_before": res["val_dpo_before"],
            "mini_dpo_after": res["val_dpo_after"],
            "abi_ok": abi["abi_ok"],
            "abi_files": abi_files,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="35B CereWorld QLoRA DPO Trainer from LoopGate + Council")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_MASTER_DPO)
    ap.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    ap.add_argument("--mirror-dir", type=Path, default=DEFAULT_CERE_MIRROR)
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sft-steps", type=int, default=40)
    ap.add_argument("--dpo-steps", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--min-free-vram-gb", type=float, default=24.0)
    ap.add_argument("--allow-blackout", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=None)
    ap.add_argument("--ema-soup-alpha", type=float, default=0.7)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    res = train_35b_gpu0(
        dataset_path=args.dataset,
        adapter_dir=args.adapter_dir,
        mirror_dir=args.mirror_dir,
        receipt_path=args.receipt,
        device=args.device,
        sft_steps=args.sft_steps,
        dpo_steps=args.dpo_steps,
        max_len=args.max_len,
        min_free_vram_gb=args.min_free_vram_gb,
        allow_blackout=args.allow_blackout,
        dry_run=args.dry_run,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, ema_soup_alpha=args.ema_soup_alpha,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
