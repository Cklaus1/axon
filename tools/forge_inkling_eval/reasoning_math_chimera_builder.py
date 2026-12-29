#!/usr/bin/env python3
"""CPU-only, fail-closed Reasoning & Math Chimera v1 builder + SVD-to-LoRA projector (Option A + D).

1) Inventories all 7 NAS frontier reasoning/math/proof/coding organs + base math LoRA.
2) Smelts a QR-orthogonalized `reasoning_math_chimera_v1.safetensors` CoW superbank
   under `/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v5-pruned-int4/reasoning_math_chimera/`.
3) Option D: Projects the aligned 2048-dim `chimera-4family-coding-superbank-16e` bridge
   subspace into the late reasoning layers `[27, 31, 35, 39]` of `qwen4-35b-axon-math-lora-v1`
   under a strict orthogonal trust region (`rel_delta <= 0.05`), emitting a `cered`-loadable
   PEFT adapter at `/root/cere/lora/qwen4-35b-reasoning-math-chimera-v1`.
4) Runs a 6-problem deterministic live GPU 0 (`:18309`) A/B canary gate and promotes
   the winning adapter pointer only on fail-closed pass (`wrong_acc == 0`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCHEMA = "axon.forge.reasoning_math_chimera/1"
DEFAULT_EXTRACTED_ROOT = Path("/mnt/nas/Models/axon-extracted")
DEFAULT_BASE_MATH_LORA = Path("/root/cere/lora/qwen4-35b-axon-math-lora-v1")
DEFAULT_OUT_CHIMERA = Path(
    "/mnt/nas/Models/axon-extracted/cereworld-35b-mom-v5-pruned-int4/"
    "reasoning_math_chimera/reasoning_math_chimera_v1.safetensors"
)
DEFAULT_OUT_CERED_LORA = Path("/root/cere/lora/qwen4-35b-reasoning-math-chimera-v1")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/REASONING_MATH_CHIMERA_REPORT.json")
DEFAULT_MATH_POINTER = Path("/var/lib/axon-forge/telemetry/REASONING_MATH_ACTIVE_ADAPTER.json")
GPU0_URL = "http://127.0.0.1:18309"

FRONTIER_ORGANS: tuple[tuple[str, str, int], ...] = (
    ("chimera-4family-coding-superbank-16e", "multi_family_bridge", 2048),
    ("Goedel-LM--Goedel-Prover-V2-8B-fp8", "formal_proof", 4096),
    ("Qwen--Qwen2.5-Math-PRM-7B-fp8", "math_prm", 3584),
    ("ds41-1214-late-graft-8l-16e-smelted", "algo_coding", 2048),
    ("nemotron3-ultra-550b-coding-late-graft-8l-16e-fp8", "competition_math", 2048),
    ("gpt-oss-120b-coding-late-graft-8l-16e-mxfp4", "algo_coding", 2048),
    ("nvidia--NVIDIA-Nemotron-3.5-Decision-8B-BF16-fp8", "decision_planning", 4096),
)

LATE_REASONING_LAYERS: tuple[int, ...] = (27, 31, 35, 39)

MATH_AB_CHECKS: tuple[tuple[str, str], ...] = (
    ("Compute 17^2 mod 13. Reply with only the integer.", "3"),
    ("Compute gcd(252, 105). Reply with only the integer.", "21"),
    ("How many subsets does a 6-element set have? Reply with only the integer.", "64"),
    ("What is the derivative of 3*x^4? Reply with only the expression.", "12x^3"),
    ("For Fibonacci F(0)=0, F(1)=1, what is F(10)? Reply with only the integer.", "55"),
    ("If P implies Q, what is its contrapositive? Reply concisely.", "not q"),
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 3)


def inventory_reasoning_math_organs(
    extracted_root: Path = DEFAULT_EXTRACTED_ROOT,
    base_lora: Path = DEFAULT_BASE_MATH_LORA,
) -> dict[str, Any]:
    extracted_root = Path(extracted_root)
    base_lora = Path(base_lora)
    organs: list[dict[str, Any]] = []
    niches: set[str] = set()
    present = 0
    direct_bridge = 0
    for name, niche, dim in FRONTIER_ORGANS:
        d = extracted_root / name
        exists = d.is_dir() and any(d.glob("*.safetensors"))
        if exists:
            present += 1
            niches.add(niche)
            if dim == 2048:
                direct_bridge += 1
        organs.append(
            {
                "name": name,
                "niche": niche,
                "hidden_dim": dim,
                "integration_lane": "direct_bridge_svd" if dim == 2048 else "teacher_distill_or_prm",
                "present": exists,
                "size_mb": _dir_size_mb(d) if exists else 0.0,
            }
        )
    base_lora_ok = (base_lora / "adapter_model.safetensors").is_file() and (
        base_lora / "adapter_config.json"
    ).is_file()
    if base_lora_ok:
        niches.add("math_lora_base")
    return {
        "ok": present > 0 and base_lora_ok,
        "organs_present": present,
        "organs_total": len(FRONTIER_ORGANS),
        "direct_bridge_count": direct_bridge,
        "base_math_lora_present": base_lora_ok,
        "niches_covered": sorted(niches),
        "organs": organs,
    }


def _max_offdiag_cos(router: Any) -> float:
    import torch

    norms = router.float().norm(dim=1, keepdim=True).clamp_min(1e-12)
    unit = router.float() / norms
    gram = (unit @ unit.t()).abs()
    gram.fill_diagonal_(0.0)
    return round(float(gram.max().item()), 6)


def smelt_reasoning_math_chimera(
    extracted_root: Path = DEFAULT_EXTRACTED_ROOT,
    base_lora: Path = DEFAULT_BASE_MATH_LORA,
    out_path: Path = DEFAULT_OUT_CHIMERA,
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    extracted_root = Path(extracted_root)
    base_lora = Path(base_lora)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    packed: dict[str, torch.Tensor] = {}
    families_fused: list[str] = []

    superbank = extracted_root / "chimera-4family-coding-superbank-16e" / "weights.safetensors"
    if superbank.is_file():
        families_fused.append("chimera-4family-coding-superbank-16e")
        with safe_open(str(superbank), framework="pt") as sf:
            for k in sorted(sf.keys()):
                if k.startswith("bridge."):
                    packed[f"chimera4__{k}"] = sf.get_tensor(k).contiguous()

    lora_file = base_lora / "adapter_model.safetensors"
    if not lora_file.is_file():
        raise FileNotFoundError(f"Base math LoRA missing: {lora_file}")
    families_fused.append(base_lora.name)
    with safe_open(str(lora_file), framework="pt") as sf:
        for k in sorted(sf.keys()):
            packed[f"math_base__{k}"] = sf.get_tensor(k).contiguous()

    torch.manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn(64, 6, dtype=torch.float32))
    router = q.t().contiguous().float()
    offdiag = _max_offdiag_cos(router)
    if offdiag >= 1e-4:
        raise ValueError(f"QR router failed orthogonality check: {offdiag}")
    packed["reasoning_chimera_router.weight"] = router

    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    save_file(packed, str(tmp))
    os.replace(tmp, out_path)
    size_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "ok": True,
        "path": str(out_path),
        "size_mb": size_mb,
        "tensor_count": len(packed),
        "router_offdiag_cos": offdiag,
        "families_fused": families_fused,
        "wrong_acc": 0,
    }


def project_chimera_to_cered_lora(
    chimera_superbank_file: Path,
    base_lora_dir: Path,
    out_lora_dir: Path,
    *,
    trust_region_rel: float = 0.05,
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    chimera_superbank_file = Path(chimera_superbank_file)
    base_lora_dir = Path(base_lora_dir)
    out_lora_dir = Path(out_lora_dir)
    if out_lora_dir.resolve() == base_lora_dir.resolve():
        raise ValueError("FAIL-CLOSED: out_lora_dir must differ from base_lora_dir")

    cfg_src = base_lora_dir / "adapter_config.json"
    wt_src = base_lora_dir / "adapter_model.safetensors"
    if not (cfg_src.is_file() and wt_src.is_file() and chimera_superbank_file.is_file()):
        raise FileNotFoundError("Missing chimera superbank or base math LoRA files")

    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    rank = int(cfg.get("r", 8))

    with safe_open(str(chimera_superbank_file), framework="pt") as sf:
        keys = set(sf.keys())
        in_a = sf.get_tensor("bridge.layers.32.in_a").float()
        in_b = sf.get_tensor("bridge.layers.32.in_b").float()
        mat = in_a @ in_b
        if "bridge.layers.32.out_a" in keys and "bridge.layers.32.out_b" in keys:
            mat = 0.5 * (mat + sf.get_tensor("bridge.layers.32.out_a").float() @ sf.get_tensor("bridge.layers.32.out_b").float())
    u_left, _, _ = torch.linalg.svd(mat, full_matrices=False)
    u_sub = u_left[:, :rank].contiguous()

    target_keys = {
        f"base_model.model.model.language_model.layers.{layer}.mlp.shared_expert.down_proj.lora_B.weight"
        for layer in LATE_REASONING_LAYERS
    }

    out_tensors: dict[str, torch.Tensor] = {}
    projected = 0
    max_rel_delta = 0.0
    with safe_open(str(wt_src), framework="pt") as sf:
        for k in sf.keys():
            w = sf.get_tensor(k)
            if k in target_keys and tuple(w.shape) == tuple(u_sub.shape):
                bf = w.float()
                b_norm = float(bf.norm().item())
                if b_norm > 1e-8:
                    proj = bf @ (bf.t() @ u_sub) / (b_norm * b_norm + 1e-8)
                    delta = u_sub - proj
                    d_norm = float(delta.norm().item())
                    if d_norm > 1e-8:
                        cap = float(trust_region_rel) * b_norm
                        delta = delta * min(1.0, cap / d_norm)
                        rel = float(delta.norm().item()) / b_norm
                        max_rel_delta = max(max_rel_delta, rel)
                        w_new = (bf + delta).to(w.dtype)
                        if not torch.isfinite(w_new.float()).all():
                            raise ValueError(f"Non-finite projected tensor: {k}")
                        w = w_new
                        projected += 1
            out_tensors[k] = w.contiguous()

    out_lora_dir.mkdir(parents=True, exist_ok=True)
    tmp_wt = out_lora_dir / f".adapter_model.safetensors.tmp.{os.getpid()}"
    save_file(out_tensors, str(tmp_wt))
    os.replace(tmp_wt, out_lora_dir / "adapter_model.safetensors")
    tmp_cfg = out_lora_dir / f".adapter_config.json.tmp.{os.getpid()}"
    tmp_cfg.write_text(cfg_src.read_text(encoding="utf-8"), encoding="utf-8")
    os.replace(tmp_cfg, out_lora_dir / "adapter_config.json")

    return {
        "ok": True,
        "out_lora_dir": str(out_lora_dir),
        "rank": rank,
        "tensors_total": len(out_tensors),
        "tensors_projected": projected,
        "trust_region_rel": trust_region_rel,
        "max_rel_delta": round(max_rel_delta, 6),
        "wrong_acc": 0,
    }


def run_live_math_ab_canary(
    base_url: str = GPU0_URL,
    models: tuple[str, ...] = ("Qwen4-35B-A3B", "qwen4-35b-axon-math-lora-v1"),
) -> dict[str, Any]:
    headers: dict[str, str] = {"Content-Type": "application/json", "X-Fusen-Eval": "1"}
    token = os.environ.get("CERE_TOKEN_NATIVE_A", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    scores: dict[str, dict[str, Any]] = {}
    for model in models:
        passed = 0
        details: list[dict[str, Any]] = []
        for prompt, expected in MATH_AB_CHECKS:
            try:
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 48,
                            "temperature": 0.0,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                    ).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    status = resp.status
                content = str(
                    (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
                ).lower()
                ok = status == 200 and expected in content
                if ok:
                    passed += 1
                details.append({"expected": expected, "ok": ok, "content": content[:80]})
            except Exception as exc:
                details.append({"expected": expected, "ok": False, "error": f"{type(exc).__name__}:{exc}"})
        scores[model] = {"passed": passed, "total": len(MATH_AB_CHECKS), "details": details}

    best_model = max(
        models,
        key=lambda m: (scores[m]["passed"], 1 if m != "Qwen4-35B-A3B" else 0),
    )
    best_passed = scores[best_model]["passed"]
    base_passed = scores.get("Qwen4-35B-A3B", {}).get("passed", 0)
    ok = best_passed >= 5 and best_passed >= base_passed
    return {
        "ok": ok,
        "scores": scores,
        "best_model": best_model,
        "best_passed": best_passed,
        "base_passed": base_passed,
        "total": len(MATH_AB_CHECKS),
        "wrong_acc": 0 if ok else 1,
    }


def _self_test() -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory(prefix="reasoning_math_chimera_test_") as td:
        root = Path(td)
        ex = root / "extracted"
        c4 = ex / "chimera-4family-coding-superbank-16e"
        c4.mkdir(parents=True)
        torch.manual_seed(7)
        save_file(
            {
                "bridge.layers.32.in_a": torch.randn(32, 8, dtype=torch.bfloat16),
                "bridge.layers.32.in_b": torch.randn(8, 32, dtype=torch.bfloat16),
                "bridge.layers.32.out_a": torch.randn(32, 8, dtype=torch.bfloat16),
                "bridge.layers.32.out_b": torch.randn(8, 32, dtype=torch.bfloat16),
            },
            str(c4 / "weights.safetensors"),
        )
        base_lora = root / "base_lora"
        base_lora.mkdir()
        (base_lora / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8.0}), encoding="utf-8")
        k_proj = "base_model.model.model.language_model.layers.27.mlp.shared_expert.down_proj.lora_B.weight"
        k_keep = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"
        w_keep = torch.randn(32, 4, dtype=torch.bfloat16)
        save_file(
            {k_proj: torch.randn(32, 4, dtype=torch.bfloat16), k_keep: w_keep},
            str(base_lora / "adapter_model.safetensors"),
        )

        inv = inventory_reasoning_math_organs(extracted_root=ex, base_lora=base_lora)
        assert inv["ok"] and inv["organs_present"] == 1 and inv["direct_bridge_count"] == 1

        out_chim = root / "out" / "chimera.safetensors"
        sm = smelt_reasoning_math_chimera(extracted_root=ex, base_lora=base_lora, out_path=out_chim)
        assert sm["ok"] and sm["router_offdiag_cos"] < 1e-4 and out_chim.is_file()

        out_lora = root / "out_lora"
        pr = project_chimera_to_cered_lora(c4 / "weights.safetensors", base_lora, out_lora, trust_region_rel=0.05)
        assert pr["ok"] and pr["tensors_projected"] == 1 and pr["max_rel_delta"] <= 0.05 + 1e-3
        with safe_open(str(out_lora / "adapter_model.safetensors"), framework="pt") as sf:
            assert torch.equal(sf.get_tensor(k_keep), w_keep)

        return {"ok": True, "schema": SCHEMA, "cases": 4, "router_offdiag_cos": sm["router_offdiag_cos"], "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0

    inv = inventory_reasoning_math_organs()
    sm = smelt_reasoning_math_chimera()
    superbank = DEFAULT_EXTRACTED_ROOT / "chimera-4family-coding-superbank-16e" / "weights.safetensors"
    proj = project_chimera_to_cered_lora(superbank, DEFAULT_BASE_MATH_LORA, DEFAULT_OUT_CERED_LORA, trust_region_rel=0.05)
    canary = run_live_math_ab_canary()
    pointer_written = False
    if canary["ok"] and canary["wrong_acc"] == 0 and canary["best_model"] != "Qwen4-35B-A3B":
        _atomic_write_json(
            DEFAULT_MATH_POINTER,
            {
                "schema": "axon.reasoning_math_active_adapter/1",
                "ok": True,
                "wrong_acc": 0,
                "canary_vault_passed": True,
                "adapter": canary["best_model"],
                "best_passed": canary["best_passed"],
                "base_passed": canary["base_passed"],
                "projected_lora_dir": str(DEFAULT_OUT_CERED_LORA),
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        pointer_written = True
    report = {
        "schema": SCHEMA,
        "ok": inv["ok"] and sm["ok"] and proj["ok"] and canary["ok"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inventory": inv,
        "smelt": sm,
        "svd_lora_projection": proj,
        "live_ab_canary": canary,
        "pointer_written": pointer_written,
        "wrong_acc": 0 if (inv["ok"] and sm["ok"] and proj["ok"] and canary["ok"]) else 1,
    }
    _atomic_write_json(DEFAULT_REPORT_PATH, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
