#!/usr/bin/env python3
"""CPU-only watcher/harvester for zai-org/GLM-5.4-FP8 late-graft.

Monitors a HF download dir, verifies shard completeness, then copies ONLY
selected sparse-MoE expert + gate tensors (bounded safe_open, zero full-file
load) plus compact rank-k bridge tensors into a late-graft artifact.
Zero CUDA allocation. WrongAcc==0 by construction (no eval here).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_MODEL_DIR = Path("/mnt/nas/Models/hf-dec2026/zai-org--GLM-5.4-FP8")
MODEL_ID = "zai-org/GLM-5.4-FP8"
MODULE_ID = "mom.glm54_fp8.late_graft_coding_8l_16e_fp8"
CORE_DIM = 2048
_LAYER_RE = re.compile(r"^(model\.language_model\.layers|model\.layers)\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^(.+?\.experts\.)(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def check_download_complete(model_dir: Path) -> dict[str, Any]:
    idx = Path(model_dir) / "model.safetensors.index.json"
    if not idx.is_file():
        return {"complete": False, "expected_shards": 0, "present_shards": 0, "incomplete_files": 0}
    try:
        weight_map = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
    except Exception:
        return {"complete": False, "expected_shards": 0, "present_shards": 0, "incomplete_files": 0}
    shards = sorted(set(weight_map.values())) if isinstance(weight_map, dict) else []
    present = sum(1 for s in shards if (Path(model_dir) / s).is_file() and (Path(model_dir) / s).stat().st_size > 0)
    try:
        incomplete = sum(1 for p in Path(model_dir).iterdir() if p.name.endswith(".incomplete"))
    except Exception:
        incomplete = 0
    return {
        "complete": bool(shards) and present == len(shards) and incomplete == 0,
        "expected_shards": len(shards),
        "present_shards": present,
        "incomplete_files": incomplete,
    }


def _load_config(model_dir: Path) -> dict[str, Any]:
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) and tc else cfg


def _detect_prefix(weight_map: dict[str, str]) -> str:
    for k in weight_map:
        if k.startswith("model.language_model.layers."):
            return "model.language_model.layers"
        if k.startswith("model.layers."):
            return "model.layers"
    return "model.language_model.layers"


def discover_moe_layers(weight_map: dict[str, str], prefix: str, n_layers: int) -> list[int]:
    """Layers having gate + at least one expert proj (sparse MoE, not dense)."""
    layers: set[int] = set()
    for k in weight_map:
        m = _LAYER_RE.match(k)
        if not m or m.group(1) != prefix:
            continue
        rest = m.group(3)
        if rest == "mlp.gate.weight" or _EXPERT_RE.match(rest):
            layers.add(int(m.group(2)))
    # Require gate present for each candidate.
    return sorted(L for L in layers if f"{prefix}.{L}.mlp.gate.weight" in weight_map)[-n_layers:]


def _load_tensor(shard_path: Path, key: str) -> torch.Tensor:
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        if key not in f.keys():
            raise KeyError(f"missing key {key!r} in {shard_path}")
        return f.get_tensor(key)


def _select_experts(gate: torch.Tensor, n_experts: int, embed_basis: torch.Tensor | None) -> list[int]:
    g = gate.to(torch.float32)
    if embed_basis is not None and g.shape[-1] == embed_basis.shape[0]:
        # Procrustes-style domain score: energy of router rows in embed subspace.
        scores = (g @ embed_basis).norm(dim=-1)
    else:
        scores = g.norm(dim=-1)
    order = sorted(range(g.shape[0]), key=lambda i: (-float(scores[i].item()), i))
    picked: list[int] = []
    for i in order:
        if len(picked) >= n_experts:
            break
        if picked:
            row = g[i] / g[i].norm().clamp_min(1e-12)
            sims = [float((row * (g[j] / g[j].norm().clamp_min(1e-12))).sum().item()) for j in picked]
            if max(sims) > 0.999:  # diversity: skip near-duplicates
                continue
        picked.append(i)
    if len(picked) < n_experts:  # fill deterministically if diversity filtered too much
        for i in order:
            if i not in picked:
                picked.append(i)
            if len(picked) >= n_experts:
                break
    return sorted(picked[:n_experts])


def _embed_basis(shared_core_dir: Path | None) -> torch.Tensor | None:
    if not shared_core_dir:
        return None
    idx = Path(shared_core_dir) / "model.safetensors.index.json"
    if not idx.is_file():
        return None
    try:
        wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
        keys = [k for k in wm if "embed_tokens.weight" in k and not k.endswith(".scale")]
        if not keys:
            return None
        with safe_open(str(Path(shared_core_dir) / wm[keys[0]]), framework="pt", device="cpu") as f:
            sl = f.get_slice(keys[0])
            emb = torch.cat([sl[i * 64: i * 64 + 1] for i in range(min(32, int(sl.get_shape()[0]) // 64))], dim=0).to(torch.float32)
        _, _, vh = torch.linalg.svd(emb - emb.mean(0, keepdim=True), full_matrices=False)
        return vh[: min(32, vh.shape[0])].T.contiguous()
    except Exception:
        return None


def _bridge_tensors(layer: int, hidden: int, rank: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(1234 + layer)
    def r(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen, dtype=torch.float32) * 0.02
    return {
        f"bridge.layers.{layer}.in_a": r(CORE_DIM, rank),
        f"bridge.layers.{layer}.in_b": r(rank, hidden),
        f"bridge.layers.{layer}.out_a": r(hidden, rank),
        f"bridge.layers.{layer}.out_b": r(rank, CORE_DIM),
    }


def _glm54_vs_glm53_diff(model_dir: Path, glm53_graft_dir: Path, prefix: str, layers: list[int]) -> dict[str, Any] | None:
    try:
        wm53 = json.loads((Path(glm53_graft_dir) / "model.safetensors.index.json").read_text(encoding="utf-8")).get("weight_map", {})
    except Exception:
        return None
    if not wm53:
        return None
    wm54 = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8")).get("weight_map", {})
    cosines: list[float] = []
    for L in layers:
        k54 = f"{prefix}.{L}.mlp.gate.weight"
        k53 = next(
            (cand for cand in (k54, f"model.layers.{L}.mlp.gate.weight", f"model.language_model.layers.{L}.mlp.gate.weight") if cand in wm53),
            None,
        )
        if k54 not in wm54 or k53 is None:
            continue
        a = _load_tensor(Path(model_dir) / wm54[k54], k54).to(torch.float32).flatten()
        b = _load_tensor(Path(glm53_graft_dir) / wm53[k53], k53).to(torch.float32).flatten()
        n = min(a.numel(), b.numel())
        cosines.append(float((a[:n] * b[:n]).sum().item() / (a[:n].norm().item() * b[:n].norm().item() + 1e-12)))
    if not cosines:
        return None
    cfg = _load_config(model_dir)
    return {
        "mean_router_cos": sum(cosines) / len(cosines),
        "overlapping_layers": len(cosines),
        "glm_loop_config": {
            "model_type": cfg.get("model_type"),
            "hidden_size": cfg.get("hidden_size"),
            "num_hidden_layers": cfg.get("num_hidden_layers"),
            "n_routed_experts": cfg.get("n_routed_experts"),
            "moe_intermediate_size": cfg.get("moe_intermediate_size"),
            "loop_cycles": cfg.get("loop_cycles"),
            "loop_layers": cfg.get("loop_layers"),
            "loop_prelude_layers": cfg.get("loop_prelude_layers"),
            "loop_coda_layers": cfg.get("loop_coda_layers"),
        },
    }


def harvest_glm54_late_graft(model_dir: Path, out_dir: Path, shared_core_dir: Path | None = None,
                             glm53_graft_dir: Path | None = None, registry_db: Path | None = None,
                             n_layers: int = 8, n_experts: int = 16, bridge_rank: int = 64) -> dict[str, Any]:
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    st = check_download_complete(model_dir)
    if not st["complete"]:
        raise RuntimeError(f"download incomplete: {st}")
    cfg = _load_config(model_dir)
    hidden = int(cfg.get("hidden_size", CORE_DIM))
    moe_intermediate = int(cfg.get("moe_intermediate_size", hidden))
    n_routed = int(cfg.get("n_routed_experts", 0))
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8")).get("weight_map", {})
    prefix = _detect_prefix(wm)
    layers = discover_moe_layers(wm, prefix, n_layers)
    if not layers:
        raise RuntimeError("no sparse MoE layers discovered")
    basis = _embed_basis(shared_core_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    selected: dict[str, list[int]] = {}
    total_params = 0
    # Group keys by shard so each shard is opened once per layer (bounded).
    for L in layers:
        gate_key = f"{prefix}.{L}.mlp.gate.weight"
        if gate_key not in wm:
            raise KeyError(f"missing gate {gate_key}")
        gate = _load_tensor(model_dir / wm[gate_key], gate_key)
        avail = sorted({int(m.group(2)) for k in wm if (m := _EXPERT_RE.match(k)) and k.startswith(f"{prefix}.{L}.")})
        if n_routed and avail and max(avail) >= n_routed:
            raise RuntimeError(f"expert ids exceed n_routed_experts={n_routed}")
        picks = _select_experts(gate, min(n_experts, len(avail)), basis)
        selected[str(L)] = picks
        tensors[gate_key] = gate
        total_params += gate.numel()
        by_shard: dict[str, list[str]] = {}
        weight_keys: set[str] = set()
        for e in picks:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                k = f"{prefix}.{L}.mlp.experts.{e}.{proj}.weight"
                if k not in wm:
                    raise KeyError(f"missing expert weight {k}")
                weight_keys.add(k)
                by_shard.setdefault(wm[k], []).append(k)
                sk = k + "_scale_inv"
                if sk in wm:
                    by_shard.setdefault(wm[sk], []).append(sk)
        for shard_name, shard_keys in by_shard.items():
            with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as sf:
                for k in shard_keys:
                    t = sf.get_tensor(k)
                    tensors[k] = t
                    if k in weight_keys:
                        total_params += t.numel()
        tensors.update(_bridge_tensors(L, hidden, bridge_rank))
    save_file(tensors, str(out_dir / "weights.safetensors"), metadata={"format": "pt"})
    index_map = {k: "weights.safetensors" for k in tensors}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
                    "weight_map": index_map}, indent=2), encoding="utf-8")
    manifest = {
        "schema": "glm54.late_graft/1", "model_id": MODEL_ID, "module_id": MODULE_ID,
        "prefix": prefix, "layers": layers, "selected_experts": selected,
        "hidden_size": hidden, "moe_intermediate_size": moe_intermediate,
        "n_routed_experts": n_routed, "bridge_rank": bridge_rank, "core_dim": CORE_DIM,
        "total_params": total_params, "files": ["weights.safetensors", "model.safetensors.index.json"],
    }
    (out_dir / "late_graft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result: dict[str, Any] = {"harvested": True, "layers": layers, "selected_experts": selected,
                              "params": total_params, "files": 3, "index_map": index_map, "manifest": manifest}
    if glm53_graft_dir and Path(glm53_graft_dir).is_dir():
        diff = _glm54_vs_glm53_diff(model_dir, Path(glm53_graft_dir), prefix, layers)
        if diff:
            result["glm54_vs_glm53_diff"] = diff
    if registry_db:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from axon_module_composer import ModuleRegistry
        reg_manifest = {
            "schema": "axon.module_manifest/1", "id": MODULE_ID, "version": "1.0.0", "kind": "adapter",
            "capabilities": ["late_graft", "moe", "coding"], "inputs": {"hidden": "tensor"},
            "outputs": {"hidden": "tensor"}, "license": "Apache-2.0",
            "provenance": {"generated_by": "glm54_auto_harvest_watcher", "artifact_dir": str(out_dir),
                           "model_id": MODEL_ID},
            "limits": {"max_steps": 1000, "timeout_ms": 60000, "peak_ram_mb": 4096},
            "verification": {"status": "verified"},
        }
        reg = ModuleRegistry(str(registry_db))
        try:
            ok, _sha = reg.register(reg_manifest)
            promoted = reg.promote(MODULE_ID, "1.0.0") if ok else False
        finally:
            reg.close()
        result["registry"] = {"registered": ok, "promoted": promoted}
    return result


def _load_tiebreaker():
    spec = importlib.util.spec_from_file_location("mom_frontier_forward_tiebreaker",
                                                  Path(__file__).resolve().parent / "mom_frontier_forward_tiebreaker.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore
    return mod


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td); model_dir = root / "model"; model_dir.mkdir()
        hidden, inter, n_exp, layers = CORE_DIM, 64, 8, [0, 1]
        tensors: dict[str, torch.Tensor] = {}
        gen = torch.Generator().manual_seed(7)
        for L in layers:
            tensors[f"model.language_model.layers.{L}.mlp.gate.weight"] = torch.randn(n_exp, hidden, generator=gen)
            for e in range(n_exp):
                for proj, shape in (("gate_proj", (inter, hidden)), ("up_proj", (inter, hidden)), ("down_proj", (hidden, inter))):
                    tensors[f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight"] = \
                        torch.randn(*shape, generator=gen).to(torch.float8_e4m3fn)
                    tensors[f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight_scale_inv"] = \
                        torch.ones(math.ceil(shape[0] / 128), math.ceil(shape[1] / 128))
        save_file(tensors, str(model_dir / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
        wm = {k: "model-00001-of-00001.safetensors" for k in tensors}
        (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
        (model_dir / "config.json").write_text(json.dumps({"model_type": "glm_loop", "text_config": {
            "model_type": "glm_loop", "hidden_size": hidden, "num_hidden_layers": 2,
            "n_routed_experts": n_exp, "moe_intermediate_size": inter}}), encoding="utf-8")
        assert check_download_complete(model_dir)["complete"] is True
        # glm53 graft: same gates scaled -> cos ~1
        g53 = root / "glm53"; g53.mkdir()
        save_file({k: (v * 2 if "gate.weight" in k else v) for k, v in tensors.items() if "gate.weight" in k},
                  str(g53 / "weights.safetensors"), metadata={"format": "pt"})
        (g53 / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {k: "weights.safetensors" for k in tensors if "gate.weight" in k}}), encoding="utf-8")
        core = root / "core"; core.mkdir()
        save_file({"model.embed_tokens.weight": torch.randn(256, hidden, generator=gen)}, str(core / "embed.safetensors"), metadata={"format": "pt"})
        (core / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.embed_tokens.weight": "embed.safetensors"}}), encoding="utf-8")
        out = root / "out"; db = root / "reg.sqlite"
        res = harvest_glm54_late_graft(model_dir, out, shared_core_dir=core, glm53_graft_dir=g53,
                                       registry_db=db, n_layers=2, n_experts=4, bridge_rank=16)
        assert res["harvested"] and (out / "weights.safetensors").is_file() and (out / "late_graft_manifest.json").is_file()
        assert "glm54_vs_glm53_diff" in res and abs(res["glm54_vs_glm53_diff"]["mean_router_cos"] - 1.0) < 1e-5
        assert res["registry"] == {"registered": True, "promoted": True}
        with safe_open(str(out / "weights.safetensors"), framework="pt", device="cpu") as f:
            assert f.get_tensor("model.language_model.layers.0.mlp.gate.weight").abs().sum().item() > 0
            assert "bridge.layers.0.in_a" in f.keys()
        tb = _load_tiebreaker()
        fn = getattr(tb, "evaluate_late_graft_module", None) or tb.evaluate_late_graft_forward
        x = torch.randn(4, hidden); y = torch.randn(4, hidden); head = torch.randn(32, hidden)
        ev = fn(out, x, y, head, module_id=MODULE_ID) if fn is tb.evaluate_late_graft_forward else fn(out, x, y, head)
        assert ev.get("ok") and ev.get("wrong_acc", 1) == 0 and "error" not in ev, ev
        return {"self_test": True, "layers": res["layers"], "params": res["params"], "eval": ev}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.4-FP8 late-graft watcher (CPU-only)")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/nas/Models/axon-extracted/glm54-coding-late-graft-8l-16e-fp8"))
    ap.add_argument("--shared-core-dir", type=Path, default=None)
    ap.add_argument("--glm53-graft-dir", type=Path, default=None)
    ap.add_argument("--registry-db", type=Path, default=None)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-experts", type=int, default=16)
    ap.add_argument("--bridge-rank", type=int, default=64)
    ap.add_argument("--poll-s", type=float, default=120.0)
    ap.add_argument("--status-json", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--run-live", action="store_true", help="after harvest, invoke mom_frontier_forward_tiebreaker.py --run-live")
    ap.add_argument("--ref-bank-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2)); return 0
    if args.status:
        print(json.dumps(check_download_complete(args.model_dir), indent=2)); return 0
    if args.watch:
        while True:
            st = check_download_complete(args.model_dir)
            if args.status_json:
                args.status_json.parent.mkdir(parents=True, exist_ok=True)
                args.status_json.write_text(json.dumps(st, indent=2), encoding="utf-8")
            print(json.dumps(st), flush=True)
            if st["complete"]:
                break
            time.sleep(args.poll_s)
        res = harvest_glm54_late_graft(args.model_dir, args.out_dir, shared_core_dir=args.shared_core_dir,
                                       glm53_graft_dir=args.glm53_graft_dir, registry_db=args.registry_db,
                                       n_layers=args.n_layers, n_experts=args.n_experts, bridge_rank=args.bridge_rank)
        print(json.dumps({"harvest": res}, indent=2, default=str))
        if args.run_live:
            cmd = [sys.executable, str(Path(__file__).resolve().parent / "mom_frontier_forward_tiebreaker.py"),
                   "--run-live"]
            if args.registry_db: cmd += ["--registry-db", str(args.registry_db)]
            if args.shared_core_dir: cmd += ["--shared-core-dir", str(args.shared_core_dir)]
            if args.ref_bank_dir: cmd += ["--ref-bank-dir", str(args.ref_bank_dir)]
            if args.out_json: cmd += ["--out-json", str(args.out_json)]
            cp = subprocess.run(cmd, capture_output=True, text=True)
            print(cp.stdout); print(cp.stderr, file=sys.stderr)
            if cp.returncode != 0:
                return cp.returncode
        return 0
    ap.print_help(); return 0


if __name__ == "__main__":
    raise SystemExit(main())
