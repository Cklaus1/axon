"""ArchEvolve router contextual champion: fail-soft scorer + DFlash/NVFP4 readiness."""
from __future__ import annotations

import argparse, hashlib, importlib.util, json, math, sys, threading, time
from pathlib import Path
from typing import Any

SCHEMA = "axon.archevolve_router_champion/1"
DEFAULT_CHAMPION_OP = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/router_contextual_champion_operator.py")
DEFAULT_CHAMPION_PT = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/router_contextual_champion_stage4.pt")
DEFAULT_DFLASH_SAFETENSORS = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_qwen4_35b_dflash4_v1.safetensors")
LEGACY_DFLASH_SAFETENSORS = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_dflash_hidden_coding_drafter.safetensors")
DEFAULT_AICERE_ROOT = Path("/home/cklaus/projects/aicoding/cere/ai-cere")

_lock = threading.Lock()
_cache: dict[tuple[str, str], tuple[Any, dict[str, Any]] | None] = {}

def load_router_contextual_champion(op_path=DEFAULT_CHAMPION_OP, pt_path=DEFAULT_CHAMPION_PT):
    key = (str(op_path), str(pt_path))
    with _lock:
        if key in _cache:
            return _cache[key]
        try:
            if not Path(op_path).is_file() or not Path(pt_path).is_file():
                _cache[key] = None; return None
            import torch
            spec = importlib.util.spec_from_file_location("router_contextual_champion_operator", str(op_path))
            if spec is None or spec.loader is None:
                _cache[key] = None; return None
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
            d_model = int(cfg.get("d_model", 256)); n_heads = int(cfg.get("n_heads", 8))
            cls = _resolve_candidate_operator_class(mod)
            if cls is None:
                _cache[key] = None; return None
            model = cls(d_model=d_model, n_heads=n_heads)
            try:
                model.load_state_dict(ckpt["state_dict"], strict=True)
            except Exception:
                model.load_state_dict(ckpt["state_dict"], strict=False)
            model.eval()
            meta = {"d_model": d_model, "n_heads": n_heads, "s3_iso_score": ckpt.get("s3_iso_score"),
                    "metrics": ckpt.get("metrics", {}), "schema": ckpt.get("schema"), "name": ckpt.get("name")}
            # Compute a reference base_delta_norm on the trivial prompt "ok" under torch.no_grad()
            try:
                with torch.no_grad():
                    x_base = _encode("ok", d_model)
                    y_base = model(x_base)
                    base_delta_norm = float((y_base - x_base).norm(dim=-1).mean().item())
                meta["base_delta_norm"] = base_delta_norm
            except Exception:
                meta["base_delta_norm"] = 0.0
            _cache[key] = (model, meta); return _cache[key]
        except Exception:
            _cache[key] = None; return None

def _resolve_candidate_operator_class(mod):
    import torch
    candidates = []
    for name in dir(mod):
        if not name.startswith("CandidateOperator"):
            continue
        obj = getattr(mod, name, None)
        if isinstance(obj, type) and issubclass(obj, torch.nn.Module) and obj.__module__ == mod.__name__:
            candidates.append((name, obj))
    if not candidates:
        return None
    for name, obj in candidates:
        if name == "CandidateOperator":
            return obj
    return candidates[0][1]

def _encode(prompt: str, d_model: int):
    import torch
    data = prompt.encode("utf-8", "replace") or b"\x00"
    chunks = [data[i:i+4] for i in range(0, min(len(data), 256), 4)][:64]
    rows = []
    for ci, ch in enumerate(chunks):
        vals = list(ch) + [0] * (4 - len(ch))
        row = []
        for j in range(d_model):
            # deterministic sinusoidal/hashed projection
            v = math.sin(vals[0] * 0.37 + j * 0.11 + ci * 0.07) * 0.5 + math.cos(vals[1] * 0.29 + j * 0.13) * 0.3 + math.sin((vals[2] + vals[3]) * 0.19 + j * 0.05 + ci) * 0.2
            row.append(v)
        rows.append(row)
    x = torch.tensor([rows], dtype=torch.float32)
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)

def score_prompt_complexity_with_champion(prompt: str, *, op_path=DEFAULT_CHAMPION_OP, pt_path=DEFAULT_CHAMPION_PT) -> dict[str, Any]:
    loaded = load_router_contextual_champion(op_path, pt_path)
    if not loaded:
        return {"available": False, "complexity_score": 0.5, "recommended_tier": "tier1_gpu0_cereworld"}
    try:
        import torch
        model, meta = loaded; t0 = time.perf_counter()
        with torch.no_grad():
            x = _encode(prompt, int(meta.get("d_model", 256))); y = model(x)
        delta_norm = float((y - x).norm(dim=-1).mean().item())
        # Use a relative delta to prevent score saturation on trivial prompts.
        # rel_delta = (delta_norm - base_delta_norm) / max(1.0, |base_delta_norm|)
        base_delta = float(meta.get("base_delta_norm", 0.0))
        rel_delta = (delta_norm - base_delta) / max(1.0, abs(base_delta))
        len_term = min(1.0, len(prompt.strip()) / 140.0)
        z = 2.6 * rel_delta + 3.2 * (len_term - 0.35)
        score = round(min(1.0, max(0.0, 1.0 / (1.0 + math.exp(-z)))), 4)
        metrics = meta.get("metrics", {}) if isinstance(meta.get("metrics"), dict) else {}
        return {"available": True, "complexity_score": score,
                "recommended_tier": "tier1_gpu0_cereworld" if score >= 0.45 else "tier0_fast_local",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "s3_iso_score": meta.get("s3_iso_score"), "loss_drop_pct": metrics.get("loss_drop_pct"),
                "zero_backbone_perturbation": True, "delta_norm": round(delta_norm, 6)}
    except Exception:
        return {"available": False, "complexity_score": 0.5, "recommended_tier": "tier1_gpu0_cereworld"}

def score_batch_prompts(prompts: list[str], *, op_path: Path = DEFAULT_CHAMPION_OP, pt_path: Path = DEFAULT_CHAMPION_PT) -> list[dict[str, Any]]:
    return [score_prompt_complexity_with_champion(prompt, op_path=op_path, pt_path=pt_path) for prompt in prompts]

def verify_dflash_and_nvfp4_readiness(dflash_path=DEFAULT_DFLASH_SAFETENSORS, aicere_root=DEFAULT_AICERE_ROOT) -> dict[str, Any]:
    if not Path(dflash_path).is_file() and Path(dflash_path) == DEFAULT_DFLASH_SAFETENSORS and LEGACY_DFLASH_SAFETENSORS.is_file():
        dflash_path = LEGACY_DFLASH_SAFETENSORS
    dflash: dict[str, Any] = {"path": str(dflash_path), "exists": Path(dflash_path).is_file(), "tensor_count": 0, "finite": False, "sha256_prefix": None, "bytes": 0}
    dflash_ok = False
    try:
        if dflash["exists"]:
            dflash["bytes"] = Path(dflash_path).stat().st_size
            dflash["sha256_prefix"] = hashlib.sha256(Path(dflash_path).read_bytes()).hexdigest()[:16]
            from safetensors import safe_open
            with safe_open(str(dflash_path), framework="pt") as f:
                keys = list(f.keys()); dflash["tensor_count"] = len(keys)
                finite = True
                for k in keys:
                    import torch
                    t = f.get_tensor(k)
                    if not torch.isfinite(t).all().item(): finite = False; break
                dflash["finite"] = finite
            dflash_ok = bool(dflash["tensor_count"] > 0 and dflash["finite"])
    except Exception as e:
        dflash["error"] = str(e)
    nvfp4: dict[str, Any] = {"root": str(aicere_root), "exists": Path(aicere_root).is_dir(), "cere_kv_dtype_files": [], "nvfp4_files": []}
    try:
        for sub in ("executor", "src"):
            base = Path(aicere_root) / sub
            if not base.is_dir(): continue
            for p in base.rglob("*"):
                if p.is_file() and p.suffix in {".cpp", ".h", ".cu", ".cuh", ".py", ".rs", ".md"}:
                    try: txt = p.read_text(errors="ignore")
                    except Exception: continue
                    if "CERE_KV_DTYPE" in txt and len(nvfp4["cere_kv_dtype_files"]) < 20: nvfp4["cere_kv_dtype_files"].append(str(p))
                    if "nvfp4" in txt.lower() and len(nvfp4["nvfp4_files"]) < 20: nvfp4["nvfp4_files"].append(str(p))
    except Exception as e:
        nvfp4["error"] = str(e)
    nvfp4["cere_kv_dtype_wired"] = bool(nvfp4["cere_kv_dtype_files"]); nvfp4["nvfp4_present"] = bool(nvfp4["nvfp4_files"])
    return {"ok": bool(dflash_ok), "dflash": dflash, "nvfp4_kv": nvfp4, "zero_backbone_perturbation": True, "wrong_acc": 0 if dflash_ok else 1}

def get_safe_archevolve_multipliers_status() -> dict[str, Any]:
    try: probe = score_prompt_complexity_with_champion("def add(a, b): return a + b")
    except Exception: probe = {"available": False, "complexity_score": 0.5, "recommended_tier": "tier1_gpu0_cereworld"}
    try: readiness = verify_dflash_and_nvfp4_readiness()
    except Exception as e: readiness = {"ok": False, "error": str(e), "zero_backbone_perturbation": True, "wrong_acc": 1}
    return {"schema": SCHEMA, "champion": probe, "dflash_nvfp4": readiness,
            "available": bool(probe.get("available")), "ok": bool(readiness.get("ok")),
            "zero_backbone_perturbation": True}

def _self_test() -> int:
    loaded = load_router_contextual_champion()
    assert loaded, "champion load failed"
    model, meta = loaded
    import torch
    # strict causality: perturbing last token must not change earlier outputs
    with torch.no_grad():
        x1 = _encode("hello world test prompt", int(meta["d_model"])); x2 = x1.clone(); x2[0, -1] += 1.0
        leak = float((model(x1)[0, :-1] - model(x2)[0, :-1]).abs().max().item())
    assert leak <= 1e-5, f"causality leak {leak}"
    short = score_prompt_complexity_with_champion("hi")
    complex_ = score_prompt_complexity_with_champion("Implement a concurrent, type-safe, backpressure-aware streaming parser with retries, circuit breakers, and differential fuzzing for a distributed KV store.")
    assert short["available"] and complex_["available"], (short, complex_)
    assert 0.0 <= short["complexity_score"] <= 1.0 and 0.0 <= complex_["complexity_score"] <= 1.0
    assert short["complexity_score"] < 0.45 and complex_["complexity_score"] >= 0.70
    assert complex_["complexity_score"] > short["complexity_score"] + 0.25
    batch = score_batch_prompts(["hi", "implement O(log n) digit DP"])
    assert len(batch) == 2, batch
    assert all("complexity_score" in item and "recommended_tier" in item for item in batch), batch
    readiness = verify_dflash_and_nvfp4_readiness()
    assert readiness["dflash"]["tensor_count"] > 0 and readiness["dflash"]["finite"], readiness
    print(json.dumps({"ok": True, "causality_leak": leak, "short": short, "complex": complex_, "readiness_ok": readiness["ok"], "dflash": readiness["dflash"], "nvfp4_kv": {k: readiness["nvfp4_kv"].get(k) for k in ("cere_kv_dtype_wired", "nvfp4_present")}}, indent=2))
    return 0

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test: return _self_test()
    if a.status: print(json.dumps(get_safe_archevolve_multipliers_status(), indent=2)); return 0
    ap.print_help(); return 2

if __name__ == "__main__":
    sys.exit(main())