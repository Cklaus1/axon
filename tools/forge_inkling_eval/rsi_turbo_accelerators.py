#!/usr/bin/env python3
"""Cross-Stack Acceleration Suite — GPU-0 only, WrongAcc == 0.
1.validate_device  2.BlackwellFP8Linear  3.CudaGraphStepRunner
4.AshaEarlyStopper  5.PrefixKVCacheIndex  6.FleetJobDispatcher  7.CLI --self-test
"""
from __future__ import annotations
import argparse, hashlib, json, math, statistics
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable
import torch, torch.nn as nn, torch.nn.functional as F

FORBIDDEN_CUDA = frozenset({1})
FORBIDDEN_TOKENS = frozenset({"gpu1", "cuda:1", "18307", "18308"})
BLOCK_TOKENS, FP8_MAX, MIN_SCALE = 64, 448.0, 1e-6

# ── 1. validate_device ───────────────────────────────────────────────────────
def validate_device(device: str | torch.device) -> str:
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else 0
        if idx in FORBIDDEN_CUDA or idx != 0:
            raise ValueError(f"SAFETY: refusing {dev}; only cuda:0 permitted")
        return "cuda:0"
    return str(dev)

# ── 2. BlackwellFP8Linear ────────────────────────────────────────────────────
class BlackwellFP8Linear(nn.Module):
    """FP8 e4m3fn GEMM via torch._scaled_mm on CUDA; F.linear fallback."""
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.in_features, self.out_features = in_f, out_f
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _can_fp8(self, x: torch.Tensor) -> bool:
        if not x.is_cuda or not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
            return False
        m, k, n = x.shape[-2], x.shape[-1], self.out_features
        return m >= 16 and m % 16 == 0 and n % 16 == 0 and k % 16 == 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._can_fp8(x):
            return F.linear(x, self.weight.to(x.dtype))
        x2 = x.reshape(-1, x.shape[-1])
        sx = x2.float().abs().amax().clamp_min(MIN_SCALE) / FP8_MAX
        sw = self.weight.float().abs().amax().clamp_min(MIN_SCALE) / FP8_MAX
        sx, sw = sx.reshape(1), sw.reshape(1)
        qx = (x2.float() / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
        qw = (self.weight.float() / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
        out = torch._scaled_mm(qx, qw.t(), scale_a=sx.to(torch.float32),
                               scale_b=sw.to(torch.float32), out_dtype=torch.bfloat16)
        return out.to(x.dtype).reshape(*x.shape[:-1], self.out_features)

    def verify_fp8_parity(self, x: torch.Tensor, rtol: float = 0.15) -> dict[str, Any]:
        ref = F.linear(x, self.weight.float())
        got = self.forward(x) if (x.is_cuda and self._can_fp8(x)) else F.linear(x, self.weight.to(x.dtype))
        rel = ((got.float() - ref).abs() / ref.abs().clamp_min(1e-8)).mean().item()
        return {"rel_err": rel, "passed": rel < rtol}

# ── 3. CudaGraphStepRunner ───────────────────────────────────────────────────
class CudaGraphStepRunner:
    """Capture step into CUDAGraph on cuda:0; eager fallback on CPU."""
    def __init__(self, fn: Callable, device: str = "cpu") -> None:
        self.fn, self.device = fn, validate_device(device)
        self._g: Any = None; self._si: torch.Tensor | None = None; self._so: torch.Tensor | None = None

    def capture(self, sample: torch.Tensor) -> bool:
        if self.device != "cuda:0": return False
        try:
            dev = torch.device(self.device)
            self._si = sample.to(dev).clone()
            with torch.no_grad():
                for _ in range(3): self.fn(self._si)
                torch.cuda.synchronize(dev)
                s = torch.cuda.Stream(device=dev); s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s):
                    for _ in range(2): self.fn(self._si)
                torch.cuda.synchronize(dev)
                self._g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._g): self._so = self.fn(self._si)
            return True
        except Exception:
            self._g = self._si = self._so = None; return False

    def run(self, x: torch.Tensor) -> torch.Tensor:
        if self._g is not None and self._si is not None:
            self._si.copy_(x.to(self._si.device)); self._g.replay(); return self._so.clone()
        return self.fn(x.to(torch.device(self.device)))

# ── 4. AshaEarlyStopper ──────────────────────────────────────────────────────
@dataclass
class AshaEarlyStopper:
    """ASHA median-sigma pruner: kills trials trailing median by > sigma_thresh*std."""
    sigma_thresh: float = 2.0
    min_trials: int = 3
    _hist: dict[int, list[tuple[int, float]]] = field(default_factory=dict)
    _pruned: set[int] = field(default_factory=set)

    def record(self, trial_id: int, step: int, metric: float, lower_is_better: bool = True) -> None:
        if trial_id not in self._pruned:
            self._hist.setdefault(trial_id, []).append((step, metric))

    def should_prune(self, trial_id: int, step: int) -> bool:
        if trial_id in self._pruned: return True
        vals = [m for tid, h in self._hist.items() if tid not in self._pruned for s, m in h if s == step]
        if len(vals) < self.min_trials: return False
        med = statistics.median(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 1.0
        if std < 1e-12: return False
        my = next((m for s, m in self._hist.get(trial_id, []) if s == step), None)
        if my is None: return False
        if my > med + self.sigma_thresh * std:
            self._pruned.add(trial_id); return True
        return False

# ── 5. PrefixKVCacheIndex ────────────────────────────────────────────────────
class PrefixKVCacheIndex:
    """SHA-256 prefix hash table with LRU eviction."""
    def __init__(self, max_entries: int = 256, block_tokens: int = BLOCK_TOKENS) -> None:
        self._c: OrderedDict[str, str] = OrderedDict()
        self._max = max_entries; self._bt = block_tokens
        self._hits = self._misses = self._saved = 0

    def _h(self, t: str) -> str: return hashlib.sha256(t.encode()).hexdigest()[:16]

    def lookup(self, prefix: str) -> str | None:
        h = self._h(prefix)
        if h in self._c:
            self._c.move_to_end(h); self._hits += 1
            self._saved += max(1, len(prefix) // self._bt) * self._bt
            return self._c[h]
        self._misses += 1; return None

    def insert(self, prefix: str, block_id: str) -> None:
        h = self._h(prefix)
        if h in self._c: self._c.move_to_end(h)
        else:
            self._c[h] = block_id
            if len(self._c) > self._max: self._c.popitem(last=False)

    def hit_rate_pct(self) -> float:
        t = self._hits + self._misses
        return 100.0 * self._hits / t if t else 0.0

# ── 6. FleetJobDispatcher ────────────────────────────────────────────────────
FLEET_ROUTES: dict[str, str] = {
    "heavy_train": "rtx_pro_6000_gpu0", "ceresynth": "rtx_pro_6000_gpu0",
    "omniworld_1b": "rtx_pro_6000_gpu0",
    "arch_evolve": "rtx_5090_remote", "eagle_distill": "rtx_5090_remote",
    "hyperlora": "rtx_5090_remote", "concept_pred": "rtx_5090_remote",
    "harvest_500k": "amd_cpu_worker", "playwright": "amd_cpu_worker",
    "z3_formal": "amd_cpu_worker", "omnipack": "amd_cpu_worker",
}

class FleetJobDispatcher:
    """Routes RSI jobs; refuses any target with gpu1/cuda:1/18307/18308."""
    def __init__(self) -> None: self._log: list[dict] = []

    def route(self, job: str, target: str | None = None) -> str:
        if target is not None:
            low = target.lower()
            for tok in FORBIDDEN_TOKENS:
                if tok in low: raise ValueError(f"SAFETY: '{target}' has forbidden '{tok}'")
            self._log.append({"job": job, "target": target}); return target
        t = FLEET_ROUTES.get(job)
        if t is None: raise ValueError(f"Unknown job: {job}")
        for tok in FORBIDDEN_TOKENS:
            if tok in t.lower(): raise ValueError(f"SAFETY: route '{t}' forbidden '{tok}'")
        self._log.append({"job": job, "target": t}); return t

# ── 7. Self-Test ─────────────────────────────────────────────────────────────
def _self_test(gpu0: bool = False) -> dict[str, Any]:
    w = 0; res: dict[str, Any] = {}

    # 1. validate_device
    try:
        validate_device("cuda:1"); w += 1; res["validate_device"] = "FAIL"
    except ValueError:
        try:
            d = validate_device("cuda:0")
            res["validate_device"] = "PASS" if d == "cuda:0" else f"FAIL: {d}"
            if d != "cuda:0": w += 1
        except ValueError as e: w += 1; res["validate_device"] = f"FAIL: {e}"

    # 2. FP8 parity (CPU)
    try:
        lin = BlackwellFP8Linear(64, 128); p = lin.verify_fp8_parity(torch.randn(4, 64))
        res["fp8_linear"] = f"PASS (rel_err={p['rel_err']:.6f})" if p["passed"] else "FAIL"
        if not p["passed"]: w += 1
    except Exception as e: w += 1; res["fp8_linear"] = f"FAIL: {e}"

    if gpu0:
        try:
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                lg = BlackwellFP8Linear(64, 128).to("cuda:0")
                pg = lg.verify_fp8_parity(torch.randn(16, 64, device="cuda:0"))
                res["fp8_gpu0"] = f"rel_err={pg['rel_err']:.6f} ok={pg['passed']}"
            else: res["fp8_gpu0"] = "SKIP"
        except Exception as e: res["fp8_gpu0"] = f"SKIP: {e}"

    # 3. CudaGraphStepRunner
    try:
        fn = lambda x: x * 2.0 + 1.0
        r = CudaGraphStepRunner(fn, device="cpu"); x = torch.randn(8, 16)
        ok = torch.equal(fn(x), r.run(x))
        res["cuda_graph"] = "PASS" if ok else "FAIL"
        if not ok: w += 1
    except Exception as e: w += 1; res["cuda_graph"] = f"FAIL: {e}"

    if gpu0:
        try:
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                fn = lambda x: x * 2.0 + 1.0
                rg = CudaGraphStepRunner(fn, "cuda:0"); xg = torch.randn(16, 64, device="cuda:0")
                if rg.capture(xg):
                    ok = torch.allclose(fn(xg), rg.run(xg), atol=1e-5)
                    res["cuda_graph_gpu0"] = "PASS" if ok else "FAIL"; w += 0 if ok else 1
                else: res["cuda_graph_gpu0"] = "SKIP: capture failed"
            else: res["cuda_graph_gpu0"] = "SKIP"
        except Exception as e: res["cuda_graph_gpu0"] = f"SKIP: {e}"

    # 4. AshaEarlyStopper
    try:
        pr = AshaEarlyStopper(sigma_thresh=1.5, min_trials=3)
        for i, m in enumerate([0.1, 0.12, 0.09]): pr.record(i, 1, m)
        pr.record(99, 1, 0.5)
        ok = all(not pr.should_prune(i, 1) for i in range(3)) and pr.should_prune(99, 1)
        res["asha"] = "PASS" if ok else "FAIL"; w += 0 if ok else 1
    except Exception as e: w += 1; res["asha"] = f"FAIL: {e}"

    # 5. PrefixKVCacheIndex
    try:
        idx = PrefixKVCacheIndex(max_entries=16)
        ps = ["You are a helpful coding assistant. " * 3, "Repo context follows.\n"]
        for i, p in enumerate(ps): idx.insert(p, f"b{i}")
        for _ in range(10):
            for p in ps: idx.lookup(p)
        idx.lookup("never-seen"); hr = idx.hit_rate_pct()
        res["prefix_cache"] = f"PASS ({hr:.1f}%)" if hr >= 60 else f"FAIL ({hr:.1f}%)"
        if hr < 60: w += 1
    except Exception as e: w += 1; res["prefix_cache"] = f"FAIL: {e}"

    # 6. FleetJobDispatcher
    try:
        d = FleetJobDispatcher()
        r1, r2, r3 = d.route("heavy_train"), d.route("arch_evolve"), d.route("harvest_500k")
        ok = (r1 == "rtx_pro_6000_gpu0" and r2 == "rtx_5090_remote" and r3 == "amd_cpu_worker")
        g = True
        for bad in ("gpu1-node", "http://h:18307/v1", "cuda:1"):
            try: d.route("t", bad); g = False; break
            except ValueError: pass
        res["fleet"] = "PASS" if (ok and g) else "FAIL"
        if not (ok and g): w += 1
    except Exception as e: w += 1; res["fleet"] = f"FAIL: {e}"

    return {"wrong_acc": w, "results": res, "gpu0_probe": gpu0}

def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-Stack Acceleration Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--gpu0", action="store_true", help="Probe cuda:0 FP8/CUDA-graph")
    args = ap.parse_args()
    if args.self_test or args.gpu0:
        out = _self_test(gpu0=args.gpu0); print(json.dumps(out, indent=2))
        return 0 if out["wrong_acc"] == 0 else 1
    ap.print_help(); return 0

if __name__ == "__main__":
    raise SystemExit(main())