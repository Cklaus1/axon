#!/usr/bin/env python3
"""TrainBench — Unified Training Speed, Sample-Efficiency & Regression Benchmark for Axon/CERE RSI.

Completes the RSI Benchmark Trinity alongside CompileBench (compilation/runtime) and
HarnessBench (agentic coding/inference):

  Track A — Frozen-Base LoRA (`agent_lora_train.py` on CERE Qwen3.8-Flash-Next NVFP4/MXFP8/PLE):
      Measures median/peak `tokens_per_s`, `wall_s_per_epoch`, `initial_val_loss -> best_val_loss`,
      `peak_vram_mib`, `host_stash_max_gib`, CERE `-v50` `inspect_ok`, and live A/B/C recall/pass@1.

  Track B — From-Scratch Small Models (Draft / Speculator / Local Verifier LMs):
      Benchmarks `vanilla-adamw` vs `nanogpt-speedrun-muon-wsd` (ReLU^2, QK-Norm, RoPE, U-Net skips,
      Value Embeddings, Logit Soft-Cap, Zero-Init, Muon NS5, WSD, Cautious WD, + optional Liger-Kernel)
      on a fixed Axon Python/Rust code stream, reporting `tokens_per_s`, `val_loss`, `val_bpb`,
      and `speedup_vs_vanilla`.

  Frozen Baseline & Fail-Closed Regression Gates:
      - Frozen baseline: `/var/lib/axon-forge/telemetry/trainbench_baseline.json` (NEVER overwritten
        unless `--force-overwrite-baseline` is explicitly passed).
      - Append-only ledger: `/var/lib/axon-forge/telemetry/trainbench_history.jsonl`
      - Markdown report: `/var/lib/axon-forge/telemetry/TRAINBENCH_REPORT.md`
      - Fails closed if throughput drops > 5%, `best_val_loss` regresses > +0.02, VRAM breaches cap,
        `inspect_ok` is False, or `wrong_acc != 0`.

STRICT SAFETY: GPU 0 ONLY (via `gpu_queue.py`). Unconditionally refuses GPU 1 (`cere-t4` / `:18307`).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as axon_sm  # noqa: E402
import nanogpt_speedrun_arch as ng_arch  # noqa: E402
import trainbench_telemetry as tb_telem  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_BASELINE_PATH = DEFAULT_TELEMETRY_DIR / "trainbench_baseline.json"
DEFAULT_TRACK_B_BASELINE_PATH = DEFAULT_TELEMETRY_DIR / "trainbench_track_b_baseline.json"
DEFAULT_HISTORY_PATH = DEFAULT_TELEMETRY_DIR / "trainbench_history.jsonl"
DEFAULT_REPORT_MD = DEFAULT_TELEMETRY_DIR / "TRAINBENCH_REPORT.md"
DEFAULT_REPORT_JSON = DEFAULT_TELEMETRY_DIR / "TRAINBENCH_REPORT.json"
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
AGENT_LORA_VENV_PY = Path("/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python")
AGENT_LORA_TRAIN_PY = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research/agent_lora_train.py")
FORBIDDEN_GPU1_TOKENS = ("cere-t4", "prod-t4", "gpu1", ":18307")

# Standardized Track B model size profiles (from CI smoke to canonical modded-nanogpt 124M)
TRACK_B_PROFILES: dict[str, dict[str, int]] = {
    "smoke": {"n_layer": 4, "n_head": 4, "n_embd": 128, "seq_len": 128, "vocab_size": 256, "batch_size": 8, "steps": 30},
    "gpu-sweetspot-50m": {"n_layer": 12, "n_head": 8, "n_embd": 512, "seq_len": 2048, "vocab_size": 32768, "batch_size": 4, "steps": 150},
    "gpt2-124m": {"n_layer": 12, "n_head": 12, "n_embd": 768, "seq_len": 2048, "vocab_size": 50304, "batch_size": 4, "steps": 200},
}

# Industry-standard training peer registry (Track A2 dense LoRA & Track B small-model speedrun)
INDUSTRY_PEERS: tuple[dict[str, Any], ...] = (
    {
        "id": "cere_agent_lora",
        "track": "Track A1 (Qwen3.8 NVFP4 LoRA)",
        "packages": ("torch", "transformers", "fla"),
        "role": "Flagship production trainer (native NVFP4/MXFP8/PLE + cered -v50 parity)",
        "install_hint": "built-in (ai-cere/scripts/research/agent_lora_train.py)",
    },
    {
        "id": "hf_peft",
        "track": "Track A2 (Standard Dense LoRA)",
        "packages": ("torch", "transformers", "peft"),
        "role": "HuggingFace PEFT eager baseline floor",
        "install_hint": "pip install peft transformers",
    },
    {
        "id": "trl_liger",
        "track": "Track A2 (Standard Dense LoRA)",
        "packages": ("trl", "liger_kernel"),
        "role": "HF TRL (SFT/DPO/GRPO) + Liger-Kernel fused Triton kernels",
        "install_hint": "pip install trl liger-kernel",
    },
    {
        "id": "unsloth",
        "track": "Track A2 (Standard Dense LoRA)",
        "packages": ("unsloth",),
        "role": "Single-GPU speed leader (custom Triton/CUDA LoRA/QLoRA/GRPO kernels)",
        "install_hint": "pip install unsloth",
    },
    {
        "id": "torchtune",
        "track": "Track A2 (Standard Dense LoRA)",
        "packages": ("torchtune",),
        "role": "PyTorch-native torch.compile LoRA/SFT reference",
        "install_hint": "pip install torchtune",
    },
    {
        "id": "nanogpt_vanilla",
        "track": "Track B (From-Scratch Small LM)",
        "packages": ("torch",),
        "role": "Karpathy GPT-2 vanilla baseline (GELU, learned pos emb, AdamW + Cosine)",
        "install_hint": "built-in (nanogpt_speedrun_arch.py vanilla)",
    },
    {
        "id": "pytorch_modern_adamw",
        "track": "Track B (From-Scratch Small LM)",
        "packages": ("torch",),
        "role": "Modernized Transformer baseline (RoPE + QK-Norm + AdamW + Cosine)",
        "install_hint": "built-in (nanogpt_speedrun_arch.py rope+qk_norm)",
    },
    {
        "id": "modded_nanogpt_sota",
        "track": "Track B (From-Scratch Small LM)",
        "packages": ("torch",),
        "role": "modded-nanogpt SOTA recipe (ReLU^2, QK-Norm, RoPE, U-Net, VE, SoftCap, Muon+WSD+CautiousWD)",
        "install_hint": "built-in (nanogpt_speedrun_arch.py nanogpt-speedrun)",
    },
    {
        "id": "axon_train_smallmodel",
        "track": "Track B (From-Scratch Small LM)",
        "packages": ("torch",),
        "role": "Axon flagship scratch trainer (Flash SDPA, precomputed RoPE, low-rank VE, tied emb, chunked CE, Batched Polar Express NorMuon+WSD, safetensors export)",
        "install_hint": "built-in (axon_train_smallmodel.py)",
    },
)


def probe_industry_peers() -> list[dict[str, Any]]:
    """Auto-detect which industry training peer backends are installed in the current Python env."""
    import importlib.util

    rows: list[dict[str, Any]] = []
    for peer in INDUSTRY_PEERS:
        missing = [p for p in peer["packages"] if importlib.util.find_spec(p) is None]
        rows.append({
            "id": peer["id"],
            "track": peer["track"],
            "installed": len(missing) == 0,
            "missing_packages": missing,
            "role": peer["role"],
            "install_hint": peer["install_hint"],
        })
    return rows


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _assert_gpu0_only(target: str) -> None:
    low = target.lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"TrainBench refuses GPU 1 reference: {target}")


def extract_track_a_metrics(
    run_dir: Path,
    *,
    label: str = "",
    pilot_report_path: Path | None = None,
    epoch_tokens: int | None = None,
    check_inspect: bool = True,
) -> dict[str, Any]:
    """Parse exact Track A (Frozen-Base LoRA) metrics from `run_dir/train.jsonl`."""
    _assert_gpu0_only(str(run_dir))
    log_path = run_dir / "train.jsonl"
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing train.jsonl in {run_dir}")

    header: dict[str, Any] = {}
    train_meta: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    micros: list[dict[str, Any]] = []
    vals: list[dict[str, Any]] = []
    saves: list[dict[str, Any]] = []
    end_rec: dict[str, Any] = {}

    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        k = r.get("kind")
        if k == "header":
            header = r
        elif k == "train":
            train_meta = r
        elif k == "step":
            steps.append(r)
        elif k == "micro":
            micros.append(r)
        elif k == "val":
            vals.append(r)
        elif k == "save":
            saves.append(r)
        elif k == "end":
            end_rec = r

    tps_list = [float(s["tokens_per_s"]) for s in steps if isinstance(s.get("tokens_per_s"), (int, float))]
    wall_list = [float(s["wall_s"]) for s in steps if isinstance(s.get("wall_s"), (int, float))]
    total_tokens = sum(int(s.get("tokens") or 0) for s in steps)
    total_loss_tokens = sum(int(s.get("loss_tokens") or 0) for s in steps)
    total_wall_s = round(sum(wall_list), 2)

    median_tps = round(statistics.median(tps_list), 2) if tps_list else 0.0
    max_tps = round(max(tps_list), 2) if tps_list else 0.0
    mean_step_s = round(statistics.mean(wall_list), 2) if wall_list else 0.0

    # Estimate epoch tokens from train_meta plan_tokens / epochs if not passed
    opts = train_meta.get("opts") or {}
    planned_epochs = max(1, int(opts.get("epochs") or 1))
    est_epoch_tokens = epoch_tokens or (
        int(train_meta["plan_tokens"]) // planned_epochs if train_meta.get("plan_tokens") else 0
    )
    epochs_done = round(total_tokens / est_epoch_tokens, 3) if est_epoch_tokens > 0 else 0.0
    wall_s_per_epoch = round(est_epoch_tokens / median_tps, 1) if (est_epoch_tokens > 0 and median_tps > 0) else None

    vram_peaks = [
        int((m.get("phase_peak_alloc_mib") or {}).get("head") or m.get("peak_alloc_mib") or 0)
        for m in micros
    ]
    peak_vram_mib = max(vram_peaks) if vram_peaks else int(header.get("gpu_alloc_after_load_mib") or 0)
    vram_cap_mib = int(header.get("allocator_cap_mib") or 85474)
    stash_max_gib = round(max((float(m.get("stash_gib") or 0.0) for m in micros), default=0.0), 3)

    val_losses = [float(v["val_loss"]) for v in vals if isinstance(v.get("val_loss"), (int, float))]
    init_val = val_losses[0] if val_losses else None
    best_val = min(val_losses) if val_losses else None
    final_val = val_losses[-1] if val_losses else None

    # Latest checkpoint dir
    ckpt_dir: Path | None = None
    if end_rec.get("adapter"):
        ckpt_dir = Path(end_rec["adapter"])
    elif saves:
        ckpt_dir = Path(saves[-1]["dir"])
    else:
        step_dirs = sorted(run_dir.glob("step-*"))
        if step_dirs:
            ckpt_dir = step_dirs[-1]

    inspect_ok: bool | None = None
    if check_inspect and ckpt_dir is not None and ckpt_dir.is_dir() and AGENT_LORA_VENV_PY.is_file():
        proc = subprocess.run(
            [str(AGENT_LORA_VENV_PY), str(AGENT_LORA_TRAIN_PY), "inspect", str(ckpt_dir)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        inspect_ok = proc.returncode == 0

    pilot_summary: dict[str, Any] = {}
    if pilot_report_path is not None and pilot_report_path.is_file():
        try:
            pr = json.loads(pilot_report_path.read_text(encoding="utf-8"))
            zt = (pr.get("zero_tool") or {}).get("repo_lora") or {}
            ac = (pr.get("agentic_abc") or {}).get("arm_c_repo_lora_auto_anchor") or {}
            pilot_summary = {
                "zero_tool_pass_at_1": zt.get("pass_at_1"),
                "zero_tool_keyword_recall": zt.get("avg_keyword_recall"),
                "agentic_arm_c_pass_at_1": ac.get("pass_at_1"),
                "agentic_arm_c_avg_turns": ac.get("avg_turns"),
                "wrong_acc": int(ac.get("wrong_acc") or 0),
                "promote_repo_lora": bool((pr.get("verdict") or {}).get("promote_repo_lora")),
            }
        except (OSError, ValueError):
            pass

    return {
        "track": "track_a_lora",
        "label": label or run_dir.name,
        "run_dir": str(run_dir),
        "ts_et": _now_et(),
        "steps_completed": len(steps),
        "steps_planned": int(train_meta.get("steps") or len(steps)),
        "epochs_completed": epochs_done,
        "total_tokens": total_tokens,
        "total_loss_tokens": total_loss_tokens,
        "train_wall_s": total_wall_s,
        "model_load_s": float(header.get("load_s") or 0.0),
        "median_tokens_per_s": median_tps,
        "max_tokens_per_s": max_tps,
        "mean_step_s": mean_step_s,
        "wall_s_per_epoch": wall_s_per_epoch,
        "initial_train_loss": float(steps[0]["loss"]) if steps and steps[0].get("loss") is not None else None,
        "final_train_loss": float(steps[-1]["loss"]) if steps and steps[-1].get("loss") is not None else None,
        "initial_val_loss": init_val,
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "peak_vram_mib": peak_vram_mib,
        "vram_cap_mib": vram_cap_mib,
        "host_stash_max_gib": stash_max_gib,
        "optim": opts.get("optim", "adamw"),
        "schedule": opts.get("schedule", "cosine"),
        "attn": header.get("attn", "sdpa"),
        "hc": header.get("hc", "eager"),
        "offload": opts.get("offload", "host"),
        "no_ckpt": header.get("no_ckpt", []),
        "doc_mask_eos": opts.get("doc_mask_eos"),
        "inspect_ok": inspect_ok,
        "wrong_acc": int(pilot_summary.get("wrong_acc", 0)),
        "pilot": pilot_summary,
    }


def _load_axon_byte_stream(repo_root: Path = DEFAULT_AXON_REPO, max_bytes: int = 120_000) -> bytes:
    """Deterministic byte corpus from Axon source files for Track B small-model speedrun benchmarking."""
    chunks: list[bytes] = []
    total = 0
    src_dir = repo_root / "tools" / "forge_inkling_eval"
    files = sorted(src_dir.glob("*.py")) if src_dir.is_dir() else []
    for fp in files:
        try:
            b = fp.read_bytes()
        except OSError:
            continue
        chunks.append(b)
        total += len(b)
        if total >= max_bytes:
            break
    data = b"\n".join(chunks)[:max_bytes]
    if len(data) < 2048:
        data = (b"def axon_rsi_kernel(x):\n    return x * x + 1\n" * 200)[:max_bytes]
    return data


def run_track_b_scratch_benchmark(
    *,
    repo_root: Path = DEFAULT_AXON_REPO,
    profile: str = "smoke",
    steps: int | None = None,
    batch_size: int | None = None,
    seq_len: int | None = None,
    n_layer: int | None = None,
    n_head: int | None = None,
    n_embd: int | None = None,
    vocab_size: int | None = None,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Track B (From-Scratch Small LM): Vanilla nanoGPT vs Modern RoPE+QK-Norm AdamW vs modded-nanogpt Muon+WSD."""
    _assert_gpu0_only(device)
    import torch

    if profile not in TRACK_B_PROFILES:
        raise ValueError(f"Unknown Track B profile {profile!r}; expected one of {sorted(TRACK_B_PROFILES)}")
    prof = TRACK_B_PROFILES[profile]
    steps = int(steps if steps is not None else prof["steps"])
    batch_size = int(batch_size if batch_size is not None else prof["batch_size"])
    seq_len = int(seq_len if seq_len is not None else prof["seq_len"])
    n_layer = int(n_layer if n_layer is not None else prof["n_layer"])
    n_head = int(n_head if n_head is not None else prof["n_head"])
    n_embd = int(n_embd if n_embd is not None else prof["n_embd"])
    vocab_size = int(vocab_size if vocab_size is not None else prof["vocab_size"])

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index not in (None, 0):
        raise ValueError(f"TrainBench Track B strictly allows GPU 0 only, got {device}")

    raw = _load_axon_byte_stream(repo_root=repo_root)
    split = int(len(raw) * 0.90)
    train_t = torch.tensor([b % vocab_size for b in raw[:split]], dtype=torch.long, device=dev)
    val_t = torch.tensor([b % vocab_size for b in raw[split:]], dtype=torch.long, device=dev)

    # Check if liger_kernel is available in this environment
    try:
        import importlib.util
        has_liger = importlib.util.find_spec("liger_kernel") is not None
    except Exception:
        has_liger = False

    def _batch(buf: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = max(1, buf.numel() - seq_len - 1)
        idx = torch.randint(0, max_start, (batch_size,), generator=g)
        x = torch.stack([buf[i : i + seq_len] for i in idx])
        y = torch.stack([buf[i + 1 : i + 1 + seq_len] for i in idx])
        return x, y

    # Polar Express 5-step polynomial schedule (ICLR 2026, NoahAmsel et al.): precomputed d=5
    # quintic coefficients for unit target spectrum, best-tuned \ell = 1e-3 composition.
    _POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
        (8.28721201814563 / 1.01, -23.595886519098837 / 1.01**3, 17.300387312530933 / 1.01**5),
        (4.107059111542203 / 1.01, -2.9478499167379106 / 1.01**3, 0.5448431082926601 / 1.01**5),
        (3.9486908534822946 / 1.01, -2.908902115962949 / 1.01**3, 0.5518191394370137 / 1.01**5),
        (3.3184196573706015 / 1.01, -2.488488024314874 / 1.01**3, 0.51004894012372 / 1.01**5),
        (2.300652019954817 / 1.01, -1.6689039845747493 / 1.01**3, 0.4188073119525673 / 1.01**5),
    )

    def _polar_express_ns5_eager(G: torch.Tensor) -> torch.Tensor:
        """Polar Express 5-step orthogonalization (a, b, c quintic coefficients per step)."""
        # Reference: The Polar Express, ICLR 2026 (arXiv:2505.16932v5); quintic coefficients for
        # unit target spectrum, \ell = 1e-3 composition (see _POLAR_EXPRESS_COEFFS above).
        X = G.bfloat16() if G.device.type == "cuda" else G.float()
        tr = X.shape[0] > X.shape[1]
        if tr:
            X = X.T
        X = X / (X.norm() * 1.01 + 1e-7)  # numerical stability factor from Section 3.4
        for a, b, c in _POLAR_EXPRESS_COEFFS:
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        return (X.T if tr else X).to(G.dtype)

    def _polar_express_ns5_batched_eager(G: torch.Tensor) -> torch.Tensor:
        """Batched 3D Polar Express 5-step orthogonalization (`[N, M, K]` -> `[N, M, K]`) via `torch.bmm`."""
        X = G.bfloat16() if G.device.type == "cuda" else G.float()
        tr = X.shape[-2] > X.shape[-1]
        if tr:
            X = X.transpose(-2, -1).contiguous()
        norms = X.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1) * 1.01 + 1e-7
        X = X / norms
        for a, b, c in _POLAR_EXPRESS_COEFFS:
            A = torch.bmm(X, X.transpose(-2, -1))
            B = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
        return (X.transpose(-2, -1) if tr else X).to(G.dtype)

    if dev.type == "cuda":
        try:
            _polar_express_ns5 = torch.compile(_polar_express_ns5_eager, dynamic=True)
            _polar_express_ns5_batched = torch.compile(_polar_express_ns5_batched_eager, dynamic=True)
        except Exception:
            _polar_express_ns5 = _polar_express_ns5_eager
            _polar_express_ns5_batched = _polar_express_ns5_batched_eager
    else:
        _polar_express_ns5 = _polar_express_ns5_eager
        _polar_express_ns5_batched = _polar_express_ns5_batched_eager

    # Back-compat alias kept so any external callers still resolve.
    _zeropower_ns5 = _polar_express_ns5

    def _run_variant(name: str, cfg: ng_arch.NanoGPTSpeedrunConfig, use_muon_wsd: bool) -> dict[str, Any]:
        torch.manual_seed(seed)
        raw_model = ng_arch.build_speedrun_model(cfg, training_mode="scratch_draft").to(dev)
        n_params = sum(p.numel() for p in raw_model.parameters())
        if dev.type == "cuda":
            try:
                model = torch.compile(raw_model)
            except Exception:
                model = raw_model
        else:
            model = raw_model
        mat_params = [p for p in raw_model.parameters() if p.ndim == 2 and min(p.shape) >= 2 and p.shape[0] != vocab_size]
        other_params = [p for p in raw_model.parameters() if not (p.ndim == 2 and min(p.shape) >= 2 and p.shape[0] != vocab_size)]
        # Group equal-shaped 2D weight matrices so Polar Express runs in 3-4 batched bmm calls instead of 60 loops
        shape_groups: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
        for p in mat_params:
            shape_groups.setdefault((p.shape[0], p.shape[1]), []).append(p)
        if use_muon_wsd:
            opt_other = torch.optim.AdamW(other_params, lr=8e-3, weight_decay=0.0)
            mom_groups: dict[tuple[int, int], torch.Tensor] = {
                sh: torch.zeros((len(ps), sh[0], sh[1]), device=dev, dtype=ps[0].dtype)
                for sh, ps in shape_groups.items()
            }
            sec_groups: dict[tuple[int, int], torch.Tensor] = {
                sh: torch.zeros((len(ps), sh[0], 1), device=dev, dtype=ps[0].dtype)
                for sh, ps in shape_groups.items()
            }
        else:
            opt_all = torch.optim.AdamW(raw_model.parameters(), lr=3e-3, weight_decay=0.01)

        g_tr = torch.Generator(device="cpu").manual_seed(seed)
        g_va = torch.Generator(device="cpu").manual_seed(seed + 999)

        def _eval_val() -> float:
            model.eval()
            losses: list[float] = []
            with torch.no_grad():
                for _ in range(4):
                    vx, vy = _batch(val_t, g_va)
                    _, vl = model(vx, vy)
                    losses.append(float(vl.detach()))
            model.train()
            return round(sum(losses) / len(losses), 5)

        init_val = _eval_val()
        best_val = init_val
        tgt_val = float(axon_sm.SMALLMODEL_PRESETS.get(profile, {}).get("target_val_loss", 2.5))
        time_to_target_s: float | None = 0.0 if init_val <= tgt_val else None
        eval_interval = max(1, steps // 4)
        trace_path = tb_telem.DEFAULT_TRACES_DIR / f"track_b_{profile}_{name}.jsonl"
        if trace_path.is_file():
            trace_path.unlink()
        tracker = tb_telem.NanoGPTTelemetryTracker(
            trace_path, peer=name, run_id=f"{profile}_{device}", active_params=float(n_params), device=device
        )
        t0 = time.perf_counter()
        if dev.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.cuda.reset_peak_memory_stats(dev)

        amp_ctx = (
            (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
            if dev.type == "cuda"
            else contextlib.nullcontext
        )
        tokens_seen = 0
        for s in range(steps):
            tracker.begin_step()
            with tracker.phase("data"):
                x, y = _batch(train_t, g_tr)
            with tracker.phase("forward"):
                with amp_ctx():
                    _, loss = model(x, y)
            with tracker.phase("backward"):
                loss.backward()
            tokens_seen += batch_size * seq_len
            step_lr = 3e-3
            with tracker.phase("optimizer"):
                if use_muon_wsd:
                    decay_start = max(1, int(steps * 0.75))
                    scale = 1.0 if s < decay_start else max(0.1, 1.0 - (s - decay_start + 1) / max(1, steps - decay_start))
                    lr_m = 0.04 * scale
                    step_lr = lr_m
                    for g_opt in opt_other.param_groups:
                        g_opt["lr"] = 8e-3 * scale
                    with torch.no_grad():
                        for sh, ps in shape_groups.items():
                            active = [(idx, p) for idx, p in enumerate(ps) if p.grad is not None]
                            if not active:
                                continue
                            if len(active) == len(ps):
                                grads = torch.stack([p.grad for p in ps], dim=0)
                                mb = mom_groups[sh]
                                mb.lerp_(grads, 0.05)
                                upds = _polar_express_ns5_batched(grads.lerp(mb, 0.95))
                                vt = sec_groups[sh]
                                row_sq = (upds * upds).mean(dim=2, keepdim=True)
                                vt.lerp_(row_sq, 0.05)
                                pre_norm = upds.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
                                upds = upds / (vt.sqrt() + 1e-10)
                                post_norm = upds.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-10)
                                upds = upds * (pre_norm / post_norm) * math.sqrt(max(1.0, sh[0] / max(1, sh[1])))
                                for idx, p in enumerate(ps):
                                    u = upds[idx]
                                    mask = (u * p > 0).to(p.dtype)
                                    p.addcmul_(p, mask, value=-lr_m * 0.01)
                                    p.add_(u, alpha=-lr_m)
                                    p.grad = None
                            else:
                                for idx, p in active:
                                    mb = mom_groups[sh][idx]
                                    mb.lerp_(p.grad, 0.05)
                                    upd = _polar_express_ns5(p.grad.lerp(mb, 0.95))
                                    vt = sec_groups[sh][idx]
                                    vt.lerp_((upd * upd).mean(dim=1, keepdim=True), 0.05)
                                    pre_norm = upd.norm()
                                    upd = upd / (vt.sqrt() + 1e-10)
                                    upd = upd * (pre_norm / upd.norm().clamp_min(1e-10)) * math.sqrt(max(1.0, sh[0] / max(1, sh[1])))
                                    mask = (upd * p > 0).to(p.dtype)
                                    p.addcmul_(p, mask, value=-lr_m * 0.01)
                                    p.add_(upd, alpha=-lr_m)
                                    p.grad = None
                    opt_other.step()
                    opt_other.zero_grad(set_to_none=True)
                else:
                    opt_all.step()
                    opt_all.zero_grad(set_to_none=True)
            tracker.end_step(
                step=s + 1,
                real_tokens=batch_size * seq_len,
                train_loss=float(loss.detach()),
                lr=step_lr,
            )
            step_num = s + 1
            if step_num % eval_interval == 0 and step_num < steps:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                cur_val = _eval_val()
                if cur_val < best_val:
                    best_val = cur_val
                if time_to_target_s is None and cur_val <= tgt_val:
                    time_to_target_s = round(time.perf_counter() - t0, 3)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall_s = round(time.perf_counter() - t0, 3)
        final_val = _eval_val()
        if final_val < best_val:
            best_val = final_val
        if time_to_target_s is None and final_val <= tgt_val:
            time_to_target_s = wall_s
        val_bpb = round(final_val / math.log(2.0), 4)
        peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
        trace_summary = tb_telem.summarize_trace(trace_path) if trace_path.is_file() else {}
        med_tps = float(trace_summary.get("median_tokens_per_s") or round(tokens_seen / max(wall_s, 1e-6), 1))
        peak_tps = float(trace_summary.get("max_tokens_per_s") or med_tps)
        mfu_pct = round(100.0 * (6.0 * float(n_params) * med_tps) / axon_sm.BLACKWELL_BF16_PEAK_FLOPS, 2) if dev.type == "cuda" else 0.0
        return {
            "variant": name,
            "params": n_params,
            "active_features": cfg.active_speedrun_features(),
            "steps": steps,
            "tokens_seen": tokens_seen,
            "wall_s": wall_s,
            "tokens_per_s": round(med_tps, 1),
            "peak_tokens_per_s": round(peak_tps, 1),
            "wall_tokens_per_s": round(tokens_seen / max(wall_s, 1e-6), 1),
            "mfu_pct": mfu_pct,
            "initial_val_loss": init_val,
            "best_val_loss": best_val,
            "final_val_loss": final_val,
            "val_loss_drop": round(init_val - final_val, 5),
            "val_bpb": val_bpb,
            "target_val_loss": tgt_val,
            "time_to_target_val_loss_s": time_to_target_s,
            "peak_vram_mib": peak_vram,
        }

    cfg_van = ng_arch.NanoGPTSpeedrunConfig.from_preset(
        "vanilla", vocab_size=vocab_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd, max_seq_len=seq_len
    )
    cfg_mod = ng_arch.NanoGPTSpeedrunConfig(
        vocab_size=vocab_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd, max_seq_len=seq_len,
        use_rope=True, use_qk_norm=True,
    )
    cfg_spd = ng_arch.NanoGPTSpeedrunConfig.from_preset(
        "nanogpt-speedrun", vocab_size=vocab_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd, max_seq_len=seq_len
    )
    vanilla = _run_variant("nanogpt-vanilla-adamw", cfg_van, False)
    modern = _run_variant("pytorch-modern-adamw", cfg_mod, False)
    speedrun = _run_variant("modded-nanogpt-muon-wsd", cfg_spd, True)
    axon_small = axon_sm.train_axon_smallmodel(
        preset=profile,
        device=device,
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        vocab_size=vocab_size,
        seed=seed,
        raw_bytes=raw,
        repo_root=repo_root,
        peer_name="axon-train-smallmodel",
        use_engram=True,
        engram_table_size=1024,
        muon_lr=0.012,
        mtp_aux_weight=0.25,
        mtp_stride=4,
    )
    axon_small_gdn = axon_sm.train_axon_smallmodel(
        preset=profile,
        device=device,
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        vocab_size=vocab_size,
        seed=seed,
        raw_bytes=raw,
        repo_root=repo_root,
        peer_name="axon-train-smallmodel-gdn",
        use_gated_deltanet=True,
        gdn_ratio=4,
        use_swiglu=True,
        use_zero_init_out=True,
        use_engram=True,
        engram_table_size=4096,
        muon_lr=0.005,
        mtp_aux_weight=0.25,
        mtp_stride=4,
    )
    axon_small_gdn_v3 = axon_sm.train_axon_smallmodel(
        preset=profile,
        device=device,
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        vocab_size=vocab_size,
        seed=seed,
        raw_bytes=raw,
        repo_root=repo_root,
        peer_name="axon-train-smallmodel-gdn-v3",
        use_gated_deltanet=True,
        gdn_ratio=4,
        use_swiglu=True,
        use_zero_init_out=True,
        use_engram=True,
        engram_table_size=4096,
        muon_lr=0.005,
        mtp_aux_weight=0.25,
        mtp_stride=4,
        use_layernorm=True,
    )
    val_gain = round(vanilla["final_val_loss"] - speedrun["final_val_loss"], 5)
    val_gain_mod = round(modern["final_val_loss"] - speedrun["final_val_loss"], 5)
    axon_gain_van = round(vanilla["final_val_loss"] - axon_small["final_val_loss"], 5)
    axon_gain_spd = round(speedrun["final_val_loss"] - axon_small["final_val_loss"], 5)
    axon_speedup_spd = round(axon_small["tokens_per_s"] / max(speedrun["tokens_per_s"], 1e-6), 2)
    return {
        "track": "track_b_scratch",
        "profile": profile,
        "ts_et": _now_et(),
        "device": device,
        "liger_kernel_installed": has_liger,
        "corpus_sha256": hashlib.sha256(raw).hexdigest()[:16],
        "vanilla": vanilla,
        "modern_adamw": modern,
        "speedrun": speedrun,
        "axon_smallmodel": axon_small,
        "axon_smallmodel_gdn": axon_small_gdn,
        "axon_smallmodel_gdn_v3": axon_small_gdn_v3,
        "speedrun_val_loss_gain": val_gain,
        "speedrun_val_loss_gain_vs_modern": val_gain_mod,
        "speedrun_wins_quality": bool(speedrun["final_val_loss"] < vanilla["final_val_loss"]),
        "axon_val_loss_gain_vs_vanilla": axon_gain_van,
        "axon_val_loss_gain_vs_speedrun": axon_gain_spd,
        "axon_speedup_vs_speedrun": axon_speedup_spd,
        "axon_wins_vs_speedrun": bool(
            axon_small["final_val_loss"] <= speedrun["final_val_loss"]
            and axon_small["tokens_per_s"] >= speedrun["tokens_per_s"]
        ),
    }


def evaluate_regression(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_tps_drop_frac: float = 0.05,
    max_val_loss_regression: float = 0.02,
) -> dict[str, Any]:
    """Fail-closed TrainBench regression gate comparing candidate against frozen baseline."""
    reasons: list[str] = []

    b_tps = float(baseline.get("median_tokens_per_s") or baseline.get("tokens_per_s") or 0.0)
    c_tps = float(candidate.get("median_tokens_per_s") or candidate.get("tokens_per_s") or 0.0)
    speedup = round(c_tps / b_tps, 2) if b_tps > 0 else 1.0
    if b_tps > 0 and c_tps < b_tps * (1.0 - max_tps_drop_frac):
        reasons.append(f"throughput_regression:{c_tps}<{b_tps * (1.0 - max_tps_drop_frac):.1f}")

    b_val = baseline.get("best_val_loss")
    c_val = candidate.get("best_val_loss")
    val_delta: float | None = None
    if isinstance(b_val, (int, float)) and isinstance(c_val, (int, float)):
        val_delta = round(float(c_val) - float(b_val), 5)
        if val_delta > max_val_loss_regression:
            reasons.append(f"val_loss_regression:+{val_delta:.4f}>{max_val_loss_regression}")

    cap = candidate.get("vram_cap_mib")
    peak = candidate.get("peak_vram_mib")
    if isinstance(cap, (int, float)) and isinstance(peak, (int, float)) and cap > 0 and peak > cap:
        reasons.append(f"vram_cap_breach:{peak}>{cap}")

    if candidate.get("inspect_ok") is False:
        reasons.append("cere_inspect_failed")

    if int(candidate.get("wrong_acc") or 0) != 0:
        reasons.append(f"wrong_acc_nonzero:{candidate.get('wrong_acc')}")

    return {
        "pass": len(reasons) == 0,
        "verdict": "PASS" if not reasons else "FAIL_REGRESSION",
        "speedup_vs_baseline": speedup,
        "val_loss_delta": val_delta,
        "reasons": reasons,
    }


def freeze_baseline(
    baseline_doc: dict[str, Any],
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    *,
    force_overwrite: bool = False,
) -> Path:
    """Write frozen TrainBench baseline; refuses to overwrite an existing frozen baseline unless forced."""
    if baseline_path.is_file() and not force_overwrite:
        raise FileExistsError(
            f"Frozen TrainBench baseline already exists at {baseline_path}; refusing to overwrite without --force-overwrite-baseline"
        )
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = baseline_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(baseline_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(baseline_path)
    return baseline_path


def freeze_track_b_baseline(
    track_b_doc: dict[str, Any],
    baseline_path: Path = DEFAULT_TRACK_B_BASELINE_PATH,
    *,
    force_overwrite: bool = False,
) -> Path:
    """Write immutable Track B baseline (separate from Track A's frozen trainbench_baseline.json)."""
    if baseline_path.resolve() == DEFAULT_BASELINE_PATH.resolve():
        raise ValueError("Refusing to write Track B baseline into Track A's frozen trainbench_baseline.json")
    return freeze_baseline(track_b_doc, baseline_path=baseline_path, force_overwrite=force_overwrite)


def evaluate_track_b_regression(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_tps_drop_frac: float = 0.05,
    max_val_loss_regression: float = 0.02,
    max_ttt_regression_frac: float = 0.15,
) -> dict[str, Any]:
    """Fail-closed Track B regression gate (throughput, final_val_loss, time_to_target_val_loss_s)."""
    base_gate = evaluate_regression(
        {
            "tokens_per_s": candidate.get("tokens_per_s"),
            "best_val_loss": candidate.get("final_val_loss"),
            "peak_vram_mib": candidate.get("peak_vram_mib"),
            "vram_cap_mib": candidate.get("vram_cap_mib"),
        },
        {
            "tokens_per_s": baseline.get("tokens_per_s"),
            "best_val_loss": baseline.get("final_val_loss"),
        },
        max_tps_drop_frac=max_tps_drop_frac,
        max_val_loss_regression=max_val_loss_regression,
    )
    reasons = list(base_gate["reasons"])
    b_ttt = baseline.get("time_to_target_val_loss_s")
    c_ttt = candidate.get("time_to_target_val_loss_s")
    if isinstance(b_ttt, (int, float)) and b_ttt > 0:
        if c_ttt is None:
            reasons.append("time_to_target_not_reached")
        elif float(c_ttt) > float(b_ttt) * (1.0 + max_ttt_regression_frac):
            reasons.append(f"time_to_target_regression:{c_ttt}s>{b_ttt * (1.0 + max_ttt_regression_frac):.2f}s")
    return {
        "pass": len(reasons) == 0,
        "verdict": "PASS" if not reasons else "FAIL_REGRESSION",
        "speedup_vs_baseline": base_gate["speedup_vs_baseline"],
        "val_loss_delta": base_gate["val_loss_delta"],
        "reasons": reasons,
    }


def render_trainbench_markdown(report: dict[str, Any]) -> str:
    ta_base = (report.get("baseline") or {}).get("track_a_lora") or {}
    ta_cur = report.get("track_a_current") or {}
    gate_a = report.get("track_a_gate") or {}
    tb = report.get("track_b_scratch") or {}
    lines = [
        "# TrainBench Report — Axon/CERE RSI Training Speed & Quality Scorecard",
        "",
        f"- **Timestamp (ET):** `{report.get('ts_et')}`",
        f"- **Frozen Baseline:** `{report.get('baseline_path')}`",
        f"- **Track A Gate Verdict:** **`{gate_a.get('verdict', 'N/A')}`** (`{gate_a.get('speedup_vs_baseline', 'N/A')}x` median throughput speedup vs frozen baseline)",
        "",
        "## Track A — Frozen-Base LoRA (`agent_lora_train.py` on GPU 0 Qwen3.8 NVFP4)",
        "",
        "| Run | Median tok/s | Peak tok/s | Wall/Epoch | Init -> Best Val Loss | Train Loss | Peak VRAM | Host Stash | CERE Inspect |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tag, row in (("Frozen Baseline (v1)", ta_base), ("Current (v2 Packed)", ta_cur)):
        if not row:
            continue
        vstr = (
            f"`{row.get('initial_val_loss')} -> {row.get('best_val_loss')}`"
            if row.get("best_val_loss") is not None
            else "`N/A (no val split)`"
        )
        tstr = f"`{row.get('initial_train_loss')} -> {row.get('final_train_loss')}`"
        ep_s = f"`{row.get('wall_s_per_epoch')}s`" if row.get("wall_s_per_epoch") is not None else "`N/A`"
        lines.append(
            f"| {tag} (`{row.get('label')}`) | `{row.get('median_tokens_per_s')}` | `{row.get('max_tokens_per_s')}` | "
            f"{ep_s} | {vstr} | {tstr} | `{row.get('peak_vram_mib')} MiB` | `{row.get('host_stash_max_gib')} GiB` | `{row.get('inspect_ok')}` |"
        )
    if tb:
        v = tb.get("vanilla") or {}
        m = tb.get("modern_adamw") or {}
        s = tb.get("speedrun") or {}
        a = tb.get("axon_smallmodel") or {}
        g = tb.get("axon_smallmodel_gdn") or {}
        g3 = tb.get("axon_smallmodel_gdn_v3") or {}

        def _ttt(row: dict[str, Any]) -> str:
            val = row.get("time_to_target_val_loss_s")
            return f"`{val}s`" if val is not None else "`—`"

        lines.extend([
            "",
            f"## Track B — From-Scratch Small Model Peers (`profile={tb.get('profile', 'smoke')}`, `device={tb.get('device')}`, `liger_kernel={tb.get('liger_kernel_installed')}`)",
            "",
            "| Peer Variant | Params | Median / Peak tok/s | MFU % | Init -> Final Val Loss | Val BPB | Time-to-2.50 | Peak VRAM | Wall (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `nanogpt-vanilla-adamw` (Karpathy GPT-2 floor) | `{v.get('params', '—')}` | `{v.get('tokens_per_s')} / {v.get('peak_tokens_per_s', v.get('tokens_per_s'))}` | `{v.get('mfu_pct', 0.0)}%` | `{v.get('initial_val_loss')} -> {v.get('final_val_loss')}` | `{v.get('val_bpb')}` | {_ttt(v)} | `{v.get('peak_vram_mib', 0.0)} MiB` | `{v.get('wall_s')}s` |",
        ])
        if m:
            lines.append(
                f"| `pytorch-modern-adamw` (RoPE + QK-Norm + AdamW) | `{m.get('params', '—')}` | `{m.get('tokens_per_s')} / {m.get('peak_tokens_per_s', m.get('tokens_per_s'))}` | `{m.get('mfu_pct', 0.0)}%` | `{m.get('initial_val_loss')} -> {m.get('final_val_loss')}` | `{m.get('val_bpb')}` | {_ttt(m)} | `{m.get('peak_vram_mib', 0.0)} MiB` | `{m.get('wall_s')}s` |"
            )
        lines.append(
            f"| `modded-nanogpt-muon-wsd` (Speedrun Peer) | `{s.get('params', '—')}` | `{s.get('tokens_per_s')} / {s.get('peak_tokens_per_s', s.get('tokens_per_s'))}` | `{s.get('mfu_pct', 0.0)}%` | `{s.get('initial_val_loss')} -> {s.get('final_val_loss')}` | `{s.get('val_bpb')}` | {_ttt(s)} | `{s.get('peak_vram_mib', 0.0)} MiB` | `{s.get('wall_s')}s` |"
        )
        if a:
            lines.append(
                f"| **`axon-train-smallmodel` (Axon Flagship)** | **`{a.get('params', '—')}`** | **`{a.get('tokens_per_s')} / {a.get('peak_tokens_per_s', a.get('tokens_per_s'))}`** | **`{a.get('mfu_pct', 0.0)}%`** | **`{a.get('initial_val_loss')} -> {a.get('final_val_loss')}`** | **`{a.get('val_bpb')}`** | {_ttt(a)} | **`{a.get('peak_vram_mib', 0.0)} MiB`** | `{a.get('wall_s')}s` |"
            )
        if g:
            lines.append(
                f"| **`axon-train-smallmodel-gdn` (CERE 3:1 GDN + SwiGLU)** | **`{g.get('params', '—')}`** | **`{g.get('tokens_per_s')} / {g.get('peak_tokens_per_s', g.get('tokens_per_s'))}`** | **`{g.get('mfu_pct', 0.0)}%`** | **`{g.get('initial_val_loss')} -> {g.get('final_val_loss')}`** | **`{g.get('val_bpb')}`** | {_ttt(g)} | **`{g.get('peak_vram_mib', 0.0)} MiB`** | `{g.get('wall_s')}s` |"
            )
        if g3:
            lines.append(
                f"| **`axon-train-smallmodel-gdn-v3` (CERE 3:1 GDN + SwiGLU + Nemo++ LayerNorm)** | **`{g3.get('params', '—')}`** | **`{g3.get('tokens_per_s')} / {g3.get('peak_tokens_per_s', g3.get('tokens_per_s'))}`** | **`{g3.get('mfu_pct', 0.0)}%`** | **`{g3.get('initial_val_loss')} -> {g3.get('final_val_loss')}`** | **`{g3.get('val_bpb')}`** | {_ttt(g3)} | **`{g3.get('peak_vram_mib', 0.0)} MiB`** | `{g3.get('wall_s')}s` |"
            )
        lines.extend([
            "",
            f"- **Speedrun Val-Loss Gain vs Vanilla:** `{tb.get('speedrun_val_loss_gain'):+.5f}` | **vs Modern AdamW:** `{tb.get('speedrun_val_loss_gain_vs_modern', 0.0):+.5f}` (`speedrun_wins_quality={tb.get('speedrun_wins_quality')}`)",
        ])
        if a:
            lines.append(
                f"- **Axon SmallModel vs modded-nanogpt:** `{tb.get('axon_speedup_vs_speedrun')}x` throughput, `{tb.get('axon_val_loss_gain_vs_speedrun', 0.0):+.5f}` val_loss gain (`{tb.get('axon_val_loss_gain_vs_vanilla', 0.0):+.5f}` vs Vanilla, `axon_wins_vs_speedrun={tb.get('axon_wins_vs_speedrun')}`)"
            )
    peers = report.get("industry_peers") or []
    if peers:
        lines.extend([
            "",
            "## Industry Training Peer Registry (Track A1 / Track A2 / Track B)",
            "",
            "| Peer | Track | Installed | Role |",
            "|---|---|---|---|",
        ])
        for p in peers:
            st = "`YES`" if p.get("installed") else f"`NO` (`{p.get('install_hint')}`)"
            lines.append(f"| `{p['id']}` | {p['track']} | {st} | {p['role']} |")
    lines.append("")
    return "\n".join(lines)


class _SelfTest(unittest.TestCase):
    def test_track_a_parse_regression_gate_and_frozen_baseline_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_a = root / "v1"
            run_a.mkdir()
            (run_a / "train.jsonl").write_text(
                "\n".join([
                    json.dumps({"kind": "header", "load_s": 110.0, "allocator_cap_mib": 85474, "attn": "sdpa", "hc": "eager", "no_ckpt": []}),
                    json.dumps({"kind": "train", "steps": 20, "plan_tokens": 160000, "opts": {"epochs": 2, "offload": "host"}}),
                    json.dumps({"kind": "micro", "peak_alloc_mib": 72000, "stash_gib": 0.44}),
                    json.dumps({"kind": "step", "step": 1, "loss": 3.1, "tokens": 7500, "loss_tokens": 4100, "wall_s": 110.0, "tokens_per_s": 68.0}),
                    json.dumps({"kind": "val", "step": 0, "val_loss": 2.80}),
                    json.dumps({"kind": "val", "step": 1, "val_loss": 2.10}),
                ]) + "\n",
                encoding="utf-8",
            )
            m1 = extract_track_a_metrics(run_a, label="v1", check_inspect=False)
            self.assertEqual(m1["median_tokens_per_s"], 68.0)
            self.assertEqual(m1["best_val_loss"], 2.10)

            # Frozen baseline cannot be accidentally overwritten
            bp = root / "trainbench_baseline.json"
            freeze_baseline({"track_a_lora": m1}, bp)
            with self.assertRaises(FileExistsError):
                freeze_baseline({"track_a_lora": m1}, bp)

            # Fast improved candidate PASSES
            m2 = dict(m1, median_tokens_per_s=560.0, best_val_loss=1.38, inspect_ok=True, wrong_acc=0)
            g_ok = evaluate_regression(m2, m1)
            self.assertTrue(g_ok["pass"])
            self.assertGreater(g_ok["speedup_vs_baseline"], 8.0)

            # Regressed candidate FAILS closed
            m_bad = dict(m1, median_tokens_per_s=50.0, best_val_loss=2.25, inspect_ok=False)
            g_bad = evaluate_regression(m_bad, m1)
            self.assertFalse(g_bad["pass"])
            self.assertGreaterEqual(len(g_bad["reasons"]), 3)

            # GPU 1 refusal
            with self.assertRaises(ValueError):
                _assert_gpu0_only("cere-t4:18307")

            # Peer registry & Track B size profiles
            peers = probe_industry_peers()
            self.assertGreaterEqual(len(peers), 7)
            self.assertIn("gpu-sweetspot-50m", TRACK_B_PROFILES)
            self.assertIn("gpt2-124m", TRACK_B_PROFILES)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--freeze-baseline-from", type=Path, default=None, help="Track A run dir to freeze as baseline")
    ap.add_argument("--force-overwrite-baseline", action="store_true")
    ap.add_argument("--eval-track-a", type=Path, default=None, help="Track A run dir to evaluate vs frozen baseline")
    ap.add_argument("--pilot-report", type=Path, default=Path("/var/lib/axon-forge/telemetry/REPO_LORA_ABC_PILOT_REPORT.json"))
    ap.add_argument("--run-track-b", action="store_true", help="Run Track B small-model speedrun vs vanilla benchmark")
    ap.add_argument("--track-b-profile", default="smoke", choices=sorted(TRACK_B_PROFILES))
    ap.add_argument("--track-b-steps", type=int, default=None)
    ap.add_argument("--track-b-device", default="cpu")
    ap.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    ap.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    ap.add_argument("--write", action="store_true", help="Write TRAINBENCH_REPORT.{json,md} and append history")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    baseline_doc: dict[str, Any] = {}
    if args.freeze_baseline_from is not None:
        m_base = extract_track_a_metrics(args.freeze_baseline_from, label="v1-unpacked-baseline")
        baseline_doc = {
            "schema": "axon.trainbench.baseline/1",
            "frozen_at_et": _now_et(),
            "track_a_lora": m_base,
        }
        freeze_baseline(baseline_doc, args.baseline_path, force_overwrite=args.force_overwrite_baseline)
    elif args.baseline_path.is_file():
        baseline_doc = json.loads(args.baseline_path.read_text(encoding="utf-8"))

    track_a_cur = (
        extract_track_a_metrics(args.eval_track_a, pilot_report_path=args.pilot_report)
        if args.eval_track_a is not None
        else None
    )
    gate_a = (
        evaluate_regression(track_a_cur, baseline_doc["track_a_lora"])
        if (track_a_cur is not None and baseline_doc.get("track_a_lora"))
        else None
    )
    track_b = (
        run_track_b_scratch_benchmark(profile=args.track_b_profile, steps=args.track_b_steps, device=args.track_b_device)
        if args.run_track_b
        else None
    )

    report = {
        "schema": "axon.trainbench.report/1",
        "ts_et": _now_et(),
        "baseline_path": str(args.baseline_path),
        "baseline": baseline_doc,
        "track_a_current": track_a_cur,
        "track_a_gate": gate_a,
        "track_b_scratch": track_b,
        "track_b_profiles": TRACK_B_PROFILES,
        "industry_peers": probe_industry_peers(),
    }
    if args.write:
        DEFAULT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_REPORT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        md = render_trainbench_markdown(report)
        DEFAULT_REPORT_MD.write_text(md, encoding="utf-8")
        with args.history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "ts_et": report["ts_et"],
                "track_a_label": (track_a_cur or {}).get("label"),
                "track_a_median_tps": (track_a_cur or {}).get("median_tokens_per_s"),
                "track_a_best_val_loss": (track_a_cur or {}).get("best_val_loss"),
                "track_a_speedup": (gate_a or {}).get("speedup_vs_baseline"),
                "track_a_verdict": (gate_a or {}).get("verdict"),
                "track_b_val_gain": (track_b or {}).get("speedrun_val_loss_gain"),
            }, sort_keys=True) + "\n")
        print(md)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if (gate_a is None or gate_a["pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
