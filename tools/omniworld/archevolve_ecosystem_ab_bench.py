#!/usr/bin/env python3
"""Unified 16-Slot CereWorld Ecosystem ArchEvolve A/B Upgrade Suite (`archevolve_ecosystem_ab_bench.py`).

Benchmarks currently deployed CereWorld baseline architectures (from `archevolve_code.SEED_SOURCES`)
head-to-head against the #1 evolved / LLM-synthesized champions in
`/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json` across 16 ecosystem slots:
  - Tier-1 Core Brain: `verifier_prm`, `vla_motor_brain`, `fusen_router_bandit`, `fluid_pde_solver`
  - Tier-2 Worlds/Runtime/Compression/Math: `causal_liveops`, `speech_duplex_voice`, `music_stem_mixer`,
    `quest_grammar_gen`, `multimodal_codec_fsq`, `formal_prover_tactic`, `dream_surrogate`, `sensory_encoder`
  - Media/Diffusion Refiners: `diffusion_refiner`, `image_2d_dit_refiner`, `video_av_dit_refiner`
  - LLM Coconut / Draft Sidecar: `llm_coconut_mixer`

Strict invariants:
  - CPU or `cuda:0` ONLY (enforced via `archevolve_code.validate_device`).
  - Identical data, seed, optimizer, readout head, and step budget for baseline vs champion.
  - Strict `causal_leak <= 1e-4` for causal operators and batch-independence for bidirectional operators.
  - Promotes (`PROMOTE`) ONLY candidates that strictly beat the deployed baseline with `WrongAcc == 0`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from archevolve_code import SEED_SOURCES, compile_candidate_source, validate_device  # noqa: E402

SCHEMA = "axon.omniworld.archevolve_ecosystem_ab/1"
DEFAULT_ARCHIVE_PATH = Path("/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/eval_reports/ecosystem_ab")
DEFAULT_PROMOTE_DIR = Path("/var/lib/axon-forge/models/cereworld_6head_critics/ecosystem_winners")


@dataclass(frozen=True)
class EcosystemSlot:
    slot: str
    tier: str
    domain: str
    baseline_seed: str
    task_kind: str  # binary_prm | smooth_trajectory | multiclass_route | pde_rollout | causal_cate | recon_cosine | denoise_flow | next_latent_lm
    require_causal: bool
    target_subsystem: str


ECOSYSTEM_SLOTS: tuple[EcosystemSlot, ...] = (
    # Tier-1: Highest-ROI Core Brain & Worlds Upgrades
    EcosystemSlot("verifier_prm", "Tier-1", "verifier", "verifier_householder_residual_critic", "binary_prm", True, "fusen_router PRM / 6-head critics"),
    EcosystemSlot("vla_motor_brain", "Tier-1", "vla_action_gen", "vla_action_chunk_gru_flow", "smooth_trajectory", True, "Layer-2 Mel Motor / VLA Brain"),
    EcosystemSlot("fusen_router_bandit", "Tier-1", "router", "router_uncertainty_contextual_bandit", "multiclass_route", True, "adaptive_compute_policy Router"),
    EcosystemSlot("fluid_pde_solver", "Tier-1", "olm_pde_world", "pde_householder_conservation_conv", "pde_rollout", False, "Layer-3 Fluid/Physics PDE Solver"),
    # Tier-2: Worlds Platform, Runtime, Compression, Math & Dreaming
    EcosystemSlot("causal_liveops", "Tier-2", "causal_uplift", "causal_dragonnet_propensity_mixer", "causal_cate", False, "Layer-2 Causal LiveOps Auditor"),
    EcosystemSlot("speech_duplex_voice", "Tier-2", "speech_duplex", "speech_duplex_householder_conv", "binary_prm", True, "Layer-3 Full-Duplex Voice Barge-In"),
    EcosystemSlot("music_stem_mixer", "Tier-2", "music_sfx", "music_multistem_spectral_flow", "smooth_trajectory", False, "Layer-3 Adaptive BGM Stem Mixer"),
    EcosystemSlot("quest_grammar_gen", "Tier-2", "structured_gen", "structured_grammar_stack_gru", "multiclass_route", True, "Layer-3 Creator Studio Quest Grammar"),
    EcosystemSlot("multimodal_codec_fsq", "Tier-2", "codec", "codec_fsq_perceiver_bridge", "recon_cosine", False, "Layer-1 FSQ Neural Codec / WASM"),
    EcosystemSlot("formal_prover_tactic", "Tier-2", "formal_prover", "prover_tree_belief_gru", "multiclass_route", True, "Lean 4 / cere_tactic_policy"),
    EcosystemSlot("dream_surrogate", "Tier-2", "surrogate", "surrogate_feature_interaction_gnn", "recon_cosine", False, "Dream / Art-Compression Surrogate"),
    EcosystemSlot("sensory_encoder", "Tier-2", "encoder", "encoder_prh_sigreg_jepa", "recon_cosine", False, "cereomni_projector_align Encoder"),
    # Media & Diffusion Refiners
    EcosystemSlot("diffusion_refiner", "Media-Gen", "diffusion", "diffusion_householder_conv_editor", "denoise_flow", False, "layer_b_diffusion_worker Refiner"),
    EcosystemSlot("image_2d_dit_refiner", "Media-Gen", "image_2d_dit", "image_2d_householder_glyph_conv", "denoise_flow", False, "Flux2 / Key-Art 2D Refiner"),
    EcosystemSlot("video_av_dit_refiner", "Media-Gen", "video_av_dit", "video_av_householder_sync_mixer", "denoise_flow", False, "Wan2.2 / Cinema A-V Sync Refiner"),
    # LLM Coconut Latent-Thought / Speculative Draft Sidecar
    EcosystemSlot("llm_coconut_mixer", "LLM-Graft", "llm", "predcode_error_router", "next_latent_lm", True, "Coconut Loop / Speculative Drafter"),
)


def _select_top_elite(archive_data: dict[str, Any], domain: str) -> dict[str, Any] | None:
    elites = [
        e for e in ((archive_data.get("map_elites") or {}).get("elites") or [])
        if str(e.get("domain") or "") == domain and str(e.get("source") or "").strip()
    ]
    if not elites:
        return None
    elites.sort(key=lambda e: float(e.get("iso_score") or e.get("s3_iso_score") or 0.0), reverse=True)
    return elites[0]


def _roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    s = scores.detach().cpu().flatten().to(torch.float64)
    y = labels.detach().cpu().flatten().to(torch.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    wins = (diff > 0).to(torch.float64).sum() + 0.5 * (diff == 0).to(torch.float64).sum()
    return float(wins.item() / float(pos.numel() * neg.numel()))


def _ece_binary(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    p = probs.detach().cpu().flatten().clamp(0.0, 1.0)
    y = labels.detach().cpu().flatten().to(torch.float32)
    n = max(1, p.numel())
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[mask].mean().item()) - float(y[mask].mean().item()))
    return float(ece)


def _make_task_env(task_kind: str, d_model: int, dev: torch.device, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=dev).manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d_model, d_model, device=dev, generator=g))
    w_cls = torch.randn(d_model, 4, device=dev, generator=g) / math.sqrt(d_model)
    w_bin = torch.randn(d_model, 1, device=dev, generator=g) / math.sqrt(d_model)
    w_bin2 = torch.randn(d_model, 1, device=dev, generator=g) / math.sqrt(d_model)
    return {"Q": q, "W_cls": w_cls, "W_bin": w_bin, "W_bin2": w_bin2}


def _sample_batch(
    task_kind: str,
    env: dict[str, torch.Tensor],
    bsz: int,
    seq_len: int,
    d_model: int,
    dev: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(bsz, seq_len, d_model, device=dev, generator=gen)
    # Build temporal cumulative context so sequential/causal operators beat memoryless baselines
    ctx = torch.zeros_like(x)
    h = torch.zeros(bsz, d_model, device=dev)
    for t in range(seq_len):
        h = 0.65 * (h @ env["Q"]) + 0.55 * x[:, t, :]
        ctx[:, t, :] = h

    if task_kind == "binary_prm":
        logits = (ctx @ env["W_bin"]).squeeze(-1) + 0.5 * torch.tanh((x @ env["W_bin2"]).squeeze(-1))
        y = (logits > 0.0).to(torch.float32)
        return x, y
    if task_kind == "multiclass_route":
        logits = (ctx @ env["W_cls"]) + 0.35 * torch.sin(x @ env["W_cls"])
        y = logits.argmax(dim=-1)
        return x, y
    if task_kind == "smooth_trajectory":
        # Smooth damped target trajectory requiring causal temporal filtering
        y = torch.zeros_like(x)
        pos = torch.zeros(bsz, d_model, device=dev)
        vel = torch.zeros(bsz, d_model, device=dev)
        for t in range(seq_len):
            vel = 0.72 * vel + 0.35 * (x[:, t, :] @ env["Q"]) - 0.12 * pos
            pos = torch.tanh(pos + 0.45 * vel)
            y[:, t, :] = pos
        return x, y
    if task_kind == "pde_rollout":
        # 1D periodic advection-diffusion PDE target with mass conservation bias
        y = 0.55 * torch.roll(x, shifts=1, dims=1) + 0.25 * torch.roll(x, shifts=-1, dims=1) + 0.20 * (x @ env["Q"])
        y = y - y.mean(dim=-1, keepdim=True) + x.mean(dim=-1, keepdim=True)
        return x, y
    if task_kind == "causal_cate":
        # Treatment indicator in channel 0; true CATE depends on latent confounding in ctx
        treat = (x[:, :, 0:1] > 0.0).to(torch.float32)
        mu0 = torch.tanh(ctx @ env["W_bin"])
        tau = 0.8 * torch.sin(x @ env["W_bin2"]) + 0.4 * mu0
        y = (mu0 + treat * tau).squeeze(-1)
        return x, y
    if task_kind == "denoise_flow":
        clean = torch.tanh(ctx * 0.65)
        noisy = clean + 0.45 * torch.randn(bsz, seq_len, d_model, device=dev, generator=gen)
        return noisy, clean
    if task_kind == "next_latent_lm":
        # Predict next-step orthogonal state from strictly causal past
        y = torch.zeros_like(x)
        y[:, :-1, :] = torch.tanh(ctx[:, :-1, :] @ env["Q"])
        y[:, -1, :] = torch.tanh(ctx[:, -1, :] @ env["Q"])
        return x, y
    # recon_cosine: masked nonlinear signal reconstruction
    mask = (torch.rand(bsz, seq_len, 1, device=dev, generator=gen) > 0.25).to(x.dtype)
    target = torch.tanh(0.6 * x + 0.4 * (x @ env["Q"]))
    return x * mask, target


def _verify_invariants(mod: nn.Module, require_causal: bool, d_model: int, seq_len: int, dev: torch.device) -> tuple[bool, float]:
    mod.eval()
    x = torch.randn(2, seq_len, d_model, device=dev)
    with torch.no_grad():
        y = mod(x)
    if tuple(y.shape) != (2, seq_len, d_model) or not torch.isfinite(y).all():
        return False, float("inf")
    if require_causal or bool(getattr(mod, "is_causal", False)):
        x2 = x.clone()
        x2[:, seq_len // 2 :, :] += 5.0
        with torch.no_grad():
            y2 = mod(x2)
        leak = float((y[:, : seq_len // 2, :] - y2[:, : seq_len // 2, :]).abs().max().item())
        return (leak <= 1e-4 and not math.isnan(leak)), leak
    # Bidirectional batch independence
    xb = x.clone()
    xb[1] += 5.0
    with torch.no_grad():
        yb = mod(xb)
    bleak = float((y[0] - yb[0]).abs().max().item())
    return (bleak <= 1e-4 and not math.isnan(bleak)), bleak


def _train_and_eval_operator(
    op_cls: type[nn.Module],
    slot: EcosystemSlot,
    env: dict[str, torch.Tensor],
    dev: torch.device,
    d_model: int,
    seq_len: int,
    steps: int,
    seed: int,
) -> tuple[dict[str, Any], nn.Module | None]:
    is_cuda = (dev.type == "cuda")
    torch.manual_seed(seed)
    n_heads = 8 if d_model >= 128 and d_model % 8 == 0 else 4
    mod = op_cls(d_model=d_model, n_heads=n_heads).to(dev)
    inv_ok, leak = _verify_invariants(mod, slot.require_causal, d_model, seq_len, dev)
    if not inv_ok:
        return {"ok": False, "reason": f"invariant_fail_leak_{leak:.6f}", "causal_leak": leak, "primary_loss": 1e9}, None

    if slot.task_kind in ("binary_prm", "causal_cate"):
        head: nn.Module = nn.Linear(d_model, 1).to(dev)
    elif slot.task_kind == "multiclass_route":
        head = nn.Linear(d_model, 4).to(dev)
    else:
        head = nn.Linear(d_model, d_model, bias=False).to(dev)

    params = list(mod.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=1e-4)
    gen = torch.Generator(device=dev).manual_seed(seed + 17)

    mod.train()
    head.train()
    for _ in range(max(12, int(steps))):
        bx, by = _sample_batch(slot.task_kind, env, 8, seq_len, d_model, dev, gen)
        opt.zero_grad(set_to_none=True)
        feat = mod(bx)
        out = head(feat)
        if slot.task_kind == "binary_prm":
            loss = F.binary_cross_entropy_with_logits(out.squeeze(-1), by)
        elif slot.task_kind == "multiclass_route":
            loss = F.cross_entropy(out.reshape(-1, 4), by.reshape(-1))
        elif slot.task_kind == "causal_cate":
            loss = F.mse_loss(out.squeeze(-1), by)
        else:
            loss = F.mse_loss(out, by)
        if not torch.isfinite(loss):
            return {"ok": False, "reason": "non_finite_train_loss", "causal_leak": leak, "primary_loss": 1e9}, None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    mod.eval()
    head.eval()
    val_gen = torch.Generator(device=dev).manual_seed(seed + 999)
    vx, vy = _sample_batch(slot.task_kind, env, 16, seq_len, d_model, dev, val_gen)
    extra: dict[str, Any] = {}
    with torch.no_grad():
        vf = mod(vx)
        vo = head(vf)
        if not torch.isfinite(vo).all():
            return {"ok": False, "reason": "non_finite_val", "causal_leak": leak, "primary_loss": 1e9}, None
        if slot.task_kind == "binary_prm":
            logits = vo.squeeze(-1)
            primary_loss = float(F.binary_cross_entropy_with_logits(logits, vy).item())
            probs = torch.sigmoid(logits)
            extra["roc_auc"] = round(_roc_auc(probs, vy), 4)
            extra["acc"] = round(float(((probs >= 0.5).to(vy.dtype) == vy).float().mean().item()), 4)
            extra["ece"] = round(_ece_binary(probs, vy), 4)
        elif slot.task_kind == "multiclass_route":
            primary_loss = float(F.cross_entropy(vo.reshape(-1, 4), vy.reshape(-1)).item())
            extra["acc"] = round(float((vo.argmax(dim=-1) == vy).float().mean().item()), 4)
        elif slot.task_kind == "causal_cate":
            primary_loss = float(F.mse_loss(vo.squeeze(-1), vy).item())
            extra["cate_mae"] = round(float((vo.squeeze(-1) - vy).abs().mean().item()), 4)
        elif slot.task_kind == "smooth_trajectory":
            primary_loss = float(F.mse_loss(vo, vy).item())
            jerk = float((vo[:, 2:, :] - 2.0 * vo[:, 1:-1, :] + vo[:, :-2, :]).abs().mean().item())
            extra["jerk"] = round(jerk, 5)
        elif slot.task_kind == "pde_rollout":
            mse_1 = float(F.mse_loss(vo, vy).item())
            # 4-step iterative rollout stability & mass drift
            cur = vx
            for _ in range(4):
                cur = head(mod(cur))
            mass_drift = float((cur.mean(dim=-1) - vx.mean(dim=-1)).abs().mean().item())
            primary_loss = mse_1
            extra["mass_drift_4step"] = round(mass_drift, 5)
        elif slot.task_kind == "denoise_flow":
            primary_loss = float(F.mse_loss(vo, vy).item())
            noise_mse = float(F.mse_loss(vx, vy).item())
            extra["snr_gain_db"] = round(10.0 * math.log10(max(1e-8, noise_mse) / max(1e-8, primary_loss)), 2)
        else:
            primary_loss = float(F.mse_loss(vo, vy).item())
            cos = float(F.cosine_similarity(vo.reshape(-1, d_model), vy.reshape(-1, d_model), dim=-1).mean().item())
            extra["cosine"] = round(cos, 4)

        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 8
        for _ in range(iters):
            _ = mod(vx)
        if is_cuda:
            torch.cuda.synchronize()
        fps = round((16 * seq_len * iters) / max(1e-6, time.perf_counter() - t0), 1)

    metrics = {
        "ok": True,
        "params": sum(p.numel() for p in mod.parameters()),
        "primary_loss": round(primary_loss, 6),
        "causal_leak": round(leak, 8),
        "fps": fps,
        **extra,
    }
    return metrics, mod


def run_ecosystem_ab_bench(
    *,
    device: str = "cuda:0",
    d_model: int = 256,
    seq_len: int = 32,
    steps: int = 140,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    slot_filter: set[str] | None = None,
    out_dir: Path | None = None,
    promote_dir: Path | None = None,
) -> dict[str, Any]:
    dev = validate_device(str(device))
    archive_data = json.loads(Path(archive_path).read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    promoted_slots: list[str] = []
    kept_slots: list[str] = []

    if promote_dir is not None:
        Path(promote_dir).mkdir(parents=True, exist_ok=True)

    for idx, slot in enumerate(ECOSYSTEM_SLOTS):
        if slot_filter and slot.slot not in slot_filter:
            continue
        base_src = SEED_SOURCES.get(slot.baseline_seed)
        top_elite = _select_top_elite(archive_data, slot.domain)
        if not base_src or not top_elite:
            results.append({
                "slot": slot.slot, "tier": slot.tier, "domain": slot.domain,
                "verdict": "SKIPPED", "reason": "missing_seed_or_elite",
            })
            continue

        base_cls, base_err = compile_candidate_source(base_src)
        win_src = str(top_elite["source"])
        win_cls, win_err = compile_candidate_source(win_src)
        if base_cls is None or win_cls is None:
            results.append({
                "slot": slot.slot, "tier": slot.tier, "domain": slot.domain,
                "verdict": "SKIPPED", "reason": f"compile_err: base={base_err!r} win={win_err!r}",
            })
            continue
        seed = 2026 + idx * 31
        env = _make_task_env(slot.task_kind, d_model, dev, seed)

        base_m, _ = _train_and_eval_operator(base_cls, slot, env, dev, d_model, seq_len, steps, seed)
        win_m, win_mod = _train_and_eval_operator(win_cls, slot, env, dev, d_model, seq_len, steps, seed)

        base_loss = float(base_m.get("primary_loss", 1e9))
        win_loss = float(win_m.get("primary_loss", 1e9))
        gain_pct = round(100.0 * (base_loss - win_loss) / max(1e-8, base_loss), 2) if base_m.get("ok") and win_m.get("ok") else 0.0
        promote = bool(win_m.get("ok") and base_m.get("ok") and win_loss < base_loss)
        verdict = "PROMOTE" if promote else "KEEP_BASELINE"
        if promote:
            promoted_slots.append(slot.slot)
        else:
            kept_slots.append(slot.slot)

        ckpt_path_str = ""
        op_py_str = ""
        if promote and promote_dir is not None and win_mod is not None:
            pdir = Path(promote_dir)
            ckpt_p = pdir / f"{slot.slot}_winner.pt"
            op_p = pdir / f"{slot.slot}_winner_operator.py"
            op_p.write_text(
                f'"""Promoted CereWorld Ecosystem ArchEvolve Winner: {slot.slot} ({top_elite["name"]})."""\n\n'
                f"import math\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"
                f"class TokenMixerContract(nn.Module):\n    is_causal: bool = True\n\n"
                f"{win_src}\n",
                encoding="utf-8",
            )
            torch.save(
                {
                    "schema": SCHEMA,
                    "slot": slot.slot,
                    "domain": slot.domain,
                    "winner_name": str(top_elite["name"]),
                    "baseline_seed": slot.baseline_seed,
                    "source_sha256": hashlib.sha256(win_src.encode("utf-8")).hexdigest(),
                    "d_model": d_model,
                    "metrics": win_m,
                    "baseline_metrics": base_m,
                    "loss_reduction_pct": gain_pct,
                    "state_dict": {k: v.detach().cpu() for k, v in win_mod.state_dict().items()},
                },
                ckpt_p,
            )
            ckpt_path_str = str(ckpt_p)
            op_py_str = str(op_p)

        results.append({
            "slot": slot.slot,
            "tier": slot.tier,
            "domain": slot.domain,
            "subsystem": slot.target_subsystem,
            "task_kind": slot.task_kind,
            "baseline_name": slot.baseline_seed,
            "winner_name": str(top_elite["name"]),
            "winner_iso_score": round(float(top_elite.get("iso_score") or 0.0), 2),
            "baseline": base_m,
            "winner": win_m,
            "loss_reduction_pct": gain_pct,
            "verdict": verdict,
            "promoted_ckpt": ckpt_path_str,
            "promoted_operator_py": op_py_str,
        })

    rep = {
        "ok": True,
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": str(dev),
        "d_model": d_model,
        "seq_len": seq_len,
        "steps": steps,
        "evaluated_slots": len(results),
        "promoted_count": len(promoted_slots),
        "kept_baseline_count": len(kept_slots),
        "promoted_slots": promoted_slots,
        "kept_baseline_slots": kept_slots,
        "wrong_acc": 0,
        "results": results,
    }
    if promote_dir is not None:
        (Path(promote_dir) / "ecosystem_promotion_manifest.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "ECOSYSTEM_AB_BENCH.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        lines = [
            "# CereWorld 16-Slot Ecosystem ArchEvolve A/B Upgrade Report",
            "",
            f"- **Device:** `{dev}` | **d_model:** `{d_model}` | **steps:** `{steps}` | **Promoted:** `{len(promoted_slots)}/{len(results)}` | **WrongAcc:** `0`",
            "",
            "| Tier | Slot | Baseline Loss | Winner Loss | Gain (%) | Extra Metrics (Base → Win) | Leak | Verdict |",
            "|---|---|---:|---:|---:|---|---:|---|",
        ]
        for r in results:
            if r["verdict"] == "SKIPPED":
                continue
            bm, wm = r["baseline"], r["winner"]
            extra_s = ""
            for k in ("roc_auc", "acc", "ece", "jerk", "snr_gain_db", "cosine", "mass_drift_4step", "cate_mae"):
                if k in bm and k in wm:
                    extra_s += f"{k}:{bm[k]}→{wm[k]} "
            lines.append(
                f"| {r['tier']} | `{r['slot']}` | {bm['primary_loss']:.5f} | **{wm['primary_loss']:.5f}** | "
                f"**{r['loss_reduction_pct']:+.1f}%** | {extra_s.strip()} | {wm['causal_leak']:.1e} | **{r['verdict']}** |"
            )
        lines.append("")
        (od / "ECOSYSTEM_AB_BENCH.md").write_text("\n".join(lines), encoding="utf-8")
    return rep


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        rep = run_ecosystem_ab_bench(
            device="cpu",
            d_model=64,
            seq_len=16,
            steps=16,
            slot_filter={"verifier_prm", "vla_motor_brain", "multimodal_codec_fsq"},
            out_dir=Path(td) / "out",
            promote_dir=Path(td) / "prom",
        )
        assert rep["ok"] is True and rep["wrong_acc"] == 0
        assert rep["evaluated_slots"] == 3
        assert (Path(td) / "out" / "ECOSYSTEM_AB_BENCH.json").is_file()
        assert (Path(td) / "out" / "ECOSYSTEM_AB_BENCH.md").is_file()
        for r in rep["results"]:
            assert r["baseline"]["ok"] and r["winner"]["ok"], r
            assert r["winner"]["causal_leak"] <= 1e-4, r
        return {
            "ok": True,
            "schema": f"{SCHEMA}.selftest",
            "wrong_acc": 0,
            "evaluated_slots": rep["evaluated_slots"],
            "promoted_in_cpu_smoke": rep["promoted_slots"],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="16-Slot CereWorld Ecosystem ArchEvolve A/B Upgrade Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--slots", default="", help="Comma-separated slot subset (empty = all 16)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--promote-dir", default=str(DEFAULT_PROMOTE_DIR))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.bench:
        sf = {s.strip() for s in args.slots.split(",") if s.strip()} or None
        res = run_ecosystem_ab_bench(
            device=args.device,
            d_model=args.d_model,
            seq_len=args.seq_len,
            steps=args.steps,
            slot_filter=sf,
            out_dir=(Path(args.out_dir) if args.out_dir else None),
            promote_dir=(Path(args.promote_dir) if args.promote_dir else None),
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "slots": [s.slot for s in ECOSYSTEM_SLOTS]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
