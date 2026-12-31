#!/usr/bin/env python3
"""cereworld_archevolve_sensory_slots — Layer 1 ArchEvolve-for-CereWorld Sensory & Graft Slots.

Upgrades `micode` and local CereWorld's 3D world-review & world-building intelligence with
4 compact ArchEvolve-evolved neural sensory slots (CPU / GPU 0 only):
  1. FlightCodecFSQPerceiver (`codec_fsq_perceiver_bridge`, 42.91): compresses 10 Hz POV
     flight-recorder windows [B, T, 8] into K=4 discrete FSQ tokens (625 codes) + 64-d latent.
  2. CounterfactualWorldDiffBlock (`counterfactual_ctrl_world_block`, 17.72): predicts 1-step
     counterfactual next world state + pre-commit anomaly risk (catching Lv.20 jumps / FPS drops).
  3. HyperNetWorldLoRAGen (`hypernet_lora_cross_context_gen`, 6.56): synthesizes biome-isolated
     low-rank LoRA adapters (A, B) per CereWorld with cross-world orthogonality.
  4. HumanToMSlotBridge (`human_tom`, 20.56): lazy CPU bridge to Model #11 `HumanToMMindCore`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.archevolve_layer1_sensory_slots.v1"
DEFAULT_CKPT = Path("/var/lib/axon-forge/models/cereworld_6head_critics/archevolve_layer1_sensory_slots.pt")
DEFAULT_MANIFEST = Path("/var/lib/axon-forge/models/cereomni_sensory_slots/archevolve_layer1_slots.json")
WORLD_IDS: Tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
)
WORLD_TO_IDX: Dict[str, int] = {w: i for i, w in enumerate(WORLD_IDS)}


def _assert_device(device: str) -> str:
    assert_safe_target(device, "device")
    if device not in ("cpu", "cuda:0"):
        raise ValueError(f"Only cpu or cuda:0 allowed, got {device!r}")
    return device


def _resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return _assert_device(device)
    return _assert_device("cuda:0" if torch.cuda.is_available() else "cpu")


def _roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    s = scores.detach().cpu().flatten().to(torch.float64)
    y = labels.detach().cpu().flatten().to(torch.int64)
    pos, neg = s[y == 1], s[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    wins = (diff > 0).to(torch.float64).sum() + 0.5 * (diff == 0).to(torch.float64).sum()
    return float(wins / float(pos.numel() * neg.numel()))


class FlightCodecFSQPerceiver(nn.Module):
    """Perceiver cross-attention + Finite Scalar Quantization (levels=[5,5,5,5] -> 625 codes)."""

    def __init__(self, in_dim: int = 8, d_model: int = 64, n_slots: int = 4, fsq_levels: Tuple[int, ...] = (5, 5, 5, 5)):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_slots = n_slots
        self.fsq_levels = tuple(int(x) for x in fsq_levels)
        self.fsq_dim = len(self.fsq_levels)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.08)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.to_fsq = nn.Linear(d_model, self.fsq_dim)
        self.from_fsq = nn.Linear(self.fsq_dim, d_model)
        self.dec_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.dec_queries = nn.Parameter(torch.randn(1, 32, d_model) * 0.05)
        self.out_proj = nn.Linear(d_model, in_dim)
        self.register_buffer("_levels", torch.tensor(self.fsq_levels, dtype=torch.float32))
        basis = []
        mult = 1
        for lv in self.fsq_levels:
            basis.append(mult)
            mult *= lv
        self.register_buffer("_basis", torch.tensor(basis, dtype=torch.int64))

    def _quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        half = (self._levels - 1.0) * 0.5
        bounded = torch.tanh(z) * half
        rounded = torch.round(bounded)
        z_q = bounded + (rounded - bounded).detach()  # Straight-through estimator
        indices_per_dim = (rounded + half).to(torch.int64).clamp(min=0)
        token_ids = (indices_per_dim * self._basis).sum(dim=-1)
        return z_q / half.clamp_min(1.0), token_ids

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, _ = x.shape
        kv = self.in_proj(x)
        q = self.slot_queries.expand(B, -1, -1)
        slots, _ = self.cross_attn(q, kv, kv, need_weights=False)
        slots = self.norm1(slots + q)
        z_q, token_ids = self._quantize(self.to_fsq(slots))
        slot_latents = self.from_fsq(z_q)
        dq = self.dec_queries[:, :T, :].expand(B, -1, -1)
        if T > self.dec_queries.shape[1]:
            dq = F.interpolate(self.dec_queries.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2).expand(B, -1, -1)
        dec, _ = self.dec_attn(dq, slot_latents, slot_latents, need_weights=False)
        recon = self.out_proj(dec)
        return {"recon": recon, "token_ids": token_ids, "latent_64": slot_latents.mean(dim=1)}


class CounterfactualWorldDiffBlock(nn.Module):
    """Counterfactual 1-step rollout predicting next world state + pre-commit anomaly risk."""

    def __init__(self, state_dim: int = 8, action_dim: int = 6, d_model: int = 64):
        super().__init__()
        self.state_enc = nn.Linear(state_dim, d_model)
        self.act_enc = nn.Linear(action_dim, d_model)
        self.house_v = nn.Parameter(torch.randn(d_model))
        self.gate = nn.Linear(d_model * 2, d_model)
        self.mlp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.next_state_head = nn.Linear(d_model, state_dim)
        self.anomaly_head = nn.Linear(d_model, 1)

    def forward(self, state: torch.Tensor, diff_action: torch.Tensor) -> Dict[str, torch.Tensor]:
        hs = self.state_enc(state)
        ha = self.act_enc(diff_action)
        v = F.normalize(self.house_v, dim=-1, eps=1e-6)
        ha_rot = ha - 2.0 * (ha * v).sum(dim=-1, keepdim=True) * v
        g = torch.sigmoid(self.gate(torch.cat([hs, ha_rot], dim=-1)))
        h = hs + g * self.mlp(hs + ha_rot)
        next_state = state + self.next_state_head(h)
        anomaly_logit = self.anomaly_head(h)
        return {"next_state": next_state, "anomaly_logit": anomaly_logit, "anomaly_prob": torch.sigmoid(anomaly_logit)}


class HyperNetWorldLoRAGen(nn.Module):
    """Generates biome-isolated low-rank LoRA adapters (A [B,d,r], B [B,r,d]) per CereWorld."""

    def __init__(self, n_worlds: int = 6, d_model: int = 32, rank: int = 4):
        super().__init__()
        self.n_worlds = n_worlds
        self.d_model = d_model
        self.rank = rank
        self.world_emb = nn.Embedding(n_worlds, d_model)
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.pred_proj = nn.Linear(d_model, d_model, bias=False)
        self.err_proj = nn.Linear(d_model, d_model, bias=False)
        self.mem_proj = nn.Linear(d_model, d_model, bias=False)
        self.hyper_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.hyper_gate.bias)
        self.gen_a = nn.Linear(d_model, d_model * rank)
        self.gen_b = nn.Linear(d_model, rank * d_model)
        self.world_cls = nn.Linear(d_model * d_model, n_worlds)

    def forward(self, world_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = world_idx.shape[0]
        raw = self.world_emb(world_idx)
        h = self.norm(raw)
        mem = self.norm(self.world_emb.weight).mean(dim=0, keepdim=True).expand(B, -1)
        pred = self.pred_proj(mem)
        err = h - pred
        fused = self.err_proj(err) + self.mem_proj(mem)
        gate = torch.tanh(self.hyper_gate(h)) * 0.5
        ctx = raw + gate * self.out_proj(F.silu(fused))
        a = self.gen_a(ctx).view(B, self.d_model, self.rank) * 0.25
        b = self.gen_b(ctx).view(B, self.rank, self.d_model) * 0.25
        delta_w = torch.bmm(a, b)  # [B, d, d]
        cls_logits = self.world_cls(F.normalize(delta_w.flatten(1), dim=-1, eps=1e-6))
        return {"lora_a": a, "lora_b": b, "delta_w": delta_w, "cls_logits": cls_logits}


class Layer1SensoryBundle(nn.Module):
    def __init__(self):
        super().__init__()
        self.codec = FlightCodecFSQPerceiver()
        self.counterfactual = CounterfactualWorldDiffBlock()
        self.hypernet = HyperNetWorldLoRAGen()


def _make_flight_batch(batch_size: int, seq_len: int, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, seq_len).view(1, seq_len, 1)
    vel = torch.randn(batch_size, 1, 2, generator=gen) * 0.6
    start = torch.randn(batch_size, 1, 2, generator=gen) * 0.5
    pos = start + vel * t
    yaw = torch.atan2(vel[:, :, 0:1], vel[:, :, 1:2]).expand(-1, seq_len, -1) / math.pi
    spd = vel.norm(dim=-1, keepdim=True).expand(-1, seq_len, -1)
    hp = (1.0 - 0.3 * t * torch.rand(batch_size, 1, 1, generator=gen)).clamp(0.1, 1.0)
    lvl = (0.1 + 0.8 * t * torch.rand(batch_size, 1, 1, generator=gen)).clamp(0.0, 1.0)
    zone = torch.floor(t * 4.0) / 4.0 + torch.zeros(batch_size, seq_len, 1)
    hud = torch.ones(batch_size, seq_len, 1)
    return torch.cat([pos, yaw, spd, hp, lvl, zone, hud], dim=-1).to(dev)


def _make_counterfactual_batch(batch_size: int, gen: torch.Generator, dev: torch.device, action_excitation_sigma: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # state: [level_norm, xp_norm, fps_norm, stuck_pct, hud_sync, flow, frust, console_err]
    s = torch.rand(batch_size, 8, generator=gen)
    s[:, 2] = 0.6 + 0.4 * s[:, 2]  # healthy fps
    s[:, 3] = 0.1 * s[:, 3]        # low stuck
    s[:, 4] = 0.8 + 0.2 * s[:, 4]  # synced HUD
    s[:, 7] = 0.0
    # diff_action: [xp_delta, dmg_delta, spawn_delta, hud_sync_delta, lod_delta, cam_delta]
    a = torch.randn(batch_size, 6, generator=gen) * 0.25
    if action_excitation_sigma > 0.0:
        a = (a + action_excitation_sigma * torch.randn(batch_size, 6, generator=gen)).clamp(-3.0, 3.0)
    anomaly = (torch.rand(batch_size, 1, generator=gen) < 0.45).float()
    # Inject real buggy diff patterns (Lv.20 spike, FPS collapse, HUD break)
    bug_mask = anomaly.squeeze(-1) > 0.5
    if bug_mask.any():
        n_b = int(bug_mask.sum().item())
        kind = torch.randint(0, 3, (n_b,), generator=gen)
        a_bug = a[bug_mask].clone()
        a_bug[kind == 0, 0] = 2.2 + 0.5 * torch.rand((kind == 0).sum(), generator=gen)   # Lv.20 XP jump bug
        a_bug[kind == 1, 4] = -2.0 - 0.5 * torch.rand((kind == 1).sum(), generator=gen)  # LOD/FPS collapse
        a_bug[kind == 2, 3] = -1.8 - 0.4 * torch.rand((kind == 2).sum(), generator=gen)  # HUD desync bug
        a[bug_mask] = a_bug

    ns = s.clone()
    ns[:, 0] = (s[:, 0] + 0.15 * a[:, 0]).clamp(0.0, 2.0)
    ns[:, 2] = (s[:, 2] + 0.20 * a[:, 4]).clamp(0.05, 1.0)
    ns[:, 4] = (s[:, 4] + 0.35 * a[:, 3]).clamp(0.0, 1.0)
    ns[:, 6] = (s[:, 6] + 0.5 * anomaly.squeeze(-1)).clamp(0.0, 1.0)
    return s.to(dev), a.to(dev), ns.to(dev), anomaly.to(dev)


def train_layer1_sensory_slots(
    device: str = "auto",
    steps: int = 180,
    batch_size: int = 128,
    lr: float = 3e-3,
    ckpt_out: Path = DEFAULT_CKPT,
    manifest_out: Path = DEFAULT_MANIFEST,
) -> Dict[str, Any]:
    devname = _resolve_device(device)
    dev = torch.device(devname)
    assert_safe_target(ckpt_out, "layer1_ckpt")
    assert_safe_target(manifest_out, "layer1_manifest")

    bundle = Layer1SensoryBundle().to(dev)
    idm_head = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 3)).to(dev)
    causal_idx = torch.tensor([0, 3, 4], dtype=torch.long, device=dev)
    opt = torch.optim.AdamW(list(bundle.parameters()) + list(idm_head.parameters()), lr=lr)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(4242)

    for step in range(steps):
        lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr_t

        # 1. Codec FSQ Perceiver loss
        xf = _make_flight_batch(batch_size, 16, gen, dev)
        co = bundle.codec(xf)
        loss_codec = F.mse_loss(co["recon"], xf)

        # 2. Counterfactual world-diff rollout + anomaly loss
        s, a, ns, anom = _make_counterfactual_batch(batch_size, gen, dev, action_excitation_sigma=0.35)
        cf = bundle.counterfactual(s, a)
        loss_cf = F.mse_loss(cf["next_state"], ns) + F.binary_cross_entropy_with_logits(cf["anomaly_logit"], anom)

        # 3. HyperNet per-world LoRA classification + orthogonality loss
        w_idx = torch.arange(len(WORLD_IDS), device=dev).repeat((batch_size // len(WORLD_IDS)) + 1)[:batch_size]
        ho = bundle.hypernet(w_idx)
        loss_h_cls = F.cross_entropy(ho["cls_logits"], w_idx)
        w_all = bundle.hypernet(torch.arange(len(WORLD_IDS), device=dev))["delta_w"].flatten(1)
        w_norm = F.normalize(w_all, dim=-1, eps=1e-6)
        gram = w_norm @ w_norm.t()
        eye = torch.eye(len(WORLD_IDS), device=dev)
        loss_h_orth = ((gram - eye) ** 2).mean()

        # Training-only A2-JEPA IDM loss: anchor on true (s, ns) -> a and backprop through (s, pred) -> a
        # Only causal action dims [0, 3, 4] affect next_state; dims [1, 2, 5] are unobservable.
        a_obs = a.index_select(-1, causal_idx)
        loss_idm = 0.005 * F.mse_loss(idm_head(torch.cat([s, cf["next_state"]], dim=-1)), a_obs) + 0.1 * F.mse_loss(idm_head(torch.cat([s, ns], dim=-1)), a_obs)
        loss = loss_codec + loss_cf + loss_h_cls + 1.5 * loss_h_orth + loss_idm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Held-out evaluation
    bundle.eval()
    vgen = torch.Generator(device="cpu")
    vgen.manual_seed(9876)
    with torch.no_grad():
        vxf = _make_flight_batch(256, 16, vgen, dev)
        vco = bundle.codec(vxf)
        codec_mse = float(F.mse_loss(vco["recon"], vxf))
        unique_codes = int(torch.unique(vco["token_ids"]).numel())
        codebook_util = round(min(1.0, unique_codes / 64.0), 4)

        vs, va, vns, vanom = _make_counterfactual_batch(256, vgen, dev)
        vcf = bundle.counterfactual(vs, va)
        cf_mse = float(F.mse_loss(vcf["next_state"], vns))
        cf_auc = _roc_auc(vcf["anomaly_prob"], vanom)
        vcf_alt = bundle.counterfactual(vs, -va)
        counterfactual_shifted_goal_acc = float(((vcf["next_state"] - vns).pow(2).sum(-1) < (vcf_alt["next_state"] - vns).pow(2).sum(-1)).float().mean().item())

        w_eval = torch.arange(len(WORLD_IDS), device=dev)
        vh = bundle.hypernet(w_eval)
        h_acc = float((vh["cls_logits"].argmax(-1) == w_eval).float().mean())
        wf = F.normalize(vh["delta_w"].flatten(1), dim=-1, eps=1e-6)
        off_diag = (wf @ wf.t() - torch.eye(len(WORLD_IDS), device=dev)).abs().sum() / float(len(WORLD_IDS) * (len(WORLD_IDS) - 1))
        h_sep = round(1.0 - float(off_diag), 4)

    metrics = {
        "codec_mse": round(codec_mse, 5),
        "codec_unique_codes": unique_codes,
        "codec_codebook_util": codebook_util,
        "counterfactual_mse": round(cf_mse, 5),
        "counterfactual_anomaly_auc": round(cf_auc, 4),
        "counterfactual_shifted_goal_acc": round(counterfactual_shifted_goal_acc, 4),
        "hypernet_world_acc": round(h_acc, 4),
        "hypernet_orthogonality_sep": h_sep,
    }
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": SCHEMA, "state_dict": {k: v.detach().cpu() for k, v in bundle.state_dict().items()}, "metrics": metrics}, ckpt_out)
    manifest = {
        "schema": SCHEMA,
        "device": devname,
        "steps": steps,
        "checkpoint": str(ckpt_out),
        "slots": {
            "codec_fsq_perceiver": {"source": "codec_fsq_perceiver_bridge", "n_slots": 4, "vocab": 625, "latent_dim": 64},
            "counterfactual_world_diff": {"source": "counterfactual_ctrl_world_block", "state_dim": 8, "action_dim": 6},
            "hypernet_world_lora": {"source": "ext_llm_synth_hypernet_d4429070", "n_worlds": 6, "rank": 4},
            "human_tom_player_mind": {"source": "human_tom_mind_core.pt", "latent_dim": 64},
        },
        "metrics": metrics,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {"metrics": metrics, "checkpoint": str(ckpt_out), "manifest": str(manifest_out)}


_CACHED_BUNDLE: Optional[Tuple[Path, Layer1SensoryBundle, bool]] = None


def _get_bundle(ckpt_path: Path = DEFAULT_CKPT) -> Tuple[Layer1SensoryBundle, bool]:
    global _CACHED_BUNDLE
    p = Path(ckpt_path)
    if _CACHED_BUNDLE is not None and _CACHED_BUNDLE[0] == p:
        return _CACHED_BUNDLE[1], _CACHED_BUNDLE[2]
    b = Layer1SensoryBundle()
    loaded = False
    if p.is_file():
        obj = torch.load(p, map_location="cpu", weights_only=False)
        try:
            b.load_state_dict(obj["state_dict"], strict=True)
        except RuntimeError as exc:
            # Legacy checkpoint missing the d4429070 predictive-coding keys — lenient.
            # Dropping legacy ctx_proj weights alters outputs; warn so retraining is triggered.
            import warnings
            warnings.warn(
                f"Legacy checkpoint {p} lacks d4429070 predictive-coding keys ({exc}); "
                "loading with strict=False — retrain to restore full fidelity.",
                RuntimeWarning, stacklevel=2,
            )
            b.load_state_dict(obj["state_dict"], strict=False)
        loaded = True
    b.eval()
    _CACHED_BUNDLE = (p, b, loaded)
    return b, loaded


def score_world_diff_with_sensory_slots(
    world_id: str,
    flight_frames: Sequence[Sequence[float]],
    diff_features: Sequence[float],
    obs_history: Optional[Sequence[Sequence[float]]] = None,
    *,
    ckpt_path: Path = DEFAULT_CKPT,
) -> Dict[str, Any]:
    """<5ms CPU sensory-slot world-diff reviewer hook for micode & CereWorld."""
    bundle, loaded = _get_bundle(ckpt_path)
    t0 = time.perf_counter()
    rows = [[float(v) for v in r[:8]] + [0.0] * max(0, 8 - len(r)) for r in flight_frames[-16:]] or [[0.0] * 8]
    xf = torch.tensor([rows], dtype=torch.float32)
    cur_state = xf[:, -1, :]
    d_vec = [float(v) for v in diff_features[:6]] + [0.0] * max(0, 6 - len(diff_features))
    da = torch.tensor([d_vec], dtype=torch.float32)
    w_idx = torch.tensor([WORLD_TO_IDX.get(world_id, 0)], dtype=torch.long)

    with torch.no_grad():
        co = bundle.codec(xf)
        cf = bundle.counterfactual(cur_state, da)
        ho = bundle.hypernet(w_idx)

    tom_out: Dict[str, Any] = {"neural_loaded": False}
    try:
        from cereworld_human_tom_mind_core import HumanToMInferenceEngine
        tom_eng = HumanToMInferenceEngine()
        tom_out = tom_eng.infer_step(obs_history or [[0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.2, 0.2, 0.5]])
    except Exception:
        pass

    risk = round(float(cf["anomaly_prob"][0, 0]), 4)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "schema": SCHEMA,
        "world_id": world_id,
        "trained_ckpt": loaded,
        "fsq_tokens": [int(x) for x in co["token_ids"][0].tolist()],
        "counterfactual_anomaly_risk": risk,
        "counterfactual_pass": risk < 0.55,
        "world_lora_norm": round(float(ho["delta_w"][0].norm()), 4),
        "human_tom": tom_out,
        "latency_ms": latency_ms,
        "verdict": "PASS" if risk < 0.55 else "FLAG_ANOMALY",
    }


def bench_layer1_sensory_slots(ckpt_path: Path = DEFAULT_CKPT) -> Dict[str, Any]:
    bundle, loaded = _get_bundle(ckpt_path)
    clean_frames = [[0.1 * i, 0.05 * i, 0.2, 0.4, 0.9, 0.2, 0.25, 1.0] for i in range(8)]
    _ = score_world_diff_with_sensory_slots("neon_harbor", clean_frames, [0.1, 0.0, 0.0, 0.1, 0.0, 0.1], ckpt_path=ckpt_path)
    clean_res = score_world_diff_with_sensory_slots("neon_harbor", clean_frames, [0.1, 0.0, 0.0, 0.1, 0.0, 0.1], ckpt_path=ckpt_path)
    buggy_res = score_world_diff_with_sensory_slots("neon_harbor", clean_frames, [2.5, 0.0, 0.0, -2.0, -2.2, 0.0], ckpt_path=ckpt_path)
    with torch.no_grad():
        w_eval = torch.arange(len(WORLD_IDS))
        vh = bundle.hypernet(w_eval)
        h_acc = float((vh["cls_logits"].argmax(-1) == w_eval).float().mean())
    checks = {
        "fsq_4_tokens": len(clean_res["fsq_tokens"]) == 4,
        "buggy_higher_risk": buggy_res["counterfactual_anomaly_risk"] > clean_res["counterfactual_anomaly_risk"],
        "hypernet_world_sep": h_acc >= 0.80 or not loaded,
        "latency_under_15ms": clean_res["latency_ms"] < 15.0,
    }
    passed = all(checks.values())
    return {
        "schema": SCHEMA,
        "pass": passed,
        "score_100": round(100.0 * sum(checks.values()) / len(checks), 1),
        "trained_ckpt": loaded,
        "clean_risk": clean_res["counterfactual_anomaly_risk"],
        "buggy_risk": buggy_res["counterfactual_anomaly_risk"],
        "hypernet_world_acc": round(h_acc, 4),
        "latency_ms": clean_res["latency_ms"],
        "checks": checks,
        "WrongAcc": 0 if passed else 1,
    }


def get_stage4_gen_champions(device: str = "cpu") -> Dict[str, Any]:
    """Fail-soft loader for the 8 generative / sensory / world / VLA / graft Stage-4 slots.

    JSON-safe: never raises, never returns nn.Module objects. Returns
    ``{"loaded_count": int, "slots": {name: {"loaded": bool, ...}}}``; unavailable stage4 dir or
    import marks every slot ``{"loaded": False, "error": ...}``."""
    out: Dict[str, Any] = {"loaded_count": 0, "slots": {}}
    slots = (
        "sensory_image_2d_dit",
        "sensory_diffusion_flow",
        "temporal_video_av_dit",
        "rigging_geom_3d_motion",
        "codec_fsq_bridge",
        "olm_jepa_pde",
        "vla_motor_champion",
        "frozen_backbone_graft_champion",
    )
    try:
        eval_dir = str(THIS_DIR.parent / "forge_inkling_eval")
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        from archevolve_stage4_promoter import load_stage4_champion_operator
        for slot in slots:
            info = load_stage4_champion_operator(slot, device=device)
            info = {k: v for k, v in info.items() if k != "module"}
            out["slots"][slot] = {"loaded": bool(info.get("available")), **{k: v for k, v in info.items() if k != "available"}}
            if info.get("available"):
                out["loaded_count"] += 1
    except Exception as exc:
        for slot in slots:
            out["slots"][slot] = {"loaded": False, "error": str(exc)[:200]}
    return out


def eight_frame_temporal_fitness(frames: Optional[Sequence[Any]] = None, *, photorealism: float = 1.0,
                                 identity_ssim: float = 1.0, contact_shadow_lock: float = 1.0,
                                 temporal_stability: float = 1.0, ms: float = 1.0) -> Dict[str, Any]:
    """8-frame temporal fitness = Photorealism x Identity_SSIM x ContactShadow_Lock x Temporal_Stability / ms.
    If frames given (8 arrays), derive stability from mean abs frame diff and photorealism from mean brightness."""
    if frames is not None:
        if len(frames) != 8:
            raise ValueError("need exactly 8 frames")
        import numpy as _np
        stack = _np.stack([_np.asarray(f, dtype=float) for f in frames])
        temporal_stability = float(1.0 - min(1.0, float(_np.mean(_np.abs(_np.diff(stack, axis=0))))))
        photorealism = float(min(1.0, float(_np.clip(stack.mean(), 0.0, 1.0))))
    if ms <= 0:
        raise ValueError("ms must be > 0")
    fitness = float(photorealism * identity_ssim * contact_shadow_lock * temporal_stability / ms)
    return {"schema": SCHEMA, "frames": 8, "photorealism": photorealism, "identity_ssim": identity_ssim,
            "contact_shadow_lock": contact_shadow_lock, "temporal_stability": temporal_stability,
            "ms": ms, "fitness": fitness}

def run_self_test() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ae_l1_st_") as td:
        ckpt = Path(td) / "l1.pt"
        man = Path(td) / "l1.json"
        tr = train_layer1_sensory_slots(device="cpu", steps=25, batch_size=64, ckpt_out=ckpt, manifest_out=man)
        br = bench_layer1_sensory_slots(ckpt_path=ckpt)
    gen_ch = get_stage4_gen_champions("cpu")
    assert "loaded_count" in gen_ch and "slots" in gen_ch and len(gen_ch["slots"]) == 8
    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "test")
    except Exception:
        refused = True
    checks = {**br["checks"], "anomaly_auc_gt_0_75": tr["metrics"]["counterfactual_anomaly_auc"] > 0.75, "safety_refuses_baseline": refused}
    ok = all(checks.values())
    return {"schema": SCHEMA, "self_test_pass": ok, "WrongAcc": 0 if ok else 1, "metrics": tr["metrics"], "checks": checks}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Layer 1 ArchEvolve CereWorld Sensory & Graft Slots")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test(); print(json.dumps(res, indent=2)); return 0 if res["WrongAcc"] == 0 else 1
    if args.train:
        res = train_layer1_sensory_slots(device=args.device, steps=args.steps); print(json.dumps(res, indent=2)); return 0
    if args.bench:
        res = bench_layer1_sensory_slots(); print(json.dumps(res, indent=2)); return 0 if res["pass"] else 1
    ap.error("choose --self-test, --train, or --bench")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
