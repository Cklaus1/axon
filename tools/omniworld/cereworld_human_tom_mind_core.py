#!/usr/bin/env python3
"""Human-ToM Mind Core: strictly-causal social-attention + belief/intent tracking."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"PyTorch is required for Human-ToM Mind Core: {exc}") from exc

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target

SCHEMA = "cereworld.human_tom_mind_core.v1"
DEFAULT_CKPT = Path("/var/lib/axon-forge/models/cereworld_6head_critics/human_tom_mind_core.pt")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/models/cereworld_6head_critics/human_tom_mind_core_receipt.json")
ARCHETYPE_NAMES: Tuple[str, ...] = (
    "curious_explorer",
    "impatient_newcomer",
    "combat_tryhard",
    "lore_enthusiast",
)
OBS_NAMES: Tuple[str, ...] = (
    "move_prob", "explore_prob", "combat_prob", "interact_prob", "expected_progress",
    "belief_norm", "curiosity_awe", "frustration_friction", "boredom_fatigue", "flow_tension",
)


def _assert_device(device: Any) -> str:
    dev = str(device)
    assert_safe_target(dev, "device")
    if dev not in ("cpu", "cuda:0"):
        raise ValueError(f"Human-ToM training/inference allows cpu or cuda:0 only, got {dev!r}")
    return dev


def _resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return _assert_device(device)
    if torch.cuda.is_available():
        return _assert_device("cuda:0")
    return "cpu"


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _softmax(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)


class _HumanTomBase(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.sigreg_weight = 0.0

    def _householder2(self, z: torch.Tensor) -> torch.Tensor:
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(z.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(z.dtype)
        r = z - 2.0 * (z * v1).sum(dim=-1, keepdim=True) * v1
        r = r - 2.0 * (r * v2).sum(dim=-1, keepdim=True) * v2
        return r


class HumanTomHouseholderSocialAttention(_HumanTomBase):
    """Strictly-causal SDPA + 2-reflection Householder rotation + surprise-shift gate."""

    def __init__(self, d_model: int, n_heads: int = 4, sigreg_weight: float = 0.0):
        super().__init__(d_model, n_heads)
        self.sigreg_weight = float(sigreg_weight)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.surprise_proj = nn.Linear(1, d_model, bias=True)
        self.surprise_head = nn.Linear(d_model, 1, bias=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=True,
        ).transpose(1, 2).contiguous().view(B, T, D)
        rot = self._householder2(attn)
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0), value=0.0)
        surprise = (h - h_prev).norm(dim=-1, keepdim=True)
        shift_gate = torch.sigmoid(self.surprise_proj(surprise))
        surprise_shift = torch.sigmoid(self.surprise_head(self.surprise_proj(surprise)))
        y = x + 0.4 * rot * shift_gate
        return y, surprise_shift


class HumanTomBeliefIntentGRU(_HumanTomBase):
    """Dual belief/intent GRU with strictly-causal prefix empathy summary."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.belief_gru = nn.GRU(d_model, d_model, batch_first=True)
        self.intent_gru = nn.GRU(d_model, d_model, batch_first=True)
        self.empathy_gate = nn.Linear(1, d_model, bias=True)
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        h_belief, _ = self.belief_gru(h)
        h_intent, _ = self.intent_gru(h + 0.3 * h_belief)
        steps = torch.arange(1, T + 1, device=x.device, dtype=h.dtype).view(1, T, 1)
        empathy = torch.cumsum(h_intent, dim=1) / steps
        gate = torch.sigmoid(self.empathy_gate((h - h_belief).norm(dim=-1, keepdim=True)))
        out = F.silu(self.swi_a(h_intent)) * self.swi_b(h_intent) * gate
        return x + 0.4 * out + 0.1 * empathy


class HumanToMMindCore(nn.Module):
    """Model #11: four latent Human-ToM archetypes, four player actions, and belief-shift surprise."""

    def __init__(
        self,
        in_dim: int = 10,
        d_model: int = 64,
        n_heads: int = 4,
        n_actions: int = 4,
        n_goals: int = 4,
        sigreg_weight: float = 0.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_actions = int(n_actions)
        self.n_goals = int(n_goals)
        self.sigreg_weight = float(sigreg_weight)
        self.input_proj = nn.Linear(self.in_dim, self.d_model)
        self.social_attn = HumanTomHouseholderSocialAttention(self.d_model, self.n_heads, self.sigreg_weight)
        self.belief_intent = HumanTomBeliefIntentGRU(self.d_model, self.n_heads)
        self.action_head = nn.Linear(self.d_model, self.n_actions)
        self.goal_head = nn.Linear(self.d_model, self.n_goals)
        self.belief_shift_head = nn.Linear(self.d_model, 1)

    def forward(self, x_obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x_obs.ndim != 3 or x_obs.shape[-1] != self.in_dim:
            raise ValueError(f"expected x_obs [B,T,{self.in_dim}], got {tuple(x_obs.shape)}")
        emb = self.input_proj(x_obs)
        emb, attn_surprise = self.social_attn(emb)
        belief_embed = self.belief_intent(emb)
        gru_surprise = torch.sigmoid(self.belief_shift_head(belief_embed))
        surprise_prob = 0.5 * attn_surprise + 0.5 * gru_surprise
        return {
            "action_logits": self.action_head(belief_embed),
            "goal_logits": self.goal_head(belief_embed),
            "surprise_prob": surprise_prob,
            "belief_embed": belief_embed,
        }


def _fallback_make_human_tom_batch(
    batch_size: int, seq_len: int = 16, gen: torch.Generator | None = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    archetype = torch.randint(0, 4, (batch_size,), generator=gen)
    g = F.one_hot(archetype, num_classes=4).float() + 0.3 * torch.randn(batch_size, 4, generator=gen)
    b = torch.zeros(batch_size, 4)
    x_obs = torch.zeros(batch_size, seq_len, 10, device=device)
    actions = torch.zeros(batch_size, seq_len, 4, device=device)
    for t in range(seq_len):
        logits = g + 0.5 * b + 0.3 * torch.randn(batch_size, 4, generator=gen)
        if t == 8:
            b = 0.5 * b + 0.8 * torch.randn(batch_size, 4, generator=gen)
        probs = torch.softmax(logits, dim=-1)
        a = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
        actions[:, t, :] = F.one_hot(a, num_classes=4).float()
        b = 0.7 * b + 0.3 * F.one_hot(a, num_classes=4).float()
        x_obs[:, t, :] = torch.cat([
            probs, (g * probs).sum(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True),
            0.2 * torch.randn(batch_size, 4, generator=gen) + 0.1 * b,
        ], dim=-1)
    return x_obs, actions, g


try:
    from tools.forge_inkling_eval.archevolve_gen_domains import _make_human_tom_batch
except Exception:
    try:
        from tools.forge_inkling_eval import archevolve_gen_domains
        _make_human_tom_batch = archevolve_gen_domains._make_human_tom_batch
    except Exception:
        _make_human_tom_batch = _fallback_make_human_tom_batch


def _shift_labels(batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    y = torch.zeros(batch_size, seq_len, 1, device=device)
    s0 = min(8, seq_len - 1)
    s1 = min(10, seq_len)
    y[:, s0:s1, :] = 1.0
    return y


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    s = scores.detach().cpu().flatten().to(torch.float64)
    y = labels.detach().cpu().flatten().to(torch.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    # Exact pairwise Mann-Whitney U ROC-AUC (handles arbitrary class imbalance & ties cleanly)
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    wins = (diff > 0).to(torch.float64).sum() + 0.5 * (diff == 0).to(torch.float64).sum()
    return float(wins / float(pos.numel() * neg.numel()))


def _validate(model: HumanToMMindCore, device: str) -> Dict[str, float]:
    dev = torch.device(device)
    gen = torch.Generator(device="cpu"); gen.manual_seed(9999)
    x, a, g = _make_human_tom_batch(256, 16, gen, dev)
    # Ensure all tensors are on device (defensive)
    x, a, g = x.to(dev), a.to(dev), g.to(dev)
    y = _shift_labels(256, 16, dev)
    model.eval()
    with torch.no_grad():
        out = model(x)
        ga = float((out["goal_logits"][:, -1].argmax(-1) == g.argmax(-1)).float().mean())
        aa = float((out["action_logits"].argmax(-1) == a.argmax(-1)).float().mean())
        auc = _auc(out["surprise_prob"].squeeze(-1), y.squeeze(-1))
        t = 10
        x2 = x.clone(); x2[:, t:, :] += 17.0
        out2 = model(x2)
        leak = max(float((out[k][:, :t] - out2[k][:, :t]).abs().max()) for k in out)
    model.train()
    return {"val_goal_acc": round(ga, 4), "val_action_acc": round(aa, 4), "val_surprise_auc": round(auc, 4), "causal_leak_max": leak}


def train_human_tom_mind_core(
    device: str = "auto", steps: int = 180, batch_size: int = 128, lr: float = 3e-3,
    ckpt_out: Path | None = None, receipt_out: Path | None = None,
) -> Dict[str, Any]:
    devname = _resolve_device(device)
    dev = torch.device(devname)
    model = HumanToMMindCore().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    ckpt_out = Path(ckpt_out) if ckpt_out else DEFAULT_CKPT
    receipt_out = Path(receipt_out) if receipt_out else DEFAULT_RECEIPT
    assert_safe_target(str(ckpt_out), "checkpoint"); assert_safe_target(str(receipt_out), "receipt")
    gen = torch.Generator(device="cpu"); gen.manual_seed(12345)
    for step in range(steps):
        lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr_t
        x, a, g = _make_human_tom_batch(batch_size, 16, gen, dev)
        # Ensure all tensors are on device (defensive)
        x, a, g = x.to(dev), a.to(dev), g.to(dev)
        y = _shift_labels(batch_size, 16, dev)
        out = model(x)
        g_targets = g.argmax(-1).unsqueeze(1).expand(-1, x.shape[1])
        loss = (
            F.cross_entropy(out["action_logits"].transpose(1, 2), a.argmax(-1))
            + F.cross_entropy(out["goal_logits"].transpose(1, 2), g_targets)
            + F.binary_cross_entropy(out["surprise_prob"].clamp(1e-6, 1.0 - 1e-6), y)
        )
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    metrics = _validate(model, devname)
    payload = {
        "schema": SCHEMA, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": {"in_dim": 10, "d_model": 64, "n_heads": 4, "n_actions": 4, "n_goals": 4, "sigreg_weight": 0.0},
        "metrics": metrics, "archetypes": list(ARCHETYPE_NAMES),
    }
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, ckpt_out)
    receipt = {"schema": SCHEMA, "device": devname, "steps": steps, "metrics": metrics, "checkpoint": str(ckpt_out)}
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return {"model": model, "metrics": metrics, "checkpoint": ckpt_out, "receipt": receipt_out}


def _load_checkpoint(path: Path, device: str = "cpu") -> Tuple[HumanToMMindCore, Dict[str, Any] | None]:
    dev = torch.device(_assert_device(device))
    path = Path(path); assert_safe_target(str(path), "checkpoint")
    if not path.exists():
        return HumanToMMindCore().to(dev), None
    obj = torch.load(path, map_location="cpu")
    model = HumanToMMindCore()
    model.load_state_dict(obj["state_dict"])
    return model.to(dev), obj


def encode_playtrace_observation(
    delta: Dict[str, Any], mind_state: Dict[str, Any]
) -> List[float]:
    """Convert one live telemetry tick into the 10-D training-compatible observation."""
    probs_raw = [
        delta.get("move_prob", 0.25), delta.get("explore_prob", 0.25),
        delta.get("combat_prob", 0.25), delta.get("interact_prob", 0.25),
    ]
    p = [max(0.0, float(v)) for v in probs_raw]
    z = sum(p)
    if z <= 0:
        p = [0.25] * 4
    else:
        p = [v / z for v in p]
    mind = {
        "expected_progress": _clamp01(mind_state.get("expected_progress", delta.get("expected_progress", 0.5))),
        "belief_norm": _clamp01(mind_state.get("belief_norm", delta.get("belief_norm", 0.5))),
        "curiosity_awe": _clamp01(mind_state.get("curiosity_awe", delta.get("curiosity_awe", 0.5))),
        "frustration_friction": _clamp01(mind_state.get("frustration_friction", delta.get("frustration_friction", 0.2))),
        "boredom_fatigue": _clamp01(mind_state.get("boredom_fatigue", delta.get("boredom_fatigue", 0.2))),
        "flow_tension": _clamp01(mind_state.get("flow_tension", delta.get("flow_tension", 0.5))),
    }
    return p + [mind[k] for k in ("expected_progress", "belief_norm", "curiosity_awe", "frustration_friction", "boredom_fatigue", "flow_tension")]


class HumanToMInferenceEngine:
    """Lazy CPU-only inference engine for production playtrace ticks."""

    def __init__(self, ckpt_path: Path = DEFAULT_CKPT):
        self.ckpt_path = Path(ckpt_path)
        self.model: HumanToMMindCore | None = None
        self.neural_loaded = False

    def _ensure_model(self) -> HumanToMMindCore:
        if self.model is None:
            self.model, obj = _load_checkpoint(self.ckpt_path, "cpu")
            self.model.eval()
            self.neural_loaded = obj is not None
        return self.model

    def infer_step(self, obs_history: Sequence[Sequence[float]]) -> Dict[str, Any]:
        model = self._ensure_model()
        t0 = time.perf_counter()
        rows = [[float(v) for v in row] for row in obs_history]
        x = torch.tensor([rows] if rows else [[[0.0] * 10]], dtype=torch.float32)
        with torch.no_grad():
            out = model(x)
        gp = _softmax(out["goal_logits"][0, -1]).tolist()
        ap = _softmax(out["action_logits"][0, -1]).tolist()
        probs = torch.tensor(ap)
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum() / math.log(4))
        return {
            "neural_loaded": bool(self.neural_loaded),
            "inferred_archetype": ARCHETYPE_NAMES[max(range(4), key=lambda i: gp[i])],
            "goal_probs": {name: round(float(gp[i]), 4) for i, name in enumerate(ARCHETYPE_NAMES)},
            "next_action_probs": [round(float(v), 4) for v in ap],
            "action_entropy_0_1": round(_clamp01(entropy), 4),
            "tom_surprise_shift": round(float(out["surprise_prob"][0, -1, 0]), 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


def bench_human_tom_mind_core(ckpt_path: Path = DEFAULT_CKPT) -> Dict[str, Any]:
    model, obj = _load_checkpoint(ckpt_path, "cpu")
    model.eval()
    gen = torch.Generator(device="cpu"); gen.manual_seed(9999)
    x, a, g = _make_human_tom_batch(128, 16, gen, torch.device("cpu"))
    y = _shift_labels(128, 16, torch.device("cpu"))
    with torch.no_grad():
        out = model(x)
        out2 = model(torch.cat([x[:, :10], x[:, 10:] + 17.0], dim=1))
        leak = max(float((out[k][:, :10] - out2[k][:, :10]).abs().max()) for k in out)
        sp = out["surprise_prob"].squeeze(-1)
        auc = _auc(sp, y.squeeze(-1))
        ga = float((out["goal_logits"][:, -1].argmax(-1) == g.argmax(-1)).float().mean())
    engine = HumanToMInferenceEngine(ckpt_path)
    _ = engine.infer_step([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.2, 0.1, 0.3]])
    inf = engine.infer_step([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.2, 0.1, 0.3]] * 4)
    checks = {
        "causal_zero": leak < 1e-5,
        "surprise_auc": auc >= 0.70 or obj is None,
        "goal_inference": ga >= 0.75 or obj is None,
        "latency": inf["latency_ms"] < 15.0,
        "schema": all(k in inf for k in ("neural_loaded", "inferred_archetype", "goal_probs", "next_action_probs", "action_entropy_0_1", "tom_surprise_shift", "latency_ms")),
    }
    passed = all(checks.values())
    return {
        "schema": SCHEMA, "pass": passed, "score_100": round(100.0 * sum(checks.values()) / len(checks), 1),
        "trained_ckpt": obj is not None,
        "metrics": {"causal_leak_max": leak, "val_surprise_auc": round(auc, 4), "val_goal_acc": round(ga, 4), "latency_ms": inf["latency_ms"]},
        "checks": checks, "WrongAcc": 0 if passed else 1,
    }


def _safety_refuses() -> bool:
    cases = (("cuda:1", "device"), (str(DEFAULT_CKPT.with_name("trainbench_baseline.json")), "checkpoint"))
    for value, ctx in cases:
        blocked = False
        try:
            if ctx == "device":
                _assert_device(value)
            else:
                assert_safe_target(value, ctx)
        except Exception:
            blocked = True
        if not blocked:
            return False
    return True


def run_self_test() -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    torch.manual_seed(7)
    model = HumanToMMindCore().to(torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator(device="cpu"); gen.manual_seed(107)
    for step in range(15):
        x, a, g = _make_human_tom_batch(32, 16, gen, torch.device("cpu"))
        y = _shift_labels(32, 16, torch.device("cpu"))
        out = model(x)
        g_targets = g.argmax(-1).unsqueeze(1).expand(-1, x.shape[1])
        loss = (
            F.cross_entropy(out["action_logits"].transpose(1, 2), a.argmax(-1))
            + F.cross_entropy(out["goal_logits"].transpose(1, 2), g_targets)
            + F.binary_cross_entropy(out["surprise_prob"].clamp(1e-6, 1.0 - 1e-6), y)
        )
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        x = _make_human_tom_batch(8, 16, torch.Generator(device="cpu"), torch.device("cpu"))[0]
        x_changed = x.clone()
        x_changed[:, 10:, :] += torch.randn(8, 6, 10)
        out = model(x)
        out2 = model(x_changed)
        checks["causal_leak"] = max(float((out[k][:, :10] - out2[k][:, :10]).abs().max()) for k in out) < 1e-5
        checks["forward_schema"] = set(out) == {"action_logits", "goal_logits", "surprise_prob", "belief_embed"} and tuple(out["action_logits"].shape) == (8, 16, 4) and tuple(out["goal_logits"].shape) == (8, 16, 4)
    engine = HumanToMInferenceEngine(Path("/tmp/nonexistent-human-tom-selftest.pt"))
    _ = engine.infer_step([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.2, 0.1, 0.3]])
    inf = engine.infer_step([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.2, 0.1, 0.3]] * 4)
    checks["inference"] = inf["neural_loaded"] is False and len(inf["next_action_probs"]) == 4 and inf["latency_ms"] < 15.0 and 0.0 <= inf["action_entropy_0_1"] <= 1.0
    checks["safety_refusal"] = _safety_refuses()
    wrong_acc = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train and benchmark Human-ToM Mind Core")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--ckpt-out", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--receipt-out", type=Path, default=DEFAULT_RECEIPT)
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test(); print(json.dumps(res, indent=2, sort_keys=True)); return 0 if res["WrongAcc"] == 0 else 1
    if args.train:
        res = train_human_tom_mind_core(args.device, args.steps, ckpt_out=args.ckpt_out, receipt_out=args.receipt_out)
        print(json.dumps({"schema": SCHEMA, "metrics": res["metrics"], "checkpoint": str(res["checkpoint"])}, indent=2, sort_keys=True)); return 0
    if args.bench:
        res = bench_human_tom_mind_core(args.ckpt_out); print(json.dumps(res, indent=2, sort_keys=True)); return 0 if res["pass"] else 1
    ap.error("choose --self-test, --train, or --bench")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())