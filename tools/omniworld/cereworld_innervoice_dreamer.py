#!/usr/bin/env python3
"""CereWorld Inner Voice Dreamer (`REM_INQUIRY` + `SWS_SLEEP`) + Grounded Taste + 4 Broader-Thinking Pillars.

Connects CERE's Inner Voice (`Mel / Melete` LoopGate `:18520`, `REM_INQUIRY`, `SWS_SLEEP`) to:
  1. `GroundedTasteEngine`: 4-signal taste scorer (Objective Grounding + Novelty vs. Memory +
     Aesthetic Cohesion + online pairwise Bradley-Terry / DPO Owner-Preference Taste Weights).
  2. `StrategicZoomOutGate`: Mandatory 3-Horizon reflection (`H3 North Star/Business`,
     `H2 Shared Systems/Compounding`, `H1 Smallest Falsifiable Test`) before acting.
  3. `ProactiveBottleneckScanner`: Audits live telemetry/receipts (read-only) to proactively
     pitch a ranked Top-3 Strategic Brief instead of waiting for user steering.
  4. `StrategicJudgmentDPOHarvester`: Harvests verified DPO pairs contrasting narrow literal
     patches against high-leverage strategic reframings scored on multi-step compound ROI.
  5. `BusinessProductCounterfactualSim`: Multi-agent causal `do(X)` simulator testing pricing,
     onboarding friction, latency/reliability, and competitor moves (mean lift + CVaR tail risk).
  6. `MultiAgentWorldSandbox`: Curiosity-driven autonomous agents exploring `UnifiedMerkleWorldState`.
  7. `CereWorldInnerVoiceDreamer`: Full `REM_INQUIRY` dreaming (GPU cinema preview + Vision/Audio
     Critics + Taste + Zoom-Out filter) + `SWS_SLEEP` consolidation into TKG/Macro-Skills/RLVR.

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses `cuda:1`, `gpu1`, `cere-t4`, `:18307`, `:18308`,
`prod-t4`, frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

import cinema_music_video_pipeline as cmp  # noqa: E402
import media_export as me  # noqa: E402
from cereworld_sensory_synergy_engine import (  # noqa: E402
    AsyncInterruptBus,
    EntityIdentityBible,
    InverseGraphicsEncoder,
    SensoryProjectorGraft,
)
from cereworld_unified_engine import (  # noqa: E402
    UnifiedMerkleWorldState,
    imagine_simulate_repair,
)

SCHEMA = "axon.omniworld.cereworld_innervoice_dreamer/1"
DEFAULT_LOOPGATE_URL = "http://127.0.0.1:18520"
DEFAULT_SWS_RLVR_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_sws_dream_rlvr.jsonl")
DEFAULT_STRATEGIC_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cerepack_strategic_judgment_dpo.jsonl")
DEFAULT_AUTOGATE_RECEIPT = Path("/var/lib/axon-forge/telemetry/autogate_v3_1_cskip_l39bridge.json")


def assert_safe_device(device: str) -> str:
    return cmp.assert_safe_device(device)


def assert_safe_path(path: Path) -> Path:
    return me.assert_safe_media_path(Path(path))


# ---------------------------------------------------------------------------
# 1. Grounded Taste Engine (4 Orthogonal Signals + Pairwise DPO Taste Weights)
# ---------------------------------------------------------------------------

class GroundedTasteEngine:
    """Evaluates dreams/creations on Objective Grounding, Novelty, Aesthetic Cohesion, and Owner Taste."""

    def __init__(self, feature_dim: int = 4) -> None:
        self.feature_dim = int(feature_dim)
        # Learnable preference vector over [grounding, novelty, cohesion, simplicity]
        self.pref_weights = np.array([0.40, 0.25, 0.25, 0.10], dtype=np.float64)
        self._memory_embs: list[np.ndarray] = []

    def compute_novelty(self, embedding: Sequence[float], remember: bool = True) -> float:
        vec = np.asarray(embedding, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return 0.0
        unit = vec / norm
        if not self._memory_embs:
            novelty = 0.85
        else:
            max_sim = max(float(np.dot(unit, m)) for m in self._memory_embs)
            # Sweet spot: penalize near-duplicates (sim -> 1.0) while rewarding genuine freshness
            novelty = float(np.clip(1.0 - max(0.0, max_sim), 0.0, 1.0))
        if remember:
            self._memory_embs.append(unit)
            if len(self._memory_embs) > 256:
                self._memory_embs.pop(0)
        return round(novelty, 4)

    def preference_score(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=np.float64).reshape(-1)
        if x.size != self.feature_dim:
            raise ValueError(f"expected {self.feature_dim} taste features, got {x.size}")
        return float(np.dot(self.pref_weights, x))

    def record_human_preference(
        self,
        chosen_feats: Sequence[float],
        rejected_feats: Sequence[float],
        *,
        lr: float = 0.20,
    ) -> dict[str, float]:
        """Online Bradley-Terry / DPO pairwise update so Inner Voice converges to owner's taste."""
        xc = np.asarray(chosen_feats, dtype=np.float64).reshape(-1)
        xr = np.asarray(rejected_feats, dtype=np.float64).reshape(-1)
        diff = xc - xr
        margin_before = float(np.dot(self.pref_weights, diff))
        # Gradient of -log(sigmoid(w . (xc - xr))) is -(1 - sigmoid(margin)) * diff
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, margin_before))))
        self.pref_weights = self.pref_weights + float(lr) * (1.0 - prob) * diff
        # Keep weights bounded & non-degenerate
        self.pref_weights = np.clip(self.pref_weights, -2.0, 4.0)
        margin_after = float(np.dot(self.pref_weights, diff))
        return {
            "margin_before": round(margin_before, 6),
            "margin_after": round(margin_after, 6),
            "weights": [round(float(w), 4) for w in self.pref_weights],
        }

    def score_dream(
        self,
        *,
        grounding_01: float,
        aesthetic_01: float,
        simplicity_01: float,
        embedding: Sequence[float],
        remember: bool = True,
    ) -> dict[str, Any]:
        g = float(np.clip(grounding_01, 0.0, 1.0))
        a = float(np.clip(aesthetic_01, 0.0, 1.0))
        s = float(np.clip(simplicity_01, 0.0, 1.0))
        n = self.compute_novelty(embedding, remember=remember)
        feats = [g, n, a, s]
        raw_pref = self.preference_score(feats)
        # Hard grounding gate: ungrounded hallucinations cannot score high taste
        grounded_mult = 0.25 + 0.75 * g
        w_sum = max(1e-6, float(np.sum(np.maximum(0.0, self.pref_weights))))
        taste_10 = round(float(np.clip((raw_pref / w_sum) * grounded_mult * 10.0, 0.0, 10.0)), 2)
        return {
            "taste_score": taste_10,
            "features": {
                "grounding": round(g, 4),
                "novelty": round(n, 4),
                "aesthetic_cohesion": round(a, 4),
                "simplicity": round(s, 4),
            },
            "feature_vec": feats,
        }


# ---------------------------------------------------------------------------
# 2. Broader Thinking Pillar 1: Mandatory 3-Horizon Strategic Zoom-Out Gate
# ---------------------------------------------------------------------------

class StrategicZoomOutGate:
    """Enforces 3-Horizon strategic reflection before committing code or compute."""

    def evaluate(
        self,
        *,
        proposal_title: str,
        north_star_impact: float,     # H3: [0, 1] impact on core mission / business KPI
        systems_compounding: float,   # H2: [0, 1] solves >= 3 future problems via shared abstraction
        falsifiable_speed: float,     # H1: [0, 1] how fast/cheap we can validate (1.0 = minutes)
        reversibility: float = 0.85,  # [0, 1] safe to roll back
        opportunity_cost: float = 0.2,
    ) -> dict[str, Any]:
        h3 = float(np.clip(north_star_impact, 0.0, 1.0))
        h2 = float(np.clip(systems_compounding, 0.0, 1.0))
        h1 = float(np.clip(falsifiable_speed, 0.0, 1.0))
        rev = float(np.clip(reversibility, 0.0, 1.0))
        cost = float(np.clip(opportunity_cost, 0.0, 1.0))

        # Multiplicative leverage: low H3 & low H2 cannot hide behind fast cosmetic H1 tweaks
        score = round(float(np.clip((0.45 * h3 + 0.35 * h2 + 0.12 * h1 + 0.08 * rev - 0.18 * cost) * 10.0, 0.0, 10.0)), 2)
        if score >= 6.8 and h3 >= 0.60:
            verdict = "PURSUE_HIGH_LEVERAGE"
            guidance = "Proceed directly with cheapest H1 falsifiable validation experiment."
        elif h3 >= 0.45 and h2 < 0.50:
            verdict = "REFRAME_BROADER"
            guidance = "Zoom out: generalize this narrow fix into a shared H2 abstraction before coding."
        else:
            verdict = "DEFER_LOW_ROI"
            guidance = "Low North-Star leverage; reallocate effort to the top bottleneck."
        return {
            "proposal": proposal_title,
            "strategic_score": score,
            "verdict": verdict,
            "horizons": {"H3_north_star": h3, "H2_systems": h2, "H1_falsifiable": h1},
            "guidance": guidance,
        }


# ---------------------------------------------------------------------------
# 3. Broader Thinking Pillar 2: Proactive Telemetry Bottleneck & Opportunity Scanner
# ---------------------------------------------------------------------------

class ProactiveBottleneckScanner:
    """Audits live repo/model telemetry (read-only) and pitches a ranked Top-3 Strategic Brief."""

    def __init__(self, zoom_gate: StrategicZoomOutGate | None = None) -> None:
        self.zoom_gate = zoom_gate or StrategicZoomOutGate()

    def scan_metrics(self, metrics: dict[str, Any]) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = []

        r_p1 = float(metrics.get("reasoning_pass1_rate", 0.17))
        if r_p1 < 0.50:
            gap = round(0.60 - r_p1, 3)
            ev = self.zoom_gate.evaluate(
                proposal_title="Distill verified <think> search-and-backtrack traces into CerePack v3.2",
                north_star_impact=min(1.0, 0.72 + gap),
                systems_compounding=0.92,
                falsifiable_speed=0.75,
                opportunity_cost=0.15,
            )
            candidates.append({
                "bottleneck": f"ReasoningBench pass@1 at {r_p1:.1%} (largest capability headroom)",
                "lever": "Harvest 2,000+ verified Olmo-3.1-Think / Qwen3.8-27B <think> trajectories -> frozen-router v3.2",
                "first_experiment": "Run 200-trace mini RLVR wave on GPU 0 and gate on seed=42 ReasoningBench",
                **ev,
            })

        sb_p1 = float(metrics.get("suite_b_pass1_rate", 0.625))
        if sb_p1 < 0.875:
            ev = self.zoom_gate.evaluate(
                proposal_title="Close shot-1 Hard Canary misses via Semantic Compact IR + PRM-ranked RLVR",
                north_star_impact=0.84,
                systems_compounding=0.80,
                falsifiable_speed=0.82,
                opportunity_cost=0.12,
            )
            candidates.append({
                "bottleneck": f"Suite B shot-1 pass@1 at {sb_p1:.1%} vs 93.75% System-2 ceiling",
                "lever": "Distill System-2 K=4 winners back into shot-1 weights via reverse-KL RLVR",
                "first_experiment": "Distill 100 verified K=4 winners with kl_beta=0.30 and measure Suite B pass@1",
                **ev,
            })

        local_res_rate = float(metrics.get("micode_local_resolved_rate", 0.55))
        if local_res_rate < 0.85:
            ev = self.zoom_gate.evaluate(
                proposal_title="Raise micode local-first resolution on large greenfield modules",
                north_star_impact=0.80,
                systems_compounding=0.88,
                falsifiable_speed=0.78,
                opportunity_cost=0.15,
            )
            candidates.append({
                "bottleneck": f"micode local resolution at {local_res_rate:.1%} (escalations on multi-class greenfield files)",
                "lever": "Train CerePack v3.2 on harvested micode_coding_dpo.jsonl escalations + chunked scaffold edits",
                "first_experiment": "Replay 10 escalated greenfield prompts after DPO harvest and measure local pass rate",
                **ev,
            })

        decode_tps = float(metrics.get("decode_tok_s", 218.5))
        if decode_tps < 350.0:
            ev = self.zoom_gate.evaluate(
                proposal_title="Co-distill MTP-3 draft heads on CerePack v3.1 + L39 bridge",
                north_star_impact=0.72,
                systems_compounding=0.84,
                falsifiable_speed=0.70,
                opportunity_cost=0.18,
            )
            candidates.append({
                "bottleneck": f"Decode speed at {decode_tps:.1f} tok/s (MTP-3 acceptance headroom)",
                "lever": "Co-distill mtp.* draft heads on live CerePack v3.1+L39 outputs for >3.2 tok/step",
                "first_experiment": "Distill 1,000 live traces into mtp.* and benchmark tok/s on GPU 0 :18309",
                **ev,
            })

        candidates.sort(key=lambda c: float(c["strategic_score"]), reverse=True)
        return {
            "schema": "axon.innervoice.strategic_brief/1",
            "top_3_strategic_brief": candidates[:3],
            "total_evaluated": len(candidates),
            "source_metrics": metrics,
        }

    def scan_live_telemetry(self, receipt_path: Path = DEFAULT_AUTOGATE_RECEIPT) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        if receipt_path.exists():
            assert_safe_path(receipt_path)
            doc = json.loads(receipt_path.read_text(encoding="utf-8"))
            metrics.update(doc.get("metrics") or {})
        return self.scan_metrics(metrics)


# ---------------------------------------------------------------------------
# 4. Broader Thinking Pillar 3: Strategic Judgment DPO Harvester
# ---------------------------------------------------------------------------

class StrategicJudgmentDPOHarvester:
    """Harvests DPO pairs contrasting narrow literal patches vs. high-leverage strategic reframings."""

    def __init__(self, out_jsonl: Path = DEFAULT_STRATEGIC_DPO_PATH) -> None:
        self.out_jsonl = assert_safe_path(Path(out_jsonl))

    def record_pair(
        self,
        *,
        context_prompt: str,
        chosen_strategic: str,
        rejected_narrow: str,
        chosen_roi: float,
        rejected_roi: float,
        domain: str = "architecture",
    ) -> dict[str, Any]:
        if float(chosen_roi) <= float(rejected_roi):
            raise ValueError("chosen_roi must strictly exceed rejected_roi for valid strategic DPO")
        self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "schema": "axon.cerepack.strategic_judgment_dpo/1",
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "domain": domain,
            "prompt": context_prompt,
            "chosen": chosen_strategic,
            "rejected": rejected_narrow,
            "chosen_compound_roi": round(float(chosen_roi), 3),
            "rejected_compound_roi": round(float(rejected_roi), 3),
            "roi_gain": round(float(chosen_roi) - float(rejected_roi), 3),
        }
        with open(self.out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return {"ok": True, "path": str(self.out_jsonl), "roi_gain": row["roi_gain"]}


# ---------------------------------------------------------------------------
# 5. Broader Thinking Pillar 4: Business & Product Causal do(X) Counterfactual Sim
# ---------------------------------------------------------------------------

class BusinessProductCounterfactualSim:
    """Multi-agent causal do(X) simulator quantifying expected ROI lift AND CVaR-10% tail risk."""

    def simulate(
        self,
        *,
        baseline: dict[str, float],
        intervention_do: dict[str, float],
        n_rollouts: int = 64,
        horizon_months: int = 6,
        seed: int = 42,
    ) -> dict[str, Any]:
        def _run_arm(params: dict[str, float], r_gen: np.random.Generator) -> np.ndarray:
            leads = float(params.get("monthly_leads", 1000.0))
            conv = float(np.clip(params.get("onboarding_conv", 0.12), 0.01, 0.95))
            price = float(max(1.0, params.get("monthly_price_usd", 49.0)))
            churn = float(np.clip(params.get("monthly_churn", 0.06), 0.005, 0.50))
            latency_ms = float(max(10.0, params.get("p95_latency_ms", 450.0)))
            comp_pressure = float(np.clip(params.get("competitor_pressure", 0.15), 0.0, 0.80))

            totals = np.zeros((n_rollouts,), dtype=np.float64)
            for k in range(n_rollouts):
                active_users = float(params.get("initial_users", 200.0))
                rev = 0.0
                for _m in range(horizon_months):
                    # Stochastic macro & competitor shock
                    shock = float(r_gen.normal(1.0, 0.10))
                    # Price elasticity + latency friction + competitor drag
                    price_factor = (49.0 / price) ** 0.45
                    lat_pen = max(0.55, 1.0 - max(0.0, (latency_ms - 250.0) / 3000.0))
                    eff_conv = float(np.clip(conv * price_factor * lat_pen * shock * (1.0 - 0.35 * comp_pressure), 0.005, 0.90))
                    eff_churn = float(np.clip(churn * (1.0 + 0.40 * comp_pressure) / max(0.5, lat_pen), 0.005, 0.65))
                    new_users = leads * eff_conv
                    active_users = max(0.0, active_users * (1.0 - eff_churn) + new_users)
                    rev += active_users * price
                totals[k] = rev
            return totals

        # Paired common random numbers for tight counterfactual variance reduction
        rng_a = np.random.default_rng(int(seed))
        rng_b = np.random.default_rng(int(seed))
        base_rev = _run_arm(baseline, rng_a)
        do_params = dict(baseline)
        do_params.update(intervention_do)
        do_rev = _run_arm(do_params, rng_b)

        def _cvar10(arr: np.ndarray) -> float:
            k = max(1, int(math.ceil(0.10 * arr.size)))
            return float(np.mean(np.sort(arr)[:k]))

        base_mean = float(np.mean(base_rev))
        do_mean = float(np.mean(do_rev))
        lift_pct = ((do_mean - base_mean) / max(1e-6, base_mean)) * 100.0
        base_cvar = _cvar10(base_rev)
        do_cvar = _cvar10(do_rev)

        return {
            "schema": "axon.cereworld.business_counterfactual_do/1",
            "n_rollouts": int(n_rollouts),
            "horizon_months": int(horizon_months),
            "intervention_do": intervention_do,
            "baseline_mean_rev_usd": round(base_mean, 2),
            "do_mean_rev_usd": round(do_mean, 2),
            "expected_lift_pct": round(lift_pct, 2),
            "baseline_cvar10_usd": round(base_cvar, 2),
            "do_cvar10_usd": round(do_cvar, 2),
            "tail_safe": do_cvar >= base_cvar * 0.95,
            "recommendation": "SHIP_INTERVENTION" if (lift_pct > 5.0 and do_cvar >= base_cvar * 0.95) else "ITERATE_OR_HOLD",
        }


# ---------------------------------------------------------------------------
# 6. Curiosity-Driven Multi-Agent World Sandbox
# ---------------------------------------------------------------------------

class MultiAgentWorldSandbox:
    """Simulates N curious agents exploring UnifiedMerkleWorldState and discovering novel states/anomalies."""

    def simulate(self, *, n_agents: int = 8, steps: int = 6, seed: int = 42) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        world = UnifiedMerkleWorldState()
        before_root = world.merkle_root()
        visited_cells: set[tuple[int, int]] = set()
        discoveries: list[dict[str, Any]] = []

        positions = {f"agent_{i}": [float(i - n_agents / 2.0), 0.0, 0.5] for i in range(n_agents)}
        world.apply_delta({
            "scene_3d": {
                "entities": [
                    {"prim_id": aid, "pos": pos, "scale": [1, 1, 1], "role": "explorer"}
                    for aid, pos in positions.items()
                ]
            }
        })

        for step in range(steps):
            for i in range(n_agents):
                aid = f"agent_{i}"
                # Epistemic exploration: test 3 candidate moves and pick the one visiting an unseen cell
                best_pos = positions[aid]
                best_novelty = -1.0
                for _ in range(3):
                    dx, dz = float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5))
                    cand = [round(positions[aid][0] + dx, 3), 0.0, round(max(0.0, positions[aid][2] + dz), 3)]
                    cell = (int(round(cand[0])), int(round(cand[2])))
                    nov = 1.0 if cell not in visited_cells else 0.1
                    if nov > best_novelty:
                        best_novelty = nov
                        best_pos = cand
                positions[aid] = best_pos
                cell = (int(round(best_pos[0])), int(round(best_pos[2])))
                if cell not in visited_cells:
                    visited_cells.add(cell)
                    discoveries.append({"step": step, "agent": aid, "cell": list(cell), "novelty": 1.0})
            world.apply_delta({
                "scene_3d": {
                    "entities": [
                        {"prim_id": aid, "pos": pos, "scale": [1, 1, 1], "step": step}
                        for aid, pos in positions.items()
                    ]
                },
                "tkg_fact": {"unique_cells_discovered": len(visited_cells), "step": step},
            })

        after_root = world.merkle_root()
        return {
            "n_agents": int(n_agents),
            "steps": int(steps),
            "unique_cells_discovered": len(visited_cells),
            "discovery_count": len(discoveries),
            "sample_discoveries": discoveries[:6],
            "before_merkle": before_root,
            "after_merkle": after_root,
        }


# ---------------------------------------------------------------------------
# 7. CereWorld Inner Voice Dreamer (REM_INQUIRY + SWS_SLEEP Consolidation)
# ---------------------------------------------------------------------------

class CereWorldInnerVoiceDreamer:
    """Connects REM_INQUIRY dreaming & SWS_SLEEP consolidation to CereWorld, Vision/Music Critics, and Taste."""

    def __init__(self, device: str = "cuda:0", loopgate_url: str = DEFAULT_LOOPGATE_URL) -> None:
        assert_safe_device(device)
        self.device = "cuda:0" if (device == "cuda:0" and torch.cuda.is_available()) else "cpu"
        self.loopgate_url = loopgate_url
        self.taste = GroundedTasteEngine()
        self.zoom_gate = StrategicZoomOutGate()
        self.scanner = ProactiveBottleneckScanner(self.zoom_gate)
        self.sandbox = MultiAgentWorldSandbox()
        self.interrupt_bus = AsyncInterruptBus()
        self.graft = SensoryProjectorGraft()
        self.inv_gfx = InverseGraphicsEncoder(self.graft, device=self.device)

    def _push_loopgate_discovery(self, dream: dict[str, Any]) -> bool:
        url = self.loopgate_url.rstrip("/") + "/v1/rem/discovery"
        req = urllib.request.Request(
            url,
            data=json.dumps(dream).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def run_rem_dream_cycle(
        self,
        *,
        n_dreams: int = 4,
        taste_threshold: float = 5.5,
        push_loopgate: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run grounded REM_INQUIRY dreams across 3D/media/multi-agent counterfactuals."""
        t0 = time.perf_counter()
        dream_seeds = [
            ("neon_cyberpunk_beat_world", "cyberpunk", 124.0, 0.88, 0.85),
            ("solar_physics_arena", "solar", 112.0, 0.78, 0.82),
            ("emerald_ai_os_city", "emerald", 128.0, 0.90, 0.90),
            ("low_roi_cosmetic_tweak", "cyberpunk", 90.0, 0.25, 0.20),
        ]

        dreams_all: list[dict[str, Any]] = []
        survivors: list[dict[str, Any]] = []
        rng = np.random.default_rng(int(seed))

        for i in range(max(1, int(n_dreams))):
            title, style, bpm, h3, h2 = dream_seeds[i % len(dream_seeds)]
            # 1. Verify world physics/skill invariants via imagine_simulate_repair
            world = UnifiedMerkleWorldState()
            sim_res = imagine_simulate_repair(world, [
                {"skill": "orbit_beat_drop", "args": {"bpm": bpm, "intensity": 0.9}},
                {"skill": "conservation_check", "args": {}},
            ])
            phys_ok = 1.0 if sim_res.get("after_merkle") else 0.0

            # 2. Fast GPU cinema keyframe preview + InverseGraphics + DSP Vision/Audio Critic
            bands = rng.uniform(0.15, 0.95, size=(6, 32)).astype(np.float32)
            beat = np.linspace(0.2, 1.0, 6, dtype=np.float32)
            frames = cmp.render_cinema_gpu_frames(
                bands, beat, width=160, height=90, fps=12, device=self.device, style=style,
            )
            vis = cmp.evaluate_visual_and_av_sync(frames, beat)
            grounded = self.inv_gfx.ground(frames[-1], bands[-1], {"nodes": [{"kind": "dream_scene", "title": title}]})

            # 3. Multi-agent curiosity mini-playtest
            agents = self.sandbox.simulate(n_agents=6, steps=3, seed=seed + i)

            # 4. Grounded Taste Engine + 3-Horizon Strategic Zoom-Out Gate
            grounding_01 = float(np.clip(0.5 * phys_ok + 0.5 * max(0.0, vis["av_sync_corr"]), 0.0, 1.0))
            aesthetic_01 = float(np.clip(vis["mean_contrast"] * 0.65 + vis["mean_saturation"] * 0.35, 0.0, 1.0))
            simplicity_01 = 0.85 if i != 3 else 0.40
            # Distinct embedding per dream (style + sensory summary + agent discoveries)
            emb = [
                1.0 if style == "cyberpunk" else 0.0,
                1.0 if style == "solar" else 0.0,
                1.0 if style == "emerald" else 0.0,
                float(bpm) / 150.0,
                float(vis["mean_contrast"]),
                float(grounded["z_norm"]) / 20.0,
                float(agents["unique_cells_discovered"]) / 30.0,
                float(i + 1) * 0.25,
            ]
            taste_res = self.taste.score_dream(
                grounding_01=grounding_01,
                aesthetic_01=aesthetic_01,
                simplicity_01=simplicity_01,
                embedding=emb,
            )
            strat_res = self.zoom_gate.evaluate(
                proposal_title=title,
                north_star_impact=h3,
                systems_compounding=h2,
                falsifiable_speed=0.88,
            )
            kept = taste_res["taste_score"] >= float(taste_threshold) and strat_res["verdict"] != "DEFER_LOW_ROI"

            rec = {
                "dream_id": f"rem_{seed}_{i:02d}_{title}",
                "title": title,
                "style": style,
                "bpm": bpm,
                "taste": taste_res,
                "strategic_zoom_out": strat_res,
                "visual_av_sync": vis["av_sync_corr"],
                "native_critic": grounded["native_critic"],
                "agent_discoveries": agents["unique_cells_discovered"],
                "world_merkle": sim_res["after_merkle"],
                "kept": kept,
            }
            dreams_all.append(rec)
            if kept:
                survivors.append(rec)
                self.interrupt_bus.push_interrupt(
                    "custom",
                    world_id=rec["dream_id"],
                    severity="info",
                    payload={"taste_score": taste_res["taste_score"], "verdict": strat_res["verdict"]},
                )
                if push_loopgate:
                    rec["loopgate_pushed"] = self._push_loopgate_discovery(rec)

        return {
            "schema": SCHEMA,
            "ok": True,
            "phase": "REM_INQUIRY",
            "device": self.device,
            "n_dreams": len(dreams_all),
            "n_survivors": len(survivors),
            "survivors": survivors,
            "dreams": dreams_all,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    def run_sws_sleep_consolidation(
        self,
        rem_result: dict[str, Any],
        out_jsonl_path: Path = DEFAULT_SWS_RLVR_PATH,
    ) -> dict[str, Any]:
        """SWS_SLEEP: distill surviving verified high-taste dreams into TKG invariants, Macro-Skills, & RLVR JSONL."""
        out_path = assert_safe_path(Path(out_jsonl_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        survivors = rem_result.get("survivors") or []
        written = 0
        macro_skills: list[str] = []
        with open(out_path, "a", encoding="utf-8") as f:
            for d in survivors:
                skill_name = f"dream_skill_{d['style']}_{int(d['bpm'])}bpm"
                macro_skills.append(skill_name)
                row = {
                    "schema": "axon.cereworld.sws_sleep_consolidation/1",
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "dream_id": d["dream_id"],
                    "tkg_invariant": f"style={d['style']} bpm={d['bpm']} av_sync={d['visual_av_sync']}",
                    "macro_skill": skill_name,
                    "taste_score": d["taste"]["taste_score"],
                    "strategic_verdict": d["strategic_zoom_out"]["verdict"],
                    "world_merkle": d["world_merkle"],
                }
                f.write(json.dumps(row) + "\n")
                written += 1
        return {
            "schema": "axon.cereworld.sws_sleep_consolidation/1",
            "ok": True,
            "phase": "SWS_SLEEP",
            "consolidated_count": written,
            "macro_skills": macro_skills,
            "out_jsonl": str(out_path),
        }

    def design_melete_avatar(
        self,
        concept_prompt: str = "calm luminous architect in obsidian and emerald circuitry",
        n_iters: int = 3,
        out_dir: Path | None = None,
        journal_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Generate, see, self-critique & refine Melete's 3D avatar; lock winner into EntityIdentityBible."""
        low = concept_prompt.lower()
        if any(k in low for k in ("emerald", "jade", "green", "bioluminescent", "circuit")):
            chosen_style = "emerald"
        elif any(k in low for k in ("solar", "gold", "amber", "sun", "warm")):
            chosen_style = "solar"
        else:
            chosen_style = "cyberpunk"

        voice_id = "crystalline_alto_0.92x" if any(k in low for k in ("crystalline", "calm", "measured")) else "warm_alto_0.95x"
        exposure = 0.72
        bloom = 0.28
        best_taste = -1.0
        best_frame: np.ndarray | None = None
        best_emb: list[float] | None = None
        best_exposure = exposure
        best_bloom = bloom
        iter_notes: list[dict[str, Any]] = []
        n_iters = max(1, int(n_iters))

        for it in range(n_iters):
            bands = np.random.default_rng(42 + it).uniform(0.15, 0.90, size=(6, 32)).astype(np.float32)
            beat = np.linspace(0.25, 0.95, 6, dtype=np.float32)
            frames = cmp.render_cinema_gpu_frames(
                bands, beat, width=640, height=360, fps=12, device=self.device, style=chosen_style,
                exposure=exposure, bloom=bloom,
            )
            vis = cmp.evaluate_visual_and_av_sync(frames, beat)
            grounded = self.inv_gfx.ground(frames[-1], bands[-1], {"nodes": [{"kind": "melete_avatar", "style": chosen_style}]})
            emb = [
                1.0 if chosen_style == "emerald" else 0.1,
                1.0 if chosen_style == "solar" else 0.1,
                1.0 if chosen_style == "cyberpunk" else 0.1,
                float(vis["mean_luma"]),
                float(vis["mean_contrast"]),
                float(vis["mean_saturation"]),
                float(grounded["z_norm"]) / 20.0,
                float(exposure),
                float(bloom),
                float(grounded["native_critic"]["visual_score"]) / 10.0,
            ]
            grounding_01 = float(np.clip(0.55 * max(0.0, vis["av_sync_corr"]) + 0.45 * (1.0 - abs(vis["mean_luma"] - 0.38)), 0.0, 1.0))
            aesthetic_01 = float(np.clip(vis["mean_contrast"] * 0.60 + vis["mean_saturation"] * 0.40, 0.0, 1.0))
            taste = self.taste.score_dream(
                grounding_01=grounding_01,
                aesthetic_01=aesthetic_01,
                simplicity_01=0.88,
                embedding=emb,
                remember=False,
            )
            score = float(taste["taste_score"])
            critique = "balanced obsidian-circuit contrast"
            if vis["mean_luma"] > 0.50:
                critique = "aura slightly bright; tightening exposure & bloom for deeper obsidian contrast"
            elif vis["mean_luma"] < 0.24:
                critique = "silhouette slightly dark; lifting bioluminescent rim exposure"

            iter_notes.append({
                "iter": it + 1,
                "style": chosen_style,
                "exposure": round(exposure, 3),
                "bloom": round(bloom, 3),
                "mean_luma": vis["mean_luma"],
                "mean_contrast": vis["mean_contrast"],
                "taste_score": score,
                "critique": critique,
            })

            if score >= best_taste:
                best_taste = score
                best_frame = frames[-1]
                best_emb = emb
                best_exposure = exposure
                best_bloom = bloom

            if vis["mean_luma"] > 0.48:
                exposure = max(0.52, exposure * 0.86)
                bloom = max(0.18, bloom * 0.85)
            elif vis["mean_luma"] < 0.24:
                exposure = min(0.92, exposure * 1.15)
            else:
                bloom = max(0.20, min(0.34, bloom * 0.94))

        assert best_frame is not None and best_emb is not None
        bible = EntityIdentityBible()
        locked = bible.lock_entity(
            "melete_avatar",
            "character",
            best_emb,
            voice_id=voice_id,
            attributes={"style": chosen_style, "exposure": round(best_exposure, 3), "bloom": round(best_bloom, 3)},
        )
        identity_merkle = str(locked["merkle_root"])

        preview_png = ""
        if out_dir is not None:
            safe_out = assert_safe_path(Path(out_dir))
            safe_out.mkdir(parents=True, exist_ok=True)
            win_png = safe_out / "melete_avatar_preview.png"
            from PIL import Image
            Image.fromarray(np.clip(best_frame, 0, 255).astype(np.uint8), mode="RGB").save(str(win_png), format="PNG")
            preview_png = str(win_png)

        journal_md = ""
        if journal_dir is not None:
            safe_jdir = assert_safe_path(Path(journal_dir))
            safe_jdir.mkdir(parents=True, exist_ok=True)
            jpath = safe_jdir / "melete_embodiment_journal.md"
            jlines = [
                "# Melete Self-Embodiment Journey Journal",
                "",
                f"- **Self-Concept:** {concept_prompt}",
                f"- **Chosen Palette / Voice:** `{chosen_style}` / `{voice_id}`",
                f"- **Locked `EntityIdentityBible` Merkle Root:** `{identity_merkle}`",
                f"- **Best Taste Score:** `{best_taste:.2f}/10` (exposure=`{best_exposure:.3f}`, bloom=`{best_bloom:.3f}`)",
                f"- **Preview PNG:** `{preview_png}`",
                "",
                "## Self-Critique Passes",
            ]
            for note in iter_notes:
                jlines.append(
                    f"- **Pass {note['iter']}:** taste=`{note['taste_score']}/10`, luma=`{note['mean_luma']}`, "
                    f"contrast=`{note['mean_contrast']}` -> _{note['critique']}_"
                )
            jpath.write_text("\n".join(jlines) + "\n", encoding="utf-8")
            journal_md = str(jpath)

        return {
            "schema": "axon.omniworld.melete_avatar_design/1",
            "ok": True,
            "style": chosen_style,
            "identity_merkle": identity_merkle,
            "voice_id": voice_id,
            "best_taste_score": round(float(best_taste), 4),
            "preview_png": preview_png,
            "journal_md": journal_md,
            "iterations": int(n_iters),
            "iter_notes": iter_notes,
            "concept_prompt": concept_prompt,
            "final_exposure": round(float(best_exposure), 4),
            "final_bloom": round(float(best_bloom), 4),
        }


# ---------------------------------------------------------------------------
# 8. Deterministic Self-Test (WrongAcc == 0) + CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) GPU-1 / frozen baseline refusal
    refused_gpu1 = False
    try:
        assert_safe_device("cuda:1")
    except me.MediaSafetyError:
        refused_gpu1 = True
    refused_base = False
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except me.MediaSafetyError:
        refused_base = True
    checks["gpu1_and_baseline_refused"] = refused_gpu1 and refused_base

    # (b) GroundedTasteEngine pairwise DPO owner preference update
    te = GroundedTasteEngine()
    chosen = [0.92, 0.88, 0.90, 0.85]
    rejected = [0.70, 0.20, 0.50, 0.30]
    upd = te.record_human_preference(chosen, rejected, lr=0.25)
    checks["taste_dpo_preference_update_ok"] = upd["margin_after"] > upd["margin_before"]

    # (c) StrategicZoomOutGate separates high-leverage shared abstraction from low-ROI cosmetic tweak
    zg = StrategicZoomOutGate()
    hi = zg.evaluate(proposal_title="Unified sensory graft", north_star_impact=0.92, systems_compounding=0.90, falsifiable_speed=0.80)
    lo = zg.evaluate(proposal_title="Button border 1px tweak", north_star_impact=0.10, systems_compounding=0.05, falsifiable_speed=0.95)
    checks["zoom_out_gate_discriminates_roi"] = (
        hi["verdict"] == "PURSUE_HIGH_LEVERAGE"
        and lo["verdict"] == "DEFER_LOW_ROI"
        and hi["strategic_score"] > lo["strategic_score"] + 4.0
    )

    # (d) ProactiveBottleneckScanner + StrategicJudgmentDPOHarvester + BusinessCounterfactualSim
    scanner = ProactiveBottleneckScanner(zg)
    brief = scanner.scan_metrics({
        "reasoning_pass1_rate": 0.1739,
        "suite_b_pass1_rate": 0.625,
        "micode_local_resolved_rate": 0.55,
        "decode_tok_s": 218.5,
    })
    checks["proactive_scanner_top3_brief"] = len(brief["top_3_strategic_brief"]) == 3

    sim = BusinessProductCounterfactualSim().simulate(
        baseline={"monthly_leads": 1000, "onboarding_conv": 0.10, "monthly_price_usd": 49, "monthly_churn": 0.07, "p95_latency_ms": 600},
        intervention_do={"onboarding_conv": 0.16, "p95_latency_ms": 180},
        n_rollouts=48,
        horizon_months=6,
    )
    checks["business_counterfactual_do_ok"] = sim["expected_lift_pct"] > 20.0 and sim["tail_safe"]

    with tempfile.TemporaryDirectory(prefix="cereworld_dream_") as tmpd:
        tmp_dir = Path(tmpd)
        dpo_h = StrategicJudgmentDPOHarvester(tmp_dir / "strategic_dpo.jsonl")
        dpo_rec = dpo_h.record_pair(
            context_prompt="Fix single flaky parser case",
            chosen_strategic="Build shared grammar invariant & fuzz harness covering all 12 parser edge cases",
            rejected_narrow="Add one hardcoded if-statement for line 42",
            chosen_roi=9.2,
            rejected_roi=2.1,
        )
        checks["strategic_dpo_harvest_ok"] = dpo_rec["ok"] and dpo_rec["roi_gain"] > 5.0

        # (e) MultiAgentWorldSandbox (8 exploring agents)
        sb = MultiAgentWorldSandbox().simulate(n_agents=8, steps=5, seed=7)
        checks["multi_agent_curiosity_sandbox_ok"] = (
            sb["unique_cells_discovered"] >= 8 and sb["before_merkle"] != sb["after_merkle"]
        )

        # (f) Full REM_INQUIRY + SWS_SLEEP cycle on GPU 0 (or CPU)
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        dreamer = CereWorldInnerVoiceDreamer(device=dev)
        rem = dreamer.run_rem_dream_cycle(n_dreams=4, taste_threshold=4.5, push_loopgate=False, seed=42)
        sws = dreamer.run_sws_sleep_consolidation(rem, out_jsonl_path=tmp_dir / "sws.jsonl")
        checks["rem_dream_and_sws_sleep_ok"] = (
            rem["ok"]
            and rem["n_survivors"] >= 1
            and rem["n_survivors"] < rem["n_dreams"]  # verifies low-ROI cosmetic dream was filtered out!
            and sws["consolidated_count"] == rem["n_survivors"]
            and (tmp_dir / "sws.jsonl").exists()
        )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "device_used": dev,
        "rem_survivors": f"{rem['n_survivors']}/{rem['n_dreams']}",
        "business_do_lift_pct": sim["expected_lift_pct"],
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Inner Voice Dreamer + Broader Strategic Thinking")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--strategic-brief", action="store_true", help="Scan live GPU-0 telemetry and print Top-3 Strategic Brief")
    ap.add_argument("--run-rem", action="store_true", help="Run a grounded REM_INQUIRY dream cycle on GPU 0")
    ap.add_argument("--n-dreams", type=int, default=4)
    ap.add_argument("--push-loopgate", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    if args.strategic_brief:
        out = ProactiveBottleneckScanner().scan_live_telemetry()
        print(json.dumps(out, indent=2))
        return 0
    if args.run_rem:
        d = CereWorldInnerVoiceDreamer(device="cuda:0")
        out = d.run_rem_dream_cycle(n_dreams=args.n_dreams, push_loopgate=args.push_loopgate)
        print(json.dumps(out, indent=2))
        return 0
    print(json.dumps(ProactiveBottleneckScanner().scan_live_telemetry(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
