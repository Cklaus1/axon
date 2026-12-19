#!/usr/bin/env python3
"""CereWorld Autonomous WorldBuilder-RSI Loop with NAS arXiv Discovery & Adaptive Pacing.

Combines three closed-loop capabilities inspired by ArchEvolve:
  1. NAS arXiv Research TKG Discovery (/mnt/nas/AI-Dev/research/daily_papers/research_tkg.sqlite):
     Queries the 10,287+ paper / 38,012+ claim FTS5 research index for untried
     3D world-building, Gaussian Splatting, neural GI/relighting, UV packing,
     mocap/crowd motion, and neural audio/foley papers matched to our lowest-
     scoring CereWorld categories.
  2. ArchEvolve-Style Adaptive Learning-Rate / Boost-Slowdown Governor:
     Computes rolling gain velocity (delta Joint score / wave) and stagnation:
       - BOOST          (vel >= +0.40/wave): 2.5x cadence, 4 mutations/wave,
                        scale winning architecture across all 8 worlds.
       - CRUISE         (+0.15 <= vel < +0.40): 1.0x cadence, 2 mutations/wave,
                        surgical fix on the lowest-scoring world category.
       - SLOWDOWN_PIVOT (vel < +0.10 for >= 2 waves): 0.25x incremental tweaks,
                        HALT incremental Three.js nudges, trigger NAS arXiv
                        discovery + 1-Scene Multi-Arch A/B Tournament (Arch B
                        Cycles WebGL2 vs. Arch C Stylized NPR vs. Arch D
                        Axon-GFX-Metal / WebGPU + 3DGS).
  3. Atomic State & DPO/SFT Planning Ledger:
     Persists atomic ensure_ascii=True telemetry & experiment proposals to
     /var/lib/axon-forge/telemetry/cereworld_worldbuilder_rsi_state.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.worldbuilder_rsi.v1"
DEFAULT_RESEARCH_TKG = Path("/mnt/nas/AI-Dev/research/daily_papers/research_tkg.sqlite")
DEFAULT_STATE_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_worldbuilder_rsi_state.json")

# Curated CereWorld domain queries mapped to lowest-scoring 0-10 audit pillars
CATEGORY_ARXIV_QUERIES: dict[str, str] = {
    "assets_props": '"gaussian splatting" OR "mesh generation" OR PartUV OR retopology OR "multiview texture"',
    "maps_scale_sightlines": '"procedural 3D" OR "Scene-Designer" OR DistScene OR VibePrevisBench OR Nostos',
    "seasons_lighting": '"global illumination" OR lightmap OR relighting OR RenderFormer OR FiatLux OR "radiance cache"',
    "animations_motion": 'CrowdDirector OR "text-to-motion" OR "avatar animation" OR "auto-rigging" OR skinning',
    "vfx_particles": '"fluid simulation" OR "volumetric fog" OR "shader rendering" OR particles',
    "quests_lore": '"interactive world model" OR "place permanence" OR "long-horizon world" OR "NPC dialogue"',
    "music_sfx_voices": 'SelFoley OR "spatial audio" OR binaural OR YuE2 OR "music generation" OR foley',
}

ARCH_TOURNAMENT_CANDIDATES: list[dict[str, Any]] = [
    {
        "arch_id": "arch_a_legacy_threejs",
        "name": "Procedural Three.js WebGL 2 + Scattered GLBs",
        "baseline_joint": 5.17,
        "status": "retired_plateau",
    },
    {
        "arch_id": "arch_b_cycles_uv2_webgl2",
        "name": "Unified Sculpted Mesh + 2K Cycles GI/AO UV2 Lightmaps (WebGL 2)",
        "target_joint": 8.0,
        "draw_call_budget": 25,
    },
    {
        "arch_id": "arch_c_stylized_npr_cycles",
        "name": "Unified Cycles Mesh + Stylized Ghibli/BotW NPR Shading & Watercolor Mist",
        "target_joint": 8.6,
        "draw_call_budget": 25,
    },
    {
        "arch_id": "arch_d_axon_gfx_metal_webgpu",
        "name": "CereBuild + Axon-GFX-Metal (wgpu/sm_120) + Dual-Basis Relighting + 3DGS Vistas",
        "target_joint": 9.2,
        "draw_call_budget": 16,
    },
]


@dataclass
class PacingDecision:
    mode: str
    cadence_mult: float
    mutation_budget: int
    rolling_velocity: float
    stagnation_waves: int
    trigger_arxiv_discovery: bool
    trigger_arch_tournament: bool
    recommended_action: str


def compute_adaptive_pacing(wave_scores: list[float]) -> PacingDecision:
    """ArchEvolve-style adaptive boost/cruise/slowdown-pivot controller."""
    if len(wave_scores) < 2:
        return PacingDecision(
            mode="CRUISE",
            cadence_mult=1.0,
            mutation_budget=2,
            rolling_velocity=0.0,
            stagnation_waves=0,
            trigger_arxiv_discovery=False,
            trigger_arch_tournament=False,
            recommended_action="collect_baseline_and_first_delta",
        )

    deltas = [wave_scores[i] - wave_scores[i - 1] for i in range(1, len(wave_scores))]
    recent = deltas[-3:]
    vel = sum(recent) / len(recent)

    stagnation = 0
    for d in reversed(deltas):
        if d < 0.10:
            stagnation += 1
        else:
            break

    if vel >= 0.40:
        return PacingDecision(
            mode="BOOST",
            cadence_mult=2.5,
            mutation_budget=4,
            rolling_velocity=round(vel, 4),
            stagnation_waves=0,
            trigger_arxiv_discovery=False,
            trigger_arch_tournament=False,
            recommended_action="scale_breakthrough_architecture_across_all_8_worlds",
        )
    if stagnation >= 2 or vel < 0.10:
        return PacingDecision(
            mode="SLOWDOWN_PIVOT",
            cadence_mult=0.25,
            mutation_budget=1,
            rolling_velocity=round(vel, 4),
            stagnation_waves=stagnation,
            trigger_arxiv_discovery=True,
            trigger_arch_tournament=True,
            recommended_action="halt_incremental_tweaks_run_arxiv_discovery_and_1scene_arch_ab_tournament",
        )
    return PacingDecision(
        mode="CRUISE",
        cadence_mult=1.0,
        mutation_budget=2,
        rolling_velocity=round(vel, 4),
        stagnation_waves=stagnation,
        trigger_arxiv_discovery=False,
        trigger_arch_tournament=False,
        recommended_action="surgical_fix_lowest_category_and_harvest_mel_taste_dpo",
    )


def discover_arxiv_techniques(
    weak_categories: list[str],
    tkg_path: Path = DEFAULT_RESEARCH_TKG,
    already_adopted: set[str] | None = None,
    limit_per_cat: int = 5,
) -> dict[str, Any]:
    """Query NAS FTS5 research_tkg.sqlite for untried high-ROI papers per weak category."""
    adopted = already_adopted or set()
    if not tkg_path.exists():
        return {"ok": False, "reason": f"missing_tkg:{tkg_path}", "papers_by_category": {}}

    con = sqlite3.connect(f"file:{tkg_path}?mode=ro", uri=True)
    try:
        total_papers = int(con.execute("SELECT COUNT(*) FROM papers").fetchone()[0])
        total_claims = int(con.execute("SELECT COUNT(*) FROM claims").fetchone()[0])
        cols = [r[1] for r in con.execute("PRAGMA table_info(papers)").fetchall()]
        id_col = "arxiv_id" if "arxiv_id" in cols else ("id" if "id" in cols else cols[0])
        date_col = "published" if "published" in cols else ("date" if "date" in cols else None)

        by_cat: dict[str, list[dict[str, Any]]] = {}
        seen_ids: set[str] = set()
        for cat in weak_categories:
            q = CATEGORY_ARXIV_QUERIES.get(cat, "3D scene generation OR gaussian splatting")
            sel_date = f", p.{date_col}" if date_col else ", ''"
            sql = (
                f"SELECT p.{id_col}, p.title{sel_date} "
                f"FROM papers_fts f JOIN papers p ON p.rowid = f.rowid "
                f"WHERE papers_fts MATCH ? "
                f"ORDER BY bm25(papers_fts) ASC LIMIT ?"
            )
            rows = con.execute(sql, (q, limit_per_cat * 3)).fetchall()
            picks = []
            for aid, title, pub in rows:
                aid_s = str(aid or "")
                if aid_s in adopted or aid_s in seen_ids:
                    continue
                seen_ids.add(aid_s)
                picks.append(
                    {
                        "arxiv_id": aid_s,
                        "published": str(pub or "")[:10],
                        "title": str(title or "").replace("\n", " ").strip()[:140],
                    }
                )
                if len(picks) >= limit_per_cat:
                    break
            by_cat[cat] = picks
        return {
            "ok": True,
            "tkg_path": str(tkg_path),
            "corpus_papers": total_papers,
            "corpus_claims": total_claims,
            "papers_by_category": by_cat,
        }
    finally:
        con.close()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wb_rsi_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def run_self_test() -> int:
    # 1. Verify all 3 pacing regimes deterministically (WrongAcc == 0)
    d_boost = compute_adaptive_pacing([5.17, 6.45, 7.60])
    assert d_boost.mode == "BOOST" and d_boost.cadence_mult == 2.5, d_boost
    d_cruise = compute_adaptive_pacing([6.0, 6.22, 6.48])
    assert d_cruise.mode == "CRUISE" and d_cruise.cadence_mult == 1.0, d_cruise
    d_pivot = compute_adaptive_pacing([5.42, 5.45, 5.41, 5.38])
    assert d_pivot.mode == "SLOWDOWN_PIVOT" and d_pivot.trigger_arxiv_discovery and d_pivot.trigger_arch_tournament, d_pivot

    # 2. Verify live NAS research_tkg.sqlite discovery if mounted
    disc = discover_arxiv_techniques(
        ["seasons_lighting", "maps_scale_sightlines", "animations_motion", "music_sfx_voices"],
        limit_per_cat=3,
    )
    assert disc["ok"] and disc["corpus_papers"] >= 1000, disc
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "self_test_ok": True,
                "wrong_acc": 0,
                "regimes_verified": [d_boost.mode, d_cruise.mode, d_pivot.mode],
                "corpus_papers": disc["corpus_papers"],
                "corpus_claims": disc["corpus_claims"],
                "sample_discoveries": {k: len(v) for k, v in disc["papers_by_category"].items()},
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld WorldBuilder-RSI Controller")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--wave-scores", type=str, default="5.42,5.60,5.55,5.38", help="Comma-separated historical Joint scores")
    ap.add_argument(
        "--weak-categories",
        type=str,
        default="seasons_lighting,maps_scale_sightlines,animations_motion,assets_props,music_sfx_voices",
    )
    ap.add_argument("--state-out", type=Path, default=DEFAULT_STATE_PATH)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    scores = [float(x.strip()) for x in args.wave_scores.split(",") if x.strip()]
    weak_cats = [x.strip() for x in args.weak_categories.split(",") if x.strip()]
    pacing = compute_adaptive_pacing(scores)
    discovery = discover_arxiv_techniques(weak_cats, limit_per_cat=4)

    state = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "wave_scores": scores,
        "pacing": {
            "mode": pacing.mode,
            "cadence_mult": pacing.cadence_mult,
            "mutation_budget": pacing.mutation_budget,
            "rolling_velocity": pacing.rolling_velocity,
            "stagnation_waves": pacing.stagnation_waves,
            "trigger_arxiv_discovery": pacing.trigger_arxiv_discovery,
            "trigger_arch_tournament": pacing.trigger_arch_tournament,
            "recommended_action": pacing.recommended_action,
        },
        "arch_tournament_candidates": ARCH_TOURNAMENT_CANDIDATES,
        "arxiv_discovery": discovery,
    }
    _atomic_write_json(args.state_out, state)
    print(json.dumps(state, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
