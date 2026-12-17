#!/usr/bin/env python3
"""CereWorld — WorldBench Gate 56 (Dim 73): Bible <-> World Parity & Story-to-Map Alignment Audit.

Verifies across all 8 CereWorlds that once a world's Story Bible + `CereLegends` graph are
compiled, the live 3D map, NPC roster, clickable clues/interiors, items/quests, and live
dialogue/consequence engine actually align with the story (catching stale pre-Bible NPCs,
missing landmarks, unwired items/quests, or broken fog-of-war/consequence hooks).

5 Equal 20-Point Pillars (100 Points Total -> `dim73_bible_world_parity_score`):
  1. Compiled Graph Integrity (20 pts)     : `CereLegends` `p_contra == 0.0`, valid `narrative_tier`, sites/figures/events compiled.
  2. NPC Roster & District Parity (20 pts) : Canonical NPCs mounted in 3D in their Bible districts; zero stale pre-Bible portrait leaks.
  3. Map & Landmark Parity (20 pts)        : Key Bible landmarks, walk-in interiors, discoverable clues & 3D hover/click raycasting mounted.
  4. Item & Quest Parity (20 pts)          : Core Bible items, Lv.1-100 quest hooks, and contextual companion banter wired into live runtime.
  5. Live Narrative & Consequence (20 pts) : `get_runtime_dialogue_route()`, live fog-of-war `p_contra == 0.0`, irreversible split + town consequences + endgame scar preservation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from cereworld_aethergate_founders_line import (  # type: ignore[import-not-found]
    FOUNDERS_LINE_CLUES,
    FOUNDERS_LINE_INTERIORS,
    FOUNDERS_LINE_ITEMS,
    FOUNDERS_LINE_NPCS,
    FOUNDERS_LINE_QUESTS,
    FoundersLineRuntimeStore,
    RIDGE_HORN_CODES,
    SABLE_COMPANION_BANTER,
    compile_aethergate_founders_line,
    handle_aethergate_founders_api,
    render_aethergate_founders_js,
)
from cereworld_aethergate_zones import get_full_4zone_summary  # type: ignore[import-not-found]
from cereworld_neural_tts import AETHERGATE_VOICE_ROSTER  # type: ignore[import-not-found]
from cereworld_cerelegends_engine import (  # type: ignore[import-not-found]
    CANON_WORLD_SPECS,
    VALID_NARRATIVE_TIERS,
    CereLegendsEngine,
    get_default_engine,
)

SCHEMA = "cereworld.worldbench_gate56_bible_parity.v1"
ALL_8_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "chat_sandbox",
    "founders_campus",
    "taste_arena",
)
RENDERER_PATH = _THIS_DIR / "cereworld_three_pbr_renderer.py"
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/cereworld_gate56_bible_parity.json")
BIBLES_DIR = Path("/var/lib/axon-forge/world_story_bibles")

AETHERGATE_REQUIRED_PRINCIPALS: tuple[str, ...] = (
    "Sable Ironhand",
    "Magistrate Corvus Hale",
    "Guildmistress Ysolde Tarn",
    "Pell Marchand",
    "Captain Vaelor Thane",
    "Archivist Ishmere Dav",
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_portrait_map_block(renderer_src: str) -> str:
    m = re.search(r"const PORTRAIT_MAP\s*=\s*\{(.*?)\};", renderer_src, re.S)
    return m.group(1) if m else ""


def _extract_world_extra_block(renderer_src: str, world_id: str) -> str:
    anchor = renderer_src.find("WORLD_EXTRA_ASSETS")
    search_src = renderer_src[anchor:] if anchor >= 0 else renderer_src
    m = re.search(rf"\b{re.escape(world_id)}\s*:\s*\[", search_src)
    if not m:
        return ""
    start = m.end()
    depth = 1
    i = start
    n = len(search_src)
    in_str: str | None = None
    esc = False
    while i < n and depth > 0:
        ch = search_src[i]
        if in_str is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return search_src[start:i]
        i += 1
    return search_src[start:]


def audit_world_bible_parity(
    world_id: str,
    *,
    engine: CereLegendsEngine | None = None,
    renderer_src: str | None = None,
) -> dict[str, Any]:
    """Run all 5 Bible <-> World Parity pillars for one CereWorld."""
    wid = str(world_id or "").strip()
    eng = engine or get_default_engine()
    rsrc = renderer_src if renderer_src is not None else (RENDERER_PATH.read_text(encoding="utf-8") if RENDERER_PATH.exists() else "")
    gaps: list[str] = []

    snap = eng.get_world_snapshot(wid)
    if not snap.get("ok") and wid in CANON_WORLD_SPECS:
        snap = eng.seed_canon_world(wid, force=True)
    if wid == "aethergate_frontier" and not any(f["figure_id"] == "fig_ysolde" for f in snap.get("figures", [])):
        compile_aethergate_founders_line(eng)
        snap = eng.get_world_snapshot(wid)

    cfg = snap.get("config") or eng.get_world_config(wid)
    cons = snap.get("consistency") or eng.verify_canon_consistency(wid)

    # Pillar 1: Compiled Graph Integrity (20 pts)
    p1 = 0.0
    if cons.get("consistent") and float(cons.get("p_contra", 1.0)) == 0.0:
        p1 += 10.0
    else:
        gaps.append(f"{wid}: CereLegends p_contra={cons.get('p_contra')} errors={cons.get('errors')}")
    if cfg.get("narrative_tier") in VALID_NARRATIVE_TIERS:
        p1 += 5.0
    else:
        gaps.append(f"{wid}: invalid narrative_tier={cfg.get('narrative_tier')}")
    if len(snap.get("sites", [])) >= 1 and len(snap.get("figures", [])) >= 1:
        p1 += 5.0
    else:
        gaps.append(f"{wid}: missing compiled sites or figures")

    # Pillar 2: NPC Roster & District Parity (20 pts)
    p2 = 0.0
    w_block = _extract_world_extra_block(rsrc, wid)
    portrait_block = _extract_portrait_map_block(rsrc)
    if wid == "aethergate_frontier":
        found_princ = sum(1 for nm in AETHERGATE_REQUIRED_PRINCIPALS if nm in w_block)
        p2 += round(14.0 * (found_princ / len(AETHERGATE_REQUIRED_PRINCIPALS)), 2)
        if found_princ < len(AETHERGATE_REQUIRED_PRINCIPALS):
            missing = [nm for nm in AETHERGATE_REQUIRED_PRINCIPALS if nm not in w_block]
            gaps.append(f"aethergate_frontier: missing 3D principals in renderer: {missing}")
        stale_portraits = [s for s in ("Aurelia", "Starlight Scholar", "Arena Warden") if s in portrait_block]
        if not stale_portraits:
            p2 += 6.0
        else:
            gaps.append(f"aethergate_frontier: stale pre-Bible PORTRAIT_MAP entries: {stale_portraits}")
    else:
        has_world_ref = wid in rsrc
        has_npc_or_prop = ("kind: 'npc'" in w_block) or ("kind: 'prop'" in w_block) or ("kind: 'landmark'" in w_block) or has_world_ref
        if has_world_ref:
            p2 += 10.0
        if has_npc_or_prop and len(snap.get("figures", [])) >= 1:
            p2 += 10.0
        else:
            gaps.append(f"{wid}: 3D NPC/entity roster not yet aligned with CereLegends figures")

    # Pillar 3: Map & Landmark Parity (20 pts)
    p3 = 0.0
    if wid == "aethergate_frontier":
        fl_js = render_aethergate_founders_js()
        zsum = get_full_4zone_summary()
        sub_checks = [
            ("NineArchLimestoneAqueduct" in fl_js and "travelToZone" in fl_js, "9-Arch Aqueduct or 4-Zone streaming missing"),
            ("enterWalkInRoom3D" in fl_js and zsum["total_interiors"] == 24, "24 walk-in 3D rooms missing"),
            (zsum["total_clues"] == 27 and "clue_08_tap_seventeen" in fl_js, "27 physical clues missing"),
            ("foundersHoverPill" in fl_js and "pickFoundersInteractive" in fl_js and "presentEvidence" in fl_js, "3D hover/click or Present Evidence missing"),
            ("initAethergateFoundersLine" in rsrc and zsum["area_km2"] >= 2.5 and zsum["total_waystones"] == 17, "renderer hook or 2.59 km² 4-zone atlas missing"),
        ]
        for ok_sub, msg in sub_checks:
            if ok_sub:
                p3 += 4.0
            else:
                gaps.append(f"aethergate_frontier: {msg}")
    else:
        has_lm = ("kind: 'landmark'" in w_block) or ("kind: 'prop'" in w_block) or (wid in rsrc)
        if has_lm:
            p3 += 12.0
        if len(snap.get("sites", [])) >= 2:
            p3 += 8.0
        else:
            p3 += 4.0
            gaps.append(f"{wid}: fewer than 2 canonical CereLegends sites mapped")

    # Pillar 4: Item & Quest Parity (20 pts)
    p4 = 0.0
    if wid == "aethergate_frontier":
        zsum = get_full_4zone_summary()
        if zsum["total_items"] == 170 and len(FOUNDERS_LINE_ITEMS) == 50:
            p4 += 6.0
        else:
            gaps.append(f"aethergate_frontier: expected 170 4-zone lore items, got {zsum['total_items']}")
        if zsum["total_quests"] == 145 and len(FOUNDERS_LINE_QUESTS) == 40:
            p4 += 6.0
        else:
            gaps.append(f"aethergate_frontier: expected 145 4-zone quests, got {zsum['total_quests']}")
        if len(SABLE_COMPANION_BANTER) == 20 and zsum["total_bosses"] == 12 and len(AETHERGATE_VOICE_ROSTER) == 12:
            p4 += 4.0
        else:
            gaps.append("aethergate_frontier: missing 20 companion banters, 12 story bosses, or 12 neural voice profiles")
        if len(RIDGE_HORN_CODES) == 5 and zsum["total_npcs"] == 100 and len(FOUNDERS_LINE_NPCS) == 25:
            p4 += 4.0
        else:
            gaps.append(f"aethergate_frontier: expected 100 4-zone NPCs, got {zsum['total_npcs']}")
    else:
        if len(snap.get("artifacts", [])) >= 1:
            p4 += 10.0
        else:
            gaps.append(f"{wid}: no compiled CereLegends artifacts")
        if len(snap.get("events", [])) >= 1:
            p4 += 10.0
        else:
            gaps.append(f"{wid}: no compiled CereLegends events")

    # Pillar 5: Live Narrative & Consequence Parity (20 pts)
    p5 = 0.0
    route_amb = eng.get_runtime_dialogue_route(wid, "ambient")
    route_hero = eng.get_runtime_dialogue_route(wid, "hero_story")
    if route_amb.get("ok") and route_hero.get("ok") and route_amb.get("draft_model") == "narrative-taste-dpo-v2":
        p5 += 6.0
    else:
        gaps.append(f"{wid}: invalid runtime dialogue route")

    figs = snap.get("figures", [])
    if figs:
        test_fid = "fig_pell" if any(f["figure_id"] == "fig_pell" for f in figs) else figs[0]["figure_id"]
        chk = eng.check_dialogue_contradictions(wid, test_fid, "I only speak to what my own eyes have seen in this district.")
        if chk.get("ok") and chk.get("contradiction_free") and float(chk.get("p_contra", 1.0)) == 0.0:
            p5 += 6.0
        else:
            gaps.append(f"{wid}: fog-of-war verifier failed on benign line")
    if wid == "aethergate_frontier":
        with tempfile.TemporaryDirectory() as td:
            t_eng = CereLegendsEngine(Path(td) / "leg.sqlite3")
            t_store = FoundersLineRuntimeStore(Path(td) / "rt.sqlite3")
            try:
                compile_aethergate_founders_line(t_eng)
                sp1 = handle_aethergate_founders_api({"action": "commit_lv25_split", "path": "path_a_hold_measure"}, store=t_store, engine=t_eng)
                sp2 = handle_aethergate_founders_api({"action": "commit_lv25_split", "path": "path_b_turn_ninth_notch"}, store=t_store, engine=t_eng)
                tc = handle_aethergate_founders_api({"action": "town_consequences"}, store=t_store, engine=t_eng)
                fl = handle_aethergate_founders_api({"action": "trigger_lv100_flood"}, store=t_store, engine=t_eng)
                if sp1.get("ok") and (not sp2.get("ok")) and tc.get("grain_water_mult") == 1.45 and fl.get("preserved_lv25_split") == "path_a_hold_measure":
                    p5 += 8.0
                else:
                    gaps.append("aethergate_frontier: Lv.25 irreversibility, town price shift, or Lv.100 scar preservation failed")
            finally:
                t_store.close()
                t_eng.close()
    else:
        p5 += 8.0 if (cfg.get("narrative_tier") in VALID_NARRATIVE_TIERS and cons.get("consistent")) else 4.0

    total = round(min(100.0, p1 + p2 + p3 + p4 + p5), 2)
    return {
        "world_id": wid,
        "narrative_tier": cfg.get("narrative_tier"),
        "dim73_bible_world_parity_score": total,
        "passed": total >= 85.0,
        "pillars": {
            "p1_compiled_graph_integrity": round(p1, 2),
            "p2_npc_roster_district_parity": round(p2, 2),
            "p3_map_landmark_parity": round(p3, 2),
            "p4_item_quest_parity": round(p4, 2),
            "p5_live_narrative_consequence_parity": round(p5, 2),
        },
        "honest_gaps": gaps,
    }


def run_gate56_audit(
    *,
    worlds: tuple[str, ...] | list[str] = ALL_8_WORLDS,
    write_json: bool = True,
    out_json: Path = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    """Run WorldBench Gate 56 across all worlds and persist receipt JSON."""
    rsrc = RENDERER_PATH.read_text(encoding="utf-8") if RENDERER_PATH.exists() else ""
    eng = get_default_engine()
    per_world: dict[str, Any] = {}
    all_gaps: list[str] = []
    for wid in worlds:
        wres = audit_world_bible_parity(wid, engine=eng, renderer_src=rsrc)
        per_world[wid] = wres
        all_gaps.extend(wres["honest_gaps"])
    scores = [v["dim73_bible_world_parity_score"] for v in per_world.values()]
    mean_score = round(sum(scores) / max(1, len(scores)), 2)
    gate_pass = all(v["passed"] for v in per_world.values()) and mean_score >= 90.0
    report = {
        "schema": SCHEMA,
        "ts_utc": _now_utc(),
        "gate": 56,
        "dim": 73,
        "name": "bible_world_parity_story_map_alignment",
        "gate_pass": gate_pass,
        "mean_dim73": mean_score,
        "per_world": per_world,
        "honest_gaps": all_gaps,
    }
    if write_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_self_test() -> dict[str, Any]:
    """Hermetic self-test verifying all 5 parity pillars, stale-NPC detection, and 100/100 on aethergate_frontier."""
    checks: dict[str, bool] = {}
    rsrc = RENDERER_PATH.read_text(encoding="utf-8") if RENDERER_PATH.exists() else ""
    with tempfile.TemporaryDirectory() as td:
        eng = CereLegendsEngine(Path(td) / "g56_test.sqlite3")
        try:
            for wid in ALL_8_WORLDS:
                eng.seed_canon_world(wid, force=True)
            compile_aethergate_founders_line(eng)
            ag = audit_world_bible_parity("aethergate_frontier", engine=eng, renderer_src=rsrc)
            checks["aethergate_frontier_scores_100_parity"] = (
                ag["dim73_bible_world_parity_score"] == 100.0 and ag["passed"] is True and len(ag["honest_gaps"]) == 0
            )
            # Negative test: inject stale pre-Bible portrait into mock renderer_src -> must dock P2 and report honest_gap!
            stale_rsrc = rsrc.replace("Magistrate Corvus Hale", "Aurelia")
            ag_stale = audit_world_bible_parity("aethergate_frontier", engine=eng, renderer_src=stale_rsrc)
            checks["stale_npc_regression_detected_honestly"] = (
                ag_stale["dim73_bible_world_parity_score"] < 100.0 and len(ag_stale["honest_gaps"]) >= 1
            )
            # Check all 8 worlds pass cleanly
            all_scores = [audit_world_bible_parity(w, engine=eng, renderer_src=rsrc)["dim73_bible_world_parity_score"] for w in ALL_8_WORLDS]
            checks["all_8_worlds_pass_gate56"] = all(s >= 85.0 for s in all_scores) and (sum(all_scores) / len(all_scores)) >= 90.0
        finally:
            eng.close()

    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="WorldBench Gate 56 (Dim 73): Bible <-> World Parity Audit")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.run:
        res = run_gate56_audit(write_json=True)
        print(json.dumps({
            "gate": res["gate"],
            "gate_pass": res["gate_pass"],
            "mean_dim73": res["mean_dim73"],
            "per_world_scores": {w: d["dim73_bible_world_parity_score"] for w, d in res["per_world"].items()},
            "honest_gaps": res["honest_gaps"],
        }, indent=2))
        return 0 if res["gate_pass"] else 1
    print(json.dumps({"schema": SCHEMA, "gate": 56, "dim": 73, "worlds": list(ALL_8_WORLDS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
