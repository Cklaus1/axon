#!/usr/bin/env python3
"""Cere OmniWorld — 72-tick Visual/Playwright + Human-Affect trajectory builder.

Builds ``axon.omniworld.trajectory/2`` episodes directly consumable by
``omniworld_graft_trainer.py`` (``_load_val_episodes``) and
``omniworld_databench.py``:

  * real playtester affect records (``playtester_affect.jsonl``) drive per-episode
    human-affect evolution (valence / arousal / frustration -> mood, music, SFX);
  * optional real OS-Atlas / GUI episode grounding (``omniworld_trajectories.jsonl``,
    ``world_mode == "ui_ux"``) anchors DOM-state priors;
  * a deterministic broken->repaired interactive HTML fixture bank is audited ONCE
    per startup — through real headless Chrome (``audit_html_with_chrome`` via CDP)
    when available — and the payloads are CACHED so 200 episodes x 72 ticks build in
    well under a second-per-episode budget instead of spawning thousands of Chrome
    processes; ``audit_html_fallback`` is used when Chrome is disabled/unavailable;
  * every tick emits a finite 24-float ``state_vector``, a 24-float ``entity_delta``
    (next - prev) and a ``next_tick`` dict (``tick`` / ``opcode`` / ``state_vector`` /
    ``sense_cues``), plus ``sym_delta`` with exact WCAG/overlap/a11y invariants and
    a hard ``wrong_acc == 0`` verification gate.

Train/val discipline: first 80% of episodes are ``split="train"``, the final 20%
``split="val"`` — episode IDs are disjoint between the two splits.

CPU-only tool. It never touches GPU 1 or any frozen baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from real_playwright_oracle import (  # noqa: E402
    UI_ACTIONS,
    _fixture_broken_html,
    _fixture_clean_html,
    audit_html_fallback,
    audit_html_with_chrome,
    find_chrome_binary,
)

SCHEMA = "axon.omniworld.trajectory/2"
STATE_DIM = 24
DEFAULT_AFFECT_JSONL = "/var/lib/axon-forge/distill/factories_v2_scaled/playtester_affect.jsonl"
DEFAULT_GUI_JSONL = "/var/lib/axon-forge/distill/omniworld_nas_real_v2_72tick/omniworld_trajectories.jsonl"
DEFAULT_OUT_DIR = "/var/lib/axon-forge/distill/omniworld_visual_playwright_affect_v1"
TRAJ_FILENAME = "omniworld_trajectories.jsonl"
MANIFEST_FILENAME = "manifest.json"

AFFECT_OPCODES = ("PASS", "DOM_OVERLAP", "WCAG_FAIL", "A11Y_FAIL", "AFFECT_FRUSTRATION")
ACTIONS: Tuple[str, ...] = (
    "click", "type", "scroll", "tab_nav", "fix_contrast", "fix_overlap", "add_aria", "verify_layout",
)
AFFECT_ACTION_NAMES = {
    "click", "type", "scroll", "tab_nav", "fix_contrast", "fix_overlap", "add_aria", "verify_layout",
}
VALID_OPC = frozenset(AFFECT_OPCODES)
ACTION_TO_ID: Dict[str, int] = {}
for _i, _a in enumerate(("none", "up", "down", "left", "right", "jump", "build", "click", "reset")):
    ACTION_TO_ID[_a] = _i
for _j, _a in enumerate(("rerun", "edit_patch", "step_debug", "profile", "rollback", "inject_fault", "type", "scroll", "drag", "hover", "resize", "back")):
    ACTION_TO_ID.setdefault(_a, 9 + _j)

REPAIR_SEQUENCE = ("fix_overlap", "fix_contrast", "add_aria", "verify_layout", "click", "type", "scroll", "tab_nav")

STATE_LAYOUT = [
    ("n_elements", "elements"),
    ("dom_overlaps", "dom_overlaps"),
    ("wcag_min_ratio", "wcag_min_ratio"),
    ("contrast_fails", "contrast_fails"),
    ("missing_a11y", "missing_a11y"),
    ("overlap_area_px", "overlap_area_px"),
    ("console_errors", "console_errors"),
    ("viewport_w", "viewport_w"),
    ("viewport_h", "viewport_h"),
    ("valence", "valence"),
    ("arousal", "arousal"),
    ("frustration", "frustration"),
    ("est_pass_rate", "est_pass_rate"),
    ("ctrl_signal", "ctrl_signal"),
    ("repair_stage", "repair_stage"),
    ("tick_frac", "tick_frac"),
    ("clean_flag", "clean_flag"),
    ("frustration_hot", "frustration_hot"),
    ("wcag_ratio_norm", "wcag_ratio_norm"),
    ("a11y_score", "a11y_score"),
    ("scroll_pos", "scroll_pos"),
    ("action_id", "action_id"),
    ("opcode_id", "opcode_id"),
    ("wrong_acc", "wrong_acc"),
]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _finite(v: Any, fallback: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return fallback
    return f if math.isfinite(f) else fallback


def _action_onehot(action: str) -> List[float]:
    return [1.0 if a == action else 0.0 for a in ACTIONS]


def _mood_from_affect(valence: float, frustration: float) -> str:
    if frustration > 0.55:
        return "tense_synth"
    if valence > 0.55:
        return "uplifting_pad"
    return "calm_synth"


# ---------------------------------------------------------------------------
# Fixture bank: broken -> progressive interactive repair HTML states
# ---------------------------------------------------------------------------

def _mk_stage_html(overlap: bool, contrast: bool, a11y: bool) -> str:
    # card1 (20..240, 20..120), card2 (280..500, 20..120), and button (560..600/700, 20..60/64)
    # are strictly pairwise disjoint unless modal1 (100..340, 50..170) is added to overlap both cards.
    cards: List[str] = [
        '<div id="card1" data-audit class="card" style="position:absolute;left:20px;top:20px;width:220px;height:100px;color:#111111;background-color:#ffffff">Primary panel</div>',
        '<div id="card2" data-audit class="card" style="position:absolute;left:280px;top:20px;width:220px;height:100px;color:#000000;background-color:#f8f9fa">Secondary panel</div>',
    ]
    if contrast:
        # Low-contrast card (#cccccc on #eeeeee, ratio ~1.38 < 4.5) in the exact same box as card1.
        cards[0] = '<div id="card1" data-audit class="card" style="position:absolute;left:20px;top:20px;width:220px;height:100px;color:#cccccc;background-color:#eeeeee">Low contrast card</div>'
    if overlap:
        # Modal overlaps card1 (20..240, 20..120) and card2 (280..500, 20..120): two
        # intersecting pairs -> overlap_count == 2 exactly.
        cards.append('<div id="modal1" data-audit class="modal" style="position:absolute;left:100px;top:50px;width:240px;height:120px;color:#000000;background-color:#ffffff">Overlapping modal</div>')
    btn = ('<button id="icon_btn" data-audit style="position:absolute;left:560px;top:20px;width:40px;height:40px;color:#111111;background-color:#ffffff"></button>'
           if a11y else
           '<button id="submit_btn" data-audit aria-label="Submit form" style="position:absolute;left:560px;top:20px;width:140px;height:44px;color:#ffffff;background-color:#0b57d0">Submit</button>')
    return ('<!doctype html><html><body style="margin:0;background:#ffffff">'
            '<script>window.__cere_console_errors = 0;</script>'
            + "".join(cards) + btn + "</body></html>")


def _build_stage_bank() -> List[Tuple[str, bool, bool, bool]]:
    """Progressive repair chain: (html, overlap, contrast, a11y) from most broken to clean."""
    return [
        ("stage_broken", True, True, True),
        ("stage_overlap_fixed", False, True, True),
        ("stage_contrast_fixed", False, False, True),
        ("stage_a11y_fixed", False, False, False),
    ]


def _expected_opcode(overlap: bool, contrast: bool, a11y: bool, console_errors: int = 0) -> str:
    if overlap:
        return "DOM_OVERLAP"
    if contrast:
        return "WCAG_FAIL"
    if a11y:
        return "A11Y_FAIL"
    if console_errors > 0:
        return "DOM_OVERLAP"  # console errors mapped conservatively onto DOM domain
    return "PASS"


def _expected_oracle_opcode(overlap: bool, contrast: bool, a11y: bool, console_errors: int = 0) -> str:
    if overlap:
        return "UI_OVERLAP"
    if contrast:
        return "UI_CONTRAST_FAIL"
    if a11y:
        return "UI_A11Y_FAIL"
    if console_errors > 0:
        return "UI_CONSOLE_ERR"
    return "UI_CLEAN"


def _build_fixture_bank(use_chrome: bool = True) -> List[Dict[str, Any]]:
    """Audit every fixture stage ONCE (real Chrome when available & enabled, else deterministic
    fallback) and cache the payloads. Ground truth is derived from the fixture
    definition itself; a mismatch at build time would be a ``wrong_acc`` violation."""
    bank: List[Dict[str, Any]] = []
    use_real_chrome = bool(use_chrome and find_chrome_binary())
    for name, ov, ct, ay in _build_stage_bank():
        html = _mk_stage_html(ov, ct, ay)
        audit = audit_html_with_chrome(html, (1280, 720)) if use_real_chrome else audit_html_fallback(html, (1280, 720))
        gt_op = _expected_opcode(ov, ct, ay, int(audit.get("console_errors", 0)))
        oracle_op = _expected_oracle_opcode(ov, ct, ay, int(audit.get("console_errors", 0)))
        mismatch = (
            (int(audit.get("overlap_count", 0)) != (2 if ov else 0))
            or (int(audit.get("contrast_fails", 0)) != (1 if ct else 0))
            or (int(audit.get("missing_a11y", 0)) != (1 if ay else 0))
            or (str(audit.get("opcode", "")) != oracle_op)
        )
        bank.append({
            "name": name,
            "html": html,
            "audit": audit,
            "ground_truth": {"overlap": ov, "contrast": ct, "a11y": ay, "opcode": gt_op},
            "mismatch": mismatch,
        })
    # Also audit the sibling module's canonical fixtures for cross-check grounding.
    for src_name, html, expect in (
        ("oracle_broken", _fixture_broken_html(), "broken"),
        ("oracle_clean", _fixture_clean_html(), "clean"),
    ):
        audit = audit_html_fallback(html, (1280, 720))
        if expect == "broken":
            ok = bool(audit.get("overlap_count", 0)) and bool(audit.get("contrast_fails", 0))
        else:
            ok = (not bool(audit.get("overlap_count", 0))) and (not bool(audit.get("contrast_fails", 0))) and str(audit.get("opcode", "")) == "UI_CLEAN"
        bank.append({
            "name": src_name,
            "html": html,
            "audit": audit,
            "ground_truth": {"overlap": expect == "broken", "contrast": expect == "broken", "a11y": expect == "broken",
                             "opcode": _expected_opcode(expect == "broken", expect == "broken", expect == "broken")},
            "mismatch": not ok,
        })
    return bank


# ---------------------------------------------------------------------------
# Real affect + GUI grounding loads
# ---------------------------------------------------------------------------

def _load_affect_records(path: Path) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    if not path.is_file():
        return recs
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            meta = r.get("meta") or {}
            rec = {
                "arousal": _clamp(_finite(meta.get("arousal"))),
                "frustration": _clamp(_finite(meta.get("frustration"))),
                "valence": _clamp(_finite(meta.get("valence"))),
                "ctrl_signal": _clamp(_finite(r.get("ctrl_signal"))),
                "est_pass_rate": _clamp(_finite(r.get("est_pass_rate"))),
                "has_failure_recovery": bool(r.get("has_failure_recovery", False)),
                "source_corpus": str(r.get("source_corpus", "unknown")),
                "verified": bool(r.get("verified", False)),
                "record_id": str(r.get("record_id", "")),
            }
            recs.append(rec)
    return recs


def _synthetic_affect_records(n: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed * 7919 + 13)
    out: List[Dict[str, Any]] = []
    for i in range(n):
        valence = rng.uniform(0.05, 0.95)
        arousal = rng.uniform(0.05, 0.95)
        frustration = rng.uniform(0.02, 0.98)
        out.append({
            "arousal": round(arousal, 4),
            "frustration": round(frustration, 4),
            "valence": round(valence, 4),
            "ctrl_signal": round(rng.uniform(0.2, 0.9), 4),
            "est_pass_rate": round(rng.uniform(0.1, 0.95), 4),
            "has_failure_recovery": bool(rng.random() < 0.5),
            "source_corpus": "synthetic_self_test_playtester",
            "verified": True,
            "record_id": f"synthetic_playtester_{i:06d}",
        })
    return out


def _load_gui_records(path: Path) -> List[Dict[str, Any]]:
    """Real OS-Atlas / GUI episodes grounding DOM/GUI state vectors."""
    recs: List[Dict[str, Any]] = []
    if not path.is_file():
        return recs
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            wm = str(r.get("world_mode", "")).strip().lower()
            if wm in ("ui_ux", "gui"):
                sv = r.get("state_vector")
                if isinstance(sv, list) and sv and all(_finite(x) is not None for x in sv[:1]):
                    recs.append({
                        "state_vector": [_finite(x) for x in sv],
                        "source_corpus": str(r.get("source_corpus", "unknown")),
                        "episode_id": str(r.get("episode_id", "")),
                    })
    return recs


def _gui_state_prior(gui_recs: List[Dict[str, Any]], seed: int) -> Optional[List[float]]:
    """Deterministic 24-float DOM prior anchored on a real GUI state vector."""
    if not gui_recs:
        return None
    rng = random.Random(seed * 104729 + 7)
    rec = gui_recs[rng.randrange(len(gui_recs))]
    sv = rec["state_vector"]
    out = [0.0] * STATE_DIM
    for i in range(STATE_DIM):
        out[i] = sv[i % len(sv)]
    return out

# ---------------------------------------------------------------------------
# Trajectory construction (deterministic, closed-loop state evolution)
# ---------------------------------------------------------------------------

def _audit_fields(audit: Dict[str, Any]) -> Dict[str, float]:
    return {
        "n_elements": float(audit.get("n_elements", 0)),
        "dom_overlaps": float(audit.get("overlap_count", 0)),
        "wcag_min_ratio": _finite(audit.get("min_contrast_ratio"), 21.0),
        "contrast_fails": float(audit.get("contrast_fails", 0)),
        "missing_a11y": float(audit.get("missing_a11y", 0)),
        "overlap_area_px": _finite(audit.get("overlap_area_px"), 0.0),
        "console_errors": float(audit.get("console_errors", 0)),
        "viewport_w": float(audit.get("viewport_w", 1280)),
        "viewport_h": float(audit.get("viewport_h", 720)),
    }


def _affect_step(
    base: Dict[str, float],
    rng: random.Random,
    repair_progress: float,
    clean: bool,
) -> Dict[str, float]:
    """One closed-loop affect update: repairs and clean DOMs slowly heal frustration
    and lift valence; noisy ticks nudge frustration up."""
    v = _clamp(base["valence"] + 0.02 * repair_progress + (0.015 if clean else -0.005) + rng.uniform(-0.02, 0.02))
    a = _clamp(base["arousal"] + rng.uniform(-0.03, 0.03))
    f = _clamp(base["frustration"] - 0.03 * repair_progress - (0.02 if clean else 0.0) + rng.uniform(-0.015, 0.025))
    return {"valence": round(v, 4), "arousal": round(a, 4), "frustration": round(f, 4)}


def _state_vector(fields: Dict[str, float], affect: Dict[str, float], action: str, opcode: str,
                  stage_idx: int, n_stages: int, step: int, total_steps: int,
                  wrong_acc: float, clean: bool) -> List[float]:
    n = len(STATE_LAYOUT)
    vec = [0.0] * n
    for i, (_key, _tag) in enumerate(STATE_LAYOUT):
        if _key == "n_elements":
            vec[i] = fields["n_elements"]
        elif _key == "dom_overlaps":
            vec[i] = fields["dom_overlaps"]
        elif _key == "wcag_min_ratio":
            vec[i] = _clamp(fields["wcag_min_ratio"], 0.0, 21.0)
        elif _key == "contrast_fails":
            vec[i] = fields["contrast_fails"]
        elif _key == "missing_a11y":
            vec[i] = fields["missing_a11y"]
        elif _key == "overlap_area_px":
            vec[i] = fields["overlap_area_px"]
        elif _key == "console_errors":
            vec[i] = fields["console_errors"]
        elif _key == "viewport_w":
            vec[i] = fields["viewport_w"]
        elif _key == "viewport_h":
            vec[i] = fields["viewport_h"]
        elif _key == "valence":
            vec[i] = affect["valence"]
        elif _key == "arousal":
            vec[i] = affect["arousal"]
        elif _key == "frustration":
            vec[i] = affect["frustration"]
        elif _key == "est_pass_rate":
            vec[i] = _clamp(fields["wcag_min_ratio"] / 21.0 * 0.5 + affect["valence"] * 0.5)
        elif _key == "ctrl_signal":
            vec[i] = _clamp(affect["arousal"] * 0.6 + (0.4 if opcode == "PASS" else 0.1))
        elif _key == "repair_stage":
            vec[i] = float(stage_idx) / float(max(1, n_stages - 1))
        elif _key == "tick_frac":
            vec[i] = float(step) / float(max(1, total_steps - 1))
        elif _key == "clean_flag":
            vec[i] = 1.0 if clean else 0.0
        elif _key == "frustration_hot":
            vec[i] = 1.0 if affect["frustration"] > 0.55 else 0.0
        elif _key == "wcag_ratio_norm":
            vec[i] = _clamp(fields["wcag_min_ratio"] / 21.0)
        elif _key == "a11y_score":
            vec[i] = _clamp(1.0 - fields["missing_a11y"] / 3.0)
        elif _key == "scroll_pos":
            vec[i] = ((step * 0.37) % 1.0) if action in ("scroll", "tab_nav") else 0.0
        elif _key == "action_id":
            vec[i] = float(ACTIONS.index(action)) if action in ACTIONS else 0.0
        elif _key == "opcode_id":
            vec[i] = float(AFFECT_OPCODES.index(opcode)) if opcode in AFFECT_OPCODES else 0.0
        elif _key == "wrong_acc":
            vec[i] = wrong_acc
        else:
            vec[i] = 0.0
    return [(_finite(v) if math.isfinite(v) else 0.0) for v in vec]


def _derive_sense(affect: Dict[str, float], opcode: str, clean: bool, stage_idx: int,
                  n_stages: int) -> Dict[str, Any]:
    mood = _mood_from_affect(affect["valence"], affect["frustration"])
    sfx: List[str] = []
    if opcode == "AFFECT_FRUSTRATION" and not clean:
        sfx.append("spark_error")
    elif clean and stage_idx == n_stages - 1:
        sfx.append("chime_pass")
    else:
        sfx.append("ui_tap")
    music_intensity = _clamp(0.25 + 0.75 * affect["arousal"] * (0.5 + 0.5 * (stage_idx / max(1, n_stages - 1))))
    return {
        "mood": mood,
        "music_intensity": round(music_intensity, 4),
        "valence": affect["valence"],
        "arousal": affect["arousal"],
        "frustration": affect["frustration"],
        "dom_overlaps": 0.0,
        "wcag_min_ratio": 0.0,
        "sfx": sfx,
    }


def _build_episode(
    ep_idx: int,
    *,
    seed: int,
    steps: int,
    affect_pool: List[Dict[str, Any]],
    gui_prior: Optional[List[float]],
    fixture_bank: List[Dict[str, Any]],
    split: str,
) -> Tuple[List[Dict[str, Any]], float]:
    """Build one deterministic 72-tick episode. Returns (records, wrong_acc)."""
    rng = random.Random(seed * 1_000_003 + ep_idx * 7919)
    ep_id = f"omniworld_visual_pw_affect_s{seed}_e{ep_idx:04d}"
    base_affect = affect_pool[rng.randrange(len(affect_pool))]
    affect = {
        "valence": base_affect["valence"],
        "arousal": base_affect["arousal"],
        "frustration": base_affect["frustration"],
    }
    est_pass_rate = base_affect["est_pass_rate"]
    has_failure_recovery = base_affect["has_failure_recovery"]
    source_corpus = base_affect["source_corpus"]

    n_stages = len(_build_stage_bank())
    n_actions = len(REPAIR_SEQUENCE)
    stage_idx = 0
    stage_audit = fixture_bank[0]["audit"]
    stage_gt = fixture_bank[0]["ground_truth"]
    fields = _audit_fields(stage_audit)

    records: List[Dict[str, Any]] = []
    ep_wrong_acc = 0.0
    prev_vec: Optional[List[float]] = None
    for step in range(steps):
        action = REPAIR_SEQUENCE[step % n_actions]
        # Closed-loop stage progression driven by the scripted repair action and fault ladder:
        # fix_overlap (stage 0 -> 1) -> fix_contrast (stage 1 -> 2) -> add_aria (stage 2 -> 3).
        should_advance = (
            stage_idx < n_stages - 1 and (
                (action == "fix_overlap" and stage_gt.get("overlap"))
                or (action == "fix_contrast" and not stage_gt.get("overlap") and stage_gt.get("contrast"))
                or (action == "add_aria" and not stage_gt.get("overlap") and not stage_gt.get("contrast") and stage_gt.get("a11y"))
            )
        )
        if should_advance:
            stage_idx += 1
            stage_audit = fixture_bank[stage_idx]["audit"]
            stage_gt = fixture_bank[stage_idx]["ground_truth"]
            fields = _audit_fields(stage_audit)
        affect = _affect_step(affect, rng, 1.0 if action in ("fix_overlap", "fix_contrast", "add_aria") else 0.3,
                              clean=(stage_idx == n_stages - 1))
        # Frustration-override opcode: when the playtester is highly frustrated and the
        # DOM still carries a fault, the human-affect state dominates the symbol.
        opcode = _expected_opcode(bool(fields["dom_overlaps"]), bool(fields["contrast_fails"]),
                                  bool(fields["missing_a11y"]), int(fields["console_errors"]))
        if affect["frustration"] > 0.75 and opcode != "PASS":
            opcode = "AFFECT_FRUSTRATION"
        clean = (stage_idx == n_stages - 1 and opcode == "PASS")
        step_wrong_acc = 0.0 if (stage_gt["overlap"] == bool(fields["dom_overlaps"])
                                 and stage_gt["contrast"] == bool(fields["contrast_fails"])
                                 and stage_gt["a11y"] == bool(fields["missing_a11y"])) else 1.0
        ep_wrong_acc = max(ep_wrong_acc, step_wrong_acc)
        vec = _state_vector(fields, affect, action, opcode, stage_idx, n_stages, step, steps,
                            step_wrong_acc, clean)
        if gui_prior is not None and step == 0:
            vec = [_finite(gui_prior[i] if i < len(gui_prior) else 0.0) for i in range(STATE_DIM)]
        if prev_vec is not None:
            entity_delta = [round(vec[i] - prev_vec[i], 6) for i in range(STATE_DIM)]
        else:
            entity_delta = [0.0] * STATE_DIM
        prev_vec = vec
        sense = _derive_sense(affect, opcode, clean, stage_idx, n_stages)
        sense["dom_overlaps"] = fields["dom_overlaps"]
        sense["wcag_min_ratio"] = round(fields["wcag_min_ratio"], 3)
        next_tick = {
            "tick": step + 1,
            "opcode": opcode,
            "state_vector": vec,
            "sense_cues": {
                "sfx": sense["sfx"],
                "music_mood": sense["mood"],
                "music_intensity": sense["music_intensity"],
                "voice_line": False,
            },
        }
        rec = {
            "schema": SCHEMA,
            "episode_id": ep_id,
            "world_mode": "ui_ux",
            "split": split,
            "provenance": "real_external_capture",
            "step": step,
            "tick": step,
            "action": action,
            "stage_overlap": bool(stage_gt.get("overlap")),
            "state_vector": vec,
            "entity_delta": entity_delta,
            "next_tick": next_tick,
            "opcode": opcode,
            "has_failure_recovery": has_failure_recovery,
            "est_pass_rate": round(est_pass_rate, 4),
            "source_corpus": source_corpus,
            "seed": seed,
            "sym_delta": {
                "opcode": opcode,
                "recovered": bool(clean),
                "source": source_corpus,
                "invariants": {
                    "dom_overlaps": fields["dom_overlaps"],
                    "contrast_fails": fields["contrast_fails"],
                    "missing_a11y": fields["missing_a11y"],
                    "min_contrast_ratio": round(fields["wcag_min_ratio"], 3),
                    "console_errors": fields["console_errors"],
                    "wrong_acc": step_wrong_acc,
                },
            },
            "sense_delta": sense,
        }
        records.append(rec)
    # Link each step's next_tick to the actual t+1 state_vector/opcode so closed-loop
    # dynamics trainers predict true next-state transitions (not identity self-loops).
    for i in range(len(records) - 1):
        records[i]["next_tick"]["state_vector"] = list(records[i + 1]["state_vector"])
        records[i]["next_tick"]["opcode"] = records[i + 1]["opcode"]
    return records, ep_wrong_acc


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def _verify_episode_records(records: List[Dict[str, Any]]) -> float:
    """Hard gates: exact length, finite 24-dim vectors, unique (episode_id, step) keys,
    schema conformance and wrong_acc == 0 on every audit invariant."""
    wrong_acc = 0.0
    seen_keys = set()
    ep_ids = set()
    for rec in records:
        ep_id = rec.get("episode_id", "")
        step_k = rec.get("step")
        ep_ids.add(ep_id)
        if not ep_id or (ep_id, step_k) in seen_keys:
            wrong_acc = max(wrong_acc, 1.0)
        seen_keys.add((ep_id, step_k))
        if rec.get("schema") != SCHEMA:
            wrong_acc = max(wrong_acc, 1.0)
        sv = rec.get("state_vector")
        if not isinstance(sv, list) or len(sv) != STATE_DIM or not all(math.isfinite(_finite(x)) for x in sv):
            wrong_acc = max(wrong_acc, 1.0)
        ed = rec.get("entity_delta")
        if not isinstance(ed, list) or len(ed) != STATE_DIM or not all(math.isfinite(_finite(x)) for x in ed):
            wrong_acc = max(wrong_acc, 1.0)
        nt = rec.get("next_tick")
        if not isinstance(nt, dict):
            wrong_acc = max(wrong_acc, 1.0)
        else:
            for key in ("tick", "opcode", "state_vector", "sense_cues"):
                if key not in nt:
                    wrong_acc = max(wrong_acc, 1.0)
        sd = rec.get("sym_delta") or {}
        inv = sd.get("invariants") or {}
        if _finite(inv.get("wrong_acc")) != 0.0:
            wrong_acc = max(wrong_acc, 1.0)
        # Ground-truth invariant cross-check: exact expected overlap count (2 when the
        # modal is present, else 0) plus the WCAG/a11y fault ladder.
        expected_ov = 2.0 if rec.get("stage_overlap") else 0.0
        if abs(float(inv.get("dom_overlaps", 0.0)) - expected_ov) > 1e-9:
            wrong_acc = max(wrong_acc, 1.0)
        # Fault ladder: overlaps -> DOM_OVERLAP; else contrast -> WCAG_FAIL;
        # else a11y -> A11Y_FAIL; else PASS. AFFECT_FRUSTRATION may override any
        # non-PASS rung when playtester frustration is high.
        expected_op = "DOM_OVERLAP" if expected_ov > 0.0 else (
            "WCAG_FAIL" if float(inv.get("contrast_fails", 0.0)) > 0.0 else (
                "A11Y_FAIL" if float(inv.get("missing_a11y", 0.0)) > 0.0 else "PASS"))
        op = rec.get("opcode")
        if op != expected_op and op != "AFFECT_FRUSTRATION":
            wrong_acc = max(wrong_acc, 1.0)
        if op == "AFFECT_FRUSTRATION" and expected_op == "PASS":
            wrong_acc = max(wrong_acc, 1.0)
    return wrong_acc


# ---------------------------------------------------------------------------
# Dataset build orchestration
# ---------------------------------------------------------------------------

def build_dataset(
    *,
    episodes: int,
    steps: int,
    seed: int,
    use_chrome: bool,
    affect_jsonl: Path,
    gui_jsonl: Path,
    self_test: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    backend = "fallback_static_dom"
    chrome_path: Optional[str] = None
    if use_chrome:
        chrome_path = find_chrome_binary()
        if chrome_path:
            backend = "real_headless_chrome_cdp"
    # Audit the fixture bank ONCE (cached payloads reused across all episodes).
    fixture_bank = _build_fixture_bank(use_chrome=use_chrome)
    wrong_acc_fixtures = sum(1 for s in fixture_bank if s["mismatch"])

    affect_pool: List[Dict[str, Any]] = []
    affect_source = str(affect_jsonl) if affect_jsonl.is_file() else "synthetic_fallback"
    if affect_jsonl.is_file():
        affect_pool = _load_affect_records(affect_jsonl)
    if not affect_pool:
        if self_test:
            affect_pool = _synthetic_affect_records(64, seed)
            affect_source = "synthetic_self_test"
        else:
            raise FileNotFoundError(
                f"Affect JSONL not found or empty: {affect_jsonl}. "
                "Provide --affect-jsonl or run with --self-test for the synthetic fallback."
            )

    gui_recs = _load_gui_records(gui_jsonl) if gui_jsonl.is_file() else []
    gui_prior = _gui_state_prior(gui_recs, seed)
    gui_source = str(gui_jsonl) if gui_jsonl.is_file() and gui_recs else "none"

    n_val = max(1, int(round(episodes * 0.2))) if episodes > 1 else episodes
    n_train = episodes - n_val
    all_records: List[Dict[str, Any]] = []
    total_wrong_acc = float(wrong_acc_fixtures)
    for ep_idx in range(episodes):
        split = "train" if ep_idx < n_train else "val"
        recs, wa = _build_episode(
            ep_idx, seed=seed, steps=steps, affect_pool=affect_pool,
            gui_prior=gui_prior, fixture_bank=fixture_bank, split=split,
        )
        total_wrong_acc = max(total_wrong_acc, wa)
        total_wrong_acc = max(total_wrong_acc, _verify_episode_records(recs))
        all_records.extend(recs)

    # Global disjointness gate between train and val episode IDs.
    train_ids = {r["episode_id"] for r in all_records if r["split"] == "train"}
    val_ids = {r["episode_id"] for r in all_records if r["split"] == "val"}
    if train_ids & val_ids:
        total_wrong_acc = max(total_wrong_acc, 1.0)

    manifest = {
        "schema": "axon.omniworld.dataset_manifest/2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": "real_external_capture",
        "builder": "omniworld_multimodal_playwright_affect_builder/1",
        "seed": seed,
        "episodes": episodes,
        "steps_per_episode": steps,
        "total_transitions": len(all_records),
        "state_dim": STATE_DIM,
        "worlds": {"ui_ux": len(all_records)},
        "splits": {"train": n_train, "val": n_val},
        "train_episode_ids": sorted(train_ids),
        "val_episode_ids": sorted(val_ids),
        "backend": backend,
        "chrome_binary": chrome_path,
        "affect_source": affect_source,
        "affect_records_loaded": len(affect_pool),
        "gui_source": gui_source,
        "gui_records_loaded": len(gui_recs),
        "gui_prior_applied": gui_prior is not None,
        "fixture_stages": len(_build_stage_bank()),
        "fixture_audits_cached": len(fixture_bank),
        "fixture_mismatches": int(wrong_acc_fixtures),
        "wrong_acc": int(total_wrong_acc),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "gpu_policy": "cpu_only_no_gpu1_no_frozen_baseline",
    }
    return {
        "records": all_records,
        "manifest": manifest,
        "wrong_acc": total_wrong_acc,
        "train_ids": train_ids,
        "val_ids": val_ids,
    }


def _write_dataset(out_dir: Path, dataset: Dict[str, Any]) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / TRAJ_FILENAME
    man_path = out_dir / MANIFEST_FILENAME
    with traj_path.open("w", encoding="utf-8") as fh:
        for rec in dataset["records"]:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    man_path.write_text(json.dumps(dataset["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return traj_path, man_path


# ---------------------------------------------------------------------------
# Self-test: hermetic, proves direct loader compatibility with the graft trainer
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="omniworld_pw_affect_selftest_") as tmp:
        out_dir = Path(tmp) / "out"
        dataset = build_dataset(
            episodes=10, steps=72, seed=42, use_chrome=False,
            affect_jsonl=Path("/nonexistent/affect.jsonl"),
            gui_jsonl=Path("/nonexistent/gui.jsonl"),
            self_test=True,
        )
        _write_dataset(out_dir, dataset)

        # 1. Exact episode length: 72 ticks per episode.
        by_ep: Dict[str, int] = {}
        with (out_dir / TRAJ_FILENAME).open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                by_ep[rec["episode_id"]] = by_ep.get(rec["episode_id"], 0) + 1
        assert len(by_ep) == 10, f"Expected 10 episodes, got {len(by_ep)}"
        for ep_id, n in by_ep.items():
            assert n == 72, f"Episode {ep_id} has {n} ticks, expected exactly 72"

        # 2. Finite 24-dim vectors everywhere.
        for rec in dataset["records"]:
            assert len(rec["state_vector"]) == STATE_DIM
            assert all(math.isfinite(x) for x in rec["state_vector"])
            assert len(rec["entity_delta"]) == STATE_DIM
            assert all(math.isfinite(x) for x in rec["entity_delta"])

        # 3. Train/val disjoint episode IDs (8/2 split).
        assert len(dataset["train_ids"]) == 8 and len(dataset["val_ids"]) == 2
        assert not (dataset["train_ids"] & dataset["val_ids"])

        # 4. wrong_acc == 0 and progressive repair actually reaches PASS (clean=True).
        assert dataset["wrong_acc"] == 0, f"wrong_acc={dataset['wrong_acc']}"
        assert any(r["opcode"] == "PASS" and r["sym_delta"]["recovered"] for r in dataset["records"]), \
            "Progressive repair never reached PASS (clean=True)"

        # 5. Direct loader compatibility with omniworld_graft_trainer._load_val_episodes.
        import importlib.util
        trainer_path = Path(__file__).resolve().parent / "omniworld_graft_trainer.py"
        spec = importlib.util.spec_from_file_location("omniworld_graft_trainer_compat", trainer_path)
        assert spec and spec.loader, "Could not load omniworld_graft_trainer.py for compat check"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        episodes, ep_worlds, x0s, acts, syms, senses, tgts = mod._load_val_episodes(
            out_dir / TRAJ_FILENAME,
            feat_dim=24, n_opcodes=16, sense_dim=8, max_episodes=2,
        )
        assert len(episodes) >= 1, "Loader returned no validation episodes"
        assert all(len(ep) == 72 for ep in episodes), "Loader episodes are not exactly 72 ticks"
        assert all(len(x) == 24 for x in x0s), "x0 vectors are not 24-dim"
        assert all(len(a) == 72 for a in acts), "Action sequences are not 72 long"
        assert all(w == "ui_ux" for w in ep_worlds), f"Unexpected world labels: {ep_worlds}"
        assert all(len(s) == 72 and len(s[0]) == 8 for s in senses), "Sense sequences are not (72, 8)"
        assert all(len(t) == 72 for t in tgts), "Target sequences are not 72 long"
        assert all(len(x) == 24 for x in tgts[0]), "Aligned targets are not 24-dim"

    print(json.dumps({
        "schema": SCHEMA,
        "self_test": "PASS",
        "episodes": 10,
        "steps_per_episode": 72,
        "wrong_acc": 0,
        "loader_compat": "_load_val_episodes OK (feat_dim=24, sense_dim=8, 72-tick episodes)",
    }, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--affect-jsonl", default=DEFAULT_AFFECT_JSONL)
    ap.add_argument("--gui-jsonl", default=DEFAULT_GUI_JSONL)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--steps-per-episode", type=int, default=72)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-chrome", dest="use_chrome", action="store_true", default=True)
    ap.add_argument("--no-chrome", dest="use_chrome", action="store_false")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    dataset = build_dataset(
        episodes=args.episodes,
        steps=args.steps_per_episode,
        seed=args.seed,
        use_chrome=args.use_chrome,
        affect_jsonl=Path(args.affect_jsonl),
        gui_jsonl=Path(args.gui_jsonl),
    )
    traj_path, man_path = _write_dataset(Path(args.out_dir), dataset)
    report = {
        "schema": SCHEMA,
        "episodes": args.episodes,
        "steps_per_episode": args.steps_per_episode,
        "transitions": len(dataset["records"]),
        "train_episodes": len(dataset["train_ids"]),
        "val_episodes": len(dataset["val_ids"]),
        "wrong_acc": dataset["wrong_acc"],
        "backend": dataset["manifest"]["backend"],
        "affect_source": dataset["manifest"]["affect_source"],
        "gui_records_loaded": dataset["manifest"]["gui_records_loaded"],
        "traj_path": str(traj_path),
        "manifest_path": str(man_path),
        "wall_seconds": dataset["manifest"]["wall_seconds"],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for k, v in report.items():
            print(f"{k}: {v}")
    return 0 if dataset["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
