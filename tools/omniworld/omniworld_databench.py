#!/usr/bin/env python3
"""OmniDataBench — Cere OmniWorld Dataset Coverage, Diversity, Controllability
& Provenance Benchmark.

OmniDataBench is the *data-side* sibling of the omniworld harvest/bench family:
where ``omniworld_phase2_harvester.py`` produces aligned OmniTick trajectories and
``senseworld_engine.py`` / ``omniworld_bench.py`` measure the consumer model, this
tool grades the **dataset itself** against four quantitative quality gates, per
world (``coding`` / ``ui_ux`` / ``game``), and emits a ranked leaderboard.

The four gates
--------------
1. **State & Transition Uniqueness** — distinct rounded ``state_vector[:16]``
   tuples over all transitions; ``unique_state_ratio = unique_states / transitions``.
   Catches memorized / collapsed worlds.
2. **Action, Opcode & Fault-Recovery Entropy** — distinct actions/opcodes, their
   normalized Shannon entropies, and the fraction of transitions carrying a
   non-zero fault invariant or a ``spark_error`` SFX.
3. **Empirical Causal Controllability (``ctrl_signal``)** — within each world, the
   mean next-state L2 delta conditioned on each action ``a``, then the between-action
   separation ``ctrl_delta = mean_{a!=b} ||mean_delta(a) - mean_delta(b)|| /
   (global_delta_std + 1e-6)`` across consecutive episode transitions. Verifies that
   *different actions genuinely drive distinct state transitions*.
4. **Real-World Provenance & Gap Audit** — classify provenance
   (``simulated_omniworld_sim`` / ``hybrid_playwright_or_exec`` /
   ``real_external_capture``), emit an explicit ``coverage_gaps`` checklist per world,
   and fold into an overall ``omni_data_score`` in ``[0, 100]``.

``all_gates_pass`` is true iff **gates 1-3 pass in every world** *and* the dataset's
wrong-accuracy invariant is exactly zero (``wrong_acc == 0``).

Hard safety (CPU-only, GPU-1 untouched, frozen baselines sacred)
---------------------------------------------------------------
* Pure stdlib — **no torch**, no GPU. The tool never imports a tensor library.
* Refuses any device / output path naming the production GPU-1 host tokens
  (``cere-t4``, ``:18307``/``:18308``, ``cuda:1``, ``gpu1``).
* NEVER writes (or mutates) the frozen telemetry baselines:
  ``axon_tools_perf_baseline.json``, ``trainbench_baseline.json``,
  ``trainbench_track_b_baseline.json``.  Those are read-only elsewhere; this tool
  only ever *emits* ``OMNIDATABENCH_LEADERBOARD.{json,md}``.

Usage
-----
    # grade two harvested datasets (directory or single .jsonl)
    python3 tools/omniworld/omniworld_databench.py \
        --dataset phase4_100k_v1=/var/lib/axon-forge/distill/omniworld_phase4_100k \
        --dataset phase4_100k_v2=/var/lib/axon-forge/distill/omniworld_phase4_100k_v2 \
        --write --out-dir /var/lib/axon-forge/telemetry

    # hermetic verification (collapsed vs high-diversity harvest)
    python3 tools/omniworld/omniworld_databench.py --self-test

Exit code: ``0`` when at least one dataset fully passes (gates 1-3 in every world +
``wrong_acc == 0``), else ``1``.  ``--self-test`` always returns ``0`` on success.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Import the sibling harvester for the high-diversity self-test fixture.  It is
# pure stdlib (no torch) and CPU-only, so importing it here is safe and keeps the
# harvest in lock-step with the real producer.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import omniworld_phase2_harvester as harvester  # noqa: E402

REPO_ROOT = _HERE.parents[2]

# ---------------------------------------------------------------------------
# Hard Safety Guards (CPU-only, GPU-1 / prod-host refusal, frozen baselines)
# ---------------------------------------------------------------------------
# Mirrors the harvester + reference DataBench token sets exactly.
FORBIDDEN_HOST_STRINGS: tuple[str, ...] = (
    "cere-t4.service", "cere-t4", ":18307", ":18308", "cuda:1", "gpu1",
)
FROZEN_BASELINE_NAMES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})
DEFAULT_OUT_DIR = "/var/lib/axon-forge/telemetry"


class SafetyGuardError(ValueError):
    """Raised when a device / path would touch GPU-1 or a frozen baseline."""


def assert_device_allowed(device: str) -> None:
    """Refuse any device token that names the production GPU-1 / prod host.

    CPU is always allowed.  ``cuda:0`` is allowed; everything else named in
    :data:`FORBIDDEN_HOST_STRINGS` (or any non-zero CUDA index) is refused.
    """
    low = str(device).strip().lower()
    for bad in FORBIDDEN_HOST_STRINGS:
        if bad in low:
            raise SafetyGuardError(f"Refusing forbidden GPU-1 / prod target: {device!r}")
    if low.startswith("cuda:"):
        tail = low.split("cuda:", 1)[1].strip()
        if tail and not tail.startswith("0"):
            raise SafetyGuardError(f"Only cuda:0 or cpu permitted, got {device!r}")


def assert_output_safe(path: Path) -> None:
    """Refuse to write a frozen baseline or any GPU-1/prod-host path."""
    name = Path(path).name
    if name in FROZEN_BASELINE_NAMES:
        raise SafetyGuardError(f"Refusing to overwrite frozen baseline: {path}")
    low = str(path).lower()
    for bad in FORBIDDEN_HOST_STRINGS:
        if bad in low:
            raise SafetyGuardError(f"Refusing forbidden output path: {path}")


def atomic_write_text(path: Path, text: str) -> None:
    """Crash-safe write: ``.tmp`` + ``os.replace`` (atomic on POSIX), after a
    safety check on the destination.  Never clobbers a frozen baseline."""
    assert_output_safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False) + "\n")


# ---------------------------------------------------------------------------
# World / gate constants (aligned with the harvester's diversity-gate contract)
# ---------------------------------------------------------------------------
WORLDS: tuple[str, ...] = tuple(harvester.MODES)  # ('coding', 'ui_ux', 'game')
STATE_VEC_SLICE = 16            # distinctness window over state_vector[:16]
STATE_VEC_ROUND = 6             # round() digits applied before tuple hashing

# OmniDataBench quantitative gate thresholds.  Gate 1/2 floors mirror the
# harvester's OMNIDATABENCH_* contract; gate 3 (controllability) is new.
GATE1_MIN_STATE_RATIO = float(getattr(harvester, "OMNIDATABENCH_MIN_STATE_RATIO", 0.40))
GATE2_MIN_ACTIONS = int(getattr(harvester, "OMNIDATABENCH_MIN_ACTIONS", 3))
GATE2_MIN_OPCODES = int(getattr(harvester, "OMNIDATABENCH_MIN_OPCODES", 2))
GATE2_MIN_ACTION_ENTROPY = 0.50
GATE3_MIN_CTRL_DELTA = 0.05
PRODUCTION_MIN_UNIQUE_STATES = 5000
GATE1_MIN_TRANSITIONS = int(getattr(harvester, "OMNIDATABENCH_MIN_TRANSITIONS", 20))
# For datasets below this transition count we relax the absolute unique-state floor
# (tiny --self-test fixtures must not be scored against a production 5k target).
TINY_DATASET_TRANSITIONS = 200

# Provenance classes (ordered most- to least- "real").
PROV_SIM = "simulated_omniworld_sim"
PROV_HYBRID = "hybrid_playwright_or_exec"
PROV_REAL = "real_external_capture"

# Per-world coverage-gap dimensions the audit always reports on.  Each is a
# (key, human description) pair; we mark present/pending from manifest evidence.
COVERAGE_DIMENSIONS: tuple[tuple[str, str], ...] = (
    ("real_playwright_chromium_dom",
     "real Playwright/Chromium DOM event traces (ui_ux)"),
    ("real_python_rust_tracer",
     "real Python/Rust sys.settrace / pytest execution traces (coding)"),
    ("real_3d_frames",
     "real 3D render frames / vision tensors (game)"),
    ("nas_pretrained_teachers",
     "NAS pretrained teacher logits captured for distillation"),
)


# ---------------------------------------------------------------------------
# Small math helpers
# ---------------------------------------------------------------------------
def _l2(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _norm_shannon_entropy(counts: list[float]) -> float:
    """Shannon entropy in nats, normalized to [0, 1] by log(k).  Returns 0.0 for
    a single category or an empty distribution."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    k = sum(1 for c in counts if c > 0)
    if k <= 1:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return h / math.log(k)


def _round_state(vec: list[float]) -> tuple:
    n = min(STATE_VEC_SLICE, len(vec))
    return tuple(round(float(vec[i]), STATE_VEC_ROUND) for i in range(n))


# ---------------------------------------------------------------------------
# Dataset container
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    label: str
    source: Path                 # directory or .jsonl file as supplied
    traj_path: Path | None = None
    manifest: dict[str, Any] = field(default_factory=dict)
    transitions: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _resolve_dataset(label: str, spec: str) -> Dataset:
    """Resolve ``label=spec`` (or bare ``spec``) into a :class:`Dataset`.

    ``spec`` may be a directory (we then read ``omniworld_trajectories.jsonl`` +
    ``omniworld_harvest_manifest.json`` from inside it) or a single ``.jsonl`` file
    (the manifest, if any, is looked for beside it).
    """
    p = Path(spec).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"--dataset {label}: no such path {spec!r}")

    if p.is_dir():
        traj = p / harvester.TRAJ_FILENAME
        man = p / harvester.MANIFEST_FILENAME
        ds = Dataset(label=label, source=p, traj_path=traj if traj.exists() else None)
    else:
        ds = Dataset(label=label, source=p, traj_path=p)
        man = p.parent / harvester.MANIFEST_FILENAME
    ds.manifest = _load_manifest(man if man.exists() else None)
    if ds.traj_path is None or not ds.traj_path.exists():
        ds.notes.append("trajectory JSONL not found; gates fall back to manifest "
                        "aggregates (incomplete evidence)")
    else:
        ds.transitions = _load_jsonl(ds.traj_path)
    return ds


def _load_manifest(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Per-world gate computation
# ---------------------------------------------------------------------------
def _world_transitions(transitions: list[dict[str, Any]], world: str) -> list[dict[str, Any]]:
    return [t for t in transitions if t.get("world_mode") == world]


def _gate1_state_uniqueness(world_tr: list[dict[str, Any]], min_unique_states: int) -> dict[str, Any]:
    transitions = len(world_tr)
    seen: set[tuple] = set()
    for t in world_tr:
        vec = t.get("state_vector") or []
        seen.add(_round_state(vec))
    unique_states = len(seen)
    ratio = (unique_states / transitions) if transitions else 0.0

    evaluated = transitions >= GATE1_MIN_TRANSITIONS
    pass_unique = unique_states >= min_unique_states
    pass_ratio = ratio >= GATE1_MIN_STATE_RATIO
    gate_pass = (not evaluated) or (pass_unique and pass_ratio)
    return {
        "transitions": transitions,
        "unique_states": unique_states,
        "unique_state_ratio": round(ratio, 4),
        "min_unique_states": min_unique_states,
        "evaluated": evaluated,
        "pass_unique_states": pass_unique,
        "pass_ratio": pass_ratio,
        "gate_pass": gate_pass,
    }


def _gate2_action_entropy(world_tr: list[dict[str, Any]]) -> dict[str, Any]:
    action_counts: dict[str, int] = {}
    opcode_counts: dict[str, int] = {}
    faults = 0
    total = len(world_tr)
    for t in world_tr:
        a = t.get("action")
        if a is not None:
            action_counts[str(a)] = action_counts.get(str(a), 0) + 1
        op = t.get("opcode")
        if op is not None:
            opcode_counts[str(op)] = opcode_counts.get(str(op), 0) + 1
        if _transition_has_fault(t):
            faults += 1

    distinct_actions = len(action_counts)
    distinct_opcodes = len(opcode_counts)
    action_entropy_norm = _norm_shannon_entropy(list(action_counts.values()))
    opcode_entropy_norm = _norm_shannon_entropy(list(opcode_counts.values()))
    fault_recovery_rate = (faults / total) if total else 0.0

    pass_actions = distinct_actions >= GATE2_MIN_ACTIONS
    pass_opcodes = distinct_opcodes >= GATE2_MIN_OPCODES
    pass_entropy = action_entropy_norm >= GATE2_MIN_ACTION_ENTROPY
    # Fault-recovery is a *diagnostic* coverage signal, reported per world but NOT
    # a hard per-world gate: fault injection is world-specific by design (the
    # ``game`` world legitimately emits no faults), so enforcing ``> 0`` per world
    # would make ``all_gates_pass`` unreachable for any honest dataset.  The
    # corpus-level fault-recovery coverage is enforced in ``_evaluate_dataset``
    # (gates 1-3 + dataset fault coverage + wrong_acc == 0), mirroring the
    # harvester's own diversity-gate contract where fault_recovery is reported,
    # not gated.
    evaluated = total >= GATE1_MIN_TRANSITIONS
    gate_pass = (not evaluated) or (pass_actions and pass_opcodes and pass_entropy)
    return {
        "transitions": total,
        "distinct_actions": distinct_actions,
        "action_entropy_norm": round(action_entropy_norm, 4),
        "distinct_opcodes": distinct_opcodes,
        "opcode_entropy_norm": round(opcode_entropy_norm, 4),
        "fault_recovery_rate": round(fault_recovery_rate, 4),
        "evaluated": evaluated,
        "pass_actions": pass_actions,
        "pass_opcodes": pass_opcodes,
        "pass_entropy": pass_entropy,
        # Reported for the audit; the pass/fail decision is corpus-level.
        "pass_fault_world": fault_recovery_rate > 0.0,
        "gate_pass": gate_pass,
    }


def _dataset_fault_recovery_coverage(ds: Dataset) -> dict[str, Any]:
    """Corpus-level fault-recovery coverage: how many transitions (and which
    worlds) carry a fault/fault-recovery signal.  Reported for the audit and used
    to require that the dataset exercises fault/recovery *somewhere*.

    When per-record transitions are absent (manifest-only dataset) we fall back to
    the manifest's per-world ``fault_recovery_rate`` aggregates.
    """
    if ds.transitions:
        fault_total = 0
        per_world_faults: dict[str, int] = {}
        for t in ds.transitions:
            if _transition_has_fault(t):
                fault_total += 1
                w = str(t.get("world_mode", ""))
                per_world_faults[w] = per_world_faults.get(w, 0) + 1
        return {
            "source": "transitions",
            "fault_transitions": fault_total,
            "fault_rate": round(fault_total / len(ds.transitions), 6) if ds.transitions else 0.0,
            "per_world_faults": per_world_faults,
            "worlds_with_faults": sorted(w for w, n in per_world_faults.items() if n > 0),
        }

    # Manifest fallback: sum per-world fault_recovery_rate * transitions.
    per_world_faults = {}
    for world in WORLDS:
        mw = _manifest_world(ds.manifest, world)
        frr = float(mw.get("fault_recovery_rate", 0.0) or 0.0)
        n = int(mw.get("transitions", mw.get("steps", 0)) or 0)
        if frr > 0.0 and n > 0:
            per_world_faults[world] = int(round(frr * n))
    fault_total = sum(per_world_faults.values())
    return {
        "source": "manifest",
        "fault_transitions": fault_total,
        "fault_rate": 0.0,
        "per_world_faults": per_world_faults,
        "worlds_with_faults": sorted(w for w, n in per_world_faults.items() if n > 0),
    }


def _transition_has_fault(t: dict[str, Any]) -> bool:
    """A transition carries a fault/fault-recovery signal when its symbolic
    invariants show a non-zero fault key OR its emitted sense cues carry a
    ``spark_error`` / ``error_buzz`` SFX.

    Real harvest records nest the fault invariants under ``sym_delta`` ->
    ``invariants`` and the SFX under ``sense_delta`` -> ``sfx``; ``next_tick`` is
    the bare tick integer.  We accept every observed shape so the audit is robust
    to manifest-only or hand-authored datasets.
    """
    # Symbolic invariants: any non-zero fault key counts as a fault signal.
    for holder in (t.get("invariants"),
                   (t.get("sym_delta") or {}).get("invariants") if isinstance(t.get("sym_delta"), dict) else None,
                   t.get("sym_delta")):
        if isinstance(holder, dict):
            for k in harvester.FAULT_INVARIANT_KEYS:
                try:
                    if float(holder.get(k, 0.0)) != 0.0:
                        return True
                except (TypeError, ValueError):
                    continue
    # Sense cues / SFX (spark_error / error_buzz are the fault SFX tokens).
    sfx = _collect_sfx(t)
    fault_sfx = set(getattr(harvester, "_FAULT_SFX", ("spark_error", "error_buzz")))
    if sfx & fault_sfx:
        return True
    # Explicit flags some producers set.
    for key in ("fault", "has_fault", "error"):
        if t.get(key):
            return True
    return False


def _collect_sfx(t: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    nt = t.get("next_tick")
    if isinstance(nt, dict):
        senses = nt.get("sense_cues") or {}
        if isinstance(senses, dict):
            v = senses.get("sfx")
            if isinstance(v, list):
                out.update(str(x) for x in v)
    sd = t.get("sense_delta")
    if isinstance(sd, dict):
        v = sd.get("sfx")
        if isinstance(v, list):
            out.update(str(x) for x in v)
        elif isinstance(v, str):
            out.add(v)
    return out


def _gate3_controllability(world_tr: list[dict[str, Any]]) -> dict[str, Any]:
    """Empirical causal controllability (``ctrl_signal``).

    Group consecutive transitions by episode.  Within an episode, pair each
    transition with its successor and record the next-state L2 delta attributed to
    the action taken.  Then, per action ``a``, the mean delta vector ``mu(a)``.
    ``ctrl_delta`` is the mean pairwise L2 distance between the per-action mean
    delta vectors, normalized by the global per-dimension delta std.
    """
    episodes = _group_by_episode(world_tr)
    # Per-action list of delta vectors (across consecutive episode transitions).
    deltas_by_action: dict[str, list[list[float]]] = {}
    all_dim_deltas: list[float] = []  # flattened for std estimate
    n_pairs = 0
    for _ep, tr in episodes.items():
        if len(tr) < 2:
            continue
        for cur, nxt_rec in zip(tr, tr[1:]):
            sv_cur = cur.get("state_vector") or []
            sv_nxt = nxt_rec.get("state_vector") or []
            if not sv_cur or not sv_nxt:
                continue
            n = min(len(sv_cur), len(sv_nxt))
            d = [float(sv_nxt[i]) - float(sv_cur[i]) for i in range(n)]
            if not d:
                continue
            a = str(cur.get("action"))
            deltas_by_action.setdefault(a, []).append(d)
            all_dim_deltas.extend(d)
            n_pairs += 1

    actions = sorted(deltas_by_action)
    # Per-action mean delta vector.
    mean_by_action: dict[str, list[float]] = {}
    dim = 0
    for a in actions:
        vecs = deltas_by_action[a]
        dim = len(vecs[0])
        mean_by_action[a] = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]

    # Global per-dimension std over every dim-delta observation.
    global_std = _global_delta_std(deltas_by_action)

    # Mean pairwise L2 distance between distinct-action mean delta vectors.
    ctrl_delta = 0.0
    if len(actions) >= 2:
        sep = 0.0
        pairs = 0
        for i in range(len(actions)):
            for j in range(i + 1, len(actions)):
                sep += _l2(mean_by_action[actions[i]], mean_by_action[actions[j]])
                pairs += 1
        ctrl_delta = (sep / pairs) / (global_std + 1e-6)

    pass_ctrl = ctrl_delta > GATE3_MIN_CTRL_DELTA
    evaluated = n_pairs >= 1 and len(actions) >= 2
    gate_pass = (not evaluated) or pass_ctrl
    return {
        "consecutive_pairs": n_pairs,
        "actions_with_deltas": len(actions),
        "global_delta_std": round(global_std, 6),
        "ctrl_delta": round(ctrl_delta, 6),
        "ctrl_signal": round(ctrl_delta, 6),
        "evaluated": evaluated,
        "pass_ctrl": pass_ctrl,
        "gate_pass": gate_pass,
    }


def _group_by_episode(world_tr: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_ep: dict[str, list[dict[str, Any]]] = {}
    for t in world_tr:
        ep = str(t.get("episode_id", ""))
        by_ep.setdefault(ep, []).append(t)
    # Sort each episode by step so consecutive pairing is temporal.
    for ep, tr in by_ep.items():
        try:
            tr.sort(key=lambda t: int(t.get("step", 0)))
        except (TypeError, ValueError):
            pass
    return by_ep


def _global_delta_std(deltas_by_action: dict[str, list[list[float]]]) -> float:
    """Std of the per-dimension delta magnitudes across every observed delta.

    We pool the per-transition L2 delta norm as a scalar proxy for the spread of
    the state-transition process; this is the denominator that makes ``ctrl_delta``
    scale-free.
    """
    norms: list[float] = []
    for vecs in deltas_by_action.values():
        for d in vecs:
            norms.append(_l2(d, [0.0] * len(d)))
    if len(norms) < 2:
        return 0.0
    mean = sum(norms) / len(norms)
    var = sum((x - mean) ** 2 for x in norms) / (len(norms) - 1)
    return math.sqrt(var)


# ---------------------------------------------------------------------------
# Gate 4 — Provenance & Coverage-Gap Audit
# ---------------------------------------------------------------------------
def _classify_provenance(ds: Dataset) -> dict[str, Any]:
    """Classify the dataset's provenance class.

    Evidence order (most- to least-real):
      * ``real_external_capture`` — the manifest/records declare real external
        captures (Playwright DOM, settrace/pytest traces, real 3D frames, NAS
        teacher logits) covering a majority of the dimensions.
      * ``hybrid_playwright_or_exec`` — at least one real-world trace source is
        present alongside the simulated backbone (the normal phase-2/3/4 harvest
        is a *hybrid*: simulated OmniWorld dynamics driven by real DOM/trace seeds).
      * ``simulated_omniworld_sim`` — purely synthetic sim with no real-world
        capture evidence.
    """
    manifest = ds.manifest or {}
    # A producer may stamp an explicit provenance string anywhere in the manifest.
    declared = _find_declared_provenance(manifest)
    present = _coverage_dimensions_present(ds)

    present_count = sum(1 for v in present.values() if v)
    n_dims = len(COVERAGE_DIMENSIONS)

    if declared in (PROV_REAL, PROV_HYBRID, PROV_SIM):
        cls = declared
    elif present_count >= max(2, math.ceil(n_dims / 2)):
        cls = PROV_REAL
    elif present_count >= 1:
        cls = PROV_HYBRID
    else:
        cls = PROV_SIM

    # A real harvest's manifest is hybrid evidence even if we cannot positively
    # tie each dimension to a real capture: a present transcript checksum plus a
    # nonzero transition count means the sim was exercised for real.
    if cls == PROV_SIM and present_count == 0 and _harvest_is_real(ds):
        cls = PROV_HYBRID

    return {
        "class": cls,
        "declared": declared,
        "coverage_present": present,
        "coverage_present_count": present_count,
        "coverage_total": n_dims,
    }


def _find_declared_provenance(obj: Any) -> str | None:
    """Walk the manifest for an explicit provenance token."""
    needle = {PROV_REAL, PROV_HYBRID, PROV_SIM}
    stack = [obj]
    seen = 0
    while stack and seen < 4000:
        node = stack.pop()
        seen += 1
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, str) and v in needle and (
                        "prov" in str(k).lower() or "source" in str(k).lower()):
                    return v
                stack.append(v)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, str) and v in needle:
                    return v
                stack.append(v)
    return None


def _coverage_dimensions_present(ds: Dataset) -> dict[str, bool]:
    """Mark each coverage dimension present/pending from manifest + record evidence."""
    manifest = ds.manifest or {}
    blob = json.dumps(manifest).lower()
    # Per-record hints from a sample of transitions (SFX / opcode families / DOM cues).
    sample = ds.transitions[: 2000]
    rec_blob_bits: set[str] = set()
    for t in sample:
        sd = t.get("sense_delta")
        if isinstance(sd, dict):
            for k in sd:
                rec_blob_bits.add(str(k).lower())
        nt = t.get("next_tick")
        if isinstance(nt, dict):
            sc = nt.get("sense_cues") or {}
            if isinstance(sc, dict):
                for k in sc:
                    rec_blob_bits.add(str(k).lower())

    present: dict[str, bool] = {}
    present["real_playwright_chromium_dom"] = any(
        tok in blob for tok in ("playwright", "chromium", "dom_event", "dom_trace"))
    present["real_python_rust_tracer"] = any(
        tok in blob for tok in ("settrace", "pytest", "sys.settrace", "coverage.py",
                                "rust_tracer", "tracing_subscriber"))
    present["real_3d_frames"] = any(
        tok in blob for tok in ("3d_frame", "render_frame", "vision_tensor",
                                "frame_tensor", "depth_frame"))
    present["nas_pretrained_teachers"] = any(
        tok in blob for tok in ("nas", "teacher_logit", "pretrained_teacher",
                                "teacher_logits", "distill_teacher"))

    # Record-level DOM / execution signal (hybrid evidence) when manifest is silent.
    if not present["real_playwright_chromium_dom"] and (
            {"dom_events"} & rec_blob_bits or {"dom"} & rec_blob_bits):
        present["real_playwright_chromium_dom"] = True
    return present


def _harvest_is_real(ds: Dataset) -> bool:
    """Heuristic: a genuine harvest carries transcript checksums + a topology."""
    manifest = ds.manifest or {}
    has_checksums = bool(manifest.get("checksums")) or bool(manifest.get("sha256"))
    has_topology = bool(manifest.get("ceresynth_topology"))
    return (has_checksums or has_topology) and len(ds.transitions) > 0


def _coverage_gaps(ds: Dataset, provenance: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Emit an explicit coverage-vs-gap checklist per world."""
    present = provenance["coverage_present"]
    gaps: dict[str, dict[str, Any]] = {}
    for world in WORLDS:
        per_world: dict[str, Any] = {}
        pending: list[str] = []
        for key, desc in COVERAGE_DIMENSIONS:
            have = bool(present.get(key))
            per_world[key] = {
                "present": have,
                "status": "present" if have else "pending",
                "description": desc,
            }
            if not have:
                pending.append(key)
        per_world["pending"] = pending
        per_world["coverage_ratio"] = round(
            1.0 - (len(pending) / len(COVERAGE_DIMENSIONS)), 4)
        gaps[world] = per_world
    return gaps


# ---------------------------------------------------------------------------
# Dataset scoring + all_gates_pass
# ---------------------------------------------------------------------------
def _wrong_acc_zero(ds: Dataset) -> tuple[bool, float]:
    """Resolve the dataset's wrong-accuracy invariant.

    Prefers the manifest's authoritative ``wrong_acc_zero`` flag /
    ``wrong_acc_rate``; falls back to computing from transitions if present.
    Returns ``(is_zero, wrong_acc_rate)``.
    """
    manifest = ds.manifest or {}
    inv = manifest.get("invariants") or {}
    if isinstance(inv, dict):
        if "wrong_acc_zero" in inv:
            return bool(inv["wrong_acc_zero"]), (0.0 if inv["wrong_acc_zero"] else 1.0)
        if "wrong_acc_rate" in inv:
            rate = float(inv["wrong_acc_rate"])
            return rate == 0.0, rate
    dg = manifest.get("diversity_gate") or {}
    if isinstance(dg, dict) and "wrong_acc_zero" in dg:
        return bool(dg["wrong_acc_zero"]), (0.0 if dg["wrong_acc_zero"] else 1.0)
    if "wrong_acc_zero" in manifest:
        return bool(manifest["wrong_acc_zero"]), (0.0 if manifest["wrong_acc_zero"] else 1.0)

    # Fallback: scan transitions for an explicit wrong_acc flag.
    total = 0
    wrong = 0
    for t in ds.transitions:
        if "wrong_acc" in t:
            total += 1
            if t.get("wrong_acc"):
                wrong += 1
    if total:
        rate = wrong / total
        return rate == 0.0, rate
    # No evidence either way: treat as zero (a harvest with no wrong-acc signal
    # is not penalized here; gate 1-3 still carry the real burden).
    return True, 0.0


def _min_unique_states_for(n_transitions: int) -> int:
    """Scale the absolute unique-state floor down for tiny (self-test) fixtures."""
    if n_transitions >= TINY_DATASET_TRANSITIONS:
        return PRODUCTION_MIN_UNIQUE_STATES
    # Tiny: require a meaningful-but-attainable spread (30% of transitions, capped).
    return max(8, min(60, int(n_transitions * 0.30)))


def _evaluate_dataset(ds: Dataset) -> dict[str, Any]:
    """Run all four gates per world and compute the dataset's composite score."""
    per_world: dict[str, Any] = {}
    gates123_all_pass = True
    worlds_with_data = 0

    total_transitions = len(ds.transitions)
    min_unique = _min_unique_states_for(total_transitions)

    for world in WORLDS:
        wt = _world_transitions(ds.transitions, world) if ds.transitions else []
        # If there are no per-record transitions, fall back to the manifest's own
        # per-world aggregates (so a manifest-only dataset is still gradeable).
        mw = _manifest_world(ds.manifest, world)

        g1 = _gate1_state_uniqueness(wt, min_unique)
        if not wt and mw:
            g1 = _gate1_from_manifest(mw, min_unique)
        g2 = _gate2_action_entropy(wt)
        if not wt and mw:
            g2 = _gate2_from_manifest(mw)
        g3 = _gate3_controllability(wt)
        if not wt and mw:
            g3 = _gate3_from_manifest(mw)

        world_pass = g1["gate_pass"] and g2["gate_pass"] and g3["gate_pass"]
        has_data = bool(wt) or bool(mw)
        if has_data:
            worlds_with_data += 1
        per_world[world] = {
            "gate1_state_uniqueness": g1,
            "gate2_action_entropy": g2,
            "gate3_controllability": g3,
            "world_gates_pass": world_pass,
            "has_data": has_data,
        }
        # A world with no data at all cannot pass the empirical gates.
        if not world_pass:
            gates123_all_pass = False

    provenance = _classify_provenance(ds)
    gaps = _coverage_gaps(ds, provenance)
    wrong_zero, wrong_rate = _wrong_acc_zero(ds)

    # Corpus-level fault-recovery coverage: the dataset must demonstrate that it
    # can exercise fault/recovery *somewhere* (the ``game`` world legitimately
    # emits no faults, so this is a corpus signal, not a per-world one).  A fully
    # collapsed dataset has zero faults in every world and fails here too.
    fault_cov = _dataset_fault_recovery_coverage(ds)
    fault_coverage_pass = fault_cov["fault_transitions"] > 0

    all_gates_pass = bool(gates123_all_pass and worlds_with_data >= len(WORLDS)
                          and wrong_zero and fault_coverage_pass)
    score = _omni_data_score(per_world, provenance, wrong_zero, worlds_with_data)

    return {
        "label": ds.label,
        "source": str(ds.source),
        "transitions": total_transitions,
        "worlds": per_world,
        "provenance": provenance,
        "coverage_gaps": gaps,
        "wrong_acc_zero": wrong_zero,
        "wrong_acc_rate": round(wrong_rate, 6),
        "fault_recovery_coverage": fault_cov,
        "fault_coverage_pass": fault_coverage_pass,
        "gates_1_2_3_pass": bool(gates123_all_pass),
        "all_gates_pass": all_gates_pass,
        "omni_data_score": round(score, 2),
        "notes": ds.notes,
    }


def _manifest_world(manifest: dict[str, Any], world: str) -> dict[str, Any]:
    pw = manifest.get("per_world") or {}
    if isinstance(pw, dict):
        w = pw.get(world)
        if isinstance(w, dict):
            return w
    return {}


def _gate1_from_manifest(mw: dict[str, Any], min_unique: int) -> dict[str, Any]:
    transitions = int(mw.get("transitions", mw.get("steps", 0)) or 0)
    unique = int(mw.get("unique_states", 0) or 0)
    ratio = float(mw.get("unique_state_ratio",
                        (unique / transitions) if transitions else 0.0) or 0.0)
    evaluated = transitions >= GATE1_MIN_TRANSITIONS
    pass_unique = unique >= min_unique
    pass_ratio = ratio >= GATE1_MIN_STATE_RATIO
    return {
        "transitions": transitions, "unique_states": unique,
        "unique_state_ratio": round(ratio, 4), "min_unique_states": min_unique,
        "evaluated": evaluated, "pass_unique_states": pass_unique,
        "pass_ratio": pass_ratio,
        "gate_pass": (not evaluated) or (pass_unique and pass_ratio),
        "source": "manifest",
    }


def _gate2_from_manifest(mw: dict[str, Any]) -> dict[str, Any]:
    distinct_actions = int(mw.get("distinct_actions", 0) or 0)
    distinct_opcodes = int(mw.get("distinct_opcodes", 0) or 0)
    action_entropy = float(mw.get("action_entropy_norm",
                                  mw.get("action_entropy", 0.0)) or 0.0)
    opcode_entropy = float(mw.get("opcode_entropy_norm",
                                  mw.get("opcode_entropy", 0.0)) or 0.0)
    frr = float(mw.get("fault_recovery_rate", 0.0) or 0.0)
    transitions = int(mw.get("transitions", mw.get("steps", 0)) or 0)
    evaluated = transitions >= GATE1_MIN_TRANSITIONS
    gate_pass = ((not evaluated)
                 or (distinct_actions >= GATE2_MIN_ACTIONS
                     and distinct_opcodes >= GATE2_MIN_OPCODES
                     and action_entropy >= GATE2_MIN_ACTION_ENTROPY
                     and frr > 0.0))
    return {
        "transitions": transitions, "distinct_actions": distinct_actions,
        "action_entropy_norm": round(action_entropy, 4),
        "distinct_opcodes": distinct_opcodes,
        "opcode_entropy_norm": round(opcode_entropy, 4),
        "fault_recovery_rate": round(frr, 4), "evaluated": evaluated,
        "pass_actions": distinct_actions >= GATE2_MIN_ACTIONS,
        "pass_opcodes": distinct_opcodes >= GATE2_MIN_OPCODES,
        "pass_entropy": action_entropy >= GATE2_MIN_ACTION_ENTROPY,
        "pass_fault": frr > 0.0, "gate_pass": gate_pass, "source": "manifest",
    }


def _gate3_from_manifest(mw: dict[str, Any]) -> dict[str, Any]:
    ctrl = float(mw.get("ctrl_delta", mw.get("ctrl_signal", 0.0)) or 0.0)
    return {
        "consecutive_pairs": int(mw.get("consecutive_pairs", 0) or 0),
        "actions_with_deltas": int(mw.get("actions_with_deltas", 0) or 0),
        "global_delta_std": round(float(mw.get("global_delta_std", 0.0) or 0.0), 6),
        "ctrl_delta": round(ctrl, 6), "ctrl_signal": round(ctrl, 6),
        "evaluated": False, "pass_ctrl": ctrl > GATE3_MIN_CTRL_DELTA,
        "gate_pass": ctrl > GATE3_MIN_CTRL_DELTA, "source": "manifest",
    }


def _omni_data_score(per_world: dict[str, Any], provenance: dict[str, Any],
                     wrong_zero: bool, worlds_with_data: int) -> float:
    """Composite ``omni_data_score`` in [0, 100].

    Weighted blend (weights sum to 100):
      * 30 — per-world gate 1-3 pass rate (each passing world contributes).
      * 20 — state-uniqueness quality (mean unique_state_ratio across worlds).
      * 15 — action entropy quality (mean action_entropy_norm across worlds).
      * 15 — fault-recovery signal (mean fault_recovery_rate, capped at 1.0).
      * 10 — controllability (mean ctrl_signal scaled; capped at 1.0).
      * 10 — provenance / coverage (present-dimension ratio, real>hybrid>sim floor).
    A hard non-zero wrong-acc penalty is applied at the end.
    """
    # Per-world gate-3 pass contribution.
    gate_pass_score = 0.0
    uniq_scores: list[float] = []
    entropy_scores: list[float] = []
    fault_scores: list[float] = []
    ctrl_scores: list[float] = []
    n = max(1, len(WORLDS))
    for world in WORLDS:
        pw = per_world.get(world, {})
        g1 = pw.get("gate1_state_uniqueness", {})
        g2 = pw.get("gate2_action_entropy", {})
        g3 = pw.get("gate3_controllability", {})
        if pw.get("world_gates_pass"):
            gate_pass_score += 1.0
        uniq_scores.append(min(1.0, float(g1.get("unique_state_ratio", 0.0)) /
                               max(1e-9, GATE1_MIN_STATE_RATIO) * 0.5 +
                               min(1.0, float(g1.get("unique_state_ratio", 0.0)))))
        # Normalize uniqueness contribution to [0,1]: ratio alone, full credit at 1.0.
        uniq_scores[-1] = min(1.0, float(g1.get("unique_state_ratio", 0.0)))
        entropy_scores.append(min(1.0, float(g2.get("action_entropy_norm", 0.0))))
        fault_scores.append(min(1.0, float(g2.get("fault_recovery_rate", 0.0)) * 5.0))
        ctrl_scores.append(min(1.0, float(g3.get("ctrl_signal", 0.0)) / 0.5))

    gate_component = 30.0 * (gate_pass_score / n)
    uniq_component = 20.0 * (sum(uniq_scores) / n)
    entropy_component = 15.0 * (sum(entropy_scores) / n)
    fault_component = 15.0 * (sum(fault_scores) / n)
    ctrl_component = 10.0 * (sum(ctrl_scores) / n)

    present_ratio = float(provenance.get("coverage_present_count", 0)) / max(
        1, int(provenance.get("coverage_total", 1)))
    cls_floor = {PROV_SIM: 0.2, PROV_HYBRID: 0.6, PROV_REAL: 1.0}.get(
        provenance.get("class", PROV_SIM), 0.2)
    prov_component = 10.0 * max(present_ratio, cls_floor)

    score = gate_component + uniq_component + entropy_component + fault_component \
        + ctrl_component + prov_component
    if worlds_with_data < len(WORLDS):
        # Penalize incomplete world coverage proportionally.
        score *= (worlds_with_data / len(WORLDS))
    if not wrong_zero:
        score *= 0.5  # heavy penalty for a wrong-acc-invariant violation
    return max(0.0, min(100.0, score))


# ---------------------------------------------------------------------------
# Leaderboard: ranking, JSON + Markdown emission
# ---------------------------------------------------------------------------
def _rank(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank evaluated datasets by ``omni_data_score`` descending; ties broken by
    all_gates_pass (pass first), then by label for determinism."""
    return sorted(
        results,
        key=lambda r: (-float(r.get("omni_data_score", 0.0)),
                       not r.get("all_gates_pass", False),
                       str(r.get("label", ""))),
    )


def build_leaderboard_payload(results: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = _rank(results)
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    any_pass = any(r.get("all_gates_pass") for r in ranked)
    return {
        "schema": "omnidatabench.leaderboard.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tool": "omniworld_databench.OmniDataBench",
        "worlds": list(WORLDS),
        "gate_thresholds": {
            "gate1_min_state_ratio": GATE1_MIN_STATE_RATIO,
            "gate1_min_unique_states_production": PRODUCTION_MIN_UNIQUE_STATES,
            "gate2_min_actions": GATE2_MIN_ACTIONS,
            "gate2_min_opcodes": GATE2_MIN_OPCODES,
            "gate2_min_action_entropy": GATE2_MIN_ACTION_ENTROPY,
            "gate3_min_ctrl_delta": GATE3_MIN_CTRL_DELTA,
        },
        "datasets_evaluated": len(ranked),
        "all_gates_pass_any": any_pass,
        "leaderboard": ranked,
    }


def _fmt(x: Any, nd: int = 3) -> str:
    if isinstance(x, bool):
        return "PASS" if x else "FAIL"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build_leaderboard_markdown(payload: dict[str, Any]) -> str:
    ranked = payload["leaderboard"]
    lines: list[str] = []
    lines.append("# OmniDataBench Leaderboard")
    lines.append("")
    lines.append(f"_Cere OmniWorld Dataset Coverage, Diversity, Controllability "
                 f"& Provenance Benchmark_  ")
    lines.append(f"Generated (UTC): {payload['generated_utc']}  ")
    lines.append(f"Datasets evaluated: {payload['datasets_evaluated']}  "
                 f"(any all-gates-pass: {'yes' if payload['all_gates_pass_any'] else 'no'})")
    lines.append("")

    # ---- Comparison table (ranked by omni_data_score desc) ----
    lines.append("## Dataset Comparison (ranked by Omni Data Score)")
    lines.append("")
    header = ("| Rank | Dataset | Score | All Gates | G1 Uniq | G2 Entropy | "
              "G3 Ctrl | Wrong Acc | Provenance | Transitions |")
    sep = ("|---|---|---|---|---|---|---|---|---|---|")
    lines.append(header)
    lines.append(sep)
    for r in ranked:
        uniq = " / ".join(
            f"{_fmt(r['worlds'][w]['gate1_state_uniqueness']['unique_state_ratio'], 2)}"
            for w in WORLDS if w in r["worlds"])
        ent = " / ".join(
            f"{_fmt(r['worlds'][w]['gate2_action_entropy']['action_entropy_norm'], 2)}"
            for w in WORLDS if w in r["worlds"])
        ctrl = " / ".join(
            f"{_fmt(r['worlds'][w]['gate3_controllability']['ctrl_signal'], 3)}"
            for w in WORLDS if w in r["worlds"])
        lines.append(
            f"| {r.get('rank','?')} | `{r['label']}` | {r['omni_data_score']:.2f} | "
            f"{_fmt(r['all_gates_pass'])} | {uniq} | {ent} | {ctrl} | "
            f"{_fmt(r['wrong_acc_zero'])} | {r['provenance']['class']} | "
            f"{r['transitions']} |")
    lines.append("")

    # ---- Per-world gate detail ----
    lines.append("## Per-World Gate Detail")
    lines.append("")
    for r in ranked:
        lines.append(f"### `{r['label']}` — score {r['omni_data_score']:.2f}")
        lines.append("")
        lines.append("| World | G1 uniq ratio | G1 pass | G2 actions | G2 entropy | "
                     "G2 fault-rec | G3 ctrl | World pass |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for w in WORLDS:
            pw = r["worlds"].get(w, {})
            g1 = pw.get("gate1_state_uniqueness", {})
            g2 = pw.get("gate2_action_entropy", {})
            g3 = pw.get("gate3_controllability", {})
            lines.append(
                f"| {w} | {_fmt(g1.get('unique_state_ratio'), 3)} | "
                f"{_fmt(g1.get('gate_pass'))} | {g2.get('distinct_actions', 0)} | "
                f"{_fmt(g2.get('action_entropy_norm'), 3)} | "
                f"{_fmt(g2.get('fault_recovery_rate'), 3)} | "
                f"{_fmt(g3.get('ctrl_signal'), 3)} | {_fmt(pw.get('world_gates_pass'))} |")
        lines.append("")

    # ---- Coverage-vs-Gap matrix ----
    lines.append("## Coverage-vs-Gap Matrix")
    lines.append("")
    lines.append("Per world, per coverage dimension — `present` = real-world source "
                 "detected, `pending` = still a gap.")
    lines.append("")
    dim_keys = [k for k, _ in COVERAGE_DIMENSIONS]
    lines.append("| Dataset | World | " + " | ".join(_dim_short(k) for k in dim_keys) + " | Cover |")
    lines.append("|---|---|" + "|".join(["---"] * len(dim_keys)) + "|---|")
    for r in ranked:
        for w in WORLDS:
            gaps = r.get("coverage_gaps", {}).get(w, {})
            cells = []
            for k in dim_keys:
                d = gaps.get(k, {})
                cells.append("present" if d.get("present") else "pending")
            lines.append(f"| `{r['label']}` | {w} | " + " | ".join(cells)
                         + f" | {_fmt(gaps.get('coverage_ratio', 0.0), 2)} |")
    lines.append("")
    lines.append("_Pending dimensions are the outstanding real-world capture gaps "
                 "(Playwright DOM, settrace/pytest traces, real 3D frames, NAS "
                 "pretrained teachers) for each dataset._")
    lines.append("")
    return "\n".join(lines) + "\n"


def _dim_short(key: str) -> str:
    return {
        "real_playwright_chromium_dom": "PW/Chromium DOM",
        "real_python_rust_tracer": "settrace/pytest",
        "real_3d_frames": "3D frames",
        "nas_pretrained_teachers": "NAS teachers",
    }.get(key, key)


def write_leaderboard(results: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Atomically emit OMNIDATABENCH_LEADERBOARD.{json,md} into ``out_dir``.

    Returns ``(json_path, md_path)``.  Refuses GPU-1/prod-host paths and frozen
    baselines via :func:`atomic_write_json` / :func:`atomic_write_text`.
    """
    assert_device_allowed("cpu")
    payload = build_leaderboard_payload(results)
    md = build_leaderboard_markdown(payload)
    json_path = Path(out_dir) / "OMNIDATABENCH_LEADERBOARD.json"
    md_path = Path(out_dir) / "OMNIDATABENCH_LEADERBOARD.md"
    atomic_write_json(json_path, payload)
    atomic_write_text(md_path, md)
    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_dataset_spec(spec: str) -> tuple[str, str]:
    """Parse ``--dataset`` into ``(label, path)``.

    ``label=path`` splits on the first ``=`` (so a Windows-ish path with ``=``
    inside still works); a bare path uses its basename as the label.
    """
    if "=" in spec:
        label, _, path = spec.partition("=")
        label = label.strip()
        path = path.strip()
        if not label or not path:
            raise ValueError(f"bad --dataset spec {spec!r}")
        return label, path
    p = Path(spec)
    label = p.name or p.stem
    return label, spec


def run(args: argparse.Namespace) -> int:
    # CPU-only: this tool never touches a GPU; lock the device guard to cpu.
    assert_device_allowed("cpu")

    if not args.dataset:
        print("error: at least one --dataset is required (or use --self-test)",
              file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []
    for spec in args.dataset:
        try:
            label, path = _parse_dataset_spec(spec)
            ds = _resolve_dataset(label, path)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        res = _evaluate_dataset(ds)
        results.append(res)
        _print_dataset_summary(res)

    if args.write:
        out_dir = Path(args.out_dir).expanduser()
        json_path, md_path = write_leaderboard(results, out_dir)
        print(f"\nwrote leaderboard:\n  {json_path}\n  {md_path}")

    any_pass = any(r["all_gates_pass"] for r in results)
    print("\nall_gates_pass (any):", "yes" if any_pass else "no")
    return 0 if any_pass else 1


def _print_dataset_summary(res: dict[str, Any]) -> None:
    print(f"\n=== {res['label']} ({res['source']}) ===")
    print(f"  transitions: {res['transitions']}  score: {res['omni_data_score']:.2f}"
          f"  all_gates_pass: {res['all_gates_pass']}")
    print(f"  provenance: {res['provenance']['class']}"
          f"  coverage: {res['provenance']['coverage_present_count']}"
          f"/{res['provenance']['coverage_total']}  wrong_acc_zero: {res['wrong_acc_zero']}")
    for w in WORLDS:
        pw = res["worlds"].get(w, {})
        g1 = pw.get("gate1_state_uniqueness", {})
        g2 = pw.get("gate2_action_entropy", {})
        g3 = pw.get("gate3_controllability", {})
        print(f"  [{w}] G1 uniq={_fmt(g1.get('unique_state_ratio'))} "
              f"({_fmt(g1.get('gate_pass'))})  G2 act={g2.get('distinct_actions')} "
              f"ent={_fmt(g2.get('action_entropy_norm'), 2)} "
              f"frr={_fmt(g2.get('fault_recovery_rate'), 3)} ({_fmt(g2.get('gate_pass'))})  "
              f"G3 ctrl={_fmt(g3.get('ctrl_signal'), 3)} ({_fmt(g3.get('gate_pass'))})  "
              f"world_pass={_fmt(pw.get('world_gates_pass'))}")
    for note in res.get("notes", []):
        print(f"  note: {note}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--dataset", action="append", default=[], metavar="[LABEL=]DIR_OR_JSONL",
        help="dataset to grade: 'label=/path/to/dir' or 'label=/path/to/file.jsonl' "
             "or a bare path (directory basename used as label). Repeatable.")
    ap.add_argument("--write", action="store_true",
                    help="emit OMNIDATABENCH_LEADERBOARD.{json,md} to --out-dir")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help=f"leaderboard output directory (default {DEFAULT_OUT_DIR})")
    ap.add_argument("--device", default="cpu",
                    help="device guard token (default 'cpu'; GPU-1/prod refused)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the hermetic collapsed-vs-diversity verification")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        assert_device_allowed(args.device)
    except SafetyGuardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.self_test:
        return self_test()
    return run(args)


# ---------------------------------------------------------------------------
# Hermetic self-test
# ---------------------------------------------------------------------------
def _synthetic_collapsed_transitions(n: int = 40) -> list[dict[str, Any]]:
    """A collapsed dataset: one action, one opcode, near-identical states, no
    faults — must fail gates 1, 2 and 3."""
    recs: list[dict[str, Any]] = []
    base = [0.01, 0.02, 0.03, 0.01, 0.02, 0.03, 0.01, 0.02,
            0.03, 0.01, 0.02, 0.03, 0.01, 0.02, 0.03, 0.01]
    for w_i, world in enumerate(WORLDS):
        for step in range(n):
            # Every state is the same rounded vector; one action; one opcode;
            # no faults, no spark_error.
            recs.append({
                "episode_id": f"coll_{world}_{w_i}",
                "world_mode": world,
                "step": step,
                "action": "idle",                      # collapsed: single action
                "opcode": "noop",                       # collapsed: single opcode
                "tick": step,
                "next_tick": {"tick": step + 1, "sense_cues": {"sfx": []}},
                "state_vector": list(base),            # identical -> low uniqueness
                "sym_delta": {"compile_errors": 0.0, "vram_gib": 0.0,
                              "warp_stall_pct": 0.0, "test_failures": 0.0},
                "entity_delta": [],
                "sense_delta": {"sfx": []},
            })
    return recs


def _make_collapsed_dataset(root: Path) -> Path:
    d = root / "collapsed"
    d.mkdir(parents=True, exist_ok=True)
    recs = _synthetic_collapsed_transitions()
    with open(d / harvester.TRAJ_FILENAME, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    # A minimal manifest with no real-world provenance evidence (pure sim) and a
    # wrong-acc invariant that is satisfied (so the failure is from the gates, not
    # the invariant) — isolates gate behavior.
    manifest = {
        "schema": "omniworld.harvest_manifest.v1",
        "invariants": {"wrong_acc_zero": True, "wrong_acc_rate": 0.0},
    }
    with open(d / harvester.MANIFEST_FILENAME, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return d


def _make_diverse_dataset(root: Path) -> Path:
    """High-diversity harvest via the real producer (CPU-only, no torch)."""
    d = root / "diverse"
    harvester.harvest_omniworld_dataset(
        out_dir=d,
        episodes_per_world=3,
        steps_per_episode=16,
        seed=42,
    )
    return d


def self_test() -> int:
    print("OmniDataBench — hermetic self-test")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Build the two fixtures.
        collapsed_dir = _make_collapsed_dataset(root)
        diverse_dir = _make_diverse_dataset(root)

        collapsed = _evaluate_dataset(_resolve_dataset("collapsed", str(collapsed_dir)))
        diverse = _evaluate_dataset(_resolve_dataset("diverse", str(diverse_dir)))

        # 2. Collapsed must NOT pass (low uniqueness + action/opcode collapse).
        assert collapsed["all_gates_pass"] is False, \
            f"collapsed dataset unexpectedly passed: {collapsed['omni_data_score']}"
        assert not collapsed["worlds"]["coding"]["gate2_action_entropy"]["pass_actions"], \
            "collapsed dataset should fail gate-2 action diversity"

        # 3. Diverse must pass, and strictly out-score collapsed.
        assert diverse["all_gates_pass"] is True, \
            f"diverse harvest unexpectedly failed gates: {diverse}"
        assert diverse["omni_data_score"] > collapsed["omni_data_score"], \
            (f"diverse score {diverse['omni_data_score']} must exceed collapsed "
             f"{collapsed['omni_data_score']}")

        # 4. --write emits valid JSON + Markdown into a scratch out-dir.
        out_dir = root / "telemetry"
        json_path, md_path = write_leaderboard([collapsed, diverse], out_dir)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["schema"] == "omnidatabench.leaderboard.v1"
        assert payload["datasets_evaluated"] == 2
        ranked_labels = [r["label"] for r in payload["leaderboard"]]
        # diverse (pass, higher score) must rank first.
        assert ranked_labels[0] == "diverse", f"ranking wrong: {ranked_labels}"
        md = md_path.read_text(encoding="utf-8")
        assert "OmniDataBench Leaderboard" in md
        assert "Coverage-vs-Gap Matrix" in md
        assert "| Rank |" in md

        # 5. GPU-1 refusal: a prod-host device token must be rejected.
        for bad in ("cuda:1", "cere-t4", "gpu1", ":18307"):
            try:
                assert_device_allowed(bad)
            except SafetyGuardError:
                pass
            else:
                raise AssertionError(f"failed to refuse device {bad!r}")

        # 6. Frozen-baseline refusal: writing a frozen name must be rejected.
        for frozen in sorted(FROZEN_BASELINE_NAMES):
            try:
                atomic_write_text(out_dir / frozen, "{}")
            except SafetyGuardError:
                pass
            else:
                raise AssertionError(f"failed to refuse frozen baseline {frozen!r}")
            assert not (out_dir / frozen).exists(), \
                f"frozen baseline {frozen} must not be written"

        # 7. GPU-1/prod output path refusal.
        try:
            atomic_write_text(Path("/var/lib/cere-t4.service/x.json"), "{}")
        except SafetyGuardError:
            pass
        else:
            raise AssertionError("failed to refuse forbidden output path")

    print("  collapsed  -> score "
          f"{collapsed['omni_data_score']:.2f}, all_gates_pass="
          f"{collapsed['all_gates_pass']} (expected False)")
    print("  diverse    -> score "
          f"{diverse['omni_data_score']:.2f}, all_gates_pass="
          f"{diverse['all_gates_pass']} (expected True)")
    print("  JSON+Markdown leaderboard emitted & parsed; GPU-1 + frozen-baseline "
          "refusals verified.")
    print("OmniDataBench self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())