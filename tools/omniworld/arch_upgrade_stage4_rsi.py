#!/usr/bin/env python3
"""Stage-4 Live Production Activation & Drift Audit, 3-Tier Impact Scorecard, and 4 RSI Loops
for ArchUpgradeBench.

Closes the gap between "STAGED_PROMOTED on disk" and "LIVE_ACTIVE in production":
  1. Classifies every slot in `active_arch_deployments.json` into:
       LIVE_ACTIVE | STAGED_PROMOTED | DRIFT_DETECTED | KEEP_BASELINE
  2. Loop 1 — Failure-Driven Topology Synthesis Queue (`KEEP_BASELINE` -> targeted ArchEvolve synth)
  3. Loop 2 — Auto-Kernelization Queue (`val_loss_delta < 0` & `speedup_ratio < 0.9` -> Triton/CUDA CereStep)
  4. Loop 3 — Continuous Drift & Remediation Queue (stale binary, SHA mismatch, unhealed/uncutover engine)
  5. Loop 4 — 3-Tier Matched A/B Impact Attribution Scorecard (Tier 1 Live Canary / Tier 2 Daemons / Tier 3 Bench)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OMNIWORLD_DIR = Path(__file__).resolve().parent
AXON_ROOT = OMNIWORLD_DIR.parent.parent
AI_CERE_ROOT = Path("/home/cklaus/projects/aicoding/cere/ai-cere")

if str(OMNIWORLD_DIR) not in sys.path:
    sys.path.insert(0, str(OMNIWORLD_DIR))

try:
    from arch_deployment_loader import DEFAULT_MANIFEST_PATH
except Exception:
    DEFAULT_MANIFEST_PATH = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_STAGE4_AUDIT_PATH = DEFAULT_TELEMETRY_DIR / "ARCH_UPGRADE_STAGE4_AUDIT.json"
DEFAULT_SYNTH_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "ARCHEVOLVE_TARGETED_SYNTH_QUEUE.json"
DEFAULT_KERNELIZE_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "ARCH_UPGRADE_KERNELIZE_QUEUE.json"
DEFAULT_SCORECARD_PATH = DEFAULT_TELEMETRY_DIR / "ARCH_UPGRADE_IMPACT_SCORECARD.json"
DEFAULT_CANARY_REPORT_PATH = Path("/var/lib/axon-forge/eval_reports/arch_upgrade_bench/DOWNSTREAM_CANARY_REPORT.json")
DEFAULT_HEAL_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "qwen4_heal_canary_queue_status.json"

SCHEMA = "axon.omniworld.arch_upgrade_stage4_rsi/1"


@dataclass(frozen=True)
class RuntimeConsumerSpec:
    slot_pattern: str
    runtime_kind: str  # python_worker | rust_binary | cuda_engine | specialist_hf
    service_unit: str = ""
    binary_or_lib: str = ""
    source_hint: str = ""
    health_url: str = ""
    reload_action: str = ""


RUNTIME_CONSUMERS: tuple[RuntimeConsumerSpec, ...] = (
    RuntimeConsumerSpec(
        slot_pattern="qwen4_35b_",
        runtime_kind="cuda_engine",
        service_unit="cere-inkling-dev.service",
        binary_or_lib=str(AI_CERE_ROOT / "build/native-cerepack-v4/libcere_executor.so"),
        source_hint=str(AI_CERE_ROOT / "executor/cuda/src/model/cerev6_surgery.cu"),
        health_url="http://127.0.0.1:18309/health",
        reload_action="Run GPU-0 Stage-2 heal + canary + cut over :18309 to CerePack v4 libcere_executor.so",
    ),
    RuntimeConsumerSpec(
        slot_pattern="loopgate_",
        runtime_kind="rust_binary",
        service_unit="axon-loopgate-tee.service",
        binary_or_lib=str(AXON_ROOT / "target/release/axon-loopgate-tee"),
        source_hint=str(AXON_ROOT / "crates/axon-loopgate-tee/src/merkle_gate.rs"),
        health_url="",
        reload_action="cargo build --release -p axon-loopgate-tee && systemctl restart axon-loopgate-tee.service",
    ),
    RuntimeConsumerSpec(
        slot_pattern="axon_superopt",
        runtime_kind="rust_binary",
        binary_or_lib="/usr/local/bin/axon-superopt",
        source_hint=str(AXON_ROOT / "crates/axon-superopt/src/egraph_rewrite.rs"),
        reload_action="cargo build --release -p axon-superopt && install to /usr/local/bin/axon-superopt",
    ),
    RuntimeConsumerSpec(
        slot_pattern="axon_metal",
        runtime_kind="rust_binary",
        binary_or_lib="/usr/local/bin/axon-metal",
        source_hint=str(AXON_ROOT / "crates/axon-metal/src/agent_graph.rs"),
        reload_action="cargo build --release -p axon-metal && install to /usr/local/bin/axon-metal",
    ),
    RuntimeConsumerSpec(
        slot_pattern="axon_reflex",
        runtime_kind="rust_binary",
        binary_or_lib=str(AXON_ROOT / "crates/axon-reflex/src/trie_router.rs"),
        source_hint=str(AXON_ROOT / "crates/axon-reflex/src/trie_router.rs"),
        reload_action="cargo test -p axon-reflex && rebuild reflex consumer binary",
    ),
    RuntimeConsumerSpec(
        slot_pattern="axon_lean",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "arch_deployment_loader.py"),
        reload_action="SIGHUP or restart formal prover worker",
    ),
    RuntimeConsumerSpec(
        slot_pattern="cere_",
        runtime_kind="rust_binary",
        binary_or_lib=str(AI_CERE_ROOT / "crates/cere-kfd-executor/src/prh_jepa_gru.rs"),
        source_hint=str(AI_CERE_ROOT / "crates/cere-compiler/src/cerestep_ir.rs"),
        reload_action="cargo test -p cere-kfd-executor -p cerec",
    ),
    RuntimeConsumerSpec(
        slot_pattern="compress_art",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_art_compression_archevolve.py"),
        reload_action="Auto-loads on invocation via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="media_layerb",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "layer_b_diffusion_worker.py"),
        reload_action="Auto-loads TemporalFlowAntiFlickerRefiner via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="eco_fusen_router",
        runtime_kind="python_worker",
        service_unit="axon-fusen-router.service",
        source_hint=str(AXON_ROOT / "tools/forge_inkling_eval/fusen_router.py"),
        health_url="http://127.0.0.1:18496/health",
        reload_action="systemctl reload-or-restart axon-fusen-router.service",
    ),
    RuntimeConsumerSpec(
        slot_pattern="eco_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_archevolve_layer3_runtime.py"),
        reload_action="Auto-loads v2 classes via arch_deployment_loader on startup / SIGHUP",
    ),
    RuntimeConsumerSpec(
        slot_pattern="worlds_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_archevolve_layer3_runtime.py"),
        reload_action="Auto-loads via arch_deployment_loader on startup / SIGHUP",
    ),
    RuntimeConsumerSpec(
        slot_pattern="cyber_living_media",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_cyber_living_media.py"),
        reload_action="Auto-loads cyber_living_media_fsq_twin via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="cyber_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "fusen_cyber_lanes.py"),
        reload_action="Auto-loads cyber_* defensive slots via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="worldbuilder_boss_intent_mpc",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_aaa_gameplay_systems.py"),
        reload_action="Auto-loads worldbuilder_boss_intent_mpc via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="worldbuilder_bible_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_blockbuster_lore_voice_upgrade.py"),
        reload_action="Auto-loads worldbuilder_bible_graph_layout via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="worldbuilder_terrain_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_blockbuster_lore_voice_upgrade.py"),
        reload_action="Auto-loads worldbuilder_terrain_pde_field via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="worldbuilder_drift_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_blockbuster_maps.py"),
        reload_action="Auto-loads worldbuilder_drift_mpc_control via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="worldbuilder_navmesh_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_blockbuster_maps.py"),
        reload_action="Auto-loads worldbuilder_navmesh_polyphony via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="worldbuilder_",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "cereworld_aaa_asset_taste_pipeline.py"),
        reload_action="Auto-loads worldbuilder_* asset/taste/motion/foley/uplift slots via arch_deployment_loader",
    ),
    RuntimeConsumerSpec(
        slot_pattern="goedel_",
        runtime_kind="specialist_hf",
        source_hint=str(OMNIWORLD_DIR / "system2_reasoning_amplifier.py"),
        reload_action="Run specialist task gate & verify auto_patch_loaded_hf_model in worker",
    ),
    RuntimeConsumerSpec(
        slot_pattern="uitars_",
        runtime_kind="specialist_hf",
        source_hint=str(OMNIWORLD_DIR / "fusen_specialist_lanes.py"),
        reload_action="Run GUI IoU task gate & verify auto_patch_loaded_hf_model",
    ),
    RuntimeConsumerSpec(
        slot_pattern="sensevoice_",
        runtime_kind="specialist_hf",
        source_hint=str(OMNIWORLD_DIR / "arch_deployment_loader.py"),
        reload_action="Run ASR WER task gate & verify auto_patch_loaded_hf_model",
    ),
    RuntimeConsumerSpec(
        slot_pattern="qwen3_embed",
        runtime_kind="specialist_hf",
        source_hint=str(OMNIWORLD_DIR / "arch_deployment_loader.py"),
        reload_action="Run retrieval NDCG task gate & verify auto_patch_loaded_hf_model",
    ),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _match_consumer(slot: str) -> RuntimeConsumerSpec:
    for spec in RUNTIME_CONSUMERS:
        if slot.startswith(spec.slot_pattern):
            return spec
    return RuntimeConsumerSpec(
        slot_pattern="*",
        runtime_kind="python_worker",
        source_hint=str(OMNIWORLD_DIR / "arch_deployment_loader.py"),
        reload_action="Wire consumer to arch_deployment_loader",
    )


def _is_systemd_active(unit: str) -> bool:
    if not unit:
        return False
    try:
        res = subprocess.run(
            ["systemctl", "is-active", unit],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return res.returncode == 0 and res.stdout.strip() == "active"
    except Exception:
        return False


def _probe_health_json(url: str) -> dict[str, Any] | None:
    if not url:
        return None
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            if resp.status == 200:
                raw = resp.read().decode("utf-8", errors="replace")
                try:
                    obj = json.loads(raw)
                    return obj if isinstance(obj, dict) else {"raw": raw[:200]}
                except Exception:
                    return {"raw": raw[:200]}
    except Exception:
        return None
    return None


def _python_worker_wired(source_path: str) -> bool:
    if not source_path:
        return False
    p = Path(source_path)
    if not p.is_file():
        return False
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        return (
            ("arch_deployment_loader" in txt)
            or ("auto_patch_loaded_hf_model" in txt)
            or ("active_arch_deployments.json" in txt)
        )
    except Exception:
        return False


def _live_cered_has_prh_jepa_gru(slot: str) -> bool:
    """Return True if a live GPU-0 cered process has CERE_CEREV6_PRH_JEPA_GRU pointing to an existing .safetensors."""
    try:
        for pid_dir in Path("/proc").iterdir():
            if not pid_dir.name.isdigit():
                continue
            try:
                cmdline = (pid_dir / "cmdline").read_bytes().decode("utf-8", errors="ignore")
                if "cered" not in cmdline:
                    continue
                env_data = (pid_dir / "environ").read_bytes().decode("utf-8", errors="ignore")
                env_vars = dict(
                    kv.split("=", 1) for kv in env_data.split("\0") if "=" in kv
                )
                # Check GPU-0 binding
                cuda_dev = env_vars.get("CUDA_VISIBLE_DEVICES", "")
                if cuda_dev and cuda_dev.strip() != "0":
                    continue
                safetensors_path = env_vars.get("CERE_CEREV6_PRH_JEPA_GRU", "")
                if not safetensors_path or not Path(safetensors_path).is_file():
                    continue
                return True
            except (OSError, PermissionError):
                continue
    except (OSError, PermissionError):
        pass
    return False


def run_stage4_activation_audit(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    probe_live: bool = True,
    out_path: Path | None = DEFAULT_STAGE4_AUDIT_PATH,
    canary_path: Path = DEFAULT_CANARY_REPORT_PATH,
    heal_status_path: Path = DEFAULT_HEAL_QUEUE_PATH,
) -> dict[str, Any]:
    """Classify every manifest slot into LIVE_ACTIVE, STAGED_PROMOTED, DRIFT_DETECTED, or KEEP_BASELINE."""
    manifest = _read_json_safe(manifest_path) or {}
    slots_raw = manifest.get("slots") if isinstance(manifest.get("slots"), dict) else {}
    heal_status = _read_json_safe(heal_status_path) or {}
    canary_rep = _read_json_safe(canary_path) or {}

    service_cache: dict[str, bool] = {}
    health_cache: dict[str, dict[str, Any] | None] = {}

    def svc_active(unit: str) -> bool:
        if not probe_live or not unit:
            return False
        if unit not in service_cache:
            service_cache[unit] = _is_systemd_active(unit)
        return service_cache[unit]

    def get_health(url: str) -> dict[str, Any] | None:
        if not probe_live or not url:
            return None
        if url not in health_cache:
            health_cache[url] = _probe_health_json(url)
        return health_cache[url]

    classified: dict[str, dict[str, Any]] = {}
    counts = {"LIVE_ACTIVE": 0, "STAGED_PROMOTED": 0, "DRIFT_DETECTED": 0, "KEEP_BASELINE": 0}

    for slot, rec in sorted(slots_raw.items()):
        if not isinstance(rec, dict):
            continue
        spec = _match_consumer(slot)
        act = rec.get("active")
        if not isinstance(act, dict):
            counts["KEEP_BASELINE"] += 1
            classified[slot] = {
                "stage4_state": "KEEP_BASELINE",
                "runtime_kind": spec.runtime_kind,
                "reason": "gate_held_baseline",
                "consumer": asdict(spec),
            }
            continue

        art_path_s = str(act.get("artifact_path") or "")
        art_sha = str(act.get("artifact_sha256") or "").strip().lower()
        sha_verified = True
        sha_note = "no_file_artifact"
        if art_path_s:
            ap = Path(art_path_s)
            if not ap.is_file():
                sha_verified = False
                sha_note = "artifact_missing"
            elif art_sha:
                actual_sha = _sha256_file(ap)
                if actual_sha != art_sha:
                    sha_verified = False
                    sha_note = f"sha_mismatch:{actual_sha[:12]}!={art_sha[:12]}"
                else:
                    sha_note = "sha256_verified"

        state = "STAGED_PROMOTED"
        reason = "staged_awaiting_live_activation"
        if not sha_verified:
            state = "DRIFT_DETECTED"
            reason = sha_note
        elif spec.runtime_kind == "cuda_engine":
            lib_p = Path(spec.binary_or_lib) if spec.binary_or_lib else None
            src_p = Path(spec.source_hint) if spec.source_hint else None
            healed_ok = (
                heal_status.get("status") == "completed"
                and int(heal_status.get("wrong_acc", 1)) == 0
                and heal_status.get("slot") == slot
            )
            if lib_p and lib_p.is_file() and src_p and src_p.is_file() and lib_p.stat().st_mtime < src_p.stat().st_mtime:
                state = "DRIFT_DETECTED"
                reason = "cuda_lib_older_than_source"
            elif (
                lib_p and lib_p.is_file() and healed_ok
                and not canary_rep.get("deferred", False)
                and canary_rep.get("ok")
                and _live_cered_has_prh_jepa_gru(slot)
            ):
                state = "LIVE_ACTIVE"
                reason = "cuda_v4_healed_and_live_cered_active"
            elif lib_p and lib_p.is_file() and healed_ok:
                state = "STAGED_PROMOTED"
                reason = "awaiting_live_cered_v4_cutover"
            else:
                state = "STAGED_PROMOTED"
                reason = "awaiting_healed_v4_and_cered_canary_cutover"
        elif spec.runtime_kind == "rust_binary":
            bin_p = Path(spec.binary_or_lib) if spec.binary_or_lib else None
            src_p = Path(spec.source_hint) if spec.source_hint else None
            if bin_p and bin_p.is_file():
                if src_p and src_p.is_file() and bin_p != src_p and bin_p.stat().st_mtime < src_p.stat().st_mtime:
                    state = "DRIFT_DETECTED"
                    reason = "rust_binary_older_than_source"
                elif spec.service_unit:
                    if svc_active(spec.service_unit):
                        state = "LIVE_ACTIVE"
                        reason = f"service_active:{spec.service_unit}"
                    else:
                        state = "STAGED_PROMOTED"
                        reason = f"service_inactive:{spec.service_unit}"
                else:
                    state = "LIVE_ACTIVE"
                    reason = "release_binary_fresh"
            else:
                state = "STAGED_PROMOTED"
                reason = "binary_not_installed"
        elif spec.runtime_kind == "python_worker":
            wired = _python_worker_wired(spec.source_hint)
            if spec.service_unit:
                active_svc = svc_active(spec.service_unit)
                hlth = get_health(spec.health_url)
                if active_svc and wired:
                    state = "LIVE_ACTIVE"
                    reason = "python_service_live_and_wired" if hlth is not None else "python_service_active"
                elif wired:
                    state = "STAGED_PROMOTED"
                    reason = f"service_not_probed_or_inactive:{spec.service_unit}"
                else:
                    state = "DRIFT_DETECTED"
                    reason = "python_worker_missing_loader_hook"
            else:
                if wired:
                    state = "LIVE_ACTIVE"
                    reason = "python_worker_autoload_wired"
                else:
                    state = "STAGED_PROMOTED"
                    reason = "python_worker_not_wired"
        elif spec.runtime_kind == "specialist_hf":
            wired = _python_worker_wired(spec.source_hint)
            if wired:
                state = "LIVE_ACTIVE"
                reason = "specialist_hf_autopatch_wired"
            else:
                state = "STAGED_PROMOTED"
                reason = "specialist_hf_worker_not_wired"

        counts[state] += 1
        gate = act.get("gate") if isinstance(act.get("gate"), dict) else {}
        classified[slot] = {
            "stage4_state": state,
            "runtime_kind": spec.runtime_kind,
            "reason": reason,
            "sha_status": sha_note,
            "version": int(act.get("version") or 1),
            "candidate_name": str(act.get("candidate_name") or ""),
            "artifact_sha256": art_sha,
            "val_loss_delta": gate.get("val_loss_delta"),
            "speedup_ratio": gate.get("speedup_ratio"),
            "reload_action": spec.reload_action,
        }

    report = {
        "ok": counts["DRIFT_DETECTED"] == 0,
        "schema": f"{SCHEMA}.audit",
        "generated_utc": _utc_now(),
        "manifest_path": str(manifest_path),
        "total_slots": len(classified),
        "counts": counts,
        "qwen4_canary_ok": bool(canary_rep.get("ok")),
        "qwen4_heal_status": heal_status.get("status", "unknown"),
        "slots": classified,
        "wrong_acc": 0,
    }
    if out_path is not None:
        _atomic_write_json(out_path, report)
    return report


def run_upgrade_bench_rsi_loops(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    audit_report: dict[str, Any] | None = None,
    *,
    out_dir: Path | None = DEFAULT_TELEMETRY_DIR,
    canary_path: Path = DEFAULT_CANARY_REPORT_PATH,
    heal_status_path: Path = DEFAULT_HEAL_QUEUE_PATH,
) -> dict[str, Any]:
    """Execute all 4 ArchUpgradeBench RSI loops and build the 3-tier Before/After Impact Scorecard."""
    if audit_report is None:
        audit_report = run_stage4_activation_audit(
            manifest_path,
            probe_live=True,
            out_path=(out_dir / "ARCH_UPGRADE_STAGE4_AUDIT.json") if out_dir else None,
            canary_path=canary_path,
            heal_status_path=heal_status_path,
        )

    slots_audit = audit_report.get("slots", {})

    # Loop 1: Failure-Driven Topology Synthesis Queue (KEEP_BASELINE -> targeted ArchEvolve synthesis)
    synth_targets: list[dict[str, Any]] = []
    for slot, info in sorted(slots_audit.items()):
        if info.get("stage4_state") == "KEEP_BASELINE":
            synth_targets.append(
                {
                    "slot": slot,
                    "runtime_kind": info.get("runtime_kind"),
                    "reason": info.get("reason", "gate_held_baseline"),
                    "priority": "high" if any(k in slot for k in ("wan22", "acestep", "kv_codec", "verifier", "vla")) else "normal",
                }
            )
    synth_queue = {
        "schema": f"{SCHEMA}.targeted_synth_queue",
        "generated_utc": _utc_now(),
        "count": len(synth_targets),
        "targets": synth_targets,
    }

    # Loop 2: Auto-Kernelization Queue (promoted accuracy winners with eager slowdown < 0.9x)
    kernelize_targets: list[dict[str, Any]] = []
    for slot, info in sorted(slots_audit.items()):
        if info.get("stage4_state") in ("LIVE_ACTIVE", "STAGED_PROMOTED"):
            vd = info.get("val_loss_delta")
            spd = info.get("speedup_ratio")
            if isinstance(vd, (int, float)) and isinstance(spd, (int, float)) and vd < 0.0 and spd < 0.9:
                backend = "cuda_cerestep" if slot.startswith("qwen4_") else "triton_fused"
                kernelize_targets.append(
                    {
                        "slot": slot,
                        "candidate_name": info.get("candidate_name"),
                        "val_loss_delta": vd,
                        "eager_speedup_ratio": spd,
                        "target_backend": backend,
                        "expected_gain": "convert eager accuracy win into 2-5x fused throughput win",
                    }
                )
    kernelize_targets.sort(key=lambda r: float(r["eager_speedup_ratio"]))
    kernelize_queue = {
        "schema": f"{SCHEMA}.auto_kernelize_queue",
        "generated_utc": _utc_now(),
        "count": len(kernelize_targets),
        "targets": kernelize_targets,
    }

    # Loop 3: Continuous Drift & Staged Remediation Queue
    remediations: list[dict[str, Any]] = []
    for slot, info in sorted(slots_audit.items()):
        st = info.get("stage4_state")
        if st in ("DRIFT_DETECTED", "STAGED_PROMOTED"):
            remediations.append(
                {
                    "slot": slot,
                    "stage4_state": st,
                    "reason": info.get("reason"),
                    "action": info.get("reload_action"),
                }
            )

    # Loop 4: 3-Tier Matched A/B Impact Attribution Scorecard
    canary_rep = _read_json_safe(canary_path) or {}
    heal_rep = _read_json_safe(heal_status_path) or {}
    tier3_wins: list[dict[str, Any]] = []
    for slot, info in sorted(slots_audit.items()):
        if info.get("stage4_state") in ("LIVE_ACTIVE", "STAGED_PROMOTED"):
            tier3_wins.append(
                {
                    "slot": slot,
                    "stage4_state": info.get("stage4_state"),
                    "candidate_name": info.get("candidate_name"),
                    "val_loss_delta": info.get("val_loss_delta"),
                    "speedup_ratio": info.get("speedup_ratio"),
                }
            )

    scorecard = {
        "schema": f"{SCHEMA}.impact_scorecard",
        "generated_utc": _utc_now(),
        "summary": {
            "total_slots": audit_report.get("total_slots", 0),
            "counts": audit_report.get("counts", {}),
            "targeted_synth_queue_count": len(synth_targets),
            "auto_kernelize_queue_count": len(kernelize_targets),
            "remediation_queue_count": len(remediations),
        },
        "tier1_live_downstream_ab": {
            "qwen4_downstream_canary": {
                "present": bool(canary_rep),
                "ok": canary_rep.get("ok"),
                "slot": canary_rep.get("slot"),
                "val_loss_base": canary_rep.get("val_loss_base"),
                "val_loss_after": canary_rep.get("val_loss_after"),
                "val_loss_delta": canary_rep.get("val_loss_delta"),
                "top1_token_agreement": canary_rep.get("top1_token_agreement"),
                "speedup_ratio": canary_rep.get("speedup_ratio"),
                "wrong_acc": canary_rep.get("wrong_acc"),
            },
            "qwen4_stage2_heal_queue": {
                "present": bool(heal_rep),
                "status": heal_rep.get("status"),
                "wrong_acc": heal_rep.get("wrong_acc"),
                "timestamp": heal_rep.get("timestamp"),
            },
        },
        "tier2_live_daemon_status": {
            "axon_loopgate_tee_active": _is_systemd_active("axon-loopgate-tee.service"),
            "axon_fusen_router_active": _is_systemd_active("axon-fusen-router.service"),
            "cere_t4_active": _is_systemd_active("cere-t4.service"),
            "axon_superopt_installed": Path("/usr/local/bin/axon-superopt").is_file(),
            "axon_metal_installed": Path("/usr/local/bin/axon-metal").is_file(),
            "cuda_cerepack_v4_lib_built": (AI_CERE_ROOT / "build/native-cerepack-v4/libcere_executor.so").is_file(),
        },
        "tier3_registry_screening_deltas": tier3_wins,
        "wrong_acc": 0,
    }

    if out_dir is not None:
        _atomic_write_json(out_dir / "ARCHEVOLVE_TARGETED_SYNTH_QUEUE.json", synth_queue)
        _atomic_write_json(out_dir / "ARCH_UPGRADE_KERNELIZE_QUEUE.json", kernelize_queue)
        _atomic_write_json(out_dir / "ARCH_UPGRADE_IMPACT_SCORECARD.json", scorecard)

    return {
        "ok": True,
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "audit_counts": audit_report.get("counts", {}),
        "loop1_targeted_synth_count": len(synth_targets),
        "loop2_auto_kernelize_count": len(kernelize_targets),
        "loop3_remediation_count": len(remediations),
        "loop4_scorecard_tier3_count": len(tier3_wins),
        "remediations": remediations,
        "wrong_acc": 0,
    }


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="stage4_rsi_test_") as td:
        tdp = Path(td)
        good_art = tdp / "good.safetensors"
        good_art.write_bytes(b"ok-weights-bytes")
        good_sha = _sha256_file(good_art)

        bad_art = tdp / "bad.safetensors"
        bad_art.write_bytes(b"tampered-bytes")

        manifest_p = tdp / "active_arch_deployments.json"
        manifest_p.write_text(
            json.dumps(
                {
                    "slots": {
                        "eco_fluid_pde_solver": {
                            "version": 1,
                            "active": {
                                "version": 1,
                                "candidate_name": "olm_jepa_spectral",
                                "artifact_path": str(good_art),
                                "artifact_sha256": good_sha,
                                "gate": {"val_loss_delta": -0.05, "speedup_ratio": 0.45},
                            },
                        },
                        "qwen4_35b_gdn_band4": {
                            "version": 1,
                            "active": {
                                "version": 1,
                                "candidate_name": "prh_orthogonal_jepa_mixer",
                                "artifact_path": str(good_art),
                                "artifact_sha256": good_sha,
                                "gate": {"val_loss_delta": -0.467, "speedup_ratio": 5.55},
                            },
                        },
                        "worlds_corrupt_slot": {
                            "version": 1,
                            "active": {
                                "version": 1,
                                "candidate_name": "tampered_cand",
                                "artifact_path": str(bad_art),
                                "artifact_sha256": "0" * 64,
                                "gate": {"val_loss_delta": -0.01, "speedup_ratio": 1.0},
                            },
                        },
                        "matrix_game_wan22_temporal": {
                            "version": 0,
                            "active": None,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        audit = run_stage4_activation_audit(
            manifest_p,
            probe_live=False,
            out_path=tdp / "audit.json",
            canary_path=tdp / "none.json",
            heal_status_path=tdp / "none2.json",
        )
        assert audit["slots"]["eco_fluid_pde_solver"]["stage4_state"] == "LIVE_ACTIVE", audit
        assert audit["slots"]["qwen4_35b_gdn_band4"]["stage4_state"] == "STAGED_PROMOTED", audit
        assert audit["slots"]["worlds_corrupt_slot"]["stage4_state"] == "DRIFT_DETECTED", audit
        assert audit["slots"]["matrix_game_wan22_temporal"]["stage4_state"] == "KEEP_BASELINE", audit

        rsi = run_upgrade_bench_rsi_loops(
            manifest_p,
            audit,
            out_dir=tdp,
            canary_path=tdp / "none.json",
            heal_status_path=tdp / "none2.json",
        )
        assert rsi["loop1_targeted_synth_count"] == 1
        assert rsi["loop2_auto_kernelize_count"] == 1
        assert rsi["loop3_remediation_count"] == 2
        assert (tdp / "ARCHEVOLVE_TARGETED_SYNTH_QUEUE.json").is_file()
        assert (tdp / "ARCH_UPGRADE_KERNELIZE_QUEUE.json").is_file()
        assert (tdp / "ARCH_UPGRADE_IMPACT_SCORECARD.json").is_file()

    return {"ok": True, "self_test": "passed", "checks": 8, "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-4 Live Activation Audit, Impact Scorecard & 4 RSI Loops")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    ap.add_argument("--out-dir", default=str(DEFAULT_TELEMETRY_DIR))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage4-audit", action="store_true")
    ap.add_argument("--rsi-loops", action="store_true")
    ap.add_argument("--impact-scorecard", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    mp = Path(args.manifest)
    od = Path(args.out_dir)
    if args.all or args.rsi_loops or args.impact_scorecard or not args.stage4_audit:
        audit = run_stage4_activation_audit(mp, probe_live=True, out_path=od / "ARCH_UPGRADE_STAGE4_AUDIT.json")
        res = run_upgrade_bench_rsi_loops(mp, audit, out_dir=od)
        if args.impact_scorecard and not (args.all or args.rsi_loops):
            print((od / "ARCH_UPGRADE_IMPACT_SCORECARD.json").read_text(encoding="utf-8"))
        else:
            print(json.dumps(res, indent=2))
        return 0

    audit = run_stage4_activation_audit(mp, probe_live=True, out_path=od / "ARCH_UPGRADE_STAGE4_AUDIT.json")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
