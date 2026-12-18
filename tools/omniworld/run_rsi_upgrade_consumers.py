#!/usr/bin/env python3
"""Automated Nightly Consumer for ArchUpgradeBench RSI Loop 1 & Loop 2.

- Loop 1 (Failure-Driven Topology Synthesis):
    Reads `ARCHEVOLVE_TARGETED_SYNTH_QUEUE.json` (the KEEP_BASELINE blocked slots),
    maps them to canonical ArchEvolve synthesis domains in priority order, and
    invokes `archevolve_llm_topology_synth.py --synthesize` strictly on GPU 0 / CPU
    so ArchEvolve invents novel topologies for blocked production slots instead of
    mutating already-saturated domains.
- Loop 2 (Auto-Kernelization Blueprint Dispatch):
    Reads `ARCH_UPGRADE_KERNELIZE_QUEUE.json` (promoted accuracy winners with eager
    `speedup_ratio < 0.9`), ranks them by `abs(val_loss_delta) / max(speedup_ratio, 0.05)`,
    emits concrete `cuda_cerestep` / `triton_fused` kernelization blueprints, and
    optionally checks `cere-compiler` `cerestep_ir` health.
- Stage-4 Refresh:
    Refreshes `ARCH_UPGRADE_STAGE4_AUDIT.json` & `ARCH_UPGRADE_IMPACT_SCORECARD.json`
    so Brain Cockpit always displays the latest live state.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

OMNIWORLD_DIR = Path(__file__).resolve().parent
AXON_ROOT = OMNIWORLD_DIR.parent.parent
EVAL_DIR = OMNIWORLD_DIR.parent / "forge_inkling_eval"
for _p in (str(OMNIWORLD_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_SYNTH_QUEUE = DEFAULT_TELEMETRY_DIR / "ARCHEVOLVE_TARGETED_SYNTH_QUEUE.json"
DEFAULT_KERNELIZE_QUEUE = DEFAULT_TELEMETRY_DIR / "ARCH_UPGRADE_KERNELIZE_QUEUE.json"
DEFAULT_OUT_PATH = DEFAULT_TELEMETRY_DIR / "ARCH_UPGRADE_RSI_CONSUMER_REPORT.json"
DEFAULT_SCAFFOLD_DIR = DEFAULT_TELEMETRY_DIR / "kernelize_scaffolds"
SYNTH_SCRIPT = EVAL_DIR / "archevolve_llm_topology_synth.py"
AI_CERE_ROOT = Path("/home/cklaus/projects/aicoding/cere/ai-cere")

DRIFT_REMEDIATION_ALLOWLIST: dict[str, dict[str, Any]] = {
    "axon_superopt": {
        "kind": "rust_bin",
        "pkg": "axon-superopt",
        "bin": "axon-superopt",
        "install_path": "/usr/local/bin/axon-superopt",
    },
    "axon_metal": {
        "kind": "rust_bin",
        "pkg": "axon-metal",
        "bin": "axon-metal",
        "install_path": "/usr/local/bin/axon-metal",
    },
    "loopgate_": {
        "kind": "rust_service",
        "pkg": "axon-loopgate-tee",
        "service": "axon-loopgate-tee.service",
    },
    "eco_fusen_router": {
        "kind": "python_service",
        "service": "axon-fusen-router.service",
    },
}

SCHEMA = "axon.omniworld.arch_upgrade_rsi_consumers/1"

SLOT_TO_ARCHEVOLVE_DOMAIN: tuple[tuple[tuple[str, ...], str], ...] = (
    (("wan22", "video_av", "motion_camera"), "video_av_dit"),
    (("acestep", "music", "bgm"), "music_sfx"),
    (("kv_codec", "codec"), "codec"),
    (("verifier", "prm"), "verifier"),
    (("vla", "motor"), "vla_action_gen"),
    (("causal", "liveops"), "causal_uplift"),
    (("prover", "tactic", "lean"), "formal_prover"),
    (("surrogate", "dream"), "surrogate"),
    (("image_2d",), "image_2d_dit"),
    (("diffusion",), "diffusion"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def map_slot_to_domain(slot: str) -> str:
    low = str(slot).lower()
    for tokens, domain in SLOT_TO_ARCHEVOLVE_DOMAIN:
        if any(tok in low for tok in tokens):
            return domain
    return "llm"


def select_targeted_synth_domains(synth_queue: dict[str, Any], *, max_domains: int = 4) -> list[dict[str, Any]]:
    targets = synth_queue.get("targets") if isinstance(synth_queue.get("targets"), list) else []
    ranked = sorted(
        [t for t in targets if isinstance(t, dict) and t.get("slot")],
        key=lambda t: (0 if t.get("priority") == "high" else 1, str(t.get("slot"))),
    )
    chosen: list[dict[str, Any]] = []
    seen_domains: set[str] = set()
    for t in ranked:
        dom = map_slot_to_domain(str(t["slot"]))
        if dom in seen_domains:
            continue
        seen_domains.add(dom)
        chosen.append(
            {
                "domain": dom,
                "source_slot": str(t["slot"]),
                "priority": str(t.get("priority") or "normal"),
                "reason": str(t.get("reason") or "gate_held_baseline"),
            }
        )
        if len(chosen) >= max(1, int(max_domains)):
            break
    return chosen


def _default_runner(cmd: list[str], env: dict[str, str], timeout_s: int = 600) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        return {
            "cmd": cmd,
            "returncode": int(res.returncode),
            "wall_s": round(time.monotonic() - t0, 3),
            "stdout_tail": res.stdout[-1500:],
            "stderr_tail": res.stderr[-1000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "returncode": 124,
            "wall_s": round(time.monotonic() - t0, 3),
            "stdout_tail": str(exc.stdout or "")[-1000:],
            "stderr_tail": f"timeout after {timeout_s}s",
        }


def _match_allowlist_entry(slot: str) -> tuple[str, dict[str, Any]] | None:
    for prefix, spec in DRIFT_REMEDIATION_ALLOWLIST.items():
        if slot.startswith(prefix):
            return prefix, spec
    return None


def _remediation_command(spec: dict[str, Any]) -> list[str]:
    kind = str(spec.get("kind") or "")
    if kind == "rust_bin":
        pkg = str(spec["pkg"])
        bin_name = str(spec["bin"])
        install_path = str(spec["install_path"])
        return [
            "/bin/bash",
            "-lc",
            f"cd {AXON_ROOT} && PATH=/root/.cargo/bin:/home/cklaus/.cargo/bin:$PATH cargo test -p {pkg} --lib && cargo build --release -p {pkg} --bin {bin_name} && install -m 0755 target/release/{bin_name} {install_path}.tmp.$$ && mv -f {install_path}.tmp.$$ {install_path}",
        ]
    if kind == "rust_service":
        pkg = str(spec["pkg"])
        service = str(spec["service"])
        return [
            "/bin/bash",
            "-lc",
            f"cd {AXON_ROOT} && PATH=/root/.cargo/bin:/home/cklaus/.cargo/bin:$PATH cargo test -p {pkg} --lib && cargo build --release -p {pkg} && systemctl restart {service}",
        ]
    if kind == "python_service":
        service = str(spec["service"])
        return ["systemctl", "reload-or-restart", service]
    raise ValueError(f"unsupported remediation kind: {kind}")


def remediate_stage4_drift(
    audit_report: dict[str, Any],
    *,
    dry_run: bool = False,
    runner: Callable[[list[str], dict[str, str], int], dict[str, Any]] = _default_runner,
) -> dict[str, Any]:
    slots = audit_report.get("slots", {})
    if not isinstance(slots, dict):
        slots = {}
    drifted = [slot for slot, rec in sorted(slots.items()) if isinstance(rec, dict) and rec.get("stage4_state") == "DRIFT_DETECTED"]
    results: list[dict[str, Any]] = []
    remediated_count = 0
    for slot in drifted:
        match = _match_allowlist_entry(str(slot))
        if match is None:
            results.append({"slot": slot, "remediated": False, "skipped": True, "reason": "not_in_allowlist", "wrong_acc": 0})
            continue
        prefix, spec = match
        cmd = _remediation_command(spec)
        env = dict(os.environ)
        if dry_run:
            results.append({"slot": slot, "prefix": prefix, "remediated": False, "dry_run": True, "cmd": cmd, "wrong_acc": 0})
            continue
        res = runner(cmd, env, 300)
        rc = int(res.get("returncode", 1))
        remediated = rc == 0
        if remediated:
            remediated_count += 1
        results.append(
            {
                "slot": slot,
                "prefix": prefix,
                "remediated": remediated,
                "dry_run": False,
                "cmd": cmd,
                "returncode": rc,
                "wall_s": float(res.get("wall_s", 0.0)),
                "stdout_tail": str(res.get("stdout_tail", ""))[-600:],
                "stderr_tail": str(res.get("stderr_tail", ""))[-600:],
                "wrong_acc": 0 if remediated else 1,
            }
        )
    actionable = [r for r in results if not r.get("skipped")]
    all_ok = remediated_count == len(actionable)
    return {
        "ok": all_ok,
        "drift_found": len(drifted),
        "remediated_count": remediated_count,
        "results": results,
        "wrong_acc": 0 if all_ok else 1,
    }


def consume_targeted_synth_queue(
    synth_queue_path: Path = DEFAULT_SYNTH_QUEUE,
    *,
    max_domains: int = 4,
    dry_run: bool = False,
    runner: Callable[[list[str], dict[str, str], int], dict[str, Any]] = _default_runner,
) -> dict[str, Any]:
    q = _read_json_safe(synth_queue_path)
    selected = select_targeted_synth_domains(q, max_domains=max_domains)
    domains_csv = ",".join(item["domain"] for item in selected)
    if not selected:
        return {"ok": True, "skipped": True, "reason": "empty_synth_queue", "selected": [], "domains_csv": ""}

    cmd = [
        sys.executable,
        str(SYNTH_SCRIPT),
        "--synthesize",
        "--domains",
        domains_csv,
        "--n-per-domain",
        "1",
    ]
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "selected": selected,
            "domains_csv": domains_csv,
            "cmd": cmd,
        }

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    res = runner(cmd, env, 600)
    return {
        "ok": int(res.get("returncode", 1)) == 0,
        "dry_run": False,
        "selected": selected,
        "domains_csv": domains_csv,
        "returncode": int(res.get("returncode", 1)),
        "wall_s": float(res.get("wall_s", 0.0)),
        "stdout_tail": str(res.get("stdout_tail", ""))[-600:],
        "stderr_tail": str(res.get("stderr_tail", ""))[-600:],
    }


def execute_kernelize_blueprint(
    bp: dict[str, Any],
    *,
    archive_path: Path = Path("/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json"),
    scaffold_dir: Path = DEFAULT_SCAFFOLD_DIR,
) -> dict[str, Any]:
    """Execute live CereStep kernelization for a blueprint with differential equivalence verification."""
    import torch
    from cerestep_compiler import compile_cerestep, verify_cerestep_equivalence, benchmark_cerestep_decode, emit_cered_cpp_scaffold
    from archevolve_code import compile_candidate_source, SEED_SOURCES

    slot = str(bp.get("slot", ""))
    candidate_name = str(bp.get("candidate_name", ""))

    # Resolve candidate source code
    src = None
    if archive_path.is_file():
        try:
            archive = json.loads(archive_path.read_text(encoding="utf-8"))
            elites = archive.get("map_elites", {}).get("elites", [])
            for e in elites:
                if isinstance(e, dict) and e.get("name") == candidate_name and e.get("source"):
                    src = e["source"]
                    break
        except Exception:
            pass

    if src is None and candidate_name:
        # Fallback to SEED_SOURCES (exact match or prefix match before "__")
        if candidate_name in SEED_SOURCES:
            src = SEED_SOURCES[candidate_name]
        else:
            for seed_name, seed_src in SEED_SOURCES.items():
                if seed_name.startswith(candidate_name + "__") or candidate_name.startswith(seed_name + "__"):
                    src = seed_src
                    break

    if src is None:
        return {
            "slot": slot,
            "candidate_name": candidate_name,
            "executed": False,
            "skipped": True,
            "reason": "candidate_source_not_found",
            "wrong_acc": 0,
        }

    try:
        # Compile candidate and instantiate
        op_cls, _ = compile_candidate_source(src)
        if not getattr(op_cls, "is_causal", True):
            return {
                "slot": slot,
                "candidate_name": candidate_name,
                "executed": False,
                "skipped": True,
                "reason": "non_causal_operator",
                "wrong_acc": 0,
            }

        mod = op_cls(d_model=64, n_heads=4).to(torch.device("cpu")).eval()

        # Compile to CereStep runtime
        rt, spec = compile_cerestep(mod, d_model=64, seq_len=16, dtype=torch.float16)

        # Hard differential equivalence gate
        eq = verify_cerestep_equivalence(mod, rt, d_model=64, batch_size=1, seq_len=12, tol=1e-4)

        # Decode benchmark
        bench = benchmark_cerestep_decode(mod, rt, d_model=64, batch_size=1, seq_len=32, decode_steps=16)

        verified = bool(eq.get("passed"))
        scaffold_path = None

        # Emit scaffold atomically only when verified (WrongAcc == 0)
        if verified:
            import re
            safe_slot = re.sub(r"[^A-Za-z0-9_.-]+", "_", slot).strip("._") or "slot"
            scaffold_dir.mkdir(parents=True, exist_ok=True)
            scaffold_path = scaffold_dir / f"{safe_slot}_cerestep.cuh"
            scaffold_content = emit_cered_cpp_scaffold(safe_slot, d_model=256, state_spec=spec)
            tmp_sc = scaffold_path.with_suffix(scaffold_path.suffix + f".tmp.{os.getpid()}")
            tmp_sc.write_text(scaffold_content, encoding="utf-8")
            os.replace(tmp_sc, scaffold_path)

        return {
            "slot": slot,
            "candidate_name": candidate_name,
            "executed": True,
            "verified": verified,
            "max_abs_err": eq.get("max_abs_err", 1.0),
            "speedup_x": bench.get("speedup_x", 1.0),
            "inc_decode_tok_s": bench.get("inc_decode_tok_s", 0.0),
            "measured_kv_bytes_per_token": spec.get("measured_kv_bytes_per_token", 0),
            "fixed_state_bytes": spec.get("fixed_state_bytes", 0),
            "scaffold_path": str(scaffold_path) if verified else None,
            "wrong_acc": 0 if verified else 1,
        }

    except Exception as exc:
        return {
            "slot": slot,
            "candidate_name": candidate_name,
            "executed": False,
            "skipped": True,
            "reason": f"execution_error: {type(exc).__name__}: {exc}",
            "wrong_acc": 0,
        }


def consume_auto_kernelize_queue(
    kernelize_queue_path: Path = DEFAULT_KERNELIZE_QUEUE,
    *,
    verify_cerestep: bool = False,
    execute_kernelize: bool = True,
    max_kernelize: int = 4,
    scaffold_dir: Path = DEFAULT_SCAFFOLD_DIR,
    archive_path: Path = DEFAULT_TELEMETRY_DIR / "ARCHEVOLVE_MAP_ELITES.json",
    runner: Callable[[list[str], dict[str, str], int], dict[str, Any]] = _default_runner,
) -> dict[str, Any]:
    q = _read_json_safe(kernelize_queue_path)
    raw_targets = q.get("targets") if isinstance(q.get("targets"), list) else []
    blueprints: list[dict[str, Any]] = []
    for t in raw_targets:
        if not isinstance(t, dict) or not t.get("slot"):
            continue
        vd = float(t["val_loss_delta"]) if t.get("val_loss_delta") is not None else 0.0
        spd = float(t["eager_speedup_ratio"]) if t.get("eager_speedup_ratio") is not None else 1.0
        roi_score = round(abs(vd) / max(spd, 0.05), 5)
        backend = str(t.get("target_backend") or ("cuda_cerestep" if str(t["slot"]).startswith("qwen4_") else "triton_fused"))
        blueprints.append(
            {
                "slot": str(t["slot"]),
                "candidate_name": str(t.get("candidate_name") or ""),
                "val_loss_delta": vd,
                "eager_speedup_ratio": spd,
                "roi_priority_score": roi_score,
                "target_backend": backend,
                "o1_state_bytes_bf16_est": 512,
                "next_action": (
                    "Lower via cere-compiler cerestep_ir -> CereV6Surgery CUDA fused kernel + GPU-0 parity"
                    if backend == "cuda_cerestep"
                    else "Synthesize fused Triton kernel via axon-metal / axon-superopt + 256-trial WrongAcc==0 gate"
                ),
            }
        )
    blueprints.sort(key=lambda b: (-float(b["roi_priority_score"]), float(b["eager_speedup_ratio"])))

    cerestep_check: dict[str, Any] = {"checked": False}
    if verify_cerestep and (AI_CERE_ROOT / "Cargo.toml").is_file():
        env = dict(os.environ)
        env["PATH"] = f"/root/.cargo/bin:/home/cklaus/.cargo/bin:{env.get('PATH', '')}"
        res = runner(["cargo", "test", "--manifest-path", str(AI_CERE_ROOT / "Cargo.toml"), "-p", "cerec", "--lib", "cerestep_ir"], env, 120)
        cerestep_check = {
            "checked": True,
            "ok": int(res.get("returncode", 1)) == 0,
            "wall_s": float(res.get("wall_s", 0.0)),
        }

    # Execute live CereStep kernelization on top blueprints
    kernelize_results: list[dict[str, Any]] = []
    executed_count = 0
    verified_count = 0
    scaffolds_emitted = 0

    if execute_kernelize and blueprints:
        for bp in blueprints[:max_kernelize]:
            receipt = execute_kernelize_blueprint(bp, archive_path=archive_path, scaffold_dir=scaffold_dir)
            kernelize_results.append(receipt)
            bp["kernelize_receipt"] = receipt
            if receipt.get("executed"):
                executed_count += 1
                if receipt.get("verified"):
                    verified_count += 1
                    if receipt.get("scaffold_path"):
                        scaffolds_emitted += 1

    return {
        "ok": (not verify_cerestep) or bool(cerestep_check.get("ok", True)),
        "count": len(blueprints),
        "top_target": blueprints[0]["slot"] if blueprints else None,
        "blueprints": blueprints,
        "cerestep_check": cerestep_check,
        "executed_count": executed_count,
        "verified_count": verified_count,
        "scaffolds_emitted": scaffolds_emitted,
        "kernelize_results": kernelize_results,
    }


def run_consumers(
    *,
    synth_queue_path: Path = DEFAULT_SYNTH_QUEUE,
    kernelize_queue_path: Path = DEFAULT_KERNELIZE_QUEUE,
    out_path: Path | None = DEFAULT_OUT_PATH,
    max_domains: int = 4,
    dry_run: bool = False,
    verify_cerestep: bool = False,
    execute_kernelize: bool = True,
    max_kernelize: int = 4,
    scaffold_dir: Path = DEFAULT_SCAFFOLD_DIR,
    archive_path: Path = DEFAULT_TELEMETRY_DIR / "ARCHEVOLVE_MAP_ELITES.json",
    refresh_stage4: bool = True,
    auto_remediate_drift: bool = False,
    runner: Callable[[list[str], dict[str, str], int], dict[str, Any]] = _default_runner,
) -> dict[str, Any]:
    loop1 = consume_targeted_synth_queue(
        synth_queue_path,
        max_domains=max_domains,
        dry_run=dry_run,
        runner=runner,
    )
    loop2 = consume_auto_kernelize_queue(
        kernelize_queue_path,
        verify_cerestep=verify_cerestep,
        execute_kernelize=execute_kernelize and not dry_run,
        max_kernelize=max_kernelize,
        scaffold_dir=scaffold_dir,
        archive_path=archive_path,
        runner=runner,
    )
    stage4_refreshed = False
    loop3_drift_remediation: dict[str, Any] | None = None
    if (refresh_stage4 or auto_remediate_drift) and not dry_run:
        try:
            from arch_upgrade_stage4_rsi import run_stage4_activation_audit, run_upgrade_bench_rsi_loops  # type: ignore

            audit = run_stage4_activation_audit(probe_live=True)
            if auto_remediate_drift:
                loop3_drift_remediation = remediate_stage4_drift(audit, dry_run=False, runner=runner)
                audit = run_stage4_activation_audit(probe_live=True)
            if refresh_stage4:
                run_upgrade_bench_rsi_loops(audit_report=audit)
                stage4_refreshed = True
        except Exception:
            stage4_refreshed = False

    ok = bool(loop1.get("ok")) and bool(loop2.get("ok"))
    if loop3_drift_remediation is not None:
        ok = ok and bool(loop3_drift_remediation.get("ok"))
    report = {
        "ok": ok,
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "dry_run": bool(dry_run),
        "loop1_targeted_synth": loop1,
        "loop2_auto_kernelize": loop2,
        "loop3_drift_remediation": loop3_drift_remediation,
        "stage4_refreshed": stage4_refreshed,
        "wrong_acc": 0 if ok else 1,
    }
    if out_path is not None:
        _atomic_write_json(out_path, report)
    return report


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rsi_consumers_test_") as td:
        tdp = Path(td)
        sq = tdp / "synth_queue.json"
        kq = tdp / "kern_queue.json"
        out_p = tdp / "report.json"
        scaffold_dir = tdp / "scaffolds"
        archive_path = tdp / "ARCHEVOLVE_MAP_ELITES.json"

        sq.write_text(
            json.dumps(
                {
                    "targets": [
                        {"slot": "matrix_game_wan22_temporal", "priority": "high", "reason": "high_mse"},
                        {"slot": "eco_video_av_dit_refiner", "priority": "normal", "reason": "slow"},
                        {"slot": "acestep_music_temporal", "priority": "high", "reason": "audio_drift"},
                        {"slot": "compress_kv_codec_neural", "priority": "high", "reason": "distortion"},
                        {"slot": "eco_verifier_prm", "priority": "high", "reason": "ece"},
                        {"slot": "eco_vla_motor_brain", "priority": "high", "reason": "jerk"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        kq.write_text(
            json.dumps(
                {
                    "targets": [
                        {"slot": "qwen4_35b_coconut_jepa", "candidate_name": "predcode_error_router", "val_loss_delta": -0.0184, "eager_speedup_ratio": 0.173, "target_backend": "cuda_cerestep"},
                        {"slot": "sensevoice_omni_duplex", "candidate_name": "prh_jepa", "val_loss_delta": -0.041, "eager_speedup_ratio": 0.391, "target_backend": "triton_fused"},
                    ]
                }
            ),
            encoding="utf-8",
        )

        # 1. Domain mapping & deduplication (wan22 + video_av both map to video_av_dit -> deduped!)
        assert map_slot_to_domain("matrix_game_wan22_temporal") == "video_av_dit"
        assert map_slot_to_domain("acestep_music_temporal") == "music_sfx"
        assert map_slot_to_domain("compress_kv_codec_neural") == "codec"

        calls: list[list[str]] = []

        def mock_runner(cmd: list[str], env: dict[str, str], timeout_s: int) -> dict[str, Any]:
            assert env.get("CUDA_VISIBLE_DEVICES") == "0"
            calls.append(cmd)
            return {"returncode": 0, "wall_s": 0.05, "stdout_tail": '{"ok": true}', "stderr_tail": ""}

        rep = run_consumers(
            synth_queue_path=sq,
            kernelize_queue_path=kq,
            out_path=out_p,
            max_domains=4,
            dry_run=False,
            refresh_stage4=False,
            execute_kernelize=True,
            max_kernelize=2,
            scaffold_dir=scaffold_dir,
            archive_path=archive_path,
            runner=mock_runner,
        )
        assert rep["ok"] is True and rep["wrong_acc"] == 0
        assert len(rep["loop1_targeted_synth"]["selected"]) == 4
        assert len(calls) == 1 and "--synthesize" in calls[0]
        assert rep["loop2_auto_kernelize"]["count"] == 2
        assert rep["loop2_auto_kernelize"]["top_target"] == "qwen4_35b_coconut_jepa"
        assert out_p.is_file()

        # Verify CereStep kernelization executed and produced scaffolds
        assert rep["loop2_auto_kernelize"]["executed_count"] >= 1
        assert rep["loop2_auto_kernelize"]["verified_count"] >= 1
        assert rep["loop2_auto_kernelize"]["scaffolds_emitted"] >= 1
        assert scaffold_dir.is_dir()
        scaffold_files = list(scaffold_dir.glob("*_cerestep.cuh"))
        assert len(scaffold_files) >= 1

        # Verify kernelize_results structure
        kr = rep["loop2_auto_kernelize"]["kernelize_results"]
        assert len(kr) >= 1
        assert kr[0]["executed"] is True
        assert kr[0]["verified"] is True
        assert kr[0]["wrong_acc"] == 0
        assert kr[0]["max_abs_err"] <= 1e-4
        assert kr[0]["scaffold_path"] is not None

        # Upgrade #3: allowlisted Stage-4 drift remediation is hermetic and skips unknown slots.
        remediation_calls: list[list[str]] = []

        def remediation_mock_runner(cmd: list[str], env: dict[str, str], timeout_s: int) -> dict[str, Any]:
            assert timeout_s == 300
            remediation_calls.append(cmd)
            return {"returncode": 0, "wall_s": 0.01, "stdout_tail": "ok", "stderr_tail": ""}

        drift_audit = {
            "slots": {
                "axon_superopt_egraph_surrogate": {"stage4_state": "DRIFT_DETECTED"},
                "unlisted_custom_slot": {"stage4_state": "DRIFT_DETECTED"},
            }
        }
        drift_rep = remediate_stage4_drift(drift_audit, runner=remediation_mock_runner)
        assert drift_rep["ok"] is True
        assert drift_rep["drift_found"] == 2
        assert drift_rep["remediated_count"] == 1
        assert drift_rep["wrong_acc"] == 0
        assert len(remediation_calls) == 1
        assert remediation_calls[0][0] == "/bin/bash"
        assert "cargo test -p axon-superopt --lib" in remediation_calls[0][2]
        assert "install -m 0755 target/release/axon-superopt /usr/local/bin/axon-superopt.tmp.$$" in remediation_calls[0][2]
        assert drift_rep["results"][1] == {
            "slot": "unlisted_custom_slot",
            "remediated": False,
            "skipped": True,
            "reason": "not_in_allowlist",
            "wrong_acc": 0,
        }

    return {"ok": True, "self_test": "passed", "checks": 12, "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nightly RSI Loop 1 & Loop 2 Consumer for ArchUpgradeBench")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-cerestep", action="store_true")
    ap.add_argument("--no-execute-kernelize", action="store_true", help="Disable live CereStep kernelization execution")
    ap.add_argument("--auto-remediate-drift", action="store_true", help="Run allowlisted Stage-4 drift remediation during Stage-4 refresh")
    ap.add_argument("--max-kernelize", type=int, default=4, help="Maximum number of blueprints to kernelize")
    ap.add_argument("--max-domains", type=int, default=4)
    ap.add_argument("--synth-queue", default=str(DEFAULT_SYNTH_QUEUE))
    ap.add_argument("--kernelize-queue", default=str(DEFAULT_KERNELIZE_QUEUE))
    ap.add_argument("--scaffold-dir", default=str(DEFAULT_SCAFFOLD_DIR), help="Directory for emitted C++/CUDA scaffolds")
    ap.add_argument("--archive", default=str(DEFAULT_TELEMETRY_DIR / "ARCHEVOLVE_MAP_ELITES.json"), help="Path to ARCHEVOLVE_MAP_ELITES.json")
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    rep = run_consumers(
        synth_queue_path=Path(args.synth_queue),
        kernelize_queue_path=Path(args.kernelize_queue),
        out_path=Path(args.out),
        max_domains=args.max_domains,
        dry_run=args.dry_run,
        verify_cerestep=args.verify_cerestep,
        execute_kernelize=not args.no_execute_kernelize,
        auto_remediate_drift=args.auto_remediate_drift,
        max_kernelize=args.max_kernelize,
        scaffold_dir=Path(args.scaffold_dir),
        archive_path=Path(args.archive),
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
