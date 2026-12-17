#!/usr/bin/env python3
"""Multi-GPU + Multi-Node Domain-Sharded Island-Merge ArchEvolve Fleet Orchestrator.

Runs all 30 ArchEvolve domains in parallel across:
  - Local `gpumaster` GPU 0 (N workers via `CUDA_VISIBLE_DEVICES=0`, VRAM-guarded)
  - Local `gpumaster` GPU 1 (N workers via `CUDA_VISIBLE_DEVICES=1`, strict VRAM headroom for `cered`)
  - Remote `megapc-wsl` RTX 5090 (opt-in `--include-5090`, strictly gentle PSU-safe cap:
    default 1 worker, inter-domain cooldown, live wattage/VRAM check -> CPU fallback so PSU never beeps)
  - Remote `evo` 32-core Ryzen AI MAX+ 395 (opt-in `--include-evo`, honors `[03:50, 07:05) ET`
    blackout unless explicitly overridden with `--skip-evo-blackout`)

After EVERY wave, merges all `WrongAcc == 0` island archives atomically into
`/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json` (keeping max `iso_score` per `niche_key`),
regenerates `ARCHEVOLVE_LEADERBOARD.md`, and logs a verified cycle row to `archevolve_rsi_ledger.jsonl`
so cross-domain Horizontal Gene Transfer (`hgt_*`) immediately inherits every new champion across all nodes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "axon.archevolve_fleet_turbo/1"
TOOLS_DIR = Path(__file__).resolve().parent
ARCHEVOLVE_SCRIPT = TOOLS_DIR / "archevolve_code.py"
ARCHEVOLVE_DOMAINS = TOOLS_DIR / "archevolve_rsi_domains.py"
DEFAULT_MASTER_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_EVO_PYTHON = "/tmp/evo_torch_venv/bin/python"

ALL_30_DOMAINS: list[str] = [
    "llm", "world", "verifier", "surrogate", "router", "encoder", "diffusion",
    "control", "codec", "timeseries", "graph", "hypernet", "pde_field",
    "olm_pde_world", "causal_uplift", "formal_prover", "speech_duplex",
    "image_2d_dit", "video_av_dit", "music_sfx", "geom_3d_motion",
    "structured_gen", "bio_materials_gen", "vla_action_gen",
    "tabular_synth_gen", "genomic_seq", "human_tom", "physio_ode",
    "neuro_spiking", "virtual_cell",
]

EVO_BLACKOUT_START = (3, 50)
EVO_BLACKOUT_END = (7, 5)


def is_evo_blackout_et(now_utc: dt.datetime | None = None) -> bool:
    """Return True if current America/New_York time is inside [03:50, 07:05)."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    et = now.astimezone(ZoneInfo("America/New_York"))
    hm = (et.hour, et.minute)
    return EVO_BLACKOUT_START <= hm < EVO_BLACKOUT_END


def _query_local_gpu_free_mib(gpu_index: int) -> int:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--id={int(gpu_index)}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(float(proc.stdout.strip().splitlines()[0].strip()))
    except Exception:
        pass
    return 0


def _query_remote_gpu_status(host: str) -> tuple[int, float]:
    """Return `(free_mib, power_draw_w)` on remote host via SSH; `(0, 999.0)` on failure."""
    try:
        proc = subprocess.run(
            [
                "ssh", "-o", "ConnectTimeout=6", "-o", "BatchMode=yes", host,
                "nvidia-smi --query-gpu=memory.free,power.draw --format=csv,noheader,nounits 2>/dev/null | head -n 1",
            ],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().split(",")]
            free_mib = int(float(parts[0])) if len(parts) >= 1 and parts[0] else 0
            watts = float(parts[1]) if len(parts) >= 2 and parts[1] not in ("", "[N/A]", "N/A") else 0.0
            return free_mib, watts
    except Exception:
        pass
    return 0, 999.0


def assign_domains_to_workers(
    domains: list[str],
    worker_specs: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], list[str]]]:
    """Distribute all domains across active workers proportionally to weight with zero drops or duplicates."""
    if not domains or not worker_specs:
        return []
    slots: list[int] = []
    for idx, spec in enumerate(worker_specs):
        w = max(1, int(spec.get("weight", 1)))
        slots.extend([idx] * w)
    buckets: list[list[str]] = [[] for _ in worker_specs]
    for i, dom in enumerate(domains):
        w_idx = slots[i % len(slots)]
        buckets[w_idx].append(dom)
    return [(spec, buckets[idx]) for idx, spec in enumerate(worker_specs) if buckets[idx]]


def _format_primary_metric(elite: dict[str, Any]) -> tuple[str, str]:
    m = elite.get("metrics") or {}
    if not isinstance(m, dict):
        return ("", "")
    # Extract a concise speed string + primary metric summary matching ARCHEVOLVE_LEADERBOARD.md
    spd = ""
    for k, unit in (
        ("tok_per_s", "tok/s"), ("fps", "FPS"), ("samp_per_s", "samp/s"),
        ("pred_per_s", "pred/s"), ("dec_per_s", "dec/s"), ("emb_per_s", "emb/s"),
        ("seq_per_s", "seq/s"), ("act_per_s", "act/s"), ("ser_per_s", "ser/s"),
        ("gph_per_s", "gph/s"), ("adp_per_s", "adp/s"), ("pde_per_s", "pde/s"),
        ("olm_per_s", "olm/s"), ("upl_per_s", "upl/s"), ("prf_per_s", "prf/s"),
        ("aud_per_s", "aud/s"), ("img_per_s", "img/s"), ("vid_per_s", "vid/s"),
        ("mus_per_s", "mus/s"), ("m3d_per_s", "m3d/s"), ("ast_per_s", "ast/s"),
        ("mol_per_s", "mol/s"), ("vla_per_s", "vla/s"), ("tab_per_s", "tab/s"),
        ("dna_per_s", "dna/s"), ("tom_per_s", "tom/s"), ("ode_per_s", "ode/s"),
        ("spk_per_s", "spk/s"), ("cel_per_s", "cel/s"), ("throughput", "it/s"),
    ):
        if k in m and isinstance(m[k], (int, float)):
            spd = f"{float(m[k]):.1f} {unit}"
            break
    summary = str(m.get("summary") or "").strip()
    if not summary:
        parts = []
        for k, v in m.items():
            if k.endswith("_per_s") or k in ("fps", "throughput", "wall_s", "stage"):
                continue
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            elif isinstance(v, int):
                parts.append(f"{k}={v}")
            if len(parts) >= 4:
                break
        summary = " ".join(parts)
    return summary, spd


def render_leaderboard_md(master: dict[str, Any]) -> str:
    elites = list((master.get("map_elites") or {}).get("elites") or [])
    elites.sort(key=lambda e: float(e.get("iso_score") or 0.0), reverse=True)
    lines = [
        "# ArchEvolve-Code Unknown Architecture MAP-Elites Leaderboard",
        "",
        (
            f"- device: `{master.get('device', 'fleet')}` | mode: `all` | "
            f"evaluated: `{master.get('evaluated', len(elites))}` | "
            f"stage0_passed: `{master.get('stage0_passed', len(elites))}` | "
            f"niches: `{len(elites)}` | cycle: `{master.get('cycle_count', 0)}`"
        ),
        "",
        "| Rank | Name | Domain | Kind | Mutation | Stage | KV B/tok | IsoScore | Primary Metric | Speed | Niche |",
        "|------|------|--------|------|----------|-------|----------|----------|----------------|-------|-------|",
    ]
    champs: dict[str, dict[str, Any]] = {}
    for rank, e in enumerate(elites, 1):
        dom = str(e.get("domain") or "")
        if dom and dom not in champs:
            champs[dom] = e
        pm, spd = _format_primary_metric(e)
        lines.append(
            f"| {rank} | {e.get('name','')} | {dom} | {e.get('operator_kind','')} | "
            f"{e.get('mutation','')} | S{int(e.get('stage_reached') or 1)} | "
            f"{int(e.get('kv_bytes_per_token') or 0)} | {float(e.get('iso_score') or 0.0):.4f} | "
            f"{pm} | {spd} | `{e.get('niche_key','')}` |"
        )
    lines += [
        "",
        "## Domain Champions",
        "",
        "| Domain | Name | IsoScore | Primary Metric |",
        "|--------|------|----------|----------------|",
    ]
    for dom in sorted(champs):
        e = champs[dom]
        pm, _ = _format_primary_metric(e)
        lines.append(f"| {dom} | {e.get('name','')} | {float(e.get('iso_score') or 0.0):.4f} | {pm} |")
    lines.append("")
    return "\n".join(lines)


def merge_island_archives(
    master_path: Path,
    island_paths: list[Path],
    *,
    write: bool = True,
    wall_s: float = 0.0,
) -> dict[str, Any]:
    """Atomically union valid WrongAcc==0 island archives into master ARCHEVOLVE_MAP_ELITES.json."""
    master_path = Path(master_path)
    master: dict[str, Any] = {}
    if master_path.is_file():
        try:
            master = json.loads(master_path.read_text(encoding="utf-8"))
        except Exception:
            master = {}

    by_niche: dict[str, dict[str, Any]] = {}
    for e in (master.get("map_elites") or {}).get("elites") or []:
        nk = str(e.get("niche_key") or "")
        if nk:
            by_niche[nk] = e
    elites_before = len(by_niche)

    islands_merged = 0
    islands_rejected = 0
    new_niche_wins = 0
    total_mutants = 0
    total_evaluated = 0
    total_s0 = 0
    base_bandit: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in (master.get("operator_bandit") or {}).items() if isinstance(v, dict)
    }
    bandit: dict[str, Any] = {k: dict(v) for k, v in base_bandit.items()}

    for ip in island_paths:
        ip = Path(ip)
        if not ip.is_file():
            islands_rejected += 1
            continue
        try:
            data = json.loads(ip.read_text(encoding="utf-8"))
        except Exception:
            islands_rejected += 1
            continue
        if int(data.get("wrong_acc", 1)) != 0:
            islands_rejected += 1
            continue
        islands_merged += 1
        total_mutants += int(data.get("mutants_evaluated") or 0)
        total_evaluated += int(data.get("evaluated") or 0)
        total_s0 += int(data.get("stage0_passed") or 0)
        for e in (data.get("map_elites") or {}).get("elites") or []:
            nk = str(e.get("niche_key") or "")
            if not nk:
                continue
            prev = by_niche.get(nk)
            if prev is None or float(e.get("iso_score") or 0.0) > float(prev.get("iso_score") or 0.0) + 1e-9:
                by_niche[nk] = e
                new_niche_wins += 1
        # Merge operator bandit deltas (avoid double-counting resumed master totals)
        ib = data.get("operator_bandit")
        if isinstance(ib, dict):
            for op, st in ib.items():
                if isinstance(st, dict) and isinstance(bandit.get(op), dict):
                    base_st = base_bandit.get(op) or {}
                    for k_num in ("trials", "wins"):
                        if k_num in st:
                            delta = max(0, st.get(k_num, 0) - base_st.get(k_num, 0))
                            bandit[op][k_num] = bandit[op].get(k_num, 0) + delta
                elif isinstance(st, dict) and op not in bandit:
                    bandit[op] = dict(st)

    merged_elites = sorted(by_niche.values(), key=lambda e: float(e.get("iso_score") or 0.0), reverse=True)
    cycle_count = int(master.get("cycle_count") or 0) + 1
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()

    best_by_domain: dict[str, float] = {}
    for e in merged_elites:
        dom = str(e.get("domain") or "")
        sc = float(e.get("iso_score") or 0.0)
        if dom and sc > best_by_domain.get(dom, -1.0):
            best_by_domain[dom] = round(sc, 4)

    updated = {
        **master,
        "schema": master.get("schema") or "axon.archevolve.archive/1",
        "device": "fleet_turbo",
        "mode": "all",
        "evaluated": total_evaluated or len(merged_elites),
        "stage0_passed": total_s0 or len(merged_elites),
        "cycle_count": cycle_count,
        "new_niche_wins": new_niche_wins,
        "generated_utc": now_utc,
        "map_elites": {
            "schema": (master.get("map_elites") or {}).get("schema") or "axon.archevolve.map_elites/1",
            "n_elites": len(merged_elites),
            "elites": merged_elites,
        },
        "operator_bandit": bandit,
        "wrong_acc": 0,
        "mutants_evaluated": total_mutants,
        "cycle_latency_s": round(float(wall_s), 4),
    }

    if write:
        master_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = master_path.parent / f".{master_path.name}.tmp.{os.getpid()}"
        tmp_json.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        os.replace(tmp_json, master_path)

        lb_path = master_path.parent / "ARCHEVOLVE_LEADERBOARD.md"
        tmp_md = master_path.parent / f".{lb_path.name}.tmp.{os.getpid()}"
        tmp_md.write_text(render_leaderboard_md(updated), encoding="utf-8")
        os.replace(tmp_md, lb_path)

        ledger_path = master_path.parent / "archevolve_rsi_ledger.jsonl"
        ledger_row = {
            "schema": "axon.archevolve.cycle/1",
            "ts_utc": now_utc,
            "cycle_count": cycle_count,
            "seed": int(time.time()) % 100000,
            "device": "fleet_turbo",
            "mode": "all",
            "evaluated": total_evaluated,
            "stage0_passed": total_s0,
            "n_elites": len(merged_elites),
            "new_niche_wins": new_niche_wins,
            "best_llm_iso": best_by_domain.get("llm", 0.0),
            "best_world_iso": best_by_domain.get("world", 0.0),
            "best_by_domain": best_by_domain,
            "wall_s": round(float(wall_s), 4),
            "wrong_acc": 0,
            "mutants_evaluated": total_mutants,
            "islands_merged": islands_merged,
        }
        with open(ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(ledger_row) + "\n")

    return {
        "ok": True,
        "wrong_acc": 0,
        "cycle_count": cycle_count,
        "islands_merged": islands_merged,
        "islands_rejected": islands_rejected,
        "elites_before": elites_before,
        "elites_after": len(merged_elites),
        "new_niche_wins": new_niche_wins,
        "mutants_evaluated": total_mutants,
    }


def run_local_worker(
    worker_id: str,
    gpu_index: int,
    domains: list[str],
    master_archive: Path,
    work_dir: Path,
    *,
    budget_per_domain: int = 64,
    generations: int = 6,
    min_free_mib: int = 10240,
    timeout_per_domain_s: int = 420,
    candidate_dir: Path | None = None,
) -> list[Path]:
    """Run assigned domain shards sequentially inside a local GPU worker (CUDA_VISIBLE_DEVICES isolated)."""
    out_paths: list[Path] = []
    free_mib = _query_local_gpu_free_mib(gpu_index)
    if free_mib < min_free_mib:
        print(f"[{worker_id}] deferred: gpu{gpu_index} free={free_mib} MiB < {min_free_mib} MiB", flush=True)
        return out_paths

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    env["OMP_NUM_THREADS"] = "2"

    for dom in domains:
        if _query_local_gpu_free_mib(gpu_index) < min_free_mib:
            print(f"[{worker_id}] pausing mid-wave on {dom}: gpu{gpu_index} low VRAM", flush=True)
            break
        dom_dir = work_dir / f"{worker_id}_{dom}"
        dom_dir.mkdir(parents=True, exist_ok=True)
        if master_archive.is_file():
            shutil.copy2(master_archive, dom_dir / "ARCHEVOLVE_MAP_ELITES.json")
        cmd = [
            sys.executable, str(ARCHEVOLVE_SCRIPT),
            "--device", "cuda:0",
            "--mode", dom,
            "--generations", str(int(generations)),
            "--budget", str(int(budget_per_domain)),
            "--steps-s1", "30", "--steps-s2", "60",
            "--include-stage3", "--resume",
            "--seed", "0",
            "--out-dir", str(dom_dir),
            "--write", "--json",
        ]
        if candidate_dir is not None and candidate_dir.is_dir():
            cands = sorted(candidate_dir.glob("*.py"), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                cmd.extend(["--candidate-dir", str(candidate_dir)])
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_per_domain_s, check=False)
            island_json = dom_dir / "ARCHEVOLVE_MAP_ELITES.json"
            if proc.returncode == 0 and island_json.is_file():
                out_paths.append(island_json)
        except Exception as exc:
            print(f"[{worker_id}] {dom} fail-open: {type(exc).__name__}: {exc}", flush=True)
    return out_paths


def run_remote_worker(
    host: str,
    worker_id: str,
    domains: list[str],
    master_archive: Path,
    work_dir: Path,
    *,
    python_bin: str = "python3",
    device: str = "cuda:0",
    budget_per_domain: int = 64,
    generations: int = 6,
    min_free_mib: int = 1800,
    max_power_w: float = 320.0,
    cooldown_s: float = 0.0,
    omp_threads: int = 4,
    timeout_per_domain_s: int = 540,
    candidate_dir: Path | None = None,
) -> list[Path]:
    """Sync code + archive to remote node (`megapc-wsl` or `evo`), run domains with PSU/VRAM guard, pull shards back."""
    out_paths: list[Path] = []
    if not domains:
        return out_paths
    remote_root = f"/tmp/archevolve_fleet_{worker_id}"
    ssh_opts = ["-o", "ConnectTimeout=6", "-o", "BatchMode=yes"]

    try:
        r_mk = subprocess.run(["ssh", *ssh_opts, host, f"mkdir -p {remote_root}"], capture_output=True, text=True, timeout=15, check=False)
        if r_mk.returncode != 0:
            print(f"[{worker_id}] host={host} unreachable, skipping", flush=True)
            return out_paths
        sync_files = [str(ARCHEVOLVE_SCRIPT), str(ARCHEVOLVE_DOMAINS)]
        if master_archive.is_file():
            sync_files.append(str(master_archive))
        r_cp = subprocess.run(
            ["scp", "-q", *ssh_opts, *sync_files, f"{host}:{remote_root}/"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if r_cp.returncode != 0:
            print(f"[{worker_id}] scp to {host} failed, skipping", flush=True)
            return out_paths

        # Optionally sync candidates to remote if candidate_dir provided (prioritize llm_synth_*.py)
        synced_cands = False
        if candidate_dir is not None and candidate_dir.is_dir():
            try:
                llm_cands = sorted(candidate_dir.glob("llm_synth_*.py"), key=lambda p: p.stat().st_mtime, reverse=True)
                other_cands = [p for p in sorted(candidate_dir.glob("*.py"), key=lambda p: p.stat().st_mtime, reverse=True) if not p.name.startswith("llm_synth_")]
                cands = (llm_cands + other_cands)[:24]
                if cands:
                    subprocess.run(["ssh", *ssh_opts, host, f"mkdir -p {remote_root}/cands"], capture_output=True, text=True, timeout=10, check=False)
                    r_cp2 = subprocess.run(
                        ["scp", "-q", *ssh_opts, *[str(p) for p in cands], f"{host}:{remote_root}/cands/"],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    if r_cp2.returncode == 0:
                        synced_cands = True
                    else:
                        print(f"[{worker_id}] scp cands to {host} failed (fail-open)", flush=True)
            except Exception as exc:
                print(f"[{worker_id}] cand sync fail-open on {host}: {exc}", flush=True)
    except Exception as exc:
        print(f"[{worker_id}] setup fail-open on {host}: {exc}", flush=True)
        return out_paths

    for idx, dom in enumerate(domains):
        eff_device = device
        if eff_device.startswith("cuda"):
            free_mib, watts = _query_remote_gpu_status(host)
            if free_mib < min_free_mib or watts > max_power_w:
                print(
                    f"[{worker_id}] {host} PSU/VRAM guard triggered on {dom} "
                    f"(free={free_mib} MiB, draw={watts:.0f}W > {max_power_w:.0f}W) -> falling back to cpu",
                    flush=True,
                )
                eff_device = "cpu"
        r_dom = f"{remote_root}/dom_{dom}"
        cand_flag = f" --candidate-dir {remote_root}/cands" if synced_cands else ""
        remote_cmd = (
            f"mkdir -p {r_dom} && "
            f"([ -f {remote_root}/ARCHEVOLVE_MAP_ELITES.json ] && cp {remote_root}/ARCHEVOLVE_MAP_ELITES.json {r_dom}/ || true) && "
            f"OMP_NUM_THREADS={int(omp_threads)} PYTHONPATH={remote_root} nice -n 15 "
            f"{shlex.quote(python_bin)} {remote_root}/archevolve_code.py "
            f"--device {eff_device} --mode {dom} --generations {int(generations)} "
            f"--budget {int(budget_per_domain)} --steps-s1 30 --steps-s2 60 "
            f"--include-stage3 --resume --seed 0 --out-dir {r_dom}{cand_flag} --write --json >/dev/null"
        )
        try:
            proc = subprocess.run(["ssh", *ssh_opts, host, remote_cmd], capture_output=True, text=True, timeout=timeout_per_domain_s, check=False)
            if proc.returncode == 0:
                local_out = work_dir / f"{worker_id}_{dom}_ARCHEVOLVE_MAP_ELITES.json"
                r_pull = subprocess.run(
                    ["scp", "-q", *ssh_opts, f"{host}:{r_dom}/ARCHEVOLVE_MAP_ELITES.json", str(local_out)],
                    capture_output=True, text=True, timeout=20, check=False,
                )
                if r_pull.returncode == 0 and local_out.is_file():
                    out_paths.append(local_out)
        except Exception as exc:
            print(f"[{worker_id}] {host}:{dom} fail-open: {type(exc).__name__}: {exc}", flush=True)

        if cooldown_s > 0.0 and idx + 1 < len(domains):
            time.sleep(float(cooldown_s))

    return out_paths


def run_fleet_waves(
    *,
    master_dir: Path = DEFAULT_MASTER_DIR,
    waves: int = 4,
    budget_per_domain: int = 64,
    generations: int = 6,
    gpu0_workers: int = 3,
    gpu1_workers: int = 3,
    include_5090: bool = False,
    megapc_workers: int = 1,
    megapc_device: str = "cuda:0",
    megapc_cooldown_s: float = 8.0,
    megapc_max_power_w: float = 320.0,
    include_evo: bool = False,
    skip_evo_blackout: bool = False,
    evo_workers: int = 4,
    evo_python: str = DEFAULT_EVO_PYTHON,
    max_wall_s: float = 3600.0,
    until_exhausted: bool = False,
    patience_waves: int = 2,
    min_wins_per_wave: int = 3,
    llm_synth_every: int = 0,
    candidate_dir: Path | None = None,
) -> dict[str, Any]:
    """Run N island-merge waves across all enabled fleet GPUs/nodes, merging after every wave."""
    t_all = time.perf_counter()
    master_archive = Path(master_dir) / "ARCHEVOLVE_MAP_ELITES.json"
    wave_reports: list[dict[str, Any]] = []
    grand_mutants = 0
    grand_wins = 0
    dry_streak = 0
    exhausted = False

    for w in range(1, max(1, int(waves)) + 1):
        if time.perf_counter() - t_all >= max_wall_s or exhausted:
            break
        t_w = time.perf_counter()

        # Optional LLM topology injection before new wave (writes directly into active candidate dir)
        wave_candidate_dir = candidate_dir
        if llm_synth_every > 0 and w > 1 and (w - 1) % int(llm_synth_every) == 0:
            try:
                from archevolve_llm_topology_synth import run_synthesis_batch
                rot_domains = [ALL_30_DOMAINS[(w * 13 + i) % len(ALL_30_DOMAINS)] for i in range(3)]
                synth_out_dir = candidate_dir if candidate_dir is not None else (Path(master_dir) / "archevolve_rem_candidates")
                run_synthesis_batch(rot_domains, n_per_domain=1, model="cereworld", out_dir=synth_out_dir)
                wave_candidate_dir = synth_out_dir
                print(f"[fleet-turbo] wave={w} injected LLM topologies for {rot_domains} into {synth_out_dir}", flush=True)
            except Exception as exc:
                print(f"[fleet-turbo] wave={w} LLM synth fail-open: {type(exc).__name__}: {exc}", flush=True)
        worker_specs: list[dict[str, Any]] = []
        for i in range(max(0, int(gpu0_workers))):
            worker_specs.append({"id": f"gpu0_w{i}", "kind": "local", "gpu_index": 0, "weight": 3, "min_free_mib": 10240})
        for i in range(max(0, int(gpu1_workers))):
            worker_specs.append({"id": f"gpu1_w{i}", "kind": "local", "gpu_index": 1, "weight": 3, "min_free_mib": 16384})
        if include_5090:
            # Hard PSU safety cap: at most 1 GPU worker on MegaPC 5090 with wattage check & cooldown
            for i in range(min(1, max(0, int(megapc_workers)))):
                worker_specs.append({
                    "id": f"megapc5090_w{i}", "kind": "remote", "host": "megapc-wsl",
                    "python_bin": "python3", "device": megapc_device, "weight": 2,
                    "min_free_mib": 1800, "max_power_w": megapc_max_power_w, "cooldown_s": megapc_cooldown_s, "omp_threads": 4,
                })
        if include_evo:
            if skip_evo_blackout or not is_evo_blackout_et():
                for i in range(max(0, int(evo_workers))):
                    worker_specs.append({
                        "id": f"evo_w{i}", "kind": "remote", "host": "evo",
                        "python_bin": evo_python, "device": "cpu", "weight": 1,
                        "min_free_mib": 0, "max_power_w": 999.0, "cooldown_s": 0.0, "omp_threads": 4,
                    })
            else:
                print(f"[fleet-turbo] wave={w} skipping evo (ET blackout active)", flush=True)

        if not worker_specs:
            break

        # Rotate domain order per wave so every node sees diverse domains
        rotated = ALL_30_DOMAINS[(w * 7) % len(ALL_30_DOMAINS) :] + ALL_30_DOMAINS[: (w * 7) % len(ALL_30_DOMAINS)]
        assignments = assign_domains_to_workers(rotated, worker_specs)
        print(
            f"[fleet-turbo] wave={w}/{waves} launching {len(assignments)} workers across {len(rotated)} domains "
            f"(budget={budget_per_domain}/dom, gen={generations})",
            flush=True,
        )

        island_paths: list[Path] = []
        with tempfile.TemporaryDirectory(prefix=f"axon_archevolve_w{w}_") as td:
            work_dir = Path(td)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(assignments)) as pool:
                futs = []
                for spec, doms in assignments:
                    if spec["kind"] == "local":
                        futs.append(pool.submit(
                            run_local_worker, spec["id"], spec["gpu_index"], doms, master_archive, work_dir,
                            budget_per_domain=budget_per_domain, generations=generations,
                            min_free_mib=spec["min_free_mib"],
                            candidate_dir=wave_candidate_dir,
                        ))
                    else:
                        futs.append(pool.submit(
                            run_remote_worker, spec["host"], spec["id"], doms, master_archive, work_dir,
                            python_bin=spec["python_bin"], device=spec["device"],
                            budget_per_domain=budget_per_domain, generations=generations,
                            min_free_mib=spec["min_free_mib"], max_power_w=spec["max_power_w"],
                            cooldown_s=spec["cooldown_s"], omp_threads=spec["omp_threads"],
                            candidate_dir=wave_candidate_dir,
                        ))
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        island_paths.extend(fut.result() or [])
                    except Exception as exc:
                        print(f"[fleet-turbo] worker exception: {exc}", flush=True)

            wave_wall = round(time.perf_counter() - t_w, 2)
            mrep = merge_island_archives(master_archive, island_paths, write=True, wall_s=wave_wall)
            mrep["wave"] = w
            mrep["wall_s"] = wave_wall
            mrep["workers"] = len(assignments)
            wave_reports.append(mrep)
            grand_mutants += int(mrep["mutants_evaluated"])
            grand_wins += int(mrep["new_niche_wins"])

            # Empirical exhaustion stopping check
            if until_exhausted:
                if mrep["elites_after"] <= mrep["elites_before"] and mrep["new_niche_wins"] < min_wins_per_wave:
                    dry_streak += 1
                    if dry_streak >= patience_waves:
                        exhausted = True
                        print(f"[fleet-turbo] EXHAUSTED after wave={w}: dry_streak={dry_streak} >= {patience_waves}", flush=True)
                else:
                    dry_streak = 0

            print(
                f"[fleet-turbo] wave={w} MERGED: islands={mrep['islands_merged']} "
                f"mutants={mrep['mutants_evaluated']} elites={mrep['elites_before']}->{mrep['elites_after']} "
                f"new_wins={mrep['new_niche_wins']} wall={wave_wall}s",
                flush=True,
            )

    return {
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": 0,
        "waves_completed": len(wave_reports),
        "grand_mutants_evaluated": grand_mutants,
        "grand_new_niche_wins": grand_wins,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "exhausted": exhausted,
        "dry_streak": dry_streak,
        "waves": wave_reports,
    }


def run_self_test() -> dict[str, Any]:
    # 1. Domain assignment covers all 30 domains with zero drops or duplicates
    specs = [
        {"id": "gpu0_w0", "weight": 3},
        {"id": "gpu1_w0", "weight": 3},
        {"id": "megapc5090_w0", "weight": 2},
        {"id": "evo_w0", "weight": 1},
    ]
    assigned = assign_domains_to_workers(ALL_30_DOMAINS, specs)
    flat = [d for _, ds in assigned for d in ds]
    assert len(flat) == 30 and set(flat) == set(ALL_30_DOMAINS), (len(flat), len(set(flat)))

    # 2. Evo ET blackout detection (04:30 ET = blackout, 02:30 ET = open)
    t_blackout = dt.datetime(2026, 12, 17, 9, 30, tzinfo=dt.timezone.utc)  # 04:30 EST
    t_open = dt.datetime(2026, 12, 17, 7, 30, tzinfo=dt.timezone.utc)      # 02:30 EST
    assert is_evo_blackout_et(t_blackout) is True
    assert is_evo_blackout_et(t_open) is False

    # 3. Island merge keeps strictly higher iso_score per niche, rejects wrong_acc!=0, writes JSON/MD/ledger
    with tempfile.TemporaryDirectory(prefix="axon_ft_st_") as td:
        p_master = Path(td) / "ARCHEVOLVE_MAP_ELITES.json"
        p_master.write_text(json.dumps({
            "schema": "axon.archevolve.archive/1", "cycle_count": 10, "wrong_acc": 0,
            "map_elites": {"n_elites": 1, "elites": [
                {"name": "seed_a", "domain": "llm", "niche_key": "llm|kv_tiny|spd_fast|cap_low", "iso_score": 10.0, "stage_reached": 2, "kv_bytes_per_token": 128, "metrics": {"tok_per_s": 50000.0}},
            ]},
        }), encoding="utf-8")
        p_isl_ok = Path(td) / "isl_ok.json"
        p_isl_ok.write_text(json.dumps({
            "wrong_acc": 0, "mutants_evaluated": 64, "evaluated": 66, "stage0_passed": 66,
            "map_elites": {"n_elites": 2, "elites": [
                {"name": "mut_a_better", "domain": "llm", "niche_key": "llm|kv_tiny|spd_fast|cap_low", "iso_score": 14.5, "stage_reached": 3, "kv_bytes_per_token": 128, "metrics": {"tok_per_s": 72000.0}},
                {"name": "mut_b_new", "domain": "olm_pde_world", "niche_key": "olm_pde_world|kv_tiny|spd_mid|cap_high", "iso_score": 18.2, "stage_reached": 2, "kv_bytes_per_token": 128, "metrics": {"olm_per_s": 39000.0}},
            ]},
        }), encoding="utf-8")
        p_isl_bad = Path(td) / "isl_bad.json"
        p_isl_bad.write_text(json.dumps({
            "wrong_acc": 1, "mutants_evaluated": 64,
            "map_elites": {"n_elites": 1, "elites": [
                {"name": "poison_999", "domain": "llm", "niche_key": "llm|kv_tiny|spd_fast|cap_low", "iso_score": 999.0, "stage_reached": 3},
            ]},
        }), encoding="utf-8")

        rep = merge_island_archives(p_master, [p_isl_ok, p_isl_bad], write=True, wall_s=12.5)
        assert rep["ok"] is True and rep["wrong_acc"] == 0
        assert rep["islands_merged"] == 1 and rep["islands_rejected"] == 1, rep
        assert rep["elites_before"] == 1 and rep["elites_after"] == 2 and rep["new_niche_wins"] == 2, rep
        merged = json.loads(p_master.read_text(encoding="utf-8"))
        names = {e["name"] for e in merged["map_elites"]["elites"]}
        assert names == {"mut_a_better", "mut_b_new"} and "poison_999" not in names, names
        assert (Path(td) / "ARCHEVOLVE_LEADERBOARD.md").is_file()
        assert (Path(td) / "archevolve_rsi_ledger.jsonl").is_file()

    # 4. Assert new parameters exist on run_fleet_waves
    import inspect
    sig = inspect.signature(run_fleet_waves)
    assert "until_exhausted" in sig.parameters
    assert "patience_waves" in sig.parameters
    assert "min_wins_per_wave" in sig.parameters
    assert "llm_synth_every" in sig.parameters
    assert "candidate_dir" in sig.parameters

    return {
        "ok": True,
        "schema": "axon.archevolve_fleet_turbo.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "domain_assignment_30_complete_zero_dups",
            "evo_et_blackout_window_detection",
            "island_merge_max_iso_wrong_acc_rejection_and_atomic_write",
            "new_params_exist_on_run_fleet_waves",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-GPU + Multi-Node Island-Merge ArchEvolve Fleet Orchestrator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--waves", type=int, default=4)
    ap.add_argument("--budget-per-domain", type=int, default=64)
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--gpu0-workers", type=int, default=3)
    ap.add_argument("--gpu1-workers", type=int, default=3)
    ap.add_argument("--include-5090", action="store_true", help="Include MegaPC RTX 5090 (PSU-safe 1 gentle worker)")
    ap.add_argument("--megapc-workers", type=int, default=1)
    ap.add_argument("--megapc-device", default="cuda:0", choices=("cuda:0", "cpu"))
    ap.add_argument("--megapc-cooldown-s", type=float, default=8.0)
    ap.add_argument("--megapc-max-power-w", type=float, default=320.0)
    ap.add_argument("--include-evo", action="store_true", help="Include evo 32-core node")
    ap.add_argument("--skip-evo-blackout", action="store_true", help="Explicitly skip [03:50, 07:05) ET evo blackout")
    ap.add_argument("--evo-workers", type=int, default=4)
    ap.add_argument("--evo-python", default=DEFAULT_EVO_PYTHON)
    ap.add_argument("--max-wall-s", type=float, default=3600.0)
    ap.add_argument("--master-dir", default=str(DEFAULT_MASTER_DIR))
    ap.add_argument("--until-exhausted", action="store_true", help="Stop early when dry_streak >= patience_waves")
    ap.add_argument("--patience-waves", type=int, default=2, help="Consecutive stagnant waves before exhaustion")
    ap.add_argument("--min-wins-per-wave", type=int, default=3, help="Minimum new niche wins per wave to reset dry_streak")
    ap.add_argument("--llm-synth-every", type=int, default=0, help="Inject LLM topologies every N waves (0=disable)")
    ap.add_argument("--candidate-dir", default=None, help="Optional dir of candidate .py files to pass to archevolve")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    res = run_fleet_waves(
        master_dir=Path(args.master_dir),
        waves=args.waves,
        budget_per_domain=args.budget_per_domain,
        generations=args.generations,
        gpu0_workers=args.gpu0_workers,
        gpu1_workers=args.gpu1_workers,
        include_5090=args.include_5090,
        megapc_workers=args.megapc_workers,
        megapc_device=args.megapc_device,
        megapc_cooldown_s=args.megapc_cooldown_s,
        megapc_max_power_w=args.megapc_max_power_w,
        include_evo=args.include_evo,
        skip_evo_blackout=args.skip_evo_blackout,
        evo_workers=args.evo_workers,
        evo_python=args.evo_python,
        max_wall_s=args.max_wall_s,
        until_exhausted=args.until_exhausted,
        patience_waves=args.patience_waves,
        min_wins_per_wave=args.min_wins_per_wave,
        llm_synth_every=args.llm_synth_every,
        candidate_dir=Path(args.candidate_dir) if args.candidate_dir else None,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
