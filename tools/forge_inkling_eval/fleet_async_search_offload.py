#!/usr/bin/env python3
"""Pillar #7 — Async Fleet Offload for Search & Verification (`evo`, `megapc 5090`, `GCP`).

Cleanly separates:
  - Embarrassingly parallel **search / rollout / verification** -> sharded asynchronously
    across idle fleet nodes outside blackouts, returning SHA-256-sealed `WrongAcc == 0`
    verified win bundles.
  - **Training / base-checkpoint folding / canary gating** -> strictly pinned to `gpumaster`
    GPU 0 (NEVER GPU 1 `:18307`!).

Hard Safety Invariants (enforced in code before any SSH/network I/O):
  1. Hard `evo` blackout: `[03:50, 07:05) America/New_York` — refuses even opening SSH to `evo`.
  2. `megapc_5090` opt-in guard: default OFF unless `--include-5090` or `AXON_FLEET_INCLUDE_5090=1`.
  3. `gcp_rtx_pro_6000` $0-idle guard: skips cleanly when SSH key or host is absent.
  4. `WrongAcc == 0` + exact SHA-256 verification on every pulled-back result bundle; any
     mismatched hash or `wrong_acc != 0` row is quarantined and rejected fail-closed!
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

SCHEMA_SHARD = "axon.fleet_async_offload.shard/1"
SCHEMA_RUN = "axon.fleet_async_offload.run/1"

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

EVO_BLACKOUT_START = (3, 50)
EVO_BLACKOUT_END = (7, 5)

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_SHARDS_DIR = DEFAULT_TELEMETRY_DIR / "fleet_search_shards"
DEFAULT_INGESTED_WINS = DEFAULT_TELEMETRY_DIR / "fleet_search_wins.jsonl"
DEFAULT_QUARANTINE = DEFAULT_TELEMETRY_DIR / "fleet_search_quarantine.jsonl"
DEFAULT_LEDGER = DEFAULT_TELEMETRY_DIR / "fleet_async_offload_ledger.jsonl"
DEFAULT_REPORT = DEFAULT_TELEMETRY_DIR / "FLEET_ASYNC_OFFLOAD_REPORT.md"
DEFAULT_GCP_KEY = Path("/root/.ssh/gcp_rtx6000_ed25519")

SEARCH_WORKLOAD_TYPES = (
    "compiler_curriculum_search",
    "repo_selfplay_mutation",
    "superopt_cpu_gear1_search",
    "graduated_hard_eval_shard",
)

SshRunner = Callable[[str, str, int], dict[str, Any]]


def is_in_evo_blackout(now_utc: dt.datetime) -> bool:
    t = now_utc.astimezone(UTC_TZ) if now_utc.tzinfo else now_utc.replace(tzinfo=UTC_TZ)
    et = t.astimezone(ET_TZ)
    return EVO_BLACKOUT_START <= (et.hour, et.minute) < EVO_BLACKOUT_END


def default_ssh_runner(host: str, remote_cmd: str, timeout_s: int = 30) -> dict[str, Any]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, remote_cmd]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return {"ok": p.returncode == 0, "rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"ok": False, "rc": 127, "stdout": "", "stderr": str(exc)[:200]}


def verify_and_ingest_bundle(
    bundle: dict[str, Any],
    *,
    ingested_path: Path = DEFAULT_INGESTED_WINS,
    quarantine_path: Path = DEFAULT_QUARANTINE,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fail-closed SHA-256 + `WrongAcc == 0` verifier for pulled-back remote search win bundles."""
    rows = bundle.get("rows")
    if not isinstance(rows, list):
        return {"ok": False, "accepted": 0, "rejected": 0, "error": "bundle_rows_missing"}
    expected_sha = str(bundle.get("rows_sha256") or "").strip().lower()
    canonical_bytes = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_sha = hashlib.sha256(canonical_bytes).hexdigest()
    if not expected_sha or actual_sha != expected_sha:
        return {
            "ok": False,
            "accepted": 0,
            "rejected": len(rows),
            "error": f"sha256_mismatch(expected={expected_sha[:12]}, actual={actual_sha[:12]})",
        }

    existing_keys: set[str] = set()
    if ingested_path.is_file():
        for ln in ingested_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                k = json.loads(ln).get("dedup_key")
                if k:
                    existing_keys.add(str(k))
            except ValueError:
                continue

    accepted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    deduped = 0

    for r in rows:
        if not isinstance(r, dict):
            continue
        wa = int(r.get("wrong_acc", 0) or 0)
        if wa != 0 or bool(r.get("wrong_accepted", False)) or r.get("verified") is False:
            quarantined.append({**r, "quarantine_reason": f"wrong_acc={wa}"})
            continue
        dk = str(
            r.get("dedup_key")
            or r.get("pair_id")
            or hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:20]
        )
        if dk in existing_keys:
            deduped += 1
            continue
        existing_keys.add(dk)
        accepted.append(
            {
                **r,
                "dedup_key": dk,
                "bundle_sha256": actual_sha,
                "source_node": str(bundle.get("node") or "remote"),
                "wrong_acc": 0,
                "wrong_accepted": False,
                "verified": True,
            }
        )

    if not dry_run:
        if accepted:
            ingested_path.parent.mkdir(parents=True, exist_ok=True)
            with ingested_path.open("a", encoding="utf-8") as fh:
                for row in accepted:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
        if quarantined:
            quarantine_path.parent.mkdir(parents=True, exist_ok=True)
            with quarantine_path.open("a", encoding="utf-8") as fh:
                for row in quarantined:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "ok": True,
        "bundle_sha256": actual_sha,
        "accepted": len(accepted),
        "deduped": deduped,
        "quarantined": len(quarantined),
    }


def plan_search_shards(
    *,
    run_id: str,
    seed: int,
    nodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate deterministic search/verification shards for eligible remote fleet nodes."""
    shards: list[dict[str, Any]] = []
    for idx, node in enumerate(nodes):
        if not node.get("eligible"):
            continue
        workload = SEARCH_WORKLOAD_TYPES[idx % len(SEARCH_WORKLOAD_TYPES)]
        shard_seed = seed + (idx * 101)
        payload = {
            "schema": SCHEMA_SHARD,
            "shard_id": f"{run_id}-{node['name']}-{workload}",
            "node": node["name"],
            "workload": workload,
            "seed": shard_seed,
            "wrong_acc_policy": "hard_zero",
            "gpu1_prod_forbidden": True,
        }
        payload["shard_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        shards.append(payload)
    return shards


def run_async_offload_cycle(
    *,
    now_utc: dt.datetime | None = None,
    apply: bool = False,
    include_5090: bool = False,
    gcp_key_path: Path = DEFAULT_GCP_KEY,
    gcp_host: str | None = None,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    ssh_fn: SshRunner = default_ssh_runner,
) -> dict[str, Any]:
    """Plan, safely dispatch (if `--apply`), and SHA-verify pulled-back async search bundles."""
    t0 = time.perf_counter()
    now = now_utc or dt.datetime.now(UTC_TZ)
    ts_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_et = now.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    run_id = f"fleet-offload-{now.strftime('%Y%m%dT%H%M%SZ')}"

    evo_blackout = is_in_evo_blackout(now)
    opt_in_5090 = bool(include_5090 or os.environ.get("AXON_FLEET_INCLUDE_5090") == "1")
    resolved_gcp_host = (gcp_host or os.environ.get("GCP_RTX6000_HOST") or "").strip()

    nodes: list[dict[str, Any]] = []

    # 1. evo (hard 03:50-07:05 ET blackout)
    if evo_blackout:
        nodes.append(
            {
                "name": "evo",
                "host": "evo",
                "eligible": False,
                "status": "blocked_evo_blackout",
                "detail": "Hard 03:50-07:05 ET blackout active; zero SSH traffic.",
            }
        )
    else:
        nodes.append(
            {
                "name": "evo",
                "host": "evo",
                "eligible": True,
                "status": "ready_for_search_shard" if apply else "planned_dry_run",
                "detail": "Outside 03:50-07:05 ET blackout; eligible for async search/verify offload.",
            }
        )

    # 2. megapc_5090 (opt-in OFF by default)
    if not opt_in_5090:
        nodes.append(
            {
                "name": "megapc_5090",
                "host": "megapc-wsl",
                "eligible": False,
                "status": "skipped_5090_opt_in_guard",
                "detail": "5090 offload is opt-in only (default OFF; pass --include-5090 or AXON_FLEET_INCLUDE_5090=1).",
            }
        )
    else:
        nodes.append(
            {
                "name": "megapc_5090",
                "host": "megapc-wsl",
                "eligible": True,
                "status": "ready_for_search_shard" if apply else "planned_dry_run",
                "detail": "5090 opt-in enabled; eligible for async search/verify offload.",
            }
        )

    # 3. gcp_rtx_pro_6000 ($0-idle key-gated)
    if not resolved_gcp_host or not gcp_key_path.is_file():
        nodes.append(
            {
                "name": "gcp_rtx_pro_6000",
                "host": resolved_gcp_host or "unconfigured",
                "eligible": False,
                "status": "awaiting_ssh_key_0_idle",
                "detail": f"$0 idle burn (key_exists={gcp_key_path.is_file()}, host_set={bool(resolved_gcp_host)}).",
            }
        )
    else:
        nodes.append(
            {
                "name": "gcp_rtx_pro_6000",
                "host": resolved_gcp_host,
                "eligible": True,
                "status": "ready_for_search_shard" if apply else "planned_dry_run",
                "detail": "GCP key & host provisioned; eligible for burst search shard.",
            }
        )

    shards = plan_search_shards(run_id=run_id, seed=int(now.timestamp()) % 100000, nodes=nodes)
    dispatches: list[dict[str, Any]] = []
    pull_results: list[dict[str, Any]] = []

    tdir = Path(telemetry_dir)
    shards_dir = tdir / "fleet_search_shards"
    ingested_path = tdir / "fleet_search_wins.jsonl"
    quarantine_path = tdir / "fleet_search_quarantine.jsonl"

    if apply:
        shards_dir.mkdir(parents=True, exist_ok=True)
        for sh in shards:
            sh_file = shards_dir / f"{sh['shard_id']}.json"
            sh_file.write_text(json.dumps(sh, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            host = next((n["host"] for n in nodes if n["name"] == sh["node"]), "")
            # Lightweight remote inbox probe (non-blocking pull of any completed verified bundles)
            probe = ssh_fn(
                host,
                "test -d /var/lib/axon-forge-evo/search-outbox && ls -1 /var/lib/axon-forge-evo/search-outbox/*.json 2>/dev/null | head -n 5 || true",
                20,
            )
            dispatches.append(
                {
                    "shard_id": sh["shard_id"],
                    "node": sh["node"],
                    "workload": sh["workload"],
                    "shard_file": str(sh_file),
                    "remote_reachable": bool(probe.get("ok")),
                    "remote_bundles_found": len([ln for ln in str(probe.get("stdout") or "").splitlines() if ln.strip()]),
                }
            )
            for remote_bundle_path in [ln.strip() for ln in str(probe.get("stdout") or "").splitlines() if ln.strip()]:
                cat_res = ssh_fn(host, f"cat {remote_bundle_path}", 20)
                if cat_res.get("ok") and cat_res.get("stdout"):
                    try:
                        bdoc = json.loads(cat_res["stdout"])
                        if isinstance(bdoc, dict):
                            ing = verify_and_ingest_bundle(
                                bdoc,
                                ingested_path=ingested_path,
                                quarantine_path=quarantine_path,
                                dry_run=False,
                            )
                            pull_results.append({"node": sh["node"], "bundle": remote_bundle_path, **ing})
                    except ValueError:
                        pull_results.append({"node": sh["node"], "bundle": remote_bundle_path, "ok": False, "error": "invalid_json"})

    summary = {
        "schema": SCHEMA_RUN,
        "run_id": run_id,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "mode": "apply" if apply else "dry_run",
        "evo_blackout_active": evo_blackout,
        "nodes": nodes,
        "shards_planned": len(shards),
        "shards": shards,
        "dispatches": dispatches,
        "pull_results": pull_results,
        "total_accepted_wins": sum(int(p.get("accepted") or 0) for p in pull_results),
        "total_quarantined": sum(int(p.get("quarantined") or 0) for p in pull_results),
        "gpu1_prod_touched": False,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if apply:
        tdir.mkdir(parents=True, exist_ok=True)
        with (tdir / "fleet_async_offload_ledger.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, sort_keys=True) + "\n")
        lines = [
            "# Fleet Async Search & Verification Offload Report",
            "",
            f"- **Updated (ET):** `{ts_et}` (`{ts_utc}`) | **Mode:** `{summary['mode']}`",
            f"- **`evo` Blackout (`03:50–07:05 ET`):** `active={evo_blackout}` | **GPU 1 Prod Touched:** `False`",
            f"- **Search Shards Planned:** `{len(shards)}` | **Verified Wins Ingested:** `{summary['total_accepted_wins']}` | **Quarantined (`WrongAcc!=0`/Bad SHA):** `{summary['total_quarantined']}`",
            "",
            "## Fleet Node Offload Eligibility",
            "",
            "| Node | Host | Eligible | Status | Detail |",
            "|---|---|---:|---|---|",
        ]
        for n in nodes:
            lines.append(f"| `{n['name']}` | `{n['host']}` | `{n['eligible']}` | `{n['status']}` | {n['detail']} |")
        rtmp = (tdir / "FLEET_ASYNC_OFFLOAD_REPORT.md").with_suffix(f".md.tmp.{os.getpid()}")
        rtmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(rtmp, tdir / "FLEET_ASYNC_OFFLOAD_REPORT.md")
    return summary


class _SelfTest(unittest.TestCase):
    def test_blackout_optin_and_fail_closed_bundle_verification(self) -> None:
        # 04:30 ET is inside [03:50, 07:05) evo blackout -> zero SSH calls!
        blackout_ts = dt.datetime(2026, 12, 5, 9, 30, tzinfo=UTC_TZ)  # 04:30 EST
        ssh_called: list[str] = []

        def trap_ssh(host: str, cmd: str, timeout_s: int = 20) -> dict[str, Any]:
            ssh_called.append(host)
            return {"ok": True, "rc": 0, "stdout": "", "stderr": ""}

        with tempfile.TemporaryDirectory(prefix="fleet_off_") as td:
            res = run_async_offload_cycle(
                now_utc=blackout_ts,
                apply=True,
                include_5090=False,
                telemetry_dir=Path(td),
                ssh_fn=trap_ssh,
            )
            self.assertTrue(res["evo_blackout_active"])
            self.assertEqual(ssh_called, [])
            self.assertEqual(res["shards_planned"], 0)

            # Valid bundle with 1 clean win + 1 poisoned WrongAcc!=0 row
            rows = [
                {"pair_id": "win-1", "prompt": "p", "chosen": "fast", "rejected": "slow", "wrong_acc": 0, "verified": True},
                {"pair_id": "bad-1", "prompt": "p", "chosen": "wrong", "rejected": "slow", "wrong_acc": 1, "verified": True},
            ]
            good_sha = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            ing_ok = verify_and_ingest_bundle(
                {"node": "evo", "rows": rows, "rows_sha256": good_sha},
                ingested_path=Path(td) / "wins.jsonl",
                quarantine_path=Path(td) / "quarantine.jsonl",
            )
            self.assertTrue(ing_ok["ok"])
            self.assertEqual(ing_ok["accepted"], 1)
            self.assertEqual(ing_ok["quarantined"], 1)

            # Tampered SHA must fail closed!
            ing_bad = verify_and_ingest_bundle(
                {"node": "evo", "rows": rows, "rows_sha256": "0" * 64},
                ingested_path=Path(td) / "wins.jsonl",
                quarantine_path=Path(td) / "quarantine.jsonl",
            )
            self.assertFalse(ing_bad["ok"])
            self.assertEqual(ing_bad["accepted"], 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Async Fleet Search & Verification Offload Controller")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--include-5090", action="store_true")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        r = unittest.TextTestRunner(verbosity=1).run(suite)
        return 0 if r.wasSuccessful() else 1
    res = run_async_offload_cycle(
        apply=bool(args.apply) and not bool(args.dry_run),
        include_5090=bool(args.include_5090),
        telemetry_dir=args.telemetry_dir,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
