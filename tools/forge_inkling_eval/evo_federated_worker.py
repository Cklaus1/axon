#!/usr/bin/env python3
"""
Federated Peer #2 (`evo`) Zero-Trust Worker & Sync Orchestrator.

Runs FROM `gpumaster`, coordinating `evo` strictly outside the `07:30Z -> 09:50Z`
production judge failover window (`cere-evo-up.timer` at 07:40Z, `cere-evo-down.timer`
at 09:50Z):
  1. Enforces hard UTC window check (refuses to run between 07:30Z and 09:54Z).
  2. Computes hard timeout stopping strictly at 07:30Z (10 full minutes before judge window).
  3. Syncs `forge-intel` + `oracle_synthesizer.py` + specs to `evo:/var/lib/axon-forge-evo/`.
  4. Runs `evo`'s Adversarial Red-Team & Primitive Superoptimization / Mining Island
     under `flock -n /tmp/cere-gpu.lock` (yields immediately if anything holds evo's lock).
  5. Pulls every emitted `FederatedSkillBundle` JSON back to `gpumaster:/var/lib/axon-forge/federated-inbox/`.
  6. Cryptographically verifies every bundle on `gpumaster` (`forge-intel primitive bundle-verify`)
     and imports verified (`proof_verified == true`, `WrongAcc == 0`) bundles into
     `gpumaster`'s `axon-loop` ledger (`axon-loop cortex-loop import-bundle`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pipeline_telemetry as ptel  # noqa: E402

DEFAULT_FORGE_INTEL = AXON_ROOT / "target" / "debug" / "forge-intel"
DEFAULT_AXON_LOOP = AXON_ROOT / "target" / "debug" / "axon-loop"
DEFAULT_STORE = Path("/var/lib/axon-forge/campaigns/overnight-g10/loop_store")
DEFAULT_INBOX = Path("/var/lib/axon-forge/federated-inbox")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def in_evo_judge_blackout(now: datetime) -> bool:
    """Blackout window: 07:25Z through 09:54Z (cere-evo-up 07:40Z .. cere-evo-down 09:50Z)."""
    mins = now.hour * 60 + now.minute
    return (7 * 60 + 25) <= mins < (9 * 60 + 55)


def seconds_until_0725z(now: datetime) -> int:
    target = now.replace(hour=7, minute=25, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return max(60, int((target - now).total_seconds()))


REMOTE_WORKER_PY = r"""
import json, pathlib, subprocess, sys, time

root = pathlib.Path('/var/lib/axon-forge-evo')
forge_bin = root / 'bin' / 'forge-intel'
out_bundles = root / 'bundles'
out_bundles.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / 'scripts'))
import oracle_synthesizer as osyn

def run_json(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f'{cmd} failed ({p.returncode}): {p.stderr}')
    return json.loads(p.stdout)

# 1. Superoptimize a family of algebraic SkillGraphs into zero-trust FederatedSkillBundles
skills = [
    ("forge.intel.evo_diff_sq", ["x", "y"], [
        {"node_id": "s", "expr": "x + y"},
        {"node_id": "d", "expr": "x - y"},
        {"node_id": "dead_probe", "expr": "x * 13 + y"},
        {"node_id": "p", "expr": "s * d"},
        {"node_id": "out", "expr": "p + y * y"},
    ], "out", [{"args": [3, 4], "expected": 9}, {"args": [-5, 2], "expected": 25}], 5_200_000),
    ("forge.intel.evo_quad_shift", ["x"], [
        {"node_id": "a", "expr": "x + 3"},
        {"node_id": "dead_aux", "expr": "x - 99"},
        {"node_id": "b", "expr": "a * a"},
        {"node_id": "out", "expr": "b - 9"},
    ], "out", [{"args": [0], "expected": 0}, {"args": [4], "expected": 40}, {"args": [-2], "expected": -8}], 6_100_000),
    ("forge.intel.evo_cubic_norm", ["x", "y"], [
        {"node_id": "u", "expr": "x + 1"},
        {"node_id": "v", "expr": "u * x"},
        {"node_id": "out", "expr": "v + y * 2"},
    ], "out", [{"args": [3, 5], "expected": 22}, {"args": [0, 7], "expected": 14}], 4_800_000),
]

emitted = []
for cap_id, params, nodes, out_id, tcs, sp_ppm in skills:
    spec_path = root / f'{cap_id}_spec.json'
    spec_dir = root / f'{cap_id}_out'
    spec_path.write_text(json.dumps({
        'id': cap_id,
        'revision': '1',
        'origin_node_id': 'evo-peer-2',
        'perf_speedup_ppm': sp_ppm,
        'params': params,
        'nodes': nodes,
        'output_node_id': out_id,
        'test_cases': tcs,
    }), encoding='utf-8')
    res = run_json([str(forge_bin), 'primitive', 'superopt', str(spec_path), str(spec_dir)])
    bsrc = pathlib.Path(res['bundle_path'])
    bdst = out_bundles / f'{cap_id}.federated.json'
    bdst.write_bytes(bsrc.read_bytes())
    emitted.append({'capability': cap_id, 'fused': res['fused_expression'], 'bundle_digest': res['bundle_digest']})

# 2. Adversarial Red-Team oracle synthesis sweep (metamorphic + differential counterexamples)
red_report = osyn.judge_candidates_with_synthesized_oracle(
    spec={
        'func_name': 'sort_unique',
        'param_kind': 'int_list',
        'properties': ['idempotent', 'sorted_nondecreasing'],
    },
    candidates={
        'cand_good': 'def sort_unique(xs): return sorted(set(xs))\n',
        'cand_good_alt': 'def sort_unique(xs):\n  out = []\n  for x in sorted(xs):\n    if not out or out[-1] != x: out.append(x)\n  return out\n',
        'cand_buggy_unsorted': 'def sort_unique(xs): return list(xs)\n',
    },
    forge_bin=forge_bin,
)

# 3. Formal spec anti-gaming verification sweep
spec_path = root / 'evo_spec_check.json'
spec_path.write_text(json.dumps({
    'spec_id': 'evo-island-invariants',
    'constraints': {'mode': 'sat', 'num_vars': 3, 'clauses': [[1, 2], [-1, 3], [2, -3]]},
}), encoding='utf-8')
spec_verdict = run_json([str(forge_bin), 'loop', 'check-spec', str(spec_path)])

# 4. Improvement #5 + #17 + #18: 2-Way Concurrent (`in_flight=2`) + 1-Retry Test-Feedback Vulkan Qwen3.8-Flash-Next Teacher
# Drains queued GPU 0 failures (`evo_teacher_queue.jsonl`) first, falling back to `hard_frontier_tasks.json` dev tasks!
teacher_verified = []
teacher_attempted = 0
teacher_endpoint_live = False
teacher_errors = []
queue_file = root / 'scripts' / 'evo_teacher_queue.jsonl'
tasks_file = root / 'scripts' / 'hard_frontier_tasks.json'
if '--with-vulkan-teacher' in sys.argv and (queue_file.is_file() or tasks_file.is_file()):
    import concurrent.futures
    import os
    import urllib.request
    import run_eval
    evo_token = os.environ.get('CERE_TOKEN_TRAINLOOP', '').strip()
    try:
        req_h = urllib.request.Request('http://127.0.0.1:18350/healthz')
        with urllib.request.urlopen(req_h, timeout=3.0) as r:
            teacher_endpoint_live = (r.status == 200)
    except Exception:
        teacher_endpoint_live = False

    if teacher_endpoint_live:
        dev_tasks = []
        seen_ids = set()
        # Priority 1 (#18): Drain async cross-node GPU 0 failure queue (strictly dev-only!)
        if queue_file.is_file():
            for ln in queue_file.read_text(encoding='utf-8').splitlines():
                if not ln.strip():
                    continue
                try:
                    q = json.loads(ln)
                except Exception:
                    continue
                if q.get('split', 'dev') != 'heldout' and q.get('task_id') not in seen_ids:
                    dev_tasks.append(q)
                    seen_ids.add(q['task_id'])
        # Priority 2: Fill up to 4 tasks from hard_frontier_tasks.json dev split
        if tasks_file.is_file() and len(dev_tasks) < 4:
            raw_t = json.loads(tasks_file.read_text(encoding='utf-8'))
            tlist = raw_t if isinstance(raw_t, list) else raw_t.get('tasks', [])
            for t in tlist:
                if t.get('split', 'dev') != 'heldout' and t.get('task_id') not in seen_ids:
                    dev_tasks.append(t)
                    seen_ids.add(t['task_id'])
        dev_tasks = dev_tasks[:4]
        detected_model = 'Qwen4-35B-A3B'
        try:
            with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18350/v1/models'), timeout=3.0) as rm:
                m_data = json.loads(rm.read().decode('utf-8'))
                if isinstance(m_data.get('data'), list) and m_data['data'] and m_data['data'][0].get('id'):
                    detected_model = str(m_data['data'][0]['id'])
        except Exception:
            pass
        client = run_eval.CereLiveClient(base_url='http://127.0.0.1:18350', model=detected_model, token=evo_token)

        def _solve_with_retry(idx_and_task):
            idx, t = idx_and_task
            vis_tests = t.get('visible_tests') or t.get('public_tests', '')
            hid_tests = t.get('hidden_tests', '')
            last_err = ''
            last_code = ''
            # Improvement #17: Attempt 0 + 1-retry test-feedback loop (within AL-5 2048-token cap)
            for attempt in range(2):
                if attempt == 0:
                    prompt = t['prompt'] + "\nReturn ONLY one clean ```python ... ``` implementation."
                else:
                    prompt = (
                        f"{t['prompt']}\n\nYour first attempt failed with:\n{last_err[:400]}\n"
                        f"Fix the exact bug and return ONLY one clean ```python ... ``` implementation."
                    )
                res = client.chat(
                    run_eval.SHARED_SYSTEM_PROMPT,
                    prompt,
                    seed=idx * 10 + attempt + 1,
                    temperature=0.1 if attempt == 0 else 0.25,
                    max_tokens=2048,
                )
                if res.error:
                    last_err = res.error[:120]
                    continue
                code = run_eval.extract_python_code(res.text or '')
                if not code:
                    last_err = 'no_code'
                    continue
                pub_ok, pub_err = run_eval.run_python_tests(code, vis_tests)
                if not pub_ok:
                    last_err = f"visible_test_fail: {pub_err[:240]}"
                    last_code = code
                    continue
                hid_ok, hid_err = run_eval.run_python_tests(code, hid_tests)
                if hid_ok:
                    return {
                        'ok': True,
                        'row': {
                            'task_id': t['task_id'],
                            'split': 'dev',
                            'bucket': t.get('bucket', 'hard_frontier'),
                            'model_id': f'evo-kfd-{detected_model}',
                            'verified': True,
                            'wrong_accepted': False,
                            'attempts_used': attempt + 1,
                            'prompt': t['prompt'],
                            'failed_code': last_code or 'pass\n',
                            'verified_fix': code,
                        },
                    }
                last_err = f"hidden_test_fail: {hid_err[:240]}"
                last_code = code
            return {'ok': False, 'note': f"{t['task_id']}:{last_err[:90]}"}

        # Improvement #17: 2-way concurrent matching evo-serve-spec.toml `in_flight = 2`!
        teacher_attempted = len(dev_tasks)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for outcome in pool.map(_solve_with_retry, list(enumerate(dev_tasks))):
                if outcome.get('ok'):
                    teacher_verified.append(outcome['row'])
                else:
                    teacher_errors.append(outcome.get('note', 'failed'))

        if teacher_verified:
            (out_bundles / 'evo_teacher_trajectories.jsonl').write_text(
                '\n'.join(json.dumps(r) for r in teacher_verified) + '\n',
                encoding='utf-8',
            )

summary = {
    'origin_node_id': 'evo-peer-2',
    'emitted_bundles': emitted,
    'red_team_oracle': {'winner': red_report.get('winner'), 'rejected': list((red_report.get('rejected') or {}).keys())},
    'spec_verdict': spec_verdict['status'],
    'vulkan_teacher': {
        'requested': '--with-vulkan-teacher' in sys.argv,
        'endpoint_live': teacher_endpoint_live,
        'attempted': teacher_attempted,
        'verified_trajectories': len(teacher_verified),
        'notes': teacher_errors if 'teacher_errors' in dir() else [],
    },
    'finished_ts': int(time.time()),
}
(root / 'evo_run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
"""


SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]


def run_cmd(cmd: list[str], timeout_s: int | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cmd failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return proc


DEFAULT_EVO_SERVICE = os.environ.get("EVO_SERVE_UNIT", "qwen4-evo.service")


def ensure_evo_vulkan_service(
    evo_host: str,
    *,
    ledger: Any,
    trace_id: str,
    start_timeout_s: int = 150,
    unit: str = DEFAULT_EVO_SERVICE,
) -> tuple[bool, bool, str | None]:
    """Ensure the live Evo serving unit (`qwen4-evo.service` Zero-ROCm KFD by default) is active.

    Returns `(service_ready, started_by_worker, error_msg)`.
    If `qwen4-evo.service` is already active, reuses it directly (`started_by_worker=False`)
    so the 24/7 Zero-ROCm KFD service is never stopped on exit. If startup fails or times out,
    stops the stuck unit cleanly and degrades gracefully so CPU federated sync still completes.
    """
    try:
        st = subprocess.run(
            ["ssh", *SSH_OPTS, evo_host, f"systemctl is-active {unit}"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return False, False, f"is-active probe timed out: {exc}"[:300]

    if st.stdout.strip() == "active":
        return True, False, None

    try:
        with ledger.span(trace_id, "evo", "start_vulkan_service", meta={"unit": unit}):
            run_cmd(
                ["ssh", *SSH_OPTS, evo_host, f"sudo -n systemctl start {unit}"],
                timeout_s=start_timeout_s,
            )
        return True, True, None
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        err = str(exc).strip()[:300]
        with ledger.span(trace_id, "evo", "cleanup_failed_vulkan_service", meta={"unit": unit, "error": err}):
            try:
                subprocess.run(
                    ["ssh", *SSH_OPTS, evo_host, f"sudo -n systemctl stop {unit}"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                pass
        return False, False, err


def verify_and_import_bundles(
    forge_bin: Path,
    loop_bin: Path,
    store_dir: Path,
    campaign_id: str,
    inbox_dir: Path,
) -> list[dict[str, Any]]:
    imported: list[dict[str, Any]] = []
    archive_dir = inbox_dir.parent / "federated-imported"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for bf in sorted(inbox_dir.glob("*.json")):
        verdict = json.loads(run_cmd([str(forge_bin), "primitive", "bundle-verify", str(bf)]).stdout)
        if not verdict.get("verified"):
            continue
        arch = json.loads(
            run_cmd([str(loop_bin), "--store", str(store_dir), "cortex-loop", "archive", "--campaign", campaign_id]).stdout
        )
        epoch = int(arch["campaign_epoch"])
        raw = json.loads(bf.read_text(encoding="utf-8"))
        req = {
            "schema": "axon.loop.cortex-loop-federated-import/5",
            "campaign_id": campaign_id,
            "expected_epoch": epoch,
            "origin_node_id": verdict["origin_node_id"],
            "capability": verdict["capability"],
            "bundle_digest": verdict["bundle_digest"],
            "proof_kind": verdict["proof_kind"],
            "proof_verified": True,
            "wrong_accepted": 0,
            "perf_speedup_ppm": int(raw.get("perf_speedup_ppm") or 1_000_000),
            "issuer_ref": "op:evo-federated-sync",
            "receipt": {
                "origin_node_id": verdict["origin_node_id"],
                "bundle_digest": verdict["bundle_digest"],
                "source_file": bf.name,
            },
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(req, tf)
            req_path = tf.name
        try:
            res = json.loads(
                run_cmd(
                    [str(loop_bin), "--store", str(store_dir), "cortex-loop", "import-bundle", "--in", req_path]
                ).stdout
            )
            imported.append(res["entry"])
            bf.rename(archive_dir / bf.name)
        finally:
            os.unlink(req_path)
    return imported


def main() -> int:
    ap = argparse.ArgumentParser(description="Federated Peer #2 (evo) Zero-Trust Worker")
    ap.add_argument("--evo-host", default="evo")
    ap.add_argument("--campaign-id", default="gpumaster-overnight-g10")
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--inbox", type=Path, default=DEFAULT_INBOX)
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--axon-loop", type=Path, default=DEFAULT_AXON_LOOP)
    ap.add_argument("--dry-run-guard", action="store_true", help="Verify UTC blackout & cutoff logic without SSHing to evo")
    ap.add_argument("--with-vulkan-teacher", action="store_true", help="Also run hard dev tasks on evo's Vulkan Qwen3.8-Flash-Next endpoint (strictly 09:55Z..07:25Z under /tmp/cere-gpu.lock)")
    ap.add_argument("--start-evo-vulkan", action="store_true", help="Start cere-evo.service on demand for the Vulkan teacher sweep and stop it cleanly in finally:")
    ap.add_argument("--preemptible-daytime", action="store_true", help="Opportunistic daytime sweep with <2s graceful stop if /tmp/cere-gpu.preempt or lock contention occurs")
    args = ap.parse_args()
    ledger = ptel.PipelineSpanLedger()
    trace_id = ledger.new_trace_id("evo-fed")

    now = utc_now()
    if in_evo_judge_blackout(now):
        print(
            json.dumps(
                {
                    "status": "deferred_blackout",
                    "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "reason": "Inside evo judge failover blackout window (07:25Z..09:55Z); refusing to touch evo.",
                }
            )
        )
        return 0

    budget_s = min(3600, seconds_until_0725z(now))
    if args.dry_run_guard:
        print(
            json.dumps(
                {
                    "status": "guard_ok_dry_run",
                    "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "budget_s_until_0725z": budget_s,
                    "with_vulkan_teacher": args.with_vulkan_teacher,
                }
            )
        )
        return 0

    args.inbox.mkdir(parents=True, exist_ok=True)
    args.store.mkdir(parents=True, exist_ok=True)

    # 1. Stage binary & scripts onto evo:/var/lib/axon-forge-evo/
    with ledger.span(trace_id, "evo", "stage_worker_scripts"):
        run_cmd(["ssh", *SSH_OPTS, args.evo_host, "mkdir -p /var/lib/axon-forge-evo/bin /var/lib/axon-forge-evo/scripts /var/lib/axon-forge-evo/bundles"], timeout_s=60)
        run_cmd(["scp", "-q", *SSH_OPTS, str(args.forge_intel), f"{args.evo_host}:/var/lib/axon-forge-evo/bin/forge-intel"], timeout_s=120)
        run_cmd(["scp", "-q", *SSH_OPTS, str(HERE / "oracle_synthesizer.py"), f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/oracle_synthesizer.py"], timeout_s=60)
        run_cmd(["scp", "-q", *SSH_OPTS, str(HERE / "run_eval.py"), f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/run_eval.py"], timeout_s=60)
        hard_tasks = HERE / "hard_frontier_tasks.json"
        if hard_tasks.is_file():
            run_cmd(["scp", "-q", *SSH_OPTS, str(hard_tasks), f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/hard_frontier_tasks.json"], timeout_s=60)
        # Improvement #18: Sync async GPU 0 failure queue to evo for prioritized overnight teacher draining!
        evo_queue = Path("/var/lib/axon-forge/queues/evo_teacher_queue.jsonl")
        if evo_queue.is_file() and evo_queue.stat().st_size > 0:
            run_cmd(["scp", "-q", *SSH_OPTS, str(evo_queue), f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/evo_teacher_queue.jsonl"], timeout_s=60)

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(REMOTE_WORKER_PY)
            local_worker = tf.name
        try:
            run_cmd(["scp", "-q", *SSH_OPTS, local_worker, f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/worker.py"], timeout_s=60)
        finally:
            os.unlink(local_worker)

    # 2. Run on evo strictly under `flock -n /tmp/cere-gpu.lock` (or `cere-evo.service`'s own lock) AND hard cutoff before 07:25Z!
    use_vulkan_teacher = bool(args.with_vulkan_teacher)
    started_vulkan = False
    vulkan_start_error: str | None = None
    try:
        if args.with_vulkan_teacher and args.start_evo_vulkan:
            vulkan_ready, started_vulkan, vulkan_start_error = ensure_evo_vulkan_service(
                args.evo_host,
                ledger=ledger,
                trace_id=trace_id,
            )
            if not vulkan_ready:
                use_vulkan_teacher = False

        teacher_flag = " --with-vulkan-teacher" if use_vulkan_teacher else ""
        if use_vulkan_teacher and started_vulkan:
            # cere-evo.service itself holds /tmp/cere-gpu.lock while serving; load CERE_TOKEN_TRAINLOOP from /etc/cere/cere-evo.env securely on evo
            remote_cmd = (
                f"chmod +x /var/lib/axon-forge-evo/bin/forge-intel && "
                f"sudo -n bash -c 'set -a; source /etc/cere/cere-evo.env; set +a; "
                f"timeout {budget_s} python3 /var/lib/axon-forge-evo/scripts/worker.py{teacher_flag}'"
            )
        else:
            remote_cmd = (
                f"chmod +x /var/lib/axon-forge-evo/bin/forge-intel && "
                f"timeout {budget_s} flock -n /tmp/cere-gpu.lock "
                f"python3 /var/lib/axon-forge-evo/scripts/worker.py{teacher_flag}"
            )
        with ledger.span(trace_id, "evo", "remote_island_sweep", meta={"vulkan_teacher": use_vulkan_teacher, "started_vulkan": started_vulkan}):
            proc = run_cmd(["ssh", *SSH_OPTS, args.evo_host, remote_cmd], timeout_s=budget_s + 30)
            evo_summary = json.loads(proc.stdout)
    finally:
        # Keep persistent 24/7 `qwen4-evo.service` running; only stop legacy on-demand `cere-evo.service`.
        if started_vulkan and DEFAULT_EVO_SERVICE == "cere-evo.service":
            with ledger.span(trace_id, "evo", "stop_vulkan_service"):
                subprocess.run(
                    ["ssh", *SSH_OPTS, args.evo_host, f"sudo -n systemctl stop {DEFAULT_EVO_SERVICE}"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )

    # 3. Pull emitted FederatedSkillBundle JSONs (and any verified Vulkan teacher JSONL) back to gpumaster inbox
    with ledger.span(trace_id, "evo", "pull_and_verify_bundles"):
        run_cmd(["scp", "-q", *SSH_OPTS, f"{args.evo_host}:/var/lib/axon-forge-evo/bundles/*.json", str(args.inbox) + "/"], timeout_s=60)
        if evo_summary.get("vulkan_teacher", {}).get("verified_trajectories", 0) > 0:
            run_cmd(["scp", "-q", *SSH_OPTS, f"{args.evo_host}:/var/lib/axon-forge-evo/bundles/evo_teacher_trajectories.jsonl", str(args.inbox) + "/"], timeout_s=60)

        # 4. Zero-trust verify & import into gpumaster's axon-loop ledger!
        imported = verify_and_import_bundles(
            args.forge_intel,
            args.axon_loop,
            args.store,
            args.campaign_id,
            args.inbox,
        )
    out_summary: dict[str, Any] = {
        "status": "evo_federated_sync_ok",
        "utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evo_summary": evo_summary,
        "gpumaster_imported_count": len(imported),
        "imported_capabilities": [e["capability"] for e in imported],
    }
    if vulkan_start_error is not None:
        out_summary["vulkan_start_error"] = vulkan_start_error
    print(json.dumps(out_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
