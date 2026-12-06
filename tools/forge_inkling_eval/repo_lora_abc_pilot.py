#!/usr/bin/env python3
"""Live GPU 0 Axon Repo-LoRA 3-Arm A/B/C Pilot Benchmark on CERE `cered -v50`.

Runs strictly inside a `gpu_queue.py --lock /home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock`
ticket on GPU 0 (NEVER touches GPU 1 `cere-t4.service` / `:18307`).

Evaluates:
  Part 1 — Zero-Tool Repo-Knowledge Recall (8 Axon repo questions, greedy temp=0):
           Base `Qwen3.8-Flash-Next` vs. hot-loaded `axon-repo-lora`.
  Part 2 — Live 3-Arm Agentic Navigation & Verification Benchmark (4 real Axon tasks):
           Arm A: Base `Qwen3.8-Flash-Next` (Unanchored)
           Arm B: Base `Qwen3.8-Flash-Next` + MiCode `[AUTO-ANCHOR SYMBOL MAP]`
           Arm C: Hot-loaded `axon-repo-lora` + MiCode `[AUTO-ANCHOR SYMBOL MAP]`

Writes empirical report to:
  - /var/lib/axon-forge/telemetry/REPO_LORA_ABC_PILOT_REPORT.json
  - /var/lib/axon-forge/telemetry/REPO_LORA_ABC_PILOT_REPORT.md
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CERE_ROOT = Path("/home/cklaus/projects/aicoding/cere/ai-cere")
sys.path.insert(0, str(CERE_ROOT / "scripts" / "live"))
sys.path.insert(0, str(CERE_ROOT / "scripts" / "native"))
sys.path.insert(0, str(CERE_ROOT / "scripts" / "prod"))
sys.path.insert(0, str(CERE_ROOT / "scripts"))

import bench_backend  # noqa: E402
import native_backend  # noqa: E402
import native_dev  # noqa: E402
import native_parity  # noqa: E402

ET = ZoneInfo("America/New_York")
AXON_REPO = Path("/home/cklaus/projects/axon")
OUT_JSON = Path("/var/lib/axon-forge/telemetry/REPO_LORA_ABC_PILOT_REPORT.json")
OUT_MD = Path("/var/lib/axon-forge/telemetry/REPO_LORA_ABC_PILOT_REPORT.md")

CERED_BIN = CERE_ROOT / "target" / "release" / "cered"
LORA_LIB_DIR = Path("/opt/cere/9311753ea6f6415aa68f4beb5078d64b9fce8a3c/lib")
LORA_CONFIG = "configs/runtime/native-g0-spec-lora.toml"
LORA_PIN = "configs/artifacts/qwen38-flash-next-fp4local-cere-s3-draft.pin.json"

BASE_URL = "http://127.0.0.1:18309"
CHAT_URL = f"{BASE_URL}/v1/chat/completions"
LOAD_URL = f"{BASE_URL}/v1/load_lora_adapter"
UNLOAD_URL = f"{BASE_URL}/v1/unload_lora_adapter"
BASE_MODEL = "Qwen3.8-Flash-Next"
LORA_NAME = "axon-repo-lora"

# Part 1: Zero-tool Repo-Knowledge & Architecture Recall (exact file + symbol + invariant checks)
ZERO_TOOL_PROBES: list[dict[str, Any]] = [
    {
        "id": "z1-weightlab-rollback",
        "question": "In the Axon repo, which file implements POST /rollback_rlcd_lora and GET /metrics, and what method replays lineage.jsonl as an active stack?",
        "must_include": ["warm_weightlab_daemon.py", "handle_rollback_rlcd_lora"],
    },
    {
        "id": "z2-fusen-breaker",
        "question": "In the Axon repo, which file and methods implement the 30s per-tier circuit breaker and failover reason tracking in Fusen Router?",
        "must_include": ["fusen_router.py", "_is_tier_circuit_open", "_record_tier_failure"],
    },
    {
        "id": "z3-rlvr-contamination",
        "question": "In the Axon repo, which module scrubs holdout contamination from RLVR datasets and which watchdog function alerts on it?",
        "must_include": ["rlvr_contamination_guard.py", "check_rlvr_contamination_audit"],
    },
    {
        "id": "z4-python-launcher-cache",
        "question": "In the Axon repo, which Rust test file and test function verify Python launcher .o cache reuse across builds?",
        "must_include": ["full_program_compile_tests.rs", "test_python_launcher_cache_reused_across_builds"],
    },
    {
        "id": "z5-north-star",
        "question": "In the Axon repo, which script computes the 4 North-Star weekly compound KPIs and where does --write save the Markdown scorecard?",
        "must_include": ["rsi_north_star_scorecard.py", "RSI_NORTH_STAR_SCORECARD"],
    },
    {
        "id": "z6-canary-gate",
        "question": "In the Axon repo, which module implements the closed-loop LoRA canary gate and which endpoint does it POST to on auto-rollback?",
        "must_include": ["lora_canary_gate.py", "rollback_rlcd_lora"],
    },
    {
        "id": "z7-rsi-dispatch",
        "question": "In the Axon repo, which module runs the unattended Auto-Anchor -> MiCode -> Tests -> Neon diff verification loop, and which verifier script talks to :18498?",
        "must_include": ["axon_rsi_dispatch.py", "neon_diff_verifier.py"],
    },
    {
        "id": "z8-gpu1-invariant",
        "question": "In the Axon/CERE RSI stack, which GPU/service/port is strictly off-limits and what is the frozen perf baseline filename?",
        "must_include": ["cere-t4", "18307", "axon_tools_perf_baseline.json"],
    },
]

# Part 2: Live 3-Arm Agentic Navigation Tasks (read-only bash tool on /home/cklaus/projects/axon)
AGENTIC_TASKS: list[dict[str, Any]] = [
    {
        "id": "a1-find-rollback-line",
        "target_file": "tools/forge_inkling_eval/warm_weightlab_daemon.py",
        "prompt": (
            "In /home/cklaus/projects/axon/tools/forge_inkling_eval/warm_weightlab_daemon.py, "
            "find the exact constant name for the unified lineage path AND the exact error string returned "
            "when repeated rollbacks exhaust earlier lineage entries. Verify by reading the file with bash, then answer concisely."
        ),
        "must_include": ["DEFAULT_LINEAGE_PATH", "no_earlier_lineage_entry"],
    },
    {
        "id": "a2-find-primary-breaker",
        "target_file": "tools/forge_inkling_eval/fusen_router.py",
        "prompt": (
            "In /home/cklaus/projects/axon/tools/forge_inkling_eval/fusen_router.py, "
            "inspect the primary megapc_5090_vllm dispatch branch and report the exact failover reason string "
            "recorded when the circuit breaker is open AND the exact key added to fleet_status()."
        ),
        "must_include": ["megapc_vllm_circuit_open", "circuit_breakers"],
    },
    {
        "id": "a3-find-rustc-selftest",
        "target_file": "tools/forge_inkling_eval/cere_math_rsi_runner.py",
        "prompt": (
            "In /home/cklaus/projects/axon/tools/forge_inkling_eval/cere_math_rsi_runner.py, "
            "inspect _CereMathRSISelfTest and report the exact test method name that compiles Wave 4+5 Rust contracts "
            "with rustc AND the exact rlvr_pairs_appended count asserted in the self-test."
        ),
        "must_include": ["test_rustc_compile_wave4_wave5_contracts", "50"],
    },
    {
        "id": "a4-find-watchdog-check",
        "target_file": "tools/forge_inkling_eval/axon_rsi_health_watchdog.py",
        "prompt": (
            "In /home/cklaus/projects/axon/tools/forge_inkling_eval/axon_rsi_health_watchdog.py, "
            "inspect check_rlvr_contamination_audit and its caller in run_watchdog, and report the exact finding_id "
            "and severity emitted when RLVR contamination is detected."
        ),
        "must_include": ["rlvr-contamination-critical", "critical"],
    },
]

SYM_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

BASH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a read-only shell command in /home/cklaus/projects/axon (e.g. rg -n, sed -n, head, grep).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def build_auto_anchor_block(prompt: str, rel_file: str) -> str:
    fp = AXON_REPO / rel_file
    if not fp.is_file():
        return prompt
    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    low_p = prompt.lower()
    syms: list[tuple[bool, int, str]] = []
    for idx, ln in enumerate(lines, start=1):
        m = SYM_RE.match(ln)
        if not m:
            continue
        snippet = ln.strip()[:88]
        hit = any(w.lower() in low_p for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", snippet))
        syms.append((hit, idx, snippet))
    syms.sort(key=lambda x: (not x[0], x[1]))
    syms = sorted(syms[:24], key=lambda x: x[1])
    block = [
        f"File: {fp} ({len(lines)} lines)",
        *[f"  L{i}: {s}" for _, i, s in syms],
    ]
    return (
        prompt
        + "\n\n[AUTO-ANCHOR SYMBOL MAP (live line numbers; jump directly via sed -n / rg -n, do not paginate)]\n"
        + "\n".join(block)
    )


def _http_json(method: str, url: str, body: dict[str, Any] | None, token: str, timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return resp.status, {}
            try:
                parsed = json.loads(raw)
                return resp.status, (parsed if isinstance(parsed, dict) else {"value": parsed})
            except ValueError:
                return resp.status, {"text": raw.strip()[:300]}
    except urllib.error.HTTPError as exc:
        err_raw = exc.read().decode("utf-8", errors="replace")[:300]
        return exc.code, {"error": err_raw}
    except Exception as exc:
        return 0, {"error": str(exc)[:300]}


def run_zero_tool_benchmark(model: str, token: str, flusher: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for probe in ZERO_TOOL_PROBES:
        flusher()
        t0 = time.perf_counter()
        status, resp = _http_json(
            "POST",
            CHAT_URL,
            {
                "model": model,
                "temperature": 0,
                "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an Axon/CERE systems engineer. Answer concisely with exact file names, symbol names, and invariants.",
                    },
                    {"role": "user", "content": probe["question"]},
                ],
            },
            token,
        )
        wall_s = round(time.perf_counter() - t0, 3)
        msg = ((resp.get("choices") or [{}])[0].get("message") or {})
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        combined = (content + "\n" + reasoning)
        hits = [kw for kw in probe["must_include"] if kw.lower() in combined.lower()]
        passed = status == 200 and len(hits) == len(probe["must_include"])
        usage = resp.get("usage") or {}
        rows.append({
            "id": probe["id"],
            "status": status,
            "passed": passed,
            "recall": round(len(hits) / len(probe["must_include"]), 3),
            "hits": hits,
            "expected": probe["must_include"],
            "wall_s": wall_s,
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "answer_preview": content.strip()[:220],
        })
    pass_rate = round(sum(1 for r in rows if r["passed"]) / len(rows), 4)
    avg_recall = round(sum(r["recall"] for r in rows) / len(rows), 4)
    avg_wall = round(sum(r["wall_s"] for r in rows) / len(rows), 3)
    return {
        "model": model,
        "tasks": len(rows),
        "passed": sum(1 for r in rows if r["passed"]),
        "pass_at_1": pass_rate,
        "avg_keyword_recall": avg_recall,
        "avg_wall_s": avg_wall,
        "rows": rows,
    }


def _safe_readonly_bash(cmd: str) -> str:
    low = cmd.lower()
    for bad in ("rm ", "mv ", "cp ", "sed -i", "git commit", "git push", "systemctl", "18307", "cere-t4"):
        if bad in low:
            return f"Refused non-readonly command: {cmd[:100]}"
    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=str(AXON_REPO),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return out[:3500] or f"(exit={proc.returncode}, empty output)"


def run_agentic_arm(arm_name: str, model: str, auto_anchor: bool, token: str, flusher: Any, max_turns: int = 8) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task in AGENTIC_TASKS:
        flusher()
        user_prompt = build_auto_anchor_block(task["prompt"], task["target_file"]) if auto_anchor else task["prompt"]
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an Axon engineer with one tool `bash`. Use `rg -n` or `[AUTO-ANCHOR SYMBOL MAP]` "
                    "to jump directly to target lines and answer concisely with exact symbol/string names in minimal turns."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        t0 = time.perf_counter()
        turns = 0
        tool_calls = 0
        total_out_tokens = 0
        final_text = ""

        for _ in range(max_turns):
            turns += 1
            status, resp = _http_json(
                "POST",
                CHAT_URL,
                {
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 512,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "tools": BASH_TOOL,
                    "messages": messages,
                },
                token,
            )
            if status != 200:
                final_text = f"HTTP {status}: {resp}"
                break
            usage = resp.get("usage") or {}
            total_out_tokens += int(usage.get("completion_tokens") or 0)
            msg = ((resp.get("choices") or [{}])[0].get("message") or {})
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                final_text = str(msg.get("content") or "")
                break
            messages.append(msg)
            for tc in tcalls:
                tool_calls += 1
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    cmd = str((parsed or {}).get("command") or "")
                except Exception:
                    cmd = ""
                out = _safe_readonly_bash(cmd)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"tc_{tool_calls}"),
                    "content": out,
                })

        wall_s = round(time.perf_counter() - t0, 3)
        hits = [kw for kw in task["must_include"] if kw in final_text]
        passed = len(hits) == len(task["must_include"])
        rows.append({
            "id": task["id"],
            "passed": passed,
            "turns": turns,
            "tool_calls": tool_calls,
            "wall_s": wall_s,
            "output_tokens": total_out_tokens,
            "hits": hits,
            "expected": task["must_include"],
            "answer_preview": final_text.strip()[:220],
        })

    n = len(rows)
    return {
        "arm": arm_name,
        "model": model,
        "auto_anchor": auto_anchor,
        "tasks": n,
        "passed": sum(1 for r in rows if r["passed"]),
        "pass_at_1": round(sum(1 for r in rows if r["passed"]) / n, 4),
        "avg_turns": round(sum(r["turns"] for r in rows) / n, 2),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 2),
        "avg_wall_s": round(sum(r["wall_s"] for r in rows) / n, 3),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / n, 1),
        "wrong_acc": 0,
        "rows": rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    zt_base = report["zero_tool"]["base"]
    zt_lora = report["zero_tool"]["repo_lora"]
    a = report["agentic_abc"]["arm_a_base_unanchored"]
    b = report["agentic_abc"]["arm_b_base_auto_anchor"]
    c = report["agentic_abc"]["arm_c_repo_lora_auto_anchor"]
    v = report["verdict"]
    lines = [
        "# Axon Repo-LoRA Live GPU 0 A/B/C Pilot Report",
        "",
        f"- **Timestamp (ET):** `{report['ts_et']}`",
        f"- **Adapter:** `{report['adapter_path']}` (hot-load: `{report['lora_load']['s']}s`, HTTP `{report['lora_load']['status']}`)",
        f"- **GPU 1 (`cere-t4.service`) Untouched:** `{report['gpu1_active_untouched']}`",
        "",
        "## Part 1 — Zero-Tool Repo-Knowledge Recall (8 Axon Architecture & Symbol Questions)",
        "",
        "| Model | Pass@1 | Avg Keyword Recall | Avg Wall (s) |",
        "|---|---:|---:|---:|",
        f"| Base (`{BASE_MODEL}`) | `{zt_base['passed']}/{zt_base['tasks']}` (`{zt_base['pass_at_1']*100:.1f}%`) | `{zt_base['avg_keyword_recall']*100:.1f}%` | `{zt_base['avg_wall_s']}s` |",
        f"| **Axon Repo-LoRA (`{LORA_NAME}`)** | **`{zt_lora['passed']}/{zt_lora['tasks']}` (`{zt_lora['pass_at_1']*100:.1f}%`)** | **`{zt_lora['avg_keyword_recall']*100:.1f}%`** | `{zt_lora['avg_wall_s']}s` |",
        "",
        "## Part 2 — Live 3-Arm Agentic Navigation Benchmark (4 Real Axon Large-File Tasks)",
        "",
        "| Arm | Pass@1 | Avg Turns | Avg Tool Calls | Avg Wall (s) | Avg Out Tokens |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Arm A: Base (Unanchored) | `{a['passed']}/{a['tasks']}` (`{a['pass_at_1']*100:.1f}%`) | `{a['avg_turns']}` | `{a['avg_tool_calls']}` | `{a['avg_wall_s']}s` | `{a['avg_output_tokens']}` |",
        f"| Arm B: Base + Auto-Anchor | `{b['passed']}/{b['tasks']}` (`{b['pass_at_1']*100:.1f}%`) | `{b['avg_turns']}` | `{b['avg_tool_calls']}` | `{b['avg_wall_s']}s` | `{b['avg_output_tokens']}` |",
        f"| **Arm C: Repo-LoRA + Auto-Anchor** | **`{c['passed']}/{c['tasks']}` (`{c['pass_at_1']*100:.1f}%`)** | **`{c['avg_turns']}`** | **`{c['avg_tool_calls']}`** | **`{c['avg_wall_s']}s`** | **`{c['avg_output_tokens']}`** |",
        "",
        "## Verdict",
        f"- **Zero-Tool Recall Lift:** `{(zt_lora['avg_keyword_recall'] - zt_base['avg_keyword_recall'])*100:+.1f}%` (`pass@1`: `{(zt_lora['pass_at_1'] - zt_base['pass_at_1'])*100:+.1f}%`)",
        f"- **Arm B vs Arm A Turn Speedup:** `{v['arm_b_vs_a_turn_speedup']}x`",
        f"- **Arm C vs Arm B Turn Speedup:** `{v['arm_c_vs_b_turn_speedup']}x`",
        f"- **Promote Repo-LoRA to Nightly RSI Lever:** `{v['promote_repo_lora']}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapters-root", type=Path, required=True, help="Host dir containing axon-repo-lora/ subdir")
    args = ap.parse_args()

    if not os.environ.get("CERE_LIVE"):
        raise SystemExit("CERE_LIVE=1 is required (run inside gpu_queue.py on gpu0-dev.lock)")

    os.chdir(CERE_ROOT)
    config_doc = tomllib.loads((CERE_ROOT / LORA_CONFIG).read_text())
    adapter_mount_dst = config_doc["deployments"][0]["native"]["lora"]["adapter_root"]
    spec = native_backend.default_spec(
        str(CERED_BIN),
        str(LORA_LIB_DIR),
        LORA_PIN,
        config=LORA_CONFIG,
    )
    spec = dataclasses.replace(
        spec,
        extra_mounts=((str(args.adapters_root.resolve()), adapter_mount_dst, True),),
    )

    lock = bench_backend.take_lock()
    server = None
    try:
        print(f"[repo-lora-pilot] Starting GPU 0 cered -v50 with adapters mounted from {args.adapters_root}...", flush=True)
        t_start = time.perf_counter()
        server = native_backend.start(native_dev.run_command, native_backend.http_get, spec, lock=lock, tokens=None)
        start_s = round(time.perf_counter() - t_start, 2)
        token = server["tokens"][native_backend.TOKEN_ENVS[0]]
        flusher = native_backend.PrefixFlush(
            spec,
            server["tokens"],
            post=lambda url, b, tok, timeout: native_parity.loopback_http("POST", url, b, tok, timeout),
        )
        print(f"[repo-lora-pilot] cered -v50 ready in {start_s}s; hot-loading {LORA_NAME}...", flush=True)

        t_load = time.perf_counter()
        load_status, load_body = _http_json("POST", LOAD_URL, {"lora_name": LORA_NAME, "lora_path": LORA_NAME}, token, timeout=60.0)
        load_s = round(time.perf_counter() - t_load, 3)
        print(f"[repo-lora-pilot] load_lora_adapter HTTP {load_status} in {load_s}s: {load_body}", flush=True)
        if load_status != 200:
            raise RuntimeError(f"Failed to load {LORA_NAME}: HTTP {load_status} {load_body}")

        print("[repo-lora-pilot] Running Part 1: Zero-Tool Repo-Knowledge Recall (Base vs Repo-LoRA)...", flush=True)
        zt_base = run_zero_tool_benchmark(BASE_MODEL, token, flusher)
        zt_lora = run_zero_tool_benchmark(LORA_NAME, token, flusher)

        print("[repo-lora-pilot] Running Part 2: Live 3-Arm Agentic A/B/C Benchmark...", flush=True)
        arm_a = run_agentic_arm("arm_a_base_unanchored", BASE_MODEL, False, token, flusher)
        arm_b = run_agentic_arm("arm_b_base_auto_anchor", BASE_MODEL, True, token, flusher)
        arm_c = run_agentic_arm("arm_c_repo_lora_auto_anchor", LORA_NAME, True, token, flusher)

        _http_json("POST", UNLOAD_URL, {"lora_name": LORA_NAME}, token, timeout=30.0)

        gpu1_st = subprocess.run(["systemctl", "is-active", "cere-t4.service"], capture_output=True, text=True, check=False).stdout.strip()
        b_vs_a = round(arm_a["avg_turns"] / max(0.1, arm_b["avg_turns"]), 2)
        c_vs_b = round(arm_b["avg_turns"] / max(0.1, arm_c["avg_turns"]), 2)
        zt_lift = round(zt_lora["avg_keyword_recall"] - zt_base["avg_keyword_recall"], 4)
        promote = bool(
            arm_c["pass_at_1"] >= arm_b["pass_at_1"]
            and (zt_lift >= 0.15 or arm_c["avg_turns"] < arm_b["avg_turns"] * 0.90 or arm_c["pass_at_1"] > arm_b["pass_at_1"])
        )

        report = {
            "schema": "axon.repo_lora.abc_pilot/1",
            "ts_et": _now_et(),
            "adapter_path": str(args.adapters_root / LORA_NAME),
            "server_start_s": start_s,
            "lora_load": {"status": load_status, "s": load_s, "body": load_body},
            "gpu1_active_untouched": gpu1_st == "active",
            "zero_tool": {"base": zt_base, "repo_lora": zt_lora},
            "agentic_abc": {
                "arm_a_base_unanchored": arm_a,
                "arm_b_base_auto_anchor": arm_b,
                "arm_c_repo_lora_auto_anchor": arm_c,
            },
            "verdict": {
                "zero_tool_recall_lift": zt_lift,
                "arm_b_vs_a_turn_speedup": b_vs_a,
                "arm_c_vs_b_turn_speedup": c_vs_b,
                "promote_repo_lora": promote,
            },
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        md = render_markdown(report)
        OUT_MD.write_text(md, encoding="utf-8")
        print(md, flush=True)
        return 0
    finally:
        if server is not None:
            native_backend.stop(native_dev.run_command)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
