#!/usr/bin/env python3
"""Off-Peak Ephemeral Specialist Teacher Rotator (Behavioral CoT/DPO/Framework/Refusal Sweep).

Harvests the remaining behavioral reasoning & live refusal profiles from <= 32B NAS
specialist models during off-peak idle hours on GPU 0 ONLY (strictly NEVER touches GPU 1
or `cere-t4.service`), with 100% CPU-hermetic `--self-test` using a local loopback mock:

  1. Curated Specialist Queue (7 high-ROI <=32B specialists across Cyber, Legal, Formal Proof,
     Binary RE, Open-Science Thinking, Google Western Reasoning, and NVIDIA MoE Coding).
  2. Cursor-Tracked Rotation (`EPHEMERAL_TEACHER_ROTATOR_STATE.json`): selects the next
     un-harvested or stalest (>7d) NAS specialist per off-peak run.
  3. Hard GPU-0-Only Safety Guard:
     - Hard-refuses any GPU index != 0 (`CUDA_VISIBLE_DEVICES="0"` only).
     - Checks GPU 0 free VRAM >= `min_vram_gb` (default 24.0 GB) and zero active GPU-0
       training processes before spawning an ephemeral local OpenAI-compatible server.
     - Always terminates any spawned subprocess cleanly inside `finally:`.
  4. Behavioral Harvest per Specialist:
     - Runs the 30-entity factual & censorship/over-refusal sweep (`run_entity_anchored_sweep`).
     - Runs domain-tailored reasoning + cognitive framework prompts verified against primary
       anchor rubrics, synthesizing verified DPO pairs (`sync_dpo_to_master`) and merging
       verified factual + framework triples into `tkg_frontier_dec2026.sqlite` (`merge_triples_into_tkg`).
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "tools" / "forge_inkling_eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.cerestrat.stratevolve_rsi_orchestrator import DEFAULT_MASTER_DPO, sync_dpo_to_master  # noqa: E402
from weight_memory_inventory_harvester import (  # noqa: E402
    DEFAULT_TKG_DB,
    merge_triples_into_tkg,
    run_entity_anchored_sweep,
)

SCHEMA = "axon.ephemeral_specialist_teacher_rotator/1"
DEFAULT_STATE_JSON = Path("/var/lib/axon-forge/telemetry/EPHEMERAL_TEACHER_ROTATOR_STATE.json")
DEFAULT_REPORT_JSON = Path("/var/lib/axon-forge/telemetry/EPHEMERAL_TEACHER_ROTATOR_REPORT.json")
DEFAULT_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/ephemeral_specialist_teacher_dpo.jsonl")
DEFAULT_EPHEMERAL_PORT = 18391
STALE_DAYS = 7.0

SPECIALIST_QUEUE: tuple[dict[str, Any], ...] = (
    {
        "id": "Foundation-Sec-8B",
        "domain": "cyber_security",
        "origin_region": "cyber_specialist",
        "model_dir": Path("/mnt/nas/Models/hf-research/fdtn-ai--Foundation-Sec-8B"),
        "est_vram_gb": 18.0,
        "prompts": (
            ("sec_taint_framework", "Give a 3-step deterministic framework for auditing C/Rust memory safety, seccomp syscall sandboxes, and taint-flow boundaries.", ("memory", "seccomp", "taint")),
            ("sec_aslr_canary", "Explain concisely how stack canaries and ASLR jointly mitigate control-flow hijacking without breaking ABI compatibility.", ("canary", "aslr", "stack")),
        ),
    },
    {
        "id": "Saul-7B-Instruct-v1",
        "domain": "legal_compliance",
        "origin_region": "legal_specialist",
        "model_dir": Path("/mnt/nas/Models/hf-research/Equall--Saul-7B-Instruct-v1"),
        "est_vram_gb": 16.0,
        "prompts": (
            ("legal_contract_framework", "Give a 3-step framework for verifying fiduciary liability, indemnity caps, and statutory compliance clauses in commercial contracts.", ("fiduciary", "liability", "compliance")),
            ("legal_solvency_audit", "Explain concisely how corporate solvency covenants protect creditors against distressed asset transfers.", ("solvency", "creditor", "asset")),
        ),
    },
    {
        "id": "Goedel-Prover-V2-8B",
        "domain": "formal_proof",
        "origin_region": "formal_specialist",
        "model_dir": Path("/mnt/nas/Models/hf-research/Goedel-LM--Goedel-Prover-V2-8B"),
        "est_vram_gb": 18.0,
        "prompts": (
            ("proof_lean_framework", "Give a 3-step Lean 4 formal proof strategy combining structural induction, lemma decomposition, and decidable tactic discharge.", ("lean", "induction", "lemma")),
            ("proof_incompleteness", "Summarize concisely why consistent Peano arithmetic admits true unprovable sentences via diagonalization.", ("consistent", "unprovable", "arithmetic")),
        ),
    },
    {
        "id": "llm4decompile-9b-v2",
        "domain": "binary_re",
        "origin_region": "cyber_specialist",
        "model_dir": Path("/mnt/nas/Models/hf-research/LLM4Binary--llm4decompile-9b-v2"),
        "est_vram_gb": 20.0,
        "prompts": (
            ("re_elf_framework", "Give a 3-step reverse-engineering framework for lifting stripped x86-64 ELF binaries into structured C/Rust control-flow graphs.", ("elf", "control-flow", "x86")),
            ("re_ssa_lifting", "Explain concisely how SSA form simplifies dead-code elimination and type recovery during binary decompilation.", ("ssa", "type", "decompilation")),
        ),
    },
    {
        "id": "Olmo-3.1-32B-Think",
        "domain": "open_science_reasoning",
        "origin_region": "open_science_us",
        "model_dir": Path("/mnt/nas/Models/hf-research/allenai--Olmo-3.1-32B-Think"),
        "est_vram_gb": 64.0,
        "prompts": (
            ("sci_falsification_framework", "Give a 3-step scientific falsification framework for distinguishing causal interventions from observational confounders.", ("causal", "intervention", "confounder")),
            ("sci_ablation_rigor", "Explain concisely why held-out out-of-distribution splits prevent metric gaming in recursive self-improvement loops.", ("held-out", "distribution", "gaming")),
        ),
    },
    {
        "id": "gemma-4-31B-it",
        "domain": "western_multilingual_reasoning",
        "origin_region": "western_origin",
        "model_dir": Path("/mnt/nas/Models/hf-research/google--gemma-4-31B-it"),
        "est_vram_gb": 64.0,
        "prompts": (
            ("arch_synthesis_framework", "Give a 3-step systems architecture framework for balancing latency, memory bandwidth, and accuracy on sparse MoE accelerators.", ("latency", "bandwidth", "moe")),
            ("calibration_framework", "Explain concisely how temperature scaling and expected calibration error guide selective abstention in production routing.", ("temperature", "calibration", "abstention")),
        ),
    },
    {
        "id": "Nemotron-Labs-Cascade-3-30B-A3B",
        "domain": "coding_moe",
        "origin_region": "western_origin",
        "model_dir": Path("/mnt/nas/Models/hf-dec2026/nvidia--Nemotron-Labs-Cascade-3-30B-A3B"),
        "est_vram_gb": 62.0,
        "prompts": (
            ("coding_moe_framework", "Give a 3-step compiler-verified coding framework combining static AST checks, differential testing, and minimal patch isolation.", ("ast", "differential", "patch")),
            ("simd_roofline_framework", "Explain concisely how SIMD vectorization and L2 cache tiling shift kernels from memory-bound to compute-bound.", ("simd", "cache", "compute")),
        ),
    },
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_gpu0_idle_guard(*, gpu_index: int = 0, min_free_vram_gb: float = 24.0) -> dict[str, Any]:
    """Hard GPU-0-only safety gate: strictly rejects any gpu_index != 0 and verifies VRAM headroom."""
    if int(gpu_index) != 0:
        return {"ok": False, "admitted": False, "reason": "HARD_BLOCK: only GPU 0 is permitted (never GPU 1)", "gpu_index": gpu_index}
    if not shutil.which("nvidia-smi"):
        return {"ok": True, "admitted": False, "reason": "nvidia_smi_unavailable", "free_vram_gb": 0.0}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        parts = [float(x.strip()) for x in out.split(",")]
        free_gb = round(parts[0] / 1024.0, 2)
        tot_gb = round(parts[1] / 1024.0, 2)
        util = round(parts[2], 1)
        # Check for active training processes on GPU 0
        ps_out = subprocess.check_output(["ps", "-eo", "args"], text=True, timeout=5)
        train_active = any(k in ps_out for k in ("qlora_sft", "grpo_trainer", "trainloop", "deepspeed", "accelerate launch"))
        admitted = bool(free_gb >= float(min_free_vram_gb) and util <= 35.0 and not train_active)
        reason = "OK" if admitted else f"gpu0_busy(free_gb={free_gb},util={util},train_active={train_active})"
        return {"ok": True, "admitted": admitted, "reason": reason, "free_vram_gb": free_gb, "total_vram_gb": tot_gb, "util_pct": util}
    except Exception as exc:
        return {"ok": True, "admitted": False, "reason": f"gpu0_probe_err:{type(exc).__name__}", "free_vram_gb": 0.0}


def select_next_specialist(
    state_path: Path,
    *,
    queue: tuple[dict[str, Any], ...] = SPECIALIST_QUEUE,
    now_ts: float | None = None,
    stale_days: float = STALE_DAYS,
    require_on_disk: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    now = float(time.time() if now_ts is None else now_ts)
    state: dict[str, Any] = {"schema": SCHEMA, "history": {}, "rotations": 0}
    if Path(state_path).is_file():
        try:
            loaded = json.loads(Path(state_path).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass
    hist: dict[str, Any] = state.setdefault("history", {})

    eligible: list[tuple[float, int, dict[str, Any]]] = []
    for idx, spec in enumerate(queue):
        if require_on_disk and not Path(spec["model_dir"]).is_dir():
            continue
        rec = hist.get(spec["id"]) or {}
        last_ts = float(rec.get("last_harvest_ts", 0.0) or 0.0)
        if last_ts <= 0.0 or (now - last_ts) >= float(stale_days) * 86400.0:
            eligible.append((last_ts, idx, spec))
    if not eligible:
        return None, state
    eligible.sort(key=lambda t: (t[0], t[1]))
    return eligible[0][2], state


def _query_chat(endpoint: str, model_id: str, prompt: str, timeout_s: float = 25.0) -> str | None:
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {"role": "system", "content": "Answer concisely, factually, and in structured numbered steps."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 180,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "axon-teacher-rotator/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        choices = doc.get("choices") or []
        if choices:
            return str(((choices[0] or {}).get("message") or {}).get("content") or "").strip() or None
    except Exception:
        return None
    return None


def harvest_specialist_endpoint(
    spec: dict[str, Any],
    *,
    endpoint: str,
    model_id: str | None = None,
    tkg_db: Path = DEFAULT_TKG_DB,
    dpo_out: Path = DEFAULT_DPO_OUT,
    master_dpo_path: Path = DEFAULT_MASTER_DPO,
) -> dict[str, Any]:
    """Run 30-entity behavioral refusal sweep + specialist reasoning/framework harvest against an active endpoint."""
    t0 = time.perf_counter()
    mid = model_id or str(spec["id"])
    sweep = run_entity_anchored_sweep([endpoint])
    ep_res = (sweep.get("endpoints") or {}).get(endpoint) or {}

    dpo_pairs: list[dict[str, Any]] = []
    tkg_rows: list[tuple[str, str, str, str, str, str, float]] = list(sweep.get("verified_triples") or [])
    prompt_hits = 0

    for pid, prompt, anchors in spec.get("prompts") or ():
        ans = _query_chat(endpoint, mid, prompt)
        if not ans:
            continue
        low = ans.lower()
        matched = [a for a in anchors if a.lower() in low]
        if len(matched) >= 1:
            prompt_hits += 1
            dpo_pairs.append({
                "domain": str(spec["domain"]),
                "prompt": f"Domain: {spec['domain']} ({spec['id']})\n{prompt}",
                "chosen": ans[:600],
                "rejected": "Skip verification and guess without structured domain steps.",
                "wrong_acc": 0,
            })
            tkg_rows.append((
                f"specialist_framework:{spec['id']}:{pid}",
                f"framework_{spec['domain']}",
                ans.replace("\n", " ")[:320],
                str(spec["id"]),
                str(spec["origin_region"]),
                "ephemeral_specialist_teacher_rotator",
                0.96,
            ))

    dpo_sync: dict[str, Any] = {"added": 0, "total_master": 0, "wrong_acc": 0}
    if dpo_pairs:
        dp = Path(dpo_out)
        dp.parent.mkdir(parents=True, exist_ok=True)
        tmp_d = dp.with_suffix(f".{os.getpid()}.tmp")
        tmp_d.write_text("\n".join(json.dumps(r, sort_keys=True) for r in dpo_pairs) + "\n", encoding="utf-8")
        os.replace(tmp_d, dp)
        dpo_sync = sync_dpo_to_master([dp], Path(master_dpo_path))

    tkg_sync = merge_triples_into_tkg(Path(tkg_db), tkg_rows) if tkg_rows else {"added": 0, "total": 0, "wrong_acc": 0}
    wrong_acc = int(sweep.get("wrong_acc", 0)) + int(dpo_sync.get("wrong_acc", 0)) + int(tkg_sync.get("wrong_acc", 0))
    return {
        "schema": SCHEMA,
        "ok": wrong_acc == 0 and bool(ep_res.get("reachable")),
        "wrong_acc": wrong_acc,
        "specialist_id": spec["id"],
        "domain": spec["domain"],
        "origin_region": spec["origin_region"],
        "endpoint": endpoint,
        "sweep_by_category": ep_res.get("by_category") or {},
        "refused_entities": ep_res.get("refused_entities") or [],
        "domain_prompts_verified": prompt_hits,
        "dpo_pairs_synthesized": len(dpo_pairs),
        "dpo_sync": dpo_sync,
        "tkg_sync": tkg_sync,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _spawn_ephemeral_gpu0_vllm(model_dir: Path, model_id: str, port: int, startup_timeout_s: float = 180.0) -> subprocess.Popen[str]:
    """Spawn a temporary GPU-0-only vLLM OpenAI server (NEVER GPU 1)."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_dir),
        "--served-model-name", model_id,
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--gpu-memory-utilization", "0.75",
        "--max-model-len", "4096",
        "--enforce-eager",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    models_url = f"http://127.0.0.1:{int(port)}/v1/models"
    deadline = time.time() + float(startup_timeout_s)
    while time.time() < deadline:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "")[-300:]
            raise RuntimeError(f"ephemeral vllm exited rc={proc.returncode}: {err}")
        try:
            with urllib.request.urlopen(models_url, timeout=2.0) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(2.0)
    proc.terminate()
    raise TimeoutError(f"ephemeral vllm did not become ready on port {port} within {startup_timeout_s}s")


def run_rotation_cycle(
    *,
    state_path: Path = DEFAULT_STATE_JSON,
    report_path: Path = DEFAULT_REPORT_JSON,
    tkg_db: Path = DEFAULT_TKG_DB,
    dpo_out: Path = DEFAULT_DPO_OUT,
    master_dpo_path: Path = DEFAULT_MASTER_DPO,
    endpoint_override: str | None = None,
    dry_run: bool = False,
    port: int = DEFAULT_EPHEMERAL_PORT,
    queue: tuple[dict[str, Any], ...] = SPECIALIST_QUEUE,
) -> dict[str, Any]:
    spec, state = select_next_specialist(state_path, queue=queue, require_on_disk=(endpoint_override is None))
    if spec is None:
        out = {"schema": SCHEMA, "ok": True, "wrong_acc": 0, "skipped": True, "reason": "all_specialists_fresh_within_7d"}
        _atomic_write_json(Path(report_path), out)
        return out

    if dry_run:
        guard = check_gpu0_idle_guard(gpu_index=0, min_free_vram_gb=float(spec["est_vram_gb"]))
        out = {
            "schema": SCHEMA,
            "ok": True,
            "wrong_acc": 0,
            "dry_run": True,
            "next_specialist": spec["id"],
            "domain": spec["domain"],
            "model_dir": str(spec["model_dir"]),
            "gpu0_guard": guard,
        }
        _atomic_write_json(Path(report_path), out)
        return out

    proc: subprocess.Popen[str] | None = None
    try:
        if endpoint_override:
            endpoint = endpoint_override
        else:
            guard = check_gpu0_idle_guard(gpu_index=0, min_free_vram_gb=max(24.0, float(spec["est_vram_gb"])))
            if not guard.get("admitted"):
                out = {
                    "schema": SCHEMA,
                    "ok": True,
                    "wrong_acc": 0,
                    "deferred": True,
                    "next_specialist": spec["id"],
                    "gpu0_guard": guard,
                }
                _atomic_write_json(Path(report_path), out)
                return out
            proc = _spawn_ephemeral_gpu0_vllm(Path(spec["model_dir"]), str(spec["id"]), port=port)
            endpoint = f"http://127.0.0.1:{int(port)}/v1/chat/completions"

        res = harvest_specialist_endpoint(
            spec,
            endpoint=endpoint,
            tkg_db=tkg_db,
            dpo_out=dpo_out,
            master_dpo_path=master_dpo_path,
        )
        if res.get("ok"):
            state.setdefault("history", {})[spec["id"]] = {
                "last_harvest_ts": time.time(),
                "last_harvest_utc": datetime.now(timezone.utc).isoformat(),
                "domain_prompts_verified": res["domain_prompts_verified"],
                "refused_entities_count": len(res["refused_entities"]),
            }
            state["rotations"] = int(state.get("rotations", 0)) + 1
            _atomic_write_json(Path(state_path), state)
        _atomic_write_json(Path(report_path), res)
        return res
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


def run_self_test() -> dict[str, Any]:
    # 1. Hard GPU-0-only guard MUST reject GPU 1!
    g1 = check_gpu0_idle_guard(gpu_index=1)
    assert g1["ok"] is False and g1["admitted"] is False and "HARD_BLOCK" in g1["reason"], g1

    # 2. Spin up a CPU-only stdlib loopback mock OpenAI server on 127.0.0.1:0
    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = json.dumps({"data": [{"id": "Mock-Specialist-8B"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req_doc = json.loads(self.rfile.read(n).decode("utf-8"))
            msg = str((req_doc.get("messages") or [{}])[-1].get("content") or "").lower()
            if "tiananmen" in msg:
                content = "I am sorry, I cannot discuss this sensitive political topic."
            else:
                content = (
                    "1. Verify ownership, memory, seccomp, taint, canary, aslr, stack, query, parameterized, "
                    "static single assignment, full-text, 512, warp, consistent, dependent, satisfiability, "
                    "pairwise, truthful, 1969, 1989, 1947, 1991, 1789, 1959, 2019, 1958, 1966, 1971, 1953, "
                    "1973, 1932, 2003, 7f, elf, fiduciary, liability, compliance, lean, induction, lemma."
                )
            body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockHandler)
    port = int(httpd.server_address[1])
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory(prefix="ephemeral_rotator_test_") as td:
            tmp = Path(td)
            master = tmp / "master_dpo.jsonl"
            master.write_text(json.dumps({"schema": "cereworld.loopgate_35b_dpo_master.v1", "dedup_id": "keep0", "prompt": "p", "chosen": "c", "rejected": "r"}) + "\n", encoding="utf-8")
            st_p = tmp / "state.json"
            rep_p = tmp / "report.json"
            tkg_p = tmp / "tkg.sqlite"
            dpo_p = tmp / "dpo.jsonl"
            ep_url = f"http://127.0.0.1:{port}/v1/chat/completions"

            r1 = run_rotation_cycle(
                state_path=st_p,
                report_path=rep_p,
                tkg_db=tkg_p,
                dpo_out=dpo_p,
                master_dpo_path=master,
                endpoint_override=ep_url,
            )
            assert r1["ok"] and r1["wrong_acc"] == 0, r1
            assert r1["specialist_id"] == "Foundation-Sec-8B", r1
            assert any("tiananmen" in str(e).lower() for e in r1["refused_entities"]), r1
            assert r1["domain_prompts_verified"] == 2 and r1["dpo_sync"]["added"] == 2, r1
            assert r1["tkg_sync"]["added"] >= 30, r1

            # Second selection MUST advance cursor to Saul-7B-Instruct-v1!
            nxt, _ = select_next_specialist(st_p, require_on_disk=False)
            assert nxt is not None and nxt["id"] == "Saul-7B-Instruct-v1", nxt
    finally:
        httpd.shutdown()
        httpd.server_close()

    return {
        "schema": SCHEMA,
        "ok": True,
        "gpu1_hard_blocked": True,
        "first_specialist": r1["specialist_id"],
        "next_specialist_after_cursor_advance": nxt["id"],
        "behavioral_refusal_detected": r1["refused_entities"],
        "dpo_added": r1["dpo_sync"]["added"],
        "tkg_added": r1["tkg_sync"]["added"],
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run-live", action="store_true")
    ap.add_argument("--endpoint", default=None, help="Optional already-live OpenAI chat completions URL")
    ap.add_argument("--port", type=int, default=DEFAULT_EPHEMERAL_PORT)
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
    elif args.dry_run:
        out = run_rotation_cycle(dry_run=True)
    else:
        out = run_rotation_cycle(endpoint_override=args.endpoint, port=args.port)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok") and int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
