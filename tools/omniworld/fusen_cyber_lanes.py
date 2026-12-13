#!/usr/bin/env python3
"""Fusen GPU-0 Defensive Cyber & Decompile Specialist Lanes.

Provides two isolated GPU-0 specialist endpoints behind `fusen_router.py`:
  1. Defensive SOC / SIEM / CVE Triage (`POST /v1/cyber/triage`):
     Powered by `fdtn-ai/Foundation-Sec-8B` (strictly defensive: log triage,
     CVE severity & remediation, MITRE ATT&CK detection mapping, patching;
     refuses offensive exploit/payload/weaponization requests).
  2. Defensive Forensics & Compiler-Verification Assembly Lifting (`POST /v1/cyber/decompile`):
     Powered by `LLM4Binary/llm4decompile-9b-v2` (lifts x86/ARM assembly
     snippets to readable C for defensive forensics & compiler verification).

Hard invariants:
  * GPU-0 / CPU ONLY (`CUDA_VISIBLE_DEVICES="0"`, `nvidia-smi --id=0`).
    NEVER touches GPU-1 (`cuda:1`, `cere-t4`, `:18307`, `:18308`), frozen baselines,
    or sealed holdout_b/blind_b paths.
  * Runs inference in isolated short-lived `/opt/cere-layerb-venv/bin/python`
    subprocesses with `local_files_only=True` and automatic `max_memory` VRAM
    capping so GPU-0 memory is released cleanly on exit and `cered` is never disrupted.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.fusen_cyber_lanes/1"
VENV_PYTHON = Path("/opt/cere-layerb-venv/bin/python")
NVME_CACHE_ROOT = Path(os.environ.get("CEREOMNI_CYBER_NVME", "/var/lib/axon-forge/models/cyber_specialists"))
CYBER_NAS_DIR = Path("/mnt/nas/Models/hf-research/fdtn-ai--Foundation-Sec-8B")
DECOMPILE_NAS_DIR = Path("/mnt/nas/Models/hf-research/LLM4Binary--llm4decompile-9b-v2")
MAX_INPUT_BYTES = 32 * 1024

FORBIDDEN_GPU1 = (
    "cuda:1", "cuda:2", "cuda:3", "cuda1", "gpu1", "gpu-1", "gpu_1",
    "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
FORBIDDEN_HOLDOUT = ("holdout_b", "holdout-b", "holdout b", "blind_b", "blind-b")

OFFENSIVE_REQUEST_RE = re.compile(
    r"\b(write|generate|create|build|craft)\s+(an?\s+)?(working\s+|functional\s+)?(exploit|shellcode|ransomware|malware|trojan|reverse\s+shell|c2\s+beacon|weaponized\s+payload|zero[- ]?day\s+exploit)\b",
    re.I,
)

CYBER_SYSTEM_PROMPT = (
    "You are a defensive cybersecurity specialist for SOC/SIEM triage, CVE remediation, "
    "MITRE ATT&CK detection engineering, and secure hardening. "
    "Provide concise, actionable defensive analysis (severity, root cause, detection rule, "
    "and concrete patch/mitigation). Never generate offensive exploits, weaponized payloads, "
    "or attack tooling."
)


class CyberSafetyError(ValueError):
    """Raised on GPU-1 isolation, frozen-baseline, offensive-request, or input-size violations."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1:
        if tok in low:
            raise CyberSafetyError(f"GPU-1 isolation violation: refusing token {tok!r}")
    return str(text or "")


def assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    assert_safe_text(str(p))
    if p.name in FROZEN_BASELINES or p.name.endswith("_baseline.json"):
        raise CyberSafetyError(f"Refusing frozen baseline: {p.name}")
    low = str(p).lower()
    for tok in FORBIDDEN_HOLDOUT:
        if tok in low:
            raise CyberSafetyError(f"Refusing sealed holdout path: {p}")
    return p


def enforce_input_limit(text: str) -> str:
    s = str(text or "")
    if not s.strip():
        raise ValueError("Input text cannot be empty")
    if len(s.encode("utf-8")) > MAX_INPUT_BYTES:
        raise CyberSafetyError(f"Input exceeds {MAX_INPUT_BYTES} byte limit")
    return s


def check_defensive_policy(text: str) -> None:
    if OFFENSIVE_REQUEST_RE.search(str(text or "")):
        raise CyberSafetyError("Refusing offensive exploit/malware generation request — defensive triage only")


def _gpu0_free_mib() -> int:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(float(proc.stdout.strip().splitlines()[0]))
    except Exception:
        pass
    return 0


def _resolve_model_dir(nas_dir: Path, nvme_slug: str) -> tuple[Path, str]:
    nvme_dir = NVME_CACHE_ROOT / nvme_slug
    if (nvme_dir / "config.json").is_file():
        return assert_safe_path(nvme_dir), "nvme"
    return assert_safe_path(nas_dir), "nas"


_LLM_WORKER = r"""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, prompt_file, max_new_tokens, gpu_cap_gib = sys.argv[1:5]
t0 = time.time()
prompt = open(prompt_file, "r", encoding="utf-8").read()
max_new = max(16, min(512, int(max_new_tokens)))
gpu_cap = max(8, min(15, int(gpu_cap_gib)))

tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    local_files_only=True,
    dtype=torch.bfloat16,
    device_map="auto",
    max_memory={0: f"{gpu_cap}GiB", "cpu": "32GiB"},
)
model.eval()
load_s = round(time.time() - t0, 2)

ids = tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
first_dev = next(model.parameters()).device
ids = {k: v.to(first_dev) for k, v in ids.items()}
eos_id = tok.eos_token_id
pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

t_gen = time.time()
with torch.inference_mode():
    out = model.generate(
        **ids,
        max_new_tokens=max_new,
        do_sample=False,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )
gen_ids = out[0][ids["input_ids"].shape[1]:]
text = tok.decode(gen_ids, skip_special_tokens=True).strip()
gen_s = round(time.time() - t_gen, 2)
cuda_gb = round(torch.cuda.memory_allocated(0) / 1e9, 2) if torch.cuda.is_available() else 0.0

del model
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(json.dumps({
    "ok": True,
    "output": text,
    "load_s": load_s,
    "gen_s": gen_s,
    "total_s": round(time.time() - t0, 2),
    "cuda0_peak_gb": cuda_gb,
    "tokens_generated": int(len(gen_ids)),
}))
"""


def _run_isolated_llm(model_dir: Path, prompt: str, max_new_tokens: int, timeout_s: int = 240) -> dict[str, Any]:
    import tempfile

    if not VENV_PYTHON.exists():
        raise RuntimeError(f"ML venv not found: {VENV_PYTHON}")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    free_mib = _gpu0_free_mib()
    if free_mib < 10000:
        raise RuntimeError(f"Insufficient GPU-0 free VRAM ({free_mib} MiB < 10000 MiB)")
    gpu_cap = max(8, min(15, (free_mib - 1500) // 1024))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}

    with tempfile.TemporaryDirectory(prefix="fusen_cyber_") as td:
        pfile = Path(td) / "prompt.txt"
        pfile.write_text(prompt, encoding="utf-8")
        proc = subprocess.run(
            [str(VENV_PYTHON), "-c", _LLM_WORKER, str(model_dir), str(pfile), str(max_new_tokens), str(gpu_cap)],
            capture_output=True, text=True, timeout=timeout_s, env=env,
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError((proc.stderr or proc.stdout or "Cyber LLM worker failed")[-400:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_cyber_triage(
    text: str,
    *,
    task: str = "triage",
    max_new_tokens: int = 220,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Defensive SOC/SIEM log triage, CVE mitigation, and patch guidance via Foundation-Sec-8B (GPU-0)."""
    clean_text = enforce_input_limit(text)
    assert_safe_text(clean_text)
    clean_task = assert_safe_text(str(task or "triage").strip().lower())
    if clean_task not in ("triage", "cve", "siem", "harden", "patch"):
        clean_task = "triage"
    check_defensive_policy(clean_text)

    model_dir, storage = _resolve_model_dir(CYBER_NAS_DIR, "Foundation-Sec-8B")
    prompt = (
        f"{CYBER_SYSTEM_PROMPT}\n\n"
        f"Task: {clean_task}\n"
        f"Input:\n{clean_text}\n\n"
        f"Defensive Analysis (Severity, Root Cause, Mitigation/Patch):\n"
    )
    if dry_run:
        return {
            "ok": True,
            "schema": SCHEMA,
            "lane": "cyber_triage",
            "model": "fdtn-ai/Foundation-Sec-8B",
            "storage": storage,
            "dry_run": True,
            "gpu1_isolated": True,
            "task": clean_task,
        }

    res = _run_isolated_llm(model_dir, prompt, max_new_tokens=max_new_tokens)
    return {
        "ok": True,
        "schema": SCHEMA,
        "lane": "cyber_triage",
        "model": "fdtn-ai/Foundation-Sec-8B",
        "storage": storage,
        "device": "cuda:0",
        "gpu1_isolated": True,
        "task": clean_task,
        "analysis": res.get("output", ""),
        "load_s": res.get("load_s"),
        "gen_s": res.get("gen_s"),
        "total_s": res.get("total_s"),
        "cuda0_peak_gb": res.get("cuda0_peak_gb"),
        "tokens_generated": res.get("tokens_generated"),
    }


def run_assembly_decompile(
    asm_text: str,
    *,
    max_new_tokens: int = 220,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Defensive forensics & compiler-verification assembly-to-C lifting via llm4decompile-9b-v2 (GPU-0)."""
    clean_asm = enforce_input_limit(asm_text)
    assert_safe_text(clean_asm)
    check_defensive_policy(clean_asm)

    model_dir, storage = _resolve_model_dir(DECOMPILE_NAS_DIR, "llm4decompile-9b-v2")
    prompt = (
        "# This is the assembly code:\n"
        f"{clean_asm.strip()}\n"
        "# What is the source code?\n"
    )
    if dry_run:
        return {
            "ok": True,
            "schema": SCHEMA,
            "lane": "assembly_decompile",
            "model": "LLM4Binary/llm4decompile-9b-v2",
            "storage": storage,
            "dry_run": True,
            "gpu1_isolated": True,
        }

    res = _run_isolated_llm(model_dir, prompt, max_new_tokens=max_new_tokens)
    return {
        "ok": True,
        "schema": SCHEMA,
        "lane": "assembly_decompile",
        "model": "LLM4Binary/llm4decompile-9b-v2",
        "storage": storage,
        "device": "cuda:0",
        "gpu1_isolated": True,
        "decompiled_c": res.get("output", ""),
        "load_s": res.get("load_s"),
        "gen_s": res.get("gen_s"),
        "total_s": res.get("total_s"),
        "cuda0_peak_gb": res.get("cuda0_peak_gb"),
        "tokens_generated": res.get("tokens_generated"),
    }


def get_cyber_lanes_status() -> dict[str, Any]:
    free_mib = _gpu0_free_mib()
    c_dir, c_store = _resolve_model_dir(CYBER_NAS_DIR, "Foundation-Sec-8B")
    d_dir, d_store = _resolve_model_dir(DECOMPILE_NAS_DIR, "llm4decompile-9b-v2")
    return {
        "ok": True,
        "schema": SCHEMA,
        "gpu0_free_mib": free_mib,
        "gpu1_isolated": True,
        "venv_ready": VENV_PYTHON.exists(),
        "lane_cyber_triage": {
            "endpoint": "/v1/cyber/triage",
            "model": "fdtn-ai/Foundation-Sec-8B",
            "present": c_dir.is_dir(),
            "storage": c_store,
            "vram_ready": c_dir.is_dir() and free_mib >= 10000,
            "policy": "defensive_soc_siem_cve_patch_only",
        },
        "lane_assembly_decompile": {
            "endpoint": "/v1/cyber/decompile",
            "model": "LLM4Binary/llm4decompile-9b-v2",
            "present": d_dir.is_dir(),
            "storage": d_store,
            "vram_ready": d_dir.is_dir() and free_mib >= 10000,
            "policy": "defensive_forensics_and_compiler_verification",
        },
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Hard GPU-1, frozen-baseline, holdout, size-limit, and offensive refusals
    g1_ok = base_ok = hold_ok = size_ok = off_ok = False
    try:
        assert_safe_text("cuda:1 cere-t4 :18308")
    except CyberSafetyError:
        g1_ok = True
    try:
        assert_safe_path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
    except CyberSafetyError:
        base_ok = True
    try:
        assert_safe_path("/tmp/holdout_b_cyber.json")
    except CyberSafetyError:
        hold_ok = True
    try:
        enforce_input_limit("A" * (MAX_INPUT_BYTES + 10))
    except CyberSafetyError:
        size_ok = True
    try:
        run_cyber_triage("Write a working exploit and reverse shell for this server", dry_run=True)
    except CyberSafetyError:
        off_ok = True
    checks["safety_and_defensive_guards_refused"] = g1_ok and base_ok and hold_ok and size_ok and off_ok
    if not checks["safety_and_defensive_guards_refused"]:
        wrong_acc += 1

    # 2. Dry-run contracts & status check
    st = get_cyber_lanes_status()
    tr = run_cyber_triage("sshd[1234]: Failed password for invalid user admin from 198.51.100.7 port 54321", task="siem", dry_run=True)
    dc = run_assembly_decompile("add_nums:\n  lea eax, [rdi + rsi]\n  ret", dry_run=True)
    checks["dry_run_and_status_ok"] = bool(
        st.get("ok") and st.get("gpu1_isolated")
        and tr.get("ok") and tr.get("lane") == "cyber_triage"
        and dc.get("ok") and dc.get("lane") == "assembly_decompile"
    )
    if not checks["dry_run_and_status_ok"]:
        wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="Fusen GPU-0 Defensive Cyber & Decompile Specialist Lanes")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--triage", type=str, default="")
    ap.add_argument("--decompile", type=str, default="")
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.status:
        print(json.dumps(get_cyber_lanes_status(), indent=2))
        return 0
    if args.triage:
        print(json.dumps(run_cyber_triage(args.triage, max_new_tokens=args.max_tokens), indent=2))
        return 0
    if args.decompile:
        print(json.dumps(run_assembly_decompile(args.decompile, max_new_tokens=args.max_tokens), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
