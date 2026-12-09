#!/usr/bin/env python3
"""Automated, compiler-verified multi-target `@metal` training data factory
and on-policy GPU-0 RLVR harvester (MetalGym).

Teaches Qwen4 (and other models) to write Axon `@metal` kernels across three
targets:

  * ``x86_64``   -- abi ``sysv64``, constant-time CMOV / LEA-affine kernels
  * ``sm_120``   -- Blackwell SASS kernels (SAXPY, warp-reduce RMSNorm/softmax)
  * ``gfx1151``  -- RDNA 3.5 zero-ROCm kernels (kernarg pins, vscnt drain)

Every generated row is verified with the *real* static verifier
(``axon-metal verify``, rules V1-V15) before it is emitted:

  * ``metal_surface_sft.jsonl``            -- ChatML, chosen source only
  * ``metal_surface_dpo.jsonl``            -- chosen (PASSES) vs rejected (FAILS)
  * ``metal_verifier_repair_sft.jsonl``    -- broken -> diagnostics -> repaired
  * ``metal_onpolicy_rlvr.jsonl``          -- live GPU-0 LLM generations

Safety: GPU-1 access is impossible by construction. ``assert_gpu0_only_url``
refuses any URL carrying a GPU-1 token (``:18307``, ``:18308``, ``cere-t4``,
``gpu1``, ``gpu_1``) before any HTTP call. Frozen baselines are never touched:
we only ever write into the data-factory output dirs and the telemetry receipt.

Usage:
    metal_data_factory.py [--out-dir DIR] [--count N] [--seed S]
                          [--eval-llm] [--eval-n N] [--llm-url URL]
                          [--self-test]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Paths & safety
# ---------------------------------------------------------------------------

DEFAULT_METAL_BIN_CANDIDATES = [
    Path("/home/cklaus/projects/axon/target/release/axon-metal"),
    Path("/usr/local/bin/axon-metal"),
]
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
GPU0_TOKEN_FILE = Path("/etc/cere-inkling-dev/qwen4.token")

GPU0_DEFAULT_URL = "http://127.0.0.1:18309/v1/chat/completions"

# Tokens that identify GPU-1 (frozen-baseline) endpoints. Any URL containing
# one of these is refused before a single HTTP call is made.
GPU1_TOKENS = (":18307", ":18308", "cere-t4", "gpu1", "gpu_1")

# Split policy: deterministic hash bucket -> ~10% of tasks land in "val".
VAL_HASH_BUCKETS = 10

MACHINE_PRESETS = {
    "x86_64": "host_x86_64_avx2",
    "sm_120": "rtx_pro_6000_sm120",
    "gfx1151": "evo_strix_halo_gfx1151",
}


def assert_gpu0_only_url(url: str) -> str:
    """Refuse any URL that could reach a GPU-1 / frozen-baseline endpoint.

    Returns the URL unchanged if it is GPU-0-only, otherwise raises
    ``ValueError`` naming the offending token. Must be called before every
    HTTP request; never catch-and-continue on its refusal.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("assert_gpu0_only_url: url must be a non-empty string")
    lowered = url.lower()
    for tok in GPU1_TOKENS:
        if tok in lowered:
            raise ValueError(
                f"REFUSED: url {url!r} contains GPU-1 token {tok!r}; "
                "GPU-0 only endpoints are permitted (127.0.0.1:18309)"
            )
    return url


def read_gpu0_token(path: Path = GPU0_TOKEN_FILE) -> str | None:
    """Read the GPU-0 Qwen4 bearer token if the file exists.

    Never prints the raw token; the return value is only ever used as an
    ``Authorization`` header value for GPU-0 URLs.
    """
    try:
        if path.exists():
            return path.read_text().strip() or None
    except OSError:
        pass
    return None


def resolve_metal_bin(explicit: Path | None = None) -> Path:
    """Locate the axon-metal verifier binary (primary, then fallback)."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend(DEFAULT_METAL_BIN_CANDIDATES)
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "axon-metal binary not found; looked at: "
        + ", ".join(str(c) for c in candidates)
    )


# ---------------------------------------------------------------------------
# Compiler verification (V1-V15) via the real axon-metal CLI
# ---------------------------------------------------------------------------


def verify_metal_source(src: str, target: str, metal_bin: Path) -> dict:
    """Verify ``src`` with ``axon-metal verify``; return
    ``{"ok": bool, "diagnostics": list, "error": str | None}``.

    Writes ``src`` to a temp ``.metal`` file and invokes
    ``[metal_bin, "verify", <tmp>]``. The CLI accepts an optional
    ``--machine <preset>``; the kernel's own ``machine = "..."`` attribute is
    sufficient, so no extra flag is passed. JSON report shape:
    ``{"passed": bool, "diagnostics": [{rule, kernel, node_id, message}],
    "resources": {...}}``.
    """
    del target  # target is encoded in the source header; verifier reads it
    with tempfile.NamedTemporaryFile(
        "w", suffix=".metal", delete=False, encoding="utf-8"
    ) as fh:
        tmp_path = Path(fh.name)
        fh.write(src)
    try:
        try:
            import subprocess

            proc = subprocess.run(
                [str(metal_bin), "verify", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except Exception as exc:  # subprocess unavailable / spawn failure
            return {"ok": False, "diagnostics": [], "error": f"spawn failed: {exc}"}
        if proc.stdout.strip():
            try:
                report = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                return {"ok": False, "diagnostics": [], "error": f"bad JSON: {exc}"}
            diags = report.get("diagnostics") or []
            return {
                "ok": bool(report.get("passed", False)),
                "diagnostics": diags,
                "error": None if report.get("passed") else "verification failed",
            }
        if proc.stderr.strip():
            return {"ok": False, "diagnostics": [], "error": proc.stderr.strip()}
        return {"ok": False, "diagnostics": [], "error": "empty verifier output"}
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def batch_verify(
    sources: list[tuple[str, str]], metal_bin: Path, max_workers: int = 8
) -> list[dict]:
    """Verify many ``(src, target)`` pairs concurrently; result order matches."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(verify_metal_source, src, tgt, metal_bin)
            for src, tgt in sources
        ]
        return [f.result() for f in futs]


def format_diagnostics(diags: list[dict], error: str | None) -> str:
    """Human/JSON-ish rendering of verifier diagnostics for repair prompts."""
    if diags:
        return json.dumps(diags, indent=2)
    if error:
        return json.dumps({"error": error})
    return "[]"

# ---------------------------------------------------------------------------
# Curriculum generation -- parametric families, deterministic per seed
# ---------------------------------------------------------------------------


@dataclass
class Task:
    task_id: str
    family: str
    target: str
    split: str
    prompt: str
    chosen_src: str
    broken_src: str
    violation: str  # V-rule the broken source violates
    rng_seed: int = 0


def _hash_split(task_id: str) -> str:
    h = int(hashlib.sha256(task_id.encode()).hexdigest(), 16)
    return "val" if (h % VAL_HASH_BUCKETS) == 0 else "train"


def _task(
    family: str,
    target: str,
    idx: int,
    seed: int,
    prompt: str,
    chosen: str,
    broken: str,
    violation: str,
) -> Task:
    task_id = f"metal-{family}-{target}-{seed}-{idx:05d}"
    return Task(
        task_id=task_id,
        family=family,
        target=target,
        split=_hash_split(task_id),
        prompt=prompt,
        chosen_src=chosen,
        broken_src=broken,
        violation=violation,
        rng_seed=seed,
    )


# --- x86_64 family (a): affine LEA + shift-mix -----------------------------


def _gen_lea_affine(rng: random.Random, idx: int, seed: int) -> Task:
    scale = rng.choice([2, 3, 4, 5, 8, 9])
    shift1 = rng.randint(1, 7)
    shift2 = rng.randint(1, 7)
    addend = rng.choice([-3, -1, 0, 1, 7, 16])
    family = "lea_affine_shift_mix"
    prompt = (
        "Write an x86_64 constant-time Axon `@metal` function "
        f"`lea_mix_{idx}` (param pinned to `@reg(rdi)`) that computes "
        f"((x * {scale}) + {addend}) with an arithmetic shift right by "
        f"{shift1}, then adds the result shifted left by {shift2}, "
        "returning the i64 result. Use `lea_affine` for the multiply-add and "
        "`sar`/`shl` for the shifts. Declare `abi = \"sysv64\"`, "
        "`no_frame = true`, `constant_time = true`."
    )
    chosen = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn lea_mix_{idx}(x: gp<i64> @reg(rdi)) -> gp<i64> {{\n"
        f"    let t: gp<i64> = lea_affine(x, {scale}, {addend});\n"
        f"    let s: gp<i64> = sar(t, {shift1});\n"
        f"    let u: gp<i64> = shl(t, {shift2});\n"
        "    let r: gp<i64> = add(s, u);\n"
        "    return r;\n"
        "}\n"
    )
    # broken: keep `no_frame` but add a helper call (V7: no_frame forbids
    # `call` without an explicit 8-mod-16 RSP alignment frame)
    broken = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn lea_mix_{idx}(x: gp<i64> @reg(rdi)) -> gp<i64> {{\n"
        f"    let t: gp<i64> = lea_affine(x, {scale}, {addend});\n"
        f"    let s: gp<i64> = helper({shift1});\n"
        f"    let u: gp<i64> = shl(t, {shift2});\n"
        "    let r: gp<i64> = add(s, u);\n"
        "    return r;\n"
        "}\n"
    )
    return _task(
        family, "x86_64", idx, seed, prompt, chosen, broken,
        "V7 no_frame forbids call without aligned frame",
    )


# --- x86_64 family (b): branchless CMOV clamp / ReLU + affine --------------


def _gen_cmov_relu(rng: random.Random, idx: int, seed: int) -> Task:
    scale = rng.choice([2, 3, 4, 5, 8, 9])
    addend = rng.choice([-5, -2, 0, 3, 8])
    hi = rng.randint(32, 1024)
    family = "branchless_cmov_relu"
    prompt = (
        f"Write an x86_64 constant-time Axon `@metal` function "
        f"`relu_cmov_{idx}` (param `@reg(rdi)`) that branchlessly clamps i64 "
        f"`x` to [0, {hi}] (ReLU) and then applies the affine map "
        f"x * {scale} + {addend} using `lea_affine`. Extract the sign bit with "
        "`shr(x, 63)`, use `test_zero` and `select` for the branchless clamp; "
        "no `if`/`mask` statements."
    )
    body = textwrap.dedent(
        f"""\
    let neg: gp<i64> = shr(x, 63);
    let zero_t: bool = test_zero(neg, 1);
    let pos: gp<i64> = lea_affine(x, 1, 0);
    let z: gp<i64> = select(zero_t, 0, pos);
    let over: gp<i64> = sub(z, {hi});
    let over_neg: gp<i64> = shr(over, 63);
    let clamped: gp<i64> = select(test_zero(over_neg, 1), z, {hi});
    let out: gp<i64> = lea_affine(clamped, {scale}, {addend});
    return out;
    """
    )
    chosen = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn relu_cmov_{idx}(x: gp<i64> @reg(rdi)) -> gp<i64> {{\n"
        + body
        + "}\n"
    )
    # broken: replace the branchless clamp with a secret-dependent `if`
    # (V15: secret branch under constant_time)
    broken = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn relu_cmov_{idx}(x: secret<gp<i64>> @reg(rdi)) -> gp<i64> {{\n"
        "    let neg: gp<i64> = shr(x, 63);\n"
        "    let odd = test_zero(neg, 1);\n"
        "    if (odd) {\n"
        "        return lea_affine(x, 1, 0);\n"
        "    } else {\n"
        "        return lea_affine(x, 0, 0);\n"
        "    }\n"
        "}\n"
    )
    return _task(
        family, "x86_64", idx, seed, prompt, chosen, broken,
        "V15 secret-dependent if under constant_time",
    )


# --- x86_64 family (c): branchless TopK-SAE threshold gate -----------------


def _gen_topk_gate(rng: random.Random, idx: int, seed: int) -> Task:
    thresh = rng.choice([1, 4, 16, 64, 256])
    scale = rng.choice([2, 4, 8])
    family = "branchless_topk_sae_gate"
    prompt = (
        f"Write an x86_64 constant-time Axon `@metal` function "
        f"`sae_gate_{idx}` (param `@reg(rdi)`) that branchlessly gates i64 "
        f"`x` against threshold {thresh}: compute `diff = sub(x, {thresh})`, "
        "take the sign with `shr(diff, 63)`, use `test_zero` for the equality "
        f"case and `select` to emit `lea_affine(x, {scale}, 0)` when "
        f"x >= {thresh}, else 0."
    )
    body = textwrap.dedent(
        f"""\
    let diff: gp<i64> = sub(x, {thresh});
    let neg: gp<i64> = shr(diff, 63);
    let eq: bool = test_zero(diff, 0);
    let pass_val: gp<i64> = lea_affine(x, {scale}, 0);
    let gated: gp<i64> = select(eq, pass_val, select(test_zero(neg, 0), 0, pass_val));
    return gated;
    """
    )
    chosen = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn sae_gate_{idx}(x: gp<i64> @reg(rdi)) -> gp<i64> {{\n"
        + body
        + "}\n"
    )
    # broken: floating-point secret param under constant_time (V15)
    broken = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn sae_gate_{idx}(x: secret<gp<f32>> @reg(rdi)) -> gp<f32> {{\n"
        "    return x;\n"
        "}\n"
    )
    return _task(
        family, "x86_64", idx, seed, prompt, chosen, broken,
        "V15 float secret param under constant_time",
    )


# --- x86_64 family (d): branchless Collatz / parity select -----------------


def _gen_collatz(rng: random.Random, idx: int, seed: int) -> Task:
    family = "branchless_collatz_parity"
    prompt = (
        "Write an x86_64 constant-time Axon `@metal` function "
        f"`collatz_step_{idx}` (param `@reg(rdi)`) that branchlessly performs "
        "one Collatz step on i64 `x`: extract parity with `test_zero(x, 1)` "
        "(odd when nonzero), then `select` between `lea_affine(x, 3, 1)` "
        "(3x+1) and the halved value `sar(x, 1)`."
    )
    body = textwrap.dedent(
        """\
    let odd: bool = test_zero(x, 1);
    let half: gp<i64> = sar(x, 1);
    let tripled: gp<i64> = lea_affine(x, 3, 1);
    let nxt: gp<i64> = select(odd, tripled, half);
    return nxt;
    """
    )
    chosen = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn collatz_step_{idx}(x: gp<i64> @reg(rdi)) -> gp<i64> {{\n"
        + body
        + "}\n"
    )
    # broken: branchy `if` on a secret input (V15)
    broken = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn collatz_step_{idx}(x: secret<gp<i64>> @reg(rdi)) -> gp<i64> {{\n"
        "    let half: gp<i64> = sar(x, 1);\n"
        "    let tripled: gp<i64> = lea_affine(x, 3, 1);\n"
        "    let odd = test_zero(x, 1);\n"
        "    if (odd) {\n"
        "        return tripled;\n"
        "    } else {\n"
        "        return half;\n"
        "    }\n"
        "}\n"
    )
    return _task(
        family, "x86_64", idx, seed, prompt, chosen, broken,
        "V15 secret-dependent if under constant_time",
    )


# --- x86_64 family (e): multi-arg constant-time weighted threshold ---------


def _gen_weighted_threshold(rng: random.Random, idx: int, seed: int) -> Task:
    q = rng.choice([3, 5, 7, 9, 11])
    p_base = rng.randint(10, 99)
    weight = rng.choice([1, 2, 4, 8])
    family = "multi_arg_weighted_threshold"
    prompt = (
        f"Write a constant-time x86_64 Axon `@metal` function "
        f"`weighted_step_{idx}` with one argument pinned to a register: u at "
        f"`@reg(rdi)`. Branchlessly emit "
        f"`lea_affine(u, {weight}, 0)` when `u * {q} <= {p_base}` else 0, "
        "using `mul`, `shr`, `test_zero` and `select` only (no branches)."
    )
    body = textwrap.dedent(
        f"""\
    let prod: gp<i64> = mul(u, {q});
    let diff: gp<i64> = sub({p_base}, prod);
    let neg: gp<i64> = shr(diff, 63);
    let le: bool = test_zero(neg, 0);
    let out: gp<i64> = select(le, lea_affine(u, {weight}, 0), 0);
    return out;
    """
    )
    chosen = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn weighted_step_{idx}(u: gp<i64> @reg(rdi)) "
        "-> gp<i64> {\n"
        + body
        + "}\n"
    )
    # broken: keep `no_frame` but call a helper (V7)
    broken = (
        '@metal(target = "x86_64", abi = "sysv64", constant_time = true, '
        'no_frame = true, features = ["cmov"])\n'
        f"fn weighted_step_{idx}(u: gp<i64> @reg(rdi), q: gp<i64> @reg(rsi)) "
        "-> gp<i64> {\n"
        "    let prod: gp<i64> = helper(u);\n"
        f"    let diff: gp<i64> = sub({p_base}, prod);\n"
        "    let neg: gp<i64> = shr(diff, 63);\n"
        "    let le: bool = test_zero(neg, 0);\n"
        "    let out: gp<i64> = select(le, lea_affine(u, 1, 0), 0);\n"
        "    return out;\n"
        "}\n"
    )
    return _task(
        family, "x86_64", idx, seed, prompt, chosen, broken,
        "V7 no_frame forbids call without aligned frame",
    )


# --- sm_120 family (f): SAXPY with async loads + drain ---------------------


def _gen_saxpy_sm120(rng: random.Random, idx: int, seed: int) -> Task:
    stall = rng.choice([4, 6, 8])
    family = "saxpy_sm120_async"
    prompt = (
        "Write a Blackwell SASS Axon `@metal` kernel `saxpy_sm120` on "
        f"`rtx_pro_6000_sm120` (wave 32, `abi = \"sass_kernel\"`) computing "
        "y <- a*x + y over `n` f32 elements. Guard with `mask (gid < n)`, use "
        "`index<f32>(gid)` for the element offset, `load.global.async<f32>` "
        "for both loads, `await` the two tokens, `fma<f32>` the result, then "
        "`store.global<f32>` and `await` the store token so the kernel drains "
        f"cleanly (sched stall hint {stall} is acceptable but optional)."
    )
    chosen = (
        '@metal(target = "sm_120", abi = "sass_kernel", wave = 32, '
        'machine = "rtx_pro_6000_sm120")\n'
        f"kernel saxpy_sm120_{idx}(x: ptr<global, f32>, y: ptr<global, f32>, "
        "a: sgpr<f32>, n: sgpr<u64>) {\n"
        "    let gid: vgpr<u64> = gid_x();\n"
        "    mask (gid < n) {\n"
        "        let off: vgpr<u64> = index<f32>(gid);\n"
        "        let (xv, t0) = load.global.async<f32>(x, off);\n"
        "        let (yv, t1) = load.global.async<f32>(y, off);\n"
        "        await(t0, t1);\n"
        f"        let out: vgpr<f32> = fma<f32>(a, xv, yv);\n"
        "        let t_st = store.global<f32>(y, off, out);\n"
        "        await(t_st);\n"
        "    }\n"
        "}\n"
    )
    # broken: drop the store drain await (V10 unconsumed token at exit)
    broken = chosen.replace("        await(t_st);\n", "")
    return _task(
        family, "sm_120", idx, seed, prompt, chosen, broken,
        "V10 unconsumed async token at exit (missing store drain)",
    )


# --- sm_120 family (g): warp-reduce sum with lane mask ---------------------


def _gen_warp_reduce_sm120(rng: random.Random, idx: int, seed: int) -> Task:
    n_iters = rng.choice([3, 4, 5])
    family = "warp_reduce_sum_sm120"
    prompt = (
        "Write a Blackwell SASS Axon `@metal` kernel `warp_sum` on "
        f"`rtx_pro_6000_sm120` (wave 32) that reduces a per-lane f32 value "
        "across the warp. Start from `gid_x()`, compute a value with "
        "`fma<f32>`, then apply `warp_reduce_sum` "
        f"{n_iters} times (one per power-of-two stride) writing the final "
        "lane-0 result with `store.global<f32>` and awaiting the token."
    )
    # Build dynamic warp_reduce_sum chain for n_iters steps
    reduce_lines = ""
    for _ri in range(n_iters):
        reduce_lines += f"    let v{_ri + 1}: vgpr<f32> = warp_reduce_sum(v{_ri});\n"
    final_var = f"v{n_iters}"
    chosen = (
        '@metal(target = "sm_120", abi = "sass_kernel", wave = 32, '
        'machine = "rtx_pro_6000_sm120")\n'
        f"kernel warp_sum_{idx}(x: ptr<global, f32>, out: ptr<global, f32>, "
        "a: sgpr<f32>, n: sgpr<u64>) {\n"
        "    let gid: vgpr<u64> = gid_x();\n"
        "    let v0: vgpr<f32> = fma<f32>(a, a, a);\n"
        + reduce_lines +
        "    mask (gid < n) {\n"
        "        let off: vgpr<u64> = index<f32>(gid);\n"
        f"        let t_st = store.global<f32>(out, off, {final_var});\n"
        "        await(t_st);\n"
        "    }\n"
        "}\n"
    )
    # broken: illegal tmem param type on sm_120 (V13 ptr<tmem> rejected)
    broken = chosen.replace(
        "kernel warp_sum_", "kernel warp_sum_bad_"
    ).replace(
        "x: ptr<global, f32>, out: ptr<global, f32>",
        "x: ptr<tmem, f32>, out: ptr<global, f32>",
    )
    return _task(
        family, "sm_120", idx, seed, prompt, chosen, broken,
        "V13 ptr<tmem> rejected on sm_120 (no TMEM hardware)",
    )


# --- gfx1151 family (h): DAXPY with kernarg pins + drain -------------------


def _gen_daxpy_gfx1151(rng: random.Random, idx: int, seed: int) -> Task:
    off_a = rng.choice([16, 32])
    off_n = off_a + 8
    family = "daxpy_gfx1151_kernarg"
    prompt = (
        "Write an RDNA 3.5 zero-ROCm Axon `@metal` kernel `daxpy` on "
        "`evo_strix_halo_gfx1151` (wave 32, `abi = \"amdhsa_wave32\"`, "
        "`vgpr_limit = 24`) computing y <- a*x + y over f64 elements. Pin "
        "kernel args to kernarg byte offsets: x at 0, y at 8, the scalar `a` "
        f"at {off_a}, and `n` at {off_n} (each `@kernarg(<byte>)`). Use "
        "`index<f64>(gid)`, `load.global.async<f64>`, `fma<f64>`, "
        "`store.global<f64>`, and await every token."
    )
    chosen = (
        '@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, '
        'vgpr_limit = 24, machine = "evo_strix_halo_gfx1151")\n'
        f"kernel daxpy_{idx}(x: ptr<global, f64> @kernarg(0), "
        f"y: ptr<global, f64> @kernarg(8), "
        f"a: sgpr<f64> @kernarg({off_a}), "
        f"n: sgpr<u64> @kernarg({off_n})) {{\n"
        "    let gid: vgpr<u64> = gid_x();\n"
        "    mask (gid < n) {\n"
        "        let off: vgpr<u64> = index<f64>(gid);\n"
        "        let (xv, t0) = load.global.async<f64>(x, off);\n"
        "        let (yv, t1) = load.global.async<f64>(y, off);\n"
        "        await(t0, t1);\n"
        "        let out: vgpr<f64> = fma<f64>(a, xv, yv);\n"
        "        let t_st = store.global<f64>(y, off, out);\n"
        "        await(t_st);\n"
        "    }\n"
        "}\n"
    )
    # broken: misaligned kernarg offset (V13: 8-byte param at non-multiple)
    broken = chosen.replace(f"@kernarg({off_a})", "@kernarg(2)")
    return _task(
        family, "gfx1151", idx, seed, prompt, chosen, broken,
        "V13 kernarg offset misaligned for 8-byte param",
    )


# --- gfx1151 family (i): RMSNorm sq-sum warp reduce ------------------------


def _gen_rmsnorm_sq_gfx1151(rng: random.Random, idx: int, seed: int) -> Task:
    family = "rmsnorm_sq_gfx1151"
    prompt = (
        "Write an RDNA 3.5 zero-ROCm Axon `@metal` kernel `rmsnorm_sq` on "
        "`evo_strix_halo_gfx1151` (wave 32, `abi = \"amdhsa_wave32\"`) that "
        "computes a per-lane squared value and warp-reduces it. Use "
        "`gid_x()`, `v_mov(0.0)` to materialise the zero constant, `fma<f64>` for x*x, "
        "`warp_reduce_sum` twice, then "
        "`store.global<f64>` the lane result and await the token. Pin args "
        "with `@kernarg` offsets (x at 0, out at 8, a at 16, n at 24)."
    )
    chosen = (
        '@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, '
        'vgpr_limit = 24, machine = "evo_strix_halo_gfx1151")\n'
        f"kernel rmsnorm_sq_{idx}(x: ptr<global, f64> @kernarg(0), "
        "out: ptr<global, f64> @kernarg(8), "
        "a: sgpr<f64> @kernarg(16), n: sgpr<u64> @kernarg(24)) {\n"
        "    let gid: vgpr<u64> = gid_x();\n"
        "    let z: vgpr<f64> = v_mov(0.0);\n"
        "    let sq: vgpr<f64> = fma<f64>(x, x, z);\n"
        "    let s1: vgpr<f64> = warp_reduce_sum(sq);\n"
        "    let s2: vgpr<f64> = warp_reduce_sum(s1);\n"
        "    mask (gid < n) {\n"
        "        let off: vgpr<u64> = index<f64>(gid);\n"
        "        let t_st = store.global<f64>(out, off, s2);\n"
        "        await(t_st);\n"
        "    }\n"
        "}\n"
    )
    # broken: unconsumed store token at exit (V10) -- drop the drain
    broken = chosen.replace("        await(t_st);\n", "")
    return _task(
        family, "gfx1151", idx, seed, prompt, chosen, broken,
        "V10 unconsumed async token at exit (missing store drain)",
    )


# --- gfx1151 family (j): softmax max-reduce with warp_reduce_max -----------


def _gen_softmax_gfx1151(rng: random.Random, idx: int, seed: int) -> Task:
    family = "softmax_max_gfx1151"
    prompt = (
        "Write an RDNA 3.5 zero-ROCm Axon `@metal` kernel `softmax_max` on "
        "`evo_strix_halo_gfx1151` (wave 32, `abi = \"amdhsa_wave32\"`) that "
        "computes a per-lane value, warp-reduces the maximum with "
        "`warp_reduce_max`, and stores it. Use `gid_x()`, `fma<f64>`, "
        "`warp_reduce_max`, `store.global<f64>`, and await every token. Pin "
        "args with `@kernarg` offsets."
    )
    chosen = (
        '@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, '
        'vgpr_limit = 24, machine = "evo_strix_halo_gfx1151")\n'
        f"kernel softmax_max_{idx}(x: ptr<global, f64> @kernarg(0), "
        "out: ptr<global, f64> @kernarg(8), "
        "a: sgpr<f64> @kernarg(16), n: sgpr<u64> @kernarg(24)) {\n"
        "    let gid: vgpr<u64> = gid_x();\n"
        "    let z: vgpr<f64> = v_mov(0.0);\n"
        "    let v: vgpr<f64> = fma<f64>(a, a, z);\n"
        "    let m1: vgpr<f64> = warp_reduce_max(v);\n"
        "    let m2: vgpr<f64> = warp_reduce_max(m1);\n"
        "    mask (gid < n) {\n"
        "        let off: vgpr<u64> = index<f64>(gid);\n"
        "        let t_st = store.global<f64>(out, off, m2);\n"
        "        await(t_st);\n"
        "    }\n"
        "}\n"
    )
    # broken: misaligned kernarg (V13) -- n at offset 26 (not 8-aligned)
    broken = chosen.replace("@kernarg(24)", "@kernarg(26)")
    return _task(
        family, "gfx1151", idx, seed, prompt, chosen, broken,
        "V13 kernarg offset misaligned for 8-byte param",
    )


ALL_FAMILIES: list[Callable[[random.Random, int, int], Task]] = [
    _gen_lea_affine,
    _gen_cmov_relu,
    _gen_topk_gate,
    _gen_collatz,
    _gen_weighted_threshold,
    _gen_saxpy_sm120,
    _gen_warp_reduce_sm120,
    _gen_daxpy_gfx1151,
    _gen_rmsnorm_sq_gfx1151,
    _gen_softmax_gfx1151,
]

FAMILY_TARGETS = {
    "lea_affine_shift_mix": "x86_64",
    "branchless_cmov_relu": "x86_64",
    "branchless_topk_sae_gate": "x86_64",
    "branchless_collatz_parity": "x86_64",
    "multi_arg_weighted_threshold": "x86_64",
    "saxpy_sm120_async": "sm_120",
    "warp_reduce_sum_sm120": "sm_120",
    "daxpy_gfx1151_kernarg": "gfx1151",
    "rmsnorm_sq_gfx1151": "gfx1151",
    "softmax_max_gfx1151": "gfx1151",
}


# ---------------------------------------------------------------------------
# Row builders -- every emitted row is compiler-verified before it is written
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert in the Axon Metal v0.3 typed hardware ISA. You write "
    "compiler-verified `@metal` kernels for x86_64, sm_120 (Blackwell SASS) "
    "and gfx1151 (RDNA 3.5). You obey every static rule V1-V15: pinned "
    "registers, awaited async tokens, drained stores, no secret-dependent "
    "branches under constant_time, aligned kernarg offsets."
)


def _chatml(user: str, assistant: str | None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    return msgs


def build_surface_sft_row(task: Task) -> dict:
    return {
        "task_id": task.task_id,
        "family": task.family,
        "target": task.target,
        "split": task.split,
        "messages": _chatml(task.prompt, task.chosen_src),
    }


def build_dpo_row(task: Task) -> dict:
    return {
        "task_id": task.task_id,
        "family": task.family,
        "target": task.target,
        "split": task.split,
        "messages": _chatml(task.prompt, None),
        "chosen": task.chosen_src,
        "rejected": task.broken_src,
        "violation": task.violation,
    }


def build_repair_row(task: Task, broken_diag: list[dict], broken_error: str | None) -> dict:
    """Repair SFT: broken source -> verifier diagnostics -> repaired source."""
    return {
        "task_id": task.task_id,
        "family": task.family,
        "target": task.target,
        "split": task.split,
        "messages": _chatml(
            task.prompt
            + "\n\nThe following kernel FAILED verification. Diagnose it and "
            "emit a repaired kernel that passes V1-V15:\n\n```metal\n"
            + task.broken_src
            + "```\n\nVerifier diagnostics:\n"
            + format_diagnostics(broken_diag, broken_error)
            + "\n\nRepaired kernel:",
            task.chosen_src,
        ),
        "violation": task.violation,
    }


def build_rlvr_row(task: Task, gen_src: str, verify_result: dict, latency_ms: float) -> dict:
    """On-policy RLVR row: a live GPU-0 generation scored by the static
    verifier (reward = 1.0 iff V1-V15 pass, else 0.0 with diagnostics)."""
    return {
        "task_id": task.task_id,
        "family": task.family,
        "target": task.target,
        "split": task.split,
        "prompt": task.prompt,
        "generation": gen_src,
        "reward": 1.0 if verify_result["ok"] else 0.0,
        "verified": verify_result["ok"],
        "diagnostics": verify_result["diagnostics"],
        "latency_ms": latency_ms,
        "chosen": task.chosen_src,
        "violation": None if verify_result["ok"] else task.violation,
    }


def generate_curriculum(count: int, seed: int) -> list[Task]:
    """Generate ``count`` tasks across all families, deterministic per seed."""
    rng = random.Random(seed)
    tasks: list[Task] = []
    idx = 0
    while len(tasks) < count:
        gen = ALL_FAMILIES[len(tasks) % len(ALL_FAMILIES)]
        tasks.append(gen(rng, idx, seed))
        idx += 1
    return tasks


def verify_and_emit(tasks: list[Task], metal_bin: Path, out_dir: Path) -> dict:
    """Verify chosen (must PASS) and broken (must FAIL) for every task,
    then write the three offline JSONL datasets. Returns stats dict."""
    # Batch-verify all sources: chosen + broken.
    sources = [(t.chosen_src, t.target) for t in tasks] + [
        (t.broken_src, t.target) for t in tasks
    ]
    results = batch_verify(sources, metal_bin, max_workers=8)
    chosen_res = results[: len(tasks)]
    broken_res = results[len(tasks):]

    sft_rows, dpo_rows, repair_rows = [], [], []
    dropped = 0
    for task, cres, bres in zip(tasks, chosen_res, broken_res):
        if not cres["ok"]:
            # chosen must always pass; drop the row rather than poison the set
            dropped += 1
            continue
        if bres["ok"]:
            # broken must always fail; drop the row (mutation too weak)
            dropped += 1
            continue
        sft_rows.append(build_surface_sft_row(task))
        dpo_rows.append(build_dpo_row(task))
        repair_rows.append(
            build_repair_row(task, bres["diagnostics"], bres["error"])
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "metal_surface_sft.jsonl", sft_rows)
    _write_jsonl(out_dir / "metal_surface_dpo.jsonl", dpo_rows)
    _write_jsonl(out_dir / "metal_verifier_repair_sft.jsonl", repair_rows)

    stats = {
        "generated": len(tasks),
        "emitted_sft": len(sft_rows),
        "emitted_dpo": len(dpo_rows),
        "emitted_repair": len(repair_rows),
        "dropped": dropped,
        "out_dir": str(out_dir),
    }
    return stats


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_telemetry(stats: dict, telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> None:
    """Append a run receipt (never overwrite frozen baselines)."""
    try:
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = telemetry_dir / "metalgym_receipts.jsonl"
        with receipt_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"ts": time.time(), **stats}, ensure_ascii=False
                )
                + "\n"
            )
    except OSError:
        pass  # telemetry is best-effort; never fail the factory


# ---------------------------------------------------------------------------
# On-policy GPU-0 RLVR harvester -- live generations, compiler-verified reward
# ---------------------------------------------------------------------------


def _llm_chat(
    url: str, messages: list[dict], token: str | None, model: str, timeout: int = 300
) -> str:
    """POST one chat-completions request to the GPU-0 endpoint and return the
    assistant text. Raises on any transport/protocol error.

    ``assert_gpu0_only_url`` is applied here on *every* call; a refusal
    propagates and aborts the harvest (never catch-and-continue).
    """
    assert_gpu0_only_url(url)
    body = json.dumps(
        {"model": model, "messages": messages, "temperature": 0.7, "max_tokens": 1024}
    ).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"no choices in GPU-0 response: {list(payload)[:5]}")
    msg = choices[0].get("message") or {}
    text = msg.get("content") or ""
    if not text.strip():
        raise RuntimeError("empty generation from GPU-0 model")
    return text


def _extract_code(text: str) -> str:
    """Pull a ```metal fenced block (or the raw text) out of a generation."""
    m = re.search(r"```metal\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    m = re.search(r"```\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


def harvest_rlvr(
    tasks: list[Task],
    metal_bin: Path,
    out_dir: Path,
    llm_url: str,
    model: str = "qwen4",
    limit: int | None = None,
) -> dict:
    """On-policy RLVR harvest: prompt the live GPU-0 model per task, score the
    generation with the static verifier (reward 1.0 iff V1-V15 pass), and
    append ``metal_onpolicy_rlvr.jsonl``.

    GPU-0 only: every HTTP call goes through ``_llm_chat`` which refuses
    GPU-1 URLs before any request is made.
    """
    assert_gpu0_only_url(llm_url)
    token = read_gpu0_token()
    if limit is not None:
        tasks = tasks[:limit]
    rows: list[dict] = []
    reward_sum = 0.0
    for i, task in enumerate(tasks):
        t0 = time.time()
        try:
            text = _llm_chat(
                llm_url, _chatml(task.prompt, None), token, model
            )
        except Exception as exc:  # transport failure: record a zero-reward row
            rows.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
                    "target": task.target,
                    "split": task.split,
                    "prompt": task.prompt,
                    "generation": "",
                    "reward": 0.0,
                    "verified": False,
                    "diagnostics": [],
                    "error": str(exc),
                    "latency_ms": (time.time() - t0) * 1000,
                    "chosen": task.chosen_src,
                    "violation": None,
                }
            )
            continue
        gen_src = _extract_code(text)
        res = verify_metal_source(gen_src, task.target, metal_bin)
        latency_ms = (time.time() - t0) * 1000
        reward = 1.0 if res["ok"] else 0.0
        reward_sum += reward
        rows.append(build_rlvr_row(task, gen_src, res, latency_ms))
        print(
            f"[rlvr {i + 1}/{len(tasks)}] {task.task_id} "
            f"reward={reward:.0f} latency={latency_ms:.0f}ms",
            flush=True,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metal_onpolicy_rlvr.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {
        "harvested": len(rows),
        "reward_sum": reward_sum,
        "reward_mean": (reward_sum / len(rows)) if rows else 0.0,
        "out": str(path),
    }
    append_telemetry(stats)
    return stats


# ---------------------------------------------------------------------------
# Self-test -- stdlib unittest, no third-party deps
# ---------------------------------------------------------------------------


class MetalFactorySelfTest(unittest.TestCase):
    """End-to-end self test: safety refusal, generator purity, and the
    generate->verify->emit pipeline against the real verifier binary."""

    def test_gpu0_refusal(self) -> None:
        # GPU-0 URL passes.
        self.assertEqual(
            assert_gpu0_only_url("http://127.0.0.1:18309/v1/chat/completions"),
            "http://127.0.0.1:18309/v1/chat/completions",
        )
        # Every GPU-1 token is refused before any HTTP call.
        for url in (
            "http://127.0.0.1:18307/v1/chat/completions",
            "http://127.0.0.1:18308/v1/chat/completions",
            "http://cere-t4:18307/v1/chat/completions",
            "http://gpu1.internal:18307/v1",
            "http://GPU_1.internal:9/v1",
            "http://127.0.0.1:18309/GPU1/proxy",
        ):
            with self.assertRaises(ValueError, msg=f"should refuse {url}"):
                assert_gpu0_only_url(url)

    def test_generator_purity(self) -> None:
        # Same seed -> byte-identical curriculum.
        a = generate_curriculum(12, seed=42)
        b = generate_curriculum(12, seed=42)
        self.assertEqual(
            [t.chosen_src for t in a], [t.chosen_src for t in b]
        )
        self.assertEqual([t.split for t in a], [t.split for t in b])
        # Every family/target pair is covered by the first 10 tasks.
        targets = {t.target for t in a[:10]}
        self.assertEqual(targets, {"x86_64", "sm_120", "gfx1151"})

    def test_pipeline_end_to_end(self) -> None:
        try:
            metal_bin = resolve_metal_bin()
        except FileNotFoundError:
            self.skipTest("axon-metal binary not available")
        with tempfile.TemporaryDirectory() as td:
            tasks = generate_curriculum(10, seed=7)
            stats = verify_and_emit(tasks, metal_bin, Path(td))
            self.assertEqual(stats["dropped"], 0, "every task must verify")
            self.assertEqual(stats["emitted_sft"], 10)
            self.assertEqual(stats["emitted_dpo"], 10)
            self.assertEqual(stats["emitted_repair"], 10)
            for name in (
                "metal_surface_sft.jsonl",
                "metal_surface_dpo.jsonl",
                "metal_verifier_repair_sft.jsonl",
            ):
                path = Path(td) / name
                self.assertTrue(path.exists(), name)
                lines = path.read_text().splitlines()
                self.assertEqual(len(lines), 10, name)
                for line in lines:
                    row = json.loads(line)
                    self.assertTrue(row["task_id"])
                    self.assertIn(row["split"], ("train", "val"))
            # Chosen sources are the verified-passing ones; broken are the
            # verified-failing ones (checked inside verify_and_emit via
            # dropped == 0, but re-assert one row's contents).
            dpo = json.loads(
                (Path(td) / "metal_surface_dpo.jsonl").read_text().splitlines()[0]
            )
            self.assertIn("chosen", dpo)
            self.assertIn("rejected", dpo)
            self.assertTrue(dpo["violation"])


def _self_test() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        MetalFactorySelfTest
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--count", type=int, default=100, help="tasks to generate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metal-bin", type=Path, default=None)
    ap.add_argument(
        "--eval-llm",
        action="store_true",
        help="also run the on-policy GPU-0 RLVR harvest",
    )
    ap.add_argument("--eval-n", type=int, default=20, help="RLVR task cap")
    ap.add_argument("--llm-url", default=GPU0_DEFAULT_URL)
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--self-test", action="store_true", help="run unit tests and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()

    metal_bin = resolve_metal_bin(args.metal_bin)
    print(f"[factory] verifier: {metal_bin}")
    tasks = generate_curriculum(args.count, seed=args.seed)
    print(f"[factory] generated {len(tasks)} tasks (seed {args.seed})")
    stats = verify_and_emit(tasks, metal_bin, args.out_dir)
    print(
        f"[factory] emitted {stats['emitted_sft']} sft / "
        f"{stats['emitted_dpo']} dpo / {stats['emitted_repair']} repair rows "
        f"into {stats['out_dir']} (dropped {stats['dropped']})"
    )
    append_telemetry(stats)

    if args.eval_llm:
        try:
            assert_gpu0_only_url(args.llm_url)
        except ValueError as exc:
            print(f"[rlvr] {exc}", file=sys.stderr)
            return 2
        rlvr_stats = harvest_rlvr(
            tasks, metal_bin, args.out_dir, args.llm_url, model=args.model,
            limit=args.eval_n,
        )
        print(
            f"[rlvr] harvested {rlvr_stats['harvested']} rows, "
            f"mean reward {rlvr_stats['reward_mean']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
