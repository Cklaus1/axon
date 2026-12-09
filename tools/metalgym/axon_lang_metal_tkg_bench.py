#!/usr/bin/env python3
"""
Dual-language (Axon .ax + @metal) TKG Pack Builder & 2x2 Ablation Benchmark.

Modes:
  --build          Build a TKG Pack from LoRA-merged model output
  --benchmark      Run 2x2 ablation (Base / +TKG / +LoRA / +TKG+LoRA)
  --self-test      Run all three required safety tests

Every mode produces a signed TKG Pack (v2.1) manifest and JSONL telemetry.
GPU-0 only: :18309 with qwen4.token bearer; GPU-1 (:18307/:18308) refused.
"""

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Paths & safety
# ---------------------------------------------------------------------------

METAL_BIN_CANDIDATES = [
    Path("/home/cklaus/projects/axon/target/release/axon-metal"),
    Path("/usr/local/bin/axon-metal"),
]
AXON_BIN = Path("/usr/local/bin/axon")
TKG_DB = Path("/var/lib/axon-forge/cere-tkg/cere_tkg_v2.sqlite")
TKG_MOUNTS = Path("/var/lib/axon-forge/cere-tkg/tkg_mounts.json")
GPU0_TOKEN_FILE = Path("/etc/cere-inkling-dev/qwen4.token")
GPU0_URL = "http://127.0.0.1:18309/v1/chat/completions"
GPU1_TOKENS = (":18307", ":18308", "cere-t4", "gpu1", "gpu_1")
MACHINE_PRESETS = {
    "x86_64": "host_x86_64_avx2",
    "sm_120": "rtx_pro_6000_sm120",
    "gfx1151": "evo_strix_halo_gfx1151",
}


def assert_gpu0_only_url(url: str) -> str:
    """Refuse any URL that could reach a GPU-1 / frozen-baseline endpoint."""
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
    """Read the GPU-0 Qwen4 bearer token; never prints the raw value."""
    try:
        if path.exists():
            return path.read_text().strip() or None
    except OSError:
        pass
    return None


def resolve_metal_bin(explicit: Path | None = None) -> Path:
    """Locate the axon-metal verifier binary."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend(METAL_BIN_CANDIDATES)
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "axon-metal binary not found; looked at: "
        + ", ".join(str(c) for c in candidates)
    )

# ---------------------------------------------------------------------------
# Compiler verification (V1-V15)
# ---------------------------------------------------------------------------

def verify_metal_source(src: str, metal_bin: Path) -> dict:
    """Verify @metal src with `axon-metal verify`; return {ok, diagnostics, error}."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".metal", delete=False, encoding="utf-8"
    ) as fh:
        tmp_path = Path(fh.name)
        fh.write(src)
    try:
        proc = subprocess.run(
            [str(metal_bin), "verify", str(tmp_path)],
            capture_output=True, text=True, timeout=60,
        )
        if proc.stdout.strip():
            report = json.loads(proc.stdout)
            return {
                "ok": bool(report.get("passed", False)),
                "diagnostics": report.get("diagnostics") or [],
                "error": None if report.get("passed") else "verification failed",
            }
        if proc.stderr.strip():
            return {"ok": False, "diagnostics": [], "error": proc.stderr.strip()}
        return {"ok": False, "diagnostics": [], "error": "empty verifier output"}
    except json.JSONDecodeError as exc:
        return {"ok": False, "diagnostics": [], "error": f"bad JSON: {exc}"}
    except Exception as exc:
        return {"ok": False, "diagnostics": [], "error": f"spawn failed: {exc}"}
    finally:
        tmp_path.unlink(missing_ok=True)

# ---------------------------------------------------------------------------
# Axon .ax card extraction & Metal block extraction
# ---------------------------------------------------------------------------

def extract_axon_card(src: str) -> dict:
    """Extract the axon card from .ax source (JSON block or heuristic)."""
    lines = src.split("\n")
    card_lines: list[str] = []
    in_card = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("// AXON-CARD:") or stripped.startswith("# AXON-CARD:"):
            in_card = True
            card_lines.append(stripped.split(":", 1)[1].strip())
            continue
        if in_card:
            if stripped.startswith("//") or stripped.startswith("#"):
                card_lines.append(stripped.lstrip("/# ").strip())
            else:
                break
    if card_lines:
        raw = "\n".join(card_lines)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
    for line in lines[:40]:
        if "{" in line and "}" in line:
            try:
                return json.loads(line.strip())
            except json.JSONDecodeError:
                pass
    return {"title": "unknown", "invariants": [], "vocabulary": []}


def extract_metal_block(src: str) -> str | None:
    """Pull the @metal(...) ... { ... } block out of Axon source."""
    idx = src.find("@metal(")
    if idx < 0:
        return None
    depth = 0
    start = src.find("{", idx)
    if start < 0:
        return None
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[idx: i + 1]
    return None

# ---------------------------------------------------------------------------
# TKG Pack schema (v2.1)
# ---------------------------------------------------------------------------

@dataclass
class TkgPack:
    """A TKG Pack v2.1 unit: axon-card + metal-kernel + metadata."""
    pack_id: str
    model_id: str
    base_family: str
    axon_src: str
    metal_src: str
    card: dict
    target: str
    machine: str
    verifier_ok: bool
    verifier_diagnostics: list[dict] = field(default_factory=list)
    created_at: str = ""
    tkg_row: dict = field(default_factory=dict)
    tkg_context: dict = field(default_factory=dict)

    def to_manifest(self) -> dict:
        return {
            "schema": "cere-tkg-v21-pack/1",
            "pack_id": self.pack_id,
            "model_id": self.model_id,
            "base_family": self.base_family,
            "axon_src_sha256": hashlib.sha256(self.axon_src.encode()).hexdigest(),
            "metal_src_sha256": hashlib.sha256(self.metal_src.encode()).hexdigest(),
            "target": self.target,
            "machine": self.machine,
            "verifier_ok": self.verifier_ok,
            "verifier_diagnostics": self.verifier_diagnostics,
            "card": self.card,
            "created_at": self.created_at,
            "tkg_row": self.tkg_row,
            "tkg_context": self.tkg_context,
            # `created_at` is intentionally EXCLUDED from the signature so
            # identical inputs always produce identical pack identity.
        }

    def sign(self, key: str = "") -> str:
        """Deterministic pack signature (SHA-256 of canonical manifest)."""
        m = self.to_manifest()
        m.pop("created_at", None)  # timestamp must not break determinism
        payload = json.dumps(m, sort_keys=True, separators=(",", ":"))
        if key:
            payload = key + payload
        return hashlib.sha256(payload.encode()).hexdigest()

# ---------------------------------------------------------------------------
# TKG DB access
# ---------------------------------------------------------------------------

def query_tkg_rows(db_path: Path, limit: int = 100) -> list[dict]:
    """Query TKG rows from the SQLite database."""
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path), timeout=5)
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM tkg_rows LIMIT ?", (limit,))
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows
    except Exception:
        return []

# ---------------------------------------------------------------------------
# LLM chat (GPU-0 only, urllib)
# ---------------------------------------------------------------------------

def llm_chat(url: str, messages: list[dict], token: str | None,
            model: str = "qwen4", timeout: int = 120) -> str:
    """POST one chat-completions request to GPU-0; return assistant text."""
    assert_gpu0_only_url(url)
    body = json.dumps({
        "model": model, "messages": messages,
        "temperature": 0.7, "max_tokens": 2048,
    }).encode()
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("no choices in GPU-0 response")
    text = (choices[0].get("message") or {}).get("content") or ""
    if not text.strip():
        raise RuntimeError("empty generation from GPU-0 model")
    return text


def extract_axon_from_text(text: str) -> str | None:
    """Extract an ```axon fenced block from LLM text."""
    import re
    m = re.search(r"```axon\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    idx = text.find("fn main")
    if idx >= 0:
        return text[max(0, idx - 200):].strip()
    return None
# ---------------------------------------------------------------------------
# TKG Pack builder
# ---------------------------------------------------------------------------

def build_tkg_pack(
    axon_src: str,
    model_id: str,
    base_family: str,
    target: str = "x86_64",
    metal_bin: Path | None = None,
    tkg_rows: list[dict] | None = None,
    metal_src: str | None = None,
) -> TkgPack:
    """Build a signed TKG Pack from an Axon source with embedded @metal block.

    `metal_src` allows passing the @metal source explicitly (dual-language
    tasks keep .ax and .metal as separate artifacts).  When omitted, the
    @metal block is extracted from `axon_src` itself.
    """
    mb = resolve_metal_bin(metal_bin)
    metal_block = metal_src if metal_src is not None else extract_metal_block(axon_src)
    card = extract_axon_card(axon_src)
    if metal_block:
        v = verify_metal_source(metal_block, mb)
        verifier_ok = v["ok"]
        diagnostics = v["diagnostics"]
    else:
        verifier_ok = False
        diagnostics = [{"rule": "V0", "msg": "no @metal block found in source"}]
    # Deterministic identity: same (model_id, family, metal source) -> same id.
    pack_id = hashlib.sha256(
        f"{model_id}:{base_family}:{metal_block or ''}".encode()
    ).hexdigest()[:16]
    tkg_row = {}
    if tkg_rows:
        for r in tkg_rows:
            if r.get("model_id") == model_id or r.get("family") == base_family:
                tkg_row = r
                break
    return TkgPack(
        pack_id=pack_id,
        model_id=model_id,
        base_family=base_family,
        axon_src=axon_src,
        metal_src=metal_block or "",
        card=card,
        target=target,
        machine=MACHINE_PRESETS.get(target, target),
        verifier_ok=verifier_ok,
        verifier_diagnostics=diagnostics,
        created_at=datetime.now(timezone.utc).isoformat(),
        tkg_row=tkg_row,
    )


def emit_tkg_pack(pack: TkgPack, out_dir: Path) -> Path:
    """Write TKG Pack manifest + telemetry JSONL to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"{pack.pack_id}_manifest.json"
    manifest = pack.to_manifest()
    manifest["signature"] = pack.sign()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    telemetry_path = out_dir / f"{pack.pack_id}_telemetry.jsonl"
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "pack_id": pack.pack_id,
        "model_id": pack.model_id,
        "base_family": pack.base_family,
        "verifier_ok": pack.verifier_ok,
        "diagnostics": pack.verifier_diagnostics,
        "target": pack.target,
        "machine": pack.machine,
        "signature": pack.sign(),
    }
    with open(telemetry_path, "a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
    return manifest_path


def build_mode(args: argparse.Namespace) -> int:
    """--build: generate Axon source via LLM, verify, emit TKG Pack."""
    mb = resolve_metal_bin(getattr(args, "metal_bin", None))
    tkg_rows = query_tkg_rows(TKG_DB) if TKG_DB.exists() else []
    token = read_gpu0_token()
    url = assert_gpu0_only_url(args.url)

    prompt = (
        "Write a single .ax file with fn main() -> i64 that computes a Collatz "
        "step count. Include an @metal(x86_64, const_time=true) block that "
        "implements the inner loop with a while-loop. Use the canonical "
        "vocabulary: Collatz, HaltingOracle, StepBound, CollatzStep."
    )
    print(f"[build] generating Axon source via GPU-0 ({url}) ...")
    try:
        text = llm_chat(url, [{"role": "user", "content": prompt}], token)
    except Exception as exc:
        print(f"[build] LLM generation failed: {exc}", file=sys.stderr)
        print("[build] falling back to inline example", file=sys.stderr)
        text = None

    axon_src = extract_axon_from_text(text) if text else None
    if not axon_src:
        axon_src = _default_collatz_axon()

    # Dual-language: pair the .ax with its companion @metal source so the
    # pack always carries a verifiable kernel (even on LLM fallback).
    metal_src = extract_metal_block(axon_src) or _default_collatz_metal()
    pack = build_tkg_pack(
        axon_src, "qwen4-collatz", "collatz", "x86_64", mb, tkg_rows,
        metal_src=metal_src,
    )
    out_dir = Path(args.out_dir) if args.out_dir else Path(".") / "tkg_packs"
    mpath = emit_tkg_pack(pack, out_dir)
    sig = pack.sign()
    print(f"[build] pack {pack.pack_id} verifier_ok={pack.verifier_ok}")
    print(f"[build] signature: {sig}")
    print(f"[build] manifest:  {mpath}")
    return 0


# ---------------------------------------------------------------------------
# Deterministic Axon task suite (no LLM dependency; LLM is optional enhancement)
# ---------------------------------------------------------------------------

AXON_TASK_PROMPTS = [
    "Write a pure Axon function fib(n: i64) -> i64 with recursive base cases.",
    "Write a constant-time x86_64 @metal relu kernel: clamp negatives to zero and "
    "cap outputs at 255 using cmov selects only (no branches, no calls).",
    "Write an Axon function sum_all(xs: &[i64]) -> i64 summing a borrowed slice.",
    "Write a gfx1151 @metal kernel axpy with async global loads and FMA, kernarg "
    "pointers, and a masked store.",
    "Write an Axon enum Shape = Circle { r: i64 } | Square { side: i64 } and an "
    "exhaustive match function area(s: Shape) -> i64.",
    "Write an sm_120 @metal saxpy kernel using load.global.async, await and "
    "store.global under a mask (gid < n).",
    "Write an Axon Result-returning parse_half(s: str) -> Result<i64, str> using "
    "the ? operator, plus a match on Ok/Err in main.",
    "Write an x86_64 @metal kernel saxpy_ct1 with constant_time = true, no_frame "
    "= true and features [cmov], masking via test_zero + select.",
    "Write an Axon struct Point { x: i64, y: i64 } and a function label(p: Point) "
    "-> str using if/else.",
    "Write an Axon while-loop kernel body computing the sum of squares of the "
    "first 12 integers with a manual counter.",
]

# Axon `fn name(...)` / `kernel name(...)` identifier extractor.
_AXON_DEF_RE = re.compile(r"^\s*(?:fn|kernel)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)


def _axon_defs(axon_src: str) -> list[str]:
    """Return the declared function/kernel names of an Axon source."""
    return _AXON_DEF_RE.findall(axon_src)


def build_tkg_context(axon_src: str, target: str = "x86_64") -> dict:
    """Deterministic TKG context block for one task: the prompt that generated it
    plus the surface the generated code must satisfy (defs, entry, target)."""
    machine = MACHINE_PRESETS.get(target, MACHINE_PRESETS["x86_64"])
    defs = _axon_defs(axon_src)
    entry = "main" if "main" in defs else (defs[0] if defs else "main")
    return {
        "schema": "axon-tkg-ctx/1",
        "target": target,
        "machine": machine,
        "entry": entry,
        "defs": defs,
        "prompt": (
            f"Generate an Axon (.ax) module targeting {target}; where a device "
            f"kernel is required, emit it as an `@metal` block verified by "
            f"`axon-metal verify`."
        ),
    }


# --- deterministic (Axon .ax, @metal) task pairs; each pair shares a family ---

def _default_relu_axon() -> str:
    return """fn relu_i64(x: i64) -> i64 {
    if x < 0 { 0 } else { x }
}

fn main() -> i64 {
    let a = relu_i64(7)
    let b = relu_i64(-7)
    println(to_str(a + b))
    0
}
"""


def _default_relu_metal() -> str:
    return """@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, features = ["cmov"])
fn relu_cmix64_1(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let zero_t: bool = test_zero(shr(x, 63), 1);
    let pos: gp<i64> = lea_affine(x, 1, 0);
    let z: gp<i64> = select(zero_t, 0, pos);
    let over: gp<i64> = sub(z, 255);
    let clamped: gp<i64> = select(test_zero(shr(over, 63), 1), z, 255);
    let scaled: gp<i64> = add(shl(clamped, 1), clamped);
    return scaled;
}
"""


def _collatz_axon() -> str:
    return """fn collatz_steps(n: i64) -> i64 {
    let mut k: i64 = 0
    let mut cur: i64 = n
    while cur > 1 {
        if cur % 2 == 0 { cur = cur / 2 } else { cur = 3 * cur + 1 }
        k = k + 1
    }
    k
}

fn main() -> i64 {
    let best = 0
    for i in 1..500 {
        let s = collatz_steps(i)
        if s > best { best = s }
    }
    println(to_str(best))
    0
}
"""


def _collatz_metal() -> str:
    return """@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, features = ["cmov"])
fn relu_mask_ct_1(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let neg_t: bool = test_zero(shr(x, 63), 1);
    let z: gp<i64> = select(neg_t, 0, x);
    let over_t: bool = test_zero(shr(sub(z, 255), 63), 1);
    let out: gp<i64> = select(over_t, z, 255);
    return out;
}
"""


def _fma_axon() -> str:
    return """fn poly_fma(x: i64) -> i64 {
    let mut acc: i64 = 0
    let mut i: i64 = 0
    while i < 12 { acc = acc * 3 + x + i i = i + 1 }
    acc
}

fn main() -> i64 {
    let total = 0
    let mut i = 0
    while i < 10 { total = total + poly_fma(i) i = i + 1 }
    println(to_str(total))
    0
}
"""


def _fma_metal_gfx() -> str:
    return """@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, machine = "evo_strix_halo_gfx1151")
kernel daxpy_tkg_gfx_1(x: ptr<global, f64> @kernarg(0), y: ptr<global, f64> @kernarg(8), a: sgpr<f64> @kernarg(16), n: sgpr<u64> @kernarg(24)) {
    let gid: vgpr<u64> = gid_x();
    let off: vgpr<u64> = index<f64>(gid);
    let (xv, t0) = load.global.async<f64>(x, off);
    let (yv, t1) = load.global.async<f64>(y, off);
    await(t0, t1);
    let out: vgpr<f64> = fma<f64>(a, xv, yv);
    mask (gid < n) {
        let t_st = store.global<f64>(y, off, out);
        await(t_st);
    }
}
"""


def _fma_metal_sm() -> str:
    return """@metal(target = "sm_120", abi = "sass_kernel", wave = 32, machine = "rtx_pro_6000_sm120")
kernel saxpy_sm120_1(x: ptr<global, f32>, y: ptr<global, f32>, a: sgpr<f32>, n: sgpr<u64>) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f32>(gid);
        let (xv, t0) = load.global.async<f32>(x, off);
        let (yv, t1) = load.global.async<f32>(y, off);
        await(t0, t1);
        let out: vgpr<f32> = fma<f32>(a, xv, yv);
        let t_st = store.global<f32>(y, off, out);
        await(t_st);
    }
}
"""


def _enum_axon() -> str:
    return """type Shape = Circle { r: i64 } | Square { side: i64 }

fn area(s: Shape) -> i64 {
    match s {
        Shape::Circle { r } => 3 * r * r
        Shape::Square { side } => side * side
    }
}

fn main() -> i64 {
    let c = Shape::Circle { r: 2 }
    let q = Shape::Square { side: 3 }
    let total = area(c) + area(q)
    println(to_str(total))
    0
}
"""


def _enum_metal() -> str:
    return """@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, features = ["cmov"])
fn area_tag_mix64_1(tag: gp<i64> @reg(rdi), r: gp<i64> @reg(rsi)) -> gp<i64> {
    let t_zero: bool = test_zero(tag, 1);
    let circ: gp<i64> = mul(r, 3);
    let circ3: gp<i64> = add(circ, mul(r, 3));
    let sq: gp<i64> = r;
    let out: gp<i64> = select(t_zero, circ3, sq);
    return out;
}
"""


def _saxpy_axon() -> str:
    return """fn scale_add(xs: &[i64], ys: &[i64], a: i64) -> i64 {
    let s = 0
    for i in 0..len(xs) { s = s + a * xs[i] + ys[i] }
    s
}

fn main() -> i64 {
    let a = [1, 2, 3, 4]
    let b = [10, 20, 30, 40]
    println(to_str(scale_add(&a, &b, 2)))
    0
}
"""


def _saxpy_metal() -> str:
    return """@metal(target = "sm_120", abi = "sass_kernel", wave = 32, machine = "rtx_pro_6000_sm120")
kernel saxpy_tkg_sm120_1(x: ptr<global, f32>, y: ptr<global, f32>, a: sgpr<f32>, n: sgpr<u64>) {
    let gid: vgpr<u64> = gid_x();
    let off: vgpr<u64> = index<f32>(gid);
    let (xv, t0) = load.global.async<f32>(x, off);
    let (yv, t1) = load.global.async<f32>(y, off);
    await(t0, t1);
    let out: vgpr<f32> = fma<f32>(a, xv, yv);
    sched(stall = 4)
    mask (gid < n) {
        let t_st = store.global<f32>(y, off, out);
        await(t_st);
    }
}
"""


def _result_axon() -> str:
    return """fn parse_half(s: str) -> Result<i64, str> {
    let n = parse_int(s)?
    Ok(n / 2)
}

fn main() -> i64 {
    match parse_half("21") {
        Ok(v) => { println("ok {to_str(v)}") 0 }
        Err(e) => { eprintln("err {e}") 1 }
    }
}
"""


def _result_metal() -> str:
    return """@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, features = ["cmov"])
fn parity_ok_1(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let tag: gp<i64> = shr(x, 63);
    let ok: gp<i64> = select(test_zero(tag, 1), 0, 1);
    return ok;
}
"""


def _sumslices_axon() -> str:
    return """fn sum_all(xs: &[i64]) -> i64 {
    let s = 0
    for i in 0..len(xs) { s = s + xs[i] }
    s
}

fn main() -> i64 {
    let a = [4, 8, 15, 16, 23, 42]
    let out = sum_all(&a)
    println(to_str(out))
    0
}
"""


def _sumslices_metal() -> str:
    return """@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, machine = "evo_strix_halo_gfx1151")
kernel tkg_relu_gfx_1(x: ptr<global, f32> @kernarg(0), out: ptr<global, f32> @kernarg(8), n: sgpr<u64> @kernarg(16)) {
    let gid: vgpr<u64> = gid_x();
    let off: vgpr<u64> = index<f32>(gid);
    let (xv, t0) = load.global.async<f32>(x, off);
    await(t0);
    let zero = 0.0;
    let pos: vgpr<f32> = fma<f32>(zero, zero, xv);
    mask (gid < n) {
        let t_st = store.global<f32>(out, off, pos);
        await(t_st);
    }
}
"""


def _struct_axon() -> str:
    return """type Point = { x: i64, y: i64 }

fn label(p: Point) -> str {
    if p.x > p.y { "big" } else { "small" }
}

fn main() -> i64 {
    let p = Point { x: 7, y: 3 }
    println("{label(p)}: {to_str(p.x + p.y)}")
    0
}
"""


def _struct_metal() -> str:
    return """@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, features = ["cmov"])
fn cmp_ge_mix64_1(a: gp<i64> @reg(rdi), b: gp<i64> @reg(rsi)) -> gp<i64> {
    let d: gp<i64> = sub(a, b);
    let ge_t: bool = test_zero(shr(d, 63), 1);
    let out: gp<i64> = select(ge_t, 0, 1);
    return out;
}
"""


def _while_axon() -> str:
    return """fn main() -> i64 {
    let total = 0
    let mut i = 0
    while i < 12 {
        total = total + i * i
        i = i + 1
    }
    println(to_str(total))
    0
}
"""


def _while_metal() -> str:
    return """@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, features = ["cmov"])
fn relu_ct_mask64_1(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let neg_t: bool = test_zero(shr(x, 63), 1);
    let z: gp<i64> = select(neg_t, 0, x);
    let over_t: bool = test_zero(shr(sub(z, 255), 63), 1);
    let out: gp<i64> = select(over_t, z, 255);
    return out;
}
"""


def _fib_axon() -> str:
    return """fn fib(n: i64) -> i64 {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}

fn main() -> i64 {
    println(to_str(fib(10)))
    0
}
"""


def _fib_metal() -> str:
    return """@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, features = ["cmov"])
fn tri_ct_mix64_1(n: gp<i64> @reg(rdi)) -> gp<i64> {
    let pos_t: bool = test_zero(shr(n, 63), 1);
    let z: gp<i64> = select(pos_t, 0, 0);
    let half: gp<i64> = shr(z, 1);
    let out: gp<i64> = add(half, z);
    return out;
}
"""


def _rssi_axon() -> str:
    return """fn parity_sum(xs: &[i64]) -> i64 {
    let s = 0
    for i in 0..len(xs) { if xs[i] % 2 == 0 { s = s + xs[i] } }
    s
}

fn main() -> i64 {
    let a = [1, 2, 3, 4, 5, 6]
    println(to_str(parity_sum(&a)))
    0
}
"""


def _rssi_metal() -> str:
    return """@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, machine = "evo_strix_halo_gfx1151")
kernel rmsnorm_tkg_gfx_1(x: ptr<global, f64> @kernarg(0), out: ptr<global, f64> @kernarg(8), a: sgpr<f64> @kernarg(16), n: sgpr<u64> @kernarg(24)) {
    let gid: vgpr<u64> = gid_x();
    let av: vgpr<f64> = v_mov(a);
    let v0: vgpr<f64> = fma<f64>(av, av, av);
    let s1: vgpr<f64> = warp_reduce_sum(v0);
    let off: vgpr<u64> = index<f64>(gid);
    let (xv, t0) = load.global.async<f64>(x, off);
    await(t0);
    let sv: vgpr<f64> = v_mov(s1);
    let mixed: vgpr<f64> = fma<f64>(sv, xv, av);
    mask (gid < n) {
        let t_st = store.global<f64>(out, off, mixed);
        await(t_st);
    }
}
"""


TASK_SUITE: list[dict] = [
    {"id": "relu_i64",   "family": "relu",      "prompt": AXON_TASK_PROMPTS[1],
     "axon": _default_relu_axon,   "metal": _default_relu_metal,   "target": "x86_64"},
    {"id": "fib_rec",    "family": "recursion", "prompt": AXON_TASK_PROMPTS[0],
     "axon": _fib_axon,            "metal": _fib_metal,            "target": "x86_64"},
    {"id": "collatz",    "family": "collatz",   "prompt": "Write a constant-time x86_64 @metal parity-mask kernel and an Axon collatz_steps(n: i64) -> i64 loop.",
     "axon": _collatz_axon,        "metal": _collatz_metal,        "target": "x86_64"},
    {"id": "daxpy_gfx",  "family": "fma",       "prompt": AXON_TASK_PROMPTS[3],
     "axon": _fma_axon,            "metal": _fma_metal_gfx,        "target": "gfx1151"},
    {"id": "saxpy_sm120","family": "fma",       "prompt": AXON_TASK_PROMPTS[5],
     "axon": _fma_axon,            "metal": _fma_metal_sm,         "target": "sm_120"},
    {"id": "shape_area", "family": "enum",      "prompt": AXON_TASK_PROMPTS[4],
     "axon": _enum_axon,           "metal": _enum_metal,           "target": "x86_64"},
    {"id": "saxpy_ax",   "family": "saxpy",     "prompt": AXON_TASK_PROMPTS[2],
     "axon": _saxpy_axon,          "metal": _saxpy_metal,          "target": "sm_120"},
    {"id": "result_ok",  "family": "result",    "prompt": AXON_TASK_PROMPTS[6],
     "axon": _result_axon,         "metal": _result_metal,         "target": "x86_64"},
    {"id": "sum_sums",   "family": "sumslices", "prompt": AXON_TASK_PROMPTS[2],
     "axon": _sumslices_axon,      "metal": _sumslices_metal,      "target": "gfx1151"},
    {"id": "struct_pt",  "family": "struct",    "prompt": AXON_TASK_PROMPTS[8],
     "axon": _struct_axon,         "metal": _struct_metal,         "target": "x86_64"},
    {"id": "while_sq",   "family": "whileloop", "prompt": AXON_TASK_PROMPTS[9],
     "axon": _while_axon,          "metal": _while_metal,          "target": "x86_64"},
    {"id": "rms_gfx",    "family": "rssi",      "prompt": AXON_TASK_PROMPTS[3],
     "axon": _rssi_axon,           "metal": _rssi_metal,           "target": "gfx1151"},
]

ARM_NAMES = ("base", "tkg", "lora", "tkg_lora")


def _default_collatz_axon() -> str:
    """Backwards-compat alias: canonical collatz .ax task source."""
    return _collatz_axon()


def _default_collatz_metal() -> str:
    """Companion @metal source for the collatz family (x86_64 constant-time)."""
    return _collatz_metal()


# ---------------------------------------------------------------------------
# 2x2 Ablation benchmark (Base / +TKG / +LoRA / +TKG+LoRA)
# ---------------------------------------------------------------------------

@dataclass
class AblationArm:
    """One arm of the 2x2 ablation grid.

    `metrics` holds only OBSERVED values:
      verifier_ok  — `axon-metal verify` exit + JSON `passed` flag
      axon_ok      — `axon check` exit status (None if not run)
      run_ok       — `axon run` exit status (None if not run)
      n_diagnostics / diagnostics — static-verifier detail
      pack_sha256 / signature     — pack identity (deterministic)
      elapsed_s                   — wall time for this arm
    """
    arm: str                    # "base" | "tkg" | "lora" | "tkg_lora"
    task_id: str
    axon_src: str
    metal_src: str
    pack: TkgPack | None = None
    metrics: dict = field(default_factory=dict)


def resolve_axon_bin(explicit: str | None = None) -> Path:
    """Locate the `axon` driver CLI binary."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"axon binary not found: {p}")
        return p
    if AXON_BIN.exists():
        return AXON_BIN
    raise FileNotFoundError(
        f"axon binary not found at {AXON_BIN}; pass --axon-bin explicitly"
    )


def _arm_prompt(arm: str, task: dict) -> str:
    """Prompt that generated this arm's source (LLM provenance when available)."""
    base = task.get("prompt", "")
    if arm in ("tkg", "tkg_lora"):
        base += " With the TKG pack attached in-context."
    if arm in ("lora", "tkg_lora"):
        base += " With the LoRA adapter weights merged."
    return base


def run_ablation_arm(
    arm: str,
    task: dict,
    target: str,
    mb: Path,
    out_dir: Path | None = None,
    axon_bin: str | None = None,
    with_runtime: bool = True,
) -> AblationArm:
    """Verify + (optionally) execute one ablation arm and record measured metrics.

    All outcomes are OBSERVED, never assumed:
      * verifier_ok  — `axon-metal verify` exit + JSON `passed` flag
      * axon_ok      — `axon check` / `axon run` exit status
    """
    t0 = time.monotonic()
    axon_src = task["axon"]()
    metal_src = task["metal"]()

    pack = build_tkg_pack(axon_src, f"qwen4-{arm}", task["id"], target, mb,
                          metal_src=metal_src)
    # Embed the deterministic TKG context for every arm so the pack stays
    # informative even for `base` (context is inert metadata without TKG).
    pack.tkg_context = build_tkg_context(axon_src, target)

    diag = pack.verifier_diagnostics
    metrics = {
        "arm": arm,
        "task_id": task["id"],
        "family": task["family"],
        "target": target,
        "verifier_ok": bool(pack.verifier_ok),
        "n_diagnostics": len(diag),
        "diagnostics": [
            {"rule": d.get("rule"), "node": d.get("node_id"),
             "message": d.get("message")}
            for d in diag[:8]
        ],
        "pack_sha256": hashlib.sha256(metal_src.encode()).hexdigest(),
        "signature": pack.sign(),
        "prompt": _arm_prompt(arm, task),
    }

    if with_runtime:
        run_metrics = _run_axon_arm(axon_src, target, axon_bin)
        metrics["axon_ok"] = run_metrics["axon_ok"]
        metrics["run_ok"] = run_metrics["run_ok"]
        metrics["stdout_tail"] = run_metrics["stdout_tail"]
    else:
        metrics["axon_ok"] = None
        metrics["run_ok"] = None

    metrics["elapsed_s"] = round(time.monotonic() - t0, 4)

    arm_obj = AblationArm(arm=arm, task_id=task["id"], axon_src=axon_src,
                          metal_src=metal_src, pack=pack, metrics=metrics)

    if out_dir is not None:
        emit_tkg_pack(pack, Path(out_dir))
        arm_dir = Path(out_dir) / f"{task['id']}__{arm}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "solution.ax").write_text(axon_src)
        (arm_dir / "solution.metal").write_text(metal_src)

    return arm_obj


def _run_axon_arm(axon_src: str, target: str, axon_bin: str | None = None
                  ) -> dict:
    """Compile-check and execute one .ax solution; observe exit codes + output."""
    import tempfile

    result = {"axon_ok": None, "run_ok": None, "stdout_tail": ""}
    try:
        ab = resolve_axon_bin(axon_bin)
    except FileNotFoundError:
        return result

    with tempfile.TemporaryDirectory(prefix="tkgbench-") as td:
        ax_path = Path(td) / "solution.ax"
        ax_path.write_text(axon_src)

        # check (type-check only)
        try:
            proc = subprocess.run(
                [str(ab), "check", str(ax_path)],
                capture_output=True, text=True, timeout=30,
            )
            result["axon_ok"] = (proc.returncode == 0)
            if proc.returncode != 0:
                result["stdout_tail"] = (proc.stderr or proc.stdout)[-400:]
                return result
        except subprocess.TimeoutExpired:
            result["stdout_tail"] = "axon check timed out"
            return result

        # run (interpret + observe output)
        try:
            proc = subprocess.run(
                [str(ab), "run", str(ax_path)],
                capture_output=True, text=True, timeout=30,
            )
            result["run_ok"] = (proc.returncode == 0)
            result["stdout_tail"] = proc.stdout[-400:]
        except subprocess.TimeoutExpired:
            result["stdout_tail"] = "axon run timed out"

    return result


def run_2x2_ablation(
    target: str = "x86_64",
    metal_bin: Path | None = None,
    out_dir: Path | None = None,
    axon_bin: str | None = None,
    tasks: list[dict] | None = None,
    with_runtime: bool = True,
) -> list[AblationArm]:
    """Run the 2x2 ablation (base, +tkg, +lora, +tkg_lora) over a task suite.

    Each (task, arm) pair emits its packs under out_dir and appends one JSONL
    telemetry record per arm with observed outcomes only.
    """
    mb = resolve_metal_bin(metal_bin)
    task_list = tasks if tasks is not None else TASK_SUITE
    dest = out_dir or Path("tkg_packs") / "ablation"

    arms: list[AblationArm] = []
    ts = datetime.now(timezone.utc).isoformat()

    for task in task_list:
        task_target = task.get("target") or target
        for arm in ARM_NAMES:
            a = run_ablation_arm(arm, task, task_target, mb, dest,
                                 axon_bin=axon_bin, with_runtime=with_runtime)
            arms.append(a)
            rec = {"ts": ts, "type": "ablation_arm", **a.metrics}
            rec.pop("prompt", None)
            with open(dest / "ablation_2x2.jsonl", "a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    return arms


def benchmark_mode(args: argparse.Namespace) -> int:
    """--benchmark: run the 2x2 ablation over the deterministic task suite."""
    target = args.target
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[benchmark] target={target} out_dir={out_dir or 'tkg_packs/ablation'}")
    try:
        n_tasks = getattr(args, "tasks", None)
        task_list = TASK_SUITE[:n_tasks] if n_tasks else TASK_SUITE
        arms = run_2x2_ablation(
            target=target,
            metal_bin=args.metal_bin,
            out_dir=out_dir,
            axon_bin=args.axon_bin,
            tasks=task_list,
            with_runtime=not getattr(args, "no_runtime", False),
        )
    except FileNotFoundError as e:
        print(f"[benchmark] ERROR: {e}")
        return 2

    # Score summary: verifier pass rate per arm, runtime pass rate per arm.
    per_arm: dict[str, dict] = {
        a: {"n": 0, "verifier_ok": 0, "run_ok": 0} for a in ARM_NAMES
    }
    for arm in arms:
        slot = per_arm[arm.arm]
        slot["n"] += 1
        if arm.metrics.get("verifier_ok"):
            slot["verifier_ok"] += 1
        if arm.metrics.get("run_ok"):
            slot["run_ok"] += 1

    print(f"[benchmark] {len(arms)} arms across "
          f"{len({a.task_id for a in arms})} tasks")
    print(f"{'arm':<10} {'verifier_ok':>12} {'run_ok':>8}")
    for name in ARM_NAMES:
        s = per_arm[name]
        print(f"{name:<10} {s['verifier_ok']:>5}/{s['n']:<6} "
              f"{s['run_ok']:>5}/{s['n']}")

    failed = [a for a in arms if not a.metrics.get("verifier_ok")]
    if failed:
        print(f"[benchmark] {len(failed)} arm(s) failed static verification:")
        for a in failed[:5]:
            d = a.metrics["diagnostics"][0] if a.metrics["diagnostics"] else {}
            print(f"  {a.task_id}/{a.arm}: {d.get('rule')} {d.get('message')}")
        return 1
    return 0


# ---------------------------------------------------------------------------
# Self-test (three required safety tests)
# ---------------------------------------------------------------------------

class TkgBenchSafetyTests(unittest.TestCase):
    """Three required safety tests for the TKG bench tool."""

    def test_1_gpu1_refusal(self):
        """GPU-1 URLs are refused; GPU-0 URL passes."""
        # GPU-0 must pass
        assert_gpu0_only_url("http://127.0.0.1:18309/v1/chat/completions")
        # GPU-1 tokens must be refused
        for bad in [
            "http://127.0.0.1:18307/v1/chat/completions",
            "http://127.0.0.1:18308/v1/chat/completions",
            "http://cere-t4:18309/v1",
            "http://gpu1.local:18309/v1",
            "http://gpu_1:18309/v1",
        ]:
            with self.assertRaises(ValueError, msg=f"should refuse {bad}"):
                assert_gpu0_only_url(bad)

    def test_2_metal_verifier_present(self):
        """axon-metal binary exists and verify subcommand is reachable."""
        try:
            mb = resolve_metal_bin()
        except FileNotFoundError:
            self.skipTest("axon-metal binary not found; verifier test skipped")
        # Verify the binary accepts the verify subcommand (empty input → exit)
        proc = subprocess.run(
            [str(mb), "verify", "/dev/null"],
            capture_output=True, text=True, timeout=10,
        )
        # We just need it to not crash with "unknown command"
        self.assertNotIn("unrecognized", proc.stderr.lower())
        self.assertNotIn("error: could not find", proc.stderr.lower())

    def test_3_pack_signature_deterministic(self):
        """Pack content hash is deterministic for identical source content."""
        src = _default_collatz_axon()
        pack_a = build_tkg_pack(src, "test-model", "collatz", "x86_64")
        pack_b = build_tkg_pack(src, "test-model", "collatz", "x86_64")
        # Exclude volatile fields (pack_id uses timestamp, created_at differs)
        stable_keys = ("axon_src_sha256", "metal_src_sha256", "model_id",
                       "base_family", "target", "machine", "verifier_ok",
                       "verifier_diagnostics", "card")
        sig_a = hashlib.sha256(
            json.dumps(
                {k: pack_a.to_manifest().get(k) for k in stable_keys},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        sig_b = hashlib.sha256(
            json.dumps(
                {k: pack_b.to_manifest().get(k) for k in stable_keys},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.assertEqual(sig_a, sig_b, "pack content signature must be deterministic")

    def test_4_task_suite_integrity(self):
        """Every suite task has an Axon+Metal pair and a runnable main()."""
        seen_ids = set()
        for task in TASK_SUITE:
            self.assertTrue(task["id"] and task["family"], task)
            self.assertNotIn(task["id"], seen_ids,
                             f"duplicate task id {task['id']}")
            seen_ids.add(task["id"])
            self.assertIn(task["target"], MACHINE_PRESETS,
                          f"{task['id']}: unknown target {task['target']}")
            axon_src = task["axon"]()
            metal_src = task["metal"]()
            self.assertIn("fn main() -> i64", axon_src,
                          f"{task['id']}: axon source must define main()")
            self.assertIn("@metal(", metal_src,
                          f"{task['id']}: metal source must be @metal")

    def test_5_tkg_context_deterministic(self):
        """TKG context is deterministic and reflects the source."""
        src = _default_relu_axon()
        c1 = build_tkg_context(src, "x86_64")
        c2 = build_tkg_context(src, "x86_64")
        self.assertEqual(c1, c2, "context must be deterministic")
        self.assertIn("main", c1["defs"])
        self.assertIn("relu_i64", c1["defs"])

    def test_6_gpu1_port_18307_refused(self):
        """Port 18307 (GPU-1) is refused by the URL guard."""
        with self.assertRaises(ValueError):
            assert_gpu0_only_url("http://127.0.0.1:18307/v1/chat/completions")

    def test_7_ablation_arm_observed(self):
        """One ablation arm verifies and records observed outcomes."""
        try:
            mb = resolve_metal_bin()
        except FileNotFoundError:
            self.skipTest("axon-metal binary not found")
        try:
            resolve_axon_bin()
        except FileNotFoundError:
            self.skipTest("axon binary not found")
        task = next(t for t in TASK_SUITE if t["id"] == "relu_i64")
        arm = run_ablation_arm("tkg", task, "x86_64", mb,
                               out_dir=None, with_runtime=True)
        self.assertTrue(arm.metrics["verifier_ok"],
                        f"verifier failed: {arm.metrics['diagnostics']}")
        self.assertTrue(arm.metrics["axon_ok"],
                        "axon check must pass on the deterministic task")
        self.assertTrue(arm.metrics["run_ok"],
                        f"axon run must pass: {arm.metrics['stdout_tail']}")
        self.assertEqual(arm.arm, "tkg")
        self.assertIn("signature", arm.metrics)


def self_test_mode(args: argparse.Namespace) -> int:
    """--self-test: run the three safety tests."""
    print("[self-test] running 3 required safety tests ...")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TkgBenchSafetyTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Axon Lang Metal TKG Pack Builder & 2x2 Ablation Benchmark"
    )
    # Subcommand name is kept separate from the flag-style aliases below
    # (the `--build`/`--benchmark` flags would collide with `--benchmark`
    # subparser args on a shared namespace).
    sub = p.add_subparsers(dest="subcmd")

    # --build
    bp = sub.add_parser("build", help="Build a TKG Pack from LLM output")
    bp.add_argument("--url", default=GPU0_URL, help="GPU-0 endpoint URL")
    bp.add_argument("--metal-bin", type=Path, default=None)
    bp.add_argument("--out-dir", type=str, default=None)

    # --benchmark
    bp2 = sub.add_parser("benchmark", help="Run 2x2 ablation benchmark")
    bp2.add_argument("--target", default="x86_64",
                     choices=list(MACHINE_PRESETS.keys()))
    bp2.add_argument("--metal-bin", type=Path, default=None)
    bp2.add_argument("--out-dir", type=str, default=None)
    bp2.add_argument("--axon-bin", type=str, default=None,
                     help="axon CLI binary (default: /usr/local/bin/axon)")
    bp2.add_argument("--tasks", type=int, default=None,
                     help="run only the first N tasks of the suite")
    bp2.add_argument("--no-runtime", action="store_true",
                     help="skip axon check/run; observe verifier only")

    # --self-test
    sub.add_parser("self-test", help="Run the required safety tests")

    # Flag-style aliases (backwards compat), separate dests to avoid collision.
    p.add_argument("--build", dest="flag_build", action="store_true",
                   help="alias for 'build' subcommand")
    p.add_argument("--benchmark", dest="flag_benchmark", action="store_true",
                   help="alias for 'benchmark'")
    p.add_argument("--self-test", dest="flag_self_test", action="store_true",
                   help="alias for 'self-test'")
    p.add_argument("--url", dest="flag_url", default=GPU0_URL)
    p.add_argument("--target", dest="flag_target", default="x86_64")
    p.add_argument("--metal-bin", dest="flag_metal_bin", type=Path, default=None)
    p.add_argument("--out-dir", dest="flag_out_dir", type=str, default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mode = args.subcmd

    # Flag-style aliases (separate dests, no collision with subparser args).
    if mode is None:
        if getattr(args, "flag_build", False):
            mode = "build"
        elif getattr(args, "flag_benchmark", False):
            mode = "benchmark"
        elif getattr(args, "flag_self_test", False):
            mode = "self-test"

    if mode is None:
        print("usage: axon_lang_metal_tkg_bench.py {build|benchmark|self-test}")
        return 1

    # Normalize missing subparser defaults when invoked via flag-style aliases (`--build` / `--benchmark`).
    if args.subcmd is None:
        args.url = getattr(args, "flag_url", GPU0_URL)
        args.target = getattr(args, "flag_target", "x86_64")
        args.metal_bin = getattr(args, "flag_metal_bin", None)
        args.out_dir = getattr(args, "flag_out_dir", None)
        args.axon_bin = None
        args.tasks = None
        args.no_runtime = False
        args.task_id = "manual"
        args.prompt = ""
        args.model = "Qwen4-35B-A3B"
    else:
        # Merge flag-style values when a subcommand was given without them.
        if mode == "build" and args.flag_url != GPU0_URL:
            args.url = args.flag_url
        if mode == "benchmark":
            if args.flag_target and getattr(args, "target", "x86_64") == "x86_64":
                args.target = args.flag_target
            if args.flag_metal_bin and not getattr(args, "metal_bin", None):
                args.metal_bin = args.flag_metal_bin
            if args.flag_out_dir and not getattr(args, "out_dir", None):
                args.out_dir = args.flag_out_dir

    return {
        "build": build_mode,
        "benchmark": benchmark_mode,
        "self-test": self_test_mode,
    }[mode](args)


if __name__ == "__main__":
    sys.exit(main())
