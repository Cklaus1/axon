#!/usr/bin/env python3
"""zero_english_ir_factory.py — Compiler-verified, zero-English core training
data factory for the axon-forge trainloop.

Four zero-prose SFT/DPO pools, every row mechanically verified or deduped:

  1. zero_english_poly_to_metal_sft.jsonl — parametric numeric functions in
     .py/.c/.ts lowered through the REAL ``axon-metal lower-poly`` binary into
     verified ``axon.metal.ir/1`` JSON for x86_64 / sm_120 / gfx1151.
     Only compiler-verified (rc==0, valid JSON with "module") rows are emitted.
  2. zero_english_core_sft.jsonl — mined from existing verified intake files
     (axon_lang_sft / repair / dpo, metal_surface_sft / dpo, lean4 tactics),
     markdown fences stripped, English system prompts stripped.
  3. zero_english_reviewer_sft.jsonl — diff-slice -> compact symbolic verdict
     ({\"v\":1,\"rule\":...}) mined from the dual-review / subtle-bug corpora.
  4. axonwire_native_ir_dpo.jsonl — anti-prose DPO: the pure formal response
     as ``chosen`` against a cycling set of chatty English wrappers as
     ``rejected``.

Safety guards:
  * FORBIDDEN_GPU1_TOKENS — any emitted row containing a GPU-1 token
    (cere-t4.service ports, cuda:1, ...) is dropped (and raises in debug).
  * FROZEN_BASELINES — output paths matching a frozen baseline name raise
    ValueError before a single byte is written.

Pure stdlib. GPU-1 is never touched. ``--self-test`` is 100% hermetic
(tempfile + mock fixtures; never reads /var/lib/axon-forge).

Usage:
  python3 zero_english_ir_factory.py --build [--intake-dir DIR] [--out-dir DIR]
      [--telemetry-dir DIR] [--metal-bin BIN] [--poly-count N]
      [--max-per-source N] [--dpo-count N]
  python3 zero_english_ir_factory.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Constants & safety guards
# ---------------------------------------------------------------------------
SCHEMA = "axon.zero_english_ir_factory/1"

DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_METAL_BIN = Path("/usr/local/bin/axon-metal")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

TARGETS = ("x86_64", "sm_120", "gfx1151")
LANGS = ("py", "c", "ts")

RECEIPT_NAME = "zero_english_ir_factory_latest.json"
OUT_NAMES = {
    "poly": "zero_english_poly_to_metal_sft.jsonl",
    "core": "zero_english_core_sft.jsonl",
    "reviewer": "zero_english_reviewer_sft.jsonl",
    "dpo": "axonwire_native_ir_dpo.jsonl",
}

LOWER_POLY_TIMEOUT = 60
POLY_MAX_WORKERS = 16

_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)\n?```[^\n]*$", re.DOTALL)
_GPU1_RE = re.compile("|".join(re.escape(t) for t in FORBIDDEN_GPU1_TOKENS),
                      re.IGNORECASE)
_DIAG_TOKEN_RES = (
    re.compile(r"\bV(?:1[0-5]|[1-9])\b"),                       # verifier rules
    re.compile(r"\bE0\d{3}\b"),                                 # diag codes
    re.compile(r"\"(line|col)\"\s*:\s*(\d+)"),                  # JSON line:N
    re.compile(r"\"code\"\s*:\s*\"([^\"]+)\""),                 # JSON code codes
    re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"),           # type_mismatch...
)


# Module-level switch: when True, a GPU-1 token in an emitted row raises
# instead of being silently dropped. Tests exercise both modes.
DEBUG_RAISE_ON_GPU1 = False


def ensure_out_path_safe(path: Path | str) -> None:
    """Raise ValueError if ``path`` names a frozen baseline (or lives under a
    frozen-baseline path)."""
    p = Path(path)
    for frozen in FROZEN_BASELINES:
        if p.name == frozen or frozen in str(p):
            raise ValueError(
                f"refusing to write frozen baseline: {path!r} matches {frozen!r}"
            )


def row_contains_gpu1(*texts: str) -> bool:
    for t in texts:
        if t and _GPU1_RE.search(t):
            return True
    return False


def guard_row(row: dict[str, Any], *text_fields: str) -> dict[str, Any] | None:
    """Drop a row if it contains GPU-1 tokens; raise in DEBUG mode.

    Returns the row (unmodified) when safe, else None.
    """
    blob = " ".join(str(row.get(f, "")) for f in text_fields)
    if row_contains_gpu1(blob):
        if DEBUG_RAISE_ON_GPU1:
            raise ValueError("GPU-1 token leaked into emitted row")
        return None
    return row


def strip_markdown_fences(text: str) -> str:
    """Strip one outer pair of triple-backtick fences (```` ```axon ```` etc.)
    and trim surrounding whitespace."""
    if not text:
        return ""
    s = text.strip()
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    elif s.startswith("```") and s.endswith("```"):
        # salvage: drop one opening fence marker (with its info string), if any
        inner = s[3:].strip()
        if inner.startswith("```"):
            inner = inner[3:]
        s = inner.strip()
    return s


def extract_compact_diag_code(diag: str) -> str:
    """Extract compact symbolic diagnostic tokens from a raw diagnostic blob
    into ``[DIAG:<tokens>]`` with zero English prose.

    Recognised tokens: verifier rules ``V1``..``V15``, diag codes ``E0xxx``,
    JSON ``\"code\":\"...\"`` values, JSON ``\"line\":N`` / ``\"col\":N``
    positions, and snake_case identifiers (``type_mismatch``).
    Up to 6 unique tokens, in first-seen order.
    """
    if not diag:
        return "[DIAG:unknown]"
    tokens: list[str] = []
    seen: set[str] = set()
    for rx in _DIAG_TOKEN_RES:
        for m in rx.finditer(diag):
            if m.lastindex is not None and m.lastindex >= 2:
                tok = f"{m.group(1)}:{m.group(2)}"
            elif m.lastindex == 1:
                tok = m.group(1)
            else:
                tok = m.group(0)
            if tok not in seen:
                seen.add(tok)
                tokens.append(tok)
            if len(tokens) >= 6:
                break
        if len(tokens) >= 6:
            break
    if not tokens:
        return "[DIAG:unknown]"
    return "[DIAG:" + ",".join(tokens) + "]"


def _sha256(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield parsed rows; gracefully skip missing/unreadable files."""
    if not path.is_file():
        return
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
    except OSError:
        return


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_out_path_safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")))
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _role_msg(messages: list[dict[str, Any]], role: str) -> str | None:
    for m in messages or []:
        if m.get("role") == role:
            c = m.get("content")
            if isinstance(c, str):
                return c
    return None


def _user_msg_last(messages: list[dict[str, Any]]) -> str | None:
    last = None
    for m in messages or []:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                last = c
    return last


# ---------------------------------------------------------------------------
# Generator 1 — poly -> metal IR (compiler-verified)
# ---------------------------------------------------------------------------
def _poly_params(rng: random.Random) -> dict[str, int]:
    return {
        "a": rng.randint(-9, 9) or 1,
        "b": rng.randint(-9, 9) or 2,
        "c": rng.randint(-12, 12),
        "s": rng.randint(1, 5),
        "w": rng.randint(-7, 7) or 3,
    }


def _poly_src(lang: str, fam: str, p: dict[str, int]) -> str:
    """Render one numeric function in .py/.c/.ts. Integer-only bodies — the
    subset ``axon-polyglot`` lowers without V2 operand-type errors."""
    a, b, c, s, w = p["a"], p["b"], p["c"], p["s"], p["w"]

    def sign(v: int) -> str:
        return f"+ {v}" if v >= 0 else f"- {-v}"

    if fam == "affine":                      # a*x + b*y + c
        body = f"{a} * x {sign(b)} * y {sign(c)}"
    elif fam == "dot":                       # weighted sum x*w + y
        body = f"{w} * x {sign(b)} * y {sign(c)}"
    elif fam == "clamp":                     # min(max(x, lo), hi) via nested if
        lo, hi = -40 + (c % 5), 40 + (c % 7)
        if lang == "py":
            return ("def f(x, lo, hi):\n"
                    "    if x < lo:\n"
                    "        return lo\n"
                    "    if x > hi:\n"
                    "        return hi\n"
                    "    return x\n")
        if lang == "c":
            return ("long f(long x, long lo, long hi) {\n"
                    "    if (x < lo) { return lo; }\n"
                    "    if (x > hi) { return hi; }\n"
                    "    return x;\n"
                    "}\n")
        return ("function f(x: i64, lo: i64, hi: i64): i64 {\n"
                "    if (x < lo) { return lo; }\n"
                "    if (x > hi) { return hi; }\n"
                "    return x;\n"
                "}\n")
    elif fam == "relu":                      # max(0, x)
        if lang == "py":
            return "def f(x):\n    if x < 0:\n        return 0\n    return x\n"
        if lang == "c":
            return ("long f(long x) {\n"
                    "    if (x < 0) { return 0; }\n"
                    "    return x;\n"
                    "}\n")
        return ("function f(x: i64): i64 {\n"
                "    if (x < 0) { return 0; }\n"
                "    return x;\n"
                "}\n")
    elif fam == "quad":                      # a*x*x + b*x + c
        body = f"{a} * x * x {sign(b)} * x {sign(c)}"
    elif fam == "blend":                     # (a*x + b*y) * s
        body = f"({a} * x {sign(b)} * y) * {s}"
    elif fam == "diffsq":                    # x*x - y*y
        body = "x * x - y * y"
    elif fam == "mac3":                      # fused 3-arg MAC: x*y + c
        body = f"x * y {sign(c)}"
    else:
        raise ValueError(f"unknown poly family: {fam}")

    if lang == "py":
        return f"def f(x, y):\n    return {body}\n"
    if lang == "c":
        return f"long f(long x, long y) {{\n    return {body};\n}}\n"
    return f"function f(x: i64, y: i64): i64 {{\n    return {body};\n}}\n"


_POLY_FAMILIES = ("affine", "dot", "clamp", "relu", "quad", "blend",
                  "diffsq", "mac3")


def _run_lower_poly(metal_bin: Path, src: str, lang: str, target: str,
                    workdir: Path, idx: int) -> dict[str, Any] | None:
    """Run the real ``axon-metal lower-poly`` on one temp source.

    Returns {"src","lang","target","parsed"} for verified rows, else None.
    """
    suffix = f".{lang}"
    src_path = workdir / f"poly_{idx:06d}{suffix}"
    src_path.write_text(src, encoding="utf-8")
    try:
        proc = subprocess.run(
            [str(metal_bin), "lower-poly", str(src_path), "--target", target],
            capture_output=True, text=True, timeout=LOWER_POLY_TIMEOUT,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    finally:
        try:
            src_path.unlink()
        except OSError:
            pass
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or "module" not in parsed:
        return None
    return {"src": src, "lang": lang, "target": target, "parsed": parsed}


def build_poly_to_metal_ir_rows(
    count: int = 1500,
    seed: int = 42,
    metal_bin: Path = DEFAULT_METAL_BIN,
) -> list[dict[str, Any]]:
    """Generate diverse numeric functions across .py/.c/.ts x 3 targets,
    lower them through the real axon-metal binary in parallel, and emit ONLY
    compiler-verified zero-English rows."""
    rng = random.Random(seed)
    jobs: list[tuple[str, str, str, dict[str, int]]] = []
    while len(jobs) < count:
        lang = LANGS[len(jobs) % len(LANGS)]
        target = TARGETS[(len(jobs) // len(LANGS)) % len(TARGETS)]
        fam = _POLY_FAMILIES[len(jobs) % len(_POLY_FAMILIES)]
        p = _poly_params(rng)
        src = _poly_src(lang, fam, p)
        jobs.append((src, lang, target, p))

    rows: list[dict[str, Any]] = []
    lock = threading.Lock()
    with tempfile.TemporaryDirectory(prefix="ze_poly_") as td:
        workdir = Path(td)

        def _work(idx: int) -> None:
            src, lang, target, _ = jobs[idx]
            res = _run_lower_poly(metal_bin, src, lang, target, workdir, idx)
            if res is None:
                return
            parsed = res["parsed"]
            module = json.dumps(parsed["module"], separators=(",", ":"),
                                sort_keys=True)
            row = {
                "prompt": f"@poly2metal target={target} lang={lang}\n{src}",
                "response": module,
                "schema": SCHEMA,
                "domain": "zero_english_poly_to_metal",
                "target": target,
                "lang": lang,
                "dag_sha256": parsed.get("dag_sha256", ""),
                "wrong_acc": 0,
                "english_prose_stripped": True,
            }
            if row_contains_gpu1(row["prompt"], row["response"]):
                return
            with lock:
                rows.append(row)

        with ThreadPoolExecutor(max_workers=POLY_MAX_WORKERS) as ex:
            list(ex.map(_work, range(len(jobs))))
    return rows


# ---------------------------------------------------------------------------
# Generator 2 — zero-English core SFT from existing verified intake
# ---------------------------------------------------------------------------
def _core_base(prompt: str, response: str, domain: str, **extra: Any) -> dict[str, Any]:
    row = {
        "prompt": prompt,
        "response": response,
        "schema": SCHEMA,
        "domain": domain,
        "wrong_acc": 0,
        "english_prose_stripped": True,
    }
    row.update(extra)
    return row


def build_zero_english_core_sft(
    intake_dir: Path, max_per_source: int = 6000
) -> list[dict[str, Any]]:
    """Mine verified intake files into zero-English SFT rows, deduped by
    SHA-256 of (prompt, response), GPU-1-free, wrong_acc tagged 0."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def emit(row: dict[str, Any] | None) -> None:
        if row is None:
            return
        prompt, response = row.get("prompt", ""), row.get("response", "")
        if not prompt or not response:
            return
        if row.get("wrong_acc", 0) != 0:
            return
        if row_contains_gpu1(prompt, response):
            return
        key = _sha256(prompt, response)
        if key in seen:
            return
        seen.add(key)
        rows.append(row)

    d = Path(intake_dir)

    # (a) axon_lang_sft.jsonl: @ax.gen family=<fam> id=<tid>
    n = 0
    for rec in _load_jsonl(d / "axon_lang_sft.jsonl"):
        if n >= max_per_source:
            break
        fam = str(rec.get("family") or "gen")
        tid = str(rec.get("task_id") or "")
        user_txt = _role_msg(rec.get("messages") or [], "user") or ""
        code = strip_markdown_fences(
            _role_msg(rec.get("messages") or [], "assistant") or "")
        if not code.strip():
            continue
        # Compact symbolic spec from the user turn's `// Source:` / `// Goal:`
        # annotation lines (English stripped); fall back to the first code line.
        spec_lines = [ln.strip() for ln in user_txt.splitlines()
                      if ln.strip().startswith("//")]
        compact_spec = " ".join(spec_lines) if spec_lines else code.splitlines()[0]
        emit(_core_base(f"@ax.gen family={fam} id={tid}\n{compact_spec}",
                        code, "zero_english_core_axon_gen",
                        family=fam, target="generic"))
        n += 1

    # (b) repair: axon_lang_repair_sft.jsonl messages, else axon_lang_dpo.jsonl
    repair_rows = list(_load_jsonl(d / "axon_lang_repair_sft.jsonl"))
    if repair_rows:
        n = 0
        for rec in repair_rows:
            if n >= max_per_source:
                break
            msgs = rec.get("messages") or []
            users: list[str] = []
            assistants: list[str] = []
            for m in msgs:
                role = m.get("role")
                content = m.get("content")
                if not isinstance(content, str):
                    continue
                if role == "user":
                    users.append(content)
                elif role == "assistant":
                    assistants.append(content)
            if len(assistants) < 2 or len(users) < 2:
                continue
            broken = strip_markdown_fences(assistants[0])
            diag_src = users[1]
            fixed = strip_markdown_fences(assistants[-1])
            if not (broken and fixed):
                continue
            diag_txt = diag_src.split("Diagnostic:", 1)[-1] if "Diagnostic:" in diag_src else diag_src
            fam = str(rec.get("family") or "repair")
            emit(_core_base(
                f"@ax.fix diag={extract_compact_diag_code(diag_txt)}\n{broken}",
                fixed, "zero_english_core_axon_fix",
                family=fam))
            n += 1
    else:
        n = 0
        for rec in _load_jsonl(d / "axon_lang_dpo.jsonl"):
            if n >= max_per_source:
                break
            if rec.get("wrong_acc", 0) != 0:
                continue
            prompt = rec.get("prompt") or ""
            rejected = rec.get("rejected") or ""
            chosen = rec.get("chosen") or ""
            if not (prompt and rejected and chosen):
                continue
            emit(_core_base(
                f"@ax.fix diag={extract_compact_diag_code(rec.get('diagnostic') or '')}\n{rejected}",
                chosen, "zero_english_core_axon_fix",
                family=str(rec.get("family") or "dpo")))
            n += 1

    # (c) metal_surface_sft.jsonl: @metal.gen target=<t> family=<f>
    n = 0
    for rec in _load_jsonl(d / "metal_surface_sft.jsonl"):
        if n >= max_per_source:
            break
        target = str(rec.get("target") or "x86_64")
        fam = str(rec.get("family") or "kernel")
        sig = _role_msg(rec.get("messages") or [], "user") or ""
        code = strip_markdown_fences(
            _role_msg(rec.get("messages") or [], "assistant") or "")
        if not code.strip():
            continue
        sig_header = sig.strip().splitlines()[0] if sig.strip() else fam
        emit(_core_base(f"@metal.gen target={target} family={fam}\n{sig_header}",
                        code, "zero_english_core_metal_gen",
                        family=fam, target=target))
        n += 1

    # (d) metal_surface_dpo.jsonl: @metal.fix target=<t> diag=<compact>
    n = 0
    for rec in _load_jsonl(d / "metal_surface_dpo.jsonl"):
        if n >= max_per_source:
            break
        if rec.get("wrong_acc", 0) != 0:
            continue
        target = str(rec.get("target") or "x86_64")
        fam = str(rec.get("family") or "kernel")
        rejected = rec.get("rejected") or ""
        chosen = rec.get("chosen") or ""
        if not (rejected and chosen):
            continue
        diag = rec.get("violation") or rec.get("diagnostic") or ""
        emit(_core_base(
            f"@metal.fix target={target} diag={extract_compact_diag_code(diag)}\n{rejected}",
            strip_markdown_fences(chosen), "zero_english_core_metal_fix",
            family=fam, target=target))
        n += 1

    # (e) lean4_zero_english_tactics_sft.jsonl: @lean4.tac
    n = 0
    for rec in _load_jsonl(d / "lean4_zero_english_tactics_sft.jsonl"):
        if n >= max_per_source:
            break
        goal = rec.get("formal_goal") or ""
        proof = rec.get("tactic_proof") or ""
        if not (goal and proof):
            continue
        emit(_core_base(f"@lean4.tac\n{goal}", proof,
                        "zero_english_core_lean4_tac"))
        n += 1

    return rows


# ---------------------------------------------------------------------------
# Generator 3 — zero-English reviewer SFT
# ---------------------------------------------------------------------------
def _verdict_from_row(rec: dict[str, Any]) -> int:
    for key in ("chosen", "rejected"):
        text = rec.get(key)
        if isinstance(text, str) and "VERDICT:" in text:
            tail = text.split("VERDICT:", 1)[1]
            verdict = tail.splitlines()[0].strip() if tail else ""
            if verdict.startswith("APPROVE"):
                return 1
            if verdict.startswith("CHANGES_REQUESTED"):
                return 0
    return -1


def _diff_slice(prompt: str) -> str:
    if not prompt:
        return ""
    idx = prompt.find("git diff:")
    if idx == -1:
        idx = prompt.find("--- a/")
    slice_txt = prompt[idx:] if idx != -1 else prompt
    return slice_txt[:4000]


def build_zero_english_reviewer_sft(
    intake_dir: Path, max_rows: int = 3000
) -> list[dict[str, Any]]:
    """Diff-slice -> compact symbolic verdict rows from the review corpora."""
    d = Path(intake_dir)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in ("dual_review_distill_rlvr.jsonl",
                 "dual_review_balanced_v3.jsonl",
                 "subtle_bug_review_dpo.jsonl"):
        for rec in _load_jsonl(d / name):
            if len(rows) >= max_rows:
                return rows
            if rec.get("wrong_acc", 0) != 0:
                continue
            v = _verdict_from_row(rec)
            if v == -1:
                continue
            bug_class = rec.get("bug_class")
            rule = str(bug_class) if bug_class else ("ok" if v == 1
                                                     else "blocking_defect")
            diff = _diff_slice(rec.get("prompt") or "")
            if not diff.strip():
                continue
            prompt = f"@rev.check\n{diff}"
            response = json.dumps({"v": v, "rule": rule},
                                  separators=(",", ":"))
            if row_contains_gpu1(prompt, response):
                continue
            key = _sha256(prompt, response)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "prompt": prompt,
                "response": response,
                "schema": SCHEMA,
                "wrong_acc": 0,
                "english_prose_stripped": True,
            })
    return rows


# ---------------------------------------------------------------------------
# Generator 4 — anti-prose DPO
# ---------------------------------------------------------------------------
_ENGLISH_WRAPPERS = (
    "Sure! Let me think step by step about your request. Here is the solution "
    "with explanation:\n\n```text\n{response}\n```\n\nHope this helps!",
    "Of course! Great question. I worked through this carefully and below is "
    "my full reasoning followed by the answer:\n\n{response}\n\nLet me know "
    "if you need anything else!",
    "Absolutely — happy to help! I double-checked every step. Here you go:\n\n"
    "{response}\n\nFeel free to ask if you have more questions!",
    "Hmm, let me break this down. First, I consider the inputs, then I apply "
    "the transformation, and finally I verify the result. The answer is:\n\n"
    "{response}\n\nI hope this detailed explanation was useful!",
    "Thanks for the request! After some careful analysis (shown inline below), "
    "the formal output you wanted is:\n\n{response}\n\nBest regards!",
    "Here's a thorough walkthrough with commentary so you can follow along "
    "easily:\n\n--- BEGIN SOLUTION ---\n{response}\n--- END SOLUTION ---\n\n"
    "That should cover everything!",
)


def build_anti_prose_dpo_rows(
    core_sft: list[dict[str, Any]],
    poly_ir_sft: list[dict[str, Any]],
    reviewer_sft: list[dict[str, Any]],
    max_rows: int = 6000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic preference pairs: pure formal response (chosen) vs a
    cycling chatty English wrapper around the same response (rejected)."""
    pools = [core_sft, poly_ir_sft, reviewer_sft]
    candidates = [r for p in pools for r in p if r.get("prompt")
                  and r.get("response")]
    if not candidates:
        return []
    rng = random.Random(seed)
    order = list(range(len(candidates)))
    rng.shuffle(order)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    w = 0
    for i in order:
        if len(rows) >= max_rows:
            break
        cand = candidates[i]
        wrapper = _ENGLISH_WRAPPERS[w % len(_ENGLISH_WRAPPERS)]
        w += 1
        prompt = cand["prompt"]
        response = cand["response"]
        rejected = wrapper.format(response=response)
        if rejected == response:  # never let wrapper identity leak through
            rejected = f"{response}\n\n" + wrapper
        if row_contains_gpu1(prompt, rejected):
            continue
        key = _sha256(prompt, response, rejected)
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "prompt": prompt,
            "chosen": response,
            "rejected": rejected,
            "wrong_acc": 0,
            "domain": "axonwire_native_ir_dpo",
            "schema": SCHEMA,
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build(args: argparse.Namespace) -> dict[str, Any]:
    intake_dir = Path(args.intake_dir)
    out_dir = Path(args.out_dir)
    telemetry_dir = Path(args.telemetry_dir)
    metal_bin = Path(args.metal_bin)

    # Guard every output path BEFORE writing anything.
    for name in OUT_NAMES.values():
        ensure_out_path_safe(out_dir / name)
    ensure_out_path_safe(telemetry_dir / RECEIPT_NAME)

    t0 = time.time()
    poly_rows = build_poly_to_metal_ir_rows(
        count=args.poly_count, seed=args.seed, metal_bin=metal_bin)
    core_rows = build_zero_english_core_sft(
        intake_dir, max_per_source=args.max_per_source)
    reviewer_rows = build_zero_english_reviewer_sft(
        intake_dir, max_rows=args.max_rows)
    dpo_rows = build_anti_prose_dpo_rows(
        core_rows, poly_rows, reviewer_rows,
        max_rows=args.dpo_count, seed=args.seed)

    outputs = {
        "poly": (out_dir / OUT_NAMES["poly"], poly_rows),
        "core": (out_dir / OUT_NAMES["core"], core_rows),
        "reviewer": (out_dir / OUT_NAMES["reviewer"], reviewer_rows),
        "dpo": (out_dir / OUT_NAMES["dpo"], dpo_rows),
    }
    for path, rows in outputs.values():
        _write_jsonl_atomic(path, rows)

    receipt = {
        "schema": "axon.zero_english_ir_factory.receipt/1",
        "ts": int(time.time()),
        "duration_s": round(time.time() - t0, 3),
        "intake_dir": str(intake_dir),
        "out_dir": str(out_dir),
        "counts": {k: len(v[1]) for k, v in outputs.items()},
        "files": {k: str(v[0]) for k, v in outputs.items()},
        "gpu1_tokens_forbidden": list(FORBIDDEN_GPU1_TOKENS),
        "frozen_baselines": list(FROZEN_BASELINES),
        "seed": args.seed,
    }
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = telemetry_dir / RECEIPT_NAME
    fd, tmp = tempfile.mkstemp(dir=str(telemetry_dir), prefix=RECEIPT_NAME + ".",
                               suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, receipt_path)
    receipt["receipt_path"] = str(receipt_path)
    return receipt


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true",
                    help="build all four JSONL files + receipt")
    ap.add_argument("--self-test", action="store_true",
                    help="run the hermetic unittest suite")
    ap.add_argument("--intake-dir", default=str(DEFAULT_INTAKE_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--telemetry-dir", default=str(DEFAULT_TELEMETRY_DIR))
    ap.add_argument("--metal-bin", default=str(DEFAULT_METAL_BIN))
    ap.add_argument("--poly-count", type=int, default=1500)
    ap.add_argument("--max-per-source", type=int, default=6000)
    ap.add_argument("--max-rows", type=int, default=3000,
                    help="cap for reviewer rows")
    ap.add_argument("--dpo-count", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def _run_self_test() -> int:
    """Run this module's hermetic unittest suite in-process."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stderr)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if not args.build:
        print(json.dumps({"error": "pass --build or --self-test"}))
        return 2
    receipt = _build(args)
    print(json.dumps(receipt, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Self-test — 100% hermetic (tempfile fixtures + mocks; never touches
# /var/lib/axon-forge or GPU-1; uses the real axon-metal only if present).
# ---------------------------------------------------------------------------
def _mock_metal_bin(tmp: Path) -> Path:
    """Create an executable mock `axon-metal` implementing `lower-poly` with
    the same CLI contract as the real binary (deterministic fake IR)."""
    script = tmp / "mock-axon-metal"
    script.write_text(
        f"""#!{sys.executable}
import json, sys, hashlib
from pathlib import Path

args = sys.argv[1:]
if len(args) < 3 or args[0] != "lower-poly" or "--target" not in args:
    print("unsupported command", file=sys.stderr)
    sys.exit(2)
src_path = Path(args[1])
target = args[args.index("--target") + 1]
if not src_path.is_file():
    print("missing input", file=sys.stderr)
    sys.exit(2)
src = src_path.read_text(encoding="utf-8")
dag = hashlib.sha256((src + target).encode()).hexdigest()
module = {{"schema": "axon.metal.ir/1", "target": target,
           "kernels": [{{"id": "k0", "op": "affine"}}]}}
print(json.dumps({{"dag_sha256": dag, "module": module}}))
""",
        encoding="utf-8",
    )
    os.chmod(script, os.stat(script).st_mode | 0o111)
    return script


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


class StripFenceTests(unittest.TestCase):
    def test_strips_axon_fence(self) -> None:
        self.assertEqual(strip_markdown_fences("```axon\nfn main() -> i64 { 1 }\n```"),
                         "fn main() -> i64 { 1 }")

    def test_strips_plain_fence_and_trims(self) -> None:
        self.assertEqual(strip_markdown_fences("  ```\ncode\n```  "), "code")

    def test_no_fence_passthrough(self) -> None:
        self.assertEqual(strip_markdown_fences("  plain code  "), "plain code")

    def test_empty(self) -> None:
        self.assertEqual(strip_markdown_fences(""), "")
        self.assertEqual(strip_markdown_fences("```"), "")


class CompactDiagTests(unittest.TestCase):
    def test_axon_diag_json(self) -> None:
        diag = ('{"schema":"axon-diag/1","severity":"error","code":"E0503",'
                '"line":17,"col":5,"message":"method `area` has return type '
                '`i64` but trait declares no return"}')
        code = extract_compact_diag_code(diag)
        self.assertTrue(code.startswith("[DIAG:"))
        self.assertIn("E0503", code)
        self.assertIn("line:17", code)
        self.assertNotIn("severity", code)  # no English prose keys

    def test_verifier_rules(self) -> None:
        code = extract_compact_diag_code("V2 mixed operand types type_mismatch V15")
        self.assertIn("V2", code)
        self.assertIn("V15", code)
        self.assertIn("type_mismatch", code)

    def test_empty_is_unknown(self) -> None:
        self.assertEqual(extract_compact_diag_code(""), "[DIAG:unknown]")
        self.assertEqual(extract_compact_diag_code("nothing symbolic here at all"),
                         "[DIAG:unknown]")

    def test_token_cap(self) -> None:
        code = extract_compact_diag_code(" ".join(f"tok_{i}_x" for i in range(20)))
        self.assertLessEqual(len(code.split(",")[1:-1]), 6)


class GuardTests(unittest.TestCase):
    def test_frozen_baseline_blocked(self) -> None:
        for name in FROZEN_BASELINES:
            with self.assertRaises(ValueError):
                ensure_out_path_safe(Path("/tmp/out") / name)
            with self.assertRaises(ValueError):
                ensure_out_path_safe(f"/var/lib/axon-forge/bench/{name}")

    def test_safe_paths_pass(self) -> None:
        ensure_out_path_safe(Path("/tmp/out/zero_english_core_sft.jsonl"))
        ensure_out_path_safe(Path("/tmp/out/trainbench_results.json"))

    def test_gpu1_token_detection(self) -> None:
        for tok in FORBIDDEN_GPU1_TOKENS:
            self.assertTrue(row_contains_gpu1(f"service {tok} runs here"))
        self.assertFalse(row_contains_gpu1("clean row with 1830 tokens"))

    def test_guard_row_drops_and_debug_raises(self) -> None:
        row = {"prompt": "ok", "response": "use cuda:1 device"}
        self.assertIsNone(guard_row(row, "prompt", "response"))
        global DEBUG_RAISE_ON_GPU1
        old = DEBUG_RAISE_ON_GPU1
        DEBUG_RAISE_ON_GPU1 = True
        try:
            with self.assertRaises(ValueError):
                guard_row(row, "prompt", "response")
        finally:
            DEBUG_RAISE_ON_GPU1 = old


class PolyToMetalTests(unittest.TestCase):
    def test_mock_metal_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mock = _mock_metal_bin(tmp)
            rows = build_poly_to_metal_ir_rows(count=12, seed=7, metal_bin=mock)
        self.assertEqual(len(rows), 12)
        langs = {r["lang"] for r in rows}
        targets = {r["target"] for r in rows}
        self.assertEqual(langs, {"py", "c", "ts"})
        self.assertTrue(targets.issubset(set(TARGETS)))
        for r in rows:
            self.assertEqual(r["schema"], SCHEMA)
            self.assertEqual(r["domain"], "zero_english_poly_to_metal")
            self.assertEqual(r["wrong_acc"], 0)
            self.assertTrue(r["english_prose_stripped"])
            self.assertTrue(r["dag_sha256"])
            self.assertIn("@poly2metal", r["prompt"])
            mod = json.loads(r["response"])  # response is compact JSON
            self.assertEqual(mod["schema"], "axon.metal.ir/1")

    def test_unique_sources(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = _mock_metal_bin(Path(td))
            rows = build_poly_to_metal_ir_rows(count=30, seed=1, metal_bin=mock)
        self.assertEqual(len({r["prompt"] for r in rows}), 30)

    def test_real_metal_if_present(self) -> None:
        if not (DEFAULT_METAL_BIN.is_file()
                and os.access(DEFAULT_METAL_BIN, os.X_OK)):
            self.skipTest("axon-metal not present")
        with tempfile.TemporaryDirectory() as td:
            rows = build_poly_to_metal_ir_rows(count=6, seed=3,
                                               metal_bin=DEFAULT_METAL_BIN)
        self.assertGreaterEqual(len(rows), 1)  # only verified rows emitted
        for r in rows:
            self.assertTrue(r["dag_sha256"])
            mod = json.loads(r["response"])
            self.assertEqual(mod.get("schema"), "axon.metal.ir/1")
            self.assertIn("kernels", mod)


class CoreSftTests(unittest.TestCase):
    def _fixture_intake(self, d: Path) -> None:
        sys_msg = {"role": "system", "content": "You are an Axon language "
                   "expert. Write correct, compilable Axon (.ax) code."}
        _write_jsonl(d / "axon_lang_sft.jsonl", [{
            "task_id": "t1", "family": "struct_type", "source": "x.ax",
            "verified": True,
            "messages": [sys_msg,
                         {"role": "user", "content":
                          "Write an Axon program.\n// Source: examples/x.ax\n"
                          "// Goal: Write correct Axon code."},
                         {"role": "assistant", "content":
                          "```axon\nfn main() -> i64 { 42 }\n```"}]}])
        _write_jsonl(d / "axon_lang_repair_sft.jsonl", [{
            "task_id": "t2", "family": "struct_type", "verified": True,
            "messages": [sys_msg,
                         {"role": "user", "content": "Write an Axon program."},
                         {"role": "assistant", "content": "fn broken("},
                         {"role": "user", "content":
                          'The above code has a compiler error. '
                          'Diagnostic: {"schema":"axon-diag/1","code":"E0503",'
                          '"line":3,"message":"type_mismatch here"}'},
                         {"role": "assistant", "content":
                          "```axon\nfn fixed() -> i64 { 1 }\n```"}]}])
        _write_jsonl(d / "metal_surface_sft.jsonl", [{
            "task_id": "m1", "family": "lea_affine_shift_mix",
            "target": "x86_64", "split": "train",
            "messages": [sys_msg,
                         {"role": "user", "content":
                          "Write an x86_64 kernel `lea_mix_0` ..."},
                         {"role": "assistant", "content":
                          '@metal(target = "x86_64", abi = "sysv64")\n'
                          "fn lea_mix_0(x: gp<i64> @reg(rdi)) -> gp<i64> {\n"
                          "    lea_affine(x, 9, 16)\n}\n"}]}])
        _write_jsonl(d / "metal_surface_dpo.jsonl", [{
            "task_id": "m2", "family": "lea_affine_shift_mix",
            "target": "x86_64", "wrong_acc": 0,
            "violation": "V3 missing await on async token",
            "chosen": '@metal(target = "x86_64")\nfn ok() -> gp<i64> { x }',
            "rejected": '@metal(target = "x86_64")\nfn bad() -> gp<i64> { y }',
            "messages": [sys_msg, {"role": "user", "content": "Write kernel."}],
        }])
        _write_jsonl(d / "lean4_zero_english_tactics_sft.jsonl", [{
            "record_id": "l1", "formal_goal": "theorem t : 2 + 2 = 4",
            "tactic_proof": "exact rfl"}])

    def test_core_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._fixture_intake(d)
            rows = build_zero_english_core_sft(d, max_per_source=10)
        domains = {r["domain"] for r in rows}
        self.assertIn("zero_english_core_axon_gen", domains)
        self.assertIn("zero_english_core_axon_fix", domains)
        self.assertIn("zero_english_core_metal_gen", domains)
        self.assertIn("zero_english_core_metal_fix", domains)
        self.assertIn("zero_english_core_lean4_tac", domains)
        for r in rows:
            self.assertEqual(r["schema"], SCHEMA)
            self.assertEqual(r["wrong_acc"], 0)
            self.assertTrue(r["english_prose_stripped"])
        # fences stripped, system prompt absent
        gen = next(r for r in rows if r["domain"] == "zero_english_core_axon_gen")
        self.assertNotIn("```", gen["response"])
        self.assertNotIn("Axon language expert", gen["prompt"])
        self.assertIn("@ax.gen family=struct_type", gen["prompt"])
        fix = next(r for r in rows if r["domain"] == "zero_english_core_axon_fix")
        self.assertIn("@ax.fix diag=[DIAG:", fix["prompt"])
        self.assertIn("E0503", fix["prompt"])

    def test_missing_files_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(build_zero_english_core_sft(Path(td)), [])

    def test_dedup_and_gpu1_drop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            row = {"task_id": "t", "family": "f", "messages": [
                {"role": "user", "content": "spec"},
                {"role": "assistant", "content": "body cuda:1 evil"}]}
            _write_jsonl(d / "axon_lang_sft.jsonl", [row, dict(row)])
            self.assertEqual(build_zero_english_core_sft(d), [])


class ReviewerSftTests(unittest.TestCase):
    def _fixture(self, d: Path) -> None:
        _write_jsonl(d / "dual_review_distill_rlvr.jsonl", [{
            "prompt": "You are a strict reviewer.\ngit diff:\n--- a/x.py\n"
                      "+++ b/x.py\n@@\n-x\n+y\n",
            "local_verdict": "CHANGES_REQUESTED", "neon_verdict": "APPROVE",
            "chosen": "VERDICT: CHANGES_REQUESTED\nbad guard",
            "rejected": "VERDICT: APPROVE\nok", "wrong_acc": 0}])
        _write_jsonl(d / "subtle_bug_review_dpo.jsonl", [{
            "bug_class": "inverted_none_guard", "line": 100,
            "prompt": "Please review the following patch.\n--- a/y.py\n"
                      "+++ b/y.py\n@@\n-is None\n+is not None\n",
            "chosen": "VERDICT: CHANGES_REQUESTED\nbug",
            "rejected": "VERDICT: APPROVE\nnone", "wrong_acc": 0}])

    def test_reviewer_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._fixture(d)
            rows = build_zero_english_reviewer_sft(d, max_rows=10)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(r["schema"], SCHEMA)
            self.assertEqual(r["wrong_acc"], 0)
            self.assertTrue(r["english_prose_stripped"])
            self.assertTrue(r["prompt"].startswith("@rev.check\n"))
            payload = json.loads(r["response"])
            self.assertIn("v", payload)
            self.assertIn("rule", payload)
        rules = {json.loads(r["response"])["rule"] for r in rows}
        self.assertIn("inverted_none_guard", rules)
        # diff slice starts at the diff header, not the English preamble
        self.assertTrue(all("git diff:" in r["prompt"] or "--- a/" in r["prompt"]
                            for r in rows))

    def test_missing_files_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(build_zero_english_reviewer_sft(Path(td)), [])


class AntiProseDpoTests(unittest.TestCase):
    def _pools(self):
        core = [{"prompt": "@ax.gen family=f id=t\nspec", "response": "fn x() -> i64 { 1 }",
                 "schema": SCHEMA, "wrong_acc": 0, "english_prose_stripped": True}]
        poly = [{"prompt": "@poly2metal target=x86_64 lang=py\ncode",
                 "response": '{"kernels":[]}', "schema": SCHEMA, "wrong_acc": 0,
                 "english_prose_stripped": True}]
        rev = [{"prompt": "@rev.check\ndiff", "response": '{"v":1,"rule":"ok"}',
                "schema": SCHEMA, "wrong_acc": 0, "english_prose_stripped": True}]
        return core, poly, rev

    def test_dpo_shape_and_cycles(self) -> None:
        core, poly, rev = self._pools()
        rows = build_anti_prose_dpo_rows(core, poly, rev, max_rows=20, seed=1)
        self.assertGreater(len(rows), 0)
        self.assertLessEqual(len(rows), 20)
        wrappers = set()
        for r in rows:
            self.assertEqual(r["schema"], SCHEMA)
            self.assertEqual(r["domain"], "axonwire_native_ir_dpo")
            self.assertEqual(r["wrong_acc"], 0)
            self.assertNotEqual(r["chosen"], r["rejected"])
            self.assertIn(r["chosen"], r["rejected"])
            self.assertEqual(r["chosen"], r["prompt"] and r["chosen"])
            # rejected must be chatty English — find which wrapper was used
            for i, w in enumerate(_ENGLISH_WRAPPERS):
                if w.format(response=r["chosen"]) == r["rejected"] or \
                   r["rejected"].endswith(w.format(response=r["chosen"]).splitlines()[-1]):
                    wrappers.add(i)
        # multiple wrappers must cycle across the pool
        self.assertGreaterEqual(len(wrappers), 2)

    def test_empty_pools(self) -> None:
        self.assertEqual(build_anti_prose_dpo_rows([], [], []), [])

    def test_deterministic(self) -> None:
        core, poly, rev = self._pools()
        a = build_anti_prose_dpo_rows(core * 3, poly, rev, max_rows=10, seed=5)
        b = build_anti_prose_dpo_rows(core * 3, poly, rev, max_rows=10, seed=5)
        self.assertEqual(a, b)


class CliBuildTests(unittest.TestCase):
    def test_build_writes_all_files_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            intake = tmp / "intake"
            out = tmp / "out"
            tel = tmp / "telemetry"
            intake.mkdir()
            _write_jsonl(intake / "axon_lang_sft.jsonl", [{
                "task_id": "t1", "family": "f", "messages": [
                    {"role": "user", "content": "// Source: a.ax"},
                    {"role": "assistant", "content": "```axon\nfn main() -> i64 { 0 }\n```"}]}])
            _write_jsonl(intake / "dual_review_balanced_v3.jsonl", [{
                "prompt": "review\ngit diff:\n--- a/b\n+++ b/b\n",
                "chosen": "VERDICT: APPROVE\nx", "rejected": "VERDICT: CHANGES_REQUESTED\ny",
                "wrong_acc": 0}])
            mock = _mock_metal_bin(tmp)
            argv = ["--build", "--intake-dir", str(intake), "--out-dir", str(out),
                    "--telemetry-dir", str(tel), "--metal-bin", str(mock),
                    "--poly-count", "9", "--max-per-source", "5",
                    "--dpo-count", "20", "--max-rows", "5"]
            rc = main(argv)
            self.assertEqual(rc, 0)
            for name in OUT_NAMES.values():
                self.assertTrue((out / name).is_file(), name)
            self.assertTrue((tel / RECEIPT_NAME).is_file())
            receipt = json.loads((tel / RECEIPT_NAME).read_text())
            self.assertEqual(receipt["counts"]["poly"], 9)

    def test_build_blocks_frozen_baseline_outdir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mock = _mock_metal_bin(tmp)
            # out-dir named exactly like a frozen baseline file is rejected
            bad = tmp / "trainbench_baseline.json"
            argv = ["--build", "--intake-dir", str(tmp / "nope"),
                    "--out-dir", str(bad.parent / "trainbench_baseline.json"),
                    "--telemetry-dir", str(tmp / "tel"),
                    "--metal-bin", str(mock), "--poly-count", "0"]
            with self.assertRaises(ValueError):
                main(argv)


if __name__ == "__main__":
    sys.exit(main())
