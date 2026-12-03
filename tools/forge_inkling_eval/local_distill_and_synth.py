"""
Local-to-local `$0` distillation + synthetic compiler-error -> fix generator (#464 / #468 / #471).

  --mode synth    Deterministic single-fault mutations of real standalone `.ax` / `.py` files.
                  The REAL checker (`axon check` / `python3 -m py_compile`) must pass the original
                  (returncode 0) and fail the mutant; its exact stderr is the `diagnostic`.
  --mode distill  GPU 1 teacher (Qwen3.8-Flash-Next :18307) vs GPU 0 student (Inkling-2-Mini :18485)
                  on the same broken programs. A local verifier grades both; a DPO pair is emitted when
                  the teacher's fix verifies and the student's does not. Hard 07:00Z-10:00Z blackout.
  --mode all      synth, then distill (distill is skipped inside the blackout).

Records (`forge.local_distill/1`) are append-only JSONL, deduped by `task_id`, and only ever carry
verified fixes (`verified: true`, `wrong_accepted: false`). Stdlib only; no cloud calls ($0).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

SCHEMA = "forge.local_distill/1"
DEFAULT_OUT = Path("/var/lib/axon-forge/trainloop-intake/local_distill_dpo.jsonl")
REPO_ROOT = Path(__file__).resolve().parents[2]
TEACHER = {"url": "http://127.0.0.1:18307/v1/chat/completions", "model": "Qwen3.8-Flash-Next"}
STUDENT = {"url": "http://127.0.0.1:18485/v1/chat/completions", "model": "Inkling-2-Mini"}

BLACKOUT_START = (7, 0)
BLACKOUT_END = (10, 0)
CHECK_TIMEOUT_S = 60.0
MAX_SOURCE_BYTES = 6000

_USE_RE = re.compile(r"^\s*use\s+", re.MULTILINE)
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)

CmdFn = Callable[..., dict[str, Any]]
HttpFn = Callable[[str, dict[str, Any], float], dict[str, Any]]
Verifier = Callable[[str, str], bool]


# ── Guards / helpers ────────────────────────────────────────────────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def in_blackout(now: dt.datetime) -> bool:
    """07:00Z <= t < 10:00Z: GPU 0/1 inference is off-limits (production traffic window)."""
    hm = (now.hour, now.minute)
    return BLACKOUT_START <= hm < BLACKOUT_END


def resolve_axon_bin(root: Path = REPO_ROOT) -> Path | None:
    env = os.environ.get("AXON_BIN")
    cands = [Path(env)] if env else []
    cands += [
        root / "compilebench" / ".toolchains" / "axon-target" / "release" / "axon",
        root / "target" / "release" / "axon",
        root / "target" / "debug" / "axon",
        Path("/home/cklaus/projects/axon/target/release/axon"),
        Path("/home/cklaus/projects/axon/target/debug/axon"),
    ]
    return next((c for c in cands if c.is_file()), None)


def default_run_cmd(cmd: list[str], timeout_s: float = CHECK_TIMEOUT_S, cwd: str | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=cwd, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
                "elapsed_ms": (time.monotonic() - t0) * 1000.0}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"returncode": 127, "stdout": "", "stderr": str(exc)[:300], "elapsed_ms": 0.0}


def default_http_json(url: str, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST", headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed loopback endpoints
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def lang_of(path: Path) -> str | None:
    return {".ax": "ax", ".py": "py"}.get(path.suffix)


def check_source(lang: str, source: str, *, axon_bin: Path | None, cmd_fn: CmdFn = default_run_cmd) -> dict[str, Any]:
    """Run the real checker on `source`; returns {returncode, stderr}."""
    with tempfile.TemporaryDirectory(prefix="local-distill-") as td:
        f = Path(td) / ("prog.ax" if lang == "ax" else "prog.py")
        f.write_text(source, encoding="utf-8")
        if lang == "ax":
            if axon_bin is None:
                return {"returncode": 127, "stderr": "axon binary not found"}
            cmd = [str(axon_bin), "check", str(f)]
        else:
            cmd = [sys.executable, "-m", "py_compile", str(f)]
        res = cmd_fn(cmd, timeout_s=CHECK_TIMEOUT_S, cwd=td)
    diag = ((res.get("stderr") or "") + (res.get("stdout") if int(res.get("returncode", 1)) != 0 else "")).strip()
    return {"returncode": int(res.get("returncode", 1)), "stderr": diag.replace(td, "<dir>")}


def make_verifier(axon_bin: Path | None, cmd_fn: CmdFn = default_run_cmd) -> Verifier:
    def verify(lang: str, code: str) -> bool:
        return bool(code.strip()) and check_source(lang, code, axon_bin=axon_bin, cmd_fn=cmd_fn)["returncode"] == 0
    return verify


# ── Deterministic single-fault mutations ────────────────────────────────────


def _mut_missing_colon(lang: str, text: str) -> tuple[str, int] | None:
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if lang == "py" and re.match(r"\s*(def|if|for|while|class)\b.*:\s*$", ln):
            lines[i] = ln.rstrip()[:-1]
            return "\n".join(lines), i + 1
        if lang == "ax":
            m = re.match(r"(\s*fn\s+\w+\()(\w+): ", ln)
            if m:
                lines[i] = ln.replace(f"{m.group(2)}: ", f"{m.group(2)} ", 1)
                return "\n".join(lines), i + 1
            m = re.match(r"(\s*let\s+\w+): ", ln)
            if m:
                lines[i] = ln.replace(": ", " ", 1)
                return "\n".join(lines), i + 1
    return None


def _mut_type_mismatch(lang: str, text: str) -> tuple[str, int] | None:
    if lang != "ax":
        return None
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        m = re.match(r"(\s*let\s+\w+:\s*(?:i64|i32|u64|usize)\s*=\s*)(-?\d+)\s*$", ln)
        if m:
            lines[i] = f'{m.group(1)}"not_a_number"'
            return "\n".join(lines), i + 1
    return None


def _mut_undefined_ident(lang: str, text: str) -> tuple[str, int] | None:
    if lang != "ax":
        return None
    lines = text.split("\n")
    declared: str | None = None
    for i, ln in enumerate(lines):
        m = re.match(r"\s*let\s+(\w{3,})\b", ln)
        if m and declared is None:
            declared = m.group(1)
            continue
        if declared and re.search(rf"\b{re.escape(declared)}\b", ln) and not re.match(r"\s*(let|//)", ln):
            lines[i] = re.sub(rf"\b{re.escape(declared)}\b", declared + "_undefined", ln, count=1)
            return "\n".join(lines), i + 1
    return None


def _mut_wrong_return_literal(lang: str, text: str) -> tuple[str, int] | None:
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if lang == "ax":
            m = re.match(r"(\s*fn\s+\w+\([^)]*\)\s*->\s*(?:i64|i32|u64)\s*\{\s*)(-?\d+)(\s*\}.*)$", ln)
            if m:
                lines[i] = f'{m.group(1)}"wrong"{m.group(3)}'
                return "\n".join(lines), i + 1
        elif re.match(r"\s*return\s+\d+\s*$", ln):
            lines[i] = re.sub(r"return\s+\d+", "return (", ln)  # unbalanced paren -> SyntaxError
            return "\n".join(lines), i + 1
    return None


MUTATIONS: tuple[tuple[str, Callable[[str, str], tuple[str, int] | None]], ...] = (
    ("missing_colon", _mut_missing_colon),
    ("type_mismatch", _mut_type_mismatch),
    ("undefined_identifier", _mut_undefined_ident),
    ("wrong_return_literal", _mut_wrong_return_literal),
)


def is_standalone(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return len(text.encode()) <= MAX_SOURCE_BYTES and _USE_RE.search(text) is None and "\nimport " not in "\n" + text


def discover_sources(src_dirs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for d in src_dirs:
        if d.is_dir():
            found += [p for p in sorted(d.rglob("*")) if p.is_file() and lang_of(p) and "fixtures" not in p.parts]
        elif d.is_file():
            found.append(d)
    return [p for p in found if is_standalone(p)]


def make_prompt(lang: str, broken: str, diagnostic: str) -> str:
    name = "Axon" if lang == "ax" else "Python"
    return (
        f"The following {name} program fails to compile.\n\nCompiler diagnostic:\n{diagnostic}\n\n"
        f"Program:\n```{lang}\n{broken}\n```\n\nReturn the complete corrected program in a single code block."
    )


def task_id_for(rel: str, kind: str, line: int) -> str:
    return "synth-" + hashlib.sha256(f"{rel}|{kind}|{line}".encode()).hexdigest()[:16]


def generate_synth_records(
    sources: list[Path],
    *,
    max_pairs: int,
    axon_bin: Path | None,
    cmd_fn: CmdFn = default_run_cmd,
    root: Path | None = None,
    seen: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Verified compiler-error -> fix records. Original must pass; mutant must fail the real checker."""
    out: list[dict[str, Any]] = []
    seen = seen if seen is not None else set()
    for path in sources:
        if len(out) >= max_pairs:
            break
        lang = lang_of(path)
        if lang is None:
            continue
        original = path.read_text(encoding="utf-8", errors="replace")
        if check_source(lang, original, axon_bin=axon_bin, cmd_fn=cmd_fn)["returncode"] != 0:
            continue  # original not clean -> no ground truth
        try:
            rel = str(path.relative_to(root)) if root else path.name
        except ValueError:
            rel = path.name
        for kind, fn in MUTATIONS:
            if len(out) >= max_pairs:
                break
            mutated = fn(lang, original)
            if mutated is None:
                continue
            broken, line = mutated
            tid = task_id_for(rel, kind, line)
            if broken == original or tid in seen:
                continue
            res = check_source(lang, broken, axon_bin=axon_bin, cmd_fn=cmd_fn)
            if res["returncode"] == 0 or not res["stderr"]:
                continue  # mutant not actually caught by the compiler
            seen.add(tid)
            out.append({
                "schema": SCHEMA, "source": "synth_compiler_fix", "task_id": tid,
                "prompt": make_prompt(lang, broken, res["stderr"]),
                "rejected": broken, "verified_fix": original, "diagnostic": res["stderr"],
                "verified": True, "wrong_accepted": False, "split": "train",
                "lang": lang, "mutation": kind, "file": rel, "line": line,
            })
    return out


# ── Local-to-local distillation ─────────────────────────────────────────────


def extract_code(text: str) -> str:
    text = text or ""
    blocks = _FENCE_RE.findall(text)
    body = blocks[-1] if blocks else text
    return body.strip("\n") + "\n" if body.strip() else ""


def ask_model(endpoint: dict[str, str], prompt: str, http_fn: HttpFn, timeout_s: float = 120.0) -> str | None:
    """Model reply text, or None on transport failure (a dead endpoint is not a wrong answer)."""
    payload = {"model": endpoint["model"], "temperature": 0.0, "max_tokens": 2048,
               "messages": [{"role": "user", "content": prompt}]}
    try:
        body = http_fn(endpoint["url"], payload, timeout_s)
        return str(body["choices"][0]["message"]["content"])
    except Exception:
        return None


def distill_pairs(
    tasks: list[dict[str, Any]],
    *,
    http_fn: HttpFn,
    verifier: Verifier,
    max_pairs: int,
    teacher: dict[str, str] = TEACHER,
    student: dict[str, str] = STUDENT,
) -> list[dict[str, Any]]:
    """DPO pair when the GPU 1 teacher verifies and the GPU 0 student fails (rejected = student output)."""
    out: list[dict[str, Any]] = []
    for t in tasks:
        if len(out) >= max_pairs:
            break
        lang = t.get("lang", "ax")
        t_raw = ask_model(teacher, t["prompt"], http_fn)
        if t_raw is None:
            continue
        t_code = extract_code(t_raw)
        if not verifier(lang, t_code):
            continue
        s_raw = ask_model(student, t["prompt"], http_fn)
        if s_raw is None:
            continue
        s_code = extract_code(s_raw)
        if s_code.strip() == t_code.strip() or verifier(lang, s_code):
            continue  # student agrees / also verified -> no preference signal
        out.append({
            "schema": SCHEMA, "source": "local_distill_gpu1_to_gpu0",
            "task_id": "distill-" + str(t["task_id"]).removeprefix("synth-"),
            "prompt": t["prompt"], "rejected": s_code, "verified_fix": t_code,
            "diagnostic": t.get("diagnostic", ""), "verified": True, "wrong_accepted": False,
            "split": "train", "lang": lang, "teacher": teacher["model"], "student": student["model"],
        })
    return out


# ── Output / CLI ────────────────────────────────────────────────────────────


def load_seen(path: Path) -> set[str]:
    seen: set[str] = set()
    try:
        for ln in path.read_text(encoding="utf-8").splitlines():
            try:
                tid = json.loads(ln).get("task_id")
            except ValueError:
                continue
            if tid:
                seen.add(str(tid))
    except OSError:
        pass
    return seen


def append_records(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def run(
    *,
    mode: str,
    max_pairs: int,
    out: Path,
    dry_run: bool = False,
    now: dt.datetime | None = None,
    src_dirs: list[Path] | None = None,
    axon_bin: Path | None = None,
    cmd_fn: CmdFn = default_run_cmd,
    http_fn: HttpFn = default_http_json,
    verifier: Verifier | None = None,
) -> dict[str, Any]:
    now = now or utc_now()
    axon_bin = axon_bin or resolve_axon_bin()
    src_dirs = src_dirs if src_dirs is not None else [REPO_ROOT / "examples" / "asi", REPO_ROOT / "examples"]
    seen = load_seen(out)
    summary: dict[str, Any] = {"schema": SCHEMA, "mode": mode, "dry_run": dry_run, "synth": 0, "distill": 0,
                               "out": str(out), "skipped": []}
    records: list[dict[str, Any]] = []
    synth: list[dict[str, Any]] = []
    if mode in ("synth", "all", "distill"):
        # distill reuses synth tasks as prompts; only synth/all persist them
        synth = generate_synth_records(
            discover_sources(src_dirs), max_pairs=max_pairs, axon_bin=axon_bin, cmd_fn=cmd_fn,
            root=REPO_ROOT, seen=set() if mode == "distill" else set(seen),
        )
    if mode in ("synth", "all"):
        records += synth
        summary["synth"] = len(synth)
    if mode in ("distill", "all"):
        if in_blackout(now):
            summary["skipped"].append("distill_blackout_07:00Z-10:00Z")
        elif dry_run:
            summary["skipped"].append("distill_dry_run")
        else:
            pairs = distill_pairs(
                [s for s in synth], http_fn=http_fn, verifier=verifier or make_verifier(axon_bin, cmd_fn),
                max_pairs=max_pairs,
            )
            pairs = [p for p in pairs if p["task_id"] not in seen]
            records += pairs
            summary["distill"] = len(pairs)
    if not dry_run:
        append_records(out, records)
    summary["written"] = 0 if dry_run else len(records)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local GPU1->GPU0 distillation + synthetic compiler-fix generator")
    ap.add_argument("--mode", choices=("synth", "distill", "all"), default="all")
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--src-dir", type=Path, action="append", default=None, help="extra/injected source dir (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    res = run(mode=args.mode, max_pairs=args.max_pairs, out=args.out, dry_run=args.dry_run, src_dirs=args.src_dir)
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
