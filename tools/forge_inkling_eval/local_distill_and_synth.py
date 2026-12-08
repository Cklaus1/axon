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
DEFAULT_GPU0_TOKEN_FILE = Path("/etc/cere-inkling-dev/client.token")
DEFAULT_INKLING_STATUS_PATH = Path("/run/cere-inkling-dev/status.json")
REPO_ROOT = Path(__file__).resolve().parents[2]
TEACHER = {"url": "http://127.0.0.1:18307/v1/chat/completions", "model": "Qwen3.8-Flash-Next"}
STUDENT = {"url": "http://127.0.0.1:18485/v1/chat/completions", "model": "Inkling-2-Mini"}

BLACKOUT_START = (7, 0)
BLACKOUT_END = (10, 0)
CHECK_TIMEOUT_S = 60.0
MAX_SOURCE_BYTES = 6000

_USE_RE = re.compile(r"^\s*use\s+", re.MULTILINE)
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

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


def _student_inkling_stopped(
    student_url: str,
    *,
    status_path: Path = DEFAULT_INKLING_STATUS_PATH,
) -> bool:
    """Return True if local GPU 0 Inkling-dev (:18485) is explicitly stopped (avoids wasted GPU 1 teacher calls)."""
    if not (student_url.startswith("http://127.0.0.1:18485/") or student_url.startswith("http://localhost:18485/")):
        return False
    if not status_path.is_file():
        return False
    try:
        doc = json.loads(status_path.read_text(encoding="utf-8"))
        return isinstance(doc, dict) and str(doc.get("state") or "").lower() == "stopped"
    except (OSError, ValueError):
        return False
def load_student_auth_headers(
    url: str,
    *,
    token_file: Path = DEFAULT_GPU0_TOKEN_FILE,
) -> dict[str, str]:
    """Attach GPU 0 Inkling-dev-front Bearer token strictly for loopback :18485."""
    if not (url.startswith("http://127.0.0.1:18485/") or url.startswith("http://localhost:18485/")):
        return {}
    tok = (os.environ.get("CERE_INKLING_CLIENT_TOKEN") or "").strip()
    if not tok and token_file.is_file():
        try:
            tok = token_file.read_text(encoding="utf-8").strip()
        except OSError:
            tok = ""
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def default_http_json(url: str, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", **load_student_auth_headers(url)}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST", headers=headers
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


def _mut_unclosed_paren(lang: str, text: str) -> tuple[str, int] | None:
    """Drop a closing parenthesis in a function header or call expression."""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if lang == "ax" and re.match(r"\s*fn\s+\w+\([^)]+\)", ln) and ")" in ln:
            idx = ln.find(")")
            lines[i] = ln[:idx] + ln[idx + 1:]
            return "\n".join(lines), i + 1
        if lang == "py" and re.match(r"\s*def\s+\w+\([^)]+\)\s*:", ln) and ")" in ln:
            idx = ln.find(")")
            lines[i] = ln[:idx] + ln[idx + 1:]
            return "\n".join(lines), i + 1
    return None


def _mut_unclosed_brace(lang: str, text: str) -> tuple[str, int] | None:
    """Drop a closing brace on a standalone block line in Axon."""
    if lang != "ax":
        return None
    lines = text.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"^\s*\}\s*$", lines[i]):
            lines[i] = ""
            return "\n".join(lines), i + 1
    return None


def _mut_missing_return_arrow(lang: str, text: str) -> tuple[str, int] | None:
    """Drop `-> ` return-type arrow in an Axon function signature."""
    if lang != "ax":
        return None
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if re.match(r"\s*fn\s+\w+\([^)]*\)\s*->\s*\S+", ln):
            lines[i] = ln.replace("->", "", 1)
            return "\n".join(lines), i + 1
    return None


def _mut_missing_equals(lang: str, text: str) -> tuple[str, int] | None:
    """Drop `=` in a `let` binding in Axon."""
    if lang != "ax":
        return None
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        m = re.match(r"(\s*let\s+(?:mut\s+)?\w+(?:\s*:\s*[^=]+)?)\s*=\s*(.+)$", ln)
        if m:
            lines[i] = f"{m.group(1)} {m.group(2)}"
            return "\n".join(lines), i + 1
    return None


def _mut_wrong_bool_literal(lang: str, text: str) -> tuple[str, int] | None:
    """Replace a typed boolean literal with an integer literal in Axon."""
    if lang != "ax":
        return None
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        m = re.match(r"(\s*let\s+(?:mut\s+)?\w+\s*:\s*bool\s*=\s*)(?:true|false)(\s*)$", ln)
        if m:
            lines[i] = f"{m.group(1)}42{m.group(2)}"
            return "\n".join(lines), i + 1
    return None


MUTATIONS: tuple[tuple[str, Callable[[str, str], tuple[str, int] | None]], ...] = (
    ("missing_colon", _mut_missing_colon),
    ("type_mismatch", _mut_type_mismatch),
    ("undefined_identifier", _mut_undefined_ident),
    ("wrong_return_literal", _mut_wrong_return_literal),
    ("unclosed_paren", _mut_unclosed_paren),
    ("unclosed_brace", _mut_unclosed_brace),
    ("missing_return_arrow", _mut_missing_return_arrow),
    ("missing_equals", _mut_missing_equals),
    ("wrong_bool_literal", _mut_wrong_bool_literal),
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
    cleaned = _THINK_RE.sub("", text).strip()
    target = cleaned if cleaned else text
    blocks = _FENCE_RE.findall(target)
    body = blocks[-1] if blocks else target
    return body.strip("\n") + "\n" if body.strip() else ""


def ask_model(
    endpoint: dict[str, str],
    prompt: str,
    http_fn: HttpFn,
    timeout_s: float = 120.0,
    *,
    err_out: list[str] | None = None,
) -> str | None:
    """Model reply text, or None on transport failure (a dead endpoint is not a wrong answer)."""
    payload = {"model": endpoint["model"], "temperature": 0.0, "max_tokens": 2048,
               "messages": [{"role": "user", "content": prompt}]}
    try:
        body = http_fn(endpoint["url"], payload, timeout_s)
        return str(body["choices"][0]["message"]["content"])
    except Exception as exc:
        if err_out is not None:
            err_out.append(f"{endpoint['model']}: {type(exc).__name__}: {str(exc)[:140]}")
        return None


def distill_pairs(
    tasks: list[dict[str, Any]],
    *,
    http_fn: HttpFn,
    verifier: Verifier,
    max_pairs: int,
    teacher: dict[str, str] = TEACHER,
    student: dict[str, str] = STUDENT,
    max_attempts: int | None = None,
    stats: dict[str, Any] | None = None,
    attempted_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """DPO pair when the GPU 1 teacher verifies and the GPU 0 student fails (rejected = student output)."""
    out: list[dict[str, Any]] = []
    st = stats if stats is not None else {}
    st.setdefault("candidates", len(tasks))
    st.setdefault("attempted", 0)
    st.setdefault("teacher_ok", 0)
    st.setdefault("teacher_err", 0)
    st.setdefault("teacher_unverified", 0)
    st.setdefault("student_ok", 0)
    st.setdefault("student_err", 0)
    st.setdefault("student_agreed", 0)
    st.setdefault("pairs_emitted", 0)
    st.setdefault("last_error", None)
    errs: list[str] = []
    consec_student_err = 0
    for t in tasks:
        if len(out) >= max_pairs:
            break
        if max_attempts is not None and st["attempted"] >= max_attempts:
            break
        st["attempted"] += 1
        lang = t.get("lang", "ax")
        dtid = "distill-" + str(t["task_id"]).removeprefix("synth-")
        t_raw = ask_model(teacher, t["prompt"], http_fn, err_out=errs)
        if t_raw is None:
            st["teacher_err"] += 1
            st["last_error"] = errs[-1] if errs else "teacher_transport_error"
            continue
        st["teacher_ok"] += 1
        t_code = extract_code(t_raw)
        if not verifier(lang, t_code):
            st["teacher_unverified"] += 1
            # Mark deterministic temperature=0.0 teacher failures as attempted so
            # unverifiable tasks cannot deadlock the distillation queue forever.
            if attempted_ids is not None:
                attempted_ids.append(dtid)
            continue
        s_raw = ask_model(student, t["prompt"], http_fn, err_out=errs)
        if s_raw is None:
            st["student_err"] += 1
            consec_student_err += 1
            st["last_error"] = errs[-1] if errs else "student_transport_error"
            if consec_student_err >= 2:
                # Circuit-break when student endpoint (GPU 0 :18485) is down/paused so we
                # never burn dozens of wasted GPU 1 teacher calls on :18307.
                st["student_circuit_open"] = True
                break
            continue
        consec_student_err = 0
        st["student_ok"] += 1
        if attempted_ids is not None:
            attempted_ids.append(dtid)
        s_code = extract_code(s_raw)
        if s_code.strip() == t_code.strip() or verifier(lang, s_code):
            st["student_agreed"] += 1
            continue  # student agrees / also verified -> no preference signal
        out.append({
            "schema": SCHEMA, "source": "local_distill_gpu1_to_gpu0",
            "task_id": dtid,
            "prompt": t["prompt"], "rejected": s_code, "verified_fix": t_code,
            "diagnostic": t.get("diagnostic", ""), "verified": True, "wrong_accepted": False,
            "split": "train", "lang": lang, "teacher": teacher["model"], "student": student["model"],
        })
    st["pairs_emitted"] = len(out)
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


def load_existing_synth_tasks(path: Path, exclude_distill_ids: set[str]) -> list[dict[str, Any]]:
    """Load persisted `synth-*` tasks from `path` not yet distilled/attempted."""
    tasks: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    try:
        for ln in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            tid = str(row.get("task_id") or "")
            if not tid.startswith("synth-") or tid in seen_tids:
                continue
            dtid = "distill-" + tid.removeprefix("synth-")
            if dtid in exclude_distill_ids:
                continue
            if row.get("prompt"):
                seen_tids.add(tid)
                tasks.append(row)
    except OSError:
        pass
    return tasks


def _attempted_state_path(out: Path) -> Path:
    return out.with_name(out.name + ".attempted.json")


def _load_attempted_ids(out: Path) -> set[str]:
    p = _attempted_state_path(out)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {str(x) for x in raw if x}
    except (OSError, ValueError):
        pass
    return set()


def _save_attempted_ids(out: Path, ids: set[str]) -> None:
    if not ids:
        return
    p = _attempted_state_path(out)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(sorted(ids), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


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
    src_dirs = (
        src_dirs
        if src_dirs is not None
        else [
            REPO_ROOT / "examples" / "asi",
            REPO_ROOT / "examples",
            REPO_ROOT / "crates" / "axon-forge-intel" / "tests" / "corpus" / "references",
            Path("/home/cklaus/projects/aicoding/compilebench/benchmarks"),
        ]
    )
    seen = load_seen(out)
    attempted_before = _load_attempted_ids(out)
    summary: dict[str, Any] = {
        "schema": SCHEMA, "mode": mode, "dry_run": dry_run, "synth": 0, "distill": 0,
        "out": str(out), "skipped": [], "reason": None, "distill_stats": {},
    }
    records: list[dict[str, Any]] = []
    synth: list[dict[str, Any]] = []
    sources = discover_sources(src_dirs)
    if mode in ("synth", "all", "distill"):
        # distill reuses synth tasks as prompts; only synth/all persist them
        synth = generate_synth_records(
            sources, max_pairs=max_pairs, axon_bin=axon_bin, cmd_fn=cmd_fn,
            root=REPO_ROOT, seen=set() if mode == "distill" else set(seen),
        )
    if mode in ("synth", "all"):
        for r in synth:
            r.setdefault("super_teacher_tier", "verifier_backed_synth")
            r.setdefault("sample_weight", 2.0)
        records += synth
        summary["synth"] = len(synth)
    if mode in ("distill", "all"):
        # Combine newly generated synth tasks with persisted undistilled synth-* tasks so
        # distillation keeps making progress even after synth mutations are exhausted.
        exclude_distill = seen | attempted_before
        distill_candidates: list[dict[str, Any]] = []
        cand_tids: set[str] = set()
        for s in synth + load_existing_synth_tasks(out, exclude_distill):
            tid = str(s.get("task_id") or "")
            dtid = "distill-" + tid.removeprefix("synth-")
            if not tid or tid in cand_tids or dtid in exclude_distill:
                continue
            cand_tids.add(tid)
            distill_candidates.append(s)
        summary["distill_candidates"] = len(distill_candidates)
        if in_blackout(now):
            summary["skipped"].append("distill_blackout_07:00Z-10:00Z")
        elif dry_run:
            summary["skipped"].append("distill_dry_run")
        elif http_fn is default_http_json and _student_inkling_stopped(STUDENT["url"]):
            summary["skipped"].append("student_inkling_stopped")
        else:
            d_stats: dict[str, Any] = {}
            newly_attempted: list[str] = []
            pairs = distill_pairs(
                distill_candidates,
                http_fn=http_fn,
                verifier=verifier or make_verifier(axon_bin, cmd_fn),
                max_pairs=max_pairs,
                max_attempts=max(max_pairs * 3, 12),
                stats=d_stats,
                attempted_ids=newly_attempted,
            )
            pairs = [p for p in pairs if p["task_id"] not in seen]
            for p in pairs:
                p.setdefault("super_teacher_tier", "teacher_distill")
                p.setdefault("sample_weight", 1.0)
            records += pairs
            summary["distill"] = len(pairs)
            summary["distill_stats"] = d_stats
            # Teacher-ceiling detection: when student already agrees with teacher >= 85%,
            # shift bonus budget to verifier-backed compiler-fix synthesis (which can exceed teacher).
            st_ok = int(d_stats.get("student_ok") or 0)
            st_agreed = int(d_stats.get("student_agreed") or 0)
            agreement_rate = round(st_agreed / st_ok, 4) if st_ok > 0 else 0.0
            summary["teacher_agreement_rate"] = agreement_rate
            teacher_ceiling = (st_ok >= 10 and agreement_rate >= 0.85)
            summary["teacher_ceiling_reached"] = teacher_ceiling
            if teacher_ceiling and mode == "all":
                bonus_seen = set(seen) | {str(r.get("task_id") or "") for r in records}
                bonus_synth = generate_synth_records(
                    sources,
                    max_pairs=max(1, max_pairs // 2),
                    axon_bin=axon_bin,
                    cmd_fn=cmd_fn,
                    root=REPO_ROOT,
                    seen=bonus_seen,
                )
                for r in bonus_synth:
                    r["super_teacher_tier"] = "verifier_backed_synth_ceiling_shift"
                    r["sample_weight"] = 2.5
                records += bonus_synth
                summary["synth"] += len(bonus_synth)
                summary["bonus_verifier_synth"] = len(bonus_synth)
            if newly_attempted:
                _save_attempted_ids(out, attempted_before | set(newly_attempted))
    if not dry_run:
        append_records(out, records)
    summary["written"] = 0 if dry_run else len(records)
    if summary["written"] == 0:
        if dry_run:
            summary["reason"] = (
                f"dry_run (synth_ready={summary['synth']}, distill_candidates={summary.get('distill_candidates', 0)})"
            )
        elif summary["skipped"]:
            summary["reason"] = ",".join(summary["skipped"])
        else:
            ds = summary.get("distill_stats") or {}
            if ds.get("student_err"):
                summary["reason"] = f"student_endpoint_error: {ds.get('last_error')}"
            elif ds.get("teacher_err"):
                summary["reason"] = f"teacher_endpoint_error: {ds.get('last_error')}"
            elif ds.get("attempted", 0) > 0 and ds.get("student_agreed", 0) > 0:
                summary["reason"] = f"student_matched_teacher_on_{ds['student_agreed']}_of_{ds['attempted']}_attempts"
            elif ds.get("attempted", 0) > 0 and ds.get("teacher_unverified", 0) == ds.get("attempted", 0):
                summary["reason"] = "teacher_outputs_failed_local_verifier"
            elif not sources:
                summary["reason"] = "no_standalone_sources_discovered"
            else:
                summary["reason"] = "all_synth_and_distill_tasks_already_processed"
    return summary


def run_self_test() -> dict[str, Any]:
    """Offline invariants covering Bearer auth header injection, distill backfill, and diagnostic reasons."""
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="lds-selftest-") as td:
        tmp = Path(td)
        tok = tmp / "client.token"
        tok.write_text("test-secret-token\n", encoding="utf-8")
        hdrs_student = load_student_auth_headers(STUDENT["url"], token_file=tok)
        hdrs_teacher = load_student_auth_headers(TEACHER["url"], token_file=tok)
        checks["student_auth_attached"] = hdrs_student.get("Authorization") == "Bearer test-secret-token"
        checks["teacher_no_auth_leak"] = hdrs_teacher == {}

        src = tmp / "src"
        src.mkdir()
        good_py = "def add(a, b):\n    return a + b\n"
        (src / "g.py").write_text(good_py, encoding="utf-8")
        out = tmp / "dpo.jsonl"
        r_synth = run(mode="synth", max_pairs=5, out=out, now=dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc), src_dirs=[src])
        checks["synth_wrote_initial"] = r_synth["written"] >= 1

        # Second run in mode='all': synth is exhausted, MUST still distill from persisted synth-* tasks!
        def fake_http(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
            txt = good_py if ":18307" in url else "def add(:\n"
            return {"choices": [{"message": {"content": txt}}]}

        r_backfill = run(
            mode="all", max_pairs=2, out=out,
            now=dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc),
            src_dirs=[src], http_fn=fake_http,
        )
        checks["distill_backfilled_after_synth_exhausted"] = (
            r_backfill["synth"] == 0 and r_backfill["distill"] >= 1 and r_backfill["written"] >= 1
        )

        # Third run when student errors: must emit clear diagnostic reason instead of silent 0.
        out2 = tmp / "dpo2.jsonl"
        def err_http(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
            if ":18485" in url:
                raise RuntimeError("HTTP Error 401: Unauthorized")
            return {"choices": [{"message": {"content": good_py}}]}

        r_err = run(
            mode="distill", max_pairs=1, out=out2,
            now=dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc),
            src_dirs=[src], http_fn=err_http,
        )
        checks["diagnostic_reason_on_student_err"] = (
            r_err["written"] == 0 and "student_endpoint_error" in str(r_err.get("reason") or "")
        )

        # Fourth check: <think> stripping + teacher_unverified must advance attempted_ids (no infinite retry loop).
        think_reply = "<think>bad snippet:\n```py\ndef broken(:\n```\n</think>\n```py\n" + good_py + "```"
        checks["extract_code_strips_think"] = extract_code(think_reply).strip() == good_py.strip()

        out3 = tmp / "dpo3.jsonl"
        run(mode="synth", max_pairs=2, out=out3, now=dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc), src_dirs=[src])
        def unverified_teacher_http(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "def still_broken(:\n"}}]}

        r_unv1 = run(
            mode="distill", max_pairs=2, out=out3,
            now=dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc),
            src_dirs=[src], http_fn=unverified_teacher_http,
        )
        r_unv2 = run(
            mode="distill", max_pairs=2, out=out3,
            now=dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc),
            src_dirs=[src], http_fn=unverified_teacher_http,
        )
        checks["teacher_unverified_advances_attempted"] = (
            int(r_unv1.get("distill_stats", {}).get("teacher_unverified", 0)) >= 1
            and int(r_unv2.get("distill_candidates", -1)) == 0
        )

        # Fifth check: student endpoint errors circuit-break after 2 failures (protects GPU 1 teacher!).
        out4 = tmp / "dpo4.jsonl"
        teacher_calls = {"n": 0}
        def cb_http(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
            if ":18307" in url:
                teacher_calls["n"] += 1
                return {"choices": [{"message": {"content": good_py}}]}
            raise RuntimeError("HTTP Error 503: Inkling is not accepting requests")

        fake_tasks = [
            {"task_id": f"synth-cb-{i}", "lang": "py", "prompt": "fix", "diagnostic": "err"}
            for i in range(6)
        ]
        cb_stats: dict[str, Any] = {}
        distill_pairs(
            fake_tasks,
            http_fn=cb_http,
            verifier=lambda _l, _c: True,
            max_pairs=6,
            max_attempts=6,
            stats=cb_stats,
        )
        checks["student_err_circuit_breaks_at_2"] = (
            cb_stats.get("student_circuit_open") is True and teacher_calls["n"] == 2
        )
        st_stopped = tmp / "inkling_stopped.json"
        st_stopped.write_text(json.dumps({"state": "stopped"}), encoding="utf-8")
        checks["student_stopped_preflight_detects_stopped"] = (
            _student_inkling_stopped(STUDENT["url"], status_path=st_stopped) is True
            and _student_inkling_stopped(TEACHER["url"], status_path=st_stopped) is False
        )
    return {"ok": all(checks.values()), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local GPU1->GPU0 distillation + synthetic compiler-fix generator")
    ap.add_argument("--mode", choices=("synth", "distill", "all"), default="all")
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--src-dir", type=Path, action="append", default=None, help="extra/injected source dir (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, sort_keys=True))
        return 0 if res["ok"] else 1
    res = run(mode=args.mode, max_pairs=args.max_pairs, out=args.out, dry_run=args.dry_run, src_dirs=args.src_dir)
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
