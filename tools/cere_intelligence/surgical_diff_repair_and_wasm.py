"""PM Product Gap #4: surgical diff-only Turn-2/3 repair and a <5 ms hot-tool wrapper.

Components: failing-function extraction (Python ast / Rust brace parser), a
diff-only repair prompt builder, a strict unified-diff applier, a KV-prefix
alignment checker, a pass/kTok recovery calculator, and a SHA-256-pinned
rustc hot-tool wrapper. Python stdlib only. All timestamps are Eastern Time.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_SYSTEM_PREFIX = (
    "You are a precise code-repair engine. You receive one failing function, one "
    "failing assertion and a counterexample. Reply with a single unified diff "
    "(---/+++ headers and @@ hunks) and no prose, no code fences, no full-file rewrites."
)


def now_et_str() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _est_tokens(text: str, chars_per_token: float = 4.0) -> int:
    return math.ceil(len(text) / chars_per_token) if text else 0


# --------------------------------------------------------------------------- #
# 2. Failing function extraction + surgical repair prompt
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExtractedFunction:
    name: str
    start_line: int  # 1-based, includes decorators / attributes
    end_line: int  # 1-based, inclusive
    code: str
    language: str


def _norm_lang(language: str) -> str:
    lang = language.strip().lower()
    if lang in ("python", "py"):
        return "python"
    if lang in ("rust", "rs"):
        return "rust"
    raise ValueError(f"unsupported language: {language!r}")


_RUST_CHAR = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^\\'\n])'")
_RUST_RAW = re.compile(r'b?r(#*)"')


def _mask_rust(src: str) -> str:
    """Blank out comments, strings and char literals (newlines preserved)."""
    out = list(src)
    n, i = len(src), 0

    def blank(a: int, b: int) -> None:
        for k in range(a, min(b, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            blank(i, j)
            i = j
        elif c in "rb" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")) and (
            m := _RUST_RAW.match(src, i)
        ):
            end = src.find('"' + m.group(1), m.end())
            j = n if end < 0 else end + 1 + len(m.group(1))
            blank(i, j)
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            blank(i, j + 1)
            i = j + 1
        elif c == "'" and (m := _RUST_CHAR.match(src, i)):
            blank(i, m.end())
            i = m.end()
        else:
            i += 1
    return "".join(out)


def _extract_rust(source: str, name: str) -> ExtractedFunction:
    masked = _mask_rust(source)
    lines = source.split("\n")
    pat = re.compile(r"(?<![A-Za-z0-9_])fn\s+" + re.escape(name) + r"\s*[<(]")
    for m in pat.finditer(masked):
        depth, j, n = 0, m.end() - 1, len(masked)
        while j < n:  # find the body '{' (or a ';' meaning no body) outside ()/[]
            ch = masked[j]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif depth <= 0 and ch in "{;":
                break
            j += 1
        if j >= n or masked[j] == ";":
            continue
        braces, k = 0, j
        while k < n:
            if masked[k] == "{":
                braces += 1
            elif masked[k] == "}":
                braces -= 1
                if braces == 0:
                    break
            k += 1
        if braces != 0:
            continue
        start = masked.count("\n", 0, m.start()) + 1
        end = masked.count("\n", 0, k) + 1
        while start > 1 and lines[start - 2].strip().startswith(("#[", "///")):
            start -= 1
        return ExtractedFunction(name, start, end, "\n".join(lines[start - 1:end]), "rust")
    raise ValueError(f"rust function {name!r} not found")


def _extract_python(source: str, name: str) -> ExtractedFunction:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"cannot parse python source: {exc}") from exc
    found = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    ]
    if not found:
        raise ValueError(f"python function {name!r} not found")
    node = min(found, key=lambda n: n.lineno)
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    end = node.end_lineno or node.lineno
    return ExtractedFunction(name, start, end, "\n".join(source.split("\n")[start - 1:end]), "python")


def extract_failing_function(source: str, function_name: str, language: str = "python") -> ExtractedFunction:
    lang = _norm_lang(language)
    return _extract_python(source, function_name) if lang == "python" else _extract_rust(source, function_name)


@dataclass(frozen=True)
class SurgicalRepairPrompt:
    turn: int
    file_path: str
    function_name: str
    language: str
    system_prefix: str
    user_prompt: str
    full_prompt: str
    extracted: ExtractedFunction
    full_file_tokens: int
    surgical_tokens: int
    token_savings_pct: float


def build_surgical_repair_prompt(
    file_path: str,
    source: str,
    function_name: str,
    failing_assertion: str,
    counterexample: dict,
    turn: int = 2,
    language: str = "python",
    shared_system_prefix: str = DEFAULT_SYSTEM_PREFIX,
) -> SurgicalRepairPrompt:
    if turn not in (2, 3):
        raise ValueError(f"turn must be 2 or 3, got {turn!r}")
    fn = extract_failing_function(source, function_name, language)
    cex = json.dumps(counterexample, separators=(",", ":"), sort_keys=True)
    fence = fn.language
    tail = (
        f"Failing assertion:\n{failing_assertion.strip()}\n\n"
        f"Counterexample (JSON):\n{cex}\n\n"
        "Output ONLY a unified diff against the file. Hunk line numbers are file "
        "line numbers; context and removed lines must match the file exactly."
    )
    user = (
        f"Repair turn {turn}. File: {file_path}\n"
        f"Function `{fn.name}` (file lines {fn.start_line}-{fn.end_line}):\n"
        f"```{fence}\n{fn.code}\n```\n\n{tail}"
    )
    full = f"{shared_system_prefix}\n\n{user}"
    naive = (
        f"{shared_system_prefix}\n\nRepair turn {turn}. File: {file_path}\n"
        f"```{fence}\n{source}\n```\n\n{tail}"
    )
    full_t, surg_t = _est_tokens(naive), _est_tokens(full)
    savings = round((1.0 - surg_t / full_t) * 100.0, 2) if full_t else 0.0
    return SurgicalRepairPrompt(
        turn, file_path, fn.name, fn.language, shared_system_prefix, user, full, fn,
        full_t, surg_t, savings,
    )


# --------------------------------------------------------------------------- #
# 3. Unified diff applier
# --------------------------------------------------------------------------- #
class DiffApplyError(ValueError):
    """Raised internally when a diff is malformed or does not match the original."""


@dataclass(frozen=True)
class DiffApplyResult:
    ok: bool
    patched_text: str
    hunks_applied: int
    lines_added: int
    lines_removed: int
    error: str = ""


@dataclass
class _Hunk:
    old_start: int
    old_count: int
    new_count: int
    ops: list[tuple[str, str]] = field(default_factory=list)
    old_no_nl: bool = False
    new_no_nl: bool = False


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_hunks(diff_text: str) -> list[_Hunk]:
    lines = [ln for ln in diff_text.replace("\r\n", "\n").split("\n") if not ln.startswith("```")]
    if lines and lines[-1] == "":
        lines.pop()
    hunks: list[_Hunk] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        m = _HUNK_RE.match(line)
        if not m:
            if hunks and line.startswith("--- "):
                raise DiffApplyError("multi-file diffs are not supported")
            if hunks and line.strip():
                raise DiffApplyError(f"unexpected line after hunk: {line!r}")
            i += 1  # headers (---/+++/diff/index) or blank separators
            continue
        h = _Hunk(int(m.group(1)), int(m.group(2) or 1) if m.group(2) is not None else 1,
                  int(m.group(4)) if m.group(4) is not None else 1)
        i += 1
        old_seen = new_seen = 0
        while old_seen < h.old_count or new_seen < h.new_count:
            if i >= n:
                raise DiffApplyError(f"hunk @@ -{h.old_start} truncated: counts do not match body")
            ln = lines[i]
            tag, text = (ln[0], ln[1:]) if ln else (" ", "")
            if tag == " ":
                old_seen, new_seen = old_seen + 1, new_seen + 1
            elif tag == "-":
                old_seen += 1
            elif tag == "+":
                new_seen += 1
            else:
                raise DiffApplyError(f"invalid hunk line: {ln!r}")
            h.ops.append((tag, text))
            i += 1
            while i < n and lines[i].startswith("\\"):  # "\ No newline at end of file"
                if tag in (" ", "+"):
                    h.new_no_nl = True
                if tag in (" ", "-"):
                    h.old_no_nl = True
                i += 1
        if old_seen != h.old_count or new_seen != h.new_count:
            raise DiffApplyError(f"hunk @@ -{h.old_start} line counts disagree with header")
        while i < n and lines[i].startswith("\\"):
            i += 1
        hunks.append(h)
    return hunks


def apply_unified_diff(original_text: str, diff_text: str) -> DiffApplyResult:
    def fail(msg: str) -> DiffApplyResult:
        return DiffApplyResult(False, original_text, 0, 0, 0, msg)

    try:
        hunks = _parse_hunks(diff_text)
        if not hunks:
            raise DiffApplyError("no hunks found in diff")
        had_nl = original_text.endswith("\n")
        orig = [] if original_text == "" else (original_text[:-1] if had_nl else original_text).split("\n")
        out: list[str] = []
        pos, added, removed = 0, 0, 0
        final_nl = had_nl if orig else True
        for idx, h in enumerate(hunks, 1):
            start = h.old_start - 1 if h.old_count > 0 else h.old_start
            if start < pos:
                raise DiffApplyError(f"hunk {idx} overlaps or is out of order")
            if start + h.old_count > len(orig):
                raise DiffApplyError(f"hunk {idx} extends past end of file ({len(orig)} lines)")
            out.extend(orig[pos:start])
            cur = start
            for tag, text in h.ops:
                if tag in (" ", "-"):
                    if orig[cur] != text:
                        raise DiffApplyError(
                            f"hunk {idx} mismatch at line {cur + 1}: expected {text!r}, found {orig[cur]!r}"
                        )
                    cur += 1
                    if tag == " ":
                        out.append(text)
                    else:
                        removed += 1
                else:
                    out.append(text)
                    added += 1
            pos = cur
            if pos == len(orig):  # hunk reaches EOF: it decides trailing-newline state
                if h.old_no_nl and had_nl:
                    raise DiffApplyError(f"hunk {idx} claims no trailing newline but file has one")
                if not h.old_no_nl and orig and not had_nl:
                    raise DiffApplyError(f"hunk {idx} expects trailing newline but file has none")
                final_nl = not h.new_no_nl
        out.extend(orig[pos:])
        patched = "\n".join(out) + ("\n" if out and final_nl else "")
        return DiffApplyResult(True, patched, len(hunks), added, removed, "")
    except DiffApplyError as exc:
        return fail(str(exc))


# --------------------------------------------------------------------------- #
# 4. KV-prefix alignment
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KVPrefixAlignmentReport:
    shared_prefix_chars: int
    shared_prefix_tokens: int
    aligned_blocks: int
    aligned_prefix_tokens: int
    repair_prompt_tokens: int
    prefix_hit_ratio: float  # aligned reusable tokens / repair-prompt tokens
    aligned: bool
    diagnostics: list[str]


_TS_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?|\b\d{2}:\d{2}:\d{2}\b|\b1[6-9]\d{8}\b"
)


def check_kv_prefix_alignment(
    turn1_prompt: str,
    repair_prompt: str,
    min_shared_prefix_chars: int = 64,
    chars_per_token: float = 4.0,
    kv_block_tokens: int = 16,
) -> KVPrefixAlignmentReport:
    if chars_per_token <= 0 or kv_block_tokens <= 0:
        raise ValueError("chars_per_token and kv_block_tokens must be positive")
    lcp = len(os.path.commonprefix([turn1_prompt, repair_prompt]))
    tokens = int(lcp / chars_per_token)
    blocks = tokens // kv_block_tokens
    aligned_tokens = blocks * kv_block_tokens
    rep_tokens = _est_tokens(repair_prompt, chars_per_token)
    ratio = round(aligned_tokens / rep_tokens, 4) if rep_tokens else 0.0
    diags: list[str] = []
    if turn1_prompt == repair_prompt:
        diags.append("prompts are identical; nothing turn-specific follows the shared prefix")
    if lcp < min(len(turn1_prompt), len(repair_prompt)):
        a, b = turn1_prompt[lcp:lcp + 80], repair_prompt[lcp:lcp + 80]
        diags.append(f"prefixes diverge at char {lcp}: turn1={a!r} repair={b!r}")
        if lcp < min_shared_prefix_chars:
            first_a, first_b = turn1_prompt.split("\n", 1)[0], repair_prompt.split("\n", 1)[0]
            if first_a != first_b:
                diags.append("prefix-breaking drift: system header differs on the first line")
            for label, text in (("turn1", turn1_prompt), ("repair", repair_prompt)):
                if _TS_RE.search(text[: lcp + 120]):
                    diags.append(f"prefix-breaking drift: timestamp/epoch injected near the start of {label} prompt")
    if lcp < min_shared_prefix_chars:
        diags.append(f"shared prefix {lcp} chars < required {min_shared_prefix_chars}")
    if blocks == 0:
        diags.append(f"shared prefix covers no full KV block ({kv_block_tokens} tokens)")
    elif tokens - aligned_tokens:
        diags.append(f"{tokens - aligned_tokens} shared tokens fall in a partial block and are not reusable")
    aligned = lcp >= min_shared_prefix_chars and blocks >= 1
    return KVPrefixAlignmentReport(lcp, tokens, blocks, aligned_tokens, rep_tokens, ratio, aligned, diags)


# --------------------------------------------------------------------------- #
# 5. pass/kTok recovery
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PassPerKTokReport:
    turn1_pass_rate: float
    combined_pass_rate: float
    turn1_pass_per_ktok: float
    combined_pass_per_ktok: float
    marginal_recovery_pass_per_ktok: float
    efficiency_gain_vs_naive_pct: float | None


def _per_ktok(passes: int, tokens: int) -> float:
    return passes / (tokens / 1000.0) if tokens > 0 else 0.0


def compute_pass_per_ktok_recovery(
    turn1_passes: int,
    turn2_3_recoveries: int,
    total_tasks: int,
    turn1_tokens: int,
    repair_tokens: int,
    naive_full_file_repair_tokens: int | None = None,
) -> PassPerKTokReport:
    if total_tasks <= 0:
        raise ValueError("total_tasks must be positive")
    if min(turn1_passes, turn2_3_recoveries, turn1_tokens, repair_tokens) < 0:
        raise ValueError("counts and tokens must be non-negative")
    if turn1_passes + turn2_3_recoveries > total_tasks:
        raise ValueError("passes + recoveries exceed total_tasks")
    combined = turn1_passes + turn2_3_recoveries
    combined_ppk = _per_ktok(combined, turn1_tokens + repair_tokens)
    gain: float | None = None
    if naive_full_file_repair_tokens is not None:
        naive_ppk = _per_ktok(combined, turn1_tokens + naive_full_file_repair_tokens)
        gain = round((combined_ppk / naive_ppk - 1.0) * 100.0, 2) if naive_ppk > 0 else 0.0
    return PassPerKTokReport(
        turn1_passes / total_tasks,
        combined / total_tasks,
        _per_ktok(turn1_passes, turn1_tokens),
        combined_ppk,
        _per_ktok(turn2_3_recoveries, repair_tokens),
        gain,
    )


# --------------------------------------------------------------------------- #
# 6. Rust/WASM hot-tool wrapper with SHA-256 pinning
# --------------------------------------------------------------------------- #
class PinVerificationError(RuntimeError):
    """Pinned artifact is missing or its SHA-256 no longer matches the manifest."""


@dataclass(frozen=True)
class HotToolPinManifest:
    tool_name: str
    target: str
    rust_source_sha256: str
    artifact_sha256: str
    artifact_path: str
    source_path: str
    rustc_path: str
    rustc_version: str
    compile_ms: float
    created_at_et: str
    manifest_path: str = ""

    @staticmethod
    def load(path: Path) -> "HotToolPinManifest":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return HotToolPinManifest(**data)
        except (OSError, ValueError, TypeError) as exc:
            raise PinVerificationError(f"unreadable pin manifest {path}: {exc}") from exc


@dataclass(frozen=True)
class HotToolExecResult:
    tool_name: str
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    within_budget: bool
    latency_budget_ms: float
    sha256_verified: bool
    executed_at_et: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class WasmHotToolWrapper:
    def __init__(self, cache_dir: Path, latency_budget_ms: float = 5.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.latency_budget_ms = latency_budget_ms

    @staticmethod
    def find_rustc() -> Path | None:
        found = shutil.which("rustc")
        if found:
            return Path(found)
        cand = Path.home() / ".cargo/bin/rustc"
        return cand if cand.is_file() and os.access(cand, os.X_OK) else None

    @staticmethod
    def _wasm_target_installed(rustc: Path) -> bool:
        try:
            sysroot = subprocess.run([str(rustc), "--print", "sysroot"], capture_output=True,
                                     text=True, timeout=20, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return False
        return (Path(sysroot) / "lib/rustlib/wasm32-unknown-unknown/lib").is_dir()

    def compile_and_pin(self, tool_name: str, rust_source: str, target: str = "auto") -> HotToolPinManifest:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", tool_name):
            raise ValueError(f"invalid tool_name: {tool_name!r}")
        rustc = self.find_rustc()
        if rustc is None:
            raise RuntimeError("rustc not found (PATH or ~/.cargo/bin/rustc)")
        wasm = target == "wasm32-unknown-unknown"
        if target != "auto" and not wasm:
            raise ValueError("target must be 'auto' or 'wasm32-unknown-unknown'")
        if wasm and not self._wasm_target_installed(rustc):
            raise RuntimeError("wasm32-unknown-unknown target not installed (rustup target add ...)")
        src_sha = hashlib.sha256(rust_source.encode("utf-8")).hexdigest()
        resolved = "wasm32-unknown-unknown" if wasm else "native"
        work = self.cache_dir / f"{tool_name}-{resolved}-{src_sha[:16]}"
        manifest_path = work / "pin.json"
        if manifest_path.exists():  # immutable: identical source+target reuses the existing pin
            existing = HotToolPinManifest.load(manifest_path)
            self.verify_pin(manifest_path)
            return existing
        work.mkdir(parents=True, exist_ok=True)
        src_path = work / f"{tool_name}.rs"
        src_path.write_text(rust_source, encoding="utf-8")
        art_path = work / (f"{tool_name}.wasm" if wasm else tool_name)
        cmd = [str(rustc), "-O", "--edition", "2021", str(src_path), "-o", str(art_path)]
        cmd += ["--target", "wasm32-unknown-unknown", "--crate-type", "cdylib"] if wasm else []
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not art_path.is_file():
            raise RuntimeError(f"rustc failed ({proc.returncode}): {proc.stderr.strip()[:2000]}")
        ver = subprocess.run([str(rustc), "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
        manifest = HotToolPinManifest(
            tool_name=tool_name, target=resolved, rust_source_sha256=src_sha,
            artifact_sha256=_sha256_file(art_path), artifact_path=str(art_path),
            source_path=str(src_path), rustc_path=str(rustc), rustc_version=ver,
            compile_ms=round(compile_ms, 3), created_at_et=now_et_str(),
            manifest_path=str(manifest_path),
        )
        fd, tmp = tempfile.mkstemp(dir=work, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(asdict(manifest), fh, indent=2, sort_keys=True)
        os.chmod(tmp, 0o444)
        os.replace(tmp, manifest_path)
        return manifest

    def verify_pin(self, manifest_path: Path) -> bool:
        m = HotToolPinManifest.load(Path(manifest_path))
        art = Path(m.artifact_path)
        if not art.is_file():
            raise PinVerificationError(f"pinned artifact missing: {art}")
        actual = _sha256_file(art)
        if actual != m.artifact_sha256:
            raise PinVerificationError(
                f"SHA-256 mismatch for {m.tool_name}: pinned {m.artifact_sha256}, actual {actual}"
            )
        return True

    def execute_pinned(
        self, manifest_path: Path, stdin_payload: str = "", args: list[str] | None = None
    ) -> HotToolExecResult:
        self.verify_pin(manifest_path)  # fail closed BEFORE any execution
        m = HotToolPinManifest.load(Path(manifest_path))
        cmd = [m.artifact_path]
        if m.target == "wasm32-unknown-unknown":
            runtime = shutil.which("wasmtime") or shutil.which("wasmer")
            if runtime is None:
                raise RuntimeError("no WASM runtime (wasmtime/wasmer) on PATH")
            cmd = [runtime, m.artifact_path]
        cmd += list(args or [])
        rc, out, err = -1, "", ""
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, input=stdin_payload, capture_output=True, text=True, timeout=10)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            err = "timeout after 10s"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return HotToolExecResult(
            m.tool_name, rc, out, err, elapsed_ms, elapsed_ms < self.latency_budget_ms,
            self.latency_budget_ms, True, now_et_str(),
        )
