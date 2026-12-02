#!/usr/bin/env python3
"""
Loopgate Cost Shield v2 (#81-#87, #89).

Components:
  - #81 SearchReplaceDiffEnforcer:
      Converts/validates full-file rewrites vs minimal SEARCH/REPLACE hunks,
      injects compact diff instructions, parses & applies SEARCH/REPLACE blocks
      cleanly, and measures exact output-token savings.
  - #82 AstSurgicalSlicer:
      AST-surgical slicer for Python (stdlib `ast`) and Rust/TypeScript
      (structured symbol + brace parser) that extracts only touched symbols +
      20 lines of surrounding context + compact file outline (50-75%+ input
      token reduction on real multi-symbol files).
  - #83 AnthropicBatchExporter:
      Converts offline harvest/eval/judge queues (e.g.
      `trainloop_verified_trajectories.jsonl`) into Anthropic Message Batches
      API JSONL (`custom_id`, `params`) with secret scrubbing and exact 50%
      Batch API discount calculation.
  - #84 DynamicToolSubsetPruner (ToolRAG):
      Prunes 30-50 tool JSON schemas down to core tools + top-K prompt-relevant
      tools while preserving canonical prefix ordering so Anthropic prompt-cache
      hit rates remain intact.
  - #85 CacheControlBreakpointOptimizer:
      Optimizes Anthropic `cache_control: {"type": "ephemeral"}` breakpoint
      placement across `tools`, `system`, and stable conversation history
      boundaries while strictly enforcing Anthropic's max 4 breakpoints limit.
  - #86 OpusPlanLocalExecuteOrchestrator:
      Multi-step "Opus Plans, Local Executes" state machine (Turn 1 frontier
      plan -> Turns 2..N local GPU0/1 execution, escalating to frontier only on
      persistent blockers) with exact per-session USD savings accounting.
  - #87 LocalPreCompactor:
      Triggers proactive local compaction (GPU 1 Qwen3.8 optional hook or
      deterministic extractive summarizer) before sessions cross the 180K token
      cliff, preserving recent turns and verified tool outputs.
  - #89 RepoToolSpendTracker:
      Streams real `/root/.claude-code-router/training-data/turnrefs-*.jsonl`
      (gracefully handling missing/partial files) to break down USD spend by
      repo, client tool (`claude-code`, `micode`, `omp`), session, and day,
      emitting automatic soft-cap downshift policy (`fusen` -> `fusen-fast`).

SAFETY INVARIANTS:
  - Strictly read-only against `/root/.claude-code-router/training-data/`.
  - NEVER touches live Loopgate, GPU 1 `:18307`, `cere-t4.service`, or `evo`.
  - Fail-closed secret hygiene in exported batch payloads and summaries.
"""

from __future__ import annotations

import argparse
import ast
import copy
import datetime as dt
import difflib
import hashlib
import json
import math
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

DEFAULT_CAPTURE_DIR = Path("/root/.claude-code-router/training-data")
DEFAULT_TRAJECTORIES_PATH = Path(
    "/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl"
)

# Per-million token pricing: (input, cache_write, cache_read, output)
DEFAULT_MODEL_PRICING_PER_M: dict[str, tuple[float, float, float, float]] = {
    "opus": (15.0, 18.75, 1.5, 75.0),
    "sonnet": (3.0, 3.75, 0.3, 15.0),
    "haiku": (1.0, 1.25, 0.1, 5.0),
    "fable": (1.0, 1.25, 0.1, 5.0),
    "local": (0.0, 0.0, 0.0, 0.0),
}

try:
    import loopgate_optimizer as _lgo  # type: ignore

    MODEL_PRICING_PER_M: dict[str, tuple[float, float, float, float]] = {
        **DEFAULT_MODEL_PRICING_PER_M,
        **getattr(_lgo, "MODEL_PRICING_PER_M", {}),
    }
except Exception:
    MODEL_PRICING_PER_M = dict(DEFAULT_MODEL_PRICING_PER_M)

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("bearer_secret", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9_\-\.]{20,}\b")),
]

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def estimate_tokens(text: Any) -> int:
    """Deterministic lightweight BPE-like token estimator (~3.8 chars/token for code/JSON)."""
    if text is None:
        return 0
    if not isinstance(text, str):
        text = json.dumps(text, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    if not text:
        return 0
    # Blend char length and lexical tokens so code punctuation & JSON keys are reflected accurately.
    char_est = math.ceil(len(text) / 3.8)
    lex_est = len(TOKEN_RE.findall(text))
    return max(1, int(round(0.6 * char_est + 0.4 * lex_est)))


def scrub_secrets(text: str) -> tuple[str, int]:
    """Redact known credential patterns deterministically."""
    if not text:
        return text, 0
    out = text
    total = 0
    for name, pat in SECRET_PATTERNS:
        out, n = pat.subn(f"[REDACTED:{name}]", out)
        total += n
    return out, total


def infer_model_tier(model_name: str | None, route: str | None = None) -> str:
    """Map concrete Anthropic/local model IDs to pricing tiers."""
    r = (route or "").lower()
    m = (model_name or "").lower()
    if (
        r in ("model-substitute", "local", "gpu0", "gpu1", "cere")
        or any(k in m for k in ("qwen", "inkling", "gemma", "fusen-local", "local"))
    ):
        return "local"
    if "opus" in m:
        return "opus"
    if "sonnet" in m:
        return "sonnet"
    if "haiku" in m:
        return "haiku"
    if "fable" in m:
        return "fable"
    if not m and r == "anthropic-direct":
        return "sonnet"
    return "local" if not m else "sonnet"


def compute_usage_cost_usd(
    usage: dict[str, Any] | None,
    tier: str,
    *,
    batch_discount: float = 1.0,
) -> float:
    """Compute exact USD cost from Anthropic usage dict and tier pricing."""
    if not usage or tier == "local":
        return 0.0
    p_in, p_cw, p_cr, p_out = MODEL_PRICING_PER_M.get(tier, MODEL_PRICING_PER_M["sonnet"])
    in_tok = int(usage.get("input_tokens") or 0)
    cw_tok = int(usage.get("cache_creation_input_tokens") or 0)
    cr_tok = int(usage.get("cache_read_input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    raw = (
        in_tok * p_in
        + cw_tok * p_cw
        + cr_tok * p_cr
        + out_tok * p_out
    ) / 1_000_000.0
    return round(raw * batch_discount, 8)


# =============================================================================
# #81 SearchReplaceDiffEnforcer
# =============================================================================

SEARCH_REPLACE_MARKER = "<<<<<<< SEARCH"
DIVIDER_MARKER = "======="
REPLACE_END_MARKER = ">>>>>>> REPLACE"

COMPACT_DIFF_INSTRUCTION = (
    "[Loopgate Cost Shield #81 — Compact Diff Policy]\n"
    "For edits to existing files, NEVER output full-file rewrites.\n"
    "Emit ONLY minimal SEARCH/REPLACE blocks with 2-3 lines of unique context:\n"
    "<<<<<<< SEARCH\n"
    "<exact existing lines>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE\n"
)


@dataclass
class SearchReplaceBlock:
    search: str
    replace: str
    file_path: str | None = None
    index: int = 0


@dataclass
class ApplyResult:
    ok: bool
    updated_content: str
    applied_count: int
    failed_blocks: list[dict[str, Any]] = field(default_factory=list)
    changed_lines: int = 0


@dataclass
class DiffValidationReport:
    mode: str  # "search_replace" | "full_rewrite" | "invalid_diff"
    compliant: bool
    block_count: int
    apply_ok: bool
    full_rewrite_tokens: int
    diff_tokens: int
    tokens_saved: int
    savings_pct: float
    reason: str
    converted_diff: str | None = None


class SearchReplaceDiffEnforcer:
    """
    #81: Enforces minimal SEARCH/REPLACE diff blocks instead of wasteful
    full-file rewrites, parses/applies blocks cleanly, converts full rewrites
    to minimal hunks, and benchmarks exact output-token savings.
    """

    BLOCK_RE = re.compile(
        r"(?:^FILE:\s*(?P<file>[^\n]+)\n)?"
        r"<<<<<<< SEARCH\r?\n(?P<search>.*?)\r?\n=======\r?\n(?P<replace>.*?)\r?\n>>>>>>> REPLACE",
        re.DOTALL | re.MULTILINE,
    )

    def inject_diff_instructions(
        self,
        system_prompt: str | list[dict[str, Any]],
        *,
        min_file_lines: int = 40,
    ) -> str | list[dict[str, Any]]:
        """Idempotently inject compact SEARCH/REPLACE policy into a system prompt."""
        note = COMPACT_DIFF_INSTRUCTION + f"(Applies to files >= {min_file_lines} lines.)"
        if isinstance(system_prompt, str):
            if "Loopgate Cost Shield #81" in system_prompt:
                return system_prompt
            sep = "\n\n" if system_prompt.strip() else ""
            return f"{system_prompt}{sep}{note}"
        blocks = copy.deepcopy(system_prompt)
        for blk in blocks:
            if isinstance(blk, dict) and "Loopgate Cost Shield #81" in str(blk.get("text", "")):
                return blocks
        blocks.append({"type": "text", "text": note})
        return blocks

    def parse_search_replace_blocks(self, text: str) -> list[SearchReplaceBlock]:
        """Parse all `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` blocks."""
        blocks: list[SearchReplaceBlock] = []
        for idx, m in enumerate(self.BLOCK_RE.finditer(text)):
            fpath = m.group("file").strip() if m.group("file") else None
            blocks.append(
                SearchReplaceBlock(
                    search=m.group("search"),
                    replace=m.group("replace"),
                    file_path=fpath,
                    index=idx,
                )
            )
        return blocks

    def apply_search_replace(
        self,
        original: str,
        blocks: Sequence[SearchReplaceBlock],
        *,
        strict: bool = True,
    ) -> ApplyResult:
        """Apply parsed SEARCH/REPLACE blocks sequentially to `original`."""
        current = original
        applied = 0
        failed: list[dict[str, Any]] = []
        changed_lines = 0

        for blk in blocks:
            if not blk.search:
                failed.append({"index": blk.index, "error": "empty_search_block"})
                continue
            occurrences = current.count(blk.search)
            if occurrences == 1:
                current = current.replace(blk.search, blk.replace, 1)
                applied += 1
                changed_lines += max(
                    len(blk.search.splitlines()),
                    len(blk.replace.splitlines()),
                )
                continue
            if occurrences > 1 and strict:
                failed.append(
                    {
                        "index": blk.index,
                        "error": f"ambiguous_match ({occurrences} occurrences)",
                    }
                )
                continue
            if occurrences > 1 and not strict:
                current = current.replace(blk.search, blk.replace, 1)
                applied += 1
                changed_lines += max(
                    len(blk.search.splitlines()),
                    len(blk.replace.splitlines()),
                )
                continue

            # Optional line-trimmed fallback when strict=False
            if not strict:
                orig_lines = current.splitlines(keepends=True)
                search_lines = [l.strip() for l in blk.search.splitlines()]
                matched_start = -1
                if search_lines:
                    for i in range(0, len(orig_lines) - len(search_lines) + 1):
                        window = [l.strip() for l in orig_lines[i : i + len(search_lines)]]
                        if window == search_lines:
                            matched_start = i
                            break
                if matched_start >= 0:
                    rep_text = blk.replace
                    if orig_lines[matched_start + len(search_lines) - 1].endswith("\n") and not rep_text.endswith("\n"):
                        rep_text += "\n"
                    orig_lines[matched_start : matched_start + len(search_lines)] = [rep_text]
                    current = "".join(orig_lines)
                    applied += 1
                    changed_lines += len(search_lines)
                    continue

            failed.append({"index": blk.index, "error": "search_block_not_found"})

        return ApplyResult(
            ok=(len(failed) == 0 and applied == len(blocks)),
            updated_content=current,
            applied_count=applied,
            failed_blocks=failed,
            changed_lines=changed_lines,
        )

    def generate_search_replace_blocks(
        self,
        original: str,
        modified: str,
        *,
        context_lines: int = 2,
        file_path: str | None = None,
    ) -> str:
        """
        Convert a full-file modification `(original -> modified)` into minimal
        uniquely-matching SEARCH/REPLACE blocks using `SequenceMatcher`.
        """
        if original == modified:
            return ""
        orig_lines = original.splitlines()
        mod_lines = modified.splitlines()
        sm = difflib.SequenceMatcher(a=orig_lines, b=mod_lines, autojunk=False)
        groups = list(sm.get_grouped_opcodes(n=max(1, context_lines)))
        chunks: list[str] = []

        for group in groups:
            i1 = group[0][1]
            i2 = group[-1][2]
            j1 = group[0][3]
            j2 = group[-1][4]

            # Expand context slightly if search slice is empty or non-unique in original.
            search_str = "\n".join(orig_lines[i1:i2])
            while (not search_str or original.count(search_str) > 1) and (
                i1 > 0 or i2 < len(orig_lines)
            ):
                if i1 > 0:
                    i1 -= 1
                    j1 = max(0, j1 - 1)
                if i2 < len(orig_lines):
                    i2 += 1
                    j2 = min(len(mod_lines), j2 + 1)
                search_str = "\n".join(orig_lines[i1:i2])

            replace_str = "\n".join(mod_lines[j1:j2])
            header = f"FILE: {file_path}\n" if file_path else ""
            chunks.append(
                f"{header}{SEARCH_REPLACE_MARKER}\n{search_str}\n"
                f"{DIVIDER_MARKER}\n{replace_str}\n{REPLACE_END_MARKER}"
            )
        return "\n\n".join(chunks)

    def validate_output_policy(
        self,
        original: str,
        candidate_output: str,
        *,
        rewrite_ratio_threshold: float = 0.65,
    ) -> DiffValidationReport:
        """
        Validate whether `candidate_output` uses minimal SEARCH/REPLACE blocks
        instead of a full-file rewrite, and compute exact output-token savings.
        """
        blocks = self.parse_search_replace_blocks(candidate_output)
        if blocks:
            apply_res = self.apply_search_replace(original, blocks, strict=True)
            full_tok = estimate_tokens(apply_res.updated_content if apply_res.ok else original)
            diff_tok = estimate_tokens(candidate_output)
            saved = max(0, full_tok - diff_tok)
            pct = round((saved / full_tok) * 100.0, 2) if full_tok > 0 else 0.0
            if not apply_res.ok:
                return DiffValidationReport(
                    mode="invalid_diff",
                    compliant=False,
                    block_count=len(blocks),
                    apply_ok=False,
                    full_rewrite_tokens=full_tok,
                    diff_tokens=diff_tok,
                    tokens_saved=0,
                    savings_pct=0.0,
                    reason=f"failed_blocks={apply_res.failed_blocks}",
                )
            return DiffValidationReport(
                mode="search_replace",
                compliant=True,
                block_count=len(blocks),
                apply_ok=True,
                full_rewrite_tokens=full_tok,
                diff_tokens=diff_tok,
                tokens_saved=saved,
                savings_pct=pct,
                reason="valid minimal SEARCH/REPLACE diff",
            )

        # Not SEARCH/REPLACE — inspect as potential full-file rewrite
        cleaned = candidate_output.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                cleaned = "\n".join(lines[1:-1])

        orig_tok = estimate_tokens(original)
        cand_tok = estimate_tokens(cleaned)
        sim = difflib.SequenceMatcher(a=original.splitlines(), b=cleaned.splitlines()).ratio()
        converted = self.generate_search_replace_blocks(original, cleaned)
        diff_tok = estimate_tokens(converted)
        saved = max(0, cand_tok - diff_tok)
        pct = round((saved / cand_tok) * 100.0, 2) if cand_tok > 0 else 0.0

        is_full_rewrite = (
            orig_tok > 0
            and (cand_tok / max(1, orig_tok)) >= rewrite_ratio_threshold
            and sim >= 0.50
        )
        return DiffValidationReport(
            mode="full_rewrite" if is_full_rewrite else "invalid_diff",
            compliant=False,
            block_count=0,
            apply_ok=False,
            full_rewrite_tokens=cand_tok,
            diff_tokens=diff_tok,
            tokens_saved=saved,
            savings_pct=pct,
            reason=(
                f"full-file rewrite detected (similarity={sim:.2f}, ratio={cand_tok/max(1,orig_tok):.2f}); "
                f"use SEARCH/REPLACE to save {saved} output tokens ({pct:.1f}%)"
                if is_full_rewrite
                else "missing SEARCH/REPLACE markers"
            ),
            converted_diff=converted,
        )

    def benchmark_files(
        self,
        file_paths: Sequence[str | Path],
        *,
        edit_line_count: int = 3,
    ) -> dict[str, Any]:
        """Benchmark real files (Python/Rust/TS) with realistic localized edits."""
        per_file: list[dict[str, Any]] = []
        tot_full = 0
        tot_diff = 0
        for raw_path in file_paths:
            path = Path(raw_path)
            if not path.is_file():
                continue
            original = path.read_text(encoding="utf-8", errors="replace")
            lines = original.splitlines()
            if len(lines) < 25:
                continue
            mid = len(lines) // 2
            modified_lines = list(lines)
            comment_prefix = "#" if path.suffix == ".py" else "//"
            end_idx = min(len(lines), mid + max(1, edit_line_count))
            for k in range(mid, end_idx):
                modified_lines[k] = f"{modified_lines[k]}  {comment_prefix} tuned"
            modified = "\n".join(modified_lines) + ("\n" if original.endswith("\n") else "")

            diff_text = self.generate_search_replace_blocks(original, modified, context_lines=2)
            blocks = self.parse_search_replace_blocks(diff_text)
            res = self.apply_search_replace(original, blocks, strict=True)
            full_tok = estimate_tokens(modified)
            diff_tok = estimate_tokens(diff_text)
            saved = max(0, full_tok - diff_tok)
            pct = round((saved / full_tok) * 100.0, 2) if full_tok else 0.0
            tot_full += full_tok
            tot_diff += diff_tok
            per_file.append(
                {
                    "file": str(path),
                    "lines": len(lines),
                    "apply_exact_match": res.ok and (res.updated_content == modified),
                    "full_rewrite_tokens": full_tok,
                    "diff_tokens": diff_tok,
                    "tokens_saved": saved,
                    "savings_pct": pct,
                }
            )
        tot_saved = max(0, tot_full - tot_diff)
        tot_pct = round((tot_saved / tot_full) * 100.0, 2) if tot_full else 0.0
        return {
            "files_benchmarked": len(per_file),
            "total_full_rewrite_tokens": tot_full,
            "total_diff_tokens": tot_diff,
            "total_tokens_saved": tot_saved,
            "aggregate_savings_pct": tot_pct,
            "results": per_file,
        }


# =============================================================================
# #82 AstSurgicalSlicer
# =============================================================================

@dataclass
class SymbolSpan:
    name: str
    kind: str  # function | async_function | class | method | struct | enum | trait | impl | interface | type | mod
    start_line: int  # 1-based inclusive
    end_line: int  # 1-based inclusive
    signature: str


@dataclass
class SliceResult:
    language: str
    file_path: str | None
    outline: list[SymbolSpan]
    matched_symbols: list[str]
    kept_ranges: list[tuple[int, int]]
    sliced_content: str
    original_lines: int
    kept_lines: int
    original_tokens: int
    sliced_tokens: int
    tokens_saved: int
    reduction_pct: float


class AstSurgicalSlicer:
    """
    #82: AST-surgical code slicer for Python (stdlib `ast`) and Rust/TypeScript
    (structured symbol + brace parser). Extracts only touched symbols +
    N lines of surrounding context + compact file outline.
    """

    RUST_ITEM_RE = re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?"
        r"(?:default\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?"
        r"(?P<kind>fn|struct|enum|trait|impl|mod|type|macro_rules!)\s+"
        r"(?P<rest>.*)$"
    )
    TS_ITEM_RE = re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?"
        r"(?:(?P<kind>function|class|interface|type|enum)\s+(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)"
        r"|(?:const|let|var)\s+(?P<cname>[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>)"
    )

    @staticmethod
    def detect_language(file_path: str | Path | None = None, source: str = "") -> str:
        if file_path is not None:
            suf = Path(file_path).suffix.lower()
            if suf == ".py":
                return "python"
            if suf == ".rs":
                return "rust"
            if suf in (".ts", ".tsx", ".js", ".jsx", ".mjs"):
                return "typescript"
        if "fn " in source and ("pub " in source or "impl " in source or "struct " in source):
            return "rust"
        if "def " in source or "import " in source:
            return "python"
        if "interface " in source or "export " in source or "=>" in source:
            return "typescript"
        return "python"

    def extract_outline(self, source: str, language: str = "python") -> list[SymbolSpan]:
        lang = language.lower()
        if lang == "python":
            return self._extract_python_outline(source)
        if lang == "rust":
            return self._extract_brace_outline(source, lang="rust")
        if lang in ("typescript", "ts", "javascript", "js"):
            return self._extract_brace_outline(source, lang="typescript")
        return self._extract_brace_outline(source, lang="rust")

    def _extract_python_outline(self, source: str) -> list[SymbolSpan]:
        lines = source.splitlines()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []

        spans: list[SymbolSpan] = []

        def visit_body(nodes: list[ast.stmt], prefix: str = "") -> None:
            for node in nodes:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    start = node.lineno
                    if getattr(node, "decorator_list", None):
                        start = min(start, min(d.lineno for d in node.decorator_list))
                    end = getattr(node, "end_lineno", node.lineno) or node.lineno
                    qname = f"{prefix}{node.name}" if prefix else node.name
                    if isinstance(node, ast.ClassDef):
                        kind = "class"
                    elif prefix:
                        kind = "method"
                    elif isinstance(node, ast.AsyncFunctionDef):
                        kind = "async_function"
                    else:
                        kind = "function"
                    sig = lines[node.lineno - 1].strip() if 1 <= node.lineno <= len(lines) else qname
                    spans.append(
                        SymbolSpan(
                            name=qname,
                            kind=kind,
                            start_line=start,
                            end_line=end,
                            signature=sig[:120],
                        )
                    )
                    if isinstance(node, ast.ClassDef):
                        visit_body(node.body, prefix=f"{qname}.")

        visit_body(tree.body)
        return spans

    @staticmethod
    def _strip_code_noise(line: str, in_block_comment: bool) -> tuple[str, bool]:
        """Strip comments and string literals so brace counting is accurate."""
        out: list[str] = []
        i = 0
        n = len(line)
        in_str: str | None = None
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                else:
                    i += 1
                continue
            if in_str:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch in ('"', "`"):
                in_str = ch
                i += 1
                continue
            # Single quotes in Rust can be lifetimes ('a) — only treat char literals 'x' / '\n'
            if ch == "'":
                if i + 2 < n and line[i + 2] == "'":
                    i += 3
                    continue
                if i + 3 < n and line[i + 1] == "\\" and line[i + 3] == "'":
                    i += 4
                    continue
            out.append(ch)
            i += 1
        return "".join(out), in_block_comment

    def _extract_brace_outline(self, source: str, *, lang: str) -> list[SymbolSpan]:
        lines = source.splitlines()
        spans: list[SymbolSpan] = []
        # Pre-clean each line for accurate brace depth tracking
        cleaned: list[str] = []
        in_bc = False
        for ln in lines:
            c, in_bc = self._strip_code_noise(ln, in_bc)
            cleaned.append(c)

        depth = 0
        n = len(lines)
        i = 0
        while i < n:
            c_line = cleaned[i]
            raw_line = lines[i]
            kind: str | None = None
            name: str | None = None

            if lang == "rust" and depth <= 1:
                m = self.RUST_ITEM_RE.match(raw_line)
                if m:
                    kind = m.group("kind").rstrip("!")
                    rest = m.group("rest").strip()
                    if kind == "impl":
                        # e.g. `impl<T> Trait for Struct` or `impl Struct`
                        head = rest.split("{", 1)[0].strip()
                        name = f"impl {head}"[:80]
                    else:
                        tok = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", rest)
                        name = tok.group(1) if tok else rest[:40]
            elif lang == "typescript" and depth <= 1:
                m = self.TS_ITEM_RE.match(raw_line)
                if m:
                    if m.group("kind"):
                        kind = m.group("kind")
                        name = m.group("name")
                    elif m.group("cname"):
                        kind = "function"
                        name = m.group("cname")

            if kind and name:
                # Include immediately preceding attributes/doc comments (#[...], ///, /**)
                start_idx = i
                while start_idx > 0:
                    prev = lines[start_idx - 1].strip()
                    if (
                        prev.startswith("#[")
                        or prev.startswith("///")
                        or prev.startswith("//!")
                        or prev.startswith("@")
                    ):
                        start_idx -= 1
                    else:
                        break

                # Find matching closing brace or terminating semicolon
                local_depth = 0
                saw_brace = False
                end_idx = i
                for j in range(i, n):
                    cj = cleaned[j]
                    opens = cj.count("{")
                    closes = cj.count("}")
                    if opens > 0:
                        saw_brace = True
                    local_depth += opens - closes
                    end_idx = j
                    if saw_brace and local_depth <= 0:
                        break
                    if not saw_brace and ";" in cj:
                        break

                spans.append(
                    SymbolSpan(
                        name=name,
                        kind=kind,
                        start_line=start_idx + 1,
                        end_line=end_idx + 1,
                        signature=raw_line.strip()[:120],
                    )
                )

            depth += c_line.count("{") - c_line.count("}")
            if depth < 0:
                depth = 0
            i += 1

        return spans

    @staticmethod
    def _extract_import_ranges(lines: list[str], language: str) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        limit = min(len(lines), 80)
        for idx in range(limit):
            s = lines[idx].strip()
            if language == "python" and (s.startswith("import ") or s.startswith("from ")):
                ranges.append((idx + 1, idx + 1))
            elif language == "rust" and (s.startswith("use ") or s.startswith("extern crate ")):
                ranges.append((idx + 1, idx + 1))
            elif language in ("typescript", "javascript") and s.startswith("import "):
                ranges.append((idx + 1, idx + 1))
        return ranges

    @staticmethod
    def _merge_ranges(ranges: Sequence[tuple[int, int]], total_lines: int) -> list[tuple[int, int]]:
        if not ranges:
            return []
        clamped = sorted(
            (max(1, a), min(total_lines, b)) for a, b in ranges if a <= b and total_lines > 0
        )
        merged: list[tuple[int, int]] = [clamped[0]]
        for a, b in clamped[1:]:
            pa, pb = merged[-1]
            if a <= pb + 1:
                merged[-1] = (pa, max(pb, b))
            else:
                merged.append((a, b))
        return merged

    def slice_file(
        self,
        source: str,
        *,
        language: str | None = None,
        file_path: str | Path | None = None,
        target_symbols: Sequence[str] | None = None,
        touched_lines: Sequence[int] | None = None,
        context_lines: int = 20,
        include_imports: bool = True,
        include_outline: bool = True,
    ) -> SliceResult:
        """
        Surgically slice `source` to only touched symbols (+ `context_lines`)
        plus a compact file outline and top-level imports.
        """
        lang = (language or self.detect_language(file_path, source)).lower()
        lines = source.splitlines()
        total_lines = len(lines)
        outline = self.extract_outline(source, lang)

        raw_ranges: list[tuple[int, int]] = []
        matched_symbols: list[str] = []

        wanted = {s.strip() for s in (target_symbols or []) if s.strip()}
        if wanted:
            for sp in outline:
                short = sp.name.split(".")[-1]
                if sp.name in wanted or short in wanted or any(w in sp.name for w in wanted):
                    matched_symbols.append(sp.name)
                    raw_ranges.append((sp.start_line - context_lines, sp.end_line + context_lines))

        if touched_lines:
            for ln in touched_lines:
                # Expand to enclosing narrowest symbol if present
                enclosing = [sp for sp in outline if sp.start_line <= ln <= sp.end_line]
                if enclosing:
                    narrowest = min(enclosing, key=lambda s: s.end_line - s.start_line)
                    if narrowest.name not in matched_symbols:
                        matched_symbols.append(narrowest.name)
                    raw_ranges.append(
                        (narrowest.start_line - context_lines, narrowest.end_line + context_lines)
                    )
                else:
                    raw_ranges.append((ln - context_lines, ln + context_lines))

        if not raw_ranges and total_lines > 0:
            # Fallback: keep first symbol or top window so output is never empty
            if outline:
                first = outline[0]
                matched_symbols.append(first.name)
                raw_ranges.append((first.start_line - context_lines, first.end_line + context_lines))
            else:
                raw_ranges.append((1, min(total_lines, max(1, context_lines * 2))))

        if include_imports:
            raw_ranges.extend(self._extract_import_ranges(lines, lang))

        kept_ranges = self._merge_ranges(raw_ranges, total_lines)
        comment = "#" if lang == "python" else "//"
        parts: list[str] = []
        if include_outline and outline:
            outline_lines = [
                f"{comment} [File Outline: {file_path or '<memory>'} ({total_lines} lines, {len(outline)} symbols)]"
            ]
            for sp in outline:
                outline_lines.append(
                    f"{comment}   L{sp.start_line}-L{sp.end_line} {sp.kind} {sp.name}"
                )
            parts.append("\n".join(outline_lines))

        prev_end = 0
        kept_line_count = 0
        code_chunks: list[str] = []
        for start, end in kept_ranges:
            if start > prev_end + 1:
                omitted_start = prev_end + 1
                omitted_end = start - 1
                code_chunks.append(
                    f"{comment} ... omitted lines {omitted_start}-{omitted_end} ({omitted_end - omitted_start + 1} lines) ..."
                )
            for ln_no in range(start, end + 1):
                code_chunks.append(f"{ln_no:4d} | {lines[ln_no - 1]}")
            kept_line_count += end - start + 1
            prev_end = end
        if prev_end < total_lines:
            code_chunks.append(
                f"{comment} ... omitted lines {prev_end + 1}-{total_lines} ({total_lines - prev_end} lines) ..."
            )
        parts.append("\n".join(code_chunks))
        sliced_content = "\n\n".join(parts)

        orig_tok = estimate_tokens(source)
        sliced_tok = estimate_tokens(sliced_content)
        saved = max(0, orig_tok - sliced_tok)
        pct = round((saved / orig_tok) * 100.0, 2) if orig_tok > 0 else 0.0

        return SliceResult(
            language=lang,
            file_path=str(file_path) if file_path else None,
            outline=outline,
            matched_symbols=matched_symbols,
            kept_ranges=kept_ranges,
            sliced_content=sliced_content,
            original_lines=total_lines,
            kept_lines=kept_line_count,
            original_tokens=orig_tok,
            sliced_tokens=sliced_tok,
            tokens_saved=saved,
            reduction_pct=pct,
        )

    def benchmark_files(
        self,
        file_paths: Sequence[str | Path],
        *,
        context_lines: int = 20,
    ) -> dict[str, Any]:
        """Benchmark surgical slicing on real Python/Rust/TS files."""
        results: list[dict[str, Any]] = []
        tot_orig = 0
        tot_sliced = 0
        for raw_path in file_paths:
            path = Path(raw_path)
            if not path.is_file():
                continue
            src = path.read_text(encoding="utf-8", errors="replace")
            lang = self.detect_language(path, src)
            outline = self.extract_outline(src, lang)
            if not outline:
                continue
            # Pick a representative mid-file symbol
            target = outline[len(outline) // 2]
            res = self.slice_file(
                src,
                language=lang,
                file_path=path,
                target_symbols=[target.name],
                context_lines=context_lines,
            )
            tot_orig += res.original_tokens
            tot_sliced += res.sliced_tokens
            results.append(
                {
                    "file": str(path),
                    "language": lang,
                    "target_symbol": target.name,
                    "symbols_in_file": len(outline),
                    "original_lines": res.original_lines,
                    "kept_lines": res.kept_lines,
                    "original_tokens": res.original_tokens,
                    "sliced_tokens": res.sliced_tokens,
                    "tokens_saved": res.tokens_saved,
                    "reduction_pct": res.reduction_pct,
                }
            )
        tot_saved = max(0, tot_orig - tot_sliced)
        agg_pct = round((tot_saved / tot_orig) * 100.0, 2) if tot_orig else 0.0
        return {
            "files_benchmarked": len(results),
            "total_original_tokens": tot_orig,
            "total_sliced_tokens": tot_sliced,
            "total_tokens_saved": tot_saved,
            "aggregate_reduction_pct": agg_pct,
            "results": results,
        }


# =============================================================================
# #83 AnthropicBatchExporter
# =============================================================================

@dataclass
class BatchExportSummary:
    output_path: str | None
    model: str
    pricing_tier: str
    records_exported: int
    records_skipped: int
    secrets_redacted: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    standard_cost_usd: float
    batch_cost_usd: float
    savings_usd: float
    discount_pct: float


class AnthropicBatchExporter:
    """
    #83: Converts offline harvest/eval/judge JSONL queues (such as
    `trainloop_verified_trajectories.jsonl`) into Anthropic Message Batches API
    JSONL (`custom_id`, `params`) and calculates exact 50% batch savings.
    """

    CUSTOM_ID_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]+")
    BATCH_DISCOUNT_MULTIPLIER = 0.50

    def _sanitize_custom_id(self, raw_id: str, idx: int, seen: set[str]) -> str:
        cleaned = self.CUSTOM_ID_SAFE_RE.sub("_", raw_id).strip("_")
        if not cleaned:
            cleaned = f"req_{idx:05d}"
        # Keep within Anthropic's 64-char limit
        candidate = cleaned[:56]
        if candidate in seen:
            suffix = hashlib.sha256(f"{raw_id}:{idx}".encode()).hexdigest()[:7]
            candidate = f"{candidate[:56]}_{suffix}"
        seen.add(candidate)
        return candidate

    def build_batch_item(
        self,
        record: dict[str, Any],
        idx: int,
        seen_ids: set[str],
        *,
        model: str = "claude-sonnet-4-5",
        mode: str = "judge",
        max_tokens: int = 1024,
        system_prompt: str | None = None,
    ) -> tuple[dict[str, Any], int, int, int]:
        """Convert a single trajectory/eval record to an Anthropic Batch API item."""
        raw_id = str(
            record.get("custom_id")
            or record.get("id")
            or record.get("task_id")
            or record.get("turn_id")
            or f"{record.get('bucket', mode)}_{idx:05d}"
        )
        custom_id = self._sanitize_custom_id(raw_id, idx, seen_ids)

        redactions = 0
        if "messages" in record and isinstance(record["messages"], list):
            messages = []
            for m in record["messages"]:
                role = m.get("role", "user")
                content = m.get("content", "")
                if isinstance(content, str):
                    content, n = scrub_secrets(content)
                    redactions += n
                messages.append({"role": role, "content": content})
            sys_text = system_prompt or record.get("system") or ""
        else:
            prompt = str(record.get("prompt") or record.get("instruction") or "")
            chosen = str(record.get("chosen") or record.get("response") or "")
            rejected = str(record.get("rejected") or record.get("failed_code") or "")
            bucket = str(record.get("bucket") or "general")
            prompt, n1 = scrub_secrets(prompt)
            chosen, n2 = scrub_secrets(chosen)
            rejected, n3 = scrub_secrets(rejected)
            redactions += n1 + n2 + n3

            if mode == "judge":
                sys_text = (
                    system_prompt
                    or "You are a strict offline code trajectory judge. Return compact JSON "
                    '{"verdict": "chosen"|"rejected"|"tie", "score": 0..10, "reason": "..."}.'
                )
                user_body = (
                    f"Bucket: {bucket}\n"
                    f"Prompt:\n{prompt or '[implicit task]'}\n\n"
                    f"Candidate A (chosen):\n{chosen}\n\n"
                    f"Candidate B (rejected):\n{rejected}\n"
                )
            else:
                sys_text = (
                    system_prompt
                    or "You are an offline evaluation & distillation verifier. Output structured JSON."
                )
                user_body = (
                    f"Bucket: {bucket}\nTask:\n{prompt}\n\nReference Solution:\n{chosen}\n"
                )
            messages = [{"role": "user", "content": user_body}]

        sys_text, n_sys = scrub_secrets(sys_text)
        redactions += n_sys

        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if sys_text:
            params["system"] = sys_text

        item = {"custom_id": custom_id, "params": params}
        in_tok = estimate_tokens(sys_text) + sum(estimate_tokens(m) for m in messages)
        est_out_tok = min(max_tokens, max(128, int(max_tokens * 0.35)))
        return item, in_tok, est_out_tok, redactions

    def export_jsonl(
        self,
        source: str | Path | Iterable[dict[str, Any]],
        output_path: str | Path | None = None,
        *,
        model: str = "claude-sonnet-4-5",
        mode: str = "judge",
        max_tokens: int = 1024,
        expected_output_tokens_per_item: int | None = None,
        limit: int | None = None,
    ) -> tuple[list[dict[str, Any]], BatchExportSummary]:
        """Export records to Anthropic Message Batches JSONL and compute 50% savings."""
        records: list[dict[str, Any]] = []
        skipped = 0

        if isinstance(source, (str, Path)):
            p = Path(source)
            if p.is_file():
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    for raw in fh:
                        raw = raw.strip()
                        if not raw:
                            continue
                        try:
                            obj = json.loads(raw)
                        except json.JSONDecodeError:
                            skipped += 1
                            continue
                        if isinstance(obj, dict):
                            records.append(obj)
                        else:
                            skipped += 1
                        if limit is not None and len(records) >= limit:
                            break
        else:
            for obj in source:
                if isinstance(obj, dict):
                    records.append(obj)
                else:
                    skipped += 1
                if limit is not None and len(records) >= limit:
                    break

        seen_ids: set[str] = set()
        items: list[dict[str, Any]] = []
        tot_in = 0
        tot_out = 0
        tot_redactions = 0

        for idx, rec in enumerate(records):
            item, in_tok, est_out, red = self.build_batch_item(
                rec, idx, seen_ids, model=model, mode=mode, max_tokens=max_tokens
            )
            if expected_output_tokens_per_item is not None:
                est_out = expected_output_tokens_per_item
            items.append(item)
            tot_in += in_tok
            tot_out += est_out
            tot_redactions += red

        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as fh:
                for it in items:
                    fh.write(json.dumps(it, ensure_ascii=False) + "\n")

        tier = infer_model_tier(model, route="anthropic-direct")
        usage = {"input_tokens": tot_in, "output_tokens": tot_out}
        std_cost = compute_usage_cost_usd(usage, tier, batch_discount=1.0)
        batch_cost = compute_usage_cost_usd(usage, tier, batch_discount=self.BATCH_DISCOUNT_MULTIPLIER)
        savings = round(std_cost - batch_cost, 8)
        discount_pct = round((savings / std_cost) * 100.0, 2) if std_cost > 0 else 50.0

        summary = BatchExportSummary(
            output_path=str(output_path) if output_path else None,
            model=model,
            pricing_tier=tier,
            records_exported=len(items),
            records_skipped=skipped,
            secrets_redacted=tot_redactions,
            estimated_input_tokens=tot_in,
            estimated_output_tokens=tot_out,
            standard_cost_usd=std_cost,
            batch_cost_usd=batch_cost,
            savings_usd=savings,
            discount_pct=discount_pct,
        )
        return items, summary


# =============================================================================
# #84 DynamicToolSubsetPruner (ToolRAG)
# =============================================================================

@dataclass
class ToolPruneResult:
    selected_tools: list[dict[str, Any]]
    selected_names: list[str]
    dropped_names: list[str]
    core_names: list[str]
    dynamic_names: list[str]
    original_tool_count: int
    pruned_tool_count: int
    original_tokens: int
    pruned_tokens: int
    tokens_saved: int
    savings_pct: float
    prefix_hash: str
    canonical_order_preserved: bool


class DynamicToolSubsetPruner:
    """
    #84 (ToolRAG): Prunes 30-50 tool JSON schemas down to core tools + top-K
    prompt-relevant tools while maintaining canonical prefix ordering so
    Anthropic prompt-cache hit rates remain intact.
    """

    DEFAULT_CORE_TOOLS: tuple[str, ...] = (
        "Read",
        "Edit",
        "Write",
        "Bash",
        "Grep",
        "Glob",
        "MultiEdit",
        "Task",
        "Agent",
        "read",
        "edit",
        "write",
        "bash",
        "grep",
        "glob",
        "find",
        "ls",
        "read_file",
        "edit_file",
        "write_file",
        "run_command",
    )

    SYNONYMS: dict[str, set[str]] = {
        "git": {"commit", "diff", "branch", "merge", "pr", "pull", "push", "status", "rebase"},
        "sql": {"database", "postgres", "sqlite", "query", "table", "schema", "migration"},
        "docker": {"container", "image", "compose", "kubernetes", "k8s", "pod", "deploy"},
        "web": {"http", "fetch", "url", "search", "browser", "curl", "scrape", "docs"},
        "test": {"pytest", "unittest", "cargo", "jest", "vitest", "lint", "check", "verify"},
        "gpu": {"cuda", "vram", "nvidia", "lora", "weightlab", "train", "cere", "vllm", "fleet"},
    }

    WORD_RE = re.compile(r"[a-z0-9_]+")

    def __init__(self, core_tools: Sequence[str] | None = None) -> None:
        self.core_tools: tuple[str, ...] = tuple(core_tools or self.DEFAULT_CORE_TOOLS)

    def _tokenize(self, text: str) -> set[str]:
        raw = set(self.WORD_RE.findall(text.lower()))
        expanded = set(raw)
        for token in raw:
            for part in token.split("_"):
                if len(part) >= 2:
                    expanded.add(part)
            for root, syns in self.SYNONYMS.items():
                if token == root or token in syns:
                    expanded.add(root)
                    expanded.update(syns)
        return expanded

    @staticmethod
    def _tool_name(tool: dict[str, Any]) -> str:
        if "name" in tool:
            return str(tool["name"])
        fn = tool.get("function")
        if isinstance(fn, dict) and "name" in fn:
            return str(fn["name"])
        return ""

    def _tool_text(self, tool: dict[str, Any]) -> str:
        parts = [self._tool_name(tool), str(tool.get("description", ""))]
        schema = tool.get("input_schema") or (tool.get("function") or {}).get("parameters") or {}
        if isinstance(schema, dict):
            props = schema.get("properties")
            if isinstance(props, dict):
                parts.extend(props.keys())
                for v in props.values():
                    if isinstance(v, dict) and "description" in v:
                        parts.append(str(v["description"]))
        return " ".join(parts)

    def prune(
        self,
        tools: Sequence[dict[str, Any]],
        prompt: str,
        *,
        top_k: int = 6,
        core_tools: Sequence[str] | None = None,
        sticky_tools: Sequence[str] | None = None,
        canonical_order: Sequence[str] | None = None,
    ) -> ToolPruneResult:
        """
        Select `core_tools + sticky_tools + top_k` relevant tools and emit them
        in canonical prefix order (core prefix first in fixed order, then
        dynamic tools in fixed canonical order).
        """
        core_set = set(core_tools if core_tools is not None else self.core_tools)
        core_set_lower = {c.lower() for c in core_set}
        sticky_set = set(sticky_tools or [])

        # Establish canonical ordering map
        if canonical_order is not None:
            order_rank = {name: i for i, name in enumerate(canonical_order)}
        else:
            sorted_names = sorted({self._tool_name(t) for t in tools})
            order_rank = {name: i for i, name in enumerate(sorted_names)}

        by_name: dict[str, dict[str, Any]] = {}
        for t in tools:
            n = self._tool_name(t)
            if n and n not in by_name:
                by_name[n] = t

        prompt_tokens = self._tokenize(prompt)
        core_selected = sorted(
            [n for n in by_name if n in core_set or n.lower() in core_set_lower],
            key=lambda n: (order_rank.get(n, 10**9), n),
        )
        core_selected_set = set(core_selected)
        candidates = [n for n in by_name if n not in core_selected_set]

        scored: list[tuple[float, str]] = []
        for name in candidates:
            if name in sticky_set:
                scored.append((1e6, name))
                continue
            t_tokens = self._tokenize(self._tool_text(by_name[name]))
            name_tokens = self._tokenize(name)
            overlap = len(prompt_tokens & t_tokens)
            name_overlap = len(prompt_tokens & name_tokens)
            score = overlap + 2.5 * name_overlap
            if score > 0:
                scored.append((score, name))

        # Rank by relevance to pick top-K (+ sticky), then SORT canonically to protect prefix cache!
        scored.sort(key=lambda item: (-item[0], order_rank.get(item[1], 10**9), item[1]))
        chosen_dynamic_set = {name for name in sticky_set if name in by_name and name not in core_selected_set}
        for _, name in scored:
            if len(chosen_dynamic_set) >= max(len(chosen_dynamic_set), top_k + len(sticky_set & set(candidates))):
                break
            if len(chosen_dynamic_set - sticky_set) >= top_k:
                break
            chosen_dynamic_set.add(name)

        dynamic_selected = sorted(
            chosen_dynamic_set,
            key=lambda n: (order_rank.get(n, 10**9), n),
        )
        final_names = core_selected + dynamic_selected
        selected_tools = [by_name[n] for n in final_names]
        dropped_names = sorted(set(by_name.keys()) - set(final_names))

        orig_tok = estimate_tokens(list(tools))
        pruned_tok = estimate_tokens(selected_tools)
        saved = max(0, orig_tok - pruned_tok)
        pct = round((saved / orig_tok) * 100.0, 2) if orig_tok > 0 else 0.0

        # Canonical order check: core tools precede dynamic tools, and each group is monotonically ordered
        core_ranks = [order_rank.get(n, 10**9) for n in core_selected]
        dyn_ranks = [order_rank.get(n, 10**9) for n in dynamic_selected]
        canonical_ok = (core_ranks == sorted(core_ranks)) and (dyn_ranks == sorted(dyn_ranks))

        prefix_hash = hashlib.sha256(
            json.dumps(selected_tools, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]

        return ToolPruneResult(
            selected_tools=selected_tools,
            selected_names=final_names,
            dropped_names=dropped_names,
            core_names=core_selected,
            dynamic_names=dynamic_selected,
            original_tool_count=len(tools),
            pruned_tool_count=len(selected_tools),
            original_tokens=orig_tok,
            pruned_tokens=pruned_tok,
            tokens_saved=saved,
            savings_pct=pct,
            prefix_hash=prefix_hash,
            canonical_order_preserved=canonical_ok,
        )


# =============================================================================
# #85 CacheControlBreakpointOptimizer
# =============================================================================

@dataclass
class BreakpointPlacementReport:
    payload: dict[str, Any]
    breakpoints_placed: int
    max_breakpoints: int
    locations: list[str]
    total_prompt_tokens: int
    cacheable_tokens: int
    uncached_tail_tokens: int
    cache_coverage_pct: float
    projected_next_turn_savings_pct: float


class CacheControlBreakpointOptimizer:
    """
    #85: Optimizes Anthropic `cache_control: {"type": "ephemeral"}` breakpoint
    placement across `tools`, `system`, and stable conversation history
    boundaries while strictly respecting Anthropic's 4-breakpoint maximum.
    """

    MAX_BREAKPOINTS = 4

    def __init__(
        self,
        *,
        min_block_tokens: int = 256,
        ttl: str | None = None,
    ) -> None:
        self.min_block_tokens = min_block_tokens
        self.ttl = ttl  # None (default 5m) or "1h"

    def _cache_marker(self) -> dict[str, Any]:
        marker: dict[str, Any] = {"type": "ephemeral"}
        if self.ttl:
            marker["ttl"] = self.ttl
        return marker

    @staticmethod
    def _strip_existing_breakpoints(payload: dict[str, Any]) -> None:
        tools = payload.get("tools")
        if isinstance(tools, list):
            for t in tools:
                if isinstance(t, dict):
                    t.pop("cache_control", None)

        system = payload.get("system")
        if isinstance(system, list):
            for blk in system:
                if isinstance(blk, dict):
                    blk.pop("cache_control", None)

        messages = payload.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict):
                            blk.pop("cache_control", None)

    @staticmethod
    def count_breakpoints(payload: dict[str, Any]) -> int:
        count = 0
        for t in payload.get("tools") or []:
            if isinstance(t, dict) and "cache_control" in t:
                count += 1
        system = payload.get("system")
        if isinstance(system, list):
            for blk in system:
                if isinstance(blk, dict) and "cache_control" in blk:
                    count += 1
        for msg in payload.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and "cache_control" in blk:
                        count += 1
        return count

    @staticmethod
    def _attach_message_breakpoint(msg: dict[str, Any], marker: dict[str, Any]) -> bool:
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = [{"type": "text", "text": content, "cache_control": marker}]
            return True
        if isinstance(content, list) and content:
            last = content[-1]
            if isinstance(last, dict):
                last["cache_control"] = marker
                return True
        return False

    def optimize(self, request_payload: dict[str, Any]) -> BreakpointPlacementReport:
        """
        Return a deep-copied Anthropic request payload with <= 4 optimal
        `cache_control` breakpoints placed across `tools`, `system`, and stable
        `messages[]` history boundaries.
        """
        payload = copy.deepcopy(request_payload)
        self._strip_existing_breakpoints(payload)

        locations: list[str] = []
        remaining = self.MAX_BREAKPOINTS
        cacheable_tokens = 0

        # 1. Tools breakpoint (most stable prefix, sits first in Anthropic's cache hierarchy)
        tools = payload.get("tools")
        tools_tokens = estimate_tokens(tools) if isinstance(tools, list) and tools else 0
        if isinstance(tools, list) and tools and remaining > 0 and tools_tokens >= self.min_block_tokens:
            tools[-1]["cache_control"] = self._cache_marker()
            locations.append(f"tools[{len(tools) - 1}]")
            remaining -= 1
            cacheable_tokens += tools_tokens

        # 2. System prompt breakpoint
        system = payload.get("system")
        system_tokens = estimate_tokens(system) if system else 0
        if system and remaining > 0 and (system_tokens >= self.min_block_tokens or tools_tokens > 0):
            if isinstance(system, str):
                payload["system"] = [
                    {"type": "text", "text": system, "cache_control": self._cache_marker()}
                ]
                locations.append("system[0]")
                remaining -= 1
                cacheable_tokens += system_tokens
            elif isinstance(system, list) and system:
                last_sys = system[-1]
                if isinstance(last_sys, dict):
                    last_sys["cache_control"] = self._cache_marker()
                    locations.append(f"system[{len(system) - 1}]")
                    remaining -= 1
                    cacheable_tokens += system_tokens

        # 3. Conversation history breakpoints (up to remaining slots; never on the volatile final turn)
        messages = payload.get("messages")
        msg_tokens_list: list[int] = []
        if isinstance(messages, list):
            msg_tokens_list = [estimate_tokens(m) for m in messages]
            n_msgs = len(messages)
            # Candidate stable indices strictly before the volatile last message
            stable_indices: list[int] = []
            if n_msgs >= 2 and remaining > 0:
                penultimate = n_msgs - 2
                if remaining >= 2 and n_msgs >= 6:
                    # Place a long-lived anchor near ~40% of history + penultimate boundary
                    anchor = max(1, (n_msgs - 2) // 2)
                    if anchor != penultimate:
                        stable_indices.append(anchor)
                stable_indices.append(penultimate)

            last_cached_msg_idx = -1
            for idx in stable_indices:
                if remaining <= 0:
                    break
                if self._attach_message_breakpoint(messages[idx], self._cache_marker()):
                    locations.append(f"messages[{idx}]")
                    remaining -= 1
                    last_cached_msg_idx = max(last_cached_msg_idx, idx)

            if last_cached_msg_idx >= 0:
                cacheable_tokens += sum(msg_tokens_list[: last_cached_msg_idx + 1])

        total_tokens = tools_tokens + system_tokens + sum(msg_tokens_list)
        cacheable_tokens = min(total_tokens, cacheable_tokens)
        uncached_tail = max(0, total_tokens - cacheable_tokens)
        coverage_pct = round((cacheable_tokens / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0
        # Anthropic cache reads cost 0.1x base input -> 90% savings on cached prefix
        projected_savings_pct = round(coverage_pct * 0.90, 2)

        placed = self.count_breakpoints(payload)
        assert placed <= self.MAX_BREAKPOINTS, f"Breakpoint cap exceeded: {placed}"

        return BreakpointPlacementReport(
            payload=payload,
            breakpoints_placed=placed,
            max_breakpoints=self.MAX_BREAKPOINTS,
            locations=locations,
            total_prompt_tokens=total_tokens,
            cacheable_tokens=cacheable_tokens,
            uncached_tail_tokens=uncached_tail,
            cache_coverage_pct=coverage_pct,
            projected_next_turn_savings_pct=projected_savings_pct,
        )


# =============================================================================
# #86 OpusPlanLocalExecuteOrchestrator
# =============================================================================

@dataclass
class PlanStep:
    step_id: str
    description: str
    target_files: list[str] = field(default_factory=list)
    acceptance_check: str = ""
    preferred_local_worker: str = "gpu1_qwen38"  # or "gpu0_inkling_2_mini"
    status: str = "pending"  # pending | completed | failed | escalated_resolved
    local_attempts: int = 0
    escalated: bool = False


@dataclass
class OrchestratorTurnRecord:
    turn_index: int
    phase: str  # plan | local_execute | frontier_escalation
    model_tier: str
    worker: str
    step_id: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: float
    all_opus_equiv_usd: float
    outcome: str
    blocker_reason: str | None = None


@dataclass
class SessionSavingsSummary:
    session_id: str
    state: str
    total_turns: int
    frontier_turns: int
    local_turns: int
    escalations: int
    steps_completed: int
    steps_total: int
    actual_cost_usd: float
    all_opus_baseline_usd: float
    savings_usd: float
    savings_pct: float
    local_turn_ratio: float


class OpusPlanLocalExecuteOrchestrator:
    """
    #86: Multi-step "Opus Plans, Local Executes" state machine.
      - Turn 1: Frontier Opus generates a structured multi-step ExecutionPlan.
      - Turns 2..N: Local GPU 0 (Inkling-2-Mini) / GPU 1 (Qwen3.8) execute steps at $0.00.
      - Escalation: Only triggers frontier escalation on persistent blocker
        (`consecutive_failures >= max_local_retries` or architectural blocker),
        then immediately returns to local execution once unblocked.
    """

    VALID_STATES = (
        "INIT",
        "PLANNING",
        "EXECUTING_LOCAL",
        "ESCALATED_FRONTIER",
        "COMPLETED",
        "FAILED",
    )

    def __init__(
        self,
        session_id: str,
        *,
        max_local_retries: int = 2,
        escalation_tier: str = "sonnet",
    ) -> None:
        self.session_id = session_id
        self.max_local_retries = max(1, max_local_retries)
        self.escalation_tier = escalation_tier
        self.state = "INIT"
        self.plan: list[PlanStep] = []
        self.turns: list[OrchestratorTurnRecord] = []
        self._consecutive_failures: dict[str, int] = defaultdict(int)

    def start_frontier_plan(
        self,
        steps: Sequence[PlanStep | dict[str, Any]],
        *,
        input_tokens: int = 12_000,
        output_tokens: int = 1_400,
        cache_read_tokens: int = 0,
    ) -> list[PlanStep]:
        """Turn 1: Frontier Opus produces the structured execution plan."""
        self.state = "PLANNING"
        self.plan = [
            s if isinstance(s, PlanStep) else PlanStep(**s)
            for s in steps
        ]
        usage = {
            "input_tokens": input_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "output_tokens": output_tokens,
        }
        cost = compute_usage_cost_usd(usage, "opus")
        self.turns.append(
            OrchestratorTurnRecord(
                turn_index=len(self.turns) + 1,
                phase="plan",
                model_tier="opus",
                worker="anthropic_opus",
                step_id=None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cost_usd=cost,
                all_opus_equiv_usd=cost,
                outcome="plan_created",
            )
        )
        self.state = "EXECUTING_LOCAL" if self.plan else "COMPLETED"
        return self.plan

    def next_pending_step(self) -> PlanStep | None:
        for s in self.plan:
            if s.status in ("pending", "failed"):
                return s
        return None

    def record_local_attempt(
        self,
        step_id: str,
        *,
        success: bool,
        worker: str = "gpu1_qwen38",
        input_tokens: int = 8_000,
        output_tokens: int = 900,
        cache_read_tokens: int = 20_000,
        blocker_reason: str | None = None,
        architectural_blocker: bool = False,
    ) -> dict[str, Any]:
        """Execute Turn 2..N locally on GPU 0/1; escalate ONLY on persistent blocker."""
        step = next((s for s in self.plan if s.step_id == step_id), None)
        if step is None:
            raise ValueError(f"Unknown step_id: {step_id}")

        step.local_attempts += 1
        usage = {
            "input_tokens": input_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "output_tokens": output_tokens,
        }
        opus_equiv = compute_usage_cost_usd(usage, "opus")

        escalate = False
        if success:
            step.status = "completed"
            self._consecutive_failures[step_id] = 0
            outcome = "local_passed"
            if self.next_pending_step() is None:
                self.state = "COMPLETED"
            else:
                self.state = "EXECUTING_LOCAL"
        else:
            self._consecutive_failures[step_id] += 1
            step.status = "failed"
            if architectural_blocker or self._consecutive_failures[step_id] >= self.max_local_retries:
                escalate = True
                self.state = "ESCALATED_FRONTIER"
                outcome = "escalate_requested"
            else:
                self.state = "EXECUTING_LOCAL"
                outcome = "local_retry"

        self.turns.append(
            OrchestratorTurnRecord(
                turn_index=len(self.turns) + 1,
                phase="local_execute",
                model_tier="local",
                worker=worker,
                step_id=step_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cost_usd=0.0,
                all_opus_equiv_usd=opus_equiv,
                outcome=outcome,
                blocker_reason=blocker_reason,
            )
        )
        return {
            "step_id": step_id,
            "state": self.state,
            "escalate": escalate,
            "local_attempts": step.local_attempts,
            "consecutive_failures": self._consecutive_failures[step_id],
        }

    def resolve_frontier_escalation(
        self,
        step_id: str,
        *,
        resolved: bool = True,
        tier: str | None = None,
        input_tokens: int = 10_000,
        output_tokens: int = 1_200,
        cache_read_tokens: int = 25_000,
        note: str = "unblocked_by_frontier",
    ) -> dict[str, Any]:
        """Handle a persistent blocker via frontier escalation, then resume local execution."""
        step = next((s for s in self.plan if s.step_id == step_id), None)
        if step is None:
            raise ValueError(f"Unknown step_id: {step_id}")

        used_tier = tier or self.escalation_tier
        usage = {
            "input_tokens": input_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "output_tokens": output_tokens,
        }
        actual_cost = compute_usage_cost_usd(usage, used_tier)
        opus_equiv = compute_usage_cost_usd(usage, "opus")

        step.escalated = True
        if resolved:
            step.status = "escalated_resolved"
            self._consecutive_failures[step_id] = 0
            self.state = "COMPLETED" if self.next_pending_step() is None else "EXECUTING_LOCAL"
        else:
            step.status = "failed"
            self.state = "FAILED"

        self.turns.append(
            OrchestratorTurnRecord(
                turn_index=len(self.turns) + 1,
                phase="frontier_escalation",
                model_tier=used_tier,
                worker=f"anthropic_{used_tier}",
                step_id=step_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cost_usd=actual_cost,
                all_opus_equiv_usd=opus_equiv,
                outcome="escalated_resolved" if resolved else "escalation_failed",
                blocker_reason=note,
            )
        )
        return {"step_id": step_id, "state": self.state, "cost_usd": actual_cost}

    def summarize_savings(self) -> SessionSavingsSummary:
        actual = round(sum(t.cost_usd for t in self.turns), 6)
        baseline = round(sum(t.all_opus_equiv_usd for t in self.turns), 6)
        saved = round(max(0.0, baseline - actual), 6)
        pct = round((saved / baseline) * 100.0, 2) if baseline > 0 else 0.0
        local_turns = sum(1 for t in self.turns if t.model_tier == "local")
        frontier_turns = len(self.turns) - local_turns
        escalations = sum(1 for t in self.turns if t.phase == "frontier_escalation")
        completed = sum(1 for s in self.plan if s.status in ("completed", "escalated_resolved"))
        ratio = round(local_turns / len(self.turns), 4) if self.turns else 0.0
        return SessionSavingsSummary(
            session_id=self.session_id,
            state=self.state,
            total_turns=len(self.turns),
            frontier_turns=frontier_turns,
            local_turns=local_turns,
            escalations=escalations,
            steps_completed=completed,
            steps_total=len(self.plan),
            actual_cost_usd=actual,
            all_opus_baseline_usd=baseline,
            savings_usd=saved,
            savings_pct=pct,
            local_turn_ratio=ratio,
        )


# =============================================================================
# #87 LocalPreCompactor
# =============================================================================

@dataclass
class CompactionDecision:
    should_compact: bool
    estimated_tokens: int
    trigger_threshold: int
    cliff_threshold: int
    headroom_before_cliff: int
    reason: str


@dataclass
class CompactionResult:
    compacted: bool
    method: str  # "none" | "qwen38_local" | "deterministic_extractive"
    messages: list[dict[str, Any]]
    original_tokens: int
    compacted_tokens: int
    tokens_saved: int
    reduction_pct: float
    preserved_recent_count: int
    preserved_verified_outputs: int
    avoided_cliff: bool


class LocalPreCompactor:
    """
    #87: Proactively compacts session history on local GPU 1 Qwen3.8 or via
    deterministic extractive summarization *before* sessions cross the 180K
    token cliff, preserving recent turns + verified tool outputs.
    """

    VERIFIED_PATTERNS = (
        re.compile(r"\b(?:test result:\s*ok|passed|OK\s*\(|exit[=\s]+0|0 failed)\b", re.IGNORECASE),
        re.compile(r"\b(?:Ran \d+ tests? in|PASS\b|verified|sha256[:=])", re.IGNORECASE),
    )
    FILE_REF_RE = re.compile(r"(?:[A-Za-z0-9_./-]+\.(?:py|rs|ts|tsx|toml|json|sh|md))")

    def __init__(
        self,
        *,
        cliff_threshold_tokens: int = 180_000,
        trigger_threshold_tokens: int = 150_000,
        preserve_recent_turns: int = 4,
    ) -> None:
        self.cliff_threshold_tokens = cliff_threshold_tokens
        self.trigger_threshold_tokens = min(trigger_threshold_tokens, cliff_threshold_tokens - 1_000)
        self.preserve_recent_turns = max(1, preserve_recent_turns)

    def should_compact(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: Any = "",
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> CompactionDecision:
        total = estimate_tokens(system) + estimate_tokens(list(tools or [])) + estimate_tokens(list(messages))
        headroom = self.cliff_threshold_tokens - total
        trigger = total >= self.trigger_threshold_tokens
        reason = (
            f"tokens={total} >= trigger={self.trigger_threshold_tokens} (cliff={self.cliff_threshold_tokens})"
            if trigger
            else f"within budget ({total}/{self.trigger_threshold_tokens})"
        )
        return CompactionDecision(
            should_compact=trigger,
            estimated_tokens=total,
            trigger_threshold=self.trigger_threshold_tokens,
            cliff_threshold=self.cliff_threshold_tokens,
            headroom_before_cliff=headroom,
            reason=reason,
        )

    @staticmethod
    def _message_text(msg: dict[str, Any]) -> str:
        content = msg.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for blk in content:
                if isinstance(blk, dict):
                    btype = blk.get("type", "")
                    if btype == "text":
                        chunks.append(str(blk.get("text", "")))
                    elif btype == "tool_result":
                        c = blk.get("content", "")
                        chunks.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
                    elif btype == "tool_use":
                        chunks.append(f"[tool_use:{blk.get('name')}] {json.dumps(blk.get('input', {}))[:200]}")
                else:
                    chunks.append(str(blk))
            return "\n".join(chunks)
        return str(content)

    def _extract_verified_tool_outputs(self, older_messages: Sequence[dict[str, Any]]) -> list[str]:
        verified: list[str] = []
        for idx, msg in enumerate(older_messages):
            content = msg.get("content")
            candidates: list[str] = []
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result":
                        c = blk.get("content", "")
                        candidates.append(c if isinstance(c, str) else json.dumps(c))
            elif isinstance(content, str) and ("tool_result" in content or "test result:" in content or "Ran " in content):
                candidates.append(content)
            for txt in candidates:
                if any(p.search(txt) for p in self.VERIFIED_PATTERNS):
                    # Keep concise passing lines
                    key_lines = [
                        ln.strip()
                        for ln in txt.splitlines()
                        if ln.strip() and any(p.search(ln) for p in self.VERIFIED_PATTERNS)
                    ]
                    snippet = "; ".join(key_lines[:3]) if key_lines else txt.strip()[:180]
                    snippet, _ = scrub_secrets(snippet[:240])
                    verified.append(f"turn#{idx}: {snippet}")
        return verified[:12]

    def _deterministic_summarize(
        self,
        older_messages: Sequence[dict[str, Any]],
        verified_outputs: Sequence[str],
    ) -> str:
        files_seen: list[str] = []
        seen_set: set[str] = set()
        key_points: list[str] = []

        for idx, msg in enumerate(older_messages):
            role = msg.get("role", "unknown")
            txt = self._message_text(msg)
            for fmatch in self.FILE_REF_RE.findall(txt):
                if fmatch not in seen_set and len(files_seen) < 20:
                    seen_set.add(fmatch)
                    files_seen.append(fmatch)
            first_line = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
            if first_line:
                clean_line, _ = scrub_secrets(first_line[:140])
                key_points.append(f"- [{idx}:{role}] {clean_line}")

        sections = [
            f"<compacted_session_memory turns_compacted=\"{len(older_messages)}\">",
            f"Files touched: {', '.join(files_seen) if files_seen else 'none'}",
            "Key prior turn highlights:",
            "\n".join(key_points[:10]) if key_points else "- (no text turns)",
        ]
        if verified_outputs:
            sections.append("Preserved verified tool outputs:")
            sections.extend(f"- {vo}" for vo in verified_outputs)
        sections.append("</compacted_session_memory>")
        return "\n".join(sections)

    def _call_qwen_endpoint(self, endpoint_url: str, transcript: str, timeout_s: float = 4.0) -> str | None:
        payload = json.dumps(
            {
                "model": "Qwen3.8-Flash-Next",
                "max_tokens": 512,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": "Summarize prior coding turns concisely, preserving decisions, file paths, and verified test outcomes.",
                    },
                    {"role": "user", "content": transcript[:12_000]},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                return str((choices[0].get("message") or {}).get("content", "")).strip() or None
        except Exception:
            return None
        return None

    def compact(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: Any = "",
        tools: Sequence[dict[str, Any]] | None = None,
        preserve_recent_turns: int | None = None,
        force: bool = False,
        local_summarizer: Callable[[str], str] | None = None,
        qwen_endpoint: str | None = None,
    ) -> CompactionResult:
        """Compact older messages while preserving recent turns & verified tool outputs."""
        msg_list = copy.deepcopy(list(messages))
        keep_n = preserve_recent_turns if preserve_recent_turns is not None else self.preserve_recent_turns
        decision = self.should_compact(msg_list, system=system, tools=tools)
        orig_tok = decision.estimated_tokens

        if not force and not decision.should_compact:
            return CompactionResult(
                compacted=False,
                method="none",
                messages=msg_list,
                original_tokens=orig_tok,
                compacted_tokens=orig_tok,
                tokens_saved=0,
                reduction_pct=0.0,
                preserved_recent_count=len(msg_list),
                preserved_verified_outputs=0,
                avoided_cliff=orig_tok < self.cliff_threshold_tokens,
            )

        if len(msg_list) <= keep_n:
            return CompactionResult(
                compacted=False,
                method="none",
                messages=msg_list,
                original_tokens=orig_tok,
                compacted_tokens=orig_tok,
                tokens_saved=0,
                reduction_pct=0.0,
                preserved_recent_count=len(msg_list),
                preserved_verified_outputs=0,
                avoided_cliff=orig_tok < self.cliff_threshold_tokens,
            )

        older = msg_list[:-keep_n]
        recent = msg_list[-keep_n:]
        verified = self._extract_verified_tool_outputs(older)

        method = "deterministic_extractive"
        summary_text: str | None = None

        if local_summarizer is not None:
            raw_transcript = "\n".join(
                f"{m.get('role', 'user')}: {self._message_text(m)[:400]}" for m in older
            )
            try:
                out = local_summarizer(raw_transcript)
                if out and out.strip():
                    clean_out, _ = scrub_secrets(out.strip())
                    verified_block = (
                        "\nPreserved verified tool outputs:\n" + "\n".join(f"- {v}" for v in verified)
                        if verified
                        else ""
                    )
                    summary_text = (
                        f"<compacted_session_memory turns_compacted=\"{len(older)}\">\n"
                        f"{clean_out}{verified_block}\n</compacted_session_memory>"
                    )
                    method = "qwen38_local"
            except Exception:
                summary_text = None
        elif qwen_endpoint:
            raw_transcript = "\n".join(
                f"{m.get('role', 'user')}: {self._message_text(m)[:400]}" for m in older
            )
            out = self._call_qwen_endpoint(qwen_endpoint, raw_transcript)
            if out:
                clean_out, _ = scrub_secrets(out)
                verified_block = (
                    "\nPreserved verified tool outputs:\n" + "\n".join(f"- {v}" for v in verified)
                    if verified
                    else ""
                )
                summary_text = (
                    f"<compacted_session_memory turns_compacted=\"{len(older)}\">\n"
                    f"{clean_out}{verified_block}\n</compacted_session_memory>"
                )
                method = "qwen38_local"

        if summary_text is None:
            summary_text = self._deterministic_summarize(older, verified)

        compacted_messages: list[dict[str, Any]] = [
            {"role": "user", "content": summary_text},
            *recent,
        ]
        compacted_tok = (
            estimate_tokens(system)
            + estimate_tokens(list(tools or []))
            + estimate_tokens(compacted_messages)
        )
        saved = max(0, orig_tok - compacted_tok)
        pct = round((saved / orig_tok) * 100.0, 2) if orig_tok > 0 else 0.0

        return CompactionResult(
            compacted=True,
            method=method,
            messages=compacted_messages,
            original_tokens=orig_tok,
            compacted_tokens=compacted_tok,
            tokens_saved=saved,
            reduction_pct=pct,
            preserved_recent_count=len(recent),
            preserved_verified_outputs=len(verified),
            avoided_cliff=compacted_tok < self.cliff_threshold_tokens,
        )


# =============================================================================
# #89 RepoToolSpendTracker
# =============================================================================

@dataclass
class SoftCapPolicy:
    triggered: bool
    severity: str  # "normal" | "soft_cap_downshift" | "hard_cap_local_only"
    recommended_profile: str  # "fusen" | "fusen-fast" | "fusen-local-only"
    observed_daily_usd: float
    daily_soft_cap_usd: float
    daily_hard_cap_usd: float
    reason: str
    top_repo_driver: str | None = None
    top_tool_driver: str | None = None


@dataclass
class SpendReport:
    capture_dir: str
    files_scanned: list[str]
    turns_parsed: int
    malformed_lines: int
    total_usd: float
    local_turns: int
    frontier_turns: int
    by_repo: dict[str, dict[str, Any]]
    by_tool: dict[str, dict[str, Any]]
    by_day: dict[str, dict[str, Any]]
    top_sessions: list[dict[str, Any]]
    soft_cap_policy: SoftCapPolicy


class RepoToolSpendTracker:
    """
    #89: Scans `/root/.claude-code-router/training-data/turnrefs-*.jsonl`
    (gracefully handling missing/partial files) to break down USD spend by
    repo, client tool (`claude-code`, `micode`, `omp`), session, and day, and
    emits automatic soft-cap downshift policy (`fusen` -> `fusen-fast`).
    """

    REPO_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"/projects/(?:aicoding/)?([A-Za-z0-9_.-]+)"),
        re.compile(r"/selffix-[^/\s]+/([A-Za-z0-9_.-]+)"),
        re.compile(r"\bcrates/([A-Za-z0-9_.-]+)/"),
        re.compile(r"/home/[^/\s]+/(?:repos|src|work)/([A-Za-z0-9_.-]+)"),
    )
    KNOWN_REPOS: tuple[str, ...] = (
        "axon",
        "cere",
        "micode",
        "mc-composer",
        "loopgate",
        "fusen",
        "omp",
    )

    def __init__(
        self,
        capture_dir: str | Path = DEFAULT_CAPTURE_DIR,
        *,
        daily_soft_cap_usd: float = 50.0,
        daily_hard_cap_usd: float = 150.0,
    ) -> None:
        self.capture_dir = Path(capture_dir)
        self.daily_soft_cap_usd = daily_soft_cap_usd
        self.daily_hard_cap_usd = daily_hard_cap_usd

    @staticmethod
    def normalize_client_tool(rec: dict[str, Any]) -> str:
        inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
        harness = str(inp.get("harness") or rec.get("client_tool") or "").lower()
        ua = str(inp.get("user_agent") or "").lower()
        upstream_label = str(rec.get("upstream_label") or "").lower()

        if "micode" in harness or "micode" in ua:
            return "micode"
        if "omp" in harness or "omp" in ua or "oh-my-pi" in ua:
            return "omp"
        if "claude_code" in harness or "claude-code" in harness or "claude-cli" in ua:
            return "claude-code"
        if "fusen" in upstream_label or rec.get("route") == "model-substitute":
            return "local-router"
        if harness and harness != "unknown":
            return harness.replace("_", "-")
        if "anthropic/python" in ua:
            return "anthropic-sdk"
        return "other"

    def extract_repo(self, rec: dict[str, Any]) -> str | None:
        # 1. Explicit fields if present
        inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
        for container in (rec, inp, inp.get("environment") if isinstance(inp.get("environment"), dict) else {}):
            if not isinstance(container, dict):
                continue
            for key in ("repo", "repository", "project", "cwd", "workdir", "workspace"):
                val = container.get(key)
                if isinstance(val, str) and val.strip():
                    hit = self._repo_from_text(val)
                    if hit:
                        return hit
                    if "/" not in val and len(val) <= 40:
                        return val.strip().lower()

        # 2. Scan tool call inputs inside `output.content`
        out = rec.get("output") if isinstance(rec.get("output"), dict) else {}
        content = out.get("content")
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                if blk.get("type") == "tool_use" and isinstance(blk.get("input"), dict):
                    for v in blk["input"].values():
                        if isinstance(v, str):
                            hit = self._repo_from_text(v)
                            if hit:
                                return hit
                elif isinstance(blk.get("text"), str):
                    hit = self._repo_from_text(blk["text"][:400])
                    if hit:
                        return hit
        return None

    def _repo_from_text(self, text: str) -> str | None:
        for pat in self.REPO_PATH_PATTERNS:
            m = pat.search(text)
            if m:
                name = m.group(1).lower().rstrip(".,;:'\"")
                if name and name not in ("src", "bin", "lib", "tmp"):
                    return name
        low = text.lower()
        for known in self.KNOWN_REPOS:
            if f"/{known}" in low or f"{known}/" in low:
                return known
        return None

    def evaluate_soft_cap(
        self,
        daily_spend_usd: float,
        *,
        top_repo: str | None = None,
        top_tool: str | None = None,
    ) -> SoftCapPolicy:
        if daily_spend_usd >= self.daily_hard_cap_usd:
            return SoftCapPolicy(
                triggered=True,
                severity="hard_cap_local_only",
                recommended_profile="fusen-local-only",
                observed_daily_usd=round(daily_spend_usd, 4),
                daily_soft_cap_usd=self.daily_soft_cap_usd,
                daily_hard_cap_usd=self.daily_hard_cap_usd,
                reason=(
                    f"Daily spend ${daily_spend_usd:.2f} >= hard cap ${self.daily_hard_cap_usd:.2f}; "
                    "lock routing to local GPU fleet (fusen-local-only)."
                ),
                top_repo_driver=top_repo,
                top_tool_driver=top_tool,
            )
        if daily_spend_usd >= self.daily_soft_cap_usd:
            return SoftCapPolicy(
                triggered=True,
                severity="soft_cap_downshift",
                recommended_profile="fusen-fast",
                observed_daily_usd=round(daily_spend_usd, 4),
                daily_soft_cap_usd=self.daily_soft_cap_usd,
                daily_hard_cap_usd=self.daily_hard_cap_usd,
                reason=(
                    f"Daily spend ${daily_spend_usd:.2f} >= soft cap ${self.daily_soft_cap_usd:.2f}; "
                    "auto-downshift routing policy fusen -> fusen-fast."
                ),
                top_repo_driver=top_repo,
                top_tool_driver=top_tool,
            )
        return SoftCapPolicy(
            triggered=False,
            severity="normal",
            recommended_profile="fusen",
            observed_daily_usd=round(daily_spend_usd, 4),
            daily_soft_cap_usd=self.daily_soft_cap_usd,
            daily_hard_cap_usd=self.daily_hard_cap_usd,
            reason=(
                f"Daily spend ${daily_spend_usd:.2f} < soft cap ${self.daily_soft_cap_usd:.2f}; "
                "maintain standard fusen profile."
            ),
            top_repo_driver=top_repo,
            top_tool_driver=top_tool,
        )

    def scan(
        self,
        *,
        max_files: int = 3,
        max_lines_per_file: int | None = 5_000,
        top_sessions_limit: int = 10,
        file_paths: Sequence[str | Path] | None = None,
    ) -> SpendReport:
        """
        Stream turnrefs-*.jsonl files (newest first) and compute exact spend
        breakdown by repo, tool, day, and session.
        """
        if file_paths is not None:
            targets = [Path(p) for p in file_paths if Path(p).is_file()]
        elif self.capture_dir.is_dir():
            targets = sorted(
                self.capture_dir.glob("turnrefs-*.jsonl"),
                key=lambda p: p.name,
                reverse=True,
            )[: max(1, max_files)]
        else:
            targets = []

        turns_parsed = 0
        malformed = 0
        local_turns = 0
        frontier_turns = 0

        # Track per-session metadata so turns without explicit file paths inherit session repo
        session_repo: dict[str, str] = {}
        raw_entries: list[tuple[str, str, str, str, float, int, int, str]] = []

        for path in targets:
            try:
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    for line_idx, raw in enumerate(fh):
                        if max_lines_per_file is not None and line_idx >= max_lines_per_file:
                            break
                        raw = raw.strip()
                        if not raw:
                            continue
                        try:
                            rec = json.loads(raw)
                        except json.JSONDecodeError:
                            malformed += 1
                            continue
                        if not isinstance(rec, dict):
                            malformed += 1
                            continue

                        turns_parsed += 1
                        session_id = str(rec.get("session_id") or "unknown-session")
                        ts = str(rec.get("ts") or "")
                        day = ts[:10] if len(ts) >= 10 else path.stem.replace("turnrefs-", "")

                        inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
                        out = rec.get("output") if isinstance(rec.get("output"), dict) else {}
                        model = str(out.get("model") or inp.get("model") or rec.get("upstream_model") or "")
                        route = str(rec.get("route") or "")
                        tier = infer_model_tier(model, route=route)
                        usage = out.get("usage") if isinstance(out.get("usage"), dict) else None
                        cost = compute_usage_cost_usd(usage, tier)

                        if tier == "local":
                            local_turns += 1
                        else:
                            frontier_turns += 1

                        tool = self.normalize_client_tool(rec)
                        repo = self.extract_repo(rec)
                        if repo:
                            session_repo[session_id] = repo
                        in_tok = int((usage or {}).get("input_tokens") or 0) + int(
                            (usage or {}).get("cache_read_input_tokens") or 0
                        ) + int((usage or {}).get("cache_creation_input_tokens") or 0)
                        out_tok = int((usage or {}).get("output_tokens") or 0)

                        raw_entries.append((session_id, day, tool, repo or "", cost, in_tok, out_tok, tier))
            except OSError:
                continue

        by_repo: dict[str, dict[str, Any]] = {}
        by_tool: dict[str, dict[str, Any]] = {}
        by_day: dict[str, dict[str, Any]] = {}
        by_session: dict[str, dict[str, Any]] = {}

        def _bump(bucket_map: dict[str, dict[str, Any]], key: str, cost: float, in_t: int, out_t: int) -> None:
            entry = bucket_map.setdefault(
                key, {"usd": 0.0, "turns": 0, "input_tokens": 0, "output_tokens": 0}
            )
            entry["usd"] = round(entry["usd"] + cost, 6)
            entry["turns"] += 1
            entry["input_tokens"] += in_t
            entry["output_tokens"] += out_t

        total_usd = 0.0
        for session_id, day, tool, explicit_repo, cost, in_t, out_t, _tier in raw_entries:
            repo = explicit_repo or session_repo.get(session_id) or "unattributed"
            total_usd += cost
            _bump(by_repo, repo, cost, in_t, out_t)
            _bump(by_tool, tool, cost, in_t, out_t)
            _bump(by_day, day, cost, in_t, out_t)
            s_entry = by_session.setdefault(
                session_id,
                {"session_id": session_id, "repo": repo, "tool": tool, "usd": 0.0, "turns": 0},
            )
            s_entry["usd"] = round(s_entry["usd"] + cost, 6)
            s_entry["turns"] += 1
            if s_entry["repo"] == "unattributed" and repo != "unattributed":
                s_entry["repo"] = repo

        total_usd = round(total_usd, 6)
        by_repo_sorted = dict(sorted(by_repo.items(), key=lambda kv: -kv[1]["usd"]))
        by_tool_sorted = dict(sorted(by_tool.items(), key=lambda kv: -kv[1]["usd"]))
        by_day_sorted = dict(sorted(by_day.items(), key=lambda kv: kv[0], reverse=True))
        top_sessions = sorted(by_session.values(), key=lambda s: -s["usd"])[:top_sessions_limit]

        # Evaluate soft-cap against peak daily spend in the scanned window (or latest day if non-zero)
        peak_day_usd = max((v["usd"] for v in by_day_sorted.values()), default=0.0)
        top_repo = next(iter(by_repo_sorted.keys()), None)
        top_tool = next(iter(by_tool_sorted.keys()), None)
        policy = self.evaluate_soft_cap(peak_day_usd, top_repo=top_repo, top_tool=top_tool)

        return SpendReport(
            capture_dir=str(self.capture_dir),
            files_scanned=[str(p) for p in targets],
            turns_parsed=turns_parsed,
            malformed_lines=malformed,
            total_usd=total_usd,
            local_turns=local_turns,
            frontier_turns=frontier_turns,
            by_repo=by_repo_sorted,
            by_tool=by_tool_sorted,
            by_day=by_day_sorted,
            top_sessions=top_sessions,
            soft_cap_policy=policy,
        )


def _cli() -> int:
    ap = argparse.ArgumentParser(description="Loopgate Cost Shield v2 (#81-#87, #89)")
    ap.add_argument("--scan-spend", action="store_true", help="Run read-only RepoToolSpendTracker scan")
    ap.add_argument("--max-files", type=int, default=2)
    ap.add_argument("--max-lines", type=int, default=3000)
    ap.add_argument("--soft-cap", type=float, default=50.0)
    ap.add_argument("--benchmark-files", nargs="*", help="Benchmark #81 diff + #82 AST slicer on files")
    args = ap.parse_args()

    out: dict[str, Any] = {}
    if args.scan_spend:
        tracker = RepoToolSpendTracker(daily_soft_cap_usd=args.soft_cap)
        rep = tracker.scan(max_files=args.max_files, max_lines_per_file=args.max_lines)
        out["spend_report"] = asdict(rep)
    if args.benchmark_files:
        out["diff_benchmark"] = SearchReplaceDiffEnforcer().benchmark_files(args.benchmark_files)
        out["ast_slice_benchmark"] = AstSurgicalSlicer().benchmark_files(args.benchmark_files)

    if not out:
        ap.print_help()
        return 0
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
