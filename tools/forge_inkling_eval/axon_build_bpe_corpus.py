#!/usr/bin/env python3
"""Build a deduplicated multi-repo Qwen3.8-BPE uint32 memmap token shard for `axon-small-drafter` & Track B training.

Harvests clean source code (`.py`, `.rs`, `.ts`, `.c`, `.cpp`, `.h`, `.md`) and verified JSONL traces
across `axon`, `ai-cere`, `compilebench`, and `/var/lib/axon-forge/`, deduplicating by SHA-256 content
hash so the drafter sees broad real code diversity without overfitting a tiny 600 KB slice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_TOKENIZER_PATH = Path("/var/lib/axon-forge/smallmodel_served/axon-drafter-cere-bundle/tokenizer.json")
DEFAULT_OUT_PATH = Path("/var/lib/axon-forge/corpora/axon_cere_bpe.bin")
DEFAULT_ROOTS = (
    Path("/home/cklaus/projects/axon"),
    Path("/home/cklaus/projects/aicoding/cere/ai-cere"),
    Path("/home/cklaus/projects/aicoding/compilebench"),
)
ALLOWED_EXTS = {".py", ".rs", ".ts", ".js", ".c", ".cpp", ".h", ".hpp"}
ALL_EXTS = ALLOWED_EXTS | {".md"}
SKIP_DIRS = {
    ".git", "target", "node_modules", "__pycache__", ".venv", "venv", "wt",
    "dist", "build", ".mypy_cache", ".pytest_cache", ".cargo", "results",
}


def find_tokenizer_path(preferred: Path | None = None) -> Path:
    candidates = [
        preferred,
        DEFAULT_TOKENIZER_PATH,
        Path("/home/cklaus/projects/aicoding/cere/models/Qwen3.8-35B-A3B-FP8/tokenizer.json"),
    ]
    for c in candidates:
        if c is not None and c.is_file():
            return c
    for root in (Path("/var/cache"), Path("/home/cklaus/models"), Path("/var/lib/axon-forge")):
        if root.is_dir():
            for p in root.rglob("tokenizer.json"):
                if p.stat().st_size > 1_000_000:
                    return p
    raise FileNotFoundError("Could not locate Qwen3.8 BPE tokenizer.json")


def iter_source_files(roots: tuple[Path, ...], max_file_bytes: int = 512_000, *, include_markdown: bool = False) -> list[Path]:
    exts = ALL_EXTS if include_markdown else ALLOWED_EXTS
    files: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix.lower() not in exts:
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if 32 <= sz <= max_file_bytes:
                    files.append(p)
    return files


def build_bpe_corpus(
    *,
    out_path: Path = DEFAULT_OUT_PATH,
    tokenizer_path: Path | None = None,
    roots: tuple[Path, ...] = DEFAULT_ROOTS,
    max_tokens: int = 25_000_000,
    include_traces: bool = True,
) -> dict[str, Any]:
    import numpy as np
    from tokenizers import Tokenizer  # type: ignore

    t0 = time.perf_counter()
    tok_path = find_tokenizer_path(tokenizer_path)
    tok = Tokenizer.from_file(str(tok_path))
    vocab_size = int(tok.get_vocab_size())
    eos_id = tok.token_to_id("<|im_end|>")
    if eos_id is None:
        eos_id = tok.token_to_id("<|endoftext|>") or 0

    seen_hashes: set[str] = set()
    token_chunks: list[np.ndarray] = []
    total_tokens = 0
    total_bytes = 0
    files_kept = 0
    files_dedup = 0

    def _add_text(text: str, header: str = "") -> None:
        nonlocal total_tokens, total_bytes, files_kept, files_dedup
        if total_tokens >= max_tokens:
            return
        raw_b = text.encode("utf-8", errors="ignore")
        if len(raw_b) < 32:
            return
        h = hashlib.sha256(raw_b).hexdigest()
        if h in seen_hashes:
            files_dedup += 1
            return
        seen_hashes.add(h)
        payload = f"{header}\n{text}" if header else text
        ids = tok.encode(payload).ids
        if not ids:
            return
        ids.append(int(eos_id))
        rem = max_tokens - total_tokens
        if len(ids) > rem:
            ids = ids[:rem]
        arr = np.asarray(ids, dtype=np.uint32)
        token_chunks.append(arr)
        total_tokens += int(arr.size)
        total_bytes += len(raw_b)
        files_kept += 1

    files = iter_source_files(roots)
    # Deterministic interleave across repos/extensions so train (90%) and val (10%) see balanced code diversity
    files.sort(key=lambda p: hashlib.sha256(str(p).encode("utf-8")).hexdigest())
    docs: list[tuple[str, str]] = []
    for p in files:
        try:
            docs.append((f"# file: {p.name}", p.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            continue

    if include_traces:
        trace_files = [
            Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl"),
            Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl"),
        ]
        for tf in trace_files:
            if not tf.is_file():
                continue
            try:
                for line in tf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    for k in ("prompt", "chosen", "diff", "response"):
                        val = rec.get(k)
                        if isinstance(val, str) and len(val) >= 64:
                            docs.append(("", val[:16384]))
            except OSError:
                continue

    # Deterministically shuffle files + traces together so train and val splits share identical distributions
    docs.sort(key=lambda item: hashlib.sha256((item[0] + item[1][:256]).encode("utf-8", errors="ignore")).hexdigest())
    for hdr, txt in docs:
        if total_tokens >= max_tokens:
            break
        _add_text(txt, header=hdr)

    if not token_chunks:
        raise RuntimeError("No tokens harvested from roots")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_ids = np.concatenate(token_chunks)
    tmp_path = out_path.with_suffix(".bin.tmp")
    all_ids.tofile(tmp_path)
    tmp_path.replace(out_path)

    meta = {
        "schema": "axon.bpe_corpus/1",
        "out_path": str(out_path),
        "tokenizer_path": str(tok_path),
        "vocab_size": vocab_size,
        "dtype": "uint32",
        "total_tokens": int(all_ids.size),
        "total_bytes": total_bytes,
        "bytes_per_token": round(total_bytes / max(int(all_ids.size), 1), 3),
        "files_kept": files_kept,
        "files_dedup": files_dedup,
        "file_size_mb": round(out_path.stat().st_size / (1024**2), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def _run_self_test() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.py").write_text("def alpha(x):\n    return x * 2 + 1\n" * 4, encoding="utf-8")
        (root / "b.py").write_text("def alpha(x):\n    return x * 2 + 1\n" * 4, encoding="utf-8")
        (root / "c.rs").write_text("pub fn beta(n: i64) -> i64 { n * n }\n" * 4, encoding="utf-8")
        found = iter_source_files((root,))
        assert len(found) == 3, f"expected 3 source files, got {len(found)}"
        # Verify deduplication hash logic without requiring host tokenizer
        hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in found}
        assert len(hashes) == 2, f"expected 2 unique file hashes, got {len(hashes)}"
    print("axon_build_bpe_corpus self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build deduplicated multi-repo Qwen3.8-BPE uint32 token shard")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=25_000_000)
    ap.add_argument("--no-traces", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    res = build_bpe_corpus(
        out_path=args.out,
        tokenizer_path=args.tokenizer_path,
        max_tokens=args.max_tokens,
        include_traces=not args.no_traces,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
