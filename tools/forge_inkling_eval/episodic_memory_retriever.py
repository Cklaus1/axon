#!/usr/bin/env python3
"""Fast (<2ms) Contrastive Failure-to-Fix Episodic Retriever.

Pure Python stdlib, CPU-only, zero symlinks, atomic writes.
Refuses `*_baseline.json` paths to prevent baseline pollution.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


# --- Safety guards ---------------------------------------------------------

def _ensure_safe_path(path: Path) -> None:
    """Refuse baseline files and symlinks."""
    if path.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing baseline path: {path}")
    if path.is_symlink():
        raise ValueError(f"Refusing symlink: {path}")


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomic write via tempfile + os.replace."""
    _ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# --- Embedding: Subword-Orthogonal + PRH Householder Rotation --------------

def _hash_feature(feature: str, dim: int) -> Tuple[int, float]:
    """Deterministic hash to (bucket_idx, sign) for signed feature hashing."""
    h = int(hashlib.sha256(feature.encode("utf-8")).hexdigest(), 16)
    bucket = h % dim
    sign = 1.0 if (h >> 32) & 1 else -1.0
    return bucket, sign


def _subword_features(text: str) -> List[str]:
    """Extract word unigrams, bigrams, and char 4-grams."""
    tokens = re.findall(r'\w+', text.lower())
    feats: List[str] = []
    feats.extend(tokens)
    for i in range(len(tokens) - 1):
        feats.append(f"{tokens[i]}_{tokens[i+1]}")
    clean = re.sub(r'\s+', ' ', text.lower().strip())
    for i in range(len(clean) - 3):
        feats.append(clean[i:i+4])
    return feats


def _householder_rotation(v: List[float], dim: int) -> List[float]:
    """Apply 2 deterministic fixed-vector Householder reflections (norm-preserving).

    Precomputes two fixed unit vectors from SHA-256 seed so the rotation is
    independent of input data.  Applies v ← v − 2(u·v)u for each fixed u.
    """
    # Precompute two deterministic unit reflection vectors.
    u_vecs: List[List[float]] = []
    for seed in (b"epmem-prh-reflect-1", b"epmem-prh-reflect-2"):
        h_bytes = hashlib.sha256(seed).digest()
        # Expand to dim floats in (-1, 1), then L2-normalize.
        raw: List[float] = []
        for i in range(dim):
            b = h_bytes[i % len(h_bytes)]
            raw.append((b / 127.5) - 1.0)
        norm = math.sqrt(sum(x * x for x in raw))
        if norm < 1e-12:
            raw[0] = 1.0
            norm = 1.0
        u_vecs.append([x / norm for x in raw])

    out = v[:]
    for u in u_vecs:
        dot = sum(out[i] * u[i] for i in range(dim))
        out = [out[i] - 2.0 * dot * u[i] for i in range(dim)]
    return out


def embed_text_prh(text: str, dim: int = 128) -> List[float]:
    """Embed text into dim-vector via subword features + PRH rotation + L2 norm."""
    vec = [0.0] * dim
    for feat in _subword_features(text):
        b, s = _hash_feature(feat, dim)
        vec[b] += s
    vec = _householder_rotation(vec, dim)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-12:
        return vec
    return [x / norm for x in vec]


def cosine_sim(a: List[float], b: List[float]) -> float:
    """Dot product of unit vectors in [-1.0, 1.0]."""
    return sum(x * y for x, y in zip(a, b))


# --- Index Builder ---------------------------------------------------------

def _summarize_fix(chosen_diff: str) -> str:
    """Extract first ~280 chars of added lines / function headers from diff."""
    added = [l[1:].strip() for l in chosen_diff.splitlines()
             if l.startswith('+') and not l.startswith('+++')]
    summary = " ".join(added)[:280]
    return summary or chosen_diff[:280]


def build_episodic_index(*, dpo_path: Path, sft_path: Path, index_out: Path,
                         max_dpo: int = 800, max_sft: int = 400) -> Dict[str, Any]:
    """Build episodic failure-to-fix index from DPO + SFT JSONL files."""
    _ensure_safe_path(index_out)
    episodes: List[Dict[str, Any]] = []
    seen_hashes: set = set()
    dpo_count = 0
    sft_count = 0

    if dpo_path.exists():
        with open(dpo_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_dpo:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("wrong_acc") not in (None, 0):
                    continue
                prompt = row.get("prompt", "")
                domain = row.get("domain", "")
                error_sig = row.get("verify_error", "")
                chosen = row.get("chosen", "")
                fix_summary = _summarize_fix(chosen) if isinstance(chosen, str) else str(chosen)[:280]
                h = hashlib.sha256(f"{prompt}|{error_sig}".encode()).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                dpo_count += 1
                text = f"{domain} {error_sig} {prompt[:500]}"
                vec = embed_text_prh(text, 128)
                episodes.append({
                    "source": "dpo_fix",
                    "domain": domain,
                    "error_sig": error_sig[:200],
                    "fix_summary": fix_summary,
                    "embedding": [round(x, 4) for x in vec],
                })

    if sft_path.exists():
        with open(sft_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if len(episodes) >= max_dpo + max_sft:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("verify_ok"):
                    continue
                if row.get("wrong_acc") not in (None, 0):
                    continue
                prompt = row.get("prompt", "")
                domain = row.get("domain", "")
                h = hashlib.sha256(prompt.encode()).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                sft_count += 1
                text = f"{domain} {prompt[:500]}"
                vec = embed_text_prh(text, 128)
                episodes.append({
                    "source": "sft_verified",
                    "domain": domain,
                    "error_sig": "",
                    "fix_summary": prompt[:280],
                    "embedding": [round(x, 4) for x in vec],
                })

    index_data = {"schema": "axon.episodic_failure_fix_index/1", "episodes": episodes}
    _atomic_write_text(index_out, json.dumps(index_data, ensure_ascii=False))
    return {"episodes_built": len(episodes), "dpo_rows": dpo_count, "sft_rows": sft_count}


# --- Fast Retriever --------------------------------------------------------

_INDEX_CACHE: Dict[str, Dict[str, Any]] = {}


def query_episodic_fixes(
    query_text: str,
    *,
    domain: str = "",
    top_k: int = 3,
    min_sim: float = 0.22,
    index_path: Path = Path("/var/lib/axon-forge/kg/episodic_failure_fix_index.json"),
) -> Tuple[str, int, float, List[Dict[str, Any]]]:
    """Retrieve top-k episodic fixes matching query. Fails open on missing/malformed index."""
    t0 = time.perf_counter()
    try:
        mtime = index_path.stat().st_mtime_ns
        path_key = str(index_path)
        cached = _INDEX_CACHE.get(path_key)
        if cached is not None and cached.get("_mtime_ns") == mtime:
            idx = cached
        else:
            with open(index_path, encoding="utf-8") as f:
                idx = json.load(f)
            idx["_mtime_ns"] = mtime
            _INDEX_CACHE[path_key] = idx  # evicts prior entry for this path
    except (OSError, json.JSONDecodeError):
        return "", 0, 0.0, []

    q_vec = embed_text_prh(query_text, 128)
    hits: List[Tuple[float, Dict[str, Any]]] = []
    for ep in idx.get("episodes", []):
        ep_vec = ep.get("embedding", [])
        if len(ep_vec) != 128:
            continue
        sim = cosine_sim(q_vec, ep_vec)
        if domain and ep.get("domain", "") == domain:
            sim += 0.06
        if ep.get("source") == "dpo_fix":
            sim += 0.04
        if sim >= min_sim:
            hits.append((sim, ep))

    hits.sort(key=lambda x: -x[0])
    top = hits[:top_k]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    if not top:
        return "", 0, elapsed_ms, []

    block_lines = ["[EPISODIC FAILURE->FIX MEMORY]"]
    for rank, (sim, ep) in enumerate(top, 1):
        blk = f"  #{rank} sim={sim:.3f} domain={ep.get('domain','')} err={ep.get('error_sig','')[:60]}"
        if len("\n".join(block_lines)) + len(blk) > 750:
            break
        block_lines.append(blk)
        fs = ep.get("fix_summary", "")[:120]
        if len("\n".join(block_lines)) + len(fs) <= 750:
            block_lines.append(f"     fix: {fs}")
    block = "\n".join(block_lines)
    return block, len(top), elapsed_ms, [ep for _, ep in top]


# --- Repeat Failure Rate Analyzer -------------------------------------------

def _canonicalize_failure_sig(text: str) -> str:
    """Normalize error tail by stripping line numbers, hex addresses, temp paths."""
    s = text.strip()
    # Strip file:line patterns (e.g. foo.rs:42, main.py:10)
    s = re.sub(r'[\w./-]+\.(?:rs|py|js|ts|go|c|cpp|h|java|rb|toml|yaml|yml|json|xml|html|css|sh|bash|zsh|ps1|psm1):\d+', 'FILE:LINE', s)
    # Strip Rust-style stack frames (e.g. at module::func(file:line))
    s = re.sub(r'at \w+\([\w./:-]+\)', '', s)
    # Strip "line N:" prefixes
    s = re.sub(r'\bline \d+:', 'line N:', s)
    s = re.sub(r'0x[0-9a-fA-F]+', '0xADDR', s)
    s = re.sub(r'/tmp/[a-zA-Z0-9_/-]+', '/tmp/TEMP', s)
    s = re.sub(r'/var/[a-zA-Z0-9_/-]+', '/var/TEMP', s)
    s = re.sub(
        r'\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?\b',
        'TIMESTAMP', s
    )
    return s.strip()


def compute_repeat_failure_rate(receipts_path: Path, window: int = 100) -> Dict[str, Any]:
    """Compute repeat failure rate over recent receipts."""
    _ensure_safe_path(receipts_path)
    if not receipts_path.exists():
        return {
            "total_failures": 0, "unique_failure_classes": 0,
            "repeat_failures": 0, "repeat_failure_rate": 0.0,
            "top_repeated_classes": [],
        }
    rows: List[Dict[str, Any]] = []
    with open(receipts_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("run_id") == "micode_run" and r.get("local_resolved") is False:
                rows.append(r)
    recent = rows[-window:]
    total = len(recent)
    sigs = [_canonicalize_failure_sig(r.get("error_tail", "")) for r in recent]
    unique = len(set(sigs))
    repeat = total - unique
    rate = round(repeat / max(1, total), 4)
    cc = Counter(sigs)
    top = [{"class": k, "count": v} for k, v in cc.most_common(5)]
    return {
        "total_failures": total,
        "unique_failure_classes": unique,
        "repeat_failures": repeat,
        "repeat_failure_rate": rate,
        "top_repeated_classes": top,
    }


# --- CLI -------------------------------------------------------------------

def _self_test() -> bool:
    """Hermetic self-test: no /var/lib reads, <1s."""
    dpo_text = "CIFS flock database is locked on shared mount"
    sft_text = "SMB sqlite database lock error during concurrent write"
    css_text = ".btn-primary { color: blue; background: #fff; }"
    rust_text = "fn main() { println!(\"hello\"); }"
    q = "SMB sqlite database lock error"
    d_vec = embed_text_prh(dpo_text, 128)
    s_vec = embed_text_prh(sft_text, 128)
    c_vec = embed_text_prh(css_text, 128)
    r_vec = embed_text_prh(rust_text, 128)
    q_vec = embed_text_prh(q, 128)
    sim_smb = cosine_sim(q_vec, s_vec)
    sim_css = cosine_sim(q_vec, c_vec)
    sim_rust = cosine_sim(q_vec, r_vec)
    assert sim_smb >= 0.22, f"SMB sim {sim_smb:.4f} < 0.22"
    assert sim_smb > sim_css and sim_smb > sim_rust, "Similarity ranking failed"

    tmp_dir = tempfile.mkdtemp(prefix="epmem_selftest_")
    receipts = Path(tmp_dir) / "receipts.jsonl"
    lines = []
    for i in range(10):
        obj = {
            "run_id": "micode_run",
            "local_resolved": False,
            "error_tail": f"line {i}: assertion failed at foo.rs:{i}",
        }
        lines.append(json.dumps(obj))
    lines.append(json.dumps({"run_id": "micode_run", "local_resolved": False, "error_tail": "unique error xyz"}))
    lines.append(json.dumps({"run_id": "micode_run", "local_resolved": True, "ok": 1}))
    receipts.write_text("\n".join(lines))
    rr = compute_repeat_failure_rate(receipts, window=100)
    assert rr["total_failures"] == 11
    assert rr["unique_failure_classes"] <= rr["total_failures"]
    assert 0.0 <= rr["repeat_failure_rate"] <= 1.0
    assert rr["repeat_failures"] >= 9, f"Expected >=9 repeats, got {rr['repeat_failures']}"
    assert rr["unique_failure_classes"] == 2, f"Expected 2 unique classes, got {rr['unique_failure_classes']}"

    try:
        _ensure_safe_path(Path("/tmp/test_baseline.json"))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    for p in Path(tmp_dir).rglob("*"):
        if p.is_file():
            p.unlink()
    Path(tmp_dir).rmdir()
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Episodic Failure-to-Fix Retriever")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", type=str, default="")
    ap.add_argument("--domain", type=str, default="")
    ap.add_argument("--dpo-path", type=Path, default=Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl"))
    ap.add_argument("--sft-path", type=Path, default=Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl"))
    ap.add_argument(
        "--index-path", type=Path,
        default=Path("/var/lib/axon-forge/kg/episodic_failure_fix_index.json"),
    )
    ap.add_argument("--receipts-path", type=Path, default=Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        ok = _self_test()
        print(json.dumps({"self_test": "pass" if ok else "fail"}))
        return 0 if ok else 1

    if args.build:
        result = build_episodic_index(
            dpo_path=args.dpo_path, sft_path=args.sft_path, index_out=args.index_path
        )
        print(json.dumps(result))
        return 0

    if args.query:
        block, n, ms, _ = query_episodic_fixes(
            args.query, domain=args.domain, index_path=args.index_path
        )
        print(json.dumps({"block": block, "hits": n, "elapsed_ms": ms}))
        return 0

    if args.receipts_path.exists():
        rr = compute_repeat_failure_rate(args.receipts_path)
        print(json.dumps(rr))
        return 0

    print(json.dumps({"error": "no action specified"}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
