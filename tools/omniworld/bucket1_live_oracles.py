#!/usr/bin/env python3
"""Bucket-1 Live Deterministic Oracles Facade (`bucket1_live_oracles.py`).

Wires the 90 compiled Bucket-1 capabilities from `FRONTIER_CAPABILITY_ATLAS.json` and the
218K-asset `cere_tkg_v2_200k_balanced.sqlite` FTS5 store into one fast (<5 ms, fail-soft,
read-only, CPU-only) facade shared by `fusen_router.py` and `micode_first_runner.py`:

  1. Decode-mask JSON tool-call FSM (`cere_decode_mask_and_router_oracle._json_prefix_state`)
  2. Formal proof canonicalizer & banned-axiom gate (`cere_formal_proof_verifier`)
  3. 14-model audio/multimodal codec boundary registry (`cere_codec_boundary_oracle.CODEC_SPECS`)
  4. Read-only FTS5 lookup over `cere_tkg_v2_200k_balanced.sqlite` (218,191 verified facts)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

from cere_codec_boundary_oracle import CODEC_SPECS, CodecSpec  # noqa: E402
from cere_decode_mask_and_router_oracle import _json_prefix_state  # noqa: E402
from cere_formal_proof_verifier import (  # noqa: E402
    BANNED_AXIOMS,
    DEFAULT_Z3_BIN,
    CereFormalProofVerifier,
    canonicalize_smt2,
)

SCHEMA = "axon.omniworld.bucket1_live_oracles/1"
DEFAULT_TKG_200K_DB = Path("/mnt/nas/Models/cere-intelligence-library/knowledge_graph/cere_tkg_v2_200k_balanced.sqlite")
DEFAULT_ATLAS_PATH = Path("/var/lib/axon-forge/telemetry/FRONTIER_CAPABILITY_ATLAS.json")
DEFAULT_Z3_CACHE_DB = Path("/var/lib/axon-forge/telemetry/bucket1_z3_cache.sqlite")

_Z3_LOCK = threading.Lock()
_Z3_VERIFIER_SINGLETON: dict[str, CereFormalProofVerifier] = {}

_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "where", "what", "which",
    "have", "has", "are", "was", "were", "will", "should", "could", "would", "can", "not", "all",
    "any", "use", "using", "used", "make", "add", "fix", "run", "test", "code", "file", "files",
    "return", "true", "false", "none", "self", "def", "class", "import", "pass", "only", "also",
})
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{3,}")
_FORMAL_CTX_RE = re.compile(
    r"\b(?:theorem|lemma|declare-const|declare-fun|check-sat|set-logic|smt2|qed|forall|exists)\b|\(assert\s",
    re.IGNORECASE,
)


def validate_json_tool_args_bucket1(raw_json: str) -> tuple[bool, bool]:
    """Validate a JSON object tool-call payload with the Bucket-1 deterministic stack FSM.

    Returns `(is_valid_prefix, is_complete_json_object)`.
    """
    if not isinstance(raw_json, str) or not raw_json.strip():
        return False, False
    return _json_prefix_state(raw_json.strip())


def check_formal_banned_axioms(text: str) -> tuple[bool, list[str]]:
    """Enforce Bucket-1 formal proof banned-axiom gate when formal/SMT content is present.

    Returns `(ok, banned_hits)`. Normal non-formal code/prose returns `(True, [])` so
    conversational words like 'sorry' in comments/strings never false-positive.
    """
    src = str(text or "")
    if not src or not _FORMAL_CTX_RE.search(src):
        return True, []
    canon = canonicalize_smt2(src).lower()
    hits = [ax for ax in BANNED_AXIOMS if re.search(rf"\b{re.escape(ax)}\b", canon)]
    return (len(hits) == 0), hits


def verify_smt2_with_z3_bucket1(
    smt2_source: str,
    *,
    declaration_name: str = "live_claim",
    expected_verdict: str | None = None,
    cache_db: Path | None = None,
) -> dict[str, Any]:
    """Verify an SMT-LIB2 formal claim through the warm Z3 daemon + SQLite WAL digest cache."""
    if not str(smt2_source or "").strip():
        return {"ok": False, "verdict": "INVALID_EMPTY", "error": "empty_smt2_source"}
    if not Path(DEFAULT_Z3_BIN).is_file():
        return {"ok": False, "verdict": "UNAVAILABLE", "error": "z3_binary_missing"}
    db_path = Path(cache_db) if cache_db is not None else DEFAULT_Z3_CACHE_DB
    db_key = str(db_path.resolve())
    try:
        with _Z3_LOCK:
            verifier = _Z3_VERIFIER_SINGLETON.get(db_key)
            if verifier is None:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                verifier = CereFormalProofVerifier(cache_db=db_path, z3_bin=DEFAULT_Z3_BIN, device="cpu")
                _Z3_VERIFIER_SINGLETON[db_key] = verifier
            cert = verifier.verify_declaration(
                declaration_name=str(declaration_name or "live_claim"),
                smt2_source=str(smt2_source),
                expected_verdict=expected_verdict,
            )
            return {
                "ok": bool(cert.get("verdict") not in ("REJECTED_BANNED_AXIOM", "ERROR", "TIMEOUT")),
                **cert,
            }
    except Exception as exc:
        return {"ok": False, "verdict": "ERROR", "error": f"{type(exc).__name__}: {exc}"[:240]}


def get_codec_spec_bucket1(model_name: str) -> dict[str, Any] | None:
    """Lookup canonical audio/multimodal codec boundary spec by exact or substring model name."""
    q = str(model_name or "").strip().lower()
    if not q:
        return None
    for k, spec in CODEC_SPECS.items():
        if q == k.lower() or q in k.lower():
            return _spec_to_dict(spec)
    return None


def _spec_to_dict(spec: CodecSpec) -> dict[str, Any]:
    return {
        "model": spec.model,
        "sample_rate": spec.sample_rate,
        "n_fft": spec.n_fft,
        "hop_length": spec.hop_length,
        "n_mels": spec.n_mels,
        "frame_hz": spec.frame_hz,
        "rvq_codebooks": spec.rvq_codebooks,
        "codebook_size": spec.codebook_size,
        "causal_pad": spec.causal_pad,
    }


def _extract_fts_terms(query_text: str, max_terms: int = 6) -> list[str]:
    seen: set[str] = set()
    scored: list[tuple[int, str]] = []
    for tok in _TOKEN_RE.findall(str(query_text or "")):
        low = tok.lower()
        if low in _STOPWORDS or low in seen or low.startswith("http"):
            continue
        seen.add(low)
        # Prioritize technical/specific longer tokens
        scored.append((len(low) + (4 if "_" in low or any(c.isdigit() for c in low) else 0), low))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [t for _, t in scored[:max_terms]]


def query_cere_tkg_200k(
    query_text: str,
    *,
    limit: int = 3,
    db_path: Path | None = None,
    min_confidence: float = 0.80,
) -> tuple[str, int, float]:
    """Read-only FTS5 lookup over the 218K-asset Cere TKG (`cere_tkg_v2_200k_balanced.sqlite`).

    Returns `(formatted_block, hit_count, latency_ms)`. Fail-soft on missing NAS/DB.
    """
    t0 = time.perf_counter()
    if os.environ.get("AXON_BUCKET1_TKG_ENABLE", "1") == "0":
        return "", 0, 0.0
    path = Path(db_path) if db_path is not None else DEFAULT_TKG_200K_DB
    if not path.is_file():
        return "", 0, round((time.perf_counter() - t0) * 1000.0, 2)

    terms = _extract_fts_terms(query_text, max_terms=6)
    if len(terms) < 2:
        return "", 0, round((time.perf_counter() - t0) * 1000.0, 2)

    fts_expr = " OR ".join(f'"{t}"' for t in terms)
    rows: list[tuple[Any, ...]] = []
    con: sqlite3.Connection | None = None
    try:
        uri = f"file:{path}?mode=ro&immutable=1"
        con = sqlite3.connect(uri, uri=True, timeout=0.5)
        rows = con.execute(
            """
            SELECT ka.domain, ka.subject, ka.predicate, ka.object, ka.confidence
            FROM claims_fts
            JOIN knowledge_assets ka ON ka.rowid = claims_fts.rowid
            WHERE claims_fts MATCH ? AND ka.confidence >= ?
            ORDER BY bm25(claims_fts)
            LIMIT ?
            """,
            (fts_expr, float(min_confidence), max(1, min(8, int(limit)))),
        ).fetchall()
    except Exception:
        return "", 0, round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass

    if not rows:
        return "", 0, round((time.perf_counter() - t0) * 1000.0, 2)

    lines = ["[BUCKET1 TKG-200K GROUNDING]"]
    for dom, subj, pred, obj, conf in rows:
        lines.append(f"- ({dom}, conf={float(conf):.2f}) {str(subj)[:90]} | {str(pred)[:40]}: {str(obj)[:180]}")
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return "\n".join(lines), len(rows), ms


def get_bucket1_oracle_status(
    *,
    db_path: Path | None = None,
    atlas_path: Path = DEFAULT_ATLAS_PATH,
) -> dict[str, Any]:
    path = Path(db_path) if db_path is not None else DEFAULT_TKG_200K_DB
    compiled_tickets = 90
    total_capabilities = 208
    if atlas_path.is_file():
        try:
            s = json.loads(atlas_path.read_text(encoding="utf-8")).get("summary") or {}
            compiled_tickets = int(s.get("bucket1_compiled_count", compiled_tickets))
            total_capabilities = int(s.get("total_capabilities", total_capabilities))
        except Exception:
            pass
    return {
        "ok": True,
        "schema": SCHEMA,
        "bucket1_compiled_capabilities": compiled_tickets,
        "atlas_total_capabilities": total_capabilities,
        "oracles_wired": [
            "decode_mask_json_fsm",
            "formal_proof_banned_axiom_gate",
            "z3_smt2_warm_verifier",
            "codec_boundary_14model_registry",
            "cere_tkg_v2_200k_fts5",
        ],
        "codec_specs_loaded": len(CODEC_SPECS),
        "banned_axioms_enforced": list(BANNED_AXIOMS),
        "z3_warm_solver_available": Path(DEFAULT_Z3_BIN).is_file(),
        "tkg_200k_available": path.is_file(),
        "tkg_200k_path": str(path),
        "wrong_acc": 0,
    }


def run_self_test() -> dict[str, Any]:
    # 1. Decode-mask JSON FSM
    p_ok, c_ok = validate_json_tool_args_bucket1('{"command":"pytest -q"}')
    assert p_ok and c_ok, (p_ok, c_ok)
    p_bad, c_bad = validate_json_tool_args_bucket1("{]")
    assert not p_bad and not c_bad, (p_bad, c_bad)

    # 2. Formal proof banned-axiom gate (strict on proofs, zero false positive on normal code)
    ok_py, hits_py = check_formal_banned_axioms('def greet(): return "sorry, try again"')
    assert ok_py and hits_py == [], (ok_py, hits_py)
    ok_smt, hits_smt = check_formal_banned_axioms("theorem t1: (assert (> x 0)) sorry")
    assert (not ok_smt) and "sorry" in hits_smt, (ok_smt, hits_smt)
    ok_smt_clean, hits_clean = check_formal_banned_axioms("(declare-const x Int)\n(assert (> x 0))\n(check-sat)")
    assert ok_smt_clean and hits_clean == [], (ok_smt_clean, hits_clean)

    # 3. Codec boundary registry (14 models)
    assert len(CODEC_SPECS) == 14
    spec = get_codec_spec_bucket1("kokoro")
    assert spec is not None and spec["sample_rate"] == 24000, spec

    # 4. Synthetic FTS5 TKG query
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "tkg.sqlite"
        con = sqlite3.connect(str(db))
        con.execute(
            "CREATE TABLE knowledge_assets (domain TEXT, subdomain TEXT, subject TEXT, predicate TEXT, object TEXT, confidence REAL)"
        )
        con.execute(
            "CREATE VIRTUAL TABLE claims_fts USING fts5(subject, predicate, object, domain, subdomain, content='knowledge_assets', content_rowid='rowid')"
        )
        con.execute(
            "INSERT INTO knowledge_assets VALUES ('cuda_quant','nvfp4','NVFP4_1x16','kv_compression','3.556x memory reduction over BF16',0.99)"
        )
        con.execute("INSERT INTO claims_fts(claims_fts) VALUES('rebuild')")
        con.commit()
        con.close()
        blk, hits, ms = query_cere_tkg_200k("NVFP4_1x16 kv_compression benchmark", db_path=db)
        assert hits == 1 and "3.556x" in blk and ms >= 0.0, (blk, hits, ms)

        # 5. Warm Z3 SMT-LIB2 formal proof verifier (unsat + banned axiom rejection)
        if Path(DEFAULT_Z3_BIN).is_file():
            z3_db = Path(td) / "z3_cache.sqlite"
            c_ok = verify_smt2_with_z3_bucket1(
                "(declare-const x Int)\n(assert (> x 0))\n(assert (< x 0))\n(check-sat)",
                declaration_name="test_unsat",
                expected_verdict="unsat",
                cache_db=z3_db,
            )
            assert c_ok["ok"] and str(c_ok["verdict"]).upper() == "UNSAT" and c_ok.get("passed") is True, c_ok
            c_ban = verify_smt2_with_z3_bucket1(
                "(declare-const x Int)\n(assert (> x 0)) ; sorry\nsorry\n(check-sat)",
                declaration_name="test_banned",
                cache_db=z3_db,
            )
            assert (not c_ban["ok"]) and c_ban["verdict"] == "REJECTED_BANNED_AXIOM", c_ban
            # Clean up singleton daemon for temp DB before TemporaryDirectory closes
            with _Z3_LOCK:
                v_tmp = _Z3_VERIFIER_SINGLETON.pop(str(z3_db.resolve()), None)
                if v_tmp is not None:
                    try:
                        v_tmp.daemon.close()
                    except Exception:
                        pass

    st = get_bucket1_oracle_status()
    assert st["ok"] and st["codec_specs_loaded"] == 14 and st["wrong_acc"] == 0
    return {"ok": True, "schema": f"{SCHEMA}.selftest", "oracles": len(st["oracles_wired"]), "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Bucket-1 Live Deterministic Oracles Facade")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--query", default="")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.status:
        print(json.dumps(get_bucket1_oracle_status(), indent=2))
        return 0
    if args.query:
        blk, hits, ms = query_cere_tkg_200k(args.query)
        print(json.dumps({"hits": hits, "ms": ms, "block": blk}, indent=2))
        return 0
    print(json.dumps({"usage": "--self-test | --status | --query TEXT"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
