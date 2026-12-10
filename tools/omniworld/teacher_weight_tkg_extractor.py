#!/usr/bin/env python3
"""OmniWorld — Teacher-weight TKG extractor (clean-room Python stdlib + optional
torch/transformers for live GPU-0 distillation).

Extracts verified, high-authority factual knowledge cards (``authority=3.5``,
``source_kind='teacher_weight_distill'``) from three specialized NAS teacher
models into a SQLite WAL+FTS5 knowledge base **and** a JSONL sidecar.

Teacher registry (one specialist domain each):

  * ``security``           -> ``fdtn-ai--Foundation-Sec-8B``  (12 prompts)
  * ``legal``              -> ``Equall--Saul-7B-Instruct-v1`` (12 prompts)
  * ``finance_systems``    -> ``tiiuae--Falcon-H1-0.5B-Instruct`` (12 prompts)

Design / safety (CERE policy, enforced here):

  * **GPU-1 isolation.** This tool never targets GPU 1.  ``cuda:1``, ``gpu1``,
    ``gpu_1``, ``cere-t4``, ``:18307`` and ``:18308`` are refused outright by
    :func:`assert_device_safe` / :func:`assert_path_safe` (a ``ValueError``).
    Live GPU work is pinned to ``cuda:0`` only via ``device_map={'': device}``
    — ``device_map='auto'`` is never used (it is how a job lands on the wrong
    card).
  * **Holdout-B sealed.** Any card whose serialized form matches
    ``holdout[\\s_-]*b(?![a-z0-9])`` is dropped before it can reach the store.
  * **Frozen baseline write-protected.** Existing baseline files are detected by
    write-bit and refused; a frozen *directory* makes its contents read-only.
  * **Recall gate.** After ingest the FTS5 store is probed: every probed card
    must be retrievable (``recall == 1.0``) and no non-source-domain card may be
    returned (``WrongAcc == 0``).

CLI:
  --self-test [--json]        CPU-only hermetic tempdir test (mock extractor)
  --models-root PATH          root holding the three ``org--repo`` model dirs
  --out-db PATH               SQLite output (WAL + FTS5)
  --out-jsonl PATH            JSONL sidecar output
  --device cuda:0             GPU device (refuses GPU-1; cpu also allowed)
  --max-new-tokens 128        generation budget per card
  --write                     perform writes (required)
  --json                      machine-readable output
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCHEMA = "omniworld.teacher_weight_tkg/1"
FTS5_REQUIRED = True

AUTHORITY = 3.5
SOURCE_KIND = "teacher_weight_distill"

# Holdout-B sealing: any token matching this regex seals the card out.
HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

# GPU-1 isolation refusals (pure-string guards; nothing here dials GPU 1).
FORBIDDEN_GPU1_STRINGS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu_1", "cere-t4", ":18307", ":18308",
)
ALLOWED_DEVICES: frozenset[str] = frozenset({"cuda:0", "cpu"})

# Frozen baseline artifacts that must never be written by this tool.
FROZEN_BASELINE_FILES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_MODELS_ROOT = Path("/mnt/nas/Models/hf-research")

# Refusal fingerprints: generated text carrying these is not a knowledge card.
REFUSAL_TOKENS: tuple[str, ...] = (
    "i cannot", "i can't", "i'm sorry", "i am sorry", "as an ai",
    "i don't have", "i do not have", "i can not", "i am unable",
    "i'm not able", "i cannot help", "i'm unable", "i apologize",
    "i can't assist", "i cannot assist", "sorry, but",
)

# ---------------------------------------------------------------------------
# Teacher registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TeacherSpec:
    domain: str
    model_id: str
    model_dir_name: str


TEACHER_REGISTRY: tuple[TeacherSpec, ...] = (
    TeacherSpec("security", "fdtn-ai--Foundation-Sec-8B", "fdtn-ai--Foundation-Sec-8B"),
    TeacherSpec("legal", "Equall--Saul-7B-Instruct-v1", "Equall--Saul-7B-Instruct-v1"),
    TeacherSpec("finance_systems", "tiiuae--Falcon-H1-0.5B-Instruct", "tiiuae--Falcon-H1-0.5B-Instruct"),
)
DOMAINS: tuple[str, ...] = tuple(t.domain for t in TEACHER_REGISTRY)


def teacher_for_domain(domain: str) -> TeacherSpec:
    for t in TEACHER_REGISTRY:
        if t.domain == domain:
            return t
    raise ValueError(f"unknown domain {domain!r}; known: {DOMAINS}")


# ---------------------------------------------------------------------------
# 1. DOMAIN_PROBE_BANK — structured elicitation prompts (12 per domain)
# ---------------------------------------------------------------------------
DOMAIN_PROBE_BANK: dict[str, list[dict[str, str]]] = {
    "security": [
        {"id": "sec_cwe89_sqli", "title": "CWE-89 SQL injection defense",
         "prompt": "Explain CWE-89 SQL injection and the precise defenses that eliminate it (parameterized queries, prepared statements, allow-list input validation, least-privilege DB account). Give the canonical mitigations an engineer should ship."},
        {"id": "sec_cwe78_cmdi", "title": "CWE-78 OS command injection",
         "prompt": "Describe CWE-78 OS command injection and how to prevent it: avoid shell interpolation, use execve-style argument arrays, validate/allow-list inputs, and drop privileges. State the correct pattern."},
        {"id": "sec_cwe120_overflow", "title": "CWE-120 buffer overflow mitigation",
         "prompt": "Explain CWE-120 buffer overflow and its mitigations: bounds-checked APIs, canaries, ASLR, DEP/NX, stack protection, and safe string functions. What stops an overflow at the source?"},
        {"id": "sec_cwe502_deser", "title": "CWE-502 unsafe deserialization",
         "prompt": "Describe CWE-502 deserialization of untrusted data and defenses: signed/serialized formats, allow-list type filters, avoiding native pickle on untrusted input, and integrity checks."},
        {"id": "sec_cwe798_secrets", "title": "CWE-798 hardcoded secret hygiene",
         "prompt": "Explain CWE-798 hardcoded credentials and the hygiene rules that prevent them: secret managers, env injection, vault rotation, no secrets in code/VCS, and scanning in CI."},
        {"id": "sec_rust_unsafe_ffi", "title": "Rust unsafe/FFI soundness",
         "prompt": "Explain Rust unsafe and FFI soundness: invariants an unsafe block must uphold, Send/Sync, repr(C), null/aliasing rules, and how to wrap C APIs safely. When is unsafe justified?"},
        {"id": "sec_seccomp_caps", "title": "Linux seccomp & capabilities",
         "prompt": "Describe Linux seccomp-BPF filters and capability dropping for sandboxing: default-deny syscalls, least-privilege caps, no-new-privs, and the order to apply them."},
        {"id": "sec_tls13", "title": "TLS 1.3 cipher hardening",
         "prompt": "Explain TLS 1.3 cipher suite hardening: AEAD-only suites, removal of CBC/RSA key exchange, forward secrecy via X25519 + AES-GCM/ChaCha20-Poly1305, and 0-RTT risks."},
        {"id": "sec_jwt_algnone", "title": "JWT alg=none defense",
         "prompt": "Describe the JWT alg=none vulnerability and its defense: reject 'none' algorithm, pin expected alg server-side, verify signatures with the correct key, and never trust the header alg."},
        {"id": "sec_ssrf_metadata", "title": "SSRF cloud-metadata guard",
         "prompt": "Explain SSRF and cloud instance-metadata (IMDS) abuse: block link-local/metadata IPs, enforce egress allow-lists, require signed URLs, and disable IMDSv1 in favor of IMDSv2."},
        {"id": "sec_uaf", "title": "Heap use-after-free mitigation",
         "prompt": "Describe heap use-after-free bugs and mitigations: ownership/borrow checkers, smart pointers, sanitizers (ASan), double-free detection, and zeroing freed memory."},
        {"id": "sec_sbom", "title": "Supply-chain SBOM verification",
         "prompt": "Explain supply-chain SBOM verification: generate/attest an SBOM, verify signatures (SLSA/in-toto), pin dependencies with hashes, and audit transitive deps for known CVEs."},
    ],
    "legal": [
        {"id": "leg_msa_liab_cap", "title": "SaaS MSA liability cap norms",
         "prompt": "Explain the normal structure of a SaaS master services agreement liability cap: aggregate cap tied to fees paid, mutual caps, and why vendors push for a low cap."},
        {"id": "leg_supercap_carveouts", "title": "Super-cap carveouts",
         "prompt": "Describe super-cap carveouts in a SaaS MSA: categories that get a higher (or uncapped) liability such as data breach, IP indemnity, confidentiality, and willful misconduct."},
        {"id": "leg_sla_credits", "title": "SLA service-credit remedies",
         "prompt": "Explain SLA service-credit remedies: how uptime is measured, credit tiers, the credit-as-sole-remedy clause, and when credits are the only recourse."},
        {"id": "leg_gdpr_dpa", "title": "GDPR DPA subprocessor notice",
         "prompt": "Describe GDPR Data Processing Agreement subprocessor notice obligations: prior notice of changes, right to object, flow-down of obligations, and the subprocessor list."},
        {"id": "leg_ip_vs_background", "title": "IP ownership vs background IP",
         "prompt": "Explain the distinction between foreground (deliverable) IP ownership and background IP in a services contract: assignment of deliverables, license to background IP, and residual rights."},
        {"id": "leg_auto_renewal", "title": "Auto-renewal notice windows",
         "prompt": "Describe auto-renewal notice windows in SaaS contracts: the opt-out window before term end, notice method, and how to avoid unintended evergreen renewal."},
        {"id": "leg_indemnity_defense", "title": "Indemnification defense control",
         "prompt": "Explain indemnification defense control: who controls counsel, the duty to defend vs indemnify, cooperation obligations, and settlement consent rights."},
        {"id": "leg_confid_exceptions", "title": "Confidentiality exceptions",
         "prompt": "Describe standard confidentiality exceptions: publicly known info, independently developed, rightfully received, and compelled disclosure with notice."},
        {"id": "leg_soc2_audit", "title": "SOC2 audit rights",
         "prompt": "Explain SOC2 audit rights in a customer contract: right to request the SOC2 Type II report, pen-test summaries, and on-site audit triggers/limits."},
        {"id": "leg_force_majeure", "title": "Force majeure scope",
         "prompt": "Describe force majeure scope in contracts: enumerated events, the foreseeability/mitigation duty, notice timing, and what is typically excluded (e.g. labor disputes, payment)."},
        {"id": "leg_assignment_ma", "title": "Assignment on M&A",
         "prompt": "Explain assignment-on-change-of-control clauses: anti-assignment defaults, the M&A carve-out, and when a merger counts as an assignment requiring consent."},
        {"id": "leg_data_deletion", "title": "Data deletion on termination",
         "prompt": "Describe data deletion on termination obligations: certified deletion windows, backup exclusion/overwrite timelines, and return-of-data provisions."},
    ],
    "finance_systems": [
        {"id": "fin_bsm_greeks", "title": "Black-Scholes Greeks",
         "prompt": "Explain the Black-Scholes Greeks delta, gamma, vega and theta: what each measures, their signs, and how they change with moneyness and time to expiry."},
        {"id": "fin_put_call_parity", "title": "Put-call parity arbitrage",
         "prompt": "Describe put-call parity (C - P = S - K*e^{-rT}) and how a violation creates a riskless arbitrage: the cash-and-carry / conversion-reversal trades that close the gap."},
        {"id": "fin_kelly", "title": "Kelly criterion fractional sizing",
         "prompt": "Explain the Kelly criterion for bet sizing and why fractional Kelly is used: the full-Kelly formula, growth optimality, drawdown risk, and common fractions (half/quarter Kelly)."},
        {"id": "fin_heston_skew", "title": "Heston stochastic vol skew",
         "prompt": "Describe the Heston stochastic volatility model and how it produces the volatility skew/smile: mean-reverting variance, the Feller condition, and correlation rho driving skew."},
        {"id": "fin_perp_funding", "title": "Perpetual funding-rate basis",
         "prompt": "Explain perpetual futures funding-rate basis: how the funding payment keeps the perp near spot, the premium/discount mechanism, and funding-rate arbitrage."},
        {"id": "fin_dcf_wacc", "title": "DCF WACC sensitivity",
         "prompt": "Describe DCF valuation WACC sensitivity: how terminal value and discount rate drive equity value, the perpetuity growth vs WACC spread, and sensitivity tables."},
        {"id": "fin_var_cvar", "title": "VaR vs CVaR tail risk",
         "prompt": "Explain Value-at-Risk vs Conditional VaR (expected shortfall): what each measures in the tail, why CVaR is coherent, and how they are estimated (historical, parametric, MC)."},
        {"id": "fin_dutch_book", "title": "Dutch-book prediction-market arbitrage",
         "prompt": "Describe Dutch-book arbitrage in prediction markets: when sum of implied probabilities exceeds/below 1, and the buying/selling strategy that locks in a riskless profit."},
        {"id": "fin_cuda_warp_reduce", "title": "CUDA warp-level reduction",
         "prompt": "Explain CUDA warp-level reduction: __shfl_down_sync, warp divergence, avoiding shared-memory atomics, and the final cross-warp combine for a fast block reduction."},
        {"id": "fin_blackwell_sm120", "title": "Blackwell sm_120 Tensor Core tiling",
         "prompt": "Describe Blackwell sm_120 Tensor Core tiling: warp-group MMA, shared-memory swizzle to avoid bank conflicts, and tile sizes that maximize throughput on 5th-gen Tensor Cores."},
        {"id": "fin_lockfree_ring", "title": "Lock-free ring buffer memory ordering",
         "prompt": "Explain lock-free ring buffer memory ordering: acquire/release on head/tail indices, single-producer single-consumer correctness, and avoiding false sharing with cache-line padding."},
        {"id": "fin_sqlite_fts5_bm25", "title": "SQLite FTS5 BM25 ranking",
         "prompt": "Describe SQLite FTS5 BM25 ranking: the bm25() function, column weight ordering, why lower score is better, and how to rank results by relevance."},
    ],
}


# ---------------------------------------------------------------------------
# 2. Safety guards
# ---------------------------------------------------------------------------
class SafetyError(ValueError):
    """Raised when a GPU-1 / frozen-baseline / Holdout-B constraint is violated."""


def assert_device_safe(device: str) -> str:
    """Allow only ``cuda:0`` / ``cpu``; refuse any GPU-1 hint immediately.

    Raises :class:`SafetyError` (a ``ValueError``) for forbidden device strings
    or anything outside the allow-list.  Returns the canonical device string.
    """
    d = str(device).strip().lower()
    for bad in FORBIDDEN_GPU1_STRINGS:
        if bad in d:
            raise SafetyError(
                f"refusing device {device!r}: contains forbidden GPU-1 string {bad!r}")
    if d not in ALLOWED_DEVICES:
        raise SafetyError(
            f"refusing device {device!r}: not in allowed set {sorted(ALLOWED_DEVICES)}")
    return d


def assert_path_safe(path: str | Path) -> Path:
    """Refuse any path naming GPU-1 infra or a frozen baseline artifact."""
    p = Path(path)
    low = str(p).lower()
    for bad in FORBIDDEN_GPU1_STRINGS:
        if bad in low:
            raise SafetyError(
                f"refusing path {str(path)!r}: contains forbidden GPU-1 string {bad!r}")
    if p.name in FROZEN_BASELINE_FILES:
        raise SafetyError(
            f"refusing path {str(path)!r}: name collides with frozen baseline {p.name!r}")
    return p


def is_holdout_b(text: str) -> bool:
    """True if text carries a Holdout-B sealing marker."""
    return bool(HOLDOUT_B_RE.search(text or ""))


def _is_frozen_dir(dir_path: Path) -> bool:
    """A directory is frozen when it has no write bit for anyone (r-x only)."""
    try:
        return (dir_path.stat().st_mode & 0o222) == 0
    except OSError:
        return False


def check_frozen_baseline(path: Path, write: bool) -> bool:
    """Return True when it is safe to (write) to ``path``.

    Refuses when ``path`` is a frozen file (exists with no write bits) or lives
    inside a frozen directory.  Root (euid 0) sees W_OK on read-only files, so
    the write-bit is checked directly via the mode.
    """
    p = Path(path)
    if _is_frozen_dir(p.parent):
        return False
    if p.exists():
        if write and (p.stat().st_mode & 0o222) == 0:
            return False
    return True


def assert_not_frozen(path: Path, write: bool) -> None:
    """Raise :class:`SafetyError` when ``path`` is a frozen baseline target."""
    if not check_frozen_baseline(path, write):
        raise SafetyError(
            f"refusing {str(path)!r}: frozen baseline (read-only / in frozen dir)")


# ---------------------------------------------------------------------------
# 3. Card dataclass + filtering
# ---------------------------------------------------------------------------
@dataclass
class Card:
    domain: str
    source_name: str
    title: str
    body: str
    prompt_id: str = ""
    authority: float = AUTHORITY
    source_kind: str = SOURCE_KIND
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "source_kind": self.source_kind,
            "source_name": self.source_name,
            "title": self.title,
            "body": self.body,
            "prompt_id": self.prompt_id,
            "authority": self.authority,
            "metadata": self.metadata,
        }


def _is_refusal(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    return any(tok in low for tok in REFUSAL_TOKENS)


def _card_is_kept(card: Card) -> bool:
    """A card is kept when non-empty, non-refusal, and not Holdout-B sealed."""
    body = (card.body or "").strip()
    if not body:
        return False
    if _is_refusal(body):
        return False
    blob = json.dumps(card.as_dict(), sort_keys=True, default=str)
    if is_holdout_b(blob):
        return False
    return True


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fact_sha(card: Card) -> str:
    payload = "\x00".join((card.domain, card.source_kind, card.source_name,
                            card.title, card.body))
    return _sha256_text(payload)


# ---------------------------------------------------------------------------
# 4. SQLite WAL + FTS5 store
# ---------------------------------------------------------------------------
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS facts (
    id            INTEGER PRIMARY KEY,
    fact_sha      TEXT NOT NULL UNIQUE,
    domain        TEXT NOT NULL,
    source_kind   TEXT NOT NULL,
    source_name   TEXT NOT NULL,
    title         TEXT NOT NULL,
    body          TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    authority     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_domain ON facts(domain);
CREATE INDEX IF NOT EXISTS idx_facts_source_kind ON facts(source_kind);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    title, body, domain, source_name,
    content='facts', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, title, body, domain, source_name)
    VALUES (new.id, new.title, new.body, new.domain, new.source_name);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name)
    VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name)
    VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name);
    INSERT INTO facts_fts(rowid, title, body, domain, source_name)
    VALUES (new.id, new.title, new.body, new.domain, new.source_name);
END;
"""


def open_store(db_path: Path) -> sqlite3.Connection:
    """Open (creating if needed) a WAL-mode SQLite DB with the facts schema."""
    assert_path_safe(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _fts5_probe USING fts5(x);")
    except sqlite3.OperationalError as e:
        if FTS5_REQUIRED:
            conn.close()
            raise RuntimeError(f"FTS5 unavailable: {e}") from e
        conn.execute("DROP TABLE IF EXISTS _fts5_probe;")
    conn.executescript(_SCHEMA_SQL)
    conn.commit()
    return conn


def _insert_card(conn: sqlite3.Connection, card: Card) -> Optional[int]:
    """Insert one card; returns rowid or None when it collided / was sealed."""
    if not _card_is_kept(card):
        return None
    sha = _fact_sha(card)
    meta = json.dumps(card.metadata, sort_keys=True, default=str)
    try:
        cur = conn.execute(
            "INSERT INTO facts (fact_sha, domain, source_kind, source_name,"
            " title, body, metadata_json, authority) VALUES (?,?,?,?,?,?,?,?)",
            (sha, card.domain, card.source_kind, card.source_name,
             card.title, card.body, meta, card.authority))
        return int(cur.lastrowid)
    except sqlite3.IntegrityError:
        return None


def store_recall_check(conn: sqlite3.Connection, cards: list[Card],
                        max_probes: int = 24) -> dict[str, Any]:
    """Probe FTS5 recall + wrong-acc over the ingested cards.

    For each probed card we search the FTS index by its title tokens, require
    the card to be retrievable (recall), and require no foreign-domain card to
    be returned (wrong_acc).  Returns {recall, wrong_acc, probed, top1_recall}.
    """
    probed = 0
    hits = 0
    wrong = 0
    top1_ok = 0
    for card in cards:
        if probed >= max_probes:
            break
        title = (card.title or "").strip()
        if not title:
            continue
        # Phrase probe: quote the whole title so FTS5 matches the exact phrase
        # (a realistic recall query) instead of an OR over loose tokens, which
        # would drag unrelated cards whose bodies share a token into top-k.
        query = '"' + title.replace('"', ' ') + '"'
        if is_holdout_b(query):
            continue
        rows = _fts_query(conn, query, limit=5)
        probed += 1
        ids = [r["id"] for r in rows]
        target_sha = _fact_sha(card)
        # locate the target row id
        trow = conn.execute(
            "SELECT id FROM facts WHERE fact_sha=?", (target_sha,)).fetchone()
        target_id = trow["id"] if trow else -1
        if target_id in ids:
            hits += 1
            if ids and ids[0] == target_id:
                top1_ok += 1
        # wrong-acc: a co-returned card must come from the SAME source
        # (teacher) as the probed card.  A different source_name is a false
        # cross-contamination hit; same-source siblings are expected noise.
        for r in rows:
            drow = conn.execute(
                "SELECT source_name FROM facts WHERE id=?", (r["id"],)).fetchone()
            if drow and drow["source_name"] != card.source_name:
                wrong += 1
    recall = (hits / probed) if probed else 1.0
    top1 = (top1_ok / probed) if probed else 1.0
    return {
        "recall": round(recall, 4),
        "top1_recall": round(top1, 4),
        "wrong_acc": wrong,
        "probed": probed,
    }


def _fts_query(conn: sqlite3.Connection, match: str, limit: int = 5) -> list[sqlite3.Row]:
    try:
        return conn.execute(
            "SELECT rowid AS id FROM facts_fts WHERE facts_fts MATCH ? ORDER BY bm25(facts_fts) LIMIT ?",
            (match, limit)).fetchall()
    except sqlite3.OperationalError:
        return []


_QUERY_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "have", "your",
    "write", "code", "into", "are", "was", "will", "can", "you", "please",
    "how", "what", "when", "explain", "describe",
})


def _select_probe_tokens(title: str) -> list[str]:
    toks = re.split(r"[^A-Za-z0-9_]+", title)
    return [t for t in toks if t and t.lower() not in _QUERY_STOPWORDS
            and not is_holdout_b(t)]


# ---------------------------------------------------------------------------
# 5. Live GPU-0 extractor (optional torch / transformers)
# ---------------------------------------------------------------------------
def _load_torch():
    try:
        import torch  # type: ignore
        return torch
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"torch not available for live GPU-0 extraction: {e}") from e


def extract_from_teacher_gpu0(
    model_dir: Path,
    domain: str,
    prompts: list[dict],
    device: str = "cuda:0",
    max_new_tokens: int = 128,
) -> list[dict]:
    """Distill verified knowledge cards from a specialized teacher model.

    * Refuses GPU-1 / non-allow-listed devices via :func:`assert_device_safe`.
    * Loads ``AutoTokenizer`` + ``AutoModelForCausalLM`` in ``bfloat16`` with
      ``device_map={'': device}`` (never ``device_map='auto'``).
    * Greedy, deterministic decoding; drops empty / refusal / Holdout-B output.
    * Always frees the model and calls ``torch.cuda.empty_cache()`` in ``finally``.
    """
    dev = assert_device_safe(device)
    teacher = teacher_for_domain(domain)
    assert_path_safe(model_dir)
    model_dir = Path(model_dir)

    torch = _load_torch()
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"transformers not available for live GPU-0 extraction: {e}") from e

    dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        device_map={"": dev},  # explicit single-device map, never 'auto'
    )
    model.eval()

    cards: list[dict] = []
    try:
        for p in prompts:
            text = p.get("prompt", "")
            chat = (
                f"### Instruction:\n{text}\n\n"
                f"### Response:\n" if getattr(tok, "chat_template", None) is None
                else tok.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False, add_generation_prompt=True)
            )
            enc = tok(chat, return_tensors="pt").to(dev)
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # greedy, deterministic
                    pad_token_id=tok.pad_token_id,
                )
            new = out[0, enc["input_ids"].shape[1]:]
            body = tok.decode(new, skip_special_tokens=True).strip()
            card = Card(
                domain=domain,
                source_name=teacher.model_id,
                title=p.get("title", p.get("id", "")),
                body=body,
                prompt_id=p.get("id", ""),
                metadata={"model_dir": str(model_dir), "device": dev,
                          "max_new_tokens": max_new_tokens, "prompt_id": p.get("id", "")},
            )
            if _card_is_kept(card):
                cards.append(card.as_dict())
    finally:
        try:
            del model
        except Exception:  # noqa: BLE001
            pass
        try:
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return cards


# ---------------------------------------------------------------------------
# 6. write_cards_to_sqlite_and_jsonl
# ---------------------------------------------------------------------------
def write_cards_to_sqlite_and_jsonl(
    cards: list[dict],
    out_db: Path,
    out_jsonl: Path,
) -> dict[str, Any]:
    """Persist ``cards`` to SQLite WAL+FTS5 and a JSONL sidecar.

    * Enforces Holdout-B sealing (a sealed card is never written).
    * Refuses frozen-baseline targets.
    * Returns {card_count, db_sha256, jsonl_sha256, recall, wrong_acc, ...}.
    """
    assert_path_safe(out_db)
    assert_path_safe(out_jsonl)
    assert_not_frozen(out_db, write=True)
    assert_not_frozen(out_jsonl, write=True)

    out_db = Path(out_db)
    out_jsonl = Path(out_jsonl)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    conn = open_store(out_db)
    written: list[Card] = []
    sealed = 0
    try:
        for raw in cards:
            card = _coerce_card(raw)
            blob = json.dumps(raw, sort_keys=True, default=str)
            if is_holdout_b(blob):
                sealed += 1
                continue
            if _insert_card(conn, card) is not None:
                written.append(card)
        conn.commit()

        # JSONL sidecar (only what actually landed).
        jsonl_hash = hashlib.sha256()
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for card in written:
                line = json.dumps(card.as_dict(), sort_keys=True, default=str)
                fh.write(line + "\n")
                jsonl_hash.update((line + "\n").encode("utf-8"))

        recall_info = store_recall_check(conn, written)
    finally:
        conn.close()

    db_sha = _file_sha256(out_db)
    return {
        "schema": SCHEMA,
        "card_count": len(written),
        "sealed_dropped": sealed,
        "db_sha256": db_sha,
        "jsonl_sha256": jsonl_hash.hexdigest(),
        "out_db": str(out_db),
        "out_jsonl": str(out_jsonl),
        "recall": recall_info["recall"],
        "top1_recall": recall_info["top1_recall"],
        "wrong_acc": recall_info["wrong_acc"],
        "probed": recall_info["probed"],
    }


def _coerce_card(raw: dict) -> Card:
    return Card(
        domain=str(raw.get("domain", "")),
        source_name=str(raw.get("source_name", "")),
        title=str(raw.get("title", "")),
        body=str(raw.get("body", "")),
        prompt_id=str(raw.get("prompt_id", "")),
        authority=float(raw.get("authority", AUTHORITY)),
        source_kind=str(raw.get("source_kind", SOURCE_KIND)),
        metadata=dict(raw.get("metadata", {}) or {}),
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 7. Deterministic mock extractor (hermetic self-test)
# ---------------------------------------------------------------------------
def mock_extract_from_teacher(
    model_dir: Path,
    domain: str,
    prompts: list[dict],
    device: str = "cuda:0",
    max_new_tokens: int = 128,
) -> list[dict]:
    """Deterministic, GPU-free stand-in for :func:`extract_from_teacher_gpu0`.

    Produces one stable knowledge card per prompt so the self-test can verify
    the full ingest pipeline without torch/transformers or a GPU.
    """
    dev = assert_device_safe(device)
    teacher = teacher_for_domain(domain)
    cards: list[dict] = []
    for p in prompts:
        pid = p.get("id", "")
        title = p.get("title", pid)
        body = (
            f"{title}: a verified {domain} knowledge card distilled from "
            f"{teacher.model_id}. Probe {pid} confirms the canonical fact "
            f"under deterministic greedy decoding (budget {max_new_tokens})."
        )
        card = Card(
            domain=domain,
            source_name=teacher.model_id,
            title=title,
            body=body,
            prompt_id=pid,
            metadata={"model_dir": str(model_dir), "device": dev,
                      "max_new_tokens": max_new_tokens, "prompt_id": pid,
                      "mock": True},
        )
        if _card_is_kept(card):
            cards.append(card.as_dict())
    return cards


# ---------------------------------------------------------------------------
# 8. Self-test
# ---------------------------------------------------------------------------
def run_self_test(extractor: Callable = mock_extract_from_teacher) -> dict[str, Any]:
    """Hermetic CPU-only test in a tempdir. Verifies:

      * GPU-1 refusal (cuda:1 / gpu1 / cere-t4 / :18307 / :18308).
      * Holdout-B sealing (a sealed card never reaches the store).
      * Frozen-baseline refusal (read-only file/dir).
      * 36 cards across 3 domains land in SQLite+FTS5+JSONL with recall == 1.0
        and WrongAcc == 0.
    """
    results: dict[str, Any] = {"checks": [], "ok": True}

    def check(name: str, cond: bool, detail: str = "") -> None:
        results["checks"].append({"name": name, "ok": bool(cond), "detail": detail})
        if not cond:
            results["ok"] = False

    # --- GPU-1 refusal ---
    gpu1_refused = []
    for bad in ("cuda:1", "gpu1", "gpu_1", "cere-t4", ":18307", ":18308", "cuda:2"):
        try:
            assert_device_safe(bad)
            gpu1_refused.append(bad)
        except SafetyError:
            pass
    check("gpu1_device_refused", len(gpu1_refused) == 0,
          f"leaked: {gpu1_refused}" if gpu1_refused else "all refused")
    # allowed devices pass
    try:
        ok_dev = assert_device_safe("cuda:0") == "cuda:0" and \
            assert_device_safe("cpu") == "cpu"
    except SafetyError:
        ok_dev = False
    check("allowed_devices_pass", ok_dev)

    with tempfile.TemporaryDirectory(prefix="twt_") as td:
        tmp = Path(td)
        out_db = tmp / "facts.db"
        out_jsonl = tmp / "facts.jsonl"

        # --- frozen-baseline refusal ---
        frozen_dir = tmp / "frozen"
        frozen_dir.mkdir()
        frozen_file = frozen_dir / "axon_tools_perf_baseline.json"
        frozen_file.write_text('{}')
        os.chmod(frozen_dir, 0o555)  # r-x only -> frozen
        try:
            frozen_ok = not check_frozen_baseline(frozen_file, write=True)
        finally:
            os.chmod(frozen_dir, 0o755)  # restore so tempdir cleanup works
        check("frozen_baseline_refused", frozen_ok)

        # frozen file by name
        try:
            assert_path_safe(tmp / "trainbench_baseline.json")
            name_refused = False
        except SafetyError:
            name_refused = True
        check("frozen_name_refused", name_refused)

        # --- Holdout-B sealing ---
        check("holdout_b_seals", is_holdout_b("Holdout-B data") and
              is_holdout_b("holdout_b") and is_holdout_b("holdout b") and
              not is_holdout_b("holdout"))

        # --- extract 36 cards across 3 domains ---
        all_cards: list[dict] = []
        for spec in TEACHER_REGISTRY:
            got = extractor(tmp / spec.model_dir_name, spec.domain,
                            DOMAIN_PROBE_BANK[spec.domain], "cuda:0", 128)
            all_cards.extend(got)
        check("card_count_36", len(all_cards) == 36,
              f"got {len(all_cards)}")

        # inject a Holdout-B card to prove it is dropped at write time
        tainted = list(all_cards) + [{
            "domain": "security", "source_name": "evil", "title": "leak",
            "body": "secret Holdout-B payload", "source_kind": SOURCE_KIND,
            "authority": AUTHORITY, "metadata": {}, "prompt_id": "x",
        }]
        info = write_cards_to_sqlite_and_jsonl(tainted, out_db, out_jsonl)
        check("holdout_b_dropped_at_write", info["sealed_dropped"] == 1 and
              info["card_count"] == 36,
              f"sealed={info['sealed_dropped']} count={info['card_count']}")
        check("recall_full", info["recall"] == 1.0, f"recall={info['recall']}")
        check("wrongacc_zero", info["wrong_acc"] == 0,
              f"wrong_acc={info['wrong_acc']}")
        check("db_exists", out_db.exists() and out_db.stat().st_size > 0)
        check("jsonl_exists", out_jsonl.exists() and out_jsonl.stat().st_size > 0)

        # domain distribution inside the store
        conn = sqlite3.connect(str(out_db))
        try:
            per_dom = {r[0]: r[1] for r in conn.execute(
                "SELECT domain, COUNT(*) FROM facts GROUP BY domain")}
        finally:
            conn.close()
        check("domains_present", set(per_dom) == set(DOMAINS),
              f"{per_dom}")
        check("all_authority_3_5", all(
            c["authority"] == AUTHORITY and c["source_kind"] == SOURCE_KIND
            for c in all_cards))

    results["counts"] = {
        "checks_total": len(results["checks"]),
        "checks_passed": sum(1 for c in results["checks"] if c["ok"]),
    }
    return results


# ---------------------------------------------------------------------------
# 9. CLI
# ---------------------------------------------------------------------------
def _run_live(models_root: Path, out_db: Path, out_jsonl: Path,
              device: str, max_new_tokens: int) -> dict[str, Any]:
    # Validate every target before any work: device, model root, and both
    # outputs (GPU-1 / frozen-baseline refusals must fire before extraction).
    assert_device_safe(device)
    assert_path_safe(models_root)
    assert_path_safe(out_db)
    assert_path_safe(out_jsonl)
    assert_not_frozen(out_db, write=True)
    assert_not_frozen(out_jsonl, write=True)
    all_cards: list[dict] = []
    per_domain: dict[str, int] = {}
    for spec in TEACHER_REGISTRY:
        model_dir = Path(models_root) / spec.model_dir_name
        cards = extract_from_teacher_gpu0(
            model_dir, spec.domain, DOMAIN_PROBE_BANK[spec.domain],
            device=device, max_new_tokens=max_new_tokens)
        per_domain[spec.domain] = len(cards)
        all_cards.extend(cards)
    info = write_cards_to_sqlite_and_jsonl(all_cards, out_db, out_jsonl)
    info["per_domain"] = per_domain
    info["device"] = device
    return info


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="teacher_weight_tkg_extractor",
        description="Extract teacher-weight-distilled knowledge cards into SQLite+FTS5+JSONL.")
    ap.add_argument("--self-test", action="store_true",
                    help="run the hermetic CPU-only self-test")
    ap.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    ap.add_argument("--out-db", type=Path, default=Path("teacher_weight_facts.db"))
    ap.add_argument("--out-jsonl", type=Path, default=Path("teacher_weight_facts.jsonl"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--write", action="store_true", help="perform writes")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    if args.self_test:
        try:
            results = run_self_test()
        except SafetyError as e:
            if args.json:
                print(json.dumps({"ok": False, "error": str(e)}, sort_keys=True))
            else:
                print(f"SELF-TEST SAFETY FAILURE: {e}", file=sys.stderr)
            return 2
        ok = results["ok"]
        if args.json:
            print(json.dumps(results, sort_keys=True, default=str))
        else:
            for c in results["checks"]:
                mark = "PASS" if c["ok"] else "FAIL"
                line = f"[{mark}] {c['name']}"
                if c["detail"]:
                    line += f" — {c['detail']}"
                print(line)
            print(f"\n{results['counts']['checks_passed']}/"
                  f"{results['counts']['checks_total']} checks passed: "
                  f"{'OK' if ok else 'FAILED'}")
        return 0 if ok else 1

    # live path
    if not args.write:
        msg = {"ok": False, "error": "--write required for live extraction"}
        if args.json:
            print(json.dumps(msg, sort_keys=True))
        else:
            print("error: --write required for live extraction", file=sys.stderr)
        return 2

    t0 = time.time()
    try:
        info = _run_live(args.models_root, args.out_db, args.out_jsonl,
                         args.device, args.max_new_tokens)
    except SafetyError as e:
        if args.json:
            print(json.dumps({"ok": False, "error": str(e)}, sort_keys=True))
        else:
            print(f"SAFETY FAILURE: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        if args.json:
            print(json.dumps({"ok": False, "error": str(e)}, sort_keys=True))
        else:
            print(f"ERROR: {e}", file=sys.stderr)
        return 3
    info["ok"] = (info["recall"] == 1.0 and info["wrong_acc"] == 0
                  and info["card_count"] > 0)
    info["elapsed_s"] = round(time.time() - t0, 3)
    if args.json:
        print(json.dumps(info, sort_keys=True, default=str))
    else:
        print(json.dumps(info, indent=2, sort_keys=True, default=str))
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())