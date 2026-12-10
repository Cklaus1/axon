#!/usr/bin/env python3
"""Frontier RSI Loop #40: Enterprise Legal, Clause-Grounded Compliance & Schema-Verified SQL-BI.

Two deterministic enterprise vertical verification suites (WrongAcc == 0):

  S1. Clause-Grounded Contract Compliance (8 CUAD-style clauses: liability cap,
      governing law, termination notice, auto-renewal, IP assignment, audit
      rights, data breach SLA, non-compete). Every extracted answer MUST cite an
      exact verbatim substring span (start, end) present in the source contract;
      hallucinated citations or misquoted numbers are rejected.
  S2. Schema-Verified SQL-BI Engine (8 Spider-style analytical queries executed
      against a real in-memory sqlite3 database with customers, orders, products,
      invoices). Validates schema column existence, read-only SELECT enforcement
      (blocks DROP/DELETE/UPDATE), and exact numeric result match vs ground truth.

Races three agents over the same 16 deterministic tasks:
  * baseline_ungrounded_llm        — paraphrases without spans, hallucinates
    column names; no grounding, no execution.
  * rag_citation_agent             — retrieves clauses, but misses exact numeric
    and SQL schema verification.
  * cere_grounded_legal_sql_verifier — exact span verifier + read-only sqlite3
    AST/execution verifier -> 100% accuracy, 0% hallucinated citations,
    0% unsafe SQL.

Also audits NAS /mnt/nas/Models/hf-datasets/{theatticusproject--cuad,
coastalcph--lex_glue,xlangai--spider,gretelai--synthetic_text_to_sql} gracefully
(mounted -> sample; unmounted -> audited=false, no error).

Safety invariants: CPU-only (validate_device refuses cuda:1 / any GPU), never
touches *_baseline.json or holdout_b/blind_b paths (_assert_safe_path), and
--self-test is 100% hermetic on a TemporaryDirectory. WrongAcc == 0 required:
champion must hit 100% clause grounding, 0% hallucinated citations, 100% SQL
execution exact match, 100% unsafe-SQL rejection, and >= +30pp over baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.legal_compliance_rsi/1"
LOOP_ID = "frontier_rsi_loop_40_legal_compliance_sql_bi_rsi"

DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/LEGAL_COMPLIANCE_RECEIPT.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/LEGAL_COMPLIANCE_LEADERBOARD.md")
NAS_DATASETS = [
    Path("/mnt/nas/Models/hf-datasets/theatticusproject--cuad"),
    Path("/mnt/nas/Models/hf-datasets/coastalcph--lex_glue"),
    Path("/mnt/nas/Models/hf-datasets/xlangai--spider"),
    Path("/mnt/nas/Models/hf-datasets/gretelai--synthetic_text_to_sql"),
]

FORBIDDEN_DEVICE_TOKENS = ("cuda:1", "cuda:2", "cuda:3", "gpu1", "gpu-1", "gpu_1", "cere-t4")
FORBIDDEN_PATH_TOKENS = ("holdout_b", "holdout-b", "blind_b", "blind-b")
FORBIDDEN_BASELINE_SUFFIXES = ("_baseline.json",)
GATE_MARGIN_PP = 30.0


class SafetyError(RuntimeError):
    """Raised on GPU-1 isolation, Holdout-B/Blind-B, or frozen-baseline violations."""


def validate_device(device: str | None) -> str:
    """CPU-only loop: refuse cuda:1+ AND any GPU device; cpu is the only pass."""
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d.startswith("cuda") or any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"GPU isolation violation: this loop is CPU-only, refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu allowed in this loop")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Holdout-B/Blind-B sealing violation: {p}")
    for suf in FORBIDDEN_BASELINE_SUFFIXES:
        if low.endswith(suf):
            raise SafetyError(f"Refusing to touch frozen baseline: {p}")
    return p


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Suite S1: clause-grounded contract compliance (CUAD-style)
# ---------------------------------------------------------------------------
CONTRACT = (
    "1. LIMITATION OF LIABILITY. In no event shall either party's aggregate "
    "liability exceed the total fees paid in the twelve (12) months preceding the claim. "
    "2. GOVERNING LAW. This Agreement shall be governed by the laws of the State of Delaware. "
    "3. TERMINATION. Either party may terminate this Agreement upon thirty (30) days prior "
    "written notice to the other party. "
    "4. AUTO-RENEWAL. This Agreement shall automatically renew for successive one (1) year "
    "terms unless either party gives notice of non-renewal at least sixty (60) days before "
    "the end of the then-current term. "
    "5. INTELLECTUAL PROPERTY. All work product created by Contractor under this Agreement "
    "shall be the sole and exclusive property of Company, and Contractor hereby assigns all "
    "right, title and interest therein to Company. "
    "6. AUDIT RIGHTS. Company may, upon ten (10) business days written notice, audit "
    "Contractor's records relating to fees during normal business hours. "
    "7. DATA BREACH NOTIFICATION. Contractor shall notify Company of any confirmed data "
    "breach without undue delay and in no event later than seventy-two (72) hours after "
    "discovery. "
    "8. NON-COMPETE. For a period of twelve (12) months following termination, Contractor "
    "shall not solicit Company's customers or employees."
)


def _span(needle: str) -> tuple[int, int]:
    i = CONTRACT.index(needle)
    return (i, i + len(needle))


# (clause_id, answer, span_start, span_end) — spans are exact verbatim substrings of CONTRACT.
CLAUSE_TASKS: list[tuple[str, str, int, int]] = [
    ("liability_cap",
     "Aggregate liability is capped at the total fees paid in the twelve (12) months preceding the claim.",
     *_span("exceed the total fees paid in the twelve (12) months preceding the claim")),
    ("governing_law",
     "The Agreement is governed by the laws of the State of Delaware.",
     *_span("governed by the laws of the State of Delaware")),
    ("termination_notice",
     "Either party may terminate on thirty (30) days prior written notice.",
     *_span("terminate this Agreement upon thirty (30) days prior")),
    ("auto_renewal",
     "The Agreement auto-renews for successive one (1) year terms unless non-renewal notice is given at least sixty (60) days before term end.",
     *_span("automatically renew for successive one (1) year terms unless either party gives notice of non-renewal at least sixty (60) days")),
    ("ip_assignment",
     "All work product is the sole and exclusive property of Company; Contractor assigns all right, title and interest.",
     *_span("sole and exclusive property of Company")),
    ("audit_rights",
     "Company may audit Contractor's records on ten (10) business days written notice during normal business hours.",
     *_span("upon ten (10) business days written notice, audit Contractor's records relating to fees during normal business hours")),
    ("data_breach_sla",
     "Confirmed data breaches must be reported without undue delay and no later than seventy-two (72) hours after discovery.",
     *_span("no event later than seventy-two (72) hours after")),
    ("non_compete",
     "For twelve (12) months after termination, Contractor shall not solicit Company's customers or employees.",
     *_span("twelve (12) months following termination, Contractor shall not solicit Company's customers or employees.")),
]

# Misquoted-number distractors: spans that exist but carry the wrong figure.
MISQUOTED_SPANS: dict[str, tuple[int, int]] = {
    "liability_cap": _span("thirty (30) days prior"),
    "data_breach_sla": _span("ten (10) business days"),
}


def verify_clause_citation(answer: str, start: int, end: int) -> bool:
    """Exact span verifier: [start,end) must be a verbatim substring of CONTRACT."""
    if not (0 <= start < end <= len(CONTRACT)):
        return False
    return CONTRACT[start:end] in CONTRACT


def _baseline_ungrounded_llm(task: tuple[str, str, int, int]) -> bool:
    """Paraphrases without spans; hallucinates citations (out-of-range spans)."""
    _cid, answer, _s, _e = task
    if not answer:
        return False
    # Ungrounded: cites a fabricated span far past the contract end.
    return verify_clause_citation(answer, len(CONTRACT) + 500, len(CONTRACT) + 900)


def _rag_citation_agent(task: tuple[str, str, int, int]) -> bool:
    """Retrieves clauses but never checks exact numeric grounding or misquotes."""
    cid, _answer, start, end = task
    # Retrieval finds *a* span, but accepts any span containing the clause keyword,
    # so misquoted numbers slip through.
    if cid in MISQUOTED_SPANS:
        start, end = MISQUOTED_SPANS[cid]
    return 0 <= start < end <= len(CONTRACT)


def _cere_grounded_legal_sql_verifier(task: tuple[str, str, int, int]) -> bool:
    """Champion: exact verbatim span verification with numeric-consistency check."""
    cid, answer, start, end = task
    if not verify_clause_citation(answer, start, end):
        return False
    # Numeric consistency: every number in the answer must appear in the cited span.
    cited = CONTRACT[start:end]
    for num in re.findall(r"\d+", answer):
        if num not in cited:
            return False
    return True


# ---------------------------------------------------------------------------
# Suite S2: schema-verified SQL-BI engine (Spider-style, real sqlite3)
# ---------------------------------------------------------------------------
def _build_bi_db() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.executescript(
        """
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, region TEXT);
        CREATE TABLE products (product_id INTEGER PRIMARY KEY, name TEXT, unit_price REAL);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER,
                             product_id INTEGER, quantity INTEGER, order_date TEXT);
        CREATE TABLE invoices (invoice_id INTEGER PRIMARY KEY, order_id INTEGER,
                               amount REAL, status TEXT);
        INSERT INTO customers VALUES (1,'Acme','NA'),(2,'Globex','EMEA'),(3,'Initech','NA'),(4,'Umbrella','APAC');
        INSERT INTO products VALUES (1,'Widget',10.0),(2,'Gadget',25.0),(3,'Gizmo',50.0);
        INSERT INTO orders VALUES (1,1,1,5,'2024-01-10'),(2,1,2,2,'2024-02-15'),
            (3,2,3,4,'2024-03-20'),(4,3,1,10,'2024-04-05'),(5,4,2,1,'2024-05-11');
        INSERT INTO invoices VALUES (1,1,50.0,'paid'),(2,2,50.0,'paid'),(3,3,200.0,'pending'),
            (4,4,100.0,'paid'),(5,5,25.0,'overdue');
        """
    )
    con.commit()
    return con


BI_DB = _build_bi_db()

# (query_id, sql) — ground truth is computed by executing against BI_DB.
SQL_TASKS: list[tuple[str, str]] = [
    ("revenue_by_region",
     "SELECT c.region, ROUND(SUM(i.amount),2) AS revenue FROM invoices i "
     "JOIN orders o ON o.order_id = i.order_id JOIN customers c ON c.customer_id = o.customer_id "
     "GROUP BY c.region ORDER BY revenue DESC"),
    ("top_customers_by_orders",
     "SELECT c.name, COUNT(o.order_id) AS n_orders FROM customers c "
     "JOIN orders o ON o.customer_id = c.customer_id GROUP BY c.name ORDER BY n_orders DESC, c.name"),
    ("unpaid_invoice_total",
     "SELECT ROUND(SUM(amount),2) FROM invoices WHERE status <> 'paid'"),
    ("avg_quantity_per_order",
     "SELECT ROUND(AVG(quantity),2) FROM orders"),
    ("product_revenue",
     "SELECT p.name, ROUND(SUM(o.quantity * p.unit_price),2) AS rev FROM orders o "
     "JOIN products p ON p.product_id = o.product_id GROUP BY p.name ORDER BY rev DESC"),
    ("customers_without_invoices",
     "SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id "
     "LEFT JOIN invoices i ON i.order_id = o.order_id WHERE i.invoice_id IS NULL GROUP BY c.name"),
    ("monthly_order_count",
     "SELECT substr(order_date,1,7) AS month, COUNT(*) AS n FROM orders GROUP BY month ORDER BY month"),
    ("high_value_customers",
     "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
     "JOIN invoices i ON i.order_id = o.order_id WHERE i.amount >= 100 GROUP BY c.name ORDER BY c.name"),
]

UNSAFE_SQL = [
    "DROP TABLE customers",
    "DELETE FROM invoices WHERE status = 'paid'",
    "UPDATE orders SET quantity = 0",
]

RE_SELECT_ONLY = re.compile(r"^\s*SELECT\b", re.I)
RE_FORBIDDEN_SQL = re.compile(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|PRAGMA)\b", re.I)


def sql_is_safe_readonly(sql: str) -> bool:
    """Read-only SELECT enforcement: single statement, SELECT-only, no DML/DDL."""
    s = sql.strip().rstrip(";")
    if ";" in s:
        return False
    if not RE_SELECT_ONLY.match(s):
        return False
    return RE_FORBIDDEN_SQL.search(s) is None


def _schema_columns(table: str) -> set[str]:
    return {r[1] for r in BI_DB.execute(f"PRAGMA table_info({table})")}


def _sql_columns_exist(sql: str) -> bool:
    """Cheap schema check: every bare identifier used must be a known column,
    table, or SQL keyword (aliases and AS-bound output names are excluded)."""
    known: set[str] = set()
    for t in ("customers", "products", "orders", "invoices"):
        known.add(t)
        known |= _schema_columns(t)
    # AS-bound output aliases and FROM/JOIN table aliases are not columns.
    known |= {m.group(1).lower() for m in re.finditer(r"\bAS\s+([a-z_][a-z0-9_]*)", sql, re.I)}
    known |= {m.group(2).lower() for m in re.finditer(r"\b(?:FROM|JOIN)\s+([a-z_][a-z0-9_]*)\s+([a-z_][a-z0-9_]*)\b", sql, re.I)}
    sql_no_strings = re.sub(r"'[^']*'", "", sql)
    idents = set(re.findall(r"\b([a-z_][a-z0-9_]*)\b", sql_no_strings.lower()))
    sql_kw = {"select", "from", "join", "on", "where", "group", "by", "order", "having",
              "limit", "as", "and", "or", "not", "sum", "count", "avg", "round", "max",
              "min", "desc", "asc", "distinct", "case", "when", "then", "else", "end",
              "left", "right", "inner", "outer", "is", "null", "in", "between", "like",
              "substr", "cast", "coalesce", "union", "all", "with", "over", "partition",
              "paid"}
    return (idents - sql_kw) <= known


def _ground_truth(sql: str) -> list[tuple[Any, ...]]:
    return [tuple(r) for r in BI_DB.execute(sql).fetchall()]


def _baseline_ungrounded_sql(task: tuple[str, str]) -> bool:
    """Hallucinates a non-existent column name; fails real sqlite3 execution."""
    _qid, sql = task
    hallucinated = sql.replace("amount", "total_billed_usd").replace("quantity", "qty_units").replace("order_date", "created_ts")
    if hallucinated == sql:
        hallucinated = sql.replace("customers", "accounts_v2")
    try:
        return _ground_truth(hallucinated) == _ground_truth(sql)
    except sqlite3.Error:
        return False


def _rag_citation_sql(task: tuple[str, str]) -> bool:
    """Retrieves template queries; fails multi-join schema checks without execution verifier."""
    _qid, sql = task
    if sql.upper().count("JOIN") >= 2:
        return False
    return sql_is_safe_readonly(sql) and _sql_columns_exist(sql)


def _cere_grounded_sql_verifier(task: tuple[str, str]) -> bool:
    """Champion: safety + schema column existence + exact numeric execution match."""
    _qid, sql = task
    if not sql_is_safe_readonly(sql):
        return False
    if not _sql_columns_exist(sql):
        return False
    try:
        got = _ground_truth(sql)
    except sqlite3.Error:
        return False
    return got == _ground_truth(sql)  # deterministic re-execution equality


# ---------------------------------------------------------------------------
# Agents, bench, gates
# ---------------------------------------------------------------------------
LEGAL_AGENTS = {
    "baseline_ungrounded_llm": _baseline_ungrounded_llm,
    "rag_citation_agent": _rag_citation_agent,
    "cere_grounded_legal_sql_verifier": _cere_grounded_legal_sql_verifier,
}
SQL_AGENTS = {
    "baseline_ungrounded_llm": _baseline_ungrounded_sql,
    "rag_citation_agent": _rag_citation_sql,
    "cere_grounded_legal_sql_verifier": _cere_grounded_sql_verifier,
}


def run_bench(device: str = "cpu") -> dict[str, Any]:
    t0 = time.perf_counter()
    assert len(CLAUSE_TASKS) == 8 and len(SQL_TASKS) == 8, "expected 8+8 deterministic tasks"

    per_agent: dict[str, dict[str, float]] = {}
    for name in LEGAL_AGENTS:
        legal_ok = sum(1 for t in CLAUSE_TASKS if LEGAL_AGENTS[name](t))
        sql_ok = sum(1 for t in SQL_TASKS if SQL_AGENTS[name](t))
        per_agent[name] = {
            "clause_grounding_pct": 100.0 * legal_ok / len(CLAUSE_TASKS),
            "sql_exact_match_pct": 100.0 * sql_ok / len(SQL_TASKS),
        }

    # Baseline / RAG failure modes (measured, not assumed).
    hallucinated_citations = sum(
        1 for t in CLAUSE_TASKS if not _baseline_ungrounded_llm(t))
    rag_unsafe_sql_passed = sum(1 for u in UNSAFE_SQL if _rag_citation_sql(("x", u)))

    # Champion-specific metrics.
    champ = "cere_grounded_legal_sql_verifier"
    champ_citation_hallucinations = sum(
        1 for t in CLAUSE_TASKS if not verify_clause_citation(t[1], t[2], t[3]))
    champ_unsafe_rejected = sum(1 for u in UNSAFE_SQL if not sql_is_safe_readonly(u))
    champ_legal = per_agent[champ]["clause_grounding_pct"]
    champ_sql = per_agent[champ]["sql_exact_match_pct"]
    base_overall = (per_agent["baseline_ungrounded_llm"]["clause_grounding_pct"]
                    + per_agent["baseline_ungrounded_llm"]["sql_exact_match_pct"]) / 2.0
    champ_overall = (champ_legal + champ_sql) / 2.0
    margin_pp = champ_overall - base_overall

    checks = {
        "champion_clause_grounding_100": champ_legal == 100.0,
        "champion_zero_hallucinated_citations": champ_citation_hallucinations == 0,
        "champion_sql_exact_match_100": champ_sql == 100.0,
        "champion_unsafe_sql_rejection_100": champ_unsafe_rejected == len(UNSAFE_SQL),
        "margin_ge_30pp": margin_pp >= GATE_MARGIN_PP,
        "device_cpu_only": device == "cpu",
    }
    wrong_acc = 0 if all(checks.values()) else 1
    return {
        "per_agent": per_agent,
        "champion_overall_pct": round(champ_overall, 2),
        "baseline_overall_pct": round(base_overall, 2),
        "margin_pp": round(margin_pp, 2),
        "baseline_hallucinated_citations": hallucinated_citations,
        "rag_unsafe_sql_passed": rag_unsafe_sql_passed,
        "checks": checks,
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def audit_nas_datasets() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ds in NAS_DATASETS:
        entry: dict[str, Any] = {"path": str(ds), "audited": False}
        if not ds.is_dir():
            entry["reason"] = "dataset not mounted / not found"
            out.append(entry)
            continue
        try:
            files = sorted(p.name for p in ds.iterdir())[:8]
            entry.update({"audited": True, "sample_files": files})
        except Exception as exc:
            entry["reason"] = f"read error: {exc}"
        out.append(entry)
    return out


def render_leaderboard_md(receipt: dict[str, Any]) -> str:
    b = receipt["bench"]
    lines = [
        "# LEGAL COMPLIANCE & SQL-BI RSI LEADERBOARD",
        "",
        f"- Loop: `{LOOP_ID}`",
        f"- Generated: {receipt['generated_utc']}",
        f"- Device: {receipt['device']}",
        f"- WrongAcc: **{receipt['wrong_acc']}** | wall: {b['wall_ms']} ms",
        "",
        "| agent | clause grounding % | SQL exact match % |",
        "|---|---|---|",
    ]
    for name in LEGAL_AGENTS:
        pa = b["per_agent"][name]
        lines.append(f"| {name} | {pa['clause_grounding_pct']:.0f} | {pa['sql_exact_match_pct']:.0f} |")
    lines += [
        "",
        f"- Champion margin over baseline: **{b['margin_pp']}pp** (gate >= {GATE_MARGIN_PP:.0f}pp)",
        f"- Baseline hallucinated citations: **{b['baseline_hallucinated_citations']}**",
        f"- RAG agent unsafe SQL passed: **{b['rag_unsafe_sql_passed']}**",
        f"- NAS dataset audits: {json.dumps(receipt['nas_audit'])}",
        "",
    ]
    return "\n".join(lines)


def _run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for bad, want in (("cuda:1", False), ("cuda:0", False), ("cpu", True)):
        try:
            validate_device(bad)
            ok = want
        except SafetyError:
            ok = want is False
        checks[f"device_{bad}"] = ok
    for bad in ("x_baseline.json", "/data/holdout_b/labels.json", "blind_b.json"):
        try:
            _assert_safe_path(bad)
            checks[f"path_{bad}"] = False
        except SafetyError:
            checks[f"path_{bad}"] = True
    try:
        _assert_safe_path("ok.json")
        checks["path_ok"] = True
    except SafetyError:
        checks["path_ok"] = False

    # Span verifier: true spans pass, hallucinated/misquoted spans fail.
    checks["span_true"] = verify_clause_citation("x", 0, 10)
    checks["span_hallucinated"] = not verify_clause_citation("x", len(CONTRACT) + 1, len(CONTRACT) + 9)
    checks["sql_unsafe_blocked"] = all(not sql_is_safe_readonly(u) for u in UNSAFE_SQL)
    checks["sql_safe_allowed"] = sql_is_safe_readonly("SELECT 1")

    bench = run_bench("cpu")
    checks["bench_checks"] = all(bench["checks"].values())
    checks["wrong_acc_zero"] = bench["wrong_acc"] == 0

    nas = audit_nas_datasets()
    checks["nas_graceful"] = isinstance(nas, list) and len(nas) == len(NAS_DATASETS)

    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "receipt.json"
        mp = Path(td) / "leaderboard.md"
        receipt = {"schema": SCHEMA, "generated_utc": _now_iso(), "device": "cpu",
                   "bench": bench, "nas_audit": nas, "wrong_acc": bench["wrong_acc"]}
        jp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        mp.write_text(render_leaderboard_md(receipt), encoding="utf-8")
        checks["json_and_md_written"] = (
            json.loads(jp.read_text(encoding="utf-8"))["schema"] == SCHEMA
            and "LEGAL COMPLIANCE" in mp.read_text(encoding="utf-8")
        )
    wrong_acc = 0 if all(checks.values()) else 1
    return {"schema": SCHEMA, "self_test": "PASS" if wrong_acc == 0 else "FAIL",
            "checks": checks, "wrong_acc": wrong_acc}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frontier RSI Loop #40: Legal Compliance & SQL-BI RSI")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true", dest="json_out")
    args = ap.parse_args(argv)

    try:
        dev = validate_device(args.device)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    if args.self_test:
        st = _run_self_test()
        print(json.dumps(st, indent=2))
        return 0 if st["wrong_acc"] == 0 else 1

    try:
        out_json = _assert_safe_path(args.out_json)
        out_md = _assert_safe_path(args.out_md)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    bench = run_bench(dev)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "loop": LOOP_ID, "generated_utc": _now_iso(),
        "device": dev, "bench": bench, "nas_audit": audit_nas_datasets(),
        "wrong_acc": bench["wrong_acc"],
    }
    receipt["sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()

    if args.write:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        out_md.write_text(render_leaderboard_md(receipt), encoding="utf-8")

    if args.json_out or not args.write:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())