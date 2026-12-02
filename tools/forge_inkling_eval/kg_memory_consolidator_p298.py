#!/usr/bin/env python3
"""#298 — Automated Knowledge-Graph Memory Consolidation Across Sessions.

Extracts typed architectural facts (subject, predicate, object, confidence,
evidence_count, source) from markdown / JSONL session artefacts, consolidates
duplicates, ranks by frequency x safety-priority, and emits

  * kg_memory.json            — structured KG
  * PINNED_REPO_MEMORY.md     — compact pinned memory under a strict token
                                budget (~2000 chars for 500 tokens) with a
                                deterministic SHA-256 content hash so the
                                injection is idempotent once per session.

Pure stdlib.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

DEFAULT_SOURCES = (
    "CLAUDE.md",
    "DAILY_TREND_DIGEST.md",
    "PIPELINE_HEALTH_REPORT.md",
    "fusen_routing.jsonl",
)

CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 500

# --------------------------------------------------------------------------
# patterns
# --------------------------------------------------------------------------

SAFETY_RE = re.compile(
    r"\b(?:NEVER|MUST NOT|DO NOT|FORBIDDEN|PROHIBITED|HARD\s*STOP)\b[^\n]*",
    re.IGNORECASE,
)
WINDOW_RE = re.compile(r"\b\d{2}:\d{2}\s*(?:Z|UTC)?\s*-\s*\d{2}:\d{2}\s*(?:Z|UTC)?\b")
PORT_RE = re.compile(r"(?<![\w.])(?:https?://)?[\w.\-]*:?(\d{4,5})\b")
SERVICE_PORT_RE = re.compile(
    r"\b((?:GPU\s*\d+\s+)?[\w][\w.\-]*?)\s*(?:->|→|:|@|listens? on|binds? to|on)\s*:?"
    r"(?:(?:https?://)?[\w.\-]+:)?(\d{4,5})\b",
    re.IGNORECASE,
)
PATH_RE = re.compile(r"(?<![\w/])((?:crates|tools|src|spec|examples|docs|tests)/[\w./\-]+)")
MODEL_RE = re.compile(r"\b((?:claude|gemini|gpt|llama|qwen|deepseek|cere|inkling|venus|fusen)[\w.\-]*)\b",
                      re.IGNORECASE)
ROUTE_RE = re.compile(
    r"\b(\w[\w.\- ]{0,40}?)\s*(?:->|→|routes? to|is routed to|goes to|falls? back to|handled by)\s*"
    r"([\w][\w.\-]*)",
    re.IGNORECASE,
)
KV_RE = re.compile(r"^\s*[-*]\s+\*\*(?P<k>[^*]{2,60})\*\*\s*[:\-]\s*(?P<v>.{2,200})$")
JSON_KV_RE = re.compile(r'"(?P<k>[a-z0-9_.\-]{2,48})"\s*:\s*"(?P<v>[^"\n]{2,160})"')
TABLE_ROW_RE = re.compile(r"^\s*\|(?P<cells>(?:[^|\n]+\|){2,})\s*$")

PRED_SAFETY = "safety_prohibition"
PRED_PORT = "service_port"
PRED_PATH = "repo_path"
PRED_ROUTE = "model_routing"
PRED_CONFIG = "config_fact"

PRIORITY = {
    PRED_SAFETY: 10000,
    PRED_PORT: 70,
    PRED_ROUTE: 60,
    PRED_PATH: 40,
    PRED_CONFIG: 20,
}


def _norm(text):
    return re.sub(r"\s+", " ", (text or "").strip()).strip(" .;,").rstrip(":")


def _subject_from(text, fallback="repo"):
    m = re.match(r"\s*(?:GPU\s*\d+\s+)?([\w][\w.\-]{1,40})", text)
    return _norm(m.group(1)) if m else fallback


class Fact:
    __slots__ = ("subject", "predicate", "object", "confidence", "evidence_count", "source")

    def __init__(self, subject, predicate, object_, confidence=0.5, evidence_count=1, source=""):
        self.subject = subject
        self.predicate = predicate
        self.object = object_
        self.confidence = float(confidence)
        self.evidence_count = int(evidence_count)
        self.source = source

    @property
    def key(self):
        return (self.subject.lower(), self.predicate, self.object.lower())

    def as_dict(self):
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "confidence": round(self.confidence, 3),
            "evidence_count": self.evidence_count,
            "source": self.source,
        }

    def __repr__(self):
        return "Fact(%r, %s, %r, c=%.2f, n=%d)" % (
            self.subject, self.predicate, self.object, self.confidence, self.evidence_count)


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------

def _add(store, subject, predicate, object_, source, confidence=0.5):
    subject, object_ = _norm(subject), _norm(object_)
    if not subject or not object_:
        return
    store.append(Fact(subject, predicate, object_, confidence, 1, source))


def extract_facts_from_text(text, source=""):
    """Pull typed facts out of one blob of markdown / plain text."""
    facts = []
    seen_lines = set()

    for line in text.splitlines():
        raw = line.rstrip()
        if not raw.strip() or raw.strip() in seen_lines:
            continue
        seen_lines.add(raw.strip())

        # 1) hard safety prohibitions — highest priority, keep verbatim-ish
        sm = SAFETY_RE.search(raw)
        if sm:
            clause = _norm(sm.group(0))
            window = WINDOW_RE.search(clause)
            obj = clause
            subj = _subject_from(re.sub(SAFETY_RE.pattern, "", clause, flags=re.IGNORECASE), "repo")
            if window:
                obj = "%s (%s)" % (clause, window.group(0))
            _add(facts, subj, PRED_SAFETY, obj, source, 0.95)

        # 2) service -> port
        for m in SERVICE_PORT_RE.finditer(raw):
            name, port = _norm(m.group(1)), m.group(2)
            if not name or name.lower() in ("http", "https", "the", "a"):
                continue
            if re.fullmatch(r"(?:GPU\s*\d+\s+)?[\w.\-]+", name, re.IGNORECASE) is None:
                continue
            _add(facts, name, PRED_PORT, ":%s" % port, source, 0.8)

        # 3) verified repo paths
        for m in PATH_RE.finditer(raw):
            p = m.group(1).rstrip(".,)`")
            if len(p) > 3:
                _add(facts, "repo", PRED_PATH, p, source, 0.7)

        # 4) routing rules
        for m in ROUTE_RE.finditer(raw):
            src, dst = _norm(m.group(1)), _norm(m.group(2))
            if not src or not dst or len(src) < 2:
                continue
            if " " in src and len(src.split()) > 4:
                continue
            _add(facts, src, PRED_ROUTE, dst, source, 0.65)

        # 5) bullet config facts: - **key**: value
        km = KV_RE.match(raw)
        if km:
            _add(facts, _norm(km.group("k")), PRED_CONFIG, _norm(km.group("v")), source, 0.55)

    # 6) JSON / JSONL key-value facts
    for m in JSON_KV_RE.finditer(text):
        k, v = _norm(m.group("k")), _norm(m.group("v"))
        if len(v) <= 80 and not v.startswith("{"):
            _add(facts, k, PRED_CONFIG, v, source, 0.5)

    return facts


def extract_facts_from_jsonl(text, source=""):
    """JSONL rows: explicit fact records, or routing rows, or raw KV."""
    facts = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            facts.extend(extract_facts_from_text(line, source))
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("predicate") and rec.get("subject") and rec.get("object"):
            try:
                conf = float(rec.get("confidence", 0.6))
            except (TypeError, ValueError):
                conf = 0.6
            try:
                n = int(rec.get("evidence_count", 1))
            except (TypeError, ValueError):
                n = 1
            facts.append(Fact(_norm(rec["subject"]), str(rec["predicate"]), _norm(str(rec["object"])),
                              conf, max(1, n), source))
            continue
        tier = rec.get("tier") or rec.get("route") or rec.get("model")
        target = rec.get("target") or rec.get("endpoint") or rec.get("service")
        if tier and target:
            _add(facts, _norm(str(tier)), PRED_ROUTE, _norm(str(target)), source, 0.7)
        else:
            facts.extend(extract_facts_from_text(line, source))
    return facts


def extract_from_file(path):
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        sys.stderr.write("kg: cannot read %s: %s\n" % (p, exc))
        return []
    src = str(p)
    if p.suffix in (".jsonl", ".ndjson"):
        return extract_facts_from_jsonl(text, src)
    if p.suffix == ".json":
        try:
            json.loads(text)
            return extract_facts_from_jsonl(
                "\n".join(json.dumps(x) if not isinstance(x, str) else x
                          for x in (json.loads(text) if isinstance(json.loads(text), list) else [json.loads(text)])),
                src)
        except ValueError:
            pass
    return extract_facts_from_text(text, src)


# --------------------------------------------------------------------------
# consolidation
# --------------------------------------------------------------------------

def consolidate(facts):
    """Merge duplicates: sum evidence, take max confidence, keep first source."""
    merged = {}
    for f in facts:
        cur = merged.get(f.key)
        if cur is None:
            merged[f.key] = Fact(f.subject, f.predicate, f.object, f.confidence,
                                 f.evidence_count, f.source)
        else:
            cur.evidence_count += f.evidence_count
            cur.confidence = min(0.99, max(cur.confidence, f.confidence))
            if f.source and f.source not in cur.source:
                cur.source = "%s,%s" % (cur.source, f.source)
    return list(merged.values())


def rank_key(fact):
    """frequency x safety-priority, confidence as tie-break."""
    return (
        -(PRIORITY.get(fact.predicate, 10) * (fact.evidence_count + 1) * (1.0 + fact.confidence)),
        fact.subject.lower(),
        fact.object.lower(),
    )


def rank(facts):
    return sorted(facts, key=rank_key)


def estimate_tokens(text):
    return max(1, int(round(len(text) / float(CHARS_PER_TOKEN))))


def budget_chars(max_tokens):
    return max(0, int(max_tokens) * CHARS_PER_TOKEN)


TAGS = {PRED_SAFETY: "SAFETY", PRED_PORT: "port", PRED_PATH: "path",
        PRED_ROUTE: "route", PRED_CONFIG: "cfg"}


def _fact_line(f):
    return "- [%s] %s: %s" % (TAGS.get(f.predicate, f.predicate), f.subject, f.object)


def content_hash(facts):
    """Deterministic SHA-256 over the canonical, ranked fact list."""
    payload = json.dumps([f.as_dict() for f in rank(facts)], sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _assemble(kept, title):
    body = "\n".join(_fact_line(f) for f in kept)
    digest = content_hash(kept)
    if not body:
        body = "_no facts consolidated_"
    return "# %s\n%s\n<!-- sha256:%s -->\n" % (title, body, digest), digest


def render_markdown(facts, max_tokens=DEFAULT_MAX_TOKENS, title="Pinned Repo Memory"):
    """Greedy-fill ranked facts, then verify the FINAL text fits the budget.

    Returns (markdown, kept_facts). Deterministic for a given fact set.
    """
    limit = budget_chars(max_tokens)
    kept = []
    for f in rank(facts):
        trial = kept + [f]
        md, _ = _assemble(trial, title)
        if len(md) <= limit:
            kept = trial
    md, _ = _assemble(kept, title)
    return md, kept


def build_kg(facts, max_tokens=DEFAULT_MAX_TOKENS, title="Pinned Repo Memory"):
    """Consolidate + rank + budget. Returns the full artefact dict."""
    md, kept = render_markdown(consolidate(facts), max_tokens, title)
    digest = content_hash(kept)
    return {
        "schema": "axon.kg_memory/1",
        "content_sha256": digest,
        "max_tokens": int(max_tokens),
        "token_estimate": estimate_tokens(md),
        "char_count": len(md),
        "within_budget": len(md) <= budget_chars(max_tokens),
        "fact_count": len(kept),
        "predicates": dict(sorted(collections.Counter(f.predicate for f in kept).items())),
        "facts": [f.as_dict() for f in kept],
        "markdown": md,
    }


def consolidate_sources(sources, max_tokens=DEFAULT_MAX_TOKENS, title="Pinned Repo Memory"):
    """Read every source that exists, extract, consolidate, build the KG."""
    facts = []
    read = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix in (".md", ".json", ".jsonl", ".ndjson"):
                    facts.extend(extract_from_file(child))
                    read.append(str(child))
            continue
        if p.exists():
            facts.extend(extract_from_file(p))
            read.append(str(p))
    kg = build_kg(facts, max_tokens, title)
    kg["sources_read"] = read
    kg["sources_requested"] = [str(s) for s in sources]
    kg["facts_extracted"] = len(facts)
    return kg


def write_outputs(kg, out_dir=".", fmt="both"):
    out = Path(out_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        sys.stderr.write("kg: cannot create %s: %s\n" % (out, exc))
        return {}
    written = {}
    if fmt in ("json", "both"):
        p = out / "kg_memory.json"
        payload = {k: v for k, v in kg.items() if k != "markdown"}
        p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written["json"] = str(p)
    if fmt in ("md", "both"):
        p = out / "PINNED_REPO_MEMORY.md"
        p.write_text(kg["markdown"], encoding="utf-8")
        written["md"] = str(p)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="Axon #298 KG memory consolidator")
    ap.add_argument("--sources", nargs="*", default=list(DEFAULT_SOURCES),
                    help="markdown/JSONL files or directories")
    ap.add_argument("--out-dir", default=".", help="where to write kg_memory.json / PINNED_REPO_MEMORY.md")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--format", choices=("md", "json", "both"), default="both")
    ap.add_argument("--title", default="Pinned Repo Memory")
    ap.add_argument("--print", action="store_true", help="print the rendered memory to stdout")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)

    kg = consolidate_sources(args.sources, args.max_tokens, args.title)

    if args.print or args.dry_run:
        if args.format in ("md", "both"):
            sys.stdout.write(kg["markdown"])
        if args.format == "json":
            sys.stdout.write(json.dumps({k: v for k, v in kg.items() if k != "markdown"},
                                        indent=2, sort_keys=True) + "\n")
    if not args.dry_run:
        written = write_outputs(kg, args.out_dir, args.format)
        for kind, path in sorted(written.items()):
            sys.stdout.write("wrote %s -> %s\n" % (kind, path))

    sys.stderr.write("kg: %d facts extracted, %d kept, %d tokens (budget %d), sha256:%s\n" % (
        kg["facts_extracted"], kg["fact_count"], kg["token_estimate"],
        kg["max_tokens"], kg["content_sha256"][:12]))
    return 0 if kg["within_budget"] else 1


if __name__ == "__main__":
    sys.exit(main())
