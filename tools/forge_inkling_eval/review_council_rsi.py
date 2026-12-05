#!/usr/bin/env python3
"""Review Council RSI: 3-way adversarial review of a patch -> 3 compounding RSI sinks.

Reviewers (parallel, ThreadPoolExecutor):
  neon  -> POST COUNCIL_NEON_URL     default http://127.0.0.1:18498/v1/agy/escalate
  astra -> POST COUNCIL_LOOPGATE_URL default http://127.0.0.1:3456/v1/messages
           model COUNCIL_ASTRA_MODEL (default gpt-6.2-astra), header X-Council-Reviewer: astra
  fable -> POST COUNCIL_LOOPGATE_URL model COUNCIL_FABLE_MODEL (default claude-fable-5-2),
           headers X-Council-Reviewer: fable, X-Fusen-Force-Claude: 1

Per-reviewer errors/timeouts are captured, never raised. Sinks:
  council_dpo_pairs.jsonl, axon_library_rule_candidates.jsonl, harness_policy_candidates.jsonl,
  review_council_outcomes.jsonl (durable record appended every run).
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
import urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

DEFAULT_NEON_URL = "http://127.0.0.1:18498/v1/agy/escalate"
DEFAULT_LOOPGATE_URL = "http://127.0.0.1:3456/v1/messages"
DEFAULT_ASTRA_MODEL = "gpt-6.2-astra"
DEFAULT_FABLE_MODEL = "claude-fable-5-2"
DEFAULT_TIMEOUT = 120.0
SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
LIBRARY_CATEGORIES = {"security", "compiler", "memory_safety", "architecture"}
HARNESS_CATEGORIES = {"harness", "workflow", "tooling"}
STOPWORDS = {"the","a","an","and","or","but","of","to","in","on","for","with","is","are","be","it","this","that","as","from","by","at","not","no"}

def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

def _severity_rank(sev: Any) -> int:
    return SEVERITY_RANK.get(str(sev or "").lower().strip(), 2)

def _normalize_category(cat: Any) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", str(cat or "general").lower().strip()).strip("_")
    return s or "general"

def _normalize_title(title: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(title or "").lower())).strip()

def _keywords(text: Any) -> set[str]:
    return {w for w in _normalize_title(text).split() if w and w not in STOPWORDS}

def _http_post(url: str, payload: dict, headers: dict, timeout: float) -> str:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
    try:
        body = json.loads(raw)
    except Exception:
        return raw
    if isinstance(body, dict):
        for key in ("text", "response", "message", "output", "content"):
            v = body.get(key)
            if isinstance(v, str) and v.strip():
                return v
            if isinstance(v, list):
                parts = [i["text"] for i in v if isinstance(i, dict) and isinstance(i.get("text"), str)]
                parts += [i for i in v if isinstance(i, str)]
                if parts:
                    return "\n".join(parts)
        for key in ("result", "reply", "answer"):
            v = body.get(key)
            if isinstance(v, str) and v.strip():
                return v
    return raw

def _neon_call(prompt: str, timeout: float) -> str:
    url = os.environ.get("COUNCIL_NEON_URL", DEFAULT_NEON_URL)
    bridge_timeout_s = max(10, int(timeout))
    payload: dict[str, Any] = {"prompt": prompt, "timeout_s": bridge_timeout_s}
    effort = (os.environ.get("COUNCIL_NEON_EFFORT") or "").strip().lower()
    if effort in ("low", "medium", "high", "xhigh", "max"):
        payload["effort"] = effort
    # Allow slight HTTP grace above bridge_timeout_s so the bridge returns its structured JSON cleanly.
    return _http_post(url, payload, {"X-Council-Reviewer": "neon"}, float(bridge_timeout_s) + 20.0)

def _load_loopgate_auth_headers() -> dict[str, str]:
    """Auth headers for the Loopgate /v1/messages caller. Never log the token.

    ANTHROPIC_API_KEY wins; otherwise COUNCIL_BEARER_TOKEN (OAuth); otherwise {}.
    """
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return {"x-api-key": key}
    tok = os.environ.get("COUNCIL_BEARER_TOKEN")
    if tok:
        return {"Authorization": f"Bearer {tok}", "anthropic-beta": "oauth-2025-04-20"}
    return {}

def _omp_cli_call(model: str, prompt: str, timeout: float) -> str:
    omp_bin = os.environ.get("COUNCIL_OMP_BIN") or shutil.which("omp")
    if not omp_bin:
        raise RuntimeError("omp CLI not found")
    proc = subprocess.run([omp_bin, "-p", "--no-tools", "--mode", "json", "--model", model, prompt],
                          capture_output=True, text=True, timeout=timeout, check=True)
    for line in reversed(proc.stdout.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        message = event.get("message")
        if isinstance(message, dict) and message.get("role") == "assistant":
            text = "".join(block["text"] for block in message.get("content", [])
                           if isinstance(block, dict) and block.get("type") == "text"
                           and isinstance(block.get("text"), str))
            if text:
                return text
            break
    return proc.stdout.strip()

def _claude_cli_call(model: str, prompt: str, timeout: float) -> str:
    claude_bin = os.environ.get("COUNCIL_CLAUDE_BIN") or shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("claude CLI not found")
    base_url = os.environ.get("COUNCIL_LOOPGATE_URL", DEFAULT_LOOPGATE_URL).removesuffix("/v1/messages").rstrip("/")
    env = {**os.environ, "ANTHROPIC_BASE_URL": base_url}
    proc = subprocess.run([claude_bin, "-p", "--model", model, "--no-session-persistence",
                           "--tools", "", "--output-format", "json", prompt],
                          env=env, capture_output=True, text=True, timeout=timeout, check=True)
    data = json.loads(proc.stdout)
    if isinstance(data, dict) and "result" in data:
        return str(data["result"])
    return proc.stdout.strip()

def _loopgate_call(reviewer: str, model_env: str, default_model: str, extra: dict, prompt: str, timeout: float) -> str:
    url = os.environ.get("COUNCIL_LOOPGATE_URL", DEFAULT_LOOPGATE_URL)
    model = os.environ.get(model_env, default_model)
    auth = _load_loopgate_auth_headers()
    if (not auth and os.environ.get("COUNCIL_USE_OMP_CLI", "1") != "0"
            and (os.environ.get("COUNCIL_OMP_BIN") or shutil.which("omp"))):
        return _omp_cli_call(model, prompt, timeout)
    if (not auth and os.environ.get("COUNCIL_USE_CLAUDE_CLI", "1") != "0"
            and (os.environ.get("COUNCIL_CLAUDE_BIN") or shutil.which("claude"))):
        return _claude_cli_call(model, prompt, timeout)
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 2048}
    headers = {"X-Council-Reviewer": reviewer, "anthropic-version": "2023-06-01",
               **auth, **extra}
    return _http_post(url, payload, headers, timeout)

def _astra_call(prompt: str, timeout: float) -> str:
    return _loopgate_call("astra", "COUNCIL_ASTRA_MODEL", DEFAULT_ASTRA_MODEL, {}, prompt, timeout)

def _fable_call(prompt: str, timeout: float) -> str:
    return _loopgate_call("fable", "COUNCIL_FABLE_MODEL", DEFAULT_FABLE_MODEL,
                          {"X-Fusen-Force-Claude": "1"}, prompt, timeout)

def default_live_callers(timeout_s: float = DEFAULT_TIMEOUT) -> dict[str, Callable[[str], str]]:
    return {"neon": lambda p: _neon_call(p, timeout_s),
            "astra": lambda p: _astra_call(p, timeout_s),
            "fable": lambda p: _fable_call(p, timeout_s)}

def default_mock_callers() -> dict[str, Callable[[str], str]]:
    return {
        "neon": lambda p: json.dumps({"findings": [
            {"title": "Fallback path swallows verifier timeout", "category": "compiler",
             "severity": "high", "description": "Empty except hides real failure."},
            {"title": "Library rule stub missing preconditions", "category": "architecture",
             "severity": "medium", "description": "Missing precondition check."},
        ]}),
        "astra": lambda p: json.dumps({"findings": [
            {"title": "Fallback path swallows verifier timeout", "category": "compiler",
             "severity": "high", "description": "Swallow-and-continue."},
            {"title": "Harness policy examples too narrow", "category": "harness",
             "severity": "medium", "description": "One example per category."},
        ]}),
        "fable": lambda p: ("- [compiler] Fallback path swallows verifier timeout\n"
                            "- [harness] Harness policy examples too narrow\n"
                            "- [memory_safety] Missing bounds check in sink append"),
    }

def _run_one_reviewer(name, prompt, callers, timeout):
    t0 = time.monotonic()

    def _latency():
        return round((time.monotonic() - t0) * 1000.0, 1)

    call = callers.get(name)
    if call is None:
        return {"reviewer": name, "status": "error", "error": "no_caller", "text": "", "findings": [],
                "latency_ms": _latency()}
    try:
        text = call(prompt)
        if not isinstance(text, str):
            text = json.dumps(text)
        return {"reviewer": name, "status": "ok", "text": text,
                "findings": parse_reviewer_findings(text), "error": None,
                "latency_ms": _latency()}
    except Exception as exc:
        return {"reviewer": name, "status": "error", "error": str(exc), "text": "", "findings": [],
                "latency_ms": _latency()}

def run_council(topic, patch_before, patch_after, tests_passed, callers=None, timeout=DEFAULT_TIMEOUT, timeout_s=None):
    timeout_s = float(timeout if timeout_s is None else timeout_s)
    callers = callers if callers is not None else default_mock_callers()
    prompt = ("You are a review council reviewer. Critique the patch below for correctness, security, "
              "compiler/memory-safety, and harness/workflow. Respond ONLY with JSON: "
              '{"findings": [{"title": "...", "category": "security|compiler|memory_safety|architecture|harness|workflow|tooling", '
              '"severity": "info|low|medium|high|critical", "description": "..."}]}\n'
              f"Topic: {topic}\nPatch before: {patch_before}\nPatch after: {patch_after}\nTests passed: {tests_passed}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {n: pool.submit(_run_one_reviewer, n, prompt, callers, timeout_s) for n in ("neon", "astra", "fable")}
        results = [futs[n].result() for n in ("neon", "astra", "fable")]
    return {"topic": topic, "patch_before": patch_before, "patch_after": patch_after,
            "tests_passed": bool(tests_passed), "timestamp": _utc_now(), "critiques": results}

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_TAG_RE = re.compile(r"^\[([a-z0-9_]+)\]\s*(.*)$", re.IGNORECASE)

def _fallback_severity(text):
    low = text.lower()
    for sev in ("critical", "high", "medium", "low"):
        if sev in low:
            return sev
    return "medium"

def _normalize_finding_items(items: list[Any]) -> list[dict[str, str]]:
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("headline") or "").strip()
        if not title:
            continue
        out.append({"title": title,
                    "category": _normalize_category(item.get("category")),
                    "severity": str(item.get("severity") or "medium").lower().strip() or "medium",
                    "description": str(item.get("description") or item.get("detail") or "").strip()})
    return out

def _salvage_truncated_findings_json(text: str) -> list[dict[str, str]]:
    """Recover complete finding objects from a truncated `{"findings": [{...}, ...` stream."""
    m = re.search(r'"findings"\s*:\s*\[', text)
    if not m:
        return []
    dec = json.JSONDecoder()
    idx = m.end()
    n = len(text)
    raw_items: list[Any] = []
    while idx < n:
        while idx < n and text[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or text[idx] == "]":
            break
        if text[idx] != "{":
            break
        try:
            obj, end = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            raw_items.append(obj)
        idx = end
    return _normalize_finding_items(raw_items)

def parse_reviewer_findings(text):
    if not text:
        return []
    candidates = [text.strip()]
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            body = json.loads(cand)
        except Exception:
            continue
        items = body.get("findings") if isinstance(body, dict) else (body if isinstance(body, list) else None)
        if isinstance(items, list):
            out = _normalize_finding_items(items)
            if out:
                return out
    salvaged = _salvage_truncated_findings_json(text)
    if salvaged:
        return salvaged
    findings = []
    for line in text.splitlines():
        m = _BULLET_RE.match(line)
        if not m:
            continue
        bullet = m.group(1).strip()
        if len(bullet) < 4:
            continue
        category = "general"
        tag = _TAG_RE.match(bullet)
        if tag:
            category = _normalize_category(tag.group(1))
            bullet = tag.group(2).strip()
        if len(bullet) < 4:
            continue
        findings.append({"title": bullet[:80], "category": category,
                         "severity": _fallback_severity(bullet), "description": bullet})
    return findings

def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

_SUFFIXES = ("tion", "ment", "ness", "able", "ible", "ing", "ed", "es", "s")

def _stem(word: str) -> str:
    """Lightweight stemmer: strip common suffixes, keeping a sane minimum length."""
    w = word
    for suf in _SUFFIXES:
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w if len(w) >= 3 else word

def _stemmed_keywords(text: Any) -> set[str]:
    return {_stem(w) for w in _keywords(text)}

def _cluster_findings(flat):
    """Group findings: title-keyword Jaccard >= 0.4, or same normalized category plus
    description-keyword overlap (stemmed) so paraphrases from different reviewers merge."""
    clusters = []
    for item in flat:
        kw = _keywords(f"{item.get('title','')} {item.get('category','')}")
        cat = _normalize_category(item.get("category"))
        desc_kw = _stemmed_keywords(item.get("description", ""))
        for cl in clusters:
            if _jaccard(kw, cl["_kw"]) >= 0.4:
                cl["items"].append(item)
                cl["_kw"] |= kw
                break
            if cat == cl["_cat"] and desc_kw and cl["_desc_kw"] and (desc_kw & cl["_desc_kw"]):
                cl["items"].append(item)
                cl["_kw"] |= kw
                cl["_desc_kw"] |= desc_kw
                break
        else:
            clusters.append({"items": [item], "_kw": set(kw), "_cat": cat, "_desc_kw": set(desc_kw)})
    return clusters

def synthesize_council_consensus(critiques):
    """Cluster findings by normalized title/category keywords; agreement_count = distinct reviewers.

    Sorted by (agreement_count desc, severity_rank desc).
    """
    flat = []
    for crit in critiques or []:
        reviewer = crit.get("reviewer") or "unknown"
        for finding in crit.get("findings") or []:
            flat.append({**finding, "reviewer": reviewer})
    clusters = _cluster_findings(flat)
    out = []
    for cl in clusters:
        items = cl["items"]
        reviewers = sorted({it["reviewer"] for it in items})
        max_rank = max(_severity_rank(it.get("severity")) for it in items)
        sev = next(s for s, r in SEVERITY_RANK.items() if r == max_rank)
        cats = [it.get("category", "general") for it in items]
        titles = [it.get("title", "") for it in items]
        out.append({"title": max(set(titles), key=titles.count),
                    "category": max(set(cats), key=cats.count),
                    "agreement_count": len(reviewers), "severity": sev,
                    "severity_rank": max_rank, "reviewers": reviewers,
                    "finding_count": len(items), "findings": items})
    out.sort(key=lambda c: (-c["agreement_count"], -c["severity_rank"]))
    return out

def _axon_check_stub(title, category, severity):
    safe = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60] or "rule"
    return (f"// generated_axon_check_stub (review_council_3way, severity={severity}, category={category})\n"
            f"fn check_{safe}(target: Target) -> Result<(), Error> {{\n"
            f"    // TODO: implement preconditions for: {title}\n"
            f"    Ok(())\n}}\n")

def _append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

def route_council_to_rsi_sinks(record, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    consensus = record.get("consensus")
    if consensus is None:
        consensus = synthesize_council_consensus(record.get("critiques") or [])
    result = {"sinks": {}, "consensus": consensus}
    ts = _utc_now()
    # Sink 1: DPO pairs — only when tests_passed is True and the patch actually changed.
    dpo_path = out / "council_dpo_pairs.jsonl"
    tests_passed = record.get("tests_passed") is True
    before, after = record.get("patch_before"), record.get("patch_after")
    dpo_written = False
    if tests_passed and before is not None and after is not None and before != after:
        _append_jsonl(dpo_path, [{"verified": True, "split": "train", "source": "review_council_3way",
                                  "chosen": after, "rejected": before,
                                  "consensus_titles": [c["title"] for c in consensus], "timestamp": ts}])
        dpo_written = True
    result["sinks"]["council_dpo_pairs"] = {"path": str(dpo_path), "written": dpo_written}
    # Sink 2: axon library rule candidates.
    rule_rows = []
    for c in consensus:
        cat = c.get("category", "general")
        if cat not in LIBRARY_CATEGORIES:
            continue
        if c.get("agreement_count", 0) >= 2 or c.get("severity") == "critical":
            rule_rows.append({"rule_id": "rule_" + re.sub(r"[^a-z0-9]+", "_", c["title"].lower()).strip("_")[:60],
                              "title": c["title"], "category": cat, "severity": c.get("severity"),
                              "agreement_count": c.get("agreement_count"), "reviewers": c.get("reviewers"),
                              "generated_axon_check_stub": _axon_check_stub(c["title"], cat, c.get("severity", "medium")),
                              "status": "candidate", "source": "review_council_3way", "timestamp": ts})
    rule_path = out / "axon_library_rule_candidates.jsonl"
    _append_jsonl(rule_path, rule_rows)
    result["sinks"]["axon_library_rule_candidates"] = {"path": str(rule_path), "written": len(rule_rows)}
    # Sink 3: harness policy candidates -> #474 PromptPolicyAutoresearch.
    harness_rows = [{"title": c["title"], "category": c.get("category"), "severity": c.get("severity"),
                     "agreement_count": c.get("agreement_count"), "reviewers": c.get("reviewers"),
                     "source": "#474 PromptPolicyAutoresearch", "status": "candidate", "timestamp": ts}
                    for c in consensus if c.get("category", "general") in HARNESS_CATEGORIES]
    harness_path = out / "harness_policy_candidates.jsonl"
    _append_jsonl(harness_path, harness_rows)
    result["sinks"]["harness_policy_candidates"] = {"path": str(harness_path), "written": len(harness_rows)}
    # Durable council record.
    outcome = {"timestamp": ts, "topic": record.get("topic"), "tests_passed": tests_passed,
               "patch_before": before, "patch_after": after,
               "reviewers": [{"reviewer": r.get("reviewer"), "status": r.get("status"),
                              "finding_count": len(r.get("findings") or []), "error": r.get("error")}
                             for r in (record.get("critiques") or [])],
               "consensus": [{"title": c["title"], "category": c["category"],
                              "agreement_count": c["agreement_count"], "severity": c["severity"]} for c in consensus],
               "sinks_written": {n: v["written"] for n, v in result["sinks"].items()}}
    outcome_path = out / "review_council_outcomes.jsonl"
    _append_jsonl(outcome_path, [outcome])
    result["sinks"]["review_council_outcomes"] = {"path": str(outcome_path), "written": 1}
    return result

DEFAULT_COUNCIL_DIR = Path("/var/lib/axon-forge/council")
DEFAULT_COUNCIL_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/council_dpo_pairs.jsonl")
HIGH_SIGNAL_SEVERITIES = frozenset({"critical", "high"})


def _dpo_content_digest(chosen: str, rejected: str) -> str:
    return hashlib.sha256(f"{chosen.strip()}\0{rejected.strip()}".encode("utf-8")).hexdigest()[:24]


def _finding_to_dpo_pair(
    finding: dict[str, Any],
    *,
    topic: str,
    source_file: str,
    reviewer: str,
    ts: str,
) -> dict[str, Any] | None:
    """Convert a high-signal critical/high red-team finding into a clean DPO preference pair."""
    sev = str(finding.get("severity") or "").lower().strip()
    if sev not in HIGH_SIGNAL_SEVERITIES:
        return None
    title = str(finding.get("title") or finding.get("headline") or "").strip()
    desc = str(finding.get("description") or finding.get("detail") or "").strip()
    if not title or len(desc) < 40:
        return None
    cat = _normalize_category(finding.get("category"))
    section = str(finding.get("section") or "").strip()
    loc = f" ({section})" if section else ""
    # Split description into problem vs fix if an explicit remediation clause exists
    fix_match = re.search(r"(?:^|\.\s+)(Fix:|Remediation:|Mitigation:|Before signing|The host must|Must\s)", desc)
    if fix_match and fix_match.start() >= 25:
        problem = desc[:fix_match.start()].strip()
        remediation = desc[fix_match.start():].lstrip(". ").strip()
    else:
        problem = f"Ship {topic}{loc} without addressing [{cat}/{sev}]: {title}"
        remediation = desc
    prompt = f"Review council red-team finding ({topic}{loc}, category={cat}, severity={sev}): {title}. Provide the hardened design/fix."
    rejected = f"Unpatched design ({topic}{loc}): {problem[:1200]}"
    chosen = f"Hardened design for [{cat}/{sev}] {title}: {remediation[:1600]}"
    if chosen.strip() == rejected.strip():
        return None
    dedup_id = hashlib.sha256(f"{topic}|{_normalize_title(title)}|{cat}".encode("utf-8")).hexdigest()[:20]
    return {
        "verified": True,
        "wrong_accepted": False,
        "split": "train",
        "source": "review_council_redteam",
        "dedup_id": f"council-rt-{dedup_id}",
        "topic": topic,
        "reviewer": reviewer,
        "category": cat,
        "severity": sev,
        "title": title,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "source_file": source_file,
        "timestamp": ts,
    }


def _extract_findings_from_json_doc(doc: Any) -> list[tuple[str, dict[str, Any]]]:
    """Return list of `(reviewer, finding)` tuples from any council/redteam JSON artifact."""
    extracted: list[tuple[str, dict[str, Any]]] = []
    if not isinstance(doc, dict):
        return extracted
    # Pattern 1: {"reviewer": "...", "findings": [...], "text": "..."} or {"pass": "...", "findings": [...]}
    if isinstance(doc.get("findings"), list):
        rev = str(doc.get("reviewer") or doc.get("pass") or "council")
        items = _normalize_finding_items(doc["findings"])
        if not items and isinstance(doc.get("text"), str) and doc["text"].strip():
            items = parse_reviewer_findings(doc["text"])
        for f in items:
            extracted.append((rev, f))
    elif isinstance(doc.get("text"), str) and doc.get("reviewer"):
        rev = str(doc.get("reviewer"))
        for f in parse_reviewer_findings(doc["text"]):
            extracted.append((rev, f))
    # Pattern 2: {"critiques": [{"reviewer": ..., "findings": [...]}, ...]}
    if isinstance(doc.get("critiques"), list):
        for crit in doc["critiques"]:
            if isinstance(crit, dict):
                extracted.extend(_extract_findings_from_json_doc(crit))
    # Pattern 3: {"astra": {...}, "neon": {...}, "fable": {...}} (combined.json)
    for k in ("neon", "astra", "fable"):
        sub = doc.get(k)
        if isinstance(sub, dict):
            extracted.extend(_extract_findings_from_json_doc(sub))
    return extracted


def ingest_council_dir_to_dpo(
    council_dir: Path | str = DEFAULT_COUNCIL_DIR,
    out_path: Path | str = DEFAULT_COUNCIL_DPO_OUT,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan `council_dir` (`review_council_outcomes.jsonl`, nested `council_dpo_pairs.jsonl`,
    and `*.json` red-team/council outputs) and append deduplicated high-signal preference
    pairs into `out_path` (`council_dpo_pairs.jsonl`).
    """
    cdir = Path(council_dir)
    out = Path(out_path)
    out_resolved = out.resolve() if out.exists() else out
    seen_digests: set[str] = set()
    seen_dedup_ids: set[str] = set()
    existing_count = 0
    if out.is_file():
        try:
            for ln in out.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                existing_count += 1
                ch, rj = str(row.get("chosen") or ""), str(row.get("rejected") or "")
                if ch and rj:
                    seen_digests.add(_dpo_content_digest(ch, rj))
                did = str(row.get("dedup_id") or "").strip()
                if did:
                    seen_dedup_ids.add(did)
        except OSError:
            pass

    if not cdir.is_dir():
        return {
            "ok": True,
            "council_dir": str(cdir),
            "out_path": str(out),
            "files_scanned": 0,
            "existing_count": existing_count,
            "appended": 0,
            "total_count": existing_count,
            "reason": "council_dir_missing",
        }

    new_rows: list[dict[str, Any]] = []
    files_scanned = 0

    def _try_add(row: dict[str, Any]) -> None:
        ch = str(row.get("chosen") or "").strip()
        rj = str(row.get("rejected") or "").strip()
        if not ch or not rj or ch == rj or row.get("verified") is not True:
            return
        dig = _dpo_content_digest(ch, rj)
        did = str(row.get("dedup_id") or "").strip()
        if dig in seen_digests or (did and did in seen_dedup_ids):
            return
        seen_digests.add(dig)
        if did:
            seen_dedup_ids.add(did)
        new_rows.append(row)

    # 1. Nested council_dpo_pairs.jsonl
    for fp in sorted(cdir.rglob("council_dpo_pairs.jsonl")):
        if fp.resolve() == out_resolved:
            continue
        files_scanned += 1
        try:
            for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    _try_add(row)
        except OSError:
            continue

    # 2. Nested review_council_outcomes.jsonl
    for fp in sorted(cdir.rglob("review_council_outcomes.jsonl")):
        files_scanned += 1
        rel = str(fp.relative_to(cdir))
        try:
            for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                before, after = row.get("patch_before"), row.get("patch_after")
                if row.get("tests_passed") is True and before and after and str(before).strip() != str(after).strip():
                    titles = [c.get("title") for c in (row.get("consensus") or []) if isinstance(c, dict) and c.get("title")]
                    _try_add({
                        "verified": True,
                        "wrong_accepted": False,
                        "split": "train",
                        "source": "review_council_outcome",
                        "topic": str(row.get("topic") or rel),
                        "chosen": str(after),
                        "rejected": str(before),
                        "consensus_titles": titles,
                        "source_file": rel,
                        "timestamp": str(row.get("timestamp") or _utc_now()),
                    })
        except OSError:
            continue

    # 3. Nested *.json council/red-team output files
    for fp in sorted(cdir.rglob("*.json")):
        if fp.name in ("summary.json", "live_3challenge_comparison.json"):
            continue
        files_scanned += 1
        rel = str(fp.relative_to(cdir))
        try:
            doc = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        try:
            mtime_ts = dt.datetime.fromtimestamp(fp.stat().st_mtime, tz=dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        except OSError:
            mtime_ts = _utc_now()
        # Direct patch_before/patch_after in result JSON
        before, after = doc.get("patch_before"), doc.get("patch_after")
        if doc.get("tests_passed") is True and before and after and str(before).strip() != str(after).strip():
            _try_add({
                "verified": True,
                "wrong_accepted": False,
                "split": "train",
                "source": "review_council_result",
                "topic": str(doc.get("topic") or rel),
                "chosen": str(after),
                "rejected": str(before),
                "source_file": rel,
                "timestamp": str(doc.get("timestamp") or mtime_ts),
            })
        # High-signal red-team findings -> DPO pairs
        topic = str(doc.get("topic") or doc.get("pass") or fp.parent.name or fp.stem)
        for rev, finding in _extract_findings_from_json_doc(doc):
            pair = _finding_to_dpo_pair(finding, topic=topic, source_file=rel, reviewer=rev, ts=mtime_ts)
            if pair is not None:
                _try_add(pair)

    if new_rows and not dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        _append_jsonl(out, new_rows)
    return {
        "ok": True,
        "council_dir": str(cdir),
        "out_path": str(out),
        "files_scanned": files_scanned,
        "existing_count": existing_count,
        "appended": len(new_rows) if not dry_run else 0,
        "would_append": len(new_rows),
        "total_count": existing_count + (len(new_rows) if not dry_run else 0),
        "dry_run": dry_run,
    }


def _self_test():
    with tempfile.TemporaryDirectory() as tmp:
        record = {"topic": "self-test", "patch_before": "before:swallow", "patch_after": "after:propagate",
                  "tests_passed": True, "critiques": [
            {"reviewer": "neon", "status": "ok", "findings": [
                {"title": "Fallback path swallows verifier timeout", "category": "compiler", "severity": "high", "description": "x"},
                {"title": "Bounds check missing in sink append", "category": "memory_safety", "severity": "critical", "description": "y"}]},
            {"reviewer": "astra", "status": "ok", "findings": [
                {"title": "Fallback path swallows verifier timeout", "category": "compiler", "severity": "high", "description": "x"}]},
            {"reviewer": "fable", "status": "error", "error": "timeout", "findings": []}]}
        result = route_council_to_rsi_sinks(record, tmp)
        assert result["sinks"]["council_dpo_pairs"]["written"] is True
        assert result["sinks"]["axon_library_rule_candidates"]["written"] >= 1
        assert result["sinks"]["review_council_outcomes"]["written"] == 1
        rows = (Path(tmp) / "review_council_outcomes.jsonl").read_text().strip().splitlines()
        assert len(rows) == 1
        # Also verify council_dir ingestion + deduplication
        rt_dir = Path(tmp) / "redteam"
        rt_dir.mkdir()
        (rt_dir / "neon.json").write_text(json.dumps({
            "pass": "p1",
            "findings": [{
                "title": "Signing key inside untrusted worker enables forgery",
                "category": "security",
                "severity": "critical",
                "description": "Worker executes untrusted tactics with signing key reachable. Fix: move signing key out of worker into host.",
            }],
        }), encoding="utf-8")
        out_dpo = Path(tmp) / "merged_council_dpo.jsonl"
        ing1 = ingest_council_dir_to_dpo(tmp, out_dpo)
        assert ing1["appended"] >= 2, ing1
        ing2 = ingest_council_dir_to_dpo(tmp, out_dpo)
        assert ing2["appended"] == 0, ing2
        print("self-test PASS: 3 sinks written, council record appended, council_dir ingest + dedup verified")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="3-way review council -> 3 compounding RSI sinks")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ingest-council-dir", type=Path, default=None,
                    help="Scan a council output dir and append deduplicated DPO pairs to --out-dpo")
    ap.add_argument("--out-dpo", type=Path, default=DEFAULT_COUNCIL_DPO_OUT,
                    help="Destination JSONL for --ingest-council-dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--topic", default="review council topic")
    ap.add_argument("--patch-before", default="before")
    ap.add_argument("--patch-after", default="after")
    ap.add_argument("--tests-passed", action="store_true")
    ap.add_argument("--out-dir", default="review_council_out")
    ap.add_argument("--live", action="store_true", help="Call live reviewers (default: deterministic mock)")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                    help="Per-reviewer HTTP timeout in seconds (default: 120.0)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.ingest_council_dir is not None:
        res = ingest_council_dir_to_dpo(args.ingest_council_dir, args.out_dpo, dry_run=args.dry_run)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("ok") else 1
    callers = default_live_callers(args.timeout) if args.live else default_mock_callers()
    record = run_council(args.topic, args.patch_before, args.patch_after, args.tests_passed,
                         callers=callers, timeout_s=args.timeout)
    result = route_council_to_rsi_sinks(record, args.out_dir)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        ok = sum(1 for r in record["critiques"] if r["status"] == "ok")
        print(f"council complete: {len(record['critiques'])} reviewers, {ok} ok, {len(result['consensus'])} consensus clusters")
        for name, v in result["sinks"].items():
            print(f"  {name}: {v}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
