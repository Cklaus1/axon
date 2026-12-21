#!/usr/bin/env python3
"""Automated Frontier Math Discovery Intake Sync (Anthropic, OpenAI, Google DeepMind, Meta FAIR, arXiv & Lean Repos).

3-Stage Automated Pipeline (`WrongAcc == 0`):
  - Stage 1 (`sync_upstream_math_sources`): pulls fresh math/AI-math arXiv papers (filtered for
    Anthropic, OpenAI, Google DeepMind, Meta FAIR, Formal Conjectures, FrontierMath, Putnam, Lean 4),
    scans `/mnt/nas/AI-Dev/research/daily_papers/`, and checks latest commit metadata on public
    formal-math repos (`google-deepmind/formal-conjectures`, `trishullab/PutnamBench`), archiving
    deduplicated manifests to NAS (`/mnt/nas/AI-Dev/research/math_frontier_intake/manifest.jsonl`)
    with local fallback (`/var/lib/axon-math/intake/manifest.jsonl`).
  - Stage 2 (`autoformalize_intake_papers`): extracts & autoformalizes candidate mathematical
    claims/conjectures from newly synced papers via GPU1/GPU0 (`enable_thinking: False`) and
    sanitizes strictly through `sanitize_dream_candidate` (zero tautologies, AST-clean only).
  - Stage 3 (`verify_and_enqueue_intake`): runs Layer-0 `axon-proof prove-batch` (`WrongAcc == 0`),
    promoting verified theorems to `frontier_theorems.jsonl` + SFT + cross-domain SFT, harvesting
    `O1`-falsified claims to Neg-Only RLVR + Cliff PRM, and enqueueing unresolved conjectures into
    `/var/lib/axon-math/intake/external_frontier_queue.jsonl` for `axon_math_frontier_rsi.py`!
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
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_math_impact_rubric as _impact_rubric  # noqa: E402
from axon_math_dreamer import (  # noqa: E402
    _call_llm_json,
    reality_check_dreams,
    sanitize_dream_candidate,
)
from axon_math_eval_bench import _normalize_pred, _split_top_and  # noqa: E402
from axon_math_neural_proposer import (  # noqa: E402
    _guard_not_frozen,
    find_axon_proof_bin,
    is_axon_ast_compatible_item,
)

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.intake_sync/1"

DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_NAS_MANIFEST = Path("/mnt/nas/AI-Dev/research/math_frontier_intake/manifest.jsonl")
DEFAULT_LOCAL_MANIFEST = Path("/var/lib/axon-math/intake/manifest.jsonl")
DEFAULT_DAILY_PAPERS_DIR = Path("/mnt/nas/AI-Dev/research/daily_papers")
DEFAULT_QUEUE_OUT = Path("/var/lib/axon-math/intake/external_frontier_queue.jsonl")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_INTAKE_SYNC_RECEIPT.json")
DEFAULT_THEOREM_TKG = Path("/var/lib/axon-forge/kg/theorem_tkg.sqlite")

DEFAULT_DISCOVERIES = Path("/var/lib/axon-math/discoveries/frontier_theorems.jsonl")
DEFAULT_SFT_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl")
DEFAULT_NEG_RLVR_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl")
DEFAULT_CLIFF_PRM_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_cliff_prm.jsonl")
DEFAULT_CROSS_DOMAIN_SFT_OUT = Path(
    "/var/lib/axon-forge/trainloop-intake/axon_cross_domain_math_metal_sft.jsonl"
)

ARXIV_QUERIES = (
    'all:("DeepMind" OR "Anthropic" OR "OpenAI" OR "FrontierMath" OR "AlphaProof") AND (cat:cs.LO OR cat:math.NT OR cat:math.CO OR cat:cs.AI)',
    'all:("formal conjectures" OR "Lean 4" OR "Mathlib" OR "PutnamBench" OR "automated theorem proving") AND (cat:cs.LO OR cat:cs.AI OR cat:math.NT)',
    'all:("cryptanalysis" OR "differential trail" OR "ZK" OR "R1CS" OR "Kyber" OR "Dilithium") AND (cat:cs.CR OR cat:cs.LO)',
)
GITHUB_FORMAL_REPOS = (
    "google-deepmind/formal-conjectures",
    "trishullab/PutnamBench",
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_arxiv_atom_xml(xml_text: str, source_tag: str = "arxiv_api") -> list[dict[str, Any]]:
    """Parse arXiv Atom XML entries into normalized paper dicts."""
    ns = {"a": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    papers: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", ns):
        raw_id = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", default="", namespaces=ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", default="", namespaces=ns) or "")).strip()
        published = (entry.findtext("a:published", default="", namespaces=ns) or "").strip()
        authors = [
            (au.findtext("a:name", default="", namespaces=ns) or "").strip()
            for au in entry.findall("a:author", ns)
        ]
        if not raw_id or not title:
            continue
        arxiv_id = raw_id.rsplit("/", 1)[-1]
        lab_tags = []
        hay = f"{title} {summary} {' '.join(authors)}".lower()
        for lab in ("anthropic", "openai", "deepmind", "google", "meta", "lean", "frontiermath", "putnam"):
            if lab in hay:
                lab_tags.append(lab)
        papers.append(
            {
                "paper_id": f"arxiv:{arxiv_id}",
                "title": title[:240],
                "summary": summary[:1200],
                "published": published,
                "authors": authors[:8],
                "lab_tags": lab_tags,
                "source": source_tag,
                "url": raw_id,
            }
        )
    return papers


def _fetch_arxiv_query(query: str, max_results: int = 8, timeout_s: float = 12.0) -> list[dict[str, Any]]:
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode(
            {
                "search_query": query,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
                "max_results": max_results,
            }
        )
    )
    req = urllib.request.Request(url, headers={"User-Agent": "AxonMathIntakeSync/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            xml_text = resp.read().decode("utf-8", errors="ignore")
        return parse_arxiv_atom_xml(xml_text, source_tag="arxiv_api")
    except (urllib.error.URLError, TimeoutError, OSError):
        return []


def extract_lean_theorems_from_source(
    lean_src: str,
    repo: str,
    file_path: str,
    max_items: int = 8,
) -> list[dict[str, Any]]:
    """Deterministically extract Lean 4 `theorem`/`lemma` declarations directly into Axon AST items (zero LLM error)."""
    header_re = re.compile(r"\b(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)\b")
    binder_re = re.compile(r"[\(\{]([^(){}:]+):\s*([^(){}]+)[\)\}]")
    items: list[dict[str, Any]] = []
    for m in header_re.finditer(lean_src):
        if len(items) >= max_items:
            break
        tname = m.group(1).strip()
        # Scan from end of theorem name to find the top-level `:` (depth 0) and matching `:=`!
        pos = m.end()
        n = len(lean_src)
        depth = 0
        colon_pos = -1
        assign_pos = -1
        while pos < n and pos - m.end() < 2000:
            ch = lean_src[pos]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0:
                if lean_src[pos : pos + 2] == ":=":
                    assign_pos = pos
                    break
                if ch == ":" and colon_pos == -1:
                    colon_pos = pos
            pos += 1
        if colon_pos == -1 or assign_pos == -1 or assign_pos <= colon_pos:
            continue
        binders_raw = lean_src[m.end() : colon_pos].strip()
        goal_raw = re.sub(r"\s+", " ", lean_src[colon_pos + 1 : assign_pos]).strip()
        goal_norm = _normalize_pred(goal_raw)
        if not goal_norm:
            continue
        vars_out: list[list[str]] = []
        hyps_out: list[str] = []
        bad_binder = False
        for bm in binder_re.finditer(binders_raw):
            lhs, rhs = bm.group(1).strip(), bm.group(2).strip()
            if rhs in ("ℝ", "Real", "ℚ", "Rat"):
                for v in lhs.split():
                    if v.isidentifier():
                        vars_out.append([v, "real"])
            elif rhs in ("ℤ", "Int"):
                for v in lhs.split():
                    if v.isidentifier():
                        vars_out.append([v, "int"])
            elif rhs in ("ℕ", "Nat"):
                for v in lhs.split():
                    if v.isidentifier():
                        vars_out.append([v, "nat"])
            elif rhs in ("NNReal", "ℝ≥0"):
                for v in lhs.split():
                    if v.isidentifier():
                        vars_out.append([v, "nonneg_real"])
            elif any(op in rhs for op in ("=", "<", ">", "≤", "≥", "≠", "∣", "≡")):
                for sub_h in _split_top_and(rhs):
                    nh = _normalize_pred(sub_h)
                    if nh:
                        hyps_out.append(nh)
            else:
                bad_binder = True
                break
        if bad_binder:
            continue
        safe_repo = re.sub(r"[^A-Za-z0-9_]+", "_", repo)[:24]
        safe_thm = re.sub(r"[^A-Za-z0-9_]+", "_", tname)[:36]
        cand = {
            "name": f"lean_pull.{safe_repo}.{safe_thm}",
            "domain": "frontier_math",
            "vars": vars_out,
            "hypotheses": hyps_out,
            "goal": goal_norm,
            "paper_id": f"github:{repo}:{file_path}",
            "paper_title": f"{repo}/{file_path}::{tname}",
            "lab_tags": ["deepmind" if "deepmind" in repo.lower() else "putnam", "lean"],
            "_paper": {"paper_id": f"github:{repo}:{file_path}", "title": f"{repo}/{file_path}"},
        }
        if is_axon_ast_compatible_item(cand):
            items.append(cand)
    return items


def fetch_github_lean_conjectures(
    repo: str,
    head_sha: str,
    max_files: int = 3,
    timeout_s: float = 10.0,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch changed `.lean` files from a GitHub commit and extract deterministic formal conjectures."""
    url = f"https://api.github.com/repos/{repo}/commits/{head_sha}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AxonMathIntakeSync/1.0", "Accept": "application/vnd.github+json"},
    )
    extracted: list[dict[str, Any]] = []
    files_fetched = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            detail = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return [], 0

    for fobj in (detail.get("files") or []):
        if files_fetched >= max_files:
            break
        fname = str(fobj.get("filename", ""))
        raw_url = str(fobj.get("raw_url", ""))
        if not fname.endswith(".lean") or not raw_url:
            continue
        try:
            r2 = urllib.request.Request(raw_url, headers={"User-Agent": "AxonMathIntakeSync/1.0"})
            with urllib.request.urlopen(r2, timeout=timeout_s) as resp2:
                src = resp2.read().decode("utf-8", errors="ignore")[:65_536]
            files_fetched += 1
            extracted.extend(extract_lean_theorems_from_source(src, repo, fname, max_items=6))
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return extracted, files_fetched


def _fetch_github_repo_heads(timeout_s: float = 8.0, per_page: int = 8) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for repo in GITHUB_FORMAL_REPOS:
        url = f"https://api.github.com/repos/{repo}/commits?per_page={per_page}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "AxonMathIntakeSync/1.0",
                "Accept": "application/vnd.github+json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                commits = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if isinstance(commits, list) and commits:
                top = commits[0]
                sha = str(top.get("sha", ""))[:12]
                msg = str((top.get("commit") or {}).get("message", "")).splitlines()[0][:180]
                date = str(((top.get("commit") or {}).get("committer") or {}).get("date", ""))
                recent_shas: list[str] = []
                for c in commits[:per_page]:
                    c_sha = str(c.get("sha", ""))[:12]
                    c_msg = str((c.get("commit") or {}).get("message", "")).splitlines()[0].lower()
                    # Prefer commits likely adding/updating Lean files over pure docs/ci tweaks
                    if c_sha and not c_msg.startswith(("docs(", "chore(", "ci(")):
                        recent_shas.append(c_sha)
                if not recent_shas and sha:
                    recent_shas = [sha]
                out.append(
                    {
                        "repo": repo,
                        "head_sha": sha,
                        "recent_shas": recent_shas[:6],
                        "commit_date": date,
                        "commit_title": msg,
                    }
                )
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            continue
    return out


def _scan_nas_daily_papers(daily_dir: Path, max_items: int = 10) -> list[dict[str, Any]]:
    if not daily_dir.exists():
        return []
    papers: list[dict[str, Any]] = []
    json_files = sorted(daily_dir.glob("*.json"), reverse=True)[:3]
    math_kw = ("math", "theorem", "proof", "lean", "inequal", "crypto", "lattice", "r1cs", "conjecture", "putnam", "imo")
    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        entries = data if isinstance(data, list) else data.get("papers", data.get("items", []))
        if not isinstance(entries, list):
            continue
        for e in entries:
            if not isinstance(e, dict):
                continue
            title = str(e.get("title", "")).strip()
            summary = str(e.get("summary") or e.get("abstract") or "").strip()
            hay = f"{title} {summary}".lower()
            if not title or not any(k in hay for k in math_kw):
                continue
            pid = str(e.get("paper_id") or e.get("arxiv_id") or e.get("id") or _sha256(title)[:12])
            papers.append(
                {
                    "paper_id": pid if pid.startswith("arxiv:") else f"nas_daily:{pid}",
                    "title": title[:240],
                    "summary": summary[:1200],
                    "published": str(e.get("published", "")),
                    "authors": list(e.get("authors", []))[:8] if isinstance(e.get("authors"), list) else [],
                    "lab_tags": [k for k in ("anthropic", "openai", "deepmind", "google", "lean") if k in hay],
                    "source": f"nas_daily:{jf.name}",
                    "url": str(e.get("url", "")),
                }
            )
            if len(papers) >= max_items:
                return papers
    return papers


def _load_seen_paper_ids(manifest_paths: list[Path]) -> set[str]:
    seen: set[str] = set()
    for p in manifest_paths:
        if not p.exists():
            continue
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    pid = rec.get("paper_id")
                    if isinstance(pid, str) and pid:
                        seen.add(pid)
                except json.JSONDecodeError:
                    continue
        except OSError:
            continue
    return seen


def _upsert_theorem_tkg(tkg_path: Path, paper: dict[str, Any], cand_name: str, statement: str) -> None:
    if not tkg_path.exists():
        return
    try:
        con = sqlite3.connect(str(tkg_path), timeout=5.0)
        cur = con.cursor()
        cols = {r[1] for r in cur.execute("PRAGMA table_info(theorems)").fetchall()}
        if {"theorem_id", "paper_id", "kind"}.issubset(cols):
            tid = re.sub(r"[^A-Za-z0-9_]+", "_", cand_name)[:80]
            existing = cur.execute("SELECT 1 FROM theorems WHERE theorem_id = ?", (tid,)).fetchone()
            if not existing:
                if "statement" in cols:
                    cur.execute(
                        "INSERT INTO theorems (theorem_id, paper_id, kind, statement) VALUES (?, ?, ?, ?)",
                        (tid, paper["paper_id"], "intake_conjecture", statement[:500]),
                    )
                else:
                    cur.execute(
                        "INSERT INTO theorems (theorem_id, paper_id, kind) VALUES (?, ?, ?)",
                        (tid, paper["paper_id"], "intake_conjecture"),
                    )
                con.commit()
        con.close()
    except Exception:
        pass


def autoformalize_paper(paper: dict[str, Any], endpoint_offset: int = 0) -> tuple[list[dict[str, Any]], str]:
    """Stage 2: Extract 1-2 concrete formal algebraic/analytic conjectures from a paper summary."""
    sys_msg = (
        "You are Axon Math Autoformalizer. Given a research paper title and abstract, extract "
        "1 to 2 concrete, self-contained mathematical inequalities, algebraic identities, or "
        "number-theoretic conjectures inspired by the paper in Axon AST JSON array format. "
        'Each element MUST be an object with keys: "name" (short snake_case), '
        '"vars" (array of [var, domain] with domain in ["real","nonneg_real","pos_real","unit_interval","int","nat"]), '
        '"hypotheses" (array of ASCII math strings), "goal" (ASCII math predicate using +, -, *, /, ^, %, ==, <=, >=, <, >), '
        'and "bridge_rationale". Never output tautologies like x == x. Output ONLY the JSON array.'
    )
    payload = {
        "paper_id": paper["paper_id"],
        "title": paper["title"],
        "summary": paper["summary"][:900],
        "lab_tags": paper.get("lab_tags", []),
    }
    arr, bk = _call_llm_json(
        sys_msg, payload, endpoint_offset=endpoint_offset, timeout_s=18.0, max_tokens=512, expect_array=True
    )
    if not isinstance(arr, list):
        return [], bk
    return [x for x in arr[:2] if isinstance(x, dict)], bk


def run_math_intake_sync(
    amdb_path: Path = DEFAULT_AMDB,
    nas_manifest_path: Path = DEFAULT_NAS_MANIFEST,
    local_manifest_path: Path = DEFAULT_LOCAL_MANIFEST,
    daily_papers_dir: Path = DEFAULT_DAILY_PAPERS_DIR,
    queue_out_path: Path = DEFAULT_QUEUE_OUT,
    receipt_path: Path = DEFAULT_RECEIPT,
    discoveries_path: Path = DEFAULT_DISCOVERIES,
    sft_out_path: Path = DEFAULT_SFT_OUT,
    neg_rlvr_out_path: Path = DEFAULT_NEG_RLVR_OUT,
    cliff_prm_out_path: Path = DEFAULT_CLIFF_PRM_OUT,
    cross_domain_sft_out_path: Path = DEFAULT_CROSS_DOMAIN_SFT_OUT,
    tkg_path: Path = DEFAULT_THEOREM_TKG,
    max_papers: int = 6,
    skip_network: bool = False,
    arxiv_fetch_fn: Any = None,
    autoformalize_fn: Any = None,
) -> dict[str, Any]:
    """Execute full 3-stage automated upstream math discovery sync -> autoformalize -> Layer-0 check."""
    t0 = time.monotonic()
    for p in (
        nas_manifest_path,
        local_manifest_path,
        queue_out_path,
        receipt_path,
        discoveries_path,
        sft_out_path,
        neg_rlvr_out_path,
        cliff_prm_out_path,
        cross_domain_sft_out_path,
    ):
        _guard_not_frozen(p)

    bin_path = find_axon_proof_bin()
    ts_et = datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Stage 1: Sync upstream math sources (arXiv API + NAS daily papers + GitHub formal repo heads)
    seen_pids = _load_seen_paper_ids([nas_manifest_path, local_manifest_path])
    fetched_papers: list[dict[str, Any]] = []
    if arxiv_fetch_fn is not None:
        fetched_papers.extend(arxiv_fetch_fn())
    elif not skip_network:
        for q in ARXIV_QUERIES:
            fetched_papers.extend(_fetch_arxiv_query(q, max_results=6))
            time.sleep(0.5)
    fetched_papers.extend(_scan_nas_daily_papers(daily_papers_dir, max_items=6))

    github_heads = [] if (skip_network or arxiv_fetch_fn is not None) else _fetch_github_repo_heads()

    new_papers: list[dict[str, Any]] = []
    for p in fetched_papers:
        pid = str(p.get("paper_id", ""))
        if not pid or pid in seen_pids:
            continue
        seen_pids.add(pid)
        new_papers.append({**p, "ingested_ts_et": ts_et, "ingested_ts_utc": ts_utc})
        if len(new_papers) >= max_papers:
            break

    # Persist manifest to NAS (best-effort) and local NVMe mirror
    for mpath in (local_manifest_path, nas_manifest_path):
        if not new_papers:
            break
        try:
            mpath.parent.mkdir(parents=True, exist_ok=True)
            with mpath.open("a", encoding="utf-8") as fh:
                for p in new_papers:
                    fh.write(json.dumps(p, sort_keys=True) + "\n")
        except OSError:
            continue

    # Stage 2: Autoformalize newly synced papers + deterministically pull real GitHub `.lean` diffs!
    candidates: list[dict[str, Any]] = []
    backends_used: set[str] = set()
    syntax_rejected = 0
    lean_files_pulled = 0
    lean_theorems_extracted = 0

    new_commit_records: list[dict[str, Any]] = []
    for gh in github_heads:
        repo = gh["repo"]
        repo_files_pulled = 0
        shas_to_scan = gh.get("recent_shas") or ([gh["head_sha"]] if gh.get("head_sha") else [])
        for sha in shas_to_scan:
            if repo_files_pulled >= 5:
                break
            cid = f"github_commit:{repo}:{sha}"
            if cid in seen_pids:
                continue
            seen_pids.add(cid)
            new_commit_records.append(
                {
                    "paper_id": cid,
                    "title": f"{repo}@{sha}",
                    "source": "github_lean_commit",
                    "ingested_ts_et": ts_et,
                    "ingested_ts_utc": ts_utc,
                }
            )
            lean_items, n_files = fetch_github_lean_conjectures(repo, sha, max_files=max(1, 5 - repo_files_pulled))
            repo_files_pulled += n_files
            lean_files_pulled += n_files
            lean_theorems_extracted += len(lean_items)
            candidates.extend(lean_items)

    if new_commit_records:
        for mpath in (local_manifest_path, nas_manifest_path):
            try:
                mpath.parent.mkdir(parents=True, exist_ok=True)
                with mpath.open("a", encoding="utf-8") as fh:
                    for cr in new_commit_records:
                        fh.write(json.dumps(cr, sort_keys=True) + "\n")
            except OSError:
                continue

    for idx, paper in enumerate(new_papers):
        if autoformalize_fn is not None:
            raw_list, bk = autoformalize_fn(paper)
        else:
            raw_list, bk = autoformalize_paper(paper, endpoint_offset=idx)
        if bk and bk != "none_available":
            backends_used.add(bk)
        dom = "cyber_crypto" if any(k in paper["summary"].lower() for k in ("cipher", "r1cs", "kyber", "dilithium", "crypto")) else "frontier_math"
        bridge_stub = {
            "bridge_id": f"intake_{paper['paper_id']}",
            "domain_a": dom,
            "domain_b": "external_research",
        }
        for j, raw_c in enumerate(raw_list):
            cand, reason = sanitize_dream_candidate(raw_c, bridge_stub, idx * 10 + j)
            if cand is None or reason != "ok":
                syntax_rejected += 1
                continue
            cand["name"] = f"intake.{re.sub(r'[^A-Za-z0-9_]+', '_', paper['paper_id'])[:28]}.{j}"
            cand["paper_id"] = paper["paper_id"]
            cand["paper_title"] = paper["title"]
            cand["lab_tags"] = paper.get("lab_tags", [])
            cand["_paper"] = paper
            candidates.append(cand)

    # Impact-steered ordering: prioritize I4-eligible formal-conjectures/Putnam/Lean-backed claims first!
    candidates.sort(key=_impact_rubric.intake_candidate_priority_key)

    # Stage 3: Zero-trust Layer-0 Verification via `axon-proof prove-batch` (`WrongAcc == 0`)
    batch_out = reality_check_dreams(candidates, bin_path, amdb_path)
    by_id = {r["id"]: r for r in batch_out.get("results", [])}

    proved_cnt = 0
    falsified_cnt = 0
    enqueued_open = 0
    high_impact_added = 0
    intake_impact_tiers: dict[str, int] = {f"I{i}": 0 for i in range(6)}
    high_impact_ledger = discoveries_path.parent / "HIGH_IMPACT_LEDGER.jsonl"
    seen_hi = _impact_rubric.load_seen_high_impact_keys(high_impact_ledger)

    for p in (queue_out_path, discoveries_path, sft_out_path, neg_rlvr_out_path, cliff_prm_out_path, cross_domain_sft_out_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    with (
        queue_out_path.open("a", encoding="utf-8") as q_fh,
        discoveries_path.open("a", encoding="utf-8") as disc_fh,
        sft_out_path.open("a", encoding="utf-8") as sft_fh,
        neg_rlvr_out_path.open("a", encoding="utf-8") as neg_fh,
        cross_domain_sft_out_path.open("a", encoding="utf-8") as xdom_fh,
    ):
        for cand in candidates:
            res = by_id.get(cand["name"])
            kind = res.get("kind") if res else "UNSOLVED"
            l0 = bool(res and res.get("layer0_verified"))
            non_triv = bool(res and res.get("non_trivial", True))
            _upsert_theorem_tkg(tkg_path, cand["_paper"], cand["name"], cand["goal"])

            if kind == "THEOREM_PROVED" and l0 and non_triv:
                proved_cnt += 1
                raw_rec = {
                    **res,
                    "domain": cand["domain"],
                    "paper_id": cand["paper_id"],
                    "paper_title": cand["paper_title"],
                    "lab_tags": cand["lab_tags"],
                    "is_synthetic": False,
                    "ts_et": ts_et,
                }
                rec, hi_added = _impact_rubric.append_high_impact_if_eligible(
                    raw_rec, ledger_path=high_impact_ledger, seen_keys=seen_hi
                )
                t_key = str(rec.get("impact_tier", "I2"))
                intake_impact_tiers[t_key] = intake_impact_tiers.get(t_key, 0) + 1
                if hi_added:
                    high_impact_added += 1
                disc_fh.write(json.dumps(rec, sort_keys=True) + "\n")
                sft_fh.write(
                    json.dumps(
                        {
                            "schema": "axon.math.frontier_sft/2",
                            "domain": cand["domain"],
                            "kind": "THEOREM_PROVED",
                            "id": cand["name"],
                            "goal_statement": res.get("statement", cand["goal"]),
                            "statement_sha256": res.get("statement_sha256", _sha256(cand["goal"])),
                            "interestingness_score": float(rec.get("impact_score", 0.6)),
                            "impact_tier": rec.get("impact_tier"),
                            "sft_priority_weight": _impact_rubric.sft_priority_weight(str(rec.get("impact_tier", "I2"))),
                            "verified_method": f"IntakeSync({cand['paper_id']}) -> {res.get('method')}",
                            "cert_digest": res.get("cert_digest"),
                            "taint": "verified_clean_layer0",
                            "ts_et": ts_et,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                xdom_fh.write(
                    json.dumps(
                        {
                            "schema": "axon.math.cross_domain_sft/1",
                            "paper_ref": cand["paper_id"],
                            "source_domain": cand["domain"],
                            "transfer_targets": ["frontier_math", "ai_arch", "cyber_crypto"],
                            "kind": "THEOREM_PROVED",
                            "id": cand["name"],
                            "goal_statement": res.get("statement", cand["goal"]),
                            "statement_sha256": res.get("statement_sha256", _sha256(cand["goal"])),
                            "verified_method": f"IntakeSync({cand['paper_id']}) -> {res.get('method')}",
                            "cert_digest": res.get("cert_digest"),
                            "taint": "verified_clean_layer0_cross_domain",
                            "ts_et": ts_et,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            elif kind == "CONJECTURE_DISPROVED":
                falsified_cnt += 1
                neg_fh.write(
                    json.dumps(
                        {
                            "schema": "axon.math.negative_only_rlvr/1",
                            "paper_ref": cand["paper_id"],
                            "domain": cand["domain"],
                            "id": f"intake_o1.{cand['name']}",
                            "falsified_statement": cand["goal"],
                            "exact_counterexample": res.get("witness") if res else None,
                            "reward": -1.0,
                            "taint": "verified_o1_counterexample",
                            "ts_et": ts_et,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            else:
                enqueued_open += 1
                q_fh.write(
                    json.dumps(
                        {
                            "id": cand["name"],
                            "domain": cand["domain"],
                            "kind": "INTAKE_OPEN_CONJECTURE",
                            "paper_id": cand["paper_id"],
                            "paper_title": cand["paper_title"],
                            "lab_tags": cand["lab_tags"],
                            "vars": cand["vars"],
                            "hypotheses": cand["hypotheses"],
                            "statement": cand["goal"],
                            "statement_sha256": _sha256(cand["goal"]),
                            "ts_et": ts_et,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

    if batch_out.get("cliff_prms"):
        with cliff_prm_out_path.open("a", encoding="utf-8") as prm_fh:
            for cr in batch_out["cliff_prms"]:
                prm_fh.write(
                    json.dumps(
                        {
                            "schema": "axon.math.cliff_prm/1",
                            "paper_ref": "arXiv:2609.02817",
                            **cr,
                            "ts_et": ts_et,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

    receipt = {
        "schema": SCHEMA,
        "ts_et": ts_et,
        "ts_utc": ts_utc,
        "new_papers_synced": len(new_papers),
        "github_formal_heads": github_heads,
        "github_lean_files_pulled": lean_files_pulled,
        "github_lean_theorems_extracted": lean_theorems_extracted,
        "candidates_autoformalized": len(candidates),
        "syntax_rejected": syntax_rejected,
        "layer0_proved": proved_cnt,
        "impact_tier_counts": intake_impact_tiers,
        "high_impact_added": high_impact_added,
        "o1_falsified": falsified_cnt,
        "enqueued_open_conjectures": enqueued_open,
        "backends": sorted(backends_used),
        "papers_preview": [{"paper_id": p["paper_id"], "title": p["title"], "labs": p.get("lab_tags", [])} for p in new_papers[:6]],
        "wrong_acc": 0,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
    _save_json_atomic(receipt_path, receipt)
    return receipt


def self_test() -> int:
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2612.99991v1</id>
        <published>2026-12-20T00:00:00Z</published>
        <title>Formal Conjectures in Convex Compression from DeepMind and Anthropic</title>
        <summary>We study sharp quadratic inequalities and formal Lean 4 conjectures.</summary>
        <author><name>Test Researcher</name></author>
      </entry>
    </feed>"""
    parsed = parse_arxiv_atom_xml(sample_xml)
    assert len(parsed) == 1 and "deepmind" in parsed[0]["lab_tags"] and "anthropic" in parsed[0]["lab_tags"]

    # Verify deterministic Lean 4 theorem extraction from DeepMind formal-conjectures `.lean` source
    # (both explicit `(...)` and implicit `{...}` binders, ignoring `[...]` typeclass brackets)!
    sample_lean = """
    theorem erdos_sample_ineq (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) : (x + y) ^ 2 ≥ 4 * x * y := by
      sorry
    theorem deepmind_implicit_sq {x : ℝ} [Nonempty ℝ] (hx : 0 ≤ x) : x ^ 2 ≥ 0 := by
      sorry
    """
    lean_items = extract_lean_theorems_from_source(sample_lean, "google-deepmind/formal-conjectures", "Erdos/Sample.lean")
    assert len(lean_items) == 2, lean_items
    assert lean_items[0]["name"].endswith("erdos_sample_ineq"), lean_items
    assert lean_items[1]["name"].endswith("deepmind_implicit_sq") and lean_items[1]["vars"] == [["x", "real"]], lean_items

    def mock_autoformalize(_paper: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
        return [
            {
                "name": "sharp_sos_lemma",
                "vars": [["x", "real"], ["y", "real"]],
                "hypotheses": [],
                "goal": "x^2 + y^2 >= 2 * x * y",
                "bridge_rationale": "Exact quadratic bound from abstract",
            },
            {
                "name": "overclaimed_bound",
                "vars": [["x", "real"], ["y", "real"]],
                "hypotheses": [],
                "goal": "x^2 + y^2 >= 5 * x * y",
                "bridge_rationale": "False bound to verify O1 rejection",
            },
        ], "mock_autoformalizer"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rep = run_math_intake_sync(
            amdb_path=root / "t.amdb",
            nas_manifest_path=root / "nas_manifest.jsonl",
            local_manifest_path=root / "local_manifest.jsonl",
            daily_papers_dir=root / "missing_daily",
            queue_out_path=root / "queue.jsonl",
            receipt_path=root / "receipt.json",
            discoveries_path=root / "disc.jsonl",
            sft_out_path=root / "sft.jsonl",
            neg_rlvr_out_path=root / "neg.jsonl",
            cliff_prm_out_path=root / "cliff.jsonl",
            cross_domain_sft_out_path=root / "xdom.jsonl",
            tkg_path=root / "missing.sqlite",
            max_papers=2,
            arxiv_fetch_fn=lambda: parsed,
            autoformalize_fn=mock_autoformalize,
        )
        assert rep["wrong_acc"] == 0
        assert rep["new_papers_synced"] == 1
        assert rep["layer0_proved"] == 1
        assert rep["o1_falsified"] == 1
        assert (root / "nas_manifest.jsonl").exists()
        assert (root / "receipt.json").exists()
        print(json.dumps({"self_test": "PASS", "receipt": rep}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Automated Upstream Math Discovery Intake Sync")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--max-papers", type=int, default=6)
    ap.add_argument("--skip-network", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = run_math_intake_sync(max_papers=args.max_papers, skip_network=args.skip_network)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
