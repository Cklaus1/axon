#!/usr/bin/env python3
"""Zero-Fluff Dense Paper Compactor for Research TKG (`research_tkg.sqlite`).

2-stage pipeline that eliminates academic boilerplate and compresses verbose
~1,400-char abstracts into ~180-260-char telegraphic engineering cards:

  [id|▲upvotes|code] Method: core mechanism & quantitative deltas | tags:... | repo_url

  * Stage 1 (Deterministic CPU, < 2s across 9,493 papers):
    Strips filler lead-ins/outros, parenthetical year citations, and fluff
    adjectives; prioritizes sentences carrying quantitative metrics (+%, x, ms,
    tok/s, ECE, AUC, BPB, MSE, O(...), FP4/FP8/INT4) and concrete mechanisms.
  * Stage 2 (Optional $0 local LLM distiller via --llm-distill-top N):
    Upgrades top-priority papers via local Fusen/CereWorld endpoint (15s timeout,
    strictly fail-soft back to Stage-1 deterministic card).

Safety invariants:
  * atomic_write_text() uses same-dir mkstemp + os.replace and refuses symlinks
    and any filename ending with `_baseline.json`.
  * Dynamically resolves `*_json` vs plain column names from `PRAGMA table_info`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "axon.forge.dense_paper_compactor/1"
DEFAULT_DB = Path("/var/lib/axon-forge/kg/research_tkg.sqlite")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_LLM_URL = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_LLM_MODEL = "claude-fusen-local"

# Boilerplate sentence-level prefixes & whole filler sentences
BOILERPLATE_PREFIXES = (
    re.compile(r"^\s*(?:in this (?:paper|work|study|article|report),?\s*)", re.I),
    re.compile(r"^\s*(?:this (?:paper|work|study) (?:presents|introduces|proposes|investigates|explores)\s+)", re.I),
    re.compile(r"^\s*(?:we (?:propose|introduce|present|develop|design|investigate)\s+)", re.I),
    re.compile(r"^\s*(?:to address (?:this|these) (?:issue|issues|challenge|challenges|limitation|limitations),?\s*we\s+)", re.I),
    re.compile(r"^\s*(?:however,?\s*)", re.I),
)

FILLER_SENTENCE_RE = re.compile(
    r"(?:"
    r"\brecent advances in\b"
    r"|\bextensive experiments? (?:demonstrate|show|confirm|validate|verify)\b"
    r"|\bexperimental results? (?:demonstrate|show|confirm|validate)\b"
    r"|\bpaves? the way\b"
    r"|\boffers? a (?:promising )?path toward\b"
    r"|\bwe (?:hope|believe) (?:our|this)\b"
    r"|\binspire future (?:work|research)\b"
    r"|\baccelerate ai research\b"
    r"|\bour (?:code|models?|weights|dataset) (?:and (?:models?|code|weights) )?(?:is|are|will be) (?:publicly )?(?:available|released)\b"
    r"|\bcode is available at\b"
    r"|\bthese results suggest that\b"
    r"|\bin recent years\b"
    r"|\bhave (?:achieved|shown|demonstrated) remarkable (?:success|progress|performance)\b"
    r")",
    re.I,
)

# Remove ONLY the fluff adjective/adverb, NEVER the technical noun following it
FLUFF_ADJECTIVES_RE = re.compile(
    r"\b(?:novel|comprehensive|significant|significantly|substantially|practical|promising|"
    r"remarkable|dramatically|effectively|effectively|various|numerous|challenging|"
    r"increasingly|state-of-the-art|cutting-edge|end-to-end)\s+",
    re.I,
)

YEAR_CITE_RE = re.compile(r"\([^)]{0,60}\b(?:19|20)\d{2}[a-z]?\b[^)]{0,30}\)")

METRIC_PATTERNS = (
    re.compile(r"[+-]?\d+(?:\.\d+)?\s*%"),
    re.compile(r"\b\d+(?:\.\d+)?\s*[x×]\b", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|us|μs|ns|s|hz|khz|ghz|tok/s|fps|gb/s|tb/s|tflops)\b", re.I),
    re.compile(r"\b(?:ece|auc|bpb|mse|mae|iou|f1|mrr|bleu|rouge|pass@\d+|wer)\s*(?:[=<>:]|\bof\b)?\s*\d", re.I),
    re.compile(r"\bO\([^)]{1,24}\)"),
    re.compile(r"\b(?:fp4|fp8|nf4|int4|int8|bf16|fp16|nvfp4|avx-?512|sm_120)\b", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:b|m|k)\s*(?:params?|parameters?|tokens?|samples?|hours?)\b", re.I),
)

MECHANISM_RE = re.compile(
    r"\b(?:attention|householder|cayley|lora|grpo|dapo|rlvr|dpo|ppo|diffusion|flow.matching|"
    r"slot|tubelet|spiking|snn|ode|mamba|ssm|transformer|pruning|quantization|speculative|"
    r"retrieval|rerank|calibration|distillation|moe|mixture.of.experts|kv.cache|conformer|"
    r"gammatone|sincnet|foveated|event.camera|optical.flow|engram|hipporag|titans|mish|"
    r"residual|contrastive|jepa|v-?jepa|world.model|verifier|prm|compiler|kernel|simd|lean\s*4)\b",
    re.I,
)


# ── Safety & JSON helpers ─────────────────────────────────────────────────────
def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    if path.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing to overwrite baseline file: {path.name!r}")
    if path.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {path!r}")
    path = Path(os.path.abspath(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(text.encode("utf-8"))
        os.replace(tmp_path, str(path))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _parse_json_list(raw: Any) -> List[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    s = str(raw).strip()
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [s] if s else []


def _clean_sentence(s: str) -> str:
    s = YEAR_CITE_RE.sub("", s)
    for pat in BOILERPLATE_PREFIXES:
        s = pat.sub("", s)
    s = FLUFF_ADJECTIVES_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" ;,-")
    return s


def _score_sentence(s: str) -> int:
    score = 0
    for mpat in METRIC_PATTERNS:
        if mpat.search(s):
            score += 4
    mech_hits = len(MECHANISM_RE.findall(s))
    score += min(mech_hits * 2, 6)
    if len(s) > 220:
        score -= 1
    return score


def compact_paper_card(
    paper_id: str,
    title: str,
    summary: str,
    hf_upvotes: int,
    has_code: bool,
    code_urls: List[str],
    domains: List[str],
    recipe_tags: List[str],
    systems_tags: List[str],
    max_chars: int = 260,
) -> str:
    """Stage-1 deterministic zero-fluff telegraphic engineering card (<= max_chars)."""
    raw = re.sub(r"\s+", " ", (summary or "").strip())
    sentences = re.split(r"(?<=[.!?])\s+", raw) if raw else []

    scored: List[Tuple[int, int, str]] = []
    fallback: List[str] = []
    for idx, sent in enumerate(sentences):
        sent = sent.strip()
        if len(sent) < 12:
            continue
        if FILLER_SENTENCE_RE.search(sent):
            # Still salvage quantitative delta clauses if embedded inside an "experiments" sentence
            if not any(mp.search(sent) for mp in METRIC_PATTERNS):
                continue
        cleaned = _clean_sentence(sent)
        if len(cleaned) < 10:
            continue
        sc = _score_sentence(cleaned)
        scored.append((sc, idx, cleaned))
        fallback.append(cleaned)

    scored.sort(key=lambda t: (-t[0], t[1]))
    chosen: List[str] = []
    seen_prefixes: set[str] = set()
    for _, _, cs in scored:
        key = cs[:36].lower()
        if key in seen_prefixes:
            continue
        seen_prefixes.add(key)
        chosen.append(cs)
        if len(chosen) >= 2:
            break
    if not chosen and fallback:
        chosen = [fallback[0]]

    short_id = str(paper_id or "").replace("arxiv:", "").strip()[:12]
    upvote_str = f"▲{int(hf_upvotes or 0)}"
    code_str = "code" if has_code else "nocode"

    # Concise title (strip subtitle noise if long)
    clean_title = re.sub(r"\s+", " ", (title or "").strip())
    if len(clean_title) > 54:
        clean_title = clean_title[:51].rstrip(" :-") + "..."

    # Pick top tags & github URL (if space permits)
    tags: List[str] = []
    for lst in (recipe_tags, systems_tags, domains):
        for t in lst:
            if t and t not in tags:
                tags.append(t)
            if len(tags) >= 3:
                break
        if len(tags) >= 3:
            break
    tag_suffix = f" | {','.join(tags)}" if tags else ""

    gh_url = ""
    for u in code_urls:
        if "github.com/" in u:
            gh_url = u.replace("https://", "").replace("http://", "").rstrip("/")
            break
    if not gh_url and code_urls:
        gh_url = code_urls[0].replace("https://", "").replace("http://", "").rstrip("/")
    url_suffix = f" | {gh_url[:42]}" if gh_url else ""

    header = f"[{short_id}|{upvote_str}|{code_str}] {clean_title}: "
    # Reserve space for header + suffixes while keeping core deltas intact
    body_budget = max(48, max_chars - len(header) - len(tag_suffix) - len(url_suffix))
    body = " ; ".join(chosen).strip()
    if len(body) > body_budget:
        body = body[: max(20, body_budget - 3)].rstrip(" ;,.") + "..."

    card = header + body + tag_suffix + url_suffix
    if len(card) > max_chars:
        card = card[: max_chars - 3].rstrip() + "..."
    return card


def _distill_one_with_local_llm(
    title: str,
    summary: str,
    fallback_card: str,
    llm_url: str,
    llm_model: str,
    timeout_s: float = 15.0,
) -> Optional[str]:
    """Optional Stage-2 $0 local LLM distiller (strictly fail-soft)."""
    prompt = (
        "Compress this AI/ML paper into ONE telegraphic engineering line <= 180 chars "
        "with ZERO fluff ('We propose', 'Extensive experiments', etc.). "
        "Format: Mechanism | Quantitative Delta vs Baseline | Key Constraint.\n"
        f"Title: {title}\nAbstract: {summary[:1200]}"
    )
    payload = json.dumps(
        {
            "model": llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 96,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        llm_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        text = str(
            ((doc.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        ).strip()
        text = re.sub(r"\s+", " ", text)
        if len(text) < 20:
            return None
        # Keep the structured header from fallback_card + distilled core
        prefix = fallback_card.split(": ", 1)[0] + ": "
        merged = prefix + text
        return merged[:260]
    except Exception:
        return None


def _resolve_columns(cur: sqlite3.Cursor) -> Dict[str, str]:
    cols = {row[1] for row in cur.execute("PRAGMA table_info(papers)").fetchall()}
    return {
        "code_urls": "code_urls_json" if "code_urls_json" in cols else "code_urls",
        "domains": "domains_json" if "domains_json" in cols else "domains",
        "recipe_tags": "recipe_tags_json" if "recipe_tags_json" in cols else "recipe_tags",
        "systems_tags": "systems_tags_json" if "systems_tags_json" in cols else "systems_tags",
        "has_priority": "1" if "priority_score" in cols else "0",
        "has_dense": "1" if "dense_summary" in cols else "0",
    }


def compact_research_tkg(
    db_path: Path,
    *,
    llm_distill_top: int = 0,
    llm_url: str = DEFAULT_LLM_URL,
    llm_model: str = DEFAULT_LLM_MODEL,
    max_chars: int = 260,
    dry_run: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Research TKG DB not found: {db_path}")

    con = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        cur = con.cursor()
        colmap = _resolve_columns(cur)
        if colmap["has_dense"] == "0" and not dry_run:
            cur.execute("ALTER TABLE papers ADD COLUMN dense_summary TEXT")
            con.commit()

        order_clause = (
            "ORDER BY has_code DESC, hf_upvotes DESC, priority_score DESC"
            if colmap["has_priority"] == "1"
            else "ORDER BY has_code DESC, hf_upvotes DESC"
        )
        sql = (
            f"SELECT paper_id, title, summary, hf_upvotes, has_code, "
            f"{colmap['code_urls']}, {colmap['domains']}, {colmap['recipe_tags']}, {colmap['systems_tags']} "
            f"FROM papers {order_clause}"
        )
        rows = cur.execute(sql).fetchall()

        raw_chars = 0
        dense_chars = 0
        updates: List[Tuple[str, str]] = []
        samples: List[Dict[str, Any]] = []
        llm_distilled = 0

        for idx, row in enumerate(rows):
            pid, title, summary, upvotes, has_code, c_raw, d_raw, r_raw, s_raw = row
            raw_s = str(summary or "")
            raw_len = len(raw_s)
            raw_chars += raw_len

            card = compact_paper_card(
                paper_id=str(pid or ""),
                title=str(title or ""),
                summary=raw_s,
                hf_upvotes=int(upvotes or 0),
                has_code=bool(has_code),
                code_urls=_parse_json_list(c_raw),
                domains=_parse_json_list(d_raw),
                recipe_tags=_parse_json_list(r_raw),
                systems_tags=_parse_json_list(s_raw),
                max_chars=max_chars,
            )
            if llm_distill_top > 0 and idx < llm_distill_top and not dry_run:
                upgraded = _distill_one_with_local_llm(
                    str(title or ""), raw_s, card, llm_url=llm_url, llm_model=llm_model
                )
                if upgraded:
                    card = upgraded
                    llm_distilled += 1

            dense_chars += len(card)
            updates.append((card, str(pid)))
            if len(samples) < 5:
                samples.append(
                    {
                        "paper_id": str(pid),
                        "raw_chars": raw_len,
                        "dense_chars": len(card),
                        "reduction_pct": round(
                            ((raw_len - len(card)) / max(raw_len, 1)) * 100.0, 1
                        ),
                        "raw_preview": raw_s[:140] + ("..." if raw_len > 140 else ""),
                        "dense_card": card,
                    }
                )

        if not dry_run and updates:
            cur.executemany("UPDATE papers SET dense_summary = ? WHERE paper_id = ?", updates)
            con.commit()
    finally:
        con.close()

    n = len(rows)
    raw_avg = raw_chars / n if n else 0.0
    dense_avg = dense_chars / n if n else 0.0
    comp_pct = ((raw_chars - dense_chars) / raw_chars * 100.0) if raw_chars > 0 else 0.0
    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "db_path": str(db_path),
        "dry_run": bool(dry_run),
        "papers_compacted": n,
        "llm_distilled": llm_distilled,
        "raw_avg_chars": round(raw_avg, 1),
        "dense_avg_chars": round(dense_avg, 1),
        "compression_ratio_pct": round(comp_pct, 2),
        "total_raw_mb": round(raw_chars / 1_000_000.0, 3),
        "total_dense_mb": round(dense_chars / 1_000_000.0, 3),
        "elapsed_s": elapsed_s,
        "sample_before_after": samples,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Dense Zero-Fluff Paper Compaction Report",
        "",
        f"- **Generated (UTC):** `{report['ts_utc']}` | **DB:** `{report['db_path']}`",
        f"- **Papers Compacted:** `{report['papers_compacted']}` (LLM-distilled top: `{report['llm_distilled']}`) in `{report['elapsed_s']}s`",
        f"- **Average Length:** `{report['raw_avg_chars']}` chars → **`{report['dense_avg_chars']}` chars** (**`{report['compression_ratio_pct']}%` reduction**)",
        f"- **Total Abstract Corpus:** `{report['total_raw_mb']} MB` → **`{report['total_dense_mb']} MB`**",
        "",
        "## Before / After Samples",
        "",
    ]
    for s in report.get("sample_before_after") or []:
        lines.extend(
            [
                f"### `{s['paper_id']}` ({s['raw_chars']} → {s['dense_chars']} chars, `-{s['reduction_pct']}%`)",
                f"- **Raw:** {s['raw_preview']}",
                f"- **Dense:** `{s['dense_card']}`",
                "",
            ]
        )
    return "\n".join(lines)


def run_self_test() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="axon_dense_paper_test_") as td:
        tmp = Path(td)
        db_path = tmp / "research_tkg.sqlite"
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE papers (
                paper_id TEXT PRIMARY KEY,
                title TEXT,
                summary TEXT,
                hf_upvotes INTEGER,
                has_code INTEGER,
                priority_score REAL,
                code_urls_json TEXT,
                domains_json TEXT,
                recipe_tags_json TEXT,
                systems_tags_json TEXT
            )
            """
        )
        filler_block = (
            "Recent advances in foundation models have achieved remarkable progress across many domains. "
            "However, existing approaches still struggle with long-horizon reasoning and deployment efficiency "
            "across diverse real-world applications (Smith et al., 2024; Doe et al., 2025). "
            "Extensive experiments demonstrate strong generalization across multiple standard benchmarks. "
            "This approach offers a promising path toward more capable autonomous systems. "
            "We believe our findings will inspire future research and accelerate AI research progress. "
            "Our code and models will be released publicly upon acceptance. "
        )
        rows = [
            (
                "arxiv:2608.12743",
                "Spatial Memory Agent: Procedural Grounding",
                "In this paper, we introduce a novel spatial memory transformer with contrastive retrieval achieving 3.4x speedup and +14.2% accuracy on embodied benchmarks. " + filler_block,
                127,
                1,
                92.0,
                '["https://github.com/example/sma"]',
                '["world"]',
                '["rl_policy"]',
                '["kv_cache"]',
            ),
            (
                "arxiv:2510.11696",
                "QeRL: Quantization-Enhanced RL for LLMs",
                "We propose QeRL using NF4 and FP4 weight noise during RLVR rollouts, achieving +8.7% pass@1 and 2.1x lower VRAM than BF16. " + filler_block,
                181,
                1,
                95.0,
                '["https://github.com/example/qerl"]',
                '["llm"]',
                '["rl_policy"]',
                '["quantization_fp4_fp8"]',
            ),
            (
                "arxiv:2607.28272",
                "Householder Orthogonal Tubelet Mixer",
                "This work presents an exact O(d) 2-reflection Householder orthogonal tubelet mixer with Mish and 0.72 damped residual reaching 0.012 ECE at 0.42ms latency. " + filler_block,
                64,
                1,
                84.0,
                '["https://github.com/example/hhtm"]',
                '["world"]',
                '["loss_calibration"]',
                '["gpu_kernel_sm120"]',
            ),
            (
                "arxiv:2609.99999",
                "Speculative Decoding with Task-Aware Drafts",
                "In this study, we design task-aware speculative decoding achieving 2.8x tok/s speedup with INT4 draft heads and zero accuracy loss. " + filler_block,
                145,
                0,
                88.0,
                "[]",
                '["llm"]',
                '["test_time_scaling"]',
                '["speculative_decode"]',
            ),
        ]
        cur.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        con.commit()
        con.close()

        res = compact_research_tkg(db_path, dry_run=False)
        assert res["papers_compacted"] == 4
        assert res["compression_ratio_pct"] >= 60.0, f"Low compression: {res['compression_ratio_pct']}"

        con = sqlite3.connect(str(db_path))
        by_id = dict(con.execute("SELECT paper_id, dense_summary FROM papers").fetchall())
        con.close()

        assert "3.4x" in by_id["arxiv:2608.12743"] and "+14.2%" in by_id["arxiv:2608.12743"]
        assert "FP4" in by_id["arxiv:2510.11696"]
        assert "O(d)" in by_id["arxiv:2607.28272"]
        assert "Extensive experiments" not in by_id["arxiv:2608.12743"]
        assert "paves the way" not in by_id["arxiv:2608.12743"]

        # Verify atomic writer + baseline guard
        atomic_write_text(tmp / "report.md", render_markdown(res))
        try:
            atomic_write_text(tmp / "foo_baseline.json", "{}")
            raise AssertionError("baseline guard failed")
        except ValueError:
            pass

    return {
        "self_test": "pass",
        "compression_ratio_pct": res["compression_ratio_pct"],
        "raw_avg_chars": res["raw_avg_chars"],
        "dense_avg_chars": res["dense_avg_chars"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Fluff Dense Paper Compactor")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--llm-distill-top", type=int, default=0)
    ap.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    ap.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    ap.add_argument("--max-chars", type=int, default=260)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test()))
        return 0

    report = compact_research_tkg(
        args.db,
        llm_distill_top=args.llm_distill_top,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        max_chars=args.max_chars,
        dry_run=args.dry_run,
    )
    if args.write:
        out_dir = Path(args.out_dir)
        atomic_write_text(
            out_dir / "DENSE_PAPER_COMPACTION_REPORT.json",
            json.dumps(report, indent=2) + "\n",
        )
        atomic_write_text(
            out_dir / "DENSE_PAPER_COMPACTION_REPORT.md",
            render_markdown(report),
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
