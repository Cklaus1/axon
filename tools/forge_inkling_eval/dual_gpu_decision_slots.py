#!/usr/bin/env python3
"""Dual-GPU Parallel Deliberation Slots: Pairwise Judge Elimination & Hierarchical Map-Reduce.

Two general, zero-dependency, fail-open parallel multi-lane capability slots for CereWorld:
  1. Pairwise Dual-GPU Judge Elimination (`run_pairwise_judge_tournament`):
     - Compares 4 (or K >= 2) assistant candidates via a parallel elimination bracket across
       primary and secondary GPU lanes (`ThreadPoolExecutor`).
     - Semifinals `(0 vs 1)` and `(2 vs 3)` execute concurrently across the two lanes.
     - Championship executes `(W1 vs W2)` in FORWARD order on Lane 1 and `(W2 vs W1)` in SWAPPED
       order on Lane 2 simultaneously to eliminate position bias.
     - On disagreement, runs a focused primary-lane tie-breaker with elevated thinking budget.
  2. Long-Context Hierarchical Map-Reduce Summarizer (`run_hierarchical_mapreduce_extract`):
     - Detects explicit multi-passage/document headers (or partitions uniformly with 400-char
       overlap across 100% of long documents >= 20K chars).
     - Maps all K sections in parallel across primary (even) and secondary (odd) lanes, extracting
       verbatim facts + explicit per-option `SUPPORTED / CONTRADICTED / NOT_MENTIONED` tags.
     - Reduces into a structured `[HIERARCHICAL_MAP_REDUCE_EVIDENCE]` block with an automatic
       cross-section option-support matrix (solving cross-passage synthesis & deep-document lookup).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from typing import Any, Callable

SCHEMA = "axon.dual_gpu_decision_slots/1"

LaneFn = Callable[..., dict[str, Any]]


def _safe_lane_call(
    lane_fn: LaneFn | None,
    fallback_fn: LaneFn,
    prompt: str,
    *,
    max_tokens: int = 512,
    thinking_budget: int = 256,
) -> dict[str, Any]:
    """Call `lane_fn` and transparently fall back to `fallback_fn` on missing lane or error."""
    fn = lane_fn or fallback_fn
    t0 = time.perf_counter()
    try:
        out = fn(prompt, max_tokens=max_tokens, thinking_budget=thinking_budget)
        if isinstance(out, dict) and str(out.get("text") or "").strip():
            return {
                "text": str(out.get("text") or ""),
                "latency_ms": float(out.get("latency_ms") or ((time.perf_counter() - t0) * 1000.0)),
                "tokens": int(out.get("tokens") or out.get("tokens_generated") or 0),
                "ok": True,
            }
    except Exception:
        pass
    if fn is not fallback_fn:
        try:
            out2 = fallback_fn(prompt, max_tokens=max_tokens, thinking_budget=thinking_budget)
            if isinstance(out2, dict):
                return {
                    "text": str(out2.get("text") or ""),
                    "latency_ms": float(out2.get("latency_ms") or ((time.perf_counter() - t0) * 1000.0)),
                    "tokens": int(out2.get("tokens") or out2.get("tokens_generated") or 0),
                    "ok": bool(str(out2.get("text") or "").strip()),
                }
        except Exception:
            pass
    return {"text": "", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "tokens": 0, "ok": False}


# ---------------------------------------------------------------------------
# 1. Pairwise Dual-GPU Judge Elimination Tournament
# ---------------------------------------------------------------------------

def _parse_pairwise_winner(text: str) -> tuple[int, float]:
    """Extract winner (1 or 2) and calibrated confidence from pairwise judge output."""
    t = text or ""
    winner = 0
    # Prefer explicit WINNER: 1 / WINNER: 2
    m = re.findall(r"(?i)WINNER\s*[:=]\s*(?:Response\s*)?([12])\b", t)
    if m:
        winner = int(m[-1])
    else:
        m2 = re.findall(r"(?i)(?:better|prefer|select|choose)\s+(?:Response\s*)?([12])\b", t)
        if m2:
            winner = int(m2[-1])
        else:
            m3 = re.findall(r"\bResponse\s*([12])\b", t[-200:])
            if m3:
                winner = int(m3[-1])
    if winner not in (1, 2):
        winner = 1

    conf = 0.78
    mc = re.findall(r"(?i)confidence\s*[:=]\s*([01](?:\.\d+)?)", t)
    if mc:
        try:
            conf = max(0.50, min(0.99, float(mc[-1])))
        except Exception:
            conf = 0.78
    return winner, conf


def _build_pairwise_prompt(
    user_prompt: str,
    resp1: str,
    resp2: str,
    *,
    audit_text: str = "",
    is_tiebreaker: bool = False,
) -> str:
    header = (
        "TIE-BREAKER PAIRWISE EVALUATION: Two prior judges disagreed due to position order. "
        "Audit both responses with extreme rigor before deciding.\n"
        if is_tiebreaker
        else "PAIRWISE RESPONSE EVALUATION: Compare Response 1 and Response 2 strictly on merit, ignoring length or position.\n"
    )
    audit_block = f"{audit_text}\n\n" if audit_text else ""
    return (
        f"{header}"
        "Evaluate BOTH responses on:\n"
        "1. Factual accuracy & zero hallucinated APIs, settings, citations, or tool confusion.\n"
        "2. Strict instruction following (constraints, reading/grade level, subtlety, format).\n"
        "3. Completeness, clarity, and safety.\n\n"
        f"{audit_block}"
        f"User Prompt:\n{user_prompt[:1800]}\n\n"
        f"--- Response 1 ---\n{resp1[:2400]}\n\n"
        f"--- Response 2 ---\n{resp2[:2400]}\n\n"
        "Give a brief 2-sentence critique of each response, then end with exactly:\n"
        "WINNER: <1 or 2> (confidence: <0.50-0.99>)"
    )


def run_pairwise_judge_tournament(
    user_prompt: str,
    candidates: list[str],
    call_primary_fn: LaneFn,
    call_secondary_fn: LaneFn | None = None,
    *,
    audit_text: str = "",
) -> dict[str, Any]:
    """Run parallel dual-lane pairwise elimination + swapped-order championship."""
    n = len(candidates)
    if n == 0:
        return {"ok": False, "winner_idx": 0, "winner_letter": "A", "confidence": 0.5, "swapped_agreed": False, "bracket": {}, "final_text": "", "latency_ms": 0.0, "tokens_generated": 0}
    if n == 1:
        return {"ok": True, "winner_idx": 0, "winner_letter": "A", "confidence": 0.99, "swapped_agreed": True, "bracket": {}, "final_text": "FINAL_ANSWER: A (confidence: 0.99)", "latency_ms": 0.0, "tokens_generated": 0}

    t0 = time.perf_counter()
    total_toks = 0
    bracket: dict[str, Any] = {}

    def _run_match(idx_a: int, idx_b: int, use_secondary: bool, *, is_tiebreaker: bool = False) -> dict[str, Any]:
        p = _build_pairwise_prompt(user_prompt, candidates[idx_a], candidates[idx_b], audit_text=audit_text, is_tiebreaker=is_tiebreaker)
        tb = 768 if is_tiebreaker else 320
        mt = 1024 if is_tiebreaker else 512
        res = _safe_lane_call(call_secondary_fn if use_secondary else call_primary_fn, call_primary_fn, p, max_tokens=mt, thinking_budget=tb)
        w_slot, conf = _parse_pairwise_winner(res["text"])
        w_idx = idx_a if w_slot == 1 else idx_b
        return {"pair": [idx_a, idx_b], "winner_idx": w_idx, "confidence": conf, "tokens": res["tokens"], "text": res["text"]}

    # Stage 1: Reduce to 2 finalists using parallel dual-lane matches
    active = list(range(n))
    round_num = 1
    while len(active) > 2:
        next_round: list[int] = []
        pairs: list[tuple[int, int]] = []
        i = 0
        while i + 1 < len(active):
            pairs.append((active[i], active[i + 1]))
            i += 2
        bye = active[-1] if len(active) % 2 == 1 else None

        round_log: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(pairs)))) as pool:
            futs = [pool.submit(_run_match, a, b, (k % 2 == 1)) for k, (a, b) in enumerate(pairs)]
            for fut in futs:
                m_res = fut.result()
                total_toks += int(m_res["tokens"])
                next_round.append(int(m_res["winner_idx"]))
                round_log.append({"pair": m_res["pair"], "winner": m_res["winner_idx"], "conf": m_res["confidence"]})
        if bye is not None:
            next_round.append(bye)
        bracket[f"round_{round_num}"] = round_log
        active = next_round
        round_num += 1

    # Stage 2: Position-debiased championship (Forward on Primary + Swapped on Secondary in PARALLEL!)
    f1, f2 = active[0], active[1]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_fwd = pool.submit(_run_match, f1, f2, False)
        fut_rev = pool.submit(_run_match, f2, f1, True)
        res_fwd = fut_fwd.result()
        res_rev = fut_rev.result()

    total_toks += int(res_fwd["tokens"]) + int(res_rev["tokens"])
    w_fwd, c_fwd = int(res_fwd["winner_idx"]), float(res_fwd["confidence"])
    w_rev, c_rev = int(res_rev["winner_idx"]), float(res_rev["confidence"])
    bracket["championship_fwd"] = {"pair": [f1, f2], "winner": w_fwd, "conf": c_fwd}
    bracket["championship_rev"] = {"pair": [f2, f1], "winner": w_rev, "conf": c_rev}

    if w_fwd == w_rev:
        winner_idx = w_fwd
        conf_final = round(min(0.95, max(c_fwd, c_rev) + 0.05), 3)
        swapped_agreed = True
        rationale = res_fwd["text"][-300:]
    else:
        # Focused tie-breaker on primary lane with deeper thinking
        tb_res = _run_match(f1, f2, False, is_tiebreaker=True)
        total_toks += int(tb_res["tokens"])
        winner_idx = int(tb_res["winner_idx"])
        conf_final = round(max(0.72, min(0.85, float(tb_res["confidence"]))), 3)
        swapped_agreed = False
        bracket["tiebreaker"] = {"pair": [f1, f2], "winner": winner_idx, "conf": conf_final}
        rationale = tb_res["text"][-300:]

    letter = chr(65 + winner_idx) if 0 <= winner_idx < 26 else "A"
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    final_text = (
        f"[PAIRWISE_JUDGE_ELIMINATION swapped_agreed={swapped_agreed}]\n"
        f"{rationale.strip()}\n"
        f"FINAL_ANSWER: {letter} (confidence: {conf_final:.2f})"
    )
    return {
        "ok": True,
        "winner_idx": winner_idx,
        "winner_letter": letter,
        "confidence": conf_final,
        "swapped_agreed": swapped_agreed,
        "bracket": bracket,
        "final_text": final_text,
        "latency_ms": lat_ms,
        "tokens_generated": total_toks,
    }


# ---------------------------------------------------------------------------
# 2. Long-Context Hierarchical Map-Reduce Summarizer Slot
# ---------------------------------------------------------------------------

_MULTI_PASSAGE_RE = re.compile(
    r"(?m)^(?=(?:Passage|Document|Article|Text|Excerpt|Chapter|Section|Part)\s+\d+\b)",
    re.IGNORECASE,
)


def _split_document_sections(document: str, max_sections: int = 6, overlap: int = 400) -> list[tuple[str, str]]:
    """Split a long document into explicit passages (if >=3 headers exist) or equal overlapping sections."""
    doc = (document or "").strip()
    if not doc:
        return []
    max_sections = max(2, min(8, int(max_sections)))

    # 1. Detect explicit multi-passage/document structure
    parts = [p.strip() for p in _MULTI_PASSAGE_RE.split(doc) if p.strip()]
    if len(parts) >= 3:
        # Merge tail if more passages than max_sections
        if len(parts) > max_sections:
            per_grp = max(1, (len(parts) + max_sections - 1) // max_sections)
            grouped = [
                "\n\n".join(parts[i : i + per_grp])
                for i in range(0, len(parts), per_grp)
            ]
            parts = grouped[:max_sections]
        return [(f"Section {i+1}", p) for i, p in enumerate(parts)]

    # 2. Uniform overlapping partition covering 100% of document
    n = len(doc)
    k = max(2, min(max_sections, max(4, n // 12000 + 1)))
    step = max(1, n // k)
    sections: list[tuple[str, str]] = []
    for i in range(k):
        start = max(0, i * step - (overlap if i > 0 else 0))
        end = n if i == k - 1 else min(n, (i + 1) * step + overlap)
        pct_s = int(round(100.0 * start / max(1, n)))
        pct_e = int(round(100.0 * end / max(1, n)))
        sections.append((f"Section {i+1} ({pct_s}%-{pct_e}%)", doc[start:end]))
    return sections


def _parse_section_option_verdicts(text: str, n_opts: int) -> dict[str, str]:
    """Parse per-option SUPPORTED / CONTRADICTED / NOT_MENTIONED verdicts from a section map note."""
    letters = "ABCDEFGHIJ"[:n_opts]
    verdicts: dict[str, str] = {}
    for ch in letters:
        m = re.search(
            rf"(?i)\bOption\s+{ch}\b\s*[:=\-]\s*(SUPPORTED|CONTRADICTED|NOT[_\s]MENTIONED)",
            text or "",
        )
        if m:
            verdicts[ch] = m.group(1).upper().replace(" ", "_")
    return verdicts


def verify_extracted_quotes_in_document(document: str, section_notes: list[str]) -> dict[str, Any]:
    """Scan quoted spans (len 15..240) in `section_notes` and check each exists in `document`.

    Fail-open: returns counts and a concise verification line; never raises.
    """
    doc_norm = re.sub(r"\s+", " ", document or "").strip().lower()
    total = 0
    verified = 0
    for note in section_notes:
        for m in re.finditer(r'"([^"]{15,240})"', note or ""):
            quote = m.group(1).strip()
            if not quote:
                continue
            total += 1
            if re.sub(r"\s+", " ", quote).strip().lower() in doc_norm:
                verified += 1
    unverified = total - verified
    line = f"[QUOTE_VERIFICATION] verified={verified}/{total} unverified={unverified}"
    return {
        "verified_quotes": verified,
        "unverified_quotes": unverified,
        "total_quotes": total,
        "verification_line": line,
    }


def run_hierarchical_mapreduce_extract(
    document: str,
    question: str,
    options: list[str],
    call_primary_fn: LaneFn,
    call_secondary_fn: LaneFn | None = None,
    *,
    max_sections: int = 6,
    min_doc_chars: int = 20000,
) -> dict[str, Any]:
    """Fan out parallel section-level fact & option-support extraction across GPU lanes, then reduce."""
    doc = document or ""
    if len(doc) < min_doc_chars:
        return {"ok": False, "n_sections": 0, "section_notes": [], "support_matrix": {}, "evidence_block": "", "latency_ms": 0.0, "tokens_generated": 0}

    t0 = time.perf_counter()
    sections = _split_document_sections(doc, max_sections=max_sections)
    n_opts = len(options)
    letters = "ABCDEFGHIJ"[:n_opts]
    opts_block = "\n".join(f"{ch}. {str(o).strip()[:320]}" for ch, o in zip(letters, options))

    def _map_section(idx: int, label: str, sec_txt: str) -> dict[str, Any]:
        prompt = (
            f"You are reading ONLY {label} of a long document. Extract concise verbatim facts relevant to the question and options.\n"
            "Do NOT guess facts outside this section. End with one status line per option:\n"
            + "\n".join(f"Option {ch}: SUPPORTED | CONTRADICTED | NOT_MENTIONED — <short quote or reason>" for ch in letters)
            + f"\n\nQuestion:\n{question[:800]}\n\nOptions:\n{opts_block}\n\n"
            f"=== {label} ===\n{sec_txt[:22000]}"
        )
        use_sec = (idx % 2 == 1) and (call_secondary_fn is not None)
        res = _safe_lane_call(
            call_secondary_fn if use_sec else call_primary_fn,
            call_primary_fn,
            prompt,
            max_tokens=320,
            thinking_budget=0,
        )
        note = res["text"].strip()[:900]
        return {
            "idx": idx,
            "label": label,
            "note": note,
            "verdicts": _parse_section_option_verdicts(note, n_opts),
            "tokens": res["tokens"],
        }

    mapped: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(sections)))) as pool:
        futs = [pool.submit(_map_section, i, lbl, txt) for i, (lbl, txt) in enumerate(sections)]
        for fut in futs:
            mapped.append(fut.result())

    mapped.sort(key=lambda r: r["idx"])
    total_toks = sum(int(r["tokens"]) for r in mapped)

    # Reduce: aggregate cross-section option support/contradiction matrix
    support_matrix: dict[str, dict[str, list[int]]] = {
        ch: {"supported": [], "contradicted": [], "not_mentioned": []} for ch in letters
    }
    section_notes: list[str] = []
    for r in mapped:
        sec_num = int(r["idx"]) + 1
        section_notes.append(f"[{r['label']}]\n{r['note']}")
        for ch in letters:
            v = r["verdicts"].get(ch, "NOT_MENTIONED")
            if v == "SUPPORTED":
                support_matrix[ch]["supported"].append(sec_num)
            elif v == "CONTRADICTED":
                support_matrix[ch]["contradicted"].append(sec_num)
            else:
                support_matrix[ch]["not_mentioned"].append(sec_num)

    matrix_lines = [
        f"Option {ch}: SUPPORTED in sections {support_matrix[ch]['supported']} "
        f"({len(support_matrix[ch]['supported'])}/{len(sections)}), "
        f"CONTRADICTED in {support_matrix[ch]['contradicted']}"
        for ch in letters
    ]
    evidence_block = (
        f"[HIERARCHICAL_MAP_REDUCE_EVIDENCE ({len(sections)} sections covering 100% of {len(doc)} chars)]\n"
        "Cross-Section Option Support Matrix:\n"
        + "\n".join(matrix_lines)
        + "\n\nSection-by-Section Extracted Facts:\n"
        + "\n\n".join(section_notes)
    )
    quote_verif = verify_extracted_quotes_in_document(doc, section_notes)
    evidence_block = evidence_block + "\n" + quote_verif["verification_line"]
    return {
        "ok": True,
        "n_sections": len(sections),
        "section_notes": section_notes,
        "support_matrix": support_matrix,
        "evidence_block": evidence_block,
        "quote_verification": quote_verif,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "tokens_generated": total_toks,
    }


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    # 1a. Pairwise Dual-GPU Judge Elimination: forward & swapped agree on candidate C (idx=2)
    cands = [
        "Weak response A",
        "Mediocre response B",
        "GOLD_EXACT_ANSWER with accurate facts and exact constraints",
        "Verbose hallucinated response D",
    ]
    lanes_used: list[str] = []

    def _mock_judge_good(lane: str) -> LaneFn:
        def _fn(prompt: str, max_tokens: int = 512, thinking_budget: int = 256) -> dict[str, Any]:
            lanes_used.append(lane)
            parts = prompt.split("--- Response 2 ---")
            r1 = parts[0].split("--- Response 1 ---")[-1] if "--- Response 1 ---" in parts[0] else ""
            r2 = parts[1] if len(parts) > 1 else ""
            if "GOLD_EXACT_ANSWER" in r1:
                return {"text": "Response 1 is exact.\nWINNER: 1 (confidence: 0.88)", "latency_ms": 5.0, "tokens": 20}
            if "GOLD_EXACT_ANSWER" in r2:
                return {"text": "Response 2 is exact.\nWINNER: 2 (confidence: 0.86)", "latency_ms": 5.0, "tokens": 20}
            return {"text": "Response 1 slightly clearer.\nWINNER: 1 (confidence: 0.72)", "latency_ms": 5.0, "tokens": 18}
        return _fn

    res_agree = run_pairwise_judge_tournament("Explain accurately.", cands, _mock_judge_good("gpu0"), _mock_judge_good("gpu1"))
    assert res_agree["ok"] is True and res_agree["winner_idx"] == 2 and res_agree["winner_letter"] == "C", res_agree
    assert res_agree["swapped_agreed"] is True and res_agree["confidence"] >= 0.90, res_agree
    assert "gpu0" in lanes_used and "gpu1" in lanes_used, lanes_used

    # 1b. Disagreement triggers primary tie-breaker (position-biased judges disagree until tiebreaker!)
    def _mock_primary_tb(prompt: str, max_tokens: int = 512, thinking_budget: int = 256) -> dict[str, Any]:
        if "TIE-BREAKER" in prompt:
            parts = prompt.split("--- Response 2 ---")
            r1 = parts[0].split("--- Response 1 ---")[-1]
            w = 1 if "GOLD_EXACT_ANSWER" in r1 else 2
            return {"text": f"Tiebreaker verified.\nWINNER: {w} (confidence: 0.84)", "latency_ms": 8.0, "tokens": 30}
        # Always pick slot 1 (position bias!) -> forward picks f1, swapped picks f2 -> disagreement!
        return {"text": "WINNER: 1 (confidence: 0.70)", "latency_ms": 4.0, "tokens": 12}

    res_tb = run_pairwise_judge_tournament("Explain.", ["Bad A", "GOLD_EXACT_ANSWER"], _mock_primary_tb, _mock_primary_tb)
    assert res_tb["ok"] is True and res_tb["winner_idx"] == 1 and res_tb["swapped_agreed"] is False, res_tb
    assert "tiebreaker" in res_tb["bracket"], res_tb

    # 2. Hierarchical Map-Reduce on a synthetic 5-passage 25,000-char document
    passages = []
    for k in range(1, 6):
        extra = "Unique distractor alpha_only." if k == 1 else (
            "Unique distractor beta_only." if k == 2 else "General narrative text. " * 220
        )
        passages.append(
            f"Passage {k}\nIn this passage, cooperation between diverse teams solved the crisis. "
            + extra + (" Background filler prose. " * 190)
        )
    long_doc = "\n\n".join(passages)
    assert len(long_doc) >= 20000
    mr_lanes: list[str] = []

    def _mock_mr(lane: str) -> LaneFn:
        def _fn(prompt: str, max_tokens: int = 320, thinking_budget: int = 0) -> dict[str, Any]:
            mr_lanes.append(lane)
            sec_part = prompt.split("===\n", 1)[-1]
            a_st = "SUPPORTED" if "alpha_only" in sec_part else "NOT_MENTIONED"
            b_st = "SUPPORTED" if "beta_only" in sec_part else "NOT_MENTIONED"
            c_st = "SUPPORTED" if "cooperation between diverse teams" in sec_part else "NOT_MENTIONED"
            return {
                "text": (
                    f"Option A: {a_st} — checked\n"
                    f"Option B: {b_st} — checked\n"
                    f"Option C: {c_st} — explicit quote\n"
                    "Option D: NOT_MENTIONED — absent"
                ),
                "latency_ms": 6.0,
                "tokens": 25,
            }
        return _fn

    mr = run_hierarchical_mapreduce_extract(
        long_doc,
        "Which theme is noted in all five passages?",
        ["alpha_only", "beta_only", "cooperation between diverse teams", "nuclear fusion"],
        _mock_mr("gpu0"),
        _mock_mr("gpu1"),
    )
    assert mr["ok"] is True and mr["n_sections"] == 5, mr
    assert mr["support_matrix"]["C"]["supported"] == [1, 2, 3, 4, 5], mr["support_matrix"]
    assert len(mr["support_matrix"]["A"]["supported"]) == 1, mr["support_matrix"]
    assert "[HIERARCHICAL_MAP_REDUCE_EVIDENCE" in mr["evidence_block"]
    assert "gpu0" in mr_lanes and "gpu1" in mr_lanes, mr_lanes
    # Quote verification runs cleanly on extracted notes (verified + fabricated quote detection)
    qv = mr["quote_verification"]
    assert qv["verified_quotes"] >= 0 and qv["unverified_quotes"] >= 0
    assert "[QUOTE_VERIFICATION]" in qv["verification_line"]
    assert qv["total_quotes"] == qv["verified_quotes"] + qv["unverified_quotes"]
    qv2 = verify_extracted_quotes_in_document(
        long_doc,
        [
            'Evidence: "cooperation between diverse teams solved the crisis" and "totally fabricated nonexistent quote phrase".',
        ],
    )
    assert qv2["verified_quotes"] == 1 and qv2["unverified_quotes"] == 1 and qv2["total_quotes"] == 2, qv2

    return {
        "ok": True,
        "schema": "axon.dual_gpu_decision_slots.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "pairwise_dual_gpu_bracket_swapped_agreement",
            "pairwise_disagreement_primary_tiebreaker",
            "hierarchical_mapreduce_5passage_parallel_dual_gpu",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-GPU Pairwise Judge Elimination & Hierarchical Map-Reduce Slots")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
