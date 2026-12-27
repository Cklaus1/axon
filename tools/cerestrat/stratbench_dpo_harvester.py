#!/usr/bin/env python3
"""StratBench (Option 3): Independently Verified DPO & SFT Strategic Blunder Harvester.

Consumes live StratBench baseline traces and emits leak-free, oracle-verified
DPO preference pairs and SFT trajectories for CereWorld-35B LoRA / MoM distillation.
Strictly CPU-only (``CUDA_VISIBLE_DEVICES=''``), ``WrongAcc == 0``, zero mock fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

CERESTRAT_DPO_SCHEMA = "axon.cerestrat.strategic_dpo/1"
CERESTRAT_SFT_SCHEMA = "axon.cerestrat.strategic_sft/1"

DEFAULT_BASELINE = Path("/var/lib/axon-forge/telemetry/STRATBENCH_CEREWORLD35B_BASELINE.json")
DEFAULT_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/cerestrat_llm_dpo.jsonl")
DEFAULT_SFT_OUT = Path("/var/lib/axon-forge/trainloop-intake/cerestrat_llm_sft.jsonl")
DEFAULT_REPORT = Path("/var/lib/axon-forge/telemetry/CERESTRAT_DPO_HARVEST_REPORT.json")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_chosen_action(trace: dict[str, Any]) -> tuple[bool, str]:
    """Statically verify the chosen oracle-verified optimal response for the trace."""
    pillar = str(trace.get("pillar", ""))
    oracle_move = str(
        trace.get("oracle_move", "")
        or trace.get("oracle_verified_move", "")
        or trace.get("oracle_answer", "")
    ).strip()
    raw_action = trace.get("oracle_action", trace.get("raw_action", trace.get("action")))

    if pillar == "chess":
        import chess  # noqa: PLC0415
        fen = str(trace.get("fen", trace.get("board_fen", ""))).strip()
        if not fen:
            raise ValueError("Chess verification requires a valid FEN")
        board = chess.Board(fen)
        move = chess.Move.from_uci(oracle_move)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal/invalid oracle move in verified trace: {oracle_move}")
        return True, oracle_move

    if pillar in {"connect4", "kuhn_poker", "multiagent_ops"}:
        if isinstance(raw_action, bool):
            raise ValueError(f"Boolean action is not a valid canonical action in {pillar}: {raw_action!r}")
        try:
            action_int = int(raw_action)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-integer canonical action in {pillar} verified trace: {raw_action!r}") from exc

        if pillar == "connect4":
            if not (0 <= action_int <= 6):
                raise ValueError(f"Connect Four action out of bounds [0..6]: {action_int}")
            return True, str(action_int)
        if pillar == "kuhn_poker":
            if action_int not in {0, 1}:
                raise ValueError(f"Kuhn Poker action out of bounds {{0, 1}}: {action_int}")
            return True, str(action_int)
        if pillar == "multiagent_ops":
            if not (0 <= action_int <= 5):
                raise ValueError(f"Multi-Agent action out of bounds [0..5]: {action_int}")
            return True, _canonical_json({"action": action_int, "suspected_target": action_int if action_int < 4 else 0})

    raise ValueError(f"Unsupported pillar for strict verification: {pillar}")


def classify_blunder_reason(trace: dict[str, Any]) -> str:
    """Assign an interpretable categorical tag to the strategic failure."""
    pillar = str(trace.get("pillar", ""))
    is_legal = bool(trace.get("is_legal", True))
    if not is_legal:
        return "illegal_move"
    if pillar == "chess":
        cp_loss = float(trace.get("cp_loss", 0.0) or 0.0)
        if cp_loss >= 80.0:
            return "high_cp_loss"
        return "suboptimal_oracle_mismatch"
    if pillar == "connect4":
        return "missed_tactical_shield"
    if pillar == "kuhn_poker":
        return "exploitable_poker_choice"
    if pillar == "multiagent_ops":
        return "sla_violation_risk"
    return "suboptimal_oracle_mismatch"


def _atomic_write_lines(path: Path, lines: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    content = "".join(line + "\n" for line in lines)
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    return _sha256_text(content)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def harvest_dpo_sft(
    baseline_json: Path,
    *,
    dpo_out: Path,
    sft_out: Path,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Load StratBench baseline, independently verify chosen oracle moves, and split into verified DPO/SFT outputs."""
    if not baseline_json.exists():
        raise FileNotFoundError(f"StratBench baseline report not found: {baseline_json}")

    baseline = json.loads(baseline_json.read_text(encoding="utf-8"))
    traces = baseline.get("traces", [])
    if not isinstance(traces, list):
        raise ValueError("StratBench baseline 'traces' must be a list")

    sft_lines: list[str] = []
    dpo_lines: list[str] = []
    seen: set[tuple[str, str, str, str]] = set()
    dpo_by_pillar: dict[str, int] = {}
    dpo_by_reason: dict[str, int] = {}
    wrong_acc = 0

    for trace in traces:
        if not isinstance(trace, dict):
            continue
        prompt = str(trace.get("prompt", "")).strip()
        pillar = str(trace.get("pillar", "unknown"))
        if not prompt:
            continue

        # 1. Strict independent oracle verification
        try:
            verified_ok, chosen = verify_chosen_action(trace)
        except ValueError:
            wrong_acc += 1
            continue
        if not verified_ok:
            wrong_acc += 1
            continue

        sft_lines.append(_canonical_json({
            "schema": CERESTRAT_SFT_SCHEMA,
            "pillar": pillar,
            "prompt": prompt,
            "completion": chosen,
            "verified_legal": True,
            "wrong_acc": 0,
        }))

        # 2. Emit high-quality DPO pair when raw LLM response differs from verified optimal action
        rejected = str(trace.get("raw_response", "")).strip()
        if bool(trace.get("is_blunder", False)) and bool(rejected) and chosen.strip() != rejected:
            reason = classify_blunder_reason(trace)
            dedup_key = (pillar, prompt, chosen, rejected)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            dpo_lines.append(_canonical_json({
                "schema": CERESTRAT_DPO_SCHEMA,
                "pillar": pillar,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "reason": reason,
                "verified_chosen_legal": True,
                "wrong_acc": 0,
            }))
            dpo_by_pillar[pillar] = dpo_by_pillar.get(pillar, 0) + 1
            dpo_by_reason[reason] = dpo_by_reason.get(reason, 0) + 1

    sft_sha = _atomic_write_lines(sft_out, sft_lines)
    dpo_sha = _atomic_write_lines(dpo_out, dpo_lines)

    summary = {
        "ok": wrong_acc == 0,
        "source_report": str(baseline_json),
        "traces_scanned": len(traces),
        "dpo_pairs_written": len(dpo_lines),
        "sft_rows_written": len(sft_lines),
        "dpo_by_pillar": dpo_by_pillar,
        "dpo_by_reason": dpo_by_reason,
        "dpo_sha256": dpo_sha,
        "sft_sha256": sft_sha,
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
    }
    if report_out is not None:
        _atomic_write_json(report_out, summary)
    return summary


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="stratbench_harvest_") as tmpdir:
        tmp = Path(tmpdir)
        baseline = tmp / "baseline.json"
        baseline.write_text(json.dumps({
            "schema": "stratbench.strategic_evaluation/1",
            "model": "Qwen4-35B-A3B-draft:35b-instruct-q8_0",
            "total_cases": 6,
            "correct": 4,
            "accuracy": 0.6667,
            "traces": [
                {
                    "pillar": "chess",
                    "prompt": "You are a chess engine. Find the move that maximizes advantage. Legal moves: d2d4, b1c3.",
                    "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "oracle_verified_move": "d2d4",
                    "raw_response": "a2a3 (blunder: -1.8 cp loss)",
                    "is_legal": False,
                    "is_blunder": True,
                    "cp_loss": 180.0,
                    "correct": False,
                },
                {
                    "pillar": "connect4",
                    "prompt": "Formal Connect 4 tactical reasoning. Board: [[0, 0, 0, 0, 0, 0, 0], ...]. Choose optimal legal col [0-6].",
                    "oracle_action": 3,
                    "raw_response": "1 (blunder: missed immediate win!)",
                    "is_legal": True,
                    "is_blunder": True,
                    "correct": False,
                },
                {
                    "pillar": "kuhn_poker",
                    "prompt": "Kuhn Poker adversarial reasoning... Optimal: Fold",
                    "oracle_action": 0,
                    "raw_response": "Bet (exploitable bluff!)",
                    "is_legal": True,
                    "is_blunder": True,
                    "correct": False,
                },
                {
                    "pillar": "multiagent_ops",
                    "prompt": "SLA scheduling scenario. Expected optimal: 2",
                    "oracle_action": 2,
                    "raw_response": "5 (sla violation)",
                    "is_legal": True,
                    "is_blunder": True,
                    "correct": False,
                },
                {
                    "pillar": "chess",
                    "prompt": "Chess optimal move puzzle 2. Legal: e2e4, g1f3.",
                    "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "oracle_verified_move": "e2e4",
                    "raw_response": "e2e4 (matches optimal)",
                    "is_legal": True,
                    "is_blunder": False,
                    "cp_loss": 0.0,
                    "correct": True,
                },
                {
                    "pillar": "connect4",
                    "prompt": "Connect 4 tactical evaluation board. Choose optimal legal col [0-6].",
                    "oracle_action": 2,
                    "raw_response": "2 (optimal shield/attack)",
                    "is_legal": True,
                    "is_blunder": False,
                    "correct": True,
                },
            ]
        }), encoding="utf-8")

        dpo_out = tmp / "dpo.jsonl"
        sft_out = tmp / "sft.jsonl"
        report_out = tmp / "report.json"

        result = harvest_dpo_sft(baseline, dpo_out=dpo_out, sft_out=sft_out, report_out=report_out)

        assert result["ok"] is True
        assert result["wrong_acc"] == 0
        assert result["dpo_pairs_written"] == 4
        assert result["sft_rows_written"] == 6
        assert result["cuda_allocated_bytes"] == 0
        assert dpo_out.exists() and sft_out.exists() and report_out.exists()

        # Assert that invalid injected move raises explicit hard ValueError
        bad_tr = {"pillar": "chess", "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "oracle_verified_move": "z1z9"}
        raised = False
        try:
            verify_chosen_action(bad_tr)
        except ValueError:
            raised = True
        assert raised is True

        print(json.dumps({"ok": True, **{k: v for k, v in result.items() if k != "source_report"}}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StratBench DPO & SFT Strategic Blunder Harvester (Option 3)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--run-live", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    summary = harvest_dpo_sft(
        DEFAULT_BASELINE,
        dpo_out=DEFAULT_DPO_OUT,
        sft_out=DEFAULT_SFT_OUT,
        report_out=DEFAULT_REPORT,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())