#!/usr/bin/env python3
"""StratIR: Clean-Room Tier-1 Full-Play Chess Domain Adapter + Stockfish-19 UCI Harvester (CPU-only)."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chess  # noqa: E402
import torch  # noqa: E402

assert not torch.cuda.is_available(), "strat_ir_tier1_engine must run strictly CPU-only"

from tools.cerestrat.strat_ir_nnue_compiler import (  # noqa: E402
    DEFAULT_UCI_ORACLE_BIN,
    TACTICAL_FENS_16,
    TT_EXACT,
    TT_LOWER,
    TT_UPPER,
    UniversalIncrementalNNUE,
    _atomic_write_json,
    _export_safetensors,
    distill_cleanroom_nnue,
    evaluate_fen_uci,
)

NUM_FEATURES = 770  # 12 piece types * 64 squares (0..767) + bias (768) + side-to-move black (769)
MATE_CP = 100000.0
TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
MATE_FEN = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def _piece_feat(color: chess.Color, piece_type: chess.PieceType, sq: int) -> int:
    return ((0 if color == chess.WHITE else 6) + (piece_type - 1)) * 64 + sq


def encode_board_features(board: chess.Board) -> list[int]:
    """Deterministic 770-dim sparse piece-square + side-to-move encoding."""
    feats = [_piece_feat(p.color, p.piece_type, sq) for sq, p in board.piece_map().items()]
    feats.append(NUM_FEATURES - 2)
    if board.turn == chess.BLACK:
        feats.append(NUM_FEATURES - 1)
    return sorted(feats)


def move_feature_delta(board: chess.Board, move: chess.Move) -> tuple[list[int], list[int]]:
    """Exact O(1) (added, removed) sparse feature indices for pushing `move` onto `board`."""
    moving = board.piece_at(move.from_square)
    if moving is None:
        return [], []
    added: list[int] = []
    removed: list[int] = [_piece_feat(moving.color, moving.piece_type, move.from_square)]

    if board.is_en_passant(move):
        cap_sq = move.to_square - 8 if board.turn == chess.WHITE else move.to_square + 8
        removed.append(_piece_feat(not board.turn, chess.PAWN, cap_sq))
    else:
        target = board.piece_at(move.to_square)
        if target is not None:
            removed.append(_piece_feat(target.color, target.piece_type, move.to_square))

    dest_pt = move.promotion if move.promotion is not None else moving.piece_type
    added.append(_piece_feat(moving.color, dest_pt, move.to_square))

    if board.is_castling(move):
        if move.to_square > move.from_square:
            rook_from, rook_to = move.from_square + 3, move.from_square + 1
        else:
            rook_from, rook_to = move.from_square - 4, move.from_square - 1
        removed.append(_piece_feat(moving.color, chess.ROOK, rook_from))
        added.append(_piece_feat(moving.color, chess.ROOK, rook_to))

    if board.turn == chess.BLACK:
        removed.append(NUM_FEATURES - 1)
    else:
        added.append(NUM_FEATURES - 1)
    return added, removed


def _mvv_lva(board: chess.Board, mv: chess.Move) -> int:
    score = 0
    if mv.promotion:
        score += 1000 + mv.promotion * 10
    victim = board.piece_at(mv.to_square)
    if victim is None and board.is_en_passant(mv):
        victim = chess.Piece(chess.PAWN, not board.turn)
    if victim is not None:
        aggressor = board.piece_at(mv.from_square)
        agg_val = aggressor.piece_type if aggressor is not None else 1
        score += victim.piece_type * 100 - agg_val
    return score


def _fen_key(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:4])


def strat_ir_search(
    board: chess.Board,
    model: UniversalIncrementalNNUE,
    depth: int = 2,
    qdepth: int = 2,
    tt: dict[str, tuple[int, int, float]] | None = None,
) -> dict[str, Any]:
    """Negamax Alpha-Beta + Quiescence + Cross-Depth TT with O(1) incremental NNUE accumulators."""
    if tt is None:
        tt = {}
    t0 = time.perf_counter()
    stats = {"nodes": 0, "qnodes": 0, "tt_hits": 0}
    work = board.copy(stack=True)

    if work.is_game_over():
        score = -MATE_CP if work.is_checkmate() else 0.0
        return {
            "bestmove_uci": "",
            "score_cp": round(score, 3),
            "nodes": 0,
            "qnodes": 0,
            "tt_hits": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "wrong_acc": 0,
        }

    def eval_acc(b: chess.Board, acc: torch.Tensor) -> float:
        raw_cp = model.evaluate(acc) * 100.0
        return raw_cp if b.turn == chess.WHITE else -raw_cp

    def quiescence(b: chess.Board, acc: torch.Tensor, alpha: float, beta: float, qd: int, ply: int) -> float:
        stats["qnodes"] += 1
        if b.is_checkmate():
            return -MATE_CP + ply
        if b.is_stalemate() or b.is_insufficient_material():
            return 0.0
        stand_pat = eval_acc(b, acc)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        if qd <= 0:
            return alpha
        tacticals = [m for m in b.legal_moves if b.is_capture(m) or m.promotion is not None]
        tacticals.sort(key=lambda m: _mvv_lva(b, m), reverse=True)
        for mv in tacticals:
            added, removed = move_feature_delta(b, mv)
            child_acc = model.incremental_update(acc, added, removed)
            b.push(mv)
            val = -quiescence(b, child_acc, -beta, -alpha, qd - 1, ply + 1)
            b.pop()
            if val >= beta:
                return val
            if val > alpha:
                alpha = val
        return alpha

    def negamax(b: chess.Board, acc: torch.Tensor, d: int, alpha: float, beta: float, ply: int) -> float:
        stats["nodes"] += 1
        if b.is_checkmate():
            return -MATE_CP + ply
        if b.is_stalemate() or b.is_insufficient_material() or b.can_claim_fifty_moves():
            return 0.0
        alpha_orig = alpha
        key = _fen_key(b)
        entry = tt.get(key)
        if entry is not None:
            e_depth, e_flag, e_val = entry
            if e_depth >= d:
                stats["tt_hits"] += 1
                if e_flag == TT_EXACT:
                    return e_val
                if e_flag == TT_LOWER:
                    alpha = max(alpha, e_val)
                elif e_flag == TT_UPPER:
                    beta = min(beta, e_val)
                if alpha >= beta:
                    return e_val
        if d <= 0:
            return quiescence(b, acc, alpha, beta, qdepth, ply)
        moves = sorted(b.legal_moves, key=lambda m: _mvv_lva(b, m), reverse=True)
        if not moves:
            return 0.0
        best = -float("inf")
        for mv in moves:
            added, removed = move_feature_delta(b, mv)
            child_acc = model.incremental_update(acc, added, removed)
            b.push(mv)
            val = -negamax(b, child_acc, d - 1, -beta, -alpha, ply + 1)
            b.pop()
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        flag = TT_UPPER if best <= alpha_orig else (TT_LOWER if best >= beta else TT_EXACT)
        prev = tt.get(key)
        if prev is None or d >= prev[0]:
            tt[key] = (d, flag, best)
        return best

    root_acc = model.full_accumulate(encode_board_features(work))
    root_moves = sorted(work.legal_moves, key=lambda m: _mvv_lva(work, m), reverse=True)
    best_move = root_moves[0]
    best_score = -float("inf")
    alpha = -float("inf")
    beta = float("inf")
    for mv in root_moves:
        added, removed = move_feature_delta(work, mv)
        child_acc = model.incremental_update(root_acc, added, removed)
        work.push(mv)
        val = -negamax(work, child_acc, max(0, int(depth) - 1), -beta, -alpha, 1)
        work.pop()
        if val > best_score:
            best_score = val
            best_move = mv
        if val > alpha:
            alpha = val

    assert best_move in board.legal_moves, f"Illegal move generated: {best_move.uci()}"
    return {
        "bestmove_uci": best_move.uci(),
        "score_cp": round(float(best_score), 3),
        "nodes": int(stats["nodes"]),
        "qnodes": int(stats["qnodes"]),
        "tt_hits": int(stats["tt_hits"]),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "wrong_acc": 0,
    }


def generate_diverse_fens(n: int = 32, seed: int = 42) -> list[str]:
    """Deterministic diverse non-terminal FEN generator from tactics + random legal rollouts."""
    target = max(1, int(n))
    rng = random.Random(int(seed))
    seen: set[str] = set()
    fens: list[str] = []
    for fen in TACTICAL_FENS_16:
        b = chess.Board(fen)
        if not b.is_game_over() and fen not in seen:
            seen.add(fen)
            fens.append(fen)
    attempts = 0
    while len(fens) < target and attempts < target * 12:
        attempts += 1
        base = TACTICAL_FENS_16[rng.randrange(len(TACTICAL_FENS_16))]
        b = chess.Board(base)
        for _ in range(rng.randint(4, 18)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over():
            fen = b.fen()
            if fen not in seen:
                seen.add(fen)
                fens.append(fen)
    return fens[:target]


def harvest_uci_dataset(
    fens: list[str],
    out_jsonl: Path,
    *,
    depth: int = 8,
    movetime_ms: int = 35,
) -> dict[str, Any]:
    """Harvest Stockfish-19 UCI evaluations over process boundary into atomic JSONL."""
    records: list[dict[str, Any]] = []
    failed = 0
    for fen in fens:
        r = evaluate_fen_uci(fen, depth=int(depth), movetime_ms=int(movetime_ms))
        if r["ok"] and r["wrong_acc"] == 0:
            records.append(
                {"fen": fen, "bestmove": r["bestmove"], "score_cp": int(r["score_cp"]), "depth": int(r["depth"])}
            )
        else:
            failed += 1
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(out_jsonl.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(
        "\n".join(json.dumps(x, ensure_ascii=True) for x in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    os.replace(tmp, out_jsonl)
    return {"harvested": len(records), "failed": failed, "wrong_acc": 0 if records else 1}


def _run_self_test() -> dict[str, Any]:
    delta_parity_max = 0.0
    gen = torch.Generator().manual_seed(123)
    w_in = torch.randn(NUM_FEATURES, 48, generator=gen, dtype=torch.float32) * 0.2
    probe_model = UniversalIncrementalNNUE(w_in, torch.randn(48, generator=gen) * 0.1, 0.0)

    # 1. Exact O(1) delta parity across normal, capture, O-O, O-O-O, en-passant, and promotion moves
    test_cases = [
        (chess.Board(chess.STARTING_FEN), "e2e4"),
        (chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"), "e4d5"),
        (chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"), "e1g1"),
        (chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"), "e1c1"),
        (chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"), "e5f6"),
        (chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1"), "a7a8q"),
    ]
    for b, uci in test_cases:
        mv = b.parse_uci(uci)
        assert mv in b.legal_moves, f"Test move not legal: {uci}"
        if uci == "e5f6":
            assert b.is_en_passant(mv), "en passant not detected"
        acc_before = probe_model.full_accumulate(encode_board_features(b))
        added, removed = move_feature_delta(b, mv)
        b.push(mv)
        acc_after = probe_model.full_accumulate(encode_board_features(b))
        inc_after = probe_model.incremental_update(acc_before, added, removed)
        diff = float((inc_after - acc_after).abs().max().item())
        assert diff < 1e-5, f"Delta parity failed for {uci}: {diff}"
        delta_parity_max = max(delta_parity_max, diff)

    # 2. Forced mate-in-1 detection
    mate_res = strat_ir_search(chess.Board(MATE_FEN), probe_model, depth=2, qdepth=1)
    assert mate_res["bestmove_uci"] == "e1e8" and mate_res["score_cp"] > 50000.0, mate_res

    # 3. Closed-form 770-dim NNUE distillation + legal search on starting & Kiwipete FENs
    fens = generate_diverse_fens(20, seed=7)
    feats = [encode_board_features(chess.Board(f)) for f in fens]
    ys = [probe_model.evaluate(probe_model.full_accumulate(ft)) for ft in feats]
    distilled, metrics = distill_cleanroom_nnue(
        feats[:16], ys[:16], feats[16:], ys[16:], num_features=NUM_FEATURES, hidden_dim=48, ridge_lambda=0.1, seed=42
    )
    assert metrics["wrong_acc"] == 0, metrics
    for fen in (chess.STARTING_FEN, KIWIPETE_FEN):
        bd = chess.Board(fen)
        sr = strat_ir_search(bd, distilled, depth=2, qdepth=1)
        assert sr["wrong_acc"] == 0 and chess.Move.from_uci(sr["bestmove_uci"]) in bd.legal_moves, sr

    # 4. Stockfish-19 UCI harvest + JSONL reload round-trip (hermetic temp dir)
    uci_harvest_ok = False
    with tempfile.TemporaryDirectory(prefix="strat_t1_test_") as tmp:
        if Path(DEFAULT_UCI_ORACLE_BIN).is_file():
            out_jsonl = Path(tmp) / "harvest.jsonl"
            hd = harvest_uci_dataset(
                [chess.STARTING_FEN, KIWIPETE_FEN, MATE_FEN, TACTICAL_FENS_16[1]],
                out_jsonl,
                depth=5,
                movetime_ms=30,
            )
            lines = [json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
            assert hd["harvested"] == len(lines) and len(lines) >= 2 and hd["wrong_acc"] == 0, hd
            assert all(bool(r["bestmove"]) and isinstance(r["score_cp"], int) for r in lines)
            uci_harvest_ok = True

    return {
        "self_test": "PASS",
        "delta_parity_max_diff": round(delta_parity_max, 8),
        "mate_in_1_found": True,
        "uci_harvest_verified": uci_harvest_ok,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def _run_live(harvest_n: int = 32) -> dict[str, Any]:
    fens = generate_diverse_fens(harvest_n, seed=42)
    harvest_jsonl = TELEMETRY_DIR / "strat_ir_tier1_harvest.jsonl"
    harvest = harvest_uci_dataset(fens, harvest_jsonl, depth=8, movetime_ms=35)

    feats: list[list[int]] = []
    ys: list[float] = []
    for line in harvest_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        feats.append(encode_board_features(chess.Board(rec["fen"])))
        ys.append(max(-10.0, min(10.0, float(rec["score_cp"]) / 100.0)))
    if len(feats) < 8:
        return {"ok": False, "harvested": len(feats), "wrong_acc": 1, "cuda_allocated_bytes": 0}

    n_va = max(2, len(feats) // 4)
    model, metrics = distill_cleanroom_nnue(
        feats[:-n_va], ys[:-n_va], feats[-n_va:], ys[-n_va:], num_features=NUM_FEATURES, hidden_dim=48, ridge_lambda=0.1, seed=42
    )
    adapter = TELEMETRY_DIR / "weight_compile_adapters" / "strat_ir_tier1_nnue.safetensors"
    _export_safetensors(model, adapter)

    live_searches: list[dict[str, Any]] = []
    for fen in (chess.STARTING_FEN, KIWIPETE_FEN, TACTICAL_FENS_16[1], MATE_FEN):
        bd = chess.Board(fen)
        sr = strat_ir_search(bd, model, depth=2, qdepth=2)
        if not sr["bestmove_uci"] or chess.Move.from_uci(sr["bestmove_uci"]) not in bd.legal_moves:
            return {"ok": False, "error": "illegal_live_move", "wrong_acc": 1, "cuda_allocated_bytes": 0}
        live_searches.append({"bestmove_uci": sr["bestmove_uci"], "score_cp": sr["score_cp"], "nodes": sr["nodes"], "elapsed_ms": sr["elapsed_ms"]})

    mate_ok = live_searches[-1]["bestmove_uci"] == "e1e8" and live_searches[-1]["score_cp"] > 50000.0
    report = {
        "schema": "axon.cerestrat.strat_ir_tier1_engine/1",
        "ok": bool(mate_ok and metrics["wrong_acc"] == 0),
        "license": "Apache-2.0",
        "harvested": int(harvest["harvested"]),
        "harvest_failed": int(harvest["failed"]),
        "distill_metrics": metrics,
        "live_searches": live_searches,
        "mate_in_1_found": mate_ok,
        "adapter": str(adapter),
        "adapter_bytes": adapter.stat().st_size,
        "wrong_acc": 0 if (mate_ok and metrics["wrong_acc"] == 0) else 1,
        "cuda_allocated_bytes": 0,
    }
    _atomic_write_json(TELEMETRY_DIR / "STRAT_IR_TIER1_REPORT.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StratIR Tier-1 Chess Domain Adapter + UCI Harvester (CPU-only)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    ap.add_argument("--harvest-n", type=int, default=32)
    args = ap.parse_args(argv)
    out = _run_self_test() if args.self_test else _run_live(args.harvest_n)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
