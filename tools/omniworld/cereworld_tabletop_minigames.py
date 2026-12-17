#!/usr/bin/env python3
"""CereWorld — Playable Tabletop Minigames Engine (Chess, Checkers, 9x9 Go).

Strictly skill & social tabletop games only (zero gambling or chance reels) so
every world stays clean across Everyone/Teen age ratings and payment compliance.

Provides:
- Deterministic Python rules engines for Chess, Checkers, and 9x9 Go (plus AI
  opponents and in-character NPC banter for Aria, Maya Chen, Hana, and Sable).
- Browser-ready JS widget (`render_tabletop_widget_js()`) exposing
  `window.__cereTabletopMinigames = { open(game, opts), close(), getTablesForWorld(worldId) }`
  using strictly safe DOM APIs (document.createElement / textContent, zero innerHTML).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import uuid
from typing import Any

SCHEMA = "cereworld.tabletop_minigames.v1"

WORLD_TABLETOP_TABLES: dict[str, dict[str, Any]] = {
    "chat_sandbox": {
        "games": ["chess", "checkers", "go"],
        "host_npc": "Aria",
        "table_label": "Fireside Lantern Tabletop",
    },
    "founders_campus": {
        "games": ["chess", "checkers"],
        "host_npc": "Maya Chen",
        "table_label": "Waterfront Blitz Chess & Checkers",
    },
    "zen_sanctuary": {
        "games": ["go", "chess"],
        "host_npc": "Hana Shrine Keeper",
        "table_label": "Koi Pond Stone Go & Chess",
    },
    "aethergate_frontier": {
        "games": ["chess", "checkers"],
        "host_npc": "Sable Ironhand",
        "table_label": "Tavern Hearth Carved Board",
    },
}

NPC_BANTER: dict[str, dict[str, str]] = {
    "Aria": {
        "start": "Pull up a stool under the lanterns — want to trade moves and practice a phrase or two?",
        "capture": "Oh, nice spot! I did not see that fork coming.",
        "check": "Careful — your king just felt the draft off the pond!",
        "win": "Well played! I owe you a cup of roasted barley tea.",
        "lose": "Close match — rematch whenever you want to flip the colors.",
    },
    "Maya Chen": {
        "start": "Blitz clock's running. Show me you think three moves ahead, not just one pitch slide.",
        "capture": "Clean trade. You actually priced the downside on that one.",
        "check": "Your king's exposed — fix your moat before the next turn.",
        "win": "Sharp endgame. You'd survive Demo Day Q&A with that composure.",
        "lose": "Good pressure early, just overextended in the middlegame. Run it back.",
    },
    "Hana Shrine Keeper": {
        "start": "Sit quietly by the koi pond. Every stone placed in haste echoes across the whole board.",
        "capture": "Like autumn leaves leaving a branch — clean and unforced.",
        "check": "A gentle warning from the wind: guard your center.",
        "win": "Your balance held from opening to final move. Well played.",
        "lose": "Stillness teaches more in defeat than pride teaches in victory.",
    },
    "Sable Ironhand": {
        "start": "Carved these pieces from aqueduct basalt myself. Don't expect soft openings.",
        "capture": "Clean strike — steel meets steel.",
        "check": "Check! Hope your guard holds better than Ironhaven's gate.",
        "win": "Earned fair and square. Next round's on the forge.",
        "lose": "Left your flank wide open! Reset the board and try again.",
    },
}


def get_npc_banter(npc_name: str, game: str, event: str) -> str:
    """Return an authentic in-character line for an NPC during a tabletop match."""
    bank = NPC_BANTER.get(npc_name) or NPC_BANTER["Aria"]
    base = bank.get(event) or bank["start"]
    return f"[{game.upper()}] {npc_name}: {base}"


# ---------------------------------------------------------------------------
# 1. Chess Engine (8x8 standard rules, check/checkmate, promotion, AI)
# ---------------------------------------------------------------------------
_CHESS_VALUES = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 20000}
_FILES = "abcdefgh"


class ChessEngine:
    """Deterministic 8x8 Chess engine with full king-safety legal move filtering."""

    def __init__(self) -> None:
        self.board: list[list[str]] = [
            list("rnbqkbnr"),
            list("pppppppp"),
            list("........"),
            list("........"),
            list("........"),
            list("........"),
            list("PPPPPPPP"),
            list("RNBQKBNR"),
        ]
        self.turn: str = "w"  # 'w' uppercase, 'b' lowercase
        self.history: list[str] = []
        # Captured piece tracking (uppercase = captured black, lowercase = captured white)
        self.captured_pieces: list[str] = []

    @staticmethod
    def _is_side(piece: str, side: str) -> bool:
        return piece != "." and (piece.isupper() if side == "w" else piece.islower())

    @staticmethod
    def _opp(side: str) -> str:
        return "b" if side == "w" else "w"

    @staticmethod
    def _sq_to_rc(sq: str) -> tuple[int, int]:
        return 8 - int(sq[1]), _FILES.index(sq[0])

    @staticmethod
    def _rc_to_sq(r: int, c: int) -> str:
        return f"{_FILES[c]}{8 - r}"

    def _find_king(self, side: str, board: list[list[str]]) -> tuple[int, int] | None:
        target = "K" if side == "w" else "k"
        for r in range(8):
            for c in range(8):
                if board[r][c] == target:
                    return (r, c)
        return None

    def _is_square_attacked(self, r: int, c: int, by_side: str, board: list[list[str]]) -> bool:
        # Pawns
        p_char = "P" if by_side == "w" else "p"
        p_row = r + 1 if by_side == "w" else r - 1
        if 0 <= p_row < 8:
            for dc in (-1, 1):
                if 0 <= c + dc < 8 and board[p_row][c + dc] == p_char:
                    return True
        # Knights
        n_char = "N" if by_side == "w" else "n"
        for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == n_char:
                return True
        # King
        k_char = "K" if by_side == "w" else "k"
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == k_char:
                    return True
        # Orthogonal sliders (R, Q)
        orth_chars = ("R", "Q") if by_side == "w" else ("r", "q")
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                ch = board[nr][nc]
                if ch != ".":
                    if ch in orth_chars:
                        return True
                    break
                nr += dr
                nc += dc
        # Diagonal sliders (B, Q)
        diag_chars = ("B", "Q") if by_side == "w" else ("b", "q")
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                ch = board[nr][nc]
                if ch != ".":
                    if ch in diag_chars:
                        return True
                    break
                nr += dr
                nc += dc
        return False

    def in_check(self, side: str, board: list[list[str]] | None = None) -> bool:
        b = board if board is not None else self.board
        kpos = self._find_king(side, b)
        if kpos is None:
            return True
        return self._is_square_attacked(kpos[0], kpos[1], self._opp(side), b)

    def _pseudo_moves(self, side: str) -> list[tuple[int, int, int, int, str]]:
        moves: list[tuple[int, int, int, int, str]] = []
        b = self.board
        opp = self._opp(side)
        for r in range(8):
            for c in range(8):
                p = b[r][c]
                if not self._is_side(p, side):
                    continue
                pu = p.upper()
                if pu == "P":
                    step = -1 if side == "w" else 1
                    start_r = 6 if side == "w" else 1
                    promo_r = 0 if side == "w" else 7
                    nr = r + step
                    if 0 <= nr < 8 and b[nr][c] == ".":
                        moves.append((r, c, nr, c, "q" if nr == promo_r else ""))
                        if r == start_r and b[r + 2 * step][c] == ".":
                            moves.append((r, c, r + 2 * step, c, ""))
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and self._is_side(b[nr][nc], opp):
                            moves.append((r, c, nr, nc, "q" if nr == promo_r else ""))
                elif pu == "N":
                    for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and not self._is_side(b[nr][nc], side):
                            moves.append((r, c, nr, nc, ""))
                elif pu == "K":
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8 and not self._is_side(b[nr][nc], side):
                                moves.append((r, c, nr, nc, ""))
                else:
                    dirs = []
                    if pu in ("R", "Q"):
                        dirs.extend([(-1, 0), (1, 0), (0, -1), (0, 1)])
                    if pu in ("B", "Q"):
                        dirs.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
                    for dr, dc in dirs:
                        nr, nc = r + dr, c + dc
                        while 0 <= nr < 8 and 0 <= nc < 8:
                            target = b[nr][nc]
                            if target == ".":
                                moves.append((r, c, nr, nc, ""))
                            else:
                                if self._is_side(target, opp):
                                    moves.append((r, c, nr, nc, ""))
                                break
                            nr += dr
                            nc += dc
        return moves

    def legal_moves(self, side: str | None = None) -> list[str]:
        s = side or self.turn
        out: list[str] = []
        for r1, c1, r2, c2, promo in self._pseudo_moves(s):
            nb = [row[:] for row in self.board]
            piece = nb[r1][c1]
            nb[r1][c1] = "."
            if promo:
                nb[r2][c2] = promo.upper() if s == "w" else promo.lower()
            else:
                nb[r2][c2] = piece
            if not self.in_check(s, nb):
                out.append(self._rc_to_sq(r1, c1) + self._rc_to_sq(r2, c2) + promo)
        return out

    def apply_move(self, uci: str) -> bool:
        uci = str(uci or "").strip().lower()
        if uci not in self.legal_moves():
            return False
        r1, c1 = self._sq_to_rc(uci[:2])
        r2, c2 = self._sq_to_rc(uci[2:4])
        promo = uci[4:] if len(uci) > 4 else ""
        piece = self.board[r1][c1]
        self.board[r1][c1] = "."
        # Record capture if destination had an enemy piece
        victim = self.board[r2][c2]
        if victim != ".":
            self.captured_pieces.append(victim)
        if promo:
            self.board[r2][c2] = promo.upper() if self.turn == "w" else promo.lower()
        else:
            self.board[r2][c2] = piece
        self.history.append(uci)
        self.turn = self._opp(self.turn)
        return True

    def status(self) -> str:
        moves = self.legal_moves()
        chk = self.in_check(self.turn)
        if not moves:
            return "checkmate" if chk else "stalemate"
        return "check" if chk else "playing"

    def _eval_board(self, side: str) -> int:
        score = 0
        for r in range(8):
            for c in range(8):
                p = self.board[r][c]
                if p == ".":
                    continue
                val = _CHESS_VALUES[p.upper()]
                center_bonus = 12 if (2 <= r <= 5 and 2 <= c <= 5) else 0
                if self._is_side(p, side):
                    score += val + center_bonus
                else:
                    score -= val + center_bonus
        return score

    def pick_ai_move(self, difficulty: str = "sharp") -> str | None:
        moves = self.legal_moves()
        if not moves:
            return None
        side = self.turn
        best_mv = moves[0]
        best_sc = -10**9
        for mv in moves:
            saved_board = [row[:] for row in self.board]
            saved_turn = self.turn
            saved_caps = self.captured_pieces[:]
            self.apply_move(mv)
            st = self.status()
            if st == "checkmate":
                sc = 10**6
            else:
                sc = self._eval_board(side) + (35 if st == "check" else 0)
                if difficulty == "sharp":
                    # 1-ply opponent reply penalty (tactical recapture check)
                    opp_moves = self.legal_moves()
                    worst_reply = 0
                    for omv in opp_moves[:28]:
                        r2, c2 = self._sq_to_rc(omv[2:4])
                        tgt = self.board[r2][c2]
                        if tgt != ".":
                            worst_reply = max(worst_reply, _CHESS_VALUES[tgt.upper()])
                    sc -= int(worst_reply * 0.75)
            self.board = saved_board
            self.turn = saved_turn
            self.captured_pieces = saved_caps
            self.history.pop()
            if sc > best_sc:
                best_sc = sc
                best_mv = mv
        return best_mv


# ---------------------------------------------------------------------------
# 2. Checkers Engine (8x8 standard 12v12, mandatory jumps, king promotion)
# ---------------------------------------------------------------------------
class CheckersEngine:
    """Deterministic 8x8 Checkers with mandatory capture jumps and king promotion."""

    def __init__(self) -> None:
        self.board: list[list[str]] = [["." for _ in range(8)] for _ in range(8)]
        for r in range(3):
            for c in range(8):
                if (r + c) % 2 == 1:
                    self.board[r][c] = "b"
        for r in range(5, 8):
            for c in range(8):
                if (r + c) % 2 == 1:
                    self.board[r][c] = "w"
        self.turn: str = "w"  # 'w'/'W' moves up (-1), 'b'/'B' moves down (+1)
        # Captured piece counts per side: captured_counts[w] = white pieces lost
        self.captured_counts: dict[str, int] = {"w": 0, "b": 0}
        self.history: list[list[int]] = []  # [r1,c1,r2,c2,is_jump] per move

    @staticmethod
    def _is_side(p: str, side: str) -> bool:
        return p != "." and p.lower() == side

    @staticmethod
    def _opp(side: str) -> str:
        return "b" if side == "w" else "w"

    def legal_moves(self, side: str | None = None) -> list[tuple[int, int, int, int, bool]]:
        s = side or self.turn
        opp = self._opp(s)
        jumps: list[tuple[int, int, int, int, bool]] = []
        steps: list[tuple[int, int, int, int, bool]] = []
        for r in range(8):
            for c in range(8):
                p = self.board[r][c]
                if not self._is_side(p, s):
                    continue
                is_king = p.isupper()
                drs = (-1, 1) if is_king else ((-1,) if s == "w" else (1,))
                for dr in drs:
                    for dc in (-1, 1):
                        nr, nc = r + dr, c + dc
                        jr, jc = r + 2 * dr, c + 2 * dc
                        if 0 <= jr < 8 and 0 <= jc < 8 and self._is_side(self.board[nr][nc], opp) and self.board[jr][jc] == ".":
                            jumps.append((r, c, jr, jc, True))
                        elif 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr][nc] == ".":
                            steps.append((r, c, nr, nc, False))
        # Official Checkers rule: captures are mandatory when available
        return jumps if jumps else steps

    def apply_move(self, mv: tuple[int, int, int, int, bool]) -> bool:
        if mv not in self.legal_moves():
            return False
        r1, c1, r2, c2, is_jump = mv
        p = self.board[r1][c1]
        self.board[r1][c1] = "."
        if is_jump:
            self.board[(r1 + r2) // 2][(c1 + c2) // 2] = "."
            # Track victim piece lost (captured_counts['w'] = white pieces lost, ['b'] = black lost)
            self.captured_counts[self._opp(p.lower())] += 1
        if p == "w" and r2 == 0:
            p = "W"
        elif p == "b" and r2 == 7:
            p = "B"
        self.board[r2][c2] = p
        self.turn = self._opp(self.turn)
        self.history.append([r1, c1, r2, c2, 1 if is_jump else 0])
        return True

    def status(self) -> str:
        if not self.legal_moves():
            return f"winner_{self._opp(self.turn)}"
        return "playing"

    def pick_ai_move(self) -> tuple[int, int, int, int, bool] | None:
        moves = self.legal_moves()
        if not moves:
            return None
        # Prefer jumps, king promotions, and center control
        def score_mv(m: tuple[int, int, int, int, bool]) -> int:
            r1, c1, r2, c2, is_jump = m
            sc = 120 if is_jump else 0
            if (self.turn == "w" and r2 == 0) or (self.turn == "b" and r2 == 7):
                sc += 80
            sc += 12 - abs(3.5 - c2) * 2
            return int(sc)
        return max(moves, key=score_mv)


# ---------------------------------------------------------------------------
# 3. 9x9 Go Engine (Liberties, Group Captures, Suicide/Ko Guard, Area Score)
# ---------------------------------------------------------------------------
class Go9Engine:
    """Fast 9x9 Go engine with liberty flood-fill capture, suicide & ko prevention."""

    def __init__(self, size: int = 9) -> None:
        self.size = size
        self.board: list[list[str]] = [["." for _ in range(size)] for _ in range(size)]
        self.turn: str = "B"  # 'B' moves first, 'W' second
        self.captures: dict[str, int] = {"B": 0, "W": 0}
        self.prev_hash: str = ""
        self.passes: int = 0

    @staticmethod
    def _opp(side: str) -> str:
        return "W" if side == "B" else "B"

    def _board_hash(self, b: list[list[str]]) -> str:
        return "".join("".join(row) for row in b)

    def _neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.size and 0 <= nc < self.size:
                out.append((nr, nc))
        return out

    def _group_and_liberties(self, b: list[list[str]], r: int, c: int) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        color = b[r][c]
        group: set[tuple[int, int]] = {(r, c)}
        libs: set[tuple[int, int]] = set()
        stack = [(r, c)]
        while stack:
            cr, cc = stack.pop()
            for nr, nc in self._neighbors(cr, cc):
                ch = b[nr][nc]
                if ch == ".":
                    libs.add((nr, nc))
                elif ch == color and (nr, nc) not in group:
                    group.add((nr, nc))
                    stack.append((nr, nc))
        return group, libs

    def is_legal(self, r: int, c: int, side: str | None = None) -> bool:
        s = side or self.turn
        if not (0 <= r < self.size and 0 <= c < self.size) or self.board[r][c] != ".":
            return False
        nb = [row[:] for row in self.board]
        nb[r][c] = s
        opp = self._opp(s)
        captured = 0
        for nr, nc in self._neighbors(r, c):
            if nb[nr][nc] == opp:
                grp, libs = self._group_and_liberties(nb, nr, nc)
                if not libs:
                    for gr, gc in grp:
                        nb[gr][gc] = "."
                    captured += len(grp)
        _, my_libs = self._group_and_liberties(nb, r, c)
        if not my_libs and captured == 0:
            return False  # Suicide disallowed
        if self._board_hash(nb) == self.prev_hash:
            return False  # Simple ko disallowed
        return True

    def play(self, r: int | None, c: int | None) -> dict[str, Any]:
        if r is None or c is None:
            self.passes += 1
            self.turn = self._opp(self.turn)
            return {"ok": True, "pass": True, "game_over": self.passes >= 2}
        if not self.is_legal(r, c):
            return {"ok": False, "error": "illegal_move"}
        before_hash = self._board_hash(self.board)
        s = self.turn
        opp = self._opp(s)
        self.board[r][c] = s
        captured = 0
        for nr, nc in self._neighbors(r, c):
            if self.board[nr][nc] == opp:
                grp, libs = self._group_and_liberties(self.board, nr, nc)
                if not libs:
                    for gr, gc in grp:
                        self.board[gr][gc] = "."
                    captured += len(grp)
        self.captures[s] += captured
        self.prev_hash = before_hash
        self.passes = 0
        self.turn = opp
        return {"ok": True, "captured": captured, "turn": self.turn}

    def score_area(self) -> dict[str, float]:
        b_cnt = sum(row.count("B") for row in self.board)
        w_cnt = sum(row.count("W") for row in self.board)
        return {"B": float(b_cnt + self.captures["B"]), "W": float(w_cnt + self.captures["W"] + 5.5)}

    def pick_ai_move(self) -> tuple[int, int] | None:
        best = None
        best_sc = -10**9
        mid = self.size // 2
        # Opening book: authentic 9x9 star points & komoku for the opening phase
        hoshi = {(2, 2), (2, 6), (6, 2), (6, 6)}
        komoku = {(2, 3), (3, 2), (2, 5), (5, 2), (6, 3), (3, 6), (6, 5), (5, 6)}
        tengen = {(4, 4)}
        stones_on_board = sum(row.count("B") + row.count("W") for row in self.board)
        for r in range(self.size):
            for c in range(self.size):
                if not self.is_legal(r, c):
                    continue
                # Quick heuristic: prefer captures, star-points/center, adjacent liberties
                nb = [row[:] for row in self.board]
                nb[r][c] = self.turn
                opp = self._opp(self.turn)
                cap = 0
                for nr, nc in self._neighbors(r, c):
                    if nb[nr][nc] == opp:
                        g, l = self._group_and_liberties(nb, nr, nc)
                        if not l:
                            cap += len(g)
                _, my_l = self._group_and_liberties(nb, r, c)
                sc = cap * 100 + len(my_l) * 8 - (abs(r - mid) + abs(c - mid)) * 3
                # Opening: strongly prioritise authentic corner/star points
                if stones_on_board <= 10:
                    if (r, c) in hoshi:
                        sc += 70
                    elif (r, c) in komoku:
                        sc += 52
                    elif (r, c) in tengen:
                        sc += 42
                if sc > best_sc:
                    best_sc = sc
                    best = (r, c)
        return best


# ---------------------------------------------------------------------------
# 4. Safe-DOM Browser Widget JS (Chess, Checkers, 9x9 Go vs AI NPCs)
# ---------------------------------------------------------------------------
TABLETOP_WIDGET_JS = r"""// CereWorld Playable Tabletop Minigames Widget (Chess, Checkers, 9x9 Go — Zero Slots, Safe DOM)
(function(){
  'use strict';
  const API = '/v1/cereworld/tabletop/action';
  const WORLD_TABLES = {
    chat_sandbox:        { games: ['chess', 'checkers', 'go'], host: 'Aria',               label: 'Fireside Lantern Tabletop' },
    founders_campus:     { games: ['chess', 'checkers'],       host: 'Maya Chen',          label: 'Waterfront Blitz Chess & Checkers' },
    zen_sanctuary:       { games: ['go', 'chess'],             host: 'Hana Shrine Keeper', label: 'Koi Pond Stone Go & Chess' },
    aethergate_frontier: { games: ['chess', 'checkers'],       host: 'Sable Ironhand',     label: 'Tavern Hearth Carved Board' },
  };
  const CHESS_GLYPHS = { K:'♔', Q:'♕', R:'♖', B:'♗', N:'♘', P:'♙', k:'♚', q:'♛', r:'♜', b:'♝', n:'♞', p:'♟' };
  let sessionId = null;
  let lastState = null;
  let selectedSq = null;

  function closeModal(){
    const el = document.getElementById('cereTabletopModal');
    if (el) el.remove();
    sessionId = null;
    lastState = null;
    selectedSq = null;
  }

  function setTxt(el, s){ if (el) el.textContent = String(s); }

  function rcToSq(r, c){ return String.fromCharCode(97 + c) + String(8 - r); }

  function makeFallbackBoard(g){
    if (g === 'chess') return ['rnbqkbnr','pppppppp','........','........','........','........','PPPPPPPP','RNBQKBNR'].map(r => r.split(''));
    if (g === 'checkers') return Array.from({ length: 8 }, (_, r) => Array.from({ length: 8 }, (_, c) => ((r + c) % 2 === 1 ? (r < 3 ? 'b' : r > 4 ? 'w' : '.') : '.')));
    return Array.from({ length: 9 }, () => Array.from({ length: 9 }, () => '.'));
  }

  async function callApi(body){
    try {
      const res = await fetch(API, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      if (!res.ok) return { ok: false, http_status: res.status };
      return await res.json();
    } catch (_e) {
      return { ok: false, local_fallback: true };
    }
  }

  function legalTargetsForSelection(st, sel){
    const targets = new Set();
    const legal = (st && Array.isArray(st.legal_moves)) ? st.legal_moves : [];
    if (!sel) return targets;
    const [sr, sc] = sel;
    if (st.game === 'chess') {
      const fromSq = rcToSq(sr, sc);
      for (const uci of legal) {
        if (typeof uci === 'string' && uci.slice(0, 2) === fromSq && uci.length >= 4) {
          const tc = uci.charCodeAt(2) - 97;
          const tr = 8 - parseInt(uci[3], 10);
          targets.add(tr + ',' + tc);
        }
      }
    } else if (st.game === 'checkers') {
      for (const mv of legal) {
        if (Array.isArray(mv) && mv[0] === sr && mv[1] === sc) {
          targets.add(mv[2] + ',' + mv[3]);
        }
      }
    }
    return targets;
  }

  function renderBoard(grid, st, onCell){
    grid.textContent = '';
    const N = st.game === 'go' ? 9 : 8;
    grid.style.cssText = 'display:grid;grid-template-columns:repeat(' + N + ',1fr);gap:1px;width:100%;aspect-ratio:1/1;background:#334155;border:2px solid #fbbf24;border-radius:6px;overflow:hidden;';
    const board = st.board || makeFallbackBoard(st.game);
    const targetSet = legalTargetsForSelection(st, selectedSq);
    const goStarPts = new Set(['2,2','2,6','6,2','6,6','4,4']);
    for (let r = 0; r < N; r++){
      for (let c = 0; c < N; c++){
        const cell = document.createElement('button');
        cell.type = 'button';
        const val = (board[r] && board[r][c]) || '.';
        const isSel = !!(selectedSq && selectedSq[0] === r && selectedSq[1] === c);
        const isLegalTarget = targetSet.has(r + ',' + c);
        let bg = st.game === 'go' ? '#d4a359' : ((r + c) % 2 === 0 ? '#e2e8f0' : '#475569');
        if (isSel) bg = '#38bdf8';
        else if (isLegalTarget) bg = '#34d399';
        cell.style.cssText = 'border:none;padding:0;cursor:pointer;display:flex;align-items:center;justify-content:center;font-size:' + (st.game === 'go' ? '18px' : '22px') + ';background:' + bg + ';color:#0f172a;';
        if (st.game === 'chess') setTxt(cell, CHESS_GLYPHS[val] || '');
        else if (st.game === 'checkers') setTxt(cell, val === 'w' ? '⚪' : val === 'W' ? '👑' : val === 'b' ? '⚫' : val === 'B' ? '♚' : '');
        else setTxt(cell, val === 'B' ? '⚫' : val === 'W' ? '⚪' : (goStarPts.has(r + ',' + c) ? '✦' : '·'));
        cell.addEventListener('click', () => onCell(r, c));
        grid.appendChild(cell);
      }
    }
  }

  function renderCaptured(tray, st){
    if (!tray) return;
    let txt = 'Captured: none yet';
    if (st.game === 'chess' && Array.isArray(st.captured) && st.captured.length) {
      txt = 'Captured: ' + st.captured.map(p => CHESS_GLYPHS[p] || p).join(' ');
    } else if (st.game === 'checkers' && st.captured && typeof st.captured === 'object') {
      txt = 'Checkers lost — White: ' + (st.captured.w || 0) + ' · Black: ' + (st.captured.b || 0);
    } else if (st.game === 'go' && st.captured && typeof st.captured === 'object') {
      txt = 'Stones captured — Black: ' + (st.captured.B || 0) + ' · White: ' + (st.captured.W || 0);
    }
    setTxt(tray, txt);
  }

  function renderHistory(strip, st){
    if (!strip) return;
    const h = Array.isArray(st.move_history) ? st.move_history : [];
    const formatted = h.slice(-8).map(m => {
      if (typeof m === 'string') return m;
      if (m && typeof m === 'object' && 'r' in m && 'c' in m) return '(' + (m.r + 1) + ',' + (m.c + 1) + ')';
      if (Array.isArray(m) && m.length >= 4) return m[0] + ',' + m[1] + '->' + m[2] + ',' + m[3];
      return String(m);
    });
    setTxt(strip, formatted.length ? ('Moves: ' + formatted.join(' · ')) : 'Moves: opening position');
  }

  async function doMove(move){
    if (!sessionId) return;
    const res = await callApi({ action: 'move', session_id: sessionId, move: move });
    if (res && res.ok && res.state){
      selectedSq = null;
      lastState = res.state;
      render();
    } else {
      const status = document.getElementById('cereTabletopStatus');
      if (status) setTxt(status, (res && res.error) ? ('Illegal move: ' + res.error) : 'Move rejected.');
    }
  }

  function render(){
    const st = lastState;
    if (!st) return;
    const grid = document.getElementById('cereTabletopGrid');
    const status = document.getElementById('cereTabletopStatus');
    const tray = document.getElementById('cereTabletopCaptured');
    const strip = document.getElementById('cereTabletopHistory');
    const modeBtn = document.getElementById('cereTabletopModeBtn');
    const passBtn = document.getElementById('cereTabletopPassBtn');
    const ttl = document.getElementById('cereTabletopTitle');
    if (!grid) return;

    const tbl = WORLD_TABLES[String(st.world_id)] || WORLD_TABLES.chat_sandbox;
    setTxt(ttl, tbl.label + ' · ' + String(st.game || 'chess').toUpperCase());
    if (modeBtn) setTxt(modeBtn, st.seat_b_mode === 'human' ? ('Seat B: ' + (st.seat_b_name || 'Open PvP')) : ('Seat B: ' + (st.host_npc || tbl.host) + ' (Click for PvP)'));
    if (passBtn) passBtn.style.display = st.game === 'go' ? 'inline-block' : 'none';
    document.querySelectorAll('[data-cere-tt-game]').forEach(btn => {
      const active = btn.getAttribute('data-cere-tt-game') === st.game;
      btn.style.background = active ? '#fbbf24' : 'transparent';
      btn.style.color = active ? '#0f172a' : '#cbd5e1';
    });

    renderBoard(grid, st, (r, c) => {
      if (st.status && st.status !== 'playing' && st.status !== 'check') return;
      const legal = Array.isArray(st.legal_moves) ? st.legal_moves : [];
      if (st.game === 'go') {
        doMove([r, c]);
        return;
      }
      if (selectedSq) {
        const [sr, sc] = selectedSq;
        if (sr === r && sc === c) { selectedSq = null; render(); return; }
        if (st.game === 'chess') {
          const prefix = rcToSq(sr, sc) + rcToSq(r, c);
          const match = legal.find(u => typeof u === 'string' && (u === prefix || u.startsWith(prefix)));
          if (match) { doMove(match); return; }
        } else {
          const match = legal.find(m => Array.isArray(m) && m[0] === sr && m[1] === sc && m[2] === r && m[3] === c);
          if (match) { doMove(match); return; }
        }
      }
      // Select piece if it has any legal move from (r, c)
      const hasMove = st.game === 'chess'
        ? legal.some(u => typeof u === 'string' && u.slice(0, 2) === rcToSq(r, c))
        : legal.some(m => Array.isArray(m) && m[0] === r && m[1] === c);
      selectedSq = hasMove ? [r, c] : null;
      render();
    });

    const headline = st.banter || ((st.host_npc || tbl.host) + ': Your turn (' + st.turn + ').');
    setTxt(status, (st.status && st.status !== 'playing' ? ('[' + st.status.toUpperCase() + '] ') : '') + headline);
    renderCaptured(tray, st);
    renderHistory(strip, st);
  }

  async function switchGame(sg){
    if (!sessionId) return;
    selectedSq = null;
    const res = await callApi({ action: 'switch_game', session_id: sessionId, game: sg });
    if (res && res.ok && res.state) { lastState = res.state; render(); }
  }

  async function openGame(game, opts){
    if (typeof document === 'undefined') return { ok: false };
    closeModal();
    const g = ['chess', 'checkers', 'go'].includes(String(game)) ? String(game) : 'chess';
    const wid = (opts && (opts.worldId || opts.world)) || 'chat_sandbox';
    const pvp = !!(opts && opts.pvp);
    const tbl = WORLD_TABLES[String(wid)] || WORLD_TABLES.chat_sandbox;
    const host = (opts && opts.host) || tbl.host;

    const wrap = document.createElement('div');
    wrap.id = 'cereTabletopModal';
    wrap.style.cssText = 'position:fixed;inset:0;z-index:9720;background:rgba(4,8,18,0.72);display:flex;align-items:center;justify-content:center;backdrop-filter:blur(6px);font-family:system-ui,sans-serif;';
    const box = document.createElement('div');
    box.style.cssText = 'width:min(520px,94vw);background:rgba(10,18,34,0.97);border:1.5px solid rgba(251,191,36,0.65);border-radius:14px;padding:16px;color:#f8fafc;box-shadow:0 20px 50px rgba(0,0,0,0.65);';

    const hdr = document.createElement('div');
    hdr.style.cssText = 'display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;flex-wrap:wrap;';
    const ttl = document.createElement('strong');
    ttl.id = 'cereTabletopTitle';
    ttl.style.cssText = 'color:#fde68a;font-size:15px;';
    ttl.textContent = tbl.label + ' · ' + g.toUpperCase();

    const switcher = document.createElement('div');
    switcher.style.cssText = 'display:flex;gap:4px;';
    ['chess', 'checkers', 'go'].forEach(sg => {
      const b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('data-cere-tt-game', sg);
      b.textContent = sg === 'go' ? '9x9 GO' : sg.toUpperCase();
      b.style.cssText = 'background:' + (sg === g ? '#fbbf24' : 'transparent') + ';color:' + (sg === g ? '#0f172a' : '#cbd5e1') + ';border:1px solid #475569;border-radius:6px;padding:2px 8px;cursor:pointer;font-size:11px;font-weight:600;';
      b.addEventListener('click', () => { if (sessionId) switchGame(sg); else openGame(sg, opts); });
      switcher.appendChild(b);
    });

    const modeBtn = document.createElement('button');
    modeBtn.id = 'cereTabletopModeBtn';
    modeBtn.type = 'button';
    modeBtn.textContent = pvp ? 'Open Seat PvP' : ('Play vs ' + host);
    modeBtn.style.cssText = 'background:transparent;border:1px solid #38bdf8;border-radius:6px;padding:2px 8px;color:#7dd3fc;cursor:pointer;font-size:11px;';
    modeBtn.addEventListener('click', async () => {
      if (!sessionId || !lastState) return;
      if (lastState.seat_b_mode === 'ai') {
        const j = await callApi({ action: 'join_seat_b', session_id: sessionId, player_name: 'Challenger' });
        if (j && j.ok && j.state) { lastState = j.state; render(); }
      }
    });

    const passBtn = document.createElement('button');
    passBtn.id = 'cereTabletopPassBtn';
    passBtn.type = 'button';
    passBtn.textContent = 'Pass';
    passBtn.style.cssText = 'display:' + (g === 'go' ? 'inline-block' : 'none') + ';background:transparent;border:1px solid #a78bfa;border-radius:6px;padding:2px 8px;color:#ddd6fe;cursor:pointer;font-size:11px;';
    passBtn.addEventListener('click', () => doMove(null));

    const xBtn = document.createElement('button');
    xBtn.type = 'button';
    xBtn.textContent = 'Close';
    xBtn.style.cssText = 'background:transparent;border:1px solid #475569;border-radius:7px;padding:3px 10px;color:#cbd5e1;cursor:pointer;font-size:12px;';
    xBtn.addEventListener('click', closeModal);
    hdr.append(ttl, switcher, modeBtn, passBtn, xBtn);

    const status = document.createElement('div');
    status.id = 'cereTabletopStatus';
    status.style.cssText = 'font-size:12px;color:#93c5fd;margin-bottom:8px;min-height:18px;';
    const grid = document.createElement('div');
    grid.id = 'cereTabletopGrid';
    const tray = document.createElement('div');
    tray.id = 'cereTabletopCaptured';
    tray.style.cssText = 'font-size:12px;color:#fca5a5;margin-top:8px;min-height:18px;';
    const strip = document.createElement('div');
    strip.id = 'cereTabletopHistory';
    strip.style.cssText = 'font-size:11px;color:#94a3b8;margin-top:4px;min-height:14px;';

    box.append(hdr, status, grid, tray, strip);
    wrap.appendChild(box);
    document.body.appendChild(wrap);

    const res = await callApi({ action: 'new_game', game: g, world_id: wid, seat_b_mode: pvp ? 'human' : 'ai' });
    if (res && res.ok && res.session_id) {
      sessionId = res.session_id;
      lastState = res.state || (await callApi({ action: 'state', session_id: sessionId }));
      if (lastState && lastState.ok) render();
    } else {
      lastState = { ok: true, game: g, world_id: wid, host_npc: host, seat_b_mode: 'ai', turn: g === 'go' ? 'B' : 'w', board: makeFallbackBoard(g), legal_moves: [], status: 'local', move_history: [], captured: [], banter: host + ': Server offline — viewing practice board.' };
      render();
    }
    return { ok: !!(res && res.ok), game: g, host, sessionId };
  }

  window.__cereTabletopMinigames = {
    open: openGame,
    close: closeModal,
    getTablesForWorld: (wid) => WORLD_TABLES[String(wid)] || null,
  };
})();
"""


def render_tabletop_widget_js() -> str:
    return TABLETOP_WIDGET_JS


# ---------------------------------------------------------------------------
# 5. Thread-safe Tabletop Session Store + JSON API Handler
# ---------------------------------------------------------------------------
class TabletopSessionStore:
    """Thread-safe store for live tabletop game sessions across one or more players."""

    MAX_SESSIONS = 512

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def _build_state_unlocked(self, session_id: str, banter: str = "") -> dict[str, Any]:
        sess = self._sessions.get(session_id)
        if not sess:
            return {"ok": False, "error": "session not found"}
        eng = sess["engine"]
        if isinstance(eng, ChessEngine):
            board = [row[:] for row in eng.board]
            legal: Any = eng.legal_moves()
            status = eng.status()
            turn = eng.turn
            captured: Any = list(eng.captured_pieces)
        elif isinstance(eng, CheckersEngine):
            board = [row[:] for row in eng.board]
            legal = [list(m) for m in eng.legal_moves()]
            status = eng.status()
            turn = eng.turn
            captured = dict(eng.captured_counts)
        else:  # Go9Engine
            board = [row[:] for row in eng.board]
            legal = [[r, c] for r in range(eng.size) for c in range(eng.size) if eng.is_legal(r, c)]
            status = "playing" if eng.passes < 2 else "ended"
            turn = eng.turn
            captured = dict(eng.captures)
        line = banter or sess.get("last_banter") or get_npc_banter(sess["host_npc"], sess["game"], "start")
        sess["last_banter"] = line
        return {
            "ok": True,
            "session_id": session_id,
            "game": sess["game"],
            "world_id": sess["world_id"],
            "board": board,
            "legal_moves": legal,
            "move_history": list(sess["move_history"]),
            "captured": captured,
            "status": status,
            "turn": turn,
            "seat_b_mode": sess["seat_b_mode"],
            "seat_b_name": sess["seat_b_name"],
            "host_npc": sess["host_npc"],
            "banter": line,
        }

    def new_game(self, game: str, world_id: str = "chat_sandbox", seat_b_mode: str = "ai") -> dict[str, Any]:
        with self._lock:
            if game == "chess":
                engine: Any = ChessEngine()
            elif game == "checkers":
                engine = CheckersEngine()
            elif game == "go":
                engine = Go9Engine()
            else:
                return {"ok": False, "error": f"unknown game: {game}"}
            if len(self._sessions) >= self.MAX_SESSIONS:
                oldest = next(iter(self._sessions))
                self._sessions.pop(oldest, None)
            session_id = str(uuid.uuid4())
            table = WORLD_TABLETOP_TABLES.get(world_id, WORLD_TABLETOP_TABLES["chat_sandbox"])
            start_banter = get_npc_banter(table["host_npc"], game, "start")
            self._sessions[session_id] = {
                "game": game,
                "world_id": world_id,
                "engine": engine,
                "seat_b_mode": seat_b_mode,
                "seat_b_name": "Open Seat" if seat_b_mode == "human" else None,
                "host_npc": table["host_npc"],
                "move_history": [],
                "last_banter": start_banter,
            }
            st = self._build_state_unlocked(session_id, start_banter)
            return {**st, "state": st}

    def state(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            return self._build_state_unlocked(session_id)

    def apply_move(self, session_id: str, move: Any) -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess:
                return {"ok": False, "error": "session not found"}
            eng = sess["engine"]
            event = "start"
            if isinstance(eng, ChessEngine):
                pre_caps = len(eng.captured_pieces)
                if not eng.apply_move(str(move or "")):
                    return {"ok": False, "error": "illegal move"}
                sess["move_history"].append(str(move))
                if len(eng.captured_pieces) > pre_caps:
                    event = "capture"
                st_now = eng.status()
                if st_now == "checkmate":
                    event = "win"
                elif st_now == "check":
                    event = "check"
                if sess["seat_b_mode"] == "ai" and st_now in ("playing", "check"):
                    ai_reply = eng.pick_ai_move("sharp")
                    if ai_reply and eng.apply_move(ai_reply):
                        sess["move_history"].append(ai_reply)
                        if eng.status() == "checkmate":
                            event = "lose"
                        elif eng.status() == "check":
                            event = "check"
            elif isinstance(eng, CheckersEngine):
                if not isinstance(move, (list, tuple)) or len(move) not in (4, 5):
                    return {"ok": False, "error": "illegal move"}
                mv = (int(move[0]), int(move[1]), int(move[2]), int(move[3]), bool(move[4]) if len(move) == 5 else (abs(int(move[0]) - int(move[2])) == 2))
                if not eng.apply_move(mv):
                    return {"ok": False, "error": "illegal move"}
                if mv[4]:
                    event = "capture"
                sess["move_history"].append(list(mv))
                if sess["seat_b_mode"] == "ai" and eng.status() == "playing":
                    ai_mv = eng.pick_ai_move()
                    if ai_mv and eng.apply_move(ai_mv):
                        sess["move_history"].append(list(ai_mv))
                        if eng.status() != "playing":
                            event = "lose"
            else:  # Go9Engine
                if isinstance(move, (list, tuple)) and len(move) == 2 and move[0] is not None and move[1] is not None:
                    r, c = int(move[0]), int(move[1])
                    res = eng.play(r, c)
                else:
                    res = eng.play(None, None)
                if not res.get("ok"):
                    return {"ok": False, "error": res.get("error", "illegal move")}
                if int(res.get("captured") or 0) > 0:
                    event = "capture"
                sess["move_history"].append({"r": int(move[0]), "c": int(move[1])} if isinstance(move, (list, tuple)) and len(move) == 2 and move[0] is not None else "pass")
                if sess["seat_b_mode"] == "ai" and eng.passes < 2:
                    ai_mv = eng.pick_ai_move()
                    if ai_mv:
                        eng.play(ai_mv[0], ai_mv[1])
                        sess["move_history"].append({"r": ai_mv[0], "c": ai_mv[1]})
            banter = get_npc_banter(sess["host_npc"], sess["game"], event)
            st = self._build_state_unlocked(session_id, banter)
            return {**st, "state": st}

    def join_seat_b(self, session_id: str, player_name: str) -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess:
                return {"ok": False, "error": "session not found"}
            clean_name = (str(player_name or "Player 2").strip() or "Player 2")[:64]
            sess["seat_b_mode"] = "human"
            sess["seat_b_name"] = clean_name
            banter = f"[{sess['game'].upper()}] {sess['host_npc']}: Yielding Seat B to {clean_name} — enjoy the live match!"
            st = self._build_state_unlocked(session_id, banter)
            return {**st, "state": st}

    def switch_game(self, session_id: str, game: str) -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess:
                return {"ok": False, "error": "session not found"}
            if game == "chess":
                sess["engine"] = ChessEngine()
            elif game == "checkers":
                sess["engine"] = CheckersEngine()
            elif game == "go":
                sess["engine"] = Go9Engine()
            else:
                return {"ok": False, "error": f"unknown game: {game}"}
            sess["game"] = game
            sess["move_history"] = []
            banter = get_npc_banter(sess["host_npc"], game, "start")
            st = self._build_state_unlocked(session_id, banter)
            return {**st, "state": st}


# Module-level singleton store (thread-safe)
_TABLETOP_STORE = TabletopSessionStore()


def handle_tabletop_api(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a tabletop minigame action over a JSON payload dict."""
    action = str(payload.get("action", "")).strip().lower()
    if action == "new_game":
        game = str(payload.get("game", "chess")).strip().lower()
        world_id = str(payload.get("world_id", "chat_sandbox")).strip()
        seat_b_mode = str(payload.get("seat_b_mode", "ai")).strip().lower()
        if seat_b_mode not in ("ai", "human"):
            seat_b_mode = "ai"
        return _TABLETOP_STORE.new_game(game, world_id, seat_b_mode)
    session_id = str(payload.get("session_id", "")).strip()
    if not session_id:
        return {"ok": False, "error": "missing session_id"}
    if action == "state":
        return _TABLETOP_STORE.state(session_id)
    if action == "move":
        return _TABLETOP_STORE.apply_move(session_id, payload.get("move"))
    if action == "join_seat_b":
        return _TABLETOP_STORE.join_seat_b(session_id, str(payload.get("player_name", "Player 2")))
    if action == "switch_game":
        return _TABLETOP_STORE.switch_game(session_id, str(payload.get("game", "chess")).strip().lower())
    return {"ok": False, "error": f"unknown action: {action}"}


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. Chess: 20 opening moves, Scholar's mate checkmate detection, AI reply
    ch = ChessEngine()
    checks["chess_20_opening_moves"] = len(ch.legal_moves()) == 20
    for mv in ("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"):
        assert ch.apply_move(mv), f"failed move {mv}"
    checks["chess_scholars_checkmate"] = ch.status() == "checkmate"
    ch2 = ChessEngine()
    ch2.apply_move("e2e4")
    ai_mv = ch2.pick_ai_move("sharp")
    checks["chess_ai_legal_reply"] = bool(ai_mv and ch2.apply_move(ai_mv))

    # 2. Checkers: opening moves, mandatory jump capture, king promotion, AI reply
    ck = CheckersEngine()
    checks["checkers_7_opening_moves"] = len(ck.legal_moves()) == 7
    ck_jump = CheckersEngine()
    ck_jump.board = [["." for _ in range(8)] for _ in range(8)]
    ck_jump.board[2][1] = "w"
    ck_jump.board[1][2] = "b"
    ck_jump.board[5][4] = "w"  # non-jump piece must be suppressed when jump exists
    jmvs = ck_jump.legal_moves("w")
    checks["checkers_mandatory_jump"] = len(jmvs) == 1 and jmvs[0] == (2, 1, 0, 3, True)
    ck_jump.apply_move(jmvs[0])
    checks["checkers_king_promotion"] = ck_jump.board[0][3] == "W" and ck_jump.board[1][2] == "."
    ck_ai = CheckersEngine()
    ck_ai.apply_move(ck_ai.legal_moves()[0])
    ai_ck = ck_ai.pick_ai_move()
    checks["checkers_ai_legal_reply"] = bool(ai_ck and ck_ai.apply_move(ai_ck))

    # 3. 9x9 Go: capture surrounded stone, suicide rejection, AI reply
    go = Go9Engine()
    # Surround (1,1) white stone with 4 black stones
    go.board[1][1] = "W"
    go.board[0][1] = "B"
    go.board[2][1] = "B"
    go.board[1][0] = "B"
    res_cap = go.play(1, 2)
    checks["go_capture_surrounded"] = bool(res_cap.get("ok") and res_cap.get("captured") == 1 and go.board[1][1] == ".")
    # Now (1,1) is surrounded by 4 B stones -> W playing (1,1) is suicide!
    checks["go_suicide_rejected"] = not go.is_legal(1, 1, "W")
    ai_go = go.pick_ai_move()
    checks["go_ai_legal_reply"] = bool(ai_go and go.play(ai_go[0], ai_go[1]).get("ok"))

    # 4. Zero slots / gambling compliance + NPC banter + JS syntax check via node --check
    js = render_tabletop_widget_js()
    lower_all = (json.dumps(WORLD_TABLETOP_TABLES) + js).lower()
    checks["zero_slots_or_gambling"] = not any(tok in lower_all for tok in ("slot_machine", "jackpot", "gambl", "roulette", "wager"))
    checks["npc_banter_distinct"] = len({get_npc_banter(n, "chess", "start") for n in ("Aria", "Maya Chen", "Hana Shrine Keeper", "Sable Ironhand")}) == 4
    # 5. Go opening corner/star-point: AI on empty board picks a hoshi point
    go_open = Go9Engine()
    go_open.turn = "B"
    ai_first = go_open.pick_ai_move()
    checks["go_opening_star_point"] = bool(ai_first and ai_first in ((2, 2), (2, 6), (6, 2), (6, 6), (4, 4)))
    # 6. Thread-safe session store API: illegal move rejected, legal move + AI reply, AI->human handoff
    api_new = handle_tabletop_api({"action": "new_game", "game": "chess", "seat_b_mode": "ai"})
    checks["api_new_game_ok"] = bool(api_new.get("ok") and api_new.get("session_id"))
    sid = api_new.get("session_id", "")
    bad = handle_tabletop_api({"action": "move", "session_id": sid, "move": "e2e5"})
    checks["api_illegal_move_rejected"] = bool(bad.get("ok") is False)
    good = handle_tabletop_api({"action": "move", "session_id": sid, "move": "e2e4"})
    checks["api_legal_move_ai_reply"] = bool(good.get("ok") and good.get("state", {}).get("move_history"))
    handoff = handle_tabletop_api({"action": "join_seat_b", "session_id": sid, "player_name": "Alice"})
    checks["api_ai_to_human_handoff"] = bool(handoff.get("ok") and handoff.get("seat_b_mode") == "human")
    p = subprocess.run(["node", "--check"], input=js.encode("utf-8"), capture_output=True)
    checks["widget_js_node_check_ok"] = p.returncode == 0

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Tabletop Minigames (Chess, Checkers, 9x9 Go)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    print(json.dumps({"tables": WORLD_TABLETOP_TABLES, "games": ["chess", "checkers", "go"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
