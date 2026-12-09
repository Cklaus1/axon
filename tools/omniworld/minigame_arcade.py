#!/usr/bin/env python3
"""Cere OmniWorld — Unified 3D-Prop + 2D-Modal MiniGame Arcade & GameModeDirector.

Pure-Python stdlib, GPU-free, byte-deterministic.  Implements:
  1. Shared Deterministic MiniGameSession interface + ProvablyFairRNG + 2D UI Modal Bridge
  2. Built-in deterministic mini-games (10 games, all registered in MINIGAME_REGISTRY)
  3. GameModeDirector (3D Match & Mode Ruleset Engine, 14 presets)
  4. CLI: --self-test (hermetic), --demo (JSON metrics)

Safety rules (CERE policy, enforced here):
  * NEVER touches GPU 1 — there is no GPU code path at all in this file.
  * NEVER writes frozen baseline files.
  * --self-test is 100% hermetic (no host writes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

# ══════════════════════════════════════════════════════════════════════════════
# 1. PROVABLY FAIR RNG
# ══════════════════════════════════════════════════════════════════════════════

class ProvablyFairRNG:
    """Commit-reveal deterministic RNG using SHA-256."""

    def __init__(self, server_seed: str, client_seed: str):
        self.server_seed = server_seed
        self.client_seed = client_seed
        self._nonce = 0

    def commit_hash(self) -> str:
        """Commitment binds BOTH seeds: the server reveals them pre-game and
        every client recomputes this hash post-game to verify no seed was
        swapped after seeing results. Must stay in sync with verify_commit()."""
        raw = f"{self.server_seed}|{self.client_seed}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def roll_float(self, nonce: Optional[int] = None) -> float:
        """Deterministic float in [0, 1) from (server_seed, client_seed, nonce).
        Any client can recompute this given the revealed seeds.

        When `nonce` is omitted the internal stream counter auto-advances, so
        successive draws are distinct; the receipt records the advancing nonce
        so a replay reproduces the exact same sequence."""
        if nonce is None:
            nonce = self._nonce
            self._nonce += 1
        raw = f"{self.server_seed}:{self.client_seed}:{nonce}"
        h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        # Use first 13 hex chars (52 bits) for float precision
        return int(h[:13], 16) / (16 ** 13)

    def roll_int(self, lo: int, hi: int, nonce: Optional[int] = None) -> int:
        """Uniform integer in [lo, hi] inclusive.

        Omitting `nonce` auto-advances the stream like roll_float(); passing
        one replays that exact draw without advancing the stream."""
        f = self.roll_float(nonce)
        return lo + int(f * (hi - lo + 1))

    def auto_roll_float(self) -> float:
        """Auto-advancing float roll (canonical per-draw RNG call)."""
        return self.roll_float()

    @staticmethod
    def verify_commit(server_seed: str, commit_hash: str, client_seed: str = "") -> bool:
        """Verify a revealed commitment. `client_seed` defaults to "" for legacy
        server-only commitments; pass it when the commitment bound both seeds."""
        raw = f"{server_seed}|{client_seed}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest() == commit_hash

    def reset_nonce(self, n: int = 0) -> None:
        self._nonce = n


# ══════════════════════════════════════════════════════════════════════════════
# 2. BASE MINI-GAME SESSION INTERFACE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MiniGameReceipt:
    ok: bool
    state_hash: str
    events: list[dict]
    ledger_deltas: dict[int, float]  # seat -> chip delta
    finished: bool
    winner: Optional[int] = None  # seat index or None


@dataclass
class PropAnchor3D:
    pos_xyz: tuple[float, float, float]
    usd_prim_path: str
    audio_emitter_id: str


class MiniGameSession:
    """Abstract base for all deterministic mini-game sessions."""

    GAME_ID: str = "base"

    def __init__(self, rng: ProvablyFairRNG, num_players: int = 2):
        self.rng = rng
        self.num_players = num_players
        self.turn = 0  # current acting seat
        self.finished = False
        self.winner: Optional[int] = None
        self.chips: dict[int, float] = {i: 1000.0 for i in range(num_players)}
        self.ledger_total: dict[int, float] = {i: 0.0 for i in range(num_players)}
        self._prop_anchor: Optional[PropAnchor3D] = None

    def prop_anchor_3d(self, pos_xyz: tuple[float, float, float] = (0, 0, 0),
                       usd_prim_path: str = "/World/MiniGame",
                       audio_emitter_id: str = "") -> PropAnchor3D:
        self._prop_anchor = PropAnchor3D(pos_xyz, usd_prim_path, audio_emitter_id)
        return self._prop_anchor

    def legal_actions(self, seat: int) -> list[Any]:
        raise NotImplementedError

    def step(self, seat: int, action: Any) -> MiniGameReceipt:
        raise NotImplementedError

    def view_for_seat(self, seat: int) -> dict:
        raise NotImplementedError

    def _state_hash(self) -> str:
        import copy
        raw = json.dumps(self._serialize_state(), sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _serialize_state(self) -> dict:
        return {"turn": self.turn, "finished": self.finished, "chips": self.chips}


# ══════════════════════════════════════════════════════════════════════════════
# 3. CHESS GAME
# ══════════════════════════════════════════════════════════════════════════════

class ChessGame(MiniGameSession):
    GAME_ID = "chess"
    PIECES = {
        'P': 'pawn', 'N': 'knight', 'B': 'bishop',
        'R': 'rook', 'Q': 'queen', 'K': 'king'
    }
    INITIAL_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    def __init__(self, rng: ProvablyFairRNG):
        super().__init__(rng, num_players=2)
        self.board = self._fen_to_board(self.INITIAL_FEN)
        self.white_to_move = True
        self.castling = {'K': True, 'Q': True, 'k': True, 'q': True}
        self.en_passant: Optional[tuple[int, int]] = None

    @staticmethod
    def _fen_to_board(fen: str) -> list[list[str]]:
        rows = fen.split()[0].split('/')
        board = []
        for row in rows:
            r = []
            for ch in row:
                if ch.isdigit():
                    r.extend(['.'] * int(ch))
                else:
                    r.append(ch)
            board.append(r)
        # Pad to 8x8
        for r in board:
            while len(r) < 8:
                r.append('.')
        return board

    def _piece_color(self, p: str) -> str:
        if p == '.' or p == '':
            return 'none'
        return 'white' if p.isupper() else 'black'

    def _find_king(self, color: str) -> tuple[int, int]:
        k = 'K' if color == 'white' else 'k'
        for r in range(8):
            for c in range(8):
                if self.board[r][c] == k:
                    return (r, c)
        return (-1, -1)

    def _is_attacked(self, pos: tuple[int, int], by_color: str) -> bool:
        return self._would_be_attacked_on_board(self.board, pos, by_color)

    def _in_check(self, color: str) -> bool:
        kr, kc = self._find_king(color)
        if kr < 0:
            return False
        enemy = 'black' if color == 'white' else 'white'
        return self._is_attacked((kr, kc), enemy)

    def _piece_moves_raw(self, r: int, c: int) -> set[tuple[int, int]]:
        """Pseudo-legal moves ignoring check."""
        p = self.board[r][c]
        if p == '.':
            return set()
        color = self._piece_color(p)
        moves: set[tuple[int, int]] = set()
        pt = p.upper()

        if pt == 'P':
            direction = -1 if color == 'white' else 1
            start_row = 6 if color == 'white' else 1
            # Forward
            if 0 <= r + direction < 8 and self.board[r + direction][c] == '.':
                moves.add((r + direction, c))
                if r == start_row and self.board[r + 2 * direction][c] == '.':
                    moves.add((r + 2 * direction, c))
            # Captures
            for dc in (-1, 1):
                nr, nc = r + direction, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    if self.board[nr][nc] != '.' and self._piece_color(self.board[nr][nc]) != color:
                        moves.add((nr, nc))
                    if self.en_passant and (nr, nc) == self.en_passant:
                        moves.add((nr, nc))

        elif pt == 'N':
            for dr, dc in [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    if self.board[nr][nc] == '.' or self._piece_color(self.board[nr][nc]) != color:
                        moves.add((nr, nc))

        elif pt == 'B':
            for dr, dc in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                self._slide_moves(r, c, dr, dc, color, moves)

        elif pt == 'R':
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                self._slide_moves(r, c, dr, dc, color, moves)

        elif pt == 'Q':
            for dr, dc in [(-1,-1),(-1,1),(1,-1),(1,1),(-1,0),(1,0),(0,-1),(0,1)]:
                self._slide_moves(r, c, dr, dc, color, moves)

        elif pt == 'K':
            for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    if self.board[nr][nc] == '.' or self._piece_color(self.board[nr][nc]) != color:
                        moves.add((nr, nc))

        return moves

    def _slide_moves(self, r: int, c: int, dr: int, dc: int, color: str, moves: set) -> None:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            if self.board[nr][nc] == '.':
                moves.add((nr, nc))
            else:
                if self._piece_color(self.board[nr][nc]) != color:
                    moves.add((nr, nc))
                break
            nr += dr
            nc += dc

    def _legal_moves_from(self, r: int, c: int) -> list[tuple[int, int]]:
        """Filter pseudo-legal moves to those not leaving own king in check."""
        piece = self.board[r][c]
        color = self._piece_color(piece)
        enemy = 'black' if color == 'white' else 'white'
        k_char = 'K' if color == 'white' else 'k'
        result = []
        for (nr, nc) in self._piece_moves_raw(r, c):
            # Simulate move (including en-passant capture removal)
            board_copy = [row[:] for row in self.board]
            board_copy[nr][nc] = piece
            board_copy[r][c] = '.'
            if piece.upper() == 'P' and self.en_passant and (nr, nc) == self.en_passant:
                board_copy[r][nc] = '.'
            # Locate own king on board_copy and verify it is not attacked
            king_pos: Optional[tuple[int, int]] = None
            for rr in range(8):
                for cc in range(8):
                    if board_copy[rr][cc] == k_char:
                        king_pos = (rr, cc)
                        break
                if king_pos is not None:
                    break
            if king_pos is not None and not self._would_be_attacked_on_board(board_copy, king_pos, enemy):
                result.append((nr, nc))
        return result

    def _would_be_attacked_on_board(self, board: list[list[str]], pos: tuple[int, int],
                                     by_color: str) -> bool:
        r, c = pos
        for rr in range(8):
            for cc in range(8):
                p = board[rr][cc]
                if p == '.' or (p.isupper() and by_color != 'white') or \
                   (p.islower() and by_color != 'black'):
                    continue
                # Generate attack squares for this piece on board
                pt = p.upper()
                color = 'white' if p.isupper() else 'black'
                if pt == 'P':
                    direction = -1 if color == 'white' else 1
                    for dc in (-1, 1):
                        if (rr + direction, cc + dc) == (r, c):
                            return True
                elif pt == 'N':
                    for dr, dc in [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]:
                        if (rr + dr, cc + dc) == (r, c):
                            return True
                elif pt == 'B':
                    if self._slide_check(board, rr, cc, r, c, [(-1,-1),(-1,1),(1,-1),(1,1)]):
                        return True
                elif pt == 'R':
                    if self._slide_check(board, rr, cc, r, c, [(-1,0),(1,0),(0,-1),(0,1)]):
                        return True
                elif pt == 'Q':
                    if self._slide_check(board, rr, cc, r, c,
                                         [(-1,-1),(-1,1),(1,-1),(1,1),(-1,0),(1,0),(0,-1),(0,1)]):
                        return True
                elif pt == 'K':
                    for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                        if (rr + dr, cc + dc) == (r, c):
                            return True
        return False

    def _slide_check(self, board: list[list[str]], fr: int, fc: int,
                     tr: int, tc: int, dirs: list[tuple[int, int]]) -> bool:
        for dr, dc in dirs:
            nr, nc = fr + dr, fc + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                if (nr, nc) == (tr, tc):
                    return True
                if board[nr][nc] != '.':
                    break
                nr += dr
                nc += dc
        return False

    def _all_legal_moves(self, color: str) -> list[tuple[tuple[int,int], tuple[int,int]]]:
        result = []
        for r in range(8):
            for c in range(8):
                p = self.board[r][c]
                if p == '.':
                    continue
                if (color == 'white' and not p.isupper()) or \
                   (color == 'black' and not p.islower()):
                    continue
                for (nr, nc) in self._legal_moves_from(r, c):
                    result.append(((r, c), (nr, nc)))
        return result

    def legal_actions(self, seat: int) -> list[tuple[tuple[int,int], tuple[int,int]]]:
        color = 'white' if seat == 0 else 'black'
        if self.white_to_move != (seat == 0):
            return []
        return self._all_legal_moves(color)

    def step(self, seat: int, action: tuple[tuple[int, int], tuple[int, int]]) -> MiniGameReceipt:
        (fr, fc), (tr, tc) = action
        color = 'white' if seat == 0 else 'black'
        events = [{"type": "move", "from": [fr, fc], "to": [tr, tc]}]

        piece = self.board[fr][fc]
        captured = self.board[tr][tc]

        # Execute move (including en-passant capture)
        prev_ep = self.en_passant
        self.board[tr][tc] = piece
        self.board[fr][fc] = '.'
        if piece.upper() == 'P' and prev_ep and (tr, tc) == prev_ep:
            self.board[fr][tc] = '.'
            events.append({"type": "en_passant_capture", "captured": [fr, tc]})

        # Pawn promotion
        if piece.upper() == 'P' and (tr == 0 or tr == 7):
            self.board[tr][tc] = 'Q' if piece.isupper() else 'q'
            events.append({"type": "promotion", "to": [tr, tc]})

        # En passant tracking
        self.en_passant = None
        if piece.upper() == 'P' and abs(tr - fr) == 2:
            self.en_passant = ((fr + tr) // 2, fc)

        # Update castling rights
        if piece == 'K':
            self.castling['K'] = self.castling['Q'] = False
        elif piece == 'k':
            self.castling['k'] = self.castling['q'] = False
        elif piece == 'R':
            if (fr, fc) == (7, 0): self.castling['Q'] = False
            if (fr, fc) == (7, 7): self.castling['K'] = False
        elif piece == 'r':
            if (fr, fc) == (0, 0): self.castling['q'] = False
            if (fr, fc) == (0, 7): self.castling['k'] = False

        self.white_to_move = not self.white_to_move

        # Check for checkmate/stalemate on the side now to move
        next_color = 'white' if self.white_to_move else 'black'
        opponent_moves = self._all_legal_moves(next_color)
        in_check = self._in_check(next_color)

        if in_check:
            events.append({"type": "check"})
        if not opponent_moves:
            self.finished = True
            if in_check:
                self.winner = seat
                events.append({"type": "checkmate", "winner": seat})
            else:
                events.append({"type": "stalemate"})

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas={}, finished=self.finished, winner=self.winner
        )

    def _serialize_state(self) -> dict:
        return {
            "board": ["".join(r) for r in self.board],
            "white_to_move": self.white_to_move,
            "castling": self.castling,
            "en_passant": self.en_passant,
            "finished": self.finished,
            "winner": self.winner,
        }

    def view_for_seat(self, seat: int) -> dict:
        moves = self._all_legal_moves('white' if seat == 0 else 'black')
        # Convert to action strings for the modal bridge
        action_strs = [f"{fr},{fc}->{tr},{tc}" for (fr, fc), (tr, tc) in moves[:6]]
        return {
            "board": self.board,
            "white_to_move": self.white_to_move,
            "legal_moves": moves,
            "legal_actions": action_strs,
            "finished": self.finished,
            "winner": self.winner,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 4. CHECKERS GAME
# ══════════════════════════════════════════════════════════════════════════════

class CheckersGame(MiniGameSession):
    GAME_ID = "checkers"

    def __init__(self, rng: ProvablyFairRNG):
        super().__init__(rng, num_players=2)
        self.board = self._init_board()
        self.turn = 0  # seat 0 = red (moves up), seat 1 = black (moves down)

    def _init_board(self) -> list[list[str]]:
        board = [['.' for _ in range(8)] for _ in range(8)]
        for r in range(3):
            for c in range(8):
                if (r + c) % 2 == 1:
                    board[r][c] = 'b'
        for r in range(5, 8):
            for c in range(8):
                if (r + c) % 2 == 1:
                    board[r][c] = 'r'
        return board

    def _is_dark(self, r: int, c: int) -> bool:
        return (r + c) % 2 == 1

    def _get_pieces(self, color: str) -> list[tuple[int, int]]:
        pieces = []
        for r in range(8):
            for c in range(8):
                if color == 'red' and self.board[r][c] in ('r', 'R'):
                    pieces.append((r, c))
                elif color == 'black' and self.board[r][c] in ('b', 'B'):
                    pieces.append((r, c))
        return pieces

    def _get_jumps(self, r: int, c: int) -> list[tuple[tuple[int,int], tuple[int,int]]]:
        """Get all jump captures from (r,c). Returns list of (land_pos, captured_pos)."""
        piece = self.board[r][c]
        if piece == '.':
            return []
        color = 'red' if piece in ('r', 'R') else 'black'
        jumps = []
        dirs = [(-1, -1), (-1, 1)] if color == 'red' or piece == 'R' else [(1, -1), (1, 1)]
        if piece == 'R' or piece == 'B':  # King can move both ways
            dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]

        for dr, dc in dirs:
            mr, mc = r + dr, c + dc  # middle (jumped over)
            lr, lc = r + 2*dr, c + 2*dc  # landing
            if 0 <= lr < 8 and 0 <= lc < 8:
                mid = self.board[mr][mc]
                if mid != '.' and mid.lower() != piece.lower():
                    if self.board[lr][lc] == '.':
                        jumps.append(((lr, lc), (mr, mc)))
        return jumps

    def _get_simple_moves(self, r: int, c: int) -> list[tuple[int, int]]:
        piece = self.board[r][c]
        if piece == '.':
            return []
        color = 'red' if piece in ('r', 'R') else 'black'
        moves = []
        if piece == 'R' or piece == 'B':  # King
            for dr, dc in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr][nc] == '.':
                    moves.append((nr, nc))
        else:
            dr = -1 if color == 'red' else 1
            for dc in (-1, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr][nc] == '.':
                    moves.append((nr, nc))
        return moves

    def _has_jump(self, color: str) -> bool:
        for (r, c) in self._get_pieces(color):
            if self._get_jumps(r, c):
                return True
        return False

    def legal_actions(self, seat: int) -> list[dict]:
        color = 'red' if seat == 0 else 'black'
        actions = []
        must_jump = self._has_jump(color)

        for (r, c) in self._get_pieces(color):
            if must_jump:
                for (land, cap) in self._get_jumps(r, c):
                    actions.append({"from": (r, c), "to": land, "capture": cap})
            else:
                for (nr, nc) in self._get_simple_moves(r, c):
                    actions.append({"from": (r, c), "to": (nr, nc)})
        return actions

    def step(self, seat: int, action: dict) -> MiniGameReceipt:
        events = []
        (fr, fc) = action["from"]
        (tr, tc) = action["to"]
        piece = self.board[fr][fc]

        self.board[tr][tc] = piece
        self.board[fr][fc] = '.'

        # Capture
        if "capture" in action:
            cr, cc = action["capture"]
            self.board[cr][cc] = '.'
            events.append({"type": "capture", "pos": [cr, cc]})

        # King promotion
        if piece == 'r' and tr == 0:
            self.board[tr][tc] = 'R'
            events.append({"type": "king_me", "pos": [tr, tc]})
        elif piece == 'b' and tr == 7:
            self.board[tr][tc] = 'B'
            events.append({"type": "king_me", "pos": [tr, tc]})

        # Check if opponent has pieces
        self.turn = 1 - self.turn
        opp_color = 'red' if self.turn == 0 else 'black'
        opp_pieces = self._get_pieces(opp_color)
        if not opp_pieces:
            self.finished = True
            self.winner = seat
            events.append({"type": "win", "winner": seat})
        else:
            opp_legal = self._check_legal_exists(opp_color)
            if not opp_legal:
                self.finished = True
                self.winner = seat
                events.append({"type": "win", "winner": seat})

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas={}, finished=self.finished, winner=self.winner
        )

    def _check_legal_exists(self, color: str) -> bool:
        for (r, c) in self._get_pieces(color):
            if self._get_jumps(r, c) or self._get_simple_moves(r, c):
                return True
        return False

    def _serialize_state(self) -> dict:
        return {
            "board": ["".join(r) for r in self.board],
            "turn": self.turn,
            "finished": self.finished,
            "winner": self.winner,
        }

    def view_for_seat(self, seat: int) -> dict:
        return {
            "board": self.board,
            "turn": self.turn,
            "legal_actions": self.legal_actions(seat),
            "finished": self.finished,
            "winner": self.winner,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 5. TEXAS HOLD 'EM POKER
# ══════════════════════════════════════════════════════════════════════════════

class TexasHoldemGame(MiniGameSession):
    GAME_ID = "texas_holdem"
    RANKS = ['2','3','4','5','6','7','8','9','10','J','Q','K','A']
    SUITS = ['h','d','c','s']
    HAND_NAMES = ['high_card','pair','two_pair','three_kind','straight',
                  'flush','full_house','four_kind','straight_flush']

    def __init__(self, rng: ProvablyFairRNG, num_players: int = 2,
                 small_blind: float = 10.0, big_blind: float = 20.0):
        super().__init__(rng, num_players=num_players)
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.deck: list[str] = []
        self.hole_cards: dict[int, list[str]] = {}
        self.community: list[str] = []
        self.pot = 0.0
        self.current_bet = 0.0
        self.phase = 'preflop'  # preflop, flop, turn, river, showdown
        self.folded: set[int] = set()
        self.all_in: set[int] = set()
        self.player_bet: dict[int, float] = {i: 0.0 for i in range(num_players)}
        self.action_idx = 0  # who acts next
        self.dealer = 0
        self.showdown = False
        self.pending_deltas: dict[int, float] = {}  # accumulated unreported chip deltas
        self._deal()

    def _deal(self) -> None:
        # Deterministic shuffle
        seeds = [f"{self.rng.server_seed}:{self.rng.client_seed}:deck:{i}"
                 for i in range(52)]
        indices = list(range(52))
        for i in range(51, 0, -1):
            h = hashlib.sha256(seeds[i].encode()).hexdigest()
            j = int(h[:8], 16) % (i + 1)
            indices[i], indices[j] = indices[j], indices[i]
        cards = [self.RANKS[k // 4] + self.SUITS[k % 4] for k in range(52)]
        self.deck = [cards[indices[i]] for i in range(52)]
        self.deck_idx = 0
        # Deal hole cards
        for seat in range(self.num_players):
            self.hole_cards[seat] = [self._draw(), self._draw()]
        # Post blinds
        sb_seat = (self.dealer + 1) % self.num_players
        bb_seat = (self.dealer + 2) % self.num_players
        # Record blind contributions in the pending-delta queue so receipts
        # carry every chip movement (chip conservation invariant).
        sb_actual = self._bet(seat=sb_seat, amount=self.small_blind)
        bb_actual = self._bet(seat=bb_seat, amount=self.big_blind)
        self.pending_deltas[sb_seat] = self.pending_deltas.get(sb_seat, 0.0) - sb_actual
        self.pending_deltas[bb_seat] = self.pending_deltas.get(bb_seat, 0.0) - bb_actual
        self.current_bet = self.player_bet[bb_seat]
        self.action_idx = (bb_seat + 1) % self.num_players

    def _draw(self) -> str:
        card = self.deck[self.deck_idx]
        self.deck_idx += 1
        return card

    def _bet(self, seat: int, amount: float) -> float:
        actual = min(max(0.0, amount), self.chips[seat])
        self.chips[seat] -= actual
        self.player_bet[seat] += actual
        self.pot += actual
        self.ledger_total[seat] -= actual
        return actual

    def _fold_player(self, seat: int) -> None:
        self.folded.add(seat)

    def legal_actions(self, seat: int) -> list[str]:
        if self.finished or seat in self.folded:
            return []
        actions = ['fold']
        can_check = (self.player_bet[seat] == self.current_bet)
        if can_check:
            actions.append('check')
        else:
            actions.append('call')
        actions.append('raise')
        if self.chips[seat] > 0:
            actions.append('all_in')
        return actions

    def step(self, seat: int, action: str, amount: float = 0.0) -> MiniGameReceipt:
        events = [{"type": "action", "seat": seat, "action": action}]
        # Flush any unreported deltas (e.g. posted blinds) into this receipt.
        deltas: dict[int, float] = dict(self.pending_deltas)
        self.pending_deltas = {}

        if action == 'fold':
            self._fold_player(seat)
            events.append({"type": "fold", "seat": seat})
        elif action == 'check':
            events.append({"type": "check", "seat": seat})
        elif action == 'call':
            to_call = self.current_bet - self.player_bet[seat]
            actual = self._bet(seat, to_call)
            deltas[seat] = deltas.get(seat, 0.0) - actual
            events.append({"type": "call", "seat": seat, "amount": actual})
        elif action == 'raise':
            to_call = self.current_bet - self.player_bet[seat]
            raise_amt = amount if amount > 0 else self.big_blind
            total = to_call + raise_amt
            actual = self._bet(seat, total)
            deltas[seat] = deltas.get(seat, 0.0) - actual
            if self.player_bet[seat] > self.current_bet:
                self.current_bet = self.player_bet[seat]
            events.append({"type": "raise", "seat": seat, "amount": actual})
        elif action == 'all_in':
            total = self.chips[seat]
            actual = self._bet(seat, total)
            deltas[seat] = deltas.get(seat, 0.0) - actual
            if self.player_bet[seat] > self.current_bet:
                self.current_bet = self.player_bet[seat]
            self.all_in.add(seat)
            events.append({"type": "all_in", "seat": seat, "amount": actual})

        # Advance action (may trigger settlement, which queues payout deltas)
        self._advance_action()
        # Flush settlement deltas into this receipt so the chip ledger balances.
        if self.pending_deltas:
            for s, d in self.pending_deltas.items():
                deltas[s] = deltas.get(s, 0.0) + d
            self.pending_deltas = {}
        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas=deltas, finished=self.finished, winner=self.winner
        )

    def _advance_action(self) -> None:
        active = [s for s in range(self.num_players) if s not in self.folded]
        if len(active) == 1:
            # Last standing wins pot
            winner = active[0]
            payout = self.pot
            self.pot = 0.0
            self.chips[winner] += payout
            self.ledger_total[winner] += payout
            self.pending_deltas[winner] = self.pending_deltas.get(winner, 0.0) + payout
            self.finished = True
            self.winner = winner
            return

        # Check if all bets matched
        all_matched = all(
            self.player_bet[s] == self.current_bet
            for s in active if s not in self.all_in
        )
        if all_matched or len(active) <= len(self.all_in):
            self._next_phase()
        else:
            # Next acting player
            self.action_idx = (self.action_idx + 1) % self.num_players
            while self.action_idx in self.folded:
                self.action_idx = (self.action_idx + 1) % self.num_players

    def _next_phase(self) -> None:
        # Reset bets for new street
        for s in range(self.num_players):
            self.player_bet[s] = 0.0

        if self.phase == 'preflop':
            self.phase = 'flop'
            self.community = [self._draw(), self._draw(), self._draw()]
        elif self.phase == 'flop':
            self.phase = 'turn'
            self.community.append(self._draw())
        elif self.phase == 'turn':
            self.phase = 'river'
            self.community.append(self._draw())
        elif self.phase == 'river':
            self._showdown()
            return

        self.current_bet = 0.0
        self.action_idx = (self.dealer + 1) % self.num_players
        while self.action_idx in self.folded:
            self.action_idx = (self.action_idx + 1) % self.num_players

    def _showdown(self) -> None:
        self.showdown = True
        active = [s for s in range(self.num_players) if s not in self.folded]
        # Evaluate hands
        best_rank = -1
        winners = []
        for s in active:
            hand = self.hole_cards[s] + self.community
            rank = self._evaluate_hand(hand)
            if rank > best_rank:
                best_rank = rank
                winners = [s]
            elif rank == best_rank:
                winners.append(s)
        # Split pot
        payout_pot = self.pot
        self.pot = 0.0
        share = payout_pot / len(winners)
        for w in winners:
            self.chips[w] += share
            self.ledger_total[w] += share
            self.pending_deltas[w] = self.pending_deltas.get(w, 0.0) + share
        self.finished = True
        self.winner = winners[0] if len(winners) == 1 else None

    @staticmethod
    def _evaluate_hand(cards: list[str]) -> int:
        """Evaluate 5-of-7 poker hand. Returns rank integer for comparison."""
        if len(cards) < 5:
            return 0
        # Get all 5-card combinations if > 5 cards
        if len(cards) > 5:
            from itertools import combinations
            best = -1
            for combo in combinations(cards, 5):
                r = TexasHoldemGame._eval_5(list(combo))
                if r > best:
                    best = r
            return best
        return TexasHoldemGame._eval_5(cards)

    @staticmethod
    def _eval_5(cards: list[str]) -> int:
        rank_order = {r: i for i, r in enumerate(TexasHoldemGame.RANKS)}
        vals = [rank_order[c[:-1]] for c in cards]
        suits = [c[-1] for c in cards]
        vals_sorted = sorted(vals, reverse=True)

        is_flush = len(set(suits)) == 1
        # Check straight
        is_straight = False
        straight_high = 0
        unique_vals = sorted(set(vals))
        if len(unique_vals) == 5:
            if unique_vals[-1] - unique_vals[0] == 4:
                is_straight = True
                straight_high = unique_vals[-1]
            # Ace-low straight (A-2-3-4-5)
            elif unique_vals == [0, 1, 2, 3, 12]:
                is_straight = True
                straight_high = 3  # 5-high straight

        # Count occurrences
        from collections import Counter
        counts = Counter(vals)
        freq = sorted(counts.values(), reverse=True)

        # Hand ranking: base * 10^7 + tiebreakers
        base = 0
        if freq[0] == 4:
            base = 7  # four of a kind
        elif freq[0] == 3 and freq[1] == 2:
            base = 6  # full house
        elif is_flush and is_straight:
            base = 8  # straight flush
        elif is_flush:
            base = 5
        elif is_straight:
            base = 4
        elif freq[0] == 3:
            base = 3  # three of a kind
        elif freq[0] == 2 and freq[1] == 2:
            base = 2  # two pair
        elif freq[0] == 2:
            base = 1  # pair
        else:
            base = 0  # high card

        # Build tiebreaker score
        if base == 8:
            return 8000000000 + straight_high * 100000000
        elif base == 7:
            quad_val = [v for v, c in counts.items() if c == 4][0]
            kicker = max(v for v in vals if v != quad_val)
            return 7000000000 + quad_val * 100000000 + kicker * 1000000
        elif base == 6:
            trip = [v for v, c in counts.items() if c == 3][0]
            pair = [v for v, c in counts.items() if c == 2][0]
            return 6000000000 + trip * 100000000 + pair * 1000000
        elif base == 5:
            return 5000000000 + sum(v * (13 ** (4 - i)) for i, v in enumerate(vals_sorted))
        elif base == 4:
            return 4000000000 + straight_high * 100000000
        elif base == 3:
            trip = [v for v, c in counts.items() if c == 3][0]
            kickers = sorted([v for v in vals if counts[v] == 1], reverse=True)[:2]
            return 3000000000 + trip * 100000000 + sum(k * (13 ** (1 - i)) for i, k in enumerate(kickers))
        elif base == 2:
            pairs = sorted([v for v, c in counts.items() if c == 2], reverse=True)
            kicker = max(v for v in vals if counts[v] == 1)
            return 2000000000 + pairs[0] * 100000000 + pairs[1] * 1000000 + kicker * 1000
        elif base == 1:
            pair = [v for v, c in counts.items() if c == 2][0]
            kickers = sorted([v for v in vals if counts[v] == 1], reverse=True)[:3]
            return 1000000000 + pair * 100000000 + sum(k * (13 ** (2 - i)) for i, k in enumerate(kickers))
        else:
            return sum(v * (13 ** (4 - i)) for i, v in enumerate(vals_sorted))

    def view_for_seat(self, seat: int) -> dict:
        """Strict hidden-info masking: opponent hole cards hidden until showdown."""
        visible_hole = {}
        for s in range(self.num_players):
            if s == seat or self.showdown:
                visible_hole[s] = self.hole_cards[s]
            else:
                visible_hole[s] = ['??', '??']
        return {
            "hole_cards": visible_hole,
            "community": self.community,
            "pot": self.pot,
            "current_bet": self.current_bet,
            "phase": self.phase,
            "chips": dict(self.chips),
            "folded": list(self.folded),
            "legal_actions": self.legal_actions(seat),
            "finished": self.finished,
            "winner": self.winner,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 6. BLACKJACK GAME
# ══════════════════════════════════════════════════════════════════════════════

class BlackjackGame(MiniGameSession):
    GAME_ID = "blackjack"
    RANKS = ['2','3','4','5','6','7','8','9','10','J','Q','K','A']
    SUITS = ['h','d','c','s']

    def __init__(self, rng: ProvablyFairRNG, num_players: int = 1,
                 bet_amount: float = 100.0):
        super().__init__(rng, num_players=num_players)
        self.bet_amount = bet_amount
        self.deck: list[str] = []
        self.player_hands: list[list[str]] = [[] for _ in range(num_players)]
        self.dealer_hand: list[str] = []
        self.phase = 'betting'  # betting, playing, dealer, done
        self.results: dict[int, str] = {}
        self._setup()

    def _setup(self) -> None:
        # Build and shuffle deck deterministically
        cards = [r + s for r in self.RANKS for s in self.SUITS]
        seeds = [f"{self.rng.server_seed}:{self.rng.client_seed}:bj:{i}"
                 for i in range(52)]
        indices = list(range(52))
        for i in range(51, 0, -1):
            h = hashlib.sha256(seeds[i].encode()).hexdigest()
            j = int(h[:8], 16) % (i + 1)
            indices[i], indices[j] = indices[j], indices[i]
        self.deck = [cards[indices[i]] for i in range(52)]
        self.deck_idx = 0
        # Deal 2 cards to player, 2 cards to dealer (alternating)
        for _ in range(2):
            for seat in range(self.num_players):
                self.player_hands[seat].append(self._draw())
            self.dealer_hand.append(self._draw())
        # Place per-seat bets
        self._pot = 0.0
        self.seat_bets: dict[int, float] = {}
        self.pending_deltas: dict[int, float] = {}
        for seat in range(self.num_players):
            self.seat_bets[seat] = self.bet_amount
            self.chips[seat] -= self.bet_amount
            self._pot += self.bet_amount
            # Record the bet so receipts carry every chip movement.
            self.pending_deltas[seat] = self.pending_deltas.get(seat, 0.0) - self.bet_amount
        self.phase = 'playing'

    @property
    def pot(self) -> float:
        return self._pot

    @pot.setter
    def pot(self, v: float) -> None:
        self._pot = v

    def _draw(self) -> str:
        card = self.deck[self.deck_idx]
        self.deck_idx += 1
        return card

    @staticmethod
    def _hand_value(hand: list[str]) -> tuple[int, bool]:
        """Returns (best_value, is_soft).
        Soft means: an ace is counted as 11 and the hand can absorb a hit without busting.
        """
        rank_map = {'2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'10':10,
                    'J':10,'Q':10,'K':10,'A':11}
        total = sum(rank_map[c[:-1]] for c in hand)
        aces = sum(1 for c in hand if c[:-1] == 'A')
        # Reduce aces from 11 to 1 if bust
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        # Soft = still has an ace counted as 11 AND total < 21 (can hit safely)
        # Actually soft means: there's still an ace at 11 and total <= 21
        # But for blackjack: soft 21 (A+K) is NOT soft in the playable sense
        # Soft = ace counted as 11, and reducing it would still be valid (total - 10 >= 0)
        soft = (aces > 0) and (total <= 21) and (total - 10 >= 0) and total < 21
        # Correction: if we have an ace still at 11 (aces > 0 after reduction),
        # and total < 21, it's soft. If total == 21, it's hard 21.
        return (total, soft)

    def legal_actions(self, seat: int) -> list[str]:
        if self.phase != 'playing':
            return []
        actions = ['hit', 'stand']
        if len(self.player_hands[seat]) == 2 and self.chips[seat] >= self.seat_bets[seat]:
            actions.append('double')
        return actions

    def step(self, seat: int, action: str) -> MiniGameReceipt:
        events = [{"type": "action", "seat": seat, "action": action}]
        # Flush pending bet deltas (posted at setup) into this receipt.
        deltas: dict[int, float] = {s: d for s, d in self.pending_deltas.items() if abs(d) > 1e-9}
        self.pending_deltas = {}

        if action == 'hit':
            card = self._draw()
            self.player_hands[seat].append(card)
            events.append({"type": "card", "seat": seat, "card": card})
            val, _ = self._hand_value(self.player_hands[seat])
            if val > 21:
                events.append({"type": "bust", "seat": seat})
                self.results[seat] = 'bust'
                # Bet already taken at setup and flushed into this receipt's
                # deltas; no additional chip movement on bust.
                self._check_done()
            elif val == 21:
                self.results[seat] = 'blackjack' if len(self.player_hands[seat]) == 2 else '21'
                self._check_done()

        elif action == 'stand':
            self.results[seat] = 'stood'
            self._check_done()

        elif action == 'double':
            extra = self.seat_bets[seat]
            self.chips[seat] -= extra  # extra bet for this seat only
            self.seat_bets[seat] += extra
            self._pot += extra
            deltas[seat] = deltas.get(seat, 0.0) - extra
            card = self._draw()
            self.player_hands[seat].append(card)
            events.append({"type": "double", "seat": seat, "card": card})
            val, _ = self._hand_value(self.player_hands[seat])
            if val > 21:
                self.results[seat] = 'bust'
            else:
                self.results[seat] = 'doubled'
            self._check_done()

        # Dealer plays if all players done
        if self.phase == 'dealer':
            self._dealer_play()
            # Flush settlement deltas queued by _dealer_play into this receipt.
            for s, d in self.pending_deltas.items():
                deltas[s] = deltas.get(s, 0.0) + d
            self.pending_deltas = {}

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas=deltas, finished=self.finished, winner=self.winner
        )

    def _check_done(self) -> None:
        active = [s for s in range(self.num_players)
                  if s not in self.results]
        if not active:
            self.phase = 'dealer'

    def _dealer_play(self) -> None:
        # Dealer hits until 17+
        dv, _ = self._hand_value(self.dealer_hand)
        while dv < 17:
            card = self._draw()
            self.dealer_hand.append(card)
            dv, _ = self._hand_value(self.dealer_hand)

        dealer_bust = dv > 21
        # Settle per-seat bets
        for seat in range(self.num_players):
            pv, _ = self._hand_value(self.player_hands[seat])
            seat_bet = self.seat_bets[seat]
            if self.results.get(seat) == 'bust':
                continue  # already lost bet
            is_natural = (pv == 21 and len(self.player_hands[seat]) == 2
                          and self.results.get(seat) != 'doubled')
            if dealer_bust or pv > dv:
                # Player wins 3:2 if natural, else 1:1
                payout = seat_bet * (2.5 if is_natural else 2.0)
                self.chips[seat] += payout
                self.pending_deltas[seat] = self.pending_deltas.get(seat, 0.0) + payout
            elif pv == dv:
                # Push
                self.chips[seat] += seat_bet
                self.pending_deltas[seat] = self.pending_deltas.get(seat, 0.0) + seat_bet
            # else player loses (bet already taken)

        self.phase = 'done'
        self.finished = True
        # Winner is whoever has most chips
        self.winner = max(range(self.num_players), key=lambda s: self.chips[s])

    def view_for_seat(self, seat: int) -> dict:
        # Hide dealer's second card until dealer phase
        dealer_visible = [self.dealer_hand[0]]
        if self.phase in ('dealer', 'done'):
            dealer_visible = self.dealer_hand[:]
        return {
            "player_hands": self.player_hands,
            "dealer_hand": dealer_visible,
            "dealer_full": self.dealer_hand if self.phase in ('dealer', 'done') else None,
            "chips": dict(self.chips),
            "phase": self.phase,
            "legal_actions": self.legal_actions(seat),
            "results": self.results,
            "finished": self.finished,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 7. PROVABLY FAIR SLOTS + LOOTBOX
# ══════════════════════════════════════════════════════════════════════════════

class ProvablyFairSlotsAndLootbox(MiniGameSession):
    GAME_ID = "slots_lootbox"
    REEL_SYMBOLS = ['cherry', 'lemon', 'bell', 'bar', 'diamond', 'seven']
    REEL_WEIGHTS = [30, 25, 20, 15, 7, 3]  # weights per symbol

    # Lootbox drop-rate table (disclosed)
    LOOT_TABLE = {
        'common': 0.50,
        'uncommon': 0.25,
        'rare': 0.15,
        'epic': 0.07,
        'legendary': 0.03,
    }
    PITY_THRESHOLD = 50  # guaranteed legendary at pull 50

    def __init__(self, rng: ProvablyFairRNG, mode: str = 'slots'):
        super().__init__(rng, num_players=1)
        self.mode = mode  # 'slots' or 'lootbox'
        self.pull_count = 0
        self.results: list[dict] = []
        self.finished = False

    def _spin_reels(self) -> list[str]:
        """Deterministic 3-reel spin."""
        symbols = []
        for reel in range(3):
            nonce = f"reel{reel}_pull{self.pull_count}"
            det_nonce = int(hashlib.sha256(
                f"{nonce}:{self.rng.client_seed}".encode()).hexdigest()[:8], 16)
            f = self.rng.roll_float(det_nonce)
            # Weighted selection
            cumulative = 0
            total = sum(self.REEL_WEIGHTS)
            for i, w in enumerate(self.REEL_WEIGHTS):
                cumulative += w
                if f < cumulative / total:
                    symbols.append(self.REEL_SYMBOLS[i])
                    break
            else:
                symbols.append(self.REEL_SYMBOLS[-1])
        return symbols

    def _open_lootbox(self) -> dict:
        """Deterministic lootbox with pity timer."""
        self.pull_count += 1
        # Pity timer: guaranteed legendary at threshold
        if self.pull_count >= self.PITY_THRESHOLD:
            rarity = 'legendary'
            self.pull_count = 0  # reset pity
        else:
            f = self.rng.roll_float()
            cumulative = 0.0
            rarity = 'common'
            for name, prob in self.LOOT_TABLE.items():
                cumulative += prob
                if f < cumulative:
                    rarity = name
                    break
        return {"rarity": rarity, "pull": self.pull_count}

    def legal_actions(self, seat: int) -> list[str]:
        if self.mode == 'slots':
            return ['spin']
        return ['open']

    def step(self, seat: int, action: str) -> MiniGameReceipt:
        events = []
        if self.mode == 'slots':
            self.pull_count += 1
            symbols = self._spin_reels()
            # Payout: 3 matching = jackpot, 2 matching = small
            payout = 0.0
            if symbols[0] == symbols[1] == symbols[2]:
                idx = self.REEL_SYMBOLS.index(symbols[0])
                payout = [10, 20, 50, 100, 500, 1000][idx]
            elif symbols[0] == symbols[1] or symbols[1] == symbols[2] or symbols[0] == symbols[2]:
                payout = 5.0
            self.chips[0] += payout
            events = [{"type": "spin", "symbols": symbols, "payout": payout}]
            result = {"symbols": symbols, "payout": payout}
        else:
            result = self._open_lootbox()
            events = [{"type": "lootbox", **result}]

        self.results.append(result)
        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas={0: result.get("payout", 0)},
            finished=False, winner=None
        )

    def view_for_seat(self, seat: int) -> dict:
        return {
            "mode": self.mode,
            "results": self.results[-10:],  # last 10
            "pull_count": self.pull_count,
            "chips": dict(self.chips),
            "pity_remaining": self.PITY_THRESHOLD - self.pull_count,
            "finished": self.finished,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 8. GWENT CARD BATTLER
# ══════════════════════════════════════════════════════════════════════════════

class GwentCardBattler(MiniGameSession):
    GAME_ID = "gwent"
    LANES = ['melee', 'ranged', 'siege']
    UNIT_TEMPLATE = {'power': 1, 'lane': 'melee'}

    def __init__(self, rng: ProvablyFairRNG):
        super().__init__(rng, num_players=2)
        self.round_wins = [0, 0]
        self.current_round = 1
        self.lane_state: dict[str, list[dict]] = {
            'melee': [[], []], 'ranged': [[], []], 'siege': [[], []]
        }
        # Weather cards
        self.weather: dict[str, Optional[int]] = {'melee': None, 'ranged': None, 'siege': None}
        self.hands: dict[int, list[dict]] = {0: [], 1: []}
        self.passed: set[int] = set()
        self.round_active = True
        self.finished = False
        self._build_decks()
        self._deal_hands()

    def _build_decks(self) -> None:
        """Build deterministic decks for both players."""
        for seat in range(2):
            cards = []
            for i in range(10):
                lane = self.LANES[i % 3]
                power = 4 + (i * 3 + seat * 7) % 8
                cards.append({
                    'id': f"{seat}_{i}", 'power': power, 'lane': lane,
                    'type': 'unit'
                })
            # Add 2 weather cards per player
            cards.append({'id': f"{seat}_frost", 'type': 'weather',
                          'lane': 'melee', 'effect': 'hero'})
            cards.append({'id': f"{seat}_bile", 'type': 'weather',
                          'lane': 'ranged', 'effect': 'hero'})
            # Shuffle deterministically
            for i in range(len(cards) - 1, 0, -1):
                h = hashlib.sha256(
                    f"{self.rng.server_seed}:{self.rng.client_seed}:gwent:{seat}:{i}".encode()
                ).hexdigest()
                j = int(h[:8], 16) % (i + 1)
                cards[i], cards[j] = cards[j], cards[i]
            self.hands[seat] = cards

    def _deal_hands(self) -> None:
        """Each player draws 10 cards from their deck."""
        for seat in range(2):
            self.hands[seat] = self.hands[seat][:10]

    def _lane_score(self, lane: str, seat: int) -> int:
        """Calculate lane score for a seat, accounting for weather."""
        total = 0
        for card in self.lane_state[lane][seat]:
            power = card['power']
            if self.weather[lane] is not None:
                power = max(1, power // 2)  # weather halves power (min 1)
            total += power
        # Hero ability: if weather targets hero, only hero cards count
        return total

    def _lane_score_raw(self, lane: str, seat: int) -> int:
        total = 0
        for card in self.lane_state[lane][seat]:
            total += card['power']
        return total

    def legal_actions(self, seat: int) -> list[dict]:
        if not self.round_active or seat in self.passed:
            return [{'type': 'pass'}]
        actions = [{'type': 'pass'}]
        for card in self.hands[seat]:
            if card['type'] == 'unit':
                actions.append({'type': 'play', 'card': card, 'lane': card['lane']})
            elif card['type'] == 'weather':
                actions.append({'type': 'weather', 'card': card, 'lane': card['lane']})
        return actions

    def step(self, seat: int, action: dict) -> MiniGameReceipt:
        events = [{"type": "action", "seat": seat}]
        deltas: dict[int, float] = {}

        if action['type'] == 'pass':
            self.passed.add(seat)
            events.append({"type": "pass", "seat": seat})
            if len(self.passed) == 2:
                self._end_round()

        elif action['type'] == 'play':
            card = action['card']
            lane = action.get('lane', card['lane'])
            # Remove from hand
            self.hands[seat] = [c for c in self.hands[seat] if c['id'] != card['id']]
            self.lane_state[lane][seat].append(card)
            events.append({"type": "play", "seat": seat, "card": card, "lane": lane})

        elif action['type'] == 'weather':
            card = action['card']
            lane = card['lane']
            # Apply weather to both players' cards in lane
            self.weather[lane] = seat
            self.hands[seat] = [c for c in self.hands[seat] if c['id'] != card['id']]
            events.append({"type": "weather", "seat": seat, "lane": lane})

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas=deltas, finished=self.finished, winner=self.winner
        )

    def _end_round(self) -> None:
        """Resolve current round, check for round win."""
        self.round_active = False
        p0_wins = 0
        p1_wins = 0
        for lane in self.LANES:
            s0 = self._lane_score(lane, 0)
            s1 = self._lane_score(lane, 1)
            if s0 > s1:
                p0_wins += 1
            elif s1 > s0:
                p1_wins += 1
        # Best of 3: first to 2 round wins
        self.round_wins[0] += (1 if p0_wins > p1_wins else 0)
        self.round_wins[1] += (1 if p1_wins > p0_wins else 0)

        if self.round_wins[0] >= 2 or self.round_wins[1] >= 2:
            self.finished = True
            self.winner = 0 if self.round_wins[0] >= 2 else 1
        else:
            # Start new round
            self.current_round += 1
            self._start_new_round()

    def _start_new_round(self) -> None:
        self.lane_state = {'melee': [[], []], 'ranged': [[], []], 'siege': [[], []]}
        self.weather = {'melee': None, 'ranged': None, 'siege': None}
        self.passed = set()
        self.round_active = True
        # Redraw hands
        for seat in range(2):
            self._deal_hands()
            # Rebuild remaining hand from deck portion
            remaining = self.hands[seat]
            if len(remaining) < 5:
                # Add more cards
                extra = []
                for i in range(5):
                    lane = self.LANES[i % 3]
                    power = 3 + (i * 5 + seat * 3 + self.current_round * 2) % 6
                    extra.append({'id': f"{seat}_r{self.current_round}_{i}",
                                  'power': power, 'lane': lane, 'type': 'unit'})
                self.hands[seat] = remaining + extra

    def view_for_seat(self, seat: int) -> dict:
        """Hidden hand masking: opponent's hand hidden."""
        visible_hands = {}
        for s in range(2):
            if s == seat:
                visible_hands[s] = self.hands[s]
            else:
                visible_hands[s] = [{'id': f"hidden_{i}", 'type': '?'}
                                     for i in range(len(self.hands[s]))]
        return {
            "lane_state": self.lane_state,
            "hands": visible_hands,
            "round_wins": self.round_wins,
            "current_round": self.current_round,
            "weather": self.weather,
            "passed": list(self.passed),
            "round_active": self.round_active,
            "finished": self.finished,
            "winner": self.winner,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 9. FISHING MINI-GAME
# ══════════════════════════════════════════════════════════════════════════════

class FishingMiniGame(MiniGameSession):
    GAME_ID = "fishing"
    BIOMES = {
        'freshwater': {'common': ['perch', 'roach', 'bass'], 'rare': ['pike', 'catfish']},
        'saltwater': {'common': ['mackerel', 'sardine'], 'rare': ['marlin', 'tuna']},
        'arctic': {'common': ['cod', 'herring'], 'rare': ['halibut', 'arctic_char']},
    }

    def __init__(self, rng: ProvablyFairRNG):
        super().__init__(rng, num_players=1)
        self.phase = 'idle'  # idle, casting, waiting, hooked, reeling
        self.tension = 0.0
        self.line_health = 1.0  # snaps if tension > 1.0
        self.fish_distance = 0.0  # catches when <= 0
        self.fish_strength = 0.0
        self.current_fish: Optional[str] = None
        self.biome = 'freshwater'
        self.catches: list[str] = []
        self.cast_power = 0.0
        self.finished = False

    def legal_actions(self, seat: int) -> list[str]:
        if self.phase == 'idle':
            return ['cast']
        elif self.phase == 'casting':
            return ['set_power']
        elif self.phase == 'waiting':
            return ['reel', 'slack']
        elif self.phase == 'hooked':
            return ['reel', 'slack']
        elif self.phase == 'done':
            return ['recast']
        return []

    def step(self, seat: int, action: str, power: float = 0.0) -> MiniGameReceipt:
        events = [{"type": "action", "action": action}]
        deltas: dict[int, float] = {}

        if action == 'cast':
            self.phase = 'casting'
            self.cast_power = 0.5  # default
            events.append({"type": "casting"})

        elif action == 'set_power':
            self.cast_power = min(1.0, max(0.0, power))
            # Determine if fish bites
            self.fish_distance = 10.0 * (1.0 - self.cast_power) + 5.0
            bite_f = self.rng.roll_float()
            if bite_f < 0.7:
                self.phase = 'hooked'
                self.fish_strength = 0.3 + bite_f * 0.5
                # Pick fish from biome
                biome_data = self.BIOMES[self.biome]
                all_fish = biome_data['common'] + biome_data['rare']
                fish_idx = self.rng.roll_int(0, len(all_fish) - 1)
                self.current_fish = all_fish[fish_idx]
                events.append({"type": "hooked", "fish": self.current_fish})
            else:
                self.phase = 'waiting'
                events.append({"type": "waiting"})

        elif action == 'reel':
            if self.phase == 'hooked':
                # Reeling increases tension, decreases distance
                self.tension = min(1.5, self.tension + 0.25)
                self.fish_distance = max(0.0, self.fish_distance - 1.5)
                # Fish fights back
                self.fish_distance += self.fish_strength * 0.3
                events.append({"type": "reel", "tension": self.tension,
                                "distance": self.fish_distance})
            elif self.phase == 'waiting':
                self.phase = 'idle'
                events.append({"type": "recast_needed"})

        elif action == 'slack':
            # Reduce tension
            self.tension = max(0.0, self.tension - 0.3)
            # Fish may pull away
            self.fish_distance += self.fish_strength * 0.5
            events.append({"type": "slack", "tension": self.tension,
                           "distance": self.fish_distance})

        elif action == 'recast':
            self.phase = 'idle'
            self.tension = 0.0
            self.fish_distance = 0.0
            events.append({"type": "reset"})

        # Check line snap
        if self.tension > 1.0 and self.phase == 'hooked':
            self.phase = 'done'
            self.current_fish = None
            events.append({"type": "line_snap"})

        # Check catch
        if self.fish_distance <= 0.0 and self.phase == 'hooked':
            self.phase = 'done'
            if self.current_fish:
                self.catches.append(self.current_fish)
                events.append({"type": "catch", "fish": self.current_fish})
            deltas[0] = 10.0
            self.chips[0] += 10.0

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas=deltas, finished=self.finished, winner=None
        )

    def view_for_seat(self, seat: int) -> dict:
        return {
            "phase": self.phase,
            "tension": self.tension,
            "fish_distance": self.fish_distance,
            "current_fish": self.current_fish if self.phase == 'done' else None,
            "catches": self.catches,
            "biome": self.biome,
            "legal_actions": self.legal_actions(seat),
            "finished": self.finished,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 10. LOCKPICK & HACK GAME
# ══════════════════════════════════════════════════════════════════════════════

class LockpickAndHackGame(MiniGameSession):
    GAME_ID = "lockpick_hack"
    PIN_COUNT = 5

    def __init__(self, rng: ProvablyFairRNG, mode: str = 'lockpick'):
        super().__init__(rng, num_players=1)
        self.mode = mode  # 'lockpick' or 'hex_hack'
        self.picks_remaining = 3
        self.pin_targets: list[int] = []
        self.pin_angles: list[float] = []
        self.tension_level = 0.0
        self.current_pin = 0
        self.lock_picked = False
        # Hex hack state
        self.hex_grid: list[list[int]] = []
        self.hex_target: list[int] = []
        self.hex_buffer: list[int] = []
        self.hex_solved = False
        self._setup()

    def _setup(self) -> None:
        if self.mode == 'lockpick':
            # Generate pin targets (sweet spots 0-9)
            for _ in range(self.PIN_COUNT):
                self.pin_targets.append(self.rng.roll_int(1, 9))
                self.pin_angles.append(0.0)
        else:
            # Hex matrix: 4x4 grid with target sequence
            self.hex_grid = [[self.rng.roll_int(0, 15) for _ in range(4)]
                             for _ in range(4)]
            # Target: pick 4 values alternating row/col
            self.hex_target = [self.rng.roll_int(0, 15) for _ in range(4)]
            self.hex_buffer = []

    def legal_actions(self, seat: int) -> list[str]:
        if self.mode == 'lockpick':
            if self.lock_picked or self.picks_remaining <= 0:
                return []
            return ['set_angle', 'apply_tension', 'pull']
        else:
            if self.hex_solved:
                return []
            return ['select_hex']

    def step(self, seat: int, action: str, value: float = 0.0) -> MiniGameReceipt:
        events = [{"type": "action", "action": action}]
        deltas: dict[int, float] = {}

        if self.mode == 'lockpick':
            if action == 'set_angle':
                idx = int(value) % self.PIN_COUNT
                self.pin_angles[idx] = value
                events.append({"type": "set_angle", "pin": idx, "angle": value})
            elif action == 'apply_tension':
                self.tension_level = value
                events.append({"type": "tension", "level": value})
            elif action == 'pull':
                # Check current pin
                target = self.pin_targets[self.current_pin]
                angle = self.pin_angles[self.current_pin]
                # Sweet spot: angle within 1 of target AND tension > 0
                if abs(angle - target) <= 1.0 and self.tension_level > 0.3:
                    self.current_pin += 1
                    events.append({"type": "pin_set", "pin": self.current_pin})
                    if self.current_pin >= self.PIN_COUNT:
                        self.lock_picked = True
                        self.finished = True
                        deltas[0] = 50.0
                        self.chips[0] += 50.0
                        events.append({"type": "lock_opened"})
                else:
                    self.picks_remaining -= 1
                    events.append({"type": "pick_broke", "remaining": self.picks_remaining})
                    if self.picks_remaining <= 0:
                        self.finished = True
                        events.append({"type": "failed"})

        elif self.mode == 'hex_hack':
            if action == 'select_hex':
                idx = int(value)
                if 0 <= idx < 16:
                    row, col = idx // 4, idx % 4
                    # Alternating: even indices = row selection, odd = col
                    pos = len(self.hex_buffer)
                    if pos % 2 == 0:
                        # Select from row
                        val = self.hex_grid[row][col]
                    else:
                        val = self.hex_grid[col][row]  # transpose for col
                    self.hex_buffer.append(val)
                    events.append({"type": "select", "idx": idx, "val": val,
                                    "buffer": self.hex_buffer})
                    # Check if buffer matches target
                    if len(self.hex_buffer) == len(self.hex_target):
                        if self.hex_buffer == self.hex_target:
                            self.hex_solved = True
                            self.finished = True
                            deltas[0] = 75.0
                            self.chips[0] += 75.0
                            events.append({"type": "breach_success"})
                        else:
                            self.hex_buffer = []  # reset
                            events.append({"type": "breach_fail"})

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas=deltas, finished=self.finished, winner=None
        )

    def view_for_seat(self, seat: int) -> dict:
        return {
            "mode": self.mode,
            "picks_remaining": self.picks_remaining,
            "current_pin": self.current_pin,
            "pin_angles": self.pin_angles,
            "tension_level": self.tension_level,
            "lock_picked": self.lock_picked,
            "hex_grid": self.hex_grid if self.mode == 'hex_hack' else None,
            "hex_target": self.hex_target if self.mode == 'hex_hack' else None,
            "hex_buffer": self.hex_buffer,
            "hex_solved": self.hex_solved,
            "legal_actions": self.legal_actions(seat),
            "finished": self.finished,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 11. SOCIAL DEDUCTION GAME (MAFIA/WEREWOLF)
# ══════════════════════════════════════════════════════════════════════════════

class SocialDeductionGame(MiniGameSession):
    GAME_ID = "social_deduction"
    ROLES = ['mafia', 'detective', 'villager']

    def __init__(self, rng: ProvablyFairRNG, num_players: int = 5):
        super().__init__(rng, num_players=num_players)
        self.roles: dict[int, str] = {}
        self.alive: set[int] = set(range(num_players))
        self.phase = 'night'  # night, day, vote
        self.night_actions: dict[int, dict] = {}
        self.votes: dict[int, int] = {}  # voter -> target
        self.eliminated: set[int] = set()
        self.mafia_knows: set[int] = set()
        self.detective_results: dict[int, dict[int, str]] = {}
        self._assign_roles()

    def _assign_roles(self) -> None:
        """Deterministically assign roles using RNG."""
        n = self.num_players
        # 1 mafia, 1 detective, rest villagers
        role_assignments = ['mafia', 'detective'] + ['villager'] * (n - 2)
        # Shuffle deterministically
        for i in range(len(role_assignments) - 1, 0, -1):
            h = hashlib.sha256(
                f"{self.rng.server_seed}:{self.rng.client_seed}:roles:{i}".encode()
            ).hexdigest()
            j = int(h[:8], 16) % (i + 1)
            role_assignments[i], role_assignments[j] = role_assignments[j], role_assignments[i]
        for seat in range(n):
            self.roles[seat] = role_assignments[seat]
        # Mafia knows each other (only 1 mafia in this variant, so no one to know)
        self.mafia_knows = {s for s in range(n) if self.roles[s] == 'mafia'}

    def legal_actions(self, seat: int) -> list[str]:
        if seat not in self.alive:
            return []
        if self.phase == 'night':
            if self.roles[seat] == 'mafia':
                return ['kill']
            elif self.roles[seat] == 'detective':
                return ['inspect']
            else:
                return ['sleep']  # villager does nothing at night
        elif self.phase == 'day':
            return ['vote']
        return []

    def step(self, seat: int, action: str, target: int = -1) -> MiniGameReceipt:
        events = [{"type": "action", "seat": seat, "action": action}]
        deltas: dict[int, float] = {}

        if self.phase == 'night':
            self.night_actions[seat] = {'action': action, 'target': target}
            events.append({"type": "night_action", "seat": seat})

        elif self.phase == 'day':
            if action == 'vote':
                self.votes[seat] = target
                events.append({"type": "vote", "voter": seat, "target": target})

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas=deltas, finished=self.finished, winner=self.winner
        )

    def resolve_night(self) -> dict:
        """Resolve night phase, return results."""
        events = []
        # Process mafia kill
        killed = None
        for seat, action in self.night_actions.items():
            if action['action'] == 'kill' and seat in self.alive:
                killed = action['target']
                if killed in self.alive:
                    self.alive.discard(killed)
                    self.eliminated.add(killed)
                    events.append({"type": "kill", "target": killed})

        # Process detective inspect
        for seat, action in self.night_actions.items():
            if action['action'] == 'inspect' and seat in self.alive:
                target = action['target']
                if target in self.alive:
                    result = self.roles[target]
                    self.detective_results.setdefault(seat, {})[target] = result
                    events.append({"type": "inspect_result",
                                    "detective": seat, "target": target, "result": result})

        self.night_actions = {}
        self.phase = 'day'
        self.votes = {}

        # Check win conditions
        self._check_win()
        return {"events": events, "killed": killed}

    def resolve_vote(self) -> dict:
        """Resolve day vote."""
        from collections import Counter
        vote_counts = Counter(self.votes.values())
        if not vote_counts:
            self.phase = 'night'
            return {"eliminated": None}

        # Most voted gets eliminated (ties = no elimination)
        max_votes = max(vote_counts.values())
        top = [t for t, c in vote_counts.items() if c == max_votes]
        eliminated = None
        if len(top) == 1:
            eliminated = top[0]
            self.alive.discard(eliminated)
            self.eliminated.add(eliminated)

        self.votes = {}
        self.phase = 'night'
        self._check_win()
        return {"eliminated": eliminated}

    def _check_win(self) -> None:
        mafia_alive = sum(1 for s in self.alive if self.roles[s] == 'mafia')
        non_mafia_alive = len(self.alive) - mafia_alive
        if mafia_alive == 0:
            self.finished = True
            self.winner = -1  # village wins
        elif mafia_alive >= non_mafia_alive:
            self.finished = True
            self.winner = 0  # mafia wins

    def view_for_seat(self, seat: int) -> dict:
        """Strict role privacy: only show own role, fellow mafia, or own detective inspections."""
        det_known = self.detective_results.get(seat, {}) if self.roles[seat] == 'detective' else {}
        visible_roles: dict[int, str] = {}
        for s in range(self.num_players):
            if s == seat:
                visible_roles[s] = self.roles[s]
            elif s in self.mafia_knows and self.roles[seat] == 'mafia':
                visible_roles[s] = self.roles[s]  # mafia sees other mafia
            elif s in det_known:
                visible_roles[s] = det_known[s]
            else:
                visible_roles[s] = '?'

        return {
            "your_role": self.roles[seat],
            "roles": visible_roles,
            "alive": list(self.alive),
            "phase": self.phase,
            "eliminated": list(self.eliminated),
            "detective_results": dict(det_known),
            "votes": dict(self.votes),
            "finished": self.finished,
            "winner": self.winner,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 12. JUKEBOX RHYTHM GAME
# ══════════════════════════════════════════════════════════════════════════════

class JukeboxRhythmGame(MiniGameSession):
    GAME_ID = "jukebox_rhythm"
    LANES = ['left', 'center', 'right']
    HIT_WINDOW_MS = 200  # ms window for perfect hit
    GOOD_WINDOW_MS = 400  # ms window for good hit

    SONGS = {
        'saloon_waltz': {'bpm': 120, 'beats': 16, 'difficulty': 'easy'},
        'neon_drive': {'bpm': 140, 'beats': 24, 'difficulty': 'medium'},
        'cyber_storm': {'bpm': 170, 'beats': 32, 'difficulty': 'hard'},
    }

    def __init__(self, rng: ProvablyFairRNG):
        super().__init__(rng, num_players=1)
        self.current_song: Optional[str] = None
        self.beat_map: list[dict] = []  # [{beat_idx, lane, time_ms}]
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.hits = 0
        self.misses = 0
        self.total_beats = 0
        self.current_beat = 0
        self.finished = False

    def select_song(self, song_id: str) -> None:
        if song_id in self.SONGS:
            self.current_song = song_id
            self._generate_beat_map()

    def _generate_beat_map(self) -> None:
        """Generate deterministic beat map from song BPM."""
        song = self.SONGS[self.current_song]
        bpm = song['bpm']
        beat_interval = 60000.0 / bpm  # ms per beat
        self.beat_map = []
        for i in range(song['beats']):
            # Deterministic lane selection
            h = hashlib.sha256(
                f"{self.rng.server_seed}:{self.rng.client_seed}:beat:{i}".encode()
            ).hexdigest()
            lane_idx = int(h[:4], 16) % 3
            self.beat_map.append({
                'beat_idx': i,
                'lane': self.LANES[lane_idx],
                'time_ms': i * beat_interval,
            })
        self.total_beats = len(self.beat_map)

    def legal_actions(self, seat: int) -> list[str]:
        if self.current_song is None:
            return list(self.SONGS.keys())
        if self.finished:
            return ['select_song']
        return ['hit_' + lane for lane in self.LANES] + ['skip']

    def step(self, seat: int, action: str, timing_ms: float = 0.0) -> MiniGameReceipt:
        events = [{"type": "action", "action": action}]
        deltas: dict[int, float] = {}

        if action in self.SONGS:
            self.select_song(action)
            events.append({"type": "song_selected", "song": action})
            return MiniGameReceipt(
                ok=True, state_hash=self._state_hash(), events=events,
                ledger_deltas=deltas, finished=self.finished, winner=None
            )

        if self.current_song is None or self.finished:
            return MiniGameReceipt(
                ok=True, state_hash=self._state_hash(), events=events,
                ledger_deltas=deltas, finished=self.finished, winner=None
            )

        if action.startswith('hit_'):
            lane = action[4:]
            if self.current_beat < len(self.beat_map):
                expected = self.beat_map[self.current_beat]
                if expected['lane'] == lane:
                    time_diff = abs(timing_ms - expected['time_ms'])
                    if time_diff <= self.HIT_WINDOW_MS:
                        self.score += 100
                        self.combo += 1
                        self.hits += 1
                        events.append({"type": "perfect", "lane": lane,
                                        "score": self.score})
                    elif time_diff <= self.GOOD_WINDOW_MS:
                        self.score += 50
                        self.combo += 1
                        self.hits += 1
                        events.append({"type": "good", "lane": lane,
                                        "score": self.score})
                    else:
                        self.combo = 0
                        self.misses += 1
                        events.append({"type": "miss", "lane": lane})
                else:
                    self.combo = 0
                    self.misses += 1
                    events.append({"type": "wrong_lane", "expected": expected['lane']})
            self.current_beat += 1
            self.max_combo = max(self.max_combo, self.combo)

        elif action == 'skip':
            self.current_beat += 1
            self.misses += 1
            self.combo = 0
            events.append({"type": "skip"})

        # Check if song finished
        if self.current_beat >= self.total_beats:
            self.finished = True
            events.append({"type": "song_complete", "score": self.score,
                           "accuracy": self.hits / max(1, self.total_beats)})

        return MiniGameReceipt(
            ok=True, state_hash=self._state_hash(), events=events,
            ledger_deltas=deltas, finished=self.finished, winner=self.winner
        )

    def view_for_seat(self, seat: int) -> dict:
        return {
            "song": self.current_song,
            "song_info": self.SONGS.get(self.current_song),
            "score": self.score,
            "combo": self.combo,
            "max_combo": self.max_combo,
            "hits": self.hits,
            "misses": self.misses,
            "current_beat": self.current_beat,
            "total_beats": self.total_beats,
            "beat_map_preview": self.beat_map[:5],
            "legal_actions": self.legal_actions(seat),
            "finished": self.finished,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 13. GAME MODE REGISTRY & 2D MODAL BRIDGE
# ══════════════════════════════════════════════════════════════════════════════

MINIGAME_REGISTRY: dict[str, type] = {
    'chess': ChessGame,
    'checkers': CheckersGame,
    'texas_holdem': TexasHoldemGame,
    'blackjack': BlackjackGame,
    'slots_lootbox': ProvablyFairSlotsAndLootbox,
    'gwent': GwentCardBattler,
    'fishing': FishingMiniGame,
    'lockpick_hack': LockpickAndHackGame,
    'social_deduction': SocialDeductionGame,
    'jukebox_rhythm': JukeboxRhythmGame,
}


def build_2d_modal_overlay(session: MiniGameSession, seat: int,
                           theme_name: str = 'saloon_wood') -> dict:
    """Compile any MiniGameSession's view_for_seat into a structured 2D modal
    window descriptor compatible with ui_os_world.py.

    Returns a dict with:
      - window: {x, y, w, h, title, modal=True}
      - buttons: [{id, label, rect: {x,y,w,h}, action}]
      - svg_preview: SVG string rendering the modal
      - theme: theme tokens dict
    """
    view = session.view_for_seat(seat)
    game_id = session.GAME_ID

    # Theme definitions
    themes = {
        'saloon_wood': {
            'bg': '#3e2723', 'surface': '#5d4037', 'accent': '#ffab00',
            'text': '#fff8e1', 'border': '#8d6e63', 'radius_px': 4,
        },
        'casino_green': {
            'bg': '#1b5e20', 'surface': '#2e7d32', 'accent': '#ffd600',
            'text': '#ffffff', 'border': '#4caf50', 'radius_px': 8,
        },
        'cyber_neon': {
            'bg': '#0d0d2b', 'surface': '#1a1a4e', 'accent': '#00e5ff',
            'text': '#e0f7fa', 'border': '#7c4dff', 'radius_px': 12,
        },
    }
    theme = themes.get(theme_name, themes['saloon_wood'])

    # Window placement (centered on 1920x1080)
    win_w, win_h = 800, 600
    win_x = (1920 - win_w) // 2
    win_y = (1080 - win_h) // 2

    # Generate buttons from legal actions
    legal = view.get('legal_actions', [])
    buttons = []
    btn_y = win_y + win_h - 80
    btn_w = 120
    btn_h = 40
    btn_gap = 10
    total_btn_w = len(legal) * (btn_w + btn_gap) - btn_gap if legal else 0
    btn_start_x = win_x + (win_w - total_btn_w) // 2

    for i, action in enumerate(legal[:6]):  # Max 6 buttons shown
        action_str = str(action) if not isinstance(action, str) else action
        if len(action_str) > 15:
            action_str = action_str[:12] + '...'
        buttons.append({
            'id': f"btn_{i}",
            'label': action_str,
            'rect': {'x': btn_start_x + i * (btn_w + btn_gap),
                     'y': btn_y, 'w': btn_w, 'h': btn_h},
            'action': action,
        })

    # Build SVG preview
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{win_w}" height="{win_h}">',
        f'<rect x="0" y="0" width="{win_w}" height="{win_h}" '
        f'rx="{theme["radius_px"]}" fill="{theme["bg"]}" '
        f'stroke="{theme["border"]}" stroke-width="2"/>',
        f'<text x="{win_w//2}" y="30" text-anchor="middle" '
        f'font-size="18" fill="{theme["text"]}" font-weight="bold">'
        f'{game_id.upper()}</text>',
    ]
    # Render game state as text
    y_offset = 60
    for key, val in list(view.items())[:8]:
        if key in ('legal_actions', 'board', 'hands', 'hole_cards'):
            continue
        val_str = str(val)[:50]
        svg_lines.append(
            f'<text x="20" y="{y_offset}" font-size="12" '
            f'fill="{theme["text"]}">{key}: {val_str}</text>')
        y_offset += 18

    # Render buttons in SVG
    for btn in buttons:
        bx = btn['rect']['x'] - win_x
        by = btn['rect']['y'] - win_y
        svg_lines.append(
            f'<rect x="{bx}" y="{by}" width="{btn["rect"]["w"]}" '
            f'height="{btn["rect"]["h"]}" rx="4" fill="{theme["accent"]}" '
            f'stroke="{theme["border"]}" stroke-width="1"/>')
        svg_lines.append(
            f'<text x="{bx + btn["rect"]["w"]//2}" y="{by + 25}" '
            f'text-anchor="middle" font-size="11" '
            f'fill="{theme["bg"]}">{btn["label"]}</text>')

    svg_lines.append('</svg>')
    svg_str = '\n'.join(svg_lines)

    return {
        'window': {
            'x': win_x, 'y': win_y, 'w': win_w, 'h': win_h,
            'title': f"{game_id} — Seat {seat}",
            'modal': True,
        },
        'buttons': buttons,
        'svg_preview': svg_str,
        'theme': theme,
        'game_id': game_id,
        'seat': seat,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 14. GAME MODE DIRECTOR (3D Match & Mode Ruleset Engine)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GameModeSpec:
    mode_id: str
    team_policy: str  # 'ffa', 'teams', 'coop', 'none'
    respawn_policy: str  # 'instant', 'timed', 'none'
    zone_policy: str  # 'static', 'shrinking', 'extraction'
    win_condition: str  # 'score_limit', 'lms', 'extraction', 'objective', 'lap'
    persistence: bool  # save state between sessions
    max_players: int
    score_limit: int
    friendly_fire: bool


GAMEMODE_PRESETS: dict[str, GameModeSpec] = {
    'ffa_deathmatch': GameModeSpec(
        'ffa_deathmatch', 'ffa', 'instant', 'static',
        'score_limit', False, 16, 30, False),
    'team_deathmatch': GameModeSpec(
        'team_deathmatch', 'teams', 'instant', 'static',
        'score_limit', False, 16, 50, False),
    'battle_royale_lms': GameModeSpec(
        'battle_royale_lms', 'ffa', 'none', 'shrinking',
        'lms', False, 100, 1, False),
    'extraction': GameModeSpec(
        'extraction', 'coop', 'none', 'extraction',
        'extraction', True, 4, 1, False),
    'ctf': GameModeSpec(
        'ctf', 'teams', 'instant', 'static',
        'objective', False, 16, 3, False),
    'domination': GameModeSpec(
        'domination', 'teams', 'instant', 'static',
        'objective', False, 16, 200, False),
    'coop_horde': GameModeSpec(
        'coop_horde', 'coop', 'instant', 'static',
        'objective', True, 4, 10, False),
    'coop_heist': GameModeSpec(
        'coop_heist', 'coop', 'none', 'static',
        'objective', True, 4, 1, False),
    'story_only': GameModeSpec(
        'story_only', 'none', 'instant', 'static',
        'objective', True, 1, 1, False),
    'open_world_sandbox': GameModeSpec(
        'open_world_sandbox', 'none', 'instant', 'static',
        'objective', True, 999, 0, True),
    'creative_builder': GameModeSpec(
        'creative_builder', 'none', 'none', 'static',
        'objective', True, 999, 0, False),
    'asymmetric_1v4': GameModeSpec(
        'asymmetric_1v4', 'teams', 'instant', 'static',
        'objective', False, 5, 1, True),
    'prop_hunt': GameModeSpec(
        'prop_hunt', 'teams', 'instant', 'static',
        'objective', False, 12, 1, False),
    'street_race': GameModeSpec(
        'street_race', 'ffa', 'none', 'static',
        'lap', False, 8, 3, False),
}


class GameModeDirector:
    """Deterministic tick-based game mode ruleset engine."""

    def __init__(self, spec: GameModeSpec, players: list[dict]):
        self.spec = spec
        self.players = {p['id']: p for p in players}
        self.scores: dict[str, int] = {p['id']: 0 for p in players}
        self.alive: set[str] = {p['id'] for p in players}
        self.tick_count = 0
        self.finished = False
        self.winner: Optional[str] = None
        # Mode-specific state
        self.storm_radius = 500.0
        self.storm_center = (0.0, 0.0)
        self.extract_zone: Optional[tuple[float, float, float]] = None
        self.flags: dict[str, Optional[str]] = {}  # team -> carrier
        self.capture_points: dict[str, Optional[str]] = {}
        self.wave_number = 0
        self.enemies_alive = 0
        self.checkpoints: dict[str, int] = {}
        self.laps: dict[str, int] = {}
        self.loot_carried: dict[str, list[str]] = {p['id']: [] for p in players}
        self.player_positions: dict[str, tuple[float, float]] = {
            p['id']: (p.get('x', 0.0), p.get('y', 0.0)) for p in players
        }

    def tick(self, dt: float) -> dict:
        """Advance game state by dt seconds. Returns events."""
        self.tick_count += 1
        events: list[dict] = []

        if self.spec.zone_policy == 'shrinking':
            # Shrink storm radius
            self.storm_radius = max(10.0, self.storm_radius - dt * 2.0)
            # Damage players outside ring
            for pid in list(self.alive):
                px, py = self.player_positions.get(pid, (0, 0))
                dist = math.sqrt((px - self.storm_center[0])**2 +
                                 (py - self.storm_center[1])**2)
                if dist > self.storm_radius:
                    events.append({"type": "storm_damage", "player": pid})
                    # Player takes damage (simplified: eliminated after sustained exposure)
                    if self.tick_count % 10 == 0:  # every 10 ticks outside = eliminated
                        self.alive.discard(pid)
                        events.append({"type": "eliminated", "player": pid})

        # Check win conditions
        if self.spec.win_condition == 'score_limit':
            for pid, score in self.scores.items():
                if score >= self.spec.score_limit:
                    self.finished = True
                    self.winner = pid
                    events.append({"type": "victory", "player": pid})
                    break

        elif self.spec.win_condition == 'lms':
            if len(self.alive) <= 1:
                self.finished = True
                survivor = next(iter(self.alive)) if self.alive else None
                self.winner = survivor
                if survivor:
                    events.append({"type": "last_man_standing", "player": survivor})

        elif self.spec.win_condition == 'lap':
            # Check lap completion
            total_laps = self.spec.score_limit
            for pid, laps_done in self.laps.items():
                if laps_done >= total_laps:
                    self.finished = True
                    self.winner = pid
                    events.append({"type": "race_winner", "player": pid})
                    break

        return {"events": events, "tick": self.tick_count}

    def record_event(self, event: dict) -> dict:
        """Process a game event (kill, capture, checkpoint, etc.)."""
        events_out: list[dict] = []
        etype = event.get('type', '')

        if etype == 'kill':
            killer = event.get('killer', '')
            victim = event.get('victim', '')
            if killer in self.scores:
                self.scores[killer] += 1
                events_out.append({"type": "score", "player": killer,
                                    "score": self.scores[killer]})
            if victim in self.alive and self.spec.respawn_policy == 'none':
                self.alive.discard(victim)
                events_out.append({"type": "eliminated", "player": victim})
            elif victim in self.alive:
                # Respawn after delay (simplified: instant)
                events_out.append({"type": "respawn", "player": victim})

        elif etype == 'flag_pickup':
            team = event.get('team', '')
            player = event.get('player', '')
            self.flags[team] = player
            events_out.append({"type": "flag_taken", "team": team, "player": player})

        elif etype == 'flag_capture':
            team = event.get('team', '')
            player = event.get('player', '')
            self.scores[player] = self.scores.get(player, 0) + 1
            self.flags[team] = None
            events_out.append({"type": "capture", "team": team, "player": player,
                                "score": self.scores[player]})

        elif etype == 'capture_point':
            point_id = event.get('point_id', '')
            team = event.get('team', '')
            self.capture_points[point_id] = team
            events_out.append({"type": "point_captured", "point": point_id,
                                "team": team})

        elif etype == 'wave_spawn':
            self.wave_number += 1
            count = event.get('count', 5 + self.wave_number * 3)
            self.enemies_alive += count
            events_out.append({"type": "wave_start", "wave": self.wave_number,
                                "enemies": count})

        elif etype == 'enemy_killed':
            self.enemies_alive = max(0, self.enemies_alive - 1)
            if self.enemies_alive == 0 and self.spec.mode_id == 'coop_horde':
                events_out.append({"type": "wave_clear", "wave": self.wave_number})

        elif etype == 'checkpoint':
            player = event.get('player', '')
            cp_id = event.get('checkpoint_id', '')
            self.checkpoints[player] = self.checkpoints.get(player, 0) + 1
            events_out.append({"type": "checkpoint", "player": player,
                                "count": self.checkpoints[player]})

        elif etype == 'lap_complete':
            player = event.get('player', '')
            self.laps[player] = self.laps.get(player, 0) + 1
            events_out.append({"type": "lap", "player": player,
                                "laps": self.laps[player]})

        elif etype == 'loot_pickup':
            player = event.get('player', '')
            item = event.get('item', '')
            if player in self.loot_carried:
                self.loot_carried[player].append(item)
            events_out.append({"type": "loot_taken", "player": player, "item": item})

        elif etype == 'extract':
            player = event.get('player', '')
            # Loot is kept on successful extraction
            kept = self.loot_carried.get(player, [])
            events_out.append({"type": "extracted", "player": player,
                                "loot_kept": kept})
            self.loot_carried[player] = []

        elif etype == 'player_death':
            player = event.get('player', '')
            # Loot is lost on death (extraction mode)
            lost = self.loot_carried.get(player, [])
            self.loot_carried[player] = []
            if self.spec.respawn_policy == 'none':
                self.alive.discard(player)
            events_out.append({"type": "death", "player": player,
                                "loot_lost": lost})

        # Check win conditions after every event
        self._check_win_condition(events_out)

        return {"events": events_out}

    def _check_win_condition(self, events_out: list[dict]) -> None:
        """Check and set win condition after events."""
        if self.finished:
            return
        if self.spec.win_condition == 'score_limit':
            for pid, score in self.scores.items():
                if score >= self.spec.score_limit:
                    self.finished = True
                    self.winner = pid
                    events_out.append({"type": "victory", "player": pid})
                    break
        elif self.spec.win_condition == 'lms':
            if len(self.alive) <= 1:
                self.finished = True
                survivor = next(iter(self.alive)) if self.alive else None
                self.winner = survivor
                if survivor:
                    events_out.append({"type": "last_man_standing", "player": survivor})
        elif self.spec.win_condition == 'lap':
            total_laps = self.spec.score_limit
            for pid, laps_done in self.laps.items():
                if laps_done >= total_laps:
                    self.finished = True
                    self.winner = pid
                    events_out.append({"type": "race_winner", "player": pid})
                    break

    def get_state(self) -> dict:
        return {
            "mode_id": self.spec.mode_id,
            "scores": dict(self.scores),
            "alive": list(self.alive),
            "tick": self.tick_count,
            "finished": self.finished,
            "winner": self.winner,
            "storm_radius": self.storm_radius,
            "wave": self.wave_number,
            "enemies_alive": self.enemies_alive,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 15. SELF-TEST (Hermetic)
# ══════════════════════════════════════════════════════════════════════════════

def _self_test() -> bool:
    """Comprehensive hermetic tests. Returns True if all pass."""
    errors: list[str] = []
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str = ""):
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        else:
            errors.append(f"FAIL: {name} {detail}")

    # --- ProvablyFairRNG ---
    rng = ProvablyFairRNG("server123", "client456")
    ch = rng.commit_hash()
    # Commitment binds BOTH seeds (server reveals pre-game, clients verify post-game)
    check("RNG commit_hash", len(ch) == 64
          and ch == hashlib.sha256(b"server123|client456").hexdigest())
    check("RNG verify_commit", ProvablyFairRNG.verify_commit("server123", ch, "client456"))
    check("RNG verify_commit wrong client", not ProvablyFairRNG.verify_commit("server123", ch, "other"))
    check("RNG verify_commit bad", not ProvablyFairRNG.verify_commit("wrong", ch, "client456"))
    f1 = rng.roll_float(0)
    f2 = rng.roll_float(0)
    check("RNG deterministic", f1 == f2)
    check("RNG range", 0.0 <= f1 < 1.0)
    f3 = rng.roll_float(1)
    check("RNG different nonce", f1 != f3)

    # --- Chess ---
    chess = ChessGame(ProvablyFairRNG("chess_test", "seat1"))
    check("Chess initial board", len(chess.board) == 8 and len(chess.board[0]) == 8)
    # White pawn e2-e4
    legal = chess.legal_actions(0)
    check("Chess has legal moves", len(legal) > 0)
    # Find and play e2-e4 (row 6, col 4 -> row 4, col 4)
    h_before = chess._state_hash()
    e2_e4 = ((6, 4), (4, 4))
    if e2_e4 in legal:
        receipt = chess.step(0, e2_e4)
        check("Chess move ok", receipt.ok)
        check("Chess board updated", chess.board[4][4] == 'P' and chess.board[6][4] == '.')
        check("Chess state hash reflects board", receipt.state_hash != h_before)
    # Test check detection
    check("Chess not in check initially", not chess._in_check('white'))
    # Test pinned piece legality: White K at (7,4), White R at (6,4), Black r at (0,4)
    pin_g = ChessGame(ProvablyFairRNG("pin_test", "s"))
    pin_g.board = [['.' for _ in range(8)] for _ in range(8)]
    pin_g.board[7][4] = 'K'
    pin_g.board[6][4] = 'R'
    pin_g.board[0][4] = 'r'
    pin_g.board[0][0] = 'k'
    pin_moves = pin_g._legal_moves_from(6, 4)
    check("Chess pinned rook stays on e-file", all(c == 4 for (_, c) in pin_moves) and len(pin_moves) > 0)
    # Test pawn diagonal check blocks king stepping into attack
    pawn_g = ChessGame(ProvablyFairRNG("pawn_chk", "s"))
    pawn_g.board = [['.' for _ in range(8)] for _ in range(8)]
    pawn_g.board[4][4] = 'K'
    pawn_g.board[2][3] = 'p'  # attacks (3,2) and (3,4)
    pawn_g.board[0][0] = 'k'
    k_moves = pawn_g._legal_moves_from(4, 4)
    check("Chess king blocked from black pawn attack", (3, 4) not in k_moves and (3, 3) in k_moves)
    # Test en-passant removes captured pawn
    ep_g = ChessGame(ProvablyFairRNG("ep_test", "s"))
    ep_g.board = [['.' for _ in range(8)] for _ in range(8)]
    ep_g.board[7][4] = 'K'
    ep_g.board[0][4] = 'k'
    ep_g.board[3][4] = 'P'  # white pawn on e5
    ep_g.board[1][3] = 'p'  # black pawn on d7
    ep_g.white_to_move = False
    ep_g.step(1, ((1, 3), (3, 3)))  # d7-d5 sets en_passant=(2,3)
    ep_rec = ep_g.step(0, ((3, 4), (2, 3)))  # e5xd6 en passant
    check("Chess en passant removes enemy pawn", ep_g.board[3][3] == '.' and ep_g.board[2][3] == 'P')
    # Test Fool's Mate checkmate detection (1. f3 e5 2. g4 Qh4#)
    mate_g = ChessGame(ProvablyFairRNG("mate_test", "s"))
    mate_g.step(0, ((6, 5), (5, 5)))  # f2-f3
    mate_g.step(1, ((1, 4), (3, 4)))  # e7-e5
    mate_g.step(0, ((6, 6), (4, 6)))  # g2-g4
    mate_rec = mate_g.step(1, ((0, 3), (4, 7)))  # Qd8-h4#
    check("Chess checkmate detected", mate_rec.finished and mate_rec.winner == 1 and any(e.get("type") == "checkmate" for e in mate_rec.events))

    # --- Checkers ---
    checkers = CheckersGame(ProvablyFairRNG("check_test", "s0"))
    check("Checkers board init", len(checkers.board) == 8)
    # Count pieces
    red_pieces = checkers._get_pieces('red')
    black_pieces = checkers._get_pieces('black')
    check("Checkers piece count", len(red_pieces) == 12 and len(black_pieces) == 12)
    # Test legal actions exist
    legal_c = checkers.legal_actions(0)
    check("Checkers has moves", len(legal_c) > 0)

    # --- Texas Holdem ---
    holdem = TexasHoldemGame(ProvablyFairRNG("poker_test", "dealer"), num_players=2)
    check("Holdem deck size", len(holdem.deck) == 52)
    check("Holdem hole cards dealt", len(holdem.hole_cards[0]) == 2)
    # Hidden info masking
    view = holdem.view_for_seat(0)
    opp_cards = view['hole_cards'][1]
    check("Holdem hidden info masking", opp_cards == ['??', '??'])
    # Hand evaluator
    royal = ['As', 'Ks', 'Qs', 'Js', '10s']
    rank_sf = TexasHoldemGame._eval_5(royal)
    rank_flush = TexasHoldemGame._eval_5(['9h', 'Kh', '2h', '7h', '3h'])
    check("Hand eval: SF > flush", rank_sf > rank_flush)
    # Chip conservation
    initial_total = sum(holdem.chips.values()) + holdem.pot
    check("Holdem chip conservation init", abs(initial_total - 2000.0) < 0.01)

    # --- Blackjack ---
    bj = BlackjackGame(ProvablyFairRNG("bj_test", "player1"), num_players=1)
    check("BJ hand dealt", len(bj.player_hands[0]) == 2)
    check("BJ dealer hand", len(bj.dealer_hand) == 2)
    val, soft = BlackjackGame._hand_value(['Ah', 'Kh'])
    check("BJ hand value", val == 21 and not soft)
    val2, soft2 = BlackjackGame._hand_value(['Ah', '5d'])
    check("BJ soft ace", val2 == 16 and soft2)

    # --- Slots & Lootbox (Pity Timer) ---
    slots = ProvablyFairSlotsAndLootbox(
        ProvablyFairRNG("slots_test", "gambler"), mode='lootbox')
    # Pull until pity triggers
    legendary_count = 0
    for i in range(slots.PITY_THRESHOLD):
        result = slots.step(0, 'open')
        if result.events[0].get('rarity') == 'legendary':
            legendary_count += 1
    check("Lootbox pity guarantee", legendary_count >= 1,
          f"got {legendary_count} legendaries in {slots.PITY_THRESHOLD} pulls")

    # --- Gwent (Best of 3) ---
    gwent = GwentCardBattler(ProvablyFairRNG("gwent_test", "p1"))
    check("Gwent hands dealt", len(gwent.hands[0]) == 10)
    # Hidden hand masking
    gv = gwent.view_for_seat(0)
    check("Gwent hidden hand", gv['hands'][1][0]['type'] == '?')

    # --- Fishing ---
    fishing = FishingMiniGame(ProvablyFairRNG("fish_test", "angler"))
    check("Fishing initial phase", fishing.phase == 'idle')
    fishing.step(0, 'cast')
    check("Fishing cast", fishing.phase == 'casting')
    fishing.step(0, 'set_power', power=0.8)
    # Either hooked or waiting
    check("Fishing post-cast", fishing.phase in ('hooked', 'waiting'))

    # --- Lockpick & Hack ---
    lockpick = LockpickAndHackGame(
        ProvablyFairRNG("lock_test", "thief"), mode='lockpick')
    check("Lockpick pins", len(lockpick.pin_targets) == 5)
    check("Lockpick picks", lockpick.picks_remaining == 3)
    # Hex hack
    hexhack = LockpickAndHackGame(
        ProvablyFairRNG("hack_test", "hacker"), mode='hex_hack')
    check("Hex hack grid", len(hexhack.hex_grid) == 4)
    check("Hex hack target", len(hexhack.hex_target) == 4)

    # --- Social Deduction ---
    mafia = SocialDeductionGame(
        ProvablyFairRNG("mafia_test", "town"), num_players=5)
    check("Mafia role assignment", len(mafia.roles) == 5)
    check("Mafia has 1 mafia", sum(1 for r in mafia.roles.values() if r == 'mafia') == 1)
    check("Mafia has 1 detective", sum(1 for r in mafia.roles.values() if r == 'detective') == 1)
    # Role privacy
    mv = mafia.view_for_seat(0)
    check("Mafia role privacy", mv['your_role'] in ('mafia', 'detective', 'villager'))
    # Other roles hidden (unless same team)
    for s in range(1, 5):
        if mafia.roles[0] != 'mafia' or mafia.roles[s] != 'mafia':
            if mafia.roles[s] != 'mafia' or mafia.roles[0] != 'mafia':
                check(f"Mafia hides role seat {s}", mv['roles'][s] == '?')

    # --- Jukebox Rhythm ---
    juke = JukeboxRhythmGame(ProvablyFairRNG("music_test", "player"))
    check("Jukebox songs available", len(juke.legal_actions(0)) == 3)
    juke.step(0, 'saloon_waltz')
    check("Jukebox song selected", juke.current_song == 'saloon_waltz')
    check("Jukebox beat map", len(juke.beat_map) == 16)

    # --- 2D Modal Overlay ---
    chess2 = ChessGame(ProvablyFairRNG("overlay_test", "s"))
    overlay = build_2d_modal_overlay(chess2, 0, 'saloon_wood')
    check("Overlay has window", overlay['window']['modal'] is True)
    check("Overlay window rect", overlay['window']['w'] == 800)
    check("Overlay has buttons", len(overlay['buttons']) > 0)
    check("Overlay has SVG", '<svg' in overlay['svg_preview'])
    check("Overlay buttons have rects",
          all('rect' in b and 'x' in b['rect'] for b in overlay['buttons']))

    # --- GameModeDirector Presets ---
    check("All 14 presets present", len(GAMEMODE_PRESETS) == 14,
          f"got {len(GAMEMODE_PRESETS)}")

    # FFA kill win
    ffa_spec = GAMEMODE_PRESETS['ffa_deathmatch']
    ffa_players = [{'id': f'p{i}', 'x': i*10.0, 'y': 0.0} for i in range(4)]
    director = GameModeDirector(ffa_spec, ffa_players)
    for i in range(30):
        director.record_event({'type': 'kill', 'killer': 'p0', 'victim': f'p{(i%3)+1}'})
    check("FFA score limit win", director.finished and director.winner == 'p0')

    # Battle Royale LMS
    br_spec = GAMEMODE_PRESETS['battle_royale_lms']
    br_players = [{'id': f'br{i}', 'x': 0.0, 'y': 0.0} for i in range(4)]
    br_dir = GameModeDirector(br_spec, br_players)
    # Simulate storm shrinking and eliminating
    for _ in range(200):
        br_dir.tick(1.0)
    # Force eliminate 3 players
    for pid in ['br1', 'br2', 'br3']:
        br_dir.alive.discard(pid)
    br_dir.tick(1.0)
    check("BR LMS win", br_dir.finished and br_dir.winner == 'br0')

    # Extraction keep-vs-drop
    ext_spec = GAMEMODE_PRESETS['extraction']
    ext_players = [{'id': 'ext0', 'x': 0, 'y': 0}]
    ext_dir = GameModeDirector(ext_spec, ext_players)
    ext_dir.record_event({'type': 'loot_pickup', 'player': 'ext0', 'item': 'gold_bar'})
    ext_dir.record_event({'type': 'extract', 'player': 'ext0'})
    # Now test death loses loot
    ext_dir.record_event({'type': 'loot_pickup', 'player': 'ext0', 'item': 'diamond'})
    res = ext_dir.record_event({'type': 'player_death', 'player': 'ext0'})
    loot_lost = [e for e in res['events'] if e['type'] == 'death']
    check("Extraction loot lost on death",
          len(loot_lost) > 0 and 'diamond' in loot_lost[0]['loot_lost'])

    # CTF capture
    ctf_spec = GAMEMODE_PRESETS['ctf']
    ctf_players = [{'id': 'a1', 'x': 0, 'y': 0}, {'id': 'b1', 'x': 100, 'y': 0}]
    ctf_dir = GameModeDirector(ctf_spec, ctf_players)
    ctf_dir.record_event({'type': 'flag_pickup', 'team': 'red', 'player': 'a1'})
    res = ctf_dir.record_event({'type': 'flag_capture', 'team': 'red', 'player': 'a1'})
    check("CTF capture scores", any(e['type'] == 'capture' for e in res['events']))

    # Co-op Horde wave clear
    horde_spec = GAMEMODE_PRESETS['coop_horde']
    horde_players = [{'id': 'h0', 'x': 0, 'y': 0}]
    horde_dir = GameModeDirector(horde_spec, horde_players)
    horde_dir.record_event({'type': 'wave_spawn', 'count': 3})
    check("Horde wave spawned", horde_dir.wave_number == 1 and horde_dir.enemies_alive == 3)
    for _ in range(3):
        horde_dir.record_event({'type': 'enemy_killed'})
    check("Horde wave clear", horde_dir.enemies_alive == 0)

    # Street Race lap win
    race_spec = GAMEMODE_PRESETS['street_race']
    race_players = [{'id': 'r0', 'x': 0, 'y': 0}, {'id': 'r1', 'x': 10, 'y': 0}]
    race_dir = GameModeDirector(race_spec, race_players)
    for lap in range(3):
        race_dir.record_event({'type': 'lap_complete', 'player': 'r0'})
        race_dir.tick(0.1)
    check("Street Race lap win", race_dir.finished and race_dir.winner == 'r0')

    # Domination capture point
    dom_spec = GAMEMODE_PRESETS['domination']
    dom_players = [{'id': 'd1', 'x': 0, 'y': 0}, {'id': 'd2', 'x': 50, 'y': 0}]
    dom_dir = GameModeDirector(dom_spec, dom_players)
    res = dom_dir.record_event({'type': 'capture_point', 'point_id': 'A', 'team': 'blue'})
    check("Domination capture", any(e['type'] == 'point_captured' for e in res['events']))

    # All presets have correct structure
    for mode_id, spec in GAMEMODE_PRESETS.items():
        check(f"Preset {mode_id} fields",
              spec.mode_id == mode_id and spec.max_players > 0)

    # --- Chip conservation across poker hands ---
    holdem2 = TexasHoldemGame(ProvablyFairRNG("conservation_test", "p"), num_players=2)
    total_before = sum(holdem2.chips.values()) + holdem2.pot
    # Play through a full hand
    holdem2.step(0, 'call')
    holdem2.step(1, 'check')
    # Advance to showdown by calling
    for _ in range(10):
        if holdem2.finished:
            break
        if holdem2.phase == 'river' or holdem2.phase == 'showdown':
            holdem2.step(0, 'check')
            if not holdem2.finished:
                holdem2.step(1, 'check')
        else:
            holdem2.step(0, 'check')
            if not holdem2.finished:
                holdem2.step(1, 'check')
    total_after = sum(holdem2.chips.values()) + holdem2.pot
    check("Holdem chip conservation", abs(total_before - total_after) < 0.01,
          f"before={total_before} after={total_after}")

    # Report
    print(f"\n{'='*60}")
    print(f"SELF-TEST RESULTS: {passed}/{total} passed")
    if errors:
        print(f"\n{len(errors)} FAILURES:")
        for e in errors:
            print(f"  {e}")
    print(f"{'='*60}\n")
    return len(errors) == 0


# ══════════════════════════════════════════════════════════════════════════════
# 16. DEMO
# ══════════════════════════════════════════════════════════════════════════════

def _demo() -> dict:
    """Run a miniature multi-game arcade + Battle Royale demo, print JSON metrics."""
    metrics: dict[str, Any] = {}

    # --- Mini-game arcade showcase ---
    arcade_results = {}

    # Chess: play 4 moves
    chess = ChessGame(ProvablyFairRNG("demo_chess", "demo_client"))
    moves_played = 0
    for seat in [0, 1, 0, 1]:
        legal = chess.legal_actions(seat)
        if legal and not chess.finished:
            chess.step(seat, legal[0])
            moves_played += 1
    arcade_results['chess'] = {"moves_played": moves_played,
                                "state_hash": chess._state_hash()}

    # Blackjack: play a hand
    bj = BlackjackGame(ProvablyFairRNG("demo_bj", "demo_player"), num_players=1)
    actions_taken = []
    while not bj.finished and len(actions_taken) < 5:
        legal = bj.legal_actions(0)
        if not legal:
            break
        action = 'hit' if 'hit' in legal else legal[0]
        bj.step(0, action)
        actions_taken.append(action)
    arcade_results['blackjack'] = {"actions": actions_taken,
                                    "phase": bj.phase}

    # Slots: 5 spins
    slots = ProvablyFairSlotsAndLootbox(
        ProvablyFairRNG("demo_slots", "demo_gambler"), mode='slots')
    spin_results = []
    for _ in range(5):
        r = slots.step(0, 'spin')
        spin_results.append(r.events[0].get('symbols', []))
    arcade_results['slots'] = {"spins": spin_results}

    # Fishing: cast and play
    fishing = FishingMiniGame(ProvablyFairRNG("demo_fish", "demo_angler"))
    fishing.step(0, 'cast')
    fishing.step(0, 'set_power', power=0.9)
    if fishing.phase == 'hooked':
        for _ in range(5):
            if fishing.phase != 'hooked':
                break
            fishing.step(0, 'reel')
    arcade_results['fishing'] = {"phase": fishing.phase, "catches": fishing.catches}

    # 2D Modal overlay demo
    chess_demo = ChessGame(ProvablyFairRNG("demo_overlay", "s"))
    overlay = build_2d_modal_overlay(chess_demo, 0, 'casino_green')
    arcade_results['modal_overlay'] = {
        "window": overlay['window'],
        "button_count": len(overlay['buttons']),
        "svg_length": len(overlay['svg_preview']),
    }

    metrics['arcade'] = arcade_results

    # --- Battle Royale Match Demo ---
    br_spec = GAMEMODE_PRESETS['battle_royale_lms']
    br_players = [{'id': f'survivor_{i}', 'x': float(i * 20), 'y': 0.0}
                  for i in range(8)]
    br_dir = GameModeDirector(br_spec, br_players)

    # Simulate 100 ticks with storm shrinking
    tick_log = []
    for t in range(100):
        result = br_dir.tick(1.0)
        if result['events']:
            tick_log.extend(result['events'])
        if br_dir.finished:
            break

    # Force some eliminations via kills
    victims = ['survivor_1', 'survivor_2', 'survivor_3', 'survivor_4']
    for v in victims:
        if not br_dir.finished:
            br_dir.record_event({'type': 'kill', 'killer': 'survivor_0', 'victim': v})
            br_dir.tick(0.5)

    metrics['battle_royale'] = {
        "ticks_run": br_dir.tick_count,
        "initial_radius": 500.0,
        "final_radius": br_dir.storm_radius,
        "alive_count": len(br_dir.alive),
        "winner": br_dir.winner,
        "finished": br_dir.finished,
        "eliminations": len(victims),
    }

    # --- Extraction demo ---
    ext_spec = GAMEMODE_PRESETS['extraction']
    ext_dir = GameModeDirector(ext_spec, [{'id': 'raider', 'x': 0, 'y': 0}])
    ext_dir.record_event({'type': 'loot_pickup', 'player': 'raider', 'item': 'weapon_case'})
    ext_dir.record_event({'type': 'loot_pickup', 'player': 'raider', 'item': 'intel_drive'})
    ext_result = ext_dir.record_event({'type': 'extract', 'player': 'raider'})
    metrics['extraction'] = {
        "loot_collected": 2,
        "extracted": True,
        "events": [e['type'] for e in ext_result['events']],
    }

    # --- Street Race demo ---
    race_spec = GAMEMODE_PRESETS['street_race']
    race_dir = GameModeDirector(race_spec, [
        {'id': 'driver_a', 'x': 0, 'y': 0},
        {'id': 'driver_b', 'x': 5, 'y': 0},
    ])
    for lap in range(3):
        race_dir.record_event({'type': 'lap_complete', 'player': 'driver_a'})
        race_dir.record_event({'type': 'lap_complete', 'player': 'driver_b'})
        race_dir.tick(0.5)
    metrics['street_race'] = {
        "laps_completed": race_dir.laps,
        "winner": race_dir.winner,
        "finished": race_dir.finished,
    }

    # Print JSON
    output = json.dumps(metrics, indent=2, default=str)
    print(output)
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# 17. CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="OmniWorld MiniGame Arcade & GameModeDirector")
    parser.add_argument('--self-test', action='store_true',
                        help='Run hermetic self-tests')
    parser.add_argument('--demo', action='store_true',
                        help='Run demo and print JSON metrics')
    args = parser.parse_args()

    if args.self_test:
        success = _self_test()
        sys.exit(0 if success else 1)
    elif args.demo:
        _demo()
        sys.exit(0)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == '__main__':
    main()
