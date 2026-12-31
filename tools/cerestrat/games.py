"""CereStrat §7 P0 Exact Perfect-Information Game Environments (Tic-Tac-Toe & Connect Four)."""
from __future__ import annotations

import json
from typing import Any

from .contracts import Step

_TTT_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)


class TicTacToeEnv:
    """Exact 3x3 Tic-Tac-Toe implementing CereStrat §3 `Environment` with snapshot/restore."""

    env_id = "game.tictactoe.v1"
    agents = ("p0", "p1")

    def __init__(self) -> None:
        self._board: list[int] = [0] * 9  # 0=empty, 1=p0(X), -1=p1(O)
        self._turn: int = 1  # 1=p0, -1=p1
        self._winner: int | None = None  # 1, -1, 0 (draw), None (ongoing)
        self._steps: int = 0
        self._seed: int = 0

    def reset(self, seed: int = 0, scenario: dict[str, Any] | None = None) -> dict[str, Any]:
        self._seed = int(seed)
        self._board = [0] * 9
        self._turn = 1
        self._winner = None
        self._steps = 0
        if scenario:
            board = scenario.get("board")
            if board is not None:
                if len(board) != 9 or any(v not in (-1, 0, 1) for v in board):
                    raise ValueError("invalid tictactoe scenario board")
                self._board = [int(v) for v in board]
            turn = scenario.get("turn")
            if turn is not None:
                if int(turn) not in (-1, 1):
                    raise ValueError("invalid tictactoe turn")
                self._turn = int(turn)
            else:
                n_x = sum(1 for v in self._board if v == 1)
                n_o = sum(1 for v in self._board if v == -1)
                self._turn = 1 if n_x <= n_o else -1
            self._steps = sum(1 for v in self._board if v != 0)
            self._winner = self._detect_terminal()
        return self.observe(self.current_agent())

    def current_agent(self) -> str:
        return "p0" if self._turn == 1 else "p1"

    def is_terminal(self) -> bool:
        return self._winner is not None

    def _detect_terminal(self) -> int | None:
        b = self._board
        for i, j, k in _TTT_LINES:
            s = b[i] + b[j] + b[k]
            if s == 3:
                return 1
            if s == -3:
                return -1
        if all(v != 0 for v in b):
            return 0
        return None

    def observe(self, agent_id: str) -> dict[str, Any]:
        if agent_id not in self.agents:
            raise ValueError(f"unknown agent_id: {agent_id}")
        sign = 1 if agent_id == "p0" else -1
        return {
            "board": [v * sign for v in self._board],
            "raw_board": list(self._board),
            "current_agent": self.current_agent(),
            "legal_actions": self.legal_actions(agent_id),
            "terminal": self.is_terminal(),
        }

    def legal_actions(self, agent_id: str) -> list[int]:
        if self.is_terminal() or agent_id != self.current_agent():
            return []
        return [i for i, v in enumerate(self._board) if v == 0]

    def step(self, actions: dict[str, Any]) -> Step:
        if self.is_terminal():
            raise ValueError("cannot step terminal TicTacToeEnv")
        agent = self.current_agent()
        if agent not in actions:
            raise ValueError(f"missing action for active agent {agent}")
        act = int(actions[agent])
        if act < 0 or act >= 9 or self._board[act] != 0:
            raise ValueError(f"illegal TicTacToe action {act}")
        self._board[act] = self._turn
        self._steps += 1
        self._winner = self._detect_terminal()
        if self._winner is None:
            self._turn = -self._turn
            rewards = {"p0": 0.0, "p1": 0.0}
        elif self._winner == 1:
            rewards = {"p0": 1.0, "p1": -1.0}
        elif self._winner == -1:
            rewards = {"p0": -1.0, "p1": 1.0}
        else:
            rewards = {"p0": 0.0, "p1": 0.0}
        return Step(
            observation=self.observe(self.current_agent()),
            rewards=rewards,
            terminated=self.is_terminal(),
            truncated=False,
            info={"winner": self._winner, "steps": self._steps},
        )

    def snapshot(self) -> bytes:
        return json.dumps(
            {"b": self._board, "t": self._turn, "w": self._winner, "s": self._steps},
            separators=(",", ":"),
        ).encode("utf-8")

    def restore(self, snapshot: bytes) -> None:
        data = json.loads(snapshot.decode("utf-8"))
        self._board = [int(v) for v in data["b"]]
        self._turn = int(data["t"])
        self._winner = None if data["w"] is None else int(data["w"])
        self._steps = int(data["s"])

    def close(self) -> None:
        return None


class ConnectFourEnv:
    """Exact 6x7 Connect Four implementing CereStrat §3 `Environment` with snapshot/restore."""

    env_id = "game.connect4.v1"
    agents = ("p0", "p1")
    ROWS = 6
    COLS = 7

    def __init__(self) -> None:
        # Row 0 is bottom, Row 5 is top.
        self._grid: list[list[int]] = [[0] * self.COLS for _ in range(self.ROWS)]
        self._heights: list[int] = [0] * self.COLS
        self._turn: int = 1
        self._winner: int | None = None
        self._steps: int = 0
        self._seed: int = 0

    def reset(self, seed: int = 0, scenario: dict[str, Any] | None = None) -> dict[str, Any]:
        self._seed = int(seed)
        self._grid = [[0] * self.COLS for _ in range(self.ROWS)]
        self._heights = [0] * self.COLS
        self._turn = 1
        self._winner = None
        self._steps = 0
        if scenario:
            moves = scenario.get("moves")
            if moves is not None:
                for col in moves:
                    if self.is_terminal():
                        raise ValueError("connect4 scenario contains moves after terminal state")
                    self.step({self.current_agent(): int(col)})
            elif "grid" in scenario:
                g = scenario["grid"]
                if len(g) != self.ROWS or any(len(r) != self.COLS for r in g):
                    raise ValueError("invalid connect4 grid dimensions")
                for c in range(self.COLS):
                    seen_zero = False
                    h = 0
                    for r in range(self.ROWS):
                        v = int(g[r][c])
                        if v not in (-1, 0, 1):
                            raise ValueError("invalid connect4 cell value")
                        if v == 0:
                            seen_zero = True
                        else:
                            if seen_zero:
                                raise ValueError("floating piece violates connect4 gravity")
                            h += 1
                        self._grid[r][c] = v
                    self._heights[c] = h
                n_p0 = sum(v == 1 for row in self._grid for v in row)
                n_p1 = sum(v == -1 for row in self._grid for v in row)
                self._turn = int(scenario.get("turn", 1 if n_p0 <= n_p1 else -1))
                self._steps = n_p0 + n_p1
                self._winner = self._detect_full_terminal()
        return self.observe(self.current_agent())

    def current_agent(self) -> str:
        return "p0" if self._turn == 1 else "p1"

    def is_terminal(self) -> bool:
        return self._winner is not None

    def _has_four(self, r0: int, c0: int, player: int) -> bool:
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cnt = 1
            for sgn in (1, -1):
                r, c = r0 + sgn * dr, c0 + sgn * dc
                while 0 <= r < self.ROWS and 0 <= c < self.COLS and self._grid[r][c] == player:
                    cnt += 1
                    r += sgn * dr
                    c += sgn * dc
            if cnt >= 4:
                return True
        return False

    def _detect_full_terminal(self) -> int | None:
        for r in range(self.ROWS):
            for c in range(self.COLS):
                p = self._grid[r][c]
                if p != 0 and self._has_four(r, c, p):
                    return p
        if all(h == self.ROWS for h in self._heights):
            return 0
        return None

    def observe(self, agent_id: str) -> dict[str, Any]:
        if agent_id not in self.agents:
            raise ValueError(f"unknown agent_id: {agent_id}")
        sign = 1 if agent_id == "p0" else -1
        return {
            "grid": [[v * sign for v in row] for row in self._grid],
            "heights": list(self._heights),
            "current_agent": self.current_agent(),
            "legal_actions": self.legal_actions(agent_id),
            "terminal": self.is_terminal(),
        }

    def legal_actions(self, agent_id: str) -> list[int]:
        if self.is_terminal() or agent_id != self.current_agent():
            return []
        return [c for c in range(self.COLS) if self._heights[c] < self.ROWS]

    def step(self, actions: dict[str, Any]) -> Step:
        if self.is_terminal():
            raise ValueError("cannot step terminal ConnectFourEnv")
        agent = self.current_agent()
        if agent not in actions:
            raise ValueError(f"missing action for active agent {agent}")
        col = int(actions[agent])
        if col < 0 or col >= self.COLS or self._heights[col] >= self.ROWS:
            raise ValueError(f"illegal ConnectFour column {col}")
        row = self._heights[col]
        self._grid[row][col] = self._turn
        self._heights[col] += 1
        self._steps += 1
        if self._has_four(row, col, self._turn):
            self._winner = self._turn
        elif all(h == self.ROWS for h in self._heights):
            self._winner = 0
        if self._winner is None:
            self._turn = -self._turn
            rewards = {"p0": 0.0, "p1": 0.0}
        elif self._winner == 1:
            rewards = {"p0": 1.0, "p1": -1.0}
        elif self._winner == -1:
            rewards = {"p0": -1.0, "p1": 1.0}
        else:
            rewards = {"p0": 0.0, "p1": 0.0}
        return Step(
            observation=self.observe(self.current_agent()),
            rewards=rewards,
            terminated=self.is_terminal(),
            truncated=False,
            info={"winner": self._winner, "steps": self._steps},
        )

    def snapshot(self) -> bytes:
        return json.dumps(
            {"g": self._grid, "h": self._heights, "t": self._turn, "w": self._winner, "s": self._steps},
            separators=(",", ":"),
        ).encode("utf-8")

    def restore(self, snapshot: bytes) -> None:
        data = json.loads(snapshot.decode("utf-8"))
        self._grid = [[int(v) for v in row] for row in data["g"]]
        self._heights = [int(v) for v in data["h"]]
        self._turn = int(data["t"])
        self._winner = None if data["w"] is None else int(data["w"])
        self._steps = int(data["s"])

    def close(self) -> None:
        return None
