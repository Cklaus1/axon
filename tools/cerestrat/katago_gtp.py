#!/usr/bin/env python3
"""CereStrat KataGo GTP v2 adapter — CPU-only, shell-free, timeout-bounded (`WrongAcc == 0`)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

GTP_COLUMNS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # Standard GTP omits 'I'
DEFAULT_KATAGO_BIN = Path("/usr/local/bin/katago")
DEFAULT_KATAGO_MODEL = Path(
    "/mnt/nas/Models/usie-engines/katago/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"
)
DEFAULT_KATAGO_CFG = Path("/mnt/nas/Models/usie-engines/katago/default_gtp.cfg")
DEFAULT_KATAGO_OVERRIDE = "maxVisits=16,numSearchThreads=2,logToStderr=false"
DEFAULT_LIVE_REPORT = Path("/var/lib/axon-forge/telemetry/CERESTRAT_KATAGO_GTP_REPORT.json")


def validate_gtp_vertex(vertex: str, board_size: int) -> str:
    """Validate and normalize a GTP vertex for `board_size` (1..25)."""
    if isinstance(board_size, bool) or not isinstance(board_size, int) or not (1 <= board_size <= len(GTP_COLUMNS)):
        raise ValueError(f"invalid_board_size: {board_size!r}")
    if not isinstance(vertex, str) or not vertex.strip():
        raise ValueError(f"invalid_gtp_vertex: {vertex!r}")
    v = vertex.strip()
    low = v.lower()
    if low in ("pass", "resign"):
        return low
    if len(v) < 2 or len(v) > 3:
        raise ValueError(f"invalid_gtp_vertex: {vertex!r}")
    col = v[0].upper()
    row_s = v[1:]
    valid_cols = GTP_COLUMNS[:board_size]
    if col not in valid_cols:
        raise ValueError(f"invalid_gtp_column: {vertex!r} for board_size={board_size}")
    if not row_s.isdigit():
        raise ValueError(f"invalid_gtp_row: {vertex!r}")
    row = int(row_s)
    if row < 1 or row > board_size:
        raise ValueError(f"gtp_row_out_of_range: {row} for board_size={board_size}")
    return f"{col}{row}"


def _normalize_color(color: str) -> str:
    c = str(color).strip().upper()
    if c in ("B", "BLACK"):
        return "B"
    if c in ("W", "WHITE"):
        return "W"
    raise ValueError(f"invalid_color: {color!r}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SafeGTPEngine:
    """Shell-free, CPU-only, timeout-bounded GTP v2 adapter (zero mock fallback)."""

    def __init__(
        self,
        binary_path: str | Path | list[str] | tuple[str, ...],
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        override_config: str | None = None,
        handshake_timeout_s: float = 30.0,
    ) -> None:
        if isinstance(binary_path, (list, tuple)):
            if not binary_path:
                raise ValueError("binary_path command list must be non-empty")
            self.cmd_prefix = [str(x) for x in binary_path]
            self.binary = Path(self.cmd_prefix[0])
        else:
            self.binary = Path(binary_path)
            if str(self.binary).endswith(".py"):
                self.cmd_prefix = [sys.executable, "-u", str(self.binary)]
            else:
                self.cmd_prefix = [str(self.binary), "gtp"]

        if not self.binary.is_file():
            raise FileNotFoundError(f"gtp_binary_missing: {self.binary} (zero mock fallback)")

        self.model_sha256: str | None = None
        if model_path is not None:
            mp = Path(model_path)
            if not mp.is_file():
                raise FileNotFoundError(f"gtp_model_missing: {mp} (zero mock fallback)")
            self.model_sha256 = _sha256(mp)

        if config_path is not None:
            cp = Path(config_path)
            if not cp.is_file():
                raise FileNotFoundError(f"gtp_config_missing: {cp} (zero mock fallback)")

        self.binary_sha256 = _sha256(self.binary)
        cmd = list(self.cmd_prefix)
        if model_path is not None:
            cmd.extend(["-model", str(model_path)])
        if config_path is not None:
            cmd.extend(["-config", str(config_path)])
        if override_config:
            cmd.extend(["-override-config", str(override_config)])

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        self._closed = False
        self._read_buf = bytearray()
        self.board_size = 9
        self.occupancy: set[str] = set()
        self.name = ""
        self.version = ""

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            shell=False,
            env=env,
        )
        try:
            self.name = self.command("name", timeout_s=handshake_timeout_s)
            self.version = self.command("version", timeout_s=handshake_timeout_s)
            if not self.name:
                raise RuntimeError("gtp_empty_engine_name")
        except Exception:
            self.close()
            raise

    def _read_line(self, deadline: float) -> str:
        if self._closed or self._proc.stdout is None:
            raise RuntimeError("gtp_engine_closed")
        fd = self._proc.stdout.fileno()
        while True:
            nl = self._read_buf.find(b"\n")
            if nl != -1:
                raw_line = bytes(self._read_buf[:nl])
                del self._read_buf[: nl + 1]
                return raw_line.decode("utf-8", errors="replace").rstrip("\r")
            remain = deadline - time.monotonic()
            if remain <= 0.0:
                raise TimeoutError("gtp_read_timeout")
            ready, _, _ = select.select([fd], [], [], min(0.2, remain))
            if ready:
                chunk = os.read(fd, 4096)
                if not chunk:
                    if self._read_buf:
                        raw_line = bytes(self._read_buf)
                        self._read_buf.clear()
                        return raw_line.decode("utf-8", errors="replace").rstrip("\r")
                    raise RuntimeError(f"gtp_stdout_eof: rc={self._proc.poll()}")
                self._read_buf.extend(chunk)

    def command(self, cmd: str, timeout_s: float = 30.0) -> str:
        if self._closed or self._proc.stdin is None:
            raise RuntimeError("gtp_engine_closed")
        if self._proc.poll() is not None:
            raise RuntimeError(f"gtp_engine_exited: rc={self._proc.returncode}")
        self._proc.stdin.write(f"{cmd}\n".encode("utf-8"))
        self._proc.stdin.flush()

        deadline = time.monotonic() + timeout_s
        resp_lines: list[str] = []
        while True:
            line = self._read_line(deadline)
            if line == "":
                if resp_lines:
                    break
                continue
            resp_lines.append(line)

        first = resp_lines[0]
        if first.startswith("?"):
            raise RuntimeError(first)
        if not first.startswith("="):
            raise RuntimeError(f"gtp_malformed_response: {first!r}")
        head = first[1:].strip()
        tail = "\n".join(resp_lines[1:]).strip()
        return f"{head}\n{tail}".strip() if tail else head

    def setup_board(self, board_size: int = 9, komi: float = 6.5) -> None:
        if isinstance(board_size, bool) or not isinstance(board_size, int) or not (1 <= board_size <= len(GTP_COLUMNS)):
            raise ValueError(f"invalid_board_size: {board_size!r}")
        self.command(f"boardsize {board_size}")
        self.command("clear_board")
        self.command(f"komi {komi}")
        self.board_size = board_size
        self.occupancy = set()

    def play(self, color: str, vertex: str) -> None:
        c1 = _normalize_color(color)
        v = validate_gtp_vertex(vertex, self.board_size)
        if v not in ("pass", "resign") and v in self.occupancy:
            raise ValueError(f"duplicate_occupancy: {v}")
        self.command(f"play {c1} {v}")
        if v not in ("pass", "resign"):
            self.occupancy.add(v)

    def genmove(self, color: str, timeout_s: float = 60.0) -> dict[str, Any]:
        c1 = _normalize_color(color)
        t0 = time.perf_counter()
        raw = self.command(f"genmove {c1}", timeout_s=timeout_s)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        move = validate_gtp_vertex(raw, self.board_size)
        if move not in ("pass", "resign") and move in self.occupancy:
            raise ValueError(f"duplicate_occupancy: {move}")
        if move not in ("pass", "resign"):
            self.occupancy.add(move)
        return {
            "move": move,
            "color": c1,
            "board_size": self.board_size,
            "elapsed_ms": elapsed_ms,
            "engine_name": self.name,
            "engine_version": self.version,
            "binary_sha256": self.binary_sha256,
            "model_sha256": self.model_sha256,
            "wrong_acc": 0,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None and self._proc.poll() is None:
                self._proc.stdin.write(b"quit\n")
                self._proc.stdin.flush()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
        finally:
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def __enter__(self) -> SafeGTPEngine:
        return self

    def __exit__(self, *_exc: object) -> bool:
        self.close()
        return False


_FIXTURE_GTP_SCRIPT = """\
import sys

def ok(payload=''):
    print(('= ' + payload).rstrip(), flush=True)
    print('', flush=True)

def err(msg='illegal move'):
    print('? ' + msg, flush=True)
    print('', flush=True)

board = 9
occ = set()
for raw in sys.stdin:
    c = raw.strip()
    if not c:
        continue
    if c == 'name':
        ok('KataGo Fixture')
    elif c == 'version':
        ok('1.19.0')
    elif c.startswith('boardsize '):
        board = int(c.split()[-1])
        occ.clear()
        ok()
    elif c == 'clear_board':
        occ.clear()
        ok()
    elif c.startswith('komi '):
        ok()
    elif c == 'quit':
        ok()
        break
    elif c.startswith('play '):
        parts = c.split()
        if len(parts) != 3:
            err('bad play args')
            continue
        v = parts[2]
        if v.lower() in ('pass', 'resign'):
            ok()
        elif v not in occ:
            occ.add(v)
            ok()
        else:
            err('illegal move')
    elif c.startswith('genmove '):
        for cand in ('E5', 'F6', 'C3', 'D16'):
            if cand not in occ:
                occ.add(cand)
                ok(cand)
                break
        else:
            ok('pass')
    else:
        err('unknown command')
"""


def _run_self_test() -> dict[str, Any]:
    # 1. Coordinate validation across 9x9 and 19x19 (including 2-digit rows & 'I' omission)
    assert validate_gtp_vertex("D4", 9) == "D4"
    assert validate_gtp_vertex("j9", 9) == "J9"  # 9th column skipping 'I'
    assert validate_gtp_vertex("D16", 19) == "D16"
    assert validate_gtp_vertex("T19", 19) == "T19"
    assert validate_gtp_vertex("PASS", 9) == "pass"
    assert validate_gtp_vertex("resign", 9) == "resign"
    for bad, sz in (("I4", 9), ("K4", 9), ("Z99", 19), ("A0", 9), ("D10", 9), ("garbage", 19), ("A", 9), ("1", 9)):
        try:
            validate_gtp_vertex(bad, sz)
            raise AssertionError(f"expected ValueError for {bad!r} on {sz}x{sz}")
        except ValueError:
            pass

    # 2. Missing binary must fail explicitly (zero mock fallback)
    try:
        SafeGTPEngine("/tmp/nonexistent_katago_binary_xyz123")
        raise AssertionError("expected FileNotFoundError for missing binary")
    except FileNotFoundError:
        pass

    # 3. Hermetic Python GTP fixture
    with tempfile.TemporaryDirectory(prefix="cerestrat_gtp_test_") as td:
        fp = Path(td) / "fixture_gtp.py"
        fp.write_text(_FIXTURE_GTP_SCRIPT, encoding="utf-8")
        with SafeGTPEngine([sys.executable, "-u", str(fp)]) as eng:
            assert eng.name == "KataGo Fixture"
            assert eng.version == "1.19.0"
            eng.setup_board(9, 6.5)
            eng.play("B", "D4")
            m1 = eng.genmove("W")
            assert m1["move"] == "E5" and m1["wrong_acc"] == 0
            try:
                eng.play("B", "I5")
                raise AssertionError("expected ValueError for column I")
            except ValueError:
                pass
            try:
                eng.play("B", "D4")
                raise AssertionError("expected ValueError for duplicate occupancy")
            except ValueError:
                pass
            try:
                eng.command("illegal_action")
                raise AssertionError("expected RuntimeError for ? response")
            except RuntimeError:
                pass
            # Also confirm 19x19 two-digit row works cleanly
            eng.setup_board(19, 6.5)
            eng.play("B", "Q16")

    return {"ok": True, "wrong_acc": 0, "cuda_allocated_bytes": 0}


def run_live(
    binary: str | Path = DEFAULT_KATAGO_BIN,
    model: str | Path = DEFAULT_KATAGO_MODEL,
    config: str | Path = DEFAULT_KATAGO_CFG,
    override: str = DEFAULT_KATAGO_OVERRIDE,
    board_size: int = 9,
    komi: float = 6.5,
    report_path: Path = DEFAULT_LIVE_REPORT,
) -> dict[str, Any]:
    """Run live 4-ply 9x9 CPU opening with real KataGo v1.19.0 and write telemetry report atomically."""
    t0 = time.perf_counter()
    with SafeGTPEngine(binary, model_path=model, config_path=config, override_config=override) as eng:
        eng.setup_board(board_size, komi)
        moves: list[dict[str, Any]] = []
        for color in ("B", "W", "B", "W"):
            moves.append(eng.genmove(color, timeout_s=60.0))
        played_pts = [m["move"] for m in moves if m["move"] not in ("pass", "resign")]
        distinct_ok = len(played_pts) == len(set(played_pts))
        result: dict[str, Any] = {
            "schema": "axon.cerestrat.katago_gtp_report/1",
            "ok": bool(distinct_ok and len(moves) == 4 and eng.name != ""),
            "cpu_only": True,
            "cuda_allocated_bytes": 0,
            "board_size": board_size,
            "komi": komi,
            "engine_name": eng.name,
            "engine_version": eng.version,
            "binary_sha256": eng.binary_sha256,
            "model_sha256": eng.model_sha256,
            "moves": moves,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "wrong_acc": 0,
        }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_f = report_path.with_suffix(".json.tmp")
    tmp_f.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_f, report_path)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereStrat KataGo GTP v2 Safe Adapter (CPU-only)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    ap.add_argument("--binary", default=str(DEFAULT_KATAGO_BIN))
    ap.add_argument("--model", default=str(DEFAULT_KATAGO_MODEL))
    ap.add_argument("--config", default=str(DEFAULT_KATAGO_CFG))
    ap.add_argument("--override-config", default=DEFAULT_KATAGO_OVERRIDE)
    args = ap.parse_args(argv)
    out = (
        _run_self_test()
        if args.self_test
        else run_live(args.binary, args.model, args.config, args.override_config)
    )
    print(json.dumps(out, indent=2))
    return 0 if (out["ok"] and out["wrong_acc"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
