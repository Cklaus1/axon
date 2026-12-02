#!/usr/bin/env python3
"""Persistent UNIX-socket client for `forge-intel serve` with CLI subprocess fallback.

Talks newline-delimited JSON to `forge-intel serve --socket <path>` (default:
`/tmp/axon-forge-intel.sock`) for sub-millisecond in-process RPC dispatch.
If the UNIX socket is absent or unreachable, transparently falls back to
invoking the `forge-intel` CLI binary as a subprocess.

Run `--benchmark` to compare 20 calls over UNIX socket vs. 20 subprocess calls.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_SOCKET_PATH = "/tmp/axon-forge-intel.sock"


def _default_forge_intel_bin() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (
        repo_root / "target" / "debug" / "forge-intel",
        repo_root / "target" / "release" / "forge-intel",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return Path("forge-intel")


class ForgeIntelClient:
    """UNIX-socket RPC client for `forge-intel serve` with subprocess fallback."""

    def __init__(
        self,
        socket_path: str = DEFAULT_SOCKET_PATH,
        binary_path: Optional[str | Path] = None,
        timeout_s: float = 10.0,
        allow_fallback: bool = True,
    ) -> None:
        self.socket_path = str(socket_path)
        self.binary_path = Path(binary_path) if binary_path is not None else _default_forge_intel_bin()
        self.timeout_s = float(timeout_s)
        self.allow_fallback = bool(allow_fallback)
        self._sock: Optional[socket.socket] = None
        self._rfile: Any = None
        self.last_transport: str = "none"

    def close(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except OSError:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> "ForgeIntelClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _ensure_socket(self) -> None:
        if self._sock is not None:
            return
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout_s)
        s.connect(self.socket_path)
        self._sock = s
        self._rfile = s.makefile("r", encoding="utf-8", newline="\n")

    def _call_socket(self, op: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = {"op": op, "payload": payload if payload is not None else {}}
        wire = (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8")

        for attempt in range(2):
            try:
                self._ensure_socket()
                assert self._sock is not None and self._rfile is not None
                self._sock.sendall(wire)
                line = self._rfile.readline()
                if not line:
                    raise ConnectionError("EOF from forge-intel serve")
                resp = json.loads(line)
                self.last_transport = "unix_socket"
                if not resp.get("ok"):
                    raise RuntimeError(f"forge-intel serve error ({op}): {resp.get('error')}")
                return resp["result"]
            except (OSError, ConnectionError):
                self.close()
                if attempt == 0:
                    continue
                raise
        raise ConnectionError(f"failed to reach {self.socket_path}")

    def _call_subprocess(self, op: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = payload if payload is not None else {}
        if op == "healthz":
            self.last_transport = "subprocess_fallback"
            return {
                "status": "ok",
                "service": "axon-forge-intel",
                "is_admission": False,
                "mode": "cli_fallback",
            }

        with tempfile.TemporaryDirectory(prefix="forge-intel-cli-") as td:
            in_path = Path(td) / "input.json"
            in_path.write_text(json.dumps(data), encoding="utf-8")
            if op == "primitive_intercept":
                cmd = [str(self.binary_path), "primitive", "intercept", str(in_path)]
            elif op == "guard_check":
                cmd = [str(self.binary_path), "guard", "check", str(in_path)]
            elif op == "loop_check_spec":
                cmd = [str(self.binary_path), "loop", "check-spec", str(in_path)]
            elif op == "primitive_superopt":
                out_dir = Path(data.get("out_dir") or (Path(td) / "out"))
                cmd = [str(self.binary_path), "primitive", "superopt", str(in_path), str(out_dir)]
            else:
                raise ValueError(f"unsupported fallback op: {op}")

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"forge-intel CLI failed ({op}, rc={proc.returncode}): {proc.stderr.strip()}"
                )
            self.last_transport = "subprocess"
            return json.loads(proc.stdout)

    def call(self, op: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            return self._call_socket(op, payload)
        except (OSError, ConnectionError):
            if not self.allow_fallback:
                raise
            return self._call_subprocess(op, payload)

    def healthz(self) -> Dict[str, Any]:
        return self.call("healthz", {})

    def primitive_intercept(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("primitive_intercept", payload)

    def guard_check(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("guard_check", payload)

    def primitive_superopt(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("primitive_superopt", payload)

    def loop_check_spec(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("loop_check_spec", payload)


def run_benchmark(binary_path: Path, n_calls: int = 20) -> Dict[str, Any]:
    """Benchmark `n_calls` over persistent UNIX socket vs. `n_calls` CLI subprocesses."""
    payloads = [
        (
            "primitive_intercept",
            {
                "prompt": "Decide satisfiability of `(x1 | x2) & (~x1 | x3) & (~x2 | ~x3) & (x1)`."
            },
        ),
        (
            "loop_check_spec",
            {
                "spec_id": "spec:bench",
                "constraints": {"mode": "sat", "num_vars": 2, "clauses": [[1, 2], [-1, 2]]},
            },
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="forge-intel-bench-") as td:
        sock_path = Path(td) / "bench.sock"
        daemon = subprocess.Popen(
            [str(binary_path), "serve", "--socket", str(sock_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if sock_path.exists():
                    try:
                        with ForgeIntelClient(socket_path=str(sock_path), allow_fallback=False) as probe:
                            probe.healthz()
                        break
                    except OSError:
                        pass
                time.sleep(0.01)
            else:
                err = daemon.stderr.read().decode("utf-8", errors="replace") if daemon.stderr else ""
                raise RuntimeError(f"daemon failed to bind {sock_path}: {err}")

            uds_times_ms = []
            uds_results = []
            with ForgeIntelClient(
                socket_path=str(sock_path),
                binary_path=binary_path,
                allow_fallback=False,
            ) as client:
                # Warm connection once
                client.healthz()
                for i in range(n_calls):
                    op, payload = payloads[i % len(payloads)]
                    t0 = time.perf_counter()
                    res = client.call(op, payload)
                    uds_times_ms.append((time.perf_counter() - t0) * 1000.0)
                    uds_results.append(res)

            # Verify automatic CLI fallback when socket is absent
            missing_sock = Path(td) / "absent.sock"
            cli_times_ms = []
            cli_results = []
            with ForgeIntelClient(
                socket_path=str(missing_sock),
                binary_path=binary_path,
                allow_fallback=True,
            ) as cli_client:
                for i in range(n_calls):
                    op, payload = payloads[i % len(payloads)]
                    t0 = time.perf_counter()
                    res = cli_client.call(op, payload)
                    assert cli_client.last_transport == "subprocess"
                    cli_times_ms.append((time.perf_counter() - t0) * 1000.0)
                    cli_results.append(res)

            # Verify identical outputs across both transports
            assert len(uds_results) == len(cli_results) == n_calls
            for idx, (u, c) in enumerate(zip(uds_results, cli_results)):
                assert u == c, f"mismatch on call {idx}: uds={u} vs cli={c}"

            uds_total = sum(uds_times_ms)
            cli_total = sum(cli_times_ms)
            return {
                "calls": n_calls,
                "unix_socket": {
                    "total_ms": round(uds_total, 4),
                    "avg_ms": round(statistics.mean(uds_times_ms), 4),
                    "p50_ms": round(statistics.median(uds_times_ms), 4),
                    "min_ms": round(min(uds_times_ms), 4),
                    "max_ms": round(max(uds_times_ms), 4),
                },
                "subprocess": {
                    "total_ms": round(cli_total, 4),
                    "avg_ms": round(statistics.mean(cli_times_ms), 4),
                    "p50_ms": round(statistics.median(cli_times_ms), 4),
                    "min_ms": round(min(cli_times_ms), 4),
                    "max_ms": round(max(cli_times_ms), 4),
                },
                "speedup_x": round(cli_total / max(uds_total, 1e-6), 2),
                "outputs_identical": True,
            }
        finally:
            daemon.terminate()
            try:
                daemon.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description="Client & benchmark for `forge-intel serve`")
    ap.add_argument("--socket", default=DEFAULT_SOCKET_PATH)
    ap.add_argument("--bin", dest="binary", default=str(_default_forge_intel_bin()))
    ap.add_argument("--benchmark", action="store_true", help="Benchmark UDS daemon vs CLI subprocess")
    ap.add_argument("--calls", type=int, default=20, help="Number of calls per transport")
    args = ap.parse_args()

    if args.benchmark:
        report = run_benchmark(Path(args.binary), n_calls=args.calls)
        print(json.dumps(report, indent=2))
        return 0

    with ForgeIntelClient(socket_path=args.socket, binary_path=args.binary) as client:
        print(json.dumps(client.healthz(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
