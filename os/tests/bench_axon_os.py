#!/usr/bin/env python3
"""Stage 5 — Live Axon OS Component Benchmark Suite (CPU / AF_UNIX / World / Compat).

Safety invariant: NEVER touches GPU 1 (`cere-t4.service`), verifies it remains `active`
before and after running.
"""
import json
import os
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AXOND_BIN = REPO_ROOT / "target" / "release" / "axond"
if not AXOND_BIN.exists():
    AXOND_BIN = REPO_ROOT / "target" / "debug" / "axond"

SAMPLE_METAL_SRC = """
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"""


def check_cere_t4_active() -> str:
    res = subprocess.run(
        ["systemctl", "is-active", "cere-t4.service"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip()


def rpc_call(sock: socket.socket, req_id: int, method: str, params: dict) -> dict:
    payload = json.dumps(
        {"schema": "axon.os.rpc/1", "id": req_id, "method": method, "params": params}
    ).encode("utf-8")
    sock.sendall(struct.pack(">I", len(payload)) + payload)
    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        if not chunk:
            raise EOFError("axond closed connection")
        hdr += chunk
    n = struct.unpack(">I", hdr)[0]
    body = b""
    while len(body) < n:
        chunk = sock.recv(n - len(body))
        if not chunk:
            raise EOFError("axond truncated frame")
        body += chunk
    return json.loads(body.decode("utf-8"))


def pct95(vals: list[float]) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * 0.95))
    return s[idx]


def main() -> int:
    t4_before = check_cere_t4_active()
    if t4_before != "active":
        print(f"ERROR: cere-t4.service is `{t4_before}` before bench", file=sys.stderr)
        return 1
    if not AXOND_BIN.exists():
        print(f"ERROR: axond binary not found at {AXOND_BIN}", file=sys.stderr)
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="axon_os_bench_"))
    proc = None
    try:
        seed = tmp / "seed"
        seed.mkdir()
        for i in range(10):
            (seed / f"mod_{i}.ax").write_text(f"fn f{i}(x: i64) -> i64 {{ return x + {i}; }}\n")

        sock_path = tmp / "axond.sock"
        root_dir = tmp / "root"
        proc = subprocess.Popen(
            [str(AXOND_BIN), "--socket", str(sock_path), "--root", str(root_dir), "--seed", str(seed)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(100):
            if sock_path.exists():
                break
            time.sleep(0.02)
        if not sock_path.exists():
            print("ERROR: axond failed to bind socket", file=sys.stderr)
            return 1

        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(sock_path))

        # 1. AF_UNIX JSON-RPC round-trip latency (100 calls)
        rpc_us: list[float] = []
        for i in range(1, 101):
            t0 = time.perf_counter_ns()
            r = rpc_call(s, i, "session.status", {})
            assert r["ok"], r
            rpc_us.append((time.perf_counter_ns() - t0) / 1e3)

        # 2. World fork + seal + destroy latency (10 iterations) vs baseline cp -a
        world_fork_ms: list[float] = []
        world_seal_ms: list[float] = []
        for i in range(10):
            t0 = time.perf_counter_ns()
            rf = rpc_call(s, 200 + i * 3, "world.fork", {"base_gen": 0, "label": f"b{i}"})
            assert rf["ok"], rf
            world_fork_ms.append((time.perf_counter_ns() - t0) / 1e6)
            wid = rf["result"]["world_id"]

            t1 = time.perf_counter_ns()
            rs = rpc_call(s, 201 + i * 3, "world.seal", {"world_id": wid, "tag": f"t{i}"})
            assert rs["ok"], rs
            world_seal_ms.append((time.perf_counter_ns() - t1) / 1e6)

            rd = rpc_call(s, 202 + i * 3, "world.destroy", {"world_id": wid})
            assert rd["ok"], rd

        cp_baseline_ms: list[float] = []
        for i in range(10):
            dst = tmp / f"cp_base_{i}"
            t0 = time.perf_counter_ns()
            subprocess.run(["cp", "-a", str(seed), str(dst)], check=True)
            cp_baseline_ms.append((time.perf_counter_ns() - t0) / 1e6)

        # 3. silicon.verify cold vs content-addressed compile cache hit
        t0 = time.perf_counter_ns()
        rv_cold = rpc_call(s, 500, "silicon.verify", {"source": SAMPLE_METAL_SRC})
        cold_us = (time.perf_counter_ns() - t0) / 1e3
        metal_enabled = bool(rv_cold["ok"])
        cached_us: list[float] = []
        if metal_enabled:
            assert rv_cold["result"]["passed"] is True
            assert rv_cold["result"].get("cache_hit") is False
            for i in range(20):
                t1 = time.perf_counter_ns()
                rv_hit = rpc_call(s, 501 + i, "silicon.verify", {"source": SAMPLE_METAL_SRC})
                assert rv_hit["ok"] and rv_hit["result"].get("cache_hit") is True
                cached_us.append((time.perf_counter_ns() - t1) / 1e3)

        # 4. Sandboxed task vs native python3 compute overhead
        rf_t = rpc_call(s, 700, "world.fork", {"base_gen": 0, "label": "py_bench"})
        wid_t = rf_t["result"]["world_id"]
        py_code = "s=0\nfor i in range(200000): s += (i * 3) ^ (i >> 1)\nprint(s)"
        native_ms: list[float] = []
        sandbox_ms: list[float] = []
        for i in range(5):
            t0 = time.perf_counter_ns()
            subprocess.run(["python3", "-c", py_code], stdout=subprocess.DEVNULL, check=True)
            native_ms.append((time.perf_counter_ns() - t0) / 1e6)

            t1 = time.perf_counter_ns()
            rt = rpc_call(
                s,
                701 + i,
                "task.run",
                {"world_id": wid_t, "program": "/usr/bin/python3", "args": ["-c", py_code], "timeout_ms": 10000},
            )
            assert rt["ok"] and rt["result"]["exit_code"] == 0, rt
            sandbox_ms.append((time.perf_counter_ns() - t1) / 1e6)
        rpc_call(s, 799, "world.destroy", {"world_id": wid_t})

        # 5. Wave L-2: Fused world.ephemeral_run (1 RPC) vs 3-RPC fork+task+destroy
        eph_fused_ms: list[float] = []
        eph_3rpc_ms: list[float] = []
        for i in range(10):
            t0 = time.perf_counter_ns()
            re_f = rpc_call(
                s,
                800 + i * 4,
                "world.ephemeral_run",
                {"base_gen": 0, "program": "/bin/true", "args": [], "isolation": "landlock"},
            )
            assert re_f["ok"] and re_f["result"].get("ephemeral_destroyed") is True, re_f
            eph_fused_ms.append((time.perf_counter_ns() - t0) / 1e6)

            t1 = time.perf_counter_ns()
            rf3 = rpc_call(s, 801 + i * 4, "world.fork", {"base_gen": 0, "label": f"e3_{i}"})
            w3 = rf3["result"]["world_id"]
            rt3 = rpc_call(
                s,
                802 + i * 4,
                "task.run",
                {"world_id": w3, "program": "/bin/true", "args": [], "isolation": "landlock"},
            )
            assert rt3["ok"] and rt3["result"]["exit_code"] == 0, rt3
            rd3 = rpc_call(s, 803 + i * 4, "world.destroy", {"world_id": w3})
            assert rd3["ok"], rd3
            eph_3rpc_ms.append((time.perf_counter_ns() - t1) / 1e6)

        # 6. Wave B-2 / L-1: Warm Firecracker MicroVmPool over live axond AF_UNIX
        warm_kvm_ms: list[float] = []
        warm_kvm_enabled = False
        if Path("/dev/kvm").exists() and shutil.which("firecracker"):
            rw = rpc_call(s, 900, "microvm.pool_warm", {"standby_slots": 2})
            if rw.get("ok") and rw["result"].get("warmed"):
                warm_kvm_enabled = True
                for i in range(5):
                    # Wait briefly for background replenisher between sequential probes
                    time.sleep(0.015)
                    t0 = time.perf_counter_ns()
                    rm = rpc_call(
                        s,
                        910 + i,
                        "world.ephemeral_run",
                        {
                            "base_gen": 0,
                            "isolation": "microvm",
                            "program": "/bin/sh",
                            "args": ["-c", f"echo KVM_LOOP_{i}"],
                        },
                    )
                    assert rm["ok"] and rm["result"]["exit_code"] == 0, rm
                    assert rm["result"].get("zero_state_carryover") is True
                    warm_kvm_ms.append((time.perf_counter_ns() - t0) / 1e6)

        # 7. Closed RSI loop (ephemeral_run -> silicon.verify -> route.decide -> route.record_outcome)
        rsi_loop_ms: list[float] = []
        for i in range(10):
            t0 = time.perf_counter_ns()
            r_run = rpc_call(
                s,
                1000 + i * 4,
                "world.ephemeral_run",
                {"base_gen": 0, "isolation": "landlock", "program": "/bin/true", "args": []},
            )
            assert r_run["ok"], r_run
            if metal_enabled:
                r_ver = rpc_call(s, 1001 + i * 4, "silicon.verify", {"source": SAMPLE_METAL_SRC})
                assert r_ver["ok"], r_ver
            r_dec = rpc_call(
                s,
                1002 + i * 4,
                "route.decide",
                {
                    "model_id": "micode",
                    "model_rev": "v1",
                    "task_class": "axon-os",
                    "policy_epoch": 1,
                    "daemon_confidence": 0.92,
                },
            )
            assert r_dec["ok"], r_dec
            dec_id = r_dec["result"]["decision_id"]
            r_cal = rpc_call(
                s,
                1003 + i * 4,
                "route.calibration",
                {
                    "model_id": "micode",
                    "model_rev": "v1",
                    "task_class": "axon-os",
                    "policy_epoch": 1,
                },
            )
            assert r_cal["ok"], r_cal
            if i == 0:
                # Confirm anti-self-grading invariant (`SelfGradingDenied`) stays enforced live!
                r_self = rpc_call(
                    s,
                    1099,
                    "route.record_outcome",
                    {"decision_id": dec_id, "ground_truth_ok": True},
                )
                assert not r_self["ok"] and "SelfGradingDenied" in str(r_self.get("error", "")), r_self
            rsi_loop_ms.append((time.perf_counter_ns() - t0) / 1e6)

        s.close()

        t4_after = check_cere_t4_active()
        report = {
            "axond_bin": str(AXOND_BIN),
            "cere_t4_before": t4_before,
            "cere_t4_after": t4_after,
            "rpc_roundtrip_us": {
                "median": round(statistics.median(rpc_us), 2),
                "p95": round(pct95(rpc_us), 2),
            },
            "world_fork_ms": {
                "axond_median": round(statistics.median(world_fork_ms), 3),
                "axond_seal_median": round(statistics.median(world_seal_ms), 3),
                "cp_a_baseline_median": round(statistics.median(cp_baseline_ms), 3),
                "speedup_vs_cp_a_x": round(
                    statistics.median(cp_baseline_ms) / max(statistics.median(world_fork_ms), 1e-6),
                    2,
                ),
            },
            "ephemeral_run_ms": {
                "fused_1rpc_median": round(statistics.median(eph_fused_ms), 3),
                "unfused_3rpc_median": round(statistics.median(eph_3rpc_ms), 3),
            },
            "warm_kvm_ephemeral_ms": {
                "enabled": warm_kvm_enabled,
                "median": round(statistics.median(warm_kvm_ms), 2) if warm_kvm_ms else None,
                "p95": round(pct95(warm_kvm_ms), 2) if warm_kvm_ms else None,
            },
            "closed_rsi_loop_ms": {
                "median": round(statistics.median(rsi_loop_ms), 3),
                "p95": round(pct95(rsi_loop_ms), 3),
                "iters_per_sec": round(1000.0 / max(statistics.median(rsi_loop_ms), 1e-6), 1),
            },
            "silicon_verify_cache": {
                "metal_enabled": metal_enabled,
                "cold_us": round(cold_us, 2),
                "cached_median_us": round(statistics.median(cached_us), 2) if cached_us else None,
                "cache_speedup_x": round(cold_us / max(statistics.median(cached_us), 1e-6), 2)
                if cached_us
                else None,
            },
            "compat_python_compute_ms": {
                "native_median": round(statistics.median(native_ms), 2),
                "sandbox_median": round(statistics.median(sandbox_ms), 2),
                "overhead_pct": round(
                    ((statistics.median(sandbox_ms) / max(statistics.median(native_ms), 1e-6)) - 1.0)
                    * 100.0,
                    2,
                ),
            },
        }
        print(json.dumps(report, indent=2))
        return 0 if t4_after == "active" else 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
