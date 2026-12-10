#!/usr/bin/env python3
"""axon-cereworld MCP Server — JSON-RPC 2.0 stdio bridge for AGY.

Exposes CereWorld + LoopGate directly to AGY as low-latency native MCP tools
(strictly pinned to CPU / cuda:0 — NEVER touches GPU 1 cere-t4.service,
Blind Holdout-B, or frozen baselines):
  1. ``cereworld_rollout``         — closed-loop multi-step lookahead rollout
  2. ``cereworld_hyperlora_adapt`` — < 1 ms closed-form OOD regime shift adaptation
  3. ``cereworld_funfactor_score`` — Loop #20 6-signal + 3-regime world scoring
  4. ``loopgate_verify``           — exact Bucket-1 AST / Z3 SMT2 / [M,L,T,I,K] verifier

Usage:
  axon_cereworld_mcp.py --self-test --json
  axon_cereworld_mcp.py --serve --device cpu
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

from cereworld_playable_proto_rsi import _regime_params, init_player_state, world_step  # noqa: E402
from math_formal_rsi import verify_smt2_unsat  # noqa: E402
from science_symbolic_discovery_rsi import check_dimensional_consistency  # noqa: E402
from taste_aesthetics_rsi import score_experience  # noqa: E402

SCHEMA = "axon.omniworld.cereworld_mcp/1"
SERVER_NAME = "axon-cereworld"
SERVER_VERSION = "1.0.0"

FORBIDDEN_DEVICE_TOKENS = (
    "cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7",
    "cuda1", "gpu1", "gpu-1", "gpu_1", "cere-t4", ":18307", ":18308",
)
FORBIDDEN_HOLDOUT_TOKENS = ("holdout_b", "holdout-b", "holdout b")
FORBIDDEN_BASELINE_NAMES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})


class SafetyError(RuntimeError):
    """Raised on GPU-1 isolation, Holdout-B, or frozen-baseline violations."""


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d in ("cuda", "cuda:0"):
        return "cuda:0"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS) or d.startswith("cuda"):
        raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu or cuda:0 allowed")


def _assert_safe_payload(payload: Any) -> None:
    text = json.dumps(payload, default=str).lower()
    for tok in FORBIDDEN_HOLDOUT_TOKENS:
        if tok in text:
            raise SafetyError(f"Holdout-B sealing violation: {tok!r}")
    for bn in FORBIDDEN_BASELINE_NAMES:
        if bn in text:
            raise SafetyError(f"Frozen baseline reference refused: {bn!r}")


# ---------------------------------------------------------------------------
# 1. Four Native CereWorld + LoopGate Tool Implementations
# ---------------------------------------------------------------------------
def tool_cereworld_rollout(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    world = str(args.get("world", "ai_creature_world"))
    regime = str(args.get("regime", "cere_masterpiece_director"))
    horizon = max(1, min(64, int(args.get("horizon", 16))))
    seed = int(args.get("seed", 42))

    params = _regime_params(
        world if world in ("ai_creature_world", "social_empire_tycoon") else "ai_creature_world",
        regime if regime in ("flat_100pct_win", "monopoly_habit_slot_paywall", "cere_masterpiece_director")
        else "cere_masterpiece_director",
    )
    rng = random.Random(seed)
    st = init_player_state(world, 0)
    tensions: list[float] = []
    for _ in range(horizon):
        st = world_step(st, params, rng)
        tensions.append(round(float(st["tension"]), 4))
    return {
        "world": world,
        "regime": regime,
        "horizon": horizon,
        "final_engagement": round(float(st["engagement"]), 4),
        "final_boredom": round(float(st["boredom"]), 4),
        "final_frustration": round(float(st["frustration"]), 4),
        "album_items": int(st["album_items"]),
        "tension_tail": tensions[-8:],
        "rollout_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "wrong_acc": 0,
    }


def tool_cereworld_hyperlora_adapt(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = args.get("context_qp") or []
    dt = float(args.get("dt", 0.1))
    k_base = float(args.get("k_base", 1.0))
    alpha = float(args.get("alpha", 0.1))
    if not isinstance(ctx, list) or len(ctx) < 2:
        raise ValueError("context_qp must contain at least 2 [q, p] pairs")
    num = 0.0
    den = 0.0
    for (q0, p0), (q1, p1) in zip(ctx[:-1], ctx[1:]):
        q_mid = 0.5 * (float(q0) + float(q1))
        dp_dt = (float(p1) - float(p0)) / dt
        f_base = -k_base * q_mid - alpha * (q_mid ** 3)
        resid = dp_dt - f_base
        num += -(resid * q_mid)
        den += q_mid * q_mid
    dk_est = num / max(den, 1e-9)
    return {
        "k_base": k_base,
        "dk_est": round(dk_est, 5),
        "adapted_k": round(k_base + dk_est, 5),
        "n_frames": len(ctx),
        "adapt_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "wrong_acc": 0,
    }


def tool_cereworld_funfactor_score(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    profile = args.get("profile")
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict")
    scored = score_experience(profile)
    scored["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
    scored["wrong_acc"] = 0
    return scored


def tool_loopgate_verify(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode = str(args.get("mode", "python_ast")).strip().lower()
    if mode == "python_ast":
        src = str(args.get("source", ""))
        try:
            tree = ast.parse(src)
            fns = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            require_main = bool(args.get("require_main", False))
            ok = (not require_main) or ("main" in fns)
            detail = "ast_ok" if ok else "missing_main"
        except SyntaxError as exc:
            ok = False
            detail = f"syntax_error:{exc.msg}"
        return {"passed": ok, "verifier": "python_ast", "detail": detail,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4), "wrong_acc": 0}
    if mode == "smt2_unsat":
        script = str(args.get("smt2_script", ""))
        ok, detail = verify_smt2_unsat(script)
        return {"passed": bool(ok), "verifier": "smt2_unsat", "detail": detail,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4), "wrong_acc": 0}
    if mode == "dimensional_unit":
        vu = {k: tuple(float(x) for x in v) for k, v in (args.get("var_units") or {}).items()}
        exps = {k: float(v) for k, v in (args.get("exponents") or {}).items()}
        tu = tuple(float(x) for x in (args.get("target_unit") or (0, 0, 0, 0, 0)))
        ok = check_dimensional_consistency(vu, exps, tu)  # type: ignore[arg-type]
        return {"passed": bool(ok), "verifier": "dimensional_unit",
                "detail": "unit_consistent" if ok else "unit_mismatch",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4), "wrong_acc": 0}
    raise ValueError(f"Unknown loopgate_verify mode: {mode!r}")


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "cereworld_rollout",
        "description": "Run closed-loop multi-step CereWorld lookahead rollout (horizon 1..64).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "world": {"type": "string"},
                "regime": {"type": "string"},
                "horizon": {"type": "integer"},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": "cereworld_hyperlora_adapt",
        "description": "Fast < 1 ms OOD regime shift adaptation from context [q, p] frames.",
        "inputSchema": {
            "type": "object",
            "required": ["context_qp"],
            "properties": {
                "context_qp": {"type": "array"},
                "dt": {"type": "number"},
                "k_base": {"type": "number"},
            },
        },
    },
    {
        "name": "cereworld_funfactor_score",
        "description": "Score a game/world/UX experience through Loop #20 6-signal + 3-regime engine.",
        "inputSchema": {
            "type": "object",
            "required": ["profile"],
            "properties": {"profile": {"type": "object"}},
        },
    },
    {
        "name": "loopgate_verify",
        "description": "Exact Bucket-1 verifier (python_ast | smt2_unsat | dimensional_unit, WrongAcc==0).",
        "inputSchema": {
            "type": "object",
            "required": ["mode"],
            "properties": {"mode": {"type": "string"}},
        },
    },
]

_TOOL_DISPATCH = {
    "cereworld_rollout": tool_cereworld_rollout,
    "cereworld_hyperlora_adapt": tool_cereworld_hyperlora_adapt,
    "cereworld_funfactor_score": tool_cereworld_funfactor_score,
    "loopgate_verify": tool_loopgate_verify,
}


# ---------------------------------------------------------------------------
# 2. JSON-RPC 2.0 MCP Protocol Handler & Stdio Loop
# ---------------------------------------------------------------------------
def handle_jsonrpc(req: dict[str, Any]) -> dict[str, Any] | None:
    method = str(req.get("method", ""))
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}
    if method == "tools/call":
        name = str(params.get("name", ""))
        arguments = params.get("arguments") or {}
        fn = _TOOL_DISPATCH.get(name)
        if fn is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps({"error": f"unknown tool {name!r}"})}], "isError": True},
            }
        try:
            _assert_safe_payload(arguments)
            if "device" in arguments:
                validate_device(arguments["device"])
            payload = fn(arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True},
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# 3. Hermetic Self-Test (JSON-RPC round-trip over all 4 tools + safety gates)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Safety: GPU-1 refused
    bad_ref = True
    for bad in ("cuda:1", "cuda:2", "gpu1", "cere-t4", "mps"):
        try:
            validate_device(bad)
            bad_ref = False
        except SafetyError:
            pass
    checks["cuda1_refused"] = bad_ref

    # JSON-RPC initialize + tools/list
    init_r = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    list_r = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    checks["mcp_initialize_and_list"] = (
        init_r is not None and init_r["result"]["serverInfo"]["name"] == SERVER_NAME
        and list_r is not None and len(list_r["result"]["tools"]) == 4
    )

    def _call(tool: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        r = handle_jsonrpc({"jsonrpc": "2.0", "id": 10, "method": "tools/call",
                            "params": {"name": tool, "arguments": args}})
        assert r is not None
        res = r["result"]
        return (not res["isError"]), json.loads(res["content"][0]["text"])

    # Tool 1: cereworld_rollout
    ok1, d1 = _call("cereworld_rollout", {"world": "ai_creature_world", "horizon": 16, "seed": 42})
    checks["tool_cereworld_rollout"] = ok1 and d1["horizon"] == 16 and d1["wrong_acc"] == 0

    # Tool 2: cereworld_hyperlora_adapt (exact k=2.25 shift from k_base=1.0 -> dk ~ +1.25!)
    # Generate 8 synthetic Verlet pairs at k=2.25
    q, p, k_true, alpha, dt = 1.0, 0.2, 2.25, 0.1, 0.1
    ctx = [[q, p]]
    for _ in range(8):
        for _ in range(20):
            h = dt / 20.0
            p_h = p + 0.5 * h * (-k_true * q - alpha * q * q * q)
            q = q + h * p_h
            p = p_h + 0.5 * h * (-k_true * q - alpha * q * q * q)
        ctx.append([q, p])
    ok2, d2 = _call("cereworld_hyperlora_adapt", {"context_qp": ctx, "dt": dt, "k_base": 1.0})
    checks["tool_hyperlora_adapt_accurate"] = ok2 and abs(d2["adapted_k"] - 2.25) < 0.05 and d2["adapt_ms"] < 5.0

    # Tool 3: cereworld_funfactor_score
    ok3, d3 = _call("cereworld_funfactor_score", {"profile": {
        "p_low_tension": 0.60, "p_good_hit": 0.35, "p_jackpot_peak": 0.05,
        "pacing_oscillation_std": 0.22, "steps_to_taste_converge": 12,
        "exploration_rate": 0.14, "agency": 0.85, "retention_d30": 0.30,
    }})
    checks["tool_funfactor_score"] = ok3 and d3["fun_factor_score"] > 50.0 and d3["wrong_acc"] == 0

    # Tool 4: loopgate_verify (golden PASS AND broken FAIL across all 3 modes!)
    ok4a, d4a = _call("loopgate_verify", {"mode": "python_ast", "source": "def main(): return 0\n", "require_main": True})
    ok4b, d4b = _call("loopgate_verify", {"mode": "python_ast", "source": "def broken(:\n", "require_main": True})
    ok4c, d4c = _call("loopgate_verify", {"mode": "smt2_unsat", "smt2_script": "(declare-const x Int)\n(assert (>= x 5))\n(assert (<= x 2))\n(check-sat)\n"})
    ok4d, d4d = _call("loopgate_verify", {"mode": "smt2_unsat", "smt2_script": "(declare-const x Int)\n(assert (>= x 5))\n(check-sat)\n"})
    ok4e, d4e = _call("loopgate_verify", {"mode": "dimensional_unit", "var_units": {"m": [1,0,0,0,0], "v": [0,1,-1,0,0]}, "exponents": {"m": 1, "v": 2}, "target_unit": [1,2,-2,0,0]})
    ok4f, d4f = _call("loopgate_verify", {"mode": "dimensional_unit", "var_units": {"m": [1,0,0,0,0], "v": [0,1,-1,0,0]}, "exponents": {"m": 1, "v": 1}, "target_unit": [1,1,-2,0,0]})
    checks["tool_loopgate_verify_golden_and_broken"] = (
        ok4a and d4a["passed"] and ok4b and (not d4b["passed"])
        and ok4c and d4c["passed"] and ok4d and (not d4d["passed"])
        and ok4e and d4e["passed"] and ok4f and (not d4f["passed"])
    )

    # Safety: Holdout-B & cuda:1 blocked through MCP tools/call
    ok_hb, _ = _call("loopgate_verify", {"mode": "python_ast", "source": "holdout_b"})
    ok_g1, _ = _call("cereworld_rollout", {"device": "cuda:1"})
    checks["mcp_blocks_holdout_and_cuda1"] = (not ok_hb) and (not ok_g1)

    # Unknown method returns -32601
    unk = handle_jsonrpc({"jsonrpc": "2.0", "id": 99, "method": "no_such_method", "params": {}})
    checks["unknown_method_32601"] = unk is not None and unk["error"]["code"] == -32601

    wrong_acc = 0 if all(checks.values()) else 1
    return {
        "schema": SCHEMA,
        "server": SERVER_NAME,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "checks": checks,
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="axon-cereworld MCP Server (JSON-RPC 2.0 stdio)")
    ap.add_argument("--serve", action="store_true", help="Run stdio JSON-RPC MCP server")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic MCP round-trip self-test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        validate_device(args.device)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    if args.self_test:
        st = run_self_test()
        print(json.dumps(st, indent=2))
        return 0 if st["wrong_acc"] == 0 else 1
    if args.serve:
        return serve_stdio()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
