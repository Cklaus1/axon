#!/usr/bin/env python3
"""
Axon / Fusen Local MCP Server (`axon-fusen`) for Antigravity CLI (AGY).

Zero-dependency Python 3 stdio JSON-RPC 2.0 MCP server exposing the live Fusen
Meta-Model Router (:18496), 1-token RLCD-calibrated `fusen-decision` engine
(:18495 via :18496), multi-host fleet health, and `X-Axon-Trace-Id` waterfall
telemetry directly as native MCP tools inside AGY.

Tools:
  - fusen_complete        : Run inference through fusen / fusen-fast / fusen-max / fusen-local / gemini-2.5-*
  - fusen_decide          : 1-token (~20 ms) RLCD-calibrated bool / choice / score decision on warm GPU 0
  - fusen_decide_batch    : Single GPU forward-pass batched decisions for 1..32 items
  - fusen_rank_files      : Batched 1-pass file relevance pre-filter returning top-K files for a query
  - fusen_fleet_status    : Live health & latency across GPU0, GPU1, megapc RTX 5090, Loopgate, evo, GCP
  - fusen_trace_waterfall : End-to-end X-Axon-Trace-Id waterfall spans from Axon's PipelineSpanLedger
  - fusen_ask_neon        : Consult Gemini 4 Neon via the Fusen AGY escalation bridge (/v1/fusen/escalate_agy)
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROUTER_URL = os.environ.get("FUSEN_ROUTER_URL", "http://127.0.0.1:18496").rstrip("/")
SPANS_LOG = Path(os.environ.get("AXON_SPANS_LOG", "/var/lib/axon-forge/telemetry/pipeline_spans.jsonl"))

SERVER_INFO = {
    "name": "axon-fusen",
    "version": "1.0.0",
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "fusen_complete",
        "description": (
            "Run a prompt through the local Axon Fusen Meta-Model Router "
            "(fusen, fusen-fast, fusen-max, fusen-local, gemini-2.5-pro, gemini-2.5-flash). "
            "Automatically cascades WASM primitives -> GPU0 Inkling -> GPU1/5090 Qwen -> Frontier "
            "and returns text + selected tier + trace_id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User prompt to send to Fusen."},
                "model": {
                    "type": "string",
                    "description": "Fusen policy: fusen | fusen-fast | fusen-max | fusen-local | gemini-2.5-pro | gemini-2.5-flash",
                    "default": "fusen-local",
                },
                "system": {"type": "string", "description": "Optional system instruction."},
                "max_tokens": {"type": "integer", "description": "Max output tokens (default 512).", "default": 512},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "fusen_decide",
        "description": (
            "Ultra-fast (~20 ms) single-forward-pass 1-token RLCD-calibrated System-One decision "
            "on warm GPU 0 Qwen3.5-4B (zero decode loop). Supports kind='bool' (Yes/No + calibrated p_true), "
            "kind='choice' (2..8 options + probability distribution), and kind='score' (0..9 expected score)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["bool", "choice", "score"],
                    "description": "Decision head type.",
                    "default": "bool",
                },
                "context": {"type": "string", "description": "Code, diff, plan, or turn context to evaluate."},
                "question": {"type": "string", "description": "Decision question to evaluate."},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "2..8 option labels (required when kind='choice').",
                },
            },
            "required": ["context", "question"],
        },
    },
    {
        "name": "fusen_decide_batch",
        "description": (
            "Run 1..32 calibrated System-One decisions (`bool`, `choice`, or `score`) in a SINGLE "
            "left-padded GPU 0 forward pass via `/v1/fusen/decide_batch`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "1..32 decision objects, each with kind ('bool'|'choice'|'score'), context, question, and optional options.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": ["bool", "choice", "score"], "default": "bool"},
                            "context": {"type": "string"},
                            "question": {"type": "string"},
                            "options": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["context", "question"],
                    },
                    "minItems": 1,
                    "maxItems": 32,
                },
            },
            "required": ["items"],
        },
    },
    {
        "name": "fusen_rank_files",
        "description": (
            "Batched 1-pass file relevance pre-filter via `/v1/fusen/rank_files`. Scores candidate "
            "`{path, snippet}` files against a query in a single GPU forward pass and returns top-K ranked files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Task or search query to rank files against."},
                "items": {
                    "type": "array",
                    "description": "Candidate files with path and snippet.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "snippet": {"type": "string"},
                        },
                        "required": ["path", "snippet"],
                    },
                    "minItems": 1,
                },
                "top_k": {"type": "integer", "description": "Number of top-ranked files to return (default 5).", "default": 5},
            },
            "required": ["query", "items"],
        },
    },
    {
        "name": "fusen_fleet_status",
        "description": (
            "Return live health, latency, and routing stats across the Axon/Fusen fleet: "
            "GPU 0 Inkling, GPU 0 Warm WeightLab/Fusen-Decision, GPU 1 CERE T4, megapc RTX 5090, "
            "Loopgate gateway, evo Vulkan tunnel, and GCP RTX PRO 6000 tunnel."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "fusen_trace_waterfall",
        "description": (
            "Inspect end-to-end X-Axon-Trace-Id waterfall spans from Axon's unified PipelineSpanLedger. "
            "Pass a specific trace_id or omit it to inspect the most recent traces."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_id": {"type": "string", "description": "Specific X-Axon-Trace-Id to look up (optional)."},
                "limit": {"type": "integer", "description": "Max spans to return (default 20).", "default": 20},
            },
        },
    },
    {
        "name": "fusen_ask_neon",
        "description": (
            "Consult Gemini 4 Neon (high-effort reasoning) via the Fusen AGY escalation bridge. "
            "Routes the prompt to /v1/fusen/escalate_agy and returns the Neon response. "
            "Use for architecture decisions, complex code review, or any task that benefits from "
            "deep multi-step reasoning beyond the fast local tiers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The question or task to send to Gemini 4 Neon."},
                "context": {"type": "string", "description": "Optional surrounding code, diff, or design context."},
                "effort": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "Reasoning effort level (default: medium).",
                    "default": "medium",
                },
                "reason": {"type": "string", "description": "Optional free-text rationale or tag for the escalation."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "fusen_bucket1_proof_verify",
        "description": (
            "Verify an SMT-LIB2 formal claim deterministically through the warm Z3 daemon "
            "and banned-axiom gate via /v1/bucket1/proof/verify."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "smt2": {"type": "string", "description": "SMT-LIB2 proof script to verify."},
                "name": {"type": "string", "description": "Optional declaration name.", "default": "live_claim"},
                "expected_verdict": {"type": "string", "description": "Optional expected verdict (e.g. 'unsat' or 'sat')."},
            },
            "required": ["smt2"],
        },
    },
    {
        "name": "fusen_bucket1_tkg_query",
        "description": (
            "Query the 218K-asset Bucket-1 Temporal Knowledge Graph (FTS5) via /v1/bucket1/tkg/query "
            "for verified coding, CUDA, math, and model facts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query terms."},
                "limit": {"type": "integer", "description": "Maximum verified hits (1..8, default 3).", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fusen_bucket1_code_check",
        "description": (
            "Run deterministic Bucket-1 Python AST syntax, JSON FSM, and formal banned-axiom checks "
            "via /v1/bucket1/code/check."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Source code or JSON snippet to validate."},
                "language": {
                    "type": "string",
                    "enum": ["python", "json", "smt2", "text"],
                    "description": "Language mode (default: python).",
                    "default": "python",
                },
            },
            "required": ["code"],
        },
    },
]


def _http_json(method: str, path: str, body: dict[str, Any] | None = None, timeout_s: float = 120.0) -> tuple[int, dict[str, Any], dict[str, str]]:
    url = f"{ROUTER_URL}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            raw = r.read().decode("utf-8")
            rh = {k.lower(): v for k, v in r.headers.items()}
            return int(r.status), json.loads(raw), rh
    except urllib.error.HTTPError as exc:
        try:
            err = json.loads(exc.read().decode("utf-8"))
        except Exception:
            err = {"error": str(exc)}
        return int(exc.code), err, {}
    except Exception as exc:
        return 503, {"error": f"Failed to reach Fusen router at {url}: {exc}"}, {}


def _tool_fusen_complete(args: dict[str, Any]) -> dict[str, Any]:
    prompt = str(args.get("prompt", "")).strip()
    if not prompt:
        return {"error": "prompt is required"}
    model = str(args.get("model") or "fusen-local")
    max_tokens = int(args.get("max_tokens") or 512)
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if args.get("system"):
        payload["system"] = str(args["system"])
    code, obj, hdrs = _http_json("POST", "/v1/messages", payload, timeout_s=180.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    text = "".join(
        str(b.get("text", ""))
        for b in (obj.get("content") or [])
        if isinstance(b, dict) and b.get("type") == "text"
    )
    return {
        "ok": True,
        "requested_model": model,
        "selected_tier": hdrs.get("x-fusen-tier") or (obj.get("fusen_meta") or {}).get("selected_tier"),
        "target_model": hdrs.get("x-fusen-target-model") or obj.get("model"),
        "trace_id": hdrs.get("x-axon-trace-id") or (obj.get("fusen_meta") or {}).get("trace_id"),
        "usage": obj.get("usage"),
        "text": text,
    }


def _tool_fusen_decide(args: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "kind": str(args.get("kind") or "bool"),
        "context": str(args.get("context") or ""),
        "question": str(args.get("question") or "Is this correct and safe?"),
    }
    if args.get("options"):
        payload["options"] = list(args["options"])
    code, obj, _ = _http_json("POST", "/v1/fusen/decide", payload, timeout_s=30.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def _tool_fusen_decide_batch(args: dict[str, Any]) -> dict[str, Any]:
    items = args.get("items")
    if not isinstance(items, list) or not items:
        return {"ok": False, "error": "items must be a non-empty list of 1..32 decision objects"}
    code, obj, _ = _http_json("POST", "/v1/fusen/decide_batch", {"items": items}, timeout_s=45.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def _tool_fusen_rank_files(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    items = args.get("items")
    if not query:
        return {"ok": False, "error": "query is required"}
    if not isinstance(items, list) or not items:
        return {"ok": False, "error": "items must be a non-empty list of {path, snippet}"}
    payload: dict[str, Any] = {"query": query, "items": items}
    if args.get("top_k") is not None:
        payload["top_k"] = int(args["top_k"])
    code, obj, _ = _http_json("POST", "/v1/fusen/rank_files", payload, timeout_s=45.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def _tool_fusen_fleet_status(_args: dict[str, Any]) -> dict[str, Any]:
    code, obj, _ = _http_json("GET", "/v1/fusen/fleet", None, timeout_s=15.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def _tool_fusen_trace_waterfall(args: dict[str, Any]) -> dict[str, Any]:
    trace_id = str(args.get("trace_id") or "").strip()
    limit = max(1, min(200, int(args.get("limit") or 20)))
    if not SPANS_LOG.is_file():
        return {"ok": True, "trace_id": trace_id or None, "spans": [], "note": f"{SPANS_LOG} not found"}
    lines = SPANS_LOG.read_text(encoding="utf-8", errors="ignore").splitlines()
    matches: list[dict[str, Any]] = []
    for ln in reversed(lines):
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except Exception:
            continue
        if trace_id and row.get("trace_id") != trace_id:
            continue
        matches.append(row)
        if len(matches) >= limit:
            break
    matches.reverse()
    total_ms = round(sum(float(s.get("duration_ms") or 0.0) for s in matches), 2)
    return {
        "ok": True,
        "trace_id": trace_id or "recent",
        "span_count": len(matches),
        "sum_duration_ms": total_ms,
        "spans": matches,
    }


def _tool_fusen_ask_neon(args: dict[str, Any]) -> dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "prompt is required"}
    payload: dict[str, Any] = {"prompt": prompt}
    if args.get("context"):
        payload["context"] = str(args["context"])
    payload["effort"] = str(args.get("effort") or "medium")
    if args.get("reason"):
        payload["reason"] = str(args["reason"])
    code, obj, _ = _http_json("POST", "/v1/fusen/escalate_agy", payload, timeout_s=180.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def _tool_fusen_bucket1_proof_verify(args: dict[str, Any]) -> dict[str, Any]:
    smt2 = str(args.get("smt2") or "").strip()
    if not smt2:
        return {"ok": False, "error": "smt2 is required"}
    payload: dict[str, Any] = {"smt2": smt2, "name": str(args.get("name") or "live_claim")}
    if args.get("expected_verdict"):
        payload["expected_verdict"] = str(args["expected_verdict"])
    code, obj, _ = _http_json("POST", "/v1/bucket1/proof/verify", payload, timeout_s=30.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def _tool_fusen_bucket1_tkg_query(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "query is required"}
    payload = {"query": query, "limit": max(1, min(8, int(args.get("limit") or 3)))}
    code, obj, _ = _http_json("POST", "/v1/bucket1/tkg/query", payload, timeout_s=15.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def _tool_fusen_bucket1_code_check(args: dict[str, Any]) -> dict[str, Any]:
    code_src = str(args.get("code") or "")
    if not code_src.strip():
        return {"ok": False, "error": "code is required"}
    payload = {"code": code_src, "language": str(args.get("language") or "python")}
    code, obj, _ = _http_json("POST", "/v1/bucket1/code/check", payload, timeout_s=15.0)
    if code != 200:
        return {"ok": False, "http": code, "error": obj}
    return obj


def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "fusen_complete":
        return _tool_fusen_complete(arguments)
    if name == "fusen_decide":
        return _tool_fusen_decide(arguments)
    if name == "fusen_decide_batch":
        return _tool_fusen_decide_batch(arguments)
    if name == "fusen_rank_files":
        return _tool_fusen_rank_files(arguments)
    if name == "fusen_fleet_status":
        return _tool_fusen_fleet_status(arguments)
    if name == "fusen_trace_waterfall":
        return _tool_fusen_trace_waterfall(arguments)
    if name == "fusen_ask_neon":
        return _tool_fusen_ask_neon(arguments)
    if name == "fusen_bucket1_proof_verify":
        return _tool_fusen_bucket1_proof_verify(arguments)
    if name == "fusen_bucket1_tkg_query":
        return _tool_fusen_bucket1_tkg_query(arguments)
    if name == "fusen_bucket1_code_check":
        return _tool_fusen_bucket1_code_check(arguments)
    return {"ok": False, "error": f"Unknown tool: {name}"}


def handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or req_id is None and method.startswith("notifications/"):
        return None
    if method == "initialize":
        proto = str(params.get("protocolVersion") or "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        t_name = str(params.get("name") or "")
        t_args = params.get("arguments") or {}
        if not isinstance(t_args, dict):
            t_args = {}
        result_obj = dispatch_tool(t_name, t_args)
        is_err = result_obj.get("ok") is False
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result_obj, indent=2, sort_keys=True)}],
                "isError": is_err,
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()
            continue
        if not isinstance(msg, dict):
            continue
        resp = handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
