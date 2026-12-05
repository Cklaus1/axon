#!/usr/bin/env python3
"""Library A Live MCP + OpenAI Tool-Calling Bridge for CERE Mathematical Intelligence.

Exposes CERE's verified mathematical solvers, checkpoint auditing, weight-mining
plans, and capability registry directly to Inkling, Qwen, and ``micode`` via:

1. Standard **JSON-RPC 2.0 MCP over stdio** (``initialize``, ``tools/list``,
   ``tools/call``, ``ping``, ``notifications/initialized``).
2. Exportable **OpenAI function-calling tool schemas** (``--export-openai-tools``).

Exposed tools:
  - ``cere_verify_smt2``       — live ``cere-math solver-check --lane z3|cvc5``
  - ``cere_verify_c_cbmc``     — live ``cere-math solver-check --lane cbmc``
  - ``cere_audit_checkpoint``  — live ``cere-math audit-checkpoint --json``
  - ``cere_mine_plan``         — live ``cere-math mine-plan --json``
  - ``cere_registry_search``   — query ``/mnt/nas/Models/hf-research/registry/``
    assets by library, query, domain, verification status, and target compatibility.

Security invariants:
  - Strict input validation on all arguments (types, bounds, allowed lanes,
    no null bytes, payload size limits).
  - Subprocesses NEVER invoke a shell (``shell=False``), enforce strict
    timeouts, and isolate temporary SMT2/C files inside restricted temp dirs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence, TextIO

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence import (
    DEFAULT_CERE_MATH_BIN,
    DEFAULT_REGISTRY_DIR,
    __version__,
    load_asset_file,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "cere-math-library-a"
MAX_CODE_BYTES = 256 * 1024  # 256 KiB
MAX_TIMEOUT_SEC = 120
DEFAULT_TIMEOUT_SEC = 30

ALLOWED_SMT_LANES = frozenset({"z3", "cvc5"})


# ---------------------------------------------------------------------------
# Tool Definitions (MCP inputSchema & OpenAI Function-Calling Export)
# ---------------------------------------------------------------------------


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "cere_verify_smt2",
        "description": (
            "Independently verify an SMT-LIB2 mathematical claim or invariant using "
            "CERE's OS-sandboxed Z3 or CVC5 solver (cere-math solver-check). "
            "Returns unsat-proved vs refuted/sat verdict with SHA-256 proof digest."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "smt2_code": {
                    "type": "string",
                    "description": "Complete SMT-LIB2 script (typically asserting negation of invariant + (check-sat)).",
                },
                "lane": {
                    "type": "string",
                    "enum": ["z3", "cvc5"],
                    "default": "z3",
                    "description": "SMT solver lane to execute.",
                },
                "timeout_sec": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 60,
                    "default": 30,
                    "description": "Maximum wall-clock solver timeout in seconds.",
                },
            },
            "required": ["smt2_code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cere_verify_c_cbmc",
        "description": (
            "Independently verify bounded memory, overflow, and assertion safety "
            "of a C program using CERE's sandboxed CBMC model checker."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "c_code": {
                    "type": "string",
                    "description": "Self-contained C source code with assertions to check via CBMC.",
                },
                "timeout_sec": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 60,
                    "default": 30,
                    "description": "Maximum wall-clock CBMC timeout in seconds.",
                },
            },
            "required": ["c_code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cere_audit_checkpoint",
        "description": (
            "Run cere-math audit-checkpoint --json on a SafeTensors checkpoint directory "
            "to inspect bound/unbound tensor coverage and architectural capability audit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "checkpoint_dir": {
                    "type": "string",
                    "description": "Absolute path to a local/NAS SafeTensors checkpoint directory.",
                },
                "timeout_sec": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 120,
                    "default": 60,
                    "description": "Maximum wall-clock timeout in seconds.",
                },
            },
            "required": ["checkpoint_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cere_mine_plan",
        "description": (
            "Compute a donor-to-target weight mining and SVD alignment plan via "
            "cere-math mine-plan --json from two model descriptor JSON files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "donor_descriptor": {
                    "type": "string",
                    "description": "Path to donor model descriptor JSON file.",
                },
                "target_descriptor": {
                    "type": "string",
                    "description": "Path to target model descriptor JSON file.",
                },
                "rank": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1024,
                    "default": 64,
                    "description": "Target SVD truncation rank.",
                },
                "timeout_sec": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 60,
                    "default": 30,
                    "description": "Maximum wall-clock timeout in seconds.",
                },
            },
            "required": ["donor_descriptor", "target_descriptor"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cere_registry_search",
        "description": (
            "Search the CERE capability asset registry (CERE-MATH-*, CERE-MECH-*, "
            "CERE-COG-*, CERE-KNOW-*) by library, query text, domain, verification "
            "status, and target model compatibility."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "default": "",
                    "description": "Case-insensitive substring search across asset_id, name, description, domain, and tags.",
                },
                "library": {
                    "type": "string",
                    "default": "",
                    "description": "Optional library filter (e.g., A_mathematical, C_cognitive, D_knowledge, CERE-MATH).",
                },
                "domain": {
                    "type": "string",
                    "default": "",
                    "description": "Optional domain substring filter.",
                },
                "target_model": {
                    "type": "string",
                    "default": "",
                    "description": "Optional target model compatibility filter (e.g., inkling-2-mini, qwen3.8-27b).",
                },
                "verification_status": {
                    "type": "string",
                    "default": "",
                    "description": "Optional verification status filter (e.g., z3_proved, cbmc_bounded_safe).",
                },
                "verified_only": {
                    "type": "boolean",
                    "default": True,
                    "description": "When true, exclude rejected_unverified assets.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 20,
                    "description": "Maximum number of matching assets to return.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
]


def export_openai_tools() -> list[dict[str, Any]]:
    """Export all 5 Library A tools in OpenAI function-calling schema format."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
            },
        }
        for tool in TOOL_DEFINITIONS
    ]


# ---------------------------------------------------------------------------
# Input Validation & Subprocess Helpers
# ---------------------------------------------------------------------------


class ToolValidationError(ValueError):
    """Raised when tool arguments violate schema or safety constraints."""


def _validate_clean_string(val: Any, field_name: str, *, allow_empty: bool = False, max_bytes: int = MAX_CODE_BYTES) -> str:
    if not isinstance(val, str):
        raise ToolValidationError(f"{field_name} must be a string")
    if "\x00" in val:
        raise ToolValidationError(f"{field_name} must not contain null bytes")
    if not allow_empty and not val.strip():
        raise ToolValidationError(f"{field_name} must be non-empty")
    if len(val.encode("utf-8")) > max_bytes:
        raise ToolValidationError(f"{field_name} exceeds maximum size of {max_bytes} bytes")
    return val


def _validate_int_range(val: Any, field_name: str, low: int, high: int, default: int) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ToolValidationError(f"{field_name} must be an integer")
    if val < low or val > high:
        raise ToolValidationError(f"{field_name} must be in [{low}, {high}]; got {val}")
    return val


def _validate_existing_path(raw: Any, field_name: str, *, expect_dir: bool) -> Path:
    text = _validate_clean_string(raw, field_name, allow_empty=False, max_bytes=4096)
    path = Path(text).expanduser().resolve()
    if expect_dir:
        if not path.is_dir():
            raise ToolValidationError(f"{field_name} does not point to an existing directory: {path}")
    else:
        if not path.is_file():
            raise ToolValidationError(f"{field_name} does not point to an existing file: {path}")
    return path


def _parse_json_output(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {"value": obj}
    except json.JSONDecodeError:
        brace = text.find("{")
        if brace >= 0:
            try:
                obj = json.loads(text[brace:])
                return obj if isinstance(obj, dict) else {"value": obj}
            except json.JSONDecodeError:
                return None
        return None


# ---------------------------------------------------------------------------
# MCP Server Core
# ---------------------------------------------------------------------------


class CereMathMCPServer:
    """Library A JSON-RPC 2.0 MCP Server & Tool Executor."""

    def __init__(
        self,
        *,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        registry_dir: Path = DEFAULT_REGISTRY_DIR,
    ) -> None:
        self.cere_math_bin = Path(cere_math_bin)
        self.registry_dir = Path(registry_dir)

    def _run_cere_math(self, args: list[str], timeout_sec: int) -> dict[str, Any]:
        if not self.cere_math_bin.is_file():
            raise RuntimeError(f"cere-math binary not found at {self.cere_math_bin}")
        cmd = [str(self.cere_math_bin), *args]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                shell=False,
                check=False,
            )
            wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "timed_out": True,
                "error": f"cere-math timed out after {timeout_sec}s",
                "returncode": -1,
            }

        parsed = _parse_json_output(proc.stdout)
        return {
            "ok": proc.returncode == 0,
            "timed_out": False,
            "returncode": proc.returncode,
            "wall_ms": wall_ms,
            "report": parsed,
            "stdout_excerpt": "" if parsed is not None else proc.stdout.strip()[:1000],
            "stderr_excerpt": proc.stderr.strip()[:1000],
        }

    # --- Tool Implementations ---

    def tool_cere_verify_smt2(self, arguments: dict[str, Any]) -> dict[str, Any]:
        smt2_code = _validate_clean_string(arguments.get("smt2_code"), "smt2_code")
        lane = str(arguments.get("lane", "z3")).strip().lower()
        if lane not in ALLOWED_SMT_LANES:
            raise ToolValidationError(f"lane must be one of {sorted(ALLOWED_SMT_LANES)}; got {lane!r}")
        timeout_sec = _validate_int_range(arguments.get("timeout_sec"), "timeout_sec", 1, 60, DEFAULT_TIMEOUT_SEC)

        with tempfile.TemporaryDirectory(prefix="cere_mcp_smt_") as tmp_dir:
            os.chmod(tmp_dir, 0o700)
            smt_path = Path(tmp_dir) / "query.smt2"
            smt_path.write_text(smt2_code, encoding="utf-8")
            run = self._run_cere_math(
                ["solver-check", "--lane", lane, "--smt-file", str(smt_path), "--json"],
                timeout_sec=timeout_sec,
            )

        rep = run.get("report") or {}
        raw_verdict = str(rep.get("raw_verdict", "")).strip()
        result_field = str(rep.get("result", "")).strip()
        verified = bool(
            run["returncode"] == 0
            and not run["timed_out"]
            and raw_verdict == "unsat"
            and result_field != "refuted"
        )
        return {
            "tool": "cere_verify_smt2",
            "lane": lane,
            "verified": verified,
            "verification_status": f"{lane}_proved" if verified else "rejected_unverified",
            "raw_verdict": raw_verdict or None,
            "result": result_field or None,
            "proof_artifact_digest": rep.get("proof_artifact_digest"),
            "checker_log_digest": rep.get("checker_log_digest"),
            "network_isolation": rep.get("network_isolation"),
            "wall_ms": rep.get("wall_ms", run.get("wall_ms")),
            "timed_out": run["timed_out"],
            "returncode": run["returncode"],
            "stderr_excerpt": run.get("stderr_excerpt", ""),
        }

    def tool_cere_verify_c_cbmc(self, arguments: dict[str, Any]) -> dict[str, Any]:
        c_code = _validate_clean_string(arguments.get("c_code"), "c_code")
        timeout_sec = _validate_int_range(arguments.get("timeout_sec"), "timeout_sec", 1, 60, DEFAULT_TIMEOUT_SEC)

        with tempfile.TemporaryDirectory(prefix="cere_mcp_cbmc_") as tmp_dir:
            os.chmod(tmp_dir, 0o700)
            c_path = Path(tmp_dir) / "harness.c"
            c_path.write_text(c_code, encoding="utf-8")
            run = self._run_cere_math(
                ["solver-check", "--lane", "cbmc", "--c-file", str(c_path), "--json"],
                timeout_sec=timeout_sec,
            )

        rep = run.get("report") or {}
        result_field = str(rep.get("result", "")).strip()
        verified = bool(
            run["returncode"] == 0
            and not run["timed_out"]
            and result_field == "bounded_safe"
        )
        return {
            "tool": "cere_verify_c_cbmc",
            "lane": "cbmc",
            "verified": verified,
            "verification_status": "cbmc_bounded_safe" if verified else "rejected_unverified",
            "raw_verdict": rep.get("raw_verdict"),
            "result": result_field or None,
            "proof_artifact_digest": rep.get("proof_artifact_digest"),
            "checker_log_digest": rep.get("checker_log_digest"),
            "network_isolation": rep.get("network_isolation"),
            "wall_ms": rep.get("wall_ms", run.get("wall_ms")),
            "timed_out": run["timed_out"],
            "returncode": run["returncode"],
            "stderr_excerpt": run.get("stderr_excerpt", ""),
        }

    def tool_cere_audit_checkpoint(self, arguments: dict[str, Any]) -> dict[str, Any]:
        ckpt_dir = _validate_existing_path(arguments.get("checkpoint_dir"), "checkpoint_dir", expect_dir=True)
        timeout_sec = _validate_int_range(arguments.get("timeout_sec"), "timeout_sec", 1, MAX_TIMEOUT_SEC, 60)
        run = self._run_cere_math(
            ["audit-checkpoint", "--checkpoint", str(ckpt_dir), "--json"],
            timeout_sec=timeout_sec,
        )
        return {
            "tool": "cere_audit_checkpoint",
            "checkpoint_dir": str(ckpt_dir),
            "gate_passed": run["returncode"] == 0 and not run["timed_out"],
            "returncode": run["returncode"],
            "wall_ms": run.get("wall_ms"),
            "audit": run.get("report"),
            "stderr_excerpt": run.get("stderr_excerpt", ""),
        }

    def tool_cere_mine_plan(self, arguments: dict[str, Any]) -> dict[str, Any]:
        donor = _validate_existing_path(arguments.get("donor_descriptor"), "donor_descriptor", expect_dir=False)
        target = _validate_existing_path(arguments.get("target_descriptor"), "target_descriptor", expect_dir=False)
        if donor.suffix.lower() != ".json" or target.suffix.lower() != ".json":
            raise ToolValidationError("donor_descriptor and target_descriptor must be .json files")
        rank = _validate_int_range(arguments.get("rank"), "rank", 1, 1024, 64)
        timeout_sec = _validate_int_range(arguments.get("timeout_sec"), "timeout_sec", 1, 60, DEFAULT_TIMEOUT_SEC)

        run = self._run_cere_math(
            [
                "mine-plan",
                "--donor",
                str(donor),
                "--target",
                str(target),
                "--rank",
                str(rank),
                "--json",
            ],
            timeout_sec=timeout_sec,
        )
        return {
            "tool": "cere_mine_plan",
            "donor_descriptor": str(donor),
            "target_descriptor": str(target),
            "rank": rank,
            "ok": run["returncode"] == 0 and not run["timed_out"],
            "returncode": run["returncode"],
            "wall_ms": run.get("wall_ms"),
            "plan": run.get("report"),
            "stderr_excerpt": run.get("stderr_excerpt", ""),
        }

    def tool_cere_registry_search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = _validate_clean_string(arguments.get("query", ""), "query", allow_empty=True, max_bytes=1024).strip().lower()
        library = _validate_clean_string(arguments.get("library", ""), "library", allow_empty=True, max_bytes=128).strip().lower()
        domain = _validate_clean_string(arguments.get("domain", ""), "domain", allow_empty=True, max_bytes=128).strip().lower()
        target_model = _validate_clean_string(arguments.get("target_model", ""), "target_model", allow_empty=True, max_bytes=128).strip().lower()
        ver_status = _validate_clean_string(arguments.get("verification_status", ""), "verification_status", allow_empty=True, max_bytes=128).strip().lower()
        verified_only = arguments.get("verified_only", True)
        if not isinstance(verified_only, bool):
            raise ToolValidationError("verified_only must be a boolean")
        limit = _validate_int_range(arguments.get("limit"), "limit", 1, 100, 20)

        matches: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        if self.registry_dir.is_dir():
            # Prefer .json files first, then .yaml/.yml fallback
            candidates = sorted(self.registry_dir.glob("*.json")) + sorted(
                self.registry_dir.glob("*.yaml")
            ) + sorted(self.registry_dir.glob("*.yml"))
            for path in candidates:
                try:
                    asset = load_asset_file(path)
                except Exception:
                    continue
                if asset.asset_id in seen_ids:
                    continue
                seen_ids.add(asset.asset_id)

                if verified_only and not asset.is_verified:
                    continue
                if library and library not in asset.library.lower() and library not in asset.asset_id.lower():
                    continue
                if domain and domain not in asset.domain.lower():
                    continue
                if ver_status and ver_status != asset.verification_status.lower():
                    continue
                if target_model:
                    compat_lower = [c.lower() for c in asset.target_compatibility]
                    if not any(target_model in c for c in compat_lower):
                        continue

                searchable = " ".join(
                    [
                        asset.asset_id,
                        asset.name,
                        asset.domain,
                        asset.description,
                        asset.donor_model,
                        " ".join(asset.tags),
                    ]
                ).lower()
                if query and query not in searchable:
                    continue

                score = 1.0
                if query:
                    if query in asset.asset_id.lower():
                        score += 3.0
                    if query in asset.name.lower():
                        score += 2.0
                    if any(query in t.lower() for t in asset.tags):
                        score += 1.0

                matches.append(
                    {
                        "score": score,
                        "asset_id": asset.asset_id,
                        "library": asset.library,
                        "name": asset.name,
                        "domain": asset.domain,
                        "description": asset.description,
                        "donor_model": asset.donor_model,
                        "target_compatibility": asset.target_compatibility,
                        "verification_status": asset.verification_status,
                        "tags": asset.tags,
                        "file": str(path),
                    }
                )

        matches.sort(key=lambda m: (-m["score"], m["asset_id"]))
        trimmed = matches[:limit]
        return {
            "tool": "cere_registry_search",
            "registry_dir": str(self.registry_dir),
            "total_matches": len(matches),
            "returned": len(trimmed),
            "assets": trimmed,
        }

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments if arguments is not None else {}
        if not isinstance(args, dict):
            raise ToolValidationError("Tool arguments must be a JSON object")

        dispatch = {
            "cere_verify_smt2": self.tool_cere_verify_smt2,
            "cere_verify_c_cbmc": self.tool_cere_verify_c_cbmc,
            "cere_audit_checkpoint": self.tool_cere_audit_checkpoint,
            "cere_mine_plan": self.tool_cere_mine_plan,
            "cere_registry_search": self.tool_cere_registry_search,
        }
        handler = dispatch.get(name)
        if handler is None:
            raise KeyError(f"Unknown tool: {name!r}")
        return handler(args)

    # --- JSON-RPC 2.0 MCP Protocol Handler ---

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": request.get("id") if isinstance(request, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON-RPC 2.0 object"},
            }

        method = request.get("method")
        req_id = request.get("id")
        is_notification = "id" not in request
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "ping":
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "initialize":
            result = {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": __version__,
                },
            }
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "tools/list":
            result = {"tools": TOOL_DEFINITIONS}
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "tools/call":
            if not isinstance(params, dict) or "name" not in params:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "tools/call requires params.name"},
                }
            tool_name = str(params["name"])
            tool_args = params.get("arguments", {})
            try:
                payload = self.call_tool(tool_name, tool_args)
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, indent=2, ensure_ascii=False),
                        }
                    ],
                    "structuredContent": payload,
                    "isError": False,
                }
                return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}
            except KeyError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": str(exc)},
                }
            except ToolValidationError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:
                err_payload = {"error": str(exc), "tool": tool_name}
                result = {
                    "content": [{"type": "text", "text": json.dumps(err_payload)}],
                    "isError": True,
                }
                return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        """Serve JSON-RPC 2.0 MCP messages over newline-delimited stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err) + "\n")
                out_stream.flush()
                continue

            resp = self.handle_request(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CERE Library A MCP Server & OpenAI Tool-Calling Bridge"
    )
    parser.add_argument(
        "--export-openai-tools",
        action="store_true",
        help="Print OpenAI function-calling tool schemas as JSON and exit",
    )
    parser.add_argument(
        "--cere-math-bin",
        type=Path,
        default=DEFAULT_CERE_MATH_BIN,
        help="Path to cere-math binary",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=DEFAULT_REGISTRY_DIR,
        help="Path to CERE capability asset registry directory",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.export_openai_tools:
        print(json.dumps(export_openai_tools(), indent=2, ensure_ascii=False))
        return 0

    server = CereMathMCPServer(
        cere_math_bin=args.cere_math_bin,
        registry_dir=args.registry_dir,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
