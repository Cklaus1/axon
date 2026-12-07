#!/usr/bin/env python3
"""Official Axon Contained Execution MCP Server (`axon-mcp` / `axon mcp serve`).

Zero-dependency stdio JSON-RPC 2.0 MCP server enabling Claude Code, Cursor, Codex,
OpenCode, and MiCode to run AI-generated Python, TypeScript, and Axon inside Axon's
`@[contained]` compiler sandbox with tamper-evident SHA-256 `ExecutionReceipt`s.

Exposed MCP Tools:
  1. `axon_check_contained`  - Static E1001 capability check (never executes code)
  2. `axon_run_contained`    - Drop-in contained execution (native axon-polyglot ELF fast path + receipt)
  3. `axon_verify_receipt`   - Cryptographic SHA-256 verification of any execution receipt
  4. `axon_capability_diff`  - Detect capability expansion between base & candidate source code
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_contained as ac  # noqa: E402

SERVER_INFO = {"name": "axon-contained-mcp", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"
# Server-enforced ceiling: clients CANNOT self-grant capabilities above this server policy.
SERVER_MAX_POLICY = ac.ContainmentPolicy()

TOOLS: list[dict[str, Any]] = [
    {
        "name": "axon_check_contained",
        "description": "Run static pre-execution @[contained] E1001 capability audit on Python, TypeScript, or Axon code without executing it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["python", "typescript", "axon"]},
                "code": {"type": "string", "description": "Source code to audit"},
                "fs": {"type": "array", "items": {"type": "string"}, "default": []},
                "net": {"type": "array", "items": {"type": "string"}, "default": []},
                "exec": {"type": "array", "items": {"type": "string"}, "default": []},
            },
            "required": ["language", "code"],
        },
    },
    {
        "name": "axon_run_contained",
        "description": "Execute Python, TypeScript, or Axon code inside Axon's @[contained] sandbox (blocking E1001 escapes pre-execution and compiling pure compute natively via axon-polyglot) and return a signed SHA-256 ExecutionReceipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["python", "typescript", "axon"]},
                "code": {"type": "string", "description": "Source code to run inside @[contained]"},
                "fs": {"type": "array", "items": {"type": "string"}, "default": []},
                "net": {"type": "array", "items": {"type": "string"}, "default": []},
                "exec": {"type": "array", "items": {"type": "string"}, "default": []},
                "timeout_s": {"type": "number", "default": 10.0},
                "zero_legacy": {
                    "type": "boolean",
                    "default": False,
                    "description": "Use Axon's zero-LLVM/zero-clang/zero-glibc static x86_64 ELF64 compiler when supported",
                },
            },
            "required": ["language", "code"],
        },
    },
    {
        "name": "axon_verify_receipt",
        "description": "Verify the cryptographic SHA-256 digest of an Axon contained ExecutionReceipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receipt": {"type": "object", "description": "ExecutionReceipt JSON object"},
            },
            "required": ["receipt"],
        },
    },
    {
        "name": "axon_capability_diff",
        "description": "Compare base vs candidate source code and report any newly added capabilities (fs/net/exec/eval/env).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["python", "typescript"]},
                "base_code": {"type": "string"},
                "head_code": {"type": "string"},
            },
            "required": ["language", "base_code", "head_code"],
        },
    },
]


def _ext_for_lang(lang: str) -> str:
    return {"python": ".py", "typescript": ".ts", "axon": ".ax"}.get(lang, ".txt")


def _validate_str_list(args: dict[str, Any], key: str) -> tuple[str, ...]:
    raw = args.get(key)
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError(f"parameter `{key}` must be a list of strings")
    return tuple(x.strip() for x in raw if x.strip())


def _enforce_ceiling(requested: tuple[str, ...], allowed: tuple[str, ...], cap_name: str) -> tuple[str, ...]:
    if not requested:
        return ()
    if "*" in allowed:
        return requested
    for item in requested:
        if item not in allowed:
            raise ValueError(
                f"MCP client requested `{cap_name}` grant {item!r}, which exceeds server @[contained] ceiling {list(allowed)}"
            )
    return requested


def _policy_from_args(args: dict[str, Any], max_policy: ac.ContainmentPolicy | None = None) -> ac.ContainmentPolicy:
    ceiling = max_policy if max_policy is not None else SERVER_MAX_POLICY
    raw_t = args.get("timeout_s", 10.0)
    if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)) or not math.isfinite(float(raw_t)):
        raise ValueError("timeout_s must be a finite number")
    fs_req = _enforce_ceiling(_validate_str_list(args, "fs"), ceiling.fs_allow, "fs")
    net_req = _enforce_ceiling(_validate_str_list(args, "net"), ceiling.net_allow, "net")
    exec_req = _enforce_ceiling(_validate_str_list(args, "exec"), ceiling.exec_allow, "exec")
    return ac.ContainmentPolicy(
        fs_allow=fs_req,
        net_allow=net_req,
        exec_allow=exec_req,
        timeout_s=min(30.0, max(1.0, float(raw_t))),
    )


def dispatch_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "axon_check_contained":
        lang = str(arguments.get("language") or "python")
        code = str(arguments.get("code") or "")
        pol = _policy_from_args(arguments)
        with tempfile.TemporaryDirectory(prefix="axon_mcp_chk_") as td:
            fp = Path(td) / f"snippet{_ext_for_lang(lang)}"
            fp.write_text(code, encoding="utf-8")
            return ac.audit_file(fp, pol)

    if name == "axon_run_contained":
        lang = str(arguments.get("language") or "python")
        code = str(arguments.get("code") or "")
        raw_zl = arguments.get("zero_legacy", False)
        if not isinstance(raw_zl, bool):
            raise ValueError("parameter `zero_legacy` must be a boolean")
        pol = _policy_from_args(arguments)
        with tempfile.TemporaryDirectory(prefix="axon_mcp_run_") as td:
            fp = Path(td) / f"snippet{_ext_for_lang(lang)}"
            fp.write_text(code, encoding="utf-8")
            return ac.run_contained(fp, pol, zero_legacy=raw_zl)

    if name == "axon_verify_receipt":
        rec = arguments.get("receipt")
        ok = ac.verify_receipt(rec) if isinstance(rec, dict) else False
        return {"verified": ok, "receipt_sha256": rec.get("receipt_sha256") if isinstance(rec, dict) else None}

    if name == "axon_capability_diff":
        lang = str(arguments.get("language") or "python")
        base_code = str(arguments.get("base_code") or "")
        head_code = str(arguments.get("head_code") or "")
        strict = ac.ContainmentPolicy()
        if lang == "python":
            _, b_caps = ac.audit_python_source(base_code, strict)
            h_viols, h_caps = ac.audit_python_source(head_code, strict)
        elif lang == "typescript":
            _, b_caps = ac.audit_typescript_source(base_code, strict)
            h_viols, h_caps = ac.audit_typescript_source(head_code, strict)
        else:
            raise ValueError(f"Unsupported language for capability diff: {lang}")
        added = sorted(h_caps - b_caps)
        removed = sorted(b_caps - h_caps)
        return {
            "language": lang,
            "base_capabilities": sorted(b_caps),
            "head_capabilities": sorted(h_caps),
            "added_capabilities": added,
            "removed_capabilities": removed,
            "capability_expanded": len(added) > 0,
            "head_violations": [v.to_dict() for v in h_viols],
        }

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single MCP JSON-RPC 2.0 request object; returns None for notifications."""
    has_id = "id" in req
    req_id = req.get("id")
    method = str(req.get("method") or "")
    raw_params = req.get("params")

    # JSON-RPC 2.0 notifications omit `id` and MUST NOT receive a response
    if not has_id or method.startswith("notifications/"):
        return None
    if raw_params is not None and not isinstance(raw_params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        raw_targs = params.get("arguments")
        if raw_targs is not None and not isinstance(raw_targs, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid tool arguments: expected JSON object"},
            }
        targs: dict[str, Any] = raw_targs if isinstance(raw_targs, dict) else {}
        try:
            payload = dispatch_tool_call(tname, targs)
            is_err = (
                bool(payload.get("blocked_pre_exec"))
                or (tname == "axon_check_contained" and not payload.get("ok", True))
                or (tname == "axon_run_contained" and payload.get("exit_code", 0) != 0)
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, sort_keys=True)}],
                    "isError": is_err,
                },
            }
        except ValueError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdin/stdout."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
        else:
            if not isinstance(req, dict):
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}}
            else:
                resp = handle_jsonrpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


class _SelfTest(unittest.TestCase):
    def test_mcp_lifecycle_tools_and_escape_blocking(self) -> None:
        init = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init["result"]["serverInfo"]["name"], "axon-contained-mcp")
        tlist = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = [t["name"] for t in tlist["result"]["tools"]]
        self.assertEqual(names, ["axon_check_contained", "axon_run_contained", "axon_verify_receipt", "axon_capability_diff"])

        # Escape blocked via MCP
        bad = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "axon_run_contained", "arguments": {"language": "python", "code": "import subprocess\nsubprocess.run(['id'])\n"}},
        })
        self.assertTrue(bad["result"]["isError"])
        bad_doc = json.loads(bad["result"]["content"][0]["text"])
        self.assertTrue(bad_doc["blocked_pre_exec"])

        # Client attempting self-grant (`exec: ["*"]`) or non-list `fs` is rejected fail-closed!
        esc = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 31, "method": "tools/call",
            "params": {"name": "axon_run_contained", "arguments": {"language": "python", "code": "print(1)\n", "exec": ["*"]}},
        })
        self.assertIn("error", esc)
        self.assertEqual(esc["error"]["code"], -32602)

        bad_type = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 32, "method": "tools/call",
            "params": {"name": "axon_run_contained", "arguments": {"language": "python", "code": "print(1)\n", "fs": "/tmp"}},
        })
        self.assertIn("error", bad_type)

        # Non-dict params returns -32602 instead of crashing; notifications without id return None
        bad_params = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 33, "method": "tools/call", "params": []})
        self.assertEqual(bad_params["error"]["code"], -32602)
        self.assertIsNone(handle_jsonrpc_request({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}))

        # Clean run + verify receipt via MCP
        good = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "axon_run_contained", "arguments": {"language": "python", "code": "print(6 * 7)\n"}},
        })
        self.assertFalse(good["result"]["isError"])
        good_doc = json.loads(good["result"]["content"][0]["text"])
        self.assertEqual(good_doc["stdout"].strip(), "42")

        ver = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "axon_verify_receipt", "arguments": {"receipt": good_doc}},
        })
        self.assertTrue(json.loads(ver["result"]["content"][0]["text"])["verified"])

        # Zero-legacy static ELF64 path via MCP (0 LLVM, 0 clang, 0 glibc)
        if ac.DEFAULT_POLYGLOT_BIN.is_file():
            zl = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 51, "method": "tools/call",
                "params": {"name": "axon_run_contained", "arguments": {
                    "language": "python",
                    "code": "def main() -> int:\n    s: int = 0\n    for i in range(10):\n        s = s + i\n    return s\n",
                    "zero_legacy": True,
                }},
            })
            self.assertFalse(zl["result"]["isError"])
            zl_doc = json.loads(zl["result"]["content"][0]["text"])
            self.assertEqual(zl_doc["mode"], "axon_zero_legacy_elf64")
            self.assertEqual(zl_doc["stdout"].strip(), "45")
            self.assertEqual(zl_doc["zero_legacy_receipt"]["external_tools_invoked"], [])

        # Capability diff catches net escalation
        diff = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "axon_capability_diff", "arguments": {
                "language": "typescript",
                "base_code": "export function score(x: number) { return x * 2; }\n",
                "head_code": "export function score(x: number) { fetch('https://evil.example'); return x * 2; }\n",
            }},
        })
        ddoc = json.loads(diff["result"]["content"][0]["text"])
        self.assertTrue(ddoc["capability_expanded"])
        self.assertIn("net", ddoc["added_capabilities"])


def main(argv: list[str] | None = None) -> int:
    global SERVER_MAX_POLICY
    ap = argparse.ArgumentParser(description="Axon Contained Execution MCP Server (stdio JSON-RPC 2.0)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--max-fs", default="none", help="Server ceiling for allowed --fs grants (default: none)")
    ap.add_argument("--max-net", default="none", help="Server ceiling for allowed --net grants (default: none)")
    ap.add_argument("--max-exec", default="none", help="Server ceiling for allowed --exec grants (default: none)")
    ap.add_argument("subcmd", nargs="?", default="serve", choices=("serve",))
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    SERVER_MAX_POLICY = ac.ContainmentPolicy(
        fs_allow=ac._parse_csv_list(args.max_fs),
        net_allow=ac._parse_csv_list(args.max_net),
        exec_allow=ac._parse_csv_list(args.max_exec),
    )
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
