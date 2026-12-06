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
import hashlib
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
MAX_SYNTH_ARGS_BYTES = 128 * 1024  # 128 KiB
MAX_TIMEOUT_SEC = 120
DEFAULT_TIMEOUT_SEC = 30
SYNTHESIZED_TOOL_MAX_TIMEOUT_SEC = 4.9  # Strict < 5s timeout matching Keystone #1 sandbox
SYNTHESIZED_TOOL_DEFAULT_TIMEOUT_SEC = 4.5
SYNTHESIZED_TOOL_RLIMIT_AS_BYTES = 256 * 1024 * 1024  # 256 MB virtual address space cap (#1119)
SYNTHESIZED_TOOL_MIN_RLIMIT_AS_BYTES = 32 * 1024 * 1024
SYNTHESIZED_TOOL_RLIMIT_CPU_SEC = 2  # 2s CPU time cap (#1119)
DEFAULT_SYNTHESIZED_TOOLS_MANIFEST = Path(
    "/mnt/nas/Models/hf-research/autonomous_capability_synthesis/synthesized_mcp_tools.json"
)
ENV_SYNTHESIZED_MCP_TOOLS = "CERE_SYNTHESIZED_MCP_TOOLS"

ALLOWED_SMT_LANES = frozenset({"z3", "cvc5"})

_SYNTH_ISOLATED_RUNNER_CODE = (
    "import importlib.util, json, resource, sys\n"
    "payload = json.loads(sys.stdin.read())\n"
    "def _apply_rlimit(res_id, limit_val):\n"
    "    soft_cur, hard_cur = resource.getrlimit(res_id)\n"
    "    target = int(limit_val)\n"
    "    if hard_cur != resource.RLIM_INFINITY and hard_cur > 0:\n"
    "        target = min(target, int(hard_cur))\n"
    "    resource.setrlimit(res_id, (target, target))\n"
    "rlimit_as = int(payload.get('rlimit_as_bytes') or 268435456)\n"
    "rlimit_cpu = int(payload.get('rlimit_cpu_sec') or 2)\n"
    "_apply_rlimit(resource.RLIMIT_AS, rlimit_as)\n"
    "_apply_rlimit(resource.RLIMIT_CPU, rlimit_cpu)\n"
    "mod_path = payload['module_path']\n"
    "entry_fn = payload['entry_fn']\n"
    "arguments = payload.get('arguments') or {}\n"
    "spec = importlib.util.spec_from_file_location('_cere_synth_tool', mod_path)\n"
    "if spec is None or spec.loader is None:\n"
    "    raise RuntimeError(f'Unable to load module spec from {mod_path}')\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(mod)\n"
    "fn = getattr(mod, entry_fn)\n"
    "result = fn(**arguments)\n"
    "print(json.dumps({'ok': True, 'result': result}, ensure_ascii=False))\n"
)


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


BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(tool["name"] for tool in TOOL_DEFINITIONS)


def _sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_module_sha256(path: Path, expected: Any) -> bool:
    """Fail-closed SHA-256 verification for Keystone #1 synthesized tool modules."""
    if not expected:
        return True
    exp = str(expected).strip().lower()
    if exp.startswith("sha256:"):
        exp = exp[len("sha256:") :]
    if len(exp) != 64:
        return False
    try:
        return _sha256_file_hex(path) == exp
    except OSError:
        return False


def _normalize_manifest_setting(raw: Path | str | None) -> Path | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"none", "off", "false", "disabled"}:
        return None
    return Path(text).expanduser()


def load_synthesized_tools_manifest(
    manifest_path: Path | str | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and verify Keystone #1 synthesized MCP tools from ``synthesized_mcp_tools.json``.

    Fail-closed: skips entries missing a valid Python module, invalid entry_fn,
    colliding with built-in tool names, or failing SHA-256 integrity verification.
    """
    resolved_manifest = _normalize_manifest_setting(manifest_path)
    if resolved_manifest is None or not resolved_manifest.is_file():
        return [], {}
    try:
        data = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    except Exception:
        return [], {}
    if not isinstance(data, dict):
        return [], {}

    raw_tools = data.get("tools")
    if not isinstance(raw_tools, list):
        return [], {}

    tool_defs: list[dict[str, Any]] = []
    registry: dict[str, dict[str, Any]] = {}
    for entry in raw_tools:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        desc = str(entry.get("description") or "").strip()
        input_schema = entry.get("inputSchema")
        meta = entry.get("x_cere_metadata")
        if (
            not name
            or not desc
            or name in BUILTIN_TOOL_NAMES
            or name in registry
            or not isinstance(input_schema, dict)
            or not isinstance(meta, dict)
        ):
            continue

        entry_fn = str(meta.get("entry_fn") or "").strip()
        raw_mod = str(meta.get("module_path") or "").strip()
        if not entry_fn or not entry_fn.isidentifier() or entry_fn.startswith("_") or not raw_mod:
            continue

        mod_path = Path(raw_mod)
        if not mod_path.is_absolute():
            mod_path = (resolved_manifest.parent / mod_path).resolve()
        else:
            mod_path = mod_path.resolve()
        if not mod_path.is_file() or mod_path.suffix.lower() != ".py":
            continue

        expected_sha = meta.get("module_sha256")
        if not _verify_module_sha256(mod_path, expected_sha):
            continue

        tool_def = {
            "name": name,
            "description": desc,
            "inputSchema": input_schema,
        }
        tool_defs.append(tool_def)
        registry[name] = {
            "name": name,
            "description": desc,
            "inputSchema": input_schema,
            "module_path": mod_path,
            "entry_fn": entry_fn,
            "module_sha256": str(expected_sha) if expected_sha else f"sha256:{_sha256_file_hex(mod_path)}",
            "capability_id": str(meta.get("capability_id") or name),
            "cluster_id": str(meta.get("cluster_id") or ""),
            "domain": str(meta.get("domain") or ""),
            "verification_digest": meta.get("verification_digest"),
        }

    return tool_defs, registry


def export_openai_tools(
    synthesized_tools_manifest: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Export Library A tools (plus optional Keystone #1 synthesized tools) in OpenAI schema format."""
    all_defs = list(TOOL_DEFINITIONS)
    if synthesized_tools_manifest is not None:
        synth_defs, _ = load_synthesized_tools_manifest(synthesized_tools_manifest)
        all_defs.extend(synth_defs)
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
            },
        }
        for tool in all_defs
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


def _validate_synthesized_tool_args(args: dict[str, Any], input_schema: dict[str, Any]) -> None:
    """Validate arguments for a synthesized MCP tool against its JSON Schema constraints."""
    required = input_schema.get("required") or []
    for req_key in required:
        if req_key not in args:
            raise ToolValidationError(f"Missing required argument: {req_key!r}")
    if input_schema.get("additionalProperties") is False:
        allowed_props = set((input_schema.get("properties") or {}).keys())
        extra = sorted(k for k in args if k not in allowed_props)
        if extra:
            raise ToolValidationError(f"Unexpected argument(s): {', '.join(extra)}")
    try:
        encoded = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ToolValidationError(f"Tool arguments must be JSON-serializable: {exc}") from exc
    if "\x00" in encoded:
        raise ToolValidationError("Tool arguments must not contain null bytes")
    if len(encoded.encode("utf-8")) > MAX_SYNTH_ARGS_BYTES:
        raise ToolValidationError(
            f"Tool arguments exceed maximum size of {MAX_SYNTH_ARGS_BYTES} bytes"
        )


# ---------------------------------------------------------------------------
# MCP Server Core
# ---------------------------------------------------------------------------


class CereMathMCPServer:
    """Library A JSON-RPC 2.0 MCP Server & Tool Executor (with Keystone #1 dynamic tools)."""

    def __init__(
        self,
        *,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        registry_dir: Path = DEFAULT_REGISTRY_DIR,
        synthesized_tools_manifest: Path | str | None = None,
        synthesized_tool_timeout_sec: float = SYNTHESIZED_TOOL_DEFAULT_TIMEOUT_SEC,
        synthesized_tool_rlimit_as_bytes: int = SYNTHESIZED_TOOL_RLIMIT_AS_BYTES,
        synthesized_tool_rlimit_cpu_sec: int = SYNTHESIZED_TOOL_RLIMIT_CPU_SEC,
    ) -> None:
        self.cere_math_bin = Path(cere_math_bin)
        self.registry_dir = Path(registry_dir)
        self.synthesized_tool_timeout_sec = min(
            max(0.25, float(synthesized_tool_timeout_sec)),
            SYNTHESIZED_TOOL_MAX_TIMEOUT_SEC,
        )
        self.synthesized_tool_rlimit_as_bytes = min(
            max(SYNTHESIZED_TOOL_MIN_RLIMIT_AS_BYTES, int(synthesized_tool_rlimit_as_bytes)),
            SYNTHESIZED_TOOL_RLIMIT_AS_BYTES,
        )
        self.synthesized_tool_rlimit_cpu_sec = min(
            max(1, int(synthesized_tool_rlimit_cpu_sec)),
            SYNTHESIZED_TOOL_RLIMIT_CPU_SEC,
        )

        # Resolve Keystone #1 synthesized tools manifest:
        # 1. Explicit constructor arg wins (supports "none"/"off"/"" to disable)
        # 2. Environment variable CERE_SYNTHESIZED_MCP_TOOLS
        # 3. Default manifest when using DEFAULT_REGISTRY_DIR, or sibling manifest under custom registry_dir
        if synthesized_tools_manifest is not None:
            resolved_manifest = _normalize_manifest_setting(synthesized_tools_manifest)
        elif ENV_SYNTHESIZED_MCP_TOOLS in os.environ:
            resolved_manifest = _normalize_manifest_setting(os.environ.get(ENV_SYNTHESIZED_MCP_TOOLS))
        elif self.registry_dir == DEFAULT_REGISTRY_DIR:
            resolved_manifest = DEFAULT_SYNTHESIZED_TOOLS_MANIFEST
        else:
            resolved_manifest = (
                self.registry_dir.parent
                / "autonomous_capability_synthesis"
                / "synthesized_mcp_tools.json"
            )

        self.synthesized_tools_manifest: Path | None = (
            resolved_manifest if (resolved_manifest is not None and resolved_manifest.is_file()) else None
        )
        self._synthesized_tool_defs, self._synthesized_tools = load_synthesized_tools_manifest(
            self.synthesized_tools_manifest
        )

    def list_tools(self) -> list[dict[str, Any]]:
        """Return built-in Library A tools plus dynamically loaded Keystone #1 synthesized tools."""
        return [*TOOL_DEFINITIONS, *self._synthesized_tool_defs]

    def list_synthesized_tool_names(self) -> list[str]:
        """Return names of all verified Keystone #1 synthesized tools currently loaded."""
        return [t["name"] for t in self._synthesized_tool_defs]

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

    def _run_synthesized_tool(
        self,
        tool_record: dict[str, Any],
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a verified Keystone #1 synthesized tool in an isolated ``python3 -I`` subprocess (< 5s)."""
        tool_name = str(tool_record["name"])
        input_schema = tool_record.get("inputSchema") or {}
        _validate_synthesized_tool_args(arguments, input_schema)

        mod_path = Path(tool_record["module_path"])
        if not mod_path.is_file():
            raise RuntimeError(f"Synthesized tool module missing: {mod_path}")
        if not _verify_module_sha256(mod_path, tool_record.get("module_sha256")):
            raise RuntimeError(f"Synthesized tool SHA-256 verification failed for {tool_name}")

        rlimit_as_bytes = min(
            max(SYNTHESIZED_TOOL_MIN_RLIMIT_AS_BYTES, int(self.synthesized_tool_rlimit_as_bytes)),
            SYNTHESIZED_TOOL_RLIMIT_AS_BYTES,
        )
        rlimit_cpu_sec = min(
            max(1, int(self.synthesized_tool_rlimit_cpu_sec)),
            SYNTHESIZED_TOOL_RLIMIT_CPU_SEC,
        )
        sandbox_limits = {
            "rlimit_as_bytes": rlimit_as_bytes,
            "rlimit_cpu_sec": rlimit_cpu_sec,
            "isolated_mode": True,
        }
        stdin_payload = json.dumps(
            {
                "module_path": str(mod_path),
                "entry_fn": str(tool_record["entry_fn"]),
                "arguments": arguments,
                "rlimit_as_bytes": rlimit_as_bytes,
                "rlimit_cpu_sec": rlimit_cpu_sec,
            },
            ensure_ascii=False,
        )
        capped_timeout = min(
            max(0.25, float(self.synthesized_tool_timeout_sec)),
            SYNTHESIZED_TOOL_MAX_TIMEOUT_SEC,
        )
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="cere_mcp_synth_") as tmp_dir:
            os.chmod(tmp_dir, 0o700)
            safe_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _SYNTH_ISOLATED_RUNNER_CODE],
                    input=stdin_payload,
                    cwd=tmp_dir,
                    env=safe_env,
                    capture_output=True,
                    text=True,
                    timeout=capped_timeout,
                    shell=False,
                    check=False,
                )
                wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
            except subprocess.TimeoutExpired:
                return {
                    "tool": tool_name,
                    "synthesized": True,
                    "capability_id": tool_record.get("capability_id"),
                    "domain": tool_record.get("domain"),
                    "entry_fn": tool_record.get("entry_fn"),
                    "module_sha256": tool_record.get("module_sha256"),
                    "ok": False,
                    "timed_out": True,
                    "resource_limit_exceeded": True,
                    "sandbox_limits": sandbox_limits,
                    "returncode": -1,
                    "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "error": f"synthesized tool timed out after {capped_timeout}s",
                    "result": None,
                }

        if proc.returncode != 0:
            err_text = (proc.stderr or proc.stdout).strip()[:600] or f"returncode_{proc.returncode}"
            rlimit_hit = bool(
                "MemoryError" in err_text
                or proc.returncode in (-24, 152, -9, 137)
            )
            return {
                "tool": tool_name,
                "synthesized": True,
                "capability_id": tool_record.get("capability_id"),
                "domain": tool_record.get("domain"),
                "entry_fn": tool_record.get("entry_fn"),
                "module_sha256": tool_record.get("module_sha256"),
                "ok": False,
                "timed_out": False,
                "resource_limit_exceeded": rlimit_hit,
                "sandbox_limits": sandbox_limits,
                "returncode": proc.returncode,
                "wall_ms": wall_ms,
                "error": err_text,
                "result": None,
            }

        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        parsed = _parse_json_output(lines[-1]) if lines else None
        if not isinstance(parsed, dict) or not parsed.get("ok"):
            return {
                "tool": tool_name,
                "synthesized": True,
                "capability_id": tool_record.get("capability_id"),
                "domain": tool_record.get("domain"),
                "entry_fn": tool_record.get("entry_fn"),
                "module_sha256": tool_record.get("module_sha256"),
                "ok": False,
                "timed_out": False,
                "resource_limit_exceeded": False,
                "sandbox_limits": sandbox_limits,
                "returncode": proc.returncode,
                "wall_ms": wall_ms,
                "error": "invalid_synthesized_tool_json_output",
                "result": None,
            }

        return {
            "tool": tool_name,
            "synthesized": True,
            "capability_id": tool_record.get("capability_id"),
            "domain": tool_record.get("domain"),
            "entry_fn": tool_record.get("entry_fn"),
            "module_sha256": tool_record.get("module_sha256"),
            "ok": True,
            "timed_out": False,
            "resource_limit_exceeded": False,
            "sandbox_limits": sandbox_limits,
            "returncode": 0,
            "wall_ms": wall_ms,
            "result": parsed.get("result"),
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
        if handler is not None:
            return handler(args)
        synth_rec = self._synthesized_tools.get(name)
        if synth_rec is not None:
            return self._run_synthesized_tool(synth_rec, args)
        raise KeyError(f"Unknown tool: {name!r}")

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
            result = {"tools": self.list_tools()}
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
    parser.add_argument(
        "--synthesized-tools-manifest",
        type=str,
        default=None,
        help=(
            "Optional path to Keystone #1 synthesized_mcp_tools.json "
            "(defaults to /mnt/nas/Models/hf-research/autonomous_capability_synthesis/"
            "synthesized_mcp_tools.json when present, or CERE_SYNTHESIZED_MCP_TOOLS; "
            "pass 'none' to disable)"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.export_openai_tools:
        manifest = args.synthesized_tools_manifest
        if manifest is None and ENV_SYNTHESIZED_MCP_TOOLS in os.environ:
            manifest = os.environ.get(ENV_SYNTHESIZED_MCP_TOOLS)
        print(json.dumps(export_openai_tools(synthesized_tools_manifest=manifest), indent=2, ensure_ascii=False))
        return 0

    server = CereMathMCPServer(
        cere_math_bin=args.cere_math_bin,
        registry_dir=args.registry_dir,
        synthesized_tools_manifest=args.synthesized_tools_manifest,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
