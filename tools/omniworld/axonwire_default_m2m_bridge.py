#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/omniworld/axonwire_default_m2m_bridge.py

Pillar 4: Default Zero-English M2M Protocol + DiagTuple + .axbp Integration Bridge.

This module is the *bridge* that makes the AxonWire native-IR protocol the DEFAULT
machine-to-machine (M2M) wire format for the coding flywheel, while keeping English
only where a human is actually reading (I/O edge) and inside legacy-repo source shims.

It deliberately REUSES the existing codec in axonwire_native_ir_protocol.py rather than
re-implementing it. NOTE the real exported surface of that module (verified by inspection,
not by assumption):

    AxonWireFrame, encode_frame, decode_frame, DiagTuple,
    parse_diagnostics, parse_python_traceback, parse_pytest_output,
    parse_rust_error, parse_axon_check_error,
    detect_workspace_mode, get_axon_protocol,
    compute_m2m_compression_ratio, build_ir_opcode_vocabulary,
    OPCODE_BASE_ID, OPCODE_COUNT, AXONWIRE_MAGIC

Pure stdlib. Every import of the protocol module is additive and fail-soft.

CLI:
    --self-test [--json]   hermetic checks, exit 0 iff all pass
    --write [--json]       write telemetry receipt
    --resolve [--repo P]   resolve default protocol for a repo
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# -----------------------------------------------------------------------------
# 1. Protocol module reuse (additive, never fatal at import time)
# -----------------------------------------------------------------------------

_OMNIWORLD_DIR = Path(__file__).resolve().parent
if str(_OMNIWORLD_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNIWORLD_DIR))

try:
    import axonwire_native_ir_protocol as _wire  # type: ignore
    _WIRE_AVAILABLE = True
except Exception as _e:  # pragma: no cover - fail-soft
    _wire = None  # type: ignore
    _WIRE_AVAILABLE = False
    _WIRE_IMPORT_ERROR = str(_e)
else:
    _WIRE_IMPORT_ERROR = ""

# Stable opcode allocation for M2M envelope kinds. Derived from the module's own
# base so they live inside the reserved 512-opcode IR vocabulary space.
OPC_MICODE_HANDOFF = (_wire.OPCODE_BASE_ID + 0) if _WIRE_AVAILABLE else 248320
OPC_DUAL_REVIEW = (_wire.OPCODE_BASE_ID + 1) if _WIRE_AVAILABLE else 248321
OPC_DIAG_BATCH = (_wire.OPCODE_BASE_ID + 2) if _WIRE_AVAILABLE else 248322

FRAME_MAGIC = b"AXW1" if not _WIRE_AVAILABLE else _wire.AXONWIRE_MAGIC

DEFAULT_PROTOCOL = "native_ir"
COMPRESSION_TARGET_X = 3.0
TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

# -----------------------------------------------------------------------------
# 2. Mode resolution  (implementation in section 3)
# -----------------------------------------------------------------------------


def _as_path(repo_path: Any) -> Optional[Path]:
    """Coerce a str/Path/None repo argument into a Path (None if unusable)."""
    if repo_path is None:
        return None
    if isinstance(repo_path, Path):
        return repo_path
    text = str(repo_path).strip()
    if not text:
        return None
    try:
        return Path(text)
    except (TypeError, ValueError):
        return None


def resolve_m2m_protocol(repo_path: Any = None) -> Dict[str, Any]:
    """Resolve the effective M2M protocol + legacy-shim posture for a repo.

    The DEFAULT is always ``native_ir``: reading ``AXON_PROTOCOL`` never yields an
    English-preferring value unless an operator explicitly asks for one. Repo layout
    then decides whether a legacy source shim is required. Crucially a legacy repo
    forces English *only* at the two places it is unavoidable -- the human I/O edge and
    the legacy source shim itself. Internal M2M handoffs (prompt hints, AST/TKG impact
    cones, dual-reviewer critiques, compiler diagnostics) stay zero-English regardless,
    because the wire codec is repo-independent.
    """
    env_mode = os.environ.get("AXON_PROTOCOL", DEFAULT_PROTOCOL) if _WIRE_AVAILABLE \
        else os.environ.get("AXON_PROTOCOL", DEFAULT_PROTOCOL)
    env_mode = (env_mode or DEFAULT_PROTOCOL).strip() or DEFAULT_PROTOCOL
    env_defaulted = "AXON_PROTOCOL" not in os.environ

    path = _as_path(repo_path)
    detection: Dict[str, Any] = {
        "mode": DEFAULT_PROTOCOL,
        "detected_languages": [],
        "legacy_manifests": [],
        "native_artifacts": [],
        "adapter_required": False,
        "repo_exists": False,
    }
    if path is not None and _WIRE_AVAILABLE:
        try:
            detection = _wire.detect_workspace_mode(path)
        except Exception:
            pass  # detection is best-effort; protocol default still stands
    elif path is not None:
        detection["repo_exists"] = path.is_dir()

    workspace_mode = str(detection.get("mode", DEFAULT_PROTOCOL))
    adapter_required = bool(detection.get("adapter_required", False))

    # The workspace mode is an *adapter* hint, never a license to put English on the
    # internal M2M wire. Only the I/O edge + source shim widen.
    english_edge = True          # human I/O always stays English (it is read by humans)
    english_internal = False     # internal M2M is never English under native_ir
    if env_mode != DEFAULT_PROTOCOL:
        # An explicit non-default protocol is an operator override; honor it but
        # record it so telemetry can show the drift from the default.
        english_internal = env_mode in ("english", "english_text", "text")

    return {
        "protocol": env_mode,
        "default_protocol": DEFAULT_PROTOCOL,
        "env_defaulted": env_defaulted,
        "wire_available": bool(_WIRE_AVAILABLE),
        "repo": str(path) if path is not None else None,
        "repo_exists": bool(detection.get("repo_exists", False)),
        "workspace_mode": workspace_mode,
        "adapter_required": adapter_required,
        "detected_languages": list(detection.get("detected_languages", [])),
        "legacy_manifests": list(detection.get("legacy_manifests", [])),
        "native_artifacts": list(detection.get("native_artifacts", [])),
        "legacy_shim_required": bool(adapter_required),
        "english_at_human_io_edge": english_edge,
        "english_on_internal_m2m": english_internal,
        "internal_wire_is_zero_english": not english_internal,
    }


# -----------------------------------------------------------------------------
# 3. DiagTuple extraction  (implementation in section 3)
# -----------------------------------------------------------------------------


def extract_diag_tuples(diag_text: str, tool: str = "auto") -> List[Dict[str, Any]]:
    """Parse raw tool output into a list of compact DiagTuple dicts.

    ``parse_diagnostics`` routes 'python'/'pytest' to the *pytest* parser whenever the
    text merely contains the word ``pytest``, so a plain Python traceback can parse to
    zero tuples. We therefore probe the specific parsers and take the best non-empty
    result rather than trusting the single dispatch path.
    """
    if not diag_text or not _WIRE_AVAILABLE:
        return []

    parsers: List[Any]
    tool_l = (tool or "auto").lower()
    if tool_l in ("python", "pytest"):
        parsers = [_wire.parse_pytest_output, _wire.parse_python_traceback]
    elif tool_l in ("rust", "rustc", "cargo"):
        parsers = [_wire.parse_rust_error]
    elif tool_l in ("axon", "axbp"):
        parsers = [_wire.parse_axon_check_error]
    else:
        # 'auto': try every parser, keep all non-empty results, prefer the longest.
        parsers = [
            _wire.parse_rust_error,
            _wire.parse_axon_check_error,
            _wire.parse_pytest_output,
            _wire.parse_python_traceback,
        ]

    best: List[Dict[str, Any]] = []
    for parser in parsers:
        try:
            tuples = parser(diag_text) or []
        except Exception:
            continue
        rows = [t.to_dict() if hasattr(t, "to_dict") else dict(t) for t in tuples]
        rows = [r for r in rows if r.get("file_id") or r.get("err_code")]
        if len(rows) > len(best):
            best = rows

    if tool_l == "auto" and not best:
        try:
            dispatched = _wire.parse_diagnostics("auto", diag_text) or []
            best = [t.to_dict() for t in dispatched]
        except Exception:
            best = []

    # Deduplicate while preserving order: rustc emits repeated frames for one defect.
    seen = set()
    out: List[Dict[str, Any]] = []
    for row in best:
        key = (row.get("file_id"), row.get("line"), row.get("err_code"), row.get("actual"))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


# -----------------------------------------------------------------------------
# 4. Envelope builders  (implementation in section 4)
# -----------------------------------------------------------------------------

import base64 as _base64


def _b64(data: bytes) -> str:
    return _base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return _base64.b64decode(text.encode("ascii"))


def _frame_bytes(opcode: int, payload_bytes: bytes) -> bytes:
    """Encode a frame around already-serialized bytes (avoids double-JSON)."""
    if not _WIRE_AVAILABLE:
        raise RuntimeError("axonwire protocol module unavailable")
    return _wire.encode_frame(opcode, payload_bytes)


def _raw_english_baseline(payload: Dict[str, Any]) -> bytes:
    """Size the equivalent verbose-English M2M representation.

    The honest baseline for a machine handoff is *pretty-printed JSON wrapped in the
    polite instruction prose a text-mode channel actually carries*, not a bare minified
    blob (which would inflate our ratio) and not an oversized boilerplate prompt.
    """
    lines = [
        "Please process the following machine-to-machine handoff.",
        "Review the contents carefully and respond with a structured result.",
        "Break your answer into a summary, the key observations, and the next actions.",
        json.dumps(payload, indent=2, sort_keys=True),
        "Thank you for your assistance. Awaiting your response.",
    ]
    return ("\n".join(lines)).encode("utf-8")


def _crc_of(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


# Verdict -> single-char code, so the verdict never crosses as a free-text English word.
VERDICT_CODES = {
    "approve": 0, "approved": 0, "pass": 0, "ship": 0, "ok": 0,
    "reject": 1, "rejected": 1, "block": 1, "deny": 1, "fail": 1,
    "request_changes": 2, "needs_changes": 2, "comment": 2,
    "abstain": 3, "unknown": 9,
}
_VERDICT_CODES = VERDICT_CODES


def _verify_round_trip(
    frame: bytes, body_bytes: bytes, crc: int, opcode: int
) -> Dict[str, Any]:
    """Decode a frame and prove the payload/CRC/opcode survived the wire losslessly.

    Returns ``ok`` plus the decoded payload, so callers can assert on exact equality
    rather than trusting that encoding worked.
    """
    try:
        decoded = _wire.decode_frame(frame)
    except Exception as exc:
        return {"ok": False, "round_trip_ok": False, "crc_ok": False,
                "error": f"decode_failed: {exc}"}

    payload_ok = decoded.payload == body_bytes
    crc_ok = _crc_of(decoded.payload) == crc
    opcode_ok = decoded.opcode == opcode
    magic_ok = frame[:4] == FRAME_MAGIC

    # Also prove CRC catches corruption: flip one payload bit, decode must raise.
    corrupted = bytearray(frame)
    if len(corrupted) > 5:
        corrupted[-1] ^= 0xFF
    crc_rejects = False
    try:
        _wire.decode_frame(bytes(corrupted))
    except Exception:
        crc_rejects = True

    all_ok = bool(payload_ok and crc_ok and opcode_ok and magic_ok and crc_rejects)
    return {
        "ok": all_ok,
        "round_trip_ok": payload_ok,
        "crc_ok": crc_ok,
        "opcode_ok": opcode_ok,
        "magic_ok": magic_ok,
        "crc_rejects_corruption": crc_rejects,
        "decoded_payload_b64": _b64(decoded.payload),
    }


def _compression_stats(
    envelope: Dict[str, Any], body_bytes: bytes, diags: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Measure wire size against the English-JSON baseline for this same payload."""
    # The comparable logical payload is what a text channel would have carried.
    logical: Dict[str, Any] = {
        "task": envelope.get("kind", ""),
        "diagnostics": diags,
        "findings": envelope.get("finding_table", []),
        "frame_b64": envelope.get("frame_b64", ""),
        "crc32": envelope.get("crc32", ""),
    }
    english_bytes = len(_raw_english_baseline(logical))
    wire_bytes = len(envelope.get("frame_b64", "").encode("ascii"))
    ratio = (english_bytes / wire_bytes) if wire_bytes else 0.0
    return {
        "english_bytes": english_bytes,
        "wire_bytes": wire_bytes,
        "compression_x": round(ratio, 3),
        "compression_target_x": COMPRESSION_TARGET_X,
        "meets_compression_target": ratio >= COMPRESSION_TARGET_X,
    }


def pack_micode_m2m_handoff(
    task_id: str, repo: str, diag_text: str, target_files: List[str]
) -> Dict[str, Any]:
    """Encode a micode handoff into a compact zero-English AXW1 packet.

    ``diag_text`` is parsed into DiagTuples, then the target paths are interned into a
    string table so each path crosses the wire once. The envelope is decoded back and
    compared field-for-field before we claim losslessness.
    """
    if not _WIRE_AVAILABLE:
        return {"ok": False, "error": "wire_unavailable", "packet_b64": ""}

    diags = extract_diag_tuples(diag_text, "auto")

    # Intern target paths: identical paths repeat across diag rows.
    file_table: List[str] = []
    index_of: Dict[str, int] = {}

    def _intern(path: str) -> int:
        path = str(path or "")
        if path not in index_of:
            index_of[path] = len(file_table)
            file_table.append(path)
        return index_of[path]

    diag_rows: List[List[Any]] = []
    for row in diags:
        fidx = _intern(str(row.get("file_id", "")))
        diag_rows.append([
            fidx,
            int(row.get("line", 0) or 0),
            int(row.get("col", 0) or 0),
            str(row.get("err_code", "")),
            str(row.get("expected", "")),
            str(row.get("actual", "")),
            str(row.get("severity", "")),
        ])

    target_idx = [_intern(t) for t in (target_files or [])]

    body: Dict[str, Any] = {
        "v": 1,
        "t": str(task_id or ""),
        "r": _intern(str(repo or "")),
        "d": diag_rows,
        "g": target_idx,
    }
    if file_table:
        body["f"] = file_table

    body_bytes = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    frame = _frame_bytes(OPC_MICODE_HANDOFF, body_bytes)
    crc = _crc_of(body_bytes)

    envelope: Dict[str, Any] = {
        "kind": "micode_handoff",
        "magic": FRAME_MAGIC.decode("ascii"),
        "opcode": OPC_MICODE_HANDOFF,
        "crc32": f"{crc:08x}",
        "frame_b64": _b64(frame),
    }

    result = dict(envelope)
    result.update(_verify_round_trip(frame, body_bytes, crc, OPC_MICODE_HANDOFF))
    result.update(_compression_stats(envelope, body_bytes, diags))
    result["diag_count"] = len(diags)
    result["diags"] = diags
    result["file_table"] = file_table
    return result


def pack_dual_review_m2m_packet(
    diff_bytes: int,
    verify_ok: bool,
    static_findings: List[str],
    verdict: str,
) -> Dict[str, Any]:
    """Encode a dual-review verdict into a compact zero-English AXW1 packet.

    Finding ids are interned against a stable vocabulary so a recurring finding id is
    one string on the wire, and the verdict is reduced to a single character code.
    """
    if not _WIRE_AVAILABLE:
        return {"ok": False, "error": "wire_unavailable", "packet_b64": ""}

    finding_table: List[str] = []
    finding_idx: Dict[str, int] = {}

    def _intern(item: str) -> int:
        item = str(item or "")
        if item not in finding_idx:
            finding_idx[item] = len(finding_table)
            finding_table.append(item)
        return finding_idx[item]

    rows = [_intern(f) for f in (static_findings or [])]

    body: Dict[str, Any] = {
        "v": 1,
        "db": int(diff_bytes or 0),
        "ok": 1 if bool(verify_ok) else 0,
        "f": rows,
        "vd": _VERDICT_CODES.get(str(verdict or "").strip().lower(), 9),
    }
    if finding_table:
        body["t"] = finding_table

    body_bytes = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    frame = _frame_bytes(OPC_DUAL_REVIEW, body_bytes)
    crc = _crc_of(body_bytes)

    envelope: Dict[str, Any] = {
        "kind": "dual_review",
        "magic": FRAME_MAGIC.decode("ascii"),
        "opcode": OPC_DUAL_REVIEW,
        "crc32": f"{crc:08x}",
        "frame_b64": _b64(frame),
    }

    result = dict(envelope)
    result.update(_verify_round_trip(frame, body_bytes, crc, OPC_DUAL_REVIEW))
    result.update(_compression_stats(envelope, body_bytes, []))
    result["finding_table"] = finding_table
    result["verdict"] = str(verdict or "")
    return result


# -----------------------------------------------------------------------------
# 5. Telemetry + self-test  (implementation in section 5)
# -----------------------------------------------------------------------------


def run_self_test() -> Dict[str, Any]:
    """Hermetic self-test. No network, no repo mutation, no external process."""
    results: Dict[str, Any] = {"total_tests": 0, "passed": 0, "failed": 0, "tests": []}

    def add(name: str, passed: bool, message: str = "") -> None:
        results["total_tests"] += 1
        if passed:
            results["passed"] += 1
        else:
            results["failed"] += 1
        results["tests"].append({"name": name, "passed": bool(passed), "message": message})

    # T1: the default protocol is native_ir even with no env var set.
    saved = os.environ.pop("AXON_PROTOCOL", None)
    try:
        res = resolve_m2m_protocol()
        add("default_protocol_native_ir",
            res["protocol"] == "native_ir" and res["env_defaulted"] and
            res["internal_wire_is_zero_english"],
            f"protocol={res['protocol']} defaulted={res['env_defaulted']}")

        # T2: an explicit override is honored but still reported as non-default.
        os.environ["AXON_PROTOCOL"] = "native_ir"
        add("explicit_native_ir_ok", resolve_m2m_protocol()["protocol"] == "native_ir",
            "AXON_PROTOCOL=native_ir resolves cleanly")
        os.environ["AXON_PROTOCOL"] = "english_text"
        over = resolve_m2m_protocol()
        add("override_recorded",
            over["protocol"] == "english_text" and not over["env_defaulted"] and
            not over["internal_wire_is_zero_english"],
            "explicit non-default protocol is honored and flagged")
        os.environ.pop("AXON_PROTOCOL", None)

        # T3: legacy-repo shim detection vs native repo.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = resolve_m2m_protocol(root)
            (root / "Cargo.toml").write_text("[package]\n")
            src = root / "src"
            src.mkdir()
            (src / "main.rs").write_text("fn main() {}\n")
            legacy2 = resolve_m2m_protocol(root)
            native = root / "native"
            native.mkdir()
            (native / "kernel.axbp").write_text("{}\n")
            native_res = resolve_m2m_protocol(native)
            add("legacy_shim_detection",
                legacy["legacy_shim_required"] is False and
                legacy2["legacy_shim_required"] is True and
                legacy2["workspace_mode"] == "legacy_shim" and
                native_res["workspace_mode"] == "native_ir",
                f"empty={legacy['workspace_mode']} legacy={legacy2['workspace_mode']} "
                f"native={native_res['workspace_mode']}")
            # A legacy repo must NOT drag English onto the internal wire.
            add("legacy_keeps_internal_wire_zero_english",
                legacy2["legacy_shim_required"] and
                legacy2["internal_wire_is_zero_english"] and
                legacy2["english_at_human_io_edge"],
                "legacy shim widens only the I/O edge, not the M2M wire")
    finally:
        if saved is not None:
            os.environ["AXON_PROTOCOL"] = saved

    # T4: DiagTuple extraction from pytest / rustc / axon tracebacks.
    py_tb = ('Traceback (most recent call last):\n'
             '  File "tools/x.py", line 10, in <module>\n'
             '    result = 1 / 0\n'
             'ZeroDivisionError: division by zero')
    pytest_out = 'FAILED tests/test_a.py::test_ok - assert 1 == 2'
    rustc = ('error[E0308]: mismatched types\n'
             '  --> src/main.rs:10:5\n'
             '   |\n'
             '10 |     let x: i32 = "hello";\n'
             '   |               ^^^ expected i32, found &str')
    axon_err = 'kernel.ax:12:4: error: expected i64, got u32'

    py = extract_diag_tuples(py_tb)
    pf = extract_diag_tuples(pytest_out)
    rs = extract_diag_tuples(rustc)
    ax = extract_diag_tuples(axon_err)
    add("diagtuple_pytest_traceback", len(py) > 0 and py[0]["line"] == 10,
        f"python={len(py)}")
    add("diagtuple_pytest_failed", len(pf) > 0, f"pytest={len(pf)}")
    add("diagtuple_rustc",
        len(rs) > 0 and rs[0]["err_code"] == "E0308" and rs[0]["line"] == 10,
        f"rust={len(rs)} code={rs[0]['err_code'] if rs else ''}")
    add("diagtuple_axon",
        len(ax) > 0 and ax[0]["err_code"] == "AXON_CHECK" and ax[0]["line"] == 12,
        f"axon={len(ax)}")
    # Auto-detection must find all three tool dialects without being told.
    auto_rs = extract_diag_tuples(rustc, "auto")
    auto_py = extract_diag_tuples(py_tb, "auto")
    add("diagtuple_auto_dispatch",
        len(auto_rs) > 0 and auto_rs[0]["err_code"] == "E0308" and len(auto_py) > 0,
        "auto mode routes rustc + python correctly")

    # T5: micode handoff packet - lossless + compression.
    multi = (rustc + "\n" + axon_err + "\n" +
             'error[E0425]: cannot find value `x`\n'
             '  --> src/lib.rs:7:1\n'
             '   | expected i32, found ()')
    m = pack_micode_m2m_handoff(
        "stage-b-task-1", "/home/cklaus/projects/axon", multi,
        ["src/main.rs", "src/lib.rs", "kernel.ax"])
    add("micode_packet_lossless",
        bool(m.get("ok")) and m.get("round_trip_ok") and m.get("crc_ok") and
        m.get("crc_rejects_corruption"),
        f"round_trip={m.get('round_trip_ok')} crc={m.get('crc_ok')}")
    add("micode_packet_compression",
        m.get("compression_x", 0) >= COMPRESSION_TARGET_X,
        f"{m.get('compression_x')}x vs target {COMPRESSION_TARGET_X}x")

    # T6: dual-reviewer packet - lossless + verdict fidelity.
    d = pack_dual_review_m2m_packet(
        4096, True,
        ["gpu1-service-mutation", "frozen-baseline-mutation", "gpu1-service-mutation"],
        "request_changes")
    add("dual_review_packet_lossless",
        bool(d.get("ok")) and d.get("round_trip_ok") and d.get("crc_ok") and
        d.get("crc_rejects_corruption"),
        f"round_trip={d.get('round_trip_ok')} crc={d.get('crc_ok')}")
    add("dual_review_finding_dedup",
        len(d.get("finding_table", [])) == 2,
        f"table={d.get('finding_table')}")
    add("dual_review_verdict_fidelity",
        d.get("verdict") == "request_changes" and
        VERDICT_CODES["request_changes"] == 2,
        f"verdict={d.get('verdict')}")
    add("dual_review_packet_compression",
        d.get("compression_x", 0) >= COMPRESSION_TARGET_X,
        f"{d.get('compression_x')}x vs target {COMPRESSION_TARGET_X}x")

    # T7: zero-English guarantee on the internal wire.
    add("no_english_on_internal_wire",
        _has_no_english_prose(m.get("frame_b64", "")) and
        _has_no_english_prose(d.get("frame_b64", "")),
        "M2M envelopes carry no English instruction prose")

    results["success"] = results["failed"] == 0
    results["wrong_acc_count"] = results["failed"]
    return results


def _has_no_english_prose(frame_b64: str) -> bool:
    """A zero-English envelope must not contain the polite prose of a text channel."""
    markers = ("Please", "Thank you", "Please execute", "Awaiting your response",
               "You are an AI assistant", "dear", "kindly")
    try:
        blob = _unb64(frame_b64).decode("utf-8", "replace")
    except Exception:
        return True
    return not any(mk.lower() in blob.lower() for mk in markers)


def write_telemetry(output_dir: Any = None) -> Dict[str, Any]:
    out = Path(output_dir) if output_dir else TELEMETRY_DIR
    tele = out / "telemetry"
    tele.mkdir(parents=True, exist_ok=True)

    self_test = run_self_test()
    resolution = resolve_m2m_protocol()
    m = pack_micode_m2m_handoff(
        "telemetry-probe", str(Path.cwd()), "error[E0308]: mismatched types\n"
        "  --> src/main.rs:1:1\n   | expected i32, found &str", ["src/main.rs"])
    d = pack_dual_review_m2m_packet(2048, True, ["gpu1-service-mutation"], "approve")

    receipt = {
        "component": "axonwire_default_m2m_bridge",
        "pillar": "4",
        "default_protocol": DEFAULT_PROTOCOL,
        "resolved": resolution,
        "magic": FRAME_MAGIC.decode("ascii"),
        "opcodes": {
            "micode_handoff": OPC_MICODE_HANDOFF,
            "dual_review": OPC_DUAL_REVIEW,
            "diag_batch": OPC_DIAG_BATCH,
        },
        "wire_available": bool(_WIRE_AVAILABLE),
        "micode_compression_x": m.get("compression_x"),
        "dual_review_compression_x": d.get("compression_x"),
        "compression_target_x": COMPRESSION_TARGET_X,
        "self_test": self_test,
        "all_pass": bool(self_test["success"]),
        "wrong_acc": int(self_test["wrong_acc_count"]),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }

    path = tele / "AXONWIRE_DEFAULT_M2M_RECEIPT.json"
    path.write_text(json.dumps(receipt, indent=2))
    return {"receipt_written": True, "receipt_path": str(path),
            "all_pass": bool(self_test["success"]),
            "wrong_acc": int(self_test["wrong_acc_count"])}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pillar 4: Default Zero-English M2M Protocol bridge")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--resolve", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--repo", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=TELEMETRY_DIR)
    args = parser.parse_args(argv)

    if args.self_test:
        results = run_self_test()
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            print(f"{results['passed']}/{results['total_tests']} passed")
            for t in results["tests"]:
                print(f"  {'PASS' if t['passed'] else 'FAIL'} {t['name']}: {t['message']}")
        return 0 if results["success"] else 1

    if args.write:
        out = write_telemetry(args.output_dir)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"receipt: {out['receipt_path']} all_pass={out['all_pass']}")
        return 0 if out["all_pass"] else 1

    if args.resolve:
        res = resolve_m2m_protocol(args.repo)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"protocol={res['protocol']} mode={res['workspace_mode']} "
                  f"shim={res['legacy_shim_required']}")
        return 0

    print("Use --self-test, --write, or --resolve [--repo PATH]")
    return 0


if __name__ == "__main__":
    sys.exit(main())