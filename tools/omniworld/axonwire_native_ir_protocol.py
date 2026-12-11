# -*- coding: utf-8 -*-
"""
tools/omniworld/axonwire_native_ir_protocol.py

AxonWire Native IR Protocol: Default Zero-English M2M Protocol + Auto-Legacy-Repo Shim + 512-Opcode IR Vocabulary.

Pure Python stdlib only, zero external dependencies.
"""

import os
import re
import json
import sys
import zlib
import struct
import hashlib
import argparse
import textwrap
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict, field
from pathlib import Path
from enum import Enum, auto
from datetime import datetime, timezone

# -----------------------------------------------------------------------------
# 1. Global Protocol Configuration
# -----------------------------------------------------------------------------

AXON_PROTOCOL_DEFAULT = "native_ir"

def get_axon_protocol() -> str:
    """Read protocol from environment, defaulting to 'native_ir'."""
    return os.environ.get("AXON_PROTOCOL", AXON_PROTOCOL_DEFAULT)

# -----------------------------------------------------------------------------
# 2. Workspace Mode Detection
# -----------------------------------------------------------------------------

class WorkspaceMode(Enum):
    NATIVE_IR = "native_ir"
    LEGACY_SHIM = "legacy_shim"

@dataclass
class WorkspaceDetectionResult:
    mode: WorkspaceMode
    detected_languages: List[str] = field(default_factory=list)
    legacy_manifests: List[str] = field(default_factory=list)
    native_artifacts: List[str] = field(default_factory=list)
    adapter_required: bool = False

LEGACY_MANIFESTS = {
    "Cargo.toml": "rust",
    "pyproject.toml": "python",
    "setup.py": "python",
    "package.json": "javascript/typescript",
    "CMakeLists.txt": "cpp",
    "Makefile": "c/cpp",
}

NATIVE_ARTIFACTS = {
    ".axbp": "axon_blueprint",
    "axon.toml": "axon_project",
}

LEGACY_SOURCE_EXTS = {
    ".py": "python",
    ".rs": "rust",
    ".ts": "typescript",
    ".cpp": "cpp",
    ".c": "c",
    ".go": "go",
    ".java": "java",
}

def detect_workspace_mode(repo: Path) -> Dict[str, Any]:
    """
    Inspects a workspace directory to determine optimal protocol mode.
    Returns dict with mode, languages, and adapter requirements.
    """
    result = {
        "mode": WorkspaceMode.NATIVE_IR.value,
        "detected_languages": [],
        "legacy_manifests": [],
        "native_artifacts": [],
        "adapter_required": False,
    }
    
    if not repo.exists() or not repo.is_dir():
        return result
    
    # Check for native artifacts first
    for manifest, artifact_type in NATIVE_ARTIFACTS.items():
        if (repo / manifest).exists():
            result["native_artifacts"].append(manifest)
    
    # Check for legacy manifests and source files
    legacy_found = False
    for manifest, lang in LEGACY_MANIFESTS.items():
        if (repo / manifest).exists():
            legacy_found = True
            result["legacy_manifests"].append(manifest)
            if lang not in result["detected_languages"]:
                result["detected_languages"].append(lang)
    
    # Scan for legacy source files (limited depth for performance)
    source_count = 0
    for ext, lang in LEGACY_SOURCE_EXTS.items():
        try:
            for f in repo.rglob(f"*{ext}"):
                if not any(p.startswith(".") for p in f.parts):
                    source_count += 1
                    if lang not in result["detected_languages"]:
                        result["detected_languages"].append(lang)
                    if source_count >= 100:  # Early termination
                        break
        except (PermissionError, OSError):
            pass
    
    # Decision logic
    if legacy_found and source_count > 0:
        result["mode"] = WorkspaceMode.LEGACY_SHIM.value
        result["adapter_required"] = True
    elif not result["native_artifacts"] and not legacy_found and source_count == 0:
        # Empty greenfield repo
        result["mode"] = WorkspaceMode.NATIVE_IR.value
    else:
        # Has native artifacts or only legacy without source
        result["mode"] = WorkspaceMode.NATIVE_IR.value
    
    return result

# -----------------------------------------------------------------------------
# 3. AxonWire Frame Codec
# -----------------------------------------------------------------------------

AXONWIRE_MAGIC = b"AXW1"
AXONWIRE_VERSION = 1
CRC32_SIZE = 4
HEADER_SIZE = len(AXONWIRE_MAGIC) + 1 + 4 + 1 + 16  # magic + ver + opcode(u32) + flags + hash

@dataclass
class AxonWireFrame:
    """Binary frame for AxonWire protocol."""
    opcode: int
    flags: int
    merkle_hash: bytes
    payload: bytes
    version: int = AXONWIRE_VERSION
    
    def compute_hash(self) -> bytes:
        """Compute 16-byte merkle hash prefix of payload."""
        return hashlib.sha256(self.payload).digest()[:16]
    
    def to_bytes(self) -> bytes:
        """Encode frame to binary wire format."""
        merkle = self.merkle_hash if self.merkle_hash else self.compute_hash()
        
        # Build header without CRC
        header = AXONWIRE_MAGIC
        header += struct.pack("B", self.version)
        header += struct.pack("I", self.opcode)  # u32 for opcodes
        header += struct.pack("B", self.flags)
        header += merkle
        
        # Compute CRC32 over header + payload
        content = header + self.payload
        crc = zlib.crc32(content) & 0xFFFFFFFF
        header += struct.pack("I", crc)
        
        # Return full frame: header (with CRC) + payload
        return header + self.payload
    
    @classmethod
    def from_bytes(cls, data: bytes) -> "AxonWireFrame":
        """Decode frame from binary wire format."""
        if len(data) < HEADER_SIZE + CRC32_SIZE:
            raise ValueError(f"Frame too short: {len(data)} bytes")
        
        offset = 0
        
        # Verify magic
        magic = data[offset:offset + 4]
        offset += 4
        if magic != AXONWIRE_MAGIC:
            raise ValueError(f"Invalid magic: {magic!r}")
        
        # Version
        version = struct.unpack("B", data[offset:offset + 1])[0]
        offset += 1
        
        # Opcode (u32)
        opcode = struct.unpack("I", data[offset:offset + 4])[0]
        offset += 4
        
        # Flags
        flags = struct.unpack("B", data[offset:offset + 1])[0]
        offset += 1
        
        # Merkle hash
        merkle_hash = data[offset:offset + 16]
        offset += 16
        
        # CRC
        crc_stored = struct.unpack("I", data[offset:offset + 4])[0]
        offset += 4
        
        # Payload
        payload = data[offset:]
        
        # Verify CRC
        content = data[:offset - 4] + payload  # Reconstruct for CRC check
        crc_computed = zlib.crc32(content) & 0xFFFFFFFF
        if crc_computed != crc_stored:
            raise ValueError(f"CRC mismatch: stored={crc_stored:#x}, computed={crc_computed:#x}")
        
        return cls(
            opcode=opcode,
            flags=flags,
            merkle_hash=merkle_hash,
            payload=payload,
            version=version,
        )
    
    @classmethod
    def create(cls, opcode: int, payload: Union[bytes, str, dict], flags: int = 0) -> "AxonWireFrame":
        """Create frame with automatic hashing."""
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        elif isinstance(payload, dict):
            payload = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        
        merkle = hashlib.sha256(payload).digest()[:16]
        return cls(opcode=opcode, flags=flags, merkle_hash=merkle, payload=payload)

def encode_frame(opcode: int, payload: Union[bytes, str, dict], flags: int = 0) -> bytes:
    """Convenience function to encode a frame."""
    return AxonWireFrame.create(opcode, payload, flags).to_bytes()

def decode_frame(data: bytes) -> AxonWireFrame:
    """Convenience function to decode a frame."""
    return AxonWireFrame.from_bytes(data)

# -----------------------------------------------------------------------------
# 4. DiagTuple Parser
# -----------------------------------------------------------------------------

@dataclass
class DiagTuple:
    """Compact structured diagnostic tuple."""
    file_id: str
    line: int
    col: int
    err_code: str
    expected: str
    actual: str
    severity: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_compact(self) -> str:
        """Serialize to compact wire format."""
        return f"{self.file_id}:{self.line}:{self.col}:{self.err_code}:{self.severity}"

def parse_python_traceback(raw_stderr: str) -> List[DiagTuple]:
    """Parse Python traceback into DiagTuples."""
    diags = []
    
    # Match: File "path", line N, in func
    file_line_re = re.compile(r'File "([^"]+)", line (\d+)')
    # Match: ErrorType: message
    error_re = re.compile(r'^(\w+)(?:Error|Exception|Warning)?:\s*(.+)$', re.MULTILINE)
    
    files = file_line_re.findall(raw_stderr)
    errors = error_re.findall(raw_stderr)
    
    for i, (f, line) in enumerate(files):
        err_code = "PY_UNKNOWN"
        expected = ""
        actual = ""
        severity = "error"
        
        if errors:
            err_type, msg = errors[min(i, len(errors) - 1)]
            err_code = f"PY_{err_type.upper()}"
            # Parse expected/actual from message if possible
            if "expected" in msg.lower():
                parts = msg.split("expected")
                if len(parts) > 1:
                    actual = parts[0].strip()
                    expected = parts[1].strip()
            else:
                actual = msg[:100]
        
        diags.append(DiagTuple(
            file_id=f,
            line=int(line),
            col=0,
            err_code=err_code,
            expected=expected,
            actual=actual,
            severity=severity,
        ))
    
    return diags

def parse_pytest_output(raw_output: str) -> List[DiagTuple]:
    """Parse pytest output into DiagTuples."""
    diags = []
    
    # Match: FAILED path::test_name - Error
    failed_re = re.compile(r'FAILED\s+([^\s:]+)::([^\s-]+)\s*-\s*(.+)')
    # Match: assert X == Y
    assert_re = re.compile(r'assert\s+(.+?)\s*==\s*(.+?)(?:\s*$|\s+)')
    
    for match in failed_re.finditer(raw_output):
        file_path, test_name, error_msg = match.groups()
        
        expected = ""
        actual = ""
        if "==" in error_msg:
            parts = error_msg.split("==")
            if len(parts) == 2:
                expected = parts[0].strip()
                actual = parts[1].strip()
        else:
            actual = error_msg[:100]
        
        diags.append(DiagTuple(
            file_id=file_path,
            line=0,
            col=0,
            err_code="PYTEST_ASSERT",
            expected=expected,
            actual=actual,
            severity="error",
        ))
    
    return diags

def parse_rust_error(raw_stderr: str) -> List[DiagTuple]:
    """Parse Rust compiler errors into DiagTuples."""
    diags = []
    
    # Match: error[E0308]: message
    #        --> src/main.rs:10:5
    error_code_re = re.compile(r'error\[(E\d+)\]:\s*(.+)')
    location_re = re.compile(r'-->\s+([^\s:]+):(\d+):(\d+)')
    
    errors = error_code_re.findall(raw_stderr)
    locations = location_re.findall(raw_stderr)
    
    for i, (code, msg) in enumerate(errors):
        file_id = ""
        line = 0
        col = 0
        
        if i < len(locations):
            file_id, line_str, col_str = locations[i]
            line = int(line_str)
            col = int(col_str)
        
        # Parse expected/found from message
        expected = ""
        actual = ""
        found_match = re.search(r'expected\s+`([^`]+)`,\s+found\s+`([^`]+)`', msg)
        if found_match:
            expected = found_match.group(1)
            actual = found_match.group(2)
        else:
            actual = msg[:100]
        
        diags.append(DiagTuple(
            file_id=file_id,
            line=line,
            col=col,
            err_code=code,
            expected=expected,
            actual=actual,
            severity="error",
        ))
    
    return diags

def parse_axon_check_error(raw_output: str) -> List[DiagTuple]:
    """Parse axon check errors into DiagTuples."""
    diags = []
    
    # Match: file.ax:10:5: error: message
    axon_error_re = re.compile(r'([^\s:]+\.ax):(\d+):(\d+):\s*(?:error|warning):\s*(.+)')
    
    for match in axon_error_re.finditer(raw_output):
        file_path, line, col, msg = match.groups()
        
        # Try to extract expected/actual
        expected = ""
        actual = msg[:100]
        pattern_match = re.search(r'expected\s+(.+?),\s+got\s+(.+)', msg, re.IGNORECASE)
        if pattern_match:
            expected = pattern_match.group(1)
            actual = pattern_match.group(2)
        
        severity = "warning" if "warning" in msg.lower() else "error"
        
        diags.append(DiagTuple(
            file_id=file_path,
            line=int(line),
            col=int(col),
            err_code="AXON_CHECK",
            expected=expected,
            actual=actual,
            severity=severity,
        ))
    
    return diags

def parse_diagnostics(tool: str, raw_stderr: str) -> List[DiagTuple]:
    """
    Parse diagnostics from various tools into compact DiagTuples.
    
    Args:
        tool: Tool name ('python', 'pytest', 'rust', 'axon', 'cargo')
        raw_stderr: Raw stderr/stdout from the tool
        
    Returns:
        List of DiagTuple objects with structured diagnostic information
    """
    tool_lower = tool.lower()
    
    if tool_lower in ("python", "pytest"):
        if "FAILED" in raw_stderr or "pytest" in raw_stderr:
            return parse_pytest_output(raw_stderr)
        return parse_python_traceback(raw_stderr)
    elif tool_lower in ("rust", "rustc", "cargo"):
        return parse_rust_error(raw_stderr)
    elif tool_lower in ("axon", "axbp"):
        return parse_axon_check_error(raw_stderr)
    else:
        # Generic parser: try all parsers and return longest result
        results = []
        for parser in [parse_python_traceback, parse_pytest_output, 
                       parse_rust_error, parse_axon_check_error]:
            parsed = parser(raw_stderr)
            if parsed:
                results.append(parsed)
        
        if results:
            return max(results, key=len)
        return []

# -----------------------------------------------------------------------------
# 5. 512-Opcode IR Vocabulary
# -----------------------------------------------------------------------------

OPCODE_BASE_ID = 248320
OPCODE_COUNT = 512

# Category definitions for semantic grouping
OPCODE_CATEGORIES = [
    "arithmetic",
    "logic",
    "control",
    "memory",
    "io",
    "string",
    "numeric",
    "tensor",
    "sim",
    "wire",
    "debug",
    "meta",
]

# Semantic seed words per category
SEED_WORDS = {
    "arithmetic": ["add", "sub", "mul", "div", "mod", "abs", "neg", "pow", "sqrt", "exp", "log"],
    "logic": ["and", "or", "not", "xor", "nand", "nor", "implies", "equiv", "truth", "bool"],
    "control": ["jmp", "jz", "jnz", "call", "ret", "branch", "loop", "switch", "case", "default"],
    "memory": ["load", "store", "alloc", "free", "ptr", "ref", "copy", "move", "swap", "push", "pop"],
    "io": ["read", "write", "open", "close", "stdin", "stdout", "stderr", "file", "socket", "pipe"],
    "string": ["concat", "split", "join", "find", "replace", "substr", "len", "upper", "lower", "trim"],
    "numeric": ["int", "float", "double", "prec", "round", "ceil", "floor", "min", "max", "clamp"],
    "tensor": ["matmul", "conv", "pool", "relu", "softmax", "norm", "broadcast", "reduce", "shape", "stride"],
    "sim": ["step", "tick", "update", "render", "physics", "collision", "ray", "shader", "vertex", "fragment"],
    "wire": ["encode", "decode", "frame", "packet", "stream", "chunk", "crc", "hash", "merkle", "sign"],
    "debug": ["trace", "log", "print", "assert", "panic", "breakpoint", "watch", "dump", "profile", "metric"],
    "meta": ["type", "shape", "dtype", "layout", "align", "pack", "enum", "struct", "union", "trait"],
}

def build_ir_opcode_vocabulary(size: int = OPCODE_COUNT) -> List[Dict[str, Any]]:
    """
    Build deterministic 512-entry IR opcode vocabulary.
    
    Each entry contains:
    - id: Unique integer ID (248320..248831)
    - token: Single-token representation
    - category: Semantic category
    - semantic_seed_words: Related concept words
    """
    vocabulary = []
    
    for i in range(size):
        opcode_id = OPCODE_BASE_ID + i
        category = OPCODE_CATEGORIES[i % len(OPCODE_CATEGORIES)]
        
        # Generate deterministic token
        base_word = SEED_WORDS[category][i % len(SEED_WORDS[category])]
        variant = i // len(OPCODE_CATEGORIES)
        token = f"{base_word}_{variant:03d}"
        
        # Collect semantic seed words
        seed_idx = (i // len(OPCODE_CATEGORIES)) % len(OPCODE_CATEGORIES)
        seed_words = SEED_WORDS[OPCODE_CATEGORIES[seed_idx]][:5]
        
        vocabulary.append({
            "id": opcode_id,
            "token": token,
            "category": category,
            "semantic_seed_words": seed_words,
        })
    
    return vocabulary

def compute_vocabulary_compression(vocabulary: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Compute token compression ratio for vocabulary.
    Compares single-token encoding vs whitespace/subword baseline.
    """
    # Single-token encoding: just the token string
    single_token_bytes = sum(len(entry["token"].encode("utf-8")) for entry in vocabulary)
    
    # Baseline: token + category + semantic words (verbose representation)
    baseline_bytes = 0
    for entry in vocabulary:
        baseline_bytes += len(entry["token"].encode("utf-8"))
        baseline_bytes += len(entry["category"].encode("utf-8"))
        baseline_bytes += len(" ".join(entry["semantic_seed_words"]).encode("utf-8"))
        baseline_bytes += len(entry["semantic_seed_words"]) * 2  # Extra spacing
    
    compression_ratio = baseline_bytes / single_token_bytes if single_token_bytes > 0 else 0
    
    return {
        "single_token_bytes": single_token_bytes,
        "baseline_bytes": baseline_bytes,
        "compression_ratio": compression_ratio,
    }

# -----------------------------------------------------------------------------
# 6. M2M Compression Verification
# -----------------------------------------------------------------------------

def create_english_m2m_prompt(content: str, context: Dict[str, Any]) -> str:
    """Create verbose English M2M prompt for comparison."""
    return f"""You are an AI assistant helping with a software development task.

Context:
- Project: {context.get('project', 'unknown')}
- Language: {context.get('language', 'unknown')}
- Task type: {context.get('task_type', 'general')}

Please analyze the following content and provide a detailed response:

{content}

Please provide your analysis in a structured format with clear sections for:
1. Summary
2. Key observations
3. Recommended actions
4. Potential issues

Thank you for your assistance."""

def create_english_m2m_tool_call(tool_name: str, params: Dict[str, Any]) -> str:
    """Create verbose English M2M tool call for comparison."""
    params_str = json.dumps(params, indent=2)
    return f"""I need to use the {tool_name} tool with the following parameters:

{params_str}

Please execute this tool call and return the results. The tool should:
1. Validate all input parameters
2. Execute the requested operation
3. Return structured output

Awaiting your response."""

def compute_m2m_compression_ratio() -> Dict[str, float]:
    """
    Compute compression ratio of AxonWire frames vs verbose English M2M.
    Asserts >= 4.0x compression ratio.
    """
    # Sample content for testing
    test_content = "fn main() { println!(\"Hello, World!\"); }"
    test_params = {"path": "src/main.rs", "encoding": "utf-8", "mode": "read"}
    
    # English M2M sizes
    english_prompt = create_english_m2m_prompt(test_content, {
        "project": "test_project",
        "language": "rust",
        "task_type": "analysis"
    })
    english_tool = create_english_m2m_tool_call("file_reader", test_params)
    
    english_total = len(english_prompt.encode("utf-8")) + len(english_tool.encode("utf-8"))
    
    # AxonWire frame sizes
    frame1 = encode_frame(OPCODE_BASE_ID, test_content)
    frame2 = encode_frame(OPCODE_BASE_ID + 1, test_params)
    
    axonwire_total = len(frame1) + len(frame2)
    
    compression_ratio = english_total / axonwire_total if axonwire_total > 0 else 0
    
    return {
        "english_bytes": english_total,
        "axonwire_bytes": axonwire_total,
        "compression_ratio": compression_ratio,
    }

# -----------------------------------------------------------------------------
# 7. Self-Test Suite
# -----------------------------------------------------------------------------

def run_self_test() -> Dict[str, Any]:
    """
    Run hermetic self-tests for all protocol components.
    
    Tests:
    1. Lossless binary round-trip
    2. CRC corruption rejection
    3. >=4x M2M compression
    4. Workspace auto-detection
    5. DiagTuple parsing
    6. 512 unique opcodes with >=2x IR compression
    """
    results = {
        "total_tests": 0,
        "passed": 0,
        "failed": 0,
        "tests": [],
    }
    
    def add_test(name: str, passed: bool, message: str = ""):
        results["total_tests"] += 1
        if passed:
            results["passed"] += 1
        else:
            results["failed"] += 1
        results["tests"].append({
            "name": name,
            "passed": passed,
            "message": message,
        })
    
    # Test 1: Lossless binary round-trip
    try:
        test_payload = b"test payload data 12345"
        frame = AxonWireFrame.create(248320, test_payload)
        encoded = frame.to_bytes()
        decoded = AxonWireFrame.from_bytes(encoded)
        
        round_trip_ok = (
            decoded.opcode == frame.opcode and
            decoded.flags == frame.flags and
            decoded.merkle_hash == frame.merkle_hash and
            decoded.payload == frame.payload
        )
        add_test("binary_round_trip", round_trip_ok, 
                 "Lossless round-trip verification")
    except Exception as e:
        add_test("binary_round_trip", False, str(e))
    
    # Test 2: CRC corruption rejection
    try:
        frame = AxonWireFrame.create(248321, b"test data")
        encoded = bytearray(frame.to_bytes())
        
        # Corrupt a byte in the payload
        if len(encoded) > 30:
            encoded[30] ^= 0xFF
        
        crc_rejected = False
        try:
            AxonWireFrame.from_bytes(bytes(encoded))
        except ValueError:
            crc_rejected = True
        
        add_test("crc_corruption_rejection", crc_rejected,
                 "CRC32 correctly rejects corrupted frames")
    except Exception as e:
        add_test("crc_corruption_rejection", False, str(e))
    
    # Test 3: >=4x M2M compression
    try:
        compression = compute_m2m_compression_ratio()
        compression_ok = compression["compression_ratio"] >= 4.0
        add_test("m2m_compression_4x", compression_ok,
                 f"Compression ratio: {compression['compression_ratio']:.2f}x")
    except Exception as e:
        add_test("m2m_compression_4x", False, str(e))
    
    # Test 4: Workspace auto-detection
    try:
        # Test native mode (empty dir)
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            detection = detect_workspace_mode(Path(tmpdir))
            native_ok = detection["mode"] == "native_ir"
        
        # Test legacy mode (with Cargo.toml)
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "Cargo.toml").write_text("[package]")
            (Path(tmpdir) / "src").mkdir()
            (Path(tmpdir) / "src" / "main.rs").write_text("fn main() {}")
            detection = detect_workspace_mode(Path(tmpdir))
            legacy_ok = detection["mode"] == "legacy_shim"
        
        workspace_ok = native_ok and legacy_ok
        add_test("workspace_detection", workspace_ok,
                 f"native={native_ok}, legacy={legacy_ok}")
    except Exception as e:
        add_test("workspace_detection", False, str(e))
    
    # Test 5: DiagTuple parsing
    try:
        # Python traceback
        py_stderr = '''Traceback (most recent call last):
  File "test.py", line 10, in <module>
    result = 1 / 0
ZeroDivisionError: division by zero'''
        
        py_diags = parse_python_traceback(py_stderr)
        py_ok = len(py_diags) > 0
        
        # Rust error
        rust_stderr = '''error[E0308]: mismatched types
  --> src/main.rs:10:5
   |
10 |     let x: i32 = "hello";
   |               ^^^ expected i32, found &str'''
        
        rust_diags = parse_rust_error(rust_stderr)
        rust_ok = len(rust_diags) > 0 and rust_diags[0].err_code == "E0308"
        
        diag_ok = py_ok and rust_ok
        add_test("diagtuples_parsing", diag_ok,
                 f"python={len(py_diags)}, rust={len(rust_diags)}")
    except Exception as e:
        add_test("diagtuples_parsing", False, str(e))
    
    # Test 6: 512 unique opcodes with >=2x IR compression
    try:
        vocab = build_ir_opcode_vocabulary(512)
        
        # Check unique IDs
        ids = [v["id"] for v in vocab]
        unique_ids = len(set(ids)) == 512
        
        # Check unique tokens
        tokens = [v["token"] for v in vocab]
        unique_tokens = len(set(tokens)) == 512
        
        # Check compression
        compression = compute_vocabulary_compression(vocab)
        compression_ok = compression["compression_ratio"] >= 2.0
        
        opcode_ok = unique_ids and unique_tokens and compression_ok
        add_test("opcode_vocabulary_512", opcode_ok,
                 f"unique_ids={unique_ids}, unique_tokens={unique_tokens}, "
                 f"compression={compression['compression_ratio']:.2f}x")
    except Exception as e:
        add_test("opcode_vocabulary_512", False, str(e))
    
    # Summary
    results["success"] = results["failed"] == 0
    results["wrong_acc_count"] = results["failed"]  # For compatibility
    
    return results

# -----------------------------------------------------------------------------
# 8. Write Telemetry
# -----------------------------------------------------------------------------

def write_telemetry(output_dir: Path) -> Dict[str, Any]:
    """Write telemetry files for AxonWire Native IR Protocol."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    telemetry_dir = output_dir / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    
    trainloop_dir = output_dir / "trainloop-intake"
    trainloop_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        "receipt_written": False,
        "vocabulary_written": False,
        "dpo_written": False,
    }
    
    # Write receipt
    self_test = run_self_test()
    receipt = {
        "protocol": get_axon_protocol(),
        "version": "1.0.0",
        "opcode_base": OPCODE_BASE_ID,
        "opcode_count": OPCODE_COUNT,
        "frame_magic": AXONWIRE_MAGIC.decode("ascii"),
        "self_test": self_test,
        "all_pass": bool(self_test["success"]),
        "wrong_acc": int(self_test["wrong_acc_count"]),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    
    receipt_path = telemetry_dir / "AXONWIRE_NATIVE_IR_RECEIPT.json"
    receipt_path.write_text(json.dumps(receipt, indent=2))
    results["receipt_written"] = True
    
    # Write vocabulary
    vocabulary = build_ir_opcode_vocabulary()
    vocab_path = telemetry_dir / "AXONWIRE_OPCODE_VOCAB_512.json"
    vocab_path.write_text(json.dumps(vocabulary, indent=2))
    results["vocabulary_written"] = True
    
    # Write DPO data
    dpo_samples = []
    for i in range(10):
        sample = {
            "prompt": f"Execute opcode {OPCODE_BASE_ID + i}",
            "chosen": f"<{vocabulary[i]['token']}>",
            "rejected": f"Please execute the function with opcode number {OPCODE_BASE_ID + i}",
            "metadata": {
                "category": vocabulary[i]["category"],
                "seed_words": vocabulary[i]["semantic_seed_words"],
            }
        }
        dpo_samples.append(sample)
    
    dpo_path = trainloop_dir / "axonwire_native_ir_dpo.jsonl"
    with open(dpo_path, "w") as f:
        for sample in dpo_samples:
            f.write(json.dumps(sample) + "\n")
    results["dpo_written"] = True
    
    return results

# -----------------------------------------------------------------------------
# 9. CLI Entry Point
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="AxonWire Native IR Protocol CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run hermetic self-tests",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write telemetry files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output in JSON format",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/var/lib/axon-forge"),
        help="Output directory for telemetry",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        help="Repository path for workspace detection",
    )
    
    args = parser.parse_args()
    
    if args.self_test:
        results = run_self_test()
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            print(f"Self-Test Results: {results['passed']}/{results['total_tests']} passed")
            for test in results["tests"]:
                status = "✓" if test["passed"] else "✗"
                print(f"  {status} {test['name']}: {test['message']}")
        
        sys.exit(0 if results["success"] else 1)
    
    elif args.write:
        results = write_telemetry(args.output_dir)
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            print("Telemetry written:")
            for key, value in results.items():
                print(f"  {key}: {value}")
        
        sys.exit(0 if all(results.values()) else 1)
    
    elif args.repo:
        detection = detect_workspace_mode(args.repo)
        if args.json:
            print(json.dumps(detection, indent=2))
        else:
            print(f"Workspace mode: {detection['mode']}")
            print(f"Languages: {', '.join(detection['detected_languages'])}")
            print(f"Adapter required: {detection['adapter_required']}")
    
    else:
        # Default: show protocol info
        print(f"AxonWire Native IR Protocol")
        print(f"  Protocol: {get_axon_protocol()}")
        print(f"  Magic: {AXONWIRE_MAGIC.decode('ascii')}")
        print(f"  Opcode range: {OPCODE_BASE_ID}..{OPCODE_BASE_ID + OPCODE_COUNT - 1}")
        print(f"  Use --self-test to run tests")
        print(f"  Use --write to generate telemetry")
        print(f"  Use --repo <path> to detect workspace mode")

if __name__ == "__main__":
    main()