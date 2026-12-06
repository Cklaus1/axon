#!/usr/bin/env python3
"""
live_failure_to_rlvr_harvester.py

Scans live telemetry files for real production coding failures, filters out
contaminated tokens, deduplicates by SHA-256, and writes actionable rolling
hard-eval / GRPO task specs.

Outputs:
  - /var/lib/axon-forge/telemetry/live_failure_rlvr_tasks.jsonl (JSONL tasks)
  - /var/lib/axon-forge/telemetry/LIVE_FAILURE_HARVEST.md (summary report)

CLI:
  --self-test   Run hermetic tempfile unittest
  --write       Scan live telemetry and write outputs
  --json        Output JSON summary to stdout instead of files
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
OUTPUT_TASKS_FILE = TELEMETRY_DIR / "live_failure_rlvr_tasks.jsonl"
OUTPUT_SUMMARY_FILE = TELEMETRY_DIR / "LIVE_FAILURE_HARVEST.md"

# Contamination markers to filter out
CONTAMINATION_MARKERS = {"08-delegation-forced", "holdout-b", "split-c"}

# Telemetry files to scan
TELEMETRY_FILES = {
    "truncation_anatomy.jsonl": ("truncation", ["max_tokens", "finish_reason"]),
    "request_outcome_links.jsonl": ("outcome", ["outcome", "test_exit_code", "turn_id"]),
    "mined_fix_patterns.jsonl": ("fix_pattern", ["diag_code", "error_signature"]),
}

# Thresholds for failure detection
MAX_TOKENS_THRESHOLD = 192  # Typical truncation threshold
MIN_TURNS_FOR_LOOP = 15     # >15-turn loop guard


def compute_sha256(data: dict) -> str:
    """Compute SHA-256 hash of normalized JSON data."""
    normalized = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def is_contaminated(entry: dict) -> bool:
    """Check if entry contains contamination markers."""
    # Check common fields for contamination markers
    check_fields = ["source", "session_id", "dedup_key", "request_id"]
    for field in check_fields:
        value = entry.get(field, "")
        if isinstance(value, str):
            for marker in CONTAMINATION_MARKERS:
                if marker in value.lower():
                    return True
    # Check all string values recursively
    def check_value(v: Any) -> bool:
        if isinstance(v, str):
            return any(marker in v.lower() for marker in CONTAMINATION_MARKERS)
        elif isinstance(v, dict):
            return any(check_value(val) for val in v.values())
        elif isinstance(v, list):
            return any(check_value(item) for item in v)
        return False
    
    return check_value(entry)


def extract_failure_info(entry: dict, source_type: str) -> dict | None:
    """Extract failure information from telemetry entry."""
    if source_type == "truncation":
        max_tokens = entry.get("max_tokens", 0)
        finish_reason = entry.get("finish_reason", "")
        
        # Detect truncation (max_tokens hit and length finish reason)
        if max_tokens >= MAX_TOKENS_THRESHOLD and finish_reason == "length":
            return {
                "failure_type": "max_tokens_truncation",
                "max_tokens": max_tokens,
                "completion_tokens": entry.get("completion_tokens", 0),
                "prompt_tokens": entry.get("prompt_tokens", 0),
                "model": entry.get("model", "unknown"),
                "root_cause": entry.get("root_cause", "unknown"),
                "request_id": entry.get("request_id", ""),
                "loop_guard_triggered": entry.get("loop_guard_triggered", False),
            }
    
    elif source_type == "outcome":
        outcome = entry.get("outcome", "")
        test_exit_code = entry.get("test_exit_code")
        turn_id = entry.get("turn_id", "0")
        
        # Detect failed outcomes or >15-turn loops with 0 edits
        is_failed = outcome in ("verified_fail", "timeout", "crash", "assertion_error")
        is_long_loop = int(turn_id.split(":")[-1]) >= MIN_TURNS_FOR_LOOP if ":" in turn_id else False
        
        if is_failed or (is_long_loop and test_exit_code != 0):
            return {
                "failure_type": "coding_outcome_failure",
                "outcome": outcome,
                "test_exit_code": test_exit_code,
                "turn_id": turn_id,
                "session_id": entry.get("session_id", ""),
                "model": entry.get("model", "unknown"),
                "diag_name": entry.get("diag_name", "unknown"),
                "files_touched": entry.get("files_touched", []),
            }
    
    elif source_type == "fix_pattern":
        diag_code = entry.get("diag_code", 0)
        error_signature = entry.get("error_signature")
        
        # Detect non-clean patterns (diag_code != 0 indicates issues)
        if diag_code != 0 and error_signature:
            return {
                "failure_type": "fix_pattern_issue",
                "diag_code": diag_code,
                "diag_name": entry.get("diag_name", "unknown"),
                "error_signature": error_signature,
                "fix_pattern_summary": entry.get("fix_pattern_summary", ""),
                "verified_count": entry.get("verified_count", 0),
                "unique_sessions": entry.get("unique_sessions", 0),
            }
    
    return None


def scan_telemetry_files() -> list[dict]:
    """Scan all telemetry files and collect failure entries."""
    failures = []
    
    for filename, (source_type, check_fields) in TELEMETRY_FILES.items():
        filepath = TELEMETRY_DIR / filename
        if not filepath.exists():
            print(f"Warning: {filepath} not found, skipping", file=sys.stderr)
            continue
        
        try:
            with open(filepath, "r") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"Warning: Invalid JSON at {filename}:{line_num}: {e}", file=sys.stderr)
                        continue
                    
                    # Skip contaminated entries
                    if is_contaminated(entry):
                        continue
                    
                    # Extract failure info
                    failure_info = extract_failure_info(entry, source_type)
                    if failure_info:
                        failure_info["_source_file"] = filename
                        failure_info["_line_num"] = line_num
                        failures.append(failure_info)
        
        except IOError as e:
            print(f"Error reading {filepath}: {e}", file=sys.stderr)
    
    return failures


def deduplicate_failures(failures: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Deduplicate failures by SHA-256 hash."""
    seen_hashes = {}
    deduplicated = []
    duplicates_removed = 0
    
    for failure in failures:
        # Create a canonical key from failure fields
        key_data = {k: v for k, v in failure.items() if not k.startswith("_")}
        sha = compute_sha256(key_data)
        
        if sha not in seen_hashes:
            seen_hashes[sha] = len(deduplicated)
            failure["_sha256"] = sha
            deduplicated.append(failure)
        else:
            duplicates_removed += 1
    
    return deduplicated, {"total_failures": len(failures), "unique_failures": len(deduplicated), "duplicates_removed": duplicates_removed}


def generate_rlvr_task_spec(failure: dict) -> dict:
    """Generate a GRPO/RLVR task specification from failure data."""
    base = {
        "task_id": f"fail-{failure.get('_sha256', 'unknown')[:16]}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_file": failure.get("_source_file", "unknown"),
        "priority": "high" if failure.get("failure_type") == "max_tokens_truncation" else "medium",
    }
    
    if failure["failure_type"] == "max_tokens_truncation":
        base.update({
            "task_type": "rlvr_truncation_fix",
            "description": f"Handle truncation at {failure['max_tokens']} tokens for {failure.get('model', 'unknown')}",
            "signal": {
                "type": "truncation_anatomy",
                "max_tokens_hit": failure["max_tokens"],
                "root_cause": failure.get("root_cause"),
                "loop_guard_triggered": failure.get("loop_guard_triggered"),
            },
            "target_metrics": ["completion_rate", "avg_tokens_used", "truncation_rate"],
        })
    
    elif failure["failure_type"] == "coding_outcome_failure":
        base.update({
            "task_type": "rlvr_coding_fix",
            "description": f"Fix {failure['outcome']} outcome in session {failure.get('session_id', 'unknown')}",
            "signal": {
                "type": "request_outcome_link",
                "outcome": failure["outcome"],
                "test_exit_code": failure.get("test_exit_code"),
                "turn_id": failure.get("turn_id"),
                "diag_name": failure.get("diag_name"),
            },
            "target_metrics": ["success_rate", "edit_success_rate", "avg_turns_to_success"],
        })
    
    elif failure["failure_type"] == "fix_pattern_issue":
        base.update({
            "task_type": "rlvr_pattern_fix",
            "description": f"Address {failure['error_signature']} pattern",
            "signal": {
                "type": "mined_fix_pattern",
                "diag_code": failure["diag_code"],
                "error_signature": failure["error_signature"],
                "fix_summary": failure.get("fix_pattern_summary"),
            },
            "target_metrics": ["pattern_resolution_rate", "false_positive_rate"],
        })
    
    return base


def write_outputs(failures: list[dict], dedup_stats: dict[str, int]) -> tuple[int, int]:
    """Write outputs to files and return counts."""
    tasks = []
    for failure in failures:
        task_spec = generate_rlvr_task_spec(failure)
        tasks.append(task_spec)
    
    # Write JSONL tasks file
    with open(OUTPUT_TASKS_FILE, "w") as f:
        for task in tasks:
            f.write(json.dumps(task) + "\n")
    
    # Generate summary report
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    
    failure_types = {}
    for task in tasks:
        ft = task.get("task_type", "unknown")
        failure_types[ft] = failure_types.get(ft, 0) + 1
    
    summary_lines = [
        "# Live Failure Harvest Summary",
        "",
        f"**Generated:** {now}",
        "",
        "## Overview",
        "",
        f"- **Total failures scanned:** {dedup_stats['total_failures']}",
        f"- **Unique failures (after dedup):** {dedup_stats['unique_failures']}",
        f"- **Duplicates removed:** {dedup_stats['duplicates_removed']}",
        f"- **RLVR tasks generated:** {len(tasks)}",
        "",
        "## Failure Types",
        "",
    ]
    
    for ft, count in sorted(failure_types.items(), key=lambda x: -x[1]):
        summary_lines.append(f"- {ft}: {count}")
    
    summary_lines.extend([
        "",
        "## Output Files",
        "",
        f"- **Tasks:** `{OUTPUT_TASKS_FILE}` ({len(tasks)} tasks)",
        f"- **This report:** `{OUTPUT_SUMMARY_FILE}`",
        "",
        "## Notes",
        "",
        "- All entries filtered for contamination markers: `08-delegation-forced`, `holdout-b`, `split-c`",
        "- Deduplication performed via SHA-256 hash of canonical failure signature",
        "- Tasks are prioritized: high (truncation), medium (other failures)",
    ])
    
    with open(OUTPUT_SUMMARY_FILE, "w") as f:
        f.write("\n".join(summary_lines))
    
    return len(tasks), len(failures)


def run_self_test() -> bool:
    """Run hermetic tempfile unittest."""
    print("Running self-test...")
    
    test_passed = True
    
    # Test 1: SHA-256 computation consistency
    test_data = {"key": "value", "number": 42}
    sha1 = compute_sha256(test_data)
    sha2 = compute_sha256(test_data)
    if sha1 != sha2 or len(sha1) != 64:
        print("FAIL: SHA-256 computation inconsistent")
        test_passed = False
    else:
        print("PASS: SHA-256 computation consistent")
    
    # Test 2: Contamination detection
    contaminated_entry = {"source": "08-delegation-forced-test", "data": "test"}
    clean_entry = {"source": "production-live", "data": "test"}
    
    if not is_contaminated(contaminated_entry):
        print("FAIL: Contamination detection missed marker")
        test_passed = False
    else:
        print("PASS: Contamination detection works")
    
    if is_contaminated(clean_entry):
        print("FAIL: Clean entry incorrectly flagged as contaminated")
        test_passed = False
    else:
        print("PASS: Clean entry not flagged")
    
    # Test 3: Truncation detection
    truncation_entry = {
        "max_tokens": 192,
        "finish_reason": "length",
        "completion_tokens": 192,
        "prompt_tokens": 44,
        "model": "test-model",
    }
    result = extract_failure_info(truncation_entry, "truncation")
    if not result or result["failure_type"] != "max_tokens_truncation":
        print("FAIL: Truncation detection failed")
        test_passed = False
    else:
        print("PASS: Truncation detection works")
    
    # Test 4: Outcome failure detection
    outcome_entry = {
        "outcome": "verified_fail",
        "test_exit_code": 1,
        "turn_id": "0:5",
        "session_id": "test-session",
        "model": "test-model",
    }
    result = extract_failure_info(outcome_entry, "outcome")
    if not result or result["failure_type"] != "coding_outcome_failure":
        print("FAIL: Outcome failure detection failed")
        test_passed = False
    else:
        print("PASS: Outcome failure detection works")
    
    # Test 5: RLVR task generation
    task = generate_rlvr_task_spec({
        "_sha256": "abc123",
        "_source_file": "test.jsonl",
        "failure_type": "max_tokens_truncation",
        "max_tokens": 192,
        "model": "test-model",
    })
    if task["task_type"] != "rlvr_truncation_fix" or not task["task_id"].startswith("fail-"):
        print("FAIL: RLVR task generation failed")
        test_passed = False
    else:
        print("PASS: RLVR task generation works")
    
    # Test 6: File write in temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test_tasks.jsonl"
        test_data = [{"task_id": "test-1", "data": "value"}]
        
        with open(test_file, "w") as f:
            for item in test_data:
                f.write(json.dumps(item) + "\n")
        
        if not test_file.exists():
            print("FAIL: File write failed")
            test_passed = False
        else:
            with open(test_file, "r") as f:
                lines = f.readlines()
            if len(lines) != 1 or json.loads(lines[0])["task_id"] != "test-1":
                print("FAIL: File content incorrect")
                test_passed = False
            else:
                print("PASS: File write/read works")
    
    # Test 7: Deduplication
    failures = [
        {"key": "a", "value": 1},
        {"key": "a", "value": 1},  # duplicate
        {"key": "b", "value": 2},
    ]
    deduped, stats = deduplicate_failures(failures)
    if len(deduped) != 2 or stats["duplicates_removed"] != 1:
        print("FAIL: Deduplication failed")
        test_passed = False
    else:
        print("PASS: Deduplication works")
    
    # Test 8: Contamination markers all detected
    for marker in CONTAMINATION_MARKERS:
        entry = {"source": f"test-{marker}-data"}
        if not is_contaminated(entry):
            print(f"FAIL: Contamination marker '{marker}' not detected")
            test_passed = False
    
    if test_passed:
        print("\nAll self-tests passed!")
    else:
        print("\nSome self-tests failed!")
    
    return test_passed


def main():
    parser = argparse.ArgumentParser(
        description="Scan live telemetry for production coding failures and generate RLVR tasks"
    )
    parser.add_argument("--self-test", action="store_true", help="Run hermetic unittest")
    parser.add_argument("--write", action="store_true", help="Scan telemetry and write outputs")
    parser.add_argument("--json", action="store_true", help="Output JSON summary to stdout")
    
    args = parser.parse_args()
    
    if args.self_test:
        success = run_self_test()
        sys.exit(0 if success else 1)
    
    if not (args.write or args.json):
        parser.print_help()
        sys.exit(1)
    
    # Scan and process telemetry
    print("Scanning telemetry files...")
    failures = scan_telemetry_files()
    print(f"Found {len(failures)} raw failure entries")
    
    # Deduplicate
    deduped, stats = deduplicate_failures(failures)
    print(f"After deduplication: {stats['unique_failures']} unique failures ({stats['duplicates_removed']} duplicates removed)")
    
    if args.json:
        output = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "statistics": stats,
            "tasks_count": len(deduped),
            "tasks": [generate_rlvr_task_spec(f) for f in deduped],
        }
        print(json.dumps(output, indent=2))
    else:
        tasks_written, total_processed = write_outputs(deduped, stats)
        print(f"Written {tasks_written} RLVR tasks to {OUTPUT_TASKS_FILE}")
        print(f"Summary written to {OUTPUT_SUMMARY_FILE}")


if __name__ == "__main__":
    main()
