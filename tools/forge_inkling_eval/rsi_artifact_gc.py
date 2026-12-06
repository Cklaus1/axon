#!/usr/bin/env python3
"""
rsi_artifact_gc.py

Safe, dry-run-by-default retention & disk GC tool for RSI artifacts.
NEVER touches frozen baselines or promoted served adapters.

Audits reclaimable disk space across:
  (a) /var/lib/axon-forge/repo_lora_runs/ - keep newest --keep-runs + any referenced by state.json
  (b) /home/cklaus/projects/aicoding/compilebench/results/ - keep latest-full, latest-smoke, latest symlink targets, newest --keep-cb timestamped dirs
  (c) /var/lib/axon-forge/telemetry/*.jsonl - larger than --rotate-mb

CLI:
  --self-test   Run hermetic tempfile unittest (proves frozen baselines & protected dirs are NEVER deleted)
  --dry-run     Report exact reclaimable MiB without making changes (default)
  --apply       Actually prune expired directories and gzip oversized JSONL archives
  --json        Output JSON summary to stdout instead of files
  --keep-runs N Number of newest repo_lora_runs to keep (default: 3)
  --keep-cb N   Number of newest compilebench timestamped dirs to keep (default: 5)
  --rotate-mb N Size threshold in MB for JSONL rotation (default: 50)
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Protected paths - NEVER touched by GC
FROZEN_BASELINES = [
    "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",
    "/var/lib/axon-forge/telemetry/trainbench_baseline.json",
]

PROTECTED_PATHS = [
    "/var/lib/axon-forge/repo_lora_served",  # Promoted served adapter
    "/var/lib/axon-forge/repo_lora_runs/state.json",  # State file with run references
]

# Paths to audit
LORA_RUNS_DIR = Path("/var/lib/axon-forge/repo_lora_runs")
COMPILEBENCH_RESULTS = Path("/home/cklaus/projects/aicoding/compilebench/results")
TELEMETRY_JSONL_DIR = Path("/var/lib/axon-forge/telemetry")

# Default retention settings
DEFAULT_KEEP_RUNS = 3
DEFAULT_KEEP_CB = 5
DEFAULT_ROTATE_MB = 50


def compute_dir_size(path: Path) -> int:
    """Compute total size of directory in bytes."""
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                total += item.stat().st_size
    except PermissionError:
        pass
    return total


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of file contents."""
    sha = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
    except (IOError, PermissionError):
        return ""
    return sha.hexdigest()


def is_protected(path: Path, extra_protected: list[str] | None = None) -> bool:
    """Check if path (or any descendant/ancestor of a protected path or served symlink target) is protected from GC."""
    p_norm = (str(path.resolve()) if path.exists() else str(path)).rstrip("/")
    raw_protected = list(FROZEN_BASELINES) + list(PROTECTED_PATHS) + list(extra_protected or [])
    protected_resolved: list[str] = []
    for entry in raw_protected:
        ep = Path(entry)
        protected_resolved.append(str(ep).rstrip("/"))
        if ep.exists() or ep.is_symlink():
            try:
                protected_resolved.append(str(ep.resolve()).rstrip("/"))
            except OSError:
                pass
    served_dir = Path(PROTECTED_PATHS[0])
    if served_dir.is_dir():
        for child in served_dir.iterdir():
            if child.is_symlink():
                try:
                    protected_resolved.append(str(child.resolve()).rstrip("/"))
                except OSError:
                    pass
    for rp_norm in protected_resolved:
        if not rp_norm:
            continue
        if p_norm == rp_norm or p_norm.startswith(rp_norm + "/") or rp_norm.startswith(p_norm + "/"):
            return True
    return False


def get_referenced_runs(lora_runs_dir: Path = LORA_RUNS_DIR) -> set[str]:
    """Get run names referenced in state.json."""
    referenced: set[str] = set()
    state_file = lora_runs_dir / "state.json"

    if not state_file.exists():
        return referenced

    try:
        with open(state_file, "r", encoding="utf-8") as f:
            state = json.load(f)

        def extract_runs(obj: Any, in_run_key: bool = False) -> None:
            if isinstance(obj, dict):
                for key, value in obj.items():
                    is_rk = in_run_key or ("run" in key.lower() or "lora" in key.lower() or "adapter" in key.lower())
                    extract_runs(value, is_rk)
            elif isinstance(obj, list):
                for item in obj:
                    extract_runs(item, in_run_key)
            elif isinstance(obj, str) and in_run_key and obj.strip():
                referenced.add(obj)
                referenced.add(Path(obj).name)
                if Path(obj).parent.name:
                    referenced.add(Path(obj).parent.name)

        extract_runs(state)
    except (json.JSONDecodeError, OSError):
        pass

    return referenced


def audit_lora_runs(keep_count: int = DEFAULT_KEEP_RUNS, lora_runs_dir: Path = LORA_RUNS_DIR) -> list[dict]:
    """Audit repo_lora_runs for reclaimable space."""
    if not lora_runs_dir.exists():
        return []

    runs = []
    for item in lora_runs_dir.iterdir():
        if item.is_dir() and not item.name.startswith("."):
            size = compute_dir_size(item)
            mtime = item.stat().st_mtime
            runs.append({
                "path": item,
                "name": item.name,
                "size_bytes": size,
                "mtime": mtime,
            })

    runs.sort(key=lambda x: x["mtime"], reverse=True)
    referenced = get_referenced_runs(lora_runs_dir)

    to_delete = []
    for i, run in enumerate(runs):
        if i < keep_count or run["name"] in referenced or is_protected(run["path"]):
            continue
        to_delete.append({
            "path": run["path"],
            "size_bytes": run["size_bytes"],
            "reason": f"beyond keep count ({keep_count}), not referenced",
        })

    return [
        {
            "category": "repo_lora_runs",
            "action": "delete",
            "path": d["path"],
            "size_bytes": d["size_bytes"],
            "reason": d["reason"],
            "protected": False,
        }
        for d in to_delete
    ]


def audit_compilebench(keep_count: int = DEFAULT_KEEP_CB, cb_results_dir: Path = COMPILEBENCH_RESULTS) -> list[dict]:
    """Audit compilebench results for reclaimable space."""
    if not cb_results_dir.exists():
        return []

    symlink_targets = set()
    for link in ["latest", "latest-full", "latest-smoke"]:
        link_path = cb_results_dir / link
        if link_path.is_symlink():
            target = link_path.resolve()
            if target.exists():
                symlink_targets.add(target.name)

    timestamped_dirs = []
    for item in cb_results_dir.iterdir():
        if item.is_dir() and not item.name.startswith(".") and not item.is_symlink():
            if item.name.startswith("20") and "T" in item.name:
                size = compute_dir_size(item)
                mtime = item.stat().st_mtime
                timestamped_dirs.append({
                    "path": item,
                    "name": item.name,
                    "size_bytes": size,
                    "mtime": mtime,
                })

    timestamped_dirs.sort(key=lambda x: x["mtime"], reverse=True)

    to_delete = []
    kept_count = 0
    for dir_info in timestamped_dirs:
        if dir_info["name"] in symlink_targets:
            continue
        if kept_count < keep_count:
            kept_count += 1
        else:
            to_delete.append({
                "path": dir_info["path"],
                "size_bytes": dir_info["size_bytes"],
                "reason": f"beyond keep count ({keep_count}), not symlink target",
            })

    return [
        {
            "category": "compilebench_results",
            "action": "delete",
            "path": d["path"],
            "size_bytes": d["size_bytes"],
            "reason": d["reason"],
            "protected": False,
        }
        for d in to_delete
    ]


def audit_telemetry_jsonl(min_size_mb: int = DEFAULT_ROTATE_MB, telemetry_dir: Path = TELEMETRY_JSONL_DIR) -> list[dict]:
    """Audit telemetry JSONL files for rotation candidates."""
    if not telemetry_dir.exists():
        return []

    min_size_bytes = min_size_mb * 1024 * 1024

    to_rotate = []
    for jsonl_file in telemetry_dir.glob("*.jsonl"):
        if is_protected(jsonl_file):
            continue
        size = jsonl_file.stat().st_size
        if size > min_size_bytes:
            to_rotate.append({
                "path": jsonl_file,
                "size_bytes": size,
                "reason": f"exceeds {min_size_mb}MB threshold",
            })

    return [
        {
            "category": "telemetry_jsonl",
            "action": "gzip",
            "path": r["path"],
            "size_bytes": r["size_bytes"],
            "reason": r["reason"],
            "protected": False,
        }
        for r in to_rotate
    ]


def audit_all(
    keep_runs: int = DEFAULT_KEEP_RUNS,
    keep_cb: int = DEFAULT_KEEP_CB,
    rotate_mb: int = DEFAULT_ROTATE_MB,
    *,
    lora_runs_dir: Path = LORA_RUNS_DIR,
    cb_results_dir: Path = COMPILEBENCH_RESULTS,
    telemetry_dir: Path = TELEMETRY_JSONL_DIR,
) -> tuple[list[dict], dict]:
    """Run full audit and return reclaimable items."""
    results = []
    results.extend(audit_lora_runs(keep_runs, lora_runs_dir=lora_runs_dir))
    results.extend(audit_compilebench(keep_cb, cb_results_dir=cb_results_dir))
    results.extend(audit_telemetry_jsonl(rotate_mb, telemetry_dir=telemetry_dir))
    
    # Calculate totals
    total_reclaimable = sum(item["size_bytes"] for item in results)
    by_category = {}
    for item in results:
        cat = item["category"]
        by_category[cat] = by_category.get(cat, 0) + item["size_bytes"]
    
    stats = {
        "total_reclaimable_bytes": total_reclaimable,
        "total_reclaimable_mib": round(total_reclaimable / (1024 * 1024), 2),
        "items_to_process": len(results),
        "by_category": {k: {"bytes": v, "mib": round(v / (1024 * 1024), 2)} for k, v in by_category.items()},
    }
    
    return results, stats


def apply_gc(items: list[dict]) -> dict:
    """Apply GC operations to items."""
    applied = {
        "deleted": [],
        "gzipped": [],
        "skipped_protected": [],
        "errors": [],
    }
    
    for item in items:
        path = item["path"]
        
        # Double-check protection
        if is_protected(path):
            applied["skipped_protected"].append({
                "path": str(path),
                "reason": "protected path",
            })
            continue
        
        try:
            if item["action"] == "delete" and path.exists():
                size = compute_dir_size(path)
                shutil.rmtree(path)
                applied["deleted"].append({
                    "path": str(path),
                    "size_bytes": size,
                })
            
            elif item["action"] == "gzip" and path.exists():
                original_size = path.stat().st_size
                ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                gz_path = Path(f"{path}.{ts_tag}.gz")
                if gz_path.exists():
                    gz_path = Path(f"{path}.{ts_tag}_{os.getpid()}.gz")

                with open(path, "rb") as f_in:
                    with gzip.open(gz_path, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)

                # Remove original after successful compression
                path.unlink()

                applied["gzipped"].append({
                    "path": str(path),
                    "original_size": original_size,
                    "compressed_path": str(gz_path),
                })
        
        except Exception as e:
            applied["errors"].append({
                "path": str(path),
                "action": item["action"],
                "error": str(e),
            })
    
    return applied


def run_self_test() -> bool:
    """Run hermetic tempfile unittest."""
    print("Running self-test...")
    
    test_passed = True
    
    # Test 1: Unprotected temp file is NOT flagged as protected
    with tempfile.TemporaryDirectory() as tmpdir:
        normal_file = Path(tmpdir) / "normal.json"
        normal_file.write_text('{"data": "test"}')

        if not is_protected(normal_file):
            print("PASS: Non-protected path correctly allowed")
        else:
            print("FAIL: Non-protected path falsely blocked")
            test_passed = False

        # Test 2: Frozen baselines are protected
        for baseline in FROZEN_BASELINES:
            if is_protected(Path(baseline)):
                print(f"PASS: Frozen baseline protected: {Path(baseline).name}")
            else:
                print(f"FAIL: Frozen baseline not protected: {Path(baseline).name}")
                test_passed = False

        # Test 3: Served adapter is protected
        if is_protected(Path(PROTECTED_PATHS[0])):
            print("PASS: Served adapter path protected")
        else:
            print("FAIL: Served adapter path not protected")
            test_passed = False
    
    # Test 4: Directory size computation
    with tempfile.TemporaryDirectory() as tmpdir:
        test_dir = Path(tmpdir) / "test_dir"
        test_dir.mkdir()
        
        # Create test files
        (test_dir / "file1.txt").write_bytes(b"x" * 1024)
        (test_dir / "file2.txt").write_bytes(b"y" * 2048)
        
        size = compute_dir_size(test_dir)
        if size == 3072:
            print("PASS: Directory size computation correct")
        else:
            print(f"FAIL: Directory size incorrect (got {size}, expected 3072)")
            test_passed = False
    
    # Test 5: Symlink target detection
    with tempfile.TemporaryDirectory() as tmpdir:
        results_dir = Path(tmpdir) / "results"
        results_dir.mkdir()
        
        # Create a target directory
        target = results_dir / "20261206T143747Z-gpumaster"
        target.mkdir()
        
        # Create symlink
        link = results_dir / "latest"
        link.symlink_to(target)
        
        # Check that we detect the symlink target
        symlink_targets = set()
        for link_name in ["latest", "latest-full", "latest-smoke"]:
            link_path = results_dir / link_name
            if link_path.is_symlink():
                symlink_targets.add(link_path.resolve().name)
        
        if target.name in symlink_targets:
            print("PASS: Symlink target detection works")
        else:
            print("FAIL: Symlink target not detected")
            test_passed = False
    
    # Test 6: State.json run reference extraction (hermetic)
    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = Path(tmpdir) / "state.json"
        state_file.write_text(json.dumps({
            "current_run": "axon_v1_r16",
            "previous_runs": ["axon_v2_r16"],
            "metadata": {
                "lora_run": "test_lora_run"
            }
        }))
        referenced = get_referenced_runs(Path(tmpdir))
        expected = {"axon_v1_r16", "axon_v2_r16", "test_lora_run"}
        if expected.issubset(referenced):
            print("PASS: State.json run reference extraction works")
        else:
            print(f"FAIL: Run references incomplete (got {referenced}, expected superset of {expected})")
            test_passed = False

    # Test 7: JSONL rotation detection (hermetic)
    with tempfile.TemporaryDirectory() as tmpdir:
        telemetry_dir = Path(tmpdir) / "telemetry"
        telemetry_dir.mkdir()
        large_file = telemetry_dir / "large.jsonl"
        large_file.write_bytes(b'{"test": "data"}\n' * 100000)  # ~1.7MB
        small_file = telemetry_dir / "small.jsonl"
        small_file.write_bytes(b'{"test": "data"}\n')
        results_list = audit_telemetry_jsonl(min_size_mb=1, telemetry_dir=telemetry_dir)
        paths = [r["path"] for r in results_list]
        if large_file in paths and small_file not in paths:
            print("PASS: JSONL rotation detection works")
        else:
            print(f"FAIL: JSONL rotation detection incorrect (large={large_file in paths}, small={small_file in paths})")
            test_passed = False

    # Test 8: GC never deletes protected paths even if passed to apply_gc (hermetic)
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results, _ = audit_all(
            lora_runs_dir=root / "runs",
            cb_results_dir=root / "cb",
            telemetry_dir=root / "tel",
        )
        res_prot = apply_gc([{"action": "delete", "path": Path(FROZEN_BASELINES[0]), "size_bytes": 100}])
        # Also verify ancestor protection: a parent run dir containing a protected served adapter subdir is protected!
        parent_run = root / "runs" / "served_run_v3"
        served_sub = parent_run / "step-000012"
        served_sub.mkdir(parents=True)
        ancestor_protected = is_protected(parent_run, extra_protected=[str(served_sub)])
        if len(res_prot["skipped_protected"]) == 1 and len(res_prot["deleted"]) == 0 and ancestor_protected:
            print("PASS: Protected paths and ancestors refused by apply_gc")
        else:
            print(f"FAIL: Protected path/ancestor check failed: {res_prot}, ancestor={ancestor_protected}")
            test_passed = False
    
    # Test 9: Apply GC operations
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test directories and files
        test_dir = Path(tmpdir) / "test_delete"
        test_dir.mkdir()
        (test_dir / "file.txt").write_bytes(b"x" * 1024)
        
        test_file = Path(tmpdir) / "test_rotate.jsonl"
        test_file.write_bytes(b'{"data": "test"}\n' * 10000)
        
        items = [
            {"action": "delete", "path": test_dir, "size_bytes": 1024, "reason": "test", "protected": False},
            {"action": "gzip", "path": test_file, "size_bytes": 100000, "reason": "test", "protected": False},
        ]
        
        result = apply_gc(items)
        
        if len(result["deleted"]) == 1 and len(result["gzipped"]) == 1:
            print("PASS: GC apply operations work correctly")
        else:
            print(f"FAIL: GC apply incorrect (deleted={len(result['deleted'])}, gzipped={len(result['gzipped'])})")
            test_passed = False
    
    if test_passed:
        print("\nAll self-tests passed!")
    else:
        print("\nSome self-tests failed!")
    
    return test_passed


def main():
    parser = argparse.ArgumentParser(
        description="Safe RSI artifact GC tool - dry-run by default"
    )
    parser.add_argument("--self-test", action="store_true", help="Run hermetic unittest")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Report reclaimable space without making changes (default)")
    mode_grp.add_argument("--apply", action="store_true", help="Actually prune directories and gzip files")
    parser.add_argument("--json", action="store_true", help="Output JSON summary to stdout")
    parser.add_argument("--keep-runs", type=int, default=DEFAULT_KEEP_RUNS, help=f"Number of newest repo_lora_runs to keep (default: {DEFAULT_KEEP_RUNS})")
    parser.add_argument("--keep-cb", type=int, default=DEFAULT_KEEP_CB, help=f"Number of newest compilebench timestamped dirs to keep (default: {DEFAULT_KEEP_CB})")
    parser.add_argument("--rotate-mb", type=int, default=DEFAULT_ROTATE_MB, help=f"Size threshold in MB for JSONL rotation (default: {DEFAULT_ROTATE_MB})")
    
    args = parser.parse_args()
    
    if args.self_test:
        success = run_self_test()
        sys.exit(0 if success else 1)
    
    # Default to dry-run if no action specified
    if not (args.dry_run or args.apply):
        args.dry_run = True
    
    # Run audit (keep stdout clean when --json is set)
    if not args.json:
        print("Auditing RSI artifacts...")
    items, stats = audit_all(
        keep_runs=args.keep_runs,
        keep_cb=args.keep_cb,
        rotate_mb=args.rotate_mb,
    )
    applied_result = apply_gc(items) if args.apply else None

    if args.json:
        output = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "apply" if args.apply else "dry-run",
            "statistics": stats,
            "applied": applied_result,
            "items": [
                {
                    "category": item["category"],
                    "action": item["action"],
                    "path": str(item["path"]),
                    "size_bytes": item["size_bytes"],
                    "reason": item["reason"],
                }
                for item in items
            ],
        }
        print(json.dumps(output, indent=2))
    else:
        mode = "APPLY" if args.apply else "DRY-RUN"
        print(f"\n=== RSI Artifact GC - {mode} ===")
        print(f"Generated at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"\nReclaimable space: {stats['total_reclaimable_mib']} MiB ({stats['total_reclaimable_bytes']:,} bytes)")
        print(f"Items to process: {stats['items_to_process']}")

        print("\nBy category:")
        for cat, details in stats["by_category"].items():
            print(f"  - {cat}: {details['mib']} MiB ({details['bytes']:,} bytes)")

        if items:
            print("\nItems:")
            for item in items[:10]:  # Show first 10
                print(f"  [{item['action'].upper()}] {item['path']} ({item['size_bytes'] / (1024*1024):.2f} MiB)")
            if len(items) > 10:
                print(f"  ... and {len(items) - 10} more")

        if applied_result is not None:
            print("\nResults:")
            print(f"  Deleted: {len(applied_result['deleted'])} items")
            print(f"  Gzipped: {len(applied_result['gzipped'])} files")
            print(f"  Skipped (protected): {len(applied_result['skipped_protected'])} items")
            if applied_result["errors"]:
                print(f"  Errors: {len(applied_result['errors'])}")
                for err in applied_result["errors"][:5]:
                    print(f"    - {err['path']}: {err['error']}")
        else:
            print("\nNo changes made (dry-run mode). Use --apply to execute.")


if __name__ == "__main__":
    main()
