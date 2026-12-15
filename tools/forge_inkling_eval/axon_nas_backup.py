#!/usr/bin/env python3
"""Incremental Change-Detecting NAS Backup & AI Bare-Metal Restore Kit.

Backs up the entire Axon / CERE / LoopGate / MiCode / RSI ecosystem onto a
mounted NAS share (`/mnt/nas/AI-Dev/backups/gpumaster-rsi-ecosystem` by default):
  * Git repos (full lossless `.bundle` + uncommitted working diff patch)
  * All TKGs & Mel/InnerVoice SQLite DBs (crash-consistent online `sqlite3.backup()`
    staged in a local tempdir to avoid CIFS locks & mid-write WAL corruption)
  * All LoRA adapters, grafts, smallmodels, `/var/cache/axon-weightlab`, and
    optionally `/opt/cere`
  * All harvested RSI training intake (`trainloop-intake`), Lean 4 proofs,
    primitives, benchmarks, and non-bloated telemetry
  * All systemd unit files (`axon-*`, `cere-*`, `loopgate*`, `trainloop*`,
    `human-os*`, `mirelay*`), `/etc/axon`, `/etc/cere`, `/root/.gemini/config`

On every run, only files/DBs/repos that actually changed since the last manifest
are written (`0` bytes written when nothing changed), and three self-contained
recovery artifacts are refreshed at the backup root:
  1. `RESTORE_GUIDE_FOR_AI.md`   — AI-executable bare-metal restore runbook
  2. `restore_manifest.json`     — machine-readable inventory + git SHAs + enabled units
  3. `restore_to_new_host.py`    — standalone `--dry-run` / `--verify-only` / `--apply` restorer

Safety invariants:
  * Pure CPU, zero GPU usage, never stops/restarts any services.
  * Refuses to write unless `mount_root` is a real OS mountpoint (unless `--allow-nonmount`).
  * Atomic writes (`mkstemp` + `os.replace`) refusing symlink destinations.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_MANIFEST = "axon.nas_backup.manifest/1"
SCHEMA_RESTORE = "axon.nas_backup.restore_manifest/1"
SCHEMA_STATUS = "axon.nas_backup.status/1"

DEFAULT_MOUNT_ROOT = Path("/mnt/nas/AI-Dev")
DEFAULT_BACKUP_ROOT = DEFAULT_MOUNT_ROOT / "backups" / "gpumaster-rsi-ecosystem"
DEFAULT_STATUS_OUT = Path("/var/lib/axon-forge/telemetry/NAS_BACKUP_STATUS.json")

DEFAULT_GIT_REPOS: Tuple[Path, ...] = (
    Path("/home/cklaus/projects/axon"),
    Path("/home/cklaus/projects/aicoding/cere"),
    Path("/home/cklaus/projects/aicoding/micode"),
    Path("/home/cklaus/projects/trainloop"),
    Path("/home/cklaus/projects/loopgate-enterprise"),
)

DEFAULT_MIRROR_DIRS: Tuple[Path, ...] = (
    # TKGs & Mel / Inner Voice DBs
    Path("/var/lib/axon-forge/kg"),
    Path("/var/lib/axon-forge/cere-tkg"),
    Path("/var/lib/cere-tkg"),
    # Trained LoRAs & model caches
    Path("/var/lib/axon-forge/adapters"),
    Path("/var/lib/axon-forge/lora_bank"),
    Path("/var/cache/axon-weightlab"),
    # Harvested training intake, Lean 4 proofs, primitives, telemetry
    Path("/var/lib/axon-forge/trainloop-intake"),
    Path("/var/lib/axon-forge/lean_theorems"),
    Path("/var/lib/axon-forge/primitives"),
    Path("/var/lib/axon-forge/benchmarks"),
    Path("/var/lib/axon-forge/telemetry"),
    # System configs
    Path("/etc/axon"),
    Path("/etc/cere"),
    Path("/root/.gemini/config"),
)

DEFAULT_SYSTEMD_PATTERNS: Tuple[str, ...] = (
    "/etc/systemd/system/axon-*",
    "/etc/systemd/system/cere-*",
    "/etc/systemd/system/loopgate*",
    "/etc/systemd/system/trainloop*",
    "/etc/systemd/system/human-os*",
    "/etc/systemd/system/mirelay*",
)

SKIP_DIR_NAMES = frozenset(
    {
        "target",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".git",
        "workspace-bins",
    }
)
SKIP_FILE_SUFFIXES = (".pyc", ".pyo", ".o", ".sqlite-wal", ".sqlite-shm", ".db-wal", ".db-shm", ".tmp")
SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")
TELEMETRY_MAX_FILE_BYTES = 50 * 1024 * 1024  # skip >50MB rotating raw logs in telemetry/


# ── Safety & atomic I/O helpers ───────────────────────────────────────────────
def assert_mount_ready(mount_root: Path, allow_nonmount: bool = False) -> None:
    resolved = Path(os.path.abspath(str(mount_root)))
    if not resolved.exists():
        raise RuntimeError(f"Backup mount root does not exist: {resolved}")
    if not allow_nonmount and not os.path.ismount(str(resolved)):
        raise RuntimeError(
            f"Refusing backup: {resolved} is NOT a mounted filesystem (would write to local disk!)"
        )


def atomic_write_text(path: Path, text: str, *, forbid_baseline: bool = False) -> None:
    path = Path(path)
    if forbid_baseline and path.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing to overwrite baseline file: {path.name!r}")
    if path.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {path!r}")
    path = Path(os.path.abspath(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(text.encode("utf-8"))
        os.replace(tmp_path, str(path))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_copy_file(src: Path, dst: Path) -> int:
    dst = Path(dst)
    if dst.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {dst!r}")
    dst = Path(os.path.abspath(str(dst)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(dst.parent), suffix=".tmp")
    os.close(tmp_fd)
    try:
        shutil.copyfile(str(src), tmp_path)
        os.replace(tmp_path, str(dst))
        return int(dst.stat().st_size)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _rel_storage_path(abs_src: Path) -> str:
    return "files/" + str(abs_src).lstrip("/")


def _is_sqlite_file(path: Path) -> bool:
    return path.name.lower().endswith(SQLITE_SUFFIXES)


def _wal_stat(sqlite_path: Path) -> Tuple[int, int]:
    wal = Path(str(sqlite_path) + "-wal")
    if wal.exists():
        try:
            st = wal.stat()
            return int(st.st_size), int(st.st_mtime_ns)
        except OSError:
            pass
    return 0, 0


def _backup_sqlite_online(src_db: Path, dst_db: Path) -> Tuple[int, str]:
    """Use online sqlite3.Connection.backup() into a local tempdir, then atomic copy."""
    with tempfile.TemporaryDirectory(prefix="axon_sqbkp_") as tmpdir:
        staged = Path(tmpdir) / src_db.name
        src_con = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=30.0)
        dst_con = sqlite3.connect(str(staged))
        try:
            src_con.backup(dst_con, pages=256)
            dst_con.commit()
        finally:
            dst_con.close()
            src_con.close()
        digest = sha256_file(staged)
        nbytes = atomic_copy_file(staged, dst_db)
        return nbytes, digest


def _run_cmd(cmd: List[str], timeout_s: int = 120) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return int(p.returncode), p.stdout, p.stderr
    except Exception as exc:
        return 1, "", str(exc)


# ── Target discovery ──────────────────────────────────────────────────────────
def discover_default_mirror_dirs(include_opt_cere: bool = False) -> List[Path]:
    dirs: List[Path] = [p for p in DEFAULT_MIRROR_DIRS if p.exists()]
    for p in sorted(Path("/var/lib/axon-forge").glob("omniworld_*")):
        if p.is_dir() and p not in dirs:
            dirs.append(p)
    if include_opt_cere:
        opt_cere = Path("/opt/cere")
        if opt_cere.exists():
            dirs.append(opt_cere)
    return dirs


def discover_systemd_files(patterns: Tuple[str, ...] = DEFAULT_SYSTEMD_PATTERNS) -> List[Path]:
    found: List[Path] = []
    seen: set[str] = set()
    for pat in patterns:
        for raw in sorted(glob.glob(pat)):
            p = Path(raw)
            if p.is_symlink():
                continue
            if p.is_file():
                s = str(p)
                if s not in seen:
                    seen.add(s)
                    found.append(p)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and not child.is_symlink():
                        s = str(child)
                        if s not in seen:
                            seen.add(s)
                            found.append(child)
    return found


def collect_candidate_files(mirror_dirs: List[Path], extra_files: List[Path]) -> List[Path]:
    files: List[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        s = str(p)
        if s not in seen:
            seen.add(s)
            files.append(p)

    for root in mirror_dirs:
        if not root.exists():
            continue
        if root.is_file() and not root.is_symlink():
            _add(root)
            continue
        is_telemetry = root.name == "telemetry"
        for dirpath, dirnames, filenames in os.walk(str(root), followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
            for fname in sorted(filenames):
                if fname.endswith(SKIP_FILE_SUFFIXES):
                    continue
                if is_telemetry and fname.endswith((".gz", ".zst", ".bz2", ".xz", ".tar")):
                    continue
                fpath = Path(dirpath) / fname
                try:
                    st = fpath.lstat()
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if is_telemetry and st.st_size > TELEMETRY_MAX_FILE_BYTES:
                    continue
                _add(fpath)

    for ef in extra_files:
        if ef.is_file() and not ef.is_symlink():
            _add(ef)
    return files


# ── Git repo backup ───────────────────────────────────────────────────────────
def backup_git_repos(
    repos: List[Path],
    backup_root: Path,
    prev_repos: Dict[str, Any],
    dry_run: bool = False,
) -> Tuple[Dict[str, Any], int, int, int]:
    """Back up each git repo via bundle + working diff patch only when changed."""
    repos_meta: Dict[str, Any] = {}
    copied = 0
    skipped = 0
    bytes_written = 0

    for repo in repos:
        if not (repo / ".git").exists():
            continue
        name = repo.name
        rc_h, head_out, _ = _run_cmd(["git", "-C", str(repo), "rev-parse", "HEAD"], 20)
        head_sha = head_out.strip() if rc_h == 0 else ""
        _, br_out, _ = _run_cmd(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"], 20)
        branch = br_out.strip() or "DETACHED"
        _, rem_out, _ = _run_cmd(["git", "-C", str(repo), "remote", "get-url", "origin"], 20)
        remote_url = rem_out.strip()
        _, diff_out, _ = _run_cmd(["git", "-C", str(repo), "diff"], 30)
        diff_bytes = diff_out.encode("utf-8", errors="replace")
        diff_sha = hashlib.sha256(diff_bytes).hexdigest()

        prev = prev_repos.get(str(repo)) or {}
        bundle_rel = f"repos/{name}.bundle"
        patch_rel = f"repos/{name}_working_diff.patch"
        bundle_dst = backup_root / bundle_rel
        patch_dst = backup_root / patch_rel

        # Bundle only when HEAD changed or bundle missing
        if prev.get("head_sha") == head_sha and head_sha and bundle_dst.exists():
            skipped += 1
        else:
            if not dry_run and head_sha:
                with tempfile.TemporaryDirectory(prefix="axon_gitbkp_") as td:
                    staged_bundle = Path(td) / f"{name}.bundle"
                    rc_b, _, _ = _run_cmd(
                        ["git", "-C", str(repo), "bundle", "create", str(staged_bundle), "HEAD"],
                        timeout_s=180,
                    )
                    if rc_b == 0 and staged_bundle.exists():
                        bytes_written += atomic_copy_file(staged_bundle, bundle_dst)
                        copied += 1
            else:
                copied += 1

        # Working diff patch only when changed
        if prev.get("diff_sha256") == diff_sha and (not diff_bytes or patch_dst.exists()):
            skipped += 1
        else:
            if not dry_run:
                if diff_bytes:
                    atomic_write_text(patch_dst, diff_out)
                    bytes_written += len(diff_bytes)
                    copied += 1
                elif patch_dst.exists():
                    try:
                        patch_dst.unlink()
                    except OSError:
                        pass
            elif diff_bytes:
                copied += 1

        repos_meta[str(repo)] = {
            "name": name,
            "path": str(repo),
            "branch": branch,
            "head_sha": head_sha,
            "remote_url": remote_url,
            "diff_sha256": diff_sha,
            "has_working_diff": bool(diff_bytes),
            "bundle_rel": bundle_rel,
            "patch_rel": patch_rel if diff_bytes else None,
        }

    return repos_meta, copied, skipped, bytes_written


# ── AI bare-metal recovery kit generators ─────────────────────────────────────
RESTORE_SCRIPT_SOURCE = '''#!/usr/bin/env python3
"""Standalone AI & Human Bare-Metal Restore Tool for the Axon/CERE RSI Ecosystem.

Modes:
  --dry-run      (default) Print exact restore plan without modifying disk.
  --verify-only  Verify all backed-up files exist & run SQLite PRAGMA integrity_check.
  --apply        Restore git bundles, configs, SQLite DBs, intake, models, & systemd units.
                 Pass --target-root /tmp/test_restore to test safely into an isolated root.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify or restore Axon/CERE RSI NAS backup")
    ap.add_argument("--backup-root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--target-root", type=Path, default=Path("/"), help="Root prefix for --apply")
    ap.add_argument("--dry-run", action="store_true", help="Print plan only (default)")
    ap.add_argument("--verify-only", action="store_true", help="Verify files and SQLite integrity")
    ap.add_argument("--apply", action="store_true", help="Execute restore into --target-root")
    args = ap.parse_args()

    broot = args.backup_root.resolve()
    manifest = json.loads((broot / "backup_manifest.json").read_text(encoding="utf-8"))
    files_map: Dict[str, Any] = manifest.get("files") or {}
    repos_map: Dict[str, Any] = manifest.get("repos") or {}

    if args.verify_only:
        missing = 0
        sqlite_ok = 0
        sqlite_bad = 0
        for _, meta in files_map.items():
            fp = broot / meta["rel_dst"]
            if not fp.is_file():
                missing += 1
                continue
            if meta.get("kind") == "sqlite":
                with tempfile.TemporaryDirectory() as td:
                    local_copy = Path(td) / fp.name
                    shutil.copyfile(str(fp), str(local_copy))
                    con = sqlite3.connect(str(local_copy))
                    try:
                        res = con.execute("PRAGMA integrity_check").fetchone()
                        if res and str(res[0]).lower() == "ok":
                            sqlite_ok += 1
                        else:
                            sqlite_bad += 1
                    finally:
                        con.close()
        out = {
            "verify_ok": missing == 0 and sqlite_bad == 0,
            "files_checked": len(files_map),
            "missing_files": missing,
            "sqlite_ok": sqlite_ok,
            "sqlite_bad": sqlite_bad,
            "repos_recorded": len(repos_map),
        }
        print(json.dumps(out, indent=2))
        return 0 if out["verify_ok"] else 1

    if not args.apply:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "backup_root": str(broot),
                    "target_root": str(args.target_root),
                    "files_to_restore": len(files_map),
                    "repos_to_restore": list(repos_map.keys()),
                    "note": "Re-run with --verify-only to audit integrity or --apply to restore.",
                },
                indent=2,
            )
        )
        return 0

    troot = args.target_root.resolve()
    restored_files = 0
    restored_repos = 0

    # 1. Restore mirrored files (configs, SQLite DBs, intake, models, systemd units)
    for src_str, meta in files_map.items():
        bkp_file = broot / meta["rel_dst"]
        if not bkp_file.is_file():
            continue
        rel_src = src_str.lstrip("/")
        dst = troot / rel_src
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(bkp_file), str(dst))
        # Remove stale WAL/SHM next to freshly restored SQLite DBs
        if meta.get("kind") == "sqlite":
            for ext in ("-wal", "-shm"):
                stale = Path(str(dst) + ext)
                if stale.exists():
                    stale.unlink()
        restored_files += 1

    # 2. Restore git repositories from lossless .bundle archives
    for repo_str, rmeta in repos_map.items():
        bundle = broot / rmeta["bundle_rel"]
        if not bundle.is_file():
            continue
        dst_repo = troot / repo_str.lstrip("/")
        if not (dst_repo / ".git").exists():
            dst_repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", str(bundle), str(dst_repo)], check=True)
            if rmeta.get("branch") and rmeta["branch"] != "DETACHED":
                subprocess.run(
                    ["git", "-C", str(dst_repo), "checkout", "-B", rmeta["branch"], rmeta["head_sha"]],
                    check=False,
                )
            if rmeta.get("remote_url"):
                subprocess.run(
                    ["git", "-C", str(dst_repo), "remote", "set-url", "origin", rmeta["remote_url"]],
                    check=False,
                )
            restored_repos += 1

    print(
        json.dumps(
            {
                "mode": "apply",
                "target_root": str(troot),
                "restored_files": restored_files,
                "restored_repos": restored_repos,
                "next_steps": "If restoring to /, run `systemctl daemon-reload`, re-enable units listed in restore_manifest.json, and verify GPU-0/GPU-1 health endpoints.",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_restore_guide_md(restore_manifest: Dict[str, Any]) -> str:
    repos_lines = [
        "| Repo | Branch | HEAD SHA | Remote | Bundle |",
        "|---|---|---|---|---|",
    ]
    for r in (restore_manifest.get("repos") or {}).values():
        repos_lines.append(
            f"| `{r['path']}` | `{r['branch']}` | `{r['head_sha'][:12]}` | `{r['remote_url']}` | `{r['bundle_rel']}` |"
        )
    if len(repos_lines) == 2:
        repos_lines.append("| _(none)_ | - | - | - | - |")

    enabled = restore_manifest.get("enabled_systemd_units") or []
    enabled_sample = "\n".join(f"- `{u}`" for u in enabled[:40]) or "- _(none captured)_"

    return "\n".join(
        [
            "# AI Bare-Metal Restore Guide — Axon / CERE / LoopGate / MiCode RSI Ecosystem",
            "",
            f"- **Backup Timestamp (UTC):** `{restore_manifest['ts_utc']}`",
            f"- **Source Host:** `{restore_manifest['hostname']}` (`{restore_manifest['os']}`, Python `{restore_manifest['python_version']}`)",
            f"- **Backup Root:** `{restore_manifest['backup_root']}`",
            f"- **Total Tracked Files:** `{restore_manifest['stats']['files_scanned']}` | **SQLite DBs (online-backed up):** `{restore_manifest['stats']['sqlite_total']}`",
            "",
            "## Quick Verification (Run First on New Host)",
            "",
            "```bash",
            f"python3 {restore_manifest['backup_root']}/restore_to_new_host.py --verify-only",
            f"python3 {restore_manifest['backup_root']}/restore_to_new_host.py --dry-run",
            "```",
            "",
            "## Step-by-Step AI Bare-Metal Recovery Order",
            "",
            "1. **Mount NAS & Verify Hardware Topology**",
            "   - Mount `//192.168.50.183/AI Dev` at `/mnt/nas/AI-Dev` and `//192.168.50.183/Models` at `/mnt/nas/Models`.",
            "   - Confirm dual-GPU layout (`nvidia-smi`): GPU 0 hosts Dev/RSI (`cered` CereWorld `:18309`, LoRA sidecar `:18499`, ArchEvolve/RecipeEvolve/MetalRSI); GPU 1 is strictly isolated for Prod `cere-t4.service` (`:18307`/`:18308`).",
            "   - Ensure Python 3.12+, PyTorch with CUDA, Rust/Cargo toolchain, and `sqlite3` are installed.",
            "2. **Restore All Files, Configs, TKGs, Models, Intake & Git Repositories**",
            "   - Run the automated restorer (removes any stale `-wal`/`-shm` sidecars next to restored SQLite DBs):",
            "   ```bash",
            f"   sudo python3 {restore_manifest['backup_root']}/restore_to_new_host.py --apply --target-root /",
            "   ```",
            "   - Optional: inspect uncommitted diffs in `repos/*_working_diff.patch` before applying (`git apply`).",
            "3. **Rebuild Rust Binaries (Only if ABI/CPU Changed)**",
            "   - `cd /home/cklaus/projects/axon && cargo build --release`",
            "   - `cd /home/cklaus/projects/aicoding/micode && cargo build --release`",
            "4. **Reload & Enable Systemd Services in Safe Dependency Order**",
            "   ```bash",
            "   sudo systemctl daemon-reload",
            "   # 1. Core TKG + Model Servers (GPU 0 first, then Prod GPU 1 if authorized)",
            "   sudo systemctl enable --now cere-tkg-loopgate.service axon-gpu0-lora-sidecar.service axon-fusen-router.service",
            "   # 2. Re-enable all timers listed in restore_manifest.json",
            "   ```",
            "5. **Post-Restore Health & Invariant Verification (Must All Pass)**",
            "   - `curl -sS http://127.0.0.1:18520/v1/tkg/health` → `status: ok`",
            "   - `curl -sS http://127.0.0.1:18499/health` → `ok: true`, `device: cuda:0`",
            "   - `curl -sS http://127.0.0.1:18496/health` → `ok: true`",
            "   - `python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/memory_bench.py --self-test`",
            "   - `python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/vision_bench.py --self-test`",
            "   - `python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/sensory_bench.py --self-test`",
            "   - Confirm frozen baselines (`axon_tools_perf_baseline.json`, `trainbench_baseline.json`) match SHA-256 in `backup_manifest.json`.",
            "",
            "## Backed-Up Git Repositories",
            "",
            *repos_lines,
            "",
            "## Enabled Systemd Services & Timers Snapshot",
            "",
            enabled_sample,
            "",
        ]
    )


def _capture_enabled_units() -> List[str]:
    rc, out, _ = _run_cmd(
        ["systemctl", "list-unit-files", "--state=enabled", "--no-legend", "--no-pager"],
        timeout_s=15,
    )
    if rc != 0:
        return []
    prefixes = ("axon-", "cere-", "loopgate", "trainloop", "human-os", "mirelay")
    units: List[str] = []
    for ln in out.splitlines():
        parts = ln.split()
        if parts and parts[0].startswith(prefixes):
            units.append(parts[0])
    return sorted(set(units))


# ── Main incremental backup engine ────────────────────────────────────────────
def run_incremental_backup(
    *,
    backup_root: Path,
    mount_root: Path,
    allow_nonmount: bool = False,
    repos: Optional[List[Path]] = None,
    mirror_dirs: Optional[List[Path]] = None,
    extra_files: Optional[List[Path]] = None,
    include_opt_cere: bool = False,
    dry_run: bool = False,
    status_out: Optional[Path] = None,
    verify_dest: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    assert_mount_ready(mount_root, allow_nonmount=allow_nonmount)
    backup_root = Path(os.path.abspath(str(backup_root)))
    if not dry_run:
        backup_root.mkdir(parents=True, exist_ok=True)

    manifest_path = backup_root / "backup_manifest.json"
    prev_manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            prev_manifest = {}

    prev_files: Dict[str, Any] = prev_manifest.get("files") or {}
    prev_repos: Dict[str, Any] = prev_manifest.get("repos") or {}

    eff_repos = repos if repos is not None else [p for p in DEFAULT_GIT_REPOS if p.exists()]
    eff_dirs = (
        mirror_dirs
        if mirror_dirs is not None
        else discover_default_mirror_dirs(include_opt_cere=include_opt_cere)
    )
    eff_extra = extra_files if extra_files is not None else discover_systemd_files()

    # 1. Incremental git repos backup
    new_repos, repo_copied, repo_skipped, repo_bytes = backup_git_repos(
        eff_repos, backup_root, prev_repos, dry_run=dry_run
    )

    # 2. Incremental file & online SQLite backup
    candidates = collect_candidate_files(eff_dirs, eff_extra)
    new_files: Dict[str, Any] = {}
    files_copied = 0
    files_skipped = 0
    sqlite_copied = 0
    sqlite_total = 0
    bytes_copied = repo_bytes
    errors: List[str] = []

    for src in candidates:
        src_str = str(src)
        rel_dst = _rel_storage_path(src)
        dst = backup_root / rel_dst
        try:
            st = src.stat()
        except OSError as exc:
            errors.append(f"stat failed {src}: {exc}")
            continue

        is_sq = _is_sqlite_file(src)
        if is_sq:
            sqlite_total += 1
        wal_sz, wal_mt = _wal_stat(src) if is_sq else (0, 0)
        prev = prev_files.get(src_str)

        unchanged = (
            isinstance(prev, dict)
            and prev.get("size") == int(st.st_size)
            and prev.get("mtime_ns") == int(st.st_mtime_ns)
            and prev.get("wal_size", 0) == wal_sz
            and prev.get("wal_mtime_ns", 0) == wal_mt
            and (verify_dest and dst.is_file() or not verify_dest and prev.get("rel_dst"))
        )
        if unchanged:
            new_files[src_str] = prev
            files_skipped += 1
            continue

        # Crash-resumable fast path: previous backup manifest is absent (e.g. the
        # cold backup was interrupted before writing backup_manifest.json) but the
        # destination file already exists with matching size and an mtime no older
        # than the source. Treat it as already uploaded on the NAS and skip re-copy
        # over CIFS.
        if not is_sq and prev is None and dst.is_file():
            try:
                dst_st = dst.stat()
            except OSError as exc:
                errors.append(f"stat failed {dst}: {exc}")
                continue
            if (
                int(dst_st.st_size) == int(st.st_size)
                and float(dst_st.st_mtime) >= float(st.st_mtime) - 2.0
            ):
                new_files[src_str] = {
                    "src": src_str,
                    "rel_dst": rel_dst,
                    "size": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                    "wal_size": 0,
                    "wal_mtime_ns": 0,
                    "sha256": "",
                    "kind": "file",
                    "resumed": True,
                }
                files_skipped += 1
                continue

        if dry_run:
            files_copied += 1
            new_files[src_str] = {
                "src": src_str,
                "rel_dst": rel_dst,
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "wal_size": wal_sz,
                "wal_mtime_ns": wal_mt,
                "sha256": "",
                "kind": "sqlite" if is_sq else "file",
            }
            continue

        try:
            if is_sq:
                nbytes, digest = _backup_sqlite_online(src, dst)
                sqlite_copied += 1
                # Re-stat after online backup so WAL/DB metadata matches post-read state
                st = src.stat()
                wal_sz, wal_mt = _wal_stat(src)
            else:
                digest = sha256_file(src)
                nbytes = atomic_copy_file(src, dst)
            bytes_copied += nbytes
            files_copied += 1
            new_files[src_str] = {
                "src": src_str,
                "rel_dst": rel_dst,
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "wal_size": wal_sz,
                "wal_mtime_ns": wal_mt,
                "sha256": digest,
                "kind": "sqlite" if is_sq else "file",
            }
        except Exception as exc:
            errors.append(f"copy failed {src}: {exc}")

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed_s = round(time.perf_counter() - t0, 3)

    stats = {
        "files_scanned": len(candidates),
        "files_copied": files_copied,
        "files_skipped_unchanged": files_skipped,
        "sqlite_total": sqlite_total,
        "sqlite_backed_up": sqlite_copied,
        "repos_total": len(new_repos),
        "repo_artifacts_copied": repo_copied,
        "repo_artifacts_skipped": repo_skipped,
        "bytes_copied": int(bytes_copied),
        "errors_count": len(errors),
        "elapsed_s": elapsed_s,
    }

    manifest_doc = {
        "schema": SCHEMA_MANIFEST,
        "ts_utc": ts_utc,
        "backup_root": str(backup_root),
        "stats": stats,
        "repos": new_repos,
        "files": new_files,
    }
    restore_manifest = {
        "schema": SCHEMA_RESTORE,
        "ts_utc": ts_utc,
        "hostname": platform.node(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "backup_root": str(backup_root),
        "repos": new_repos,
        "enabled_systemd_units": _capture_enabled_units(),
        "stats": stats,
    }

    any_changes = (files_copied > 0) or (repo_copied > 0) or (not manifest_path.exists())
    skip_manifest_rewrite = (
        not dry_run
        and files_copied == 0
        and repo_copied == 0
        and bool(prev_manifest)
        and (backup_root / 'RESTORE_GUIDE_FOR_AI.md').is_file()
        and (backup_root / 'restore_to_new_host.py').is_file()
    )
    if not dry_run:
        if any_changes and not skip_manifest_rewrite:
            atomic_write_text(manifest_path, json.dumps(manifest_doc, indent=2) + "\n")
            atomic_write_text(
                backup_root / "restore_manifest.json",
                json.dumps(restore_manifest, indent=2) + "\n",
            )
            atomic_write_text(
                backup_root / "RESTORE_GUIDE_FOR_AI.md",
                render_restore_guide_md(restore_manifest),
            )
        restore_py = backup_root / "restore_to_new_host.py"
        if (any_changes or not restore_py.exists()) and not skip_manifest_rewrite:
            atomic_write_text(restore_py, RESTORE_SCRIPT_SOURCE)
            try:
                os.chmod(str(restore_py), 0o755)
            except OSError:
                pass

    status_doc = {
        "schema": SCHEMA_STATUS,
        "ts_utc": ts_utc,
        "ok": len(errors) == 0,
        "dry_run": bool(dry_run),
        "any_changes": bool(any_changes),
        "backup_root": str(backup_root),
        "stats": stats,
        "errors_sample": errors[:10],
    }
    if status_out is not None and not dry_run:
        atomic_write_text(status_out, json.dumps(status_doc, indent=2) + "\n", forbid_baseline=True)
    return status_doc


# ── Hermetic Self-Test ────────────────────────────────────────────────────────
def run_self_test() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="axon_nas_bkp_test_") as td:
        root = Path(td)
        src_dir = root / "host_data"
        repo_dir = root / "mini_repo"
        bkp_root = root / "nas_backup"
        restore_root = root / "new_host_root"
        src_dir.mkdir()
        repo_dir.mkdir()

        # 1. Create mini git repo with commit + uncommitted change
        subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@local"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "test"], check=True)
        (repo_dir / "main.py").write_text("print('v1')\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo_dir), "add", "main.py"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "commit", "--no-verify", "-q", "-m", "init"], check=True)
        (repo_dir / "main.py").write_text("print('v1_dirty')\n", encoding="utf-8")

        # 2. Create live WAL-mode SQLite DB + sample config file
        db_file = src_dir / "state.sqlite"
        con = sqlite3.connect(str(db_file))
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE items (k TEXT PRIMARY KEY, v TEXT)")
        con.execute("INSERT INTO items VALUES ('alpha', '1')")
        con.commit()
        con.close()
        cfg_file = src_dir / "config.toml"
        cfg_file.write_text("mode = 'fast'\n", encoding="utf-8")

        # Run #1: initial full backup
        r1 = run_incremental_backup(
            backup_root=bkp_root,
            mount_root=root,
            allow_nonmount=True,
            repos=[repo_dir],
            mirror_dirs=[src_dir],
            extra_files=[],
        )
        assert r1["ok"], f"run1 failed: {r1}"
        assert r1["stats"]["files_copied"] == 2
        assert r1["stats"]["sqlite_backed_up"] == 1
        assert (bkp_root / "RESTORE_GUIDE_FOR_AI.md").is_file()
        assert (bkp_root / "restore_manifest.json").is_file()
        assert (bkp_root / "restore_to_new_host.py").is_file()

        # Run #2: unchanged -> 0 files copied, 0 bytes copied!
        r2 = run_incremental_backup(
            backup_root=bkp_root,
            mount_root=root,
            allow_nonmount=True,
            repos=[repo_dir],
            mirror_dirs=[src_dir],
            extra_files=[],
        )
        assert r2["ok"]
        assert r2["stats"]["files_copied"] == 0, f"expected 0 copied, got {r2['stats']}"
        assert r2["stats"]["bytes_copied"] == 0, f"expected 0 bytes, got {r2['stats']}"

        # Run #3: modify 1 file -> exactly 1 file copied!
        time.sleep(0.02)
        cfg_file.write_text("mode = 'turbo'\n", encoding="utf-8")
        r3 = run_incremental_backup(
            backup_root=bkp_root,
            mount_root=root,
            allow_nonmount=True,
            repos=[repo_dir],
            mirror_dirs=[src_dir],
            extra_files=[],
        )
        assert r3["ok"]
        assert r3["stats"]["files_copied"] == 1, f"expected 1 copied, got {r3['stats']}"

        # Verify generated restore_to_new_host.py --verify-only & --apply
        v_proc = subprocess.run(
            [sys.executable, str(bkp_root / "restore_to_new_host.py"), "--verify-only"],
            capture_output=True,
            text=True,
            check=True,
        )
        v_doc = json.loads(v_proc.stdout)
        assert v_doc["verify_ok"] and v_doc["sqlite_ok"] == 1

        a_proc = subprocess.run(
            [
                sys.executable,
                str(bkp_root / "restore_to_new_host.py"),
                "--apply",
                "--target-root",
                str(restore_root),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        a_doc = json.loads(a_proc.stdout)
        assert a_doc["restored_files"] == 2 and a_doc["restored_repos"] == 1
        restored_cfg = restore_root / str(cfg_file).lstrip("/")
        assert restored_cfg.read_text(encoding="utf-8") == "mode = 'turbo'\n"

        # Verify mount guard rejects non-mountpoint when allow_nonmount=False
        try:
            assert_mount_ready(root, allow_nonmount=False)
            raise AssertionError("assert_mount_ready failed to reject non-mountpoint")
        except RuntimeError:
            pass

    # 3. Crash-resumable skip: backup_manifest.json absent, but non-SQLite dest already exists
    with tempfile.TemporaryDirectory(prefix="axon_nas_resume_test_") as td2:
        root2 = Path(td2)
        src_dir2 = root2 / "host_data"
        bkp_root2 = root2 / "nas_backup"
        src_dir2.mkdir()

        # Create source file
        src_file = src_dir2 / "resume.dat"
        src_file.write_bytes(b"resume-payload\n")

        # Create destination file (simulating interrupted upload)
        rel_dst = _rel_storage_path(src_file)
        dst_file = bkp_root2 / rel_dst
        dst_file.parent.mkdir(parents=True)
        dst_file.write_bytes(b"resume-payload\n")

        # Run backup: should skip the file (crash-resumable)
        r_resume = run_incremental_backup(
            backup_root=bkp_root2,
            mount_root=root2,
            allow_nonmount=True,
            repos=[],
            mirror_dirs=[src_dir2],
            extra_files=[],
        )
        assert r_resume["ok"], f"resume test failed: {r_resume}"
        assert r_resume["stats"]["files_copied"] == 0, f"expected 0 copied, got {r_resume['stats']}"
        assert r_resume["stats"]["files_skipped_unchanged"] >= 1, f"expected >=1 skipped, got {r_resume['stats']}"
        assert (bkp_root2 / "backup_manifest.json").is_file(), "backup_manifest.json should be written"

        # Verify the manifest entry has resumed=True
        manifest_doc = json.loads((bkp_root2 / "backup_manifest.json").read_text(encoding="utf-8"))
        file_meta = manifest_doc.get("files", {}).get(str(src_file), {})
        assert file_meta.get("resumed") is True, f"expected resumed=True, got {file_meta}"

    # 4. verify_dest=False: no-change run skips unchanged files without touching dst
    #    verify_dest=True: re-copies a missing dst file
    with tempfile.TemporaryDirectory(prefix="axon_nas_vdst_test_") as td3:
        root3 = Path(td3)
        src_dir3 = root3 / "src"
        bkp_root3 = root3 / "bkp"
        src_dir3.mkdir()
        f3 = src_dir3 / "data.bin"
        f3.write_bytes(b"hello-vdst\n")

        # Initial backup
        rv1 = run_incremental_backup(
            backup_root=bkp_root3, mount_root=root3, allow_nonmount=True,
            repos=[], mirror_dirs=[src_dir3], extra_files=[],
        )
        assert rv1["ok"], f"vdst initial backup failed: {rv1}"
        assert rv1["stats"]["files_copied"] == 1

        # verify_dest=False: unchanged file, dst exists -> should skip (CIFS-free)
        rv2_fast = run_incremental_backup(
            backup_root=bkp_root3, mount_root=root3, allow_nonmount=True,
            repos=[], mirror_dirs=[src_dir3], extra_files=[], verify_dest=False,
        )
        assert rv2_fast["ok"], f"vdst fast-path failed: {rv2_fast}"
        assert rv2_fast["stats"]["files_copied"] == 0, f"expected 0, got {rv2_fast['stats']}"
        assert rv2_fast["any_changes"] is False

        # verify_dest=True, but delete dst to simulate CIFS loss -> must re-copy
        rel3 = _rel_storage_path(f3)
        dst3 = bkp_root3 / rel3
        dst3.unlink()  # simulate lost CIFS file
        rv3_full = run_incremental_backup(
            backup_root=bkp_root3, mount_root=root3, allow_nonmount=True,
            repos=[], mirror_dirs=[src_dir3], extra_files=[], verify_dest=True,
        )
        assert rv3_full["ok"], f"vdst verify_dest=True failed: {rv3_full}"
        # With verify_dest=True and dst missing, the unchanged check fails (dst.is_file()==False)
        # but the crash-resumable fast path won't fire either (prev is not None for this file).
        # So the file gets re-copied.
        assert rv3_full["stats"]["files_copied"] >= 1, f"expected >=1 re-copied, got {rv3_full['stats']}"

    return {
        "self_test": "pass",
        "run1_copied": r1["stats"]["files_copied"],
        "run2_copied": r2["stats"]["files_copied"],
        "run3_copied": r3["stats"]["files_copied"],
        "restore_verified": True,
        "verify_dest_fast_skip": rv2_fast["stats"]["files_copied"] == 0,
        "verify_dest_full_recopy": rv3_full["stats"]["files_copied"] >= 1,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Incremental NAS backup & AI bare-metal restore kit")
    ap.add_argument("--backup-root", type=Path, default=DEFAULT_BACKUP_ROOT)
    ap.add_argument("--mount-root", type=Path, default=DEFAULT_MOUNT_ROOT)
    ap.add_argument("--allow-nonmount", action="store_true")
    ap.add_argument("--include-opt-cere", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status-out", type=Path, default=DEFAULT_STATUS_OUT)
    ap.add_argument("--verify-dest", action="store_true", default=False)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test()))
        return 0

    res = run_incremental_backup(
        backup_root=args.backup_root,
        mount_root=args.mount_root,
        allow_nonmount=args.allow_nonmount,
        include_opt_cere=args.include_opt_cere,
        dry_run=args.dry_run,
        status_out=args.status_out,
        verify_dest=args.verify_dest,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
