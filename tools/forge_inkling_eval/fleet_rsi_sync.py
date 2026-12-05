#!/usr/bin/env python3
"""
Hub-and-Spoke Multi-Node Fleet RSI Update Loop Orchestrator (`axon.fleet_rsi_sync/1`).

Connects `gpumaster` (hub) with three heterogeneous RSI peer nodes:
  - `evo`              (AMD `gfx1151` Vulkan, 96 GB — HARD blackout 03:50-07:05 ET)
  - `megapc_5090`      (`megapc-wsl`, RTX 5090 32 GB — read-only / opt-in lock by default)
  - `gcp_rtx_pro_6000` (RTX PRO 6000 Blackwell 96 GB, $2.50/hr — key-gated + watermark-gated, $0 idle burn)

Core Guarantees:
  1. Immutable Release Manifest (`fleet_release_manifest.json`) with exact SHA-256 digests,
     byte sizes, version tags (`qwen3.8-fusen-v5-<sha8>`, `inkling-fusen-v1-<sha8>`), and
     hard fail-closed `WrongAcc == 0` + SHA-256 gate attestation.
  2. Zero network I/O during `--dry-run` (the safe default), inside `evo`'s `03:50-07:05 ET`
     blackout window, when `megapc_5090` is not explicitly opted in, or when `gcp_rtx_pro_6000`
     lacks an SSH key / host or is below the verified-pair watermark.
  3. Atomic staging + `sha256sum -c` verification + symlink swap preserving `prev_ckpt.safetensors`
     for instant rollback (`--rollback-node <node>`).
  4. Cloud burst runs on `gcp_rtx_pro_6000` enforce a hard wall-clock budget cap (`--gcp-max-minutes`)
     and an unconditional auto-stop/shutdown in `finally:` so idle billing stays `$0`.

Stdlib Python 3 only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

try:
    from zoneinfo import ZoneInfo

    ET_TZ: dt.tzinfo = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata is absent
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SCHEMA_MANIFEST = "axon.fleet_release_manifest/1"
SCHEMA_SYNC_RUN = "axon.fleet_rsi_sync/1"
SCHEMA_INGESTED_WIN = "axon.fleet_ingested_win/1"

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_INGESTED_WINS_FILENAME = "fleet_ingested_wins.jsonl"
DEFAULT_FLEET_CONFIG = Path("/etc/axon-forge/fleet_nodes.json")

DEFAULT_QWEN38_CKPT = Path("/root/models/edits/looped-qwen38-coder-active/ckpt.safetensors")
DEFAULT_QWEN38_BANK = Path("/root/models/edits/looped-qwen38-coder-v5-roi/axon_repo_mem_bank.safetensors")
DEFAULT_INKLING_CKPT = Path("/root/models/edits/inkling-fusen-active/ckpt.safetensors")
DEFAULT_INKLING_BANK = Path("/root/models/edits/inkling-fusen-active/axon_repo_mem_bank.safetensors")
DEFAULT_ADAPTERS_DIR = Path("/var/lib/axon-forge/adapters")
DEFAULT_LAST_DEPLOYED_SHAS = DEFAULT_TELEMETRY_DIR / "last_deployed_shas.json"
DEFAULT_LOOPED_LEDGER = DEFAULT_TELEMETRY_DIR / "looped_rsi_ledger.jsonl"
DEFAULT_LOOPED_STATE = DEFAULT_TELEMETRY_DIR / "looped_v5_rsi_state.json"
DEFAULT_LOOPED_DATA_DIR = Path("/var/lib/axon-forge/looped_coder_data")

DEFAULT_GCP_KEY_PATH = Path("/root/.ssh/gcp_rtx6000_ed25519")
DEFAULT_GCP_WATERMARK = 100
DEFAULT_GCP_MAX_MINUTES = 45
GCP_USD_HR_ENV = "GCP_RTX_PRO_6000_USD_HR"
GCP_USD_HR_DEFAULT = 2.50
MEGAPC_OPT_IN_ENV = "AXON_FLEET_ENABLE_MEGAPC_SYNC"
MEGAPC_INCLUDE_5090_ENV = "AXON_FLEET_INCLUDE_5090"

# Hard blackout window for evo in America/New_York: [03:50, 07:05) ET
EVO_BLACKOUT_START_MIN = 3 * 60 + 50  # 03:50 ET
EVO_BLACKOUT_END_MIN = 7 * 60 + 5     # 07:05 ET

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Verified artifact filenames eligible for bidirectional pull-back from permitted peers
REMOTE_PULL_ARTIFACTS: tuple[str, ...] = (
    "superopt_wins_dapo.jsonl",
    "superopt_gpu_wins_dapo.jsonl",
    "active_manifest.json",
    "editswap_lora_manifest.json",
    "verified_lora_manifests.jsonl",
    "SHA256SUMS",
)

# Canonical peer definitions matching unified_fleet_rsi_ledger.py
DEFAULT_PEER_NODES: dict[str, dict[str, Any]] = {
    "evo": {
        "node_id": "evo",
        "host": "evo",
        "host_ip": "100.108.15.122",
        "device": "vulkan",
        "gpu": "AMD gfx1151 (Vulkan)",
        "vram_gib": 96.0,
        "cost_mode": "owned_power",
        "role": "federated_lora_synth_offpeak",
        "remote_dir": "/var/lib/axon-forge-evo/models/qwen3.8-fusen",
        "remote_telemetry_dir": "/var/lib/axon-forge-evo/telemetry",
        "blackout_et": ["03:50", "07:05"],
        "read_only": False,
    },
    "megapc_5090": {
        "node_id": "megapc_5090",
        "host": "megapc-wsl",
        "host_ip": "100.119.214.115",
        "device": "cuda",
        "gpu": "RTX 5090",
        "vram_gib": 32.0,
        "cost_mode": "owned_power",
        "role": "canary_verifier_hedge",
        "remote_dir": "/var/lib/axon-forge-canary/models/qwen3.8-fusen",
        "remote_telemetry_dir": "/var/lib/axon-forge-canary/telemetry",
        "read_only": True,
    },
    "gcp_rtx_pro_6000": {
        "node_id": "gcp_rtx_pro_6000",
        "host": "",
        "device": "cuda",
        "gpu": "RTX PRO 6000 Blackwell",
        "vram_gib": 96.0,
        "cost_mode": "cloud_metered",
        "hourly_usd": GCP_USD_HR_DEFAULT,
        "role": "burst_sm120_trainer_ablation",
        "remote_dir": "/var/lib/axon-gcp-burst",
        "remote_telemetry_dir": "/var/lib/axon-gcp-burst/telemetry",
        "read_only": False,
        "key_path": str(DEFAULT_GCP_KEY_PATH),
    },
}

VALID_PEER_IDS = ("evo", "megapc_5090", "gcp_rtx_pro_6000")

CommandExecutor = Callable[[list[str], int], dict[str, Any]]


# ── Time & Atomic File Helpers ───────────────────────────────────────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def parse_now_et(now_et: str | dt.datetime | None = None) -> dt.datetime:
    """Parse an ISO timestamp or datetime into an America/New_York aware datetime.

    Naive ISO strings are interpreted directly in America/New_York so deterministic
    unit tests can pass e.g. ``2026-12-04T03:50:00`` or ``2026-12-04T03:50:00-05:00``.
    """
    if now_et is None:
        return utc_now().astimezone(ET_TZ)
    if isinstance(now_et, dt.datetime):
        if now_et.tzinfo is None:
            return now_et.replace(tzinfo=ET_TZ)
        return now_et.astimezone(ET_TZ)
    raw = str(now_et).strip()
    if not raw:
        return utc_now().astimezone(ET_TZ)
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=ET_TZ)
    return parsed.astimezone(ET_TZ)


def format_et(ts: dt.datetime) -> str:
    et = ts.astimezone(ET_TZ)
    tz_label = et.tzname() or "ET"
    return f"{et.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def format_utc_iso(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        if not path.is_file():
            return rows
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return rows
    return rows


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> tuple[str, int]:
    """Return ``(hex_sha256, size_bytes)`` for ``path``."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(SHA256_RE.match(val.strip().lower()))


def is_exact_zero_wrong_acc(val: Any) -> bool:
    """True strictly for integer/float 0 (never bool, None, or nonzero)."""
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, int):
        return val == 0
    if isinstance(val, float):
        return val == 0.0
    return False


def gcp_hourly_usd(env: dict[str, str] | None = None) -> float:
    env = os.environ if env is None else env
    raw = (env.get(GCP_USD_HR_ENV) or "").strip()
    if not raw:
        return GCP_USD_HR_DEFAULT
    try:
        val = float(raw)
    except ValueError:
        return GCP_USD_HR_DEFAULT
    return val if val >= 0.0 and val == val else GCP_USD_HR_DEFAULT


# ── Fleet Node Config Loader ─────────────────────────────────────────────────


def load_fleet_nodes(
    fleet_config_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load canonical peer node configs merged with optional `/etc/axon-forge/fleet_nodes.json`."""
    env = os.environ if env is None else env
    nodes: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_PEER_NODES.items()}
    cfg_path = fleet_config_path if fleet_config_path is not None else DEFAULT_FLEET_CONFIG
    raw = _read_json(cfg_path)
    if raw:
        src = raw.get("nodes") if isinstance(raw.get("nodes"), dict) else raw
        if isinstance(src, dict):
            for nid in VALID_PEER_IDS:
                override = src.get(nid)
                if isinstance(override, dict):
                    nodes[nid].update(override)

    # Environment overrides for GCP key/host/rate
    env_host = (env.get("GCP_RTX6000_HOST") or "").strip()
    if env_host:
        nodes["gcp_rtx_pro_6000"]["host"] = env_host
    env_key = (env.get("GCP_RTX6000_KEY_PATH") or "").strip()
    if env_key:
        nodes["gcp_rtx_pro_6000"]["key_path"] = env_key
    nodes["gcp_rtx_pro_6000"]["hourly_usd"] = gcp_hourly_usd(env)
    return nodes


# ── Evo Hard Blackout Guard (03:50 - 07:05 America/New_York) ─────────────────


def check_evo_blackout_et(now_et: dt.datetime) -> dict[str, Any]:
    """Evaluate `evo` hard blackout window `[03:50, 07:05)` America/New_York.

    Boundary contract:
      - `03:49 ET` -> allowed (`in_blackout=False`)
      - `03:50 ET` -> blocked (`in_blackout=True`)
      - `05:30 ET` -> blocked (`in_blackout=True`)
      - `07:04 ET` -> blocked (`in_blackout=True`)
      - `07:05 ET` -> allowed (`in_blackout=False`)
    """
    et = now_et.astimezone(ET_TZ)
    mins = et.hour * 60 + et.minute
    in_window = EVO_BLACKOUT_START_MIN <= mins < EVO_BLACKOUT_END_MIN

    if in_window:
        clear_dt = et.replace(hour=7, minute=5, second=0, microsecond=0)
        secs_until_clear = max(0, int((clear_dt - et).total_seconds()))
        return {
            "in_blackout": True,
            "window_et": "03:50-07:05 ET",
            "now_et": format_et(et),
            "seconds_until_clear": secs_until_clear,
            "seconds_until_blackout": 0,
            "reason": "Inside evo hard blackout window (03:50-07:05 ET); refusing all SSH/rsync/reload.",
        }

    next_start = et.replace(hour=3, minute=50, second=0, microsecond=0)
    if mins >= EVO_BLACKOUT_START_MIN:
        next_start += dt.timedelta(days=1)
    secs_until_blackout = max(0, int((next_start - et).total_seconds()))
    return {
        "in_blackout": False,
        "window_et": "03:50-07:05 ET",
        "now_et": format_et(et),
        "seconds_until_clear": 0,
        "seconds_until_blackout": secs_until_blackout,
        "reason": "Outside evo blackout window (03:50-07:05 ET).",
    }


# ── Eval Receipt & Manifest Builder ──────────────────────────────────────────


def _find_qwen38_eval_receipt(
    ckpt_path: Path,
    looped_ledger_path: Path | None = None,
    explicit_receipt_path: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Locate the eval receipt attesting `wrong_acc` for `qwen3.8-fusen`."""
    candidates: list[Path] = []
    if explicit_receipt_path is not None:
        candidates.append(explicit_receipt_path)
    candidates.append(ckpt_path.parent / "eval_receipt.json")
    try:
        resolved = ckpt_path.resolve()
        if resolved.parent != ckpt_path.parent:
            candidates.append(resolved.parent / "eval_receipt.json")
    except OSError:
        pass

    for cand in candidates:
        rec = _read_json(cand)
        if rec is not None:
            return rec, str(cand)

    ledger_p = looped_ledger_path if looped_ledger_path is not None else DEFAULT_LOOPED_LEDGER
    rows = _read_jsonl(ledger_p)
    for row in reversed(rows):
        em = row.get("eval_metrics")
        if isinstance(em, dict) and "wrong_acc" in em:
            return {
                "wrong_acc": em.get("wrong_acc"),
                "direct_parity": em.get("direct_parity"),
                "gate_passed": row.get("gate_passed"),
                "cycle_id": row.get("cycle_id"),
                "ts": row.get("ts"),
                "candidate_pass_at_1": em.get("candidate_pass_at_1"),
            }, str(ledger_p)
    return None, None


def _find_inkling_eval_receipt(
    ckpt_path: Path,
    explicit_receipt_path: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    candidates: list[Path] = []
    if explicit_receipt_path is not None:
        candidates.append(explicit_receipt_path)
    candidates.append(ckpt_path.parent / "eval_receipt.json")
    try:
        resolved = ckpt_path.resolve()
        if resolved.parent != ckpt_path.parent:
            candidates.append(resolved.parent / "eval_receipt.json")
    except OSError:
        pass
    for cand in candidates:
        rec = _read_json(cand)
        if rec is not None:
            return rec, str(cand)
    return None, None


def _bundle_digest(files: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for item in sorted(files, key=lambda x: str(x.get("logical_name") or "")):
        line = f"{item.get('logical_name')}:{item.get('sha256')}:{item.get('size_bytes')}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _build_looped_model_artifact(
    *,
    artifact_id: str,
    version_prefix: str,
    ckpt_path: Path,
    mem_bank_path: Path,
    receipt: dict[str, Any] | None,
    receipt_source: str | None,
    allow_pending: bool = False,
) -> dict[str, Any]:
    """Hash and gate-verify a looped model release (`qwen3.8-fusen` or `inkling-fusen`)."""
    if not ckpt_path.is_file():
        if allow_pending:
            return {
                "artifact_id": artifact_id,
                "status": "pending_first_train",
                "version_tag": f"{version_prefix}-pending",
                "sync_eligible": False,
                "gate_passed": None,
                "wrong_acc": None,
                "attestation_source": None,
                "files": [],
                "total_bytes": 0,
                "bundle_sha256": None,
                "gate_reasons": ["checkpoint_not_yet_trained"],
            }
        return {
            "artifact_id": artifact_id,
            "status": "missing_artifact",
            "version_tag": f"{version_prefix}-missing",
            "sync_eligible": False,
            "gate_passed": False,
            "wrong_acc": None,
            "attestation_source": receipt_source,
            "files": [],
            "total_bytes": 0,
            "bundle_sha256": None,
            "gate_reasons": [f"missing_checkpoint:{ckpt_path}"],
        }

    files: list[dict[str, Any]] = []
    reasons: list[str] = []

    resolved_ckpt = ckpt_path.resolve()
    ckpt_sha, ckpt_size = sha256_file(resolved_ckpt)
    files.append(
        {
            "role": "checkpoint",
            "logical_name": resolved_ckpt.name,
            "symlink_name": "ckpt.safetensors",
            "local_path": str(ckpt_path),
            "resolved_path": str(resolved_ckpt),
            "sha256": ckpt_sha,
            "size_bytes": ckpt_size,
        }
    )

    # Resolve repo memory bank (explicit path or sibling next to resolved ckpt)
    bank_cand = mem_bank_path
    if not bank_cand.is_file():
        sibling = resolved_ckpt.parent / "axon_repo_mem_bank.safetensors"
        if sibling.is_file():
            bank_cand = sibling

    if bank_cand.is_file():
        resolved_bank = bank_cand.resolve()
        bank_sha, bank_size = sha256_file(resolved_bank)
        files.append(
            {
                "role": "repo_mem_bank",
                "logical_name": "axon_repo_mem_bank.safetensors",
                "symlink_name": "axon_repo_mem_bank.safetensors",
                "local_path": str(bank_cand),
                "resolved_path": str(resolved_bank),
                "sha256": bank_sha,
                "size_bytes": bank_size,
            }
        )
    else:
        reasons.append(f"missing_repo_mem_bank:{mem_bank_path}")

    # Validate SHA-256 and non-empty files
    for f in files:
        if not is_valid_sha256(f.get("sha256")):
            reasons.append(f"missing_or_invalid_sha256:{f.get('logical_name')}")
        if int(f.get("size_bytes") or 0) <= 0:
            reasons.append(f"empty_artifact_file:{f.get('logical_name')}")

    # Hard fail-closed WrongAcc == 0 attestation check
    wrong_acc = None
    direct_parity = None
    if receipt is None:
        reasons.append("missing_eval_receipt_wrong_acc_unattested")
    else:
        wrong_acc = receipt.get("wrong_acc")
        direct_parity = receipt.get("direct_parity")
        if not is_exact_zero_wrong_acc(wrong_acc):
            reasons.append(f"wrong_acc_gate_failed:{wrong_acc}")
        if receipt.get("gate_passed") is False:
            reasons.append("eval_receipt_gate_passed_false")

    total_bytes = sum(int(f["size_bytes"]) for f in files)
    bundle_sha = _bundle_digest(files) if files else None
    gate_ok = len(reasons) == 0

    return {
        "artifact_id": artifact_id,
        "status": "ready" if gate_ok else "blocked_eval_gate",
        "version_tag": f"{version_prefix}-{ckpt_sha[:8]}",
        "sync_eligible": gate_ok,
        "gate_passed": gate_ok,
        "wrong_acc": wrong_acc,
        "direct_parity": direct_parity,
        "attestation_source": receipt_source,
        "files": files,
        "total_bytes": total_bytes,
        "bundle_sha256": bundle_sha,
        "gate_reasons": reasons,
    }


def _build_editswap_lora_artifact(
    *,
    adapters_dir: Path,
    last_deployed_shas_path: Path,
) -> dict[str, Any]:
    """Inspect active promoted EditSwap/RLCD LoRA adapter and cross-check SHA-256 + WrongAcc == 0."""
    active_manifest_path = adapters_dir / "active_manifest.json"
    active_manifest = _read_json(active_manifest_path)
    deployed_shas = _read_json(last_deployed_shas_path) or {}
    editswap_deployed_sha = str(deployed_shas.get("editswap_active") or "").strip() or None

    if active_manifest is None and editswap_deployed_sha is None:
        return {
            "artifact_id": "editswap_lora",
            "status": "pending_first_train",
            "version_tag": "editswap-lora-pending",
            "sync_eligible": False,
            "gate_passed": None,
            "wrong_acc": None,
            "attestation_source": None,
            "files": [],
            "total_bytes": 0,
            "bundle_sha256": None,
            "editswap_deployed_sha": None,
            "gate_reasons": ["no_active_editswap_adapter"],
        }

    reasons: list[str] = []
    files: list[dict[str, Any]] = []
    wrong_acc = active_manifest.get("wrong_acc") if active_manifest else None
    manifest_sha = str((active_manifest or {}).get("adapter_sha256") or "").strip().lower() or None

    # Locate safetensors weight file under active link or release_dir
    adapter_dir: Path | None = None
    if active_manifest:
        for key in ("active_link", "release_dir"):
            cand = active_manifest.get(key)
            if isinstance(cand, str) and Path(cand).exists():
                adapter_dir = Path(cand).resolve()
                break
    if adapter_dir is None:
        fallback = adapters_dir / "rlcd-lora-active"
        if fallback.exists():
            adapter_dir = fallback.resolve()

    weight_path: Path | None = None
    if adapter_dir is not None:
        direct_st = adapter_dir / "adapter_model.safetensors"
        if direct_st.is_file():
            weight_path = direct_st
        else:
            st_files = sorted(adapter_dir.glob("*.safetensors"))
            if st_files:
                weight_path = st_files[0]

    file_sha: str | None = None
    if weight_path is not None and weight_path.is_file():
        file_sha, size_bytes = sha256_file(weight_path)
        files.append(
            {
                "role": "lora_adapter",
                "logical_name": weight_path.name,
                "symlink_name": "adapter_model.safetensors",
                "local_path": str(weight_path),
                "resolved_path": str(weight_path.resolve()),
                "sha256": file_sha,
                "size_bytes": size_bytes,
            }
        )
        if not is_valid_sha256(file_sha):
            reasons.append("missing_or_invalid_sha256:adapter_model.safetensors")
        if size_bytes <= 0:
            reasons.append("empty_artifact_file:adapter_model.safetensors")
    else:
        if is_valid_sha256(manifest_sha):
            file_sha = manifest_sha
        elif is_valid_sha256(editswap_deployed_sha):
            file_sha = editswap_deployed_sha
        else:
            reasons.append("missing_editswap_adapter_weights_and_sha256")

    if active_manifest is None:
        reasons.append("missing_active_manifest_wrong_acc_unattested")
    else:
        if not is_exact_zero_wrong_acc(wrong_acc):
            reasons.append(f"wrong_acc_gate_failed:{wrong_acc}")
        if manifest_sha is not None and not is_valid_sha256(manifest_sha):
            reasons.append("invalid_manifest_adapter_sha256")

    effective_sha = file_sha or manifest_sha or editswap_deployed_sha or ""
    tag_suffix = effective_sha[:8] if effective_sha else "invalid"
    total_bytes = sum(int(f["size_bytes"]) for f in files)
    bundle_sha = _bundle_digest(files) if files else (effective_sha if is_valid_sha256(effective_sha) else None)
    gate_ok = len(reasons) == 0 and bool(effective_sha) and is_valid_sha256(effective_sha)

    return {
        "artifact_id": "editswap_lora",
        "status": "ready" if gate_ok else "blocked_eval_gate",
        "version_tag": f"editswap-lora-{tag_suffix}",
        "sync_eligible": gate_ok,
        "gate_passed": gate_ok,
        "wrong_acc": wrong_acc,
        "attestation_source": str(active_manifest_path) if active_manifest else str(last_deployed_shas_path),
        "cycle_id": (active_manifest or {}).get("cycle_id"),
        "manifest_adapter_sha256": manifest_sha,
        "editswap_deployed_sha": editswap_deployed_sha,
        "files": files,
        "total_bytes": total_bytes,
        "bundle_sha256": bundle_sha,
        "gate_reasons": reasons,
    }


def validate_artifact_for_sync(artifact: dict[str, Any]) -> tuple[bool, list[str]]:
    """Hard fail-closed check before publishing or syncing any artifact."""
    errors: list[str] = []
    if not isinstance(artifact, dict):
        return False, ["artifact_not_dict"]
    if artifact.get("status") != "ready":
        errors.append(f"status_not_ready:{artifact.get('status')}")
    if artifact.get("gate_passed") is not True:
        errors.append("gate_passed_not_true")
    if not is_exact_zero_wrong_acc(artifact.get("wrong_acc")):
        errors.append(f"wrong_acc_must_be_zero:{artifact.get('wrong_acc')}")
    files = artifact.get("files") or []
    if not files:
        errors.append("no_files_in_artifact")
    for f in files:
        if not is_valid_sha256(f.get("sha256")):
            errors.append(f"missing_sha256:{f.get('logical_name')}")
        if int(f.get("size_bytes") or 0) <= 0:
            errors.append(f"zero_size_file:{f.get('logical_name')}")
    if not is_valid_sha256(artifact.get("bundle_sha256")):
        errors.append("missing_bundle_sha256")
    return len(errors) == 0, errors


def build_release_manifest(
    *,
    now_et: dt.datetime | None = None,
    qwen38_ckpt_path: Path = DEFAULT_QWEN38_CKPT,
    qwen38_bank_path: Path = DEFAULT_QWEN38_BANK,
    qwen38_receipt_path: Path | None = None,
    inkling_ckpt_path: Path = DEFAULT_INKLING_CKPT,
    inkling_bank_path: Path = DEFAULT_INKLING_BANK,
    inkling_receipt_path: Path | None = None,
    adapters_dir: Path = DEFAULT_ADAPTERS_DIR,
    last_deployed_shas_path: Path = DEFAULT_LAST_DEPLOYED_SHAS,
    looped_ledger_path: Path = DEFAULT_LOOPED_LEDGER,
    out_dir: Path | None = DEFAULT_TELEMETRY_DIR,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Scan local promoted artifacts on `gpumaster`, hash them, enforce fail-closed
    `WrongAcc == 0` + SHA-256 gates, and atomically write `fleet_release_manifest.json`
    ONLY when publishable.
    """
    now = parse_now_et(now_et)
    qwen_receipt, qwen_src = _find_qwen38_eval_receipt(
        qwen38_ckpt_path,
        looped_ledger_path=looped_ledger_path,
        explicit_receipt_path=qwen38_receipt_path,
    )
    qwen38 = _build_looped_model_artifact(
        artifact_id="qwen3.8-fusen",
        version_prefix="qwen3.8-fusen-v5",
        ckpt_path=qwen38_ckpt_path,
        mem_bank_path=qwen38_bank_path,
        receipt=qwen_receipt,
        receipt_source=qwen_src,
        allow_pending=False,
    )

    ink_receipt, ink_src = _find_inkling_eval_receipt(
        inkling_ckpt_path,
        explicit_receipt_path=inkling_receipt_path,
    )
    inkling = _build_looped_model_artifact(
        artifact_id="inkling-fusen",
        version_prefix="inkling-fusen-v1",
        ckpt_path=inkling_ckpt_path,
        mem_bank_path=inkling_bank_path,
        receipt=ink_receipt,
        receipt_source=ink_src,
        allow_pending=True,
    )

    editswap = _build_editswap_lora_artifact(
        adapters_dir=adapters_dir,
        last_deployed_shas_path=last_deployed_shas_path,
    )

    artifacts = {
        "qwen3.8-fusen": qwen38,
        "inkling-fusen": inkling,
        "editswap_lora": editswap,
    }

    gate_violations: list[str] = []
    for aid, art in artifacts.items():
        if art["status"] == "pending_first_train":
            continue
        ok, errs = validate_artifact_for_sync(art)
        if not ok:
            gate_violations.extend(f"{aid}:{e}" for e in errs)

    # Primary qwen3.8-fusen must be ready and zero gate violations across all present artifacts
    publishable = (qwen38["status"] == "ready") and (len(gate_violations) == 0)

    # Deterministic release digest across all ready artifacts
    ready_parts = [
        f"{aid}:{art['version_tag']}:{art['bundle_sha256']}"
        for aid, art in sorted(artifacts.items())
        if art["status"] == "ready"
    ]
    manifest_sha = hashlib.sha256("\n".join(ready_parts).encode("utf-8")).hexdigest() if ready_parts else None

    manifest_path = (out_dir / "fleet_release_manifest.json") if out_dir is not None else None
    manifest: dict[str, Any] = {
        "schema": SCHEMA_MANIFEST,
        "hub_node": "gpumaster",
        "generated_utc": format_utc_iso(now),
        "generated_et": format_et(now),
        "publishable": publishable,
        "published": False,
        "status": "published" if publishable else "refused_fail_closed",
        "manifest_sha256": manifest_sha,
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "gate_violations": gate_violations,
        "artifacts": artifacts,
    }

    if write_manifest and manifest_path is not None:
        if publishable:
            manifest["published"] = True
            _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        else:
            # Fail-closed: NEVER overwrite a previously valid manifest with a failed-gate release
            manifest["published"] = False

    return manifest


# ── Canary Receipt Verification (`megapc_5090`) ──────────────────────────────


def verify_canary_receipt(receipt: dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Validate an off-box canary receipt: requires `WrongAcc == 0` AND `direct_parity == 1.0`."""
    if not isinstance(receipt, dict):
        return False, ["missing_canary_receipt"]
    reasons: list[str] = []
    wrong_acc = receipt.get("wrong_acc")
    if not is_exact_zero_wrong_acc(wrong_acc):
        reasons.append(f"canary_wrong_acc_nonzero:{wrong_acc}")
    parity = receipt.get("direct_parity")
    if isinstance(parity, bool) or not isinstance(parity, (int, float)) or float(parity) != 1.0:
        reasons.append(f"canary_direct_parity_not_1.0:{parity}")
    status = str(receipt.get("status") or "ok").strip().lower()
    if status not in ("ok", "pass", "passed", "verified"):
        reasons.append(f"canary_status_failed:{status}")
    return len(reasons) == 0, reasons


# ── Default Subprocess Command Executor ──────────────────────────────────────


def _default_executor(cmd: list[str], timeout_s: int) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[-2000:],
            "stderr": (proc.stderr or "")[-2000:],
            "elapsed_s": round(time.monotonic() - t0, 3),
            "cmd": cmd,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": 124,
            "stdout": "",
            "stderr": f"timeout after {timeout_s}s: {exc}",
            "elapsed_s": round(time.monotonic() - t0, 3),
            "cmd": cmd,
        }
    except OSError as exc:
        return {
            "ok": False,
            "returncode": 127,
            "stdout": "",
            "stderr": str(exc),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "cmd": cmd,
        }


# ── Per-Node Sync Plan Builders & Executors ──────────────────────────────────


def _ssh_base_cmd(host: str, key_path: Path | None = None, connect_timeout: int = 8) -> list[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={connect_timeout}"]
    if key_path is not None:
        cmd.extend(["-i", str(key_path), "-o", "IdentitiesOnly=yes"])
    cmd.append(host)
    return cmd


def _rsync_ssh_transport(key_path: Path | None = None, connect_timeout: int = 8) -> str:
    parts = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={connect_timeout}"]
    if key_path is not None:
        parts.extend(["-i", shlex.quote(str(key_path)), "-o", "IdentitiesOnly=yes"])
    return " ".join(parts)


def _build_atomic_swap_shell(
    remote_dir: str,
    version_tag: str,
    files: list[dict[str, Any]],
) -> str:
    """Build remote shell snippet: verify `sha256sum -c`, move staged files to immutable
    release dir, preserve `prev_ckpt.safetensors`, and atomically swap active symlinks."""
    rdir = shlex.quote(remote_dir)
    stage = shlex.quote(f"{remote_dir}/staging/{version_tag}")
    rel = shlex.quote(f"{remote_dir}/releases/{version_tag}")
    checksum_lines = "\n".join(f"{f['sha256']}  {f['logical_name']}" for f in files)
    lines = [
        "set -euo pipefail",
        f"mkdir -p {stage} {rel}",
        f"cat <<'EOF' > {stage}/SHA256SUMS",
        checksum_lines,
        "EOF",
        f"(cd {stage} && sha256sum -c SHA256SUMS)",
    ]
    for f in files:
        lname = shlex.quote(f["logical_name"])
        sname = shlex.quote(f["symlink_name"])
        prev_name = shlex.quote(f"prev_{f['symlink_name']}")
        lines.extend(
            [
                f"mv -f {stage}/{lname} {rel}/{lname}",
                f"if [ -e {rdir}/{sname} ] || [ -L {rdir}/{sname} ]; then "
                f"prev_target=$(readlink -f {rdir}/{sname}); "
                f"ln -sfn \"$prev_target\" {rdir}/.{prev_name}.tmp && "
                f"mv -Tf {rdir}/.{prev_name}.tmp {rdir}/{prev_name}; fi",
                f"ln -sfn {rel}/{lname} {rdir}/.{sname}.new && mv -Tf {rdir}/.{sname}.new {rdir}/{sname}",
            ]
        )
    lines.append(f"mv -f {stage}/SHA256SUMS {rel}/SHA256SUMS")
    return "\n".join(lines)


def _build_stage_and_verify_only_shell(
    remote_dir: str,
    version_tag: str,
    files: list[dict[str, Any]],
) -> str:
    """Stage + `sha256sum -c` verification WITHOUT touching production symlinks."""
    stage = shlex.quote(f"{remote_dir}/staging/{version_tag}")
    checksum_lines = "\n".join(f"{f['sha256']}  {f['logical_name']}" for f in files)
    return "\n".join(
        [
            "set -euo pipefail",
            f"mkdir -p {stage}",
            f"cat <<'EOF' > {stage}/SHA256SUMS",
            checksum_lines,
            "EOF",
            f"(cd {stage} && sha256sum -c SHA256SUMS)",
        ]
    )


def _execute_command_plan(
    commands: list[dict[str, Any]],
    executor: CommandExecutor,
) -> tuple[bool, list[dict[str, Any]]]:
    receipts: list[dict[str, Any]] = []
    for step in commands:
        res = executor(step["argv"], int(step.get("timeout_s") or 300))
        receipts.append({"step": step["name"], **res})
        if not res.get("ok"):
            return False, receipts
    return True, receipts


def sync_evo_node(
    manifest: dict[str, Any],
    node_cfg: dict[str, Any],
    *,
    now_et: dt.datetime,
    apply: bool = False,
    executor: CommandExecutor | None = None,
) -> dict[str, Any]:
    """Plan or execute atomic SHA-256 verified sync to `evo` (strictly respecting 03:50-07:05 ET blackout)."""
    blackout = check_evo_blackout_et(now_et)
    base: dict[str, Any] = {
        "node_id": "evo",
        "host": node_cfg.get("host", "evo"),
        "gpu": node_cfg.get("gpu", "AMD gfx1151 (Vulkan)"),
        "vram_gib": node_cfg.get("vram_gib", 96.0),
        "blackout": blackout,
        "apply_requested": apply,
        "executed": False,
        "commands": [],
        "execution_receipts": [],
    }

    # HARD BLACKOUT GUARD — checked BEFORE any manifest/SSH logic!
    if blackout["in_blackout"]:
        base["status"] = "deferred_blackout_et"
        base["reason"] = blackout["reason"]
        return base

    if not manifest.get("publishable"):
        base["status"] = "blocked_manifest_gate"
        base["reason"] = f"Manifest refused fail-closed: {manifest.get('gate_violations')}"
        return base

    qwen = manifest["artifacts"]["qwen3.8-fusen"]
    ok, errs = validate_artifact_for_sync(qwen)
    if not ok:
        base["status"] = "blocked_artifact_gate"
        base["reason"] = "; ".join(errs)
        return base

    host = str(node_cfg.get("host") or "evo")
    remote_dir = str(node_cfg.get("remote_dir") or "/var/lib/axon-forge-evo/models/qwen3.8-fusen")
    version_tag = qwen["version_tag"]
    stage_dir = f"{remote_dir}/staging/{version_tag}"
    files = qwen["files"]

    commands: list[dict[str, Any]] = [
        {
            "name": "mkdir_staging",
            "argv": _ssh_base_cmd(host) + [f"mkdir -p {shlex.quote(stage_dir)} {shlex.quote(remote_dir + '/releases/' + version_tag)}"],
            "timeout_s": 30,
        }
    ]
    for f in files:
        commands.append(
            {
                "name": f"rsync_{f['role']}",
                "argv": [
                    "rsync",
                    "-az",
                    "--partial",
                    "--checksum",
                    "-e",
                    _rsync_ssh_transport(),
                    f["resolved_path"],
                    f"{host}:{stage_dir}/{f['logical_name']}",
                ],
                "timeout_s": 600,
            }
        )
    commands.append(
        {
            "name": "sha256_verify_and_atomic_symlink_flip",
            "argv": _ssh_base_cmd(host) + [_build_atomic_swap_shell(remote_dir, version_tag, files)],
            "timeout_s": 120,
        }
    )

    base["version_tag"] = version_tag
    base["remote_dir"] = remote_dir
    base["rollback_preserved"] = "prev_ckpt.safetensors"
    base["commands"] = commands

    if not apply:
        base["status"] = "planned_dry_run"
        base["reason"] = "Outside 03:50-07:05 ET blackout; atomic SHA-256 sync plan ready (dry-run)."
        return base

    run_ok, receipts = _execute_command_plan(commands, executor or _default_executor)
    base["executed"] = True
    base["execution_receipts"] = receipts
    base["status"] = "synced_verified" if run_ok else "sync_failed"
    base["reason"] = (
        f"Synced {version_tag} to {host} with sha256sum -c + atomic symlink flip."
        if run_ok
        else f"Sync step failed on {host}; production symlink left untouched."
    )
    return base


def sync_megapc_node(
    manifest: dict[str, Any],
    node_cfg: dict[str, Any],
    *,
    enable_megapc_sync: bool = False,
    canary_receipt: dict[str, Any] | None = None,
    apply: bool = False,
    executor: CommandExecutor | None = None,
) -> dict[str, Any]:
    """Strict read-only/opt-in guard for `megapc_5090` (`megapc-wsl`, RTX 5090 32 GB)."""
    base: dict[str, Any] = {
        "node_id": "megapc_5090",
        "host": node_cfg.get("host", "megapc-wsl"),
        "gpu": node_cfg.get("gpu", "RTX 5090"),
        "vram_gib": node_cfg.get("vram_gib", 32.0),
        "enable_megapc_sync": bool(enable_megapc_sync),
        "apply_requested": apply,
        "executed": False,
        "mutated": False,
        "promoted": False,
        "commands": [],
        "execution_receipts": [],
    }

    # READ-ONLY / OPT-IN LOCK BY DEFAULT
    if not enable_megapc_sync:
        base["status"] = "skipped_readonly_guard"
        base["mode"] = "pull_manifest_only"
        base["reason"] = (
            "Read-only guard active (default). Pass --enable-megapc-sync or "
            f"{MEGAPC_OPT_IN_ENV}=1 to stage and canary-verify adapters on megapc-wsl."
        )
        return base

    if not manifest.get("publishable"):
        base["status"] = "blocked_manifest_gate"
        base["reason"] = f"Manifest refused fail-closed: {manifest.get('gate_violations')}"
        return base

    qwen = manifest["artifacts"]["qwen3.8-fusen"]
    ok, errs = validate_artifact_for_sync(qwen)
    if not ok:
        base["status"] = "blocked_artifact_gate"
        base["reason"] = "; ".join(errs)
        return base

    host = str(node_cfg.get("host") or "megapc-wsl")
    remote_dir = str(node_cfg.get("remote_dir") or "/var/lib/axon-forge-canary/models/qwen3.8-fusen")
    version_tag = qwen["version_tag"]
    stage_dir = f"{remote_dir}/staging/{version_tag}"
    files = list(qwen["files"])

    # Also include editswap_lora if ready
    editswap = manifest["artifacts"].get("editswap_lora") or {}
    if editswap.get("sync_eligible") and editswap.get("files"):
        files.extend(editswap["files"])

    canary_ok, canary_reasons = verify_canary_receipt(canary_receipt)
    base["canary_verified"] = canary_ok
    base["canary_reasons"] = canary_reasons
    base["version_tag"] = version_tag
    base["remote_dir"] = remote_dir

    # Always stage + verify SHA-256 first
    commands: list[dict[str, Any]] = [
        {
            "name": "mkdir_staging",
            "argv": _ssh_base_cmd(host) + [f"mkdir -p {shlex.quote(stage_dir)}"],
            "timeout_s": 30,
        }
    ]
    for f in files:
        commands.append(
            {
                "name": f"rsync_{f['role']}",
                "argv": [
                    "rsync",
                    "-az",
                    "--partial",
                    "--checksum",
                    "-e",
                    _rsync_ssh_transport(),
                    f["resolved_path"],
                    f"{host}:{stage_dir}/{f['logical_name']}",
                ],
                "timeout_s": 600,
            }
        )

    if canary_ok:
        commands.append(
            {
                "name": "sha256_verify_and_promote_after_canary",
                "argv": _ssh_base_cmd(host) + [_build_atomic_swap_shell(remote_dir, version_tag, files)],
                "timeout_s": 120,
            }
        )
    else:
        commands.append(
            {
                "name": "sha256_verify_staging_only_awaiting_canary",
                "argv": _ssh_base_cmd(host) + [_build_stage_and_verify_only_shell(remote_dir, version_tag, files)],
                "timeout_s": 120,
            }
        )

    base["commands"] = commands

    # If a canary receipt WAS supplied and FAILED (WrongAcc != 0 or direct_parity != 1.0),
    # block promotion explicitly!
    if canary_receipt is not None and not canary_ok:
        base["status"] = "blocked_canary_gate"
        base["reason"] = f"Off-box canary receipt failed gate: {'; '.join(canary_reasons)}"
        return base

    if not apply:
        base["status"] = "planned_dry_run" if canary_ok else "planned_stage_awaiting_canary"
        base["reason"] = (
            "Opt-in enabled & canary receipt verified (WrongAcc==0, direct_parity==1.0); promotion plan ready (dry-run)."
            if canary_ok
            else "Opt-in enabled; staging+SHA-256 plan ready, prod promotion gated on off-box canary receipt (WrongAcc==0, direct_parity==1.0)."
        )
        return base

    run_ok, receipts = _execute_command_plan(commands, executor or _default_executor)
    base["executed"] = True
    base["mutated"] = run_ok
    base["execution_receipts"] = receipts
    if not run_ok:
        base["status"] = "sync_failed"
        base["reason"] = "Stage/verify command failed on megapc-wsl."
        return base

    if canary_ok:
        base["promoted"] = True
        base["status"] = "synced_canary_verified"
        base["reason"] = f"Staged, SHA-256 verified, and promoted {version_tag} after passing canary gate."
    else:
        base["promoted"] = False
        base["status"] = "staged_awaiting_canary"
        base["reason"] = f"Staged & SHA-256 verified {version_tag}; prod symlink held until canary receipt passes WrongAcc==0 & direct_parity==1.0."
    return base


def count_local_verified_pairs(
    *,
    looped_state_path: Path = DEFAULT_LOOPED_STATE,
    looped_data_dir: Path = DEFAULT_LOOPED_DATA_DIR,
    sync_state_path: Path | None = None,
) -> dict[str, Any]:
    """Count new verified pairs since the last GCP burst (AGY + Loopgate + Superopt + Curriculum)."""
    sources = {
        "loopgate_mined": looped_data_dir / "nightly_rsi_mined.jsonl",
        "superopt_wins": looped_data_dir / "superopt_wins_dapo.jsonl",
        "superopt_gpu_wins": looped_data_dir / "superopt_gpu_wins_dapo.jsonl",
        "curriculum_opt": looped_data_dir / "compiler_curriculum" / "compiler_curriculum_opt_dapo.jsonl",
        "curriculum_repair": looped_data_dir / "compiler_curriculum" / "compiler_curriculum_repair_multiturn.jsonl",
        "agy_escalations": DEFAULT_TELEMETRY_DIR / "agy_escalations.jsonl",
    }
    per_source: dict[str, int] = {}
    total_available = 0
    for name, path in sources.items():
        cnt = 0
        try:
            if path.is_file():
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.strip().startswith("{"):
                            cnt += 1
        except OSError:
            cnt = 0
        per_source[name] = cnt
        total_available += cnt

    # Fallback/baseline from looped_v5_rsi_state.json if data dir is empty
    state = _read_json(looped_state_path) or {}
    if total_available == 0 and isinstance(state.get("last_mined_count"), int):
        total_available = int(state["last_mined_count"])

    last_burst_count = 0
    if sync_state_path is not None:
        sstate = _read_json(sync_state_path) or {}
        last_burst_count = int(sstate.get("gcp_last_burst_pair_count") or 0)

    new_pairs = max(0, total_available - last_burst_count)
    return {
        "new_verified_pairs": new_pairs,
        "total_verified_pairs": total_available,
        "last_burst_pair_count": last_burst_count,
        "per_source": per_source,
    }


def gcp_setup_instructions(key_path: Path) -> list[str]:
    """Exact 2-line setup instructions to activate `gcp_rtx_pro_6000` once SSH key is provisioned."""
    return [
        f"1. Install key (`chmod 600 {key_path}`) and set `export GCP_RTX6000_HOST=<user@gcp-ip>` (or add `gcp_rtx_pro_6000.host` to `/etc/axon-forge/fleet_nodes.json`).",
        f"2. Trigger burst when ready: `python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/fleet_rsi_sync.py --nodes gcp_rtx_pro_6000 --gcp-key-path {key_path} --apply`.",
    ]


def sync_gcp_burst_node(
    manifest: dict[str, Any],
    node_cfg: dict[str, Any],
    *,
    now_et: dt.datetime,
    gcp_key_path: Path | None = None,
    gcp_host: str | None = None,
    watermark: int = DEFAULT_GCP_WATERMARK,
    max_minutes: int = DEFAULT_GCP_MAX_MINUTES,
    new_verified_pairs: int | None = None,
    force_burst: bool = False,
    apply: bool = False,
    out_dir: Path = DEFAULT_TELEMETRY_DIR,
    looped_data_dir: Path = DEFAULT_LOOPED_DATA_DIR,
    executor: CommandExecutor | None = None,
) -> dict[str, Any]:
    """Key-gated & watermark-gated SM120 burst trainer on `gcp_rtx_pro_6000` ($0 idle burn)."""
    key_path = gcp_key_path if gcp_key_path is not None else Path(str(node_cfg.get("key_path") or DEFAULT_GCP_KEY_PATH))
    host = (gcp_host if gcp_host is not None else str(node_cfg.get("host") or "")).strip()
    hourly_usd = float(node_cfg.get("hourly_usd") or GCP_USD_HR_DEFAULT)
    clamped_minutes = max(5, min(180, int(max_minutes)))
    est_max_cost_usd = round((clamped_minutes / 60.0) * hourly_usd, 2)

    base: dict[str, Any] = {
        "node_id": "gcp_rtx_pro_6000",
        "host": host or None,
        "gpu": node_cfg.get("gpu", "RTX PRO 6000 Blackwell"),
        "vram_gib": node_cfg.get("vram_gib", 96.0),
        "hourly_usd": hourly_usd,
        "key_path": str(key_path),
        "key_present": key_path.is_file(),
        "host_configured": bool(host),
        "watermark": int(watermark),
        "max_budget_minutes": clamped_minutes,
        "est_max_cost_usd": est_max_cost_usd,
        "idle_burn_usd": 0.0,
        "auto_stop_guaranteed": True,
        "apply_requested": apply,
        "executed": False,
        "commands": [],
        "execution_receipts": [],
        "setup_instructions": gcp_setup_instructions(key_path),
    }

    # 1. KEY & HOST GATE (clean zero-error awaiting_ssh_key state)
    if not key_path.is_file() or not host:
        missing_parts = []
        if not key_path.is_file():
            missing_parts.append(f"key_missing:{key_path}")
        if not host:
            missing_parts.append("host_missing:GCP_RTX6000_HOST")
        base["status"] = "awaiting_ssh_key"
        base["reason"] = f"Awaiting GCP SSH key/host provisioning ({', '.join(missing_parts)}); $0 idle burn."
        return base

    # 2. WATERMARK GATE ($0 idle hold unless >= watermark or --force-gcp-burst)
    pair_info = (
        {"new_verified_pairs": int(new_verified_pairs), "source": "override"}
        if new_verified_pairs is not None
        else count_local_verified_pairs(
            looped_data_dir=looped_data_dir,
            sync_state_path=out_dir / "fleet_rsi_sync_state.json",
        )
    )
    pairs_avail = int(pair_info["new_verified_pairs"])
    base["new_verified_pairs"] = pairs_avail
    base["force_burst"] = bool(force_burst)

    if pairs_avail < int(watermark) and not force_burst:
        base["status"] = "held_below_watermark"
        base["reason"] = (
            f"Only {pairs_avail}/{watermark} new verified pairs; holding cloud burst at $0 idle burn "
            "(pass --force-gcp-burst to override)."
        )
        return base

    if not manifest.get("publishable"):
        base["status"] = "blocked_manifest_gate"
        base["reason"] = f"Manifest refused fail-closed: {manifest.get('gate_violations')}"
        return base

    # 3. BURST-TRAIN PLAN (upload scrubbed bundle -> SM120 train + Suite A/B/C/D -> WrongAcc==0 -> download -> auto-stop!)
    run_id = f"gcp-burst-{now_et.astimezone(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    remote_root = str(node_cfg.get("remote_dir") or "/var/lib/axon-gcp-burst").rstrip("/")
    remote_run = f"{remote_root}/{run_id}"
    local_download_dir = out_dir / "gcp_burst_inbox" / run_id
    timeout_s = clamped_minutes * 60
    rsync_e = _rsync_ssh_transport(key_path=key_path)

    bundle_sources = [
        ("agy_scrubbed", str(DEFAULT_TELEMETRY_DIR / "agy_escalations.jsonl")),
        ("loopgate_mined", str(looped_data_dir / "nightly_rsi_mined.jsonl")),
        ("superopt_wins", str(looped_data_dir / "superopt_wins_dapo.jsonl")),
        ("superopt_gpu_wins", str(looped_data_dir / "superopt_gpu_wins_dapo.jsonl")),
        ("curriculum_opt", str(looped_data_dir / "compiler_curriculum" / "compiler_curriculum_opt_dapo.jsonl")),
        ("curriculum_repair", str(looped_data_dir / "compiler_curriculum" / "compiler_curriculum_repair_multiturn.jsonl")),
    ]

    remote_train_cmd = (
        "set -euo pipefail; "
        f"mkdir -p {shlex.quote(remote_run + '/data')} {shlex.quote(remote_run + '/out')}; "
        f"timeout {timeout_s} python3 /opt/axon/tools/looped_coder/train_gcp_sm120_burst.py "
        f"--data-dir {shlex.quote(remote_run + '/data')} "
        f"--out-dir {shlex.quote(remote_run + '/out')} "
        f"--suites A,B,C,D --require-wrong-acc-zero --max-minutes {clamped_minutes}; "
        f"python3 -c \"import json,sys; r=json.load(open({remote_run + '/out/eval_receipt.json'!r})); "
        "assert r.get('wrong_acc') == 0 and r.get('gate_passed') is True, f'Gate failed: {r}'\"; "
        f"(cd {shlex.quote(remote_run + '/out')} && sha256sum *.safetensors > SHA256SUMS)"
    )

    autostop_cmd = {
        "name": "auto_stop_gcp_instance",
        "argv": _ssh_base_cmd(host, key_path=key_path) + ["sudo -n shutdown -h now || sudo -n poweroff"],
        "timeout_s": 30,
    }

    commands: list[dict[str, Any]] = [
        {
            "name": "mkdir_remote_workspace",
            "argv": _ssh_base_cmd(host, key_path=key_path)
            + [f"mkdir -p {shlex.quote(remote_run + '/data')} {shlex.quote(remote_run + '/out')}"],
            "timeout_s": 30,
        },
        {
            "name": "upload_scrubbed_bundle",
            "argv": [
                "rsync",
                "-az",
                "--ignore-missing-args",
                "-e",
                rsync_e,
                *[src for _, src in bundle_sources],
                f"{host}:{remote_run}/data/",
            ],
            "timeout_s": 300,
        },
        {
            "name": "sm120_train_and_suite_abcd_ablation",
            "argv": _ssh_base_cmd(host, key_path=key_path) + [remote_train_cmd],
            "timeout_s": timeout_s + 60,
        },
        {
            "name": "download_sha256_verified_artifacts",
            "argv": [
                "rsync",
                "-az",
                "--checksum",
                "-e",
                rsync_e,
                f"{host}:{remote_run}/out/",
                f"{local_download_dir}/",
            ],
            "timeout_s": 600,
        },
        {
            "name": "verify_downloaded_sha256_and_wrong_acc",
            "argv": [
                "bash",
                "-ceu",
                f"cd {shlex.quote(str(local_download_dir))} && sha256sum -c SHA256SUMS && "
                "python3 -c \"import json; r=json.load(open('eval_receipt.json')); "
                "assert r.get('wrong_acc') == 0 and r.get('gate_passed') is True\"",
            ],
            "timeout_s": 120,
        },
        autostop_cmd,
    ]

    base["run_id"] = run_id
    base["remote_run_dir"] = remote_run
    base["local_download_dir"] = str(local_download_dir)
    base["bundle_sources"] = [name for name, _ in bundle_sources]
    base["commands"] = commands

    if not apply:
        base["status"] = "planned_burst_dry_run"
        base["reason"] = (
            f"Keyed & watermark met ({pairs_avail} >= {watermark}); SM120 burst plan ready "
            f"(cap {clamped_minutes}m, est <= ${est_max_cost_usd:.2f}, auto-stop enforced; dry-run)."
        )
        return base

    # Execute burst steps and ALWAYS run auto-stop in finally: to guarantee $0 idle burn!
    exec_fn = executor or _default_executor
    local_download_dir.mkdir(parents=True, exist_ok=True)
    receipts: list[dict[str, Any]] = []
    burst_ok = True
    try:
        for step in commands[:-1]:  # all steps before auto-stop
            res = exec_fn(step["argv"], int(step.get("timeout_s") or 300))
            receipts.append({"step": step["name"], **res})
            if not res.get("ok"):
                burst_ok = False
                break
    finally:
        stop_res = exec_fn(autostop_cmd["argv"], int(autostop_cmd["timeout_s"]))
        receipts.append({"step": autostop_cmd["name"], **stop_res})
        base["auto_stop_executed"] = True
        base["auto_stop_ok"] = bool(stop_res.get("ok"))

    base["executed"] = True
    base["execution_receipts"] = receipts
    base["status"] = "burst_completed_autostopped" if burst_ok else "burst_failed_autostopped"
    base["reason"] = (
        f"SM120 burst {run_id} completed, verified WrongAcc==0 + SHA-256, and auto-stopped instance."
        if burst_ok
        else f"SM120 burst {run_id} failed; auto-stop command executed to guarantee $0 idle burn."
    )
    return base


# ── Atomic Rollback Support ──────────────────────────────────────────────────


def rollback_node(
    node_id: str,
    node_cfg: dict[str, Any],
    *,
    now_et: dt.datetime,
    enable_megapc_sync: bool = False,
    apply: bool = False,
    executor: CommandExecutor | None = None,
) -> dict[str, Any]:
    """Generate or execute atomic symlink rollback to `prev_ckpt.safetensors` on a peer node."""
    if node_id not in VALID_PEER_IDS:
        return {
            "node_id": node_id,
            "status": "invalid_node",
            "reason": f"Unknown node_id {node_id!r}; expected one of {VALID_PEER_IDS}",
            "commands": [],
        }

    base: dict[str, Any] = {
        "node_id": node_id,
        "host": node_cfg.get("host"),
        "apply_requested": apply,
        "executed": False,
        "commands": [],
        "execution_receipts": [],
    }

    if node_id == "evo":
        blackout = check_evo_blackout_et(now_et)
        base["blackout"] = blackout
        if blackout["in_blackout"]:
            base["status"] = "deferred_blackout_et"
            base["reason"] = blackout["reason"]
            return base

    if node_id == "megapc_5090" and not enable_megapc_sync:
        base["status"] = "skipped_readonly_guard"
        base["reason"] = "Read-only guard active for megapc_5090; pass --enable-megapc-sync to allow rollback."
        return base

    if node_id == "gcp_rtx_pro_6000":
        base["status"] = "rollback_not_applicable"
        base["reason"] = "gcp_rtx_pro_6000 is an ephemeral burst trainer; rollback applies to serving peers (evo, megapc_5090)."
        return base

    host = str(node_cfg.get("host") or node_id)
    remote_dir = str(node_cfg.get("remote_dir") or f"/var/lib/axon-forge-{node_id}/models/qwen3.8-fusen")
    rdir = shlex.quote(remote_dir)

    rollback_shell = "\n".join(
        [
            "set -euo pipefail",
            f"test -e {rdir}/prev_ckpt.safetensors || (echo 'prev_ckpt.safetensors missing' >&2; exit 2)",
            f"target=$(readlink -f {rdir}/prev_ckpt.safetensors)",
            f"test -f \"$target\" || (echo 'rollback target file missing' >&2; exit 3)",
            f"ln -sfn \"$target\" {rdir}/.ckpt.safetensors.rollback && mv -Tf {rdir}/.ckpt.safetensors.rollback {rdir}/ckpt.safetensors",
            f"if [ -e {rdir}/prev_axon_repo_mem_bank.safetensors ]; then "
            f"bank_target=$(readlink -f {rdir}/prev_axon_repo_mem_bank.safetensors); "
            f"ln -sfn \"$bank_target\" {rdir}/.axon_repo_mem_bank.rollback && "
            f"mv -Tf {rdir}/.axon_repo_mem_bank.rollback {rdir}/axon_repo_mem_bank.safetensors; fi",
        ]
    )

    commands = [
        {
            "name": "atomic_symlink_rollback_to_prev_ckpt",
            "argv": _ssh_base_cmd(host) + [rollback_shell],
            "timeout_s": 60,
        }
    ]
    base["remote_dir"] = remote_dir
    base["commands"] = commands

    if not apply:
        base["status"] = "rollback_planned_dry_run"
        base["reason"] = f"Atomic symlink rollback plan to prev_ckpt.safetensors ready for {node_id} (dry-run)."
        return base

    run_ok, receipts = _execute_command_plan(commands, executor or _default_executor)
    base["executed"] = True
    base["execution_receipts"] = receipts
    base["status"] = "rollback_applied" if run_ok else "rollback_failed"
    base["reason"] = (
        f"Rolled back {node_id} atomically to prev_ckpt.safetensors."
        if run_ok
        else f"Rollback failed on {node_id}; see execution_receipts."
    )
    return base


# ── Bidirectional Verified Artifact Pull-Back (`--pull-verified`) ────────────


def parse_sha256sums(path: Path) -> dict[str, str]:
    """Parse a standard `sha256sum` file into `{filename: sha256_hex}`."""
    sums: dict[str, str] = {}
    if not path.is_file():
        return sums
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(None, 1)
            if len(parts) != 2:
                continue
            digest = parts[0].strip().lower()
            fname = parts[1].strip().lstrip("*").strip()
            if is_valid_sha256(digest) and fname:
                sums[Path(fname).name] = digest
    except OSError:
        return sums
    return sums


def validate_pulled_artifact_record(
    record: dict[str, Any],
    *,
    peer: str,
    artifact_type: str,
    source_file: str = "",
    staging_dir: Path | None = None,
    checksum_map: dict[str, str] | None = None,
) -> tuple[bool, dict[str, Any] | None, list[str]]:
    """Fail-closed verifier for any record pulled from a peer node.

    Requires:
      - Exact `wrong_acc == 0` (rejects nonzero, None, bool)
      - `wrong_accepted is not True`, `verified is not False`, `gate_passed is not False`
      - Valid 64-hex SHA-256 (`candidate_sha256`, or `adapter_sha256`/`bundle_sha256`/`sha256` for LoRA/EditSwap)
      - Exact SHA-256 content verification whenever `optimized_code` SHA is attested or companion
        `SHA256SUMS` / staged file bytes are present.
    """
    reasons: list[str] = []
    if not isinstance(record, dict):
        return False, None, ["record_not_dict"]

    # 1. Strict WrongAcc == 0 gate
    wrong_acc = record.get("wrong_acc")
    if not is_exact_zero_wrong_acc(wrong_acc):
        reasons.append(f"wrong_acc_nonzero_or_missing:{wrong_acc!r}")
    if record.get("wrong_accepted") is True:
        reasons.append("wrong_accepted_true")
    if record.get("verified") is False:
        reasons.append("verified_false")
    if record.get("gate_passed") is False:
        reasons.append("gate_passed_false")

    # 2. Candidate SHA-256 extraction & format validation
    raw_sha = (
        record.get("candidate_sha256")
        or record.get("adapter_sha256")
        or record.get("bundle_sha256")
        or record.get("sha256")
        or ""
    )
    candidate_sha = str(raw_sha).strip().lower()
    if not is_valid_sha256(candidate_sha):
        reasons.append(f"invalid_or_missing_candidate_sha256:{raw_sha!r}")

    if "input_sha256" in record and record.get("input_sha256") is not None:
        if not is_valid_sha256(record.get("input_sha256")):
            reasons.append("invalid_input_sha256")

    # 3. Cryptographic digest verification against code/file payload when applicable
    opt_code = record.get("optimized_code")
    if isinstance(opt_code, str) and opt_code:
        computed_code_sha = hashlib.sha256(opt_code.encode("utf-8")).hexdigest()
        explicit_code_sha = record.get("code_sha256") or record.get("optimized_code_sha256")
        if explicit_code_sha is not None:
            if not is_valid_sha256(explicit_code_sha) or str(explicit_code_sha).strip().lower() != computed_code_sha:
                reasons.append("code_sha256_mismatch")
        target = str(record.get("target") or "").strip().lower()
        if target in ("triton_sm120", "cuda_sm120") or record.get("verify_code_sha256") is True:
            if is_valid_sha256(candidate_sha) and computed_code_sha != candidate_sha:
                reasons.append(
                    f"candidate_sha256_code_mismatch:expected={candidate_sha[:12]}..actual={computed_code_sha[:12]}.."
                )

    # Verify companion SHA256SUMS digest of the pulled source file if present
    if checksum_map and source_file and source_file in checksum_map and staging_dir is not None:
        sf_path = staging_dir / source_file
        if sf_path.is_file():
            actual_fsha, _ = sha256_file(sf_path)
            if actual_fsha != checksum_map[source_file]:
                reasons.append(f"sha256sums_mismatch:{source_file}")

    # Verify staged safetensors / payload file digest if named in a manifest record
    if staging_dir is not None:
        logical_name = record.get("logical_name") or record.get("weights_file")
        if isinstance(logical_name, str) and logical_name.strip():
            cand_file = staging_dir / Path(logical_name).name
            if cand_file.is_file() and is_valid_sha256(candidate_sha):
                actual_wsha, _ = sha256_file(cand_file)
                if actual_wsha != candidate_sha:
                    reasons.append(f"artifact_file_sha256_mismatch:{cand_file.name}")

    if reasons:
        return False, None, reasons

    normalized = {
        "schema": SCHEMA_INGESTED_WIN,
        "peer": peer,
        "candidate_sha256": candidate_sha,
        "artifact_type": artifact_type,
        "source_file": source_file,
        "wrong_acc": 0,
        "sha256_verified": True,
        "fn_name": record.get("fn_name") or record.get("cycle_id") or record.get("artifact_id") or artifact_type,
        "target": record.get("target") or artifact_type,
        "speedup_ratio": record.get("speedup_ratio"),
        "payload": record,
    }
    return True, normalized, []


def ingest_verified_peer_records(
    peer: str,
    typed_records: list[tuple[str, str, dict[str, Any]]],
    *,
    ingested_path: Path,
    now_et: dt.datetime,
    staging_dir: Path | None = None,
    checksum_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate, deduplicate by `(peer, candidate_sha256)`, and append into `fleet_ingested_wins.jsonl`."""
    existing_rows = _read_jsonl(ingested_path)
    seen_keys: set[tuple[str, str]] = set()
    for row in existing_rows:
        p_id = str(row.get("peer") or "").strip()
        c_sha = str(row.get("candidate_sha256") or "").strip().lower()
        if p_id and c_sha:
            seen_keys.add((p_id, c_sha))

    accepted_rows: list[dict[str, Any]] = []
    deduped_count = 0
    rejected_count = 0
    rejected_samples: list[dict[str, Any]] = []

    ingested_utc = format_utc_iso(now_et)
    ingested_et = format_et(now_et)

    for artifact_type, source_file, raw_rec in typed_records:
        ok, norm, reasons = validate_pulled_artifact_record(
            raw_rec,
            peer=peer,
            artifact_type=artifact_type,
            source_file=source_file,
            staging_dir=staging_dir,
            checksum_map=checksum_map,
        )
        if not ok or norm is None:
            rejected_count += 1
            if len(rejected_samples) < 20:
                rejected_samples.append({"source_file": source_file, "reasons": reasons})
            continue

        dedup_key = (peer, norm["candidate_sha256"])
        if dedup_key in seen_keys:
            deduped_count += 1
            continue

        seen_keys.add(dedup_key)
        norm["ingested_utc"] = ingested_utc
        norm["ingested_et"] = ingested_et
        accepted_rows.append(norm)

    if accepted_rows:
        ingested_path.parent.mkdir(parents=True, exist_ok=True)
        with ingested_path.open("a", encoding="utf-8") as fh:
            for row in accepted_rows:
                fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()

    return {
        "records_scanned": len(typed_records),
        "accepted_new": len(accepted_rows),
        "deduped_existing": deduped_count,
        "rejected_count": rejected_count,
        "rejected_samples": rejected_samples,
        "existing_before": len(existing_rows),
        "total_ingested_after": len(existing_rows) + len(accepted_rows),
        "ingested_path": str(ingested_path),
    }


def _collect_staged_peer_records(staging_dir: Path) -> tuple[list[tuple[str, str, dict[str, Any]]], dict[str, str]]:
    """Load pulled manifest/JSONL files from `staging_dir` along with optional `SHA256SUMS`."""
    checksum_map = parse_sha256sums(staging_dir / "SHA256SUMS")
    typed_records: list[tuple[str, str, dict[str, Any]]] = []

    for fname, atype in (
        ("superopt_wins_dapo.jsonl", "superopt_win"),
        ("superopt_gpu_wins_dapo.jsonl", "superopt_gpu_win"),
        ("verified_lora_manifests.jsonl", "editswap_lora_manifest"),
    ):
        fpath = staging_dir / fname
        if fpath.is_file():
            for row in _read_jsonl(fpath):
                typed_records.append((atype, fname, row))

    for fname in ("active_manifest.json", "editswap_lora_manifest.json"):
        fpath = staging_dir / fname
        if fpath.is_file():
            obj = _read_json(fpath)
            if obj is not None:
                typed_records.append(("editswap_lora_manifest", fname, obj))

    return typed_records, checksum_map


def pull_verified_from_peer(
    node_id: str,
    node_cfg: dict[str, Any],
    *,
    now_et: dt.datetime,
    include_5090: bool = False,
    gcp_key_path: Path | None = None,
    gcp_host: str | None = None,
    dry_run: bool = False,
    out_dir: Path = DEFAULT_TELEMETRY_DIR,
    run_id: str = "pull",
    executor: CommandExecutor | None = None,
) -> dict[str, Any]:
    """Pull ONLY verified artifact manifests (`wrong_acc == 0` + SHA-256 verified) from a permitted peer."""
    base: dict[str, Any] = {
        "node_id": node_id,
        "host": node_cfg.get("host"),
        "dry_run": bool(dry_run),
        "executed": False,
        "commands": [],
        "execution_receipts": [],
        "ingest": {
            "records_scanned": 0,
            "accepted_new": 0,
            "deduped_existing": 0,
            "rejected_count": 0,
            "ingested_path": str(out_dir / DEFAULT_INGESTED_WINS_FILENAME),
        },
    }

    # 1. HARD EVO BLACKOUT GUARD (03:50 - 07:05 ET) — BEFORE any SSH/rsync!
    if node_id == "evo":
        blackout = check_evo_blackout_et(now_et)
        base["blackout"] = blackout
        if blackout["in_blackout"]:
            base["status"] = "deferred_blackout_et"
            base["reason"] = blackout["reason"]
            return base

    # 2. HARD 5090 (megapc-wsl) OPT-IN GUARD — default OFF!
    if node_id == "megapc_5090" and not include_5090:
        base["status"] = "skipped_5090_opt_in_guard"
        base["reason"] = (
            "megapc-wsl (5090) pull-back is opt-in only (default OFF). "
            f"Pass --include-5090 or set {MEGAPC_INCLUDE_5090_ENV}=1 to include."
        )
        return base

    # 3. HARD GCP KEY/HOST GATE ($0 idle when unconfigured)
    key_path: Path | None = None
    if node_id == "gcp_rtx_pro_6000":
        kp = gcp_key_path if gcp_key_path is not None else Path(str(node_cfg.get("key_path") or DEFAULT_GCP_KEY_PATH))
        host = (gcp_host if gcp_host is not None else str(node_cfg.get("host") or "")).strip()
        base["host"] = host or None
        base["idle_burn_usd"] = 0.0
        if not kp.is_file() or not host:
            base["status"] = "awaiting_ssh_key"
            base["reason"] = "gcp_rtx_pro_6000 skipped at $0 idle (SSH key or host absent)."
            return base
        key_path = kp
    else:
        host = str(node_cfg.get("host") or "").strip()
        if not host:
            base["status"] = "skipped_no_host"
            base["reason"] = f"No SSH host configured for {node_id}."
            return base

    remote_tel_dir = str(
        node_cfg.get("remote_telemetry_dir") or f"/var/lib/axon-forge-{node_id}/telemetry"
    ).rstrip("/")
    staging_dir = out_dir / "fleet_pull_staging" / node_id / run_id
    ingested_path = out_dir / DEFAULT_INGESTED_WINS_FILENAME

    rsync_sources = [f"{host}:{remote_tel_dir}/{fname}" for fname in REMOTE_PULL_ARTIFACTS]
    pull_cmd = {
        "name": f"pull_verified_manifests_{node_id}",
        "argv": [
            "rsync",
            "-az",
            "--checksum",
            "--ignore-missing-args",
            "-e",
            _rsync_ssh_transport(key_path=key_path, connect_timeout=8),
            *rsync_sources,
            f"{staging_dir}/",
        ],
        "timeout_s": 120,
    }
    base["remote_telemetry_dir"] = remote_tel_dir
    base["staging_dir"] = str(staging_dir)
    base["commands"] = [pull_cmd]

    if dry_run:
        base["status"] = "planned_pull_dry_run"
        base["reason"] = f"Verified pull-back plan ready for {node_id} (dry-run; zero SSH/rsync I/O)."
        return base

    staging_dir.mkdir(parents=True, exist_ok=True)
    exec_fn = executor or _default_executor
    res = exec_fn(pull_cmd["argv"], int(pull_cmd["timeout_s"]))
    base["executed"] = True
    base["execution_receipts"] = [{"step": pull_cmd["name"], **res}]

    typed_records, checksum_map = _collect_staged_peer_records(staging_dir)

    # rsync returns 23 when some optional remote files don't exist; treat as unreachable only if
    # connection failed or nothing was staged on a non-zero exit.
    if not res.get("ok") and not typed_records:
        rc = int(res.get("returncode") or 1)
        stderr_txt = str(res.get("stderr") or "").strip()
        if rc == 23 and "No such file" in stderr_txt:
            base["status"] = "pulled_no_remote_artifacts"
            base["reason"] = f"Peer {node_id} reachable but no verified manifests found under {remote_tel_dir}."
        else:
            base["status"] = "peer_unreachable"
            base["reason"] = f"Peer {node_id} pull-back skipped/unreachable (rc={rc}): {stderr_txt[:180]}"
        return base

    ingest_stats = ingest_verified_peer_records(
        node_id,
        typed_records,
        ingested_path=ingested_path,
        now_et=now_et,
        staging_dir=staging_dir,
        checksum_map=checksum_map,
    )
    base["ingest"] = ingest_stats

    if ingest_stats["accepted_new"] > 0:
        base["status"] = "pulled_verified"
        base["reason"] = (
            f"Ingested {ingest_stats['accepted_new']} new verified artifact(s) from {node_id} "
            f"(deduped={ingest_stats['deduped_existing']}, rejected={ingest_stats['rejected_count']})."
        )
    elif ingest_stats["rejected_count"] > 0 and ingest_stats["deduped_existing"] == 0:
        base["status"] = "pulled_all_rejected"
        base["reason"] = (
            f"All {ingest_stats['rejected_count']} pulled record(s) from {node_id} failed WrongAcc==0 / SHA-256 gate."
        )
    else:
        base["status"] = "pulled_no_new_artifacts"
        base["reason"] = (
            f"Pulled from {node_id}; 0 new records (deduped={ingest_stats['deduped_existing']}, "
            f"rejected={ingest_stats['rejected_count']})."
        )
    return base


# ── Report Rendering (ET Markdown) & Telemetry Persistence ───────────────────


def _fmt_mb(size_bytes: int | None) -> str:
    if not size_bytes:
        return "0.00 MB"
    return f"{size_bytes / (1024.0 * 1024.0):.2f} MB"


def render_fleet_sync_markdown(run_record: dict[str, Any]) -> str:
    """Render `/var/lib/axon-forge/telemetry/FLEET_RSI_SYNC_REPORT.md` in America/New_York ET."""
    manifest = run_record.get("manifest") or {}
    nodes = run_record.get("nodes") or {}
    if run_record.get("apply"):
        mode_label = "APPLY + PULL-VERIFIED" if run_record.get("pull_verified_enabled") else "APPLY"
    elif run_record.get("pull_verified_enabled") and not run_record.get("dry_run"):
        mode_label = "PULL-VERIFIED (Safe Bidirectional Pull-Back)"
    else:
        mode_label = "DRY-RUN (Safe Plan)"
    et_str = run_record.get("ts_et") or "—"
    manifest_status = manifest.get("status", "unknown")
    manifest_sha = manifest.get("manifest_sha256") or "—"

    lines = [
        "# Fleet RSI Sync Report (Hub-and-Spoke)",
        "",
        f"_Generated **{et_str}** — Mode: `{mode_label}` — Run ID: `{run_record.get('run_id', '—')}` — Schema: `{SCHEMA_SYNC_RUN}`_",
        "",
        "## 1. Immutable Release Manifest (`gpumaster` Hub)",
        "",
        f"- **Manifest Status:** `{manifest_status}` (`publishable={manifest.get('publishable')}`, `published={manifest.get('published')}`)",
        f"- **Manifest Digest:** `{manifest_sha}`",
    ]
    violations = manifest.get("gate_violations") or []
    if violations:
        lines.append(f"- **Fail-Closed Gate Violations:** `{'; '.join(violations)}`")

    lines.extend(
        [
            "",
            "| Artifact | Version Tag | Status | WrongAcc | Total Size | SHA-256 (Primary / Bundle) | Sync Eligible |",
            "| --- | --- | --- | :---: | ---: | --- | :---: |",
        ]
    )
    artifacts = manifest.get("artifacts") or {}
    for aid in ("qwen3.8-fusen", "inkling-fusen", "editswap_lora"):
        art = artifacts.get(aid) or {}
        files = art.get("files") or []
        primary_sha = files[0]["sha256"][:16] + "…" if files and files[0].get("sha256") else (
            (art.get("bundle_sha256") or "—")[:16] + ("…" if art.get("bundle_sha256") else "")
        )
        wrong_acc = "—" if art.get("wrong_acc") is None else str(art.get("wrong_acc"))
        lines.append(
            f"| `{aid}` | `{art.get('version_tag', '—')}` | `{art.get('status', '—')}` | "
            f"`{wrong_acc}` | {_fmt_mb(art.get('total_bytes'))} | `{primary_sha}` | "
            f"{'YES' if art.get('sync_eligible') else 'NO'} |"
        )

    # Detailed per-file SHA-256 table for qwen3.8-fusen (and any other ready artifact)
    file_rows: list[str] = []
    for aid in ("qwen3.8-fusen", "inkling-fusen", "editswap_lora"):
        art = artifacts.get(aid) or {}
        for f in art.get("files") or []:
            file_rows.append(
                f"| `{aid}` | `{f['logical_name']}` | {_fmt_mb(f.get('size_bytes'))} | `{f['sha256']}` |"
            )
    if file_rows:
        lines.extend(
            [
                "",
                "### Verified Artifact Files (Exact SHA-256)",
                "",
                "| Artifact | File | Size | Full SHA-256 |",
                "| --- | --- | ---: | --- |",
                *file_rows,
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Peer Node Readiness & Guard Status",
            "",
            "| Node | Host | GPU / VRAM | Guard Policy | Status | Commands Planned | Details |",
            "| --- | --- | --- | --- | --- | ---: | --- |",
        ]
    )
    policy_labels = {
        "evo": "Hard Blackout 03:50-07:05 ET",
        "megapc_5090": "Read-Only Opt-In + Canary Gate",
        "gcp_rtx_pro_6000": "Key-Gated + Watermark + Auto-Stop ($0 idle)",
    }
    for nid in VALID_PEER_IDS:
        nres = nodes.get(nid)
        if not nres:
            continue
        gpu_vram = f"{nres.get('gpu', '—')} ({nres.get('vram_gib', '—')} GB)"
        reason = str(nres.get("reason") or "—").replace("|", "\\|")
        lines.append(
            f"| `{nid}` | `{nres.get('host') or 'unconfigured'}` | {gpu_vram} | "
            f"{policy_labels.get(nid, '—')} | `{nres.get('status', '—')}` | "
            f"{len(nres.get('commands') or [])} | {reason} |"
        )

    evo_blk = run_record.get("evo_blackout") or {}
    lines.extend(
        [
            "",
            "## 3. `evo` Blackout Guard (`03:50–07:05 ET`)",
            "",
            f"- **Current Time (ET):** `{evo_blk.get('now_et', et_str)}`",
            f"- **In Blackout:** `{'YES — BLOCKED' if evo_blk.get('in_blackout') else 'NO — OPEN'}` (Window: `03:50-07:05 America/New_York`)",
            f"- **Detail:** {evo_blk.get('reason', '—')}",
        ]
    )

    pull_results = run_record.get("pull_verified") or {}
    if pull_results:
        ps = run_record.get("pull_summary") or {}
        lines.extend(
            [
                "",
                "## 4. Bidirectional Verified Artifact Pull-Back (`--pull-verified`)",
                "",
                f"- **Ingested Sink:** `{ps.get('ingested_path', str(DEFAULT_TELEMETRY_DIR / DEFAULT_INGESTED_WINS_FILENAME))}`",
                f"- **Accepted New:** `{ps.get('accepted_new', 0)}` | **Deduped:** `{ps.get('deduped_existing', 0)}` | **Rejected (`WrongAcc!=0` / Bad SHA):** `{ps.get('rejected_count', 0)}`",
                "",
                "| Peer | Status | Scanned | Accepted | Deduped | Rejected | Details |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for nid in VALID_PEER_IDS:
            pres = pull_results.get(nid)
            if not pres:
                continue
            ing = pres.get("ingest") or {}
            preason = str(pres.get("reason") or "—").replace("|", "\\|")
            lines.append(
                f"| `{nid}` | `{pres.get('status', '—')}` | {ing.get('records_scanned', 0)} | "
                f"{ing.get('accepted_new', 0)} | {ing.get('deduped_existing', 0)} | "
                f"{ing.get('rejected_count', 0)} | {preason} |"
            )

    if run_record.get("rollback"):
        rb = run_record["rollback"]
        lines.extend(
            [
                "",
                "## 5. Atomic Rollback Receipt",
                "",
                f"- **Node:** `{rb.get('node_id')}`",
                f"- **Status:** `{rb.get('status')}`",
                f"- **Detail:** {rb.get('reason', '—')}",
            ]
        )

    gcp_res = nodes.get("gcp_rtx_pro_6000") or {}
    setup_lines = gcp_res.get("setup_instructions") or gcp_setup_instructions(DEFAULT_GCP_KEY_PATH)
    lines.extend(
        [
            "",
            "## Activate `gcp_rtx_pro_6000` (2-Line Setup)",
            "",
            *setup_lines,
            "",
        ]
    )
    return "\n".join(lines)


def _log_to_knowledge_ledger_fail_soft(
    run_record: dict[str, Any],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    """Fail-soft record into `rsi_knowledge_ledger.py`."""
    try:
        import rsi_knowledge_ledger as rkl  # type: ignore[import-not-found]
    except Exception as exc:
        return {"ok": False, "error": f"import_failed:{exc}"}

    manifest = run_record.get("manifest") or {}
    nodes = run_record.get("nodes") or {}
    qwen = (manifest.get("artifacts") or {}).get("qwen3.8-fusen") or {}
    qwen_sha = (qwen.get("files") or [{}])[0].get("sha256") if qwen.get("files") else None

    statuses = {nid: nres.get("status") for nid, nres in nodes.items()}
    any_failed = any(
        str(st).endswith("_failed") or st in ("refused_fail_closed", "blocked_manifest_gate", "blocked_canary_gate")
        for st in statuses.values()
    ) or not manifest.get("publishable")
    pull_accepted = int((run_record.get("pull_summary") or {}).get("accepted_new") or 0)
    any_synced = any(
        st in ("synced_verified", "synced_canary_verified", "burst_completed_autostopped")
        for st in statuses.values()
    ) or pull_accepted > 0

    if any_failed:
        outcome = "FAIL"
    elif any_synced:
        outcome = "WIN"
    elif any(st == "deferred_blackout_et" for st in statuses.values()):
        outcome = "DEFERRED"
    else:
        outcome = "NEUTRAL"

    opps: list[dict[str, Any]] = []
    if (nodes.get("gcp_rtx_pro_6000") or {}).get("status") == "awaiting_ssh_key":
        opps.append(
            {
                "title": "Provision SSH key for gcp_rtx_pro_6000 burst trainer",
                "priority": "P2",
                "component": "fleet_rsi_sync",
                "impact": "Unlocks watermark-gated SM120 96GB burst training with $0 idle burn",
                "detail": "Place key at /root/.ssh/gcp_rtx6000_ed25519 and set GCP_RTX6000_HOST",
            }
        )

    return rkl.record_rsi_cycle_lesson(
        loop="fleet_rsi_sync",
        cycle_id=str(run_record.get("run_id")),
        outcome=outcome,
        what_changed=(
            f"Fleet RSI sync ({'apply' if run_record.get('apply') else ('pull-verified' if run_record.get('pull_verified_enabled') and not run_record.get('dry_run') else 'dry-run')}): "
            f"manifest={manifest.get('status')} qwen3.8={qwen.get('version_tag')} peers={statuses} pull_accepted={pull_accepted}"
        ),
        metrics={
            "publishable": manifest.get("publishable"),
            "qwen38_wrong_acc": qwen.get("wrong_acc"),
            "evo_status": statuses.get("evo"),
            "megapc_status": statuses.get("megapc_5090"),
            "gcp_status": statuses.get("gcp_rtx_pro_6000"),
            "pull_accepted_new": pull_accepted,
        },
        failure_root_cause="; ".join(manifest.get("gate_violations") or []) or None,
        lesson_rule="Enforce WrongAcc==0 + SHA-256 fail-closed gates, evo 03:50-07:05 ET blackout, megapc opt-in lock, and GCP auto-stop.",
        opportunities=opps,
        promoted=any_synced,
        artifact_sha=qwen_sha,
        ts=run_record.get("ts_utc"),
        telemetry_dir=out_dir,
        fail_soft=True,
    )


# ── Main Orchestrator Entrypoint ─────────────────────────────────────────────


def run_fleet_sync(
    *,
    apply: bool = False,
    pull_verified: bool = False,
    dry_run: bool | None = None,
    nodes_filter: list[str] | None = None,
    enable_megapc_sync: bool = False,
    include_5090: bool = False,
    megapc_canary_receipt_path: Path | None = None,
    gcp_key_path: Path | None = None,
    gcp_host: str | None = None,
    gcp_watermark: int = DEFAULT_GCP_WATERMARK,
    gcp_max_minutes: int = DEFAULT_GCP_MAX_MINUTES,
    gcp_new_pairs: int | None = None,
    force_gcp_burst: bool = False,
    rollback_target: str | None = None,
    now_et: str | dt.datetime | None = None,
    out_dir: Path = DEFAULT_TELEMETRY_DIR,
    fleet_config_path: Path = DEFAULT_FLEET_CONFIG,
    qwen38_ckpt_path: Path = DEFAULT_QWEN38_CKPT,
    qwen38_bank_path: Path = DEFAULT_QWEN38_BANK,
    qwen38_receipt_path: Path | None = None,
    inkling_ckpt_path: Path = DEFAULT_INKLING_CKPT,
    inkling_bank_path: Path = DEFAULT_INKLING_BANK,
    inkling_receipt_path: Path | None = None,
    adapters_dir: Path = DEFAULT_ADAPTERS_DIR,
    last_deployed_shas_path: Path = DEFAULT_LAST_DEPLOYED_SHAS,
    looped_ledger_path: Path = DEFAULT_LOOPED_LEDGER,
    looped_data_dir: Path = DEFAULT_LOOPED_DATA_DIR,
    log_knowledge_ledger: bool = True,
    executor: CommandExecutor | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run one complete Hub-and-Spoke Fleet RSI sync (push plan/apply, verified pull-back, or rollback) cycle."""
    env_map = os.environ if env is None else env
    now = parse_now_et(now_et)
    run_id = f"fleet-sync-{now.astimezone(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    megapc_opted_in = (
        bool(enable_megapc_sync)
        or bool(include_5090)
        or (env_map.get(MEGAPC_OPT_IN_ENV) == "1")
        or (env_map.get(MEGAPC_INCLUDE_5090_ENV) == "1")
    )
    effective_dry_run = bool(dry_run) if dry_run is not None else (not bool(apply) and not bool(pull_verified))
    effective_apply = bool(apply) and not effective_dry_run

    fleet_nodes = load_fleet_nodes(fleet_config_path=fleet_config_path, env=env_map)
    selected_nodes = list(VALID_PEER_IDS) if not nodes_filter else [n for n in nodes_filter if n in VALID_PEER_IDS]

    manifest = build_release_manifest(
        now_et=now,
        qwen38_ckpt_path=qwen38_ckpt_path,
        qwen38_bank_path=qwen38_bank_path,
        qwen38_receipt_path=qwen38_receipt_path,
        inkling_ckpt_path=inkling_ckpt_path,
        inkling_bank_path=inkling_bank_path,
        inkling_receipt_path=inkling_receipt_path,
        adapters_dir=adapters_dir,
        last_deployed_shas_path=last_deployed_shas_path,
        looped_ledger_path=looped_ledger_path,
        out_dir=out_dir,
        write_manifest=True,
    )

    canary_receipt = _read_json(megapc_canary_receipt_path) if megapc_canary_receipt_path else None
    node_results: dict[str, Any] = {}
    pull_results: dict[str, Any] = {}
    rollback_res: dict[str, Any] | None = None

    if rollback_target:
        rollback_res = rollback_node(
            rollback_target,
            fleet_nodes.get(rollback_target, {}),
            now_et=now,
            enable_megapc_sync=megapc_opted_in,
            apply=effective_apply,
            executor=executor,
        )
    else:
        for nid in selected_nodes:
            if nid == "evo":
                node_results["evo"] = sync_evo_node(
                    manifest,
                    fleet_nodes["evo"],
                    now_et=now,
                    apply=effective_apply,
                    executor=executor,
                )
            elif nid == "megapc_5090":
                node_results["megapc_5090"] = sync_megapc_node(
                    manifest,
                    fleet_nodes["megapc_5090"],
                    enable_megapc_sync=megapc_opted_in,
                    canary_receipt=canary_receipt,
                    apply=effective_apply,
                    executor=executor,
                )
            elif nid == "gcp_rtx_pro_6000":
                node_results["gcp_rtx_pro_6000"] = sync_gcp_burst_node(
                    manifest,
                    fleet_nodes["gcp_rtx_pro_6000"],
                    now_et=now,
                    gcp_key_path=gcp_key_path,
                    gcp_host=gcp_host,
                    watermark=gcp_watermark,
                    max_minutes=gcp_max_minutes,
                    new_verified_pairs=gcp_new_pairs,
                    force_burst=force_gcp_burst,
                    apply=effective_apply,
                    out_dir=out_dir,
                    looped_data_dir=looped_data_dir,
                    executor=executor,
                )

            if pull_verified:
                pull_results[nid] = pull_verified_from_peer(
                    nid,
                    fleet_nodes[nid],
                    now_et=now,
                    include_5090=megapc_opted_in,
                    gcp_key_path=gcp_key_path,
                    gcp_host=gcp_host,
                    dry_run=effective_dry_run,
                    out_dir=out_dir,
                    run_id=run_id,
                    executor=executor,
                )

    pull_summary = {
        "enabled": bool(pull_verified),
        "records_scanned": sum(int((r.get("ingest") or {}).get("records_scanned") or 0) for r in pull_results.values()),
        "accepted_new": sum(int((r.get("ingest") or {}).get("accepted_new") or 0) for r in pull_results.values()),
        "deduped_existing": sum(int((r.get("ingest") or {}).get("deduped_existing") or 0) for r in pull_results.values()),
        "rejected_count": sum(int((r.get("ingest") or {}).get("rejected_count") or 0) for r in pull_results.values()),
        "ingested_path": str(out_dir / DEFAULT_INGESTED_WINS_FILENAME),
    }

    run_record: dict[str, Any] = {
        "schema": SCHEMA_SYNC_RUN,
        "run_id": run_id,
        "ts_utc": format_utc_iso(now),
        "ts_et": format_et(now),
        "apply": effective_apply,
        "pull_verified_enabled": bool(pull_verified),
        "include_5090": megapc_opted_in,
        "dry_run": effective_dry_run,
        "selected_nodes": selected_nodes,
        "evo_blackout": check_evo_blackout_et(now),
        "manifest": manifest,
        "nodes": node_results,
        "pull_verified": pull_results,
        "pull_summary": pull_summary,
        "rollback": rollback_res,
    }

    # Append structured run record to fleet_rsi_sync_ledger.jsonl
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "fleet_rsi_sync_ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run_record, sort_keys=True) + "\n")
    run_record["ledger_path"] = str(ledger_path)

    # Render ET Markdown report
    report_path = out_dir / "FLEET_RSI_SYNC_REPORT.md"
    report_md = render_fleet_sync_markdown(run_record)
    _atomic_write_text(report_path, report_md)
    run_record["report_path"] = str(report_path)

    # Fail-soft log into rsi_knowledge_ledger.py
    if log_knowledge_ledger:
        run_record["knowledge_ledger"] = _log_to_knowledge_ledger_fail_soft(run_record, out_dir=out_dir)

    return run_record


# ── Fast In-Process Self-Test (Zero Network/SSH) ─────────────────────────────


def self_test() -> dict[str, Any]:
    """Verify blackout refusal, 5090 opt-in guard, bad-SHA/nonzero-wrong_acc rejection, and dedup."""
    t0 = time.perf_counter()
    ssh_calls: list[list[str]] = []

    def fail_if_called(cmd: list[str], timeout_s: int) -> dict[str, Any]:
        ssh_calls.append(cmd)
        raise AssertionError(f"Unexpected SSH/rsync execution: {cmd}")

    with tempfile.TemporaryDirectory(prefix="axon_fleet_sync_selftest_") as td:
        tmp = Path(td)

        # 1. Evo blackout refusal during pull-back ([03:50, 07:05) ET -> ZERO SSH calls)
        for iso_ts, expect_blocked in (
            ("2026-12-04T03:49:00-05:00", False),
            ("2026-12-04T03:50:00-05:00", True),
            ("2026-12-04T05:30:00-05:00", True),
            ("2026-12-04T07:04:59-05:00", True),
            ("2026-12-04T07:05:00-05:00", False),
        ):
            blk = check_evo_blackout_et(parse_now_et(iso_ts))
            assert blk["in_blackout"] is expect_blocked, f"Blackout boundary failed for {iso_ts}"
        evo_blk_pull = pull_verified_from_peer(
            "evo",
            DEFAULT_PEER_NODES["evo"],
            now_et=parse_now_et("2026-12-04T05:30:00-05:00"),
            dry_run=False,
            out_dir=tmp,
            executor=fail_if_called,
        )
        assert evo_blk_pull["status"] == "deferred_blackout_et"
        assert evo_blk_pull["executed"] is False
        assert ssh_calls == []

        # 2. megapc-wsl (5090) opt-in guard (default OFF -> ZERO SSH calls)
        mega_pull = pull_verified_from_peer(
            "megapc_5090",
            DEFAULT_PEER_NODES["megapc_5090"],
            now_et=parse_now_et("2026-12-04T14:00:00-05:00"),
            include_5090=False,
            dry_run=False,
            out_dir=tmp,
            executor=fail_if_called,
        )
        assert mega_pull["status"] == "skipped_5090_opt_in_guard"
        assert mega_pull["executed"] is False
        assert ssh_calls == []

        # 3. gcp_rtx_pro_6000 cleanly skipped at $0 when key/host absent
        gcp_pull = pull_verified_from_peer(
            "gcp_rtx_pro_6000",
            DEFAULT_PEER_NODES["gcp_rtx_pro_6000"],
            now_et=parse_now_et("2026-12-04T14:00:00-05:00"),
            gcp_key_path=tmp / "missing_key",
            gcp_host="",
            dry_run=False,
            out_dir=tmp,
            executor=fail_if_called,
        )
        assert gcp_pull["status"] == "awaiting_ssh_key"
        assert gcp_pull["idle_burn_usd"] == 0.0
        assert ssh_calls == []

        # 4. Bad SHA-256 / tampered code SHA / nonzero wrong_acc rejection + (peer, candidate_sha256) dedup
        good_code = "def fast_kernel(x): return x * 2"
        good_sha = hashlib.sha256(good_code.encode("utf-8")).hexdigest()
        lora_sha = hashlib.sha256(b"VERIFIED_EDITSWAP_LORA_WEIGHTS").hexdigest()

        def fake_pull_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            dest = Path(cmd[-1])
            dest.mkdir(parents=True, exist_ok=True)
            rows = [
                # Valid superopt win
                {
                    "schema": "axon.superopt.dapo_pair/1",
                    "target": "triton_sm120",
                    "fn_name": "evo_fast_kernel",
                    "optimized_code": good_code,
                    "candidate_sha256": good_sha,
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                    "speedup_ratio": 1.42,
                },
                # Rejected: nonzero wrong_acc
                {
                    "schema": "axon.superopt.dapo_pair/1",
                    "target": "triton_sm120",
                    "fn_name": "bad_wrong_acc_kernel",
                    "optimized_code": good_code,
                    "candidate_sha256": good_sha,
                    "wrong_acc": 1,
                    "verified": True,
                    "speedup_ratio": 3.5,
                },
                # Rejected: invalid SHA-256
                {
                    "schema": "axon.superopt.dapo_pair/1",
                    "target": "triton_sm120",
                    "fn_name": "bad_sha_kernel",
                    "optimized_code": good_code,
                    "candidate_sha256": "not-a-valid-sha256",
                    "wrong_acc": 0,
                    "verified": True,
                },
                # Rejected: valid hex SHA-256 but tampered optimized_code mismatch
                {
                    "schema": "axon.superopt.dapo_pair/1",
                    "target": "triton_sm120",
                    "fn_name": "tampered_code_kernel",
                    "optimized_code": "def tampered(x): return x + 999",
                    "candidate_sha256": good_sha,
                    "wrong_acc": 0,
                    "verified": True,
                },
            ]
            (dest / "superopt_wins_dapo.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            (dest / "active_manifest.json").write_text(
                json.dumps({"cycle_id": "evo-lora-1", "adapter_sha256": lora_sha, "wrong_acc": 0, "gate_passed": True}),
                encoding="utf-8",
            )
            return {"ok": True, "returncode": 0, "stdout": "ok", "stderr": ""}

        p1 = pull_verified_from_peer(
            "evo",
            DEFAULT_PEER_NODES["evo"],
            now_et=parse_now_et("2026-12-04T14:00:00-05:00"),
            dry_run=False,
            out_dir=tmp,
            run_id="selftest-1",
            executor=fake_pull_exec,
        )
        assert p1["status"] == "pulled_verified", p1
        assert p1["ingest"]["accepted_new"] == 2, p1["ingest"]
        assert p1["ingest"]["rejected_count"] == 3, p1["ingest"]
        assert p1["ingest"]["deduped_existing"] == 0

        # Second pull with identical records must deduplicate cleanly by (peer, candidate_sha256)
        p2 = pull_verified_from_peer(
            "evo",
            DEFAULT_PEER_NODES["evo"],
            now_et=parse_now_et("2026-12-04T14:05:00-05:00"),
            dry_run=False,
            out_dir=tmp,
            run_id="selftest-2",
            executor=fake_pull_exec,
        )
        assert p2["ingest"]["accepted_new"] == 0, p2["ingest"]
        assert p2["ingest"]["deduped_existing"] == 2, p2["ingest"]
        assert p2["ingest"]["rejected_count"] == 3, p2["ingest"]

        ingested = _read_jsonl(tmp / DEFAULT_INGESTED_WINS_FILENAME)
        assert len(ingested) == 2
        assert all(r["wrong_acc"] == 0 and r["sha256_verified"] is True for r in ingested)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "self_test": "PASS",
        "component": "fleet_rsi_sync",
        "checks": [
            "evo_blackout_0350_0705_et_refusal",
            "megapc_5090_opt_in_default_off",
            "gcp_missing_key_zero_idle_skip",
            "bad_sha_and_code_tamper_rejection",
            "nonzero_wrong_acc_rejection",
            "peer_candidate_sha256_dedup",
        ],
        "elapsed_ms": elapsed_ms,
    }


def _parse_nodes_arg(raw: str) -> list[str]:
    val = (raw or "all").strip().lower()
    if val in ("all", "*"):
        return list(VALID_PEER_IDS)
    chosen = [p.strip() for p in val.split(",") if p.strip()]
    bad = [p for p in chosen if p not in VALID_PEER_IDS]
    if bad:
        raise argparse.ArgumentTypeError(f"Unknown node(s): {bad}; valid: all | {', '.join(VALID_PEER_IDS)}")
    return chosen


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Hub-and-Spoke Multi-Node Fleet RSI Update Loop Orchestrator (gpumaster <-> evo, megapc_5090, gcp_rtx_pro_6000)"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        default=False,
        help="Run fast pure-CPU self-test (blackout refusal, 5090 opt-in guard, bad-SHA/wrong_acc rejection, dedup).",
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Safe plan mode (default when neither --apply nor --pull-verified is set): NEVER open SSH.",
    )
    mode_grp.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Execute push SSH/rsync ONLY for eligible, non-blackout, opted-in, keyed nodes.",
    )
    ap.add_argument(
        "--pull-verified",
        action="store_true",
        default=False,
        help="Pull ONLY verified manifests (wrong_acc==0 + SHA-256 verified) from permitted reachable peers into fleet_ingested_wins.jsonl (dry-run safe when --dry-run is set).",
    )
    ap.add_argument(
        "--nodes",
        default="all",
        help="Target peer node(s): all|evo|megapc_5090|gcp_rtx_pro_6000 (comma-separated allowed).",
    )
    ap.add_argument(
        "--enable-megapc-sync",
        action="store_true",
        default=False,
        help="Explicit opt-in required to stage/promote on megapc_5090 (also honors AXON_FLEET_ENABLE_MEGAPC_SYNC=1).",
    )
    ap.add_argument(
        "--include-5090",
        action="store_true",
        default=False,
        help="Explicit opt-in required to include megapc-wsl (RTX 5090) in sync/pull-back (default OFF; also honors AXON_FLEET_INCLUDE_5090=1).",
    )
    ap.add_argument(
        "--megapc-canary-receipt",
        type=Path,
        default=None,
        help="Path to off-box canary receipt JSON (must satisfy WrongAcc==0 and direct_parity==1.0 for prod promotion).",
    )
    ap.add_argument("--gcp-key-path", type=Path, default=None, help="SSH key path for gcp_rtx_pro_6000.")
    ap.add_argument("--gcp-host", default=None, help="SSH host (user@ip) for gcp_rtx_pro_6000.")
    ap.add_argument("--gcp-watermark", type=int, default=DEFAULT_GCP_WATERMARK, help="Min new verified pairs to trigger GCP burst (default: 100).")
    ap.add_argument("--gcp-max-minutes", type=int, default=DEFAULT_GCP_MAX_MINUTES, help="Hard wall-clock budget cap in minutes for GCP burst (default: 45).")
    ap.add_argument("--gcp-new-pairs", type=int, default=None, help="Optional override of new verified pair count for testing.")
    ap.add_argument("--force-gcp-burst", action="store_true", default=False, help="Override GCP watermark check when keyed.")
    ap.add_argument("--rollback-node", default=None, choices=VALID_PEER_IDS, help="Generate/execute atomic symlink rollback to prev_ckpt.safetensors.")
    ap.add_argument("--now-et", default=None, help="Override current time in America/New_York ISO format (deterministic blackout testing).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR, help="Output directory for manifest, ledger JSONL, and Markdown report.")
    ap.add_argument("--fleet-config", type=Path, default=DEFAULT_FLEET_CONFIG, help="Optional fleet node config JSON path.")
    ap.add_argument("--no-knowledge-ledger", action="store_true", default=False, help="Skip logging into rsi_knowledge_ledger.py.")
    ap.add_argument("--json", action="store_true", default=False, help="Emit full structured JSON output to stdout.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0

    try:
        nodes_filter = _parse_nodes_arg(args.nodes)
    except argparse.ArgumentTypeError as exc:
        ap.error(str(exc))

    result = run_fleet_sync(
        apply=bool(args.apply),
        pull_verified=bool(args.pull_verified),
        dry_run=args.dry_run,
        nodes_filter=nodes_filter,
        enable_megapc_sync=bool(args.enable_megapc_sync),
        include_5090=bool(args.include_5090),
        megapc_canary_receipt_path=args.megapc_canary_receipt,
        gcp_key_path=args.gcp_key_path,
        gcp_host=args.gcp_host,
        gcp_watermark=args.gcp_watermark,
        gcp_max_minutes=args.gcp_max_minutes,
        gcp_new_pairs=args.gcp_new_pairs,
        force_gcp_burst=bool(args.force_gcp_burst),
        rollback_target=args.rollback_node,
        now_et=args.now_et,
        out_dir=args.out_dir,
        fleet_config_path=args.fleet_config,
        log_knowledge_ledger=not bool(args.no_knowledge_ledger),
    )

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        manifest = result["manifest"]
        if result["apply"]:
            mode_s = "APPLY"
        elif result.get("pull_verified_enabled") and not result.get("dry_run"):
            mode_s = "PULL-VERIFIED"
        else:
            mode_s = "DRY-RUN"
        print(
            f"[fleet_rsi_sync] run_id={result['run_id']} mode={mode_s} "
            f"et={result['ts_et']} manifest={manifest['status']}"
        )
        for nid, nres in result["nodes"].items():
            print(f"  - {nid}: {nres['status']} ({nres.get('reason', '')})")
        for nid, pres in (result.get("pull_verified") or {}).items():
            print(f"  - pull[{nid}]: {pres['status']} ({pres.get('reason', '')})")
        if result.get("rollback"):
            rb = result["rollback"]
            print(f"  - rollback[{rb['node_id']}]: {rb['status']} ({rb.get('reason', '')})")
        print(f"  report: {result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
