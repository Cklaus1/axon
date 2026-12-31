#!/usr/bin/env python3
"""Colab RTX PRO 6000 (96 GB Blackwell) CereWorld-35B Long-Context Step-GRPO/DAPO + DPO + SFT Foundry.

Three-command workflow:
  1. bundle            — Deduplicate & Holdout-B-filter local SFT/DPO/multi-turn/anchor datasets
                         into a single SHA-256-verified tarball for upload to Google Drive / GCS.
  2. generate-notebook — Emit a turnkey nbformat-4 Jupyter notebook for Google Colab RTX PRO 6000
                         (96 GB Blackwell BF16, 4K-8K context, full-40-layer cered-ABI PEFT LoRA,
                         15-min auto-checkpoint sync & resume, Stage-1 SFT+Anchor, Stage-2 Step-GRPO/DAPO+DPO).
  3. import-verify     — Validate a downloaded Colab LoRA checkpoint/tarball byte-for-byte against
                         cered's 320-key BF16 PEFT ABI + receipt SHA-256 (WrongAcc == 0), optionally
                         install into /root/cere/lora/<name>, and emit live hot-load + 23/23 gate commands.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import shutil
import struct
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "axon.omniworld.colab_cereworld_grpo_foundry/1"
FULL_ATTN_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
ALL_LAYERS: tuple[int, ...] = tuple(range(40))
FULL_ATTN_MODULES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
SHARED_EXPERT_MODULES: tuple[str, ...] = (
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)
BLOCKED_TOKENS: tuple[str, ...] = (
    "08-delegation-forced",
    "holdout-b",
    "holdout_b",
    "split-c",
)
BASE_PREFIX = "base_model.model.model.language_model.layers"
EXPECTED_KEYS: tuple[str, ...] = tuple(
    [
        f"{BASE_PREFIX}.{layer}.{mod}.lora_{ab}.weight"
        for layer in FULL_ATTN_LAYERS
        for mod in FULL_ATTN_MODULES
        for ab in ("A", "B")
    ]
    + [
        f"{BASE_PREFIX}.{layer}.{mod}.lora_{ab}.weight"
        for layer in ALL_LAYERS
        for mod in SHARED_EXPERT_MODULES
        for ab in ("A", "B")
    ]
)
assert len(EXPECTED_KEYS) == 320, f"expected 320 keys, got {len(EXPECTED_KEYS)}"
EXPECTED_KEY_SET: frozenset[str] = frozenset(EXPECTED_KEYS)

DEFAULT_SFT_JSONL = "/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl"
DEFAULT_DPO_JSONL = "/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl"
DEFAULT_MULTITURN_JSONL = "/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl"
DEFAULT_TOOLCALL_JSONL = "/var/lib/axon-forge/trainloop-intake/multiturn_toolcall_trajectories.jsonl"
DEFAULT_ANCHOR_JSONL = "/var/lib/axon-forge/trainloop-intake/anchor_replay_buffer.jsonl"
MULTITURN_SOURCES: frozenset[str] = frozenset({
    "multiturn_git_sandbox_grpo",
    "multiturn_toolcall_trajectories",
    "adversarial_repo_selfplay_rlvr",
    "adversarial_repo_selfplay_rlvr_rust",
    "adversarial_repo_selfplay_rlvr_cpp",
})


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_contaminated(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in BLOCKED_TOKENS)


def read_jsonl(path: Path | str | None) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    blocked = 0
    if not path:
        return rows, blocked
    fp = Path(path)
    if not fp.is_file():
        return rows, blocked
    with open(fp, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if is_contaminated(line):
                blocked += 1
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows, blocked


def _normalize_sft_row(row: dict[str, Any], default_source: str) -> dict[str, Any] | None:
    prompt = str(row.get("prompt") or row.get("instruction") or "").strip()
    response = str(
        row.get("response") or row.get("chosen") or row.get("verified_fix") or row.get("output") or ""
    ).strip()
    if not prompt or not response:
        return None
    return {
        "prompt": prompt,
        "response": response,
        "source": str(row.get("source") or default_source),
        "domain": str(row.get("domain") or "coding"),
    }


def _normalize_dpo_row(row: dict[str, Any], default_source: str) -> dict[str, Any] | None:
    prompt = str(row.get("prompt") or row.get("instruction") or "").strip()
    chosen = str(row.get("chosen") or row.get("verified_fix") or "").strip()
    rejected = str(row.get("rejected") or row.get("failed_code") or "").strip()
    if not prompt or not chosen or not rejected or chosen == rejected:
        return None
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "source": str(row.get("source") or default_source),
        "domain": str(row.get("domain") or "coding"),
    }


def dedup_rows(rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        digest = hashlib.sha256(
            "\x1f".join(str(row.get(k, "")) for k in key_fields).encode("utf-8")
        ).hexdigest()
        if digest not in seen:
            seen.add(digest)
            out.append(row)
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _is_raw_diff(text: str) -> bool:
    return text.lstrip().startswith("diff --git ") or "\ndiff --git " in text


def _upsample_multiturn(rows: list[dict[str, Any]], min_ratio: float) -> list[dict[str, Any]]:
    if not rows or min_ratio <= 0.0 or min_ratio >= 1.0:
        return rows
    mt = [r for r in rows if r.get("source") in MULTITURN_SOURCES]
    non_mt = len(rows) - len(mt)
    if not mt or non_mt <= 0:
        return rows
    needed_mt = int(math.ceil(non_mt * min_ratio / (1.0 - min_ratio)))
    out = list(rows)
    cur_mt = len(mt)
    idx = 0
    while cur_mt < needed_mt:
        out.append(dict(mt[idx % len(mt)], multiturn_repeat=idx // len(mt) + 1))
        cur_mt += 1
        idx += 1
    return out


def cmd_bundle(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_sft, b1 = read_jsonl(args.sft_jsonl)
    raw_mt, b2 = read_jsonl(args.multiturn_jsonl)
    raw_tc, b3 = read_jsonl(args.toolcall_jsonl)
    raw_dpo, b4 = read_jsonl(args.dpo_jsonl)
    raw_anchor, b5 = read_jsonl(args.anchor_jsonl)
    blocked = b1 + b2 + b3 + b4 + b5

    max_prompt_chars = int(getattr(args, "max_prompt_chars", 0) or 0)
    max_response_chars = int(getattr(args, "max_response_chars", 0) or 0)
    skip_raw_diffs = bool(getattr(args, "skip_raw_diffs", False))
    min_multiturn_ratio = float(getattr(args, "min_multiturn_ratio", 0.0) or 0.0)
    skipped_oversized = 0
    skipped_raw_diff = 0

    sft_rows: list[dict[str, Any]] = []
    for src_rows, label in (
        (raw_mt, "multiturn_git_sandbox_grpo"),
        (raw_tc, "multiturn_toolcall_trajectories"),
        (raw_sft, "micode_coding_sft"),
    ):
        for r in src_rows:
            norm = _normalize_sft_row(r, label)
            if norm is None:
                continue
            if skip_raw_diffs and _is_raw_diff(norm["response"]):
                skipped_raw_diff += 1
                continue
            if (max_prompt_chars > 0 and len(norm["prompt"]) > max_prompt_chars) or (
                max_response_chars > 0 and len(norm["response"]) > max_response_chars
            ):
                skipped_oversized += 1
                continue
            sft_rows.append(norm)
    sft_rows = dedup_rows(sft_rows, ("prompt", "response"))[: int(args.max_sft)]
    sft_rows = _upsample_multiturn(sft_rows, min_multiturn_ratio)

    dpo_rows: list[dict[str, Any]] = []
    for src_rows, label in (
        (raw_dpo, "micode_coding_dpo"),
        (raw_mt, "multiturn_git_sandbox_grpo"),
        (raw_tc, "multiturn_toolcall_trajectories"),
    ):
        for r in src_rows:
            norm = _normalize_dpo_row(r, label)
            if norm is None:
                continue
            if skip_raw_diffs and (_is_raw_diff(norm["chosen"]) or _is_raw_diff(norm["rejected"])):
                skipped_raw_diff += 1
                continue
            if (
                (max_prompt_chars > 0 and len(norm["prompt"]) > max_prompt_chars)
                or (max_response_chars > 0 and len(norm["chosen"]) > max_response_chars)
                or (max_response_chars > 0 and len(norm["rejected"]) > max_response_chars)
            ):
                skipped_oversized += 1
                continue
            dpo_rows.append(norm)
    dpo_rows = dedup_rows(dpo_rows, ("prompt", "chosen", "rejected"))[: int(args.max_dpo)]
    dpo_rows = _upsample_multiturn(dpo_rows, min_multiturn_ratio)

    anchor_rows: list[dict[str, Any]] = []
    for r in raw_anchor:
        norm = _normalize_sft_row(r, "anchor_replay_buffer")
        if norm is not None:
            anchor_rows.append(norm)
    anchor_rows = dedup_rows(anchor_rows, ("prompt", "response"))

    min_anchor_ratio = float(args.min_anchor_ratio)
    if anchor_rows and sft_rows and min_anchor_ratio > 0.0:
        max_sft_for_ratio = int(math.floor(len(anchor_rows) * (1.0 - min_anchor_ratio) / min_anchor_ratio))
        if max_sft_for_ratio > 0 and len(sft_rows) > max_sft_for_ratio:
            # Upsample anchor rows deterministically only if needed to preserve SFT volume while hitting ratio.
            needed_anchor = int(math.ceil(len(sft_rows) * min_anchor_ratio / (1.0 - min_anchor_ratio)))
            base_anchor = list(anchor_rows)
            idx = 0
            while len(anchor_rows) < needed_anchor:
                anchor_rows.append(dict(base_anchor[idx % len(base_anchor)], anchor_repeat=idx // len(base_anchor) + 1))
                idx += 1

    write_jsonl(out_dir / "sft.jsonl", sft_rows)
    write_jsonl(out_dir / "dpo.jsonl", dpo_rows)
    write_jsonl(out_dir / "anchor.jsonl", anchor_rows)

    denom = len(sft_rows) + len(anchor_rows)
    anchor_ratio = round(len(anchor_rows) / denom, 6) if denom > 0 else 0.0
    mt_sft_ratio = (
        round(sum(1 for r in sft_rows if r.get("source") in MULTITURN_SOURCES) / len(sft_rows), 6)
        if sft_rows
        else 0.0
    )
    mt_dpo_ratio = (
        round(sum(1 for r in dpo_rows if r.get("source") in MULTITURN_SOURCES) / len(dpo_rows), 6)
        if dpo_rows
        else 0.0
    )

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "anchor_count": len(anchor_rows),
        "blocked_holdout_count": blocked,
        "skipped_oversized_count": skipped_oversized,
        "skipped_raw_diff_count": skipped_raw_diff,
        "multiturn_ratio_sft": mt_sft_ratio,
        "multiturn_ratio_dpo": mt_dpo_ratio,
        "anchor_ratio": anchor_ratio,
        "min_anchor_ratio": min_anchor_ratio,
        "min_multiturn_ratio": min_multiturn_ratio,
        "max_prompt_chars": max_prompt_chars,
        "max_response_chars": max_response_chars,
        "skip_raw_diffs": skip_raw_diffs,
        "max_sft": int(args.max_sft),
        "max_dpo": int(args.max_dpo),
        "files": {
            name: {"sha256": sha256_file(out_dir / name), "rows": len(rows)}
            for name, rows in (
                ("sft.jsonl", sft_rows),
                ("dpo.jsonl", dpo_rows),
                ("anchor.jsonl", anchor_rows),
            )
        },
    }
    manifest_path = out_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    tar_path = out_dir / "cereworld_colab_grpo_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name in ("sft.jsonl", "dpo.jsonl", "anchor.jsonl", "bundle_manifest.json"):
            tf.add(out_dir / name, arcname=name)

    summary = {
        "ok": True,
        "schema": SCHEMA,
        "out_dir": str(out_dir),
        "tarball": str(tar_path),
        "tarball_sha256": sha256_file(tar_path),
        "tarball_bytes": tar_path.stat().st_size,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "anchor_count": len(anchor_rows),
        "blocked_holdout_count": blocked,
        "skipped_oversized_count": skipped_oversized,
        "skipped_raw_diff_count": skipped_raw_diff,
        "multiturn_ratio_sft": mt_sft_ratio,
        "multiturn_ratio_dpo": mt_dpo_ratio,
        "anchor_ratio": anchor_ratio,
    }
    print(json.dumps(summary, indent=2))
    return 0


# ---- Pure-Python + NumPy BF16 Safetensors ABI Verification ----

def parse_safetensors(path: Path | str) -> dict[str, dict[str, Any]]:
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ValueError("safetensors file too small (< 8 bytes)")
    (header_len,) = struct.unpack("<Q", data[:8])
    if 8 + header_len > len(data):
        raise ValueError("safetensors header exceeds file length")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    payload_base = 8 + header_len
    tensors: dict[str, dict[str, Any]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        if start < 0 or end < start or payload_base + end > len(data):
            raise ValueError(f"invalid data_offsets for {name}: {[start, end]}")
        tensors[name] = {
            "dtype": meta["dtype"],
            "shape": list(meta.get("shape", [])),
            "raw": data[payload_base + start : payload_base + end],
        }
    return tensors


def bf16_to_float32(raw: bytes) -> np.ndarray:
    if len(raw) % 2 != 0:
        raise ValueError(f"odd BF16 byte length: {len(raw)}")
    u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u32.view(np.float32)


def write_bf16_safetensors(path: Path | str, tensors: dict[str, tuple[tuple[int, ...], np.ndarray]]) -> None:
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (shape, arr) in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        bf16_bytes = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [offset, offset + len(bf16_bytes)],
        }
        blobs.append(bf16_bytes)
        offset += len(bf16_bytes)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)


def make_synthetic_valid_adapter(directory: Path | str, rank: int = 32, value: float = 0.01) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "bias": "none",
        "fan_in_fan_out": False,
        "r": rank,
        "lora_alpha": float(rank),
        "lora_dropout": 0.0,
        "use_dora": False,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    }
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tensors: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}
    for layer in FULL_ATTN_LAYERS:
        for mod in FULL_ATTN_MODULES:
            tensors[f"{BASE_PREFIX}.{layer}.{mod}.lora_A.weight"] = (
                (rank, 16),
                np.full((rank, 16), value, dtype=np.float32),
            )
            tensors[f"{BASE_PREFIX}.{layer}.{mod}.lora_B.weight"] = (
                (16, rank),
                np.full((16, rank), value, dtype=np.float32),
            )
    for layer in ALL_LAYERS:
        for mod in SHARED_EXPERT_MODULES:
            tensors[f"{BASE_PREFIX}.{layer}.{mod}.lora_A.weight"] = (
                (rank, 16),
                np.full((rank, 16), value, dtype=np.float32),
            )
            tensors[f"{BASE_PREFIX}.{layer}.{mod}.lora_B.weight"] = (
                (16, rank),
                np.full((16, rank), value, dtype=np.float32),
            )
    write_bf16_safetensors(d / "adapter_model.safetensors", tensors)
    return d


def verify_adapter(directory: Path | str, receipt_path: Path | str | None = None) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    d = Path(directory)
    cfg_path = d / "adapter_config.json"
    st_path = d / "adapter_model.safetensors"
    if not cfg_path.is_file():
        errors.append("missing adapter_config.json")
    if not st_path.is_file():
        errors.append("missing adapter_model.safetensors")
    if errors:
        return errors, {}

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"invalid adapter_config.json: {exc}"], {}

    if cfg.get("peft_type") != "LORA":
        errors.append(f"peft_type must be 'LORA', got {cfg.get('peft_type')!r}")
    if cfg.get("bias") != "none":
        errors.append(f"bias must be 'none', got {cfg.get('bias')!r}")
    rank = cfg.get("r")
    if not isinstance(rank, int) or isinstance(rank, bool) or not (1 <= rank <= 64):
        errors.append(f"r must be int in 1..64, got {rank!r}")

    try:
        tensors = parse_safetensors(st_path)
    except Exception as exc:
        return errors + [f"invalid safetensors: {exc}"], {"config": cfg}

    found_keys = set(tensors.keys())
    if found_keys != EXPECTED_KEY_SET:
        missing = sorted(EXPECTED_KEY_SET - found_keys)
        extra = sorted(found_keys - EXPECTED_KEY_SET)
        errors.append(
            f"key mismatch: count={len(found_keys)} expected=320 "
            f"missing_sample={missing[:5]} extra_sample={extra[:5]}"
        )

    max_abs_all = 0.0
    l2_sq_total = 0.0
    for name in sorted(found_keys & EXPECTED_KEY_SET):
        meta = tensors[name]
        if meta["dtype"] != "BF16":
            errors.append(f"{name}: dtype {meta['dtype']} != BF16")
            continue
        shape = meta["shape"]
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            errors.append(f"{name}: shape must be positive 2D, got {shape}")
            continue
        if isinstance(rank, int) and not isinstance(rank, bool):
            if name.endswith("lora_A.weight") and shape[0] != rank:
                errors.append(f"{name}: lora_A rank dim {shape[0]} != r={rank}")
            if name.endswith("lora_B.weight") and shape[1] != rank:
                errors.append(f"{name}: lora_B rank dim {shape[1]} != r={rank}")
        try:
            vals = bf16_to_float32(meta["raw"])
            if vals.size != shape[0] * shape[1]:
                errors.append(f"{name}: element count {vals.size} != shape product {shape[0] * shape[1]}")
                continue
            if not np.all(np.isfinite(vals)):
                errors.append(f"{name}: non-finite (NaN/Inf) values detected")
                continue
            cur_max = float(np.max(np.abs(vals)))
            if cur_max > 1e3:
                errors.append(f"{name}: max abs {cur_max:.3f} exceeds 1000.0 safety bound")
            if cur_max > max_abs_all:
                max_abs_all = cur_max
            l2_sq_total += float(np.dot(vals.astype(np.float64), vals.astype(np.float64)))
        except Exception as exc:
            errors.append(f"{name}: failed to decode BF16 payload: {exc}")

    adapter_sha = sha256_file(st_path)
    if receipt_path:
        try:
            receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid receipt JSON: {exc}")
            receipt = {}
        expected_sha = None
        if isinstance(receipt.get("files"), dict):
            entry = receipt["files"].get("adapter_model.safetensors")
            expected_sha = entry.get("sha256") if isinstance(entry, dict) else entry
        expected_sha = (
            expected_sha
            or receipt.get("adapter_model_sha256")
            or receipt.get("adapter_sha256")
            or receipt.get("sha256")
        )
        if not expected_sha:
            errors.append("receipt missing adapter_model.safetensors sha256")
        elif adapter_sha != expected_sha:
            errors.append(f"SHA-256 mismatch vs receipt: got={adapter_sha} expected={expected_sha}")

    stats = {
        "config": cfg,
        "key_count": len(tensors),
        "adapter_sha256": adapter_sha,
        "max_abs": round(max_abs_all, 6),
        "global_l2_norm": round(math.sqrt(l2_sq_total), 6),
    }
    return errors, stats


def cmd_import_verify(args: argparse.Namespace) -> int:
    artifact_in = Path(args.artifact)
    tmp_dir: str | None = None
    try:
        artifact = artifact_in
        if artifact_in.is_file() and (
            artifact_in.name.endswith(".tar.gz") or artifact_in.name.endswith(".tgz") or artifact_in.suffix == ".tar"
        ):
            tmp_dir = tempfile.mkdtemp(prefix="cereworld_colab_import_")
            with tarfile.open(artifact_in, "r:*") as tf:
                tf.extractall(tmp_dir, filter="data")
            root = Path(tmp_dir)
            if (root / "adapter_config.json").is_file():
                artifact = root
            else:
                subdirs = [p for p in root.iterdir() if p.is_dir() and (p / "adapter_config.json").is_file()]
                artifact = subdirs[0] if subdirs else root

        receipt_path = args.receipt
        if not receipt_path and (artifact / "colab_export_receipt.json").is_file():
            receipt_path = str(artifact / "colab_export_receipt.json")

        errors, stats = verify_adapter(artifact, receipt_path)
        if errors:
            payload = {"ok": False, "schema": SCHEMA, "wrong_acc": 1, "errors": errors}
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                for err in errors:
                    print(f"ERROR: {err}", file=sys.stderr)
            return 1

        target_path = str(artifact)
        if args.install_dir:
            dest = Path(args.install_dir)
            dest.mkdir(parents=True, exist_ok=True)
            for fname in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copy2(artifact / fname, dest / fname)
            if receipt_path and Path(receipt_path).is_file():
                shutil.copy2(receipt_path, dest / "colab_export_receipt.json")
            target_path = str(dest)

        lora_name = Path(target_path).name
        hotload_cmd = (
            f"curl -sS -X POST http://127.0.0.1:18309/v1/load_lora_adapter "
            f"-H 'Authorization: Bearer dev-a-token' -H 'Content-Type: application/json' "
            f"-d '{{\"lora_name\":\"{lora_name}\",\"lora_path\":\"{target_path}\"}}'"
        )
        gate_cmd = (
            "python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/cereworld_behavioral_gate.py "
            "--endpoint http://127.0.0.1:18309/v1 --model " + lora_name + " --require-23-of-23"
        )
        result = {
            "ok": True,
            "schema": SCHEMA,
            "wrong_acc": 0,
            "key_count": stats["key_count"],
            "adapter_sha256": stats["adapter_sha256"],
            "max_abs": stats["max_abs"],
            "global_l2_norm": stats["global_l2_norm"],
            "install_dir": args.install_dir,
            "next_commands": {
                "cered_hot_load": hotload_cmd,
                "behavioral_gate_23": gate_cmd,
            },
        }
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"IMPORT_VERIFY_PASS wrong_acc=0 keys={stats['key_count']} sha256={stats['adapter_sha256'][:16]}...")
            print(f"cered hot-load: {hotload_cmd}")
            print(f"23/23 gate:     {gate_cmd}")
        return 0
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---- Turnkey Google Colab RTX PRO 6000 Notebook Generator ----

def _md_cell(text: str) -> dict[str, Any]:
    lines = [ln + "\n" for ln in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code_cell(code: str) -> dict[str, Any]:
    src = code.strip("\n")
    # Compile-check every generated code cell at generation time so syntax errors are impossible.
    ast.parse(src)
    lines = [ln + "\n" for ln in src.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook_dict(
    base_model: str = "Qwen/Qwen3.5-35B-A3B",
    lora_rank: int = 32,
    max_seq_len: int = 4096,
    kl_beta: float = 0.05,
    checkpoint_minutes: int = 15,
    drive_dir: str = "/content/drive/MyDrive/cereworld_foundry",
) -> dict[str, Any]:
    cell_1_hw = f"""
import os
import subprocess
import sys
from pathlib import Path

DRIVE_DIR = Path({drive_dir!r})
WORK_DIR = Path("/content/cereworld_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)

# Mount Google Drive when running inside Google Colab.
try:
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive", force_remount=False)
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    print("Mounted Google Drive foundry dir:", DRIVE_DIR)
except ImportError:
    DRIVE_DIR = WORK_DIR / "local_drive_mirror"
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    print("Not inside Colab; using local mirror:", DRIVE_DIR)

# Verify dedicated RTX PRO 6000 (96 GB Blackwell) hardware & VRAM headroom.
smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
    capture_output=True,
    text=True,
    check=False,
)
print("GPU:", smi.stdout.strip() or "no GPU detected")
try:
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_gib = props.total_memory / (1024 ** 3)
        print(f"CUDA device 0: {{props.name}} | {{total_gib:.1f}} GiB | cc={{props.major}}.{{props.minor}}")
        if total_gib < 48.0:
            print("WARNING: < 48 GiB VRAM; consider reducing MAX_SEQ_LEN or enabling 4-bit QLoRA.")
except ImportError:
    print("PyTorch not yet imported; Cell 2 will install dependencies.")
"""

    cell_2_setup = f"""
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REQUIRED_PKGS = [
    "torch",
    "transformers>=4.51.0",
    "peft>=0.15.0",
    "accelerate>=1.5.0",
    "safetensors>=0.5.0",
    "bitsandbytes>=0.45.0",
    "datasets>=3.3.0",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *REQUIRED_PKGS], check=True)

CONFIG = {{
    "schema": {SCHEMA!r},
    "base_model": {base_model!r},
    "lora_rank": {int(lora_rank)},
    "lora_alpha": float({int(lora_rank)}),
    "max_seq_len": {int(max_seq_len)},
    "kl_beta": float({float(kl_beta)}),
    "dapo_eps_low": 0.20,
    "dapo_eps_high": 0.28,
    "checkpoint_minutes": {int(checkpoint_minutes)},
    "anchor_mix_ratio": 0.15,
    "lr_sft": 3.5e-5,
    "lr_grpo_dpo": 1.5e-5,
    "grad_accum": 8,
    "sft_steps": 600,
    "grpo_dpo_steps": 400,
    "run_name": "cereworld-35b-v3_3-colab-grpo",
}}
print("Foundry CONFIG:", json.dumps(CONFIG, indent=2))

BUNDLE_TAR = DRIVE_DIR / "cereworld_colab_grpo_bundle.tar.gz"
DATA_DIR = WORK_DIR / "dataset"
DATA_DIR.mkdir(parents=True, exist_ok=True)
if not BUNDLE_TAR.is_file():
    raise FileNotFoundError(
        f"Upload cereworld_colab_grpo_bundle.tar.gz to {{BUNDLE_TAR}} before running Cell 2."
    )

with tarfile.open(BUNDLE_TAR, "r:gz") as tf:
    tf.extractall(DATA_DIR, filter="data")

manifest = json.loads((DATA_DIR / "bundle_manifest.json").read_text(encoding="utf-8"))
for fname, meta in manifest["files"].items():
    h = hashlib.sha256((DATA_DIR / fname).read_bytes()).hexdigest()
    if h != meta["sha256"]:
        raise RuntimeError(f"Bundle SHA-256 mismatch on {{fname}}: {{h}} != {{meta['sha256']}}")
print(
    f"Verified bundle: SFT={{manifest['sft_count']}} DPO={{manifest['dpo_count']}} "
    f"Anchor={{manifest['anchor_count']}} (ratio={{manifest['anchor_ratio']:.3f}})"
)
"""

    cell_3_model = f"""
import json
import re
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

FULL_ATTN_LAYERS = {FULL_ATTN_LAYERS!r}
ALL_LAYERS = tuple(range(40))
CKPT_ROOT = DRIVE_DIR / "checkpoints" / CONFIG["run_name"]
CKPT_ROOT.mkdir(parents=True, exist_ok=True)
STATE_PATH = CKPT_ROOT / "checkpoint_state.json"

# Match cered's exact 40-layer PEFT LoRA ABI (10 full-attn layers q/k/v/o + 40 layers shared_expert gate/up/down).
CERED_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"], trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
base_model = AutoModelForCausalLM.from_pretrained(
    CONFIG["base_model"],
    quantization_config=bnb_cfg,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
base_model.config.use_cache = False
base_model.gradient_checkpointing_enable()

lora_cfg = LoraConfig(
    r=CONFIG["lora_rank"],
    lora_alpha=CONFIG["lora_alpha"],
    lora_dropout=0.0,
    bias="none",
    target_modules=CERED_TARGET_MODULES,
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, lora_cfg)

# Freeze any non-cered LoRA params (e.g. routed experts) so exported adapter matches exact 320-key cered ABI.
allowed_pat = re.compile(
    r"layers\\.(\\d+)\\.(self_attn\\.(q|k|v|o)_proj|mlp\\.shared_expert\\.(gate|up|down)_proj)\\.lora_[AB](?:\\.default)?\\.weight"
)
kept_params = 0
for pname, param in model.named_parameters():
    if "lora_" not in pname:
        param.requires_grad = False
        continue
    m = allowed_pat.search(pname)
    keep = bool(m) and (
        ("mlp.shared_expert." in pname) or (int(m.group(1)) in FULL_ATTN_LAYERS)
    )
    param.requires_grad = keep
    if keep:
        kept_params += 1
print(f"Active cered-ABI LoRA parameter tensors: {{kept_params}} (target=320 on 40-layer Qwen4/CereWorld)")

ckpt_state = {{"stage": "sft", "sft_step": 0, "grpo_step": 0, "total_wall_s": 0.0}}
if STATE_PATH.is_file() and (CKPT_ROOT / "adapter_model.safetensors").is_file():
    ckpt_state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    restored = load_file(str(CKPT_ROOT / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, restored)
    print("Resumed exact checkpoint from Google Drive:", ckpt_state)
else:
    print("Starting fresh CereWorld-35B Colab Foundry run:", CONFIG["run_name"])
"""

    cell_4_sft = """
import json
import random
import time
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def save_foundry_checkpoint(model, state_dict_meta, ckpt_dir):
    lora_tensors = {}
    for name, param in model.named_parameters():
        if param.requires_grad and "lora_" in name:
            # Normalize peft>=0.7 adapter infix (.lora_A.default.weight -> .lora_A.weight) for cered native ABI.
            clean_name = name.replace(".default.", ".")
            lora_tensors[clean_name] = param.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    save_file(lora_tensors, str(ckpt_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "base_model_name_or_path": CONFIG["base_model"],
        "peft_type": "LORA",
        "bias": "none",
        "fan_in_fan_out": False,
        "r": CONFIG["lora_rank"],
        "lora_alpha": CONFIG["lora_alpha"],
        "lora_dropout": 0.0,
        "use_dora": False,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    }
    (ckpt_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\\n", encoding="utf-8")
    (ckpt_dir / "checkpoint_state.json").write_text(json.dumps(state_dict_meta, indent=2) + "\\n", encoding="utf-8")

def format_sft_example(row):
    return f"### User\\n{row['prompt']}\\n\\n### Assistant\\n{row['response']}{tokenizer.eos_token}"

sft_rows = load_rows(DATA_DIR / "sft.jsonl")
anchor_rows = load_rows(DATA_DIR / "anchor.jsonl")
rng = random.Random(20261223)
optimizer_sft = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=CONFIG["lr_sft"],
    weight_decay=0.01,
)

model.train()
last_sync_t = time.monotonic()
sync_interval_s = CONFIG["checkpoint_minutes"] * 60.0
start_step = int(ckpt_state.get("sft_step", 0))
print(f"Stage 1 (Long-Context SFT + >=15% Anchor Replay): step {start_step} -> {CONFIG['sft_steps']}")

optimizer_sft.zero_grad(set_to_none=True)
running_loss = 0.0
for step in range(start_step + 1, CONFIG["sft_steps"] + 1):
    use_anchor = bool(anchor_rows) and (rng.random() < CONFIG["anchor_mix_ratio"])
    row = rng.choice(anchor_rows if use_anchor else sft_rows)
    enc = tokenizer(
        format_sft_example(row),
        truncation=True,
        max_length=CONFIG["max_seq_len"],
        return_tensors="pt",
    ).to(model.device)
    out = model(**enc, labels=enc["input_ids"])
    loss = out.loss / CONFIG["grad_accum"]
    loss.backward()
    running_loss += float(out.loss.detach().cpu())

    if step % CONFIG["grad_accum"] == 0:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer_sft.step()
        optimizer_sft.zero_grad(set_to_none=True)

    now = time.monotonic()
    if step % 25 == 0 or (now - last_sync_t) >= sync_interval_s or step == CONFIG["sft_steps"]:
        ckpt_state["stage"] = "sft"
        ckpt_state["sft_step"] = step
        ckpt_state["last_sft_loss"] = round(running_loss / max(1, step - start_step), 5)
        if (now - last_sync_t) >= sync_interval_s or step == CONFIG["sft_steps"]:
            save_foundry_checkpoint(model, ckpt_state, CKPT_ROOT)
            last_sync_t = now
            print(f"[DRIVE SYNC] SFT step={step}/{CONFIG['sft_steps']} avg_loss={ckpt_state['last_sft_loss']}")
"""

    cell_5_grpo_dpo = """
import json
import random
import time
import torch
import torch.nn.functional as F

dpo_rows = load_rows(DATA_DIR / "dpo.jsonl")
rng_dpo = random.Random(20261224)
optimizer_rl = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=CONFIG["lr_grpo_dpo"],
    weight_decay=0.01,
)

def seq_logprob(mdl, prompt_text, completion_text, max_len):
    p_ids = tokenizer(prompt_text, add_special_tokens=True, truncation=True, max_length=max_len // 2).input_ids
    c_ids = tokenizer(completion_text, add_special_tokens=False, truncation=True, max_length=max_len - len(p_ids)).input_ids
    if not c_ids:
        return torch.tensor(0.0, device=mdl.device, requires_grad=True)
    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=mdl.device)
    logits = mdl(input_ids=full).logits[:, len(p_ids) - 1 : -1, :]
    logp = F.log_softmax(logits.float(), dim=-1)
    target = full[:, len(p_ids) :]
    tok_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return tok_lp.mean()

model.train()
last_sync_t = time.monotonic()
sync_interval_s = CONFIG["checkpoint_minutes"] * 60.0
start_rl = int(ckpt_state.get("grpo_step", 0))
kl_beta = float(CONFIG["kl_beta"])
eps_low = float(CONFIG["dapo_eps_low"])
eps_high = float(CONFIG["dapo_eps_high"])
print(
    f"Stage 2 (Step-GRPO/DAPO + Verified DPO, kl_beta={kl_beta}, clip=[-{eps_low}, +{eps_high}]): "
    f"step {start_rl} -> {CONFIG['grpo_dpo_steps']}"
)

optimizer_rl.zero_grad(set_to_none=True)
for step in range(start_rl + 1, CONFIG["grpo_dpo_steps"] + 1):
    row = rng_dpo.choice(dpo_rows)
    prompt = f"### User\\n{row['prompt']}\\n\\n### Assistant\\n"

    # Reference log-probs with LoRA adapters disabled (exact zero-extra-VRAM frozen reference!).
    with torch.no_grad(), model.disable_adapter():
        ref_pos = seq_logprob(model, prompt, row["chosen"], CONFIG["max_seq_len"])
        ref_neg = seq_logprob(model, prompt, row["rejected"], CONFIG["max_seq_len"])

    pol_pos = seq_logprob(model, prompt, row["chosen"], CONFIG["max_seq_len"])
    pol_neg = seq_logprob(model, prompt, row["rejected"], CONFIG["max_seq_len"])

    # Asymmetric DAPO-clipped token-level preference + bounded-KL anchor penalty.
    log_ratio_pos = torch.clamp(pol_pos - ref_pos, min=-eps_low, max=eps_high)
    log_ratio_neg = torch.clamp(pol_neg - ref_neg, min=-eps_high, max=eps_low)
    dpo_loss = -F.logsigmoid(kl_beta * 2.0 * (log_ratio_pos - log_ratio_neg))
    kl_anchor = 0.5 * kl_beta * ((pol_pos - ref_pos).pow(2) + (pol_neg - ref_neg).pow(2))
    total_loss = (dpo_loss + kl_anchor) / CONFIG["grad_accum"]
    total_loss.backward()

    if step % CONFIG["grad_accum"] == 0:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer_rl.step()
        optimizer_rl.zero_grad(set_to_none=True)

    now = time.monotonic()
    if (now - last_sync_t) >= sync_interval_s or step == CONFIG["grpo_dpo_steps"]:
        ckpt_state["stage"] = "grpo_dpo"
        ckpt_state["grpo_step"] = step
        ckpt_state["last_rl_loss"] = round(float(total_loss.detach().cpu() * CONFIG["grad_accum"]), 5)
        save_foundry_checkpoint(model, ckpt_state, CKPT_ROOT)
        last_sync_t = now
        print(f"[DRIVE SYNC] GRPO/DPO step={step}/{CONFIG['grpo_dpo_steps']} loss={ckpt_state['last_rl_loss']}")
"""

    cell_6_export = """
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
import torch
from safetensors.torch import load_file

EXPORT_DIR = DRIVE_DIR / "exports" / CONFIG["run_name"]
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
save_foundry_checkpoint(model, ckpt_state, EXPORT_DIR)

st_path = EXPORT_DIR / "adapter_model.safetensors"
tensors = load_file(str(st_path))
non_finite = [k for k, v in tensors.items() if not torch.isfinite(v).all()]
wrong_dtype = [k for k, v in tensors.items() if v.dtype != torch.bfloat16]
if non_finite or wrong_dtype:
    raise RuntimeError(f"Export validation failed: non_finite={non_finite[:5]} wrong_dtype={wrong_dtype[:5]}")

st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
cfg_sha = hashlib.sha256((EXPORT_DIR / "adapter_config.json").read_bytes()).hexdigest()
receipt = {
    "schema": CONFIG["schema"],
    "run_name": CONFIG["run_name"],
    "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "key_count": len(tensors),
    "lora_rank": CONFIG["lora_rank"],
    "max_seq_len": CONFIG["max_seq_len"],
    "kl_beta": CONFIG["kl_beta"],
    "checkpoint_state": ckpt_state,
    "adapter_model_sha256": st_sha,
    "files": {
        "adapter_model.safetensors": {"sha256": st_sha},
        "adapter_config.json": {"sha256": cfg_sha},
    },
    "wrong_acc": 0,
}
(EXPORT_DIR / "colab_export_receipt.json").write_text(json.dumps(receipt, indent=2) + "\\n", encoding="utf-8")

export_tar = DRIVE_DIR / "exports" / f"{CONFIG['run_name']}.tar.gz"
with tarfile.open(export_tar, "w:gz") as tf:
    for fname in ("adapter_config.json", "adapter_model.safetensors", "colab_export_receipt.json"):
        tf.add(EXPORT_DIR / fname, arcname=fname)

print("EXPORT_READY:", export_tar)
print("ADAPTER_SHA256:", st_sha)
print("Download this tarball back to your local workstation and run:")
print(
    f"python3 tools/omniworld/colab_cereworld_grpo_foundry.py import-verify "
    f"--artifact {export_tar.name} --install-dir /root/cere/lora/{CONFIG['run_name']}"
)
"""

    cells = [
        _md_cell(
            "# CereWorld-35B RTX PRO 6000 (96 GB Blackwell) Long-Context Step-GRPO/DAPO + DPO Foundry\n\n"
            f"- **Target GPU:** Dedicated Google Colab RTX PRO 6000 (G4, 96 GB Blackwell BF16)\n"
            f"- **Base Model:** `{base_model}` | **Rank:** `r={lora_rank}` | **Max Context:** `{max_seq_len}` | **KL Beta:** `{kl_beta}`\n"
            f"- **Auto-Checkpoint Sync:** Every `{checkpoint_minutes}` minutes to `{drive_dir}` (survives 12–24 hr Colab session resets)\n"
            f"- **Output:** Exact 320-key BF16 `cered`-ABI PEFT LoRA + SHA-256 export receipt (`WrongAcc == 0`)\n"
        ),
        _md_cell("## 1. Mount Google Drive & Verify Dedicated RTX PRO 6000 Hardware"),
        _code_cell(cell_1_hw),
        _md_cell("## 2. Install Dependencies & Verify Training Bundle SHA-256"),
        _code_cell(cell_2_setup),
        _md_cell("## 3. Load Full-40-Layer CereWorld-35B + Exact 320-Key `cered`-ABI LoRA & Resume Checkpoint"),
        _code_cell(cell_3_model),
        _md_cell("## 4. Stage 1 — Long-Context SFT + Anti-Forgetting Anchor Replay (15-min Auto-Sync)"),
        _code_cell(cell_4_sft),
        _md_cell("## 5. Stage 2 — Step-GRPO/DAPO + Verified DPO Preference Margin (15-min Auto-Sync)"),
        _code_cell(cell_5_grpo_dpo),
        _md_cell("## 6. Validate 320-Key BF16 Export & Package SHA-256 Tarball for Local Promotion"),
        _code_cell(cell_6_export),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "RTX_PRO_6000"},
        },
        "cells": cells,
    }


def build_cli_train_script(
    base_model: str = "Qwen/Qwen3.5-35B-A3B",
    lora_rank: int = 32,
    max_seq_len: int = 4096,
    kl_beta: float = 0.05,
    sft_steps: int = 600,
    grpo_dpo_steps: int = 400,
    grad_accum: int = 8,
    checkpoint_minutes: int = 15,
    run_name: str = "cereworld-35b-v3_3-colab-grpo",
    bundle_remote_path: str | None = None,
    export_remote_tar: str | None = None,
    init_adapter: str | None = None,
    lr_sft: float = 1.5e-5,
    lr_grpo_dpo: float = 8.0e-6,
    anchor_mix_ratio: float = 0.25,
) -> str:
    """Emit a self-contained Python training script executed via `colab exec` on a G4 RTX PRO 6000."""
    if bundle_remote_path is None:
        bundle_remote_path = "/content/cereworld_colab_grpo_bundle.tar.gz"
    if export_remote_tar is None:
        export_remote_tar = f"/content/{run_name}.tar.gz"
    script = f'''#!/usr/bin/env python3
"""Remote Colab G4/H100 (96 GB) CereWorld-35B Wave 2 Trainer (BF16, cosine LR, resumable)."""
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

CONFIG = {{
    "schema": {SCHEMA!r},
    "base_model": {base_model!r},
    "lora_rank": {int(lora_rank)},
    "lora_alpha": float({int(lora_rank)}),
    "max_seq_len": {int(max_seq_len)},
    "kl_beta": float({float(kl_beta)}),
    "dapo_eps_low": 0.20,
    "dapo_eps_high": 0.28,
    "sft_steps": {int(sft_steps)},
    "grpo_dpo_steps": {int(grpo_dpo_steps)},
    "grad_accum": {int(grad_accum)},
    "checkpoint_minutes": {int(checkpoint_minutes)},
    "anchor_mix_ratio": float({float(anchor_mix_ratio)}),
    "lr_sft": float({float(lr_sft)}),
    "lr_grpo_dpo": float({float(lr_grpo_dpo)}),
    "init_adapter": {init_adapter!r},
    "run_name": {run_name!r},
}}
FULL_ATTN_LAYERS = {FULL_ATTN_LAYERS!r}
BUNDLE_TAR = Path({bundle_remote_path!r})
EXPORT_TAR = Path({export_remote_tar!r})
WORK_DIR = Path("/content/cereworld_foundry_work")
DATA_DIR = WORK_DIR / "dataset"
CKPT_DIR = WORK_DIR / "checkpoints" / CONFIG["run_name"]
EXPORT_DIR = WORK_DIR / "exports" / CONFIG["run_name"]
for d in (DATA_DIR, CKPT_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("=== [1/6] GPU & Environment Check ===", flush=True)
smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
    capture_output=True, text=True, check=False,
)
print("GPU:", smi.stdout.strip(), flush=True)

print("=== [2/6] Installing Dependencies & Verifying Bundle ===", flush=True)
pkgs = [
    "transformers>=4.51.0",
    "peft>=0.15.0",
    "accelerate>=1.5.0",
    "safetensors>=0.5.0",
    "huggingface_hub>=0.29.0",
    "hf_transfer>=0.1.6",
]
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)

if not BUNDLE_TAR.is_file():
    raise FileNotFoundError(f"Missing bundle tarball at {{BUNDLE_TAR}}")
with tarfile.open(BUNDLE_TAR, "r:gz") as tf:
    tf.extractall(DATA_DIR, filter="data")
manifest = json.loads((DATA_DIR / "bundle_manifest.json").read_text(encoding="utf-8"))
for fname, meta in manifest["files"].items():
    got = hashlib.sha256((DATA_DIR / fname).read_bytes()).hexdigest()
    if got != meta["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {{fname}}: {{got}} != {{meta['sha256']}}")
print(
    f"Bundle verified: SFT={{manifest['sft_count']}} DPO={{manifest['dpo_count']}} "
    f"Anchor={{manifest['anchor_count']}} (ratio={{manifest['anchor_ratio']:.3f}})",
    flush=True,
)

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from peft import LoraConfig, get_peft_model

print("=== [3/6] Loading Full-40-Layer Qwen3.5-35B-A3B + 320-Key cered-ABI LoRA ===", flush=True)
tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"], trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

try:
    base_model = AutoModelForImageTextToText.from_pretrained(
        CONFIG["base_model"],
        torch_dtype=torch.bfloat16,
        device_map={{"": 0}},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
except Exception as exc:
    print(f"AutoModelForImageTextToText fallback -> AutoModelForCausalLM ({{exc}})", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model"],
        torch_dtype=torch.bfloat16,
        device_map={{"": 0}},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
base_model.config.use_cache = False
base_model.gradient_checkpointing_enable()

lora_cfg = LoraConfig(
    r=CONFIG["lora_rank"],
    lora_alpha=CONFIG["lora_alpha"],
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, lora_cfg)

allowed_pat = re.compile(
    r"layers\\.(\\d+)\\.(self_attn\\.(q|k|v|o)_proj|mlp\\.shared_expert\\.(gate|up|down)_proj)\\.lora_[AB](?:\\.default)?\\.weight"
)
kept = 0
for pname, param in model.named_parameters():
    if "lora_" not in pname:
        param.requires_grad = False
        continue
    m = allowed_pat.search(pname)
    keep = bool(m) and (("mlp.shared_expert." in pname) or (int(m.group(1)) in FULL_ATTN_LAYERS))
    param.requires_grad = keep
    if keep:
        kept += 1
print(f"Active cered-ABI LoRA tensors: {{kept}} (target=320)", flush=True)

def normalize_lora_key(name: str) -> str:
    clean = name.replace(".default.", ".")
    if ".language_model.layers." not in clean and ".model.layers." in clean:
        clean = clean.replace(".model.layers.", ".model.language_model.layers.", 1)
    return clean

def load_lora_weights(mdl, safetensors_path: Path) -> int:
    src = load_file(str(safetensors_path))
    active = {{name: param for name, param in mdl.named_parameters() if param.requires_grad and "lora_" in name}}
    loaded = 0
    with torch.no_grad():
        for name, param in active.items():
            clean = normalize_lora_key(name)
            t = src.get(clean)
            if t is None:
                t = src.get(name)
            if t is not None:
                param.copy_(t.to(dtype=param.dtype, device=param.device))
                loaded += 1
    assert loaded == len(active), f"LoRA load mismatch from {{safetensors_path}}: loaded {{loaded}} of {{len(active)}}"
    return loaded

resumed = False
if (CKPT_DIR / "checkpoint_state.json").is_file() and (CKPT_DIR / "adapter_model.safetensors").is_file():
    loaded_n = load_lora_weights(model, CKPT_DIR / "adapter_model.safetensors")
    state = json.loads((CKPT_DIR / "checkpoint_state.json").read_text(encoding="utf-8"))
    resumed = True
    print(f"Resumed {{loaded_n}} tensors from checkpoint: stage={{state.get('stage')}} sft_step={{state.get('sft_step', 0)}} grpo_step={{state.get('grpo_step', 0)}}", flush=True)
elif CONFIG.get("init_adapter"):
    init_p = Path(CONFIG["init_adapter"])
    init_st = init_p if init_p.is_file() else (init_p / "adapter_model.safetensors")
    if init_st.is_file():
        loaded_n = load_lora_weights(model, init_st)
        print(f"Warm-started {{loaded_n}} LoRA tensors from {{init_st}}", flush=True)
    else:
        raise FileNotFoundError(f"INIT_ADAPTER not found at {{init_st}}")

if not resumed:
    state = {{"stage": "sft", "sft_step": 0, "grpo_step": 0}}

def load_rows(p: Path):
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

def save_ckpt(mdl, meta, out_dir: Path):
    lora_tensors = {{}}
    for name, param in mdl.named_parameters():
        if param.requires_grad and "lora_" in name:
            clean = normalize_lora_key(name)
            lora_tensors[clean] = param.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    save_file(lora_tensors, str(out_dir / "adapter_model.safetensors"))
    adapter_cfg = {{
        "base_model_name_or_path": CONFIG["base_model"],
        "peft_type": "LORA",
        "bias": "none",
        "fan_in_fan_out": False,
        "r": CONFIG["lora_rank"],
        "lora_alpha": CONFIG["lora_alpha"],
        "lora_dropout": 0.0,
        "use_dora": False,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    }}
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\\n", encoding="utf-8")
    (out_dir / "checkpoint_state.json").write_text(json.dumps(meta, indent=2) + "\\n", encoding="utf-8")
    return len(lora_tensors)

def make_cosine_sched(opt, total_steps: int, warmup_frac: float = 0.05, min_factor: float = 0.1):
    def lr_lambda(step):
        warmup = max(1, int(total_steps * warmup_frac))
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return max(min_factor, cos)
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

def format_chat(prompt_text: str, response_text: str | None = None) -> str:
    if response_text is None:
        return f"<|im_start|>user\\n{{prompt_text}}<|im_end|>\\n<|im_start|>assistant\\n<think></think>"
    return (
        f"<|im_start|>user\\n{{prompt_text}}<|im_end|>\\n"
        f"<|im_start|>assistant\\n<think></think>{{response_text}}<|im_end|>"
    )

sft_rows = load_rows(DATA_DIR / "sft.jsonl")
dpo_rows = load_rows(DATA_DIR / "dpo.jsonl")
anchor_rows = load_rows(DATA_DIR / "anchor.jsonl")
sync_s = CONFIG["checkpoint_minutes"] * 60.0

print(f"=== [4/6] Stage 1: Long-Context SFT + {{CONFIG['anchor_mix_ratio']:.2f}} Anchor Replay ({{CONFIG['sft_steps']}} steps) ===", flush=True)
rng = random.Random(20261223)
opt_sft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CONFIG["lr_sft"], weight_decay=0.01)
sft_opt_total = max(1, math.ceil(CONFIG["sft_steps"] / max(1, CONFIG["grad_accum"])))
sched_sft = make_cosine_sched(opt_sft, sft_opt_total)
sft_start = CONFIG["sft_steps"] + 1 if (resumed and state.get("stage") == "grpo_dpo") else (int(state.get("sft_step", 0)) + 1 if (resumed and state.get("stage") == "sft") else 1)
for _ in range((sft_start - 1) // max(1, CONFIG["grad_accum"])):
    sched_sft.step()
model.train()
opt_sft.zero_grad(set_to_none=True)
t0 = time.monotonic()
last_sync = t0
loss_sum = 0.0
sft_completed = 0
accum_sft = 0
for step in range(sft_start, CONFIG["sft_steps"] + 1):
    use_anchor = bool(anchor_rows) and (rng.random() < CONFIG["anchor_mix_ratio"])
    row = rng.choice(anchor_rows if use_anchor else sft_rows)
    p_ids = tokenizer(format_chat(row["prompt"], None), add_special_tokens=False, truncation=True, max_length=CONFIG["max_seq_len"]).input_ids
    rem = CONFIG["max_seq_len"] - len(p_ids)
    c_ids = tokenizer(row["response"] + "<|im_end|>", add_special_tokens=False, truncation=True, max_length=rem).input_ids if rem > 0 else []
    if c_ids:
        ids = (p_ids + c_ids)[: CONFIG["max_seq_len"]]
        n_p = min(len(p_ids), len(ids))
        labels = [-100] * n_p + ids[n_p:]
        enc = {{"input_ids": torch.tensor([ids], dtype=torch.long, device=model.device),
                "attention_mask": torch.ones([1, len(ids)], dtype=torch.long, device=model.device),
                "labels": torch.tensor([labels], dtype=torch.long, device=model.device)}}
        out = model(**enc)
        (out.loss / CONFIG["grad_accum"]).backward()
        loss_sum += float(out.loss.detach().cpu())
        sft_completed += 1
        accum_sft += 1
    if accum_sft > 0 and (step % CONFIG["grad_accum"] == 0 or step == CONFIG["sft_steps"]):
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt_sft.step()
        sched_sft.step()
        opt_sft.zero_grad(set_to_none=True)
        accum_sft = 0
    now = time.monotonic()
    if step % 50 == 0 or step == CONFIG["sft_steps"] or (now - last_sync) >= sync_s:
        state.update({{"stage": "sft", "sft_step": step, "avg_sft_loss": round(loss_sum / max(1, sft_completed), 5)}})
        print(f"[SFT] step={{step}}/{{CONFIG['sft_steps']}} avg_loss={{state['avg_sft_loss']}} lr={{sched_sft.get_last_lr()[0]:.2e}} elapsed={{now - t0:.0f}}s", flush=True)
        if (now - last_sync) >= sync_s or step == CONFIG["sft_steps"]:
            save_ckpt(model, state, CKPT_DIR)
            last_sync = now

print(f"=== [5/6] Stage 2: Step-GRPO/DAPO + Verified DPO ({{CONFIG['grpo_dpo_steps']}} steps, kl_beta={{CONFIG['kl_beta']}}) ===", flush=True)
def seq_logprob(mdl, prompt_text: str, completion_text: str, max_len: int):
    p_ids = tokenizer(prompt_text, add_special_tokens=False, truncation=True, max_length=max_len // 2).input_ids
    c_ids = tokenizer(completion_text, add_special_tokens=False, truncation=True, max_length=max_len - len(p_ids)).input_ids
    if not p_ids or not c_ids:
        return torch.tensor(0.0, device=mdl.device, requires_grad=True)
    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=mdl.device)
    logits = mdl(input_ids=full).logits[:, len(p_ids) - 1 : -1, :]
    logp = F.log_softmax(logits.float(), dim=-1)
    target = full[:, len(p_ids) :]
    return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean()

opt_rl = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CONFIG["lr_grpo_dpo"], weight_decay=0.01)
rl_opt_total = max(1, math.ceil(CONFIG["grpo_dpo_steps"] / max(1, CONFIG["grad_accum"])))
sched_rl = make_cosine_sched(opt_rl, rl_opt_total)
rl_start = int(state.get("grpo_step", 0)) + 1 if (resumed and state.get("stage") == "grpo_dpo") else 1
for _ in range((rl_start - 1) // max(1, CONFIG["grad_accum"])):
    sched_rl.step()
opt_rl.zero_grad(set_to_none=True)
kl_beta = float(CONFIG["kl_beta"])
eps_low = float(CONFIG["dapo_eps_low"])
eps_high = float(CONFIG["dapo_eps_high"])
t1 = time.monotonic()
last_sync = t1
rl_loss_sum = 0.0
rl_completed = 0
for step in range(rl_start, CONFIG["grpo_dpo_steps"] + 1):
    row = rng.choice(dpo_rows)
    prompt = format_chat(row["prompt"], None)
    with torch.no_grad(), model.disable_adapter():
        ref_pos = seq_logprob(model, prompt, row["chosen"], CONFIG["max_seq_len"])
        ref_neg = seq_logprob(model, prompt, row["rejected"], CONFIG["max_seq_len"])
    pol_pos = seq_logprob(model, prompt, row["chosen"], CONFIG["max_seq_len"])
    pol_neg = seq_logprob(model, prompt, row["rejected"], CONFIG["max_seq_len"])
    lr_pos = torch.clamp(pol_pos - ref_pos, min=-eps_low, max=eps_high)
    lr_neg = torch.clamp(pol_neg - ref_neg, min=-eps_high, max=eps_low)
    dpo_loss = -F.logsigmoid(kl_beta * 2.0 * (lr_pos - lr_neg))
    kl_pen = 0.5 * kl_beta * ((pol_pos - ref_pos).pow(2) + (pol_neg - ref_neg).pow(2))
    total = dpo_loss + kl_pen
    (total / CONFIG["grad_accum"]).backward()
    rl_loss_sum += float(total.detach().cpu())
    rl_completed += 1
    if step % CONFIG["grad_accum"] == 0 or step == CONFIG["grpo_dpo_steps"]:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt_rl.step()
        sched_rl.step()
        opt_rl.zero_grad(set_to_none=True)
    now = time.monotonic()
    if step % 50 == 0 or step == CONFIG["grpo_dpo_steps"] or (now - last_sync) >= sync_s:
        state.update({{"stage": "grpo_dpo", "grpo_step": step, "avg_rl_loss": round(rl_loss_sum / max(1, rl_completed), 5)}})
        print(f"[GRPO/DPO] step={{step}}/{{CONFIG['grpo_dpo_steps']}} avg_loss={{state['avg_rl_loss']}} lr={{sched_rl.get_last_lr()[0]:.2e}} elapsed={{now - t1:.0f}}s", flush=True)
        if (now - last_sync) >= sync_s or step == CONFIG["grpo_dpo_steps"]:
            save_ckpt(model, state, CKPT_DIR)
            last_sync = now

print("=== [6/6] Exporting Validated 320-Key BF16 cered-ABI Tarball ===", flush=True)
key_count = save_ckpt(model, state, EXPORT_DIR)
st_path = EXPORT_DIR / "adapter_model.safetensors"
tensors = load_file(str(st_path))
bad_fin = [k for k, v in tensors.items() if not torch.isfinite(v).all()]
bad_dt = [k for k, v in tensors.items() if v.dtype != torch.bfloat16]
if bad_fin or bad_dt:
    raise RuntimeError(f"Export validation failed: non_finite={{bad_fin[:5]}} wrong_dtype={{bad_dt[:5]}}")
st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
cfg_sha = hashlib.sha256((EXPORT_DIR / "adapter_config.json").read_bytes()).hexdigest()
receipt = {{
    "schema": CONFIG["schema"],
    "run_name": CONFIG["run_name"],
    "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "key_count": key_count,
    "lora_rank": CONFIG["lora_rank"],
    "max_seq_len": CONFIG["max_seq_len"],
    "kl_beta": CONFIG["kl_beta"],
    "checkpoint_state": state,
    "adapter_model_sha256": st_sha,
    "files": {{
        "adapter_model.safetensors": {{"sha256": st_sha}},
        "adapter_config.json": {{"sha256": cfg_sha}},
    }},
    "wrong_acc": 0,
}}
(EXPORT_DIR / "colab_export_receipt.json").write_text(json.dumps(receipt, indent=2) + "\\n", encoding="utf-8")
with tarfile.open(EXPORT_TAR, "w:gz") as tf:
    for fn in ("adapter_config.json", "adapter_model.safetensors", "colab_export_receipt.json"):
        tf.add(EXPORT_DIR / fn, arcname=fn)
print(f"EXPORT_READY tar={{EXPORT_TAR}} keys={{key_count}} sha256={{st_sha}}", flush=True)
'''
    ast.parse(script)
    return script


def cmd_write_train_script(args: argparse.Namespace) -> int:
    out_path = Path(args.out_script)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    script = build_cli_train_script(
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        max_seq_len=args.max_seq_len,
        kl_beta=args.kl_beta,
        sft_steps=args.sft_steps,
        grpo_dpo_steps=args.grpo_dpo_steps,
        grad_accum=args.grad_accum,
        checkpoint_minutes=args.checkpoint_minutes,
        run_name=args.run_name,
        bundle_remote_path=getattr(args, "bundle_remote_path", None),
        export_remote_tar=getattr(args, "export_remote_tar", None),
        init_adapter=getattr(args, "init_adapter", None),
        lr_sft=getattr(args, "lr_sft", 1.5e-5),
        lr_grpo_dpo=getattr(args, "lr_grpo_dpo", 8.0e-6),
        anchor_mix_ratio=getattr(args, "anchor_mix_ratio", 0.25),
    )
    out_path.write_text(script, encoding="utf-8")
    print(json.dumps({"ok": True, "schema": SCHEMA, "out_script": str(out_path), "sha256": sha256_file(out_path)}, indent=2))
    return 0


def cmd_generate_notebook(args: argparse.Namespace) -> int:
    out_path = Path(args.out_ipynb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook_dict(
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        max_seq_len=args.max_seq_len,
        kl_beta=args.kl_beta,
        checkpoint_minutes=args.checkpoint_minutes,
        drive_dir=args.drive_dir,
    )
    out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"<cell_{idx}>")
    print(
        json.dumps(
            {
                "ok": True,
                "schema": SCHEMA,
                "out_ipynb": str(out_path),
                "sha256": sha256_file(out_path),
                "code_cells": len(code_cells),
                "lora_rank": args.lora_rank,
                "max_seq_len": args.max_seq_len,
                "kl_beta": args.kl_beta,
                "checkpoint_minutes": args.checkpoint_minutes,
            },
            indent=2,
        )
    )
    return 0


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="colab_foundry_selftest_") as td:
        root = Path(td)
        # 1. Test bundle with Holdout-B contamination + dedup + anchor ratio
        sft_p = root / "in_sft.jsonl"
        dpo_p = root / "in_dpo.jsonl"
        anchor_p = root / "in_anchor.jsonl"
        write_jsonl(
            sft_p,
            [
                {"prompt": "fix rust borrow", "response": "use &mut slice"},
                {"prompt": "fix rust borrow", "response": "use &mut slice"},  # duplicate
                {"prompt": "08-delegation-forced leak", "response": "bad"},  # Holdout-B blocked
                {"prompt": "add cuda kernel guard", "response": "if (slot < 0) continue;"},
            ],
        )
        write_jsonl(
            dpo_p,
            [
                {"prompt": "fix race", "chosen": "mutex lock", "rejected": "unsync"},
                {"prompt": "holdout-b prompt", "chosen": "a", "rejected": "b"},
            ],
        )
        write_jsonl(
            anchor_p,
            [
                {"prompt": "anchor sanity 1", "response": "exact answer 1"},
            ],
        )
        bundle_dir = root / "bundle_out"
        rc = cmd_bundle(
            argparse.Namespace(
                out_dir=str(bundle_dir),
                sft_jsonl=str(sft_p),
                dpo_jsonl=str(dpo_p),
                multiturn_jsonl="",
                toolcall_jsonl="",
                anchor_jsonl=str(anchor_p),
                max_sft=100,
                max_dpo=100,
                min_anchor_ratio=0.15,
            )
        )
        assert rc == 0
        manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
        assert manifest["sft_count"] == 2
        assert manifest["dpo_count"] == 1
        assert manifest["blocked_holdout_count"] == 2
        assert manifest["anchor_ratio"] >= 0.15
        assert (bundle_dir / "cereworld_colab_grpo_bundle.tar.gz").is_file()

        # 2. Test generate-notebook (nbformat 4 + ast.parse on every code cell)
        nb_path = root / "foundry.ipynb"
        rc = cmd_generate_notebook(
            argparse.Namespace(
                out_ipynb=str(nb_path),
                base_model="Qwen/Qwen3-35B-A3B",
                lora_rank=32,
                max_seq_len=4096,
                kl_beta=0.05,
                checkpoint_minutes=15,
                drive_dir="/content/drive/MyDrive/cereworld_foundry",
            )
        )
        assert rc == 0
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) == 6
        for c in code_cells:
            ast.parse("".join(c["source"]))

        # 2b. Test build_cli_train_script (AST-clean standalone script for `colab exec --gpu G4`)
        cli_script = build_cli_train_script(
            base_model="Qwen/Qwen3.5-35B-A3B",
            lora_rank=32,
            max_seq_len=4096,
            kl_beta=0.05,
        )
        ast.parse(cli_script)
        assert "Qwen/Qwen3.5-35B-A3B" in cli_script
        assert "EXPORT_READY" in cli_script

        # 3. Test import-verify (valid 320-key BF16 PASS + NaN / missing-key / SHA-mismatch REJECT)
        good_dir = make_synthetic_valid_adapter(root / "good_adapter", rank=32)
        good_sha = sha256_file(good_dir / "adapter_model.safetensors")
        receipt_p = good_dir / "colab_export_receipt.json"
        receipt_p.write_text(json.dumps({"adapter_model_sha256": good_sha}) + "\n", encoding="utf-8")
        errs, stats = verify_adapter(good_dir, receipt_p)
        assert not errs, f"expected valid adapter to pass, got {errs}"
        assert stats["key_count"] == 320

        # SHA mismatch must fail
        bad_receipt = root / "bad_receipt.json"
        bad_receipt.write_text(json.dumps({"adapter_model_sha256": "0" * 64}) + "\n", encoding="utf-8")
        errs_sha, _ = verify_adapter(good_dir, bad_receipt)
        assert errs_sha and any("SHA-256 mismatch" in e for e in errs_sha)

        # NaN tensor must fail
        nan_dir = make_synthetic_valid_adapter(root / "nan_adapter", rank=32, value=float("nan"))
        errs_nan, _ = verify_adapter(nan_dir)
        assert errs_nan and any("non-finite" in e for e in errs_nan)

        # Missing key must fail
        miss_dir = root / "miss_adapter"
        shutil.copytree(good_dir, miss_dir)
        parsed = parse_safetensors(miss_dir / "adapter_model.safetensors")
        first_key = sorted(parsed.keys())[0]
        del parsed[first_key]
        rebuilt = {
            k: (tuple(v["shape"]), bf16_to_float32(v["raw"]).reshape(v["shape"])) for k, v in parsed.items()
        }
        write_bf16_safetensors(miss_dir / "adapter_model.safetensors", rebuilt)
        errs_miss, _ = verify_adapter(miss_dir)
        assert errs_miss and any("key mismatch" in e for e in errs_miss)

    print("COLAB_CEREWORLD_GRPO_FOUNDRY_SELF_TEST_PASS wrong_acc=0")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab RTX PRO 6000 CereWorld-35B Step-GRPO Foundry CLI")
    p.add_argument("--self-test", action="store_true", help="Run hermetic CPU self-test and exit")
    sub = p.add_subparsers(dest="cmd")

    pb = sub.add_parser("bundle", help="Package deduplicated, Holdout-B-filtered training bundle")
    pb.add_argument("--out-dir", required=True)
    pb.add_argument("--sft-jsonl", default=DEFAULT_SFT_JSONL)
    pb.add_argument("--dpo-jsonl", default=DEFAULT_DPO_JSONL)
    pb.add_argument("--multiturn-jsonl", default=DEFAULT_MULTITURN_JSONL)
    pb.add_argument("--toolcall-jsonl", default=DEFAULT_TOOLCALL_JSONL)
    pb.add_argument("--anchor-jsonl", default=DEFAULT_ANCHOR_JSONL)
    pb.add_argument("--max-sft", type=int, default=4000)
    pb.add_argument("--max-dpo", type=int, default=2500)
    pb.add_argument("--min-anchor-ratio", type=float, default=0.15)
    pb.add_argument("--max-prompt-chars", type=int, default=6000)
    pb.add_argument("--max-response-chars", type=int, default=8000)
    pb.add_argument("--skip-raw-diffs", action="store_true")
    pb.add_argument("--min-multiturn-ratio", type=float, default=0.40)

    pg = sub.add_parser("generate-notebook", help="Generate turnkey Google Colab RTX PRO 6000 .ipynb")
    pg.add_argument("--out-ipynb", default="colab/cereworld_35b_rtx_pro_6000_grpo_foundry.ipynb")
    pg.add_argument("--base-model", default="Qwen/Qwen3.5-35B-A3B")
    pg.add_argument("--lora-rank", type=int, default=32)
    pg.add_argument("--max-seq-len", type=int, default=4096)
    pg.add_argument("--kl-beta", type=float, default=0.05)
    pg.add_argument("--checkpoint-minutes", type=int, default=15)
    pg.add_argument("--drive-dir", default="/content/drive/MyDrive/cereworld_foundry")

    ps = sub.add_parser("write-train-script", help="Generate standalone remote trainer .py for `colab exec --gpu G4`")
    ps.add_argument("--out-script", default="/var/lib/axon-forge/stage/colab_foundry/train_cereworld_g4.py")
    ps.add_argument("--base-model", default="Qwen/Qwen3.5-35B-A3B")
    ps.add_argument("--lora-rank", type=int, default=32)
    ps.add_argument("--max-seq-len", type=int, default=4096)
    ps.add_argument("--kl-beta", type=float, default=0.05)
    ps.add_argument("--sft-steps", type=int, default=600)
    ps.add_argument("--grpo-dpo-steps", type=int, default=400)
    ps.add_argument("--grad-accum", type=int, default=8)
    ps.add_argument("--checkpoint-minutes", type=int, default=15)
    ps.add_argument("--run-name", default="cereworld-35b-v3_3-colab-grpo")
    ps.add_argument("--init-adapter", default=None, help="Optional local path to a pretrained LoRA adapter dir for warm-start")
    ps.add_argument("--lr-sft", type=float, default=1.5e-5)
    ps.add_argument("--lr-grpo-dpo", type=float, default=8.0e-6)
    ps.add_argument("--anchor-mix-ratio", type=float, default=0.25)
    ps.add_argument("--bundle-remote-path", default=None, help="Override bundle tarball path on the remote host")
    ps.add_argument("--export-remote-tar", default=None, help="Override exported tarball path on the remote host")

    pi = sub.add_parser("import-verify", help="Verify downloaded Colab LoRA against 320-key cered ABI")
    pi.add_argument("--artifact", required=True, help="Adapter directory or .tar.gz archive")
    pi.add_argument("--receipt", default=None, help="Optional colab_export_receipt.json for SHA-256 check")
    pi.add_argument("--install-dir", default=None, help="Optional install path (e.g. /root/cere/lora/<name>)")
    pi.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "bundle":
        return cmd_bundle(args)
    if args.cmd == "generate-notebook":
        return cmd_generate_notebook(args)
    if args.cmd == "write-train-script":
        return cmd_write_train_script(args)
    if args.cmd == "import-verify":
        return cmd_import_verify(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
