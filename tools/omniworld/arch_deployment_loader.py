#!/usr/bin/env python3
"""SHA-256 Verified Production Runtime Deployment Loader for ArchUpgradeBench.

Safely loads, cryptographically verifies (TOCTOU-free single read), and reversibly
hot-patches promoted `.safetensors` (and verified `.pt`) adapters registered in:
  `/var/lib/axon-forge/arch_deployments/active_arch_deployments.json`

Invariants:
  - GPU 0 / CPU ONLY (`validate_device` rejects forbidden GPU-1 devices).
  - Fail-closed SHA-256 verification on the exact in-memory bytes before deserialization.
  - Fail-closed full SHA-256 verification on resolved candidate source when `candidate_sha256` is set.
  - Zero NaN / Inf tensor validation across all loaded parameters.
  - Reversible `PatchHandle.unpatch()` restores original `nn.Module` submodules atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import signal
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load as safetensors_load_bytes
from safetensors.torch import save_file as safetensors_save_file

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arch_upgrade_bench import (  # noqa: E402
    DEFAULT_ARCHIVE_PATH,
    DEFAULT_DEPLOY_DIR,
    SurgicalMixerAdapter,
)
from archevolve_code import SEED_SOURCES, compile_candidate_source, validate_device  # noqa: E402

SCHEMA = "axon.omniworld.arch_deployment_loader/1"
DEFAULT_MANIFEST_PATH = DEFAULT_DEPLOY_DIR / "active_arch_deployments.json"


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Deployment manifest not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _resolve_candidate_source(
    candidate_name: str,
    candidate_sha256: str = "",
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
) -> str:
    """Resolve exact operator Python source with fail-closed SHA-256 check when provided."""
    expected_sha = str(candidate_sha256 or "").strip().lower()
    candidates: list[str] = []

    if candidate_name in SEED_SOURCES:
        candidates.append(SEED_SOURCES[candidate_name])

    ap = Path(archive_path)
    if ap.is_file():
        doc = json.loads(ap.read_text(encoding="utf-8"))
        elites: list[dict[str, Any]] = []
        raw_elites = doc.get("elites")
        if isinstance(raw_elites, list):
            elites.extend(e for e in raw_elites if isinstance(e, dict))
        me = doc.get("map_elites") or {}
        if isinstance(me, dict):
            me_grid = me.get("grid")
            if isinstance(me_grid, dict):
                elites.extend(e for e in me_grid.values() if isinstance(e, dict))
            me_elites = me.get("elites")
            if isinstance(me_elites, list):
                elites.extend(e for e in me_elites if isinstance(e, dict))
            elif isinstance(me_elites, dict):
                elites.extend(e for e in me_elites.values() if isinstance(e, dict))
        for e in elites:
            src = e.get("source")
            if not src:
                continue
            if expected_sha and str(e.get("sha256", "")).strip().lower() == expected_sha:
                candidates.insert(0, str(src))
            elif e.get("name") == candidate_name:
                candidates.append(str(src))

    base_name = candidate_name.split("__")[0]
    if base_name in SEED_SOURCES and SEED_SOURCES[base_name] not in candidates:
        candidates.append(SEED_SOURCES[base_name])

    if expected_sha:
        for src in candidates:
            actual = hashlib.sha256(src.encode("utf-8")).hexdigest().lower()
            if actual == expected_sha:
                return src
        raise ValueError(
            f"Candidate source SHA-256 verification FAILED for candidate={candidate_name!r}: "
            f"expected={expected_sha}"
        )

    if candidates:
        return candidates[0]
    raise KeyError(f"Unable to resolve ArchEvolve source for candidate={candidate_name!r}")


def _extract_state_dict_from_pt(raw_bytes: bytes) -> dict[str, torch.Tensor]:
    obj = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            obj = obj["state_dict"]
        elif "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            obj = obj["model_state_dict"]
        return {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    raise ValueError(f"Unsupported .pt payload type: {type(obj).__name__}")


def load_deployment_state_dict(
    slot: str,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    device: str = "cpu",
) -> dict[str, Any]:
    """TOCTOU-free fail-closed SHA-256 verify and load a promoted slot's artifact state_dict."""
    dev = validate_device(str(device))
    doc = _load_manifest(manifest_path)
    slot_rec = (doc.get("slots") or {}).get(slot)
    if not slot_rec or not slot_rec.get("active"):
        raise KeyError(f"No active deployment found for slot={slot!r}")

    active = slot_rec["active"]
    art_str = str(active.get("artifact_path") or "").strip()
    if not art_str:
        raise ValueError(f"Slot {slot!r} is metadata-only (no artifact_path)")
    art_path = Path(art_str)
    if not art_path.is_file():
        raise FileNotFoundError(f"Artifact file missing for slot={slot!r}: {art_path}")

    expected_sha = str(active.get("artifact_sha256") or "").strip().lower()
    if not expected_sha:
        raise ValueError(f"Missing expected artifact_sha256 for slot={slot!r}")

    # Single atomic read eliminates TOCTOU between digest verification and deserialization
    raw_bytes = art_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 verification FAILED for slot={slot!r}: expected={expected_sha} actual={actual_sha}"
        )

    suffix = art_path.suffix.lower()
    if suffix == ".safetensors":
        sd_cpu = safetensors_load_bytes(raw_bytes)
    elif suffix == ".pt":
        sd_cpu = _extract_state_dict_from_pt(raw_bytes)
    else:
        raise ValueError(f"Unsupported artifact extension {suffix!r} for slot={slot!r}")

    sd: dict[str, torch.Tensor] = {}
    total_params = 0
    for k, tensor in sd_cpu.items():
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite values detected in tensor {k!r} for slot={slot!r}")
        total_params += int(tensor.numel())
        sd[k] = tensor.to(dev) if dev.type != "cpu" else tensor

    return {
        "ok": True,
        "slot": slot,
        "version": int(active.get("version", 0)),
        "candidate_name": str(active.get("candidate_name") or ""),
        "candidate_sha256": str(active.get("candidate_sha256") or ""),
        "artifact_path": str(art_path),
        "artifact_sha256": expected_sha,
        "verified_sha256": actual_sha,
        "num_tensors": len(sd),
        "total_params": total_params,
        "state_dict": sd,
        "extra_meta": dict(active.get("extra_meta") or {}),
        "gate": dict(active.get("gate") or {}),
    }


def compile_fused_adapter_with_parity_gate(
    adapter: nn.Module,
    *,
    d_model: int,
    device: str = "cpu",
    tol: float = 1e-3,
    mode: str = "default",
) -> tuple[nn.Module, dict[str, Any]]:
    """Opt-in Triton/Inductor `torch.compile` wrapper with strict `WrongAcc == 0` differential parity gate.

    Fail-open: if `torch.compile` is unavailable, raises, or exceeds `tol` vs eager output,
    returns the original eager `adapter` untouched.
    """
    dev = validate_device(str(device))
    if not hasattr(torch, "compile"):
        return adapter, {"compiled": False, "reason": "torch_compile_unavailable", "wrong_acc": 0}
    try:
        adapter.eval()
        torch.manual_seed(0)
        x = torch.randn(1, 16, int(d_model), device=dev)
        with torch.no_grad():
            y_ref = adapter(x)
        compiled = torch.compile(adapter, mode=mode)
        with torch.no_grad():
            y_cmp = compiled(x)
        if not torch.isfinite(y_cmp).all().item():
            return adapter, {"compiled": False, "reason": "non_finite_compiled_output", "wrong_acc": 0}
        max_err = float((y_ref.float() - y_cmp.float()).abs().max().item())
        if max_err > float(tol):
            return adapter, {
                "compiled": False,
                "reason": f"parity_exceeded:{max_err:.3e}>{tol:.3e}",
                "max_abs_err": round(max_err, 7),
                "wrong_acc": 0,
            }
        return compiled, {
            "compiled": True,
            "mode": mode,
            "max_abs_err": round(max_err, 7),
            "wrong_acc": 0,
        }
    except Exception as exc:
        return adapter, {
            "compiled": False,
            "reason": f"compile_fallback:{type(exc).__name__}:{str(exc)[:120]}",
            "wrong_acc": 0,
        }


def build_deployed_adapter(
    slot: str,
    *,
    d_model: int,
    d_inner: int | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    device: str = "cpu",
    compile_fused: bool | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct and load a verified deployed adapter (`SurgicalMixerAdapter` or multi-layer `ModuleDict`)."""
    dev = validate_device(str(device))
    loaded = load_deployment_state_dict(slot, manifest_path=manifest_path, device=str(dev))
    sd: dict[str, torch.Tensor] = loaded["state_dict"]
    meta = loaded["extra_meta"]
    eff_d_inner = int(
        d_inner
        or meta.get("d_inner")
        or (meta.get("metrics") or {}).get("d_inner")
        or 256
    )

    src = _resolve_candidate_source(
        loaded["candidate_name"],
        loaded["candidate_sha256"],
        archive_path=archive_path,
    )
    op_cls, err = compile_candidate_source(src)
    if op_cls is None:
        raise RuntimeError(f"Failed to compile candidate {loaded['candidate_name']!r}: {err}")

    want_compile = (
        bool(compile_fused)
        if compile_fused is not None
        else os.environ.get("AXON_ARCH_COMPILE_FUSED", "0").strip() in ("1", "true", "yes")
    )

    keys = list(sd.keys())
    layer_prefixes = sorted({k.split(".", 1)[0] for k in keys if "." in k and k.split(".", 1)[0].startswith("L")})
    if layer_prefixes and all(k.split(".", 1)[0] in layer_prefixes for k in keys):
        mod_dict = nn.ModuleDict()
        compile_meta: dict[str, Any] = {}
        for lp in layer_prefixes:
            ad = SurgicalMixerAdapter(op_cls=op_cls, d_model=d_model, d_inner=eff_d_inner).to(dev)
            sub_sd = {k[len(lp) + 1 :]: v for k, v in sd.items() if k.startswith(lp + ".")}
            ad.load_state_dict(sub_sd, strict=True)
            ad.eval()
            if want_compile:
                ad, cm = compile_fused_adapter_with_parity_gate(ad, d_model=d_model, device=str(dev))
                compile_meta[lp] = cm
            mod_dict[lp] = ad
        mod_dict.eval()
        info = {k: v for k, v in loaded.items() if k != "state_dict"}
        info["adapter_kind"] = "multi_layer_module_dict"
        info["layers"] = layer_prefixes
        if want_compile:
            info["compile_fused"] = compile_meta
        return mod_dict, info

    norm_sd = {k[5:] if k.startswith("core.") else k: v for k, v in sd.items()}
    adapter = SurgicalMixerAdapter(op_cls=op_cls, d_model=d_model, d_inner=eff_d_inner).to(dev)
    adapter.load_state_dict(norm_sd, strict=True)
    adapter.eval()
    info = {k: v for k, v in loaded.items() if k != "state_dict"}
    info["adapter_kind"] = "single_layer_surgical_adapter"
    if want_compile:
        adapter, cm = compile_fused_adapter_with_parity_gate(adapter, d_model=d_model, device=str(dev))
        info["compile_fused"] = cm
    return adapter, info


class PatchHandle:
    """Reversible handle for hot-patching a submodule attribute with instant rollback."""

    def __init__(self, parent: nn.Module, attr_name: str, original: nn.Module, replacement: nn.Module) -> None:
        self._parent = parent
        self._attr_name = attr_name
        self._original = original
        self._replacement = replacement
        self._patched = True

    @property
    def is_patched(self) -> bool:
        return self._patched

    def unpatch(self) -> bool:
        if not self._patched:
            return False
        setattr(self._parent, self._attr_name, self._original)
        self._patched = False
        return True


def patch_module_attr(parent_module: nn.Module, attr_name: str, replacement_module: nn.Module) -> PatchHandle:
    """Replace `getattr(parent_module, attr_name)` atomically and return a reversible `PatchHandle`."""
    if not hasattr(parent_module, attr_name):
        raise AttributeError(f"{type(parent_module).__name__} has no attribute {attr_name!r}")
    original = getattr(parent_module, attr_name)
    if not isinstance(original, nn.Module):
        raise TypeError(
            f"Attribute {attr_name!r} on {type(parent_module).__name__} is {type(original).__name__}, expected nn.Module"
        )
    if not isinstance(replacement_module, nn.Module):
        raise TypeError(f"replacement_module must be nn.Module, got {type(replacement_module).__name__}")
    setattr(parent_module, attr_name, replacement_module)
    return PatchHandle(parent_module, attr_name, original, replacement_module)


# ============================================================================
# Lane-1 / Lane-3 production runtime hooks
# ============================================================================


def is_slot_active(slot: str, *, manifest_path: Path = DEFAULT_MANIFEST_PATH) -> bool:
    """True iff `slot` has a non-null active record in the manifest.

    Fail-open: returns False when the manifest is missing or unreadable.
    """
    try:
        doc = _load_manifest(manifest_path)
    except Exception:
        return False
    slot_rec = (doc.get("slots") or {}).get(slot)
    if not isinstance(slot_rec, dict):
        return False
    return bool(slot_rec.get("active"))


def get_active_slots_summary(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, dict[str, Any]]:
    """Map each active slot to {version, candidate_name, artifact_path, promoted_utc}."""
    try:
        doc = _load_manifest(manifest_path)
    except Exception:
        return {}
    slots = doc.get("slots") or {}
    summary: dict[str, dict[str, Any]] = {}
    for slot_name in sorted(slots.keys()):
        rec = slots[slot_name]
        if not isinstance(rec, dict):
            continue
        active = rec.get("active")
        if not active:
            continue
        summary[slot_name] = {
            "version": int(active.get("version", 0)),
            "candidate_name": str(active.get("candidate_name") or ""),
            "artifact_path": str(active.get("artifact_path") or ""),
            "promoted_utc": str(active.get("promoted_utc") or ""),
        }
    return summary


def auto_apply_deployed_slot(
    parent_module: nn.Module,
    attr_name: str,
    slot: str,
    *,
    d_model: int,
    d_inner: int | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    device: str = "cpu",
) -> tuple[PatchHandle | None, dict[str, Any]]:
    """Hot-patch `parent_module.attr_name` with the SHA-256 verified adapter for `slot`.

    Returns `(None, {'applied': False, 'reason': 'slot_not_active'})` when the slot
    has no active record; otherwise `(handle, {'applied': True, **info})`.
    """
    if not is_slot_active(slot, manifest_path=manifest_path):
        return None, {"applied": False, "reason": "slot_not_active"}
    adapter, info = build_deployed_adapter(
        slot,
        d_model=d_model,
        d_inner=d_inner,
        manifest_path=manifest_path,
        archive_path=archive_path,
        device=device,
    )
    handle = patch_module_attr(parent_module, attr_name, adapter)
    return handle, {"applied": True, **info}


class DeploymentReloader:
    """Tracks manifest mtime and active slot versions; detects changes for hot reload."""

    def __init__(self, manifest_path: Path = DEFAULT_MANIFEST_PATH) -> None:
        self.manifest_path = Path(manifest_path)
        self._lock = threading.Lock()
        self._reload_requested = False
        self._last_mtime: float | None = None
        self._last_summary: dict[str, dict[str, Any]] = {}
        self._snapshot_state()

    def _snapshot_state(self) -> None:
        try:
            mtime = self.manifest_path.stat().st_mtime
        except OSError:
            mtime = None
        with self._lock:
            self._last_mtime = mtime
            self._last_summary = get_active_slots_summary(self.manifest_path)

    def install_sighup_handler(self) -> None:
        """Set the reload_requested flag on SIGHUP (async-signal-safe, lock-free)."""

        def _handler(signum: int, frame: Any) -> None:
            del signum, frame
            self._reload_requested = True

        signal.signal(signal.SIGHUP, _handler)

    @property
    def reload_requested(self) -> bool:
        return bool(self._reload_requested)

    def consume_reload_requested(self) -> bool:
        flag = bool(self._reload_requested)
        self._reload_requested = False
        return flag

    def poll_changed_slots(self) -> list[str]:
        """Return slots whose version or active state changed since the last check.

        Also refreshes the internal snapshot (mtime + active summary).
        """
        try:
            mtime = self.manifest_path.stat().st_mtime
        except OSError:
            mtime = None
        current = get_active_slots_summary(self.manifest_path)
        with self._lock:
            prev = self._last_summary
            changed: list[str] = []
            for slot in sorted(set(prev.keys()) | set(current.keys())):
                if prev.get(slot) != current.get(slot):
                    changed.append(slot)
            self._last_mtime = mtime
            self._last_summary = current
        return changed


def _infer_d_model(parent: nn.Module, attr_name: str, model: nn.Module | None = None) -> int:
    """Infer model hidden dimension, preferring `model.config.{hidden_size,d_model}`."""
    if model is not None:
        cfg = getattr(model, "config", None)
        for key in ("hidden_size", "d_model", "dim"):
            val = getattr(cfg, key, None)
            if isinstance(val, int) and val > 0:
                return int(val)
    attr = getattr(parent, attr_name)
    for p in attr.parameters():
        if p.ndim >= 2:
            # Prefer input/residual dim (`shape[-1]`) over expanded QKV/MLP projection dim
            return int(p.shape[-1])
    raise ValueError(f"Cannot infer d_model for attribute {attr_name!r}")


def load_upgraded_hf_model(
    slot: str,
    base_dir: str | Path,
    *,
    layer_attr_path: str,
    d_model: int | None = None,
    device: str = "cpu",
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
) -> tuple[nn.Module, PatchHandle | None, dict[str, Any]]:
    """Load a local HF model, then hot-patch the dotted `layer_attr_path` if `slot` is active.

    `layer_attr_path` is e.g. `"layers.14.self_attn"`: numeric segments index sequence
    containers (`nn.ModuleList`), and the final component is the attribute to replace.
    """
    from transformers import AutoModel  # type: ignore

    dev = validate_device(str(device))
    model = AutoModel.from_pretrained(str(base_dir), local_files_only=True, dtype=torch.bfloat16)
    model = model.to(dev)
    model.eval()

    parts = [p for p in str(layer_attr_path).split(".") if p]
    if len(parts) < 2:
        raise ValueError(
            f"layer_attr_path must be a dotted parent+attr path, got {layer_attr_path!r}"
        )
    attr_name = parts[-1]
    parent: Any = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)

    if not is_slot_active(slot, manifest_path=manifest_path):
        return model, None, {
            "applied": False,
            "reason": "slot_not_active",
            "layer_attr_path": str(layer_attr_path),
            "device": str(dev),
        }

    eff_d = int(d_model) if (d_model is not None and d_model > 0) else _infer_d_model(parent, attr_name, model=model)
    handle, info = auto_apply_deployed_slot(
        parent,
        attr_name,
        slot,
        d_model=eff_d,
        manifest_path=manifest_path,
        archive_path=archive_path,
        device=str(dev),
    )
    info["layer_attr_path"] = str(layer_attr_path)
    info["device"] = str(dev)
    return model, handle, info


SPECIALIST_HF_SLOT_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_embed_encoder": {
        "model_dir_tokens": ("Qwen3-Embedding-4B",),
        "layer_attr_paths": ("layers.18.self_attn", "model.layers.18.self_attn"),
        "return_tuple_len": 2,
        "d_model": 2560,
    },
    "goedel_prm_linearize": {
        "model_dir_tokens": ("Qwen2.5-Math-PRM-7B",),
        "layer_attr_paths": ("layers.14.self_attn", "model.layers.14.self_attn"),
        "return_tuple_len": 2,
        "d_model": 3584,
    },
    "goedel_prover_linearize": {
        "model_dir_tokens": ("Goedel-Prover-V2-8B",),
        "layer_attr_paths": ("layers.18.self_attn", "model.layers.18.self_attn"),
        "return_tuple_len": 2,
        "d_model": 4096,
    },
    "uitars_vla_action_head": {
        "model_dir_tokens": ("UI-TARS-1.5-7B",),
        "layer_attr_paths": ("language_model.layers.14.self_attn", "model.language_model.layers.14.self_attn"),
        "return_tuple_len": 2,
        "d_model": 3584,
    },
    "sensevoice_omni_duplex": {
        "model_dir_tokens": ("SenseVoiceSmall",),
        "layer_attr_paths": ("encoders.10", "encoder.encoders.10"),
        "return_tuple_len": 2,
        "d_model": 512,
    },
}


class _TupleReturnAdapter(nn.Module):
    """Wraps a tensor-returning SurgicalMixerAdapter to match HF attention `(hidden, None)` return tuples."""

    def __init__(self, inner: nn.Module, return_tuple_len: int = 2) -> None:
        super().__init__()
        self.inner = inner
        self.return_tuple_len = max(2, int(return_tuple_len))

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        out = self.inner(hidden_states)
        return (out,) + (None,) * (self.return_tuple_len - 1)


def infer_specialist_slot(model_dir_or_slot: str | Path) -> str | None:
    """Resolve a canonical specialist HF slot from an explicit slot name or local model directory path."""
    raw = str(model_dir_or_slot).strip()
    if raw in SPECIALIST_HF_SLOT_SPECS:
        return raw
    low = raw.lower()
    for slot, spec in SPECIALIST_HF_SLOT_SPECS.items():
        for tok in spec["model_dir_tokens"]:
            if tok.lower() in low:
                return slot
    return None


def _resolve_dotted_parent(root: Any, dotted_path: str) -> tuple[Any, str] | None:
    parts = [p for p in str(dotted_path).split(".") if p]
    if len(parts) < 2:
        return None
    cur: Any = root
    for part in parts[:-1]:
        if part.isdigit():
            idx = int(part)
            if not hasattr(cur, "__len__") or idx < 0 or idx >= len(cur):
                return None
            cur = cur[idx]
        else:
            if not hasattr(cur, part):
                return None
            cur = getattr(cur, part)
    attr = parts[-1]
    if not hasattr(cur, attr):
        return None
    return cur, attr


def auto_patch_loaded_hf_model(
    model: nn.Module,
    model_dir_or_slot: str | Path,
    *,
    device: str | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
) -> tuple[PatchHandle | None, dict[str, Any]]:
    """Fail-open SHA-256 verified surgical hot-patch for any already-loaded specialist HF model."""
    slot = infer_specialist_slot(model_dir_or_slot)
    if slot is None:
        return None, {"applied": False, "reason": "unrecognized_specialist_model", "target": str(model_dir_or_slot)}
    if not is_slot_active(slot, manifest_path=manifest_path):
        return None, {"applied": False, "slot": slot, "reason": "slot_not_active"}

    spec = SPECIALIST_HF_SLOT_SPECS[slot]
    resolved: tuple[Any, str] | None = None
    matched_path = ""
    for cand_path in spec["layer_attr_paths"]:
        r = _resolve_dotted_parent(model, cand_path)
        if r is not None:
            resolved = r
            matched_path = cand_path
            break
    if resolved is None:
        return None, {
            "applied": False,
            "slot": slot,
            "reason": "layer_attr_path_not_found",
            "tried_paths": list(spec["layer_attr_paths"]),
        }

    parent, attr_name = resolved
    if device is None:
        try:
            dev_str = str(next(model.parameters()).device)
        except StopIteration:
            dev_str = "cpu"
    else:
        dev_str = str(device)
    dev = validate_device(dev_str)

    try:
        eff_d = _infer_d_model(parent, attr_name, model=model)
    except Exception:
        eff_d = int(spec["d_model"])

    adapter, info = build_deployed_adapter(
        slot,
        d_model=eff_d,
        manifest_path=manifest_path,
        archive_path=archive_path,
        device=str(dev),
    )
    ret_len = int(spec.get("return_tuple_len", 1))
    replacement: nn.Module = _TupleReturnAdapter(adapter, return_tuple_len=ret_len) if ret_len >= 2 else adapter
    handle = patch_module_attr(parent, attr_name, replacement)
    info.update(
        {
            "applied": True,
            "layer_attr_path": matched_path,
            "return_tuple_len": ret_len,
            "device": str(dev),
        }
    )
    return handle, info


def get_specialist_slots_status(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, dict[str, Any]]:
    """Return active deployment summary for all 5 specialist HF slots (fail-open)."""
    manifest = _load_manifest(manifest_path)
    slots_map = manifest.get("slots") if isinstance(manifest.get("slots"), dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for slot in SPECIALIST_HF_SLOT_SPECS:
        rec = slots_map.get(slot) if isinstance(slots_map, dict) else None
        act = rec.get("active") if isinstance(rec, dict) else None
        out[slot] = {
            "active": isinstance(act, dict),
            "version": int(act.get("version", 0)) if isinstance(act, dict) else 0,
            "candidate_name": act.get("candidate_name") if isinstance(act, dict) else None,
            "artifact_sha256": act.get("artifact_sha256") if isinstance(act, dict) else None,
        }
    return out


def verify_all_active_deployments(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Cryptographically audit every active slot in `active_arch_deployments.json`."""
    doc = _load_manifest(manifest_path)
    slots = doc.get("slots") or {}
    verified: list[dict[str, Any]] = []
    metadata_only: list[str] = []
    corrupt: list[dict[str, Any]] = []
    total_active = 0

    for slot_name in sorted(slots.keys()):
        rec = slots[slot_name]
        active = rec.get("active")
        if not active:
            continue
        total_active += 1
        art_str = str(active.get("artifact_path") or "").strip()
        if not art_str:
            metadata_only.append(slot_name)
            continue
        try:
            res = load_deployment_state_dict(slot_name, manifest_path=manifest_path, device="cpu")
            verified.append({
                "slot": slot_name,
                "version": res["version"],
                "candidate_name": res["candidate_name"],
                "sha256_prefix": res["verified_sha256"][:16],
                "num_tensors": res["num_tensors"],
                "total_params": res["total_params"],
            })
        except Exception as exc:
            corrupt.append({"slot": slot_name, "error": f"{type(exc).__name__}: {exc}"})

    ok = len(corrupt) == 0
    return {
        "ok": ok,
        "schema": SCHEMA,
        "manifest_path": str(manifest_path),
        "total_active": total_active,
        "verified_artifacts_count": len(verified),
        "metadata_only_count": len(metadata_only),
        "corrupt_count": len(corrupt),
        "verified_artifacts": verified,
        "metadata_only_slots": metadata_only,
        "corrupt_slots": corrupt,
        "wrong_acc": 0 if ok else len(corrupt),
    }


def run_self_test() -> dict[str, Any]:
    """Verify SHA-256 load, tamper rejection, source SHA check, adapter build, and PatchHandle round-trip."""
    with tempfile.TemporaryDirectory(prefix="arch_deploy_loader_test_") as td:
        tdp = Path(td)
        src = SEED_SOURCES["prh_orthogonal_jepa_mixer"]
        src_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        op_cls, err = compile_candidate_source(src)
        assert op_cls is not None, err
        ad = SurgicalMixerAdapter(op_cls=op_cls, d_model=32, d_inner=16)
        art_path = tdp / "test_slot_v1.safetensors"
        safetensors_save_file({k: v.detach().cpu().contiguous() for k, v in ad.state_dict().items()}, str(art_path))
        good_sha = compute_file_sha256(art_path)

        manifest_path = tdp / "active_arch_deployments.json"
        manifest = {
            "slots": {
                "test_slot": {
                    "active": {
                        "version": 1,
                        "artifact_path": str(art_path),
                        "artifact_sha256": good_sha,
                        "candidate_name": "prh_orthogonal_jepa_mixer",
                        "candidate_sha256": src_sha,
                        "extra_meta": {"d_inner": 16},
                        "gate": {"promote": True, "wrong_acc": 0},
                    }
                }
            }
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        # 1. Valid build + exact output equivalence
        rebuilt, info = build_deployed_adapter(
            "test_slot", d_model=32, manifest_path=manifest_path, device="cpu"
        )
        assert info["verified_sha256"] == good_sha
        x = torch.randn(2, 8, 32)
        ad.eval()
        with torch.no_grad():
            diff = float((ad(x) - rebuilt(x)).abs().max().item())
        assert diff < 1e-6, f"Loaded adapter output mismatch: {diff}"

        # 2. PatchHandle hot-patch + instant unpatch round-trip + type safety
        class _DummyHost(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = nn.Linear(32, 32)
                self.not_a_module = 123

        host = _DummyHost()
        orig_block = host.block
        handle = patch_module_attr(host, "block", rebuilt)
        assert host.block is rebuilt and handle.is_patched
        assert handle.unpatch() is True
        assert host.block is orig_block and not handle.is_patched
        non_mod_rejected = False
        try:
            patch_module_attr(host, "not_a_module", rebuilt)
        except TypeError:
            non_mod_rejected = True
        assert non_mod_rejected

        # 3. Fail-closed candidate source SHA-256 tamper rejection
        src_tamper_caught = False
        manifest["slots"]["test_slot"]["active"]["candidate_sha256"] = "f" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        try:
            build_deployed_adapter("test_slot", d_model=32, manifest_path=manifest_path, device="cpu")
        except ValueError as ve:
            src_tamper_caught = "Candidate source SHA-256 verification FAILED" in str(ve)
        assert src_tamper_caught

        # 4. Fail-closed artifact SHA-256 tamper rejection
        tamper_caught = False
        manifest["slots"]["test_slot"]["active"]["candidate_sha256"] = src_sha
        manifest["slots"]["test_slot"]["active"]["artifact_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        try:
            load_deployment_state_dict("test_slot", manifest_path=manifest_path, device="cpu")
        except ValueError as ve:
            tamper_caught = "SHA-256 verification FAILED" in str(ve)
        assert tamper_caught, "Tamper detection did not trigger!"

        audit = verify_all_active_deployments(manifest_path=manifest_path)
        assert not audit["ok"] and audit["corrupt_count"] == 1

        # 5. is_slot_active: active vs missing slot vs missing manifest
        manifest["slots"]["test_slot"]["active"] = {
            "version": 1,
            "artifact_path": str(art_path),
            "artifact_sha256": good_sha,
            "candidate_name": "prh_orthogonal_jepa_mixer",
            "candidate_sha256": src_sha,
            "extra_meta": {"d_inner": 16},
            "gate": {"promote": True, "wrong_acc": 0},
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        assert is_slot_active("test_slot", manifest_path=manifest_path) is True
        assert is_slot_active("no_such_slot", manifest_path=manifest_path) is False
        assert is_slot_active("test_slot", manifest_path=tdp / "missing.json") is False

        # 6. auto_apply_deployed_slot: active + inactive paths
        host2 = _DummyHost()
        handle2, info2 = auto_apply_deployed_slot(
            host2, "block", "test_slot", d_model=32, manifest_path=manifest_path, device="cpu"
        )
        assert handle2 is not None and info2["applied"] is True
        assert host2.block is handle2._replacement
        assert handle2.unpatch() is True
        handle3, info3 = auto_apply_deployed_slot(
            host2, "block", "no_such_slot", d_model=32, manifest_path=manifest_path, device="cpu"
        )
        assert handle3 is None and info3["applied"] is False
        assert info3["reason"] == "slot_not_active"

        # 7. DeploymentReloader version-change detection
        reloader = DeploymentReloader(manifest_path)
        assert reloader.poll_changed_slots() == []
        manifest["slots"]["test_slot"]["active"]["version"] = 2
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        changed = reloader.poll_changed_slots()
        assert changed == ["test_slot"], f"Expected version-change detection, got {changed}"
        assert reloader.poll_changed_slots() == []
        prev_sighup = signal.getsignal(signal.SIGHUP)
        try:
            reloader.install_sighup_handler()
            assert reloader.reload_requested is False
            os.kill(os.getpid(), signal.SIGHUP)
            assert reloader.reload_requested is True
            assert reloader.consume_reload_requested() is True
            assert reloader.reload_requested is False
        finally:
            signal.signal(signal.SIGHUP, prev_sighup)

        # 8. Specialist HF slot inference + auto_patch_loaded_hf_model with tuple return
        assert infer_specialist_slot("/mnt/nas/Models/hf-research/Goedel-LM--Goedel-Prover-V2-8B") == "goedel_prover_linearize"
        assert infer_specialist_slot("/mnt/nas/Models/hf-research/Qwen--Qwen2.5-Math-PRM-7B") == "goedel_prm_linearize"
        assert infer_specialist_slot("/mnt/nas/Models/hf-research/ByteDance-Seed--UI-TARS-1.5-7B") == "uitars_vla_action_head"
        assert infer_specialist_slot("/mnt/nas/Models/hf-research/FunAudioLLM--SenseVoiceSmall") == "sensevoice_omni_duplex"
        assert infer_specialist_slot("/mnt/nas/Models/hf-research/Qwen--Qwen3-Embedding-4B") == "qwen3_embed_encoder"

        manifest["slots"]["goedel_prover_linearize"] = manifest["slots"]["test_slot"]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        class _ToyAttnLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = nn.Linear(32, 32, bias=False)

        class _ToyHFModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_ToyAttnLayer() for _ in range(19)])

        toy_hf = _ToyHFModel()
        sp_handle, sp_info = auto_patch_loaded_hf_model(
            toy_hf,
            "/mnt/nas/Models/hf-research/Goedel-LM--Goedel-Prover-V2-8B",
            device="cpu",
            manifest_path=manifest_path,
        )
        assert sp_handle is not None and sp_info["applied"] is True
        assert sp_info["layer_attr_path"] == "layers.18.self_attn"
        tup_out = toy_hf.layers[18].self_attn(x)
        assert isinstance(tup_out, tuple) and len(tup_out) == 2 and tup_out[0].shape == x.shape and tup_out[1] is None
        assert sp_handle.unpatch() is True

    return {
        "ok": True,
        "schema": SCHEMA,
        "max_reload_diff": round(diff, 9),
        "tamper_rejected": tamper_caught,
        "source_tamper_rejected": src_tamper_caught,
        "patch_unpatch_ok": True,
        "is_slot_active_ok": True,
        "auto_apply_ok": True,
        "reloader_detects_version_change": True,
        "specialist_hf_autopatch_ok": True,
        "wrong_acc": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SHA-256 Verified Runtime Deployment Loader")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    args = ap.parse_args(argv)

    if not args.self_test and not args.verify_all:
        ap.print_help()
        return 0

    all_ok = True
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        all_ok = all_ok and bool(res["ok"])
    if args.verify_all:
        res = verify_all_active_deployments(manifest_path=Path(args.manifest))
        print(json.dumps(res, indent=2))
        all_ok = all_ok and bool(res["ok"])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
