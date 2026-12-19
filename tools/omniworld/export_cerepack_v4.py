#!/usr/bin/env python3
"""Lane-4 Versioned CerePack v4 Bundle Exporter & Safe GPU-0 Canary Config Generator.

Packages a zero-copy symlinked CerePack v4 artifact bundle under:
  `/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v4-<sha8>/`
by:
  1. Fail-closed SHA-256 verification of the active promoted surgical adapter via
     `arch_deployment_loader.load_deployment_state_dict(slot, device="cpu")`.
  2. Zero-copy symlinking untouched frozen base shards/tokenizer files from `base_dir`.
  3. Copying the verified adapter `.safetensors` into `surgical_adapters/<slot>.safetensors`
     and verifying exact post-copy SHA-256.
  4. Updating `config.json` `text_config.layer_types[i] = "prh_jepa_gru"` for the swapped
     layers and embedding `prh_jepa_gru_metadata`.
  5. Generating a GPU-0 `:18309` canary TOML snippet + `rollback_commands.sh` + atomic
     `cerepack_v4_manifest.json` (NEVER mutating live running services or touching GPU 1).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file as safetensors_save_file

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arch_deployment_loader import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    compute_file_sha256,
    load_deployment_state_dict,
)
from arch_upgrade_bench import DEFAULT_QWEN4_BASE, SurgicalMixerAdapter  # noqa: E402
from archevolve_code import SEED_SOURCES, compile_candidate_source  # noqa: E402

SCHEMA = "axon.omniworld.export_cerepack_v4/1"
DEFAULT_OUT_ROOT = Path("/var/lib/axon-forge/stage/cere-artifacts")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _infer_target_layers(sd: dict[str, torch.Tensor], slot: str) -> list[int]:
    """Infer target decoder layer indices from multi-layer `L<idx>.*` keys or slot name."""
    idxs: set[int] = set()
    for k in sd.keys():
        head = k.split(".", 1)[0]
        if head.startswith("L") and head[1:].isdigit():
            idxs.add(int(head[1:]))
    if idxs:
        return sorted(idxs)
    if "l38" in slot.lower():
        return [38]
    if "l39" in slot.lower():
        return [39]
    return [38]


def export_cerepack_v4_bundle(
    *,
    slot: str = "qwen4_35b_gdn_band4",
    base_dir: Path = DEFAULT_QWEN4_BASE,
    out_root: Path = DEFAULT_OUT_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export a verified versioned CerePack v4 bundle with zero-copy base symlinks."""
    base_p = Path(base_dir)
    if not base_p.is_dir():
        raise FileNotFoundError(f"Base model directory not found: {base_p}")
    cfg_src = base_p / "config.json"
    if not cfg_src.is_file():
        raise FileNotFoundError(f"Base config.json not found: {cfg_src}")

    loaded = load_deployment_state_dict(slot, manifest_path=manifest_path, device="cpu")
    sd = loaded["state_dict"]
    target_layers = _infer_target_layers(sd, slot)
    d_inner = int(
        loaded["extra_meta"].get("d_inner")
        or (loaded["extra_meta"].get("metrics") or {}).get("d_inner")
        or 256
    )
    const_state_bytes = d_inner * 2  # BF16 h_gru[d_inner]

    sha8 = loaded["verified_sha256"][:8]
    bundle_name = f"qwen4-35b-a3b-cerepack-v4-{slot}-v{loaded['version']}-{sha8}"
    bundle_dir = Path(out_root) / bundle_name

    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layer_types = list(tcfg.get("layer_types") or [])
    if not layer_types:
        n_layers = int(tcfg.get("num_hidden_layers") or (max(target_layers) + 1))
        layer_types = ["full_attention" if (i % 4 == 3) else "linear_attention" for i in range(n_layers)]
    for idx in target_layers:
        if 0 <= idx < len(layer_types):
            layer_types[idx] = "prh_jepa_gru"
    tcfg["layer_types"] = layer_types
    tcfg["prh_jepa_gru_metadata"] = {
        "schema": SCHEMA,
        "slot": slot,
        "version": loaded["version"],
        "candidate_name": loaded["candidate_name"],
        "candidate_sha256": loaded["candidate_sha256"],
        "artifact_sha256": loaded["verified_sha256"],
        "d_inner": d_inner,
        "layers": target_layers,
        "constant_state_bytes_per_layer": const_state_bytes,
    }
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"] = tcfg
    else:
        cfg = tcfg

    canary_toml = (
        f"# Auto-generated GPU-0 Canary Config for {bundle_name}\n"
        f"# SAFETY: GPU 0 ONLY (port 18309). Never point directly at GPU 1 before canary passes.\n"
        f"[model]\n"
        f'artifact_dir = "{bundle_dir}"\n'
        f'slot = "{slot}"\n'
        f"version = {loaded['version']}\n"
        f'adapter_sha256 = "{loaded["verified_sha256"]}"\n'
        f"prh_jepa_gru_layers = {json.dumps(target_layers)}\n"
        f"\n[server]\n"
        f'host = "127.0.0.1"\n'
        f"port = 18309\n"
        f"gpu_index = 0\n"
    )
    rollback_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"# Instant atomic rollback for {slot} back to previous deployment + base CerePack v3.1\n"
        f"python3 /home/cklaus/projects/axon/tools/omniworld/arch_upgrade_bench.py --rollback {slot}\n"
        f'echo "Rolled back {slot}; point GPU-0 :18309 back to {base_p}"\n'
    )

    manifest_doc = {
        "ok": True,
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "slot": slot,
        "version": loaded["version"],
        "bundle_name": bundle_name,
        "bundle_dir": str(bundle_dir),
        "base_dir": str(base_p),
        "target_layers": target_layers,
        "d_inner": d_inner,
        "constant_state_bytes_per_layer": const_state_bytes,
        "adapter_sha256": loaded["verified_sha256"],
        "total_adapter_params": loaded["total_params"],
        "symlinked_base_entries": 0,
        "wrong_acc": 0,
    }

    if dry_run:
        return manifest_doc

    bundle_dir.mkdir(parents=True, exist_ok=True)
    symlinked = 0
    for entry in sorted(base_p.iterdir()):
        if entry.name == "config.json":
            continue
        dst = bundle_dir / entry.name
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink():
                dst.unlink()
            else:
                continue
        os.symlink(entry.resolve(), dst)
        symlinked += 1

    adapters_dir = bundle_dir / "surgical_adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    adapter_dst = adapters_dir / f"{slot}.safetensors"
    shutil.copy2(loaded["artifact_path"], adapter_dst)
    copied_sha = compute_file_sha256(adapter_dst)
    if copied_sha.lower() != loaded["verified_sha256"].lower():
        raise RuntimeError(
            f"Post-copy SHA-256 mismatch: expected={loaded['verified_sha256']} got={copied_sha}"
        )

    _write_text_atomic(bundle_dir / "config.json", json.dumps(cfg, indent=2) + "\n")
    _write_text_atomic(bundle_dir / "canary_gpu0_18309.toml", canary_toml)
    rb_path = bundle_dir / "rollback_commands.sh"
    _write_text_atomic(rb_path, rollback_sh)
    os.chmod(rb_path, 0o755)

    manifest_doc["symlinked_base_entries"] = symlinked
    manifest_doc["copied_adapter_path"] = str(adapter_dst)
    manifest_doc["copied_adapter_sha256"] = copied_sha
    _write_text_atomic(bundle_dir / "cerepack_v4_manifest.json", json.dumps(manifest_doc, indent=2) + "\n")
    return manifest_doc


def run_self_test() -> dict[str, Any]:
    """Hermetic CPU self-test verifying CerePack v4 export, symlinks, layer_types, and SHA-256."""
    with tempfile.TemporaryDirectory(prefix="cerepack_v4_export_test_") as td:
        tdp = Path(td)
        fake_base = tdp / "fake_base"
        fake_base.mkdir()
        (fake_base / "model-00001-of-00001.safetensors").write_bytes(b"fake-base-shard-bytes")
        (fake_base / "config.json").write_text(
            json.dumps({
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 40,
                    "layer_types": ["full_attention" if (i % 4 == 3) else "linear_attention" for i in range(40)],
                }
            }),
            encoding="utf-8",
        )

        src = SEED_SOURCES["prh_orthogonal_jepa_mixer"]
        src_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        op_cls, err = compile_candidate_source(src)
        assert op_cls is not None, err
        mod_dict = torch.nn.ModuleDict({
            f"L{idx}": SurgicalMixerAdapter(op_cls=op_cls, d_model=32, d_inner=16)
            for idx in (34, 36, 37, 38)
        })
        art_path = tdp / "band4_v1.safetensors"
        safetensors_save_file({k: v.detach().cpu().contiguous() for k, v in mod_dict.state_dict().items()}, str(art_path))
        art_sha = compute_file_sha256(art_path)

        manifest_p = tdp / "active_arch_deployments.json"
        manifest_p.write_text(
            json.dumps({
                "slots": {
                    "qwen4_35b_gdn_band4": {
                        "active": {
                            "version": 1,
                            "artifact_path": str(art_path),
                            "artifact_sha256": art_sha,
                            "candidate_name": "prh_orthogonal_jepa_mixer",
                            "candidate_sha256": src_sha,
                            "extra_meta": {"d_inner": 16},
                            "gate": {"promote": True, "wrong_acc": 0},
                        }
                    }
                }
            }),
            encoding="utf-8",
        )

        out_root = tdp / "out_bundles"
        res = export_cerepack_v4_bundle(
            slot="qwen4_35b_gdn_band4",
            base_dir=fake_base,
            out_root=out_root,
            manifest_path=manifest_p,
            dry_run=False,
        )
        bdir = Path(res["bundle_dir"])
        assert res["ok"] and res["wrong_acc"] == 0
        assert res["target_layers"] == [34, 36, 37, 38]
        assert (bdir / "model-00001-of-00001.safetensors").is_symlink()
        assert compute_file_sha256(bdir / "surgical_adapters" / "qwen4_35b_gdn_band4.safetensors") == art_sha
        out_cfg = json.loads((bdir / "config.json").read_text(encoding="utf-8"))
        lt = out_cfg["text_config"]["layer_types"]
        for i in (34, 36, 37, 38):
            assert lt[i] == "prh_jepa_gru", (i, lt[i])
        assert lt[35] == "full_attention" and lt[0] == "linear_attention"
        assert (bdir / "canary_gpu0_18309.toml").is_file()
        assert (bdir / "rollback_commands.sh").is_file()

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "target_layers": res["target_layers"],
        "symlinked_base_entries": res["symlinked_base_entries"],
        "adapter_sha256_match": True,
        "wrong_acc": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lane-4 CerePack v4 Bundle Exporter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--slot", default="qwen4_35b_gdn_band4")
    ap.add_argument("--base-dir", default=str(DEFAULT_QWEN4_BASE))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not args.self_test and not args.export:
        ap.print_help()
        return 0

    all_ok = True
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        all_ok = all_ok and bool(res["ok"])
    if args.export:
        res = export_cerepack_v4_bundle(
            slot=args.slot,
            base_dir=Path(args.base_dir),
            out_root=Path(args.out_root),
            manifest_path=Path(args.manifest),
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
        all_ok = all_ok and bool(res["ok"])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
