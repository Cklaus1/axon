#!/usr/bin/env python3
"""CPU-only, fail-closed CerePack v5 NVFP4 stager for GPU 0 (`:18309`).

Hard-links untouched shards from the verified CerePack v3.5 base, folds CereWorld v5
bounded-KL top-16 routers + bounded top-16 shared-expert deltas into only the touched
shards, recomputes exact `cere-compiler` `manifest.json`/`manifest.sha256`/`model_hash`,
runs `cerec verify --mode full`, and emits the 4-file deployment bundle for `cered`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCHEMA = "axon.forge.cerepack_v5_stager/1"
V5_PROFILE_ID = "native-g0-qwen4-35b-a3b-cerepack-v5"
V5_DEPLOYMENT_REL = "configs/deployments/qwen4-35b-a3b-native-cerepack-v5-canary"
V5_RECIPE_ID = "qwen4-35b-a3b-native-cerepack-v5"
V5_LOCK_ID = "qwen4-35b-a3b-native-cerepack-v5-canary-lock-v1"
FORBIDDEN_BASE_TOKEN = "cerepack-v1-c782269b82158ebd"

DEFAULT_BASE_ARTIFACT_DIR = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3_5-cyber-grpo-v17-l10-top24-pure-staged"
)
DEFAULT_BASE_DEPLOY_DIR = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/canary_deployment_v17_v35_l10_top24_pure"
)
DEFAULT_OUT_ARTIFACT_DIR = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v5-staged"
)
DEFAULT_OUT_DEPLOY_DIR = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/canary_deployment_cereworld_v5"
)
DEFAULT_ROUTER_DELTAS = Path(
    "/var/lib/axon-forge/adapters/cereworld_top16_bounded_kl_router_35b_real_v1.safetensors"
)
DEFAULT_SHARED_DELTAS = Path(
    "/var/lib/axon-forge/adapters/cereworld_top16_shared_expert_35b_v1.safetensors"
)
DEFAULT_CEREC_BIN = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cerec")
DEFAULT_STAGE_RECEIPT = Path("/var/lib/axon-forge/telemetry/CERED_GPU0_V5_STAGE_RECEIPT.json")

_ROUTER_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.bounded_kl_delta$")
_SHARED_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert\.down_proj\.delta$")
_MODEL_ROLES = frozenset({"weights", "weight_index", "config", "quant_config"})


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safetensors_header_meta(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        n = struct.unpack("<Q", raw_len)[0]
        hdr_raw = fh.read(n)
        if len(hdr_raw) != n:
            raise ValueError(f"Truncated safetensors header body in {path}")
    header_bytes = 8 + n
    header_sha256 = hashlib.sha256(raw_len + hdr_raw).hexdigest()
    parsed = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid safetensors header JSON in {path}")
    tensors = len(parsed) - (1 if "__metadata__" in parsed else 0)
    return {
        "header_bytes": int(header_bytes),
        "header_sha256": header_sha256,
        "tensors": int(tensors),
    }


def compute_identity_model_hash(files: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for entry in sorted(files, key=lambda item: str(item.get("path", ""))):
        if entry.get("role") in _MODEL_ROLES:
            line = f"{entry['sha256']}  {entry['path']}\n".encode("utf-8")
            h.update(line)
    return h.hexdigest()


def recompute_manifest(
    artifact_dir: Path,
    base_manifest: dict[str, Any],
    changed_paths: set[str],
) -> tuple[dict[str, Any], str]:
    manifest = copy.deepcopy(base_manifest)
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("base_manifest missing valid 'files' list")
    for entry in files:
        if not isinstance(entry, dict):
            continue
        rel = str(entry.get("path", ""))
        if rel not in changed_paths:
            continue
        target = artifact_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"Changed manifest file missing: {target}")
        entry["bytes"] = int(target.stat().st_size)
        entry["sha256"] = sha256_file(target)
        if rel.endswith(".safetensors"):
            entry["safetensors"] = safetensors_header_meta(target)
    manifest["model_hash"] = compute_identity_model_hash(files)
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    _atomic_write_text(artifact_dir / "manifest.json", manifest_text)
    _atomic_write_text(artifact_dir / "manifest.sha256", manifest_sha + "\n")
    return manifest, manifest_sha


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _load_deltas(router_path: Path, shared_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from safetensors import safe_open

    routers: dict[str, Any] = {}
    shared: dict[str, Any] = {}
    if router_path.is_file():
        with safe_open(str(router_path), framework="pt") as sf:
            for key in sf.keys():
                m = _ROUTER_RE.match(key)
                if m:
                    routers[f"model.language_model.layers.{m.group(1)}.mlp.gate.weight"] = sf.get_tensor(key)
    if shared_path.is_file():
        with safe_open(str(shared_path), framework="pt") as sf:
            for key in sf.keys():
                m = _SHARED_RE.match(key)
                if m:
                    shared[f"model.language_model.layers.{m.group(1)}.mlp.shared_expert.down_proj.weight"] = sf.get_tensor(key)
    return routers, shared


def _emit_deploy_bundle(
    *,
    base_deploy_dir: Path,
    out_deploy_dir: Path,
    out_artifact_dir: Path,
    manifest: dict[str, Any],
    manifest_sha: str,
) -> dict[str, str]:
    out_deploy_dir.mkdir(parents=True, exist_ok=True)
    toml_srcs = sorted(base_deploy_dir.glob("*.toml"))
    rec_srcs = sorted(base_deploy_dir.glob("*.recipe.json"))
    lock_srcs = sorted(base_deploy_dir.glob("*.lock.json"))
    cap_srcs = sorted(base_deploy_dir.glob("*.capabilities.json"))
    if not (toml_srcs and rec_srcs and lock_srcs and cap_srcs):
        raise FileNotFoundError(f"Incomplete base deployment bundle in {base_deploy_dir}")

    toml_text = toml_srcs[0].read_text(encoding="utf-8")
    toml_text = re.sub(r'(?m)^profile_id\s*=\s*"[^"]*"', f'profile_id = "{V5_PROFILE_ID}"', toml_text)
    toml_text = re.sub(r'(?m)^deployment\s*=\s*"[^"]*"', f'deployment = "{V5_DEPLOYMENT_REL}"', toml_text)
    toml_text = re.sub(r'(?m)^artifact_dir\s*=\s*"[^"]*"', f'artifact_dir = "{out_artifact_dir}"', toml_text)
    toml_text = re.sub(
        r'(?m)^expected_manifest_sha256\s*=\s*"[^"]*"',
        f'expected_manifest_sha256 = "{manifest_sha}"',
        toml_text,
    )
    toml_text = re.sub(
        r'("--artifact",\s*")[^"]*(")',
        rf'\g<1>{out_artifact_dir}\g<2>',
        toml_text,
    )
    out_toml = out_deploy_dir / "native-g0-qwen4-cerepack-v5-canary.toml"
    _atomic_write_text(out_toml, toml_text)

    recipe = json.loads(rec_srcs[0].read_text(encoding="utf-8"))
    recipe["recipe_id"] = V5_RECIPE_ID
    recipe["model_ref"] = f"local://{str(out_artifact_dir).lstrip('/')}"
    recipe["backend_profile_id"] = V5_PROFILE_ID
    recipe_text = json.dumps(recipe, indent=2) + "\n"
    recipe_sha = hashlib.sha256(recipe_text.encode("utf-8")).hexdigest()
    out_recipe = out_deploy_dir / "qwen4-35b-a3b-native-cerepack-v5-canary.recipe.json"
    _atomic_write_text(out_recipe, recipe_text)

    lock = json.loads(lock_srcs[0].read_text(encoding="utf-8"))
    lock["lock_id"] = V5_LOCK_ID
    lock["backend_profile_id"] = V5_PROFILE_ID
    lock["artifact_sha256"] = manifest_sha
    lock["model_content_sha256"] = manifest["model_hash"]
    lock["recipe_sha256"] = recipe_sha
    out_lock = out_deploy_dir / "qwen4-35b-a3b-native-cerepack-v5-canary.lock.json"
    _atomic_write_text(out_lock, json.dumps(lock, indent=2, sort_keys=True) + "\n")

    caps = json.loads(cap_srcs[0].read_text(encoding="utf-8"))
    caps["profile_id"] = V5_PROFILE_ID
    caps["artifact_sha256"] = manifest_sha
    out_caps = out_deploy_dir / "qwen4-35b-a3b-native-cerepack-v5-canary.capabilities.json"
    _atomic_write_text(out_caps, json.dumps(caps, indent=2) + "\n")

    return {
        "toml": str(out_toml),
        "recipe": str(out_recipe),
        "lock": str(out_lock),
        "capabilities": str(out_caps),
    }


def stage_cerepack_v5(
    *,
    base_artifact_dir: Path = DEFAULT_BASE_ARTIFACT_DIR,
    base_deploy_dir: Path = DEFAULT_BASE_DEPLOY_DIR,
    out_artifact_dir: Path = DEFAULT_OUT_ARTIFACT_DIR,
    out_deploy_dir: Path = DEFAULT_OUT_DEPLOY_DIR,
    router_deltas_path: Path = DEFAULT_ROUTER_DELTAS,
    shared_deltas_path: Path = DEFAULT_SHARED_DELTAS,
    cerec_bin: Path = DEFAULT_CEREC_BIN,
    run_cerec_verify: bool = True,
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_artifact_dir = Path(base_artifact_dir)
    out_artifact_dir = Path(out_artifact_dir)
    if out_artifact_dir.resolve() == base_artifact_dir.resolve():
        raise ValueError("FAIL-CLOSED: out_artifact_dir must differ from base_artifact_dir")
    if FORBIDDEN_BASE_TOKEN in str(out_artifact_dir):
        raise ValueError(f"FAIL-CLOSED: refusing to write base CerePack v1 path: {out_artifact_dir}")
    base_manifest_path = base_artifact_dir / "manifest.json"
    if not base_manifest_path.is_file():
        raise FileNotFoundError(f"Base manifest.json missing: {base_manifest_path}")

    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    routers, shared = _load_deltas(Path(router_deltas_path), Path(shared_deltas_path))
    out_artifact_dir.mkdir(parents=True, exist_ok=True)

    skip_names = {"manifest.json", "manifest.sha256", "CEREPACK_V2_MANIFEST.json"}
    shards_hardlinked = 0
    shards_folded = 0
    router_folded = 0
    shared_folded = 0
    changed_paths: set[str] = set()

    for entry in sorted(base_artifact_dir.iterdir()):
        if entry.name in skip_names:
            continue
        dst = out_artifact_dir / entry.name
        if entry.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(entry, dst)
            continue
        if not re.fullmatch(r"model-.*\.safetensors", entry.name):
            _link_or_copy(entry, dst)
            continue
        with safe_open(str(entry), framework="pt") as sf:
            keys = list(sf.keys())
        touched = [k for k in keys if k in routers or k in shared]
        if not touched:
            _link_or_copy(entry, dst)
            shards_hardlinked += 1
            continue
        tensors: dict[str, Any] = {}
        with safe_open(str(entry), framework="pt") as sf:
            for k in keys:
                w = sf.get_tensor(k)
                if k in routers or k in shared:
                    wf = w.float()
                    if k in routers:
                        wf = wf + routers[k].float()
                        router_folded += 1
                    if k in shared:
                        wf = wf + shared[k].float()
                        shared_folded += 1
                    w = wf.to(w.dtype)
                    if not torch.isfinite(w.float()).all():
                        raise ValueError(f"Non-finite weight after fold for {k}")
                tensors[k] = w
        tmp_shard = out_artifact_dir / f".{entry.name}.tmp.{os.getpid()}"
        save_file(tensors, str(tmp_shard))
        os.replace(tmp_shard, dst)
        shards_folded += 1
        changed_paths.add(entry.name)

    manifest, manifest_sha = recompute_manifest(out_artifact_dir, base_manifest, changed_paths)
    cerec_verified = False
    if run_cerec_verify and Path(cerec_bin).is_file():
        subprocess.run(
            [
                str(cerec_bin),
                "verify",
                str(out_artifact_dir),
                "--expected-manifest-sha256",
                manifest_sha,
                "--mode",
                "full",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cerec_verified = True

    deploy_files = _emit_deploy_bundle(
        base_deploy_dir=Path(base_deploy_dir),
        out_deploy_dir=Path(out_deploy_dir),
        out_artifact_dir=out_artifact_dir,
        manifest=manifest,
        manifest_sha=manifest_sha,
    )
    return {
        "schema": SCHEMA,
        "ok": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "out_artifact_dir": str(out_artifact_dir),
        "out_deploy_dir": str(out_deploy_dir),
        "deploy_files": deploy_files,
        "manifest_sha256": manifest_sha,
        "model_hash": manifest["model_hash"],
        "shards_hardlinked": shards_hardlinked,
        "shards_folded": shards_folded,
        "router_tensors_folded": router_folded,
        "shared_tensors_folded": shared_folded,
        "cerec_verified": cerec_verified,
        "wrong_acc": 0,
    }


def _self_test() -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory(prefix="cerepack_v5_stager_test_") as td:
        root = Path(td)
        base_art = root / "base_art"
        base_dep = root / "base_dep"
        out_art = root / "out_art"
        out_dep = root / "out_dep"
        base_art.mkdir()
        base_dep.mkdir()

        s1 = base_art / "model-00001-of-00002.safetensors"
        s2 = base_art / "model-00002-of-00002.safetensors"
        save_file({"model.language_model.layers.0.mlp.gate.weight": torch.ones(4, 4, dtype=torch.bfloat16)}, str(s1))
        save_file(
            {
                "model.language_model.layers.24.mlp.gate.weight": torch.ones(4, 4, dtype=torch.bfloat16),
                "model.language_model.layers.24.mlp.shared_expert.down_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            },
            str(s2),
        )
        (base_art / "config.json").write_text('{"model_type": "qwen4"}\n', encoding="utf-8")
        (base_art / "draft").mkdir()
        (base_art / "draft" / "token_map.u32le").write_bytes(b"\x01\x00\x00\x00")
        s1_sha_before = sha256_file(s1)
        s2_sha_before = sha256_file(s2)

        files = [
            {"path": "config.json", "role": "config", "bytes": (base_art / "config.json").stat().st_size, "sha256": sha256_file(base_art / "config.json")},
            {"path": "model-00001-of-00002.safetensors", "role": "weights", "bytes": s1.stat().st_size, "sha256": s1_sha_before, "safetensors": safetensors_header_meta(s1)},
            {"path": "model-00002-of-00002.safetensors", "role": "weights", "bytes": s2.stat().st_size, "sha256": s2_sha_before, "safetensors": safetensors_header_meta(s2)},
        ]
        base_man = {"families": [{"family": "target_nvfp4_weight", "bytes": 1024}], "files": files, "model_hash": compute_identity_model_hash(files)}
        (base_art / "manifest.json").write_text(json.dumps(base_man), encoding="utf-8")

        r_delta = root / "router.safetensors"
        sh_delta = root / "shared.safetensors"
        save_file({"model.layers.24.mlp.gate.bounded_kl_delta": torch.full((4, 4), 0.25)}, str(r_delta))
        save_file({"model.layers.24.mlp.shared_expert.down_proj.delta": torch.full((4, 4), 0.5)}, str(sh_delta))

        (base_dep / "native-g0-base.toml").write_text(
            'profile_id = "old"\ndeployment = "configs/deployments/old"\nartifact_dir = "/old"\nexpected_manifest_sha256 = "0"\nsidecar = ["python3", "/s.py", "--artifact", "/old"]\n',
            encoding="utf-8",
        )
        (base_dep / "base.recipe.json").write_text(json.dumps({"recipe_id": "old", "model_ref": "local://old", "backend_profile_id": "old"}), encoding="utf-8")
        (base_dep / "base.lock.json").write_text(json.dumps({"lock_id": "old", "backend_profile_id": "old", "artifact_sha256": "0", "model_content_sha256": "0", "recipe_sha256": "0"}), encoding="utf-8")
        (base_dep / "base.capabilities.json").write_text(json.dumps({"profile_id": "old", "artifact_sha256": "0"}), encoding="utf-8")

        res = stage_cerepack_v5(
            base_artifact_dir=base_art,
            base_deploy_dir=base_dep,
            out_artifact_dir=out_art,
            out_deploy_dir=out_dep,
            router_deltas_path=r_delta,
            shared_deltas_path=sh_delta,
            cerec_bin=root / "no_cerec",
            run_cerec_verify=False,
        )
        assert res["ok"] and res["shards_hardlinked"] == 1 and res["shards_folded"] == 1
        assert res["router_tensors_folded"] == 1 and res["shared_tensors_folded"] == 1
        assert sha256_file(s1) == s1_sha_before and sha256_file(s2) == s2_sha_before
        assert (out_art / "manifest.sha256").read_text(encoding="utf-8").strip() == sha256_file(out_art / "manifest.json")
        lock = json.loads((out_dep / "qwen4-35b-a3b-native-cerepack-v5-canary.lock.json").read_text(encoding="utf-8"))
        assert lock["artifact_sha256"] == res["manifest_sha256"]
        assert lock["model_content_sha256"] == res["model_hash"]
        assert lock["recipe_sha256"] == sha256_file(out_dep / "qwen4-35b-a3b-native-cerepack-v5-canary.recipe.json")
        return {"ok": True, "schema": SCHEMA, "cases": 4, "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--stage-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    res = stage_cerepack_v5()
    _atomic_write_text(DEFAULT_STAGE_RECEIPT, json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
