#!/usr/bin/env python3
"""CerePack v5 -> v5.1 Base-Fold + L32..L39 128-Slot 8-Family MoM Physical Transplant Stager (CPU-only)."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

LORA_PREFIX = "base_model.model."
LORA_A_SUFFIX = ".lora_A.weight"
LORA_B_SUFFIX = ".lora_B.weight"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as fh:
        blen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(blen).decode("utf-8"))
    return header, 8 + blen


def _read_bf16_matrix_rows(path: Path, tensor_name: str, header: dict[str, Any], data_start: int) -> list[list[float]]:
    """Bounded seek-only read of a single 2D BF16/F32 tensor from safetensors (never loads full shard)."""
    meta = header[tensor_name]
    dtype = meta.get("dtype")
    shape = meta.get("shape", [])
    start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    if len(shape) != 2 or dtype not in ("BF16", "F32"):
        return []
    rows, cols = int(shape[0]), int(shape[1])
    n_elems = rows * cols
    expected_bytes = n_elems * (4 if dtype == "F32" else 2)
    if (end - start) != expected_bytes:
        return []
    with path.open("rb") as fh:
        fh.seek(data_start + start)
        raw = fh.read(expected_bytes)
    if len(raw) != expected_bytes:
        return []
    if dtype == "F32":
        vals = struct.unpack(f"<{n_elems}f", raw)
    else:
        u16 = struct.unpack(f"<{n_elems}H", raw)
        f32_bytes = struct.pack(f"<{n_elems}I", *(v << 16 for v in u16))
        vals = struct.unpack(f"<{n_elems}f", f32_bytes)
    return [list(vals[r * cols : (r + 1) * cols]) for r in range(rows)]


def _lora_key_to_base_weight(lora_key: str) -> tuple[str, str] | None:
    if lora_key.endswith(LORA_A_SUFFIX):
        stem, kind = lora_key[: -len(LORA_A_SUFFIX)], "A"
    elif lora_key.endswith(LORA_B_SUFFIX):
        stem, kind = lora_key[: -len(LORA_B_SUFFIX)], "B"
    else:
        return None
    if stem.startswith(LORA_PREFIX):
        stem = stem[len(LORA_PREFIX) :]
    return f"{stem}.weight", kind


def compute_expert_redundancy_pairs(
    router_weight_rows: list[list[float]],
    *,
    top_k: int = 16,
    min_cos: float = 0.80,
) -> list[dict[str, Any]]:
    n = len(router_weight_rows)
    if n == 0 or top_k <= 0:
        return []
    norms = [math.sqrt(sum(x * x for x in row)) for row in router_weight_rows]
    pairs: list[tuple[float, int, int]] = []
    for i in range(n):
        ni = norms[i]
        if ni == 0.0:
            continue
        ri = router_weight_rows[i]
        for j in range(i + 1, n):
            nj = norms[j]
            if nj == 0.0:
                continue
            dot = sum(a * b for a, b in zip(ri, router_weight_rows[j]))
            cos = dot / (ni * nj)
            if cos >= min_cos:
                pairs.append((cos, i, j))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    used: set[int] = set()
    out: list[dict[str, Any]] = []
    for cos, i, j in pairs:
        if i in used or j in used:
            continue
        out.append({"cos": round(cos, 6), "keep_id": i, "replace_id": j})
        used.add(i)
        used.add(j)
        if len(out) >= top_k:
            break
    return out


def scan_l32_l39_router_redundancy(
    cerepack_dir: Path,
    *,
    top_k_per_layer: int = 16,
    min_cos: float = 0.50,
) -> dict[str, Any]:
    per_layer: dict[str, list[dict[str, Any]]] = {}
    total_pairs = 0
    for sf in sorted(cerepack_dir.glob("*.safetensors")):
        hdr, data_start = _read_safetensors_header(sf)
        for k in sorted(hdr):
            if k == "__metadata__" or not k.endswith(".mlp.gate.weight"):
                continue
            layer_num = None
            for part in k.split("."):
                if part.isdigit():
                    layer_num = int(part)
            if layer_num is None or not (32 <= layer_num <= 39):
                continue
            rows = _read_bf16_matrix_rows(sf, k, hdr, data_start)
            pairs = compute_expert_redundancy_pairs(rows, top_k=top_k_per_layer, min_cos=min_cos)
            per_layer[f"L{layer_num}"] = pairs
            total_pairs += len(pairs)
    return {
        "layers_scanned": sorted(per_layer.keys()),
        "min_cos": min_cos,
        "per_layer_counts": {k: len(v) for k, v in sorted(per_layer.items())},
        "per_layer_top_cos": {k: (v[0]["cos"] if v else 0.0) for k, v in sorted(per_layer.items())},
        "total_redundant_pairs": total_pairs,
        "pairs_by_layer": per_layer,
    }


def plan_bf16_lora_base_fold(lora_dir: Path, cerepack_dir: Path) -> dict[str, Any]:
    if not lora_dir.is_dir() or not cerepack_dir.is_dir():
        return {"matched_count": 0, "ok": False, "shard_to_tensors": {}, "unmatched_count": 0, "wrong_acc": 1}
    lora_file = lora_dir / "adapter_model.safetensors"
    if not lora_file.is_file():
        return {"matched_count": 0, "ok": False, "shard_to_tensors": {}, "unmatched_count": 0, "wrong_acc": 1}
    hdr, _ = _read_safetensors_header(lora_file)
    pair_map: dict[str, dict[str, str]] = {}
    for k in hdr:
        if k == "__metadata__":
            continue
        parsed = _lora_key_to_base_weight(k)
        if parsed is None:
            continue
        base_w, kind = parsed
        pair_map.setdefault(base_w, {})[kind] = k
    complete_targets = {w for w, ab in pair_map.items() if "A" in ab and "B" in ab}
    shard_to_tensors: dict[str, list[str]] = {}
    matched_set: set[str] = set()
    for sf in sorted(cerepack_dir.glob("*.safetensors")):
        sh, _ = _read_safetensors_header(sf)
        hits = [
            t for t in sorted(complete_targets)
            if t in sh and sh[t].get("dtype") in ("BF16", "F32")
        ]
        if hits:
            shard_to_tensors[sf.name] = hits
            matched_set.update(hits)
    unmatched = sorted(complete_targets - matched_set)
    ok = len(matched_set) > 0 and len(unmatched) == 0
    return {
        "lora_pair_map": {w: pair_map[w] for w in sorted(matched_set)},
        "matched_count": len(matched_set),
        "ok": ok,
        "shard_to_tensors": shard_to_tensors,
        "unmatched_count": len(unmatched),
        "wrong_acc": 0 if ok else 1,
    }


def _lora_scale_from_config(lora_dir: Path) -> float:
    cfg_path = lora_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return 1.0
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = float(cfg.get("r", 1.0))
    alpha = float(cfg.get("lora_alpha", r))
    return (alpha / r) if r > 0 else 1.0


def apply_bf16_base_fold_to_staged_copy(
    src_cerepack_dir: Path,
    dst_cerepack_dir: Path,
    lora_dir: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not src_cerepack_dir.is_dir():
        return {"ok": False, "wrong_acc": 1, "reason": "src_missing"}
    if src_cerepack_dir.resolve() == dst_cerepack_dir.resolve():
        return {"ok": False, "wrong_acc": 1, "reason": "refuse_inplace_mutation"}
    plan = plan_bf16_lora_base_fold(lora_dir, src_cerepack_dir)
    if not plan["ok"]:
        return {"ok": False, "reason": "no_bf16_match", "wrong_acc": 1, "plan": plan}
    scale = _lora_scale_from_config(lora_dir)
    if dry_run:
        return {
            "folded_shards": len(plan["shard_to_tensors"]),
            "matched_tensors": plan["matched_count"],
            "lora_scale": scale,
            "ok": True,
            "shard_plan": plan["shard_to_tensors"],
            "wrong_acc": 0,
        }

    dst_cerepack_dir.mkdir(parents=True, exist_ok=True)
    for entry in src_cerepack_dir.iterdir():
        dst_entry = dst_cerepack_dir / entry.name
        if entry.is_dir():
            if dst_entry.exists():
                shutil.rmtree(dst_entry)
            shutil.copytree(entry, dst_entry, copy_function=os.link)
        elif entry.is_file() and entry.name not in plan["shard_to_tensors"]:
            if dst_entry.exists() or dst_entry.is_symlink():
                dst_entry.unlink()
            try:
                os.link(entry, dst_entry)
            except OSError:
                shutil.copy2(entry, dst_entry)

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    pair_map = plan["lora_pair_map"]
    rel_deltas: list[float] = []
    max_rel = 0.0
    folded_tensors = 0
    folded_shards = 0

    with safe_open(str(lora_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as lora_sf:
        for shard_name, tensor_names in plan["shard_to_tensors"].items():
            target_set = set(tensor_names)
            tensors: dict[str, Any] = {}
            with safe_open(str(src_cerepack_dir / shard_name), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    t = sf.get_tensor(k)
                    if k in target_set:
                        ab = pair_map[k]
                        w = t.float()
                        delta = (lora_sf.get_tensor(ab["B"]).float() @ lora_sf.get_tensor(ab["A"]).float()) * scale
                        folded = (w + delta).to(t.dtype)
                        rel = float((folded.float() - w).norm() / (w.norm() + 1e-8))
                        rel_deltas.append(rel)
                        if rel > max_rel:
                            max_rel = rel
                        tensors[k] = folded
                        folded_tensors += 1
                    else:
                        tensors[k] = t
            dst_shard = dst_cerepack_dir / shard_name
            tmp_shard = dst_cerepack_dir / (shard_name + ".tmp")
            save_file(tensors, str(tmp_shard), metadata={"format": "pt", "cerepack_v51_folded": "true"})
            os.replace(tmp_shard, dst_shard)
            folded_shards += 1

    manifest = {
        "schema": "axon.forge.cerepack_v51_fold_manifest/1",
        "ok": True,
        "wrong_acc": 0,
        "src_cerepack_dir": str(src_cerepack_dir),
        "dst_cerepack_dir": str(dst_cerepack_dir),
        "lora_dir": str(lora_dir),
        "lora_scale": scale,
        "folded_shards": folded_shards,
        "folded_tensors": folded_tensors,
        "mean_rel_delta": round(sum(rel_deltas) / max(1, len(rel_deltas)), 6),
        "max_rel_delta": round(max_rel, 6),
    }
    _atomic_write_json(dst_cerepack_dir / "CEREPACK_V51_FOLD_MANIFEST.json", manifest)
    return manifest


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], list[float]]]) -> None:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, vals) in tensors.items():
        if dtype == "BF16":
            f32_raw = struct.pack(f"<{len(vals)}f", *vals)
            u32 = struct.unpack(f"<{len(vals)}I", f32_raw)
            raw = struct.pack(f"<{len(vals)}H", *((v >> 16) & 0xFFFF for v in u32))
        else:
            raw = struct.pack(f"<{len(vals)}f", *vals)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + b"".join(chunks))


def _run_self_test() -> dict[str, Any]:
    rows = [
        [0.9, 0.0, 0.1],
        [0.901, 0.0001, 0.099],
        [0.0, 1.0, 0.0],
        [0.1, 0.0, 0.95],
        [0.105, 0.0, 0.948],
    ]
    pairs = compute_expert_redundancy_pairs(rows, top_k=4, min_cos=0.80)
    assert len(pairs) == 2, f"expected 2 pairs, got {pairs}"
    assert math.isclose(pairs[0]["cos"], 1.0, abs_tol=0.001)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cp = root / "cp"
        cp.mkdir()
        _write_fake_safetensors(
            cp / "model-00011-of-00012.safetensors",
            {
                "model.language_model.layers.32.mlp.shared_expert.gate_proj.weight": ("BF16", [2, 2], [1.0, 0.0, 0.0, 1.0]),
                "model.language_model.layers.32.mlp.gate.weight": ("BF16", [2, 3], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            },
        )
        hdr, dstart = _read_safetensors_header(cp / "model-00011-of-00012.safetensors")
        bf16_rows = _read_bf16_matrix_rows(cp / "model-00011-of-00012.safetensors", "model.language_model.layers.32.mlp.gate.weight", hdr, dstart)
        assert len(bf16_rows) == 2 and math.isclose(bf16_rows[0][0], 1.0, abs_tol=1e-2)
        ldir = root / "lora"
        ldir.mkdir()
        (ldir / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2.0}))
        _write_fake_safetensors(
            ldir / "adapter_model.safetensors",
            {
                "base_model.model.model.language_model.layers.32.mlp.shared_expert.gate_proj.lora_A.weight": ("F32", [1, 2], [0.5, 0.0]),
                "base_model.model.model.language_model.layers.32.mlp.shared_expert.gate_proj.lora_B.weight": ("F32", [2, 1], [1.0, 0.0]),
            },
        )
        plan = plan_bf16_lora_base_fold(ldir, cp)
        assert plan["ok"] and plan["matched_count"] == 1 and plan["unmatched_count"] == 0, plan
        dry = apply_bf16_base_fold_to_staged_copy(cp, root / "out_dry", ldir, dry_run=True)
        assert dry["ok"] and dry["lora_scale"] == 2.0 and dry["folded_shards"] == 1, dry
        inplace = apply_bf16_base_fold_to_staged_copy(cp, cp, ldir, dry_run=False)
        assert not inplace["ok"] and inplace["wrong_acc"] == 1
    return {"ok": True, "wrong_acc": 0, "selftest": "cerepack_v51_physical_transplant"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--materialize-v51", action="store_true")
    ap.add_argument("--min-cos", type=float, default=0.50)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0

    lora = Path("/root/cere/lora/qwen4-35b-v51-mom-unified-superlora")
    src = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v5-cyber-grpo-v1-l15-top24-pure-staged")
    if args.run_live:
        plan = plan_bf16_lora_base_fold(lora, src)
        scan = scan_l32_l39_router_redundancy(src, top_k_per_layer=16, min_cos=args.min_cos)
        out = {
            "schema": "axon.forge.cerepack_v51_physical_transplant/1",
            "ok": plan["ok"],
            "wrong_acc": plan["wrong_acc"],
            "bf16_plan_ok": plan["ok"],
            "bf16_matched_tensors": plan["matched_count"],
            "bf16_unmatched_tensors": plan["unmatched_count"],
            "bf16_shards_to_fold": sorted(plan["shard_to_tensors"].keys()),
            "lora_scale": _lora_scale_from_config(lora),
            "l32_l39_layers_scanned": scan["layers_scanned"],
            "l32_l39_min_cos": scan["min_cos"],
            "l32_l39_redundant_pairs": scan["total_redundant_pairs"],
            "l32_l39_per_layer_counts": scan["per_layer_counts"],
            "l32_l39_per_layer_top_cos": scan["per_layer_top_cos"],
        }
        dest = Path("/var/lib/axon-forge/telemetry/CEREPACK_V51_PHYSICAL_TRANSPLANT_PLAN.json")
        _atomic_write_json(dest, out)
        print(json.dumps(out, sort_keys=True))
        return 0 if out["ok"] else 1

    if args.materialize_v51:
        dst = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v51-mom-staged")
        res = apply_bf16_base_fold_to_staged_copy(src, dst, lora, dry_run=False)
        print(json.dumps(res, sort_keys=True))
        return 0 if res.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
