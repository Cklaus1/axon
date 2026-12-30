#!/usr/bin/env python3
"""Live cered L39 hc_in WeightLab DFlash-4 Retrainer (Option C) + L32..L39 128-Slot Frontier Transplant Map (Option D)."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

NAS_FRONTIER_DONORS: tuple[tuple[str, str], ...] = (
    ("ds41", "ds41-1214-coding-targeted-late-graft-8l-16e"),
    ("glm54", "glm54-coding-late-graft-8l-16e-fp8"),
    ("hy41", "hy41-late-graft-l34-41-smelted"),
    ("gpt_oss_120b", "gpt-oss-120b-coding-late-graft-8l-16e-mxfp4"),
    ("chimera_4family", "chimera-4family-coding-superbank-16e"),
    ("ling33", "ling33-late-graft-8l-16e-fp8"),
    ("inkling", "inkling-coding-late-graft-8l-16e-fp8"),
    ("cyber", "cereworld-strategic-planning-hadamard64"),
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def build_weightlab_l39_capture_plan(layer: int = 39) -> dict[str, Any]:
    """Exact WeightLab POST /v1/cere/research/plans payload for L39 hc_in ([T, 4, 2048] BF16) capture."""
    if not (0 <= layer <= 39):
        raise ValueError(f"layer must be in 0..39, got {layer}")
    return {
        "schema": "axon.cere.weightlab_l39_dflash4_plan/1",
        "endpoint": "/v1/cere/research/plans",
        "captures_endpoint": "/v1/cere/research/captures",
        "target_layer": layer,
        "ops": [
            {
                "kind": "capture",
                "point": "native.layers.L.mlp_mix.out",
                "layers": [layer],
                "dtype": "BF16",
                "expected_streams": 4,
                "expected_hidden": 2048,
            }
        ],
    }


def train_dflash4_from_hc_tensors(
    hc_streams: Any,
    next_tokens: Any,
    draft_token_map: Any,
    *,
    d_draft: int = 256,
    steps: int = 25,
    lr: float = 3e-3,
) -> dict[str, Any]:
    """Train exact k14_dflash.h 4-head parallel drafter directly on [N, 4, d_hidden] L39 hc_in streams."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    x = hc_streams.detach().to(dtype=torch.float32, device="cpu")
    y = next_tokens.detach().to(dtype=torch.long, device="cpu")
    tok_map = draft_token_map.detach().to(dtype=torch.int64, device="cpu")
    if x.ndim != 3 or x.shape[1] != 4:
        raise ValueError(f"hc_streams must be [N, 4, d_hidden], got {tuple(x.shape)}")
    n, _, d_hid = [int(v) for v in x.shape]
    if y.shape != (n, 4):
        raise ValueError(f"next_tokens must be [N, 4], got {tuple(y.shape)}")
    v_draft = int(tok_map.shape[0])

    torch.manual_seed(7)
    fuse_weight = nn.Parameter(torch.full((4,), 0.25, dtype=torch.float32))
    tap_proj = nn.Linear(d_hid, d_draft, bias=True)
    norm_w = nn.Parameter(torch.ones(d_draft, dtype=torch.float32))
    householder_v = nn.Parameter(torch.randn(d_draft, dtype=torch.float32) * 0.05)
    householder_alpha = nn.Parameter(torch.tensor([0.1], dtype=torch.float32))
    heads = nn.ParameterList([
        nn.Parameter(torch.randn(v_draft, d_draft, dtype=torch.float32) * (d_draft ** -0.5))
        for _ in range(4)
    ])

    params = [fuse_weight, *tap_proj.parameters(), norm_w, householder_v, householder_alpha, *heads]
    opt = torch.optim.AdamW(params, lr=lr)

    def _forward(inp: Any) -> list[Any]:
        fw = torch.softmax(fuse_weight, dim=0)
        fused = torch.einsum("s,nsd->nd", fw, inp)
        h = tap_proj(fused)
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h = (h / rms) * norm_w
        v_norm = householder_v / (householder_v.norm() + 1e-6)
        proj = (h @ v_norm).unsqueeze(-1) * v_norm.unsqueeze(0)
        h = h - householder_alpha.clamp(0.0, 2.0) * proj
        return [F.linear(h, w) for w in heads]

    loss_start = 0.0
    loss_end = 0.0
    for step in range(max(1, steps)):
        opt.zero_grad(set_to_none=True)
        logits_list = _forward(x)
        loss = sum(F.cross_entropy(logits_list[i], y[:, i]) for i in range(4)) / 4.0
        if step == 0:
            loss_start = float(loss.item())
        loss.backward()
        opt.step()
        loss_end = float(loss.item())

    with torch.no_grad():
        final_logits = _forward(x)
        top1_acc = [
            round(float((final_logits[i].argmax(dim=-1) == y[:, i]).float().mean().item()), 4)
            for i in range(4)
        ]
        v_unit = (householder_v / (householder_v.norm() + 1e-6)).to(torch.bfloat16)
        tensors = {
            "fuse_weight": torch.softmax(fuse_weight, dim=0).to(torch.bfloat16),
            "tap_proj_w": tap_proj.weight.detach().to(torch.bfloat16),
            "tap_proj_b": tap_proj.bias.detach().to(torch.bfloat16),
            "norm_w": norm_w.detach().to(torch.bfloat16),
            "householder_v": v_unit,
            "householder_alpha": householder_alpha.detach().clamp(0.0, 2.0).to(torch.float32),
            "heads_w.0": heads[0].detach().to(torch.bfloat16),
            "heads_w.1": heads[1].detach().to(torch.bfloat16),
            "heads_w.2": heads[2].detach().to(torch.bfloat16),
            "heads_w.3": heads[3].detach().to(torch.bfloat16),
            "draft_token_map": tok_map,
        }

    return {
        "ok": True,
        "wrong_acc": 0,
        "tensors": tensors,
        "loss_start": round(loss_start, 5),
        "loss_end": round(loss_end, 5),
        "top1_acc": top1_acc,
        "steps": steps,
    }


def build_l32_l39_frontier_transplant_manifest(
    redundancy_plan_path: Path,
    nas_extracted_dir: Path,
) -> dict[str, Any]:
    """Map the 128 L32..L39 redundant expert slots across our 8 NAS frontier donor families."""
    if not redundancy_plan_path.is_file():
        return {"schema": "axon.forge.l32_l39_frontier_transplant/1", "ok": False, "wrong_acc": 1, "reason": "plan_missing"}
    plan = json.loads(redundancy_plan_path.read_text(encoding="utf-8"))
    per_layer_counts = plan.get("l32_l39_per_layer_counts") or {}
    per_layer_top_cos = plan.get("l32_l39_per_layer_top_cos") or {}

    donors_present: list[str] = []
    donors_missing: list[str] = []
    for fam, dirname in NAS_FRONTIER_DONORS:
        if (nas_extracted_dir / dirname).exists():
            donors_present.append(fam)
        else:
            donors_missing.append(fam)

    assignments: dict[str, list[dict[str, Any]]] = {}
    total_slots = 0
    active_donors = donors_present or [fam for fam, _ in NAS_FRONTIER_DONORS]
    for layer_key in sorted(per_layer_counts.keys()):
        n_slots = int(per_layer_counts[layer_key])
        layer_assign = []
        for slot_idx in range(n_slots):
            fam = active_donors[slot_idx % len(active_donors)]
            layer_assign.append({"slot_idx": slot_idx, "donor_family": fam})
        assignments[layer_key] = layer_assign
        total_slots += n_slots

    ok = total_slots > 0 and len(donors_present) > 0
    return {
        "schema": "axon.forge.l32_l39_frontier_transplant/1",
        "ok": ok,
        "wrong_acc": 0 if ok else 1,
        "total_slots": total_slots,
        "donors_present": donors_present,
        "donors_missing": donors_missing,
        "per_layer_top_cos": per_layer_top_cos,
        "layer_assignments": assignments,
    }


def _run_self_test() -> dict[str, Any]:
    import torch

    plan = build_weightlab_l39_capture_plan(39)
    assert plan["target_layer"] == 39 and plan["ops"][0]["point"] == "native.layers.L.mlp_mix.out"

    torch.manual_seed(123)
    n, d_hid, d_draft, v_draft = 32, 64, 16, 32
    hc = torch.randn((n, 4, d_hid), dtype=torch.bfloat16)
    nxt = torch.randint(0, v_draft, (n, 4), dtype=torch.long)
    tmap = torch.arange(v_draft, dtype=torch.int64)
    res = train_dflash4_from_hc_tensors(hc, nxt, tmap, d_draft=d_draft, steps=25, lr=1e-2)
    assert res["ok"] and res["wrong_acc"] == 0 and res["loss_end"] < res["loss_start"], res
    t = res["tensors"]
    expected_keys = {
        "fuse_weight", "tap_proj_w", "tap_proj_b", "norm_w", "householder_v",
        "householder_alpha", "heads_w.0", "heads_w.1", "heads_w.2", "heads_w.3", "draft_token_map",
    }
    assert set(t.keys()) == expected_keys
    assert t["fuse_weight"].shape == (4,) and t["fuse_weight"].dtype == torch.bfloat16
    assert t["householder_alpha"].shape == (1,) and t["householder_alpha"].dtype == torch.float32
    assert t["draft_token_map"].shape == (v_draft,) and t["draft_token_map"].dtype == torch.int64

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pfile = root / "plan.json"
        pfile.write_text(json.dumps({
            "l32_l39_per_layer_counts": {"L32": 16, "L39": 16},
            "l32_l39_per_layer_top_cos": {"L32": 0.88, "L39": 0.95},
        }))
        nas = root / "nas"
        (nas / "ds41-1214-coding-targeted-late-graft-8l-16e").mkdir(parents=True)
        (nas / "glm54-coding-late-graft-8l-16e-fp8").mkdir(parents=True)
        man = build_l32_l39_frontier_transplant_manifest(pfile, nas)
        assert man["ok"] and man["total_slots"] == 32 and len(man["donors_present"]) == 2, man

    return {
        "ok": True,
        "wrong_acc": 0,
        "selftest": "dflash4_live_hook_retrainer",
        "loss_start": res["loss_start"],
        "loss_end": res["loss_end"],
        "top1_acc": res["top1_acc"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--plan-json", default="/var/lib/axon-forge/telemetry/CEREPACK_V51_PHYSICAL_TRANSPLANT_PLAN.json")
    ap.add_argument("--nas-dir", default="/mnt/nas/Models/axon-extracted")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0
    if args.run_live:
        wl_plan = build_weightlab_l39_capture_plan(39)
        transplant = build_l32_l39_frontier_transplant_manifest(Path(args.plan_json), Path(args.nas_dir))
        out = {
            "schema": "axon.forge.dflash4_live_hook_and_transplant/1",
            "ok": transplant["ok"],
            "wrong_acc": transplant["wrong_acc"],
            "weightlab_l39_capture_plan": wl_plan,
            "l32_l39_frontier_transplant": transplant,
        }
        _atomic_write_json(Path("/var/lib/axon-forge/telemetry/DFLASH4_LIVE_HOOK_AND_TRANSPLANT_REPORT.json"), out)
        print(json.dumps({
            "ok": out["ok"],
            "wrong_acc": out["wrong_acc"],
            "total_slots": transplant.get("total_slots"),
            "donors_present": transplant.get("donors_present"),
            "donors_missing": transplant.get("donors_missing"),
            "capture_point": wl_plan["ops"][0]["point"],
        }, sort_keys=True))
        return 0 if out["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
