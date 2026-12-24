#!/usr/bin/env python3
"""CereWorld 35B L39 Frozen-Backbone Graft Canary (d=2048, zero-init, strict gates).

Loads the #1 frozen_backbone_graft champion from ARCHEVOLVE_MAP_ELITES.json,
verifies zero-init identity + causality on real CerePack-v3_2 L39 hidden
states, trains under masked CE + KL(p_graft || p_base), and emits a gated
promotion receipt. GPU-0-only; refuses frozen baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ARCHIVE_PATH = Path("/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json")
DEFAULT_BASE = "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3_2-cyber-grpo-top16-staged"
DEFAULT_BUNDLE = "/var/lib/axon-forge/stage/colab_foundry/wave2_clean"
OPERATOR_SUBSTR = "efb7ffd5__g5_struct_muse_gated_swa_wrap__struct_dsv41_olora_wrap"
KL_BETA_DEFAULT = 0.10
SPEED_RATIO_GATE = 0.95
KL_GATE = 0.05
BASE_DECODE_MS = 2.85
CHUNK = 128


def _lazy_torch():
    import torch  # noqa: F401
    return torch


def load_graft_operator_class(
    archive_path: Path | str = ARCHIVE_PATH,
    operator_name_substr: str = OPERATOR_SUBSTR,
) -> Tuple[Any, str, str]:
    """Returns (op_cls, elite_name, src_sha256) for the frozen_backbone_graft champion."""
    from archevolve_code import compile_candidate_source
    data = json.loads(Path(archive_path).read_text(encoding="utf-8"))
    elites = (data.get("map_elites") or data).get("elites") or []
    grafts = [e for e in elites if e.get("domain") == "frozen_backbone_graft"]
    match = [e for e in grafts if operator_name_substr in str(e.get("name", ""))]
    if match:
        elite = sorted(match, key=lambda e: float(e.get("iso_score") or 0.0), reverse=True)[0]
    elif grafts:
        elite = sorted(grafts, key=lambda e: float(e.get("iso_score") or 0.0), reverse=True)[0]
    else:
        raise ValueError("No frozen_backbone_graft elites in archive")
    op_cls, src_sha = compile_candidate_source(str(elite["source"]))
    return op_cls, str(elite.get("name", "")), src_sha


def verify_step0_identity_and_causality(
    op_mod, d_model: int, seq_len: int = 16, device: str = "cpu"
) -> dict:
    torch = _lazy_torch()
    op_mod = op_mod.to(device).eval()
    g = torch.Generator(device=device).manual_seed(1234)
    x = torch.randn(1, seq_len, d_model, generator=g, device=device)
    with torch.no_grad():
        out = op_mod(x)
        identity_err = float((out - x).abs().max().item())
        half = seq_len // 2
        x2 = x.clone()
        x2[:, half:, :] += 1.0
        out2 = op_mod(x2)
        leak = float((out2[:, :half, :] - out[:, :half, :]).abs().max().item())
    return {"step0_identity_err": identity_err, "max_causal_leak": leak,
            "ok": identity_err == 0.0 and leak == 0.0}


def _eval_chunks(h: Any, lm_head: Any, device: str = "cpu") -> Tuple[float, float]:
    torch = _lazy_torch()
    total_loss, total_tok = 0.0, 0
    T = h["h"].shape[1]
    with torch.no_grad():
        for i in range(0, T, CHUNK):
            logits = torch.nn.functional.linear(h["h"][0, i:i + CHUNK].to(device).to(lm_head.dtype), lm_head)
            labels = h["labels"][0, i:i + CHUNK].to(device)
            mask = h["loss_mask"][0, i:i + CHUNK].to(device)
            loss = torch.nn.functional.cross_entropy(
                logits, labels, reduction="none") * mask
            total_loss += float(loss.sum().item())
            total_tok += int(mask.sum().item())
    return total_loss, total_tok


def train_and_eval_l39_graft(
    graft_op, train_hiddens, val_hiddens, lm_head_weight,
    *, steps: int = 60, lr: float = 1e-4, kl_beta: float = 0.10, device: str = "cpu",
) -> dict:
    torch = _lazy_torch()
    import math
    import torch.nn.functional as Fn
    graft_op = graft_op.to(device)
    lm_head = lm_head_weight.to(device).float()
    graft_op.eval()
    with torch.no_grad():
        b_loss, b_tok, b_acc = 0.0, 0, 0.0
        for item in val_hiddens:
            h = item["h"].to(device).float()
            labels = item["labels"].to(device)[0]
            l, t = _eval_chunks(item, lm_head, device=device)
            b_loss += l
            b_tok += t
            for i in range(0, h.shape[1], CHUNK):
                logits = Fn.linear(h[0, i:i + CHUNK], lm_head)
                mc = item["loss_mask"].to(device)[0, i:i + CHUNK]
                b_acc += float((logits.argmax(-1) == labels[i:i + CHUNK]).float().mul(mc).sum().item())
        v_loss_before = b_loss / max(b_tok, 1)
        v_acc_before = b_acc / max(b_tok, 1)
    graft_op.train()
    opt = torch.optim.AdamW(graft_op.parameters(), lr=lr)
    total_steps = max(1, steps)
    for step in range(steps):
        for p in opt.param_groups:
            p["lr"] = lr * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
        for item in train_hiddens:
            h = item["h"].to(device).float()
            labels = item["labels"].to(device)
            mask = item["loss_mask"].to(device)
            if float(mask.sum().item()) == 0.0:
                continue
            opt.zero_grad()
            out = graft_op(h)
            T = h.shape[1]
            ce, kl = torch.zeros((), device=device), torch.zeros((), device=device)
            n_tok = 0
            for i in range(0, T, CHUNK):
                logits = Fn.linear(out[0, i:i + CHUNK], lm_head)
                labels_c = labels[0, i:i + CHUNK]
                mask_c = mask[0, i:i + CHUNK]
                ce = ce + (Fn.cross_entropy(logits, labels_c, reduction="none") * mask_c).sum()
                logp = Fn.log_softmax(logits.float(), dim=-1)
                with torch.no_grad():
                    base_logits = Fn.linear(h[0, i:i + CHUNK].float(), lm_head)
                    logp_b = Fn.log_softmax(base_logits, dim=-1)
                p = logp.exp()
                kl = kl + (p * (logp - logp_b) * mask_c.unsqueeze(-1).to(logp.dtype)).sum()
                n_tok += int(mask_c.sum().item())
            loss = ce / max(n_tok, 1) + kl_beta * kl / max(n_tok, 1)
            loss.backward()
            opt.step()
    graft_op.eval()
    with torch.no_grad():
        a_loss, a_tok, a_acc, kl_sum = 0.0, 0, 0.0, 0.0
        for item in val_hiddens:
            h = item["h"].to(device).float()
            labels = item["labels"].to(device)[0]
            mask = item["loss_mask"].to(device)[0]
            out = graft_op(h)
            T = h.shape[1]
            for i in range(0, T, CHUNK):
                logits = Fn.linear(out[0, i:i + CHUNK].float(), lm_head)
                labels_c = labels[i:i + CHUNK]
                mc = mask[i:i + CHUNK]
                a_loss += float((Fn.cross_entropy(logits, labels_c, reduction="none") * mc).sum().item())
                a_tok += int(mc.sum().item())
                a_acc += float((logits.argmax(-1) == labels_c).float().mul(mc).sum().item())
                logp = Fn.log_softmax(logits.float(), dim=-1)
                base_logits = Fn.linear(h[0, i:i + CHUNK].float(), lm_head)
                logp_b = Fn.log_softmax(base_logits, dim=-1)
                kl_sum += float((logp.exp() * (logp - logp_b) * mc.unsqueeze(-1).to(logp.dtype)).sum().item())
        n = max(a_tok, 1)
        alpha = float(graft_op.learned_alpha.detach().cpu().item()) \
            if hasattr(graft_op, "learned_alpha") else 0.0
        return {
            "val_loss_before": b_loss / max(b_tok, 1),
            "val_loss_after": a_loss / n,
            "val_loss_delta": a_loss / n - b_loss / max(b_tok, 1),
            "val_tok_acc_before": b_acc / max(b_tok, 1),
            "val_tok_acc_after": a_acc / n,
            "val_tok_acc_delta": a_acc / n - b_acc / max(b_tok, 1),
            "mean_val_kl": kl_sum / n,
            "learned_alpha": alpha,
        }


def benchmark_graft_latency(
    graft_op, d_model: int, *, seq_len: int = 1, warmup: int = 10, iters: int = 50,
    base_decode_ms: float = BASE_DECODE_MS, device: str = "cpu",
) -> dict:
    torch = _lazy_torch()
    import time as _time
    graft_op = graft_op.to(device).eval()
    x = torch.randn(1, seq_len, d_model, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            graft_op(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = _time.perf_counter()
        for _ in range(iters):
            graft_op(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed_ms = (_time.perf_counter() - t0) / iters * 1000.0
    ratio = base_decode_ms / (base_decode_ms + elapsed_ms)
    return {"graft_decode_ms": elapsed_ms, "speed_ratio": ratio, "passes_speed_gate": ratio >= SPEED_RATIO_GATE}


def _load_l39_hiddens(base_dir: Path, bundle_dir: Path, max_samples: int = 64):
    torch = _lazy_torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy heavy import
    rows = [json.loads(l) for l in (bundle_dir / "sft.jsonl").read_text().splitlines() if l.strip()]
    model = AutoModelForCausalLM.from_pretrained(
        str(base_dir), torch_dtype=torch.bfloat16, device_map="cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_h, val_h = [], []
    layer_h = {}

    def _hook(_m, _inp, out):
        layer_h["l39"] = (out[0] if isinstance(out, tuple) else out).detach()

    h = model.model.layers[38].register_forward_hook(_hook)
    with torch.no_grad():
        for i, row in enumerate(rows):
            text = str(row.get("conversations") or row.get("text") or row.get("instruction") or "")
            if not text.strip():
                continue
            ids = tok(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(model.device)
            if ids.shape[1] < 2:
                continue
            model.model(ids)
            if "l39" not in layer_h:
                continue
            hidden = layer_h["l39"].float()
            item = {"h": hidden[:, :-1, :].contiguous(), "labels": ids[:, 1:].contiguous(),
                    "loss_mask": torch.ones_like(ids[:, 1:])}
            (train_h if i % 8 != 0 else val_h).append(item)
            if len(train_h) + len(val_h) >= max_samples:
                break
    h.remove()
    lm_head = model.lm_head.weight.detach().float()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return train_h, val_h, lm_head


def run_canary(args: argparse.Namespace) -> dict:
    from cereworld_35b_v33_wave2_local_trainer import Wave2SafetyError, assert_safe_output, validate_gpu0_device_str
    device = validate_gpu0_device_str(args.device)
    out_ckpt = assert_safe_output(Path(args.out_ckpt))
    out_receipt = assert_safe_output(Path(args.out_receipt))
    base_dir = Path(args.base_dir)
    bundle_dir = Path(args.bundle_dir)
    op_cls, elite_name, src_sha = load_graft_operator_class(ARCHIVE_PATH)
    train_h, val_h, lm_head = _load_l39_hiddens(base_dir, bundle_dir)
    d_model = int(lm_head.shape[1])
    from archevolve_code import TokenMixerContract
    graft_op = op_cls(d_model=d_model)
    v = verify_step0_identity_and_causality(graft_op, d_model, device=device)
    if not v["ok"]:
        raise Wave2SafetyError(f"Graft op failed zero-init identity/causality: {v}")
    res = train_and_eval_l39_graft(graft_op, train_h, val_h, lm_head, device=device)
    lat = benchmark_graft_latency(graft_op, d_model, device=device)
    from safetensors.torch import save_file
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: t.contiguous() for k, t in graft_op.state_dict().items()}, str(out_ckpt))
    promoted = bool(v["ok"] and res["val_loss_delta"] < 0 and res["val_tok_acc_delta"] >= 0
                    and lat["speed_ratio"] >= SPEED_RATIO_GATE and res["mean_val_kl"] <= KL_GATE)
    receipt = {
        "schema": "omniworld.cereworld_35b_l39_graft_canary/1",
        "elite_name": elite_name, "src_sha256": src_sha, "d_model": d_model,
        "device": device, "step0_ok": bool(v["ok"]),
        "step0_identity_err": v["step0_identity_err"], "max_causal_leak": v["max_causal_leak"],
        "train_samples": len(train_h), "val_samples": len(val_h), **res,
        "speed_ratio": lat["speed_ratio"], "passes_speed_gate": bool(lat["passes_speed_gate"]),
        "promoted": promoted, "wrong_acc": 0,
    }
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    return receipt


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", default=DEFAULT_BASE)
    ap.add_argument("--bundle-dir", default=DEFAULT_BUNDLE)
    ap.add_argument("--out-ckpt", default="/var/lib/axon-forge/stage/cere-artifacts/l39_graft_canary.safetensors")
    ap.add_argument("--out-receipt", default="/var/lib/axon-forge/eval_reports/l39_graft_canary.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        op_cls, name, sha = load_graft_operator_class(ARCHIVE_PATH)
        v = verify_step0_identity_and_causality(op_cls(d_model=32), 32)
        print(json.dumps({"elite": name, "sha": sha[:12], "step0_ok": v["ok"],
                          "identity_err": v["step0_identity_err"], "causal_leak": v["max_causal_leak"]}))
        return 0
    receipt = run_canary(args)
    print(json.dumps({k: receipt[k] for k in ("promoted", "val_loss_delta", "val_tok_acc_delta", "mean_val_kl", "speed_ratio")}, default=str))
    return 0 if receipt["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
