#!/usr/bin/env python3
"""Train Looped-Qwen3.8-Flash-Next-Coder-v2 (AttnRes-Final + HaltingGate) on exact CERE activations.

Starts losslessly from alesha-pro/Looped-Qwen3.8-Flash-Next (`ckpt_final.safetensors`) and trains:
  1. `attnres_depth.final.{norm.weight, query, gate}`: Inkling-style cross-pass depth attention over
     [h_anchor (L15), h_pass0 (L31 p0), h_pass1 (L31 p1), h_coda (L47)] via exact frozen BF16
     `hyper_connection_mixer` + `lm_head` using Coding DAPO/DPO + Verified Coding SFT anchor.
  2. `halting_gate.{w1, b1, w2, b2}`: Prompt-level learned halting gate supervised by exact oracle
     Δ_loop = NLL_T1 - NLL_T2 on real coding & direct trajectories.

Exports drop-in `/root/models/edits/looped-qwen38-coder-v2/ckpt_coder_v2.safetensors` + `.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_MODEL_DIR = Path("/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-NVFP4")
V1_CKPT_PATH = Path("/root/models/edits/looped-qwen38-v0/ckpt_final.safetensors")
V1_META_PATH = Path("/root/models/edits/looped-qwen38-v0/ckpt_final.json")

HC = 4
HIDDEN = 2560
HC_DIM = HC * HIDDEN
RMS_EPS = 1e-6


class FrozenFinalHead(nn.Module):
    """Exact bit-faithful PyTorch mirror of CERE k3::hc_mix (final_mixer) + lm_head."""

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        super().__init__()
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        f_hc = model_dir / idx["model.language_model.hyper_connection_mixer.hc_norm.weight"]
        f_lm = model_dir / idx["lm_head.weight"]
        with safe_open(str(f_hc), framework="pt", device="cpu") as f:
            w_norm = f.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")
            w_down = f.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
            w_up = f.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
        with safe_open(str(f_lm), framework="pt", device="cpu") as f:
            lm_head = f.get_tensor("lm_head.weight")

        self.register_buffer("w_norm", w_norm.to(device=device, dtype=torch.float32))
        self.register_buffer("w_down", w_down.to(device=device, dtype=torch.float32))
        self.register_buffer("w_up", w_up.to(device=device, dtype=torch.float32))
        self.register_buffer("lm_head", lm_head.to(device=device, dtype=torch.bfloat16))

    def final_mix(self, hyper: torch.Tensor) -> torch.Tensor:
        # hyper: [N, 10240] FP32/BF16 -> mixed: [N, 2560] FP32
        x = hyper.float().view(-1, HC, HIDDEN)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        normed = x * inv_rms * (1.0 + self.w_norm.view(1, HC, HIDDEN))
        normed_flat = normed.view(-1, HC_DIM)
        t = F.silu(F.linear(normed_flat, self.w_down) / float(HC))
        gate = torch.sigmoid(F.linear(t, self.w_up)).view(-1, HC, HIDDEN)
        mixed = (gate * normed).mean(dim=1)
        return mixed

    def token_logprobs(self, hyper: torch.Tensor, targets: torch.Tensor, chunk: int = 64) -> torch.Tensor:
        """Compute exact per-token log P(targets[i] | hyper[i]) cleanly without OOM."""
        mixed = self.final_mix(hyper)  # [N, 2560] FP32
        out = []
        n = mixed.shape[0]
        for s in range(0, n, chunk):
            m = mixed[s : s + chunk].to(torch.bfloat16)
            logits = F.linear(m, self.lm_head).float()  # [c, 248320]
            log_z = torch.logsumexp(logits, dim=-1)
            tgt = targets[s : s + chunk].long()
            tgt_logit = logits.gather(1, tgt.unsqueeze(1)).squeeze(1)
            out.append(tgt_logit - log_z)
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def top1_id(self, hyper_row: torch.Tensor) -> int:
        mixed = self.final_mix(hyper_row.unsqueeze(0)).to(torch.bfloat16)
        logits = F.linear(mixed, self.lm_head).float()
        return int(logits.argmax(dim=-1).item())


class AttnResFinal(nn.Module):
    """Exact PyTorch mirror of loop_adapter.cu::attnres_depth_kernel (n_hist = 4)."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.Parameter(torch.ones(HC_DIM, dtype=torch.float32))
        self.query = nn.Parameter(torch.randn(HC_DIM, dtype=torch.float32) * 0.02)
        self.gate = nn.Parameter(torch.zeros(HC_DIM, dtype=torch.float32))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: [N, 4, 10240] -> [anchor, pass0, pass1, coda]
        n, nh, _ = states.shape
        h = states.float().view(n, nh, HC, HIDDEN)
        inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        h_norm = h * inv_rms * self.norm.view(1, 1, HC, HIDDEN)
        q = self.query.view(1, 1, HC, HIDDEN)
        scores = (h_norm * q).sum(dim=-1) / math.sqrt(HIDDEN)  # [N, nh, 4]
        alpha = F.softmax(scores, dim=1)  # softmax over depth dim
        mix = (alpha.unsqueeze(-1) * h).sum(dim=1).view(n, HC_DIM)
        coda = states[:, -1, :].float()
        return coda + self.gate.view(1, HC_DIM) * mix


class HaltingGate(nn.Module):
    """Exact PyTorch mirror of loop_adapter.cu::halting_probe_kernel (2560 -> 128 -> SiLU -> 1)."""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(hidden, HIDDEN, dtype=torch.float32) * (1.0 / math.sqrt(HIDDEN)))
        self.b1 = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, hyper: torch.Tensor) -> torch.Tensor:
        # hyper: [B, 10240] -> mean over 4 streams -> [B, 2560]
        x_mean = hyper.float().view(-1, HC, HIDDEN).mean(dim=1)
        h = F.silu(F.linear(x_mean, self.w1, self.b1))
        return F.linear(h, self.w2.unsqueeze(0), self.b2).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2-acts", type=Path, required=True)
    ap.add_argument("--t1-acts", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/root/models/edits/looped-qwen38-coder-v2"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dpo-beta", type=float, default=0.25)
    ap.add_argument("--sft-weight", type=float, default=0.25)
    ap.add_argument("--gate-l2", type=float, default=0.05)
    ap.add_argument("--gate-clip", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    t0 = time.perf_counter()

    print(f"[train] Loading frozen final_mixer + lm_head onto {device}...")
    head = FrozenFinalHead(BASE_MODEL_DIR, device).eval()
    for p in head.parameters():
        p.requires_grad_(False)

    print(f"[train] Loading captured activations: {args.t2_acts} and {args.t1_acts}...")
    t2_recs: list[dict[str, Any]] = torch.load(args.t2_acts, map_location="cpu", weights_only=False)
    t1_recs: list[dict[str, Any]] = torch.load(args.t1_acts, map_location="cpu", weights_only=False)

    dapo_pairs = [r for r in t2_recs if r["kind"] == "dapo_pair"]
    direct_recs = [r for r in t2_recs if r["kind"] == "direct_sft"]
    t1_by_id = {r["pair_id"]: r["chosen"] for r in t1_recs}
    print(f"[train] Loaded {len(dapo_pairs)} DAPO pairs, {len(direct_recs)} direct SFT, {len(t1_by_id)} T=1 oracle seqs")

    # ---- Step 1: Precompute exact v1 (ref) log-probs & exact T=1 vs T=2 oracle deltas ----
    print("[train] Computing exact reference v1 (T=2) and stock (T=1) log-probs...")
    with torch.no_grad():
        for p in dapo_pairs:
            for side in ("chosen", "rejected"):
                item = p[side]
                coda = item["resp_acts"][:, -1, :].to(device)
                tgt = item["targets"].to(device)
                lp = head.token_logprobs(coda, tgt)
                item["ref_logp_sum"] = float(lp.sum().item())
                item["ref_nll_mean"] = float(-lp.mean().item())

        halt_X: list[torch.Tensor] = []
        halt_delta: list[float] = []
        halt_is_direct: list[int] = []

        # Collect T=1 vs T=2 deltas on DAPO chosen + direct chosen
        all_for_halt = [(p["pair_id"], p["chosen"], 0) for p in dapo_pairs] + [
            (d["pair_id"], d["chosen"], 1) for d in direct_recs
        ]
        for pid, item_t2, is_dir in all_for_halt:
            if pid not in t1_by_id:
                continue
            item_t1 = t1_by_id[pid]
            n_min = min(item_t2["targets"].shape[0], item_t1["targets"].shape[0])
            if n_min < 2:
                continue
            coda2 = item_t2["resp_acts"][:n_min, -1, :].to(device)
            coda1 = item_t1["resp_acts"][:n_min, -1, :].to(device)
            tgt = item_t2["targets"][:n_min].to(device)
            nll2 = float((-head.token_logprobs(coda2, tgt)).mean().item())
            nll1 = float((-head.token_logprobs(coda1, tgt)).mean().item())
            # Δ_loop = NLL_T1 - NLL_T2 (> 0 means T=2 beat T=1!)
            delta = nll1 - nll2
            # Prompt-end pass-0 state (index 1 in [anchor, pass0, pass1, coda])
            halt_X.append(item_t2["prompt_end_act"][1].float())
            halt_delta.append(delta)
            halt_is_direct.append(is_dir)

    d_arr = np.array(halt_delta)
    dir_arr = np.array(halt_is_direct)
    print(
        f"[oracle] N={len(d_arr)} seqs | overall Δ_loop (NLL_T1-NLL_T2): mean={d_arr.mean():+.4f} median={np.median(d_arr):+.4f} "
        f"| coding_dapo mean={d_arr[dir_arr==0].mean():+.4f} | direct mean={d_arr[dir_arr==1].mean():+.4f}"
    )

    # ---- Step 2: Train AttnResFinal with Coding DAPO/DPO + SFT anchor (15% val split) ----
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(dapo_pairs))
    n_val = max(12, int(len(dapo_pairs) * 0.15))
    val_pairs = [dapo_pairs[i] for i in perm[:n_val]]
    trn_pairs = [dapo_pairs[i] for i in perm[n_val:]]

    attnres = AttnResFinal().to(device)

    @torch.no_grad()
    def eval_pairs(pairs: list[dict[str, Any]]) -> dict[str, float]:
        wins = 0
        margins = []
        nlls = []
        for p in pairs:
            c, r = p["chosen"], p["rejected"]
            hc = attnres(c["resp_acts"].to(device))
            hr = attnres(r["resp_acts"].to(device))
            lpc = head.token_logprobs(hc, c["targets"].to(device))
            lpr = head.token_logprobs(hr, r["targets"].to(device))
            mc = float(lpc.mean().item())
            mr = float(lpr.mean().item())
            # Normalized margin & raw sum margin
            dpo_m = (float(lpc.sum().item()) - c["ref_logp_sum"]) - (float(lpr.sum().item()) - r["ref_logp_sum"])
            if mc > mr:
                wins += 1
            margins.append(mc - mr)
            nlls.append(-mc)
        return {
            "pref_acc": wins / max(1, len(pairs)),
            "mean_margin": float(np.mean(margins)),
            "chosen_nll": float(np.mean(nlls)),
            "gate_rms": float(attnres.gate.pow(2).mean().sqrt().item()),
            "gate_max": float(attnres.gate.abs().max().item()),
        }

    base_val = eval_pairs(val_pairs)
    base_trn = eval_pairs(trn_pairs)
    print(
        f"[attnres] Baseline v1 (gate=0): trn_acc={base_trn['pref_acc']:.3f} margin={base_trn['mean_margin']:+.4f} "
        f"nll={base_trn['chosen_nll']:.4f} | val_acc={base_val['pref_acc']:.3f} margin={base_val['mean_margin']:+.4f} "
        f"nll={base_val['chosen_nll']:.4f}"
    )

    opt = torch.optim.AdamW(
        [
            {"params": [attnres.gate], "lr": args.lr, "weight_decay": 0.0},
            {"params": [attnres.query, attnres.norm], "lr": args.lr * 1.5, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * max(1, len(trn_pairs) // 4))

    best_score = base_val["mean_margin"] - 0.15 * base_val["chosen_nll"]
    best_state = {k: v.detach().cpu().clone() for k, v in attnres.state_dict().items()}
    best_val = dict(base_val)
    accum = 4

    for ep in range(1, args.epochs + 1):
        attnres.train()
        order = rng.permutation(len(trn_pairs))
        opt.zero_grad()
        ep_loss = 0.0
        for step_idx, idx in enumerate(order):
            p = trn_pairs[idx]
            c, r = p["chosen"], p["rejected"]
            hc = attnres(c["resp_acts"].to(device))
            hr = attnres(r["resp_acts"].to(device))
            lpc = head.token_logprobs(hc, c["targets"].to(device))
            lpr = head.token_logprobs(hr, r["targets"].to(device))

            # Length-normalized DPO / SimPO-anchored preference delta (prevents length hacking!)
            delta_c = lpc.mean() - (-c["ref_nll_mean"])
            delta_r = lpr.mean() - (-r["ref_nll_mean"])
            loss_dpo = -F.logsigmoid(args.dpo_beta * 25.0 * (delta_c - delta_r))
            loss_sft = -lpc.mean()
            loss_reg = args.gate_l2 * attnres.gate.pow(2).mean()
            loss = (loss_dpo + args.sft_weight * loss_sft + loss_reg) / accum
            loss.backward()
            ep_loss += float(loss.item()) * accum

            if (step_idx + 1) % accum == 0 or (step_idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(attnres.parameters(), 1.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    attnres.gate.clamp_(-args.gate_clip, args.gate_clip)
                opt.zero_grad()

        attnres.eval()
        vm = eval_pairs(val_pairs)
        score = vm["mean_margin"] - 0.15 * vm["chosen_nll"]
        marker = ""
        if score > best_score and vm["chosen_nll"] <= base_val["chosen_nll"] + 0.05:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in attnres.state_dict().items()}
            best_val = dict(vm)
            marker = " *BEST*"
        print(
            f"[attnres] ep {ep}/{args.epochs} loss={ep_loss/len(trn_pairs):.4f} | "
            f"val_acc={vm['pref_acc']:.3f} margin={vm['mean_margin']:+.4f} nll={vm['chosen_nll']:.4f} "
            f"gate_rms={vm['gate_rms']:.4f} max={vm['gate_max']:.4f}{marker}",
            flush=True,
        )

    attnres.load_state_dict(best_state)
    final_trn = eval_pairs(trn_pairs)
    print(
        f"[attnres] SELECTED BEST: trn_acc={final_trn['pref_acc']:.3f} ({final_trn['mean_margin']:+.4f}) "
        f"| val_acc={best_val['pref_acc']:.3f} ({best_val['mean_margin']:+.4f}, nll={best_val['chosen_nll']:.4f} vs base {base_val['chosen_nll']:.4f})"
    )

    # ---- Step 3: Train Prompt-Level HaltingGate on Exact Oracle Δ_loop = NLL_T1 - NLL_T2 ----
    X_all = torch.stack(halt_X, dim=0)  # [M, 10240]
    # Label 1 = HALT (T=1 is >= T=2 or negligible gain < median/threshold); Label 0 = LOOP (T=2 helps!)
    # Use a balanced threshold: Δ_loop <= 0.015 => halt (T=1), Δ_loop > 0.015 => loop (T=2)
    tau_oracle = float(np.percentile(d_arr, 40))
    tau_oracle = max(0.005, min(0.05, tau_oracle))
    y_all = torch.tensor((d_arr <= tau_oracle).astype(np.float32))
    print(f"[halt] Oracle Δ_loop threshold={tau_oracle:.4f} -> halt_pos_rate={y_all.mean().item():.3f} (N={len(y_all)})")

    h_perm = rng.permutation(len(X_all))
    h_val = max(16, int(len(X_all) * 0.2))
    Xh_val, yh_val = X_all[h_perm[:h_val]].to(device), y_all[h_perm[:h_val]].to(device)
    Xh_trn, yh_trn = X_all[h_perm[h_val:]].to(device), y_all[h_perm[h_val:]].to(device)

    hgate = HaltingGate(hidden=128).to(device)
    hopt = torch.optim.AdamW(hgate.parameters(), lr=1e-3, weight_decay=2e-2)
    best_h_acc = 0.0
    best_h_state = {k: v.detach().cpu().clone() for k, v in hgate.state_dict().items()}
    best_h_thresh = 0.5

    for ep in range(1, 41):
        hgate.train()
        idx_p = torch.randperm(len(Xh_trn), device=device)
        for s in range(0, len(Xh_trn), 32):
            b = idx_p[s : s + 32]
            logits = hgate(Xh_trn[b])
            loss = F.binary_cross_entropy_with_logits(logits, yh_trn[b])
            hopt.zero_grad()
            loss.backward()
            hopt.step()
        hgate.eval()
        with torch.no_grad():
            probs = torch.sigmoid(hgate(Xh_val)).cpu().numpy()
            yt = yh_val.cpu().numpy()
            for th in np.linspace(0.35, 0.70, 15):
                acc = float(((probs >= th) == (yt >= 0.5)).mean())
                if acc > best_h_acc:
                    best_h_acc = acc
                    best_h_thresh = float(th)
                    best_h_state = {k: v.detach().cpu().clone() for k, v in hgate.state_dict().items()}

    hgate.load_state_dict(best_h_state)
    with torch.no_grad():
        val_probs = torch.sigmoid(hgate(Xh_val)).cpu().numpy()
        val_halt_rate = float((val_probs >= best_h_thresh).mean())
    print(f"[halt] Best val acc={best_h_acc:.3f} at threshold={best_h_thresh:.3f} (val halt_rate={val_halt_rate:.3f})")

    # ---- Step 4: Merge onto v1 ckpt_final.safetensors & export v2 checkpoint ----
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v1_tensors = load_file(str(V1_CKPT_PATH))
    v1_tensors["attnres_depth.final.norm.weight"] = best_state["norm"].contiguous().to(torch.float32)
    v1_tensors["attnres_depth.final.query"] = best_state["query"].contiguous().to(torch.float32)
    v1_tensors["attnres_depth.final.gate"] = best_state["gate"].contiguous().to(torch.float32)
    v1_tensors["halting_gate.w1"] = best_h_state["w1"].contiguous().to(torch.float32)
    v1_tensors["halting_gate.b1"] = best_h_state["b1"].contiguous().to(torch.float32)
    v1_tensors["halting_gate.w2"] = best_h_state["w2"].contiguous().to(torch.float32)
    v1_tensors["halting_gate.b2"] = best_h_state["b2"].contiguous().to(torch.float32)

    out_st = args.out_dir / "ckpt_coder_v2.safetensors"
    save_file(v1_tensors, str(out_st))

    meta = json.loads(V1_META_PATH.read_text())
    meta["coder_v2"] = {
        "base_adapter": str(V1_CKPT_PATH),
        "n_dapo_pairs": len(dapo_pairs),
        "n_direct_sft": len(direct_recs),
        "n_oracle_seqs": len(d_arr),
        "oracle_delta_loop_mean": float(d_arr.mean()),
        "oracle_delta_loop_coding_mean": float(d_arr[dir_arr == 0].mean()),
        "oracle_delta_loop_direct_mean": float(d_arr[dir_arr == 1].mean()),
        "attnres_final_base_val": base_val,
        "attnres_final_best_val": best_val,
        "attnres_final_trn": final_trn,
        "halting_val_acc": best_h_acc,
        "halting_threshold": best_h_thresh,
        "halting_val_rate": val_halt_rate,
        "train_wall_s": round(time.perf_counter() - t0, 1),
    }
    out_json = args.out_dir / "ckpt_coder_v2.json"
    out_json.write_text(json.dumps(meta, indent=2) + "\n")
    mb = out_st.stat().st_size / (1024 * 1024)
    print(f"[done] Exported {out_st} ({len(v1_tensors)} tensors, {mb:.1f} MB) + {out_json} in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
