#!/usr/bin/env python3
"""ArchEvolve Real-Telemetry Stage-3 Benchmarks & REM Paper-to-Operator Synthesizer.

Closes two Outer-Loop / proxy-overfitting gaps:
1. Real-Telemetry Stage-3 Benchmarks (`eval_stage3_real_telemetry`):
   - `verifier`  -> scored on real `/var/lib/axon-forge/telemetry/dual_review_history.jsonl`
   - `router`    -> scored on real `/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl`
   - `surrogate` -> scored on real `/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json`
2. REM Paper-to-Candidate Operator Synthesizer (`synthesize_rem_paper_candidates`):
   - Turns top code-backed proposals from `/var/lib/cere-tkg/proposed_experiments.jsonl`
     into valid, 100% causal `TokenMixerContract` Python modules inside `--candidate-dir`.

Pure CPU or GPU-0 only; NEVER touches GPU 1 or frozen baselines.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from archevolve_code import (  # noqa: E402
    TokenMixerContract,
    compile_candidate_source,
    run_stage0_contract_gate,
)

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_PROPOSED_EXPERIMENTS = Path("/var/lib/cere-tkg/proposed_experiments.jsonl")
DEFAULT_REM_CANDIDATE_DIR = DEFAULT_TELEMETRY_DIR / "archevolve_rem_candidates"

SUPPORTED_REAL_STAGE3_DOMAINS = ("verifier", "router", "surrogate")

VALID_ARCHEVOLVE_DOMAINS = frozenset({
    "llm", "world", "verifier", "surrogate", "router", "encoder", "diffusion",
    "control", "timeseries", "graph", "codec", "pde_field", "causal_uplift",
    "formal_prover", "hypernet", "image_2d_dit", "video_av_dit", "speech_duplex",
    "music_sfx", "geom_3d_motion", "vla_action_gen", "structured_gen",
    "tabular_synth_gen", "bio_materials_gen", "genomic_seq", "human_tom",
    "physio_ode", "neuro_spiking", "virtual_cell",
})


def _ensure_safe_path(path: Path) -> Path:
    if str(path).endswith("_baseline.json"):
        raise ValueError(f"Refusing to write frozen baseline: {path}")
    if path.is_symlink():
        raise ValueError(f"Refusing symlink target: {path}")
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    _ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_jsonl(path: Path, max_rows: int = 5000) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    try:
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def _hash_unit(text: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{text}".encode("utf-8", errors="replace")).digest()
    return int.from_bytes(digest[:4], "big") / float(1 << 32)


def _modulate_sequence(vec8: List[float], seq_len: int = 8) -> List[List[float]]:
    """Expand an 8-dim feature vector into a deterministic [seq_len, 8] causal token sequence."""
    out: List[List[float]] = []
    for t in range(seq_len):
        phase = (t + 1) / float(seq_len)
        row = [
            float(v) * (0.65 + 0.35 * math.sin(phase * math.pi * (j + 1) * 0.5))
            for j, v in enumerate(vec8)
        ]
        out.append(row)
    return out


def _roc_auc(probs: List[float], labels: List[float]) -> float:
    pos = [p for p, y in zip(probs, labels) if y >= 0.5]
    neg = [p for p, y in zip(probs, labels) if y < 0.5]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def _ece(probs: List[float], labels: List[float], bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 1.0
    total = 0.0
    for b in range(bins):
        lo = b / float(bins)
        hi = (b + 1) / float(bins)
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == bins - 1 and p == hi)]
        if not idx:
            continue
        avg_p = sum(probs[i] for i in idx) / len(idx)
        avg_y = sum(labels[i] for i in idx) / len(idx)
        total += (len(idx) / float(n)) * abs(avg_p - avg_y)
    return total


def _rankdata(vals: List[float]) -> List[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _spearman(preds: List[float], targets: List[float]) -> float:
    n = len(preds)
    if n < 2:
        return 0.0
    rp = _rankdata(preds)
    rt = _rankdata(targets)
    mp = sum(rp) / n
    mt = sum(rt) / n
    num = sum((a - mp) * (b - mt) for a, b in zip(rp, rt))
    dp = math.sqrt(sum((a - mp) ** 2 for a in rp))
    dt = math.sqrt(sum((b - mt) ** 2 for b in rt))
    if dp <= 1e-12 or dt <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dp * dt)))


def _build_verifier_dataset(telemetry_dir: Path) -> Tuple[List[List[List[float]]], List[float]]:
    rows = _read_jsonl(telemetry_dir / "dual_review_history.jsonl")
    xs: List[List[List[float]]] = []
    ys: List[float] = []
    for r in rows:
        nv = str(r.get("neon_verdict") or "").upper()
        if nv not in ("APPROVE", "CHANGES_REQUESTED"):
            continue
        diff_b = float(r.get("diff_bytes") or 0.0)
        static_ok = 1.0 if r.get("static_ok") is True else 0.0
        verify_ok = 1.0 if r.get("verify_ok") is True else 0.0
        lv = str(r.get("local_raw_verdict") or r.get("local_verdict") or "").upper()
        loc_app = 1.0 if lv == "APPROVE" else 0.0
        loc_cr = 1.0 if lv == "CHANGES_REQUESTED" else 0.0
        loc_ms = float(r.get("local_latency_ms") or 0.0)
        sm = r.get("smallmodel_shadow") if isinstance(r.get("smallmodel_shadow"), dict) else {}
        probs = sm.get("probs") if isinstance(sm.get("probs"), dict) else {}
        sm_p = float(probs.get("APPROVE", 0.5)) if sm.get("available") else 0.5
        sm_c = float(sm.get("confidence", 0.5)) if sm.get("available") else 0.5
        feat = [
            math.log1p(max(0.0, diff_b)) / 12.0,
            static_ok,
            verify_ok,
            loc_app,
            loc_cr,
            math.log1p(max(0.0, loc_ms)) / 10.0,
            max(0.0, min(1.0, sm_p)),
            max(0.0, min(1.0, sm_c)),
        ]
        xs.append(_modulate_sequence(feat))
        ys.append(1.0 if nv == "APPROVE" else 0.0)
    return xs, ys


def _build_router_dataset(telemetry_dir: Path) -> Tuple[List[List[List[float]]], List[float]]:
    rows = _read_jsonl(telemetry_dir / "micode_first_receipts.jsonl")
    xs: List[List[List[float]]] = []
    ys: List[float] = []
    for r in rows:
        if r.get("event") not in (None, "micode_run"):
            continue
        lr_val = r.get("local_resolved")
        if lr_val not in (True, False):
            continue
        dom = str(r.get("domain") or "unknown")
        tc = str(r.get("task_class") or "unknown")
        prompt = str(r.get("prompt") or "")
        tkg_hits = float(r.get("coding_super_tkg_hits") or 0.0)
        repo_hits = float(r.get("repo_tkg_boost_hits") or 0.0)
        eff_to = float(r.get("effective_timeout_s") or 300.0)
        ps = r.get("cereworld_prescreen") if isinstance(r.get("cereworld_prescreen"), dict) else {}
        ps_p = float(ps.get("pass_prob", 0.5)) if ps else 0.5
        feat = [
            1.0 if tc == "greenfield_large" else 0.0,
            _hash_unit(dom, "dom0"),
            _hash_unit(dom, "dom1"),
            math.log1p(len(prompt)) / 10.0,
            math.log1p(max(0.0, tkg_hits)) / 4.0,
            max(0.0, min(1.0, ps_p)),
            math.log1p(max(0.0, eff_to)) / 7.0,
            math.log1p(max(0.0, repo_hits)) / 4.0,
        ]
        xs.append(_modulate_sequence(feat))
        ys.append(1.0 if lr_val is True else 0.0)
    return xs, ys


def _build_surrogate_dataset(telemetry_dir: Path) -> Tuple[List[List[List[float]]], List[float]]:
    elites_path = telemetry_dir / "ARCHEVOLVE_MAP_ELITES.json"
    if not elites_path.is_file():
        return [], []
    try:
        doc = json.loads(elites_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return [], []
    elites = doc.get("elites") or (doc.get("map_elites") or {}).get("elites") or []
    xs: List[List[List[float]]] = []
    ys: List[float] = []
    for e in elites:
        if not isinstance(e, dict):
            continue
        dom = str(e.get("domain") or "unknown")
        name = str(e.get("name") or "").lower()
        mut = str(e.get("mutation") or "").lower()
        sig = f"{name} {mut}"
        kv = float(e.get("kv_bytes_per_token") or 0.0)
        stage = float(e.get("stage_reached") or 1.0)
        try:
            iso = float(e.get("iso_score") or 0.0)
        except (TypeError, ValueError):
            continue
        feat = [
            _hash_unit(dom, "dom0"),
            _hash_unit(dom, "dom1"),
            math.log1p(max(0.0, kv)) / 10.0,
            1.0 if "householder" in sig else 0.0,
            1.0 if "mish" in sig else 0.0,
            1.0 if "resid_damp" in sig else 0.0,
            1.0 if "gru" in sig else 0.0,
            min(1.0, max(0.0, stage / 3.0)),
        ]
        xs.append(_modulate_sequence(feat))
        ys.append(math.log1p(max(0.0, iso)))
    return xs, ys


class _TelemetryStage3Head(nn.Module):
    def __init__(self, op_cls: Any, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.proj_in = nn.Linear(8, d_model)
        try:
            self.op = op_cls(d_model=d_model, n_heads=n_heads)
        except TypeError:
            self.op = op_cls(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        h = self.norm(self.op(h))
        return self.head(h.mean(dim=1)).squeeze(-1)


def eval_stage3_real_telemetry(
    domain: str,
    op_cls: Any,
    *,
    device: torch.device,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    d_model: int = 64,
    steps: int = 25,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate a candidate operator on real host telemetry for verifier/router/surrogate."""
    if domain not in SUPPORTED_REAL_STAGE3_DOMAINS:
        return {"skipped": True, "reason": "unsupported_domain", "domain": domain}

    if domain == "verifier":
        xs_list, ys_list = _build_verifier_dataset(telemetry_dir)
    elif domain == "router":
        xs_list, ys_list = _build_router_dataset(telemetry_dir)
    else:
        xs_list, ys_list = _build_surrogate_dataset(telemetry_dir)

    n_total = len(xs_list)
    if n_total < 16:
        return {"skipped": True, "reason": "insufficient_samples", "domain": domain, "n_samples": n_total}

    is_binary = domain in ("verifier", "router")
    if is_binary:
        pos_idx = [i for i, y in enumerate(ys_list) if y >= 0.5]
        neg_idx = [i for i, y in enumerate(ys_list) if y < 0.5]
        if len(pos_idx) < 4 or len(neg_idx) < 4:
            return {"skipped": True, "reason": "single_class_or_sparse", "domain": domain, "n_samples": n_total}
        val_p = max(1, int(len(pos_idx) * 0.2))
        val_n = max(1, int(len(neg_idx) * 0.2))
        val_idx = pos_idx[-val_p:] + neg_idx[-val_n:]
        tr_idx = pos_idx[:-val_p] + neg_idx[:-val_n]
    else:
        n_val = max(3, int(n_total * 0.2))
        perm_all = sorted(
            range(n_total),
            key=lambda i: hashlib.sha256(f"{seed}:surrogate:{i}".encode("utf-8")).hexdigest(),
        )
        val_idx = perm_all[:n_val]
        tr_idx = perm_all[n_val:]

    x_tr = torch.tensor([xs_list[i] for i in tr_idx], dtype=torch.float32, device=device)
    y_tr = torch.tensor([ys_list[i] for i in tr_idx], dtype=torch.float32, device=device)
    x_va = torch.tensor([xs_list[i] for i in val_idx], dtype=torch.float32, device=device)
    y_va = torch.tensor([ys_list[i] for i in val_idx], dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    model = _TelemetryStage3Head(op_cls, d_model=d_model, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    batch_size = min(128, max(8, x_tr.shape[0]))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for _ in range(max(1, int(steps))):
        perm = torch.randperm(x_tr.shape[0], generator=gen)[:batch_size].to(device)
        bx, by = x_tr[perm], y_tr[perm]
        opt.zero_grad(set_to_none=True)
        out = model(bx)
        if is_binary:
            loss = F.binary_cross_entropy_with_logits(out, by)
        else:
            loss = F.smooth_l1_loss(out, by)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        va_out = model(x_va)
        if not torch.isfinite(va_out).all():
            return {
                "skipped": False,
                "domain": domain,
                "non_finite": True,
                "n_train": len(tr_idx),
                "n_val": len(val_idx),
                "iso_score": 0.0,
            }
        if is_binary:
            probs = torch.sigmoid(va_out).detach().cpu().tolist()
            labels = y_va.detach().cpu().tolist()
            auc = _roc_auc(probs, labels)
            ece = _ece(probs, labels)
            preds = [1.0 if p >= 0.5 else 0.0 for p in probs]
            acc = sum(1 for pr, y in zip(preds, labels) if pr == y) / max(1, len(labels))
            res: Dict[str, Any] = {
                "skipped": False,
                "domain": domain,
                "n_train": len(tr_idx),
                "n_val": len(val_idx),
                "val_roc_auc": round(auc, 4),
                "val_ece": round(ece, 4),
                "val_acc": round(acc, 4),
            }
            if domain == "verifier":
                fa = sum(1 for pr, y in zip(preds, labels) if pr >= 0.5 and y < 0.5)
                fa_rate = fa / max(1, len(labels))
                iso = auc * 20.0 * max(0.05, 1.0 - ece) * max(0.05, 1.0 - fa_rate)
                res["val_false_approve_rate"] = round(fa_rate, 4)
                res["iso_score"] = round(iso, 4)
            else:
                iso = auc * 20.0 * max(0.05, 1.0 - ece)
                res["iso_score"] = round(iso, 4)
            return res

        preds = va_out.detach().cpu().tolist()
        targets = y_va.detach().cpu().tolist()
        mse = sum((a - b) ** 2 for a, b in zip(preds, targets)) / max(1, len(targets))
        rho = _spearman(preds, targets)
        iso = max(0.0, (rho + 1.0) * 10.0 / (1.0 + mse))
        return {
            "skipped": False,
            "domain": domain,
            "n_train": len(tr_idx),
            "n_val": len(val_idx),
            "val_mse": round(mse, 5),
            "val_spearman": round(rho, 4),
            "iso_score": round(iso, 4),
        }


# ---------------------------------------------------------------------------
# REM Paper-to-Candidate Operator Synthesizer
# ---------------------------------------------------------------------------

def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(text)).strip("_").lower()[:48] or "paper"


def _pick_domain_for_paper(rec: Dict[str, Any]) -> str:
    for d in rec.get("archevolve_domains") or []:
        ds = str(d).strip().lower()
        if ds in VALID_ARCHEVOLVE_DOMAINS:
            return ds
    blob = f"{rec.get('title') or ''} {rec.get('hypothesis') or ''}".lower()
    keyword_map = (
        ("robot", "vla_action_gen"),
        ("vla", "vla_action_gen"),
        ("lean", "formal_prover"),
        ("prover", "formal_prover"),
        ("theorem", "formal_prover"),
        ("diffusion", "diffusion"),
        ("world", "world"),
        ("speech", "speech_duplex"),
        ("audio", "music_sfx"),
        ("spiking", "neuro_spiking"),
        ("cell", "virtual_cell"),
        ("genom", "genomic_seq"),
        ("code", "verifier"),
        ("verif", "verifier"),
    )
    for kw, dom in keyword_map:
        if kw in blob:
            return dom
    return "llm"


def _render_rem_operator_source(rec: Dict[str, Any], domain: str) -> str:
    pid = str(rec.get("paper_id") or "unknown").replace('"""', "'''")
    exp_id = str(rec.get("experiment_id") or "rem").replace('"""', "'''")
    title = str(rec.get("title") or "").replace('"""', "'''")[:160]
    code_url = str(rec.get("code_url") or "").replace('"""', "'''")
    h = int.from_bytes(hashlib.sha256(f"{exp_id}:{pid}".encode("utf-8")).digest()[:4], "big")
    resid_alpha = round(0.45 + (h % 35) / 100.0, 2)
    hh_scale = round(0.18 + ((h >> 8) % 25) / 100.0, 2)
    kernel_sz = 3 if (h & 1) == 0 else 5
    use_damped_gate = domain in ("verifier", "router", "surrogate", "causal_uplift", "human_tom")
    op_kind = "rem_paper_damped_mixer" if use_damped_gate else "rem_paper_householder_conv_mixer"
    return f'''"""Auto-synthesized ArchEvolve candidate from REM proposal.

experiment_id: {exp_id}
paper_id: {pid}
title: {title}
code_url: {code_url}
"""


class CandidateOperator(TokenMixerContract):
    domain_mode = {domain!r}
    operator_kind = {op_kind!r}
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.kernel_size = {kernel_sz}
        self.sigreg_weight = 0.005
        self.norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size={kernel_sz}, groups=d_model)
        self.gate_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.hh_v1 = nn.Parameter(torch.randn(d_model))
        self.hh_v2 = nn.Parameter(torch.randn(d_model))
        self.hh_scale = nn.Parameter(torch.full((1,), {hh_scale}))
        self.resid_alpha = nn.Parameter(torch.full((1,), {resid_alpha}))

    def kv_bytes_per_token(self) -> int:
        return int(self.d_model * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        # Strictly causal left-padded depthwise conv + Mish activation
        h_t = h.transpose(1, 2)
        h_pad = F.pad(h_t, (self.kernel_size - 1, 0))
        c = F.mish(self.dw_conv(h_pad).transpose(1, 2))
        g = torch.sigmoid(self.gate_proj(F.mish(h)))
        d = self.out_proj(c * g)
        # Exact O(d) 2-reflection Householder orthogonal rotation
        v1 = F.normalize(self.hh_v1, dim=-1, eps=1e-6)
        v2 = F.normalize(self.hh_v2, dim=-1, eps=1e-6)
        r = d - 2.0 * (d * v1).sum(dim=-1, keepdim=True) * v1
        r = r - 2.0 * (r * v2).sum(dim=-1, keepdim=True) * v2
        mixed = self.hh_scale * r + (1.0 - self.hh_scale) * d
        return x + torch.sigmoid(self.resid_alpha) * mixed
'''


def synthesize_rem_paper_candidates(
    *,
    proposed_experiments_path: Path = DEFAULT_PROPOSED_EXPERIMENTS,
    candidate_out_dir: Path = DEFAULT_REM_CANDIDATE_DIR,
    max_candidates: int = 5,
) -> Dict[str, Any]:
    """Turn top proposed REM paper experiments into valid TokenMixerContract .py files."""
    rows = _read_jsonl(proposed_experiments_path)
    proposed = [r for r in rows if str(r.get("status") or "proposed") == "proposed"]
    # Prefer highest priority_score and code-backed papers first.
    proposed.sort(
        key=lambda r: (
            1 if str(r.get("code_url") or "").strip() else 0,
            float(r.get("priority_score") or 0.0),
        ),
        reverse=True,
    )
    candidate_out_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    skipped_existing = 0

    for rec in proposed:
        if len(written) >= max(0, int(max_candidates)):
            break
        pid = str(rec.get("paper_id") or rec.get("experiment_id") or "")
        if not pid:
            continue
        dom = _pick_domain_for_paper(rec)
        fname = f"rem_{dom}_{_slug(pid)}.py"
        fpath = candidate_out_dir / fname
        if fpath.exists():
            skipped_existing += 1
            continue
        src = _render_rem_operator_source(rec, dom)
        ast.parse(src)
        _atomic_write_text(fpath, src)
        written.append(str(fpath))

    total_files = len([p for p in candidate_out_dir.glob("*.py") if p.is_file()])
    return {
        "schema": "axon.archevolve.rem_paper_synthesizer/1",
        "written": written,
        "skipped_existing": skipped_existing,
        "total_files": total_files,
        "candidate_dir": str(candidate_out_dir),
    }


def _self_test() -> int:
    class _MinimalCausalOp(TokenMixerContract):
        domain_mode = "verifier"
        operator_kind = "test_op"
        is_causal = True

        def __init__(self, d_model: int, n_heads: int = 4):
            super().__init__(d_model, n_heads)
            self.fc = nn.Linear(d_model, d_model)

        def kv_bytes_per_token(self) -> int:
            return self.d_model * 2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.3 * F.mish(self.fc(x))

    class Stage3TelemetryTest(unittest.TestCase):
        def test_real_telemetry_stage3_and_rem_synthesizer(self) -> None:
            dev = torch.device("cpu")
            with tempfile.TemporaryDirectory(prefix="ae_s3_tel_") as td:
                root = Path(td)
                tel = root / "telemetry"
                tel.mkdir()

                # Synthetic dual_review_history.jsonl (40 rows, separable)
                dr_rows = []
                for i in range(40):
                    good = (i % 2 == 0)
                    dr_rows.append({
                        "diff_bytes": 1200 if good else 9000,
                        "static_ok": True,
                        "verify_ok": good,
                        "local_raw_verdict": "APPROVE" if good else "CHANGES_REQUESTED",
                        "local_latency_ms": 900.0,
                        "neon_verdict": "APPROVE" if good else "CHANGES_REQUESTED",
                        "smallmodel_shadow": {
                            "available": True,
                            "confidence": 0.85,
                            "probs": {"APPROVE": 0.85 if good else 0.15},
                        },
                    })
                (tel / "dual_review_history.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in dr_rows) + "\n", encoding="utf-8"
                )

                # Synthetic micode_first_receipts.jsonl (40 rows)
                mc_rows = []
                for i in range(40):
                    ok = (i % 2 == 0)
                    mc_rows.append({
                        "event": "micode_run",
                        "local_resolved": ok,
                        "domain": "rsi_tooling" if ok else "rust_compiler",
                        "task_class": "surgical_edit" if ok else "greenfield_large",
                        "prompt": "fix tiny bug" if ok else "x" * 1500,
                        "coding_super_tkg_hits": 2 if ok else 0,
                        "repo_tkg_boost_hits": 3,
                        "effective_timeout_s": 300 if ok else 90,
                        "cereworld_prescreen": {"pass_prob": 0.8 if ok else 0.2},
                    })
                (tel / "micode_first_receipts.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in mc_rows) + "\n", encoding="utf-8"
                )

                # Synthetic ARCHEVOLVE_MAP_ELITES.json (24 elites)
                elites = []
                for i in range(24):
                    hh = (i % 2 == 0)
                    elites.append({
                        "name": f"op_householder_{i}" if hh else f"op_plain_{i}",
                        "domain": "llm" if (i % 3 == 0) else "verifier",
                        "mutation": "struct_mish_swap" if hh else "noop",
                        "kv_bytes_per_token": 128,
                        "stage_reached": 2 if hh else 1,
                        "iso_score": 25.0 + i * 0.2 if hh else 5.0 + i * 0.1,
                    })
                (tel / "ARCHEVOLVE_MAP_ELITES.json").write_text(
                    json.dumps({"elites": elites}), encoding="utf-8"
                )

                v_res = eval_stage3_real_telemetry("verifier", _MinimalCausalOp, device=dev, telemetry_dir=tel, d_model=32, steps=10)
                r_res = eval_stage3_real_telemetry("router", _MinimalCausalOp, device=dev, telemetry_dir=tel, d_model=32, steps=10)
                s_res = eval_stage3_real_telemetry("surrogate", _MinimalCausalOp, device=dev, telemetry_dir=tel, d_model=32, steps=10)
                self.assertFalse(v_res["skipped"])
                self.assertFalse(r_res["skipped"])
                self.assertFalse(s_res["skipped"])
                self.assertTrue(0.0 <= v_res["val_roc_auc"] <= 1.0)
                self.assertTrue(0.0 <= v_res["val_ece"] <= 1.0)
                self.assertTrue(0.0 <= r_res["val_roc_auc"] <= 1.0)
                self.assertTrue(-1.0 <= s_res["val_spearman"] <= 1.0)

                # Synthetic proposed_experiments.jsonl -> REM candidates -> Stage 0 gate!
                prop_path = root / "proposed_experiments.jsonl"
                props = [
                    {
                        "experiment_id": "REM-2026-12-14-arxiv-2612-00001",
                        "paper_id": "arxiv:2612.00001",
                        "title": "Householder Orthogonal World Mixers",
                        "archevolve_domains": ["world"],
                        "code_url": "https://github.com/example/world",
                        "priority_score": 9.5,
                        "status": "proposed",
                    },
                    {
                        "experiment_id": "REM-2026-12-14-arxiv-2612-00002",
                        "paper_id": "arxiv:2612.00002",
                        "title": "Calibrated Verifier Damping",
                        "archevolve_domains": ["verifier"],
                        "code_url": "https://github.com/example/verif",
                        "priority_score": 8.5,
                        "status": "proposed",
                    },
                ]
                prop_path.write_text("\n".join(json.dumps(p) for p in props) + "\n", encoding="utf-8")
                cand_dir = root / "rem_cands"
                syn1 = synthesize_rem_paper_candidates(
                    proposed_experiments_path=prop_path,
                    candidate_out_dir=cand_dir,
                    max_candidates=5,
                )
                self.assertEqual(len(syn1["written"]), 2)
                # Idempotent second run
                syn2 = synthesize_rem_paper_candidates(
                    proposed_experiments_path=prop_path,
                    candidate_out_dir=cand_dir,
                    max_candidates=5,
                )
                self.assertEqual(len(syn2["written"]), 0)
                self.assertEqual(syn2["skipped_existing"], 2)

                # Every synthesized operator MUST compile & pass Stage-0 causality gate!
                for fp in syn1["written"]:
                    src = Path(fp).read_text(encoding="utf-8")
                    cls, _ = compile_candidate_source(src)
                    s0 = run_stage0_contract_gate(cls, device=dev, d_model=32, seq_len=12)
                    self.assertTrue(s0.passed, f"{fp} failed Stage 0: {s0.reason}")
                    self.assertLessEqual(s0.max_causal_leak, 1e-6)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Stage3TelemetryTest)
    runner = unittest.TextTestRunner(verbosity=1, stream=sys.stderr)
    res = runner.run(suite)
    print(json.dumps({
        "self_test": "PASS" if res.wasSuccessful() else "FAIL",
        "wrong_acc": 0 if res.wasSuccessful() else 1,
    }, indent=2))
    return 0 if res.wasSuccessful() else 1


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ArchEvolve Real-Telemetry Stage-3 & REM Paper Synthesizer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--synthesize-rem", action="store_true")
    ap.add_argument("--proposed-experiments", type=Path, default=DEFAULT_PROPOSED_EXPERIMENTS)
    ap.add_argument("--candidate-dir", type=Path, default=DEFAULT_REM_CANDIDATE_DIR)
    ap.add_argument("--max-candidates", type=int, default=5)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.synthesize_rem:
        out = synthesize_rem_paper_candidates(
            proposed_experiments_path=args.proposed_experiments,
            candidate_out_dir=args.candidate_dir,
            max_candidates=args.max_candidates,
        )
        print(json.dumps(out, indent=None if args.json else 2, sort_keys=True))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
