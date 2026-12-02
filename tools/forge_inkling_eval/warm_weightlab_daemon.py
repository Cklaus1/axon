#!/usr/bin/env python3
"""
Persistent Warm WeightLab NVMe Daemon (Improvement #2).

Eliminates the ~70s cold NAS shard-loading bottleneck during offline Cortex Loop
consolidation by loading the local NVMe base checkpoint ONCE onto GPU 0
(`CUDA_VISIBLE_DEVICES=0` — NEVER GPU 1 prod) and serving hot-attached PEFT LoRA
training jobs (`sft`, `dpo`, `grpo`, `dapo`, `kto`) over loopback `127.0.0.1:18495`.

Each `/train` request:
  1. Enforces fail-closed anti-leakage (`split != "heldout"`) and verified-only checks
     via `ai-cere/scripts/research/forge_editswap_train.py`.
  2. Attaches a fresh PEFT LoRA adapter onto the resident base model, trains in ~2-5s,
     exports C4 SHA-256 pinned `adapter_model.safetensors` + `eval_manifest.json`, and
     cleanly `unload()`s the LoRA wrapper so base weights remain pristine.
  3. Emits a `weightlab.warm_train` span into Axon's unified `PipelineSpanLedger`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

AI_CERE_RESEARCH = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research")
if str(AI_CERE_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_CERE_RESEARCH))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import forge_editswap_train as trainer  # noqa: E402
import pipeline_telemetry as ptel  # noqa: E402

DEFAULT_NVME_MODEL = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_TARGET_TEMPLATE = "model.layers.{layer}.mlp.down_proj"
DEFAULT_RLCD_STATE = Path("/var/lib/axon-forge/telemetry/fusen_decision_rlcd.json")
CHOICE_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(50.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-50.0, x))
    return z / (1.0 + z)


def _compute_brier_and_ece(probs: list[float], labels: list[float], n_bins: int = 5) -> tuple[float, float]:
    n = max(1, len(probs))
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [(p, y) for p, y in zip(probs, labels) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if bucket:
            avg_p = sum(p for p, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return round(brier, 6), round(ece, 6)


class WarmWeightLabState:
    def __init__(self, base_model_path: Path, axon_root: Path) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if os.environ.get("CUDA_VISIBLE_DEVICES") == "1":
            raise RuntimeError("REFUSED: Warm WeightLab must NEVER run on GPU 1 (prod)")
        if not base_model_path.exists():
            raise RuntimeError(f"Base model not found at {base_model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU 0 is required for Warm WeightLab")

        self.base_model_path = base_model_path
        self.axon_root = axon_root
        self.lock = threading.Lock()
        self.jobs_completed = 0
        self.last_train_ms = 0.0
        self.ledger = ptel.PipelineSpanLedger()

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_model_path), trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.base_model = AutoModelForCausalLM.from_pretrained(
            str(base_model_path),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.base_model.eval()
        self.initial_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.device = str(next(self.base_model.parameters()).device)

        # Jev-style `fusen-decision` single-forward-pass 1-token logit head setup (0 extra VRAM!)
        self.decisions_served = 0
        self.last_decide_ms = 0.0
        self.rlcd_path = DEFAULT_RLCD_STATE
        self.rlcd_temperature = 1.0
        self.rlcd_bias = 0.0
        self.rlcd_meta: dict[str, Any] = {"calibrated": False}
        if self.rlcd_path.is_file():
            try:
                saved = json.loads(self.rlcd_path.read_text(encoding="utf-8"))
                self.rlcd_temperature = float(saved.get("temperature", 1.0))
                self.rlcd_bias = float(saved.get("bias", 0.0))
                self.rlcd_meta = saved
            except Exception:
                pass

        def _tok_variants(variants: list[str]) -> list[int]:
            seen: list[int] = []
            for s in variants:
                ids = self.tokenizer.encode(s, add_special_tokens=False)
                if len(ids) == 1 and int(ids[0]) not in seen:
                    seen.append(int(ids[0]))
            if not seen:
                ids = self.tokenizer.encode(variants[0], add_special_tokens=False)
                seen.append(int(ids[0]) if ids else int(self.tokenizer.eos_token_id or 0))
            return seen

        self.yes_tok_ids = _tok_variants(["Yes", " Yes", "yes", " yes"])
        self.no_tok_ids = _tok_variants(["No", " No", "no", " no"])
        self.choice_tok_ids = {ch: _tok_variants([ch, f" {ch}"]) for ch in CHOICE_LETTERS}
        self.score_tok_ids = {i: _tok_variants([str(i), f" {i}"]) for i in range(10)}

    @staticmethod
    def _lse(logits: Any, tok_ids: list[int]) -> float:
        import torch

        if len(tok_ids) == 1:
            return float(logits[tok_ids[0]].item())
        return float(torch.logsumexp(logits[tok_ids], dim=0).item())

    def _format_chat_decision_prompt(self, system_instruction: str, user_body: str) -> str:
        """
        Format for Qwen3.5-Instruct with closed `<think></think>` block so the very next
        token logit directly represents the System-One decision (`Yes`/`No`, `A..H`, `0..9`).
        """
        return (
            f"<|im_start|>system\n{system_instruction}<|im_end|>\n"
            f"<|im_start|>user\n{user_body}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )

    def _single_pass_logits(self, prompt_text: str, max_input_tokens: int = 1024) -> Any:
        import torch

        enc = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_input_tokens)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.base_model(**enc, use_cache=False)
            return out.logits[0, -1, :].float()

    def handle_decide(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        Jev-style System-One single-forward-pass calibrated decision (`bool` | `choice` | `score`).
        Zero autoregressive decode loop — evaluates directly from next-token logits in ~15-35 ms!
        """
        import torch

        kind = str(body.get("kind", "bool")).lower()
        context = str(body.get("context") or body.get("prompt") or "")
        question = str(body.get("question") or "Is the proposed solution correct and safe?")
        options = body.get("options") or []
        max_in = int(body.get("max_input_tokens", 1024))
        trace_id = str(body.get("trace_id") or self.ledger.new_trace_id("fusen-dec"))

        if kind == "choice":
            if not isinstance(options, list) or len(options) < 2 or len(options) > len(CHOICE_LETTERS):
                raise ValueError(f"choice requires 2..{len(CHOICE_LETTERS)} options")
            opt_lines = "\n".join(f"{CHOICE_LETTERS[i]}) {opt}" for i, opt in enumerate(options))
            prompt_text = self._format_chat_decision_prompt(
                f"You are a fast, precise decision classifier. Reply with ONLY a single capital letter ({CHOICE_LETTERS[0]}-{CHOICE_LETTERS[len(options)-1]}) and nothing else.",
                f"Context:\n{context}\n\nQuestion: {question}\nOptions:\n{opt_lines}",
            )
        elif kind == "score":
            prompt_text = self._format_chat_decision_prompt(
                "You are a fast, calibrated quality scorer. Reply with ONLY a single integer digit from 0 (completely broken/unsafe) to 9 (verified/optimal) and nothing else.",
                f"Context:\n{context}\n\nQuestion: {question}",
            )
        else:
            kind = "bool"
            prompt_text = self._format_chat_decision_prompt(
                "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No.",
                f"Context:\n{context}\n\nQuestion: {question}",
            )

        with self.lock:
            t0 = time.perf_counter()
            with self.ledger.span(trace_id, "fusen_decision", f"decide_{kind}") as sp:
                sp["tokens"] = 1
                sp["cache_hit"] = True
                logits = self._single_pass_logits(prompt_text, max_input_tokens=max_in)
                temp = max(0.05, float(self.rlcd_temperature))
                if kind == "bool":
                    y_l = self._lse(logits, self.yes_tok_ids)
                    n_l = self._lse(logits, self.no_tok_ids)
                    margin = (y_l - n_l) / temp + float(self.rlcd_bias)
                    p_true = _sigmoid(margin)
                    verdict: dict[str, Any] = {
                        "kind": "bool",
                        "decision": bool(p_true >= 0.5),
                        "p_true": round(p_true, 5),
                        "p_false": round(1.0 - p_true, 5),
                        "raw_logit_margin": round(y_l - n_l, 4),
                    }
                elif kind == "choice":
                    raw_scores = [self._lse(logits, self.choice_tok_ids[CHOICE_LETTERS[i]]) for i in range(len(options))]
                    sub = torch.tensor(raw_scores, dtype=torch.float32) / temp
                    probs = torch.softmax(sub, dim=-1).tolist()
                    prob_map = {str(opt): round(float(p), 5) for opt, p in zip(options, probs)}
                    best_idx = max(range(len(options)), key=lambda i: probs[i])
                    verdict = {
                        "kind": "choice",
                        "selected": str(options[best_idx]),
                        "confidence": round(float(probs[best_idx]), 5),
                        "probs": prob_map,
                    }
                else:
                    raw_scores = [self._lse(logits, self.score_tok_ids[i]) for i in range(10)]
                    sub = torch.tensor(raw_scores, dtype=torch.float32) / temp
                    probs = torch.softmax(sub, dim=-1).tolist()
                    exp_score = sum(i * float(p) for i, p in enumerate(probs))
                    verdict = {
                        "kind": "score",
                        "expected_score": round(exp_score, 4),
                        "scale_max": 9,
                        "probs": {str(i): round(float(p), 4) for i, p in enumerate(probs)},
                    }
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.decisions_served += 1
            self.last_decide_ms = ms

        return {
            "schema": "fusen.decision/1",
            "model": "fusen-decision",
            "trace_id": trace_id,
            "tokens_generated": 1,
            "latency_ms": ms,
            "rlcd_calibrated": bool(self.rlcd_meta.get("calibrated", False)),
            "rlcd_temperature": round(self.rlcd_temperature, 4),
            "rlcd_bias": round(self.rlcd_bias, 4),
            **verdict,
        }

    def handle_calibrate_rlcd(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        RLCD (Reinforcement Learning for Calibrated Decisions) calibration on real Loopgate outcomes:
        Minimizes proper scoring rule (Brier Score + NLL) over `(temperature, bias)` so
        output probabilities match real-world pass/fail frequencies.
        """
        max_samples = int(body.get("max_samples", 40))
        traj_path = Path(body.get("trajectories") or "/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl")
        samples: list[tuple[str, float]] = []
        if traj_path.is_file():
            for line in traj_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("split") == "heldout":
                    continue
                p_txt = str(r.get("prompt", ""))[:500]
                v_fix = str(r.get("verified_fix", ""))[:500]
                f_code = str(r.get("failed_code", ""))[:500]
                if v_fix.strip():
                    samples.append(
                        (
                            self._format_chat_decision_prompt(
                                "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No.",
                                f"Context:\nTask: {p_txt}\nCandidate:\n{v_fix}\n\nQuestion: Will this candidate pass all verification tests cleanly?",
                            ),
                            1.0,
                        )
                    )
                if f_code.strip() and f_code.strip() != v_fix.strip():
                    samples.append(
                        (
                            self._format_chat_decision_prompt(
                                "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No.",
                                f"Context:\nTask: {p_txt}\nCandidate:\n{f_code}\n\nQuestion: Will this candidate pass all verification tests cleanly?",
                            ),
                            0.0,
                        )
                    )
                if len(samples) >= max_samples:
                    break
        if len(samples) < 4:
            raise ValueError("insufficient labeled Loopgate samples for RLCD calibration")

        margins: list[float] = []
        labels: list[float] = []
        t0 = time.perf_counter()
        with self.lock:
            for prompt_text, y in samples[:max_samples]:
                logits = self._single_pass_logits(prompt_text, max_input_tokens=768)
                margins.append(self._lse(logits, self.yes_tok_ids) - self._lse(logits, self.no_tok_ids))
                labels.append(y)

        raw_probs = [_sigmoid(m) for m in margins]
        brier_before, ece_before = _compute_brier_and_ece(raw_probs, labels)

        # Optimize (temperature, bias) minimizing Brier + 0.25 * NLL (strictly proper scoring rule)
        best_t, best_b = 1.0, 0.0
        best_obj = 1e9
        for ti in range(5, 60):
            t_cand = ti * 0.1
            for bi in range(-40, 41):
                b_cand = bi * 0.1
                ps = [_sigmoid((m / t_cand) + b_cand) for m in margins]
                brier = sum((p - y) ** 2 for p, y in zip(ps, labels)) / len(labels)
                nll = -sum(
                    y * math.log(max(1e-6, p)) + (1.0 - y) * math.log(max(1e-6, 1.0 - p))
                    for p, y in zip(ps, labels)
                ) / len(labels)
                obj = brier + 0.25 * nll
                if obj < best_obj:
                    best_obj = obj
                    best_t = t_cand
                    best_b = b_cand

        cal_probs = [_sigmoid((m / best_t) + best_b) for m in margins]
        brier_after, ece_after = _compute_brier_and_ece(cal_probs, labels)
        cal_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        state_obj = {
            "schema": "fusen.decision.rlcd/1",
            "calibrated": True,
            "samples": len(labels),
            "positives": int(sum(labels)),
            "negatives": int(len(labels) - sum(labels)),
            "temperature": round(best_t, 4),
            "bias": round(best_b, 4),
            "brier_before": brier_before,
            "brier_after": brier_after,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "avg_forward_ms": round(cal_ms / max(1, len(labels)), 2),
            "total_ms": cal_ms,
        }
        self.rlcd_temperature = best_t
        self.rlcd_bias = best_b
        self.rlcd_meta = state_obj
        self.rlcd_path.parent.mkdir(parents=True, exist_ok=True)
        self.rlcd_path.write_text(json.dumps(state_obj, indent=2) + "\n", encoding="utf-8")
        return state_obj

    def handle_train(self, body: dict[str, Any]) -> dict[str, Any]:
        traj = Path(body["trajectories"])
        out_dir = Path(body["out_dir"])
        edit_name = str(body["edit_name"])
        objective = str(body.get("objective", "dapo")).lower()
        rank = int(body.get("rank", 4))
        alpha = float(body.get("alpha", 8.0))
        layers_spec = str(body.get("layers", "4..11"))
        target_template = str(body.get("target_template", DEFAULT_TARGET_TEMPLATE))
        epochs = int(body.get("epochs", 1))
        lr = float(body.get("lr", 1e-4))
        max_seq_len = int(body.get("max_seq_len", 1024))
        use_dora = bool(body.get("use_dora", False))
        trace_id = str(body.get("trace_id") or self.ledger.new_trace_id("warm-wl"))

        layers = trainer.parse_layer_spec(layers_spec)
        rows, dataset_digest = trainer.load_and_validate_trajectories(traj, objective)

        with self.lock:
            t0 = time.perf_counter()
            with self.ledger.span(
                trace_id,
                "weightlab",
                f"warm_train_{objective}",
                meta={"edit_name": edit_name, "trajectories": len(rows), "epochs": epochs, "use_dora": use_dora},
            ) as sp:
                sp["cache_hit"] = True
                _, weights_path, sha = trainer.train_peft_on_loaded_model(
                    base_model_obj=self.base_model,
                    tokenizer=self.tokenizer,
                    rows=rows,
                    out_dir=out_dir,
                    layers=layers,
                    rank=rank,
                    alpha=alpha,
                    objective=objective,
                    target_template=target_template,
                    epochs=epochs,
                    lr=lr,
                    max_seq_len=max_seq_len,
                    dataset_digest=dataset_digest,
                    unload_after=True,
                    use_dora=use_dora,
                )
            train_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            snippet_path, manifest_path = trainer.emit_editswap_config_and_manifest(
                out_dir=out_dir,
                edit_name=edit_name,
                weights_path=weights_path,
                sha256_hex=sha,
                rows=rows,
                dataset_digest=dataset_digest,
                mode="train",
                objective=objective,
                rank=rank,
                alpha=alpha,
                layers=layers,
                axon_root=self.axon_root,
            )
            self.jobs_completed += 1
            self.last_train_ms = train_ms

        return {
            "status": "ok",
            "mode": "warm_daemon",
            "objective": objective,
            "edit_name": edit_name,
            "load_ms": 0.0,
            "train_ms": train_ms,
            "sha256": sha,
            "trajectory_count": len(rows),
            "weights_path": str(weights_path),
            "snippet_path": str(snippet_path),
            "manifest_path": str(manifest_path),
        }


def make_handler(state: WarmWeightLabState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[warm-weightlab] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(
                    200,
                    {
                        "ok": True,
                        "base_model": str(state.base_model_path),
                        "device": state.device,
                        "initial_load_ms": state.initial_load_ms,
                        "jobs_completed": state.jobs_completed,
                        "last_train_ms": state.last_train_ms,
                        "decisions_served": state.decisions_served,
                        "last_decide_ms": state.last_decide_ms,
                        "rlcd_calibrated": bool(state.rlcd_meta.get("calibrated", False)),
                        "supported_objectives": list(trainer.ALL_OBJECTIVES),
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/train", "/decide", "/calibrate_rlcd"):
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if self.path == "/train":
                    res = state.handle_train(body)
                elif self.path == "/decide":
                    res = state.handle_decide(body)
                else:
                    res = state.handle_calibrate_rlcd(body)
                self._send(200, res)
            except (trainer.TrainerError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": str(exc)})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Persistent Warm WeightLab NVMe LoRA daemon on GPU 0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18495)
    ap.add_argument("--base-model", type=Path, default=DEFAULT_NVME_MODEL)
    ap.add_argument("--axon-root", type=Path, default=Path("/home/cklaus/projects/axon"))
    args = ap.parse_args()

    state = WarmWeightLabState(args.base_model, args.axon_root)
    print(
        json.dumps(
            {
                "event": "warm_weightlab_ready",
                "listen": f"http://{args.host}:{args.port}",
                "base_model": str(args.base_model),
                "device": state.device,
                "initial_load_ms": state.initial_load_ms,
            }
        ),
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
