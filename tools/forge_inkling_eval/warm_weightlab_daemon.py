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
                        "supported_objectives": list(trainer.ALL_OBJECTIVES),
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/train":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
                res = state.handle_train(body)
                self._send(200, res)
            except trainer.TrainerError as exc:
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
