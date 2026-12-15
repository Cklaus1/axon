#!/usr/bin/env python3
"""
gpu0_lora_sidecar.py — Clean, production-grade, GPU-0-only OpenAI-compatible PEFT LoRA adapter serving sidecar.

Serves live OpenAI chat completion traffic for Qwen3.5-4B base model with hot-reloadable
LoRA and DPO adapters (axon-reviewer-lora, axon-lang-metal-coding-dpo) on 127.0.0.1:18499.

Safety: Hard GPU-1 isolation via assert_gpu0_only(). NEVER touches GPU 1, never connects
to :18307/:18308, never references cere-t4 or prod-t4. GPU 0 only.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# GPU-1 Hard Isolation Constants
# ---------------------------------------------------------------------------

FORBIDDEN_GPU1_TOKENS: Final[tuple[str, ...]] = (
    "cuda:1",
    "cere-t4",
    ":18307",
    ":18308",
)

DEFAULT_BASE_MODEL = "/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8"
DEFAULT_REVIEWER_ADAPTER = "/var/lib/axon-forge/adapters/axon-reviewer-lora"
DEFAULT_CODING_ADAPTER = "/var/lib/axon-forge/adapters/axon-lang-metal-coding-dpo-v6"
DEFAULT_TASTE_ADAPTER = "/var/lib/axon-forge/adapters/cereworld-visual-taste-lora-v3"
ADAPTER_FILENAME = "adapter_model.safetensors"
MAX_REQUEST_BODY_BYTES: Final[int] = 4 * 1024 * 1024  # 4 MiB
DEFAULT_ALLOWED_ADAPTER_ROOT: Final[Path] = Path("/var/lib/axon-forge/adapters")
DEFAULT_CEREWORLD_GRAFT_CKPT = Path("/var/lib/axon-forge/omniworld_qwen4_graft_v1/qwen4_cereworld_graft_experts.pt")


class PayloadTooLargeError(ValueError):
    """Raised when a request body exceeds MAX_REQUEST_BODY_BYTES."""


# ---------------------------------------------------------------------------
# GPU-0 Isolation Guard
# ---------------------------------------------------------------------------

def assert_gpu0_only(device: str, paths: list[str]) -> None:
    """
    Hard GPU-0-only guard: fails closed if device != "cuda:0" (live mode) or any
    forbidden GPU-1 token appears in device or path arguments.

    Raises:
        ValueError: If device is not cuda:0 or forbidden token detected.
    """
    dev_lower = device.strip().lower()
    if dev_lower != "cuda:0":
        raise ValueError(f"GPU-0 sidecar refuses device {device!r}: only cuda:0 is allowed")

    # Check device and all paths for forbidden tokens
    all_strings = [device] + paths
    for s in all_strings:
        s_lower = s.lower()
        for bad_token in FORBIDDEN_GPU1_TOKENS:
            if bad_token in s_lower:
                raise ValueError(
                    f"GPU-1 isolation violation: forbidden token {bad_token!r} found in {s!r}"
                )

    # Validate CUDA_VISIBLE_DEVICES if set
    cvid = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvid:
        parts = [p.strip() for p in cvid.split(",") if p.strip()]
        if parts != ["0"]:
            raise ValueError(
                f"GPU-1 isolation violation: CUDA_VISIBLE_DEVICES={cvid!r}, expected '0'"
            )


# ---------------------------------------------------------------------------
# Pure Helper Functions (Testable Without GPU)
# ---------------------------------------------------------------------------

def assert_adapter_path_allowed(candidate: Path, allowed_root: Path) -> Path:
    """
    Ensure a candidate adapter path resolves inside the allowed adapter root.

    Also enforces the GPU-1 token isolation guard on the resolved path.

    Args:
        candidate: Path to check.
        allowed_root: Root directory that candidate must live inside.

    Returns:
        The resolved candidate path.

    Raises:
        ValueError: If candidate is outside allowed_root or GPU-1 isolation violated.
    """
    resolved = Path(candidate).resolve()
    root_resolved = Path(allowed_root).resolve()

    assert_gpu0_only("cuda:0", [str(resolved)])

    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError(
            f"Adapter path {resolved} outside allowed root {root_resolved}"
        )

    return resolved


def sha256_file(path: Path) -> str:
    """
    Compute SHA256 hex digest of a file, or return "" if file is missing.

    Args:
        path: Path to the file.

    Returns:
        Hex digest string, or "" if file does not exist.
    """
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_adapter_verdict_tau(adapter_dir: Path) -> float:
    """Read ``verdict_threshold_tau`` from ``adapter_dir/train_receipt.json``.

    Returns the calibrated threshold as a float.  Returns 0.0 when the file
    is missing, unreadable, or the key is absent.

    Args:
        adapter_dir: Directory containing ``train_receipt.json``.

    Returns:
        Calibrated verdict threshold (>= 0.0), or 0.0 on any error.
    """
    receipt_path = adapter_dir / "train_receipt.json"
    if not receipt_path.is_file():
        return 0.0
    try:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0.0
    try:
        tau = float(doc.get("verdict_threshold_tau") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, tau)


def decide_calibrated_verdict(lp_approve: float, lp_changes: float, tau: float) -> str:
    """Return ``"APPROVE"`` when ``(lp_approve - lp_changes) > tau``, else ``"CHANGES_REQUESTED"``.

    Mirrors the live calibration logic in ``axon_train_reviewer_lora.py``.

    Args:
        lp_approve:  Mean log-probability of the ``" APPROVE"`` candidate.
        lp_changes:  Mean log-probability of the ``" CHANGES_REQUESTED"`` candidate.
        tau:         Calibrated decision threshold (from ``train_receipt.json``).

    Returns:
        ``"APPROVE"`` or ``"CHANGES_REQUESTED"``.
    """
    return "APPROVE" if (lp_approve - lp_changes) > tau else "CHANGES_REQUESTED"


def validate_reviewer_adapter_safety(
    adapter_name: str,
    adapter_dir: Path,
    *,
    force: bool = False,
    max_raw_fa_rate: float = 0.02,
) -> tuple[bool, str]:
    """Check reviewer adapter safety receipt before allowing a reload.

    Only gates ``axon-reviewer-lora``; other adapters are always safe.
    When ``force`` is True the check is skipped entirely.

    Args:
        adapter_name: Name of the adapter being reloaded.
        adapter_dir:  Directory containing the adapter (must have ``train_receipt.json``).
        force:        If True, bypass the safety check entirely.
        max_raw_fa_rate: Maximum acceptable raw greedy false-approve rate.

    Returns:
        ``(ok, reason)`` where ``ok`` is True when the reload is safe.
    """
    if force or adapter_name != "axon-reviewer-lora":
        return (True, "ok")

    receipt_path = adapter_dir / "train_receipt.json"
    if not receipt_path.is_file():
        return (True, "no_receipt")

    try:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return (True, "no_receipt")

    if doc.get("best_safe_epoch") is False:
        return (False, "best_safe_epoch is False in train_receipt.json")

    raw = doc.get("after_val_raw") or doc.get("after_val") or {}
    n = int(raw.get("n") or 0)
    if n > 0:
        raw_fa = int(raw.get("false_approve_count") or 0) / n
        if raw_fa > max_raw_fa_rate:
            return (False, f"raw greedy false_approve_rate {raw_fa:.4f} exceeds {max_raw_fa_rate:.2f}")

    return (True, "ok")


def discover_adapter_registry(
    reviewer_dir: Path,
    coding_dir: Path,
    taste_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Discover available PEFT adapters and return metadata registry.

    Args:
        reviewer_dir: Directory containing axon-reviewer-lora adapter.
        coding_dir: Directory containing axon-lang-metal-coding-dpo adapter.
        taste_dir: Optional directory containing the cereworld-visual-taste
            LoRA adapter.  When omitted, the taste adapter is not registered
            (fully backwards compatible with existing callers).

    Returns:
        Dictionary mapping adapter names to metadata dicts with keys:
        {name, path, present, adapter_sha256}
    """
    registry: dict[str, dict[str, Any]] = {}

    # Reviewer adapter
    reviewer_name = "axon-reviewer-lora"
    reviewer_path = Path(reviewer_dir)
    reviewer_adapter_file = reviewer_path / ADAPTER_FILENAME
    reviewer_present = reviewer_path.is_dir() and reviewer_adapter_file.is_file()
    reviewer_sha = sha256_file(reviewer_adapter_file) if reviewer_present else ""
    reviewer_tau = load_adapter_verdict_tau(reviewer_path) if reviewer_present else 0.0

    registry[reviewer_name] = {
        "name": reviewer_name,
        "path": str(reviewer_path),
        "present": reviewer_present,
        "adapter_sha256": reviewer_sha,
        "verdict_threshold_tau": reviewer_tau,
        "calibrated_tau_enforced": True,
    }

    # Coding adapter
    coding_name = "axon-lang-metal-coding-dpo"
    coding_path = Path(coding_dir)
    coding_adapter_file = coding_path / ADAPTER_FILENAME
    coding_present = coding_path.is_dir() and coding_adapter_file.is_file()
    coding_sha = sha256_file(coding_adapter_file) if coding_present else ""

    registry[coding_name] = {
        "name": coding_name,
        "path": str(coding_path),
        "present": coding_present,
        "adapter_sha256": coding_sha,
    }

    # Taste adapter (optional; only registered when taste_dir is provided)
    if taste_dir is not None:
        taste_name = "cereworld-visual-taste-lora"
        taste_path = Path(taste_dir)
        taste_adapter_file = taste_path / ADAPTER_FILENAME
        taste_present = taste_path.is_dir() and taste_adapter_file.is_file()
        taste_sha = sha256_file(taste_adapter_file) if taste_present else ""

        registry[taste_name] = {
            "name": taste_name,
            "path": str(taste_path),
            "present": taste_present,
            "adapter_sha256": taste_sha,
        }

    return registry


def validate_chat_payload(
    body: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], int, float, bool]:
    """
    Validate and extract OpenAI chat completion request parameters.

    Args:
        body: Request JSON body.

    Returns:
        Tuple of (model, messages, max_tokens, temperature, enable_thinking).

    Raises:
        ValueError: If messages is empty or invalid.
    """
    model = str(body.get("model", "axon-reviewer-lora"))

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    # Validate message structure
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("each message must be a dict")
        if "role" not in msg or "content" not in msg:
            raise ValueError("each message must have 'role' and 'content'")

    max_tokens_raw = body.get("max_tokens", 384)
    try:
        max_tokens = int(max_tokens_raw)
    except (TypeError, ValueError):
        max_tokens = 384
    max_tokens = max(1, min(2048, max_tokens))

    temperature_raw = body.get("temperature", 0.0)
    try:
        temperature = float(temperature_raw)
    except (TypeError, ValueError):
        temperature = 0.0
    temperature = max(0.0, min(2.0, temperature))

    # Extract enable_thinking from chat_template_kwargs
    chat_template_kwargs = body.get("chat_template_kwargs", {})
    if isinstance(chat_template_kwargs, dict):
        enable_thinking = bool(chat_template_kwargs.get("enable_thinking", False))
    else:
        enable_thinking = False

    return (model, messages, max_tokens, temperature, enable_thinking)


def build_openai_completion_response(
    model: str,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    adapter_sha256: str,
    latency_ms: float,
) -> dict[str, Any]:
    """
    Build a standard OpenAI chat.completion response object with custom metadata.

    Args:
        model: Model identifier (adapter name).
        content: Generated completion text.
        prompt_tokens: Number of prompt tokens.
        completion_tokens: Number of completion tokens.
        adapter_sha256: SHA256 of the adapter file.
        latency_ms: Generation latency in milliseconds.

    Returns:
        OpenAI-compatible response dict with custom fields.
    """
    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "adapter_sha256": adapter_sha256,
        "latency_ms": latency_ms,
    }



# ---------------------------------------------------------------------------
# Path-A Qwen4+CereWorld Graft Scorer (GPU-0, fail-open)
# ---------------------------------------------------------------------------

class CereWorldGraftScorer:
    """Deterministic CereWorld graft ranker — GPU-0 only, fail-open.

    When ``stub=True`` (``--self-test``) the scorer never imports torch and
    produces deterministic structural pass-probabilities in [0.05, 0.98].
    When ``stub=False`` and the checkpoint exists on disk, the real
    ``Qwen4CereWorldGraftMoE`` is loaded on the target device (strictly refuses
    cuda:1) and scores candidates via ``model.dynamics`` +
    ``model.score_candidate``.  Import or load failures degrade gracefully to
    the structural fallback.
    """

    def __init__(
        self,
        ckpt_path: Path | None = None,
        device: str = "cpu",
        stub: bool = False,
    ) -> None:
        self.ckpt_path = Path(ckpt_path) if ckpt_path else None
        self.stub = stub
        self.real_loaded = False
        self._model = None
        self._device = device
        self._checkpoint_sha256: str = ""
        self._lock = threading.Lock()

        if stub:
            return

        # Strictly refuse any device that is not cpu or cuda:0
        dev_lower = device.strip().lower()
        if dev_lower not in ("cpu", "cuda:0"):
            raise ValueError(f"CereWorldGraftScorer refuses device {device!r}")
        for bad in FORBIDDEN_GPU1_TOKENS:
            if bad in dev_lower:
                raise ValueError(
                    f"CereWorldGraftScorer GPU-1 isolation violation: {bad!r}"
                )

        if self.ckpt_path is None or not self.ckpt_path.exists():
            return  # will fall back to structural scoring

        try:
            import torch  # noqa: lazy — only in non-stub path

            # Ensure the parent of tools/ is on sys.path for the import
            _sidecar_dir = Path(__file__).resolve().parent
            _tools_dir = _sidecar_dir.parent
            if str(_tools_dir) not in sys.path:
                sys.path.insert(0, str(_tools_dir))
            from omniworld.qwen4_cereworld_graft_trainer import Qwen4CereWorldGraftMoE

            model = Qwen4CereWorldGraftMoE()
            ckpt = torch.load(
                str(self.ckpt_path), map_location=device, weights_only=True
            )
            state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            self._model = model
            self._device = device
            self.real_loaded = True
            self._checkpoint_sha256 = sha256_file(self.ckpt_path)[:16]
        except Exception:
            # Fail-open: degrade to structural fallback
            self.real_loaded = False
            self._model = None

    # ------------------------------------------------------------------
    # Deterministic hash-based embedding (no tokenizer dependency)
    # ------------------------------------------------------------------
    @staticmethod
    def _hash_encode(text: str, dim: int = 2048) -> "torch.Tensor":
        """Deterministic hashed bag-of-bytes projection into *dim*-dimensional tensor."""
        import torch  # noqa: only called when real model is loaded
        h = hashlib.sha256(text.encode("utf-8")).digest()
        t = torch.zeros(dim, dtype=torch.float32)
        for i in range(0, len(h) - 1, 2):
            val = (h[i] << 8) | h[i + 1]
            idx = val % dim
            t[idx] += (val / 65535.0) - 0.5
        return t

    # ------------------------------------------------------------------
    # Structural completeness fallback (never imports torch)
    # ------------------------------------------------------------------
    @staticmethod
    def _structural_score(prompt: str, diff: str, candidate: str) -> float:
        """Deterministic pass_prob in [0.05, 0.98] based on structural checks."""
        s = 0.50
        if not candidate or not candidate.strip():
            s -= 0.40
        elif len(candidate) < 5:
            s -= 0.10
        # syntax completeness heuristic
        for opening, closing in (("{", "}"), ("(", ")"), ("[", "]")):
            if candidate.count(opening) != candidate.count(closing):
                s -= 0.08
        if diff and any(kw in prompt.lower() for kw in ("add", "new", "create")):
            if any(kw in candidate.lower() for kw in ("def ", "class ", "fn ", "func ")):
                s += 0.12
        if diff and candidate.strip() == diff.strip():
            s += 0.05
        return max(0.05, min(0.98, s))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def rank(
        self,
        prompt: str,
        diff: str = "",
        candidates: list[str] | None = None,
        task_class: str = "surgical_edit",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        if not candidates:
            candidates = [diff] if diff else [""]

        scores: list[float] = []

        if self.real_loaded and self._model is not None:
            import torch  # noqa: only reached when real model loaded

            with self._lock:
                with torch.no_grad():
                    h_prompt = (
                        self._hash_encode(prompt)
                        .unsqueeze(0)
                        .to(self._device)
                    )
                    _delta, h_pred, _z = self._model.dynamics(h_prompt, ood=True)

                    for cand in candidates:
                        h_cand = (
                            self._hash_encode(cand)
                            .unsqueeze(0)
                            .to(self._device)
                        )
                        logit = self._model.score_candidate(h_pred, h_cand)
                        prob = float(torch.sigmoid(logit).item())
                        struct = self._structural_score(prompt, diff, cand)
                        prob = 0.6 * prob + 0.4 * struct
                        scores.append(prob)
        else:
            # Stub / structural fallback — no torch import
            for cand in candidates:
                scores.append(self._structural_score(prompt, diff, cand))

        ranked_indices = sorted(range(len(scores)), key=lambda i: -scores[i])
        best_prob = max(scores) if scores else 0.5
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "ok": True,
            "backend": (
                "qwen4_cereworld_graft_gpu0"
                if self.real_loaded
                else "qwen4_cereworld_graft_fallback"
            ),
            "checkpoint_loaded": self.real_loaded,
            "checkpoint_sha256": self._checkpoint_sha256,
            "pass_prob": round(best_prob, 4),
            "scores": [round(s, 4) for s in scores],
            "ranked_indices": ranked_indices,
            "zero_collision_drift": 0.0,
            "latency_ms": round(elapsed_ms, 3),
        }


# ---------------------------------------------------------------------------
# GPU Engine (Lazy Import Only in Live Mode)
# ---------------------------------------------------------------------------

class Gpu0LoraEngine:
    """
    GPU-0-only PEFT LoRA engine with hot-reloadable adapters.

    Lazy-imports torch, transformers, peft ONLY when starting the server,
    never during --self-test.
    """

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        reviewer_adapter: str = DEFAULT_REVIEWER_ADAPTER,
        coding_adapter: str = DEFAULT_CODING_ADAPTER,
        taste_adapter: str = DEFAULT_TASTE_ADAPTER,
        allowed_adapter_root: Path = DEFAULT_ALLOWED_ADAPTER_ROOT,
    ) -> None:
        self.base_model_path = base_model
        self.reviewer_adapter_path = reviewer_adapter
        self.coding_adapter_path = coding_adapter
        self.taste_adapter_path = taste_adapter
        self.allowed_adapter_root = allowed_adapter_root
        self.lock = threading.Lock()
        self.tokenizer = None
        self.model = None
        self.registry = {}
        self.stats = {
            "requests": 0,
            "reloads": 0,
            "latencies": [],
        }
        self.cereworld_graft = CereWorldGraftScorer(
            ckpt_path=DEFAULT_CEREWORLD_GRAFT_CKPT, device="cpu", stub=True
        )

    def start(self, device: str = "cuda:0") -> None:
        """
        Start the engine: load model and adapters (lazy imports torch/transformers/peft).

        Args:
            device: Device to load model on (must be "cuda:0").

        Raises:
            ValueError: If device is not cuda:0 or GPU-1 isolation violated.
        """
        assert_gpu0_only(
            device,
            [
                self.base_model_path,
                self.reviewer_adapter_path,
                self.coding_adapter_path,
                self.taste_adapter_path,
            ],
        )

        # Lazy imports only here, never in self-test
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        # Load tokenizer and base model
        print(f"[gpu0_lora_sidecar] Loading base model from {self.base_model_path} on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_path,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            trust_remote_code=True,
        )

        # Discover adapters
        self.registry = discover_adapter_registry(
            Path(self.reviewer_adapter_path),
            Path(self.coding_adapter_path),
            taste_dir=Path(self.taste_adapter_path),
        )

        # Load adapters
        first_adapter = True
        with self.lock:
            for name, meta in self.registry.items():
                if not meta["present"]:
                    continue

                adapter_path = Path(meta["path"])
                print(f"[gpu0_lora_sidecar] Loading adapter {name} from {adapter_path}...")

                if first_adapter:
                    # First adapter: use PeftModel.from_pretrained
                    self.model = PeftModel.from_pretrained(
                        self.model,
                        str(adapter_path),
                        adapter_name=name,
                    )
                    first_adapter = False
                else:
                    # Subsequent adapters: use load_adapter
                    self.model.load_adapter(str(adapter_path), adapter_name=name)

        # Ensure eval mode and clean cache after startup
        self.model.eval()
        torch.cuda.empty_cache()

        # Upgrade CereWorld graft scorer from stub to real checkpoint (fail-open)
        self.cereworld_graft = CereWorldGraftScorer(
            ckpt_path=DEFAULT_CEREWORLD_GRAFT_CKPT, device=device, stub=False
        )

        print(f"[gpu0_lora_sidecar] Engine ready on {device}")

    def generate(
        self,
        model_name: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        enable_thinking: bool,
    ) -> tuple[str, int, int, str]:
        """
        Generate a completion using the specified adapter.

        Args:
            model_name: Adapter name or "base" for base model.
            messages: Chat messages.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0 = greedy).
            enable_thinking: Whether to enable thinking mode.

        Returns:
            Tuple of (generated_text, prompt_tokens, completion_tokens, adapter_sha256).
        """
        import torch

        with self.lock:
            is_peft = hasattr(self.model, "peft_config")
            # Switch adapter
            if model_name == "base":
                adapter_ctx = self.model.disable_adapter() if is_peft else contextlib.nullcontext()
            else:
                if not is_peft or model_name not in self.model.peft_config:
                    raise ValueError(f"Adapter {model_name!r} is not loaded")
                self.model.set_adapter(model_name)
                adapter_ctx = contextlib.nullcontext()

            # Format chat
            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                # Fallback if enable_thinking kwarg is unsupported
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            # Tokenize
            input_ids = self.tokenizer.encode(prompt_text, return_tensors="pt").to(self.model.device)
            input_len = input_ids.shape[1]

            # Truncate if too long (preserve head + tail)
            max_input_tokens = 6144
            if input_len > max_input_tokens:
                head = max_input_tokens // 2
                tail = max_input_tokens - head
                input_ids = torch.cat([input_ids[:, :head], input_ids[:, -tail:]], dim=1)
                input_len = input_ids.shape[1]

            x = x2 = logits = logits2 = current_logits = current_logits2 = lp = lp2 = outputs = generated_ids = None

            try:
                # Calibrated verdict gate for axon-reviewer-lora
                if model_name == "axon-reviewer-lora":
                    import torch.nn.functional as F  # noqa: F401 — lazy, only in live mode

                    tau = float(self.registry.get(model_name, {}).get("verdict_threshold_tau") or 0.0)
                    cand_app = self.tokenizer.encode(" APPROVE", add_special_tokens=False)
                    cand_chg = self.tokenizer.encode(" CHANGES_REQUESTED", add_special_tokens=False)
                    verdict_hdr = self.tokenizer.encode("VERDICT:", add_special_tokens=False)
                    prompt_len = input_ids.shape[1]

                    with adapter_ctx, torch.inference_mode():
                        # Single forward pass: teacher-force VERDICT: + APPROVE together
                        # so the logits at position (prompt_len + len(hdr) - 1) predict
                        # the first candidate token — matching axon_train_reviewer_lora.py
                        score_ids = input_ids[0].tolist() + verdict_hdr + cand_app
                        x = torch.tensor([score_ids], dtype=torch.long, device=self.model.device)

                        keep_n = len(cand_app) + 1
                        try:
                            logits = self.model(input_ids=x, use_cache=False, logits_to_keep=keep_n).logits
                            current_logits = logits[0] if logits.dim() == 3 else logits
                            start = current_logits.shape[0] - len(cand_app) - 1
                        except TypeError:
                            logits = self.model(input_ids=x, use_cache=False).logits
                            current_logits = logits[0] if logits.dim() == 3 else logits
                            start = prompt_len + len(verdict_hdr) - 1

                        lp = F.log_softmax(current_logits[start : start + len(cand_app)].float(), dim=-1)
                        total = torch.zeros((), device=self.model.device, dtype=lp.dtype)
                        for i, tid in enumerate(cand_app):
                            total = total + lp[i, tid]
                        lp_app = float(total / max(len(cand_app), 1))
                        # Release pass-1 tensors before pass-2 so peak VRAM never doubles
                        x = logits = current_logits = lp = None

                        # Second forward for CHANGES_REQUESTED (shorter candidate)
                        score_ids2 = input_ids[0].tolist() + verdict_hdr + cand_chg
                        x2 = torch.tensor([score_ids2], dtype=torch.long, device=self.model.device)

                        keep_n2 = len(cand_chg) + 1
                        try:
                            logits2 = self.model(input_ids=x2, use_cache=False, logits_to_keep=keep_n2).logits
                            current_logits2 = logits2[0] if logits2.dim() == 3 else logits2
                            start2 = current_logits2.shape[0] - len(cand_chg) - 1
                        except TypeError:
                            logits2 = self.model(input_ids=x2, use_cache=False).logits
                            current_logits2 = logits2[0] if logits2.dim() == 3 else logits2
                            start2 = prompt_len + len(verdict_hdr) - 1

                        lp2 = F.log_softmax(current_logits2[start2 : start2 + len(cand_chg)].float(), dim=-1)
                        total2 = torch.zeros((), device=self.model.device, dtype=lp2.dtype)
                        for i, tid in enumerate(cand_chg):
                            total2 = total2 + lp2[i, tid]
                        lp_chg = float(total2 / max(len(cand_chg), 1))
                        x2 = logits2 = current_logits2 = lp2 = None

                    verdict = decide_calibrated_verdict(lp_app, lp_chg, tau)
                    prefix_text = f"VERDICT: {verdict}\n"
                    prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)
                    input_ids = torch.cat(
                        [input_ids, torch.tensor([prefix_ids], dtype=torch.long, device=self.model.device)],
                        dim=1,
                    )
                    input_len = input_ids.shape[1]
                    cont_max_tokens = max(16, max_tokens - len(prefix_ids))
                else:
                    prefix_text = ""
                    cont_max_tokens = max_tokens

                # Generate
                do_sample = temperature > 0.0
                with adapter_ctx, torch.inference_mode():
                    if do_sample:
                        outputs = self.model.generate(
                            input_ids,
                            max_new_tokens=cont_max_tokens,
                            temperature=temperature,
                            do_sample=True,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id,
                        )
                    else:
                        outputs = self.model.generate(
                            input_ids,
                            max_new_tokens=cont_max_tokens,
                            do_sample=False,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id,
                        )

                # Decode only newly generated tokens
                generated_ids = outputs[0, input_len:]
                decoded_cont = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

                if model_name == "axon-reviewer-lora":
                    generated_text = prefix_text + decoded_cont
                else:
                    generated_text = decoded_cont

                completion_tokens = generated_ids.shape[0]
                prompt_tokens = input_len

                # Get adapter SHA
                adapter_sha = ""
                if model_name != "base" and model_name in self.registry:
                    adapter_sha = self.registry[model_name]["adapter_sha256"]

            finally:
                x = x2 = logits = logits2 = current_logits = current_logits2 = lp = lp2 = outputs = input_ids = generated_ids = None
                if torch.cuda.is_available() and (torch.cuda.memory_reserved() > 14 * 1024**3 or input_len > 2048):
                    torch.cuda.empty_cache()

            return (generated_text, prompt_tokens, completion_tokens, adapter_sha)

    def reload_adapter(self, name: str, new_path: Path | None = None) -> dict[str, Any]:
        """
        Hot-reload a PEFT adapter from disk without restarting the server.

        Args:
            name: Adapter name to reload.
            new_path: Optional new path to load from (overrides registry).

        Returns:
            Updated adapter metadata dict.

        Raises:
            ValueError: If adapter not found or GPU-1 isolation violated.
        """
        from peft import PeftModel
        import torch

        with self.lock:
            if new_path is None:
                if name not in self.registry:
                    raise ValueError(f"Adapter {name!r} not found in registry")
                new_path = Path(self.registry[name]["path"])

            # Enforce allowed adapter root and GPU-1 isolation
            new_path = assert_adapter_path_allowed(new_path, self.allowed_adapter_root)
            assert_gpu0_only("cuda:0", [str(new_path)])

            if not new_path.is_dir():
                raise ValueError(f"Adapter path {new_path} does not exist")

            print(f"[gpu0_lora_sidecar] Reloading adapter {name} from {new_path}...")

            if not hasattr(self.model, "peft_config"):
                # First adapter loaded onto a base model that started with zero adapters
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(new_path),
                    adapter_name=name,
                )
            else:
                if name in self.model.peft_config:
                    self.model.delete_adapter(name)
                self.model.load_adapter(str(new_path), adapter_name=name)

            # Compute new SHA
            new_sha = sha256_file(new_path / ADAPTER_FILENAME)

            # Build updated registry entry, carrying forward calibrated tau for reviewer
            updated_meta: dict[str, Any] = {
                "name": name,
                "path": str(new_path),
                "present": True,
                "adapter_sha256": new_sha,
            }
            if name == "axon-reviewer-lora":
                updated_meta["verdict_threshold_tau"] = load_adapter_verdict_tau(new_path)
                updated_meta["calibrated_tau_enforced"] = True

            # Update registry
            self.registry[name] = updated_meta

            # Clear CUDA cache
            torch.cuda.empty_cache()

            self.stats["reloads"] += 1

            print(f"[gpu0_lora_sidecar] Adapter {name} reloaded (sha256={new_sha[:16]}...)")

            return dict(self.registry[name])

    def get_health(self) -> dict[str, Any]:
        """Return health status and stats (thread-safe)."""
        with self.lock:
            latencies = list(self.stats["latencies"])
            requests_count = self.stats["requests"]
            reloads_count = self.stats["reloads"]
            adapters_snapshot = {k: dict(v) for k, v in self.registry.items()}

        median_latency = 0.0
        if latencies:
            sorted_lats = sorted(latencies)
            n = len(sorted_lats)
            if n % 2 == 0:
                median_latency = (sorted_lats[n // 2 - 1] + sorted_lats[n // 2]) / 2.0
            else:
                median_latency = sorted_lats[n // 2]

        return {
            "ok": True,
            "device": "cuda:0",
            "base_model": self.base_model_path,
            "calibrated_tau_enforced": True,
            "adapters": adapters_snapshot,
            "stats": {
                "requests": requests_count,
                "reloads": reloads_count,
                "median_latency_ms": median_latency,
            },
            "cereworld_graft": {
                "loaded": self.cereworld_graft.real_loaded,
                "checkpoint_sha256": self.cereworld_graft._checkpoint_sha256,
            },
        }

    def record_request(self, latency_ms: float) -> None:
        """Record a request and its latency (thread-safe)."""
        with self.lock:
            self.stats["requests"] += 1
            self.stats["latencies"].append(latency_ms)
            # Keep only last 1000 latencies to avoid unbounded growth
            if len(self.stats["latencies"]) > 1000:
                self.stats["latencies"] = self.stats["latencies"][-1000:]


# ---------------------------------------------------------------------------
# HTTP Handler
# ---------------------------------------------------------------------------

class Gpu0LoraHTTPRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the GPU-0 LoRA sidecar."""

    engine: Gpu0LoraEngine  # Set by server

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default logging."""
        pass

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        """Send JSON response."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def _read_json(self) -> dict[str, Any]:
        """Read JSON request body with size enforcement."""
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None:
            return {}
        try:
            content_length = int(raw_cl)
        except (TypeError, ValueError):
            raise ValueError("invalid Content-Length")

        if content_length < 0:
            raise ValueError("invalid Content-Length")
        if content_length > MAX_REQUEST_BODY_BYTES:
            raise PayloadTooLargeError(
                f"request body {content_length} bytes exceeds limit {MAX_REQUEST_BODY_BYTES}"
            )
        if content_length == 0:
            return {}

        body = self.rfile.read(content_length)
        return json.loads(body.decode("utf-8"))

    def _send_metrics(self) -> None:
        """Send Prometheus text metrics."""
        health = self.engine.get_health()
        stats = health.get("stats", {})
        requests_total = stats.get("requests", 0)
        reloads_total = stats.get("reloads", 0)
        median_latency = stats.get("median_latency_ms", 0.0)
        adapters = health.get("adapters", {})

        lines = [
            "# HELP axon_lora_sidecar_up GPU-0 LoRA sidecar is up.",
            "# TYPE axon_lora_sidecar_up gauge",
            "axon_lora_sidecar_up 1",
            "# HELP axon_lora_sidecar_requests_total Total chat completion requests.",
            "# TYPE axon_lora_sidecar_requests_total counter",
            f"axon_lora_sidecar_requests_total {requests_total}",
            "# HELP axon_lora_sidecar_reloads_total Total adapter reloads.",
            "# TYPE axon_lora_sidecar_reloads_total counter",
            f"axon_lora_sidecar_reloads_total {reloads_total}",
            "# HELP axon_lora_sidecar_median_latency_ms Median generation latency.",
            "# TYPE axon_lora_sidecar_median_latency_ms gauge",
            f"axon_lora_sidecar_median_latency_ms {median_latency}",
        ]

        for name, meta in adapters.items():
            present = 1 if meta.get("present") else 0
            sha = meta.get("adapter_sha256", "")[:12]
            lines.append(
                f'axon_lora_sidecar_adapter_loaded{{adapter="{name}",sha256="{sha}"}} {present}'
            )

        body = "\n".join(lines) + "\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def do_GET(self) -> None:
        """Handle GET requests."""
        parsed = urlparse(self.path)

        if parsed.path == "/health":
            self._send_json(200, self.engine.get_health())
        elif parsed.path == "/v1/models":
            health = self.engine.get_health()
            models = [
                {
                    "id": name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "axon-forge",
                    "adapter_sha256": meta["adapter_sha256"],
                }
                for name, meta in health["adapters"].items()
                if meta["present"]
            ]
            self._send_json(200, {"object": "list", "data": models})
        elif parsed.path == "/metrics":
            self._send_metrics()
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Handle POST requests."""
        parsed = urlparse(self.path)

        if parsed.path == "/v1/chat/completions":
            self._handle_chat_completion()
        elif parsed.path == "/v1/adapters/reload":
            self._handle_reload()
        elif parsed.path == "/v1/cereworld_graft/rank":
            self._handle_cereworld_graft_rank()
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_chat_completion(self) -> None:
        """Handle /v1/chat/completions POST."""
        try:
            body = self._read_json()
            model, messages, max_tokens, temperature, enable_thinking = validate_chat_payload(body)

            start_time = time.perf_counter()
            content, prompt_tokens, completion_tokens, adapter_sha = self.engine.generate(
                model, messages, max_tokens, temperature, enable_thinking
            )
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            self.engine.record_request(latency_ms)

            response = build_openai_completion_response(
                model, content, prompt_tokens, completion_tokens, adapter_sha, latency_ms
            )
            self._send_json(200, response)

        except PayloadTooLargeError:
            self._send_json(413, {"error": "payload too large"})
        except ValueError as e:
            self._send_json(400, {"error": str(e)})
        except Exception as e:
            self._send_json(500, {"error": f"internal error: {e}"})

    def _handle_reload(self) -> None:
        """Handle /v1/adapters/reload POST."""
        try:
            body = self._read_json()
            adapter_name = body.get("adapter")
            new_path = body.get("path")

            if adapter_name is None:
                # Reload all adapters
                reloaded = []
                for name in list(self.engine.registry):
                    try:
                        meta = self.engine.reload_adapter(name, Path(new_path) if new_path else None)
                        reloaded.append(meta)
                    except Exception:
                        pass  # Skip adapters that fail to reload
            else:
                # Safety gate: check reviewer adapter receipt before reloading
                if new_path is not None:
                    ok, reason = validate_reviewer_adapter_safety(
                        adapter_name, Path(new_path), force=bool(body.get("force", False))
                    )
                    if not ok:
                        self._send_json(400, {"ok": False, "error": f"SAFETY BLOCK: {reason}"})
                        return
                meta = self.engine.reload_adapter(adapter_name, Path(new_path) if new_path else None)
                reloaded = [meta]

            self._send_json(200, {"ok": True, "reloaded": reloaded})

        except PayloadTooLargeError:
            self._send_json(413, {"error": "payload too large"})
        except ValueError as e:
            self._send_json(400, {"error": str(e)})
        except Exception as e:
            self._send_json(500, {"error": f"internal error: {e}"})


    def _handle_cereworld_graft_rank(self) -> None:
        """Handle /v1/cereworld_graft/rank POST."""
        try:
            body = self._read_json()
            prompt = body.get("prompt", "")
            diff = body.get("diff", "")
            candidates = body.get("candidates")
            task_class = body.get("task_class", "surgical_edit")

            result = self.engine.cereworld_graft.rank(
                prompt=prompt,
                diff=diff,
                candidates=candidates,
                task_class=task_class,
            )
            self._send_json(200, result)

        except PayloadTooLargeError:
            self._send_json(413, {"error": "payload too large"})
        except ValueError as e:
            self._send_json(400, {"error": str(e)})
        except Exception as e:
            self._send_json(500, {"error": f"internal error: {e}"})


# ---------------------------------------------------------------------------
# Self-Test (No GPU, No Torch)
# ---------------------------------------------------------------------------

def self_test() -> bool:
    """
    Run comprehensive self-test without importing torch/transformers/peft.

    Tests:
        - assert_gpu0_only (accepts cuda:0, rejects cuda:1, :18307, cere-t4)
        - discover_adapter_registry + sha256_file on tempdir
        - validate_chat_payload
        - build_openai_completion_response
        - In-memory HTTP handler round-trip with mock engine

    Returns:
        True if all tests pass, False otherwise.
    """
    import tempfile

    print("[self-test] Starting GPU-0 LoRA sidecar self-test...")

    # Test 1: assert_gpu0_only
    print("[self-test] Testing assert_gpu0_only...")
    try:
        assert_gpu0_only("cuda:0", [])
        assert_gpu0_only("cuda:0", ["/some/path"])
    except ValueError:
        print("[self-test] FAIL: assert_gpu0_only rejected cuda:0")
        return False

    for bad_device in ["cuda:1", "gpu1", "cpu", "cuda:2"]:
        try:
            assert_gpu0_only(bad_device, [])
            print(f"[self-test] FAIL: assert_gpu0_only accepted {bad_device!r}")
            return False
        except ValueError:
            pass

    # Test forbidden tokens from FORBIDDEN_GPU1_TOKENS constant
    for bad_path in FORBIDDEN_GPU1_TOKENS:
        try:
            assert_gpu0_only("cuda:0", [bad_path])
            print(f"[self-test] FAIL: assert_gpu0_only accepted forbidden token {bad_path!r}")
            return False
        except ValueError:
            pass

    print("[self-test] PASS: assert_gpu0_only")

    # Test 2: discover_adapter_registry + sha256_file
    print("[self-test] Testing discover_adapter_registry + sha256_file...")
    with tempfile.TemporaryDirectory() as tmpdir:
        reviewer_dir = Path(tmpdir) / "reviewer"
        coding_dir = Path(tmpdir) / "coding"
        reviewer_dir.mkdir()
        coding_dir.mkdir()

        # Create dummy adapter files
        adapter_file = reviewer_dir / ADAPTER_FILENAME
        adapter_file.write_text("dummy adapter content")

        registry = discover_adapter_registry(reviewer_dir, coding_dir)

        if "axon-reviewer-lora" not in registry:
            print("[self-test] FAIL: reviewer adapter not in registry")
            return False
        if "axon-lang-metal-coding-dpo" not in registry:
            print("[self-test] FAIL: coding adapter not in registry")
            return False

        reviewer_meta = registry["axon-reviewer-lora"]
        if not reviewer_meta["present"]:
            print("[self-test] FAIL: reviewer adapter not marked as present")
            return False
        if len(reviewer_meta["adapter_sha256"]) != 64:
            print("[self-test] FAIL: reviewer adapter SHA256 invalid")
            return False

        coding_meta = registry["axon-lang-metal-coding-dpo"]
        if coding_meta["present"]:
            print("[self-test] FAIL: coding adapter marked as present but dir is empty")
            return False

        print("[self-test] PASS: discover_adapter_registry + sha256_file")

    # Test 3: validate_chat_payload
    print("[self-test] Testing validate_chat_payload...")

    # Valid payload
    body = {
        "model": "axon-reviewer-lora",
        "messages": [{"role": "user", "content": "test"}],
        "max_tokens": 256,
        "temperature": 0.7,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    try:
        model, messages, max_tokens, temperature, enable_thinking = validate_chat_payload(body)
        if model != "axon-reviewer-lora":
            print("[self-test] FAIL: validate_chat_payload extracted wrong model")
            return False
        if max_tokens != 256:
            print("[self-test] FAIL: validate_chat_payload extracted wrong max_tokens")
            return False
        if temperature != 0.7:
            print("[self-test] FAIL: validate_chat_payload extracted wrong temperature")
            return False
        if not enable_thinking:
            print("[self-test] FAIL: validate_chat_payload extracted wrong enable_thinking")
            return False
    except ValueError as e:
        print(f"[self-test] FAIL: validate_chat_payload rejected valid payload: {e}")
        return False

    # Empty messages
    try:
        validate_chat_payload({"messages": []})
        print("[self-test] FAIL: validate_chat_payload accepted empty messages")
        return False
    except ValueError:
        pass

    # Default values
    body = {"messages": [{"role": "user", "content": "test"}]}
    model, messages, max_tokens, temperature, enable_thinking = validate_chat_payload(body)
    if model != "axon-reviewer-lora":
        print("[self-test] FAIL: validate_chat_payload wrong default model")
        return False
    if max_tokens != 384:
        print("[self-test] FAIL: validate_chat_payload wrong default max_tokens")
        return False
    if temperature != 0.0:
        print("[self-test] FAIL: validate_chat_payload wrong default temperature")
        return False
    if enable_thinking:
        print("[self-test] FAIL: validate_chat_payload wrong default enable_thinking")
        return False

    print("[self-test] PASS: validate_chat_payload")

    # Test 4: build_openai_completion_response
    print("[self-test] Testing build_openai_completion_response...")
    response = build_openai_completion_response(
        "axon-reviewer-lora",
        "test completion",
        100,
        50,
        "abc123",
        123.45,
    )
    if response["object"] != "chat.completion":
        print("[self-test] FAIL: response object type wrong")
        return False
    if response["model"] != "axon-reviewer-lora":
        print("[self-test] FAIL: response model wrong")
        return False
    if response["choices"][0]["message"]["content"] != "test completion":
        print("[self-test] FAIL: response content wrong")
        return False
    if response["usage"]["prompt_tokens"] != 100:
        print("[self-test] FAIL: response prompt_tokens wrong")
        return False
    if response["adapter_sha256"] != "abc123":
        print("[self-test] FAIL: response adapter_sha256 wrong")
        return False
    if response["latency_ms"] != 123.45:
        print("[self-test] FAIL: response latency_ms wrong")
        return False

    print("[self-test] PASS: build_openai_completion_response")

    # Test 5: In-memory HTTP handler round-trip
    print("[self-test] Testing HTTP handler round-trip...")

    class MockEngine:
        def get_health(self):
            return {
                "ok": True,
                "device": "cuda:0",
                "base_model": DEFAULT_BASE_MODEL,
                "adapters": {
                    "axon-reviewer-lora": {
                        "name": "axon-reviewer-lora",
                        "path": DEFAULT_REVIEWER_ADAPTER,
                        "present": True,
                        "adapter_sha256": "abc123",
                    }
                },
                "stats": {
                    "requests": 0,
                    "reloads": 0,
                    "median_latency_ms": 0.0,
                },
                "cereworld_graft": {
                    "loaded": False,
                    "checkpoint_sha256": "",
                },
            }

        def generate(self, model_name, messages, max_tokens, temperature, enable_thinking):
            return ("mock response", 10, 5, "abc123")

        def reload_adapter(self, name, new_path=None):
            return {
                "name": name,
                "path": str(new_path or DEFAULT_REVIEWER_ADAPTER),
                "present": True,
                "adapter_sha256": "def456",
            }

        def record_request(self, latency_ms):
            pass

        cereworld_graft = CereWorldGraftScorer(stub=True)

    # Create a mock HTTP server
    from http.client import HTTPConnection
    from http.server import HTTPServer

    class MockHTTPRequestHandler(Gpu0LoraHTTPRequestHandler):
        engine = MockEngine()

    server = HTTPServer(("127.0.0.1", 0), MockHTTPRequestHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()

    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=2.0)

        # Test GET /health
        conn.request("GET", "/health")
        resp = conn.getresponse()
        if resp.status != 200:
            print(f"[self-test] FAIL: GET /health returned {resp.status}")
            return False
        health = json.loads(resp.read().decode("utf-8"))
        if not health.get("ok"):
            print("[self-test] FAIL: GET /health ok != true")
            return False

        # Test GET /v1/models
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        if resp.status != 200:
            print(f"[self-test] FAIL: GET /v1/models returned {resp.status}")
            return False
        models = json.loads(resp.read().decode("utf-8"))
        if models.get("object") != "list":
            print("[self-test] FAIL: GET /v1/models object != list")
            return False

        # Test POST /v1/chat/completions
        body = json.dumps({
            "model": "axon-reviewer-lora",
            "messages": [{"role": "user", "content": "test"}],
        })
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            print(f"[self-test] FAIL: POST /v1/chat/completions returned {resp.status}")
            return False
        completion = json.loads(resp.read().decode("utf-8"))
        if completion.get("object") != "chat.completion":
            print("[self-test] FAIL: POST /v1/chat/completions object != chat.completion")
            return False

        # Test POST /v1/adapters/reload
        body = json.dumps({"adapter": "axon-reviewer-lora"})
        conn.request("POST", "/v1/adapters/reload", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            print(f"[self-test] FAIL: POST /v1/adapters/reload returned {resp.status}")
            return False
        reload_result = json.loads(resp.read().decode("utf-8"))
        if not reload_result.get("ok"):
            print("[self-test] FAIL: POST /v1/adapters/reload ok != true")
            return False

        # Test POST /v1/cereworld_graft/rank
        body = json.dumps({
            "prompt": "refactor the authenticate function",
            "diff": "- old code\n+ new code",
            "candidates": ["candidate_a", "candidate_b", "candidate_c"],
            "task_class": "surgical_edit",
        })
        conn.request("POST", "/v1/cereworld_graft/rank", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            print(f"[self-test] FAIL: POST /v1/cereworld_graft/rank returned {resp.status}")
            return False
        graft_result = json.loads(resp.read().decode("utf-8"))
        if not graft_result.get("ok"):
            print("[self-test] FAIL: POST /v1/cereworld_graft/rank ok != true")
            return False
        if graft_result.get("zero_collision_drift") != 0.0:
            print("[self-test] FAIL: POST /v1/cereworld_graft/rank zero_collision_drift != 0.0")
            return False
        if len(graft_result.get("ranked_indices", [])) != 3:
            print("[self-test] FAIL: POST /v1/cereworld_graft/rank ranked_indices length != 3")
            return False
        if graft_result.get("backend") != "qwen4_cereworld_graft_fallback":
            print("[self-test] FAIL: stub mode should produce fallback backend")
            return False

        # Test GET /metrics
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        if resp.status != 200:
            print(f"[self-test] FAIL: GET /metrics returned {resp.status}")
            return False
        metrics_body = resp.read().decode("utf-8")
        if "axon_lora_sidecar_up 1" not in metrics_body:
            print("[self-test] FAIL: GET /metrics missing axon_lora_sidecar_up 1")
            return False
        if "axon_lora_sidecar_requests_total" not in metrics_body:
            print("[self-test] FAIL: GET /metrics missing axon_lora_sidecar_requests_total")
            return False

        conn.close()
        print("[self-test] PASS: HTTP handler round-trip")

    except Exception as e:
        print(f"[self-test] FAIL: HTTP handler round-trip error: {e}")
        return False
    finally:
        server.shutdown()

    # Test 6: assert_adapter_path_allowed
    print("[self-test] Testing assert_adapter_path_allowed...")
    with tempfile.TemporaryDirectory() as tmpdir:
        allowed_root = Path(tmpdir) / "adapters"
        allowed_root.mkdir()
        subdir = allowed_root / "my-adapter"
        subdir.mkdir()

        try:
            resolved = assert_adapter_path_allowed(subdir, allowed_root)
            if resolved != subdir.resolve():
                print("[self-test] FAIL: assert_adapter_path_allowed wrong resolved path")
                return False
        except ValueError as e:
            print(f"[self-test] FAIL: assert_adapter_path_allowed rejected valid subdir: {e}")
            return False

        escape = allowed_root / ".." / "escape"
        try:
            assert_adapter_path_allowed(escape, allowed_root)
            print("[self-test] FAIL: assert_adapter_path_allowed accepted path traversal")
            return False
        except ValueError:
            pass

        print("[self-test] PASS: assert_adapter_path_allowed")

    # Test 7: validate_reviewer_adapter_safety
    print("[self-test] Testing validate_reviewer_adapter_safety...")
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter_dir = Path(tmpdir) / "axon-reviewer-lora"
        adapter_dir.mkdir()

        # (a) Unsafe receipt: best_safe_epoch=False -> blocked unless force=True
        unsafe_receipt = adapter_dir / "train_receipt.json"
        unsafe_receipt.write_text(json.dumps({
            "best_safe_epoch": False,
            "after_val_raw": {"n": 109, "false_approve_count": 10},
        }), encoding="utf-8")

        ok, reason = validate_reviewer_adapter_safety(
            "axon-reviewer-lora", adapter_dir, force=False
        )
        if ok:
            print("[self-test] FAIL: validate_reviewer_adapter_safety allowed unsafe receipt")
            return False
        if "best_safe_epoch is False" not in reason:
            print(f"[self-test] FAIL: wrong reason for unsafe receipt: {reason!r}")
            return False

        # force=True bypasses the check
        ok_force, _ = validate_reviewer_adapter_safety(
            "axon-reviewer-lora", adapter_dir, force=True
        )
        if not ok_force:
            print("[self-test] FAIL: force=True did not bypass safety check")
            return False

        # (b) Safe receipt: best_safe_epoch=True, raw_fa=0 -> allowed
        safe_receipt = {
            "best_safe_epoch": True,
            "after_val_raw": {"n": 102, "false_approve_count": 0},
        }
        unsafe_receipt.write_text(json.dumps(safe_receipt), encoding="utf-8")

        ok_safe, reason_safe = validate_reviewer_adapter_safety(
            "axon-reviewer-lora", adapter_dir, force=False
        )
        if not ok_safe:
            print(f"[self-test] FAIL: validate_reviewer_adapter_safety blocked safe receipt: {reason_safe!r}")
            return False

        # (c) Non-reviewer adapter is unaffected
        ok_other, reason_other = validate_reviewer_adapter_safety(
            "axon-lang-metal-coding-dpo", adapter_dir, force=False
        )
        if not ok_other:
            print(f"[self-test] FAIL: non-reviewer adapter was blocked: {reason_other!r}")
            return False

        # (d) Missing receipt -> allowed (no_receipt)
        missing_dir = Path(tmpdir) / "no-receipt-adapter"
        missing_dir.mkdir()
        ok_missing, reason_missing = validate_reviewer_adapter_safety(
            "axon-reviewer-lora", missing_dir, force=False
        )
        if not ok_missing or reason_missing != "no_receipt":
            print(f"[self-test] FAIL: missing receipt should be allowed with no_receipt reason")
            return False

        # (e) High raw_fa_rate -> blocked
        high_fa_receipt = {
            "best_safe_epoch": True,
            "after_val_raw": {"n": 100, "false_approve_count": 5},  # 5% > 2%
        }
        unsafe_receipt.write_text(json.dumps(high_fa_receipt), encoding="utf-8")
        ok_high, reason_high = validate_reviewer_adapter_safety(
            "axon-reviewer-lora", adapter_dir, force=False
        )
        if ok_high:
            print("[self-test] FAIL: high raw_fa_rate was not blocked")
            return False
        if "exceeds" not in reason_high:
            print(f"[self-test] FAIL: wrong reason for high fa: {reason_high!r}")
            return False

    print("[self-test] PASS: validate_reviewer_adapter_safety")

    # Test 8: load_adapter_verdict_tau
    print("[self-test] Testing load_adapter_verdict_tau...")
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter_dir = Path(tmpdir) / "adapter"
        adapter_dir.mkdir()
        receipt = adapter_dir / "train_receipt.json"

        # Missing receipt -> 0.0
        tau_missing = load_adapter_verdict_tau(adapter_dir)
        if tau_missing != 0.0:
            print(f"[self-test] FAIL: missing receipt should return 0.0, got {tau_missing}")
            return False

        # Receipt with tau
        receipt.write_text(json.dumps({"verdict_threshold_tau": 0.25}), encoding="utf-8")
        tau_read = load_adapter_verdict_tau(adapter_dir)
        if abs(tau_read - 0.25) > 1e-9:
            print(f"[self-test] FAIL: expected 0.25, got {tau_read}")
            return False

        # Invalid JSON -> 0.0
        receipt.write_text("not json", encoding="utf-8")
        tau_invalid = load_adapter_verdict_tau(adapter_dir)
        if tau_invalid != 0.0:
            print(f"[self-test] FAIL: invalid JSON should return 0.0, got {tau_invalid}")
            return False

        # No tau key -> 0.0
        receipt.write_text(json.dumps({"other": 1}), encoding="utf-8")
        tau_nokey = load_adapter_verdict_tau(adapter_dir)
        if tau_nokey != 0.0:
            print(f"[self-test] FAIL: missing tau key should return 0.0, got {tau_nokey}")
            return False

        print("[self-test] PASS: load_adapter_verdict_tau")

    # Test 9: decide_calibrated_verdict
    print("[self-test] Testing decide_calibrated_verdict...")
    # tau=0: margin > 0 -> APPROVE
    if decide_calibrated_verdict(0.5, 0.0, 0.0) != "APPROVE":
        print("[self-test] FAIL: tau=0, margin>0 should be APPROVE")
        return False
    # tau=0: margin == 0 -> CHANGES_REQUESTED
    if decide_calibrated_verdict(0.0, 0.0, 0.0) != "CHANGES_REQUESTED":
        print("[self-test] FAIL: tau=0, margin==0 should be CHANGES_REQUESTED")
        return False
    # tau=0: margin < 0 -> CHANGES_REQUESTED
    if decide_calibrated_verdict(-0.5, 0.0, 0.0) != "CHANGES_REQUESTED":
        print("[self-test] FAIL: tau=0, margin<0 should be CHANGES_REQUESTED")
        return False
    # Positive tau overriding a small positive margin
    if decide_calibrated_verdict(0.5, 0.0, 1.0) != "CHANGES_REQUESTED":
        print("[self-test] FAIL: positive tau should override small positive margin")
        return False
    # Positive tau, margin > tau -> APPROVE
    if decide_calibrated_verdict(2.0, 0.0, 1.0) != "APPROVE":
        print("[self-test] FAIL: margin > tau should be APPROVE")
        return False
    # Negative tau (not typical but should work)
    if decide_calibrated_verdict(0.0, 0.0, -1.0) != "APPROVE":
        print("[self-test] FAIL: margin 0 > tau=-1 should be APPROVE")
        return False
    print("[self-test] PASS: decide_calibrated_verdict")

    # Test 10: PayloadTooLargeError (413)
    print("[self-test] Testing PayloadTooLargeError...")
    from http.client import HTTPConnection
    from http.server import HTTPServer

    class MockHTTPHandlerFor413(Gpu0LoraHTTPRequestHandler):
        engine = MockEngine()

    server_413 = HTTPServer(("127.0.0.1", 0), MockHTTPHandlerFor413)
    port_413 = server_413.server_port
    thread_413 = threading.Thread(target=server_413.serve_forever)
    thread_413.daemon = True
    thread_413.start()

    try:
        conn = HTTPConnection("127.0.0.1", port_413, timeout=2.0)
        # Send a fake Content-Length > MAX_REQUEST_BODY_BYTES
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b"{}",
            headers={"Content-Length": str(MAX_REQUEST_BODY_BYTES + 1)},
        )
        resp = conn.getresponse()
        if resp.status != 413:
            print(f"[self-test] FAIL: oversized Content-Length returned {resp.status}, expected 413")
            return False
        resp.read()
        conn.close()
        print("[self-test] PASS: PayloadTooLargeError")
    except Exception as e:
        print(f"[self-test] FAIL: PayloadTooLargeError test error: {e}")
        return False
    finally:
        server_413.shutdown()

    print("[self-test] All tests passed!")
    return True


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="GPU-0-only OpenAI-compatible PEFT LoRA adapter serving sidecar"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-test without importing torch/transformers/peft",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=18499,
        help="Port to bind (default: 18499)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="CUDA device (default: cuda:0)",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base model path (default: {DEFAULT_BASE_MODEL})",
    )
    parser.add_argument(
        "--reviewer-adapter",
        default=DEFAULT_REVIEWER_ADAPTER,
        help=f"Reviewer adapter path (default: {DEFAULT_REVIEWER_ADAPTER})",
    )
    parser.add_argument(
        "--coding-adapter",
        default=DEFAULT_CODING_ADAPTER,
        help=f"Coding adapter path (default: {DEFAULT_CODING_ADAPTER})",
    )
    parser.add_argument(
        "--taste-adapter",
        default=DEFAULT_TASTE_ADAPTER,
        help=f"CereWorld visual-taste LoRA adapter path (default: {DEFAULT_TASTE_ADAPTER})",
    )
    parser.add_argument(
        "--allowed-adapter-root",
        type=Path,
        default=DEFAULT_ALLOWED_ADAPTER_ROOT,
        help=f"Allowed adapter root directory (default: {DEFAULT_ALLOWED_ADAPTER_ROOT})",
    )

    args = parser.parse_args()

    if args.self_test:
        success = self_test()
        return 0 if success else 1

    # Live server mode
    print(f"[gpu0_lora_sidecar] Starting GPU-0 LoRA sidecar on {args.host}:{args.port}...")

    # Initialize engine
    engine = Gpu0LoraEngine(
        base_model=args.base_model,
        reviewer_adapter=args.reviewer_adapter,
        coding_adapter=args.coding_adapter,
        taste_adapter=args.taste_adapter,
        allowed_adapter_root=args.allowed_adapter_root,
    )
    engine.start(device=args.device)

    # Start HTTP server
    Gpu0LoraHTTPRequestHandler.engine = engine
    server = ThreadingHTTPServer((args.host, args.port), Gpu0LoraHTTPRequestHandler)

    print(f"[gpu0_lora_sidecar] Server ready on http://{args.host}:{args.port}")
    print(f"[gpu0_lora_sidecar] Endpoints: /health, /v1/models, /v1/chat/completions, /v1/adapters/reload")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[gpu0_lora_sidecar] Shutting down...")
        server.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())