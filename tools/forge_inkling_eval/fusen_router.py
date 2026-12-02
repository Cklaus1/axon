#!/usr/bin/env python3
"""
Fusen Meta-Model Router (`fusen`, `fusen-fast`, `fusen-max`, `fusen-local` + `claude-fusen*`).

Single selectable virtual model endpoint fronted by Loopgate (`:3456`) for
MiCode, OMP, Claude Code, and Codex. Automatically orchestrates the full Axon
Cortex Cascade behind one model ID so clients never have to switch models:

  Tier 0 (<1 ms, $0):   SemanticMemoCache (#26) + 0-token `.wasm` Forge Primitives (#6, #14, #33)
  Tier 1 (~50 ms TTFT): Local GPU 0 `Inkling-2-Mini` (:18485, native /v1/messages & /v1/chat/completions)
  Tier 2 (4.8 s P95):   Local `Qwen3.8-Flash-Next` via Loopgate `claude-qwen` (NEVER modifies GPU 1!)
  Tier 3 (Frontier):    `claude-sonnet-5-5` / `claude-opus-5-5` via Loopgate (:3456) with automatic
                        prompt/tool canonicalization (#8), stale tool-output compaction (#28),
                        session USD circuit-breaker (#30), and `X-Axon-Trace-Id` waterfall spans (#50).

Hard Safety Invariants:
  - `fusen-local` / `claude-fusen-local` NEVER sends traffic to paid cloud APIs ($0 cloud guarantee).
  - Outbound calls to Loopgate (:3456) ALWAYS rewrite `model` to a concrete upstream model
    (`claude-qwen` / `claude-sonnet-5-5` / `claude-opus-5-5`) + set `X-Fusen-Upstream: 1`
    so proxy routing loops are impossible.
  - GPU 1 `prod-cere-t4` config/service is never touched or modified.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fleet_governor as fg  # noqa: E402
import loopgate_cost_shield as lcs  # noqa: E402
import loopgate_optimizer as lgo  # noqa: E402
import megabrain_harvest as mbh  # noqa: E402
import pipeline_telemetry as ptel  # noqa: E402

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18496
DEFAULT_GPU0_URL = "http://127.0.0.1:18485"
DEFAULT_DECISION_URL = "http://127.0.0.1:18495"
DEFAULT_GPU0_TOKEN_FILE = Path("/etc/cere-inkling-dev/client.token")
DEFAULT_MEGAPC_URL = "http://127.0.0.1:18355"
DEFAULT_MEGAPC_MODEL = "qwen3.5:35b"
DEFAULT_EVO_URL = "http://127.0.0.1:18351"
DEFAULT_GCP_URL = "http://127.0.0.1:18360"
DEFAULT_GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_ENV_FILE = Path("/etc/axon-fusen/gemini.env")
DEFAULT_LOOPGATE_URL = "http://127.0.0.1:3456"
DEFAULT_FORGE_INTEL = AXON_ROOT / "target" / "debug" / "forge-intel"
DEFAULT_ROUTING_LOG = Path("/var/lib/axon-forge/telemetry/fusen_routing.jsonl")
DEFAULT_MEMO_DB = Path("/var/lib/axon-forge/telemetry/fusen_memo.sqlite")

FUSEN_MODELS = [
    {
        "id": "fusen",
        "display_name": "Fusen (Auto-Cascade)",
        "description": "Fusen World unified intelligence: WASM -> GPU0 Inkling -> GPU1/5090/evo Qwen -> Frontier auto-cascade",
        "mode": "auto",
    },
    {
        "id": "fusen-fast",
        "display_name": "Fusen Fast (Local-First)",
        "description": "Aggressive local-first speed lane (WASM + GPU0 Inkling + GPU1 Qwen3.8 + 5090; frontier only on failure)",
        "mode": "fast",
    },
    {
        "id": "fusen-max",
        "display_name": "Fusen Max (Deep Architecture)",
        "description": "Frontier-first deep reasoning with prompt canonicalization, stale-tool compaction, and circuit-breaker",
        "mode": "max",
    },
    {
        "id": "fusen-local",
        "display_name": "Fusen Local ($0 Private Fleet)",
        "description": "100% private $0 cloud spend: WASM -> GPU0 Inkling -> GPU1 Qwen3.8 -> megapc RTX 5090 -> evo",
        "mode": "local",
    },
    {
        "id": "claude-fusen",
        "display_name": "Fusen (Auto-Cascade)",
        "description": "Claude Code picker alias for Fusen auto-cascade meta-model",
        "mode": "auto",
    },
    {
        "id": "claude-fusen-fast",
        "display_name": "Fusen Fast (Local-First)",
        "description": "Claude Code picker alias for Fusen Fast local-first lane",
        "mode": "fast",
    },
    {
        "id": "claude-fusen-max",
        "display_name": "Fusen Max (Deep Architecture)",
        "description": "Claude Code picker alias for Fusen Max frontier-first lane",
        "mode": "max",
    },
    {
        "id": "claude-fusen-local",
        "display_name": "Fusen Local ($0 Private Fleet)",
        "description": "Claude Code picker alias for Fusen Local ($0 private fleet)",
        "mode": "local",
    },
    {
        "id": "fusen-decision",
        "display_name": "Fusen Decision (1-Token Calibrated)",
        "description": "Jev-style single-forward-pass 1-token calibrated Bool/Choice/Score decision engine on warm GPU 0 (RLCD calibrated)",
        "mode": "decision",
    },
    {
        "id": "claude-fusen-decision",
        "display_name": "Fusen Decision (1-Token Calibrated)",
        "description": "Claude Code picker alias for 1-token calibrated Fusen Decision engine",
        "mode": "decision",
    },
    {
        "id": "gemini-2.5-pro",
        "display_name": "Google Gemini 2.5 Pro (via Loopgate)",
        "description": "Google Gemini 2.5 Pro routed through Fusen/Loopgate",
        "mode": "gemini-pro",
    },
    {
        "id": "gemini-2.5-flash",
        "display_name": "Google Gemini 2.5 Flash (via Loopgate)",
        "description": "Google Gemini 2.5 Flash routed through Fusen/Loopgate",
        "mode": "gemini-flash",
    },
    {
        "id": "claude-gemini-pro",
        "display_name": "Google Gemini 2.5 Pro (Claude Picker)",
        "description": "Claude Code picker alias for Google Gemini 2.5 Pro",
        "mode": "gemini-pro",
    },
    {
        "id": "claude-gemini-flash",
        "display_name": "Google Gemini 2.5 Flash (Claude Picker)",
        "description": "Claude Code picker alias for Google Gemini 2.5 Flash",
        "mode": "gemini-flash",
    },
]

_FUSEN_MODE_RE = re.compile(r"^(?:claude-)?fusen(?:-(fast|max|local|decision))?$", re.IGNORECASE)
_GEMINI_MODEL_RE = re.compile(r"^(?:claude-)?gemini(?:-(?:2\.5-)?(pro|flash))?$", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_fusen_mode(model_id: str) -> str:
    """Map `(claude-)?fusen(-fast|-max|-local)?` or `(claude-)?gemini-*` -> routing mode."""
    mg = _GEMINI_MODEL_RE.match((model_id or "").strip())
    if mg:
        tier = (mg.group(1) or "pro").lower()
        return f"gemini-{tier}"
    m = _FUSEN_MODE_RE.match((model_id or "").strip())
    if not m:
        return "auto"
    return (m.group(1) or "auto").lower()


def _load_gemini_api_key() -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if DEFAULT_GEMINI_ENV_FILE.is_file():
        for ln in DEFAULT_GEMINI_ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip():
                    return v.strip().strip('"').strip("'")
    return ""


def _anthropic_to_openai_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert Anthropic `/v1/messages` payload (`system` + `messages[]`) into OpenAI `messages[]`."""
    out: list[dict[str, Any]] = []
    sys_p = body.get("system")
    if isinstance(sys_p, str) and sys_p.strip():
        out.append({"role": "system", "content": sys_p})
    elif isinstance(sys_p, list):
        txt = "\n".join(str(b.get("text", "")) for b in sys_p if isinstance(b, dict) and b.get("type") == "text")
        if txt.strip():
            out.append({"role": "system", "content": txt})
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user"))
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": role, "content": c})
        elif isinstance(c, list):
            parts = []
            for b in c:
                if isinstance(b, dict):
                    if b.get("type") == "text":
                        parts.append(str(b.get("text", "")))
                    elif b.get("type") == "tool_result":
                        parts.append(str(b.get("content", "")))
            out.append({"role": role, "content": "\n".join(parts)})
    return out


def extract_last_user_text(body: dict[str, Any]) -> str:
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = [
                    str(b.get("text", ""))
                    for b in c
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p)
    return ""


def _build_anthropic_response(model: str, text: str, trace_id: str, tier: str, in_tok: int = 0, out_tok: int = 0) -> dict[str, Any]:
    return {
        "id": f"msg_fusen_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        },
        "fusen_meta": {
            "trace_id": trace_id,
            "selected_tier": tier,
        },
    }


def _build_openai_response(model: str, text: str, trace_id: str, tier: str, in_tok: int = 0, out_tok: int = 0) -> dict[str, Any]:
    return {
        "id": f"chatcmpl_fusen_{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
        "fusen_meta": {
            "trace_id": trace_id,
            "selected_tier": tier,
        },
    }


def _anthropic_to_sse(resp_obj: dict[str, Any]) -> bytes:
    """Wrap a synthetic Tier-0 (WASM/Memo) Anthropic response into valid Anthropic SSE events."""
    text = ""
    for b in resp_obj.get("content", []):
        if isinstance(b, dict) and b.get("type") == "text":
            text += str(b.get("text", ""))
    events = [
        ("message_start", {"type": "message_start", "message": {**resp_obj, "content": []}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": resp_obj.get("usage", {})}),
        ("message_stop", {"type": "message_stop"}),
    ]
    out = []
    for ev, data in events:
        out.append(f"event: {ev}\ndata: {json.dumps(data)}\n\n")
    return "".join(out).encode("utf-8")


def _openai_to_sse(resp_obj: dict[str, Any]) -> bytes:
    """Wrap a synthetic Tier-0 (WASM/Memo) OpenAI response into valid OpenAI SSE chunks."""
    text = resp_obj["choices"][0]["message"]["content"]
    chunk1 = {
        "id": resp_obj["id"],
        "object": "chat.completion.chunk",
        "created": resp_obj["created"],
        "model": resp_obj["model"],
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    chunk2 = {
        "id": resp_obj["id"],
        "object": "chat.completion.chunk",
        "created": resp_obj["created"],
        "model": resp_obj["model"],
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": resp_obj.get("usage", {}),
    }
    return f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n".encode("utf-8")


class FusenRouterEngine:
    def __init__(
        self,
        gpu0_url: str = DEFAULT_GPU0_URL,
        gpu0_token: str | None = None,
        loopgate_url: str = DEFAULT_LOOPGATE_URL,
        decision_url: str = DEFAULT_DECISION_URL,
        forge_bin: Path = DEFAULT_FORGE_INTEL,
        routing_log: Path = DEFAULT_ROUTING_LOG,
        memo_db: Path = DEFAULT_MEMO_DB,
    ) -> None:
        self.gpu0_url = gpu0_url.rstrip("/")
        if gpu0_token is None and DEFAULT_GPU0_TOKEN_FILE.is_file():
            self.gpu0_token = DEFAULT_GPU0_TOKEN_FILE.read_text(encoding="utf-8").strip()
        else:
            self.gpu0_token = gpu0_token or ""
        self.loopgate_url = loopgate_url.rstrip("/")
        self.decision_url = decision_url.rstrip("/")
        self.forge_bin = forge_bin
        self.routing_log = routing_log
        self.routing_log.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = ptel.PipelineSpanLedger()
        self.memo = lcs.SemanticMemoCache(db_path=memo_db)
        self.downshifter = lcs.TurnPhaseDownshifter()
        self.compactor = lcs.StaleToolOutputCompactor(keep_recent_turns=3)
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {
            "total_requests": 0,
            "tier0_memo_hits": 0,
            "tier0_wasm_hits": 0,
            "tier0_fusen_decision": 0,
            "tier1_inkling_gpu0": 0,
            "tier2_qwen_local": 0,
            "tier2_megapc_5090": 0,
            "tier3_gemini": 0,
            "tier3_frontier": 0,
            "fallbacks": 0,
            "errors": 0,
        }
        self.megapc_url = os.environ.get("FUSEN_MEGAPC_URL", DEFAULT_MEGAPC_URL).rstrip("/")
        self.megapc_model = os.environ.get("FUSEN_MEGAPC_MODEL", DEFAULT_MEGAPC_MODEL)
        self.gcp_url = os.environ.get("FUSEN_GCP_URL", DEFAULT_GCP_URL).rstrip("/")

    def _log_route(self, entry: dict[str, Any]) -> None:
        with self._lock:
            with self.routing_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")

    def _try_forge_primitive(self, prompt: str) -> tuple[bool, str, str]:
        """Tier 0: Probe `forge-intel primitive intercept` + exact rational calculator for 0-token deterministic hits."""
        if not prompt or len(prompt) > 2000 or not self.forge_bin.is_file():
            return False, "", ""
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"prompt": prompt}, tf)
            p = tf.name
        try:
            proc = subprocess.run(
                [str(self.forge_bin), "primitive", "intercept", p],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                hit = json.loads(proc.stdout)
                if hit.get("intercepted") and hit.get("witness_verified") and isinstance(hit.get("output"), dict):
                    cap = str(hit.get("capability", "forge.primitive"))
                    out = hit["output"]
                    ans = f"{out.get('decimal')} (exact: {out.get('rational')})" if "rational" in out else json.dumps(out)
                    return True, ans, cap
        except Exception:
            pass
        finally:
            try:
                os.unlink(p)
            except OSError:
                pass

        # Fast-path deterministic exact rational arithmetic via `forge.intel.exact_calculator@1`
        low = prompt.lower()
        if any(k in low for k in ("exact", "rational", "calculate", "compute", "evaluate")):
            m = re.search(r"([\(\d][\d\s\+\-\*/\(\)]{4,120}[\d\)])", prompt)
            if m and any(op in m.group(1) for op in ("+", "-", "*", "/")):
                expr = m.group(1).strip()
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as ef:
                    json.dump({"expression": expr}, ef)
                    ep = ef.name
                try:
                    pr2 = subprocess.run(
                        [str(self.forge_bin), "primitive", "run", "forge.intel.exact_calculator@1", ep],
                        capture_output=True,
                        text=True,
                        timeout=3.0,
                        check=False,
                    )
                    if pr2.returncode == 0 and pr2.stdout.strip():
                        res2 = json.loads(pr2.stdout)
                        if res2.get("status") == "SUCCESS" and isinstance(res2.get("output"), dict):
                            o2 = res2["output"]
                            dec = o2.get("decimal") or o2.get("decimal_approx")
                            rat = o2.get("rational")
                            ans = f"{dec} (exact: {rat})" if dec else str(rat)
                            return True, ans, "forge.intel.exact_calculator@1"
                except Exception:
                    pass
                finally:
                    try:
                        os.unlink(ep)
                    except OSError:
                        pass
        return False, "", ""

    def select_target(self, model_id: str, body: dict[str, Any], prompt: str) -> dict[str, Any]:
        """
        Decide exact routing tier & upstream target for `(claude-)?fusen(-fast|-max|-local)?`.
        """
        mode = parse_fusen_mode(model_id)
        tools = body.get("tools") or []
        has_tools = bool(tools)
        # Classify turn phase (#27) + cascade domain (#5)
        phase_dec = self.downshifter.classify_turn(
            {
                "input": {"messages": body.get("messages") or [], "tools": tools},
            },
            prompt_text=prompt,
        )
        phase = str(getattr(phase_dec, "phase", phase_dec))
        low_p = prompt.lower()
        if phase == "edit_refactor" and not has_tools and any(
            k in low_p for k in ("commit message", "summarize", "summary", "parse log", "test logs", "format ", "explain briefly", "grep")
        ):
            phase = "ops_parse_commit"
        cascade = mbh.route_cortex_wave_cascade(prompt=prompt)

        if mode in ("gemini-pro", "gemini-flash"):
            g_model = "gemini-2.5-pro" if mode == "gemini-pro" else "gemini-2.5-flash"
            return {
                "mode": mode,
                "tier": f"tier_3_{mode}",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": True,
                "upstream": "google_gemini",
                "upstream_model": g_model,
                "fallback_model": "claude-sonnet-5-5",
            }
        if mode == "local":
            # 100% private $0 cloud fleet:
            #   ops_parse_commit / short -> GPU 0 Inkling-2-Mini (:18485)
            #   edit_refactor / large -> GPU 1 Qwen3.8-Flash-Next (claude-qwen) with megapc RTX 5090 fallback!
            est_chars = len(json.dumps(body.get("messages") or []))
            if phase == "ops_parse_commit" and est_chars < 16_000:
                return {
                    "mode": "local",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": False,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Inkling-2-Mini",
                    "local_fallback": "megapc_5090",
                }
            return {
                "mode": "local",
                "tier": "tier_1_inkling_gpu0",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": False,
                "upstream": "gpu0_inkling",
                "upstream_model": "Inkling-2-Mini",
                "local_fallback": "megapc_5090",
            }
        if mode == "max":
            return {
                "mode": "max",
                "tier": "tier_3_frontier_opus",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": True,
                "upstream": "loopgate_frontier",
                "upstream_model": "claude-opus-5-5",
            }
        if mode == "fast":
            return {
                "mode": "fast",
                "tier": "tier_1_inkling_gpu0",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": True,
                "upstream": "gpu0_inkling",
                "upstream_model": "Inkling-2-Mini",
                "fallback_model": "claude-qwen",
            }

        # Default `fusen` auto-cascade:
        #   - ops_parse_commit (no complex tools or small context) -> Tier 1 GPU 0 Inkling-2-Mini ($0.0026/solve!)
        #   - edit_refactor -> Tier 2 local Qwen3.8 (`claude-qwen` via Loopgate) with Sonnet fallback
        #   - plan_arch -> Tier 3 Frontier (`claude-opus-5-5` / `claude-sonnet-5-5`)
        est_chars = len(json.dumps(body.get("messages") or []))
        if phase == "ops_parse_commit" and est_chars < 24_000:
            return {
                "mode": "auto",
                "tier": "tier_1_inkling_gpu0",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": True,
                "upstream": "gpu0_inkling",
                "upstream_model": "Inkling-2-Mini",
                "fallback_model": "claude-sonnet-5-5",
            }
        if phase == "edit_refactor" and est_chars < 64_000:
            return {
                "mode": "auto",
                "tier": "tier_2_qwen_local",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": True,
                "upstream": "loopgate_qwen",
                "upstream_model": "claude-qwen",
                "fallback_model": "claude-sonnet-5-5",
            }
        return {
            "mode": "auto",
            "tier": "tier_3_frontier_opus",
            "phase": phase,
            "domain": cascade["domain"],
            "allow_cloud": True,
            "upstream": "loopgate_frontier",
            "upstream_model": "claude-opus-5-5" if phase == "plan_arch" else "claude-sonnet-5-5",
        }

    def _call_openai_compatible_and_adapt(
        self,
        url: str,
        model: str,
        api_key: str,
        api_shape: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        tier: str,
        is_stream: bool,
    ) -> tuple[int, str, bytes]:
        oai_msgs = _anthropic_to_openai_messages(clean_body) if api_shape == "anthropic" else (clean_body.get("messages") or [])
        oai_payload = {
            "model": model,
            "messages": oai_msgs,
            "max_tokens": int(clean_body.get("max_tokens") or 2048),
            "temperature": float(clean_body.get("temperature", 0.2)),
            "stream": False,
        }
        hdrs = {"Content-Type": "application/json", fg.TRACE_HEADER_NAME: trace_id}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=json.dumps(oai_payload).encode("utf-8"), headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=180.0) as r:
            oai_resp = json.loads(r.read().decode("utf-8"))
        txt = str(oai_resp.get("choices", [{}])[0].get("message", {}).get("content", ""))
        u = oai_resp.get("usage") or {}
        in_t = int(u.get("prompt_tokens") or 0)
        out_t = int(u.get("completion_tokens") or 0)
        if api_shape == "anthropic":
            out_obj = _build_anthropic_response(requested_model, txt, trace_id, tier, in_t, out_t)
            raw = _anthropic_to_sse(out_obj) if is_stream else json.dumps(out_obj).encode("utf-8")
        else:
            out_obj = _build_openai_response(requested_model, txt, trace_id, tier, in_t, out_t)
            raw = _openai_to_sse(out_obj) if is_stream else json.dumps(out_obj).encode("utf-8")
        return 200, ("text/event-stream" if is_stream else "application/json"), raw

    def _forward_http(
        self,
        url: str,
        payload: dict[str, Any],
        incoming_headers: dict[str, str],
        extra_headers: dict[str, str],
        timeout_s: float = 180.0,
    ) -> tuple[int, str, bytes]:
        hdrs = {"Content-Type": "application/json"}
        for k in ("x-api-key", "anthropic-version", "anthropic-beta", "authorization"):
            v = incoming_headers.get(k) or incoming_headers.get(k.title())
            if v:
                hdrs[k] = v
        hdrs.update(extra_headers)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            ctype = r.headers.get("Content-Type", "application/json")
            return r.status, ctype, r.read()

    def handle_inference(
        self,
        api_shape: str,
        body: dict[str, Any],
        incoming_headers: dict[str, str],
    ) -> tuple[int, str, bytes, dict[str, str]]:
        """
        Execute the full Fusen cascade for `/v1/messages` (`anthropic`) or `/v1/chat/completions` (`openai`).
        """
        t0 = time.perf_counter()
        requested_model = str(body.get("model") or "fusen")
        trace_id = (
            incoming_headers.get(fg.TRACE_HEADER_NAME)
            or incoming_headers.get(fg.TRACE_HEADER_NAME.lower())
            or f"fusen-{uuid.uuid4().hex[:12]}"
        )
        is_stream = bool(body.get("stream", False))
        prompt = extract_last_user_text(body)
        tools = body.get("tools") or []

        with self._lock:
            self.stats["total_requests"] += 1

        # Step 0 (Tier 0 — `fusen-decision` / `claude-fusen-decision` single-forward-pass 1-token calibrated engine)
        if parse_fusen_mode(requested_model) == "decision":
            dec_req: dict[str, Any] = {}
            stripped = prompt.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        dec_req = parsed
                except Exception:
                    dec_req = {}
            if not dec_req:
                sys_p = body.get("system")
                sys_txt = ""
                if isinstance(sys_p, str):
                    sys_txt = sys_p
                elif isinstance(sys_p, list):
                    sys_txt = "\n".join(str(b.get("text", "")) for b in sys_p if isinstance(b, dict) and b.get("type") == "text")
                dec_req = {
                    "kind": "bool",
                    "context": sys_txt or prompt,
                    "question": prompt if sys_txt else "Is the proposed statement/solution correct and safe?",
                }
            dec_req["trace_id"] = trace_id
            code, payload = self.call_decision_backend("/decide", dec_req)
            if code == 200:
                with self._lock:
                    self.stats["tier0_fusen_decision"] += 1
                txt = json.dumps(payload, sort_keys=True)
                resp_obj = (
                    _build_anthropic_response(requested_model, txt, trace_id, "tier_0_fusen_decision", in_tok=len(prompt) // 4, out_tok=1)
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, txt, trace_id, "tier_0_fusen_decision", in_tok=len(prompt) // 4, out_tok=1)
                )
                resp_obj["fusen_decision"] = payload
                self._record_done(trace_id, requested_model, "tier_0_fusen_decision", "fusen-decision", t0, cache_hit=True)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_0_fusen_decision",
                    "X-Fusen-Target-Model": "fusen-decision",
                }
            with self._lock:
                self.stats["errors"] += 1
            return code, "application/json", json.dumps(payload).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "decision_error"}

        # Step 1 (#8 & #28): Prompt/tool canonicalization + stale tool-output compaction (non-mutating copy)
        clean_body = dict(body)
        if api_shape == "anthropic":
            clean_body = lgo.canonicalize_anthropic_request(clean_body)["canonical_request"]
            if isinstance(clean_body.get("messages"), list) and len(clean_body["messages"]) > 6:
                comp_msgs, _ = self.compactor.compact_messages(clean_body["messages"])
                clean_body["messages"] = comp_msgs

        # Step 2 (Tier 0a — #26 Semantic Memo Cache for pure read-only no-tool Q&A)
        if not tools and prompt and len(clean_body.get("messages") or []) <= 2:
            hit = self.memo.get(prompt, enforce_readonly=True)
            if hit.hit and hit.response:
                with self._lock:
                    self.stats["tier0_memo_hits"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, hit.response, trace_id, "tier_0_memo_cache")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, hit.response, trace_id, "tier_0_memo_cache")
                )
                self._record_done(trace_id, requested_model, "tier_0_memo_cache", "memo_cache", t0, cache_hit=True)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "tier_0_memo_cache"}

        # Step 3 (Tier 0b — #6/#33 0-token `.wasm` Forge Primitive Intercept when no tools required)
        if not tools and prompt:
            p_ok, p_ans, p_cap = self._try_forge_primitive(prompt)
            if p_ok:
                with self._lock:
                    self.stats["tier0_wasm_hits"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, p_ans, trace_id, f"tier_0_wasm:{p_cap}")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, p_ans, trace_id, f"tier_0_wasm:{p_cap}")
                )
                self._record_done(trace_id, requested_model, f"tier_0_wasm:{p_cap}", p_cap, t0, cache_hit=True)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": f"tier_0_wasm:{p_cap}"}

        # Step 4: Intelligent Tier 1 / Tier 2 / Tier 3 Selection
        plan = self.select_target(requested_model, clean_body, prompt)
        endpoint_suffix = "/v1/messages" if api_shape == "anthropic" else "/v1/chat/completions"
        trace_hdrs = {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Upstream": "1", "X-Fusen-Requested-Model": requested_model}

        # Try primary target
        try:
            if plan["upstream"] == "google_gemini":
                g_key = _load_gemini_api_key()
                if not g_key:
                    err = json.dumps(
                        {
                            "error": {
                                "type": "gemini_api_key_missing",
                                "message": "Set GEMINI_API_KEY in /etc/axon-fusen/gemini.env (chmod 600) to enable Google Gemini models in Loopgate.",
                            }
                        }
                    ).encode("utf-8")
                    return 401, "application/json", err, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "gemini_unconfigured"}
                code, ctype, raw = self._call_openai_compatible_and_adapt(
                    url=DEFAULT_GEMINI_API_URL,
                    model=plan["upstream_model"],
                    api_key=g_key,
                    api_shape=api_shape,
                    clean_body=clean_body,
                    requested_model=requested_model,
                    trace_id=trace_id,
                    tier=plan["tier"],
                    is_stream=is_stream,
                )
                with self._lock:
                    self.stats["tier3_gemini"] += 1
                self._record_done(trace_id, requested_model, plan["tier"], plan["upstream_model"], t0)
                return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": plan["tier"], "X-Fusen-Target-Model": plan["upstream_model"]}

            if plan["upstream"] == "gpu0_inkling":
                up_payload = {**clean_body, "model": "Inkling-2-Mini"}
                up_hdrs = {**trace_hdrs}
                if api_shape == "anthropic":
                    up_hdrs["anthropic-version"] = incoming_headers.get("anthropic-version") or "2023-06-01"
                if self.gpu0_token:
                    up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
                code, ctype, raw = self._forward_http(
                    f"{self.gpu0_url}{endpoint_suffix}",
                    up_payload,
                    {},
                    up_hdrs,
                    timeout_s=180.0,
                )
                with self._lock:
                    self.stats["tier1_inkling_gpu0"] += 1
                self._maybe_memo_store(api_shape, prompt, tools, is_stream, code, raw)
                self._record_done(trace_id, requested_model, plan["tier"], "Inkling-2-Mini", t0)
                return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": plan["tier"], "X-Fusen-Target-Model": "Inkling-2-Mini"}

            # Loopgate local Qwen or Frontier dispatch (always rewrites `model` to concrete target to prevent loops!)
            if not plan["allow_cloud"]:
                raise RuntimeError("fusen-local refused cloud dispatch")
            up_model = plan["upstream_model"]
            up_payload = {**clean_body, "model": up_model}
            code, ctype, raw = self._forward_http(
                f"{self.loopgate_url}{endpoint_suffix}",
                up_payload,
                incoming_headers,
                trace_hdrs,
                timeout_s=240.0,
            )
            with self._lock:
                if up_model == "claude-qwen":
                    self.stats["tier2_qwen_local"] += 1
                else:
                    self.stats["tier3_frontier"] += 1
            self._record_done(trace_id, requested_model, plan["tier"], up_model, t0)
            return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": plan["tier"], "X-Fusen-Target-Model": up_model}

        except Exception as primary_exc:
            # For `fusen-local`: try private local fleet fallback (megapc RTX 5090 :18355 -> NEVER cloud!)
            if not plan["allow_cloud"]:
                try:
                    code, ctype, raw = self._call_openai_compatible_and_adapt(
                        url=f"{self.megapc_url}/v1/chat/completions",
                        model=self.megapc_model,
                        api_key="ollama",
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier="tier_2_megapc_5090",
                        is_stream=is_stream,
                    )
                    with self._lock:
                        self.stats["tier2_megapc_5090"] += 1
                        self.stats["fallbacks"] += 1
                    self._record_done(trace_id, requested_model, "tier_2_megapc_5090", f"megapc-5090/{self.megapc_model}", t0)
                    return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "tier_2_megapc_5090", "X-Fusen-Target-Model": f"megapc-5090/{self.megapc_model}"}
                except Exception as loc_exc:
                    with self._lock:
                        self.stats["errors"] += 1
                    err_body = json.dumps(
                        {
                            "error": {
                                "type": "fusen_local_unavailable",
                                "message": f"fusen-local backends unavailable (cloud fallback disabled): primary={primary_exc}; megapc5090={loc_exc}",
                            }
                        }
                    ).encode("utf-8")
                    return 503, "application/json", err_body, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "local_error"}

            # Seamless automatic fallback to Loopgate concrete model (Sonnet/Qwen) if Tier 1 GPU 0 was busy/preempted
            fb_model = plan.get("fallback_model") or "claude-sonnet-5-5"
            try:
                with self._lock:
                    self.stats["fallbacks"] += 1
                fb_payload = {**clean_body, "model": fb_model}
                code, ctype, raw = self._forward_http(
                    f"{self.loopgate_url}{endpoint_suffix}",
                    fb_payload,
                    incoming_headers,
                    {**trace_hdrs, "X-Fusen-Fallback-Reason": str(primary_exc)[:80]},
                    timeout_s=240.0,
                )
                self._record_done(trace_id, requested_model, "fallback_" + fb_model, fb_model, t0)
                return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "fallback", "X-Fusen-Target-Model": fb_model}
            except Exception as fb_exc:
                with self._lock:
                    self.stats["errors"] += 1
                err_body = json.dumps({"error": {"type": "fusen_upstream_error", "message": str(fb_exc)}}).encode("utf-8")
                return 502, "application/json", err_body, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "error"}

    def _maybe_memo_store(self, api_shape: str, prompt: str, tools: list[Any], is_stream: bool, code: int, raw: bytes) -> None:
        if tools or is_stream or code != 200 or not prompt or len(prompt) > 1500:
            return
        try:
            obj = json.loads(raw.decode("utf-8"))
            if api_shape == "anthropic":
                txt = "".join(b.get("text", "") for b in obj.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
            else:
                txt = obj.get("choices", [{}])[0].get("message", {}).get("content", "")
            if txt and len(txt) < 4000:
                self.memo.put(prompt, txt, enforce_readonly=True, metadata={"model": "Inkling-2-Mini"})
        except Exception:
            pass

    def call_decision_backend(self, path: str, body: dict[str, Any], timeout_s: float = 60.0) -> tuple[int, dict[str, Any]]:
        """Call warm GPU 0 `fusen-decision` backend (`:18495/decide` or `/calibrate_rlcd`)."""
        url = f"{self.decision_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return int(r.status), json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                err_obj = json.loads(exc.read().decode("utf-8"))
            except Exception:
                err_obj = {"error": str(exc)}
            return int(exc.code), err_obj
        except Exception as exc:
            return 503, {"error": f"fusen-decision backend unavailable at {url}: {exc}"}

    def probe_fleet_status(self) -> dict[str, Any]:
        """Fast loopback health probe across the entire Axon/Fusen local & tunnel fleet."""
        gpu0_hdrs = {"Authorization": f"Bearer {self.gpu0_token}"} if self.gpu0_token else {}
        targets: dict[str, tuple[str, dict[str, str]]] = {
            "gpu0_inkling_dev": (f"{self.gpu0_url}/v1/models", gpu0_hdrs),
            "gpu0_warm_weightlab_decision": (f"{self.decision_url}/healthz", {}),
            "gpu1_cere_t4": ("http://127.0.0.1:18307/readyz", {}),
            "megapc_rtx5090_ollama": (f"{self.megapc_url}/api/tags", {}),
            "loopgate_gateway": (f"{self.loopgate_url}/v1/models", {"x-api-key": "fusen-probe", "anthropic-version": "2023-06-01"}),
            "evo_vulkan_tunnel": (f"{DEFAULT_EVO_URL}/readyz", {}),
            "gcp_rtx6000_tunnel": (f"{self.gcp_url}/readyz", {}),
        }
        nodes: dict[str, Any] = {}
        for name, (url, hdrs) in targets.items():
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(url, headers=hdrs, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    raw = r.read(8192).decode("utf-8", errors="ignore")
                    info: Any = raw[:200]
                    try:
                        j = json.loads(raw)
                        if name == "gpu0_warm_weightlab_decision":
                            info = {
                                "device": j.get("device"),
                                "rlcd_calibrated": j.get("rlcd_calibrated"),
                                "decisions_served": j.get("decisions_served"),
                                "last_decide_ms": j.get("last_decide_ms"),
                            }
                        elif name == "megapc_rtx5090_ollama":
                            info = {"models": [m.get("name") for m in (j.get("models") or [])[:5]]}
                        elif name in ("gpu0_inkling_dev", "loopgate_gateway"):
                            info = {"models": [m.get("id") for m in (j.get("data") or [])[:8]]}
                        elif isinstance(j, dict):
                            info = {k: j[k] for k in list(j.keys())[:5]}
                    except Exception:
                        pass
                    nodes[name] = {"ok": 200 <= r.status < 300, "http": r.status, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "detail": info}
            except Exception as exc:
                nodes[name] = {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:120]}
        return {
            "schema": "fusen.fleet.status/1",
            "ts_utc": utc_now(),
            "stats": dict(self.stats),
            "nodes": nodes,
        }

    def _record_done(
        self,
        trace_id: str,
        requested_model: str,
        tier: str,
        target_model: str,
        t0: float,
        cache_hit: bool = False,
    ) -> None:
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.ledger.record(
            trace_id=trace_id,
            component="fusen_router",
            stage=tier,
            duration_ms=dur_ms,
            cache_hit=cache_hit,
            meta={"requested_model": requested_model, "target_model": target_model},
        )
        self._log_route(
            {
                "ts_utc": utc_now(),
                "trace_id": trace_id,
                "requested_model": requested_model,
                "tier": tier,
                "target_model": target_model,
                "duration_ms": dur_ms,
                "cache_hit": cache_hit,
            }
        )


def make_handler(engine: FusenRouterEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, payload: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[fusen-router] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path == "/healthz":
                raw = json.dumps(
                    {
                        "ok": True,
                        "service": "fusen-meta-model-router",
                        "models": [m["id"] for m in FUSEN_MODELS],
                        "stats": engine.stats,
                    }
                ).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path.startswith("/v1/models"):
                raw = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": m["id"],
                                "object": "model",
                                "created": 1764633600,
                                "owned_by": "fusen-world",
                                "display_name": m["display_name"],
                                "description": m["description"],
                            }
                            for m in FUSEN_MODELS
                        ],
                    }
                ).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path == "/v1/fusen/stats":
                raw = json.dumps({"schema": "fusen.router.stats/1", "ts_utc": utc_now(), "stats": engine.stats}, indent=2).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path == "/v1/fusen/fleet":
                raw = json.dumps(engine.probe_fleet_status(), indent=2).encode("utf-8")
                self._send(200, "application/json", raw)
            else:
                self._send(404, "application/json", b'{"error":"not found"}')

        def do_POST(self) -> None:
            if self.path in ("/v1/fusen/decide", "/v1/fusen/calibrate_rlcd"):
                length = int(self.headers.get("Content-Length", "0"))
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                subpath = "/decide" if self.path == "/v1/fusen/decide" else "/calibrate_rlcd"
                code, res = engine.call_decision_backend(subpath, body, timeout_s=120.0 if subpath == "/calibrate_rlcd" else 30.0)
                if code == 200 and subpath == "/decide":
                    with engine._lock:
                        engine.stats["tier0_fusen_decision"] += 1
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_0_fusen_decision"})
                return
            if self.path.startswith("/v1/messages"):
                shape = "anthropic"
            elif self.path.startswith("/v1/chat/completions"):
                shape = "openai"
            else:
                self._send(404, "application/json", b'{"error":"unsupported endpoint"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_in = self.rfile.read(length)
            try:
                body = json.loads(raw_in.decode("utf-8"))
            except Exception as exc:
                self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                return
            in_hdrs = {k.lower(): v for k, v in self.headers.items()}
            code, ctype, raw_out, extra = engine.handle_inference(shape, body, in_hdrs)
            self._send(code, ctype, raw_out, extra)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Fusen Virtual Meta-Model Router (:18496)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--gpu0-url", default=DEFAULT_GPU0_URL)
    ap.add_argument("--loopgate-url", default=DEFAULT_LOOPGATE_URL)
    args = ap.parse_args()

    engine = FusenRouterEngine(gpu0_url=args.gpu0_url, loopgate_url=args.loopgate_url)
    print(
        json.dumps(
            {
                "event": "fusen_router_ready",
                "listen": f"http://{args.host}:{args.port}",
                "models": [m["id"] for m in FUSEN_MODELS],
            }
        ),
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
