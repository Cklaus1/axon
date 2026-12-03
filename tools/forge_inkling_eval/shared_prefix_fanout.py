#!/usr/bin/env python3
"""
Wave 6 O551 — Shared-Prefix Parallel Fanout + live PromptPrefixCanonicalizer.

Purpose: many parallel agent calls (same system persona, different user prompts)
should share ONE byte-identical canonical system prefix so the front-end KV/SSM
prefix cache delivers 90-95% hits across the fanout. This module:

  canonicalize_system_prefix(text)  -> (canonical_text, {'replacements': int, 'prefix_sha256': str})
      Strips volatile ISO timestamps (YYYY-MM-DDTHH:MM:SSZ), ephemeral request/trace/session
      UUIDs and volatile 'Current time:' lines into stable placeholders (<TS>, <UUID>).
  canonicalize_anthropic_payload(payload) -> (canonical_payload, info)
      Non-destructively canonicalizes payload['system'] (string or list of text blocks)
      when enabled (env FUSEN_PREFIX_CANONICALIZE, default '1'); never touches user/assistant
      code blocks. OpenAI-style system messages are also canonicalized (additive).
  SharedPrefixFanoutRunner
      Executes N parallel lanes (ThreadPoolExecutor) sharing ONE canonical prefix — warm
      lane 0 first to populate the prefix cache, then N-1 parallel lanes (or N with --no-warm) —
      measuring serial_equiv_s, wall_s, speedup_vs_serial, total_output_tokens, aggregate_tok_s,
      per_lane_tok_s, total_cached_tokens, cache_hit_rate.
  CLI: --self-test (<50ms in-process, never calls unittest.discover)
       --live-bench --url http://127.0.0.1:18496/v1/messages --model claude-fusen-local --lanes 4 --max-tokens 128
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

ISO_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
CURRENT_TIME_LINE_RE = re.compile(r"^[^\S\n]*current\s+time:.*$", re.IGNORECASE | re.MULTILINE)

DEFAULT_SYSTEM_PREFIX = (
    "You are a Fusen agent with a sharp, concise voice.\n"
    "Current time: 2026-03-14T10:22:31Z\n"
    "Request trace: 6f1c4e4b-9a5d-4b8f-9c3e-7a2d0f1b9c88\n"
    "Session UUID: 7a2b0c9e-4d3f-4e6a-8c5b-1e9f2a07d4c3\n"
    "Answer from the canonical prefix; never invent tool results.\n"
)

DEFAULT_MODEL = "claude-fusen-local"


def canonical_env_enabled() -> bool:
    """Read FUSEN_PREFIX_CANONICALIZE (default '1')."""
    return os.environ.get("FUSEN_PREFIX_CANONICALIZE", "1").strip().lower() not in ("0", "false", "no", "off")


def canonicalize_system_prefix(text: str) -> tuple[str, dict]:
    """
    Strip volatile content from a system prefix so multi-turn / parallel agent calls share a
    byte-identical prefix (90-95% KV/SSM prefix-cache hits).

    Returns (canonical_text, {'replacements': int, 'prefix_sha256': str}).
    Never raises; non-string input yields ('', {'replacements': 0, 'prefix_sha256': sha('')}).
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    replacements = 0
    out = text
    out, n = CURRENT_TIME_LINE_RE.subn("<TS>", out)
    replacements += n
    out, n = ISO_TS_RE.subn("<TS>", out)
    replacements += n
    out, n = UUID_RE.subn("<UUID>", out)
    replacements += n
    canonical = out
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return canonical, {"replacements": int(replacements), "prefix_sha256": sha}


def canonicalize_anthropic_payload(payload: dict, enabled: bool | None = None) -> tuple[dict, dict]:
    """
    Non-destructively canonicalize the system prefix in an Anthropic/OpenAI-style payload.

    - Anthropic: payload['system'] (string or list of text blocks) is canonicalized; blocks other
      than type=='text' (e.g. image, tool_result, thinking) are passed through untouched.
    - OpenAI-style: messages with role=='system' and string or multipart content are canonicalized.

    Returns (canonical_payload, info) where info has replacements, prefix_sha256, canonicalized.
    Never raises; non-dict payload passes through untouched.
    """
    info: dict = {"replacements": 0, "prefix_sha256": "", "canonicalized": False}
    if not isinstance(payload, dict):
        return payload, info
    if enabled is None:
        enabled = canonical_env_enabled()
    if not enabled:
        return payload, info
    new = copy.deepcopy(payload)
    total = 0
    sha_parts: list[str] = []

    def _canon_text(t: Any) -> str:
        nonlocal total
        if not isinstance(t, str):
            return t if isinstance(t, (list, dict)) else str(t or "")
        c, i = canonicalize_system_prefix(t)
        total += int(i["replacements"])
        sha_parts.append(c)
        return c

    if isinstance(new.get("system"), str):
        new["system"] = _canon_text(new["system"])
    elif isinstance(new.get("system"), list):
        new_blocks: list[Any] = []
        for b in new["system"]:
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
                nb = {**b, "text": _canon_text(b["text"])}
                new_blocks.append(nb)
            else:
                new_blocks.append(b)
        new["system"] = new_blocks

    # OpenAI-style: canonicalized system messages (non-destructive).
    msgs = new.get("messages")
    if isinstance(msgs, list):
        new_msgs: list[Any] = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "system":
                c = m.get("content")
                if isinstance(c, str):
                    nc = _canon_text(c)
                    if nc != c:
                        m = {**m, "content": nc}
                elif isinstance(c, list):
                    new_c: list[Any] = []
                    for part in c:
                        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                            pc = _canon_text(part["text"])
                            new_c.append({**part, "text": pc})
                        else:
                            new_c.append(part)
                    m = {**m, "content": new_c}
            new_msgs.append(m)
        new["messages"] = new_msgs

    info["replacements"] = int(total)
    info["canonicalized"] = bool(total)
    info["prefix_sha256"] = hashlib.sha256("\n".join(sha_parts).encode("utf-8")).hexdigest() if sha_parts else ""
    return new, info


class SharedPrefixFanoutRunner:
    """
    N parallel lanes sharing ONE byte-identical canonical system prefix.

    call_fn: callable(payload: dict) -> dict with >= {'ok', 'output_tokens', 'input_tokens',
            'cached_tokens'}; 'latency_s' is measured by the runner and not trusted.
    Payload passed to call_fn: {'model', 'system', 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens'}.
    """

    def __init__(
        self,
        *,
        lanes: int = 4,
        max_tokens: int = 128,
        call_fn: Callable[[dict], dict] | None = None,
        url: str | None = None,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 120.0,
        system_prefix: str | None = None,
        prompts: list[str] | None = None,
        warm: bool = True,
        api_shape: str = "anthropic",
    ) -> None:
        self.lanes = max(1, int(lanes))
        self.max_tokens = max(1, int(max_tokens))
        self.url = url
        self.model = model
        self.timeout_s = float(timeout_s)
        self.api_shape = api_shape
        self.warm = bool(warm)
        self.system_prefix_raw = system_prefix if system_prefix is not None else DEFAULT_SYSTEM_PREFIX
        if prompts is None:
            self.prompts = [f"Lane {i}: summarize the canonical prefix and rank the top 3 safety invariants." for i in range(self.lanes)]
        else:
            self.prompts = list(prompts)[: self.lanes]
            while len(self.prompts) < self.lanes:
                self.prompts.append(self.prompts[-1] if self.prompts else "x")
        self.call_fn = call_fn
        if self.call_fn is None and url:
            self.call_fn = self._live_call_fn(url, model, timeout_s, api_shape)
        if self.call_fn is None:
            raise ValueError("SharedPrefixFanoutRunner requires call_fn or url")

    @staticmethod
    def _live_call_fn(url: str, model: str, timeout_s: float, api_shape: str,
                      auth_token: str = "", temperature: float | None = None) -> Callable[[dict], dict]:
        def call_fn(payload: dict) -> dict:
            body = dict(payload, model=model)
            if api_shape == "openai" and "system" in body:
                sys_txt = body.pop("system")
                msgs = list(body.get("messages") or [])
                if sys_txt:
                    msgs = [{"role": "system", "content": sys_txt}] + msgs
                body["messages"] = msgs
            if temperature is not None:
                body["temperature"] = float(temperature)
            hdrs = {"Content-Type": "application/json"}
            if auth_token:
                hdrs["Authorization"] = f"Bearer {auth_token}"
            if api_shape == "anthropic":
                hdrs.setdefault("anthropic-version", "2023-06-01")
                hdrs.setdefault("x-api-key", auth_token or "dummy-local")
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            obj = json.loads(raw)
            if api_shape == "openai" or "choices" in obj:
                choice = (obj.get("choices") or [{}])[0] if isinstance(obj.get("choices"), list) else {}
                text = str((choice.get("message") or {}).get("content", ""))
                u = obj.get("usage") or {}
                in_t = int(u.get("prompt_tokens") or 0)
                out_t = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
                cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            else:
                text = "".join(
                    str(b.get("text", "")) for b in (obj.get("content") or [])
                    if isinstance(b, dict) and b.get("type") == "text"
                )
                u = obj.get("usage") or {}
                raw_in = int(u.get("input_tokens") or 0)
                cache_read = int(u.get("cache_read_input_tokens") or 0)
                cache_create = int(u.get("cache_creation_input_tokens") or 0)
                in_t = (raw_in + cache_read + cache_create) if (cache_read + cache_create) > raw_in else raw_in
                out_t = int(u.get("output_tokens") or 0)
                cached = cache_read
            return {"ok": True, "text": text, "input_tokens": in_t, "output_tokens": out_t,
                    "cached_tokens": cached, "latency_s": None, "raw_status": 200}
        return call_fn

    def _payload(self, canonical: str, prompt: str) -> dict:
        return {
            "model": self.model,
            "system": canonical,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
        }

    def _lane_call(self, idx: int, canonical: str, prompt: str) -> dict:
        payload = self._payload(canonical, prompt)
        t0 = time.perf_counter()
        try:
            r = self.call_fn(payload) or {}
            ok = bool(r.get("ok", True))
            latency = float(r.get("latency_s")) if r.get("latency_s") else (time.perf_counter() - t0)
            return {
                "lane": idx, "ok": ok,
                "latency_s": round(latency, 4),
                "input_tokens": int(r.get("input_tokens") or 0),
                "output_tokens": int(r.get("output_tokens") or 0),
                "cached_tokens": int(r.get("cached_tokens") or 0),
                "tok_s": round(int(r.get("output_tokens") or 0) / max(1e-6, time.perf_counter() - t0), 2),
                "text": str(r.get("text") or "")[:200],
                "full_text": str(r.get("text") or ""),
                "error": r.get("error") if not ok else None,
            }
        except Exception as exc:
            dt = time.perf_counter() - t0
            return {
                "lane": idx, "ok": False,
                "latency_s": round(dt, 4),
                "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0,
                "tok_s": 0.0, "text": "", "error": str(exc)[:200],
            }

    def run(self) -> dict:
        canonical, info = canonicalize_system_prefix(self.system_prefix_raw)
        warm_idx = 0
        if self.warm:
            parallel_idx = list(range(1, self.lanes))
        else:
            parallel_idx = list(range(self.lanes))
        serial_equiv_s = 0.0
        warm_wall_s = 0.0
        parallel_wall_s = 0.0
        lane_results: list[dict | None] = [None] * self.lanes

        # Warm lane 0 first — populates the prefix cache for the fleet.
        if self.warm:
            t0 = time.perf_counter()
            lane_results[warm_idx] = self._lane_call(warm_idx, canonical, self.prompts[warm_idx])
            warm_wall_s = time.perf_counter() - t0
            serial_equiv_s += lane_results[warm_idx]["latency_s"]

        # Fire the remaining N-1 (or N) lanes in parallel.
        if parallel_idx:
            t0p = time.perf_counter()
            with ThreadPoolExecutor(max_workers=len(parallel_idx)) as ex:
                futures = {idx: ex.submit(self._lane_call, idx, canonical, self.prompts[idx]) for idx in parallel_idx}
                for idx in parallel_idx:
                    lane_results[idx] = futures[idx].result()
            parallel_wall_s = time.perf_counter() - t0p
            for idx in parallel_idx:
                if self.warm and idx == warm_idx:
                    continue
                serial_equiv_s += lane_results[idx]["latency_s"]

        lanes = [r for r in lane_results if r is not None]
        wall_s = warm_wall_s + parallel_wall_s
        total_output = sum(r["output_tokens"] for r in lanes)
        total_input = sum(r["input_tokens"] for r in lanes)
        total_cached = sum(r["cached_tokens"] for r in lanes)
        per_lane_tok_s = {str(r["lane"]): r["tok_s"] for r in lanes if r["tok_s"] > 0}
        speedup = round(serial_equiv_s / max(1e-6, wall_s), 3)
        return {
            "schema": "shared_prefix_fanout/1",
            "canonical_prefix": canonical,
            "prefix_sha256": info["prefix_sha256"],
            "replacements": int(info["replacements"]),
            "lanes": self.lanes,
            "warm": self.warm,
            "serial_equiv_s": round(serial_equiv_s, 4),
            "warm_lane_s": round(warm_wall_s, 4),
            "parallel_wall_s": round(parallel_wall_s, 4),
            "wall_s": round(wall_s, 4),
            "speedup_vs_serial": speedup,
            "total_output_tokens": int(total_output),
            "total_input_tokens": int(total_input),
            "aggregate_tok_s": round(total_output / max(1e-6, wall_s), 2),
            "per_lane_tok_s": per_lane_tok_s,
            "total_cached_tokens": int(total_cached),
            "cache_hit_rate": round(total_cached / max(1, total_input), 4),
            "lane_results": lanes,
        }


class PromptPrefixCanonicalizer:
    """Stateful canonicalizer for a shared system prefix (stable across a fanout / fleet)."""

    def __init__(self, enabled: bool | None = None) -> None:
        self.enabled = canonical_env_enabled() if enabled is None else bool(enabled)

    def canonicalize(self, text: str) -> tuple[str, dict]:
        if not self.enabled:
            raw = text if isinstance(text, str) else str(text or "")
            return raw, {"replacements": 0, "prefix_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()}
        return canonicalize_system_prefix(text)


DEFAULT_FANOUT_MODEL_GPU0 = "Inkling-2-Mini"
DEFAULT_FANOUT_MODEL_GPU1 = "claude-qwen"
_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> bool:
    """True when text is valid JSON, or holds valid JSON in a fenced block / braces."""
    for cand in (text, *(m.group(1) for m in _FENCE_RE.finditer(text))):
        cand = cand.strip()
        if not cand:
            continue
        try:
            json.loads(cand)
            return True
        except Exception:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            i, j = cand.find(opener), cand.rfind(closer)
            if 0 <= i < j:
                try:
                    json.loads(cand[i : j + 1])
                    return True
                except Exception:
                    continue
    return False


def _score_candidate(cand: dict, *, verify_json: bool, verify_regex: str | None) -> bool:
    text = str(cand.get("text") or "")
    if not cand.get("ok") or not text.strip():
        return False
    if verify_json and not _extract_json(text):
        return False
    if verify_regex:
        try:
            if re.search(verify_regex, text) is None:
                return False
        except re.error:
            return False
    return True


def handle_fanout_request(
    body: dict,
    *,
    gpu0_url: str = "http://127.0.0.1:18485",
    gpu1_url: str = "http://127.0.0.1:3456",
    gpu0_token_file: Path | None = None,
) -> tuple[int, dict]:
    """Live POST /v1/fusen/fanout: one canonical shared prefix, warm lane 0, N parallel lanes, scored winner."""
    if not isinstance(body, dict):
        return 400, {"error": "body must be a JSON object"}

    shared_prefix = body.get("shared_prefix")
    if not isinstance(shared_prefix, str) or not shared_prefix.strip():
        return 400, {"error": "shared_prefix must be a non-empty string"}

    tasks = body.get("tasks")
    if isinstance(tasks, list) and tasks and all(isinstance(t, str) and t.strip() for t in tasks):
        prompts = list(tasks)
    elif isinstance(body.get("prompt"), str) and body["prompt"].strip():
        n = body.get("n", 1)
        if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= 16):
            return 400, {"error": "n must be an integer in 1..16"}
        prompts = [body["prompt"]] * n
    else:
        return 400, {"error": "tasks must be a non-empty list of strings, or prompt (str) + n (int 1..16)"}

    canonical, info = PromptPrefixCanonicalizer().canonicalize(shared_prefix)

    backend = str(body.get("backend") or "gpu1").lower()
    token = ""
    if body.get("endpoint_url"):
        url = str(body["endpoint_url"])
        model = str(body.get("model") or DEFAULT_FANOUT_MODEL_GPU1)
    elif backend == "gpu0":
        url = gpu0_url.rstrip("/")
        model = str(body.get("model") or DEFAULT_FANOUT_MODEL_GPU0)
        tok_file = gpu0_token_file
        if tok_file is not None and Path(tok_file).is_file():
            try:
                token = Path(tok_file).read_text(encoding="utf-8").strip()
            except OSError:
                token = ""
    else:
        backend = "gpu1"
        url = gpu1_url.rstrip("/")
        model = str(body.get("model") or DEFAULT_FANOUT_MODEL_GPU1)

    api_shape = str(body.get("api_shape") or ("openai" if backend == "gpu0" or body.get("endpoint_url") else "anthropic"))
    if not body.get("endpoint_url") and not url.endswith(("/v1/chat/completions", "/v1/messages")):
        url = url + ("/v1/messages" if api_shape == "anthropic" else "/v1/chat/completions")
    timeout_s = float(body.get("timeout_s") or 120.0)
    temperature = body.get("temperature")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        temperature = None
    warm_raw = body.get("warm", True)
    warm = bool(warm_raw) if isinstance(warm_raw, bool) else str(warm_raw).strip().lower() not in ("0", "false", "no", "off")
    runner = SharedPrefixFanoutRunner(
        lanes=len(prompts),
        max_tokens=int(body.get("max_tokens") or 128),
        call_fn=SharedPrefixFanoutRunner._live_call_fn(
            url, model, timeout_s, api_shape, auth_token=token, temperature=temperature
        ),
        model=model,
        timeout_s=timeout_s,
        system_prefix=canonical,
        prompts=prompts,
        warm=warm,
        api_shape=api_shape,
    )
    res = runner.run()

    vj = bool(body.get("verify_json"))
    vr = body.get("verify_regex")
    candidates = [
        {
            "lane": r["lane"],
            "prompt": prompts[r["lane"]][:200],
            "text": r.get("full_text") or r["text"],
            "ok": bool(r["ok"]),
            "output_tokens": int(r["output_tokens"]),
            "latency_s": r["latency_s"],
            "passed": _score_candidate(
                {**r, "text": r.get("full_text") or r["text"]}, verify_json=vj, verify_regex=vr
            ),
        }
        for r in res["lane_results"]
    ]
    winner = next((c for c in candidates if c["passed"]), None)
    return 200, {
        "winner": winner,
        "candidates": candidates,
        "aggregate_tok_s": res["aggregate_tok_s"],
        "wall_ms": round(float(res["wall_s"]) * 1000.0, 2),
        "prefix_cache_hit_ratio": res["cache_hit_rate"],
        "canonical_prefix_sha256": info["prefix_sha256"],
        "passed_count": sum(1 for c in candidates if c["passed"]),
        "total_candidates": len(candidates),
        "backend": backend,
        "warm": warm,
    }


def _self_test() -> int:
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        state = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{state}] {name}" + (f" — {detail}" if detail else ""))

    # 1) Canonicalizer stability across volatile timestamps/UUIDs.
    a_text = "Current time: 2026-03-14T10:22:31Z\ntrace 6f1c4e4b-9a5d-4b8f-9c3e-7a2d0f1b9c88"
    b_text = "Current time: 2027-11-01T00:00:00Z\ntrace e04aa55e-34b5-4f8c-9d10-77e2ff04f1c2"
    a, ai = canonicalize_system_prefix(a_text)
    b, bi = canonicalize_system_prefix(b_text)
    check("timestamp/UUID stability", a == b and ai["prefix_sha256"] == bi["prefix_sha256"] and ai["replacements"] >= 2,
          f"a==b:{a == b} reps:{ai['replacements']}")
    check("no volatile remnants", "2026-" not in a and "6f1c" not in a and "2027-" not in b)

    # 2) Payload canonicalization is non-destructive and never touches code blocks.
    payload = {
        "system": "sys Current time: 2026-03-14T10:22:31Z\nid 6f1c4e4b-9a5d-4b8f-9c3e-7a2d0f1b9c88",
        "messages": [{"role": "user", "content": "Code: const t = '2026-03-14T10:22:31Z';"}],
    }
    captured = copy.deepcopy(payload)
    cap, info = canonicalize_anthropic_payload(payload)
    check("payload non-destructive", payload == captured and cap is not payload)
    check("system canonicalized", "2026-03-14" not in cap["system"] and info["canonicalized"] and info["replacements"] >= 2)
    check("user content untouched", "2026-03-14T10:22:31Z" in cap["messages"][0]["content"])

    # 3) Fanout runner: warm + parallel speedup + cache-hit aggregation (fake call_fn, in-process).
    calls: list[dict] = []
    def fake_call(p: dict) -> dict:
        calls.append(p)
        time.sleep(0.008)
        return {"ok": True, "output_tokens": 40, "input_tokens": 120, "cached_tokens": 100, "text": "ok"}
    runner = SharedPrefixFanoutRunner(lanes=4, max_tokens=32, call_fn=fake_call, system_prefix=a_text,
                                       prompts=["p0", "p1", "p2", "p3"], warm=True)
    res = runner.run()
    check("warm+parallel speedup>1", res["speedup_vs_serial"] > 1.0, f"speedup={res['speedup_vs_serial']}")
    check("prefix shared byte-identical", len({p["system"] for p in calls}) == 1, "system identical across lanes")
    check("total_cached_tokens aggregated", res["total_cached_tokens"] == 400, f"total={res['total_cached_tokens']}")
    check("cache_hit_rate aggregated", 0.0 < res["cache_hit_rate"] <= 1.0, f"rate={res['cache_hit_rate']}")
    check("aggregate_tok_s positive", res["aggregate_tok_s"] > 0, f"tok/s={res['aggregate_tok_s']}")
    check("per_lane_tok_s present", len(res["per_lane_tok_s"]) == 4)
    check("serial_equiv >= wall", res["serial_equiv_s"] >= res["wall_s"] - 0.001)
    return 0 if ok else 2


def _default_system_prefix() -> str:
    return DEFAULT_SYSTEM_PREFIX


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 6 O551 shared-prefix parallel fanout + canonicalizer")
    ap.add_argument("--self-test", action="store_true", help="in-process <50ms self-test (never calls unittest.discover)")
    ap.add_argument("--live-bench", action="store_true", help="run live fanout bench against --url")
    ap.add_argument("--url", default=None, help="live endpoint (e.g. http://127.0.0.1:18496/v1/messages)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--system-prefix", default=None)
    ap.add_argument("--prompts", nargs="*", default=None)
    ap.add_argument("--no-warm", action="store_true", help="fire all lanes in parallel (skip warm lane 0)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--api-shape", default="anthropic", choices=["anthropic", "openai"])
    args = ap.parse_args(argv)

    if args.self_test:
        print("self-test shared_prefix_fanout (in-process, <50ms) ...")
        rc = _self_test()
        print(f"SELF-TEST {'PASS' if rc == 0 else 'FAIL'}")
        return rc

    if not args.live_bench:
        ap.print_help()
        return 2

    if not args.url:
        print("error: --live-bench requires --url", file=sys.stderr)
        return 2
    runner = SharedPrefixFanoutRunner(
        lanes=args.lanes,
        max_tokens=args.max_tokens,
        url=args.url,
        model=args.model,
        timeout_s=args.timeout,
        system_prefix=args.system_prefix or _default_system_prefix(),
        prompts=args.prompts,
        warm=not args.no_warm,
        api_shape=args.api_shape,
    )
    res = runner.run()
    print(json.dumps({k: v for k, v in res.items() if k != "lane_results"}, indent=2, sort_keys=True))
    ok = all(r.get("ok") for r in res["lane_results"])
    print(f"LIVE-BENCH {'PASS' if ok else 'PARTIAL'} — total_cached={res['total_cached_tokens']} hit_rate={res['cache_hit_rate']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
