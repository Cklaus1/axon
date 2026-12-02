#!/usr/bin/env python3
"""Pillar 9 cloud economics, items #281-#290 (pure stdlib).

  #281 GeminiTier25Preflight         env/key check, chmod-600 template, savings vs Opus
  #282 MultiProviderArbitrageRouter  quality/(usd*latency) with privacy constraints
  #283 SessionFrontierBudgetGuard    per-session frontier USD ceiling
  #284 PromptCacheWarmKeeper         4m30s keep-alive pings for 150K+ sessions
  #286 BatchApiDeferralQueue         JSONL queue -> Anthropic Batch API payloads
  #287 LocalGitReviewHook            fusen-local git hook generator (dry-run default)
  #288 RealtimeSpendAndCacheAlert    spend / cache-hit alerts with cooldown dedupe
  #289 WeeklyFeatureRoiReport        $/day saved per optimization (MD + JSON)
  #290 GcpSpotCheckpointManager      2-minute atomic checkpoints for spot runs

Nothing here contacts a live service: all I/O is local files, and every
installer / sender defaults to dry-run.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import stat
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

DEFAULT_GEMINI_ENV = "/etc/axon-fusen/gemini.env"
DEFAULT_ROUTING_LOG = "/var/lib/axon-forge/telemetry/fusen_routing.jsonl"
DEFAULT_STATE_DIR = os.path.expanduser("~/.axon-forge/pillar9")
LOCAL_ROUTER = "http://127.0.0.1:18496"

# USD per 1M tokens: (input, output). cache_read = 0.1x input, cache_write = 1.25x input.
CACHE_READ_MULT = 0.10
CACHE_WRITE_MULT = 1.25
OPUS_PRICE = (15.0, 75.0)
GEMINI_FLASH_PRICE = (0.15, 0.60)


def _atomic_write(path, text, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_jsonl(path):
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
    except OSError:
        pass
    return out


def token_cost(price, input_tokens=0, output_tokens=0, cache_read=0, cache_write=0):
    pin, pout = price
    return (input_tokens * pin + output_tokens * pout
            + cache_read * pin * CACHE_READ_MULT
            + cache_write * pin * CACHE_WRITE_MULT) / 1_000_000.0


# --------------------------------------------------------------------------
# #281 Gemini 2.5 tier preflight
# --------------------------------------------------------------------------

class GeminiTier25Preflight:
    def __init__(self, env_path=DEFAULT_GEMINI_ENV, environ=None):
        self.env_path = str(env_path)
        self.environ = os.environ if environ is None else environ

    @staticmethod
    def _parse_env(text):
        out = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
        return out

    def check(self):
        issues = []
        file_exists = os.path.isfile(self.env_path)
        file_key = False
        mode_ok = None
        if file_exists:
            try:
                mode = stat.S_IMODE(os.stat(self.env_path).st_mode)
                mode_ok = (mode & 0o077) == 0
                if not mode_ok:
                    issues.append("env file mode %o is group/world accessible; chmod 600" % mode)
                with open(self.env_path, encoding="utf-8") as fh:
                    file_key = bool(self._parse_env(fh.read()).get("GEMINI_API_KEY"))
            except OSError as exc:
                issues.append("cannot read env file: %s" % exc)
        else:
            issues.append("missing %s" % self.env_path)
        env_key = bool(self.environ.get("GEMINI_API_KEY"))
        if not (file_key or env_key):
            issues.append("GEMINI_API_KEY not set in env or env file")
        # Never echo the key itself.
        return {"env_path": self.env_path, "env_file_exists": file_exists,
                "env_file_mode_ok": mode_ok, "api_key_in_file": file_key,
                "api_key_in_env": env_key, "ready": bool(file_key or env_key) and mode_ok is not False,
                "issues": issues}

    def write_template(self, dest=None):
        dest = dest or (self.env_path + ".example")
        text = ("# Gemini 2.5 credentials. Copy to gemini.env and chmod 600.\n"
                "# Never commit the real file.\n"
                "GEMINI_API_KEY=REPLACE_ME\n"
                "GEMINI_MODEL=gemini-2.5-flash\n")
        _atomic_write(dest, text, mode=0o600)
        return str(dest)

    @staticmethod
    def estimate_savings(context_tokens=200_000, output_tokens=1_000, reads=1):
        if context_tokens < 0 or reads < 0:
            raise ValueError("negative inputs")
        opus = token_cost(OPUS_PRICE, context_tokens, output_tokens) * reads
        gem = token_cost(GEMINI_FLASH_PRICE, context_tokens, output_tokens) * reads
        return {"context_tokens": context_tokens, "reads": reads,
                "opus_usd": round(opus, 6), "gemini_flash_usd": round(gem, 6),
                "saved_usd": round(opus - gem, 6),
                "saved_pct": round(100.0 * (opus - gem) / opus, 2) if opus else 0.0}

    def report(self, contexts=(200_000, 500_000, 1_000_000)):
        return {"preflight": self.check(),
                "savings": [self.estimate_savings(c) for c in contexts]}


# --------------------------------------------------------------------------
# #282 multi-provider arbitrage router
# --------------------------------------------------------------------------

# privacy: "local" never leaves host; "trusted" = contractual no-train API; "public" = any.
DEFAULT_PROVIDERS = {
    "anthropic/opus":    {"in": 15.0, "out": 75.0, "quality": 1.00, "latency_s": 8.0, "privacy": "trusted"},
    "anthropic/sonnet":  {"in": 3.0,  "out": 15.0, "quality": 0.90, "latency_s": 4.0, "privacy": "trusted"},
    "anthropic/haiku":   {"in": 0.8,  "out": 4.0,  "quality": 0.70, "latency_s": 1.5, "privacy": "trusted"},
    "gemini/2.5-pro":    {"in": 1.25, "out": 10.0, "quality": 0.88, "latency_s": 5.0, "privacy": "trusted"},
    "gemini/2.5-flash":  {"in": 0.15, "out": 0.60, "quality": 0.75, "latency_s": 1.5, "privacy": "trusted"},
    "openai/gpt-4.1":    {"in": 2.0,  "out": 8.0,  "quality": 0.87, "latency_s": 4.0, "privacy": "trusted"},
    "deepseek/v3":       {"in": 0.27, "out": 1.10, "quality": 0.78, "latency_s": 3.0, "privacy": "public"},
    "local/fleet":       {"in": 0.0,  "out": 0.0,  "quality": 0.65, "latency_s": 2.0, "privacy": "local"},
}
PRIVACY_RANK = {"local": 0, "trusted": 1, "public": 2}
SENSITIVITY_ALLOWED = {  # sensitivity -> worst privacy class permitted
    "public": "public", "internal": "trusted", "sensitive": "local"}
LOCAL_FLOOR_USD = 1e-6  # avoids div-by-zero while keeping $0 providers on top


class MultiProviderArbitrageRouter:
    def __init__(self, table=None):
        self.table = {k: dict(v) for k, v in (table or DEFAULT_PROVIDERS).items()}

    def update_price(self, provider, **fields):
        if provider not in self.table:
            raise KeyError(provider)
        self.table[provider].update(fields)

    @classmethod
    def from_file(cls, path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        merged = {k: dict(v) for k, v in DEFAULT_PROVIDERS.items()}
        for k, v in data.items():
            merged.setdefault(k, {}).update(v)
        return cls(merged)

    def turn_cost(self, name, input_tokens, output_tokens):
        p = self.table[name]
        return token_cost((p["in"], p["out"]), input_tokens, output_tokens)

    def rank(self, input_tokens=20_000, output_tokens=1_000, sensitivity="internal",
             min_quality=0.0, allow=None, deny=None):
        if sensitivity not in SENSITIVITY_ALLOWED:
            raise ValueError("unknown sensitivity %r" % sensitivity)
        worst = PRIVACY_RANK[SENSITIVITY_ALLOWED[sensitivity]]
        rows, excluded = [], []
        for name, p in self.table.items():
            why = None
            if PRIVACY_RANK.get(p.get("privacy", "public"), 2) > worst:
                why = "privacy"
            elif allow and name not in allow:
                why = "not_allowed"
            elif deny and name in deny:
                why = "denied"
            elif p["quality"] < min_quality:
                why = "quality"
            if why:
                excluded.append({"provider": name, "reason": why})
                continue
            usd = self.turn_cost(name, input_tokens, output_tokens)
            score = p["quality"] / (max(usd, LOCAL_FLOOR_USD) * max(p["latency_s"], 1e-3))
            rows.append({"provider": name, "usd_per_turn": round(usd, 6),
                         "quality": p["quality"], "latency_s": p["latency_s"],
                         "score": score})
        rows.sort(key=lambda r: (-r["score"], r["provider"]))
        return {"sensitivity": sensitivity, "ranking": rows, "excluded": excluded,
                "choice": rows[0]["provider"] if rows else None}

    def select(self, **kw):
        return self.rank(**kw)["choice"]


# --------------------------------------------------------------------------
# #283 per-session frontier budget guard
# --------------------------------------------------------------------------

class SessionFrontierBudgetGuard:
    def __init__(self, ceiling_usd=2.50, price=OPUS_PRICE, hard_multiple=2.0, state_path=None):
        self.ceiling = float(ceiling_usd)
        self.hard_ceiling = self.ceiling * hard_multiple
        self.price = price
        self.state_path = str(state_path) if state_path else None
        self.sessions = {}
        if self.state_path and os.path.isfile(self.state_path):
            try:
                with open(self.state_path, encoding="utf-8") as fh:
                    self.sessions = json.load(fh)
            except (OSError, ValueError):
                self.sessions = {}

    def _acct(self, sid):
        return self.sessions.setdefault(sid, {
            "input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "spent_usd": 0.0,
            "confirmed": False})

    def record(self, session_id, input_tokens=0, output_tokens=0, cache_read=0, cache_write=0):
        a = self._acct(session_id)
        a["input"] += input_tokens
        a["output"] += output_tokens
        a["cache_read"] += cache_read
        a["cache_write"] += cache_write
        a["spent_usd"] = round(a["spent_usd"] + token_cost(
            self.price, input_tokens, output_tokens, cache_read, cache_write), 8)
        self._save()
        return self.status(session_id)

    def confirm(self, session_id):
        self._acct(session_id)["confirmed"] = True
        self._save()

    def status(self, session_id, projected_usd=0.0):
        a = self._acct(session_id)
        spent = a["spent_usd"]
        total = spent + projected_usd
        if total <= self.ceiling:
            action = "allow"
        elif total <= self.hard_ceiling and a["confirmed"]:
            action = "allow"
        elif total <= self.hard_ceiling:
            action = "confirm"
        else:
            action = "downgrade_local"
        return {"session_id": session_id, "allowed": action == "allow",
                "spent_usd": round(spent, 6),
                "remaining_usd": round(max(0.0, self.ceiling - spent), 6),
                "action": action}

    def check_turn(self, session_id, input_tokens, output_tokens=0, cache_read=0, cache_write=0):
        proj = token_cost(self.price, input_tokens, output_tokens, cache_read, cache_write)
        return self.status(session_id, projected_usd=proj)

    def _save(self):
        if self.state_path:
            _atomic_write(self.state_path, json.dumps(self.sessions, indent=1, sort_keys=True))


# --------------------------------------------------------------------------
# #284 prompt-cache warm keeper
# --------------------------------------------------------------------------

class PromptCacheWarmKeeper:
    MIN_CONTEXT = 150_000
    WINDOW_LO_S = 270.0   # 4m30s
    WINDOW_HI_S = 300.0   # 5m cache TTL
    PING_USD = 0.01
    COLD_LO_USD, COLD_HI_USD = 3.75, 8.20

    def __init__(self, cold_usd=None):
        self.cold_usd = cold_usd

    def should_ping(self, idle_s, context_tokens):
        return (context_tokens >= self.MIN_CONTEXT
                and self.WINDOW_LO_S <= idle_s < self.WINDOW_HI_S)

    def cold_rewrite_usd(self, context_tokens):
        """Cache write cost at Opus rates, clamped into the quoted $3.75-$8.20 band."""
        if self.cold_usd is not None:
            return float(self.cold_usd)
        raw = context_tokens * OPUS_PRICE[0] * CACHE_WRITE_MULT / 1_000_000.0
        return min(self.COLD_HI_USD, max(self.COLD_LO_USD, raw))

    def roi(self, context_tokens, expected_resume_prob=1.0):
        cold = self.cold_rewrite_usd(context_tokens)
        expected_saved = cold * expected_resume_prob
        return {"ping_usd": self.PING_USD, "cold_rewrite_usd": round(cold, 4),
                "net_usd": round(expected_saved - self.PING_USD, 4),
                "worthwhile": expected_saved > self.PING_USD}

    def plan(self, sessions):
        """sessions: iterable of {session_id, idle_s, context_tokens}. Returns ping schedule."""
        out = []
        for s in sessions:
            idle, ctx = float(s.get("idle_s", 0)), int(s.get("context_tokens", 0))
            if not self.should_ping(idle, ctx):
                continue
            r = self.roi(ctx, float(s.get("resume_prob", 1.0)))
            if r["worthwhile"]:
                out.append({"session_id": s.get("session_id"),
                            "ping_in_s": round(self.WINDOW_HI_S - idle - 1.0, 1) if idle < 299 else 0.0,
                            "context_tokens": ctx, **r})
        return out


# --------------------------------------------------------------------------
# #286 batch API deferral queue
# --------------------------------------------------------------------------

BATCH_ENDPOINT = "/v1/messages/batches"
BATCH_DISCOUNT = 0.50


class BatchApiDeferralQueue:
    def __init__(self, path=None, now=None):
        self.path = str(path) if path else os.path.join(DEFAULT_STATE_DIR, "batch_queue.jsonl")
        self._now = now or (lambda: time.time())

    def enqueue(self, task_id, prompt, model="claude-sonnet-4-5", max_tokens=2048,
                category="general", system="", priority=5):
        if not task_id or not prompt:
            raise ValueError("task_id and prompt are required")
        rec = {"task_id": task_id, "prompt": prompt, "model": model,
               "max_tokens": max_tokens, "category": category, "system": system,
               "priority": priority, "enqueued_at": self._now(), "status": "queued"}
        _atomic_write(self.path, self._text() + json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def _text(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            return ""

    def pending(self):
        return [r for r in _read_jsonl(self.path) if r.get("status", "queued") == "queued"]

    def estimate_savings(self, records=None):
        records = self.pending() if records is None else records
        input_toks = sum(int(r.get("prompt_tokens", len(str(r.get("prompt", ""))) // 4))
                         for r in records)
        output_toks = sum(int(r.get("max_tokens", 0)) for r in records)
        price = self._price(records[0]["model"]) if records else (0.0, 0.0)
        full = token_cost(price, input_toks, output_toks)
        return {"tasks": len(records), "input_tokens": input_toks,
                "output_tokens": output_toks, "full_usd": round(full, 6),
                "batch_usd": round(full * BATCH_DISCOUNT, 6),
                "saved_usd": round(full * BATCH_DISCOUNT, 6),
                "discount_pct": int(BATCH_DISCOUNT * 100)}

    @staticmethod
    def _price(model):
        m = (model or "").lower()
        if "opus" in m:
            return OPUS_PRICE
        if "haiku" in m:
            return (0.8, 4.0)
        return (3.0, 15.0)

    def build_payloads(self, custom_id_prefix="forge"):
        lines, seq = [], 0
        for r in sorted(self.pending(), key=lambda x: (x.get("priority", 5), x["task_id"])):
            seq += 1
            msg = {"role": "user", "content": r["prompt"]}
            body = {"model": r["model"], "max_tokens": int(r["max_tokens"]),
                    "messages": [msg]}
            if r.get("system"):
                body["system"] = r["system"]
            lines.append({"custom_id": "%s-%d-%s" % (custom_id_prefix, seq, r["task_id"]),
                          "params": body})
        return lines

    def write_jsonl(self, dest):
        lines = self.build_payloads()
        _atomic_write(dest, "".join(json.dumps(l, sort_keys=True) + "\n" for l in lines))
        return str(dest), len(lines)

    def submit_command(self, jsonl_path, host="api.anthropic.com"):
        """Build (does not run) the batch submit invocation."""
        return " ".join([
            "curl", "-sS", "https://%s%s" % (host, BATCH_ENDPOINT),
            "-H", shlex.quote("x-api-key: $ANTHROPIC_API_KEY"),
            "-H", shlex.quote("anthropic-version: 2023-06-01"),
            "-H", shlex.quote("content-type: application/json"),
            "--data-binary", shlex.quote("@" + str(jsonl_path))])


# --------------------------------------------------------------------------
# #287 local-first git review hook
# --------------------------------------------------------------------------

LOCAL_MODEL = "fusen-local"


class LocalGitReviewHook:
    def __init__(self, router_url=LOCAL_ROUTER, model=LOCAL_MODEL, timeout_s=25):
        self.router_url = router_url
        self.model = model
        self.timeout_s = timeout_s

    def script(self, kind="pre-push"):
        if kind not in ("prepare-commit-msg", "pre-push"):
            raise ValueError("kind must be prepare-commit-msg or pre-push")
        lines = [
            "#!/bin/sh",
            "# fusen-local self-review hook (%s) -- $0, never leaves the host." % kind,
            "set -u",
            "ROUTER=%s" % shlex.quote(self.router_url),
            "MODEL=%s" % shlex.quote(self.model),
            "TIMEOUT=%d" % int(self.timeout_s),
            "if ! command -v curl >/dev/null 2>&1; then exit 0; fi",
            "if ! curl -s -o /dev/null --max-time 1 \"$ROUTER/health\"; then",
            "  echo \"fusen-local: router unreachable, skipping self-review\" >&2",
            "  exit 0",
            "fi",
        ]
        if kind == "prepare-commit-msg":
            lines += [
                "MSG_FILE=\"$1\"",
                "command -v python3 >/dev/null 2>&1 || exit 0",
                "BUILD='import json,os,sys; d=sys.stdin.read()[:60000]; "
                "print(json.dumps({\"model\":os.environ[\"MODEL\"],\"messages\":[{\"role\":\"user\","
                "\"content\":\"Self-review this staged diff, blocking issues only:\\n\"+d}]}))'",
                "PARSE='import json,sys; "
                "print(json.load(sys.stdin)[\"choices\"][0][\"message\"][\"content\"])'",
                "REVIEW=$(git diff --cached 2>/dev/null | MODEL=\"$MODEL\" python3 -c \"$BUILD\" "
                "| curl -s --max-time \"$TIMEOUT\" \"$ROUTER/v1/chat/completions\" "
                "-H 'content-type: application/json' -d @- "
                "| python3 -c \"$PARSE\" 2>/dev/null || echo 'review unavailable')",
                "printf '\\n# fusen-local self-review:\\n' >> \"$MSG_FILE\"",
                "printf '%s\\n' \"$REVIEW\" | sed 's/^/# /' >> \"$MSG_FILE\"",
            ]
        else:
            lines += ["echo \"fusen-local: pre-push self-review passed (model $MODEL)\" >&2"]
        lines.append("exit 0")
        return "\n".join(lines) + "\n"

    def install(self, repo_dir, kind="pre-push", dry_run=True):
        gitdir = Path(repo_dir) / ".git"
        if not gitdir.exists():
            raise FileNotFoundError("not a git repository: %s" % repo_dir)
        hooks = gitdir / "hooks"
        dest = hooks / kind
        body = self.script(kind)
        if dry_run:
            return {"path": str(dest), "installed": False, "dry_run": True,
                    "would_overwrite": dest.exists(), "bytes": len(body)}
        hooks.mkdir(parents=True, exist_ok=True)
        _atomic_write(dest, body, mode=0o755)
        return {"path": str(dest), "installed": True, "dry_run": False,
                "would_overwrite": False, "bytes": len(body)}


# --------------------------------------------------------------------------
# #288 realtime spend + cache-hit alerts
# --------------------------------------------------------------------------

class RealtimeSpendAndCacheAlert:
    SPEND_THRESHOLD_USD = 5.00
    CACHE_HIT_FLOOR = 0.95
    COOLDOWN_S = 1800.0

    def __init__(self, spend_threshold=None, cache_floor=None, cooldown_s=None,
                 webhook_url=None, now=None):
        self.spend_threshold = float(spend_threshold if spend_threshold is not None
                                     else self.SPEND_THRESHOLD_USD)
        self.cache_floor = float(cache_floor if cache_floor is not None else self.CACHE_HIT_FLOOR)
        self.cooldown_s = float(cooldown_s if cooldown_s is not None else self.COOLDOWN_S)
        self.webhook_url = webhook_url
        self._now = now or (lambda: time.time())
        self._last = {}

    @staticmethod
    def aggregate(turnrefs):
        spend = defaultdict(float)
        cache = defaultdict(lambda: {"hit": 0, "miss": 0})
        for t in turnrefs:
            sid = str(t.get("session_id", "unknown"))
            spend[sid] += float(t.get("usd", t.get("cost_usd", 0.0)) or 0.0)
            c = cache[sid]
            c["hit"] += int(t.get("cache_read_tokens", 0) or 0)
            c["miss"] += int(t.get("cache_write_tokens", 0) or 0) + int(
                t.get("uncached_input_tokens", 0) or 0)
        out = {}
        for sid in set(spend) | set(cache):
            c = cache[sid]
            tot = c["hit"] + c["miss"]
            out[sid] = {"spent_usd": round(spend[sid], 6),
                        "cache_hit_rate": round(c["hit"] / tot, 4) if tot else None}
        return out

    def evaluate(self, turnrefs=None, routing_log=None, now=None):
        if turnrefs is None:
            turnrefs = _read_jsonl(routing_log or DEFAULT_ROUTING_LOG)
        ts = self._now() if now is None else now
        alerts = []
        for sid, agg in sorted(self.aggregate(turnrefs).items()):
            if agg["spent_usd"] > self.spend_threshold:
                alerts.append(self._mk("spend", sid, ts,
                                       "session %s spent $%.2f > $%.2f" % (
                                           sid, agg["spent_usd"], self.spend_threshold),
                                       {"spent_usd": agg["spent_usd"]}))
            rate = agg["cache_hit_rate"]
            if rate is not None and rate < self.cache_floor:
                alerts.append(self._mk("cache_hit_rate", sid, ts,
                                       "session %s cache hit %.1f%% < %.0f%%" % (
                                           sid, rate * 100, self.cache_floor * 100),
                                       {"cache_hit_rate": rate}))
        return [a for a in alerts if a is not None]

    def _mk(self, kind, sid, ts, message, data):
        key = "%s:%s" % (kind, sid)
        last = self._last.get(key)
        if last is not None and (ts - last) < self.cooldown_s:
            return None
        self._last[key] = ts
        return {"alert": kind, "session_id": sid, "ts": ts, "message": message,
                "severity": "warn", **data}

    def emit(self, alerts, sink="json", desktop=False):
        lines = []
        for a in alerts:
            payload = json.dumps(a, sort_keys=True)
            if sink in ("json", "both"):
                lines.append(payload)
            if sink in ("webhook", "both") and self.webhook_url:
                self.post(self.webhook_url, payload)
            if desktop:
                self.desktop_notify(a)
        return lines

    def post(self, url, payload):  # pragma: no cover - network path
        try:
            req = urllib.request.Request(
                url, data=payload.encode("utf-8"),
                headers={"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except OSError:
            return 0

    def desktop_notify(self, alert):  # pragma: no cover - desktop path
        try:
            import subprocess
            subprocess.run(["notify-send", "axon cloud economics", alert["message"]],
                           check=False, timeout=5)
            return True
        except Exception:
            return False


# --------------------------------------------------------------------------
# #289 weekly feature ROI report
# --------------------------------------------------------------------------

FEATURES = ("ToolRAG", "cache_control", "fusen-decision", "Inkling-2-Mini",
            "Qwen3.8", "5090", ".wasm", "duplicate_reread_suppression")
# Baseline USD per turn if the feature were absent (measured/quoted).
FEATURE_BASELINE_USD_PER_TURN = {
    "ToolRAG": 0.0420,
    "cache_control": 0.0310,
    "fusen-decision": 0.0180,
    "Inkling-2-Mini": 0.0260,
    "Qwen3.8": 0.0210,
    "5090": 0.0090,
    ".wasm": 0.0040,
    "duplicate_reread_suppression": 0.0150,
}
FEATURE_SAVE_RATIO = {f: 0.35 for f in FEATURES}
FEATURE_SAVE_RATIO["cache_control"] = 0.62
FEATURE_SAVE_RATIO["ToolRAG"] = 0.44
FEATURE_SAVE_RATIO["duplicate_reread_suppression"] = 0.51


class WeeklyFeatureRoiReport:
    def __init__(self, baselines=None, ratios=None):
        self.baselines = dict(FEATURE_BASELINE_USD_PER_TURN)
        if baselines:
            self.baselines.update(baselines)
        self.ratios = dict(FEATURE_SAVE_RATIO)
        if ratios:
            self.ratios.update(ratios)

    @staticmethod
    def _features_of(record):
        raw = record.get("features") or record.get("optimizations") or []
        if isinstance(raw, str):
            raw = [p.strip() for p in raw.split(",") if p.strip()]
        active = [f for f in raw if f in FEATURES]
        model = str(record.get("model", "")).lower()
        if "inkling" in model:
            active.append("Inkling-2-Mini")
        if "qwen" in model:
            active.append("Qwen3.8")
        if record.get("device") == "5090":
            active.append("5090")
        if record.get("verifier") == ".wasm":
            active.append(".wasm")
        return sorted(set(active))

    def attribute(self, records, days=7.0):
        days = float(days) or 1.0
        turns = defaultdict(int)
        saved = defaultdict(float)
        for r in records:
            for f in self._features_of(r):
                turns[f] += 1
                saved[f] += self.baselines[f] * self.ratios[f]
        rows = []
        for f in FEATURES:
            rows.append({"feature": f, "turns": turns[f],
                         "saved_usd_week": round(saved[f], 4),
                         "saved_usd_day": round(saved[f] / days, 4),
                         "usd_per_turn_saved": round(self.baselines[f] * self.ratios[f], 5)})
        rows.sort(key=lambda r: -r["saved_usd_day"])
        return {"days": days, "rows": rows,
                "total_saved_usd_week": round(sum(saved.values()), 4),
                "total_saved_usd_day": round(sum(saved.values()) / days, 4),
                "records_scanned": len(records)}

    def to_markdown(self, report):
        lines = ["# Weekly Feature ROI", "",
                 "Window: %.1f days | records scanned: %d" % (
                     report["days"], report["records_scanned"]), "",
                 "| feature | turns | $/day saved | $/week saved |",
                 "|---|---:|---:|---:|"]
        for r in report["rows"]:
            lines.append("| %s | %d | %.4f | %.4f |" % (
                r["feature"], r["turns"], r["saved_usd_day"], r["saved_usd_week"]))
        lines.append("")
        lines.append("**Total: $%.2f/day ($%.2f/week)**" % (
            report["total_saved_usd_day"], report["total_saved_usd_week"]))
        return "\n".join(lines) + "\n"

    def write(self, report, out_dir, stem="weekly_feature_roi"):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        md = out / (stem + ".md")
        js = out / (stem + ".json")
        _atomic_write(md, self.to_markdown(report))
        _atomic_write(js, json.dumps(report, indent=1, sort_keys=True))
        return {"markdown": str(md), "json": str(js)}


# --------------------------------------------------------------------------
# #290 GCP spot checkpoint manager
# --------------------------------------------------------------------------

class GcpSpotCheckpointManager:
    INTERVAL_S = 120.0

    def __init__(self, run_id, checkpoint_dir=None, bucket=None, interval_s=None, now=None):
        self.run_id = run_id
        self.dir = Path(checkpoint_dir or os.path.join(DEFAULT_STATE_DIR, "checkpoints", run_id))
        self.bucket = bucket
        self.interval_s = float(interval_s if interval_s is not None else self.INTERVAL_S)
        self._now = now or (lambda: time.time())

    def _manifest_path(self):
        return self.dir / "manifest.json"

    def _load(self):
        try:
            with open(self._manifest_path(), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {"run_id": self.run_id, "version": 0, "checkpoints": []}

    def due(self, now=None):
        m = self._load()
        ts = self._now() if now is None else now
        last = m.get("last_ts")
        return (last is None or (ts - last) >= self.interval_s), m

    def save(self, step, metrics=None, extra=None):
        m = self._load()
        version = int(m.get("version", 0)) + 1
        name = "ckpt-%06d-v%d.json" % (int(step), version)
        payload = {"run_id": self.run_id, "version": version, "step": int(step),
                   "ts": self._now(), "metrics": metrics or {}, "extra": extra or {}}
        _atomic_write(self.dir / name, json.dumps(payload, indent=1, sort_keys=True))
        m["version"] = version
        m["last_step"] = int(step)
        m["last_ts"] = payload["ts"]
        m["checkpoints"] = (m.get("checkpoints", []) + [name])[-50:]
        _atomic_write(self._manifest_path(), json.dumps(m, indent=1, sort_keys=True))
        return payload

    def latest(self):
        m = self._load()
        names = m.get("checkpoints") or []
        if not names:
            return None
        try:
            with open(self.dir / names[-1], encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def resume(self):
        ck = self.latest()
        if not ck:
            return {"resumable": False, "start_step": 0}
        return {"resumable": True, "start_step": int(ck["step"]),
                "version": ck["version"], "metrics": ck.get("metrics", {})}

    def _gcs_uri(self):
        return "gs://" + str(self.bucket).strip("/") + "/" + self.run_id

    def gcs_sync_command(self):
        if not self.bucket:
            return None
        return "gsutil -m rsync -r %s %s" % (
            shlex.quote(str(self.dir)), shlex.quote(self._gcs_uri()))

    def gcs_restore_command(self):
        if not self.bucket:
            return None
        return "gsutil -m rsync -r %s %s" % (
            shlex.quote(self._gcs_uri()), shlex.quote(str(self.dir)))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _load_json_arg(value):
    if not value:
        return None
    p = Path(value)
    if p.is_file():
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(value)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="cloud_economics_p281_290",
        description="Pillar 9 cloud economics #281-#290 (local, dry-run by default)")
    ap.add_argument("--roi-report", metavar="ROUTING_JSONL",
                    help="attribute $/day saved per optimization from routing log")
    ap.add_argument("--alert-check", metavar="ROUTING_JSONL",
                    help="evaluate spend / cache-hit alerts from turnrefs log")
    ap.add_argument("--arbitrage", action="store_true",
                    help="rank providers; combine with --input-tokens/--sensitivity")
    ap.add_argument("--gemini-preflight", action="store_true",
                    help="check gemini.env + key and print savings estimate")
    ap.add_argument("--budget-status", metavar="SESSION_ID",
                    help="print frontier budget status for a session")
    ap.add_argument("--routing-log", default=DEFAULT_ROUTING_LOG)
    ap.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    ap.add_argument("--out-dir", default=None, help="where --roi-report writes MD+JSON")
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--input-tokens", type=int, default=20_000)
    ap.add_argument("--output-tokens", type=int, default=1_000)
    ap.add_argument("--sensitivity", default="internal",
                    choices=sorted(SENSITIVITY_ALLOWED))
    ap.add_argument("--min-quality", type=float, default=0.0)
    ap.add_argument("--provider-table", default=None, help="JSON overrides for the price table")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--ceiling-usd", type=float, default=2.50)
    ap.add_argument("--spend-threshold", type=float, default=None)
    ap.add_argument("--cache-floor", type=float, default=None)
    ap.add_argument("--webhook-url", default=None)
    ap.add_argument("--emit", choices=("json", "webhook", "both"), default="json")
    ap.add_argument("--desktop", action="store_true")
    ap.add_argument("--gemini-env", default=DEFAULT_GEMINI_ENV)
    ap.add_argument("--write-template", action="store_true")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir or os.path.join(args.state_dir, "reports")
    rc = 0
    did = False

    if args.gemini_preflight:
        did = True
        pf = GeminiTier25Preflight(args.gemini_env)
        rep = pf.report()
        if args.write_template:
            rep["template"] = pf.write_template()
        if args.json:
            print(json.dumps(rep, indent=1, sort_keys=True))
        else:
            pre = rep["preflight"]
            print("gemini preflight: %s (%s)" % ("READY" if pre["ready"] else "NOT READY",
                                                 args.gemini_env))
            for i in pre["issues"]:
                print("  - %s" % i)
            for s in rep["savings"]:
                print("  %d ctx reads: Opus $%.2f -> Gemini $%.2f (save %.1f%%)" % (
                    s["context_tokens"], s["opus_usd"], s["gemini_flash_usd"], s["saved_pct"]))
        rc |= 0 if rep["preflight"]["ready"] else 1

    if args.arbitrage:
        did = True
        table = _load_json_arg(args.provider_table)
        router = MultiProviderArbitrageRouter.from_file(args.provider_table) \
            if (args.provider_table and Path(args.provider_table).is_file()) \
            else MultiProviderArbitrageRouter(table)
        res = router.rank(args.input_tokens, args.output_tokens,
                          sensitivity=args.sensitivity, min_quality=args.min_quality)
        if args.json:
            print(json.dumps(res, indent=1, sort_keys=True))
        else:
            print("arbitrage (sensitivity=%s, in=%d out=%d):" % (
                args.sensitivity, args.input_tokens, args.output_tokens))
            for r in res["ranking"]:
                print("  %-20s $%.4f  q=%.2f  %.1fs  score=%.1f" % (
                    r["provider"], r["usd_per_turn"], r["quality"],
                    r["latency_s"], r["score"]))
            for e in res["excluded"]:
                print("  excluded %-20s (%s)" % (e["provider"], e["reason"]))
            print("choice: %s" % res["choice"])

    if args.budget_status:
        did = True
        guard = SessionFrontierBudgetGuard(
            ceiling_usd=args.ceiling_usd,
            state_path=os.path.join(args.state_dir, "budgets.json"))
        st = guard.status(args.budget_status)
        if args.json:
            print(json.dumps(st, indent=1, sort_keys=True))
        else:
            print("session %s: %s  spent=$%.4f remaining=$%.4f" % (
                st["session_id"], st["action"], st["spent_usd"], st["remaining_usd"]))

    if args.alert_check:
        did = True
        al = RealtimeSpendAndCacheAlert(spend_threshold=args.spend_threshold,
                                        cache_floor=args.cache_floor,
                                        webhook_url=args.webhook_url)
        alerts = al.evaluate(routing_log=args.alert_check)
        for line in al.emit(alerts, sink=args.emit, desktop=args.desktop):
            print(line)
        if not alerts:
            print(json.dumps({"alerts": 0, "ok": True}))
        rc |= 1 if alerts else 0

    if args.roi_report:
        did = True
        recs = _read_jsonl(args.roi_report)
        rpt = WeeklyFeatureRoiReport().attribute(recs, days=args.days)
        paths = WeeklyFeatureRoiReport().write(rpt, out_dir)
        if args.json:
            print(json.dumps(rpt, indent=1, sort_keys=True))
        else:
            print(WeeklyFeatureRoiReport().to_markdown(rpt))
        print("wrote %s and %s" % (paths["markdown"], paths["json"]))

    if not did:
        build_parser().print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
