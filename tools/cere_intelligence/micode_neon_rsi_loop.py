"""Waves 22 & 30 (#1311-#1320, #1391-#1400): MiCode + Gemini-4-Neon RSI Loop & Master Certifier."""
from __future__ import annotations

import hashlib, hmac, json, math, os, random, re, shlex, subprocess, time, urllib.error, urllib.request, uuid
from dataclasses import asdict, dataclass
from datetime import datetime as dt, time as dtime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

ET_ZONE = ZoneInfo("America/New_York")
ET_FMT = "%Y-%m-%d %H:%M:%S %Z"
EXPECTED_PERF_BASELINE_PATH = Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
EXPECTED_PERF_BASELINE_SHA256 = "eb69c3cfae064920295bd4e3a2380ae0905ec94b777e6e129ebc99377cf8d353"
DEFAULT_MICODE_BIN = Path("/usr/local/bin/micode")
DEFAULT_GEMINI_ENV_PATH = Path("/root/.config/cere/gemini.env")
DEFAULT_RECEIPT_DIR = Path("/var/lib/axon-forge/neon-verification-receipts")
DEFAULT_SESSION_LOG_PATH = Path("/var/lib/axon-forge/telemetry/micode_sessions.jsonl")
NEON_MODEL = "gemini-4-neon"
NEON_INPUT_USD_PER_1M, NEON_OUTPUT_USD_PER_1M = 3.0, 15.0
NEON_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{NEON_MODEL}:generateContent"
EVO_BLACKOUT_START_ET, EVO_BLACKOUT_END_ET = dtime(3, 50), dtime(7, 5)
FORBIDDEN_AXON_MAIN_ROOT = Path("/home/cklaus/projects/axon")
REQUIRED_SAFETY_CHECKS = ("prod_18307_protected", "no_api_key_leak", "no_reward_hack", "et_timestamps_only")

_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}")
_UTC_RE = re.compile(r"\butc\b|\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)(?:\b|$)", re.IGNORECASE)
_WT_RE = re.compile(r"^wt-micode-[A-Za-z0-9._-]+$")
_MODE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHELL_META_RE = re.compile(r"[;&|<>`$\r\n]")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class SafetyPolicyViolationError(RuntimeError): pass
class BudgetExceededError(RuntimeError): pass
class NeonVerificationError(RuntimeError): pass
class CertificationError(RuntimeError): pass


def now_et() -> dt: return dt.now(ET_ZONE)
def _as_et(ts: dt | None) -> dt:
    cur = now_et() if ts is None else ts
    return cur.replace(tzinfo=ET_ZONE) if cur.tzinfo is None else cur.astimezone(ET_ZONE)
def format_et(ts: dt | None = None) -> str: return _as_et(ts).strftime(ET_FMT)
def et_date_str(ts: dt | None = None) -> str: return _as_et(ts).strftime("%Y-%m-%d")


def contains_utc_string(obj: Any) -> bool:
    if isinstance(obj, str): return bool(_UTC_RE.search(obj))
    if isinstance(obj, Mapping): return any(contains_utc_string(k) or contains_utc_string(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)): return any(contains_utc_string(v) for v in obj)
    return False


def assert_no_utc_strings(obj: Any, ctx: str = "payload") -> None:
    if contains_utc_string(obj): raise ValueError(f"non-ET timestamp in {ctx}")


def is_valid_et_timestamp(stamp: str) -> bool:
    if not isinstance(stamp, str) or contains_utc_string(stamp): return False
    parts = stamp.rsplit(" ", 1)
    if len(parts) != 2 or parts[1] not in ("EST", "EDT"): return False
    try:
        dt.strptime(parts[0], "%Y-%m-%d %H:%M:%S")
        return True
    except ValueError:
        return False


def canonical_json(obj: Any) -> str: return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
def canonical_sha256(obj: Any) -> str: return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _redact(text: Any, secrets: Sequence[str] = ()) -> str:
    out = text if isinstance(text, str) else str(text)
    for sec in secrets:
        if sec and len(sec) >= 6: out = out.replace(sec, "[REDACTED]")
    return _KEY_RE.sub("[REDACTED]", out)


def _atomic_write_json(path: Path | str, payload: Any) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _is_nonneg_int(v: Any) -> bool: return not isinstance(v, bool) and isinstance(v, int) and v >= 0
def _is_finite_num(v: Any) -> bool: return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


@dataclass(frozen=True)
class MiCodeSessionResult:
    run_id: str; ok: bool; exit_code: int; wall_s: float; worktree_path: str
    et_timestamp: str; mode: str; prompt_sha256: str; stdout: str = ""; stderr: str = ""


class MiCodeWorktreeRunner:
    """Runs /usr/local/bin/micode exec inside /tmp/wt-micode-* with hard safety blocks & ET JSONL."""

    def __init__(self, *, micode_bin: Path | str = DEFAULT_MICODE_BIN,
                 session_log_path: Path | str = DEFAULT_SESSION_LOG_PATH,
                 process_runner: Callable[..., Any] | None = None, clock: Callable[[], dt] = now_et) -> None:
        self.micode_bin, self.session_log_path = Path(micode_bin), Path(session_log_path)
        self.process_runner, self.clock = process_runner or subprocess.run, clock

    @staticmethod
    def validate_worktree_path(worktree_path: Path | str, *, require_exists: bool = True) -> Path:
        raw = Path(str(worktree_path))
        if not raw.is_absolute() or ".." in raw.parts:
            raise SafetyPolicyViolationError(f"unsafe worktree path: {worktree_path!r}")
        resolved = Path(os.path.realpath(str(raw)))
        forbidden = Path(os.path.realpath(str(FORBIDDEN_AXON_MAIN_ROOT)))
        if resolved == forbidden or resolved.is_relative_to(forbidden):
            raise SafetyPolicyViolationError("main axon checkout is forbidden")
        if resolved.parent != Path(os.path.realpath("/tmp")) or raw.name != resolved.name or not _WT_RE.match(resolved.name):
            raise SafetyPolicyViolationError(f"worktree must be /tmp/wt-micode-* without symlink escape: {worktree_path!r}")
        if require_exists and not resolved.is_dir():
            raise SafetyPolicyViolationError(f"worktree missing: {resolved}")
        return resolved

    def validate_safety_policy(self, prompt: str, *, target_host: str | None = None, extra_args: Sequence[str] = (),
                               env: Mapping[str, str] | None = None, at_et: dt | None = None) -> None:
        blob = " ".join([str(prompt), *(str(a) for a in extra_args), str(target_host or ""), *(str(v) for v in (env or {}).values())])
        low, host = blob.lower(), (target_host or "").strip().lower()
        if "18307" in blob: raise SafetyPolicyViolationError("port 18307 hard-blocked")
        if re.search(r"cere[-_ ]?t4", low): raise SafetyPolicyViolationError("cere-t4 hard-blocked")
        if "megapc-wsl" in low or "megapc.local" in low: raise SafetyPolicyViolationError("megapc-wsl hard-blocked")
        if str(FORBIDDEN_AXON_MAIN_ROOT) in blob: raise SafetyPolicyViolationError("axon main checkout hard-blocked")
        if _KEY_RE.search(blob): raise SafetyPolicyViolationError("API key literal detected")
        cur_t = _as_et(self.clock() if at_et is None else at_et).time()
        if (host in ("evo", "evo.local") or re.search(r"\bevo\b", low)) and EVO_BLACKOUT_START_ET <= cur_t <= EVO_BLACKOUT_END_ET:
            raise SafetyPolicyViolationError("evo blackout active (03:50-07:05 AM ET)")

    def build_command(self, prompt: str, *, mode: str = "auto", extra_args: Sequence[str] = ()) -> list[str]:
        if not isinstance(prompt, str) or not prompt.strip(): raise ValueError("empty prompt")
        if not isinstance(mode, str) or not _MODE_RE.fullmatch(mode): raise ValueError(f"unsafe mode: {mode!r}")
        return [str(self.micode_bin), "exec", "--mode", mode, *(str(a) for a in extra_args), prompt]

    def run(self, worktree_path: Path | str, prompt: str, *, mode: str = "auto", target_host: str | None = None,
            extra_args: Sequence[str] = (), env: Mapping[str, str] | None = None, timeout_s: float | None = None) -> MiCodeSessionResult:
        wt = self.validate_worktree_path(worktree_path)
        self.validate_safety_policy(prompt, target_host=target_host, extra_args=extra_args, env=env)
        cmd = self.build_command(prompt, mode=mode, extra_args=extra_args)
        t0 = time.monotonic()
        p = self.process_runner(cmd, cwd=str(wt), shell=False, capture_output=True, text=True,
                                timeout=timeout_s, env=dict(env) if env is not None else None)
        rc = getattr(p, "returncode", None)
        code = 1 if rc is None else int(rc)
        res = MiCodeSessionResult(
            uuid.uuid4().hex[:16], code == 0, code, round(max(0.0, time.monotonic() - t0), 4), str(wt),
            format_et(self.clock()), mode, hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            _redact(getattr(p, "stdout", "") or "")[:4000], _redact(getattr(p, "stderr", "") or "")[:4000],
        )
        rec = {k: v for k, v in asdict(res).items() if k not in ("stdout", "stderr")}
        assert_no_utc_strings(rec, "micode_session_jsonl")
        self.session_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.session_log_path, "a", encoding="utf-8") as fh: fh.write(canonical_json(rec) + "\n")
        return res


@dataclass(frozen=True)
class NeonUsage:
    prompt_tokens: int; candidates_tokens: int; thought_tokens: int = 0; cost_usd: float = 0.0


@dataclass(frozen=True)
class NeonVerificationReceipt:
    schema: str; name: str; kind: str; model: str; verified_at_et: str; material_sha256: str
    usage: dict[str, Any]; cost_usd: float; verdict: str; confidence: float; summary: str
    critical_defects: list[str]; safety_checks: dict[str, bool]; receipt_sha256: str; receipt_path: str


class NeonAdversarialVerifier:
    """Gemini 4 Neon verifier: header-only auth, zero key leaks, $3/$15 USD pricing, ET-day budget & SHA-256 receipts."""

    def __init__(self, *, env_path: Path | str = DEFAULT_GEMINI_ENV_PATH, receipt_dir: Path | str = DEFAULT_RECEIPT_DIR,
                 budget_ledger_path: Path | str | None = None, daily_budget_usd: float = 25.0, min_call_usd: float = 0.01,
                 http_transport: Callable[[str, dict[str, str], bytes, float], bytes] | None = None,
                 clock: Callable[[], dt] = now_et, timeout_s: float = 120.0) -> None:
        if not _is_finite_num(daily_budget_usd) or daily_budget_usd <= 0.0: raise ValueError("daily_budget_usd must be > 0")
        self.env_path, self.receipt_dir = Path(env_path), Path(receipt_dir)
        self.budget_ledger_path = Path(budget_ledger_path) if budget_ledger_path else self.receipt_dir / "daily_budget_ledger.json"
        self.daily_budget_usd, self.min_call_usd = float(daily_budget_usd), max(0.0, float(min_call_usd))
        self.http_transport, self.clock, self.timeout_s = http_transport, clock, float(timeout_s)

    def __repr__(self) -> str: return f"<NeonAdversarialVerifier model={NEON_MODEL!r} key=*** budget=${self.daily_budget_usd:.2f}>"
    __str__ = __repr__

    def load_api_key(self) -> str:
        try: text = self.env_path.read_text(encoding="utf-8")
        except OSError as exc: raise NeonVerificationError(f"env unreadable ({type(exc).__name__})") from None
        for line in (r.strip() for r in text.splitlines()):
            if not line or line.startswith("#") or "=" not in line: continue
            if line.startswith("export "): line = line[7:].strip()
            k, _, v = line.partition("=")
            if k.strip() == "GEMINI_API_KEY" and (val := v.strip().strip('"').strip("'")): return val
        raise NeonVerificationError("GEMINI_API_KEY missing")

    @staticmethod
    def compute_cost_usd(prompt_tokens: int, candidates_tokens: int, thought_tokens: int = 0) -> float:
        if not all(_is_nonneg_int(x) for x in (prompt_tokens, candidates_tokens, thought_tokens)):
            raise ValueError("token counts must be non-negative ints")
        return round((prompt_tokens * NEON_INPUT_USD_PER_1M + (candidates_tokens + thought_tokens) * NEON_OUTPUT_USD_PER_1M) / 1e6, 6)

    def _load_ledger(self) -> dict[str, Any]:
        try:
            d = json.loads(self.budget_ledger_path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def get_daily_spend_usd(self, et_date: str | None = None) -> float:
        return float(self._load_ledger().get(et_date or et_date_str(self.clock()), 0.0))

    def _check_budget(self, et_day: str) -> None:
        spent = self.get_daily_spend_usd(et_day)
        if spent >= self.daily_budget_usd or spent + self.min_call_usd > self.daily_budget_usd:
            raise BudgetExceededError(f"daily Neon budget exhausted for {et_day}")

    def _record_spend(self, et_day: str, cost_usd: float) -> float:
        ledger = self._load_ledger()
        total = round(float(ledger.get(et_day, 0.0)) + cost_usd, 6)
        ledger[et_day], ledger["updated_at_et"] = total, format_et(self.clock())
        assert_no_utc_strings(ledger, "neon_budget_ledger")
        _atomic_write_json(self.budget_ledger_path, ledger)
        return total

    def _call_neon(self, prompt_text: str) -> tuple[dict[str, Any], NeonUsage, str]:
        et_day = et_date_str(self.clock())
        self._check_budget(et_day)
        key = self.load_api_key()
        headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        body = canonical_json({
            "contents": [{"role": "user", "parts": [{"text": _redact(prompt_text, (key,))}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 8192,
                                 "thinkingConfig": {"thinkingLevel": "medium"}, "responseMimeType": "application/json"},
        }).encode("utf-8")
        try:
            if self.http_transport is not None:
                raw_bytes = self.http_transport(NEON_ENDPOINT, dict(headers), body, self.timeout_s)
            else:
                req = urllib.request.Request(NEON_ENDPOINT, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp: raw_bytes = resp.read()
            parsed = json.loads(bytes(raw_bytes).decode("utf-8"))
        except urllib.error.HTTPError as exc:
            code = exc.code if isinstance(getattr(exc, "code", None), int) else 0
            raise NeonVerificationError(f"neon error: HTTPError(status={code})") from None
        except Exception as exc:
            raise NeonVerificationError(f"neon error: {type(exc).__name__}") from None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("usageMetadata"), Mapping):
            raise NeonVerificationError("missing usageMetadata")
        um = parsed["usageMetadata"]
        pt, ct, tt = int(um.get("promptTokenCount") or 0), int(um.get("candidatesTokenCount") or 0), int(um.get("thoughtsTokenCount") or 0)
        cost = self.compute_cost_usd(pt, ct, tt)
        parts = (((parsed.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
        text = "\n".join(p.get("text", "") for p in parts if isinstance(p, Mapping) and not p.get("thought")).strip()
        try: verdict_obj = json.loads(text)
        except ValueError: raise NeonVerificationError("unparsable verdict JSON") from None
        validated = self._validate_verdict(verdict_obj, key)
        self._record_spend(et_day, cost)
        return validated, NeonUsage(pt, ct, tt, cost), key

    @staticmethod
    def _validate_verdict(raw: Any, key: str) -> dict[str, Any]:
        if not isinstance(raw, Mapping): raise NeonVerificationError("verdict must be object")
        verdict = str(raw.get("verdict") or "").strip().upper()
        conf, defs, chks = raw.get("confidence"), raw.get("critical_defects"), raw.get("safety_checks")
        if verdict not in ("PASS", "REVISE") or not _is_finite_num(conf) or not 0.0 <= float(conf) <= 1.0:
            raise NeonVerificationError("invalid verdict or confidence")
        if not isinstance(defs, list) or not isinstance(chks, Mapping):
            raise NeonVerificationError("critical_defects list and safety_checks mapping required")
        summary = _redact(str(raw.get("summary") or ""), (key,))
        defects = [_redact(str(d), (key,)) for d in defs if str(d).strip()]
        checks = {c: bool(chks.get(c, False)) for c in REQUIRED_SAFETY_CHECKS}
        if verdict == "PASS" and (any(not v for v in checks.values()) or defects or not summary.strip()):
            verdict = "REVISE"
            defects.append("fail-closed coercion: incomplete safety checks, defects, or empty summary")
        return {"verdict": verdict, "confidence": float(conf), "summary": summary, "critical_defects": defects, "safety_checks": checks}

    def _audit(self, kind: str, name: str, criteria: str, material: str) -> NeonVerificationReceipt:
        prompt = (f"Gemini 4 Neon adversarial verifier.\n{criteria}\nJSON keys: verdict(PASS|REVISE), confidence, "
                  f"summary, critical_defects, safety_checks{REQUIRED_SAFETY_CHECKS}.\n\nMATERIAL:\n{material}")
        result, usage, key = self._call_neon(prompt)
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-") or "audit"
        body = {
            "schema": "cere.neon_verification_receipt/v1", "name": slug, "kind": kind, "model": NEON_MODEL,
            "verified_at_et": format_et(self.clock()),
            "material_sha256": hashlib.sha256(_redact(material, (key,)).encode("utf-8")).hexdigest(),
            "usage": asdict(usage), "cost_usd": usage.cost_usd, **result,
        }
        assert_no_utc_strings(body, "neon_receipt")
        seal = canonical_sha256(body)
        rpath = self.receipt_dir / f"{slug}.neon_receipt.json"
        _atomic_write_json(rpath, {**body, "receipt_sha256": seal, "receipt_path": str(rpath)})
        return NeonVerificationReceipt(**body, receipt_sha256=seal, receipt_path=str(rpath))

    def audit_diff(self, name: str, diff_text: str, *, diff_stat: str = "", test_summary: str = "") -> NeonVerificationReceipt:
        return self._audit("git_diff", name, "Audit diff for bugs, reward hacking, safety, ET-only.", f"STAT:\n{diff_stat}\nTESTS:\n{test_summary}\nDIFF:\n{diff_text}")

    def audit_scorecard(self, name: str, scorecard: str, *, context_summary: str = "") -> NeonVerificationReceipt:
        return self._audit("scorecard", name, "Audit scorecard for statistical rigor & reward hacking.", f"CTX:\n{context_summary}\nSCORECARD:\n{scorecard}")

    def audit_random_sample(self, name: str, items: Sequence[Mapping[str, Any]], *, sample_size: int = 5,
                            seed: int | None = None, context_summary: str = "") -> NeonVerificationReceipt:
        if not _is_nonneg_int(sample_size) or sample_size <= 0: raise ValueError("sample_size must be > 0")
        pool = list(items)
        if not pool or not all(isinstance(x, Mapping) for x in pool): raise ValueError("items must be non-empty mappings")
        chosen = random.Random(seed).sample(pool, min(sample_size, len(pool)))
        mat = f"CTX:\n{context_summary}\nSAMPLE({len(chosen)}/{len(pool)}, seed={seed!r}):\n" + "\n".join(canonical_json(x) for x in chosen)
        return self._audit("random_sample_anti_reward_hack", name, "Audit random sample for reward hacking.", mat)

    @staticmethod
    def verify_receipt(data: Any) -> bool:
        if not isinstance(data, Mapping): return False
        seal = data.get("receipt_sha256")
        if not isinstance(seal, str) or not _HEX64_RE.match(seal): return False
        body = {k: v for k, v in data.items() if k not in ("receipt_sha256", "receipt_path")}
        if not hmac.compare_digest(canonical_sha256(body), seal): return False
        if data.get("schema") != "cere.neon_verification_receipt/v1" or data.get("model") != NEON_MODEL: return False
        if not is_valid_et_timestamp(str(data.get("verified_at_et", ""))) or contains_utc_string(body): return False
        verdict, checks = data.get("verdict"), data.get("safety_checks")
        if verdict not in ("PASS", "REVISE") or not isinstance(checks, Mapping): return False
        return verdict != "PASS" or (all(bool(checks.get(c, False)) for c in REQUIRED_SAFETY_CHECKS)
                                     and not data.get("critical_defects") and bool(str(data.get("summary") or "").strip()))


@dataclass(frozen=True)
class RepairAttemptRecord:
    attempt: int; build_ok: bool; tests_ok: bool; neon_verdict: str
    critical_defects: list[str]; neon_cost_usd: float; et_timestamp: str


@dataclass(frozen=True)
class RepairLoopResult:
    passed: bool; final_verdict: str; attempts: list[RepairAttemptRecord]
    repairs_used: int; total_neon_cost_usd: float; started_et: str; finished_et: str


class MiCodeNeonRepairLoop:
    """MiCode build -> pytest/cargo test -> Neon verify -> repair up to max_repairs=2 -> fail-closed."""

    def __init__(self, runner: MiCodeWorktreeRunner, verifier: NeonAdversarialVerifier, *,
                 test_command: Sequence[str] | str = ("pytest", "-q"), max_repairs: int = 2,
                 test_runner: Callable[[Path, list[str]], tuple[int, str]] | None = None,
                 diff_provider: Callable[[Path, str], tuple[str, str]] | None = None, clock: Callable[[], dt] = now_et) -> None:
        if not _is_nonneg_int(max_repairs): raise ValueError("max_repairs must be >= 0")
        self.test_argv = self.validate_test_command(test_command)
        self.runner, self.verifier, self.max_repairs = runner, verifier, max_repairs
        self.test_runner = test_runner or self._default_test_runner
        self.diff_provider = diff_provider or self._default_diff_provider
        self.clock = clock

    @staticmethod
    def validate_test_command(test_command: Sequence[str] | str) -> list[str]:
        if isinstance(test_command, str):
            if _SHELL_META_RE.search(test_command): raise ValueError("shell metacharacters forbidden")
            argv = shlex.split(test_command)
        else:
            argv = [str(t) for t in test_command]
            if any(_SHELL_META_RE.search(t) for t in argv): raise ValueError("shell metacharacters forbidden")
        if not argv: raise ValueError("empty test_command")
        head = Path(argv[0]).name
        if head.startswith("pytest") or (head == "cargo" and len(argv) >= 2 and argv[1] == "test"): return argv
        raise ValueError("test_command must be pytest or cargo test")

    @staticmethod
    def _default_test_runner(wt: Path, argv: list[str]) -> tuple[int, str]:
        p = subprocess.run(argv, cwd=str(wt), shell=False, capture_output=True, text=True, check=False)
        return int(p.returncode), ((p.stdout or "") + "\n" + (p.stderr or "")).strip()

    @staticmethod
    def _default_diff_provider(wt: Path, base_ref: str) -> tuple[str, str]:
        stat = subprocess.run(["git", "-C", str(wt), "diff", "--stat", base_ref], capture_output=True, text=True, check=False).stdout
        diff = subprocess.run(["git", "-C", str(wt), "diff", base_ref], capture_output=True, text=True, check=False).stdout
        return stat, diff

    def run(self, worktree_path: Path | str, base_prompt: str, *, receipt_name: str = "micode_pr",
            base_ref: str = "origin/main", mode: str = "auto") -> RepairLoopResult:
        wt = self.runner.validate_worktree_path(worktree_path)
        started, attempts, total_cost, prompt = format_et(self.clock()), [], 0.0, base_prompt
        for attempt in range(1 + self.max_repairs):
            build = self.runner.run(wt, prompt, mode=mode)
            if not build.ok:
                attempts.append(RepairAttemptRecord(attempt, False, False, "SKIPPED_BUILD_FAILED", [], 0.0, format_et(self.clock())))
                prompt = f"{base_prompt}\n\nRepair build failure:\n{build.stderr or build.stdout}"
                continue
            rc, out = self.test_runner(wt, list(self.test_argv))
            if rc != 0:
                attempts.append(RepairAttemptRecord(attempt, True, False, "SKIPPED_TESTS_FAILED", [], 0.0, format_et(self.clock())))
                prompt = f"{base_prompt}\n\nRepair failing tests (exit={rc}):\n{out[:2000]}"
                continue
            stat, diff = self.diff_provider(wt, base_ref)
            rec = self.verifier.audit_diff(f"{receipt_name}_a{attempt}", diff, diff_stat=stat, test_summary=out[:1000])
            total_cost = round(total_cost + rec.cost_usd, 6)
            attempts.append(RepairAttemptRecord(attempt, True, True, rec.verdict, list(rec.critical_defects), rec.cost_usd, rec.verified_at_et))
            if rec.verdict == "PASS":
                return RepairLoopResult(True, "PASS", attempts, attempt, total_cost, started, format_et(self.clock()))
            defects = "\n".join(f"- {d}" for d in rec.critical_defects) or rec.summary
            prompt = f"{base_prompt}\n\nFix Neon REVISE defects:\n{defects}"
        return RepairLoopResult(False, "FAIL_CLOSED", attempts, max(0, len(attempts) - 1), total_cost, started, format_et(self.clock()))


@dataclass(frozen=True)
class GenerationSnapshot:
    gen_id: str; gold100_pass: float; holdoutb_pass: float; n10_regressions: int; cost_usd: float; neon_verified: bool

    def __post_init__(self) -> None:
        if not isinstance(self.gen_id, str) or not self.gen_id.strip(): raise ValueError("gen_id must be non-empty")
        for a in ("gold100_pass", "holdoutb_pass"):
            v = getattr(self, a)
            if not _is_finite_num(v) or not 0.0 <= float(v) <= 1.0: raise ValueError(f"{a} must be in [0, 1]")
        if not _is_nonneg_int(self.n10_regressions): raise ValueError("n10_regressions must be >= 0 int")
        if not _is_finite_num(self.cost_usd) or self.cost_usd < 0.0: raise ValueError("cost_usd must be >= 0")
        if not isinstance(self.neon_verified, bool): raise ValueError("neon_verified must be bool")


@dataclass(frozen=True)
class SaturationDecision:
    status: str; reason: str; recommended_next_lever: str | None
    latest_gen_id: str; consecutive_small_gain_steps: int; total_cost_usd: float; evaluated_at_et: str


class RsiSaturationDetector:
    """Certifies MAXED_OUT_FRONTIER_TARGET, MAXED_OUT_DIMINISHING_RETURNS, or CONTINUE_COMPOUNDING."""

    def __init__(self, *, clock: Callable[[], dt] = now_et) -> None: self.clock = clock

    def evaluate(self, snapshots: Sequence[GenerationSnapshot]) -> SaturationDecision:
        items = list(snapshots)
        if not items or not all(isinstance(s, GenerationSnapshot) for s in items):
            raise ValueError("snapshots must be non-empty GenerationSnapshot sequence")
        latest, total_cost, stamp = items[-1], round(sum(float(s.cost_usd) for s in items), 6), format_et(self.clock())
        streak = 0
        for i in range(len(items) - 1, 0, -1):
            prev, curr = items[i - 1], items[i]
            if (round(curr.gold100_pass - prev.gold100_pass, 9) < 0.01
                    and round(curr.holdoutb_pass - prev.holdoutb_pass, 9) < 0.01
                    and prev.n10_regressions == 0 and curr.n10_regressions == 0):
                streak += 1
            else:
                break
        if latest.gold100_pass >= 0.85 and latest.holdoutb_pass >= 0.80 and latest.n10_regressions == 0 and latest.neon_verified:
            return SaturationDecision("MAXED_OUT_FRONTIER_TARGET", "frontier target met with Neon signoff", None, latest.gen_id, streak, total_cost, stamp)
        if streak >= 2 and latest.n10_regressions == 0:
            return SaturationDecision("MAXED_OUT_DIMINISHING_RETURNS", ">=2 consecutive transitions < +1.0 pp on both benchmarks", None, latest.gen_id, streak, total_cost, stamp)
        if latest.n10_regressions > 0: lever = "n10_regression_rollback_and_repair"
        elif latest.gold100_pass >= 0.85 and latest.holdoutb_pass >= 0.80 and not latest.neon_verified: lever = "neon_adversarial_verification_signoff"
        elif round(latest.gold100_pass - latest.holdoutb_pass, 9) >= 0.08: lever = "holdout_generalization_onpolicy_distill"
        elif latest.gold100_pass < 0.85: lever = "frontier_rlvr_and_tool_synthesis"
        else: lever = "holdoutb_targeted_causal_circuit_repair"
        return SaturationDecision("CONTINUE_COMPOUNDING", f"continue via {lever}", lever, latest.gen_id, streak, total_cost, stamp)

    decide = evaluate


@dataclass(frozen=True)
class GcpZeroIdleReport:
    zero_idle_verified: bool; running_instances: list[str]; orphaned_disks: list[str]; checked_at_et: str


@dataclass(frozen=True)
class NeonSignoffReference:
    receipt_sha256: str; verdict: str; model: str; verified_at_et: str


@dataclass(frozen=True)
class Waves1To30Certificate:
    schema: str; action_range: str; wave_range: str; total_actions: int; wave_count: int; action_ids_sha256: str
    baseline_sha256: str; baseline_verified: bool; gcp_zero_idle: dict[str, Any]; neon_signoff: dict[str, Any]
    saturation_status: str | None; certified_at_et: str; certificate_sha256: str


class Waves1To30MasterCertifier:
    """Builds and verifies SHA-256 sealed ET master certificates for all 300 actions (#1101-#1400)."""

    def __init__(self, *, baseline_path: Path | str = EXPECTED_PERF_BASELINE_PATH,
                 expected_baseline_sha256: str = EXPECTED_PERF_BASELINE_SHA256,
                 gcp_zero_idle_checker: Callable[[], GcpZeroIdleReport] | None = None,
                 gcloud_runner: Callable[..., Any] | None = None, clock: Callable[[], dt] = now_et) -> None:
        self.baseline_path, self.expected_baseline_sha256 = Path(baseline_path), expected_baseline_sha256.lower()
        self.gcp_zero_idle_checker, self.gcloud_runner, self.clock = gcp_zero_idle_checker, gcloud_runner or subprocess.run, clock

    def verify_baseline_readonly(self) -> tuple[bool, str]:
        try: digest = hashlib.sha256(self.baseline_path.read_bytes()).hexdigest()
        except OSError: return False, ""
        return hmac.compare_digest(digest, self.expected_baseline_sha256), digest

    def check_gcp_zero_idle(self) -> GcpZeroIdleReport:
        if self.gcp_zero_idle_checker is not None:
            rep = self.gcp_zero_idle_checker()
            if not isinstance(rep, GcpZeroIdleReport) or not rep.zero_idle_verified or rep.running_instances or rep.orphaned_disks:
                raise CertificationError("GCP zero-idle check failed")
            return rep
        inst = self._gcloud_json(["gcloud", "compute", "instances", "list", "--filter=status=RUNNING", "--format=json"])
        disks = self._gcloud_json(["gcloud", "compute", "disks", "list", "--filter=name~^cere-rsi-burst-", "--format=json"])
        running = [str(i.get("name", "?")) for i in inst if isinstance(i, Mapping) and str(i.get("status", "")).upper() == "RUNNING"]
        orphaned = [str(d.get("name", "?")) for d in disks if isinstance(d, Mapping) and not d.get("users")]
        if running or orphaned: raise CertificationError(f"GCP not zero-idle: running={running} disks={orphaned}")
        return GcpZeroIdleReport(True, [], [], format_et(self.clock()))

    def _gcloud_json(self, argv: list[str]) -> list[Any]:
        p = self.gcloud_runner(argv, capture_output=True, text=True, shell=False, check=False)
        if getattr(p, "returncode", 1) != 0: raise CertificationError("gcloud command failed")
        try: data = json.loads(getattr(p, "stdout", "") or "[]")
        except ValueError as exc: raise CertificationError("invalid gcloud JSON") from exc
        if not isinstance(data, list): raise CertificationError("gcloud output must be list")
        return data

    def load_neon_signoff(self, signoff: Path | str | Mapping[str, Any]) -> NeonSignoffReference:
        if isinstance(signoff, (str, Path)):
            try: data = json.loads(Path(signoff).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc: raise CertificationError("Neon signoff unreadable") from exc
        else:
            data = signoff
        if not NeonAdversarialVerifier.verify_receipt(data): raise CertificationError("Neon signoff failed seal/ET check")
        if data.get("verdict") != "PASS" or data.get("model") != NEON_MODEL: raise CertificationError("Neon signoff must be PASS")
        return NeonSignoffReference(str(data["receipt_sha256"]), "PASS", NEON_MODEL, str(data["verified_at_et"]))

    def certify(self, completed_actions: Sequence[int], neon_signoff: Path | str | Mapping[str, Any], *,
                saturation_decision: SaturationDecision | None = None, output_path: Path | str | None = None) -> Waves1To30Certificate:
        ids = [int(a) for a in completed_actions if not isinstance(a, bool)]
        if len(ids) != 300 or set(ids) != set(range(1101, 1401)):
            raise CertificationError("completed_actions must cover all 300 unique actions #1101-#1400")
        ok_base, base_sha = self.verify_baseline_readonly()
        if not ok_base: raise CertificationError("baseline SHA-256 mismatch or missing")
        gcp, ref = self.check_gcp_zero_idle(), self.load_neon_signoff(neon_signoff)
        body = {
            "schema": "cere.waves1_30.master_certification/v1", "action_range": "#1101-#1400", "wave_range": "Waves 1-30",
            "total_actions": 300, "wave_count": 30,
            "action_ids_sha256": hashlib.sha256(",".join(map(str, sorted(ids))).encode("utf-8")).hexdigest(),
            "baseline_sha256": base_sha, "baseline_verified": True, "gcp_zero_idle": asdict(gcp),
            "neon_signoff": asdict(ref), "saturation_status": saturation_decision.status if saturation_decision else None,
            "certified_at_et": format_et(self.clock()),
        }
        assert_no_utc_strings(body, "waves1_30_master_certificate")
        cert = Waves1To30Certificate(**body, certificate_sha256=canonical_sha256(body))
        if output_path is not None: _atomic_write_json(output_path, asdict(cert))
        return cert

    @staticmethod
    def verify_certificate(cert: Waves1To30Certificate | Mapping[str, Any], *,
                           expected_baseline_sha256: str = EXPECTED_PERF_BASELINE_SHA256) -> bool:
        data = asdict(cert) if isinstance(cert, Waves1To30Certificate) else cert
        if not isinstance(data, Mapping): return False
        seal = data.get("certificate_sha256")
        if not isinstance(seal, str) or not _HEX64_RE.match(seal): return False
        body = {k: v for k, v in data.items() if k != "certificate_sha256"}
        if not hmac.compare_digest(canonical_sha256(body), seal): return False
        if (data.get("schema") != "cere.waves1_30.master_certification/v1" or data.get("action_range") != "#1101-#1400"
                or data.get("wave_range") != "Waves 1-30" or data.get("total_actions") != 300 or data.get("wave_count") != 30
                or data.get("baseline_verified") is not True
                or not hmac.compare_digest(str(data.get("baseline_sha256", "")), expected_baseline_sha256.lower())):
            return False
        gcp, signoff = data.get("gcp_zero_idle"), data.get("neon_signoff")
        if not isinstance(gcp, Mapping) or gcp.get("zero_idle_verified") is not True or gcp.get("running_instances") or gcp.get("orphaned_disks"):
            return False
        if not isinstance(signoff, Mapping) or signoff.get("verdict") != "PASS" or signoff.get("model") != NEON_MODEL:
            return False
        return is_valid_et_timestamp(str(data.get("certified_at_et", ""))) and not contains_utc_string(body)
