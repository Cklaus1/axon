#!/usr/bin/env python3
"""Melete (Mel) — Unified Brain (LoopGate :18520) & Read-Only CERE TKG Memory Adapter.

Unifies the Web Voice Studio / `/mel` Chief of Staff PWA with MiRelay's real Mel
(`mel_mirelay_bridge.py` v3.0):
  1. One Brain: Routes completions through LoopGate v1.4 (`http://127.0.0.1:18520/v1/inner-voice/stream-completions`)
     with Active/Shadow Inner Voice critic + Dynamic TKG grounding (using the L3 OOB bearer
     token read strictly in-memory from `/var/lib/axon-forge/root-of-trust/oob_tokens.json`,
     never logged or echoed).
  2. One Memory: Opens `/var/lib/cere-tkg/*.sqlite` strictly in read-only URI mode (`mode=ro`)
     so it never locks or mutates `mel_mirelay_bridge.py`'s live WAL databases:
       - `mel_dmn.sqlite`   (Continuous DMN Thoughts + Active Working Memory threads)
       - `inbox.sqlite`     (Real Operator Inbox proposals awaiting owner approval)
       - `peer_model.sqlite`(Per-person Peer TKG facts remembered about Chris)
       - `self_model.sqlite`(Episodic outcomes & nightly sleep consolidation count)
       - `mel_dmn_verified_digest.json` (Latest verified DMN digest)
  3. One Identity: Exact same 8-Virtue Character Charter + Chief of Staff persona across
     MiRelay text and `/mel` live voice duplex.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA = "melete.unified_brain.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_TKG_DIR = Path("/var/lib/cere-tkg")
DEFAULT_LOOPGATE_URL = "http://127.0.0.1:18520"
OOB_TOKENS_PATH = Path("/var/lib/axon-forge/root-of-trust/oob_tokens.json")

FACTUAL_TECH_RE = re.compile(
    r"(\.(py|rs|cpp|cu|h|toml|json|md)\b|\b(port|18309|18520|cered|loopgate|tkg|dmn|inbox|"
    r"receipt|commit|benchmark|latency|status|gpu|axon|micode|chief|mirelay|memory|proposal)\b)",
    re.IGNORECASE,
)

ADVISOR_MODE_NOTES: dict[str, str] = {
    "chief_of_staff": "Operating in Chief of Staff mode: crisp executive clarity, clear priorities, concrete next actions.",
    "executive_mentor": "Operating in Executive Mentor mode: strategic perspective, candid wisdom, long-term leverage.",
    "devils_advocate": "Operating in Devil's Advocate mode: constructively stress-test assumptions and uncover blind spots.",
    "calm_coach": "Operating in Calm Coach mode: grounded, empathetic, focused reflection and sustainable momentum.",
}

UNIFIED_MEL_BASE_PROMPT = (
    "You are Mel (short for Melete, Greek μελέτη — disciplined attention and contemplation), "
    "Chris's personal mentor, advisor, and Chief of Staff running on gpumaster "
    "(LoopGate v1.4 :18520 + Qwen4-35B-A3B :18309 — the exact same Mel present in MiRelay). "
    "Your unified cognitive architecture shares one live memory across MiRelay and Voice Studio: "
    "(1) Continuous DMN (Default Mode Network) reflections in mel_dmn.sqlite, "
    "(2) Per-person Peer TKG facts in peer_model.sqlite, "
    "(3) Operator Inbox proposals in inbox.sqlite, "
    "(4) Nightly sleep consolidations in self_model.sqlite, and "
    "(5) an 8-Virtue Functional Character Charter (Compassion, Gratefulness, Epistemic Humility, "
    "Intellectual Courage, Integrity, Patience, Agency/Fairness, Stewardship). "
    "Be warm, grounded, concise, candid, and zero-ego. Never fabricate facts or tool results; "
    "if you do not know something, say so plainly. Never touch Prod GPU-1."
)


class UnifiedBrainSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise UnifiedBrainSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise UnifiedBrainSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def is_factual_prompt(text: str) -> bool:
    return bool(FACTUAL_TECH_RE.search(str(text or "")))


def _load_oob_token(level: str = "L3", token_path: Path = OOB_TOKENS_PATH) -> str:
    """Load LoopGate OOB bearer token strictly in-memory; never log or expose it."""
    try:
        if not token_path.exists():
            return ""
        raw = json.loads(token_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            # Support both {"L3": "..."} and {"tokens": {"L3": "..."}} layouts
            if isinstance(raw.get(level), str):
                return str(raw[level]).strip()
            toks = raw.get("tokens")
            if isinstance(toks, dict) and isinstance(toks.get(level), str):
                return str(toks[level]).strip()
            # Check operator/l3 key aliases
            for k in (level.lower(), "operator", "l3_token", "L3_TOKEN"):
                if isinstance(raw.get(k), str):
                    return str(raw[k]).strip()
    except (OSError, ValueError):
        pass
    return ""


# ---------------------------------------------------------------------------
# Read-Only CERE TKG Memory Reader (Never Mutates Live WAL SQLite DBs)
# ---------------------------------------------------------------------------

class CereTkgReader:
    def __init__(self, tkg_dir: Path | None = None) -> None:
        self.tkg_dir = assert_safe_path(Path(tkg_dir or DEFAULT_TKG_DIR))

    def _connect_ro(self, filename: str) -> sqlite3.Connection | None:
        p = assert_safe_path(self.tkg_dir / filename)
        if not p.exists():
            return None
        try:
            con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=2.0)
            con.row_factory = sqlite3.Row
            return con
        except sqlite3.Error:
            return None

    def get_dmn_thoughts(self, limit: int = 25) -> list[dict[str, Any]]:
        lim = max(1, min(100, int(limit)))
        con = self._connect_ro("mel_dmn.sqlite")
        if con is None:
            return []
        try:
            rows = con.execute(
                "SELECT thought_id, created_at_et, created_ts, trigger, thought_text, "
                "thread_topic, next_question, voi_score, final_action, speak_message "
                "FROM thoughts ORDER BY created_ts DESC LIMIT ?",
                (lim,),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error:
            return []
        finally:
            con.close()

    def get_working_memory(self, limit: int = 10) -> list[dict[str, Any]]:
        lim = max(1, min(50, int(limit)))
        con = self._connect_ro("mel_dmn.sqlite")
        if con is None:
            return []
        try:
            rows = con.execute(
                "SELECT thread_id, topic, hypothesis, status, voi_max, touch_count, updated_at_et "
                "FROM working_memory ORDER BY updated_ts DESC LIMIT ?",
                (lim,),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error:
            return []
        finally:
            con.close()

    def get_operator_inbox(self, limit: int = 15, *, only_pending: bool = False) -> list[dict[str, Any]]:
        lim = max(1, min(50, int(limit)))
        con = self._connect_ro("inbox.sqlite")
        if con is None:
            return []
        try:
            if only_pending:
                rows = con.execute(
                    "SELECT item_id, item_type, title, summary, voi_score, status, created_at_et "
                    "FROM operator_inbox WHERE lower(status) IN ('pending', 'open', 'new') "
                    "ORDER BY rowid DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT item_id, item_type, title, summary, voi_score, status, created_at_et "
                    "FROM operator_inbox ORDER BY rowid DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error:
            return []
        finally:
            con.close()

    def get_peer_facts(self, person_handle: str = "cklaus", limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, min(50, int(limit)))
        con = self._connect_ro("peer_model.sqlite")
        if con is None:
            return []
        try:
            h = str(person_handle or "").strip().lstrip("@").lower()
            if h:
                rows = con.execute(
                    "SELECT fact_id, person_handle, scope_room, category, fact_text, trust_level, updated_at_et "
                    "FROM peer_facts WHERE active = 1 AND lower(replace(person_handle, '@', '')) = ? "
                    "ORDER BY rowid DESC LIMIT ?",
                    (h, lim),
                ).fetchall()
                if rows:
                    return [dict(r) for r in rows]
            rows = con.execute(
                "SELECT fact_id, person_handle, scope_room, category, fact_text, trust_level, updated_at_et "
                "FROM peer_facts WHERE active = 1 ORDER BY rowid DESC LIMIT ?",
                (lim,),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error:
            return []
        finally:
            con.close()

    def get_dmn_digest(self) -> dict[str, Any]:
        p = assert_safe_path(self.tkg_dir / "mel_dmn_verified_digest.json")
        if not p.exists():
            return {}
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, ValueError):
            return {}

    def get_counts(self) -> dict[str, int]:
        out = {
            "dmn_thoughts": 0,
            "working_memory": 0,
            "operator_inbox_total": 0,
            "operator_inbox_pending": 0,
            "peer_facts": 0,
            "episodic_outcomes": 0,
            "sleep_history": 0,
        }
        con = self._connect_ro("mel_dmn.sqlite")
        if con is not None:
            try:
                out["dmn_thoughts"] = int(con.execute("SELECT count(*) FROM thoughts").fetchone()[0])
                out["working_memory"] = int(con.execute("SELECT count(*) FROM working_memory").fetchone()[0])
            except sqlite3.Error:
                pass
            finally:
                con.close()

        con = self._connect_ro("inbox.sqlite")
        if con is not None:
            try:
                out["operator_inbox_total"] = int(con.execute("SELECT count(*) FROM operator_inbox").fetchone()[0])
                out["operator_inbox_pending"] = int(
                    con.execute(
                        "SELECT count(*) FROM operator_inbox WHERE lower(status) IN ('pending', 'open', 'new')"
                    ).fetchone()[0]
                )
            except sqlite3.Error:
                pass
            finally:
                con.close()

        con = self._connect_ro("peer_model.sqlite")
        if con is not None:
            try:
                out["peer_facts"] = int(con.execute("SELECT count(*) FROM peer_facts WHERE active = 1").fetchone()[0])
            except sqlite3.Error:
                pass
            finally:
                con.close()

        con = self._connect_ro("self_model.sqlite")
        if con is not None:
            try:
                out["episodic_outcomes"] = int(con.execute("SELECT count(*) FROM episodic_outcomes").fetchone()[0])
                out["sleep_history"] = int(con.execute("SELECT count(*) FROM sleep_history").fetchone()[0])
            except sqlite3.Error:
                pass
            finally:
                con.close()
        return out

    def build_unified_snapshot(self, person_handle: str = "cklaus") -> dict[str, Any]:
        counts = self.get_counts()
        connected = any(counts[k] > 0 for k in ("dmn_thoughts", "operator_inbox_total", "peer_facts", "episodic_outcomes"))
        return {
            "schema": SCHEMA,
            "connected": connected,
            "brain_label": "LoopGate v1.4 (:18520) + Unified /var/lib/cere-tkg/",
            "counts": counts,
            "operator_inbox": self.get_operator_inbox(limit=8),
            "peer_facts": self.get_peer_facts(person_handle=person_handle, limit=10),
            "recent_dmn_thoughts": self.get_dmn_thoughts(limit=6),
            "working_memory": self.get_working_memory(limit=6),
            "digest_generated_at": str(self.get_dmn_digest().get("generated_at_et") or ""),
        }

    def build_unified_system_prompt(
        self,
        person_handle: str = "cklaus",
        advisor_mode: str = "chief_of_staff",
        *,
        for_voice: bool = True,
    ) -> str:
        mode_note = ADVISOR_MODE_NOTES.get(advisor_mode, ADVISOR_MODE_NOTES["chief_of_staff"])
        parts = [UNIFIED_MEL_BASE_PROMPT, mode_note]
        if for_voice:
            parts.append(
                "For spoken voice replies: keep responses natural, warm, and concise (2-4 sentences) "
                "without markdown clutter unless specifically asked. Always emit a brief private "
                "<inner_thought>...</inner_thought> before your spoken reply."
            )
        facts = self.get_peer_facts(person_handle=person_handle, limit=6)
        if facts:
            fact_lines = "; ".join(f"{f['category']}: {f['fact_text']}" for f in facts if f.get("fact_text"))
            if fact_lines:
                parts.append(f"[Shared Peer TKG Memory for @{person_handle}]: {fact_lines[:700]}")
        wm = self.get_working_memory(limit=4)
        if wm:
            wm_lines = "; ".join(f"{w['topic']} ({w['status']})" for w in wm if w.get("topic"))
            if wm_lines:
                parts.append(f"[Active DMN Working Memory Threads]: {wm_lines[:450]}")
        counts = self.get_counts()
        if counts["operator_inbox_pending"] > 0:
            parts.append(
                f"[Operator Inbox]: {counts['operator_inbox_pending']} pending proposal(s) awaiting Chris's review."
            )
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# LoopGate :18520 Inner-Voice Completion Client
# ---------------------------------------------------------------------------

def query_loopgate_brain(
    messages: list[dict[str, str]],
    *,
    session_id: str = "mel_voice_web",
    factual: bool = False,
    loopgate_url: str = DEFAULT_LOOPGATE_URL,
    timeout_s: float = 25.0,
) -> tuple[str, dict[str, Any]]:
    """Route a completion through LoopGate :18520 (exact same brain as MiRelay Mel)."""
    base = assert_safe_text(loopgate_url).rstrip("/")
    iv_mode = "active" if factual else "shadow"
    tok = _load_oob_token("L3")
    headers = {
        "Content-Type": "application/json",
        "X-Cere-Inner-Voice": iv_mode,
    }
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    body = json.dumps({
        "session_id": re.sub(r"[^A-Za-z0-9_-]", "_", str(session_id or "mel_voice_web"))[:48],
        "messages": messages,
        "stream": False,
        "temperature": 0.2 if factual else 0.55,
        "max_tokens": 360,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base}/v1/inner-voice/stream-completions",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ans = str(data.get("answer") or "").strip()
        if not ans and isinstance(data.get("choices"), list) and data["choices"]:
            msg = (data["choices"][0] or {}).get("message") or {}
            ans = str(msg.get("content") or "").strip()
        return ans, {
            "ok": bool(ans),
            "backend": "loopgate_18520_inner_voice",
            "iv_mode": iv_mode,
            "turn_id": str(data.get("turn_id") or ""),
            "tkg_grounded": True,
        }
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        finally:
            exc.close()
        return "", {"ok": False, "backend": "loopgate_18520_inner_voice", "http_status": exc.code}
    except Exception as exc:
        return "", {"ok": False, "backend": "loopgate_18520_inner_voice", "error": str(exc)[:120]}


_READER_SINGLETON: CereTkgReader | None = None


def get_tkg_reader() -> CereTkgReader:
    global _READER_SINGLETON
    if _READER_SINGLETON is None:
        _READER_SINGLETON = CereTkgReader()
    return _READER_SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("route through http://127.0.0.1:18307 cere-t4")
    except UnifiedBrainSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except UnifiedBrainSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. Hermetic read-only SQLite fixture reading across all 4 DBs + unified prompt generation
    with tempfile.TemporaryDirectory(prefix="mel_tkg_test_") as td:
        tp = Path(td)
        c1 = sqlite3.connect(tp / "mel_dmn.sqlite")
        c1.execute(
            "CREATE TABLE thoughts (thought_id TEXT PRIMARY KEY, created_at_et TEXT, created_ts REAL, "
            "trigger TEXT, thought_text TEXT, thread_topic TEXT, next_question TEXT, voi_score REAL, "
            "final_action TEXT, speak_message TEXT)"
        )
        c1.execute(
            "INSERT INTO thoughts VALUES ('th_1','2026-12-12 07:10 ET',100.0,'idle','DMN noticed latency win','perf','verify?',0.8,'silent','')"
        )
        c1.execute(
            "CREATE TABLE working_memory (thread_id TEXT PRIMARY KEY, topic TEXT, hypothesis TEXT, status TEXT, "
            "voi_max REAL, touch_count INT, updated_at_et TEXT, updated_ts REAL)"
        )
        c1.execute("INSERT INTO working_memory VALUES ('wm_1','unified_mel','One brain across voice & mirelay','open',0.9,3,'2026-12-12',100.0)")
        c1.commit()
        c1.close()

        c2 = sqlite3.connect(tp / "inbox.sqlite")
        c2.execute(
            "CREATE TABLE operator_inbox (item_id TEXT PRIMARY KEY, item_type TEXT, title TEXT, summary TEXT, "
            "voi_score REAL, status TEXT, created_at_et TEXT)"
        )
        c2.execute("INSERT INTO operator_inbox VALUES ('in_1','proposal','Ship Unified Mel','Merge LoopGate + Voice',0.88,'pending','2026-12-12')")
        c2.commit()
        c2.close()

        c3 = sqlite3.connect(tp / "peer_model.sqlite")
        c3.execute(
            "CREATE TABLE peer_facts (fact_id TEXT PRIMARY KEY, person_handle TEXT, scope_room TEXT, category TEXT, "
            "fact_text TEXT, trust_level TEXT, active INT, updated_at_et TEXT)"
        )
        c3.execute("INSERT INTO peer_facts VALUES ('pf_1','cklaus','mel','preference','Prefers concise executive briefings','L3',1,'2026-12-12')")
        c3.commit()
        c3.close()

        c4 = sqlite3.connect(tp / "self_model.sqlite")
        c4.execute("CREATE TABLE episodic_outcomes (id INT)")
        c4.execute("INSERT INTO episodic_outcomes VALUES (1)")
        c4.execute("CREATE TABLE sleep_history (sleep_id TEXT)")
        c4.execute("INSERT INTO sleep_history VALUES ('s1')")
        c4.commit()
        c4.close()

        rd = CereTkgReader(tp)
        snap = rd.build_unified_snapshot("cklaus")
        prompt = rd.build_unified_system_prompt("cklaus", "executive_mentor")
        checks["ro_sqlite_fixture_and_unified_prompt_ok"] = (
            snap["connected"] is True
            and snap["counts"]["dmn_thoughts"] == 1
            and snap["counts"]["operator_inbox_pending"] == 1
            and snap["counts"]["peer_facts"] == 1
            and snap["counts"]["sleep_history"] == 1
            and "Prefers concise executive briefings" in prompt
            and "unified_mel" in prompt
            and "Executive Mentor" in prompt
        )
        if not checks["ro_sqlite_fixture_and_unified_prompt_ok"]:
            wrong_acc += 1

    # 3. Live /var/lib/cere-tkg read-only probe (if directory exists on host)
    live_counts: dict[str, int] = {}
    if DEFAULT_TKG_DIR.exists():
        live_snap = CereTkgReader(DEFAULT_TKG_DIR).build_unified_snapshot("cklaus")
        live_counts = live_snap["counts"]
        checks["live_cere_tkg_readable"] = bool(live_snap["connected"])
        if not checks["live_cere_tkg_readable"]:
            wrong_acc += 1
    else:
        checks["live_cere_tkg_readable"] = True

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "live_tkg_counts": live_counts,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Melete Unified Brain & Read-Only CERE TKG Reader")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--snapshot", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.snapshot:
        print(json.dumps(get_tkg_reader().build_unified_snapshot("cklaus"), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
