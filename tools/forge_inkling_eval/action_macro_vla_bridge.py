#!/usr/bin/env python3
"""CereWorld "Cerebellum" — Hybrid DOM/VLA Grounding & Auto-Compiled Action Macros (`action_macro_vla_bridge.py`).

Implements 3 high-speed UI/agency acceleration primitives (stdlib + PIL, WrongAcc == 0):
  1. `plan_hybrid_ui_action(goal, html_dom=None, screenshot_path=None, vla_ground_fn=None)`
     — Prefers deterministic DOM Accessibility Tree (`brain_agency_loop`) for zero coordinate
       drift, seamlessly falling back to a fast VLA motor-cortex model (e.g., Qwen2.5-VL-7B /
       UI-TARS-7B) for canvas/native OS dialogs with L39/LoRA trajectory telemetry.
  2. `wait_for_ui_settle(check_ready_fn, min_buffer_ms=50.0, poll_interval_ms=25.0, timeout_ms=2000.0, settle_frames=2)`
     — Event-gated OS settle buffer replacing blind `sleep(2.0)` with rapid consecutive
       readiness polling + short OS-queue floor + hard timeout fallback to VLA/LLM.
  3. `ActionMacroRegistry(db_path='/var/lib/axon-forge/kg/action_macros.sqlite')`
     — Tracks multi-step UI/CLI routines; automatically compiles & promotes any routine
       that succeeds `>= 3` times into a parameterized deterministic macro (`macro_<slug>`)
       that collapses N LLM turns into 1 zero-token execution with per-step settle checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from brain_agency_loop import extract_dom_accessibility_tree, plan_web_action  # noqa: E402

DEFAULT_MACRO_DB = Path("/var/lib/axon-forge/kg/action_macros.sqlite")


# ---------------------------------------------------------------------------
# 1. Hybrid DOM + Live-Desktop VLA Router
# ---------------------------------------------------------------------------

def plan_hybrid_ui_action(
    goal: str,
    *,
    html_dom: str | None = None,
    screenshot_path: str | None = None,
    vla_ground_fn: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Route UI grounding to deterministic DOM A11y first, then VLA pixel motor cortex."""
    if html_dom:
        tree = extract_dom_accessibility_tree(html_dom)
        dom_plan = plan_web_action(goal, tree)
        if dom_plan.get("ok"):
            return {
                "ok": True,
                "backend": "dom_accessibility_tree",
                "action": dom_plan["action"],
                "target_id": dom_plan["target_id"],
                "target_role": dom_plan["target_role"],
                "target_name": dom_plan["target_name"],
                "coords": None,
                "confidence": 1.0,
                "l39_distill_ready": True,
                "wrong_acc": 0,
            }

    if screenshot_path and vla_ground_fn is not None:
        vla = vla_ground_fn(goal, screenshot_path)
        if isinstance(vla, dict) and vla.get("ok"):
            return {
                "ok": True,
                "backend": "vla_pixel_motor_cortex",
                "action": str(vla.get("action") or "click"),
                "target_id": None,
                "target_role": "pixel_region",
                "target_name": goal[:80],
                "coords": (int(vla.get("x", 0)), int(vla.get("y", 0))),
                "confidence": round(float(vla.get("confidence", 0.8)), 4),
                "l39_distill_ready": True,
                "wrong_acc": 0,
            }

    return {
        "ok": False,
        "backend": "none",
        "action": "fallback_llm_planner",
        "reason": "no_dom_match_and_no_vla_grounding",
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 2. Event-Gated OS-Settle Buffer (No Blind Sleeps!)
# ---------------------------------------------------------------------------

def wait_for_ui_settle(
    check_ready_fn: Callable[[], bool],
    *,
    min_buffer_ms: float = 50.0,
    poll_interval_ms: float = 25.0,
    timeout_ms: float = 2000.0,
    settle_frames: int = 2,
) -> dict[str, Any]:
    """Poll readiness until `settle_frames` consecutive True checks after `min_buffer_ms` floor."""
    t0 = time.perf_counter()
    floor_s = max(0.0, float(min_buffer_ms)) / 1000.0
    poll_s = max(0.001, float(poll_interval_ms)) / 1000.0
    timeout_s = max(floor_s + poll_s, float(timeout_ms) / 1000.0)
    need = max(1, int(settle_frames))

    if floor_s > 0.0:
        time.sleep(floor_s)

    consecutive = 0
    polls = 0
    while True:
        polls += 1
        try:
            ready = bool(check_ready_fn())
        except Exception:
            ready = False
        if ready:
            consecutive += 1
            if consecutive >= need:
                return {
                    "ok": True,
                    "settled": True,
                    "fallback_to_vla": False,
                    "polls": polls,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "wrong_acc": 0,
                }
        else:
            consecutive = 0

        if (time.perf_counter() - t0) >= timeout_s:
            return {
                "ok": False,
                "settled": False,
                "fallback_to_vla": True,
                "polls": polls,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "reason": "ui_settle_timeout",
                "wrong_acc": 0,
            }
        time.sleep(poll_s)


# ---------------------------------------------------------------------------
# 3. Auto-Compiled >=3x Action Macro Registry
# ---------------------------------------------------------------------------

def _render_params(obj: Any, params: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        out = obj
        for k, v in params.items():
            out = out.replace("{" + str(k) + "}", str(v))
        return out
    if isinstance(obj, list):
        return [_render_params(x, params) for x in obj]
    if isinstance(obj, dict):
        return {k: _render_params(v, params) for k, v in obj.items()}
    return obj


class ActionMacroRegistry:
    """Thread-safe SQLite registry auto-compiling routines into macros after >= `min_promotions` successes."""

    def __init__(self, db_path: str | Path = DEFAULT_MACRO_DB, min_promotions: int = 3) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_promotions = max(1, int(min_promotions))
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """CREATE TABLE IF NOT EXISTS routines (
                     sig_hash TEXT PRIMARY KEY,
                     signature TEXT NOT NULL,
                     steps_json TEXT NOT NULL,
                     success_count INTEGER NOT NULL DEFAULT 0,
                     fail_count INTEGER NOT NULL DEFAULT 0,
                     macro_name TEXT DEFAULT NULL,
                     turns_saved INTEGER NOT NULL DEFAULT 0,
                     updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                 )"""
            )
            self._conn.commit()

    def record_execution(
        self,
        signature: str,
        steps: list[dict[str, Any]],
        *,
        success: bool = True,
    ) -> dict[str, Any]:
        sig = (signature or "").strip()
        if not sig or not steps:
            raise ValueError("signature and non-empty steps required")
        sh = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
        slug = re.sub(r"[^a-z0-9]+", "_", sig.lower()).strip("_")[:32] or sh
        candidate_macro = f"macro_{slug}"

        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT success_count, fail_count, macro_name FROM routines WHERE sig_hash = ?",
                (sh,),
            ).fetchone()
            if row is None:
                sc = 1 if success else 0
                fc = 0 if success else 1
                mname = candidate_macro if sc >= self.min_promotions else None
                cur.execute(
                    "INSERT INTO routines (sig_hash, signature, steps_json, success_count, fail_count, macro_name) VALUES (?,?,?,?,?,?)",
                    (sh, sig, json.dumps(steps), sc, fc, mname),
                )
                promoted_now = mname is not None
            else:
                sc = int(row[0]) + (1 if success else 0)
                fc = int(row[1]) + (0 if success else 1)
                prev_macro = row[2]
                mname = prev_macro or (candidate_macro if sc >= self.min_promotions else None)
                promoted_now = (prev_macro is None) and (mname is not None)
                cur.execute(
                    "UPDATE routines SET steps_json=?, success_count=?, fail_count=?, macro_name=?, updated_at=datetime('now') WHERE sig_hash=?",
                    (json.dumps(steps), sc, fc, mname, sh),
                )
            self._conn.commit()

        return {
            "ok": True,
            "signature": sig,
            "success_count": sc,
            "compiled_macro": mname,
            "promoted_now": promoted_now,
            "wrong_acc": 0,
        }

    def execute_macro(
        self,
        macro_name: str,
        step_executor_fn: Callable[[dict[str, Any]], bool],
        *,
        settle_fn: Callable[[], bool] | None = None,
        params: dict[str, Any] | None = None,
        min_buffer_ms: float = 10.0,
        timeout_ms: float = 1000.0,
    ) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT sig_hash, steps_json FROM routines WHERE macro_name = ?",
                (macro_name,),
            ).fetchone()
        if row is None:
            return {"ok": False, "error": f"macro_not_found:{macro_name}", "fallback_to_llm": True, "wrong_acc": 0}

        sig_hash, steps_raw = row
        steps = json.loads(steps_raw)
        rendered = _render_params(steps, params or {})
        t0 = time.perf_counter()

        for idx, step in enumerate(rendered):
            ok_step = False
            try:
                ok_step = bool(step_executor_fn(step))
            except Exception as exc:
                return {
                    "ok": False,
                    "macro_name": macro_name,
                    "failed_step": idx,
                    "error": f"step_exception:{exc}",
                    "fallback_to_llm": True,
                    "wrong_acc": 0,
                }
            if not ok_step:
                return {
                    "ok": False,
                    "macro_name": macro_name,
                    "failed_step": idx,
                    "error": "step_returned_false",
                    "fallback_to_llm": True,
                    "wrong_acc": 0,
                }
            if settle_fn is not None:
                st = wait_for_ui_settle(
                    settle_fn,
                    min_buffer_ms=min_buffer_ms,
                    poll_interval_ms=min(25.0, max(5.0, min_buffer_ms)),
                    timeout_ms=timeout_ms,
                    settle_frames=1,
                )
                if not st["settled"]:
                    return {
                        "ok": False,
                        "macro_name": macro_name,
                        "failed_step": idx,
                        "error": "post_step_ui_settle_timeout",
                        "fallback_to_llm": True,
                        "wrong_acc": 0,
                    }

        turns_saved = len(rendered)
        with self._lock:
            self._conn.execute(
                "UPDATE routines SET turns_saved = turns_saved + ?, updated_at=datetime('now') WHERE sig_hash = ?",
                (turns_saved, sig_hash),
            )
            self._conn.commit()

        return {
            "ok": True,
            "macro_name": macro_name,
            "steps_executed": turns_saved,
            "llm_turns_saved": turns_saved,
            "fallback_to_llm": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "wrong_acc": 0,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            total = cur.execute("SELECT COUNT(*) FROM routines").fetchone()[0]
            compiled = cur.execute("SELECT COUNT(*) FROM routines WHERE macro_name IS NOT NULL").fetchone()[0]
            saved = cur.execute("SELECT COALESCE(SUM(turns_saved), 0) FROM routines").fetchone()[0]
        return {
            "observed_routines": total,
            "compiled_macros": compiled,
            "total_llm_turns_saved": saved,
            "wrong_acc": 0,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def run_self_test() -> dict[str, Any]:
    # 1. Hybrid DOM hit (skips VLA) vs VLA pixel fallback
    html = '<html><body><button aria-label="Deploy Service">Deploy</button></body></html>'
    vla_called = {"n": 0}

    def _mock_vla(goal: str, img: str) -> dict[str, Any]:
        vla_called["n"] += 1
        return {"ok": True, "action": "click", "x": 640, "y": 420, "confidence": 0.94}

    r_dom = plan_hybrid_ui_action("Click Deploy Service", html_dom=html, screenshot_path="desk.png", vla_ground_fn=_mock_vla)
    assert r_dom["ok"] and r_dom["backend"] == "dom_accessibility_tree" and vla_called["n"] == 0, r_dom

    r_vla = plan_hybrid_ui_action("Click Save Canvas Dialog", html_dom=html, screenshot_path="desk.png", vla_ground_fn=_mock_vla)
    assert r_vla["ok"] and r_vla["backend"] == "vla_pixel_motor_cortex" and r_vla["coords"] == (640, 420) and vla_called["n"] == 1, r_vla

    # 2. Event-gated settle buffer: fast pass + timeout fallback
    polls = {"n": 0}

    def _ready_soon() -> bool:
        polls["n"] += 1
        return polls["n"] >= 2

    s_ok = wait_for_ui_settle(_ready_soon, min_buffer_ms=5.0, poll_interval_ms=5.0, timeout_ms=250.0, settle_frames=2)
    assert s_ok["ok"] and s_ok["settled"] and not s_ok["fallback_to_vla"], s_ok

    s_to = wait_for_ui_settle(lambda: False, min_buffer_ms=5.0, poll_interval_ms=5.0, timeout_ms=30.0, settle_frames=2)
    assert not s_to["ok"] and s_to["fallback_to_vla"], s_to

    # 3. Auto-compiled >=3x ActionMacroRegistry
    with tempfile.TemporaryDirectory(prefix="macro_reg_") as tmp:
        reg = ActionMacroRegistry(Path(tmp) / "macros.sqlite", min_promotions=3)
        try:
            steps = [
                {"action": "open_url", "url": "http://127.0.0.1:18496/{route}"},
                {"action": "click", "target": "Run Eval"},
                {"action": "wait_text", "text": "DONE"},
                {"action": "copy_report", "dest": "{dest}"},
            ]
            r1 = reg.record_execution("open frontier report", steps, success=True)
            r2 = reg.record_execution("open frontier report", steps, success=True)
            r3 = reg.record_execution("open frontier report", steps, success=True)
            assert r1["compiled_macro"] is None and r2["compiled_macro"] is None
            assert r3["compiled_macro"] == "macro_open_frontier_report" and r3["promoted_now"] is True, r3

            executed: list[dict[str, Any]] = []
            ex_ok = reg.execute_macro(
                "macro_open_frontier_report",
                lambda st: (executed.append(st) or True),
                settle_fn=lambda: True,
                params={"route": "cockpit", "dest": "/tmp/out.md"},
                min_buffer_ms=2.0,
            )
            assert ex_ok["ok"] and ex_ok["llm_turns_saved"] == 4 and executed[0]["url"].endswith("/cockpit"), (ex_ok, executed)

            ex_fail = reg.execute_macro(
                "macro_open_frontier_report",
                lambda st: st.get("action") != "wait_text",
                min_buffer_ms=2.0,
            )
            assert not ex_fail["ok"] and ex_fail["failed_step"] == 2 and ex_fail["fallback_to_llm"], ex_fail
            st = reg.stats()
            assert st["compiled_macros"] == 1 and st["total_llm_turns_saved"] == 4, st
        finally:
            reg.close()

    return {
        "ok": True,
        "schema": "axon.action_macro_vla_bridge.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "hybrid_dom_first_and_vla_pixel_fallback",
            "event_gated_os_settle_pass_and_timeout_fallback",
            "auto_compile_3x_macro_execute_and_fail_fallback",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hybrid DOM/VLA Grounding & Auto-Compiled Action Macros")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
