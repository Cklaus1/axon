#!/usr/bin/env python3
"""OmniSurface MiPoint `mp/1` Visual Co-Pilot Protocol Engine (MIT-compatible).

Implements the open `mp/1` wire protocol for OmniSurface's click-through AI Co-Pilot
visual layer (`ring`, `arrow`, `spotlight`, `label`, `guide_step`, `ask_user_to_point`,
and `clear`), supporting both:
  1. Built-in browser/mobile PWA click-through SVG overlay (pushed live via SSE).
  2. Native `mipoint` desktop daemon discovery (`shutil.which("mipoint")`).

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baselines.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import re
import shutil
import threading
import time
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_mipoint_bridge/1"
PROTOCOL = "mp/1"

ALLOWED_MARK_KINDS: frozenset[str] = frozenset({"ring", "arrow", "spotlight", "label", "guide_step"})
ALLOWED_PRESENTATIONS: frozenset[str] = frozenset({"bottom_sheet", "inline"})
ALLOWED_AUTO_ZONES: frozenset[str] = frozenset({"", "canvas", "timeline", "inspector", "control", "fleet"})
ALLOWED_CSS_COLORS: frozenset[str] = frozenset({
    "teal", "cyan", "gold", "yellow", "lime", "white", "orange", "magenta", "red", "blue",
})
HEX_COLOR_RE: re.Pattern[str] = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
ACTION_ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


class MiPointPolicyError(PermissionError):
    """Raised when an mp/1 command references forbidden GPU-1 or frozen baseline tokens."""


def assert_safe_text(text: str, ctx: str = "input") -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MiPointPolicyError(f"Refusing forbidden GPU-1 token {tok!r} in {ctx}")
    for fb in FROZEN_BASELINES:
        if fb in str(text or ""):
            raise MiPointPolicyError(f"Refusing frozen baseline {fb!r} in {ctx}")
    return str(text or "")


def _validate_color(color: Any, default: str = "#5eead4") -> str:
    c = assert_safe_text(str(color or default).strip(), "color")
    if HEX_COLOR_RE.match(c) or c.lower() in ALLOWED_CSS_COLORS:
        return c
    raise ValueError(f"Invalid color {color!r}; expected #rgb, #rrggbb, or allowlisted name")


def _validate_action_cta(raw: Any) -> dict[str, str]:
    """Validate optional action_cta dict: {'label': str[:48], 'intent': str[:180]}."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("action_cta must be a JSON object with label and intent")
    lbl = html.escape(assert_safe_text(str(raw.get("label") or "").strip()[:48], "action_cta.label"), quote=True)
    intent = html.escape(assert_safe_text(str(raw.get("intent") or "").strip()[:180], "action_cta.intent"), quote=True)
    out: dict[str, str] = {}
    if lbl:
        out["label"] = lbl
    if intent:
        out["intent"] = intent
    return out


def _validate_target(target: Any) -> dict[str, Any]:
    if not isinstance(target, dict):
        raise ValueError("target must be a JSON object with action_id or rect")
    out: dict[str, Any] = {}
    if "action_id" in target and target["action_id"] is not None:
        aid = assert_safe_text(str(target["action_id"]).strip(), "action_id")
        if not ACTION_ID_RE.match(aid) or ".." in aid:
            raise ValueError(f"Invalid target.action_id {aid!r}")
        out["action_id"] = aid
    if "rect" in target and target["rect"] is not None:
        r = target["rect"]
        if not (isinstance(r, list) and len(r) == 4 and all(not isinstance(v, bool) and isinstance(v, (int, float)) for v in r)):
            raise ValueError("target.rect must be [x, y, w, h] numbers")
        vals = [int(round(float(v))) for v in r]
        if any(v < 0 or v > 7680 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
            raise ValueError("target.rect out of bounds")
        out["rect"] = vals
    if not out:
        raise ValueError("target must specify action_id or rect")
    if "auto_zone" in target and target["auto_zone"] is not None:
        az = str(target["auto_zone"]).strip()
        if az not in ALLOWED_AUTO_ZONES:
            raise ValueError(f"target.auto_zone {az!r} not in {sorted(ALLOWED_AUTO_ZONES)}")
        out["auto_zone"] = az
    return out


class MiPointEngine:
    """Thread-safe `mp/1` visual overlay state engine with TTL expiry."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rev = 1
        self._marks: dict[str, dict[str, Any]] = {}
        self._ask_point: dict[str, Any] | None = None

    def _prune_locked(self, now: float | None = None) -> None:
        t = time.time() if now is None else now
        expired = [mid for mid, m in self._marks.items() if float(m.get("expires_at", 0.0)) <= t]
        if expired:
            for mid in expired:
                self._marks.pop(mid, None)
            self._rev += 1

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune_locked()
            return {
                "protocol": PROTOCOL,
                "rev": self._rev,
                "marks": [copy.deepcopy(m) for m in self._marks.values()],
                "ask_point": copy.deepcopy(self._ask_point),
            }

    def handle_mp1(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(cmd, dict):
            raise ValueError("mp/1 command must be a JSON object")
        assert_safe_text(json.dumps(cmd, sort_keys=True), "mp1_cmd")
        action = str(cmd.get("action") or "").strip().lower()
        req_id = str(cmd.get("id") or "")[:48]
        session_id = assert_safe_text(str(cmd.get("session_id") or "default").strip()[:48], "session_id")

        if action == "overlay-hello":
            bin_p = shutil.which("mipoint")
            return {
                "ok": True,
                "id": req_id,
                "protocol": PROTOCOL,
                "schema": SCHEMA,
                "capabilities": ["ring", "arrow", "spotlight", "label", "guide_step", "ask_user_to_point", "clear",
                              "bottom_sheet", "auto_reveal", "action_cta", "universal_tap"],
                "native_binary_found": bin_p is not None,
                "native_binary_path": bin_p or "",
            }

        if action == "overlay-state":
            snap = self.get_snapshot()
            return {"ok": True, "id": req_id, **snap}

        if action == "overlay-clear":
            mark_id = str(cmd.get("mark_id") or "").strip()
            only_session = bool(cmd.get("mine", False))
            with self._lock:
                if mark_id:
                    self._marks.pop(mark_id, None)
                elif only_session:
                    for k in [k for k, v in self._marks.items() if v.get("session_id") == session_id]:
                        self._marks.pop(k, None)
                else:
                    self._marks.clear()
                    self._ask_point = None
                self._rev += 1
                rev = self._rev
            return {"ok": True, "id": req_id, "protocol": PROTOCOL, "cleared": True, "rev": rev}

        if action == "overlay-show":
            raw_marks = cmd.get("marks")
            if not isinstance(raw_marks, list) or not raw_marks:
                raise ValueError("overlay-show requires non-empty marks list")
            now = time.time()
            added: list[dict[str, Any]] = []
            with self._lock:
                self._prune_locked(now)
                for rm in raw_marks[:12]:
                    if not isinstance(rm, dict):
                        raise ValueError("each mark must be a JSON object")
                    kind = str(rm.get("kind") or "ring").strip().lower()
                    if kind not in ALLOWED_MARK_KINDS:
                        raise ValueError(f"Unsupported mark kind {kind!r}")
                    target = _validate_target(rm.get("target"))
                    color = _validate_color(rm.get("color"), "#5eead4")
                    label = html.escape(assert_safe_text(str(rm.get("label") or "").strip()[:180], "label"), quote=True)
                    ttl_ms = max(500, min(120_000, int(rm.get("ttl_ms") or 15_000)))
                    presentation = str(rm.get("presentation") or "bottom_sheet").strip().lower()
                    if presentation not in ALLOWED_PRESENTATIONS:
                        raise ValueError(f"presentation {presentation!r} not in {sorted(ALLOWED_PRESENTATIONS)}")
                    action_cta = _validate_action_cta(rm.get("action_cta"))
                    mid = "m_" + hashlib.sha256(f"{kind}:{target}:{time.time_ns()}".encode("utf-8")).hexdigest()[:10]
                    rec: dict[str, Any] = {
                        "id": mid,
                        "kind": kind,
                        "target": target,
                        "color": color,
                        "label": label,
                        "session_id": session_id,
                        "ttl_ms": ttl_ms,
                        "presentation": presentation,
                        "created_at": round(now, 3),
                        "expires_at": round(now + ttl_ms / 1000.0, 3),
                    }
                    if action_cta:
                        rec["action_cta"] = action_cta
                    self._marks[mid] = rec
                    added.append(copy.deepcopy(rec))
                if len(self._marks) > 24:
                    for k in list(self._marks.keys())[:-24]:
                        self._marks.pop(k, None)
                self._rev += 1
                rev = self._rev
            return {"ok": True, "id": req_id, "protocol": PROTOCOL, "rev": rev, "marks": added}

        if action == "overlay-guide-step":
            target = _validate_target(cmd.get("target"))
            instr = html.escape(assert_safe_text(str(cmd.get("instruction") or "Click highlighted item").strip()[:220], "instruction"), quote=True)
            color = _validate_color(cmd.get("color"), "#fde047")
            step_n = max(1, min(20, int(cmd.get("n") or 1)))
            step_of = max(step_n, min(20, int(cmd.get("of") or step_n)))
            ttl_ms = max(2000, min(120_000, int(cmd.get("ttl_ms") or 45_000)))
            presentation = str(cmd.get("presentation") or "bottom_sheet").strip().lower()
            if presentation not in ALLOWED_PRESENTATIONS:
                raise ValueError(f"presentation {presentation!r} not in {sorted(ALLOWED_PRESENTATIONS)}")
            action_cta = _validate_action_cta(cmd.get("action_cta"))
            now = time.time()
            with self._lock:
                self._prune_locked(now)
                for k in [k for k, v in self._marks.items() if v.get("kind") == "guide_step"]:
                    self._marks.pop(k, None)
                mid = "m_guide_" + hashlib.sha256(f"{step_n}:{target}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
                rec: dict[str, Any] = {
                    "id": mid,
                    "kind": "guide_step",
                    "target": target,
                    "color": color,
                    "label": instr,
                    "n": step_n,
                    "of": step_of,
                    "click_to_advance": bool(cmd.get("click", True)),
                    "session_id": session_id,
                    "ttl_ms": ttl_ms,
                    "presentation": presentation,
                    "created_at": round(now, 3),
                    "expires_at": round(now + ttl_ms / 1000.0, 3),
                }
                if action_cta:
                    rec["action_cta"] = action_cta
                self._marks[mid] = rec
                self._rev += 1
                rev = self._rev
            return {"ok": True, "id": req_id, "protocol": PROTOCOL, "rev": rev, "mark": copy.deepcopy(rec)}

        if action == "overlay-ask-point":
            prompt = html.escape(assert_safe_text(str(cmd.get("prompt") or "Tap or click the element you mean").strip()[:200], "prompt"), quote=True)
            now = time.time()
            aid = "ask_" + hashlib.sha256(f"{prompt}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
            with self._lock:
                self._ask_point = {
                    "id": aid,
                    "prompt": prompt,
                    "status": "waiting",
                    "answer": None,
                    "created_at": round(now, 3),
                }
                self._rev += 1
                out = copy.deepcopy(self._ask_point)
                rev = self._rev
            return {"ok": True, "id": req_id, "protocol": PROTOCOL, "rev": rev, "ask_point": out}

        if action == "overlay-answer-point":
            ans_aid = assert_safe_text(str(cmd.get("action_id") or "").strip()[:64], "answer_action_id")
            ans_lbl = html.escape(assert_safe_text(str(cmd.get("label") or "").strip()[:120], "answer_label"), quote=True)
            ans_rect = cmd.get("rect") if isinstance(cmd.get("rect"), list) and len(cmd.get("rect")) == 4 else None
            with self._lock:
                if self._ask_point is None:
                    self._ask_point = {"id": str(cmd.get("request_id") or "ask_direct")[:48], "prompt": "", "status": "answered", "answer": None, "created_at": round(time.time(), 3)}
                self._ask_point["status"] = "answered"
                # Universal tap-anywhere: accept point_xy even when action_id is empty
                ans_point_xy = None
                raw_pxy = cmd.get("point_xy")
                if isinstance(raw_pxy, list) and len(raw_pxy) == 2 and all(
                    not isinstance(v, bool) and isinstance(v, (int, float)) and 0 <= float(v) <= 7680
                    for v in raw_pxy
                ):
                    ans_point_xy = [int(round(float(raw_pxy[0]))), int(round(float(raw_pxy[1])))]
                self._ask_point["answer"] = {"action_id": ans_aid, "label": ans_lbl, "rect": ans_rect, "point_xy": ans_point_xy, "ts": round(time.time(), 3)}
                # Auto-harvest UI-grounding DPO when user points at a different element than highlighted
                active_aids = [str(m.get("target", {}).get("action_id") or "") for m in self._marks.values() if m.get("target", {}).get("action_id")]
                self._rev += 1
                out = copy.deepcopy(self._ask_point)
                rev = self._rev
            if active_aids and ans_aid and ans_aid not in active_aids and not cmd.get("_skip_telemetry"):
                try:
                    import os as _os
                    if _os.environ.get("MI_TELEMETRY", "local").strip().lower() != "off":
                        from mi_telemetry_sdk import get_mi_telemetry_collector  # type: ignore[import-not-found]
                        get_mi_telemetry_collector().ingest({
                            "app": "mipoint",
                            "event": "tap_override",
                            "latency_ms": 0.0,
                            "outcome": "override",
                            "predicted": active_aids[-1],
                            "user_override": ans_aid,
                            "chosen": ans_aid,
                            "rejected": active_aids[-1],
                        })
                except Exception:
                    pass
            return {"ok": True, "id": req_id, "protocol": PROTOCOL, "rev": rev, "ask_point": out}

        raise ValueError(f"Unsupported mp/1 action {action!r}")


_ENGINE_SINGLETON: MiPointEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_mipoint_engine() -> MiPointEngine:
    global _ENGINE_SINGLETON
    with _ENGINE_LOCK:
        if _ENGINE_SINGLETON is None:
            _ENGINE_SINGLETON = MiPointEngine()
        return _ENGINE_SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    eng = MiPointEngine()

    # 1. Hello + show ring/arrow/spotlight + state
    hl = eng.handle_mp1({"id": "1", "action": "overlay-hello"})
    sh = eng.handle_mp1({
        "id": "2",
        "action": "overlay-show",
        "marks": [
            {"kind": "ring", "target": {"action_id": "dock_mirooms"}, "label": "Open MiRooms", "color": "#5eead4", "ttl_ms": 5000},
            {"kind": "arrow", "target": {"rect": [100, 120, 80, 40]}, "label": "Click here", "color": "gold", "ttl_ms": 5000},
            {"kind": "spotlight", "target": {"action_id": "act_cc_toggle"}, "label": "Settings", "ttl_ms": 5000},
        ],
    })
    st = eng.handle_mp1({"id": "3", "action": "overlay-state"})
    checks["hello_show_and_state_ok"] = (
        hl["ok"] and hl["protocol"] == "mp/1"
        and sh["ok"] and len(sh["marks"]) == 3
        and len(st["marks"]) == 3
    )
    if not checks["hello_show_and_state_ok"]:
        wrong_acc += 1

    # 2. Guide step + ask_user_to_point + answer + clear
    gd = eng.handle_mp1({"action": "overlay-guide-step", "target": {"action_id": "act_fleet_menu"}, "instruction": "Tap host menu", "n": 1, "of": 3})
    ak = eng.handle_mp1({"action": "overlay-ask-point", "prompt": "Tap the target control"})
    an = eng.handle_mp1({"action": "overlay-answer-point", "request_id": ak["ask_point"]["id"], "action_id": "dock_files", "label": "Files", "rect": [10, 20, 80, 48]})
    cl = eng.handle_mp1({"action": "overlay-clear"})
    st2 = eng.get_snapshot()
    checks["guide_ask_answer_and_clear_ok"] = (
        gd["ok"] and gd["mark"]["n"] == 1
        and ak["ask_point"]["status"] == "waiting"
        and an["ask_point"]["status"] == "answered" and an["ask_point"]["answer"]["action_id"] == "dock_files"
        and cl["cleared"] and len(st2["marks"]) == 0
    )
    if not checks["guide_ask_answer_and_clear_ok"]:
        wrong_acc += 1

    # 3. TTL expiry + invalid color/action_id + GPU-1 refusal
    eng.handle_mp1({"action": "overlay-show", "marks": [{"kind": "ring", "target": {"action_id": "act_open_files"}, "ttl_ms": 500}]})
    with eng._lock:
        for m in eng._marks.values():
            m["expires_at"] = time.time() - 1.0
    pruned_empty = len(eng.get_snapshot()["marks"]) == 0
    bad_col = bad_aid = g1_ref = False
    try:
        eng.handle_mp1({"action": "overlay-show", "marks": [{"kind": "ring", "target": {"action_id": "act_ok"}, "color": "javascript:alert(1)"}]})
    except ValueError:
        bad_col = True
    try:
        eng.handle_mp1({"action": "overlay-show", "marks": [{"kind": "ring", "target": {"action_id": "../bad"}}]})
    except ValueError:
        bad_aid = True
    try:
        eng.handle_mp1({"action": "overlay-ask-point", "prompt": "restart cere-t4 on cuda:1"})
    except MiPointPolicyError:
        g1_ref = True
    checks["ttl_expiry_validation_and_gpu1_refused"] = pruned_empty and bad_col and bad_aid and g1_ref
    if not checks["ttl_expiry_validation_and_gpu1_refused"]:
        wrong_acc += 1

    # 4. presentation='bottom_sheet', action_cta, auto_zone, point_xy universal tap
    eng2 = MiPointEngine()
    hl2 = eng2.handle_mp1({"action": "overlay-hello"})
    caps_ok = all(c in hl2.get("capabilities", []) for c in ("bottom_sheet", "auto_reveal", "action_cta", "universal_tap"))
    bs = eng2.handle_mp1({
        "action": "overlay-show",
        "marks": [{
            "kind": "ring",
            "target": {"action_id": "dock_files", "auto_zone": "canvas"},
            "label": "Tap Files",
            "ttl_ms": 5000,
            "presentation": "bottom_sheet",
            "action_cta": {"label": "Open Files", "intent": "open file explorer"},
        }],
    })
    bs_mark = bs["marks"][0] if bs.get("marks") else {}
    bs_ok = (
        bs_mark.get("presentation") == "bottom_sheet"
        and bs_mark.get("action_cta", {}).get("label") == "Open Files"
        and bs_mark.get("target", {}).get("auto_zone") == "canvas"
    )
    # auto_zone validation: invalid zone rejected
    bad_az = False
    try:
        eng2.handle_mp1({"action": "overlay-show", "marks": [{"kind": "ring", "target": {"action_id": "x", "auto_zone": "invalid"}, "ttl_ms": 5000}]})
    except ValueError:
        bad_az = True
    # point_xy universal tap (action_id empty)
    ak2 = eng2.handle_mp1({"action": "overlay-ask-point", "prompt": "Tap anywhere"})
    an2 = eng2.handle_mp1({"action": "overlay-answer-point", "request_id": ak2["ask_point"]["id"], "action_id": "", "label": "bg", "point_xy": [200, 400]})
    pxy_ok = an2["ask_point"]["answer"].get("point_xy") == [200, 400]
    # guide_step with presentation and action_cta
    gd2 = eng2.handle_mp1({
        "action": "overlay-guide-step",
        "target": {"action_id": "act_fleet_menu", "auto_zone": "fleet"},
        "instruction": "Step 1",
        "n": 1, "of": 2,
        "presentation": "bottom_sheet",
        "action_cta": {"label": "Fleet", "intent": "open fleet drawer"},
    })
    gd2_ok = (
        gd2["mark"].get("presentation") == "bottom_sheet"
        and gd2["mark"].get("action_cta", {}).get("intent") == "open fleet drawer"
        and gd2["mark"]["target"].get("auto_zone") == "fleet"
    )
    checks["bottom_sheet_action_cta_auto_zone_and_point_xy_ok"] = (
        caps_ok and bs_ok and bad_az and pxy_ok and gd2_ok
    )
    if not checks["bottom_sheet_action_cta_auto_zone_and_point_xy_ok"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface MiPoint mp/1 Protocol Engine")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
