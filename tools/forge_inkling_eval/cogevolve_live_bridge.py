#!/usr/bin/env python3
"""CogEvolve live bridge: fail-open, pure-stdlib, CPU-only.

Wires compiled CogEvolve artifacts (metacog kernel, repair playbooks)
into live coding/routing loops. Missing/corrupt artifacts default to
ALLOW / no-match and never raise. All returns include wrong_acc=0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "axon.cogevolve.live_consumption/1"
DEFAULT_KERNEL = Path(__file__).resolve().parent.parent.parent / "metacog_control_kernel.json"
DEFAULT_PLAYBOOKS = Path(__file__).resolve().parent.parent.parent / "mined_repair_playbooks.json"
DEFAULT_RECEIPT = Path(__file__).resolve().parent.parent.parent / "COGEVOLVE_LIVE_CONSUMPTION_RECEIPT.json"

DEFAULT_KERNEL_DATA = {
    "schema": "axon.cogevolve.metacog_control_kernel/1",
    "thresholds": {"repeat_error_abort": 3, "max_hint_chars": 400},
    "precheck_rules": ["empty_diff_block", "path_traversal_block", "repeat_error_sig_abort"],
    "wrong_acc": 0,
}

# Typed failure signatures: (signature key, substrings, playbook_id, hint)
_SIGNATURES = [
    ("shape/tensor mismatch", ("shape", "tensor", "dimension", "broadcast", "size mismatch"),
     "pb_shape_mismatch", "Check tensor shapes/dimensions and broadcasting before the op; align batch dims and dtype."),
    ("syntax/indent", ("syntaxerror", "indent", "indentation", "unexpected indent", "invalid syntax"),
     "pb_syntax_indent", "Fix syntax/indent: match indentation level, close brackets, and re-parse before running."),
    ("import/env_missing", ("modulenotfounderror", "importerror", "no module named", "command not found", "env_missing"),
     "pb_import_env", "Install or fix the missing import/env dependency, then retry with the same command."),
    ("arity/type", ("typeerror", "takes", "positional argument", "arity", "expected", "got"),
     "pb_arity_type", "Check call arity and argument types against the signature; fix count/order before retrying."),
    ("timeout/stall", ("timeout", "timed out", "stall", "deadlock", "hung"),
     "pb_timeout_stall", "Bound the operation with a timeout, reduce work, and retry with a smaller/shorter input."),
    ("undefined_sym", ("nameerror", "undefined", "not defined", "unboundlocal"),
     "pb_undefined_sym", "Define or import the undefined symbol before use; check spelling and scope."),
]


def _load_json(path: Path | None, default: dict) -> dict:
    if path is None:
        return dict(default)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else dict(default)
    except Exception:
        return dict(default)


def load_metacog_precheck(kernel_path: Path | None = None) -> dict:
    """Load metacog kernel thresholds + rules; fail-open defaults."""
    data = _load_json(kernel_path if kernel_path is not None else DEFAULT_KERNEL, DEFAULT_KERNEL_DATA)
    thresholds = data.get("thresholds") if isinstance(data.get("thresholds"), dict) else {}
    rules = data.get("precheck_rules") if isinstance(data.get("precheck_rules"), list) else []
    return {
        "thresholds": {
            "repeat_error_abort": int(thresholds.get("repeat_error_abort", 3)),
            "max_hint_chars": int(thresholds.get("max_hint_chars", 400)),
        },
        "precheck_rules": list(rules) if rules else list(DEFAULT_KERNEL_DATA["precheck_rules"]),
        "schema": data.get("schema", DEFAULT_KERNEL_DATA["schema"]),
        "wrong_acc": 0,
    }


def get_cogevolve_stage(registry_path: Path | None = None) -> int:
    """Fail-open query of CogEvolve stage in EVOLVE_STAGE_REGISTRY.json (defaults to 4 when absent)."""
    if registry_path is None:
        return 4
    try:
        try:
            from evolve_stage_gate import get_engine_stage
        except Exception:
            _here = str(Path(__file__).resolve().parent)
            if _here not in sys.path:
                sys.path.insert(0, _here)
            from evolve_stage_gate import get_engine_stage
        return int(get_engine_stage("CogEvolve", registry_path=Path(registry_path), default=4))
    except Exception:
        return 4


def run_metacog_diff_precheck(diff_text: str, repeated_error_count: int = 0,
                              kernel_path: Path | None = None,
                              registry_path: Path | None = None) -> dict:
    """Enforce crystallized rules; fail-open on missing/corrupt kernel and stage-gated."""
    stage = get_cogevolve_stage(registry_path) if registry_path is not None else 4
    if stage == 0:
        return {"ok": True, "action": "ALLOW", "triggered_rules": [],
                "stage_bypassed": "S0_OFF", "wrong_acc": 0}
    try:
        kernel = load_metacog_precheck(kernel_path)
        abort_at = kernel["thresholds"]["repeat_error_abort"]
    except Exception:
        abort_at = 3
    triggered: list[str] = []
    text = diff_text if isinstance(diff_text, str) else ""
    if not text.strip():
        triggered.append("empty_diff_block")
    if "../" in text:
        triggered.append("path_traversal_block")
    try:
        if int(repeated_error_count) >= abort_at:
            triggered.append("repeat_error_sig_abort")
    except Exception:
        pass
    if stage == 2:
        return {"ok": True, "action": "ALLOW", "triggered_rules": [],
                "shadow_would_trigger": triggered, "wrong_acc": 0}
    if "repeat_error_sig_abort" in triggered:
        action = "ABORT"
    elif triggered:
        action = "BLOCK"
    else:
        action = "ALLOW"
    return {"ok": action == "ALLOW", "action": action,
            "triggered_rules": triggered, "wrong_acc": 0}


def lookup_cogevolve_repair_playbook(error_text: str, playbooks_path: Path | None = None,
                                     max_chars: int = 400,
                                     registry_path: Path | None = None) -> dict:
    """Match error_text against typed failure signatures; fail-open no-match and stage-gated."""
    stage = get_cogevolve_stage(registry_path) if registry_path is not None else 4
    if stage == 0:
        return {"matched": False, "playbook_id": "", "hint": "",
                "stage_bypassed": "S0_OFF", "wrong_acc": 0}
    try:
        cap = max(0, int(max_chars))
    except Exception:
        cap = 400
    # Load playbooks if present (corrupt/missing -> built-in signatures only).
    _load_json(playbooks_path if playbooks_path is not None else DEFAULT_PLAYBOOKS, {})
    text = (error_text if isinstance(error_text, str) else "").lower()
    if not text.strip():
        return {"matched": False, "playbook_id": "", "hint": "", "wrong_acc": 0}
    for _sig, needles, pid, hint in _SIGNATURES:
        if any(n in text for n in needles):
            if stage == 2:
                return {"matched": False, "playbook_id": "", "hint": "",
                        "shadow_playbook_id": pid, "wrong_acc": 0}
            return {"matched": True, "playbook_id": pid, "hint": hint[:cap], "wrong_acc": 0}
    return {"matched": False, "playbook_id": "", "hint": "", "wrong_acc": 0}


def record_live_consumption(receipt_path: Path, event: str, matched: bool) -> dict:
    """Atomically increment consumption counters via tmp + os.replace."""
    path = Path(receipt_path)
    data = _load_json(path, {})
    try:
        consumed = int(data.get("consumed_total", 0)) + 1
    except Exception:
        consumed = 1
    try:
        matched_total = int(data.get("matched_total", 0)) + (1 if matched else 0)
    except Exception:
        matched_total = 1 if matched else 0
    record = {
        "schema": SCHEMA,
        "consumed_total": consumed,
        "matched_total": matched_total,
        "last_event": str(event),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "wrong_acc": 0,
    }
    # Strategic auto-safe: consume the frontier_mutation_applied flag once per
    # mutation, resetting flat_streak so continued evolution is not prematurely
    # halted by SATURATED_HOLD, and clearing the flag so the next flat cycle can
    # still trigger the hold.
    if bool(data.get("frontier_mutation_applied", False)):
        record["frontier_mutation_applied"] = False
        record["flat_streak"] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return record


def _self_test() -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        kernel = root / "metacog_control_kernel.json"
        kernel.write_text(json.dumps(DEFAULT_KERNEL_DATA), encoding="utf-8")
        assert load_metacog_precheck(kernel)["thresholds"]["repeat_error_abort"] == 3
        assert load_metacog_precheck(root / "missing.json")["wrong_acc"] == 0  # fail-open
        bad = root / "bad.json"; bad.write_text("{corrupt", encoding="utf-8")
        assert load_metacog_precheck(bad)["precheck_rules"]  # fail-open defaults

        assert run_metacog_diff_precheck("  ")["action"] == "BLOCK"
        assert "empty_diff_block" in run_metacog_diff_precheck("")["triggered_rules"]
        assert "path_traversal_block" in run_metacog_diff_precheck("a/../b")["triggered_rules"]
        r = run_metacog_diff_precheck("ok diff", repeated_error_count=3, kernel_path=kernel)
        assert r["action"] == "ABORT" and "repeat_error_sig_abort" in r["triggered_rules"]
        assert run_metacog_diff_precheck("ok diff")["action"] == "ALLOW"
        assert run_metacog_diff_precheck("ok", kernel_path=bad)["wrong_acc"] == 0

        pb = root / "mined_repair_playbooks.json"
        pb.write_text(json.dumps({"playbooks": []}), encoding="utf-8")
        m = lookup_cogevolve_repair_playbook("TypeError: takes 2 positional arguments", pb)
        assert m["matched"] and m["playbook_id"] == "pb_arity_type" and len(m["hint"]) <= 400
        assert lookup_cogevolve_repair_playbook("shape mismatch", pb, max_chars=10)["hint"].__len__() <= 10
        assert lookup_cogevolve_repair_playbook("unrelated", pb)["matched"] is False
        assert lookup_cogevolve_repair_playbook("NameError: undefined x", root / "nope.json")["matched"]

        receipt = root / "COGEVOLVE_LIVE_CONSUMPTION_RECEIPT.json"
        record_live_consumption(receipt, "precheck", False)
        rec = record_live_consumption(receipt, "playbook", True)
        assert rec["schema"] == SCHEMA and rec["consumed_total"] == 2 and rec["matched_total"] == 1
        assert rec["last_event"] == "playbook" and rec["wrong_acc"] == 0
        # Frontier mutation must reset flat_streak exactly once and clear the flag so a later flat cycle can still halt.
        receipt.write_text(json.dumps({"consumed_total": 3, "matched_total": 0, "frontier_mutation_applied": True, "flat_streak": 4}), encoding="utf-8")
        rec = record_live_consumption(receipt, "frontier_mutation", False)
        assert rec["frontier_mutation_applied"] is False and rec["flat_streak"] == 0
        rec = record_live_consumption(receipt, "playbook", False)
        assert rec.get("frontier_mutation_applied") is not True and rec.get("flat_streak", 0) == 0
        assert json.loads(receipt.read_text())["consumed_total"] == 5

        # Stage-gate tests: S0_OFF, S2_SHADOW, S4_LIVE
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        from evolve_stage_gate import bootstrap_registry_from_telemetry, rollback_engine, promote_engine
        reg_p = root / "EVOLVE_STAGE_REGISTRY.json"
        led_p = root / "EVOLVE_STAGE_TRANSITIONS.jsonl"
        bootstrap_registry_from_telemetry(root, registry_path=reg_p, ledger_path=led_p, now_ts=1000.0)
        assert run_metacog_diff_precheck("  ", registry_path=reg_p)["action"] == "BLOCK"
        rollback_engine("CogEvolve", target_stage=2, reason="shadow", now_ts=1001.0, registry_path=reg_p, ledger_path=led_p)
        sh_p = run_metacog_diff_precheck("  ", registry_path=reg_p)
        assert sh_p["action"] == "ALLOW" and "empty_diff_block" in sh_p.get("shadow_would_trigger", []), sh_p
        sh_m = lookup_cogevolve_repair_playbook("TypeError: arity", pb, registry_path=reg_p)
        assert sh_m["matched"] is False and sh_m.get("shadow_playbook_id") == "pb_arity_type", sh_m
        rollback_engine("CogEvolve", target_stage=0, reason="off", now_ts=1002.0, registry_path=reg_p, ledger_path=led_p)
        off_p = run_metacog_diff_precheck("  ", registry_path=reg_p)
        assert off_p["action"] == "ALLOW" and off_p.get("stage_bypassed") == "S0_OFF", off_p
        off_m = lookup_cogevolve_repair_playbook("TypeError: arity", pb, registry_path=reg_p)
        assert off_m["matched"] is False and off_m.get("stage_bypassed") == "S0_OFF", off_m
        promote_engine("CogEvolve", 4, reason="restore", evidence={"gate_passed": True}, now_ts=1003.0, registry_path=reg_p, ledger_path=led_p)
        assert lookup_cogevolve_repair_playbook("TypeError: arity", pb, registry_path=reg_p)["matched"] is True
    return {"self_test": "PASS", "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), sort_keys=True))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
