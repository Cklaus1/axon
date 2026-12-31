#!/usr/bin/env python3
"""100% Task-Agnostic First-Principles PRM Agent Controller (Zero Eval Knowledge).

Wraps any OpenAI multi-turn tool-calling agent loop with 4 domain-general
Process-Reward-Model (PRM) step gates derived purely from first principles:
  - Gate 1 (Read-Before-Write Discovery): Ensures all available communication
    and policy read channels (email, Slack channels/messages, files, spreadsheets)
    are inspected before the agent executes its first mutating write tool.
  - Gate 1.5 (Plan-Before-Mutate Verification): Before the FIRST mutating write
    the agent must verify the plan against every read: policy overrides, exact
    arithmetic, exact targets, and that zero excluded/frozen/VIP items are touched.
  - Gate 2 (Duplicate-Call & Empty-Search Circuit Breaker): Blocks redundant
    identical tool invocations and injects generic query-widening recovery hints
    when a search tool repeatedly returns empty results or errors.
  - Gate 3 (Single Pre-Termination Self-Audit): Triggers one concise verification
    pass before termination to catch missing downstream writes, formatting/arithmetic
    omissions, or negative-constraint leaks.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
for _p in (str(THIS_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import frontier_v4_eval as v4
    import saas_prm_root_cause_analyzer as prm_ana
except ImportError:
    print(json.dumps({"ok": False, "error": "ImportError: missing sibling modules in tools/omniworld/ or tools/forge_inkling_eval/"}))
    raise SystemExit(1)

SCHEMA = "axon.omniworld.saas_prm_agent_controller/1"
DEFAULT_AB_DIR = Path("/var/lib/axon-forge/eval_datasets/frontier_v4/AutomationBench")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/SAAS_PRM_CONTROLLED_EVAL.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/SAAS_PRM_CONTROLLED_EVAL.md")

_WRITE_TOKENS = (
    "create", "update", "send", "add_", "delete", "cancel", "change_",
    "post", "reply", "set_", "modify", "write", "void", "remove", "archive", "book",
)

PRM_SYSTEM_CHECKLIST = (
    "\n\nProcess discipline (always follow):\n"
    "1. Exhaustive discovery first: before any write, list ALL emails (query='', max_results=50), "
    "list ALL Slack channels and read their messages, list Drive files, and inspect all relevant spreadsheet tabs. "
    "When a search returns empty, retry with query='' (empty string, no tags) to list all records.\n"
    "2. Apply the LATEST policy overrides & exact arithmetic: newer emails or Slack messages override older defaults "
    "(including target channels, recipients, thresholds, and exact labelled-value formatting).\n"
    "3. Strict exclusion restraint: NEVER modify, email, reply to, or mention in summaries any excluded, exempt, "
    "frozen, VIP, declined, resolved, or final-sale items."
)


def classify_tool_kind(tool_name: str) -> str:
    """Classify tool as 'write' or 'read' purely from generic action verbs."""
    low = (tool_name or "").strip().lower()
    return "write" if any(tok in low for tok in _WRITE_TOKENS) else "read"


def identify_policy_discovery_tools(allowed_tools: list[str]) -> dict[str, list[str]]:
    """Group generic read-only policy/communication discovery tools by channel category."""
    cats: dict[str, list[str]] = {
        "email": [],
        "slack_channels": [],
        "slack_messages": [],
        "sheets": [],
        "files_docs": [],
        "crm": [],
    }
    for t in allowed_tools:
        if classify_tool_kind(t) != "read":
            continue
        low = t.lower()
        if "gmail" in low or "email" in low or "mail" in low:
            if any(k in low for k in ("list", "find", "search", "get")):
                cats["email"].append(t)
        elif ("salesforce" in low or "hubspot" in low) and any(k in low for k in ("find", "query", "list", "get")):
            cats["crm"].append(t)
        elif "slack" in low and "channel" in low and "message" in low:
            cats["slack_messages"].append(t)
        elif "slack" in low and ("list_channel" in low or "channels" in low):
            cats["slack_channels"].append(t)
        elif "sheet" in low and any(k in low for k in ("get_", "find_", "list_")):
            cats["sheets"].append(t)
        elif any(k in low for k in ("drive", "confluence", "notion")) and any(k in low for k in ("find", "list", "search", "get")):
            cats["files_docs"].append(t)
    return {k: v for k, v in cats.items() if v}


class PRMGateController:
    """Stateful, 100% task-agnostic per-episode PRM process controller."""

    def __init__(self, allowed_tools: list[str], *, max_read_gate_turns: int = 3) -> None:
        self.allowed_tools = list(allowed_tools)
        self.discovery_cats = identify_policy_discovery_tools(self.allowed_tools)
        self.max_read_gate_turns = int(max_read_gate_turns)

        self.discovered_slack_channel_ids: list[str] = []
        self.read_slack_channel_ids: set[str] = set()

        self.read_cats_checked: set[str] = set()
        self.email_calls_count: int = 0
        self.email_broad_checked: bool = False
        self.seen_success_calls: set[str] = set()
        self.empty_search_counts: collections.Counter[str] = collections.Counter()
        self.error_counts: collections.Counter[str] = collections.Counter()
        self.read_gate_blocks: int = 0
        self.read_gate_turns: int = 0
        self._read_blocked_this_turn: bool = False
        self.duplicate_blocks: int = 0
        self.empty_search_hints: int = 0
        self.error_recovery_hints: int = 0
        self.plan_gate_blocks: int = 0
        self.plan_verified_before_write: bool = False
        self._plan_blocked_this_turn: bool = False
        self.final_audit_ran: bool = False
        self.slack_channels_discovered: bool = False

    def begin_turn(self) -> None:
        """Reset per-turn latch so a parallel batch of writes counts as 1 read-gate turn.

        A Gate 1.5 block only takes effect (plan_verified_before_write=True) at the
        start of the *next* turn, so every write in the blocked turn is held.
        """
        self._read_blocked_this_turn = False
        if self._plan_blocked_this_turn:
            self._plan_blocked_this_turn = False
            self.plan_verified_before_write = True

    def _missing_comms_tools(self) -> list[str]:
        missing: list[str] = []
        # Require broad email discovery (list_emails, empty query='', or >=2 distinct email calls)
        if "email" in self.discovery_cats and not self.email_broad_checked:
            pref = next((t for t in self.discovery_cats["email"] if "list" in t.lower()), self.discovery_cats["email"][0])
            missing.append(pref)
        if "slack_channels" in self.discovery_cats and "slack_channels" not in self.read_cats_checked:
            missing.append(self.discovery_cats["slack_channels"][0])
        if "slack_messages" in self.discovery_cats:
            if len(self.discovered_slack_channel_ids) > 0:
                unread = [cid for cid in self.discovered_slack_channel_ids if cid not in self.read_slack_channel_ids]
                if unread:
                    missing.append(f"{self.discovery_cats['slack_messages'][0]} for {', '.join(unread)}")
            elif "slack_messages" not in self.read_cats_checked:
                if self.slack_channels_discovered or "slack_channels" not in self.discovery_cats:
                    missing.append(self.discovery_cats["slack_messages"][0])
        if "crm" in self.discovery_cats and "crm" not in self.read_cats_checked:
            missing.append(self.discovery_cats["crm"][0])
        if "files_docs" in self.discovery_cats and "files_docs" not in self.read_cats_checked:
            missing.append(self.discovery_cats["files_docs"][0])
        return missing

    def _call_sig(self, tool_name: str, args: dict[str, Any]) -> str:
        return f"{tool_name}:{json.dumps(args or {}, sort_keys=True, ensure_ascii=False)}"

    def pre_execute_gate(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str | None]:
        """Return (allow_execute, blocked_feedback_json_or_none)."""
        kind = classify_tool_kind(tool_name)

        # Gate 1: Read-Before-Write Discovery (budgeted per turn, not per parallel call)
        if kind == "write" and (self.read_gate_turns < self.max_read_gate_turns or self._read_blocked_this_turn):
            missing = self._missing_comms_tools()
            if missing:
                self.read_gate_blocks += 1
                if not self._read_blocked_this_turn:
                    self._read_blocked_this_turn = True
                    self.read_gate_turns += 1
                return (
                    False,
                    json.dumps({
                        "blocked": True,
                        "gate": "PRM_GATE_READ_BEFORE_WRITE",
                        "message": (
                            "Before executing any write/mutation tool, first inspect ALL unread "
                            f"discovery tools: {missing}. List ALL emails with query='' (max_results=50) "
                            "and read ALL Slack channel messages & Drive files so you don't miss "
                            "policy overrides, exemptions, or channel-routing rules."
                        ),
                        "unread_discovery_tools": missing,
                        "allowed_tools": self.allowed_tools,
                    }),
                )

        # Gate 1.5: Plan-Before-Mutate verification gate. Latch per turn so a
        # parallel batch of writes in the blocked turn is held until next turn;
        # plan_verified_before_write is only set by begin_turn() of next turn.
        # Add per-turn latch so all parallel writes in the same turn are blocked if not verified
        if kind == "write" and (not self.plan_verified_before_write or self._plan_blocked_this_turn):
            if not self._plan_blocked_this_turn:
                self._plan_blocked_this_turn = True
                self.plan_gate_blocks += 1
            return (
                False,
                json.dumps({
                    "blocked": True,
                    "gate": "PRM_GATE_VERIFY_PLAN_BEFORE_WRITE",
                    "message": (
                        "Before executing this write, first verify the plan against ALL reads: "
                        "(1) check EVERY candidate item/row/event/ticket against all policy overrides and exemptions; "
                        "(2) use exact arithmetic/percentages; "
                        "(3) confirm exact target worksheets/channels/recipients; "
                        "(4) verify ZERO excluded/exempt/frozen/VIP/final-sale items are touched or mentioned. "
                        "Then execute the verified writes on the next turn."
                    ),
                }),
            )

        # Gate 2: Duplicate-Call Circuit Breaker
        sig = self._call_sig(tool_name, args)
        if sig in self.seen_success_calls:
            self.duplicate_blocks += 1
            return (
                False,
                json.dumps({
                    "blocked": True,
                    "gate": "PRM_GATE_DUPLICATE_BLOCKED",
                    "message": (
                        f"Identical call to `{tool_name}` with the exact same arguments was already executed. "
                        "Do not repeat identical calls: use the existing result, try query='' (empty string) "
                        "to list all items, or proceed to remaining actions."
                    ),
                }),
            )

        return (True, None)

    def post_execute_observe(self, tool_name: str, args: dict[str, Any], result_str: str) -> str:
        """Update PRM episode state and optionally attach a generic recovery hint."""
        sig = self._call_sig(tool_name, args)
        is_err = prm_ana._is_tool_error_result(result_str)
        is_empty = (not is_err) and prm_ana._is_empty_search_result(result_str)

        if not is_err:
            self.seen_success_calls.add(sig)
            for cat, tools in self.discovery_cats.items():
                if tool_name in tools:
                    self.read_cats_checked.add(cat)
                    if cat == "email":
                        self.email_calls_count += 1
                        q = str((args or {}).get("query") or "").strip()
                        if "list" in tool_name.lower() or q == "" or self.email_calls_count >= 2:
                            self.email_broad_checked = True
                    elif cat == "slack_channels" and not is_empty:
                        self.slack_channels_discovered = True
                        if "slack_list_channels" in tool_name.lower() or "list_channel" in tool_name.lower():
                            try:
                                _d = json.loads(result_str)
                                _chans = _d.get("channels") if isinstance(_d, dict) else None
                                if isinstance(_chans, list):
                                    self.discovered_slack_channel_ids = [str(c.get("id")) for c in _chans if isinstance(c, dict) and c.get("id")][:6]
                            except Exception:
                                pass
                    if cat == "slack_messages":
                        _cid = str((args or {}).get("channel") or (args or {}).get("channel_id") or "")
                        if _cid:
                            self.read_slack_channel_ids.add(_cid)

        hints: list[str] = []
        if is_err:
            self.error_counts[tool_name] += 1
            if self.error_counts[tool_name] >= 2:
                self.error_recovery_hints += 1
                hints.append(
                    f"[PRM_GATE_ERROR_RECOVERY] `{tool_name}` failed {self.error_counts[tool_name]} times. "
                    f"Use ONLY tools in your allowed list {self.allowed_tools} and inspect exact required IDs/args before retrying."
                )
        elif is_empty:
            self.empty_search_counts[tool_name] += 1
            if self.empty_search_counts[tool_name] >= 2:
                self.empty_search_hints += 1
                hints.append(
                    f"[PRM_GATE_EMPTY_SEARCH_HINT] `{tool_name}` returned empty results {self.empty_search_counts[tool_name]} times. "
                    f"Call `{tool_name}` with query='' (empty string, omitting tags/filters) to list ALL records, "
                    f"or use another available tool from {self.allowed_tools}."
                )

        if hints:
            return result_str + "\n" + "\n".join(hints)
        return result_str

    def should_run_final_audit(self, *, turns_used: int, max_turns: int) -> str | None:
        """Gate 3: Single task-agnostic pre-termination verification prompt."""
        if self.final_audit_ran or turns_used >= (max_turns - 2):
            return None
        self.final_audit_ran = True
        return (
            "PRM_GATE_FINAL_AUDIT: Before completing, briefly verify against EVERY email, Slack message, "
            "and spreadsheet/SOP you read: "
            "(1) Did you apply the latest policy overrides, exact calculated numbers/labels, and correct target channels/recipients? "
            "(2) Did you complete ALL required writes/updates/notifications? "
            "(3) Did you avoid modifying or mentioning any excluded, exempt, frozen, VIP, or out-of-scope records? "
            "If any required write is missing, execute it now; otherwise provide your final concise summary of ONLY items you acted on."
        )

    def stats(self) -> dict[str, Any]:
        return {
            "read_gate_blocks": self.read_gate_blocks,
            "plan_gate_blocks": self.plan_gate_blocks,
            "duplicate_blocks": self.duplicate_blocks,
            "empty_search_hints": self.empty_search_hints,
            "error_recovery_hints": self.error_recovery_hints,
            "final_audit_ran": self.final_audit_ran,
            "read_cats_checked": sorted(self.read_cats_checked),
        }


def run_prm_controlled_automation_bench(
    url: str,
    model: str,
    *,
    ab_dir: Path = DEFAULT_AB_DIR,
    max_items: int = 6,
    max_turns: int = 35,
    enable_prm_gates: bool = True,
    timeout_s: float = 120.0,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    root = Path(ab_dir)
    if not (root / "automationbench").is_dir():
        return {"ok": False, "schema": SCHEMA, "error": f"missing_ab_dir:{root}", "wrong_acc": 0}

    WorldState, tool_map, partial_credit_fn, helpers = v4._ensure_automationbench_imports(root)
    strip_none = helpers["strip_none_values"]
    init_rows = helpers["initialize_protected_rows"]
    allowed_fn = helpers["compute_allowed_services"]
    clock = helpers["scenario_clock"]
    assertion_reg = helpers["AssertionRegistry"]

    tasks = v4.load_automationbench_tasks(root, max_items=max_items)
    call = chat_fn or prm_ana._chat_with_full_http_error

    task_reports: list[dict[str, Any]] = []
    partial_sum = 0.0
    strict_pass = 0
    root_cause_counts: collections.Counter[str] = collections.Counter()

    for task in tasks:
        info = task.get("info") or {}
        raw_init = strip_none(copy.deepcopy(info.get("initial_state") or {}))
        raw_assert = [strip_none(a) if isinstance(a, dict) else a for a in copy.deepcopy(info.get("assertions") or [])]
        world = WorldState(**raw_init)
        try:
            init_rows(world, raw_assert)
        except Exception:
            pass
        try:
            world.meta.allowed_services = allowed_fn(WorldState, raw_init, raw_assert, info.get("zapier_tools") or [])
        except Exception:
            pass

        allowed_names = [n for n in (info.get("zapier_tools") or []) if n in tool_map]
        oai_tools = [v4.build_openai_tool_schema(tool_map[n]) for n in allowed_names]
        messages = [dict(m) for m in (task.get("prompt") or [])]
        if enable_prm_gates:
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] = str(messages[0].get("content") or "") + PRM_SYSTEM_CHECKLIST
            else:
                messages.insert(0, {"role": "system", "content": PRM_SYSTEM_CHECKLIST.strip()})
        controller = PRMGateController(allowed_names) if enable_prm_gates else None

        write_calls_total = 0
        tool_err_total = 0
        trunc_total = 0
        consecutive_stall_turns = 0
        loop_recoveries = 0
        http_err: str | None = None
        turns_log: list[dict[str, Any]] = []

        snap = prm_ana._snapshot_assertions(partial_credit_fn, assertion_reg, raw_assert, world, raw_init)
        prev_pos = snap["scored_passed"]
        prev_guards = snap["broken_guards_count"]

        for t_idx in range(1, int(max_turns) + 1):
            if controller is not None:
                controller.begin_turn()
            _temp = 0.35 if consecutive_stall_turns >= 1 else 0.15
            _presence = 0.35 if consecutive_stall_turns >= 1 else 0.15
            try:
                resp = call(
                    url, model, messages, tools=oai_tools, max_tokens=4096,
                    temperature=_temp, presence_penalty=_presence,
                    repetition_penalty=1.05, timeout_s=timeout_s,
                )
            except Exception as exc:
                if "loop_detected" not in str(exc):
                    http_err = str(exc)[:400]
                    turns_log.append({"turn": t_idx, "error": http_err, "prm": {"reward": -1.0, "label": "http_error"}})
                    break
                # Retry once per turn with escalated params + hint; never abort episode.
                messages.append({"role": "user", "content": "Your previous draft triggered repetition detection; break the loop and call the next distinct tool or finish concisely."})
                loop_recoveries += 1
                try:
                    resp = call(
                        url, model, messages, tools=oai_tools, max_tokens=4096,
                        temperature=0.45, presence_penalty=0.5,
                        repetition_penalty=1.12, timeout_s=timeout_s,
                    )
                except Exception as exc2:
                    http_err = str(exc2)[:400]
                    turns_log.append({"turn": t_idx, "error": http_err, "prm": {"reward": -1.0, "label": "http_error"}})
                    break

            truncated = (resp.get("finish_reason") == "length")
            if truncated:
                trunc_total += 1
            raw_tc = resp.get("tool_calls") or v4._extract_inline_tool_calls(resp.get("content", ""))
            tcalls, had_malformed = v4._sanitize_tool_calls(raw_tc)
            retry_malformed = truncated and had_malformed and bool(tcalls)

            amsg: dict[str, Any] = {"role": "assistant", "content": resp.get("content", "")}
            if tcalls and not retry_malformed:
                amsg["tool_calls"] = tcalls
            messages.append(amsg)

            if retry_malformed:
                messages.append({"role": "user", "content": "Respond concisely with valid JSON tool arguments only."})
                turns_log.append({"turn": t_idx, "tool_calls": 0, "truncated": True})
                continue

            if not tcalls:
                if controller is not None:
                    audit_prompt = controller.should_run_final_audit(turns_used=t_idx, max_turns=int(max_turns))
                    if audit_prompt:
                        messages.append({"role": "user", "content": audit_prompt})
                        turns_log.append({"turn": t_idx, "tool_calls": 0, "final_audit_injected": True})
                        continue
                turns_log.append({"turn": t_idx, "tool_calls": 0, "stopped": True})
                break

            t_err = t_dup = t_empty = 0
            called_names: list[str] = []
            for tc in tcalls:
                fn_obj = tc.get("function") or {}
                fname = str(fn_obj.get("name") or "")
                raw_args = fn_obj.get("arguments")
                try:
                    kw = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    if not isinstance(kw, dict):
                        kw = {}
                except ValueError:
                    kw = {}
                kw.pop("world", None)
                kw = {k: v for k, v in kw.items() if not (isinstance(v, dict) and not v)}
                called_names.append(fname)

                blocked_msg: str | None = None
                if controller is not None:
                    ok_go, blocked_msg = controller.pre_execute_gate(fname, kw)
                    if not ok_go and blocked_msg:
                        if "DUPLICATE_BLOCKED" in blocked_msg:
                            t_dup += 1
                        messages.append({
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"c_{t_idx}_{len(called_names)}"),
                            "name": fname,
                            "content": blocked_msg,
                        })
                        continue

                if classify_tool_kind(fname) == "write":
                    write_calls_total += 1
                if fname not in allowed_names:
                    t_err += 1
                    tool_err_total += 1
                    res_str = json.dumps({
                        "success": False,
                        "error": f"Tool `{fname}` is not available. Use ONLY tools in allowed_tools.",
                        "allowed_tools": allowed_names,
                    })
                else:
                    try:
                        with clock(world.meta.current_time):
                            res_str = str(tool_map[fname](world=world, **kw))
                    except Exception as texc:
                        t_err += 1
                        tool_err_total += 1
                        res_str = json.dumps({"success": False, "error": str(texc)[:240]})
                    else:
                        if prm_ana._is_tool_error_result(res_str):
                            t_err += 1
                            tool_err_total += 1
                        elif prm_ana._is_empty_search_result(res_str):
                            t_empty += 1

                if controller is not None:
                    res_str = controller.post_execute_observe(fname, kw, res_str)

                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"c_{t_idx}_{len(called_names)}"),
                    "name": fname,
                    "content": res_str[:8000],
                })

            new_snap = prm_ana._snapshot_assertions(partial_credit_fn, assertion_reg, raw_assert, world, raw_init)
            prm = prm_ana.score_turn_prm(
                prev_pos,
                new_snap["scored_passed"],
                prev_guards,
                new_snap["broken_guards_count"],
                tool_calls_n=len(tcalls),
                tool_errors_n=t_err,
                duplicate_calls_n=t_dup,
                empty_searches_n=t_empty,
                truncated=truncated,
            )
            if t_dup > 0 or t_err >= 1:
                consecutive_stall_turns += 1
            else:
                consecutive_stall_turns = 0
            turns_log.append({
                "turn": t_idx,
                "tools": called_names,
                "partial_credit": new_snap["partial_credit"],
                "prm": prm,
            })
            prev_pos = new_snap["scored_passed"]
            prev_guards = new_snap["broken_guards_count"]
            snap = new_snap

        if http_err:
            root_cause_counts["R1_HTTP_OR_CONTEXT_ERROR"] += max(1, snap["scored_total"] - snap["scored_passed"])
        if tool_err_total > 0:
            root_cause_counts["R2_TOOL_ARG_OR_SCHEMA_ERROR"] += tool_err_total
        if snap["broken_guards_count"] > 0:
            root_cause_counts["R5_NEGATIVE_GUARD_BROKEN"] += snap["broken_guards_count"]
        missed_pos = len(snap["failed_pos"])
        if missed_pos > 0:
            if write_calls_total == 0:
                root_cause_counts["R6_INCOMPLETE_POSITIVE_WRITE"] += missed_pos
            else:
                root_cause_counts["R7_VALUE_OR_FORMAT_MISMATCH"] += missed_pos

        partial_sum += snap["partial_credit"]
        passed_strict = (snap["scored_total"] > 0 and snap["scored_passed"] == snap["scored_total"])
        if passed_strict:
            strict_pass += 1

        task_reports.append({
            "task": task.get("task"),
            "domain": task.get("_domain"),
            "official_partial_credit_pct": round(snap["partial_credit"] * 100.0, 2),
            "scored_passed": snap["scored_passed"],
            "scored_total": snap["scored_total"],
            "passed_strict": passed_strict,
            "broken_guards_count": snap["broken_guards_count"],
            "broken_guards": dict(collections.Counter(snap["broken_guards"])),
            "failed_pos": dict(collections.Counter(snap["failed_pos"])),
            "turns": len(turns_log),
            "write_calls": write_calls_total,
            "tool_errors": tool_err_total,
            "loop_recoveries": loop_recoveries,
            "truncated_turns": trunc_total,
            "http_error": http_err,
            "gate_stats": controller.stats() if controller is not None else {},
        })

    n = len(tasks)
    overall_pct = round(100.0 * partial_sum / n, 2) if n else 0.0
    return {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "url": url,
        "enable_prm_gates": bool(enable_prm_gates),
        "tasks_evaluated": n,
        "strict_pass": strict_pass,
        "overall_official_partial_credit_pct": overall_pct,
        "pareto_root_causes": dict(root_cause_counts.most_common()),
        "tasks": task_reports,
        "wrong_acc": 0,
    }


def write_report(report: dict[str, Any], out_json: Path = DEFAULT_OUT_JSON, out_md: Path = DEFAULT_OUT_MD) -> tuple[Path, Path]:
    jp, mp = Path(out_json), Path(out_md)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# PRM-Controlled AutomationBench Eval ({report.get('ts_utc')})",
        "",
        f"- **Model:** `{report.get('model')}` | **PRM Gates:** `{report.get('enable_prm_gates')}` | **Official Partial Credit:** `{report.get('overall_official_partial_credit_pct')}%` | **Strict Pass:** `{report.get('strict_pass')}/{report.get('tasks_evaluated')}`",
        "",
        "| Domain | Task | Official Score | Strict | Broken Guards | Turns | Writes | ReadGate | PlanGate | DupBlock | EmptyHints | HTTP Err |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for t in (report.get("tasks") or []):
        gs = t.get("gate_stats") or {}
        lines.append(
            f"| `{t['domain']}` | `{t['task']}` | {t['official_partial_credit_pct']}% ({t['scored_passed']}/{t['scored_total']}) | "
            f"{'PASS' if t['passed_strict'] else '-'} | {t['broken_guards_count']} | {t['turns']} | {t['write_calls']} | "
            f"{gs.get('read_gate_blocks', 0)} | {gs.get('plan_gate_blocks', 0)} | {gs.get('duplicate_blocks', 0)} | {gs.get('empty_search_hints', 0)} | {t.get('http_error') or '-'} |"
        )
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jp, mp


def run_self_test() -> dict[str, Any]:
    # 1. Test all 4 PRM gates deterministically
    tools = ["gmail_list_emails", "slack_list_channels", "slack_list_channel_messages", "canva_find_design", "gmail_send_email"]
    ctrl = PRMGateController(tools)

    # Gate 1 blocks premature write before reading email/slack
    ok, msg = ctrl.pre_execute_gate("gmail_send_email", {"to": "a@b.c"})
    assert ok is False and msg and "PRM_GATE_READ_BEFORE_WRITE" in msg, (ok, msg)

    # Reading email & slack channels + messages unlocks writes
    ok_e, _ = ctrl.pre_execute_gate("gmail_list_emails", {"query": ""})
    assert ok_e is True
    ctrl.post_execute_observe("gmail_list_emails", {"query": ""}, '{"success": true, "messages": [{"id": "1"}]}')

    ok_s, _ = ctrl.pre_execute_gate("slack_list_channels", {})
    assert ok_s is True
    ctrl.post_execute_observe("slack_list_channels", {}, '{"success": true, "channels": [{"id": "C1"}]}')

    ok_sm, _ = ctrl.pre_execute_gate("slack_list_channel_messages", {"channel": "C1"})
    assert ok_sm is True
    ctrl.post_execute_observe("slack_list_channel_messages", {"channel": "C1"}, '{"success": true, "messages": [{"text": "ok"}]}')

    ok_w, msg_w = ctrl.pre_execute_gate("gmail_send_email", {"to": "a@b.c"})
    # Gate 1.5 blocks the first write after discovery for plan-before-mutate verification
    assert ok_w is False and msg_w and "PRM_GATE_VERIFY_PLAN_BEFORE_WRITE" in msg_w, (ok_w, msg_w)
    # Parallel write in same turn must also be held (no bypass via latch)
    ok_w_par, msg_w_par = ctrl.pre_execute_gate("gmail_send_email", {"to": "other@b.c"})
    assert ok_w_par is False and msg_w_par and "PRM_GATE_VERIFY_PLAN_BEFORE_WRITE" in msg_w_par, (ok_w_par, msg_w_par)
    assert ctrl.plan_gate_blocks == 1, ctrl.stats()
    # b) all-discovered-Slack-channels read tracking
    _c2 = PRMGateController(["slack_list_channels", "slack_list_channel_messages"])
    _c2.post_execute_observe("slack_list_channels", {}, '{"success": true, "channels": [{"id": "C1"}, {"id": "C2"}]}')
    _c2.post_execute_observe("slack_list_channel_messages", {"channel": "C1"}, '{"success": true, "messages": [1]}')
    assert _c2._missing_comms_tools() == ["slack_list_channel_messages for C2"], _c2._missing_comms_tools()
    _c2.post_execute_observe("slack_list_channel_messages", {"channel": "C2"}, '{"success": true, "messages": [2]}')
    assert _c2._missing_comms_tools() == [], _c2._missing_comms_tools()
    # Empty channel response still counts as read (no read-gate loop)
    _c3 = PRMGateController(["slack_list_channels", "slack_list_channel_messages"])
    _c3.post_execute_observe("slack_list_channels", {}, '{"success": true, "channels": [{"id": "C1"}, {"id": "C2"}]}')
    _c3.post_execute_observe("slack_list_channel_messages", {"channel": "C1"}, '{"success": true, "messages": []}')
    _c3.post_execute_observe("slack_list_channel_messages", {"channel": "C2"}, '{"success": true, "messages": []}')
    assert _c3._missing_comms_tools() == [], _c3._missing_comms_tools()
    ctrl.begin_turn()  # next turn: plan now verified
    ok_w2, msg_w2 = ctrl.pre_execute_gate("gmail_send_email", {"to": "a@b.c"})
    assert ok_w2 is True and msg_w2 is None, (ok_w2, msg_w2)
    ctrl.post_execute_observe("gmail_send_email", {"to": "a@b.c"}, '{"success": true}')

    # Gate 2 blocks duplicate identical call
    ok_dup, msg_dup = ctrl.pre_execute_gate("gmail_list_emails", {"query": ""})
    assert ok_dup is False and msg_dup and "PRM_GATE_DUPLICATE_BLOCKED" in msg_dup, (ok_dup, msg_dup)

    # Empty search hint fires on 2nd empty search
    r1 = ctrl.post_execute_observe("canva_find_design", {"query": "x"}, '{"success": true, "count": 0, "designs": []}')
    assert "PRM_GATE_EMPTY_SEARCH_HINT" not in r1
    r2 = ctrl.post_execute_observe("canva_find_design", {"query": "y"}, '{"success": true, "count": 0, "designs": []}')
    assert "PRM_GATE_EMPTY_SEARCH_HINT" in r2

    # Gate 3 fires at most once
    a1 = ctrl.should_run_final_audit(turns_used=5, max_turns=35)
    a2 = ctrl.should_run_final_audit(turns_used=6, max_turns=35)
    assert a1 is not None and "PRM_GATE_FINAL_AUDIT" in a1 and a2 is None

    # 2. Smoke test full controlled runner on 1 task with mocked chat_fn
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        step = {"n": 0}

        def mock_chat(_url: str, _model: str, _msgs: list[dict[str, Any]], **_kw: Any) -> dict[str, Any]:
            step["n"] += 1
            if step["n"] == 1:
                # Attempt premature write -> must be blocked by Gate 1
                return {"content": "", "finish_reason": "tool_calls", "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "gmail_send_email", "arguments": '{"to":"x@y.z","subject":"s","body":"b"}'}},
                ]}
            return {"content": "Finished.", "finish_reason": "stop", "tool_calls": []}

        rep = run_prm_controlled_automation_bench("http://mock", "mock-model", max_items=1, max_turns=6, enable_prm_gates=True, chat_fn=mock_chat)
        assert rep["ok"] and rep["tasks_evaluated"] == 1 and rep["wrong_acc"] == 0, rep
        gs = rep["tasks"][0]["gate_stats"]
        assert gs["read_gate_blocks"] == 1 and gs["final_audit_ran"] is True, gs
        jp, mp = write_report(rep, root / "out.json", root / "out.md")
        assert jp.is_file() and mp.is_file()

    # 3. loop_detected HTTP-400 recovery: Turn 1 raises, retry succeeds, episode not aborted.
    _calls = {"n": 0}
    def _loop_mock(_url, _model, _msgs, **_kw):
        _calls["n"] += 1
        if _calls["n"] == 1:
            raise RuntimeError("HTTP 400: reason=loop_detected")
        return {"content": "Finished.", "finish_reason": "stop", "tool_calls": []}
    _rep2 = run_prm_controlled_automation_bench("http://mock", "mock-model", max_items=1, max_turns=6, enable_prm_gates=True, chat_fn=_loop_mock)
    assert _rep2["ok"] and _rep2["tasks_evaluated"] == 1 and _rep2["wrong_acc"] == 0, _rep2
    assert _rep2["tasks"][0]["loop_recoveries"] == 1 and _rep2["tasks"][0]["http_error"] is None, _rep2["tasks"][0]
    assert _calls["n"] >= 2, _calls

    return {"ok": True, "schema": f"{SCHEMA}.selftest", "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Task-Agnostic First-Principles PRM Agent Controller")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18309/v1/chat/completions")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--ab-dir", default=str(DEFAULT_AB_DIR))
    ap.add_argument("--max-items", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--disable-prm-gates", action="store_true")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.eval:
        rep = run_prm_controlled_automation_bench(
            args.url,
            args.model,
            ab_dir=Path(args.ab_dir),
            max_items=args.max_items,
            max_turns=args.max_turns,
            enable_prm_gates=not args.disable_prm_gates,
            timeout_s=args.timeout_s,
        )
        jp, mp = write_report(rep, Path(args.out_json), Path(args.out_md))
        print(json.dumps({
            "ok": rep["ok"],
            "model": rep["model"],
            "enable_prm_gates": rep["enable_prm_gates"],
            "overall_official_partial_credit_pct": rep["overall_official_partial_credit_pct"],
            "strict_pass": rep["strict_pass"],
            "tasks_evaluated": rep["tasks_evaluated"],
            "pareto_root_causes": rep["pareto_root_causes"],
            "written": {"json": str(jp), "md": str(mp)},
            "wrong_acc": rep["wrong_acc"],
        }, indent=2))
        return 0 if rep.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
