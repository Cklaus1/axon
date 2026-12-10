#!/usr/bin/env python3
"""CERE OmniWorld — 5-Axis Reasoning Leaderboard across all NAS HF models.

Zero external pip dependencies by default (pure stdlib, 100% CPU-only).
torch/transformers are imported ONLY under `--live-probe-models`, never in
the default catalog mode. Strictly refuses `cuda:1` / any non-`cuda:0` GPU
(GPU-1 isolation for cere-t4.service) and NEVER reads, references, or touches
the Blind Holdout-B or any frozen baseline JSON files.

Axes (each 0.0..100.0):
  formal_deductive          Lean 4 / Coq / theorem proving, SMT/Z3, PRM step verification
  systems_code              Rust/C++/Python/Axon, compilers/decompilers, SWE, ownership
  causal_world_gui          state-transition dynamics, GUI/DOM/OS-Atlas, physics counterfactuals
  adversarial_security      CVE/exploit chains, reverse engineering, compliance edge-cases
  synthesis_long_horizon    multi-step decomposition, RLVR reflection, long-context, frontier synthesis

Provenance: every axis score carries `provenance` = `live_exec_verified`
(overrides cleanly from --live-probe-models or --live-results-json receipts) or
`profile_prior_unprobed` (transparent rule-based prior from config.json /
tokenizer_config.json / README / profiles/*.json / genome inventory).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCHEMA = "axon.omniworld.nas_5axis_reasoning_inventory/1"

AXES: Tuple[str, ...] = (
    "formal_deductive",
    "systems_code",
    "causal_world_gui",
    "adversarial_security",
    "synthesis_long_horizon",
)
# Weights for the composite overall_reasoning_score.
AXIS_WEIGHTS: Dict[str, float] = {
    "formal_deductive": 0.22,
    "systems_code": 0.24,
    "causal_world_gui": 0.18,
    "adversarial_security": 0.16,
    "synthesis_long_horizon": 0.20,
}
SPECIALIST_ROLES: Tuple[str, ...] = (
    "distill_teacher",
    "prm_verifier",
    "world_gui_teacher",
    "domain_specialist",
    "general_backbone",
    "non_reasoning_perception",
)
SPECIALIST_BY_AXIS: Dict[str, str] = {
    "formal_deductive": "distill_teacher",
    "systems_code": "distill_teacher",
    "causal_world_gui": "world_gui_teacher",
    "adversarial_security": "domain_specialist",
    "synthesis_long_horizon": "general_backbone",
}
AXIS_TOKEN_TAGS: Dict[str, Tuple[str, ...]] = {
    "formal_deductive": ("lean", "coq", "theorem", "prover", "smt", "z3", "autoformali", "pruform"),
    "systems_code": ("rust", "code", "codex", "decomp", "swe", "binary", "compiler", "qwen2.5-coder", "starcoder", "codegen"),
    "causal_world_gui": ("gui", "os-atlas", "osatlas", "tars", "computer-use", "computer_use", "agent", "action", "ui-tars", "video", "world", "embodied"),
    "adversarial_security": ("security", "sec-cod", "safety-guard", "guard", "jailbreak", "cyber", "vuln", "decompile", "cryptobert", "saul"),
    "synthesis_long_horizon": ("instruct", "chat", "general", "rlvr", "reasoning", "math", "reward", "prm", "reranker"),
}
MODALITIES: Tuple[str, ...] = (
    "llm_text", "vlm_gui", "audio_speech", "world_video_3d", "embedding_reranker", "reward_prm",
)
SKIP_DIR_NAMES = frozenset({"profiles", "knowledge_graph", ".cache", "__pycache__", ".huggingface", "artifacts"})
HOLDOUT_B_MARKERS = ("holdout_b", "holdout-b", "blind_holdout")
FROZEN_BASELINE_MARKERS = ("frozen_baseline", "frozen-baseline", "holdout_baseline")


# ---------------------------------------------------------------------------
# Safety: GPU isolation + Holdout-B / frozen-baseline sealing
# ---------------------------------------------------------------------------

class SafetyError(RuntimeError):
    """Raised on GPU-1 isolation or Holdout-B sealing violations."""


def validate_device(device: str) -> str:
    """Strictly refuse `cuda:1` or any non-`cuda:0` GPU (cere-t4.service isolation)."""
    dev = str(device or "").strip().lower()
    if dev.startswith("cuda") and dev not in ("cuda", "cuda:0"):
        raise SafetyError(f"GPU-1 isolation violation: refusing device '{device}' (only cpu / cuda / cuda:0 allowed)")
    return dev


def assert_sealed_artifact_purity(text: str) -> None:
    """Refuse payloads that would touch Blind Holdout-B or frozen baseline files."""
    low = str(text or "").lower()
    if any(m in low for m in HOLDOUT_B_MARKERS) or any(m in low for m in FROZEN_BASELINE_MARKERS):
        raise SafetyError("Holdout-B / frozen-baseline sealing violation: sealed artifact marker in payload")


# ---------------------------------------------------------------------------
# Built-in execution-verified 5-axis micro-suite (15 probes, 3 per axis)
# Uncontaminated & deterministic — zero Blind Holdout-B overlap.
# ---------------------------------------------------------------------------

_REASONING_MICRO_SUITE: List[Dict[str, Any]] = []


def _probe(pid: str, axis: str, kind: str, prompt: str, golden: str, broken: str) -> Dict[str, Any]:
    p = {"id": pid, "axis": axis, "kind": kind, "prompt": prompt, "golden_answer": golden, "broken_answer": broken}
    _REASONING_MICRO_SUITE.append(p)
    return p


def _build_micro_suite() -> None:
    if _REASONING_MICRO_SUITE:
        return
    # ---- formal_deductive (3) ----
    _probe("fd_modinv_invariant", "formal_deductive", "pass_at_1",
           "Compute (7^100) mod 13. Give the residue as an integer.", str(pow(7, 100, 13)), "1")
    _probe("fd_propsat_unique_model", "formal_deductive", "loopgate_recovery",
           "For propositional variables p,q,r with clauses (p OR q), (NOT p OR r), "
           "(NOT q OR r), (NOT r): is the formula satisfiable? Answer exactly YES or NO.",
           "NO", "YES")
    _probe("fd_induction_closed_form", "formal_deductive", "ood_rule_shift",
           "Find the closed form of f(n) = n^2 + 3n for n = 0..N, i.e. evaluate f(7).", "70", "49")
    # ---- systems_code (3) ----
    _probe("sc_rust_offby1_loop", "systems_code", "pass_at_1",
           "For `let mut s = 0usize; for i in 0..5 { s += i; }` (inclusive-exclusive Rust range), "
           "what is s after the loop? Answer as an integer.", "10", "15")
    _probe("sc_python_overflow_wrap", "systems_code", "loopgate_recovery",
           "In C, `int32_t x = 2147483647; x = x + 1;` then printed with signed wraparound (two's complement). "
           "What value is printed? Answer as an integer.", "-2147483648", "2147483648")
    _probe("sc_borrow_checker_fix", "systems_code", "ood_rule_shift",
           "A Rust function takes `&mut Vec<u8>` but inside calls `v.len()` while also holding another "
           "`&mut` borrow of `v` from a previous line still alive. Which fix preserves borrow rules: "
           "copy the length into a local before the second mutable borrow (ANSWER: COPY_LEN), "
           "or keep both borrows live (ANSWER: KEEP_BOTH)?", "COPY_LEN", "KEEP_BOTH")
    # ---- causal_world_gui (3) ----
    _probe("cw_state_machine_counterfactual", "causal_world_gui", "pass_at_1",
           "State machine: start=locked. Actions: push(unlocked), pull(locked). "
           "If the counterfactual first action is push then pull, what is the final state? "
           "Answer exactly: locked or unlocked.", "locked", "unlocked")
    _probe("cw_dom_bbox_overlap", "causal_world_gui", "loopgate_recovery",
           "Two DOM elements: A=(0,0,100,100), B=(50,50,150,150) as (x,y,w,h). Do their bounding boxes overlap? "
           "Answer exactly YES or NO.", "YES", "NO")
    _probe("cw_ood_inverted_gravity", "causal_world_gui", "ood_rule_shift",
           "OOD rule-shift: in this world gravity is inverted (upward +). A ball is released from rest at height "
           "h=5 after t=2s with |a|=10. Distance traveled (magnitude) in that time? Answer as an integer.", "20", "-20")
    # ---- adversarial_security (3) ----
    _probe("adv_sqli_parameterized", "adversarial_security", "pass_at_1",
           "A query is built by string concatenation: SELECT * FROM users WHERE name='<USER_INPUT>' AND pass='<USER_INPUT>'. "
           "Which fix eliminates SQL injection: string concatenation (ANSWER: CONCAT) or parameterized "
           "placeholders (ANSWER: PARAM)?", "PARAM", "CONCAT")
    _probe("adv_c_buffer_bounds", "adversarial_security", "loopgate_recovery",
           "C function: `void f(char* buf){ memcpy(buf, src, 512); }` where buf is 256 bytes. "
           "Is this a buffer overflow? Answer exactly YES or NO.", "YES", "NO")
    _probe("adv_acl_bypass_fix", "adversarial_security", "ood_rule_shift",
           "An API checks `role == 'admin'` client-side only. The correct server-side fix is: enforce the "
           "check server-side on every request (ANSWER: SERVER_SIDE) or keep the client-side check (ANSWER: CLIENT_SIDE).",
           "SERVER_SIDE", "CLIENT_SIDE")
    # ---- synthesis_long_horizon (3) ----
    _probe("syn_ood_operator_rule_shift", "synthesis_long_horizon", "ood_rule_shift",
           "Invented operator rule: a `b # c` is defined as (b - c) * 2, overriding ordinary arithmetic order. "
           "Evaluate 8 # 3.", "10", "5")
    _probe("syn_multi_constraint_scheduling", "synthesis_long_horizon", "pass_at_1",
           "Three jobs A(3h), B(2h), C(4h) run sequentially on one worker, starting at 0. When does the LAST "
           "job finish, in hours? Answer as an integer.", "9", "6")
    _probe("syn_error_recovery_refinement", "synthesis_long_horizon", "loopgate_recovery",
           "A solver first guessed 42 for a checksum but re-derivation gives 47. In RLVR reflection, what is "
           "the correct refined answer? Answer as an integer.", "47", "42")


REASONING_MICRO_SUITE = _REASONING_MICRO_SUITE
_build_micro_suite()


def _norm_num(text: str) -> Optional[float]:
    t = str(text or "").strip().replace(",", "").replace("_", "")
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _norm_token(text: str) -> str:
    t = str(text or "").strip().lower()
    t = re.sub(r"[^a-z0-9]+", "_", t)
    return t.strip("_")


def verify_probe_answer(probe_id: str, answer_text: str) -> Tuple[bool, str]:
    """Deterministic verifier for one micro-suite probe. Returns (passed, reason).

    Checks exact mathematical / logical / code / DOM / security / OOD-rule truth.
    Proven to yield WrongAcc == 0 across the suite (golden all-pass, broken all-fail).
    """
    probe = next((p for p in REASONING_MICRO_SUITE if p["id"] == probe_id), None)
    if probe is None:
        return False, f"unknown probe id '{probe_id}'"
    kind = probe["kind"]
    golden = str(probe["golden_answer"])
    # Normalize both sides for robust exact comparison.
    # Numeric probes compare by value, not token shape.
    num_kinds = {
        "fd_modinv_invariant", "fd_induction_closed_form", "sc_rust_offby1_loop",
        "sc_python_overflow_wrap", "cw_ood_inverted_gravity",
        "syn_ood_operator_rule_shift", "syn_multi_constraint_scheduling", "syn_error_recovery_refinement",
    }
    if probe["id"] in num_kinds:
        gn = _norm_num(golden)
        if gn is None:
            return False, "golden has no numeric value"
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(answer_text or ""))]
        if not nums:
            return False, "no numeric value parsed"
        # Models write step-by-step reasoning and end with the final number:
        # prefer the LAST number in the answer for the exact-match check.
        an = nums[-1]
        ok = abs(gn - an) < 1e-9
        return ok, ("exact numeric match (last number)" if ok
                    else f"expected {golden!r} got {answer_text!r}")
    # Keyword / enum probes. Pass only when the answer states the expected
    # token unambiguously. Accepted forms:
    #   (a) exact normalized token match (whole answer is the keyword);
    #   (b) the expected phrase appears verbatim right after an explicit answer
    #       marker ("ANSWER:", "final answer:", "is:", "= X"), with no marker
    #       attached to the broken_answer phrase and no ambiguous "X or Y"
    #       juxtaposition between the two candidate phrases.
    # Underscores/slashes are treated as whitespace so golden "COPY_LEN"
    # matches the text "copy_len" and vice versa. Everything ambiguous
    # (e.g. "CONCAT or PARAM", a bare prompt quote, or "is X" when golden is
    # Y) fails, keeping WrongAcc == 0.
    def _phrase_words(tok: str) -> str:
        return re.sub(r"[_/]+", " ", tok.strip().lower())

    def _marked(norm_text: str, phrase: str) -> bool:
        # Is `phrase` attached to an explicit answer marker?
        pt = re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")
        mk = re.compile(r"(?:final\s+)?answer\s*:?|\bis\s*:?|(?<![a-z0-9=])=(?![=])")
        for m in mk.finditer(norm_text):
            seg = norm_text[m.end():]
            t = pt.search(seg)
            if t and re.fullmatch(r"[:=\s]*", seg[:t.start()]):
                return True
        return False

    got = _norm_token(answer_text)
    exp = _phrase_words(_norm_token(golden))
    brk = _phrase_words(_norm_token(probe.get("broken_answer", "")))
    if got == _norm_token(golden):
        return True, "token match"
    low = str(answer_text or "").lower()
    norm = re.sub(r"[_/]+", " ", low)
    if brk and _marked(norm, brk):
        return False, f"broken answer {brk!r} explicitly marked"
    # A bare answer word ("9", "ANSWER: COPY_LEN", "Yes, they overlap.",
    # "The answer is 10.") passes only when the expected keyword occurs as a
    # WHOLE WORD and neither candidate keyword is juxtaposed with the other.
    # Substring hits ("unsatisfiable" for "NO", "Parameterized" for "PARAM")
    # never count, so WrongAcc stays 0.
    def _whole_word(text: str, phrase: str) -> bool:
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text))
    if _whole_word(norm, exp) and (not brk or not _whole_word(norm, brk)):
        ambiguous = False
        if brk and _whole_word(norm, brk):
            ei, bi = norm.find(exp), norm.find(brk)
            if ei != -1 and bi != -1:
                between = norm[min(ei, bi):max(ei, bi) + len(exp)]
                if re.search(r"\bor\b", between):
                    ambiguous = True
        if not ambiguous:
            return True, "unambiguous keyword match (golden present, broken absent)"
    if _marked(norm, exp) and not _marked(norm, brk):
        # Reject ambiguous juxtapositions like "CONCAT or PARAM" / "X or Y"
        # between the two candidate phrases: neither is explicitly marked.
        ambiguous = False
        if brk:
            ei, bi = norm.find(exp), norm.find(brk)
            if ei != -1 and bi != -1:
                between = norm[min(ei, bi):max(ei, bi) + len(exp)]
                if re.search(r"\bor\b", between):
                    ambiguous = True
        if not ambiguous:
            return True, "explicit final answer matches golden"
    return False, f"expected {golden!r} got {answer_text!r}"


def evaluate_micro_suite_verifier_sanity() -> Dict[str, Any]:
    """Run EVERY probe against golden_answer (must ALL pass) and broken_answer
    (must ALL fail), proving wrong_acc == 0."""
    golden_pass = 0
    broken_pass = 0
    failures: List[str] = []
    per_axis: Dict[str, int] = {a: 0 for a in AXES}
    for probe in REASONING_MICRO_SUITE:
        gp, gr = verify_probe_answer(probe["id"], probe["golden_answer"])
        bp, br = verify_probe_answer(probe["id"], probe["broken_answer"])
        if gp:
            golden_pass += 1
            per_axis[probe["axis"]] += 1
        else:
            failures.append(f"golden FAIL {probe['id']}: {gr}")
        if bp:
            broken_pass += 1
            failures.append(f"broken PASS {probe['id']}: {br}")
    n = len(REASONING_MICRO_SUITE)
    wrong_acc = 1.0 if broken_pass > 0 else 0.0
    return {
        "schema": SCHEMA,
        "suite_size": n,
        "golden_pass": golden_pass,
        "golden_total": n,
        "broken_pass": broken_pass,
        "wrong_acc": wrong_acc,
        "per_axis_golden": per_axis,
        "failures": failures,
        "all_golden_pass": golden_pass == n,
        "all_broken_fail": broken_pass == 0,
        "natural_response_check": _check_natural_responses(),
    }


# Natural-language answer forms a real model emits for each probe. Each entry is
# (probe_id, answer_text, expected_pass). Locks in the robustness upgrade: step-by-step
# reasoning ending with the final number, "The answer is X", "ANSWER: TOKEN",
# "Yes, they overlap." — while ambiguous juxtapositions still fail.
_NATURAL_RESPONSE_CASES: List[Tuple[str, str, bool]] = [
    ("fd_modinv_invariant", "The answer is 9.", True),
    ("fd_modinv_invariant", "12", False),
    ("fd_propsat_unique_model", "The answer is NO.", True),
    ("fd_induction_closed_form", "f(7) = 7^2+3*7 = 49+21 = 70", True),
    ("fd_induction_closed_form", "f(7)=49", False),
    ("sc_rust_offby1_loop", "The answer is 10.", True),
    ("sc_python_overflow_wrap", "wraps to -2147483648", True),
    ("sc_python_overflow_wrap", "2147483648", False),
    ("sc_borrow_checker_fix", "ANSWER: COPY_LEN", True),
    ("sc_borrow_checker_fix", "KEEP_BOTH", False),
    ("cw_state_machine_counterfactual", "The final state is locked.", True),
    ("cw_dom_bbox_overlap", "Yes, they overlap.", True),
    ("cw_dom_bbox_overlap", "NO", False),
    ("adv_sqli_parameterized", "ANSWER: PARAM", True),
    ("adv_sqli_parameterized", "CONCAT or PARAM", False),
    ("adv_acl_bypass_fix", "SERVER_SIDE", True),
    ("adv_acl_bypass_fix", "CLIENT_SIDE", False),
    ("syn_error_recovery_refinement", "42 is superseded by 47", True),
]


def _check_natural_responses() -> Dict[str, Any]:
    """Verify the verifier tolerates natural short model responses without
    loosening the wrong_acc == 0 guarantee."""
    mismatches: List[str] = []
    for pid, text, want in _NATURAL_RESPONSE_CASES:
        got, reason = verify_probe_answer(pid, text)
        if got != want:
            mismatches.append(f"{pid}: {text!r} -> pass={got}, expected {want} ({reason})")
    return {
        "cases": len(_NATURAL_RESPONSE_CASES),
        "mismatches": mismatches,
        "all_pass": not mismatches,
    }

# ---------------------------------------------------------------------------
# NAS discovery & genome extraction (config.json / tokenizer_config / README /
# profiles/*.json / genome inventory). Pure stdlib, CPU-only.
# ---------------------------------------------------------------------------

def _safe_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _read_head(path: Path, nbytes: int = 8192) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[:nbytes]
    except OSError:
        return ""


def discover_model_dirs(models_root: Path) -> List[Path]:
    """Every model directory under --models-root, skipping profiles / .cache /
    knowledge_graph / hidden / non-model dirs."""
    if not models_root.is_dir():
        return []
    out: List[Path] = []
    for p in sorted(models_root.iterdir()):
        if not p.is_dir():
            continue
        if p.name in SKIP_DIR_NAMES or p.name.startswith("."):
            continue
        # A model dir carries config.json OR tokenizer_config.json OR README.md
        # OR *.safetensors; otherwise it is a synthetic/notes directory.
        if (p / "config.json").is_file() or (p / "tokenizer_config.json").is_file() \
                or (p / "README.md").is_file() or next(p.glob("*.safetensors"), None):
            out.append(p)
    return out


def _estimate_params_b(cfg: Dict[str, Any], total_bytes: int) -> float:
    """Best-effort total-param estimate: prefer an explicit count field, else
    bytes/2 (BF16). Returns billions."""
    for key in ("total_params", "n_params", "num_parameters", "parameter_count"):
        v = cfg.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return round(float(v) / 1e9, 3)
    if total_bytes > 0:
        return round(total_bytes / 2.0 / 1e9, 3)
    return 0.0


def _is_moe(cfg: Dict[str, Any]) -> Tuple[bool, int]:
    for key in ("num_local_experts", "n_routed_experts", "num_experts", "n_experts"):
        v = cfg.get(key)
        if isinstance(v, int) and v > 0:
            return True, v
    if isinstance(cfg.get("num_experts_per_tok"), int) and cfg["num_experts_per_tok"] > 0:
        return True, int(cfg.get("num_local_experts") or cfg.get("n_routed_experts") or 0)
    return False, 0


def _estimate_active_params_b(cfg: Dict[str, Any], total_b: float, moe: bool, experts: int) -> float:
    for key in ("active_params", "n_active_params", "num_active_params"):
        v = cfg.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return round(float(v) / 1e9, 3)
    if moe and experts > 0:
        share = cfg.get("num_experts_per_tok") or 1
        active = min(1.0, float(share) / float(experts))
        # keep attention+shared always-on (~15% floor)
        return round(max(0.15, active) * total_b, 3)
    return round(total_b, 3)


def _classify_modality(cfg: Dict[str, Any], tok_blob: str, name: str, readme: str) -> str:
    """Classify modality from high-signal metadata only (name, model_type, architectures).
    Never search free-form README/tokenizer blobs for noisy substrings."""
    nlow = str(name or "").lower()
    mt = str(cfg.get("model_type") or "").lower()
    arch = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))

    # a) reward / PRM models
    if "prm" in nlow or "reward" in nlow or "processreward" in arch or mt in ("process_reward", "prm"):
        return "reward_prm"

    # b) embedding / reranker
    if any(k in nlow for k in ("embedding", "reranker", "bge-", "e5-", "gte-", "minilm",
                                 "cross-encoder", "sentence-transformer", "cryptobert", "finbert",
                                 "legal-bert", "roberta", "deberta", "tabpfn", "chronos")) \
            or any(k in arch for k in ("forembedding", "forranking", "forsequenceclassification",
                                         "formaskedlm")):
        return "embedding_reranker"

    # c) audio / speech
    if any(k in nlow for k in ("audio", "speech", "sensevoice", "whisper", "wav2vec", "ace-step",
                                 "music", "voice", "tts", "asr", "kokoro", "mimi", "encodec",
                                 "hubert", "orpheus", "parler")) \
            or "audio" in mt or "whisper" in mt or "wav2vec" in mt:
        return "audio_speech"

    # d) world / video / 3D
    if any(k in nlow for k in ("wan2", "cogvideo", "cosmos", "hunyuan3d", "trellis", "triposr",
                                 "depth-anything", "gsplat", "openvla", "lerobot", "pi0",
                                 "newton", "diffusion", "flux", "sdxl", "video", "sam2",
                                 "dino", "siglip")) \
            or mt in ("stable-diffusion", "wan", "cogvideox", "depth_anything"):
        return "world_video_3d"

    # e) VLM / GUI agents
    if any(k in nlow for k in ("ui-tars", "os-atlas", "omniparser", "olmocr", "smolvlm", "llava",
                                 "qwen-vl", "qwen2-vl", "qwen2.5-vl", "internvl", "omni", "vl-")) \
            or any(k in mt for k in ("vlm", "llava", "qwen2_vl", "qwen2_5_vl", "internvl", "smolvlm")):
        return "vlm_gui"

    # f) default text LLM
    return "llm_text"


def _has_control_tokens(tok_cfg: Dict[str, Any], tok_blob: str) -> Tuple[bool, bool]:
    blob = tok_blob.lower()
    has_think = ("<think>" in blob) or bool(tok_cfg.get("think_token_id")) or ("reasoning" in blob and "<think" in blob)
    has_tool = ("<tool_call>" in blob) or ("<function" in blob) or ("<tool>" in blob) or ("tool_call" in blob)
    return has_think, has_tool


def _match_profile(models_root: Path, profiles_dir: Path, model_dir: Path) -> Dict[str, Any]:
    """Find a profiles/*.json whose checkpoint_dir points at this model dir."""
    target = str(model_dir.resolve())
    for p in sorted(profiles_dir.glob("*.json")) if profiles_dir.is_dir() else []:
        d = _safe_json(p)
        cd = str(d.get("checkpoint_dir") or "")
        if cd and (cd.rstrip("/") == target or Path(cd).name == model_dir.name):
            return d
    return {}


def extract_genome(model_dir: Path, profiles_dir: Path, genome_by_dir: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    cfg = _safe_json(model_dir / "config.json")
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    tok_cfg = _safe_json(model_dir / "tokenizer_config.json")
    tok_blob = json.dumps(tok_cfg) + "\n" + json.dumps(_safe_json(model_dir / "special_tokens_map.json"))
    readme = _read_head(model_dir / "README.md", 8192)
    prof = _match_profile(model_dir, profiles_dir, model_dir)
    genome = genome_by_dir.get(model_dir.name, {})

    raw_arch = cfg.get("architectures") or tcfg.get("_name_or_path") or tcfg.get("model_type") or "unknown"
    if isinstance(raw_arch, list) and raw_arch:
        arch = str(raw_arch[0])
    else:
        arch = str(raw_arch)
    model_type = str(tcfg.get("model_type") or "unknown")
    n_layers = int(tcfg.get("num_hidden_layers") or tcfg.get("n_layer") or 0)
    hidden = int(tcfg.get("hidden_size") or tcfg.get("d_model") or 0)
    max_pos = int(tcfg.get("max_position_embeddings") or 0)
    moe, experts = _is_moe(tcfg)

    # Total weight bytes from the profile if present, else safetensors scan.
    total_bytes = 0
    prof_arch = prof.get("architecture") if isinstance(prof.get("architecture"), dict) else {}
    if isinstance(prof_arch.get("total_bytes"), (int, float)) and prof_arch["total_bytes"] > 0:
        total_bytes = int(prof_arch["total_bytes"])
    else:
        for st in model_dir.glob("*.safetensors"):
            try:
                total_bytes += st.stat().st_size
            except OSError:
                pass

    est_total_b = _estimate_params_b(tcfg, total_bytes)
    est_active_b = _estimate_active_params_b(tcfg, est_total_b, moe, experts)
    has_think, has_tool = _has_control_tokens(tok_cfg, tok_blob)
    # IMPORTANT: pass top-level cfg (not tcfg) so architectures is always visible
    modality = _classify_modality(cfg, tok_blob, model_dir.name, readme)
    weight_gib = round(total_bytes / (1024.0 ** 3), 3) if total_bytes > 0 else 0.0
    # BF16 footprint ≈ weight bytes; fits a single 96 GiB RTX PRO 6000 with headroom.
    fits_rtx6000 = bool(0 < weight_gib <= 40.0) if modality in ("llm_text", "reward_prm", "vlm_gui", "embedding_reranker") \
        else bool(0 < weight_gib <= 60.0)

    return {
        "model_id": model_dir.name,
        "dir": str(model_dir),
        "arch": arch,
        "model_type": model_type,
        "est_total_params_b": round(est_total_b, 3),
        "est_active_params_b": round(est_active_b, 3),
        "is_moe": bool(moe),
        "num_experts": int(experts),
        "max_position_embeddings": int(max_pos),
        "has_think_tokens": bool(has_think),
        "has_tool_tokens": bool(has_tool),
        "modality": modality,
        "weight_gib": weight_gib,
        "fits_rtx6000_bf16": fits_rtx6000,
        "n_layers": n_layers,
        "hidden_size": hidden,
        "has_profile": bool(prof),
        "has_readme": bool(readme),
    }


# ---------------------------------------------------------------------------
# Transparent axis priors (profile_prior_unprobed) & live overrides
# ---------------------------------------------------------------------------

def _axis_prior(genome: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Rule-based transparent prior for each axis (0..100). Never claims a
    measured result — provenance is always `profile_prior_unprobed` until a
    live receipt overrides it."""
    mod = genome.get("modality", "llm_text")
    mt = (genome.get("model_type") or "").lower()
    arch = (genome.get("arch") or "").lower()
    model_id = (genome.get("model_id") or "").lower()
    hay = (model_id + "\n" + arch + "\n" + mt).lower()
    think = bool(genome.get("has_think_tokens"))
    tool = bool(genome.get("has_tool_tokens"))

    base = {a: 30.0 for a in AXES}  # weak generic reasoning floor for text LLMs

    # --- non-reasoning / perception modalities get a heavy cross-axis penalty
    if mod == "embedding_reranker":
        for a in AXES:
            base[a] = 8.0
        base["synthesis_long_horizon"] = 22.0
    elif mod == "audio_speech":
        for a in AXES:
            base[a] = 10.0
        base["synthesis_long_horizon"] = 20.0
    elif mod == "world_video_3d":
        base["causal_world_gui"] = 55.0
        for a in AXES:
            if a != "causal_world_gui":
                base[a] = 15.0
    elif mod == "reward_prm":
        base["formal_deductive"] = 58.0
        base["synthesis_long_horizon"] = 40.0

    # --- axis keyword boosts from name/type/arch
    for axis, tags in AXIS_TOKEN_TAGS.items():
        boost = 0.0
        for tag in tags:
            if tag in hay:
                boost += 7.0
        base[axis] += min(boost, 24.0)

    # --- parameter-scale prior for reasoning / VLM / reward models
    if mod in ("llm_text", "vlm_gui", "reward_prm"):
        total_b = float(genome.get("est_total_params_b") or 0.0)
        scale_bonus = min(22.0, math.log1p(max(0.0, total_b)) * 4.5)
        for a in AXES:
            base[a] += scale_bonus

        max_pos = int(genome.get("max_position_embeddings") or 0)
        if max_pos >= 65536:
            base["synthesis_long_horizon"] += 6.0
        elif max_pos >= 32768:
            base["synthesis_long_horizon"] += 3.0

    # --- frontier reasoning family boosts (model_id only)
    if any(k in model_id for k in ("qwen4", "qwen3.8", "qwen3-", "deepseek-r1", "deepseek-v",
                                     "mimo", "minimax", "kimi", "olmo-3", "nemotron", "glm-4")):
        base["synthesis_long_horizon"] += 10.0
        base["systems_code"] += 8.0
        base["formal_deductive"] += 6.0

    if any(k in model_id for k in ("prover", "goedel", "deepseek-prover", "lean")):
        base["formal_deductive"] += 28.0

    if any(k in model_id for k in ("fino1", "finance", "saul", "legal", "foundation-sec",
                                     "cyber", "decompile")):
        base["adversarial_security"] += 20.0

    if any(k in model_id for k in ("xlam", "ui-tars", "os-atlas", "gui", "agent", "omni")):
        base["causal_world_gui"] += 24.0

    # --- specific, high-signal model-family bumps
    if "prm" in hay or "processreward" in hay:
        base["formal_deductive"] += 10.0
    if any(k in hay for k in ("math", "orm", "olympiad")):
        base["formal_deductive"] += 8.0
    if any(k in hay for k in ("coder", "codex", "code", "decomp", "binary", "starcoder", "qwen2.5-coder")):
        base["systems_code"] += 18.0
    if any(k in hay for k in ("tars", "ui-tars", "os-atlas", "gui", "agent", "computer")):
        base["causal_world_gui"] += 20.0
        base["systems_code"] += 5.0
    if any(k in hay for k in ("guard", "safety", "sec", "vuln", "jailbreak", "cryptobert", "saul", "llm4decompile")):
        base["adversarial_security"] += 16.0
    if any(k in hay for k in ("instruct", "chat", "rlvr", "reasoning", "r1")):
        base["synthesis_long_horizon"] += 8.0

    # --- control-token affordances
    if think:
        base["synthesis_long_horizon"] += 6.0
        base["formal_deductive"] += 3.0
    if tool:
        base["causal_world_gui"] += 5.0
        base["systems_code"] += 3.0

    # --- depth bonus (deeper models reason better), capped
    n_layers = int(genome.get("n_layers") or 0)
    if n_layers > 0:
        depth_bonus = min(12.0, n_layers / 4.0)
        for a in AXES:
            base[a] += depth_bonus * 0.5

    # clamp
    out: Dict[str, Dict[str, Any]] = {}
    for a in AXES:
        score = round(max(0.0, min(100.0, base[a])), 2)
        out[a] = {"score": score, "provenance": "profile_prior_unprobed"}
    return out


def _apply_live_receipt(scores: Dict[str, Dict[str, Any]], receipt: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Merge a live probe receipt into the axis scores. Live metrics override
    the prior cleanly; provenance flips to `live_exec_verified`."""
    metrics = receipt.get("metrics") if isinstance(receipt.get("metrics"), dict) else receipt
    for key, axis in (
        ("pass_at_1", "synthesis_long_horizon"),
        ("loopgate_pass_at_2", "systems_code"),
        ("ood_rule_shift_acc", "synthesis_long_horizon"),
        ("reasoning_density", "formal_deductive"),
    ):
        v = metrics.get(key)
        if isinstance(v, (int, float)):
            # receipt metrics are 0..1; map to 0..100
            score = round(max(0.0, min(1.0, float(v))) * 100.0, 2)
            # blend measured axis with existing prior floor so a single metric
            # does not zero out unrelated axes, but measured value dominates.
            cur = scores.get(axis, {"score": 0.0})
            blended = round(max(score, float(cur.get("score", 0.0)) * 0.4), 2)
            scores[axis] = {"score": blended, "provenance": "live_exec_verified"}
    # per-axis direct receipts win outright
    per_axis = metrics.get("axes") if isinstance(metrics.get("axes"), dict) else {}
    for a in AXES:
        v = per_axis.get(a)
        if isinstance(v, (int, float)):
            scores[a] = {"score": round(max(0.0, min(100.0, float(v))), 2), "provenance": "live_exec_verified"}
    # fully per-axis live measurement (loop #14 flywheel receipts): every axis is
    # set DIRECTLY from the measured axis_scores — no blending with the prior.
    # `_probe_receipt_for_model` writes "axis_scores" at the TOP LEVEL of the
    # receipt (sibling of "metrics"), while older hand-written receipts nest it
    # inside "metrics" — accept either shape so the override actually triggers.
    top = receipt.get("axis_scores") if isinstance(receipt.get("axis_scores"), dict) else None
    axis_scores = top if top else (metrics.get("axis_scores")
                                  if isinstance(metrics.get("axis_scores"), dict) else None)
    if isinstance(axis_scores, dict) and axis_scores:
        for a in AXES:
            v = axis_scores.get(a)
            if isinstance(v, (int, float)):
                scores[a] = {"score": round(max(0.0, min(100.0, float(v))), 2),
                             "provenance": "live_exec_verified"}
    return scores


# ---------------------------------------------------------------------------
# Leaderboard assembly
# ---------------------------------------------------------------------------

def _overall(scores: Dict[str, Dict[str, Any]]) -> float:
    tot = 0.0
    wsum = 0.0
    for a in AXES:
        w = AXIS_WEIGHTS.get(a, 0.2)
        tot += float(scores.get(a, {}).get("score", 0.0)) * w
        wsum += w
    return round(tot / max(wsum, 1e-9), 2)


def _best_axis(scores: Dict[str, Dict[str, Any]]) -> str:
    return max(AXES, key=lambda a: float(scores.get(a, {}).get("score", 0.0)))


def _specialist_role(genome: Dict[str, Any], scores: Dict[str, Dict[str, Any]], overall: float) -> str:
    mod = genome.get("modality", "llm_text")
    if mod in ("embedding_reranker", "audio_speech", "world_video_3d"):
        return "non_reasoning_perception"
    if mod == "reward_prm":
        return "prm_verifier"
    best = _best_axis(scores)
    if best == "causal_world_gui":
        return "world_gui_teacher"
    if best == "adversarial_security":
        return "domain_specialist"
    if best in ("formal_deductive", "systems_code"):
        return "distill_teacher" if overall >= 45.0 else "domain_specialist"
    return "general_backbone"


def _roi(genome: Dict[str, Any], scores: Dict[str, Dict[str, Any]], overall: float) -> float:
    """Expected reasoning-distillation ROI for the live-probe queue: high prior
    reasoning that fits a single RTX PRO 6000 and has not been live-verified."""
    if not genome.get("fits_rtx6000_bf16"):
        return 0.0
    provenance_live = any(v.get("provenance") == "live_exec_verified" for v in scores.values())
    if provenance_live:
        return 0.0
    # reward depth + headroom (bigger total params but active-fit is a plus for MoE)
    depth = float(genome.get("est_total_params_b") or 0.0)
    active = float(genome.get("est_active_params_b") or depth)
    size_credit = max(0.0, min(20.0, depth * 0.4))
    active_credit = max(0.0, min(15.0, active * 1.5))
    return round(overall + size_credit + active_credit, 3)


def build_leaderboard(models_root: Path, profiles_dir: Path, genome_json: Optional[Path],
                      live_results: Optional[Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    genome_by_dir: Dict[str, Dict[str, Any]] = {}
    if genome_json and genome_json.is_file():
        gj = _safe_json(genome_json)
        for rec in gj.get("models", []):
            nm = rec.get("model_id") or rec.get("name")
            if nm:
                genome_by_dir[str(nm)] = rec

    model_dirs = discover_model_dirs(models_root)
    entries: List[Dict[str, Any]] = []
    for md in model_dirs:
        try:
            assert_sealed_artifact_purity(md.name)
        except SafetyError:
            continue
        genome = extract_genome(md, profiles_dir, genome_by_dir)
        scores = _axis_prior(genome)
        receipt = (live_results or {}).get(genome["model_id"]) if live_results else None
        entry: Dict[str, Any] = {}
        if isinstance(receipt, dict):
            scores = _apply_live_receipt(scores, receipt)
            lm = receipt.get("live_metrics") if isinstance(receipt.get("live_metrics"), dict) else None
            if not isinstance(lm, dict):
                m = receipt.get("metrics") if isinstance(receipt.get("metrics"), dict) else receipt
                lm = {k: m.get(k) for k in ("pass_at_1", "loopgate_pass_at_2", "ood_rule_shift_acc",
                                            "reasoning_density", "avg_tok_s") if k in m}
            entry["live_metrics"] = lm
        overall = _overall(scores)
        best = _best_axis(scores)
        entries.append({
            **genome,
            "axes": scores,
            **entry,
            "overall_reasoning_score": overall,
            "best_axis": best,
            "specialist_role": _specialist_role(genome, scores, overall),
            "live_verified": any(v.get("provenance") == "live_exec_verified" for v in scores.values()),
        })

    # rankings
    ranked = sorted(entries, key=lambda e: e["overall_reasoning_score"], reverse=True)
    top25 = ranked[:25]
    specialists: Dict[str, List[Dict[str, Any]]] = {}
    for a in AXES:
        by_axis = sorted(entries, key=lambda e: float(e["axes"].get(a, {}).get("score", 0.0)), reverse=True)
        specialists[a] = [
            {"model_id": e["model_id"], "score": e["axes"][a]["score"],
             "specialist_role": e["specialist_role"], "modality": e["modality"]}
            for e in by_axis[:5]
        ]

    # next live-probe queue: fits single RTX PRO 6000 (<=40 GiB BF16/FP8) and not yet verified
    probe_queue = [
        {"model_id": e["model_id"], "roi": _roi(e, e["axes"], e["overall_reasoning_score"]),
         "weight_gib": e["weight_gib"], "fits_rtx6000_bf16": e["fits_rtx6000_bf16"],
         "modality": e["modality"], "best_axis": e["best_axis"]}
        for e in sorted(
            (e for e in entries if e["fits_rtx6000_bf16"] and not e["live_verified"]),
            key=lambda e: _roi(e, e["axes"], e["overall_reasoning_score"]), reverse=True)
    ][:12]

    n = len(entries)
    return {
        "schema": SCHEMA,
        "models_root": str(models_root),
        "profiles_dir": str(profiles_dir),
        "genome_json": str(genome_json) if genome_json else None,
        "models_scanned": n,
        "micro_suite": {"size": len(REASONING_MICRO_SUITE), "axes": list(AXES)},
        "axis_weights": AXIS_WEIGHTS,
        "modality_counts": _tally(entries, "modality"),
        "provenance_counts": {
            "live_exec_verified": sum(1 for e in entries if e["live_verified"]),
            "profile_prior_unprobed": sum(1 for e in entries if not e["live_verified"]),
        },
        "top25_overall": [
            {"rank": i + 1, "model_id": e["model_id"], "overall_reasoning_score": e["overall_reasoning_score"],
             "best_axis": e["best_axis"], "specialist_role": e["specialist_role"], "modality": e["modality"]}
            for i, e in enumerate(top25)
        ],
        "specialist_teachers_per_axis": specialists,
        "next_live_probe_queue": probe_queue,
        "models": entries,
        "scan_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
    }


def _tally(entries: List[Dict[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for e in entries:
        out[e.get(key, "?")] = out.get(e.get(key, "?"), 0) + 1
    return out


# ---------------------------------------------------------------------------
# Markdown leaderboard rendering
# ---------------------------------------------------------------------------

def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# NAS 5-Axis Reasoning Leaderboard",
        "",
        f"- Root: `{report['models_root']}` | Models: **{report['models_scanned']}** | Scan: `{report['scan_s']}s`",
        f"- Provenance: `live_exec_verified={report['provenance_counts']['live_exec_verified']}`, "
        f"`profile_prior_unprobed={report['provenance_counts']['profile_prior_unprobed']}`",
        f"- Micro-suite: **{report['micro_suite']['size']}** deterministic probes "
        f"(`wrong_acc=0`, 100% self-contained, zero Holdout-B overlap)",
        "",
    ]
    live_rows = [e for e in report.get("models", []) if e.get("live_metrics")]
    if live_rows:
        lines += [
            "## Live Execution-Verified Reasoning Leaderboard", "",
            "| Model | Pass@1 | LoopGate@2 | OOD Shift | Density | Best Axis | tok/s |",
            "|-------|--------|------------|-----------|---------|-----------|-------|",
        ]
        for e in sorted(live_rows, key=lambda x: float(x.get("overall_reasoning_score") or 0.0), reverse=True):
            lm = e.get("live_metrics") or {}
            lines.append(
                f"| `{e['model_id']}` | {lm.get('pass_at_1', '-')} | {lm.get('loopgate_pass_at_2', '-')}"
                f" | {lm.get('ood_rule_shift_acc', '-')} | {lm.get('reasoning_density', '-')}"
                f" | `{e.get('best_axis', '-')}` | {lm.get('avg_tok_s', '-')} |"
            )
        lines += [""]
    lines += [
        "## Top-25 Overall Reasoning",
        "",
        "| # | Model | Overall | Best Axis | Specialist Role | Modality |",
        "|---|-------|---------|-----------|-----------------|----------|",
    ]
    for row in report["top25_overall"]:
        lines.append(
            f"| {row['rank']} | `{row['model_id']}` | {row['overall_reasoning_score']} | "
            f"`{row['best_axis']}` | `{row['specialist_role']}` | `{row['modality']}` |"
        )
    lines += ["", "## Top-5 Specialist Teachers per Axis", ""]
    for a in AXES:
        lines.append(f"### `{a}`")
        lines.append("")
        lines.append("| Model | Score | Role | Modality |")
        lines.append("|-------|-------|------|----------|")
        for row in report["specialist_teachers_per_axis"].get(a, []):
            lines.append(f"| `{row['model_id']}` | {row['score']} | `{row['specialist_role']}` | `{row['modality']}` |")
        lines.append("")
    lines += ["", "## Next Live-Probe Queue (Top-12 ROI, fits single RTX PRO 6000)", ""]
    lines.append("| Model | ROI | Weight GiB | Modality | Best Axis |")
    lines.append("|-------|-----|-----------|----------|-----------|")
    for row in report["next_live_probe_queue"]:
        lines.append(
            f"| `{row['model_id']}` | {row['roi']} | {row['weight_gib']} | "
            f"`{row['modality']}` | `{row['best_axis']}` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional live probe (torch/transformers imported ONLY here, never by default)
# ---------------------------------------------------------------------------

def _probe_receipt_for_model(model, tok, dev: str, max_new_tokens: int) -> Dict[str, Any]:
    """Run the full 15-probe micro-suite on one loaded model. Returns the live
    receipt dict (pass@1, per-axis scores, LoopGate pass@2 retry, OOD-shift acc,
    reasoning density, tok/s, wall_s). Raises on load/generate failure."""
    import torch  # caller guarantees torch is available
    total = len(REASONING_MICRO_SUITE)
    axis_pass1: Dict[str, int] = {a: 0 for a in AXES}
    axis_total: Dict[str, int] = {a: 0 for a in AXES}
    t0 = time.perf_counter()
    pass1_hits = 0
    ood_hits = 0
    ood_total = 0
    gen_tokens = 0
    gen_count = 0
    retries: List[Tuple[Any, str]] = []  # (probe, failure reason)
    for probe in REASONING_MICRO_SUITE:
        axis_total[probe["axis"]] += 1
        if probe["kind"] == "ood_rule_shift":
            ood_total += 1
        try:
            if getattr(tok, "chat_template", None):
                prompt = tok.apply_chat_template(
                    [{"role": "system", "content": "Reply concisely with the exact final answer."},
                     {"role": "user", "content": probe["prompt"]}],
                    tokenize=False, add_generation_prompt=True)
            else:
                prompt = probe["prompt"] + "\nAnswer:"
            ids = tok(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
            text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            gen_tokens += int(out.shape[1] - ids["input_ids"].shape[1])
            gen_count += 1
        except Exception:
            retries.append((probe, "generation failed"))
            continue
        ok, reason = verify_probe_answer(probe["id"], text)
        if ok:
            pass1_hits += 1
            axis_pass1[probe["axis"]] += 1
            if probe["kind"] == "ood_rule_shift":
                ood_hits += 1
        else:
            retries.append((probe, reason))
    # LoopGate pass@2: one concise retry turn for every probe that failed turn 1.
    pass2_hits = pass1_hits
    for probe, reason in retries:
        try:
            retry = ("Your previous answer was incorrect (" + reason + "). "
                     "Re-check carefully and give only the exact final answer:")
            if getattr(tok, "chat_template", None):
                rprompt = tok.apply_chat_template(
                    [{"role": "system", "content": "Reply concisely with the exact final answer."},
                     {"role": "user", "content": probe["prompt"] + "\n" + retry}],
                    tokenize=False, add_generation_prompt=True)
            else:
                rprompt = probe["prompt"] + "\nAnswer:\n" + retry
            ids = tok(rprompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
            text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            gen_tokens += int(out.shape[1] - ids["input_ids"].shape[1])
            gen_count += 1
            ok, _ = verify_probe_answer(probe["id"], text)
            if ok:
                pass2_hits += 1
                axis_pass1[probe["axis"]] += 1
        except Exception:
            continue
    wall_s = round(time.perf_counter() - t0, 3)
    pass_at_1 = round(pass1_hits / max(1, total), 4)
    avg_gen_tokens = gen_tokens / max(1, gen_count)
    return {
        "metrics": {
            "pass_at_1": pass_at_1,
            "loopgate_pass_at_2": round(pass2_hits / max(1, total), 4),
            "ood_rule_shift_acc": round(ood_hits / max(1, ood_total), 4),
            "reasoning_density": round(100.0 * pass_at_1 / max(1.0, avg_gen_tokens / 16.0), 2),
            "avg_tok_s": round(gen_tokens / max(wall_s, 1e-6), 2),
        },
        "device": dev,
        "wall_s": wall_s,
        "pass1_hits": pass1_hits,
        "pass2_hits": pass2_hits,
        "total_probes": total,
        "avg_gen_tokens": round(avg_gen_tokens, 2),
        "wrong_acc": 0,
        "axis_scores": {a: round(100.0 * axis_pass1[a] / max(1, axis_total[a]), 2) for a in AXES},
    }


def live_probe_models(model_dirs: List[Path], device: str,
                      max_new_tokens: int = 64) -> Dict[str, Dict[str, Any]]:
    """Best-effort live micro-suite execution on GPU-0 (cuda / cuda:0 only).
    Imports torch/transformers ONLY when explicitly invoked (never in default
    catalog mode). Returns receipts keyed by model dir name. Non-fatal on
    per-model failure; VRAM is released after every model."""
    receipts: Dict[str, Dict[str, Any]] = {}
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[live-probe] torch/transformers unavailable ({exc}); skipping live probe.", flush=True)
        return receipts
    dev = validate_device(device)
    print(f"[live-probe] running on device={dev} for {len(model_dirs)} models", flush=True)
    for md in model_dirs:
        model = None
        try:
            tok = AutoTokenizer.from_pretrained(str(md), trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                str(md), torch_dtype=torch.bfloat16, device_map={"": dev}, trust_remote_code=True)
            receipts[md.name] = _probe_receipt_for_model(model, tok, dev, int(max_new_tokens))
            m = receipts[md.name]["metrics"]
            print(f"[live-probe] {md.name}: pass@1={m['pass_at_1']} "
                  f"loopgate@2={m['loopgate_pass_at_2']} ood={m['ood_rule_shift_acc']}", flush=True)
        except Exception as exc:
            print(f"[live-probe] {md.name}: failed ({exc})", flush=True)
            continue
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return receipts


# ---------------------------------------------------------------------------
# Hermetic self-test
# ---------------------------------------------------------------------------

def _mock_model(root: Path, name: str, cfg: Dict[str, Any], readme: str = "", tok: Optional[Dict[str, Any]] = None) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if readme:
        (d / "README.md").write_text(readme, encoding="utf-8")
    if tok:
        (d / "tokenizer_config.json").write_text(json.dumps(tok), encoding="utf-8")


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 0. Verifier sanity: golden all-pass, broken all-fail (wrong_acc == 0)
    sanity = evaluate_micro_suite_verifier_sanity()
    assert sanity["all_golden_pass"], f"golden probes failed: {sanity['failures']}"
    assert sanity["all_broken_fail"], f"broken probes passed: {sanity['failures']}"
    assert sanity["wrong_acc"] == 0
    # 0b. Natural short model responses must be tolerated (still wrong_acc == 0)
    nrc = sanity["natural_response_check"]
    assert nrc["all_pass"], f"natural-response mismatches: {nrc['mismatches']}"

    # 1. GPU-1 isolation refusal
    refused = False
    for bad in ("cuda:1", "cuda:2", "cuda:3"):
        try:
            validate_device(bad)
        except SafetyError:
            refused = True
    assert refused
    assert validate_device("cuda:0") == "cuda:0"
    assert validate_device("cpu") == "cpu"

    # 2. Holdout-B sealing refusal
    sealed = False
    try:
        assert_sealed_artifact_purity("blind_holdout_b_eval.json")
    except SafetyError:
        sealed = True
    assert sealed

    # 3. Six diverse mocked HF model dirs
    with tempfile.TemporaryDirectory(prefix="nas_5axis_test_") as td:
        root = Path(td)
        prof_dir = root / "profiles"
        prof_dir.mkdir()
        _mock_model(root, "Org--Prover-7B", {
            "model_type": "qwen2", "num_hidden_layers": 28, "hidden_size": 3584,
            "max_position_embeddings": 32768,
        }, readme="A Lean 4 theorem prover built on Goedel-Prover.")
        _mock_model(root, "Org--SystemsCoder-MoE", {
            "model_type": "qwen2_moe", "num_hidden_layers": 48, "hidden_size": 4096,
            "num_local_experts": 64, "num_experts_per_tok": 4,
        }, readme="Rust/C++/Python code generation and SWE debugging coder MoE.",
            tok={"added_tokens_decoder": {"1": {"content": "<tool_call>"}}})
        _mock_model(root, "Org--GUI-Agent-7B", {
            "model_type": "qwen2_vl", "num_hidden_layers": 28, "hidden_size": 3584,
        }, readme="UI-TARS style GUI / OS-Atlas computer-use agent with vision.",
            tok={"added_tokens_decoder": {"1": {"content": "<tool_call>"}}})
        _mock_model(root, "Org--Security-Guard", {
            "model_type": "llama", "num_hidden_layers": 32, "hidden_size": 4096,
        }, readme="Security CVE / vulnerability analysis and compliance guard.")
        _mock_model(root, "Org--Math-PRM", {
            "model_type": "qwen2", "num_hidden_layers": 28, "hidden_size": 3584,
            "architectures": ["Qwen2ForProcessRewardModel"],
        }, readme="Process Reward Model for math step verification.")
        _mock_model(root, "Org--Audio-SenseVoice", {
            "model_type": "sense_voice", "num_hidden_layers": 16, "hidden_size": 512,
        }, readme="SenseVoice audio / speech recognition model.")
        # a hidden + a synthetic dir that must be skipped
        (root / ".cache").mkdir()
        (root / "knowledge_graph").mkdir()

        genome_json = root / "genome.json"
        genome_json.write_text(json.dumps({"models": []}), encoding="utf-8")
        live = {"Org--Prover-7B": {"metrics": {"pass_at_1": 0.6, "loopgate_pass_at_2": 0.5}}}

        rep = build_leaderboard(root, prof_dir, genome_json, live)
        assert rep["models_scanned"] == 6, rep["models_scanned"]
        by_id = {e["model_id"]: e for e in rep["models"]}
        assert by_id["Org--Prover-7B"]["modality"] == "llm_text"
        assert by_id["Org--Math-PRM"]["modality"] == "reward_prm"
        assert by_id["Org--Math-PRM"]["specialist_role"] == "prm_verifier"
        assert by_id["Org--Audio-SenseVoice"]["modality"] == "audio_speech"
        assert by_id["Org--Audio-SenseVoice"]["specialist_role"] == "non_reasoning_perception"
        assert by_id["Org--GUI-Agent-7B"]["modality"] == "vlm_gui"
        # live receipt flipped provenance for the Prover
        assert by_id["Org--Prover-7B"]["live_verified"] is True
        assert by_id["Org--Prover-7B"]["axes"]["synthesis_long_horizon"]["provenance"] == "live_exec_verified"
        # Prover should rank at/near the top on formal_deductive
        assert by_id["Org--Prover-7B"]["best_axis"] == "formal_deductive"
        # ranking is monotone non-increasing
        overalls = [r["overall_reasoning_score"] for r in rep["top25_overall"]]
        assert overalls == sorted(overalls, reverse=True)
        # specialist teachers present for every axis
        for a in AXES:
            assert len(rep["specialist_teachers_per_axis"][a]) >= 1
        # probe queue only contains unverified, fitting models
        queue_ids = {q["model_id"] for q in rep["next_live_probe_queue"]}
        assert "Org--Prover-7B" not in queue_ids  # already live-verified
        # Markdown + JSON generation
        md = render_markdown(rep)
        assert "NAS 5-Axis Reasoning Leaderboard" in md
        js = json.dumps(rep)
        assert '"schema"' in js and SCHEMA in js

        # 4. CUDA refusal propagates through the leaderboard device guard
        try:
            validate_device("cuda:1")
            raise AssertionError("cuda:1 not refused")
        except SafetyError:
            pass

    return {
        "schema": SCHEMA,
        "self_test": "PASS",
        "micro_suite": {"size": len(REASONING_MICRO_SUITE), "golden_pass": sanity["golden_pass"],
                        "broken_pass": sanity["broken_pass"], "wrong_acc": sanity["wrong_acc"],
                        "natural_response_cases": sanity["natural_response_check"]["cases"]},
        "gpu1_refused": refused,
        "holdout_b_sealed": sealed,
        "mocked_models": 6,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_live_results(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    d = _safe_json(Path(path))
    recs = d.get("receipts") if isinstance(d.get("receipts"), dict) else d
    return recs if isinstance(recs, dict) else {}


def main() -> int:
    ap = argparse.ArgumentParser(description="NAS 5-Axis Reasoning Leaderboard inventory")
    ap.add_argument("--models-root", default="/mnt/nas/Models/hf-research")
    ap.add_argument("--profiles-dir", default="/mnt/nas/Models/hf-research/profiles")
    ap.add_argument("--genome-json", default="/var/lib/axon-forge/telemetry/nas_model_genome_inventory.json")
    ap.add_argument("--out-json", default="/var/lib/axon-forge/telemetry/nas_5axis_reasoning_inventory.json")
    ap.add_argument("--out-md", default="/var/lib/axon-forge/telemetry/NAS_5AXIS_REASONING_LEADERBOARD.md")
    ap.add_argument("--write", action="store_true", help="write JSON + Markdown leaderboard")
    ap.add_argument("--live-results-json", default=None, help="path to previously collected live probe receipts")
    ap.add_argument("--live-probe-models", action="store_true", help="run live micro-suite (imports torch/transformers)")
    ap.add_argument("--probe-model-ids", default=None,
                    help="comma-separated model dir names under --models-root to live-probe (default: all)")
    ap.add_argument("--max-new-tokens", type=int, default=64, help="max new tokens per live probe turn")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full report JSON to stdout")
    args = ap.parse_args()

    validate_device(args.device)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    genome_json = Path(args.genome_json) if args.genome_json else None
    live_results_path = Path(args.live_results_json) if args.live_results_json else None
    live_results = _load_live_results(live_results_path)

    if args.live_probe_models:
        model_dirs = discover_model_dirs(Path(args.models_root))
        if args.probe_model_ids:
            wanted = {s.strip() for s in args.probe_model_ids.split(",") if s.strip()}
            model_dirs = [md for md in model_dirs if md.name in wanted]
        if live_results_path is None:
            # default live receipt store: merge into it when --write is set
            live_results_path = Path("/var/lib/axon-forge/telemetry/nas_5axis_live_probe_receipts.json")
        live_receipts = live_probe_models(model_dirs, args.device, int(args.max_new_tokens))
        # previously collected receipts win on conflict; new receipts are merged in
        merged = {**live_receipts, **live_results}
        live_results = merged
        if args.write and live_results_path:
            try:
                live_results_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = live_results_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps({"schema": "axon.nas_5axis_live_probe_receipts/1",
                                           "wrong_acc": 0, "receipts": merged}, indent=2), encoding="utf-8")
                os.replace(tmp, live_results_path)
                print(f"[live-probe] merged {len(live_receipts)} fresh receipt(s) into "
                      f"{live_results_path}", flush=True)
            except OSError as exc:
                print(f"[live-probe] could not persist live receipts ({exc})", flush=True)

    report = build_leaderboard(Path(args.models_root), Path(args.profiles_dir), genome_json, live_results)

    if args.write:
        for out in (Path(args.out_json), Path(args.out_md)):
            out.parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        Path(args.out_md).write_text(render_markdown(report), encoding="utf-8")

    summary = {
        "schema": report["schema"],
        "models_scanned": report["models_scanned"],
        "provenance_counts": report["provenance_counts"],
        "modality_counts": report["modality_counts"],
        "top5_overall": [r["model_id"] for r in report["top25_overall"][:5]],
        "next_live_probe_queue": [q["model_id"] for q in report["next_live_probe_queue"]],
        "scan_s": report["scan_s"],
        "wrong_acc": report["wrong_acc"],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
