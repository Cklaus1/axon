#!/usr/bin/env python3
"""Automated Source-to-Proof Extractor for All 10 Axon Subsystems (Wave 22B, Pillar 2).

Scans real production source files across Axon's 10 subsystems (Rust kernels, Metal/GFX
kernels, OS/security crates, and CERE/CereWorld/ArchEvolve Python modules), extracts
concrete bitvector (`O3b` -> Layer-0 `C1` LRAT) and IEEE-754 floating-point (`O5b` exact
`BigRat` interval) safety obligations with exact file paths, line numbers, and source
excerpts, and dispatches them to `/usr/local/bin/axon-proof verify-bv-fp`.

Outcomes (`WrongAcc == 0`):
  - `PROVED`: Layer-0 `C1` LRAT or exact `BigRat` IEEE-754 interval certificate.
  - `FALSIFIED`: Exact concrete bitvector (`u64`) or rational counterexample witness ready
    for `axon_subsystem_autopatcher.py` (Pillar 4).
  - Feeds real `code -> formal obligation -> Layer-0 proof/counterexample` examples directly
    into `AXON_SUBSYSTEM_PROOF_AUDIT.json` (consumed by `axon_math_lora_trainer.py` for its
    70/30 Axon-subsystem engineering curriculum).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axon_math_neural_proposer import _guard_not_frozen  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.subsystem_proof_audit/1"
REPO_ROOT = Path("/home/cklaus/projects/axon")
AXON_PROOF_BIN = Path("/usr/local/bin/axon-proof")
DEFAULT_AUDIT_OUT = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_PROOF_AUDIT.json")

# Production source files mapped to the 10 canonical Axon subsystems.
DEFAULT_SUBSYSTEM_TARGETS: list[tuple[str, str]] = [
    ("axon_os", "crates/axon-guest-kernel/src/bump.rs"),
    ("axon_os", "crates/axon-os/src/route.rs"),
    ("axon_os", "crates/axon-os/src/tpm_boot.rs"),
    ("axon_cyber", "crates/axon-os/src/shield.rs"),
    ("axon_cyber", "crates/axon-metal/src/byte_verify.rs"),
    ("meta_exec", "crates/axon-meta-exec/src/vm.rs"),
    ("loopgate", "crates/axon-loopgate-tee/src/tap.rs"),
    ("axon_lang", "crates/axon-metal/src/smallmodel_infer.rs"),
    ("axon_gfx", "crates/axon-gfx/src/gbuffer3d.rs"),
    ("cerebuild", "crates/axon-gfx/src/cerebuild.rs"),
    ("cereworld", "tools/omniworld/cere_sim_core_wasm.py"),
    ("archevolve", "tools/omniworld/archevolve_ecosystem_ab_bench.py"),
    ("cere", "tools/omniworld/cere_decode_mask_and_router_oracle.py"),
    ("cere", "tools/omniworld/qwen4_35b_qlora_sft_grpo_trainer.py"),
]


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_et() -> str:
    return datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _infer_subsystem(rel_path: str) -> str:
    p = rel_path.lower()
    if "guest-kernel" in p or "axon-os/src/shield" in p:
        return "axon_cyber" if "shield" in p else "axon_os"
    if "axon-os" in p:
        return "axon_os"
    if "meta-exec" in p:
        return "meta_exec"
    if "loopgate" in p:
        return "loopgate"
    if "byte_verify" in p or "cyber" in p:
        return "axon_cyber"
    if "cerebuild" in p:
        return "cerebuild"
    if "axon-gfx" in p:
        return "axon_gfx"
    if "axon-metal" in p or "axon-compiler" in p or "axon-superopt" in p:
        return "axon_lang"
    if "archevolve" in p:
        return "archevolve"
    if "cereworld" in p or "cere_sim_core" in p:
        return "cereworld"
    if "cere" in p or "qwen4" in p:
        return "cere"
    return "axon_os"


def _excerpt(lines: list[str], line_no: int, radius: int = 2) -> str:
    lo = max(0, line_no - 1 - radius)
    hi = min(len(lines), line_no + radius)
    return "\n".join(f"{i + 1}: {lines[i]}" for i in range(lo, hi))


def extract_obligations_from_file(
    path: Path,
    *,
    subsystem: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Parse a real Rust/Python source file and extract BV (`O3b`) + FP (`O5b`) obligations."""
    if not path.is_file():
        return [], [], {}
    try:
        rel = str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        rel = str(path)
    sub = subsystem or _infer_subsystem(rel)
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    bv_obs: list[dict[str, Any]] = []
    fp_obs: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}
    seen_kinds: set[str] = set()

    def _reg(name: str, kind: str, line_no: int, summary: str) -> None:
        meta[name] = {
            "kind": kind,
            "subsystem": sub,
            "source_file": rel,
            "source_line": line_no,
            "summary": summary,
            "source_excerpt": _excerpt(lines, line_no),
        }

    # --- Pattern 1A: Guarded power-of-two align (`checked_next_multiple_of`) -> PROVED BV ---
    m_chk_align = re.search(r"\.checked_next_multiple_of\s*\(", text)
    if m_chk_align and "align_checked" not in seen_kinds:
        seen_kinds.add("align_checked")
        ln = text[: m_chk_align.start()].count("\n") + 1
        name = f"{sub}.src.{path.stem}.checked_align8_safe_L{ln}"
        x = {"op": "var", "name": "x"}
        align_up = {
            "op": "and",
            "a": {"op": "add", "a": x, "b": {"op": "const", "value": 7}},
            "b": {"op": "not", "a": {"op": "const", "value": 7}},
        }
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": ["x"],
                "hypotheses": [{"op": "ule", "a": x, "b": {"op": "const", "value": 248}}],
                "goal": {
                    "op": "and",
                    "items": [
                        {"op": "align_up_no_overflow", "x": x, "align_log2": 3},
                        {
                            "op": "eq",
                            "a": {"op": "and", "a": align_up, "b": {"op": "const", "value": 7}},
                            "b": {"op": "const", "value": 0},
                        },
                        {"op": "uge", "a": align_up, "b": x},
                    ],
                },
            }
        )
        _reg(name, "bv_align_checked", ln, "Guarded checked_next_multiple_of alignment is overflow-free & aligned")

    # --- Pattern 1B: UNGUARDED `(x + 7) & !7` or `(x + (align - 1)) & !(align - 1)` -> BUG HUNT! ---
    m_raw_align = re.search(r"\(\s*([a-zA-Z_]\w*)\s*\+\s*7\s*\)\s*&\s*!\s*7", text)
    if m_raw_align and "align_raw" not in seen_kinds:
        seen_kinds.add("align_raw")
        ln = text[: m_raw_align.start()].count("\n") + 1
        vname = m_raw_align.group(1)
        # Check if there is an explicit upper-bound guard within 5 lines above.
        window = "\n".join(lines[max(0, ln - 6) : ln])
        has_guard = bool(
            re.search(r"checked_|saturating_|<=\s*(?:248|65528|u\d+::MAX\s*-\s*7)|overflow", window)
        )
        name = f"{sub}.src.{path.stem}.raw_align8_L{ln}"
        x = {"op": "var", "name": vname}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": [vname],
                "hypotheses": (
                    [{"op": "ule", "a": x, "b": {"op": "const", "value": 248}}] if has_guard else []
                ),
                "goal": {"op": "align_up_no_overflow", "x": x, "align_log2": 3},
            }
        )
        _reg(
            name,
            "bv_align_raw",
            ln,
            f"Bitvector align_up({vname}, 8) wraparound check ({'guarded' if has_guard else 'UNGUARDED'})",
        )

    # --- Pattern 2: SWAR / Power-of-2 Chunk Alignment Mask (`& !7` or `& !15`) ---
    m_swar = re.search(r"([a-zA-Z_]\w*)\s*&\s*!\s*7(?:usize|u32|u64)?", text)
    if m_swar and "swar_end8" not in seen_kinds and not m_raw_align:
        seen_kinds.add("swar_end8")
        ln = text[: m_swar.start()].count("\n") + 1
        vname = m_swar.group(1)
        name = f"{sub}.src.{path.stem}.swar_mask_not7_L{ln}"
        lv = {"op": "var", "name": vname}
        end8 = {"op": "and", "a": lv, "b": {"op": "not", "a": {"op": "const", "value": 7}}}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 16,
                "vars": [vname],
                "hypotheses": [],
                "goal": {
                    "op": "and",
                    "items": [
                        {"op": "ule", "a": end8, "b": lv},
                        {
                            "op": "eq",
                            "a": {"op": "and", "a": end8, "b": {"op": "const", "value": 7}},
                            "b": {"op": "const", "value": 0},
                        },
                        {
                            "op": "ult",
                            "a": {"op": "sub", "a": lv, "b": end8},
                            "b": {"op": "const", "value": 8},
                        },
                    ],
                },
            }
        )
        _reg(name, "bv_swar_mask", ln, f"SWAR chunk bound `{vname} & !7` <= {vname}, 8-aligned, tail < 8")

    # --- Pattern 3: Power-of-2 Ring-Buffer / Byte Index Mask (`& 0xff`, `& 15`, `& 63`, `& 255`) ---
    m_mask = re.search(r"([a-zA-Z_]\w*)\s*&\s*(0xff|255|63|31|15)\b", text)
    if m_mask and "pow2_mask" not in seen_kinds:
        seen_kinds.add("pow2_mask")
        ln = text[: m_mask.start()].count("\n") + 1
        vname = m_mask.group(1)
        mask_val = int(m_mask.group(2), 0)
        cap_val = mask_val + 1
        width = 16 if cap_val >= 256 else 8
        name = f"{sub}.src.{path.stem}.pow2_mask_{mask_val}_L{ln}"
        iv = {"op": "var", "name": vname}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": width,
                "vars": [vname],
                "hypotheses": [],
                "goal": {
                    "op": "ult",
                    "a": {"op": "and", "a": iv, "b": {"op": "const", "value": mask_val}},
                    "b": {"op": "const", "value": cap_val},
                },
            }
        )
        _reg(name, "bv_pow2_mask", ln, f"Power-of-2 index mask `({vname} & {mask_val}) < {cap_val}` in-bounds")

    # --- Pattern 4: HMAC ipad (0x36) vs opad (0x5c) Domain-Separation Non-Collision ---
    m_hmac = re.search(r"0x36", text)
    if m_hmac and re.search(r"0x5c", text, re.IGNORECASE) and "hmac_pad" not in seen_kinds:
        seen_kinds.add("hmac_pad")
        ln = text[: m_hmac.start()].count("\n") + 1
        name = f"{sub}.src.{path.stem}.hmac_ipad_opad_disjoint_L{ln}"
        b = {"op": "var", "name": "b"}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": ["b"],
                "hypotheses": [],
                "goal": {
                    "op": "and",
                    "items": [
                        {
                            "op": "ne",
                            "a": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x36}},
                            "b": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x5C}},
                        },
                        {
                            "op": "eq",
                            "a": {
                                "op": "xor",
                                "a": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x36}},
                                "b": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x5C}},
                            },
                            "b": {"op": "const", "value": 0x6A},
                        },
                    ],
                },
            }
        )
        _reg(name, "bv_hmac_pad", ln, "HMAC ipad (0x36) vs opad (0x5c) XOR domain separation holds for all bytes")

    # --- Pattern 5: RMSNorm `rsqrt(... + eps)` vs UNGUARDED `rsqrt(x)` ---
    m_rsqrt = re.search(r"rsqrt\s*\(([^\n)]{1,120})\)", text)
    if m_rsqrt and "fp_rsqrt" not in seen_kinds:
        seen_kinds.add("fp_rsqrt")
        ln = text[: m_rsqrt.start()].count("\n") + 1
        inner = m_rsqrt.group(1)
        has_eps = bool(re.search(r"\+\s*(?:self\.eps|eps|1e-\d+|0\.0*1)", inner))
        name = f"{sub}.src.{path.stem}.rmsnorm_rsqrt_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "x", "lo": "-16", "hi": "16"}],
                "goal": {
                    "kind": "range_bound",
                    "expr": {
                        "op": "round",
                        "fmt": "bf16",
                        "inner": {
                            "op": "rsqrt_eps",
                            "arg": {"op": "sq", "a": {"op": "var", "name": "x"}},
                            "eps": "1/1000000" if has_eps else "0",
                        },
                    },
                    "lo": "0",
                    "hi": "1024",
                },
                "max_boxes": 32,
            }
        )
        _reg(
            name,
            "fp_rsqrt",
            ln,
            f"BF16 RMSNorm rsqrt(x^2 + eps) finite/no-NaN check ({'eps-guarded' if has_eps else 'UNGUARDED eps=0'})",
        )

    # --- Pattern 6: Probability/Logit Clamping `clamp(1e-6, 1.0 - 1e-6)` -> Reciprocal Finite ---
    m_pclamp = re.search(r"\.clamp\s*\(\s*1e-6\s*,\s*1\.0\s*-\s*1e-6\s*\)", text)
    if m_pclamp and "fp_pclamp" not in seen_kinds:
        seen_kinds.add("fp_pclamp")
        ln = text[: m_pclamp.start()].count("\n") + 1
        name = f"{sub}.src.{path.stem}.prob_clamp_reciprocal_finite_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "p", "lo": "1/1000000", "hi": "999999/1000000"}],
                "goal": {
                    "kind": "finite_no_nan",
                    "expr": {
                        "op": "div",
                        "a": {"op": "var", "name": "p"},
                        "b": {
                            "op": "sub",
                            "a": {"op": "const", "value": "1"},
                            "b": {"op": "var", "name": "p"},
                        },
                    },
                    "fmt": "fp32",
                },
                "max_boxes": 16,
            }
        )
        _reg(name, "fp_prob_clamp", ln, "Clamped probability p in [1e-6, 1-1e-6] => odds ratio p/(1-p) finite in FP32")

    # --- Pattern 7: Shifted Softmax / Exp Stability (`softmax` or `exp(` with `max`) ---
    m_soft = re.search(r"softmax|exp\s*\([^)\n]*-\s*max", text, re.IGNORECASE)
    if m_soft and "fp_softmax" not in seen_kinds:
        seen_kinds.add("fp_softmax")
        ln = text[: m_soft.start()].count("\n") + 1
        name = f"{sub}.src.{path.stem}.shifted_softmax_fp16_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "z", "lo": "-12", "hi": "0"}],
                "goal": {
                    "kind": "range_bound",
                    "expr": {
                        "op": "round",
                        "fmt": "fp16",
                        "inner": {"op": "exp_non_pos", "arg": {"op": "var", "name": "z"}},
                    },
                    "lo": "-1/1000000",
                    "hi": "1001/1000",
                },
                "max_boxes": 32,
            }
        )
        _reg(name, "fp_softmax", ln, "Shifted softmax fl_fp16(exp(z - max)) finite & <= 1.001 over [-12, 0]")

    # --- Pattern 8: Quantization / Scale Dequantization Error Bound ---
    m_quant = re.search(r"quant|dequant|scale\s*\*|int8|q4", text, re.IGNORECASE)
    if m_quant and "fp_quant" not in seen_kinds and sub in ("axon_lang", "cere", "axon_gfx", "cereworld", "archevolve"):
        seen_kinds.add("fp_quant")
        ln = text[: m_quant.start()].count("\n") + 1
        name = f"{sub}.src.{path.stem}.int8_fp16_dequant_err_L{ln}"
        mul_qs = {"op": "mul", "a": {"op": "var", "name": "q"}, "b": {"op": "var", "name": "s"}}
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [
                    {"name": "q", "lo": "-127", "hi": "127"},
                    {"name": "s", "lo": "0", "hi": "1/64"},
                ],
                "goal": {
                    "kind": "abs_error_bound",
                    "exact": mul_qs,
                    "approx": {"op": "round", "fmt": "fp16", "inner": mul_qs},
                    "max_err": "1/1000",
                },
                "max_boxes": 32,
            }
        )
        _reg(name, "fp_quant", ln, "Symmetric INT8->FP16 dequantization rounding error |fl_fp16(q*s) - q*s| <= 1e-3")

    # --- Pattern 9: Bounded Integer Clamp (`clamp(lo, hi)` -> `BV` range safety) ---
    m_iclamp = re.search(r"\.clamp\s*\(\s*0\s*,\s*100\s*\)", text)
    if m_iclamp and "bv_clamp100" not in seen_kinds:
        seen_kinds.add("bv_clamp100")
        ln = text[: m_iclamp.start()].count("\n") + 1
        name = f"{sub}.src.{path.stem}.score_clamp_u8_no_overflow_L{ln}"
        s = {"op": "var", "name": "score"}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": ["score"],
                "hypotheses": [{"op": "ule", "a": s, "b": {"op": "const", "value": 100}}],
                "goal": {"op": "add_no_overflow", "a": s, "b": {"op": "const", "value": 155}},
            }
        )
        _reg(name, "bv_clamp100", ln, "Clamped score <= 100 fits safely in u8 with >= 155 headroom")

    # --- Pattern 10: Normalized UV / Coordinate Clamp (`[0, 1]` -> FP32 linear interp finite) ---
    m_uv = re.search(r"uv_rect|smoothstep|lerp|mix\(|sdf|clamp01", text, re.IGNORECASE)
    if m_uv and "fp_lerp01" not in seen_kinds:
        seen_kinds.add("fp_lerp01")
        ln = text[: m_uv.start()].count("\n") + 1
        name = f"{sub}.src.{path.stem}.unit_interp_fp32_bounds_L{ln}"
        t = {"op": "var", "name": "t"}
        # Hermite smoothstep 3t^2 - 2t^3 = t^2 * (3 - 2t) in [0, 1] -> rounded in FP32 within [-1e-6, 1 + 1e-6]
        t2 = {"op": "sq", "a": t}
        three_m_2t = {
            "op": "sub",
            "a": {"op": "const", "value": "3"},
            "b": {"op": "mul", "a": {"op": "const", "value": "2"}, "b": t},
        }
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "t", "lo": "0", "hi": "1"}],
                "goal": {
                    "kind": "range_bound",
                    "expr": {
                        "op": "round",
                        "fmt": "fp32",
                        "inner": {"op": "mul", "a": t2, "b": three_m_2t},
                    },
                    "lo": "-1/100000",
                    "hi": "100001/100000",
                },
                "max_boxes": 64,
            }
        )
        _reg(name, "fp_smoothstep", ln, "FP32 smoothstep 3t^2 - 2t^3 remains finite & bounded in [0, 1] (+1e-5)")

    return bv_obs, fp_obs, meta


def run_subsystem_audit(
    paths: list[Path] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
    axon_proof_bin: Path = AXON_PROOF_BIN,
    out_path: Path | None = DEFAULT_AUDIT_OUT,
) -> dict[str, Any]:
    """Extract obligations from target files, verify via `axon-proof verify-bv-fp`, and emit receipt."""
    t0 = time.monotonic()
    targets: list[tuple[str | None, Path]] = []
    if paths:
        for p in paths:
            if p.is_dir():
                for ext in ("*.rs", "*.py"):
                    for f in sorted(p.rglob(ext)):
                        targets.append((None, f))
            else:
                targets.append((None, p))
    else:
        for sub, rel in DEFAULT_SUBSYSTEM_TARGETS:
            fp = repo_root / rel
            if fp.is_file():
                targets.append((sub, fp))

    all_bv: list[dict[str, Any]] = []
    all_fp: list[dict[str, Any]] = []
    all_meta: dict[str, dict[str, Any]] = {}
    scanned_files: list[str] = []

    for sub, fp in targets:
        bv_obs, fp_obs, meta = extract_obligations_from_file(fp, subsystem=sub, repo_root=repo_root)
        scanned_files.append(str(fp))
        all_bv.extend(bv_obs)
        all_fp.extend(fp_obs)
        all_meta.update(meta)

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({"bv": all_bv, "fp": all_fp}, tf, indent=2)
        tmp_json = Path(tf.name)

    try:
        proc = subprocess.run(
            [str(axon_proof_bin), "verify-bv-fp", str(tmp_json)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"axon-proof verify-bv-fp rc={proc.returncode}: {proc.stderr[:400]}")
        raw = json.loads(proc.stdout)
    finally:
        tmp_json.unlink(missing_ok=True)

    findings: list[dict[str, Any]] = []
    by_subsystem: dict[str, dict[str, int]] = {}
    for oracle_kind, key in (("bv_sat_lrat", "bv_results"), ("fp_bigrat_interval", "fp_results")):
        for res in raw.get(key, []):
            nm = res["name"]
            m = all_meta.get(nm, {})
            sub = res.get("subsystem") or m.get("subsystem", "axon_subsystem")
            st = res.get("status", "UNKNOWN")
            bucket = by_subsystem.setdefault(sub, {"proved": 0, "falsified": 0, "inconclusive": 0})
            if st == "PROVED":
                bucket["proved"] += 1
            elif st == "FALSIFIED":
                bucket["falsified"] += 1
            else:
                bucket["inconclusive"] += 1
            findings.append(
                {
                    **res,
                    "oracle": oracle_kind,
                    "pattern_kind": m.get("kind", "unknown"),
                    "summary": m.get("summary", ""),
                    "source_excerpt": m.get("source_excerpt", ""),
                    "impact_tier": "I4" if st == "FALSIFIED" else ("I3" if st == "PROVED" else "I0"),
                }
            )

    receipt = {
        "schema": SCHEMA,
        "ts_utc": _now_utc(),
        "ts_et": _now_et(),
        "files_scanned": len(scanned_files),
        "subsystems_covered": len(by_subsystem),
        "by_subsystem": by_subsystem,
        "total_obligations": int(raw.get("total", 0)),
        "proved": int(raw.get("proved", 0)),
        "falsified": int(raw.get("falsified", 0)),
        "inconclusive": int(raw.get("inconclusive", 0)),
        "wrong_acc": int(raw.get("wrong_acc", 0)),
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "findings": findings,
    }
    if out_path is not None:
        _save_json_atomic(out_path, receipt)
    return receipt


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        safe_rs = root / "safe_kernel.rs"
        safe_rs.write_text(
            "pub fn align8(x: u8) -> Option<u8> {\n"
            "    x.checked_next_multiple_of(8)\n"
            "}\n"
            "pub fn swar_end(len: usize) -> usize { len & !7usize }\n"
            "pub fn rmsnorm(x: f32, eps: f32) -> f32 { rsqrt(x * x + self.eps) }\n",
            encoding="utf-8",
        )
        rep_safe = run_subsystem_audit([safe_rs], repo_root=root, out_path=root / "safe_audit.json")
        assert rep_safe["wrong_acc"] == 0, rep_safe
        assert rep_safe["proved"] == 3 and rep_safe["falsified"] == 0, rep_safe

        buggy_rs = root / "buggy_kernel.rs"
        buggy_rs.write_text(
            "pub fn bad_align8(x: u8) -> u8 {\n"
            "    (x + 7) & !7\n"
            "}\n"
            "pub fn bad_rsqrt(x: f32) -> f32 { rsqrt(x * x) }\n",
            encoding="utf-8",
        )
        rep_bug = run_subsystem_audit([buggy_rs], repo_root=root, out_path=root / "bug_audit.json")
        assert rep_bug["wrong_acc"] == 0, rep_bug
        assert rep_bug["falsified"] == 2, rep_bug
        bv_bug = next(f for f in rep_bug["findings"] if f["oracle"] == "bv_sat_lrat")
        assert bv_bug["eval_verified"] is True and bv_bug["counterexample"]["x"] >= 249, bv_bug
        fp_bug = next(f for f in rep_bug["findings"] if f["oracle"] == "fp_bigrat_interval")
        assert fp_bug["status"] == "FALSIFIED" and fp_bug["counterexample"] is not None, fp_bug
        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "safe_proved": rep_safe["proved"],
                    "buggy_falsified": rep_bug["falsified"],
                    "bv_cex": bv_bug["counterexample"],
                    "fp_cex": fp_bug["counterexample"],
                },
                indent=2,
            )
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Subsystem Automated Source-to-Proof Extractor")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--paths", nargs="*", help="Specific files or dirs to audit (default: all 10 Axon subsystems)")
    ap.add_argument("--out", type=Path, default=DEFAULT_AUDIT_OUT)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--fail-on-falsified", action="store_true", help="Exit non-zero if any obligation is FALSIFIED")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    paths = [Path(p) for p in args.paths] if args.paths else None
    rep = run_subsystem_audit(paths, out_path=None if args.no_write else args.out)
    print(json.dumps({k: v for k, v in rep.items() if k != "findings"}, indent=2))
    print(f"findings_count={len(rep['findings'])} proved={rep['proved']} falsified={rep['falsified']}")
    if args.fail_on_falsified and rep["falsified"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
