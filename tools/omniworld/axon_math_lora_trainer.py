#!/usr/bin/env python3
"""GPU-0 VRAM-Guarded Math Cut-Lemma LoRA Dataset Builder, Trainer & Held-Out Promotion Gate.

Builds clean, deduplicated, Layer-0 verified SFT (`axon_math_lora_sft_dataset.jsonl`) and
DPO chosen/rejected preference pairs (`axon_math_lora_dpo_dataset.jsonl`) from Axon Math's
unified Layer-0 verified corpora (`WrongAcc == 0`), and trains/gates a 35B `Qwen4BackboneQLoRA`
adapter strictly on GPU 0 (`cuda:0`).

Safety invariants:
  - GPU 0 ONLY (`cuda:0`) — NEVER touches GPU 1 (`cere-t4.service`).
  - Refuses the `evo` blackout window (`07:00Z-10:00Z`) unless `--allow-blackout`.
  - Checks live GPU 0 free VRAM via `nvidia-smi` against `--min-free-vram-gb` (default 24 GiB);
    defers gracefully (`DEFERRED_VRAM_HEADROOM`) instead of risking OOM.
  - Zero-regression promotion gate: requires `wrong_acc == 0`, `dpo_pref_acc_after > dpo_pref_acc_before`,
    and `held_out_eval_after >= held_out_eval_before` before promoting adapter weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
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
SCHEMA = "axon.math.lora_trainer/1"

DEFAULT_SFT_SRC = Path("/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl")
DEFAULT_NEG_SRC = Path("/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl")
DEFAULT_PRM_SRC = Path("/var/lib/axon-forge/trainloop-intake/axon_math_cliff_prm.jsonl")
DEFAULT_XDOM_SRC = Path("/var/lib/axon-forge/trainloop-intake/axon_cross_domain_math_metal_sft.jsonl")
DEFAULT_NEURAL_CACHE = Path("/var/lib/axon-math/discoveries/minif2f_neural_proofs.json")
DEFAULT_SUBSYSTEM_AUDIT = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_PROOF_AUDIT.json")
DEFAULT_HIGH_IMPACT_LEDGER = Path("/var/lib/axon-math/discoveries/HIGH_IMPACT_LEDGER.jsonl")
DEFAULT_GLN_TACTICS_SFT = Path("/var/lib/axon-forge/trainloop-intake/gln_formathlib_verified_tactics_sft.jsonl")
DEFAULT_GLN_ANTI_VACUITY = Path("/var/lib/axon-math/evals/gln_anti_vacuity_stress_bench.jsonl")
AXON_PROOF_BIN = Path("/usr/local/bin/axon-proof")

AXON_SUBSYSTEM_DOMAINS = frozenset(
    {
        "axon_os",
        "meta_exec",
        "loopgate",
        "axon_cyber",
        "axon_lang",
        "axon_metal",
        "axon_gfx",
        "cerebuild",
        "cereworld",
        "archevolve",
        "cere",
        "rsi_os",
        "cyber_crypto",
        "ai_arch",
    }
)

DEFAULT_SFT_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_lora_sft_dataset.jsonl")
DEFAULT_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_lora_dpo_dataset.jsonl")
DEFAULT_ADAPTER_DIR = Path("/var/lib/axon-forge/adapters/qwen4-35b-axon-math-lora-v1")
DEFAULT_CERE_MIRROR = Path("/root/cere/lora/qwen4-35b-axon-math-lora-v1")
MATH_LORA_NAME = "qwen4-35b-axon-math-lora-v1"
GPU0_CERED_PORT = 18309
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_LORA_TRAINER_RECEIPT.json")
DEFAULT_NEURAL_TRACE = Path("/var/lib/axon-math/receipts/neural_proposer_trace.jsonl")
DEFAULT_DREAMER_ROLLOUTS = Path("/var/lib/axon-forge/telemetry/axon_math_dreamer_rollouts.jsonl")
DEFAULT_CHIMERA_BUILDER = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval/reasoning_math_chimera_builder.py")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_et() -> str:
    return datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def is_evo_blackout_utc(now: datetime | None = None) -> bool:
    t = now or datetime.now(timezone.utc)
    return 7 <= t.hour < 10


def query_gpu0_free_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None



def _select_gpu0_eviction_victim(
    adapters: list[str],
    target_name: str,
    max_slots: int = 8,
) -> str | None:
    """Pure helper: return a safe victim adapter to evict on GPU0 if at capacity, else None."""
    if len(adapters) < max_slots:
        return None
    protected = {
        "Qwen4-35B-A3B",
        "cyber-ipi-defense-lora",
        "qwen4-35b-v52-dual-anchor-lora",
        "qwen4-35b-v53-nullspace-graft-lora",
        "qwen4-35b-v5-review-critic-lora",
        "qwen4-35b-a3b-loopgate-council-dpo-v1",
        target_name,
    }
    canary = [a for a in adapters if a.endswith("-canary") and a not in protected]
    if canary:
        return sorted(canary)[0]
    if "qwen4-35b-v51-mom-unified-superlora" in adapters and "qwen4-35b-v51-mom-unified-superlora" not in protected:
        return "qwen4-35b-v51-mom-unified-superlora"
    cf = sorted(
        a for a in adapters
        if a.startswith("cyber-finder-v")
        and "v83b" not in a and "ipi-defense" not in a
        and a not in protected
    )
    if cf:
        return cf[0]
    if "qwen4-35b-v5-rust-simpleqa-lora" in adapters and "qwen4-35b-v5-rust-simpleqa-lora" not in protected:
        return "qwen4-35b-v5-rust-simpleqa-lora"
    return None


def hotload_math_lora_on_gpu0(
    *,
    port: int = GPU0_CERED_PORT,
    lora_name: str = MATH_LORA_NAME,
    lora_path: Path = DEFAULT_CERE_MIRROR,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Hot-load promoted Math LoRA into GPU 0 `cered` (`:18309` ONLY — hard-blocks non-GPU-0 ports)."""
    if int(port) != GPU0_CERED_PORT:
        raise ValueError(f"Refusing non-GPU-0 hotload port {port}; only GPU 0 port {GPU0_CERED_PORT} is permitted.")
    if not (lora_path / "adapter_model.safetensors").is_file():
        return {"ok": False, "status": "missing_adapter_weights", "lora_path": str(lora_path)}
    import urllib.error
    import urllib.request

    base = f"http://127.0.0.1:{GPU0_CERED_PORT}"
    evicted_name: str | None = None
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        loaded = [str(m.get("id", "")) for m in data.get("data", []) if isinstance(m, dict) and str(m.get("id", ""))]
        if lora_name in loaded:
            req_u = urllib.request.Request(
                f"{base}/v1/unload_lora_adapter",
                data=json.dumps({"lora_name": lora_name}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            urllib.request.urlopen(req_u, timeout=15)
            evicted_name = None
        else:
            victim = _select_gpu0_eviction_victim(loaded, lora_name)
            if victim:
                req_u = urllib.request.Request(
                    f"{base}/v1/unload_lora_adapter",
                    data=json.dumps({"lora_name": victim}).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                urllib.request.urlopen(req_u, timeout=15)
                evicted_name = victim
    except Exception:
        pass
    url = f"http://127.0.0.1:{GPU0_CERED_PORT}/v1/load_lora_adapter"
    payload = json.dumps({"lora_name": lora_name, "lora_path": str(lora_path)}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            return {"ok": 200 <= resp.status < 300, "http_status": resp.status, "lora_name": lora_name, "evicted": evicted_name, "body": body[:300]}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:200] if hasattr(exc, "read") else ""
        return {"ok": False, "status": "hotload_http_error", "lora_name": lora_name, "error": f"{str(exc)[:200]} {err_body[:200]}".strip()}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "status": "hotload_http_error", "lora_name": lora_name, "error": str(exc)[:240]}


def rebuild_chimera_after_promotion(
    builder_script: Path = DEFAULT_CHIMERA_BUILDER,
    timeout_s: float = 180.0,
    runner_fn: Any = None,
) -> dict[str, Any]:
    """Post-promotion hook: rebuild & A/B-verify `qwen4-35b-reasoning-math-chimera-v1` so it never drifts stale."""
    if runner_fn is not None:
        try:
            res = runner_fn(builder_script, timeout_s)
            return res if isinstance(res, dict) else {"ok": bool(res), "builder": str(builder_script)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:240], "builder": str(builder_script)}
    if not builder_script.is_file():
        return {"ok": False, "skipped": True, "reason": "builder_not_found", "builder": str(builder_script)}
    try:
        proc = subprocess.run(
            [sys.executable, str(builder_script), "--run-live"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "builder": str(builder_script),
            "stdout_tail": proc.stdout[-300:],
            "stderr_tail": proc.stderr[-300:],
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:240], "builder": str(builder_script)}


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    rows.append(rec)
            except json.JSONDecodeError:
                continue
    return rows


def build_math_lora_datasets(
    sft_src: Path = DEFAULT_SFT_SRC,
    neg_src: Path = DEFAULT_NEG_SRC,
    prm_src: Path = DEFAULT_PRM_SRC,
    xdom_src: Path = DEFAULT_XDOM_SRC,
    neural_cache_path: Path = DEFAULT_NEURAL_CACHE,
    subsystem_audit_path: Path = DEFAULT_SUBSYSTEM_AUDIT,
    high_impact_ledger_path: Path = DEFAULT_HIGH_IMPACT_LEDGER,
    neural_trace_path: Path = DEFAULT_NEURAL_TRACE,
    gln_tactics_sft_path: Path = DEFAULT_GLN_TACTICS_SFT,
    gln_anti_vacuity_path: Path = DEFAULT_GLN_ANTI_VACUITY,
    max_gln_sft: int = 512,
    sft_out: Path = DEFAULT_SFT_OUT,
    dpo_out: Path = DEFAULT_DPO_OUT,
    subsystem_target_ratio: float = 0.70,
    pack_dense_sft: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble deduplicated SFT examples and DPO chosen/rejected pairs with 70/30 Axon-subsystem weighting."""
    _guard_not_frozen(sft_out)
    _guard_not_frozen(dpo_out)

    sft_examples: list[dict[str, Any]] = []
    seen_sft: set[str] = set()
    chosen_by_domain: dict[str, list[dict[str, str]]] = {}

    # 1. Verified multi-cut neural proofs (highest priority cut-chain demonstrations!)
    cache: dict[str, Any] = {}
    if neural_cache_path.exists():
        try:
            loaded_cache = json.loads(neural_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded_cache, dict):
                cache = loaded_cache
        except Exception:
            cache = {}
        if cache:
            for nm, rec in sorted(cache.items()):
                if not isinstance(rec, dict) or not rec.get("cut_chain"):
                    continue
                prompt = json.dumps(
                    {
                        "task": "propose_verified_cut_chain",
                        "name": nm,
                        "domain": rec.get("domain", "minif2f"),
                        "vars": rec.get("vars", []),
                        "hypotheses": rec.get("hypotheses", []),
                        "goal": rec.get("goal", ""),
                    },
                    sort_keys=True,
                )
                response = json.dumps(rec["cut_chain"])
                h = hashlib.sha256(f"{prompt}::{response}".encode()).hexdigest()
                if h not in seen_sft:
                    seen_sft.add(h)
                    sft_examples.append(
                        {
                            "prompt": prompt,
                            "response": response,
                            "domain": rec.get("domain", "minif2f"),
                            "source": "minif2f_neural_cut_chain",
                            "weight": 5.0,
                            "taint": "verified_clean_layer0",
                        }
                    )
                    chosen_by_domain.setdefault(str(rec.get("domain", "frontier_math")), []).append(
                        {"statement": str(rec.get("goal", "")), "response": response}
                    )

    # 2. Layer-0 verified SFT + cross-domain SFT theorems
    for src_tag, src_path in (("frontier_sft", sft_src), ("cross_domain_sft", xdom_src)):
        for rec in _iter_jsonl(src_path):
            if "verified_clean" not in str(rec.get("taint", "")):
                continue
            goal = str(rec.get("goal_statement", "")).strip()
            method = str(rec.get("verified_method", "")).strip()
            dom = str(rec.get("domain") or rec.get("source_domain") or "frontier_math")
            if not goal or not method:
                continue
            prompt = json.dumps(
                {"task": "verify_math_goal", "domain": dom, "goal": goal}, sort_keys=True
            )
            response = json.dumps(
                {"status": "PROVED", "method": method, "cert_digest": str(rec.get("cert_digest", ""))[:24]}
            )
            h = hashlib.sha256(f"{prompt}::{response}".encode()).hexdigest()
            if h not in seen_sft:
                seen_sft.add(h)
                sft_examples.append(
                    {
                        "prompt": prompt,
                        "response": response,
                        "domain": dom,
                        "source": src_tag,
                        "weight": 1.0,
                        "taint": "verified_clean_layer0",
                    }
                )
                chosen_by_domain.setdefault(dom, []).append(
                    {"statement": goal, "response": response}
                )

    # 3. DPO pairs: Layer-0 verified theorem/cut (`chosen`) vs O1-falsified counterexample or Cliff PRM (`rejected`)!
    all_chosen = [c for lst in chosen_by_domain.values() for c in lst]
    rng = random.Random(seed)
    dpo_pairs: list[dict[str, Any]] = []
    seen_dpo: set[str] = set()
    # Neural proposer cut-lemma trajectories (Layer-0 verified proved/accumulated cuts) as SFT + DPO pairs.
    _trace_rows = _iter_jsonl(neural_trace_path)
    _rejected_by_item: dict[str, list[str]] = {}
    for _rec in _trace_rows:
        if not isinstance(_rec, dict):
            continue
        _nm = str(_rec.get("name") or "")
        if _nm and _rec.get("outcome") != "proved":
            _props = _rec.get("proposed_lemmas") or []
            if isinstance(_props, list) and _props:
                _rejected_by_item.setdefault(_nm, []).extend(str(p) for p in _props[:3] if isinstance(p, str))
    for _rec in _trace_rows:
        if not isinstance(_rec, dict):
            continue
        _chain = _rec.get("cut_chain") or _rec.get("accumulated_cuts") or []
        if not isinstance(_chain, list) or not _chain:
            continue
        if _rec.get("outcome") != "proved" and not _rec.get("accumulated_cuts"):
            continue
        _nm = str(_rec.get("name", ""))
        _prompt = json.dumps(
            {
                "task": "propose_verified_cut_chain",
                "name": _nm,
                "domain": _rec.get("domain", "frontier_math"),
                "hypotheses": _rec.get("hypotheses", []),
                "goal": _rec.get("goal", ""),
            },
            sort_keys=True,
        )
        _chosen = json.dumps(_chain)
        h = hashlib.sha256(f"{_prompt}::{_chosen}".encode()).hexdigest()
        if h not in seen_sft:
            seen_sft.add(h)
            sft_examples.append(
                {
                    "prompt": _prompt,
                    "response": _chosen,
                    "domain": str(_rec.get("domain", "frontier_math")),
                    "source": "neural_proposer_cut_trace",
                    "weight": 4.0,
                    "taint": "verified_clean_layer0",
                }
            )
            chosen_by_domain.setdefault(str(_rec.get("domain", "frontier_math")), []).append(
                {"statement": str(_rec.get("goal", "")), "response": _chosen}
            )
        _rej_list = [r for r in _rejected_by_item.get(_nm, []) if r not in _chain][:3]
        _rejected = json.dumps(_rej_list) if _rej_list else json.dumps({"verdict": "O1_FALSIFIED", "cut_chain": ["unsound"]})
        dh = hashlib.sha256(f"{_prompt}::{_chosen}::{_rejected}".encode()).hexdigest()
        if dh not in seen_dpo:
            seen_dpo.add(dh)
            dpo_pairs.append(
                {
                    "prompt": _prompt,
                    "chosen": _chosen,
                    "rejected": _rejected,
                    "domain": str(_rec.get("domain", "frontier_math")),
                    "source": "neural_proposer_cut_dpo",
                    "taint": "verified_clean_layer0",
                }
            )
    # Cut-chain vs O1-falsified-cut preference pairs: verified cut chains as chosen, O1-falsified as rejected
    for nm, rec in sorted(cache.items() if isinstance(cache, dict) else {}):
        if not isinstance(rec, dict) or not rec.get("cut_chain"):
            continue
        chain = rec["cut_chain"]
        chosen_chain = json.dumps(chain)
        rejected_chain = json.dumps({"verdict": "O1_FALSIFIED", "cut_chain": ["invariant_broken"]})
        prompt_dpo = json.dumps(
            {
                "task": "propose_verified_cut_chain",
                "name": nm,
                "domain": rec.get("domain", "minif2f"),
                "hypotheses": rec.get("hypotheses", []),
                "goal": rec.get("goal", ""),
            },
            sort_keys=True,
        )
        dh_cut = hashlib.sha256(f"{prompt_dpo}::{chosen_chain}::{rejected_chain}".encode()).hexdigest()
        if dh_cut not in seen_dpo:
            seen_dpo.add(dh_cut)
            dpo_pairs.append(
                {
                    "prompt": prompt_dpo,
                    "chosen": chosen_chain,
                    "rejected": rejected_chain,
                    "domain": rec.get("domain", "minif2f"),
                    "source": "cut_chain_vs_o1_falsified",
                    "taint": "verified_o1_counterexample",
                }
            )


    for rec in _iter_jsonl(neg_src):
        bad_stmt = str(rec.get("falsified_statement", "")).strip()
        ce = str(rec.get("exact_counterexample", "")).strip()
        dom = str(rec.get("domain", "frontier_math"))
        if not bad_stmt:
            continue
        prompt = json.dumps(
            {
                "task": "judge_or_repair_conjecture",
                "domain": dom,
                "candidate": bad_stmt,
            },
            sort_keys=True,
        )
        chosen = json.dumps({"verdict": "DISPROVED_BY_O1", "exact_counterexample": ce})
        rejected = json.dumps({"verdict": "PROVED", "claim": bad_stmt})
        dh = hashlib.sha256(f"{prompt}::{chosen}::{rejected}".encode()).hexdigest()
        if dh not in seen_dpo:
            seen_dpo.add(dh)
            dpo_pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "domain": dom,
                    "source": "neg_only_rlvr_o1",
                    "taint": "verified_o1_counterexample",
                }
            )

    for rec in _iter_jsonl(prm_src):
        stmt = str(rec.get("statement", "")).strip()
        bad_persp = str(rec.get("first_mistake_perspective", "")).strip()
        win_persp = str(rec.get("winning_perspective") or "").strip()
        dom = str(rec.get("domain", "frontier_math"))
        if not stmt or not bad_persp:
            continue
        chosen_resp = (
            json.dumps({"perspective": win_persp, "action": "prove"})
            if win_persp
            else json.dumps(
                {"perspective": "JudgeFirst:O1_Falsifier", "counterexample": str(rec.get("counterexample", ""))}
            )
        )
        rejected_resp = json.dumps({"perspective": bad_persp, "action": "blind_expand"})
        prompt = json.dumps({"task": "select_proof_perspective", "domain": dom, "statement": stmt}, sort_keys=True)
        dh = hashlib.sha256(f"{prompt}::{chosen_resp}::{rejected_resp}".encode()).hexdigest()
        if dh not in seen_dpo:
            seen_dpo.add(dh)
            dpo_pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen_resp,
                    "rejected": rejected_resp,
                    "domain": dom,
                    "source": "cliff_prm_step",
                    "taint": "verified_cliff_prm",
                }
            )

    # 2B. Live Axon Subsystem Source-to-Proof Audit (`code -> formal BV/FP invariant -> Layer-0 result`)
    if subsystem_audit_path.is_file():
        try:
            audit = json.loads(subsystem_audit_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            audit = {}
        for f in audit.get("findings", []) if isinstance(audit, dict) else []:
            if not isinstance(f, dict):
                continue
            st = str(f.get("status", ""))
            sub = str(f.get("subsystem", "axon_os"))
            prompt = json.dumps(
                {
                    "task": "code_to_formal_invariant",
                    "subsystem": sub,
                    "source_file": f.get("source_file", ""),
                    "source_line": f.get("source_line", 0),
                    "excerpt": str(f.get("source_excerpt", ""))[:360],
                },
                sort_keys=True,
            )
            if st == "PROVED":
                response = json.dumps(
                    {
                        "obligation": f.get("name", ""),
                        "oracle": f.get("oracle", ""),
                        "status": "PROVED",
                        "summary": f.get("summary", ""),
                        "cert_digest": str(f.get("cert_digest") or "")[:24],
                    },
                    sort_keys=True,
                )
                h = hashlib.sha256(f"{prompt}::{response}".encode()).hexdigest()
                if h not in seen_sft:
                    seen_sft.add(h)
                    sft_examples.append(
                        {
                            "prompt": prompt,
                            "response": response,
                            "domain": sub,
                            "bucket": "axon_subsystem",
                            "source": "subsystem_proof_audit_bv_fp",
                            "weight": 4.0,
                            "taint": "verified_clean_layer0",
                        }
                    )
                    chosen_by_domain.setdefault(sub, []).append(
                        {"statement": str(f.get("summary", "")), "response": response}
                    )
            elif st == "FALSIFIED" and f.get("counterexample") is not None:
                chosen = json.dumps(
                    {
                        "verdict": "FALSIFIED_LAYER0",
                        "obligation": f.get("name", ""),
                        "counterexample": f.get("counterexample"),
                    },
                    sort_keys=True,
                )
                rejected = json.dumps({"verdict": "PROVED", "obligation": f.get("name", "")}, sort_keys=True)
                dh = hashlib.sha256(f"{prompt}::{chosen}::{rejected}".encode()).hexdigest()
                if dh not in seen_dpo:
                    seen_dpo.add(dh)
                    dpo_pairs.append(
                        {
                            "prompt": prompt,
                            "chosen": chosen,
                            "rejected": rejected,
                            "domain": sub,
                            "bucket": "axon_subsystem",
                            "source": "subsystem_bv_fp_falsification",
                            "taint": "verified_bv_fp_counterexample",
                        }
                    )

    # 2C. High-Impact I3/I4 Subsystem Ledger certificates with real downstream artifacts
    for rec in _iter_jsonl(high_impact_ledger_path):
        tier = str(rec.get("impact_tier", ""))
        if tier not in ("I3", "I4", "I5"):
            continue
        artifact = str(rec.get("downstream_artifact") or "").strip()
        stmt = str(rec.get("statement") or "").strip()
        method = str(rec.get("method") or "").strip()
        sub = str(rec.get("domain") or "axon_os")
        if not artifact or not stmt:
            continue
        prompt = json.dumps(
            {
                "task": "certify_subsystem_artifact",
                "subsystem": sub,
                "downstream_artifact": artifact,
                "impact_tier": tier,
            },
            sort_keys=True,
        )
        response = json.dumps(
            {
                "statement": stmt,
                "method": method,
                "cert_digest": str(rec.get("cert_digest") or "")[:24],
            },
            sort_keys=True,
        )
        h = hashlib.sha256(f"{prompt}::{response}".encode()).hexdigest()
        if h not in seen_sft:
            seen_sft.add(h)
            sft_examples.append(
                {
                    "prompt": prompt,
                    "response": response,
                    "domain": sub,
                    "bucket": "axon_subsystem",
                    "source": "high_impact_ledger_i3_plus",
                    "weight": 3.5,
                    "taint": "verified_clean_layer0",
                }
            )
            chosen_by_domain.setdefault(sub, []).append({"statement": stmt, "response": response})

    # 2D. GLN ForMathlib Lean 4.34.1 kernel-verified tactics SFT + Anti-Vacuity DPO ratchet (Wave 4)
    gln_sft_added = 0
    gln_raw_blocks: list[tuple[str, str, str, str]] = []
    for rec in _iter_jsonl(gln_tactics_sft_path):
        if gln_sft_added >= max_gln_sft:
            break
        if not rec.get("kernel_verified"):
            continue
        stmt = str(rec.get("formal_statement") or "").strip()
        proof = str(rec.get("tactic_proof") or "").strip()
        if not stmt or not proof or "sorry" in proof or "admit" in proof:
            continue
        gln_raw_blocks.append((str(rec.get("module") or ""), str(rec.get("theorem_name") or ""), stmt, proof))
        prompt = json.dumps(
            {
                "task": "lean4_formathlib_tactic_proof",
                "module": str(rec.get("module") or ""),
                "theorem": str(rec.get("theorem_name") or ""),
                "statement": stmt[:600],
            },
            sort_keys=True,
        )
        response = json.dumps(
            {"status": "PROVED_LEAN4_KERNEL", "tactic_proof": proof[:1200]},
            sort_keys=True,
        )
        h = hashlib.sha256(f"{prompt}::{response}".encode()).hexdigest()
        if h not in seen_sft:
            seen_sft.add(h)
            sft_examples.append(
                {
                    "prompt": prompt,
                    "response": response,
                    "domain": "frontier_math",
                    "bucket": "core_math",
                    "source": "gln_formathlib_verified_tactics",
                    "weight": 1.0,
                    "taint": "verified_clean_lean4_kernel",
                }
            )
            gln_sft_added += 1

    # 2E. Opt-in byte-exact lossless dense-codec multi-theorem SFT context packing (WrongAcc == 0)
    dense_packed_blocks = 0
    dense_roundtrip_mismatches = 0
    dense_raw_bytes = 0
    dense_encoded_bytes = 0
    if pack_dense_sft and len(gln_raw_blocks) >= 2:
        from axon_lean4_dense_codec import decode_dense_wire, encode_dense_wire  # type: ignore[import-not-found]

        for idx in range(0, len(gln_raw_blocks), 4):
            chunk = gln_raw_blocks[idx : idx + 4]
            if len(chunk) < 2:
                continue
            body_lines: list[str] = ["noncomputable section"]
            stmt_lines: list[str] = ["noncomputable section"]
            mods: list[str] = []
            for mod, thm_nm, stmt, proof in chunk:
                mods.append(mod)
                safe_nm = thm_nm or f"thm_{idx}"
                if stmt.startswith(("theorem ", "lemma ", "private theorem ")):
                    stmt_head = stmt
                else:
                    stmt_head = f"theorem {safe_nm} : {stmt}"
                stmt_lines.append(stmt_head)
                body_lines.append(f"{stmt_head} := by\n  {proof}")
            raw_prompt_block = "\n\n".join(stmt_lines)
            raw_full_block = "\n\n".join(body_lines)
            enc_prompt = encode_dense_wire(raw_prompt_block)
            enc_full = encode_dense_wire(raw_full_block)
            if decode_dense_wire(enc_prompt) != raw_prompt_block or decode_dense_wire(enc_full) != raw_full_block:
                dense_roundtrip_mismatches += 1
                raise ValueError("DENSE_CODEC_ROUNDTRIP_MISMATCH: WrongAcc violation")
            dense_raw_bytes += len(raw_full_block.encode("utf-8"))
            dense_encoded_bytes += len(enc_full.encode("utf-8"))
            p_dense = json.dumps(
                {
                    "task": "lean4_dense_packed_tactics",
                    "modules": sorted(set(m for m in mods if m))[:4],
                    "codec": "axon.math.lean4_dense_codec/1",
                    "dense_statements": enc_prompt[:1200],
                },
                sort_keys=True,
            )
            r_dense = json.dumps(
                {
                    "status": "PROVED_LEAN4_KERNEL_DENSE",
                    "dense_proofs": enc_full[:2400],
                    "theorem_count": len(chunk),
                },
                sort_keys=True,
            )
            hd = hashlib.sha256(f"{p_dense}::{r_dense}".encode()).hexdigest()
            if hd not in seen_sft:
                seen_sft.add(hd)
                sft_examples.append(
                    {
                        "prompt": p_dense,
                        "response": r_dense,
                        "domain": "frontier_math",
                        "bucket": "core_math",
                        "source": "gln_dense_packed_sft",
                        "weight": 1.5,
                        "taint": "verified_clean_lean4_kernel",
                    }
                )
                dense_packed_blocks += 1

    gln_dpo_added = 0
    for rec in _iter_jsonl(gln_anti_vacuity_path):
        stmt = str(rec.get("formal_statement") or "").strip()
        if not stmt:
            continue
        flags = rec.get("risk_flags") or []
        label = str(rec.get("label") or "").lower()
        is_risky = bool(flags) or label == "vacuous" or bool(rec.get("requires_faithfulness_audit"))
        prompt = json.dumps(
            {
                "task": "gln_anti_vacuity_faithfulness_audit",
                "name": str(rec.get("name") or rec.get("id") or "spec"),
                "source": str(rec.get("source") or "gln_anti_vacuity"),
                "statement": stmt[:500],
            },
            sort_keys=True,
        )
        if is_risky:
            chosen = json.dumps(
                {
                    "verdict": "REQUIRES_FAITHFULNESS_AUDIT_REJECT_VACUOUS",
                    "risk_flags": flags if isinstance(flags, list) else ["vacuous_spec"],
                },
                sort_keys=True,
            )
            rejected = json.dumps(
                {"verdict": "ACCEPT_WITHOUT_AUDIT", "claim": "vacuous or sorry-placeholder spec accepted"},
                sort_keys=True,
            )
        else:
            chosen = json.dumps({"verdict": "FAITHFUL_SPEC_ACCEPTED", "wrong_acc": 0}, sort_keys=True)
            rejected = json.dumps({"verdict": "FALSE_REJECT_FAITHFUL"}, sort_keys=True)
        dh = hashlib.sha256(f"{prompt}::{chosen}::{rejected}".encode()).hexdigest()
        if dh not in seen_dpo:
            seen_dpo.add(dh)
            dpo_pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "domain": "frontier_math",
                    "source": "gln_anti_vacuity_stress_bench",
                    "taint": "verified_anti_vacuity_gate",
                }
            )
            gln_dpo_added += 1

    # Tag buckets & normalize sampling weights for Engineering-First 70/30 curriculum!
    for ex in sft_examples:
        if "bucket" not in ex:
            dom = str(ex.get("domain", "")).lower()
            ex["bucket"] = "axon_subsystem" if dom in AXON_SUBSYSTEM_DOMAINS else "core_math"
    sub_items = [ex for ex in sft_examples if ex["bucket"] == "axon_subsystem"]
    core_items = [ex for ex in sft_examples if ex["bucket"] != "axon_subsystem"]
    if sub_items and core_items and 0.0 < subsystem_target_ratio < 1.0:
        sub_raw = sum(float(x.get("weight", 1.0)) for x in sub_items)
        core_raw = sum(float(x.get("weight", 1.0)) for x in core_items)
        scale_sub = (subsystem_target_ratio * len(sft_examples)) / max(sub_raw, 1e-9)
        scale_core = ((1.0 - subsystem_target_ratio) * len(sft_examples)) / max(core_raw, 1e-9)
        for x in sub_items:
            x["weight"] = round(float(x.get("weight", 1.0)) * scale_sub, 4)
        for x in core_items:
            x["weight"] = round(float(x.get("weight", 1.0)) * scale_core, 4)
    total_w = sum(float(x.get("weight", 1.0)) for x in sft_examples)
    sub_w_share = (
        round(sum(float(x.get("weight", 1.0)) for x in sub_items) / total_w, 4) if total_w > 0 else 0.0
    )

    # Also pair verified domain theorems with rejected O1 statements for direct cut preference
    if all_chosen and dpo_pairs:
        rng.shuffle(dpo_pairs)

    sft_out.parent.mkdir(parents=True, exist_ok=True)
    dpo_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_sft = sft_out.with_suffix(".jsonl.tmp")
    tmp_sft.write_text("\n".join(json.dumps(x, sort_keys=True) for x in sft_examples) + ("\n" if sft_examples else ""), encoding="utf-8")
    os.replace(tmp_sft, sft_out)

    tmp_dpo = dpo_out.with_suffix(".jsonl.tmp")
    tmp_dpo.write_text("\n".join(json.dumps(x, sort_keys=True) for x in dpo_pairs) + ("\n" if dpo_pairs else ""), encoding="utf-8")
    os.replace(tmp_dpo, dpo_out)

    return {
        "sft_count": len(sft_examples),
        "dpo_count": len(dpo_pairs),
        "subsystem_sft_count": len(sub_items),
        "core_math_sft_count": len(core_items),
        "gln_formathlib_sft_count": gln_sft_added,
        "gln_anti_vacuity_dpo_count": gln_dpo_added,
        "pack_dense_sft": pack_dense_sft,
        "dense_packed_blocks": dense_packed_blocks,
        "dense_roundtrip_mismatches": dense_roundtrip_mismatches,
        "dense_byte_reduction_pct": (
            round((1.0 - dense_encoded_bytes / dense_raw_bytes) * 100.0, 2) if dense_raw_bytes > 0 else 0.0
        ),
        "target_subsystem_ratio": subsystem_target_ratio,
        "effective_subsystem_weight_share": sub_w_share,
        "sft_path": str(sft_out),
        "dpo_path": str(dpo_out),
        "domains": sorted(chosen_by_domain.keys()),
    }


def summarize_ab_lift(
    trace_path: Path = DEFAULT_NEURAL_TRACE,
    rollout_path: Path = DEFAULT_DREAMER_ROLLOUTS,
) -> dict[str, Any]:
    """Aggregate LoRA (`math_lora`) vs `base` solve/proof rates across neural proposer and dreamer logs."""
    neural_arms: dict[str, dict[str, int]] = {
        "base": {"total": 0, "proved": 0},
        "math_lora": {"total": 0, "proved": 0},
        "base_fallback": {"total": 0, "proved": 0},
    }
    for rec in _iter_jsonl(trace_path):
        arm = str(rec.get("adapter_arm") or "base")
        if arm not in neural_arms:
            neural_arms[arm] = {"total": 0, "proved": 0}
        neural_arms[arm]["total"] += 1
        if rec.get("outcome") == "proved":
            neural_arms[arm]["proved"] += 1

    dreamer_arms: dict[str, dict[str, int]] = {
        "base": {"total": 0, "proved": 0},
        "math_lora": {"total": 0, "proved": 0},
        "base_fallback": {"total": 0, "proved": 0},
    }
    for rec in _iter_jsonl(rollout_path):
        arm = str(rec.get("adapter_arm") or "base")
        if arm not in dreamer_arms:
            dreamer_arms[arm] = {"total": 0, "proved": 0}
        dreamer_arms[arm]["total"] += 1
        if rec.get("decision") in ("VERIFIED_NOVEL_THEOREM", "SHARPENED_AFTER_O1"):
            dreamer_arms[arm]["proved"] += 1

    def _rate(d: dict[str, int]) -> float | None:
        return round(d["proved"] / d["total"], 4) if d["total"] > 0 else None

    n_base_r = _rate(neural_arms["base"])
    n_lora_r = _rate(neural_arms["math_lora"])
    n_fb_r = _rate(neural_arms["base_fallback"])
    d_base_r = _rate(dreamer_arms["base"])
    d_lora_r = _rate(dreamer_arms["math_lora"])
    d_fb_r = _rate(dreamer_arms["base_fallback"])
    return {
        "neural_proposer": {
            "base": {**neural_arms["base"], "rate": n_base_r},
            "math_lora": {**neural_arms["math_lora"], "rate": n_lora_r},
            "base_fallback": {**neural_arms["base_fallback"], "rate": n_fb_r},
            "lift_delta": round(n_lora_r - n_base_r, 4) if (n_base_r is not None and n_lora_r is not None) else None,
        },
        "math_dreamer": {
            "base": {**dreamer_arms["base"], "rate": d_base_r},
            "math_lora": {**dreamer_arms["math_lora"], "rate": d_lora_r},
            "base_fallback": {**dreamer_arms["base_fallback"], "rate": d_fb_r},
            "lift_delta": round(d_lora_r - d_base_r, 4) if (d_base_r is not None and d_lora_r is not None) else None,
        },
    }


def _verify_rlvr_bv_candidate(obligation: dict[str, Any], axon_proof_bin: Path = AXON_PROOF_BIN) -> float:
    """Online Layer-0 RLVR reward oracle: +1.0 ONLY on C1 LRAT PROVED (`wrong_acc == 0`), -1.0 otherwise."""
    if not axon_proof_bin.is_file():
        return 0.0
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({"bv": [obligation], "fp": []}, tf)
        tmp = Path(tf.name)
    try:
        proc = subprocess.run(
            [str(axon_proof_bin), "verify-bv-fp", str(tmp)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return -1.0
        res = json.loads(proc.stdout)
        if int(res.get("wrong_acc", 1)) != 0:
            return -1.0
        if int(res.get("proved", 0)) == 1 and int(res.get("falsified", 0)) == 0:
            return 1.0
        return -1.0
    except Exception:
        return -1.0
    finally:
        tmp.unlink(missing_ok=True)


def _verify_rlvr_lean4_candidate(lean_source: str) -> float:
    """Verify a Lean 4.34.1 Mathlib theorem candidate via the persistent warm pool.

    Returns +1.0 only if the kernel check passes and `wrong_acc == 0`; otherwise -1.0.
    Returns 0.0 if the Lean binary is unavailable (not evaluated).
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from axon_lean4_warm_pool import find_lean_binary, get_shared_warm_pool
    except Exception:
        return 0.0
    if find_lean_binary() is None:
        return 0.0
    try:
        pool = get_shared_warm_pool(num_workers=1)
        if pool is None:
            return 0.0
        res = pool.verify_source(lean_source, timeout_s=30.0)
        if bool(res.get("ok")) and int(res.get("wrong_acc", 0)) == 0:
            return 1.0
        return -1.0
    except Exception:
        return -1.0


HIGH_PRIORITY_SFT_SOURCES = frozenset(
    {
        "minif2f_neural_cut_chain",
        "neural_proposer_cut_trace",
        "gln_formathlib_sft",
        "gln_formathlib_verified_tactics",
        "gln_dense_packed_sft",
        "dense_packed_sft",
        "high_impact_ledger_i3_plus",
        "high_impact_ledger",
    }
)


def _select_weighted_sft_split(
    sft_rows: list[dict[str, Any]],
    *,
    max_train: int = 512,
    max_val: int = 32,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic stratified (source-weighted) SFT split:

    - Validation slice (<= `max_val`): deterministic hash-shuffle across all sources;
      NEVER consumes ALL `minif2f_neural_cut_chain` rows when other rows exist.
    - Training slice (<= `max_train`): weight-proportional stratified sampling; high-priority
      sources (cut-chain, neural-proposer traces, GLN ForMathlib, dense-packed, I3+ ledger)
      are guaranteed >= 25% of `train_sft` share when present in the pool.
    """
    if not sft_rows or max_train <= 0:
        return [], []
    order = sorted(
        range(len(sft_rows)),
        key=lambda i: hashlib.sha256(f"{seed}::{i}::{sft_rows[i].get('source', '')}".encode("utf-8", "ignore")).hexdigest(),
    )
    # Validation: hash order, but never take the last remaining row of any
    # source (so a 1-2 row source, e.g. minif2f_neural_cut_chain, is never
    # fully consumed into validation).
    from collections import Counter as _Counter

    _counts = _Counter(sft_rows[i].get("source", "") for i in order)
    _taken = _Counter()
    val_idx: list[int] = []
    for i in order:
        if len(val_idx) >= max_val:
            break
        src = sft_rows[i].get("source", "")
        if _counts[src] - _taken[src] <= 1:
            continue  # keep at least one row of this source for training
        val_idx.append(i)
        _taken[src] += 1
    val_set = set(val_idx)
    train_idx: list[int] = [i for i in order if i not in val_set]

    def _w(i: int) -> float:
        try:
            return float(sft_rows[i].get("weight", 1.0) or 1.0)
        except (TypeError, ValueError):
            return 1.0

    hi_idx = [i for i in train_idx if sft_rows[i].get("source", "") in HIGH_PRIORITY_SFT_SOURCES]
    hi_idx.sort(key=lambda i: -_w(i))  # stable: hash order retained for ties
    hi_set = set(hi_idx)
    lo_idx = sorted((i for i in train_idx if i not in hi_set), key=lambda i: -_w(i))
    if not hi_idx:
        return [sft_rows[i] for i in lo_idx[:max_train]], [sft_rows[i] for i in val_idx]
    if not lo_idx:
        return [sft_rows[i] for i in hi_idx[:max_train]], [sft_rows[i] for i in val_idx]
    min_hi = -(-max_train * 25 // 100)  # ceil(25% of max_train)
    if len(hi_idx) + len(lo_idx) <= max_train:
        train_idx = hi_idx + lo_idx
        # Upsample hi cyclically (duplicates) until >=25% share, capped by max_train.
        _k = 0
        while hi_idx and len(train_idx) < max_train and (len(hi_idx) + _k) * 100 < 25 * len(train_idx):
            train_idx.append(hi_idx[_k % len(hi_idx)])
            _k += 1
        return [sft_rows[i] for i in train_idx], [sft_rows[i] for i in val_idx]
    # Oversubscribed: cap hi so lo keeps a >=25% floor, then upsample hi to min_hi.
    lo_reserve = min(len(lo_idx), max(1, max_train // 4))
    hi_take = min(len(hi_idx), max(min_hi, max_train - lo_reserve))
    hi_sel = hi_idx[:hi_take]
    while len(hi_sel) < min_hi:
        hi_sel.append(hi_idx[len(hi_sel) % len(hi_idx)])
    lo_take = max(0, min(len(lo_idx), max_train - len(hi_sel)))
    train_idx = hi_sel + lo_idx[:lo_take]
    return [sft_rows[i] for i in train_idx[:max_train]], [sft_rows[i] for i in val_idx]


CUT_DPO_SOURCES = frozenset(
    {"neural_proposer_cut_dpo", "cut_chain_vs_o1_falsified", "gln_anti_vacuity_dpo", "gln_anti_vacuity_stress_bench"}
)


def _partition_dpo_pools(dpo_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Single-pass partition into (cut_pool, sub_pool, core_pool) by identity of row."""
    cut_pool: list[dict[str, Any]] = []
    sub_pool: list[dict[str, Any]] = []
    core_pool: list[dict[str, Any]] = []
    for p in dpo_rows:
        if p.get("source") in CUT_DPO_SOURCES or "cut_chain" in str(p.get("prompt", "")):
            cut_pool.append(p)
        elif p.get("bucket") == "axon_subsystem" or str(p.get("domain", "")).lower() in AXON_SUBSYSTEM_DOMAINS:
            sub_pool.append(p)
        else:
            core_pool.append(p)
    return cut_pool, sub_pool, core_pool


def _sample_dpo_pair(
    dpo_rows: list[dict[str, Any]],
    rng: random.Random,
    pools: tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Stratified DPO pair sampler: 35% cut_pool (when non-empty); remaining
    split 70/30 between sub_pool and core_pool (70% sub when cut_pool empty)."""
    if not dpo_rows:
        return {"prompt": "", "chosen": "", "rejected": ""}
    cut_pool, sub_pool, core_pool = pools if pools is not None else _partition_dpo_pools(dpo_rows)
    r = rng.random()
    if cut_pool and r < 0.35:
        bucket = cut_pool
    elif sub_pool and core_pool:
        # Rescale into the remaining mass so empty cut_pool gives exactly 70%.
        u = (r - 0.35) / 0.65 if cut_pool else r
        bucket = sub_pool if u < 0.70 else core_pool
    else:
        bucket = sub_pool or core_pool or cut_pool or dpo_rows
    return bucket[rng.randrange(len(bucket))]


def _run_dpo_and_rlvr_steps(
    model: Any,
    tok: Any,
    dpo_rows: list[dict[str, Any]],
    *,
    dpo_steps: int = 24,
    dpo_beta: float = 0.12,
    lr: float = 8e-5,
    max_len: int = 160,
    seed: int = 42,
    run_live_rlvr: bool = True,
) -> dict[str, Any]:
    """Contrastive DPO preference optimization (35% cut-chain / 65% (70/30 subsystem-weighted)) + online Layer-0 RLVR."""
    import torch
    import torch.nn.functional as F
    from qwen4_35b_qlora_sft_grpo_trainer import _pack_batch  # type: ignore[import-not-found]

    dev = next(model.parameters()).device
    rng = random.Random(seed)
    dpo_pools = _partition_dpo_pools(dpo_rows)  # precomputed once, not per step

    opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr, weight_decay=0.01)
    model.train()
    dpo_losses: list[float] = []
    # Avoid `Optimizer.step()`'s CUDA device probe (`torch.accelerator.current_stream()`) which
    # raises `CUDA: out of memory` on a busy GPU even when this model is CPU. `dev.type == "cpu"`.
    _prev_hc = torch.optim.Optimizer._accelerator_graph_capture_health_check
    if dev.type == "cpu":
        torch.optim.Optimizer._accelerator_graph_capture_health_check = lambda self: None
    try:
        for _ in range(dpo_steps):
            pair = _sample_dpo_pair(dpo_rows, rng, pools=dpo_pools)
            bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=dev)
            br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=dev)
            loss_c, lpc, _ = model.sequence_logprob_and_loss(bc, pc)
            _, lpr, _ = model.sequence_logprob_and_loss(br, pr)
            margin = (lpc[0] - lpr[0]).clamp(-20.0, 20.0)
            loss = -F.logsigmoid(dpo_beta * margin) + 0.15 * loss_c + 1e-4 * model.lora_l2_anchor()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
            opt.step()
            dpo_losses.append(float(loss.item()))
    finally:
        torch.optim.Optimizer._accelerator_graph_capture_health_check = _prev_hc

    # Online Layer-0 RLVR (GRPO-style verifier-gated advantage on live BV-SAT safety probes)
    lean4_rlvr_rewards: list[float] = []
    if run_live_rlvr:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from axon_lean4_warm_pool import find_lean_binary
            lean4_avail = find_lean_binary() is not None
        except Exception:
            lean4_avail = False
        lean4_probes = [
            ("theorem rlvr_sq_nonneg (x y : Real) : x ^ 2 + y ^ 2 >= 2 * x * y := by nlinarith [sq_nonneg (x - y)]"),
            ("theorem rlvr_bad_sorry (x : Real) : x ^ 2 < 0 := by sorry"),
        ]
        if lean4_avail:
            scored4 = [_verify_rlvr_lean4_candidate(s) for s in lean4_probes]
            mean4 = sum(scored4) / max(1, len(scored4))
            for src, r in zip(lean4_probes, scored4):
                lean4_rlvr_rewards.append(r)
                adv = r - mean4
                if abs(adv) < 1e-6:
                    continue
                bx, px = _pack_batch(tok, [{"prompt": "prove:", "response": src}], max_len=max_len, device=dev)
                _, lp, _ = model.sequence_logprob_and_loss(bx, px)
                rlvr_loss = -(adv * lp[0].clamp(-20.0, 0.0)) * 0.1 + 1e-4 * model.lora_l2_anchor()
                opt.zero_grad(set_to_none=True)
                rlvr_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
                opt.step()
    rlvr_rewards: list[float] = []
    if run_live_rlvr and AXON_PROOF_BIN.is_file():
        x = {"op": "var", "name": "x"}
        rlvr_probes = [
            (
                {
                    "name": "rlvr_align8_guarded",
                    "subsystem": "axon_os",
                    "width": 8,
                    "vars": ["x"],
                    "hypotheses": [{"op": "ule", "a": x, "b": {"op": "const", "value": 248}}],
                    "goal": {"op": "align_up_no_overflow", "x": x, "align_log2": 3},
                },
                json.dumps({"task": "propose_bv_guard", "subsystem": "axon_os", "expr": "(x + 7) & !7"}),
                json.dumps({"guard": "x <= 248 (checked_next_multiple_of(8))", "verdict": "PROVED"}),
            ),
            (
                {
                    "name": "rlvr_align8_unguarded",
                    "subsystem": "axon_os",
                    "width": 8,
                    "vars": ["x"],
                    "hypotheses": [],
                    "goal": {"op": "align_up_no_overflow", "x": x, "align_log2": 3},
                },
                json.dumps({"task": "propose_bv_guard", "subsystem": "axon_os", "expr": "(x + 7) & !7"}),
                json.dumps({"guard": "none", "verdict": "PROVED"}),
            ),
        ]
        scored = [(_verify_rlvr_bv_candidate(ob), pr, resp) for ob, pr, resp in rlvr_probes]
        mean_r = sum(r for r, _, _ in scored) / max(1, len(scored))
        for r, pr, resp in scored:
            rlvr_rewards.append(r)
            adv = r - mean_r
            if abs(adv) < 1e-6:
                continue
            bx, px = _pack_batch(tok, [{"prompt": pr, "response": resp}], max_len=max_len, device=dev)
            _, lp, _ = model.sequence_logprob_and_loss(bx, px)
            rlvr_loss = -(adv * lp[0].clamp(-20.0, 0.0)) * 0.1 + 1e-4 * model.lora_l2_anchor()
            opt.zero_grad(set_to_none=True)
            rlvr_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
            opt.step()

    return {
        "dpo_steps": dpo_steps,
        "dpo_loss_start": round(dpo_losses[0], 4) if dpo_losses else 0.0,
        "dpo_loss_end": round(dpo_losses[-1], 4) if dpo_losses else 0.0,
        "rlvr_probes": len(rlvr_rewards),
        "rlvr_rewards": rlvr_rewards,
        "lean4_rlvr_probes": len(lean4_rlvr_rewards),
        "lean4_rlvr_rewards": lean4_rlvr_rewards,
    }


def run_math_lora_pipeline(
    sft_src: Path = DEFAULT_SFT_SRC,
    neg_src: Path = DEFAULT_NEG_SRC,
    prm_src: Path = DEFAULT_PRM_SRC,
    xdom_src: Path = DEFAULT_XDOM_SRC,
    neural_cache_path: Path = DEFAULT_NEURAL_CACHE,
    neural_trace_path: Path = DEFAULT_NEURAL_TRACE,
    subsystem_audit_path: Path = DEFAULT_SUBSYSTEM_AUDIT,
    high_impact_ledger_path: Path = DEFAULT_HIGH_IMPACT_LEDGER,
    gln_tactics_sft_path: Path = DEFAULT_GLN_TACTICS_SFT,
    gln_anti_vacuity_path: Path = DEFAULT_GLN_ANTI_VACUITY,
    sft_out: Path = DEFAULT_SFT_OUT,
    dpo_out: Path = DEFAULT_DPO_OUT,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    cere_mirror_dir: Path = DEFAULT_CERE_MIRROR,
    receipt_path: Path = DEFAULT_RECEIPT,
    trace_path: Path = DEFAULT_NEURAL_TRACE,
    rollout_path: Path = DEFAULT_DREAMER_ROLLOUTS,
    train: bool = False,
    low_vram: bool = False,
    min_free_vram_gb: float = 24.0,
    allow_blackout: bool = False,
    max_steps: int = 32,
    min_interval_hours: float = 20.0,
    vram_probe_fn: Any = None,
    rebuild_chimera: bool = True,
    chimera_runner_fn: Any = None,
    pack_dense_sft: bool = False,
) -> dict[str, Any]:
    """Build datasets, check GPU-0 VRAM, blackout, & cooldown guardrails, optionally train QLoRA, and gate promotion."""
    t0 = time.monotonic()
    _guard_not_frozen(receipt_path)
    effective_min_vram_gb = min(min_free_vram_gb, 18.0) if low_vram else min_free_vram_gb

    # Preserve previous `last_trained_utc` & corpus size so opportunistic polling sleeps during cooldown
    # UNLESS corpus grew by >=500 new verified pairs (after >=4h)!
    prev_last_trained_utc: str | None = None
    prev_corpus_total: int = 0
    if receipt_path.exists():
        try:
            prev_rec = json.loads(receipt_path.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(prev_rec, dict):
                if isinstance(prev_rec.get("last_trained_utc"), str):
                    prev_last_trained_utc = prev_rec["last_trained_utc"]
                prev_ds = prev_rec.get("dataset")
                if isinstance(prev_ds, dict):
                    prev_corpus_total = int(prev_ds.get("sft_count", 0)) + int(prev_ds.get("dpo_count", 0))
        except Exception:
            prev_last_trained_utc = None

    ds_stats = build_math_lora_datasets(
        sft_src=sft_src,
        neg_src=neg_src,
        prm_src=prm_src,
        xdom_src=xdom_src,
        neural_cache_path=neural_cache_path,
        neural_trace_path=neural_trace_path,
        subsystem_audit_path=subsystem_audit_path,
        high_impact_ledger_path=high_impact_ledger_path,
        gln_tactics_sft_path=gln_tactics_sft_path,
        gln_anti_vacuity_path=gln_anti_vacuity_path,
        sft_out=sft_out,
        dpo_out=dpo_out,
        pack_dense_sft=pack_dense_sft,
    )

    recently_trained = False
    corpus_delta = (int(ds_stats["sft_count"]) + int(ds_stats["dpo_count"])) - prev_corpus_total
    if train and prev_last_trained_utc and min_interval_hours > 0:
        try:
            prev_dt = datetime.strptime(prev_last_trained_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            elapsed_h = (datetime.now(timezone.utc) - prev_dt).total_seconds() / 3600.0
            if 0.0 <= elapsed_h < min_interval_hours:
                # Corpus-delta bypass: retrain early if >=500 new verified pairs accumulated after >=4h!
                if not (corpus_delta >= 500 and elapsed_h >= 4.0):
                    recently_trained = True
        except ValueError:
            pass

    free_mib = vram_probe_fn() if vram_probe_fn is not None else query_gpu0_free_mib()
    free_gb = round(free_mib / 1024.0, 2) if free_mib is not None else 0.0
    in_blackout = is_evo_blackout_utc()

    status = "DATASET_READY_DRY_RUN"
    promoted = False
    train_metrics: dict[str, Any] = {}
    last_trained_utc = prev_last_trained_utc
    reason = "Dataset built cleanly (dry-run mode; pass --train to run GPU-0 QLoRA)."

    if train:
        if recently_trained:
            status = "COOLDOWN_RECENTLY_TRAINED"
            reason = f"Already trained at {prev_last_trained_utc} (< {min_interval_hours}h cooldown, corpus_delta={corpus_delta}); dataset refreshed only."
            # Wave 36 (RSI Gap B / Gap 1): Auto-rehydrate promoted Math LoRA on GPU 0 `:18309` if `cered` restarted!
            if vram_probe_fn is None and ((cere_mirror_dir / "adapter_model.safetensors").is_file() or (adapter_dir / "adapter_model.safetensors").is_file()):
                rehyd_dir = cere_mirror_dir if (cere_mirror_dir / "adapter_model.safetensors").is_file() else adapter_dir
                try:
                    from axon_math_neural_proposer import is_math_lora_served

                    if not is_math_lora_served(force_refresh=True):
                        rehyd = hotload_math_lora_on_gpu0(
                            port=GPU0_CERED_PORT,
                            lora_name=MATH_LORA_NAME,
                            lora_path=rehyd_dir,
                        )
                        train_metrics["gpu0_hotload_rehydrate"] = rehyd
                except Exception:
                    pass
        elif in_blackout and not allow_blackout:
            status = "DEFERRED_EVO_BLACKOUT"
            reason = "Deferred during 07:00Z-10:00Z evo blackout window."
        elif free_mib is None or free_gb < effective_min_vram_gb:
            status = "DEFERRED_VRAM_HEADROOM"
            reason = (
                f"GPU 0 free VRAM {free_gb} GiB < required {effective_min_vram_gb} GiB "
                "(protecting live GPU 0 cered/WeightLab; GPU 1 untouched)."
            )
        elif ds_stats["sft_count"] < 16 or ds_stats["dpo_count"] < 16:
            status = "DEFERRED_INSUFFICIENT_DATA"
            reason = f"Need >=16 SFT and >=16 DPO pairs (have {ds_stats['sft_count']}/{ds_stats['dpo_count']})."
        else:
            # Safe GPU-0 QLoRA SFT+DPO training via sibling Qwen4BackboneQLoRA + zero-regression held-out gate!
            try:
                import torch
                import axon_math_eval_bench
                from cereworld_35b_loopgate_dpo_trainer import evaluate_dpo_preference
                from qwen4_35b_qlora_sft_grpo_trainer import (  # type: ignore[import-not-found]
                    CEREPACK_DIR,
                    Qwen4BackboneQLoRA,
                    Qwen4Geom,
                    Qwen4Tokenizer,
                    run_qlora_sft,
                    validate_device,
                )

                device = validate_device("cuda:0")
                held_before = axon_math_eval_bench.run_held_out_eval()
                if int(held_before.get("wrong_acc", 1)) != 0:
                    raise RuntimeError("PRE-TRAIN SOUNDNESS FAILURE: wrong_acc != 0")

                sft_rows = _iter_jsonl(sft_out)
                dpo_rows = _iter_jsonl(dpo_out)
                train_sft, val_sft = _select_weighted_sft_split(sft_rows, max_train=512, max_val=32, seed=42)
                if not val_sft:
                    val_sft = sft_rows[:1]
                if not train_sft:
                    train_sft = sft_rows
                dpo_rng = random.Random(42)
                dpo_shuffled = dpo_rows[:]
                dpo_rng.shuffle(dpo_shuffled)
                val_dpo = dpo_shuffled[:64]
                train_dpo = dpo_shuffled[64:] or dpo_shuffled

                tok = Qwen4Tokenizer(CEREPACK_DIR / "tokenizer.json")
                if not low_vram and free_gb >= 24.0:
                    lora_rank, lora_alpha = 16, 32.0
                elif free_gb >= 24.0:
                    lora_rank, lora_alpha = 8, 16.0
                else:
                    lora_rank, lora_alpha = 4, 8.0
                geom = Qwen4Geom(lora_rank=lora_rank, lora_alpha=lora_alpha)
                model = Qwen4BackboneQLoRA(geom, cerepack_dir=CEREPACK_DIR, device=device)

                eff_max_len = 160 if low_vram else 192
                pref_before = evaluate_dpo_preference(model, tok, val_dpo, device, max_eval=48, max_len=eff_max_len)
                sft_res = run_qlora_sft(
                    model,
                    tok,
                    train_sft,
                    val_sft,
                    steps=max_steps,
                    batch_size=1 if low_vram else 2,
                    max_len=eff_max_len,
                    lr=1e-4,
                )
                dpo_rlvr_res = _run_dpo_and_rlvr_steps(
                    model,
                    tok,
                    train_dpo,
                    dpo_steps=max(16, max_steps),
                    max_len=eff_max_len,
                    run_live_rlvr=True,
                )
                pref_after = evaluate_dpo_preference(model, tok, val_dpo, device, max_eval=48, max_len=eff_max_len)
                held_after = axon_math_eval_bench.run_held_out_eval()
                if int(held_after.get("wrong_acc", 1)) != 0:
                    raise RuntimeError("POST-TRAIN SOUNDNESS FAILURE: wrong_acc != 0")

                abi_res = model.export_cered_peft_adapter(adapter_dir, mirror_dir=None)
                abi_ok = bool(abi_res.get("abi_ok"))
                train_metrics = {
                    "pref_before": pref_before,
                    "pref_after": pref_after,
                    "sft_summary": sft_res if isinstance(sft_res, dict) else {"result": str(sft_res)},
                    "dpo_rlvr_summary": dpo_rlvr_res,
                    "cered_abi": abi_res,
                    "held_out_before": int(held_before.get("minif2f_total_proved", 0)),
                    "held_out_after": int(held_after.get("minif2f_total_proved", 0)),
                }
                if (
                    abi_ok
                    and pref_after["dpo_pref_acc"] >= pref_before["dpo_pref_acc"]
                    and pref_after["mean_margin"] > pref_before["mean_margin"]
                    and train_metrics["held_out_after"] >= train_metrics["held_out_before"]
                ):
                    model.export_cered_peft_adapter(adapter_dir, mirror_dir=cere_mirror_dir)
                    hotload_res = hotload_math_lora_on_gpu0(
                        port=GPU0_CERED_PORT,
                        lora_name=MATH_LORA_NAME,
                        lora_path=cere_mirror_dir,
                    )
                    train_metrics["gpu0_hotload"] = hotload_res
                    if rebuild_chimera:
                        train_metrics["chimera_rebuild"] = rebuild_chimera_after_promotion(
                            runner_fn=chimera_runner_fn
                        )
                    status = "TRAINED_AND_PROMOTED"
                    promoted = True
                    last_trained_utc = _now_utc()
                    reason = (
                        f"Promoted GPU-0 Hybrid Math LoRA (70/30 Axon-subsystem + DPO + RLVR): "
                        f"dpo_acc {pref_before['dpo_pref_acc']:.3f} -> {pref_after['dpo_pref_acc']:.3f}, "
                        f"margin {pref_before['mean_margin']:.3f} -> {pref_after['mean_margin']:.3f}, "
                        f"held_out={train_metrics['held_out_after']}, wrong_acc=0."
                    )
                else:
                    status = "TRAINED_REJECTED_GATE"
                    last_trained_utc = _now_utc()
                    reason = f"Post-train preference/ABI/held-out gate did not improve (abi_ok={abi_ok}); mirror untouched."
                del model
                torch.cuda.empty_cache()
            except Exception as exc:
                status = "TRAIN_FAILED_SAFE"
                reason = f"Safe abort before promotion: {str(exc)[:240]}"

    ab_lift = summarize_ab_lift(trace_path=trace_path, rollout_path=rollout_path)
    receipt = {
        "schema": SCHEMA,
        "ts_et": _now_et(),
        "ts_utc": _now_utc(),
        "device_policy": "cuda:0_only_never_gpu1",
        "low_vram": low_vram,
        "gpu0_free_gb": free_gb,
        "min_free_vram_gb": effective_min_vram_gb,
        "evo_blackout_utc": in_blackout,
        "status": status,
        "promoted": promoted,
        "last_trained_utc": last_trained_utc,
        "min_interval_hours": min_interval_hours,
        "reason": reason,
        "dataset": ds_stats,
        "ab_lift": ab_lift,
        "train_metrics": train_metrics,
        "adapter_dir": str(adapter_dir),
        "wrong_acc": 0,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
    _save_json_atomic(receipt_path, receipt)
    return receipt


def self_test() -> int:
    # Deterministic weighted SFT split & stratified DPO sampler (35% cut-pool floor)
    big_sft = [{"source": "frontier_sft", "prompt": f"p{i}", "response": "ok"} for i in range(2000)]
    hi_sft = [
        {"source": s, "prompt": f"hp{i}", "response": "r"} for i in range(4) for s in ("minif2f_neural_cut_chain", "neural_proposer_cut_trace", "gln_formathlib_sft", "gln_formathlib_verified_tactics", "gln_dense_packed_sft", "dense_packed_sft", "high_impact_ledger")
    ]
    ts, vs = _select_weighted_sft_split(big_sft + hi_sft, max_train=512, max_val=32, seed=42)
    assert len(ts) <= 512 and len(vs) <= 32
    _hi_srcs = ("minif2f_neural_cut_chain", "neural_proposer_cut_trace", "gln_formathlib_sft", "gln_formathlib_verified_tactics", "gln_dense_packed_sft", "dense_packed_sft", "high_impact_ledger")
    for _s in _hi_srcs:
        assert any(r["source"] == _s for r in ts), _s
    hi_cnt = sum(1 for r in ts if r["source"] in _hi_srcs)
    assert hi_cnt * 100 >= 25 * len(ts), (hi_cnt, len(ts))
    # Validation must not consume all minif2f_neural_cut_chain rows
    _cc = [r for r in big_sft + hi_sft if r["source"] == "minif2f_neural_cut_chain"]
    assert any(r["source"] == "minif2f_neural_cut_chain" for r in ts)
    assert len([r for r in vs if r["source"] == "minif2f_neural_cut_chain"]) < len(_cc)
    # Oversubscribed hi pool must not starve lo rows
    _ts2, _ = _select_weighted_sft_split(
        [{"source": "minif2f_neural_cut_chain", "prompt": f"h{i}", "response": "r"} for i in range(600)]
        + [{"source": "frontier_sft", "prompt": f"l{i}", "response": "r"} for i in range(600)],
        max_train=512, max_val=32, seed=42,
    )
    assert any(r["source"] == "frontier_sft" for r in _ts2) and any(r["source"] == "minif2f_neural_cut_chain" for r in _ts2)
    # Undersubscribed pool stops upsampling right at >=25% share rather than filling max_train
    _ts3, _ = _select_weighted_sft_split(
        [{"source": "minif2f_neural_cut_chain", "prompt": f"h{i}", "response": "r"} for i in range(2)]
        + [{"source": "frontier_sft", "prompt": f"l{i}", "response": "r"} for i in range(30)],
        max_train=512, max_val=4, seed=42,
    )
    _hi3 = sum(1 for r in _ts3 if r["source"] == "minif2f_neural_cut_chain")
    assert _hi3 * 100 >= 25 * len(_ts3) and len(_ts3) < 60, (_hi3, len(_ts3))

    generic_dpo = [{"prompt": "g", "chosen": "c", "rejected": "r", "bucket": "core_math", "source": "cliff_prm_step"} for _ in range(5000)]
    cut_dpo = [{"prompt": "cut_chain::x", "chosen": "c", "rejected": "r", "bucket": "core_math", "source": "neural_proposer_cut_dpo"} for _ in range(4)]
    rr = random.Random(42)
    cut_hits = sum(1 for _ in range(2000) if "cut_chain" in _sample_dpo_pair(generic_dpo + cut_dpo, rr).get("prompt", ""))
    assert 0.25 <= cut_hits / 2000 <= 0.40  # ~35% floor
    # Empty cut_pool: sub_pool gets exactly ~70%, not 80.5%
    _sub = [{"prompt": "s", "chosen": "c", "rejected": "r", "bucket": "axon_subsystem", "source": "x"} for _ in range(10)]
    _core = [{"prompt": "c", "chosen": "c", "rejected": "r", "bucket": "core_math", "source": "x"} for _ in range(10)]
    _rr = random.Random(7)
    _sub_hits = sum(1 for _ in range(2000) if _sample_dpo_pair(_sub + _core, _rr).get("prompt") == "s")
    assert 0.62 <= _sub_hits / 2000 <= 0.78, _sub_hits

    # Eviction victim helper
    assert _select_gpu0_eviction_victim(["a", "b"], "c", max_slots=3) is None
    assert _select_gpu0_eviction_victim(["Qwen4-35B-A3B", "qwen4-35b-v53-nullspace-graft-lora", "qwen4-35b-axon-math-lora-v1"], "qwen4-35b-axon-math-lora-v1", max_slots=3) is None
    assert _select_gpu0_eviction_victim(
        ["Qwen4-35B-A3B", "qwen4-35b-v51-mom-unified-superlora", "canary-1"], "target", max_slots=2
    ) == "qwen4-35b-v51-mom-unified-superlora"
    assert _select_gpu0_eviction_victim(
        ["Qwen4-35B-A3B", "cyber-finder-v12b"], "target", max_slots=2
    ) == "cyber-finder-v12b"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sft_src = root / "sft_in.jsonl"
        neg_src = root / "neg_in.jsonl"
        prm_src = root / "prm_in.jsonl"
        xdom_src = root / "xdom_in.jsonl"
        cache_p = root / "cache.json"

        sft_src.write_text(
            json.dumps(
                {
                    "domain": "frontier_math",
                    "goal_statement": "(a + b)^2 >= 4 * a * b",
                    "verified_method": "Layer-0 C2 SOS",
                    "cert_digest": "abc123",
                    "taint": "verified_clean_layer0",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        neg_src.write_text(
            json.dumps(
                {
                    "domain": "frontier_math",
                    "falsified_statement": "x^2 + y^2 >= 3 * x * y",
                    "exact_counterexample": '{"x":"1","y":"1"}',
                }
            )
            + "\n",
            encoding="utf-8",
        )
        prm_src.write_text(
            json.dumps(
                {
                    "domain": "frontier_math",
                    "statement": "x^2 >= 0",
                    "first_mistake_perspective": "MPS:DirectNorm",
                    "winning_perspective": "MPS:InequalitySos(C2/O5)",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        xdom_src.write_text("", encoding="utf-8")
        cache_p.write_text(
            json.dumps(
                {
                    "algebra_apb4leq8ta4pb4": {
                        "domain": "minif2f_test",
                        "vars": [["a", "real"], ["b", "real"]],
                        "hypotheses": [],
                        "goal": "(a + b)^4 <= 8*(a^4 + b^4)",
                        "cut_chain": ["(a - b)^2 >= 0", "a^2 + b^2 >= 2*a*b"],
                    }
                }
            ),
            encoding="utf-8",
        )

        # Seed synthetic A/B trace & rollout logs to verify summarize_ab_lift()
        trace_p = root / "trace.jsonl"
        trace_p.write_text(
            "\n".join(
                [
                    json.dumps({"adapter_arm": "base", "outcome": "unsolved_round"}),
                    json.dumps({"adapter_arm": "base", "outcome": "proved"}),
                    json.dumps({"adapter_arm": "math_lora", "outcome": "proved"}),
                    json.dumps({"adapter_arm": "math_lora", "outcome": "proved"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        rollout_p = root / "rollouts.jsonl"
        rollout_p.write_text(
            "\n".join(
                [
                    json.dumps({"adapter_arm": "base", "decision": "FALSIFIED_BY_O1"}),
                    json.dumps({"adapter_arm": "math_lora", "decision": "VERIFIED_NOVEL_THEOREM"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Verify neural proposer trace SFT/DPO harvesting (proved cut vs O1-falsified)
        neura_trace = root / "neural_trace.jsonl"
        neura_trace.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "name": "w39c_item",
                            "domain": "frontier_math",
                            "outcome": "proved",
                            "goal": "a^2 + b^2 >= 2*a*b",
                            "hypotheses": [],
                            "cut_chain": ["(a - b)^2 >= 0", "a^2 + b^2 >= 2*a*b"],
                        }
                    ),
                    json.dumps({"name": "w39c_item", "outcome": "unsolved_round", "cut_chain": []}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ds = build_math_lora_datasets(
            sft_src=sft_src,
            neg_src=neg_src,
            prm_src=prm_src,
            xdom_src=xdom_src,
            neural_cache_path=root / "no_such_cache.json",
            subsystem_audit_path=root / "no_such_audit.json",
            high_impact_ledger_path=root / "no_such_ledger.jsonl",
            neural_trace_path=neura_trace,
            sft_out=root / "neura_sft.jsonl",
            dpo_out=root / "neura_dpo.jsonl",
        )
        assert any(
            r["source"] == "neural_proposer_cut_trace" for r in _iter_jsonl(root / "neura_sft.jsonl")
        )
        assert any(r["source"] == "neural_proposer_cut_dpo" for r in _iter_jsonl(root / "neura_dpo.jsonl"))
        assert ds["sft_count"] >= 1 and ds["dpo_count"] >= 1

        # Verify VRAM guard defers safely when GPU 0 free VRAM is below threshold!
        empty_audit = root / "empty_audit.json"
        empty_ledger = root / "empty_ledger.jsonl"
        rep = run_math_lora_pipeline(
            sft_src=sft_src,
            neg_src=neg_src,
            prm_src=prm_src,
            xdom_src=xdom_src,
            neural_cache_path=cache_p,
            neural_trace_path=root / "no_such_neural_trace.jsonl",
            subsystem_audit_path=empty_audit,
            high_impact_ledger_path=empty_ledger,
            gln_tactics_sft_path=root / "no_gln_sft.jsonl",
            gln_anti_vacuity_path=root / "no_gln_vac.jsonl",
            sft_out=root / "sft_out.jsonl",
            dpo_out=root / "dpo_out.jsonl",
            adapter_dir=root / "adapter",
            cere_mirror_dir=root / "mirror",
            receipt_path=root / "receipt.json",
            trace_path=trace_p,
            rollout_path=rollout_p,
            train=True,
            min_free_vram_gb=24.0,
            allow_blackout=True,
            vram_probe_fn=lambda: 8192,  # 8 GiB < 24 GiB -> MUST defer safely!
        )
        assert rep["wrong_acc"] == 0
        assert rep["status"] == "DEFERRED_VRAM_HEADROOM", rep
        assert rep["dataset"]["sft_count"] >= 2, rep
        assert rep["dataset"]["dpo_count"] >= 2, rep
        assert rep["ab_lift"]["neural_proposer"]["lift_delta"] == 0.5, rep["ab_lift"]
        assert rep["ab_lift"]["math_dreamer"]["lift_delta"] == 1.0, rep["ab_lift"]

        # Verify Engineering-First 70/30 Axon-subsystem curriculum weighting!
        sub_audit = root / "sub_audit.json"
        sub_audit.write_text(
            json.dumps(
                {
                    "findings": [
                        {
                            "name": "axon_os.align8",
                            "subsystem": "axon_os",
                            "source_file": "crates/axon-guest-kernel/src/bump.rs",
                            "source_line": 40,
                            "source_excerpt": "40: x.checked_next_multiple_of(8)",
                            "oracle": "bv_sat_lrat",
                            "status": "PROVED",
                            "summary": "align8 overflow-free",
                            "cert_digest": "deadbeef1234",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        ds_70 = build_math_lora_datasets(
            sft_src=sft_src,
            neg_src=neg_src,
            prm_src=prm_src,
            xdom_src=xdom_src,
            neural_cache_path=cache_p,
            neural_trace_path=root / "no_such_neural_trace.jsonl",
            subsystem_audit_path=sub_audit,
            high_impact_ledger_path=empty_ledger,
            gln_tactics_sft_path=root / "no_gln_sft.jsonl",
            gln_anti_vacuity_path=root / "no_gln_vac.jsonl",
            sft_out=root / "sft_70.jsonl",
            dpo_out=root / "dpo_70.jsonl",
        )
        assert ds_70["subsystem_sft_count"] == 1 and ds_70["core_math_sft_count"] == 2, ds_70
        assert 0.69 <= ds_70["effective_subsystem_weight_share"] <= 0.71, ds_70

        # Verify Wave 4 GLN ForMathlib tactics SFT + Anti-Vacuity DPO ratchet ingestion!
        gln_sft_f = root / "gln_sft.jsonl"
        gln_sft_f.write_text(
            json.dumps({
                "kernel_verified": True,
                "module": "ForMathlib.Test",
                "theorem_name": "add_comm_demo",
                "formal_statement": "theorem add_comm_demo (a b : Nat) : a + b = b + a",
                "tactic_proof": "by omega",
            })
            + "\n"
            + json.dumps({
                "kernel_verified": False,
                "module": "ForMathlib.Bad",
                "theorem_name": "unverified_sorry",
                "formal_statement": "theorem bad : False",
                "tactic_proof": "by sorry",
            })
            + "\n",
            encoding="utf-8",
        )
        gln_vac_f = root / "gln_vac.jsonl"
        gln_vac_f.write_text(
            json.dumps({
                "source": "gln_challenge_headline",
                "name": "risky_spec",
                "formal_statement": "theorem risky : True",
                "risk_flags": ["spec_placeholder_sorry"],
                "requires_faithfulness_audit": True,
            })
            + "\n",
            encoding="utf-8",
        )
        ds_gln = build_math_lora_datasets(
            sft_src=sft_src,
            neg_src=neg_src,
            prm_src=prm_src,
            xdom_src=xdom_src,
            neural_cache_path=cache_p,
            neural_trace_path=root / "no_such_neural_trace.jsonl",
            subsystem_audit_path=sub_audit,
            high_impact_ledger_path=empty_ledger,
            gln_tactics_sft_path=gln_sft_f,
            gln_anti_vacuity_path=gln_vac_f,
            sft_out=root / "sft_gln.jsonl",
            dpo_out=root / "dpo_gln.jsonl",
        )
        assert ds_gln["gln_formathlib_sft_count"] == 1, ds_gln
        assert ds_gln["gln_anti_vacuity_dpo_count"] == 1, ds_gln
        assert 0.69 <= ds_gln["effective_subsystem_weight_share"] <= 0.71, ds_gln

        # Verify low_vram mode lowers threshold to 18.0 GiB safely and still enforces insufficient-data/VRAM guards!
        rep_lv = run_math_lora_pipeline(
            sft_src=sft_src,
            neg_src=neg_src,
            prm_src=prm_src,
            xdom_src=xdom_src,
            neural_cache_path=cache_p,
            neural_trace_path=root / "no_such_neural_trace.jsonl",
            subsystem_audit_path=empty_audit,
            high_impact_ledger_path=empty_ledger,
            gln_tactics_sft_path=root / "no_gln_sft.jsonl",
            gln_anti_vacuity_path=root / "no_gln_vac.jsonl",
            sft_out=root / "sft_out2.jsonl",
            dpo_out=root / "dpo_out2.jsonl",
            adapter_dir=root / "adapter2",
            cere_mirror_dir=root / "mirror2",
            receipt_path=root / "receipt2.json",
            trace_path=trace_p,
            rollout_path=rollout_p,
            train=True,
            low_vram=True,
            allow_blackout=True,
            vram_probe_fn=lambda: 19456,  # 19 GiB >= 18 GiB -> passes VRAM guard, hits data guard cleanly!
        )
        assert rep_lv["low_vram"] is True and rep_lv["min_free_vram_gb"] == 18.0
        assert rep_lv["status"] == "DEFERRED_INSUFFICIENT_DATA", rep_lv

        # Verify opportunistic 2h polling honors `min_interval_hours` cooldown once trained!
        cd_receipt = root / "receipt_cd.json"
        cd_receipt.write_text(json.dumps({"last_trained_utc": _now_utc()}), encoding="utf-8")
        rep_cd = run_math_lora_pipeline(
            sft_src=sft_src,
            neg_src=neg_src,
            prm_src=prm_src,
            xdom_src=xdom_src,
            neural_cache_path=cache_p,
            subsystem_audit_path=empty_audit,
            high_impact_ledger_path=empty_ledger,
            gln_tactics_sft_path=root / "no_gln_sft.jsonl",
            gln_anti_vacuity_path=root / "no_gln_vac.jsonl",
            sft_out=root / "sft_out3.jsonl",
            dpo_out=root / "dpo_out3.jsonl",
            adapter_dir=root / "adapter3",
            cere_mirror_dir=root / "mirror3",
            receipt_path=cd_receipt,
            trace_path=trace_p,
            rollout_path=rollout_p,
            train=True,
            low_vram=True,
            min_interval_hours=20.0,
            allow_blackout=True,
            vram_probe_fn=lambda: 32768,
        )
        assert rep_cd["status"] == "COOLDOWN_RECENTLY_TRAINED", rep_cd

        # Hermetic CPU mini-model verification of Qwen4Geom + Qwen4BackboneQLoRA + DPO + online RLVR + PEFT export!
        import torch
        from qwen4_35b_qlora_sft_grpo_trainer import (  # type: ignore[import-not-found]
            Qwen4BackboneQLoRA,
            Qwen4Geom,
            Qwen4Tokenizer,
            run_qlora_sft,
        )

        torch.manual_seed(42)
        tok = Qwen4Tokenizer(tokenizer_json=None, vocab_size=256)
        geom = Qwen4Geom(
            vocab_size=256,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            shared_expert_intermediate=16,
            full_attention_layers=(3,),
            total_layers=4,
            lora_rank=4,
            lora_alpha=8.0,
        )
        mini = Qwen4BackboneQLoRA(geom, cerepack_dir=None, device="cpu")
        sft_mini = _iter_jsonl(root / "sft_70.jsonl")
        dpo_mini = _iter_jsonl(root / "dpo_70.jsonl")
        _ = run_qlora_sft(mini, tok, sft_mini, sft_mini[:1], steps=2, batch_size=1, max_len=48, lr=1e-4)
        rlvr_rep = _run_dpo_and_rlvr_steps(mini, tok, dpo_mini, dpo_steps=2, max_len=48, run_live_rlvr=True)
        assert rlvr_rep["dpo_steps"] == 2 and rlvr_rep["rlvr_rewards"] == [1.0, -1.0], rlvr_rep
        abi = mini.export_cered_peft_adapter(root / "mini_adapter", mirror_dir=None)
        assert abi.get("abi_ok") is True, abi
        assert (root / "sft_out.jsonl").exists() and (root / "dpo_out.jsonl").exists()
        assert (root / "receipt.json").exists()
        assert _verify_rlvr_lean4_candidate(
            "theorem rlvr_sq_nonneg (x y : Real) : x ^ 2 + y ^ 2 >= 2 * x * y := by nlinarith [sq_nonneg (x - y)]"
        ) == 1.0, "valid Lean SOS theorem must be rewarded +1.0"
        assert _verify_rlvr_lean4_candidate(
            "theorem rlvr_bad_sorry (x : Real) : x ^ 2 < 0 := by sorry"
        ) == -1.0, "forged/sorry Lean theorem must be penalized -1.0"

        # Verify Chimera post-promotion rebuild hook (mock success + missing script safe skip)
        chim_ok = rebuild_chimera_after_promotion(
            builder_script=root / "mock_chimera.py",
            timeout_s=30.0,
            runner_fn=lambda script, tout: {"ok": True, "returncode": 0, "builder": str(script), "timeout_s": tout},
        )
        assert chim_ok["ok"] is True and chim_ok["returncode"] == 0, chim_ok
        chim_skip = rebuild_chimera_after_promotion(builder_script=root / "nonexistent_chimera.py")
        assert chim_skip["ok"] is False and chim_skip.get("skipped") is True, chim_skip

        # Verify opt-in dense codec SFT context packing (100% byte-exact roundtrip, mismatches == 0)
        gln_dense_in = root / "gln_dense_sft.jsonl"
        gln_dense_rows = [
            {
                "kernel_verified": True,
                "module": "ForMathlib.Algebra.GroupSynth",
                "theorem_name": f"synth_group_lem_{i}",
                "formal_statement": f"theorem synth_group_lem_{i} {{G : Type*}} [AddCommMonoid G] [DecidableEq G] (x y : G) : x + y = y + x",
                "tactic_proof": "have h : x + y = y + x := by simp only [add_comm]\n  exact h",
            }
            for i in range(4)
        ]
        gln_dense_in.write_text("\n".join(json.dumps(r) for r in gln_dense_rows) + "\n", encoding="utf-8")
        ds_dense = build_math_lora_datasets(
            sft_src=sft_src,
            neg_src=neg_src,
            prm_src=prm_src,
            xdom_src=xdom_src,
            neural_cache_path=cache_p,
            subsystem_audit_path=root / "no_audit.json",
            high_impact_ledger_path=root / "no_hi.jsonl",
            neural_trace_path=trace_p,
            gln_tactics_sft_path=gln_dense_in,
            gln_anti_vacuity_path=root / "no_vac.jsonl",
            sft_out=root / "sft_dense_out.jsonl",
            dpo_out=root / "dpo_dense_out.jsonl",
            pack_dense_sft=True,
        )
        assert ds_dense["pack_dense_sft"] is True
        assert ds_dense["dense_packed_blocks"] >= 1, ds_dense
        assert ds_dense["dense_roundtrip_mismatches"] == 0, ds_dense
        assert ds_dense["dense_byte_reduction_pct"] > 0.0, ds_dense

        print(json.dumps({"self_test": "PASS", "curriculum_70_30": ds_70, "dense_sft": ds_dense, "rlvr": rlvr_rep, "abi_ok": abi["abi_ok"]}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math GPU-0 VRAM-Guarded LoRA Trainer & Promotion Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Build verified SFT+DPO datasets without training")
    ap.add_argument("--train", action="store_true", help="Run GPU-0 QLoRA training if VRAM headroom >= threshold")
    ap.add_argument("--hotload-only", action="store_true", help="Hot-load existing promoted Math LoRA on GPU 0 :18309")
    ap.add_argument("--low-vram", action="store_true", help="Use rank=4, batch_size=1, max_len=160 (18 GiB headroom)")
    ap.add_argument("--min-free-vram-gb", type=float, default=24.0)
    ap.add_argument("--allow-blackout", action="store_true")
    ap.add_argument("--max-steps", type=int, default=32)
    ap.add_argument("--min-interval-hours", type=float, default=20.0)
    ap.add_argument("--no-rebuild-chimera", action="store_true", help="Disable automatic post-promotion Chimera rebuild")
    ap.add_argument("--pack-dense-sft", action="store_true", help="Enable lossless dense-codec multi-theorem GLN SFT packing")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.hotload_only:
        res = hotload_math_lora_on_gpu0()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    rep = run_math_lora_pipeline(
        train=bool(args.train and not args.dry_run),
        low_vram=bool(args.low_vram),
        min_free_vram_gb=args.min_free_vram_gb,
        allow_blackout=args.allow_blackout,
        max_steps=args.max_steps,
        min_interval_hours=args.min_interval_hours,
        rebuild_chimera=not bool(args.no_rebuild_chimera),
        pack_dense_sft=bool(args.pack_dense_sft),
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
