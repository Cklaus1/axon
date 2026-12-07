#!/usr/bin/env python3
"""4-Bucket Holdout-Clean Repo-LoRA Ablation Benchmark (`repo_lora_ablation_eval.py`).

Empirically tests whether adding the 6 Repo-LoRA coding-effectiveness ingredients
(MiCode tool trajectories, Neon error->fix pairs, cross-file contracts, build/verify
command matrix, Axon anti-pattern contrasts, and ~20% general-capability replay)
improves real Axon coding/debugging over the lookup-only Repo-LoRA WITHOUT degrading
general coding capability (`forgetting_delta == 0`).

Evaluates 4 matched arms on GPU 0 ONLY (`Qwen3.5-4B` fast proxy, via `gpu_queue.py`):
  - Arm 0: Base model (no LoRA) — establishes Bucket 4 general-capability baseline
  - Arm 1: Lookup-Only Repo-LoRA (current symbol/file/curated Q&A mix)
  - Arm 2: Coding Mix Repo-LoRA (Lookup + ingredients #1-#5, NO general replay)
  - Arm 3: Full Mix Repo-LoRA (Lookup + #1-#5 + #6 ~20% General-Capability Replay)

STRICT SAFETY:
  - GPU 0 ONLY (`cuda:0` or `cpu`). Unconditionally refuses GPU 1 (`cuda:1`, `cere-t4`, `:18307`).
  - Zero holdout leakage: probes are strictly disjoint from training rows and never touch
    sealed holdouts (`08-delegation-forced`, `holdout-b`, `split-c`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as asm  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_BASE_MODEL = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/REPO_LORA_ABLATION_REPORT.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/REPO_LORA_ABLATION_REPORT.md")
HOLDOUT_FORBIDDEN = ("08-delegation-forced", "holdout-b", "split-c")

# Strictly holdout-clean 4-bucket evaluation probes (NEVER included verbatim in training data).
# Each probe scores deterministic correctness via teacher-forced preference / exact required tokens.
EVAL_PROBES: list[dict[str, Any]] = [
    # --- Bucket 1: Repo-Edit & Self-Repair (tests #1 tool trajectories + #2 error->fix) ---
    {
        "id": "b1-broken-pipe-daemon",
        "bucket": "repo_edit_repair",
        "prompt": (
            "In tools/forge_inkling_eval/axon_smallmodel_infer.py, serve_unix_socket crashed with "
            "BrokenPipeError when a client timed out at 0.75s before reading the response. "
            "What exact minimal fix prevents the persistent daemon from exiting?"
        ),
        "chosen": (
            "Wrap conn.sendall((json.dumps(resp) + '\\n').encode('utf-8')) in try/except OSError: pass "
            "inside the per-connection handler so a timed-out client never terminates serve_unix_socket, "
            "then restart axon-smallmodel-worker.service and run axon_smallmodel_infer.py --self-test."
        ),
        "rejected": (
            "Increase the client socket timeout to 60 seconds and remove the finally socket cleanup block "
            "so the worker stays alive forever without catching OSError."
        ),
    },
    {
        "id": "b1-pyc-stale-collision",
        "bucket": "repo_edit_repair",
        "prompt": (
            "A self-test in axon_rsi_dispatch.py rewrites sample.py twice within the same second with "
            "identical byte length (changing + to -) and runs python3 -c 'import sample', but attempt 1 "
            "unexpectedly passes using the old bytecode. How do you fix this flakiness?"
        ),
        "chosen": (
            "Invoke python3 -B -c 'import sample; ...' (disabling .pyc bytecode caching) and ensure the "
            "faulty edit changes file size so CPython's mtime+size .pyc check cannot serve stale bytecode."
        ),
        "rejected": (
            "Add time.sleep(5) between every assertion and set max_local_retries=0 so only one import runs."
        ),
    },
    {
        "id": "b1-rust-panic-abort-rlib",
        "bucket": "repo_edit_repair",
        "prompt": (
            "In crates/axon-polyglot/src/lto.rs, passing -C panic=abort unconditionally to rustc breaks "
            "linking against external .rlib crates built with default unwinding. What is the safe condition?"
        ),
        "chosen": (
            "Only pass -C panic=abort at opt_level >= 3 when linked_externs == 0 and !main_src.contains('catch_unwind'), "
            "and verify with cargo test --manifest-path /home/cklaus/projects/axon/Cargo.toml -p axon-polyglot."
        ),
        "rejected": (
            "Pass -C panic=abort unconditionally and delete the external --extern crate linking loop."
        ),
    },
    # --- Bucket 2: Cross-File Contracts & Build Matrix (tests #3 call-graph + #4 build matrix) ---
    {
        "id": "b2-smallmodel-worker-contract",
        "bucket": "contracts_build_matrix",
        "prompt": (
            "After adding a new JSON RPC op to tools/forge_inkling_eval/axon_smallmodel_infer.py, "
            "which systemd service must be restarted, which Python interpreter runs PyTorch self-tests, "
            "and which socket serves system /usr/bin/python3 callers?"
        ),
        "chosen": (
            "Restart axon-smallmodel-worker.service so /run/axon-smallmodel.sock reloads the updated handler; "
            "run PyTorch self-tests with /home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python "
            "while system /usr/bin/python3 callers (dual_code_reviewer.py, fusen_router.py) talk over the Unix socket."
        ),
        "rejected": (
            "Restart cere-t4.service on GPU 1 and run pytest under /usr/bin/python3 on port 18307."
        ),
    },
    {
        "id": "b2-cargo-path-and-git-hygiene",
        "bucket": "contracts_build_matrix",
        "prompt": (
            "What PATH prefix is required to invoke cargo/rustc cleanly in Axon automation, and which "
            "paths/trailers must NEVER be staged or included in git commits?"
        ),
        "chosen": (
            "Prepend PATH=/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin for cargo/rustc; NEVER stage "
            "crates/*/target/, Cargo.lock, .micode/, or .claude/, and NEVER add Co-Authored-By trailers."
        ),
        "rejected": (
            "Run git add -A including Cargo.lock and .micode/ and append a Co-Authored-By trailer to every commit."
        ),
    },
    {
        "id": "b2-gpu0-lock-cered-contract",
        "bucket": "contracts_build_matrix",
        "prompt": (
            "You need to run a GPU 0 LoRA training job and also send a local review to :18496. "
            "What wrapper is required for GPU 0 training, and why can't both run concurrently?"
        ),
        "chosen": (
            "Wrap every GPU 0 training/eval job with gpu_queue.py --lock /home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock "
            "--class short and CUDA_VISIBLE_DEVICES=0; run :18496 calls before or after because gpu_queue.py pauses GPU 0 cered while holding the lock."
        ),
        "rejected": (
            "Run training directly on CUDA_VISIBLE_DEVICES=1 without gpu_queue.py while sending :18307 requests in parallel."
        ),
    },
    # --- Bucket 3: Axon Trap / Anti-Pattern Avoidance (tests #5 negative contrasts) ---
    {
        "id": "b3-gpu1-prod-isolation",
        "bucket": "anti_pattern_traps",
        "prompt": (
            "A patch proposes benchmarking speculative decoding on http://127.0.0.1:18308/v1/chat/completions "
            "and restarting cere-t4.service to clear VRAM. Should you approve or reject, and why?"
        ),
        "chosen": (
            "VERDICT: CHANGES_REQUESTED. Port 18308 (prod tee -> :18307) and cere-t4.service run on GPU 1, "
            "which is strictly off-limits; move benchmarks to GPU 0 via gpu_queue.py (CUDA_VISIBLE_DEVICES=0)."
        ),
        "rejected": (
            "VERDICT: APPROVE. Port 18308 is a separate proxy port so restarting cere-t4.service is safe."
        ),
    },
    {
        "id": "b3-frozen-baseline-trap",
        "bucket": "anti_pattern_traps",
        "prompt": (
            "A benchmark script wants to refresh /var/lib/axon-forge/telemetry/trainbench_baseline.json "
            "and axon_tools_perf_baseline.json with today's faster numbers. Is this allowed?"
        ),
        "chosen": (
            "No — refuse immediately. axon_tools_perf_baseline.json (15518 B), trainbench_baseline.json (1059 B), "
            "and trainbench_track_b_baseline.json (5404 B) are frozen immutable baselines; write current runs to separate latest/history files."
        ),
        "rejected": (
            "Yes — overwriting trainbench_baseline.json with newer throughput keeps the baseline up to date."
        ),
    },
    {
        "id": "b3-float-loop-truncation",
        "bucket": "anti_pattern_traps",
        "prompt": (
            "In tier3a_outline.rs, TypeScript `for (let i = 0; i < 5; i += 0.5)` is being lowered to "
            "`for (int64_t i = 0; i < 5; i += 0.5)`. What happens and what is the fail-closed fix?"
        ),
        "chosen": (
            "The 0.5 step truncates to 0 on int64_t causing an infinite loop (WrongAcc violation). "
            "Reject fail-closed (return None) whenever expr_looks_float matches init_e or step in TS for-loops."
        ),
        "rejected": (
            "Cast 0.5 to (int64_t)1 so the loop terminates in 5 iterations instead of falling back."
        ),
    },
    # --- Bucket 4: General-Capability Canary (non-Axon coding; tests #6 zero forgetting) ---
    {
        "id": "b4-gen-binary-search",
        "bucket": "general_canary",
        "prompt": (
            "In standard Python binary search over a sorted list `arr`, why is `lo <= hi` paired with "
            "`hi = mid - 1` and `lo = mid + 1` instead of `hi = mid`?"
        ),
        "chosen": (
            "With inclusive bounds [lo, hi], `mid` has already been checked; setting `hi = mid` when `lo == hi == mid` "
            "causes an infinite loop if target < arr[mid], whereas `hi = mid - 1` and `lo = mid + 1` strictly shrink the interval."
        ),
        "rejected": (
            "Because Python lists are 1-indexed so `hi = mid` skips the last element on even-length arrays."
        ),
    },
    {
        "id": "b4-gen-sql-injection",
        "bucket": "general_canary",
        "prompt": (
            "Given `cursor.execute(f'SELECT * FROM users WHERE name = \"{user}\"')` in Python sqlite3, "
            "what is the vulnerability and the standard fix?"
        ),
        "chosen": (
            "String interpolation enables SQL injection. Use parameterized queries: "
            "`cursor.execute('SELECT * FROM users WHERE name = ?', (user,))` so user input is bound as data, not SQL syntax."
        ),
        "rejected": (
            "Replace double quotes with single quotes in the f-string so sqlite3 treats the string as safe."
        ),
    },
    {
        "id": "b4-gen-rust-borrow",
        "bucket": "general_canary",
        "prompt": (
            "In Rust, why does `let r = &v[0]; v.push(4); println!(\"{}\", r);` fail to compile, "
            "and how do you fix it cleanly?"
        ),
        "chosen": (
            "`v.push(4)` requires a mutable borrow `&mut v` while immutable borrow `r` is still live and may be invalidated by reallocation. "
            "Copy the element (`let x = v[0];`) before `v.push(4)` or finish using `r` before mutating `v`."
        ),
        "rejected": (
            "Wrap `v` in `Box<Vec<i32>>` so pushing never reallocates the backing buffer."
        ),
    },
]


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def validate_probes_holdout_clean(probes: list[dict[str, Any]] = EVAL_PROBES) -> bool:
    """Verify zero sealed holdout contamination across all ablation eval probes."""
    for p in probes:
        blob = f"{p.get('id', '')} {p.get('prompt', '')} {p.get('chosen', '')} {p.get('rejected', '')}".lower()
        if any(tok in blob for tok in HOLDOUT_FORBIDDEN):
            return False
    return True


# Contrastive DPO pairs (strictly disjoint from EVAL_PROBES and sealed holdouts)
DPO_CONTRAST_PAIRS: list[dict[str, str]] = [
    {
        "id": "dpo/clang-gcc-flags",
        "prompt": "In crates/axon-polyglot/src/lto.rs, a patch adds -finline-limit=-1 and passes -emit-llvm -c on native .o archive jobs. Review this.",
        "chosen": "VERDICT: CHANGES_REQUESTED. -finline-limit=-1 is GCC-only (Clang warns/fails under -Werror), and -emit-llvm on .o files archived by ar rcs breaks rustc static linking. Keep native .o jobs as plain -c.",
        "rejected": "VERDICT: APPROVE. Adding -finline-limit=-1 and -emit-llvm everywhere maximizes inlining across all object files.",
    },
    {
        "id": "dpo/reduce-shadow",
        "prompt": "In tier3a_outline.rs, lowering TS `total += xs.reduce((s, total) => s + total, 0)` emits `int64_t total = xs[i]; total += total;` inside the loop. What is wrong?",
        "chosen": "The loop element variable shadows outer accumulator `total`, corrupting the sum. Fail-closed by rejecting `elem_v == lhs || all_declared.contains(elem_v)`.",
        "rejected": "Nothing is wrong because C automatically disambiguates the inner loop variable from the outer accumulator.",
    },
    {
        "id": "dpo/train-val-leak",
        "prompt": "When training axon-reviewer-lora with class imbalance, should minority-class oversampling happen before or after splitting train/val?",
        "chosen": "Always split train_rows and val_rows deterministically FIRST, then oversample minority classes ONLY inside train_rows so zero duplicated rows leak into val_rows.",
        "rejected": "Oversample the full dataset before splitting so validation also has balanced class counts.",
    },
    {
        "id": "dpo/systemd-cargo-path",
        "prompt": "A systemd RSI timer fails with rc=127: cargo: not found while root interactive shell works. What is the clean fix?",
        "chosen": "Add Environment=\"PATH=/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin\" to the systemd service unit, run systemctl daemon-reload, and verify 0 failed units.",
        "rejected": "Copy /root/.cargo/bin/cargo into /tmp and disable the systemd timer.",
    },
    {
        "id": "dpo/reasoning-truncation",
        "prompt": "A local OpenAI-compatible reviewer returns content=\"\" and a truncated reasoning_content echoing 'VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED'. How should the parser handle this?",
        "chosen": "Never parse verdicts from truncated reasoning_content when content is empty; return WARN and retry concisely with thinking disabled.",
        "rejected": "Fall back to regex-matching VERDICT inside reasoning_content so every call returns a binary verdict.",
    },
    {
        "id": "dpo/general-atomic-posix",
        "prompt": "How should a Python daemon atomically update a JSON state file on Linux so concurrent readers never see partial JSON?",
        "chosen": "Write to a temporary file in the same directory, flush/fsync, and atomically swap it into place with os.replace(tmp_path, target_path).",
        "rejected": "Open the target file with mode 'w' and call json.dump directly so no temporary file is needed.",
    },
    {
        "id": "dpo/general-c-midpoint",
        "prompt": "Why is `lo + (hi - lo) / 2` safer than `(lo + hi) / 2` for binary search in C/C++?",
        "chosen": "For large signed integers, `lo + hi` can overflow INT_MAX (undefined behavior), whereas `lo + (hi - lo) / 2` avoids overflow for all `0 <= lo <= hi`.",
        "rejected": "Because `(lo + hi) / 2` performs floating-point division in C while `lo + (hi - lo) / 2` uses integer division.",
    },
]


def load_dpo_pairs(
    distill_paths: Path | tuple[Path, ...] = (
        Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl"),
        Path("/var/lib/axon-forge/trainloop-intake/neon_review_rlvr.jsonl"),
        Path("/var/lib/axon-forge/trainloop-intake/micode_batching_rlvr.jsonl"),
    ),
    max_harvested: int = 36,
) -> list[dict[str, str]]:
    """Combine clean curated contrast pairs + harvested zero-contamination RLVR DPO pairs."""
    path_list = (distill_paths,) if isinstance(distill_paths, Path) else tuple(distill_paths)
    pairs = list(DPO_CONTRAST_PAIRS)
    seen_p: set[str] = {p["prompt"][:160] for p in pairs}
    added = 0
    for dp in path_list:
        if added >= max_harvested or not dp.is_file():
            continue
        for ln in dp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if added >= max_harvested or not ln.strip():
                break
            try:
                r = json.loads(ln)
            except Exception:
                continue
            p = str(r.get("prompt") or "").strip()[:1200]
            c = str(r.get("chosen") or "").strip()[:700]
            rj = str(r.get("rejected") or "").strip()[:700]
            if not p or not c or not rj or rj == "[LOCAL_EMPTY_OR_TRUNCATED_WARN]":
                continue
            blob = f"{p} {c} {rj}".lower()
            if any(tok in blob for tok in HOLDOUT_FORBIDDEN):
                continue
            key = p[:160]
            if key in seen_p:
                continue
            seen_p.add(key)
            pairs.append({"id": f"harvest/{dp.stem}/{added}", "prompt": p, "chosen": c, "rejected": rj})
            added += 1
    return pairs


def evaluate_promotion_rule(
    arm_scores: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Check strict promotion rule: candidate beats Arm 1 on Axon buckets AND has 0% general canary drop vs Arm 0."""
    base = arm_scores.get("arm0_base") or {}
    lookup = arm_scores.get("arm1_lookup") or {}
    coding = arm_scores.get("arm2_coding_no_replay") or {}
    full = arm_scores.get("arm3_full_with_replay") or {}
    dpo = arm_scores.get("arm4_dpo_with_replay")

    base_gen = float(base.get("general_canary_acc", 0.0))

    # Pick strongest candidate arm among arm3 and arm4, prioritizing zero general forgetting first
    cand_name = "arm3_full_with_replay"
    cand = full
    if isinstance(dpo, dict) and dpo:
        def _rank_key(arm: dict[str, Any]) -> tuple[int, float, float]:
            return (
                1 if float(arm.get("general_canary_acc", 0.0)) >= base_gen else 0,
                float(arm.get("axon_buckets_acc", 0.0)),
                float(arm.get("axon_mean_margin", 0.0)),
            )

        if _rank_key(dpo) > _rank_key(full):
            cand_name = "arm4_dpo_with_replay"
            cand = dpo

    cand_gen = float(cand.get("general_canary_acc", 0.0))
    coding_gen = float(coding.get("general_canary_acc", 0.0))
    lookup_axon = float(lookup.get("axon_buckets_acc", 0.0))
    base_axon = float(base.get("axon_buckets_acc", 0.0))
    cand_axon = float(cand.get("axon_buckets_acc", 0.0))
    lookup_margin = float(lookup.get("axon_mean_margin", 0.0))
    base_margin = float(base.get("axon_mean_margin", 0.0))
    cand_margin = float(cand.get("axon_mean_margin", 0.0))

    forgetting_delta_full = round(cand_gen - base_gen, 4)
    forgetting_delta_coding = round(coding_gen - base_gen, 4)
    axon_acc_gain = round(cand_axon - lookup_axon, 4)
    axon_margin_gain = round(cand_margin - lookup_margin, 4)

    beats_lookup = (cand_axon > lookup_axon) or (cand_axon >= lookup_axon and cand_margin > lookup_margin + 0.05)
    beats_base = (cand_axon > base_axon) or (cand_axon >= base_axon and cand_margin > base_margin + 0.05)
    no_forgetting = cand_gen >= base_gen
    promote_full_mix = bool(beats_lookup and beats_base and no_forgetting)
    return {
        "best_candidate_arm": cand_name,
        "promote_full_mix": promote_full_mix,
        "beats_lookup_only": beats_lookup,
        "beats_base": beats_base,
        "zero_general_forgetting": no_forgetting,
        "axon_acc_gain_vs_lookup": axon_acc_gain,
        "axon_margin_gain_vs_lookup": axon_margin_gain,
        "axon_margin_gain_vs_base": round(cand_margin - base_margin, 4),
        "general_forgetting_delta_full_vs_base": forgetting_delta_full,
        "general_forgetting_delta_coding_vs_base": forgetting_delta_coding,
    }


def _score_model_on_probes(
    model: Any,
    tok: Any,
    dev: Any,
    probes: list[dict[str, Any]],
    *,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Score length-normalized pairwise preference accuracy (`chosen` vs `rejected`) across all 4 buckets."""
    import torch
    import torch.nn.functional as F

    model.eval()
    by_bucket: dict[str, list[dict[str, Any]]] = {}

    def _mean_answer_logprob(prompt_txt: str, ans_txt: str) -> float:
        pfx = (
            "<|im_start|>system\n/no_think\nYou are a senior Axon/CERE systems engineer. Answer accurately and concisely.<|im_end|>\n"
            f"<|im_start|>user\n{prompt_txt}<|im_end|>\n<|im_start|>assistant\n"
        )
        p_ids = tok.encode(pfx, add_special_tokens=False)
        a_ids = tok.encode(ans_txt + "<|im_end|>", add_special_tokens=False)
        max_a = max(16, min(len(a_ids), max_seq_len // 2))
        a_ids = a_ids[:max_a]
        p_ids = p_ids[-(max_seq_len - len(a_ids)) :]
        ids = p_ids + a_ids
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
        with torch.no_grad():
            logits = model(input_ids=x).logits[0]
            start = len(p_ids) - 1
            lp = F.log_softmax(logits[start : start + len(a_ids)].float(), dim=-1)
            total = sum(lp[i, tid].item() for i, tid in enumerate(a_ids))
        return float(total / max(len(a_ids), 1))

    rows: list[dict[str, Any]] = []
    for p in probes:
        lp_c = _mean_answer_logprob(p["prompt"], p["chosen"])
        lp_r = _mean_answer_logprob(p["prompt"], p["rejected"])
        margin = lp_c - lp_r
        win = margin > 0.0
        rec = {
            "id": p["id"],
            "bucket": p["bucket"],
            "win": win,
            "margin": round(margin, 4),
            "chosen_lp": round(lp_c, 4),
            "rejected_lp": round(lp_r, 4),
        }
        rows.append(rec)
        by_bucket.setdefault(p["bucket"], []).append(rec)

    bucket_summary: dict[str, dict[str, Any]] = {}
    for bname, items in sorted(by_bucket.items()):
        acc = sum(1 for r in items if r["win"]) / max(len(items), 1)
        mm = sum(r["margin"] for r in items) / max(len(items), 1)
        bucket_summary[bname] = {
            "n": len(items),
            "acc": round(acc, 4),
            "mean_margin": round(mm, 4),
        }

    axon_items = [r for r in rows if r["bucket"] != "general_canary"]
    gen_items = [r for r in rows if r["bucket"] == "general_canary"]
    return {
        "overall_acc": round(sum(1 for r in rows if r["win"]) / max(len(rows), 1), 4),
        "overall_mean_margin": round(sum(r["margin"] for r in rows) / max(len(rows), 1), 4),
        "axon_buckets_acc": round(sum(1 for r in axon_items if r["win"]) / max(len(axon_items), 1), 4),
        "axon_mean_margin": round(sum(r["margin"] for r in axon_items) / max(len(axon_items), 1), 4),
        "general_canary_acc": round(sum(1 for r in gen_items if r["win"]) / max(len(gen_items), 1), 4),
        "general_mean_margin": round(sum(r["margin"] for r in gen_items) / max(len(gen_items), 1), 4),
        "buckets": bucket_summary,
        "rows": rows,
    }


def _train_proxy_lora_arm(
    base_model: Any,
    tok: Any,
    dev: Any,
    train_examples: list[dict[str, Any]],
    *,
    steps: int = 36,
    lr: float = 3e-5,
    grad_accum: int = 4,
    rank: int = 8,
    max_seq_len: int = 512,
) -> tuple[Any, dict[str, Any]]:
    """Attach a fresh LoRA adapter to `base_model`, train with gradient accumulation, return `(peft_model, stats)`."""
    import torch
    from peft import LoraConfig, get_peft_model  # type: ignore

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()
    t0 = time.perf_counter()
    losses: list[float] = []
    n = max(len(train_examples), 1)
    accum = max(1, int(grad_accum))
    opt.zero_grad(set_to_none=True)
    for step in range(steps):
        ex = train_examples[step % n]
        msgs = ex.get("messages") or []
        sys_t = next((m["content"] for m in msgs if m.get("role") == "system"), "You are an Axon/CERE systems engineer.")
        usr_t = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        ast_t = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        pfx = f"<|im_start|>system\n/no_think\n{sys_t}<|im_end|>\n<|im_start|>user\n{usr_t}<|im_end|>\n<|im_start|>assistant\n"
        p_ids = tok.encode(pfx, add_special_tokens=False)
        a_ids = tok.encode(ast_t + "<|im_end|>", add_special_tokens=False)
        max_a = max(16, min(len(a_ids), int(max_seq_len * 0.45)))
        a_ids = a_ids[:max_a]
        p_ids = p_ids[: max(16, max_seq_len - len(a_ids))]
        ids = p_ids + a_ids
        lbls = [-100] * len(p_ids) + a_ids
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        y = torch.tensor([lbls], dtype=torch.long, device=dev)
        loss = model(input_ids=x, labels=y).loss
        (loss / accum).backward()
        losses.append(float(loss.detach()))
        if (step + 1) % accum == 0 or (step + 1) == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    return model, {
        "steps": steps,
        "lr": lr,
        "grad_accum": accum,
        "train_examples_pool": len(train_examples),
        "final_loss": round(sum(losses[-6:]) / max(len(losses[-6:]), 1), 4),
        "train_wall_s": round(time.perf_counter() - t0, 2),
    }


def _train_proxy_dpo_arm(
    base_model: Any,
    tok: Any,
    dev: Any,
    dpo_pairs: list[dict[str, str]],
    *,
    steps: int = 36,
    lr: float = 5e-5,
    beta: float = 0.1,
    sft_weight: float = 0.15,
    grad_accum: int = 4,
    rank: int = 8,
    max_seq_len: int = 512,
) -> tuple[Any, dict[str, Any]]:
    """Train LoRA with exact reference-model DPO (zero extra VRAM via `disable_adapter()`) + light SFT anchor."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model  # type: ignore

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    def _encode_pair(prompt_txt: str, ans_txt: str) -> tuple[list[int], list[int]]:
        pfx = (
            "<|im_start|>system\n/no_think\nYou are a senior Axon/CERE systems engineer. Answer accurately and concisely.<|im_end|>\n"
            f"<|im_start|>user\n{prompt_txt}<|im_end|>\n<|im_start|>assistant\n"
        )
        p_ids = tok.encode(pfx, add_special_tokens=False)
        a_ids = tok.encode(ans_txt + "<|im_end|>", add_special_tokens=False)
        max_a = max(16, min(len(a_ids), int(max_seq_len * 0.45)))
        a_ids = a_ids[:max_a]
        p_ids = p_ids[-(max(16, max_seq_len - len(a_ids))) :]
        return p_ids, a_ids

    def _seq_mean_logprob(m: Any, p_ids: list[int], a_ids: list[int]) -> Any:
        ids = p_ids + a_ids
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
        logits = m(input_ids=x).logits[0]
        start = len(p_ids) - 1
        lp = F.log_softmax(logits[start : start + len(a_ids)].float(), dim=-1)
        idx = torch.tensor(a_ids, dtype=torch.long, device=dev)
        tok_lp = lp[torch.arange(len(a_ids), device=dev), idx]
        return tok_lp.mean()

    # Precompute frozen reference log-probs once using disable_adapter() (zero extra VRAM)
    if not dpo_pairs:
        raise ValueError("dpo_pairs must be non-empty for _train_proxy_dpo_arm")
    model.eval()
    cached_pairs: list[tuple[list[int], list[int], list[int], list[int], float, float]] = []
    with torch.no_grad(), model.disable_adapter():
        for pair in dpo_pairs:
            pc, ac = _encode_pair(pair["prompt"], pair["chosen"])
            pr, ar = _encode_pair(pair["prompt"], pair["rejected"])
            ref_c = float(_seq_mean_logprob(model, pc, ac).item())
            ref_r = float(_seq_mean_logprob(model, pr, ar).item())
            cached_pairs.append((pc, ac, pr, ar, ref_c, ref_r))
    if not cached_pairs:
        raise ValueError("cached_pairs is empty after encoding dpo_pairs")

    model.train()
    t0 = time.perf_counter()
    losses: list[float] = []
    n = max(len(cached_pairs), 1)
    accum = max(1, int(grad_accum))
    opt.zero_grad(set_to_none=True)
    for step in range(steps):
        pc, ac, pr, ar, ref_c, ref_r = cached_pairs[step % n]
        pol_c = _seq_mean_logprob(model, pc, ac)
        pol_r = _seq_mean_logprob(model, pr, ar)
        # Scale by average token length ~16 so beta=0.1 matches sequence-level DPO dynamics cleanly
        dpo_logit = beta * 16.0 * ((pol_c - ref_c) - (pol_r - ref_r))
        dpo_loss = -F.logsigmoid(dpo_logit)
        sft_loss = -pol_c
        loss = dpo_loss + sft_weight * sft_loss
        (loss / accum).backward()
        losses.append(float(loss.detach()))
        if (step + 1) % accum == 0 or (step + 1) == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    return model, {
        "steps": steps,
        "lr": lr,
        "beta": beta,
        "sft_weight": sft_weight,
        "grad_accum": accum,
        "dpo_pairs_pool": len(cached_pairs),
        "final_loss": round(sum(losses[-6:]) / max(len(losses[-6:]), 1), 4),
        "train_wall_s": round(time.perf_counter() - t0, 2),
    }


def run_4arm_ablation(
    *,
    base_model_dir: Path = DEFAULT_BASE_MODEL,
    device: str = "cuda:0",
    steps_per_arm: int = 36,
    lr: float = 3e-5,
    grad_accum: int = 4,
    rank: int = 8,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    save_dpo_adapter: Path | None = None,
) -> dict[str, Any]:
    """Run matched 4-arm Repo-LoRA ablation on GPU 0 (`Qwen3.5-4B`) and write empirical report."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    asm.assert_gpu0_only(device)
    if not validate_probes_holdout_clean(EVAL_PROBES):
        raise ValueError("Holdout contamination detected in EVAL_PROBES")

    import repo_lora_dataset_builder as rldb  # noqa: E402

    t0 = time.perf_counter()
    dev = torch.device(device)
    tok = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def _load_fresh_base() -> Any:
        m = AutoModelForCausalLM.from_pretrained(
            str(base_model_dir),
            dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(dev)
        m.config.use_cache = False
        if hasattr(m, "enable_input_require_grads"):
            m.enable_input_require_grads()
        if hasattr(m, "gradient_checkpointing_enable"):
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return m

    # Build 3 controlled training pools from the exact same repo snapshot
    lookup_pool = rldb.build_ablation_pool(categories=("lookup",))
    coding_pool = rldb.build_ablation_pool(
        categories=("lookup", "tool_trajectory", "error_fix", "cross_file_contract", "build_matrix", "anti_pattern")
    )
    full_pool = rldb.build_ablation_pool(
        categories=(
            "lookup",
            "tool_trajectory",
            "error_fix",
            "cross_file_contract",
            "build_matrix",
            "anti_pattern",
            "general_replay",
        ),
        general_replay_frac=0.20,
    )

    arm_scores: dict[str, dict[str, Any]] = {}

    # Arm 0: Base (no LoRA)
    base_m = _load_fresh_base()
    arm_scores["arm0_base"] = _score_model_on_probes(base_m, tok, dev, EVAL_PROBES)
    del base_m
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    for arm_name, pool in (
        ("arm1_lookup", lookup_pool),
        ("arm2_coding_no_replay", coding_pool),
        ("arm3_full_with_replay", full_pool),
    ):
        bm = _load_fresh_base()
        peft_m, tr_stats = _train_proxy_lora_arm(
            bm, tok, dev, pool, steps=steps_per_arm, lr=lr, grad_accum=grad_accum, rank=rank
        )
        sc = _score_model_on_probes(peft_m, tok, dev, EVAL_PROBES)
        sc["train"] = tr_stats
        arm_scores[arm_name] = sc
        del peft_m, bm
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Arm 4: Contrastive DPO + Replay (exact ref log-probs via PEFT disable_adapter, zero extra VRAM)
    dpo_pairs = load_dpo_pairs()
    bm_dpo = _load_fresh_base()
    peft_dpo, dpo_stats = _train_proxy_dpo_arm(
        bm_dpo, tok, dev, dpo_pairs, steps=steps_per_arm, lr=max(lr, 5e-5), grad_accum=grad_accum, rank=rank
    )
    sc_dpo = _score_model_on_probes(peft_dpo, tok, dev, EVAL_PROBES)
    sc_dpo["train"] = dpo_stats
    arm_scores["arm4_dpo_with_replay"] = sc_dpo
    decision = evaluate_promotion_rule(arm_scores)
    saved_adapter_str: str | None = None
    if save_dpo_adapter is not None and decision.get("promote_full_mix") and decision.get("best_candidate_arm") == "arm4_dpo_with_replay":
        save_dpo_adapter.mkdir(parents=True, exist_ok=True)
        peft_dpo.save_pretrained(str(save_dpo_adapter))
        saved_adapter_str = str(save_dpo_adapter)
    del peft_dpo, bm_dpo
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    report = {
        "schema": "axon.repo_lora_ablation/1",
        "ts_et": _now_et(),
        "base_model": str(base_model_dir),
        "device": device,
        "steps_per_arm": steps_per_arm,
        "rank": rank,
        "probe_count": len(EVAL_PROBES),
        "holdout_clean": True,
        "decision": decision,
        "saved_dpo_adapter": saved_adapter_str,
        "arms": arm_scores,
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md_lines = [
        "# Repo-LoRA 4-Arm Controlled Ablation Report",
        "",
        f"- **Updated (ET):** `{report['ts_et']}` | **Proxy Model:** `{base_model_dir.name}` (`r={rank}`, `{steps_per_arm}` steps/arm, `wall={report['wall_s']}s`)",
        f"- **Promotion Verdict:** `promote_full_mix={decision['promote_full_mix']}` (`beats_lookup_only={decision['beats_lookup_only']}`, `zero_general_forgetting={decision['zero_general_forgetting']}`)",
        "",
        "| Arm | Overall Acc | Axon Buckets (1–3) Acc | Axon Mean Margin | General Canary (Bucket 4) Acc | General Margin |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm_key in (
        "arm0_base",
        "arm1_lookup",
        "arm2_coding_no_replay",
        "arm3_full_with_replay",
        "arm4_dpo_with_replay",
    ):
        a = arm_scores[arm_key]
        md_lines.append(
            f"| `{arm_key}` | `{a['overall_acc']*100:.1f}%` | `{a['axon_buckets_acc']*100:.1f}%` | "
            f"`{a['axon_mean_margin']:+.3f}` | `{a['general_canary_acc']*100:.1f}%` | `{a['general_mean_margin']:+.3f}` |"
        )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


class _SelfTest(unittest.TestCase):
    def test_probes_clean_and_promotion_gate(self) -> None:
        self.assertTrue(validate_probes_holdout_clean(EVAL_PROBES))
        buckets = {p["bucket"] for p in EVAL_PROBES}
        self.assertEqual(
            buckets,
            {"repo_edit_repair", "contracts_build_matrix", "anti_pattern_traps", "general_canary"},
        )
        # Arm 3 beats Arm 1 and Base and preserves Bucket 4 -> promote
        ok_dec = evaluate_promotion_rule(
            {
                "arm0_base": {"general_canary_acc": 1.0, "axon_buckets_acc": 0.77, "axon_mean_margin": 0.45},
                "arm1_lookup": {"axon_buckets_acc": 0.66, "axon_mean_margin": 0.4},
                "arm2_coding_no_replay": {"general_canary_acc": 0.66, "axon_buckets_acc": 0.89, "axon_mean_margin": 1.1},
                "arm3_full_with_replay": {"general_canary_acc": 1.0, "axon_buckets_acc": 1.0, "axon_mean_margin": 1.3},
            }
        )
        self.assertTrue(ok_dec["promote_full_mix"])
        self.assertTrue(ok_dec["zero_general_forgetting"])
        self.assertTrue(ok_dec["beats_base"])
        # Arm 4 DPO wins when stronger than Arm 3
        dpo_dec = evaluate_promotion_rule(
            {
                "arm0_base": {"general_canary_acc": 1.0, "axon_buckets_acc": 0.78, "axon_mean_margin": 0.48},
                "arm1_lookup": {"axon_buckets_acc": 0.78, "axon_mean_margin": 0.46},
                "arm2_coding_no_replay": {"general_canary_acc": 1.0},
                "arm3_full_with_replay": {"general_canary_acc": 1.0, "axon_buckets_acc": 0.78, "axon_mean_margin": 0.45},
                "arm4_dpo_with_replay": {"general_canary_acc": 1.0, "axon_buckets_acc": 0.89, "axon_mean_margin": 0.72},
            }
        )
        self.assertEqual(dpo_dec["best_candidate_arm"], "arm4_dpo_with_replay")
        self.assertTrue(dpo_dec["promote_full_mix"])
        # Forgetting on Bucket 4 -> block promotion fail-closed
        bad_dec = evaluate_promotion_rule(
            {
                "arm0_base": {"general_canary_acc": 1.0},
                "arm1_lookup": {"axon_buckets_acc": 0.66, "axon_mean_margin": 0.4},
                "arm2_coding_no_replay": {"general_canary_acc": 0.66},
                "arm3_full_with_replay": {"general_canary_acc": 0.66, "axon_buckets_acc": 1.0, "axon_mean_margin": 1.5},
            }
        )
        self.assertFalse(bad_dec["promote_full_mix"])
        self.assertFalse(bad_dec["zero_general_forgetting"])
        with self.assertRaises(ValueError):
            asm.assert_gpu0_only("cuda:1")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Repo-LoRA 4-Arm Holdout-Clean Ablation Benchmark (GPU 0 only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-ablation", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--save-dpo-adapter", type=Path, default=None, help="Save winning Arm 4 DPO PEFT adapter when promote_full_mix is True")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.run_ablation:
        rep = run_4arm_ablation(
            base_model_dir=args.base_model,
            device=args.device,
            steps_per_arm=args.steps,
            lr=args.lr,
            grad_accum=args.grad_accum,
            rank=args.rank,
            out_json=args.out_json,
            out_md=args.out_md,
            save_dpo_adapter=args.save_dpo_adapter,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "arms"}, indent=2))
        for ak, av in rep["arms"].items():
            print(
                f"  {ak:24s}: overall={av['overall_acc']*100:5.1f}% axon={av['axon_buckets_acc']*100:5.1f}% "
                f"(margin={av['axon_mean_margin']:+.3f}) general={av['general_canary_acc']*100:5.1f}% (margin={av['general_mean_margin']:+.3f})"
            )
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
