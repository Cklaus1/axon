#!/usr/bin/env python3
"""Extract exact CERE qwen4_exp T=1 and T=2 hidden states for Looped-Qwen3.8-Coder-v2 training.

Uses CERE's opt-in CERE_LOOP_CAPTURE_FILE hook during /v1/chat/completions prefill on GPU 0 cered
so captured activations match FP4-Local + PLE + GDN + QSA + Looped-Core bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from v5_compiler_oracle import build_multiturn_repair_rows  # noqa: E402

TOKENIZER_DIR = "/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-FP4-Local"
MAGIC = 0x4C504332


def read_capture_file(path: Path) -> tuple[torch.Tensor, int]:
    """Read one or more concatenated capture chunks -> BF16 tensor [total_n, n_states, 10240]."""
    raw = path.read_bytes()
    off = 0
    chunks: list[torch.Tensor] = []
    n_states_ref = -1
    while off + 16 <= len(raw):
        magic, n, hc_dim, n_states = struct.unpack_from("<IIII", raw, off)
        off += 16
        if magic != MAGIC or hc_dim != 10240:
            raise ValueError(f"bad capture header magic={hex(magic)} hc_dim={hc_dim} at off={off-16}")
        if n_states_ref < 0:
            n_states_ref = n_states
        chunk_bytes = n * hc_dim * 2
        states = []
        for _ in range(n_states):
            arr = np.frombuffer(raw, dtype=np.uint16, count=n * hc_dim, offset=off).copy()
            off += chunk_bytes
            t = torch.from_numpy(arr).view(torch.bfloat16).view(n, hc_dim)
            states.append(t)
        chunks.append(torch.stack(states, dim=1))
    if not chunks:
        raise ValueError(f"empty capture file: {path}")
    return torch.cat(chunks, dim=0), n_states_ref


def prefill_messages_via_cered(
    port: int,
    messages: list[dict[str, str]],
    enable_thinking: bool,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Trigger exact prefill (max_tokens=1) on cered /v1/chat/completions for arbitrary multi-turn messages."""
    body = {
        "model": "Qwen3.8-Flash-Next",
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def prefill_chat_via_cered(port: int, user_prompt: str, assistant_resp: str, enable_thinking: bool) -> dict[str, Any]:
    """Trigger exact prefill (max_tokens=1) on cered /v1/chat/completions."""
    return prefill_messages_via_cered(
        port=port,
        messages=[
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_resp},
        ],
        enable_thinking=enable_thinking,
    )


def _truncate_text_tokens(tok: Any, text: str, max_tokens: int, *, middle_out: bool = False) -> str:
    ids = tok.encode(text.strip(), add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text.strip()
    if middle_out:
        half = max_tokens // 2
        return tok.decode(ids[:half] + ids[-half:], skip_special_tokens=False).strip()
    return tok.decode(ids[:max_tokens], skip_special_tokens=False).strip()


def prepare_multiturn_repair_pair(
    tok: Any,
    user_turn_1: str,
    assistant_turn_1: str,
    user_turn_2: str,
    final_response: str,
    enable_thinking: bool = True,
    max_turn1_prompt_tokens: int = 448,
    max_turn1_resp_tokens: int = 256,
    max_turn2_prompt_tokens: int = 192,
    max_resp_tokens: int = 160,
) -> tuple[list[dict[str, str]], list[int], int, int]:
    """Prepare a 2-turn compiler-repair conversation and exact `(start_tok, end_tok)` of the final assistant turn."""
    u1 = _truncate_text_tokens(tok, user_turn_1, max_turn1_prompt_tokens, middle_out=True)
    a1 = _truncate_text_tokens(tok, assistant_turn_1, max_turn1_resp_tokens, middle_out=False)
    u2 = _truncate_text_tokens(tok, user_turn_2, max_turn2_prompt_tokens, middle_out=False)

    r_ids = tok.encode(final_response.strip(), add_special_tokens=False)[:max_resp_tokens]
    if len(r_ids) < 2 or not u1 or not a1 or not u2:
        return [], [], 0, 0
    resp_clean = tok.decode(r_ids, skip_special_tokens=False).strip()
    if not resp_clean:
        return [], [], 0, 0

    msgs = [
        {"role": "user", "content": u1},
        {"role": "assistant", "content": a1},
        {"role": "user", "content": u2},
        {"role": "assistant", "content": resp_clean},
    ]
    full_str = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    full_ids = tok.encode(full_str, add_special_tokens=False)

    empty_msgs = msgs[:-1] + [{"role": "assistant", "content": ""}]
    empty_str = tok.apply_chat_template(
        empty_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    marker = "<|im_end|>\n<|im_start|>assistant\n"
    idx = empty_str.rfind(marker)
    if idx < 0:
        return [], [], 0, 0
    start_tok = len(tok.encode(empty_str[:idx], add_special_tokens=False))
    end_idx = full_str.rfind(marker)
    if end_idx <= idx:
        return [], [], 0, 0
    end_tok = len(tok.encode(full_str[:end_idx], add_special_tokens=False))
    if end_tok <= start_tok + 1 or end_tok > len(full_ids):
        return [], [], 0, 0
    return msgs, full_ids, start_tok, end_tok


def prepare_pair(
    tok: Any,
    user_prompt: str,
    response: str,
    enable_thinking: bool,
    max_prompt_tokens: int = 896,
    max_resp_tokens: int = 160,
) -> tuple[str, str, list[int], int, int]:
    """Truncate cleanly and compute exact (start_tok, end_tok) of response inside rendered chat tokens."""
    p_ids = tok.encode(user_prompt, add_special_tokens=False)
    if len(p_ids) > max_prompt_tokens:
        half = max_prompt_tokens // 2
        user_prompt = tok.decode(p_ids[:half] + p_ids[-half:], skip_special_tokens=False)

    r_ids = tok.encode(response.strip(), add_special_tokens=False)[:max_resp_tokens]
    if len(r_ids) < 2:
        return "", "", [], 0, 0
    resp_clean = tok.decode(r_ids, skip_special_tokens=False).strip()
    if not resp_clean:
        return "", "", [], 0, 0

    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": resp_clean},
    ]
    full_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    full_ids = tok.encode(full_str, add_special_tokens=False)

    # Locate exact start of assistant response content via empty-assistant template prefix.
    empty_msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": ""},
    ]
    empty_str = tok.apply_chat_template(empty_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    marker = "<|im_end|>\n<|im_start|>assistant\n"
    idx = empty_str.rfind(marker)
    if idx < 0:
        return "", "", [], 0, 0
    prefix_str = empty_str[:idx]
    start_tok = len(tok.encode(prefix_str, add_special_tokens=False))
    end_idx = full_str.rfind(marker)
    if end_idx <= idx:
        return "", "", [], 0, 0
    end_tok = len(tok.encode(full_str[:end_idx], add_special_tokens=False))
    if end_tok <= start_tok + 1 or end_tok > len(full_ids):
        return "", "", [], 0, 0
    return user_prompt, resp_clean, full_ids, start_tok, end_tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18319)
    ap.add_argument("--capture-file", type=Path, default=Path("/tmp/looped_test/cap.bin"))
    ap.add_argument("--data-dir", type=Path, default=Path("/var/lib/axon-forge/looped_coder_data"))
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--mode", choices=["t2_all", "t1_oracle", "repair_turns"], required=True)
    ap.add_argument("--max-dapo", type=int, default=260)
    ap.add_argument("--max-direct", type=int, default=160)
    ap.add_argument("--max-repair", type=int, default=180)
    ap.add_argument("--repair-jsonl", type=Path, default=None, help="Optional prebuilt multi-turn repair jsonl")
    ap.add_argument("--max-resp-tokens", type=int, default=144)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

    dapo_rows: list[dict[str, Any]] = []
    direct_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    if args.mode == "repair_turns":
        if args.repair_jsonl is not None and args.repair_jsonl.is_file():
            repair_rows = [json.loads(l) for l in args.repair_jsonl.open(encoding="utf-8") if l.strip()]
            repair_rows = repair_rows[: (2 if args.smoke else args.max_repair)]
        else:
            dapo_src = args.data_dir / "coding_dapo_train.jsonl"
            repair_rows = build_multiturn_repair_rows(dapo_src, max_rows=(2 if args.smoke else args.max_repair))
    else:
        dapo_rows = [json.loads(l) for l in (args.data_dir / "coding_dapo_train.jsonl").open() if l.strip()]
        direct_rows = [json.loads(l) for l in (args.data_dir / "direct_identity_train.jsonl").open() if l.strip()]

        if args.smoke:
            dapo_rows = dapo_rows[:2]
            direct_rows = direct_rows[:2]
        else:
            dapo_rows = dapo_rows[: args.max_dapo]
            direct_rows = direct_rows[: args.max_direct]

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    skipped = 0

    def capture_one(
        item_id: str,
        kind: str,
        user_prompt: str,
        response: str,
        enable_thinking: bool,
    ) -> dict[str, Any] | None:
        nonlocal skipped
        u_clean, r_clean, full_ids, start_tok, end_tok = prepare_pair(
            tok,
            user_prompt,
            response,
            enable_thinking=enable_thinking,
            max_prompt_tokens=896,
            max_resp_tokens=args.max_resp_tokens,
        )
        if not u_clean:
            skipped += 1
            return None
        if args.capture_file.exists():
            args.capture_file.unlink()
        try:
            res = prefill_chat_via_cered(args.port, u_clean, r_clean, enable_thinking=enable_thinking)
        except Exception as e:
            print(f"  [warn] cered err on {item_id}: {e}", flush=True)
            skipped += 1
            return None
        if not args.capture_file.exists():
            skipped += 1
            return None
        acts, n_states = read_capture_file(args.capture_file)
        if acts.shape[0] != len(full_ids):
            # Strict exact-alignment guard: skip rare tokenization mismatches instead of training on shifted tokens.
            skipped += 1
            return None
        # Row t predicts token t+1; response tokens are full_ids[start_tok:end_tok].
        resp_acts = acts[start_tok - 1 : end_tok - 1].clone()  # [resp_len, n_states, 10240] BF16
        prompt_end_act = acts[start_tok - 1].clone()  # [n_states, 10240] BF16
        targets = torch.tensor(full_ids[start_tok:end_tok], dtype=torch.int32)
        return {
            "id": item_id,
            "kind": kind,
            "enable_thinking": enable_thinking,
            "n_states": n_states,
            "resp_acts": resp_acts,
            "prompt_end_act": prompt_end_act,
            "targets": targets,
        }

    def capture_repair_turn(
        item_id: str,
        kind: str,
        user_turn_1: str,
        assistant_turn_1: str,
        user_turn_2: str,
        final_response: str,
        diag_code: int,
        diag_name: str,
        enable_thinking: bool = True,
    ) -> dict[str, Any] | None:
        nonlocal skipped
        msgs, full_ids, start_tok, end_tok = prepare_multiturn_repair_pair(
            tok,
            user_turn_1=user_turn_1,
            assistant_turn_1=assistant_turn_1,
            user_turn_2=user_turn_2,
            final_response=final_response,
            enable_thinking=enable_thinking,
            max_resp_tokens=args.max_resp_tokens,
        )
        if not msgs:
            skipped += 1
            return None
        if args.capture_file.exists():
            args.capture_file.unlink()
        try:
            prefill_messages_via_cered(
                args.port,
                msgs,
                enable_thinking=enable_thinking,
            )
        except Exception as e:
            print(f"  [warn] cered repair err on {item_id}: {e}", flush=True)
            skipped += 1
            return None
        if not args.capture_file.exists():
            skipped += 1
            return None
        acts, n_states = read_capture_file(args.capture_file)
        if acts.shape[0] != len(full_ids):
            skipped += 1
            return None
        resp_acts = acts[start_tok - 1 : end_tok - 1].clone()
        prompt_end_act = acts[start_tok - 1].clone()
        targets = torch.tensor(full_ids[start_tok:end_tok], dtype=torch.int32)
        return {
            "id": item_id,
            "kind": kind,
            "diag_code": int(diag_code),
            "diag_name": str(diag_name),
            "enable_thinking": enable_thinking,
            "n_states": n_states,
            "resp_acts": resp_acts,
            "prompt_end_act": prompt_end_act,
            "targets": targets,
        }

    if args.mode == "repair_turns":
        print(f"[extract repair_turns] Extracting {len(repair_rows)} 2-turn compiler-repair conversations...", flush=True)
        for i, row in enumerate(repair_rows):
            pid = str(row.get("id") or row.get("pair_id") or f"repair_{i:04d}")
            dc = int(row.get("diag_code", 7))
            dn = str(row.get("diag_name", "assertion_fail"))
            u1 = str(row.get("prompt") or (row.get("messages_chosen", [{}])[0].get("content", "")))
            a1 = str(row.get("rejected") or (row.get("messages_chosen", [{}, {}])[1].get("content", "")))
            u2 = str(row.get("repair_prompt") or (row.get("messages_chosen", [{}, {}, {}])[2].get("content", "")))
            a2_chosen = str(row.get("chosen") or (row.get("messages_chosen", [{}, {}, {}, {}])[3].get("content", "")))
            c = capture_repair_turn(pid, "repair_chosen", u1, a1, u2, a2_chosen, dc, dn, enable_thinking=True)
            r = capture_repair_turn(pid, "repair_rejected", u1, a1, u2, a1, dc, dn, enable_thinking=True)
            if c is not None and r is not None:
                records.append(
                    {
                        "pair_id": pid,
                        "kind": "repair_pair",
                        "diag_code": dc,
                        "diag_name": dn,
                        "chosen": c,
                        "rejected": r,
                    }
                )
            elif c is not None:
                records.append(
                    {
                        "pair_id": pid,
                        "kind": "repair_sft",
                        "diag_code": dc,
                        "diag_name": dn,
                        "chosen": c,
                    }
                )
            if (i + 1) % 25 == 0 or i + 1 == len(repair_rows):
                el = time.perf_counter() - t0
                print(
                    f"  repair {i+1}/{len(repair_rows)} kept={len(records)} skipped={skipped} elapsed={el:.1f}s",
                    flush=True,
                )
    elif args.mode == "t2_all":
        print(f"[extract t2_all] Extracting {len(dapo_rows)} DAPO pairs + {len(direct_rows)} direct examples...", flush=True)
        for i, row in enumerate(dapo_rows):
            c = capture_one(row["id"], "dapo_chosen", row["prompt"], row["chosen"], enable_thinking=True)
            r = capture_one(row["id"], "dapo_rejected", row["prompt"], row["rejected"], enable_thinking=True)
            if c is not None and r is not None:
                records.append({"pair_id": row["id"], "kind": "dapo_pair", "chosen": c, "rejected": r})
            if (i + 1) % 25 == 0 or i + 1 == len(dapo_rows):
                el = time.perf_counter() - t0
                print(f"  dapo {i+1}/{len(dapo_rows)} kept={len(records)} skipped={skipped} elapsed={el:.1f}s", flush=True)
        n_dapo = len(records)
        for i, row in enumerate(direct_rows):
            d = capture_one(row["id"], "direct_chosen", row["prompt"], row["chosen"], enable_thinking=False)
            if d is not None:
                records.append({"pair_id": row["id"], "kind": "direct_sft", "chosen": d})
            if (i + 1) % 30 == 0 or i + 1 == len(direct_rows):
                el = time.perf_counter() - t0
                print(f"  direct {i+1}/{len(direct_rows)} kept={len(records)-n_dapo} skipped={skipped} elapsed={el:.1f}s", flush=True)
    else:
        print(f"[extract t1_oracle] Extracting T=1 oracle on {len(dapo_rows)} DAPO + {len(direct_rows)} direct...", flush=True)
        for i, row in enumerate(dapo_rows):
            c = capture_one(row["id"], "dapo_chosen_t1", row["prompt"], row["chosen"], enable_thinking=True)
            if c is not None:
                records.append({"pair_id": row["id"], "kind": "t1_dapo", "chosen": c})
            if (i + 1) % 40 == 0 or i + 1 == len(dapo_rows):
                print(f"  t1_dapo {i+1}/{len(dapo_rows)} kept={len(records)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        for i, row in enumerate(direct_rows):
            d = capture_one(row["id"], "direct_chosen_t1", row["prompt"], row["chosen"], enable_thinking=False)
            if d is not None:
                records.append({"pair_id": row["id"], "kind": "t1_direct", "chosen": d})
            if (i + 1) % 40 == 0 or i + 1 == len(direct_rows):
                print(f"  t1_direct {i+1}/{len(direct_rows)} kept={len(records)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, args.out_file)
    mb = args.out_file.stat().st_size / (1024 * 1024)
    print(f"Saved {len(records)} records ({mb:.1f} MB, skipped={skipped}) -> {args.out_file} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
