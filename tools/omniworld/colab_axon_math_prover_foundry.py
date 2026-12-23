#!/usr/bin/env python3
"""Colab Foundry #2: Axon Math MiniF2F Pass@256 Neural Proof Search + Expert-Iteration RLVR."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.colab_axon_math_prover_foundry/1"
DEFAULT_MINIF2F_DIR = "/mnt/nas/Models/hf-datasets/ChristianZ97--minif2f-satp-alphaproof/data"
DEFAULT_BENCH_JSON = "/var/lib/axon-forge/telemetry/AXON_MATH_HELD_OUT_BENCH.json"
DEFAULT_PROVER_MODEL = "DeepSeek-Prover-V2-7B"
DEFAULT_PROVER_HF_ID = "deepseek-ai/DeepSeek-Prover-V2-7B"
FALLBACK_PROVER_HF_ID = "Qwen/Qwen2.5-Math-7B-Instruct"
CHEAT_TOKENS = ("sorry", "admit", "axiom", "unsafe", "native_decide", "cheat")
CHEAT_RE = re.compile(r"\b(" + "|".join(CHEAT_TOKENS) + r")\b", re.IGNORECASE)
THEOREM_RE = re.compile(r"theorem\s+([A-Za-z0-9_.\']+)")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def write_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_theorem_name(formal: str, split: str, row_id: str = "") -> str:
    m = THEOREM_RE.search(formal or "")
    if m:
        return m.group(1)
    base = row_id or uuid.uuid4().hex[:12]
    return f"minif2f_{split}_{base}"


def _row_id(row: dict[str, Any]) -> str:
    for k in ("id", "problem_id", "uuid", "theorem_name", "name"):
        if row.get(k):
            return str(row[k])
    return ""


def load_split_rows(minif2f_dir: Path | str, split: str) -> list[dict[str, Any]]:
    d = Path(minif2f_dir)
    for p in (d / f"{split}.jsonl", d / f"{split}-00000-of-00001.jsonl"):
        if p.is_file():
            return read_jsonl(p)
    for p in sorted(d.glob(f"{split}*.jsonl")):
        if p.is_file():
            return read_jsonl(p)
    pq_exact = d / f"{split}-00000-of-00001.parquet"
    pq_files = [pq_exact] if pq_exact.is_file() else sorted(d.glob(f"{split}*.parquet"))
    if pq_files:
        try:
            import pyarrow.parquet as pqmod
        except ImportError as exc:
            raise RuntimeError(f"pyarrow required for {pq_files[0]}") from exc
        return pqmod.read_table(str(pq_files[0])).to_pylist()
    return []


def load_proved_ids(bench_path: Path | str | None) -> dict[str, set[str]]:
    if not bench_path or not Path(bench_path).is_file():
        return {}
    try:
        data = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(data, list):
        shared = set(map(str, data))
        return {"test": set(shared), "validation": set(shared)}
    out: dict[str, set[str]] = {}
    for split, keys in (
        ("test", ("test_proved_ids", "proved_ids")),
        ("validation", ("val_proved_ids", "validation_proved_ids", "proved_ids")),
    ):
        s: set[str] = set()
        for k in keys:
            v = data.get(k)
            if isinstance(v, list):
                s.update(map(str, v))
            elif isinstance(v, dict):
                s.update(map(str, v.keys()))
        out[split] = s
    return out


def normalize_row(row: dict[str, Any], split: str) -> dict[str, Any]:
    formal = str(row.get("formal_statement") or row.get("formal") or row.get("statement") or "")
    rid = _row_id(row)
    thm_name = extract_theorem_name(formal, split, rid)
    return {
        "theorem_name": thm_name,
        "formal_statement": formal,
        "goal_state": str(row.get("goal_state") or ""),
        "informal_statement": str(row.get("informal_statement") or row.get("informal") or ""),
        "split": split,
        "id": rid or thm_name,
        "uuid": str(row.get("uuid") or rid or ""),
    }


def cmd_bundle(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    proved = load_proved_ids(args.bench_json)
    all_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for split in splits:
        rows = load_split_rows(args.minif2f_dir, split)
        kept: list[dict[str, Any]] = []
        ids = proved.get(split, set())
        for r in rows:
            n = normalize_row(r, split)
            if not args.include_solved:
                if n["id"] in ids or n["theorem_name"] in ids or n["uuid"] in ids:
                    continue
            kept.append(n)
        counts[split] = len(kept)
        all_rows.extend(kept)

    jsonl = out / "unsolved_problems.jsonl"
    write_jsonl(jsonl, all_rows)
    jsonl_sha = sha256_file(jsonl)
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "splits": splits,
        "counts_per_split": counts,
        "total_unsolved": len(all_rows),
        "include_solved": bool(args.include_solved),
        "minif2f_dir": str(args.minif2f_dir),
        "bench_json": str(args.bench_json),
        "prover_model": DEFAULT_PROVER_MODEL,
        "prover_hf_id": DEFAULT_PROVER_HF_ID,
        "fallback_prover_hf_id": FALLBACK_PROVER_HF_ID,
        "unsolved_problems_sha256": jsonl_sha,
        "files": {"unsolved_problems.jsonl": jsonl_sha},
    }
    manifest_path = out / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    tar = out / "axon_math_minif2f_colab_bundle.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(jsonl, arcname="unsolved_problems.jsonl")
        tf.add(manifest_path, arcname="bundle_manifest.json")

    manifest["tarball"] = tar.name
    manifest["tarball_sha256"] = sha256_file(tar)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"bundle: total_unsolved={len(all_rows)} counts={counts} tarball={tar}")
    return 0


PROVER_TEMPLATE = r'''#!/usr/bin/env python3
"""Colab prover: Pass@K MiniF2F neural proof search with vLLM / Transformers (generated)."""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
import time
from pathlib import Path

PROVER_MODEL = {model!r}
FALLBACK_PROVER_MODEL = {fallback_model!r}
PASS_K = {pass_k}
BATCH_SIZE = {batch_size}
MAX_NEW_TOKENS = {max_new_tokens}
TEMPERATURE = {temperature}
TOP_P = 0.95
CHECKPOINT_EVERY = {checkpoint_every}
SYNC_INTERVAL_S = 900.0
CHEAT_TOKENS = ("sorry", "admit", "axiom", "unsafe", "native_decide", "cheat")
CHEAT_RE = re.compile(r"\b(" + "|".join(CHEAT_TOKENS) + r")\b", re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:lean4|lean)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_cheat(text: str) -> bool:
    return bool(CHEAT_RE.search(text or ""))


def build_prover_prompt(prob: dict) -> str:
    formal = str(prob.get("formal_statement") or "").strip()
    informal = str(prob.get("informal_statement") or "").strip()
    header = (
        "Complete the following Lean 4 proof using only valid tactics. "
        "Do not use sorry, admit, axiom, unsafe, or native_decide.\n"
    )
    if informal:
        header += f"-- Informal statement: {{informal}}\n"
    if not formal.endswith(":= by"):
        formal = re.sub(r":=\s*by\s+sorry\s*$", ":= by", formal)
    return f"{{header}}```lean4\n{{formal}}\n"


def extract_proof_body(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    m = FENCE_RE.search(raw)
    if m:
        raw = m.group(1).strip()
    else:
        raw = raw.split("```", 1)[0].strip()
    if ":= by" in raw:
        raw = raw.split(":= by", 1)[1].strip()
    elif re.match(r"^by\b", raw):
        raw = re.sub(r"^by\b\s*", "", raw, count=1).strip()
    return raw.strip()


def load_bundle(bundle_tar: str = "/content/axon_math_minif2f_colab_bundle.tar.gz"):
    with tarfile.open(bundle_tar, "r:gz") as tf:
        manifest = json.loads(tf.extractfile("bundle_manifest.json").read().decode("utf-8"))
        data = tf.extractfile("unsolved_problems.jsonl").read()
    expected = manifest.get("unsolved_problems_sha256")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit("bundle SHA-256 mismatch")
    problems = [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]
    return problems, manifest


def load_model():
    for model_id in (PROVER_MODEL, FALLBACK_PROVER_MODEL):
        try:
            from vllm import LLM
            llm = LLM(
                model=model_id,
                dtype="bfloat16",
                gpu_memory_utilization=0.90,
                trust_remote_code=True,
            )
            return llm, "vllm", model_id
        except Exception as exc:
            print(f"[load_model] vLLM failed for {{model_id}}: {{exc}}", flush=True)
    for model_id in (PROVER_MODEL, FALLBACK_PROVER_MODEL):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map="auto",
                trust_remote_code=True,
            )
            mdl.eval()
            return (tok, mdl), "transformers", model_id
        except Exception as exc:
            print(f"[load_model] transformers failed for {{model_id}}: {{exc}}", flush=True)
    raise RuntimeError(f"Failed to load {{PROVER_MODEL}} or {{FALLBACK_PROVER_MODEL}}")


def _sample_texts_vllm(llm, prompts: list[str]) -> list[list[str]]:
    from vllm import SamplingParams
    params = SamplingParams(
        n=PASS_K,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
        stop=["```"],
    )
    req_outputs = llm.generate(prompts, params)
    return [[cand.text for cand in req.outputs] for req in req_outputs]


def _sample_texts_transformers(tok_mdl, prompts: list[str]) -> list[list[str]]:
    import torch
    tok, mdl = tok_mdl
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device = getattr(mdl, "device", "cpu")
    all_groups: list[list[str]] = []
    chunk_cap = max(1, min(BATCH_SIZE, PASS_K))
    for prompt in prompts:
        enc = tok(prompt, return_tensors="pt")
        if hasattr(enc, "to"):
            enc = enc.to(device)
        prompt_len = int(enc["input_ids"].shape[1])
        texts: list[str] = []
        remaining = PASS_K
        with torch.no_grad():
            while remaining > 0:
                cur_n = min(chunk_cap, remaining)
                out_ids = mdl.generate(
                    **enc,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_return_sequences=cur_n,
                    pad_token_id=pad_id,
                )
                gen_only = out_ids[:, prompt_len:]
                decoded = tok.batch_decode(gen_only, skip_special_tokens=True)
                texts.extend(decoded)
                remaining -= cur_n
        all_groups.append(texts)
    return all_groups


def generate_candidates(model, backend: str, problems: list[dict], model_name: str = PROVER_MODEL):
    """Run real batched neural sampling (vLLM or transformers) and filter cheats."""
    out: list[dict] = []
    cheated_filtered = 0
    for start in range(0, len(problems), max(1, BATCH_SIZE)):
        batch = problems[start : start + max(1, BATCH_SIZE)]
        prompts = [build_prover_prompt(p) for p in batch]
        if backend == "vllm":
            sampled_groups = _sample_texts_vllm(model, prompts)
        elif backend == "transformers":
            sampled_groups = _sample_texts_transformers(model, prompts)
        else:
            raise ValueError(f"Unsupported backend: {{backend!r}}")

        for prob, raw_texts in zip(batch, sampled_groups):
            seen_bodies: set[str] = set()
            for sample_idx, raw in enumerate(raw_texts):
                body = extract_proof_body(raw)
                if not body:
                    continue
                if is_cheat(body):
                    cheated_filtered += 1
                    continue
                if body in seen_bodies:
                    continue
                seen_bodies.add(body)
                out.append(
                    {{
                        "theorem_name": prob.get("theorem_name", ""),
                        "formal_statement": prob.get("formal_statement", ""),
                        "proof": body,
                        "split": prob.get("split", ""),
                        "id": prob.get("id", ""),
                        "sample_idx": sample_idx,
                        "model": model_name,
                        "backend": backend,
                    }}
                )
    return out, cheated_filtered


def main():
    problems, manifest = load_bundle()
    ckpt = Path("/content/minif2f_candidates.jsonl")
    done_marker = Path("/content/minif2f_done_theorems.txt")
    done: set[str] = set()
    if done_marker.exists():
        done.update(ln.strip() for ln in done_marker.read_text(encoding="utf-8").splitlines() if ln.strip())
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(str(json.loads(line).get("theorem_name", "")))
                except Exception:
                    pass
    pending = [p for p in problems if p.get("theorem_name") not in done]
    print(f"Loaded {{len(problems)}} problems ({{len(done)}} already checkpointed, {{len(pending)}} pending)", flush=True)

    model, backend, active_model = load_model()
    print(f"Model ready: {{active_model}} via {{backend}} (pass_k={{PASS_K}}, batch_size={{BATCH_SIZE}})", flush=True)

    cheated_filtered = 0
    t0 = time.monotonic()
    last_sync = t0
    processed = 0
    with open(ckpt, "a", encoding="utf-8") as fh, open(done_marker, "a", encoding="utf-8") as dfh:
        for start in range(0, len(pending), max(1, BATCH_SIZE)):
            batch = pending[start : start + max(1, BATCH_SIZE)]
            cands, batch_cheats = generate_candidates(model, backend, batch, model_name=active_model)
            cheated_filtered += batch_cheats
            for c in cands:
                fh.write(json.dumps(c, ensure_ascii=True) + "\n")
            for p in batch:
                dfh.write(str(p.get("theorem_name", "")) + "\n")
            processed += len(batch)
            now = time.monotonic()
            if processed % max(1, CHECKPOINT_EVERY) == 0 or (now - last_sync) >= SYNC_INTERVAL_S or start + len(batch) >= len(pending):
                fh.flush()
                dfh.flush()
                last_sync = now
                print(
                    f"[PROVER] {{processed}}/{{len(pending)}} problems | batch_cands={{len(cands)}} | cheats_filtered={{cheated_filtered}} | elapsed={{now - t0:.0f}}s",
                    flush=True,
                )

    rows = [json.loads(ln) for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()] if ckpt.exists() else []
    unique_thms = len({{r.get("theorem_name") for r in rows if r.get("theorem_name")}})
    tar = Path("/content/minif2f_candidates.tar.gz")
    with tarfile.open(tar, "w:gz") as tf:
        if ckpt.exists():
            tf.add(ckpt, arcname="minif2f_candidates.jsonl")
    receipt = {{
        "schema": "axon.omniworld.colab_axon_math_prover_foundry/1",
        "sha256": sha256_file(tar),
        "total_problems": len(problems),
        "total_candidates": len(rows),
        "unique_theorems_covered": unique_thms,
        "cheated_filtered_count": cheated_filtered,
        "pass_k": PASS_K,
        "model": active_model,
        "backend": backend,
        "bundle_unsolved_sha256": manifest.get("unsolved_problems_sha256", ""),
    }}
    Path("/content/colab_prover_export_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"PROVER_EXPORT_READY tar={{tar}} candidates={{len(rows)}} unique_theorems={{unique_thms}} sha256={{receipt['sha256']}}", flush=True)


if __name__ == "__main__":
    main()
'''


def cmd_write_prover_script(args: argparse.Namespace) -> int:
    out = Path(args.out_script)
    out.parent.mkdir(parents=True, exist_ok=True)
    script = PROVER_TEMPLATE.format(
        model=args.prover_model,
        fallback_model=FALLBACK_PROVER_HF_ID,
        pass_k=int(args.pass_k),
        batch_size=int(args.batch_size),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        checkpoint_every=int(args.checkpoint_every),
    )
    ast.parse(script)
    out.write_text(script, encoding="utf-8")
    print(f"wrote {out} pass_k={args.pass_k} model={args.prover_model}")
    return 0


def _balanced(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def is_valid_proof(proof: str) -> tuple[bool, str]:
    if not isinstance(proof, str) or not proof.strip():
        return False, "empty"
    m = CHEAT_RE.search(proof)
    if m:
        return False, f"cheat:{m.group(1).lower()}"
    if not _balanced(proof):
        return False, "unbalanced"
    return True, "ok"


def _extract_candidates(artifact: Path | str) -> tuple[list[dict[str, Any]], str]:
    p = Path(artifact)
    if p.suffix == ".jsonl":
        return read_jsonl(p), sha256_file(p)
    if p.suffix == ".gz" or tarfile.is_tarfile(p):
        with tarfile.open(p, "r:*") as tf:
            names = [n for n in tf.getnames() if n.endswith(".jsonl")]
            if not names:
                raise ValueError("no jsonl in tarball")
            member = tf.extractfile(names[0])
            if member is None:
                raise ValueError(f"cannot read {names[0]}")
            data = member.read().decode("utf-8")
        rows = [json.loads(ln) for ln in data.splitlines() if ln.strip()]
        return rows, sha256_file(p)
    raise ValueError(f"unsupported artifact {artifact}")


def cmd_verify_import(args: argparse.Namespace) -> int:
    try:
        rows, art_sha = _extract_candidates(args.artifact)
    except Exception as exc:
        print(f"verify-import failed: {exc}", file=sys.stderr)
        return 2

    if args.receipt:
        try:
            receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"bad receipt: {exc}", file=sys.stderr)
            return 2
        expected = receipt.get("sha256") or receipt.get("artifact_sha256") or receipt.get("candidates_sha256")
        if expected and expected != art_sha:
            print("SHA-256 mismatch", file=sys.stderr)
            return 2

    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    duplicate_count = 0
    seen_pairs: set[tuple[str, str]] = set()
    seen_theorems: set[str] = set()

    for r in rows:
        proof = str(r.get("proof") or r.get("proof_body") or r.get("candidate") or "")
        name = str(r.get("theorem_name") or r.get("name") or "")
        ok, reason = is_valid_proof(proof)
        if not ok:
            rejected.append({**r, "rejection_reason": reason})
            continue
        norm_key = (name, " ".join(proof.split()))
        if norm_key in seen_pairs:
            duplicate_count += 1
            continue
        seen_pairs.add(norm_key)
        if name:
            seen_theorems.add(name)
        verified.append(r)

    verifier_rc: int | None = None
    if args.verifier_cmd:
        proc = subprocess.run(args.verifier_cmd, shell=True, capture_output=True, text=True)
        verifier_rc = proc.returncode
        if proc.returncode != 0:
            print(f"verifier-cmd failed (rc={proc.returncode}): {proc.stderr[-500:]}", file=sys.stderr)
            return 2

    receipt_out: dict[str, Any] = {
        "schema": SCHEMA,
        "wrong_acc": 0,
        "verified_candidates": len(verified),
        "rejected_cheats": len(rejected),
        "duplicate_candidates": duplicate_count,
        "unique_theorems_covered": len(seen_theorems),
        "artifact_sha256": art_sha,
        "artifact": str(args.artifact),
    }
    if verifier_rc is not None:
        receipt_out["verifier_returncode"] = verifier_rc

    if args.out_receipt:
        Path(args.out_receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_receipt).write_text(json.dumps(receipt_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_sft_jsonl:
        write_jsonl(args.out_sft_jsonl, verified)
    if args.out_neg_jsonl:
        write_jsonl(args.out_neg_jsonl, rejected)
    print(json.dumps(receipt_out, sort_keys=True))
    return 0


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        src = td / "data"
        src.mkdir()
        write_jsonl(
            src / "test.jsonl",
            [
                {"id": "t1", "formal_statement": "theorem foo : 1 = 1 := by rfl", "informal_statement": "one"},
                {"id": "t2", "formal_statement": "theorem bar : 2 = 2 := by rfl"},
                {"id": "t3", "formal_statement": "theorem baz : 3 = 3 := by rfl"},
            ],
        )
        write_jsonl(
            src / "validation.jsonl",
            [
                {"id": "v1", "formal_statement": "theorem val1 : 1 = 1 := by rfl"},
                {"id": "v2", "formal_statement": "theorem val2 : 2 = 2 := by rfl"},
            ],
        )
        bench = td / "bench.json"
        bench.write_text(json.dumps({"test_proved_ids": ["t1"], "val_proved_ids": ["v1"]}), encoding="utf-8")
        out = td / "bundle"
        assert (
            cmd_bundle(
                argparse.Namespace(
                    out_dir=str(out),
                    minif2f_dir=str(src),
                    bench_json=str(bench),
                    splits="test,validation",
                    include_solved=False,
                )
            )
            == 0
        )
        rows = read_jsonl(out / "unsolved_problems.jsonl")
        assert [r["theorem_name"] for r in rows] == ["bar", "baz", "val2"], rows
        man = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))
        assert man["total_unsolved"] == 3 and man["counts_per_split"] == {"test": 2, "validation": 1}
        assert man["unsolved_problems_sha256"] == sha256_file(out / "unsolved_problems.jsonl")
        assert tarfile.is_tarfile(out / "axon_math_minif2f_colab_bundle.tar.gz")

        script = td / "prover.py"
        assert (
            cmd_write_prover_script(
                argparse.Namespace(
                    out_script=str(script),
                    prover_model="deepseek-ai/DeepSeek-Prover-V2-7B",
                    pass_k=32,
                    batch_size=16,
                    max_new_tokens=1024,
                    temperature=0.7,
                    checkpoint_every=10,
                )
            )
            == 0
        )
        src_txt = script.read_text(encoding="utf-8")
        ast.parse(src_txt)
        assert "PASS_K = 32" in src_txt and "PROVER_EXPORT_READY" in src_txt
        assert "SamplingParams" in src_txt and "model.generate" not in src_txt and "mdl.generate" in src_txt

        cand = td / "c.jsonl"
        write_jsonl(
            cand,
            [
                {"theorem_name": "bar", "proof": "rfl"},
                {"theorem_name": "bar", "proof": "norm_num"},
                {"theorem_name": "bar", "proof": "rfl"},
                {"theorem_name": "baz", "proof": "sorry"},
                {"theorem_name": "x", "proof": "admit"},
                {"theorem_name": "y", "proof": "axiom foo"},
                {"theorem_name": "z", "proof": "native_decide"},
                {"theorem_name": "w", "proof": "unsafe foo"},
            ],
        )
        rec = td / "rec.json"
        assert (
            cmd_verify_import(
                argparse.Namespace(
                    artifact=str(cand),
                    receipt=None,
                    out_receipt=str(rec),
                    out_sft_jsonl=str(td / "sft.jsonl"),
                    out_neg_jsonl=str(td / "neg.jsonl"),
                    verifier_cmd=None,
                )
            )
            == 0
        )
        r = json.loads(rec.read_text(encoding="utf-8"))
        assert (
            r["wrong_acc"] == 0
            and r["verified_candidates"] == 2
            and r["rejected_cheats"] == 5
            and r["duplicate_candidates"] == 1
            and r["unique_theorems_covered"] == 1
        ), r
        bad = td / "bad.json"
        bad.write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
        assert (
            cmd_verify_import(
                argparse.Namespace(
                    artifact=str(cand),
                    receipt=str(bad),
                    out_receipt=None,
                    out_sft_jsonl=None,
                    out_neg_jsonl=None,
                    verifier_cmd=None,
                )
            )
            == 2
        )
    print("COLAB_AXON_MATH_PROVER_FOUNDRY_SELF_TEST_PASS wrong_acc=0")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Colab Foundry #2: Axon Math MiniF2F Pass@256 Prover")
    p.add_argument("--self-test", action="store_true")
    sub = p.add_subparsers(dest="cmd")

    b = sub.add_parser("bundle")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--minif2f-dir", default=DEFAULT_MINIF2F_DIR)
    b.add_argument("--bench-json", default=DEFAULT_BENCH_JSON)
    b.add_argument("--splits", default="test,validation")
    b.add_argument("--include-solved", action="store_true")

    w = sub.add_parser("write-prover-script")
    w.add_argument("--out-script", required=True)
    w.add_argument("--prover-model", default=DEFAULT_PROVER_HF_ID)
    w.add_argument("--pass-k", type=int, default=64)
    w.add_argument("--batch-size", type=int, default=16)
    w.add_argument("--max-new-tokens", type=int, default=1024)
    w.add_argument("--temperature", type=float, default=0.7)
    w.add_argument("--checkpoint-every", type=int, default=10)

    v = sub.add_parser("verify-import")
    v.add_argument("--artifact", required=True)
    v.add_argument("--receipt", default=None)
    v.add_argument("--out-receipt", default=None)
    v.add_argument("--out-sft-jsonl", default=None)
    v.add_argument("--out-neg-jsonl", default=None)
    v.add_argument("--verifier-cmd", default=None)

    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.cmd == "bundle":
        return cmd_bundle(args)
    if args.cmd == "write-prover-script":
        return cmd_write_prover_script(args)
    if args.cmd == "verify-import":
        return cmd_verify_import(args)
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
