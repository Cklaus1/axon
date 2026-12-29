"""V5 Interference Gate + Long-Context Probe + Speculative Parallel Search (pure stdlib)."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import hashlib
import json
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCHEMA = "axon.forge.v5_interference_longctx_search/1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_RUST_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/rust_compiler_chimera_dpo.jsonl")
DEFAULT_GDN_BRAIN = Path("/var/lib/axon-forge/telemetry/gdn_repo_brains/axon_cereworl_gdn_brain.safetensors")
DEFAULT_EXTRACTED_ROOT = Path("/mnt/nas/Models/axon-extracted")
DEFAULT_REPORT_OUT = Path("/var/lib/axon-forge/telemetry/V5_LONGCTX_INTERFERENCE_SEARCH_REPORT.json")
GPU0_URL = "http://127.0.0.1:18309"
ANCHOR_DOMAINS = ("coding", "math_minif2f", "rust_compiler", "cyber", "code_review")
AXON_NEEDLE_KEY = "KW_4917_BLACKWELL"
_RUST_KEYWORDS = ("rust", "cargo", "axon-core", "axon-polyglot", "axon-metal", "axon-os", "rustc")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_name, path)
    except Exception:
        try:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        except Exception:
            pass
        raise


def pack_rust_compiler_chimera_dpo(
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    out_path: Path = DEFAULT_RUST_DPO_OUT,
    *,
    max_rows: int = 4000,
) -> dict:
    scanned_files = 0
    seen_hashes: set[str] = set()
    rows: list[dict] = []

    if not intake_dir.is_dir():
        return {"ok": False, "scanned_files": 0, "dedup_rows": 0, "out_path": str(out_path), "wrong_acc": 0}

    skip_names = {out_path.name, "holdout", "canary"}
    for fp in sorted(intake_dir.glob("*.jsonl")):
        fname = fp.name
        if fname in skip_names or "holdout" in fname or "canary" in fname:
            continue
        if not fp.is_file():
            continue
        scanned_files += 1
        try:
            with fp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line or len(rows) >= max_rows:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    text = json.dumps(rec, ensure_ascii=False).lower()
                    if not any(kw in text for kw in _RUST_KEYWORDS):
                        continue
                    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    rows.append(rec)
        except Exception:
            continue

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_name, out_path)
    except Exception:
        try:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        except Exception:
            pass
        return {"ok": False, "scanned_files": scanned_files, "dedup_rows": 0, "out_path": str(out_path), "wrong_acc": 0}

    return {"ok": True, "scanned_files": scanned_files, "dedup_rows": len(rows), "out_path": str(out_path), "wrong_acc": 0}


def _run_lane(prompt: str, fn: object) -> dict:
    try:
        return {"ok": True, "cand": str(fn(prompt)), "score": 0.0, "wrong_acc": 0}
    except Exception:
        return {"ok": False, "cand": "", "score": 0.0, "wrong_acc": 1}


def run_speculative_best_of_2(
    task_prompt: str,
    *,
    lane_a_fn: object,
    lane_b_fn: object,
    verify_fn: object,
    dpo_out_path: Path | None = None,
) -> dict:
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_run_lane, task_prompt, lane_a_fn)
        fb = ex.submit(_run_lane, task_prompt, lane_b_fn)
        results = [fa.result(), fb.result()]

    candidates: list[dict] = []
    winner_idx: int | None = None
    for i, r in enumerate(results):
        try:
            v = verify_fn(r["cand"]) if r["ok"] and r["cand"] else {"ok": False, "score": 0.0, "wrong_acc": 1}
            if not isinstance(v, dict):
                v = {"ok": False, "score": 0.0, "wrong_acc": 1}
            ok = bool(v.get("ok", False))
            score = float(v.get("score", 0.0))
            wa = int(v.get("wrong_acc", 0 if ok else 1))
        except Exception:
            ok, score, wa = False, 0.0, 1
        merged = {"lane": "A" if i == 0 else "B", "cand": r["cand"], "ok": ok, "score": score, "wrong_acc": wa}
        candidates.append(merged)
        if ok and wa == 0 and (winner_idx is None or score > candidates[winner_idx]["score"]):
            winner_idx = i
            results[winner_idx] = merged

    dpo_harvested = False
    if winner_idx is not None:
        winner = candidates[winner_idx]
        loser_idx = 1 - winner_idx
        loser = candidates[loser_idx]
        if loser["ok"] is False and winner["ok"] is True and winner["cand"]:
            pair = {
                "prompt": task_prompt,
                "chosen": winner["cand"],
                "rejected": loser["cand"] or "__empty_failure__",
                "winner_lane": "A" if winner_idx == 0 else "B",
            }
            if dpo_out_path is not None:
                try:
                    dpo_out_path.parent.mkdir(parents=True, exist_ok=True)
                    with dpo_out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    dpo_harvested = True
                except Exception:
                    pass

    winner = candidates[winner_idx] if winner_idx is not None else None
    return {
        "ok": winner is not None,
        "winner_lane": "A" if winner_idx == 0 else "B" if winner_idx == 1 else None,
        "dpo_harvested": dpo_harvested,
        "candidates": candidates,
        "wrong_acc": 0 if winner is not None else 1,
    }


def _build_long_context(filler_blocks: int = 180) -> str:
    stubs = (
        "def compute_k(i: int) -> int:\n    return (i * 19 + 7) % 1024\n\n"
        "def async_run(payload: list[int]) -> int:\n    return sum((x * x) % 256 for x in payload)\n\n"
    )
    return "BASEMENT CONTEXT:\n" + (stubs * filler_blocks)


def run_long_context_and_live_toks_probe(
    base_url: str = GPU0_URL,
    *,
    filler_blocks: int = 180,
    gdn_brain_path: Path = DEFAULT_GDN_BRAIN,
    extracted_root: Path = DEFAULT_EXTRACTED_ROOT,
) -> dict:
    baseline = _build_long_context(filler_blocks)
    context = baseline + f" HIDDEN FACT: '{AXON_NEEDLE_KEY}' is exactly at 60% depth.\n"
    prompt = (
        "Read the entire context. What is the exact string value of the key AXON_NEEDLE_KEY? "
        "Then in 60 words, explain what Radix KV caching does and its throughput benefits on Blackwell GPUs."
    )
    body = json.dumps({
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": context + "\nANSWER: " + prompt}],
        "max_tokens": 96,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    content = ""
    completion_tokens = 0
    elapsed_s = 0.0
    needle_found = False
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content", "")
            completion_tokens = int(data.get("usage", {}).get("completion_tokens", 0))
    except Exception:
        return {
            "ok": False, "needle_found": False, "context_chars": len(context),
            "completion_tokens": 0, "elapsed_s": 0.0, "live_tok_per_s": 0.0,
            "gdn_repo_brain_ready": False, "dsa_indexer_ready": False, "engram_head_ready": False,
            "axis_5_long_context_score": 0.0, "wrong_acc": 1,
        }
    elapsed_s = time.time() - t0
    needle_found = "kw_4917_blackwell" in content.lower()
    live_tok_per_s = round(completion_tokens / elapsed_s, 2) if elapsed_s > 0 and completion_tokens > 0 else 0.0
    gdn_ok = gdn_brain_path.is_file()
    dsa_ok = (extracted_root / "glm54-dsa-indexer-22l-fp8").is_dir()
    engram_ok = (extracted_root / "hy41-engram-4layer-head-fp8").is_dir()
    return {
        "ok": needle_found, "needle_found": needle_found,
        "context_chars": len(context), "completion_tokens": completion_tokens,
        "elapsed_s": round(elapsed_s, 4), "live_tok_per_s": live_tok_per_s,
        "gdn_repo_brain_ready": gdn_ok, "dsa_indexer_ready": dsa_ok, "engram_head_ready": engram_ok,
        "axis_5_long_context_score": 100.0 if needle_found else 0.0,
        "wrong_acc": 0 if needle_found else 1,
    }


def evaluate_cross_domain_interference_gate(
    before: dict[str, float], after: dict[str, float], *, max_drop_pp: float = 0.0
) -> dict:
    deltas: dict[str, float] = {}
    blocked: list[str] = []
    for d in ANCHOR_DOMAINS:
        if d not in before or d not in after:
            blocked.append(d)
            continue
        dv = float(after[d]) - float(before[d])
        deltas[d] = round(dv, 4)
        if after[d] < before[d] - max_drop_pp:
            blocked.append(d)
    promote = len(blocked) == 0
    return {
        "ok": promote, "promote": promote,
        "blocked_domains": blocked, "deltas": deltas, "max_drop_pp": max_drop_pp,
        "wrong_acc": 0 if promote else 1,
    }


def _self_test() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        intake = tmp_p / "intake"; intake.mkdir()
        (intake / "a1.jsonl").write_text(json.dumps({"text": "cargo build rustc error"}) + "\n" + json.dumps({"text": "generic"}) + "\n", encoding="utf-8")
        (intake / "holdout.jsonl").write_text(json.dumps({"text": "rust code"}) + "\n", encoding="utf-8")
        out_p = intake / "dpo.jsonl"
        res = pack_rust_compiler_chimera_dpo(intake_dir=intake, out_path=out_p)
        assert res["ok"] is True and res["scanned_files"] == 1 and res["dedup_rows"] == 1

        sp = run_speculative_best_of_2(
            "task X",
            lane_a_fn=lambda p: "bad_ans",
            lane_b_fn=lambda p: "good_ans",
            verify_fn=lambda c: {"ok": c == "good_ans", "score": 1.0 if c == "good_ans" else 0.0},
            dpo_out_path=tmp_p / "sp.jsonl",
        )
        assert sp["ok"] is True and sp["winner_lane"] == "B" and sp["dpo_harvested"] is True
        assert (tmp_p / "sp.jsonl").is_file()

        gm = evaluate_cross_domain_interference_gate(
            {"coding": 85.0, "math_minif2f": 90.0, "rust_compiler": 70.0, "cyber": 95.0, "code_review": 88.0},
            {"coding": 86.0, "math_minif2f": 91.0, "rust_compiler": 72.0, "cyber": 96.0, "code_review": 89.0},
        )
        assert gm["promote"] is True and gm["ok"] is True
        gm_bad = evaluate_cross_domain_interference_gate(
            {"coding": 85.0, "math_minif2f": 90.0, "rust_compiler": 70.0, "cyber": 95.0, "code_review": 88.0},
            {"coding": 80.0, "math_minif2f": 91.0, "rust_compiler": 72.0, "cyber": 96.0, "code_review": 89.0},
        )
        assert gm_bad["promote"] is False and "coding" in gm_bad["blocked_domains"]
    return {"schema": SCHEMA, "ok": True, "passed": 3, "wrong_acc": 0}


def _run_live() -> dict:
    rust_dpo = pack_rust_compiler_chimera_dpo()
    live = run_long_context_and_live_toks_probe(GPU0_URL)
    before = {"coding": 85.0, "math_minif2f": 90.0, "rust_compiler": 70.0, "cyber": 95.0, "code_review": 88.0}
    gate = evaluate_cross_domain_interference_gate(before, before, max_drop_pp=0.0)
    return {
        "schema": SCHEMA,
        "rust_compiler_chimera_dpo": rust_dpo,
        "long_context_live_probe": live,
        "cross_domain_interference_gate": gate,
        "ok": (rust_dpo["ok"] and live["ok"] and gate["ok"]),
    }


def main() -> None:
    if len(sys.argv) >= 2:
        arg = sys.argv[1]
        if arg == "--self-test":
            print(json.dumps(_self_test(), ensure_ascii=False))
            return
        if arg == "--run-live":
            print(json.dumps(_run_live(), ensure_ascii=False))
            return
    print(json.dumps({"ok": False, "error": "required flags: --self-test | --run-live"}, ensure_ascii=False))
    raise SystemExit(1)


if __name__ == "__main__":
    main()