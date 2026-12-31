#!/usr/bin/env python3
"""canary_swap_executor.py — Option D: Shadow-Build & Automated Verified Executor Swap Gate.

Pure-stdlib, CPU-only. Stages a compiled `libcere_executor.so` (and optional `cered` binary)
atomically into a candidate directory, then evaluates a promotion gate (fail-closed) against
the currently-live baseline.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import hashlib


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def update_toml_library_sha(toml_text: str, new_sha: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", new_sha):
        raise ValueError(f"invalid sha256: {new_sha!r}")
    if not re.search(r'library_sha256\s*=\s*"[0-9a-fA-F]{64}"\s*$', toml_text, re.MULTILINE):
        raise ValueError("`library_sha256` key not found in TOML text")
    return re.sub(
        r'library_sha256\s*=\s*"[0-9a-fA-F]{64}"',
        lambda m: f'library_sha256 = "{new_sha}"',
        toml_text,
        flags=re.MULTILINE,
    )


def update_lock_backend_sha(lock_data: dict, new_sha: str) -> dict:
    import copy
    if not re.fullmatch(r"[0-9a-fA-F]{64}", new_sha):
        raise ValueError(f"invalid sha256: {new_sha!r}")
    updated = copy.deepcopy(lock_data)
    if "backend_build_sha256" in updated:
        updated["backend_build_sha256"] = new_sha
    if isinstance(updated.get("native"), dict) and "library_sha256" in updated["native"]:
        updated["native"]["library_sha256"] = new_sha
    return updated


def _atomic_write(path: Path, data: bytes | str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(data, bytes):
        with open(tmp, "wb") as f:
            f.write(data)
    else:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
    import os
    os.replace(tmp, path)


def evaluate_canary_promotion_gate(
    baseline: dict,
    candidate: dict,
    *,
    min_passed: int = 6,
    min_tok_s_ratio: float = 0.95,
) -> dict:
    reasons: list[str] = []
    if candidate.get("wrong_acc", 1) != 0:
        reasons.append("wrong_acc != 0")
    if candidate.get("passed", 0) < min_passed:
        reasons.append(f"passed < {min_passed}")
    if not candidate.get("ready", False):
        reasons.append("not_ready")
    cand_tok_s = float(candidate.get("sustained_tok_per_s", 0.0) or 0.0)
    base_tok_s = float(baseline.get("sustained_tok_per_s", 0.0) or 0.0)
    if base_tok_s <= 0.0:
        reasons.append("invalid_baseline_tok_s")
    elif cand_tok_s < base_tok_s * min_tok_s_ratio:
        reasons.append("tok_s_regression")

    promote = not reasons
    ratio = (
        cand_tok_s / base_tok_s
        if base_tok_s > 0.0
        else 0.0
    )
    return {
        "ok": promote,
        "promote": promote,
        "wrong_acc": 0 if promote else 1,
        "tok_s_ratio": round(ratio, 4),
        "reasons": reasons,
    }


def stage_candidate_artifacts(
    src_so: Path,
    src_cered: Path | None,
    stage_dir: Path,
) -> dict:
    stage_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"artifacts": []}

    import os
    import tempfile

    def _stage(src: Path, target: Path) -> str:
        fd, tmp = tempfile.mkstemp(dir=stage_dir, prefix=f".tmp_" + target.name)
        os.close(fd)
        shutil.copy2(src, tmp)
        if sha256_file(Path(tmp)) != sha256_file(src):
            os.unlink(tmp)
            raise RuntimeError(f"SHA256 mismatch for {src.name}")
        os.replace(tmp, target)
        return sha256_file(target)

    if not src_so.exists():
        raise FileNotFoundError(f"Source so not found: {src_so}")
    target_so = stage_dir / "libcere_executor.so"
    so_sha = _stage(src_so, target_so)
    manifest["artifacts"].append({"name": "libcere_executor.so", "sha256": so_sha})

    if src_cered is not None and src_cered.exists():
        target_cered = stage_dir / "cered"
        cered_sha = _stage(src_cered, target_cered)
        manifest["artifacts"].append({"name": "cered", "sha256": cered_sha})

    manifest_path = stage_dir / "CANDIDATE_MANIFEST.json"
    _atomic_write(manifest_path, json.dumps(manifest, indent=2))
    return manifest


def run_self_test() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # Test 1: sha256_file
        f = tmp_dir / "data.bin"
        f.write_bytes(b"hello")
        assert len(sha256_file(f)) == 64

        # Test 2: update_toml_library_sha
        toml = 'library_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"'
        new = "1" * 64
        assert new in update_toml_library_sha(toml, new)
        try:
            update_toml_library_sha('unrelated = "x"', new)
            assert False, "should have raised ValueError"
        except ValueError:
            pass

        # Test 3: update_lock_backend_sha
        lock = {"backend_build_sha256": "0" * 64, "native": {"library_sha256": "0" * 64, "name": "lib"}}
        upd = update_lock_backend_sha(lock, new)
        assert upd["backend_build_sha256"] == new
        assert upd["native"]["library_sha256"] == new
        assert upd["native"]["name"] == "lib"
        assert lock["backend_build_sha256"] == "0" * 64  # original unchanged

        # Test 4: stage_candidate_artifacts
        src_so = tmp_dir / "lib" / "libcere_executor.so"
        src_so.parent.mkdir(); src_so.write_bytes(b"fake-so-bytes")
        stage = tmp_dir / "stage"
        m = stage_candidate_artifacts(src_so, None, stage)
        assert m["artifacts"][0]["name"] == "libcere_executor.so"
        assert (stage / "libcere_executor.so").read_bytes() == b"fake-so-bytes"
        assert (stage / "CANDIDATE_MANIFEST.json").exists()

        # Test 5: evaluate_canary_promotion_gate — PASS
        baseline = {"sustained_tok_per_s": 30.0, "passed": 7, "wrong_acc": 0}
        cand_ok = {"sustained_tok_per_s": 31.0, "passed": 7, "wrong_acc": 0, "ready": True}
        res = evaluate_canary_promotion_gate(baseline, cand_ok)
        assert res["ok"] is True and res["wrong_acc"] == 0

        # Test 6: FAIL-CLOSED on wrong_acc
        cand_bad = {**cand_ok, "wrong_acc": 1}
        res = evaluate_canary_promotion_gate(baseline, cand_bad)
        assert res["ok"] is False and res["wrong_acc"] == 1

        # Test 7: FAIL-CLOSED on tok/s regression
        cand_slow = {**cand_ok, "sustained_tok_per_s": 20.0}
        res = evaluate_canary_promotion_gate(baseline, cand_slow)
        assert res["ok"] is False and "tok_s_regression" in res["reasons"]

    return {"self_test": "PASS", "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Option D: Shadow-Build & Automated Verified Executor Swap Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage-from-build", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    if args.stage_from_build:
        build_dir = Path("/home/cklaus/projects/aicoding/cere/ai-cere/build/native-cerepack-v4")
        release_dir = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release")
        stage_dir = Path("/var/lib/axon-forge/stage/candidate")
        src_so = build_dir / "libcere_executor.so"
        src_cered = release_dir / "cered"
        manifest = stage_candidate_artifacts(src_so, src_cered, stage_dir)
        telemetry = Path("/var/lib/axon-forge/telemetry/EXECUTOR_CANDIDATE_MANIFEST.json")
        telemetry.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(telemetry, json.dumps(manifest, indent=2))
        print(f"staged -> {telemetry}")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())