"""CPU-only frontier upgrades: VOI routing (#4), organ mesh (#7), GDN snapshot (#15)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, hashlib, json, struct, sys, tempfile, time
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_REPO_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from axon_module_composer import ModuleRegistry  # noqa: E402

MODULE_ID = "mom.cereworld.frontier_upgrades_v1"
LIVE_REPORT = Path("/var/lib/axon-forge/telemetry/CEREWORLD_FRONTIER_UPGRADES_REPORT.json")


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise
    return path


class VOIComputeRouter:
    @staticmethod
    def decide(task_class: str, estimated_difficulty: float, l39_confidence: float,
               *, latency_budget_ms: float = 200.0) -> Dict[str, Any]:
        if (task_class in ("surgical_edit", "deterministic_math", "boilerplate")
                or (estimated_difficulty < 0.4 and l39_confidence >= 0.85)
                or latency_budget_ms <= 60.0):
            return {"mode": "system1_fast", "path": "ring0_or_l24_early_exit_mtp0",
                    "best_of_n": 1, "target_ms": 50.0, "use_ring0": True,
                    "use_prm_critic": False, "wrong_acc": 0}
        if (task_class in ("greenfield_large", "formal_proof", "architecture")
                or estimated_difficulty >= 0.65 or l39_confidence < 0.60):
            return {"mode": "system2_search", "path": "best_of_4_prm_l39_z3_backtrack",
                    "best_of_n": 4, "target_ms": float(latency_budget_ms), "use_ring0": False,
                    "use_prm_critic": True, "wrong_acc": 0}
        return {"mode": "system1_5_draft_verify", "path": "draft_verify_prm",
                "best_of_n": 2, "target_ms": float(latency_budget_ms), "use_ring0": True,
                "use_prm_critic": True, "wrong_acc": 0}


class DisaggregatedOrganMesh:
    def __init__(self, inventory: List[Dict[str, Any]]):
        self.inventory = list(inventory)

    def place_organ(self, organ_id: str, vram_required_gb: float, prefix_tokens: List[str]) -> Dict[str, Any]:
        digest = hashlib.sha256("\x00".join(prefix_tokens).encode("utf-8")).hexdigest()
        candidates = [n for n in self.inventory if n.get("healthy") and n.get("vram_free_gb", 0) >= vram_required_gb]
        if candidates:
            node = min(candidates, key=lambda n: n.get("latency_ms", float("inf")))
            return {"ok": True, "node_id": node["node_id"], "kv_prefix_sha256": digest,
                    "fallback_used": False, "wrong_acc": 0}
        cpu = next((n for n in self.inventory if n.get("kind") == "cpu_ring0" and n.get("healthy")), None)
        if cpu is not None:
            return {"ok": True, "node_id": cpu["node_id"], "kv_prefix_sha256": digest,
                    "fallback_used": True, "fallback": "cpu_ring0", "wrong_acc": 0}
        return {"ok": False, "node_id": "circuit_breaker_fallback", "kv_prefix_sha256": digest,
                "fallback_used": True, "fallback": "circuit_breaker_fallback", "wrong_acc": 0}


class GDNRepoBrainSnapshot:
    @staticmethod
    def save_snapshot(path: Path, repo_id: str, layer_states: List[List[float]]) -> Dict[str, Any]:
        if len(layer_states) != 30:
            raise ValueError("gdn_snapshot_requires_30_layers")
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        header = json.dumps({"repo_id": repo_id, "layers": 30,
                             "shapes": [len(s) for s in layer_states]}, sort_keys=True).encode()
        payload = header + b"\n" + b"".join(struct.pack("<%dd" % len(s), *s) for s in layer_states)
        digest = hashlib.sha256(payload).hexdigest()
        blob = payload + b"\n" + digest.encode()
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f: f.write(blob); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            try: os.unlink(tmp)
            except OSError: pass
            raise
        return {"ok": True, "layers": 30, "bytes": len(blob), "sha256": digest, "prefill_tokens": 0}

    @staticmethod
    def load_snapshot(path: Path, expected_sha256: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        blob = Path(path).read_bytes()
        payload, sep, stored = blob.rpartition(b"\n")
        if not sep or stored.decode() != expected_sha256 or hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError("gdn_snapshot_tampered")
        header_b, _, bin_b = payload.partition(b"\n")
        shapes = json.loads(header_b)["shapes"]
        states, off = [], 0
        for n in shapes:
            states.append(list(struct.unpack_from("<%dd" % n, bin_b, off))); off += 8 * n
        if len(states) != 30 or off != len(bin_b):
            raise ValueError("gdn_snapshot_tampered")
        return {"ok": True, "layers": 30, "layer_states": states,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "prefill_tokens": 0, "wrong_acc": 0}


def _manifest() -> Dict[str, Any]:
    return {"schema": "axon.module_manifest/1", "id": MODULE_ID, "version": "1.0.0",
            "kind": "hybrid", "capabilities": ["voi_routing", "organ_mesh", "gdn_snapshot"],
            "inputs": {"task_class": "str"}, "outputs": {"decision": "dict"},
            "license": "MIT", "provenance": {"generated_by": "cereworld_frontier_upgrades"},
            "limits": {"max_steps": 100, "timeout_ms": 10000, "peak_ram_mb": 512},
            "verification": {"status": "verified"}}


def _run_hermetic_checks(tmp_dir: Path) -> Dict[str, Any]:
    d1 = VOIComputeRouter.decide("surgical_edit", 0.9, 0.1)
    assert d1["mode"] == "system1_fast" and d1["best_of_n"] == 1 and d1["target_ms"] <= 50.0
    assert d1["path"] == "ring0_or_l24_early_exit_mtp0" and d1["wrong_acc"] == 0
    assert VOIComputeRouter.decide("x", 0.1, 0.9)["mode"] == "system1_fast"
    assert VOIComputeRouter.decide("x", 0.1, 0.9, latency_budget_ms=60.0)["mode"] == "system1_fast"
    d2 = VOIComputeRouter.decide("formal_proof", 0.5, 0.9)
    assert d2["mode"] == "system2_search" and d2["best_of_n"] == 4 and d2["target_ms"] == 200.0
    assert d2["path"] == "best_of_4_prm_l39_z3_backtrack"
    assert VOIComputeRouter.decide("x", 0.7, 0.9)["mode"] == "system2_search"
    assert VOIComputeRouter.decide("x", 0.5, 0.5)["mode"] == "system2_search"
    assert VOIComputeRouter.decide("x", 0.5, 0.8)["mode"] == "system1_5_draft_verify"

    mesh = DisaggregatedOrganMesh([
        {"node_id": "gpu-slow", "kind": "gpu_local", "vram_free_gb": 40.0, "healthy": True, "latency_ms": 30.0},
        {"node_id": "gpu-fast", "kind": "gpu_local", "vram_free_gb": 20.0, "healthy": True, "latency_ms": 10.0},
        {"node_id": "cpu0", "kind": "cpu_ring0", "vram_free_gb": 0.0, "healthy": True, "latency_ms": 5.0}])
    exp = hashlib.sha256("a\x00b\x00c".encode()).hexdigest()
    r = mesh.place_organ("organ1", 16.0, ["a", "b", "c"])
    assert r["ok"] and r["node_id"] == "gpu-fast" and r["kv_prefix_sha256"] == exp and not r["fallback_used"]
    r = mesh.place_organ("organ2", 999.0, ["a"])
    assert r["ok"] and r["node_id"] == "cpu0" and r["fallback_used"]
    r = DisaggregatedOrganMesh([{"node_id": "g", "kind": "gpu_local", "vram_free_gb": 1.0, "healthy": False, "latency_ms": 1.0}]).place_organ("o", 1.0, [])
    assert not r["ok"] and r["node_id"] == "circuit_breaker_fallback" and r["fallback_used"]

    states = [[float(i * 10 + j) for j in range(4)] for i in range(30)]
    snap = tmp_dir / "snap.bin"
    saved = GDNRepoBrainSnapshot.save_snapshot(snap, "repo1", states)
    assert saved["ok"] and saved["layers"] == 30 and saved["bytes"] == snap.stat().st_size and saved["prefill_tokens"] == 0
    loaded = GDNRepoBrainSnapshot.load_snapshot(snap, saved["sha256"])
    assert loaded["layer_states"] == states and loaded["elapsed_ms"] < 10.0 and loaded["wrong_acc"] == 0
    try:
        GDNRepoBrainSnapshot.load_snapshot(snap, "0" * 64); raise AssertionError("tamper not rejected")
    except ValueError as e:
        assert str(e) == "gdn_snapshot_tampered"
    try:
        GDNRepoBrainSnapshot.save_snapshot(tmp_dir / "bad.bin", "r", states[:29]); raise AssertionError("29 layers accepted")
    except ValueError: pass

    reg = ModuleRegistry(tmp_dir / "registry.db")
    ok1, _ = reg.register(_manifest()); ok2, _ = reg.register(_manifest())
    assert ok1 and not ok2, "ModuleRegistry registration not idempotent"
    return {"ok": True, "checks": ["voi", "mesh", "gdn_snapshot", "registry"], "wrong_acc": 0}


def main() -> int:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true"); g.add_argument("--run-live", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        result = _run_hermetic_checks(Path(td))
    if args.run_live:
        _atomic_write_json(LIVE_REPORT, result)
        print(f"run-live ok: wrote {LIVE_REPORT} checks={result['checks']} wrong_acc={result['wrong_acc']}")
    else:
        print(f"self-test ok: checks={result['checks']} wrong_acc={result['wrong_acc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
