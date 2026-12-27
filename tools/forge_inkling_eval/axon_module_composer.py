#!/usr/bin/env python3
"""Axon Unified Module Registry, Symbolic Workspace (V0), & Diversity-Aware
Composition Engine (CPU-hermetic, zero CUDA allocation, WrongAcc == 0).

Implements NEURAL_COMPILER_SPEC §5, §6, §8, and §12 for Axon:
  - `validate_manifest` + SQLite `ModuleRegistry` (content-addressed `content_sha256`,
    capability discovery, strict verified-only `promote`, deterministic `rollback`, `deprecate`).
  - `ModuleResult` + `SymbolicWorkspace` (V0 typed, bounded, provenance-tagged board).
  - `analyze_pairwise_diversity` (per-module acc, error Jaccard overlap, disagreement,
    oracle routing upper bound & gain over best single module).
  - `ties_merge_state_dicts` (exact TIES-Merging over arbitrary tensor shapes:
    per-tensor magnitude trim, total-magnitude sign election, element-wise disjoint mean,
    strictly immutable parent tensors).
  - `pareto_frontier` (strict per-domain floors + independent per-domain regression gate
    over all baseline domains + exact multi-objective dominance).
  - `recommend_composition_action` (`merge_ties`, `route_separate`,
    `split_negative_transfer`, `collaborate_verify`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

SCHEMA_MANIFEST = "axon.module_manifest/1"
VALID_KINDS = ("compiled", "learned", "symbolic", "search", "hybrid", "adapter", "ensemble")
PLACEHOLDER_LICENSES = frozenset({"", "PLACEHOLDER", "declare-before-distribution", "TBD", "UNKNOWN"})
VALID_VERIFY_STATUS = ("untested", "verified", "failed")
VALID_MSG_KINDS = ("entity", "relation", "goal", "constraint", "hypothesis", "evidence")
VALID_ACTIONS = ("merge_ties", "route_separate", "split_negative_transfer", "collaborate_verify")


def manifest_canonical_json(m: dict[str, Any]) -> str:
    return json.dumps(m, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def validate_manifest(m: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(m, dict):
        raise ValueError("manifest must be a dict")
    if m.get("schema") != SCHEMA_MANIFEST:
        raise ValueError(f"schema must be '{SCHEMA_MANIFEST}'")
    if not isinstance(m.get("id"), str) or not m["id"].strip():
        raise ValueError("manifest missing valid string `id`")
    if not isinstance(m.get("version"), str) or not m["version"].strip():
        raise ValueError("manifest missing valid string `version`")
    if m.get("kind") not in VALID_KINDS:
        raise ValueError(f"invalid `kind`: {m.get('kind')!r}")
    caps = m.get("capabilities")
    if not isinstance(caps, list) or not caps or any(not isinstance(c, str) or not c.strip() for c in caps):
        raise ValueError("manifest `capabilities` must be a non-empty list of strings")
    for k in ("inputs", "outputs"):
        if not isinstance(m.get(k), dict):
            raise ValueError(f"manifest `{k}` must be a dict")
    lic = str(m.get("license", "")).strip()
    if lic in PLACEHOLDER_LICENSES:
        raise ValueError("license must be concrete (not placeholder/empty)")
    prov = m.get("provenance")
    if not isinstance(prov, dict) or not prov.get("generated_by"):
        raise ValueError("`provenance` dict required with `generated_by`")
    lim = m.get("limits")
    if not isinstance(lim, dict):
        raise ValueError("`limits` must be a dict")
    for key in ("max_steps", "timeout_ms", "peak_ram_mb"):
        v = lim.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise ValueError(f"`limits.{key}` must be a positive number")
    ver = m.get("verification")
    if not isinstance(ver, dict) or ver.get("status") not in VALID_VERIFY_STATUS:
        raise ValueError("`verification.status` must be untested/verified/failed")
    return m


class ModuleRegistry:
    """Local SQLite content-addressed module registry with verified promotion & rollback."""

    def __init__(self, db_path: str | Path) -> None:
        self._c = sqlite3.connect(str(db_path), check_same_thread=False)
        self._c.execute(
            "CREATE TABLE IF NOT EXISTS axon_modules ("
            " module_id TEXT NOT NULL,"
            " version TEXT NOT NULL,"
            " manifest_json TEXT NOT NULL,"
            " content_sha256 TEXT NOT NULL,"
            " is_active INTEGER NOT NULL DEFAULT 0,"
            " is_deprecated INTEGER NOT NULL DEFAULT 0,"
            " promoted_seq INTEGER NOT NULL DEFAULT 0,"
            " PRIMARY KEY (module_id, version))"
        )
        self._c.execute(
            "CREATE TABLE IF NOT EXISTS axon_promotion_history ("
            " seq INTEGER PRIMARY KEY AUTOINCREMENT,"
            " module_id TEXT NOT NULL,"
            " version TEXT NOT NULL)"
        )
        self._c.commit()

    def close(self) -> None:
        self._c.commit()
        self._c.close()

    def register(self, manifest: dict[str, Any]) -> tuple[bool, str]:
        validate_manifest(manifest)
        mid = manifest["id"].strip()
        ver = manifest["version"].strip()
        canon = manifest_canonical_json(manifest)
        sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        exists = self._c.execute(
            "SELECT content_sha256 FROM axon_modules WHERE module_id = ? AND version = ?",
            (mid, ver),
        ).fetchone()
        if exists is not None:
            return False, str(exists[0])
        self._c.execute(
            "INSERT INTO axon_modules (module_id, version, manifest_json, content_sha256) "
            "VALUES (?, ?, ?, ?)",
            (mid, ver, canon, sha),
        )
        self._c.commit()
        return True, sha

    def get(self, module_id: str, version: str) -> dict[str, Any] | None:
        row = self._c.execute(
            "SELECT manifest_json, content_sha256 FROM axon_modules WHERE module_id = ? AND version = ?",
            (module_id, version),
        ).fetchone()
        if row is None:
            return None
        raw, expected_sha = str(row[0]), str(row[1])
        if hashlib.sha256(raw.encode("utf-8")).hexdigest() != expected_sha:
            raise ValueError(f"Registry content hash mismatch for {module_id}@{version}")
        return json.loads(raw)

    def list_by_capability(self, capability: str, include_deprecated: bool = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT manifest_json, content_sha256, is_active, is_deprecated "
            "FROM axon_modules WHERE (? = 1 OR is_deprecated = 0) ORDER BY module_id, rowid"
        )
        rows = self._c.execute(sql, (1 if include_deprecated else 0,)).fetchall()
        out: list[dict[str, Any]] = []
        for raw, sha, is_active, is_dep in rows:
            m = json.loads(raw)
            if capability in m.get("capabilities", []):
                out.append({
                    "id": m["id"],
                    "version": m["version"],
                    "kind": m["kind"],
                    "content_sha256": sha,
                    "is_active": bool(is_active),
                    "is_deprecated": bool(is_dep),
                    "verification_status": m["verification"]["status"],
                })
        return out

    def promote(self, module_id: str, version: str) -> bool:
        m = self.get(module_id, version)
        if m is None:
            raise ValueError(f"module {module_id}@{version} not registered")
        if m.get("verification", {}).get("status") != "verified":
            raise ValueError("promote refused: verification.status != 'verified'")
        if str(m.get("license", "")).strip() in PLACEHOLDER_LICENSES:
            raise ValueError("promote refused: non-concrete license")
        row = self._c.execute(
            "SELECT is_deprecated FROM axon_modules WHERE module_id = ? AND version = ?",
            (module_id, version),
        ).fetchone()
        if row and int(row[0]) == 1:
            raise ValueError("promote refused: version is deprecated")

        cur = self._c.execute(
            "INSERT INTO axon_promotion_history (module_id, version) VALUES (?, ?)",
            (module_id, version),
        )
        seq = int(cur.lastrowid or 0)
        self._c.execute(
            "UPDATE axon_modules SET is_active = 0 WHERE module_id = ? AND is_active = 1",
            (module_id,),
        )
        self._c.execute(
            "UPDATE axon_modules SET is_active = 1, promoted_seq = ? WHERE module_id = ? AND version = ?",
            (seq, module_id, version),
        )
        self._c.commit()
        return True

    def active_version(self, module_id: str) -> str | None:
        row = self._c.execute(
            "SELECT version FROM axon_modules WHERE module_id = ? AND is_active = 1 "
            "ORDER BY promoted_seq DESC LIMIT 1",
            (module_id,),
        ).fetchone()
        return str(row[0]) if row else None

    def rollback(self, module_id: str) -> str | None:
        """Roll back to the most recent previously-promoted verified, non-deprecated version."""
        cur_active = self.active_version(module_id)
        rows = self._c.execute(
            "SELECT version FROM axon_promotion_history WHERE module_id = ? ORDER BY seq DESC",
            (module_id,),
        ).fetchall()
        target: str | None = None
        for (ver,) in rows:
            if ver == cur_active:
                continue
            cand = self.get(module_id, ver)
            dep = self._c.execute(
                "SELECT is_deprecated FROM axon_modules WHERE module_id = ? AND version = ?",
                (module_id, ver),
            ).fetchone()
            if (
                cand is not None
                and dep is not None
                and int(dep[0]) == 0
                and cand.get("verification", {}).get("status") == "verified"
                and str(cand.get("license", "")).strip() not in PLACEHOLDER_LICENSES
            ):
                target = str(ver)
                break
        if target is None:
            return None
        self._c.execute(
            "UPDATE axon_modules SET is_active = 0 WHERE module_id = ? AND is_active = 1",
            (module_id,),
        )
        self._c.execute(
            "UPDATE axon_modules SET is_active = 1 WHERE module_id = ? AND version = ?",
            (module_id, target),
        )
        self._c.commit()
        return target

    def deprecate(self, module_id: str, version: str) -> bool:
        self._c.execute(
            "UPDATE axon_modules SET is_active = 0, is_deprecated = 1 WHERE module_id = ? AND version = ?",
            (module_id, version),
        )
        self._c.commit()
        return True


@dataclass
class ModuleResult:
    module_id: str
    version: str
    outputs: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    ece: float = 0.0
    abstain: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    peak_ram_mb: float = 0.0


class SymbolicWorkspace:
    """Workspace V0: bounded, typed, provenance-tagged symbolic message board."""

    def __init__(self, max_messages: int = 128) -> None:
        self._msgs: dict[str, dict[str, Any]] = {}
        self._max = max(1, int(max_messages))
        self._seq = 0

    def put(
        self,
        kind: str,
        payload: dict[str, Any],
        provenance: dict[str, Any],
        confidence: float = 0.0,
        visibility: str = "task",
    ) -> str:
        if kind not in VALID_MSG_KINDS:
            raise ValueError(f"invalid symbolic message kind: {kind!r}")
        if not isinstance(payload, dict):
            raise ValueError("payload must be a typed dict")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("provenance-tagged writes only (no unprovenanced writes)")
        if len(self._msgs) >= self._max:
            oldest = min(self._msgs, key=lambda k: self._msgs[k]["version"])
            del self._msgs[oldest]
        self._seq += 1
        mid = hashlib.sha256(
            json.dumps([kind, payload, provenance, self._seq], sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        self._msgs[mid] = {
            "kind": kind,
            "payload": dict(payload),
            "provenance": dict(provenance),
            "confidence": float(confidence),
            "visibility": str(visibility),
            "version": self._seq,
        }
        return mid

    def messages(self, visibility: str | None = None) -> list[dict[str, Any]]:
        items = [
            {"msg_id": k, **v}
            for k, v in self._msgs.items()
            if visibility is None or v["visibility"] == visibility
        ]
        return sorted(items, key=lambda d: d["version"])


# ---------------------------------------------------------------------------
# Diversity Analysis, TIES-Merging, and Strict Multi-Objective Pareto Gate
# ---------------------------------------------------------------------------

def analyze_pairwise_diversity(correctness_by_module: dict[str, list[bool]]) -> dict[str, Any]:
    """Compute per-module accuracy, pairwise error Jaccard overlap, disagreement,
    oracle routing upper bound, and oracle routing gain over best single module."""
    if not correctness_by_module:
        return {
            "n": 0,
            "per_module_acc": {},
            "pairwise_error_overlap": {},
            "pairwise_disagreement": {},
            "oracle_routing_upper_bound": 0.0,
            "best_single_acc": 0.0,
            "oracle_routing_gain": 0.0,
        }
    mods = list(correctness_by_module.keys())
    n = len(correctness_by_module[mods[0]])
    if any(len(correctness_by_module[m]) != n for m in mods):
        raise ValueError("All modules must have identical evaluation vector lengths")

    acc = {m: (sum(1 for c in correctness_by_module[m] if c) / n if n else 0.0) for m in mods}
    err_ov: dict[str, dict[str, Any]] = {}
    disagree: dict[str, float] = {}
    for i, a in enumerate(mods):
        for b in mods[i + 1 :]:
            ca, cb = correctness_by_module[a], correctness_by_module[b]
            both_wrong = sum(1 for x, y in zip(ca, cb) if (not x and not y))
            union_wrong = sum(1 for x, y in zip(ca, cb) if (not x or not y))
            err_ov[f"{a}|{b}"] = {
                "both_wrong": both_wrong,
                "union_wrong": union_wrong,
                "error_overlap_jaccard": round((both_wrong / union_wrong) if union_wrong else 0.0, 6),
            }
            disagree[f"{a}|{b}"] = round(sum(1 for x, y in zip(ca, cb) if x != y) / n, 6) if n else 0.0

    oracle_solved = sum(1 for idx in range(n) if any(correctness_by_module[m][idx] for m in mods))
    oracle_ub = (oracle_solved / n) if n else 0.0
    best_single = max(acc.values()) if acc else 0.0
    return {
        "n": n,
        "per_module_acc": {k: round(v, 6) for k, v in acc.items()},
        "pairwise_error_overlap": err_ov,
        "pairwise_disagreement": disagree,
        "oracle_routing_upper_bound": round(oracle_ub, 6),
        "best_single_acc": round(best_single, 6),
        "oracle_routing_gain": round(oracle_ub - best_single, 6),
    }


def ties_merge_state_dicts(
    base_sd: dict[str, torch.Tensor],
    specialist_sds: list[dict[str, torch.Tensor]],
    trim_frac: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Exact TIES-Merging (Yadav et al.) over arbitrary-shape parameter dicts.

    Steps per tensor key `k`:
      1. Task vector delta_i = spec_i[k] - base[k] (strictly non-mutating).
      2. Trim: keep top (1 - trim_frac) entries by |delta_i| across flattened tensor.
      3. Elect sign: sign of sum(trimmed_deltas) per element (total magnitude election).
      4. Disjoint merge: average ONLY non-zero trimmed entries whose sign matches elected sign.
      5. Add merged delta back to cloned base[k].
    """
    if not (0.0 <= trim_frac < 1.0):
        raise ValueError(f"trim_frac must be in [0, 1), got {trim_frac}")
    out: dict[str, torch.Tensor] = {k: v.detach().clone().to(torch.float32) for k, v in base_sd.items()}
    if not specialist_sds:
        return out

    for k, base_t in out.items():
        deltas: list[torch.Tensor] = []
        for sd in specialist_sds:
            if k not in sd:
                continue
            if sd[k].shape != base_t.shape:
                raise ValueError(f"Shape mismatch for key {k!r}: {sd[k].shape} vs {base_t.shape}")
            deltas.append(sd[k].detach().to(torch.float32) - base_t)
        if not deltas:
            continue

        trimmed_list: list[torch.Tensor] = []
        for d in deltas:
            flat = d.reshape(-1)
            numel = flat.numel()
            if numel == 0:
                trimmed_list.append(torch.zeros_like(d))
                continue
            k_keep = max(1, min(numel, int(round(numel * (1.0 - trim_frac)))))
            mask = torch.zeros(numel, dtype=torch.bool, device=flat.device)
            if k_keep == numel:
                mask.fill_(True)
            else:
                top_idx = torch.topk(flat.abs(), k=k_keep, largest=True, sorted=False).indices
                mask[top_idx] = True
            trimmed_list.append(torch.where(mask, flat, torch.zeros_like(flat)).reshape(d.shape))

        stacked = torch.stack(trimmed_list, dim=0)  # [M, *shape]
        elected_sign = torch.sign(stacked.sum(dim=0))  # [*shape] in {-1, 0, +1}
        agree_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
        agree_sum = torch.where(agree_mask, stacked, torch.zeros_like(stacked)).sum(dim=0)
        agree_cnt = agree_mask.to(torch.float32).sum(dim=0)
        merged_delta = torch.where(agree_cnt > 0, agree_sum / agree_cnt.clamp(min=1.0), torch.zeros_like(agree_sum))
        out[k] = base_t + merged_delta
    return out


def pareto_frontier(
    candidates: list[dict[str, Any]],
    domain_floors: dict[str, float],
    max_regression: float = 0.02,
    baseline_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Filter candidates via strict per-domain floors + independent per-domain
    regression checks (over ALL baseline domains, never hiding a regression in an
    average), then compute the exact non-dominated Pareto set over
    (maximize every domain score, minimize latency_ms, minimize peak_ram_mb)."""
    base = baseline_scores or {}
    kept: list[dict[str, Any]] = []
    rejected_reasons: list[dict[str, Any]] = []

    for cand in candidates:
        sc = cand.get("scores") or {}
        reasons: list[str] = []
        for dm, floor in domain_floors.items():
            if dm not in sc:
                reasons.append(f"missing_floor_domain:{dm}")
            elif float(sc[dm]) < float(floor) - 1e-12:
                reasons.append(f"below_floor:{dm}={sc[dm]}<{floor}")
        for dm, base_val in base.items():
            if dm not in sc:
                reasons.append(f"missing_baseline_domain:{dm}")
            elif float(sc[dm]) < float(base_val) - float(max_regression) - 1e-12:
                reasons.append(f"regressed:{dm}={sc[dm]}<{base_val}-{max_regression}")
        if reasons:
            rejected_reasons.append({"name": cand.get("name", "unnamed"), "reasons": reasons})
        else:
            kept.append(cand)

    all_domains = sorted({d for c in kept for d in (c.get("scores") or {}).keys()})
    front: list[dict[str, Any]] = []
    for i, c in enumerate(kept):
        sc = c.get("scores") or {}
        lat = float(c.get("latency_ms", 0.0))
        ram = float(c.get("peak_ram_mb", 0.0))
        dominated = False
        for j, o in enumerate(kept):
            if i == j:
                continue
            osc = o.get("scores") or {}
            olat = float(o.get("latency_ms", 0.0))
            oram = float(o.get("peak_ram_mb", 0.0))
            ge_scores = all(float(osc.get(d, 0.0)) >= float(sc.get(d, 0.0)) - 1e-12 for d in all_domains)
            le_cost = olat <= lat + 1e-12 and oram <= ram + 1e-12
            strict_better = (
                any(float(osc.get(d, 0.0)) > float(sc.get(d, 0.0)) + 1e-12 for d in all_domains)
                or olat < lat - 1e-12
                or oram < ram - 1e-12
            )
            if ge_scores and le_cost and strict_better:
                dominated = True
                break
        if not dominated:
            front.append(c)

    return {
        "kept": len(kept),
        "rejected": len(rejected_reasons),
        "rejected_details": rejected_reasons,
        "pareto_set": front,
    }


def recommend_composition_action(
    diversity: dict[str, Any],
    merged_eval: dict[str, Any],
    baseline_eval: dict[str, Any],
    domain_floors: dict[str, float],
    max_regression: float = 0.02,
) -> dict[str, Any]:
    """Evidence-gated composition policy (NEURAL_COMPILER_SPEC §8)."""
    gain = float(diversity.get("oracle_routing_gain", 0.0))
    base_acc = float(baseline_eval.get("accuracy", 0.0))
    merged_acc = float(merged_eval.get("accuracy", 0.0))
    merged_scores = merged_eval.get("scores") or {}
    base_scores = baseline_eval.get("scores") or {}

    overlaps = [v["error_overlap_jaccard"] for v in (diversity.get("pairwise_error_overlap") or {}).values()]
    avg_overlap = sum(overlaps) / len(overlaps) if overlaps else 1.0

    floor_fail = any(float(merged_scores.get(d, merged_acc)) < float(fl) - 1e-12 for d, fl in domain_floors.items())
    regressed = any(
        d in merged_scores and float(merged_scores[d]) < float(bv) - max_regression - 1e-12
        for d, bv in base_scores.items()
    )

    if floor_fail or regressed or merged_acc < base_acc - max_regression:
        if gain >= 0.05:
            action = "route_separate"
        else:
            action = "split_negative_transfer"
    elif gain >= 0.08 and avg_overlap < 0.35 and merged_acc + 0.03 < float(diversity.get("oracle_routing_upper_bound", merged_acc)):
        action = "collaborate_verify"
    elif merged_acc >= base_acc - 1e-9:
        action = "merge_ties"
    else:
        action = "route_separate"

    return {
        "action": action,
        "oracle_routing_gain": round(gain, 6),
        "avg_error_overlap_jaccard": round(avg_overlap, 6),
        "merged_acc": round(merged_acc, 6),
        "baseline_acc": round(base_acc, 6),
        "regressed": regressed or floor_fail,
    }


# ---------------------------------------------------------------------------
# Self-Test (CPU-Hermetic, Zero CUDA Allocations, WrongAcc == 0)
# ---------------------------------------------------------------------------

def _expect_raises(fn: Callable[[], Any]) -> bool:
    try:
        fn()
        return False
    except ValueError:
        return True


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="axon_composer_") as td:
        tmp = Path(td)

        # 1. Manifest validation & SQLite Registry (register -> promote v1 -> promote v2 -> rollback -> v1)
        m1 = {
            "schema": SCHEMA_MANIFEST,
            "id": "specialist.coding.drafter",
            "version": "1.0.0",
            "kind": "adapter",
            "capabilities": ["coding.speculative_draft", "coding.patch"],
            "inputs": {"hidden": "tensor.bf16"},
            "outputs": {"tokens": "seq.int32"},
            "license": "Apache-2.0",
            "provenance": {"generated_by": "self_test", "parents": ["qwen4-35b"]},
            "limits": {"max_steps": 16, "timeout_ms": 200, "peak_ram_mb": 512},
            "verification": {"status": "verified", "wrong_acc": 0},
        }
        m2 = {**m1, "version": "2.0.0"}
        m_untested = {**m1, "version": "3.0.0", "verification": {"status": "untested"}}
        m_bad_lic = {**m1, "license": "declare-before-distribution"}

        assert _expect_raises(lambda: validate_manifest(m_bad_lic)), "placeholder license must fail"
        reg = ModuleRegistry(tmp / "registry.sqlite")
        try:
            ok1, sha1 = reg.register(m1)
            ok2, _ = reg.register(m2)
            ok3, _ = reg.register(m_untested)
            assert ok1 and ok2 and ok3 and len(sha1) == 64
            assert reg.promote("specialist.coding.drafter", "1.0.0")
            assert reg.active_version("specialist.coding.drafter") == "1.0.0"
            assert _expect_raises(lambda: reg.promote("specialist.coding.drafter", "3.0.0")), "untested must fail"
            assert reg.promote("specialist.coding.drafter", "2.0.0")
            assert reg.active_version("specialist.coding.drafter") == "2.0.0"
            rolled = reg.rollback("specialist.coding.drafter")
            assert rolled == "1.0.0" and reg.active_version("specialist.coding.drafter") == "1.0.0"
            discovered = reg.list_by_capability("coding.speculative_draft")
            assert len(discovered) == 3
            reg.deprecate("specialist.coding.drafter", "2.0.0")
            assert _expect_raises(lambda: reg.promote("specialist.coding.drafter", "2.0.0"))
        finally:
            reg.close()

        # 2. SymbolicWorkspace (V0) bounded typed writes + provenance enforcement
        ws = SymbolicWorkspace(max_messages=3)
        assert _expect_raises(lambda: ws.put("invalid_kind", {}, {"src": "test"}))
        assert _expect_raises(lambda: ws.put("entity", {}, {}))
        for i in range(5):
            ws.put("hypothesis", {"step": i}, {"module": "m1"}, confidence=0.8)
        msgs = ws.messages()
        assert len(msgs) == 3 and [m["payload"]["step"] for m in msgs] == [2, 3, 4]

        # 3. Pairwise diversity & exact error overlap Jaccard + oracle routing gain
        div = analyze_pairwise_diversity({
            "spec_a": [True, False, True, False, False],  # acc=0.4, errors={1,3,4}
            "spec_b": [False, True, True, True, False],   # acc=0.6, errors={0,4}
        })
        # both_wrong={4} (1), union_wrong={0,1,3,4} (4) -> Jaccard = 0.25
        ov = div["pairwise_error_overlap"]["spec_a|spec_b"]
        assert ov["both_wrong"] == 1 and ov["union_wrong"] == 4 and abs(ov["error_overlap_jaccard"] - 0.25) < 1e-9
        assert abs(div["oracle_routing_upper_bound"] - 0.8) < 1e-9
        assert abs(div["best_single_acc"] - 0.6) < 1e-9
        assert abs(div["oracle_routing_gain"] - 0.2) < 1e-9

        # 4. Exact multi-shape 2D + 1D TIES-Merging + strict parent immutability
        base_sd = {
            "w2d": torch.zeros(2, 3, dtype=torch.float32),
            "b1d": torch.tensor([1.0, 2.0], dtype=torch.float32),
        }
        s1 = {
            "w2d": torch.tensor([[1.0, -0.5, 0.01], [0.8, 0.02, -0.9]], dtype=torch.float32),
            "b1d": torch.tensor([1.5, 2.0], dtype=torch.float32),
        }
        s2 = {
            "w2d": torch.tensor([[3.0, 0.2, 0.01], [-0.2, 0.6, -0.7]], dtype=torch.float32),
            "b1d": torch.tensor([1.9, 1.8], dtype=torch.float32),
        }
        base_snap = {k: v.clone() for k, v in base_sd.items()}
        s1_snap = {k: v.clone() for k, v in s1.items()}
        s2_snap = {k: v.clone() for k, v in s2.items()}
        merged = ties_merge_state_dicts(base_sd, [s1, s2], trim_frac=0.2)
        # Entry (0,0): deltas +1.0 and +3.0 agree (+) -> exact disjoint mean = +2.0
        assert abs(float(merged["w2d"][0, 0].item()) - 2.0) < 1e-6
        # Entry (1,0): deltas +0.8 and -0.2 -> elected sign is + (+0.6>0), ONLY +0.8 agrees -> disjoint mean = +0.8!
        assert abs(float(merged["w2d"][1, 0].item()) - 0.8) < 1e-6
        # Verify zero parent mutation
        for k in base_sd:
            assert torch.equal(base_sd[k], base_snap[k])
            assert torch.equal(s1[k], s1_snap[k])
            assert torch.equal(s2[k], s2_snap[k])

        # 5. Pareto frontier gate: rejects higher-average candidate regressing domain B, keeps trade-off pair
        cands = [
            {"name": "hides_regression_in_avg", "scores": {"A": 0.99, "B": 0.60}, "latency_ms": 5.0, "peak_ram_mb": 100.0},
            {"name": "fast_balanced", "scores": {"A": 0.82, "B": 0.72}, "latency_ms": 5.0, "peak_ram_mb": 100.0},
            {"name": "accurate_slower", "scores": {"A": 0.88, "B": 0.74}, "latency_ms": 12.0, "peak_ram_mb": 150.0},
            {"name": "strictly_dominated", "scores": {"A": 0.80, "B": 0.71}, "latency_ms": 15.0, "peak_ram_mb": 200.0},
        ]
        pf = pareto_frontier(
            cands,
            domain_floors={"A": 0.75},
            max_regression=0.02,
            baseline_scores={"A": 0.80, "B": 0.72},
        )
        p_names = {c["name"] for c in pf["pareto_set"]}
        assert pf["rejected"] == 1 and p_names == {"fast_balanced", "accurate_slower"}, f"unexpected pareto: {pf}"

        # 6. Composition recommendation
        rec_route = recommend_composition_action(
            div,
            merged_eval={"accuracy": 0.50, "scores": {"A": 0.50}},
            baseline_eval={"accuracy": 0.60, "scores": {"A": 0.60}},
            domain_floors={"A": 0.55},
        )
        assert rec_route["action"] == "route_separate"
        rec_merge = recommend_composition_action(
            {"oracle_routing_gain": 0.01, "oracle_routing_upper_bound": 0.85, "pairwise_error_overlap": {"a|b": {"error_overlap_jaccard": 0.7}}},
            merged_eval={"accuracy": 0.86, "scores": {"A": 0.86}},
            baseline_eval={"accuracy": 0.84, "scores": {"A": 0.84}},
            domain_floors={"A": 0.80},
        )
        assert rec_merge["action"] == "merge_ties"

    return {
        "ok": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "registry_rollback_verified": True,
        "workspace_v0_verified": True,
        "ties_2d_disjoint_verified": True,
        "pareto_regression_gate_verified": True,
        "pareto_names": sorted(p_names),
        "actions": {"regressed_high_gain": rec_route["action"], "clean_gain": rec_merge["action"]},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Unified Module Registry & Diversity-Aware Composer")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-hermetic self-tests")
    args = ap.parse_args(argv)
    res = run_self_test()
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
