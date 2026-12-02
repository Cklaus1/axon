#!/usr/bin/env python3
"""
Cortex Wave v4 — Learned PRM + UCT MCTS Tree Search, Adaptive Compute Allocation,
Multi-File Interface-Contract DAG Waves, and CERE KV-Tree Client.
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
import urllib.request
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cortex_wave_v3 as cw3  # noqa: E402
import run_eval  # noqa: E402


# ── 1. Online-Trained Neural/Feature Process Reward Model (PRM) ─────────────

def extract_thought_features(text: str) -> list[float]:
    """Extract normalized structural/reasoning features for the learned PRM."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n_lines = max(1, len(lines))
    unique_ratio = len(set(lines)) / n_lines
    has_def = 1.0 if re.search(r"^\s*def\s+\w+\s*\(", text, re.MULTILINE) else 0.0
    has_return = 1.0 if "return " in text else 0.0
    has_banned = 1.0 if re.search(r"\b(eval|exec|__import__)\s*\(", text) else 0.0
    has_bare_except = 1.0 if re.search(r"^\s*except\s*:", text, re.MULTILINE) else 0.0
    has_witness = 1.0 if "[VERIFIED_WITNESS" in text else 0.0
    has_edge_check = 1.0 if any(k in text for k in ("if not ", "len(", "ValueError", "== 0", "<= 0")) else 0.0
    length_norm = min(1.0, len(text) / 1500.0)
    return [
        1.0,  # bias
        unique_ratio,
        has_def,
        has_return,
        has_banned,
        has_bare_except,
        has_witness,
        has_edge_check,
        length_norm,
    ]


class LearnedPrmModel:
    """
    Lightweight online-trained logistic Process Reward Model predicting
    `P(pass_hidden_tests | partial_thought)` in < 0.05ms per step.
    Trains directly on Cortex Loop ledger `(thought_text, passed_bool)` records.
    """

    def __init__(self) -> None:
        # Sensible priors refined immediately via `fit(...)`
        self.weights: list[float] = [-0.4, 0.8, 0.6, 0.5, -2.5, -1.5, 1.2, 0.4, 0.1]
        self.trained_samples = 0

    def predict_prob(self, text: str) -> float:
        feats = extract_thought_features(text)
        z = sum(w * x for w, x in zip(self.weights, feats))
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, examples: list[tuple[str, bool]], lr: float = 0.25, epochs: int = 25) -> None:
        if not examples:
            return
        featurized = [(extract_thought_features(t), 1.0 if ok else 0.0) for t, ok in examples]
        for _ in range(epochs):
            for x, y in featurized:
                z = max(-20.0, min(20.0, sum(w * xi for w, xi in zip(self.weights, x))))
                p = 1.0 / (1.0 + math.exp(-z))
                err = p - y
                for i in range(len(self.weights)):
                    self.weights[i] -= lr * (err * x[i] + 0.01 * self.weights[i])
        self.trained_samples += len(examples)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "schema": "forge.learned-prm/4",
                    "trained_samples": self.trained_samples,
                    "weights": self.weights,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "LearnedPrmModel":
        m = cls()
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data.get("weights"), list) and len(data["weights"]) == len(m.weights):
                m.weights = [float(x) for x in data["weights"]]
                m.trained_samples = int(data.get("trained_samples", 0))
        return m


# ── 2. Value-Guided UCT MCTS over KV-Fork Nodes ─────────────────────────────

@dataclass
class MctsNode:
    node_id: str
    parent_id: str | None
    prefix: str
    visits: int = 0
    value_sum: float = 0.0
    prm_prior: float = 0.5
    pruned: bool = False
    code: str | None = None
    verified: bool = False

    def uct_score(self, parent_visits: int, c_puct: float = 1.4) -> float:
        if self.pruned:
            return -1e9
        q = self.value_sum / max(1, self.visits)
        u = c_puct * self.prm_prior * math.sqrt(max(1, parent_visits)) / (1 + self.visits)
        return q + u


def run_mcts_kv_search(
    root_prefix: str,
    candidate_expansions: list[tuple[str, str]],
    prm: LearnedPrmModel,
    verify_fn: Any,
    prune_threshold: float = 0.35,
) -> dict[str, Any]:
    """
    Value-guided UCT MCTS over KV-forked sibling branches using `LearnedPrmModel`
    to prune doomed thoughts early and expand highest-UCT nodes first.
    """
    nodes: list[MctsNode] = []
    pruned_count = 0
    for idx, (label, text) in enumerate(candidate_expansions):
        prob = prm.predict_prob(text)
        is_pruned = prob < prune_threshold
        if is_pruned:
            pruned_count += 1
        nodes.append(
            MctsNode(
                node_id=f"mcts-{idx}-{label}",
                parent_id="root",
                prefix=root_prefix + "\n" + text,
                prm_prior=prob,
                pruned=is_pruned,
                code=run_eval.extract_python_code(text),
            )
        )

    total_visits = 0
    winner: MctsNode | None = None
    evaluated_order: list[str] = []

    for _ in range(len(nodes)):
        active = [n for n in nodes if not n.pruned and n.visits == 0]
        if not active:
            break
        best = max(active, key=lambda n: n.uct_score(total_visits + 1))
        total_visits += 1
        best.visits += 1
        evaluated_order.append(best.node_id)
        ok = bool(verify_fn(best.code or ""))
        best.verified = ok
        best.value_sum += 1.0 if ok else 0.0
        if ok:
            winner = best
            break

    return {
        "winner_id": winner.node_id if winner else None,
        "winner_code": winner.code if winner else None,
        "winner_prm_prob": round(winner.prm_prior, 4) if winner else None,
        "evaluated_order": evaluated_order,
        "pruned_by_prm": pruned_count,
        "total_nodes": len(nodes),
    }


# ── 3. Adaptive Test-Time Compute Allocator ─────────────────────────────────

def allocate_compute_tier(
    prompt: str,
    forge_bin: Path,
    wasm_plugins: list[tuple[Path, Path]] | None = None,
) -> dict[str, Any]:
    """
    Predict task difficulty in milliseconds and route to the lowest-cost compute
    tier that maintains `WrongAcc == 0`:
      - `tier0_primitive` (0 LLM tokens)
      - `tier1_fast_wave0` (1 greedy call)
      - `tier2_mcts_kv_tree` (multi-branch KV-fork MCTS + fusion)
      - `tier3_wave4_teacher` (stronger model / multi-file architect)
    """
    hit = run_eval.run_primitive_intercept(forge_bin, prompt, wasm_plugins=wasm_plugins)
    if hit.get("intercepted") and hit.get("witness_verified"):
        return {
            "tier": "tier0_primitive",
            "budget_tokens": 0,
            "capability": hit.get("capability"),
            "rationale": "exact_verified_primitive_interception",
        }
    lower = prompt.lower()
    hard_signals = sum(
        1
        for kw in (
            "multi-file",
            "architecture",
            "concurrent",
            "lock-free",
            "distributed",
            "kernel",
            "compiler",
            "proof",
            "optimize",
            "o(n log n)",
            "o(n)",
            "invariant",
            "regression",
        )
        if kw in lower
    )
    if hard_signals >= 3 or len(prompt) > 1200:
        return {
            "tier": "tier3_wave4_teacher",
            "budget_tokens": 12000,
            "hard_signals": hard_signals,
            "rationale": "high_complexity_escalate_to_stronger_executor",
        }
    if hard_signals >= 1 or len(prompt) > 350:
        return {
            "tier": "tier2_mcts_kv_tree",
            "budget_tokens": 4500,
            "hard_signals": hard_signals,
            "rationale": "medium_complexity_use_kv_fork_mcts",
        }
    return {
        "tier": "tier1_fast_wave0",
        "budget_tokens": 1200,
        "hard_signals": hard_signals,
        "rationale": "low_complexity_fast_path",
    }


# ── 4. Multi-File Interface-Contract DAG Wave Orchestrator ──────────────────

def run_multi_file_dag_wave(
    modules: list[dict[str, Any]],
    integration_tests: str,
) -> dict[str, Any]:
    """
    Solve and verify a multi-file dependency DAG (`[{filename, deps, code, contract_tests}]`)
    in topological order inside an isolated workspace, checking each module's
    contract before running cross-module integration tests.
    """
    by_name = {m["filename"]: m for m in modules}
    indeg = {m["filename"]: len(m.get("deps", [])) for m in modules}
    adj: dict[str, list[str]] = {m["filename"]: [] for m in modules}
    for m in modules:
        for d in m.get("deps", []):
            adj[d].append(m["filename"])

    order: list[str] = []
    ready = sorted(k for k, v in indeg.items() if v == 0)
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort()
    if len(order) != len(modules):
        return {"ok": False, "error": "cyclic module dependency DAG"}

    module_results: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="dag-wave-") as tmp:
        root = Path(tmp)
        for fname in order:
            m = by_name[fname]
            (root / fname).write_text(m["code"], encoding="utf-8")
            contract = m.get("contract_tests", "")
            if contract:
                test_file = root / f"_check_{fname}"
                test_file.write_text(contract + "\n", encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, str(test_file)],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                module_results[fname] = proc.returncode == 0
                if proc.returncode != 0:
                    return {
                        "ok": False,
                        "order": order,
                        "module_results": module_results,
                        "failed_module": fname,
                        "error": proc.stderr.strip(),
                    }
            else:
                module_results[fname] = True

        integ_file = root / "_integration_check.py"
        integ_file.write_text(integration_tests + "\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(integ_file)],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "order": order,
            "module_results": module_results,
            "integration_passed": proc.returncode == 0,
            "error": None if proc.returncode == 0 else proc.stderr.strip(),
        }


# ── 5. Live CERE `/v1/cere/kv/branches` Client ──────────────────────────────

class CereKvTreeClient:
    """HTTP client for `cered`'s engine-level `/v1/cere/kv/branches` v4 routes."""

    def __init__(self, base_url: str, token: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fork_branch(
        self,
        session_id: str,
        shared_prefix_tokens: int,
        continuation_prefix: str,
        parent_branch_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "shared_prefix_tokens": shared_prefix_tokens,
            "continuation_prefix": continuation_prefix,
        }
        if parent_branch_id is not None:
            payload["parent_branch_id"] = parent_branch_id
        return self._req("POST", "/v1/cere/kv/branches", payload)

    def inject_witness(
        self, branch_id: str, capability: str, witness_digest: str, witness_text: str
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            f"/v1/cere/kv/branches/{branch_id}/inject",
            {
                "capability": capability,
                "witness_digest": witness_digest,
                "witness_text": witness_text,
            },
        )

    def update_prm(
        self, branch_id: str, prm_score_bps: int, prune_threshold_bps: int = 3500
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            f"/v1/cere/kv/branches/{branch_id}/prm",
            {
                "prm_score_bps": prm_score_bps,
                "prune_threshold_bps": prune_threshold_bps,
            },
        )
