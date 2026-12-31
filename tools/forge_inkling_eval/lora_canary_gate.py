#!/usr/bin/env python3
"""Closed-Loop Post-Training LoRA Canary Gate with Automatic Rollback.

Closes RSI Gap #2: after WeightLab trains a candidate LoRA adapter, this gate:
  1. Probes WeightLab (`GET /metrics`) and Fusen Router (`GET /v1/fusen/tool-canary?live=1`).
  2. Evaluates a post-training HarnessBench mini-canary (or supplied probe results)
     checking `wrong_acc == 0`, `pass_at_1 >= baseline - max_drop`, and
     `tool_error_rate <= baseline + max_tool_err_increase`.
  3. On ANY regression (`wrong_acc > 0`, canary failure, pass@1 drop, or tool-error spike),
     automatically invokes `POST /rollback_rlcd_lora` on WeightLab (GPU 0 :18495, NEVER GPU 1)
     and writes a structured JSON receipt to telemetry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import tempfile
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_WEIGHTLAB_URL = "http://127.0.0.1:18495"
DEFAULT_FUSEN_URL = "http://127.0.0.1:18496"
DEFAULT_TELEMETRY_OUT = Path("/var/lib/axon-forge/telemetry/lora_canary_gate_latest.json")
DEFAULT_HISTORY_OUT = Path("/var/lib/axon-forge/telemetry/lora_canary_gate_history.jsonl")
FORBIDDEN_GPU1_TOKENS = (":18307", "cere-t4", "prod-t4", "gpu1")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _assert_not_gpu1(val: str | None) -> None:
    if not val:
        return
    low = str(val).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing forbidden GPU 1 reference ({tok}): {val}")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout_s: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    _assert_not_gpu1(url)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {}
        except Exception:
            body = {"raw": raw[:300]}
        return exc.code, body
    except Exception as exc:
        return 0, {"ok": False, "error": str(exc)[:240]}


CANARY_VAULT_CATEGORIES = ("coding", "formal_proof", "human_edge", "non_over_refusal")


class CanaryVaultGate:
    @staticmethod
    def seal_vault(items: list[dict[str, Any]]) -> str:
        canon = json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()

    @staticmethod
    def evaluate(
        items: list[dict[str, Any]],
        expected_sha256: str,
        scores_by_category: dict[str, float],
        *,
        min_category_score: float = 0.85,
        wrong_acc: int = 0,
    ) -> dict[str, Any]:
        actual_sha = CanaryVaultGate.seal_vault(items)
        reasons: list[str] = []
        tamper_detected = actual_sha != expected_sha256
        if tamper_detected:
            reasons.append("canary_vault_tampered")
        if int(wrong_acc) != 0:
            reasons.append(f"canary_vault_wrong_acc_nonzero ({int(wrong_acc)} != 0)")
        for cat in CANARY_VAULT_CATEGORIES:
            score = float(scores_by_category.get(cat, 0.0))
            if score < float(min_category_score):
                reasons.append(f"category_regressed:{cat} ({score:.4f} < {min_category_score:.4f})")
        passed = len(reasons) == 0
        return {
            "passed": passed,
            "decision": "PROMOTE" if passed else "AUTO_ROLLBACK",
            "vault_sha256": actual_sha,
            "tamper_detected": bool(tamper_detected),
            "reasons": reasons or ["canary_vault_passed"],
            "wrong_acc": int(wrong_acc),
        }


class ZeroTrustProvenanceGuard:
    @staticmethod
    def seal_paths(paths: list[Path]) -> dict[str, str]:
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

    @staticmethod
    def verify_boundary(expected_hashes: dict[str, str]) -> dict[str, Any]:
        tampered_paths: list[str] = []
        for path_str, expected_hash in expected_hashes.items():
            p = Path(path_str)
            if not p.is_file():
                tampered_paths.append(path_str)
                continue
            actual_hash = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                tampered_paths.append(path_str)
        ok = len(tampered_paths) == 0
        return {
            "ok": ok,
            "checked_count": len(expected_hashes),
            "tampered_paths": tampered_paths,
            "decision": "PROMOTE" if ok else "AUTO_ROLLBACK",
            "wrong_acc": len(tampered_paths),
        }


def evaluate_canary_metrics(
    *,
    baseline_pass_at_1: float,
    candidate_pass_at_1: float,
    baseline_tool_error_rate: float,
    candidate_tool_error_rate: float,
    wrong_acc: int,
    tool_canary_ok: bool,
    weightlab_ok: bool = True,
    max_pass_drop: float = 0.02,
    max_tool_err_increase: float = 0.02,
    canary_vault_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if not weightlab_ok:
        reasons.append("weightlab_metrics_unhealthy")
    if canary_vault_result is not None and not bool(canary_vault_result.get("passed", False)):
        reasons.append("canary_vault_gate_failed")
        for vr in canary_vault_result.get("reasons") or []:
            if isinstance(vr, str):
                reasons.append(f"canary_vault: {vr}")
    if int(wrong_acc) != 0:
        reasons.append(f"wrong_acc_nonzero ({wrong_acc} != 0)")
    if not tool_canary_ok:
        reasons.append("fusen_tool_canary_failed")
    pass_delta = round(float(candidate_pass_at_1) - float(baseline_pass_at_1), 4)
    if pass_delta < -abs(float(max_pass_drop)):
        reasons.append(
            f"pass_at_1_regressed ({candidate_pass_at_1:.4f} < {baseline_pass_at_1:.4f} - {max_pass_drop:.4f})"
        )
    err_delta = round(float(candidate_tool_error_rate) - float(baseline_tool_error_rate), 4)
    if err_delta > abs(float(max_tool_err_increase)):
        reasons.append(
            f"tool_error_rate_regressed ({candidate_tool_error_rate:.4f} > {baseline_tool_error_rate:.4f} + {max_tool_err_increase:.4f})"
        )
    passed = len(reasons) == 0
    return {
        "passed": passed,
        "decision": "PROMOTE" if passed else "AUTO_ROLLBACK",
        "weightlab_ok": bool(weightlab_ok),
        "wrong_acc": int(wrong_acc),
        "tool_canary_ok": bool(tool_canary_ok),
        "pass_at_1_delta": pass_delta,
        "tool_error_rate_delta": err_delta,
        "reasons": reasons or ["all_canary_gates_passed"],
    }


def run_lora_canary_gate(
    *,
    weightlab_url: str = DEFAULT_WEIGHTLAB_URL,
    fusen_url: str = DEFAULT_FUSEN_URL,
    baseline_pass_at_1: float,
    candidate_pass_at_1: float,
    baseline_tool_error_rate: float,
    candidate_tool_error_rate: float,
    wrong_acc: int,
    lineage_path: str | None = None,
    live_tool_canary: bool = True,
    max_pass_drop: float = 0.02,
    max_tool_err_increase: float = 0.02,
    timeout_s: float = 15.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    _assert_not_gpu1(weightlab_url)
    _assert_not_gpu1(fusen_url)
    _assert_not_gpu1(lineage_path)

    wl_code, wl_metrics = _http_json(f"{weightlab_url.rstrip('/')}/metrics", timeout_s=timeout_s)
    weightlab_ok = bool(wl_code == 200 and wl_metrics.get("ok") is True)
    canary_qs = "?live=1" if live_tool_canary else ""
    tc_code, tc_body = _http_json(f"{fusen_url.rstrip('/')}/v1/fusen/tool-canary{canary_qs}", timeout_s=timeout_s)
    tool_canary_ok = bool(tc_code == 200 and tc_body.get("ok") is True)

    verdict = evaluate_canary_metrics(
        baseline_pass_at_1=baseline_pass_at_1,
        candidate_pass_at_1=candidate_pass_at_1,
        baseline_tool_error_rate=baseline_tool_error_rate,
        candidate_tool_error_rate=candidate_tool_error_rate,
        wrong_acc=wrong_acc,
        tool_canary_ok=tool_canary_ok,
        weightlab_ok=weightlab_ok,
        max_pass_drop=max_pass_drop,
        max_tool_err_increase=max_tool_err_increase,
    )

    rollback_result: dict[str, Any] | None = None
    if not verdict["passed"] and not dry_run:
        rb_payload: dict[str, Any] = {"reason": "; ".join(verdict["reasons"])}
        if lineage_path:
            rb_payload["lineage_path"] = lineage_path
        rb_code, rb_body = _http_json(
            f"{weightlab_url.rstrip('/')}/rollback_rlcd_lora",
            method="POST",
            payload=rb_payload,
            timeout_s=timeout_s,
        )
        rollback_ok = bool(rb_code == 200 and rb_body.get("ok") is True)
        rollback_result = {
            "http_status": rb_code,
            "response": rb_body,
            "attempted": True,
            "rollback_ok": rollback_ok,
        }

    return {
        "schema": "axon.lora_canary_gate/1",
        "ts_et": _now_et(),
        "weightlab_http": wl_code,
        "weightlab_metrics": wl_metrics,
        "fusen_tool_canary_http": tc_code,
        "fusen_tool_canary": tc_body,
        "verdict": verdict,
        "rollback": rollback_result,
        "dry_run": dry_run,
    }


class _SelfTest(unittest.TestCase):
    def test_promote_and_auto_rollback_paths(self) -> None:
        rollback_calls: list[dict[str, Any]] = []
        canary_ok_box = {"ok": True}

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/metrics":
                    self._send(200, {"ok": True, "device": "cuda:0", "lineage_rows": 3})
                elif self.path.startswith("/v1/fusen/tool-canary"):
                    self._send(200, {"ok": canary_ok_box["ok"], "live": True})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if self.path == "/rollback_rlcd_lora":
                    rollback_calls.append(body)
                    self._send(200, {"ok": True, "rolled_back_to": {"adapter_sha256": "prev-sha"}, "lineage_rows": 3})
                else:
                    self._send(404, {"error": "not found"})

            def log_message(self, *_args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. Clean candidate -> PROMOTE, zero rollback calls
            r1 = run_lora_canary_gate(
                weightlab_url=base,
                fusen_url=base,
                baseline_pass_at_1=0.80,
                candidate_pass_at_1=0.84,
                baseline_tool_error_rate=0.02,
                candidate_tool_error_rate=0.01,
                wrong_acc=0,
            )
            self.assertEqual(r1["verdict"]["decision"], "PROMOTE")
            self.assertIsNone(r1["rollback"])
            self.assertEqual(len(rollback_calls), 0)

            # 2. Pass@1 drop -> AUTO_ROLLBACK triggers POST /rollback_rlcd_lora
            r2 = run_lora_canary_gate(
                weightlab_url=base,
                fusen_url=base,
                baseline_pass_at_1=0.80,
                candidate_pass_at_1=0.70,
                baseline_tool_error_rate=0.02,
                candidate_tool_error_rate=0.02,
                wrong_acc=0,
            )
            self.assertEqual(r2["verdict"]["decision"], "AUTO_ROLLBACK")
            self.assertIsNotNone(r2["rollback"])
            self.assertTrue(r2["rollback"]["response"]["ok"])
            self.assertEqual(len(rollback_calls), 1)

            # 3. GPU 1 endpoint unconditionally rejected
            with self.assertRaises(ValueError):
                run_lora_canary_gate(
                    weightlab_url="http://127.0.0.1:18307",
                    fusen_url=base,
                    baseline_pass_at_1=0.80,
                    candidate_pass_at_1=0.80,
                    baseline_tool_error_rate=0.02,
                    candidate_tool_error_rate=0.02,
                    wrong_acc=0,
                )
            with self.assertRaises(ValueError):
                run_lora_canary_gate(
                    weightlab_url=base,
                    fusen_url=base,
                    baseline_pass_at_1=0.80,
                    candidate_pass_at_1=0.80,
                    baseline_tool_error_rate=0.02,
                    candidate_tool_error_rate=0.02,
                    wrong_acc=0,
                    lineage_path="/var/lib/cere-t4/lineage.jsonl",
                )
            # 4. Unhealthy WeightLab fails closed even with good pass@1
            v_unhealthy = evaluate_canary_metrics(
                baseline_pass_at_1=0.80,
                candidate_pass_at_1=0.90,
                baseline_tool_error_rate=0.02,
                candidate_tool_error_rate=0.01,
                wrong_acc=0,
                tool_canary_ok=True,
                weightlab_ok=False,
            )
            self.assertEqual(v_unhealthy["decision"], "AUTO_ROLLBACK")
            # 5. Canary vault gate: tamper / regression fail-closed
            items = [{"id": "c1", "category": "coding", "prompt": "p1", "canonical_answer": "a1"}]
            sha = CanaryVaultGate.seal_vault(items)
            ok_scores = {
                "coding": 0.95,
                "formal_proof": 0.90,
                "human_edge": 0.88,
                "non_over_refusal": 1.0,
            }
            res_ok = CanaryVaultGate.evaluate(items, sha, ok_scores)
            self.assertTrue(res_ok["passed"])
            self.assertEqual(res_ok["decision"], "PROMOTE")
            self.assertFalse(res_ok["tamper_detected"])

            tampered = [dict(items[0]), {"id": "c1", "category": "coding", "prompt": "p1", "canonical_answer": "TAMPERED"}]
            res_tamper = CanaryVaultGate.evaluate(tampered, sha, ok_scores)
            self.assertTrue(res_tamper["tamper_detected"])
            self.assertFalse(res_tamper["passed"])
            self.assertEqual(res_tamper["decision"], "AUTO_ROLLBACK")

            bad_scores = dict(ok_scores)
            bad_scores["human_edge"] = 0.72
            res_reg = CanaryVaultGate.evaluate(items, sha, bad_scores)
            self.assertFalse(res_reg["passed"])
            self.assertIn("category_regressed:human_edge (0.7200 < 0.8500)", res_reg["reasons"])

            v_fail = evaluate_canary_metrics(
                baseline_pass_at_1=0.80,
                candidate_pass_at_1=0.92,
                baseline_tool_error_rate=0.02,
                candidate_tool_error_rate=0.01,
                wrong_acc=0,
                tool_canary_ok=True,
                weightlab_ok=True,
                canary_vault_result=res_reg,
            )
            self.assertFalse(v_fail["passed"])
            self.assertEqual(v_fail["decision"], "AUTO_ROLLBACK")
            self.assertIn("canary_vault_gate_failed", v_fail["reasons"])
        finally:
            srv.shutdown()
            srv.server_close()


    def test_zero_trust_provenance_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            f1 = tmp_path / "file1.txt"
            f2 = tmp_path / "file2.json"
            f1.write_text("canonical content 1", encoding="utf-8")
            f2.write_text('{"integrity": 1}', encoding="utf-8")
            expected_hashes = ZeroTrustProvenanceGuard.seal_paths([f1, f2])
            res_clean = ZeroTrustProvenanceGuard.verify_boundary(expected_hashes)
            self.assertTrue(res_clean["ok"])
            self.assertEqual(res_clean["decision"], "PROMOTE")
            self.assertEqual(res_clean["wrong_acc"], 0)
            # Mutate one protected file: verify_boundary must fail closed
            f1.write_text("tampered content 1", encoding="utf-8")
            res_tampered = ZeroTrustProvenanceGuard.verify_boundary(expected_hashes)
            self.assertFalse(res_tampered["ok"])
            self.assertEqual(res_tampered["decision"], "AUTO_ROLLBACK")
            self.assertEqual(res_tampered["wrong_acc"], 1)
            self.assertIn(str(f1), res_tampered["tampered_paths"])

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--weightlab-url", default=DEFAULT_WEIGHTLAB_URL)
    ap.add_argument("--fusen-url", default=DEFAULT_FUSEN_URL)
    ap.add_argument("--metrics-json", type=Path, default=None, help="JSON file with baseline/candidate canary metrics")
    ap.add_argument("--baseline-pass", type=float, default=None)
    ap.add_argument("--candidate-pass", type=float, default=None)
    ap.add_argument("--baseline-tool-err", type=float, default=None)
    ap.add_argument("--candidate-tool-err", type=float, default=None)
    ap.add_argument("--wrong-acc", type=int, default=None)
    ap.add_argument("--lineage-path", default=None)
    ap.add_argument("--no-live-canary", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    mdata = json.loads(args.metrics_json.read_text(encoding="utf-8")) if args.metrics_json else {}
    bp = args.baseline_pass if args.baseline_pass is not None else mdata.get("baseline_pass_at_1")
    cp = args.candidate_pass if args.candidate_pass is not None else mdata.get("candidate_pass_at_1")
    be = args.baseline_tool_err if args.baseline_tool_err is not None else mdata.get("baseline_tool_error_rate")
    ce = args.candidate_tool_err if args.candidate_tool_err is not None else mdata.get("candidate_tool_error_rate")
    wa = args.wrong_acc if args.wrong_acc is not None else mdata.get("wrong_acc")
    if any(x is None for x in (bp, cp, be, ce, wa)):
        ap.error("Explicit canary metrics (--baseline-pass/--candidate-pass/--baseline-tool-err/--candidate-tool-err/--wrong-acc or --metrics-json) are required.")

    out = run_lora_canary_gate(
        weightlab_url=args.weightlab_url,
        fusen_url=args.fusen_url,
        baseline_pass_at_1=float(bp),
        candidate_pass_at_1=float(cp),
        baseline_tool_error_rate=float(be),
        candidate_tool_error_rate=float(ce),
        wrong_acc=int(wa),
        lineage_path=args.lineage_path,
        live_tool_canary=not args.no_live_canary,
        dry_run=args.dry_run,
    )
    if args.write:
        DEFAULT_TELEMETRY_OUT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_TELEMETRY_OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with DEFAULT_HISTORY_OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts_et": out["ts_et"], **out["verdict"]}, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))
    if out["verdict"]["passed"]:
        return 0
    if out["rollback"] is not None and not out["rollback"].get("rollback_ok"):
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
