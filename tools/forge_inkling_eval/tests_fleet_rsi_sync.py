#!/usr/bin/env python3
"""Unit tests for `fleet_rsi_sync.py` (100% local CPU, zero network/SSH calls)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fleet_rsi_sync as frs  # noqa: E402


def _make_fake_hub(root: Path, *, qwen_wrong_acc: int | None = 0, editswap_wrong_acc: int = 0) -> dict[str, Path]:
    """Create an isolated synthetic `gpumaster` artifact tree under `root`."""
    models = root / "models"
    v5_dir = models / "looped-qwen38-coder-v5-roi"
    active_dir = models / "looped-qwen38-coder-active"
    v5_dir.mkdir(parents=True, exist_ok=True)
    active_dir.mkdir(parents=True, exist_ok=True)

    ckpt_real = v5_dir / "ckpt_coder_v5.safetensors"
    ckpt_real.write_bytes(b"SAFETENSORS_QWEN38_V5_WEIGHTS_PAYLOAD" * 64)
    ckpt_link = active_dir / "ckpt.safetensors"
    ckpt_link.symlink_to(ckpt_real)

    bank = v5_dir / "axon_repo_mem_bank.safetensors"
    bank.write_bytes(b"REPO_MEM_BANK_V5_PAYLOAD" * 32)

    adapters = root / "adapters"
    rel_dir = adapters / "releases" / "rsi-nightly-test"
    rel_dir.mkdir(parents=True, exist_ok=True)
    lora_weights = rel_dir / "adapter_model.safetensors"
    lora_weights.write_bytes(b"EDITSWAP_LORA_WEIGHTS" * 32)
    lora_sha = hashlib.sha256(lora_weights.read_bytes()).hexdigest()
    lora_link = adapters / "rlcd-lora-active"
    lora_link.symlink_to(rel_dir)

    (adapters / "active_manifest.json").write_text(
        json.dumps(
            {
                "active_link": str(lora_link),
                "adapter_sha256": lora_sha,
                "cycle_id": "rsi-nightly-test",
                "release_dir": str(rel_dir),
                "wrong_acc": editswap_wrong_acc,
            }
        ),
        encoding="utf-8",
    )

    telemetry = root / "telemetry"
    telemetry.mkdir(parents=True, exist_ok=True)
    last_shas = telemetry / "last_deployed_shas.json"
    last_shas.write_text(json.dumps({"editswap_active": lora_sha}), encoding="utf-8")

    looped_ledger = telemetry / "looped_rsi_ledger.jsonl"
    if qwen_wrong_acc is not None:
        looped_ledger.write_text(
            json.dumps(
                {
                    "cycle_id": "looped-rsi-test-1",
                    "status": "ok",
                    "gate_passed": qwen_wrong_acc == 0,
                    "eval_metrics": {
                        "wrong_acc": qwen_wrong_acc,
                        "direct_parity": 1.0,
                        "candidate_pass_at_1": 0.6667,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

    out_dir = root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "looped_coder_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    return {
        "qwen38_ckpt": ckpt_link,
        "qwen38_ckpt_real": ckpt_real,
        "qwen38_bank": bank,
        "inkling_ckpt": models / "inkling-fusen-active" / "ckpt.safetensors",
        "inkling_bank": models / "inkling-fusen-active" / "axon_repo_mem_bank.safetensors",
        "adapters_dir": adapters,
        "last_deployed_shas": last_shas,
        "looped_ledger": looped_ledger,
        "out_dir": out_dir,
        "data_dir": data_dir,
        "fleet_config": root / "fleet_nodes.json",
    }


class TestFleetRsiSync(unittest.TestCase):
    def test_release_manifest_sha256_and_version_tags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            self.assertTrue(manifest["publishable"])
            self.assertTrue(manifest["published"])
            self.assertEqual(manifest["status"], "published")
            self.assertEqual(manifest["gate_violations"], [])

            expected_ckpt_sha = hashlib.sha256(hub["qwen38_ckpt_real"].read_bytes()).hexdigest()
            expected_bank_sha = hashlib.sha256(hub["qwen38_bank"].read_bytes()).hexdigest()

            qwen = manifest["artifacts"]["qwen3.8-fusen"]
            self.assertEqual(qwen["status"], "ready")
            self.assertEqual(qwen["wrong_acc"], 0)
            self.assertTrue(qwen["sync_eligible"])
            self.assertEqual(qwen["version_tag"], f"qwen3.8-fusen-v5-{expected_ckpt_sha[:8]}")
            self.assertEqual(qwen["files"][0]["sha256"], expected_ckpt_sha)
            self.assertEqual(qwen["files"][1]["sha256"], expected_bank_sha)

            ink = manifest["artifacts"]["inkling-fusen"]
            self.assertEqual(ink["status"], "pending_first_train")
            self.assertFalse(ink["sync_eligible"])

            es = manifest["artifacts"]["editswap_lora"]
            self.assertEqual(es["status"], "ready")
            self.assertEqual(es["wrong_acc"], 0)

            manifest_file = hub["out_dir"] / "fleet_release_manifest.json"
            self.assertTrue(manifest_file.is_file())
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["manifest_sha256"], manifest["manifest_sha256"])

    def test_release_manifest_inkling_ready_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            ink_dir = hub["inkling_ckpt"].parent
            ink_dir.mkdir(parents=True, exist_ok=True)
            hub["inkling_ckpt"].write_bytes(b"INKLING_FUSEN_V1_WEIGHTS" * 32)
            hub["inkling_bank"].write_bytes(b"INKLING_BANK_V1" * 16)
            (ink_dir / "eval_receipt.json").write_text(
                json.dumps({"wrong_acc": 0, "direct_parity": 1.0, "gate_passed": True}),
                encoding="utf-8",
            )
            ink_sha = hashlib.sha256(hub["inkling_ckpt"].read_bytes()).hexdigest()

            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            self.assertTrue(manifest["publishable"])
            ink = manifest["artifacts"]["inkling-fusen"]
            self.assertEqual(ink["status"], "ready")
            self.assertTrue(ink["sync_eligible"])
            self.assertEqual(ink["version_tag"], f"inkling-fusen-v1-{ink_sha[:8]}")

    def test_fail_closed_wrong_acc_nonzero_blocks_publish_and_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td), qwen_wrong_acc=2)
            # Pre-seed a previously valid manifest to verify fail-closed NEVER overwrites it
            existing_manifest = hub["out_dir"] / "fleet_release_manifest.json"
            existing_manifest.write_text('{"sentinel": "keep_previous_valid"}\n', encoding="utf-8")

            calls: list[list[str]] = []

            def fake_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                calls.append(cmd)
                return {"ok": True, "returncode": 0}

            res = frs.run_fleet_sync(
                apply=True,
                enable_megapc_sync=True,
                now_et="2026-12-04T14:00:00-05:00",
                out_dir=hub["out_dir"],
                fleet_config_path=hub["fleet_config"],
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                looped_data_dir=hub["data_dir"],
                log_knowledge_ledger=False,
                executor=fake_exec,
                env={},
            )
            self.assertFalse(res["manifest"]["publishable"])
            self.assertFalse(res["manifest"]["published"])
            self.assertEqual(res["manifest"]["status"], "refused_fail_closed")
            self.assertEqual(res["nodes"]["evo"]["status"], "blocked_manifest_gate")
            self.assertEqual(res["nodes"]["megapc_5090"]["status"], "blocked_manifest_gate")
            self.assertEqual(calls, [], "Fail-closed manifest MUST NOT execute any remote commands")
            self.assertIn("keep_previous_valid", existing_manifest.read_text(encoding="utf-8"))

    def test_fail_closed_missing_receipt_and_empty_file_sha_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td), qwen_wrong_acc=None)
            hub["qwen38_bank"].write_bytes(b"")  # zero-byte file violates artifact integrity

            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            self.assertFalse(manifest["publishable"])
            self.assertFalse(manifest["published"])
            joined = " ".join(manifest["gate_violations"])
            self.assertIn("wrong_acc", joined)
            self.assertIn("zero_size_file", joined)

            # Direct validator check for missing SHA-256
            ok, errs = frs.validate_artifact_for_sync(
                {
                    "status": "ready",
                    "gate_passed": True,
                    "wrong_acc": 0,
                    "bundle_sha256": "not-a-sha",
                    "files": [{"logical_name": "ckpt.safetensors", "sha256": "", "size_bytes": 123}],
                }
            )
            self.assertFalse(ok)
            self.assertTrue(any("missing_sha256" in e for e in errs))

    def test_evo_blackout_boundaries_et(self) -> None:
        cases = [
            ("2026-12-04T03:49:00-05:00", False, "planned_dry_run"),
            ("2026-12-04T03:50:00-05:00", True, "deferred_blackout_et"),
            ("2026-12-04T05:30:00-05:00", True, "deferred_blackout_et"),
            ("2026-12-04T07:04:59-05:00", True, "deferred_blackout_et"),
            ("2026-12-04T07:05:00-05:00", False, "planned_dry_run"),
        ]
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            node_cfg = frs.DEFAULT_PEER_NODES["evo"]
            for iso_ts, expected_blocked, expected_status in cases:
                with self.subTest(iso_ts=iso_ts):
                    now = frs.parse_now_et(iso_ts)
                    blk = frs.check_evo_blackout_et(now)
                    self.assertEqual(blk["in_blackout"], expected_blocked)
                    res = frs.sync_evo_node(manifest, node_cfg, now_et=now, apply=False)
                    self.assertEqual(res["status"], expected_status)
                    if expected_blocked:
                        self.assertEqual(res["commands"], [])
                    else:
                        self.assertGreaterEqual(len(res["commands"]), 3)

    def test_evo_blackout_refuses_apply_with_zero_executor_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T05:30:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            calls: list[list[str]] = []

            def fail_if_called(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                calls.append(cmd)
                raise AssertionError("Executor must NEVER be called during evo blackout")

            res = frs.sync_evo_node(
                manifest,
                frs.DEFAULT_PEER_NODES["evo"],
                now_et=frs.parse_now_et("2026-12-04T05:30:00-05:00"),
                apply=True,
                executor=fail_if_called,
            )
            self.assertEqual(res["status"], "deferred_blackout_et")
            self.assertFalse(res["executed"])
            self.assertEqual(calls, [])

    def test_evo_apply_outside_blackout_verifies_sha256_and_preserves_prev_ckpt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            executed: list[list[str]] = []

            def ok_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                executed.append(cmd)
                return {"ok": True, "returncode": 0, "stdout": "OK", "stderr": ""}

            res = frs.sync_evo_node(
                manifest,
                frs.DEFAULT_PEER_NODES["evo"],
                now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
                apply=True,
                executor=ok_exec,
            )
            self.assertEqual(res["status"], "synced_verified")
            self.assertTrue(res["executed"])
            self.assertEqual(res["rollback_preserved"], "prev_ckpt.safetensors")
            joined = "\n".join(" ".join(c) for c in executed)
            self.assertIn("rsync", joined)
            self.assertIn("sha256sum -c SHA256SUMS", joined)
            self.assertIn("prev_ckpt.safetensors", joined)

    def test_megapc_readonly_guard_default_blocks_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            calls: list[list[str]] = []

            def fail_if_called(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                calls.append(cmd)
                raise AssertionError("megapc_5090 MUST NOT be mutated without explicit opt-in")

            res = frs.sync_megapc_node(
                manifest,
                frs.DEFAULT_PEER_NODES["megapc_5090"],
                enable_megapc_sync=False,
                apply=True,
                executor=fail_if_called,
            )
            self.assertEqual(res["status"], "skipped_readonly_guard")
            self.assertEqual(res["mode"], "pull_manifest_only")
            self.assertFalse(res["mutated"])
            self.assertEqual(res["commands"], [])
            self.assertEqual(calls, [])

    def test_megapc_opt_in_canary_gate_blocks_missing_or_failing_canary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )

            # 1) Missing canary receipt -> stages only, NEVER promotes prod symlink
            staged_cmds: list[list[str]] = []

            def ok_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                staged_cmds.append(cmd)
                return {"ok": True, "returncode": 0}

            res_stage = frs.sync_megapc_node(
                manifest,
                frs.DEFAULT_PEER_NODES["megapc_5090"],
                enable_megapc_sync=True,
                canary_receipt=None,
                apply=True,
                executor=ok_exec,
            )
            self.assertEqual(res_stage["status"], "staged_awaiting_canary")
            self.assertFalse(res_stage["promoted"])
            self.assertNotIn("mv -Tf", "\n".join(" ".join(c) for c in staged_cmds))

            # 2) Failing canary receipt (direct_parity != 1.0 or wrong_acc != 0) -> blocked_canary_gate
            bad_calls: list[list[str]] = []
            res_bad = frs.sync_megapc_node(
                manifest,
                frs.DEFAULT_PEER_NODES["megapc_5090"],
                enable_megapc_sync=True,
                canary_receipt={"wrong_acc": 1, "direct_parity": 0.92, "status": "ok"},
                apply=True,
                executor=lambda cmd, t: (bad_calls.append(cmd) or {"ok": True, "returncode": 0}),
            )
            self.assertEqual(res_bad["status"], "blocked_canary_gate")
            self.assertFalse(res_bad["promoted"])
            self.assertEqual(bad_calls, [])

    def test_megapc_opt_in_promotes_only_with_valid_canary_and_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            canary_path = Path(td) / "canary_receipt.json"
            canary_path.write_text(
                json.dumps({"wrong_acc": 0, "direct_parity": 1.0, "status": "ok"}),
                encoding="utf-8",
            )
            executed: list[list[str]] = []

            def ok_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                executed.append(cmd)
                return {"ok": True, "returncode": 0}

            res = frs.run_fleet_sync(
                apply=True,
                nodes_filter=["megapc_5090"],
                enable_megapc_sync=False,  # enabled via env var below
                megapc_canary_receipt_path=canary_path,
                now_et="2026-12-04T14:00:00-05:00",
                out_dir=hub["out_dir"],
                fleet_config_path=hub["fleet_config"],
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                looped_data_dir=hub["data_dir"],
                log_knowledge_ledger=False,
                executor=ok_exec,
                env={frs.MEGAPC_OPT_IN_ENV: "1"},
            )
            mega = res["nodes"]["megapc_5090"]
            self.assertEqual(mega["status"], "synced_canary_verified")
            self.assertTrue(mega["promoted"])
            self.assertTrue(mega["canary_verified"])
            self.assertIn("sha256sum -c SHA256SUMS", "\n".join(" ".join(c) for c in executed))

    def test_gcp_missing_key_returns_awaiting_ssh_key_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            missing_key = Path(td) / "nonexistent_gcp_ed25519"
            res = frs.sync_gcp_burst_node(
                manifest,
                frs.DEFAULT_PEER_NODES["gcp_rtx_pro_6000"],
                now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
                gcp_key_path=missing_key,
                gcp_host="",
                apply=True,
                out_dir=hub["out_dir"],
                looped_data_dir=hub["data_dir"],
            )
            self.assertEqual(res["status"], "awaiting_ssh_key")
            self.assertEqual(res["idle_burn_usd"], 0.0)
            self.assertEqual(res["commands"], [])
            self.assertEqual(len(res["setup_instructions"]), 2)

    def test_gcp_below_watermark_holds_zero_idle_burn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            fake_key = Path(td) / "gcp_rtx6000_ed25519"
            fake_key.write_text("DUMMY_KEY_FOR_UNIT_TEST\n", encoding="utf-8")

            res = frs.sync_gcp_burst_node(
                manifest,
                frs.DEFAULT_PEER_NODES["gcp_rtx_pro_6000"],
                now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
                gcp_key_path=fake_key,
                gcp_host="ubuntu@203.0.113.10",
                watermark=100,
                new_verified_pairs=42,
                force_burst=False,
                apply=True,
                out_dir=hub["out_dir"],
                looped_data_dir=hub["data_dir"],
            )
            self.assertEqual(res["status"], "held_below_watermark")
            self.assertEqual(res["idle_burn_usd"], 0.0)
            self.assertEqual(res["commands"], [])

    def test_gcp_keyed_burst_plan_and_guaranteed_autostop_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            manifest = frs.build_release_manifest(
                now_et="2026-12-04T14:00:00-05:00",
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                out_dir=hub["out_dir"],
            )
            fake_key = Path(td) / "gcp_rtx6000_ed25519"
            fake_key.write_text("DUMMY_KEY_FOR_UNIT_TEST\n", encoding="utf-8")

            # Dry-run plan check
            plan = frs.sync_gcp_burst_node(
                manifest,
                frs.DEFAULT_PEER_NODES["gcp_rtx_pro_6000"],
                now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
                gcp_key_path=fake_key,
                gcp_host="ubuntu@203.0.113.10",
                watermark=100,
                max_minutes=45,
                new_verified_pairs=150,
                apply=False,
                out_dir=hub["out_dir"],
                looped_data_dir=hub["data_dir"],
            )
            self.assertEqual(plan["status"], "planned_burst_dry_run")
            self.assertEqual(plan["max_budget_minutes"], 45)
            self.assertAlmostEqual(plan["est_max_cost_usd"], 1.88, places=2)
            step_names = [c["name"] for c in plan["commands"]]
            self.assertIn("upload_scrubbed_bundle", step_names)
            self.assertIn("sm120_train_and_suite_abcd_ablation", step_names)
            self.assertIn("download_sha256_verified_artifacts", step_names)
            self.assertEqual(step_names[-1], "auto_stop_gcp_instance")

            # Apply with failure during training MUST still run auto_stop_gcp_instance in finally:
            executed_cmds: list[list[str]] = []

            def fail_on_train(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                executed_cmds.append(cmd)
                joined = " ".join(cmd)
                if "train_gcp_sm120_burst.py" in joined:
                    return {"ok": False, "returncode": 1, "stderr": "simulated training error"}
                return {"ok": True, "returncode": 0, "stdout": "ok"}

            res_apply = frs.sync_gcp_burst_node(
                manifest,
                frs.DEFAULT_PEER_NODES["gcp_rtx_pro_6000"],
                now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
                gcp_key_path=fake_key,
                gcp_host="ubuntu@203.0.113.10",
                watermark=100,
                max_minutes=30,
                new_verified_pairs=10,
                force_burst=True,
                apply=True,
                out_dir=hub["out_dir"],
                looped_data_dir=hub["data_dir"],
                executor=fail_on_train,
            )
            self.assertEqual(res_apply["status"], "burst_failed_autostopped")
            self.assertTrue(res_apply["auto_stop_executed"])
            self.assertTrue(res_apply["auto_stop_ok"])
            self.assertIn("shutdown -h now", " ".join(executed_cmds[-1]))

    def test_rollback_plan_and_guards(self) -> None:
        # 1) evo rollback blocked during 03:50-07:05 ET blackout
        rb_blk = frs.rollback_node(
            "evo",
            frs.DEFAULT_PEER_NODES["evo"],
            now_et=frs.parse_now_et("2026-12-04T04:15:00-05:00"),
            apply=True,
        )
        self.assertEqual(rb_blk["status"], "deferred_blackout_et")
        self.assertEqual(rb_blk["commands"], [])

        # 2) evo rollback outside blackout generates atomic prev_ckpt.safetensors swap
        rb_ok = frs.rollback_node(
            "evo",
            frs.DEFAULT_PEER_NODES["evo"],
            now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
            apply=False,
        )
        self.assertEqual(rb_ok["status"], "rollback_planned_dry_run")
        self.assertIn("prev_ckpt.safetensors", " ".join(rb_ok["commands"][0]["argv"]))
        self.assertIn("mv -Tf", " ".join(rb_ok["commands"][0]["argv"]))

        # 3) megapc_5090 rollback blocked without opt-in
        rb_mega = frs.rollback_node(
            "megapc_5090",
            frs.DEFAULT_PEER_NODES["megapc_5090"],
            now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
            enable_megapc_sync=False,
            apply=True,
        )
        self.assertEqual(rb_mega["status"], "skipped_readonly_guard")

    def test_et_markdown_report_and_ledger_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            missing_key = Path(td) / "missing_key"

            res = frs.run_fleet_sync(
                apply=False,
                now_et="2026-12-04T16:45:00-05:00",
                gcp_key_path=missing_key,
                gcp_host="",
                out_dir=hub["out_dir"],
                fleet_config_path=hub["fleet_config"],
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                looped_data_dir=hub["data_dir"],
                log_knowledge_ledger=True,
                env={},
            )
            report_path = Path(res["report_path"])
            self.assertTrue(report_path.is_file())
            md = report_path.read_text(encoding="utf-8")

            self.assertIn("2026-12-04 16:45:00 EST", md)
            self.assertIn("qwen3.8-fusen-v5-", md)
            self.assertIn("inkling-fusen", md)
            self.assertIn("pending_first_train", md)
            self.assertIn("03:50-07:05 America/New_York", md)
            self.assertIn("skipped_readonly_guard", md)
            self.assertIn("awaiting_ssh_key", md)
            self.assertIn("Activate `gcp_rtx_pro_6000` (2-Line Setup)", md)
            self.assertIn("GCP_RTX6000_HOST", md)

            # Verify JSONL ledger appended
            ledger_lines = (hub["out_dir"] / "fleet_rsi_sync_ledger.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(ledger_lines), 1)
            row = json.loads(ledger_lines[0])
            self.assertEqual(row["schema"], frs.SCHEMA_SYNC_RUN)

            # Verify fail-soft knowledge ledger recorded into isolated out_dir
            self.assertTrue((res.get("knowledge_ledger") or {}).get("ok"))
            self.assertTrue((hub["out_dir"] / "rsi_lessons_ledger.jsonl").is_file())

    def test_pull_verified_self_test_and_guards(self) -> None:
        st = frs.self_test()
        self.assertEqual(st["self_test"], "PASS")
        self.assertIn("evo_blackout_0350_0705_et_refusal", st["checks"])
        self.assertIn("megapc_5090_opt_in_default_off", st["checks"])
        self.assertIn("peer_candidate_sha256_dedup", st["checks"])

    def test_pull_verified_dry_run_is_zero_ssh_and_updates_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_fake_hub(Path(td))
            calls: list[list[str]] = []

            def fail_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                calls.append(cmd)
                raise AssertionError("Dry-run --pull-verified MUST NOT call SSH/rsync")

            res = frs.run_fleet_sync(
                apply=False,
                pull_verified=True,
                dry_run=True,
                now_et="2026-12-04T14:00:00-05:00",
                gcp_key_path=Path(td) / "missing_key",
                gcp_host="",
                out_dir=hub["out_dir"],
                fleet_config_path=hub["fleet_config"],
                qwen38_ckpt_path=hub["qwen38_ckpt"],
                qwen38_bank_path=hub["qwen38_bank"],
                inkling_ckpt_path=hub["inkling_ckpt"],
                inkling_bank_path=hub["inkling_bank"],
                adapters_dir=hub["adapters_dir"],
                last_deployed_shas_path=hub["last_deployed_shas"],
                looped_ledger_path=hub["looped_ledger"],
                looped_data_dir=hub["data_dir"],
                log_knowledge_ledger=False,
                executor=fail_exec,
                env={},
            )
            self.assertEqual(calls, [])
            self.assertTrue(res["dry_run"])
            self.assertEqual(res["pull_verified"]["evo"]["status"], "planned_pull_dry_run")
            self.assertEqual(res["pull_verified"]["megapc_5090"]["status"], "skipped_5090_opt_in_guard")
            self.assertEqual(res["pull_verified"]["gcp_rtx_pro_6000"]["status"], "awaiting_ssh_key")
            md = Path(res["report_path"]).read_text(encoding="utf-8")
            self.assertIn("Bidirectional Verified Artifact Pull-Back", md)
            self.assertIn("2026-12-04 14:00:00 EST", md)

    def test_pull_verified_sha256sums_mismatch_rejected_and_5090_opt_in_works(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            good_code = "def fast(x): return x"
            good_sha = hashlib.sha256(good_code.encode("utf-8")).hexdigest()

            def fake_exec_bad_sum(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                dest = Path(cmd[-1])
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "superopt_wins_dapo.jsonl").write_text(
                    json.dumps(
                        {
                            "target": "triton_sm120",
                            "fn_name": "k_tampered_file",
                            "optimized_code": good_code,
                            "candidate_sha256": good_sha,
                            "wrong_acc": 0,
                            "verified": True,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (dest / "SHA256SUMS").write_text(
                    f"{'0' * 64}  superopt_wins_dapo.jsonl\n",
                    encoding="utf-8",
                )
                return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}

            res = frs.pull_verified_from_peer(
                "megapc_5090",
                frs.DEFAULT_PEER_NODES["megapc_5090"],
                now_et=frs.parse_now_et("2026-12-04T14:00:00-05:00"),
                include_5090=True,
                dry_run=False,
                out_dir=tmp,
                run_id="t-badsum",
                executor=fake_exec_bad_sum,
            )
            self.assertEqual(res["status"], "pulled_all_rejected")
            self.assertEqual(res["ingest"]["accepted_new"], 0)
            self.assertEqual(res["ingest"]["rejected_count"], 1)
            self.assertIn("sha256sums_mismatch", str(res["ingest"]["rejected_samples"]))


if __name__ == "__main__":
    unittest.main()
