import re
from pathlib import Path

FILES = [
    "tools/omniworld/axon_math_neural_proposer.py",
    "tools/omniworld/cereworld_aaa_asset_taste_pipeline.py",
    "crates/axon-superopt/src/llm_proposer.rs",
    "tools/forge_inkling_eval/axon_harness_friction_fixer.py",
    "tools/forge_inkling_eval/local_distill_and_synth.py",
    "tools/forge_inkling_eval/loopgate_cost_shield_v2.py",
    "tools/forge_inkling_eval/tests_loopgate_cost_shield_v2.py",
    "tools/forge_inkling_eval/loopgate_rsi_runner.py",
    "tools/forge_inkling_eval/megabrain_harvest.py",
    "tools/forge_inkling_eval/repo_lora_abc_pilot.py",
    "tools/forge_inkling_eval/run_overnight_g10.py",
    "tools/forge_inkling_eval/fleet_elastic_ops.py",
    "tools/forge_inkling_eval/tests_fleet_elastic_ops.py",
]
OLD = "Qwen3.8-Flash-Next"
NEW = "cereworld-35b"
changed = 0
for f in FILES:
    p = Path(f)
    if not p.exists():
        print("MISSING", f)
        continue
    t = p.read_text(encoding="utf-8", errors="surrogateescape")
    if OLD in t:
        t = t.replace(OLD, NEW)
        p.write_text(t, encoding="utf-8", errors="surrogateescape")
        changed += 1
        print("REPLACED", f)
    else:
        print("NO-OLD", f)

# ARM_QWEN_MODEL_KEYS special in loopgate_rsi_runner.py
p = Path("tools/forge_inkling_eval/loopgate_rsi_runner.py")
if p.exists():
    t = p.read_text(encoding="utf-8", errors="surrogateescape")
    # Replace the tuple entry
    t = re.sub(r'ARM_QWEN_MODEL_KEYS\s*=\s*\(\s*"cereworld-35b",\s*"Qwen4-35B-A3B",\s*"claude-qwen"\s*\)',
               'ARM_QWEN_MODEL_KEYS = ("cereworld-35b", "Qwen4-35B-A3B", "claude-qwen")',
               t)
    p.write_text(t, encoding="utf-8", errors="surrogateescape")

print(f"\nTotal files changed: {changed}")