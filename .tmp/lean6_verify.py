import sys, subprocess, os
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
sys.path.insert(0,'tools/cerestrat')
sys.path.insert(0,'.')
import importlib.util
try:
    from tools.cerestrat.lean6_omni_baselines import run_omni_baselines
    omni=run_omni_baselines
except Exception:
    from tools.cerestrat.lean6_omni_baselines import run_omni_baselines as omni
from tools.cerestrat.lean6_hallucination_guard import HallucinationGuard, build_guard_manifest
from tools.cerestrat.lean6_robust_admissibility import verify_robust_admissibility
ok_hg,gm = HallucinationGuard.enforce(build_guard_manifest, 'lean6_hg')
ok_om, osum = omni('lean6_baselines')
ok_ro, rosum = verify_robust_admissibility()
assert ok_hg and ok_om and ok_ro
print(f'delta_guard={osum["delta_tokens"]} latency_saved={osum["latency_ms_saved"]} | robust={rosum["ok"]} | hg={gm["ok"]}')