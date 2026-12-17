"""diagnostic 39: CereWorld AAA Layer-6 wiring + 4-voice NPC in fusen_router.py"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

FR = ROOT / "tools" / "forge_inkling_eval" / "fusen_router.py"
txt = FR.read_text(encoding="utf-8")
diffs = []

EP_PREFIXES = [
    '/v1/worlds/',
    '/v1/creator-sdk/',
    '/v1/accounts/',
]

def _find_aaa_layer6_block() -> tuple[str, str]:
    start = txt.find("# ── CereWorld AAA Layer-6")
    if start < 0:
        return "", ""
    end = txt.find("\nasync def ", start + 1)
    if end < 0:
        end = len(txt)
    return txt[start:end], txt[:start] + txt[end:]

L6_BLOCK, _ = _find_aaa_layer6_block()

ENDPOINTS = [
    ("/v1/worlds/{wid}/ecology",                       "GET",  "get_layer6_ecology().get_snapshot(wid)"),
    ("/v1/worlds/{wid}/adaptive-music",                "GET",  "compute_adaptive_stem_mix(...)"),
    ("/v1/worlds/{wid}/cinematics",                    "GET",  "get_cinematic_postfx_and_cutscenes(wid)"),
    ("/v1/creator-sdk/templates",                      "GET",  "SCRIPT_TEMPLATES + SAFE_PRIMITIVES"),
    ("/v1/accounts/{aid}",                             "GET",  "get_layer6_store().get_account(aid)"),
    ("/v1/worlds/{wid}/ecology",                       "POST", "get_layer6_ecology().step_ecology(wid, hours)"),
    ("/v1/creator-sdk/run",                            "POST", "CreatorScriptSandbox.execute_script(...)"),
    ("/v1/accounts/{aid}/link",                        "POST", "link_identity(...)"),
    ("/v1/accounts/{aid}/wallet",                      "POST", "credit_wallet(...)"),
    ("/v1/accounts/{aid}/cloud-save",                  "POST", "sync_cloud_save(...)"),
    ("/v1/accounts/{aid}/qr-handoff",                  "POST", "create_qr_handoff(...) / redeem_qr_handoff(...)"),
]

# ── Check 1: 11 endpoints present in diff ──
missing_eps = []
for ep_path, method, fn in ENDPOINTS:
    if ep_path not in L6_BLOCK:
        missing_eps.append(f"{method} {ep_path}")
if missing_eps:
    diffs.append(f"[FIX] Missing {len(missing_eps)} AAA Layer-6 endpoint(s): {'; '.join(missing_eps)}")

# ── Check 2: no regression — existing AAA endpoints still present ──
for legacy_ep in ["/v1/ai-osd", "/v1/on-policy-rlvr/rollout", "/v1/worlds/{wid}/ecology/step"]:
    if legacy_ep not in txt:
        diffs.append(f"[FIX] Regression: legacy endpoint {legacy_ep} removed")

# ── Check 3: 4-voice NPC speaker IDs ──
for sid in ("npc_guard", "npc_elder", "npc_merchant", "npc_narrator"):
    if f'"speaker_id": "{sid}"' not in txt and f'"{sid}"' not in txt:
        diffs.append(f"[FIX] Missing 4-voice NPC speaker_id: {sid}")

# ── Check 4: voice_id field present on each speaker line ──
for sid in ("npc_guard", "npc_elder", "npc_merchant", "npc_narrator"):
    if f'"voice_id": "{sid}"' not in txt:
        diffs.append(f"[FIX] speaker_id '{sid}' missing voice_id field")

# ── Check 5: no duplicate speaker_id in the same NPC line list ──
import re
spk_ids = re.findall(r'"speaker_id":\s*"(npc_\w+)"', txt)
from collections import Counter
for sid, cnt in Counter(spk_ids).items():
    if cnt > 1:
        diffs.append(f"[FIX] speaker_id '{sid}' appears {cnt}x in same NPC line list — use 2 distinct voices per speaker_id")

# ── Check 6: syntax check ──
try:
    import ast
    ast.parse(txt)
except SyntaxError as e:
    diffs.append(f"[FIX] SyntaxError in fusen_router.py line {e.lineno}: {e.msg}")

# ── Check 7: gate function defined ──
if "_cw_aaa_layer6_gate" not in txt:
    diffs.append("[FIX] Missing _cw_aaa_layer6_gate() gate function")

if not diffs:
    print("OK: 11/11 AAA Layer-6 endpoints wired; 4-voice NPC speaker_ids registered; no regressions")
    print("ENDPOINTS:")
    for ep_path, method, fn in ENDPOINTS:
        print(f"  {method:4s}  {ep_path:48s}  →  {fn}")
    print(f"SPEAKER_IDS: {sorted(set(spk_ids))}")
    sys.exit(0)
else:
    for d in diffs:
        print(f"  {d}")
    print(f"FAIL: {len(diffs)} check(s) failed")
    sys.exit(1)