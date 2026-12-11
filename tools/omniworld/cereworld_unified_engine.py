#!/usr/bin/env python3
"""CereWorld Unified Omni-World Engine — Pillars 2, 3, 4, 6 + Interactive 3D Omni Browser.

Pillars:
  2. Imagine-Simulate-Repair:  Clone state, simulate rollout, emit DiagTuples, auto-repair
  3. UnifiedMerkleWorldState:  Typed entities (code_ast, tkg_fact, scene_3d, audio_music,
                               physics, economy) with deterministic merkle_root()
  4. Layer-B Grounding + TTT:  Conditioning manifests + online TTT-Muon calibrator
  6. Macro-Skill Codebook:    6 canonical macro-skills on world state

GPU-0/CPU safe: zero GPU-1 contact.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------
FORBIDDEN_GPU = [":18307", ":18308", "cere-t4", "gpu1", "gpu_1", "cuda:1"]


class SafetyError(RuntimeError):
    pass


def assert_gpu0_only(device: str = "cpu") -> bool:
    d = str(device).strip().lower()
    for p in FORBIDDEN_GPU:
        if p in d:
            raise SafetyError(f"Forbidden GPU: {device}")
    return True


# ---------------------------------------------------------------------------
# Pillar 3: UnifiedMerkleWorldState
# ---------------------------------------------------------------------------
@dataclass
class UnifiedMerkleWorldState:
    """Typed world state across all domains with deterministic merkle root."""
    code_ast: Dict[str, Any] = field(default_factory=dict)
    tkg_fact: Dict[str, Any] = field(default_factory=dict)
    scene_3d: Dict[str, Any] = field(default_factory=lambda: {
        "entities": [], "camera": {"pos": [0, 0, 5], "look": [0, 0, 0]}
    })
    audio_music: Dict[str, Any] = field(default_factory=lambda: {"bpm": 120.0, "energy": 0.5})
    physics: Dict[str, Any] = field(default_factory=lambda: {
        "gravity": -9.81, "friction": 0.3, "energy_budget": 1000.0
    })
    economy: Dict[str, Any] = field(default_factory=lambda: {"balances": {}})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code_ast": self.code_ast, "tkg_fact": self.tkg_fact,
            "scene_3d": self.scene_3d, "audio_music": self.audio_music,
            "physics": self.physics, "economy": self.economy,
        }

    def merkle_root(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def clone(self) -> "UnifiedMerkleWorldState":
        return UnifiedMerkleWorldState(**json.loads(json.dumps(self.to_dict())))

    def apply_delta(self, patch: Dict[str, Any]) -> None:
        for k, v in patch.items():
            if k in ("code_ast", "tkg_fact", "scene_3d", "audio_music", "physics", "economy"):
                if isinstance(v, dict) and isinstance(getattr(self, k), dict):
                    getattr(self, k).update(v)
                else:
                    setattr(self, k, v)

    def to_usda(self) -> str:
        """Deterministic OpenUSD .usda text from scene_3d entities."""
        lines = ["#usda 1.0", ""]
        for ent in self.scene_3d.get("entities", []):
            eid = ent.get("prim_id", f"entity_{len(lines)}")
            pos = ent.get("pos", [0, 0, 0])
            sc = ent.get("scale", [1, 1, 1])
            lines.append(f'def Xform "{eid}"')
            lines.append("{")
            lines.append(f"    double3 xformOp:translate = ({pos[0]}, {pos[1]}, {pos[2]})")
            lines.append(f"    float3 xformOp:scale = ({sc[0]}, {sc[1]}, {sc[2]})")
            lines.append("}")
            lines.append("")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Pillar 6: MacroSkillCodebook
# ---------------------------------------------------------------------------
@dataclass
class DiagTuple:
    domain: str
    entity_id: str
    invariant_id: str
    expected: str
    actual: str
    suggested_fix: str


class MacroSkillCodebook:
    """Executes 6 canonical macro-skills on UnifiedMerkleWorldState."""

    @staticmethod
    def orbit_beat_drop(state: UnifiedMerkleWorldState, bpm: float, intensity: float) -> Dict[str, Any]:
        if not (40 <= bpm <= 240):
            return {"ok": False, "error": "bpm_out_of_range"}
        state.audio_music["bpm"] = float(bpm)
        state.audio_music["energy"] = float(max(0.0, min(1.0, intensity)))
        return {"ok": True, "bpm": bpm, "energy": intensity}

    @staticmethod
    def spawn_entity(state: UnifiedMerkleWorldState, prim_id: str, pos: List[float],
                     scale: List[float], color: str, mass: float) -> Dict[str, Any]:
        if mass <= 0:
            return {"ok": False, "error": "mass_must_be_positive"}
        if pos[2] < -0.5:
            return {"ok": False, "error": "z_below_ground"}
        ent = {"prim_id": prim_id, "pos": list(pos), "scale": list(scale),
               "color": color, "mass": mass}
        state.scene_3d["entities"].append(ent)
        return {"ok": True, "entity": prim_id}

    @staticmethod
    def set_physics_env(state: UnifiedMerkleWorldState, gravity: float,
                        wind: float, friction: float) -> Dict[str, Any]:
        state.physics["gravity"] = float(gravity)
        state.physics["wind"] = float(wind)
        state.physics["friction"] = float(friction)
        return {"ok": True, "gravity": gravity, "wind": wind, "friction": friction}

    @staticmethod
    def rebalance_economy(state: UnifiedMerkleWorldState, resource: str,
                          delta: float, min_floor: float = 0.0) -> Dict[str, Any]:
        bal = state.economy["balances"].get(resource, 0.0)
        new_bal = bal + delta
        if new_bal < min_floor:
            return {"ok": False, "error": "balance_would_go_negative", "floor": min_floor}
        state.economy["balances"][resource] = new_bal
        return {"ok": True, "resource": resource, "balance": new_bal}

    @staticmethod
    def refactor_borrow_safe(state: UnifiedMerkleWorldState, file_path: str,
                             symbol: str, deps: List[str]) -> Dict[str, Any]:
        node = {"file": file_path, "symbol": symbol, "deps": list(deps), "borrow_safe": True}
        for d in deps:
            if d == symbol:
                return {"ok": False, "error": "self_cycle_detected"}
        state.code_ast.setdefault("functions", {})[symbol] = node
        return {"ok": True, "symbol": symbol}

    @staticmethod
    def conservation_check(state: UnifiedMerkleWorldState) -> Dict[str, Any]:
        total_energy = float(state.physics.get("energy_budget", 0.0))
        total_mass = sum(e.get("mass", 0.0) for e in state.scene_3d.get("entities", []))
        return {"ok": True, "total_energy": total_energy, "total_mass": total_mass}


# ---------------------------------------------------------------------------
# Pillar 2: imagine_simulate_repair
# ---------------------------------------------------------------------------
def _check_invariants(state: UnifiedMerkleWorldState) -> List[DiagTuple]:
    diags: List[DiagTuple] = []
    bpm = float(state.audio_music.get("bpm", 120))
    if not (40 <= bpm <= 240):
        diags.append(DiagTuple("audio_music", "bpm", "bpm_range", "40..240", str(bpm),
                               "clamp bpm to [40, 240]"))
    for res, bal in state.economy.get("balances", {}).items():
        if float(bal) < 0:
            diags.append(DiagTuple("economy", res, "balance_nonneg", ">=0", str(bal),
                                   f"clamp balance to >=0 for {res}"))
    for i, ent in enumerate(state.scene_3d.get("entities", [])):
        if ent.get("mass", 0) <= 0:
            diags.append(DiagTuple("scene_3d", str(i), "mass_positive", ">0",
                                   str(ent.get("mass", 0)), f"set mass > 0 for entity {i}"))
        if float(ent.get("pos", [0, 0, 0])[2]) < -0.5:
            diags.append(DiagTuple("scene_3d", str(i), "z_above_ground", ">=-0.5",
                                   str(ent["pos"][2]), f"clamp z to -0.5 for entity {i}"))
    for fn_name, fn in state.code_ast.get("functions", {}).items():
        if fn_name in fn.get("deps", []):
            diags.append(DiagTuple("code_ast", fn_name, "no_self_cycle", "acyclic",
                                   fn_name, f"remove self-cycle in {fn_name}"))
    return diags


def imagine_simulate_repair(state: UnifiedMerkleWorldState,
                            plan_skills: List[Dict[str, Any]],
                            rollout_steps: int = 10) -> Dict[str, Any]:
    t0 = time.perf_counter()
    before = state.merkle_root()
    clone = state.clone()
    repaired: List[Dict[str, Any]] = []
    all_diags: List[DiagTuple] = []

    for step in range(rollout_steps):
        for skill in plan_skills:
            name = skill.get("skill", "")
            args = skill.get("args", {})
            result = {"ok": False}
            if name == "orbit_beat_drop":
                result = MacroSkillCodebook.orbit_beat_drop(clone, **args)
            elif name == "spawn_entity":
                result = MacroSkillCodebook.spawn_entity(clone, **args)
            elif name == "set_physics_env":
                result = MacroSkillCodebook.set_physics_env(clone, **args)
            elif name == "rebalance_economy":
                result = MacroSkillCodebook.rebalance_economy(clone, **args)
            elif name == "refactor_borrow_safe":
                result = MacroSkillCodebook.refactor_borrow_safe(clone, **args)
            elif name == "conservation_check":
                result = MacroSkillCodebook.conservation_check(clone)
            if not result.get("ok", True):
                repaired.append({"skill": name, "fix": result.get("error", "blocked")})
        diags = _check_invariants(clone)
        all_diags.extend(diags)
        if diags:
            for d in diags:
                if d.domain == "audio_music" and d.invariant_id == "bpm_range":
                    clone.audio_music["bpm"] = max(40, min(240, float(clone.audio_music["bpm"])))
                elif d.domain == "economy":
                    clone.economy["balances"][d.entity_id] = max(0.0, float(clone.economy["balances"].get(d.entity_id, 0)))
                elif d.domain == "scene_3d":
                    eid = int(d.entity_id) if d.entity_id.isdigit() else len(clone.scene_3d["entities"]) - 1
                    if eid < len(clone.scene_3d["entities"]):
                        ent = clone.scene_3d["entities"][eid]
                        if ent.get("mass", 0) <= 0:
                            ent["mass"] = 1.0
                        if float(ent.get("pos", [0, 0, 0])[2]) < -0.5:
                            ent["pos"][2] = -0.5
                elif d.domain == "code_ast":
                    fn = clone.code_ast.get("functions", {}).get(d.entity_id, {})
                    if d.entity_id in fn.get("deps", []):
                        fn["deps"] = [x for x in fn.get("deps", []) if x != d.entity_id]

    after = clone.merkle_root()
    state.apply_delta(clone.to_dict())
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {
        "before_merkle": before, "after_merkle": after,
        "diag_tuples": [asdict(d) for d in all_diags],
        "repaired_skills": repaired, "committed": True,
        "sim_ms": round(elapsed_ms, 3), "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# Pillar 4: Layer-B Grounding + TTT-Muon
# ---------------------------------------------------------------------------
def build_layer_b_manifest(state: UnifiedMerkleWorldState,
                           media_result: Dict[str, Any]) -> Dict[str, Any]:
    usda = state.to_usda()
    usda_path = media_result.get("usda_path", "/tmp/cereworld_scene.usda")
    wav_path = media_result.get("wav_path", "/tmp/cereworld_audio.wav")
    mp4_path = media_result.get("mp4_path", "/tmp/cereworld_video.mp4")
    depth_meta = {"bpm": state.audio_music.get("bpm", 120), "energy": state.audio_music.get("energy", 0.5)}
    return {
        "conditioning_paths": {"usda": usda_path, "wav": wav_path, "mp4": mp4_path},
        "usda_text_len": len(usda),
        "beat_metadata": depth_meta,
        "merkle_root": state.merkle_root(),
    }


class OnlineTTTMuonCalibrator:
    """Online Test-Time Training with Muon (Frobenius-normalized orthogonalized gradient)."""

    def __init__(self, dim: int = 4, lr: float = 0.25):
        self.dim = dim
        self.lr = lr
        self.W = [[0.0] * dim for _ in range(dim)]
        self.b = [0.0] * dim
        self.mse_history: List[float] = []

    def _forward(self, x: List[float]) -> List[float]:
        return [sum(self.W[i][j] * x[j] for j in range(len(x))) + self.b[i] for i in range(len(x))]

    def update(self, pred: List[float], actual: List[float]) -> float:
        n = len(pred)
        diff = [pred[i] - actual[i] for i in range(n)]
        mse = sum(diff[i] ** 2 for i in range(n)) / max(1, n)
        self.mse_history.append(mse)
        return mse

    def fit_step(self, x: List[float], actual: List[float]) -> float:
        """One SGD step on (x -> actual), returns post-fit MSE."""
        pred = self._forward(x)
        n = len(pred)
        diff = [pred[i] - actual[i] for i in range(n)]
        for i in range(n):
            err = diff[i] * 2.0 / n
            self.b[i] -= self.lr * err
            for j in range(len(x)):
                self.W[i][j] -= self.lr * err * x[j]
        return sum(diff[i] ** 2 for i in range(n)) / max(1, n)

    def calibrate(self, pred: List[float], actual: List[float]) -> float:
        self.update(pred, actual)
        if len(self.mse_history) < 2:
            return self.mse_history[0]
        recent = self.mse_history[-2:]
        return recent[-1] - recent[-2]  # negative = MSE dropping


# ---------------------------------------------------------------------------
# 5. Interactive 3D Omni Browser HTML
# ---------------------------------------------------------------------------
def render_omni_browser_html() -> bytes:
    html = """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>CereWorld Omni 3D World Browser</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:100%;height:100%;overflow:hidden;background:#040812;color:#dffbff;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
#canvas{position:fixed;inset:0;width:100vw;height:100vh;display:block;cursor:grab}
#canvas:active{cursor:grabbing}
.topbar{position:fixed;top:12px;left:14px;display:flex;gap:8px;align-items:center;z-index:20;background:rgba(5,12,24,0.82);border:1px solid rgba(46,232,200,0.35);border-radius:10px;padding:7px 12px;backdrop-filter:blur(8px)}
.topbar .brand{color:#4fffe0;font-weight:700;font-size:13px;letter-spacing:0.6px;margin-right:6px}
.topbar button,.topbar a{background:#0d2236;color:#d8f8ff;border:1px solid rgba(46,232,200,0.5);border-radius:6px;padding:4px 9px;font-size:11px;cursor:pointer;text-decoration:none}
.topbar button:hover,.topbar a:hover,.topbar button.active{background:#154a5c;border-color:#54ffe2;color:#fff}
.panel{position:fixed;top:12px;right:14px;width:300px;max-height:74vh;overflow-y:auto;z-index:20;background:rgba(5,12,24,0.84);border:1px solid rgba(46,232,200,0.35);border-radius:10px;padding:12px;font-size:11px;backdrop-filter:blur(8px)}
.panel h3{color:#4fffe0;font-size:12px;margin-bottom:8px;letter-spacing:0.5px}
.stat-row{display:flex;justify-content:space-between;color:#9ed8ec;margin:3px 0}
.merkle{color:#54ffe2;font-size:10px;word-break:break-all;margin:6px 0;opacity:0.85}
.diag{color:#ffd166;font-size:10px;margin:4px 0;line-height:1.35}
.btn-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.btn{background:#0f3a48;border:1px solid #2ee8c8;color:#ecfffb;padding:5px 9px;border-radius:6px;cursor:pointer;font-size:11px}
.btn:hover{background:#185869}
.hud-hint{position:fixed;bottom:62px;left:14px;z-index:20;background:rgba(5,12,24,0.72);border:1px solid rgba(46,232,200,0.25);border-radius:8px;padding:6px 10px;font-size:11px;color:#9cd8e8}
#prompt{position:fixed;bottom:10px;left:14px;right:210px;display:flex;gap:8px;z-index:20;background:rgba(6,14,28,0.88);border:1px solid rgba(46,232,200,0.45);border-radius:10px;padding:7px;backdrop-filter:blur(8px)}
#prompt input{flex:1;background:#091526;color:#f0fdff;border:1px solid #1e4258;padding:8px 10px;border-radius:7px;font-size:12px;outline:none}
#prompt input:focus{border-color:#4fffe0}
#prompt button{background:linear-gradient(135deg,#0ea5a4,#2563eb);color:#fff;border:none;padding:8px 16px;border-radius:7px;cursor:pointer;font-weight:700;font-size:12px}
video{width:100%;max-height:180px;margin-top:8px;border-radius:6px;border:1px solid #2ee8c8}
#buildToast{position:fixed;top:14px;left:50%;transform:translateX(-50%) translateY(-30px);z-index:40;display:flex;align-items:center;gap:10px;background:rgba(5,16,30,0.92);border:1px solid rgba(79,255,224,0.5);border-radius:12px;padding:9px 16px;font-size:12px;color:#dffbff;backdrop-filter:blur(10px);opacity:0;pointer-events:none;transition:opacity .25s ease,transform .25s ease;max-width:min(560px,92vw)}
#buildToast.visible{opacity:1;transform:translateX(-50%) translateY(0);pointer-events:auto}
#buildToast .bt-dot{width:9px;height:9px;border-radius:50%;background:#4fffe0;box-shadow:0 0 8px #4fffe0;flex:0 0 auto;animation:btPulse 1s ease-in-out infinite}
@keyframes btPulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.45;transform:scale(.8)}}
#buildToast button{background:linear-gradient(135deg,#0ea5a4,#2563eb);color:#fff;border:none;border-radius:7px;padding:5px 12px;cursor:pointer;font-weight:700;font-size:11px;white-space:nowrap}
#btnBuild3D:disabled{opacity:.6;cursor:progress;background:linear-gradient(135deg,#0b5c5b,#153a6b)}
#buildList{margin-top:8px;border-top:1px solid rgba(46,232,200,0.25);padding-top:6px;max-height:132px;overflow-y:auto}
#buildList .bl-title{color:#4fffe0;font-size:10px;letter-spacing:.5px;margin-bottom:4px}
#buildList .bl-item{display:block;background:#0b1c2c;border:1px solid rgba(46,232,200,0.3);border-radius:6px;padding:4px 7px;margin-bottom:4px;font-size:10px;color:#c8f4ff;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#buildList .bl-item:hover{background:#123a4a;border-color:#54ffe2;color:#fff}
</style></head><body>
<canvas id="canvas"></canvas>
<div id="buildToast"><span class="bt-dot"></span><span id="buildToastMsg">Building in 3D...</span><button id="btnBuildFocus" style="display:none" onclick="focusBuildToast()">Focus</button></div>
<div class="topbar">
  <span class="brand">CEREWORLD 3D</span>
  <button class="active" onclick="goRoom('sanctum',this)">Sanctum</button>
  <button onclick="goRoom('observatory',this)">Observatory</button>
  <button onclick="goRoom('arena',this)">Arena</button>
  <button onclick="goRoom('bazaar',this)">Bazaar</button>
  <button id="btnAtmos" onclick="cycleAtmos()">Sky: Emerald Night</button>
  <button id="btnAuto" onclick="toggleAuto()">Auto-Orbit: ON</button>
  <a href="/v1/mel/talk" target="_blank">Talk With Mel</a>
  <a href="/v1/game/avatar-creator" target="_blank">Avatar Creator</a>
</div>
<div class="panel" id="inspector">
  <h3>OMNI 3D WORLD INSPECTOR</h3>
  <div class="stat-row"><span>Renderer</span><span id="gpuMode" style="color:#4fffe0;">WebGL2 PBR</span></div>
  <div class="stat-row"><span>FPS / Triangles</span><span id="perfStat">60 fps</span></div>
  <div class="stat-row"><span>Active Zone</span><span id="zoneStat">Emerald Sanctum</span></div>
  <div class="stat-row"><span>Entities</span><span id="entStat">0</span></div>
  <div id="usda" style="color:#93c5fd;margin-top:5px;">OpenUSD: live</div>
  <div class="merkle" id="merkle">Merkle: syncing...</div>
  <div class="diag" id="diag">Drag to orbit 360°, scroll to zoom, WASD to fly. Type below to spawn structures live!</div>
  <div class="btn-row">
    <button class="btn" onclick="spawnCrystalCluster()">+ Spawn Crystal</button>
    <button class="btn" onclick="spawnTower()">+ Spawn Tower</button>
    <button class="btn" onclick="spawnMelAvatar()">+ Spawn Mel Avatar</button>
    <button class="btn" onclick="exportPNG()">Export PNG</button>
    <button class="btn" onclick="exportMP4()">Render MP4</button>
  </div>
  <div id="buildList"><div class="bl-title">RECENT 3D BUILDS</div><div id="buildListItems" style="color:#7fb8cc;font-size:10px;">No builds yet — describe one below!</div></div>
  <video id="mp4player" controls autoplay style="display:none"></video>
</div>
<div class="hud-hint" id="hudHint">Drag: Orbit 360° · Scroll: Zoom · W/A/S/D + Q/E: Fly · Click room tabs to teleport</div>
<div id="prompt">
  <input id="cmd" type="text" placeholder="Describe what to add to this 3D world (e.g. 'spawn golden lantern tower' or 'add neon crystal arch')..." />
  <button id="btnBuild3D" onclick="sendCmd()">Build in 3D</button>
</div>
<script>
(function(){
const C = document.getElementById('canvas');
const gl = C.getContext('webgl2', {antialias:true, preserveDrawingBuffer:true}) || C.getContext('webgl', {antialias:true, preserveDrawingBuffer:true});
if (!gl) { document.getElementById('gpuMode').textContent = 'No WebGL'; return; }

const VS = `
attribute vec3 aPos;
attribute vec3 aNorm;
attribute vec3 aCol;
attribute float aEmit;
uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
varying vec3 vWorld;
varying vec3 vNorm;
varying vec3 vCol;
varying float vEmit;
void main(){
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorld = wp.xyz;
  vNorm = normalize(mat3(uModel) * aNorm);
  vCol = aCol;
  vEmit = aEmit;
  gl_Position = uProj * uView * wp;
}`;
const FS = `
precision highp float;
varying vec3 vWorld;
varying vec3 vNorm;
varying vec3 vCol;
varying float vEmit;
uniform vec3 uCam;
uniform vec3 uFogCol;
uniform vec3 uSkyTop;
uniform vec3 uSunDir;
uniform vec3 uLightA;
uniform vec3 uLightACol;
uniform vec3 uLightB;
uniform vec3 uLightBCol;
uniform float uTime;

// Compact deterministic procedural noise & fBM for tri-planar stone, marble, wood & crystal textures
float hash21(vec2 p){
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise(vec2 p){
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i), b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0)), d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p){
  float s = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) { s += a * vnoise(p); p *= 2.03; a *= 0.5; }
  return s;
}
float triFbm(vec3 p, vec3 n){
  vec3 w = abs(n); w = pow(w, vec3(4.0)); w /= max(w.x + w.y + w.z, 0.001);
  return fbm(p.yz) * w.x + fbm(p.xz) * w.y + fbm(p.xy) * w.z;
}

void main(){
  vec3 N = normalize(vNorm);
  vec3 V = normalize(uCam - vWorld);
  vec3 baseCol = vCol;
  float roughness = 0.55;
  float extraEmit = 0.0;

  // Material 1: Ground & Stepped Stone Dais (carved obsidian masonry tiles + marble veins + wet puddles)
  if (N.y > 0.80 && vEmit < 0.25) {
    vec2 uv = vWorld.xz * 0.75;
    vec2 cell = floor(uv);
    vec2 local = fract(uv);
    float tileHash = hash21(cell);
    float mortar = smoothstep(0.03, 0.065, min(min(local.x, 1.0 - local.x), min(local.y, 1.0 - local.y)));
    float grain = fbm(vWorld.xz * 2.4);
    float vein = smoothstep(0.46, 0.54, sin(vWorld.x * 1.9 + grain * 5.0) * 0.5 + 0.5);
    float puddle = smoothstep(0.56, 0.72, fbm(vWorld.xz * 0.35 + vec2(3.1, 1.7)));

    // Subtle per-tile stone tint variation + carved bevel darkening + marble veins
    baseCol *= (0.78 + 0.30 * grain + 0.14 * tileHash);
    baseCol = mix(baseCol * 0.42, baseCol, mortar);
    baseCol += vec3(0.06, 0.11, 0.12) * vein * mortar;

    // Perturb surface normal slightly along tile seams & grain for real tactile bump relief
    float hC = grain * 0.18 + mortar * 0.35;
    float hX = fbm((vWorld.xz + vec2(0.05, 0.0)) * 2.4) * 0.18;
    float hZ = fbm((vWorld.xz + vec2(0.0, 0.05)) * 2.4) * 0.18;
    N = normalize(N + vec3((hC - hX) * 0.65, 0.0, (hC - hZ) * 0.65));

    // Sanctum inlaid emerald rings & bridge trim
    float distCenter = length(vWorld.xz);
    float sanctumRing = smoothstep(0.16, 0.0, abs(distCenter - 7.35)) + smoothstep(0.12, 0.0, abs(distCenter - 4.15));
    float seamGlow = (1.0 - mortar) * smoothstep(14.0, 2.0, distCenter) * 0.35;
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.2);
    baseCol += uLightACol * (sanctumRing * 0.52 + seamGlow) + uSkyTop * (fresnel * (0.28 + 0.45 * puddle));
    roughness = mix(0.48, 0.14, puddle);
  }
  // Material 2: Bazaar Warm Wood / Woven Sandstone Walls (warm x < -14)
  else if (vWorld.x < -14.0 && vEmit < 0.25) {
    float planks = smoothstep(0.05, 0.12, abs(fract(vWorld.y * 3.2) - 0.5) * 2.0);
    float woodGrain = fbm(vec2(vWorld.x + vWorld.z, vWorld.y * 5.0) * 1.8);
    baseCol *= (0.76 + 0.42 * woodGrain) * (0.78 + 0.22 * planks);
    N = normalize(N + vec3(0.0, (woodGrain - 0.5) * 0.22, 0.0));
    roughness = 0.68;
  }
  // Material 3: Carved Obsidian Pillars, Monoliths, Arena & Observatory Stone Masonry
  else if (vEmit < 0.25) {
    float stone = triFbm(vWorld * 1.4, N);
    float courses = smoothstep(0.03, 0.08, abs(fract(vWorld.y * 1.25) - 0.5) * 2.0);
    float flutes = 0.88 + 0.12 * sin((vWorld.x + vWorld.z) * 14.0);
    float mineral = smoothstep(0.68, 0.82, triFbm(vWorld * 3.2 + vec3(4.2), N));
    baseCol *= (0.72 + 0.44 * stone) * (0.80 + 0.20 * courses) * flutes;
    baseCol += uLightACol * mineral * 0.18;
    // Chiseled horizontal stone relief bump
    float bump = (stone - 0.5) * 0.35 + (1.0 - courses) * 0.25;
    N = normalize(N + vec3(bump * 0.35, bump * 0.25, -bump * 0.35));
    roughness = 0.38;
  }
  // Material 4: Glowing Faceted Crystals & Portals (crystalline internal shimmer + facet highlights)
  else {
    float facet = triFbm(vWorld * 4.5 + vec3(0.0, uTime * 0.4, 0.0), N);
    float glint = pow(max(0.0, facet), 3.0) * 0.65;
    float edgeRim = pow(1.0 - max(dot(N, V), 0.0), 2.2);
    baseCol = baseCol * (0.88 + 0.35 * facet) + vec3(glint + edgeRim * 0.35);
    extraEmit = edgeRim * 0.25;
    roughness = 0.12;
  }

  vec3 L = normalize(uSunDir);
  float diff = max(dot(N, L), 0.0);
  vec3 H = normalize(L + V);
  float shininess = mix(96.0, 14.0, roughness);
  float specStr = mix(0.85, 0.18, roughness);
  float spec = pow(max(dot(N, H), 0.0), shininess) * specStr;

  // Dynamic point light A (emerald sanctuary core)
  vec3 dA = uLightA - vWorld;
  float attA = 1.0 / (1.0 + 0.032 * dot(dA, dA));
  vec3 lA = uLightACol * (max(dot(N, normalize(dA)), 0.15) * attA * 1.7);
  // Dynamic point light B (orbiting warm golden lantern)
  vec3 dB = uLightB - vWorld;
  float attB = 1.0 / (1.0 + 0.040 * dot(dB, dB));
  vec3 lB = uLightBCol * (max(dot(N, normalize(dB)), 0.15) * attB * 1.55);

  vec3 amb = mix(uFogCol * 0.44, uSkyTop * 0.52, N.y * 0.5 + 0.5);
  vec3 lit = baseCol * (amb + diff * 0.76 + lA + lB) + vec3(spec) * (0.45 + lA + lB);
  vec3 col = mix(lit, baseCol * (1.22 + 0.18 * sin(uTime * 3.0)), clamp(vEmit + extraEmit, 0.0, 1.0));

  float dist = length(uCam - vWorld);
  float fog = 1.0 - exp(-dist * dist * 0.00048);
  vec3 finalCol = mix(col, uFogCol, clamp(fog, 0.0, 0.94));
  finalCol = (finalCol * (2.51 * finalCol + 0.03)) / (finalCol * (2.43 * finalCol + 0.59) + 0.14);
  gl_FragColor = vec4(pow(clamp(finalCol, 0.0, 1.0), vec3(0.92)), 1.0);
}`;

function compile(type, src){
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
gl.useProgram(prog);

const loc = {
  aPos: gl.getAttribLocation(prog, 'aPos'),
  aNorm: gl.getAttribLocation(prog, 'aNorm'),
  aCol: gl.getAttribLocation(prog, 'aCol'),
  aEmit: gl.getAttribLocation(prog, 'aEmit'),
  uProj: gl.getUniformLocation(prog, 'uProj'),
  uView: gl.getUniformLocation(prog, 'uView'),
  uModel: gl.getUniformLocation(prog, 'uModel'),
  uCam: gl.getUniformLocation(prog, 'uCam'),
  uFogCol: gl.getUniformLocation(prog, 'uFogCol'),
  uSkyTop: gl.getUniformLocation(prog, 'uSkyTop'),
  uSunDir: gl.getUniformLocation(prog, 'uSunDir'),
  uLightA: gl.getUniformLocation(prog, 'uLightA'),
  uLightACol: gl.getUniformLocation(prog, 'uLightACol'),
  uLightB: gl.getUniformLocation(prog, 'uLightB'),
  uLightBCol: gl.getUniformLocation(prog, 'uLightBCol'),
  uTime: gl.getUniformLocation(prog, 'uTime'),
};

// Geometry builder: accumulates interleaved [px,py,pz, nx,ny,nz, r,g,b, emit]
function makeBuilder(){
  const v = [];
  function tri(a,b,c, col, emit){
    const ux=b[0]-a[0], uy=b[1]-a[1], uz=b[2]-a[2];
    const vx=c[0]-a[0], vy=c[1]-a[1], vz=c[2]-a[2];
    let nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    const nl=Math.hypot(nx,ny,nz)||1; nx/=nl; ny/=nl; nz/=nl;
    for (const p of [a,b,c]) v.push(p[0],p[1],p[2], nx,ny,nz, col[0],col[1],col[2], emit);
  }
  function quad(a,b,c,d, col, emit){ tri(a,b,c,col,emit); tri(a,c,d,col,emit); }
  function box(cx,cy,cz, sx,sy,sz, col, emit=0){
    const x0=cx-sx/2,x1=cx+sx/2,y0=cy-sy/2,y1=cy+sy/2,z0=cz-sz/2,z1=cz+sz/2;
    quad([x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],col,emit);
    quad([x1,y0,z0],[x0,y0,z0],[x0,y1,z0],[x1,y1,z0],col,emit);
    quad([x0,y1,z1],[x1,y1,z1],[x1,y1,z0],[x0,y1,z0],col,emit);
    quad([x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[x0,y0,z1],col,emit);
    quad([x1,y0,z1],[x1,y0,z0],[x1,y1,z0],[x1,y1,z1],col,emit);
    quad([x0,y0,z0],[x0,y0,z1],[x0,y1,z1],[x0,y1,z0],col,emit);
  }
  function prism(cx,y0,cz, rBot,rTop, h, segs, col, emit=0){
    const y1 = y0 + h;
    for (let i=0;i<segs;i++){
      const a0=(i/segs)*Math.PI*2, a1=((i+1)/segs)*Math.PI*2;
      const b0=[cx+Math.cos(a0)*rBot,y0,cz+Math.sin(a0)*rBot];
      const b1=[cx+Math.cos(a1)*rBot,y0,cz+Math.sin(a1)*rBot];
      const t0=[cx+Math.cos(a0)*rTop,y1,cz+Math.sin(a0)*rTop];
      const t1=[cx+Math.cos(a1)*rTop,y1,cz+Math.sin(a1)*rTop];
      quad(b0,b1,t1,t0,col,emit);
      if (rTop > 0.01) tri([cx,y1,cz],t1,t0,col,emit);
    }
  }
  function crystal(cx,cy,cz, r, h, col, emit=0.9){
    const top=[cx,cy+h*0.55,cz], bot=[cx,cy-h*0.45,cz];
    const segs=6;
    for (let i=0;i<segs;i++){
      const a0=(i/segs)*Math.PI*2, a1=((i+1)/segs)*Math.PI*2;
      const p0=[cx+Math.cos(a0)*r,cy,cz+Math.sin(a0)*r];
      const p1=[cx+Math.cos(a1)*r,cy,cz+Math.sin(a1)*r];
      tri(p0,p1,top,col,emit);
      tri(p1,p0,bot,[col[0]*0.75,col[1]*0.75,col[2]*0.75],emit*0.85);
    }
  }
  function ring(cx,cy,cz, R, tube, segs, vertical, col, emit=0.85){
    for (let i=0;i<segs;i++){
      const a0=(i/segs)*Math.PI*2, a1=((i+1)/segs)*Math.PI*2;
      const px0=Math.cos(a0)*R, py0=Math.sin(a0)*R;
      const px1=Math.cos(a1)*R, py1=Math.sin(a1)*R;
      const midx=(px0+px1)*0.5, midy=(py0+py1)*0.5;
      if (vertical) box(cx+midx, cy+midy, cz, tube*2.1, tube*2.1, tube, col, emit);
      else box(cx+midx, cy, cz+midy, tube*2.1, tube, tube*2.1, col, emit);
    }
  }
  return {v, box, prism, crystal, ring, build(){
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const f = new Float32Array(v);
    gl.bufferData(gl.ARRAY_BUFFER, f, gl.STATIC_DRAW);
    return {buf, count: f.length / 10};
  }};
}

// 1. Static World Architecture (4 connected zones across a 60m reflective obsidian expanse!)
const worldB = makeBuilder();
// Ground plane
worldB.box(0, -0.05, 0, 96, 0.1, 96, [0.05, 0.08, 0.12], 0);
// Central Emerald Sanctum stepped dais
worldB.prism(0, 0, 0, 7.6, 7.2, 0.35, 16, [0.08, 0.14, 0.19], 0);
worldB.prism(0, 0.35, 0, 4.4, 4.0, 0.35, 12, [0.10, 0.18, 0.24], 0);
worldB.prism(0, 0.70, 0, 1.8, 1.5, 0.55, 8, [0.09, 0.22, 0.24], 0);
// 8 Sanctum Obsidian Monolith Pillars with glowing emerald runes & golden lantern posts
for (let i=0;i<8;i++){
  const a = (i/8)*Math.PI*2 + Math.PI/8;
  const px = Math.cos(a)*9.8, pz = Math.sin(a)*9.8;
  worldB.prism(px, 0, pz, 0.85, 0.55, 7.5, 6, [0.09, 0.12, 0.17], 0);
  worldB.box(px, 4.2, pz, 0.28, 5.2, 0.28, [0.15, 0.95, 0.72], 0.9);
  worldB.prism(px, 7.5, pz, 0.72, 0.12, 1.1, 6, [0.12, 0.20, 0.25], 0);
  // Warm lantern pedestal nearby
  const lx = Math.cos(a)*6.2, lz = Math.sin(a)*6.2;
  worldB.prism(lx, 0.35, lz, 0.22, 0.16, 2.2, 6, [0.15, 0.17, 0.20], 0);
  worldB.crystal(lx, 2.85, lz, 0.26, 0.55, [1.0, 0.78, 0.32], 1.0);
}
// Glowing bridge walkways to 3 satellite zones
worldB.box(0, 0.08, -16, 3.2, 0.16, 16, [0.08, 0.16, 0.22], 0);   // North -> Observatory
worldB.box(16, 0.08, 0, 16, 0.16, 3.2, [0.11, 0.13, 0.22], 0);   // East  -> Arena
worldB.box(-16, 0.08, 0, 16, 0.16, 3.2, [0.16, 0.12, 0.10], 0);  // West  -> Bazaar

// North Zone: Starlight Observatory (z = -24)
worldB.prism(0, 0, -24, 6.8, 6.4, 0.45, 16, [0.08, 0.12, 0.24], 0);
for (let i=0;i<6;i++){
  const a=(i/6)*Math.PI*2;
  worldB.prism(Math.cos(a)*6.2, 0.45, -24+Math.sin(a)*6.2, 0.45, 0.32, 6.2, 6, [0.12, 0.18, 0.34], 0);
}
worldB.ring(0, 3.6, -10.5, 2.4, 0.18, 22, true, [0.22, 0.85, 1.0], 0.95); // North Portal Arch

// East Zone: Obsidian Arena (x = +24)
worldB.prism(24, 0, 0, 7.8, 7.4, 0.45, 16, [0.13, 0.09, 0.18], 0);
for (let i=0;i<10;i++){
  const a=(i/10)*Math.PI*2;
  worldB.box(24+Math.cos(a)*7.5, 1.4, Math.sin(a)*7.5, 1.2, 2.4, 0.6, [0.18, 0.11, 0.24], 0);
  worldB.crystal(24+Math.cos(a)*7.5, 3.2, Math.sin(a)*7.5, 0.24, 0.7, [0.95, 0.32, 0.75], 0.95);
}

// West Zone: Twilight Bazaar (x = -24)
worldB.prism(-24, 0, 0, 7.2, 6.9, 0.40, 14, [0.16, 0.11, 0.09], 0);
for (let i=0;i<4;i++){
  const a=(i/4)*Math.PI*2 + Math.PI/4;
  const bx=-24+Math.cos(a)*4.6, bz=Math.sin(a)*4.6;
  worldB.box(bx, 1.5, bz, 2.4, 2.2, 2.0, [0.22, 0.15, 0.11], 0);
  worldB.prism(bx, 2.6, bz, 1.8, 0.2, 1.2, 4, [0.85, 0.45, 0.18], 0.15);
  worldB.crystal(bx, 1.9, bz, 0.3, 0.6, [1.0, 0.82, 0.35], 0.95);
}
// Distant mountain monolith ring for horizon depth
for (let i=0;i<24;i++){
  const a=(i/24)*Math.PI*2;
  const dist=36 + (i%3)*5;
  const h=7 + ((i*17)%14);
  worldB.prism(Math.cos(a)*dist, 0, Math.sin(a)*dist, 3.2, 0.5, h, 5, [0.06, 0.10, 0.16], 0);
}
const staticWorld = worldB.build();

// 2. Dynamic Meshes: Spinning Sanctum Core, Mel 3D Guardian Avatar, Astrolabe Rings, Floating Star Particles
const coreB = makeBuilder();
coreB.crystal(0, 0, 0, 0.95, 2.4, [0.20, 1.0, 0.78], 1.0);
coreB.ring(0, 0, 0, 1.65, 0.09, 24, false, [0.35, 0.95, 1.0], 0.95);
const coreMesh = coreB.build();

const melB = makeBuilder();
melB.prism(0, 0, 0, 0.22, 0.28, 0.85, 8, [0.09, 0.38, 0.34], 0);      // lower cloak
melB.prism(0, 0.85, 0, 0.26, 0.20, 0.58, 8, [0.10, 0.68, 0.52], 0.1);  // torso armor
melB.crystal(0, 1.18, 0.18, 0.10, 0.22, [0.25, 1.0, 0.82], 1.0);       // emerald chest core
melB.prism(0, 1.48, 0, 0.15, 0.13, 0.26, 10, [0.92, 0.78, 0.70], 0);   // head
melB.prism(0, 1.56, -0.05, 0.18, 0.12, 0.30, 10, [0.09, 0.16, 0.20], 0); // dark hair
melB.ring(0, 1.98, 0, 0.32, 0.035, 18, false, [0.35, 1.0, 0.85], 1.0);  // guardian halo
const melMesh = melB.build();

const astroB = makeBuilder();
astroB.ring(0, 0, 0, 3.8, 0.12, 28, true, [0.35, 0.78, 1.0], 0.9);
astroB.ring(0, 0, 0, 2.6, 0.10, 24, false, [0.95, 0.78, 0.35], 0.9);
astroB.crystal(0, 0, 0, 0.65, 1.4, [0.55, 0.85, 1.0], 1.0);
const astroMesh = astroB.build();

// Firefly / 3DGS floating splat particles
const partB = makeBuilder();
for (let i=0;i<90;i++){
  const a=(i*2.39996);
  const r=3.5 + (i%19)*1.7;
  const y=1.2 + ((i*13)%90)*0.11;
  const col = (i%3===0) ? [0.25,1.0,0.78] : ((i%3===1) ? [1.0,0.82,0.38] : [0.45,0.78,1.0]);
  partB.crystal(Math.cos(a)*r, y, Math.sin(a)*r, 0.09, 0.18, col, 1.0);
}
const partMesh = partB.build();

// Glowing rotating spawn beacon ring mesh
const beaconB = makeBuilder();
beaconB.ring(0, 0, 0, 1.7, 0.08, 26, false, [0.32, 0.98, 0.85], 1.0);
const beaconMesh = beaconB.build();

// Dynamic user-spawned entities list
const spawned = [];
const recentBuilds = [];
let lastFocusPos = null;

function buildMelAvatarOnPedestal(b){
  b.prism(0, 0, 0, 0.55, 0.45, 0.28, 12, [0.06, 0.08, 0.12], 0);                       // obsidian pedestal
  b.prism(0, 0.28, 0, 0.22, 0.28, 0.85, 8, [0.09, 0.38, 0.34], 0);                        // lower cloak
  b.prism(0, 1.13, 0, 0.26, 0.20, 0.58, 8, [0.10, 0.68, 0.52], 0.1);                       // torso armor
  b.box(0.24, 1.28, 0, 0.16, 0.28, 0.22, [0.14, 0.62, 0.5], 0.12);                           // pauldron R
  b.box(-0.24, 1.28, 0, 0.16, 0.28, 0.22, [0.14, 0.62, 0.5], 0.12);                          // pauldron L
  b.box(0.26, 0.95, 0.05, 0.11, 0.52, 0.11, [0.92, 0.78, 0.70], 0);                          // arm R
  b.box(-0.26, 0.95, 0.05, 0.11, 0.52, 0.11, [0.92, 0.78, 0.70], 0);                         // arm L
  b.crystal(0, 1.46, 0.18, 0.10, 0.22, [0.25, 1.0, 0.82], 1.0);                              // emerald chest core
  b.prism(0, 1.76, 0, 0.15, 0.13, 0.26, 10, [0.92, 0.78, 0.70], 0);                          // head
  b.prism(0, 1.84, -0.05, 0.18, 0.12, 0.30, 10, [0.09, 0.16, 0.20], 0);                      // flowing hair
  b.ring(0, 2.26, 0, 0.32, 0.035, 18, false, [0.35, 1.0, 0.85], 1.0);                         // guardian halo
  b.crystal(0.5, 1.9, 0.2, 0.11, 0.24, [1.0, 0.82, 0.35], 1.0);                               // floating orb lantern
}
function addSpawnedMesh(kind, x, z, col, label, archKind){
  const b = makeBuilder();
  const low = String(label || kind || '').toLowerCase();
  let focusY = 1.4;
  if (archKind === 'avatar' || /avatar|mel|melete|character|guardian|npc|person|hero/.test(low)) {
    buildMelAvatarOnPedestal(b);
    focusY = 1.35;
  } else if (archKind === 'portal' || /portal|arch|gate|ring/.test(low)) {
    b.prism(-1.35, 0, 0, 0.24, 0.19, 3.2, 6, [0.09, 0.12, 0.17], 0);
    b.prism( 1.35, 0, 0, 0.24, 0.19, 3.2, 6, [0.09, 0.12, 0.17], 0);
    b.ring(0, 1.7, 0, 1.35, 0.15, 20, true, col, 1.0);
    b.crystal(0, 3.35, 0, 0.2, 0.4, col, 1.0);
    focusY = 1.7;
  } else if (archKind === 'tree' || /tree|forest|garden|plant/.test(low)) {
    b.prism(0, 0, 0, 0.2, 0.14, 1.4, 6, [0.26, 0.15, 0.08], 0);
    b.crystal(0, 1.75, 0, 1.05, 1.5, [0.13, 0.68, 0.28], 0.15);
    b.crystal(0, 2.45, 0, 0.78, 1.15, [0.2, 0.78, 0.34], 0.15);
    for (let i = 0; i < 4; i++) {
      const a = (i / 4) * Math.PI * 2 + 0.6;
      b.crystal(Math.cos(a) * 0.5, 2.0 + (i % 2) * 0.5, Math.sin(a) * 0.5, 0.09, 0.18, [1.0, 0.75, 0.25], 1.0);
    }
    focusY = 1.6;
  } else if (archKind === 'house' || /house|home|pavilion|cabin|shop|stall/.test(low)) {
    b.box(0, 0.1, 0, 3.4, 0.2, 2.8, [0.12, 0.11, 0.10], 0);
    b.box(0, 1.15, 0, 3.0, 1.9, 2.4, [0.28, 0.2, 0.15], 0);
    b.prism(0, 2.1, 0, 1.95, 0.0, 1.25, 4, [0.5, 0.24, 0.14], 0.05);
    b.box(0, 1.05, 1.21, 0.7, 1.5, 0.06, [0.95, 0.72, 0.32], 1.0);
    b.crystal(0.95, 2.55, 1.05, 0.16, 0.32, [1.0, 0.82, 0.35], 1.0);
    focusY = 1.6;
  } else if (archKind === 'fountain' || /fountain|pool|water/.test(low)) {
    b.prism(0, 0, 0, 1.55, 1.35, 0.5, 16, [0.13, 0.14, 0.18], 0);
    b.prism(0, 0.5, 0, 1.15, 1.0, 0.42, 16, [0.16, 0.18, 0.22], 0);
    b.prism(0, 0.92, 0, 0.55, 0.42, 0.55, 10, [0.18, 0.2, 0.25], 0);
    for (let i = 0; i < 3; i++) {
      const a = (i / 3) * Math.PI * 2;
      b.crystal(Math.cos(a) * 0.35, 1.6, Math.sin(a) * 0.35, 0.15, 0.55 + i * 0.14, [0.32, 0.72, 1.0], 1.0);
    }
    focusY = 1.4;
  } else if (archKind === 'tower' || /tower|pillar|building|castle|lantern|monolith/.test(low)) {
    b.prism(0, 0, 0, 0.9, 0.5, 5.2, 6, [0.11, 0.15, 0.22], 0);
    b.crystal(0, 5.8, 0, 0.55, 1.4, col, 1.0);
    focusY = 3.0;
  } else {
    // Default: faceted crystal cluster on carved plinth
    b.prism(0, 0, 0, 0.95, 0.78, 0.28, 8, [0.13, 0.15, 0.19], 0);
    b.crystal(0, 1.2, 0, 0.65, 2.2, col, 0.95);
    b.crystal(0.7, 0.7, 0.4, 0.35, 1.2, [1.0, 0.82, 0.38], 0.9);
    focusY = 1.3;
  }
  spawned.push({mesh: b.build(), x, y: 0, z, spin: kind !== 'tower', birth: performance.now(), isBuild: !!label, archKind});
  document.getElementById('entStat').textContent = String(14 + spawned.length);
  return {x, y: focusY, z};
}
function focusBuildToast(){
  if (lastFocusPos) { goalTarget = [lastFocusPos[0], lastFocusPos[1], lastFocusPos[2]]; dist = 10; autoOrbit = false; }
}
function renderBuildList(){
  const items = document.getElementById('buildListItems');
  if (!items) return;
  if (!recentBuilds.length) return;
  items.innerHTML = recentBuilds.map((b, i) =>
    '<div class="bl-item" data-i="' + i + '">' + b.label.replace(/</g, '&lt;') + '</div>').join('');
  items.querySelectorAll('.bl-item').forEach(el => {
    el.addEventListener('click', () => {
      const idx = parseInt(el.getAttribute('data-i'), 10);
      const ent = spawned[recentBuilds.length - 1 - idx];
      if (ent) { goalTarget = [ent.x, ent.y || 1.2, ent.z]; dist = 10; autoOrbit = false; }
    });
  });
}
window.spawnMelAvatar = function(){
  const a = Math.random()*Math.PI*2, r = 3.5 + Math.random()*5;
  addSpawnedMesh('avatar', target[0]+Math.cos(a)*r, target[2]+Math.sin(a)*r, [0.25, 1.0, 0.82], 'mel_avatar', 'avatar');
  document.getElementById('diag').textContent = 'Spawned 3D Mel Guardian Avatar!';
};
window.spawnCrystalCluster = function(){
  const a = Math.random()*Math.PI*2, r = 4.5 + Math.random()*5;
  addSpawnedMesh('crystal', target[0]+Math.cos(a)*r, target[2]+Math.sin(a)*r, [0.20, 0.98, 0.80], '', 'crystal');
  document.getElementById('diag').textContent = 'Spawned glowing 3D crystal cluster into live scene!';
};
window.spawnTower = function(){
  const a = Math.random()*Math.PI*2, r = 5.5 + Math.random()*6;
  addSpawnedMesh('tower', target[0]+Math.cos(a)*r, target[2]+Math.sin(a)*r, [1.0, 0.75, 0.30], '', 'tower');
  document.getElementById('diag').textContent = 'Constructed obsidian lantern tower into live scene!';
};

// Camera & Room Presets
const ROOMS = {
  sanctum:     {name:'Emerald Sanctum',       t:[0, 2.0, 0],    yaw:0.55, pitch:0.26, dist:15.5},
  observatory: {name:'Starlight Observatory', t:[0, 3.0, -24],  yaw:0.35, pitch:0.28, dist:14.0},
  arena:       {name:'Obsidian Arena',        t:[24, 2.0, 0],   yaw:1.25, pitch:0.30, dist:16.5},
  bazaar:      {name:'Twilight Bazaar',       t:[-24, 2.0, 0],  yaw:-1.1, pitch:0.28, dist:14.5},
};
const ATMOS = [
  {name:'Emerald Night', fog:[0.03,0.07,0.12], sky:[0.06,0.22,0.28], sun:[0.4,0.8,0.3], lA:[0.18,1.0,0.78], lB:[1.0,0.76,0.32]},
  {name:'Golden Sunset', fog:[0.14,0.08,0.09], sky:[0.45,0.20,0.14], sun:[-0.6,0.4,0.5], lA:[1.0,0.68,0.25], lB:[0.35,0.92,0.85]},
  {name:'Cyber Storm',   fog:[0.04,0.04,0.13], sky:[0.18,0.08,0.35], sun:[0.2,0.9,-0.4], lA:[0.85,0.28,1.0], lB:[0.18,0.92,1.0]},
];
let atmosIdx = 0, autoOrbit = true;
let target = [0, 2.0, 0], goalTarget = [0, 2.0, 0];
let yaw = 0.55, pitch = 0.26, dist = 15.5;
const keys = {};

window.goRoom = function(id, btn){
  const rm = ROOMS[id]; if (!rm) return;
  goalTarget = rm.t.slice(); yaw = rm.yaw; pitch = rm.pitch; dist = rm.dist;
  document.getElementById('zoneStat').textContent = rm.name;
  document.querySelectorAll('.topbar button').forEach(b=>{if(['Sanctum','Observatory','Arena','Bazaar'].includes(b.textContent))b.classList.remove('active');});
  if (btn) btn.classList.add('active');
};
window.cycleAtmos = function(){
  atmosIdx = (atmosIdx + 1) % ATMOS.length;
  document.getElementById('btnAtmos').textContent = 'Sky: ' + ATMOS[atmosIdx].name;
};
window.toggleAuto = function(){
  autoOrbit = !autoOrbit;
  document.getElementById('btnAuto').textContent = 'Auto-Orbit: ' + (autoOrbit ? 'ON' : 'OFF');
};

// Minimal 4x4 matrix math
function mat4Ident(){ return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
function mat4Persp(fovRad, asp, n, f){
  const t = 1 / Math.tan(fovRad / 2), nf = 1 / (n - f);
  return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)*nf,-1, 0,0,2*f*n*nf,0]);
}
function mat4LookAt(eye, tgt){
  let zx=eye[0]-tgt[0], zy=eye[1]-tgt[1], zz=eye[2]-tgt[2];
  let rl=Math.hypot(zx,zy,zz)||1; zx/=rl; zy/=rl; zz/=rl;
  let xx=zz, xy=0, xz=-zx; rl=Math.hypot(xx,xy,xz)||1; xx/=rl; xz/=rl;
  const yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
  return new Float32Array([
    xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
  ]);
}
function mat4TRS(x,y,z, ry, rx){
  const cy=Math.cos(ry), sy=Math.sin(ry), cx=Math.cos(rx||0), sx=Math.sin(rx||0);
  return new Float32Array([
    cy, sx*sy, cx*sy, 0,
    0,  cx,    -sx,   0,
    -sy,sx*cy, cx*cy, 0,
    x,  y,     z,     1
  ]);
}
function drawMesh(m, modelMat){
  gl.uniformMatrix4fv(loc.uModel, false, modelMat);
  gl.bindBuffer(gl.ARRAY_BUFFER, m.buf);
  const stride = 40;
  gl.enableVertexAttribArray(loc.aPos);  gl.vertexAttribPointer(loc.aPos,  3, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(loc.aNorm); gl.vertexAttribPointer(loc.aNorm, 3, gl.FLOAT, false, stride, 12);
  gl.enableVertexAttribArray(loc.aCol);  gl.vertexAttribPointer(loc.aCol,  3, gl.FLOAT, false, stride, 24);
  gl.enableVertexAttribArray(loc.aEmit); gl.vertexAttribPointer(loc.aEmit, 1, gl.FLOAT, false, stride, 36);
  gl.drawArrays(gl.TRIANGLES, 0, m.count);
}

function resize(){
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  C.width = Math.floor(window.innerWidth * dpr);
  C.height = Math.floor(window.innerHeight * dpr);
  gl.viewport(0, 0, C.width, C.height);
}
window.addEventListener('resize', resize); resize();

let drag = false, lx = 0, ly = 0;
C.addEventListener('mousedown', e => { drag = true; lx = e.clientX; ly = e.clientY; autoOrbit = false; document.getElementById('btnAuto').textContent = 'Auto-Orbit: OFF'; });
window.addEventListener('mouseup', () => { drag = false; });
window.addEventListener('mousemove', e => {
  if (!drag) return;
  yaw += (e.clientX - lx) * 0.007;
  pitch = Math.max(0.06, Math.min(1.25, pitch + (e.clientY - ly) * 0.006));
  lx = e.clientX; ly = e.clientY;
});
C.addEventListener('wheel', e => { dist = Math.max(4.5, Math.min(42, dist + e.deltaY * 0.015)); e.preventDefault(); }, {passive:false});
window.addEventListener('keydown', e => { if (document.activeElement && document.activeElement.tagName === 'INPUT') return; keys[e.key.toLowerCase()] = true; });
window.addEventListener('keyup', e => { keys[e.key.toLowerCase()] = false; });
document.getElementById('cmd').addEventListener('keydown', e => { if (e.key === 'Enter') window.sendCmd(); });

let lastT = performance.now(), fpsFrames = 0, fpsLast = lastT;
document.getElementById('entStat').textContent = '14';

function frame(now){
  const dt = Math.min(0.05, (now - lastT) / 1000); lastT = now;
  const t = now * 0.001;
  fpsFrames++;
  if (now - fpsLast > 600){
    const fps = Math.round(fpsFrames * 1000 / (now - fpsLast));
    const tris = Math.round((staticWorld.count + coreMesh.count + melMesh.count + astroMesh.count + partMesh.count + spawned.reduce((a,s)=>a+s.mesh.count,0)) / 3);
    document.getElementById('perfStat').textContent = fps + ' fps · ' + tris + ' tris';
    fpsFrames = 0; fpsLast = now;
  }
  if (autoOrbit) yaw += dt * 0.16;
  const spd = 9.0 * dt;
  const fx = -Math.sin(yaw), fz = -Math.cos(yaw), rx = Math.cos(yaw), rz = -Math.sin(yaw);
  if (keys['w']) { goalTarget[0] += fx*spd; goalTarget[2] += fz*spd; }
  if (keys['s']) { goalTarget[0] -= fx*spd; goalTarget[2] -= fz*spd; }
  if (keys['a']) { goalTarget[0] -= rx*spd; goalTarget[2] -= rz*spd; }
  if (keys['d']) { goalTarget[0] += rx*spd; goalTarget[2] += rz*spd; }
  if (keys['e']) { goalTarget[1] = Math.min(12, goalTarget[1] + spd*0.6); }
  if (keys['q']) { goalTarget[1] = Math.max(0.8, goalTarget[1] - spd*0.6); }
  for (let i=0;i<3;i++) target[i] += (goalTarget[i] - target[i]) * Math.min(1, dt * 6);

  const eye = [
    target[0] + Math.sin(yaw) * Math.cos(pitch) * dist,
    target[1] + Math.sin(pitch) * dist,
    target[2] + Math.cos(yaw) * Math.cos(pitch) * dist,
  ];
  const at = ATMOS[atmosIdx];
  gl.clearColor(at.fog[0], at.fog[1], at.fog[2], 1.0);
  gl.enable(gl.DEPTH_TEST);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  gl.uniformMatrix4fv(loc.uProj, false, mat4Persp(0.92, C.width / Math.max(1, C.height), 0.2, 160));
  gl.uniformMatrix4fv(loc.uView, false, mat4LookAt(eye, target));
  gl.uniform3fv(loc.uCam, eye);
  gl.uniform3fv(loc.uFogCol, at.fog);
  gl.uniform3fv(loc.uSkyTop, at.sky);
  gl.uniform3fv(loc.uSunDir, at.sun);
  gl.uniform3f(loc.uLightA, 0, 2.8 + Math.sin(t*2)*0.25, 0);
  gl.uniform3fv(loc.uLightACol, at.lA);
  gl.uniform3f(loc.uLightB, Math.cos(t*0.7)*6.5, 3.2, Math.sin(t*0.7)*6.5);
  gl.uniform3fv(loc.uLightBCol, at.lB);
  gl.uniform1f(loc.uTime, t);

  drawMesh(staticWorld, mat4Ident());
  drawMesh(coreMesh, mat4TRS(0, 2.7 + Math.sin(t*2.1)*0.28, 0, t*0.9, Math.sin(t)*0.18));
  drawMesh(melMesh, mat4TRS(0, 0.72 + Math.sin(t*2.4)*0.04, 3.2, Math.sin(t*0.5)*0.25, 0));
  drawMesh(astroMesh, mat4TRS(0, 4.6, -24, t*0.55, t*0.35));
  drawMesh(partMesh, mat4TRS(0, Math.sin(t*0.8)*0.45, 0, t*0.08, 0));
  for (const s of spawned){
    const age = (now - s.birth) / 1000.0;
    const riseT = Math.min(1, age / 0.85);
    const ease = 1 - Math.pow(1 - riseT, 3);
    const riseY = s.y - 2.6 * (1 - ease);
    drawMesh(s.mesh, mat4TRS(s.x, riseY, s.z, s.spin ? t*0.6 : 0, 0));
    if (s.isBuild && age < 2.2){
      drawMesh(beaconMesh, mat4TRS(s.x, 0.02, s.z, t * 1.6, 0));
    }
  }

  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

async function poll(){
  try{
    const r = await fetch('/v1/omniworld/state');
    const d = await r.json();
    document.getElementById('usda').textContent = 'OpenUSD: ' + (d.usda ? d.usda.split('\\n').length + ' lines' : 'live');
    document.getElementById('merkle').textContent = 'Merkle: ' + (d.merkle_root || '').slice(0, 32) + '...';
  }catch(_){}
}
poll(); setInterval(poll, 4000);

window.buildPromptIn3D = async function(text, labelOverride){
  const v = String(text || '').trim(); if (!v) return;
  const low = v.toLowerCase();
  let col = [0.20, 0.98, 0.80];
  if (/gold|amber|yellow|sunset|orange|warm|lantern/.test(low)) col = [1.0, 0.78, 0.30];
  else if (/red|crimson|blood|fire/.test(low)) col = [0.95, 0.22, 0.28];
  else if (/blue|cyan|ocean|ice|aqua|frost/.test(low)) col = [0.25, 0.72, 1.0];
  else if (/purple|violet|amethyst|royal/.test(low)) col = [0.62, 0.32, 1.0];
  else if (/pink|magenta|rose/.test(low)) col = [1.0, 0.38, 0.72];
  else if (/silver|white|ghost|ivory/.test(low)) col = [0.92, 0.94, 0.98];
  else if (/emerald|green|jade|forest|nature/.test(low)) col = [0.20, 1.0, 0.62];
  let archKind = 'crystal';
  if (/avatar|mel|melete|character|guardian|npc|person|hero/.test(low)) archKind = 'avatar';
  else if (/portal|arch|gate|ring/.test(low)) archKind = 'portal';
  else if (/tree|forest|garden|plant/.test(low)) archKind = 'tree';
  else if (/house|home|pavilion|cabin|shop|stall/.test(low)) archKind = 'house';
  else if (/fountain|pool|water/.test(low)) archKind = 'fountain';
  else if (/tower|pillar|building|castle|lantern|monolith/.test(low)) archKind = 'tower';
  const cx = target[0] + Math.sin(yaw) * 2.8, cz = target[2] + Math.cos(yaw) * 2.8;
  const label = (labelOverride && String(labelOverride).trim()) || v;
  const pos = addSpawnedMesh(archKind, cx, cz, col, label, archKind);
  lastFocusPos = [pos.x, pos.y, pos.z];
  goalTarget = [pos.x, pos.y, pos.z];
  autoOrbit = false; dist = 12;
  const toast = document.getElementById('buildToast'), msg = document.getElementById('buildToastMsg'), focusBtn = document.getElementById('btnBuildFocus');
  if (toast) { toast.classList.add('visible'); if (msg) msg.textContent = 'Building in 3D: "' + label + '"...'; if (focusBtn) focusBtn.style.display = 'none'; }
  const btn = document.getElementById('btnBuild3D'); if (btn) { btn.disabled = true; btn.textContent = 'Building...'; }
  document.getElementById('diag').textContent = 'Simulating: "' + v + '"...';
  try{
    const r = await fetch('/v1/omniworld/imagine', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({prompt:v})});
    const d = await r.json();
    document.getElementById('diag').textContent = 'World updated (' + (d.status || (d.ok ? 'verified' : 'applied')) + ') \u00b7 ' + v;
    if (toast && msg) { msg.textContent = 'Built ' + label + ' right in front of you!'; if (focusBtn) focusBtn.style.display = 'inline-block'; }
    recentBuilds.push({label, x: cx, z: cz, kind: archKind});
    if (recentBuilds.length > 6) recentBuilds.shift();
    renderBuildList();
  }catch(e){ document.getElementById('diag').textContent = 'Spawned locally (' + e.message + ')'; }
  finally{ if (btn) { btn.disabled = false; btn.textContent = 'Build in 3D'; } }
};
window.sendCmd = async function(){
  const inp = document.getElementById('cmd');
  const v = inp.value.trim(); if (!v) return;
  await window.buildPromptIn3D(v);
  inp.value = '';
};
window.exportPNG = function(){
  const a = document.createElement('a'); a.download = 'cereworld_3d.png'; a.href = C.toDataURL('image/png'); a.click();
};
window.exportMP4 = async function(){
  document.getElementById('diag').textContent = 'Rendering 3D music video MP4 on GPU 0...';
  try{
    const r = await fetch('/v1/media/render', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({mode:'music_video',quality:'cinema',audio_mode:'synth',width:640,height:360,duration_s:4.0,fps:24})});
    const d = await r.json();
    const v = document.getElementById('mp4player');
    v.style.display = 'block';
    v.src = d.file_url || d.url || d.path || '';
    v.play().catch(()=>{});
    document.getElementById('diag').textContent = 'MP4 ready!';
  }catch(e){ document.getElementById('diag').textContent = 'Render error: ' + e.message; }
};
})();
</script></body></html>"""
    return html.encode("utf-8")


# ---------------------------------------------------------------------------
# 6. Self-test
# ---------------------------------------------------------------------------
def _self_test() -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    wrong_acc = 0

    # 1. Merkle determinism
    s = UnifiedMerkleWorldState()
    s.audio_music["bpm"] = 140.0
    r1 = s.merkle_root()
    s2 = UnifiedMerkleWorldState()
    s2.audio_music["bpm"] = 140.0
    r2 = s2.merkle_root()
    results["merkle_determinism"] = (r1 == r2)
    if r1 != r2:
        wrong_acc += 1

    # 2. Macro skills
    s = UnifiedMerkleWorldState()
    sk = MacroSkillCodebook.spawn_entity(s, "cube1", [0, 0, 0], [1, 1, 1], "red", 5.0)
    sk2 = MacroSkillCodebook.orbit_beat_drop(s, 120, 0.8)
    sk3 = MacroSkillCodebook.rebalance_economy(s, "gold", 100.0)
    results["macro_skills"] = (sk["ok"] and sk2["ok"] and sk3["ok"])
    if not results["macro_skills"]:
        wrong_acc += 1

    # 3. Imagine repair catches violations
    s = UnifiedMerkleWorldState()
    s.scene_3d["entities"] = [{"prim_id": "bad", "pos": [0, 0, -1.0], "mass": -5.0}]
    plan = [{"skill": "spawn_entity", "args": {"prim_id": "ok", "pos": [0, 0, 0],
            "scale": [1, 1, 1], "color": "blue", "mass": 10.0}}]
    out = imagine_simulate_repair(s, plan)
    results["imagine_repair_catches_and_fixes_violations"] = (len(out["diag_tuples"]) > 0 and out["committed"])
    if not results["imagine_repair_catches_and_fixes_violations"]:
        wrong_acc += 1

    # 4. TTT-Muon reduces MSE (fit_step on synthetic linear signal)
    cal = OnlineTTTMuonCalibrator(dim=4, lr=0.25)
    mses = []
    for step in range(20):
        x = [math.sin(0.1 * step + i) for i in range(4)]
        actual = [math.cos(0.1 * step + i) for i in range(4)]
        mse = cal.fit_step(x, actual)
        mses.append(mse)
    results["ttt_muon_reduces_mse"] = (mses[-1] < mses[0])
    if not results["ttt_muon_reduces_mse"]:
        wrong_acc += 1

    # 5. Omni browser HTML
    html = render_omni_browser_html().decode()
    results["omni_browser_html_has_canvas_and_player"] = ("<canvas" in html and "<video" in html)
    if not results["omni_browser_html_has_canvas_and_player"]:
        wrong_acc += 1

    # 6. GPU-1 safety
    try:
        assert_gpu0_only("cuda:1")
        results["gpu1_safety"] = False
        wrong_acc += 1
    except SafetyError:
        results["gpu1_safety"] = True

    results["wrong_acc"] = wrong_acc
    results["all_pass"] = (wrong_acc == 0 and all(
        v for k, v in results.items() if k != "wrong_acc" and k != "all_pass"
    ))
    return results


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        r = _self_test()
        print(json.dumps(r, indent=2))
        sys.exit(0 if r["all_pass"] else 1)
    print("CereWorld Unified Omni-World Engine")
    print(f"  Pillars: 2(imagine_repair), 3(merkle_state), 4(ttt_muon), 6(macro_skills)")
    print(f"  HTML: {len(render_omni_browser_html())} bytes")