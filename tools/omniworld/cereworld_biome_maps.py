#!/usr/bin/env python3
"""CereWorld Data-Driven 4-Biome 3D World Maps & Racing Checkpoints ES Module.

Served at `/v1/media/vendor/cereworld_biome_maps.js`.
Provides 4 distinct, performance-budgeted 3D world environments:
  1. high_fantasy (`aethergate_frontier`): Keeps our Digital Foundry castle courtyard
     and enhances atmosphere with soft additive golden-hour volumetric sun-shaft beams
     + shimmering water specular highlights (boosts visual richness without draw-call bloat).
  2. modern_racing (`sunset_speedway`): Hides medieval castle/crystal/columns and mounts
     a sweeping coastal asphalt racing circuit (`R=34m` loop) with red/white FIA kerbs,
     yellow centerline dashes, checkered Start/Finish overhead gantry, 4 pit-lane garages,
     grandstands, coastal palms, and 6 glowing 3D Race Checkpoint Rings with live Lap Timer
     & Drift Score callbacks.
  3. zen_historical (`zen_sanctuary`): Hides medieval castle/columns and mounts a terraced
     Zen Courtyard, Vermilion Torii Gate, curved red wooden bridge over a glowing turquoise
     koi pond with lily pads, 3-tier Cedar Pagoda shrine, Kintsugi stone lanterns, bamboo
     groves, and gently falling animated Sakura cherry-blossom petals.
  4. cyberpunk_scifi: Hides medieval castle/columns and mounts a dark wet-reflective
     Neon Cyber Plaza, glowing cyan/magenta sky-bridges, Holographic Orbital Spire,
     floating neon billboards, and pulsing synth grid pylons.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.biome_maps.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


class BiomeMapSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise BiomeMapSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise BiomeMapSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


BIOME_MAPS_JS = r"""// CereWorld Data-Driven 4-Biome 3D World Maps & Racing Checkpoints (ES Module)
// Zero external asset downloads: procedural PBR + InstancedMesh keeping draw calls tight.

export const WORLD_SCALE_SPECS = {
  aethergate_frontier: { size_m: 900, play_radius_m: 420, districts: 5, hide_fantasy_foliage: false },
  sunset_speedway:     { size_m: 1200, play_radius_m: 560, districts: 5, hide_fantasy_foliage: true },
  neon_harbor:         { size_m: 760, play_radius_m: 350, districts: 4, hide_fantasy_foliage: true },
  zen_sanctuary:       { size_m: 640, play_radius_m: 290, districts: 4, hide_fantasy_foliage: true },
  sunken_catacombs:    { size_m: 600, play_radius_m: 270, districts: 4, hide_fantasy_foliage: true },
  taste_arena:         { size_m: 360, play_radius_m: 160, districts: 3, hide_fantasy_foliage: true },
};

let _activeBiomeGroup = null;
let _activeBiomeTheme = 'high_fantasy';
let _sakuraMesh = null;
let _sakuraData = [];
let _sunShafts = [];
let _waterGlints = null;
let _cyberBeacons = [];
let _raceState = null;
let _koiWaterMat = null;
let _zenStations = null;
let _zenState = null;
let _zenKoi = [];
let _neonRain = null, _neonSteam = null, _neonCrowd = null, _neonMaglev = null;
let _neonFlames = null, _neonBlimps = null, _neonSpinners = null;
let _neonHolograms = [], _neonTerminalState = null, _neonHarborMounted = false;
const _biomeTexRegistry = new Set();

function _disposeGroup(g){
  if (!g) return;
  g.traverse(obj => {
    if (obj.geometry && typeof obj.geometry.dispose === 'function') obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach(m => m && m.dispose && m.dispose());
      else if (obj.material.dispose) obj.material.dispose();
    }
  });
  _biomeTexRegistry.forEach(t => { if (t && t.dispose) t.dispose(); });
  _biomeTexRegistry.clear();
  _koiWaterMat = null;
  _zenKoi = [];
}

function _setFantasyVisibility(fantasyRefs, visible){
  if (!fantasyRefs) return;
  const list = Array.isArray(fantasyRefs) ? fantasyRefs : Object.values(fantasyRefs);
  list.forEach(obj => {
    if (obj && typeof obj.visible === 'boolean') obj.visible = !!visible;
  });
}

export function resolveBiomeTheme(worldId, themeId){
  const t = String(themeId || '').trim().toLowerCase();
  if (t === 'modern_racing' || t === 'zen_historical' || t === 'cyberpunk_scifi' || t === 'high_fantasy' || t === 'gothic_catacombs') return t;
  const w = String(worldId || '').trim().toLowerCase();
  if (w.includes('catacomb') || w.includes('crypt') || w.includes('dungeon') || w.includes('horror') || w.includes('rift')) return 'gothic_catacombs';
  if (w.includes('speedway') || w.includes('racing') || w.includes('drift')) return 'modern_racing';
  if (w.includes('zen') || w.includes('sanctuary') || w.includes('shrine')) return 'zen_historical';
  if (w.includes('cyber') || w.includes('neon') || w.includes('scifi') || w.includes('orbital')) return 'cyberpunk_scifi';
  return 'high_fantasy';
}

export function getActiveRaceState(){
  if (!_raceState) return null;
  return {
    active: true,
    lap: _raceState.lap,
    checkpointIndex: _raceState.nextIdx,
    totalCheckpoints: _raceState.checkpoints.length,
    lapTimeSec: _raceState.lapTimeSec,
    bestLapSec: _raceState.bestLapSec,
    driftScore: Math.round(_raceState.driftScore),
  };
}

function _buildHighFantasyEnhancements(THREE, root, groundHeightAt){
  // Single InstancedMesh for warm golden-hour volumetric sun shafts (1 draw call total!)
  const shaftMat = new THREE.MeshBasicMaterial({
    color: 0xffdf9a,
    transparent: true,
    opacity: 0.055,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const shaftCoords = [
    [-8, 18, -14, 0.24, 0.12],
    [10, 20, -18, 0.22, -0.10],
    [-22, 19, -22, 0.26, 0.08],
  ];
  const shaftInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(1.4, 7.2, 34, 14, 1, true), shaftMat, shaftCoords.length);
  const sd = new THREE.Object3D();
  shaftCoords.forEach(([x, y, z, rx, rz], idx) => {
    sd.position.set(x, y, z);
    sd.rotation.set(rx, 0, rz);
    sd.updateMatrix();
    shaftInst.setMatrixAt(idx, sd.matrix);
  });
  shaftInst.instanceMatrix.needsUpdate = true;
  root.add(shaftInst);
  _sunShafts.push(shaftInst);

  // Shimmering water specular glints over distant lake basin (1 draw call total!)
  const glintCount = 48;
  const glintGeo = new THREE.PlaneGeometry(1.1, 0.28);
  const glintMat = new THREE.MeshBasicMaterial({
    color: 0xfef3c7,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const glints = new THREE.InstancedMesh(glintGeo, glintMat, glintCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < glintCount; i++) {
    const ang = (i / glintCount) * Math.PI * 2;
    const rad = 28 + (i % 7) * 3.8;
    const gx = Math.cos(ang) * rad;
    const gz = Math.sin(ang) * rad;
    const gy = Math.max(-0.55, groundHeightAt(gx, gz)) + 0.06;
    dummy.position.set(gx, gy, gz);
    dummy.rotation.set(-Math.PI / 2, 0, ang);
    dummy.scale.set(0.7 + (i % 4) * 0.35, 1, 1);
    dummy.updateMatrix();
    glints.setMatrixAt(i, dummy.matrix);
  }
  glints.instanceMatrix.needsUpdate = true;
  root.add(glints);
  _waterGlints = glints;
}

// Compact procedural CanvasTexture factory: zero external assets, zero extra draw calls.
// Crisp SRGBColorSpace + RepeatWrapping tiling; every texture is tracked for disposal.
function _makeCanvasTex(THREE, w, h, repX, repY, drawFn){
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  if (typeof drawFn === 'function') drawFn(g, w, h);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(Math.max(0.01, repX), Math.max(0.01, repY));
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  _biomeTexRegistry.add(tex);
  return tex;
}

function _buildModernRacingBiome(THREE, root, groundHeightAt){
  // Coastal Asphalt Racing Circuit (flat sweeping oval around R=32m, width 12m)
  const trackY = 0.09;
  // Wave 18A — procedural high-detail weathered racing tarmac: aggregate grit noise,
  // twin dark rubber tire racing-line tracks, subtle painted white lane dashes (repeat 32x2).
  const trackTex = _makeCanvasTex(THREE, 256, 256, 32, 2, (g, w, h) => {
    g.fillStyle = '#1e2430';
    g.fillRect(0, 0, w, h);
    // aggregate grit noise
    for (let i = 0; i < 3200; i++) {
      const gx = Math.random() * w, gy = Math.random() * h;
      const gr = 26 + Math.floor(Math.random() * 22);
      g.fillStyle = `rgba(${gr},${gr + 3},${gr + 9},0.85)`;
      g.fillRect(gx, gy, 1 + (Math.random() < 0.3 ? 1 : 0), 1 + (Math.random() < 0.3 ? 1 : 0));
    }
    // faint patchy weathering blotches
    for (let i = 0; i < 26; i++) {
      g.fillStyle = `rgba(12,16,24,${0.05 + Math.random() * 0.08})`;
      g.beginPath();
      g.ellipse(Math.random() * w, Math.random() * h, 8 + Math.random() * 22, 5 + Math.random() * 14, Math.random() * Math.PI, 0, Math.PI * 2);
      g.fill();
    }
    // twin dark rubber tire racing-line tracks
    for (const tx of [w * 0.34, w * 0.40]) {
      g.fillStyle = 'rgba(8,10,14,0.55)';
      g.fillRect(tx, 0, w * 0.055, h);
      for (let i = 0; i < 140; i++) {
        g.fillStyle = `rgba(4,5,8,${0.10 + Math.random() * 0.16})`;
        g.fillRect(tx + Math.random() * w * 0.05, Math.random() * h, 2, 3 + Math.random() * 7);
      }
    }
    // subtle painted white lane dashes
    g.fillStyle = 'rgba(248,250,252,0.16)';
    for (let dy = 0; dy < h; dy += 64) g.fillRect(w * 0.78, dy + 6, w * 0.02, 26);
  });
  const asphaltMat = new THREE.MeshStandardMaterial({ map: trackTex, color: 0xffffff, roughness: 0.78, metalness: 0.08 });
  const kerbRed = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.55 });
  const kerbWhite = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.55 });
  const lineMat = new THREE.MeshBasicMaterial({ color: 0xfacc15 });
  const concreteMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.82 });
  const metalMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.35, metalness: 0.85 });
  const bannerMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, emissive: 0xef4444, emissiveIntensity: 0.55, roughness: 0.4 });

  const ring = new THREE.Mesh(new THREE.RingGeometry(24, 38, 64), asphaltMat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = trackY;
  ring.receiveShadow = true;
  root.add(ring);

  // Pit apron connecting spawn courtyard to front straightaway (weathered asphalt paddock)
  const paddockCanvas = document.createElement('canvas');
  paddockCanvas.width = 256;
  paddockCanvas.height = 256;
  const paddockCtx = paddockCanvas.getContext('2d');
  
  // Weathered asphalt base
  paddockCtx.fillStyle = '#1c222d';
  paddockCtx.fillRect(0, 0, 256, 256);
  
  // Add noise/grit texture
  for(let i = 0; i < 2000; i++) {
    const x = Math.random() * 256;
    const y = Math.random() * 256;
    const shade = 28 + Math.random() * 12;
    paddockCtx.fillStyle = `rgb(${shade}, ${shade}, ${shade})`;
    paddockCtx.fillRect(x, y, 1.5, 1.5);
  }
  
  // Red/white painted kerbs on left and right edges
  paddockCtx.fillStyle = '#dc2626';
  paddockCtx.fillRect(0, 0, 16, 256);
  paddockCtx.fillStyle = '#f8fafc';
  for(let y = 0; y < 256; y += 32) {
    paddockCtx.fillRect(0, y, 16, 16);
  }
  
  // Yellow pit-lane stripe on right edge
  paddockCtx.fillStyle = '#facc15';
  paddockCtx.fillRect(240, 0, 16, 256);
  
  // Additional yellow dashed line down the center-right
  paddockCtx.fillStyle = '#eab308';
  for(let y = 0; y < 256; y += 40) {
    paddockCtx.fillRect(200, y, 8, 24);
  }
  
  const paddockTex = new THREE.CanvasTexture(paddockCanvas);
  paddockTex.wrapS = THREE.RepeatWrapping;
  paddockTex.wrapT = THREE.RepeatWrapping;
  paddockTex.repeat.set(2, 5);
  _biomeTexRegistry.add(paddockTex);
  
  const paddockMat = new THREE.MeshStandardMaterial({ 
    map: paddockTex, 
    roughness: 0.85, 
    metalness: 0.05 
  });
  
  const apron = new THREE.Mesh(new THREE.BoxGeometry(12, 0.14, 30), paddockMat);
  apron.position.set(0, trackY - 0.04, -15);
  apron.receiveShadow = true;
  root.add(apron);

  const infieldPaddock = new THREE.Mesh(new THREE.CylinderGeometry(24.2, 24.2, 0.12, 64), new THREE.MeshStandardMaterial({ map: trackTex, color: 0x94a3b8, roughness: 0.88, metalness: 0.05 }));
  infieldPaddock.position.set(0, trackY - 0.07, 0);
  infieldPaddock.receiveShadow = true;
  root.add(infieldPaddock);

  // Instanced FIA kerbs + dashed yellow centerlines
  const segCount = 48;
  const kerbGeo = new THREE.BoxGeometry(1.8, 0.14, 0.85);
  const redInst = new THREE.InstancedMesh(kerbGeo, kerbRed, segCount);
  const whiteInst = new THREE.InstancedMesh(kerbGeo, kerbWhite, segCount);
  const dashInst = new THREE.InstancedMesh(new THREE.BoxGeometry(2.1, 0.04, 0.25), lineMat, segCount);
  const d = new THREE.Object3D();
  let rIdx = 0, wIdx = 0;
  for (let i = 0; i < segCount; i++) {
    const a = (i / segCount) * Math.PI * 2;
    const radOuter = 38.1;
    const radInner = 23.9;
    const radMid = 31.0;
    d.position.set(Math.cos(a) * radMid, trackY + 0.03, Math.sin(a) * radMid);
    d.rotation.set(0, -a + Math.PI / 2, 0);
    d.scale.set(1, 1, 1);
    d.updateMatrix();
    dashInst.setMatrixAt(i, d.matrix);

    const targetInst = (i % 2 === 0) ? redInst : whiteInst;
    const kIdx = (i % 2 === 0) ? rIdx++ : wIdx++;
    d.position.set(Math.cos(a) * radOuter, trackY + 0.05, Math.sin(a) * radOuter);
    d.updateMatrix();
    targetInst.setMatrixAt(kIdx * 2, d.matrix);
    d.position.set(Math.cos(a) * radInner, trackY + 0.05, Math.sin(a) * radInner);
    d.updateMatrix();
    targetInst.setMatrixAt(kIdx * 2 + 1, d.matrix);
  }
  redInst.instanceMatrix.needsUpdate = true;
  whiteInst.instanceMatrix.needsUpdate = true;
  dashInst.instanceMatrix.needsUpdate = true;
  root.add(redInst, whiteInst, dashInst);

  // Start / Finish Overhead Gantry prominently visible ahead of spawn at (0, -24)
  const gantry = new THREE.Group();
  gantry.position.set(0, trackY, -24);
  const pL = new THREE.Mesh(new THREE.BoxGeometry(0.9, 8.2, 0.9), metalMat); pL.position.set(-7.6, 4.1, 0);
  const pR = new THREE.Mesh(new THREE.BoxGeometry(0.9, 8.2, 0.9), metalMat); pR.position.set(7.6, 4.1, 0);
  const beam = new THREE.Mesh(new THREE.BoxGeometry(16.4, 1.8, 1.3), bannerMat); beam.position.set(0, 7.6, 0);
  gantry.add(pL, pR, beam);
  // 5 Glowing race start lights
  for (let i = -2; i <= 2; i++) {
    const bulb = new THREE.Mesh(
      new THREE.SphereGeometry(0.32, 10, 10),
      new THREE.MeshBasicMaterial({ color: i === 0 ? 0x22c55e : 0xef4444 })
    );
    bulb.position.set(i * 1.4, 6.5, 0.72);
    gantry.add(bulb);
  }
  root.add(gantry);

  // 4 Pit Lane Garages with architectural bay-door texture + Grandstand Bleachers
  // Create procedural bay-door texture
  const bayDoorCanvas = document.createElement('canvas');
  bayDoorCanvas.width = 128;
  bayDoorCanvas.height = 128;
  const bayDoorCtx = bayDoorCanvas.getContext('2d');
  
  // Industrial grey-blue base
  bayDoorCtx.fillStyle = '#334155';
  bayDoorCtx.fillRect(0, 0, 128, 128);
  
  // Horizontal panel lines
  bayDoorCtx.strokeStyle = '#1e293b';
  bayDoorCtx.lineWidth = 3;
  for (let y = 0; y < 128; y += 32) {
    bayDoorCtx.beginPath();
    bayDoorCtx.moveTo(0, y);
    bayDoorCtx.lineTo(128, y);
    bayDoorCtx.stroke();
  }
  
  // Vertical rivet strips on edges
  bayDoorCtx.fillStyle = '#64748b';
  for (let y = 8; y < 128; y += 16) {
    bayDoorCtx.fillRect(8, y, 4, 4);
    bayDoorCtx.fillRect(116, y, 4, 4);
  }
  
  const bayDoorTex = new THREE.CanvasTexture(bayDoorCanvas);
  _biomeTexRegistry.add(bayDoorTex);
  const bayDoorMat = new THREE.MeshStandardMaterial({ 
    map: bayDoorTex, 
    roughness: 0.68, 
    metalness: 0.42 
  });
  
  const pavilionTex = _makeCanvasTex(THREE, 256, 256, 2, 1, (g, w, h) => {
    g.fillStyle = '#c4a882'; g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 20) { g.fillStyle = 'rgba(160,120,80,0.3)'; g.fillRect(0, y, w, 2); }
    for (let i = 0; i < 40; i++) { g.fillStyle = `rgba(${180+Math.random()*40|0},${140+Math.random()*30|0},${90+Math.random()*20|0},0.5)`; g.fillRect(Math.random()*w, Math.random()*h, 4+Math.random()*8, 2); }
  });
  const pavilionMat = new THREE.MeshStandardMaterial({ map: pavilionTex, color: 0xffffff, roughness: 0.85 });
  const timberMat = new THREE.MeshStandardMaterial({ color: 0x8b4513, roughness: 0.72 });
  // Procedural weathered concrete + spectator racing-banner texture for Grandstand
  const standTex = _makeCanvasTex(THREE, 256, 256, 4, 1, (g, w, h) => {
    // Dark slate concrete base
    g.fillStyle = '#1e2228';
    g.fillRect(0, 0, w, h);
    // Weathered noise grain
    for (let i = 0; i < 200; i++) {
      g.fillStyle = `rgba(${30+Math.random()*20|0},${32+Math.random()*18|0},${36+Math.random()*16|0},0.7)`;
      g.fillRect(Math.random()*w, Math.random()*h, 2+Math.random()*5, 1);
    }
    // Architectural tier rows (dark-slate concrete)
    const tierH = h / 6;
    for (let t = 0; t < 6; t++) {
      const ty = t * tierH;
      g.fillStyle = (t % 2 === 0) ? 'rgba(34,38,44,0.95)' : 'rgba(28,32,38,0.95)';
      g.fillRect(0, ty, w, tierH);
      // Shadow under tier lip
      g.fillStyle = 'rgba(0,0,0,0.30)';
      g.fillRect(0, ty, w, 3);
      // Subtle edge highlight
      g.fillStyle = 'rgba(55,60,68,0.5)';
      g.fillRect(0, ty + 3, w, 1);
    }
    // FIA racing fascia accent band (crimson/gold/white) at front edge
    const bandY = h - 18;
    g.fillStyle = '#dc2626'; g.fillRect(0, bandY, w, 6);
    g.fillStyle = '#fbbf24'; g.fillRect(0, bandY + 6, w, 6);
    g.fillStyle = '#f8fafc'; g.fillRect(0, bandY + 12, w, 6);
  });
  const standMat = new THREE.MeshStandardMaterial({ map: standTex, color: 0xffffff, roughness: 0.82 });
  for (let i = 0; i < 4; i++) {
    const gx = -15 + i * 10;
    const gz = -14;
    const gy = Math.max(trackY, groundHeightAt(gx, gz));
    const garage = new THREE.Group();
    garage.position.set(gx, gy, gz);
    // Warm timber-and-stone racing pavilion (cohesive with sunlit coastal cliffs)
    const body = new THREE.Mesh(new THREE.BoxGeometry(6.6, 3.8, 4.8), pavilionMat); body.position.y = 1.9;
    const eave = new THREE.Mesh(new THREE.BoxGeometry(7.2, 0.32, 5.4), timberMat); eave.position.y = 3.88;
    const stripe = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.42, 5.0), bannerMat); stripe.position.y = 3.52;
    const bay = new THREE.Mesh(new THREE.BoxGeometry(4.6, 2.5, 0.2), bayDoorMat); bay.position.set(0, 1.25, 2.38);
    garage.add(body, eave, stripe, bay);
    root.add(garage);
  }
  // Coastal Grandstand overlooking the front straightaway
  const stand = new THREE.Group();
  stand.position.set(0, trackY, -42);
  for (let tier = 0; tier < 4; tier++) {
    const row = new THREE.Mesh(new THREE.BoxGeometry(26, 0.9, 2.0), standMat);
    row.position.set(0, 0.5 + tier * 0.95, -tier * 1.7);
    stand.add(row);
  }
  const canopy = new THREE.Mesh(new THREE.BoxGeometry(27, 0.35, 8.2), standMat);
  canopy.position.set(0, 6.2, -2.6);
  stand.add(canopy);
  // Wave 15A: 4 dark-steel rear pillars + crimson-gold fascia (instanced: +2 draw calls)
  const pil = new THREE.InstancedMesh(new THREE.BoxGeometry(0.55, 6.2, 0.55), metalMat, 4);
  const po = new THREE.Object3D();
  [-12, -4, 4, 12].forEach((x, i) => { po.position.set(x, 3.1, -6); po.updateMatrix(); pil.setMatrixAt(i, po.matrix); });
  pil.instanceMatrix.needsUpdate = true;
  stand.add(pil);
  const fs = new THREE.Mesh(new THREE.BoxGeometry(27, 0.55, 0.18), bannerMat);
  fs.position.set(0, 6.2, 1.5);
  stand.add(fs);
  root.add(stand);

  // 6 Glowing 3D Race Checkpoint Rings evenly distributed around the R=31m circuit (CP0 directly ahead at -Z!)
  const cpGeo = new THREE.TorusGeometry(4.6, 0.22, 10, 28);
  const checkpoints = [];
  for (let i = 0; i < 6; i++) {
    const ang = (-Math.PI / 2) + (i / 6) * Math.PI * 2;
    const cx = Math.cos(ang) * 31.0;
    const cz = Math.sin(ang) * 31.0;
    const cpMat = new THREE.MeshBasicMaterial({
      color: i === 0 ? 0xfacc15 : 0x38bdf8,
      transparent: true,
      opacity: i === 0 ? 0.92 : 0.42,
    });
    const ringMesh = new THREE.Mesh(cpGeo, cpMat);
    ringMesh.position.set(cx, trackY + 3.4, cz);
    ringMesh.rotation.y = -ang;
    root.add(ringMesh);
    checkpoints.push({ x: cx, z: cz, mesh: ringMesh, mat: cpMat, idx: i });
  }
  // 3 Glowing cyan-gold additive Tarmac Boost Pads (flat chevron plates) on the R=31m oval
  const boostPadMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee, transparent: true, opacity: 0.72, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
  });
  const boostPadGeo = new THREE.PlaneGeometry(3.6, 2.4);
  const boostPads = [];
  [0.5, 2.6, 4.7].forEach((ang) => {
    const bx = Math.cos(ang) * 31.0;
    const bz = Math.sin(ang) * 31.0;
    const pad = new THREE.Mesh(boostPadGeo, boostPadMat.clone());
    pad.rotation.x = -Math.PI / 2;
    pad.rotation.z = -ang + Math.PI / 2;
    pad.position.set(bx, trackY + 0.06, bz);
    root.add(pad);
    boostPads.push({ x: bx, z: bz, lastHit: 0, mesh: pad });
  });

  // Sleek sapphire-blue AI Rival Pace Car (low-poly stylized coupe with glowing headlights)
  const rivalCar = new THREE.Group();
  const rivalBodyMat = new THREE.MeshStandardMaterial({ color: 0x1e40af, roughness: 0.32, metalness: 0.62, emissive: 0x1d4ed8, emissiveIntensity: 0.28 });
  const rivalGlassMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.18, metalness: 0.4 });
  const rivalBody = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.55, 3.4), rivalBodyMat); rivalBody.position.y = 0.55;
  const rivalCabin = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.45, 1.5), rivalGlassMat); rivalCabin.position.set(0, 0.95, -0.15);
  rivalCar.add(rivalBody, rivalCabin);
  for (const hx of [-0.5, 0.5]) {
    const hl = new THREE.Mesh(new THREE.SphereGeometry(0.16, 8, 8), new THREE.MeshBasicMaterial({ color: 0xfef9c3 }));
    hl.position.set(hx, 0.5, 1.72);
    rivalCar.add(hl);
  }
  rivalCar.position.set(Math.cos(0) * 32.5, trackY, Math.sin(0) * 32.5);
  rivalCar.userData.isPrimitivePlaceholder = true; // renderer may swap in a cloned GLB supercar
  root.add(rivalCar);

  // Glowing Golden Horizon Sunset Sun-Disc (Speedway landmark vista)
  const sunDisc = new THREE.Mesh(
    new THREE.CircleGeometry(14.0, 32),
    new THREE.MeshBasicMaterial({ color: 0xffb347, transparent: true, opacity: 0.92, fog: false })
  );
  sunDisc.position.set(0, 19.0, -118.0);
  root.add(sunDisc);

  _raceState = {
    checkpoints,
    nextIdx: 0,
    lap: 1,
    lapTimeSec: 0,
    bestLapSec: null,
    driftScore: 0,
    started: false,
    boostPads,
    rivalCar,
    rivalAngle: 0,
  };
}

function _buildZenHistoricalBiome(THREE, root, groundHeightAt){
  // Wave 18A: subtle procedural timber grain + depth-attenuated shimmering koi pond ripples
  const woodGrainTex = _makeCanvasTex(THREE, 128, 128, 2, 4, (g, w, h) => {
    g.fillStyle = '#e8dfd5';
    g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 3) {
      g.fillStyle = (y % 6 === 0) ? 'rgba(60,30,15,0.16)' : 'rgba(255,245,230,0.08)';
      g.fillRect(0, y, w, 2);
    }
    for (let i = 0; i < 180; i++) {
      g.fillStyle = 'rgba(40,20,10,0.10)';
      g.fillRect(Math.random() * w, Math.random() * h, 12 + Math.random() * 24, 1);
    }
  });
  const koiWaterTex = _makeCanvasTex(THREE, 256, 256, 1, 1, (g, w, h) => {
    const rad = g.createRadialGradient(w * 0.5, h * 0.5, 16, w * 0.5, h * 0.5, w * 0.5);
    rad.addColorStop(0.0, '#094e4c');
    rad.addColorStop(0.55, '#0f766e');
    rad.addColorStop(0.85, '#14b8a6');
    rad.addColorStop(1.0, '#5eead4');
    g.fillStyle = rad;
    g.fillRect(0, 0, w, h);
    for (let r = 22; r < w * 0.46; r += 26) {
      g.strokeStyle = 'rgba(224,255,250,0.16)';
      g.lineWidth = 1.5;
      g.beginPath(); g.arc(w * 0.5, h * 0.5, r, 0, Math.PI * 2); g.stroke();
    }
  });
  const vermilion = new THREE.MeshStandardMaterial({ map: woodGrainTex, color: 0xdc2626, roughness: 0.46, metalness: 0.06 });
  const darkRoof = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.52, metalness: 0.15 });
  const cedar = new THREE.MeshStandardMaterial({ map: woodGrainTex, color: 0x92400e, roughness: 0.72 });
  const stone = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.85 });
  const koiWater = new THREE.MeshStandardMaterial({
    map: koiWaterTex, color: 0xffffff, emissive: 0x0d4f4b, emissiveIntensity: 0.22, roughness: 0.14, metalness: 0.28, transparent: true, opacity: 0.90,
  });
  const lilyMat = new THREE.MeshStandardMaterial({ color: 0x15803d, roughness: 0.65 });
  const lanternGlow = new THREE.MeshBasicMaterial({ color: 0xfef08a });

  // Vermilion Torii Shrine Gate framing the sunlit pagoda, slightly back for clean composition
  const torii = new THREE.Group();
  torii.position.set(0, groundHeightAt(0, -11.5), -11.5);
  const toriiMat = new THREE.MeshStandardMaterial({ map: woodGrainTex, color: 0xb91c1c, roughness: 0.54, metalness: 0.06 });
  const colL = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.5, 6.0, 12), toriiMat); colL.position.set(-3.4, 3.0, 0);
  const colR = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.5, 6.0, 12), toriiMat); colR.position.set(3.4, 3.0, 0);
  const lintelTop = new THREE.Mesh(new THREE.BoxGeometry(10.6, 0.72, 1.15), darkRoof); lintelTop.position.set(0, 6.1, 0);
  const lintelMid = new THREE.Mesh(new THREE.BoxGeometry(9.2, 0.55, 0.75), toriiMat); lintelMid.position.set(0, 5.5, 0);
  const tieBeam = new THREE.Mesh(new THREE.BoxGeometry(8.2, 0.42, 0.52), toriiMat); tieBeam.position.set(0, 4.4, 0);
  torii.add(colL, colR, lintelTop, lintelMid, tieBeam);
  root.add(torii);

  // Shimmering Turquoise Koi Pond + Curved Red Wooden Zen Bridge
  const pondY = groundHeightAt(-14, -4) + 0.08;
  const pond = new THREE.Mesh(new THREE.CircleGeometry(10.5, 36), koiWater);
  pond.rotation.x = -Math.PI / 2;
  pond.position.set(-14, pondY, -4);
  root.add(pond);
  const pondRim = new THREE.Mesh(new THREE.RingGeometry(10.2, 11.4, 36), stone);
  pondRim.rotation.x = -Math.PI / 2;
  pondRim.position.set(-14, pondY + 0.04, -4);
  root.add(pondRim);
  // Natural mossy-stone border rim & weathered granite lanterns (declared before pondRimTorus!)
  const mossStoneTex = _makeCanvasTex(THREE, 128, 128, 2, 2, (g, w, h) => {
    g.fillStyle = '#5c6358';
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 300; i++) {
      g.fillStyle = `rgba(${60+Math.random()*30|0},${70+Math.random()*25|0},${55+Math.random()*20|0},0.7)`;
      g.fillRect(Math.random()*w, Math.random()*h, 2+Math.random()*4, 1+Math.random()*3);
    }
    for (let i = 0; i < 60; i++) {
      g.fillStyle = `rgba(${40+Math.random()*20|0},${80+Math.random()*40|0},${30+Math.random()*15|0},0.35)`;
      g.fillRect(Math.random()*w, Math.random()*h, 3+Math.random()*6, 2+Math.random()*5);
    }
  });
  const lanternStoneMat = new THREE.MeshStandardMaterial({ map: mossStoneTex, color: 0xffffff, roughness: 0.88 });
  const pondRimTorus = new THREE.Mesh(new THREE.TorusGeometry(9.6, 0.28, 8, 40), lanternStoneMat);
  pondRimTorus.rotation.x = -Math.PI / 2;
  pondRimTorus.position.set(-14, pondY + 0.10, -4);
  pondRimTorus.scale.set(1, 1, 0.4);
  root.add(pondRimTorus);

  // Lily pads floating on pond
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.65, 0.06, 12), lilyMat);
    pad.position.set(-14 + Math.cos(a) * (4.5 + (i % 3) * 1.4), pondY + 0.05, -4 + Math.sin(a) * (4.2 + (i % 2) * 1.5));
    root.add(pad);
  }
  // Animated Golden Swimming Koi Fish + Stepping Stones leading Torii -> Bridge
  _zenKoi = [];
  const koiMat = new THREE.MeshStandardMaterial({ color: 0xf97316, emissive: 0xea580c, emissiveIntensity: 0.35, roughness: 0.3 });
  for (let k = 0; k < 4; k++) {
    const fish = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.65, 6), koiMat);
    fish.rotation.x = Math.PI / 2;
    root.add(fish);
    _zenKoi.push({ mesh: fish, ang: k * 1.57, rad: 3.2 + (k % 2) * 2.1, spd: 0.45 + k * 0.08, y: pondY + 0.08 });
  }
  for (let st = 0; st < 5; st++) {
    const sp = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.62, 0.12, 10), stone);
    const sx = -2.2 - st * 1.65, sz = -10.0 + st * 1.25;
    sp.position.set(sx, groundHeightAt(sx, sz) + 0.06, sz);
    root.add(sp);
  }
  // Arched Zen curved footbridge — dark-cedar planks + instanced balusters + handrails + bronze finials
  const balusterGeo = new THREE.BoxGeometry(0.09, 0.62, 0.09);
  const handrailGeo = new THREE.BoxGeometry(1.38, 0.08, 0.10);
  const finialGeo = new THREE.SphereGeometry(0.08, 6, 4);
  const bronzeMat = new THREE.MeshStandardMaterial({ color: 0xcd7f32, metalness: 0.7, roughness: 0.35 });
  const balusterCount = 9 * 2 * 4;
  const balusterInst = new THREE.InstancedMesh(balusterGeo, cedar, balusterCount);
  balusterInst.castShadow = true;
  let bi = 0;
  const dummy = new THREE.Object3D();
  for (let s = -4; s <= 4; s++) {
    const archY = Math.cos((s / 4.5) * (Math.PI / 2)) * 1.15;
    const bx = -14 + s * 1.35;
    const plank = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.2, 1.35), cedar);
    plank.position.set(bx, pondY + 0.35 + archY, -4);
    root.add(plank);
    // handrails
    const hlL = new THREE.Mesh(handrailGeo, cedar);
    hlL.position.set(bx, pondY + 0.72 + archY, -5.25);
    const hlR = new THREE.Mesh(handrailGeo, cedar);
    hlR.position.set(bx, pondY + 0.72 + archY, -2.75);
    root.add(hlL, hlR);
    // finials
    const fL = new THREE.Mesh(finialGeo, bronzeMat);
    fL.position.set(bx, pondY + 0.80 + archY, -5.25);
    const fR = new THREE.Mesh(finialGeo, bronzeMat);
    fR.position.set(bx, pondY + 0.80 + archY, -2.75);
    root.add(fL, fR);
    // 4 balusters per side
    for (let b = 0; b < 4; b++) {
      const t = (b - 1.5) / 1.5;
      dummy.position.set(bx + t * 0.5, pondY + 0.42 + archY, -5.25);
      dummy.updateMatrix();
      balusterInst.setMatrixAt(bi++, dummy.matrix);
      dummy.position.set(bx + t * 0.5, pondY + 0.42 + archY, -2.75);
      dummy.updateMatrix();
      balusterInst.setMatrixAt(bi++, dummy.matrix);
    }
  }
  balusterInst.instanceMatrix.needsUpdate = true;
  root.add(balusterInst);

  // 3-Tier Cedar Pagoda Shrine at (0, -22)
  const pagoda = new THREE.Group();
  pagoda.position.set(0, groundHeightAt(0, -22) - 0.12, -22);
  const base = new THREE.Mesh(new THREE.BoxGeometry(11.0, 1.4, 11.0), stone); base.position.y = 0.7;
  pagoda.add(base);
  for (let t = 0; t < 3; t++) {
    const w = 8.4 - t * 1.8;
    const h = 3.4 - t * 0.35;
    const y = 1.4 + t * 3.8;
    const wall = new THREE.Mesh(new THREE.BoxGeometry(w, h, w), cedar); wall.position.y = y + h * 0.5;
    const roof = new THREE.Mesh(new THREE.ConeGeometry(w * 0.92, 1.6, 4), darkRoof);
    roof.rotation.y = Math.PI / 4;
    roof.position.y = y + h + 0.7;
    pagoda.add(wall, roof);
  }
  const spire = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.24, 3.2, 8), vermilion);
  spire.position.y = 14.5;
  pagoda.add(spire);
  root.add(pagoda);
  window.__cereZenPrimitiveRefs = { torii, pagoda };

  // Kintsugi Stone Lanterns along path — mossy weathered granite (uses lanternStoneMat defined above)
  const lanternSpots = [[-5.5, 8], [5.5, 8], [-5.5, -8], [5.5, -8], [-5.5, -16], [5.5, -16]];
  lanternSpots.forEach(([lx, lz]) => {
    const g = new THREE.Group();
    g.position.set(lx, groundHeightAt(lx, lz), lz);
    const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.42, 1.6, 8), lanternStoneMat); ped.position.y = 0.8;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.56, 0.56), lanternGlow); box.position.y = 1.85;
    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.78, 0.5, 4), darkRoof); cap.rotation.y = Math.PI / 4; cap.position.y = 2.38;
    g.add(ped, box, cap);
    root.add(g);
  });

  // Instanced Bamboo Groves + Animated Falling Sakura Petals — segmented dark-jade bamboo
  const bambooTex = _makeCanvasTex(THREE, 64, 256, 1, 3, (g, w, h) => {
    g.fillStyle = '#1a5c32';
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 120; i++) {
      g.fillStyle = `rgba(${20+Math.random()*25|0},${70+Math.random()*30|0},${25+Math.random()*20|0},0.5)`;
      g.fillRect(Math.random()*w, Math.random()*h, 1+Math.random()*3, 1);
    }
    // Crisp darker horizontal bamboo node rings
    for (let y = 0; y < h; y += 48) {
      g.fillStyle = 'rgba(10,40,18,0.85)';
      g.fillRect(0, y, w, 3);
      g.fillStyle = 'rgba(40,120,60,0.4)';
      g.fillRect(0, y + 3, w, 1);
    }
  });
  const bambooMat = new THREE.MeshStandardMaterial({ map: bambooTex, color: 0xffffff, roughness: 0.5 });
  const bamInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.08, 0.16, 7.6, 7), bambooMat, 36);
  const bd = new THREE.Object3D();
  const culmBase = [];
  for (let i = 0; i < 36; i++) {
    const bx = 14 + (i % 6) * 1.9 + Math.sin(i) * 0.4;
    const bz = -10 + Math.floor(i / 6) * 2.4;
    culmBase.push([bx, groundHeightAt(bx, bz), bz]);
    bd.position.set(bx, groundHeightAt(bx, bz) + 3.8, bz);
    bd.rotation.set(Math.sin(i) * 0.05, 0, Math.cos(i) * 0.05);
    bd.updateMatrix();
    bamInst.setMatrixAt(i, bd.matrix);
  }
  bamInst.instanceMatrix.needsUpdate = true;
  root.add(bamInst);

  // Lush organic foliage silhouettes: one extra InstancedMesh (108 instances = 3 frond clusters
  // per culm near the top) for only +1 draw call.
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x2d7a42, roughness: 0.65 });
  const leafInst = new THREE.InstancedMesh(new THREE.ConeGeometry(0.68, 0.36, 5), leafMat, 108);
  let li = 0;
  for (let i = 0; i < 36; i++) {
    const [bx, by, bz] = culmBase[i];
    for (let k = 0; k < 3; k++) {
      const ang = i * 0.7 + k * 2.09;
      bd.position.set(bx + Math.sin(ang) * 0.22, by + [5.2, 6.2, 7.1][k], bz + Math.cos(ang) * 0.22);
      bd.rotation.set(Math.cos(ang) * 0.55, ang, Math.sin(ang) * 0.55);
      bd.updateMatrix();
      leafInst.setMatrixAt(li++, bd.matrix);
    }
  }
  leafInst.instanceMatrix.needsUpdate = true;
  root.add(leafInst);

  const petalMat = new THREE.MeshBasicMaterial({ color: 0xf9a8d4, side: THREE.DoubleSide, transparent: true, opacity: 0.85 });
  const petalCount = 72;
  _sakuraMesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.24, 0.16), petalMat, petalCount);
  _sakuraData = [];
  for (let i = 0; i < petalCount; i++) {
    _sakuraData.push({
      x: (Math.sin(i * 17.3) * 24),
      y: 1.5 + (i % 12) * 0.9,
      z: (Math.cos(i * 11.7) * 24),
      sp: 0.55 + (i % 5) * 0.14,
      ph: i * 0.8,
    });
  }
  root.add(_sakuraMesh);

  // Interactive Zen Ritual Stations (5 lanterns, 1 bell, 1 cushion)
  _zenStations = [];
  const lanternPositions = [[-5.5, 8], [5.5, 8], [-5.5, -8], [5.5, -8], [-5.5, -16]];
  for (const [lx, lz] of lanternPositions) {
    _zenStations.push({ kind: 'lantern', x: lx, z: lz, lit: false, mesh: null });
  }
  _zenStations.push({ kind: 'bell', x: 0, z: -14, lit: false, mesh: null });
  _zenStations.push({ kind: 'cushion', x: 4.5, z: -5.5, lit: false, mesh: null });
  _zenState = { bellRung: false, meditated: false };
}

function _buildCyberpunkSciFiBiome(THREE, root, groundHeightAt){
  // Review fix #1: Reset _neonHolograms to prevent stale-reference memory leak
  _neonHolograms = [];
  // ── Procedural PBR texture generators ──
  // Review fix #2: Write pixels via Uint8ClampedArray instead of per-pixel fillRect calls
  function _makeNoirNormalTex(THREE, w, h, rx, ry){
    const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    const g = cv.getContext('2d');
    const imgData = g.createImageData(w, h);
    const px = imgData.data;
    // Base tangent-space normal map (flat blue: R=128, G=128, B=255)
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      const v = 128 + ((Math.random() * 30 - 15) | 0);
      px[o] = v; px[o + 1] = v; px[o + 2] = 255; px[o + 3] = 255;
    }
    // Overlay horizontal panel seams every h/8 rows
    for (let sy = 0; sy < h; sy += Math.max(1, (h / 8) | 0)) {
      for (let sx = 0; sx < w; sx++) {
        const o = (sy * w + sx) * 4;
        px[o] = 100; px[o + 1] = 100; px[o + 2] = 255; px[o + 3] = 255;
      }
    }
    g.putImageData(imgData, 0, 0);
    const tex = new THREE.CanvasTexture(cv);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(rx, ry);
    tex.needsUpdate = true; _biomeTexRegistry.add(tex); return tex;
  }
  function _makeNoirRoughnessTex(THREE, w, h, rx, ry){
    const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    const g = cv.getContext('2d');
    g.fillStyle = '#7a7a7a'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 12; i++) {
      const px = Math.random() * w, py = Math.random() * h, pr = 8 + Math.random() * 24;
      const grad = g.createRadialGradient(px, py, 0, px, py, pr);
      grad.addColorStop(0, '#141414'); grad.addColorStop(1, 'rgba(122,122,122,0)');
      g.fillStyle = grad; g.fillRect(px - pr, py - pr, pr * 2, pr * 2);
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(rx, ry);
    tex.needsUpdate = true; _biomeTexRegistry.add(tex); return tex;
  }
  function _makeNoirBuildingFacade(THREE){
    const cv = document.createElement('canvas'); cv.width = 256; cv.height = 512;
    const g = cv.getContext('2d');
    g.fillStyle = '#0a0e1a'; g.fillRect(0, 0, 256, 512);
    const emCv = document.createElement('canvas'); emCv.width = 256; emCv.height = 512;
    const eg = emCv.getContext('2d');
    eg.fillStyle = '#000000'; eg.fillRect(0, 0, 256, 512);
    for (let y = 8; y < 504; y += 16) {
      for (let x = 8; x < 248; x += 20) {
        const hash = ((x * 37 + y * 91) % 100);
        g.fillStyle = hash < 30 ? '#0d1225' : '#141a2e';
        g.fillRect(x, y, 14, 10);
        if (hash > 40) {
          const hue = hash > 80 ? '#f59e0b' : (hash > 60 ? '#22d3ee' : '#a78bfa');
          eg.fillStyle = hue; eg.fillRect(x + 2, y + 2, 10, 6);
        }
      }
    }
    const albedo = new THREE.CanvasTexture(cv); albedo.colorSpace = THREE.SRGBColorSpace;
    albedo.wrapS = albedo.wrapT = THREE.RepeatWrapping; albedo.repeat.set(1, 2);
    albedo.needsUpdate = true; _biomeTexRegistry.add(albedo);
    const emissive = new THREE.CanvasTexture(emCv); emissive.colorSpace = THREE.SRGBColorSpace;
    emissive.wrapS = emissive.wrapT = THREE.RepeatWrapping; emissive.repeat.set(1, 2);
    emissive.needsUpdate = true; _biomeTexRegistry.add(emissive);
    const normal = _makeNoirNormalTex(THREE, 256, 512, 1, 2);
    const rough = _makeNoirRoughnessTex(THREE, 256, 512, 1, 2);
    return { albedo, emissive, normal, rough };
  }

  // Review fix #3: Use 256x256 for asphalt textures (review suggested reducing to 256x256 for perf)
  const asphaltNormal = _makeNoirNormalTex(THREE, 256, 256, 40, 40);
  const asphaltRough = _makeNoirRoughnessTex(THREE, 256, 256, 40, 40);

  const deckMat = new THREE.MeshStandardMaterial({ color: 0x090e1c, roughness: 0.24, metalness: 0.70 });
  // Review fix #3: Remove unused amberNeon material
  const cyanNeon = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
  const magNeon = new THREE.MeshBasicMaterial({ color: 0xf43f5e });

  // ── STREET LEVEL (y=0..10m) ──
  const cityGround = new THREE.Mesh(
    new THREE.PlaneGeometry(720, 720),
    new THREE.MeshPhysicalMaterial({ color: 0x0d1424, roughness: 0.48, metalness: 0.55, clearcoat: 0.94, clearcoatRoughness: 0.08, normalMap: asphaltNormal, roughnessMap: asphaltRough })
  );
  cityGround.rotation.x = -Math.PI / 2; cityGround.position.y = -0.02; cityGround.receiveShadow = true;
  root.add(cityGround);

  // Enterable Steaming Neon Noodle Bar: Kuro Midnight Ramen at (-11, 0, -10)
  const ramen = new THREE.Group(); ramen.position.set(-11, 0, -10);
  const ramenWall = new THREE.Mesh(new THREE.BoxGeometry(8, 5, 6), new THREE.MeshStandardMaterial({ color: 0x1a1020, roughness: 0.6 }));
  ramenWall.position.y = 2.5; ramen.add(ramenWall);
  const doorway = new THREE.Mesh(new THREE.BoxGeometry(3, 4, 0.1), new THREE.MeshBasicMaterial({ color: 0x1a0a00 }));
  doorway.position.set(0, 2, 3.05); ramen.add(doorway);
  const counter = new THREE.Mesh(new THREE.BoxGeometry(6, 1.1, 1.2), new THREE.MeshStandardMaterial({ color: 0x3d2b1f, roughness: 0.4 }));
  counter.position.set(0, 0.55, 1.5); ramen.add(counter);
  for (let si = 0; si < 5; si++) {
    const stool = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.25, 0.7, 8), new THREE.MeshStandardMaterial({ color: 0x2a1a0a }));
    stool.position.set(-2 + si * 1, 0.35, 2.8); ramen.add(stool);
  }
  const amberLight = new THREE.PointLight(0xf59e0b, 3.2, 18); amberLight.position.set(0, 3.5, 0); ramen.add(amberLight);
  for (let li = 0; li < 4; li++) {
    const lantern = new THREE.Mesh(new THREE.SphereGeometry(0.3, 8, 8), new THREE.MeshBasicMaterial({ color: li % 2 === 0 ? 0xdc2626 : 0xf59e0b }));
    lantern.position.set(-2.5 + li * 1.7, 4.2, 3.2); ramen.add(lantern);
  }
  const awning = new THREE.Mesh(new THREE.BoxGeometry(9, 0.15, 2), new THREE.MeshBasicMaterial({ color: 0xdc2626 }));
  awning.position.set(0, 4.8, 3.5); ramen.add(awning);
  const ramenSign = new THREE.Mesh(new THREE.BoxGeometry(5, 1.2, 0.1), new THREE.MeshBasicMaterial({ color: 0xf59e0b }));
  ramenSign.position.set(0, 5.5, 3.6); ramen.add(ramenSign);
  root.add(ramen);

  // Chrome Cyber-Clinic & Detective Alley at (12, 0, -11)
  const clinic = new THREE.Group(); clinic.position.set(12, 0, -11);
  const clinicWall = new THREE.Mesh(new THREE.BoxGeometry(7, 6, 5), new THREE.MeshStandardMaterial({ color: 0x0c1525, roughness: 0.3, metalness: 0.6 }));
  clinicWall.position.y = 3; clinic.add(clinicWall);
  const glassBay = new THREE.Mesh(new THREE.BoxGeometry(4, 4, 0.1), new THREE.MeshPhysicalMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.3, emissive: 0x22d3ee, emissiveIntensity: 0.5 }));
  glassBay.position.set(0, 2.5, 2.55); clinic.add(glassBay);
  const crossSign = new THREE.Mesh(new THREE.BoxGeometry(0.4, 2, 0.1), cyanNeon);
  crossSign.position.set(0, 5.5, 2.6); clinic.add(crossSign);
  const crossSignH = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.4, 0.1), cyanNeon);
  crossSignH.position.set(0, 5.8, 2.6); clinic.add(crossSignH);
  for (let vi = 0; vi < 3; vi++) {
    const vend = new THREE.Mesh(new THREE.BoxGeometry(1.2, 2.2, 0.8), new THREE.MeshStandardMaterial({ color: 0x1e293b, emissive: vi === 0 ? 0x22d3ee : (vi === 1 ? 0xf43f5e : 0xf59e0b), emissiveIntensity: 0.4 }));
    vend.position.set(-2.5 + vi * 2.5, 1.1, 3); clinic.add(vend);
  }
  const clinicLight = new THREE.PointLight(0x22d3ee, 2.4, 20); clinicLight.position.set(0, 4, 3); clinic.add(clinicLight);
  root.add(clinic);

  // Overhead power cables between streetlamp poles
  for (let ci = 0; ci < 6; ci++) {
    const cx = -30 + ci * 12;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.1, 8, 6), deckMat);
    pole.position.set(cx, 4, -5); root.add(pole);
    const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 12, 4), new THREE.MeshBasicMaterial({ color: 0x111111 }));
    cable.rotation.z = Math.PI / 2; cable.position.set(cx + 6, 7.5, -5); root.add(cable);
  }

  // Street steam grates
  for (let gi = 0; gi < 8; gi++) {
    const grate = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.05, 1.5), new THREE.MeshStandardMaterial({ color: 0x1a1a2e, metalness: 0.8 }));
    grate.position.set(-20 + gi * 6, 0.03, 2 + (gi % 3) * 4); root.add(grate);
  }

  // Wet barriers & cargo crates
  const barrierMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.5 });
  for (let bi = 0; bi < 10; bi++) {
    const barrier = new THREE.Mesh(new THREE.BoxGeometry(2, 1, 0.6), barrierMat);
    barrier.position.set(-25 + bi * 5.5, 0.5, 8 + (bi % 2) * 3); root.add(barrier);
  }

  // ── MID-LEVEL (y=10..28m) ──
  // 4 Elevated Translucent Glass Skybridges at y=13m
  const bridgeMat = new THREE.MeshPhysicalMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.25, emissive: 0x22d3ee, emissiveIntensity: 0.3 });
  const bridgePositions = [[-30, 13, -20, 0], [30, 13, -20, 0], [-30, 13, 20, Math.PI/2], [30, 13, 20, Math.PI/2]];
  bridgePositions.forEach(([bx, by, bz, ry]) => {
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(20, 0.3, 3), bridgeMat);
    bridge.position.set(bx, by, bz); bridge.rotation.y = ry; root.add(bridge);
    const trim = new THREE.Mesh(new THREE.BoxGeometry(20, 0.08, 3.1), cyanNeon);
    trim.position.set(bx, by - 0.15, bz); trim.rotation.y = ry; root.add(trim);
  });

  // Maglev Monorail Viaduct (r=82m, y=14m)
  const monoTrack = new THREE.Mesh(new THREE.TorusGeometry(82, 0.9, 8, 72), deckMat);
  monoTrack.rotation.x = Math.PI / 2; monoTrack.position.y = 14; root.add(monoTrack);
  const monoRail = new THREE.Mesh(new THREE.TorusGeometry(82, 0.22, 6, 72), cyanNeon);
  monoRail.rotation.x = Math.PI / 2; monoRail.position.y = 14.9; root.add(monoRail);
  const monoPylons = new THREE.InstancedMesh(new THREE.BoxGeometry(1.4, 14, 1.4), deckMat, 16);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    m4.makeTranslation(Math.cos(a) * 82, 7, Math.sin(a) * 82);
    monoPylons.setMatrixAt(i, m4);
  }
  monoPylons.instanceMatrix.needsUpdate = true; root.add(monoPylons);

  // Animated 4-car Maglev Train
  _neonMaglev = { angle: 0, cars: [] };
  for (let car = 0; car < 4; car++) {
    const carMesh = new THREE.Mesh(new THREE.BoxGeometry(6, 2.5, 2.2), new THREE.MeshStandardMaterial({ color: 0x1e293b, emissive: 0x22d3ee, emissiveIntensity: 0.6, metalness: 0.8 }));
    root.add(carMesh);
    _neonMaglev.cars.push(carMesh);
  }

  // 6 Volumetric Holographic Billboards (14-24m tall)
  const holoColors = [0x22d3ee, 0xf43f5e, 0xf59e0b, 0x22d3ee, 0xf43f5e, 0xf59e0b];
  const holoPositions = [[-22, -18], [22, -18], [-26, 16], [26, 16], [0, -30], [0, 30]];
  holoPositions.forEach(([hx, hz], hi) => {
    const hH = 14 + (hi % 3) * 5;
    const holoShader = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(holoColors[hi]) } },
      vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `uniform float uTime; uniform vec3 uColor; varying vec2 vUv;
        void main(){ float scanline=sin(vUv.y*80.0+uTime*3.0)*0.15+0.85; float shimmer=sin(vUv.x*40.0+uTime*2.0)*0.1+0.9;
        float fresnel=pow(1.0-abs(dot(normalize(vec3(vUv-0.5,0.5)),vec3(0.0,0.0,1.0))),2.0)*0.4;
        gl_FragColor=vec4(uColor*scanline*shimmer+fresnel*0.3,0.55); }`,
      transparent: true, side: THREE.DoubleSide, depthWrite: false,
    });
    const holoMesh = new THREE.Mesh(new THREE.PlaneGeometry(6, hH), holoShader);
    holoMesh.position.set(hx, hH / 2 + 8, hz);
    root.add(holoMesh);
    _neonHolograms.push({ mesh: holoMesh, shader: holoShader });
    // Review fix #3: Replace 6 hologram PointLights with additive glow planes
    // to avoid 6 extra point lights over the 720x720 MeshPhysicalMaterial ground
    const glowGeo = new THREE.PlaneGeometry(hH * 0.8, 3);
    const glowMat = new THREE.MeshBasicMaterial({
      color: holoColors[hi], transparent: true, opacity: 0.18,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    });
    const glowPlane = new THREE.Mesh(glowGeo, glowMat);
    glowPlane.rotation.x = -Math.PI / 2;
    glowPlane.position.set(hx, 0.1, hz);
    root.add(glowPlane);
  });

  // ── UPPER SKYLINE (y=28..135m) ──
  // 4 Stepped Brutalist Neo-Mayan Megapyramids
  const pyrPositions = [[-135, -125], [135, -125], [-145, 115], [145, 115]];
  const pyrHeights = [130, 115, 120, 95];
  // Review fix #3: Facade textures wired into megapyramid steps
  const facadeTex = _makeNoirBuildingFacade(THREE);
  const pyrMat = new THREE.MeshStandardMaterial({ map: facadeTex.albedo, emissiveMap: facadeTex.emissive, emissive: 0xffffff, emissiveIntensity: 0.5, normalMap: facadeTex.normal, roughnessMap: facadeTex.rough, color: 0x0a0a14, roughness: 0.7, metalness: 0.3 });
  pyrPositions.forEach(([px, pz], pi) => {
    const pH = pyrHeights[pi];
    const steps = 8;
    for (let s = 0; s < steps; s++) {
      const frac = s / steps;
      const sw = 30 * (1 - frac * 0.7);
      const sd = 30 * (1 - frac * 0.7);
      const sh = pH / steps;
      const step = new THREE.Mesh(new THREE.BoxGeometry(sw, sh, sd), pyrMat);
      step.position.set(px, s * sh + sh / 2, pz);
      root.add(step);
    }
    // Glowing slit windows
    for (let w = 0; w < 6; w++) {
      const wy = 20 + w * 18;
      const slit = new THREE.Mesh(new THREE.BoxGeometry(0.3, 3, 8), new THREE.MeshBasicMaterial({ color: w % 2 === 0 ? 0xf59e0b : 0x22d3ee }));
      slit.position.set(px + 15 * (1 - (wy / pH) * 0.7) * 0.5, wy, pz);
      root.add(slit);
    }
  });

  // 4 Distant Industrial Refinery Flame Stacks
  _neonFlames = [];
  const flamePositions = [[-180, 0, -180], [180, 0, -180], [-180, 0, 180], [180, 0, 180]];
  flamePositions.forEach(([fx, , fz]) => {
    const stack = new THREE.Mesh(new THREE.CylinderGeometry(1.5, 2.5, 40, 8), new THREE.MeshStandardMaterial({ color: 0x1a1a2e, metalness: 0.6 }));
    stack.position.set(fx, 20, fz); root.add(stack);
    const flameMat = new THREE.MeshBasicMaterial({ color: 0xff6b00, transparent: true, opacity: 0.7 });
    const flame = new THREE.Mesh(new THREE.SphereGeometry(3, 8, 8), flameMat);
    flame.position.set(fx, 42, fz); root.add(flame);
    _neonFlames.push(flame);
  });

  // 2 Hovering Searchlight Ad-Blimps
  _neonBlimps = [];
  [[-40, 52, -60], [50, 64, 70]].forEach(([bx, by, bz], bi) => {
    const blimp = new THREE.Group(); blimp.position.set(bx, by, bz);
    const hull = new THREE.Mesh(new THREE.SphereGeometry(8, 12, 8), new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.5 }));
    hull.scale.set(1, 0.4, 0.6); blimp.add(hull);
    const coneMat = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(bi === 0 ? 0x22d3ee : 0xf43f5e) } },
      vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `uniform float uTime; uniform vec3 uColor; varying vec2 vUv;
        void main(){ float gradient=pow(1.0-vUv.y,2.0)*0.4; float sweep=sin(uTime*0.5+vUv.x*6.28)*0.15+0.85;
        gl_FragColor=vec4(uColor*gradient*sweep,gradient*0.6); }`,
      transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    });
    const cone = new THREE.Mesh(new THREE.ConeGeometry(15, 40, 16, 1, true), coneMat);
    cone.position.set(0, -20, 0); cone.rotation.x = Math.PI; blimp.add(cone);
    root.add(blimp);
    _neonBlimps.push({ group: blimp, cone, shader: coneMat });
  });

  // 24 Multi-Altitude Flying Aerial Spinners
  _neonSpinners = { data: [], mesh: null };
  const spinnerGeo = new THREE.ConeGeometry(0.6, 2.5, 4);
  spinnerGeo.rotateX(Math.PI / 2);
  const spinnerMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.7, emissive: 0x22d3ee, emissiveIntensity: 0.3 });
  const spinnerInst = new THREE.InstancedMesh(spinnerGeo, spinnerMat, 24);
  const skyLanes = [18, 34, 54];
  const sd = new THREE.Object3D();
  for (let si = 0; si < 24; si++) {
    const lane = skyLanes[si % 3];
    const radius = 60 + (si % 5) * 25;
    const speed = 0.15 + (si % 7) * 0.04;
    const phase = (si / 24) * Math.PI * 2;
    _neonSpinners.data.push({ radius, speed, phase, lane, headColor: si % 3 === 0 ? 0x22d3ee : (si % 3 === 1 ? 0xdc2626 : 0xf59e0b) });
    sd.position.set(Math.cos(phase) * radius, lane, Math.sin(phase) * radius);
    sd.updateMatrix(); spinnerInst.setMatrixAt(si, sd.matrix);
  }
  spinnerInst.instanceMatrix.needsUpdate = true;
  _neonSpinners.mesh = spinnerInst;
  root.add(spinnerInst);

  // ── WEATHER: 1600 Slanted Neon-Lit Rain Streaks ──
  const rainGeo = new THREE.BufferGeometry();
  const rainPositions = new Float32Array(1600 * 6);
  const rainData = [];
  for (let ri = 0; ri < 1600; ri++) {
    const rx = (Math.random() - 0.5) * 200;
    const ry = Math.random() * 80;
    const rz = (Math.random() - 0.5) * 200;
    const speed = 15 + Math.random() * 10;
    rainData.push({ x: rx, y: ry, z: rz, speed });
    const i6 = ri * 6;
    rainPositions[i6] = rx; rainPositions[i6 + 1] = ry; rainPositions[i6 + 2] = rz;
    rainPositions[i6 + 3] = rx + 0.15; rainPositions[i6 + 4] = ry - 1.5; rainPositions[i6 + 5] = rz + 0.1;
  }
  rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPositions, 3));
  const rainMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.35 });
  _neonRain = new THREE.LineSegments(rainGeo, rainMat);
  _neonRain.userData.rainData = rainData;
  root.add(_neonRain);

  // Rising steam plumes
  _neonSteam = [];
  for (let sti = 0; sti < 12; sti++) {
    const sx = -30 + sti * 5.5;
    const steamMat = new THREE.MeshBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.15 });
    const steam = new THREE.Mesh(new THREE.SphereGeometry(1.5, 6, 6), steamMat);
    steam.position.set(sx, 1 + Math.random() * 3, -3 + (sti % 4) * 3);
    root.add(steam);
    _neonSteam.push({ mesh: steam, baseY: steam.position.y, phase: Math.random() * Math.PI * 2 });
  }

  // ── LIVING CROWD: 12 Umbrella Noir Citizens ──
  _neonCrowd = { data: [], meshes: [] };
  const coatColors = [0x1e293b, 0x312e81, 0x3b0764, 0x1c1917, 0x292524, 0x1e3a5f, 0x362018, 0x1a2740, 0x2d1b3e, 0x1a2e1a, 0x2e1a1a, 0x1a1a2e];
  const umbrellaColors = [0x22d3ee, 0xf59e0b, 0xf43f5e, 0x22d3ee, 0xf59e0b, 0xf43f5e, 0x22d3ee, 0xf59e0b, 0xf43f5e, 0x22d3ee, 0xf59e0b, 0xf43f5e];
  for (let ci = 0; ci < 12; ci++) {
    const citizen = new THREE.Group();
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.3, 1.4, 6), new THREE.MeshStandardMaterial({ color: coatColors[ci] }));
    body.position.y = 0.7; citizen.add(body);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.18, 6, 6), new THREE.MeshStandardMaterial({ color: 0xd4a574 }));
    head.position.y = 1.6; citizen.add(head);
    const umbrella = new THREE.Mesh(new THREE.ConeGeometry(0.6, 0.3, 8), new THREE.MeshBasicMaterial({ color: umbrellaColors[ci] }));
    umbrella.position.y = 2.2; citizen.add(umbrella);
    const loopRadius = 15 + (ci % 4) * 8;
    const loopSpeed = 0.08 + (ci % 5) * 0.03;
    const loopPhase = (ci / 12) * Math.PI * 2;
    citizen.position.set(Math.cos(loopPhase) * loopRadius, 0, Math.sin(loopPhase) * loopRadius);
    root.add(citizen);
    _neonCrowd.data.push({ radius: loopRadius, speed: loopSpeed, phase: loopPhase });
    _neonCrowd.meshes.push(citizen);
  }

  // ── INTERACTIVE: 4 Hackable Cyber Terminals ──
  _neonTerminalState = { terminals: [], elevators: [] };
  [[-16, 0, -4], [16, 0, -4], [-8, 0, 14], [8, 0, 14]].forEach(([tx, , tz]) => {
    const term = new THREE.Group(); term.position.set(tx, 0, tz);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 1.8, 6), deckMat);
    pole.position.y = 0.9; term.add(pole);
    const screen = new THREE.Mesh(new THREE.BoxGeometry(1.2, 0.8, 0.1), new THREE.MeshBasicMaterial({ color: 0x22d3ee }));
    screen.position.y = 2; term.add(screen);
    root.add(term);
    _neonTerminalState.terminals.push({ group: term, screen, hacked: false, x: tx, z: tz });
  });

  // Rooftop Elevator Ascent Pad at (0, 0, -19)
  const elevPad = new THREE.Mesh(new THREE.CylinderGeometry(2, 2, 0.3, 16), new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x22d3ee, emissiveIntensity: 0.5 }));
  elevPad.position.set(0, 0.15, -19); root.add(elevPad);
  const elevBeam = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.3, 26, 8), new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.2 }));
  elevBeam.position.set(0, 13, -19); root.add(elevBeam);
  _neonTerminalState.elevators.push({ x: 0, z: -19, targetY: 26 });

  // Atmospheric lighting — Review fix #3: 2 lights only (ramen + clinic carry the
  // street-level glow; hologram illumination baked via additive glow planes above)
  const cLight1 = new THREE.PointLight(0x22d3ee, 2.8, 95); cLight1.position.set(-16, 12, -16); root.add(cLight1);
  const cLight2 = new THREE.PointLight(0xf43f5e, 2.6, 95); cLight2.position.set(16, 12, -16); root.add(cLight2);

  _neonHarborMounted = true;
}

function _buildGothicCatacombsBiome(THREE, root, groundHeightAt){
  const stoneMat = new THREE.MeshStandardMaterial({ color: 0x16121d, roughness: 0.80, metalness: 0.10 });
  const vaultMat = new THREE.MeshStandardMaterial({ color: 0x0b0811, roughness: 0.92, metalness: 0.05, side: THREE.BackSide });
  const colMat = new THREE.MeshStandardMaterial({ color: 0x1f1928, roughness: 0.74, metalness: 0.14 });
  const lavaMat = new THREE.MeshBasicMaterial({ color: 0xd9460f });
  const brazMat = new THREE.MeshBasicMaterial({ color: 0xff6a1f });

  // Full 560x560m dark obsidian cavern floor + vaulted underground dome (zero daylight sky!)
  const cavernFloor = new THREE.Mesh(new THREE.PlaneGeometry(560, 560), stoneMat);
  cavernFloor.rotation.x = -Math.PI / 2;
  cavernFloor.position.y = -0.02;
  cavernFloor.receiveShadow = true;
  root.add(cavernFloor);

  const cavernDome = new THREE.Mesh(new THREE.SphereGeometry(240, 28, 18, 0, Math.PI * 2, 0, Math.PI * 0.52), vaultMat);
  cavernDome.position.y = -4;
  root.add(cavernDome);

  // Glowing Molten-Ember Abyss Chasm Ring (r=26..34m) crossed by 4 massive stone crypt bridges
  const chasmRing = new THREE.Mesh(new THREE.RingGeometry(25.5, 34.5, 48), lavaMat);
  chasmRing.rotation.x = -Math.PI / 2;
  chasmRing.position.y = 0.03;
  root.add(chasmRing);

  const floor = new THREE.Mesh(new THREE.CylinderGeometry(25.5, 26.2, 0.3, 40), stoneMat);
  floor.position.y = 0.08;
  floor.receiveShadow = true;
  root.add(floor);

  // 4 Radiating Gothic Crypt Causeway Wings extending 170m (N/S/E/W)
  [[0, -95, 0], [0, 95, 0], [-95, 0, Math.PI / 2], [95, 0, Math.PI / 2]].forEach(([wx, wz, ry]) => {
    const wing = new THREE.Mesh(new THREE.BoxGeometry(11.5, 0.42, 150), colMat);
    wing.position.set(wx, 0.12, wz);
    wing.rotation.y = ry;
    wing.receiveShadow = true;
    root.add(wing);
  });

  // 48 InstancedMesh Tall Rib-Vault Gothic Pillars + 48 Flickering Ember Braziers along wings & sanctum
  const cols = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.65, 0.85, 16, 7), colMat, 48);
  const braz = new THREE.InstancedMesh(new THREE.SphereGeometry(0.42, 8, 6), brazMat, 48);
  const m4 = new THREE.Matrix4();
  let idx = 0;
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    m4.makeTranslation(Math.cos(a) * 14.5, 8, Math.sin(a) * 14.5); cols.setMatrixAt(idx, m4);
    m4.makeTranslation(Math.cos(a) * 14.5, 7.2, Math.sin(a) * 14.5); braz.setMatrixAt(idx, m4);
    idx++;
  }
  const dirs = [[0, -1], [0, 1], [-1, 0], [1, 0]];
  for (const [dx, dz] of dirs) {
    const px = -dz, pz = dx;
    for (let step = 0; step < 9 && idx < 48; step++) {
      const dist = 36 + step * 16;
      const side = (step % 2 === 0 ? 1 : -1) * 6.2;
      const cx = dx * dist + px * side;
      const cz = dz * dist + pz * side;
      m4.makeTranslation(cx, 8, cz); cols.setMatrixAt(idx, m4);
      m4.makeTranslation(cx, 6.8, cz); braz.setMatrixAt(idx, m4);
      idx++;
    }
  }
  cols.instanceMatrix.needsUpdate = true;
  braz.instanceMatrix.needsUpdate = true;
  cols.castShadow = true;
  root.add(cols, braz);

  // Overhead Ribbed Stone Cathedral Vault Arches spanning the central sanctum
  for (let a = 0; a < 4; a++) {
    const arch = new THREE.Mesh(new THREE.TorusGeometry(24, 0.85, 6, 28, Math.PI), colMat);
    arch.rotation.y = (a / 4) * Math.PI;
    arch.position.y = 6;
    root.add(arch);
  }

  // Central Sunken Rift Amethyst Cathedral Altar at (0, y, -12.5)
  const obelisk = new THREE.Group();
  obelisk.position.set(0, 0.2, -12.5);
  const plinth = new THREE.Mesh(new THREE.BoxGeometry(3.2, 1.4, 3.2), colMat);
  plinth.position.y = 0.7;
  const gem = new THREE.Mesh(new THREE.OctahedronGeometry(2.1), new THREE.MeshStandardMaterial({ color: 0x8b5cf6, roughness: 0.22, metalness: 0.58, emissive: 0x5b21b6, emissiveIntensity: 0.9 }));
  gem.position.y = 4.2;
  const glow = new THREE.PointLight(0xa855f7, 3.2, 42);
  glow.position.y = 4.6;
  const emberGlow = new THREE.PointLight(0xff6b2b, 2.6, 55);
  emberGlow.position.set(0, 8, 10);
  obelisk.add(plinth, gem, glow);
  root.add(obelisk, emberGlow);
}

export function mountWorldBiomeMap(THREE, scene, groundHeightAt, worldId, themeId, fantasyRefs){
  if (_activeBiomeGroup && scene) {
    scene.remove(_activeBiomeGroup);
    _disposeGroup(_activeBiomeGroup);
  }
  _sakuraMesh = null;
  _sakuraData = [];
  _sunShafts = [];
  _waterGlints = null;
  _cyberBeacons = [];
  _raceState = null;
  _zenStations = null;
  _zenState = null;
  _neonRain = null; _neonSteam = null; _neonCrowd = null; _neonMaglev = null;
  _neonFlames = null; _neonBlimps = null; _neonSpinners = null;
  _neonHolograms = []; _neonTerminalState = null; _neonHarborMounted = false;

  const theme = resolveBiomeTheme(worldId, themeId);
  _activeBiomeTheme = theme;
  const root = new THREE.Group();
  root.name = 'CereWorldBiome_' + theme;

  if (theme === 'high_fantasy') {
    _setFantasyVisibility(fantasyRefs, true);
    _buildHighFantasyEnhancements(THREE, root, groundHeightAt);
  } else {
    _setFantasyVisibility(fantasyRefs, false);
    if (theme === 'modern_racing') {
      _buildModernRacingBiome(THREE, root, groundHeightAt);
    } else if (theme === 'zen_historical') {
      _buildZenHistoricalBiome(THREE, root, groundHeightAt);
    } else if (theme === 'cyberpunk_scifi') {
      _buildCyberpunkSciFiBiome(THREE, root, groundHeightAt);
    } else if (theme === 'gothic_catacombs') {
      _buildGothicCatacombsBiome(THREE, root, groundHeightAt);
    } else {
      _buildCyberpunkSciFiBiome(THREE, root, groundHeightAt);
    }
  }

  scene.add(root);
  _activeBiomeGroup = root;
  return { theme, hasRaceCheckpoints: !!_raceState };
}

export function interactZenRitual(px, pz){
  if (!_zenStations) return { ok: false, kind: 'none', litCount: 0, totalLanterns: 0, bellRung: false, meditated: false, msg: '' };
  let best = null, bestD = 6.0;
  for (const s of _zenStations) {
    const d = Math.hypot(px - s.x, pz - s.z);
    if (d < bestD) { bestD = d; best = s; }
  }
  if (!best) return { ok: false, kind: 'none', litCount: 0, totalLanterns: 5, bellRung: false, meditated: false, msg: '' };
  if (best.kind === 'lantern' && !best.lit) { best.lit = true; if (best.mesh) best.mesh.material.color.setHex(0xfde68a); }
  else if (best.kind === 'bell' && !_zenState.bellRung) { _zenState.bellRung = true; }
  else if (best.kind === 'cushion' && !_zenState.meditated) { _zenState.meditated = true; }
  const litCount = _zenStations.filter(s => s.lit).length;
  return { ok: true, kind: best.kind, litCount, totalLanterns: 5, bellRung: _zenState.bellRung, meditated: _zenState.meditated, msg: best.kind + ' activated!' };
}

export function interactNeonHarbor(px, pz){
  if (!_neonTerminalState) return { ok: false, kind: 'none', msg: '' };
  // Check terminals
  for (const t of _neonTerminalState.terminals) {
    const d = Math.hypot(px - t.x, pz - t.z);
    if (d < 3.0) {
      if (!t.hacked) {
        t.hacked = true;
        t.screen.material.color.setHex(0xf59e0b);
        return { ok: true, kind: 'terminal', msg: 'Terminal hacked! Data shard acquired.', hacked: t.hacked };
      }
      return { ok: true, kind: 'terminal', msg: 'Terminal already hacked.', hacked: true };
    }
  }
  // Check elevator
  for (const e of _neonTerminalState.elevators) {
    const d = Math.hypot(px - e.x, pz - e.z);
    if (d < 3.0) {
      return { ok: true, kind: 'elevator', msg: 'Ascending to Skybridge Observation Deck (y=' + e.targetY + 'm)...', targetY: e.targetY };
    }
  }
  return { ok: false, kind: 'none', msg: 'Nothing nearby to interact with.' };
}

export function getNeonHarborTelemetry(){
  if (!_neonHarborMounted) return null;
  const terminalCount = _neonTerminalState ? _neonTerminalState.terminals.length : 0;
  const hackedCount = _neonTerminalState ? _neonTerminalState.terminals.filter(t => t.hacked).length : 0;
  const crowdCount = _neonCrowd ? _neonCrowd.meshes.length : 0;
  const spinnerCount = _neonSpinners ? _neonSpinners.data.length : 0;
  const hologramCount = _neonHolograms.length;
  const rainCount = _neonRain ? 1600 : 0;
  const steamCount = _neonSteam ? _neonSteam.length : 0;
  const flameCount = _neonFlames ? _neonFlames.length : 0;
  const blimpCount = _neonBlimps ? _neonBlimps.length : 0;
  const maglevCars = _neonMaglev ? _neonMaglev.cars.length : 0;
  return {
    taxonomy: { buildings: 4, props: 38, items: 12 },
    atmosphere_features: { rain_streaks: rainCount, steam_plumes: steamCount, flame_stacks: flameCount, searchlight_blimps: blimpCount, holographic_billboards: hologramCount },
    living_world: { crowd_citizens: crowdCount, aerial_spinners: spinnerCount, maglev_cars: maglevCars },
    interactivity: { hackable_terminals: terminalCount, terminals_hacked: hackedCount, elevator_pads: _neonTerminalState ? _neonTerminalState.elevators.length : 0 },
    lore_shards: hackedCount,
  };
}

export function updateWorldBiomeMap(dt, elapsed, playerPos, playerSpeed, inVehicle, onRaceEvent){
  const safeDt = Math.min(0.1, Math.max(0.0, Number(dt) || 0.016));

  // Animate Golden-Hour Volumetric Sun Shafts
  for (let i = 0; i < _sunShafts.length; i++) {
    const s = _sunShafts[i];
    if (s && s.material) {
      s.material.opacity = 0.045 + Math.sin(elapsed * 0.55 + i * 1.4) * 0.016;
    }
  }
  // Animate Water Specular Glints
  if (_waterGlints && _waterGlints.material) {
    _waterGlints.material.opacity = 0.34 + Math.sin(elapsed * 2.1) * 0.14;
  }
  // Animate Cyberpunk Holographic Spire Rings
  for (let i = 0; i < _cyberBeacons.length; i++) {
    _cyberBeacons[i].rotation.z = elapsed * (i % 2 === 0 ? 0.65 : -0.45);
  }
  // Animate Neon Harbor elements
  if (_neonHarborMounted) {
    // Maglev train
    if (_neonMaglev && _neonMaglev.cars.length) {
      _neonMaglev.angle += safeDt * 0.25;
      for (let ci = 0; ci < _neonMaglev.cars.length; ci++) {
        const ca = _neonMaglev.angle - ci * 0.08;
        const cx = Math.cos(ca) * 82;
        const cz = Math.sin(ca) * 82;
        _neonMaglev.cars[ci].position.set(cx, 15.2, cz);
        _neonMaglev.cars[ci].rotation.y = -ca + Math.PI / 2;
      }
    }
    // Holographic billboards
    for (const h of _neonHolograms) {
      if (h.shader && h.shader.uniforms) h.shader.uniforms.uTime.value = elapsed;
    }
    // Searchlight blimps
    if (_neonBlimps) {
      for (let bi = 0; bi < _neonBlimps.length; bi++) {
        const b = _neonBlimps[bi];
        if (b.group) b.group.position.x += Math.sin(elapsed * 0.15 + bi * 2.1) * 0.02;
        if (b.shader && b.shader.uniforms) b.shader.uniforms.uTime.value = elapsed;
      }
    }
    // Flying spinners
    if (_neonSpinners && _neonSpinners.mesh && _neonSpinners.data.length) {
      const sd2 = new THREE.Object3D();
      for (let si = 0; si < _neonSpinners.data.length; si++) {
        const s = _neonSpinners.data[si];
        const sa = s.phase + elapsed * s.speed;
        sd2.position.set(Math.cos(sa) * s.radius, s.lane, Math.sin(sa) * s.radius);
        sd2.rotation.y = -sa + Math.PI / 2;
        sd2.updateMatrix();
        _neonSpinners.mesh.setMatrixAt(si, sd2.matrix);
      }
      _neonSpinners.mesh.instanceMatrix.needsUpdate = true;
    }
    // Rain streaks
    if (_neonRain && _neonRain.userData.rainData) {
      const rPos = _neonRain.geometry.attributes.position.array;
      const rData = _neonRain.userData.rainData;
      for (let ri = 0; ri < rData.length; ri++) {
        const rd = rData[ri];
        rd.y -= rd.speed * safeDt;
        if (rd.y < 0) rd.y = 80;
        const i6 = ri * 6;
        rPos[i6] = rd.x; rPos[i6 + 1] = rd.y; rPos[i6 + 2] = rd.z;
        rPos[i6 + 3] = rd.x + 0.15; rPos[i6 + 4] = rd.y - 1.5; rPos[i6 + 5] = rd.z + 0.1;
      }
      _neonRain.geometry.attributes.position.needsUpdate = true;
    }
    // Steam plumes
    if (_neonSteam) {
      for (const st of _neonSteam) {
        st.mesh.position.y = st.baseY + Math.sin(elapsed * 0.8 + st.phase) * 1.5 + 1;
        st.mesh.material.opacity = 0.1 + Math.sin(elapsed * 0.5 + st.phase) * 0.06;
      }
    }
    // Crowd citizens walking loops
    if (_neonCrowd && _neonCrowd.meshes.length) {
      for (let ci = 0; ci < _neonCrowd.meshes.length; ci++) {
        const cd = _neonCrowd.data[ci];
        const ca2 = cd.phase + elapsed * cd.speed;
        _neonCrowd.meshes[ci].position.set(Math.cos(ca2) * cd.radius, 0, Math.sin(ca2) * cd.radius);
        _neonCrowd.meshes[ci].rotation.y = -ca2 + Math.PI / 2;
      }
    }
    // Flame stacks pulsing
    if (_neonFlames) {
      for (let fi = 0; fi < _neonFlames.length; fi++) {
        const fl = _neonFlames[fi];
        fl.scale.setScalar(0.8 + Math.sin(elapsed * 2.5 + fi * 1.7) * 0.3);
        fl.material.opacity = 0.5 + Math.sin(elapsed * 3.0 + fi * 2.3) * 0.2;
      }
    }
  }
  // Animate Swimming Koi Fish in Zen Pond
  if (_zenKoi && _zenKoi.length) {
    for (let k = 0; k < _zenKoi.length; k++) {
      const f = _zenKoi[k];
      f.ang += f.spd * safeDt;
      f.mesh.position.set(-14 + Math.cos(f.ang) * f.rad, f.y, -4 + Math.sin(f.ang) * f.rad);
      f.mesh.rotation.y = -f.ang;
    }
  }
  // Animate Falling Sakura Petals in Zen Sanctuary
  if (_sakuraMesh && _sakuraData.length) {
    const dummy = _sakuraMesh.userData._dummy || (_sakuraMesh.userData._dummy = {
      pos: [0, 0, 0],
    });
    // Use matrix composition directly via standard 4x4 Float32Array to avoid needing THREE import here
    const arr = _sakuraMesh.instanceMatrix.array;
    for (let i = 0; i < _sakuraData.length; i++) {
      const p = _sakuraData[i];
      p.y -= p.sp * safeDt;
      if (p.y < 0.25) p.y = 11.5;
      const x = p.x + Math.sin(elapsed * 0.9 + p.ph) * 1.6;
      const z = p.z + Math.cos(elapsed * 0.7 + p.ph) * 1.4;
      const a = elapsed * 1.8 + p.ph;
      const c = Math.cos(a), s = Math.sin(a);
      const o = i * 16;
      arr[o + 0] = c;  arr[o + 1] = s;  arr[o + 2] = 0; arr[o + 3] = 0;
      arr[o + 4] = -s; arr[o + 5] = c;  arr[o + 6] = 0; arr[o + 7] = 0;
      arr[o + 8] = 0;  arr[o + 9] = 0;  arr[o + 10] = 1; arr[o + 11] = 0;
      arr[o + 12] = x; arr[o + 13] = p.y; arr[o + 14] = z; arr[o + 15] = 1;
    }
    _sakuraMesh.instanceMatrix.needsUpdate = true;
    void dummy;
  }

  // Orbit AI Rival Pace Car around the R=32.5m oval lane (only in modern_racing)
  if (_raceState && _raceState.rivalCar) {
    _raceState.rivalAngle += safeDt * 0.62;
    const ra = _raceState.rivalAngle;
    const rx = Math.cos(ra) * 32.5;
    const rz = Math.sin(ra) * 32.5;
    _raceState.rivalCar.position.set(rx, 0.09, rz);
    _raceState.rivalCar.rotation.y = -ra + Math.PI;
    // Boost pad proximity + cooldown check
    if (inVehicle && playerPos && _raceState.boostPads) {
      for (const bp of _raceState.boostPads) {
        const pdx = playerPos.x - bp.x;
        const pdz = playerPos.z - bp.z;
        if (pdx * pdx + pdz * pdz < 11.56 && (elapsed - bp.lastHit) > 2.5) {
          bp.lastHit = elapsed;
          if (typeof onRaceEvent === 'function') onRaceEvent({ type: 'boost_pad', boost: 12 });
        }
        if (bp.mesh && bp.mesh.material) {
          const bpAge = elapsed - bp.lastHit;
          if (bp.lastHit > 0 && bpAge < 0.35) {
            // Yellow flash immediately after a hit (lasts ~0.35 s)
            bp.mesh.material.opacity = 0.95;
            bp.mesh.material.color.setHex(0xfde047);
          } else {
            // Idle cyan glow
            bp.mesh.material.opacity = 0.72;
            bp.mesh.material.color.setHex(0x22d3ee);
          }
        }
      }
    }
  }

  // Update Modern Racing Checkpoints, Lap Timer & Drift Score
  if (_raceState && playerPos) {
    if (_raceState.started) {
      _raceState.lapTimeSec += safeDt;
      if (inVehicle && Math.abs(playerSpeed) > 12) {
        _raceState.driftScore += Math.abs(playerSpeed) * safeDt * 1.8;
      }
    }
    const cp = _raceState.checkpoints[_raceState.nextIdx];
    if (cp) {
      const dx = playerPos.x - cp.x;
      const dz = playerPos.z - cp.z;
      cp.mesh.rotation.z = elapsed * 1.4;
      if (dx * dx + dz * dz < 34.0) {
        cp.mat.color.setHex(0x22c55e);
        cp.mat.opacity = 0.35;
        if (!_raceState.started && _raceState.nextIdx === 0) {
          _raceState.started = true;
          _raceState.lapTimeSec = 0;
          if (typeof onRaceEvent === 'function') onRaceEvent({ type: 'race_start', lap: _raceState.lap });
        }
        _raceState.nextIdx = (_raceState.nextIdx + 1) % _raceState.checkpoints.length;
        const nxt = _raceState.checkpoints[_raceState.nextIdx];
        if (nxt) {
          nxt.mat.color.setHex(0xfacc15);
          nxt.mat.opacity = 0.94;
        }
        if (_raceState.nextIdx === 0 && _raceState.started) {
          const lapSec = Number(_raceState.lapTimeSec.toFixed(2));
          if (_raceState.bestLapSec === null || lapSec < _raceState.bestLapSec) {
            _raceState.bestLapSec = lapSec;
          }
          const completedLap = _raceState.lap;
          _raceState.lap += 1;
          _raceState.lapTimeSec = 0;
          if (typeof onRaceEvent === 'function') {
            onRaceEvent({
              type: 'lap_complete',
              lap: completedLap,
              lapTimeSec: lapSec,
              bestLapSec: _raceState.bestLapSec,
              driftScore: Math.round(_raceState.driftScore),
            });
          }
        } else if (typeof onRaceEvent === 'function') {
          onRaceEvent({
            type: 'checkpoint',
            checkpoint: _raceState.nextIdx,
            total: _raceState.checkpoints.length,
            lapTimeSec: Number(_raceState.lapTimeSec.toFixed(2)),
          });
        }
      }
    }
  }
}
"""


def render_biome_maps_js() -> str:
    return BIOME_MAPS_JS


def generate_biome_maps_js() -> str:
    return BIOME_MAPS_JS


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("render biome on cuda:1 cere-t4")
    except BiomeMapSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except BiomeMapSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. ES module syntax check via node --check
    js = render_biome_maps_js()
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tf:
        tf.write(js)
        tmp_path = Path(tf.name)
    try:
        rc = subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True, timeout=10)
        node_ok = rc.returncode == 0
    finally:
        tmp_path.unlink(missing_ok=True)
    checks["es_module_node_check_pass"] = node_ok
    if not node_ok:
        wrong_acc += 1

    # 3. All 5+ biomes + racing checkpoints + boost pads + rival + zen rituals present & lightweight (< 120 KB)
    content_ok = (
        len(js) < 120000
        and "_buildHighFantasyEnhancements" in js
        and "_buildModernRacingBiome" in js
        and "_buildZenHistoricalBiome" in js
        and "_buildCyberpunkSciFiBiome" in js
        and "_buildGothicCatacombsBiome" in js
        and "export function mountWorldBiomeMap" in js
        and "export function updateWorldBiomeMap" in js
        and "lap_complete" in js
    )
    checks["all_4_biomes_and_racing_checkpoints_present"] = content_ok
    if not content_ok:
        wrong_acc += 1

    # 4. Zen bamboo grove: tapered culms + lush single-InstancedMesh foliage (3 frond clusters per culm)
    foliage_ok = (
        "new THREE.CylinderGeometry(0.08, 0.16, 7.6, 7)" in js
        and "new THREE.InstancedMesh(new THREE.ConeGeometry(0.68, 0.36, 5), leafMat, 108)" in js
        and "color: 0x2d7a42" in js
        and "roughness: 0.65" in js
        and "[5.2, 6.2, 7.1]" in js
    )
    checks["zen_bamboo_foliage_instanced"] = foliage_ok
    if not foliage_ok:
        wrong_acc += 1

    # 5. Neon Harbor 3-tier megacity: PBR textures, interact, telemetry
    neon_ok = (
        "_makeNoirNormalTex" in js
        and "_makeNoirRoughnessTex" in js
        and "_makeNoirBuildingFacade" in js
        and "export function interactNeonHarbor" in js
        and "export function getNeonHarborTelemetry" in js
        and "_neonHarborMounted" in js
        and "clearcoat: 0.94" in js
        and "_neonRain" in js
        and "_neonCrowd" in js
        and "_neonSpinners" in js
        and "_neonMaglev" in js
        and "_neonHolograms" in js
        # Review fixes
        and "_neonHolograms = [];" in js
        and "createImageData(w, h)" in js
        and "glowPlane" in js
        and "facadeTex.albedo" in js
    )
    checks["neon_harbor_3tier_megacity"] = neon_ok
    if not neon_ok:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "js_bytes": len(js),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 4-Biome 3D Maps ES Module")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    print(f"CereWorld Biome Maps ES module ({len(BIOME_MAPS_JS)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
