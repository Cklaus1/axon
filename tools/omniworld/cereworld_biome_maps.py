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
  const deckMat = new THREE.MeshStandardMaterial({ color: 0x0b1120, roughness: 0.22, metalness: 0.72 });
  const cyanNeon = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
  const magNeon = new THREE.MeshBasicMaterial({ color: 0xf43f5e });
  const holoMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.34, side: THREE.DoubleSide });

  // Wet-Reflective Neon Plaza Deck
  const plaza = new THREE.Mesh(new THREE.CylinderGeometry(28, 29, 0.28, 36), deckMat);
  plaza.position.y = 0.06;
  plaza.receiveShadow = true;
  root.add(plaza);

  // Glowing Concentric Synth Grid Rings
  [9, 17, 25].forEach((rad, i) => {
    const r = new THREE.Mesh(new THREE.RingGeometry(rad, rad + 0.22, 48), i % 2 === 0 ? cyanNeon : magNeon);
    r.rotation.x = -Math.PI / 2;
    r.position.y = 0.22;
    root.add(r);
  });

  // Towering Holographic Orbital Spire at (0, -24)
  const spire = new THREE.Group();
  spire.position.set(0, groundHeightAt(0, -24), -24);
  const core = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 3.4, 24, 8), deckMat); core.position.y = 12;
  const ring1 = new THREE.Mesh(new THREE.TorusGeometry(4.8, 0.22, 8, 28), cyanNeon); ring1.position.y = 14; ring1.rotation.x = Math.PI / 2;
  const ring2 = new THREE.Mesh(new THREE.TorusGeometry(6.2, 0.18, 8, 28), magNeon); ring2.position.y = 18; ring2.rotation.x = Math.PI / 2.2;
  spire.add(core, ring1, ring2);
  root.add(spire);
  _cyberBeacons.push(ring1, ring2);

  // Floating Neon Billboards & Sky-Bridge Pylons
  [[-16, -10, 0.45], [16, -10, -0.45], [-18, 12, 0.9], [18, 12, -0.9]].forEach(([bx, bz, ry], idx) => {
    const g = new THREE.Group();
    g.position.set(bx, groundHeightAt(bx, bz), bz);
    g.rotation.y = ry;
    const mast = new THREE.Mesh(new THREE.BoxGeometry(0.7, 9.5, 0.7), deckMat); mast.position.y = 4.75;
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(7.2, 3.6), holoMat); panel.position.set(0, 7.6, 0.42);
    const frame = new THREE.Mesh(new THREE.BoxGeometry(7.5, 0.25, 0.25), idx % 2 === 0 ? cyanNeon : magNeon); frame.position.set(0, 9.45, 0.4);
    g.add(mast, panel, frame);
    root.add(g);
  });
}

function _buildGothicCatacombsBiome(THREE, root, groundHeightAt){
  // Obsidian stone circular crypt floor
  const stoneMat = new THREE.MeshStandardMaterial({ color: 0x14101a, roughness: 0.78, metalness: 0.08 });
  const floor = new THREE.Mesh(new THREE.CylinderGeometry(22, 23, 0.3, 40), stoneMat);
  floor.position.y = 0.08;
  floor.receiveShadow = true;
  root.add(floor);

  // 12 InstancedMesh carved Gothic crypt columns at r=12.5
  const colMat = new THREE.MeshStandardMaterial({ color: 0x1b1622, roughness: 0.72 });
  const cols = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.55, 0.7, 6.5, 7), colMat, 12);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < 12; i++){
    const a = (i / 12) * Math.PI * 2;
    m4.setPosition(Math.cos(a) * 12.5, 3.25, Math.sin(a) * 12.5);
    cols.setMatrixAt(i, m4);
  }
  cols.instanceMatrix.needsUpdate = true;
  cols.castShadow = true;
  root.add(cols);

  // Warm flickering orange/crimson brazier flames on columns (InstancedMesh spheres)
  const brazMat = new THREE.MeshBasicMaterial({ color: 0xff5a1f });
  const braz = new THREE.InstancedMesh(new THREE.SphereGeometry(0.32, 8, 6), brazMat, 12);
  for (let i = 0; i < 12; i++){
    const a = (i / 12) * Math.PI * 2;
    m4.setPosition(Math.cos(a) * 12.5, 6.9, Math.sin(a) * 12.5);
    braz.setMatrixAt(i, m4);
  }
  braz.instanceMatrix.needsUpdate = true;
  root.add(braz);

  // Central Sunken Rift Amethyst Obelisk at (0, y, -11.5)
  const obelisk = new THREE.Group();
  obelisk.position.set(0, groundHeightAt(0, -11.5), -11.5);
  const plinth = new THREE.Mesh(new THREE.BoxGeometry(2.2, 1.1, 2.2), stoneMat);
  plinth.position.y = 0.55;
  const gem = new THREE.Mesh(new THREE.OctahedronGeometry(1.5), new THREE.MeshStandardMaterial({ color: 0x7c3aed, roughness: 0.28, metalness: 0.55, emissive: 0x4c1d95 }));
  gem.position.y = 3.1;
  const glow = new THREE.PointLight(0xa855f7, 2.1, 26);
  glow.position.y = 3.4;
  obelisk.add(plinth, gem, glow);
  root.add(obelisk);

  // Low-hanging purple-slate crypt fog glow discs
  const fogMat = new THREE.MeshBasicMaterial({ color: 0x3b2a4d, transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide });
  for (let i = 0; i < 5; i++){
    const a = (i / 5) * Math.PI * 2 + 0.6;
    const d = new THREE.Mesh(new THREE.CircleGeometry(6.5, 20), fogMat);
    d.rotation.x = -Math.PI / 2;
    d.position.set(Math.cos(a) * 15, 0.45 + i * 0.2, Math.sin(a) * 15);
    root.add(d);
  }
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

    # 3. All 4 biomes + racing checkpoints + boost pads + rival + zen rituals present & lightweight (< 50 KB)
    content_ok = (
        len(js) < 50000
        and "_buildHighFantasyEnhancements" in js
        and "_buildModernRacingBiome" in js
        and "_buildZenHistoricalBiome" in js
        and "_buildCyberpunkSciFiBiome" in js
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
