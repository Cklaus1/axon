#!/usr/bin/env python3
"""CereWorld Blockbuster Maps & Multi-Zone Streaming Engine (All 8 Worlds).

Served at `/v1/media/vendor/cereworld_blockbuster_maps.js` and invoked by
`cereworld_three_pbr_renderer.py` right after `initAethergateFoundersLine`.

Upgrades every world's spatial scale, sightlines, PBR grounding, sculpted GLBs,
60 FPS instanced foliage/architecture, distance chunk culling, and fast-travel
atlas to match its Story Bible and CereLegends graph:
  - sunset_speedway    : ~2.24 km closed coastal Catmull-Rom spline circuit
                         (elevation crests, ocean overlook, illuminated rock
                         tunnel, tight 3rd hairpin, kerbs, guardrails, 4 GLB
                         AI rival cars, 6 fast-travel sector points).
  - neon_harbor        : ~2.5 km^2, 4 streamed cyberpunk districts + wet neon
                         boulevards + 6 animated GLB hover-traffic spinners.
  - sunken_catacombs   : ~2.2 km^2, 4 subterranean depths + vaulted dark Gothic
                         stone cavern ceiling dome (zero open sky!) + bridges.
  - founders_campus    : ~2.4 km^2, 4 walkable Venture City quarters + coastal
                         waterfront + sunlit glass skyline ring + boulevards.
  - aethergate_frontier: ~2.6 km^2, outer 140m-350m valley paved roads, bridges,
                         wilderness watchtowers, cottages, pine ridges & signposts.
  - zen_sanctuary      : ~0.4 km^2, 9 Bible shrines along a winding 200m stone-
                         lantern bamboo & cliffside waterfall overlook trail.
  - chat_sandbox       : r = 90-120m tightly framed twilight cherry-blossom
                         grove, lantern arches & wooden stargazing decks.
  - taste_arena        : r = 80-100m 4-tiered stone amphitheater stands, inlaid
                         mosaic floor, brazier columns & trophy pavilions.
"""
from __future__ import annotations

_BLOCKBUSTER_MAPS_JS = r"""
// === CereWorld Blockbuster Maps & Multi-Zone Streaming Engine (All 8 Worlds) ===

function _makeSoftRadialTex(THREE) {
  const cv = document.createElement('canvas');
  cv.width = 64; cv.height = 64;
  const g = cv.getContext('2d');
  const grad = g.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0.0, 'rgba(255,255,255,0.96)');
  grad.addColorStop(0.45, 'rgba(255,255,255,0.48)');
  grad.addColorStop(1.0, 'rgba(255,255,255,0.0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function _makeAsphaltRibbonTex(THREE) {
  const cv = document.createElement('canvas');
  cv.width = 256; cv.height = 512;
  const g = cv.getContext('2d');
  g.fillStyle = '#171c26';
  g.fillRect(0, 0, 256, 512);
  // Subtle aggregate grain + dark racing-line tire rubber grooves
  for (let i = 0; i < 4200; i++) {
    const x = (i * 97) % 256;
    const y = (i * 193) % 512;
    const v = 18 + ((i * 29) % 24);
    g.fillStyle = `rgb(${v},${v + 2},${v + 6})`;
    g.fillRect(x, y, 2, 2);
  }
  g.fillStyle = 'rgba(8,10,14,0.42)';
  g.fillRect(58, 0, 34, 512);
  g.fillRect(164, 0, 34, 512);
  // Crisp white track-edge shoulder lines
  g.fillStyle = '#e5e9f0';
  g.fillRect(10, 0, 8, 512);
  g.fillRect(238, 0, 8, 512);
  // Dashed warm amber center guide line
  g.fillStyle = 'rgba(251,191,36,0.72)';
  for (let y = 0; y < 512; y += 64) {
    g.fillRect(125, y + 8, 6, 30);
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 96);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function _makeKerbTex(THREE) {
  const cv = document.createElement('canvas');
  cv.width = 64; cv.height = 256;
  const g = cv.getContext('2d');
  for (let i = 0; i < 4; i++) {
    g.fillStyle = i % 2 === 0 ? '#dc2626' : '#f8fafc';
    g.fillRect(0, i * 64, 64, 64);
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 210);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function _makeCyberWindowTex(THREE, accentHex) {
  const cv = document.createElement('canvas');
  cv.width = 128; cv.height = 256;
  const g = cv.getContext('2d');
  g.fillStyle = '#0c1324';
  g.fillRect(0, 0, 128, 256);
  for (let row = 0; row < 28; row++) {
    for (let col = 0; col < 8; col++) {
      const h = ((row * 31 + col * 17) % 100);
      if (h < 52) {
        g.fillStyle = h < 18 ? accentHex : (h < 34 ? '#38bdf8' : '#fef08a');
        g.fillRect(6 + col * 15, 6 + row * 9, 10, 5);
      }
    }
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function _makeArenaMosaicTex(THREE) {
  const cv = document.createElement('canvas');
  cv.width = 512; cv.height = 512;
  const g = cv.getContext('2d');
  g.fillStyle = '#d8cbb4';
  g.fillRect(0, 0, 512, 512);
  // Radial travertine tiles + inlaid golden compass motif
  g.strokeStyle = 'rgba(120,96,68,0.35)';
  g.lineWidth = 3;
  for (let r = 36; r <= 240; r += 34) {
    g.beginPath(); g.arc(256, 256, r, 0, Math.PI * 2); g.stroke();
  }
  for (let a = 0; a < 16; a++) {
    const ang = (a / 16) * Math.PI * 2;
    g.beginPath();
    g.moveTo(256 + Math.cos(ang) * 36, 256 + Math.sin(ang) * 36);
    g.lineTo(256 + Math.cos(ang) * 246, 256 + Math.sin(ang) * 246);
    g.stroke();
  }
  g.strokeStyle = '#c89b3c';
  g.lineWidth = 8;
  g.beginPath(); g.arc(256, 256, 175, 0, Math.PI * 2); g.stroke();
  g.beginPath(); g.arc(256, 256, 95, 0, Math.PI * 2); g.stroke();
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function _buildRibbonGeometry(THREE, curve, segments, halfWidth, yOffset) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i <= segments; i++) {
    const u = i / segments;
    const pt = curve.getPointAt(u % 1);
    const tan = curve.getTangentAt(u % 1).normalize();
    const right = new THREE.Vector3().crossVectors(tan, up).normalize();
    const lx = pt.x - right.x * halfWidth;
    const ly = pt.y + yOffset;
    const lz = pt.z - right.z * halfWidth;
    const rx = pt.x + right.x * halfWidth;
    const ry = pt.y + yOffset;
    const rz = pt.z + right.z * halfWidth;
    positions.push(lx, ly, lz, rx, ry, rz);
    normals.push(0, 1, 0, 0, 1, 0);
    uvs.push(0, u, 1, u);
    if (i < segments) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, c, b, b, c, d);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

function _buildRailGeometry(THREE, curve, segments, lateralOffset, railY, railHalfH) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i <= segments; i++) {
    const u = i / segments;
    const pt = curve.getPointAt(u % 1);
    const tan = curve.getTangentAt(u % 1).normalize();
    const right = new THREE.Vector3().crossVectors(tan, up).normalize();
    const bx = pt.x + right.x * lateralOffset;
    const bz = pt.z + right.z * lateralOffset;
    const y0 = pt.y + railY - railHalfH;
    const y1 = pt.y + railY + railHalfH;
    positions.push(bx, y0, bz, bx, y1, bz);
    const nx = lateralOffset >= 0 ? -right.x : right.x;
    const nz = lateralOffset >= 0 ? -right.z : right.z;
    normals.push(nx, 0, nz, nx, 0, nz);
    uvs.push(u * 120, 0, u * 120, 1);
    if (i < segments) {
      const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
      indices.push(a, b, c, b, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

export function initBlockbusterMaps(ctx) {
  const { THREE, scene, camera, groundHeightAt, teleportPlayer, gltfLoader } = ctx || {};
  if (!THREE || !scene) return null;
  const worldId = String(ctx.worldId || (window.__cereGauntlet && window.__cereGauntlet.worldId) || 'aethergate_frontier');
  const texLoader = new THREE.TextureLoader();

  const _loadPbr = (file, rx, ry, srgb) => {
    const t = texLoader.load('/v1/media/files/' + file);
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(rx || 4, ry || 4);
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    return t;
  };

  const stoneMap = _loadPbr('pbr_stone_albedo_opt.jpg', 6, 6, true);
  const stoneNorm = _loadPbr('pbr_stone_normal.jpg', 6, 6, false);
  const woodMap = _loadPbr('pbr_wood_albedo_opt.jpg', 4, 4, true);
  const woodNorm = _loadPbr('pbr_wood_normal.jpg', 4, 4, false);
  const softParticleTex = _makeSoftRadialTex(THREE);

  const root = new THREE.Group();
  root.name = 'BlockbusterMapRoot_' + worldId;
  scene.add(root);

  const glbCache = new Map();
  const mountGlb = (glbName, x, y, z, targetHeight, rotY, targetGroup, tintHex) => {
    if (!gltfLoader || !glbName) return;
    const url = '/v1/media/files/' + glbName;
    const place = (proto) => {
      const clone = proto.clone(true);
      const box = new THREE.Box3().setFromObject(clone);
      const sz = new THREE.Vector3(); box.getSize(sz);
      const sc = sz.y > 0.05 ? (targetHeight / sz.y) : 1.0;
      clone.scale.setScalar(sc);
      const box2 = new THREE.Box3().setFromObject(clone);
      clone.position.set(x, y - box2.min.y, z);
      clone.rotation.y = rotY || 0;
      clone.userData.isSculptedGlb = true;
      clone.traverse((o) => {
        if (o.isMesh) {
          o.castShadow = true;
          o.receiveShadow = true;
          o.userData.isSculptedGlb = true;
          if (tintHex !== undefined && o.material && o.material.color) {
            o.material = o.material.clone();
            const c = o.material.color;
            // Tint primary body panels while keeping dark tires/glass intact
            if (c.r + c.g + c.b > 0.35) {
              o.material.color.setHex(tintHex);
              if ('clearcoat' in o.material) { o.material.clearcoat = 1.0; o.material.clearcoatRoughness = 0.08; }
            }
          }
        }
      });
      (targetGroup || root).add(clone);
    };
    if (glbCache.has(url)) { place(glbCache.get(url)); return; }
    try {
      gltfLoader.load(url, (gltf) => {
        if (!gltf || !gltf.scene) return;
        glbCache.set(url, gltf.scene);
        place(gltf.scene);
      }, undefined, () => {});
    } catch (_) {}
  };

  const gh = (x, z) => (typeof groundHeightAt === 'function' ? groundHeightAt(x, z) : 0);

  // Per-world metadata & streamed zone chunks for distance culling
  const chunks = []; // { group, cx, cz, cullDist }
  const animatedCallbacks = [];
  let zones = [{ id: 'main', name: 'Main District', center: [0, 0] }];
  let activeZone = 'main';
  let fastTravelPoints = [];
  let worldSizeM = 240;
  let playRadiusM = 110;
  let splineLenM = 0;

  const registerChunk = (group, cx, cz, cullDist) => {
    root.add(group);
    chunks.push({ group, cx, cz, cullDist: cullDist || 360 });
  };

  const hideLegacyObjects = (predicate) => {
    scene.traverse((obj) => {
      if (!obj || obj === root || obj === scene) return;
      // Never hide anything inside our own BlockbusterMapRoot
      let p = obj;
      while (p) { if (p === root) return; p = p.parent; }
      try {
        if (predicate(obj)) obj.visible = false;
      } catch (_) {}
    });
  };

  // Helper to mount a carved glowing fast-travel signpost at a landmark
  const addFastTravelSignpost = (parent, x, z, accentHex) => {
    const y = gh(x, z);
    const g = new THREE.Group();
    g.position.set(x, y, z);
    const post = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.24, 2.8, 8),
      new THREE.MeshStandardMaterial({ color: 0x3b4252, map: stoneMap, normalMap: stoneNorm, roughness: 0.72, metalness: 0.25 })
    );
    post.position.y = 1.4;
    const crystal = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.32, 0),
      new THREE.MeshStandardMaterial({ color: accentHex, emissive: accentHex, emissiveIntensity: 1.6, roughness: 0.2, metalness: 0.4 })
    );
    crystal.position.y = 3.15;
    g.add(post, crystal);
    parent.add(g);
    animatedCallbacks.push((dt, t) => { crystal.rotation.y = t * 1.4; crystal.position.y = 3.15 + Math.sin(t * 2.5) * 0.14; });
  };

  // =========================================================================
  // 1. SUNSET SPEEDWAY (~2.24 km Closed Coastal Catmull-Rom Spline Circuit)
  // =========================================================================
  if (worldId === 'sunset_speedway') {
    worldSizeM = 1200;
    playRadiusM = 580;

    // Hide the legacy 30m donut ring, stray yellow vertical event beacon, cyan sanctum ring & medieval castles
    hideLegacyObjects((obj) => {
      const nm = String(obj.name || '').toLowerCase();
      if (nm.includes('castle') || nm.includes('keep') || nm.includes('sanctum') || nm.includes('eventbeacon') || nm.includes('crystal')) return true;
      if (obj.isMesh && obj.geometry) {
        const gt = obj.geometry.type;
        if (gt === 'RingGeometry' && obj.geometry.parameters && obj.geometry.parameters.innerRadius >= 20 && obj.geometry.parameters.outerRadius <= 42) return true;
        // Stray tall glowing vertical laser pillar
        if (gt === 'CylinderGeometry' && obj.geometry.parameters && obj.geometry.parameters.height >= 12 && obj.geometry.parameters.radiusTop <= 1.2 && obj.material && obj.material.transparent) return true;
      }
      return false;
    });

    // 20-point closed Catmull-Rom coastal circuit (~2,240m arc length!)
    // Passes directly through (0, 0.08, 0) heading -Z so spawn Crimson GT sits squarely on the Pit Straight!
    const rawPts = [
      [0,   0.10,  65],  // Pit entry straight
      [0,   0.10,   0],  // Start / Finish Grid (right at spawn!)
      [0,   0.10, -75],  // Start/Finish Gantry & Turn 1 braking zone
      [35,  0.80,-165],  // Turn 1 wide coastal sweeper
      [135, 4.50,-225],  // Climbing toward Pacific bluff
      [250, 11.5,-205],  // Pacific Ocean Overlook Crest (+11.5m!)
      [335, 14.2,-110],  // Cliffside S-Curve Entry (+14.2m!)
      [350, 12.0,  15],  // Cliffside S-Curve Apex
      [300, 8.50, 130],  // Fast coastal sweep descending
      [225, 5.20, 230],  // Tunnel approach
      [110, 3.40, 295],  // Coastal Rock Tunnel West-Bound Entry
      [-10, 3.20, 310],  // Mid-Tunnel (illuminated rib vault)
      [-125,3.80, 290],  // Tunnel Exit into Canyon
      [-230,6.20, 235],  // Approach to Tight 3rd Hairpin
      [-285,7.00, 160],  // Tight 3rd Hairpin Apex (170° switchback!)
      [-200,4.80, 120],  // Hairpin Exit Acceleration
      [-145,2.40,  45],  // Backstretch Chicane Left
      [-170,1.20, -60],  // Backstretch Chicane Right
      [-105,0.35,-115],  // Stadium Section Sweeper
      [-30, 0.12, 120],  // Final Corner onto Pit Straight
    ];
    const ctrlPts = rawPts.map(([x, y, z]) => new THREE.Vector3(x, y, z));
    const curve = new THREE.CatmullRomCurve3(ctrlPts, true, 'catmullrom', 0.42);
    splineLenM = Math.round(curve.getLength());

    // Pre-sample 360 points for O(1)-fast nearest-point track projection
    const SAMPLE_N = 360;
    const sampledPts = [];
    const sampledTans = [];
    for (let i = 0; i < SAMPLE_N; i++) {
      const u = i / SAMPLE_N;
      sampledPts.push(curve.getPointAt(u));
      sampledTans.push(curve.getTangentAt(u).normalize());
    }

    const projectPoint = (pos) => {
      let bestIdx = 0;
      let bestD2 = Infinity;
      for (let i = 0; i < SAMPLE_N; i++) {
        const sp = sampledPts[i];
        const dx = pos.x - sp.x;
        const dz = pos.z - sp.z;
        const d2 = dx * dx + dz * dz;
        if (d2 < bestD2) { bestD2 = d2; bestIdx = i; }
      }
      const pt = sampledPts[bestIdx];
      const tan = sampledTans[bestIdx];
      return { t: bestIdx / SAMPLE_N, point: pt, tangent: tan, distance: Math.sqrt(bestD2), y: pt.y };
    };

    window.__cereSpeedwaySpline = { curve, projectPoint, length: splineLenM, halfWidth: 7.5 };

    // Continuous 15m-wide motorsport asphalt ribbon + red/white FIA kerbs + Armco guardrails
    const asphaltTex = _makeAsphaltRibbonTex(THREE);
    const asphaltMat = new THREE.MeshStandardMaterial({ map: asphaltTex, roughness: 0.72, metalness: 0.12 });
    const trackRibbon = new THREE.Mesh(_buildRibbonGeometry(THREE, curve, 360, 7.6, 0.06), asphaltMat);
    trackRibbon.name = 'SunsetSpeedway_2240m_SplineAsphalt';
    trackRibbon.receiveShadow = true;
    root.add(trackRibbon);

    const kerbTex = _makeKerbTex(THREE);
    const kerbMat = new THREE.MeshStandardMaterial({ map: kerbTex, roughness: 0.65, metalness: 0.08 });
    const innerKerb = new THREE.Mesh(_buildRibbonGeometry(THREE, curve, 360, 8.6, 0.04), kerbMat);
    innerKerb.receiveShadow = true;
    root.add(innerKerb);

    const railMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.35, metalness: 0.78, side: THREE.DoubleSide });
    root.add(new THREE.Mesh(_buildRailGeometry(THREE, curve, 300, -9.2, 0.68, 0.34), railMat));
    root.add(new THREE.Mesh(_buildRailGeometry(THREE, curve, 300,  9.2, 0.68, 0.34), railMat));

    // Elevated coastal viaduct concrete piers wherever track climbs > 1.0m
    const pierMat = new THREE.MeshStandardMaterial({ color: 0x64748b, map: stoneMap, normalMap: stoneNorm, roughness: 0.85 });
    const pierGeo = new THREE.BoxGeometry(11.5, 1.0, 2.2);
    const pierPositions = [];
    for (let i = 0; i < SAMPLE_N; i += 6) {
      const p = sampledPts[i];
      if (p.y > 0.9) pierPositions.push({ p, tan: sampledTans[i] });
    }
    if (pierPositions.length) {
      const pierInst = new THREE.InstancedMesh(pierGeo, pierMat, pierPositions.length);
      const dm = new THREE.Object3D();
      pierPositions.forEach(({ p, tan }, idx) => {
        dm.position.set(p.x, p.y * 0.5 - 1.5, p.z);
        dm.rotation.set(0, Math.atan2(tan.x, tan.z), 0);
        dm.scale.set(1, p.y + 3.2, 1);
        dm.updateMatrix();
        pierInst.setMatrixAt(idx, dm.matrix);
      });
      pierInst.instanceMatrix.needsUpdate = true;
      root.add(pierInst);
    }

    // Golden-Hour Pacific Ocean plane sweeping around the eastern & southern coastal cliffs
    const oceanMat = new THREE.MeshStandardMaterial({
      color: 0x0c4a6e, emissive: 0x1e3a5f, emissiveIntensity: 0.25,
      roughness: 0.14, metalness: 0.72,
    });
    const ocean = new THREE.Mesh(new THREE.PlaneGeometry(1800, 1400), oceanMat);
    ocean.rotation.x = -Math.PI / 2;
    ocean.position.set(520, -2.4, 260);
    ocean.name = 'SunsetSpeedway_PacificOcean';
    root.add(ocean);

    // 95m Illuminated Coastal Rock Tunnel along u = 0.49..0.60 (points 10..12)
    const tunnelGroup = new THREE.Group();
    tunnelGroup.name = 'SunsetSpeedway_CoastalTunnel';
    const tunArchMat = new THREE.MeshStandardMaterial({ color: 0x333c4a, map: stoneMap, normalMap: stoneNorm, roughness: 0.88, side: THREE.DoubleSide });
    const tunLightMat = new THREE.MeshBasicMaterial({ color: 0xffb347 });
    const tunGeo = new THREE.CylinderGeometry(10.5, 10.5, 8.2, 16, 1, true, 0, Math.PI);
    const stripGeo = new THREE.BoxGeometry(0.45, 0.22, 6.0);
    for (let u = 0.49; u <= 0.61; u += 0.0085) {
      const pt = curve.getPointAt(u);
      const tan = curve.getTangentAt(u).normalize();
      const yaw = Math.atan2(tan.x, tan.z);
      const seg = new THREE.Mesh(tunGeo, tunArchMat);
      seg.position.set(pt.x, pt.y + 0.2, pt.z);
      seg.rotation.set(Math.PI / 2, 0, -yaw);
      tunnelGroup.add(seg);
      const strip = new THREE.Mesh(stripGeo, tunLightMat);
      strip.position.set(pt.x, pt.y + 9.2, pt.z);
      strip.rotation.y = yaw;
      tunnelGroup.add(strip);
    }
    root.add(tunnelGroup);

    // Sculpted Motorsport Architecture GLBs (Start Gantry, Grandstands, Pit Garages, Palms)
    mountGlb('speedway_start_gantry_3d.glb', 0, 0.1, -18, 9.5, 0, root);
    mountGlb('speedway_grandstand_3d.glb', 19, 0.1, -24, 12.5, -Math.PI / 2, root);
    mountGlb('speedway_grandstand_3d.glb', 19, 0.1, 18, 12.5, -Math.PI / 2, root);
    mountGlb('speedway_pit_garage_3d.glb', -19, 0.1, -18, 7.5, Math.PI / 2, root);
    mountGlb('speedway_pit_garage_3d.glb', -19, 0.1, 16, 7.5, Math.PI / 2, root);
    // Hairpin grandstand overlooking Tight 3rd Hairpin
    mountGlb('speedway_grandstand_3d.glb', -305, 6.8, 160, 13.0, Math.PI / 2, root);
    // Coastal palm accents near paddock & Turn 1
    const palmSpots = [[15, -48], [15, 48], [45, -120], [-14, -68], [220, -200], [-255, 190], [-155, -35]];
    palmSpots.forEach(([px, pz], idx) => mountGlb('speedway_palm_tree_3d.glb', px, 0, pz, 9.5 + (idx % 3) * 1.4, idx * 0.9, root));

    // Instanced Stadium Floodlight Masts around the 2.24 km circuit (1 draw call!)
    const poleCount = 48;
    const poleInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.16, 0.28, 12.5, 6),
      new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.45, metalness: 0.7 }),
      poleCount
    );
    const lampInst = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1.8, 0.5, 0.6),
      new THREE.MeshBasicMaterial({ color: 0xffe4a0 }),
      poleCount
    );
    const dm = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    for (let i = 0; i < poleCount; i++) {
      const u = i / poleCount;
      const pt = curve.getPointAt(u);
      const tan = curve.getTangentAt(u).normalize();
      const right = new THREE.Vector3().crossVectors(tan, up).normalize();
      const side = i % 2 === 0 ? 11.2 : -11.2;
      const lx = pt.x + right.x * side;
      const lz = pt.z + right.z * side;
      dm.position.set(lx, pt.y + 6.2, lz);
      dm.rotation.set(0, Math.atan2(tan.x, tan.z), 0);
      dm.scale.set(1, 1, 1);
      dm.updateMatrix();
      poleInst.setMatrixAt(i, dm.matrix);
      dm.position.set(lx - right.x * (side > 0 ? 1.0 : -1.0), pt.y + 12.4, lz - right.z * (side > 0 ? 1.0 : -1.0));
      dm.updateMatrix();
      lampInst.setMatrixAt(i, dm.matrix);
    }
    poleInst.instanceMatrix.needsUpdate = true;
    lampInst.instanceMatrix.needsUpdate = true;
    root.add(poleInst, lampInst);

    // 4 Animated Sculpted GLB AI Rival Race Cars racing along the 2.24 km spline!
    const rivalColors = [0x1d4ed8, 0x059669, 0xd97706, 0xe2e8f0];
    const rivals = [];
    for (let r = 0; r < 4; r++) {
      const rg = new THREE.Group();
      rg.name = 'SpeedwayRivalCar_' + r;
      root.add(rg);
      mountGlb('crimson_coupe_hero.glb', 0, 0, 0, 1.48, 0, rg, rivalColors[r]);
      rivals.push({ group: rg, u: (0.04 + r * 0.23) % 1, speed: 0.018 + r * 0.0022, lane: (r % 2 === 0 ? -2.8 : 2.8) });
    }
    animatedCallbacks.push((dt) => {
      const step = Math.min(dt || 0.016, 0.05);
      for (const rv of rivals) {
        rv.u = (rv.u + rv.speed * step) % 1;
        const pt = curve.getPointAt(rv.u);
        const tan = curve.getTangentAt(rv.u).normalize();
        const right = new THREE.Vector3().crossVectors(tan, up).normalize();
        rv.group.position.set(pt.x + right.x * rv.lane, pt.y + 0.08, pt.z + right.z * rv.lane);
        rv.group.lookAt(
          rv.group.position.x + tan.x * 10,
          rv.group.position.y + tan.y * 10,
          rv.group.position.z + tan.z * 10
        );
      }
    });

    zones = [
      { id: 'sector_1_pit_straight', name: 'Sector 1: Pit Straight & Grid', center: [0, 0] },
      { id: 'sector_2_pacific_bluff', name: 'Sector 2: Pacific Cliff S-Curves', center: [285, -165] },
      { id: 'sector_3_coastal_tunnel', name: 'Sector 3: Coastal Rock Tunnel', center: [40, 305] },
      { id: 'sector_4_third_hairpin', name: 'Sector 4: Tight 3rd Hairpin', center: [-275, 160] },
    ];
    activeZone = zones[0].id;
    fastTravelPoints = [
      { id: 'ft_grid', name: 'Start / Finish Grid', pos: [0, 0] },
      { id: 'ft_t1', name: 'Turn 1 Grandstands', pos: [20, -130] },
      { id: 'ft_cliff', name: 'Pacific Cliff Overlook', pos: [285, -165] },
      { id: 'ft_tunnel', name: 'Coastal Tunnel Portal', pos: [115, 295] },
      { id: 'ft_hairpin', name: 'Tight 3rd Hairpin', pos: [-275, 160] },
      { id: 'ft_chicane', name: 'Backstretch Chicane', pos: [-155, -20] },
    ];
  }

  // =========================================================================
  // 2. NEON HARBOR (~2.5 km^2, 4 Streamed Cyberpunk Districts + Hover Traffic)
  // =========================================================================
  else if (worldId === 'neon_harbor') {
    worldSizeM = 1600;
    playRadiusM = 780;

    // Hide bright white street patch / over-bright utility puddles near spawn
    hideLegacyObjects((obj) => {
      const nm = String(obj.name || '').toLowerCase();
      if (nm.includes('puddle') && obj.isMesh && obj.material && obj.material.opacity > 0.35) return true;
      if (obj.isMesh && obj.geometry && obj.geometry.type === 'CircleGeometry' && obj.position && obj.position.length() < 45 && obj.material && obj.material.color && (obj.material.color.r > 0.65 && obj.material.color.g > 0.65 && obj.material.color.b > 0.65)) return true;
      return false;
    });

    // Dark wet obsidian harbor asphalt deck covering the full 4-district basin
    const wetDeckMat = new THREE.MeshStandardMaterial({
      color: 0x0b1020, normalMap: stoneNorm, roughness: 0.18, metalness: 0.68,
    });
    const wetDeck = new THREE.Mesh(new THREE.PlaneGeometry(900, 900), wetDeckMat);
    wetDeck.rotation.x = -Math.PI / 2;
    wetDeck.position.set(0, -0.04, -120);
    wetDeck.receiveShadow = true;
    root.add(wetDeck);

    // Glowing cyan/magenta connecting neon boulevards linking all 4 districts
    const blvdSegments = [
      [[0, 0], [-160, -140]], [[0, 0], [160, -160]],
      [[-160, -140], [0, -300]], [[160, -160], [0, -300]], [[0, 0], [0, -300]],
    ];
    const cyanLineMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
    const magLineMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e });
    blvdSegments.forEach(([a, b], idx) => {
      const dx = b[0] - a[0], dz = b[1] - a[1];
      const len = Math.hypot(dx, dz);
      const yaw = Math.atan2(dx, dz);
      const mx = (a[0] + b[0]) * 0.5, mz = (a[1] + b[1]) * 0.5;
      const strip = new THREE.Mesh(new THREE.PlaneGeometry(0.45, len), idx % 2 === 0 ? cyanLineMat : magLineMat);
      strip.rotation.set(-Math.PI / 2, 0, -yaw);
      strip.position.set(mx, 0.04, mz);
      root.add(strip);
    });

    // Instanced backlit Cyberpunk Megatower Skyline (48 towers framing all 4 districts — 1 draw call!)
    const winTex = _makeCyberWindowTex(THREE, '#f43f5e');
    const towerMat = new THREE.MeshStandardMaterial({
      map: winTex, emissiveMap: winTex, emissive: 0xffffff, emissiveIntensity: 0.72,
      roughness: 0.32, metalness: 0.65,
    });
    const towerInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), towerMat, 48);
    const dm = new THREE.Object3D();
    for (let i = 0; i < 48; i++) {
      const ang = (i / 48) * Math.PI * 2;
      const rad = 115 + (i % 4) * 68;
      const tx = Math.cos(ang) * rad;
      const tz = -120 + Math.sin(ang) * rad;
      const th = 38 + ((i * 23) % 72);
      const tw = 12 + ((i * 7) % 14);
      dm.position.set(tx, th * 0.5 - 0.5, tz);
      dm.rotation.set(0, (i % 4) * (Math.PI / 4), 0);
      dm.scale.set(tw, th, tw);
      dm.updateMatrix();
      towerInst.setMatrixAt(i, dm.matrix);
    }
    towerInst.instanceMatrix.needsUpdate = true;
    root.add(towerInst);

    // 4 Streamed Cyberpunk District Chunks with Sculpted GLBs
    const d1 = new THREE.Group(); d1.name = 'District_HarborPier';
    mountGlb('neon_street_arch_3d.glb', 0, 0, -24, 9.2, 0, d1);
    mountGlb('neon_ramen_kiosk_3d.glb', -15, 0, -14, 5.4, 0.35, d1);
    mountGlb('cyber_vending_prop.glb', 12, 0, -10, 2.8, -0.4, d1);
    mountGlb('kuro_chef_npc.glb', -11, 0, -8, 1.78, 0.3, d1);
    mountGlb('nyx_cyber_hero.glb', 9.5, 0, -7, 1.76, -0.45, d1);
    addFastTravelSignpost(d1, 8, -18, 0x22d3ee);
    registerChunk(d1, 0, 0, 420);

    const d2 = new THREE.Group(); d2.name = 'District_UndercityMarket';
    mountGlb('neon_cyber_clinic_3d.glb', -160, 0, -148, 8.8, 0.25, d2);
    mountGlb('neon_harbor_market_stall.glb', -148, 0, -134, 4.6, -0.3, d2);
    mountGlb('neon_harbor_artisan_kiosk.glb', -172, 0, -132, 4.8, 0.4, d2);
    mountGlb('dr_sera_clinic_npc.glb', -156, 0, -138, 1.76, 0.2, d2);
    mountGlb('detective_vance_npc.glb', -164, 0, -136, 1.82, -0.25, d2);
    addFastTravelSignpost(d2, -160, -130, 0xf43f5e);
    registerChunk(d2, -160, -140, 380);

    const d3 = new THREE.Group(); d3.name = 'District_MegatowerSpine';
    mountGlb('neon_megatower_3d.glb', 160, 0, -172, 34.0, 0, d3);
    mountGlb('neon_harbor_grand_archway.glb', 160, 0, -145, 10.5, 0, d3);
    mountGlb('cyber_mech_boss.glb', 160, 0, -158, 4.2, 0, d3);
    addFastTravelSignpost(d3, 160, -142, 0xa855f7);
    registerChunk(d3, 160, -160, 420);

    const d4 = new THREE.Group(); d4.name = 'District_OrbitalSpire';
    mountGlb('neon_harbor_spire_tower.glb', 0, 0, -318, 36.0, 0, d4);
    mountGlb('neon_harbor_showcase_centerpiece.glb', 0, 0, -296, 6.2, 0, d4);
    mountGlb('echo_synth_npc.glb', 6, 0, -290, 1.76, -0.4, d4);
    addFastTravelSignpost(d4, -8, -288, 0x38bdf8);
    registerChunk(d4, 0, -300, 450);

    // 6 Animated GLB Hover-Traffic Spinners cruising overhead between districts!
    const spinners = [];
    for (let s = 0; s < 6; s++) {
      const sg = new THREE.Group();
      root.add(sg);
      mountGlb('spinner9_flying_car.glb', 0, 0, 0, 1.85, 0, sg);
      spinners.push({ g: sg, rad: 48 + s * 32, h: 14 + (s % 3) * 7, spd: 0.22 + (s % 3) * 0.09, phase: s * 1.05 });
    }
    animatedCallbacks.push((dt, t) => {
      for (const sp of spinners) {
        const a = t * sp.spd + sp.phase;
        const x = Math.cos(a) * sp.rad;
        const z = -95 + Math.sin(a) * sp.rad;
        sp.g.position.set(x, sp.h + Math.sin(t * 1.8 + sp.phase) * 0.8, z);
        sp.g.rotation.y = -a;
      }
    });

    zones = [
      { id: 'zone_1_harbor_pier', name: 'District 1: Harbor Pier & Ramen Alley', center: [0, 0] },
      { id: 'zone_2_undercity_market', name: 'District 2: Undercity Rain Market', center: [-160, -140] },
      { id: 'zone_3_megatower_spine', name: 'District 3: Neon Megatower Spine', center: [160, -160] },
      { id: 'zone_4_orbital_spire', name: 'District 4: Orbital Spire Concourse', center: [0, -300] },
    ];
    activeZone = zones[0].id;
    fastTravelPoints = [
      { id: 'ft_pier', name: 'Harbor Pier', pos: [0, 0] },
      { id: 'ft_ramen', name: 'Kuro Ramen Alley', pos: [-12, -10] },
      { id: 'ft_clinic', name: 'Undercity Clinic', pos: [-160, -134] },
      { id: 'ft_market', name: 'Rain Market Arcade', pos: [-148, -130] },
      { id: 'ft_spine', name: 'Megatower Spine', pos: [160, -144] },
      { id: 'ft_mech', name: 'Spine Mech Plaza', pos: [160, -155] },
      { id: 'ft_spire', name: 'Orbital Spire Deck', pos: [0, -290] },
      { id: 'ft_skybridge', name: 'North Skybridge', pos: [0, -155] },
    ];
  }

  // =========================================================================
  // 3. SUNKEN RIFT CATACOMBS (~2.2 km^2, 4 Depths + Vaulted Cavern Dome!)
  // =========================================================================
  else if (worldId === 'sunken_catacombs') {
    worldSizeM = 1480;
    playRadiusM = 700;

    // Eliminate open starry blue sky AND hide stray floating orange crates in the outer void
    scene.background = new THREE.Color(0x09050f);
    scene.fog = new THREE.FogExp2(0x140b1c, 0.0048);
    hideLegacyObjects((obj) => {
      const nm = String(obj.name || '').toLowerCase();
      if (nm.includes('sky') || nm.includes('star') || nm.includes('cloud') || nm.includes('horizon')) return true;
      if (obj.isMesh && obj.geometry && obj.geometry.type === 'BoxGeometry') {
        const d = Math.hypot(obj.position.x || 0, obj.position.z || 0);
        if (d > 28 && (obj.position.y || 0) > 0.45 && obj.geometry.parameters && obj.geometry.parameters.width < 3.0) return true;
      }
      return false;
    });

    // Colossal Vaulted Dark Gothic Stone Cavern Ceiling Dome (ZERO open sky from any angle!)
    const vaultMat = new THREE.MeshStandardMaterial({
      color: 0x261d2e, map: stoneMap, normalMap: stoneNorm,
      roughness: 0.94, metalness: 0.08, side: THREE.BackSide,
    });
    const cavernDome = new THREE.Mesh(
      new THREE.SphereGeometry(390, 32, 20, 0, Math.PI * 2, 0, Math.PI * 0.56),
      vaultMat
    );
    cavernDome.position.set(0, -18, -110);
    cavernDome.name = 'SunkenCatacombs_VaultedCavernCeiling';
    root.add(cavernDome);

    // Overhead Gothic Stone Vault Ribs spanning across the Upper Nave
    const ribMat = new THREE.MeshStandardMaterial({ color: 0x3b3146, map: stoneMap, normalMap: stoneNorm, roughness: 0.88 });
    for (let z = 25; z >= -260; z -= 38) {
      const rib = new THREE.Mesh(new THREE.TorusGeometry(26, 1.4, 8, 28, Math.PI), ribMat);
      rib.position.set(0, 0, z);
      root.add(rib);
    }

    // Torchlit stone causeways linking all 4 subterranean depths
    const bridgeMat = new THREE.MeshStandardMaterial({ color: 0x4b4254, map: stoneMap, normalMap: stoneNorm, roughness: 0.86 });
    const causeways = [
      [0, -135, 9.5, 270, 0],
      [-75, -60, 8.0, 175, Math.atan2(-150, -120)],
      [75, -60, 8.0, 175, Math.atan2(150, -120)],
    ];
    causeways.forEach(([cx, cz, w, l, rot]) => {
      const b = new THREE.Mesh(new THREE.BoxGeometry(w, 0.6, l), bridgeMat);
      b.position.set(cx, -0.18, cz);
      b.rotation.y = rot;
      b.receiveShadow = true;
      root.add(b);
    });

    // 4 Interconnected Subterranean Depth Chunks
    const z1 = new THREE.Group(); z1.name = 'Depth1_UpperNave';
    mountGlb('catacomb_ruined_arch_3d.glb', 0, 0, -22, 9.5, 0, z1);
    mountGlb('catacomb_gothic_pillar_3d.glb', -10, 0, -10, 8.2, 0.2, z1);
    mountGlb('catacomb_gothic_pillar_3d.glb', 10, 0, -10, 8.2, -0.2, z1);
    mountGlb('catacomb_iron_brazier_3d.glb', -6.5, 0, -6, 2.4, 0, z1);
    mountGlb('catacomb_iron_brazier_3d.glb', 6.5, 0, -6, 2.4, 0, z1);
    addFastTravelSignpost(z1, 9, -18, 0xf97316);
    registerChunk(z1, 0, 0, 380);

    const z2 = new THREE.Group(); z2.name = 'Depth2_FloodedOssuary';
    const canal = new THREE.Mesh(
      new THREE.CircleGeometry(55, 36),
      new THREE.MeshStandardMaterial({ color: 0x0b2a3c, emissive: 0x083344, emissiveIntensity: 0.35, roughness: 0.12, metalness: 0.72 })
    );
    canal.rotation.x = -Math.PI / 2;
    canal.position.set(-150, -0.22, -120);
    z2.add(canal);
    mountGlb('cedar_river_skiff.glb', -144, -0.1, -116, 1.5, 0.5, z2);
    mountGlb('catacomb_ruined_arch_3d.glb', -150, 0, -135, 9.0, 0.3, z2);
    addFastTravelSignpost(z2, -150, -112, 0x38bdf8);
    registerChunk(z2, -150, -120, 380);

    const z3 = new THREE.Group(); z3.name = 'Depth3_EmberCisterns';
    const magma = new THREE.Mesh(
      new THREE.CircleGeometry(50, 36),
      new THREE.MeshStandardMaterial({ color: 0xc2410c, emissive: 0xea580c, emissiveIntensity: 1.1, roughness: 0.45 })
    );
    magma.rotation.x = -Math.PI / 2;
    magma.position.set(150, -0.45, -120);
    z3.add(magma);
    mountGlb('catacomb_altar_3d.glb', 150, 0, -126, 4.4, 0, z3);
    mountGlb('ash_peddler_npc.glb', 144, 0, -116, 1.78, 0.4, z3);
    addFastTravelSignpost(z3, 150, -108, 0xf59e0b);
    registerChunk(z3, 150, -120, 380);

    const z4 = new THREE.Group(); z4.name = 'Depth4_AbyssalVault';
    mountGlb('sunken_catacombs_grand_archway.glb', 0, 0, -245, 12.0, 0, z4);
    mountGlb('catacomb_bell_boss.glb', 0, 0, -270, 5.2, 0, z4);
    mountGlb('boss_sentinel_3d.glb', -14, 0, -264, 3.8, 0.35, z4);
    mountGlb('sunken_catacombs_spire_tower.glb', 0, 0, -295, 26.0, 0, z4);
    addFastTravelSignpost(z4, 12, -252, 0xa855f7);
    registerChunk(z4, 0, -270, 420);

    zones = [
      { id: 'zone_1_upper_nave', name: 'Depth 1: Upper Nave & Torch Colonnade', center: [0, 0] },
      { id: 'zone_2_flooded_ossuary', name: 'Depth 2: Flooded Ossuary Canals', center: [-150, -120] },
      { id: 'zone_3_ember_cisterns', name: 'Depth 3: Ember Cisterns Viaduct', center: [150, -120] },
      { id: 'zone_4_abyssal_vault', name: 'Depth 4: Abyssal Vault Sanctum', center: [0, -270] },
    ];
    activeZone = zones[0].id;
    fastTravelPoints = [
      { id: 'ft_nave', name: 'Upper Nave Entry', pos: [0, 0] },
      { id: 'ft_ossuary', name: 'Flooded Ossuary Pier', pos: [-150, -114] },
      { id: 'ft_cisterns', name: 'Ember Cisterns Altar', pos: [150, -114] },
      { id: 'ft_vault', name: 'Abyssal Vault Gate', pos: [0, -250] },
    ];
  }

  // =========================================================================
  // 4. VENTURE CITY (`founders_campus`, ~2.4 km^2, 4 Walkable Quarters)
  // =========================================================================
  else if (worldId === 'founders_campus') {
    worldSizeM = 1550;
    playRadiusM = 740;

    // Distant sunlit coastal skyline ring + bay water so zero bare yellow hills show
    const bay = new THREE.Mesh(
      new THREE.PlaneGeometry(1600, 900),
      new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.16, metalness: 0.55 })
    );
    bay.rotation.x = -Math.PI / 2;
    bay.position.set(360, -1.6, -240);
    root.add(bay);

    const glassMat = new THREE.MeshStandardMaterial({ color: 0xdbeafe, roughness: 0.2, metalness: 0.65 });
    const skyInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), glassMat, 40);
    const dm = new THREE.Object3D();
    for (let i = 0; i < 40; i++) {
      const ang = (i / 40) * Math.PI * 2;
      const rad = 165 + (i % 3) * 55;
      const th = 22 + ((i * 19) % 48);
      const tw = 12 + ((i * 5) % 12);
      dm.position.set(Math.cos(ang) * rad, th * 0.5 - 1.0, -110 + Math.sin(ang) * rad);
      dm.rotation.set(0, ang, 0);
      dm.scale.set(tw, th, tw);
      dm.updateMatrix();
      skyInst.setMatrixAt(i, dm.matrix);
    }
    skyInst.instanceMatrix.needsUpdate = true;
    root.add(skyInst);

    // Tree-lined paved limestone boulevards linking all 4 quarters
    const blvdMat = new THREE.MeshStandardMaterial({ color: 0xd6d3d1, map: stoneMap, normalMap: stoneNorm, roughness: 0.78 });
    [
      [0, -135, 8.5, 270, 0],
      [80, -55, 7.5, 195, Math.atan2(160, -110)],
      [-75, -65, 7.5, 200, Math.atan2(-150, -130)],
    ].forEach(([cx, cz, w, l, rot]) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.16, l), blvdMat);
      m.position.set(cx, 0.04, cz);
      m.rotation.y = rot;
      m.receiveShadow = true;
      root.add(m);
    });

    // 4 Walkable Campus Quarter Chunks
    const q1 = new THREE.Group(); q1.name = 'Quarter1_FoundersQuad';
    mountGlb('sw_clock_tower_01.glb', 0, 0, -28, 16.0, 0, q1);
    mountGlb('sw_library_atrium_01.glb', -24, 0, -18, 9.5, 0.35, q1);
    mountGlb('sw_coffee_cart_01.glb', 11, 0, -7, 3.2, -0.4, q1);
    mountGlb('sw_gazebo_01.glb', 22, 0, -16, 5.2, 0, q1);
    addFastTravelSignpost(q1, 14, -14, 0x38bdf8);
    registerChunk(q1, 0, 0, 400);

    const q2 = new THREE.Group(); q2.name = 'Quarter2_HardwareWaterfront';
    mountGlb('sw_computing_wings_01.glb', 160, 0, -122, 11.5, -0.3, q2);
    mountGlb('founders_campus_travel_vehicle.glb', 152, 0, -104, 2.6, 0.5, q2);
    mountGlb('cedar_river_skiff.glb', 186, -1.3, -112, 1.8, 0.2, q2);
    addFastTravelSignpost(q2, 156, -100, 0x0ea5e9);
    registerChunk(q2, 160, -110, 400);

    const q3 = new THREE.Group(); q3.name = 'Quarter3_VentureTower';
    mountGlb('founders_campus_spire_tower.glb', -150, 0, -145, 28.0, 0, q3);
    mountGlb('founders_campus_holo_billboard.glb', -138, 0, -124, 6.4, 0.35, q3);
    mountGlb('sw_step_seating_01.glb', -162, 0, -126, 3.8, -0.4, q3);
    addFastTravelSignpost(q3, -146, -122, 0x6366f1);
    registerChunk(q3, -150, -130, 420);

    const q4 = new THREE.Group(); q4.name = 'Quarter4_UndergroundLab';
    mountGlb('founders_campus_showcase_centerpiece.glb', 0, 0, -276, 8.5, 0, q4);
    mountGlb('founders_campus_acoustic_stage.glb', -18, 0, -264, 6.2, 0.4, q4);
    mountGlb('founders_campus_trophy_monument.glb', 18, 0, -264, 5.5, -0.4, q4);
    addFastTravelSignpost(q4, 0, -254, 0x10b981);
    registerChunk(q4, 0, -270, 420);

    zones = [
      { id: 'zone_1_founders_quad', name: 'Quarter 1: Founders Quad', center: [0, 0] },
      { id: 'zone_2_hardware_waterfront', name: 'Quarter 2: Hardware Waterfront', center: [160, -110] },
      { id: 'zone_3_venture_tower', name: 'Quarter 3: Venture Tower Plaza', center: [-150, -130] },
      { id: 'zone_4_underground_lab', name: 'Quarter 4: Skunkworks Lab', center: [0, -270] },
    ];
    activeZone = zones[0].id;
    fastTravelPoints = [
      { id: 'ft_quad', name: 'Founders Quad', pos: [0, 0] },
      { id: 'ft_waterfront', name: 'Hardware Waterfront', pos: [158, -104] },
      { id: 'ft_tower', name: 'Venture Tower', pos: [-148, -124] },
      { id: 'ft_lab', name: 'Skunkworks Lab', pos: [0, -256] },
    ];
  }

  // =========================================================================
  // 5. AETHERGATE FRONTIER (~2.6 km^2, Outer 140m-350m Valley Sightlines)
  // =========================================================================
  else if (worldId === 'aethergate_frontier') {
    worldSizeM = 1620;
    playRadiusM = 420;

    // Outer 140m-350m wilderness POIs: watchtowers, cottages, stone bridges, alpine pine ridges
    const outerPois = [
      ['fantasy_watchtower_3d.glb', -165, -85, 14.5, 0.3],
      ['fantasy_watchtower_3d.glb', 175, 65, 14.0, -0.4],
      ['fantasy_watchtower_3d.glb', 145, -130, 15.5, 0.15],
      ['fantasy_village_cottage_3d.glb', -135, 95, 6.4, 0.6],
      ['fantasy_village_cottage_3d.glb', -150, 112, 6.2, -0.3],
      ['fantasy_village_cottage_3d.glb', 185, 92, 6.5, 0.45],
      ['fantasy_stone_arch_3d.glb', -95, -45, 7.8, 0.5],
      ['fantasy_stone_arch_3d.glb', 110, 42, 7.8, -0.4],
      ['fantasy_oak_tree_3d.glb', -68, -42, 9.5, 0.2],
      ['fantasy_oak_tree_3d.glb', 72, -38, 9.8, 1.1],
      ['fantasy_oak_tree_3d.glb', -76, 56, 9.2, 2.0],
      ['fantasy_oak_tree_3d.glb', 84, 62, 9.6, 2.7],
    ];
    outerPois.forEach(([glb, x, z, h, rot]) => mountGlb(glb, x, gh(x, z), z, h, rot, root));

    // 180 Instanced Alpine Pines framing the outer 125m-340m Kestrel Teeth valley ring
    const pineCount = 180;
    const trunkInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.32, 0.52, 4.0, 6),
      new THREE.MeshStandardMaterial({ color: 0x4a3525, map: woodMap, roughness: 0.92 }),
      pineCount
    );
    const crownInst = new THREE.InstancedMesh(
      new THREE.ConeGeometry(3.4, 11.5, 7),
      new THREE.MeshStandardMaterial({ color: 0x1f4d36, roughness: 0.88 }),
      pineCount
    );
    const dm = new THREE.Object3D();
    for (let i = 0; i < pineCount; i++) {
      const ang = (i / pineCount) * Math.PI * 2 + (i % 5) * 0.04;
      const rad = 110 + ((i * 37) % 210);
      const px = Math.cos(ang) * rad;
      const pz = Math.sin(ang) * rad;
      const py = gh(px, pz);
      const sc = 0.85 + ((i * 13) % 7) * 0.12;
      dm.position.set(px, py + 2.0 * sc, pz);
      dm.rotation.set(0, ang, 0);
      dm.scale.setScalar(sc);
      dm.updateMatrix();
      trunkInst.setMatrixAt(i, dm.matrix);
      dm.position.set(px, py + 8.0 * sc, pz);
      dm.updateMatrix();
      crownInst.setMatrixAt(i, dm.matrix);
    }
    trunkInst.instanceMatrix.needsUpdate = true;
    crownInst.instanceMatrix.needsUpdate = true;
    root.add(trunkInst, crownInst);

    zones = [
      { id: 'zone_1_aethergate_valley', name: 'Zone 1: Aethergate Valley', center: [0, 0] },
      { id: 'zone_2_sunken_cisterns', name: 'Zone 2: The Sunken Cisterns', center: [-190, -85] },
      { id: 'zone_3_ashen_ridge', name: 'Zone 3: Ashen Highland Ridge', center: [190, 75] },
      { id: 'zone_4_highgate_citadel', name: 'Zone 4: Highgate Citadel', center: [155, -115] },
    ];
    activeZone = zones[0].id;
    fastTravelPoints = [
      { id: 'ft_aqueduct', name: 'Nine-Arch Aqueduct', pos: [0, -12] },
      { id: 'ft_ironhaven', name: 'Ironhaven Forge Terrace', pos: [-190, -85] },
      { id: 'ft_bazaar', name: 'Lamplighter Row Bazaar', pos: [-115, 105] },
      { id: 'ft_riverwatch', name: 'Riverwatch Wharf', pos: [190, 75] },
      { id: 'ft_spire', name: 'Aether Spire & Archive', pos: [155, -115] },
    ];
    fastTravelPoints.forEach((fp) => addFastTravelSignpost(root, fp.pos[0], fp.pos[1], 0xd4af5f));
  }

  // =========================================================================
  // 6. ZEN SANCTUARY (~0.4 km^2, 9 Shrines on 200m Bamboo & Waterfall Trail)
  // =========================================================================
  else if (worldId === 'zen_sanctuary') {
    worldSizeM = 640;
    playRadiusM = 220;

    // Hide stray blue placeholder box behind the tea house
    hideLegacyObjects((obj) => {
      if (obj.isMesh && obj.geometry && obj.geometry.type === 'BoxGeometry' && obj.material && obj.material.color) {
        const c = obj.material.color;
        if (c.b > 0.55 && c.r < 0.35 && c.g < 0.55 && Math.hypot(obj.position.x || 0, obj.position.z || 0) < 42) return true;
      }
      return false;
    });

    // Winding 200m mossy stepping-stone mountain trail ascending from Tea House (0,0) to Cliff Waterfall (0,-125)
    const trailPts = [
      new THREE.Vector3(0, 0.08, 4),
      new THREE.Vector3(-18, 0.8, -22),
      new THREE.Vector3(14, 2.4, -48),
      new THREE.Vector3(-22, 5.0, -76),
      new THREE.Vector3(16, 8.5, -104),
      new THREE.Vector3(0, 12.5, -132),
    ];
    const trailCurve = new THREE.CatmullRomCurve3(trailPts);
    splineLenM = Math.round(trailCurve.getLength());
    const stoneStepMat = new THREE.MeshStandardMaterial({ color: 0x8b9084, map: stoneMap, normalMap: stoneNorm, roughness: 0.86 });
    const stepInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(1.45, 1.65, 0.24, 10), stoneStepMat, 64);
    const dm = new THREE.Object3D();
    for (let i = 0; i < 64; i++) {
      const p = trailCurve.getPointAt(i / 63);
      dm.position.set(p.x, p.y, p.z);
      dm.rotation.set(0, i * 0.4, 0);
      dm.scale.set(1, 1, 1);
      dm.updateMatrix();
      stepInst.setMatrixAt(i, dm.matrix);
    }
    stepInst.instanceMatrix.needsUpdate = true;
    root.add(stepInst);

    // 9 Bible Shrines spaced organically along the 200m trail
    const shrineIds = [
      'Shrine of Still Water', 'Cedar Tea Pavilion', 'Moss Lantern Gate',
      'Bamboo Wind Bell', 'Koto Resonance Rock', 'Twin Koi Arch',
      'Mist-Walker Overlook', 'Crimson Torii Ascent', 'Cliffside Waterfall Sanctum',
    ];
    fastTravelPoints = [];
    for (let i = 0; i < 9; i++) {
      const p = trailCurve.getPointAt(i / 8);
      const sx = p.x + (i % 2 === 0 ? 5.2 : -5.2);
      const sz = p.z;
      mountGlb(i % 2 === 0 ? 'zen_sanctuary_lantern_shrine.glb' : 'aethergate_frontier_lantern_shrine.glb', sx, p.y, sz, 3.6, i * 0.5, root);
      fastTravelPoints.push({ id: 'ft_shrine_' + (i + 1), name: shrineIds[i], pos: [Math.round(p.x), Math.round(p.z)] });
    }
    mountGlb('hana_keeper_npc.glb', -6.5, 0, -8, 1.72, 0.4, root);
    mountGlb('sora_zen_hero.glb', 7.2, 0, -14, 1.74, -0.35, root);
    mountGlb('koto_instrument_prop.glb', -2.8, 0.1, -10, 1.1, 0.2, root);

    // Dramatic Cliffside Waterfall Overlook at (0, 12.5, -148) + Misty Mountain Cliff Ring hiding bare yellow hills
    const cliffMat = new THREE.MeshStandardMaterial({ color: 0x33414a, map: stoneMap, normalMap: stoneNorm, roughness: 0.94 });
    const cliffWall = new THREE.Mesh(new THREE.BoxGeometry(56, 34, 14), cliffMat);
    cliffWall.position.set(0, 16, -152);
    root.add(cliffWall);
    const waterfallMat = new THREE.MeshStandardMaterial({
      color: 0xbae6fd, emissive: 0x38bdf8, emissiveIntensity: 0.42,
      roughness: 0.15, transparent: true, opacity: 0.84,
    });
    const waterfall = new THREE.Mesh(new THREE.PlaneGeometry(11.5, 28), waterfallMat);
    waterfall.position.set(0, 14.5, -144.6);
    root.add(waterfall);
    animatedCallbacks.push((dt, t) => { waterfallMat.emissiveIntensity = 0.36 + Math.sin(t * 4.0) * 0.12; });

    // 220 Instanced Tall Emerald Bamboo Stalks + 52 Blooming Sakura Canopies framing the entire valley
    const bamInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.14, 0.18, 14.0, 6),
      new THREE.MeshStandardMaterial({ color: 0x2f6b3c, roughness: 0.65 }),
      220
    );
    for (let i = 0; i < 220; i++) {
      const ang = (i / 220) * Math.PI * 2;
      const rad = 36 + ((i * 29) % 115);
      const bx = Math.cos(ang) * rad;
      const bz = -48 + Math.sin(ang) * rad;
      dm.position.set(bx, gh(bx, bz) + 6.5, bz);
      dm.rotation.set(((i % 5) - 2) * 0.03, ang, ((i % 3) - 1) * 0.03);
      dm.scale.set(1, 0.8 + (i % 4) * 0.16, 1);
      dm.updateMatrix();
      bamInst.setMatrixAt(i, dm.matrix);
    }
    bamInst.instanceMatrix.needsUpdate = true;
    root.add(bamInst);

    const sakCrown = new THREE.InstancedMesh(
      new THREE.DodecahedronGeometry(3.8, 1),
      new THREE.MeshStandardMaterial({ color: 0xf4a8c4, roughness: 0.82 }),
      52
    );
    const sakTrunk = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.28, 0.48, 4.4, 6),
      new THREE.MeshStandardMaterial({ color: 0x4b3429, map: woodMap, roughness: 0.9 }),
      52
    );
    for (let i = 0; i < 52; i++) {
      const ang = (i / 52) * Math.PI * 2;
      const rad = 30 + ((i * 19) % 85);
      const sx = Math.cos(ang) * rad;
      const sz = -42 + Math.sin(ang) * rad;
      const sy = gh(sx, sz);
      dm.position.set(sx, sy + 2.2, sz); dm.rotation.set(0, ang, 0); dm.scale.setScalar(1); dm.updateMatrix();
      sakTrunk.setMatrixAt(i, dm.matrix);
      dm.position.set(sx, sy + 5.6, sz); dm.scale.set(1.25, 0.85, 1.25); dm.updateMatrix();
      sakCrown.setMatrixAt(i, dm.matrix);
    }
    sakTrunk.instanceMatrix.needsUpdate = true;
    sakCrown.instanceMatrix.needsUpdate = true;
    root.add(sakTrunk, sakCrown);

    zones = [
      { id: 'zen_tea_garden', name: 'Tea House & Koi Pond', center: [0, 0] },
      { id: 'zen_bamboo_trail', name: 'Bamboo Shrine Trail', center: [-14, -66] },
      { id: 'zen_waterfall_overlook', name: 'Cliffside Waterfall Overlook', center: [0, -130] },
    ];
    activeZone = zones[0].id;
  }

  // =========================================================================
  // 7. FRIENDS LOUNGE (`chat_sandbox`, Tightly Framed r = 90-120m Courtyard)
  // =========================================================================
  else if (worldId === 'chat_sandbox') {
    worldSizeM = 240;
    playRadiusM = 110;

    // Wrap r = 30m-110m in dense glowing cherry-blossom groves, lantern gardens & wooden overlook decks (ZERO bare yellow hills!)
    const lawnMat = new THREE.MeshStandardMaterial({ color: 0x243b30, roughness: 0.92 });
    const gardenFloor = new THREE.Mesh(new THREE.CircleGeometry(125, 48), lawnMat);
    gardenFloor.rotation.x = -Math.PI / 2;
    gardenFloor.position.y = -0.05;
    gardenFloor.receiveShadow = true;
    root.add(gardenFloor);

    // Dense Cherry-Blossom Grove Ring (120 instanced twilight sakura trees!)
    const trunkInst = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.28, 0.5, 4.6, 6),
      new THREE.MeshStandardMaterial({ color: 0x3b2620, map: woodMap, roughness: 0.9 }),
      120
    );
    const blossomInst = new THREE.InstancedMesh(
      new THREE.DodecahedronGeometry(4.2, 1),
      new THREE.MeshStandardMaterial({ color: 0xf9a8d4, emissive: 0x4c1d45, emissiveIntensity: 0.25, roughness: 0.8 }),
      120
    );
    const dm = new THREE.Object3D();
    for (let i = 0; i < 120; i++) {
      const ang = (i / 120) * Math.PI * 2 + (i % 3) * 0.05;
      const rad = 32 + ((i * 23) % 72);
      const x = Math.cos(ang) * rad;
      const z = Math.sin(ang) * rad;
      const y = gh(x, z);
      const sc = 0.85 + ((i * 7) % 5) * 0.14;
      dm.position.set(x, y + 2.3 * sc, z); dm.rotation.set(0, ang, 0); dm.scale.setScalar(sc); dm.updateMatrix();
      trunkInst.setMatrixAt(i, dm.matrix);
      dm.position.set(x, y + 5.8 * sc, z); dm.scale.set(1.25 * sc, 0.85 * sc, 1.25 * sc); dm.updateMatrix();
      blossomInst.setMatrixAt(i, dm.matrix);
    }
    trunkInst.instanceMatrix.needsUpdate = true;
    blossomInst.instanceMatrix.needsUpdate = true;
    root.add(trunkInst, blossomInst);

    // Warm glowing twilight paper lanterns suspended around the courtyard perimeter
    const lanternInst = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.42, 10, 8),
      new THREE.MeshBasicMaterial({ color: 0xfde68a }),
      36
    );
    for (let i = 0; i < 36; i++) {
      const ang = (i / 36) * Math.PI * 2;
      const rad = 24 + (i % 2) * 10;
      dm.position.set(Math.cos(ang) * rad, 4.2 + (i % 3) * 0.7, Math.sin(ang) * rad);
      dm.rotation.set(0, 0, 0); dm.scale.setScalar(1); dm.updateMatrix();
      lanternInst.setMatrixAt(i, dm.matrix);
    }
    lanternInst.instanceMatrix.needsUpdate = true;
    root.add(lanternInst);

    // Wooden Stargazing Overlook Decks + Cozy Sculpted Lounge GLBs
    const deckMat = new THREE.MeshStandardMaterial({ color: 0x6b4423, map: woodMap, normalMap: woodNorm, roughness: 0.78 });
    [0, Math.PI / 2, Math.PI, -Math.PI / 2].forEach((ang) => {
      const deck = new THREE.Mesh(new THREE.BoxGeometry(11, 0.45, 7), deckMat);
      deck.position.set(Math.cos(ang) * 34, 0.35, Math.sin(ang) * 34);
      deck.rotation.y = -ang + Math.PI / 2;
      deck.receiveShadow = true;
      root.add(deck);
    });
    mountGlb('sw_gazebo_01.glb', -26, 0, -18, 5.4, 0.4, root);
    mountGlb('chat_sandbox_lantern_shrine.glb', 24, 0, -20, 4.2, -0.35, root);
    mountGlb('sw_picnic_table_01.glb', 16, 0, 14, 1.4, 0.5, root);
    mountGlb('sw_string_lights_4m.glb', 0, 0, -18, 4.5, 0, root);

    zones = [
      { id: 'lounge_courtyard', name: 'Twilight Hearth Courtyard', center: [0, 0] },
      { id: 'lounge_cherry_grove', name: 'Lantern Cherry Grove', center: [-30, -24] },
      { id: 'lounge_stargaze_deck', name: 'Stargazing Overlook Deck', center: [0, -34] },
    ];
    activeZone = zones[0].id;
    fastTravelPoints = [
      { id: 'ft_hearth', name: 'Fireside Hearth', pos: [0, 0] },
      { id: 'ft_gazebo', name: 'Sakura Gazebo', pos: [-24, -18] },
      { id: 'ft_deck', name: 'Stargazing Deck', pos: [0, -34] },
    ];
  }

  // =========================================================================
  // 8. TASTE ARENA (Tightly Framed r = 80-100m 4-Tiered Stone Amphitheater)
  // =========================================================================
  else if (worldId === 'taste_arena') {
    worldSizeM = 200;
    playRadiusM = 95;

    // Hide distant medieval castles leaking behind the arena
    hideLegacyObjects((obj) => {
      const nm = String(obj.name || '').toLowerCase();
      return nm.includes('castle') || nm.includes('keep');
    });

    // Inlaid Golden-Mosaic Travertine Arena Floor (r = 38m, eliminating bare dirt foreground!)
    const mosaicTex = _makeArenaMosaicTex(THREE);
    const arenaFloor = new THREE.Mesh(
      new THREE.CircleGeometry(38, 64),
      new THREE.MeshStandardMaterial({ map: mosaicTex, normalMap: stoneNorm, roughness: 0.62, metalness: 0.14 })
    );
    arenaFloor.rotation.x = -Math.PI / 2;
    arenaFloor.position.y = 0.04;
    arenaFloor.receiveShadow = true;
    root.add(arenaFloor);

    // 4-Tiered Stone Amphitheater Spectator Stands framing r = 36m..82m
    const standMat = new THREE.MeshStandardMaterial({ color: 0xbcb09c, map: stoneMap, normalMap: stoneNorm, roughness: 0.82 });
    const trimMat = new THREE.MeshStandardMaterial({ color: 0xc89b3c, roughness: 0.35, metalness: 0.72 });
    for (let t = 0; t < 4; t++) {
      const innerR = 36 + t * 9.5;
      const outerR = innerR + 9.2;
      const tierH = 2.6 + t * 2.8;
      // Stepped outer ring wall + seating deck
      const wall = new THREE.Mesh(new THREE.CylinderGeometry(outerR, outerR + 0.6, tierH, 48, 1, true), standMat);
      wall.position.y = tierH * 0.5;
      const deck = new THREE.Mesh(new THREE.RingGeometry(innerR, outerR, 48), standMat);
      deck.rotation.x = -Math.PI / 2;
      deck.position.y = tierH;
      const goldRim = new THREE.Mesh(new THREE.TorusGeometry(innerR, 0.24, 8, 48), trimMat);
      goldRim.rotation.x = Math.PI / 2;
      goldRim.position.y = tierH + 0.15;
      root.add(wall, deck, goldRim);
    }

    // 16 Glowing Perimeter Brazier Columns + Waving Festival Pennant Banners
    const colGeo = new THREE.CylinderGeometry(0.65, 0.85, 11.5, 10);
    const flameGeo = new THREE.SphereGeometry(0.72, 10, 8);
    const flameMat = new THREE.MeshBasicMaterial({ color: 0xffa94d });
    const bannerColors = [0xdc2626, 0x2563eb, 0xd97706, 0x059669];
    for (let i = 0; i < 16; i++) {
      const ang = (i / 16) * Math.PI * 2;
      const bx = Math.cos(ang) * 44;
      const bz = Math.sin(ang) * 44;
      const col = new THREE.Mesh(colGeo, standMat);
      col.position.set(bx, 5.75, bz);
      const fl = new THREE.Mesh(flameGeo, flameMat);
      fl.position.set(bx, 12.1, bz);
      const banner = new THREE.Mesh(
        new THREE.BoxGeometry(1.6, 4.4, 0.12),
        new THREE.MeshStandardMaterial({ color: bannerColors[i % 4], roughness: 0.7 })
      );
      banner.position.set(Math.cos(ang) * 42.6, 8.2, Math.sin(ang) * 42.6);
      banner.rotation.y = -ang + Math.PI / 2;
      root.add(col, fl, banner);
    }

    // Sculpted Culinary & Craft Trophy Pavilions around the arena ring
    mountGlb('taste_arena_grand_archway.glb', 0, 0, -34, 11.5, 0, root);
    mountGlb('taste_arena_trophy_monument.glb', 0, 0, 32, 7.2, Math.PI, root);
    mountGlb('taste_arena_artisan_kiosk.glb', -26, 0, -14, 5.2, 0.55, root);
    mountGlb('taste_arena_artisan_kiosk.glb', 26, 0, -14, 5.2, -0.55, root);
    mountGlb('taste_arena_hero_podium.glb', 0, 0, -14, 3.8, 0, root);

    // Soft radial golden arena confetti/ember particles (textured, zero untextured PointsMaterial!)
    const pCount = 160;
    const pGeo = new THREE.BufferGeometry();
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = Math.random() * 34;
      pPos[i * 3] = Math.cos(a) * r;
      pPos[i * 3 + 1] = 1.5 + Math.random() * 14;
      pPos[i * 3 + 2] = Math.sin(a) * r;
    }
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const arenaPts = new THREE.Points(pGeo, new THREE.PointsMaterial({
      size: 0.42, map: softParticleTex, alphaTest: 0.01, color: 0xfde047,
      transparent: true, opacity: 0.58, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    root.add(arenaPts);
    animatedCallbacks.push((dt, t) => { arenaPts.rotation.y = t * 0.08; });

    zones = [
      { id: 'arena_center_dais', name: 'Central Tasting Dais', center: [0, 0] },
      { id: 'arena_trophy_gallery', name: 'Trophy Gallery & Stands', center: [0, 26] },
    ];
    activeZone = zones[0].id;
    fastTravelPoints = [
      { id: 'ft_dais', name: 'Center Dais', pos: [0, 0] },
      { id: 'ft_arch', name: 'Grand Archway', pos: [0, -28] },
      { id: 'ft_trophy', name: 'Trophy Gallery', pos: [0, 26] },
    ];
  }

  // --- Zone Switching, Fast-Travel & 60 FPS Distance Chunk Culling ---
  const switchZone = (zoneId) => {
    const z = zones.find((x) => x.id === zoneId);
    if (!z) return false;
    activeZone = z.id;
    if (window.__cereMultiZone) window.__cereMultiZone.activeZone = activeZone;
    if (typeof teleportPlayer === 'function') {
      teleportPlayer(z.center[0], z.center[1]);
    } else if (typeof window.__cereTeleportPlayer === 'function') {
      window.__cereTeleportPlayer(z.center[0], z.center[1]);
    }
    return true;
  };

  const fastTravel = (ftId) => {
    const fp = fastTravelPoints.find((x) => x.id === ftId) || fastTravelPoints[0];
    if (!fp) return false;
    if (typeof teleportPlayer === 'function') {
      teleportPlayer(fp.pos[0], fp.pos[1]);
    } else if (typeof window.__cereTeleportPlayer === 'function') {
      window.__cereTeleportPlayer(fp.pos[0], fp.pos[1]);
    }
    return true;
  };

  const update = (dt, tSec, px, pz) => {
    const x = typeof px === 'number' ? px : 0;
    const z = typeof pz === 'number' ? pz : 0;
    // Distance chunk culling for 60 FPS WebGL across multi-zone worlds
    for (let i = 0; i < chunks.length; i++) {
      const ch = chunks[i];
      const dist = Math.hypot(x - ch.cx, z - ch.cz);
      ch.group.visible = dist <= ch.cullDist;
    }
    for (let i = 0; i < animatedCallbacks.length; i++) {
      try { animatedCallbacks[i](dt, tSec, x, z); } catch (_) {}
    }
  };

  window.__cereMultiZone = {
    worldId,
    worldSizeM,
    playRadiusM,
    splineLenM,
    zones,
    activeZone,
    fastTravelPoints,
    switchZone,
    fastTravel,
    update,
  };
  return window.__cereMultiZone;
}
"""


def render_blockbuster_maps_js() -> str:
    """Return the ES module JavaScript for all 8 CereWorld blockbuster maps."""
    return _BLOCKBUSTER_MAPS_JS
