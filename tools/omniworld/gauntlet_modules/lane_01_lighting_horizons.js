// CereWorld 1000x Gauntlet Module: lane_01_lighting_horizons (target: aethergate_frontier)
// G = window.__cereGauntlet ({ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, starterCar, gltfLoader, worldId, groundHeightAt, registerTick })
if (!G) return;

// Aethergate Frontier: AAA golden-hour atmosphere — Zelda BotW luminous daylight readability
// Round 4: Luminous BotW daylight + idempotent PBR + CanvasTexture horizon ridges

if (G.worldId === 'aethergate_frontier') {
  const { THREE, scene, camera, renderer, sunLight, hemiLight, registerTick } = G;
  if (!THREE || !scene || !camera || !registerTick) return;

  // ─────────────────────────────────────────────────────────────────
  // 1. ATMOSPHERIC FOG: Luminous BotW daylight readability
  // ─────────────────────────────────────────────────────────────────
  scene.fog = new THREE.FogExp2(0x88b4d8, 0.0038);
  scene.background = new THREE.Color(0x6ea8d8);

  // ─────────────────────────────────────────────────────────────────
  // 2. RENDERER: Cinematic tone mapping + shadow config
  // ─────────────────────────────────────────────────────────────────
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  // ─────────────────────────────────────────────────────────────────
  // 3. SUN: Golden-hour directional with crisp shadow map
  // ─────────────────────────────────────────────────────────────────
  if (sunLight) {
    sunLight.color.setHex(0xffe2a8);
    sunLight.intensity = 3.35;
    sunLight.position.set(140, 90, -70);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.width = 2048;
    sunLight.shadow.mapSize.height = 2048;
    sunLight.shadow.camera.near = 0.5;
    sunLight.shadow.camera.far = 500;
    sunLight.shadow.camera.left = -180;
    sunLight.shadow.camera.right = 180;
    sunLight.shadow.camera.top = 180;
    sunLight.shadow.camera.bottom = -180;
    sunLight.shadow.bias = -0.0005;
    sunLight.shadow.normalBias = 0.02;
    sunLight.shadow.radius = 3;
  }

  if (hemiLight) {
    hemiLight.color.setHex(0x9ad0f5);
    hemiLight.groundColor.setHex(0x6b5a3e);
    hemiLight.intensity = 0.56;
  }

  // ─────────────────────────────────────────────────────────────────
  // 4. SCENE-WIDE PBR UPGRADE — idempotent, preserves engine shadow budget
  // ─────────────────────────────────────────────────────────────────
  let pbrUpgradeDone = false;
  let upgradeAttempts = 0;

  function doPBRUpgrade() {
    let upgraded = 0;
    scene.traverse((obj) => {
      if (!obj.isMesh) return;
      // Preserve engine shadow-budget optimization: do NOT overwrite castShadow
      // obj.castShadow = true;  // REMOVED — preserve engine optimization
      obj.receiveShadow = true;

      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((mat, mi) => {
          if (!mat) return;

          if (mat.isMeshLambertMaterial || mat.isMeshPhongMaterial || mat.isMeshBasicMaterial) {
            // Upgrade flat material to full PBR
            const std = new THREE.MeshStandardMaterial({
              color: mat.color ? mat.color.clone() : new THREE.Color(0x888888),
              roughness: 0.65,
              metalness: 0.08,
              map: mat.map || null,
              emissive: mat.emissive ? mat.emissive.clone() : new THREE.Color(0x000000),
              emissiveIntensity: mat.emissiveIntensity || 0,
              transparent: mat.transparent,
              opacity: mat.opacity !== undefined ? mat.opacity : 1,
              side: mat.side || THREE.FrontSide,
              alphaTest: mat.alphaTest || 0,
              envMapIntensity: 1.2,
            });
            if (Array.isArray(obj.material)) obj.material[mi] = std;
            else obj.material = std;
            upgraded++;
          } else if (mat.isMeshStandardMaterial) {
            // Idempotent saturation boost: check _pbrUpgraded flag, gentle 1.15x capped at 0.85
            if (!mat.userData) mat.userData = {};
            if (!mat.userData._pbrUpgraded) {
              if (mat.color) {
                const hsl = {};
                mat.color.getHSL(hsl);
                // Gentle 1.15x saturation boost, capped at 0.85
                mat.color.setHSL(hsl.h, Math.min(hsl.s * 1.15, 0.85), hsl.l);
              }
              mat.userData._pbrUpgraded = true;
              upgraded++;
            }
            mat.roughness = Math.max(0.28, Math.min(mat.roughness || 0.7, 0.90));
            mat.metalness = Math.min(mat.metalness || 0.0, 0.20);
            mat.envMapIntensity = 1.4;
            mat.needsUpdate = true;
          }
        });
      }
    });
    if (upgraded > 0) {
      console.log('[gauntlet] PBR upgraded ' + upgraded + ' materials');
    }
    return upgraded;
  }

  // Fire on first tick, then retry a few times as scene populates
  registerTick((delta) => {
    if (pbrUpgradeDone) return;
    upgradeAttempts++;
    const n = doPBRUpgrade();
    // Mark done after 5 attempts or if we upgraded something
    if (upgradeAttempts >= 5 || (n > 0 && upgradeAttempts >= 2)) {
      pbrUpgradeDone = true;
    }
  });

  // ─────────────────────────────────────────────────────────────────
  // 5. PROCEDURAL SKY DOME: Gradient sphere with sun glow
  // ─────────────────────────────────────────────────────────────────
  const skyDomeGeo = new THREE.SphereGeometry(800, 64, 32);
  const skyDomeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTopColor:    { value: new THREE.Color(0x246ec0) },
      uHorizonColor:{ value: new THREE.Color(0xecd9b2) },
      uBottomColor: { value: new THREE.Color(0xa68c64) },
      uSunDir:      { value: new THREE.Vector3(0.7, 0.35, -0.3).normalize() },
      uSunColor:    { value: new THREE.Color(0xffd080) },
      uTime:        { value: 0.0 },
    },
    vertexShader: `
      varying vec3 vWorldPos;
      float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }
      float vnoise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = hash21(i);
        float b = hash21(i + vec2(1.0, 0.0));
        float c = hash21(i + vec2(0.0, 1.0));
        float d = hash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
      }
      void main() {
        vWorldPos = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uTopColor;
      uniform vec3 uHorizonColor;
      uniform vec3 uBottomColor;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform float uTime;
      varying vec3 vWorldPos;
      void main() {
        vec3 dir = normalize(vWorldPos);
        float h = dir.y;
        vec3 sky;
        if (h < 0.0) {
          sky = mix(uBottomColor, uHorizonColor, smoothstep(-0.15, 0.0, h));
        } else {
          sky = mix(uHorizonColor, uTopColor, smoothstep(0.0, 0.55, h));
        }
        // Soft sinusoidal cumulus wisps in the upper sky (painterly BotW depth)
        if (h > 0.08) {
          vec2 sp = dir.xz / max(h, 0.08);
          float w = sin(sp.x * 0.9 + uTime * 0.02) * 0.5
                  + sin(sp.y * 1.3 - uTime * 0.015 + 1.7) * 0.35
                  + sin((sp.x + sp.y) * 0.55 + 0.6) * 0.30;
          w = w * 0.5 + 0.5;
          w *= vnoise(sp * 0.55 + uTime * 0.01);
          float band = smoothstep(0.08, 0.42, h) * (1.0 - smoothstep(0.55, 0.95, h));
          float wispMask = smoothstep(0.52, 0.92, w) * band * 0.30;
          sky = mix(sky, vec3(0.97, 0.96, 0.93), clamp(wispMask, 0.0, 1.0));
        }
        float sunDot = max(dot(dir, uSunDir), 0.0);
        float sunGlow = pow(sunDot, 64.0) * 2.0 + pow(sunDot, 8.0) * 0.4;
        sky += uSunColor * sunGlow;
        float hazeBand = exp(-abs(h) * 10.0) * 0.22;
        sky += uHorizonColor * hazeBand;
        gl_FragColor = vec4(sky, 1.0);
      }
    `
  });
  const skyDome = new THREE.Mesh(skyDomeGeo, skyDomeMat);
  skyDome.name = 'gauntlet_sky_dome';
  skyDome.renderOrder = -1;
  scene.add(skyDome);

  // ─────────────────────────────────────────────────────────────────
  // 6. DISTANT MOUNTAIN HORIZON — 3 lightweight CanvasTexture ridge planes
  //    (replaces 22 uncached gltfLoader.load calls)
  // ─────────────────────────────────────────────────────────────────
  function makeRidgeTexture(baseCol, topCol, peakiness) {
    const cv = document.createElement('canvas');
    cv.width = 1024; cv.height = 256;
    const ctx = cv.getContext('2d');
    ctx.clearRect(0, 0, 1024, 256);
    const grad = ctx.createLinearGradient(0, 60, 0, 256);
    grad.addColorStop(0, topCol);
    grad.addColorStop(1, baseCol);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, 256);
    for (let x = 0; x <= 1024; x += 8) {
      const n = Math.sin(x * 0.011) * 0.5 + Math.sin(x * 0.0032 + 1.7) * 0.9 + Math.sin(x * 0.027 + 0.6) * 0.28;
      const y = 150 - n * peakiness;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(1024, 256);
    ctx.closePath();
    ctx.fill();
    // Feather the ridge top into mist (fixed: use opacity gradient, not color)
    ctx.globalCompositeOperation = 'destination-out';
    const fade = ctx.createLinearGradient(0, 40, 0, 130);
    fade.addColorStop(0, 'rgba(255,255,255,1.0)');  // fully opaque at top
    fade.addColorStop(1, 'rgba(255,255,255,0.0)');  // fully transparent at bottom
    ctx.fillStyle = fade;
    ctx.fillRect(0, 0, 1024, 130);
    const tex = new THREE.CanvasTexture(cv);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  const ridgeLayers = [
    { dist: 280, w: 1400, h: 190, y: 26, col: '#7fa8cc', top: '#a8cbe4', peak: 62, op: 0.28 },
    { dist: 220, w: 1200, h: 150, y: 18, col: '#6992b8', top: '#94bcd8', peak: 78, op: 0.32 },
    { dist: 165, w: 1000, h: 110, y: 11, col: '#5a7ea0', top: '#8fb4d4', peak: 55, op: 0.36 },
  ];
  ridgeLayers.forEach((L, i) => {
    const tex = makeRidgeTexture(L.col, L.top, L.peak);
    const mat = new THREE.MeshBasicMaterial({
      map: tex, transparent: true, opacity: L.op, depthWrite: false, fog: false,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(L.w, L.h), mat);
    mesh.name = 'gauntlet_fog_mountain_horizon_' + i;
    mesh.position.set(0, L.y + L.h / 2, -L.dist);
    mesh.renderOrder = -10 + i;
    mesh.userData.isUtilitySurface = true;
    scene.add(mesh);
  });

  // ─────────────────────────────────────────────────────────────────
  // 7. ATMOSPHERIC GOLDEN DUST PARTICLES
  // ─────────────────────────────────────────────────────────────────
  const PARTICLE_COUNT = 1000;
  const pGeo = new THREE.BufferGeometry();
  const pPos = new Float32Array(PARTICLE_COUNT * 3);
  const pCol = new Float32Array(PARTICLE_COUNT * 3);

  for (let i = 0; i < PARTICLE_COUNT; i++) {
    pPos[i * 3]     = (Math.random() - 0.5) * 400;
    pPos[i * 3 + 1] = 3 + Math.random() * 100;
    pPos[i * 3 + 2] = (Math.random() - 0.5) * 400;
    const c = new THREE.Color().setHSL(0.07 + Math.random() * 0.05, 0.8 + Math.random() * 0.2, 0.6 + Math.random() * 0.3);
    pCol[i * 3] = c.r; pCol[i * 3 + 1] = c.g; pCol[i * 3 + 2] = c.b;
  }

  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pGeo.setAttribute('color',    new THREE.BufferAttribute(pCol, 3));

  // 32x32 soft radial white-to-transparent sprite so dust never renders as giant blobs
  const dustCv = document.createElement('canvas');
  dustCv.width = 32; dustCv.height = 32;
  const dustCtx = dustCv.getContext('2d');
  const dustGrad = dustCtx.createRadialGradient(16, 16, 1, 16, 16, 15);
  dustGrad.addColorStop(0, 'rgba(255,255,255,0.9)');
  dustGrad.addColorStop(0.6, 'rgba(255,255,255,0.35)');
  dustGrad.addColorStop(1, 'rgba(255,255,255,0)');
  dustCtx.fillStyle = dustGrad;
  dustCtx.fillRect(0, 0, 32, 32);
  const dustTex = new THREE.CanvasTexture(dustCv);
  dustTex.colorSpace = THREE.SRGBColorSpace;

  const pMat = new THREE.PointsMaterial({
    size: 0.35, map: dustTex, alphaTest: 0.01, vertexColors: true, transparent: true, opacity: 0.30,
    blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true
  });
  const particles = new THREE.Points(pGeo, pMat);
  particles.name = 'gauntlet_vfx_particles';
  scene.add(particles);

  // ─────────────────────────────────────────────────────────────────
  // 8. CONTACT SHADOW DISCS — grounded AO under scene objects
  // ─────────────────────────────────────────────────────────────────
  const csGeo = new THREE.CircleGeometry(1, 32);
  const csMat = new THREE.MeshBasicMaterial({
    color: 0x000000, transparent: true, opacity: 0.28,
    depthWrite: false, side: THREE.DoubleSide
  });

  [
    { x:0, z:0, s:10 }, { x:-18, z:14, s:5.5 }, { x:20, z:-9, s:6 },
    { x:-25, z:-18, s:4.5 }, { x:28, z:22, s:5.5 }, { x:-35, z:28, s:4 },
    { x:38, z:-25, s:5 }, { x:-14, z:-32, s:4.5 }, { x:22, z:35, s:5 },
    { x:-32, z:-10, s:4.5 }, { x:10, z:20, s:6.5 }, { x:-8, z:-20, s:5.5 },
    { x:15, z:15, s:7 }, { x:-20, z:5, s:6 }, { x:5, z:-25, s:5 },
  ].forEach((pos, idx) => {
    const disc = new THREE.Mesh(csGeo, csMat.clone());
    disc.name = `gauntlet_contact_shadow_${idx}`;
    const y = G.groundHeightAt ? G.groundHeightAt(pos.x, pos.z) + 0.05 : 0.05;
    disc.position.set(pos.x, y, pos.z);
    disc.rotation.x = -Math.PI / 2;
    disc.scale.set(pos.s, pos.s, 1);
    scene.add(disc);
  });

  // ─────────────────────────────────────────────────────────────────
  // 9. LIGHT SHAFTS — soft volumetric god-ray planes
  // ─────────────────────────────────────────────────────────────────
  const shaftMat = new THREE.MeshBasicMaterial({
    color: 0xffe080, transparent: true, opacity: 0.06,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });

  const lightShafts = [];

  [
    { x:-45, z:35, rot:0.3 }, { x:38, z:-28, rot:-0.5 },
    { x:-28, z:-45, rot:0.8 }, { x:50, z:38, rot:-0.2 },
    { x:10, z:55, rot:0.6 }, { x:-55, z:10, rot:-0.4 },
    { x:60, z:-10, rot:0.2 }, { x:-60, z:-30, rot:-0.7 },
  ].forEach((pos, idx) => {
    const geo = new THREE.PlaneGeometry(2.5, 45);
    const shaft = new THREE.Mesh(geo, shaftMat.clone());
    shaft.name = `gauntlet_light_shaft_${idx}`;
    const y = G.groundHeightAt ? G.groundHeightAt(pos.x, pos.z) + 22 : 22;
    shaft.position.set(pos.x, y, pos.z);
    shaft.rotation.y = pos.rot;
    shaft.rotation.x = 0.08;
    scene.add(shaft);
    lightShafts.push(shaft);
  });

  // ─────────────────────────────────────────────────────────────────
  // 9b. AAA SANCTUM PLAZA COMPASS MEDALLION — carved flush inlay under Aurelia
  //     1 draw call (CircleGeometry), 0% blocky, zero extra GLB fetches
  // ─────────────────────────────────────────────────────────────────
  {
    const S = 512;
    const cv = document.createElement('canvas');
    cv.width = S; cv.height = S;
    const ctx = cv.getContext('2d');
    if (ctx) {
      const C = S / 2;
      ctx.clearRect(0, 0, S, S);

      // Deterministic mottle RNG (weathered stone, identical every run)
      let seed = 0x2f6f1d;
      const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;

      // Deep weathered dark-obsidian stone field
      const stone = ctx.createRadialGradient(C, C, S * 0.06, C, C, C);
      stone.addColorStop(0, '#313b49');
      stone.addColorStop(0.55, '#242d39');
      stone.addColorStop(1, '#161d26');
      ctx.fillStyle = stone;
      ctx.beginPath(); ctx.arc(C, C, C * 0.97, 0, Math.PI * 2); ctx.fill();

      // Weathering speckle
      for (let i = 0; i < 900; i++) {
        const a = rnd() * Math.PI * 2, r = Math.sqrt(rnd()) * C * 0.96;
        const x = C + Math.cos(a) * r, y = C + Math.sin(a) * r;
        ctx.fillStyle = rnd() > 0.5 ? 'rgba(255,244,210,0.045)' : 'rgba(0,0,0,0.10)';
        ctx.beginPath(); ctx.arc(x, y, 0.6 + rnd() * 1.6, 0, Math.PI * 2); ctx.fill();
      }

      // Carved stone radial masonry spokes (16) with carved highlight/shadow lips
      ctx.lineCap = 'round';
      for (let i = 0; i < 16; i++) {
        const a = (i / 16) * Math.PI * 2;
        const x0 = C + Math.cos(a) * S * 0.115, y0 = C + Math.sin(a) * S * 0.115;
        const x1 = C + Math.cos(a) * S * 0.430, y1 = C + Math.sin(a) * S * 0.430;
        ctx.strokeStyle = 'rgba(8,10,14,0.78)';
        ctx.lineWidth = 6.5;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
        ctx.strokeStyle = 'rgba(176,196,216,0.16)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x0 + Math.cos(a + Math.PI / 2) * 4, y0 + Math.sin(a + Math.PI / 2) * 4);
        ctx.lineTo(x1 + Math.cos(a + Math.PI / 2) * 4, y1 + Math.sin(a + Math.PI / 2) * 4);
        ctx.stroke();
      }

      // Carved ring grooves
      ctx.strokeStyle = 'rgba(10,13,18,0.85)'; ctx.lineWidth = 5;
      ctx.beginPath(); ctx.arc(C, C, S * 0.442, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = 'rgba(170,190,210,0.14)'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(C, C, S * 0.442 + 4, 0, Math.PI * 2); ctx.stroke();

      // Deep weathered dark-obsidian outer border ring
      ctx.strokeStyle = '#1a222c'; ctx.lineWidth = S * 0.062;
      ctx.beginPath(); ctx.arc(C, C, S * 0.468, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = 'rgba(245,213,138,0.55)'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(C, C, S * 0.434, 0, Math.PI * 2); ctx.stroke();   // gold inlay line
      ctx.strokeStyle = 'rgba(255,244,210,0.28)'; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.arc(C, C, S * 0.496, 0, Math.PI * 2); ctx.stroke();   // rim highlight

      // Obsidian inner disc under the rose
      ctx.fillStyle = '#12181f';
      ctx.beginPath(); ctx.arc(C, C, S * 0.395, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = 'rgba(245,213,138,0.40)'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(C, C, S * 0.395, 0, Math.PI * 2); ctx.stroke();

      // Luminous antique-gold & pale-ivory compass rose (8-point star)
      const R1 = S * 0.385, R2 = S * 0.155;
      const gold = ctx.createRadialGradient(C, C, 0, C, C, R1);
      gold.addColorStop(0, '#fff4d2');
      gold.addColorStop(0.45, '#f5d58a');
      gold.addColorStop(1, '#a97c2f');
      ctx.shadowColor = 'rgba(245,213,138,0.85)'; ctx.shadowBlur = 20;
      ctx.fillStyle = gold;
      ctx.beginPath();
      for (let i = 0; i < 16; i++) {
        const a = (i / 16) * Math.PI * 2 - Math.PI / 2;   // first point north-up
        const r = (i % 2 === 0) ? R1 : R2;
        const x = C + Math.cos(a) * r, y = C + Math.sin(a) * r;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath(); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = 'rgba(58,42,12,0.80)'; ctx.lineWidth = 2;   // carved separation
      ctx.stroke();

      // Alternating half-tone facets: dark facet per star arm (crisp light/shadow)
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2 - Math.PI / 2;
        const aB = a - Math.PI / 8;
        ctx.fillStyle = 'rgba(122,88,30,0.55)';
        ctx.beginPath();
        ctx.moveTo(C, C);
        ctx.lineTo(C + Math.cos(aB) * R2, C + Math.sin(aB) * R2);
        ctx.lineTo(C + Math.cos(a) * R1, C + Math.sin(a) * R1);
        ctx.closePath(); ctx.fill();
      }

      // Ivory cardinal glints + hub medallion
      ctx.strokeStyle = 'rgba(255,244,210,0.92)'; ctx.lineWidth = 3; ctx.lineCap = 'round';
      for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2 - Math.PI / 2;
        ctx.beginPath();
        ctx.moveTo(C + Math.cos(a) * S * 0.20, C + Math.sin(a) * S * 0.20);
        ctx.lineTo(C + Math.cos(a) * S * 0.36, C + Math.sin(a) * S * 0.36);
        ctx.stroke();
      }
      ctx.fillStyle = '#f5d58a';
      ctx.beginPath(); ctx.arc(C, C, S * 0.052, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#fff4d2';
      ctx.beginPath(); ctx.arc(C, C, S * 0.028, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = 'rgba(58,42,12,0.85)'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(C, C, S * 0.052, 0, Math.PI * 2); ctx.stroke();

      // CircleGeometry UVs span the full unit square — clip to the disc so corners stay clear
      ctx.globalCompositeOperation = 'destination-in';
      ctx.beginPath(); ctx.arc(C, C, C, 0, Math.PI * 2); ctx.fill();
      ctx.globalCompositeOperation = 'source-over';
    }

    const tex = new THREE.CanvasTexture(cv);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = renderer.capabilities ? renderer.capabilities.getMaxAnisotropy() : 1;

    const medGeo = new THREE.CircleGeometry(3.6, 48);
    const medMat = new THREE.MeshStandardMaterial({
      map: tex, roughness: 0.48, metalness: 0.25,
      transparent: true, opacity: 0.94, depthWrite: false,
    });
    const medallion = new THREE.Mesh(medGeo, medMat);
    medallion.name = 'gauntlet_sanctum_plaza_medallion';
    medallion.rotation.x = -Math.PI / 2;
    medallion.position.set(0, G.groundHeightAt ? G.groundHeightAt(0, 0.4) + 0.04 : 0.04, 0.4);
    medallion.receiveShadow = true;
    medallion.userData.isUtilitySurface = true;   // engine surface budget: utility, not a hero prop
    scene.add(medallion);
  }

  // ─────────────────────────────────────────────────────────────────
  // 10. ANIMATION TICK
  // ─────────────────────────────────────────────────────────────────
  let t = 0;
  registerTick((delta) => {
    t += delta;
    skyDomeMat.uniforms.uTime.value = t;   // slow-drift cumulus wisps
    const arr = particles.geometry.attributes.position.array;
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      arr[i * 3 + 1] += 0.012 * delta;
      arr[i * 3] += Math.sin(t * 0.25 + i * 0.08) * 0.002 * delta;
      if (arr[i * 3 + 1] > 110) {
        arr[i * 3 + 1] = 3;
        arr[i * 3] = (Math.random() - 0.5) * 400;
        arr[i * 3 + 2] = (Math.random() - 0.5) * 400;
      }
    }
    particles.geometry.attributes.position.needsUpdate = true;

    for (let si = 0; si < lightShafts.length; si++) {
      const child = lightShafts[si];
      if (child && child.material && child.material.opacity !== undefined) {
        child.material.opacity = 0.05 + Math.sin(t * 0.4 + child.position.x * 0.1) * 0.018;
      }
    }
  });

  console.log('[gauntlet] lane_01 r06: aethergate_frontier — BotW sun 3.35/hemi 0.56 contrast + carved Sanctum plaza compass medallion');

}