// CereWorld 1000x Gauntlet Module: lane_02_neon_harbor (target: neon_harbor)
// BLADE RUNNER cyan/teal night canyon + bright atmospheric horizon to close luminance gap.
// R4: Removed 50 redundant GLB clones, added skyline ring, batched InstancedMesh
if (!G) return;

if (G.worldId === 'neon_harbor') {
  const { THREE, scene, camera, renderer, registerTick } = G;

  const TEAL_MIST = 0x061926;
  const CYAN_KEY = 0x38bdf8;
  const VIOLET = 0xaa44ff;
  const CHARCOAL = 0x0a1520;

  // ---- 0. EXPOSURE & ATMOSPHERE SETTLE GUARD (survives async applyAtmosphere) ----
  const _applyNeonAtmosphere = () => {
    if (renderer) {
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.15;
    }
    scene.fog = new THREE.FogExp2(TEAL_MIST, 0.0085);
    scene.background = new THREE.Color(0x050f1d);
    if (G.sunLight) {
      G.sunLight.color.setHex(CYAN_KEY);
      G.sunLight.intensity = 2.2;
      G.sunLight.position.set(140, 110, -70);
      G.sunLight.castShadow = true;
    }
    if (G.hemiLight) {
      G.hemiLight.color.setHex(0x2a5578);
      G.hemiLight.groundColor.setHex(0x0a1624);
      G.hemiLight.intensity = 2.6;
    }
    // Hide bright white circular floor ring on neon_harbor without touching sculpted GLBs
    scene.traverse((obj) => {
      if (!obj || !obj.isMesh || !obj.geometry) return;
      const gtype = obj.geometry.type || '';
      const nm = String(obj.name || '').toLowerCase();
      if ((gtype === 'RingGeometry' || gtype === 'TorusGeometry' || nm.includes('sanctumring')) && obj.position && obj.position.y < 1.0 && !nm.startsWith('gauntlet_')) {
        obj.visible = false;
      }
    });
  };
    // ---- CRITICAL: kill blood-red floor reflection (boot / 450ms / 1600ms) ----
    scene.traverse((obj) => {
      if (!obj) return;
      // (a) HemisphereLight (incl. base biome noirHemi): cool sky, deep-navy ground.
      //     Rust-orange 0x8a3b18 bounce must NEVER tint the wet floor red.
      if (obj.isHemisphereLight) {
        obj.color.setHex(0x38bdf8);
        obj.groundColor.setHex(0x0c1c2e);
        return;
      }
      // (b) Crimson point fixtures (e.g. base biome cLight2 0xf43f5e) -> neon-indigo,
      //     clamped so they cannot wash the asphalt arterial red.
      if (obj.isPointLight && obj.color) {
        const c = obj.color;
        if (c.r > 0.72 && c.g < 0.45) {
          c.setHex(0x6366f1);
          obj.intensity = Math.min(obj.intensity, 1.8);
        }
        return;
      }
      // (c) WetMirrorAsphalt: dark reflective Night City street, not red-lit tar.
      if (obj.name === 'WetMirrorAsphalt' && obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((mat) => {
          if (!mat || !mat.color || obj.userData._wetAsphaltTuned) return;
          obj.userData._wetAsphaltTuned = true;
          mat.color.setHex(0x101926);
          mat.roughness = 0.36;
          mat.metalness = 0.48;
          mat.envMapIntensity = 1.6;
          if ('clearcoat' in mat) {
            mat.clearcoat = 0.62;
            mat.clearcoatRoughness = 0.16;
          }
          mat.needsUpdate = true;
        });
      }
    });
    // Foreground street/storefront visibility lift (mean luminance 26 -> ~55-65)
    if (!scene.getObjectByName('gauntlet_street_cyan_fill')) {
      const cyanFill = new THREE.PointLight(0x38bdf8, 2.4, 55);
      cyanFill.position.set(6, 9, 4);
      cyanFill.name = 'gauntlet_street_cyan_fill';
      cyanFill.userData.isUtilitySurface = true;
      scene.add(cyanFill);
    }
    if (!scene.getObjectByName('gauntlet_ramen_amber_fill')) {
      const amberFill = new THREE.PointLight(0xffb454, 1.8, 35);
      amberFill.position.set(-10, 6, -8);
      amberFill.name = 'gauntlet_ramen_amber_fill';
      amberFill.userData.isUtilitySurface = true;
      scene.add(amberFill);
    }
  _applyNeonAtmosphere();
  setTimeout(_applyNeonAtmosphere, 450);
  setTimeout(_applyNeonAtmosphere, 1600);
  if (typeof document !== 'undefined' && !document.getElementById('gauntlet_neon_hud_css')) {
    const st = document.createElement('style');
    st.id = 'gauntlet_neon_hud_css';
    st.textContent = '#gameHudPill, #desktopSkillOrbs { display: none !important; }';
    (document.head || document.documentElement).appendChild(st);
  }
  const ambientFill = new THREE.AmbientLight(0x1a3c58, 1.8);
  ambientFill.name = 'gauntlet_ambient_fill';
  scene.add(ambientFill);

  const rimLight = new THREE.DirectionalLight(VIOLET, 1.2);
  rimLight.position.set(-120, 60, 100);
  rimLight.name = 'gauntlet_rim_light';
  scene.add(rimLight);


  // ---- 3. FOG-GRADIENT SKY DOME: bright luminous horizon -> deep zenith ----
  const skyGeo = new THREE.SphereGeometry(900, 48, 32);
  const skyPos = skyGeo.attributes.position;
  const skyCol = new Float32Array(skyPos.count * 3);
  const zenith = new THREE.Color(0x0a1a2e);
  const horizon = new THREE.Color(0x3d7ea6);
  const glow = new THREE.Color(0x66b8d8);
  const under = new THREE.Color(TEAL_MIST);
  const tmp = new THREE.Color();
  for (let i = 0; i < skyPos.count; i++) {
    const y = skyPos.getY(i) / 900;
    if (y >= 0) {
      const band = Math.exp(-Math.pow(y * 5.0, 2));
      tmp.copy(zenith).lerp(horizon, Math.pow(1 - y, 1.8));
      tmp.r += glow.r * band * 0.45;
      tmp.g += glow.g * band * 0.45;
      tmp.b += glow.b * band * 0.45;
    } else {
      tmp.copy(under);
    }
    skyCol[i * 3] = tmp.r; skyCol[i * 3 + 1] = tmp.g; skyCol[i * 3 + 2] = tmp.b;
  }
  skyGeo.setAttribute('color', new THREE.BufferAttribute(skyCol, 3));
  const skyDome = new THREE.Mesh(skyGeo, new THREE.MeshBasicMaterial({
    vertexColors: true,
    side: THREE.BackSide,
    fog: false,
    depthWrite: false
  }));
  skyDome.name = 'gauntlet_sky_dome';
  skyDome.renderOrder = -10;
  scene.add(skyDome);

  // Sun disk with glow
  const sunDiskGeo = new THREE.CircleGeometry(45, 48);
  const sunDisk = new THREE.Mesh(sunDiskGeo, new THREE.MeshBasicMaterial({
    color: 0xaaddee,
    transparent: true,
    opacity: 0.9,
    fog: false,
    depthWrite: false,
    blending: THREE.AdditiveBlending
  }));
  sunDisk.position.set(300, 160, -650);
  sunDisk.lookAt(0, 60, 0);
  sunDisk.name = 'gauntlet_sun_glow';
  scene.add(sunDisk);
  // Soft halo around sun
  const haloGeo = new THREE.CircleGeometry(140, 48);
  const halo = new THREE.Mesh(haloGeo, new THREE.MeshBasicMaterial({
    color: 0x2a6a8a,
    transparent: true,
    opacity: 0.35,
    fog: false,
    depthWrite: false,
    blending: THREE.AdditiveBlending
  }));
  halo.position.copy(sunDisk.position);
  halo.lookAt(0, 60, 0);
  halo.name = 'gauntlet_sun_halo';
  scene.add(halo);

  // ---- 4. CAMERA ----
  if (camera && camera.isPerspectiveCamera) {
    camera.fov = 84;
    camera.updateProjectionMatrix();
  }

  // ---- 5. GROUND: charcoal-blue wet asphalt with procedural micro-detail ----
  let detailTex = null;
  if (typeof document !== 'undefined') {
    const detailCanvas = document.createElement('canvas');
    detailCanvas.width = detailCanvas.height = 512;
    const dctx = detailCanvas.getContext('2d');
    if (dctx) {
      dctx.fillStyle = '#808080';
      dctx.fillRect(0, 0, 512, 512);
      for (let i = 0; i < 9000; i++) {
        const v = 100 + Math.floor(Math.random() * 56);
        dctx.fillStyle = 'rgb(' + v + ',' + v + ',' + v + ')';
        dctx.fillRect(Math.random() * 512, Math.random() * 512, 2, 2);
      }
      for (let i = 0; i < 70; i++) {
        const x = Math.random() * 512, y = Math.random() * 512;
        const g = dctx.createRadialGradient(x, y, 4, x, y, 26 + Math.random() * 40);
        g.addColorStop(0, 'rgba(60,60,60,0.5)');
        g.addColorStop(1, 'rgba(128,128,128,0)');
        dctx.fillStyle = g;
        dctx.fillRect(0, 0, 512, 512);
      }
      detailTex = new THREE.CanvasTexture(detailCanvas);
      detailTex.wrapS = detailTex.wrapT = THREE.RepeatWrapping;
      detailTex.repeat.set(24, 24);
    }
  }

  const groundGeo = new THREE.PlaneGeometry(1800, 1800, 128, 128);
  const groundMat = new THREE.MeshStandardMaterial({
    color: 0x14222e,
    metalness: 0.88,
    roughness: 0.24,
    roughnessMap: detailTex,
    bumpMap: detailTex,
    bumpScale: 0.4,
    envMapIntensity: 3.2
  });
  const groundPlane = new THREE.Mesh(groundGeo, groundMat);
  groundPlane.rotation.x = -Math.PI / 2;
  groundPlane.position.y = -0.5;
  groundPlane.receiveShadow = true;
  groundPlane.name = 'gauntlet_water_ripple';
  scene.add(groundPlane);

  // ---- 6. BATCHED NEON STRIPES (20 stripes -> 1 InstancedMesh) ----
  const stripeGeo = new THREE.PlaneGeometry(1600, 0.7, 1, 1);
  const stripeMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.6,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  const stripeInst = new THREE.InstancedMesh(stripeGeo, stripeMat, 20);
  stripeInst.name = 'gauntlet_neon_stripes_inst';
  stripeInst.userData.isUtilitySurface = true;
  const stripeDummy = new THREE.Object3D();
  for (let i = 0; i < 20; i++) {
    stripeDummy.position.set(0, -0.28, -480 + i * 50);
    stripeDummy.rotation.set(-Math.PI / 2, 0, 0);
    stripeDummy.updateMatrix();
    stripeInst.setMatrixAt(i, stripeDummy.matrix);
    // Alternate colors: cyan / blue
    stripeInst.setColorAt(i, new THREE.Color(i % 2 === 0 ? 0x22d3ee : 0x0ea5e9));
  }
  stripeInst.instanceMatrix.needsUpdate = true;
  if (stripeInst.instanceColor) stripeInst.instanceColor.needsUpdate = true;
  scene.add(stripeInst);

  // ---- 7. SKYLINE SILHOUETTE RING ----
  function makeSkylineTexture() {
    const cv = document.createElement('canvas');
    cv.width = 2048; cv.height = 512;
    const ctx = cv.getContext('2d');
    // Transparent upper canvas so the atmospheric horizon glows behind the silhouettes
    ctx.clearRect(0, 0, 2048, 512);
    const BASE = 512;
    const rand = (a, b) => a + Math.random() * (b - a);

    // Three parallax depth bands -> real atmospheric perspective, not a flat wall.
    const bands = [
      { n: 92, hMin: 60,  hMax: 205, fill: '#0b1a2c', win: false },
      { n: 72, hMin: 90,  hMax: 300, fill: '#071322', win: true  },
      { n: 48, hMin: 140, hMax: 400, fill: '#040b16', win: true  },
    ];
    const windowTints = ['#9fd8ef', '#22d3ee', '#f0b267', '#c58cf0'];
    bands.forEach((band, bi) => {
      const towers = [];
      for (let i = 0; i < band.n; i++) {
        const w = 14 + Math.random() * (bi === 2 ? 60 : 38);
        towers.push({ x: Math.random() * 2048, w: w, h: rand(band.hMin, band.hMax) });
      }
      towers.sort((a, b) => a.h - b.h);   // short first so tall towers overlap convincingly
      towers.forEach((b) => {
        const top = BASE - b.h;
        ctx.fillStyle = band.fill;
        ctx.fillRect(b.x, top, b.w, b.h);
        // Stepped setback crown: real towers taper instead of boxing out
        if (b.h > 170 && b.w > 22) {
          const stepH = b.h * 0.20;
          ctx.fillRect(b.x + b.w * 0.18, top - stepH * 0.5, b.w * 0.64, stepH * 0.5);
        }
        if (b.h > 300) ctx.fillRect(b.x + b.w * 0.5 - 1, top - 34, 2, 34);  // mast
        if (!band.win) return;
        // Crisp 2x3px micro-window grids on a 5px/7px pitch, alpha 0.25-0.55
        const cellW = 2, cellH = 3, pitchX = 5, pitchY = 7;
        const cols = Math.max(1, Math.floor((b.w - 6) / pitchX));
        const rows = Math.max(1, Math.floor((b.h - 14) / pitchY));
        const tint = windowTints[Math.floor(Math.random() * windowTints.length)];
        const litRate = bi === 2 ? 0.40 : 0.28;   // mostly dark glass
        ctx.fillStyle = tint;
        for (let ry = 0; ry < rows; ry++) {
          const litFloor = Math.random() < 0.10;   // occasional fully-lit office floor
          for (let cx = 0; cx < cols; cx++) {
            if (!litFloor && Math.random() > litRate) continue;
            ctx.globalAlpha = 0.25 + Math.random() * 0.30;
            ctx.fillRect(b.x + 3 + cx * pitchX, top + 8 + ry * pitchY, cellW, cellH);
          }
        }
        ctx.globalAlpha = 1.0;
        // Slim vertical neon blade sign (kanji column), never a coarse block
        if (bi === 2 && Math.random() > 0.55) {
          ctx.fillStyle = Math.random() > 0.5 ? '#e05fd8' : '#22d3ee';
          ctx.globalAlpha = 0.55;
          ctx.fillRect(b.x + b.w - 5, top + 16, 3, Math.min(46, b.h * 0.26));
          ctx.globalAlpha = 1.0;
        }
      });
    });

    // Soft cyan-teal mist up the bottom 120px so the skyline dissolves into the
    // scene fog instead of ending on a hard cut-off line.
    const mist = ctx.createLinearGradient(0, BASE - 120, 0, BASE);
    mist.addColorStop(0.00, 'rgba(34, 211, 238, 0.00)');
    mist.addColorStop(0.45, 'rgba(28, 168, 196, 0.16)');
    mist.addColorStop(1.00, 'rgba(12, 92, 112, 0.42)');
    ctx.globalCompositeOperation = 'source-atop';   // mist only on the silhouettes
    ctx.fillStyle = mist;
    ctx.fillRect(0, BASE - 120, 2048, 120);
    ctx.globalCompositeOperation = 'source-over';

    const tex = new THREE.CanvasTexture(cv);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  const skylineGeo = new THREE.CylinderGeometry(160, 160, 75, 64, 1, true);
  const skylineTex = makeSkylineTexture();
  const skylineMat = new THREE.MeshBasicMaterial({
    map: skylineTex,
    side: THREE.BackSide,
    transparent: true,
    opacity: 0.85,
    fog: false,
    depthWrite: false
  });
  const skylineRing = new THREE.Mesh(skylineGeo, skylineMat);
  skylineRing.position.set(0, 37, 0);
  skylineRing.name = 'gauntlet_sky_cyber_ring';
  skylineRing.userData.isUtilitySurface = true;
  scene.add(skylineRing);

  // ---- 8. BATCHED PUDDLES (22 puddles -> 1 InstancedMesh) ----
  // S106 fix: harsh white z-fighting street puddles -> subtle reflective water.
  // Lower opacity + polygon offset eliminates z-fighting with the ground plane.
  const puddleGeo = new THREE.CircleGeometry(4.5, 32);
  const puddleMat = new THREE.MeshStandardMaterial({
    color: 0x0b1628,
    metalness: 0.85,
    roughness: 0.12,
    envMapIntensity: 1.4,
    emissive: 0x0c2438,
    emissiveIntensity: 0.45,
    transparent: true,
    opacity: 0.52,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2
  });
  const puddleInst = new THREE.InstancedMesh(puddleGeo, puddleMat, 22);
  puddleInst.name = 'gauntlet_water_puddles_inst';
  puddleInst.userData.isUtilitySurface = true;
  puddleInst.receiveShadow = true;
  const puddleDummy = new THREE.Object3D();
  for (let i = 0; i < 22; i++) {
    const a = (i / 22) * Math.PI * 2 + Math.random() * 0.4;
    const r = 10 + Math.random() * 26;
    const px = Math.cos(a) * r;
    const pz = Math.sin(a) * r;
    const py = (G.groundHeightAt ? G.groundHeightAt(px, pz) : 0) + 0.03;
    puddleDummy.position.set(px, py, pz);
    puddleDummy.rotation.set(-Math.PI / 2, 0, 0);
    puddleDummy.scale.set(0.6 + Math.random() * 0.9, 0.6 + Math.random() * 0.9, 1);
    puddleDummy.updateMatrix();
    puddleInst.setMatrixAt(i, puddleDummy.matrix);
    // Alternate emissive colors
    puddleInst.setColorAt(i, new THREE.Color(i % 2 === 0 ? 0x0a1a26 : 0x160a26));
  }
  puddleInst.instanceMatrix.needsUpdate = true;
  if (puddleInst.instanceColor) puddleInst.instanceColor.needsUpdate = true;
  scene.add(puddleInst);

  // ---- 9. BATCHED VOLUMETRIC LIGHT SHAFTS (16 shafts -> 1 InstancedMesh) ----
  const shaftGeo = new THREE.PlaneGeometry(4, 110, 1, 1);
  const shaftMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.045,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false
  });
  const shaftInst = new THREE.InstancedMesh(shaftGeo, shaftMat, 16);
  shaftInst.name = 'gauntlet_fog_shafts_inst';
  shaftInst.userData.isUtilitySurface = true;
  const shaftDummy = new THREE.Object3D();
  for (let i = 0; i < 16; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = 36 + Math.random() * 44;
    shaftDummy.position.set(Math.cos(a) * r, 52, Math.sin(a) * r);
    shaftDummy.rotation.set(0, a + Math.PI / 2, 0);
    shaftDummy.updateMatrix();
    shaftInst.setMatrixAt(i, shaftDummy.matrix);
    // Alternate colors
    shaftInst.setColorAt(i, new THREE.Color(i % 2 === 0 ? 0x164e63 : 0x3b0764));
  }
  shaftInst.instanceMatrix.needsUpdate = true;
  if (shaftInst.instanceColor) shaftInst.instanceColor.needsUpdate = true;
  scene.add(shaftInst);

  // ---- 10. STYLE EXISTING MEGATOWERS (no GLB clones, idempotent) ----
  const _styleMegatowers = () => {
    scene.traverse((obj) => {
      if (!obj || !obj.isMesh) return;
      const nm = String(obj.name || '').toLowerCase();
      // Check if this mesh or an ancestor is a megatower
      let ancestor = obj;
      let isMegatower = false;
      while (ancestor) {
        const anm = String(ancestor.name || '').toLowerCase();
        if (anm.includes('neon_megatower') || anm.includes('sculptedbldg_')) {
          isMegatower = true;
          break;
        }
        ancestor = ancestor.parent;
      }
      if (!isMegatower) return;
      // Idempotency guard: skip if already styled
      if (obj.userData._megatowerStyled) return;
      obj.userData._megatowerStyled = true;

      if (obj.material) {
        const mat = obj.material.clone();
        // Dark Night City glass-and-steel architecture
        if (mat.color) {
          mat.color.setHex(0x1a2535); // dark cool slate albedo
        }
        mat.metalness = 0.75;
        mat.roughness = 0.28;
        // Subtle emissive, NOT bright cyan/pink wash
        if (mat.emissive) {
          mat.emissive.setHex(0x0a1a2e);
          mat.emissiveIntensity = 0.12; // <= 0.14
        }
        obj.material = mat;
      }
    });
  };
  setTimeout(_styleMegatowers, 500);
  setTimeout(_styleMegatowers, 1800);

  // ---- 11. MIST PARTICLES ----
  const particleCount = 1600;
  const pGeo = new THREE.BufferGeometry();
  const pPos = new Float32Array(particleCount * 3);
  const pCol = new Float32Array(particleCount * 3);
  for (let i = 0; i < particleCount; i++) {
    pPos[i * 3] = (Math.random() - 0.5) * 260;
    pPos[i * 3 + 1] = 1 + Math.random() * 70;
    pPos[i * 3 + 2] = (Math.random() - 0.5) * 260;
    const m = Math.random();
    if (m > 0.55) {
      pCol[i * 3] = 0.15; pCol[i * 3 + 1] = 0.75 + Math.random() * 0.25; pCol[i * 3 + 2] = 0.95;
    } else if (m > 0.25) {
      pCol[i * 3] = 0.7 + Math.random() * 0.3; pCol[i * 3 + 1] = 0.2; pCol[i * 3 + 2] = 0.95;
    } else {
      pCol[i * 3] = 0.15; pCol[i * 3 + 1] = 0.65 + Math.random() * 0.3; pCol[i * 3 + 2] = 0.75;
    }
  }
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
  let _mistMap = null;
  if (typeof document !== 'undefined') {
    const mc = document.createElement('canvas');
    mc.width = mc.height = 32;
    const mctx = mc.getContext('2d');
    if (mctx) {
      const mg = mctx.createRadialGradient(16, 16, 1, 16, 16, 15);
      mg.addColorStop(0, 'rgba(255,255,255,0.95)');
      mg.addColorStop(0.45, 'rgba(255,255,255,0.35)');
      mg.addColorStop(1, 'rgba(255,255,255,0.0)');
      mctx.fillStyle = mg;
      mctx.fillRect(0, 0, 32, 32);
      _mistMap = new THREE.CanvasTexture(mc);
    }
  }
  const particles = new THREE.Points(pGeo, new THREE.PointsMaterial({
    size: 0.65,
    map: _mistMap,
    alphaTest: 0.01,
    vertexColors: true,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  }));
  particles.name = 'gauntlet_vfx_particles';
  scene.add(particles);

  // ---- 12. SPINNER TRAFFIC ----
  const spinnerTrails = [];
  for (let i = 0; i < 22; i++) {
    const pts = [];
    const h = 45 + Math.random() * 90;
    const r = 70 + Math.random() * 110;
    const wave = 6 + Math.random() * 14;
    const off = Math.random() * Math.PI * 2;
    for (let j = 0; j <= 64; j++) {
      const t = off + (j / 64) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(t) * r, h + Math.sin(t * 2.4) * wave, Math.sin(t) * r));
    }
    const tGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const tMat = new THREE.LineBasicMaterial({
      color: i % 3 === 0 ? 0x22d3ee : (i % 3 === 1 ? CYAN_KEY : VIOLET),
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    const trail = new THREE.Line(tGeo, tMat);
    trail.name = 'gauntlet_spinner_trail_' + i;
    trail.userData.speed = 0.0002 + Math.random() * 0.0003;
    scene.add(trail);
    spinnerTrails.push(trail);
  }

  // ---- 13. TICK ----
  registerTick((delta) => {
    const time = Date.now() * 0.001;
    for (let i = 0; i < spinnerTrails.length; i++) {
      const tr = spinnerTrails[i];
      tr.rotation.y += tr.userData.speed * delta * 60;
      tr.position.y = Math.sin(time * 0.4 + i) * 1.6;
    }
    const arr = particles.geometry.attributes.position.array;
    for (let i = 0; i < particleCount; i++) {
      arr[i * 3 + 1] += 0.012 * delta * 60;
      arr[i * 3] += Math.sin(time * 0.2 + i) * 0.008;
      if (arr[i * 3 + 1] > 72) arr[i * 3 + 1] = 1;
    }
    particles.geometry.attributes.position.needsUpdate = true;
  });

  console.log('[gauntlet] lane_02 r05: neon_harbor - crimson floor reflection killed, street fill lift, photoreal micro-window skyline');
}