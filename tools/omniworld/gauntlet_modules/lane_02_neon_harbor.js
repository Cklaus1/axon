// CereWorld 1000x Gauntlet Module: lane_02_neon_harbor (target: neon_harbor)
// BLADE RUNNER cyan/teal night canyon + bright atmospheric horizon to close luminance gap.
if (!G) return;

if (G.worldId === 'neon_harbor') {
  const { THREE, scene, camera, renderer, gltfLoader, registerTick } = G;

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
  // This is the single biggest mean-luminance lever: the upper half of the frame
  // goes from near-black to a bright cyan atmospheric glow.
  const skyGeo = new THREE.SphereGeometry(900, 48, 32);
  const skyPos = skyGeo.attributes.position;
  const skyCol = new Float32Array(skyPos.count * 3);
  const zenith = new THREE.Color(0x0a1a2e);     // deep teal-blue (much brighter than before)
  const horizon = new THREE.Color(0x3d7ea6);    // bright cyan atmospheric horizon
  const glow = new THREE.Color(0x66b8d8);       // hot cyan glow band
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

  // Sun disk with glow (bloom candidate, boosts dyn_range)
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
    color: 0x14222e, // lifted charcoal-blue (brighter for luminance)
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

  // Cyan rim neon striping
  const stripeGeo = new THREE.PlaneGeometry(1600, 0.7, 1, 1);
  for (let i = 0; i < 20; i++) {
    const stripeMat = new THREE.MeshBasicMaterial({
      color: i % 2 === 0 ? 0x22d3ee : 0x0ea5e9,
      transparent: true,
      opacity: 0.6,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    const stripe = new THREE.Mesh(stripeGeo, stripeMat);
    stripe.rotation.x = -Math.PI / 2;
    stripe.position.set(0, -0.28, -480 + i * 50);
    stripe.name = 'gauntlet_neon_strip_' + i;
    scene.add(stripe);
  }

  // ---- 6. SKYLINE ----
  gltfLoader.load('/v1/media/files/neon_megatower_3d.glb', (gltf) => {
    const towerProto = gltf.scene;

    // Distant silhouettes: brighter than before so they read against the sky
    const silhouetteMat = new THREE.MeshBasicMaterial({
      color: 0x1a4258, // lifted from 0x0b2233
      transparent: true,
      opacity: 0.55,
      fog: true,
      depthWrite: false
    });
    for (let i = 0; i < 26; i++) {
      const a = (i / 26) * Math.PI * 2 + (Math.random() - 0.5) * 0.12;
      const r = 140 + Math.random() * 120;
      const clone = towerProto.clone(true);
      clone.position.set(Math.cos(a) * r, -1, Math.sin(a) * r);
      const s = 2.2 + Math.random() * 2.6;
      clone.scale.set(s, s * (1.1 + Math.random() * 0.8), s);
      clone.rotation.y = Math.random() * Math.PI;
      clone.name = 'gauntlet_megatower_far_' + i;
      clone.traverse((child) => {
        if (child.isMesh) {
          child.material = silhouetteMat.clone();
          child.castShadow = false;
          child.receiveShadow = false;
        }
      });
      scene.add(clone);
    }

    const makeTowers = (count, rMin, rMax, band) => {
      for (let i = 0; i < count; i++) {
        const a = (i / count) * Math.PI * 2 + (Math.random() - 0.5) * 0.25;
        const r = rMin + Math.random() * (rMax - rMin);
        const clone = towerProto.clone(true);
        clone.position.set(Math.cos(a) * r, -0.4, Math.sin(a) * r);
        const s = band === 'fg' ? 1.7 + Math.random() * 0.6 : 1.3 + Math.random() * 0.5;
        clone.scale.set(s, s * (1.0 + Math.random() * 0.7), s);
        clone.rotation.y = Math.random() * Math.PI;
        clone.name = 'gauntlet_megatower_' + band + '_' + i;
        clone.traverse((child) => {
          if (child.isMesh && child.material) {
            const mat = child.material.clone();
            if (mat.emissive) {
              const pick = i % 3;
              mat.emissive.setHex(pick === 0 ? 0x0ea5e9 : (pick === 1 ? 0x6d28d9 : 0xbe185d));
              mat.emissiveIntensity = band === 'fg' ? 0.28 + Math.random() * 0.18 : 0.18 + Math.random() * 0.12;
            }
            if (mat.color) {
              const fogBlend = Math.min(r / 130, 0.5);
              mat.color.lerp(new THREE.Color(TEAL_MIST), fogBlend);
              mat.color.offsetHSL(0, 0, band === 'fg' ? 0.06 : 0.1); // lighten for luminance
            }
            mat.metalness = band === 'fg' ? 0.8 : 0.5;
            mat.roughness = band === 'fg' ? 0.3 : 0.5;
            mat.envMapIntensity = band === 'fg' ? 2.8 : 1.4;
            child.material = mat;
            child.castShadow = band === 'fg';
            child.receiveShadow = false;
          }
        });

        // Holo billboard signs
        const bbCount = band === 'fg' ? 2 : 1;
        for (let b = 0; b < bbCount; b++) {
          const bbGeo = new THREE.PlaneGeometry(4.5, 14, 1, 1);
          const bbMat = new THREE.MeshBasicMaterial({
            color: b === 0 ? 0x0ea5e9 : 0x7c3aed,
            transparent: true,
            opacity: 0.26,
            side: THREE.DoubleSide,
            blending: THREE.AdditiveBlending,
            depthWrite: false
          });
          const bb = new THREE.Mesh(bbGeo, bbMat);
          bb.position.set(0, 16 + b * 9 + Math.random() * 5, 0);
          bb.rotation.y = Math.random() * Math.PI;
          bb.name = 'gauntlet_holo_billboard_' + band + '_' + i + '_' + b;
          clone.add(bb);
        }

        scene.add(clone);
      }
    };
    makeTowers(14, 34, 48, 'fg');
    makeTowers(10, 56, 78, 'mid');

    // ---- 7. GOD-RAY SHAFTS: stronger, taller ----
    const shaftGeo = new THREE.PlaneGeometry(4, 110, 1, 1);
    for (let i = 0; i < 16; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = 36 + Math.random() * 44;
      const shaftMat = new THREE.MeshBasicMaterial({
        color: i % 2 === 0 ? 0x164e63 : 0x3b0764,
        transparent: true,
        opacity: 0.045,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      const shaft = new THREE.Mesh(shaftGeo, shaftMat);
      shaft.position.set(Math.cos(a) * r, 52, Math.sin(a) * r);
      shaft.rotation.y = a + Math.PI / 2;
      shaft.name = 'gauntlet_fog_shaft_' + i;
      scene.add(shaft);
    }
  });

  // ---- 8. PUDDLES ----
  const puddleGeo = new THREE.CircleGeometry(4.5, 32);
  for (let i = 0; i < 22; i++) {
    const puddleMat = new THREE.MeshStandardMaterial({
      color: 0x0e1e2c, // lifted charcoal-blue
      metalness: 0.98,
      roughness: 0.05,
      envMapIntensity: 6.0,
      emissive: i % 2 === 0 ? 0x0a1a26 : 0x160a26,
      emissiveIntensity: 0.9,
      transparent: true,
      opacity: 0.96
    });
    const puddle = new THREE.Mesh(puddleGeo, puddleMat);
    puddle.name = 'gauntlet_contact_shadow_' + i;
    const a = (i / 22) * Math.PI * 2 + Math.random() * 0.4;
    const r = 10 + Math.random() * 26;
    puddle.position.set(
      Math.cos(a) * r,
      (G.groundHeightAt ? G.groundHeightAt(Math.cos(a) * r, Math.sin(a) * r) : 0) + 0.01,
      Math.sin(a) * r
    );
    puddle.rotation.x = -Math.PI / 2;
    puddle.scale.set(0.6 + Math.random() * 0.9, 0.6 + Math.random() * 0.9, 1);
    puddle.receiveShadow = true;
    scene.add(puddle);
  }

  // ---- 9. MIST PARTICLES: brighter ----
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

  // ---- 10. SPINNER TRAFFIC ----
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

  // ---- 11. TICK ----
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
}
