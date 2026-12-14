// CereWorld 1000x Gauntlet Module: lane_01_lighting_horizons (target: aethergate_frontier)
// G = window.__cereGauntlet ({ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, starterCar, gltfLoader, worldId, groundHeightAt, registerTick })
if (!G) return;

// Aethergate Frontier: AAA golden-hour atmosphere — Zelda/BotW/Ghost of Tsushima bar
// Round 3: Aggressive PBR upgrade + saturation boost + shadow enablement + sky dome

if (G.worldId === 'aethergate_frontier') {
  const { THREE, scene, camera, renderer, sunLight, hemiLight, gltfLoader, registerTick } = G;
  if (!THREE || !scene || !camera || !registerTick) return;

  // ─────────────────────────────────────────────────────────────────
  // 1. ATMOSPHERIC FOG: Warm golden haze
  // ─────────────────────────────────────────────────────────────────
  scene.fog = new THREE.FogExp2(0xc8956a, 0.0068);
  scene.background = new THREE.Color(0x5a8fb0);

  // ─────────────────────────────────────────────────────────────────
  // 2. RENDERER: Cinematic tone mapping + shadow config
  // ─────────────────────────────────────────────────────────────────
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.72;  // Darker to match ref luminance ~70
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  // ─────────────────────────────────────────────────────────────────
  // 3. SUN: Golden-hour directional with crisp shadow map
  // ─────────────────────────────────────────────────────────────────
  if (sunLight) {
    sunLight.color.setHex(0xffb840);
    sunLight.intensity = 2.6;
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
    hemiLight.color.setHex(0x6090b0);    // Cool blue sky fill
    hemiLight.groundColor.setHex(0x5a4020); // Warm earth bounce
    hemiLight.intensity = 0.35;          // Low fill so shadows read clearly
  }

  // ─────────────────────────────────────────────────────────────────
  // 4. SCENE-WIDE SHADOW + PBR UPGRADE — fires on every tick until done
  //    Upgrades flat materials to MeshStandardMaterial PBR,
  //    boosts saturation, enables shadow casting/receiving
  // ─────────────────────────────────────────────────────────────────
  let pbrUpgradeDone = false;
  let upgradeAttempts = 0;

  function doPBRUpgrade() {
    let upgraded = 0;
    scene.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.castShadow = true;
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
            // Boost saturation on existing PBR materials (ref saturation 0.561 vs our 0.389)
            if (mat.color) {
              const hsl = {};
              mat.color.getHSL(hsl);
              // Boost saturation by 60% toward ref target
              mat.color.setHSL(hsl.h, Math.min(hsl.s * 1.6, 0.95), hsl.l);
            }
            mat.roughness = Math.max(0.28, Math.min(mat.roughness || 0.7, 0.90));
            mat.metalness = Math.min(mat.metalness || 0.0, 0.20);
            mat.envMapIntensity = 1.4;
            mat.needsUpdate = true;
            upgraded++;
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
      uTopColor:    { value: new THREE.Color(0x0d2a4a) },
      uHorizonColor:{ value: new THREE.Color(0xe89040) },
      uBottomColor: { value: new THREE.Color(0xb06030) },
      uSunDir:      { value: new THREE.Vector3(0.7, 0.35, -0.3).normalize() },
      uSunColor:    { value: new THREE.Color(0xffd080) },
    },
    vertexShader: `
      varying vec3 vWorldPos;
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
  // 6. DISTANT MOUNTAIN SILHOUETTES — strong value separation from sky
  // ─────────────────────────────────────────────────────────────────
  const mountainConfigs = [
    { file: 'gothic_castle_keep.glb',      x: -350, z: -400, scale: 3.8, rot: 0.3,  color: 0x1a2535 },
    { file: 'fantasy_watchtower_3d.glb',   x:  280, z: -380, scale: 3.0, rot: 1.2,  color: 0x253040 },
    { file: 'zen_pagoda_shrine_3d.glb',    x: -180, z: -420, scale: 2.4, rot: 2.1,  color: 0x152030 },
    { file: 'observatory_tower_3d.glb',    x:  350, z: -350, scale: 2.7, rot: 0.8,  color: 0x1e2d3d },
    { file: 'fantasy_stone_arch_3d.glb',   x: -400, z: -300, scale: 2.2, rot: 1.5,  color: 0x2a3545 },
    { file: 'gothic_castle_keep.glb',      x:  150, z: -450, scale: 3.2, rot: 2.8,  color: 0x152030 },
    { file: 'fantasy_watchtower_3d.glb',   x: -280, z: -380, scale: 2.8, rot: 0.5,  color: 0x1e2d3d },
    { file: 'zen_pagoda_shrine_3d.glb',    x:  400, z: -320, scale: 2.5, rot: 1.9,  color: 0x203040 },
    { file: 'gothic_castle_keep.glb',      x:   50, z: -480, scale: 4.0, rot: 1.1,  color: 0x101828 },
    { file: 'observatory_tower_3d.glb',    x: -100, z: -460, scale: 3.5, rot: 2.4,  color: 0x182535 },
  ];

  mountainConfigs.forEach((cfg, idx) => {
    gltfLoader.load(`/v1/media/files/${cfg.file}`, (gltf) => {
      const mountain = gltf.scene;
      mountain.position.set(cfg.x, 0, cfg.z);
      mountain.scale.setScalar(cfg.scale);
      mountain.rotation.y = cfg.rot;
      mountain.name = `gauntlet_horizon_peak_${idx}`;
      mountain.traverse((child) => {
        if (child.isMesh && child.material) {
          const mat = child.material.clone();
          if (mat.color) {
            // Dark silhouette colors for strong value separation from sky
            mat.color.lerp(new THREE.Color(cfg.color), 0.90);
            mat.roughness = 0.98;
            mat.metalness = 0.0;
          }
          if (mat.emissive) mat.emissive.setHex(0x000000);
          child.material = mat;
          child.castShadow = false;
          child.receiveShadow = false;
        }
      });
      mountain.userData.isSculptedGlb = true;
      mountain.userData.mountedGlbRoot = true;
      scene.add(mountain);
    });
  });

  // ─────────────────────────────────────────────────────────────────
  // 7. DISTANT TREE LINE — dark forest silhouette edge
  // ─────────────────────────────────────────────────────────────────
  const treeConfigs = [
    { x: -220, z: -260, scale: 2.8 }, { x: -160, z: -290, scale: 2.4 },
    { x:  -90, z: -270, scale: 3.0 }, { x:  -30, z: -300, scale: 2.2 },
    { x:   60, z: -280, scale: 2.8 }, { x:  120, z: -265, scale: 2.5 },
    { x:  170, z: -295, scale: 2.9 }, { x:  230, z: -275, scale: 2.6 },
    { x: -280, z: -250, scale: 2.3 }, { x:  290, z: -255, scale: 2.7 },
    { x:    0, z: -310, scale: 3.2 }, { x: -130, z: -305, scale: 2.6 },
  ];

  treeConfigs.forEach((cfg, idx) => {
    gltfLoader.load('/v1/media/files/fantasy_oak_tree_3d.glb', (gltf) => {
      const tree = gltf.scene;
      tree.position.set(cfg.x, 0, cfg.z);
      tree.scale.setScalar(cfg.scale);
      tree.rotation.y = (idx * 1.37) % (Math.PI * 2);
      tree.name = `gauntlet_horizon_tree_${idx}`;
      tree.traverse((child) => {
        if (child.isMesh && child.material) {
          const mat = child.material.clone();
          if (mat.color) {
            // Very dark forest silhouette
            mat.color.lerp(new THREE.Color(0x0a1a10), 0.85);
            mat.roughness = 0.99;
            mat.metalness = 0.0;
          }
          child.material = mat;
          child.castShadow = false;
          child.receiveShadow = false;
        }
      });
      tree.userData.isSculptedGlb = true;
      tree.userData.mountedGlbRoot = true;
      scene.add(tree);
    });
  });

  // ─────────────────────────────────────────────────────────────────
  // 8. ATMOSPHERIC GOLDEN DUST PARTICLES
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

  const pMat = new THREE.PointsMaterial({
    size: 2.0, vertexColors: true, transparent: true, opacity: 0.30,
    blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true
  });
  const particles = new THREE.Points(pGeo, pMat);
  particles.name = 'gauntlet_vfx_particles';
  scene.add(particles);

  // ─────────────────────────────────────────────────────────────────
  // 9. CONTACT SHADOW DISCS — grounded AO under scene objects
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
  // 10. LIGHT SHAFTS — soft volumetric god-ray planes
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
  // 11. ANIMATION TICK
  // ─────────────────────────────────────────────────────────────────
  let t = 0;
  registerTick((delta) => {
    t += delta;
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

  console.log('[gauntlet] lane_01 r03: aethergate_frontier — aggressive PBR + saturation boost + dark silhouettes');

} else if (G.worldId === 'zen_sanctuary') {
  const { THREE, scene, hemiLight, renderer } = G;
  scene.fog = new THREE.FogExp2(0xd8cfc0, 0.007);
  scene.background = new THREE.Color(0xc8bfae);
  if (hemiLight) {
    hemiLight.color.setHex(0xfff5e0);
    hemiLight.groundColor.setHex(0xc4a878);
    hemiLight.intensity = 0.75;
  }
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.9;
  console.log('[gauntlet] lane_01: zen_sanctuary warm mist applied');
}
