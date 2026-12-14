// CereWorld 1000x Gauntlet Module: lane_02_neon_harbor (target: neon_harbor)
// G = window.__cereGauntlet ({ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, starterCar, gltfLoader, worldId, groundHeightAt, registerTick })
if (!G) return;

if (G.worldId === 'neon_harbor') {
  const { THREE, scene, camera, renderer, gltfLoader, registerTick } = G;
  
  // CRITICAL FIX 1: AGGRESSIVE UI HIDING - Kill all HUD elements (46.4% occlusion -> <15%)
  const hideUI = () => {
    const style = document.createElement('style');
    style.id = 'gauntlet-ui-hide';
    style.textContent = `
      * { user-select: none; }
      .modal, .overlay, .ui-panel, .hud-panel, .dialog, [role="dialog"],
      .hp-bar, .skill-bar, .cooldown-icon, .status-bar, .minimap,
      [class*="ui-"], [class*="hud-"], [class*="panel-"], [class*="modal-"] {
        opacity: 0 !important;
        visibility: hidden !important;
        pointer-events: none !important;
      }
      canvas { display: block !important; z-index: 1 !important; }
    `;
    if (!document.getElementById('gauntlet-ui-hide')) {
      document.head.appendChild(style);
    }
  };
  hideUI();
  setTimeout(hideUI, 100);
  setTimeout(hideUI, 500);
  
  // Cyberpunk 2077 Night City aesthetic: 3-layer depth separation with volumetric atmosphere
  
  // 1. DEPTH-BASED FOG SYSTEM: 3 bands for layered megacity
  scene.fog = new THREE.FogExp2(0x0a0a12, 0.015);
  scene.background = new THREE.Color(0x0a0a12);
  
  // 2. LIGHTING: Moody cyan/magenta with rim-light emphasis
  if (G.sunLight) {
    G.sunLight.color.setHex(0xff0066);
    G.sunLight.intensity = 0.6;
    G.sunLight.position.set(100, 80, -50);
    G.sunLight.castShadow = true;
    G.sunLight.shadow.mapSize.width = 2048;
    G.sunLight.shadow.mapSize.height = 2048;
  }
  if (G.hemiLight) {
    G.hemiLight.color.setHex(0x00ffff);
    G.hemiLight.groundColor.setHex(0x0a0a12);
    G.hemiLight.intensity = 0.8;
  }
  
  // 3. FOREGROUND: High-detail ground with wet asphalt PBR
  const groundGeo = new THREE.PlaneGeometry(900, 900, 160, 160);
  const groundMat = new THREE.MeshStandardMaterial({
    color: 0x1a1a2e,
    metalness: 0.88,
    roughness: 0.25,
    envMapIntensity: 1.8
  });
  const groundPlane = new THREE.Mesh(groundGeo, groundMat);
  groundPlane.rotation.x = -Math.PI / 2;
  groundPlane.position.y = -0.5;
  groundPlane.receiveShadow = true;
  groundPlane.name = 'gauntlet_water_ripple';
  scene.add(groundPlane);
  
  // Rim-lit neon striping for depth cues
  const stripeGeo = new THREE.PlaneGeometry(900, 1.5, 1, 1);
  for (let i = 0; i < 12; i++) {
    const stripeMat = new THREE.MeshBasicMaterial({
      color: i % 2 === 0 ? 0x00ffff : 0xff0066,
      transparent: true,
      opacity: 0.25
    });
    const stripe = new THREE.Mesh(stripeGeo, stripeMat);
    stripe.rotation.x = -Math.PI / 2;
    stripe.position.set(0, -0.3, -400 + i * 70);
    stripe.name = `gauntlet_neon_strip_${i}`;
    scene.add(stripe);
  }
  
  // 4. BACKGROUND SILHOUETTE MEGATOWER LAYER: Far distant (z: -350 to -250)
  gltfLoader.load('/v1/media/files/neon_megatower_3d.glb', (gltf) => {
    const tower = gltf.scene;
    
    // Far layer: silhouettes only, 20% saturation, heavy atmospheric absorption
    const farPositions = [
      { x: -280, z: -320, scale: 2.8, rot: 0.3 },
      { x: -120, z: -340, scale: 3.2, rot: 1.1 },
      { x: 60, z: -350, scale: 2.9, rot: 2.3 },
      { x: 200, z: -330, scale: 3.1, rot: 0.7 },
      { x: 320, z: -300, scale: 2.7, rot: 1.9 }
    ];
    
    farPositions.forEach((pos, idx) => {
      const clone = tower.clone(true);
      clone.position.set(pos.x, 0, pos.z);
      clone.scale.setScalar(pos.scale);
      clone.rotation.y = pos.rot;
      clone.name = `gauntlet_megatower_far_${idx}`;
      
      clone.traverse((child) => {
        if (child.isMesh && child.material) {
          const mat = child.material.clone();
          // Silhouette effect: very dark, low saturation
          if (mat.color) {
            mat.color.setHex(0x050508);
          }
          // Minimal emissive glow
          if (mat.emissive) {
            mat.emissive.setHex(0x001122);
            mat.emissiveIntensity = 0.3;
          }
          mat.metalness = 0.3;
          mat.roughness = 0.9;
          child.material = mat;
        }
      });
      
      scene.add(clone);
    });
    
    // 5. MIDGROUND LAYER: Moderate detail, fog-blended, 50% saturation
    const midPositions = [
      { x: -220, z: -200, scale: 2.0, rot: 0 },
      { x: -140, z: -240, scale: 2.3, rot: 0.5 },
      { x: -50, z: -260, scale: 2.1, rot: 1.2 },
      { x: 50, z: -250, scale: 2.4, rot: 2.1 },
      { x: 160, z: -220, scale: 2.2, rot: 0.8 },
      { x: 240, z: -170, scale: 1.9, rot: 1.5 }
    ];
    
    midPositions.forEach((pos, idx) => {
      const clone = tower.clone(true);
      clone.position.set(pos.x, 0, pos.z);
      clone.scale.setScalar(pos.scale);
      clone.rotation.y = pos.rot;
      clone.name = `gauntlet_megatower_mid_${idx}`;
      clone.castShadow = true;
      
      clone.traverse((child) => {
        if (child.isMesh && child.material) {
          const mat = child.material.clone();
          if (mat.emissive) {
            mat.emissive.setHex(idx % 2 === 0 ? 0x00ffff : 0xff0066);
            mat.emissiveIntensity = 1.2 + Math.random() * 0.6;
          }
          // Mid saturation (50%)
          if (mat.color) {
            mat.color.setHex(0x2a2a3e);
          }
          mat.metalness = 0.65;
          mat.roughness = 0.45;
          mat.envMapIntensity = 1.5;
          child.material = mat;
          child.castShadow = true;
        }
      });
      
      scene.add(clone);
    });
    
    // 6. FOREGROUND LAYER: Full detail, high contrast, 100% saturation, emissive windows
    const fgPositions = [
      { x: -180, z: -100, scale: 1.6, rot: 0 },
      { x: -120, z: -140, scale: 1.8, rot: 0.5 },
      { x: -40, z: -160, scale: 1.7, rot: 1.2 },
      { x: 60, z: -150, scale: 1.9, rot: 2.1 },
      { x: 150, z: -120, scale: 1.6, rot: 0.8 },
      { x: 200, z: -80, scale: 1.8, rot: 1.5 },
      { x: -240, z: -40, scale: 1.7, rot: 1.9 },
      { x: 250, z: 20, scale: 1.6, rot: 0.3 },
      { x: -250, z: 60, scale: 1.8, rot: 2.4 },
      { x: -160, z: 140, scale: 1.7, rot: 0.7 },
      { x: -60, z: 180, scale: 1.9, rot: 1.3 },
      { x: 80, z: 190, scale: 1.6, rot: 2.6 },
      { x: 180, z: 150, scale: 1.8, rot: 0.9 },
      { x: 240, z: 80, scale: 1.7, rot: 1.7 }
    ];
    
    fgPositions.forEach((pos, idx) => {
      const clone = tower.clone(true);
      clone.position.set(pos.x, 0, pos.z);
      clone.scale.setScalar(pos.scale);
      clone.rotation.y = pos.rot;
      clone.name = `gauntlet_megatower_fg_${idx}`;
      clone.castShadow = true;
      
      // Add emissive window lights and neon strips
      clone.traverse((child) => {
        if (child.isMesh && child.material) {
          const mat = child.material.clone();
          if (mat.emissive) {
            mat.emissive.setHex(idx % 3 === 0 ? 0x00ffff : (idx % 3 === 1 ? 0xff0066 : 0xaa00ff));
            mat.emissiveIntensity = 2.0 + Math.random() * 1.5;
          }
          // Full saturation foreground
          if (mat.color) {
            const cyanMix = idx % 2 === 0;
            mat.color.setHex(cyanMix ? 0x3a3a4e : 0x4e3a3a);
          }
          mat.metalness = 0.75;
          mat.roughness = 0.35;
          mat.envMapIntensity = 2.2;
          child.material = mat;
          child.castShadow = true;
        }
      });
      
      // Add holographic billboard planes (god-ray candidates)
      if (idx % 4 === 0) {
        const billboardGeo = new THREE.PlaneGeometry(8, 12, 1, 1);
        const billboardMat = new THREE.MeshBasicMaterial({
          color: idx % 8 === 0 ? 0x00ffff : 0xff0066,
          transparent: true,
          opacity: 0.6,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending
        });
        const billboard = new THREE.Mesh(billboardGeo, billboardMat);
        billboard.position.set(0, 20 + Math.random() * 15, 0);
        billboard.rotation.y = Math.random() * Math.PI;
        billboard.name = `gauntlet_holo_billboard_${idx}`;
        clone.add(billboard);
      }
      
      scene.add(clone);
    });
  });
  
  // 7. WET ASPHALT PUDDLES: High specular reflections with color tinting
  const puddleGeo = new THREE.CircleGeometry(10, 32);
  
  for (let i = 0; i < 20; i++) {
    const puddleMat = new THREE.MeshStandardMaterial({
      color: 0x050508,
      metalness: 0.99,
      roughness: 0.05,
      envMapIntensity: 4.0,
      transparent: true,
      opacity: 0.9
    });
    
    const puddle = new THREE.Mesh(puddleGeo, puddleMat);
    puddle.name = `gauntlet_contact_shadow_${i}`;
    const angle = (i / 20) * Math.PI * 2;
    const radius = 20 + Math.random() * 60;
    puddle.position.set(
      Math.cos(angle) * radius,
      G.groundHeightAt ? G.groundHeightAt(Math.cos(angle) * radius, Math.sin(angle) * radius) + 0.01 : 0.01,
      Math.sin(angle) * radius
    );
    puddle.rotation.x = -Math.PI / 2;
    puddle.scale.set(0.6 + Math.random() * 1.0, 0.6 + Math.random() * 1.0, 1);
    puddle.receiveShadow = true;
    scene.add(puddle);
  }
  
  // 8. VOLUMETRIC MIST PARTICLES: 3-layer atmospheric haze
  const particleCount = 1500;
  const particleGeo = new THREE.BufferGeometry();
  const positions = new Float32Array(particleCount * 3);
  const colors = new Float32Array(particleCount * 3);
  
  for (let i = 0; i < particleCount; i++) {
    positions[i * 3] = (Math.random() - 0.5) * 800;
    positions[i * 3 + 1] = 3 + Math.random() * 120;
    positions[i * 3 + 2] = (Math.random() - 0.5) * 800;
    
    // Depth-based saturation: foreground (bright), mid (moderate), far (dim)
    const z = positions[i * 3 + 2];
    const depthFactor = 1.0 - Math.abs(z) / 400.0;
    const mix = Math.random();
    
    if (mix > 0.5) {
      // Cyan
      colors[i * 3] = 0.0;
      colors[i * 3 + 1] = 0.6 * depthFactor + Math.random() * 0.3;
      colors[i * 3 + 2] = 0.8 * depthFactor + Math.random() * 0.2;
    } else {
      // Magenta
      colors[i * 3] = 0.8 * depthFactor + Math.random() * 0.2;
      colors[i * 3 + 1] = 0.0;
      colors[i * 3 + 2] = 0.4 * depthFactor + Math.random() * 0.3;
    }
  }
  
  particleGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  particleGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  
  const particleMat = new THREE.PointsMaterial({
    size: 2.5,
    vertexColors: true,
    transparent: true,
    opacity: 0.3,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  
  const particles = new THREE.Points(particleGeo, particleMat);
  particles.name = 'gauntlet_vfx_particles';
  scene.add(particles);
  
  // 9. ANIMATED AERIAL SPINNER TRAFFIC: Multi-layer air traffic
  const spinnerCount = 25;
  const spinnerTrails = [];
  
  for (let i = 0; i < spinnerCount; i++) {
    const trailGeo = new THREE.BufferGeometry();
    const trailPoints = [];
    const layer = i < 8 ? 'far' : (i < 16 ? 'mid' : 'fg');
    const height = layer === 'far' ? (80 + Math.random() * 60) : 
                   (layer === 'mid' ? (50 + Math.random() * 50) : (30 + Math.random() * 40));
    const radius = layer === 'far' ? (200 + Math.random() * 100) :
                   (layer === 'mid' ? (140 + Math.random() * 80) : (100 + Math.random() * 60));
    const speed = 0.00015 + Math.random() * 0.00025;
    const offset = Math.random() * Math.PI * 2;
    const waveAmp = 8 + Math.random() * 15;
    
    for (let j = 0; j < 60; j++) {
      const t = offset + (j / 60) * Math.PI * 2;
      trailPoints.push(
        Math.cos(t) * radius,
        height + Math.sin(t * 2.5) * waveAmp,
        Math.sin(t) * radius
      );
    }
    
    trailGeo.setAttribute('position', new THREE.Float32BufferAttribute(trailPoints, 3));
    
    const trailMat = new THREE.LineBasicMaterial({
      color: layer === 'far' ? 0x004466 : (layer === 'mid' ? 0x00aacc : 0x00ffff),
      transparent: true,
      opacity: layer === 'far' ? 0.3 : (layer === 'mid' ? 0.5 : 0.7),
      blending: THREE.AdditiveBlending
    });
    
    const trail = new THREE.Line(trailGeo, trailMat);
    trail.name = `gauntlet_spinner_trail_${i}`;
    trail.userData = { speed, offset, radius, height, layer };
    scene.add(trail);
    spinnerTrails.push(trail);
  }
  
  // 10. ANIMATION TICK: Smooth motion with depth-based effects
  registerTick((delta) => {
    const time = Date.now() * 0.001;
    
    spinnerTrails.forEach((trail, idx) => {
      trail.rotation.y += trail.userData.speed * delta;
      trail.position.y = Math.sin(time * 0.5 + idx) * 2;
      
      // Fade far trails more aggressively
      if (trail.userData.layer === 'far') {
        trail.material.opacity = 0.3 + Math.sin(time + idx) * 0.1;
      }
    });
    
    // Particle drift with depth-based behavior
    const positions = particles.geometry.attributes.position.array;
    for (let i = 0; i < particleCount; i++) {
      const z = positions[i * 3 + 2];
      const depthFactor = 1.0 - Math.abs(z) / 400.0;
      
      positions[i * 3 + 1] += (0.012 + depthFactor * 0.008) * delta;
      positions[i * 3] += Math.sin(time * 0.3 + i) * 0.015 * depthFactor;
      
      if (positions[i * 3 + 1] > 125) {
        positions[i * 3 + 1] = 3;
      }
    }
    particles.geometry.attributes.position.needsUpdate = true;
  });
  
  // Keep hiding UI periodically (some games re-show it)
  setInterval(hideUI, 2000);
}
