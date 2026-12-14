// CereWorld 1000x Gauntlet Module: lane_06_hud_taste_arena (target: taste_arena)
// G = window.__cereGauntlet ({ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, starterCar, gltfLoader, worldId, groundHeightAt, registerTick })
if (!G) return;
const THREE = G.THREE;
if (!THREE) return;

(function() {
  const world = G.worldId;

  // ─────────────────────────────────────────────────────────────────
  // 1. MINIMAL DIEGETIC HUD CLEANSE — KEEP THE WORLD READABLE
  //    Do not blanket-hide broad HUD roots: that can blank useful feedback.
  //    Instead, remove known fantasy clutter selectors and use compact,
  //    low-footprint components per world. taste_arena gets a near-zero
  //    vertical occlusion pill parked at the lower safe edge.
  // ─────────────────────────────────────────────────────────────────
  const hudCleanStyle = document.createElement('style');
  hudCleanStyle.id = 'gauntlet-aaa-hud-cleanse-r02';
  hudCleanStyle.textContent = `
    :root {
      --gauntlet-ink: rgba(6, 8, 12, 0.74);
      --gauntlet-edge: rgba(255, 255, 255, 0.16);
      --gauntlet-soft-edge: rgba(255, 255, 255, 0.09);
      --gauntlet-text: rgba(246, 249, 255, 0.96);
      --gauntlet-muted: rgba(226, 235, 255, 0.62);
      --gauntlet-cyan: #63f6ff;
      --gauntlet-magenta: #ff4fd8;
      --gauntlet-jade: #8fffc3;
      --gauntlet-gold: #ffd36a;
    }

    html, body { background: transparent; }
    canvas { display: block !important; z-index: 0 !important; }

    /* Remove concrete fantasy/combat clutter without hiding all HUD roots. */
    #gameHudPill,
    #desktopSkillOrbs,
    .enemy-hpbar,
    .enemy-healthbar,
    .health-bar,
    .gold-counter,
    .coin-counter,
    .currency-counter,
    .sword-icon,
    .sword-indicator,
    .weapon-indicator,
    .inventory-hotbar,
    .skill-orb,
    .mana-orb,
    .stamina-orb,
    [data-gauntlet-clutter='fantasy'],
    [data-gauntlet-clutter='combat'] {
      display: none !important;
      visibility: hidden !important;
      opacity: 0 !important;
      pointer-events: none !important;
    }

    .gauntlet-modal,
    .ui-panel-large,
    .cere-world-modal,
    .cere-world-overlay {
      background: transparent !important;
      border: 0 !important;
      box-shadow: none !important;
      backdrop-filter: none !important;
    }

    .gauntlet-racing-mode .gauntlet-hide-in-race,
    .gauntlet-racing-mode [data-gauntlet-clutter='fantasy'],
    .gauntlet-racing-mode [data-gauntlet-clutter='combat'] {
      display: none !important;
      visibility: hidden !important;
      opacity: 0 !important;
      pointer-events: none !important;
    }

    /* taste_arena: tiny lower-edge pill. At rest the visual footprint is ~0.4% */
    .gauntlet-taste-toggle-pill {
      position: fixed;
      left: 50%;
      bottom: max(8px, env(safe-area-inset-bottom));
      transform: translateX(-50%);
      width: min(340px, calc(100vw - 32px));
      height: 34px;
      display: grid;
      grid-template-columns: 10px 1fr auto;
      align-items: center;
      gap: 10px;
      padding: 0 14px;
      border: 1px solid rgba(255,255,255,0.13);
      border-radius: 999px;
      background:
        linear-gradient(180deg, rgba(255,255,255,0.12), rgba(255,255,255,0.02)),
        rgba(8, 10, 16, 0.46);
      box-shadow:
        0 10px 34px rgba(0,0,0,0.34),
        inset 0 1px 0 rgba(255,255,255,0.16);
      backdrop-filter: blur(14px) saturate(135%);
      -webkit-backdrop-filter: blur(14px) saturate(135%);
      color: var(--gauntlet-text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 10px;
      font-weight: 750;
      letter-spacing: 0.14em;
      line-height: 1;
      text-transform: uppercase;
      white-space: nowrap;
      pointer-events: auto;
      user-select: none;
      z-index: 99999;
      transition: height 180ms ease, width 180ms ease, background 180ms ease, box-shadow 180ms ease;
    }
    .gauntlet-taste-toggle-pill:hover,
    .gauntlet-taste-toggle-pill:focus-visible {
      outline: none;
      width: min(390px, calc(100vw - 32px));
      background:
        linear-gradient(180deg, rgba(255,255,255,0.16), rgba(255,255,255,0.03)),
        rgba(8, 10, 16, 0.62);
      box-shadow:
        0 12px 38px rgba(0,0,0,0.44),
        0 0 0 1px rgba(255,211,106,0.22),
        inset 0 1px 0 rgba(255,255,255,0.18);
    }
    .gauntlet-taste-toggle-pill .pill-indicator {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--gauntlet-gold);
      box-shadow: 0 0 12px rgba(255,211,106,0.85);
    }
    .gauntlet-taste-toggle-pill .pill-text {
      color: var(--gauntlet-text);
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .gauntlet-taste-toggle-pill .pill-status {
      color: var(--gauntlet-muted);
      font-size: 9px;
      font-weight: 650;
      letter-spacing: 0.11em;
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
    }

    /* sunset_speedway: clean GT-style telemetry cluster, not fantasy HUD. */
    .gauntlet-race-telemetry-hud {
      position: fixed;
      left: clamp(18px, 3vw, 42px);
      bottom: clamp(18px, 3vw, 38px);
      display: grid;
      grid-template-columns: auto minmax(150px, 190px);
      align-items: end;
      gap: 18px;
      color: var(--gauntlet-text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      pointer-events: none;
      text-shadow: 0 2px 8px rgba(0,0,0,0.72);
      z-index: 99998;
    }
    .gauntlet-race-speed-gauge { display: flex; flex-direction: column; align-items: flex-start; }
    .gauntlet-race-speed-num {
      color: rgba(255,255,255,0.98);
      font-size: clamp(42px, 5vw, 64px);
      font-weight: 850;
      line-height: 0.86;
      font-style: italic;
      letter-spacing: -0.055em;
      font-variant-numeric: tabular-nums;
    }
    .gauntlet-race-speed-unit {
      margin-top: 8px;
      color: var(--gauntlet-cyan);
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.24em;
    }
    .gauntlet-race-side { display: flex; flex-direction: column; gap: 8px; padding-bottom: 4px; }
    .gauntlet-race-label {
      color: rgba(226,235,255,0.72);
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.18em;
      line-height: 1;
    }
    .gauntlet-race-thickness-bar {
      width: 100%;
      height: 4px;
      border-radius: 999px;
      overflow: hidden;
      background: rgba(255,255,255,0.14);
      box-shadow: inset 0 0 0 1px rgba(255,255,255,0.08);
    }
    .gauntlet-race-thickness-fill {
      height: 100%;
      width: var(--gauntlet-grip, 68%);
      border-radius: inherit;
      background: linear-gradient(90deg, var(--gauntlet-cyan), var(--gauntlet-magenta));
      box-shadow: 0 0 12px rgba(99,246,255,0.55);
      transition: width 220ms ease;
    }
    .gauntlet-race-sector {
      color: rgba(255,255,255,0.86);
      font-size: 12px;
      font-weight: 750;
      letter-spacing: 0.08em;
      font-variant-numeric: tabular-nums;
    }

    /* zen_sanctuary / neon_harbor: refined translucent slivers. */
    .gauntlet-minimal-world-hud {
      position: fixed;
      display: flex;
      align-items: center;
      gap: 10px;
      min-height: 34px;
      padding: 0 14px;
      border-radius: 999px;
      border: 1px solid var(--gauntlet-soft-edge);
      background:
        linear-gradient(180deg, rgba(255,255,255,0.10), rgba(255,255,255,0.02)),
        rgba(5, 8, 13, 0.38);
      box-shadow: 0 10px 30px rgba(0,0,0,0.26), inset 0 1px 0 rgba(255,255,255,0.12);
      backdrop-filter: blur(12px) saturate(130%);
      -webkit-backdrop-filter: blur(12px) saturate(130%);
      color: var(--gauntlet-text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      pointer-events: none;
      z-index: 99998;
    }
    .gauntlet-zen-hud { top: max(18px, env(safe-area-inset-top)); right: max(18px, env(safe-area-inset-right)); }
    .gauntlet-neon-hud { top: max(18px, env(safe-area-inset-top)); left: max(18px, env(safe-area-inset-left)); }
    .gauntlet-hud-dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--gauntlet-jade);
      box-shadow: 0 0 12px rgba(143,255,195,0.8);
    }
    .gauntlet-neon-hud .gauntlet-hud-dot {
      background: var(--gauntlet-magenta);
      box-shadow: 0 0 12px rgba(255,79,216,0.85);
    }
    .gauntlet-hud-title {
      font-size: 10px;
      font-weight: 800;
      letter-spacing: 0.16em;
      line-height: 1;
      text-transform: uppercase;
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
    }
    .gauntlet-hud-value {
      color: rgba(255,255,255,0.72);
      font-size: 10px;
      font-weight: 650;
      letter-spacing: 0.08em;
      line-height: 1;
      font-variant-numeric: tabular-nums;
      text-shadow: 0 1px 2px rgba(0,0,0,0.72);
    }
    .gauntlet-hud-hairline {
      width: 54px;
      height: 2px;
      border-radius: 999px;
      background: linear-gradient(90deg, rgba(143,255,195,0), rgba(143,255,195,0.9), rgba(143,255,195,0));
      box-shadow: 0 0 10px rgba(143,255,195,0.35);
    }
    .gauntlet-neon-hud .gauntlet-hud-hairline {
      background: linear-gradient(90deg, rgba(255,79,216,0), rgba(255,79,216,0.9), rgba(99,246,255,0.75));
      box-shadow: 0 0 10px rgba(255,79,216,0.38);
    }

    @media (max-width: 760px) {
      .gauntlet-race-telemetry-hud { grid-template-columns: auto; gap: 10px; }
      .gauntlet-race-side { width: 150px; }
      .gauntlet-minimal-world-hud { max-width: calc(100vw - 32px); }
    }
    @media (prefers-reduced-motion: reduce) {
      * { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; }
    }
  `;
  document.head.appendChild(hudCleanStyle);

  const FANTASY_CLUTTER_SELECTOR = [
    '#gameHudPill', '#desktopSkillOrbs', '.enemy-hpbar', '.enemy-healthbar',
    '.health-bar', '.gold-counter', '.coin-counter', '.currency-counter',
    '.sword-icon', '.sword-indicator', '.weapon-indicator', '.inventory-hotbar',
    '.skill-orb', '.mana-orb', '.stamina-orb',
    '[data-gauntlet-clutter="fantasy"]', '[data-gauntlet-clutter="combat"]'
  ].join(',');

  const sweepDOM = () => {
    document.querySelectorAll(FANTASY_CLUTTER_SELECTOR).forEach((el) => {
      el.style.display = 'none';
      el.style.opacity = '0';
      el.style.pointerEvents = 'none';
    });
  };
  sweepDOM();
  setTimeout(sweepDOM, 100);
  setTimeout(sweepDOM, 500);
  window.setTimeout(sweepDOM, 1500);

  // ─────────────────────────────────────────────────────────────────
  // 2. WORLD-SPECIFIC HUD & CRAFT TOUCH-UPS
  // ─────────────────────────────────────────────────────────────────
  const addHud = (className, html, title) => {
    const el = document.createElement('div');
    el.className = className;
    el.setAttribute('aria-label', title);
    el.innerHTML = html;
    document.body.appendChild(el);
    return el;
  };

  if (world === 'taste_arena') {
    // Avoid duplicate toggle pill: restyle existing #taToggleBtn if present,
    // otherwise create the pill once.
    const existingToggle = document.getElementById('taToggleBtn');
    if (existingToggle) {
      existingToggle.classList.add('gauntlet-taste-toggle-pill');
      existingToggle.innerHTML = `
        <div class="pill-indicator"></div>
        <div class="pill-text">Taste Arena</div>
        <div class="pill-status">Minimal HUD</div>
      `;
    } else {
      const tastePill = addHud(
        'gauntlet-taste-toggle-pill',
        `
          <div class="pill-indicator"></div>
          <div class="pill-text">Taste Arena</div>
          <div class="pill-status">Minimal HUD</div>
        `,
        'Taste Arena minimal HUD toggle'
      );
      tastePill.setAttribute('role', 'status');
      tastePill.setAttribute('tabindex', '0');
    }
    // Hide the CereWorld AAA dock so the top bar stays clean on taste_arena.
    const aaDock = document.getElementById('cereAaaDock');
    if (aaDock) {
      aaDock.style.display = 'none';
      aaDock.style.visibility = 'hidden';
      aaDock.style.opacity = '0';
      aaDock.style.pointerEvents = 'none';
    }
  }

  if (world === 'sunset_speedway') {
    document.body.classList.add('gauntlet-racing-mode');
    const raceHud = addHud(
      'gauntlet-race-telemetry-hud',
      `
        <div class="gauntlet-race-speed-gauge">
          <div class="gauntlet-race-speed-num">284</div>
          <div class="gauntlet-race-speed-unit">KM/H</div>
        </div>
        <div class="gauntlet-race-side">
          <div class="gauntlet-race-label">AERO GRIP</div>
          <div class="gauntlet-race-thickness-bar"><div class="gauntlet-race-thickness-fill"></div></div>
          <div class="gauntlet-race-sector">S2 · CLEAN LINE</div>
        </div>
      `,
      'Sunset Speedway motorsport telemetry'
    );
    raceHud.setAttribute('aria-hidden', 'false');
  }

  if (world === 'zen_sanctuary') {
    addHud(
      'gauntlet-minimal-world-hud gauntlet-zen-hud',
      `
        <div class="gauntlet-hud-dot"></div>
        <div class="gauntlet-hud-title">Sanctuary</div>
        <div class="gauntlet-hud-hairline"></div>
        <div class="gauntlet-hud-value">Focus 96</div>
      `,
      'Zen Sanctuary minimal HUD'
    );
  }

  if (world === 'neon_harbor') {
    addHud(
      'gauntlet-minimal-world-hud gauntlet-neon-hud',
      `
        <div class="gauntlet-hud-dot"></div>
        <div class="gauntlet-hud-title">Neon Harbor</div>
        <div class="gauntlet-hud-hairline"></div>
        <div class="gauntlet-hud-value">Dock 07</div>
      `,
      'Neon Harbor minimal HUD'
    );
  }

  // ─────────────────────────────────────────────────────────────────
  // 3. HIGH-FIDELITY PBR ENVIRONMENT & LIGHTING TOUCH-UPS
  // ─────────────────────────────────────────────────────────────────
  // One-time material polish: avoids walking the full scene every frame and
  // keeps HUD improvements independent from expensive runtime traversal.
  // Scoped strictly to taste_arena: NEVER run on neon_harbor, sunset_speedway,
  // zen_sanctuary, aethergate_frontier, or sunken_catacombs so their wet asphalt /
  // clearcoat / specular roughness is never overwritten.
  const polishMaterials = () => {
    if (!G.scene || !G.scene.traverse) return;
    G.scene.traverse((node) => {
      if (!node.isMesh || !node.material) return;
      const mats = Array.isArray(node.material) ? node.material : [node.material];
      mats.forEach((mat) => {
        if (mat.isMeshStandardMaterial || mat.isMeshPhysicalMaterial) {
          mat.envMapIntensity = Math.max(mat.envMapIntensity || 0, 1.05);
          mat.shadowSide = THREE.FrontSide;
          if ('roughness' in mat) mat.roughness = Math.min(1, Math.max(0.42, mat.roughness));
          if ('metalness' in mat) mat.metalness = Math.min(1, Math.max(0.02, mat.metalness));
          mat.needsUpdate = true;
        }
      });
    });
  };
  if (world === 'taste_arena') {
    polishMaterials();
    window.setTimeout(polishMaterials, 500);
    window.setTimeout(polishMaterials, 1500);
  }

  G.registerTick((dt) => {
    if (world === 'sunset_speedway' && G.starterCar && G.starterCar.position) {
      // Very small deterministic telemetry motion so the HUD reads live without adding clutter.
      const pulse = (Math.sin((performance.now() || 0) * 0.0015) + 1) * 0.5;
      const fill = document.querySelector('.gauntlet-race-thickness-fill');
      if (fill) fill.style.width = `${Math.round(62 + pulse * 8)}%`;
    }
  });

})();
