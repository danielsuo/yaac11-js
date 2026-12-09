/*
 * YAAC 0.1.1 — Yet Another Asteroids Clone (JavaScript / WebGL / WebAudio port)
 * Based on YAAC 0.1.1, Copyright (C) 2001 Jere Knaappila (https://yaac.sourceforge.net/).
 * Licensed under the GNU General Public License v2.0 or later (see LICENSE).
 *
 * Controls (README / engine.cpp):
 * - Mouse movement: steer ship toward crosshair
 * - Left mouse button: fire
 * - Right mouse button: accelerate (thruster)
 * - Escape: exit active game back to title screen
 */

import { CROSSHAIR_HOTSPOT, buildCrosshairRgba, loadGameAssets } from './assets.js';
import { SoundEngine } from './audio.js';
import { Engine } from './engine.js';
import { WebGLRenderer } from './gl.js';
import { LightPool } from './lights.js';
import { createStorage } from './storage.js';

// Parse optional URL query params mirroring main.cpp:39-51 (-w/--width, -h/--height, -M/--no-mousegrab),
// plus ?nomods / ?mods=0 to disable all mods/ and run strictly stock YAAC 0.1.1.
export function parseOptions(search) {
  const params = new URLSearchParams(search);
  const w = Number.parseInt(params.get('width') || '', 10);
  const h = Number.parseInt(params.get('height') || '', 10);
  const width = Number.isInteger(w) && w >= 320 && w <= 4096 ? w : 1024;
  const height = Number.isInteger(h) && h >= 240 && h <= 4096 ? h : 768;
  const grabmouse = params.get('nomousegrab') !== '1';
  const fullscreen = params.get('nofullscreen') !== '1';
  const nomodsParam = params.get('nomods');
  const modsDisabled =
    (params.has('nomods') && nomodsParam !== '0' && nomodsParam !== 'false') ||
    params.get('mods') === '0' ||
    params.get('mods') === 'false';
  return { width, height, fullscreen, grabmouse, mods: !modsDisabled };
}

export function clientToScreen(canvas, engine, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  let sx = ((clientX - rect.left) * engine.screenx) / rect.width;
  let sy = ((clientY - rect.top) * engine.screeny) / rect.height;
  // Mirrors SDL_WM_GrabInput(SDL_GRAB_ON) confining cursor coords to [0, screenx-1] x [0, screeny-1].
  if (engine.grabmouse) {
    sx = Math.max(0, Math.min(engine.screenx - 1, sx));
    sy = Math.max(0, Math.min(engine.screeny - 1, sy));
  }
  return { sx, sy, rectWidth: rect.width, rectHeight: rect.height };
}

// Encodes engine.cpp:37-119 32x32 arrow[] XPM cursor into a CSS cursor: url(...) value.
function applyCrosshairCursor(canvas) {
  const cur = document.createElement('canvas');
  cur.width = 32;
  cur.height = 32;
  const ctx = cur.getContext('2d');
  const css = (() => {
    if (!ctx) return 'crosshair';
    const imgData = new ImageData(buildCrosshairRgba(), 32, 32);
    ctx.putImageData(imgData, 0, 0);
    const dataUrl = cur.toDataURL('image/png');
    return `url("${dataUrl}") ${CROSSHAIR_HOTSPOT.x} ${CROSSHAIR_HOTSPOT.y}, crosshair`;
  })();
  canvas.style.cursor = css;
  document.body.style.cursor = css;
}

// Fit canvas inside viewport while preserving exact screenx:screeny (default 4:3) aspect ratio.
function fitCanvas(canvas, width, height) {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const aspect = width / height;
  let cssW = vw;
  let cssH = vw / aspect;
  if (cssH > vh) {
    cssH = vh;
    cssW = vh * aspect;
  }
  canvas.style.width = `${Math.max(1, Math.floor(cssW))}px`;
  canvas.style.height = `${Math.max(1, Math.floor(cssH))}px`;
}

async function boot() {
  const canvas = document.getElementById('game');
  const statusEl = document.getElementById('status');
  const opts = parseOptions(window.location.search);

  canvas.width = opts.width;
  canvas.height = opts.height;
  fitCanvas(canvas, opts.width, opts.height);
  window.addEventListener('resize', () => fitCanvas(canvas, opts.width, opts.height));

  if (opts.grabmouse) {
    applyCrosshairCursor(canvas);
  }

  try {
    const lights = new LightPool();
    const renderer = new WebGLRenderer(canvas, lights);
    const sounds = new SoundEngine();
    const storage = createStorage();

    const assets = await loadGameAssets('./data/');
    for (const tex of assets.textures) {
      renderer.uploadTexture(tex.name, tex.image);
    }
    for (const m of assets.meshes) {
      renderer.uploadMesh(m.name, m.mesh);
    }
    for (const s of assets.sounds) {
      sounds.loadDecodedSound(s.name, s.wav);
    }

    const engine = new Engine({
      width: opts.width,
      height: opts.height,
      fullscreen: opts.fullscreen,
      grabmouse: opts.grabmouse,
      renderer,
      sounds,
      lights,
      storage,
    });
    engine.initialize();

    if (statusEl) statusEl.hidden = true;

    const updateMouseFromEvent = (e) => {
      const mapped = clientToScreen(canvas, engine, e.clientX, e.clientY);
      if (!mapped) return;
      const rx = ((e.movementX || 0) * engine.screenx) / mapped.rectWidth;
      const ry = ((e.movementY || 0) * engine.screeny) / mapped.rectHeight;
      engine.setMousePosition(mapped.sx, mapped.sy, rx, ry);
    };

    // Listen on window so aiming, firing, and right-button thrust never drop across 4:3 pillarbox edges.
    window.addEventListener('mousemove', updateMouseFromEvent);

    window.addEventListener('mousedown', (e) => {
      if (e.button === 0 || e.button === 2) {
        e.preventDefault();
      }
      sounds.unlock();
      updateMouseFromEvent(e);
      engine.setMouseButton(e.button, true);
    });

    window.addEventListener('mouseup', (e) => {
      engine.setMouseButton(e.button, false);
    });

    // Prevent browser context menu from interrupting right-button thruster anywhere in the viewport.
    window.addEventListener('contextmenu', (e) => {
      e.preventDefault();
    });

    window.addEventListener('keydown', (e) => {
      sounds.unlock();
      if (e.key === 'Escape') {
        engine.handleEscape();
      }
    });

    window.addEventListener('blur', () => {
      engine.releaseAllButtons();
    });

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        engine.releaseAllButtons();
        engine.world.persistPendingHiScore();
      }
    });

    window.addEventListener('pagehide', () => {
      engine.world.persistPendingHiScore();
    });

    const mods = [];
    if (opts.mods) {
      try {
        const { initMods } = await import('../mods/index.js');
        const loaded = await initMods({
          engine,
          canvas,
          sounds,
          renderer,
          storage,
          opts,
          search: window.location.search,
          clientToScreen: (cx, cy) => clientToScreen(canvas, engine, cx, cy),
        });
        if (Array.isArray(loaded)) mods.push(...loaded);
      } catch (err) {
        console.warn('YAAC mods failed to load; continuing in stock mode:', err);
      }
    }

    const loop = (now) => {
      for (const mod of mods) {
        if (mod && typeof mod.beforeFrame === 'function') mod.beforeFrame(now);
      }
      engine.frame(now);
      for (const mod of mods) {
        if (mod && typeof mod.afterFrame === 'function') mod.afterFrame(now);
      }
      window.requestAnimationFrame(loop);
    };
    window.requestAnimationFrame(loop);
  } catch (err) {
    if (statusEl) {
      statusEl.hidden = false;
      statusEl.textContent = `Unable to initialize YAAC: ${err && err.message ? err.message : err}`;
    }
    console.error(err);
  }
}

if (typeof document !== 'undefined') {
  boot();
}
