// Browser entry point for 1996 David Bollinger Y.A.A.C. v1.1 (Yet Another Asteroids Clone).
// Loads verbatim 1996 PCX/DAT/WAV/MID assets, initializes localStorage YAAC.INI persistence,
// Win95 TGameForm UI, and optional mobile/touch mods (cleanly disabled via ?nomods).

import { loadGraphicsAssets } from './assets.js';
import { loadAudioAssets, YaacAudio } from './audio.js';
import { YaacEngine } from './engine.js';
import { YaacStorage } from './storage.js';
import { YaacUI } from './ui.js';
import { initMods, areModsEnabled } from '../mods/index.js';

export function parseLaunchOptions(search = '') {
  const params = new URLSearchParams(search);
  return {
    mods: areModsEnabled(search),
    instant: params.get('instant') === '1',
  };
}

async function fetchBinary(relPath) {
  const res = await fetch(`./${relPath}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${relPath} (${res.status})`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

async function boot() {
  const loadingEl = document.getElementById('loading-overlay');
  try {
    const opts = parseLaunchOptions(window.location.search);
    const [gfx, sfxMidi] = await Promise.all([
      loadGraphicsAssets(fetchBinary),
      loadAudioAssets(fetchBinary),
    ]);

    const storage = new YaacStorage();
    const saved = storage.loadIni();
    const audio = new YaacAudio(sfxMidi, saved.config);

    let ui = null;
    const engine = new YaacEngine(gfx, {
      config: saved.config,
      highScores: saved.highScores,
      instantTransitions: opts.instant,
      onSfx: (name) => audio.playSfx(name),
      onMusic: (ev) => audio.handleMusicEvent(ev),
      onHighScore: (rank) => {
        if (ui) ui.showHighScoresDialog(rank);
      },
      onStateChange: () => {
        if (ui) {
          ui.syncMenuStates();
          ui.syncHud(true);
        }
      },
      onPersist: (cfg, scores) => {
        storage.saveIni(cfg, scores);
      },
    });

    ui = new YaacUI({ engine, audio, storage });

    // Enter title state immediately so frame 0 renders YAAC.PCX & arms TITLE.MID.
    engine.stepTick();
    ui.render(true);

    const modHandles = opts.mods
      ? initMods({ engine, ui, audio, search: window.location.search })
      : [];

    // Main requestAnimationFrame loop stepping fixed 55ms ticks (suspended while menu/modal open).
    let lastTime = performance.now();
    function frame(now) {
      const dt = now - lastTime;
      lastTime = now;
      if (!ui.isMenuOpen() && !engine.modalOpen) {
        const hook = ui._gpuEasyHook;
        if (hook?.beginFrame) hook.beginFrame();
        try {
          const stepped = engine.advanceMs(dt);
          if (stepped > 0) {
            ui.render(false);
          }
        } finally {
          if (hook?.endFrame) hook.endFrame();
        }
      }
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);

    // Deterministic inspection & stepping hooks (read-only state + fixed-step clock advance).
    window.__yaac11 = {
      engine,
      ui,
      audio,
      storage,
      mods: modHandles,
      advanceTicks(n = 1) {
        engine.stepTicks(n);
        ui.render(true);
      },
    };
  } catch (err) {
    if (loadingEl) {
      loadingEl.hidden = false;
      loadingEl.textContent = `Error loading Y.A.A.C. v1.1: ${err.message}`;
    }
    console.error(err);
  }
}

if (typeof document !== 'undefined') {
  boot();
}
