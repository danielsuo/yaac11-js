/*
 * Big Red EASY Button mod for Y.A.A.C. v1.1 (1996 David Bollinger).
 *
 * - Enabled by default; cleanly skipped when ?nomods or ?mods=0 is set.
 * - Renders a tactile Win95-framed big red EASY button in the most ergonomic,
 *   non-overlapping position in Desktop, Mobile Portrait, and Mobile Landscape,
 *   with a collapsible Win95 Config drawer for ship powers & auto-hold keys.
 * - Click/tap once to engage & latch ON: snapshots current ship/cheat settings,
 *   applies all enabled EASY capabilities (defaulting to full-max upgrades,
 *   auto-brake, destructo & repulsor shields, leaving friction untouched),
 *   and continuously holds all selected virtual inputs (Space/Fire, Left/CCW,
 *   Right/CW, Up/Thrust, Shift/Shield, H/Hyperspace) while latched.
 * - Click/tap again to disengage & latch OFF: cleanly disengages EASY's virtual
 *   inputs and restores the exact saved snapshot.
 * - Multi-touch, keyboard-composition, and Spacebar safe (.blur() on all controls).
 */

import { DEFAULTS, GameState, ROCKSET_COUNT, TICK_MS, VIRTUAL_HEIGHT, VIRTUAL_WIDTH, wrapDir } from '../src/constants.js';
import { acquireWindowManager, clampWindowRect } from './window-manager.js';
import { WebGPUEasyEngine, probeWebGPUAvailability } from './gpu-easy.js';
import {
  ALLOWED_GPU_SPEEDS,
  DEFAULT_GPU_SPEED,
  DEFAULT_GPU_SYNC_TICKS,
  MAX_GPU_SPEED,
  MOBILE_DEFAULT_GPU_SYNC_TICKS,
  computeWaveRockCount,
  computeWaveRockCountBigInt,
  sanitizeGpuSpeed,
  sanitizeSyncTicks,
} from './gpu-easy-shaders.js';

export const EASY_SETTINGS_STORAGE_KEY = 'yaac_easy_settings_v2';
export const NON_EASY_GPU_MIN_WAVE = 500;

export const EASY_MAX_SETTINGS = Object.freeze({
  engMax: 100,
  wpnMax: 100,
  shlMax: 100,
  engCur: 100,
  wpnCur: 100,
  shlCur: 100,
  engRate: 9,
  wpnRate: 9,
  shlRate: 9,
  mainGuns: 3,
  bultDist: 50,
  bultSpeed: 12,
  autoBrake: true,
  recoilOn: false,
  sideGuns: true,
  tailGun: true,
  destructoShield: true,
  repulsorShield: true,
});

export const EASY_MOD_DEFS = Object.freeze([
  Object.freeze({
    key: 'maxEngine',
    label: 'Max Eng',
    title: 'Max Engine capacity (100) & 9/tick recharge',
    patch: Object.freeze({ engMax: 100, engCur: 100, engRate: 9 }),
  }),
  Object.freeze({
    key: 'maxWeapon',
    label: 'Max Wpn',
    title: 'Max Weapon capacity, 9/tick recharge, Triple+Side+Tail guns, max range/speed, zero recoil',
    patch: Object.freeze({
      wpnMax: 100,
      wpnCur: 100,
      wpnRate: 9,
      mainGuns: 3,
      bultDist: 50,
      bultSpeed: 12,
      recoilOn: false,
      sideGuns: true,
      tailGun: true,
    }),
  }),
  Object.freeze({
    key: 'maxShield',
    label: 'Max Shl',
    title: 'Max Shield capacity (100) & 9/tick recharge',
    patch: Object.freeze({ shlMax: 100, shlCur: 100, shlRate: 9 }),
  }),
  Object.freeze({
    key: 'autoBrake',
    label: 'Auto-Brake',
    title: 'Stop ship drift automatically when not thrusting',
    patch: Object.freeze({ autoBrake: true }),
  }),
  Object.freeze({
    key: 'destructoShield',
    label: 'Destructo',
    title: 'Destructo Shield destroys rocks & aliens on shield impact',
    patch: Object.freeze({ destructoShield: true }),
  }),
  Object.freeze({
    key: 'repulsorShield',
    label: 'Repulsor',
    title: 'Repulsor Shield bounces rocks & aliens on shield impact',
    patch: Object.freeze({ repulsorShield: true }),
  }),
  Object.freeze({
    key: 'invulnerable',
    label: 'Invuln',
    title: 'Keep Sparky invulnerable to damage even with Shield unheld',
    patch: null,
  }),
]);

export const EASY_HOLD_DEFS = Object.freeze([
  Object.freeze({ action: 'fire', label: 'Space: Fire', title: 'Auto-hold Space (Fire) while EASY is engaged' }),
  Object.freeze({ action: 'spinCCW', label: 'Left: CCW', title: 'Auto-hold Left (Spin CCW) while EASY is engaged' }),
  Object.freeze({ action: 'spinCW', label: 'Right: CW', title: 'Auto-hold Right (Spin CW) while EASY is engaged' }),
  Object.freeze({ action: 'thrust', label: 'Up: Thrust', title: 'Auto-hold Up (Thrust) while EASY is engaged' }),
  Object.freeze({ action: 'shield', label: 'Shift: Shl', title: 'Auto-hold Shift (Shield) while EASY is engaged' }),
  Object.freeze({ action: 'hyper', label: 'H: Hyper', title: 'Auto-hold H (Hyperspace jump every tick) while EASY is engaged' }),
]);

export const ALL_HOLD_ACTIONS = Object.freeze(EASY_HOLD_DEFS.map((d) => d.action));
export const EASY_ACTIONS = Object.freeze(['spinCW', 'fire', 'shield']);
const ALL_HOLD_SET = new Set(ALL_HOLD_ACTIONS);

export const EASY_DEFAULT_SETTINGS = Object.freeze({
  mods: Object.freeze({
    maxEngine: true,
    maxWeapon: true,
    maxShield: true,
    autoBrake: true,
    destructoShield: true,
    repulsorShield: false,
    invulnerable: true,
  }),
  hold: Object.freeze({
    fire: true,
    spinCCW: false,
    spinCW: true,
    thrust: false,
    shield: true,
    hyper: true,
  }),
  configOpen: false,
  gpuWgsl: false,
  gpuSyncTicks: DEFAULT_GPU_SYNC_TICKS,
  gpuSpeed: DEFAULT_GPU_SPEED,
});

const SNAPSHOT_KEYS = Object.keys(EASY_MAX_SETTINGS);

const RESET_STATES = new Set([
  GameState.START_NEW_FADE_OUT,
  GameState.START_NEW_FADE_IN,
  GameState.LOAD_FADE_OUT,
  GameState.LOAD_FADE_IN,
  GameState.GAME_OVER_FADE_OUT,
  GameState.GAME_OVER_HISCORE,
  GameState.TITLE_FADE_IN,
]);

function isCoarseTouchDevice(win) {
  try {
    if (win?.matchMedia?.('(pointer: coarse)')?.matches) return true;
    if (typeof win?.navigator?.maxTouchPoints === 'number' && win.navigator.maxTouchPoints > 0 && win.innerWidth < 1024) {
      return true;
    }
  } catch (_) {}
  return false;
}

export function sanitizeEasySettings(raw, defaultSyncTicks = EASY_DEFAULT_SETTINGS.gpuSyncTicks) {
  const src = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {};
  const rawMods = src.mods && typeof src.mods === 'object' && !Array.isArray(src.mods) ? src.mods : {};
  const rawHold = src.hold && typeof src.hold === 'object' && !Array.isArray(src.hold) ? src.hold : {};

  const mods = {};
  for (const def of EASY_MOD_DEFS) {
    mods[def.key] = def.key in rawMods ? Boolean(rawMods[def.key]) : EASY_DEFAULT_SETTINGS.mods[def.key];
  }

  const hold = {};
  for (const def of EASY_HOLD_DEFS) {
    hold[def.action] = def.action in rawHold ? Boolean(rawHold[def.action]) : EASY_DEFAULT_SETTINGS.hold[def.action];
  }

  return {
    mods,
    hold,
    configOpen: 'configOpen' in src ? Boolean(src.configOpen) : EASY_DEFAULT_SETTINGS.configOpen,
    gpuWgsl: 'gpuWgsl' in src ? Boolean(src.gpuWgsl) : EASY_DEFAULT_SETTINGS.gpuWgsl,
    gpuSyncTicks: 'gpuSyncTicks' in src ? sanitizeSyncTicks(src.gpuSyncTicks) : defaultSyncTicks,
    gpuSpeed: 'gpuSpeed' in src ? sanitizeGpuSpeed(src.gpuSpeed) : EASY_DEFAULT_SETTINGS.gpuSpeed,
  };
}

function getDefaultStorage(win) {
  try {
    if (win && win.localStorage) return win.localStorage;
  } catch (_) {
    return null;
  }
  return null;
}

export function hasExplicitGpuOptOut(storage) {
  if (!storage || typeof storage.getItem !== 'function') return false;
  try {
    const raw = storage.getItem(EASY_SETTINGS_STORAGE_KEY);
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    return Boolean(parsed && typeof parsed === 'object' && !Array.isArray(parsed) && parsed.gpuWgsl === false);
  } catch (_) {
    return false;
  }
}

export function hasForceGpuQueryFlag(win) {
  try {
    const search = win?.location?.search || '';
    if (!search) return false;
    const params = new URLSearchParams(search);
    return params.get('gpu') === '1' || params.get('wgsl') === '1';
  } catch (_) {
    return false;
  }
}

function readPersistedEasySettings(storage, win = null) {
  const defaultSync = isCoarseTouchDevice(win) ? MOBILE_DEFAULT_GPU_SYNC_TICKS : DEFAULT_GPU_SYNC_TICKS;
  if (!storage || typeof storage.getItem !== 'function') {
    return sanitizeEasySettings(null, defaultSync);
  }
  try {
    const raw = storage.getItem(EASY_SETTINGS_STORAGE_KEY);
    if (!raw) return sanitizeEasySettings(null, defaultSync);
    return sanitizeEasySettings(JSON.parse(raw), defaultSync);
  } catch (_) {
    return sanitizeEasySettings(null, defaultSync);
  }
}

function writePersistedEasySettings(storage, settings) {
  if (!storage || typeof storage.setItem !== 'function') return;
  try {
    storage.setItem(EASY_SETTINGS_STORAGE_KEY, JSON.stringify(settings));
  } catch (_) {
    // Ignore storage quota/sandbox restrictions cleanly.
  }
}

export function captureEasySnapshot(engine) {
  const snap = {};
  for (const key of SNAPSHOT_KEYS) {
    snap[key] = engine[key];
  }
  return snap;
}

export function applyEasySettings(engine, settings = EASY_DEFAULT_SETTINGS) {
  const mods = settings?.mods || EASY_DEFAULT_SETTINGS.mods;
  for (const def of EASY_MOD_DEFS) {
    if (!def.patch || !mods[def.key]) continue;
    for (const [prop, val] of Object.entries(def.patch)) {
      engine[prop] = val;
    }
  }
}

export function applyEasyMax(engine) {
  applyEasySettings(engine, EASY_DEFAULT_SETTINGS);
}

const BOOLEAN_SNAPSHOT_PROPS = new Set([
  'autoBrake',
  'recoilOn',
  'sideGuns',
  'tailGun',
  'destructoShield',
  'repulsorShield',
]);

function getScopedSnapshotPatch(snapshot, mods = null) {
  if (!snapshot) return null;
  if (!mods) {
    const all = {};
    for (const key of SNAPSHOT_KEYS) {
      all[key] = BOOLEAN_SNAPSHOT_PROPS.has(key) ? Boolean(snapshot[key]) : snapshot[key];
    }
    return all;
  }
  const patch = {};
  for (const def of EASY_MOD_DEFS) {
    if (!def.patch || !mods[def.key]) continue;
    for (const prop of Object.keys(def.patch)) {
      patch[prop] = BOOLEAN_SNAPSHOT_PROPS.has(prop) ? Boolean(snapshot[prop]) : snapshot[prop];
    }
  }
  return patch;
}

export function restoreEasySnapshot(engine, snapshot, mods = null) {
  const patch = getScopedSnapshotPatch(snapshot, mods);
  if (!patch) return false;
  for (const [prop, val] of Object.entries(patch)) {
    if (prop === 'engCur' || prop === 'wpnCur' || prop === 'shlCur') continue;
    engine[prop] = val;
  }
  if ('engCur' in patch) engine.engCur = Math.min(engine.engMax, patch.engCur);
  if ('wpnCur' in patch) engine.wpnCur = Math.min(engine.wpnMax, patch.wpnCur);
  if ('shlCur' in patch) engine.shlCur = Math.min(engine.shlMax, patch.shlCur);
  return true;
}

export function createEasyController({
  engine,
  ui,
  audio = null,
  storage = null,
  win = null,
  settings,
  gpuEngine: initialGpuEngine = null,
  onChange,
  onHoldChange,
  onSettingsChange,
  onGpuStatusChange,
  onRequestFallbackGpuInit,
} = {}) {
  let active = false;
  let snapshot = null;
  let lastState = engine?.state;
  const defaultSyncTicks = isCoarseTouchDevice(win) ? MOBILE_DEFAULT_GPU_SYNC_TICKS : DEFAULT_GPU_SYNC_TICKS;
  let currentSettings = settings
    ? sanitizeEasySettings(settings, defaultSyncTicks)
    : readPersistedEasySettings(storage, win);
  let userGpuOptOut = settings ? (settings.gpuWgsl === false) : hasExplicitGpuOptOut(storage);
  let gpuEngine = initialGpuEngine || null;
  let gpuActive = false;
  let readbackPending = false;
  let readbackToken = 0;
  let gpuPendingWaveSpawn = false;
  let freshCpuWave = null;
  let preserveOnWaveJump = false;
  let preserveOnWaveJumpNonEasy = false;
  let nextGpuBulletId = 1;
  let gpuStatusText = gpuEngine?.ready ? 'Ready' : 'Checking...';
  let scoreBridgeHooks = null;
  let gpuBatch = null;

  const origSetAction = typeof engine?.setAction === 'function' ? engine.setAction.bind(engine) : null;
  const origClearInput = typeof engine?.clearInput === 'function' ? engine.clearInput.bind(engine) : null;
  const origStepTick = typeof engine?.stepTick === 'function' ? engine.stepTick.bind(engine) : null;
  const origAdvanceMs = typeof engine?.advanceMs === 'function' ? engine.advanceMs.bind(engine) : null;
  const origStepTicks = typeof engine?.stepTicks === 'function' ? engine.stepTicks.bind(engine) : null;
  const origUpdateShip = typeof engine?._updateShip === 'function' ? engine._updateShip.bind(engine) : null;
  const origOnSfx = typeof engine?.onSfx === 'function' ? engine.onSfx.bind(engine) : null;
  const origSpawnPlayerBullet = typeof engine?._spawnPlayerBullet === 'function'
    ? engine._spawnPlayerBullet.bind(engine)
    : null;

  const manualHeld = {};
  for (const action of ALL_HOLD_ACTIONS) {
    manualHeld[action] = Boolean(engine?.input?.[action]?.held);
  }

  const syncManualFromEngine = () => {
    if (!engine?.input) return;
    for (const action of ALL_HOLD_ACTIONS) {
      manualHeld[action] = Boolean(engine.input[action]?.held);
    }
  };

  const engageVirtualInputs = ({ triggerEdge = true } = {}) => {
    if (!engine?.input) return;
    for (const action of ALL_HOLD_ACTIONS) {
      if (!currentSettings.hold[action]) continue;
      const slot = engine.input[action];
      if (!slot) continue;
      if (action === 'hyper') {
        if (triggerEdge) {
          if (origSetAction) origSetAction('hyper', true);
          else {
            slot.held = true;
            slot.edge = true;
          }
        } else {
          slot.held = true;
        }
      } else if (origSetAction) {
        if (!slot.held) origSetAction(action, true);
      } else {
        slot.held = true;
        slot.edge = true;
      }
    }
  };

  const releaseActionSlot = (action) => {
    const slot = engine?.input?.[action];
    if (!slot) return;
    if (manualHeld[action]) {
      if (origSetAction) origSetAction(action, true);
      else slot.held = true;
    } else {
      slot.held = false;
      slot.edge = false;
    }
  };

  const disengageVirtualInputs = () => {
    if (!engine?.input) return;
    for (const action of ALL_HOLD_ACTIONS) {
      releaseActionSlot(action);
    }
  };

  const syncActiveInputs = (prevHold) => {
    if (!engine?.input) return;
    for (const action of ALL_HOLD_ACTIONS) {
      const want = Boolean(currentSettings.hold[action]);
      const had = Boolean(prevHold?.[action]);
      if (want) {
        const slot = engine.input[action];
        if (!slot) continue;
        if (!had || !slot.held) {
          if (origSetAction) origSetAction(action, true);
          else {
            slot.held = true;
            slot.edge = true;
          }
        }
      } else if (had) {
        releaseActionSlot(action);
      }
    }
  };

  const syncUi = () => {
    if (ui && typeof ui.syncHud === 'function') {
      ui.syncHud(true);
    }
  };

  const emitChange = (engaged) => {
    const cb = onChange || onHoldChange;
    if (typeof cb === 'function') {
      cb(engaged);
    }
  };

  const emitSettingsChange = () => {
    if (typeof onSettingsChange === 'function') {
      onSettingsChange(sanitizeEasySettings(currentSettings));
    }
  };

  const setGpuStatus = (text) => {
    gpuStatusText = text;
    if (typeof onGpuStatusChange === 'function') {
      onGpuStatusChange(text, { ready: Boolean(gpuEngine?.ready && !gpuEngine.lost), active: gpuActive });
    }
  };

  const enterGpuMode = ({ spawnWave = false } = {}) => {
    if (!currentSettings.gpuWgsl || !gpuEngine?.ready || gpuEngine.lost) return false;
    if (!active && !(engine?.wave > NON_EASY_GPU_MIN_WAVE)) return false;
    if (!engine || engine.state !== GameState.PLAYING) return false;

    readbackToken += 1;
    readbackPending = false;
    gpuEngine.setSyncTicks(currentSettings.gpuSyncTicks);
    gpuEngine.setNonEasyMode?.(!active);

    if (gpuActive) {
      if (spawnWave) {
        if (!gpuEngine.spawnWave(engine.wave)) {
          exitGpuMode({ readBack: false, restoreAudio: true });
          setGpuStatus('Fallback: CPU mode (capacity/OOM)');
          return false;
        }
      }
      setGpuStatus(`Active (/${currentSettings.gpuSyncTicks}t · ${currentSettings.gpuSpeed}x)`);
      return true;
    }

    gpuActive = true;
    engine.aliens.length = 0;
    engine.bonuses.length = 0;
    if (Array.isArray(engine.bullets)) {
      for (let i = 0; i < engine.bullets.length; i++) {
        const b = engine.bullets[i];
        if (b && !b._gpuId) {
          b._gpuId = nextGpuBulletId++;
          if (nextGpuBulletId >= 0xFFFFFFF0) nextGpuBulletId = 1;
        }
      }
    }

    let ok = false;
    const isFreshCpuWave = Boolean(
      freshCpuWave &&
      freshCpuWave.wave > 1 &&
      freshCpuWave.wave === engine.wave &&
      freshCpuWave.tick === engine.tick &&
      freshCpuWave.len === (engine._rockPool?.length || engine.rocks?.length || 0)
    );
    freshCpuWave = null;
    const cpuRes = scoreBridgeHooks?.getCpuReservoirState?.() || null;
    if (spawnWave || gpuPendingWaveSpawn || isFreshCpuWave) {
      gpuPendingWaveSpawn = false;
      ok = gpuEngine.spawnWave(engine.wave);
    } else {
      ok = gpuEngine.uploadFromRocks(engine.rocks, engine.wave, cpuRes ? { reservoirState: cpuRes } : undefined);
    }
    if (!ok) {
      gpuActive = false;
      setGpuStatus('Fallback: CPU mode');
      return false;
    }

    engine.rocks.length = 0;
    gpuEngine.setActive(true);
    if (ui && typeof ui.setGpuEasyHook === 'function') {
      ui.setGpuEasyHook({
        active: true,
        beginFrame: () => {
          if (typeof gpuEngine.beginFrame === 'function') gpuEngine.beginFrame();
        },
        renderFrame: () => {
          gpuEngine.renderFrame(engine);
          scoreBridgeHooks?.onGpuFrameRendered?.();
        },
        endFrame: () => {
          if (typeof gpuEngine.endFrame === 'function') gpuEngine.endFrame();
        },
      });
    }
    if (active) {
      if (audio && typeof audio.applyConfig === 'function') {
        audio.applyConfig({ ...engine.config, sound: false, music: false });
      }
      engine.onSfx = () => {};
    }
    setGpuStatus(`Active (/${currentSettings.gpuSyncTicks}t · ${currentSettings.gpuSpeed}x)`);
    scoreBridgeHooks?.onGpuModeChanged?.(true, gpuEngine.lastKnownRocksAlive);
    if (ui && typeof ui.render === 'function') ui.render(true);
    return true;
  };

  const exitGpuMode = ({ readBack = true, restoreAudio = true } = {}) => {
    readbackToken += 1;
    if (!gpuActive) {
      if (!readBack) readbackPending = false;
      return false;
    }
    const gpuRes = gpuEngine?.getReservoirInfo?.() || null;
    gpuActive = false;
    gpuPendingWaveSpawn = false;
    gpuEngine?.setActive(false);
    if (ui && typeof ui.setGpuEasyHook === 'function') {
      ui.setGpuEasyHook(null);
    }
    if (origOnSfx) engine.onSfx = origOnSfx;
    if (restoreAudio && audio && typeof audio.applyConfig === 'function') {
      audio.applyConfig(engine.config);
    }
    setGpuStatus(gpuEngine?.ready && !gpuEngine.lost ? 'Ready' : 'Fallback: CPU mode');
    scoreBridgeHooks?.onGpuModeChanged?.(false, 0);

    const canRestoreCpuWave = () =>
      computeWaveRockCountBigInt(engine.wave) <= 25000000n ||
      Boolean(scoreBridgeHooks?.supportsReservoirWave?.(engine.wave));

    if (readBack && gpuEngine?.ready && !gpuEngine.lost) {
      readbackPending = true;
      const myToken = readbackToken;
      gpuEngine.readBackRocks(250000).then((rocks) => {
        if (myToken !== readbackToken) return;
        readbackPending = false;
        if (!gpuActive && engine && (engine.state === GameState.PLAYING || engine.state === GameState.PAUSED)) {
          if (rocks) {
            engine.rocks = rocks;
            if (gpuRes?.active) {
              scoreBridgeHooks?.restoreCpuReservoirFromGpu?.({
                ...gpuRes,
                materializedAlive: rocks.length,
              });
            }
            scoreBridgeHooks?.onCpuRocksRestored?.();
          } else if (
            (engine.rocks?.length || 0) === 0 &&
            canRestoreCpuWave() &&
            typeof engine._initWave === 'function'
          ) {
            const latestGpuRes = gpuEngine?.getReservoirInfo?.() || gpuRes;
            if (latestGpuRes?.active && scoreBridgeHooks?.respawnCpuWaveWithReservoir) {
              scoreBridgeHooks.respawnCpuWaveWithReservoir(engine.wave, latestGpuRes);
            } else {
              engine._initWave(engine.wave);
            }
            scoreBridgeHooks?.onCpuRocksRestored?.();
            setGpuStatus('CPU mode (respawned >250k GPU rocks)');
          }
          if (typeof engine.renderPlayfield === 'function') engine.renderPlayfield();
          if (ui && typeof ui.render === 'function') ui.render(true);
        }
      }, () => {
        if (myToken === readbackToken) {
          readbackPending = false;
        }
      });
    } else {
      readbackPending = false;
      if (engine && (engine.state === GameState.PLAYING || engine.state === GameState.PAUSED)) {
        if (typeof engine.renderPlayfield === 'function') engine.renderPlayfield();
        if (ui && typeof ui.render === 'function') ui.render(true);
      }
    }
    return true;
  };

  const setSettings = (next, opts = {}) => {
    const prevMods = currentSettings.mods;
    const prevHold = currentSettings.hold;
    const prevGpu = currentSettings.gpuWgsl;
    const prevSync = currentSettings.gpuSyncTicks;
    const prevSpeed = currentSettings.gpuSpeed;
    currentSettings = sanitizeEasySettings(next, defaultSyncTicks);
    if (opts?.gpuWgslExplicit !== false && next && typeof next === 'object' && 'gpuWgsl' in next) {
      userGpuOptOut = !currentSettings.gpuWgsl;
    }
    writePersistedEasySettings(storage, currentSettings);
    if (gpuEngine) {
      gpuEngine.setSyncTicks(currentSettings.gpuSyncTicks);
      if (typeof gpuEngine.setSpeed === 'function') gpuEngine.setSpeed(currentSettings.gpuSpeed);
    }
    if (currentSettings.gpuWgsl && !gpuEngine && typeof onRequestFallbackGpuInit === 'function') {
      onRequestFallbackGpuInit();
    }
    if (active) {
      const modsChanged = EASY_MOD_DEFS.some((d) => prevMods[d.key] !== currentSettings.mods[d.key]);
      const holdChanged = EASY_HOLD_DEFS.some((d) => prevHold[d.action] !== currentSettings.hold[d.action]);
      if (modsChanged) {
        const disabledMods = {};
        let anyDisabled = false;
        for (const def of EASY_MOD_DEFS) {
          if (prevMods[def.key] && !currentSettings.mods[def.key]) {
            disabledMods[def.key] = true;
            anyDisabled = true;
          } else if (!prevMods[def.key] && currentSettings.mods[def.key] && snapshot && def.patch) {
            for (const prop of Object.keys(def.patch)) {
              snapshot[prop] = engine[prop];
            }
          }
        }
        if (anyDisabled && snapshot) {
          restoreEasySnapshot(engine, snapshot, disabledMods);
        }
        applyEasySettings(engine, currentSettings);
      }
      if (holdChanged) {
        syncActiveInputs(prevHold);
      }
      if (modsChanged || holdChanged) {
        syncUi();
      }
    }
    if (prevGpu !== currentSettings.gpuWgsl) {
      if (currentSettings.gpuWgsl) {
        if (active || engine?.wave > NON_EASY_GPU_MIN_WAVE) enterGpuMode();
      } else {
        exitGpuMode({ readBack: true, restoreAudio: true });
      }
    } else if (gpuActive && (prevSync !== currentSettings.gpuSyncTicks || prevSpeed !== currentSettings.gpuSpeed)) {
      setGpuStatus(`Active (/${currentSettings.gpuSyncTicks}t · ${currentSettings.gpuSpeed}x)`);
    }
    emitSettingsChange();
    return sanitizeEasySettings(currentSettings, defaultSyncTicks);
  };

  const autoEnableGpuWgsl = () => {
    if (userGpuOptOut || currentSettings.gpuWgsl) return false;
    currentSettings = { ...currentSettings, gpuWgsl: true };
    if (gpuEngine) {
      gpuEngine.setSyncTicks(currentSettings.gpuSyncTicks);
      if (typeof gpuEngine.setSpeed === 'function') gpuEngine.setSpeed(currentSettings.gpuSpeed);
    }
    emitSettingsChange();
    if (engine?.state === GameState.PLAYING && gpuEngine?.ready && !gpuEngine.lost && (active || engine.wave > NON_EASY_GPU_MIN_WAVE)) {
      enterGpuMode();
    }
    return true;
  };

  const resetSettings = () =>
    setSettings({
      ...EASY_DEFAULT_SETTINGS,
      gpuSyncTicks: defaultSyncTicks,
      configOpen: currentSettings.configOpen,
    });

  const engage = () => {
    if (!engine || engine.modalOpen || active) return false;
    syncManualFromEngine();
    snapshot = captureEasySnapshot(engine);
    applyEasySettings(engine, currentSettings);
    engine._easyOutermostFirst = true;
    active = true;
    lastState = engine.state;
    engageVirtualInputs({ triggerEdge: true });
    if (currentSettings.gpuWgsl) {
      enterGpuMode();
    }
    syncUi();
    emitChange(true);
    return true;
  };

  const disengage = () => {
    if (!active) return false;
    const stayOnNonEasyGpu = Boolean(
      gpuActive &&
      currentSettings.gpuWgsl &&
      gpuEngine?.ready &&
      !gpuEngine.lost &&
      engine?.state === GameState.PLAYING &&
      engine?.wave > NON_EASY_GPU_MIN_WAVE
    );
    if (!stayOnNonEasyGpu) {
      exitGpuMode({ readBack: true, restoreAudio: true });
    } else {
      gpuEngine.setNonEasyMode?.(true);
      if (origOnSfx) engine.onSfx = origOnSfx;
      if (audio && typeof audio.applyConfig === 'function') {
        audio.applyConfig(engine.config);
      }
    }
    const snap = snapshot;
    snapshot = null;
    active = false;
    engine._easyOutermostFirst = false;
    restoreEasySnapshot(engine, snap, currentSettings.mods);
    disengageVirtualInputs();
    syncUi();
    emitChange(false);
    return true;
  };

  const toggle = () => {
    if (active) disengage();
    else engage();
    return active;
  };

  const cancel = () => {
    const wasActive = active;
    exitGpuMode({ readBack: false, restoreAudio: true });
    snapshot = null;
    active = false;
    if (wasActive) {
      disengageVirtualInputs();
      syncUi();
      emitChange(false);
    }
    return wasActive;
  };

  const onEngineState = (nextState) => {
    const transitioned = nextState !== lastState;
    lastState = nextState;
    if (preserveOnWaveJump) {
      if (nextState === GameState.START_NEW_FADE_OUT || nextState === GameState.START_NEW_FADE_IN) {
        exitGpuMode({ readBack: false, restoreAudio: false });
        return false;
      }
      if (nextState === GameState.PLAYING) {
        preserveOnWaveJump = false;
        preserveOnWaveJumpNonEasy = false;
        if (active) {
          applyEasySettings(engine, currentSettings);
          engageVirtualInputs({ triggerEdge: true });
        }
        if (currentSettings.gpuWgsl && (active || engine?.wave > NON_EASY_GPU_MIN_WAVE)) {
          enterGpuMode({ spawnWave: gpuPendingWaveSpawn });
        }
        syncUi();
        return false;
      }
    }
    if (RESET_STATES.has(nextState) || (transitioned && nextState === GameState.TITLE)) {
      if (active || gpuActive) return cancel();
      return false;
    }
    if (nextState === GameState.PLAYING && currentSettings.gpuWgsl && !gpuActive && (active || engine?.wave > NON_EASY_GPU_MIN_WAVE)) {
      enterGpuMode();
    }
    return false;
  };

  if (origSetAction) {
    engine.setAction = function wrappedSetAction(action, down) {
      if (ALL_HOLD_SET.has(action)) {
        manualHeld[action] = Boolean(down);
        if (active && currentSettings.hold[action]) {
          if (down) return origSetAction(action, true);
          if (engine.input?.[action]) {
            engine.input[action].held = true;
          }
          return;
        }
      }
      return origSetAction(action, down);
    };
  }

  if (origClearInput) {
    engine.clearInput = function wrappedClearInput() {
      for (const action of ALL_HOLD_ACTIONS) {
        manualHeld[action] = false;
      }
      return origClearInput();
    };
  }

  if (origSpawnPlayerBullet) {
    engine._spawnPlayerBullet = function wrappedSpawnPlayerBullet(...args) {
      const before = engine.bullets.length;
      const res = origSpawnPlayerBullet(...args);
      for (let i = before; i < engine.bullets.length; i++) {
        const b = engine.bullets[i];
        if (b && !b._gpuId) {
          b._gpuId = nextGpuBulletId++;
          if (nextGpuBulletId >= 0xFFFFFFF0) nextGpuBulletId = 1;
        }
      }
      return res;
    };
  }

  if (origUpdateShip) {
    engine._updateShip = function wrappedUpdateShip(...args) {
      const protect = active && (currentSettings.mods.invulnerable || gpuActive) && engine.state === GameState.PLAYING;
      if (protect && engine.ship && engine.ship.alive) {
        engine.ship.hp = 100;
        engine.shipDead = false;
      }
      const res = origUpdateShip(...args);
      if (protect && engine.ship && engine.ship.alive) {
        engine.ship.hp = 100;
        engine.shipDead = false;
      }
      return res;
    };
  }

  const canBatchGpuSubSteps = () =>
    Boolean(
      gpuActive &&
      (active || engine?.wave > NON_EASY_GPU_MIN_WAVE) &&
      engine?.state === GameState.PLAYING &&
      gpuEngine?.ready &&
      !gpuEngine.lost &&
      typeof gpuEngine.packSubStep === 'function' &&
      typeof gpuEngine.commitSubSteps === 'function'
    );

  const flushGpuBatch = () => {
    if (!gpuBatch || gpuBatch.packed <= 0) return;
    const count = gpuBatch.packed;
    gpuBatch.packed = 0;
    if (gpuEngine?.ready && !gpuEngine.lost) {
      gpuEngine.commitSubSteps(count);
    }
  };

  if (origStepTick) {
    engine.stepTick = function wrappedStepTick(...args) {
      if (active && engine.state === GameState.PLAYING) {
        applyEasySettings(engine, currentSettings);
        engageVirtualInputs({ triggerEdge: true });
      }
      let res;
      if (readbackPending && !gpuActive && (engine.state === GameState.PLAYING || engine.state === GameState.PAUSED)) {
        return undefined;
      }
      if (gpuActive && (active || engine.wave > NON_EASY_GPU_MIN_WAVE) && engine.state === GameState.PLAYING && gpuEngine?.ready && !gpuEngine.lost) {
        gpuEngine.setNonEasyMode?.(!active);
        engine.tick++;
        engine.aliens.length = 0;
        engine.bonuses.length = 0;
        if (active) {
          if (engine.ship) {
            engine.ship.hp = 100;
            engine.shipDead = false;
          }
          engine.gameOverPending = false;
        } else {
          if (engine._visualParticleSink?.active) {
            engine._visualParticleSink.onTickStep();
          } else {
            if (engine._fireballPool?.length) engine._fireballPool.step(DEFAULTS.fireballFrames, engine._stepMotionBound);
            if (engine._shrapnelPool?.length) engine._shrapnelPool.step(DEFAULTS.particleFrames, engine._stepMotionBound);
            if (engine._thrustPool?.length) engine._thrustPool.step(DEFAULTS.particleFrames, engine._stepMotionBound);
          }
          if (engine._fireballTicksRemaining > 0) engine._fireballTicksRemaining--;
        }
        if (typeof engine._updateBullets === 'function') engine._updateBullets(true);
        if (typeof engine._updateShip === 'function') engine._updateShip();
        if (gpuBatch && canBatchGpuSubSteps()) {
          gpuEngine.packSubStep(gpuBatch.packed, engine);
          gpuBatch.packed += 1;
          if (gpuBatch.packed >= MAX_GPU_SPEED) {
            flushGpuBatch();
          }
        } else {
          flushGpuBatch();
          gpuEngine.stepTick(engine);
        }
        if (!active) {
          const fireballsActive = (engine._fireballPool?.length || 0) > 0 || (engine._fireballTicksRemaining || 0) > 0;
          if (engine.shipDead && !fireballsActive) {
            if (engine.ships <= 0) {
              engine.gameOverPending = true;
            } else {
              engine.ships--;
              engine._setState(GameState.RESPAWN);
            }
          }
          if (engine.gameOverPending && !fireballsActive) {
            engine._beginGameOver?.();
          }
        }
      } else {
        flushGpuBatch();
        res = origStepTick(...args);
      }
      onEngineState(engine.state);
      if (active && engine.state === GameState.PLAYING) {
        applyEasySettings(engine, currentSettings);
        engageVirtualInputs({ triggerEdge: false });
      }
      return res;
    };
  }

  if (origAdvanceMs) {
    engine.advanceMs = function wrappedAdvanceMs(dtMs, ...rest) {
      if (!canBatchGpuSubSteps() || engine.modalOpen) {
        return origAdvanceMs(dtMs, ...rest);
      }
      const speed = sanitizeGpuSpeed(currentSettings.gpuSpeed);
      const rawDt = Math.max(0, Math.min(250, Number(dtMs) || 0));
      const scaledDt = rawDt * speed;
      const prevBatch = gpuBatch;
      gpuBatch = { packed: 0 };
      let steps = 0;
      try {
        if (speed <= 1) {
          steps = origAdvanceMs(dtMs, ...rest);
        } else {
          // Run scaled sub-steps in chunks <= 250ms per engine clamp? No, advance accumulator directly up to MAX_GPU_SPEED ticks!
          engine._accumMs = (engine._accumMs || 0) + Math.min(scaledDt, MAX_GPU_SPEED * TICK_MS);
          engine._needsRender = false;
          while (engine._accumMs >= TICK_MS && steps < MAX_GPU_SPEED) {
            if (engine.modalOpen || !canBatchGpuSubSteps()) break;
            engine._accumMs -= TICK_MS;
            engine._skipRender = engine._accumMs >= TICK_MS && steps + 1 < MAX_GPU_SPEED;
            engine.stepTick();
            steps++;
          }
          engine._skipRender = false;
          if (engine._needsRender) {
            engine._needsRender = false;
            engine.renderPlayfield();
          }
        }
      } finally {
        flushGpuBatch();
        gpuBatch = prevBatch;
      }
      return steps;
    };
  }

  if (origStepTicks) {
    engine.stepTicks = function wrappedStepTicks(count = 1, ...rest) {
      if (!canBatchGpuSubSteps() || count <= 1) {
        return origStepTicks(count, ...rest);
      }
      const prevBatch = gpuBatch;
      gpuBatch = { packed: 0 };
      try {
        return origStepTicks(count, ...rest);
      } finally {
        flushGpuBatch();
        gpuBatch = prevBatch;
      }
    };
  }

  if (engine) {
    engine._gpuEasyBridge = {
      isEnabled: () => Boolean(currentSettings.gpuWgsl && gpuEngine?.ready && !gpuEngine.lost),
      isActive: () => gpuActive,
      isEngagedAndGpuEnabled: () => Boolean(active && currentSettings.gpuWgsl && gpuEngine?.ready && !gpuEngine.lost),
      shouldUseGpuForWave: (waveNum) => Boolean(
        currentSettings.gpuWgsl && gpuEngine?.ready && !gpuEngine.lost && (active || Number(waveNum) > NON_EASY_GPU_MIN_WAVE)
      ),
      getRocksAlive: () => (gpuActive ? (gpuEngine?.lastKnownRocksAlive || 0) : 0),
      getReservoirInfo: () => (gpuActive && gpuEngine?.getReservoirInfo ? gpuEngine.getReservoirInfo() : null),
      getSyncTicks: () => currentSettings.gpuSyncTicks,
      setWaveJumpPreservingGpu: (v, nonEasy = false) => {
        preserveOnWaveJump = Boolean(v);
        preserveOnWaveJumpNonEasy = Boolean(v && nonEasy);
      },
      isPreservingWaveJump: () => Boolean(
        preserveOnWaveJump && currentSettings.gpuWgsl && gpuEngine?.ready && !gpuEngine.lost && (active || preserveOnWaveJumpNonEasy)
      ),
      markPendingGpuWaveSpawn: () => { gpuPendingWaveSpawn = true; },
      markFreshCpuWave: (waveNum) => {
        freshCpuWave = waveNum > 1
          ? { wave: waveNum, tick: engine.tick, len: engine._rockPool?.length || engine.rocks?.length || 0 }
          : null;
      },
      activatePendingGpuWaveSpawn: () => {
        if (!currentSettings.gpuWgsl || !gpuEngine?.ready || gpuEngine.lost) return false;
        if (!active && !(engine?.wave > NON_EASY_GPU_MIN_WAVE)) return false;
        if (engine.state !== GameState.PLAYING || !gpuPendingWaveSpawn) return false;
        preserveOnWaveJump = false;
        preserveOnWaveJumpNonEasy = false;
        if (active) {
          applyEasySettings(engine, currentSettings);
          engageVirtualInputs({ triggerEdge: true });
        }
        return enterGpuMode({ spawnWave: true });
      },
      consumePendingGpuWaveSpawn: () => {
        if (!gpuPendingWaveSpawn) return false;
        gpuPendingWaveSpawn = false;
        return true;
      },
      spawnWaveDirect: (waveNum, opts = undefined) => {
        if (!gpuEngine?.ready || gpuEngine.lost) return false;
        const ok = gpuEngine.spawnWave(waveNum, 1, opts);
        if (ok && gpuActive) {
          scoreBridgeHooks?.onGpuWaveSpawned?.(waveNum, gpuEngine.lastKnownRocksAlive, gpuEngine.getReservoirInfo?.() || null);
          if (ui && typeof ui.render === 'function') ui.render(true);
        } else if (!ok && gpuActive) {
          exitGpuMode({ readBack: false, restoreAudio: true });
          setGpuStatus('Fallback: CPU mode (capacity/OOM)');
        }
        return ok;
      },
      attachScoreHooks: (hooks) => { scoreBridgeHooks = hooks || null; },
      flushSync: () => (gpuActive && gpuEngine ? gpuEngine.flushSync() : Promise.resolve(null)),
      prepareRocksForSave: async (maxRead = 250000) => {
        if (!gpuActive || !gpuEngine) {
          return { ok: true, restoredTemporarily: false };
        }
        await gpuEngine.flushSync();
        if (gpuEngine.getReservoirInfo?.()?.active) {
          return { ok: true, restoredTemporarily: false, reservoirO1: true };
        }
        const alive = gpuEngine.lastKnownRocksAlive || 0;
        if (alive > maxRead) {
          return { ok: false, error: `Too many GPU rocks to save (${alive} > ${maxRead})` };
        }
        const rocks = await gpuEngine.readBackRocks(maxRead);
        if (!rocks) {
          return { ok: false, error: 'GPU readback failed' };
        }
        engine.rocks = rocks;
        return { ok: true, restoredTemporarily: true };
      },
      finishSaveAfterReadback: (info) => {
        if (info?.restoredTemporarily && gpuActive && engine) {
          engine.rocks.length = 0;
        }
      },
      exitForLoad: () => exitGpuMode({ readBack: false, restoreAudio: true }),
    };
  }

  const bindGpuCallbacks = (ge) => {
    if (!ge) return;
    ge.onCounterSync = (folded, wave) => {
      scoreBridgeHooks?.applyGpuSyncDelta?.(folded, wave);
      if (
        folded?.shipHit &&
        gpuActive &&
        !active &&
        engine?.ship &&
        engine.ship.alive &&
        !engine.shipDead &&
        (engine.tick || 0) > (engine.respawnEndTick || 0)
      ) {
        engine.ship.hp = 0;
      }
    };
    ge.onWaveCleared = (clearedWave) => {
      if (!gpuActive || !engine) return;
      engine.wave = clearedWave + 1;
      engine.fastRocks = engine.wave % 3 === 0;
      engine.babyRocks = engine.wave % 4 === 0;
      engine.justMiners = engine.wave % 5 === 0;
      engine.bonusORama = engine.wave % 11 === 0;
      engine.rockSetIndex = (engine.rockSetIndex + 1) % ROCKSET_COUNT;
      if (!ge.spawnWave(engine.wave)) {
        scoreBridgeHooks?.onGpuWaveCleared?.(engine.wave, 0);
        exitGpuMode({ readBack: false, restoreAudio: true });
        setGpuStatus('Fallback: CPU mode (capacity/OOM)');
        if (typeof engine._initWave === 'function') {
          engine._initWave(engine.wave);
        }
        if (typeof engine.renderPlayfield === 'function') {
          engine.renderPlayfield();
        }
      } else {
        scoreBridgeHooks?.onGpuWaveCleared?.(engine.wave, ge.lastKnownRocksAlive);
      }
      if (ui && typeof ui.render === 'function') ui.render(true);
    };
    ge.onDeviceLost = () => {
      const gpuRes = ge.getReservoirInfo?.() || null;
      exitGpuMode({ readBack: false, restoreAudio: true });
      setGpuStatus('Fallback: device lost');
      const canFallback =
        computeWaveRockCountBigInt(engine?.wave) <= 25000000n ||
        Boolean(scoreBridgeHooks?.supportsReservoirWave?.(engine?.wave));
      if (
        engine &&
        engine.state === GameState.PLAYING &&
        (engine.rocks?.length || 0) === 0 &&
        canFallback &&
        typeof engine._initWave === 'function'
      ) {
        if (gpuRes?.active && scoreBridgeHooks?.respawnCpuWaveWithReservoir) {
          scoreBridgeHooks.respawnCpuWaveWithReservoir(engine.wave, gpuRes);
        } else {
          engine._initWave(engine.wave);
        }
        scoreBridgeHooks?.onCpuRocksRestored?.();
        if (typeof engine.renderPlayfield === 'function') engine.renderPlayfield();
      }
    };
    ge.onOutOfMemory = () => {
      if (gpuActive) {
        const gpuRes = ge.getReservoirInfo?.() || null;
        exitGpuMode({ readBack: false, restoreAudio: true });
        setGpuStatus('Fallback: CPU mode (GPU OOM)');
        const canFallback =
          computeWaveRockCountBigInt(engine?.wave) <= 25000000n ||
          Boolean(scoreBridgeHooks?.supportsReservoirWave?.(engine?.wave));
        if (
          engine &&
          engine.state === GameState.PLAYING &&
          (engine.rocks?.length || 0) === 0 &&
          canFallback &&
          typeof engine._initWave === 'function'
        ) {
          if (gpuRes?.active && scoreBridgeHooks?.respawnCpuWaveWithReservoir) {
            scoreBridgeHooks.respawnCpuWaveWithReservoir(engine.wave, gpuRes);
          } else {
            engine._initWave(engine.wave);
          }
          scoreBridgeHooks?.onCpuRocksRestored?.();
          if (typeof engine.renderPlayfield === 'function') engine.renderPlayfield();
        }
      }
    };
  };

  if (gpuEngine) {
    bindGpuCallbacks(gpuEngine);
    if (typeof gpuEngine.setSpeed === 'function') gpuEngine.setSpeed(currentSettings.gpuSpeed);
  }

  const attachGpuEngine = (nextEngine) => {
    gpuEngine = nextEngine || null;
    if (gpuEngine) {
      bindGpuCallbacks(gpuEngine);
      gpuEngine.setSyncTicks(currentSettings.gpuSyncTicks);
      if (typeof gpuEngine.setSpeed === 'function') gpuEngine.setSpeed(currentSettings.gpuSpeed);
      if (gpuEngine.ready && !gpuEngine.lost) {
        setGpuStatus(gpuActive ? `Active (/${currentSettings.gpuSyncTicks}t · ${currentSettings.gpuSpeed}x)` : 'Ready');
        if (currentSettings.gpuWgsl && !gpuActive && engine?.state === GameState.PLAYING && (active || engine?.wave > NON_EASY_GPU_MIN_WAVE)) {
          enterGpuMode();
        }
      } else {
        setGpuStatus(gpuEngine.statusText || 'Fallback: CPU mode');
      }
    }
  };

  const destroy = () => {
    disengage();
    exitGpuMode({ readBack: false, restoreAudio: true });
    if (origSetAction) engine.setAction = origSetAction;
    if (origClearInput) engine.clearInput = origClearInput;
    if (origUpdateShip) engine._updateShip = origUpdateShip;
    if (origStepTick) engine.stepTick = origStepTick;
    if (origAdvanceMs) engine.advanceMs = origAdvanceMs;
    if (origStepTicks) engine.stepTicks = origStepTicks;
    if (origSpawnPlayerBullet) engine._spawnPlayerBullet = origSpawnPlayerBullet;
    if (origOnSfx) engine.onSfx = origOnSfx;
    if (engine && engine._gpuEasyBridge) delete engine._gpuEasyBridge;
  };

  return {
    isActive: () => active,
    isGpuActive: () => gpuActive,
    getGpuStatus: () => gpuStatusText,
    setGpuStatus,
    attachGpuEngine,
    enterGpuMode,
    exitGpuMode,
    getSnapshot: () => (snapshot ? { ...snapshot } : null),
    getExportSnapshot: () => getScopedSnapshotPatch(snapshot, currentSettings.mods),
    getSettings: () => sanitizeEasySettings(currentSettings),
    hasUserGpuOptOut: () => userGpuOptOut,
    autoEnableGpuWgsl,
    setSettings,
    resetSettings,
    engage,
    disengage,
    toggle,
    cancel,
    onEngineState,
    destroy,
  };
}

const EASY_CSS = `
#yaac-easy-root {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 41;
  user-select: none;
  -webkit-user-select: none;
  touch-action: none;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
}
.yaac-easy-dock {
  position: fixed;
  width: 104px;
  padding: 5px 7px 6px;
  background: #c0c0c0;
  border-top: 2px solid #ffffff;
  border-left: 2px solid #ffffff;
  border-right: 2px solid #404040;
  border-bottom: 2px solid #404040;
  box-shadow:
    inset -1px -1px 0 #808080,
    inset 1px 1px 0 #dfdfdf,
    2px 2px 6px rgba(0, 0, 0, 0.35);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
  pointer-events: auto;
  touch-action: none;
  overflow: hidden;
}
.yaac-easy-header {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 1px 4px;
  background: #000080;
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.3px;
}
.yaac-easy-header-right {
  display: inline-flex;
  align-items: center;
  gap: 3px;
}
.yaac-easy-engine-pill {
  font-size: 7.5px;
  line-height: 1;
  padding: 1px 3px;
  border-radius: 2px;
  font-weight: 700;
  letter-spacing: 0.2px;
  background: #2b2b42;
  color: #dcdcf0;
  border: 1px solid rgba(255, 255, 255, 0.28);
}
.yaac-easy-engine-pill.ready {
  background: #1c3a5e;
  color: #bfe0ff;
  border-color: #6ab0ff;
}
.yaac-easy-engine-pill.gpu {
  background: #005800;
  color: #80ff98;
  border-color: #30ff60;
}
.yaac-easy-dock.active .yaac-easy-header {
  background: #800000;
}
.yaac-easy-led {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #480000;
  border: 1px solid #000000;
  box-shadow: inset 1px 1px 0 rgba(255, 255, 255, 0.25);
}
.yaac-easy-dock.active .yaac-easy-led {
  background: #28ff58;
  box-shadow: 0 0 6px #30ff60, inset 1px 1px 0 #d8ffe0;
}
.yaac-easy-well {
  width: 82px;
  height: 82px;
  border-radius: 50%;
  background: #9a9a9a;
  border-top: 2px solid #404040;
  border-left: 2px solid #404040;
  border-right: 2px solid #ffffff;
  border-bottom: 2px solid #ffffff;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 4px;
}
.yaac-easy-btn {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  border: 2px solid #520000;
  background: radial-gradient(circle at 34% 30%, #ff6b6b 0%, #e01414 48%, #980000 100%);
  color: #ffffff;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 15px;
  font-weight: 900;
  letter-spacing: 1px;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.75);
  box-shadow:
    0 4px 0 #5f0000,
    0 5px 8px rgba(0, 0, 0, 0.45),
    inset 0 2px 3px rgba(255, 255, 255, 0.45);
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  touch-action: manipulation;
  -webkit-tap-highlight-color: transparent;
  outline: none;
  padding: 0;
  transition: transform 40ms ease, box-shadow 40ms ease;
}
.yaac-easy-btn.active {
  transform: translateY(3px);
  background: radial-gradient(circle at 42% 40%, #ff9370 0%, #ff1e1e 48%, #b30000 100%);
  box-shadow:
    0 1px 0 #5f0000,
    0 0 14px rgba(255, 48, 48, 0.85),
    inset 0 2px 5px rgba(0, 0, 0, 0.35);
}
.yaac-easy-caption {
  font-size: 9px;
  font-weight: 700;
  color: #000000;
  letter-spacing: 0.4px;
  line-height: 1;
}
.yaac-easy-dock.expanded {
  width: 208px;
  padding: 4px 7px 6px;
  gap: 4px;
}
.yaac-easy-dock.active .yaac-easy-caption {
  color: #a80000;
}
.yaac-easy-cfg-toggle {
  width: 100%;
  padding: 2px 6px;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 9px;
  font-weight: 700;
  color: #000000;
  background: #c0c0c0;
  border-top: 1px solid #ffffff;
  border-left: 1px solid #ffffff;
  border-right: 1px solid #404040;
  border-bottom: 1px solid #404040;
  box-shadow: inset -1px -1px 0 #808080, inset 1px 1px 0 #dfdfdf;
  cursor: pointer;
  line-height: 1.2;
  outline: none;
}
.yaac-easy-cfg-toggle:active,
.yaac-easy-dock.expanded .yaac-easy-cfg-toggle {
  border-top: 1px solid #404040;
  border-left: 1px solid #404040;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  box-shadow: inset 1px 1px 0 #808080;
  background: #b6b6b6;
}
.yaac-easy-settings {
  width: 100%;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding-top: 2px;
  touch-action: pan-y;
  -webkit-overflow-scrolling: touch;
}
.yaac-easy-settings * {
  touch-action: pan-y;
}
.yaac-easy-settings[hidden] {
  display: none;
}
.yaac-easy-group {
  width: 100%;
  box-sizing: border-box;
  padding: 4px 5px;
  background: #c8c8c8;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  box-shadow: inset 1px 1px 0 #dfdfdf;
}
.yaac-easy-group-hdr {
  font-size: 8.5px;
  font-weight: 700;
  color: #000080;
  letter-spacing: 0.3px;
  margin-bottom: 3px;
  line-height: 1;
}
.yaac-easy-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 2px 5px;
}
.yaac-easy-opt {
  display: flex;
  align-items: center;
  gap: 3px;
  font-size: 9px;
  line-height: 1.15;
  color: #000000;
  cursor: pointer;
  white-space: nowrap;
  min-width: 0;
}
.yaac-easy-opt input {
  width: 11px;
  height: 11px;
  margin: 0;
  padding: 0;
  accent-color: #000080;
  cursor: pointer;
  flex: 0 0 auto;
}
.yaac-easy-opt span {
  overflow: hidden;
  text-overflow: ellipsis;
}
.yaac-easy-gpu-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
}
.yaac-easy-gpu-subrow {
  display: flex;
  align-items: center;
  justify-content: flex-start;
  gap: 6px;
  margin-top: 2px;
}
.yaac-easy-gpu-sync-lbl {
  display: flex;
  align-items: center;
  gap: 3px;
  font-size: 8.5px;
  color: #000000;
  white-space: nowrap;
}
.yaac-easy-gpu-select {
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 8.5px;
  color: #000000;
  background: #ffffff;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  padding: 0 2px;
  height: 16px;
  cursor: pointer;
}
.yaac-easy-gpu-input {
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 8.5px;
  color: #000000;
  background: #ffffff;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  padding: 0 2px;
  width: 38px;
  height: 16px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.yaac-easy-gpu-status {
  margin-top: 2px;
  font-size: 8px;
  line-height: 1.15;
  color: #404040;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.yaac-easy-gpu-status.active {
  color: #006600;
  font-weight: 700;
}
.yaac-easy-gpu-status.fallback {
  color: #800000;
}
.yaac-easy-settings-foot {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  padding-right: 12px;
}
.yaac-easy-reset {
  padding: 2px 6px;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 8.5px;
  font-weight: 700;
  color: #000000;
  background: #c0c0c0;
  border-top: 1px solid #ffffff;
  border-left: 1px solid #ffffff;
  border-right: 1px solid #404040;
  border-bottom: 1px solid #404040;
  cursor: pointer;
  outline: none;
}
.yaac-easy-reset:active {
  border-top: 1px solid #404040;
  border-left: 1px solid #404040;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
}
body.yaac-touch-portrait .yaac-easy-dock:not(.expanded) {
  width: 112px;
}
body.yaac-touch-landscape .yaac-easy-dock:not(.expanded) {
  width: 96px;
  padding: 4px 6px 5px;
}
body.yaac-touch-landscape .yaac-easy-dock.expanded {
  width: 162px;
  padding: 3px 5px 4px;
  gap: 3px;
}
body.yaac-touch-landscape .yaac-easy-well {
  width: 68px;
  height: 68px;
}
body.yaac-touch-landscape .yaac-easy-dock.expanded .yaac-easy-well {
  width: 44px;
  height: 44px;
  padding: 3px;
}
body.yaac-touch-landscape .yaac-easy-btn {
  font-size: 13px;
}
body.yaac-touch-landscape .yaac-easy-dock.expanded .yaac-easy-btn {
  font-size: 10px;
  letter-spacing: 0.4px;
}
body.yaac-touch-landscape .yaac-easy-dock.expanded .yaac-easy-opt {
  font-size: 8px;
  gap: 2px;
}
body.yaac-touch-landscape .yaac-easy-dock.expanded .yaac-easy-opt input {
  width: 10px;
  height: 10px;
}
`;

export function initEasyButtonMod({ engine, ui, audio, doc, win, gpuEngine: injectedGpuEngine = null } = {}) {
  const d = doc || (typeof document !== 'undefined' ? document : null);
  const w = win || (typeof window !== 'undefined' ? window : null);
  if (!d || !w || !engine || !ui) return null;

  const storage = getDefaultStorage(w);

  const styleEl = d.createElement('style');
  styleEl.id = 'yaac-easy-style';
  styleEl.textContent = EASY_CSS;
  d.head.appendChild(styleEl);

  const root = d.createElement('div');
  root.id = 'yaac-easy-root';

  const dock = d.createElement('div');
  dock.id = 'yaac-easy-dock';
  dock.className = 'yaac-easy-dock';

  const header = d.createElement('div');
  header.className = 'yaac-easy-header';
  const title = d.createElement('span');
  title.textContent = 'MOD';
  const hdrRight = d.createElement('span');
  hdrRight.className = 'yaac-easy-header-right';
  const enginePill = d.createElement('span');
  enginePill.id = 'yaac-easy-engine-pill';
  enginePill.className = 'yaac-easy-engine-pill';
  enginePill.textContent = 'CPU';
  enginePill.title = 'Active compute engine: CPU';
  const led = d.createElement('span');
  led.className = 'yaac-easy-led';
  hdrRight.append(enginePill, led);
  header.append(title, hdrRight);

  const well = d.createElement('div');
  well.className = 'yaac-easy-well';

  const btn = d.createElement('button');
  btn.id = 'yaac-easy-btn';
  btn.type = 'button';
  btn.className = 'yaac-easy-btn';
  btn.textContent = 'EASY';
  btn.title = 'Click to toggle Easy Mode (configurable upgrades & auto-hold keys)';
  btn.setAttribute('aria-label', 'Easy Mode (click to toggle configured upgrades and hold keys)');
  btn.setAttribute('aria-pressed', 'false');
  well.appendChild(btn);

  const caption = d.createElement('div');
  caption.className = 'yaac-easy-caption';
  caption.textContent = 'CLICK TO MAX';

  const configToggle = d.createElement('button');
  configToggle.id = 'yaac-easy-config-toggle';
  configToggle.type = 'button';
  configToggle.className = 'yaac-easy-cfg-toggle';
  configToggle.textContent = 'Config \u25be';
  configToggle.title = 'Show/hide Easy Mode settings and auto-hold keys';
  configToggle.setAttribute('aria-expanded', 'false');

  const settingsPanel = d.createElement('div');
  settingsPanel.id = 'yaac-easy-settings';
  settingsPanel.className = 'yaac-easy-settings';
  settingsPanel.hidden = true;

  const modCheckboxes = {};
  const holdCheckboxes = {};
  const checkboxCleanups = [];

  const modsGroup = d.createElement('div');
  modsGroup.className = 'yaac-easy-group';
  const modsHdr = d.createElement('div');
  modsHdr.className = 'yaac-easy-group-hdr';
  modsHdr.textContent = 'EASY MODS';
  const modsGrid = d.createElement('div');
  modsGrid.className = 'yaac-easy-grid';
  for (const def of EASY_MOD_DEFS) {
    const lbl = d.createElement('label');
    lbl.className = 'yaac-easy-opt';
    lbl.title = def.title;
    const cb = d.createElement('input');
    cb.type = 'checkbox';
    cb.id = `yaac-easy-mod-${def.key}`;
    const sp = d.createElement('span');
    sp.textContent = def.label;
    lbl.append(cb, sp);
    modsGrid.appendChild(lbl);
    modCheckboxes[def.key] = cb;
  }
  modsGroup.append(modsHdr, modsGrid);

  const holdGroup = d.createElement('div');
  holdGroup.className = 'yaac-easy-group';
  const holdHdr = d.createElement('div');
  holdHdr.className = 'yaac-easy-group-hdr';
  holdHdr.textContent = 'HOLD KEYS';
  const holdGrid = d.createElement('div');
  holdGrid.className = 'yaac-easy-grid';
  for (const def of EASY_HOLD_DEFS) {
    const lbl = d.createElement('label');
    lbl.className = 'yaac-easy-opt';
    lbl.title = def.title;
    const cb = d.createElement('input');
    cb.type = 'checkbox';
    cb.id = `yaac-easy-hold-${def.action}`;
    const sp = d.createElement('span');
    sp.textContent = def.label;
    lbl.append(cb, sp);
    holdGrid.appendChild(lbl);
    holdCheckboxes[def.action] = cb;
  }
  holdGroup.append(holdHdr, holdGrid);

  const gpuGroup = d.createElement('div');
  gpuGroup.className = 'yaac-easy-group';
  const gpuHdr = d.createElement('div');
  gpuHdr.className = 'yaac-easy-group-hdr';
  gpuHdr.textContent = 'ENGINE';
  const gpuRow = d.createElement('div');
  gpuRow.className = 'yaac-easy-gpu-row';
  const gpuLbl = d.createElement('label');
  gpuLbl.className = 'yaac-easy-opt';
  gpuLbl.title = 'Opt-in WebGPU (WGSL) compute + instanced render when EASY is engaged';
  const gpuCheckbox = d.createElement('input');
  gpuCheckbox.type = 'checkbox';
  gpuCheckbox.id = 'yaac-easy-gpu-wgsl';
  const gpuSpan = d.createElement('span');
  gpuSpan.textContent = 'GPU (WGSL)';
  gpuLbl.append(gpuCheckbox, gpuSpan);

  const gpuSyncLbl = d.createElement('label');
  gpuSyncLbl.className = 'yaac-easy-gpu-sync-lbl';
  gpuSyncLbl.title = 'Ticks between non-blocking GPU->SCORE+ counter syncs (1-1000)';
  const gpuSyncPrefix = d.createElement('span');
  gpuSyncPrefix.textContent = 'Sync';
  const gpuSyncInput = d.createElement('input');
  gpuSyncInput.type = 'number';
  gpuSyncInput.id = 'yaac-easy-gpu-sync';
  gpuSyncInput.className = 'yaac-easy-gpu-input';
  gpuSyncInput.min = '1';
  gpuSyncInput.max = '1000';
  gpuSyncInput.step = '1';
  gpuSyncInput.inputMode = 'numeric';
  gpuSyncInput.setAttribute('aria-label', 'GPU sync ticks (1-1000)');
  const gpuSyncSuffix = d.createElement('span');
  gpuSyncSuffix.textContent = 't';
  gpuSyncLbl.append(gpuSyncPrefix, gpuSyncInput, gpuSyncSuffix);
  gpuRow.append(gpuLbl, gpuSyncLbl);

  const gpuSpeedRow = d.createElement('div');
  gpuSpeedRow.className = 'yaac-easy-gpu-subrow';
  const gpuSpeedLbl = d.createElement('label');
  gpuSpeedLbl.className = 'yaac-easy-gpu-sync-lbl';
  gpuSpeedLbl.title = 'GPU sub-step multiplier per frame (1x-16x, opt-in when GPU WGSL is active)';
  const gpuSpeedPrefix = d.createElement('span');
  gpuSpeedPrefix.textContent = 'Speed';
  const gpuSpeedSelect = d.createElement('select');
  gpuSpeedSelect.id = 'yaac-easy-gpu-speed';
  gpuSpeedSelect.className = 'yaac-easy-gpu-select';
  gpuSpeedSelect.setAttribute('aria-label', 'GPU speed multiplier');
  for (const sp of ALLOWED_GPU_SPEEDS) {
    const opt = d.createElement('option');
    opt.value = String(sp);
    opt.textContent = `${sp}x`;
    gpuSpeedSelect.appendChild(opt);
  }
  gpuSpeedLbl.append(gpuSpeedPrefix, gpuSpeedSelect);
  gpuSpeedRow.append(gpuSpeedLbl);

  const gpuStatusEl = d.createElement('div');
  gpuStatusEl.id = 'yaac-easy-gpu-status';
  gpuStatusEl.className = 'yaac-easy-gpu-status';
  gpuStatusEl.textContent = 'Checking WebGPU...';
  gpuGroup.append(gpuHdr, gpuRow, gpuSpeedRow, gpuStatusEl);

  const settingsFoot = d.createElement('div');
  settingsFoot.className = 'yaac-easy-settings-foot';
  const resetButton = d.createElement('button');
  resetButton.id = 'yaac-easy-reset-btn';
  resetButton.type = 'button';
  resetButton.className = 'yaac-easy-reset';
  resetButton.textContent = 'Defaults';
  resetButton.title = 'Reset Easy Mode mods and Hold Keys to defaults';
  settingsFoot.appendChild(resetButton);

  settingsPanel.append(modsGroup, holdGroup, gpuGroup, settingsFoot);

  const grip = d.createElement('div');
  grip.className = 'yaac-win-grip';
  grip.title = 'Drag to resize MOD / EASY';

  dock.append(header, well, caption, configToggle, settingsPanel, grip);
  root.appendChild(dock);
  d.body.appendChild(root);

  const wm = acquireWindowManager({ ui, doc: d, win: w });

  const syncSettingsDom = (s) => {
    const open = Boolean(s.configOpen);
    dock.classList.toggle('expanded', open);
    settingsPanel.hidden = !open;
    configToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    configToggle.textContent = open ? 'Config \u25b4' : 'Config \u25be';
    for (const def of EASY_MOD_DEFS) {
      if (modCheckboxes[def.key]) modCheckboxes[def.key].checked = Boolean(s.mods[def.key]);
    }
    for (const def of EASY_HOLD_DEFS) {
      if (holdCheckboxes[def.action]) holdCheckboxes[def.action].checked = Boolean(s.hold[def.action]);
    }
    gpuCheckbox.checked = Boolean(s.gpuWgsl);
    gpuSyncInput.value = String(sanitizeSyncTicks(s.gpuSyncTicks));
    gpuSpeedSelect.value = String(sanitizeGpuSpeed(s.gpuSpeed));
  };

  let ownedGpuEngine = null;
  let modDestroyed = false;
  let fallbackGpuInitPromise = null;

  const updateGpuStatusDom = (text, info = {}) => {
    gpuStatusEl.textContent = text;
    gpuStatusEl.classList.toggle('active', Boolean(info.active));
    gpuStatusEl.classList.toggle('fallback', Boolean(!info.ready && !info.active && /fallback|unavailable|lost|no webgpu/i.test(text)));
    gpuCheckbox.disabled = !info.ready && !info.active && !info.fallbackAvailable;
    const isGpuActive = Boolean(info.active);
    const simdReady = Boolean(engine?._rockPool?.wasmSimdReady);
    enginePill.textContent = isGpuActive ? 'GPU' : 'CPU';
    enginePill.classList.toggle('gpu', isGpuActive);
    enginePill.classList.toggle('ready', !isGpuActive && Boolean(info.ready));
    enginePill.title = isGpuActive
      ? `Active compute engine: GPU (${text || 'WebGPU WGSL'})`
      : `Active compute engine: CPU (${simdReady ? 'WASM SIMD' : 'JS'}${info.ready ? ' — WebGPU ready' : ''})`;
  };

  let initFallbackGpuOnDemand = null;

  const ctrl = createEasyController({
    engine,
    ui,
    audio,
    storage,
    win: w,
    gpuEngine: injectedGpuEngine,
    onChange(engaged) {
      dock.classList.toggle('active', engaged);
      btn.classList.toggle('active', engaged);
      btn.setAttribute('aria-pressed', engaged ? 'true' : 'false');
      caption.textContent = engaged ? 'ENGAGED' : 'CLICK TO MAX';
    },
    onSettingsChange(next) {
      syncSettingsDom(next);
    },
    onGpuStatusChange(text, info) {
      updateGpuStatusDom(text, info);
    },
    onRequestFallbackGpuInit() {
      initFallbackGpuOnDemand?.();
    },
  });

  if (injectedGpuEngine) {
    updateGpuStatusDom(
      injectedGpuEngine.ready && !injectedGpuEngine.lost ? 'Ready' : 'Fallback: CPU mode',
      { ready: Boolean(injectedGpuEngine.ready && !injectedGpuEngine.lost), active: ctrl.isGpuActive() },
    );
  } else if (ui.gpuEasyCanvas && engine?.assets && typeof w.navigator?.gpu?.requestAdapter === 'function') {
    updateGpuStatusDom('Checking WebGPU...', { ready: false, active: false });
    const forceGpu = hasForceGpuQueryFlag(w);
    initFallbackGpuOnDemand = () => {
      if (fallbackGpuInitPromise || ownedGpuEngine || modDestroyed) return fallbackGpuInitPromise;
      updateGpuStatusDom('Initializing WebGPU (software)...', { ready: false, active: false, fallbackAvailable: true });
      fallbackGpuInitPromise = probeWebGPUAvailability(w.navigator, { allowFallback: true }).then(async (fbProbe) => {
        if (modDestroyed || ownedGpuEngine) return false;
        if (!fbProbe?.supported) {
          updateGpuStatusDom(fbProbe?.reason || 'Fallback: CPU mode', { ready: false, active: false });
          return false;
        }
        const ge = new WebGPUEasyEngine({
          canvas: ui.gpuEasyCanvas,
          assets: engine.assets,
          syncTicks: ctrl.getSettings().gpuSyncTicks,
          speed: ctrl.getSettings().gpuSpeed,
          isMobile: Boolean(fbProbe.isMobile || isCoarseTouchDevice(w)),
        });
        const ok = await ge.init(fbProbe);
        if (modDestroyed || ownedGpuEngine) {
          ge.destroy();
          return false;
        }
        if (!ok) {
          ge.destroy();
          updateGpuStatusDom('Fallback: WebGPU init failed', { ready: false, active: false });
          return false;
        }
        ownedGpuEngine = ge;
        ctrl.attachGpuEngine(ge);
        return true;
      }).catch(() => {
        if (!modDestroyed) {
          updateGpuStatusDom('Fallback: CPU mode', { ready: false, active: false });
        }
        return false;
      });
      return fallbackGpuInitPromise;
    };

    probeWebGPUAvailability(w.navigator).then(async (probe) => {
      if (modDestroyed) return;
      if (!probe?.supported) {
        if (probe?.isFallback) {
          if (forceGpu || ctrl.getSettings().gpuWgsl) {
            if (forceGpu && !ctrl.getSettings().gpuWgsl) {
              ctrl.setSettings({ ...ctrl.getSettings(), gpuWgsl: true });
            }
            await initFallbackGpuOnDemand();
          } else {
            updateGpuStatusDom('Software GPU (CPU WASM default)', {
              ready: false,
              active: false,
              fallbackAvailable: true,
            });
          }
          return;
        }
        updateGpuStatusDom(probe?.reason || 'Fallback: CPU mode', { ready: false, active: false });
        return;
      }
      const ge = new WebGPUEasyEngine({
        canvas: ui.gpuEasyCanvas,
        assets: engine.assets,
        syncTicks: ctrl.getSettings().gpuSyncTicks,
        speed: ctrl.getSettings().gpuSpeed,
        isMobile: Boolean(probe.isMobile || isCoarseTouchDevice(w)),
      });
      const ok = await ge.init(probe);
      if (modDestroyed) {
        ge.destroy();
        return;
      }
      if (!ok) {
        ge.destroy();
        updateGpuStatusDom('Fallback: WebGPU init failed', { ready: false, active: false });
        return;
      }
      ownedGpuEngine = ge;
      ctrl.attachGpuEngine(ge);
      if (!probe.isFallback && !ctrl.hasUserGpuOptOut()) {
        ctrl.autoEnableGpuWgsl();
      }
    }).catch(() => {
      if (!modDestroyed) {
        updateGpuStatusDom('Fallback: CPU mode', { ready: false, active: false });
      }
    });
  } else {
    updateGpuStatusDom('Unavailable (no WebGPU)', { ready: false, active: false });
  }

  syncSettingsDom(ctrl.getSettings());

  // Wrap game lifecycle & modal hooks cleanly so toggle state never leaks across resets/dialogs/saves.
  const origStartNewGame = engine.startNewGame.bind(engine);
  const origLoadSavedGame = engine.loadSavedGame.bind(engine);
  const origQuitToTitle = engine.quitToTitle.bind(engine);
  const origExportSaveData = engine.exportSaveData.bind(engine);
  const origSyncMenuStates = ui.syncMenuStates.bind(ui);
  const origOpenModal = ui.openModal.bind(ui);

  engine.startNewGame = function wrappedStartNewGame(...args) {
    if (engine._gpuEasyBridge?.isPreservingWaveJump?.()) {
      const res = origStartNewGame(...args);
      if (engine.state === GameState.PLAYING) {
        ctrl.onEngineState(GameState.PLAYING);
      }
      return res;
    }
    ctrl.cancel();
    return origStartNewGame(...args);
  };
  engine.loadSavedGame = function wrappedLoadSavedGame(...args) {
    ctrl.cancel();
    return origLoadSavedGame(...args);
  };
  engine.quitToTitle = function wrappedQuitToTitle(...args) {
    ctrl.cancel();
    return origQuitToTitle(...args);
  };
  engine.exportSaveData = function wrappedExportSaveData(...args) {
    const data = origExportSaveData(...args);
    const patch = typeof ctrl.getExportSnapshot === 'function' ? ctrl.getExportSnapshot() : ctrl.getSnapshot();
    if (!ctrl.isActive() || !patch) return data;
    const merged = { ...data, ...patch };
    if ('engCur' in patch) merged.engCur = Math.min(merged.engMax, patch.engCur);
    if ('wpnCur' in patch) merged.wpnCur = Math.min(merged.wpnMax, patch.wpnCur);
    if ('shlCur' in patch) merged.shlCur = Math.min(merged.shlMax, patch.shlCur);
    return merged;
  };
  ui.syncMenuStates = function wrappedSyncMenuStates(...args) {
    ctrl.onEngineState(engine.state);
    return origSyncMenuStates(...args);
  };
  ui.openModal = function wrappedOpenModal(...args) {
    ctrl.disengage();
    return origOpenModal(...args);
  };

  const applyEasySize = (width) => {
    const minW = dock.classList.contains('expanded') ? 190 : 84;
    const wPx = Math.max(minW, Math.min(300, Math.round(width)));
    const wellBase = dock.classList.contains('expanded') ? 82 : Math.round(wPx * (82 / 104));
    const wellPx = Math.max(64, Math.min(156, wellBase));
    const fontPx = Math.max(12, Math.min(26, Math.round(wellPx * (15 / 82))));
    dock.style.width = `${wPx}px`;
    well.style.width = `${wellPx}px`;
    well.style.height = `${wellPx}px`;
    btn.style.fontSize = `${fontPx}px`;
  };

  const resetEasySize = () => {
    dock.style.width = '';
    well.style.width = '';
    well.style.height = '';
    btn.style.fontSize = '';
  };

  let positioning = false;
  const layoutEasyDock = (plan, ctx) => {
    if (positioning || !ui.windowEl) return;
    positioning = true;
    try {
      const vw = ctx?.vw || w.innerWidth || 1024;
      const vh = ctx?.vh || w.innerHeight || 768;
      const isPortraitTouch = Boolean(d.body?.classList?.contains('yaac-touch-portrait'));
      const isLandscapeTouch = Boolean(d.body?.classList?.contains('yaac-touch-landscape'));
      const isTouch = isPortraitTouch || isLandscapeTouch;
      const isExpanded = dock.classList.contains('expanded');

      const winRect = ui.windowEl.getBoundingClientRect();
      const scoreEl = typeof d.getElementById === 'function' ? d.getElementById('yaac-score-dock') : null;
      const barEl = isPortraitTouch && typeof d.querySelector === 'function' ? d.querySelector('.yaac-touch-bar') : null;
      const barTop = barEl ? barEl.getBoundingClientRect().top : vh - 190;
      const rightPad = isLandscapeTouch && typeof d.querySelector === 'function' ? d.querySelector('.yaac-touch-pad.right') : null;
      const padRect = rightPad ? rightPad.getBoundingClientRect() : null;

      const landscapeMinTop = isLandscapeTouch && scoreEl ? 106 : 8;
      const landscapeMaxBottom = isLandscapeTouch
        ? Math.round((padRect ? padRect.top : vh) - 6)
        : vh - 6;

      if (isExpanded) {
        let availH = Math.max(140, vh - 16);
        if (isPortraitTouch) {
          availH = Math.max(120, Math.round(barTop - winRect.bottom - 10));
        } else if (isLandscapeTouch) {
          availH = Math.max(100, landscapeMaxBottom - landscapeMinTop);
        }
        const overhead = isLandscapeTouch ? 106 : (isPortraitTouch ? 172 : 144);
        if (availH < overhead + 216) {
          settingsPanel.style.maxHeight = `${Math.max(40, availH - overhead)}px`;
          settingsPanel.style.overflowY = 'auto';
        } else {
          settingsPanel.style.maxHeight = '';
          settingsPanel.style.overflowY = '';
        }
      } else {
        settingsPanel.style.maxHeight = '';
        settingsPanel.style.overflowY = '';
      }

      const dockRect = dock.getBoundingClientRect();
      const dockW = Math.round(dockRect.width) || (isExpanded ? (isLandscapeTouch ? 162 : 208) : 104);
      const dockH = Math.round(dockRect.height) || (isExpanded ? 346 : 144);
      const wmState = wm?.getWindowState('easy');

      if (wmState?.userMoved) {
        const clamped = clampWindowRect(wmState.left, wmState.top, dockW, dockH, vw, vh, 4);
        wmState.left = clamped.left;
        wmState.top = clamped.top;
        dock.style.left = `${clamped.left}px`;
        dock.style.top = `${clamped.top}px`;
        return;
      }

      if (!isTouch && plan?.easy && !ui.maximized) {
        dock.style.left = `${plan.easy.left}px`;
        dock.style.top = `${plan.easy.top}px`;
        return;
      }

      let left;
      let top;

      if (isPortraitTouch) {
        const gapTop = Math.round(winRect.bottom);
        const scoreCollapsed = Boolean(scoreEl && scoreEl.classList?.contains('collapsed'));
        const scoreW = scoreCollapsed ? (Math.round(scoreEl.getBoundingClientRect?.().width) || 112) : 0;
        if (scoreEl && scoreCollapsed && !isExpanded) {
          const pairGap = 12;
          const pairStart = Math.max(6, Math.round((vw - (scoreW + pairGap + dockW)) / 2));
          left = pairStart + scoreW + pairGap;
        } else if (scoreEl && scoreCollapsed && isExpanded && dockW + 8 + scoreW <= vw - 12) {
          left = Math.max(6, Math.round((vw - (dockW + 8 + scoreW)) / 2));
        } else if (isExpanded && scoreEl) {
          left = Math.max(6, Math.round((vw - dockW - 120) / 2));
        } else {
          left = Math.round((vw - dockW) / 2);
        }
        top = Math.max(gapTop + 6, Math.min(Math.round(barTop - dockH - 6), gapTop + 10));
      } else if (isLandscapeTouch) {
        if (padRect) {
          left = Math.round(padRect.left + (padRect.width - dockW) / 2);
        } else {
          left = Math.round(winRect.right + 12);
        }
        left = Math.max(Math.round(winRect.right + 6), Math.min(vw - dockW - 6, left));
        top = Math.max(8, Math.round(landscapeMaxBottom - dockH));
      } else if (ui.maximized) {
        left = Math.round(vw - dockW - 8);
        top = Math.round(vh - dockH - 8);
      } else {
        const spaceRight = vw - winRect.right;
        const spaceBottom = vh - winRect.bottom;
        if (spaceRight >= dockW + 14) {
          left = Math.round(winRect.right + 14);
          top = Math.round(Math.max(8, Math.min(vh - dockH - 8, winRect.bottom - dockH)));
        } else if (spaceBottom >= dockH + 14) {
          left = Math.round(Math.max(8, Math.min(vw - dockW - 8, winRect.right - dockW)));
          top = Math.round(winRect.bottom + 10);
        } else {
          left = Math.round(vw - dockW - 10);
          top = Math.round(vh - dockH - 10);
        }
      }

      const clamped = clampWindowRect(left, top, dockW, dockH, vw, vh, 4);
      dock.style.left = `${clamped.left}px`;
      dock.style.top = `${clamped.top}px`;
    } finally {
      positioning = false;
    }
  };

  if (wm) {
    wm.registerWindow('easy', {
      el: dock,
      zEl: root,
      onLayout: layoutEasyDock,
    });
    wm.setupWindowInteractions({
      id: 'easy',
      el: dock,
      handleEl: header,
      onDoubleClick: resetEasySize,
    });
    wm.attachResizeHandle({
      id: 'easy',
      el: dock,
      gripEl: grip,
      axis: 'both',
      minWidth: 84,
      minHeight: 96,
      maxWidth: 300,
      maxHeight: 480,
      onResize({ width }) {
        applyEasySize(width);
        const st = wm.getWindowState('easy');
        if (st) {
          const rect = dock.getBoundingClientRect();
          st.userW = Math.round(rect.width) || width;
          st.userH = Math.round(rect.height) || 144;
        }
      },
    });
  }

  const positionDock = () => {
    if (wm) wm.relayout();
    else layoutEasyDock(null, {});
  };

  const onClick = (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    if (audio) audio.unlock();
    ctrl.toggle();
    if (typeof btn.blur === 'function') btn.blur();
  };
  const onConfigToggle = (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    const cur = ctrl.getSettings();
    const nextOpen = !cur.configOpen;
    const st = wm?.getWindowState('easy');
    if (st) {
      if (!st.userResized) {
        resetEasySize();
      } else {
        if (nextOpen && st.userW < 208) {
          st.userW = 208;
          dock.style.width = '208px';
        }
        st.userH = 0;
      }
    } else {
      resetEasySize();
    }
    ctrl.setSettings({ ...cur, configOpen: nextOpen });
    if (st?.userResized) {
      const rect = dock.getBoundingClientRect();
      st.userH = Math.round(rect.height) || st.userH;
    }
    positionDock();
    if (typeof configToggle.blur === 'function') configToggle.blur();
  };
  const onResetClick = (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    ctrl.resetSettings();
    if (typeof resetButton.blur === 'function') resetButton.blur();
  };
  const preventCtx = (e) => e.preventDefault();

  for (const def of EASY_MOD_DEFS) {
    const cb = modCheckboxes[def.key];
    const onChangeCb = () => {
      const cur = ctrl.getSettings();
      ctrl.setSettings({
        ...cur,
        mods: { ...cur.mods, [def.key]: Boolean(cb.checked) },
      }, { gpuWgslExplicit: false });
      if (typeof cb.blur === 'function') cb.blur();
    };
    cb.addEventListener('change', onChangeCb);
    checkboxCleanups.push(() => cb.removeEventListener('change', onChangeCb));
  }
  for (const def of EASY_HOLD_DEFS) {
    const cb = holdCheckboxes[def.action];
    const onChangeCb = () => {
      const cur = ctrl.getSettings();
      ctrl.setSettings({
        ...cur,
        hold: { ...cur.hold, [def.action]: Boolean(cb.checked) },
      }, { gpuWgslExplicit: false });
      if (typeof cb.blur === 'function') cb.blur();
    };
    cb.addEventListener('change', onChangeCb);
    checkboxCleanups.push(() => cb.removeEventListener('change', onChangeCb));
  }

  const onGpuCheckboxChange = () => {
    const cur = ctrl.getSettings();
    ctrl.setSettings({ ...cur, gpuWgsl: Boolean(gpuCheckbox.checked) }, { gpuWgslExplicit: true });
    if (typeof gpuCheckbox.blur === 'function') gpuCheckbox.blur();
  };
  const onGpuSyncCommit = () => {
    const clamped = sanitizeSyncTicks(gpuSyncInput.value);
    gpuSyncInput.value = String(clamped);
    const cur = ctrl.getSettings();
    ctrl.setSettings({ ...cur, gpuSyncTicks: clamped }, { gpuWgslExplicit: false });
    if (typeof gpuSyncInput.blur === 'function') gpuSyncInput.blur();
  };
  const onGpuSyncKeyDown = (e) => {
    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
    if (e && e.key === 'Enter') {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      onGpuSyncCommit();
    }
  };
  const onGpuSyncKeyUp = (e) => {
    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
  };
  const onGpuSpeedChange = () => {
    const clamped = sanitizeGpuSpeed(gpuSpeedSelect.value);
    gpuSpeedSelect.value = String(clamped);
    const cur = ctrl.getSettings();
    ctrl.setSettings({ ...cur, gpuSpeed: clamped }, { gpuWgslExplicit: false });
    if (typeof gpuSpeedSelect.blur === 'function') gpuSpeedSelect.blur();
  };
  gpuCheckbox.addEventListener('change', onGpuCheckboxChange);
  gpuSyncInput.addEventListener('change', onGpuSyncCommit);
  gpuSyncInput.addEventListener('keydown', onGpuSyncKeyDown);
  gpuSyncInput.addEventListener('keyup', onGpuSyncKeyUp);
  gpuSpeedSelect.addEventListener('change', onGpuSpeedChange);
  checkboxCleanups.push(
    () => gpuCheckbox.removeEventListener('change', onGpuCheckboxChange),
    () => gpuSyncInput.removeEventListener('change', onGpuSyncCommit),
    () => gpuSyncInput.removeEventListener('keydown', onGpuSyncKeyDown),
    () => gpuSyncInput.removeEventListener('keyup', onGpuSyncKeyUp),
    () => gpuSpeedSelect.removeEventListener('change', onGpuSpeedChange),
  );

  btn.addEventListener('click', onClick);
  btn.addEventListener('contextmenu', preventCtx);
  configToggle.addEventListener('click', onConfigToggle);
  resetButton.addEventListener('click', onResetClick);

  positionDock();

  return {
    id: 'easy-button',
    root,
    dock,
    header,
    grip,
    button: btn,
    configToggle,
    settingsPanel,
    modCheckboxes,
    holdCheckboxes,
    gpuCheckbox,
    gpuSyncInput,
    gpuSpeedSelect,
    gpuStatusEl,
    resetButton,
    controller: ctrl,
    positionDock,
    destroy() {
      modDestroyed = true;
      ctrl.destroy();
      if (ownedGpuEngine) {
        ownedGpuEngine.destroy();
        ownedGpuEngine = null;
      }
      engine.startNewGame = origStartNewGame;
      engine.loadSavedGame = origLoadSavedGame;
      engine.quitToTitle = origQuitToTitle;
      engine.exportSaveData = origExportSaveData;
      ui.syncMenuStates = origSyncMenuStates;
      ui.openModal = origOpenModal;
      btn.removeEventListener('click', onClick);
      btn.removeEventListener('contextmenu', preventCtx);
      configToggle.removeEventListener('click', onConfigToggle);
      resetButton.removeEventListener('click', onResetClick);
      for (const cleanup of checkboxCleanups) cleanup();
      if (wm) {
        wm.unregisterWindow('easy');
        wm.release();
      }
      root.remove();
      styleEl.remove();
    },
  };
}
