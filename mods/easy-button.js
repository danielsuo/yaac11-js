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

import { GameState } from '../src/constants.js';
import { acquireWindowManager, clampWindowRect } from './window-manager.js';

export const EASY_SETTINGS_STORAGE_KEY = 'yaac_easy_settings_v1';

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
    repulsorShield: true,
    invulnerable: false,
  }),
  hold: Object.freeze({
    fire: true,
    spinCCW: false,
    spinCW: true,
    thrust: false,
    shield: true,
    hyper: false,
  }),
  configOpen: false,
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

export function sanitizeEasySettings(raw) {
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

function readPersistedEasySettings(storage) {
  if (!storage || typeof storage.getItem !== 'function') {
    return sanitizeEasySettings(EASY_DEFAULT_SETTINGS);
  }
  try {
    const raw = storage.getItem(EASY_SETTINGS_STORAGE_KEY);
    if (!raw) return sanitizeEasySettings(EASY_DEFAULT_SETTINGS);
    return sanitizeEasySettings(JSON.parse(raw));
  } catch (_) {
    return sanitizeEasySettings(EASY_DEFAULT_SETTINGS);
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
  storage = null,
  settings,
  onChange,
  onHoldChange,
  onSettingsChange,
} = {}) {
  let active = false;
  let snapshot = null;
  let lastState = engine?.state;
  let currentSettings = settings ? sanitizeEasySettings(settings) : readPersistedEasySettings(storage);

  const origSetAction = typeof engine?.setAction === 'function' ? engine.setAction.bind(engine) : null;
  const origClearInput = typeof engine?.clearInput === 'function' ? engine.clearInput.bind(engine) : null;
  const origStepTick = typeof engine?.stepTick === 'function' ? engine.stepTick.bind(engine) : null;
  const origUpdateShip = typeof engine?._updateShip === 'function' ? engine._updateShip.bind(engine) : null;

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

  const setSettings = (next) => {
    const prevMods = currentSettings.mods;
    const prevHold = currentSettings.hold;
    currentSettings = sanitizeEasySettings(next);
    writePersistedEasySettings(storage, currentSettings);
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
    emitSettingsChange();
    return sanitizeEasySettings(currentSettings);
  };

  const resetSettings = () =>
    setSettings({
      ...EASY_DEFAULT_SETTINGS,
      configOpen: currentSettings.configOpen,
    });

  const engage = () => {
    if (!engine || engine.modalOpen || active) return false;
    syncManualFromEngine();
    snapshot = captureEasySnapshot(engine);
    applyEasySettings(engine, currentSettings);
    active = true;
    lastState = engine.state;
    engageVirtualInputs({ triggerEdge: true });
    syncUi();
    emitChange(true);
    return true;
  };

  const disengage = () => {
    if (!active) return false;
    const snap = snapshot;
    snapshot = null;
    active = false;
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
    if (!active) return false;
    if (RESET_STATES.has(nextState) || (transitioned && nextState === GameState.TITLE)) {
      return cancel();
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

  if (origUpdateShip) {
    engine._updateShip = function wrappedUpdateShip(...args) {
      const protect = active && currentSettings.mods.invulnerable && engine.state === GameState.PLAYING;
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

  if (origStepTick) {
    engine.stepTick = function wrappedStepTick(...args) {
      if (active && engine.state === GameState.PLAYING) {
        applyEasySettings(engine, currentSettings);
        engageVirtualInputs({ triggerEdge: true });
      }
      const res = origStepTick(...args);
      onEngineState(engine.state);
      if (active && engine.state === GameState.PLAYING) {
        applyEasySettings(engine, currentSettings);
        engageVirtualInputs({ triggerEdge: false });
      }
      return res;
    };
  }

  const destroy = () => {
    disengage();
    if (origSetAction) engine.setAction = origSetAction;
    if (origClearInput) engine.clearInput = origClearInput;
    if (origUpdateShip) engine._updateShip = origUpdateShip;
    if (origStepTick) engine.stepTick = origStepTick;
  };

  return {
    isActive: () => active,
    getSnapshot: () => (snapshot ? { ...snapshot } : null),
    getExportSnapshot: () => getScopedSnapshotPatch(snapshot, currentSettings.mods),
    getSettings: () => sanitizeEasySettings(currentSettings),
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

export function initEasyButtonMod({ engine, ui, audio, doc, win } = {}) {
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
  const led = d.createElement('span');
  led.className = 'yaac-easy-led';
  header.append(title, led);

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

  const settingsFoot = d.createElement('div');
  settingsFoot.className = 'yaac-easy-settings-foot';
  const resetButton = d.createElement('button');
  resetButton.id = 'yaac-easy-reset-btn';
  resetButton.type = 'button';
  resetButton.className = 'yaac-easy-reset';
  resetButton.textContent = 'Defaults';
  resetButton.title = 'Reset Easy Mode mods and Hold Keys to defaults';
  settingsFoot.appendChild(resetButton);

  settingsPanel.append(modsGroup, holdGroup, settingsFoot);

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
  };

  const ctrl = createEasyController({
    engine,
    ui,
    storage,
    onChange(engaged) {
      dock.classList.toggle('active', engaged);
      btn.classList.toggle('active', engaged);
      btn.setAttribute('aria-pressed', engaged ? 'true' : 'false');
      caption.textContent = engaged ? 'ENGAGED' : 'CLICK TO MAX';
    },
    onSettingsChange(next) {
      syncSettingsDom(next);
    },
  });

  syncSettingsDom(ctrl.getSettings());

  // Wrap game lifecycle & modal hooks cleanly so toggle state never leaks across resets/dialogs/saves.
  const origStartNewGame = engine.startNewGame.bind(engine);
  const origLoadSavedGame = engine.loadSavedGame.bind(engine);
  const origQuitToTitle = engine.quitToTitle.bind(engine);
  const origExportSaveData = engine.exportSaveData.bind(engine);
  const origSyncMenuStates = ui.syncMenuStates.bind(ui);
  const origOpenModal = ui.openModal.bind(ui);

  engine.startNewGame = function wrappedStartNewGame(...args) {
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
        const overhead = isLandscapeTouch ? 106 : 144;
        if (availH < overhead + 158) {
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
      const dockH = Math.round(dockRect.height) || (isExpanded ? 290 : 144);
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
        const gap = Math.max(0, barTop - gapTop);
        left = isExpanded && scoreEl
          ? Math.max(6, Math.round((vw - dockW - 120) / 2))
          : Math.round((vw - dockW) / 2);
        top = Math.round(gapTop + Math.max(6, (gap - dockH) * 0.5));
        top = Math.max(gapTop + 6, Math.min(Math.round(barTop - dockH - 6), top));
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
      maxHeight: 420,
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
      });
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
      });
      if (typeof cb.blur === 'function') cb.blur();
    };
    cb.addEventListener('change', onChangeCb);
    checkboxCleanups.push(() => cb.removeEventListener('change', onChangeCb));
  }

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
    resetButton,
    controller: ctrl,
    positionDock,
    destroy() {
      ctrl.destroy();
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
