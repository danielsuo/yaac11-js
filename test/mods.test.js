import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import { MOD_REGISTRY, isModsDisabled, areModsEnabled, initMods } from '../mods/index.js';
import { shouldEnableTouchControls } from '../mods/touch-controls.js';
import {
  EASY_ACTIONS,
  ALL_HOLD_ACTIONS,
  EASY_MAX_SETTINGS,
  EASY_DEFAULT_SETTINGS,
  EASY_MOD_DEFS,
  EASY_HOLD_DEFS,
  EASY_SETTINGS_STORAGE_KEY,
  sanitizeEasySettings,
  applyEasySettings,
  createEasyController,
  initEasyButtonMod,
} from '../mods/easy-button.js';
import {
  STOCK_MAX_SCORE,
  BEST_SCORE_STORAGE_KEY,
  SAVE_SLOTS_STORAGE_KEY,
  SAVE_PAYLOAD_FORMAT,
  SAVE_PAYLOAD_VERSION,
  formatUnboundedScore,
  formatCount,
  pickScoreFontSize,
  formatRunTime,
  computePacePtsPerMin,
  computeRocksPerSec,
  formatRatePerSec,
  formatFps,
  computeMarksmanship,
  computeWaveStartBaseline,
  ROCK_REMAINING_KILLS,
  computeRocksLeft,
  parseFullSavePayload,
  restoreFullSaveState,
  getWaveModifiers,
  createUnboundedScoreController,
  initUnboundedScoreMod,
} from '../mods/unbounded-score.js';
import {
  WM_MIN_Z,
  WM_MAX_Z,
  clampWindowRect,
  rectsOverlap,
  computeDesktopLayout,
  acquireWindowManager,
} from '../mods/window-manager.js';
import { GameState, BonusKind, AlienKind, wrapDir } from '../src/constants.js';
import { loadGraphicsAssets } from '../src/assets.js';
import { YaacEngine } from '../src/engine.js';
import { parseLaunchOptions } from '../src/main.js';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let cachedAssets = null;
async function getAssets() {
  if (!cachedAssets) {
    cachedAssets = await loadGraphicsAssets(async (rel) => {
      const buf = await readFile(path.join(ROOT_DIR, rel));
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    });
  }
  return cachedAssets;
}

test('mod registry honors ?nomods and ?mods=0 opt-out flags cleanly', () => {
  assert.equal(isModsDisabled(''), false);
  assert.equal(areModsEnabled(''), true);
  assert.equal(isModsDisabled('?nomods'), true);
  assert.equal(isModsDisabled('?nomods=1'), true);
  assert.equal(isModsDisabled('?nomods=0'), false);
  assert.equal(isModsDisabled('?mods=0'), true);
  assert.equal(isModsDisabled('?mods=false'), true);
  assert.equal(isModsDisabled('?touch=1'), false);

  let called = false;
  const res = initMods({ search: '?nomods' }, [() => { called = true; return { id: 'x' }; }]);
  assert.deepEqual(res, []);
  assert.equal(called, false);

  const active = initMods({ search: '' }, [() => ({ id: 'sample' })]);
  assert.equal(active.length, 1);
  assert.equal(active[0].id, 'sample');
});

test('touch controls stay invisible on desktop and auto-activate on mobile or ?touch=1', () => {
  // Stock desktop mouse/trackpad: strictly false (zero desktop DOM changes).
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 0, coarsePointer: false, finePointer: true }),
    false
  );
  // Desktop laptop with touchscreen + fine pointer: still false unless ?touch=1.
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 5, coarsePointer: false, finePointer: true }),
    false
  );
  // Mobile phone / tablet with coarse pointer: auto-enabled.
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 5, coarsePointer: true, finePointer: false }),
    true
  );
  // Touch-only device without fine pointer: auto-enabled.
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 2, coarsePointer: false, finePointer: false }),
    true
  );
  // Explicit URL overrides.
  assert.equal(
    shouldEnableTouchControls({ search: '?touch=1', maxTouchPoints: 0, coarsePointer: false, finePointer: true }),
    true
  );
  assert.equal(
    shouldEnableTouchControls({ search: '?touch=0', maxTouchPoints: 5, coarsePointer: true, finePointer: false }),
    false
  );
});

test('parseLaunchOptions keeps mods separate from instant transition helper', () => {
  assert.deepEqual(parseLaunchOptions(''), { mods: true, instant: false });
  assert.deepEqual(parseLaunchOptions('?nomods'), { mods: false, instant: false });
  assert.deepEqual(parseLaunchOptions('?nomods&instant=1'), { mods: false, instant: true });
  assert.equal(MOD_REGISTRY.length, 3);
});

test('easy-button controller snapshots, maxes all good stats (preserving friction), and restores cleanly on toggle', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();
  assert.equal(engine.state, GameState.PLAYING);

  // Customize partial upgrades + non-default friction to verify exact restoration.
  engine.engMax = 65;
  engine.wpnMax = 55;
  engine.shlMax = 70;
  engine.engCur = 42;
  engine.wpnCur = 31;
  engine.shlCur = 49;
  engine.engRate = 2;
  engine.wpnRate = 1;
  engine.shlRate = 2;
  engine.mainGuns = 2;
  engine.bultDist = 28;
  engine.bultSpeed = 9;
  engine.friction = 0.03;
  engine.autoBrake = false;
  engine.recoilOn = true;
  engine.sideGuns = true;
  engine.tailGun = false;
  engine.destructoShield = false;
  engine.repulsorShield = true;

  let hudSyncs = 0;
  const changeEvents = [];
  const ui = { syncHud: () => { hudSyncs++; } };
  const ctrl = createEasyController({
    engine,
    ui,
    settings: {
      mods: { ...EASY_DEFAULT_SETTINGS.mods, repulsorShield: true },
      hold: { ...EASY_DEFAULT_SETTINGS.hold, hyper: false },
    },
    onChange: (engaged) => changeEvents.push(engaged),
  });

  // Engage once (latches ON; redundant engage is a no-op).
  assert.equal(ctrl.engage(), true);
  assert.equal(ctrl.engage(), false);
  assert.equal(ctrl.isActive(), true);
  assert.equal(hudSyncs, 1);
  assert.deepEqual(changeEvents, [true]);

  for (const [key, val] of Object.entries(EASY_MAX_SETTINGS)) {
    assert.equal(engine[key], val, `expected maxed ${key} === ${val}`);
  }
  assert.equal(engine.friction, 0.03, 'friction must remain untouched while EASY is engaged');

  // Step gameplay ticks while latched ON WITHOUT manual fire/shield/spinCW:
  // EASY auto-engages shields (maxed bounce+destroy), maxed firing, and CW spin!
  engine.rocks.length = 0;
  engine.rocks.push({
    kind: 'rock',
    size: 64,
    x: 420,
    y: 220,
    ix: 420,
    iy: 220,
    vx: 0,
    vy: 0,
    width: 64,
    height: 64,
    radius: 28,
    mass: 28,
    hasFriction: false,
    frame: 1,
    spin: 1,
    dead: false,
  });
  const startDir = engine.ship.dir;
  engine.setAction('thrust', true);
  engine.stepTicks(5);
  assert.equal(engine.engCur, 100);
  assert.equal(engine.wpnCur, 100);
  assert.equal(engine.shlCur, 100);
  assert.equal(engine.ship.shieldOn, true, 'EASY must actively engage shield every frame');
  assert.equal(engine.ship.dir, wrapDir(startDir - 5), 'EASY must spin ship clockwise (CW) every frame');
  assert.ok(engine.bullets.length >= 6, 'EASY must fire triple + side + tail maxed volley automatically');

  // Toggle OFF restores exact saved snapshot and cleanly disengages EASY virtual inputs
  // without breaking concurrent manual thrust.
  assert.equal(ctrl.toggle(), false);
  assert.equal(ctrl.isActive(), false);
  assert.equal(hudSyncs, 2);
  assert.deepEqual(changeEvents, [true, false]);
  for (const action of EASY_ACTIONS) {
    assert.equal(engine.input[action].held, false, `EASY ${action} must disengage on toggle off`);
    assert.equal(engine.input[action].edge, false, `EASY ${action} edge must clear on toggle off`);
  }
  assert.equal(engine.input.thrust.held, true, 'concurrent manual thrust must remain active');
  engine.setAction('thrust', false);

  assert.equal(engine.engMax, 65);
  assert.equal(engine.wpnMax, 55);
  assert.equal(engine.shlMax, 70);
  assert.equal(engine.engCur, 42);
  assert.equal(engine.wpnCur, 31);
  assert.equal(engine.shlCur, 49);
  assert.equal(engine.engRate, 2);
  assert.equal(engine.wpnRate, 1);
  assert.equal(engine.shlRate, 2);
  assert.equal(engine.mainGuns, 2);
  assert.equal(engine.bultDist, 28);
  assert.equal(engine.bultSpeed, 9);
  assert.equal(engine.friction, 0.03);
  assert.equal(engine.autoBrake, false);
  assert.equal(engine.recoilOn, true);
  assert.equal(engine.sideGuns, true);
  assert.equal(engine.tailGun, false);
  assert.equal(engine.destructoShield, false);
  assert.equal(engine.repulsorShield, true);

  const dirAfterDisengage = engine.ship.dir;
  const bulletsAfterDisengage = engine.bullets.length;
  engine.stepTicks(2);
  assert.equal(engine.ship.shieldOn, false, 'shield must turn off after EASY disengage');
  assert.equal(engine.ship.dir, dirAfterDisengage, 'CW spin must stop after EASY disengage');
  assert.ok(engine.bullets.length <= bulletsAfterDisengage, 'firing must stop after EASY disengage');

  // Regression: wave advance, respawn, and pause/resume while latched MUST stay active and restore on toggle off.
  const preEngageEngCur = engine.engCur;
  assert.equal(ctrl.toggle(), true);
  assert.equal(engine.mainGuns, 3);
  for (const state of [
    GameState.NEXT_WAVE,
    GameState.PLAYING,
    GameState.RESPAWN,
    GameState.PLAYING,
    GameState.PAUSED,
    GameState.PLAYING,
  ]) {
    assert.equal(ctrl.onEngineState(state), false);
    assert.equal(ctrl.isActive(), true);
    assert.equal(engine.mainGuns, 3);
    assert.equal(engine.engMax, 100);
  }
  assert.equal(ctrl.disengage(), true);
  assert.equal(ctrl.disengage(), false);
  assert.equal(ctrl.isActive(), false);
  assert.equal(engine.mainGuns, 2);
  assert.equal(engine.engMax, 65);
  assert.equal(engine.engCur, preEngageEngCur);
  ctrl.destroy();
});

test('easy-button auto-shield bounces & destroys collisions, resists downgrade bonuses, and composes with manual input', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.4 });
  engine.startNewGame();
  engine.rocks.length = 0;
  engine.aliens.length = 0;
  engine.bullets.length = 0;

  // Move past respawn invulnerability window so shield collisions are active.
  engine.tick = engine.respawnEndTick + 20;

  const ctrl = createEasyController({
    engine,
    settings: {
      mods: { ...EASY_DEFAULT_SETTINGS.mods, repulsorShield: true },
      hold: { ...EASY_DEFAULT_SETTINGS.hold, hyper: false },
    },
  });

  // Place a 64-rock and an alien directly overlapping Sparky (250, 200).
  engine.rocks.push({
    kind: 'rock',
    size: 64,
    x: engine.ship.x,
    y: engine.ship.y,
    ix: engine.ship.ix,
    iy: engine.ship.iy,
    vx: 2,
    vy: 1,
    width: 64,
    height: 64,
    radius: 28,
    mass: 28,
    hasFriction: false,
    frame: 1,
    spin: 1,
    dead: false,
  });
  const alien = engine.spawnAlien(AlienKind.WIMPY, engine.ship.x, engine.ship.y, -2, 1);

  assert.equal(ctrl.engage(), true);
  engine.stepTicks(1);

  assert.equal(engine.ship.alive, true, 'maxed shield must protect Sparky from rock + alien collision');
  assert.equal(engine.shipDead, false);
  assert.equal(engine.ship.shieldOn, true);
  assert.equal(engine.shlCur, 100);
  assert.equal(engine.score, 25, 'Destructo Shield destroys overlapping 64-rock (+25)');
  assert.ok(engine.rocks.some((r) => r.size === 48), '64-rock splits into 48-children');
  assert.equal(alien.hp, 0, 'Destructo Shield destroys overlapping alien');
  assert.ok(alien.vx !== -2 || alien.vy !== 1, 'Repulsor Shield bounces colliding alien velocity');

  // Negative bonus pickups while EASY is latched cannot downgrade maxed stats.
  engine.applyBonusPickup(BonusKind.SHIELD, { extraShip: false, choice: 2 }); // Normal Shields
  engine.applyBonusPickup(BonusKind.SHIELD, { extraShip: false, choice: 5 }); // Normal Shield Rate
  engine.applyBonusPickup(BonusKind.WEAPON, { extraShip: false, choice: 1 }); // Single Fire
  engine.stepTicks(1);
  assert.equal(engine.destructoShield, true);
  assert.equal(engine.shlRate, 9);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.shlCur, 100);
  assert.equal(engine.wpnCur, 100);

  // Disengage EASY and verify clean stop.
  assert.equal(ctrl.disengage(), true);
  assert.equal(engine.destructoShield, false);
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);

  // Concurrent manual input composition:
  // 1) Manual fire held BEFORE EASY -> remains held after EASY disengage until manual release.
  engine.setAction('fire', true);
  assert.equal(ctrl.engage(), true);
  engine.stepTicks(1);
  assert.equal(engine.input.fire.held, true);
  assert.equal(engine.input.shield.held, true);
  assert.equal(engine.input.spinCW.held, true);
  assert.equal(ctrl.disengage(), true);
  assert.equal(engine.input.fire.held, true, 'pre-existing manual fire must remain held');
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.spinCW.held, false);
  engine.setAction('fire', false);
  assert.equal(engine.input.fire.held, false);

  // 2) Manual fire pressed & released WHILE EASY is latched -> EASY stays firing until disengage.
  assert.equal(ctrl.engage(), true);
  engine.setAction('fire', true);
  engine.setAction('fire', false);
  assert.equal(engine.input.fire.held, true, 'releasing manual fire during EASY keeps EASY firing');
  assert.equal(ctrl.disengage(), true);
  assert.equal(engine.input.fire.held, false, 'disengaging EASY stops fire cleanly');

  // 3) RESPAWN clears engine input, and EASY re-engages immediately on next PLAYING tick.
  engine._setState(GameState.RESPAWN);
  assert.equal(ctrl.engage(), true);
  engine.stepTicks(1); // runs RESPAWN -> clearInput() -> PLAYING -> re-engages EASY
  assert.equal(engine.state, GameState.PLAYING);
  assert.equal(engine.input.shield.held, true);
  assert.equal(engine.input.fire.held, true);
  assert.equal(engine.input.spinCW.held, true);
  assert.equal(ctrl.disengage(), true);
  ctrl.destroy();
});

test('easy-button DOM mod toggles on click/tap, blurs focus, ignores release/blur, resets on new game/modal, and honors ?nomods', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();

  // Minimal DOM/window shim for testing initEasyButtonMod + lifecycle hooks in Node.
  const makeEl = (tag) => {
    const listeners = new Map();
    const classes = new Set();
    const attrs = new Map();
    const node = {
      tagName: tag.toUpperCase(),
      id: '',
      type: '',
      title: '',
      textContent: '',
      blurCount: 0,
      style: {},
      dataset: {},
      children: [],
      classList: {
        toggle(cls, force) {
          if (force === undefined) {
            if (classes.has(cls)) { classes.delete(cls); return false; }
            classes.add(cls); return true;
          }
          if (force) classes.add(cls);
          else classes.delete(cls);
          return force;
        },
        contains: (cls) => classes.has(cls),
      },
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k); },
      append(...items) { node.children.push(...items); },
      appendChild(item) { node.children.push(item); return item; },
      remove() {},
      blur() { node.blurCount++; },
      getBoundingClientRect: () => ({ left: 200, top: 145, right: 824, bottom: 623, width: 104, height: 120 }),
      addEventListener(ev, fn) {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      removeEventListener(ev, fn) {
        const list = listeners.get(ev);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      dispatch(ev, payload = {}) {
        for (const fn of [...(listeners.get(ev) || [])]) {
          fn({ preventDefault() {}, ...payload });
        }
      },
    };
    Object.defineProperty(node, 'className', {
      get: () => [...classes].join(' '),
      set: (v) => {
        classes.clear();
        for (const c of String(v).split(/\s+/).filter(Boolean)) classes.add(c);
      },
    });
    return node;
  };

  const winListeners = new Map();
  const docListeners = new Map();
  const head = makeEl('head');
  const body = makeEl('body');
  const desktop = makeEl('div');
  const windowEl = makeEl('div');
  const doc = {
    head,
    body,
    hidden: false,
    createElement: makeEl,
    querySelector: () => null,
    addEventListener(ev, fn) {
      if (!docListeners.has(ev)) docListeners.set(ev, []);
      docListeners.get(ev).push(fn);
    },
    removeEventListener(ev, fn) {
      const list = docListeners.get(ev);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    },
  };
  const win = {
    innerWidth: 1024,
    innerHeight: 768,
    addEventListener(ev, fn) {
      if (!winListeners.has(ev)) winListeners.set(ev, []);
      winListeners.get(ev).push(fn);
    },
    removeEventListener(ev, fn) {
      const list = winListeners.get(ev);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    },
  };
  const ui = {
    desktop,
    windowEl,
    playfieldW: 500,
    maximized: false,
    fitToViewport() {},
    syncHud() {},
    syncMenuStates() {},
    openModal() {},
  };

  // Disabled under ?nomods.
  assert.deepEqual(initMods({ engine, ui, search: '?nomods', doc, win }, [initEasyButtonMod]), []);

  // Enabled by default.
  const [mod] = initMods({ engine, ui, search: '', doc, win }, [initEasyButtonMod]);
  assert.equal(mod.id, 'easy-button');
  const captionEl = mod.dock.children[2];
  assert.equal(captionEl.textContent, 'CLICK TO MAX');
  assert.equal(mod.button.getAttribute('aria-pressed'), 'false');

  // 1) First click engages & latches ON, blurs button focus, and pointerup/blur/visibilitychange do NOT disengage!
  mod.button.dispatch('click');
  assert.equal(mod.controller.isActive(), true);
  assert.equal(mod.button.blurCount, 1, 'click must blur button so Spacebar never re-toggles it');
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.input.shield.held, true);
  assert.equal(engine.input.fire.held, true);
  assert.equal(engine.input.spinCW.held, true);
  assert.equal(engine.input.hyper.held, true);
  assert.equal(mod.button.getAttribute('aria-pressed'), 'true');
  assert.equal(mod.button.classList.contains('active'), true);
  assert.equal(mod.dock.classList.contains('active'), true);
  assert.equal(captionEl.textContent, 'ENGAGED');

  // Pointer/touch release and window blur/tab hide leave toggle latched ON.
  mod.button.dispatch('pointerup', { pointerId: 7 });
  mod.button.dispatch('touchend');
  for (const fn of winListeners.get('blur') || []) fn();
  doc.hidden = true;
  for (const fn of docListeners.get('visibilitychange') || []) fn();
  doc.hidden = false;
  assert.equal(mod.controller.isActive(), true);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.input.fire.held, true);

  // 2) Second click disengages cleanly & restores snapshot.
  mod.button.dispatch('click');
  assert.equal(mod.controller.isActive(), false);
  assert.equal(mod.button.blurCount, 2);
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);
  assert.equal(engine.input.hyper.held, false);
  assert.equal(mod.button.getAttribute('aria-pressed'), 'false');
  assert.equal(mod.button.classList.contains('active'), false);
  assert.equal(mod.dock.classList.contains('active'), false);
  assert.equal(captionEl.textContent, 'CLICK TO MAX');

  // 3) Toggle ON with customized prior state, startNewGame while active -> stale snapshot dropped, fresh defaults kept!
  engine.mainGuns = 2;
  engine.engMax = 75;
  mod.button.dispatch('click');
  assert.equal(engine.mainGuns, 3);
  engine.startNewGame();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.engMax, 50);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);
  assert.equal(captionEl.textContent, 'CLICK TO MAX');

  // Toggling ON then OFF in the new game restores the fresh Wave 1 defaults (1/50), NOT stale 2/75.
  mod.button.dispatch('click');
  assert.equal(engine.mainGuns, 3);
  mod.button.dispatch('click');
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.engMax, 50);

  // 4) openModal disengages and restores cleanly.
  mod.button.dispatch('click');
  assert.equal(engine.input.shield.held, true);
  ui.openModal();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);
  assert.equal(captionEl.textContent, 'CLICK TO MAX');

  // 5) Quick-save (exportSaveData) while EASY is latched persists pre-toggle snapshot, not maxed EASY stats.
  engine.engMax = 60;
  engine.mainGuns = 2;
  engine.sideGuns = true;
  engine.tailGun = false;
  mod.button.dispatch('click');
  assert.equal(engine.engMax, 100);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.tailGun, true);
  const exported = engine.exportSaveData();
  assert.equal(exported.engMax, 60);
  assert.equal(exported.mainGuns, 2);
  assert.equal(exported.sideGuns, true);
  assert.equal(exported.tailGun, false);
  mod.button.dispatch('click');
  assert.equal(engine.engMax, 60);
  assert.equal(engine.mainGuns, 2);

  mod.destroy();
});

test('unbounded-score controller tracks exact BigInt score past 9,999,999 without altering stock cap & handles lifecycle', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();

  assert.equal(STOCK_MAX_SCORE, 9999999n);
  assert.equal(formatUnboundedScore(0n), '0');
  assert.equal(formatUnboundedScore(12345675n), '12,345,675');
  assert.equal(formatUnboundedScore(1234567890123n), '1,234,567,890,123');
  assert.equal(pickScoreFontSize('0'), '15px');
  assert.equal(pickScoreFontSize('12,345,675'), '13px');
  assert.equal(pickScoreFontSize('1,234,567,890'), '11px');
  assert.equal(pickScoreFontSize('123,456,789,012'), '9.5px');

  const events = [];
  const ctrl = createUnboundedScoreController({
    engine,
    onChange: (val, overCap) => events.push({ val, overCap }),
  });

  assert.equal(ctrl.getScore(), 0n);
  assert.equal(ctrl.isOverCap(), false);

  // Add past 9,999,999: stock engine.score clamps to 9,999,999 while mod keeps exact BigInt total.
  engine.addScore(9999900);
  assert.equal(engine.score, 9999900);
  assert.equal(ctrl.getScore(), 9999900n);
  assert.equal(ctrl.isOverCap(), false);

  engine.addScore(2000);
  assert.equal(engine.score, 9999999);
  assert.equal(ctrl.getScore(), 10001900n);
  assert.equal(ctrl.isOverCap(), true);
  assert.equal(ctrl.getFormattedScore(), '10,001,900');

  // Keep climbing far beyond 32-bit / 9,999,999!
  engine.addScore(2500000000);
  assert.equal(engine.score, 9999999);
  assert.equal(ctrl.getScore(), 2510001900n);
  assert.equal(ctrl.getFormattedScore(), '2,510,001,900');

  // Direct setScore syncs both stock and unbounded score.
  engine.setScore(42000);
  assert.equal(engine.score, 42000);
  assert.equal(ctrl.getScore(), 42000n);
  assert.equal(ctrl.isOverCap(), false);

  // loadSavedGame syncs from saveData.score.
  const save = { ...engine.exportSaveData(), score: 123456 };
  engine.loadSavedGame(save, 'slot1');
  assert.equal(engine.score, 123456);
  assert.equal(ctrl.getScore(), 123456n);

  // quitToTitle resets uncapped score cleanly to 0n.
  assert.equal(engine.quitToTitle(), true);
  assert.equal(ctrl.getScore(), 0n);

  // startNewGame resets uncapped score to 0n.
  engine.startNewGame();
  engine.addScore(10000500);
  assert.equal(ctrl.getScore(), 10000500n);
  engine.startNewGame();
  assert.equal(ctrl.getScore(), 0n);
  assert.equal(engine.score, 0);

  // destroy restores original engine methods cleanly.
  ctrl.destroy();
  const prevLen = events.length;
  engine.addScore(500);
  assert.equal(events.length, prevLen);
  assert.equal(engine.score, 500);
});

function makeFakeScoreDom({
  winWidth = 1024,
  winHeight = 768,
  windowRect = { left: 200, top: 145, right: 824, bottom: 623, width: 624, height: 478 },
  dockRect = { width: 104, height: 64 },
  touchBarRect = null,
} = {}) {
  const makeEl = (tag) => {
    const classes = new Set();
    const attrs = new Map();
    const listeners = new Map();
    let blurred = 0;
    const node = {
      tagName: tag.toUpperCase(),
      id: '',
      title: '',
      textContent: '',
      style: {},
      children: [],
      classList: {
        toggle(cls, force) {
          if (force === undefined) {
            if (classes.has(cls)) { classes.delete(cls); return false; }
            classes.add(cls); return true;
          }
          if (force) classes.add(cls);
          else classes.delete(cls);
          return force;
        },
        contains: (cls) => classes.has(cls),
      },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, new Set());
        listeners.get(type).add(fn);
      },
      removeEventListener(type, fn) {
        listeners.get(type)?.delete(fn);
      },
      dispatch(type, extra = {}) {
        const evt = { type, target: node, preventDefault() {}, stopPropagation() {}, ...extra };
        for (const fn of listeners.get(type) || []) {
          fn(evt);
        }
        return evt;
      },
      blur() { blurred++; },
      get blurCount() { return blurred; },
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k); },
      append(...items) { node.children.push(...items); },
      appendChild(item) { node.children.push(item); return item; },
      remove() {},
      getBoundingClientRect: () => ({ left: 0, top: 0, right: dockRect.width, bottom: dockRect.height, ...dockRect }),
    };
    Object.defineProperty(node, 'className', {
      get: () => [...classes].join(' '),
      set: (v) => {
        classes.clear();
        for (const c of String(v).split(/\s+/).filter(Boolean)) classes.add(c);
      },
    });
    return node;
  };

  const windowEl = makeEl('div');
  windowEl.getBoundingClientRect = () => windowRect;

  const doc = {
    head: makeEl('head'),
    body: makeEl('body'),
    createElement: makeEl,
    getElementById: () => null,
    querySelector: (sel) => (sel === '.yaac-touch-bar' && touchBarRect ? { getBoundingClientRect: () => touchBarRect } : null),
  };
  const win = {
    innerWidth: winWidth,
    innerHeight: winHeight,
    addEventListener() {},
    removeEventListener() {},
  };
  return { doc, win, ui: { windowEl } };
}

test('unbounded-score DOM mod renders outside #yaac-window, updates on score > 9,999,999, and honors ?nomods', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();

  const { doc, win, ui } = makeFakeScoreDom();

  assert.deepEqual(initMods({ engine, ui, search: '?nomods', doc, win }, [initUnboundedScoreMod]), []);

  const [mod] = initMods({ engine, ui, search: '', doc, win }, [initUnboundedScoreMod]);
  assert.equal(mod.id, 'unbounded-score');
  assert.equal(mod.readout.textContent, '0');
  assert.equal(mod.dock.classList.contains('uncapped'), false);
  assert.equal(mod.dock.children[2].textContent, 'UNBOUNDED');

  engine.addScore(12345675);
  assert.equal(engine.score, 9999999);
  assert.equal(mod.readout.textContent, '12,345,675');
  assert.equal(mod.readout.style.fontSize, '13px');
  assert.equal(mod.dock.classList.contains('uncapped'), true);
  assert.equal(mod.dock.children[2].textContent, 'OVER 9.99M!');

  engine.startNewGame();
  assert.equal(mod.readout.textContent, '0');
  assert.equal(mod.dock.classList.contains('uncapped'), false);

  mod.destroy();
});

test('SCORE+ live stats dashboard tracks rocks, aliens, marksmanship, shield rams, bonuses, waves, hyperspace, ship loss, and Best Score persistence', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const backingStore = new Map();
  const fakeStorage = {
    getItem: (k) => (backingStore.has(k) ? backingStore.get(k) : null),
    setItem: (k, v) => { backingStore.set(k, String(v)); },
  };

  assert.equal(formatRunTime(0), '00:00');
  assert.equal(formatRunTime(1100), '01:00'); // 1100 * 55ms = 60,500ms -> 01:00
  assert.equal(computePacePtsPerMin(1000n, 1000), 1090n); // 1000 * 60000 / 55000 = 1090
  assert.equal(computeRocksPerSec(0, 0), 0);
  assert.equal(computeRocksPerSec(0, 100), 0);
  assert.ok(Math.abs(computeRocksPerSec(110, 1000) - 2) < 1e-9); // 110 / 55s = 2.0/s
  assert.equal(formatRatePerSec(0), '0.0');
  assert.equal(formatRatePerSec(103.74), '103.7');
  assert.equal(formatRatePerSec(1234.56), '1,234.6');
  assert.equal(computeMarksmanship(0, 0), 0);
  assert.equal(computeMarksmanship(7, 3), 42);

  engine.startNewGame();
  const ctrl = createUnboundedScoreController({ engine, storage: fakeStorage });

  // 1. Enemy bullet rock split (awardScore=false) MUST NOT count as player rock kill.
  const enemyRock = engine.rocks[0];
  engine._destroyRock(enemyRock, false, null);
  assert.equal(ctrl.getStats().rocks.total, 0);

  // 2. Player bullet kills across all 4 rock sizes (64 -> 48 -> 32 -> 24) + Destructo Shield ram kill.
  engine.rocks = [];
  const r64 = engine.spawnRock(64, 100, 100, 0, 0);
  const fakeBullet = { alive: true };
  engine._destroyRock(r64, true, fakeBullet); // +1 64x64 (bullet)
  assert.equal(ctrl.getStats().rocks[64], 1);
  assert.equal(ctrl.getStats().combat.bulletKills, 1);

  const r48 = engine.rocks.find((r) => r.size === 48);
  engine._destroyRock(r48, true, null); // +1 48x48 (Destructo Shield ram)
  assert.equal(ctrl.getStats().rocks[48], 1);
  assert.equal(ctrl.getStats().combat.shieldRamKills, 1);

  const r32 = engine.rocks.find((r) => r.size === 32);
  engine._destroyRock(r32, true, fakeBullet); // +1 32x32 (bullet)
  const r24 = engine.rocks.find((r) => r.size === 24);
  engine._destroyRock(r24, true, fakeBullet); // +1 24x24 (bullet)

  let st = ctrl.getStats();
  assert.equal(st.rocks.total, 4);
  assert.equal(st.rocks[64], 1);
  assert.equal(st.rocks[48], 1);
  assert.equal(st.rocks[32], 1);
  assert.equal(st.rocks[24], 1);
  assert.equal(st.combat.bulletKills, 3);
  assert.equal(st.combat.shieldRamKills, 1);

  // 3. Player bullets fired, hits, marksmanship %, and alien kills (Wimpy bullet, Miner ram, Hefty bullet).
  engine.startNewGame();
  engine.rocks = [];
  engine.fireballs = [];
  engine.aliens = [];
  engine.tick = engine.respawnEndTick + 10;

  // Wimpy at (200, 200) -> sprite center is (216, 184).
  const aWimpy = engine.spawnAlien(AlienKind.WIMPY, 200, 200, 0, 0);
  aWimpy.hp = 1;
  engine._spawnPlayerBullet(216, 184, 0, 0); // 1 fired (hit)
  engine._spawnPlayerBullet(50, 50, 0, 0);   // 2 fired (miss)
  engine._updateBullets();
  engine._updateAliens();

  // Miner killed by Destructo Shield ram (same center as ship):
  const aMiner = engine.spawnAlien(AlienKind.MINER, engine.ship.x, engine.ship.y, 0, 0);
  aMiner.hp = 1;
  engine.shlCur = 100;
  engine.destructoShield = true;
  engine.input.shield.held = true;
  engine._updateShip();
  engine._updateAliens();
  engine.input.shield.held = false;

  // Hefty killed by bullet at (420, 260) -> center (436, 244):
  const aHefty = engine.spawnAlien(AlienKind.HEFTY, 420, 260, 0, 0);
  aHefty.hp = 1;
  engine._spawnPlayerBullet(436, 244, 0, 0); // 3 fired (hit)
  engine._updateBullets();
  engine._updateAliens();

  st = ctrl.getStats();
  assert.equal(st.aliens.total, 3);
  assert.equal(st.aliens.wimpy, 1);
  assert.equal(st.aliens.miner, 1);
  assert.equal(st.aliens.hefty, 1);
  assert.equal(st.combat.bulletsFired, 3);
  assert.equal(st.combat.bulletsHit, 2);
  assert.equal(st.combat.marksmanship, 66); // trunc(200/3)
  assert.equal(st.combat.bulletKills, 2);
  assert.equal(st.combat.shieldRamKills, 1);

  // 4. Bonuses (Engine, Weapon, Shield, Extra Ship), Hyperspace, Ship loss, Wave clear & Modifiers.
  engine.applyBonusPickup(BonusKind.ENGINE, { extraShip: false, choice: 1 }); // Engine
  engine.applyBonusPickup(BonusKind.WEAPON, { extraShip: false, choice: 1 }); // Weapon
  engine.applyBonusPickup(BonusKind.SHIELD, { extraShip: false, choice: 1 }); // Shield
  engine.applyBonusPickup(BonusKind.SHIELD, { extraShip: true });             // Extra Ship!
  st = ctrl.getStats();
  assert.equal(st.bonuses.total, 4);
  assert.equal(st.bonuses.engine, 1);
  assert.equal(st.bonuses.weapon, 1);
  assert.equal(st.bonuses.shield, 2);
  assert.equal(st.bonuses.extraShip, 1);

  // Hyperspace jump:
  engine.engCur = 100;
  engine.input.hyper.edge = true;
  engine.stepTick();
  assert.equal(ctrl.getStats().hyperspaceJumps, 1);

  // Ship loss:
  engine.ship.hp = 0;
  engine._updateShip();
  assert.equal(ctrl.getStats().shipsLost, 1);

  // Clear wave -> wave increments 1 -> 2, wavesCleared = 1; check wave 3 modifier FAST ROCKS.
  engine.shipDead = false;
  engine.gameOverPending = false;
  engine.rocks = [];
  engine.fireballs = [];
  engine.wave = 2; // next clear sets wave = 3 (FAST ROCKS)
  engine.stepTick(); // enters NEXT_WAVE -> wavesCleared = 1
  assert.equal(ctrl.getStats().wavesCleared, 1);
  engine.stepTick(); // initializes wave 3
  assert.equal(ctrl.getStats().wave, 3);
  assert.deepEqual(getWaveModifiers(engine), ['FAST ROCKS']);
  assert.ok(ctrl.getStats().peakRocks >= engine.rocks.length);
  assert.ok(ctrl.getStats().playTicks >= 2);

  // 5. Best Score persists in localStorage across startNewGame while run stats reset to zero.
  engine.addScore(12000000);
  assert.equal(ctrl.getBestScore() >= 12000000n, true);
  assert.equal(backingStore.get(BEST_SCORE_STORAGE_KEY), ctrl.getBestScore().toString());

  engine.startNewGame();
  const afterReset = ctrl.getStats();
  assert.equal(afterReset.score, 0n);
  assert.equal(afterReset.bestScore >= 12000000n, true);
  assert.equal(afterReset.rocks.total, 0);
  assert.equal(afterReset.aliens.total, 0);
  assert.equal(afterReset.combat.bulletsFired, 0);
  assert.equal(afterReset.bonuses.total, 0);
  assert.equal(afterReset.wavesCleared, 0);
  assert.equal(afterReset.shipsLost, 0);
  assert.equal(afterReset.hyperspaceJumps, 0);

  // Fresh controller on same localStorage remembers persisted Best Score.
  ctrl.destroy();
  const ctrl2 = createUnboundedScoreController({ engine, storage: fakeStorage });
  assert.equal(ctrl2.getBestScore() >= 12000000n, true);
  ctrl2.destroy();
});

test('SCORE+ DOM dashboard toggles collapse via button or header, anchors portrait expanded below #game-window, and isolates fade-out peakRocks + sanitized load', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();

  const { doc, win, ui } = makeFakeScoreDom({
    winWidth: 1280,
    winHeight: 800,
    windowRect: { left: 260, top: 145, right: 900, bottom: 623, width: 640, height: 478 },
    dockRect: { width: 184, height: 320 },
  });

  const mod = initUnboundedScoreMod({ engine, ui, doc, win, storage: null });
  // Desktop starts expanded.
  assert.equal(mod.isCollapsed(), false);
  assert.equal(mod.toggleBtn.textContent, '−');

  // Toggle collapses via button and blurs focus (Spacebar safety).
  mod.toggleBtn.dispatch('click');
  assert.equal(mod.isCollapsed(), true);
  assert.equal(mod.toggleBtn.textContent, '+');
  assert.equal(mod.toggleBtn.blurCount, 1);

  // Clicking the header also expands/collapses cleanly.
  mod.header.dispatch('click');
  assert.equal(mod.isCollapsed(), false);
  assert.equal(mod.toggleBtn.textContent, '−');

  mod.destroy();

  // Touch portrait defaults collapsed and anchors expanded below #game-window when space allows.
  const port = makeFakeScoreDom({
    winWidth: 390,
    winHeight: 844,
    windowRect: { left: 5, top: 48, right: 385, bottom: 339, width: 380, height: 291 },
    dockRect: { width: 336, height: 215 },
    touchBarRect: { left: 105, top: 656, right: 285, bottom: 690, width: 180, height: 34 },
  });
  port.doc.body.classList.toggle('yaac-touch-portrait', true);
  const touchMod = initUnboundedScoreMod({ engine, ui: port.ui, doc: port.doc, win: port.win, storage: null });
  assert.equal(touchMod.isCollapsed(), true);
  assert.equal(touchMod.toggleBtn.textContent, '+');
  touchMod.header.dispatch('click');
  assert.equal(touchMod.isCollapsed(), false);
  assert.equal(touchMod.dock.style.top, '345px');
  touchMod.destroy();

  // Non-instant fade-out must not leak old rocks into peakRocks, and loadSavedGame uses sanitized score.
  const fadeEngine = new YaacEngine(assets, { instantTransitions: false });
  const fadeCtrl = createUnboundedScoreController({ engine: fadeEngine, storage: null });
  fadeEngine.fadeLevel = 64;
  fadeEngine.rocks = Array.from({ length: 12 }, () => ({ dead: false }));
  fadeEngine.state = GameState.PLAYING;
  fadeEngine.startNewGame();
  assert.equal(fadeEngine.state, GameState.START_NEW_FADE_OUT);
  fadeEngine.stepTick();
  assert.equal(fadeEngine.state, GameState.START_NEW_FADE_OUT);
  assert.equal(fadeCtrl.getStats().peakRocks, 0);

  const rawSave = { ...fadeEngine.exportSaveData(), score: -500 };
  fadeEngine.loadSavedGame(rawSave, 'slot1');
  assert.equal(fadeCtrl.getScore(), 0n);
  fadeCtrl.destroy();
});

test('SCORE+ Start at Wave N matches wave rock-split math & initializes exact wave state across instant and fade transitions', async () => {
  const assets = await getAssets();

  // Verify closed-form computeWaveStartBaseline against iterative wave-by-wave simulation for waves 1..15.
  let simScore = 0n;
  const simRocks = { total: 0, 64: 0, 48: 0, 32: 0, 24: 0 };
  for (let w = 1; w <= 15; w++) {
    const base = computeWaveStartBaseline(w);
    assert.equal(base.wave, w);
    assert.equal(base.wavesCleared, w - 1);
    assert.equal(base.score, simScore);
    assert.deepEqual(base.rocks, simRocks);

    const count = Math.trunc(w / 2) + 3;
    if (w % 4 === 0) {
      const baby = count * 5;
      simRocks[24] += baby;
      simRocks.total += baby;
      simScore += BigInt(baby * 250);
    } else {
      simRocks[64] += count;
      simRocks[48] += count;
      simRocks[32] += 2 * count;
      simRocks[24] += 6 * count;
      simRocks.total += 10 * count;
      simScore += BigInt(1900 * count);
    }
  }

  // O(1) BigInt baseline remains exact at high waves (e.g., wave 5000).
  const wave5k = computeWaveStartBaseline(5000);
  assert.equal(wave5k.score > 10000000000n, true);
  assert.equal(wave5k.wavesCleared, 4999);

  // Instant-transition wave start (Wave 12 = BABY ROCKS + FAST ROCKS) must NOT inflate Best Score or Pace!
  const backing = new Map([[BEST_SCORE_STORAGE_KEY, '2500']]);
  const storage = {
    getItem: (k) => (backing.has(k) ? backing.get(k) : null),
    setItem: (k, v) => { backing.set(k, String(v)); },
  };
  const engine = new YaacEngine(assets, { instantTransitions: true });
  let hudSyncs = 0;
  const ui = { syncHud() { hudSyncs++; } };
  const ctrl = createUnboundedScoreController({ engine, ui, storage });
  ctrl.startAtWave(12);
  assert.equal(engine.wave, 12);
  assert.equal(engine.fastRocks, true);
  assert.equal(engine.babyRocks, true);
  assert.equal(engine.rocks.length, (Math.trunc(12 / 2) + 3) * 5); // 45 baby rocks
  const w12Base = computeWaveStartBaseline(12);
  assert.equal(ctrl.getScore(), w12Base.score);
  assert.equal(engine.score, Number(w12Base.score));
  assert.equal(ctrl.getStats().wavesCleared, 11);
  assert.equal(ctrl.getStats().peakRocks, 45);
  assert.equal(ctrl.getStats().startBaselineScore, w12Base.score);
  assert.equal(ctrl.getStats().startBaselineRocks, w12Base.rocks.total);
  assert.equal(ctrl.getBestScore(), 2500n, 'unearned wave-start baseline must not overwrite Best Score');
  assert.equal(backing.get(BEST_SCORE_STORAGE_KEY), '2500');
  assert.equal(ctrl.getStats().pacePtsPerMin, 0n, 'unearned baseline must not spike Pace at t=0');
  assert.equal(ctrl.getStats().rocksPerSec, 0, 'unearned baseline must not spike Rocks/s at t=0');

  // Earning 3000 real points and 1 real rock kill (+250 BABY ROCKS) in Wave 12 advances Pts/m & Rocks/s from earned deltas only!
  engine.stepTick();
  engine.addScore(3000);
  engine._destroyRock(engine.rocks[0], true, { alive: true });
  assert.equal(ctrl.getStats().pacePtsPerMin > 0n, true);
  assert.equal(ctrl.getStats().earnedRocks, 1);
  assert.ok(Math.abs(ctrl.getStats().rocksPerSec - (1000 / 55)) < 1e-6);
  assert.equal(ctrl.getBestScore(), 3250n);
  assert.ok(hudSyncs >= 1);

  // Direct native engine.startNewGame() clears any pendingStartWave on fade-out.
  const fadeEngine = new YaacEngine(assets, { instantTransitions: false });
  const fadeCtrl = createUnboundedScoreController({ engine: fadeEngine, storage: null });
  fadeEngine.fadeLevel = 16;
  fadeCtrl.startAtWave(5);
  assert.equal(fadeEngine.state, GameState.START_NEW_FADE_OUT);
  fadeEngine.startNewGame(); // direct native reset cancels pending Wave 5!
  for (let i = 0; i < 32 && fadeEngine.state !== GameState.PLAYING; i++) {
    fadeEngine.stepTick();
  }
  assert.equal(fadeEngine.wave, 1);

  // Non-instant transition wave start (Wave 5 = JUST MINERS) resolves cleanly after fade-out.
  fadeEngine.fadeLevel = 16;
  fadeCtrl.startAtWave(5);
  assert.equal(fadeEngine.state, GameState.START_NEW_FADE_OUT);
  for (let i = 0; i < 32 && fadeEngine.state !== GameState.PLAYING; i++) {
    fadeEngine.stepTick();
  }
  assert.equal(fadeEngine.state, GameState.PLAYING);
  assert.equal(fadeEngine.wave, 5);
  assert.equal(fadeEngine.justMiners, true);
  assert.equal(fadeEngine.rocks.length, Math.trunc(5 / 2) + 3);
  assert.equal(fadeCtrl.getScore(), computeWaveStartBaseline(5).score);
  assert.equal(fadeCtrl.getBestScore(), 0n);

  ctrl.destroy();
  fadeCtrl.destroy();
});

test('SCORE+ full-state save/load slots & JSON export/import preserve exact entities, >9.99M BigInt score, and telemetry', async () => {
  const assets = await getAssets();
  const backing = new Map();
  const storage = {
    getItem: (k) => (backing.has(k) ? backing.get(k) : null),
    setItem: (k, v) => { backing.set(k, String(v)); },
  };

  const engine = new YaacEngine(assets, { instantTransitions: true });
  const ctrl = createUnboundedScoreController({ engine, storage });

  // Saving on TITLE is cleanly refused.
  assert.equal(ctrl.saveSlot(0).ok, false);
  assert.equal(ctrl.loadSlot(0).ok, false);

  engine.startNewGame();
  engine.wave = 11;
  engine.bonusORama = true;
  engine.ships = 4;
  engine.mainGuns = 3;
  engine.sideGuns = true;
  engine.tailGun = true;
  engine.destructoShield = true;
  engine.repulsorShield = true;
  engine.turboOn = true;
  engine.turboEndTick = engine.tick + 120;
  engine.ship.x = 123.5;
  engine.ship.y = 234.25;
  engine.ship.vx = 2.75;
  engine.ship.vy = -1.5;
  engine.ship.dir = 9;
  engine.ship.hp = 85;
  engine.rocks = [
    { kind: 'rock', size: 48, x: 410, y: 110, ix: 410, iy: 110, vx: -1.25, vy: 0.75, width: 48, height: 48, radius: 21, mass: 21, hasFriction: false, frame: 7, spin: -1, dead: false },
  ];
  engine.aliens = [
    { kind: 'alien', alienKind: 2, x: 520, y: 310, ix: 520, iy: 310, vx: 1.5, vy: -0.5, width: 32, height: 32, radius: 14, mass: 14, hasFriction: false, frame: 3, hp: 3, fireCooldown: 11, dead: false },
  ];
  engine.bullets = [
    { kind: 'player_bullet', spriteIdx: 1, x: 200, y: 210, ix: 200, iy: 210, vx: 8, vy: -2, width: 8, height: 8, radius: 3, mass: 3, hasFriction: false, life: 19, dead: false },
  ];
  engine.bonuses = [
    { kind: 'bonus', bonusKind: 1, frame: 3, x: 300, y: 180, ix: 300, iy: 180, vx: 0.5, vy: 0.5, width: 16, height: 16, radius: 8, mass: 8, hasFriction: false, life: 99, dead: false },
  ];
  engine.fireballs = [
    { kind: 'fireball', x: 150, y: 160, ix: 150, iy: 160, vx: 1.5, vy: -0.5, width: 24, height: 24, hasFriction: false, frame: 3, life: 9, dead: false },
  ];
  engine.shrapnel = [
    { kind: 'shrapnel', x: 210, y: 220, ix: 210, iy: 220, vx: -2, vy: 1, width: 2, height: 2, hasFriction: false, frame: 5, life: 12, dead: false },
  ];
  engine.thrustParticles = [
    { kind: 'thrust', x: 120, y: 230, ix: 120, iy: 230, vx: -1, vy: 0.5, width: 2, height: 2, hasFriction: false, frame: 2, life: 7, dead: false },
  ];
  engine.addScore(15000420); // > 9,999,999 stock cap!
  engine.stepTick();
  const savedShipX = engine.ship.x;
  const savedShipY = engine.ship.y;
  const savedRockX = engine.rocks[0].x;
  const savedAlienCount = engine.aliens.length;
  const savedBulletCount = engine.bullets.length;
  const savedBonusCount = engine.bonuses.length;
  const savedFireballCount = engine.fireballs.length;
  const savedShrapnelCount = engine.shrapnel.length;
  const savedThrustCount = engine.thrustParticles.length;
  assert.ok(savedFireballCount >= 1 && savedShrapnelCount >= 1 && savedThrustCount >= 1);

  const savedRes = ctrl.saveSlot(1); // Slot 2
  assert.equal(savedRes.ok, true);
  assert.equal(backing.has(SAVE_SLOTS_STORAGE_KEY), true);

  // Mutating live engine after save must not corrupt saved slot 2.
  engine.ship.x = 500;
  engine.rocks.length = 0;
  engine.startNewGame();
  assert.equal(ctrl.getScore(), 0n);

  // Export JSON from Slot 2 and import into fresh engine + controller on Slot 1.
  const exportedJson = ctrl.exportSaveJson(1);
  assert.ok(exportedJson && exportedJson.includes('15000420'));

  const engine2 = new YaacEngine(assets, { instantTransitions: true });
  const ctrl2 = createUnboundedScoreController({ engine: engine2, storage });
  assert.equal(ctrl2.getSaveSlots()[1]?.telemetry.score, '15000420');

  // Corrupt or wrong-format JSON import must be rejected without touching state or slots.
  assert.equal(ctrl2.importSaveJson('{bad json', 0).ok, false);
  assert.equal(ctrl2.importSaveJson(JSON.stringify({ format: 'wrong', version: SAVE_PAYLOAD_VERSION, engineState: {}, telemetry: {} }), 0).ok, false);
  assert.equal(ctrl2.importSaveJson(JSON.stringify({ version: SAVE_PAYLOAD_VERSION, engineState: {}, telemetry: {} }), 0).ok, false);
  assert.equal(ctrl2.getSaveSlots()[0], null);

  // Sanitization guards: negative star coords normalize to >= 0, and missing ship (!shipDead) synthesizes default ship.
  const crafted = parseFullSavePayload({
    format: SAVE_PAYLOAD_FORMAT,
    version: SAVE_PAYLOAD_VERSION,
    engineState: {
      wave: 2,
      ship: null,
      shipDead: false,
      stars: [{ x: -12, y: -5, z: 0.5, color: 24 }],
    },
    telemetry: { score: '0' },
  });
  assert.ok(crafted);
  assert.equal(crafted.engineState.stars[0].x >= 0, true);
  assert.equal(crafted.engineState.stars[0].y >= 0, true);
  const craftedEng = new YaacEngine(assets, { instantTransitions: true });
  craftedEng.startNewGame();
  restoreFullSaveState(craftedEng, crafted);
  assert.ok(craftedEng.ship && craftedEng.ship.alive, 'missing ship while alive must synthesize default ship');

  // Valid JSON import restores full >9.99M score, entities, weapons, and telemetry.
  const imp = ctrl2.importSaveJson(exportedJson, 0);
  assert.equal(imp.ok, true);
  assert.equal(ctrl2.getScore(), 15000420n);
  assert.equal(engine2.score, 9999999);
  assert.equal(engine2.wave, 11);
  assert.equal(engine2.bonusORama, true);
  assert.equal(engine2.ships, 4);
  assert.equal(engine2.sideGuns, true);
  assert.equal(engine2.tailGun, true);
  assert.equal(engine2.destructoShield, true);
  assert.equal(engine2.repulsorShield, true);
  assert.equal(engine2.turboOn, true);
  assert.equal(engine2.ship.x, savedShipX);
  assert.equal(engine2.ship.y, savedShipY);
  assert.equal(engine2.ship.dir, 9);
  assert.equal(engine2.rocks.length, 1);
  assert.equal(engine2.rocks[0].size, 48);
  assert.equal(engine2.rocks[0].x, savedRockX);
  assert.equal(engine2.aliens.length, savedAlienCount);
  assert.equal(engine2.aliens[0].alienKind, 2);
  assert.equal(engine2.aliens[0].hp, 3);
  assert.equal(engine2.bullets.length, savedBulletCount);
  assert.equal(engine2.bonuses.length, savedBonusCount);
  assert.equal(engine2.fireballs.length, savedFireballCount);
  assert.equal(engine2.shrapnel.length, savedShrapnelCount);
  assert.equal(engine2.thrustParticles.length, savedThrustCount);
  assert.equal(ctrl2.getStats().playTicks >= 1, true);

  // Verify DOM Wave Select & Save/Load buttons work inside SCORE+ expanded panel.
  const dom = makeFakeScoreDom({ winWidth: 1280, winHeight: 800 });
  const mod = initUnboundedScoreMod({ engine: engine2, ui: dom.ui, doc: dom.doc, win: dom.win, storage });
  const saveGroup = mod.statsEl.children[5];
  const waveInput = saveGroup.children[1].children[1];
  const waveGoBtn = saveGroup.children[1].children[2];
  const slot1Meta = saveGroup.children[2].children[0].children[1];
  assert.match(slot1Meta.textContent, /^W11·15\.0M$/);

  let keyStopped = false;
  waveInput.value = '8';
  // Typing Enter in waveInput stops keydown propagation and launches wave 8 cleanly.
  waveInput.dispatch('keydown', { key: 'Enter', stopPropagation() { keyStopped = true; } });
  assert.equal(keyStopped, true);
  assert.equal(engine2.wave, 8);
  assert.equal(engine2.babyRocks, true);

  // Verify startBaselineRocks + earnedRocks + rocksPerSec survive Save/Load across slots.
  const w8Base = computeWaveStartBaseline(8);
  engine2.stepTick();
  engine2._destroyRock(engine2.rocks[0], true, { alive: true });
  assert.equal(mod.controller.getStats().startBaselineRocks, w8Base.rocks.total);
  assert.equal(mod.controller.getStats().earnedRocks, 1);
  const saveW8 = mod.controller.saveSlot(2);
  assert.equal(saveW8.ok, true);
  assert.equal(saveW8.payload.telemetry.startBaselineRocks, w8Base.rocks.total);
  engine2.startNewGame();
  assert.equal(mod.controller.getStats().startBaselineRocks, 0);
  assert.equal(mod.controller.loadSlot(2).ok, true);
  assert.equal(mod.controller.getStats().startBaselineRocks, w8Base.rocks.total);
  assert.equal(mod.controller.getStats().earnedRocks, 1);
  assert.ok(mod.controller.getStats().rocksPerSec > 0);
  assert.equal(mod.controller.getScore(), w8Base.score + 250n);

  // Clicking Start button with Wave 11 launches BONUS-O-RAMA cleanly.
  waveInput.value = '11';
  waveGoBtn.dispatch('click');
  assert.equal(engine2.wave, 11);
  assert.equal(engine2.bonusORama, true);

  mod.destroy();
  ctrl.destroy();
  ctrl2.destroy();
});

test('window-manager computeDesktopLayout guarantees zero overlap across wide, compact, half-screen (853x964), and short viewports', () => {
  const viewports = [
    { vw: 1440, vh: 900, expectMode: 'wide', expectOrient: 'portrait', expectScale: 1 },
    { vw: 1024, vh: 768, expectMode: 'wide', expectOrient: 'portrait', expectScale: 1 },
    { vw: 853, vh: 964, expectMode: 'stacked', expectOrient: 'landscape', expectScale: 1 },
    { vw: 768, vh: 1024, expectMode: 'stacked', expectOrient: 'landscape', expectScale: 1 },
    { vw: 800, vh: 600, expectMode: 'wide-scaled', expectOrient: 'portrait' },
    { vw: 920, vh: 500, expectMode: 'wide-scaled', expectOrient: 'portrait' },
  ];

  for (const vp of viewports) {
    const plan = computeDesktopLayout({ vw: vp.vw, vh: vp.vh });
    assert.equal(plan.mode, vp.expectMode, `mode for ${vp.vw}x${vp.vh}`);
    assert.equal(plan.scoreOrientation, vp.expectOrient, `orient for ${vp.vw}x${vp.vh}`);
    if (vp.expectScale !== undefined) {
      assert.equal(plan.game.scale, vp.expectScale, `scale for ${vp.vw}x${vp.vh}`);
    }
    assert.equal(rectsOverlap(plan.game, plan.score), false, `game vs score overlap at ${vp.vw}x${vp.vh}`);
    assert.equal(rectsOverlap(plan.game, plan.easy), false, `game vs easy overlap at ${vp.vw}x${vp.vh}`);
    assert.equal(rectsOverlap(plan.score, plan.easy), false, `score vs easy overlap at ${vp.vw}x${vp.vh}`);
    for (const r of [plan.game, plan.score, plan.easy]) {
      assert.ok(r.left >= 4 && r.top >= 4, `non-negative top-left in ${vp.vw}x${vp.vh}`);
      assert.ok(r.left + r.width <= vp.vw - 4, `fits width in ${vp.vw}x${vp.vh}`);
      assert.ok(r.top + r.height <= vp.vh - 4, `fits height in ${vp.vw}x${vp.vh}`);
    }
  }
});

test('window-manager supports pointer drag, viewport clamping, z-index < 90, corner resize, dblclick re-dock, and clean restore', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const dom = makeFakeScoreDom({ winWidth: 853, winHeight: 964 });

  const titleBarEl = dom.doc.createElement('div');
  titleBarEl.id = 'title-bar';
  dom.ui.windowEl.appendChild(titleBarEl);
  const origGetById = dom.doc.getElementById;
  dom.doc.getElementById = (id) => {
    if (id === 'title-bar') return titleBarEl;
    return origGetById(id);
  };

  let origFitCalls = 0;
  dom.ui.fitToViewport = () => { origFitCalls++; };
  dom.ui.syncMenuStates = () => {};
  dom.ui.openModal = () => {};

  const easyMod = initEasyButtonMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win });
  const scoreMod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });

  // At 853x964 desktop, SCORE+ auto-docks in landscape below #game-window!
  assert.equal(scoreMod.dock.classList.contains('landscape'), true);
  assert.ok(Number.parseInt(scoreMod.dock.style.width, 10) >= 480);

  // Pointer drag SCORE+ header moves dock, clamps within viewport, raises z-index (< 90), and suppresses accidental click collapse.
  scoreMod.header.dispatch('pointerdown', { pointerId: 1, pointerType: 'mouse', button: 0, clientX: 150, clientY: 640 });
  scoreMod.header.dispatch('pointermove', { pointerId: 1, clientX: 9999, clientY: -500 });
  scoreMod.header.dispatch('pointerup', { pointerId: 1, clientX: 9999, clientY: -500 });
  const clampedLeft = Number.parseInt(scoreMod.dock.style.left, 10);
  const clampedTop = Number.parseInt(scoreMod.dock.style.top, 10);
  assert.ok(clampedLeft <= 853 - 40 && clampedLeft >= 4);
  assert.equal(clampedTop, 4);
  const scoreZ = Number.parseInt(scoreMod.root.style.zIndex, 10);
  assert.ok(scoreZ >= WM_MIN_Z && scoreZ <= WM_MAX_Z && scoreZ < 100);
  scoreMod.header.dispatch('click');
  assert.equal(scoreMod.isCollapsed(), false, 'drag release must not toggle collapse');

  // Corner resize narrower (< 300px) switches SCORE+ back to portrait; wider (>= 300px) restores landscape.
  scoreMod.grip.dispatch('pointerdown', { pointerId: 2, pointerType: 'mouse', button: 0, clientX: 600, clientY: 800 });
  scoreMod.grip.dispatch('pointermove', { pointerId: 2, clientX: 300, clientY: 920 });
  scoreMod.grip.dispatch('pointerup', { pointerId: 2, clientX: 300, clientY: 920 });
  assert.equal(scoreMod.dock.classList.contains('landscape'), false);

  // Corner resize on MOD / EASY scales the circular button well proportionally.
  easyMod.grip.dispatch('pointerdown', { pointerId: 3, pointerType: 'mouse', button: 0, clientX: 730, clientY: 750 });
  easyMod.grip.dispatch('pointermove', { pointerId: 3, clientX: 770, clientY: 790 });
  easyMod.grip.dispatch('pointerup', { pointerId: 3, clientX: 770, clientY: 790 });
  assert.ok(Number.parseInt(easyMod.dock.style.width, 10) > 104);

  // Double-click titlebar snaps SCORE+ back to auto-docked landscape.
  scoreMod.header.dispatch('dblclick');
  assert.equal(scoreMod.dock.classList.contains('landscape'), true);

  scoreMod.destroy();
  easyMod.destroy();
  assert.equal(dom.ui.windowEl.style.position, '');
  assert.ok(origFitCalls >= 1);
});

test('SCORE+ formats Wave 2000+ large counts with commas (zero truncation class) and clears transient start status on wave advance', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const dom = makeFakeScoreDom({ winWidth: 1440, winHeight: 900 });
  const mod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });

  const saveGroup = mod.statsEl.children[5];
  const saveMsg = saveGroup.children[0].children[1];
  const waveInput = saveGroup.children[1].children[1];
  const waveGoBtn = saveGroup.children[1].children[2];

  waveInput.value = '2000';
  waveGoBtn.dispatch('click');
  assert.equal(engine.wave, 2000);
  assert.equal(saveMsg.textContent, 'Started W2,000');

  const rocksGroup = mod.statsEl.children[1];
  const rocksHdrTotal = rocksGroup.children[0].children[1];
  const rock64Val = rocksGroup.children[1].children[0].children[1];
  const rock64Left = rocksGroup.children[1].children[0].children[2];
  const rock24Left = rocksGroup.children[1].children[3].children[2];
  const w2k = computeWaveStartBaseline(2000);
  assert.equal(rocksHdrTotal.textContent, formatCount(w2k.rocks.total));
  assert.equal(rocksHdrTotal.textContent, '8,794,985');
  assert.equal(rock64Val.textContent, formatCount(w2k.rocks[64]));
  assert.equal(rock64Val.textContent, '754,000');
  assert.equal(rock64Left.textContent, 'Left: 0');
  assert.equal(rock24Left.textContent, 'Left: 5,015');

  // Clear wave 2000 -> wave 2001 clears transient "Started W2,000" message, spawns 1,003 size-64 rocks, and formats 2,001 / 2,000 cleanly!
  engine.rocks.length = 0;
  engine.aliens.length = 0;
  engine.stepTick(); // NEXT_WAVE (wave = 2001)
  engine.stepTick(); // initializes wave 2001 (1,003 size-64 rocks)
  assert.equal(engine.wave, 2001);
  assert.equal(saveMsg.textContent, '');
  const runGroup = mod.statsEl.children[0];
  const findRunVal = (label) => runGroup.children.find((el) => el.children?.[0]?.textContent === label)?.children?.[1];
  assert.equal(findRunVal('Pts/m').textContent, '0/m');
  assert.equal(findRunVal('Rocks/s').textContent, '0.0/s');
  assert.equal(findRunVal('Wave / Clr').textContent, '2,001 / 2,000');
  assert.equal(rock64Left.textContent, 'Left: 1,003');
  assert.equal(rock24Left.textContent, 'Left: 0');

  mod.destroy();
});

test('window-manager regression: expanded header click vs dblclick re-dock, short-viewport clamping, edgeR/EASY post-resize clamp, and maximized titlebar dblclick restore', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });

  // 1) Short viewport height clamping in computeDesktopLayout (e.g. 920x500 with tall 540px SCORE+)
  const shortPlan = computeDesktopLayout({ vw: 920, vh: 500, scorePortraitH: 540 });
  assert.ok(shortPlan.score.height <= 484, `clamped score height ${shortPlan.score.height} <= 484`);
  assert.ok(shortPlan.score.top + shortPlan.score.height <= 496);

  const dom = makeFakeScoreDom({ winWidth: 853, winHeight: 964 });
  const titleBarEl = dom.doc.createElement('div');
  titleBarEl.id = 'title-bar';
  dom.ui.windowEl.appendChild(titleBarEl);
  const origGetById = dom.doc.getElementById;
  dom.doc.getElementById = (id) => (id === 'title-bar' ? titleBarEl : origGetById(id));
  dom.ui.syncMenuStates = () => {};
  dom.ui.openModal = () => {};

  let toggleMaxCalls = 0;
  dom.ui.playfieldW = 800;
  dom.ui.playfieldH = 600;
  dom.ui.maximized = true;
  dom.ui.toggleMaximize = () => {
    toggleMaxCalls++;
    dom.ui.maximized = false;
    dom.ui.playfieldW = 500;
    dom.ui.playfieldH = 400;
  };

  const easyMod = initEasyButtonMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win });
  const scoreMod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });

  // 2) Expanded SCORE+ header single click focuses without collapsing; toggle button collapses; collapsed header click expands.
  assert.equal(scoreMod.isCollapsed(), false);
  scoreMod.header.dispatch('click');
  assert.equal(scoreMod.isCollapsed(), false, 'plain click on expanded titlebar must not collapse');
  scoreMod.toggleBtn.dispatch('click');
  assert.equal(scoreMod.isCollapsed(), true);
  scoreMod.header.dispatch('click');
  assert.equal(scoreMod.isCollapsed(), false, 'click on collapsed titlebar expands');

  // 3) edgeR horizontal resize from bottom landscape (top=640) -> tall portrait (540px) re-clamps dock top <= vh - 4.
  scoreMod.dock.style.top = '640px';
  scoreMod.dock.getBoundingClientRect = () => {
    const wPx = Number.parseInt(scoreMod.dock.style.width, 10) || 508;
    const hPx = wPx < 300 ? 540 : 240;
    const left = Number.parseInt(scoreMod.dock.style.left, 10) || 115;
    const top = Number.parseInt(scoreMod.dock.style.top, 10) || 640;
    return { left, top, right: left + wPx, bottom: top + hPx, width: wPx, height: hPx };
  };
  scoreMod.edgeR.dispatch('pointerdown', { pointerId: 10, pointerType: 'mouse', button: 0, clientX: 620, clientY: 700 });
  scoreMod.edgeR.dispatch('pointermove', { pointerId: 10, clientX: 330, clientY: 700 });
  scoreMod.edgeR.dispatch('pointerup', { pointerId: 10, clientX: 330, clientY: 700 });
  assert.equal(scoreMod.dock.classList.contains('landscape'), false);
  const clampedScoreTop = Number.parseInt(scoreMod.dock.style.top, 10);
  assert.ok(clampedScoreTop + 540 <= 960, `post-resize SCORE+ bottom (${clampedScoreTop + 540}) must fit <= 960`);

  // MOD/EASY corner resize near bottom edge also re-clamps dock top inside viewport.
  easyMod.dock.style.top = '830px';
  easyMod.dock.getBoundingClientRect = () => {
    const wPx = Number.parseInt(easyMod.dock.style.width, 10) || 104;
    const hPx = Math.round(wPx * 1.25);
    const left = Number.parseInt(easyMod.dock.style.left, 10) || 635;
    const top = Number.parseInt(easyMod.dock.style.top, 10) || 830;
    return { left, top, right: left + wPx, bottom: top + hPx, width: wPx, height: hPx };
  };
  easyMod.grip.dispatch('pointerdown', { pointerId: 11, pointerType: 'mouse', button: 0, clientX: 735, clientY: 955 });
  easyMod.grip.dispatch('pointermove', { pointerId: 11, clientX: 795, clientY: 960 });
  easyMod.grip.dispatch('pointerup', { pointerId: 11, clientX: 795, clientY: 960 });
  const easyRectAfter = easyMod.dock.getBoundingClientRect();
  assert.ok(easyRectAfter.top + easyRectAfter.height <= 960, `post-resize EASY bottom (${easyRectAfter.top + easyRectAfter.height}) <= 960`);

  // 4) Double-clicking maximized #game-window #title-bar calls ui.toggleMaximize() and restores playfieldW/H.
  titleBarEl.dispatch('dblclick');
  assert.equal(toggleMaxCalls, 1);
  assert.equal(dom.ui.maximized, false);
  assert.equal(dom.ui.playfieldW, 500);
  assert.equal(dom.ui.playfieldH, 400);

  scoreMod.destroy();
  easyMod.destroy();
});

test('SCORE+ Rocks Left tracks live on-screen rocks and exact total wave kills remaining across normal, Wave 2015, BABY ROCKS, and clear', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const dom = makeFakeScoreDom({ winWidth: 853, winHeight: 964 });
  const mod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });

  assert.deepEqual(ROCK_REMAINING_KILLS, { 64: 10, 48: 5, 32: 3, 24: 1 });
  const runGroup = mod.statsEl.children[0];
  const findRunRow = (label) => runGroup.children.find((el) => el.children?.[0]?.textContent === label);
  const ptsRateRow = findRunRow('Pts/m');
  const rocksRateRow = findRunRow('Rocks/s');
  const rocksLeftRow = findRunRow('Rocks Left');
  const rocksGrid = mod.statsEl.children[1].children[1];
  const leftSub = (idx) => rocksGrid.children[idx].children[2];
  assert.ok(ptsRateRow);
  assert.ok(rocksRateRow);
  assert.ok(rocksLeftRow);

  // 1) Title screen -> 0 / 0 and per-size bySize all 0.
  assert.deepEqual(computeRocksLeft(engine), { live: 0, total: 0, bySize: { 64: 0, 48: 0, 32: 0, 24: 0 } });
  assert.equal(rocksLeftRow.children[1].textContent, '0 / 0');
  assert.equal(ptsRateRow.children[1].textContent, '0/m');
  assert.equal(rocksRateRow.children[1].textContent, '0.0/s');
  assert.equal(leftSub(0).textContent, 'Left: 0');
  assert.equal(leftSub(1).textContent, 'Left: 0');
  assert.equal(leftSub(2).textContent, 'Left: 0');
  assert.equal(leftSub(3).textContent, 'Left: 0');

  // 2) Single size-64 rock -> 1 / 10; split 64 -> [48, 32, 24] = 3 / 9; split 48 -> 4 / 8; clear -> 0 / 0.
  engine.startNewGame();
  engine.rocks = [];
  const r64 = engine.spawnRock(64, 100, 100, 1, 0);
  assert.deepEqual(mod.controller.getStats().rocksLeft, { live: 1, total: 10, bySize: { 64: 1, 48: 0, 32: 0, 24: 0 } });
  assert.equal(rocksLeftRow.children[1].textContent, '1 / 10');
  assert.equal(leftSub(0).textContent, 'Left: 1');

  engine._destroyRock(r64, true);
  engine._compact(engine.rocks);
  mod.controller.syncFromEngine();
  assert.deepEqual(mod.controller.getStats().rocksLeft, { live: 3, total: 9, bySize: { 64: 0, 48: 1, 32: 1, 24: 1 } });
  assert.equal(rocksLeftRow.children[1].textContent, '3 / 9');
  assert.equal(leftSub(0).textContent, 'Left: 0');
  assert.equal(leftSub(1).textContent, 'Left: 1');
  assert.equal(leftSub(2).textContent, 'Left: 1');
  assert.equal(leftSub(3).textContent, 'Left: 1');

  const r48 = engine.rocks.find((r) => r.size === 48);
  engine._destroyRock(r48, true);
  engine._compact(engine.rocks);
  mod.controller.syncFromEngine();
  assert.deepEqual(mod.controller.getStats().rocksLeft, { live: 4, total: 8, bySize: { 64: 0, 48: 0, 32: 2, 24: 2 } });
  assert.equal(rocksLeftRow.children[1].textContent, '4 / 8');
  assert.equal(leftSub(1).textContent, 'Left: 0');
  assert.equal(leftSub(2).textContent, 'Left: 2');
  assert.equal(leftSub(3).textContent, 'Left: 2');

  // 3) Wave 2015 -> 1,010 size-64 rocks => 1,010 / 10,100 (comma-formatted, zero ellipsis) + earned-only rates.
  mod.controller.startAtWave(2015);
  assert.deepEqual(mod.controller.getStats().rocksLeft, { live: 1010, total: 10100, bySize: { 64: 1010, 48: 0, 32: 0, 24: 0 } });
  assert.equal(rocksLeftRow.children[1].textContent, '1,010 / 10,100');
  assert.equal(leftSub(0).textContent, 'Left: 1,010');
  assert.equal(rocksRateRow.children[1].textContent, '0.0/s', 'baseline wave rocks must not inflate Rocks/s');
  assert.equal(ptsRateRow.children[1].textContent, '0/m', 'baseline wave score must not inflate Pts/m');

  // Step 20 ticks (1.1s) and kill 1 size-64 rock -> 1 earned kill => 0.9/s, 25 earned pts => 1,363/m.
  for (let i = 0; i < 19; i++) engine.stepTick();
  const w2015Rock = engine.rocks.find((r) => r.size === 64 && !r.dead);
  engine._destroyRock(w2015Rock, true, { alive: true });
  engine.stepTick();
  assert.equal(mod.controller.getStats().earnedRocks, 1);
  assert.equal(rocksRateRow.children[1].textContent, '0.9/s');
  assert.equal(ptsRateRow.children[1].textContent, '1,363/m');

  // 4) Wave 2000 (BABY ROCKS) -> 5,015 size-24 rocks => 5,015 / 5,015, batched in O(N) with a single emit.
  let batchEmits = 0;
  const batchEngine = new YaacEngine(assets, { instantTransitions: true });
  const batchCtrl = createUnboundedScoreController({
    engine: batchEngine,
    storage: null,
    onChange: () => { batchEmits++; },
  });
  batchCtrl.startAtWave(2000);
  assert.equal(batchEmits, 1, `startAtWave(2000) must batch 5,015 spawnRock calls into 1 emit (got ${batchEmits})`);
  batchCtrl.destroy();

  mod.controller.startAtWave(2000);
  assert.equal(engine.babyRocks, true);
  assert.deepEqual(mod.controller.getStats().rocksLeft, { live: 5015, total: 5015, bySize: { 64: 0, 48: 0, 32: 0, 24: 5015 } });
  assert.equal(rocksLeftRow.children[1].textContent, '5,015 / 5,015');
  assert.equal(leftSub(0).textContent, 'Left: 0');
  assert.equal(leftSub(3).textContent, 'Left: 5,015');

  // 5) Wave clear -> 0 / 0.
  engine.rocks.length = 0;
  engine.fireballs.length = 0;
  engine.stepTick();
  assert.deepEqual(mod.controller.getStats().rocksLeft, { live: 0, total: 0, bySize: { 64: 0, 48: 0, 32: 0, 24: 0 } });
  assert.equal(rocksLeftRow.children[1].textContent, '0 / 0');
  assert.equal(leftSub(3).textContent, 'Left: 0');

  mod.destroy();
});

test('regression: Wave 4001 + EASY + hyper keeps all rocks on-screen, and runaway w4001 save snaps on-screen & clears 4001 -> 4002', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const scoreCtrl = createUnboundedScoreController({ engine, storage: null });
  const easyCtrl = createEasyController({ engine });

  // (a) Start at Wave 4001 + EASY + repeated Hyperspace -> 0 off-screen rocks, bounded velocities.
  scoreCtrl.startAtWave(4001);
  assert.equal(engine.wave, 4001);
  easyCtrl.toggle();
  for (let t = 0; t < 30; t++) {
    if (t % 4 === 0) engine.setAction('hyper', true);
    engine.stepTick();
    for (const r of engine.rocks) {
      assert.ok(Math.abs(r.vx) <= 24 && Math.abs(r.vy) <= 24, `tick ${t}: runaway rock v=(${r.vx}, ${r.vy})`);
      // Newly split edge children (x+40 / y-32) can start up to 64px past edge before wrapping on the next tick.
      assert.ok(r.ix >= -64 && r.ix < 564, `tick ${t}: rock ix=${r.ix} escaped playfield`);
      const top = r.iy - r.height;
      assert.ok(top >= -64 && top < 464, `tick ${t}: rock top=${top} escaped playfield`);
    }
  }
  easyCtrl.destroy();

  // (b) Load runaway-rock save matching yaac-save-w4001.json -> snaps all rocks into [0,500)x[0,400) on tick 1 and clears 4001 -> 4002.
  const runawaySave = JSON.stringify({
    format: SAVE_PAYLOAD_FORMAT,
    version: SAVE_PAYLOAD_VERSION,
    savedAt: '2026-12-10T22:45:39.625Z',
    baseSave: { wave: 4001, score: 9999999, ships: 3, engMax: 50, wpnMax: 50, shlMax: 50, engCur: 50, wpnCur: 50, shlCur: 50, engRate: 1, wpnRate: 1, shlRate: 1, bultDist: 20, bultSpeed: 8, friction: 0.05, autoBrake: false, mainGuns: 1, recoilOn: true, destructoShield: false, turboRemaining: 0, sideGuns: false, tailGun: false, repulsorShield: false },
    engineState: {
      wave: 4001, ships: 3, engMax: 50, wpnMax: 50, shlMax: 50, engCur: 50, wpnCur: 50, shlCur: 50,
      engRate: 1, wpnRate: 1, shlRate: 1, bultDist: 20, bultSpeed: 8, friction: 0.05, autoBrake: false,
      mainGuns: 1, sideGuns: false, tailGun: false, recoilOn: true, destructoShield: false, repulsorShield: false,
      turboRemaining: 0, respawnRemaining: 0, fastRocks: false, babyRocks: false, justMiners: false, bonusORama: false,
      rockSetIndex: 4, shotsFired: 18624, shotsHit: 3708, lastMarksmanship: 94, alienPhaseActive: false, alienPhaseTicks: 0,
      shipDead: false, gameOverPending: false, statusMessage: '',
      ship: { kind: 'ship', x: 73.5, y: 102.4, vx: 0, vy: 0, dir: 9, hp: 100, shieldOn: true, alive: true },
      rocks: [
        { kind: 'rock', size: 24, x: 5054415.75, y: 5697900.48, vx: -2222.5, vy: 2388.05, frame: 1, spin: 1, dead: false },
        { kind: 'rock', size: 32, x: -197500.42, y: -202690.4, vx: 466.44, vy: -467.94, frame: 2, spin: -1, dead: false },
      ],
      aliens: [], bullets: [], bonuses: [], fireballs: [], shrapnel: [], thrustParticles: [], stars: [],
    },
    telemetry: { score: '6973215225', playTicks: 3947, wavesCleared: 4000, peakRocks: 10015, shipsLost: 0, hyperspaceJumps: 562, startWaveOffset: 4000, startBaselineScore: '6967696250' },
  });
  const imp = scoreCtrl.importSaveJson(runawaySave, 0);
  assert.equal(imp.ok, true);
  assert.equal(engine.wave, 4001);
  // Immediately at Tick 0 (even before stepTick), cloned runaway rocks are wrapped & velocity-clamped!
  assert.equal(engine.rocks.length, 2);
  for (const r of engine.rocks) {
    assert.ok(r.ix >= 0 && r.ix < 500, `Tick-0 loaded runaway rock ix=${r.ix} must be in [0, 500)`);
    const top = r.iy - r.height;
    assert.ok(top >= 0 && top < 400, `Tick-0 loaded runaway rock top=${top} must be in [0, 400)`);
    assert.ok(Math.abs(r.vx) <= 24 && Math.abs(r.vy) <= 24);
  }
  engine.stepTick();
  assert.equal(engine.rocks.length, 2);
  for (const r of engine.rocks) {
    assert.ok(r.ix >= 0 && r.ix < 500, `Tick-1 loaded runaway rock ix=${r.ix} must stay in [0, 500)`);
    const top = r.iy - r.height;
    assert.ok(top >= 0 && top < 400, `Tick-1 loaded runaway rock top=${top} must stay in [0, 400)`);
    assert.ok(Math.abs(r.vx) <= 24 && Math.abs(r.vy) <= 24);
  }
  engine.rocks.length = 0;
  engine.fireballs.length = 0;
  engine.stepTick();
  assert.equal(engine.state, GameState.NEXT_WAVE);
  assert.equal(engine.wave, 4002);

  scoreCtrl.destroy();
});

test('configurable EASY settings: selective upgrades, invulnerable without shield, H hyperspace + all hold keys, live toggle & snapshot restore', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.37 });
  engine.startNewGame();
  engine.rocks.length = 0;
  engine.aliens.length = 0;
  engine.bullets.length = 0;
  engine.tick = engine.respawnEndTick + 20;

  // 1) Sanitization & default preset match screenshot bf5ff6b7 + v2 storage key.
  assert.equal(EASY_SETTINGS_STORAGE_KEY, 'yaac_easy_settings_v2');
  assert.deepEqual(EASY_DEFAULT_SETTINGS, {
    mods: {
      maxEngine: true,
      maxWeapon: true,
      maxShield: true,
      autoBrake: true,
      destructoShield: true,
      repulsorShield: false,
      invulnerable: true,
    },
    hold: {
      fire: true,
      spinCCW: false,
      spinCW: true,
      thrust: false,
      shield: true,
      hyper: true,
    },
    configOpen: false,
    gpuWgsl: false,
    gpuSyncTicks: 10,
    gpuSpeed: 1,
  });
  const clean = sanitizeEasySettings({
    mods: { maxEngine: false, repulsorShield: 'truthy', unknownKey: true },
    hold: { hyper: false, spinCW: false, fire: false, shield: false },
    configOpen: true,
  });
  assert.equal(clean.mods.maxEngine, false);
  assert.equal(clean.mods.maxWeapon, true);
  assert.equal(clean.mods.repulsorShield, true);
  assert.equal(clean.mods.invulnerable, true);
  assert.equal('unknownKey' in clean.mods, false);
  assert.equal(clean.hold.hyper, false);
  assert.equal(clean.hold.spinCW, false);
  assert.equal(clean.configOpen, true);
  assert.deepEqual(ALL_HOLD_ACTIONS, ['fire', 'spinCCW', 'spinCW', 'thrust', 'shield', 'hyper']);
  assert.equal(EASY_MOD_DEFS.length, 7);
  assert.equal(EASY_HOLD_DEFS.length, 6);

  // 2) Selective mods + H (Hyperspace) + Thrust + Spin CCW (no Fire, no Shield):
  const memStore = new Map();
  const storage = {
    getItem: (k) => (memStore.has(k) ? memStore.get(k) : null),
    setItem: (k, v) => memStore.set(k, String(v)),
  };

  let hyperSfx = 0;
  const origOnSfx = engine.onSfx;
  engine.onSfx = (name) => {
    if (name === 'hyper') hyperSfx++;
    origOnSfx?.(name);
  };

  engine.engMax = 45;
  engine.wpnMax = 55;
  engine.shlMax = 60;
  engine.autoBrake = false;
  engine.destructoShield = false;
  engine.repulsorShield = false;

  const ctrl = createEasyController({
    engine,
    storage,
    settings: {
      mods: {
        maxEngine: false,
        maxWeapon: true,
        maxShield: false,
        autoBrake: false,
        destructoShield: false,
        repulsorShield: false,
        invulnerable: true,
      },
      hold: {
        fire: false,
        spinCCW: true,
        spinCW: false,
        thrust: true,
        shield: false,
        hyper: true,
      },
    },
  });

  // Engage: only maxWeapon applies; engine/shield stay at 45/60; autoBrake/destructo/repulsor stay false!
  assert.equal(ctrl.engage(), true);
  assert.equal(engine.wpnMax, 100);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.engMax, 45, 'unchecked maxEngine must leave engMax untouched');
  assert.equal(engine.shlMax, 60, 'unchecked maxShield must leave shlMax untouched');
  assert.equal(engine.autoBrake, false);
  assert.equal(engine.destructoShield, false);
  assert.equal(engine.repulsorShield, false);

  // Place rock + enemy bullet directly on Sparky while unshielded: invulnerable keeps Sparky alive!
  engine.rocks.push({
    kind: 'rock', size: 64, x: engine.ship.x, y: engine.ship.y, ix: engine.ship.ix, iy: engine.ship.iy,
    vx: 0, vy: 0, width: 64, height: 64, radius: 28, mass: 28, hasFriction: false, frame: 1, spin: 0, dead: false,
  });
  const startDir = engine.ship.dir;
  engine.stepTicks(3);
  assert.equal(engine.ship.alive, true, 'invulnerable must protect Sparky even with Shield hold disabled');
  assert.equal(engine.shipDead, false);
  assert.equal(engine.ship.shieldOn, false);
  assert.equal(engine.ship.dir, wrapDir(startDir + 3), 'checked spinCCW must rotate +1 CCW per tick');
  assert.equal(hyperSfx, 3, 'checked H (Hyperspace) hold must trigger hyperspace jump every tick');
  assert.ok(Math.hypot(engine.ship.vx, engine.ship.vy) > 0, 'checked thrust hold must accelerate Sparky');
  assert.equal(engine.bullets.length, 0, 'unchecked fire must not shoot');

  // 3) Live-updating settings while EASY is active: uncheck maxWeapon -> reverts wpnMax to 55 immediately!
  // Also uncheck hyper & thrust, and enable fire -> releases hyper/thrust cleanly and engages fire.
  engine.setAction('spinCCW', true); // simulate manual Left key held concurrently
  ctrl.setSettings({
    mods: {
      maxEngine: false,
      maxWeapon: false,
      maxShield: false,
      autoBrake: false,
      destructoShield: false,
      repulsorShield: false,
      invulnerable: true,
    },
    hold: {
      fire: true,
      spinCCW: false,
      spinCW: false,
      thrust: false,
      shield: false,
      hyper: false,
    },
  });
  assert.equal(engine.wpnMax, 55, 'live unchecking maxWeapon restores snapshot wpnMax immediately');
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.input.hyper.held, false);
  assert.equal(engine.input.hyper.edge, false);
  assert.equal(engine.input.thrust.held, false);
  assert.equal(engine.input.fire.held, true);
  assert.equal(engine.input.spinCCW.held, true, 'concurrent manual Left key stays held when mod spinCCW turns off');

  // Persisted to storage cleanly and survives reload.
  const persisted = sanitizeEasySettings(JSON.parse(storage.getItem(EASY_SETTINGS_STORAGE_KEY)));
  assert.equal(persisted.mods.maxWeapon, false);
  assert.equal(persisted.mods.invulnerable, true);
  assert.equal(persisted.hold.fire, true);
  assert.equal(persisted.hold.hyper, false);

  // Disengage EASY releases mod-held fire while keeping manual spinCCW until released.
  assert.equal(ctrl.disengage(), true);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCCW.held, true);
  engine.setAction('spinCCW', false);
  assert.equal(engine.input.spinCCW.held, false);

  // applyEasySettings helper with default preset applies all enabled defaults and leaves repulsorShield false.
  engine.repulsorShield = false;
  applyEasySettings(engine, EASY_DEFAULT_SETTINGS);
  for (const [key, val] of Object.entries(EASY_MAX_SETTINGS)) {
    const expected = key === 'repulsorShield' ? false : val;
    assert.equal(engine[key], expected);
  }

  ctrl.destroy();
});

test('easy-button collapsible Win95 Config drawer persists settings, blurs all controls, and relayouts window-manager without overlap', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();

  const makeEl = (tag) => {
    const listeners = new Map();
    const classes = new Set();
    const attrs = new Map();
    const node = {
      tagName: tag.toUpperCase(),
      id: '',
      type: '',
      title: '',
      checked: false,
      disabled: false,
      textContent: '',
      blurCount: 0,
      style: {},
      dataset: {},
      children: [],
      classList: {
        toggle(cls, force) {
          if (force === undefined) {
            if (classes.has(cls)) { classes.delete(cls); return false; }
            classes.add(cls); return true;
          }
          if (force) classes.add(cls);
          else classes.delete(cls);
          return force;
        },
        contains: (cls) => classes.has(cls),
      },
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k); },
      append(...items) { node.children.push(...items); },
      appendChild(item) { node.children.push(item); return item; },
      remove() {},
      blur() { node.blurCount++; },
      getBoundingClientRect() {
        const expanded = classes.has('expanded');
        const w = parseInt(node.style.width, 10) || (expanded ? 208 : 104);
        const h = expanded ? 300 : 144;
        const left = parseInt(node.style.left, 10) || 0;
        const top = parseInt(node.style.top, 10) || 0;
        return { left, top, right: left + w, bottom: top + h, width: w, height: h };
      },
      addEventListener(ev, fn) {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      removeEventListener(ev, fn) {
        const list = listeners.get(ev);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      dispatch(ev, payload = {}) {
        for (const fn of [...(listeners.get(ev) || [])]) {
          fn({ preventDefault() {}, target: node, ...payload });
        }
      },
    };
    Object.defineProperty(node, 'className', {
      get: () => [...classes].join(' '),
      set: (v) => {
        classes.clear();
        for (const c of String(v).split(/\s+/).filter(Boolean)) classes.add(c);
      },
    });
    return node;
  };

  const memStore = new Map();
  const storage = {
    getItem: (k) => (memStore.has(k) ? memStore.get(k) : null),
    setItem: (k, v) => memStore.set(k, String(v)),
  };
  const head = makeEl('head');
  const body = makeEl('body');
  const desktop = makeEl('div');
  const windowEl = makeEl('div');
  windowEl.getBoundingClientRect = () => {
    const left = parseInt(windowEl.style.left, 10) || 200;
    const top = parseInt(windowEl.style.top, 10) || 140;
    return { left, top, right: left + 624, bottom: top + 478, width: 624, height: 478 };
  };
  const doc = {
    head,
    body,
    hidden: false,
    createElement: makeEl,
    querySelector: () => null,
    getElementById: () => null,
    addEventListener() {},
    removeEventListener() {},
  };
  const win = {
    innerWidth: 1440,
    innerHeight: 900,
    localStorage: storage,
    addEventListener() {},
    removeEventListener() {},
  };
  const ui = {
    desktop,
    windowEl,
    playfieldW: 500,
    playfieldH: 400,
    maximized: false,
    fitToViewport() {},
    syncHud() {},
    syncMenuStates() {},
    openModal() {},
  };

  const mod = initEasyButtonMod({ engine, ui, doc, win });
  assert.ok(mod.configToggle, 'must expose configToggle button');
  assert.ok(mod.settingsPanel, 'must expose collapsible settingsPanel');
  assert.equal(mod.dock.classList.contains('expanded'), false, 'collapsed by default');
  assert.equal(mod.configToggle.getAttribute('aria-expanded'), 'false');
  assert.equal(mod.settingsPanel.hidden, true);

  // Expand Config drawer -> updates dock class, blurs toggle, and relayouts with 0 overlap!
  mod.configToggle.dispatch('click');
  assert.equal(mod.dock.classList.contains('expanded'), true);
  assert.equal(mod.configToggle.getAttribute('aria-expanded'), 'true');
  assert.equal(mod.settingsPanel.hidden, false);
  assert.equal(mod.configToggle.blurCount, 1, 'configToggle must blur so Spacebar never re-toggles drawer');

  const gameRect = ui.windowEl.getBoundingClientRect();
  const easyRect = mod.dock.getBoundingClientRect();
  assert.equal(rectsOverlap(gameRect, easyRect), false, 'expanded MOD dock must not overlap #game-window');

  // Toggle "H (Hyper)" checkbox OFF, "Spin CW" OFF, and "Max Engine" OFF -> persists & blurs checkbox!
  const hyperCb = mod.holdCheckboxes.hyper;
  const spinCwCb = mod.holdCheckboxes.spinCW;
  const maxEngCb = mod.modCheckboxes.maxEngine;
  const repulsorCb = mod.modCheckboxes.repulsorShield;
  const invulnCb = mod.modCheckboxes.invulnerable;
  assert.ok(hyperCb && spinCwCb && maxEngCb && repulsorCb && invulnCb);
  assert.equal(hyperCb.checked, true, 'H: Hyper starts checked by default');
  assert.equal(repulsorCb.checked, false, 'Repulsor starts unchecked by default');
  assert.equal(invulnCb.checked, true, 'Invuln starts checked by default');

  hyperCb.checked = false;
  hyperCb.dispatch('change');
  assert.equal(hyperCb.blurCount, 1, 'checkbox change must blur for Spacebar safety');

  spinCwCb.checked = false;
  spinCwCb.dispatch('change');

  maxEngCb.checked = false;
  maxEngCb.dispatch('change');

  mod.button.dispatch('click');
  assert.equal(engine.input.hyper.held, false);
  assert.equal(engine.input.spinCW.held, false);
  assert.equal(engine.engMax, 50);

  // Reloading initEasyButtonMod from localStorage restores exact toggles & expanded state!
  mod.destroy();
  engine.clearInput();
  const mod2 = initEasyButtonMod({ engine, ui, doc, win });
  assert.equal(mod2.dock.classList.contains('expanded'), true);
  assert.equal(mod2.holdCheckboxes.hyper.checked, false);
  assert.equal(mod2.holdCheckboxes.spinCW.checked, false);
  assert.equal(mod2.modCheckboxes.maxEngine.checked, false);

  // Reset button restores EASY_DEFAULT_SETTINGS (bf5ff6b7 preset) and blurs.
  mod2.resetButton.dispatch('click');
  assert.equal(mod2.resetButton.blurCount, 1);
  assert.equal(mod2.holdCheckboxes.hyper.checked, true);
  assert.equal(mod2.holdCheckboxes.spinCW.checked, true);
  assert.equal(mod2.modCheckboxes.maxEngine.checked, true);
  assert.equal(mod2.modCheckboxes.repulsorShield.checked, false);
  assert.equal(mod2.modCheckboxes.invulnerable.checked, true);

  // Regression (task-5035 review):
  // 1) Toggling Config or Hold Keys while EASY is active with maxEngine=false must NOT clobber
  //    live engCur/bonuses, and disengage()/exportSaveData() must scope snapshot restoration to enabled mods only.
  // 2) .yaac-easy-settings CSS enables touch-action: pan-y for mobile landscape drawer scrolling.
  const easyStyle = head.children.find((el) => el.id === 'yaac-easy-style');
  assert.ok(easyStyle?.textContent.includes('touch-action: pan-y'), 'settings drawer must allow vertical touch scrolling');

  mod2.modCheckboxes.maxEngine.checked = false;
  mod2.modCheckboxes.maxEngine.dispatch('change');
  engine.engMax = 50;
  engine.engCur = 50;
  engine.wpnMax = 50;

  mod2.button.dispatch('click'); // engage EASY (maxEngine=false, maxWeapon=true)
  assert.equal(engine.wpnMax, 100);
  assert.equal(engine.engMax, 50);
  // Simulate spending engine energy + collecting a real +5 Engine Max bonus while EASY is active!
  engine.engMax = 55;
  engine.engCur = 33;
  // Click Config toggle (configOpen change) and toggle H: Hyper (hold change) -> live engMax=55, engCur=33 MUST remain!
  mod2.configToggle.dispatch('click');
  mod2.holdCheckboxes.hyper.checked = true;
  mod2.holdCheckboxes.hyper.dispatch('change');
  assert.equal(engine.engMax, 55, 'config/hold changes must not clobber unchecked mod engMax');
  assert.equal(engine.engCur, 33, 'config/hold changes must not clobber unchecked mod engCur');

  // exportSaveData() while EASY is active preserves live engMax=55/engCur=33 while restoring wpnMax=50!
  const scopedExport = engine.exportSaveData();
  assert.equal(scopedExport.engMax, 55);
  assert.equal(scopedExport.engCur, 33);
  assert.equal(scopedExport.wpnMax, 50);

  // Disengage preserves live engMax=55/engCur=33 while restoring wpnMax=50!
  mod2.button.dispatch('click');
  assert.equal(engine.engMax, 55);
  assert.equal(engine.engCur, 33);
  assert.equal(engine.wpnMax, 50);

  mod2.destroy();
});

test('SCORE+ has no max start wave: waves > 9,999 (10k / 12,345 / 50k / 1M+) work without clamping across DOM, Save/Load, and telemetry', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const dom = makeFakeScoreDom({ winWidth: 1440, winHeight: 900 });
  const mod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });

  const saveGroup = mod.statsEl.children[5];
  const saveMsg = saveGroup.children[0].children[1];
  const waveInput = saveGroup.children[1].children[1];
  const waveGoBtn = saveGroup.children[1].children[2];

  // <input> must not impose max="9999" (or any artificial max attribute).
  assert.equal(waveInput.max ?? '', '');
  assert.equal(waveInput.min, '1');

  // Typing 12345 into Start Wave input & clicking Start launches Wave 12,345 cleanly.
  waveInput.value = '12345';
  waveGoBtn.dispatch('click');
  assert.equal(engine.wave, 12345);
  assert.equal(waveInput.value, '12345');
  assert.equal(saveMsg.textContent, 'Started W12,345');
  const w12345Base = computeWaveStartBaseline(12345);
  assert.equal(mod.controller.getScore(), w12345Base.score);
  assert.equal(mod.controller.getStats().startWaveOffset, 12345);
  assert.equal(mod.controller.getStats().wavesCleared, 12344);
  assert.equal(mod.controller.getStats().startBaselineRocks, w12345Base.rocks.total);

  // Save/Load preserves startWaveOffset > 9,999 and large rock telemetry (> 1e12 at Wave 1,000,000!).
  const exported12k = mod.controller.exportSaveJson();
  assert.ok(exported12k);
  mod.controller.startAtWave(1);
  assert.equal(engine.wave, 1);
  const imported12k = mod.controller.importSaveJson(exported12k, 0);
  assert.equal(imported12k.ok, true);
  assert.equal(engine.wave, 12345);
  assert.equal(mod.controller.getStats().startWaveOffset, 12345);
  assert.equal(mod.controller.getScore(), w12345Base.score);

  // Also test controller.startAtWave(10000) and startAtWave(50001) directly (no 9999 clamp!).
  assert.equal(mod.controller.startAtWave(10000), 10000);
  assert.equal(engine.wave, 10000);
  assert.equal(engine.babyRocks, true);
  assert.equal(mod.controller.startAtWave(50001), 50001);
  assert.equal(engine.wave, 50001);
  assert.equal(mod.controller.getStats().startWaveOffset, 50001);

  // Invalid inputs (0, -5, NaN) still safely fall back / clamp to 1.
  assert.equal(mod.controller.startAtWave(0), 1);
  assert.equal(mod.controller.startAtWave(-5), 1);
  assert.equal(mod.controller.startAtWave('abc'), 1);

  // High-wave save payload (Wave 1,000,000 -> > 2.18e12 rocks, well past old 1e12 cap!) parses cleanly.
  const w1mBase = computeWaveStartBaseline(1000000);
  assert.ok(w1mBase.rocks.total > 1e12);
  const parsed1m = parseFullSavePayload({
    format: SAVE_PAYLOAD_FORMAT,
    version: SAVE_PAYLOAD_VERSION,
    baseSave: { wave: 1000000, score: 9999999, ships: 3 },
    engineState: {
      wave: 1000000, ships: 3, engMax: 50, wpnMax: 50, shlMax: 50, engCur: 50, wpnCur: 50, shlCur: 50,
      ship: { kind: 'ship', x: 250, y: 200, vx: 0, vy: 0, dir: 0, hp: 100, shieldOn: false, alive: true },
      rocks: [], aliens: [], bullets: [], bonuses: [], fireballs: [], shrapnel: [], thrustParticles: [], stars: [],
    },
    telemetry: {
      score: w1mBase.score.toString(),
      playTicks: 100,
      wavesCleared: w1mBase.wavesCleared,
      peakRocks: 2500000,
      shipsLost: 0,
      hyperspaceJumps: 0,
      startWaveOffset: 1000000,
      startBaselineScore: w1mBase.score.toString(),
      startBaselineRocks: w1mBase.rocks.total,
      rocks: w1mBase.rocks,
    },
  });
  assert.ok(parsed1m);
  assert.equal(parsed1m.engineState.wave, 1000000);
  assert.equal(parsed1m.telemetry.startWaveOffset, 1000000);
  assert.equal(parsed1m.telemetry.startBaselineRocks, w1mBase.rocks.total);
  assert.equal(parsed1m.telemetry.rocks.total, w1mBase.rocks.total);

  // Legacy save with startWaveOffset >= 64,168,900 (where computeWaveStartBaseline().rocks.total is a BigInt)
  // and omitted startBaselineRocks must NOT throw TypeError in Math.min().
  const parsed100m = parseFullSavePayload({
    format: SAVE_PAYLOAD_FORMAT,
    version: SAVE_PAYLOAD_VERSION,
    engineState: { wave: 100000000, rocks: [] },
    telemetry: { startWaveOffset: 100000000, rocks: { total: 5 } },
  });
  assert.ok(parsed100m);
  assert.equal(parsed100m.engineState.wave, 100000000);
  assert.equal(parsed100m.telemetry.startWaveOffset, 100000000);
  assert.equal(parsed100m.telemetry.startBaselineRocks, 5);

  mod.destroy();
});

test('perf regression: Wave 50,000 (125,015 rocks + EASY firing + SCORE+ stats) executes in < 30ms/tick', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.37 });
  const scoreCtrl = createUnboundedScoreController({ engine, storage: null });
  const easyCtrl = createEasyController({ engine });

  scoreCtrl.startAtWave(50000);
  easyCtrl.toggle();
  engine.setAction('fire', true);
  engine.setAction('shield', true);
  for (let i = 0; i < 2; i++) {
    engine.stepTick();
    engine.getFrameRgba();
    scoreCtrl.getStats();
  }

  const ticks = 6;
  const t0 = performance.now();
  for (let i = 0; i < ticks; i++) {
    engine.stepTick();
    engine.getFrameRgba();
    scoreCtrl.getStats();
  }
  const avgMs = (performance.now() - t0) / ticks;
  assert.ok(avgMs < 30, `Wave 50,000 avg tick+render+stats ${avgMs.toFixed(2)}ms exceeded 30ms budget`);

  easyCtrl.destroy();
  scoreCtrl.destroy();
});

test('SCORE+ incremental rocksLeft cache stays exact across spawns, splits, combat ticks, and direct array replacement', async () => {
  const assets = await getAssets();
  let s = 424242;
  const rng = () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const engine = new YaacEngine(assets, { instantTransitions: true, rng });
  const scoreCtrl = createUnboundedScoreController({ engine, storage: null });
  const easyCtrl = createEasyController({ engine });

  scoreCtrl.startAtWave(2016); // BABY ROCKS (5,055 rocks)
  easyCtrl.toggle();
  assert.deepEqual(scoreCtrl.getStats().rocksLeft, computeRocksLeft(engine));

  engine.setAction('fire', true);
  engine.setAction('shield', true);
  for (let t = 0; t < 15; t++) {
    engine.stepTick();
    assert.deepEqual(scoreCtrl.getStats().rocksLeft, computeRocksLeft(engine), `tick ${t} rocksLeft drift`);
  }

  engine.spawnRock(64, 250, 200, 0, 0);
  assert.deepEqual(scoreCtrl.getStats().rocksLeft, computeRocksLeft(engine));
  engine.rocks = [];
  assert.deepEqual(scoreCtrl.getStats().rocksLeft, { live: 0, total: 0, bySize: { 64: 0, 48: 0, 32: 0, 24: 0 } });

  easyCtrl.destroy();
  scoreCtrl.destroy();

  // Verify onChange emits exact live & total rocksLeft mid-split AND avoids full computeRocksLeft scan per split.
  engine.startNewGame();
  engine.rocks.length = 0;
  engine.spawnRock(64, 200, 200, 0, 0);
  const splitSnapshots = [];
  const spyCtrl = createUnboundedScoreController({
    engine,
    storage: null,
    onChange: (_score, _overCap, snap) => {
      splitSnapshots.push({
        rocksLeft: { ...snap.rocksLeft, bySize: { ...snap.rocksLeft.bySize } },
        actual: computeRocksLeft(engine),
      });
    },
  });
  // Prime cache and verify every onChange snapshot emitted during _destroyRock matches computeRocksLeft(engine)
  assert.deepEqual(spyCtrl.getStats().rocksLeft, computeRocksLeft(engine));
  splitSnapshots.length = 0;
  engine._destroyRock(engine.rocks[0], true, null);
  assert.ok(splitSnapshots.length >= 3, `expected >=3 split snapshots, got ${splitSnapshots.length}`);
  for (const entry of splitSnapshots) {
    assert.deepEqual(entry.rocksLeft, entry.actual);
  }
  // Confirm zero O(N) rescan occurred during the split: verify a hidden alive rock injected directly
  // into rocks[0] without touching length isn't picked up until dirtying (proving O(1) path stayed clean!).
  const deadSlot = engine.rocks.find((r) => r.dead);
  assert.ok(deadSlot);
  deadSlot.dead = false;
  assert.equal(spyCtrl.getStats().rocksLeft.live, 3, 'split must stay on O(1) cache without dirty rescan');
  deadSlot.dead = true;

  spyCtrl.destroy();
});

test('SCORE+ tracks live rolling rendered FPS across 500ms window, slow frames, pause, wave jump, tab gap, and DOM readout', async () => {
  assert.equal(formatFps(0), '--');
  assert.equal(formatFps(null), '--');
  assert.equal(formatFps(18.1818), '18.2');

  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const origRenderPlayfield = engine.renderPlayfield;
  const { doc, win, ui } = makeFakeScoreDom();
  let fakeNow = 1000;
  const nowFn = () => fakeNow;

  const mod = initUnboundedScoreMod({ engine, ui, doc, win, storage: null, now: nowFn });
  const fpsRow = mod.statsEl.children[0].children
    .find((el) => el.children[0]?.textContent === 'FPS');
  assert.ok(fpsRow, 'SCORE+ stats panel must include an FPS row');
  assert.equal(fpsRow.children[1].textContent, '--');

  engine.startNewGame();
  assert.equal(mod.controller.getStats().fps, 0);
  assert.equal(fpsRow.children[1].textContent, '--');

  // 1. Steady 18.2 Hz playfield renders (55ms intervals) -> 18.2 FPS
  for (let i = 0; i < 10; i++) {
    fakeNow += 55;
    engine.stepTick();
  }
  assert.ok(Math.abs(mod.controller.getStats().fps - 18.2) < 0.05, `expected ~18.2 fps, got ${mod.controller.getStats().fps}`);
  assert.equal(fpsRow.children[1].textContent, '18.2');

  // 2. Slow frames (125ms per rendered frame across >500ms) -> drops to 8.0 FPS
  for (let i = 0; i < 6; i++) {
    fakeNow += 125;
    engine.stepTick();
  }
  assert.ok(Math.abs(mod.controller.getStats().fps - 8.0) < 0.05, `expected ~8.0 fps, got ${mod.controller.getStats().fps}`);
  assert.equal(fpsRow.children[1].textContent, '8.0');

  // 3. Pause immediately resets FPS to 0 / '--' and unpause recovers cleanly
  engine.togglePause();
  engine.stepTick();
  assert.equal(mod.controller.getStats().fps, 0);
  assert.equal(fpsRow.children[1].textContent, '--');
  engine.togglePause();
  for (let i = 0; i < 6; i++) {
    fakeNow += 55;
    engine.stepTick();
  }
  assert.ok(Math.abs(mod.controller.getStats().fps - 18.2) < 0.05);

  // 4. Wave jump resets rolling window cleanly
  mod.controller.startAtWave(5);
  assert.equal(mod.controller.getStats().fps, 0);
  assert.equal(fpsRow.children[1].textContent, '--');

  // 5. Large tab background gap (>1000ms) resets stale window cleanly
  fakeNow += 55;
  engine.stepTick();
  fakeNow += 55;
  engine.stepTick();
  assert.ok(mod.controller.getStats().fps > 0);
  fakeNow += 2500;
  engine.stepTick();
  assert.equal(mod.controller.getStats().fps, 0, 'single frame after >1s tab gap must restart window');

  // 6. Catch-up advanceMs(165) steps 3 ticks with 1 rendered frame -> measures rendered FPS (not 3x tick rate)
  for (let i = 0; i < 4; i++) {
    fakeNow += 165;
    engine.advanceMs(165);
  }
  assert.ok(Math.abs(mod.controller.getStats().fps - (1000 / 165)) < 0.15);

  mod.destroy();
  assert.equal(engine.renderPlayfield, origRenderPlayfield, 'destroy() must restore engine.renderPlayfield');
});

test('perf & memory regression: Wave 100,000 (250k rocks <= 15 ms/tick) & Wave 500,000 (1.25M rocks <= 45 ms/tick, <= 80 MB) + Save/Load RockPool parity', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.37 });
  const backingStore = new Map();
  const fakeStorage = {
    getItem: (k) => (backingStore.has(k) ? backingStore.get(k) : null),
    setItem: (k, v) => { backingStore.set(k, String(v)); },
  };
  const scoreCtrl = createUnboundedScoreController({ engine, storage: fakeStorage });
  const easyCtrl = createEasyController({ engine });

  // 1. Wave 100,000 (250,015 rocks) <= 15 ms/tick + SCORE+ Save/Load RockPool round-trip
  scoreCtrl.startAtWave(100000);
  easyCtrl.toggle();
  engine.setAction('fire', true);
  engine.setAction('shield', true);
  for (let i = 0; i < 8; i++) {
    engine.stepTick();
    engine.getFrameRgba();
    scoreCtrl.getStats();
  }
  const t100 = performance.now();
  for (let i = 0; i < 10; i++) {
    engine.stepTick();
    engine.getFrameRgba();
    scoreCtrl.getStats();
  }
  const avg100Ms = (performance.now() - t100) / 10;
  assert.ok(avg100Ms <= 15, `Wave 100,000 avg ${avg100Ms.toFixed(2)}ms exceeded 15ms budget`);

  const preSaveLen = engine.rocks.length;
  const preSaveR0 = engine.rocks[0].toJSON();
  const saved = scoreCtrl.saveSlot(0);
  assert.equal(saved.ok, true);
  scoreCtrl.startAtWave(1);
  assert.equal(engine.rocks.length, 3);
  const loaded = scoreCtrl.loadSlot(0);
  assert.equal(loaded.ok, true);
  assert.equal(engine.rocks.isRockPool, true);
  assert.equal(engine.rocks.length, preSaveLen);
  assert.deepEqual(engine.rocks[0].toJSON(), preSaveR0);

  // 2. Wave 500,000 (1,250,015 rocks) <= 45 ms/tick & <= 80 MB rock TypedArray memory
  scoreCtrl.startAtWave(500000);
  assert.equal(engine.rocks.length, 1250015);
  const pool = engine._rockPool;
  const rockBytes =
    pool.x.byteLength +
    pool.y.byteLength +
    pool.vx.byteLength +
    pool.vy.byteLength +
    pool.packed.byteLength +
    engine._rockNext.byteLength +
    engine._rockGridHead.byteLength;
  const rockMemMB = rockBytes / (1024 * 1024);
  assert.ok(rockMemMB <= 80, `Wave 500,000 rock TypedArray memory ${rockMemMB.toFixed(2)} MB exceeded 80 MB`);

  for (let i = 0; i < 12; i++) {
    engine.stepTick();
    engine.getFrameRgba();
    scoreCtrl.getStats();
  }
  const t500 = performance.now();
  for (let i = 0; i < 12; i++) {
    engine.stepTick();
    engine.getFrameRgba();
    scoreCtrl.getStats();
  }
  const avg500Ms = (performance.now() - t500) / 12;
  assert.ok(avg500Ms <= 45, `Wave 500,000 avg ${avg500Ms.toFixed(2)}ms exceeded 45ms budget`);

  easyCtrl.destroy();
  scoreCtrl.destroy();
});

test('Wave A #6: collapsed SCORE+ skips hidden stats DOM updates until expanded, and WebGLParticleOverlay caps mobile & skips idle clears', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const dom = makeFakeScoreDom({ winWidth: 1280, winHeight: 900 });
  const mod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });

  engine.startNewGame();
  engine.stepTick();
  assert.equal(mod.isCollapsed(), false);
  const runTimeBeforeCollapse = mod.statsEl.children[0].children[1].children[1].textContent;

  // Collapse SCORE+ -> hidden runTime row stays frozen while ticks run, yet header + mini bar keep updating.
  mod.toggleBtn.dispatch('click');
  assert.equal(mod.isCollapsed(), true);
  engine.addScore(123456);
  for (let i = 0; i < 20; i++) engine.stepTick(); // +1.1s -> 00:01 if updated
  assert.equal(mod.readout.textContent, '123,456');
  assert.equal(mod.statsEl.children[0].children[1].children[1].textContent, runTimeBeforeCollapse, 'hidden stats DOM must skip writes while collapsed');

  // Expand SCORE+ -> detailed stats rows update synchronously right on expand!
  mod.toggleBtn.dispatch('click');
  assert.equal(mod.isCollapsed(), false);
  assert.notEqual(mod.statsEl.children[0].children[1].children[1].textContent, runTimeBeforeCollapse, 'expand must immediately sync detailed stats');
  mod.destroy();

  // WebGLParticleOverlay mobile cap & idle clear-skip.
  const { WebGLParticleOverlay, MOBILE_MAX_GPU_PARTICLES } = await import('../src/gl_particles.js');
  let clears = 0;
  let draws = 0;
  const gl = {
    VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, COMPILE_STATUS: 3, LINK_STATUS: 4,
    ARRAY_BUFFER: 5, STATIC_DRAW: 6, DYNAMIC_COPY: 7, FLOAT: 8,
    TEXTURE_2D: 9, RGBA: 10, UNSIGNED_BYTE: 11, TEXTURE_MIN_FILTER: 12,
    TEXTURE_MAG_FILTER: 13, TEXTURE_WRAP_S: 14, TEXTURE_WRAP_T: 15,
    NEAREST: 16, CLAMP_TO_EDGE: 17, DEPTH_TEST: 18, BLEND: 19,
    SRC_ALPHA: 20, ONE_MINUS_SRC_ALPHA: 21, COLOR_BUFFER_BIT: 22,
    POINTS: 23, TRIANGLE_STRIP: 24, TRANSFORM_FEEDBACK: 25,
    TRANSFORM_FEEDBACK_BUFFER: 26, RASTERIZER_DISCARD: 27, INTERLEAVED_ATTRIBS: 28,
    RENDERER: 29,
    __mockHardwareWebGL2: true,
    getExtension: () => null,
    getParameter: () => 'Apple M3 GPU',
    createShader: () => ({}),
    shaderSource() {},
    compileShader() {},
    getShaderParameter: () => true,
    createProgram: () => ({}),
    attachShader() {},
    transformFeedbackVaryings() {},
    linkProgram() {},
    getProgramParameter: () => true,
    deleteShader() {},
    getUniformLocation: () => ({}),
    createBuffer: () => ({}),
    bindBuffer() {},
    bufferData() {},
    bufferSubData() {},
    createVertexArray: () => ({}),
    bindVertexArray() {},
    enableVertexAttribArray() {},
    vertexAttribPointer() {},
    vertexAttribDivisor() {},
    createTransformFeedback: () => ({}),
    bindTransformFeedback() {},
    bindBufferBase() {},
    beginTransformFeedback() {},
    endTransformFeedback() {},
    createTexture: () => ({}),
    bindTexture() {},
    texParameteri() {},
    texImage2D() {},
    viewport() {},
    disable() {},
    enable() {},
    blendFunc() {},
    useProgram() {},
    activeTexture() {},
    uniform1i() {},
    uniform1f() {},
    uniform3f() {},
    clearColor() {},
    clear() { clears++; },
    drawArrays() {},
    drawArraysInstanced() { draws++; },
    deleteTransformFeedback() {},
    deleteTexture() {},
    deleteBuffer() {},
    deleteVertexArray() {},
    deleteProgram() {},
  };
  const canvas = { hidden: false, addEventListener() {}, removeEventListener() {} };
  const overlay = new WebGLParticleOverlay(canvas, assets, { kind: 'webgl2', gl, renderer: 'Apple GPU' }, { isMobile: true });
  assert.equal(overlay._totalParticles, MOBILE_MAX_GPU_PARTICLES);
  assert.equal(MOBILE_MAX_GPU_PARTICLES, 2048);

  // Idle render with 0 particles and clean canvas -> 0 clears, 0 draws!
  overlay.render(64, { drawFireball: true, drawShrapnel: true, drawThrust: true }, true);
  overlay.render(64, { drawFireball: true, drawShrapnel: true, drawThrust: true }, true);
  assert.equal(clears, 0);
  assert.equal(draws, 0);

  // Enqueue 1 particle -> draws once; expire -> clears once on transition back to idle, then 0 clears again!
  overlay.enqueue('fireball', 100, 100, 0, 0, 1, 1, 24);
  overlay.render(64, { drawFireball: true, drawShrapnel: true, drawThrust: true }, true);
  assert.equal(draws, 1);
  assert.equal(clears, 1);
  overlay._activeTicksLeft = 0;
  overlay.render(64, { drawFireball: true, drawShrapnel: true, drawThrust: true }, true);
  assert.equal(clears, 2);
  overlay.render(64, { drawFireball: true, drawShrapnel: true, drawThrust: true }, true);
  assert.equal(clears, 2, 'idle clean canvas must not clear on subsequent frames');
  overlay.destroy();
});

test('Regression: wrappedAdvanceMs exits mid-batch on modal/GPU exit & wires gpuEngine.setSpeed', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  let speedLog = [];
  const fakeGpu = {
    ready: true,
    lost: false,
    setActive() {},
    setSyncTicks() {},
    setSpeed(s) { speedLog.push(s); },
    uploadFromRocks() { return true; },
    packSubStep() {},
    commitSubSteps() {},
    renderFrame() {},
    readBackRocks: async () => [],
  };
  let mod = createEasyController({
    engine,
    gpuEngine: fakeGpu,
    settings: { ...EASY_DEFAULT_SETTINGS, gpuWgsl: true, gpuSpeed: 8 },
  });
  assert.equal(speedLog.at(-1), 8, 'constructor wires gpuEngine.setSpeed');
  mod.setSettings({ ...mod.getSettings(), gpuSpeed: 16 });
  assert.equal(speedLog.at(-1), 16, 'setSettings wires gpuEngine.setSpeed');

  const fakeGpu2 = { ...fakeGpu, setSpeed(s) { speedLog.push(`attached:${s}`); } };
  mod.attachGpuEngine(fakeGpu2);
  assert.equal(speedLog.at(-1), 'attached:16', 'attachGpuEngine wires gpuEngine.setSpeed');
  mod.attachGpuEngine(fakeGpu);

  engine.startNewGame();
  mod.toggle();
  assert.equal(mod.isGpuActive(), true);

  let stepCalls = 0;
  const origStep = engine.stepTick.bind(engine);
  engine.stepTick = () => {
    stepCalls++;
    if (stepCalls === 1) {
      engine.modalOpen = true; // Simulate modal opening on tick 1 of a 16-tick frame
    }
    return origStep();
  };
  const ran = engine.advanceMs(200);
  assert.equal(ran, 1, 'wrappedAdvanceMs must stop immediately once modalOpen becomes true mid-batch');
  assert.equal(stepCalls, 1);

  mod.destroy();
});

test('Regression: collapsed SCORE+ shows real initial ACC/wave & clears save status on wave change', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();
  engine.wave = 7;

  const dom = makeFakeScoreDom({ winWidth: 390, winHeight: 844 });
  dom.doc.body.classList.toggle('yaac-touch-portrait', true);
  const mod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });
  const findByClass = (root, cls) => {
    if (!root) return null;
    if (String(root.className || '').split(/\s+/).includes(cls)) return root;
    for (const ch of root.children || []) {
      const hit = findByClass(ch, cls);
      if (hit) return hit;
    }
    return null;
  };
  assert.equal(mod.isCollapsed(), true);
  const miniBar = findByClass(mod.dock, 'yaac-score-mini');
  const miniAcc = miniBar.children[0];
  const miniWave = miniBar.children[1];
  assert.equal(miniAcc.textContent, 'ACC 0%');
  assert.equal(miniWave.textContent, 'W7', 'collapsed init must reflect real live engine.wave');

  // Verify non-zero ACC on a fresh collapsed init when bullets have already fired & hit
  mod.destroy();
  const dom2 = makeFakeScoreDom({ winWidth: 390, winHeight: 844 });
  dom2.doc.body.classList.toggle('yaac-touch-portrait', true);
  const engine2 = new YaacEngine(assets, { instantTransitions: true });
  engine2.startNewGame();
  engine2.wave = 3;
  const mod2 = initUnboundedScoreMod({ engine: engine2, ui: dom2.ui, doc: dom2.doc, win: dom2.win, storage: null });
  const miniBar2 = findByClass(mod2.dock, 'yaac-score-mini');
  const miniAcc2 = miniBar2.children[0];
  const miniWave2 = miniBar2.children[1];
  assert.equal(miniAcc2.textContent, 'ACC 0%');
  assert.equal(miniWave2.textContent, 'W3', 'collapsed init reflects wave 3');
  const aW = engine2.spawnAlien(AlienKind.WIMPY, 200, 200, 0, 0);
  aW.hp = 1;
  engine2._spawnPlayerBullet(216, 184, 0, 0);
  engine2.stepTick();
  assert.equal(miniAcc2.textContent, 'ACC 100%');
  assert.equal(miniWave2.textContent, 'W3');

  // Expand to click Slot 1 Save, collapse, then advance wave -> save status must clear while collapsed!
  mod2.toggleBtn.dispatch('click');
  assert.equal(mod2.isCollapsed(), false);
  const saveGroup = mod2.statsEl.children[5];
  const saveBtn = saveGroup.children[2].children[0].children[2].children[0];
  const saveStatusEl = findByClass(mod2.dock, 'yaac-score-save-msg');
  saveBtn.dispatch('click');
  assert.match(saveStatusEl.textContent, /Saved S1/);

  mod2.toggleBtn.dispatch('click');
  assert.equal(mod2.isCollapsed(), true);
  engine2.wave = 4;
  mod2.controller.syncFromEngine();
  assert.equal(saveStatusEl.textContent, '', 'saveStatus must clear on wave change even while SCORE+ is collapsed');
  assert.equal(miniWave2.textContent, 'W4');

  mod2.destroy();
});
