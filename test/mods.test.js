import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import { MOD_REGISTRY, isModsDisabled, areModsEnabled, initMods } from '../mods/index.js';
import { shouldEnableTouchControls } from '../mods/touch-controls.js';
import {
  EASY_MAX_SETTINGS,
  createEasyController,
  initEasyButtonMod,
} from '../mods/easy-button.js';
import { GameState } from '../src/constants.js';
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
  assert.equal(MOD_REGISTRY.length, 2);
});

test('easy-button controller snapshots, maxes all good stats (preserving friction), and restores cleanly', async () => {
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
  const holdEvents = [];
  const ui = { syncHud: () => { hudSyncs++; } };
  const ctrl = createEasyController({
    engine,
    ui,
    onHoldChange: (held) => holdEvents.push(held),
  });

  // Press & hold with pointer 1.
  assert.equal(ctrl.beginHold(1, 'pointer'), true);
  assert.equal(ctrl.isActive(), true);
  assert.equal(hudSyncs, 1);
  assert.deepEqual(holdEvents, [true]);

  for (const [key, val] of Object.entries(EASY_MAX_SETTINGS)) {
    assert.equal(engine[key], val, `expected maxed ${key} === ${val}`);
  }
  assert.equal(engine.friction, 0.03, 'friction must remain untouched while EASY is held');

  // Step gameplay ticks while held: triple + side + tail firing & shielding keep pools full.
  engine.setAction('thrust', true);
  engine.setAction('fire', true);
  engine.setAction('shield', true);
  engine.stepTicks(5);
  assert.equal(engine.engCur, 100);
  assert.equal(engine.wpnCur, 100);
  assert.equal(engine.shlCur, 100);
  assert.ok(engine.bullets.length >= 6, 'triple + side + tail guns fire full volley');

  // Second concurrent pointer keeps EASY held until ALL pointers release.
  assert.equal(ctrl.beginHold(2, 'pointer'), true);
  assert.equal(ctrl.endHold(1, 'pointer'), false);
  assert.equal(ctrl.isActive(), true);

  // Final release restores exact saved snapshot (while keeping score/friction).
  assert.equal(ctrl.endHold(2, 'pointer'), true);
  assert.equal(ctrl.isActive(), false);
  assert.equal(hudSyncs, 2);
  assert.deepEqual(holdEvents, [true, false]);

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

  // Regression: wave advance, respawn, and pause/resume while held MUST keep hold active and restore on release.
  assert.equal(ctrl.beginHold(3, 'pointer'), true);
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
  assert.equal(ctrl.endHold(3, 'pointer'), true);
  assert.equal(ctrl.isActive(), false);
  assert.equal(engine.mainGuns, 2);
  assert.equal(engine.engMax, 65);
  assert.equal(engine.engCur, 42);
});

test('easy-button DOM mod handles release, blur, visibilitychange, new game reset, and ?nomods cleanly', async () => {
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
      textContent: '',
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
      setPointerCapture() {},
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
    PointerEvent: function PointerEvent() {},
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

  // 1) Hold -> maxed, window blur -> restored.
  mod.button.dispatch('pointerdown', { pointerId: 7 });
  assert.equal(mod.controller.isActive(), true);
  assert.equal(engine.mainGuns, 3);
  assert.equal(mod.button.getAttribute('aria-pressed'), 'true');

  for (const fn of winListeners.get('blur') || []) fn();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.mainGuns, 1);
  assert.equal(mod.button.getAttribute('aria-pressed'), 'false');

  // 2) Hold -> maxed, tab hidden (visibilitychange) -> restored.
  mod.button.dispatch('pointerdown', { pointerId: 8 });
  assert.equal(engine.sideGuns, true);
  doc.hidden = true;
  for (const fn of docListeners.get('visibilitychange') || []) fn();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.sideGuns, false);
  doc.hidden = false;

  // 3) Hold with customized prior state, startNewGame while held -> stale snapshot dropped, fresh defaults kept!
  engine.mainGuns = 2;
  engine.engMax = 75;
  mod.button.dispatch('pointerdown', { pointerId: 9 });
  assert.equal(engine.mainGuns, 3);
  engine.startNewGame();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.engMax, 50);
  // Late pointerup after New Game must NOT overwrite fresh game with old wave's 2/75 snapshot.
  mod.button.dispatch('pointerup', { pointerId: 9 });
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.engMax, 50);

  // 4) pointercancel also restores cleanly.
  mod.button.dispatch('pointerdown', { pointerId: 10 });
  assert.equal(engine.tailGun, true);
  mod.button.dispatch('pointercancel', { pointerId: 10 });
  assert.equal(engine.tailGun, false);

  // 5) Quick-save (exportSaveData) while EASY is held persists pre-hold snapshot, not maxed EASY stats.
  engine.engMax = 60;
  engine.mainGuns = 2;
  engine.sideGuns = true;
  engine.tailGun = false;
  mod.button.dispatch('pointerdown', { pointerId: 11 });
  assert.equal(engine.engMax, 100);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.tailGun, true);
  const exported = engine.exportSaveData();
  assert.equal(exported.engMax, 60);
  assert.equal(exported.mainGuns, 2);
  assert.equal(exported.sideGuns, true);
  assert.equal(exported.tailGun, false);
  mod.button.dispatch('pointerup', { pointerId: 11 });
  assert.equal(engine.engMax, 60);
  assert.equal(engine.mainGuns, 2);

  mod.destroy();
});
