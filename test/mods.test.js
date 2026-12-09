import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import { MOD_REGISTRY, isModsDisabled, areModsEnabled, initMods } from '../mods/index.js';
import { shouldEnableTouchControls } from '../mods/touch-controls.js';
import {
  EASY_ACTIONS,
  EASY_MAX_SETTINGS,
  createEasyController,
  initEasyButtonMod,
} from '../mods/easy-button.js';
import {
  FLOATS_PER_VERTEX,
  buildShipMesh,
  buildShieldBubbleMesh,
  buildAlienMesh,
  buildRockMesh,
  buildBonusMesh,
  buildBulletMesh,
  buildFireballMesh,
} from '../mods/pbr-meshes.js';
import {
  PBR_STORAGE_KEY,
  CAMERA_Z,
  isActivePlayfieldState,
  parsePbrSetting,
  entityToWorldCenter,
  createEntityStateTracker,
  createPlayfieldProjMatrix,
  composeModelMatrix,
  initPbrModeMod,
} from '../mods/pbr-mode.js';
import {
  MAX_POINT_LIGHTS,
  PBR_VERT_SRC,
  PBR_FRAG_SRC,
  PARTICLE_VERT_SRC,
  PARTICLE_FRAG_SRC,
} from '../mods/pbr-shaders.js';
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

  // Step gameplay ticks while held WITHOUT manual fire/shield/spinCW:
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

  // Second concurrent pointer keeps EASY held until ALL pointers release.
  assert.equal(ctrl.beginHold(2, 'pointer'), true);
  assert.equal(ctrl.endHold(1, 'pointer'), false);
  assert.equal(ctrl.isActive(), true);

  // Final release restores exact saved snapshot and cleanly disengages EASY virtual inputs
  // without breaking concurrent manual thrust.
  assert.equal(ctrl.endHold(2, 'pointer'), true);
  assert.equal(ctrl.isActive(), false);
  assert.equal(hudSyncs, 2);
  assert.deepEqual(holdEvents, [true, false]);
  for (const action of EASY_ACTIONS) {
    assert.equal(engine.input[action].held, false, `EASY ${action} must disengage on release`);
    assert.equal(engine.input[action].edge, false, `EASY ${action} edge must clear on release`);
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

  const dirAfterRelease = engine.ship.dir;
  const bulletsAfterRelease = engine.bullets.length;
  engine.stepTicks(2);
  assert.equal(engine.ship.shieldOn, false, 'shield must turn off after EASY release');
  assert.equal(engine.ship.dir, dirAfterRelease, 'CW spin must stop after EASY release');
  assert.ok(engine.bullets.length <= bulletsAfterRelease, 'firing must stop after EASY release');

  // Regression: wave advance, respawn, and pause/resume while held MUST keep hold active and restore on release.
  const preHoldEngCur = engine.engCur;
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
  assert.equal(engine.engCur, preHoldEngCur);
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

  const ctrl = createEasyController({ engine });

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

  assert.equal(ctrl.beginHold(1, 'pointer'), true);
  engine.stepTicks(1);

  assert.equal(engine.ship.alive, true, 'maxed shield must protect Sparky from rock + alien collision');
  assert.equal(engine.shipDead, false);
  assert.equal(engine.ship.shieldOn, true);
  assert.equal(engine.shlCur, 100);
  assert.equal(engine.score, 25, 'Destructo Shield destroys overlapping 64-rock (+25)');
  assert.ok(engine.rocks.some((r) => r.size === 48), '64-rock splits into 48-children');
  assert.equal(alien.hp, 0, 'Destructo Shield destroys overlapping alien');
  assert.ok(alien.vx !== -2 || alien.vy !== 1, 'Repulsor Shield bounces colliding alien velocity');

  // Negative bonus pickups while holding EASY cannot downgrade maxed stats.
  engine.applyBonusPickup(BonusKind.SHIELD, { extraShip: false, choice: 2 }); // Normal Shields
  engine.applyBonusPickup(BonusKind.SHIELD, { extraShip: false, choice: 5 }); // Normal Shield Rate
  engine.applyBonusPickup(BonusKind.WEAPON, { extraShip: false, choice: 1 }); // Single Fire
  engine.stepTicks(1);
  assert.equal(engine.destructoShield, true);
  assert.equal(engine.shlRate, 9);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.shlCur, 100);
  assert.equal(engine.wpnCur, 100);

  // Release EASY and verify clean stop.
  assert.equal(ctrl.endHold(1, 'pointer'), true);
  assert.equal(engine.destructoShield, false);
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);

  // Concurrent manual input composition:
  // 1) Manual fire held BEFORE EASY -> remains held after EASY release until manual release.
  engine.setAction('fire', true);
  assert.equal(ctrl.beginHold(2, 'pointer'), true);
  engine.stepTicks(1);
  assert.equal(engine.input.fire.held, true);
  assert.equal(engine.input.shield.held, true);
  assert.equal(engine.input.spinCW.held, true);
  assert.equal(ctrl.endHold(2, 'pointer'), true);
  assert.equal(engine.input.fire.held, true, 'pre-existing manual fire must remain held');
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.spinCW.held, false);
  engine.setAction('fire', false);
  assert.equal(engine.input.fire.held, false);

  // 2) Manual fire pressed & released WHILE holding EASY -> EASY stays firing until EASY release.
  assert.equal(ctrl.beginHold(3, 'pointer'), true);
  engine.setAction('fire', true);
  engine.setAction('fire', false);
  assert.equal(engine.input.fire.held, true, 'releasing manual fire during EASY hold keeps EASY firing');
  assert.equal(ctrl.endHold(3, 'pointer'), true);
  assert.equal(engine.input.fire.held, false, 'releasing EASY disengages fire cleanly');

  // 3) RESPAWN clears engine input, and EASY re-engages immediately on next PLAYING tick.
  engine._setState(GameState.RESPAWN);
  assert.equal(ctrl.beginHold(4, 'pointer'), true);
  engine.stepTicks(1); // runs RESPAWN -> clearInput() -> PLAYING -> re-engages EASY
  assert.equal(engine.state, GameState.PLAYING);
  assert.equal(engine.input.shield.held, true);
  assert.equal(engine.input.fire.held, true);
  assert.equal(engine.input.spinCW.held, true);
  assert.equal(ctrl.endHold(4, 'pointer'), true);
  ctrl.destroy();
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

  // 1) Hold -> maxed & virtual inputs engaged, window blur -> restored & disengaged.
  mod.button.dispatch('pointerdown', { pointerId: 7 });
  assert.equal(mod.controller.isActive(), true);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.input.shield.held, true);
  assert.equal(engine.input.fire.held, true);
  assert.equal(engine.input.spinCW.held, true);
  assert.equal(mod.button.getAttribute('aria-pressed'), 'true');

  for (const fn of winListeners.get('blur') || []) fn();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);
  assert.equal(mod.button.getAttribute('aria-pressed'), 'false');

  // 2) Hold -> maxed, tab hidden (visibilitychange) -> restored & disengaged.
  mod.button.dispatch('pointerdown', { pointerId: 8 });
  assert.equal(engine.sideGuns, true);
  assert.equal(engine.input.fire.held, true);
  doc.hidden = true;
  for (const fn of docListeners.get('visibilitychange') || []) fn();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.sideGuns, false);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);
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
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);
  // Late pointerup after New Game must NOT overwrite fresh game with old wave's 2/75 snapshot.
  mod.button.dispatch('pointerup', { pointerId: 9 });
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.engMax, 50);

  // 4) pointercancel & openModal also restore and disengage cleanly.
  mod.button.dispatch('pointerdown', { pointerId: 10 });
  assert.equal(engine.tailGun, true);
  assert.equal(engine.input.spinCW.held, true);
  mod.button.dispatch('pointercancel', { pointerId: 10 });
  assert.equal(engine.tailGun, false);
  assert.equal(engine.input.spinCW.held, false);

  mod.button.dispatch('pointerdown', { pointerId: 12 });
  assert.equal(engine.input.shield.held, true);
  ui.openModal();
  assert.equal(mod.controller.isActive(), false);
  assert.equal(engine.input.shield.held, false);
  assert.equal(engine.input.fire.held, false);
  assert.equal(engine.input.spinCW.held, false);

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

test('pbr-meshes builds watertight finite 3D PBR geometry for ship, shield, 3 aliens, 8 rocks, 3 gems, bullets, and fireball', () => {
  const assertMeshValid = (mesh, label, minTris = 8, maxRadius = 20) => {
    assert.ok(mesh.vertices instanceof Float32Array, `${label} vertices Float32Array`);
    assert.ok(mesh.indices instanceof Uint16Array, `${label} indices Uint16Array`);
    assert.ok(mesh.triangleCount >= minTris, `${label} tris (${mesh.triangleCount}) >= ${minTris}`);
    assert.ok(mesh.vertexCount < 65536, `${label} vertexCount fits Uint16`);
    assert.ok(mesh.boundingRadius > 0 && mesh.boundingRadius <= maxRadius, `${label} radius ${mesh.boundingRadius} <= ${maxRadius}`);
    for (let i = 0; i < mesh.vertices.length; i++) {
      assert.ok(Number.isFinite(mesh.vertices[i]), `${label} vertex float ${i} finite`);
    }
    for (let i = 0; i < mesh.vertices.length; i += FLOATS_PER_VERTEX) {
      const nLen = Math.hypot(mesh.vertices[i + 3], mesh.vertices[i + 4], mesh.vertices[i + 5]);
      assert.ok(Math.abs(nLen - 1) < 0.02, `${label} normal unit length ${nLen}`);
      assert.ok(mesh.vertices[i + 9] >= 0 && mesh.vertices[i + 9] <= 1, `${label} metallic in [0,1]`);
      assert.ok(mesh.vertices[i + 10] > 0 && mesh.vertices[i + 10] <= 1, `${label} roughness in (0,1]`);
    }
    for (let i = 0; i < mesh.indices.length; i++) {
      assert.ok(mesh.indices[i] < mesh.vertexCount, `${label} index in range`);
    }
  };

  const shipNormal = buildShipMesh({ shielded: false });
  const shipShielded = buildShipMesh({ shielded: true });
  const shieldBubble = buildShieldBubbleMesh();
  assertMeshValid(shipNormal, 'shipNormal', 60, 17);
  assertMeshValid(shipShielded, 'shipShielded', 60, 17);
  assertMeshValid(shieldBubble, 'shieldBubble', 200, 16.5);

  for (const kind of [AlienKind.WIMPY, AlienKind.HEFTY, AlienKind.MINER]) {
    assertMeshValid(buildAlienMesh(kind), `alien_${kind}`, 40, 17);
  }

  for (let rs = 0; rs < 8; rs++) {
    assertMeshValid(buildRockMesh(rs), `rockSet_${rs}`, 60, 1.2);
  }

  for (const bk of [BonusKind.ENGINE, BonusKind.WEAPON, BonusKind.SHIELD]) {
    assertMeshValid(buildBonusMesh(bk), `bonus_${bk}`, 24, 12.5);
  }

  for (const kind of ['player', 'alienPlasma', 'alienMine', 'firebolt']) {
    assertMeshValid(buildBulletMesh(kind), `bullet_${kind}`, 12, 5.0);
  }

  assertMeshValid(buildFireballMesh(), 'fireball', 100, 12.5);
});

test('pbr-mode camera projection maps z=0 1:1 to 500x400 playfield and shaders/settings validate', () => {
  assert.match(PBR_FRAG_SRC, /distributionGGX/);
  assert.match(PBR_FRAG_SRC, /fresnelSchlick/);
  assert.match(PBR_FRAG_SRC, /acesToneMap/);
  assert.match(PBR_FRAG_SRC, new RegExp(`u_ptPos\\[${MAX_POINT_LIGHTS}\\]`));
  assert.match(PBR_VERT_SRC, /u_normalMat/);
  assert.match(PARTICLE_VERT_SRC, /gl_PointSize/);
  assert.match(PARTICLE_FRAG_SRC, /gl_PointCoord/);

  // Exact center & corners check for createPlayfieldProjMatrix at z = 0
  const proj = createPlayfieldProjMatrix();
  const projectNdc = (wx, wy, wz = 0) => {
    const cx = proj[0] * wx + proj[4] * wy + proj[8] * wz + proj[12];
    const cy = proj[1] * wx + proj[5] * wy + proj[9] * wz + proj[13];
    const cw = proj[3] * wx + proj[7] * wy + proj[11] * wz + proj[15];
    return [cx / cw, cy / cw];
  };
  const [nxC, nyC] = projectNdc(250, 200, 0);
  assert.ok(Math.abs(nxC) < 1e-6 && Math.abs(nyC) < 1e-6, 'playfield center maps to (0, 0)');
  const [nxTL, nyTL] = projectNdc(0, 400, 0);
  assert.ok(Math.abs(nxTL + 1) < 1e-5 && Math.abs(nyTL - 1) < 1e-5, 'top-left maps to (-1, +1)');
  const [nxBR, nyBR] = projectNdc(500, 0, 0);
  assert.ok(Math.abs(nxBR - 1) < 1e-5 && Math.abs(nyBR + 1) < 1e-5, 'bottom-right maps to (+1, -1)');
  assert.equal(CAMERA_Z, 900);

  // Fastgraph ship spawn (ix=234, iy=216, size=32) -> center (250, 199, 0)
  const [sx, sy, sz] = entityToWorldCenter(234, 216, 32);
  assert.deepEqual([sx, sy, sz], [250, 199, 0]);

  const { model, normalMat } = composeModelMatrix(250, 200, 0, 0.3, -0.2, 1.1, 28);
  assert.equal(model[12], 250);
  assert.equal(model[13], 200);
  // normalMat column 0 must remain unit length even with scale=28
  const col0Len = Math.hypot(normalMat[0], normalMat[1], normalMat[2]);
  assert.ok(Math.abs(col0Len - 1) < 1e-6);

  const storeMap = new Map();
  const storage = {
    getItem: (k) => (storeMap.has(k) ? storeMap.get(k) : null),
    setItem: (k, v) => { storeMap.set(k, String(v)); },
  };
  assert.equal(parsePbrSetting({ search: '', storage }), true);
  assert.equal(parsePbrSetting({ search: '?3d=0', storage }), false);
  assert.equal(parsePbrSetting({ search: '?pbr=false', storage }), false);
  storage.setItem(PBR_STORAGE_KEY, '0');
  assert.equal(parsePbrSetting({ search: '', storage }), false);
  assert.equal(parsePbrSetting({ search: '?3d=1', storage }), true);

  assert.equal(isActivePlayfieldState(GameState.TITLE), false);
  assert.equal(isActivePlayfieldState(GameState.PLAYING), true);
  assert.equal(isActivePlayfieldState(GameState.PAUSED), true);

  // Unwrapped rock tumble continuity across r.frame = 32 -> 1 and WeakMap seed stability after compaction
  const tracker = createEntityStateTracker();
  const rockA = { size: 64, frame: 31 };
  const rockB = { size: 48, frame: 32 };
  const rocks = [rockA, rockB];

  const a0 = tracker.getRockPhaseAndSeed(rocks[0]);
  const b0 = tracker.getRockPhaseAndSeed(rocks[1]);
  assert.notEqual(a0.seed, b0.seed);

  // Step rockB forward across wraparound 32 -> 1; phase must advance by +2π/32 with zero snap!
  rockB.frame = 1;
  const b1 = tracker.getRockPhaseAndSeed(rockB);
  const stepRad = (Math.PI * 2) / 32;
  assert.ok(Math.abs((b1.phase - b0.phase) - stepRad) < 1e-9, '32->1 wrap advances smoothly by +1 step');
  // Reverse wrap 1 -> 32 also stays continuous (-1 step)
  rockB.frame = 32;
  const b2 = tracker.getRockPhaseAndSeed(rockB);
  assert.ok(Math.abs((b2.phase - b1.phase) + stepRad) < 1e-9, '1->32 reverse wrap steps smoothly by -1');

  // Removing rockA via compaction (rocks.shift()) must leave rockB's seed & phase completely unchanged!
  rocks.shift();
  const bAfterCompact = tracker.getRockPhaseAndSeed(rocks[0]);
  assert.equal(bAfterCompact.seed, b0.seed);
  assert.equal(bAfterCompact.phase, b2.phase);
});

test('pbr-mode DOM lifecycle mounts [3D] toggle without innerHTML, keeps canvas clickable, handles contextlost, and cleans up', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });

  const makeMockEl = (tag) => {
    const listeners = new Map();
    const classes = new Set();
    const attrs = new Map();
    const children = [];
    const element = {
      tagName: tag.toUpperCase(),
      id: '',
      type: '',
      className: '',
      innerHTML: '',
      title: '',
      width: 500,
      height: 400,
      style: {},
      children,
      blurred: false,
      classList: {
        toggle: (c, force) => {
          const on = force === undefined ? !classes.has(c) : Boolean(force);
          if (on) classes.add(c);
          else classes.delete(c);
          return on;
        },
        contains: (c) => classes.has(c),
      },
      setAttribute: (k, v) => attrs.set(k, String(v)),
      getAttribute: (k) => attrs.get(k) ?? null,
      appendChild: (c) => { children.push(c); c.parentNode = element; return c; },
      remove: () => {
        if (element.parentNode) {
          const idx = element.parentNode.children.indexOf(element);
          if (idx >= 0) element.parentNode.children.splice(idx, 1);
        }
      },
      addEventListener: (ev, fn) => {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      removeEventListener: (ev, fn) => {
        const arr = listeners.get(ev);
        if (arr) {
          const idx = arr.indexOf(fn);
          if (idx >= 0) arr.splice(idx, 1);
        }
      },
      dispatch: (ev, data = {}) => {
        const event = {
          defaultPrevented: false,
          preventDefault() { this.defaultPrevented = true; },
          ...data,
        };
        for (const fn of [...(listeners.get(ev) || [])]) fn(event);
        return event;
      },
      blur: () => { element.blurred = true; },
      getContext: () => null, // Simulate headless Node without WebGL -> safe stock fallback
    };
    return element;
  };

  const doc = {
    head: makeMockEl('head'),
    createElement: (tag) => makeMockEl(tag),
  };
  const menuBar = makeMockEl('div');
  const playfieldWrap = makeMockEl('div');
  const canvas = makeMockEl('canvas');
  let stockRenders = 0;
  const ui = {
    menuBar,
    playfieldWrap,
    canvas,
    playfieldW: 500,
    playfieldH: 400,
    render: () => { stockRenders++; },
    syncHud: () => {},
  };
  const storeMap = new Map();
  const storage = {
    getItem: (k) => (storeMap.has(k) ? storeMap.get(k) : null),
    setItem: (k, v) => { storeMap.set(k, String(v)); },
  };
  const win = { devicePixelRatio: 2, localStorage: storage };

  engine.stepTick();
  const mod = initPbrModeMod({ engine, ui, search: '', doc, win, storage });
  assert.equal(mod.id, 'pbr-3d-mode');
  assert.equal(mod.isPreferenceEnabled(), true);
  assert.equal(menuBar.children.length, 1);
  assert.equal(playfieldWrap.children.length, 1);
  assert.equal(mod.toggleButton.id, 'btn-pbr-toggle');
  assert.equal(mod.toggleButton.innerHTML, '');
  assert.equal(mod.toggleButton.children.length, 2);
  assert.equal(mod.toggleButton.children[1].textContent, '3D');
  assert.notEqual(canvas.style.visibility, 'hidden');
  assert.ok(stockRenders >= 1);

  mod.toggleButton.dispatch('click');
  assert.equal(mod.isPreferenceEnabled(), false);
  assert.equal(storeMap.get(PBR_STORAGE_KEY), '0');
  assert.equal(mod.toggleButton.blurred, true);

  mod.toggleButton.dispatch('click');
  assert.equal(mod.isPreferenceEnabled(), true);
  assert.equal(storeMap.get(PBR_STORAGE_KEY), '1');

  const prevRenders = stockRenders;
  const lostEv = mod.glCanvas.dispatch('webglcontextlost');
  assert.equal(lostEv.defaultPrevented, true);
  assert.equal(mod.isEnabled(), false);
  assert.ok(stockRenders > prevRenders);

  mod.destroy();
  assert.equal(menuBar.children.length, 0);
  assert.equal(playfieldWrap.children.length, 0);
  assert.equal(doc.head.children.length, 0);
});
