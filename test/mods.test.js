import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { ASSET_MANIFEST, decodeWav } from '../src/assets.js';
import { SoundEngine } from '../src/audio.js';
import { Engine } from '../src/engine.js';
import { LightPool } from '../src/lights.js';
import { createRng, createSeededRandom } from '../src/math.js';
import { clientToScreen, parseOptions } from '../src/main.js';
import { HI_SCORE_KEY, createStorage } from '../src/storage.js';
import { STATE } from '../src/world.js';
import { initMods, isModsDisabled } from '../mods/index.js';
import { TouchInputController, detectTouchEnvironment } from '../mods/touch-controls.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, '..', 'data');

function readArrayBuffer(filePath) {
  const buf = fs.readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function createMemoryBacking() {
  const map = new Map();
  return {
    map,
    getItem(k) { return map.has(k) ? map.get(k) : null; },
    setItem(k, v) { map.set(k, String(v)); },
  };
}

let cachedSounds = null;
function loadAllSounds() {
  if (!cachedSounds) {
    cachedSounds = ASSET_MANIFEST.sounds.map((s) => ({
      name: s.name,
      wav: decodeWav(readArrayBuffer(path.join(DATA_DIR, s.file))),
    }));
  }
  const se = new SoundEngine({ createAudioContext: null });
  for (const s of cachedSounds) se.loadDecodedSound(s.name, s.wav);
  return se;
}

function makeEngine(seed = 12345, backing = createMemoryBacking()) {
  const engine = new Engine({
    sounds: loadAllSounds(),
    lights: new LightPool(),
    storage: createStorage(backing),
    rng: createRng(createSeededRandom(seed)),
  });
  engine.initialize();
  return { engine, backing };
}

function makeMockCanvas(rect) {
  return {
    getBoundingClientRect() {
      return rect;
    },
  };
}

test('parseOptions & mods/index: ?nomods and ?mods=0 disable mods cleanly', async () => {
  assert.equal(parseOptions('').mods, true);
  assert.equal(parseOptions('?nomods').mods, false);
  assert.equal(parseOptions('?nomods=1').mods, false);
  assert.equal(parseOptions('?mods=0').mods, false);
  assert.equal(parseOptions('?nomods=0').mods, true);

  assert.equal(isModsDisabled('?nomods'), true);
  assert.equal(isModsDisabled('?mods=0'), true);
  assert.equal(isModsDisabled('?touch=1'), false);

  let called = 0;
  const stubRegistry = [() => { called++; return { name: 'stub' }; }];
  assert.deepEqual(await initMods({ search: '?nomods' }, stubRegistry), []);
  assert.equal(called, 0);

  const loaded = await initMods({ search: '' }, stubRegistry);
  assert.equal(called, 1);
  assert.equal(loaded.length, 1);
  assert.equal(loaded[0].name, 'stub');
});

test('clientToScreen maps letterboxed/pillarboxed client coords and clamps when grabmouse=true', () => {
  const { engine } = makeEngine();
  // Mobile portrait 390x844 with centered 4:3 canvas (390x292 at y=276)
  const portraitCanvas = makeMockCanvas({ left: 0, top: 276, width: 390, height: 292 });
  const center = clientToScreen(portraitCanvas, engine, 195, 422);
  assert.ok(Math.abs(center.sx - 512) < 1);
  assert.ok(Math.abs(center.sy - 384) < 1);

  const clampedBelow = clientToScreen(portraitCanvas, engine, 195, 800);
  assert.equal(clampedBelow.sy, 767);
  const clampedAbove = clientToScreen(portraitCanvas, engine, -20, 100);
  assert.equal(clampedAbove.sx, 0);
  assert.equal(clampedAbove.sy, 0);
});

test('detectTouchEnvironment: zero UI on desktop mouse, auto-active on mobile/coarse, ?touch overrides', () => {
  // Desktop mouse browser
  assert.deepEqual(
    detectTouchEnvironment({ search: '', maxTouchPoints: 0, coarsePointer: false, finePointer: true, hasTouchEvent: false }),
    { initial: false, listenForTouch: false },
  );
  // Hybrid touchscreen laptop (mouse primary) stays clean until real touch
  assert.deepEqual(
    detectTouchEnvironment({ search: '', maxTouchPoints: 10, coarsePointer: false, finePointer: true, hasTouchEvent: true }),
    { initial: false, listenForTouch: true },
  );
  // Mobile phone / tablet
  assert.deepEqual(
    detectTouchEnvironment({ search: '', maxTouchPoints: 5, coarsePointer: true, finePointer: false, hasTouchEvent: true }),
    { initial: true, listenForTouch: false },
  );
  // Overrides
  assert.equal(detectTouchEnvironment({ search: '?touch=1', maxTouchPoints: 0, coarsePointer: false }).initial, true);
  assert.deepEqual(
    detectTouchEnvironment({ search: '?touch=0', maxTouchPoints: 5, coarsePointer: true, finePointer: false }),
    { initial: false, listenForTouch: false },
  );
});

test('TouchInputController: ultra-fast tap on INTRO starts game without wasting laser shot', () => {
  const { engine } = makeEngine();
  const canvas = makeMockCanvas({ left: 0, top: 0, width: 390, height: 292 });
  const ctrl = new TouchInputController({
    engine,
    clientToScreen: (cx, cy) => clientToScreen(canvas, engine, cx, cy),
  });

  assert.equal(engine.world.finished, STATE.INTRO);
  // Tap and release BEFORE any tick runs
  ctrl.handleTouchStart([{ identifier: 1, clientX: 195, clientY: 146, targetRole: 'aim' }]);
  ctrl.handleTouchEnd([{ identifier: 1, clientX: 195, clientY: 146 }]);
  assert.equal(engine.mouse.lbutton, true, 'intro tap latches fire across frame boundary');

  // Frame ticks once -> transitions INTRO -> STARTING_LEVEL
  ctrl.beforeFrame();
  engine.stepTicks(1);
  ctrl.afterFrame();

  assert.equal(engine.world.level, 1);
  assert.equal(engine.world.finished, STATE.STARTING_LEVEL);
  assert.equal(engine.mouse.lbutton, false, 'fire pulse released cleanly after leaving intro');
});

test('TouchInputController: simultaneous multi-touch aim + fire + thrust and 120Hz quick-tap latch', () => {
  const { engine } = makeEngine();
  const canvas = makeMockCanvas({ left: 0, top: 0, width: 1024, height: 768 });
  const ctrl = new TouchInputController({
    engine,
    clientToScreen: (cx, cy) => clientToScreen(canvas, engine, cx, cy),
  });

  // Start level 1 & advance past 1.0s intro banner
  engine.startLevel(1);
  engine.stepTicks(105);
  assert.equal(engine.world.finished, STATE.FINISH_NOT);
  const initialLaserCount = () =>
    engine.world.noncollidableObjects.filter((o) => o.ai && o.ai.kind === 'laser').length;
  assert.equal(initialLaserCount(), 0);

  // Quick tap on FIRE released before a 4ms sub-tick frame (120Hz ProMotion scenario)
  ctrl.handleTouchStart([{ identifier: 10, clientX: 900, clientY: 700, targetRole: 'fire' }]);
  ctrl.handleTouchEnd([{ identifier: 10, clientX: 900, clientY: 700 }]);
  ctrl.beforeFrame();
  engine.frame(0);
  engine.frame(4); // < 10ms -> no stepTick yet
  ctrl.afterFrame();
  assert.equal(engine.mouse.lbutton, true, 'fire pulse persists until a simulation tick consumes it');

  ctrl.beforeFrame();
  engine.frame(15); // >= 10ms -> stepTick runs!
  ctrl.afterFrame();
  assert.equal(initialLaserCount(), 2, 'twin laser fired from quick tap');
  assert.equal(engine.mouse.lbutton, false, 'fire pulse clears after tick consumed it');

  // Simultaneous multi-touch: aim (id=1) + thrust (id=2) + fire (id=3)
  ctrl.handleTouchStart([
    { identifier: 1, clientX: 768, clientY: 384, targetRole: 'aim' }, // right of center -> mouse.x ~ +256
    { identifier: 2, clientX: 60, clientY: 700, targetRole: 'thrust' },
    { identifier: 3, clientX: 950, clientY: 700, targetRole: 'fire' },
  ]);
  assert.equal(engine.mouse.lbutton, true);
  assert.equal(engine.mouse.rbutton, true);
  assert.equal(engine.mouse.x, 256);
  assert.equal(engine.mouse.y, 0);

  // Move aim while holding thrust & fire
  ctrl.handleTouchMove([{ identifier: 1, clientX: 512, clientY: 192 }]); // above center -> mouse.y ~ -192
  assert.equal(engine.mouse.x, 0);
  assert.equal(engine.mouse.y, -192);

  // Step a simulation frame while holding all 3 touches
  ctrl.beforeFrame();
  engine.frame(30);
  ctrl.afterFrame();
  assert.equal(engine.mouse.lbutton, true);
  assert.equal(engine.mouse.rbutton, true);

  // Release fire only -> thrust & aim remain active
  ctrl.handleTouchEnd([{ identifier: 3, clientX: 950, clientY: 700 }]);
  ctrl.beforeFrame();
  engine.frame(45);
  ctrl.afterFrame();
  assert.equal(engine.mouse.lbutton, false);
  assert.equal(engine.mouse.rbutton, true);
  assert.equal(ctrl.getSnapshot().aimActive, true);

  // Release thrust & aim -> idle
  ctrl.handleTouchEnd([
    { identifier: 2, clientX: 60, clientY: 700 },
    { identifier: 1, clientX: 512, clientY: 192 },
  ]);
  assert.equal(engine.mouse.rbutton, false);
  assert.equal(ctrl.getSnapshot().aimActive, false);
});

test('TouchInputController: ESC button & Game Over tap guard + hybrid physical mouse isolation', () => {
  const { engine, backing } = makeEngine();
  const canvas = makeMockCanvas({ left: 0, top: 0, width: 1024, height: 768 });
  const ctrl = new TouchInputController({
    engine,
    clientToScreen: (cx, cy) => clientToScreen(canvas, engine, cx, cy),
  });

  // Hybrid isolation: idle touch controller does NOT overwrite physical mouse button
  engine.setMouseButton(0, true);
  ctrl.beforeFrame();
  ctrl.afterFrame();
  assert.equal(engine.mouse.lbutton, true);
  engine.setMouseButton(0, false);

  // Game Over death-grace guard (< 0.5s ignores tap; >= 0.5s skips cleanly to INTRO)
  engine.startLevel(1);
  engine.stepTicks(105);
  engine.world.tScore = 750;
  engine.world.triggerGameOver();
  assert.equal(engine.world.finished, STATE.FINISHING_GAMEOVER);

  ctrl.handleTouchStart([{ identifier: 1, clientX: 200, clientY: 200, targetRole: 'aim' }]);
  ctrl.handleTouchEnd([{ identifier: 1, clientX: 200, clientY: 200 }]);
  assert.equal(engine.world.finished, STATE.FINISHING_GAMEOVER, 'ignores accidental tap < 0.5s after death');

  engine.stepTicks(60); // leveldemo >= 0.6
  ctrl.handleTouchStart([{ identifier: 2, clientX: 200, clientY: 200, targetRole: 'aim' }]);
  ctrl.handleTouchEnd([{ identifier: 2, clientX: 200, clientY: 200 }]);
  assert.equal(engine.world.finished, STATE.INTRO);
  assert.equal(engine.world.hiScore, 750);
  assert.equal(backing.getItem(HI_SCORE_KEY), '750');

  // ESC button during active level returns to INTRO and persists score
  engine.startLevel(1);
  engine.stepTicks(105);
  engine.world.tScore = 1200;
  ctrl.handleTouchStart([{ identifier: 3, clientX: 30, clientY: 30, targetRole: 'esc' }]);
  ctrl.handleTouchEnd([{ identifier: 3, clientX: 30, clientY: 30 }]);
  assert.equal(engine.world.finished, STATE.INTRO);
  assert.equal(engine.world.hiScore, 1200);
  assert.equal(backing.getItem(HI_SCORE_KEY), '1200');
});
