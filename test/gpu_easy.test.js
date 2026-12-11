import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import {
  BULLET_DEAD_TABLE_LEN,
  BULLET_GRID_COLS,
  BULLET_GRID_ROWS,
  COMPACT_ROCKS_WGSL,
  COUNTERS_U32,
  DEFAULT_GPU_SPEED,
  DEFAULT_GPU_SYNC_TICKS,
  EASY_ATLAS_H,
  EASY_ATLAS_W,
  FINALIZE_TICK_WGSL,
  MAX_GPU_BULLETS,
  MAX_GPU_SPEED,
  MOBILE_DEFAULT_GPU_SYNC_TICKS,
  MOBILE_GPU_SHRAPNEL_CAP,
  MOBILE_MAX_RENDER_ROCKS,
  PREPARE_DISPATCH_WGSL,
  RENDER_EASY_WGSL,
  ROCK_STRIDE_BYTES,
  SHRAPNEL_STRIDE_BYTES,
  SPAWN_WAVE_WGSL,
  STEP_BULLETS_U32_OFFSET,
  STEP_EASY_WGSL,
  STEP_UNIFORM_HEADER_U32S,
  addCarrySafeScore,
  buildBulletBitmaskGrid,
  computeWaveRockCount,
  cpuStepEasyReference,
  createSyncScheduler,
  foldCounterBlock,
  packEasySpriteAtlasRgba,
  readPackedRock8,
  sanitizeGpuSpeed,
  sanitizeSyncTicks,
  writePackedRock8,
} from '../mods/gpu-easy-shaders.js';
import { STEP_UNIFORM_STRIDE, WebGPUEasyEngine, probeWebGPUAvailability } from '../mods/gpu-easy.js';
import {
  EASY_DEFAULT_SETTINGS,
  EASY_SETTINGS_STORAGE_KEY,
  createEasyController,
  initEasyButtonMod,
  sanitizeEasySettings,
} from '../mods/easy-button.js';
import { createUnboundedScoreController } from '../mods/unbounded-score.js';
import { GameState, ROCK_TIERS } from '../src/constants.js';
import { loadGraphicsAssets } from '../src/assets.js';
import { YaacEngine } from '../src/engine.js';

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

function makeFakeDom() {
  const makeEl = (tag) => {
    const listeners = new Map();
    const attrs = new Map();
    const classes = new Set();
    let hidden = false;
    const node = {
      tagName: String(tag).toUpperCase(),
      id: '',
      style: {},
      children: [],
      textContent: '',
      title: '',
      checked: false,
      disabled: false,
      value: '',
      type: '',
      blurred: 0,
      get hidden() { return hidden; },
      set hidden(v) { hidden = Boolean(v); },
      classList: {
        add: (...names) => names.forEach((n) => classes.add(n)),
        remove: (...names) => names.forEach((n) => classes.delete(n)),
        toggle: (n, force) => {
          if (force === undefined) {
            if (classes.has(n)) classes.delete(n); else classes.add(n);
            return classes.has(n);
          }
          if (force) classes.add(n); else classes.delete(n);
          return Boolean(force);
        },
        contains: (n) => classes.has(n),
      },
      appendChild(c) { this.children.push(c); return c; },
      append(...cs) { this.children.push(...cs); },
      remove() {},
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k) ?? null; },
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
      dispatch(ev, evtObj = {}) {
        const e = { preventDefault() {}, stopPropagation() {}, target: node, ...evtObj };
        for (const fn of [...(listeners.get(ev) || [])]) fn(e);
      },
      blur() { this.blurred++; },
      getBoundingClientRect: () => ({ left: 100, top: 80, right: 600, bottom: 480, width: 500, height: 400 }),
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

  const head = makeEl('head');
  const body = makeEl('body');
  const desktop = makeEl('div');
  const windowEl = makeEl('div');
  const gpuEasyCanvas = makeEl('canvas');
  gpuEasyCanvas.hidden = true;

  const doc = {
    head,
    body,
    hidden: false,
    createElement: makeEl,
    getElementById: () => null,
    querySelector: () => null,
    addEventListener() {},
    removeEventListener() {},
  };
  const win = {
    innerWidth: 1280,
    innerHeight: 860,
    addEventListener() {},
    removeEventListener() {},
  };
  const ui = {
    desktop,
    windowEl,
    gpuEasyCanvas,
    playfieldW: 500,
    maximized: false,
    _gpuEasyHook: null,
    setGpuEasyHook(h) { this._gpuEasyHook = h || null; },
    fitToViewport() {},
    render() {},
    syncHud() {},
    syncMenuStates() {},
    openModal() {},
  };
  return { doc, win, ui };
}

function makeMockGpuEngine() {
  let syncTicks = DEFAULT_GPU_SYNC_TICKS;
  let scheduler = createSyncScheduler({ syncIntervalTicks: syncTicks });
  const mock = {
    ready: true,
    lost: false,
    active: false,
    currentWave: 1,
    lastKnownRocksAlive: 0,
    rocks: [],
    spawnCalls: [],
    uploadCalls: [],
    stepCalls: 0,
    renderCalls: 0,
    readBackCalls: 0,
    onCounterSync: null,
    onWaveCleared: null,
    onDeviceLost: null,
    setSyncTicks(n) {
      syncTicks = sanitizeSyncTicks(n);
      scheduler.setIntervalTicks(syncTicks);
      return syncTicks;
    },
    getSyncTicks: () => syncTicks,
    setActive(v) {
      mock.active = Boolean(v && mock.ready && !mock.lost);
      return mock.active;
    },
    spawnWave(wave) {
      mock.currentWave = wave;
      const count = computeWaveRockCount(wave);
      mock.lastKnownRocksAlive = count;
      mock.rocks = [];
      mock.spawnCalls.push({ wave, count });
      scheduler.onWaveReset();
      return true;
    },
    uploadFromRocks(rocks, wave) {
      mock.currentWave = wave;
      mock.rocks = (rocks || []).filter((r) => r && !r.dead).map((r) => ({ ...r }));
      mock.lastKnownRocksAlive = mock.rocks.length;
      mock.uploadCalls.push({ wave, count: mock.rocks.length });
      scheduler.onWaveReset();
      return true;
    },
    stepTick() {
      mock.stepCalls++;
    },
    renderFrame() {
      mock.renderCalls++;
    },
    emitFakeSync({ deltaScore = 250n, k64 = 0, k48 = 0, k32 = 0, k24 = 1, bulletKills = 1, shieldKills = 0, bulletsHit = 1, rocksAlive = 5 } = {}) {
      mock.lastKnownRocksAlive = rocksAlive;
      const u32 = new Uint32Array(COUNTERS_U32);
      const lo = Number(deltaScore & 0xFFFFFFFFn) >>> 0;
      const hi = Number((deltaScore >> 32n) & 0xFFFFFFFFn) >>> 0;
      u32[0] = lo;
      u32[1] = hi;
      u32[2] = k64;
      u32[3] = k48;
      u32[4] = k32;
      u32[5] = k24;
      u32[6] = bulletKills;
      u32[7] = shieldKills;
      u32[8] = bulletsHit;
      u32[13] = rocksAlive;
      const folded = foldCounterBlock(u32);
      mock.onCounterSync?.(folded, mock.currentWave);
      if (rocksAlive === 0 && mock.active) {
        mock.onWaveCleared?.(mock.currentWave);
      }
      return folded;
    },
    async flushSync() {
      return mock.emitFakeSync({ deltaScore: 1900n, k64: 1, k48: 1, k32: 2, k24: 6, bulletKills: 10, bulletsHit: 10, rocksAlive: 4 });
    },
    async readBackRocks() {
      mock.readBackCalls++;
      return mock.rocks.length > 0 ? mock.rocks : [
        {
          kind: 'rock',
          size: 48,
          x: 110,
          y: 120,
          ix: 110,
          iy: 120,
          vx: 1.5,
          vy: -1.0,
          width: 48,
          height: 48,
          radius: ROCK_TIERS[48].radius,
          mass: ROCK_TIERS[48].mass,
          hasFriction: false,
          frame: 1,
          spin: 1,
          dead: false,
        },
      ];
    },
    triggerDeviceLost() {
      mock.lost = true;
      mock.ready = false;
      mock.active = false;
      mock.onDeviceLost?.({ reason: 'destroyed' });
    },
    destroy() {
      mock.active = false;
      mock.ready = false;
    },
  };
  return mock;
}

test('gpu-easy WGSL shader sources & binary strides are well-formed', () => {
  assert.equal(ROCK_STRIDE_BYTES, 8);
  assert.equal(SHRAPNEL_STRIDE_BYTES, 24);
  assert.equal(MOBILE_MAX_RENDER_ROCKS, 1536);
  for (const [name, wgsl] of [
    ['PREPARE_DISPATCH_WGSL', PREPARE_DISPATCH_WGSL],
    ['COMPACT_ROCKS_WGSL', COMPACT_ROCKS_WGSL],
    ['FINALIZE_TICK_WGSL', FINALIZE_TICK_WGSL],
    ['SPAWN_WAVE_WGSL', SPAWN_WAVE_WGSL],
    ['STEP_EASY_WGSL', STEP_EASY_WGSL],
    ['RENDER_EASY_WGSL', RENDER_EASY_WGSL],
  ]) {
    assert.ok(typeof wgsl === 'string' && wgsl.length > 100, `${name} must be non-empty`);
    assert.ok(wgsl.includes('fn '), `${name} must declare WGSL entrypoints`);
  }
  assert.ok(STEP_EASY_WGSL.includes('workgroupBarrier'), 'step_easy.wgsl must use workgroup barriers');
  assert.ok(STEP_EASY_WGSL.includes('atomicAdd'), 'step_easy.wgsl must perform atomic accumulation');
  assert.ok(STEP_EASY_WGSL.includes('wg_any_hit'), 'step_easy.wgsl must support early-exit wg_any_hit');
  assert.ok(STEP_EASY_WGSL.includes('bullet_grid'), 'step_easy.wgsl must sample 16x13 bullet_grid');
  assert.ok(STEP_EASY_WGSL.includes('countTrailingZeros'), 'step_easy.wgsl must iterate bitmask with tzcnt');
  assert.ok(RENDER_EASY_WGSL.includes('draw_ship_bullet') || RENDER_EASY_WGSL.includes('pass_kind'), 'render_easy.wgsl must dispatch entity passes');
  assert.ok(RENDER_EASY_WGSL.includes('@group(0) @binding(1) var<uniform> gpuState: RenderGpuState;'));
  assert.ok(!RENDER_EASY_WGSL.includes('@binding(4) var<storage'), 'RENDER_EASY_WGSL must stay within 2 vertex storage buffers');
  assert.equal(sanitizeSyncTicks('bad'), DEFAULT_GPU_SYNC_TICKS);
  assert.equal(sanitizeSyncTicks(0), 1);
  assert.equal(sanitizeSyncTicks(5000), 1000);
  assert.equal(sanitizeSyncTicks('25'), 25);
  assert.equal(sanitizeGpuSpeed('bad'), DEFAULT_GPU_SPEED);
  assert.equal(sanitizeGpuSpeed(3), DEFAULT_GPU_SPEED);
  assert.equal(sanitizeGpuSpeed('16'), 16);

  // Verify 8-byte Rock encode/decode round-trip across all sizes, spins, frames, tombstones, wraps, and velocities.
  const u32 = new Uint32Array(16);
  const cases = [
    { x: 123.5, y: 245.25, vx: -12.75, vy: 8.5, size: 64, frame: 1, spin: -1, dead: false },
    { x: 499.0, y: 1.0, vx: 24.0, vy: -24.0, size: 48, frame: 16, spin: 1, dead: true },
    { x: 0.25, y: 399.75, vx: 0, vy: 0, size: 32, frame: 7, spin: 0, dead: false },
    { x: 250.125, y: 200.5, vx: 3.125, vy: -6.25, size: 24, frame: 32, spin: 1, dead: true },
  ];
  cases.forEach((c, idx) => {
    writePackedRock8(u32, idx, c.x, c.y, c.vx, c.vy, c.size, c.frame, c.spin, c.dead);
    const out = readPackedRock8(u32, idx);
    assert.ok(Math.abs(out.x - ((c.x + 500) % 500)) < 0.01);
    assert.ok(Math.abs(out.vy - c.vy) < 0.04);
    assert.ok(Math.abs(out.vx - c.vx) < 0.04);
    assert.equal(out.size, c.size);
    assert.equal(out.frame, c.frame);
    assert.equal(out.spin, c.spin);
    assert.equal(out.dead, c.dead);
  });
});

test('computeWaveRockCount, carry-safe 64-bit counters, and sync scheduler double-buffering', () => {
  // Wave rock counts: normal floor(w/2)+3, baby (w%4===0) 5x.
  assert.equal(computeWaveRockCount(1), 3);
  assert.equal(computeWaveRockCount(2), 4);
  assert.equal(computeWaveRockCount(4), 25); // 5 * 5
  assert.equal(computeWaveRockCount(50000), 125015);
  assert.equal(computeWaveRockCount(1000000), 2500015);

  // Carry-safe 64-bit score folding across 32-bit overflow boundary.
  const u32 = new Uint32Array(COUNTERS_U32);
  u32[0] = 0xFFFFFFF0;
  u32[1] = 0;
  addCarrySafeScore(u32, 32); // overflows 2^32: 0xFFFFFFF0 + 32 = 0x1_0000_0010
  assert.equal(u32[0], 0x10);
  assert.equal(u32[1], 1);
  u32[2] = 2; u32[3] = 3; u32[4] = 4; u32[5] = 5;
  u32[6] = 12; u32[7] = 2; u32[8] = 11; u32[9] = 40; u32[13] = 77;
  const folded = foldCounterBlock(u32);
  assert.equal(folded.deltaScore, (1n << 32n) + 0x10n);
  assert.deepEqual(folded.kills, { 64: 2, 48: 3, 32: 4, 24: 5, total: 14 });
  assert.equal(folded.bulletKills, 12);
  assert.equal(folded.shieldKills, 2);
  assert.equal(folded.bulletsHit, 11);
  assert.equal(folded.rocksAlive, 77);

  // Double-buffered sync scheduler: periodic interval, backpressure, and stale-wave rejection.
  const sched = createSyncScheduler({ syncIntervalTicks: 4 });
  for (let i = 0; i < 3; i++) {
    assert.equal(sched.onTickDispatched().shouldSync, false);
  }
  const s0 = sched.onTickDispatched();
  assert.equal(s0.shouldSync, true);
  assert.equal(s0.slot, 0);
  const tokenW1 = s0.waveToken;

  // Next 3 ticks shouldn't sync, 4th tick grabs slot 1 while slot 0 is still mapping.
  for (let i = 0; i < 3; i++) assert.equal(sched.onTickDispatched().shouldSync, false);
  const s1 = sched.onTickDispatched();
  assert.equal(s1.shouldSync, true);
  assert.equal(s1.slot, 1);

  // If both slots are mapping, forced/periodic sync skips cleanly without wedging.
  assert.equal(sched.onTickDispatched({ force: true }).shouldSync, false);

  // Reset wave advances token: completing old slot 0 must be rejected as stale!
  sched.onWaveReset();
  assert.equal(sched.completeSlot(0, tokenW1).accepted, false);
  assert.equal(sched.completeSlot(1, tokenW1).accepted, false);

  const s2 = sched.onTickDispatched({ force: true });
  assert.equal(s2.shouldSync, true);
  assert.equal(sched.completeSlot(s2.slot, s2.waveToken).accepted, true);
});

test('cpuStepEasyReference matches 4-tier rock split, Destructo vs Repulsor shield, and compaction-safe bullet ID claiming', () => {
  const counters = new Uint32Array(COUNTERS_U32);
  const deadIds = new Uint32Array(BULLET_DEAD_TABLE_LEN);
  const rocks = [
    { x: 100, y: 100, vx: 1, vy: 0, size: 64, frame: 1, spin: 1 },
    { x: 300, y: 200, vx: -1, vy: 0, size: 48, frame: 2, spin: -1 },
  ];
  const out = cpuStepEasyReference(
    rocks,
    {
      shipCx: 323,
      shipCy: 176,
      shipVx: 0,
      shipVy: 0,
      shieldActive: true,
      destructoShield: true,
      repulsorShield: false,
      tick: 5,
      shrapnelEnabled: true,
      bullets: [{ x: 129, y: 72, vx: 5, vy: 0, id: 42 }],
    },
    counters,
    deadIds,
  );
  // Rock 0 (64) splits into [48, 32, 24]; Rock 1 (48) splits into [32, 24] -> 5 rocks out!
  assert.equal(out.rocksOut.length, 5);
  assert.deepEqual(out.rocksOut.map((r) => r.size), [48, 32, 24, 32, 24]);
  assert.equal(deadIds[42 & 1023], 42);
  assert.equal(counters[0], 25 + 75); // 64 (25) + 48 (75)
  assert.equal(counters[2], 1); // 1x 64-rock
  assert.equal(counters[3], 1); // 1x 48-rock
  assert.equal(counters[6], 1); // 1 bulletKill
  assert.equal(counters[7], 1); // 1 shieldKill
  assert.equal(counters[8], 1); // 1 bulletHit
  assert.ok(out.shrapnelSpawned.length > 0);

  // Regression: when earlier bullets expire and compact left, a hit bullet (id=42) shifted to index 0 must NOT resurrect.
  const countersCompact = new Uint32Array(COUNTERS_U32);
  const compactOut = cpuStepEasyReference(
    [{ x: 100, y: 100, vx: 0, vy: 0, size: 32, frame: 1, spin: 1 }],
    {
      shipCx: 0,
      shipCy: 0,
      shipVx: 0,
      shipVy: 0,
      shieldActive: false,
      destructoShield: false,
      repulsorShield: false,
      tick: 6,
      shrapnelEnabled: false,
      bullets: [{ x: 112, y: 88, vx: 0, vy: 0, id: 42 }],
    },
    countersCompact,
    deadIds,
  );
  assert.equal(compactOut.rocksOut.length, 1, 'compacted dead bullet id=42 must stay dead and NOT kill another rock');
  assert.equal(countersCompact[6], 0);

  // Repulsor Shield without Destructo bounces rock away without killing it.
  const counters2 = new Uint32Array(COUNTERS_U32);
  const repulseOut = cpuStepEasyReference(
    [{ x: 200, y: 200, vx: 2, vy: 0, size: 64, frame: 1, spin: 1 }],
    {
      shipCx: 245,
      shipCy: 168,
      shipVx: 6,
      shipVy: 0,
      shieldActive: true,
      destructoShield: false,
      repulsorShield: true,
      tick: 6,
      shrapnelEnabled: false,
      bullets: [],
    },
    counters2,
    new Uint32Array(BULLET_DEAD_TABLE_LEN),
  );
  assert.equal(repulseOut.rocksOut.length, 1);
  assert.equal(repulseOut.rocksOut[0].size, 64);
  assert.ok(repulseOut.rocksOut[0].vx < 0, 'repulsor must push rock away from ship');
  assert.equal(counters2[0], 0);
});

test('packEasySpriteAtlasRgba & probeWebGPUAvailability filter software adapters and pack sprites', async () => {
  const assets = await getAssets();
  const { data: atlas, width, height } = packEasySpriteAtlasRgba(assets);
  assert.equal(width, EASY_ATLAS_W);
  assert.equal(height, EASY_ATLAS_H);
  assert.equal(atlas.length, EASY_ATLAS_W * EASY_ATLAS_H * 4);

  // Verify non-zero alpha pixels exist in rock0 and ship regions.
  let rockAlphaCount = 0;
  for (let i = 3; i < 1024 * 128 * 4; i += 4) {
    if (atlas[i] > 0) rockAlphaCount++;
  }
  assert.ok(rockAlphaCount > 100, 'rock frames must have opaque pixels in atlas');

  let shipAlphaCount = 0;
  const shipOffset = 8 * 280 * EASY_ATLAS_W * 4;
  for (let i = shipOffset + 3; i < shipOffset + EASY_ATLAS_W * 32 * 4; i += 4) {
    if (atlas[i] > 0) shipAlphaCount++;
  }
  assert.ok(shipAlphaCount > 50, 'ship frames must have opaque pixels in atlas');

  // Probe filtering: null, software fallback, low limits, valid hardware adapter.
  assert.equal((await probeWebGPUAvailability(null)).supported, false);
  assert.equal((await probeWebGPUAvailability({
    gpu: {
      requestAdapter: async () => ({
        isFallbackAdapter: true,
        info: { description: 'Google SwiftShader' },
        limits: { maxStorageBuffersInVertexStage: 8, maxStorageBufferBindingSize: 128 * 1024 * 1024 },
      }),
    },
  })).supported, false);
  assert.equal((await probeWebGPUAvailability({
    gpu: {
      requestAdapter: async () => ({
        isFallbackAdapter: false,
        info: { vendor: 'nvidia', description: 'RTX' },
        limits: { maxStorageBuffersInVertexStage: 1, maxStorageBufferBindingSize: 128 * 1024 * 1024 },
      }),
    },
  })).supported, false);
  assert.equal((await probeWebGPUAvailability({
    gpu: {
      requestAdapter: async () => ({
        isFallbackAdapter: false,
        info: { vendor: 'adreno', description: 'Qualcomm Adreno 750' },
        limits: { maxStorageBuffersInVertexStage: 2, maxStorageBufferBindingSize: 128 * 1024 * 1024 },
      }),
    },
  })).supported, true, '2 vertex storage buffers must suffice for mobile WebGPU');
  const hw = await probeWebGPUAvailability({
    gpu: {
      requestAdapter: async () => ({
        isFallbackAdapter: false,
        info: { vendor: 'nvidia', description: 'RTX 4090' },
        limits: { maxStorageBuffersInVertexStage: 8, maxStorageBufferBindingSize: 256 * 1024 * 1024 },
      }),
    },
  });
  assert.equal(hw.supported, true);
  assert.match(hw.renderer, /RTX 4090/);
});

test('EASY + GPU (WGSL) end-to-end: opt-in toggle, Wave 1M zero-CPU-alloc jump, SCORE+ sync, audio mute, readback & device-lost fallback', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.25 });
  const { doc, win, ui } = makeFakeDom();
  const audioCalls = [];
  const audio = {
    unlock() {},
    applyConfig(cfg) { audioCalls.push({ sound: Boolean(cfg.sound), music: Boolean(cfg.music) }); },
  };
  const mem = new Map();
  const storage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => mem.set(k, String(v)),
  };

  const mockGpu = makeMockGpuEngine();
  engine.startNewGame();
  assert.equal(engine.state, GameState.PLAYING);
  const initialCpuRocks = engine.rocks.length;
  assert.equal(initialCpuRocks, 3);

  const easyCtrl = createEasyController({
    engine,
    ui,
    audio,
    storage,
    gpuEngine: mockGpu,
    settings: { ...EASY_DEFAULT_SETTINGS, gpuWgsl: true, gpuSyncTicks: 4 },
  });
  const scoreCtrl = createUnboundedScoreController({ engine, ui, storage });

  // 1) Engage EASY with GPU (WGSL) enabled: uploads CPU rocks, clears engine.rocks, mutes audio, installs render hook.
  assert.equal(easyCtrl.engage(), true);
  assert.equal(easyCtrl.isGpuActive(), true);
  assert.equal(mockGpu.uploadCalls.length, 1);
  assert.equal(mockGpu.uploadCalls[0].count, 3);
  assert.equal(engine.rocks.length, 0);
  assert.equal(ui._gpuEasyHook?.active, true);
  assert.deepEqual(audioCalls[audioCalls.length - 1], { sound: false, music: false });

  // Stepping ticks delegates rock physics to GPU engine, never crashing CPU engine.
  engine.stepTicks(3);
  assert.equal(mockGpu.stepCalls, 3);
  ui._gpuEasyHook.renderFrame();
  assert.equal(mockGpu.renderCalls, 1);

  // 2) GPU counter sync folds 64-bit deltas into SCORE+ BigInt score & kill counters.
  mockGpu.emitFakeSync({ deltaScore: 10000000n, k64: 1, k48: 1, k32: 2, k24: 6, bulletKills: 9, shieldKills: 1, bulletsHit: 9, rocksAlive: 2 });
  assert.equal(scoreCtrl.getScore(), 10000000n);
  assert.equal(scoreCtrl.isOverCap(), true);
  assert.equal(scoreCtrl.getStats().rocks.total, 10);
  assert.equal(scoreCtrl.getStats().rocksLeft.live, 2);
  assert.equal(scoreCtrl.getStats().rocksLeft.gpuMode, true);

  // 3) GPU wave clear advances engine.wave -> 2, updates SCORE+ wavesCleared, and spawns wave 2 on GPU.
  mockGpu.emitFakeSync({ deltaScore: 500n, k24: 2, bulletKills: 2, bulletsHit: 2, rocksAlive: 0 });
  assert.equal(engine.wave, 2);
  assert.equal(scoreCtrl.getStats().wavesCleared, 1);
  assert.equal(mockGpu.spawnCalls.length, 1);
  assert.equal(mockGpu.spawnCalls[0].wave, 2);

  // 4) Start at Wave 1,000,000 while EASY + GPU engaged: skips 500k CPU rock allocations and spawns directly on GPU!
  scoreCtrl.startAtWave(1000000);
  assert.equal(engine.wave, 1000000);
  assert.equal(engine.rocks.length, 0, 'Wave 1M must NOT allocate CPU rocks when GPU mode is engaged');
  assert.equal(easyCtrl.isActive(), true);
  assert.equal(easyCtrl.isGpuActive(), true);
  const lastSpawn = mockGpu.spawnCalls[mockGpu.spawnCalls.length - 1];
  assert.equal(lastSpawn.wave, 1000000);
  assert.equal(lastSpawn.count, 2500015);
  assert.equal(scoreCtrl.getStats().peakRocks, 2500015);

  // 5) Toggle GPU (WGSL) OFF mid-run: reads rocks back to CPU, unsets GPU hook, restores audio.
  easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: false });
  assert.equal(easyCtrl.isGpuActive(), false);
  assert.equal(ui._gpuEasyHook, null);
  assert.deepEqual(audioCalls[audioCalls.length - 1], { sound: Boolean(engine.config.sound), music: Boolean(engine.config.music) });
  await new Promise((r) => setTimeout(r, 10));
  assert.ok(mockGpu.readBackCalls >= 1);
  assert.ok(engine.rocks.length > 0, 'rocks must be restored to CPU array on GPU toggle off');

  // 6) Re-enable GPU (WGSL) and test device.lost graceful fallback to CPU.
  easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: true });
  assert.equal(easyCtrl.isGpuActive(), true);
  mockGpu.triggerDeviceLost();
  assert.equal(easyCtrl.isGpuActive(), false);
  assert.equal(ui._gpuEasyHook, null);
  assert.match(easyCtrl.getGpuStatus(), /device lost/i);

  scoreCtrl.destroy();
  easyCtrl.destroy();
});

test('initEasyButtonMod DOM renders ENGINE GPU (WGSL) & Sync controls, disables when WebGPU unavailable, and persists', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  engine.startNewGame();
  const { doc, win, ui } = makeFakeDom();
  const mem = new Map();
  win.localStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => mem.set(k, String(v)),
  };

  // Without navigator.gpu -> disabled checkbox + Unavailable status.
  const modNoGpu = initEasyButtonMod({ engine, ui, doc, win });
  assert.equal(modNoGpu.gpuCheckbox.id, 'yaac-easy-gpu-wgsl');
  assert.equal(modNoGpu.gpuCheckbox.disabled, true);
  assert.match(modNoGpu.gpuStatusEl.textContent, /Unavailable/i);
  assert.equal(modNoGpu.gpuSyncInput.type, 'number');
  assert.equal(modNoGpu.gpuSyncInput.min, '1');
  assert.equal(modNoGpu.gpuSyncInput.max, '1000');
  assert.equal(modNoGpu.gpuSyncInput.value, '10');
  modNoGpu.destroy();

  // With injected mock GPU engine -> enabled checkbox, numeric Sync 1..1000 input & blurs on commit.
  const mockGpu = makeMockGpuEngine();
  const modGpu = initEasyButtonMod({ engine, ui, doc, win, gpuEngine: mockGpu });
  assert.equal(modGpu.gpuCheckbox.disabled, false);
  assert.equal(modGpu.gpuStatusEl.textContent, 'Ready');

  // Supports arbitrary sync ticks like 100t and stops keydown propagation while typing.
  let keyStopped = false;
  modGpu.gpuSyncInput.value = '100';
  modGpu.gpuSyncInput.dispatch('keydown', { key: 'Enter', stopPropagation: () => { keyStopped = true; } });
  assert.equal(keyStopped, true);
  assert.equal(modGpu.gpuSyncInput.blurred, 1);
  assert.equal(modGpu.controller.getSettings().gpuSyncTicks, 100);

  // Clamps out-of-range sync values into 1..1000.
  modGpu.gpuSyncInput.value = '5000';
  modGpu.gpuSyncInput.dispatch('change');
  assert.equal(modGpu.controller.getSettings().gpuSyncTicks, 1000);
  assert.equal(modGpu.gpuSyncInput.value, '1000');

  modGpu.gpuSyncInput.value = '30';
  modGpu.gpuSyncInput.dispatch('change');
  assert.equal(modGpu.controller.getSettings().gpuSyncTicks, 30);

  modGpu.gpuCheckbox.checked = true;
  modGpu.gpuCheckbox.dispatch('change');
  assert.equal(modGpu.gpuCheckbox.blurred, 1);
  assert.equal(modGpu.gpuSyncInput.blurred, 3);
  assert.equal(modGpu.controller.getSettings().gpuWgsl, true);

  const saved = sanitizeEasySettings(JSON.parse(mem.get(EASY_SETTINGS_STORAGE_KEY)));
  assert.equal(saved.gpuWgsl, true);
  assert.equal(saved.gpuSyncTicks, 30);

  modGpu.button.dispatch('click');
  assert.equal(modGpu.controller.isGpuActive(), true);
  assert.match(modGpu.gpuStatusEl.textContent, /Active \(\/30t · 1x\)/);
  assert.equal(modGpu.gpuStatusEl.classList.contains('active'), true);

  modGpu.gpuSpeedSelect.value = '8';
  modGpu.gpuSpeedSelect.dispatch('change');
  assert.equal(modGpu.controller.getSettings().gpuSpeed, 8);
  assert.match(modGpu.gpuStatusEl.textContent, /Active \(\/30t · 8x\)/);

  modGpu.destroy();
});

test('EASY + GPU Start at Wave 50,000 preserves GPU across fade-out transition (instantTransitions=false)', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, {
    instantTransitions: false,
    rng: () => 0.25,
    onStateChange: () => ui.syncMenuStates(),
  });
  const { doc, win, ui } = makeFakeDom();
  const mockGpu = makeMockGpuEngine();
  const modGpu = initEasyButtonMod({ engine, ui, doc, win, gpuEngine: mockGpu });
  ui.syncMenuStates = () => modGpu.controller.onEngineState(engine.state);
  const scoreCtrl = createUnboundedScoreController({ engine, ui });

  // Start Wave 1 with fade-out.
  engine.startNewGame();
  engine.stepTicks(70);
  assert.equal(engine.state, GameState.PLAYING);

  modGpu.gpuCheckbox.checked = true;
  modGpu.gpuCheckbox.dispatch('change');
  modGpu.button.dispatch('click');
  assert.equal(modGpu.controller.isGpuActive(), true);

  // Jump to Wave 50,000 while EASY + GPU active (with fade-out).
  scoreCtrl.startAtWave(50000);
  assert.equal(engine.state, GameState.START_NEW_FADE_OUT);
  assert.equal(modGpu.controller.isActive(), true, 'EASY stays latched during preserved fade-out');

  engine.stepTicks(75);
  assert.equal(engine.state, GameState.PLAYING);
  assert.equal(engine.wave, 50000);
  assert.equal(engine.rocks.length, 0, 'CPU rocks stay empty across fade-out Wave 50k jump');
  assert.equal(modGpu.controller.isGpuActive(), true);
  const lastSpawn = mockGpu.spawnCalls[mockGpu.spawnCalls.length - 1];
  assert.equal(lastSpawn.wave, 50000);
  assert.equal(lastSpawn.count, 125015);

  scoreCtrl.destroy();
  modGpu.destroy();
});

test('Regression: async readBackRocks race holds CPU stepTick, restores while PAUSED, and Save/Load preserves GPU rocks', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const { ui } = makeFakeDom();
  const mem = new Map();
  const storage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => mem.set(k, String(v)),
  };

  let resolveReadback = null;
  const mockGpu = makeMockGpuEngine();
  mockGpu.readBackRocks = () => {
    mockGpu.readBackCalls++;
    return new Promise((res) => {
      resolveReadback = res;
    });
  };

  engine.startNewGame();
  assert.equal(engine.state, GameState.PLAYING);

  const easyCtrl = createEasyController({
    engine,
    ui,
    storage,
    gpuEngine: mockGpu,
    settings: { ...EASY_DEFAULT_SETTINGS, gpuWgsl: true, gpuSyncTicks: 10 },
  });
  const scoreCtrl = createUnboundedScoreController({ engine, ui, storage });
  assert.equal(easyCtrl.engage(), true);
  assert.equal(engine.rocks.length, 0);

  // 1) Toggle GPU off while PLAYING: stepTick during in-flight readBackRocks must NOT clear the wave!
  easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: false });
  assert.equal(easyCtrl.isGpuActive(), false);
  engine.stepTicks(5);
  assert.equal(engine.wave, 1, 'mid-readback stepTicks must not advance wave on empty engine.rocks');
  assert.equal(engine.state, GameState.PLAYING);

  resolveReadback([{
    kind: 'rock',
    size: 48,
    x: 150,
    y: 160,
    ix: 150,
    iy: 160,
    vx: 1,
    vy: 0,
    width: 48,
    height: 48,
    radius: ROCK_TIERS[48].radius,
    mass: ROCK_TIERS[48].mass,
    hasFriction: false,
    frame: 1,
    spin: 1,
    dead: false,
  }]);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(engine.rocks.length, 1);

  // 2) Toggle GPU off while PAUSED: restored rocks still land in engine.rocks!
  easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: true });
  assert.equal(easyCtrl.isGpuActive(), true);
  engine.state = GameState.PAUSED;
  easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: false });
  resolveReadback([{
    kind: 'rock',
    size: 32,
    x: 200,
    y: 220,
    ix: 200,
    iy: 220,
    vx: 1,
    vy: 1,
    width: 32,
    height: 32,
    radius: ROCK_TIERS[32].radius,
    mass: ROCK_TIERS[32].mass,
    hasFriction: false,
    frame: 1,
    spin: 1,
    dead: false,
  }]);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(engine.rocks.length, 1, 'rocks must restore even when GPU toggled off while PAUSED');
  assert.equal(engine.rocks[0].size, 32);

  // 3) Save/Export from GPU mode reads back live rocks cleanly and round-trips through loadSlot.
  engine.state = GameState.PLAYING;
  mockGpu.readBackRocks = async () => [{
    kind: 'rock',
    size: 64,
    x: 80,
    y: 100,
    ix: 80,
    iy: 100,
    vx: 2,
    vy: -1,
    width: 64,
    height: 64,
    radius: ROCK_TIERS[64].radius,
    mass: ROCK_TIERS[64].mass,
    hasFriction: false,
    frame: 1,
    spin: 1,
    dead: false,
  }];
  easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: true });
  assert.equal(easyCtrl.isGpuActive(), true);
  assert.equal(engine.rocks.length, 0);

  // Direct saveSlot without readback must refuse empty rocks when GPU has live rocks.
  mockGpu.lastKnownRocksAlive = 1;
  assert.equal(scoreCtrl.saveSlot(0).ok, false);

  const prep = await engine._gpuEasyBridge.prepareRocksForSave();
  assert.equal(prep.ok, true);
  const saveRes = scoreCtrl.saveSlot(0);
  engine._gpuEasyBridge.finishSaveAfterReadback(prep);
  assert.equal(saveRes.ok, true);
  assert.equal(saveRes.payload.engineState.rocks.length, 1);
  assert.equal(engine.rocks.length, 0, 'engine.rocks stays empty in GPU mode after save');

  // > 250,000 live GPU rocks fails cleanly instead of writing rocks: []
  mockGpu.lastKnownRocksAlive = 260000;
  mockGpu.flushSync = async () => ({ rocksAlive: 260000 });
  const bigPrep = await engine._gpuEasyBridge.prepareRocksForSave();
  assert.equal(bigPrep.ok, false);
  assert.match(bigPrep.error, /Too many GPU rocks/i);

  // Loading saved slot restores the 1 rock cleanly and exits GPU mode.
  const loadRes = scoreCtrl.loadSlot(0);
  assert.equal(loadRes.ok, true);
  assert.equal(easyCtrl.isGpuActive(), false);
  assert.equal(engine.rocks.length, 1);
  assert.equal(engine.rocks[0].size, 64);

  scoreCtrl.destroy();
  easyCtrl.destroy();
});

test('Regression: _packStepUniforms uploads newest MAX_GPU_BULLETS and shaders clamp ROCK_COUNT & dead table', async () => {
  const assets = await getAssets();
  const gpuEng = new WebGPUEasyEngine({ assets });
  let written = null;
  gpuEng.device = {
    queue: {
      writeBuffer(buf, offset, data) {
        written = new Uint32Array(data.slice(0));
      },
    },
  };
  gpuEng.stepUniformBuf = {};
  const bullets = [];
  for (let i = 1; i <= 200; i++) {
    bullets.push({ x: i, y: 100, vx: 1, vy: 0, _gpuId: i, dead: false });
  }
  gpuEng._packStepUniforms({ ship: { x: 250, y: 200, vx: 0, vy: 0, shieldOn: false }, bullets, tick: 10, config: { drawShrapnel: false } });
  assert.equal(written[7], MAX_GPU_BULLETS);
  // First uploaded bullet must be newest-window start: 200 - 128 + 1 = 73!
  assert.equal(written[STEP_BULLETS_U32_OFFSET + 4], 200 - MAX_GPU_BULLETS + 1);
  assert.equal(written[STEP_BULLETS_U32_OFFSET + (MAX_GPU_BULLETS - 1) * 8 + 4], 200);

  assert.ok(STEP_EASY_WGSL.includes('array<atomic<u32>, 1024>'));
  assert.ok(RENDER_EASY_WGSL.includes('min(gpuState.alive_count, arrayLength(&rocks))'));
  assert.ok(RENDER_EASY_WGSL.includes('min(gpuState.render_rocks, total)'));
  assert.ok(FINALIZE_TICK_WGSL.includes('min(tail, dispatchArgs.max_render_rocks)'));
});

test('Batched GPU sub-stepping (packSubStep + commitSubSteps) and mobile defaults emit 1 encoder/submit per frame', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const { doc, win, ui } = makeFakeDom();
  win.matchMedia = () => ({ matches: true }); // simulate coarse-pointer mobile

  const writes = [];
  const submits = [];
  const stepOffsets = [];
  const finPasses = [];
  const fakeBuf = () => ({ destroy() {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(64), unmap() {} });
  const gpuEng = new WebGPUEasyEngine({ assets, isMobile: true });
  assert.equal(gpuEng.maxRenderRocks, MOBILE_MAX_RENDER_ROCKS);
  assert.equal(gpuEng.shrapnelCap, MOBILE_GPU_SHRAPNEL_CAP);

  gpuEng.ready = true;
  gpuEng.active = true;
  gpuEng.rockCapacity = 8192;
  gpuEng.lastKnownRocksAlive = 1000;
  gpuEng.stepUniformBuf = fakeBuf();
  gpuEng.dispatchArgsBuf = fakeBuf();
  gpuEng.countersBuf = fakeBuf();
  gpuEng.stagingBufs = [fakeBuf(), fakeBuf()];
  gpuEng.countBufs = [fakeBuf(), fakeBuf()];
  gpuEng.preparePipeline = {};
  gpuEng.stepPipeline = {};
  gpuEng.finalizePipeline = {};
  gpuEng.prepareBindGroups = [{}, {}];
  gpuEng.stepBindGroups = [{}, {}];
  gpuEng.finalizeBindGroups = [{}, {}];
  gpuEng.spawnWave = () => { gpuEng.lastKnownRocksAlive = 1000; return true; };
  gpuEng.uploadFromRocks = () => { gpuEng.lastKnownRocksAlive = 1000; return true; };
  gpuEng.renderFrame = () => {};
  gpuEng.setSyncTicks = () => {};
  gpuEng.readBackRocks = async () => [];
  gpuEng.device = {
    queue: {
      writeBuffer(buf, dstOff, data, srcOff, len) {
        writes.push({ dstOff, len });
      },
      submit(cmds) {
        submits.push(cmds);
      },
    },
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer() {},
        beginComputePass() {
          let pipe = null;
          return {
            setPipeline(p) { pipe = p; },
            setBindGroup(_idx, _bg, dyn) {
              if (pipe === gpuEng.stepPipeline) stepOffsets.push(dyn?.[0] ?? -1);
              if (pipe === gpuEng.finalizePipeline) finPasses.push(dyn?.[0] ?? -1);
            },
            dispatchWorkgroups() {},
            dispatchWorkgroupsIndirect() {},
            end() {},
          };
        },
        finish() { return { ok: true }; },
      };
    },
  };

  const mod = initEasyButtonMod({ engine, ui, doc, win, gpuEngine: gpuEng });
  assert.equal(mod.controller.getSettings().gpuSyncTicks, MOBILE_DEFAULT_GPU_SYNC_TICKS, 'mobile defaults Sync to 30t');

  mod.controller.setSettings({ ...mod.controller.getSettings(), gpuWgsl: true, gpuSpeed: 4 });
  engine.startNewGame();
  mod.button.dispatch('click');
  assert.equal(mod.controller.isGpuActive(), true);

  writes.length = 0;
  submits.length = 0;
  stepOffsets.length = 0;
  finPasses.length = 0;

  // 1) advanceMs(55) at gpuSpeed=4 -> 4 batched sub-steps in 1 command encoder + 1 queue.submit!
  const stepped = engine.advanceMs(55);
  assert.equal(stepped, 4);
  assert.equal(submits.length, 1, '4x GPU sub-steps must submit in 1 queue.submit');
  assert.deepEqual(stepOffsets, [0, STEP_UNIFORM_STRIDE, STEP_UNIFORM_STRIDE * 2, STEP_UNIFORM_STRIDE * 3]);
  assert.deepEqual(finPasses, [STEP_UNIFORM_STRIDE * 3], 'finalizePass runs once at the end of the batch');
  assert.equal(writes[0].len, 4 * STEP_UNIFORM_STRIDE);

  // 2) stepTicks(6) -> batches all 6 sub-steps into 1 queue.submit!
  submits.length = 0;
  stepOffsets.length = 0;
  finPasses.length = 0;
  engine.stepTicks(6);
  assert.equal(submits.length, 1);
  assert.equal(stepOffsets.length, 6);
  assert.equal(finPasses.length, 1);
  assert.ok(MAX_GPU_SPEED >= 16);

  mod.destroy();
});

test('Regression: YaacUI.render skips per-frame stock syncHud(false) during GPU mode, honors forceHud=true', async () => {
  const { YaacUI } = await import('../src/ui.js');
  let syncCalls = [];
  const fakeUi = {
    _gpuEasyHook: { active: true, renderFrame() {} },
    particleCanvas: { hidden: false },
    syncHud(force) { syncCalls.push(Boolean(force)); },
  };
  YaacUI.prototype.render.call(fakeUi, false);
  assert.deepEqual(syncCalls, [], 'per-frame render(false) must skip stock syncHud during GPU mode');
  YaacUI.prototype.render.call(fakeUi, true);
  assert.deepEqual(syncCalls, [true], 'render(true) must still force-sync HUD');
});

test('Regression: WebGPUEasyEngine clamps deviceBindLimit to mobile/desktop VRAM cap & preserves spin=0 on upload', async () => {
  const assets = await getAssets();
  const prevBuf = globalThis.GPUBufferUsage;
  const prevTex = globalThis.GPUTextureUsage;
  const prevShd = globalThis.GPUShaderStage;
  globalThis.GPUBufferUsage = { UNIFORM: 1, STORAGE: 2, COPY_SRC: 4, COPY_DST: 8, INDIRECT: 16, MAP_READ: 32 };
  globalThis.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

  const makeEngine = async (isMobile) => {
    const writes = [];
    const mockDevice = {
      limits: { maxStorageBufferBindingSize: 512 * 1024 * 1024 },
      lost: new Promise(() => {}),
      queue: {
        writeTexture() {},
        writeBuffer(buf, offset, data) {
          const bytes = data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          writes.push({ buf, offset, data: bytes.slice() });
        },
        submit() {},
      },
      createCommandEncoder() { return { clearBuffer() {}, finish() { return {}; } }; },
      createTexture() { return { createView() { return {}; }, destroy() {} }; },
      createSampler() { return {}; },
      createBuffer(desc) { return { size: desc.size, destroy() {} }; },
      createShaderModule() { return {}; },
      createBindGroupLayout() { return {}; },
      createPipelineLayout() { return {}; },
      createComputePipelineAsync: async () => ({}),
      createRenderPipelineAsync: async () => ({}),
      createBindGroup() { return {}; },
    };
    const mockCanvas = {
      hidden: true,
      getContext(type) {
        return type === 'webgpu' ? { configure() {} } : null;
      },
    };
    const ge = new WebGPUEasyEngine({ canvas: mockCanvas, assets, isMobile });
    const ok = await ge.init({
      supported: true,
      isMobile,
      maxStorageBufferBindingSize: 512 * 1024 * 1024,
      maxBufferSize: 512 * 1024 * 1024,
      adapter: { requestDevice: async () => mockDevice },
    });
    assert.equal(ok, true);
    return { ge, writes };
  };

  try {
    const mobile = await makeEngine(true);
    assert.equal(
      mobile.ge.maxRockCapacity,
      Math.floor((96 * 1024 * 1024) / ROCK_STRIDE_BYTES),
      'mobile maxRockCapacity must clamp 512 MiB device limit down to 96 MiB',
    );
    const desktop = await makeEngine(false);
    assert.equal(
      desktop.ge.maxRockCapacity,
      Math.floor((256 * 1024 * 1024) / ROCK_STRIDE_BYTES),
      'desktop maxRockCapacity must clamp 512 MiB device limit down to 256 MiB',
    );

    // Verify uploadFromRocks preserves spin === 0 for both array rocks and RockPool!
    desktop.writes.length = 0;
    desktop.ge.uploadFromRocks([
      { x: 10, y: 20, vx: 1, vy: -1, size: 64, frame: 3, spin: 0, dead: false },
      { x: 30, y: 40, vx: -1, vy: 1, size: 48, frame: 5, spin: -1, dead: false },
      { x: 50, y: 60, vx: 0, vy: 0, size: 24, frame: 1, spin: 1, dead: false },
    ]);
    const arrWrite = desktop.writes.at(-1);
    const u32 = new Uint32Array(arrWrite.data.buffer);
    assert.equal(readPackedRock8(u32, 0).spin, 0, 'array rock spin=0 must round-trip');
    assert.equal(readPackedRock8(u32, 1).spin, -1, 'array rock spin=-1 must round-trip');
    assert.equal(readPackedRock8(u32, 2).spin, 1, 'array rock spin=1 must round-trip');

    const { RockPool, createRockArrayFacade } = await import('../src/rocks.js');
    const pool = new RockPool(4);
    const rocksFacade = createRockArrayFacade(pool);
    rocksFacade.push({ x: 11, y: 21, vx: 0.5, vy: 0.5, size: 32, frame: 2, spin: 0, dead: false });
    rocksFacade.push({ x: 22, y: 33, vx: -0.5, vy: -0.5, size: 48, frame: 4, spin: -1, dead: false });
    assert.equal(pool.overflow, null, 'rocksFacade fast-path has overflow === null');
    desktop.writes.length = 0;
    desktop.ge.uploadFromRocks(rocksFacade);
    const poolWrite = desktop.writes.at(-1);
    const pu32 = new Uint32Array(poolWrite.data.buffer);
    assert.equal(readPackedRock8(pu32, 0).spin, 0, 'RockPool fast-path spin=0 must round-trip');
    assert.equal(readPackedRock8(pu32, 1).spin, -1, 'RockPool fast-path spin=-1 must round-trip');

    // Overflow RockPool path (pool.overflow !== null)
    pool.setDead(0, true);
    pool.setSize(1, 99); // triggers overflow Map on index 1 while keeping spin=0!
    pool.setSpin(1, 0);
    assert.notEqual(pool.overflow, null);
    desktop.writes.length = 0;
    desktop.ge.uploadFromRocks(rocksFacade);
    const ovWrite = desktop.writes.at(-1);
    const ou32 = new Uint32Array(ovWrite.data.buffer);
    assert.equal(readPackedRock8(ou32, 0).spin, 0, 'RockPool overflow spin=0 must round-trip');

    mobile.ge.destroy();
    desktop.ge.destroy();
  } finally {
    globalThis.GPUBufferUsage = prevBuf;
    globalThis.GPUTextureUsage = prevTex;
    globalThis.GPUShaderStage = prevShd;
  }
});

test('Wave C: 16x13 bullet-bitmask grid matches brute-force 128-bullet collision across edge wraps & max radii', () => {
  const bullets = [];
  // Deterministic PRNG across 128 bullets spanning edges, corners, center, and dead entries.
  let seed = 0x12345678;
  const rnd = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < MAX_GPU_BULLETS; i++) {
    bullets.push({
      x: rnd() * 499,
      y: 8 + rnd() * 399,
      vx: 0,
      vy: 0,
      _gpuId: i + 1,
      dead: i % 11 === 0,
    });
  }
  const gridU32 = new Uint32Array(STEP_BULLETS_U32_OFFSET);
  buildBulletBitmaskGrid(bullets, 0, bullets.length, gridU32, STEP_UNIFORM_HEADER_U32S);

  const radii = { 64: 28, 48: 21, 32: 14, 24: 11 };
  const sizes = [24, 32, 48, 64];
  for (let t = 0; t < 1200; t++) {
    const sz = sizes[t & 3];
    const rx = rnd() * 500;
    const ry = sz + rnd() * 400;
    const rcx = rx + sz * 0.5;
    const rcy = ry - sz * 0.5;
    const brad = 3 + radii[sz];
    const brad2 = brad * brad;

    // Brute force across all 128 bullets.
    let bruteHit = -1;
    for (let b = 0; b < bullets.length; b++) {
      const bul = bullets[b];
      if (!bul._gpuId || bul.dead) continue;
      const dx = rcx - (bul.x + 4);
      const dy = rcy - (bul.y - 4);
      if (dx * dx + dy * dy <= brad2) {
        bruteHit = b;
        break;
      }
    }

    // Bitmask grid query mirroring STEP_EASY_WGSL.
    const gx = Math.max(0, Math.min(BULLET_GRID_COLS - 1, Math.floor(rcx / 32)));
    const gy = Math.max(0, Math.min(BULLET_GRID_ROWS - 1, Math.floor(rcy / 32)));
    const cellOff = STEP_UNIFORM_HEADER_U32S + (gy * BULLET_GRID_COLS + gx) * 4;
    let maskHit = -1;
    for (let w = 0; w < 4 && maskHit === -1; w++) {
      let bits = gridU32[cellOff + w] >>> 0;
      while (bits !== 0) {
        const tz = 31 - Math.clz32(bits & -bits);
        bits = (bits & (bits - 1)) >>> 0;
        const b = (w << 5) | tz;
        const bul = bullets[b];
        if (!bul || !bul._gpuId || bul.dead) continue;
        const dx = rcx - (bul.x + 4);
        const dy = rcy - (bul.y - 4);
        if (dx * dx + dy * dy <= brad2) {
          maskHit = b;
          break;
        }
      }
    }
    assert.equal(maskHit, bruteHit, `rock (${rx.toFixed(2)}, ${ry.toFixed(2)}, sz=${sz}) maskHit=${maskHit} vs bruteHit=${bruteHit}`);
  }
});

test('Wave C: lazy compaction only fires when dead threshold/capacity triggers + readBackRocks compacts tombstones + live GPU/CPU pill', async () => {
  const prevMapMode = globalThis.GPUMapMode;
  const prevBufUsage = globalThis.GPUBufferUsage;
  globalThis.GPUMapMode = { READ: 1 };
  globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_DST: 8 };
  try {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const { doc, win, ui } = makeFakeDom();

  const passes = [];
  const pingClear = [];
  const writes = [];
  let resolveMap = null;
  const stagingData = new Uint32Array(16);
  const fakeBuf = (name = 'buf') => ({
    name,
    destroy() {},
    mapAsync: () => {
      if (name === 'staging0') {
        return new Promise((res) => { resolveMap = res; });
      }
      return Promise.resolve();
    },
    getMappedRange: () => {
      if (name === 'staging0' || name === 'staging1') return stagingData.buffer.slice(0);
      return new ArrayBuffer(64);
    },
    unmap() {},
  });
  const gpuEng = new WebGPUEasyEngine({ assets, isMobile: true });
  assert.equal(gpuEng.maxRenderRocks, 1536, 'mobile render cap tightened to 1536');
  gpuEng.ready = true;
  gpuEng.active = true;
  gpuEng.rockCapacity = 100000;
  gpuEng.lastKnownTailCount = 5000;
  gpuEng.lastKnownRocksAlive = 4900;
  gpuEng.lastKnownDeadCount = 100; // below 2048 & < 25% of tail -> should NOT compact!
  gpuEng.stepUniformBuf = fakeBuf('stepUniform');
  gpuEng.dispatchArgsBuf = fakeBuf('dispatchArgs');
  gpuEng.countersBuf = fakeBuf('counters');
  gpuEng.renderIndirectBuf = fakeBuf('renderIndirect');
  gpuEng.renderGpuStateBuf = fakeBuf('renderGpuState');
  gpuEng.stagingBufs = [fakeBuf('staging0'), fakeBuf('staging1')];
  gpuEng.countBufs = [fakeBuf('count0'), fakeBuf('count1')];
  gpuEng.rockBufs = [fakeBuf('rock0'), fakeBuf('rock1')];
  gpuEng.preparePipeline = 'PREP';
  gpuEng.compactPipeline = 'COMPACT';
  gpuEng.stepPipeline = 'STEP';
  gpuEng.finalizePipeline = 'FINALIZE';
  gpuEng.prepareBindGroups = ['P0', 'P1'];
  gpuEng.compactBindGroups = ['C0', 'C1'];
  gpuEng.stepBindGroups = ['S0', 'S1'];
  gpuEng.finalizeBindGroups = ['F0', 'F1'];
  gpuEng.spawnWave = () => { gpuEng.lastKnownRocksAlive = 5000; return true; };
  gpuEng.uploadFromRocks = () => { gpuEng.lastKnownRocksAlive = 5000; return true; };
  gpuEng.renderFrame = () => {};
  gpuEng.setSyncTicks = () => {};
  gpuEng.device = {
    createBuffer: () => fakeBuf('readTmp'),
    queue: {
      writeBuffer(buf, offset, data, dataOff = 0, len) {
        const u32 = new Uint32Array(data.buffer, data.byteOffset + dataOff * (data.BYTES_PER_ELEMENT || 1), len || data.length);
        writes.push({ name: buf.name, offset, vals: Array.from(u32) });
      },
      submit() {},
    },
    createCommandEncoder() {
      return {
        clearBuffer(buf) { pingClear.push(buf); },
        copyBufferToBuffer() {},
        beginComputePass() {
          return {
            setPipeline(p) { passes.push(p); },
            setBindGroup() {},
            dispatchWorkgroups() {},
            dispatchWorkgroupsIndirect() {},
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  };

  const mod = initEasyButtonMod({ engine, ui, doc, win, gpuEngine: gpuEng });
  const findById = (node, id) => {
    if (node.id === id) return node;
    for (const c of node.children || []) {
      const f = findById(c, id);
      if (f) return f;
    }
    return null;
  };
  const pill = findById(doc.body, 'yaac-easy-engine-pill');
  assert.ok(pill, 'MOD/EASY header must render #yaac-easy-engine-pill');
  assert.equal(pill.textContent, 'CPU');
  assert.equal(pill.classList.contains('ready'), true);

  mod.controller.setSettings({ ...mod.controller.getSettings(), gpuWgsl: true });
  engine.startNewGame();
  mod.button.dispatch('click');
  assert.equal(pill.textContent, 'GPU');
  assert.equal(pill.classList.contains('gpu'), true);

  // 1) Below threshold (100 dead / 5000 tail): no COMPACT pass, ping stays 0!
  passes.length = 0;
  gpuEng.ping = 0;
  gpuEng.lastKnownDeadCount = 100;
  gpuEng.lastKnownTailCount = 5000;
  gpuEng.commitSubSteps(1);
  assert.equal(passes.includes('COMPACT'), false, 'must skip compaction when dead < threshold');
  assert.equal(gpuEng.ping, 0, 'in-place step keeps ping unchanged');

  // 2) Stale async sync captured BEFORE compaction must NOT clobber post-compaction dead/tail counts,
  //    while still folding score deltas cleanly.
  let syncedScore = 0n;
  gpuEng.onCounterSync = (folded) => { syncedScore += folded.deltaScore; };
  stagingData.fill(0);
  stagingData[0] = 250; // score_lo
  stagingData[12] = 2048; // dead_count pre-compaction
  stagingData[13] = 20000; // tail_count pre-compaction
  const plan = gpuEng.scheduler.onTickDispatched({ force: true });
  assert.equal(plan.shouldSync, true);
  const preCompactSync = gpuEng._scheduleStagingSync(gpuEng.device.createCommandEncoder(), plan.slot, plan.waveToken, 0);

  // Now compact in commitSubSteps -> advances _compactEpoch, zeroes deadCount, tail -> 17952
  passes.length = 0;
  gpuEng.lastKnownDeadCount = 2048;
  gpuEng.lastKnownTailCount = 20000;
  gpuEng.commitSubSteps(1);
  assert.equal(passes[0], 'PREP');
  assert.equal(passes[1], 'COMPACT');
  assert.equal(gpuEng.ping, 1, 'lazy compaction flips ping buffer cleanly');
  assert.equal(gpuEng.lastKnownDeadCount, 0);
  assert.equal(gpuEng.lastKnownTailCount, 17952);

  // Resolve pre-compaction staging mapAsync -> must fold score (250) without resetting deadCount back to 2048!
  resolveMap();
  await preCompactSync;
  assert.equal(syncedScore, 250n, 'stale-epoch sync still folds score deltas');
  assert.equal(gpuEng.lastKnownDeadCount, 0, 'stale-epoch sync must not restore pre-compaction deadCount');
  assert.equal(gpuEng.lastKnownTailCount, 17952, 'stale-epoch sync must not restore pre-compaction tailCount');

  // 3) readBackRocks() compaction updates renderIndirectBuf & renderGpuStateBuf so paused frames draw clean live rocks.
  writes.length = 0;
  passes.length = 0;
  stagingData.fill(0);
  stagingData[12] = 300;
  stagingData[13] = 1500;
  gpuEng.ping = 0;
  gpuEng.lastKnownRocksAlive = 1200;
  gpuEng.lastKnownTailCount = 1500;
  gpuEng.lastKnownDeadCount = 300;
  gpuEng.scheduler.ticksSinceSync = 0;
  gpuEng._syncInFlightPromises.clear();
  await gpuEng.readBackRocks(1200);
  assert.equal(passes.includes('COMPACT'), true, 'readBackRocks compacts leftover tombstones');
  assert.equal(gpuEng.ping, 1);
  assert.equal(gpuEng.lastKnownDeadCount, 0);
  assert.equal(gpuEng.lastKnownTailCount, 1200);
  const indWrite = writes.find((w) => w.name === 'renderIndirect');
  const stWrite = writes.find((w) => w.name === 'renderGpuState');
  assert.deepEqual(indWrite?.vals, [6, 1200, 0, 0], 'readBackRocks compaction syncs renderIndirectBuf');
  assert.deepEqual(stWrite?.vals, [1200, 1200], 'readBackRocks compaction syncs renderGpuStateBuf');

  // 4) Toggle off -> pill flips back to CPU
  mod.button.dispatch('click');
  assert.equal(pill.textContent, 'CPU');
  assert.equal(pill.classList.contains('gpu'), false);

  mod.destroy();
  } finally {
    if (prevMapMode === undefined) delete globalThis.GPUMapMode;
    else globalThis.GPUMapMode = prevMapMode;
    if (prevBufUsage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = prevBufUsage;
  }
});


