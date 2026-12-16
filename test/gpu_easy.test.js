import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import {
  BUILD_ACTIVE_PREP_WGSL,
  BULLET_DEAD_TABLE_LEN,
  BULLET_GRID_COLS,
  BULLET_GRID_ROWS,
  BULLET_GRID_THRESHOLD,
  BULLET_STEP_GRID_U32_OFFSET,
  BULLET_STEP_UNIFORM_BYTES,
  BULLET_STEP_UNIFORM_STRIDE,
  COMPUTE_RASTER_WGSL,
  COUNTERS_U32,
  DEFAULT_GPU_SPEED,
  DEFAULT_GPU_SYNC_TICKS,
  EASY_ATLAS_H,
  EASY_ATLAS_W,
  FINALIZE_TICK_WGSL,
  FIND_BULLET_WINNERS_WGSL,
  FIREBALL_ATLAS_X,
  GPU_CELL_SLAB_MASK_OFFSET,
  GPU_FIREBALL_CAP,
  MAX_GPU_BULLETS,
  MAX_GPU_SPEED,
  MOBILE_DEFAULT_GPU_SYNC_TICKS,
  MOBILE_GPU_SHRAPNEL_CAP,
  MOBILE_MAX_RENDER_ROCKS,
  PREFIX_SUM_BUCKETS_WGSL,
  PREPARE_DISPATCH_WGSL,
  RENDER_EASY_WGSL,
  RENDER_STAR_U32_OFFSET,
  RENDER_UNIFORM_BYTES,
  REPLENISH_PREPARE_WGSL,
  ROCK_STRIDE_BYTES,
  SHRAPNEL_STRIDE_BYTES,
  SPAWN_APPEND_WGSL,
  SPAWN_WAVE_WGSL,
  STEP_BULLETS_U32_OFFSET,
  STEP_EASY_WGSL,
  STEP_SHIP_VULN_U32_OFFSET,
  STEP_UNIFORM_BYTES,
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
import {
  DESKTOP_MAX_BIND_BYTES,
  MOBILE_MAX_BIND_BYTES,
  STEP_UNIFORM_STRIDE,
  WebGPUEasyEngine,
  probeWebGPUAvailability,
} from '../mods/gpu-easy.js';
import {
  EASY_DEFAULT_SETTINGS,
  EASY_SETTINGS_STORAGE_KEY,
  NON_EASY_GPU_MIN_WAVE,
  createEasyController,
  hasExplicitGpuOptOut,
  hasForceGpuQueryFlag,
  initEasyButtonMod,
  sanitizeEasySettings,
} from '../mods/easy-button.js';
import { createUnboundedScoreController, initUnboundedScoreMod } from '../mods/unbounded-score.js';
import {
  DEFAULT_CPU_RESERVOIR_THRESHOLD,
  DEFAULT_CPU_RESERVOIR_WINDOW,
  DEFAULT_GPU_RESERVOIR_THRESHOLD,
  DEFAULT_GPU_RESERVOIR_WINDOW,
  RockReservoir,
  computeWaveRockCountBigInt,
  generateEdgeRockParams,
} from '../mods/rock-reservoir.js';
import { rectsOverlap } from '../mods/window-manager.js';
import { GameState, ROCK_TIERS, VIRTUAL_HEIGHT, VIRTUAL_WIDTH } from '../src/constants.js';
import { IndexedFramebuffer, loadGraphicsAssets } from '../src/assets.js';
import { YaacEngine } from '../src/engine.js';
import { RockPool } from '../src/rocks.js';
import {
  buildCpuEpochState,
  buildSpriteRowMasks,
  computeWaveMaxHalf,
  markEpochRockHot,
  materializeSingleEpochRock,
  queryEpochAllHits,
  queryEpochFirstHit,
  shouldCompactRocks,
} from '../src/spatial_ballistics.js';
import {
  DENSE_F32_THRESHOLD,
  DOUBLE_BUFFER_EPOCH_THRESHOLD,
  WASM32_MAX_BYTES,
  allocRockPoolMemory,
  computeRockPoolLayout,
  estimateRockPoolBytes,
  getMaxDenseRockCap,
  isWasmSimdEnabled,
  setWasmSimdEnabled,
} from '../src/wasm_simd.js';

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
    nonEasyMode: false,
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
    onOutOfMemory: null,
    setNonEasyMode(v) {
      mock.nonEasyMode = Boolean(v);
    },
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
    emitFakeSync({ deltaScore = 250n, k64 = 0, k48 = 0, k32 = 0, k24 = 1, bulletKills = 1, shieldKills = 0, bulletsHit = 1, rocksAlive = 5, shipHit = false } = {}) {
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
      u32[10] = shipHit ? 1 : 0;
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
  let writtenStep = null;
  let writtenBullets = null;
  gpuEng.stepUniformBuf = { tag: 'step' };
  gpuEng.bulletStepUniformBuf = { tag: 'bullets' };
  gpuEng.device = {
    queue: {
      writeBuffer(buf, _offset, data, srcOff = 0, len = data.byteLength) {
        const view = ArrayBuffer.isView(data)
          ? new Uint32Array(data.buffer.slice(data.byteOffset + srcOff, data.byteOffset + srcOff + len))
          : new Uint32Array(data.slice(0));
        if (buf === gpuEng.stepUniformBuf) writtenStep = view;
        if (buf === gpuEng.bulletStepUniformBuf) writtenBullets = view;
      },
    },
  };
  const bullets = [];
  for (let i = 1; i <= 200; i++) {
    bullets.push({ x: i, y: 100, vx: 1, vy: 0, _gpuId: i, dead: false });
  }
  gpuEng._packStepUniforms({ ship: { x: 250, y: 200, vx: 0, vy: 0, shieldOn: false }, bullets, tick: 10, config: { drawShrapnel: false } });
  assert.equal(writtenStep[7], MAX_GPU_BULLETS);
  // First uploaded bullet must be newest-window start: 200 - 128 + 1 = 73!
  assert.equal(writtenBullets[4], 200 - MAX_GPU_BULLETS + 1);
  assert.equal(writtenBullets[(MAX_GPU_BULLETS - 1) * 8 + 4], 200);

  assert.ok(STEP_EASY_WGSL.includes('array<atomic<u32>, 1152>'));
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
  const stepBulletOffsets = [];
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
  gpuEng.bulletStepUniformBuf = fakeBuf();
  gpuEng.epochRebuildUniformBuf = fakeBuf();
  gpuEng.dispatchArgsBuf = fakeBuf();
  gpuEng.activeDispatchArgsBuf = fakeBuf();
  gpuEng.countersBuf = fakeBuf();
  gpuEng.slabCellCountsBuf = fakeBuf();
  gpuEng.activeRangesBuf = fakeBuf();
  gpuEng.bucketRockIdsBuf = fakeBuf();
  gpuEng.stagingBufs = [fakeBuf(), fakeBuf()];
  gpuEng.countBufs = [fakeBuf(), fakeBuf()];
  gpuEng.preparePipeline = {};
  gpuEng.rebaseCompactPipeline = {};
  gpuEng.countBucketsPipeline = {};
  gpuEng.prefixSumBucketsPipeline = {};
  gpuEng.scatterBucketsPipeline = {};
  gpuEng.activePrepPipeline = {};
  gpuEng.findWinnersPipeline = {};
  gpuEng.stepPipeline = {};
  gpuEng.finalizePipeline = {};
  gpuEng.prepareBindGroups = [{}, {}];
  gpuEng.rebaseCompactBindGroups = [{}, {}];
  gpuEng.countBucketsBindGroups = [{}, {}];
  gpuEng.prefixSumBucketsBindGroups = [{}, {}];
  gpuEng.scatterBucketsBindGroups = [{}, {}];
  gpuEng.activePrepBindGroups = [{}, {}];
  gpuEng.findWinnersBindGroups = [{}, {}];
  gpuEng.stepBindGroups = [{}, {}];
  gpuEng.finalizeBindGroups = [{}, {}];
  gpuEng.bulletStepBindGroup = {};
  gpuEng.epochValid = true;
  gpuEng.epochDt = 0;
  gpuEng.spawnWave = () => { gpuEng.lastKnownRocksAlive = 1000; return true; };
  gpuEng.uploadFromRocks = () => { gpuEng.lastKnownRocksAlive = 1000; return true; };
  gpuEng.renderFrame = () => {};
  gpuEng.setSyncTicks = () => {};
  gpuEng.readBackRocks = async () => [];
  gpuEng.device = {
    queue: {
      writeBuffer(buf, dstOff, data, srcOff, len) {
        writes.push({ buf, dstOff, len });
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
            setBindGroup(idx, _bg, dyn) {
              if (pipe === gpuEng.stepPipeline && idx === 0) stepOffsets.push(dyn?.[0] ?? -1);
              if (pipe === gpuEng.stepPipeline && idx === 1) stepBulletOffsets.push(dyn?.[0] ?? -1);
              if (pipe === gpuEng.finalizePipeline && idx === 0) finPasses.push(dyn?.[0] ?? -1);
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
  stepBulletOffsets.length = 0;
  finPasses.length = 0;

  // 1) advanceMs(55) at gpuSpeed=4 -> 4 batched sub-steps in 1 command encoder + 1 queue.submit!
  const stepped = engine.advanceMs(55);
  assert.equal(stepped, 4);
  assert.equal(submits.length, 1, '4x GPU sub-steps must submit in 1 queue.submit');
  assert.deepEqual(stepOffsets, [0, STEP_UNIFORM_STRIDE, STEP_UNIFORM_STRIDE * 2, STEP_UNIFORM_STRIDE * 3]);
  assert.deepEqual(stepBulletOffsets, [0, BULLET_STEP_UNIFORM_STRIDE, BULLET_STEP_UNIFORM_STRIDE * 2, BULLET_STEP_UNIFORM_STRIDE * 3]);
  assert.deepEqual(finPasses, [STEP_UNIFORM_STRIDE * 3], 'finalizePass runs once at the end of the batch');
  assert.equal(writes[0].len, 4 * STEP_UNIFORM_STRIDE);

  // 2) Zero-bullet sub-step skips bulletStepUniformBuf upload completely & binds offset 0!
  writes.length = 0;
  stepBulletOffsets.length = 0;
  gpuEng.stepTick({ ship: engine.ship, bullets: [], tick: engine.tick, config: engine.config });
  assert.equal(writes.some((w) => w.buf === gpuEng.bulletStepUniformBuf), false, 'zero-bullet step skips bullet uniform upload');
  assert.deepEqual(stepBulletOffsets, [0]);

  // 3) stepTicks(6) -> batches all 6 sub-steps into 1 queue.submit!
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
      limits: { maxStorageBufferBindingSize: 2048 * 1024 * 1024 },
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
      maxStorageBufferBindingSize: 2048 * 1024 * 1024,
      maxBufferSize: 2048 * 1024 * 1024,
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
      Math.floor((1536 * 1024 * 1024) / ROCK_STRIDE_BYTES),
      'desktop maxRockCapacity must clamp 2 GiB device limit down to 1536 MiB (supporting Wave 10M+)',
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

    // Bitmask grid query mirroring STEP_EASY_WGSL (32x25 16px cells).
    const gx = Math.max(0, Math.min(BULLET_GRID_COLS - 1, Math.floor(rcx / 16)));
    const gy = Math.max(0, Math.min(BULLET_GRID_ROWS - 1, Math.floor(rcy / 16)));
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
  gpuEng.epochValid = true;
  gpuEng.epochDt = 1;
  gpuEng.stepUniformBuf = fakeBuf('stepUniform');
  gpuEng.epochRebuildUniformBuf = fakeBuf('epochRebuildUniform');
  gpuEng.dispatchArgsBuf = fakeBuf('dispatchArgs');
  gpuEng.activeDispatchArgsBuf = fakeBuf('activeDispatchArgs');
  gpuEng.countersBuf = fakeBuf('counters');
  gpuEng.renderIndirectBuf = fakeBuf('renderIndirect');
  gpuEng.renderGpuStateBuf = fakeBuf('renderGpuState');
  gpuEng.slabCellCountsBuf = fakeBuf('slabCellCounts');
  gpuEng.activeRangesBuf = fakeBuf('activeRanges');
  gpuEng.bucketRockIdsBuf = fakeBuf('bucketRockIds');
  gpuEng.stagingBufs = [fakeBuf('staging0'), fakeBuf('staging1')];
  gpuEng.countBufs = [fakeBuf('count0'), fakeBuf('count1')];
  gpuEng.rockBufs = [fakeBuf('rock0'), fakeBuf('rock1')];
  gpuEng.preparePipeline = 'PREP';
  gpuEng.rebaseCompactPipeline = 'REBASE_COMPACT';
  gpuEng.countBucketsPipeline = 'COUNT_BUCKETS';
  gpuEng.prefixSumBucketsPipeline = 'PREFIX_SUM_BUCKETS';
  gpuEng.scatterBucketsPipeline = 'SCATTER_BUCKETS';
  gpuEng.activePrepPipeline = 'ACTIVE_PREP';
  gpuEng.findWinnersPipeline = 'FIND_WINNERS';
  gpuEng.stepPipeline = 'STEP';
  gpuEng.finalizePipeline = 'FINALIZE';
  gpuEng.prepareBindGroups = ['P0', 'P1'];
  gpuEng.rebaseCompactBindGroups = ['RC0', 'RC1'];
  gpuEng.countBucketsBindGroups = ['CB0', 'CB1'];
  gpuEng.prefixSumBucketsBindGroups = ['PSB0', 'PSB1'];
  gpuEng.scatterBucketsBindGroups = ['SB0', 'SB1'];
  gpuEng.activePrepBindGroups = ['AP0', 'AP1'];
  gpuEng.findWinnersBindGroups = ['FW0', 'FW1'];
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

  // 1) Below threshold (100 dead / 5000 tail): no REBASE_COMPACT pass, ping stays 0!
  passes.length = 0;
  gpuEng.ping = 0;
  gpuEng.epochValid = true;
  gpuEng.epochDt = 1;
  gpuEng.lastKnownDeadCount = 100;
  gpuEng.lastKnownTailCount = 5000;
  gpuEng.commitSubSteps(1);
  assert.equal(passes.includes('REBASE_COMPACT'), false, 'must skip compaction when dead < threshold');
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
  assert.equal(passes[1], 'REBASE_COMPACT');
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
  assert.equal(passes.includes('REBASE_COMPACT'), true, 'readBackRocks compacts leftover tombstones');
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

test('Wave D: analytical ballistics & fixed-point pos(t) + backProject match step-by-step across 10,000+ steps & wraps', async () => {
  const {
    ROCK_POS_SCALE,
    ROCK_VEL_BIAS,
    ROCK_VEL_SCALE,
    backProjectFixedPointOrigin,
    evalAnalyticalCpuPos,
    evalFixedPointPos,
    quantizeRockX,
    quantizeRockY,
    stepSingleCpuRock,
  } = await import('../src/spatial_ballistics.js');
  const { RockPool } = await import('../src/rocks.js');
  const { wrapDir } = await import('../src/constants.js');

  const cases = [
    { x: 0.125, y: 64.25, vx: -2.5, vy: 2.5, size: 64, frame: 1, spin: -1 },
    { x: 499.875, y: 447.75, vx: 2.34375, vy: -2.1875, size: 48, frame: 17, spin: 1 },
    { x: 250.5, y: 32.0, vx: -4.875, vy: -4.75, size: 32, frame: 32, spin: 0 },
    { x: 499.0, y: 24.0, vx: 5.0, vy: 5.0, size: 24, frame: 9, spin: -1 },
  ];

  // Fixed-point 0-ULP exactness over 10,000 steps per case (40,000 total steps + rebase every 16 steps)
  for (const c of cases) {
    let qx = quantizeRockX(c.x);
    let qy = quantizeRockY(c.y, c.size);
    const dvx = Math.round(c.vx * ROCK_VEL_SCALE);
    const dvy = Math.round(c.vy * ROCK_VEL_SCALE);
    let fr = c.frame;

    const qxStart = qx;
    const qyStart = qy;
    const frStart = fr;
    for (let t = 1; t <= 10000; t++) {
      const next = evalFixedPointPos(qx, qy, dvx, dvy, c.size, fr, c.spin, 1);
      qx = next.qx;
      qy = next.qy;
      fr = next.frame;
      const closed = evalFixedPointPos(qxStart, qyStart, dvx, dvy, c.size, frStart, c.spin, t);
      assert.equal(closed.qx, qx, `qx mismatch at t=${t}`);
      assert.equal(closed.qy, qy, `qy mismatch at t=${t}`);
      assert.equal(closed.frame, fr, `frame mismatch at t=${t}`);

      if (t <= 32) {
        const back = backProjectFixedPointOrigin(qx, qy, dvx, dvy, c.size, fr, c.spin, t);
        assert.equal(back.qx0, qxStart, `backProject qx0 mismatch at t=${t}`);
        assert.equal(back.qy0, qyStart, `backProject qy0 mismatch at t=${t}`);
        assert.equal(back.frame0, frStart, `backProject frame0 mismatch at t=${t}`);
      }
    }
  }

  // CPU analytical pos vs stepSingleCpuRock over T=16 epoch across boundary wraps
  const pool = new RockPool(8);
  for (const c of cases) {
    pool.add(c.size, c.x, c.y, c.vx, c.vy, c.frame, c.spin, false);
  }
  const orig = cases.map((c) => ({ ...c }));
  for (let dt = 1; dt <= 16; dt++) {
    for (let i = 0; i < cases.length; i++) {
      stepSingleCpuRock(pool, i);
      const ana = evalAnalyticalCpuPos(orig[i].x, orig[i].y, orig[i].vx, orig[i].vy, orig[i].size, orig[i].frame, orig[i].spin, dt);
      assert.equal(pool.getIx(i), Math.round(ana.x), `CPU ix mismatch i=${i} dt=${dt}`);
      assert.equal(pool.getIy(i), Math.round(ana.y), `CPU iy mismatch i=${i} dt=${dt}`);
      assert.equal(pool.getFrame(i), ana.frame, `CPU frame mismatch i=${i} dt=${dt}`);
    }
  }
  assert.equal(ROCK_POS_SCALE / ROCK_VEL_SCALE, 4);
  assert.equal(ROCK_VEL_BIAS, 1024);
  assert.equal(wrapDir(0), 32);
});

test('Wave D: temporal T=16/T=8 spatial bucketing matches brute-force collision across toroidal wraps, splits & repulsor deflections', async () => {
  const {
    TEMPORAL_MASK_WORDS,
    buildActiveCellMask208,
    buildCpuEpochState,
    evalAnalyticalCpuPos,
    markEpochRockHot,
    materializeAllEpochRocks,
    queryEpochAllHits,
    queryEpochFirstHit,
  } = await import('../src/spatial_ballistics.js');
  const { RockPool, rockRadius, unpackRockSize } = await import('../src/rocks.js');

  for (const fastRocks of [false, true]) {
    const horizon = fastRocks ? 8 : 16;
    const maxV = fastRocks ? 5.0 : 2.5;
    const pool = new RockPool(4500);
    let seed = fastRocks ? 0xCAFEBABE : 0xDEADBEEF;
    const rnd = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    const sizes = [24, 32, 48, 64];
    for (let i = 0; i < 4200; i++) {
      const sz = sizes[i & 3];
      // Concentrate many rocks near all 4 screen boundaries/corners to stress toroidal wrap buckets.
      const x = i % 3 === 0 ? (rnd() < 0.5 ? rnd() * 20 : 480 + rnd() * 19.5) : rnd() * 499;
      const y = i % 3 === 0 ? (rnd() < 0.5 ? sz + rnd() * 20 : 380 + sz + rnd() * 19.5) : sz + rnd() * 399;
      const vx = (rnd() * 2 - 1) * maxV;
      const vy = (rnd() * 2 - 1) * maxV;
      pool.add(sz, x, y, vx, vy, (i % 32) + 1, i % 2 === 0 ? 1 : -1, false);
    }

    const epoch = buildCpuEpochState(pool, fastRocks, null);
    assert.equal(epoch.active, true);
    assert.equal(epoch.horizon, horizon);

    // Add hot split/fast rocks mid-epoch and deflect a few epoch rocks (marking them hot)
    for (let h = 0; h < 20; h++) {
      const idx = pool.add(32, rnd() * 499, 32 + rnd() * 399, 8.5, -7.5, 5, 1, false);
      markEpochRockHot(epoch, idx, true);
    }
    for (let d = 5; d < 100; d += 25) {
      pool.vx[d] = -pool.vx[d] * 2.5;
      markEpochRockHot(epoch, d, true);
    }

    const bruteFirstHit = (dt, qx, qy, qr) => {
      for (let j = 0; j < pool.length; j++) {
        const p = pool.packed[j];
        if (p < 0) continue;
        const sz = unpackRockSize(p);
        let rx;
        let ry;
        if (j >= epoch.epochRockCount || (epoch.hotBits[j >>> 5] & (1 << (j & 31))) !== 0) {
          rx = pool.x[j];
          ry = pool.y[j];
        } else {
          const ana = evalAnalyticalCpuPos(pool.x[j], pool.y[j], pool.vx[j], pool.vy[j], sz, 1, 1, dt);
          rx = ana.x;
          ry = ana.y;
        }
        const dx = qx - (rx + sz * 0.5);
        const dy = qy - (ry - sz * 0.5);
        const r = qr + rockRadius(sz);
        if (dx * dx + dy * dy < r * r) return j;
      }
      return -1;
    };

    const bruteAllHits = (dt, qx, qy, qr) => {
      const out = [];
      for (let j = 0; j < pool.length; j++) {
        const p = pool.packed[j];
        if (p < 0) continue;
        const sz = unpackRockSize(p);
        let rx;
        let ry;
        if (j >= epoch.epochRockCount || (epoch.hotBits[j >>> 5] & (1 << (j & 31))) !== 0) {
          rx = pool.x[j];
          ry = pool.y[j];
        } else {
          const ana = evalAnalyticalCpuPos(pool.x[j], pool.y[j], pool.vx[j], pool.vy[j], sz, 1, 1, dt);
          rx = ana.x;
          ry = ana.y;
        }
        const dx = qx - (rx + sz * 0.5);
        const dy = qy - (ry - sz * 0.5);
        const r = qr + rockRadius(sz);
        if (dx * dx + dy * dy < r * r) out.push(j);
      }
      return out;
    };

    const hits = [];
    for (let dt = 1; dt <= horizon; dt++) {
      epoch.dt = dt;
      for (let q = 0; q < 40; q++) {
        const qx = q < 10 ? (q & 1 ? 498 : 2) : rnd() * 500;
        const qy = q < 10 ? (q & 2 ? 398 : 2) : rnd() * 400;
        const qr = q % 5 === 0 ? 15 : 3;
        const gotFirst = queryEpochFirstHit(pool, epoch, dt, qx, qy, qr);
        const expFirst = bruteFirstHit(dt, qx, qy, qr);
        assert.equal(gotFirst, expFirst, `firstHit mismatch fast=${fastRocks} dt=${dt} q=${q}`);

        hits.length = 0;
        queryEpochAllHits(pool, epoch, dt, qx, qy, qr, hits);
        const expAll = bruteAllHits(dt, qx, qy, qr);
        assert.deepEqual(hits, expAll, `allHits mismatch fast=${fastRocks} dt=${dt} q=${q}`);
      }
    }

    // Verify buildActiveCellMask208 covers every rock colliding with bullets/ship at dt=horizon
    const bullets = [
      { x: 2, y: 10, width: 8, height: 8, radius: 3, dead: false },
      { x: 492, y: 396, width: 8, height: 8, radius: 3, dead: false },
    ];
    const ship = { x: 482, y: 24, width: 32, height: 32, radius: 15, alive: true };
    const mask = new Uint32Array(TEMPORAL_MASK_WORDS);
    buildActiveCellMask208(mask, {
      bullets,
      bulletStart: 0,
      bulletCount: bullets.length,
      ship,
      includeShip: true,
      tick: 5,
      respawnEndTick: 0,
      dt: horizon,
      fastRocks,
    });
    for (let c = 0; c < 208; c++) {
      const active = (mask[c >>> 5] & (1 << (c & 31))) !== 0;
      if (active) continue;
      for (let k = epoch.cellStart[c]; k < epoch.cellStart[c + 1]; k++) {
        const idx = epoch.bucketRockIdx[k];
        if ((epoch.hotBits[idx >>> 5] & (1 << (idx & 31))) !== 0) continue;
        const sz = unpackRockSize(pool.packed[idx]);
        const ana = evalAnalyticalCpuPos(pool.x[idx], pool.y[idx], pool.vx[idx], pool.vy[idx], sz, 1, 1, horizon);
        const rcx = ana.x + sz * 0.5;
        const rcy = ana.y - sz * 0.5;
        const rr = rockRadius(sz);
        for (const b of bullets) {
          const dx = (b.x + 4) - rcx;
          const dy = (b.y - 4) - rcy;
          assert.ok(dx * dx + dy * dy >= (3 + rr) * (3 + rr), `masked-out cell ${c} hit bullet`);
        }
        const sdx = (ship.x + 16) - rcx;
        const sdy = (ship.y - 16) - rcy;
        assert.ok(sdx * sdx + sdy * sdy >= (15 + rr) * (15 + rr), `masked-out cell ${c} hit ship`);
      }
    }

    materializeAllEpochRocks(pool, epoch);
    assert.equal(epoch.active, false);
  }
});

test('Wave D: SCORE+ O(1) cachedRocksLeft matches O(N) ground-truth across wave starts, splits, kills & lazy compaction', async () => {
  const assets = await getAssets();
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.41 });
  const fakeStorage = {
    _m: new Map(),
    getItem(k) { return this._m.get(k) ?? null; },
    setItem(k, v) { this._m.set(k, String(v)); },
  };
  const scoreCtrl = createUnboundedScoreController({ engine, storage: fakeStorage });
  const easyCtrl = createEasyController({ engine });

  const countGroundTruth = () => {
    const remBySize = { 64: 10, 48: 7, 32: 3, 24: 1 };
    const bySize = { 64: 0, 48: 0, 32: 0, 24: 0 };
    let live = 0;
    let total = 0;
    for (let i = 0; i < engine.rocks.length; i++) {
      const r = engine.rocks[i];
      if (!r || r.dead) continue;
      live++;
      bySize[r.size] = (bySize[r.size] || 0) + 1;
      total += remBySize[r.size] || 1;
    }
    return { live, total, bySize };
  };

  scoreCtrl.startAtWave(5000);
  easyCtrl.toggle();
  engine.setAction('fire', true);
  engine.setAction('shield', true);

  for (let t = 0; t < 45; t++) {
    engine.stepTick();
    const got = scoreCtrl.getStats().rocksLeft;
    const exp = countGroundTruth();
    assert.equal(got.live, exp.live, `live mismatch at tick ${t}`);
    assert.equal(got.total, exp.total, `total kills remaining mismatch at tick ${t}`);
    assert.deepEqual(got.bySize, exp.bySize, `bySize mismatch at tick ${t}`);
  }
});

test('Wave D: GPU temporal bucketing + 16x speed + discard-free COMPUTE_RASTER_WGSL & readBackRocks rebase', async () => {
  const assets = await getAssets();
  const { COMPUTE_RASTER_WGSL, STEP_UNIFORM_BYTES } = await import('../mods/gpu-easy-shaders.js');
  assert.ok(STEP_UNIFORM_BYTES <= STEP_UNIFORM_STRIDE);
  assert.ok(COMPUTE_RASTER_WGSL.includes('textureStore(outTex'));
  assert.ok(!COMPUTE_RASTER_WGSL.includes('discard'), 'COMPUTE_RASTER_WGSL must be discard-free');

  const prevBufUsage = globalThis.GPUBufferUsage;
  const prevTexUsage = globalThis.GPUTextureUsage;
  const prevShaderStage = globalThis.GPUShaderStage;
  const prevMapMode = globalThis.GPUMapMode;
  globalThis.GPUBufferUsage = { UNIFORM: 1, STORAGE: 2, COPY_SRC: 4, COPY_DST: 8, INDIRECT: 16, MAP_READ: 32 };
  globalThis.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4, STORAGE_BINDING: 8 };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode = { READ: 1 };

  try {
    const dispatches = [];
    const pipelineTags = new Map();
    const makeTag = (code) => {
      if (code.includes('textureStore(outTex')) return 'COMPUTE_RASTER';
      if (code.includes('slabCellCounts') && code.includes('atomicAdd')) return 'COUNT_BUCKETS';
      if (code.includes('slabCellStart') && code.includes('slabCellWrite') && !code.includes('bucketRockIds')) return 'PREFIX_SUM_BUCKETS';
      if (code.includes('bucketRockIds') && code.includes('slabCellWrite')) return 'SCATTER_BUCKETS';
      if (code.includes('rocksOut[out_idx]') && code.includes('local_invocation_id')) return 'REBASE_COMPACT';
      if (code.includes('is_bucket_active_800')) return 'BUILD_ACTIVE_PREP';
      if (code.includes('bulletDeadId') && code.includes('activeRanges')) return 'STEP_EASY';
      if (code.includes('renderIndirect')) return 'FINALIZE_TICK';
      if (code.includes('dispatchArgs.x')) return 'PREPARE';
      if (code.includes('pcg_hash') && code.includes('SpawnUniforms')) return 'SPAWN_WAVE';
      if (code.includes('@fragment')) return 'RENDER';
      return 'OTHER';
    };

    const stagingData = new Uint32Array(COUNTERS_U32);
    const mockDevice = {
      limits: { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
      lost: new Promise(() => {}),
      queue: {
        writeTexture() {},
        writeBuffer() {},
        submit() {},
      },
      createCommandEncoder() {
        return {
          clearBuffer() {},
          copyBufferToBuffer() {},
          beginComputePass() {
            let tag = '?';
            return {
              setPipeline(p) { tag = pipelineTags.get(p) || '?'; },
              setBindGroup() {},
              dispatchWorkgroups(x, y = 1, z = 1) { dispatches.push({ tag, kind: 'direct', x, y, z }); },
              dispatchWorkgroupsIndirect() { dispatches.push({ tag, kind: 'indirect' }); },
              end() {},
            };
          },
          beginRenderPass() {
            return {
              setPipeline() {},
              setBindGroup() {},
              draw(vc, ic) { dispatches.push({ tag: 'RENDER_DRAW', vc, ic }); },
              drawIndirect(buf) { dispatches.push({ tag: 'RENDER_INDIRECT', buf }); },
              end() {},
            };
          },
          finish() { return {}; },
        };
      },
      createTexture() { return { createView() { return {}; }, destroy() {} }; },
      createSampler() { return {}; },
      createBuffer(desc) {
        return {
          size: desc.size,
          destroy() {},
          mapAsync: async () => {},
          getMappedRange: () => stagingData.buffer,
          unmap() {},
        };
      },
      createShaderModule({ code }) { return { tag: makeTag(code) }; },
      createBindGroupLayout() { return {}; },
      createPipelineLayout() { return {}; },
      createComputePipelineAsync: async (desc) => {
        const p = {};
        pipelineTags.set(p, desc.compute.module.tag);
        return p;
      },
      createRenderPipelineAsync: async () => ({}),
      createBindGroup() { return {}; },
    };

    const mockCanvas = {
      hidden: true,
      getContext(type) {
        return type === 'webgpu'
          ? { configure() {}, getCurrentTexture() { return { createView() { return {}; } }; } }
          : null;
      },
    };
    const gpuEng = new WebGPUEasyEngine({ canvas: mockCanvas, assets, isMobile: false });
    const ok = await gpuEng.init({
      supported: true,
      isMobile: false,
      maxStorageBufferBindingSize: 256 * 1024 * 1024,
      maxBufferSize: 256 * 1024 * 1024,
      adapter: { requestDevice: async () => mockDevice },
    });
    assert.equal(ok, true);
    gpuEng.setActive(true);

    // Spawn Wave 10 (8 rocks <= COMPUTE_RASTER_THRESHOLD=128) -> vertex drawIndirect, then Wave 100,000 (250k > 128) -> COMPUTE_RASTER (32x25)
    assert.equal(gpuEng.spawnWave(10), true);
    dispatches.length = 0;
    gpuEng.renderFrame({ ship: null, bullets: [], stars: [], rockSetIndex: 0, tick: 0, config: { drawStarfield: true, drawShrapnel: true } });
    assert.ok(dispatches.some((d) => d.tag === 'RENDER_INDIRECT' && d.buf === gpuEng.renderIndirectBuf), 'Wave 10 uses vertex drawIndirect rock pass');

    assert.equal(gpuEng.spawnWave(100000), true);
    assert.equal(gpuEng.epochValid, false);
    dispatches.length = 0;
    gpuEng.renderFrame({ ship: null, bullets: [], stars: [], rockSetIndex: 0, tick: 0, config: { drawStarfield: true, drawShrapnel: true } });
    assert.equal(gpuEng.epochValid, true, 'renderFrame lazy-builds temporal buckets when dense');
    assert.ok(!dispatches.some((d) => d.tag === 'REBASE_COMPACT'), 'initial dt=0 dead=0 rebuild skips REBASE_COMPACT');
    assert.ok(dispatches.some((d) => d.tag === 'COMPUTE_RASTER' && d.x === 32 && d.y === 25), 'dense wave dispatches 32x25 compute tile rasterizer');
    assert.ok(dispatches.some((d) => d.tag === 'RENDER_DRAW' && d.vc === 6 && d.ic === 1), 'render pass blits raster quad without vertex rock quads');
    assert.ok(!dispatches.some((d) => d.tag === 'RENDER_INDIRECT' && d.buf === gpuEng.renderIndirectBuf), 'dense wave skips vertex drawIndirect rock pass');

    // Warm 1 substep (grows capacity headroom cleanly if needed), then test 16x batch across T=16 rollover (14 -> 15 -> 16 -> rebuild -> 1 -> 2)
    const fakeEngine = { ship: { x: 250, y: 200, vx: 0, vy: 0, dir: 1, shieldOn: true }, bullets: [], tick: 1, config: { drawShrapnel: true } };
    gpuEng.packSubStep(0, fakeEngine);
    gpuEng.commitSubSteps(1);
    gpuEng.epochDt = 14;
    dispatches.length = 0;
    for (let s = 0; s < 4; s++) gpuEng.packSubStep(s, fakeEngine);
    gpuEng.commitSubSteps(4);
    assert.equal(gpuEng.epochDt, 2, 'epochDt wrapped cleanly across T=16 boundary inside a 4x batch (14 -> 15 -> 16 -> rebuild -> 1 -> 2)');
    assert.ok(dispatches.some((d) => d.tag === 'REBASE_COMPACT'), 'epoch boundary triggered REBASE_COMPACT');
    assert.equal(dispatches.filter((d) => d.tag === 'BUILD_ACTIVE_PREP').length, 4, 'all 4 substeps dispatched bucketed activePrep');
    assert.equal(dispatches.filter((d) => d.tag === 'STEP_EASY').length, 4, 'all 4 substeps dispatched STEP_EASY reading activeRanges directly');

    // readBackRocks rebases non-zero epochDt back to t0=0 before mapping
    dispatches.length = 0;
    stagingData[12] = 0;
    stagingData[13] = 250000;
    gpuEng.lastKnownRocksAlive = 250000;
    gpuEng.lastKnownTailCount = 250000;
    gpuEng.lastKnownDeadCount = 0;
    await gpuEng.readBackRocks(10);
    assert.ok(dispatches.some((d) => d.tag === 'REBASE_COMPACT'), 'readBackRocks rebases epochDt before CPU copy');
    assert.equal(gpuEng.epochDt, 0);

    gpuEng.destroy();
  } finally {
    if (prevMapMode === undefined) delete globalThis.GPUMapMode;
    else globalThis.GPUMapMode = prevMapMode;
    if (prevBufUsage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = prevBufUsage;
    if (prevTexUsage === undefined) delete globalThis.GPUTextureUsage;
    else globalThis.GPUTextureUsage = prevTexUsage;
    if (prevShaderStage === undefined) delete globalThis.GPUShaderStage;
    else globalThis.GPUShaderStage = prevShaderStage;
  }
});

test('Wave D regressions: destructoShield=true & shieldActive=false hit, mid-epoch _pool materialization (uploadFromRocks + cloneRocks), and _drawRocksEpochFrontToBack parity across dt=1..16', async () => {
  const assets = await getAssets();
  const prevWasm = isWasmSimdEnabled();
  try {
    // (a) destructoShield=true && shieldActive=false mid-epoch ship collision must NOT strand rock in hotBits
    {
      let s = 424242;
      const rng = () => ((s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296);
      const e = new YaacEngine(assets, { instantTransitions: true, rng });
      e.startNewGame();
      e.wave = 5000;
      e._initWave(5000);
      e.respawnEndTick = 0;
      e.destructoShield = true;
      e.repulsorShield = true;
      e._skipRender = true;

      // Advance 4 ticks so epoch is active (dt=4), pick a live rock and park the ship onto its materialized pos(4)
      for (let t = 0; t < 4; t++) e.stepTick();
      assert.equal(e._epoch.active, true);
      assert.equal(e._epoch.dt, 4);
      const rIdx = 100;
      const rSnap = e.rocks[rIdx]; // Wait: reading e.rocks[rIdx] materializes epoch; re-enter mid-epoch by stepping 4 more ticks!
      assert.equal(rSnap.dead, false);
      for (let t = 0; t < 4; t++) e.stepTick();
      assert.equal(e._epoch.active, true);
      assert.equal(e._epoch.dt, 4);

      // Move ship directly onto rock rIdx's analytical pos(dt=4) with shield OFF and destructoShield=true
      const p0 = e._rockPool.packed[rIdx];
      const vx = e._rockPool.vx[rIdx];
      const vy = e._rockPool.vy[rIdx];
      const x4 = e._rockPool.x[rIdx] + vx * 4;
      const y4 = e._rockPool.y[rIdx] - vy * 4;
      const sz = ((p0 >>> 20) & 3) === 0 ? 24 : (((p0 >>> 20) & 3) === 1 ? 32 : (((p0 >>> 20) & 3) === 2 ? 48 : 64));
      e.ship.x = ((x4 + sz * 0.5) % VIRTUAL_WIDTH + VIRTUAL_WIDTH) % VIRTUAL_WIDTH;
      e.ship.y = ((y4 - sz * 0.5) % VIRTUAL_HEIGHT + VIRTUAL_HEIGHT) % VIRTUAL_HEIGHT;
      e.ship.vx = 0;
      e.ship.vy = 0;
      e.setAction('shield', false);
      e.ship.shieldOn = false;
      e.stepTick(); // dt=5 -> collision occurs!

      assert.equal(e.ship.hp, 0, 'unshielded ship collision sets hp=0');
      assert.equal((e._epoch.hotBits[rIdx >>> 5] & (1 << (rIdx & 31))) === 0, true, 'rock must NOT be marked hot when shieldActive=false');
      assert.equal(e._epoch.hotList.includes(rIdx), false);
      assert.equal(e._rockPool.isDead(rIdx), false, 'rock stays alive & active');
    }

    // (b) rocks._pool materializes mid-epoch (dt>0) for uploadFromRocks AND SCORE+ cloneRocks (skipping dead rocks)
    {
      const e = new YaacEngine(assets, { instantTransitions: true });
      e.startNewGame();
      e.wave = 5000;
      e._initWave(5000);
      e.respawnEndTick = 0;
      e._skipRender = true;
      for (let t = 0; t < 10; t++) e.stepTick();
      assert.equal(e._epoch.active, true);
      assert.equal(e._epoch.dt, 10);

      // Kill rock 0 via pool.setDead directly to verify cloneRocks skips dead rocks too
      const lenBeforeKill = e._rockPool.length;
      const expX1 = e._rockPool.x[1] + e._rockPool.vx[1] * 10;
      const expectedX1 = expX1 - Math.floor((expX1 + 0.5) / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
      e._rockPool.setDead(0, true);

      const scoreCtrl = createUnboundedScoreController({ engine: e });
      const exported = JSON.parse(scoreCtrl.exportSaveJson());
      assert.equal(exported.engineState.rocks.length, lenBeforeKill - 1, 'cloneRocks skips dead rocks');
      assert.ok(Math.abs(exported.engineState.rocks[0].x - expectedX1) < 1e-9, 'cloneRocks gets materialized mid-epoch position');
      scoreCtrl.destroy();

      // Re-enter mid-epoch (dt=8) and verify WebGPUEasyEngine.uploadFromRocks gets materialized positions
      for (let t = 0; t < 8; t++) e.stepTick();
      assert.equal(e._epoch.active, true);
      assert.equal(e._epoch.dt, 8);
      const expX2 = e._rockPool.x[2] + e._rockPool.vx[2] * 8;
      const expectedX2 = expX2 - Math.floor((expX2 + 0.5) / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
      let uploadedRock2 = null;
      const gpuMock = new WebGPUEasyEngine({ assets, isMobile: false });
      gpuMock.ready = true;
      gpuMock.rockCapacity = 32768;
      gpuMock.rockBufs = [{}, {}];
      gpuMock._ensureRockCapacity = () => true;
      gpuMock._resetGpuBuffersForWave = () => {};
      gpuMock.device = {
        queue: {
          writeBuffer(bufTarget, _off, data) {
            if (bufTarget === gpuMock.rockBufs[0] && data instanceof ArrayBuffer && !uploadedRock2) {
              uploadedRock2 = readPackedRock8(new Uint32Array(data), 2);
            }
          },
          submit() {},
        },
        createCommandEncoder() { return { clearBuffer() {}, beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; }, finish() { return {}; } }; },
      };
      gpuMock.uploadFromRocks(e.rocks, e.wave);
      assert.equal(e._epoch.dt, 0, 'uploadFromRocks triggers _pool flush/materialization');
      assert.ok(uploadedRock2, 'uploadFromRocks wrote packed rocks');
      const liveX2 = e._rockPool.x[2];
      assert.ok(Math.abs(liveX2 - expectedX2) < 1e-9, 'rock[2] materialized cleanly before GPU upload');
      const wrappedExpX2 = ((expectedX2 % VIRTUAL_WIDTH) + VIRTUAL_WIDTH) % VIRTUAL_WIDTH;
      assert.ok(Math.abs(uploadedRock2.x - wrappedExpX2) < 0.01, `GPU upload received materialized rock[2].x (${uploadedRock2.x} vs ${wrappedExpX2})`);
    }

    // (c) Continuous multi-tick epoch pixel-exactness (dt=1..16 / 1..8) vs materialized naive painter (WASM ON & OFF)
    for (const [wave, ticks, fast, expectedMaxDt] of [[5000, 17, false, 16], [6000, 10, true, 8]]) {
      for (const useWasm of [false, true]) {
        setWasmSimdEnabled(useWasm);
        const makeSeeded = () => {
          let s = (wave * 97 + 1) >>> 0;
          return () => ((s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296);
        };
        const e = new YaacEngine(assets, { instantTransitions: true, rng: makeSeeded() });
        const eRef = new YaacEngine(assets, { instantTransitions: true, rng: makeSeeded() });
        if (useWasm) {
          await e._rockPool?._wasmPromise;
          assert.ok(e._rockPool?._wasmInst?.exports?.scanVisibleRocksEpoch);
        }
        e.startNewGame();
        eRef.startNewGame();
        e.wave = wave;
        eRef.wave = wave;
        e._initWave(wave);
        eRef._initWave(wave);
        if (fast) {
          e.fastRocks = true;
          e._epoch = null;
          eRef.fastRocks = true;
          eRef._epoch = null;
        }
        for (const inst of [e, eRef]) {
          inst.respawnEndTick = 0;
          inst.engMax = 255; inst.wpnMax = 255; inst.shlMax = 255;
          inst.engCur = 255; inst.wpnCur = 255; inst.shlCur = 255;
          inst.mainGuns = 3; inst.sideGuns = true; inst.tailGun = true;
          inst.destructoShield = true; inst.repulsorShield = true;
        }
        let maxDt = 0;
        for (let t = 0; t < ticks; t++) {
          for (const inst of [e, eRef]) {
            inst.setAction('fire', true);
            inst.setAction('shield', true);
            inst.setAction('spinCW', t % 2 === 0);
            if (t === 5) inst.setAction('hyper', true);
            inst.stepTick();
          }
          if (e._epoch?.active && e._epoch.dt > maxDt) maxDt = e._epoch.dt;
          eRef._materializeEpoch();
          const refFb = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
          refFb.clear();
          for (const st of eRef.stars) refFb.putPixel(Math.round(st.x), Math.round(st.y), st.color);
          const rSet = assets.rockSets[eRef.rockSetIndex] || assets.rockSets[0];
          const pool = eRef._rockPool;
          for (let i = 0; i < pool.length; i++) {
            if (!pool.isDead(i)) refFb.drawSprite(rSet[pool.getSize(i)][pool.getFrame(i)], pool.getIx(i), pool.getIy(i));
          }
          for (const a of eRef.aliens) if (!a.dead) refFb.drawSprite(assets.aliens[a.alienKind][a.dir], a.ix, a.iy);
          for (const f of eRef.fireballs) if (!f.dead) refFb.drawSprite(assets.fireballs[f.frame], f.ix, f.iy);
          for (const p of eRef.shrapnel) if (!p.dead) refFb.drawSprite(assets.shrapnel[p.frame], p.ix, p.iy);
          for (const p of eRef.thrustParticles) if (!p.dead) refFb.drawSprite(assets.thrust[p.frame], p.ix, p.iy);
          for (const b of eRef.bullets) if (!b.dead) refFb.drawSprite(assets.bullets[b.spriteIdx], b.ix, b.iy);
          for (const b of eRef.bonuses) if (!b.dead) refFb.drawSprite(assets.bonuses[b.bonusKind * 2 + (b.anim >> 1) + 1], b.ix, b.iy);
          if (eRef.ship && eRef.ship.alive && (eRef.tick > eRef.respawnEndTick || eRef.tick % 2 === 0)) {
            const sh = eRef.ship.shieldOn ? assets.shipShield : assets.ship;
            refFb.drawSprite(sh[eRef.ship.dir], eRef.ship.ix, eRef.ship.iy);
          }
          assert.equal(
            Buffer.compare(Buffer.from(e.fb.indices), Buffer.from(refFb.indices)),
            0,
            `pixel parity mismatch wave=${wave} wasm=${useWasm} tick=${t}`
          );
        }
        assert.equal(maxDt, expectedMaxDt, `continuous epoch must reach maxDt=${expectedMaxDt} (got ${maxDt})`);
      }
    }

    // (d) Mid-epoch _reallocate (32515 -> 65030) must not read stale hotBits pointer during materializeAllEpochRocks
    {
      setWasmSimdEnabled(true);
      const e = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.25 });
      await e._rockPool?._wasmPromise;
      e.startNewGame();
      e.wave = 13000;
      e._initWave(13000); // 32515 rocks -> capacity 32515
      const initialCap = e._rockPool.capacity;
      assert.equal(initialCap, 32515);
      e._skipRender = true;
      e.stepTick(); // initializes epoch at dt=1
      assert.equal(e._epoch.active, true);
      const prevX0 = e._rockPool.x[0];
      // Force capacity growth while epoch is active
      for (let k = 0; k < 400; k++) {
        e._spawnRockIdx(64, 200, 200, 1, 1, 1);
      }
      assert.ok(e._rockPool.capacity > initialCap, `capacity must grow (${e._rockPool.capacity} > ${initialCap})`);
      e.stepTick();
      e._materializeEpoch();
      let frozen = 0;
      for (let i = 0; i < 100; i++) {
        if (Math.abs(e._rockPool.x[i] - prevX0) < 1e-9 && i === 0) frozen++;
        if (e._epoch.hotBits[i >>> 5] & (1 << (i & 31))) frozen++;
      }
      assert.equal(frozen, 0, 'mid-epoch _reallocate must leave 0 rocks frozen by stale hotBits pointer');
    }

    // (e) Exact boundary 499.5 - 5.684341886080802e-14 (and Y = (h-0.5) - eps) must wrap identically in WASM SIMD scanVisibleRocksEpoch & JS
    {
      const eps = 5.684341886080802e-14;
      for (const [rx, vx, ry, vy] of [
        [499.5 - eps - 1.0, 1.0, 200, 0],
        [200, 0, 63.5 - eps + 1.0, 1.0],
      ]) {
        const e = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.25 });
        await e._rockPool?._wasmPromise;
        e.startNewGame();
        e.wave = 2000;
        e._initWave(2000);
        e._rockPool.clear();
        for (let k = 0; k < 4096; k++) {
          e._rockPool.add(64, rx, ry, vx, vy, 1, 0);
        }
        e._epoch = null;
        e._skipRender = true;
        e.stepTick();
        assert.equal(e._epoch.active, true);
        assert.equal(e._epoch.dt, 1);

        e.fb.clear(0);
        e.fb.beginOccludedBatch();
        setWasmSimdEnabled(true);
        e.fb.drawRocksSoAFrontToBack(e._rockPool, assets.rockSets[0], e._epoch);
        const wasmBuf = Buffer.from(e.fb.indices);

        e.fb.clear(0);
        e.fb.beginOccludedBatch();
        setWasmSimdEnabled(false);
        e.fb.drawRocksSoAFrontToBack(e._rockPool, assets.rockSets[0], e._epoch);
        const jsBuf = Buffer.from(e.fb.indices);
        assert.equal(Buffer.compare(wasmBuf, jsBuf), 0, `boundary wrap must match WASM vs JS bit-for-bit (${rx},${ry})`);
      }
    }

    // (f) >65536 rock Phase 1 (v128 sz<=32 + scalar sz>32) -> Phase 2 handoff parity
    {
      setWasmSimdEnabled(true);
      let s = 0x9e3779b9;
      const e = new YaacEngine(assets, {
        instantTransitions: true,
        rng: () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296),
      });
      await e._rockPool?._wasmPromise;
      e.startNewGame();
      e.wave = 40000;
      e._initWave(40000); // 100,015 rocks (> 65536)
      const pool = e._rockPool;
      await pool?._wasmPromise;
      // Place 24px rocks near top edge (T<=16 active tiles) with 1024 unique sprites so Phase 1->Phase 2 handoff triggers
      for (let i = 0; i < pool.length; i++) {
        pool.x[i] = 192 + (i & 7);
        pool.y[i] = 24 + ((i >>> 3) & 3);
        pool.vx[i] = 0;
        pool.vy[i] = 0;
        pool.setSize(i, 24);
        pool.setFrame(i, ((i >>> 5) & 31) + 1);
      }
      pool.maxSize = 24;
      e._epoch = null;
      e._skipRender = true;
      e.stepTick();
      e.stepTick();
      assert.equal(e._epoch.active, true);
      assert.equal(e._epoch.dt, 2);

      e.fb.clear(0);
      e.fb.beginOccludedBatch();
      setWasmSimdEnabled(true);
      e.fb.drawRocksSoAFrontToBack(pool, assets.rockSets[0], e._epoch);
      const wasmBuf = Buffer.from(e.fb.indices);
      const rmI = pool._wasmScratch.rasterMetaI32;
      assert.ok(rmI[29] >= 256 && rmI[29] < pool.length && rmI[31] <= 16, `expected Phase 1->Phase 2 handoff (P1=${rmI[29]}, T=${rmI[31]})`);

      e.fb.clear(0);
      e.fb.beginOccludedBatch();
      setWasmSimdEnabled(false);
      e.fb.drawRocksSoAFrontToBack(pool, assets.rockSets[0], e._epoch);
      const jsBuf = Buffer.from(e.fb.indices);
      assert.equal(Buffer.compare(wasmBuf, jsBuf), 0, 'Phase 1 SIMD + Phase 2 handoff must match JS bit-for-bit');
    }
  } finally {
    setWasmSimdEnabled(prevWasm);
  }
});

test('Wave E1: compactRocksWasm, outermostFirst Tile32/JS queries, _destroyRocksBatch + SCORE+ parity, and shared helpers', async () => {
  const assets = await getAssets();
  const prevWasm = isWasmSimdEnabled();
  try {
    // 1) compactRocksWasm vs JS compact() bit-for-bit parity across odd/dead-edge cases
    setWasmSimdEnabled(true);
    for (const total of [1, 7, 129, 5000]) {
      const pWasm = new RockPool(total);
      const pJs = new RockPool(total);
      await Promise.all([pWasm._wasmPromise, pJs._wasmPromise]);
      for (let i = 0; i < total; i++) {
        const sz = [24, 32, 48, 64][i & 3];
        const x = (i * 17.25) % 480;
        const y = 64 + ((i * 11.5) % 320);
        const vx = ((i % 7) - 3) * 0.5;
        const vy = ((i % 5) - 2) * 0.5;
        const dead = i === 0 || i === total - 1 || (i % 3 === 0);
        pWasm.add(sz, x, y, vx, vy, (i % 32) + 1, i % 2 === 0 ? 1 : -1, dead);
        pJs.add(sz, x, y, vx, vy, (i % 32) + 1, i % 2 === 0 ? 1 : -1, dead);
      }
      setWasmSimdEnabled(true);
      const wLen = pWasm.compact();
      setWasmSimdEnabled(false);
      const jLen = pJs.compact();
      assert.equal(wLen, jLen);
      assert.equal(pWasm.deadCount, 0);
      assert.equal(pWasm.hasDead, false);
      for (let i = 0; i < wLen; i++) {
        assert.equal(pWasm.packed[i], pJs.packed[i]);
        assert.equal(pWasm.x[i], pJs.x[i]);
        assert.equal(pWasm.y[i], pJs.y[i]);
        assert.equal(pWasm.vx[i], pJs.vx[i]);
        assert.equal(pWasm.vy[i], pJs.vy[i]);
      }
    }

    // 2) queryEpochFirstHit outermostFirst=true vs false across Tile32 WASM + JS sub-cell fallback + hotInEpoch + hotTail
    setWasmSimdEnabled(true);
    {
      const pool = new RockPool(5000);
      await pool._wasmPromise;
      for (let i = 0; i < 4200; i++) {
        pool.add(32, 10 + (i % 300), 100 + ((i * 7) % 250), 0.25, -0.25, 1, 1, false);
      }
      // Co-located hits across Slab 0 (idx 10), Slab 15 (idx 2000), Slab 31 (idx 4150) at (220, 220)
      pool.setAt(10, { size: 32, x: 204, y: 236, vx: 0.5, vy: 0.5, frame: 1, spin: 1, dead: false });
      pool.setAt(2000, { size: 32, x: 204, y: 236, vx: 0.5, vy: 0.5, frame: 1, spin: 1, dead: false });
      pool.setAt(4150, { size: 32, x: 204, y: 236, vx: 0.5, vy: 0.5, frame: 1, spin: 1, dead: false });
      const epoch = buildCpuEpochState(pool, false, null);
      // Mark idx 100 hotInEpoch at (220, 220) + spawn hotTail idx 4200 at (220, 220)
      pool.setAt(100, { size: 32, x: 204, y: 236, vx: 0, vy: 0, frame: 1, spin: 1, dead: false });
      markEpochRockHot(epoch, 100, false);

      // First test without hotTail: lowest=10, highest=4150
      assert.equal(queryEpochFirstHit(pool, epoch, 0, 220, 220, 4, false), 10);
      assert.equal(queryEpochFirstHit(pool, epoch, 0, 220, 220, 4, true), 4150);
      assert.equal(queryEpochFirstHit(pool, epoch, 4, 222, 218, 4, true), 4150);

      // Now add hotTail (4200) -> highest becomes 4200
      const tailIdx = pool.add(32, 204, 236, 0, 0, 1, 1, false);
      markEpochRockHot(epoch, tailIdx, true);
      assert.equal(queryEpochFirstHit(pool, epoch, 0, 220, 220, 4, false), 10);
      assert.equal(queryEpochFirstHit(pool, epoch, 0, 220, 220, 4, true), tailIdx);

      // Non-WASM JS sub-cell fallback parity (built with WASM disabled so JS sub-cell arrays are populated)
      setWasmSimdEnabled(false);
      const poolJs = new RockPool(5000);
      for (let i = 0; i < 4200; i++) {
        poolJs.add(32, 10 + (i % 300), 100 + ((i * 7) % 250), 0.25, -0.25, 1, 1, false);
      }
      poolJs.setAt(10, { size: 32, x: 204, y: 236, vx: 0.5, vy: 0.5, frame: 1, spin: 1, dead: false });
      poolJs.setAt(2000, { size: 32, x: 204, y: 236, vx: 0.5, vy: 0.5, frame: 1, spin: 1, dead: false });
      poolJs.setAt(4150, { size: 32, x: 204, y: 236, vx: 0.5, vy: 0.5, frame: 1, spin: 1, dead: false });
      const epochJs = buildCpuEpochState(poolJs, false, null);
      assert.equal(epochJs.useWasmTile32, false);
      poolJs.setAt(100, { size: 32, x: 204, y: 236, vx: 0, vy: 0, frame: 1, spin: 1, dead: false });
      markEpochRockHot(epochJs, 100, false);
      const tailIdxJs = poolJs.add(32, 204, 236, 0, 0, 1, 1, false);
      markEpochRockHot(epochJs, tailIdxJs, true);
      assert.equal(queryEpochFirstHit(poolJs, epochJs, 0, 220, 220, 4, false), 10);
      assert.equal(queryEpochFirstHit(poolJs, epochJs, 0, 220, 220, 4, true), tailIdxJs);
      poolJs.setDead(tailIdxJs, true);
      assert.equal(queryEpochFirstHit(poolJs, epochJs, 4, 222, 218, 4, true), 4150);
    }

    // 3) EASY outermostFirst flag lifecycle + _destroyRocksBatch + SCORE+ cachedRocksLeft exact parity
    setWasmSimdEnabled(true);
    {
      const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.42 });
      const fakeStorage = {
        _m: new Map(),
        getItem(k) { return this._m.get(k) ?? null; },
        setItem(k, v) { this._m.set(k, String(v)); },
      };
      const scoreCtrl = createUnboundedScoreController({ engine, storage: fakeStorage });
      const easyCtrl = createEasyController({ engine });
      assert.equal(engine._easyOutermostFirst, false);

      engine.startNewGame();
      engine.wave = 2000;
      engine._initWave(2000); // 5015 rocks (> TEMPORAL_BUCKET_THRESHOLD)
      await engine._rockPool._wasmPromise;
      easyCtrl.setSettings({
        mods: { ...EASY_DEFAULT_SETTINGS.mods, destructoShield: true, repulsorShield: false },
        hold: { fire: false, spinCCW: false, spinCW: false, thrust: false, shield: true, hyper: false },
      });
      easyCtrl.engage();
      assert.equal(engine._easyOutermostFirst, true);

      // Spawn 60 rocks of mixed sizes directly around the ship for guaranteed batch shield ram + split
      const pool = engine._rockPool;
      const sx = engine.ship.x + 16;
      const sy = engine.ship.y - 16;
      const sizes = [64, 48, 32, 24];
      for (let i = 0; i < 60; i++) {
        const sz = sizes[i & 3];
        engine.spawnRock(sz, sx - sz * 0.5, sy + sz * 0.5, 0, 0);
      }
      engine._invalidateEpoch();
      engine.respawnEndTick = 0;
      engine._skipRender = true;
      for (let t = 0; t < 4; t++) engine.stepTick();

      const groundTruth = () => {
        const remBySize = { 64: 10, 48: 5, 32: 3, 24: 1 };
        const bySize = { 64: 0, 48: 0, 32: 0, 24: 0 };
        let live = 0;
        let total = 0;
        for (let i = 0; i < pool.length; i++) {
          if (pool.isDead(i)) continue;
          const sz = pool.getSize(i);
          live++;
          bySize[sz]++;
          total += remBySize[sz];
        }
        return { live, total, bySize };
      };
      const gt = groundTruth();
      const st = scoreCtrl.getStats();
      assert.equal(st.rocksLeft.live, gt.live);
      assert.equal(st.rocksLeft.total, gt.total);
      assert.deepEqual(st.rocksLeft.bySize, gt.bySize);
      assert.ok(st.combat.shieldRamKills >= 60);

      easyCtrl.disengage();
      assert.equal(engine._easyOutermostFirst, false);
      easyCtrl.destroy();
      scoreCtrl.destroy();
    }

    // 4) Shared helpers sanity
    assert.equal(shouldCompactRocks(0, 100), false);
    assert.equal(shouldCompactRocks(1, 100), true);
    assert.equal(shouldCompactRocks(2047, 10000), false);
    assert.equal(shouldCompactRocks(2048, 10000), true);
    assert.equal(computeWaveMaxHalf({ maxSize: 24 }), 12);
    assert.equal(computeWaveMaxHalf({ maxSize: 64 }), 32);
    const rm = buildSpriteRowMasks(assets.rockSets[0][64][1]);
    assert.equal(rm.wordsPerRow, 2);
    assert.equal(rm.rowMasks.length, 128);

    // 5) Pixel-exact parity for Wave 50,000 across dt=1..16 (exercises Phase 1 + Phase 1B bucketProxy + offscreen y0<-32 wrap)
    {
      let s1 = 0x99887766 >>> 0;
      let s2 = 0x99887766 >>> 0;
      setWasmSimdEnabled(true);
      const eWasm = new YaacEngine(assets, {
        instantTransitions: true,
        rng: () => ((s1 = (Math.imul(s1, 1664525) + 1013904223) >>> 0) / 4294967296),
      });
      eWasm.startNewGame();
      eWasm.wave = 50000;
      eWasm._initWave(50000);

      setWasmSimdEnabled(false);
      const eJs = new YaacEngine(assets, {
        instantTransitions: true,
        rng: () => ((s2 = (Math.imul(s2, 1664525) + 1013904223) >>> 0) / 4294967296),
      });
      eJs.startNewGame();
      eJs.wave = 50000;
      eJs._initWave(50000);

      for (let t = 0; t < 12; t++) {
        setWasmSimdEnabled(true);
        eWasm.shipsLeft = 10;
        eWasm._skipRender = true;
        eWasm.stepTick();
        eWasm.renderPlayfield();
        setWasmSimdEnabled(false);
        eJs.shipsLeft = 10;
        eJs._skipRender = true;
        eJs.stepTick();
        eJs.renderPlayfield();
        const a = eWasm.fb.indices;
        const b = eJs.fb.indices;
        let diff = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
        assert.equal(diff, 0, `Wave 50000 tick ${t} WASM Tile32 Phase 1B bucketProxy pixel mismatch (${diff} px)`);
        assert.equal(eWasm.fb._uncovered, eJs.fb._uncovered, `Wave 50000 tick ${t} fb._uncovered parity`);
      }
    }

    // 6) R1/R2 Regression: mid-epoch pool._reallocate() preserves cellBounds & bucketProxy
    {
      setWasmSimdEnabled(true);
      const p = new RockPool(4096);
      let seed = 0x11223344 >>> 0;
      const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
      for (let i = 0; i < 4096; i++) {
        p.add([24, 32, 48, 64][i & 3], rnd() * 500, rnd() * 400, (rnd() - 0.5) * 4, (rnd() - 0.5) * 4, (i & 31) + 1, 1, false);
      }
      const ep = buildCpuEpochState(p, false);
      ep.dt = 2;
      const firstBefore = queryEpochFirstHit(p, ep, 2, 250, 200, 10, false);
      const allBefore = queryEpochAllHits(p, ep, 2, 250, 200, 30, []).slice();
      assert.ok(firstBefore >= 0 && allBefore.length > 0);
      // Force WebAssembly.Memory reallocation mid-epoch
      p.add(24, 10, 10, 0, 0, 1, 0, false);
      assert.equal(queryEpochFirstHit(p, ep, 2, 250, 200, 10, false), firstBefore, 'firstHit survives mid-epoch _reallocate');
      const allAfter = queryEpochAllHits(p, ep, 2, 250, 200, 30, []);
      assert.deepEqual(allAfter, allBefore, 'allHits survives mid-epoch _reallocate');
      // Pixel + uncovered parity after mid-epoch _reallocate
      const fbWasm = new IndexedFramebuffer(assets.palette);
      const fbRef = new IndexedFramebuffer(assets.palette);
      fbWasm.clear();
      fbWasm.beginOccludedBatch();
      fbWasm.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
      setWasmSimdEnabled(false);
      fbRef.clear();
      fbRef.beginOccludedBatch();
      fbRef.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
      let diff = 0;
      for (let i = 0; i < fbWasm.indices.length; i++) if (fbWasm.indices[i] !== fbRef.indices[i]) diff++;
      assert.equal(diff, 0, 'Tile32 render pixel parity after mid-epoch _reallocate');
      assert.equal(fbWasm._uncovered, fbRef._uncovered, 'Tile32 _uncovered parity after mid-epoch _reallocate');
    }

    // 7) R1/R2 Regression: _findFirstHitRockIdx useGrid=true vs useGrid=false with _easyOutermostFirst=true
    {
      setWasmSimdEnabled(true);
      const eng = new YaacEngine(assets, { instantTransitions: true });
      eng.startNewGame();
      eng._rockPool.clear();
      eng._epoch = null;
      eng._easyOutermostFirst = true;
      for (let i = 0; i < 200; i++) {
        const atTarget = i === 0 || i === 147 || i === 199;
        eng._rockPool.add(24, atTarget ? 238 : (i * 19) % 460, atTarget ? 212 : 40 + (i * 13) % 300, 0, 0, 1, 0, false);
      }
      const bullet = { x: 246, y: 204, width: 8, height: 8, radius: 4 };
      eng._buildRockGrid(200, false);
      const noGrid = eng._findFirstHitRockIdx(bullet, false, 200);
      const withGrid = eng._findFirstHitRockIdx(bullet, true, 200);
      assert.equal(noGrid, 199);
      assert.equal(withGrid, 199, '_findFirstHitRockIdx useGrid=true must find highest rockIdx when outermost=true');
    }

    // 8) R1/R2 Regression: hotInEpoch rock with top <= 0 must NOT hang & preserves exact _uncovered
    {
      setWasmSimdEnabled(true);
      const p = new RockPool(4100);
      // Rock 0 is fast -> enters hotInEpoch, and sits at y=10, sz=32 (top = 10 - 32 + 1 = -21 <= 0)
      p.add(32, 100, 10, 20, 0, 1, 0, false);
      for (let i = 1; i < 4100; i++) {
        p.add(24, (i * 37) % 470, 50 + (i * 23) % 340, 0.5, 0.5, (i & 31) + 1, 0, false);
      }
      const ep = buildCpuEpochState(p, false);
      const fbWasm = new IndexedFramebuffer(assets.palette);
      const fbRef = new IndexedFramebuffer(assets.palette);
      for (const dt of [1, 4, 8, 16]) {
        ep.dt = dt;
        setWasmSimdEnabled(true);
        fbWasm.clear();
        fbWasm.beginOccludedBatch();
        fbWasm.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
        setWasmSimdEnabled(false);
        fbRef.clear();
        fbRef.beginOccludedBatch();
        fbRef.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
        let diff = 0;
        for (let i = 0; i < fbWasm.indices.length; i++) if (fbWasm.indices[i] !== fbRef.indices[i]) diff++;
        assert.equal(diff, 0, `hotInEpoch top<=0 pixel parity at dt=${dt}`);
        assert.equal(fbWasm._uncovered, fbRef._uncovered, `hotInEpoch top<=0 _uncovered parity at dt=${dt}`);
      }
    }

    // 9) R1/R2 Regression: queryEpochAllHits dt=0 spawn-band wrap parity + double-wrap drift guard (<330)
    {
      setWasmSimdEnabled(true);
      const p = new RockPool(6000);
      let seed = 0x55aa1234 >>> 0;
      const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
      for (let i = 0; i < 6000; i++) {
        const sz = [24, 32, 48, 64][i & 3];
        p.add(sz, -sz + rnd() * (500 + sz), -sz + rnd() * (400 + 2 * sz), (rnd() - 0.5) * 4, (rnd() - 0.5) * 4, 1, 0, false);
      }
      const ep = buildCpuEpochState(p, false);
      ep.dt = 0;
      const wasmHits = queryEpochAllHits(p, ep, 0, 0.6, 386.7, 19, []).slice().sort((a, b) => a - b);
      setWasmSimdEnabled(false);
      const epJs = buildCpuEpochState(p, false);
      const jsHits = queryEpochAllHits(p, epJs, 0, 0.6, 386.7, 19, []).slice().sort((a, b) => a - b);
      assert.deepEqual(wasmHits, jsHits, 'dt=0 spawn-band queryEpochAllHits bucketProxy parity');

      // Double-wrap drift guard: rock 0 wraps twice at dt=144 (dt*2.5=360 >= 330 -> falls back to exact brute force)
      setWasmSimdEnabled(true);
      const p2 = new RockPool(4100);
      p2.add(64, 200, -50, 0, 2.5, 1, 0, false);
      for (let i = 1; i < 4100; i++) p2.add(24, 10, 100, 0, 0, 1, 0, false);
      const ep2 = buildCpuEpochState(p2, false);
      assert.equal(queryEpochFirstHit(p2, ep2, 144, 232, 358, 5, false), 0, 'double-wrap drift >= 330 must not drop hit');
    }

    // 10) R1/R2 Regression: _destroyRocksBatch duplicate indices + SCORE+ per-size sum invariant
    {
      setWasmSimdEnabled(true);
      const eng = new YaacEngine(assets, { instantTransitions: true });
      const fakeStorage = {
        _m: new Map(),
        getItem(k) { return this._m.get(k) ?? null; },
        setItem(k, v) { this._m.set(k, String(v)); },
      };
      const scoreCtrl = createUnboundedScoreController({ engine: eng, storage: fakeStorage });
      eng.startNewGame();
      eng._rockPool.clear();
      eng._rockPool.add(64, 100, 100, 1, 0, 1, 0, false);
      eng._rockPool.add(32, 150, 150, 1, 0, 1, 0, false);
      const killed = eng._destroyRocksBatch([0, 0, 1, 1], true);
      assert.equal(killed, 2);
      const st = scoreCtrl.getStats();
      assert.equal(st.rocks.total, st.rocks[64] + st.rocks[48] + st.rocks[32] + st.rocks[24]);
      assert.equal(st.rocks.total, 2);
      scoreCtrl.destroy();
    }
  } finally {
    setWasmSimdEnabled(prevWasm);
  }
});

test('Wave E2: 32x25 800-cell mask, packRockSetsRowMasks 512KB parity, COMPUTE_RASTER_WGSL & direct-range STEP_EASY_WGSL', async () => {
  const assets = await getAssets();
  const {
    COMPUTE_RASTER_THRESHOLD,
    COMPUTE_RASTER_WGSL,
    STEP_EASY_WGSL,
    TILE32_CELLS,
    TILE32_COLS,
    TILE32_MASK_WORDS,
    TILE32_ROWS,
    buildActiveCellMask800,
    packRockSetsRowMasks,
  } = await import('../mods/gpu-easy-shaders.js');
  const { wrapX, wrapY } = await import('../src/spatial_ballistics.js');

  assert.equal(TILE32_COLS, 32);
  assert.equal(TILE32_ROWS, 25);
  assert.equal(TILE32_CELLS, 800);
  assert.equal(TILE32_MASK_WORDS, 25);
  assert.equal(COMPUTE_RASTER_THRESHOLD, 128);

  // 1) packRockSetsRowMasks exact pixel-for-bit parity across all 8 rock sets, 4 sizes, and 32 frames
  const packedMasks = packRockSetsRowMasks(assets.rockSets);
  assert.equal(packedMasks.byteLength, 8 * 128 * 128 * 4);
  const sizes = [24, 32, 48, 64];
  for (let rs = 0; rs < 8; rs++) {
    for (let sc = 0; sc < 4; sc++) {
      const sz = sizes[sc];
      for (let f0 = 0; f0 < 32; f0++) {
        const sprite = assets.rockSets[rs][sz][f0 + 1];
        const base = (rs << 14) + (((sc << 5) | f0) << 7);
        for (let row = 0; row < sz; row++) {
          const w0 = packedMasks[base + row * 2] >>> 0;
          const w1 = packedMasks[base + row * 2 + 1] >>> 0;
          for (let col = 0; col < sz; col++) {
            const expectedOpaque = sprite.pixels[row * sz + col] !== 0;
            const actualBit = col < 32
              ? ((w0 >>> col) & 1) !== 0
              : ((w1 >>> (col - 32)) & 1) !== 0;
            assert.equal(actualBit, expectedOpaque, `rowMask mismatch rs=${rs} sz=${sz} f=${f0 + 1} (${col},${row})`);
          }
        }
      }
    }
  }

  // 2) buildActiveCellMask800 covers every colliding rock across wraps + babyRocks shrink
  const mask800 = new Uint32Array(TILE32_MASK_WORDS);
  const bullets = [{ x: 4, y: 12, width: 8, height: 8, radius: 3, dead: false }];
  const ship = { x: 486, y: 396, width: 32, height: 32, radius: 14, alive: true };
  buildActiveCellMask800(mask800, {
    bullets,
    bulletStart: 0,
    bulletCount: 1,
    ship,
    includeShip: true,
    tick: 10,
    respawnEndTick: 0,
    dt: 4,
    fastRocks: false,
    maxRockRadius: 11,
    maxHalfSize: 12,
  });
  let babyBits = 0;
  for (let w = 0; w < TILE32_MASK_WORDS; w++) {
    let v = mask800[w] >>> 0;
    while (v !== 0) { v &= v - 1; babyBits++; }
  }
  assert.ok(babyBits > 0 && babyBits < 220, `babyRocks active 800-cell count should be tight, got ${babyBits}`);

  // Verify every colliding rock at dt=4 has its initial cell marked in mask800
  let seed = 0x9E3779B9 >>> 0;
  const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < 4000; i++) {
    const rx0 = rnd() * 500;
    const ry0 = 24 + rnd() * 400;
    const vx = (rnd() - 0.5) * 5;
    const vy = (rnd() - 0.5) * 5;
    const rx1 = wrapX(rx0 + vx * 4);
    const ry1 = wrapY(ry0 - vy * 4, 24);
    const rcx1 = rx1 + 12;
    const rcy1 = ry1 - 12;
    const bHit = Math.hypot(rcx1 - 8, rcy1 - 8) <= 14;
    const sHit = Math.hypot(rcx1 - 502, rcy1 - 380) <= 25;
    if (bHit || sHit) {
      const gx = Math.max(0, Math.min(31, Math.floor((rx0 + 12) / 16)));
      const gy = Math.max(0, Math.min(24, Math.floor((ry0 - 12) / 16)));
      assert.ok((mask800[gy] & (1 << gx)) !== 0, `missed colliding rock cell (${gx},${gy}) from (${rx0},${ry0})`);
    }
  }

  // 3) Structural WGSL checks for Wave E2
  assert.ok(COMPUTE_RASTER_WGSL.includes('@workgroup_size(8, 8)'));
  assert.ok(COMPUTE_RASTER_WGSL.includes('rockRowMasks'));
  assert.ok(COMPUTE_RASTER_WGSL.includes('wg_cov_snap'));
  assert.ok(COMPUTE_RASTER_WGSL.includes('wg_ux0'));
  assert.ok(!COMPUTE_RASTER_WGSL.includes('discard'));
  assert.ok(STEP_EASY_WGSL.includes('activeRanges'));
  assert.ok(STEP_EASY_WGSL.includes('bucketRockIds'));
  assert.ok(!STEP_EASY_WGSL.includes('activeRockIds'));

  // 4) uploadFromRocks sets waveMaxHalf=12 for 24px-only waves and 32 when 64px rock is present
  const prevBuf = globalThis.GPUBufferUsage;
  const prevTex = globalThis.GPUTextureUsage;
  const prevShd = globalThis.GPUShaderStage;
  globalThis.GPUBufferUsage = { UNIFORM: 1, STORAGE: 2, COPY_SRC: 4, COPY_DST: 8, INDIRECT: 16, MAP_READ: 32 };
  globalThis.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4, STORAGE_BINDING: 8 };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  try {
    const fakeBuf = () => ({ destroy() {} });
    const mockDevice = {
      limits: { maxStorageBufferBindingSize: 64 * 1024 * 1024, maxBufferSize: 64 * 1024 * 1024 },
      lost: new Promise(() => {}),
      queue: { writeTexture() {}, writeBuffer() {}, submit() {} },
      createCommandEncoder: () => ({
        clearBuffer() {}, copyBufferToBuffer() {},
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} }),
        finish: () => ({}),
      }),
      createTexture: () => ({ createView: () => ({}), destroy() {} }),
      createSampler: () => ({}),
      createBuffer: () => fakeBuf(),
      createShaderModule: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createComputePipelineAsync: async () => ({}),
      createRenderPipelineAsync: async () => ({}),
      createBindGroup: () => ({}),
    };
    const mockCanvas = {
      hidden: true,
      getContext: (type) => (type === 'webgpu' ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null),
    };
    const ge = new WebGPUEasyEngine({ canvas: mockCanvas, assets, isMobile: false });
    const initOk = await ge.init({
      supported: true,
      isMobile: false,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxBufferSize: 64 * 1024 * 1024,
      adapter: { requestDevice: async () => mockDevice },
    });
    assert.equal(initOk, true);
    ge.uploadFromRocks([{ x: 10, y: 34, vx: 1, vy: 1, size: 24, frame: 1, spin: 1 }], 4);
    assert.equal(ge.waveMaxHalf, 12);
    ge.uploadFromRocks([
      { x: 10, y: 34, vx: 1, vy: 1, size: 24, frame: 1, spin: 1 },
      { x: 20, y: 84, vx: 1, vy: 1, size: 64, frame: 1, spin: 1 },
    ], 5);
    assert.equal(ge.waveMaxHalf, 32);
    ge.destroy();
  } finally {
    globalThis.GPUBufferUsage = prevBuf;
    globalThis.GPUTextureUsage = prevTex;
    globalThis.GPUShaderStage = prevShd;
  }
});

test('Wave E2 outermost-first GPU bullet winner pass & mid-epoch capacity growth epochDt preservation', () => {
  // 1) WGSL structural contract for FIND_BULLET_WINNERS_WGSL + STEP_EASY_WGSL
  assert.ok(FIND_BULLET_WINNERS_WGSL.includes('atomicMax(&bulletDeadId[1024u + b], winner_val)'));
  assert.ok(FIND_BULLET_WINNERS_WGSL.includes('uniforms.destructo_shield != 0u'));
  assert.ok(STEP_EASY_WGSL.includes('if (atomicLoad(&bulletDeadId[1024u + b]) != idx + 1u) { continue; }'));

  // 2) cpuStepEasyReference kills outermost rock first and ignores shield-killed rocks for bullet claims
  const counters = new Uint32Array(COUNTERS_U32);
  const deadIds = new Uint32Array(BULLET_DEAD_TABLE_LEN);
  const rocks = [
    // Deep rock (idx 0, 24px, center at (112, 88))
    { x: 100, y: 100, vx: 0, vy: 0, size: 24, frame: 1, spin: 1 },
    // Outermost non-shield rock (idx 1, 64px, center at (132, 68)) overlapping same bullet
    { x: 100, y: 100, vx: 0, vy: 0, size: 64, frame: 2, spin: 1 },
    // Shield-killed outer rock (idx 2, 24px, center at (312, 188)) overlapping shield AND bullet 99
    { x: 300, y: 200, vx: 0, vy: 0, size: 24, frame: 3, spin: 1 },
  ];
  const res = cpuStepEasyReference(
    rocks,
    {
      shipCx: 312,
      shipCy: 188,
      shipVx: 0,
      shipVy: 0,
      shieldActive: true,
      destructoShield: true,
      repulsorShield: false,
      tick: 10,
      shrapnelEnabled: false,
      bullets: [
        { x: 112, y: 88, vx: 0, vy: 0, id: 77 },
        { x: 308, y: 192, vx: 0, vy: 0, id: 99 },
      ],
    },
    counters,
    deadIds,
  );
  // idx 0 (24px) must SURVIVE because idx 1 (64px) was outermost for bullet 77 and split into [48, 32, 24]!
  assert.deepEqual(res.rocksOut.map((r) => r.size), [24, 48, 32, 24]);
  assert.equal(deadIds[77 & 1023], 77, 'bullet 77 killed outermost rock idx 1');
  assert.equal(deadIds[99 & 1023], 0, 'shield-killed idx 2 must NOT consume bullet 99');

  // 3) commitSubSteps preserves epochDt across mid-epoch _ensureRockCapacity growth & skips findWinners when 0 bullets
  const prevBuf = globalThis.GPUBufferUsage;
  globalThis.GPUBufferUsage = { UNIFORM: 1, STORAGE: 2, COPY_SRC: 4, COPY_DST: 8, INDIRECT: 16, MAP_READ: 32 };
  try {
    const fakeBuf = (name) => ({ name, destroy() {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(64), unmap() {} });
    const ge = new WebGPUEasyEngine({ isMobile: false });
    ge.ready = true;
    ge.active = true;
    ge.rockCapacity = 65536;
    ge.maxRockCapacity = 262144;
    ge.lastKnownTailCount = 50000;
    ge.lastKnownRocksAlive = 50000; // > 0.65 * 65536 triggers _ensureRockCapacity mid-epoch!
    ge.epochValid = true;
    ge.epochDt = 3;

    const passes = [];
    let rebuiltPrevDt = null;
    ge.spawnUniformBuf = fakeBuf('spawn');
    ge.stepUniformBuf = fakeBuf('step');
    ge.renderUniformBuf = fakeBuf('renderU');
    ge.epochRebuildUniformBuf = fakeBuf('epochU');
    ge.dispatchArgsBuf = fakeBuf('disp');
    ge.activeDispatchArgsBuf = fakeBuf('actDisp');
    ge.countersBuf = fakeBuf('counters');
    ge.renderIndirectBuf = fakeBuf('renderInd');
    ge.renderGpuStateBuf = fakeBuf('renderState');
    ge.slabCellCountsBuf = fakeBuf('slabCnt');
    ge.slabCellStartBuf = fakeBuf('slabStart');
    ge.slabCellWriteBuf = fakeBuf('slabWrite');
    ge.activeRangesBuf = fakeBuf('actRanges');
    ge.bulletDeadIdBuf = fakeBuf('bDead');
    ge.shrapnelBuf = fakeBuf('shrap');
    ge.stagingBufs = [fakeBuf('s0'), fakeBuf('s1')];
    ge.countBufs = [fakeBuf('c0'), fakeBuf('c1')];
    ge.rockBufs = [fakeBuf('r0'), fakeBuf('r1')];
    ge.bucketRockIdsBuf = fakeBuf('bIds');
    ge.prepareLayout = {};
    ge.rebaseCompactLayout = {};
    ge.countBucketsLayout = {};
    ge.prefixSumBucketsLayout = {};
    ge.scatterBucketsLayout = {};
    ge.activePrepLayout = {};
    ge.findWinnersLayout = {};
    ge.computeRasterLayout = {};
    ge.finalizeLayout = {};
    ge.stepLayout = {};
    ge.renderLayout0 = {};
    ge.atlasTex = { createView: () => ({}) };
    ge.rockRasterView = {};
    ge.atlasSampler = {};
    ge.rockRowMasksBuf = fakeBuf('rowMasks');

    ge.preparePipeline = 'PREP';
    ge.rebaseCompactPipeline = 'REBASE';
    ge.countBucketsPipeline = 'COUNT';
    ge.prefixSumBucketsPipeline = 'PREFIX';
    ge.scatterBucketsPipeline = 'SCATTER';
    ge.activePrepPipeline = 'ACTIVE_PREP';
    ge.findWinnersPipeline = 'FIND_WINNERS';
    ge.stepPipeline = 'STEP';
    ge.finalizePipeline = 'FINALIZE';
    ge.device = {
      createBuffer: (desc) => fakeBuf(`buf:${desc.size}`),
      createBindGroup: () => ({}),
      queue: {
        writeBuffer(buf, _off, data, srcOff = 0) {
          if (buf === ge.epochRebuildUniformBuf && data instanceof Uint8Array) {
            const view = new Uint32Array(data.buffer, data.byteOffset + srcOff, 1);
            rebuiltPrevDt = view[0];
          }
        },
        submit() {},
      },
      createCommandEncoder() {
        return {
          clearBuffer() {},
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

    // Sub-step 0 has 0 bullets, sub-step 1 has 1 bullet
    ge.packSubStep(0, { ship: { x: 250, y: 200, vx: 0, vy: 0, shieldOn: false }, bullets: [], tick: 1, config: {} });
    ge.packSubStep(1, { ship: { x: 250, y: 200, vx: 0, vy: 0, shieldOn: false }, bullets: [{ x: 100, y: 100, vx: 1, vy: 0, _gpuId: 5, dead: false }], tick: 2, config: {} });
    ge.commitSubSteps(2);

    assert.equal(rebuiltPrevDt, 3, 'mid-epoch growth rebuild must pass prevDt=3 instead of 0');
    assert.equal(passes.filter((p) => p === 'FIND_WINNERS').length, 1, 'FIND_WINNERS dispatched only for the sub-step with bullets');
  } finally {
    globalThis.GPUBufferUsage = prevBuf;
  }
});

test('Wave F1: cellSlabMask, dynamic uncovered-bbox re-cull, tx=31/y=0/ty=24 edge pre-clip, intra-slab z-order, True Void, EASY blast holes & mid-epoch reallocate parity', async () => {
  const assets = await getAssets();
  const prevSimd = isWasmSimdEnabled();
  const makePrng = (seed = 0x9e3779b9) => {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  const assertRenderParity = (label, pool, epoch, rockSet) => {
    const fbWasm = new IndexedFramebuffer(assets.palette);
    const fbJs = new IndexedFramebuffer(assets.palette);
    setWasmSimdEnabled(true);
    fbWasm.clear();
    fbWasm.beginOccludedBatch();
    fbWasm.drawRocksSoAFrontToBack(pool, rockSet, epoch);
    setWasmSimdEnabled(false);
    fbJs.clear();
    fbJs.beginOccludedBatch();
    fbJs.drawRocksSoAFrontToBack(pool, rockSet, epoch);
    let diff = 0;
    for (let i = 0; i < fbWasm.indices.length; i++) if (fbWasm.indices[i] !== fbJs.indices[i]) diff++;
    assert.equal(diff, 0, `${label}: pixel mismatch (${diff} px)`);
    assert.equal(fbWasm._uncovered, fbJs._uncovered, `${label}: fb._uncovered mismatch (${fbWasm._uncovered} vs ${fbJs._uncovered})`);
  };

  try {
    // 1) cellSlabMask exactness + mid-epoch pool._reallocate() sync parity
    {
      setWasmSimdEnabled(true);
      const p = new RockPool(4096);
      const rnd = makePrng(0x12345);
      for (let i = 0; i < 4096; i++) {
        const sz = [24, 32, 48, 64][i & 3];
        p.add(sz, rnd() * 500, rnd() * 400, (rnd() - 0.5) * 6, (rnd() - 0.5) * 6, (i & 31) + 1, 1, false);
      }
      const ep = buildCpuEpochState(p, false);
      assert.ok(ep.cellSlabMask instanceof Uint32Array && ep.cellSlabMask.length === 800, 'cellSlabMask allocated');
      for (let c = 0; c < 800; c++) {
        let expectMask = 0;
        for (let s = 0; s < 32; s++) {
          const base = s * 800 + c;
          if (ep.slabStart[base + 1] > ep.slabStart[base]) expectMask |= (1 << s);
        }
        assert.equal(ep.cellSlabMask[c] >>> 0, expectMask >>> 0, `cellSlabMask[${c}] mismatch`);
      }
      // Force mid-epoch reallocation + check dt=1..12 parity
      p.add(48, 497, 396, 1.5, -1.5, 5, 0, false);
      for (const dt of [1, 4, 8, 12]) {
        ep.dt = dt;
        assertRenderParity(`mid-epoch reallocate dt=${dt}`, p, ep, assets.rockSets[0]);
      }
    }

    // 2) Intra-slab z-order + tx=0/tx=31/ty=0/ty=24 edge wrap-around + negative/subpixel wrap
    {
      setWasmSimdEnabled(true);
      const p = new RockPool(5000);
      const rnd = makePrng(0x77777);
      // Sparse background leaving edges uncovered so Phase 1B & Phase 2 sweep across all slabs
      for (let i = 0; i < 4990; i++) {
        p.add(24, 48 + rnd() * 400, 48 + rnd() * 300, (rnd() - 0.5) * 5, (rnd() - 0.5) * 5, (i & 31) + 1, 0, false);
      }
      // Add same-slab overlapping rocks right on tx=0, tx=31 (w=4), ty=0, ty=24 boundaries with different frames/sizes
      p.add(64, 0.2, 64.1, -0.3, 0.2, 3, 0, false);    // 4990 (innermost in slab 31)
      p.add(48, 2.0, 62.0, -0.3, 0.2, 11, 0, false);   // 4991 (outermost in slab 31, must win over 4990!)
      p.add(32, 497.4, 100.3, 0.4, -0.1, 7, 0, false); // 4992 (tx=31 right edge wrap)
      p.add(48, 496.1, 104.2, 0.4, -0.1, 19, 0, false);// 4993 (outermost on tx=31, must win!)
      p.add(32, 200.0, 31.6, 0.1, -0.2, 9, 0, false);  // 4994 (touches y=0..1 / ty=0)
      p.add(24, 204.0, 23.8, 0.1, -0.2, 21, 0, false); // 4995 (outermost on ty=0)
      p.add(64, 150.2, 398.9, -0.2, 0.5, 5, 0, false); // 4996 (ty=24 bottom edge)
      p.add(32, 154.2, 397.1, -0.2, 0.5, 25, 0, false);// 4997 (outermost on ty=24)
      p.add(32, 0.0, 399.4, -1.2, 1.2, 13, 0, false);  // 4998 (corner wrap)
      p.add(48, 499.1, 0.2, 1.2, -1.2, 27, 0, false);  // 4999 (corner wrap)
      const ep = buildCpuEpochState(p, false);
      for (const dt of [0, 1, 2, 5, 9, 16]) {
        ep.dt = dt;
        assertRenderParity(`edge-wrap z-order dt=${dt}`, p, ep, assets.rockSets[0]);
      }
    }

    // 3) True Void (right half x>=250 empty) + EASY blast holes across Wave 5k/50k/100k
    for (const [wave, clearRight, punchHoles] of [
      [5000, false, true],
      [50000, true, false],
      [100000, false, true],
      [100000, true, false],
    ]) {
      setWasmSimdEnabled(true);
      const eWasm = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(wave + 1) });
      const eJs = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(wave + 1) });
      const sWasm = createUnboundedScoreController({ engine: eWasm, storage: null });
      const sJs = createUnboundedScoreController({ engine: eJs, storage: null });
      sWasm.startAtWave(wave);
      sJs.startAtWave(wave);
      for (const eng of [eWasm, eJs]) {
        const p = eng._rockPool;
        const r2 = makePrng(wave + 99);
        const kills = [];
        for (let i = 0; i < p.length; i++) {
          p.x[i] = r2() * (clearRight ? 240 : 500);
          p.y[i] = r2() * 400;
          if (punchHoles && p.x[i] > 180 && p.x[i] < 320 && p.y[i] > 140 && p.y[i] < 260) {
            kills.push(i);
          }
        }
        if (kills.length > 0) eng._destroyRocksBatch(kills);
      }
      for (let tick = 0; tick < 6; tick++) {
        setWasmSimdEnabled(true);
        eWasm.shipsLeft = 10;
        eWasm._skipRender = true;
        eWasm.stepTick();
        eWasm.renderPlayfield();
        setWasmSimdEnabled(false);
        eJs.shipsLeft = 10;
        eJs._skipRender = true;
        eJs.stepTick();
        eJs.renderPlayfield();
        let diff = 0;
        for (let i = 0; i < eWasm.fb.indices.length; i++) {
          if (eWasm.fb.indices[i] !== eJs.fb.indices[i]) diff++;
        }
        assert.equal(diff, 0, `Wave ${wave} ${clearRight ? 'TrueVoid' : 'BlastHoles'} tick ${tick}: ${diff} px diff`);
        assert.equal(eWasm.fb._uncovered, eJs.fb._uncovered, `Wave ${wave} tick ${tick}: _uncovered parity`);
      }
    }
  } finally {
    setWasmSimdEnabled(prevSimd);
  }
});

test('Wave F2: compact 16B bucketProxy (24M cap), zero persistent subCellOf, 64KB-aligned 1.5x growth & wrap-seam/spawn-band parity', async () => {
  const assets = await getAssets();
  const prevSimd = isWasmSimdEnabled();
  const makePrng = (seed = 0x517cc1b7) => {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  try {
    setWasmSimdEnabled(true);

    // 1) Compact 16B bucketProxy for f64 (< 1M), dense f32 (~24.1 B/rock, zero bucketProxy) for >= 1M, zero subCellOf
    {
      const p = new RockPool(4096);
      assert.ok(p._wasmEpoch, 'WASM epoch initialized');
      assert.equal(p._wasmEpoch.bucketProxy.length, 4096 * 4, 'bucketProxy must be 16 B/rock (4 x u32) below 1M');
      assert.equal(p._wasmEpoch.subCellOf, undefined, 'WASM epoch must not retain persistent subCellOf');
      const ep = buildCpuEpochState(p, false);
      assert.equal(ep.subCellOf.length, 0, 'epoch.subCellOf must remain 0 bytes on WASM Tile32 path');

      const m512k = allocRockPoolMemory(524_288);
      assert.ok(m512k && !m512k.isDenseF32 && m512k.epochOffsets.bucketProxy > 0, '512K rocks keep f64 + 16B bucketProxy');
      assert.equal(m512k.epochOffsets.subCellOf, undefined, '512K alloc omits subCellOf');

      const m10 = allocRockPoolMemory(10_000_000);
      assert.ok(m10 && m10.isDenseF32 && m10.epochOffsets.bucketProxy === 0, '10M rocks use dense f32 without bucketProxy');
      assert.equal(m10.epochOffsets.subCellOf, undefined, '10M alloc omits subCellOf');
      assert.ok(m10.memory.buffer.byteLength < 260 * 1024 * 1024, `10M dense f32 WASM memory ${m10.memory.buffer.byteLength} < 260 MB`);

      const m24 = allocRockPoolMemory(25_165_824);
      assert.ok(m24 && m24.isDenseF32 && m24.epochOffsets.bucketProxy === 0, '24 Mi (25,165,824) rocks use dense f32 without cliff');
      assert.ok(m24.memory.buffer.byteLength < 620 * 1024 * 1024, '24 Mi dense f32 WASM memory stays < 620 MiB');
    }

    // 2) RockPool._ensureCapacity() uses 64 KiB-page (16,384-rock) aligned 1.5x growth above 2M rocks
    {
      const p = new RockPool(2_097_152);
      assert.equal(p.capacity, 2_097_152);
      p._ensureCapacity(2_097_153);
      assert.equal(p.capacity, 3_145_728, '2M -> 3M exact 1.5x 16,384-rock aligned');
      assert.equal(p.capacity & 16383, 0, 'capacity aligned to 16,384-rock page boundary');
      p._ensureCapacity(3_145_729);
      assert.equal(p.capacity, 4_718_592, '3M -> 4.5M exact 1.5x 16,384-rock aligned');
      assert.equal(p.capacity & 16383, 0, 'capacity aligned to 16,384-rock page boundary');
    }

    // 3) Mid-epoch _reallocate() crossing proxy & 16B sync + spawn-band, wrap-seam, tiny & extreme velocities parity
    {
      const p = new RockPool(8192);
      const rnd = makePrng(0x20261215);
      // Fill >= 8192 rocks across spawn band [-64, 564] x [-64, 464] with mixed 4-wide SIMD & scalar tail groups
      for (let i = 0; i < 8100; i++) {
        const sz = [24, 32, 48, 64][i & 3];
        const x = -64 + rnd() * 628;
        const y = -64 + rnd() * 528;
        const vx = i % 41 === 0 ? (rnd() - 0.5) * 1e-4 : (i % 53 === 0 ? (rnd() - 0.5) * 28 : (rnd() - 0.5) * 3.8);
        const vy = i % 41 === 0 ? (rnd() - 0.5) * 1e-4 : (i % 53 === 0 ? (rnd() - 0.5) * 28 : (rnd() - 0.5) * 3.8);
        p.add(sz, x, y, vx, vy, (i & 31) + 1, i % 5 === 0 ? 1 : 0, false);
      }
      // Deliberate wrap-seam stress rocks inside 4-wide SIMD groups (x in [-0.5, -0.45) / [499.45, 499.5), y-sz same)
      const seamCases = [
        [32, -0.49, 120.2, 0.002, 0.0],
        [48, -0.451, 200.4, 0.001, -0.001],
        [24, 499.48, 80.1, -0.002, 0.0],
        [64, 499.452, 310.7, -0.001, 0.002],
        [32, 120.0, 31.51, 0.0, 0.002],
        [48, 220.0, 47.54, 0.001, 0.001],
        [24, 320.0, 423.48, 0.0, -0.002],
        [64, 410.0, 463.452, -0.001, -0.001],
      ];
      for (let k = 0; k < seamCases.length; k++) {
        const [sz, x, y, vx, vy] = seamCases[k];
        p.add(sz, x, y, vx, vy, ((k * 3) & 31) + 1, 0, false);
      }

      const ep = buildCpuEpochState(p, false);
      assert.equal(ep.bucketProxy.length, 8192 * 4);
      // Force mid-epoch reallocation 8192 -> 12288+ (1.5x)
      for (let extra = 0; extra < 120; extra++) {
        const sz = [24, 32, 48, 64][extra & 3];
        p.add(sz, rnd() * 500, rnd() * 400, (rnd() - 0.5) * 4, (rnd() - 0.5) * 4, (extra & 31) + 1, 0, false);
      }
      assert.ok(p.capacity > 8192, 'mid-epoch reallocation grew capacity');

      const fbWasm = new IndexedFramebuffer(assets.palette);
      const fbJs = new IndexedFramebuffer(assets.palette);
      const hitsWasm = [];
      const hitsJs = [];
      for (const dt of [0, 1, 5, 11, 16]) {
        ep.dt = dt;
        setWasmSimdEnabled(true);
        fbWasm.clear();
        fbWasm.beginOccludedBatch();
        fbWasm.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
        const fW0 = queryEpochFirstHit(p, ep, dt, 498, 200, 14, false);
        const fW1 = queryEpochFirstHit(p, ep, dt, 2, 120, 14, true);
        hitsWasm.length = 0;
        queryEpochAllHits(p, ep, dt, 250, 200, 24, hitsWasm);

        setWasmSimdEnabled(false);
        fbJs.clear();
        fbJs.beginOccludedBatch();
        fbJs.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
        const fJ0 = queryEpochFirstHit(p, ep, dt, 498, 200, 14, false);
        const fJ1 = queryEpochFirstHit(p, ep, dt, 2, 120, 14, true);
        hitsJs.length = 0;
        queryEpochAllHits(p, ep, dt, 250, 200, 24, hitsJs);

        let diff = 0;
        for (let i = 0; i < fbWasm.indices.length; i++) if (fbWasm.indices[i] !== fbJs.indices[i]) diff++;
        assert.equal(diff, 0, `Wave F2 dt=${dt} pixel diff (${diff})`);
        assert.equal(fbWasm._uncovered, fbJs._uncovered, `Wave F2 dt=${dt} _uncovered parity`);
        assert.equal(fW0, fJ0, `Wave F2 dt=${dt} firstHit normal parity`);
        assert.equal(fW1, fJ1, `Wave F2 dt=${dt} firstHit outermostFirst parity`);
        assert.deepEqual(hitsWasm, hitsJs, `Wave F2 dt=${dt} allHits parity`);
      }
    }

    // 4) Sparse 4-wide SIMD wrap-seam isolation: cover tx=0..30 or leave tx=31 uncovered so seamX4/seamY4 MUST trigger in 4-wide SIMD
    {
      const p = new RockPool(4200);
      // 4100 tiny rocks packed at (200, 200) -> tx=12..14 covered; put seam rocks at index 0..7 so they sit in the FIRST 4-wide SIMD groups of their cell!
      p.add(32, -0.495, 100.2, 0.002, 0.0, 7, 0, false);   // x + 0.002*dt crosses -0.5 -> wraps to 499.5!
      p.add(32, 499.495, 150.4, -0.002, 0.0, 11, 0, false);// wraps near 499.5 / -0.5!
      p.add(32, 100.2, 31.505, 0.0, 0.002, 13, 0, false);  // y - 32 crosses -0.5 -> wraps to 399.5!
      p.add(32, 150.4, 431.495, 0.0, -0.002, 17, 0, false);// y - 32 near 399.5!
      for (let i = 4; i < 4120; i++) {
        p.add(24, 200 + (i % 64), 200 + ((i >>> 6) % 32), 0.1, 0.1, (i & 31) + 1, 0, false);
      }
      const ep = buildCpuEpochState(p, false);
      const fbWasm = new IndexedFramebuffer(assets.palette);
      const fbJs = new IndexedFramebuffer(assets.palette);
      for (const dt of [0, 1, 3, 8, 16]) {
        ep.dt = dt;
        setWasmSimdEnabled(true);
        fbWasm.clear();
        fbWasm.beginOccludedBatch();
        fbWasm.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
        setWasmSimdEnabled(false);
        fbJs.clear();
        fbJs.beginOccludedBatch();
        fbJs.drawRocksSoAFrontToBack(p, assets.rockSets[0], ep);
        let diff = 0;
        for (let i = 0; i < fbWasm.indices.length; i++) if (fbWasm.indices[i] !== fbJs.indices[i]) diff++;
        assert.equal(diff, 0, `Wave F2 sparse seam dt=${dt} pixel diff (${diff})`);
        assert.equal(fbWasm._uncovered, fbJs._uncovered, `Wave F2 sparse seam dt=${dt} _uncovered parity`);
      }
    }
  } finally {
    setWasmSimdEnabled(prevSimd);
  }
});

test('Wave F3: split StepUniforms/BulletStepUniforms, cellSlabMask O(1) skip + recull_wg_cells, and lazy packed RenderUniforms', async () => {
  const assets = await getAssets();

  // 1) Binary uniform layout & shader contracts
  assert.equal(STEP_UNIFORM_BYTES, 176);
  assert.equal(STEP_UNIFORM_STRIDE, 256);
  assert.equal(BULLET_STEP_UNIFORM_BYTES, 16896);
  assert.equal(BULLET_GRID_THRESHOLD, 16);
  assert.equal(GPU_CELL_SLAB_MASK_OFFSET, 25633);
  assert.equal(RENDER_UNIFORM_BYTES, 5760);

  assert.ok(PREFIX_SUM_BUCKETS_WGSL.includes('slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + c] = mask'));
  assert.ok(BUILD_ACTIVE_PREP_WGSL.includes('slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + i]'));
  assert.ok(COMPUTE_RASTER_WGSL.includes('recull_wg_cells'));
  assert.ok(COMPUTE_RASTER_WGSL.includes('countLeadingZeros(avail)'));
  assert.ok(FIND_BULLET_WINNERS_WGSL.includes('bcount <= BULLET_GRID_THRESHOLD_U'));
  assert.ok(STEP_EASY_WGSL.includes('bcount <= BULLET_GRID_THRESHOLD_U'));
  assert.ok(FINALIZE_TICK_WGSL.includes('var<uniform> bulletData: BulletStepUniforms'));
  assert.ok(RENDER_EASY_WGSL.includes('unpack4x8unorm(st.rgba)'));

  // 2) Lazy RenderUniforms upload + packed rgba stars + bcount<=16 grid skip
  const gpuEng = new WebGPUEasyEngine({ assets });
  const writes = [];
  gpuEng.stepUniformBuf = { tag: 'step' };
  gpuEng.bulletStepUniformBuf = { tag: 'bullets' };
  gpuEng.renderUniformBuf = { tag: 'render' };
  gpuEng.device = {
    queue: {
      writeBuffer(buf, dstOff, data, srcOff = 0, len) {
        const elemBytes = data.BYTES_PER_ELEMENT || 1;
        const byteLen = len !== undefined ? len * elemBytes : (data.byteLength - srcOff * elemBytes);
        const bufCopy = ArrayBuffer.isView(data)
          ? new Uint32Array(data.buffer.slice(data.byteOffset + srcOff * elemBytes, data.byteOffset + srcOff * elemBytes + byteLen))
          : new Uint32Array(data.slice(0));
        writes.push({ buf, dstOff, byteLen, u32: bufCopy });
      },
    },
  };

  const starsA = [{ x: 10, y: 20, color: 5 }, { x: 30, y: 40, color: 12 }];
  const starsB = [{ x: 50, y: 60, color: 9 }];
  const baseEngine = {
    ship: { x: 250, y: 200, vx: 0, vy: 0, dir: 1, shieldOn: false },
    bullets: [],
    stars: starsA,
    tick: 1,
    rockSetIndex: 0,
    config: { drawStarfield: true, drawShrapnel: false },
  };

  // First render pack uploads full RENDER_UNIFORM_BYTES (5760 B) including packed stars
  gpuEng._packRenderUniforms(baseEngine);
  assert.equal(writes.length, 1);
  assert.equal(writes[0].byteLen, RENDER_UNIFORM_BYTES);
  const pOff = (5 & 255) * 4;
  const expRgba = ((assets.palette[pOff] & 255) | ((assets.palette[pOff + 1] & 255) << 8) | ((assets.palette[pOff + 2] & 255) << 16) | 0xFF000000) >>> 0;
  assert.equal(writes[0].u32[RENDER_STAR_U32_OFFSET + 2], expRgba);

  // Second render pack with 0 bullets and same stars uploads only 64 B header!
  writes.length = 0;
  gpuEng._packRenderUniforms(baseEngine);
  assert.equal(writes.length, 1);
  assert.equal(writes[0].byteLen, 64);

  // Render pack with 3 bullets and same stars uploads 64 + 3*32 = 160 B!
  writes.length = 0;
  baseEngine.bullets = [
    { x: 10, y: 20, vx: 1, vy: 0, _gpuId: 1, dead: false },
    { x: 15, y: 25, vx: 1, vy: 0, _gpuId: 2, dead: false },
    { x: 20, y: 30, vx: 1, vy: 0, _gpuId: 3, dead: false },
  ];
  gpuEng._packRenderUniforms(baseEngine);
  assert.equal(writes[0].byteLen, 64 + 3 * 32);

  // Changing stars array reference triggers full 5760 B upload again
  writes.length = 0;
  baseEngine.stars = starsB;
  gpuEng._packRenderUniforms(baseEngine);
  assert.equal(writes[0].byteLen, RENDER_UNIFORM_BYTES);

  // 3) Step uniforms: bcount <= 16 skips CPU buildBulletBitmaskGrid & uploads only bcount*32 B; bcount > 16 populates full grid
  writes.length = 0;
  gpuEng._bulletStepBatchU32.fill(0xDEADBEEF);
  baseEngine.bullets = Array.from({ length: 5 }, (_, i) => ({ x: 100 + i * 20, y: 200, vx: 1, vy: 0, _gpuId: i + 1, dead: false }));
  gpuEng._packStepUniforms(baseEngine);
  const smallWrite = writes.find((w) => w.buf === gpuEng.bulletStepUniformBuf);
  assert.ok(smallWrite);
  assert.equal(smallWrite.byteLen, 5 * 32, 'bcount <= 16 uploads only active bullet entries (5 * 32 = 160 B)');
  assert.equal(gpuEng._bulletStepBatchU32[BULLET_STEP_GRID_U32_OFFSET], 0xDEADBEEF, 'bcount <= 16 skips bullet_grid fill');

  writes.length = 0;
  baseEngine.bullets = Array.from({ length: 20 }, (_, i) => ({ x: 100 + i * 10, y: 200, vx: 1, vy: 0, _gpuId: i + 1, dead: false }));
  gpuEng._packStepUniforms(baseEngine);
  const bigWrite = writes.find((w) => w.buf === gpuEng.bulletStepUniformBuf);
  assert.ok(bigWrite);
  assert.equal(bigWrite.byteLen, BULLET_STEP_UNIFORM_BYTES, 'bcount > 16 uploads full BULLET_STEP_UNIFORM_BYTES (16,896 B)');
  let nonZeroGrid = 0;
  for (let w = BULLET_STEP_GRID_U32_OFFSET; w < bigWrite.u32.length; w++) {
    if (bigWrite.u32[w] !== 0) { nonZeroGrid++; break; }
  }
  assert.ok(nonZeroGrid > 0, 'bcount > 16 populates bullet_grid');

  // 4) Single-submit frame loop + 16x low-bullet writeBytes + back-to-back commitSubSteps flush ordering
  {
    const prevMapMode = globalThis.GPUMapMode;
    const prevBufUsage = globalThis.GPUBufferUsage;
    globalThis.GPUMapMode = { READ: 1 };
    globalThis.GPUBufferUsage = { STORAGE: 2, COPY_SRC: 4, COPY_DST: 8 };
    try {
    const fakeBuf = () => ({ destroy() {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(64), unmap() {} });
    const fEng = new WebGPUEasyEngine({ assets });
    let encodersCreated = 0;
    let submitCount = 0;
    let renderPasses = 0;
    let computePasses = 0;
    const frameWrites = [];
    const events = [];
    fEng.ready = true;
    fEng.active = true;
    fEng.rockCapacity = 8192;
    fEng.lastKnownRocksAlive = 1000;
    fEng.epochValid = true;
    fEng.epochDt = 0;
    fEng.stepUniformBuf = fakeBuf();
    fEng.bulletStepUniformBuf = fakeBuf();
    fEng.renderUniformBuf = fakeBuf();
    fEng.epochRebuildUniformBuf = fakeBuf();
    fEng.dispatchArgsBuf = fakeBuf();
    fEng.activeDispatchArgsBuf = fakeBuf();
    fEng.countersBuf = fakeBuf();
    fEng.slabCellCountsBuf = fakeBuf();
    fEng.activeRangesBuf = fakeBuf();
    fEng.bucketRockIdsBuf = fakeBuf();
    fEng.stagingBufs = [fakeBuf(), fakeBuf()];
    fEng.countBufs = [fakeBuf(), fakeBuf()];
    fEng.preparePipeline = {};
    fEng.rebaseCompactPipeline = {};
    fEng.countBucketsPipeline = {};
    fEng.prefixSumBucketsPipeline = {};
    fEng.scatterBucketsPipeline = {};
    fEng.activePrepPipeline = {};
    fEng.findWinnersPipeline = {};
    fEng.stepPipeline = {};
    fEng.finalizePipeline = {};
    fEng.computeRasterPipeline = {};
    fEng.renderPipeline = {};
    fEng.rockRasterTex = {};
    fEng.depthView = {};
    fEng.prepareBindGroups = [{}, {}];
    fEng.rebaseCompactBindGroups = [{}, {}];
    fEng.countBucketsBindGroups = [{}, {}];
    fEng.prefixSumBucketsBindGroups = [{}, {}];
    fEng.scatterBucketsBindGroups = [{}, {}];
    fEng.activePrepBindGroups = [{}, {}];
    fEng.findWinnersBindGroups = [{}, {}];
    fEng.stepBindGroups = [{}, {}];
    fEng.finalizeBindGroups = [{}, {}];
    fEng.computeRasterBindGroups = [{}, {}];
    fEng.renderBindGroups = [{}, {}];
    fEng.renderPassBindGroup = {};
    fEng.bulletStepBindGroup = {};
    fEng.device = {
      queue: {
        writeBuffer(buf, dstOff, data, srcOff = 0, len) {
          const elemBytes = data.BYTES_PER_ELEMENT || 1;
          const byteLen = len !== undefined ? len * elemBytes : (data.byteLength - srcOff * elemBytes);
          frameWrites.push({ buf, dstOff, byteLen });
          events.push({ type: 'write', buf, byteLen });
        },
        submit(cmds) {
          submitCount += cmds.length;
          events.push({ type: 'submit', count: cmds.length });
        },
      },
      createCommandEncoder() {
        encodersCreated += 1;
        return {
          clearBuffer() {},
          copyBufferToBuffer() {},
          beginComputePass() {
            computePasses += 1;
            return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} };
          },
          beginRenderPass() {
            renderPasses += 1;
            return { setPipeline() {}, setBindGroup() {}, draw() {}, drawIndirect() {}, end() {} };
          },
          finish() { return { ok: true }; },
        };
      },
    };

    const targetView = {};
    fEng.beginFrame();
    fEng.stepTick(baseEngine);
    assert.equal(submitCount, 0, 'stepTick inside beginFrame defers submit');
    fEng.renderFrame(baseEngine, targetView);
    assert.equal(submitCount, 0, 'renderFrame inside beginFrame defers submit until endFrame');
    fEng.endFrame();
    assert.equal(encodersCreated, 1, 'beginFrame+stepTick+renderFrame+endFrame creates 1 encoder');
    assert.equal(submitCount, 1, 'beginFrame+stepTick+renderFrame+endFrame emits 1 queue.submit');
    assert.ok(computePasses >= 3 && renderPasses === 1);

    // 16x active low-bullet firing (5 bullets/substep): compact 2,560 B bullet writes instead of 270,336 B!
    frameWrites.length = 0;
    baseEngine.bullets = Array.from({ length: 5 }, (_, i) => ({ x: 100 + i * 20, y: 200, vx: 1, vy: 0, _gpuId: i + 1, dead: false }));
    fEng.beginFrame();
    for (let s = 0; s < 16; s++) fEng.packSubStep(s, baseEngine);
    fEng.commitSubSteps(16);
    fEng.renderFrame(baseEngine, targetView);
    fEng.endFrame();
    const bulletBytes16x = frameWrites
      .filter((w) => w.buf === fEng.bulletStepUniformBuf)
      .reduce((acc, w) => acc + w.byteLen, 0);
    assert.equal(bulletBytes16x, 16 * 5 * 32, '16x low-bullet firing uploads only 16 * 5 * 32 = 2,560 B');

    // Back-to-back commitSubSteps inside beginFrame flushes prior encoder BEFORE writing new step uniforms
    events.length = 0;
    fEng.beginFrame();
    fEng.stepTick(baseEngine);
    fEng.stepTick(baseEngine);
    fEng.endFrame();
    const firstSubmitIdx = events.findIndex((e) => e.type === 'submit');
    const secondStepWriteIdx = events.findIndex((e, idx) => idx > firstSubmitIdx && e.type === 'write' && e.buf === fEng.stepUniformBuf);
    const firstStepWriteIdx = events.findIndex((e) => e.type === 'write' && e.buf === fEng.stepUniformBuf);
    assert.ok(firstSubmitIdx > firstStepWriteIdx, 'prior encoder submits before second commitSubSteps writes');
    assert.ok(secondStepWriteIdx > firstSubmitIdx, 'second commitSubSteps writes after prior encoder flush');

    // _ensureRockCapacity flushes open _pendingFrameEnc BEFORE destroying old rockBufs
    events.length = 0;
    fEng.prepareLayout = {};
    fEng.rebaseCompactLayout = {};
    fEng.countBucketsLayout = {};
    fEng.prefixSumBucketsLayout = {};
    fEng.scatterBucketsLayout = {};
    fEng.activePrepLayout = {};
    fEng.findWinnersLayout = {};
    fEng.stepLayout0 = {};
    fEng.finalizeLayout0 = {};
    fEng.computeRasterLayout = {};
    fEng.renderLayout0 = {};
    fEng.atlasTex = { createView() { return {}; } };
    fEng.rockRasterTex = { createView() { return {}; } };
    fEng.atlasView = {};
    fEng.atlasSampler = {};
    fEng.rockRowMasksBuf = fakeBuf();
    fEng.slabCellStartBuf = fakeBuf();
    fEng.slabCellWriteBuf = fakeBuf();
    fEng.bulletDeadIdBuf = fakeBuf();
    fEng.shrapnelBuf = fakeBuf();
    fEng.shrapnelIndirectBuf = fakeBuf();
    fEng.renderIndirectBuf = fakeBuf();
    fEng.renderGpuStateBuf = fakeBuf();
    fEng.rockRasterTexView = {};
    fEng.device.createBuffer = () => fakeBuf();
    fEng.device.createBindGroup = () => ({});
    let destroyedBeforeSubmit = false;
    const oldRock0 = {
      destroy() {
        if (!events.some((e) => e.type === 'submit')) destroyedBeforeSubmit = true;
      },
    };
    fEng.rockBufs = [oldRock0, fakeBuf()];
    fEng.beginFrame();
    fEng.stepTick(baseEngine);
    fEng.lastKnownRocksAlive = 7000; // > 0.65 * 8192 -> triggers _ensureRockCapacity inside next commitSubSteps
    fEng.stepTick(baseEngine);
    fEng.endFrame();
    assert.equal(destroyedBeforeSubmit, false, '_ensureRockCapacity flushes _pendingFrameEnc before destroying old rockBufs');

    // Standalone stepTick + renderFrame without beginFrame still submits immediately (no leaked encoder)
    encodersCreated = 0;
    submitCount = 0;
    fEng.stepTick(baseEngine);
    fEng.renderFrame(baseEngine, targetView);
    assert.equal(encodersCreated, 2);
    assert.equal(submitCount, 2);

    // beginFrame + stepTick without renderFrame still flushes on endFrame
    encodersCreated = 0;
    submitCount = 0;
    fEng.beginFrame();
    fEng.stepTick(baseEngine);
    assert.equal(submitCount, 0);
    fEng.endFrame();
    assert.equal(encodersCreated, 1);
    assert.equal(submitCount, 1);
    } finally {
      if (prevMapMode === undefined) delete globalThis.GPUMapMode;
      else globalThis.GPUMapMode = prevMapMode;
      if (prevBufUsage === undefined) delete globalThis.GPUBufferUsage;
      else globalThis.GPUBufferUsage = prevBufUsage;
    }
  }
});

test('Wave F4: CPU/WASM hot-path parity — _destroyRocksBatch, repulsor mid-epoch, hotInEpoch/SIMD tail, 16K hot & 512K hits cap', async () => {
  const assets = await getAssets();
  const prevWasm = isWasmSimdEnabled();
  try {
    setWasmSimdEnabled(true);
    const makePrng = (seed) => {
      let s = seed >>> 0;
      return () => {
        s = (s + 0x6d2b79f5) | 0;
        let t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    };

    // 1) _destroyRocksBatch exact score (250/150/75/25), split RNG order, dedup, >32 shrapnel cap & SCORE+ parity
    {
      const eBatch = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(777) });
      const eRef = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(777) });
      const sBatch = createUnboundedScoreController({ engine: eBatch });
      const sRef = createUnboundedScoreController({ engine: eRef });
      eBatch.startNewGame();
      eRef.startNewGame();
      eBatch.wave = 5000;
      eRef.wave = 5000;
      eBatch._rockPool.clear();
      eRef._rockPool.clear();
      const tiers = [64, 48, 32, 24];
      for (let i = 0; i < 6000; i++) {
        const sz = tiers[i & 3];
        const x = (i * 19.25) % 480;
        const y = 64 + ((i * 13.75) % 320);
        const vx = ((i % 7) - 3) * 0.5;
        const vy = ((i % 5) - 2) * 0.5;
        eBatch._rockPool.add(sz, x, y, vx, vy, (i % 32) + 1, i % 2 === 0 ? 1 : -1, false);
        eRef._rockPool.add(sz, x, y, vx, vy, (i % 32) + 1, i % 2 === 0 ? 1 : -1, false);
      }
      eBatch._skipRender = true;
      eRef._skipRender = true;
      eBatch.stepTick();
      eRef.stepTick();
      assert.equal(eBatch._epoch.active, true);

      // Kill 28 mixed-tier rocks (<= 32 shrapnel cap) including duplicates: RNG, score, splits & SCORE+ match bit-for-bit
      const killIndices = [];
      for (let i = 10; i < 38; i++) killIndices.push(i * 10);
      killIndices.push(100, 200, 300); // duplicates
      const killedBatch = eBatch._destroyRocksBatch(killIndices, true);
      let killedRef = 0;
      for (let k = 0; k < killIndices.length; k++) {
        const idx = killIndices[k];
        if (eRef._rockPool.isDead(idx)) continue;
        eRef._materializeDeadEpochRockPos(eRef._rockPool, eRef._epoch, idx);
        eRef._destroyRock(eRef._rockPool.scratchView(idx), true, null);
        killedRef++;
      }
      assert.equal(killedBatch, killedRef);
      assert.equal(eBatch.score, eRef.score, 'batch score must match 25/75/150/250 tiers exactly');
      assert.equal(eBatch._rockPool.length, eRef._rockPool.length, 'split count must match');
      assert.equal(eBatch.randInt(100000), eRef.randInt(100000), 'RNG state must stay bit-exact');
      assert.deepEqual(sBatch.getStats().rocksLeft, sRef.getStats().rocksLeft);
      assert.deepEqual(sBatch.getStats().rockKills, sRef.getStats().rockKills);

      // Kill > 32 mixed-tier rocks (80): score, split count & SCORE+ still match and shrapnel/fireballs cap at 32
      const bigKills = [];
      for (let i = 40; i < 120; i++) bigKills.push(i * 10);
      const fbBefore = eBatch._fireballPool.length;
      const bigKilled = eBatch._destroyRocksBatch(bigKills, true);
      for (let k = 0; k < bigKills.length; k++) {
        const idx = bigKills[k];
        if (eRef._rockPool.isDead(idx)) continue;
        eRef._materializeDeadEpochRockPos(eRef._rockPool, eRef._epoch, idx);
        eRef._destroyRock(eRef._rockPool.scratchView(idx), true, null);
      }
      assert.equal(bigKilled, 80);
      assert.equal(eBatch.score, eRef.score, 'batch score (>32 kills) must match 25/75/150/250 tiers');
      assert.equal(eBatch._rockPool.length, eRef._rockPool.length);
      assert.equal(eBatch._fireballPool.length - fbBefore, 32, 'fireball/shrapnel per-batch cap must hold at 32');
      assert.deepEqual(sBatch.getStats().rocksLeft, sRef.getStats().rocksLeft);
      assert.deepEqual(sBatch.getStats().rockKills, sRef.getStats().rockKills);

      // Also test splitsNeeded === 0 fast path (all size-24 rocks)
      const smallKills = [];
      for (let i = 3; i < 400; i += 4) smallKills.push(i);
      const smallKilled = eBatch._destroyRocksBatch(smallKills, true);
      assert.equal(smallKilled, 100);
      assert.equal(sBatch.getStats().rocksLeft.bySize[24] >= 0, true);
      sBatch.destroy();
      sRef.destroy();
    }

    // 2) >4096 hot rocks (up to 10,000 < 16,384) stay on WASM Tile32 + SIMD tail without _hotOverflow
    {
      const eng = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(99) });
      await eng._rockPool._wasmPromise;
      eng.startNewGame();
      eng.wave = 5000;
      eng._rockPool.clear();
      for (let i = 0; i < 12000; i++) {
        const fast = i < 6000;
        eng._rockPool.add(
          24,
          (i * 7.5) % 480,
          24 + ((i * 5.25) % 360),
          fast ? 6.0 : 1.0,
          fast ? -6.0 : -1.0,
          1,
          1,
          false
        );
      }
      eng._skipRender = true;
      eng.stepTick();
      assert.equal(eng._epoch.active, true);
      assert.equal(eng._epoch.useWasmTile32, true);
      assert.equal(eng._epoch._hotOverflow, false);
      assert.equal(eng._epoch._hotInCount, 6000, '6000 fast rocks must fit inside TILE32_HOT_CAP=16384');

      // Step several ticks with odd tail splits + repulsor/destructo ship collision
      eng.ship = {
        x: 240, y: 200, ix: 240, iy: 200, vx: 0, vy: 0,
        width: 24, height: 24, radius: 12, dir: 1, alive: true, hp: 1, shieldOn: true,
      };
      eng.destructoShield = true;
      eng.repulsorShield = true;
      eng._easyOutermostFirst = true;
      for (let t = 0; t < 5; t++) eng.stepTick();
      assert.equal(eng._epoch._hotOverflow, false);
    }

    // 3) queryEpochAllHits >65536 hits (100,000 overlapping rocks) without brute-force fallback
    {
      const { buildCpuEpochState, queryEpochAllHits } = await import('../src/spatial_ballistics.js');
      const pool = new RockPool(110000);
      await pool._wasmPromise;
      for (let i = 0; i < 100000; i++) {
        pool.add(24, 240 + (i & 3) * 0.1, 200 + ((i >>> 2) & 3) * 0.1, 0.5, -0.5, 1, 1, false);
      }
      const epoch = buildCpuEpochState(pool, false, null);
      assert.equal(epoch.useWasmTile32, true);
      epoch.dt = 3;
      const out = [];
      queryEpochAllHits(pool, epoch, 3, 250, 190, 15, out);
      assert.equal(out.length, 100000, 'queryEpochAllHits must return all 100k hits via WASM hitsOut');
      assert.equal(out[0], 0);
      assert.equal(out[99999], 99999);
    }

    // 4) queryEpochFirstHit with bucketProxy prefilter matches brute-force across outermostFirst & normal
    {
      const { buildCpuEpochState, evalAnalyticalCpuPos, queryEpochFirstHit } = await import('../src/spatial_ballistics.js');
      const { unpackRockSize } = await import('../src/rocks.js');
      const { ROCK_TIERS } = await import('../src/constants.js');
      const rnd = makePrng(2026);
      const pool = new RockPool(5000);
      await pool._wasmPromise;
      const sizes = [24, 32, 48, 64];
      for (let i = 0; i < 4500; i++) {
        const sz = sizes[i & 3];
        pool.add(
          sz,
          rnd() * 499,
          sz + rnd() * 399,
          (rnd() * 2 - 1) * 2.5,
          (rnd() * 2 - 1) * 2.5,
          (i % 32) + 1,
          i % 2 === 0 ? 1 : -1,
          false
        );
      }
      const epoch = buildCpuEpochState(pool, false, null);
      assert.equal(epoch.useWasmTile32, true);
      assert.ok(epoch.bucketProxy);
      for (const outermostFirst of [false, true]) {
        for (const dt of [0, 5, 16]) {
          epoch.dt = dt;
          for (let q = 0; q < 30; q++) {
            const qx = q < 6 ? (q & 1 ? 498 : 2) : rnd() * 500;
            const qy = q < 6 ? (q & 2 ? 398 : 2) : rnd() * 400;
            const got = queryEpochFirstHit(pool, epoch, dt, qx, qy, 5, outermostFirst);
            let exp = -1;
            const start = outermostFirst ? pool.length - 1 : 0;
            const end = outermostFirst ? -1 : pool.length;
            const step = outermostFirst ? -1 : 1;
            for (let j = start; j !== end; j += step) {
              const p = pool.packed[j];
              if (p < 0) continue;
              const sz = unpackRockSize(p);
              const ana = dt > 0
                ? evalAnalyticalCpuPos(pool.x[j], pool.y[j], pool.vx[j], pool.vy[j], sz, 1, 1, dt)
                : { x: pool.x[j], y: pool.y[j] };
              const dx = qx - (ana.x + sz * 0.5);
              const dy = qy - (ana.y - sz * 0.5);
              const r = 5 + ROCK_TIERS[sz].radius;
              if (dx * dx + dy * dy < r * r) {
                exp = j;
                break;
              }
            }
            assert.equal(got, exp, `firstHit mismatch outermost=${outermostFirst} dt=${dt} q=${q}`);
          }
        }
      }
    }
  } finally {
    setWasmSimdEnabled(prevWasm);
  }
});

test('Wave F5: WebGPU fireball blast-ring parity, adaptive HUD sync scheduler, and mobile portrait ?touch=1 layout polish', async () => {
  const assets = await getAssets();

  // 1) Fireball sprite atlas packing + WGSL bindings/shader contracts (<= 8 storage buffers, <= 2 vertex storage buffers)
  assert.equal(EASY_ATLAS_W, 1024);
  assert.equal(EASY_ATLAS_H, 2328);
  assert.equal(FIREBALL_ATLAS_X, 128);
  assert.equal(GPU_FIREBALL_CAP, 512);

  const { data: atlas } = packEasySpriteAtlasRgba(assets);
  for (let f = 1; f <= 12; f++) {
    const x0 = FIREBALL_ATLAS_X + (f - 1) * 24;
    const y0 = 2304;
    let opaque = 0;
    for (let dy = 0; dy < 24; dy++) {
      for (let dx = 0; dx < 24; dx++) {
        const off = ((y0 + dy) * EASY_ATLAS_W + (x0 + dx)) * 4;
        if (atlas[off + 3] > 0) opaque++;
      }
    }
    assert.ok(opaque > 10, `fireball frame ${f} must pack opaque pixels at (${x0}, ${y0})`);
  }

  assert.ok(!STEP_EASY_WGSL.includes('@binding(9)'), 'STEP_EASY_WGSL must stay within 8 storage buffer floor');
  assert.ok(!RENDER_EASY_WGSL.includes('@binding(4) var<storage'), 'RENDER_EASY_WGSL must stay within 2 vertex storage buffers');
  assert.ok(STEP_EASY_WGSL.includes('fireball_enabled') && STEP_EASY_WGSL.includes('fireball_head'));
  assert.ok(FINALIZE_TICK_WGSL.includes('shrapnelIndirect.fireball') && FINALIZE_TICK_WGSL.includes('fireball_count'));
  assert.ok(RENDER_EASY_WGSL.includes('passParams.pass_kind == 5u') && RENDER_EASY_WGSL.includes('u.shrapnel_cap + iid'));

  // 2) WebGPUEasyEngine fireball uniform wiring + renderFrame drawIndirect(offset 16) + 1.0 submit/frame + unchanged idle writeBytes
  {
    const prevMapMode = globalThis.GPUMapMode;
    const prevBufUsage = globalThis.GPUBufferUsage;
    globalThis.GPUMapMode = { READ: 1 };
    globalThis.GPUBufferUsage = { STORAGE: 2, COPY_SRC: 4, COPY_DST: 8 };
    try {
      const fakeBuf = () => ({ destroy() {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(64), unmap() {} });
      const fEng = new WebGPUEasyEngine({ assets });
      const writes = [];
      const indirectDraws = [];
      const passOffsets = [];
      let submitCount = 0;
      fEng.ready = true;
      fEng.active = true;
      fEng.rockCapacity = 8192;
      fEng.lastKnownRocksAlive = 1000;
      fEng.epochValid = true;
      fEng.epochDt = 0;
      fEng.stepUniformBuf = fakeBuf();
      fEng.bulletStepUniformBuf = fakeBuf();
      fEng.renderUniformBuf = fakeBuf();
      fEng.epochRebuildUniformBuf = fakeBuf();
      fEng.dispatchArgsBuf = fakeBuf();
      fEng.activeDispatchArgsBuf = fakeBuf();
      fEng.countersBuf = fakeBuf();
      fEng.slabCellCountsBuf = fakeBuf();
      fEng.activeRangesBuf = fakeBuf();
      fEng.bucketRockIdsBuf = fakeBuf();
      fEng.shrapnelIndirectBuf = fakeBuf();
      fEng.renderIndirectBuf = fakeBuf();
      fEng.renderGpuStateBuf = fakeBuf();
      fEng.stagingBufs = [fakeBuf(), fakeBuf()];
      fEng.countBufs = [fakeBuf(), fakeBuf()];
      fEng.preparePipeline = {};
      fEng.rebaseCompactPipeline = {};
      fEng.countBucketsPipeline = {};
      fEng.prefixSumBucketsPipeline = {};
      fEng.scatterBucketsPipeline = {};
      fEng.activePrepPipeline = {};
      fEng.findWinnersPipeline = {};
      fEng.stepPipeline = {};
      fEng.finalizePipeline = {};
      fEng.computeRasterPipeline = {};
      fEng.renderPipeline = {};
      fEng.rockRasterTex = {};
      fEng.depthView = {};
      fEng.prepareBindGroups = [{}, {}];
      fEng.rebaseCompactBindGroups = [{}, {}];
      fEng.countBucketsBindGroups = [{}, {}];
      fEng.prefixSumBucketsBindGroups = [{}, {}];
      fEng.scatterBucketsBindGroups = [{}, {}];
      fEng.activePrepBindGroups = [{}, {}];
      fEng.findWinnersBindGroups = [{}, {}];
      fEng.stepBindGroups = [{}, {}];
      fEng.finalizeBindGroups = [{}, {}];
      fEng.computeRasterBindGroups = [{}, {}];
      fEng.renderBindGroups = [{}, {}];
      fEng.renderPassBindGroup = {};
      fEng.bulletStepBindGroup = {};
      fEng.device = {
        queue: {
          writeBuffer(buf, dstOff, data, srcOff = 0, len) {
            const elemBytes = data.BYTES_PER_ELEMENT || 1;
            const byteLen = len !== undefined ? len * elemBytes : (data.byteLength - srcOff * elemBytes);
            writes.push({ buf, dstOff, byteLen });
          },
          submit(cmds) { submitCount += cmds.length; },
        },
        createCommandEncoder() {
          return {
            clearBuffer() {},
            copyBufferToBuffer() {},
            beginComputePass() {
              return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} };
            },
            beginRenderPass() {
              return {
                setPipeline() {},
                setBindGroup(idx, _bg, dynOffsets) {
                  if (idx === 1 && Array.isArray(dynOffsets)) passOffsets.push(dynOffsets[0]);
                },
                draw() {},
                drawIndirect(buf, off) { indirectDraws.push({ buf, off }); },
                end() {},
              };
            },
            finish() { return { ok: true }; },
          };
        },
      };

      const stars = [{ x: 10, y: 20, color: 5 }];
      const engine = {
        ship: { x: 250, y: 200, vx: 0, vy: 0, dir: 1, shieldOn: false },
        bullets: [],
        stars,
        tick: 1,
        rockSetIndex: 0,
        config: { drawStarfield: true, drawShrapnel: true, drawFireball: true },
      };

      // Warm up star packing on frame 0
      fEng.beginFrame();
      fEng.stepTick(engine);
      fEng.renderFrame(engine, {});
      fEng.endFrame();
      assert.equal(fEng._stepBatchU32[15], 1, 'StepUniforms word 15 sets fireball_enabled=1');
      assert.equal(fEng._renderU32[13], 1, 'RenderUniforms word 13 sets draw_fireball=1');
      assert.ok(passOffsets.includes(256 * 5), 'renderFrame selects pass_kind=5 for fireballs');
      assert.ok(
        indirectDraws.some((d) => d.buf === fEng.shrapnelIndirectBuf && d.off === 16),
        'renderFrame draws fireballs via shrapnelIndirectBuf offset 16'
      );

      // Idle frame 1 with 0 bullets and cached stars: exact 320B writeBuffer (256B step + 64B render) & 1.0 submit/frame
      writes.length = 0;
      submitCount = 0;
      passOffsets.length = 0;
      indirectDraws.length = 0;
      engine.config.drawFireball = false;
      fEng.beginFrame();
      fEng.stepTick(engine);
      fEng.renderFrame(engine, {});
      fEng.endFrame();
      const totalWriteBytes = writes.reduce((acc, w) => acc + w.byteLen, 0);
      assert.equal(totalWriteBytes, 256 + 64, 'idle frame preserves exact 320 B/frame writeBuffer budget');
      assert.equal(submitCount, 1, '1.0 queue.submit()/frame invariant preserved');
      assert.ok(!passOffsets.includes(256 * 5), 'drawFireball=false skips fireball pass');

      // Adaptive sync triggers inside WebGPUEasyEngine.commitSubSteps:
      // (a) nearWaveClear (<= 64 rocks alive), (b) largeDelta (>= 1% wave), (c) _hasActiveCombat
      let copyCount = 0;
      const origCreateEnc = fEng.device.createCommandEncoder.bind(fEng.device);
      fEng.device.createCommandEncoder = () => {
        const enc = origCreateEnc();
        const origCopy = enc.copyBufferToBuffer.bind(enc);
        enc.copyBufferToBuffer = (src, srcOff, dst, dstOff, sz) => {
          if (src === fEng.countersBuf && (dst === fEng.stagingBufs[0] || dst === fEng.stagingBufs[1])) {
            copyCount++;
          }
          return origCopy(src, srcOff, dst, dstOff, sz);
        };
        return enc;
      };
      fEng.scheduler = createSyncScheduler({ syncIntervalTicks: 1000, adaptiveWallMs: 100000 });
      fEng._waveInitialRocks = 10000;
      fEng.lastKnownRocksAlive = 50; // <= 64 (nearWaveClear)
      fEng._lastSyncAliveDrop = 0;
      fEng._lastSyncKills = 0;
      fEng._hasActiveCombat = false;
      fEng.beginFrame();
      fEng.packSubStep(0, engine);
      fEng.commitSubSteps(1);
      fEng.endFrame();
      assert.equal(copyCount, 1, 'nearWaveClear triggers adaptive counter sync before 1000-tick interval');
      fEng.scheduler.completeSlot(0, fEng.waveToken);

      fEng.lastKnownRocksAlive = 5000;
      fEng._lastSyncAliveDrop = 200; // 200 >= 1% of 10000 (largeDelta)
      // Requires >= 2 ticks elapsed before largeDelta fires on the next tick
      for (let t = 0; t < 3; t++) {
        fEng.beginFrame();
        fEng.packSubStep(0, engine);
        fEng.commitSubSteps(1);
        fEng.endFrame();
      }
      assert.equal(copyCount, 2, 'largeDelta (>=1% wave) triggers adaptive counter sync');
      fEng.scheduler.completeSlot(1, fEng.waveToken);

      fEng._lastSyncAliveDrop = 0;
      let combatNow = 1000;
      fEng.scheduler = createSyncScheduler({ syncIntervalTicks: 1000, adaptiveWallMs: 150, now: () => combatNow });
      combatNow = 1200; // >= 150ms since scheduler init
      const combatEngine = { ...engine, destructoShield: true, ship: { ...engine.ship, shieldOn: true } };
      fEng.beginFrame();
      fEng.packSubStep(0, combatEngine);
      fEng.commitSubSteps(1);
      fEng.endFrame();
      assert.equal(copyCount, 3, '_hasActiveCombat + wallMs triggers adaptive counter sync');
    } finally {
      if (prevMapMode === undefined) delete globalThis.GPUMapMode;
      else globalThis.GPUMapMode = prevMapMode;
      if (prevBufUsage === undefined) delete globalThis.GPUBufferUsage;
      else globalThis.GPUBufferUsage = prevBufUsage;
    }
  }

  // 3) Adaptive HUD sync scheduler: wall-clock ~150ms during active clearing + delta threshold + near-wave-clear + backpressure safety
  {
    let fakeNow = 1000;
    const sched = createSyncScheduler({ syncIntervalTicks: 30, adaptiveWallMs: 150, now: () => fakeNow });

    // Non-adaptive does not sync early even after 500ms
    fakeNow = 1500;
    assert.equal(sched.onTickDispatched({ adaptive: false }).shouldSync, false);

    // Adaptive syncs crisply at >= 150ms even with mobile 30-tick interval!
    fakeNow = 1000;
    sched.reset();
    assert.equal(sched.onTickDispatched({ adaptive: true, nowMs: 1050 }).shouldSync, false);
    const sWall = sched.onTickDispatched({ adaptive: true, nowMs: 1150 });
    assert.equal(sWall.shouldSync, true);
    assert.equal(sWall.wallDue, true);
    assert.equal(sWall.slot, 0);

    // Second adaptive sync after 150ms uses slot 1; third while both mapping returns backpressure without double-mapping!
    const sWall2 = sched.onTickDispatched({ adaptive: true, nowMs: 1300 });
    assert.equal(sWall2.shouldSync, true);
    assert.equal(sWall2.slot, 1);
    const sBlocked = sched.onTickDispatched({ force: true, adaptive: true, nowMs: 1500 });
    assert.equal(sBlocked.shouldSync, false);
    assert.equal(sBlocked.backpressure, true);
    assert.deepEqual(sched.getSlotStates(), ['mapping', 'mapping']);
    sched.completeSlot(0, sWall.waveToken);
    sched.completeSlot(1, sWall2.waveToken);
    assert.deepEqual(sched.getSlotStates(), ['idle', 'idle']);
  }

  // 4) Mobile ?touch=1 (390x844) portrait layout tightens playfield-to-dock gap without overlap
  {
    const prevWin = globalThis.window;
    const prevDoc = globalThis.document;
    const makeLayoutEl = (tag) => {
      const listeners = new Map();
      const classes = new Set();
      let _rect = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
      const el = {
        tagName: tag.toUpperCase(),
        id: '',
        style: {},
        dataset: {},
        children: [],
        textContent: '',
        classList: {
          add: (...xs) => xs.forEach((x) => classes.add(x)),
          remove: (...xs) => xs.forEach((x) => classes.delete(x)),
          toggle: (x, f) => {
            if (f === undefined) { if (classes.has(x)) classes.delete(x); else classes.add(x); }
            else if (f) classes.add(x); else classes.delete(x);
            return classes.has(x);
          },
          contains: (x) => classes.has(x),
        },
        appendChild(c) { this.children.push(c); return c; },
        append(...cs) { this.children.push(...cs); },
        remove() {},
        setAttribute() {},
        getAttribute() { return null; },
        addEventListener(ev, fn) {
          if (!listeners.has(ev)) listeners.set(ev, []);
          listeners.get(ev).push(fn);
        },
        removeEventListener() {},
        closest() { return null; },
        querySelector() { return null; },
        blur() {},
        setRect(r) { _rect = { ...r }; },
        getBoundingClientRect() {
          const left = el.style.left ? parseFloat(el.style.left) : _rect.left;
          const top = el.style.top ? parseFloat(el.style.top) : _rect.top;
          const w = el.style.width ? parseFloat(el.style.width) : _rect.width;
          const h = el.style.height ? parseFloat(el.style.height) : _rect.height;
          return { left, top, right: left + w, bottom: top + h, width: w, height: h };
        },
      };
      Object.defineProperty(el, 'className', {
        get: () => [...classes].join(' '),
        set: (v) => { classes.clear(); String(v).split(/\s+/).filter(Boolean).forEach((c) => classes.add(c)); },
      });
      return el;
    };

    try {
      const head = makeLayoutEl('head');
      const body = makeLayoutEl('body');
      body.classList.add('yaac-touch-portrait');
      const desktop = makeLayoutEl('div');
      const windowEl = makeLayoutEl('div');
      windowEl.setRect({ left: 5, top: 48, width: 380, height: 291 });
      const touchBar = makeLayoutEl('div');
      touchBar.setRect({ left: 105, top: 656, width: 180, height: 34 });
      const byId = new Map();
      const doc = {
        head,
        body,
        hidden: false,
        createElement(tag) {
          const node = makeLayoutEl(tag);
          Object.defineProperty(node, 'id', {
            get: () => node._id || '',
            set: (v) => {
              node._id = v;
              if (v) byId.set(v, node);
              if (v === 'yaac-easy-dock') node.setRect({ left: 0, top: 0, width: 112, height: 151 });
              if (v === 'yaac-score-dock') node.setRect({ left: 0, top: 0, width: 112, height: 87 });
            },
          });
          return node;
        },
        getElementById: (id) => byId.get(id) || null,
        querySelector: (sel) => (sel === '.yaac-touch-bar' ? touchBar : null),
        addEventListener() {},
        removeEventListener() {},
      };
      const win = { innerWidth: 390, innerHeight: 844, addEventListener() {}, removeEventListener() {} };
      globalThis.window = win;
      globalThis.document = doc;

      const ui = {
        desktop,
        windowEl,
        playfieldW: 500,
        playfieldH: 400,
        maximized: false,
        fitToViewport() {},
        render() {},
        syncHud() {},
        syncMenuStates() {},
        openModal() {},
      };
      const eng = new YaacEngine(assets, { instantTransitions: true });
      const easyMod = initEasyButtonMod({ engine: eng, ui, doc, win });
      const scoreMod = initUnboundedScoreMod({ engine: eng, ui, doc, win, storage: null });

      const gameR = windowEl.getBoundingClientRect();
      const easyR = easyMod.dock.getBoundingClientRect();
      const scoreR = scoreMod.dock.getBoundingClientRect();
      const barR = touchBar.getBoundingClientRect();

      assert.ok(gameR.top <= 20, `portrait game.top tightened (got ${gameR.top})`);
      assert.equal(easyR.top - gameR.bottom, 10, 'EASY dock anchored 10px below #game-window');
      assert.equal(scoreR.top - gameR.bottom, 10, 'SCORE+ dock anchored 10px below #game-window');
      assert.equal(rectsOverlap(gameR, easyR), false);
      assert.equal(rectsOverlap(gameR, scoreR), false);
      assert.equal(rectsOverlap(scoreR, easyR), false);
      assert.equal(rectsOverlap(easyR, barR), false);
      assert.equal(rectsOverlap(scoreR, barR), false);

      scoreMod.destroy();
      easyMod.destroy();
    } finally {
      globalThis.window = prevWin;
      globalThis.document = prevDoc;
    }
  }
});

test('Wave G1: SIMD 4-wide epoch query parity (wraps/high-speed/dead/outermost) and Phase 1B tileIdleSlabs edge-ring early-out + kill-reveal', async () => {
  assert.ok(COMPUTE_RASTER_WGSL.includes('idle_slabs >= 3u'), 'WGSL COMPUTE_RASTER_WGSL includes dense idle_slabs early-out');
  const assets = await getAssets();
  const prevSimd = isWasmSimdEnabled();
  const makePrng = (seed = 0x517cc1b7) => {
    let s = seed >>> 0;
    return () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 0x100000000;
    };
  };
  try {
    // 1) SIMD 4-wide queryEpochFirstHit (outermostFirst=true/false) & queryEpochAllHits parity across wraps + high-speed + dead rocks
    for (const [n, vScale] of [[5000, 4], [100000, 4], [32768, 24]]) {
      setWasmSimdEnabled(true);
      const pool = new RockPool(n);
      const rnd = makePrng(0x517cc1b7 + n + vScale);
      for (let i = 0; i < n; i++) {
        const sz = ROCK_TIERS[(rnd() * 4) | 0];
        pool.add(sz, rnd() * 500, rnd() * 400, (rnd() - 0.5) * vScale, (rnd() - 0.5) * vScale, ((rnd() * 32) | 0) + 1, 0, false);
      }
      for (let i = 0; i < n; i += 17) pool.packed[i] = -1;
      const ep = buildCpuEpochState(pool, false);
      const wa = [];
      const ja = [];
      for (const dt of [0, 5, 16]) {
        for (const [qx, qy, r] of [[250, 200, 14], [1.2, 399.1, 18], [498.9, 0.4, 24], [123.4, 234.5, 4]]) {
          for (const om of [true, false]) {
            setWasmSimdEnabled(true);
            const w = queryEpochFirstHit(pool, ep, dt, qx, qy, r, om);
            setWasmSimdEnabled(false);
            const j = queryEpochFirstHit(pool, ep, dt, qx, qy, r, om);
            assert.equal(w, j, `queryEpochFirstHit parity n=${n} v=${vScale} dt=${dt} om=${om} q=(${qx},${qy},${r})`);
          }
          setWasmSimdEnabled(true);
          queryEpochAllHits(pool, ep, dt, qx, qy, r, wa);
          const ws = wa.slice().sort((a, b) => a - b);
          setWasmSimdEnabled(false);
          queryEpochAllHits(pool, ep, dt, qx, qy, r, ja);
          const js = ja.slice().sort((a, b) => a - b);
          assert.deepEqual(ws, js, `queryEpochAllHits parity n=${n} v=${vScale} dt=${dt} q=(${qx},${qy},${r})`);
        }
      }
    }

    // 2) Sparse/normal wave 0-px parity before and after shield blast kill/reveal (W400K = 1M rocks)
    {
      const engine = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(0x1234567 + 400000) });
      const sc = createUnboundedScoreController({ engine, storage: null });
      sc.startAtWave(400000);
      for (let t = 0; t < 3; t++) {
        if (t === 2) {
          engine.ship.x = 180;
          engine.ship.y = 200;
          engine.ship.shieldOn = true;
          engine.shlCur = 100;
        }
        engine.stepTick();
        const rockSet = engine.assets.rockSets[engine.rockSetIndex] || engine.assets.rockSets[0];
        const fbWasm = new IndexedFramebuffer(assets.palette);
        const fbJs = new IndexedFramebuffer(assets.palette);
        setWasmSimdEnabled(true);
        fbWasm.clear();
        fbWasm.beginOccludedBatch();
        fbWasm.drawRocksSoAFrontToBack(engine._rockPool, rockSet, engine._epoch);
        setWasmSimdEnabled(false);
        fbJs.clear();
        fbJs.beginOccludedBatch();
        fbJs.drawRocksSoAFrontToBack(engine._rockPool, rockSet, engine._epoch);
        setWasmSimdEnabled(true);
        let diff = 0;
        for (let k = 0; k < fbWasm.indices.length; k++) if (fbWasm.indices[k] !== fbJs.indices[k]) diff++;
        assert.equal(diff, 0, `W400K t=${t} pixel parity`);
      }
    }

    // 3) Phase 1B tileIdleSlabs early-out on dense edge-ring wave (10M rocks >= 3.5M threshold) + kill-reveal
    setWasmSimdEnabled(true);
    const engine = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(0x9e3779b9) });
    const sc = createUnboundedScoreController({ engine, storage: null });
    sc.startAtWave(4000000); // 10,000,015 rocks spawned along screen edges
    engine.stepTick();
    engine.renderPlayfield();
    const rmI = engine._rockPool._wasmScratch.rasterMetaI32;
    assert.ok(rmI[31] < 64, `tileIdleSlabs prunes border tiles at t=0 (remaining=${rmI[31]})`);
    engine.stepTick();
    engine.renderPlayfield();
    assert.ok(rmI[31] < 16, `tileIdleSlabs deactivates unreachable border tiles in dense edge-ring wave (remaining=${rmI[31]})`);
    assert.ok(engine.fb._uncovered > 0, 'dense edge-ring wave keeps empty center uncovered');
    // Kill front rocks near edge (24, 24) via shield; deeper slabs must immediately fill the pixels cleanly
    engine.ship.x = 12;
    engine.ship.y = 36;
    engine.ship.shieldOn = true;
    engine.shlCur = 100;
    engine.stepTick();
    engine.renderPlayfield();
    let coveredInHole = 0;
    for (let y = 16; y < 32; y++) {
      for (let x = 16; x < 32; x++) {
        if (engine.fb.indices[y * 500 + x] !== 0) coveredInHole++;
      }
    }
    assert.ok(coveredInHole >= 200, `deeper rocks fill cleared edge tile without tombstones (covered=${coveredInHole}/256)`);
  } finally {
    setWasmSimdEnabled(prevSimd);
  }
});

test('Wave G2: dense f32 rock pool removes 25.16M cliff (>=100M cap, ~24.1 B/rock) with full WASM/JS parity', async () => {
  const assets = await getAssets();
  const prevSimd = isWasmSimdEnabled();
  const makePrng = (seed = 0x7a2b4c91) => {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  try {
    setWasmSimdEnabled(true);

    // 1) Capacity & footprint checks: < 1M stays f64, >= 1M switches to dense f32 (~24.1 B/rock), >= 100M fits cleanly
    assert.equal(DENSE_F32_THRESHOLD, 1_000_000);
    const maxCap = getMaxDenseRockCap();
    assert.ok(maxCap >= 100_000_000, `max dense f32 rock cap must be >= 100M (got ${maxCap})`);
    assert.ok(
      estimateRockPoolBytes(100_000_000) < 2500 * 1024 * 1024,
      `100M dense f32 layout must be < 2.5 GiB (got ${estimateRockPoolBytes(100_000_000)})`
    );
    const m100 = allocRockPoolMemory(100_000_000);
    assert.ok(m100 && m100.isDenseF32 && m100.epochOffsets.bucketProxy === 0, '100M rocks allocate in dense f32');
    assert.throws(() => allocRockPoolMemory(maxCap + 100_000), RangeError);

    // 2) Dense f32 parity across SIMD step, compaction, active grid scan, Tile32 epoch queries, and front-to-back raster
    {
      const p = new RockPool(1_048_576);
      assert.equal(p.isDenseF32, true, '1M+ pool uses Float32Array SoA');
      assert.ok(p.x instanceof Float32Array && p.y instanceof Float32Array);
      assert.ok(p.vx instanceof Float32Array && p.vy instanceof Float32Array);
      assert.equal(p._wasmEpoch.bucketProxy, null, 'dense f32 omits bucketProxy');

      const rnd = makePrng(0x20261215);
      // Populate 102,403 rocks (odd tail % 4 = 3) with mixed radii, wraps, dead entries, and spawn-band edges
      for (let i = 0; i < 102_403; i++) {
        const sz = [24, 32, 48, 64][i & 3];
        const x = (i < 400 ? -64 + rnd() * 628 : (i % 7 === 0 ? (rnd() < 0.5 ? -0.48 : 499.48) : rnd() * 500));
        const y = (i < 400 ? -64 + rnd() * 528 : (i % 9 === 0 ? (rnd() < 0.5 ? 31.52 : 463.48) : rnd() * 400));
        const vx = i % 37 === 0 ? (rnd() - 0.5) * 26 : (rnd() - 0.5) * 4.5;
        const vy = i % 37 === 0 ? (rnd() - 0.5) * 26 : (rnd() - 0.5) * 4.5;
        const idx = p.add(sz, x, y, vx, vy, (i & 31) + 1, i % 6 === 0 ? 1 : 0, false);
        if (i % 19 === 0) p.setDead(idx, true);
      }

      // Build reference f64 pool with identical f32-quantized coordinates/velocities & dead bits
      const pRef = new RockPool(524_288);
      assert.equal(pRef.isDenseF32, false);
      for (let i = 0; i < p.length; i++) {
        pRef.x[i] = p.x[i];
        pRef.y[i] = p.y[i];
        pRef.vx[i] = p.vx[i];
        pRef.vy[i] = p.vy[i];
        pRef.packed[i] = p.packed[i];
      }
      pRef.length = p.length;
      pRef.deadCount = p.deadCount;
      pRef.hasDead = p.hasDead;
      pRef.maxSize = p.maxSize;

      // 2a) Active grid scan parity (multi-chunk > 16k + ship mask)
      const o = p._wasmOffsets;
      const so = p._wasmScratchOffsets;
      const oRef = pRef._wasmOffsets;
      const soRef = pRef._wasmScratchOffsets;
      const mask = new Uint32Array(32).fill(0xffffffff);
      p._wasmScratch.activeMask.set(mask);
      pRef._wasmScratch.activeMask.set(mask);
      const hitsF32 = [];
      let cur = p.length - 1;
      while (cur >= 0) {
        const nH = p._wasmInst.exports.scanActiveRockGridF32(
          o.packed, o.x, o.y, cur, 0xffffffff, 0xffffffff, so.activeMask, so.gridPairs, 16384, so.visMeta
        );
        for (let k = 0; k < nH; k++) hitsF32.push(p._wasmScratch.gridPairs[k * 2 + 1]);
        cur = p._wasmScratch.visMeta[0];
      }
      const hitsF64 = [];
      cur = pRef.length - 1;
      while (cur >= 0) {
        const nH = pRef._wasmInst.exports.scanActiveRockGrid(
          oRef.packed, oRef.x, oRef.y, cur, 0xffffffff, 0xffffffff, soRef.activeMask, soRef.gridPairs, 16384, soRef.visMeta
        );
        for (let k = 0; k < nH; k++) hitsF64.push(pRef._wasmScratch.gridPairs[k * 2 + 1]);
        cur = pRef._wasmScratch.visMeta[0];
      }
      assert.deepEqual(hitsF32, hitsF64, 'scanActiveRockGridF32 matches f64 across multi-chunk active scan');

      // 2b) stepRocksSimdF32 matches JS step (with f32 rounding) on wraps/dead/tail (x, y, packed bit-for-bit)
      p._wasmInst.exports.stepRocksSimdF32(o.x, o.y, o.vx, o.vy, o.packed, p.length);
      for (let i = 0; i < pRef.length; i++) {
        const pr = pRef.packed[i];
        if (pr < 0) continue;
        const nx = Math.fround(pRef.x[i] + pRef.vx[i]);
        const ny = Math.fround(pRef.y[i] - pRef.vy[i]);
        let ixB = Math.trunc(Math.fround(nx + 128.5));
        const wx = ixB < 128 ? 500 : (ixB >= 628 ? -500 : 0);
        pRef.x[i] = Math.fround(nx + wx);
        ixB += wx;
        const sc = (pr >>> 20) & 3;
        const h = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
        let iyB = Math.trunc(Math.fround(ny + 128.5));
        const top = iyB - (128 + h);
        const wy = top < 0 ? 400 : (top >= 400 ? -400 : 0);
        pRef.y[i] = Math.fround(ny + wy);
        iyB += wy;
        const f = (((pr >>> 22) & 31) + (((pr >>> 27) & 3) - 1)) & 31;
        pRef.packed[i] = (pr & 0xf8300000) | (f << 22) | (ixB << 10) | iyB;
      }
      let stepDiffs = 0;
      for (let i = 0; i < p.length; i++) {
        if (p.x[i] !== pRef.x[i] || p.y[i] !== pRef.y[i] || p.packed[i] !== pRef.packed[i]) stepDiffs++;
      }
      assert.equal(stepDiffs, 0, 'stepRocksSimdF32 matches f32-rounded wrap kinematics bit-for-bit');

      // 2c) compactRocksWasmF32 matches compactRocksWasm
      const w32 = p.compact();
      const w64 = pRef.compact();
      assert.equal(w32, w64, 'compactRocksWasmF32 survivor count parity');
      for (let i = 0; i < w32; i++) {
        assert.equal(p.x[i], pRef.x[i]);
        assert.equal(p.y[i], pRef.y[i]);
        assert.equal(p.packed[i], pRef.packed[i]);
      }

      // 2d) Tile32 epoch build, queries (normal + outermostFirst), hot materialization, and pixel-exact raster across dt=0..16
      const ep = buildCpuEpochState(p, false);
      assert.equal(ep.useWasmTile32, true);
      assert.equal(ep.bucketProxy, null, 'dense f32 epoch has null bucketProxy');
      const epRef = buildCpuEpochState(pRef, false);
      assert.ok(epRef.bucketProxy, 'f64 reference epoch retains bucketProxy');

      const rockSet = assets.rockSets[0];
      const fb32 = new IndexedFramebuffer(assets.palette);
      const fb64 = new IndexedFramebuffer(assets.palette);
      for (let dt = 0; dt <= 12; dt += 4) {
        ep.dt = dt;
        epRef.dt = dt;
        // Mark a few rocks hot mid-epoch
        if (dt === 4) {
          markEpochRockHot(ep, 7, p);
          markEpochRockHot(epRef, 7, pRef);
          markEpochRockHot(ep, 50_001, p);
          markEpochRockHot(epRef, 50_001, pRef);
        }
        // First-hit normal & outermostFirst + All-hits parity
        for (const [qx, qy, qr, outer] of [[250, 200, 12, false], [4, 200, 10, true], [496, 395, 14, true]]) {
          const r32 = queryEpochFirstHit(p, ep, dt, qx, qy, qr, outer);
          const r64 = queryEpochFirstHit(pRef, epRef, dt, qx, qy, qr, outer);
          assert.equal(r32, r64, `dense f32 queryEpochFirstHit parity dt=${dt} q=(${qx},${qy}) outer=${outer}`);
          const a32 = [];
          queryEpochAllHits(p, ep, dt, qx, qy, qr, a32);
          a32.sort((a, b) => a - b);
          const a64 = [];
          queryEpochAllHits(pRef, epRef, dt, qx, qy, qr, a64);
          a64.sort((a, b) => a - b);
          assert.deepEqual(a32, a64, `dense f32 queryEpochAllHits parity dt=${dt} q=(${qx},${qy})`);
        }
        // Pixel-exact framebuffer parity (Tile32 SIMD gather vs JS reference)
        setWasmSimdEnabled(true);
        fb32.clear();
        fb32.beginOccludedBatch();
        fb32.drawRocksSoAFrontToBack(p, rockSet, ep);
        setWasmSimdEnabled(false);
        fb64.clear();
        fb64.beginOccludedBatch();
        fb64.drawRocksSoAFrontToBack(p, rockSet, ep);
        setWasmSimdEnabled(true);
        let pxDiff = 0;
        for (let k = 0; k < fb32.indices.length; k++) if (fb32.indices[k] !== fb64.indices[k]) pxDiff++;
        assert.equal(pxDiff, 0, `dense f32 raster parity dt=${dt} (${pxDiff} px diff)`);
      }

      // 3) Mid-epoch _reallocate crossing DENSE_F32_THRESHOLD (900K f64 -> 1.35M f32) preserves epoch queries & raster
      const pCross = new RockPool(900_000);
      assert.equal(pCross.isDenseF32, false);
      for (let i = 0; i < 4096; i++) {
        pCross.add(48, 100 + (i % 300), 100 + ((i * 7) % 250), 0.5, -0.25, 1, 0, false);
      }
      const epCross = buildCpuEpochState(pCross, false);
      epCross.dt = 3;
      const beforeFirst = queryEpochFirstHit(pCross, epCross, 3, 150, 150, 12, true);
      pCross._ensureCapacity(900_001);
      assert.equal(pCross.isDenseF32, true, 'crossing 1M threshold switches pool to dense f32');
      assert.equal(pCross._wasmEpoch.bucketProxy, null, 'crossed pool drops bucketProxy');
      const afterFirst = queryEpochFirstHit(pCross, epCross, 3, 150, 150, 12, true);
      assert.equal(afterFirst, beforeFirst, 'mid-epoch f64->f32 reallocation preserves queryEpochFirstHit');

      // 4) Dense wave _initWave +15% split headroom prevents mid-frame reallocation on EASY tick-1 splits & high-speed hotList parity
      const engHeadroom = new YaacEngine(assets, { instantTransitions: true, rng: makePrng(0x11223344) });
      const easy = createEasyController({ engine: engHeadroom, storage: null });
      easy.toggle();
      const scH = createUnboundedScoreController({ engine: engHeadroom, storage: null });
      scH.startAtWave(400_000); // 1,000,015 rocks -> pre-reserves ~1.15M in dense f32
      assert.equal(engHeadroom._rockPool.isDenseF32, true);
      assert.ok(engHeadroom._rockPool.capacity >= 1_146_880, `expected +15% split headroom (got ${engHeadroom._rockPool.capacity})`);
      const memBefore = engHeadroom._rockPool._wasmMemory;
      // Place ship near edge to force Destructo Shield splits on tick 1
      engHeadroom.ship.x = 12;
      engHeadroom.ship.y = 36;
      engHeadroom.stepTick();
      assert.equal(engHeadroom._rockPool._wasmMemory, memBefore, 'EASY tick-1 splits must not trigger RockPool reallocation');
      // High-speed rock (|vx| > 8) routed through hotList in dense f32 epoch
      const fastIdx = 10;
      const pH = engHeadroom._rockPool;
      pH.setAt(fastIdx, { size: 32, x: 240, y: 200, vx: 12.5, vy: -9.25, frame: 1, spin: 0, dead: false });
      markEpochRockHot(engHeadroom._epoch, fastIdx, pH);
      const fastHit = queryEpochFirstHit(pH, engHeadroom._epoch, engHeadroom._epoch.dt, 240 + 16, 200 - 16, 8, false);
      assert.equal(fastHit, fastIdx, 'high-speed hotList rock hit matches in dense f32 epoch');
    }
  } finally {
    setWasmSimdEnabled(prevSimd);
  }
});

test('Wave G3: WASM edge-rock spawn parity, wide dense CPU epoch horizon parity, /8 compaction, and instant GPU wave jump', async () => {
  const assets = await getAssets();
  const prevSimd = isWasmSimdEnabled();
  const { RockPool, packRockMeta, unpackRockFrame, unpackRockIx, unpackRockIy, unpackRockSize } = await import('../src/rocks.js');
  const { buildCpuEpochState, computeEpochInterval, queryEpochAllHits, queryEpochFirstHit } = await import('../src/spatial_ballistics.js');
  const { IndexedFramebuffer } = await import('../src/assets.js');
  const { GameState } = await import('../src/constants.js');
  const { createEasyController, EASY_DEFAULT_SETTINGS } = await import('../mods/easy-button.js');
  const { createUnboundedScoreController } = await import('../mods/unbounded-score.js');

  try {
    // 1) spawnEdgeRocksBatch WASM vs JS bit-for-bit parity (f64 20k + dense f32 1M, normal & fast+baby)
    for (const [count, fast, baby] of [[20_000, false, false], [20_000, true, true], [1_000_000, true, false]]) {
      setWasmSimdEnabled(true);
      const pWasm = new RockPool(count);
      await pWasm._wasmPromise;
      const pJs = new RockPool(count);
      await pJs._wasmPromise;
      pWasm.spawnEdgeRocksBatch(count, 0x13572468, fast, baby);

      setWasmSimdEnabled(false);
      pJs.spawnEdgeRocksBatch(count, 0x13572468, fast, baby);
      setWasmSimdEnabled(true);

      assert.equal(pWasm.length, count);
      assert.equal(pJs.length, count);
      for (const i of [0, 1, 7, 123, 9999, count - 1]) {
        assert.equal(pWasm.x[i], pJs.x[i], `spawn x[${i}] parity (N=${count})`);
        assert.equal(pWasm.y[i], pJs.y[i], `spawn y[${i}] parity (N=${count})`);
        assert.equal(pWasm.vx[i], pJs.vx[i], `spawn vx[${i}] parity (N=${count})`);
        assert.equal(pWasm.vy[i], pJs.vy[i], `spawn vy[${i}] parity (N=${count})`);
        assert.equal(pWasm.packed[i], pJs.packed[i], `spawn packed[${i}] parity (N=${count})`);
        const sz = unpackRockSize(pWasm.packed[i]);
        assert.equal(sz, baby ? 24 : 64);
        const ix = unpackRockIx(pWasm.packed[i]);
        const iy = unpackRockIy(pWasm.packed[i]);
        assert.equal(ix, Math.round(pWasm.x[i]));
        assert.equal(iy, Math.round(pWasm.y[i]));
        const frame = unpackRockFrame(pWasm.packed[i]);
        assert.ok(frame >= 1 && frame <= 32);
        const spCode = (pWasm.packed[i] >>> 27) & 3;
        const spin = spCode === 0 ? -1 : (spCode === 1 ? 0 : 1);
        assert.equal(pWasm.packed[i], packRockMeta(sz, ix, iy, frame, spin, false));
      }
    }

    // 1b) Wave modifiers (%3/%4/%5/%11) & edge-spawn distribution on dense wave (Wave 33,000 = 82,515 rocks)
    {
      setWasmSimdEnabled(true);
      const eMod = new YaacEngine(assets, { instantTransitions: true });
      eMod.startNewGame();
      eMod.wave = 33_000;
      eMod._initWave(33_000);
      assert.equal(eMod.fastRocks, true);
      assert.equal(eMod.babyRocks, true);
      assert.equal(eMod.justMiners, true);
      assert.equal(eMod.bonusORama, true);
      assert.equal(eMod._rockPool.length, 82_515);
      let leftCount = 0;
      let topCount = 0;
      const pMod = eMod._rockPool;
      for (let i = 0; i < 2000; i++) {
        const x = pMod.x[i];
        const y = pMod.y[i];
        const vx = pMod.vx[i];
        const vy = pMod.vy[i];
        assert.ok(vx >= -5.0 && vx <= 5.0, `fastRocks vx in [-5, 5] (got ${vx})`);
        assert.ok(vy >= -5.0 && vy <= 5.0, `fastRocks vy in [-5, 5] (got ${vy})`);
        assert.equal(unpackRockSize(pMod.packed[i]), 24, 'babyRocks size=24');
        if (x >= -32.01 && x <= 32.01 && y >= 0 && y < 400) leftCount++;
        else if (x >= 0 && x < 500 && y >= -32.01 && y <= 32.01) topCount++;
        else assert.fail(`rock[${i}] outside edge strip: (${x}, ${y})`);
      }
      assert.ok(leftCount > 800 && topCount > 800, `balanced left/top edge distribution (${leftCount}/${topCount})`);
    }

    // 2) Wide dense CPU epoch horizon (n >= 100k): 48..64 normal / 24..32 fast with 0-px + collision parity
    setWasmSimdEnabled(true);
    for (const [fastRocks, minExp, maxExp] of [[false, 48, 64], [true, 24, 32]]) {
      const n = 100_000;
      const pool = new RockPool(n);
      await pool._wasmPromise;
      pool.spawnEdgeRocksBatch(n, fastRocks ? 0x22334455 : 0x66778899, fastRocks, false);
      const ep = buildCpuEpochState(pool, fastRocks, null);
      assert.equal(ep.active, true);
      assert.ok(ep.horizon >= minExp && ep.horizon <= maxExp, `wide horizon ${ep.horizon} must be in [${minExp},${maxExp}]`);
      assert.ok(ep.horizon * ep.actualMaxSpeed <= 220, `displacement ${ep.horizon * ep.actualMaxSpeed} must stay <= 220`);
      assert.equal(ep.horizon, computeEpochInterval(fastRocks, ep.actualMaxSpeed));

      const dt = ep.horizon;
      ep.dt = dt;
      // Collision parity across screen interior and edge wrap seams at dt = ep.horizon
      const bruteFirst = (qx, qy, qr, outer) => {
        const start = outer ? pool.length - 1 : 0;
        const end = outer ? -1 : pool.length;
        const step = outer ? -1 : 1;
        for (let j = start; j !== end; j += step) {
          const p = pool.packed[j];
          if (p < 0) continue;
          const sz = 64;
          const x = pool.x[j] + pool.vx[j] * dt;
          const wx = x - Math.floor((x + 0.5) / 500) * 500;
          const y = pool.y[j] - pool.vy[j] * dt;
          const wy = y - Math.floor((y - sz + 0.5) / 400) * 400;
          const dx = qx - (wx + 32);
          const dy = qy - (wy - 32);
          const r = qr + 28;
          if (dx * dx + dy * dy < r * r) return j;
        }
        return -1;
      };
      const bruteAll = (qx, qy, qr) => {
        const out = [];
        for (let j = 0; j < pool.length; j++) {
          const p = pool.packed[j];
          if (p < 0) continue;
          const sz = 64;
          const x = pool.x[j] + pool.vx[j] * dt;
          const wx = x - Math.floor((x + 0.5) / 500) * 500;
          const y = pool.y[j] - pool.vy[j] * dt;
          const wy = y - Math.floor((y - sz + 0.5) / 400) * 400;
          const dx = qx - (wx + 32);
          const dy = qy - (wy - 32);
          const r = qr + 28;
          if (dx * dx + dy * dy < r * r) out.push(j);
        }
        return out;
      };
      for (const [qx, qy, qr] of [[12, 18, 12], [492, 390, 12], [250, 200, 14], [488, 12, 10]]) {
        assert.equal(queryEpochFirstHit(pool, ep, dt, qx, qy, qr, false), bruteFirst(qx, qy, qr, false));
        assert.equal(queryEpochFirstHit(pool, ep, dt, qx, qy, qr, true), bruteFirst(qx, qy, qr, true));
        const gotAll = queryEpochAllHits(pool, ep, dt, qx, qy, qr, []).slice().sort((a, b) => a - b);
        const expAll = bruteAll(qx, qy, qr);
        assert.deepEqual(gotAll, expAll);
      }

      // Render parity at dt = ep.horizon
      const fbEpoch = new IndexedFramebuffer(assets.palette);
      fbEpoch.clear();
      fbEpoch.beginOccludedBatch();
      fbEpoch.drawRocksSoAFrontToBack(pool, assets.rockSets[0], ep);
      setWasmSimdEnabled(false);
      const fbJs = new IndexedFramebuffer(assets.palette);
      fbJs.clear();
      fbJs.beginOccludedBatch();
      fbJs.drawRocksSoAFrontToBack(pool, assets.rockSets[0], ep);
      setWasmSimdEnabled(true);
      assert.equal(Buffer.compare(Buffer.from(fbEpoch.indices), Buffer.from(fbJs.indices)), 0);
    }

    // 3) Dense wave compaction uses shouldCompactRocks (/8 for >= 100k, not /16)
    {
      const eComp = new YaacEngine(assets, { instantTransitions: true });
      eComp.startNewGame();
      eComp.wave = 40_000;
      eComp._initWave(40_000); // 100,015 rocks
      eComp._epoch = null;
      const len = eComp._rockPool.length;
      const sixPercent = len >>> 4; // 6.25%: below 1/8 threshold
      for (let i = 0; i < sixPercent; i++) eComp._rockPool.setDead(i, true);
      eComp._updateRocks();
      assert.equal(eComp._rockPool.length, len, '6.25% dead must not compact at N >= 100k');
      eComp._materializeEpoch();
      const eighth = len >>> 3;
      for (let i = sixPercent; i < eighth; i++) eComp._rockPool.setDead(i, true);
      eComp._updateRocks();
      assert.equal(eComp._rockPool.length, len - eighth, '12.5% dead must compact via shouldCompactRocks');
    }

    // 4) Instant-transition startAtWave activates GPU spawnWave directly from TITLE and post-jump engage
    {
      const mockGpu = makeMockGpuEngine();
      const eGpu = new YaacEngine(assets, { instantTransitions: true });
      const easy = createEasyController({
        engine: eGpu,
        gpuEngine: mockGpu,
        settings: { ...EASY_DEFAULT_SETTINGS, gpuWgsl: true },
        storage: null,
      });
      const sc = createUnboundedScoreController({ engine: eGpu, storage: null });
      eGpu.stepTick();
      assert.equal(eGpu.state, GameState.TITLE);
      easy.engage();
      assert.equal(easy.isGpuActive(), false);
      sc.startAtWave(500_000);
      assert.equal(eGpu.state, GameState.PLAYING);
      assert.equal(easy.isGpuActive(), true, 'instant startAtWave with EASY+GPU on TITLE must activate GPU mode immediately');
      assert.equal(eGpu.rocks.length, 0);
      assert.equal(mockGpu.spawnCalls.length, 1);
      assert.equal(mockGpu.spawnCalls[0].wave, 500_000);
      sc.destroy();
      easy.destroy();

      // Jump to Wave 500k on CPU first (gpuWgsl=false), then enable GPU & engage EASY -> spawns on GPU instead of uploadFromRocks
      const mockGpu2 = makeMockGpuEngine();
      const eCpuFirst = new YaacEngine(assets, { instantTransitions: true });
      const easy2 = createEasyController({
        engine: eCpuFirst,
        gpuEngine: mockGpu2,
        settings: { ...EASY_DEFAULT_SETTINGS, gpuWgsl: false },
        storage: null,
      });
      const sc2 = createUnboundedScoreController({ engine: eCpuFirst, storage: null });
      sc2.startAtWave(500_000);
      assert.equal(eCpuFirst.rocks.length, 1_250_015);
      easy2.setSettings({ ...easy2.getSettings(), gpuWgsl: true });
      easy2.engage();
      assert.equal(easy2.isGpuActive(), true);
      assert.equal(mockGpu2.uploadCalls.length, 0, 'fresh CPU startAtWave jump must spawnWave on GPU without uploadFromRocks');
      assert.equal(mockGpu2.spawnCalls.length, 1);
      assert.equal(mockGpu2.spawnCalls[0].wave, 500_000);
      assert.equal(eCpuFirst.rocks.length, 0);
      sc2.destroy();
      easy2.destroy();
    }
  } finally {
    setWasmSimdEnabled(prevSimd);
  }
});

test('Wave G4: >256 MiB desktop cap (1536 MiB / ~201M rocks), mobile 96 MiB cap, OOM fallback & readBackRocks guard', async () => {
  const assets = await getAssets();
  assert.equal(DESKTOP_MAX_BIND_BYTES, 1536 * 1024 * 1024);
  assert.equal(MOBILE_MAX_BIND_BYTES, 96 * 1024 * 1024);

  const prevBuf = globalThis.GPUBufferUsage;
  const prevTex = globalThis.GPUTextureUsage;
  const prevShd = globalThis.GPUShaderStage;
  const prevMap = globalThis.GPUMapMode;
  globalThis.GPUBufferUsage = { UNIFORM: 1, STORAGE: 2, COPY_SRC: 4, COPY_DST: 8, INDIRECT: 16, MAP_READ: 32 };
  globalThis.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode = { READ: 1 };

  try {
    let failLargeAlloc = false;
    let mapReadCreates = 0;
    const requestedLimitsLog = [];
    const mockDevice = {
      limits: {
        maxStorageBufferBindingSize: 512 * 1024 * 1024,
        maxBufferSize: 512 * 1024 * 1024,
      },
      lost: new Promise(() => {}),
      queue: {
        writeTexture() {},
        writeBuffer() {},
        submit() {},
      },
      createCommandEncoder() {
        return {
          clearBuffer() {},
          copyBufferToBuffer() {},
          finish() { return {}; },
        };
      },
      createTexture() { return { createView() { return {}; }, destroy() {} }; },
      createSampler() { return {}; },
      createBuffer(desc) {
        if ((desc.usage & globalThis.GPUBufferUsage.MAP_READ) !== 0) {
          mapReadCreates++;
        }
        if (failLargeAlloc && desc.size > 1024 * 1024) {
          throw new Error('Out of GPU memory');
        }
        return {
          size: desc.size,
          async mapAsync() {},
          getMappedRange() {
            const buf = new ArrayBuffer(64);
            const u32 = new Uint32Array(buf);
            u32[13] = 300_000;
            return buf;
          },
          unmap() {},
          destroy() {},
        };
      },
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
    const ge = new WebGPUEasyEngine({ canvas: mockCanvas, assets, isMobile: false });
    const ok = await ge.init({
      supported: true,
      isMobile: false,
      maxStorageBufferBindingSize: 512 * 1024 * 1024,
      maxBufferSize: 512 * 1024 * 1024,
      adapter: {
        requestDevice: async (desc) => {
          requestedLimitsLog.push(desc?.requiredLimits || null);
          return mockDevice;
        },
      },
    });
    assert.equal(ok, true);
    assert.deepEqual(requestedLimitsLog[0], {
      maxStorageBufferBindingSize: 512 * 1024 * 1024,
      maxBufferSize: 512 * 1024 * 1024,
    });
    assert.equal(ge.maxRockCapacity, Math.floor((512 * 1024 * 1024) / ROCK_STRIDE_BYTES), '512 MiB adapter yields 67.1M rocks on desktop');

    // readBackRocks guard: returns null immediately when alive > 250k without allocating MAP_READ staging buffer
    ge.lastKnownRocksAlive = 300_000;
    ge.scheduler.ticksSinceSync = 0;
    ge._syncInFlightPromises.clear();
    mapReadCreates = 0;
    const rb = await ge.readBackRocks(250_000);
    assert.equal(rb, null);
    assert.equal(mapReadCreates, 0, 'readBackRocks >250k guard must not create MAP_READ buffer');

    // OOM on buffer growth steps down maxRockCapacity, fires onOutOfMemory, and falls back cleanly to CPU
    let oomPayload = null;
    ge.onOutOfMemory = (info) => { oomPayload = info; };
    failLargeAlloc = true;
    const spawned = ge.spawnWave(10_000_000); // 25M rocks -> 200 MiB > 1 MB fail threshold
    assert.equal(spawned, false);
    assert.ok(oomPayload && oomPayload.neededRocks >= 25_000_000);
    assert.ok(ge.maxRockCapacity < Math.floor((512 * 1024 * 1024) / ROCK_STRIDE_BYTES), 'OOM steps down maxRockCapacity');

    ge.destroy();
  } finally {
    if (prevBuf === undefined) delete globalThis.GPUBufferUsage; else globalThis.GPUBufferUsage = prevBuf;
    if (prevTex === undefined) delete globalThis.GPUTextureUsage; else globalThis.GPUTextureUsage = prevTex;
    if (prevShd === undefined) delete globalThis.GPUShaderStage; else globalThis.GPUShaderStage = prevShd;
    if (prevMap === undefined) delete globalThis.GPUMapMode; else globalThis.GPUMapMode = prevMap;
  }
});

test('Wave G4: Hardware auto-probe default skips SwiftShader, auto-enables HW GPU, and honors explicit opt-out', async () => {
  const assets = await getAssets();

  // 1) probeWebGPUAvailability: software adapter rejected unless allowFallback: true
  const swNav = {
    gpu: {
      requestAdapter: async () => ({
        isFallbackAdapter: true,
        info: { vendor: 'Google', architecture: 'SwiftShader', description: 'SwiftShader Device (Subzero)' },
        limits: { maxStorageBuffersInVertexStage: 8, maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
      }),
    },
  };
  const swDefault = await probeWebGPUAvailability(swNav);
  assert.equal(swDefault.supported, false);
  assert.equal(swDefault.isFallback, true);
  const swForced = await probeWebGPUAvailability(swNav, { allowFallback: true });
  assert.equal(swForced.supported, true);
  assert.equal(swForced.isFallback, true);

  // 2) Hardware adapter detected as supported & !isFallback
  const hwNav = {
    gpu: {
      requestAdapter: async () => ({
        isFallbackAdapter: false,
        info: { vendor: 'NVIDIA', architecture: 'Ada', description: 'NVIDIA RTX 4090' },
        limits: { maxStorageBuffersInVertexStage: 8, maxStorageBufferBindingSize: 1024 * 1024 * 1024, maxBufferSize: 2048 * 1024 * 1024 },
      }),
    },
  };
  const hwProbe = await probeWebGPUAvailability(hwNav);
  assert.equal(hwProbe.supported, true);
  assert.equal(hwProbe.isFallback, false);
  assert.equal(hwProbe.maxStorageBufferBindingSize, 1024 * 1024 * 1024);

  // 3) Explicit opt-out & ?gpu=1 query flag helpers + controller autoEnableGpuWgsl
  const mem = new Map();
  const storage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => mem.set(k, String(v)),
  };
  assert.equal(hasExplicitGpuOptOut(storage), false);
  assert.equal(hasForceGpuQueryFlag({ location: { search: '?gpu=1' } }), true);
  assert.equal(hasForceGpuQueryFlag({ location: { search: '?wgsl=1' } }), true);
  assert.equal(hasForceGpuQueryFlag({ location: { search: '?touch=1' } }), false);

  const engine = new YaacEngine(assets, { instantTransitions: true });
  const { ui } = makeFakeDom();
  const mockGpu = makeMockGpuEngine();
  engine.startNewGame();
  const ctrl = createEasyController({ engine, ui, storage, gpuEngine: mockGpu });
  assert.equal(ctrl.hasUserGpuOptOut(), false);
  assert.equal(ctrl.autoEnableGpuWgsl(), true, 'HW auto-enable sets gpuWgsl=true when no explicit opt-out');
  assert.equal(ctrl.getSettings().gpuWgsl, true);

  // Engaging now enters GPU automatically; explicit setSettings({ gpuWgsl: false }) records opt-out
  assert.equal(ctrl.engage(), true);
  assert.equal(ctrl.isGpuActive(), true);
  ctrl.setSettings({ ...ctrl.getSettings(), gpuWgsl: false });
  assert.equal(ctrl.hasUserGpuOptOut(), true);
  assert.equal(hasExplicitGpuOptOut(storage), true);
  assert.equal(ctrl.autoEnableGpuWgsl(), false, 'explicit user opt-out blocks autoEnableGpuWgsl');
  ctrl.destroy();

  // New controller with persisted explicit gpuWgsl: false preserves opt-out
  const ctrl2 = createEasyController({ engine, ui, storage, gpuEngine: mockGpu });
  assert.equal(ctrl2.hasUserGpuOptOut(), true);
  assert.equal(ctrl2.autoEnableGpuWgsl(), false);
  ctrl2.destroy();
});

test('Wave G4: Non-EASY WebGPU mode (uniforms, ship_hit decoding, wave > 500 routing, disengage retention & ship death)', async () => {
  const assets = await getAssets();

  // 1) Shader & counter contract checks
  assert.ok(STEP_EASY_WGSL.includes('wg_ship_hit'), 'STEP_EASY_WGSL must track wg_ship_hit');
  assert.ok(STEP_EASY_WGSL.includes('counters.ship_hit'), 'STEP_EASY_WGSL must emit counters.ship_hit');
  assert.ok(STEP_EASY_WGSL.includes('active_cell_mask[6].y'), 'STEP_EASY_WGSL must read ship_vulnerable in active_cell_mask[6].y');

  const cBuf = new Uint32Array(COUNTERS_U32);
  cBuf[10] = 1; // ship_hit at word 10
  cBuf[13] = 42; // tailCount
  const folded = foldCounterBlock(cBuf);
  assert.equal(folded.shipHit, true);
  assert.equal(folded.shipHitCount, 1);
  assert.equal(folded.rocksAlive, 42);

  // 2) WebGPUEasyEngine packs ship_vulnerable ONLY when nonEasyMode && alive && !shieldOn && tick > respawnEndTick
  const ge = new WebGPUEasyEngine({ canvas: null, assets, isMobile: false });
  ge.maxRenderRocks = 4096;
  ge.rockCapacity = 100;
  ge.device = { queue: { writeBuffer() {} } };
  const baseEng = {
    ship: { x: 250, y: 200, vx: 0, vy: 0, dir: 1, alive: true, shieldOn: false },
    bullets: [],
    tick: 100,
    respawnEndTick: 50,
    shipDead: false,
    destructoShield: false,
    repulsorShield: false,
    config: { drawShrapnel: false, drawFireball: false },
  };
  ge.setNonEasyMode(false);
  ge.packSubStep(0, baseEng);
  assert.equal(ge._stepBatchU32[STEP_SHIP_VULN_U32_OFFSET], 0, 'EASY mode keeps ship_vulnerable=0');

  ge.setNonEasyMode(true);
  ge.packSubStep(0, baseEng);
  assert.equal(ge._stepBatchU32[STEP_SHIP_VULN_U32_OFFSET], 1, 'Non-EASY mode sets ship_vulnerable=1');

  ge.packSubStep(0, { ...baseEng, tick: 40, respawnEndTick: 50 });
  assert.equal(ge._stepBatchU32[STEP_SHIP_VULN_U32_OFFSET], 0, 'respawn blink frames keep ship_vulnerable=0');

  ge.packSubStep(0, { ...baseEng, ship: { ...baseEng.ship, shieldOn: true } });
  assert.equal(ge._stepBatchU32[STEP_SHIP_VULN_U32_OFFSET], 0, 'active shield keeps ship_vulnerable=0');

  // 3) Full lifecycle in Non-EASY WebGPU mode (> wave 500) + engage/disengage + shipHit death -> respawn
  const engine = new YaacEngine(assets, { instantTransitions: true });
  const { ui } = makeFakeDom();
  const audioCalls = [];
  const audio = { applyConfig: (cfg) => audioCalls.push({ sound: Boolean(cfg.sound), music: Boolean(cfg.music) }) };
  const mockGpu = makeMockGpuEngine();
  const easyCtrl = createEasyController({
    engine,
    ui,
    audio,
    storage: null,
    gpuEngine: mockGpu,
    settings: { ...EASY_DEFAULT_SETTINGS, gpuWgsl: true },
  });
  const scoreCtrl = createUnboundedScoreController({ engine, ui, storage: null });

  // Wave <= 500 in Non-EASY mode stays on CPU
  scoreCtrl.startAtWave(100);
  assert.equal(engine.wave, 100);
  assert.equal(easyCtrl.isGpuActive(), false, 'Non-EASY Wave <= 500 stays on CPU');
  assert.equal(engine.rocks.length, computeWaveRockCount(100));

  // Wave > 500 in Non-EASY mode with gpuWgsl=true activates GPU without EASY engagement!
  scoreCtrl.startAtWave(NON_EASY_GPU_MIN_WAVE + 500);
  assert.equal(engine.wave, 1000);
  assert.equal(easyCtrl.isActive(), false);
  assert.equal(easyCtrl.isGpuActive(), true, 'Non-EASY Wave > 500 runs on WebGPU');
  assert.equal(mockGpu.nonEasyMode, true);
  assert.equal(engine.rocks.length, 0, 'Non-EASY Wave 1000 skips CPU rock allocation');
  const prevAudioLen = audioCalls.length;

  // Engage EASY on Wave 1000 then disengage -> stays on Non-EASY WebGPU and restores audio!
  assert.equal(easyCtrl.engage(), true);
  assert.equal(mockGpu.nonEasyMode, false);
  assert.equal(easyCtrl.disengage(), true);
  assert.equal(easyCtrl.isActive(), false);
  assert.equal(easyCtrl.isGpuActive(), true, 'disengage on Wave > 500 preserves Non-EASY WebGPU');
  assert.equal(mockGpu.nonEasyMode, true);
  assert.ok(audioCalls.length > prevAudioLen);

  // GPU shipHit while vulnerable kills ship and triggers RESPAWN on next tick!
  engine.tick = 100;
  engine.respawnEndTick = 0;
  const startShips = engine.ships;
  mockGpu.emitFakeSync({ shipHit: true, rocksAlive: 500 });
  assert.equal(engine.ship.hp, 0, 'GPU shipHit zeroes ship.hp in Non-EASY mode');
  engine.stepTicks(1);
  assert.equal(engine.shipDead, true, 'ship.hp <= 0 triggers ship explosion');
  engine.stepTicks(12);
  assert.equal(engine.ships, startShips - 1, 'Non-EASY ship death decrements life count after fireball animation');
  assert.equal(engine.state, GameState.RESPAWN, 'ship death enters RESPAWN cleanly');
  engine.stepTicks(1);
  assert.equal(engine.state, GameState.PLAYING, 'RESPAWN returns to PLAYING');
  assert.equal(engine.ship.alive, true);
  assert.equal(easyCtrl.isGpuActive(), true, 'GPU mode stays active across RESPAWN');

  scoreCtrl.destroy();
  easyCtrl.destroy();
});

test('Wave G5: time-sliced double-buffered buildEpoch parity across mid-build kills/splits, wave-jump/compaction aborts, 3.8 GiB guard & dense HUD throttle', async () => {
  const assets = await getAssets();
  const prevSimd = isWasmSimdEnabled();
  setWasmSimdEnabled(true);

  try {
    // 1) Exact pixel & query parity vs synchronous buildEpoch + mid-build kills/splits/repulsor hits (0 ghost hits / 0 missed hits)
    {
      const makeSeededRng = (seed) => {
        let s = seed >>> 0;
        return () => {
          s = (Math.imul(1664525, s) + 1013904223) >>> 0;
          return s / 4294967296;
        };
      };
      const eInc = new YaacEngine(assets, { instantTransitions: true, rng: makeSeededRng(0x5767a11) });
      const eSync = new YaacEngine(assets, { instantTransitions: true, rng: makeSeededRng(0x5767a11) });
      const scInc = createUnboundedScoreController({ engine: eInc, storage: null });
      const scSync = createUnboundedScoreController({ engine: eSync, storage: null });
      // Keep ship shielded (repulsor, non-destructo) & fire periodically so /8 compaction doesn't reset dt before horizon
      for (const eng of [eInc, eSync]) {
        eng.invulnerable = true;
      }

      // Wave 100,000 -> 250,015 rocks (>= DOUBLE_BUFFER_EPOCH_THRESHOLD)
      scInc.startAtWave(100_000);
      scSync.startAtWave(100_000);
      eSync._rockPool._incDisabled = true;

      for (const eng of [eInc, eSync]) {
        eng.repulsorShield = true;
        eng.destructoShield = false;
        eng.mainGuns = 3;
      }

      eInc.stepTick();
      eSync.stepTick();

      assert.ok(eInc._rockPool.length >= DOUBLE_BUFFER_EPOCH_THRESHOLD);
      assert.ok(eInc._rockPool._wasmEpochBack !== null, '250k+ pool allocates back epoch buffer');
      const horizon = eInc._epoch.horizon;
      assert.ok(horizon >= 48, `dense wave horizon=${horizon} >= 48`);

      let sawPass1 = false;
      let sawPass2 = false;
      let sawReady = false;
      let flipOccurred = false;

      // Step across dt = 1..horizon+10 with firing + movement + targeted mid-build kills & repulsor deflections
      for (let t = 0; t < horizon + 10; t++) {
        const fire = (t === 8 || t === horizon - 6 || t === horizon - 2 || t === horizon + 2);
        const shield = (t >= horizon - 4 && t <= horizon - 2);
        const thrust = (t % 3) === 0;
        const spinCW = (t % 5) === 0;
        for (const eng of [eInc, eSync]) {
          eng.setAction('fire', fire);
          eng.setAction('shield', shield);
          eng.setAction('thrust', thrust);
          eng.setAction('spinCW', spinCW);
        }

        // Explicitly kill rocks in both early (idx 7) and late (idx length - 500) segments during Pass 1 & Pass 2!
        if (eInc._epoch._inc.phase === 'pass1' && !sawPass1) {
          sawPass1 = true;
          for (const eng of [eInc, eSync]) {
            const p = eng._rockPool;
            eng._materializeDeadEpochRockPos(p, eng._epoch, 7);
            eng._destroyRocksBatch([7, p.length - 500], true);
          }
        }
        if (eInc._epoch._inc.phase === 'pass2' && !sawPass2) {
          sawPass2 = true;
          for (const eng of [eInc, eSync]) {
            const p = eng._rockPool;
            const rMid = Math.floor(p.length * 0.45);
            // Kill one rock and Repulsor-hit another inside already-scanned Pass 1 region!
            eng._materializeDeadEpochRockPos(p, eng._epoch, 19);
            eng._destroyRocksBatch([19, rMid], true);
            const repIdx = 29;
            materializeSingleEpochRock(p, eng._epoch, repIdx, true);
            p.vx[repIdx] = 6.25;
            p.vy[repIdx] = -4.5;
          }
        }

        const prevDt = eInc._epoch.dt;
        eInc.stepTick();
        eSync.stepTick();

        if (eInc._epoch._inc.ready) sawReady = true;
        if (prevDt === horizon && eInc._epoch.dt === 1) {
          flipOccurred = true;
          assert.equal(eInc._epoch.active, true, 'atomic flip keeps epoch active across boundary');
          assert.equal(eInc._epoch._inc.active, false, 'atomic flip resets incremental state');
        }

        assert.equal(eInc.score, eSync.score, `tick ${t} score parity`);
        assert.equal(eInc._rockPool.aliveCount, eSync._rockPool.aliveCount, `tick ${t} aliveCount parity`);
        assert.equal(eInc._rockPool.length, eSync._rockPool.length, `tick ${t} pool length parity`);

        // Verify exact framebuffer & query parity right around and after atomic flip!
        if (t >= horizon - 2 && t <= horizon + 5) {
          eInc.renderPlayfield();
          eSync.renderPlayfield();
          assert.equal(
            Buffer.compare(Buffer.from(eInc.fb.indices), Buffer.from(eSync.fb.indices)),
            0,
            `tick ${t} exact 0-byte framebuffer parity`
          );

          const probes = [
            [250, 200, 16, false],
            [250, 200, 16, true],
            [12, 12, 24, false],
            [495, 395, 24, true],
            [128, 300, 32, false],
            [370, 90, 20, true],
          ];
          const hitsA = [];
          const hitsB = [];
          for (const [qx, qy, qr, outer] of probes) {
            const fInc = queryEpochFirstHit(eInc._rockPool, eInc._epoch, eInc._epoch.dt, qx, qy, qr, outer);
            const fSync = queryEpochFirstHit(eSync._rockPool, eSync._epoch, eSync._epoch.dt, qx, qy, qr, outer);
            assert.equal(fInc, fSync, `tick ${t} firstHit parity (${qx},${qy},${qr},${outer})`);

            queryEpochAllHits(eInc._rockPool, eInc._epoch, eInc._epoch.dt, qx, qy, qr, hitsA);
            queryEpochAllHits(eSync._rockPool, eSync._epoch, eSync._epoch.dt, qx, qy, qr, hitsB);
            assert.deepEqual(hitsA, hitsB, `tick ${t} allHits parity (${qx},${qy},${qr})`);
          }
        }
      }

      assert.equal(sawPass1, true, 'Pass 1 ran during incremental window');
      assert.equal(sawPass2, true, 'Pass 2 ran during incremental window');
      assert.equal(sawReady, true, 'incremental build finished before flip');
      assert.equal(flipOccurred, true, 'atomic flip executed at horizon');

      scInc.destroy();
      scSync.destroy();
    }

    // 2) Wave-clear, wave-jump, and compaction mid-build abort cleanly without corrupting subsequent ticks
    {
      const e = new YaacEngine(assets, { instantTransitions: true });
      const sc = createUnboundedScoreController({ engine: e, storage: null });
      e.invulnerable = true;
      sc.startAtWave(120_000);
      e.stepTick();
      const startDt = e._epoch.horizon - 8;
      for (let t = 1; t <= startDt + 1; t++) e.stepTick();
      assert.equal(e._epoch._inc.active, true, 'mid-build active before wave jump');

      // (a) Wave jump mid-build aborts cleanly
      sc.startAtWave(120_004);
      assert.ok(!e._epoch || (!e._epoch.active && !e._epoch._inc.active), 'wave jump aborts active incremental build');
      assert.equal(e._epoch ? e._epoch._inc.mutatedMap.size : 0, 0);

      // (b) Compaction mid-build aborts cleanly
      e.stepTick();
      const startDt2 = e._epoch.horizon - 8;
      for (let t = 1; t <= startDt2 + 2; t++) e.stepTick();
      assert.equal(e._epoch._inc.active, true, 'mid-build active before compaction');
      const p = e._rockPool;
      const toKill = Math.ceil(p.length / 7);
      const batch = new Int32Array(toKill);
      for (let k = 0; k < toKill; k++) batch[k] = k;
      e._destroyRocksBatch(batch, false);
      e.stepTick();
      assert.equal(e._epoch._inc.active, false, 'compaction mid-build aborts cleanly');
      assert.equal(e._epoch._inc.mutatedMap.size, 0);

      // (c) Wave clear / quitToTitle mid-build aborts cleanly
      const startDt3 = e._epoch.horizon - 8;
      for (let t = 1; t <= startDt3 + 1; t++) e.stepTick();
      assert.equal(e._epoch._inc.active, true);
      e.quitToTitle();
      assert.equal(e._epoch.active, false);
      assert.equal(e._epoch._inc.active, false);

      sc.destroy();
    }

    // 3) WASM memory guard when double-buffering would exceed 3.8 GiB (WASM32_MAX_BYTES)
    {
      const maxCap = getMaxDenseRockCap();
      assert.ok(maxCap >= 160_000_000, `getMaxDenseRockCap preserved (${maxCap})`);

      const l25M = computeRockPoolLayout(25_000_000);
      assert.ok(l25M.epochBackOffsets !== null, '25M (W10M) rocks enable double-buffered epoch layout');
      assert.ok(l25M.backTotalBytes <= WASM32_MAX_BYTES, '25M backTotalBytes <= 3.8 GiB');

      const lMax = computeRockPoolLayout(maxCap);
      assert.equal(lMax.epochBackOffsets, null, 'extreme cap gracefully disables double-buffering');
      assert.ok(lMax.totalBytes <= WASM32_MAX_BYTES, 'single-buffer maxCap stays <= 3.8 GiB');
      assert.equal(lMax.backTotalBytes, lMax.totalBytes);

      const mSmall = allocRockPoolMemory(250_000);
      assert.ok(mSmall && mSmall.epochBackOffsets !== null, '250k pool supports double-buffering');
    }

    // 4) Dense CPU HUD DOM flush throttling (<= 15 Hz at N >= 100k, immediate on critical events)
    {
      let fakeNow = 1000;
      const nowFn = () => fakeNow;
      const e = new YaacEngine(assets, { instantTransitions: true });
      const { YaacUI } = await import('../src/ui.js');
      let scoreWrites = 0;
      let waveWrites = 0;
      let msgWrites = 0;
      let domFlushes = 0;

      const makeCounterEl = (onWrite) => {
        let val = '';
        return {
          style: {},
          setAttribute() {},
          get textContent() { return val; },
          set textContent(v) { val = String(v); onWrite(); },
        };
      };
      const fakeUi = Object.create(YaacUI.prototype);
      fakeUi.engine = e;
      fakeUi._now = nowFn;
      fakeUi._lastDenseHudMs = -Infinity;
      fakeUi._hudCache = { score: null, ships: null, wave: null, eng: null, wpn: null, shl: null, msg: null, caption: null, state: null };
      fakeUi.captionEl = makeCounterEl(() => {});
      fakeUi.scorePanel = makeCounterEl(() => { scoreWrites++; });
      fakeUi.shipsPanel = makeCounterEl(() => {});
      fakeUi.wavePanel = makeCounterEl(() => { waveWrites++; });
      fakeUi.messagePanel = makeCounterEl(() => { msgWrites++; });
      fakeUi.enginesFill = { style: {} };
      fakeUi.weaponsFill = { style: {} };
      fakeUi.shieldsFill = { style: {} };
      fakeUi.enginesGauge = { setAttribute() {} };
      fakeUi.weaponsGauge = { setAttribute() {} };
      fakeUi.shieldsGauge = { setAttribute() {} };
      const origDoc = globalThis.document;
      globalThis.document = { title: '' };

      try {
        const sc = createUnboundedScoreController({
          engine: e,
          ui: fakeUi,
          storage: null,
          now: nowFn,
          onChange: () => { domFlushes++; },
        });
        const easyCtrl = createEasyController({
          engine: e,
          ui: fakeUi,
          settings: { ...EASY_DEFAULT_SETTINGS, gpuWgsl: false },
          storage: null,
        });

        // Start dense Wave 50,000 (125,015 rocks >= 100,000) -> immediate flush
        sc.startAtWave(50_000);
        const baseFlushes = domFlushes;
        const baseScoreWrites = scoreWrites;

        // 20 ticks at 60 Hz (16.7 ms/tick = 334 ms total): HUD flushes must be throttled to <= 15 Hz (<= 6 flushes)
        for (let t = 0; t < 20; t++) {
          fakeNow += 16.7;
          e.addScore(25);
          e.stepTick();
          fakeUi.syncHud(false);
        }
        const playingFlushes = domFlushes - baseFlushes;
        const playingScoreWrites = scoreWrites - baseScoreWrites;
        assert.ok(playingFlushes <= 6, `SCORE+ flushes throttled to <= 15 Hz (got ${playingFlushes} over 334ms)`);
        assert.ok(playingScoreWrites <= 6, `YaacUI.syncHud throttled to <= 15 Hz (got ${playingScoreWrites} over 334ms)`);

        // Immediate 0-delay flushes (with fakeNow unchanged!) on critical events:
        // (a) Score zero
        const beforeZero = domFlushes;
        e.setScore(0);
        assert.ok(domFlushes > beforeZero, 'score=0 flushes SCORE+ immediately');

        // (b) Pause & Resume
        const beforePause = domFlushes;
        const beforePauseMsg = msgWrites;
        e.pauseGame();
        fakeUi.syncHud(false);
        assert.ok(domFlushes > beforePause, 'pause flushes SCORE+ immediately');
        assert.ok(msgWrites > beforePauseMsg, 'pause flushes YaacUI message immediately');
        e.resumeGame();

        // (c) EASY toggle (ui.syncHud(true))
        const beforeEasy = scoreWrites;
        e.addScore(100);
        easyCtrl.toggle();
        assert.ok(scoreWrites > beforeEasy, 'EASY toggle flushes YaacUI immediately via syncHud(true)');

        // (d) Wave change
        const beforeWave = domFlushes;
        const beforeWaveHud = waveWrites;
        e.wave++;
        e._initWave(e.wave);
        fakeUi.syncHud(false);
        assert.ok(domFlushes > beforeWave, 'wave change flushes SCORE+ immediately');
        assert.ok(waveWrites > beforeWaveHud, 'wave change flushes YaacUI immediately');

        // (e) Game Over
        const beforeGo = domFlushes;
        e._beginGameOver();
        assert.ok(domFlushes > beforeGo, 'game over flushes SCORE+ immediately');

        // (f) Below 100k threshold (Wave 1 = 3 rocks) remains completely unthrottled
        sc.startAtWave(1);
        const w1Base = domFlushes;
        for (let t = 0; t < 10; t++) {
          fakeNow += 5;
          e.stepTick();
        }
        assert.equal(domFlushes - w1Base, 10, 'Wave 1 (< 100k rocks) flushes every tick unthrottled');

        easyCtrl.destroy();
        sc.destroy();
      } finally {
        globalThis.document = origDoc;
      }
    }
  } finally {
    setWasmSimdEnabled(prevSimd);
  }
});

test('Wave G6: RockReservoir BigInt math, drawBatch replenishment, border PRNG, and JSON round-trip', () => {
  assert.equal(computeWaveRockCountBigInt(1), 3n);
  assert.equal(computeWaveRockCountBigInt(10_000_000), 25_000_015n);
  assert.equal(computeWaveRockCountBigInt(100_000_000), 250_000_015n);
  assert.equal(computeWaveRockCountBigInt(1_000_000_000), 2_500_000_015n);

  const res = new RockReservoir({
    threshold: DEFAULT_CPU_RESERVOIR_THRESHOLD,
    windowSize: DEFAULT_CPU_RESERVOIR_WINDOW,
  });
  const initInfo = res.initWave(100_000_000, {
    threshold: DEFAULT_CPU_RESERVOIR_THRESHOLD,
    windowSize: DEFAULT_CPU_RESERVOIR_WINDOW,
    seed: 0x13572468,
  });
  assert.equal(initInfo.active, true);
  assert.equal(initInfo.initialSpawnCount, DEFAULT_CPU_RESERVOIR_WINDOW);
  assert.equal(res.active, true);
  assert.equal(res.babyRocks, true);
  assert.equal(res.fastRocks, false);
  assert.equal(res.reserveRemaining, 250_000_015n - BigInt(DEFAULT_CPU_RESERVOIR_WINDOW));
  assert.equal(res.streamSeq, DEFAULT_CPU_RESERVOIR_WINDOW);

  const batch = res.consumeBatch(1000);
  assert.equal(batch.count, 1000);
  assert.equal(batch.startSeq, DEFAULT_CPU_RESERVOIR_WINDOW);
  assert.equal(res.replenishedTotal, 1000n);
  assert.equal(res.streamSeq, DEFAULT_CPU_RESERVOIR_WINDOW + 1000);

  const json = res.serialize();
  const roundTrip = new RockReservoir({
    threshold: DEFAULT_CPU_RESERVOIR_THRESHOLD,
    windowSize: DEFAULT_CPU_RESERVOIR_WINDOW,
  });
  assert.equal(roundTrip.restore(json), true);
  assert.equal(roundTrip.active, true);
  assert.equal(roundTrip.waveBigInt, 100_000_000n);
  assert.equal(roundTrip.reserveRemaining, res.reserveRemaining);
  assert.equal(roundTrip.replenishedTotal, 1000n);
  assert.equal(roundTrip.streamSeq, res.streamSeq);

  const p0 = generateEdgeRockParams(100_000_000, 0, 0x13572468, false, true);
  const p1 = generateEdgeRockParams(100_000_000, 1, 0x13572468, false, true);
  assert.equal(p0.size, 24);
  assert.ok(p0.x !== p1.x || p0.y !== p1.y);
  assert.ok(p0.x >= -32 && p0.x <= VIRTUAL_WIDTH + 32);
  assert.ok(p0.y >= -32 && p0.y <= VIRTUAL_HEIGHT + 32);
});

test('Wave G6: CPU Wave 10M/100M/1B virtualized streaming reservoir, exact replenishment & wave-clear boundary, and O(1) Save/Load', async () => {
  const assets = await getAssets();

  // 1) Wave 10M, Wave 100M, Wave 1B instant start with bounded memory & exact BigInt stats
  {
    const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.37 });
    const storeMap = new Map();
    const storage = {
      getItem: (k) => (storeMap.has(k) ? storeMap.get(k) : null),
      setItem: (k, v) => storeMap.set(k, String(v)),
    };
    const scoreCtrl = createUnboundedScoreController({ engine, storage });
    const easyCtrl = createEasyController({ engine });

    for (const [waveN, expectedTotal] of [
      [10_000_000, 25_000_015],
      [100_000_000, 250_000_015],
      [1_000_000_000, 2_500_000_015],
    ]) {
      const t0 = performance.now();
      scoreCtrl.startAtWave(waveN);
      const jumpMs = performance.now() - t0;
      assert.ok(jumpMs < 250, `startAtWave(${waveN}) took ${jumpMs.toFixed(1)}ms (>250ms)`);
      assert.equal(engine.wave, waveN);
      assert.equal(engine.rocks.length, DEFAULT_CPU_RESERVOIR_WINDOW);
      const stats = scoreCtrl.getStats();
      assert.equal(stats.rocksLeft.reservoirActive, true);
      assert.equal(stats.rocksLeft.materializedLive, DEFAULT_CPU_RESERVOIR_WINDOW);
      assert.equal(stats.rocksLeft.live, expectedTotal);
      assert.equal(stats.peakRocks, expectedTotal);
      assert.equal(typeof stats.startBaselineRocks, waveN >= 100_000_000 ? 'bigint' : 'number');
    }

    // Kill a rock at Wave 1B (where counters.rocks.total is BigInt > MAX_SAFE_INTEGER) -> zero TypeError!
    easyCtrl.toggle();
    engine.setAction('fire', true);
    engine.setAction('shield', true);
    const beforeTotal = BigInt(scoreCtrl.getStats().rocks.total);
    engine._destroyRock(engine.rocks[0], true, { alive: true });
    assert.equal(BigInt(scoreCtrl.getStats().rocks.total), beforeTotal + 1n);
    assert.equal(scoreCtrl.getStats().earnedRocks, 1);

    // Step ticks at Wave 1B stay < 20ms/tick
    for (let i = 0; i < 3; i++) {
      engine.stepTick();
      engine.getFrameRgba();
      scoreCtrl.getStats();
    }
    const tPlay = performance.now();
    for (let i = 0; i < 6; i++) {
      engine.stepTick();
      engine.getFrameRgba();
      scoreCtrl.getStats();
    }
    const avgPlayMs = (performance.now() - tPlay) / 6;
    assert.ok(avgPlayMs < 20, `Wave 1B streaming CPU avg ${avgPlayMs.toFixed(2)}ms exceeded 20ms`);

    // O(1) Save/Load at Wave 1B: payload omits rocks[], preserves BigInt reserve & telemetry!
    const preSaveLive = scoreCtrl.getStats().rocksLeft.live;
    const preSaveScore = scoreCtrl.getScore();
    const saveRes = scoreCtrl.saveSlot(0);
    assert.equal(saveRes.ok, true);
    assert.equal(saveRes.payload.engineState.rocks.length, 0);
    assert.equal(saveRes.payload.engineState.reservoir.compactO1, true);
    const jsonText = scoreCtrl.exportSaveJson(0);
    assert.ok(jsonText.length < 100_000, `O(1) save JSON must be compact (<100KB, got ${jsonText.length})`);

    scoreCtrl.startAtWave(1);
    assert.equal(engine.rocks.length, 3);
    assert.equal(scoreCtrl.getCpuReservoirState(), null);

    const loadRes = scoreCtrl.loadSlot(0);
    assert.equal(loadRes.ok, true);
    assert.equal(engine.wave, 1_000_000_000);
    assert.equal(engine.rocks.length, DEFAULT_CPU_RESERVOIR_WINDOW);
    assert.equal(scoreCtrl.getScore(), preSaveScore);
    assert.equal(scoreCtrl.getStats().rocksLeft.live, preSaveLive);
    assert.equal(scoreCtrl.getStats().rocksLeft.reservoirActive, true);

    easyCtrl.destroy();
    scoreCtrl.destroy();
  }

  // 2) Exact replenishment & wave-clear boundary on Normal (4-tier split) and Baby waves
  for (const [testWave, expectedInitRocks, remPerRoot] of [
    [200, 515, 1n], // BABY ROCKS: 103*5 = 515
    [401, 203, 10n], // Normal 64px rocks: 203*10 = 2030 total kills
  ]) {
    const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.25 });
    engine.cpuReservoirThreshold = 100;
    engine.cpuReservoirWindow = 32;
    const scoreCtrl = createUnboundedScoreController({ engine, storage: null });
    scoreCtrl.startAtWave(testWave);

    assert.equal(engine.rocks.length, 32);
    assert.equal(scoreCtrl.getCpuReservoirState().reserveRemaining, String(expectedInitRocks - 32));
    assert.equal(scoreCtrl.getStats().rocksLeft.live, expectedInitRocks);
    assert.equal(scoreCtrl.getStats().rocksLeft.total, Number(BigInt(expectedInitRocks) * remPerRoot));

    // Destroy all 32 materialized rocks in one burst while reserveRemaining > 0:
    // _checkAlienSpawns hook must replenish BEFORE wave-clear check so wave stays on testWave!
    for (let i = 0; i < engine.rocks.length; i++) {
      if (!engine.rocks[i].dead) {
        engine._destroyRock(engine.rocks[i], true, { alive: true });
      }
    }
    engine._fireballPool.clear();
    engine._fireballTicksRemaining = 0;
    engine.stepTick();
    assert.equal(engine.wave, testWave, `Wave ${testWave} must NOT advance while reservoir has remaining rocks`);
    assert.ok(engine._rockPool.aliveCount > 0, `Wave ${testWave} replenished active rocks before wave-clear check`);

    // Drain the rest of the wave cleanly and verify it advances to testWave + 1 once empty
    let guard = 0;
    while (engine.wave === testWave && guard++ < 500) {
      for (let i = 0; i < engine.rocks.length; i++) {
        if (!engine.rocks[i].dead) {
          engine._destroyRock(engine.rocks[i], true, { alive: true });
        }
      }
      engine._fireballPool.clear();
      engine._fireballTicksRemaining = 0;
      engine.stepTick();
    }
    assert.equal(engine.wave, testWave + 1, `Wave ${testWave} must advance cleanly once reservoir + materialized rocks reach 0`);

    scoreCtrl.destroy();
  }

  // 3) DOM SCORE+ renders Wave 10M rocksLeft with active window without error
  {
    const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.37 });
    const dom = makeFakeDom();
    const scoreMod = initUnboundedScoreMod({ engine, ui: dom.ui, doc: dom.doc, win: dom.win, storage: null });
    scoreMod.controller.startAtWave(10_000_000);
    const stats = scoreMod.controller.getStats();
    assert.equal(stats.rocksLeft.live, 25_000_015);
    assert.equal(stats.rocksLeft.materializedLive, DEFAULT_CPU_RESERVOIR_WINDOW);
    scoreMod.destroy();
  }
});

test('Wave G6: WebGPU SPAWN_APPEND_WGSL + SPAWN_WAVE_WGSL + foldCounterBlock(replenishedCount) + bridge O(1) save', async () => {
  const assets = await getAssets();
  assert.match(SPAWN_APPEND_WGSL, /fn pack_rock/);
  assert.match(SPAWN_APPEND_WGSL, /ReplenishScratch/);
  assert.match(REPLENISH_PREPARE_WGSL, /replenished_count/);
  assert.match(SPAWN_WAVE_WGSL, /fn pack_rock/);

  // Verify foldCounterBlock decodes replenishedCount at word 11 (bytes 44..47 in staging buffer)
  const sampleView = new Uint32Array(16);
  sampleView[0] = 250;
  sampleView[5] = 1; // kills_24
  sampleView[11] = 42; // replenishedCount
  sampleView[13] = 512; // tailCount (rocksAlive = tailCount - deadCount)
  const folded = foldCounterBlock(sampleView);
  assert.equal(folded.replenishedCount, 42);
  assert.equal(folded.rocksAlive, 512);

  // Mock WebGPU engine exercising reservoir spawn, staging sync feedback, O(1) save, and GPU->CPU handoff
  const prevBuf = globalThis.GPUBufferUsage;
  const prevTex = globalThis.GPUTextureUsage;
  const prevShd = globalThis.GPUShaderStage;
  const prevMap = globalThis.GPUMapMode;
  globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, INDIRECT: 16, MAP_READ: 32 };
  globalThis.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2 };
  globalThis.GPUShaderStage = { COMPUTE: 1, VERTEX: 2, FRAGMENT: 4 };
  globalThis.GPUMapMode = { READ: 1 };

  try {
    let nextReplenishedWord = 0;
    let nextAliveWord = 512;
    const mockDevice = {
      limits: {
        maxStorageBufferBindingSize: 512 * 1024 * 1024,
        maxBufferSize: 512 * 1024 * 1024,
      },
      lost: new Promise(() => {}),
      queue: { writeTexture() {}, writeBuffer() {}, submit() {} },
      createCommandEncoder() {
        return {
          clearBuffer() {},
          copyBufferToBuffer() {},
          beginComputePass() {
            return {
              setPipeline() {},
              setBindGroup() {},
              dispatchWorkgroups() {},
              end() {},
            };
          },
          beginRenderPass() {
            return {
              setPipeline() {},
              setBindGroup() {},
              drawIndirect() {},
              end() {},
            };
          },
          finish() { return {}; },
        };
      },
      createTexture() { return { createView() { return {}; }, destroy() {} }; },
      createSampler() { return {}; },
      createBuffer(desc) {
        return {
          size: desc.size,
          async mapAsync() {},
          getMappedRange() {
            const buf = new ArrayBuffer(64);
            const u32 = new Uint32Array(buf);
            u32[11] = nextReplenishedWord;
            u32[13] = nextAliveWord;
            return buf;
          },
          unmap() {},
          destroy() {},
        };
      },
      createShaderModule() { return {}; },
      createBindGroupLayout() { return {}; },
      createPipelineLayout() { return {}; },
      createComputePipelineAsync: async () => ({}),
      createRenderPipelineAsync: async () => ({}),
      createBindGroup() { return {}; },
    };

    const ge = new WebGPUEasyEngine({
      canvas: { hidden: true, getContext: (t) => (t === 'webgpu' ? { configure() {} } : null) },
      assets,
      isMobile: false,
    });
    const ok = await ge.init({
      supported: true,
      isMobile: false,
      maxStorageBufferBindingSize: 512 * 1024 * 1024,
      maxBufferSize: 512 * 1024 * 1024,
      adapter: { requestDevice: async () => mockDevice },
    });
    assert.equal(ok, true);

    // Spawn Wave 100,000,000 (250,000,015 rocks) with small reservoir window 512
    const spawned = ge.spawnWave(100_000_000, 1, {
      reservoirThreshold: 1000,
      reservoirWindow: 512,
    });
    assert.equal(spawned, true);
    assert.equal(ge.reservoir.active, true);
    assert.equal(ge.lastKnownRocksAlive, 512);
    assert.equal(ge.reservoir.reserveRemaining, 250_000_015n - 512n);

    // Simulate staging counter feedback reporting 128 rocks replenished
    let waveClearedCalls = 0;
    ge.onWaveCleared = () => { waveClearedCalls++; };
    nextReplenishedWord = 128;
    nextAliveWord = 512;
    ge.scheduler.syncIntervalTicks = 1;
    ge.beginFrame();
    ge.packSubStep(0, { tick: 1, ship: { x: 250, y: 200, vx: 0, vy: 0, dir: 1, shieldOn: false, alive: true }, bullets: [] });
    ge.commitSubSteps(1);
    ge.endFrame();
    await ge.flushSync();

    assert.equal(ge.reservoir.reserveRemaining, 250_000_015n - 512n - 128n);
    assert.equal(ge.reservoir.replenishedTotal, 128n);

    // Even if alive briefly hits 0 while reserveRemaining > 0n, wave must NOT clear early!
    nextReplenishedWord = 0;
    nextAliveWord = 0;
    ge.beginFrame();
    ge.packSubStep(0, { tick: 2, ship: { x: 250, y: 200, vx: 0, vy: 0, dir: 1, shieldOn: false, alive: true }, bullets: [] });
    ge.commitSubSteps(1);
    ge.endFrame();
    await ge.flushSync();
    assert.equal(waveClearedCalls, 0, 'GPU wave must NOT clear while reservoir reserveRemaining > 0');

    // Verify bridge O(1) save when GPU reservoir is active
    const engine = new YaacEngine(assets, { instantTransitions: true });
    const dom = makeFakeDom();
    const easyCtrl = createEasyController({
      engine,
      ui: dom.ui,
      gpuEngine: ge,
      storage: null,
    });
    const scoreCtrl = createUnboundedScoreController({ engine, storage: null });
    easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: true });
    scoreCtrl.startAtWave(100_000_000);
    assert.equal(easyCtrl.isGpuActive(), true);
    const prep = await engine._gpuEasyBridge.prepareRocksForSave();
    assert.equal(prep.ok, true);
    assert.equal(prep.reservoirO1, true);
    const saved = scoreCtrl.saveSlot(0);
    assert.equal(saved.ok, true);
    assert.equal(saved.payload.engineState.reservoir.compactO1, true);
    assert.equal(saved.payload.engineState.rocks.length, 0);

    scoreCtrl.destroy();
    easyCtrl.destroy();
    ge.destroy();
  } finally {
    if (prevBuf === undefined) delete globalThis.GPUBufferUsage; else globalThis.GPUBufferUsage = prevBuf;
    if (prevTex === undefined) delete globalThis.GPUTextureUsage; else globalThis.GPUTextureUsage = prevTex;
    if (prevShd === undefined) delete globalThis.GPUShaderStage; else globalThis.GPUShaderStage = prevShd;
    if (prevMap === undefined) delete globalThis.GPUMapMode; else globalThis.GPUMapMode = prevMap;
  }
});

test('Wave G6 regressions: epoch continuity across CPU replenishment, cross-backend Save/Load window clamping, and BigInt addCounterPreserveInt', async () => {
  const { YaacEngine } = await import('../src/engine.js');
  const { createUnboundedScoreController } = await import('../mods/unbounded-score.js');
  const { addCounterPreserveInt, DEFAULT_CPU_RESERVOIR_WINDOW } = await import('../mods/rock-reservoir.js');
  const { evalAnalyticalCpuPos } = await import('../src/spatial_ballistics.js');
  const { WebGPUEasyEngine } = await import('../mods/gpu-easy.js');
  const assets = await getAssets();

  // 1. addCounterPreserveInt exactness above MAX_SAFE_INTEGER
  assert.equal(addCounterPreserveInt(16384, 10_000_000_000_000_007n), 10_000_000_000_016_391n);
  assert.equal(addCounterPreserveInt(100, 500n), 600);

  // 2. CPU epoch continuity across replenishment (untouched rocks never teleport backward)
  const storeMap = new Map();
  const storage = {
    getItem: (k) => (storeMap.has(k) ? storeMap.get(k) : null),
    setItem: (k, v) => storeMap.set(k, String(v)),
  };
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.37 });
  const scoreCtrl = createUnboundedScoreController({ engine, storage });
  scoreCtrl.startAtWave(10_000_000); // > reservoir threshold, uses 16,384 window (> TEMPORAL_BUCKET_THRESHOLD 4096)
  assert.equal(engine._rockPool.length, DEFAULT_CPU_RESERVOIR_WINDOW);

  // Step 4 ticks so epoch is active and dt > 0
  for (let t = 0; t < 4; t++) {
    engine.stepTick();
  }
  assert.equal(engine._epoch?.active, true);
  const dtBefore = engine._epoch.dt;
  assert.ok(dtBefore > 0, `expected epoch.dt > 0, got ${dtBefore}`);

  const probeIdx = 500;
  const probeVx = engine._rockPool.vx[probeIdx];
  const probeVy = engine._rockPool.vy[probeIdx];
  const probeSz = engine._rockPool.getSize(probeIdx);
  const pBefore = evalAnalyticalCpuPos(
    engine._rockPool.x[probeIdx],
    engine._rockPool.y[probeIdx],
    probeVx,
    probeVy,
    probeSz,
    engine._rockPool.getFrame(probeIdx),
    engine._rockPool.getSpin(probeIdx),
    dtBefore
  );

  // Kill 300 rocks at indices 0..299 (>= minBatch 256) so replenishment runs next tick
  for (let i = 0; i < 300; i++) {
    engine._rockPool.setDead(i, true);
  }
  const remBefore = BigInt(scoreCtrl.getCpuReservoirState().reserveRemaining);
  engine.stepTick();
  const remAfter = BigInt(scoreCtrl.getCpuReservoirState().reserveRemaining);
  assert.ok(remAfter < remBefore, 'replenishment should consume reserveRemaining after 300 kills');
  assert.equal(engine._epoch?.active, true, 'epoch must stay active across replenishment');
  assert.equal(engine._epoch.dt, dtBefore + 1, 'epoch dt must advance continuously without resetting');

  // Verify probeIdx rock is at dtBefore+1 (never jumped backward to dt=0!)
  const pAfter = evalAnalyticalCpuPos(
    engine._rockPool.x[probeIdx],
    engine._rockPool.y[probeIdx],
    probeVx,
    probeVy,
    probeSz,
    engine._rockPool.getFrame(probeIdx),
    engine._rockPool.getSpin(probeIdx),
    engine._epoch.dt
  );
  const expectedNext = evalAnalyticalCpuPos(pBefore.x, pBefore.y, probeVx, probeVy, probeSz, 1, 1, 1);
  assert.ok(Math.abs(pAfter.x - expectedNext.x) < 1e-3, `x jumped across replenishment: got ${pAfter.x}, expected ${expectedNext.x}`);
  assert.ok(Math.abs(pAfter.y - expectedNext.y) < 1e-3, `y jumped across replenishment: got ${pAfter.y}, expected ${expectedNext.y}`);

  // 3. Cross-backend Save/Load: GPU 1,048,576 window save loaded on CPU clamps to DEFAULT_CPU_RESERVOIR_WINDOW (16,384)
  const saveRes = scoreCtrl.saveSlot(0);
  assert.equal(saveRes.ok, true);
  const gpuStylePayload = JSON.parse(JSON.stringify(saveRes.payload));
  gpuStylePayload.engineState.rocks = [];
  gpuStylePayload.engineState.reservoir = {
    active: true,
    compactO1: true,
    wave: '100000000',
    totalInitial: '250000015',
    threshold: '262144',
    windowSize: 1_048_576,
    reserveRemaining: '100000000',
    seed: 7,
    streamSeq: 1234,
    fastRocks: false,
    babyRocks: false,
    justMiners: false,
    bonusORama: false,
  };
  const imported = scoreCtrl.importSaveJson(JSON.stringify(gpuStylePayload), 0);
  assert.equal(imported.ok, true);
  assert.equal(engine._rockPool.length, DEFAULT_CPU_RESERVOIR_WINDOW);
  const cpuResAfterLoad = scoreCtrl.getCpuReservoirState();
  assert.equal(cpuResAfterLoad.windowSize, DEFAULT_CPU_RESERVOIR_WINDOW);
  assert.equal(cpuResAfterLoad.reserveRemaining, String(100_000_000n - BigInt(DEFAULT_CPU_RESERVOIR_WINDOW)));

  // 4. WebGPUEasyEngine.uploadFromRocks: capacity failure resets reservoir (no leak), and success re-anchors window
  const prevBuf = globalThis.GPUBufferUsage;
  const prevTex = globalThis.GPUTextureUsage;
  const prevShd = globalThis.GPUShaderStage;
  const prevMap = globalThis.GPUMapMode;
  globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, INDIRECT: 16, MAP_READ: 32 };
  globalThis.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode = { READ: 1 };
  try {
    const mkBuf = (size) => ({ size, destroy() {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(size), unmap() {} });
    const mockDevice = {
      limits: { maxStorageBufferBindingSize: 8 * 1024 * 1024, maxBufferSize: 8 * 1024 * 1024 },
      lost: new Promise(() => {}),
      queue: { writeTexture() {}, writeBuffer() {}, submit() {} },
      createBuffer: ({ size }) => mkBuf(size),
      createTexture: () => ({ createView: () => ({}), destroy() {} }),
      createSampler: () => ({}),
      createCommandEncoder: () => ({
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} }),
        beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, drawIndirect() {}, end() {} }),
        copyBufferToBuffer() {},
        clearBuffer() {},
        finish: () => ({}),
      }),
      createShaderModule: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createComputePipelineAsync: async () => ({}),
      createRenderPipelineAsync: async () => ({}),
      createBindGroup: () => ({}),
    };
    const ge = new WebGPUEasyEngine({
      canvas: { hidden: true, getContext: (t) => (t === 'webgpu' ? { configure() {} } : null) },
      assets,
      isMobile: false,
    });
    const initOk = await ge.init({
      supported: true,
      isMobile: false,
      maxStorageBufferBindingSize: 8 * 1024 * 1024,
      maxBufferSize: 8 * 1024 * 1024,
      adapter: { requestDevice: async () => mockDevice },
    });
    assert.equal(initOk, true);

    // OOM/capacity overflow failure must not leak active reservoir state
    const hugeList = new Array(ge.maxRockCapacity + 1).fill({ size: 24, x: 10, y: 10, vx: 1, vy: 1, frame: 1, spin: 1, dead: false });
    const failOk = ge.uploadFromRocks(hugeList, 100_000_000, { reservoirState: cpuResAfterLoad });
    assert.equal(failOk, false);
    assert.equal(ge.reservoir.active, false);

    // Valid CPU 16K upload re-anchors GPU window to GPU target window (> 16,384)
    const upOk = ge.uploadFromRocks(engine.rocks, 100_000_000, { reservoirState: cpuResAfterLoad });
    assert.equal(upOk, true);
    assert.equal(ge.reservoir.active, true);
    assert.equal(ge.reservoir.windowSize, ge._resolveGpuReservoirWindow());
    assert.ok(ge.reservoir.windowSize > DEFAULT_CPU_RESERVOIR_WINDOW);
    ge.destroy();
  } finally {
    if (prevBuf === undefined) delete globalThis.GPUBufferUsage; else globalThis.GPUBufferUsage = prevBuf;
    if (prevTex === undefined) delete globalThis.GPUTextureUsage; else globalThis.GPUTextureUsage = prevTex;
    if (prevShd === undefined) delete globalThis.GPUShaderStage; else globalThis.GPUShaderStage = prevShd;
    if (prevMap === undefined) delete globalThis.GPUMapMode; else globalThis.GPUMapMode = prevMap;
  }

  scoreCtrl.destroy();
});

test('Destructo Shield proportional reservoir scaling: conservation, bullet isolation, CPU/GPU parity, and Save/Load across 1B+ waves', async () => {
  const { YaacEngine } = await import('../src/engine.js');
  const { createUnboundedScoreController } = await import('../mods/unbounded-score.js');
  const { createEasyController } = await import('../mods/easy-button.js');
  const { RockReservoir, computeWaveRockCountBigInt } = await import('../mods/rock-reservoir.js');
  const { WebGPUEasyEngine } = await import('../mods/gpu-easy.js');
  const assets = await getAssets();

  // 1) Unit invariants: fractional BigInt accumulator, baby wave vs normal wave, and GPU inFlightBudget protection
  {
    const res = new RockReservoir({ threshold: 100, windowSize: 1000 });
    res.initWave(401, { threshold: 100, windowSize: 1000 }); // 203 rocks -> wait: use big wave for >100
    assert.equal(res.active, true);
    assert.equal(res.reserveRemaining, 0n);

    // Normal wave 400_000_000 (wait: 400_000_000 % 4 === 0 is baby wave; 400_000_001 is normal!)
    res.initWave(400_000_001, { threshold: 1000, windowSize: 1000 });
    assert.equal(res.babyRocks, false);
    assert.equal(res.perReserveKills, 10n);
    assert.equal(res.totalInitial, 200_000_003n);

    // Baby wave 400_000_000: 1,000,000,015 size-24 rocks (250 pts each)
    res.initWave(400_000_000, { threshold: 1000, windowSize: 1000 });
    assert.equal(res.babyRocks, true);
    assert.equal(res.perReserveKills, 1n);
    assert.equal(res.totalInitial, 1_000_000_015n);

    // Small fractional accumulation: 500 reserve roots (5000 kills) over 10000 mat kills => 0.05 roots per kill => 20 kills = 1 root
    res.initWave(1001, { threshold: 100, windowSize: 500, initialMaterialized: 500, reserveRemaining: 500n });
    let accRoots = 0n;
    for (let i = 0; i < 19; i++) {
      const a = res.absorbShieldRamKills({ ramKills: 1, matAliveBefore: 1000, matTotalKillsBefore: 10000 });
      accRoots += a.rootsAbsorbed;
    }
    assert.equal(accRoots, 0n, '19 kills at 0.05 roots/kill must stay accumulated below 1 root');
    const a20 = res.absorbShieldRamKills({ ramKills: 1, matAliveBefore: 1000, matTotalKillsBefore: 10000 });
    assert.equal(a20.rootsAbsorbed, 1n, '20th kill must emit exactly 1 absorbed root');

    // inFlightBudget safety: reserveRemaining=500n, inFlightBudget=450n -> absorb cannot touch the 450 in-flight roots
    res.initWave(1001, { threshold: 100, windowSize: 100, initialMaterialized: 100, reserveRemaining: 500n });
    res.recordGpuBudgetDispatch(1, 450);
    const bounded = res.absorbShieldRamKills({ ramKills: 1000, matAliveBefore: 100, matTotalKillsBefore: 1000 });
    assert.equal(bounded.rootsAbsorbed, 50n);
    assert.equal(res.reserveRemaining, 450n);
    res.settleGpuSync(1, 450);
    assert.equal(res.reserveRemaining, 0n);
  }

  // 2) CPU End-to-End at Wave 400,000,001 (normal 64-rock wave: 200,000,003 roots = 2,000,000,030 kills = 380,000,005,700 pts)
  //    Verify: bullets stay 1-for-1, shield rams scale & conserve exact wave total, Save/Load preserves BigInt state, and wave clears!
  {
    const engine = new YaacEngine(assets, { instantTransitions: true, rng: () => 0.37 });
    engine.cpuReservoirThreshold = 1000;
    engine.cpuReservoirWindow = 128;
    const storeMap = new Map();
    const storage = {
      getItem: (k) => (storeMap.has(k) ? storeMap.get(k) : null),
      setItem: (k, v) => storeMap.set(k, String(v)),
    };
    const scoreCtrl = createUnboundedScoreController({ engine, storage });
    const easyCtrl = createEasyController({ engine });
    const testWave = 400_000_001n;
    const expectedRoots = computeWaveRockCountBigInt(testWave); // 200,000,003n
    const expectedWaveKills = expectedRoots * 10n;

    scoreCtrl.startAtWave(Number(testWave));
    easyCtrl.toggle();
    const startScore = scoreCtrl.getScore();

    // (a) Bullet kill MUST stay 1-for-1 (never drain reservoir)
    const resBeforeBullet = BigInt(scoreCtrl.getCpuReservoirState().reserveRemaining);
    engine._destroyRock(engine.rocks[0], true, { alive: true });
    assert.equal(BigInt(scoreCtrl.getCpuReservoirState().reserveRemaining), resBeforeBullet);
    assert.equal(scoreCtrl.getStats().earnedRocks, 1);

    // (b) Destructo Shield batch ram kill MUST scale proportionally and conserve total kills
    const batchIdx = [];
    for (let i = 1; i < 64; i++) batchIdx.push(i);
    const batchKilled = engine._destroyRocksBatch(batchIdx, true);
    assert.equal(batchKilled, 63);
    const resAfterBatch = BigInt(scoreCtrl.getCpuReservoirState().reserveRemaining);
    assert.ok(resAfterBatch < resBeforeBullet - 9_000_000n, `expected proportional shield absorption, reserve only dropped by ${resBeforeBullet - resAfterBatch}`);
    const stMid = scoreCtrl.getStats();
    assert.equal(BigInt(stMid.earnedRocks) + BigInt(stMid.rocksLeft.total), expectedWaveKills, 'wave kills conservation after batch shield ram');
    assert.equal(BigInt(stMid.combat.shieldRamKills), BigInt(stMid.earnedRocks) - 1n);

    // (c) Save & Load round-trip preserves reserveRemaining, ramKillAccumScaled, shieldRamKills (>1e9!), and score
    const saveRes = scoreCtrl.saveSlot(0);
    assert.equal(saveRes.ok, true);
    const savedAccum = saveRes.payload.engineState.reservoir.ramKillAccumScaled;
    assert.ok(savedAccum !== undefined, 'ramKillAccumScaled must be serialized');
    const preLoadScore = scoreCtrl.getScore();
    const preLoadRamKills = BigInt(stMid.combat.shieldRamKills);
    scoreCtrl.startAtWave(1);
    const loadRes = scoreCtrl.loadSlot(0);
    assert.equal(loadRes.ok, true);
    assert.equal(scoreCtrl.getScore(), preLoadScore);
    assert.equal(BigInt(scoreCtrl.getStats().combat.shieldRamKills), preLoadRamKills);
    assert.equal(scoreCtrl.getCpuReservoirState().ramKillAccumScaled, savedAccum);

    // (d) Continue shield-ramming in bursts to clear the ENTIRE 200M-root wave quickly in milliseconds
    let guard = 0;
    while (engine.wave === Number(testWave) && guard++ < 400) {
      const idxs = [];
      for (let i = 0; i < engine._rockPool.length && idxs.length < 48; i++) {
        if (!engine._rockPool.isDead(i)) idxs.push(i);
      }
      if (idxs.length > 0) {
        engine._destroyRocksBatch(idxs, true);
      }
      engine._fireballPool.clear();
      engine._fireballTicksRemaining = 0;
      engine.stepTick();
    }
    assert.equal(engine.wave, Number(testWave) + 1, 'Wave 400,000,001 must clear cleanly via Destructo Shield proportional reservoir scaling');
    assert.equal(BigInt(scoreCtrl.getStats().earnedRocks), expectedWaveKills, 'total kills on wave clear must equal exact wave kills');
    assert.equal(scoreCtrl.getScore() - startScore, expectedRoots * 1900n, 'total score earned on wave clear must equal exact wave score');

    easyCtrl.destroy();
    scoreCtrl.destroy();
  }

  // 3) WebGPU End-to-End Mock at Wave 400,000,000 (1,000,000,015 baby rocks / 250B pts):
  //    Verify _scheduleStagingSync absorbs shieldKills, updates getReservoirInfo().totalAlive & totalKillsRemaining,
  //    and applyGpuSyncDelta updates score, rocks.*, and combat.shieldRamKills (previously broken on GPU).
  {
    const prevBuf = globalThis.GPUBufferUsage;
    const prevTex = globalThis.GPUTextureUsage;
    const prevShd = globalThis.GPUShaderStage;
    const prevMap = globalThis.GPUMapMode;
    globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, INDIRECT: 16, MAP_READ: 32 };
    globalThis.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };
    globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
    globalThis.GPUMapMode = { READ: 1 };

    try {
      const nextWords = new Uint32Array(16);
      const mockDevice = {
        limits: { maxStorageBufferBindingSize: 512 * 1024 * 1024, maxBufferSize: 512 * 1024 * 1024 },
        lost: new Promise(() => {}),
        queue: { writeTexture() {}, writeBuffer() {}, submit() {} },
        createCommandEncoder: () => ({
          clearBuffer() {},
          copyBufferToBuffer() {},
          beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} }),
          beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, drawIndirect() {}, end() {} }),
          finish: () => ({}),
        }),
        createTexture: () => ({ createView: () => ({}), destroy() {} }),
        createSampler: () => ({}),
        createBuffer: (desc) => ({
          size: desc.size,
          async mapAsync() {},
          getMappedRange: () => nextWords.buffer.slice(0),
          unmap() {},
          destroy() {},
        }),
        createShaderModule: () => ({}),
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createComputePipelineAsync: async () => ({}),
        createRenderPipelineAsync: async () => ({}),
        createBindGroup: () => ({}),
      };

      const ge = new WebGPUEasyEngine({
        canvas: { hidden: true, getContext: (t) => (t === 'webgpu' ? { configure() {} } : null) },
        assets,
        isMobile: false,
      });
      await ge.init({
        supported: true,
        isMobile: false,
        maxStorageBufferBindingSize: 512 * 1024 * 1024,
        maxBufferSize: 512 * 1024 * 1024,
        adapter: { requestDevice: async () => mockDevice },
      });

      const engine = new YaacEngine(assets, { instantTransitions: true });
      const dom = makeFakeDom();
      const easyCtrl = createEasyController({ engine, ui: dom.ui, gpuEngine: ge, storage: null });
      const scoreCtrl = createUnboundedScoreController({ engine, storage: null });
      easyCtrl.setSettings({ ...easyCtrl.getSettings(), gpuWgsl: true });

      const gpuWave = 400_000_000;
      const expectedTotal = computeWaveRockCountBigInt(gpuWave); // 1,000,000,015n baby rocks
      scoreCtrl.startAtWave(gpuWave);
      assert.equal(easyCtrl.isGpuActive(), true);
      const gpuWin = ge.getReservoirInfo().windowSize;
      const startScore = scoreCtrl.getScore();

      // Simulate GPU sync batch: 10,000 shield kills (size 24) + 500 bullet kills (size 24), 10,500 replenished
      nextWords.fill(0);
      nextWords[0] = 10_500 * 250; // deltaScore lo
      nextWords[5] = 10_500; // kills_24
      nextWords[6] = 500; // bullet_kills
      nextWords[7] = 10_000; // shield_kills
      nextWords[11] = 10_500; // replenishedCount
      nextWords[13] = gpuWin; // tailCount (alive = gpuWin)

      ge.scheduler.syncIntervalTicks = 1;
      ge.beginFrame();
      ge.packSubStep(0, { tick: 1, ship: { x: 250, y: 200, vx: 0, vy: 0, dir: 1, shieldOn: true, alive: true }, bullets: [] });
      ge.commitSubSteps(1);
      ge.endFrame();
      await ge.flushSync();

      const info = ge.getReservoirInfo();
      const st = scoreCtrl.getStats();
      assert.ok(info.reserveRemaining < expectedTotal - BigInt(gpuWin) - 10_500n, 'GPU shieldKills must proportionally absorb reserve');
      assert.equal(BigInt(st.rocksLeft.live), info.totalAlive);
      assert.equal(BigInt(st.earnedRocks) + BigInt(st.rocksLeft.total), expectedTotal, 'GPU wave kills conservation');
      assert.equal(BigInt(st.combat.bulletKills), 500n);
      assert.equal(BigInt(st.combat.shieldRamKills), BigInt(st.earnedRocks) - 500n);
      assert.equal(scoreCtrl.getScore() - startScore, BigInt(st.earnedRocks) * 250n, 'GPU score conservation');

      scoreCtrl.destroy();
      easyCtrl.destroy();
      ge.destroy();
    } finally {
      if (prevBuf === undefined) delete globalThis.GPUBufferUsage; else globalThis.GPUBufferUsage = prevBuf;
      if (prevTex === undefined) delete globalThis.GPUTextureUsage; else globalThis.GPUTextureUsage = prevTex;
      if (prevShd === undefined) delete globalThis.GPUShaderStage; else globalThis.GPUShaderStage = prevShd;
      if (prevMap === undefined) delete globalThis.GPUMapMode; else globalThis.GPUMapMode = prevMap;
    }
  }
});

test('Calibration & linear scaling: same-wave Physical vs Forced-Reservoir Rocks/s & Points/s + W1M -> W10M -> W40M -> W400M monotonic scaling', async () => {
  const { YaacEngine } = await import('../src/engine.js');
  const { createUnboundedScoreController } = await import('../mods/unbounded-score.js');
  const { createEasyController } = await import('../mods/easy-button.js');
  const assets = await getAssets();

  const makeRng = (seed = 42) => {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  const runCalibrated = (wave, ticks, { threshold = null, windowSize = null, seed = 42 } = {}) => {
    const engine = new YaacEngine(assets, {
      instantTransitions: true,
      ...(seed !== null ? { rng: makeRng(seed) } : {}),
    });
    if (threshold !== null) engine.cpuReservoirThreshold = threshold;
    if (windowSize !== null) engine.cpuReservoirWindow = windowSize;
    const sc = createUnboundedScoreController({ engine, storage: null });
    const ec = createEasyController({ engine });
    sc.startAtWave(wave);
    ec.toggle();
    engine.setAction('shield', true);
    engine.setAction('thrust', true);
    for (let t = 0; t < ticks; t++) {
      engine.setAction('right', (Math.floor(t / 15) % 2) === 0);
      engine.stepTick();
    }
    const st = sc.getStats();
    const out = {
      rocksPerSec: st.rocksPerSec,
      ptsPerSec: Number(st.pacePtsPerMin) / 60,
      earnedRocks: Number(st.earnedRocks),
      resActive: Boolean(st.rocksLeft.reservoirActive),
    };
    ec.destroy();
    sc.destroy();
    return out;
  };

  // (a) Same-wave Physical vs Forced-Reservoir calibration at W200,001 (100,003 roots / 1,000,030 kills)
  const phys200k = runCalibrated(200_001, 180, { seed: 42 });
  const res200k = runCalibrated(200_001, 180, { threshold: 1000, windowSize: 32_768, seed: 42 });
  assert.equal(phys200k.resActive, false);
  assert.equal(res200k.resActive, true);
  const rocksRatio = res200k.rocksPerSec / phys200k.rocksPerSec;
  const ptsRatio = res200k.ptsPerSec / phys200k.ptsPerSec;
  assert.ok(
    rocksRatio >= 0.80 && rocksRatio <= 1.25,
    `W200K Rocks/s ratio=${rocksRatio.toFixed(3)} out of [0.80, 1.25] (phys=${phys200k.rocksPerSec.toFixed(1)}, res=${res200k.rocksPerSec.toFixed(1)})`
  );
  assert.ok(
    ptsRatio >= 0.80 && ptsRatio <= 1.25,
    `W200K Points/s ratio=${ptsRatio.toFixed(3)} out of [0.80, 1.25] (phys=${phys200k.ptsPerSec.toFixed(1)}, res=${res200k.ptsPerSec.toFixed(1)})`
  );

  // (b) Monotonic / linear density scaling across Physical->Reservoir boundary: W1M (2.5M) -> W10M (25M) -> W40M (100M) -> W400M (1B)
  const r1m = runCalibrated(1_000_000, 15, { seed: null });
  const r10m = runCalibrated(10_000_000, 30, { seed: null });
  const r40m = runCalibrated(40_000_000, 30, { seed: null });
  const r400m = runCalibrated(400_000_000, 30, { seed: null });
  assert.equal(r1m.resActive, false);
  assert.equal(r10m.resActive, true);
  assert.equal(r40m.resActive, true);
  assert.equal(r400m.resActive, true);

  assert.ok(r10m.rocksPerSec > r1m.rocksPerSec * 4, `W10M Rocks/s (${r10m.rocksPerSec}) must scale smoothly above W1M (${r1m.rocksPerSec})`);
  assert.ok(r40m.rocksPerSec > r10m.rocksPerSec * 2.5, `W40M Rocks/s (${r40m.rocksPerSec}) must scale above W10M (${r10m.rocksPerSec})`);
  assert.ok(r400m.rocksPerSec > r40m.rocksPerSec * 6, `W400M Rocks/s (${r400m.rocksPerSec}) must scale ~10x above W40M (${r40m.rocksPerSec})`);
  assert.ok(r10m.ptsPerSec > r1m.ptsPerSec * 4);
  assert.ok(r40m.ptsPerSec > r10m.ptsPerSec * 2.5);
  assert.ok(r400m.ptsPerSec > r40m.ptsPerSec * 6);
});
