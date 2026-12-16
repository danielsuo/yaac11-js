/*
 * Opt-in WebGPU (WGSL) Easy-Mode Compute Engine for Y.A.A.C. v1.1.
 *
 * When both EASY mode and GPU (WGSL) are engaged and a hardware WebGPU adapter
 * is available, rocks live 100% in VRAM across ping-pong storage buffers:
 * - spawn_wave.wgsl spawns Wave W rocks directly on the GPU (up to 1M+ rocks)
 * - step_easy.wgsl advances rocks, evaluates Destructo Shield + EASY bullets,
 *   splits killed rocks, emits GPU shrapnel, and runs workgroup shared-memory
 *   tree reductions into carry-safe 64-bit score counters
 * - render_easy.wgsl draws stars, rocks (drawIndirect), shrapnel, bullets, and ship
 * - Double-buffered non-blocking mapAsync syncs 64-byte counters every N ticks
 *   into SCORE+, with immediate flush on wave clear, toggle-off, or Save.
 */

import { DEFAULTS, ROCK_TIERS, VIRTUAL_HEIGHT, VIRTUAL_WIDTH } from '../src/constants.js';
import { unpackRockFrame, unpackRockSize, unpackRockSpin } from '../src/rocks.js';
import {
  DEFAULT_GPU_MOBILE_RESERVOIR_WINDOW,
  DEFAULT_GPU_RESERVOIR_THRESHOLD,
  DEFAULT_GPU_RESERVOIR_WINDOW,
  ROCK_KILLS_PER_TIER,
  RockReservoir,
  toWaveBigInt,
} from './rock-reservoir.js';
import {
  ACTIVE_RANGE_BYTES,
  BUILD_ACTIVE_PREP_WGSL,
  BULLET_DEAD_TABLE_LEN,
  BULLET_GRID_THRESHOLD,
  BULLET_STEP_GRID_U32_OFFSET,
  BULLET_STEP_UNIFORM_BYTES,
  BULLET_STEP_UNIFORM_STRIDE,
  COMPUTE_RASTER_THRESHOLD,
  COMPUTE_RASTER_WGSL,
  COUNTERS_BYTES,
  COUNT_BUCKETS_WGSL,
  DEFAULT_GPU_SPEED,
  DEFAULT_GPU_SYNC_TICKS,
  DESKTOP_MAX_RENDER_ROCKS,
  EASY_ATLAS_H,
  EASY_ATLAS_W,
  EPOCH_REBUILD_UNIFORM_SLOTS,
  EPOCH_REBUILD_UNIFORM_STRIDE,
  FINALIZE_TICK_WGSL,
  FIND_BULLET_WINNERS_WGSL,
  GPU_BUCKET_CELLS,
  GPU_BUCKET_SLOTS,
  GPU_CELL_SLAB_MASK_OFFSET,
  GPU_FIREBALL_CAP,
  GPU_SHRAPNEL_CAP,
  MAX_GPU_BULLETS,
  MAX_GPU_SPEED,
  MOBILE_DEFAULT_GPU_SYNC_TICKS,
  MOBILE_GPU_SHRAPNEL_CAP,
  MOBILE_MAX_RENDER_ROCKS,
  PREFIX_SUM_BUCKETS_WGSL,
  PREPARE_DISPATCH_WGSL,
  REBASE_COMPACT_WGSL,
  RENDER_EASY_WGSL,
  RENDER_GPU_STATE_BYTES,
  RENDER_STAR_U32_OFFSET,
  RENDER_UNIFORM_BYTES,
  REPLENISH_PREPARE_WGSL,
  ROCK_STRIDE_BYTES,
  SCATTER_BUCKETS_WGSL,
  SHRAPNEL_STRIDE_BYTES,
  SPAWN_APPEND_WGSL,
  SPAWN_WAVE_WGSL,
  STEP_EASY_WGSL,
  STEP_EPOCH_MASK_U32_OFFSET,
  STEP_EPOCH_META_U32_OFFSET,
  STEP_SHIP_VULN_U32_OFFSET,
  STEP_UNIFORM_BYTES,
  STEP_UNIFORM_STRIDE,
  TILE32_COLS,
  TILE32_MASK_WORDS,
  TILE32_ROWS,
  buildActiveCellMask800,
  buildBulletBitmaskGrid,
  computeEpochInterval,
  computeEpochRockMaxSpeed,
  computeWaveRockCount,
  createSyncScheduler,
  foldCounterBlock,
  packEasySpriteAtlasRgba,
  packRockSetsRowMasks,
  readPackedRock8,
  sanitizeGpuSpeed,
  sanitizeSyncTicks,
  writePackedRock8,
} from './gpu-easy-shaders.js';

export { STEP_UNIFORM_STRIDE };

const SOFTWARE_ADAPTER_RE = /SwiftShader|llvmpipe|Software|Microsoft Basic Render/i;
const INITIAL_ROCK_CAPACITY = 65536; // 512 KiB per ping-pong buffer at 8 B/rock, grows on demand
const STEP_UNIFORM_BATCH_BYTES = MAX_GPU_SPEED * STEP_UNIFORM_STRIDE; // 4 KiB
const BULLET_STEP_UNIFORM_BATCH_BYTES = MAX_GPU_SPEED * BULLET_STEP_UNIFORM_STRIDE; // ~270 KiB
const SPAWN_UNIFORM_BYTES = 32;
const DISPATCH_ARGS_BYTES = 32;
const PASS_PARAMS_STRIDE = 256;
const COUNTERS_STORAGE_BYTES = 64; // 16 x u32 (first 48B copied to stagingBufs)
const MOBILE_MAX_BIND_BYTES = 96 * 1024 * 1024; // 96 MiB/buffer cap (~12.58M rocks at 8 B/rock)
const DESKTOP_MAX_BIND_BYTES = 1536 * 1024 * 1024; // 1.5 GiB/buffer cap (~201.3M rocks at 8 B/rock)
export const READBACK_MAX_ROCKS = 250000;
export { DESKTOP_MAX_BIND_BYTES, MOBILE_MAX_BIND_BYTES };
const NEAR_WAVE_CLEAR_ROCKS = 64;
const APPROACHING_WAVE_CLEAR_ROCKS = 256;

export function detectMobileDevice(
  win = typeof window !== 'undefined' ? window : null,
  nav = typeof navigator !== 'undefined' ? navigator : null
) {
  try {
    if (win?.matchMedia?.('(pointer: coarse)')?.matches) return true;
    if ((nav?.maxTouchPoints ?? 0) > 0) return true;
    if (win && typeof win.innerWidth === 'number' && win.innerWidth <= 900 && 'ontouchstart' in win) return true;
  } catch {}
  return false;
}

export async function probeWebGPUAvailability(nav = typeof navigator !== 'undefined' ? navigator : null, opts = {}) {
  if (!nav || !nav.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return { supported: false, adapter: null, reason: 'navigator.gpu unavailable' };
  }
  try {
    let adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      adapter = await nav.gpu.requestAdapter();
    }
    if (!adapter) {
      return { supported: false, adapter: null, reason: 'No WebGPU adapter' };
    }

    const info = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo().catch(() => null) : null);
    const desc = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' ');
    const isFallback = Boolean(adapter.isFallbackAdapter || info?.isFallbackAdapter || SOFTWARE_ADAPTER_RE.test(desc));
    if (isFallback && !opts.allowFallback) {
      return { supported: false, adapter: null, reason: desc ? `Software adapter (${desc})` : 'Software fallback adapter', isFallback: true };
    }

    const maxVStorage = adapter.limits?.maxStorageBuffersInVertexStage ?? 0;
    const maxBindSize = adapter.limits?.maxStorageBufferBindingSize ?? 0;
    if (maxVStorage < 2) {
      return { supported: false, adapter: null, reason: `maxStorageBuffersInVertexStage=${maxVStorage} < 2` };
    }
    if (maxBindSize < 32 * 1024 * 1024) {
      return { supported: false, adapter: null, reason: `maxStorageBufferBindingSize=${maxBindSize} < 32 MiB` };
    }

    const isMobile = opts.isMobile ?? detectMobileDevice(typeof window !== 'undefined' ? window : null, nav);
    return {
      supported: true,
      adapter,
      isMobile,
      isFallback: Boolean(isFallback),
      renderer: desc || 'WebGPU Hardware Adapter',
      maxStorageBufferBindingSize: maxBindSize,
      maxBufferSize: adapter.limits?.maxBufferSize ?? maxBindSize,
    };
  } catch (err) {
    return { supported: false, adapter: null, reason: err?.message || 'WebGPU probe failed' };
  }
}

function getPreferredCanvasFormat() {
  if (typeof navigator !== 'undefined' && navigator.gpu?.getPreferredCanvasFormat) {
    return navigator.gpu.getPreferredCanvasFormat();
  }
  return 'bgra8unorm';
}

export class WebGPUEasyEngine {
  constructor({
    canvas,
    assets,
    syncTicks,
    speed = DEFAULT_GPU_SPEED,
    isMobile,
    reservoirThreshold = null,
    reservoirWindow = null,
    onCounterSync,
    onWaveCleared,
    onDeviceLost,
    onOutOfMemory,
  } = {}) {
    this.canvas = canvas || null;
    this.assets = assets || null;
    this._explicitIsMobile = isMobile !== undefined;
    this.isMobile = isMobile === undefined ? detectMobileDevice() : Boolean(isMobile);
    this.shrapnelCap = this.isMobile ? MOBILE_GPU_SHRAPNEL_CAP : GPU_SHRAPNEL_CAP;
    this.maxRenderRocks = this.isMobile ? MOBILE_MAX_RENDER_ROCKS : DESKTOP_MAX_RENDER_ROCKS;
    const initialSync = syncTicks === undefined
      ? (this.isMobile ? MOBILE_DEFAULT_GPU_SYNC_TICKS : DEFAULT_GPU_SYNC_TICKS)
      : syncTicks;

    this.onCounterSync = onCounterSync || null;
    this.onWaveCleared = onWaveCleared || null;
    this.onDeviceLost = onDeviceLost || null;
    this.onOutOfMemory = onOutOfMemory || null;

    this.scheduler = createSyncScheduler({ syncIntervalTicks: initialSync });
    this.speed = sanitizeGpuSpeed(speed, DEFAULT_GPU_SPEED);
    this.nonEasyMode = false;
    this.isFallbackAdapter = false;
    this._lastShipVulnerable = false;
    this.ready = false;
    this.active = false;
    this.destroyed = false;
    this.lost = false;
    this.rendererName = '';

    this.adapter = null;
    this.device = null;
    this.ctx = null;
    this.canvasFormat = 'bgra8unorm';
    this.maxRockCapacity = INITIAL_ROCK_CAPACITY;
    this.rockCapacity = 0;
    this.ping = 0;
    this.currentWave = 1;
    this.lastKnownRocksAlive = 0;
    this.lastKnownTailCount = 0;
    this.lastKnownDeadCount = 0;
    this.materializedTotalKills = 0n;
    this._waveInitialRocks = 0;
    this._lastSyncRocksAlive = 0;
    this._lastSyncKills = 0;
    this._lastSyncAliveDrop = 0;
    this._hasActiveCombat = false;
    this.pendingSyncPromise = null;
    this._syncInFlightPromises = new Set();

    // Pre-allocated typed upload buffers (zero per-tick allocations)
    this._spawnU32 = new Uint32Array(SPAWN_UNIFORM_BYTES / 4);
    this._stepBatchBuf = new ArrayBuffer(STEP_UNIFORM_BATCH_BYTES);
    this._stepBatchU8 = new Uint8Array(this._stepBatchBuf);
    this._stepBatchF32 = new Float32Array(this._stepBatchBuf);
    this._stepBatchU32 = new Uint32Array(this._stepBatchBuf);
    this._bulletStepBatchBuf = new ArrayBuffer(BULLET_STEP_UNIFORM_BATCH_BYTES);
    this._bulletStepBatchU8 = new Uint8Array(this._bulletStepBatchBuf);
    this._bulletStepBatchF32 = new Float32Array(this._bulletStepBatchBuf);
    this._bulletStepBatchU32 = new Uint32Array(this._bulletStepBatchBuf);
    this._stepBulletCount = new Uint16Array(MAX_GPU_SPEED);
    this._renderBuf = new ArrayBuffer(RENDER_UNIFORM_BYTES);
    this._renderF32 = new Float32Array(this._renderBuf);
    this._renderU32 = new Uint32Array(this._renderBuf);
    this._starsPacked = false;
    this._lastStarsRef = null;
    this._frameBatchDepth = 0;
    this._pendingFrameEnc = null;
    this._pendingSyncPlan = null;
    this._pendingSyncPing = 0;
    this._pendingRebuildCount = 0;
    this._dispatchInitU32 = new Uint32Array([0, 0, 1, 0, this.maxRenderRocks >>> 0, 0, 0, 0]);
    this._simStateZeroU32 = new Uint32Array([0, 0, 0, 0]);
    this._simStateSpawnU32 = new Uint32Array([0, 0, 0, 0]);
    this._indirectZeroU32 = new Uint32Array([6, 0, 0, 0]);
    this._indirectZero2U32 = new Uint32Array([6, 0, 0, 0, 6, 0, 0, 0]);
    this._indirectRenderU32 = new Uint32Array([6, 0, 0, 0]);
    this._renderStateInitU32 = new Uint32Array(RENDER_GPU_STATE_BYTES / 4);
    this._compactEpoch = 0;
    this.epochValid = false;
    this.epochDt = 0;
    this.fastRocks = false;
    this.waveMaxHalf = 32;
    this._epochRebuildBatchBuf = new ArrayBuffer(EPOCH_REBUILD_UNIFORM_STRIDE * EPOCH_REBUILD_UNIFORM_SLOTS);
    this._epochRebuildBatchU8 = new Uint8Array(this._epochRebuildBatchBuf);
    this._epochRebuildBatchU32 = new Uint32Array(this._epochRebuildBatchBuf);
    this._epochRebuildBatchF32 = new Float32Array(this._epochRebuildBatchBuf);
    this._activeMaskTmp = new Uint32Array(TILE32_MASK_WORDS);
    this.reservoirThreshold = reservoirThreshold;
    this.reservoirWindow = reservoirWindow;
    this.reservoir = new RockReservoir({
      threshold: reservoirThreshold ?? DEFAULT_GPU_RESERVOIR_THRESHOLD,
      windowSize: reservoirWindow ?? (this.isMobile ? DEFAULT_GPU_MOBILE_RESERVOIR_WINDOW : DEFAULT_GPU_RESERVOIR_WINDOW),
    });
    this._replenishU32 = new Uint32Array(SPAWN_UNIFORM_BYTES / 4);
    this._replenishSerial = 0;
  }

  _resolveGpuReservoirWindow(overrideWin = null) {
    const defaultWin = this.isMobile ? DEFAULT_GPU_MOBILE_RESERVOIR_WINDOW : DEFAULT_GPU_RESERVOIR_WINDOW;
    const clampedDefaultWin = Math.min(defaultWin, Math.max(INITIAL_ROCK_CAPACITY, Math.floor(this.maxRockCapacity * 0.6)));
    if (overrideWin !== undefined && overrideWin !== null) {
      return Math.max(1, Math.min(this.maxRockCapacity, Math.trunc(Number(overrideWin))));
    }
    if (this.reservoirWindow !== null) {
      return Math.max(1, Math.min(this.maxRockCapacity, this.reservoirWindow));
    }
    return clampedDefaultWin;
  }

  setReservoirOptions({ threshold, windowSize } = {}) {
    if (threshold !== undefined) this.reservoirThreshold = threshold;
    if (windowSize !== undefined) this.reservoirWindow = windowSize;
    this.reservoir.configureDefaults({
      threshold: threshold ?? DEFAULT_GPU_RESERVOIR_THRESHOLD,
      windowSize: windowSize ?? (this.isMobile ? DEFAULT_GPU_MOBILE_RESERVOIR_WINDOW : DEFAULT_GPU_RESERVOIR_WINDOW),
    });
  }

  getReservoirInfo() {
    const matAlive = BigInt(Math.max(0, Math.trunc(Number(this.lastKnownRocksAlive) || 0)));
    const matKills = this.materializedTotalKills > matAlive ? this.materializedTotalKills : matAlive;
    return {
      active: this.reservoir.active,
      wave: this.currentWave,
      materializedAlive: this.lastKnownRocksAlive,
      materializedTotalKills: matKills,
      reserveRemaining: this.reservoir.reserveRemaining,
      totalAlive: matAlive + this.reservoir.reserveRemaining,
      totalKillsRemaining: matKills + this.reservoir.reserveRemaining * this.reservoir.perReserveKills,
      threshold: this.reservoir.threshold,
      windowSize: this.reservoir.windowSize,
      babyRocks: this.reservoir.babyRocks,
      fastRocks: this.reservoir.fastRocks,
      justMiners: this.reservoir.justMiners,
      bonusORama: this.reservoir.bonusORama,
      perReserveKills: this.reservoir.perReserveKills,
      totalInitial: this.reservoir.totalInitial,
      replenishedTotal: this.reservoir.replenishedTotal,
      ramKillAccumScaled: this.reservoir.ramKillAccumScaled,
      seed: this.reservoir.seed,
      streamSeq: this.reservoir.streamSeq,
    };
  }

  setSyncTicks(n) {
    return this.scheduler.setIntervalTicks(sanitizeSyncTicks(n));
  }

  getSyncTicks() {
    return this.scheduler.getInterval();
  }

  setSpeed(n) {
    this.speed = sanitizeGpuSpeed(n, this.speed);
    return this.speed;
  }

  getSpeed() {
    return this.speed;
  }

  setNonEasyMode(flag) {
    this.nonEasyMode = Boolean(flag);
    return this.nonEasyMode;
  }

  async init(probeResult = null, opts = {}) {
    if (this.destroyed || this.ready) return this.ready;
    const probe = probeResult || await probeWebGPUAvailability(undefined, opts);
    if (!probe?.supported || !probe.adapter || !this.canvas || !this.assets) {
      return false;
    }

    if (!this._explicitIsMobile && probe.isMobile !== undefined) {
      this.isMobile = Boolean(probe.isMobile);
      this.shrapnelCap = this.isMobile ? MOBILE_GPU_SHRAPNEL_CAP : GPU_SHRAPNEL_CAP;
      this.maxRenderRocks = this.isMobile ? MOBILE_MAX_RENDER_ROCKS : DESKTOP_MAX_RENDER_ROCKS;
      this._dispatchInitU32[4] = this.maxRenderRocks >>> 0;
    }

    try {
      this.adapter = probe.adapter;
      this.isFallbackAdapter = Boolean(probe.isFallback);
      this.rendererName = probe.renderer || 'WebGPU';
      const capLimit = this.isMobile ? MOBILE_MAX_BIND_BYTES : DESKTOP_MAX_BIND_BYTES;
      const adapterBind = probe.maxStorageBufferBindingSize || this.adapter?.limits?.maxStorageBufferBindingSize || 134217728;
      const adapterBuf = probe.maxBufferSize || this.adapter?.limits?.maxBufferSize || adapterBind;
      const wantBuf = Math.min(adapterBuf, capLimit);
      const wantBind = Math.min(adapterBind, wantBuf);

      try {
        this.device = await this.adapter.requestDevice({
          requiredLimits: {
            maxStorageBufferBindingSize: wantBind,
            maxBufferSize: wantBuf,
          },
        });
      } catch {
        this.device = await this.adapter.requestDevice();
      }
      if (!this.device) return false;

      const devBind = this.device.limits?.maxStorageBufferBindingSize || 134217728;
      const devBuf = this.device.limits?.maxBufferSize || devBind;
      const deviceBindLimit = Math.min(devBind, devBuf, capLimit);
      this.maxRockCapacity = Math.max(INITIAL_ROCK_CAPACITY, Math.floor(deviceBindLimit / ROCK_STRIDE_BYTES));

      this.device.lost.then((info) => {
        if (this.destroyed) return;
        this.lost = true;
        this.ready = false;
        this.active = false;
        if (this.canvas) this.canvas.hidden = true;
        if (typeof this.onDeviceLost === 'function') {
          this.onDeviceLost(info);
        }
      });

      this.ctx = this.canvas.getContext('webgpu');
      if (!this.ctx) {
        this.destroy();
        return false;
      }
      this.canvasFormat = getPreferredCanvasFormat();
      this.ctx.configure({
        device: this.device,
        format: this.canvasFormat,
        alphaMode: 'opaque',
      });

      await this._buildResourcesAndPipelines();
      this.ready = true;
      return true;
    } catch {
      this.destroy();
      return false;
    }
  }

  async _buildResourcesAndPipelines() {
    const dev = this.device;
    const GPUBuf = globalThis.GPUBufferUsage;
    const GPUTex = globalThis.GPUTextureUsage;
    const GPUShd = globalThis.GPUShaderStage;

    // Atlas texture (1024 x 2328 RGBA8)
    const atlas = packEasySpriteAtlasRgba(this.assets);
    this.atlasTex = dev.createTexture({
      size: [EASY_ATLAS_W, EASY_ATLAS_H, 1],
      format: 'rgba8unorm',
      usage: GPUTex.TEXTURE_BINDING | GPUTex.COPY_DST,
    });
    dev.queue.writeTexture(
      { texture: this.atlasTex },
      atlas.data,
      { bytesPerRow: EASY_ATLAS_W * 4, rowsPerImage: EASY_ATLAS_H },
      [EASY_ATLAS_W, EASY_ATLAS_H, 1]
    );
    this.atlasSampler = dev.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });

    // Depth texture (500 x 400 depth32float) for front-to-back Early-Z occlusion
    this.depthTex = dev.createTexture({
      size: [VIRTUAL_WIDTH, VIRTUAL_HEIGHT, 1],
      format: 'depth32float',
      usage: GPUTex.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTex.createView();

    // Compute-rasterized rock canvas texture (500 x 400 RGBA8) + 1-bit sprite row-mask buffer (512 KiB)
    this.rockRasterTex = dev.createTexture({
      size: [VIRTUAL_WIDTH, VIRTUAL_HEIGHT, 1],
      format: 'rgba8unorm',
      usage: GPUTex.TEXTURE_BINDING | (GPUTex.STORAGE_BINDING ?? 8),
    });
    this.rockRasterView = this.rockRasterTex.createView();
    const rowMasksU32 = packRockSetsRowMasks(this.assets?.rockSets);
    this.rockRowMasksBuf = dev.createBuffer({
      size: rowMasksU32.byteLength,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    dev.queue.writeBuffer(this.rockRowMasksBuf, 0, rowMasksU32);

    // Fixed-size buffers
    this.spawnUniformBuf = dev.createBuffer({ size: SPAWN_UNIFORM_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    this.replenishUniformBuf = dev.createBuffer({ size: SPAWN_UNIFORM_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    this.replenishScratchBuf = dev.createBuffer({ size: 16, usage: GPUBuf.STORAGE | GPUBuf.COPY_DST });
    this.stepUniformBuf = dev.createBuffer({ size: STEP_UNIFORM_BATCH_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    this.bulletStepUniformBuf = dev.createBuffer({ size: BULLET_STEP_UNIFORM_BATCH_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    this.renderUniformBuf = dev.createBuffer({ size: RENDER_UNIFORM_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    this.epochRebuildUniformBuf = dev.createBuffer({
      size: EPOCH_REBUILD_UNIFORM_STRIDE * EPOCH_REBUILD_UNIFORM_SLOTS,
      usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST,
    });

    this.passParamsBuf = dev.createBuffer({ size: PASS_PARAMS_STRIDE * 6, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    const passData = new Uint32Array((PASS_PARAMS_STRIDE * 6) / 4);
    for (let k = 0; k < 6; k++) passData[(k * PASS_PARAMS_STRIDE) / 4] = k;
    dev.queue.writeBuffer(this.passParamsBuf, 0, passData);

    this.countersBuf = dev.createBuffer({
      size: COUNTERS_STORAGE_BYTES,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_SRC | GPUBuf.COPY_DST,
    });
    this.countBufs = [
      dev.createBuffer({ size: 16, usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_SRC | GPUBuf.COPY_DST }),
      dev.createBuffer({ size: 16, usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_SRC | GPUBuf.COPY_DST }),
    ];
    this.renderIndirectBuf = dev.createBuffer({
      size: 16,
      usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_DST,
    });
    this.shrapnelIndirectBuf = dev.createBuffer({
      size: 32,
      usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_DST,
    });
    this.renderGpuStateBuf = dev.createBuffer({
      size: RENDER_GPU_STATE_BYTES,
      usage: GPUBuf.STORAGE | GPUBuf.UNIFORM | GPUBuf.COPY_DST,
    });
    this.dispatchArgsBuf = dev.createBuffer({
      size: DISPATCH_ARGS_BYTES,
      usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_DST,
    });
    this.activeDispatchArgsBuf = dev.createBuffer({
      size: DISPATCH_ARGS_BYTES,
      usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_DST,
    });
    this.slabCellCountsBuf = dev.createBuffer({
      size: GPU_BUCKET_SLOTS * 4,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    this.slabCellStartBuf = dev.createBuffer({
      size: (GPU_CELL_SLAB_MASK_OFFSET + GPU_BUCKET_CELLS) * 4,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    this.slabCellWriteBuf = dev.createBuffer({
      size: GPU_BUCKET_SLOTS * 4,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    this.activeRangesBuf = dev.createBuffer({
      size: (GPU_BUCKET_SLOTS + 1) * ACTIVE_RANGE_BYTES,
      usage: GPUBuf.STORAGE,
    });
    this.bulletDeadIdBuf = dev.createBuffer({
      size: (BULLET_DEAD_TABLE_LEN + MAX_GPU_BULLETS) * 4,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    this.shrapnelBuf = dev.createBuffer({
      size: (this.shrapnelCap + GPU_FIREBALL_CAP) * SHRAPNEL_STRIDE_BYTES,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    this.stagingBufs = [
      dev.createBuffer({ size: COUNTERS_BYTES, usage: GPUBuf.MAP_READ | GPUBuf.COPY_DST }),
      dev.createBuffer({ size: COUNTERS_BYTES, usage: GPUBuf.MAP_READ | GPUBuf.COPY_DST }),
    ];

    // Pipelines (compiled asynchronously so Dawn/Tint validation errors abort init cleanly)
    const [
      prepareMod,
      rebaseCompactMod,
      countBucketsMod,
      prefixSumBucketsMod,
      scatterBucketsMod,
      activePrepMod,
      findWinnersMod,
      computeRasterMod,
      finalizeMod,
      spawnMod,
      replenishPrepareMod,
      spawnAppendMod,
      stepMod,
      renderMod,
    ] = [
      dev.createShaderModule({ code: PREPARE_DISPATCH_WGSL }),
      dev.createShaderModule({ code: REBASE_COMPACT_WGSL }),
      dev.createShaderModule({ code: COUNT_BUCKETS_WGSL }),
      dev.createShaderModule({ code: PREFIX_SUM_BUCKETS_WGSL }),
      dev.createShaderModule({ code: SCATTER_BUCKETS_WGSL }),
      dev.createShaderModule({ code: BUILD_ACTIVE_PREP_WGSL }),
      dev.createShaderModule({ code: FIND_BULLET_WINNERS_WGSL }),
      dev.createShaderModule({ code: COMPUTE_RASTER_WGSL }),
      dev.createShaderModule({ code: FINALIZE_TICK_WGSL }),
      dev.createShaderModule({ code: SPAWN_WAVE_WGSL }),
      dev.createShaderModule({ code: REPLENISH_PREPARE_WGSL }),
      dev.createShaderModule({ code: SPAWN_APPEND_WGSL }),
      dev.createShaderModule({ code: STEP_EASY_WGSL }),
      dev.createShaderModule({ code: RENDER_EASY_WGSL }),
    ];
    for (const mod of [
      prepareMod,
      rebaseCompactMod,
      countBucketsMod,
      prefixSumBucketsMod,
      scatterBucketsMod,
      activePrepMod,
      findWinnersMod,
      computeRasterMod,
      finalizeMod,
      spawnMod,
      replenishPrepareMod,
      spawnAppendMod,
      stepMod,
      renderMod,
    ]) {
      if (typeof mod.getCompilationInfo === 'function') {
        const info = await mod.getCompilationInfo();
        if (info?.messages?.some((m) => m.type === 'error')) {
          throw new Error(info.messages.map((m) => m.message).join('; '));
        }
      }
    }

    this.prepareLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.preparePipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.prepareLayout] }),
      compute: { module: prepareMod, entryPoint: 'main' },
    });

    this.rebaseCompactLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
      ],
    });
    this.rebaseCompactPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.rebaseCompactLayout] }),
      compute: { module: rebaseCompactMod, entryPoint: 'main' },
    });

    this.countBucketsLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
      ],
    });
    this.countBucketsPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.countBucketsLayout] }),
      compute: { module: countBucketsMod, entryPoint: 'main' },
    });

    this.prefixSumBucketsLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.prefixSumBucketsPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.prefixSumBucketsLayout] }),
      compute: { module: prefixSumBucketsMod, entryPoint: 'main' },
    });

    this.scatterBucketsLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
      ],
    });
    this.scatterBucketsPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.scatterBucketsLayout] }),
      compute: { module: scatterBucketsMod, entryPoint: 'main' },
    });

    this.activePrepLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: STEP_UNIFORM_BYTES } },
        { binding: 5, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.activePrepPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.activePrepLayout] }),
      compute: { module: activePrepMod, entryPoint: 'main' },
    });

    this.bulletStepLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: BULLET_STEP_UNIFORM_BYTES } },
      ],
    });
    this.bulletStepBindGroup = dev.createBindGroup({
      layout: this.bulletStepLayout,
      entries: [{ binding: 0, resource: { buffer: this.bulletStepUniformBuf, offset: 0, size: BULLET_STEP_UNIFORM_BYTES } }],
    });

    this.findWinnersLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: STEP_UNIFORM_BYTES } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.findWinnersPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.findWinnersLayout, this.bulletStepLayout] }),
      compute: { module: findWinnersMod, entryPoint: 'main' },
    });

    this.computeRasterLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShd.COMPUTE, texture: {} },
        { binding: 6, visibility: GPUShd.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
        { binding: 7, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.computeRasterPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.computeRasterLayout] }),
      compute: { module: computeRasterMod, entryPoint: 'main' },
    });

    this.finalizeLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: STEP_UNIFORM_BYTES } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.finalizePipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.finalizeLayout, this.bulletStepLayout] }),
      compute: { module: finalizeMod, entryPoint: 'main' },
    });

    this.spawnLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.spawnPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.spawnLayout] }),
      compute: { module: spawnMod, entryPoint: 'main' },
    });

    this.replenishPrepareLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.replenishPreparePipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.replenishPrepareLayout] }),
      compute: { module: replenishPrepareMod, entryPoint: 'main' },
    });
    this.replenishPrepareBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.replenishPrepareLayout,
      entries: [
        { binding: 0, resource: { buffer: this.replenishUniformBuf } },
        { binding: 1, resource: { buffer: this.countBufs[p] } },
        { binding: 2, resource: { buffer: this.dispatchArgsBuf } },
        { binding: 3, resource: { buffer: this.replenishScratchBuf } },
        { binding: 4, resource: { buffer: this.countersBuf } },
      ],
    }));

    this.spawnAppendLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.spawnAppendPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.spawnAppendLayout] }),
      compute: { module: spawnAppendMod, entryPoint: 'main' },
    });

    this.stepLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: STEP_UNIFORM_BYTES } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 8, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.stepPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.stepLayout, this.bulletStepLayout] }),
      compute: { module: stepMod, entryPoint: 'main' },
    });

    // <= 2 vertex storage bindings (rocks + shrapnel) so Android Vulkan/WebGPU devices unlock!
    this.renderLayout0 = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShd.VERTEX, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShd.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShd.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShd.FRAGMENT, sampler: {} },
        { binding: 5, visibility: GPUShd.FRAGMENT, texture: {} },
        { binding: 6, visibility: GPUShd.FRAGMENT, texture: {} },
      ],
    });
    this.renderLayout1 = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.VERTEX, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
      ],
    });
    this.renderPipeline = await dev.createRenderPipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.renderLayout0, this.renderLayout1] }),
      vertex: { module: renderMod, entryPoint: 'vs_main' },
      fragment: {
        module: renderMod,
        entryPoint: 'fs_main',
        targets: [{ format: this.canvasFormat }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });

    this.renderPassBindGroup = dev.createBindGroup({
      layout: this.renderLayout1,
      entries: [{ binding: 0, resource: { buffer: this.passParamsBuf, offset: 0, size: 16 } }],
    });

    this._ensureRockCapacity(INITIAL_ROCK_CAPACITY);
  }

  _ensureRockCapacity(neededRocks) {
    if (neededRocks > this.maxRockCapacity) return false;
    const dev = this.device;
    const targetCap = Math.min(
      this.maxRockCapacity,
      Math.max(INITIAL_ROCK_CAPACITY, neededRocks)
    );
    if (this.rockBufs && targetCap <= this.rockCapacity) return true;
    this._flushPendingFrameEncoder();

    const oldBufs = this.rockBufs;
    const oldBucketBuf = this.bucketRockIdsBuf;
    const bytes = targetCap * ROCK_STRIDE_BYTES;
    const idBytes = targetCap * 4;
    const GPUBuf = globalThis.GPUBufferUsage;
    let nextBuf0 = null;
    let nextBuf1 = null;
    let nextBucketIds = null;
    try {
      nextBuf0 = dev.createBuffer({ size: bytes, usage: GPUBuf.STORAGE | GPUBuf.COPY_SRC | GPUBuf.COPY_DST });
      nextBuf1 = dev.createBuffer({ size: bytes, usage: GPUBuf.STORAGE | GPUBuf.COPY_SRC | GPUBuf.COPY_DST });
      nextBucketIds = dev.createBuffer({ size: idBytes, usage: GPUBuf.STORAGE });
    } catch (err) {
      try { nextBuf0?.destroy(); } catch {}
      try { nextBuf1?.destroy(); } catch {}
      try { nextBucketIds?.destroy(); } catch {}
      const fallbackCap = this.rockCapacity > 0
        ? this.rockCapacity
        : Math.max(INITIAL_ROCK_CAPACITY, Math.floor(targetCap / 2));
      this.maxRockCapacity = Math.min(this.maxRockCapacity, fallbackCap);
      if (typeof this.onOutOfMemory === 'function') {
        this.onOutOfMemory({ error: err, neededRocks: targetCap, maxRockCapacity: this.maxRockCapacity });
      }
      return false;
    }

    if (oldBufs && this.rockCapacity > 0) {
      const oldBytes = this.rockCapacity * ROCK_STRIDE_BYTES;
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(oldBufs[0], 0, nextBuf0, 0, oldBytes);
      enc.copyBufferToBuffer(oldBufs[1], 0, nextBuf1, 0, oldBytes);
      dev.queue.submit([enc.finish()]);
      oldBufs[0].destroy();
      oldBufs[1].destroy();
    }
    if (oldBucketBuf) {
      try { oldBucketBuf.destroy(); } catch {}
    }

    this.rockBufs = [nextBuf0, nextBuf1];
    this.bucketRockIdsBuf = nextBucketIds;
    this.rockCapacity = targetCap;
    this.epochValid = false;

    this._dispatchInitU32[3] = targetCap >>> 0;
    this._dispatchInitU32[4] = this.maxRenderRocks >>> 0;
    dev.queue.writeBuffer(this.dispatchArgsBuf, 0, this._dispatchInitU32);

    this.prepareBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.prepareLayout,
      entries: [
        { binding: 0, resource: { buffer: this.countBufs[p] } },
        { binding: 1, resource: { buffer: this.dispatchArgsBuf } },
      ],
    }));

    this.rebaseCompactBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.rebaseCompactLayout,
      entries: [
        { binding: 0, resource: { buffer: this.rockBufs[p] } },
        { binding: 1, resource: { buffer: this.rockBufs[p ^ 1] } },
        { binding: 2, resource: { buffer: this.countBufs[p] } },
        { binding: 3, resource: { buffer: this.countBufs[p ^ 1] } },
        { binding: 4, resource: { buffer: this.dispatchArgsBuf } },
        { binding: 5, resource: { buffer: this.epochRebuildUniformBuf, offset: 0, size: 32 } },
      ],
    }));

    this.countBucketsBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.countBucketsLayout,
      entries: [
        { binding: 0, resource: { buffer: this.rockBufs[p] } },
        { binding: 1, resource: { buffer: this.countBufs[p] } },
        { binding: 2, resource: { buffer: this.dispatchArgsBuf } },
        { binding: 3, resource: { buffer: this.slabCellCountsBuf } },
        { binding: 4, resource: { buffer: this.epochRebuildUniformBuf, offset: 0, size: 32 } },
      ],
    }));

    this.prefixSumBucketsBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.prefixSumBucketsLayout,
      entries: [
        { binding: 0, resource: { buffer: this.slabCellCountsBuf } },
        { binding: 1, resource: { buffer: this.slabCellStartBuf } },
        { binding: 2, resource: { buffer: this.slabCellWriteBuf } },
        { binding: 3, resource: { buffer: this.countBufs[p] } },
      ],
    }));

    this.scatterBucketsBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.scatterBucketsLayout,
      entries: [
        { binding: 0, resource: { buffer: this.rockBufs[p] } },
        { binding: 1, resource: { buffer: this.countBufs[p] } },
        { binding: 2, resource: { buffer: this.dispatchArgsBuf } },
        { binding: 3, resource: { buffer: this.slabCellWriteBuf } },
        { binding: 4, resource: { buffer: this.bucketRockIdsBuf } },
        { binding: 5, resource: { buffer: this.epochRebuildUniformBuf, offset: 0, size: 32 } },
      ],
    }));

    this.activePrepBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.activePrepLayout,
      entries: [
        { binding: 0, resource: { buffer: this.countBufs[p] } },
        { binding: 1, resource: { buffer: this.slabCellStartBuf } },
        { binding: 2, resource: { buffer: this.activeRangesBuf } },
        { binding: 3, resource: { buffer: this.activeDispatchArgsBuf } },
        { binding: 4, resource: { buffer: this.stepUniformBuf, offset: 0, size: STEP_UNIFORM_BYTES } },
        { binding: 5, resource: { buffer: this.bulletDeadIdBuf, offset: BULLET_DEAD_TABLE_LEN * 4, size: MAX_GPU_BULLETS * 4 } },
      ],
    }));

    this.findWinnersBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.findWinnersLayout,
      entries: [
        { binding: 0, resource: { buffer: this.stepUniformBuf, offset: 0, size: STEP_UNIFORM_BYTES } },
        { binding: 1, resource: { buffer: this.rockBufs[p] } },
        { binding: 2, resource: { buffer: this.activeRangesBuf } },
        { binding: 3, resource: { buffer: this.activeDispatchArgsBuf } },
        { binding: 4, resource: { buffer: this.bucketRockIdsBuf } },
        { binding: 5, resource: { buffer: this.bulletDeadIdBuf } },
      ],
    }));

    this.computeRasterBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.computeRasterLayout,
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.countBufs[p] } },
        { binding: 2, resource: { buffer: this.rockBufs[p] } },
        { binding: 3, resource: { buffer: this.slabCellStartBuf } },
        { binding: 4, resource: { buffer: this.bucketRockIdsBuf } },
        { binding: 5, resource: this.atlasTex.createView() },
        { binding: 6, resource: this.rockRasterView },
        { binding: 7, resource: { buffer: this.rockRowMasksBuf } },
      ],
    }));

    this.finalizeBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.finalizeLayout,
      entries: [
        { binding: 0, resource: { buffer: this.countBufs[p] } },
        { binding: 1, resource: { buffer: this.dispatchArgsBuf } },
        { binding: 2, resource: { buffer: this.stepUniformBuf, offset: 0, size: STEP_UNIFORM_BYTES } },
        { binding: 3, resource: { buffer: this.bulletDeadIdBuf } },
        { binding: 4, resource: { buffer: this.countersBuf } },
        { binding: 5, resource: { buffer: this.renderIndirectBuf } },
        { binding: 6, resource: { buffer: this.shrapnelIndirectBuf } },
        { binding: 7, resource: { buffer: this.renderGpuStateBuf } },
      ],
    }));

    this.spawnBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.spawnLayout,
      entries: [
        { binding: 0, resource: { buffer: this.spawnUniformBuf } },
        { binding: 1, resource: { buffer: this.rockBufs[p] } },
      ],
    }));

    if (this.spawnAppendLayout) {
      this.spawnAppendBindGroups = [0, 1].map((p) => dev.createBindGroup({
        layout: this.spawnAppendLayout,
        entries: [
          { binding: 0, resource: { buffer: this.replenishUniformBuf } },
          { binding: 1, resource: { buffer: this.replenishScratchBuf } },
          { binding: 2, resource: { buffer: this.rockBufs[p] } },
        ],
      }));
    }

    this.stepBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.stepLayout,
      entries: [
        { binding: 0, resource: { buffer: this.stepUniformBuf, offset: 0, size: STEP_UNIFORM_BYTES } },
        { binding: 1, resource: { buffer: this.rockBufs[p] } },
        { binding: 2, resource: { buffer: this.countBufs[p] } },
        { binding: 3, resource: { buffer: this.countersBuf } },
        { binding: 4, resource: { buffer: this.bulletDeadIdBuf } },
        { binding: 5, resource: { buffer: this.shrapnelBuf } },
        { binding: 6, resource: { buffer: this.activeRangesBuf } },
        { binding: 7, resource: { buffer: this.activeDispatchArgsBuf } },
        { binding: 8, resource: { buffer: this.bucketRockIdsBuf } },
      ],
    }));

    this.renderBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.renderLayout0,
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.renderGpuStateBuf } },
        { binding: 2, resource: { buffer: this.rockBufs[p] } },
        { binding: 3, resource: { buffer: this.shrapnelBuf } },
        { binding: 4, resource: this.atlasSampler },
        { binding: 5, resource: this.atlasTex.createView() },
        { binding: 6, resource: this.rockRasterView },
      ],
    }));

    return true;
  }

  beginFrame() {
    if (!this.ready || this.lost || this.destroyed || !this.active) return;
    this._frameBatchDepth += 1;
  }

  endFrame() {
    if (this._frameBatchDepth > 0) {
      this._frameBatchDepth -= 1;
    }
    if (this._frameBatchDepth === 0) {
      this._flushPendingFrameEncoder();
    }
  }

  _acquireFrameEncoder() {
    if (this._frameBatchDepth > 0) {
      if (!this._pendingFrameEnc) {
        this._pendingFrameEnc = this.device.createCommandEncoder();
      }
      return { enc: this._pendingFrameEnc, shared: true };
    }
    return { enc: this.device.createCommandEncoder(), shared: false };
  }

  _flushPendingFrameEncoder() {
    const enc = this._pendingFrameEnc;
    const plan = this._pendingSyncPlan;
    const ping = this._pendingSyncPing;
    this._pendingFrameEnc = null;
    this._pendingSyncPlan = null;
    this._pendingSyncPing = 0;
    this._pendingRebuildCount = 0;
    if (!enc) return;
    if (this.destroyed || this.lost || !this.device) return;
    if (plan && plan.shouldSync) {
      this._scheduleStagingSync(enc, plan.slot, plan.waveToken, ping);
    } else {
      this.device.queue.submit([enc.finish()]);
    }
  }

  _resetGpuBuffersForWave(count) {
    this._flushPendingFrameEncoder();
    const dev = this.device;
    this.ping = 0;
    this._compactEpoch = (this._compactEpoch + 1) >>> 0;
    this.epochValid = false;
    this.epochDt = 0;
    this.fastRocks = this.reservoir.active ? this.reservoir.fastRocks : ((this.currentWave % 3) === 0);
    this.scheduler.onWaveReset();
    this._replenishSerial = 0;
    const alive = count >>> 0;
    const renderCount = Math.min(alive, this.maxRenderRocks) >>> 0;
    this.lastKnownRocksAlive = alive;
    this.lastKnownTailCount = alive;
    this.lastKnownDeadCount = 0;
    this._waveInitialRocks = alive;
    this._lastSyncRocksAlive = alive;
    this._lastSyncKills = 0;
    this._lastSyncAliveDrop = 0;
    this._hasActiveCombat = false;

    this._simStateSpawnU32[0] = 0;
    this._simStateSpawnU32[1] = alive;
    this._simStateSpawnU32[2] = alive;
    this._simStateSpawnU32[3] = 0;
    dev.queue.writeBuffer(this.countBufs[0], 0, this._simStateSpawnU32);
    dev.queue.writeBuffer(this.countBufs[1], 0, this._simStateZeroU32);

    this._indirectRenderU32[0] = 6;
    this._indirectRenderU32[1] = renderCount;
    this._indirectRenderU32[2] = 0;
    this._indirectRenderU32[3] = 0;
    dev.queue.writeBuffer(this.renderIndirectBuf, 0, this._indirectRenderU32);
    dev.queue.writeBuffer(this.shrapnelIndirectBuf, 0, this._indirectZero2U32);

    this._renderStateInitU32.fill(0);
    this._renderStateInitU32[0] = alive;
    this._renderStateInitU32[1] = renderCount;
    dev.queue.writeBuffer(this.renderGpuStateBuf, 0, this._renderStateInitU32);

    const enc = dev.createCommandEncoder();
    enc.clearBuffer(this.countersBuf, 0, COUNTERS_STORAGE_BYTES);
    enc.clearBuffer(this.bulletDeadIdBuf, 0, BULLET_DEAD_TABLE_LEN * 4);
    enc.clearBuffer(this.shrapnelBuf, 0, (this.shrapnelCap + GPU_FIREBALL_CAP) * SHRAPNEL_STRIDE_BYTES);
    dev.queue.submit([enc.finish()]);
  }

  spawnWave(waveNum, seed = 1, opts = {}) {
    if (!this.ready || this.lost || this.destroyed) return false;
    const wBig = toWaveBigInt(waveNum);
    const wave = wBig <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(wBig) : Number(wBig & 0xffffffffn);
    const gpuThreshold = opts.reservoirThreshold !== undefined && opts.reservoirThreshold !== null
      ? opts.reservoirThreshold
      : (this.reservoirThreshold !== null ? this.reservoirThreshold : Math.min(this.maxRockCapacity, DEFAULT_GPU_RESERVOIR_THRESHOLD));
    const gpuWindow = this._resolveGpuReservoirWindow(opts.reservoirWindow);

    const resPlan = this.reservoir.initWave(wBig, {
      threshold: gpuThreshold,
      windowSize: gpuWindow,
      seed,
      reserveRemaining: opts.reserveRemaining,
      streamSeq: opts.streamSeq,
      initialMaterialized: opts.initialMaterialized,
    });
    const count = resPlan.initialSpawnCount;
    if (!resPlan.active && count > this.maxRockCapacity) {
      this.reservoir.reset();
      return false;
    }

    const headroom = Math.min(Math.max(16384, Math.floor(count * 0.25)), 262144);
    const desiredCap = Math.min(this.maxRockCapacity, count + headroom);
    if (!this._ensureRockCapacity(desiredCap)) {
      if (desiredCap <= count || !this._ensureRockCapacity(count)) {
        this.reservoir.reset();
        return false;
      }
    }

    this.currentWave = wave;
    const babyRocks = this.reservoir.babyRocks;
    const fastRocks = this.reservoir.fastRocks;
    this.waveMaxHalf = babyRocks ? 12 : 32;
    this._resetGpuBuffersForWave(count);
    this.materializedTotalKills = BigInt(count) * this.reservoir.perReserveKills;

    const dev = this.device;
    this._spawnU32[0] = Number(wBig & 0xffffffffn) >>> 0;
    this._spawnU32[1] = count >>> 0;
    this._spawnU32[2] = fastRocks ? 1 : 0;
    this._spawnU32[3] = babyRocks ? 1 : 0;
    this._spawnU32[4] = seed >>> 0;
    this._spawnU32[5] = 0;
    this._spawnU32[6] = 0;
    this._spawnU32[7] = 0;
    dev.queue.writeBuffer(this.spawnUniformBuf, 0, this._spawnU32);

    const totalWgs = Math.ceil(count / 256);
    const wx = Math.min(totalWgs, 65535);
    const wy = totalWgs > 0 ? Math.ceil(totalWgs / wx) : 0;
    if (wx > 0 && wy > 0) {
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.spawnPipeline);
      pass.setBindGroup(0, this.spawnBindGroups[0]);
      pass.dispatchWorkgroups(wx, wy, 1);
      pass.end();
      dev.queue.submit([enc.finish()]);
    }
    return true;
  }

  uploadFromRocks(rocks, waveNum, opts = {}) {
    if (!this.ready || this.lost || this.destroyed) return false;
    const pool = (rocks && rocks.isRockPool && rocks._pool) ? rocks._pool : null;
    let count = 0;
    let alive = null;
    if (pool) {
      const len = pool.length;
      const packed = pool.packed;
      const noOverflow = pool.overflow === null;
      for (let i = 0; i < len; i++) {
        if (noOverflow ? packed[i] >= 0 : !pool.isDead(i)) count++;
      }
    } else {
      const list = Array.isArray(rocks) ? rocks : [];
      alive = [];
      for (let i = 0; i < list.length; i++) {
        const r = list[i];
        if (r && !r.dead) alive.push(r);
      }
      count = alive.length;
    }
    if (count > this.maxRockCapacity) {
      this.reservoir.reset();
      return false;
    }
    const hasIncomingRes = Boolean(opts.reservoirState && opts.reservoirState.active);
    const gpuWindow = this._resolveGpuReservoirWindow();
    const targetCount = hasIncomingRes ? Math.min(this.maxRockCapacity, Math.max(count, gpuWindow)) : count;
    const headroom = Math.min(Math.max(16384, Math.floor(targetCount * 0.25)), 262144);
    const desiredCap = Math.min(this.maxRockCapacity, targetCount + headroom);
    if (!this._ensureRockCapacity(desiredCap)) {
      if (desiredCap <= count || !this._ensureRockCapacity(count)) {
        this.reservoir.reset();
        return false;
      }
    }
    if (hasIncomingRes) {
      this.reservoir.restore(opts.reservoirState);
      this.reservoir.windowSize = Math.max(1, Math.min(gpuWindow, this.rockCapacity));
    } else {
      this.reservoir.reset();
    }

    this.currentWave = Math.max(1, Math.trunc(Number(waveNum) || 1)) >>> 0;
    let maxSz = 0;
    let matTotalKills = 0n;
    if (pool) {
      const len = pool.length;
      const packed = pool.packed;
      const noOverflow = pool.overflow === null;
      for (let i = 0; i < len; i++) {
        if (noOverflow) {
          const p = packed[i];
          if (p < 0) continue;
          const sz = unpackRockSize(p);
          if (sz > maxSz) maxSz = sz;
          matTotalKills += ROCK_KILLS_PER_TIER[sz] || 1n;
        } else {
          if (pool.isDead(i)) continue;
          const sz = pool.getSize(i);
          if (sz > maxSz) maxSz = sz;
          matTotalKills += ROCK_KILLS_PER_TIER[sz] || 1n;
        }
      }
    } else {
      for (let i = 0; i < count; i++) {
        const sz = alive[i].size || 24;
        if (sz > maxSz) maxSz = sz;
        matTotalKills += ROCK_KILLS_PER_TIER[sz] || 1n;
      }
    }
    this.waveMaxHalf = maxSz > 0 ? (maxSz >> 1) : 32;
    this._resetGpuBuffersForWave(count);
    this.materializedTotalKills = matTotalKills;

    if (count > 0) {
      const buf = new ArrayBuffer(count * ROCK_STRIDE_BYTES);
      const u32 = new Uint32Array(buf);
      if (pool) {
        const len = pool.length;
        const xArr = pool.x;
        const yArr = pool.y;
        const vxArr = pool.vx;
        const vyArr = pool.vy;
        const packed = pool.packed;
        const noOverflow = pool.overflow === null;
        let w = 0;
        for (let i = 0; i < len; i++) {
          if (noOverflow) {
            const p = packed[i];
            if (p < 0) continue;
            writePackedRock8(
              u32,
              w,
              xArr[i],
              yArr[i],
              vxArr[i],
              vyArr[i],
              unpackRockSize(p),
              unpackRockFrame(p),
              unpackRockSpin(p)
            );
            w++;
          } else {
            if (pool.isDead(i)) continue;
            writePackedRock8(
              u32,
              w,
              xArr[i],
              yArr[i],
              vxArr[i],
              vyArr[i],
              pool.getSize(i),
              pool.getFrame(i),
              pool.getSpin(i)
            );
            w++;
          }
        }
      } else {
        for (let i = 0; i < count; i++) {
          const r = alive[i];
          writePackedRock8(
            u32,
            i,
            r.x,
            r.y,
            r.vx,
            r.vy,
            r.size,
            r.frame,
            r.spin | 0
          );
        }
      }
      this.device.queue.writeBuffer(this.rockBufs[0], 0, buf);
    }
    return true;
  }

  _packEpochMetaAndMaskAt(u, wordOff, s, bullets, start, bcount, epochDt = null, fireballEnabled = 0, shipVulnerable = false) {
    const dt = epochDt === null ? ((this.epochDt || 0) + 1) : epochDt;
    const maxHalf = this.waveMaxHalf || 32;
    const maxRad = maxHalf <= 12 ? 11 : (maxHalf <= 16 ? 14 : (maxHalf <= 24 ? 21 : 28));
    u[wordOff + STEP_EPOCH_META_U32_OFFSET] = dt >>> 0;
    u[wordOff + STEP_EPOCH_META_U32_OFFSET + 1] = this.fastRocks ? 1 : 0;
    u[wordOff + STEP_EPOCH_META_U32_OFFSET + 2] = maxHalf >>> 0;
    u[wordOff + STEP_EPOCH_META_U32_OFFSET + 3] = fireballEnabled >>> 0;

    buildActiveCellMask800(this._activeMaskTmp, {
      bullets,
      bulletStart: start,
      bulletCount: bcount,
      ship: s ? { x: s.x, y: s.y, width: 32, height: 32, radius: 15, alive: s.alive !== false } : null,
      includeShip: Boolean(s && s.alive !== false && (s.shieldOn || shipVulnerable)),
      tick: 1,
      respawnEndTick: 0,
      dt,
      fastRocks: this.fastRocks,
      maxRockRadius: maxRad,
      maxHalfSize: maxHalf,
    });
    for (let w = 0; w < TILE32_MASK_WORDS; w++) {
      u[wordOff + STEP_EPOCH_MASK_U32_OFFSET + w] = this._activeMaskTmp[w] >>> 0;
    }
    u[wordOff + STEP_SHIP_VULN_U32_OFFSET] = shipVulnerable ? 1 : 0;
    u[wordOff + STEP_EPOCH_MASK_U32_OFFSET + 26] = 0;
    u[wordOff + STEP_EPOCH_MASK_U32_OFFSET + 27] = 0;
  }

  _packStepUniformsAt(f, u, wordOff, engine, epochDt = null, subIndex = 0) {
    const s = engine.ship;
    const cx = s ? s.x + 16 : VIRTUAL_WIDTH * 0.5;
    const cy = s ? s.y - 16 : VIRTUAL_HEIGHT * 0.5;
    f[wordOff] = cx;
    f[wordOff + 1] = cy;
    f[wordOff + 2] = s ? s.vx : 0;
    f[wordOff + 3] = s ? s.vy : 0;
    const shipAlive = Boolean(s && s.alive !== false);
    const shieldOn = Boolean(shipAlive && s.shieldOn);
    u[wordOff + 4] = shieldOn ? 1 : 0;
    u[wordOff + 5] = engine.destructoShield ? 1 : 0;
    u[wordOff + 6] = engine.repulsorShield ? 1 : 0;
    const bullets = engine.bullets || [];
    const start = Math.max(0, bullets.length - MAX_GPU_BULLETS);
    const bcount = bullets.length - start;
    u[wordOff + 7] = bcount >>> 0;
    u[wordOff + 8] = (engine.tick || 0) >>> 0;
    u[wordOff + 9] = this.rockCapacity >>> 0;
    u[wordOff + 10] = engine.config?.drawShrapnel ? 1 : 0;
    u[wordOff + 11] = this.shrapnelCap >>> 0;

    const slotIdx = Math.max(0, Math.min(MAX_GPU_SPEED - 1, subIndex | 0));
    this._stepBulletCount[slotIdx] = bcount >>> 0;
    if (bcount > 0) {
      const bWordOff = slotIdx * (BULLET_STEP_UNIFORM_STRIDE / 4);
      const bf = this._bulletStepBatchF32;
      const bu = this._bulletStepBatchU32;
      for (let b = 0; b < bcount; b++) {
        const bul = bullets[start + b];
        const base = bWordOff + b * 8;
        bf[base] = bul.x;
        bf[base + 1] = bul.y;
        bf[base + 2] = bul.vx;
        bf[base + 3] = bul.vy;
        bu[base + 4] = (bul._gpuId || 0) >>> 0;
        bu[base + 5] = bul.dead ? 0 : 1;
        bu[base + 6] = 0;
        bu[base + 7] = 0;
      }
      if (bcount > BULLET_GRID_THRESHOLD) {
        buildBulletBitmaskGrid(bullets, start, bcount, bu, bWordOff + BULLET_STEP_GRID_U32_OFFSET, this.waveMaxHalf || 32);
      }
    }

    const fireballEnabled = engine.config?.drawFireball ? 1 : 0;
    const shipVulnerable = Boolean(
      this.nonEasyMode &&
      shipAlive &&
      !engine.shipDead &&
      !shieldOn &&
      (engine.tick || 0) > (engine.respawnEndTick || 0)
    );
    this._lastShipVulnerable = shipVulnerable;
    this._hasActiveCombat = Boolean(
      bcount > 0 || (shieldOn && (engine.destructoShield || engine.repulsorShield)) || shipVulnerable
    );
    this._packEpochMetaAndMaskAt(u, wordOff, s, bullets, start, bcount, epochDt, fireballEnabled, shipVulnerable);
  }

  _bulletStepUploadBytes(bcount) {
    if (bcount <= 0) return 0;
    return bcount <= BULLET_GRID_THRESHOLD ? (bcount * 32) : BULLET_STEP_UNIFORM_BYTES;
  }

  _packStepUniforms(engine) {
    this._packStepUniformsAt(this._stepBatchF32, this._stepBatchU32, 0, engine, null, 0);
    this.device.queue.writeBuffer(this.stepUniformBuf, 0, this._stepBatchU8, 0, STEP_UNIFORM_STRIDE);
    const bBytes = this._bulletStepUploadBytes(this._stepBulletCount[0]);
    if (bBytes > 0) {
      this.device.queue.writeBuffer(this.bulletStepUniformBuf, 0, this._bulletStepBatchU8, 0, bBytes);
    }
  }

  _shouldCompactRocks() {
    const dead = this.lastKnownDeadCount || 0;
    const tail = this.lastKnownTailCount || 0;
    return (
      dead > 0 &&
      (dead >= 2048 || (dead >= 64 && dead * 4 >= tail) || tail >= Math.floor(this.rockCapacity * 0.85))
    );
  }

  _hasTemporalBucketPipelines() {
    return Boolean(
      this.rebaseCompactPipeline &&
      this.rebaseCompactBindGroups &&
      this.countBucketsPipeline &&
      this.countBucketsBindGroups &&
      this.prefixSumBucketsPipeline &&
      this.prefixSumBucketsBindGroups &&
      this.scatterBucketsPipeline &&
      this.scatterBucketsBindGroups &&
      this.activePrepPipeline &&
      this.activePrepBindGroups &&
      this.activeRangesBuf &&
      this.bucketRockIdsBuf &&
      this.epochRebuildUniformBuf &&
      this.slabCellCountsBuf &&
      this.activeDispatchArgsBuf
    );
  }

  _writeEpochRebuildSlot(slot, prevDt) {
    const wordOff = slot * (EPOCH_REBUILD_UNIFORM_STRIDE / 4);
    this._epochRebuildBatchU32[wordOff] = prevDt >>> 0;
    this._epochRebuildBatchU32[wordOff + 1] = this.fastRocks ? 1 : 0;
    this._epochRebuildBatchU32[wordOff + 2] = this.rockCapacity >>> 0;
    this._epochRebuildBatchU32[wordOff + 3] = 0;
    this._epochRebuildBatchF32[wordOff + 4] = computeEpochRockMaxSpeed(this.fastRocks);
    this._epochRebuildBatchF32[wordOff + 5] = 0;
    this._epochRebuildBatchF32[wordOff + 6] = 0;
    this._epochRebuildBatchF32[wordOff + 7] = 0;
  }

  _encodeEpochRebuild(enc, srcPing, prevDt, slot) {
    this._writeEpochRebuildSlot(slot, prevDt);
    const rebuildByteOffset = slot * EPOCH_REBUILD_UNIFORM_STRIDE;
    const dead = this.lastKnownDeadCount || 0;
    const needRebase = prevDt > 0 || dead > 0;
    const dstPing = needRebase ? (srcPing ^ 1) : srcPing;

    const p0 = enc.beginComputePass();
    p0.setPipeline(this.preparePipeline);
    p0.setBindGroup(0, this.prepareBindGroups[srcPing]);
    p0.dispatchWorkgroups(1);
    p0.end();

    enc.clearBuffer(this.slabCellCountsBuf, 0, GPU_BUCKET_SLOTS * 4);

    if (needRebase) {
      enc.clearBuffer(this.countBufs[dstPing], 0, 16);

      const p1 = enc.beginComputePass();
      p1.setPipeline(this.rebaseCompactPipeline);
      p1.setBindGroup(0, this.rebaseCompactBindGroups[srcPing], [rebuildByteOffset]);
      p1.dispatchWorkgroupsIndirect(this.dispatchArgsBuf, 0);
      p1.end();

      const p2 = enc.beginComputePass();
      p2.setPipeline(this.preparePipeline);
      p2.setBindGroup(0, this.prepareBindGroups[dstPing]);
      p2.dispatchWorkgroups(1);
      p2.end();
    }

    const p3 = enc.beginComputePass();
    p3.setPipeline(this.countBucketsPipeline);
    p3.setBindGroup(0, this.countBucketsBindGroups[dstPing], [rebuildByteOffset]);
    p3.dispatchWorkgroupsIndirect(this.dispatchArgsBuf, 0);
    p3.end();

    const p4 = enc.beginComputePass();
    p4.setPipeline(this.prefixSumBucketsPipeline);
    p4.setBindGroup(0, this.prefixSumBucketsBindGroups[dstPing]);
    p4.dispatchWorkgroups(1);
    p4.end();

    const p5 = enc.beginComputePass();
    p5.setPipeline(this.scatterBucketsPipeline);
    p5.setBindGroup(0, this.scatterBucketsBindGroups[dstPing], [rebuildByteOffset]);
    p5.dispatchWorkgroupsIndirect(this.dispatchArgsBuf, 0);
    p5.end();

    const tail = this.lastKnownTailCount || 0;
    this.epochDt = 0;
    this.epochValid = true;
    this._compactEpoch = (this._compactEpoch + 1) >>> 0;
    this.lastKnownDeadCount = 0;
    this.lastKnownTailCount = needRebase ? Math.max(0, tail - dead) : tail;

    return dstPing;
  }

  _patchPackedEpochMaskFromUniforms(wordOff, dt, subIndex = 0) {
    const f = this._stepBatchF32;
    const u = this._stepBatchU32;
    const bcount = Math.min(u[wordOff + 7] >>> 0, MAX_GPU_BULLETS);
    const shieldOn = u[wordOff + 4] !== 0;
    const shipVulnerable = u[wordOff + STEP_SHIP_VULN_U32_OFFSET] !== 0;
    const includeShip = shieldOn || shipVulnerable;
    const cx = f[wordOff];
    const cy = f[wordOff + 1];

    // Reconstruct active-cell mask from already-packed uniform buffer without allocating per bullet.
    if (!this._tmpBulletViews) {
      this._tmpBulletViews = Array.from({ length: MAX_GPU_BULLETS }, () => ({
        x: 0, y: 0, width: 8, height: 8, radius: 3, dead: false,
      }));
      this._tmpShipView = { x: 0, y: 0, width: 32, height: 32, radius: 15, alive: true };
    }
    const bWordOff = Math.max(0, Math.min(MAX_GPU_SPEED - 1, subIndex | 0)) * (BULLET_STEP_UNIFORM_STRIDE / 4);
    const bf = this._bulletStepBatchF32;
    const bu = this._bulletStepBatchU32;
    for (let b = 0; b < bcount; b++) {
      const base = bWordOff + b * 8;
      const bv = this._tmpBulletViews[b];
      bv.x = bf[base];
      bv.y = bf[base + 1];
      bv.dead = bu[base + 5] === 0;
    }
    if (includeShip) {
      this._tmpShipView.x = cx - 16;
      this._tmpShipView.y = cy + 16;
    }

    const maxHalf = this.waveMaxHalf || 32;
    const maxRad = maxHalf <= 12 ? 11 : (maxHalf <= 16 ? 14 : (maxHalf <= 24 ? 21 : 28));
    u[wordOff + STEP_EPOCH_META_U32_OFFSET] = dt >>> 0;
    u[wordOff + STEP_EPOCH_META_U32_OFFSET + 1] = this.fastRocks ? 1 : 0;
    u[wordOff + STEP_EPOCH_META_U32_OFFSET + 2] = maxHalf >>> 0;
    buildActiveCellMask800(this._activeMaskTmp, {
      bullets: this._tmpBulletViews,
      bulletStart: 0,
      bulletCount: bcount,
      ship: includeShip ? this._tmpShipView : null,
      includeShip,
      tick: 1,
      respawnEndTick: 0,
      dt,
      fastRocks: this.fastRocks,
      maxRockRadius: maxRad,
      maxHalfSize: maxHalf,
    });
    for (let w = 0; w < TILE32_MASK_WORDS; w++) {
      u[wordOff + STEP_EPOCH_MASK_U32_OFFSET + w] = this._activeMaskTmp[w] >>> 0;
    }
    u[wordOff + STEP_EPOCH_MASK_U32_OFFSET + 26] = 0;
    u[wordOff + STEP_EPOCH_MASK_U32_OFFSET + 27] = 0;
  }

  packSubStep(subIndex, engine) {
    const idx = Math.max(0, Math.min(MAX_GPU_SPEED - 1, subIndex | 0));
    const wordOff = idx * (STEP_UNIFORM_STRIDE / 4);
    const T = computeEpochInterval(this.fastRocks);
    if (idx === 0) {
      this._packedEpochValid = Boolean(this.epochValid && !this._shouldCompactRocks() && this.epochDt < T);
      this._packedEpochDt = this._packedEpochValid ? this.epochDt : 0;
    }
    if (!this._packedEpochValid || this._packedEpochDt >= T) {
      this._packedEpochDt = 0;
      this._packedEpochValid = true;
    }
    this._packedEpochDt += 1;
    this._packStepUniformsAt(this._stepBatchF32, this._stepBatchU32, wordOff, engine, this._packedEpochDt, idx);
  }

  _packRenderUniforms(engine) {
    const f = this._renderF32;
    const u = this._renderU32;
    const s = engine.ship;
    const bullets = engine.bullets || [];
    const start = Math.max(0, bullets.length - MAX_GPU_BULLETS);
    const bcount = bullets.length - start;

    u[0] = (engine.rockSetIndex || 0) >>> 0;
    u[1] = bcount >>> 0;
    u[2] = this.shrapnelCap >>> 0;
    u[3] = (engine.tick || 0) >>> 0;
    u[4] = engine.config?.drawStarfield ? 1 : 0;
    u[5] = engine.config?.drawShrapnel ? 1 : 0;
    u[6] = (s?.dir || 1) >>> 0;
    u[7] = s?.shieldOn ? 1 : 0;
    f[8] = s ? s.x : DEFAULTS.shipSpawnX - 16;
    f[9] = s ? s.y : DEFAULTS.shipSpawnY + 16;
    u[10] = (this.epochDt || 0) >>> 0;
    u[11] = this.fastRocks ? 1 : 0;
    u[12] = (this.waveMaxHalf || 32) >>> 0;
    u[13] = engine.config?.drawFireball ? 1 : 0;
    const tickNow = engine.tick || 0;
    const blinkHide = tickNow <= (engine.respawnEndTick || 0) && (tickNow & 1) !== 0;
    u[14] = (!s || s.alive === false || blinkHide) ? 1 : 0;
    u[15] = 0;

    for (let b = 0; b < bcount; b++) {
      const bul = bullets[start + b];
      const base = 16 + b * 8;
      f[base] = bul.x;
      f[base + 1] = bul.y;
      f[base + 2] = bul.vx;
      f[base + 3] = bul.vy;
      u[base + 4] = (bul._gpuId || 0) >>> 0;
      u[base + 5] = bul.dead ? 0 : 1;
      u[base + 6] = 0;
      u[base + 7] = 0;
    }

    const stars = engine.stars || [];
    const needStars = !this._starsPacked || this._lastStarsRef !== stars;
    if (needStars) {
      const pal = this.assets.palette;
      const scount = Math.min(stars.length, 100);
      for (let i = 0; i < scount; i++) {
        const st = stars[i];
        const base = RENDER_STAR_U32_OFFSET + i * 4;
        const pOff = ((st.color | 0) & 255) * 4;
        const r = pal[pOff] ?? 180;
        const g = pal[pOff + 1] ?? 180;
        const b = pal[pOff + 2] ?? 180;
        f[base] = st.x;
        f[base + 1] = st.y;
        u[base + 2] = ((r & 255) | ((g & 255) << 8) | ((b & 255) << 16) | 0xFF000000) >>> 0;
        u[base + 3] = 0;
      }
      this._starsPacked = true;
      this._lastStarsRef = stars;
      this.device.queue.writeBuffer(this.renderUniformBuf, 0, this._renderBuf);
    } else {
      const uploadBytes = (16 + bcount * 8) * 4;
      this.device.queue.writeBuffer(this.renderUniformBuf, 0, this._renderBuf, 0, uploadBytes);
    }
  }

  _scheduleStagingSync(encoder, slot, waveToken, readRocksPing) {
    const dev = this.device;
    const syncEpoch = this._compactEpoch;
    const syncSerial = this._replenishSerial;
    encoder.copyBufferToBuffer(this.countersBuf, 0, this.stagingBufs[slot], 0, 44);
    if (this.reservoir.active) {
      encoder.copyBufferToBuffer(this.countersBuf, 56, this.stagingBufs[slot], 44, 4);
    } else {
      encoder.clearBuffer(this.stagingBufs[slot], 44, 4);
    }
    encoder.copyBufferToBuffer(this.countBufs[readRocksPing], 0, this.stagingBufs[slot], 48, 16);
    encoder.clearBuffer(this.countersBuf, 0, 36); // reset score_lo..bullets_hit, preserve shrapnel_head at 36
    encoder.clearBuffer(this.countersBuf, 40, 4); // reset ship_hit at 40
    encoder.clearBuffer(this.countersBuf, 56, 4); // reset replenished_count at 56

    dev.queue.submit([encoder.finish()]);

    const buf = this.stagingBufs[slot];
    const p = buf.mapAsync(globalThis.GPUMapMode.READ).then(() => {
      if (this.destroyed || this.lost) {
        try { buf.unmap(); } catch {}
        this.scheduler.completeSlot(slot, waveToken);
        return null;
      }
      const view = new Uint32Array(buf.getMappedRange().slice(0, COUNTERS_BYTES));
      buf.unmap();
      const { accepted } = this.scheduler.completeSlot(slot, waveToken);
      if (!accepted) return null;

      const folded = foldCounterBlock(view);
      const prevAlive = this._lastSyncRocksAlive;
      const prevMatTotal = this.materializedTotalKills;
      const spawnedCount = folded.replenishedCount || 0;
      if (this.reservoir.active) {
        this.reservoir.settleGpuSync(syncSerial, spawnedCount);
        if (folded.shieldKills > 0 && this.reservoir.reserveRemaining > 0n) {
          const absorbed = this.reservoir.absorbShieldRamKills({
            ramKills: folded.shieldKills,
            matAliveBefore: prevAlive,
            matTotalKillsBefore: prevMatTotal,
          });
          if (absorbed.rootsAbsorbed > 0n) {
            folded.absorbedReserve = absorbed;
            folded.deltaScoreBigInt = BigInt(folded.deltaScore || 0) + absorbed.scoreDelta;
          }
        }
        const perRoot = this.reservoir.perReserveKills;
        let nextMatTotal = prevMatTotal - BigInt(folded.kills?.total || 0) + BigInt(spawnedCount) * perRoot;
        const minPossible = BigInt(folded.rocksAlive);
        if (nextMatTotal < minPossible) nextMatTotal = minPossible;
        this.materializedTotalKills = nextMatTotal;
      } else {
        let nextMatTotal = prevMatTotal - BigInt(folded.kills?.total || 0);
        const minPossible = BigInt(folded.rocksAlive);
        if (nextMatTotal < minPossible) nextMatTotal = minPossible;
        this.materializedTotalKills = nextMatTotal;
      }
      this.lastKnownRocksAlive = folded.rocksAlive;
      this._lastSyncRocksAlive = folded.rocksAlive;
      this._lastSyncKills = folded.kills?.total || 0;
      this._lastSyncAliveDrop = prevAlive > folded.rocksAlive ? (prevAlive - folded.rocksAlive) : 0;
      if (syncEpoch === this._compactEpoch) {
        this.lastKnownTailCount = folded.tailCount;
        this.lastKnownDeadCount = folded.deadCount;
      }
      if (typeof this.onCounterSync === 'function') {
        this.onCounterSync(folded, this.currentWave);
      }
      if (
        folded.rocksAlive === 0 &&
        this.active &&
        this.reservoir.isWaveCleared(folded.rocksAlive) &&
        typeof this.onWaveCleared === 'function'
      ) {
        this.onWaveCleared(this.currentWave);
      }
      return folded;
    }, () => {
      this.scheduler.completeSlot(slot, waveToken);
      return null;
    });

    this._syncInFlightPromises.add(p);
    p.finally(() => this._syncInFlightPromises.delete(p));
    return p;
  }

  commitSubSteps(batchCount = 1, { forceSync = false } = {}) {
    if (!this.ready || this.lost || this.destroyed || !this.active) return;
    const n = Math.max(1, Math.min(MAX_GPU_SPEED, Math.trunc(Number(batchCount) || 1)));

    // Grow capacity proactively if live/tail count is nearing ceiling (with split headroom)
    const highWater = Math.max(this.lastKnownRocksAlive, this.lastKnownTailCount);
    if (highWater > this.rockCapacity * 0.65 && this.rockCapacity < this.maxRockCapacity) {
      const nextTarget = Math.min(this.maxRockCapacity, Math.max(this.rockCapacity * 2, highWater * 2));
      if (!this._ensureRockCapacity(nextTarget)) {
        const modestTarget = Math.min(this.maxRockCapacity, Math.floor(this.rockCapacity * 1.25));
        if (modestTarget > this.rockCapacity) {
          this._ensureRockCapacity(modestTarget);
        }
      }
    }

    const dev = this.device;
    if (!this._hasTemporalBucketPipelines()) return;
    const needCompact = this._shouldCompactRocks() || Boolean(
      this.reservoir.active &&
      this.lastKnownDeadCount > 0 &&
      this.lastKnownTailCount >= Math.floor(this.rockCapacity * 0.85)
    );
    const T = computeEpochInterval(this.fastRocks);

    let simValid = this.epochValid && !needCompact && this.epochDt < T;
    let simDt = simValid ? this.epochDt : 0;
    const fastFlag = this.fastRocks ? 1 : 0;
    for (let s = 0; s < n; s++) {
      if (!simValid || simDt >= T) {
        simDt = 0;
        simValid = true;
      }
      simDt += 1;
      const wordOff = s * (STEP_UNIFORM_STRIDE / 4);
      if (
        this._stepBatchU32[wordOff + STEP_EPOCH_META_U32_OFFSET] !== simDt ||
        this._stepBatchU32[wordOff + STEP_EPOCH_META_U32_OFFSET + 1] !== fastFlag
      ) {
        this._patchPackedEpochMaskFromUniforms(wordOff, simDt, s);
      }
    }

    if (this._pendingFrameEnc) {
      this._flushPendingFrameEncoder();
    }

    dev.queue.writeBuffer(
      this.stepUniformBuf,
      0,
      this._stepBatchU8,
      0,
      n * STEP_UNIFORM_STRIDE
    );
    for (let s = 0; s < n; s++) {
      const bBytes = this._bulletStepUploadBytes(this._stepBulletCount[s]);
      if (bBytes > 0) {
        const byteOff = s * BULLET_STEP_UNIFORM_STRIDE;
        dev.queue.writeBuffer(this.bulletStepUniformBuf, byteOff, this._bulletStepBatchU8, byteOff, bBytes);
      }
    }

    let { enc, shared } = this._acquireFrameEncoder();
    let srcPing = this.ping;
    let rebuildCount = this._pendingRebuildCount;

    for (let s = 0; s < n; s++) {
      const uniformOffset = s * STEP_UNIFORM_STRIDE;
      const bulletOffset = this._stepBulletCount[s] > 0 ? (s * BULLET_STEP_UNIFORM_STRIDE) : 0;
      const needRebuild = (s === 0 && needCompact) || !this.epochValid || this.epochDt >= T;
      if (needRebuild) {
        if (rebuildCount >= EPOCH_REBUILD_UNIFORM_SLOTS) {
          dev.queue.writeBuffer(
            this.epochRebuildUniformBuf,
            0,
            this._epochRebuildBatchU8,
            0,
            rebuildCount * EPOCH_REBUILD_UNIFORM_STRIDE
          );
          if (shared) {
            this._flushPendingFrameEncoder();
            ({ enc, shared } = this._acquireFrameEncoder());
          } else {
            dev.queue.submit([enc.finish()]);
            enc = dev.createCommandEncoder();
          }
          rebuildCount = 0;
        }
        srcPing = this._encodeEpochRebuild(enc, srcPing, this.epochDt || 0, rebuildCount);
        rebuildCount += 1;
      }

      this.epochDt += 1;

      const apPass = enc.beginComputePass();
      apPass.setPipeline(this.activePrepPipeline);
      apPass.setBindGroup(0, this.activePrepBindGroups[srcPing], [uniformOffset]);
      apPass.dispatchWorkgroups(1);
      apPass.end();

      const stepBullets = this._stepBatchU32[s * (STEP_UNIFORM_STRIDE / 4) + 7] >>> 0;
      if (stepBullets > 0 && this.findWinnersPipeline && this.findWinnersBindGroups) {
        const winPass = enc.beginComputePass();
        winPass.setPipeline(this.findWinnersPipeline);
        winPass.setBindGroup(0, this.findWinnersBindGroups[srcPing], [uniformOffset]);
        winPass.setBindGroup(1, this.bulletStepBindGroup, [bulletOffset]);
        winPass.dispatchWorkgroupsIndirect(this.activeDispatchArgsBuf, 0);
        winPass.end();
      }

      const stepPass = enc.beginComputePass();
      stepPass.setPipeline(this.stepPipeline);
      stepPass.setBindGroup(0, this.stepBindGroups[srcPing], [uniformOffset]);
      stepPass.setBindGroup(1, this.bulletStepBindGroup, [bulletOffset]);
      stepPass.dispatchWorkgroupsIndirect(this.activeDispatchArgsBuf, 0);
      stepPass.end();
    }

    const finalPing = srcPing;
    if (
      this.reservoir.active &&
      this.replenishPreparePipeline &&
      this.spawnAppendPipeline &&
      this.replenishPrepareBindGroups &&
      this.spawnAppendBindGroups
    ) {
      const availBudget = this.reservoir.getGpuAvailableBudget();
      if (availBudget > 0n) {
        const maxBatch = BigInt(Math.min(this.reservoir.windowSize, 65536));
        const budget = Number(availBudget < maxBatch ? availBudget : maxBatch);
        if (budget > 0) {
          const seqNow = this.reservoir.streamSeq >>> 0;
          this._replenishU32[0] = Number(this.reservoir.waveBigInt & 0xffffffffn) >>> 0;
          this._replenishU32[1] = budget >>> 0;
          this._replenishU32[2] = this.reservoir.fastRocks ? 1 : 0;
          this._replenishU32[3] = this.reservoir.babyRocks ? 1 : 0;
          this._replenishU32[4] = this.reservoir.seed >>> 0;
          this._replenishU32[5] = seqNow;
          this._replenishU32[6] = this.reservoir.windowSize >>> 0;
          this._replenishU32[7] = this.rockCapacity >>> 0;
          dev.queue.writeBuffer(this.replenishUniformBuf, 0, this._replenishU32);
          this.reservoir.recordGpuBudgetDispatch(++this._replenishSerial, budget);

          const rpPass = enc.beginComputePass();
          rpPass.setPipeline(this.replenishPreparePipeline);
          rpPass.setBindGroup(0, this.replenishPrepareBindGroups[finalPing]);
          rpPass.dispatchWorkgroups(1);
          rpPass.end();

          const saPass = enc.beginComputePass();
          saPass.setPipeline(this.spawnAppendPipeline);
          saPass.setBindGroup(0, this.spawnAppendBindGroups[finalPing]);
          saPass.dispatchWorkgroupsIndirect(this.dispatchArgsBuf, 0);
          saPass.end();
        }
      }
    }

    const lastOffset = (n - 1) * STEP_UNIFORM_STRIDE;
    const lastBulletOffset = this._stepBulletCount[n - 1] > 0 ? ((n - 1) * BULLET_STEP_UNIFORM_STRIDE) : 0;
    const finPass = enc.beginComputePass();
    finPass.setPipeline(this.finalizePipeline);
    finPass.setBindGroup(0, this.finalizeBindGroups[finalPing], [lastOffset]);
    finPass.setBindGroup(1, this.bulletStepBindGroup, [lastBulletOffset]);
    finPass.dispatchWorkgroups(1);
    finPass.end();

    this.ping = finalPing;

    if (rebuildCount > 0) {
      dev.queue.writeBuffer(
        this.epochRebuildUniformBuf,
        0,
        this._epochRebuildBatchU8,
        0,
        rebuildCount * EPOCH_REBUILD_UNIFORM_STRIDE
      );
    }

    // Trigger immediate sync on low rock counts, large cleared-rock deltas, ~150ms active-clearing cadence, or explicit forceSync
    const nearWaveClear = this.lastKnownRocksAlive <= NEAR_WAVE_CLEAR_ROCKS;
    const reservoirNeedImmediateSync = Boolean(
      this.reservoir.active &&
      this.reservoir.reserveRemaining > 0n &&
      this.lastKnownRocksAlive === 0
    );
    const deltaThreshold = Math.max(32, Math.floor((this._waveInitialRocks || 0) * 0.01));
    const largeDelta = this._lastSyncKills >= deltaThreshold || this._lastSyncAliveDrop >= deltaThreshold;
    const approachingClear = this.lastKnownRocksAlive <= APPROACHING_WAVE_CLEAR_ROCKS;
    const adaptive = Boolean(this._hasActiveCombat || largeDelta || approachingClear || this._lastSyncKills > 0);
    const forceAdaptive = forceSync || nearWaveClear || reservoirNeedImmediateSync || (this.nonEasyMode && this._lastShipVulnerable) || (largeDelta && this.scheduler.getTicksSinceSync() >= 2);
    const plan = this.scheduler.onTickDispatched({ force: forceAdaptive, ticks: n, adaptive });
    if (shared) {
      this._pendingRebuildCount = rebuildCount;
      if (plan.shouldSync) {
        this._pendingSyncPlan = plan;
        this._pendingSyncPing = finalPing;
      }
    } else if (plan.shouldSync) {
      this._scheduleStagingSync(enc, plan.slot, plan.waveToken, finalPing);
    } else {
      dev.queue.submit([enc.finish()]);
    }
  }

  stepTick(engine, { forceSync = false } = {}) {
    if (!this.ready || this.lost || this.destroyed || !this.active) return;
    this.packSubStep(0, engine);
    this.commitSubSteps(1, { forceSync });
  }

  async flushSync() {
    this._flushPendingFrameEncoder();
    if (!this.ready || this.lost || this.destroyed) return null;
    let lastFolded = null;
    if (this._syncInFlightPromises.size > 0) {
      const settled = await Promise.allSettled([...this._syncInFlightPromises]);
      for (const s of settled) {
        if (s.status === 'fulfilled' && s.value) lastFolded = s.value;
      }
    }
    if (this.scheduler.getTicksSinceSync() === 0 && lastFolded) {
      return lastFolded;
    }
    const plan = this.scheduler.onTickDispatched({ force: true });
    if (!plan.shouldSync) {
      if (this._syncInFlightPromises.size > 0) {
        await Promise.allSettled([...this._syncInFlightPromises]);
      }
      return lastFolded;
    }
    const enc = this.device.createCommandEncoder();
    return this._scheduleStagingSync(enc, plan.slot, plan.waveToken, this.ping);
  }

  async readBackRocks(maxRead = READBACK_MAX_ROCKS) {
    if (!this.ready || this.lost || this.destroyed) return null;
    await this.flushSync();
    const alive = this.lastKnownRocksAlive;
    if (alive <= 0) return [];
    if (alive > READBACK_MAX_ROCKS) return null;

    const dev = this.device;
    const hasRebase = Boolean(this.rebaseCompactPipeline && this.rebaseCompactBindGroups && this.epochRebuildUniformBuf);
    if (hasRebase && (this.lastKnownDeadCount > 0 || this.epochDt > 0)) {
      this._writeEpochRebuildSlot(0, this.epochDt || 0);
      dev.queue.writeBuffer(this.epochRebuildUniformBuf, 0, this._epochRebuildBatchU8, 0, EPOCH_REBUILD_UNIFORM_STRIDE);

      const encCompact = dev.createCommandEncoder();
      const prep = encCompact.beginComputePass();
      prep.setPipeline(this.preparePipeline);
      prep.setBindGroup(0, this.prepareBindGroups[this.ping]);
      prep.dispatchWorkgroups(1);
      prep.end();

      const dstPing = this.ping ^ 1;
      encCompact.clearBuffer(this.countBufs[dstPing], 0, 16);

      const comp = encCompact.beginComputePass();
      comp.setPipeline(this.rebaseCompactPipeline);
      comp.setBindGroup(0, this.rebaseCompactBindGroups[this.ping], [0]);
      comp.dispatchWorkgroupsIndirect(this.dispatchArgsBuf, 0);
      comp.end();
      dev.queue.submit([encCompact.finish()]);

      const renderCount = Math.min(alive, this.maxRenderRocks) >>> 0;
      this._indirectRenderU32[0] = 6;
      this._indirectRenderU32[1] = renderCount;
      this._indirectRenderU32[2] = 0;
      this._indirectRenderU32[3] = 0;
      dev.queue.writeBuffer(this.renderIndirectBuf, 0, this._indirectRenderU32);
      this._renderStateInitU32[0] = alive >>> 0;
      this._renderStateInitU32[1] = renderCount;
      dev.queue.writeBuffer(this.renderGpuStateBuf, 0, this._renderStateInitU32, 0, 2);

      this.ping = dstPing;
      this.epochDt = 0;
      this.epochValid = false;
      this._compactEpoch = (this._compactEpoch + 1) >>> 0;
      this.lastKnownDeadCount = 0;
      this.lastKnownTailCount = alive;
    }

    const count = Math.min(alive, maxRead);
    const GPUBuf = globalThis.GPUBufferUsage;
    const bytes = count * ROCK_STRIDE_BYTES;
    const readBuf = dev.createBuffer({ size: bytes, usage: GPUBuf.MAP_READ | GPUBuf.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.rockBufs[this.ping], 0, readBuf, 0, bytes);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(globalThis.GPUMapMode.READ);
    const copy = readBuf.getMappedRange().slice(0, bytes);
    readBuf.unmap();
    readBuf.destroy();

    const u32 = new Uint32Array(copy);
    const rocks = [];
    for (let i = 0; i < count; i++) {
      const r = readPackedRock8(u32, i);
      if (r.dead) continue;
      const tier = ROCK_TIERS[r.size] || ROCK_TIERS[24];
      rocks.push({
        kind: 'rock',
        size: r.size,
        x: r.x,
        y: r.y,
        ix: Math.round(r.x),
        iy: Math.round(r.y),
        vx: r.vx,
        vy: r.vy,
        width: r.size,
        height: r.size,
        radius: tier.radius,
        mass: tier.mass,
        hasFriction: false,
        frame: r.frame,
        spin: r.spin,
        dead: false,
      });
    }
    return rocks;
  }

  renderFrame(engine, targetView = null) {
    if (!this.ready || this.lost || this.destroyed || !this.active) return;
    if (!targetView && !this.ctx) return;
    let view = targetView;
    if (!view) {
      try {
        view = this.ctx.getCurrentTexture().createView();
      } catch {
        return;
      }
    }

    const dev = this.device;
    let { enc, shared } = this._acquireFrameEncoder();
    const canComputeRaster = Boolean(
      this.computeRasterPipeline &&
      this.computeRasterBindGroups &&
      this.rockRasterTex &&
      this._hasTemporalBucketPipelines()
    );
    const useComputeRaster = canComputeRaster && this.lastKnownRocksAlive > COMPUTE_RASTER_THRESHOLD;
    let rebuilt = false;
    let rebuildSlot = 0;
    if (useComputeRaster && !this.epochValid) {
      rebuildSlot = shared ? this._pendingRebuildCount : 0;
      if (shared && rebuildSlot >= EPOCH_REBUILD_UNIFORM_SLOTS) {
        this._flushPendingFrameEncoder();
        ({ enc, shared } = this._acquireFrameEncoder());
        rebuildSlot = 0;
      }
      this.ping = this._encodeEpochRebuild(enc, this.ping, this.epochDt || 0, rebuildSlot);
      rebuilt = true;
    }

    this._packRenderUniforms(engine);

    if (rebuilt) {
      dev.queue.writeBuffer(
        this.epochRebuildUniformBuf,
        rebuildSlot * EPOCH_REBUILD_UNIFORM_STRIDE,
        this._epochRebuildBatchU8,
        rebuildSlot * EPOCH_REBUILD_UNIFORM_STRIDE,
        EPOCH_REBUILD_UNIFORM_STRIDE
      );
      if (shared) {
        this._pendingRebuildCount = rebuildSlot + 1;
      }
    }

    if (useComputeRaster) {
      const rasterPass = enc.beginComputePass();
      rasterPass.setPipeline(this.computeRasterPipeline);
      rasterPass.setBindGroup(0, this.computeRasterBindGroups[this.ping]);
      rasterPass.dispatchWorkgroups(TILE32_COLS, TILE32_ROWS, 1);
      rasterPass.end();
    }

    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this.depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    });

    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.renderBindGroups[this.ping]);

    // 1. Ship + Bullets (z = 0.01..0.015)
    const bcount = Math.min((engine.bullets || []).length, MAX_GPU_BULLETS);
    pass.setBindGroup(1, this.renderPassBindGroup, [0]);
    pass.draw(6, 1 + bcount, 0, 0);

    // 2. Fireballs (z = 0.03) + Shrapnel (z = 0.02) via indirect counts (0 instances when idle)
    if (engine.config?.drawFireball) {
      pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE * 5]);
      pass.drawIndirect(this.shrapnelIndirectBuf, 16);
    }
    if (engine.config?.drawShrapnel) {
      pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE]);
      pass.drawIndirect(this.shrapnelIndirectBuf, 0);
    }

    // 3. Rocks: compute-rasterized quad (z = 0.90) for dense waves, vertex drawIndirect for small waves
    if (useComputeRaster) {
      pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE * 4]);
      pass.draw(6, 1, 0, 0);
    } else {
      pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE * 2]);
      pass.drawIndirect(this.renderIndirectBuf, 0);
    }

    // 4. Stars (z = 0.95)
    if (engine.config?.drawStarfield) {
      pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE * 3]);
      pass.draw(6, Math.min((engine.stars || []).length, 100), 0, 0);
    }

    pass.end();
    if (!shared) {
      dev.queue.submit([enc.finish()]);
    }
  }

  setActive(nextActive) {
    const next = Boolean(nextActive && this.ready && !this.lost && !this.destroyed);
    if (!next) {
      this._flushPendingFrameEncoder();
    }
    this.active = next;
    if (this.canvas) {
      this.canvas.hidden = !this.active;
    }
    return this.active;
  }

  destroy() {
    this._frameBatchDepth = 0;
    this._pendingFrameEnc = null;
    this._pendingSyncPlan = null;
    this._pendingSyncPing = 0;
    this._pendingRebuildCount = 0;
    this.destroyed = true;
    this.active = false;
    this.ready = false;
    this.scheduler.reset();
    if (this.canvas) this.canvas.hidden = true;
    try { this.atlasTex?.destroy(); } catch {}
    try { this.depthTex?.destroy(); } catch {}
    try { this.rockRasterTex?.destroy(); } catch {}
    try { this.spawnUniformBuf?.destroy(); } catch {}
    try { this.replenishUniformBuf?.destroy(); } catch {}
    try { this.replenishScratchBuf?.destroy(); } catch {}
    try { this.stepUniformBuf?.destroy(); } catch {}
    try { this.bulletStepUniformBuf?.destroy(); } catch {}
    try { this.renderUniformBuf?.destroy(); } catch {}
    try { this.epochRebuildUniformBuf?.destroy(); } catch {}
    try { this.passParamsBuf?.destroy(); } catch {}
    try { this.countersBuf?.destroy(); } catch {}
    try { this.countBufs?.[0]?.destroy(); this.countBufs?.[1]?.destroy(); } catch {}
    try { this.renderIndirectBuf?.destroy(); } catch {}
    try { this.shrapnelIndirectBuf?.destroy(); } catch {}
    try { this.renderGpuStateBuf?.destroy(); } catch {}
    try { this.dispatchArgsBuf?.destroy(); } catch {}
    try { this.activeDispatchArgsBuf?.destroy(); } catch {}
    try { this.slabCellCountsBuf?.destroy(); } catch {}
    try { this.slabCellStartBuf?.destroy(); } catch {}
    try { this.slabCellWriteBuf?.destroy(); } catch {}
    try { this.activeRangesBuf?.destroy(); } catch {}
    try { this.bulletDeadIdBuf?.destroy(); } catch {}
    try { this.shrapnelBuf?.destroy(); } catch {}
    try { this.stagingBufs?.[0]?.destroy(); this.stagingBufs?.[1]?.destroy(); } catch {}
    try { this.rockBufs?.[0]?.destroy(); this.rockBufs?.[1]?.destroy(); } catch {}
    try { this.rockRowMasksBuf?.destroy(); } catch {}
    try { this.bucketRockIdsBuf?.destroy(); } catch {}
    try { this.device?.destroy(); } catch {}
    this.device = null;
  }
}
