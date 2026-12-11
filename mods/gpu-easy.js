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
  BULLET_DEAD_TABLE_LEN,
  COUNTERS_BYTES,
  DEFAULT_GPU_SYNC_TICKS,
  EASY_ATLAS_H,
  EASY_ATLAS_W,
  GPU_SHRAPNEL_CAP,
  MAX_GPU_BULLETS,
  PREPARE_DISPATCH_WGSL,
  RENDER_EASY_WGSL,
  ROCK_STRIDE_BYTES,
  SHRAPNEL_STRIDE_BYTES,
  SPAWN_WAVE_WGSL,
  STEP_EASY_WGSL,
  computeWaveRockCount,
  createSyncScheduler,
  foldCounterBlock,
  packEasySpriteAtlasRgba,
  sanitizeSyncTicks,
} from './gpu-easy-shaders.js';

const SOFTWARE_ADAPTER_RE = /SwiftShader|llvmpipe|Software|Microsoft Basic Render/i;
const INITIAL_ROCK_CAPACITY = 65536; // 2 MB per ping-pong buffer, grows on demand
const STEP_UNIFORM_BYTES = 48 + MAX_GPU_BULLETS * 32; // 2096 bytes
const RENDER_UNIFORM_BYTES = 48 + MAX_GPU_BULLETS * 32 + 100 * 32; // 5296 bytes
const SPAWN_UNIFORM_BYTES = 32;
const PASS_PARAMS_STRIDE = 256;
const COUNTERS_STORAGE_BYTES = 48; // 12 x u32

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
    if (maxVStorage < 4) {
      return { supported: false, adapter: null, reason: `maxStorageBuffersInVertexStage=${maxVStorage} < 4` };
    }
    if (maxBindSize < 32 * 1024 * 1024) {
      return { supported: false, adapter: null, reason: `maxStorageBufferBindingSize=${maxBindSize} < 32 MiB` };
    }

    return {
      supported: true,
      adapter,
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
  constructor({ canvas, assets, syncTicks = DEFAULT_GPU_SYNC_TICKS, onCounterSync, onWaveCleared, onDeviceLost } = {}) {
    this.canvas = canvas || null;
    this.assets = assets || null;
    this.onCounterSync = onCounterSync || null;
    this.onWaveCleared = onWaveCleared || null;
    this.onDeviceLost = onDeviceLost || null;

    this.scheduler = createSyncScheduler({ syncIntervalTicks: syncTicks });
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
    this.pendingSyncPromise = null;
    this._syncInFlightPromises = new Set();

    // Pre-allocated typed upload buffers (zero per-tick allocations)
    this._spawnU32 = new Uint32Array(SPAWN_UNIFORM_BYTES / 4);
    this._stepBuf = new ArrayBuffer(STEP_UNIFORM_BYTES);
    this._stepF32 = new Float32Array(this._stepBuf);
    this._stepU32 = new Uint32Array(this._stepBuf);
    this._renderBuf = new ArrayBuffer(RENDER_UNIFORM_BYTES);
    this._renderF32 = new Float32Array(this._renderBuf);
    this._renderU32 = new Uint32Array(this._renderBuf);
    this._dispatchInitU32 = new Uint32Array([0, 0, 1, 0]);
    this._indirectZeroU32 = new Uint32Array([6, 0, 0, 0]);
    this._indirectSpawnU32 = new Uint32Array([6, 0, 0, 0]);
  }

  setSyncTicks(n) {
    return this.scheduler.setIntervalTicks(sanitizeSyncTicks(n));
  }

  getSyncTicks() {
    return this.scheduler.getInterval();
  }

  async init(probeResult = null, opts = {}) {
    if (this.destroyed || this.ready) return this.ready;
    const probe = probeResult || await probeWebGPUAvailability(undefined, opts);
    if (!probe?.supported || !probe.adapter || !this.canvas || !this.assets) {
      return false;
    }

    try {
      this.adapter = probe.adapter;
      this.rendererName = probe.renderer || 'WebGPU';
      const wantBind = Math.min(probe.maxStorageBufferBindingSize || 134217728, 268435456);
      const wantBuf = Math.min(probe.maxBufferSize || wantBind, 268435456);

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

      const deviceBindLimit = this.device.limits?.maxStorageBufferBindingSize || 134217728;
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

    // Atlas texture (1024 x 2320 RGBA8)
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

    // Fixed-size buffers
    this.spawnUniformBuf = dev.createBuffer({ size: SPAWN_UNIFORM_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    this.stepUniformBuf = dev.createBuffer({ size: STEP_UNIFORM_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    this.renderUniformBuf = dev.createBuffer({ size: RENDER_UNIFORM_BYTES, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });

    this.passParamsBuf = dev.createBuffer({ size: PASS_PARAMS_STRIDE * 4, usage: GPUBuf.UNIFORM | GPUBuf.COPY_DST });
    const passData = new Uint32Array((PASS_PARAMS_STRIDE * 4) / 4);
    for (let k = 0; k < 4; k++) passData[(k * PASS_PARAMS_STRIDE) / 4] = k;
    dev.queue.writeBuffer(this.passParamsBuf, 0, passData);

    this.countersBuf = dev.createBuffer({
      size: COUNTERS_STORAGE_BYTES,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_SRC | GPUBuf.COPY_DST,
    });
    this.countBufs = [
      dev.createBuffer({ size: 16, usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_SRC | GPUBuf.COPY_DST }),
      dev.createBuffer({ size: 16, usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_SRC | GPUBuf.COPY_DST }),
    ];
    this.dispatchArgsBuf = dev.createBuffer({
      size: 16,
      usage: GPUBuf.STORAGE | GPUBuf.INDIRECT | GPUBuf.COPY_DST,
    });
    this.bulletDeadIdBuf = dev.createBuffer({
      size: BULLET_DEAD_TABLE_LEN * 4,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    this.shrapnelBuf = dev.createBuffer({
      size: GPU_SHRAPNEL_CAP * SHRAPNEL_STRIDE_BYTES,
      usage: GPUBuf.STORAGE | GPUBuf.COPY_DST,
    });
    this.stagingBufs = [
      dev.createBuffer({ size: COUNTERS_BYTES, usage: GPUBuf.MAP_READ | GPUBuf.COPY_DST }),
      dev.createBuffer({ size: COUNTERS_BYTES, usage: GPUBuf.MAP_READ | GPUBuf.COPY_DST }),
    ];

    // Pipelines (compiled asynchronously so Dawn/Tint validation errors abort init cleanly)
    const [prepareMod, spawnMod, stepMod, renderMod] = [
      dev.createShaderModule({ code: PREPARE_DISPATCH_WGSL }),
      dev.createShaderModule({ code: SPAWN_WAVE_WGSL }),
      dev.createShaderModule({ code: STEP_EASY_WGSL }),
      dev.createShaderModule({ code: RENDER_EASY_WGSL }),
    ];
    for (const mod of [prepareMod, spawnMod, stepMod, renderMod]) {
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

    this.stepLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShd.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShd.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.stepPipeline = await dev.createComputePipelineAsync({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.stepLayout] }),
      compute: { module: stepMod, entryPoint: 'main' },
    });

    this.renderLayout0 = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShd.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShd.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShd.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShd.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShd.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShd.FRAGMENT, sampler: {} },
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
    const dev = this.device;
    const targetCap = Math.min(
      this.maxRockCapacity,
      Math.max(INITIAL_ROCK_CAPACITY, neededRocks)
    );
    if (this.rockBufs && targetCap <= this.rockCapacity) return true;
    if (neededRocks > this.maxRockCapacity) return false;

    const oldBufs = this.rockBufs;
    const bytes = targetCap * ROCK_STRIDE_BYTES;
    const GPUBuf = globalThis.GPUBufferUsage;
    const nextBuf0 = dev.createBuffer({ size: bytes, usage: GPUBuf.STORAGE | GPUBuf.COPY_SRC | GPUBuf.COPY_DST });
    const nextBuf1 = dev.createBuffer({ size: bytes, usage: GPUBuf.STORAGE | GPUBuf.COPY_SRC | GPUBuf.COPY_DST });

    if (oldBufs && this.rockCapacity > 0) {
      const oldBytes = this.rockCapacity * ROCK_STRIDE_BYTES;
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(oldBufs[0], 0, nextBuf0, 0, oldBytes);
      enc.copyBufferToBuffer(oldBufs[1], 0, nextBuf1, 0, oldBytes);
      dev.queue.submit([enc.finish()]);
      oldBufs[0].destroy();
      oldBufs[1].destroy();
    }

    this.rockBufs = [nextBuf0, nextBuf1];
    this.rockCapacity = targetCap;

    this._dispatchInitU32[3] = targetCap >>> 0;
    dev.queue.writeBuffer(this.dispatchArgsBuf, 0, this._dispatchInitU32);

    this.prepareBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.prepareLayout,
      entries: [
        { binding: 0, resource: { buffer: this.countBufs[p] } },
        { binding: 1, resource: { buffer: this.dispatchArgsBuf } },
      ],
    }));

    this.spawnBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.spawnLayout,
      entries: [
        { binding: 0, resource: { buffer: this.spawnUniformBuf } },
        { binding: 1, resource: { buffer: this.rockBufs[p] } },
      ],
    }));

    this.stepBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.stepLayout,
      entries: [
        { binding: 0, resource: { buffer: this.stepUniformBuf } },
        { binding: 1, resource: { buffer: this.rockBufs[p] } },
        { binding: 2, resource: { buffer: this.rockBufs[p ^ 1] } },
        { binding: 3, resource: { buffer: this.countBufs[p] } },
        { binding: 4, resource: { buffer: this.countBufs[p ^ 1] } },
        { binding: 5, resource: { buffer: this.countersBuf } },
        { binding: 6, resource: { buffer: this.bulletDeadIdBuf } },
        { binding: 7, resource: { buffer: this.shrapnelBuf } },
      ],
    }));

    this.renderBindGroups = [0, 1].map((p) => dev.createBindGroup({
      layout: this.renderLayout0,
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.rockBufs[p] } },
        { binding: 2, resource: { buffer: this.shrapnelBuf } },
        { binding: 3, resource: { buffer: this.bulletDeadIdBuf } },
        { binding: 4, resource: { buffer: this.countBufs[p] } },
        { binding: 5, resource: this.atlasSampler },
        { binding: 6, resource: this.atlasTex.createView() },
      ],
    }));

    return true;
  }

  _resetGpuBuffersForWave(count) {
    const dev = this.device;
    this.ping = 0;
    this.scheduler.onWaveReset();
    this.lastKnownRocksAlive = count >>> 0;

    this._indirectSpawnU32[0] = 6;
    this._indirectSpawnU32[1] = count >>> 0;
    this._indirectSpawnU32[2] = 0;
    this._indirectSpawnU32[3] = 0;
    dev.queue.writeBuffer(this.countBufs[0], 0, this._indirectSpawnU32);
    dev.queue.writeBuffer(this.countBufs[1], 0, this._indirectZeroU32);

    const enc = dev.createCommandEncoder();
    enc.clearBuffer(this.countersBuf, 0, COUNTERS_STORAGE_BYTES);
    enc.clearBuffer(this.bulletDeadIdBuf, 0, BULLET_DEAD_TABLE_LEN * 4);
    enc.clearBuffer(this.shrapnelBuf, 0, GPU_SHRAPNEL_CAP * SHRAPNEL_STRIDE_BYTES);
    dev.queue.submit([enc.finish()]);
  }

  spawnWave(waveNum, seed = 1) {
    if (!this.ready || this.lost || this.destroyed) return false;
    const wave = Math.max(1, Math.trunc(Number(waveNum) || 1)) >>> 0;
    const count = computeWaveRockCount(wave);
    const headroom = Math.min(Math.max(16384, Math.floor(count * 0.25)), 262144);
    const desiredCap = Math.min(this.maxRockCapacity, count + headroom);
    if (count > this.maxRockCapacity || !this._ensureRockCapacity(desiredCap)) {
      return false;
    }

    this.currentWave = wave;
    this._resetGpuBuffersForWave(count);

    const dev = this.device;
    this._spawnU32[0] = wave;
    this._spawnU32[1] = count >>> 0;
    this._spawnU32[2] = wave % 3 === 0 ? 1 : 0;
    this._spawnU32[3] = wave % 4 === 0 ? 1 : 0;
    this._spawnU32[4] = seed >>> 0;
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

  uploadFromRocks(rocks, waveNum) {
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
    const headroom = Math.min(Math.max(16384, Math.floor(count * 0.25)), 262144);
    const desiredCap = Math.min(this.maxRockCapacity, count + headroom);
    if (count > this.maxRockCapacity || !this._ensureRockCapacity(desiredCap)) {
      return false;
    }

    this.currentWave = Math.max(1, Math.trunc(Number(waveNum) || 1)) >>> 0;
    this._resetGpuBuffersForWave(count);

    if (count > 0) {
      const buf = new ArrayBuffer(count * ROCK_STRIDE_BYTES);
      const f32 = new Float32Array(buf);
      const u32 = new Uint32Array(buf);
      const i32 = new Int32Array(buf);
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
            const off = w * 8;
            f32[off] = xArr[i];
            f32[off + 1] = yArr[i];
            f32[off + 2] = vxArr[i];
            f32[off + 3] = vyArr[i];
            u32[off + 4] = unpackRockSize(p) >>> 0;
            u32[off + 5] = unpackRockFrame(p) >>> 0;
            i32[off + 6] = unpackRockSpin(p) >= 0 ? 1 : -1;
            u32[off + 7] = 0;
            w++;
          } else {
            if (pool.isDead(i)) continue;
            const off = w * 8;
            f32[off] = xArr[i];
            f32[off + 1] = yArr[i];
            f32[off + 2] = vxArr[i];
            f32[off + 3] = vyArr[i];
            u32[off + 4] = pool.getSize(i) >>> 0;
            u32[off + 5] = pool.getFrame(i) >>> 0;
            i32[off + 6] = pool.getSpin(i) >= 0 ? 1 : -1;
            u32[off + 7] = 0;
            w++;
          }
        }
      } else {
        for (let i = 0; i < count; i++) {
          const r = alive[i];
          const off = i * 8;
          f32[off] = r.x;
          f32[off + 1] = r.y;
          f32[off + 2] = r.vx;
          f32[off + 3] = r.vy;
          u32[off + 4] = r.size >>> 0;
          u32[off + 5] = r.frame >>> 0;
          i32[off + 6] = (r.spin | 0) >= 0 ? 1 : -1;
          u32[off + 7] = 0;
        }
      }
      this.device.queue.writeBuffer(this.rockBufs[0], 0, buf);
    }
    return true;
  }

  _packStepUniforms(engine) {
    const f = this._stepF32;
    const u = this._stepU32;
    const s = engine.ship;
    const cx = s ? s.x + 16 : VIRTUAL_WIDTH * 0.5;
    const cy = s ? s.y - 16 : VIRTUAL_HEIGHT * 0.5;
    f[0] = cx;
    f[1] = cy;
    f[2] = s ? s.vx : 0;
    f[3] = s ? s.vy : 0;
    u[4] = s && s.shieldOn ? 1 : 0;
    u[5] = engine.destructoShield ? 1 : 0;
    u[6] = engine.repulsorShield ? 1 : 0;
    const bullets = engine.bullets || [];
    const start = Math.max(0, bullets.length - MAX_GPU_BULLETS);
    const bcount = bullets.length - start;
    u[7] = bcount >>> 0;
    u[8] = (engine.tick || 0) >>> 0;
    u[9] = this.rockCapacity >>> 0;
    u[10] = engine.config?.drawShrapnel ? 1 : 0;
    u[11] = GPU_SHRAPNEL_CAP >>> 0;

    for (let b = 0; b < bcount; b++) {
      const bul = bullets[start + b];
      const base = 12 + b * 8;
      f[base] = bul.x;
      f[base + 1] = bul.y;
      f[base + 2] = bul.vx;
      f[base + 3] = bul.vy;
      u[base + 4] = (bul._gpuId || 0) >>> 0;
      u[base + 5] = bul.dead ? 0 : 1;
      u[base + 6] = 0;
      u[base + 7] = 0;
    }
    this.device.queue.writeBuffer(this.stepUniformBuf, 0, this._stepBuf);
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
    u[2] = GPU_SHRAPNEL_CAP >>> 0;
    u[3] = (engine.tick || 0) >>> 0;
    u[4] = engine.config?.drawStarfield ? 1 : 0;
    u[5] = engine.config?.drawShrapnel ? 1 : 0;
    u[6] = (s?.dir || 1) >>> 0;
    u[7] = s?.shieldOn ? 1 : 0;
    f[8] = s ? s.x : DEFAULTS.shipSpawnX - 16;
    f[9] = s ? s.y : DEFAULTS.shipSpawnY + 16;
    f[10] = 0;
    f[11] = 0;

    for (let b = 0; b < bcount; b++) {
      const bul = bullets[start + b];
      const base = 12 + b * 8;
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
    const pal = this.assets.palette;
    const starBase = 12 + MAX_GPU_BULLETS * 8;
    const scount = Math.min(stars.length, 100);
    for (let i = 0; i < scount; i++) {
      const st = stars[i];
      const base = starBase + i * 8;
      const pOff = ((st.color | 0) & 255) * 4;
      f[base] = st.x;
      f[base + 1] = st.y;
      f[base + 2] = (pal[pOff] || 180) / 255;
      f[base + 3] = (pal[pOff + 1] || 180) / 255;
      f[base + 4] = (pal[pOff + 2] || 180) / 255;
      f[base + 5] = 0;
      f[base + 6] = 0;
      f[base + 7] = 0;
    }
    this.device.queue.writeBuffer(this.renderUniformBuf, 0, this._renderBuf);
  }

  _scheduleStagingSync(encoder, slot, waveToken, readRocksPing) {
    const dev = this.device;
    encoder.copyBufferToBuffer(this.countersBuf, 0, this.stagingBufs[slot], 0, 48);
    encoder.copyBufferToBuffer(this.countBufs[readRocksPing], 0, this.stagingBufs[slot], 48, 16);
    encoder.clearBuffer(this.countersBuf, 0, 36); // reset score_lo..bullets_hit, preserve shrapnel_head at 36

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
      this.lastKnownRocksAlive = folded.rocksAlive;
      if (typeof this.onCounterSync === 'function') {
        this.onCounterSync(folded, this.currentWave);
      }
      if (folded.rocksAlive === 0 && this.active && typeof this.onWaveCleared === 'function') {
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

  stepTick(engine, { forceSync = false } = {}) {
    if (!this.ready || this.lost || this.destroyed || !this.active) return;

    // Grow capacity proactively if last synced count is nearing ceiling (with split headroom)
    if (this.lastKnownRocksAlive > this.rockCapacity * 0.65 && this.rockCapacity < this.maxRockCapacity) {
      this._ensureRockCapacity(Math.min(this.maxRockCapacity, Math.max(this.rockCapacity * 2, this.lastKnownRocksAlive * 2)));
    }

    this._packStepUniforms(engine);

    const dev = this.device;
    const srcPing = this.ping;
    const dstPing = srcPing ^ 1;
    const enc = dev.createCommandEncoder();

    const prepPass = enc.beginComputePass();
    prepPass.setPipeline(this.preparePipeline);
    prepPass.setBindGroup(0, this.prepareBindGroups[srcPing]);
    prepPass.dispatchWorkgroups(1);
    prepPass.end();

    enc.clearBuffer(this.countBufs[dstPing], 4, 4); // reset outCount.instance_count = 0

    const stepPass = enc.beginComputePass();
    stepPass.setPipeline(this.stepPipeline);
    stepPass.setBindGroup(0, this.stepBindGroups[srcPing]);
    stepPass.dispatchWorkgroupsIndirect(this.dispatchArgsBuf, 0);
    stepPass.end();

    // Immediately clamp dstPing.instance_count <= rockCapacity so staging readback & drawIndirect never read OOB
    const clampPass = enc.beginComputePass();
    clampPass.setPipeline(this.preparePipeline);
    clampPass.setBindGroup(0, this.prepareBindGroups[dstPing]);
    clampPass.dispatchWorkgroups(1);
    clampPass.end();

    this.ping = dstPing;

    // Trigger immediate sync on low rock counts or explicit forceSync / every N ticks
    const nearWaveClear = this.lastKnownRocksAlive <= 64;
    const plan = this.scheduler.onTickDispatched({ force: forceSync || nearWaveClear });
    if (plan.shouldSync) {
      this._scheduleStagingSync(enc, plan.slot, plan.waveToken, dstPing);
    } else {
      dev.queue.submit([enc.finish()]);
    }
  }

  async flushSync() {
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

  async readBackRocks(maxRead = 250000) {
    if (!this.ready || this.lost || this.destroyed) return null;
    await this.flushSync();
    const count = Math.min(this.lastKnownRocksAlive, maxRead);
    if (count <= 0) return [];

    const dev = this.device;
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

    const f32 = new Float32Array(copy);
    const u32 = new Uint32Array(copy);
    const i32 = new Int32Array(copy);
    const rocks = new Array(count);
    for (let i = 0; i < count; i++) {
      const off = i * 8;
      const size = u32[off + 4] || 24;
      const tier = ROCK_TIERS[size] || ROCK_TIERS[24];
      const x = f32[off];
      const y = f32[off + 1];
      rocks[i] = {
        kind: 'rock',
        size,
        x,
        y,
        ix: Math.round(x),
        iy: Math.round(y),
        vx: f32[off + 2],
        vy: f32[off + 3],
        width: size,
        height: size,
        radius: tier.radius,
        mass: tier.mass,
        hasFriction: false,
        frame: u32[off + 5] || 1,
        spin: i32[off + 6] >= 0 ? 1 : -1,
        dead: false,
      };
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
    this._packRenderUniforms(engine);

    const dev = this.device;
    const enc = dev.createCommandEncoder();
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

    // 2. Shrapnel (z = 0.02)
    if (engine.config?.drawShrapnel) {
      pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE]);
      pass.draw(6, GPU_SHRAPNEL_CAP, 0, 0);
    }

    // 3. Rocks via drawIndirect (z = 0.05..0.90, front-to-back Early-Z)
    pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE * 2]);
    pass.drawIndirect(this.countBufs[this.ping], 0);

    // 4. Stars (z = 0.95)
    if (engine.config?.drawStarfield) {
      pass.setBindGroup(1, this.renderPassBindGroup, [PASS_PARAMS_STRIDE * 3]);
      pass.draw(6, Math.min((engine.stars || []).length, 100), 0, 0);
    }

    pass.end();
    dev.queue.submit([enc.finish()]);
  }

  setActive(nextActive) {
    this.active = Boolean(nextActive && this.ready && !this.lost && !this.destroyed);
    if (this.canvas) {
      this.canvas.hidden = !this.active;
    }
    return this.active;
  }

  destroy() {
    this.destroyed = true;
    this.active = false;
    this.ready = false;
    this.scheduler.reset();
    if (this.canvas) this.canvas.hidden = true;
    try { this.atlasTex?.destroy(); } catch {}
    try { this.depthTex?.destroy(); } catch {}
    try { this.spawnUniformBuf?.destroy(); } catch {}
    try { this.stepUniformBuf?.destroy(); } catch {}
    try { this.renderUniformBuf?.destroy(); } catch {}
    try { this.passParamsBuf?.destroy(); } catch {}
    try { this.countersBuf?.destroy(); } catch {}
    try { this.countBufs?.[0]?.destroy(); this.countBufs?.[1]?.destroy(); } catch {}
    try { this.dispatchArgsBuf?.destroy(); } catch {}
    try { this.bulletDeadIdBuf?.destroy(); } catch {}
    try { this.shrapnelBuf?.destroy(); } catch {}
    try { this.stagingBufs?.[0]?.destroy(); this.stagingBufs?.[1]?.destroy(); } catch {}
    try { this.rockBufs?.[0]?.destroy(); this.rockBufs?.[1]?.destroy(); } catch {}
    try { this.device?.destroy(); } catch {}
    this.device = null;
  }
}
