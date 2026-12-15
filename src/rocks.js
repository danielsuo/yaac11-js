// Growable Structure-of-Arrays (SoA) pool for asteroids (`rocks`).
//
// Keeps per-rock heap footprint at 36 bytes/rock (Float64 x/y/vx/vy for 100%
// IEEE-754 physics parity + 1 packed Int32 metadata word: dead|spin|frame|size|ix|iy)
// so Wave 500,000 (~1.25M rocks) uses ~43 MB instead of ~315 MB+ of JS heap objects,
// while exposing an Array-compatible facade (`engine.rocks`) for mods and tests.

import { ROCK_TIERS } from './constants.js';
import {
  allocRockPoolMemory,
  getMaxDenseRockCap,
  isWasmSimdEnabled,
  spawnEdgeRocksJs,
  WASM_GRID_PAIR_CAP,
} from './wasm_simd.js';
import {
  TILE32_CELLS,
  TILE32_HITS_CAP,
  TILE32_HOT_CAP,
  TILE32_MASK_WORDS,
  TILE32_SLAB_CELLS,
} from './wasm_tile32.js';

export const ROCK_PACK_BIAS = 128;

export function rockRadius(size) {
  if (size === 64) return 28;
  if (size === 48) return 21;
  if (size === 32) return 14;
  if (size === 24) return 11;
  const tier = ROCK_TIERS[size];
  return tier ? tier.radius : 11;
}

export function packRockMeta(size, ix, iy, frame, spin, dead = false) {
  const szCode = size === 24 ? 0 : (size === 32 ? 1 : (size === 48 ? 2 : 3));
  const spinCode = spin === -1 ? 0 : (spin === 0 ? 1 : 2);
  return (
    ((dead ? 1 : 0) << 31) |
    (spinCode << 27) |
    (((frame - 1) & 31) << 22) |
    (szCode << 20) |
    (((ix + ROCK_PACK_BIAS) & 1023) << 10) |
    ((iy + ROCK_PACK_BIAS) & 1023)
  );
}

export function unpackRockSize(p) {
  const sc = (p >>> 20) & 3;
  return sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
}

export function unpackRockIx(p) {
  return ((p >>> 10) & 1023) - ROCK_PACK_BIAS;
}

export function unpackRockIy(p) {
  return (p & 1023) - ROCK_PACK_BIAS;
}

export function unpackRockFrame(p) {
  return ((p >>> 22) & 31) + 1;
}

export function unpackRockSpin(p) {
  return ((p >>> 27) & 3) - 1;
}

function fitsPacked(size, ix, iy, frame, spin) {
  return (
    (size === 24 || size === 32 || size === 48 || size === 64) &&
    ix >= -ROCK_PACK_BIAS && ix <= 1023 - ROCK_PACK_BIAS &&
    iy >= -ROCK_PACK_BIAS && iy <= 1023 - ROCK_PACK_BIAS &&
    frame >= 1 && frame <= 32 &&
    spin >= -1 && spin <= 1
  );
}

export class RockView {
  constructor(pool, idx) {
    this._pool = pool;
    this._idx = idx;
  }

  get kind() { return 'rock'; }
  get size() { return this._pool.getSize(this._idx); }
  set size(v) { this._pool.setSize(this._idx, v); }
  get x() { return this._pool.x[this._idx]; }
  set x(v) {
    this._pool.x[this._idx] = v;
    if (!(v >= -64 && v < 564)) this._pool.hasUnboundedMotion = true;
  }
  get y() { return this._pool.y[this._idx]; }
  set y(v) {
    this._pool.y[this._idx] = v;
    if (!(v >= -64 && v < 528)) this._pool.hasUnboundedMotion = true;
  }
  get ix() { return this._pool.getIx(this._idx); }
  set ix(v) { this._pool.setIx(this._idx, v); }
  get iy() { return this._pool.getIy(this._idx); }
  set iy(v) { this._pool.setIy(this._idx, v); }
  get vx() { return this._pool.vx[this._idx]; }
  set vx(v) {
    this._pool.vx[this._idx] = v;
    if (!(v >= -24 && v <= 24)) this._pool.hasUnboundedMotion = true;
  }
  get vy() { return this._pool.vy[this._idx]; }
  set vy(v) {
    this._pool.vy[this._idx] = v;
    if (!(v >= -24 && v <= 24)) this._pool.hasUnboundedMotion = true;
  }
  get width() { return this._pool.getSize(this._idx); }
  get height() { return this._pool.getSize(this._idx); }
  get radius() { return rockRadius(this._pool.getSize(this._idx)); }
  get mass() { return rockRadius(this._pool.getSize(this._idx)); }
  get hasFriction() { return false; }
  get frame() { return this._pool.getFrame(this._idx); }
  set frame(v) { this._pool.setFrame(this._idx, v); }
  get spin() { return this._pool.getSpin(this._idx); }
  set spin(v) { this._pool.setSpin(this._idx, v); }
  get dead() { return this._pool.isDead(this._idx); }
  set dead(v) { this._pool.setDead(this._idx, v); }

  toJSON() {
    return this._pool.snapshotAt(this._idx);
  }
}

export class RockPool {
  constructor(initialCapacity = 64) {
    const cap = Math.max(16, initialCapacity | 0);
    this.capacity = cap;
    this.length = 0;
    this.deadCount = 0;
    this.hasDead = false;
    this.hasUnboundedMotion = false;
    this.maxSize = 0;
    this.isDenseF32 = false;
    this.overflow = null;
    this._onDead = null;
    this._allocArrays(cap);
    this._scratchView = new RockView(this, 0);
  }

  get wasmSimdReady() {
    return Boolean(this._wasmInst && isWasmSimdEnabled());
  }

  _allocArrays(cap) {
    const wasmBacking = allocRockPoolMemory(cap);
    if (wasmBacking) {
      this._wasmMemory = wasmBacking.memory;
      this._wasmInst = wasmBacking.inst;
      this._wasmOffsets = wasmBacking.offsets;
      this._wasmScratchOffsets = wasmBacking.scratchOffsets;
      this._wasmEpochOffsets = wasmBacking.epochOffsets;
      this._wasmEpochBackOffsets = wasmBacking.epochBackOffsets || null;
      this._wasmBackTotalBytes = wasmBacking.backTotalBytes || wasmBacking.totalBytes;
      this._wasmCap = cap;
      this._wasmEpochBackDisabled = false;
      this._wasmEpochBack = null;
      this.isDenseF32 = Boolean(wasmBacking.isDenseF32);
      this._bindWasmViews(cap, false);
      return;
    }
    this._wasmMemory = null;
    this._wasmInst = null;
    this._wasmOffsets = null;
    this._wasmScratchOffsets = null;
    this._wasmScratch = null;
    this._wasmEpochOffsets = null;
    this._wasmEpoch = null;
    this._wasmEpochBackOffsets = null;
    this._wasmEpochBack = null;
    this._wasmBackTotalBytes = 0;
    this._wasmCap = cap;
    this._wasmEpochBackDisabled = true;
    this.isDenseF32 = false;
    this.x = new Float64Array(cap);
    this.y = new Float64Array(cap);
    this.vx = new Float64Array(cap);
    this.vy = new Float64Array(cap);
    this.packed = new Int32Array(cap);
  }

  _bindWasmViews(cap, bindBack = Boolean(this._wasmEpochBack)) {
    const buf = this._wasmMemory.buffer;
    const o = this._wasmOffsets;
    const CoordArray = this.isDenseF32 ? Float32Array : Float64Array;
    this.x = new CoordArray(buf, o.x, cap);
    this.y = new CoordArray(buf, o.y, cap);
    this.vx = new CoordArray(buf, o.vx, cap);
    this.vy = new CoordArray(buf, o.vy, cap);
    this.packed = new Int32Array(buf, o.packed, cap);
    if (this._wasmScratchOffsets) {
      const s = this._wasmScratchOffsets;
      const prev = this._wasmScratch;
      this._wasmScratch = {
        m8Lo: new Uint32Array(buf, s.m8Lo, 4096),
        m8Hi: new Uint32Array(buf, s.m8Hi, 4096),
        t8or0: new Uint32Array(buf, s.t8or0, 512),
        t8or1: new Uint32Array(buf, s.t8or1, 512),
        seen: new Uint32Array(buf, s.seen, 131072),
        visOut: new Int32Array(buf, s.visOut, 2048),
        visPackedOut: new Int32Array(buf, s.visPackedOut, 2048),
        visMeta: new Int32Array(buf, s.visMeta, 16),
        activeMask: new Uint32Array(buf, s.activeMask, 32),
        gridPairs: new Int32Array(buf, s.gridPairs, WASM_GRID_PAIR_CAP * 2),
        fbIndices: new Uint8Array(buf, s.fbIndices, 500 * 400),
        atlasPixels: new Uint8Array(buf, s.atlasPixels, 4 * 32 * 64 * 64),
        atlasRowMasksU32: new Uint32Array(buf, s.atlasRowMasks, 4 * 32 * 64 * 2),
        atlasRowMasks32U32: new Uint32Array(buf, s.atlasRowMasks + 65536, 2 * 32 * 64),
        hitsOut: new Int32Array(
          buf,
          s.hitsOut,
          cap >= 16384 ? Math.min(TILE32_HITS_CAP, cap) : 16384
        ),
        rasterMetaI32: new Int32Array(buf, s.rasterMeta, 64),
        rasterMetaF64: new Float64Array(buf, s.rasterMeta, 32),
        queryMetaI32: new Int32Array(buf, s.queryMeta, 32),
        queryMetaF64: new Float64Array(buf, s.queryMeta, 16),
        tileSeen: new BigUint64Array(buf, s.tileSeen, 512),
        _tile32SeenGen: prev ? prev._tile32SeenGen : 0,
        _tile32TileIter: prev ? prev._tile32TileIter : 0,
        cachedRockSet: prev ? prev.cachedRockSet : null,
        initFb: prev ? prev.initFb : null,
      };
    } else {
      this._wasmScratch = null;
    }
    const makeEpochViews = (e) => {
      if (!e) return null;
      const hotWords = (cap + 31) >>> 5;
      return {
        bucketRockIdx: new Int32Array(buf, e.bucketRockIdx, cap),
        bucketProxy: e.bucketProxy ? new Uint32Array(buf, e.bucketProxy, cap * 4) : null,
        hotBits: new Uint32Array(buf, e.hotBits, hotWords),
        slabCount: new Int32Array(buf, e.slabCount, TILE32_SLAB_CELLS),
        slabStart: new Int32Array(buf, e.slabStart, TILE32_SLAB_CELLS + 1),
        nonEmptyMask: new Uint32Array(buf, e.nonEmptyMask, TILE32_MASK_WORDS),
        cellSlabMask: new Uint32Array(buf, e.cellSlabMask, TILE32_CELLS),
        hotListOut: new Int32Array(buf, e.hotListOut, TILE32_HOT_CAP),
        hotInEpoch: new Int32Array(buf, e.hotInEpoch, TILE32_HOT_CAP),
        cellBounds: new Float32Array(buf, e.cellBounds, TILE32_CELLS * 9),
        epochMetaI32: new Int32Array(buf, e.epochMeta, 32),
        epochMetaF64: new Float64Array(buf, e.epochMeta, 16),
      };
    };
    this._wasmEpoch = makeEpochViews(this._wasmEpochOffsets);
    this._wasmEpochBack = bindBack ? makeEpochViews(this._wasmEpochBackOffsets) : null;
  }

  ensureEpochBackBuffer() {
    if (this._wasmEpochBack) return true;
    if (this._wasmEpochBackDisabled || !this._wasmMemory || !this._wasmEpochBackOffsets) return false;
    const targetPages = Math.max(1, Math.ceil(this._wasmBackTotalBytes / 65536));
    const curPages = this._wasmMemory.buffer.byteLength >>> 16;
    if (targetPages > curPages) {
      try {
        this._wasmMemory.grow(targetPages - curPages);
      } catch {
        this._wasmEpochBackDisabled = true;
        return false;
      }
    }
    this._bindWasmViews(this._wasmCap, true);
    return Boolean(this._wasmEpochBack);
  }

  swapWasmEpochBuffers() {
    if (!this._wasmEpochBack || !this._wasmEpochBackOffsets) return false;
    const tmpE = this._wasmEpoch;
    const tmpO = this._wasmEpochOffsets;
    this._wasmEpoch = this._wasmEpochBack;
    this._wasmEpochOffsets = this._wasmEpochBackOffsets;
    this._wasmEpochBack = tmpE;
    this._wasmEpochBackOffsets = tmpO;
    return true;
  }

  _reallocate(newCap) {
    const cap = Math.max(16, newCap | 0);
    const keep = Math.min(this.length, cap);

    const oldX = this.x;
    const oldY = this.y;
    const oldVx = this.vx;
    const oldVy = this.vy;
    const oldPacked = this.packed;

    this._allocArrays(cap);
    this.capacity = cap;

    if (keep > 0) {
      this.x.set(oldX.subarray(0, keep));
      this.y.set(oldY.subarray(0, keep));
      this.vx.set(oldVx.subarray(0, keep));
      this.vy.set(oldVy.subarray(0, keep));
      this.packed.set(oldPacked.subarray(0, keep));
    }
    this.length = keep;
  }

  _ensureCapacity(minCap) {
    if (minCap <= this.capacity) return;
    let cap = this.capacity;
    while (cap < minCap) {
      if (cap < 65536) {
        cap = cap * 2;
      } else {
        // 1.5x growth aligned to 16384-rock (64 KiB for 4B arrays, 256 KiB for 16B bucketProxy) page boundaries.
        cap = (Math.ceil(cap * 1.5) + 16383) & ~16383;
      }
    }
    if (this._wasmInst) {
      const maxCap = getMaxDenseRockCap();
      if (cap > maxCap && minCap <= maxCap) cap = maxCap;
    }
    this._reallocate(cap);
  }

  reserve(minCap) {
    if (minCap <= this.capacity) return;
    this._reallocate(minCap);
  }

  get aliveCount() {
    return Math.max(0, this.length - this.deadCount);
  }

  shrinkTo(cap = 64) {
    this.length = 0;
    this.deadCount = 0;
    this.hasDead = false;
    this.hasUnboundedMotion = false;
    this.maxSize = 0;
    this.overflow = null;
    const target = Math.max(16, cap | 0);
    if (this.capacity !== target) {
      this._allocArrays(target);
      this.capacity = target;
    }
  }

  clear() {
    this.length = 0;
    this.deadCount = 0;
    this.hasDead = false;
    this.hasUnboundedMotion = false;
    this.maxSize = 0;
    this.overflow = null;
  }

  truncate(newLen) {
    const n = Math.max(0, newLen | 0);
    if (n === 0) {
      this.clear();
      return;
    }
    if (n >= this.length) return;
    if (this.deadCount > 0) {
      let removedDead = 0;
      for (let i = n; i < this.length; i++) {
        if (this.isDead(i)) removedDead++;
      }
      this.deadCount = Math.max(0, this.deadCount - removedDead);
      this.hasDead = this.deadCount > 0;
    }
    if (this.overflow) {
      for (const k of this.overflow.keys()) {
        if (k >= n) this.overflow.delete(k);
      }
      if (this.overflow.size === 0) this.overflow = null;
    }
    this.length = n;
  }

  expandTo(newLen) {
    const n = Math.max(0, newLen | 0);
    const oldLen = this.length;
    if (n <= oldLen) return;
    this._ensureCapacity(n);
    const deadPacked = packRockMeta(24, 0, 0, 1, 0, true);
    for (let i = oldLen; i < n; i++) {
      this.x[i] = 0;
      this.y[i] = 0;
      this.vx[i] = 0;
      this.vy[i] = 0;
      this.packed[i] = deadPacked;
      if (this.overflow) this.overflow.delete(i);
    }
    if (this.overflow && this.overflow.size === 0) this.overflow = null;
    this.deadCount += n - oldLen;
    this.hasDead = true;
    this.length = n;
  }

  _ensureOverflow(idx) {
    if (!this.overflow) this.overflow = new Map();
    let entry = this.overflow.get(idx);
    if (!entry) {
      const p = this.packed[idx];
      entry = {
        size: unpackRockSize(p),
        ix: unpackRockIx(p),
        iy: unpackRockIy(p),
        frame: unpackRockFrame(p),
        spin: unpackRockSpin(p),
        dead: p < 0,
      };
      this.overflow.set(idx, entry);
    }
    return entry;
  }

  getSize(idx) {
    const ov = this.overflow?.get(idx);
    return ov ? ov.size : unpackRockSize(this.packed[idx]);
  }
  setSize(idx, v) {
    if (v > this.maxSize) this.maxSize = v;
    const ov = this.overflow?.get(idx);
    if (ov) { ov.size = v; return; }
    if (v === 24 || v === 32 || v === 48 || v === 64) {
      const sc = v === 24 ? 0 : (v === 32 ? 1 : (v === 48 ? 2 : 3));
      this.packed[idx] = (this.packed[idx] & ~0x00300000) | (sc << 20);
    } else {
      this._ensureOverflow(idx).size = v;
    }
  }
  getIx(idx) {
    const ov = this.overflow?.get(idx);
    return ov ? ov.ix : unpackRockIx(this.packed[idx]);
  }
  setIx(idx, v) {
    const ov = this.overflow?.get(idx);
    if (ov) { ov.ix = v; return; }
    if (v >= -ROCK_PACK_BIAS && v <= 1023 - ROCK_PACK_BIAS) {
      this.packed[idx] = (this.packed[idx] & ~0x000ffc00) | (((v + ROCK_PACK_BIAS) & 1023) << 10);
    } else {
      this._ensureOverflow(idx).ix = v;
    }
  }
  getIy(idx) {
    const ov = this.overflow?.get(idx);
    return ov ? ov.iy : unpackRockIy(this.packed[idx]);
  }
  setIy(idx, v) {
    const ov = this.overflow?.get(idx);
    if (ov) { ov.iy = v; return; }
    if (v >= -ROCK_PACK_BIAS && v <= 1023 - ROCK_PACK_BIAS) {
      this.packed[idx] = (this.packed[idx] & ~0x000003ff) | ((v + ROCK_PACK_BIAS) & 1023);
    } else {
      this._ensureOverflow(idx).iy = v;
    }
  }
  getFrame(idx) {
    const ov = this.overflow?.get(idx);
    return ov ? ov.frame : unpackRockFrame(this.packed[idx]);
  }
  setFrame(idx, v) {
    const ov = this.overflow?.get(idx);
    if (ov) { ov.frame = v; return; }
    if (v >= 1 && v <= 32) {
      this.packed[idx] = (this.packed[idx] & ~0x07c00000) | (((v - 1) & 31) << 22);
    } else {
      this._ensureOverflow(idx).frame = v;
    }
  }
  getSpin(idx) {
    const ov = this.overflow?.get(idx);
    return ov ? ov.spin : unpackRockSpin(this.packed[idx]);
  }
  setSpin(idx, v) {
    const ov = this.overflow?.get(idx);
    if (ov) { ov.spin = v; return; }
    if (v >= -1 && v <= 1) {
      const sc = v === -1 ? 0 : (v === 0 ? 1 : 2);
      this.packed[idx] = (this.packed[idx] & ~0x18000000) | (sc << 27);
    } else {
      this._ensureOverflow(idx).spin = v;
    }
  }
  isDead(idx) {
    const ov = this.overflow?.get(idx);
    return ov ? ov.dead : this.packed[idx] < 0;
  }
  setDead(idx, v) {
    const dead = Boolean(v);
    const ov = this.overflow?.get(idx);
    const wasDead = ov ? ov.dead : this.packed[idx] < 0;
    if (dead !== wasDead) {
      if (dead) {
        this.deadCount++;
        this.hasDead = true;
        if (this._onDead) this._onDead();
      } else {
        this.deadCount = Math.max(0, this.deadCount - 1);
      }
    } else if (dead) {
      this.hasDead = true;
      if (this._onDead) this._onDead();
    }
    if (ov) ov.dead = dead;
    if (dead) this.packed[idx] |= 0x80000000;
    else this.packed[idx] &= 0x7fffffff;
  }

  add(size, x, y, vx, vy, frame, spin, dead = false, ixOverride = null, iyOverride = null) {
    const idx = this.length;
    if (idx >= this.capacity) {
      this._ensureCapacity(idx + 1);
    }
    const ix = ixOverride !== null ? ixOverride : Math.round(x);
    const iy = iyOverride !== null ? iyOverride : Math.round(y);
    const sp = spin === -1 ? -1 : (spin === 0 ? 0 : 1);
    const isDead = Boolean(dead);
    if (size > this.maxSize) this.maxSize = size;
    if (isDead) {
      this.deadCount++;
      this.hasDead = true;
      if (this._onDead) this._onDead();
    }
    if (!(vx >= -24 && vx <= 24 && vy >= -24 && vy <= 24 && x >= -64 && x < 564 && y >= -64 && y < 528)) {
      this.hasUnboundedMotion = true;
    }
    this.x[idx] = x;
    this.y[idx] = y;
    this.vx[idx] = vx;
    this.vy[idx] = vy;
    if (fitsPacked(size, ix, iy, frame, sp)) {
      if (this.overflow) {
        this.overflow.delete(idx);
        if (this.overflow.size === 0) this.overflow = null;
      }
      this.packed[idx] = packRockMeta(size, ix, iy, frame, sp, isDead);
    } else {
      this.packed[idx] = isDead ? (1 << 31) : 0;
      if (!this.overflow) this.overflow = new Map();
      this.overflow.set(idx, { size, ix, iy, frame, spin: sp, dead: isDead });
    }
    this.length = idx + 1;
    return idx;
  }

  spawnEdgeRocksBatch(count, seed, fastRocks, babyRocks) {
    const n = Math.max(0, count | 0);
    this._ensureCapacity(n);
    this.clear();
    if (n === 0) return 0;
    this.maxSize = babyRocks ? 24 : 64;
    if (this._wasmInst?.exports.spawnEdgeRocksWasm && isWasmSimdEnabled()) {
      const o = this._wasmOffsets;
      const flags = (fastRocks ? 1 : 0) | (babyRocks ? 2 : 0) | (this.isDenseF32 ? 4 : 0);
      this._wasmInst.exports.spawnEdgeRocksWasm(
        o.x, o.y, o.vx, o.vy, o.packed, n, seed | 0, flags
      );
    } else {
      spawnEdgeRocksJs(this, n, seed, fastRocks, babyRocks);
    }
    this.length = n;
    return n;
  }

  push(obj) {
    if (!obj || typeof obj !== 'object') return this.length;
    const size = obj.size || 24;
    this.add(
      size,
      Number.isFinite(obj.x) ? obj.x : 0,
      Number.isFinite(obj.y) ? obj.y : 0,
      Number.isFinite(obj.vx) ? obj.vx : 0,
      Number.isFinite(obj.vy) ? obj.vy : 0,
      obj.frame || 1,
      obj.spin === -1 ? -1 : (obj.spin === 0 ? 0 : 1),
      Boolean(obj.dead),
      Number.isFinite(obj.ix) ? obj.ix : null,
      Number.isFinite(obj.iy) ? obj.iy : null,
    );
    return this.length;
  }

  setAt(idx, obj) {
    const i = idx | 0;
    if (i < 0) return;
    const oldLen = this.length;
    if (i > oldLen) this.expandTo(i);
    else if (i >= this.capacity) this._ensureCapacity(i + 1);
    const wasExisting = i < oldLen;
    const wasDead = wasExisting ? this.isDead(i) : false;
    if (i >= this.length) this.length = i + 1;
    const size = obj?.size || 24;
    const x = Number.isFinite(obj?.x) ? obj.x : 0;
    const y = Number.isFinite(obj?.y) ? obj.y : 0;
    const ix = Number.isFinite(obj?.ix) ? obj.ix : Math.round(x);
    const iy = Number.isFinite(obj?.iy) ? obj.iy : Math.round(y);
    const frame = obj?.frame || 1;
    const spin = obj?.spin === -1 ? -1 : (obj?.spin === 0 ? 0 : 1);
    const dead = Boolean(obj?.dead);
    if (size > this.maxSize) this.maxSize = size;
    if (wasExisting) {
      if (dead && !wasDead) this.deadCount++;
      else if (!dead && wasDead) this.deadCount = Math.max(0, this.deadCount - 1);
    } else if (dead) {
      this.deadCount++;
    }
    if (dead) {
      this.hasDead = true;
      if (this._onDead) this._onDead();
    }
    this.x[i] = x;
    this.y[i] = y;
    const vx = Number.isFinite(obj?.vx) ? obj.vx : 0;
    const vy = Number.isFinite(obj?.vy) ? obj.vy : 0;
    if (!(vx >= -24 && vx <= 24 && vy >= -24 && vy <= 24 && x >= -64 && x < 564 && y >= -64 && y < 528)) {
      this.hasUnboundedMotion = true;
    }
    this.vx[i] = vx;
    this.vy[i] = vy;
    if (fitsPacked(size, ix, iy, frame, spin)) {
      if (this.overflow) {
        this.overflow.delete(i);
        if (this.overflow.size === 0) this.overflow = null;
      }
      this.packed[i] = packRockMeta(size, ix, iy, frame, spin, dead);
    } else {
      this.packed[i] = dead ? (1 << 31) : 0;
      if (!this.overflow) this.overflow = new Map();
      this.overflow.set(i, { size, ix, iy, frame, spin, dead });
    }
  }

  view(idx) {
    return new RockView(this, idx);
  }

  scratchView(idx) {
    this._scratchView._idx = idx;
    return this._scratchView;
  }

  snapshotAt(idx) {
    const sz = this.getSize(idx);
    const r = rockRadius(sz);
    return {
      kind: 'rock',
      size: sz,
      x: this.x[idx],
      y: this.y[idx],
      ix: this.getIx(idx),
      iy: this.getIy(idx),
      vx: this.vx[idx],
      vy: this.vy[idx],
      width: sz,
      height: sz,
      radius: r,
      mass: r,
      hasFriction: false,
      frame: this.getFrame(idx),
      spin: this.getSpin(idx),
      dead: this.isDead(idx),
    };
  }

  compact() {
    const len = this.length;
    if (!this.overflow && this._wasmInst?.exports?.compactRocksWasm && isWasmSimdEnabled()) {
      const o = this._wasmOffsets;
      const compactFn = this.isDenseF32
        ? this._wasmInst.exports.compactRocksWasmF32
        : this._wasmInst.exports.compactRocksWasm;
      const write = compactFn(o.packed, o.x, o.y, o.vx, o.vy, len);
      this.length = write;
      this.deadCount = 0;
      this.hasDead = false;
      return write;
    }
    const packed = this.packed;
    let write = 0;
    while (write < len && packed[write] >= 0) write++;
    if (write === len) {
      this.deadCount = 0;
      this.hasDead = false;
      return len;
    }

    const x = this.x;
    const y = this.y;
    const vx = this.vx;
    const vy = this.vy;
    const ov = this.overflow;
    let nextOv = ov ? new Map() : null;
    if (nextOv && ov) {
      for (let i = 0; i < write; i++) {
        const entry = ov.get(i);
        if (entry) nextOv.set(i, entry);
      }
    }

    for (let read = write + 1; read < len; read++) {
      if (packed[read] >= 0) {
        x[write] = x[read];
        y[write] = y[read];
        vx[write] = vx[read];
        vy[write] = vy[read];
        packed[write] = packed[read];
        if (nextOv) {
          const entry = ov.get(read);
          if (entry) nextOv.set(write, entry);
        }
        write++;
      }
    }
    if (nextOv && nextOv.size === 0) nextOv = null;
    this.overflow = nextOv;
    this.length = write;
    this.deadCount = 0;
    this.hasDead = false;
    return write;
  }

  compactIfNeeded(minDead = 2048, smallWaveLimit = 4096) {
    if (!this.hasDead && this.deadCount === 0) return false;
    if (
      this.length < smallWaveLimit ||
      this.deadCount >= this.length ||
      this.deadCount >= Math.max(minDead, this.length >>> 4)
    ) {
      this.compact();
      return true;
    }
    return false;
  }

  *[Symbol.iterator]() {
    for (let i = 0; i < this.length; i++) {
      yield this.view(i);
    }
  }
}

function parseArrayIndex(prop, len) {
  if (typeof prop !== 'string' || prop.length === 0) return -1;
  const c0 = prop.charCodeAt(0);
  if (c0 < 48 || c0 > 57) return -1;
  const n = Number(prop);
  if (!Number.isInteger(n) || n < 0 || n >= len || String(n) !== prop) return -1;
  return n;
}

export function createRockArrayFacade(pool, beforeElementAccess = null) {
  const target = [];
  const flush = () => {
    if (beforeElementAccess) beforeElementAccess();
  };
  return new Proxy(target, {
    get(_t, prop, receiver) {
      if (prop === 'isRockPool') return true;
      if (prop === '_pool') {
        flush();
        return pool;
      }
      if (prop === 'length') return pool.length;
      if (prop === Symbol.iterator) {
        return () => {
          flush();
          return pool[Symbol.iterator]();
        };
      }
      if (prop === 'push') {
        return (...items) => {
          flush();
          for (let i = 0; i < items.length; i++) pool.push(items[i]);
          return pool.length;
        };
      }
      if (prop === 'pop') {
        return () => {
          flush();
          if (pool.length === 0) return undefined;
          const s = pool.snapshotAt(pool.length - 1);
          pool.truncate(pool.length - 1);
          return s;
        };
      }
      if (prop === 'map') {
        return (fn, thisArg) => {
          flush();
          const out = new Array(pool.length);
          for (let i = 0; i < pool.length; i++) out[i] = fn.call(thisArg, pool.view(i), i, receiver);
          return out;
        };
      }
      if (prop === 'filter') {
        return (fn, thisArg) => {
          flush();
          const out = [];
          for (let i = 0; i < pool.length; i++) {
            const v = pool.view(i);
            if (fn.call(thisArg, v, i, receiver)) out.push(v);
          }
          return out;
        };
      }
      if (prop === 'slice') {
        return (start = 0, end = pool.length) => {
          flush();
          const len = pool.length;
          const s = start < 0 ? Math.max(len + start, 0) : Math.min(start, len);
          const e = end < 0 ? Math.max(len + end, 0) : Math.min(end, len);
          const out = [];
          for (let i = s; i < e; i++) out.push(pool.view(i));
          return out;
        };
      }
      if (prop === 'forEach') {
        return (fn, thisArg) => {
          flush();
          for (let i = 0; i < pool.length; i++) fn.call(thisArg, pool.view(i), i, receiver);
        };
      }
      if (prop === 'some') {
        return (fn, thisArg) => {
          flush();
          for (let i = 0; i < pool.length; i++) {
            if (fn.call(thisArg, pool.view(i), i, receiver)) return true;
          }
          return false;
        };
      }
      if (prop === 'every') {
        return (fn, thisArg) => {
          flush();
          for (let i = 0; i < pool.length; i++) {
            if (!fn.call(thisArg, pool.view(i), i, receiver)) return false;
          }
          return true;
        };
      }
      if (prop === 'find') {
        return (fn, thisArg) => {
          flush();
          for (let i = 0; i < pool.length; i++) {
            const v = pool.view(i);
            if (fn.call(thisArg, v, i, receiver)) return v;
          }
          return undefined;
        };
      }
      if (prop === 'findIndex') {
        return (fn, thisArg) => {
          flush();
          for (let i = 0; i < pool.length; i++) {
            if (fn.call(thisArg, pool.view(i), i, receiver)) return i;
          }
          return -1;
        };
      }
      const idx = parseArrayIndex(prop, pool.length);
      if (idx !== -1) {
        flush();
        return pool.view(idx);
      }
      return Reflect.get(target, prop, receiver);
    },
    set(_t, prop, value) {
      if (prop === 'length') {
        flush();
        const n = Math.max(0, Number(value) | 0);
        if (n < pool.length) {
          pool.truncate(n);
        } else if (n > pool.length) {
          pool.expandTo(n);
        }
        return true;
      }
      if (typeof prop === 'string' && prop.length > 0) {
        const c0 = prop.charCodeAt(0);
        if (c0 >= 48 && c0 <= 57) {
          const n = Number(prop);
          if (Number.isInteger(n) && n >= 0 && String(n) === prop) {
            flush();
            pool.setAt(n, value);
            return true;
          }
        }
      }
      return Reflect.set(_t, prop, value);
    },
    has(_t, prop) {
      if (parseArrayIndex(prop, pool.length) !== -1) return true;
      return Reflect.has(_t, prop);
    },
    ownKeys() {
      const keys = new Array(pool.length + 1);
      for (let i = 0; i < pool.length; i++) keys[i] = String(i);
      keys[pool.length] = 'length';
      return keys;
    },
    getOwnPropertyDescriptor(_t, prop) {
      if (prop === 'length') {
        return { value: pool.length, writable: true, enumerable: false, configurable: false };
      }
      const idx = parseArrayIndex(prop, pool.length);
      if (idx !== -1) {
        return { value: pool.view(idx), writable: true, enumerable: true, configurable: true };
      }
      return Reflect.getOwnPropertyDescriptor(_t, prop);
    },
  });
}
