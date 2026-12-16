/*
 * Virtualized Streaming Front-Reservoir for ultra-high YAAC waves (100M–1B+ rocks).
 *
 * Contained inside mods/ so src/ and webgl/ stay 100% pure for physical waves
 * below threshold. Provides exact BigInt rock-count accounting, deterministic
 * border-rock PRNG replenishment, and O(1) Save/Load state serialization across
 * both CPU/WASM and WebGPU execution paths.
 */

import { DIR_COUNT, VIRTUAL_HEIGHT, VIRTUAL_WIDTH } from '../src/constants.js';

export const DEFAULT_CPU_RESERVOIR_THRESHOLD = 11_000_000;
export const DEFAULT_CPU_RESERVOIR_WINDOW = 131_072;
export const DEFAULT_GPU_RESERVOIR_THRESHOLD = 30_000_000;
export const DEFAULT_GPU_RESERVOIR_WINDOW = 4_000_000;
export const DEFAULT_GPU_MOBILE_RESERVOIR_WINDOW = 2_000_000;
export const RESERVOIR_ACCUM_SCALE = 1_000_000_000n;

export const ROCK_KILLS_PER_TIER = Object.freeze({
  64: 10n,
  48: 5n,
  32: 3n,
  24: 1n,
});

export function toWaveBigInt(waveNum) {
  if (typeof waveNum === 'bigint') {
    return waveNum > 1n ? waveNum : 1n;
  }
  if (typeof waveNum === 'string') {
    const cleaned = waveNum.trim().replace(/,/g, '');
    if (/^\d+$/.test(cleaned)) {
      const b = BigInt(cleaned);
      return b > 1n ? b : 1n;
    }
  }
  const n = Math.trunc(Number(waveNum));
  if (!Number.isFinite(n) || n <= 1) return 1n;
  return BigInt(n);
}

export function toNonNegBigInt(val, fallback = 0n) {
  if (typeof val === 'bigint') return val >= 0n ? val : fallback;
  if (typeof val === 'string') {
    const cleaned = val.trim().replace(/,/g, '');
    if (/^\d+$/.test(cleaned)) return BigInt(cleaned);
    return fallback;
  }
  const n = Math.trunc(Number(val));
  if (!Number.isFinite(n) || n < 0) return fallback;
  return BigInt(n);
}

export function computeWaveModifiersBigInt(waveNum) {
  const w = toWaveBigInt(waveNum);
  return {
    wave: w,
    fastRocks: w % 3n === 0n,
    babyRocks: w % 4n === 0n,
    justMiners: w % 5n === 0n,
    bonusORama: w % 11n === 0n,
  };
}

// Exact YAAC wave rock count in BigInt matching src/engine.js:1175-1176:
//   count = floor(wave / 2) + 3; if (wave % 4 === 0) count *= 5;
export function computeWaveRockCountBigInt(waveNum) {
  const w = toWaveBigInt(waveNum);
  let count = (w / 2n) + 3n;
  if (w % 4n === 0n) count *= 5n;
  return count;
}

// Deterministic PCG hash matching SPAWN_WAVE_WGSL in mods/gpu-easy-shaders.js.
export function pcgHash32(v) {
  let state = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const shift = ((state >>> 28) + 4) & 31;
  let word = Math.imul(((state >>> shift) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

export function u01FromHash(h) {
  return (h & 0x00ffffff) / 16777216;
}

export function generateEdgeRockParams(waveNum, seqIdx, seed, fastRocks, babyRocks) {
  const w32 = Number(toWaveBigInt(waveNum) & 0xffffffffn) >>> 0;
  const key = ((seqIdx >>> 0) ^ Math.imul(w32, 0x9e3779b9) ^ (seed >>> 0)) >>> 0;
  const h0 = pcgHash32(key);
  const h1 = pcgHash32(h0);
  const h2 = pcgHash32(h1);
  const h3 = pcgHash32(h2);
  const h4 = pcgHash32(h3);
  const h5 = pcgHash32(h4);
  const h6 = pcgHash32(h5);

  const size = babyRocks ? 24 : 64;
  let x;
  let y;
  if ((h0 & 1) === 0) {
    x = 32 - u01FromHash(h1) * 64;
    y = Math.floor(u01FromHash(h2) * VIRTUAL_HEIGHT);
  } else {
    x = Math.floor(u01FromHash(h1) * VIRTUAL_WIDTH);
    y = 32 - u01FromHash(h2) * 64;
  }
  let vx = u01FromHash(h3) * 5 - 2.5;
  let vy = u01FromHash(h4) * 5 - 2.5;
  if (fastRocks) {
    vx *= 2;
    vy *= 2;
  }
  const frame = (h5 % DIR_COUNT) + 1;
  const spin = (h6 & 1) === 0 ? 1 : -1;
  return { size, x, y, vx, vy, frame, spin };
}

export function addCounterPreserveInt(prev, delta) {
  if (typeof delta === 'bigint') {
    if (delta === 0n) return prev;
    if (typeof prev === 'bigint') return prev + delta;
    const base = BigInt(Math.trunc(Number(prev) || 0));
    const next = base + delta;
    const maxSafe = BigInt(Number.MAX_SAFE_INTEGER);
    return next <= maxSafe && next >= -maxSafe ? Number(next) : next;
  }
  const d = Math.trunc(Number(delta) || 0);
  if (d === 0) return prev;
  if (typeof prev === 'bigint') return prev + BigInt(d);
  const next = prev + d;
  if (next > Number.MAX_SAFE_INTEGER) {
    return BigInt(prev) + BigInt(d);
  }
  return next;
}

export class RockReservoir {
  constructor({
    threshold = DEFAULT_CPU_RESERVOIR_THRESHOLD,
    windowSize = DEFAULT_CPU_RESERVOIR_WINDOW,
  } = {}) {
    this.defaultThreshold = toNonNegBigInt(threshold, BigInt(DEFAULT_CPU_RESERVOIR_THRESHOLD));
    this.defaultWindowSize = Math.max(1, Math.trunc(Number(windowSize) || DEFAULT_CPU_RESERVOIR_WINDOW));
    this.reset();
  }

  reset() {
    this.active = false;
    this.wave = 1;
    this.waveBigInt = 1n;
    this.totalInitial = 0n;
    this.threshold = this.defaultThreshold;
    this.windowSize = this.defaultWindowSize;
    this.reserveRemaining = 0n;
    this.fastRocks = false;
    this.babyRocks = false;
    this.justMiners = false;
    this.bonusORama = false;
    this.rockSize = 64;
    this.perReserveKills = 10n;
    this.seed = 1;
    this.streamSeq = 0;
    this.replenishedTotal = 0n;
    this.ramKillAccumScaled = 0n;
    this.inFlightBudget = 0n;
    this.budgetQueue = [];
  }

  configureDefaults({ threshold, windowSize } = {}) {
    if (threshold !== undefined && threshold !== null) {
      this.defaultThreshold = toNonNegBigInt(threshold, this.defaultThreshold);
    }
    if (windowSize !== undefined && windowSize !== null) {
      const w = Math.trunc(Number(windowSize));
      if (Number.isFinite(w) && w >= 1) this.defaultWindowSize = w;
    }
  }

  initWave(waveNum, opts = {}) {
    const w = toWaveBigInt(waveNum);
    const totalInitial = computeWaveRockCountBigInt(w);
    const mods = computeWaveModifiersBigInt(w);
    const threshold = opts.threshold !== undefined && opts.threshold !== null
      ? toNonNegBigInt(opts.threshold, this.defaultThreshold)
      : this.defaultThreshold;
    const windowSize = opts.windowSize !== undefined && opts.windowSize !== null
      ? Math.max(1, Math.trunc(Number(opts.windowSize) || this.defaultWindowSize))
      : this.defaultWindowSize;
    const seed = (opts.seed !== undefined && opts.seed !== null ? (Number(opts.seed) >>> 0) : 1) || 1;

    this.waveBigInt = w;
    this.wave = w <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(w) : Number.MAX_SAFE_INTEGER;
    this.totalInitial = totalInitial;
    this.threshold = threshold;
    this.windowSize = windowSize;
    this.fastRocks = mods.fastRocks;
    this.babyRocks = mods.babyRocks;
    this.justMiners = mods.justMiners;
    this.bonusORama = mods.bonusORama;
    this.rockSize = mods.babyRocks ? 24 : 64;
    this.perReserveKills = mods.babyRocks ? 1n : 10n;
    this.seed = seed;
    this.replenishedTotal = 0n;
    this.ramKillAccumScaled = 0n;
    this.inFlightBudget = 0n;
    this.budgetQueue = [];

    if (totalInitial <= threshold) {
      this.active = false;
      this.reserveRemaining = 0n;
      this.streamSeq = 0;
      const countNum = Number(totalInitial);
      return {
        active: false,
        totalInitial,
        initialSpawnCount: countNum,
        reserveRemaining: 0n,
        windowSize,
        threshold,
      };
    }

    const winBig = BigInt(windowSize);
    const initialSpawnBig = opts.initialMaterialized !== undefined && opts.initialMaterialized !== null
      ? toNonNegBigInt(opts.initialMaterialized, winBig)
      : (totalInitial < winBig ? totalInitial : winBig);
    const clampedInitialBig = initialSpawnBig > totalInitial ? totalInitial : initialSpawnBig;
    const initialSpawnCount = Number(clampedInitialBig);
    const reserveRemaining = opts.reserveRemaining !== undefined && opts.reserveRemaining !== null
      ? toNonNegBigInt(opts.reserveRemaining, totalInitial - clampedInitialBig)
      : (totalInitial - clampedInitialBig);

    this.active = true;
    this.reserveRemaining = reserveRemaining;
    this.ramKillAccumScaled = reserveRemaining > 0n ? toNonNegBigInt(opts.ramKillAccumScaled, 0n) : 0n;
    this.streamSeq = (opts.streamSeq !== undefined && opts.streamSeq !== null)
      ? (Number(opts.streamSeq) >>> 0)
      : (initialSpawnCount >>> 0);

    return {
      active: true,
      totalInitial,
      initialSpawnCount,
      reserveRemaining: this.reserveRemaining,
      windowSize,
      threshold,
    };
  }

  restore(saved) {
    if (!saved || !saved.active) {
      this.reset();
      return false;
    }
    const w = toWaveBigInt(saved.wave ?? 1);
    const mods = computeWaveModifiersBigInt(w);
    const totalInitial = toNonNegBigInt(saved.totalInitial, computeWaveRockCountBigInt(w));
    const windowSize = Math.max(1, Math.trunc(Number(saved.windowSize) || this.defaultWindowSize));
    const threshold = toNonNegBigInt(saved.threshold, this.defaultThreshold);
    const reserveRemaining = toNonNegBigInt(saved.reserveRemaining, 0n);

    this.active = true;
    this.waveBigInt = w;
    this.wave = w <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(w) : Number.MAX_SAFE_INTEGER;
    this.totalInitial = totalInitial;
    this.threshold = threshold;
    this.windowSize = windowSize;
    this.reserveRemaining = reserveRemaining;
    this.fastRocks = saved.fastRocks !== undefined ? Boolean(saved.fastRocks) : mods.fastRocks;
    this.babyRocks = saved.babyRocks !== undefined ? Boolean(saved.babyRocks) : mods.babyRocks;
    this.justMiners = saved.justMiners !== undefined ? Boolean(saved.justMiners) : mods.justMiners;
    this.bonusORama = saved.bonusORama !== undefined ? Boolean(saved.bonusORama) : mods.bonusORama;
    this.rockSize = this.babyRocks ? 24 : 64;
    this.perReserveKills = this.babyRocks ? 1n : 10n;
    this.seed = (Number(saved.seed) >>> 0) || 1;
    this.streamSeq = (Number(saved.streamSeq) >>> 0) || 0;
    this.replenishedTotal = toNonNegBigInt(saved.replenishedTotal, 0n);
    this.ramKillAccumScaled = reserveRemaining > 0n ? toNonNegBigInt(saved.ramKillAccumScaled, 0n) : 0n;
    this.inFlightBudget = 0n;
    this.budgetQueue = [];
    return true;
  }

  serialize() {
    if (!this.active) return null;
    return {
      active: true,
      wave: this.waveBigInt <= BigInt(Number.MAX_SAFE_INTEGER) ? this.wave : this.waveBigInt.toString(),
      totalInitial: this.totalInitial.toString(),
      threshold: this.threshold.toString(),
      windowSize: this.windowSize,
      reserveRemaining: this.reserveRemaining.toString(),
      seed: this.seed >>> 0,
      streamSeq: this.streamSeq >>> 0,
      fastRocks: this.fastRocks,
      babyRocks: this.babyRocks,
      justMiners: this.justMiners,
      bonusORama: this.bonusORama,
      replenishedTotal: this.replenishedTotal.toString(),
      ramKillAccumScaled: this.ramKillAccumScaled.toString(),
    };
  }

  // Proportionally absorb unspawned reservoir roots when Destructo Shield rams materialized rocks.
  // Preserves exact wave conservation (materialized + reserve + killed === initial) using fixed-point BigInt
  // accumulation and respects inFlightBudget so async GPU replenishes can never double-spend reserve roots.
  absorbShieldRamKills({ ramKills = 0, matAliveBefore = 0, matTotalKillsBefore = null } = {}) {
    const empty = {
      rootsAbsorbed: 0n,
      killsAbsorbed: 0n,
      scoreDelta: 0n,
      bySize: { 64: 0n, 48: 0n, 32: 0n, 24: 0n },
    };
    if (!this.active || this.reserveRemaining <= 0n) {
      this.ramKillAccumScaled = 0n;
      return empty;
    }
    const availableReserve = this.reserveRemaining > this.inFlightBudget
      ? (this.reserveRemaining - this.inFlightBudget)
      : 0n;
    if (availableReserve <= 0n) return empty;
    const rk = toNonNegBigInt(ramKills, 0n);
    if (rk <= 0n) return empty;

    const perRoot = this.perReserveKills;
    const resKillsRem = availableReserve * perRoot;
    const matKillsDenom = matTotalKillsBefore !== null && matTotalKillsBefore !== undefined
      ? toNonNegBigInt(matTotalKillsBefore, 0n)
      : (toNonNegBigInt(matAliveBefore, 0n) * perRoot);
    const safeDenom = matKillsDenom > 0n ? matKillsDenom : rk;

    const deltaKillsScaled = (rk * resKillsRem * RESERVOIR_ACCUM_SCALE) / safeDenom;
    const totalKillsScaled = this.ramKillAccumScaled + deltaKillsScaled;
    const rootUnitScaled = perRoot * RESERVOIR_ACCUM_SCALE;
    let rootsAbsorbed = totalKillsScaled / rootUnitScaled;
    let nextAccumScaled = totalKillsScaled % rootUnitScaled;

    if (rootsAbsorbed >= availableReserve) {
      rootsAbsorbed = availableReserve;
      nextAccumScaled = 0n;
    }

    this.ramKillAccumScaled = nextAccumScaled;
    if (rootsAbsorbed <= 0n) return empty;

    this.reserveRemaining -= rootsAbsorbed;
    if (this.reserveRemaining === 0n) {
      this.ramKillAccumScaled = 0n;
    }

    if (this.babyRocks) {
      return {
        rootsAbsorbed,
        killsAbsorbed: rootsAbsorbed,
        scoreDelta: rootsAbsorbed * 250n,
        bySize: { 64: 0n, 48: 0n, 32: 0n, 24: rootsAbsorbed },
      };
    }
    return {
      rootsAbsorbed,
      killsAbsorbed: rootsAbsorbed * 10n,
      scoreDelta: rootsAbsorbed * 1900n,
      bySize: {
        64: rootsAbsorbed,
        48: rootsAbsorbed,
        32: rootsAbsorbed * 2n,
        24: rootsAbsorbed * 6n,
      },
    };
  }

  computeNeeded(materializedAlive) {
    if (!this.active || this.reserveRemaining <= 0n) return 0;
    const alive = Math.max(0, Math.trunc(Number(materializedAlive) || 0));
    if (alive >= this.windowSize) return 0;
    const deficit = BigInt(this.windowSize - alive);
    return Number(this.reserveRemaining < deficit ? this.reserveRemaining : deficit);
  }

  consumeBatch(count) {
    if (!this.active || this.reserveRemaining <= 0n) return { count: 0, startSeq: this.streamSeq >>> 0 };
    const req = Math.max(0, Math.trunc(Number(count) || 0));
    if (req <= 0) return { count: 0, startSeq: this.streamSeq >>> 0 };
    const reqBig = BigInt(req);
    const takeBig = this.reserveRemaining < reqBig ? this.reserveRemaining : reqBig;
    const take = Number(takeBig);
    const startSeq = this.streamSeq >>> 0;
    this.reserveRemaining -= takeBig;
    this.replenishedTotal += takeBig;
    this.streamSeq = (startSeq + take) >>> 0;
    return { count: take, startSeq };
  }

  getGpuAvailableBudget() {
    if (!this.active || this.reserveRemaining <= 0n) return 0n;
    const rem = this.reserveRemaining - this.inFlightBudget;
    return rem > 0n ? rem : 0n;
  }

  recordGpuBudgetDispatch(serial, budget) {
    const b = Math.max(0, Math.trunc(Number(budget) || 0));
    if (b <= 0) return;
    const bBig = BigInt(b);
    this.inFlightBudget += bBig;
    this.budgetQueue.push({ serial, budget: bBig });
    this.streamSeq = (this.streamSeq + b) >>> 0;
  }

  settleGpuSync(syncSerial, spawnedCount) {
    const s = Math.max(0, Math.trunc(Number(spawnedCount) || 0));
    if (s > 0 && this.active) {
      const sBig = BigInt(s);
      this.reserveRemaining = this.reserveRemaining >= sBig ? (this.reserveRemaining - sBig) : 0n;
      this.replenishedTotal += sBig;
    }
    if (this.budgetQueue.length > 0) {
      let write = 0;
      for (let i = 0; i < this.budgetQueue.length; i++) {
        const entry = this.budgetQueue[i];
        if (entry.serial <= syncSerial) {
          this.inFlightBudget = this.inFlightBudget >= entry.budget ? (this.inFlightBudget - entry.budget) : 0n;
        } else {
          this.budgetQueue[write++] = entry;
        }
      }
      this.budgetQueue.length = write;
    }
  }

  isWaveCleared(materializedAlive) {
    const alive = Math.max(0, Math.trunc(Number(materializedAlive) || 0));
    if (alive > 0) return false;
    return !this.active || this.reserveRemaining === 0n;
  }

  getRocksLeft(materializedAlive, materializedTotal, bySize, { gpuMode = false } = {}) {
    const matAlive = Math.max(0, Math.trunc(Number(materializedAlive) || 0));
    const matTotal = Math.max(0, Math.trunc(Number(materializedTotal) || 0));
    const baseBySize = {
      64: Number(bySize?.[64] || 0),
      48: Number(bySize?.[48] || 0),
      32: Number(bySize?.[32] || 0),
      24: Number(bySize?.[24] || 0),
    };
    if (!this.active) {
      return {
        live: matAlive,
        total: gpuMode ? matAlive : matTotal,
        bySize: baseBySize,
        ...(gpuMode ? { gpuMode: true } : {}),
      };
    }
    const resRem = this.reserveRemaining;
    const totalLive = BigInt(matAlive) + resRem;
    const totalKills = gpuMode
      ? (BigInt(matAlive) + resRem * this.perReserveKills)
      : (BigInt(matTotal) + resRem * this.perReserveKills);
    const mergedBySize = { ...baseBySize };
    if (!gpuMode) {
      mergedBySize[this.rockSize] = BigInt(mergedBySize[this.rockSize] || 0) + resRem;
    } else {
      mergedBySize[this.rockSize] = resRem;
    }
    return {
      live: totalLive,
      total: totalKills,
      bySize: mergedBySize,
      materializedAlive: matAlive,
      reserveRemaining: resRem,
      windowSize: this.windowSize,
      reservoirActive: true,
      ...(gpuMode ? { gpuMode: true } : {}),
    };
  }
}
