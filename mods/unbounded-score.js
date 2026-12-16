/*
 * Unbounded Score & Live Stats Dashboard mod for Y.A.A.C. v1.1 (1996 David Bollinger).
 *
 * - Enabled by default; cleanly skipped when ?nomods or ?mods=0 is set.
 * - Tracks exact score in BigInt with no 9,999,999 ceiling plus Best Score
 *   persisted in localStorage, pace (pts/min), rock & alien breakdowns, live
 *   marksmanship, bullet vs Destructo Shield ram kills, bonus gems, wave
 *   modifiers, run time, ships lost, hyperspace jumps, and peak rocks on screen
 *   while keeping src/ 100% untouched.
 * - Renders a Win95-beveled SCORE+ Live Stats Dashboard outside #game-window,
 *   ergonomically docked across Desktop, Mobile Portrait, and Mobile Landscape.
 */

import {
  AlienKind,
  BonusKind,
  DEFAULTS,
  DIR_COUNT,
  GameState,
  ROCK_TIERS,
  ROCKSET_COUNT,
  TICK_MS,
  VIRTUAL_HEIGHT,
  VIRTUAL_WIDTH,
  wrapDir,
} from '../src/constants.js';
import { unpackRockSize } from '../src/rocks.js';
import { sanitizeEntityMotion } from '../src/engine.js';
import { DENSE_WASM_SPAWN_THRESHOLD } from '../src/wasm_simd.js';
import { markEpochRockHot } from '../src/spatial_ballistics.js';
import { acquireWindowManager, clampWindowRect } from './window-manager.js';
import { computeWaveRockCount } from './gpu-easy-shaders.js';
import {
  DEFAULT_CPU_RESERVOIR_THRESHOLD,
  DEFAULT_CPU_RESERVOIR_WINDOW,
  RockReservoir,
  addCounterPreserveInt,
  computeWaveModifiersBigInt,
  computeWaveRockCountBigInt,
  generateEdgeRockParams,
  toNonNegBigInt,
} from './rock-reservoir.js';

export {
  DEFAULT_CPU_RESERVOIR_THRESHOLD,
  DEFAULT_CPU_RESERVOIR_WINDOW,
  computeWaveRockCountBigInt,
};

export const STOCK_MAX_SCORE = BigInt(DEFAULTS.maxScore);
export const BEST_SCORE_STORAGE_KEY = 'yaac11.scorePlus.bestScore';
export const SAVE_SLOTS_STORAGE_KEY = 'yaac11.scorePlus.saveSlots.v1';
export const SAVE_SLOT_COUNT = 3;
export const SAVE_PAYLOAD_VERSION = 1;
export const SAVE_PAYLOAD_FORMAT = 'yaac11.scorePlus.save';

export function toNonNegativeBigInt(value) {
  if (typeof value === 'bigint') return value > 0n ? value : 0n;
  if (typeof value === 'string') {
    const cleaned = value.trim().replace(/,/g, '');
    if (/^\d+$/.test(cleaned)) return BigInt(cleaned);
    return 0n;
  }
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n) || n <= 0) return 0n;
  return BigInt(n);
}

export function formatUnboundedScore(value) {
  const safe = toNonNegativeBigInt(value);
  return safe.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

export function formatCount(value) {
  return formatUnboundedScore(value);
}

export function pickScoreFontSize(formatted) {
  const len = String(formatted).length;
  if (len <= 7) return '15px';
  if (len <= 10) return '13px';
  if (len <= 13) return '11px';
  if (len <= 16) return '9.5px';
  return '8.5px';
}

export function formatRunTime(playTicks) {
  const safeTicks = Math.max(0, Math.trunc(Number(playTicks) || 0));
  const totalSec = Math.floor((safeTicks * TICK_MS) / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function computePacePtsPerMin(score, playTicks) {
  const safeScore = toNonNegativeBigInt(score);
  const safeTicks = Math.max(0, Math.trunc(Number(playTicks) || 0));
  if (safeScore <= 0n || safeTicks <= 0) return 0n;
  const elapsedMs = BigInt(safeTicks) * BigInt(TICK_MS);
  return (safeScore * 60000n) / elapsedMs;
}

export function computeRocksPerSec(earnedRocks, playTicks) {
  const safeRocks = Number(toNonNegativeBigInt(earnedRocks));
  const safeTicks = Math.max(0, Math.trunc(Number(playTicks) || 0));
  if (!Number.isFinite(safeRocks) || safeRocks <= 0 || safeTicks <= 0) return 0;
  return (safeRocks * 1000) / (safeTicks * TICK_MS);
}

export function formatRatePerSec(rate) {
  const safe = Number(rate);
  const clamped = Number.isFinite(safe) && safe > 0 ? safe : 0;
  const [intPart, decPart] = clamped.toFixed(1).split('.');
  return `${intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ',')}.${decPart}`;
}

export function formatFps(fps) {
  const safe = Number(fps);
  if (!Number.isFinite(safe) || safe <= 0) return '--';
  return safe.toFixed(1);
}

export function computeMarksmanship(bulletsFired, bulletsHit) {
  const fired = Math.max(0, Math.trunc(Number(bulletsFired) || 0));
  const hits = Math.max(0, Math.trunc(Number(bulletsHit) || 0));
  if (fired <= 0) return 0;
  return Math.trunc((hits * 100) / fired);
}

export function getWaveModifiers(engine) {
  const mods = [];
  if (engine?.fastRocks) mods.push('FAST ROCKS');
  if (engine?.babyRocks) mods.push('BABY ROCKS');
  if (engine?.justMiners) mods.push('JUST MINERS');
  if (engine?.bonusORama) mods.push('BONUS-O-RAMA');
  return mods;
}

// Exact total kills remaining for each rock tier (src/engine.js:927-937):
// 24 -> 0 children (1); 32 -> 2x24 (3); 48 -> 32+24 (5); 64 -> 48+32+24 (10).
export const ROCK_REMAINING_KILLS = Object.freeze({
  64: 10,
  48: 5,
  32: 3,
  24: 1,
});

function isRockListLike(list) {
  return Boolean(list && (Array.isArray(list) || list.isRockPool));
}

export function computeRocksLeft(engine) {
  const bySize = { 64: 0, 48: 0, 32: 0, 24: 0 };
  const raw = engine?.rocks;
  if (!isRockListLike(raw) || raw.length === 0) {
    return { live: 0, total: 0, bySize };
  }
  let live = 0;
  let total = 0;
  if (raw.isRockPool && raw._pool) {
    const pool = raw._pool;
    const len = pool.length;
    const packed = pool.packed;
    const noOverflow = pool.overflow === null;
    for (let i = 0; i < len; i++) {
      if (noOverflow) {
        const p = packed[i];
        if (p < 0) continue;
        live++;
        const sz = unpackRockSize(p);
        if (sz === 64) { bySize[64]++; total += 10; }
        else if (sz === 48) { bySize[48]++; total += 5; }
        else if (sz === 32) { bySize[32]++; total += 3; }
        else if (sz === 24) { bySize[24]++; total += 1; }
        else { total += 1; }
      } else {
        if (pool.isDead(i)) continue;
        live++;
        const sz = pool.getSize(i);
        if (sz === 64) { bySize[64]++; total += 10; }
        else if (sz === 48) { bySize[48]++; total += 5; }
        else if (sz === 32) { bySize[32]++; total += 3; }
        else if (sz === 24) { bySize[24]++; total += 1; }
        else { total += 1; }
      }
    }
    return { live, total, bySize };
  }
  for (let i = 0; i < raw.length; i++) {
    const r = raw[i];
    if (!r || r.dead) continue;
    live++;
    const sz = r.size;
    if (sz === 64 || sz === 48 || sz === 32 || sz === 24) {
      bySize[sz]++;
    }
    total += ROCK_REMAINING_KILLS[sz] || 1;
  }
  return { live, total, bySize };
}

export function formatCompactScore(value) {
  const safe = toNonNegativeBigInt(value);
  if (safe < 1000n) return safe.toString();
  if (safe < 1000000n) return `${(Number(safe) / 1000).toFixed(safe < 10000n ? 1 : 0)}k`;
  if (safe < 1000000000n) return `${(Number(safe / 1000n) / 1000).toFixed(1)}M`;
  if (safe < 1000000000000n) return `${(Number(safe / 1000000n) / 1000).toFixed(1)}B`;
  return `${(Number(safe / 1000000000n) / 1000).toFixed(1)}T`;
}

// Deterministic O(1) BigInt baseline across waves 1..(targetWave - 1) matching src/engine.js:
// - Normal waves (w % 4 !== 0): floor(w/2)+3 size-64 rocks -> each splits into [1x64, 1x48, 2x32, 6x24] = 1,900 pts.
// - Baby waves (w % 4 === 0): (floor(w/2)+3)*5 size-24 rocks -> 250 pts each.
export function computeWaveStartBaseline(targetWave) {
  const waveN = Math.max(1, Math.trunc(Number(targetWave) || 1));
  const M = BigInt(waveN - 1);
  if (M <= 0n) {
    return {
      wave: 1,
      wavesCleared: 0,
      score: 0n,
      rocks: { total: 0, 64: 0, 48: 0, 32: 0, 24: 0 },
    };
  }
  const m = M / 2n;
  const r = M % 2n;
  const totalAll = m * (m + r) + 3n * M;
  const q = M / 4n;
  const babyBase = q * (q + 4n);
  const normalRoots = totalAll - babyBase;
  const babyRoots = 5n * babyBase;

  const r64 = normalRoots;
  const r48 = normalRoots;
  const r32 = 2n * normalRoots;
  const r24 = 6n * normalRoots + babyRoots;
  const rTotal = 10n * normalRoots + babyRoots;
  const score = 1900n * normalRoots + 250n * babyRoots;

  const safeCount = (n) => (n <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(n) : n);
  return {
    wave: waveN,
    wavesCleared: waveN - 1,
    score,
    rocks: {
      total: safeCount(rTotal),
      64: safeCount(r64),
      48: safeCount(r48),
      32: safeCount(r32),
      24: safeCount(r24),
    },
  };
}

function finiteNum(val, fallback = 0) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function intRange(val, min, max, fallback) {
  const n = Math.trunc(Number(val));
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function cloneShip(ship) {
  if (!ship || typeof ship !== 'object') return null;
  const x = finiteNum(ship.x, DEFAULTS.shipSpawnX - DEFAULTS.shipSize * 0.5);
  const y = finiteNum(ship.y, DEFAULTS.shipSpawnY + DEFAULTS.shipSize * 0.5);
  return sanitizeEntityMotion({
    kind: 'ship',
    x,
    y,
    ix: Math.round(x),
    iy: Math.round(y),
    vx: finiteNum(ship.vx, 0),
    vy: finiteNum(ship.vy, 0),
    width: DEFAULTS.shipSize,
    height: DEFAULTS.shipSize,
    radius: DEFAULTS.shipRadius,
    mass: DEFAULTS.shipRadius,
    hasFriction: true,
    dir: wrapDir(intRange(ship.dir, 1, DIR_COUNT, 1)),
    hp: finiteNum(ship.hp, 100),
    shieldOn: Boolean(ship.shieldOn),
    alive: ship.alive !== false,
  });
}

function cloneRocks(list) {
  if (!isRockListLike(list)) return [];
  if (list.isRockPool && list._pool) {
    const pool = list._pool;
    const len = pool.length;
    const out = new Array(len);
    let w = 0;
    for (let i = 0; i < len; i++) {
      if (pool.isDead(i)) continue;
      const size = intRange(pool.getSize(i), 24, 64, 64);
      const tier = ROCK_TIERS[size];
      if (!tier) continue;
      const x = finiteNum(pool.x[i], 0);
      const y = finiteNum(pool.y[i], 0);
      out[w++] = sanitizeEntityMotion({
        kind: 'rock',
        size,
        x,
        y,
        ix: Math.round(x),
        iy: Math.round(y),
        vx: finiteNum(pool.vx[i], 0),
        vy: finiteNum(pool.vy[i], 0),
        width: size,
        height: size,
        radius: tier.radius,
        mass: tier.mass,
        hasFriction: false,
        frame: wrapDir(intRange(pool.getFrame(i), 1, DIR_COUNT, 1)),
        spin: pool.getSpin(i) === -1 ? -1 : 1,
        dead: pool.isDead(i),
      });
    }
    out.length = w;
    return out;
  }
  const out = [];
  for (const r of list) {
    if (!r || typeof r !== 'object') continue;
    const size = intRange(r.size, 24, 64, 64);
    const tier = ROCK_TIERS[size];
    if (!tier) continue;
    const x = finiteNum(r.x, 0);
    const y = finiteNum(r.y, 0);
    out.push(sanitizeEntityMotion({
      kind: 'rock',
      size,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx: finiteNum(r.vx, 0),
      vy: finiteNum(r.vy, 0),
      width: size,
      height: size,
      radius: tier.radius,
      mass: tier.mass,
      hasFriction: false,
      frame: wrapDir(intRange(r.frame, 1, DIR_COUNT, 1)),
      spin: r.spin === -1 ? -1 : 1,
      dead: Boolean(r.dead),
    }));
  }
  return out;
}

function cloneAliens(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (const a of list) {
    if (!a || typeof a !== 'object') continue;
    const alienKind = a.alienKind === AlienKind.HEFTY || a.alienKind === AlienKind.MINER
      ? a.alienKind
      : AlienKind.WIMPY;
    const x = finiteNum(a.x, 0);
    const y = finiteNum(a.y, 0);
    out.push(sanitizeEntityMotion({
      kind: 'alien',
      alienKind,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx: finiteNum(a.vx, 0),
      vy: finiteNum(a.vy, 0),
      width: DEFAULTS.alienSize,
      height: DEFAULTS.alienSize,
      radius: DEFAULTS.alienRadius,
      mass: DEFAULTS.alienRadius,
      hasFriction: true,
      dir: wrapDir(intRange(a.dir, 1, DIR_COUNT, 1)),
      hp: finiteNum(a.hp, DEFAULTS.alienHp),
      thrustTicks: intRange(a.thrustTicks, 0, 1000, 0),
      dead: Boolean(a.dead),
    }));
  }
  return out;
}

function cloneBullets(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (const b of list) {
    if (!b || typeof b !== 'object') continue;
    const kind = b.kind === 'mine' || b.kind === 'enemy_bullet' ? b.kind : 'player_bullet';
    const spriteIdx = kind === 'mine' ? 4 : (kind === 'enemy_bullet' ? 2 : 1);
    const x = finiteNum(b.x, 0);
    const y = finiteNum(b.y, 0);
    out.push({
      kind,
      spriteIdx,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx: finiteNum(b.vx, 0),
      vy: finiteNum(b.vy, 0),
      width: DEFAULTS.bulletSize,
      height: DEFAULTS.bulletSize,
      radius: DEFAULTS.bulletRadius,
      hasFriction: false,
      life: intRange(b.life, 0, 1000, 10),
      dead: Boolean(b.dead),
    });
  }
  return out;
}

function cloneBonuses(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (const b of list) {
    if (!b || typeof b !== 'object') continue;
    const bonusKind = intRange(b.bonusKind, 0, 2, BonusKind.ENGINE);
    const x = finiteNum(b.x, 0);
    const y = finiteNum(b.y, 0);
    out.push({
      kind: 'bonus',
      bonusKind,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx: finiteNum(b.vx, 0),
      vy: finiteNum(b.vy, 0),
      width: DEFAULTS.bonusSize,
      height: DEFAULTS.bonusSize,
      radius: DEFAULTS.bonusRadius,
      hasFriction: false,
      anim: intRange(b.anim, 0, 3, 0),
      life: intRange(b.life, 0, 1000, 20),
      dead: Boolean(b.dead),
    });
  }
  return out;
}

function cloneParticles(list, defaultKind, defaultSize, maxFrame) {
  if (!list || typeof list[Symbol.iterator] !== 'function') return [];
  const out = [];
  for (const p of list) {
    if (!p || typeof p !== 'object') continue;
    const x = finiteNum(p.x, 0);
    const y = finiteNum(p.y, 0);
    out.push({
      kind: defaultKind,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx: finiteNum(p.vx, 0),
      vy: finiteNum(p.vy, 0),
      width: defaultSize,
      height: defaultSize,
      hasFriction: false,
      frame: intRange(p.frame, 1, maxFrame, 1),
      life: intRange(p.life, 0, 256, 1),
      dead: Boolean(p.dead),
    });
  }
  return out;
}

function cloneStars(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (const st of list) {
    if (!st || typeof st !== 'object') continue;
    const rawX = finiteNum(st.x, 0);
    const rawY = finiteNum(st.y, 0);
    out.push({
      x: ((rawX % VIRTUAL_WIDTH) + VIRTUAL_WIDTH) % VIRTUAL_WIDTH,
      y: ((rawY % VIRTUAL_HEIGHT) + VIRTUAL_HEIGHT) % VIRTUAL_HEIGHT,
      z: Math.max(0, Math.min(1, finiteNum(st.z, 0.5))),
      color: intRange(st.color, 0, 255, 24),
    });
  }
  return out;
}

function serializeJsonCount(val) {
  const b = toNonNegativeBigInt(val);
  return b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : b.toString();
}

function toSafeCount(val) {
  const b = toNonNegativeBigInt(val);
  return b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : b;
}

export function parseFullSavePayload(raw) {
  let obj = raw;
  if (typeof raw === 'string') {
    try {
      obj = JSON.parse(raw);
    } catch (_) {
      return null;
    }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;
  if (obj.format !== SAVE_PAYLOAD_FORMAT || obj.version !== SAVE_PAYLOAD_VERSION) return null;
  const eng = obj.engineState;
  const tel = obj.telemetry;
  if (!eng || typeof eng !== 'object' || !tel || typeof tel !== 'object') return null;

  const wave = intRange(eng.wave, 1, Number.MAX_SAFE_INTEGER, 1);
  const score = toNonNegativeBigInt(tel.score ?? obj.baseSave?.score);
  const cappedScore = score > STOCK_MAX_SCORE ? DEFAULTS.maxScore : Number(score);
  const base = obj.baseSave && typeof obj.baseSave === 'object' ? obj.baseSave : {};

  const engineState = {
    wave,
    ships: intRange(eng.ships, 0, 99, DEFAULTS.ships),
    engMax: intRange(eng.engMax, 1, DEFAULTS.energyCap, DEFAULTS.energyMax),
    wpnMax: intRange(eng.wpnMax, 1, DEFAULTS.energyCap, DEFAULTS.energyMax),
    shlMax: intRange(eng.shlMax, 1, DEFAULTS.energyCap, DEFAULTS.energyMax),
    engCur: intRange(eng.engCur, 0, DEFAULTS.energyCap, DEFAULTS.energyMax),
    wpnCur: intRange(eng.wpnCur, 0, DEFAULTS.energyCap, DEFAULTS.energyMax),
    shlCur: intRange(eng.shlCur, 0, DEFAULTS.energyCap, DEFAULTS.energyMax),
    engRate: intRange(eng.engRate, 1, 9, DEFAULTS.energyRate),
    wpnRate: intRange(eng.wpnRate, 1, 9, DEFAULTS.energyRate),
    shlRate: intRange(eng.shlRate, 1, 9, DEFAULTS.energyRate),
    bultDist: intRange(eng.bultDist, 5, 50, DEFAULTS.bultDist),
    bultSpeed: intRange(eng.bultSpeed, 4, 12, DEFAULTS.bultSpeed),
    friction: Math.max(0, Math.min(0.5, finiteNum(eng.friction, DEFAULTS.friction))),
    autoBrake: Boolean(eng.autoBrake),
    mainGuns: intRange(eng.mainGuns, 1, 3, DEFAULTS.mainGuns),
    sideGuns: Boolean(eng.sideGuns),
    tailGun: Boolean(eng.tailGun),
    recoilOn: eng.recoilOn !== false,
    destructoShield: Boolean(eng.destructoShield),
    repulsorShield: Boolean(eng.repulsorShield),
    turboRemaining: intRange(eng.turboRemaining, 0, DEFAULTS.turboDuration, 0),
    respawnRemaining: intRange(eng.respawnRemaining, 0, DEFAULTS.respawnBlinkTicks, 0),
    fastRocks: Boolean(eng.fastRocks),
    babyRocks: Boolean(eng.babyRocks),
    justMiners: Boolean(eng.justMiners),
    bonusORama: Boolean(eng.bonusORama),
    rockSetIndex: intRange(eng.rockSetIndex, 0, ROCKSET_COUNT - 1, 0),
    shotsFired: intRange(eng.shotsFired, 0, 1e9, 0),
    shotsHit: intRange(eng.shotsHit, 0, 1e9, 0),
    lastMarksmanship: intRange(eng.lastMarksmanship, 0, 100, 0),
    alienPhaseActive: Boolean(eng.alienPhaseActive),
    alienPhaseTicks: intRange(eng.alienPhaseTicks, 0, 1e9, 0),
    shipDead: Boolean(eng.shipDead),
    gameOverPending: Boolean(eng.gameOverPending),
    statusMessage: typeof eng.statusMessage === 'string' ? eng.statusMessage.slice(0, 180) : '',
    ship: cloneShip(eng.ship),
    rocks: cloneRocks(eng.rocks),
    aliens: cloneAliens(eng.aliens),
    bullets: cloneBullets(eng.bullets),
    bonuses: cloneBonuses(eng.bonuses),
    fireballs: cloneParticles(eng.fireballs, 'fireball', DEFAULTS.fireballSize, DEFAULTS.fireballFrames),
    shrapnel: cloneParticles(eng.shrapnel, 'shrapnel', DEFAULTS.particleSize, DEFAULTS.particleFrames),
    thrustParticles: cloneParticles(eng.thrustParticles, 'thrust', DEFAULTS.particleSize, DEFAULTS.particleFrames),
    stars: cloneStars(eng.stars),
    reservoir: (() => {
      const rawRes = eng.reservoir && typeof eng.reservoir === 'object' && eng.reservoir.active ? eng.reservoir : null;
      if (!rawRes) return null;
      return {
        active: true,
        wave: toNonNegativeBigInt(rawRes.wave ?? wave).toString(),
        totalInitial: toNonNegativeBigInt(rawRes.totalInitial ?? computeWaveRockCountBigInt(wave)).toString(),
        threshold: toNonNegativeBigInt(rawRes.threshold ?? DEFAULT_CPU_RESERVOIR_THRESHOLD).toString(),
        windowSize: intRange(rawRes.windowSize, 1, Number.MAX_SAFE_INTEGER, DEFAULT_CPU_RESERVOIR_WINDOW),
        reserveRemaining: toNonNegativeBigInt(rawRes.reserveRemaining).toString(),
        seed: (Number(rawRes.seed) >>> 0) || 1,
        streamSeq: (Number(rawRes.streamSeq) >>> 0) || 0,
        fastRocks: Boolean(rawRes.fastRocks ?? eng.fastRocks),
        babyRocks: Boolean(rawRes.babyRocks ?? eng.babyRocks),
        justMiners: Boolean(rawRes.justMiners ?? eng.justMiners),
        bonusORama: Boolean(rawRes.bonusORama ?? eng.bonusORama),
        replenishedTotal: toNonNegativeBigInt(rawRes.replenishedTotal).toString(),
        ramKillAccumScaled: toNonNegativeBigInt(rawRes.ramKillAccumScaled).toString(),
        compactO1: Boolean(rawRes.compactO1),
      };
    })(),
  };

  engineState.engCur = Math.min(engineState.engMax, engineState.engCur);
  engineState.wpnCur = Math.min(engineState.wpnMax, engineState.wpnCur);
  engineState.shlCur = Math.min(engineState.shlMax, engineState.shlCur);

  const startWaveOffset = intRange(tel.startWaveOffset, 1, Number.MAX_SAFE_INTEGER, 1);
  const rocksTotal = serializeJsonCount(tel.rocks?.total);
  const fallbackBaseRocks = startWaveOffset > 1 ? computeWaveStartBaseline(startWaveOffset).rocks.total : 0;
  const startBaselineRocks = tel.startBaselineRocks !== undefined && tel.startBaselineRocks !== null
    ? serializeJsonCount(tel.startBaselineRocks)
    : serializeJsonCount(
      toNonNegativeBigInt(fallbackBaseRocks) <= toNonNegativeBigInt(rocksTotal) ? fallbackBaseRocks : rocksTotal
    );

  const telemetry = {
    score: score.toString(),
    playTicks: intRange(tel.playTicks, 0, Number.MAX_SAFE_INTEGER, 0),
    wavesCleared: intRange(tel.wavesCleared, 0, Number.MAX_SAFE_INTEGER, 0),
    peakRocks: serializeJsonCount(tel.peakRocks ?? engineState.rocks.length),
    shipsLost: intRange(tel.shipsLost, 0, Number.MAX_SAFE_INTEGER, 0),
    hyperspaceJumps: intRange(tel.hyperspaceJumps, 0, Number.MAX_SAFE_INTEGER, 0),
    startWaveOffset,
    startBaselineScore: toNonNegativeBigInt(tel.startBaselineScore).toString(),
    startBaselineRocks,
    rocks: {
      total: rocksTotal,
      64: serializeJsonCount(tel.rocks?.[64]),
      48: serializeJsonCount(tel.rocks?.[48]),
      32: serializeJsonCount(tel.rocks?.[32]),
      24: serializeJsonCount(tel.rocks?.[24]),
    },
    aliens: {
      total: intRange(tel.aliens?.total, 0, 1e9, 0),
      wimpy: intRange(tel.aliens?.wimpy, 0, 1e9, 0),
      miner: intRange(tel.aliens?.miner, 0, 1e9, 0),
      hefty: intRange(tel.aliens?.hefty, 0, 1e9, 0),
    },
    combat: {
      bulletsFired: intRange(tel.combat?.bulletsFired, 0, 1e9, 0),
      bulletsHit: intRange(tel.combat?.bulletsHit, 0, 1e9, 0),
      bulletKills: intRange(tel.combat?.bulletKills, 0, 1e9, 0),
      shieldRamKills: serializeJsonCount(tel.combat?.shieldRamKills),
    },
    bonuses: {
      total: intRange(tel.bonuses?.total, 0, 1e9, 0),
      engine: intRange(tel.bonuses?.engine, 0, 1e9, 0),
      weapon: intRange(tel.bonuses?.weapon, 0, 1e9, 0),
      shield: intRange(tel.bonuses?.shield, 0, 1e9, 0),
      extraShip: intRange(tel.bonuses?.extraShip, 0, 1e9, 0),
    },
  };

  const baseSave = {
    ...base,
    wave,
    score: cappedScore,
    ships: engineState.ships,
    engMax: engineState.engMax,
    wpnMax: engineState.wpnMax,
    shlMax: engineState.shlMax,
    engCur: engineState.engCur,
    wpnCur: engineState.wpnCur,
    shlCur: engineState.shlCur,
    engRate: engineState.engRate,
    wpnRate: engineState.wpnRate,
    shlRate: engineState.shlRate,
    bultDist: engineState.bultDist,
    bultSpeed: engineState.bultSpeed,
    friction: engineState.friction,
    autoBrake: engineState.autoBrake,
    mainGuns: engineState.mainGuns,
    recoilOn: engineState.recoilOn,
    destructoShield: engineState.destructoShield,
    turboRemaining: engineState.turboRemaining,
    sideGuns: engineState.sideGuns,
    tailGun: engineState.tailGun,
    repulsorShield: engineState.repulsorShield,
  };

  return {
    format: SAVE_PAYLOAD_FORMAT,
    version: SAVE_PAYLOAD_VERSION,
    savedAt: typeof obj.savedAt === 'string' ? obj.savedAt : new Date().toISOString(),
    slotName: typeof obj.slotName === 'string' ? obj.slotName.slice(0, 32) : '',
    baseSave,
    engineState,
    telemetry,
  };
}

export function captureFullSaveState(engine, stats) {
  if (!engine) return null;
  // Calling engine.exportSaveData() automatically reads pre-EASY upgrades if EASY is latched ON.
  const baseSave = typeof engine.exportSaveData === 'function' ? engine.exportSaveData() : {};
  const snapStats = stats || {};
  const score = toNonNegativeBigInt(snapStats.score ?? engine.score);
  const tick = Math.max(0, Math.trunc(Number(engine.tick) || 0));
  const respawnRem = engine.respawnEndTick > tick ? Math.min(DEFAULTS.respawnBlinkTicks, engine.respawnEndTick - tick) : 0;

  const gpuRes = engine._gpuEasyBridge?.isActive?.() ? engine._gpuEasyBridge.getReservoirInfo?.() : null;
  const cpuRes = snapStats?.reservoirState || engine?._cpuReservoirState || null;
  const activeRes = gpuRes?.active ? gpuRes : (cpuRes?.active ? cpuRes : null);
  let rocksPayload = engine.rocks;
  let reservoirPayload = null;
  if (activeRes) {
    const matAlive = gpuRes?.active
      ? Math.max(0, Math.trunc(Number(gpuRes.materializedAlive) || 0))
      : (engine._rockPool ? engine._rockPool.aliveCount : (engine.rocks?.length || 0));
    const resRem = toNonNegativeBigInt(activeRes.reserveRemaining);
    const useO1 = Boolean(gpuRes?.active || matAlive > 2048);
    if (useO1) {
      rocksPayload = [];
      reservoirPayload = {
        active: true,
        wave: toNonNegativeBigInt(activeRes.wave ?? engine.wave).toString(),
        totalInitial: toNonNegativeBigInt(activeRes.totalInitial ?? computeWaveRockCountBigInt(engine.wave)).toString(),
        threshold: toNonNegativeBigInt(activeRes.threshold ?? DEFAULT_CPU_RESERVOIR_THRESHOLD).toString(),
        windowSize: activeRes.windowSize || DEFAULT_CPU_RESERVOIR_WINDOW,
        reserveRemaining: (BigInt(matAlive) + resRem).toString(),
        seed: (Number(activeRes.seed) >>> 0) || 1,
        streamSeq: (Number(activeRes.streamSeq) >>> 0) || 0,
        fastRocks: Boolean(activeRes.fastRocks ?? engine.fastRocks),
        babyRocks: Boolean(activeRes.babyRocks ?? engine.babyRocks),
        justMiners: Boolean(activeRes.justMiners ?? engine.justMiners),
        bonusORama: Boolean(activeRes.bonusORama ?? engine.bonusORama),
        replenishedTotal: toNonNegativeBigInt(activeRes.replenishedTotal).toString(),
        ramKillAccumScaled: toNonNegativeBigInt(activeRes.ramKillAccumScaled).toString(),
        compactO1: true,
      };
    } else {
      reservoirPayload = {
        active: true,
        wave: toNonNegativeBigInt(activeRes.wave ?? engine.wave).toString(),
        totalInitial: toNonNegativeBigInt(activeRes.totalInitial ?? computeWaveRockCountBigInt(engine.wave)).toString(),
        threshold: toNonNegativeBigInt(activeRes.threshold ?? DEFAULT_CPU_RESERVOIR_THRESHOLD).toString(),
        windowSize: activeRes.windowSize || DEFAULT_CPU_RESERVOIR_WINDOW,
        reserveRemaining: resRem.toString(),
        seed: (Number(activeRes.seed) >>> 0) || 1,
        streamSeq: (Number(activeRes.streamSeq) >>> 0) || 0,
        fastRocks: Boolean(activeRes.fastRocks ?? engine.fastRocks),
        babyRocks: Boolean(activeRes.babyRocks ?? engine.babyRocks),
        justMiners: Boolean(activeRes.justMiners ?? engine.justMiners),
        bonusORama: Boolean(activeRes.bonusORama ?? engine.bonusORama),
        replenishedTotal: toNonNegativeBigInt(activeRes.replenishedTotal).toString(),
        ramKillAccumScaled: toNonNegativeBigInt(activeRes.ramKillAccumScaled).toString(),
        compactO1: false,
      };
    }
  }

  return parseFullSavePayload({
    format: SAVE_PAYLOAD_FORMAT,
    version: SAVE_PAYLOAD_VERSION,
    savedAt: new Date().toISOString(),
    slotName: engine.currentSaveName || '',
    baseSave,
    engineState: {
      wave: Math.max(1, Math.trunc(Number(engine.wave) || 1)),
      ships: Math.max(0, Math.trunc(Number(engine.ships) || 0)),
      engMax: baseSave.engMax ?? engine.engMax,
      wpnMax: baseSave.wpnMax ?? engine.wpnMax,
      shlMax: baseSave.shlMax ?? engine.shlMax,
      engCur: baseSave.engCur ?? engine.engCur,
      wpnCur: baseSave.wpnCur ?? engine.wpnCur,
      shlCur: baseSave.shlCur ?? engine.shlCur,
      engRate: baseSave.engRate ?? engine.engRate,
      wpnRate: baseSave.wpnRate ?? engine.wpnRate,
      shlRate: baseSave.shlRate ?? engine.shlRate,
      bultDist: baseSave.bultDist ?? engine.bultDist,
      bultSpeed: baseSave.bultSpeed ?? engine.bultSpeed,
      friction: baseSave.friction ?? engine.friction,
      autoBrake: baseSave.autoBrake ?? engine.autoBrake,
      mainGuns: baseSave.mainGuns ?? engine.mainGuns,
      sideGuns: baseSave.sideGuns ?? engine.sideGuns,
      tailGun: baseSave.tailGun ?? engine.tailGun,
      recoilOn: baseSave.recoilOn ?? engine.recoilOn,
      destructoShield: baseSave.destructoShield ?? engine.destructoShield,
      repulsorShield: baseSave.repulsorShield ?? engine.repulsorShield,
      turboRemaining: baseSave.turboRemaining ?? 0,
      respawnRemaining: respawnRem,
      fastRocks: Boolean(engine.fastRocks),
      babyRocks: Boolean(engine.babyRocks),
      justMiners: Boolean(engine.justMiners),
      bonusORama: Boolean(engine.bonusORama),
      rockSetIndex: engine.rockSetIndex || 0,
      shotsFired: engine.shotsFired || 0,
      shotsHit: engine.shotsHit || 0,
      lastMarksmanship: engine.lastMarksmanship || 0,
      alienPhaseActive: Boolean(engine.alienPhaseActive),
      alienPhaseTicks: engine.alienPhaseTicks || 0,
      shipDead: Boolean(engine.shipDead),
      gameOverPending: Boolean(engine.gameOverPending),
      statusMessage: engine.statusMessage || '',
      ship: engine.ship,
      rocks: rocksPayload,
      aliens: engine.aliens,
      bullets: engine.bullets,
      bonuses: engine.bonuses,
      fireballs: engine.fireballs,
      shrapnel: engine.shrapnel,
      thrustParticles: engine.thrustParticles,
      stars: engine.stars,
      reservoir: reservoirPayload,
    },
    telemetry: {
      score: score.toString(),
      playTicks: snapStats.playTicks || 0,
      wavesCleared: snapStats.wavesCleared || 0,
      peakRocks: serializeJsonCount(snapStats.peakRocks ?? 0),
      shipsLost: snapStats.shipsLost || 0,
      hyperspaceJumps: snapStats.hyperspaceJumps || 0,
      startWaveOffset: snapStats.startWaveOffset || 1,
      startBaselineScore: toNonNegativeBigInt(snapStats.startBaselineScore).toString(),
      startBaselineRocks: serializeJsonCount(snapStats.startBaselineRocks),
      rocks: snapStats.rocks ? {
        total: serializeJsonCount(snapStats.rocks.total),
        64: serializeJsonCount(snapStats.rocks[64]),
        48: serializeJsonCount(snapStats.rocks[48]),
        32: serializeJsonCount(snapStats.rocks[32]),
        24: serializeJsonCount(snapStats.rocks[24]),
      } : { total: 0, 64: 0, 48: 0, 32: 0, 24: 0 },
      aliens: snapStats.aliens || { total: 0, wimpy: 0, miner: 0, hefty: 0 },
      combat: snapStats.combat || { bulletsFired: 0, bulletsHit: 0, bulletKills: 0, shieldRamKills: 0 },
      bonuses: snapStats.bonuses || { total: 0, engine: 0, weapon: 0, shield: 0, extraShip: 0 },
    },
  });
}

function readSaveSlots(storage) {
  const empty = new Array(SAVE_SLOT_COUNT).fill(null);
  if (!storage || typeof storage.getItem !== 'function') return empty;
  try {
    const raw = storage.getItem(SAVE_SLOTS_STORAGE_KEY);
    if (!raw) return empty;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return empty;
    return empty.map((_, idx) => parseFullSavePayload(parsed[idx]));
  } catch (_) {
    return empty;
  }
}

function writeSaveSlots(storage, slots) {
  if (!storage || typeof storage.setItem !== 'function') return;
  try {
    storage.setItem(SAVE_SLOTS_STORAGE_KEY, JSON.stringify(slots));
  } catch (_) {
    // Ignore storage quota/sandbox restrictions cleanly.
  }
}

function getDefaultStorage(win) {
  try {
    if (win && win.localStorage) return win.localStorage;
  } catch (_) {
    return null;
  }
  try {
    if (typeof localStorage !== 'undefined') return localStorage;
  } catch (_) {
    return null;
  }
  return null;
}

function readPersistedBestScore(storage) {
  if (!storage || typeof storage.getItem !== 'function') return 0n;
  try {
    return toNonNegativeBigInt(storage.getItem(BEST_SCORE_STORAGE_KEY));
  } catch (_) {
    return 0n;
  }
}

function writePersistedBestScore(storage, value) {
  if (!storage || typeof storage.setItem !== 'function') return;
  try {
    storage.setItem(BEST_SCORE_STORAGE_KEY, toNonNegativeBigInt(value).toString());
  } catch (_) {
    // Ignore storage quota/sandbox restrictions cleanly.
  }
}

export function restoreFullSaveState(engine, payload) {
  const parsed = parseFullSavePayload(payload);
  if (!engine || !parsed) return null;
  const s = parsed.engineState;
  const t = parsed.telemetry;
  const tick = Math.max(0, Math.trunc(Number(engine.tick) || 0));

  engine.wave = s.wave;
  engine.ships = s.ships;
  engine.engMax = s.engMax;
  engine.wpnMax = s.wpnMax;
  engine.shlMax = s.shlMax;
  engine.engCur = Math.min(s.engMax, s.engCur);
  engine.wpnCur = Math.min(s.wpnMax, s.wpnCur);
  engine.shlCur = Math.min(s.shlMax, s.shlCur);
  engine.engRate = s.engRate;
  engine.wpnRate = s.wpnRate;
  engine.shlRate = s.shlRate;
  engine.bultDist = s.bultDist;
  engine.bultSpeed = s.bultSpeed;
  engine.friction = s.friction;
  engine.autoBrake = s.autoBrake;
  engine.mainGuns = s.mainGuns;
  engine.sideGuns = s.sideGuns;
  engine.tailGun = s.tailGun;
  engine.recoilOn = s.recoilOn;
  engine.destructoShield = s.destructoShield;
  engine.repulsorShield = s.repulsorShield;
  engine.turboOn = s.turboRemaining > 0;
  engine.turboEndTick = s.turboRemaining > 0 ? tick + s.turboRemaining : 0;
  engine.respawnEndTick = s.respawnRemaining > 0 ? tick + s.respawnRemaining : 0;
  engine.fastRocks = s.fastRocks;
  engine.babyRocks = s.babyRocks;
  engine.justMiners = s.justMiners;
  engine.bonusORama = s.bonusORama;
  engine.rockSetIndex = s.rockSetIndex;
  engine.shotsFired = s.shotsFired;
  engine.shotsHit = s.shotsHit;
  engine.lastMarksmanship = s.lastMarksmanship;
  engine.alienPhaseActive = s.alienPhaseActive;
  engine.alienPhaseTicks = s.alienPhaseTicks;
  engine.shipDead = s.shipDead;
  engine.gameOverPending = s.gameOverPending;

  engine.ship = s.ship ? cloneShip(s.ship) : (s.shipDead ? null : cloneShip({}));
  let restoredReservoir = null;
  if (s.reservoir && s.reservoir.active) {
    const cpuCap = Math.max(1, Math.trunc(Number(engine.cpuReservoirWindow ?? DEFAULT_CPU_RESERVOIR_WINDOW) || DEFAULT_CPU_RESERVOIR_WINDOW));
    const savedWin = Math.max(1, Math.trunc(Number(s.reservoir.windowSize) || cpuCap));
    const clampedWin = Math.min(savedWin, cpuCap);
    if (s.reservoir.compactO1 || s.rocks.length === 0) {
      const totalRem = toNonNegBigInt(s.reservoir.reserveRemaining, 0n);
      const winSize = clampedWin;
      const spawnN = Number(totalRem < BigInt(winSize) ? totalRem : BigInt(winSize));
      const newReserve = totalRem - BigInt(spawnN);
      const seed = (Number(s.reservoir.seed) >>> 0) || 1;
      const startSeq = (Number(s.reservoir.streamSeq) >>> 0) || 0;
      const pool = engine._rockPool;
      if (pool) {
        engine._invalidateEpoch?.();
        pool.clear();
        engine._rockGridValid = false;
        engine._rocksHasDead = false;
        const headroom = Math.min(Math.max(256, Math.floor(spawnN * 0.25)), 262144);
        pool.reserve(spawnN + headroom);
        if (spawnN >= DENSE_WASM_SPAWN_THRESHOLD) {
          pool.spawnEdgeRocksBatch(spawnN, (seed ^ startSeq) >>> 0, s.reservoir.fastRocks, s.reservoir.babyRocks);
        } else {
          for (let i = 0; i < spawnN; i++) {
            const p = generateEdgeRockParams(s.wave, (startSeq + i) >>> 0, seed, s.reservoir.fastRocks, s.reservoir.babyRocks);
            pool.add(p.size, p.x, p.y, p.vx, p.vy, p.frame, p.spin, false);
          }
        }
      } else {
        const spawned = [];
        for (let i = 0; i < spawnN; i++) {
          const p = generateEdgeRockParams(s.wave, (startSeq + i) >>> 0, seed, s.reservoir.fastRocks, s.reservoir.babyRocks);
          spawned.push({ kind: 'rock', ...p, ix: Math.round(p.x), iy: Math.round(p.y), width: p.size, height: p.size, radius: Math.round(p.size * 0.45), mass: Math.round(p.size * 0.45), hasFriction: false, dead: false });
        }
        engine.rocks = spawned;
      }
      restoredReservoir = {
        ...s.reservoir,
        windowSize: winSize,
        reserveRemaining: newReserve.toString(),
        streamSeq: (startSeq + spawnN) >>> 0,
        compactO1: false,
      };
    } else {
      engine.rocks = cloneRocks(s.rocks);
      restoredReservoir = { ...s.reservoir, windowSize: clampedWin, compactO1: false };
    }
  } else {
    engine.rocks = cloneRocks(s.rocks);
  }
  engine._pendingRestoredReservoir = restoredReservoir;
  if (typeof engine._cpuReservoirRestoreHook === 'function') {
    engine._cpuReservoirRestoreHook(restoredReservoir);
  }
  engine.aliens = cloneAliens(s.aliens);
  engine.bullets = cloneBullets(s.bullets);
  engine.bonuses = cloneBonuses(s.bonuses);
  engine.fireballs = cloneParticles(s.fireballs, 'fireball', DEFAULTS.fireballSize, DEFAULTS.fireballFrames);
  engine.shrapnel = cloneParticles(s.shrapnel, 'shrapnel', DEFAULTS.particleSize, DEFAULTS.particleFrames);
  engine.thrustParticles = cloneParticles(s.thrustParticles, 'thrust', DEFAULTS.particleSize, DEFAULTS.particleFrames);
  if (s.stars.length > 0) {
    engine.stars = cloneStars(s.stars);
  }

  if (typeof engine.setScore === 'function') {
    engine.setScore(parsed.baseSave.score);
  } else {
    engine.score = parsed.baseSave.score;
  }
  const bigScore = toNonNegativeBigInt(t.score);
  engine.scoreDirty = bigScore > 0n;
  if (s.statusMessage && typeof engine.setStatus === 'function') {
    engine.setStatus(s.statusMessage, true);
  }
  if (typeof engine.renderPlayfield === 'function') {
    engine.renderPlayfield();
  }
  return parsed;
}

function createEmptyRunCounters() {
  return {
    playTicks: 0,
    wavesCleared: 0,
    peakRocks: 0,
    shipsLost: 0,
    hyperspaceJumps: 0,
    startWaveOffset: 1,
    startBaselineScore: 0n,
    startBaselineRocks: 0,
    rocks: {
      total: 0,
      64: 0,
      48: 0,
      32: 0,
      24: 0,
    },
    aliens: {
      total: 0,
      wimpy: 0,
      miner: 0,
      hefty: 0,
    },
    combat: {
      bulletsFired: 0,
      bulletsHit: 0,
      bulletKills: 0,
      shieldRamKills: 0,
    },
    bonuses: {
      total: 0,
      engine: 0,
      weapon: 0,
      shield: 0,
      extraShip: 0,
    },
  };
}

export function createUnboundedScoreController({ engine, ui, storage, win, now, shouldBuildDetailedStats, onChange } = {}) {
  const store = storage === null ? null : (storage || getDefaultStorage(win));
  const getNow = typeof now === 'function'
    ? now
    : () => (typeof globalThis.performance?.now === 'function' ? globalThis.performance.now() : Date.now());
  const FPS_WINDOW_MS = 500;
  const FPS_STALE_GAP_MS = 1000;
  const fpsSamples = [];
  const resetFps = () => {
    fpsSamples.length = 0;
  };
  const recordFpsSample = () => {
    if (engine?.state !== GameState.PLAYING || engine?.modalOpen) {
      resetFps();
      return;
    }
    const ts = Number(getNow());
    if (!Number.isFinite(ts)) return;
    if (fpsSamples.length > 0) {
      const prev = fpsSamples[fpsSamples.length - 1];
      if (ts < prev || ts - prev > FPS_STALE_GAP_MS) {
        fpsSamples.length = 0;
      }
    }
    fpsSamples.push(ts);
    while (fpsSamples.length > 2 && ts - fpsSamples[0] > FPS_WINDOW_MS) {
      fpsSamples.shift();
    }
  };
  const getRollingFps = () => {
    if (engine?.state !== GameState.PLAYING || engine?.modalOpen) {
      resetFps();
      return 0;
    }
    if (fpsSamples.length < 2) return 0;
    const ts = Number(getNow());
    const last = fpsSamples[fpsSamples.length - 1];
    if (Number.isFinite(ts) && ts - last > FPS_STALE_GAP_MS) {
      resetFps();
      return 0;
    }
    const spanMs = last - fpsSamples[0];
    if (spanMs <= 0) return 0;
    return Math.round((((fpsSamples.length - 1) * 1000) / spanMs) * 10) / 10;
  };
  let score = toNonNegativeBigInt(engine?.score);
  let bestScore = readPersistedBestScore(store);
  if (score > bestScore) {
    bestScore = score;
    writePersistedBestScore(store, bestScore);
  }
  let saveSlots = readSaveSlots(store);
  let counters = createEmptyRunCounters();
  counters.peakRocks = Math.max(0, engine?.rocks?.length || 0);

  let stepDepth = 0;
  let pendingStartWave = null;
  let pendingFullRestore = null;
  let insideModStart = false;
  let insideModLoad = false;
  const ramKilledAliens = new WeakSet();
  let rocksLeftDirty = true;
  let cachedRocksLen = -1;
  let cachedRocksWave = -1;
  let cachedRocksLeft = { live: 0, total: 0, bySize: { 64: 0, 48: 0, 32: 0, 24: 0 } };
  let cpuReservoir = null;

  const maxCountPreserveInt = (a, b) => {
    const ba = toNonNegativeBigInt(a);
    const bb = toNonNegativeBigInt(b);
    const m = ba >= bb ? ba : bb;
    return m <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(m) : m;
  };

  const getCpuThreshold = () => {
    const custom = engine?.cpuReservoirThreshold;
    if (custom !== undefined && custom !== null) {
      return toNonNegativeBigInt(custom);
    }
    return BigInt(DEFAULT_CPU_RESERVOIR_THRESHOLD);
  };

  const getCpuWindow = () => Math.max(
    1,
    Math.trunc(Number(engine?.cpuReservoirWindow ?? DEFAULT_CPU_RESERVOIR_WINDOW) || DEFAULT_CPU_RESERVOIR_WINDOW)
  );

  const syncCpuReservoirToEngine = () => {
    if (!engine) return;
    engine._cpuReservoirState = cpuReservoir && cpuReservoir.active ? cpuReservoir.serialize() : null;
  };

  if (engine) {
    engine._cpuReservoirRestoreHook = (res) => {
      if (res && res.active) {
        const r = new RockReservoir({ threshold: getCpuThreshold(), windowSize: getCpuWindow() });
        cpuReservoir = r.restore(res) ? r : null;
      } else {
        cpuReservoir = null;
      }
      syncCpuReservoirToEngine();
      rocksLeftDirty = true;
    };
  }

  const spawnCpuReservoirWave = (waveN, { overrideReserve = null, overrideSeed = null, overrideStreamSeq = null, overrideRamKillAccumScaled = null, skipInitialSpawn = false } = {}) => {
    const mods = computeWaveModifiersBigInt(waveN);
    let msg = `WAVE ${formatCount(waveN)}`;
    engine.fastRocks = mods.fastRocks;
    if (engine.fastRocks) msg += '  [FAST ROCKS]  ';
    engine.babyRocks = mods.babyRocks;
    if (engine.babyRocks) msg += '  [BABY ROCKS]  ';
    engine.justMiners = mods.justMiners;
    if (engine.justMiners) msg += '  [JUST MINERS]  ';
    engine.bonusORama = mods.bonusORama;
    if (engine.bonusORama) msg += '  [BONUS-O-RAMA]  ';
    if (engine.shotsFired > 0) {
      engine.lastMarksmanship = Math.trunc((engine.shotsHit * 100) / engine.shotsFired);
      msg += `  (Marksmanship Rating = ${engine.lastMarksmanship}%)`;
    }
    if (typeof engine.setStatus === 'function') {
      engine.setStatus(msg);
    }
    engine._invalidateEpoch?.();
    const pool = engine._rockPool;
    if (pool) {
      pool.clear();
      engine._rockGridValid = false;
      engine._rocksHasDead = false;
    }
    engine.rockSetIndex = typeof engine.randInt === 'function' ? engine.randInt(ROCKSET_COUNT) : 0;

    const threshold = getCpuThreshold();
    const winSize = getCpuWindow();
    const totalInitial = computeWaveRockCountBigInt(waveN);
    const remBig = overrideReserve !== null ? toNonNegativeBigInt(overrideReserve) : totalInitial;
    const spawnN = skipInitialSpawn
      ? 0
      : Number(remBig < BigInt(winSize) ? remBig : BigInt(winSize));
    const seed = overrideSeed !== null
      ? ((Number(overrideSeed) >>> 0) || 1)
      : (((typeof engine.randInt === 'function' ? engine.randInt(0x7fffffff) : 0x1234567) ^ Math.imul(Number(BigInt(waveN) & 0xffffffffn) | 0, 0x9e3779b9)) >>> 0) || 1;
    const startSeq = overrideStreamSeq !== null ? (Number(overrideStreamSeq) >>> 0) : 0;

    if (pool && spawnN > 0) {
      const headroom = Math.min(Math.max(256, Math.floor(spawnN * 0.25)), 262144);
      pool.reserve(spawnN + headroom);
      if (spawnN >= DENSE_WASM_SPAWN_THRESHOLD && (!engine._hasCustomRng || spawnN >= 2_000_000)) {
        pool.spawnEdgeRocksBatch(spawnN, (seed ^ startSeq) >>> 0, engine.fastRocks, engine.babyRocks);
      } else {
        for (let i = 0; i < spawnN; i++) {
          const p = generateEdgeRockParams(waveN, (startSeq + i) >>> 0, seed, engine.fastRocks, engine.babyRocks);
          pool.add(p.size, p.x, p.y, p.vx, p.vy, p.frame, p.spin, false);
        }
      }
    }

    engine._initStars?.();
    engine.shotsHit = 0;
    engine.shotsFired = 0;
    engine.alienPhaseActive = false;
    engine.alienPhaseTicks = 0;
    engine.shipDead = false;

    const r = new RockReservoir({ threshold, windowSize: winSize });
    const nextReserve = remBig > BigInt(spawnN) ? remBig - BigInt(spawnN) : 0n;
    r.initWave(waveN, {
      threshold: overrideReserve !== null && totalInitial <= threshold ? 0n : threshold,
      windowSize: winSize,
      seed,
      initialMaterialized: spawnN,
      reserveRemaining: nextReserve,
      ramKillAccumScaled: overrideRamKillAccumScaled ?? 0n,
      streamSeq: (startSeq + spawnN) >>> 0,
    });
    cpuReservoir = r;
    syncCpuReservoirToEngine();
    return spawnN;
  };

  const replenishCpuReservoirIfNeeded = () => {
    if (!cpuReservoir || !cpuReservoir.active || cpuReservoir.reserveRemaining <= 0n) return 0;
    if (engine?._gpuEasyBridge?.isActive?.()) return 0;
    const pool = engine?._rockPool;
    if (!pool) return 0;
    const alive = pool.aliveCount;
    const winSize = cpuReservoir.windowSize;
    const deficit = winSize - alive;
    if (deficit <= 0) return 0;
    const minBatch = Math.min(256, Math.max(1, Math.floor(winSize / 8)));
    if (alive > 0 && deficit < minBatch) return 0;
    const want = Math.min(deficit, 4096);
    const { count: drawn, startSeq } = cpuReservoir.consumeBatch(want);
    if (drawn <= 0) return 0;
    const headroom = Math.min(2048, Math.max(256, Math.floor(drawn * 0.25)));
    pool.reserve(pool.length + drawn + headroom);
    const epochActive = Boolean(engine._epoch && engine._epoch.active);
    for (let i = 0; i < drawn; i++) {
      const p = generateEdgeRockParams(
        cpuReservoir.wave,
        (startSeq + i) >>> 0,
        cpuReservoir.seed,
        cpuReservoir.fastRocks,
        cpuReservoir.babyRocks
      );
      const idx = pool.add(p.size, p.x, p.y, p.vx, p.vy, p.frame, p.spin, false);
      if (idx !== -1 && epochActive) {
        markEpochRockHot(engine._epoch, idx, true);
      }
    }
    engine._rockGridValid = false;
    rocksLeftDirty = true;
    syncCpuReservoirToEngine();
    return drawn;
  };

  const initCachedRocksFromWaveStart = (pool) => {
    const lenAfter = pool ? pool.length : (isRockListLike(engine?.rocks) ? engine.rocks.length : 0);
    if (pool && pool.deadCount === 0 && lenAfter > 0 && !engine?._gpuEasyBridge?.isActive?.()) {
      const sz = engine.babyRocks ? 24 : 64;
      const rem = ROCK_REMAINING_KILLS[sz] || 1;
      cachedRocksLeft = {
        live: lenAfter,
        total: lenAfter * rem,
        bySize: { 64: sz === 64 ? lenAfter : 0, 48: 0, 32: 0, 24: sz === 24 ? lenAfter : 0 },
      };
      cachedRocksLen = lenAfter;
      cachedRocksWave = Number(engine?.wave) || 0;
      rocksLeftDirty = false;
    } else {
      rocksLeftDirty = true;
    }
    return lenAfter;
  };

  const getCachedRocksLeft = () => {
    if (engine?._gpuEasyBridge?.isActive?.()) {
      const gpuRes = engine._gpuEasyBridge.getReservoirInfo?.();
      if (gpuRes?.active) {
        const totalAlive = toNonNegativeBigInt(gpuRes.totalAlive);
        const totalKills = toNonNegativeBigInt(gpuRes.totalKillsRemaining ?? totalAlive);
        const liveOut = totalAlive <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(totalAlive) : totalAlive;
        const totalOut = totalKills <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(totalKills) : totalKills;
        const resRem = toNonNegativeBigInt(gpuRes.reserveRemaining);
        const resRemOut = resRem <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(resRem) : resRem;
        return {
          live: liveOut,
          total: totalOut,
          materializedLive: Math.max(0, Math.trunc(Number(gpuRes.materializedAlive) || 0)),
          reserveRemaining: resRem,
          bySize: {
            64: gpuRes.babyRocks ? 0 : resRemOut,
            48: 0,
            32: 0,
            24: gpuRes.babyRocks ? resRemOut : 0,
          },
          gpuMode: true,
          reservoirActive: true,
        };
      }
      const liveGpu = Math.max(0, Math.trunc(Number(engine._gpuEasyBridge.getRocksAlive?.()) || 0));
      return {
        live: liveGpu,
        total: liveGpu,
        bySize: { 64: 0, 48: 0, 32: 0, 24: 0 },
        gpuMode: true,
      };
    }
    const pool = engine?._rockPool;
    const len = pool ? pool.length : (isRockListLike(engine?.rocks) ? engine.rocks.length : 0);
    const wave = Number(engine?.wave) || 0;
    if (rocksLeftDirty || len !== cachedRocksLen || wave !== cachedRocksWave) {
      cachedRocksLeft = computeRocksLeft(engine);
      cachedRocksLen = len;
      cachedRocksWave = wave;
      rocksLeftDirty = false;
    }
    if (cpuReservoir && cpuReservoir.active) {
      const resRem = toNonNegativeBigInt(cpuReservoir.reserveRemaining);
      const remPerRoot = cpuReservoir.babyRocks ? 1n : 10n;
      return {
        live: addCounterPreserveInt(cachedRocksLeft.live, resRem),
        total: addCounterPreserveInt(cachedRocksLeft.total, resRem * remPerRoot),
        materializedLive: cachedRocksLeft.live,
        reserveRemaining: resRem,
        bySize: {
          64: cpuReservoir.babyRocks ? cachedRocksLeft.bySize[64] : addCounterPreserveInt(cachedRocksLeft.bySize[64], resRem),
          48: cachedRocksLeft.bySize[48],
          32: cachedRocksLeft.bySize[32],
          24: cpuReservoir.babyRocks ? addCounterPreserveInt(cachedRocksLeft.bySize[24], resRem) : cachedRocksLeft.bySize[24],
        },
        reservoirActive: true,
      };
    }
    return {
      live: cachedRocksLeft.live,
      total: cachedRocksLeft.total,
      bySize: { ...cachedRocksLeft.bySize },
    };
  };

  const syncRocksLen = () => {
    if (!rocksLeftDirty && isRockListLike(engine?.rocks)) {
      const pool = engine?._rockPool;
      const len = pool ? pool.length : engine.rocks.length;
      const alive = pool ? pool.aliveCount : len;
      if (alive === cachedRocksLeft.live || len === cachedRocksLen) {
        cachedRocksLen = len;
      } else {
        rocksLeftDirty = true;
      }
    }
  };

  const origAddScore = typeof engine?.addScore === 'function' ? engine.addScore.bind(engine) : null;
  const origSetScore = typeof engine?.setScore === 'function' ? engine.setScore.bind(engine) : null;
  const origStartNewGame = typeof engine?.startNewGame === 'function' ? engine.startNewGame.bind(engine) : null;
  const origSetupNewGame = typeof engine?._setupNewGame === 'function' ? engine._setupNewGame.bind(engine) : null;
  const origLoadSavedGame = typeof engine?.loadSavedGame === 'function' ? engine.loadSavedGame.bind(engine) : null;
  const origApplyPendingLoad = typeof engine?._applyPendingLoad === 'function' ? engine._applyPendingLoad.bind(engine) : null;
  const origQuitToTitle = typeof engine?.quitToTitle === 'function' ? engine.quitToTitle.bind(engine) : null;
  const origStepTick = typeof engine?.stepTick === 'function' ? engine.stepTick.bind(engine) : null;
  const hadOwnRenderPlayfield = Boolean(engine && Object.prototype.hasOwnProperty.call(engine, 'renderPlayfield'));
  const rawRenderPlayfield = engine?.renderPlayfield;
  const origRenderPlayfield = typeof rawRenderPlayfield === 'function' ? rawRenderPlayfield.bind(engine) : null;
  const origInitWave = typeof engine?._initWave === 'function' ? engine._initWave.bind(engine) : null;
  const origCheckAlienSpawns = typeof engine?._checkAlienSpawns === 'function' ? engine._checkAlienSpawns.bind(engine) : null;
  const origUpdateRocks = typeof engine?._updateRocks === 'function' ? engine._updateRocks.bind(engine) : null;
  const origSpawnRock = typeof engine?.spawnRock === 'function' ? engine.spawnRock.bind(engine) : null;
  const origDestroyRock = typeof engine?._destroyRock === 'function' ? engine._destroyRock.bind(engine) : null;
  const origDestroyRocksBatch = typeof engine?._destroyRocksBatch === 'function'
    ? engine._destroyRocksBatch.bind(engine)
    : null;
  const origSpawnPlayerBullet = typeof engine?._spawnPlayerBullet === 'function'
    ? engine._spawnPlayerBullet.bind(engine)
    : null;
  const origUpdateBullets = typeof engine?._updateBullets === 'function' ? engine._updateBullets.bind(engine) : null;
  const origUpdateAliens = typeof engine?._updateAliens === 'function' ? engine._updateAliens.bind(engine) : null;
  const origUpdateShip = typeof engine?._updateShip === 'function' ? engine._updateShip.bind(engine) : null;
  const origApplyBonusPickup = typeof engine?.applyBonusPickup === 'function'
    ? engine.applyBonusPickup.bind(engine)
    : null;
  const origSetState = typeof engine?._setState === 'function' ? engine._setState.bind(engine) : null;

  const getEarnedScore = () => {
    const base = toNonNegativeBigInt(counters.startBaselineScore);
    return score > base ? score - base : 0n;
  };

  const getEarnedRocks = () => {
    const total = toNonNegativeBigInt(counters.rocks?.total);
    const base = toNonNegativeBigInt(counters.startBaselineRocks);
    const diff = total > base ? total - base : 0n;
    return diff <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(diff) : diff;
  };

  const updateBestIfNeeded = () => {
    const earned = getEarnedScore();
    if (earned > bestScore) {
      bestScore = earned;
      writePersistedBestScore(store, bestScore);
    }
  };

  const getStats = () => {
    const earned = getEarnedScore();
    const earnedRocks = getEarnedRocks();
    const pacePtsPerMin = computePacePtsPerMin(earned, counters.playTicks);
    const rocksPerSec = computeRocksPerSec(earnedRocks, counters.playTicks);
    const marksmanship = computeMarksmanship(counters.combat.bulletsFired, counters.combat.bulletsHit);
    return {
      score,
      bestScore,
      overCap: score > STOCK_MAX_SCORE,
      pacePtsPerMin,
      rocksPerSec,
      fps: getRollingFps(),
      earnedRocks,
      wave: Math.max(0, Math.trunc(Number(engine?.wave) || 0)),
      modifiers: getWaveModifiers(engine),
      wavesCleared: counters.wavesCleared,
      playTicks: counters.playTicks,
      runTime: formatRunTime(counters.playTicks),
      peakRocks: counters.peakRocks,
      rocksLeft: getCachedRocksLeft(),
      shipsLost: counters.shipsLost,
      hyperspaceJumps: counters.hyperspaceJumps,
      startWaveOffset: counters.startWaveOffset || 1,
      startBaselineScore: toNonNegativeBigInt(counters.startBaselineScore),
      startBaselineRocks: typeof counters.startBaselineRocks === 'bigint'
        ? counters.startBaselineRocks
        : Math.max(0, Math.trunc(Number(counters.startBaselineRocks) || 0)),
      reservoirState: cpuReservoir && cpuReservoir.active ? cpuReservoir.serialize() : null,
      canSave: typeof engine?.canSaveOrQuit === 'function'
        ? engine.canSaveOrQuit()
        : (engine?.state === GameState.PLAYING || engine?.state === GameState.PAUSED),
      saveSlots: saveSlots.map((slot) => (slot ? {
        savedAt: slot.savedAt,
        wave: slot.engineState.wave,
        score: toNonNegativeBigInt(slot.telemetry.score),
        slotName: slot.slotName,
      } : null)),
      rocks: { ...counters.rocks },
      aliens: { ...counters.aliens },
      combat: {
        ...counters.combat,
        marksmanship,
      },
      bonuses: { ...counters.bonuses },
    };
  };

  const getCompactStats = () => ({
    compact: true,
    wave: Math.max(1, Math.trunc(Number(engine?.wave) || 1)),
    combat: {
      marksmanship: computeMarksmanship(counters.combat.bulletsFired, counters.combat.bulletsHit),
    },
  });

  const DENSE_HUD_THROTTLE_THRESHOLD = 100_000;
  const DENSE_HUD_FLUSH_INTERVAL_MS = 67;
  let lastHudFlushMs = -Infinity;
  let lastEmitWave = engine?.wave;
  let lastEmitScore = score;
  let lastEmitState = engine?.state;

  const emit = (force = false, { allowThrottle = false } = {}) => {
    if (!force && stepDepth > 0) return;
    const rockCount = engine?._rockPool
      ? engine._rockPool.length
      : (isRockListLike(engine?.rocks) ? engine.rocks.length : 0);
    const isDenseCpu = rockCount >= DENSE_HUD_THROTTLE_THRESHOLD && !engine?._gpuEasyBridge?.isActive?.();
    const curState = engine?.state;
    const curWave = engine?.wave;
    const critical =
      curWave !== lastEmitWave ||
      (score === 0n && lastEmitScore !== 0n) ||
      curState !== lastEmitState ||
      curState !== GameState.PLAYING;
    const tNow = Number(getNow());
    if (
      allowThrottle &&
      !force &&
      isDenseCpu &&
      !critical &&
      lastHudFlushMs >= 0 &&
      Number.isFinite(tNow) &&
      (tNow - lastHudFlushMs) < DENSE_HUD_FLUSH_INTERVAL_MS
    ) {
      return;
    }
    if (Number.isFinite(tNow)) lastHudFlushMs = tNow;
    lastEmitWave = curWave;
    lastEmitScore = score;
    lastEmitState = curState;
    if (typeof onChange === 'function') {
      const wantFull = typeof shouldBuildDetailedStats === 'function' ? Boolean(shouldBuildDetailedStats()) : true;
      onChange(score, score > STOCK_MAX_SCORE, wantFull ? getStats() : getCompactStats());
    }
  };

  const resetRun = (initialScore = 0n, { includePeakRocks = false, baselineScore = 0n, baselineRocks = 0, skipBestUpdate = false } = {}) => {
    resetFps();
    rocksLeftDirty = true;
    cpuReservoir = null;
    syncCpuReservoirToEngine();
    counters = createEmptyRunCounters();
    counters.startBaselineScore = toNonNegativeBigInt(baselineScore);
    counters.startBaselineRocks = typeof baselineRocks === 'bigint'
      ? baselineRocks
      : Math.max(0, Math.trunc(Number(baselineRocks) || 0));
    if (includePeakRocks) {
      counters.peakRocks = Math.max(0, engine?.rocks?.length || 0);
    }
    score = toNonNegativeBigInt(initialScore);
    if (!skipBestUpdate) {
      updateBestIfNeeded();
    }
  };

  const applySavedTelemetry = (t) => {
    counters = {
      playTicks: t.playTicks,
      wavesCleared: t.wavesCleared,
      peakRocks: maxCountPreserveInt(t.peakRocks, engine?.rocks?.length || 0),
      shipsLost: t.shipsLost,
      hyperspaceJumps: t.hyperspaceJumps,
      startWaveOffset: t.startWaveOffset || 1,
      startBaselineScore: toNonNegativeBigInt(t.startBaselineScore),
      startBaselineRocks: toSafeCount(t.startBaselineRocks),
      rocks: {
        total: toSafeCount(t.rocks?.total),
        64: toSafeCount(t.rocks?.[64]),
        48: toSafeCount(t.rocks?.[48]),
        32: toSafeCount(t.rocks?.[32]),
        24: toSafeCount(t.rocks?.[24]),
      },
      aliens: { ...t.aliens },
      combat: {
        ...t.combat,
        shieldRamKills: toSafeCount(t.combat?.shieldRamKills),
      },
      bonuses: { ...t.bonuses },
    };
    score = toNonNegativeBigInt(t.score);
    updateBestIfNeeded();
  };

  const runInitWaveWithReservoir = (waveNum, ...rest) => {
    if (pendingFullRestore?.engineState?.reservoir?.active) {
      engine?._invalidateEpoch?.();
      engine?._rockPool?.clear();
      return undefined;
    }
    const waveN = Math.max(1, Math.trunc(Number(waveNum) || 1));
    const totalRocks = computeWaveRockCountBigInt(waveN);
    if (totalRocks > getCpuThreshold()) {
      spawnCpuReservoirWave(waveN);
      return undefined;
    }
    cpuReservoir = null;
    syncCpuReservoirToEngine();
    return origInitWave ? origInitWave(waveNum, ...rest) : undefined;
  };

  if (origAddScore) {
    engine.addScore = function wrappedAddScore(points) {
      const delta = Math.trunc(Number(points));
      if (Number.isFinite(delta) && delta !== 0) {
        score += BigInt(delta);
        if (score < 0n) score = 0n;
        updateBestIfNeeded();
      }
      const res = origAddScore(points);
      emit(false, { allowThrottle: true });
      return res;
    };
  }

  if (origSetScore) {
    engine.setScore = function wrappedSetScore(value) {
      score = toNonNegativeBigInt(value);
      updateBestIfNeeded();
      const res = origSetScore(value);
      emit();
      return res;
    };
  }

  if (origStartNewGame) {
    engine.startNewGame = function wrappedStartNewGame(...args) {
      if (!insideModStart) {
        pendingStartWave = null;
        pendingFullRestore = null;
      }
      stepDepth++;
      let res;
      try {
        resetRun(0n, { includePeakRocks: false });
        res = origStartNewGame(...args);
        if (engine?.state === GameState.PLAYING) {
          counters.peakRocks = maxCountPreserveInt(counters.peakRocks, engine?.rocks?.length || 0);
        }
      } finally {
        stepDepth--;
      }
      emit();
      return res;
    };
  }

  if (origSetupNewGame) {
    engine._setupNewGame = function wrappedSetupNewGame(...args) {
      pendingFullRestore = null;
      stepDepth++;
      let res;
      try {
        resetRun(0n, { includePeakRocks: false });
        res = origSetupNewGame(...args);
        if (pendingStartWave !== null && pendingStartWave >= 1) {
          const waveN = pendingStartWave;
          pendingStartWave = null;
          const baseline = computeWaveStartBaseline(waveN);
          score = baseline.score;
          if (origSetScore) {
            origSetScore(baseline.score > STOCK_MAX_SCORE ? DEFAULTS.maxScore : Number(baseline.score));
          } else {
            engine.score = baseline.score > STOCK_MAX_SCORE ? DEFAULTS.maxScore : Number(baseline.score);
          }
          engine.scoreDirty = baseline.score > 0n;
          engine.wave = waveN;
          let expectedPeakRocks = 0;
          const useGpuForWave = Boolean(
            engine?._gpuEasyBridge?.shouldUseGpuForWave?.(waveN) ??
            engine?._gpuEasyBridge?.isEngagedAndGpuEnabled?.()
          );
          let gpuSpawnedOrPending = false;
          if (useGpuForWave) {
            engine.rocks.length = 0;
            engine.fastRocks = waveN % 3 === 0;
            engine.babyRocks = waveN % 4 === 0;
            engine.justMiners = waveN % 5 === 0;
            engine.bonusORama = waveN % 11 === 0;
            engine.rockSetIndex = (waveN - 1) % ROCKSET_COUNT;
            if (engine._gpuEasyBridge.isActive?.()) {
              gpuSpawnedOrPending = Boolean(engine._gpuEasyBridge.spawnWaveDirect(waveN));
            } else {
              engine._gpuEasyBridge.markPendingGpuWaveSpawn();
              gpuSpawnedOrPending = true;
            }
            if (gpuSpawnedOrPending) {
              expectedPeakRocks = serializeJsonCount(computeWaveRockCountBigInt(waveN));
            }
          }
          if (!gpuSpawnedOrPending) {
            runInitWaveWithReservoir(waveN);
            if (typeof engine.renderPlayfield === 'function') {
              engine.renderPlayfield();
            }
            engine?._gpuEasyBridge?.markFreshCpuWave?.(waveN);
            const matPeak = initCachedRocksFromWaveStart(engine?._rockPool);
            expectedPeakRocks = cpuReservoir?.active
              ? serializeJsonCount(computeWaveRockCountBigInt(waveN))
              : matPeak;
          }
          counters = createEmptyRunCounters();
          counters.wavesCleared = baseline.wavesCleared;
          counters.startWaveOffset = waveN;
          counters.startBaselineScore = baseline.score;
          counters.startBaselineRocks = baseline.rocks.total;
          counters.rocks = { ...baseline.rocks };
          counters.peakRocks = maxCountPreserveInt(0, expectedPeakRocks);
        } else {
          counters.peakRocks = maxCountPreserveInt(0, engine?.rocks?.length || 0);
        }
        if (ui && typeof ui.syncHud === 'function') ui.syncHud(true);
      } finally {
        stepDepth--;
      }
      emit();
      return res;
    };
  }

  if (origLoadSavedGame) {
    engine.loadSavedGame = function wrappedLoadSavedGame(saveData, ...rest) {
      if (!insideModLoad) {
        pendingStartWave = null;
        pendingFullRestore = null;
      }
      const res = origLoadSavedGame(saveData, ...rest);
      const isPlaying = engine?.state === GameState.PLAYING;
      if (!isPlaying) {
        const effectiveScore = pendingFullRestore
          ? pendingFullRestore.telemetry.score
          : (engine?.pendingLoadData?.score ?? engine?.score);
        const baselineScore = pendingFullRestore
          ? pendingFullRestore.telemetry.startBaselineScore
          : 0n;
        const baselineRocks = pendingFullRestore
          ? pendingFullRestore.telemetry.startBaselineRocks
          : 0;
        resetRun(toNonNegativeBigInt(effectiveScore), {
          includePeakRocks: false,
          baselineScore,
          baselineRocks,
          skipBestUpdate: Boolean(pendingFullRestore),
        });
      }
      emit();
      return res;
    };
  }

  if (origApplyPendingLoad) {
    engine._applyPendingLoad = function wrappedApplyPendingLoad(...args) {
      pendingStartWave = null;
      const res = origApplyPendingLoad(...args);
      if (pendingFullRestore) {
        const full = pendingFullRestore;
        pendingFullRestore = null;
        restoreFullSaveState(engine, full);
        if (origSetScore) {
          origSetScore(full.baseSave.score);
        }
        applySavedTelemetry(full.telemetry);
      } else {
        resetRun(toNonNegativeBigInt(engine?.score), { includePeakRocks: true });
      }
      if (ui && typeof ui.syncHud === 'function') ui.syncHud(true);
      emit();
      return res;
    };
  }

  if (origQuitToTitle) {
    engine.quitToTitle = function wrappedQuitToTitle(...args) {
      const res = origQuitToTitle(...args);
      if (res) {
        resetRun(0n, { includePeakRocks: false });
        emit();
      }
      return res;
    };
  }

  if (origStepTick) {
    engine.stepTick = function wrappedStepTick(...args) {
      const wasPlaying = engine.state === GameState.PLAYING;
      if (wasPlaying) {
        counters.playTicks++;
      }
      stepDepth++;
      let res;
      try {
        res = origStepTick(...args);
        syncRocksLen();
        if (engine?.state !== GameState.PLAYING || engine?.modalOpen) {
          resetFps();
        }
        if (wasPlaying && engine.state === GameState.NEXT_WAVE) {
          counters.wavesCleared++;
        }
        if (engine.state === GameState.PLAYING || engine.state === GameState.NEXT_WAVE) {
          counters.peakRocks = maxCountPreserveInt(counters.peakRocks, engine?.rocks?.length || 0);
        }
      } finally {
        stepDepth--;
      }
      emit(false, { allowThrottle: true });
      return res;
    };
  }

  if (origInitWave) {
    engine._initWave = function wrappedInitWave(...args) {
      resetFps();
      stepDepth++;
      let res;
      try {
        const pool = engine?._rockPool;
        res = runInitWaveWithReservoir(...args);
        const lenAfter = initCachedRocksFromWaveStart(pool);
        const waveTotal = cpuReservoir?.active
          ? computeWaveRockCountBigInt(args[0] ?? engine?.wave)
          : lenAfter;
        counters.peakRocks = maxCountPreserveInt(counters.peakRocks, waveTotal);
      } finally {
        stepDepth--;
      }
      emit();
      return res;
    };
  }

  if (origCheckAlienSpawns) {
    engine._checkAlienSpawns = function wrappedCheckAlienSpawns(...args) {
      replenishCpuReservoirIfNeeded();
      return origCheckAlienSpawns(...args);
    };
  }

  if (origRenderPlayfield) {
    engine.renderPlayfield = function wrappedRenderPlayfield(...args) {
      const res = origRenderPlayfield(...args);
      recordFpsSample();
      if (stepDepth === 0) emit(false, { allowThrottle: true });
      return res;
    };
  }

  if (origUpdateRocks) {
    engine._updateRocks = function wrappedUpdateRocks(...args) {
      const res = origUpdateRocks(...args);
      syncRocksLen();
      return res;
    };
  }

  if (origSpawnRock) {
    engine.spawnRock = function wrappedSpawnRock(...args) {
      const pool = engine?._rockPool;
      const lenBefore = pool ? pool.length : (isRockListLike(engine?.rocks) ? engine.rocks.length : -1);
      const rock = origSpawnRock(...args);
      const lenAfter = pool ? pool.length : (isRockListLike(engine?.rocks) ? engine.rocks.length : -1);
      if (!rocksLeftDirty && rock && lenBefore === cachedRocksLen && lenAfter === lenBefore + 1) {
        if (!rock.dead) {
          const sz = rock.size;
          const rem = ROCK_REMAINING_KILLS[sz] || 0;
          if (sz === 64 || sz === 48 || sz === 32 || sz === 24) {
            cachedRocksLeft.bySize[sz]++;
          }
          cachedRocksLeft.live++;
          cachedRocksLeft.total += rem;
        }
        cachedRocksLen = lenAfter;
      } else {
        rocksLeftDirty = true;
      }
      counters.peakRocks = maxCountPreserveInt(counters.peakRocks, lenAfter);
      if (stepDepth === 0) emit(false, { allowThrottle: true });
      return rock;
    };
  }

  const applyCpuReserveAbsorption = (absorbed) => {
    if (!absorbed || absorbed.rootsAbsorbed <= 0n) return;
    if (absorbed.scoreDelta > 0n) {
      score += absorbed.scoreDelta;
      const stockVal = Number(score > STOCK_MAX_SCORE ? STOCK_MAX_SCORE : score);
      if (origSetScore) origSetScore(stockVal);
      else if (engine) engine.score = stockVal;
      if (engine) engine.scoreDirty = true;
      updateBestIfNeeded();
    }
    if (absorbed.killsAbsorbed > 0n) {
      counters.rocks.total = addCounterPreserveInt(counters.rocks.total, absorbed.killsAbsorbed);
      counters.rocks[64] = addCounterPreserveInt(counters.rocks[64], absorbed.bySize[64]);
      counters.rocks[48] = addCounterPreserveInt(counters.rocks[48], absorbed.bySize[48]);
      counters.rocks[32] = addCounterPreserveInt(counters.rocks[32], absorbed.bySize[32]);
      counters.rocks[24] = addCounterPreserveInt(counters.rocks[24], absorbed.bySize[24]);
      counters.combat.shieldRamKills = addCounterPreserveInt(counters.combat.shieldRamKills, absorbed.killsAbsorbed);
    }
    syncCpuReservoirToEngine();
  };

  if (origDestroyRock) {
    engine._destroyRock = function wrappedDestroyRock(rock, awardScore, impactSource = null) {
      const pool = engine?._rockPool;
      const lenBefore = pool ? pool.length : (isRockListLike(engine?.rocks) ? engine.rocks.length : -1);
      const wasAlive = Boolean(rock && !rock.dead);
      const eligible = Boolean(wasAlive && awardScore);
      const size = rock ? rock.size : 0;
      const canAbsorb = Boolean(
        eligible &&
        !impactSource &&
        cpuReservoir &&
        cpuReservoir.active &&
        cpuReservoir.reserveRemaining > 0n &&
        !engine?._gpuEasyBridge?.isActive?.()
      );
      if (canAbsorb && lenBefore >= 0 && (rocksLeftDirty || lenBefore !== cachedRocksLen || (Number(engine?.wave) || 0) !== cachedRocksWave)) {
        cachedRocksLeft = computeRocksLeft(engine);
        cachedRocksLen = lenBefore;
        cachedRocksWave = Number(engine?.wave) || 0;
        rocksLeftDirty = false;
      }
      const matAliveBefore = canAbsorb ? cachedRocksLeft.live : 0;
      const matTotalBefore = canAbsorb ? cachedRocksLeft.total : 0;
      const canDecrementEarly = wasAlive && !rocksLeftDirty && lenBefore === cachedRocksLen && lenBefore >= 0;
      if (canDecrementEarly) {
        const rem = ROCK_REMAINING_KILLS[size] || 0;
        if (size === 64 || size === 48 || size === 32 || size === 24) {
          cachedRocksLeft.bySize[size] = Math.max(0, cachedRocksLeft.bySize[size] - 1);
        }
        cachedRocksLeft.live = Math.max(0, cachedRocksLeft.live - 1);
        cachedRocksLeft.total = Math.max(0, cachedRocksLeft.total - rem);
      } else if (wasAlive) {
        rocksLeftDirty = true;
      }
      const res = origDestroyRock(rock, awardScore, impactSource);
      if (canDecrementEarly && (!rock || !rock.dead)) {
        rocksLeftDirty = true;
      }
      if (eligible && rock && rock.dead) {
        counters.rocks.total = addCounterPreserveInt(counters.rocks.total, 1);
        if (size === 64 || size === 48 || size === 32 || size === 24) {
          counters.rocks[size] = addCounterPreserveInt(counters.rocks[size], 1);
        }
        if (impactSource) {
          counters.combat.bulletKills++;
        } else {
          counters.combat.shieldRamKills = addCounterPreserveInt(counters.combat.shieldRamKills, 1);
          if (canAbsorb) {
            const absorbed = cpuReservoir.absorbShieldRamKills({
              ramKills: 1,
              matAliveBefore,
              matTotalKillsBefore: matTotalBefore,
            });
            applyCpuReserveAbsorption(absorbed);
          }
        }
        if (stepDepth === 0) emit(false, { allowThrottle: true });
      } else if (wasAlive && rock && rock.dead) {
        if (stepDepth === 0) emit(false, { allowThrottle: true });
      }
      return res;
    };
  }

  if (origDestroyRocksBatch) {
    const batchTierCounts = new Int32Array(5);
    engine._destroyRocksBatch = function wrappedDestroyRocksBatch(indices, awardScore) {
      const pool = engine?._rockPool;
      if (!pool || pool.overflow !== null) {
        return origDestroyRocksBatch(indices, awardScore);
      }
      const lenBefore = pool.length;
      const canAbsorb = Boolean(
        awardScore &&
        cpuReservoir &&
        cpuReservoir.active &&
        cpuReservoir.reserveRemaining > 0n &&
        !engine?._gpuEasyBridge?.isActive?.()
      );
      if (canAbsorb && (rocksLeftDirty || lenBefore !== cachedRocksLen || (Number(engine?.wave) || 0) !== cachedRocksWave)) {
        cachedRocksLeft = computeRocksLeft(engine);
        cachedRocksLen = lenBefore;
        cachedRocksWave = Number(engine?.wave) || 0;
        rocksLeftDirty = false;
      }
      const matAliveBefore = canAbsorb ? cachedRocksLeft.live : 0;
      const matTotalBefore = canAbsorb ? cachedRocksLeft.total : 0;
      batchTierCounts[4] = 0;
      const killed = origDestroyRocksBatch(indices, awardScore, batchTierCounts);
      const lenAfter = pool.length;
      let k64 = 0;
      let k48 = 0;
      let k32 = 0;
      let k24 = 0;
      let totalKilled = 0;
      if (batchTierCounts[4] === 1) {
        k24 = batchTierCounts[0];
        k32 = batchTierCounts[1];
        k48 = batchTierCounts[2];
        k64 = batchTierCounts[3];
        totalKilled = k64 + k48 + k32 + k24;
      }
      if (killed !== totalKilled) {
        rocksLeftDirty = true;
      } else if (!rocksLeftDirty && lenBefore === cachedRocksLen) {
        cachedRocksLeft.bySize[64] = Math.max(0, cachedRocksLeft.bySize[64] - k64);
        cachedRocksLeft.bySize[48] = Math.max(0, cachedRocksLeft.bySize[48] - k48 + k64);
        cachedRocksLeft.bySize[32] = Math.max(0, cachedRocksLeft.bySize[32] - k32 + k64 + k48);
        cachedRocksLeft.bySize[24] = Math.max(
          0,
          cachedRocksLeft.bySize[24] - k24 + k64 + k48 + k32 * 2
        );
        cachedRocksLeft.live = Math.max(0, cachedRocksLeft.live + k64 * 2 + k48 + k32 - k24);
        cachedRocksLeft.total = Math.max(0, cachedRocksLeft.total - totalKilled);
        cachedRocksLen = lenAfter;
      } else if (totalKilled > 0) {
        rocksLeftDirty = true;
      }
      counters.peakRocks = maxCountPreserveInt(counters.peakRocks, lenAfter);
      if (awardScore && killed > 0) {
        if (killed === totalKilled) {
          counters.rocks.total = addCounterPreserveInt(counters.rocks.total, totalKilled);
          counters.rocks[64] = addCounterPreserveInt(counters.rocks[64], k64);
          counters.rocks[48] = addCounterPreserveInt(counters.rocks[48], k48);
          counters.rocks[32] = addCounterPreserveInt(counters.rocks[32], k32);
          counters.rocks[24] = addCounterPreserveInt(counters.rocks[24], k24);
        } else {
          counters.rocks.total = addCounterPreserveInt(counters.rocks.total, killed);
        }
        counters.combat.shieldRamKills = addCounterPreserveInt(counters.combat.shieldRamKills, killed);
        if (canAbsorb) {
          const absorbed = cpuReservoir.absorbShieldRamKills({
            ramKills: killed,
            matAliveBefore,
            matTotalKillsBefore: matTotalBefore,
          });
          applyCpuReserveAbsorption(absorbed);
        }
        if (stepDepth === 0) emit(false, { allowThrottle: true });
      } else if (killed > 0 && stepDepth === 0) {
        emit(false, { allowThrottle: true });
      }
      return killed;
    };
  }

  if (origSpawnPlayerBullet) {
    engine._spawnPlayerBullet = function wrappedSpawnPlayerBullet(...args) {
      const res = origSpawnPlayerBullet(...args);
      counters.combat.bulletsFired++;
      emit(false, { allowThrottle: true });
      return res;
    };
  }

  if (origUpdateBullets) {
    engine._updateBullets = function wrappedUpdateBullets(...args) {
      const prevHits = Number(engine.shotsHit || 0);
      const res = origUpdateBullets(...args);
      const deltaHits = Math.max(0, Number(engine.shotsHit || 0) - prevHits);
      if (deltaHits > 0) {
        counters.combat.bulletsHit += deltaHits;
      }
      syncRocksLen();
      emit(false, { allowThrottle: true });
      return res;
    };
  }

  if (origUpdateShip) {
    engine._updateShip = function wrappedUpdateShip(...args) {
      const wasDead = Boolean(engine.shipDead);
      const hyperPending = Boolean(engine.ship?.alive && engine.input?.hyper?.edge);
      const aliveAliens = (engine.aliens || []).filter((a) => a && !a.dead && a.hp > 0);
      const res = origUpdateShip(...args);
      syncRocksLen();
      if (hyperPending && engine.input && !engine.input.hyper.edge) {
        counters.hyperspaceJumps++;
      }
      if (!wasDead && engine.shipDead) {
        counters.shipsLost++;
      }
      for (const a of aliveAliens) {
        if (a.hp <= 0) {
          ramKilledAliens.add(a);
        }
      }
      emit(false, { allowThrottle: true });
      return res;
    };
  }

  if (origUpdateAliens) {
    engine._updateAliens = function wrappedUpdateAliens(...args) {
      const pendingDead = (engine.aliens || []).filter((a) => a && !a.dead && a.hp <= 0);
      const res = origUpdateAliens(...args);
      for (const a of pendingDead) {
        if (!a.dead) continue;
        counters.aliens.total++;
        if (a.alienKind === AlienKind.WIMPY) counters.aliens.wimpy++;
        else if (a.alienKind === AlienKind.MINER) counters.aliens.miner++;
        else if (a.alienKind === AlienKind.HEFTY) counters.aliens.hefty++;

        if (ramKilledAliens.has(a)) {
          counters.combat.shieldRamKills = addCounterPreserveInt(counters.combat.shieldRamKills, 1);
          ramKilledAliens.delete(a);
        } else {
          counters.combat.bulletKills++;
        }
      }
      if (pendingDead.length > 0) emit(false, { allowThrottle: true });
      return res;
    };
  }

  if (origApplyBonusPickup) {
    engine.applyBonusPickup = function wrappedApplyBonusPickup(bonusKind, forcedRoll = null) {
      const label = origApplyBonusPickup(bonusKind, forcedRoll);
      counters.bonuses.total++;
      if (bonusKind === BonusKind.ENGINE) counters.bonuses.engine++;
      else if (bonusKind === BonusKind.WEAPON) counters.bonuses.weapon++;
      else if (bonusKind === BonusKind.SHIELD) counters.bonuses.shield++;
      if (label === 'Extra Ship!') counters.bonuses.extraShip++;
      emit(false, { allowThrottle: true });
      return label;
    };
  }

  if (origSetState) {
    engine._setState = function wrappedSetState(nextState, ...args) {
      const prevState = engine.state;
      const res = origSetState(nextState, ...args);
      if (stepDepth === 0 && engine.state !== prevState) {
        emit(true);
      }
      return res;
    };
  }

  if (engine?._gpuEasyBridge?.attachScoreHooks) {
    engine._gpuEasyBridge.attachScoreHooks({
      applyGpuSyncDelta(folded) {
        if (!folded) return;
        const abs = folded.absorbedReserve || null;
        const absKills = toNonNegativeBigInt(abs?.killsAbsorbed);
        const absBySize = abs?.bySize || {};
        const delta = toNonNegativeBigInt(folded.deltaScoreBigInt ?? folded.deltaScore);
        if (delta > 0n) {
          score += delta;
          const stockVal = Number(score > STOCK_MAX_SCORE ? STOCK_MAX_SCORE : score);
          if (origSetScore) origSetScore(stockVal);
          else if (engine) engine.score = stockVal;
          if (engine) engine.scoreDirty = true;
          updateBestIfNeeded();
        }
        const k = folded.kills || {};
        counters.rocks[64] = addCounterPreserveInt(counters.rocks[64], BigInt(Number(k[64] || 0)) + toNonNegativeBigInt(absBySize[64]));
        counters.rocks[48] = addCounterPreserveInt(counters.rocks[48], BigInt(Number(k[48] || 0)) + toNonNegativeBigInt(absBySize[48]));
        counters.rocks[32] = addCounterPreserveInt(counters.rocks[32], BigInt(Number(k[32] || 0)) + toNonNegativeBigInt(absBySize[32]));
        counters.rocks[24] = addCounterPreserveInt(counters.rocks[24], BigInt(Number(k[24] || 0)) + toNonNegativeBigInt(absBySize[24]));
        counters.rocks.total = addCounterPreserveInt(counters.rocks.total, BigInt(Number(k.total || 0)) + absKills);
        counters.combat.bulletKills += Number(folded.bulletKills || 0);
        counters.combat.shieldRamKills = addCounterPreserveInt(
          counters.combat.shieldRamKills,
          BigInt(Number(folded.shieldKills || 0)) + absKills
        );
        counters.combat.bulletsHit += Number(folded.bulletsHit || 0);
        counters.peakRocks = maxCountPreserveInt(counters.peakRocks, Number(folded.rocksAlive || 0));
        rocksLeftDirty = true;
        emit(true);
      },
      onGpuWaveCleared(nextWave) {
        counters.wavesCleared++;
        counters.peakRocks = maxCountPreserveInt(counters.peakRocks, serializeJsonCount(computeWaveRockCountBigInt(nextWave)));
        rocksLeftDirty = true;
        emit(true);
      },
      onGpuWaveSpawned(waveNum, count, resInfo = null) {
        const waveTotal = resInfo?.active
          ? serializeJsonCount(toNonNegativeBigInt(resInfo.totalInitial ?? computeWaveRockCountBigInt(waveNum)))
          : Number(count || 0);
        counters.peakRocks = maxCountPreserveInt(counters.peakRocks, waveTotal);
        rocksLeftDirty = true;
        emit(true);
      },
      onGpuModeChanged(gpuOn, rocksAlive) {
        if (gpuOn) {
          counters.peakRocks = maxCountPreserveInt(counters.peakRocks, Number(rocksAlive || 0));
        }
        rocksLeftDirty = true;
        emit(true);
      },
      getCpuReservoirState() {
        return cpuReservoir && cpuReservoir.active ? cpuReservoir.serialize() : null;
      },
      supportsReservoirWave() {
        return true;
      },
      restoreCpuReservoirFromGpu(gpuResInfo) {
        if (!gpuResInfo || !gpuResInfo.active) {
          cpuReservoir = null;
          syncCpuReservoirToEngine();
          return;
        }
        const waveN = Math.max(1, Math.trunc(Number(gpuResInfo.wave ?? engine?.wave) || 1));
        const r = new RockReservoir({ threshold: getCpuThreshold(), windowSize: getCpuWindow() });
        r.restore({
          ...gpuResInfo,
          wave: waveN,
          threshold: getCpuThreshold().toString(),
          windowSize: getCpuWindow(),
        });
        cpuReservoir = r;
        syncCpuReservoirToEngine();
        rocksLeftDirty = true;
      },
      respawnCpuWaveWithReservoir(waveNum, gpuResInfo) {
        const waveN = Math.max(1, Math.trunc(Number(waveNum ?? engine?.wave) || 1));
        const totalRem = gpuResInfo?.active
          ? toNonNegativeBigInt(gpuResInfo.totalAlive ?? (BigInt(gpuResInfo.materializedAlive || 0) + toNonNegativeBigInt(gpuResInfo.reserveRemaining)))
          : computeWaveRockCountBigInt(waveN);
        if (totalRem > getCpuThreshold() || gpuResInfo?.active) {
          spawnCpuReservoirWave(waveN, {
            overrideReserve: totalRem,
            overrideSeed: gpuResInfo?.seed ?? null,
            overrideStreamSeq: gpuResInfo?.streamSeq ?? null,
            overrideRamKillAccumScaled: gpuResInfo?.ramKillAccumScaled ?? null,
          });
          rocksLeftDirty = true;
        } else if (origInitWave) {
          cpuReservoir = null;
          syncCpuReservoirToEngine();
          origInitWave(waveN);
        }
      },
      onCpuRocksRestored() {
        rocksLeftDirty = true;
        counters.peakRocks = maxCountPreserveInt(counters.peakRocks, engine?.rocks?.length || 0);
        emit(true);
      },
      onGpuFrameRendered() {
        recordFpsSample();
        emit(false, { allowThrottle: true });
      },
    });
  }

  const destroy = () => {
    if (engine?._gpuEasyBridge?.attachScoreHooks) {
      engine._gpuEasyBridge.attachScoreHooks(null);
    }
    if (origAddScore) engine.addScore = origAddScore;
    if (origSetScore) engine.setScore = origSetScore;
    if (origStartNewGame) engine.startNewGame = origStartNewGame;
    if (origSetupNewGame) engine._setupNewGame = origSetupNewGame;
    if (origLoadSavedGame) engine.loadSavedGame = origLoadSavedGame;
    if (origApplyPendingLoad) engine._applyPendingLoad = origApplyPendingLoad;
    if (origQuitToTitle) engine.quitToTitle = origQuitToTitle;
    if (origStepTick) engine.stepTick = origStepTick;
    if (origRenderPlayfield) {
      if (hadOwnRenderPlayfield) engine.renderPlayfield = rawRenderPlayfield;
      else delete engine.renderPlayfield;
    }
    if (origInitWave) engine._initWave = origInitWave;
    if (origCheckAlienSpawns) engine._checkAlienSpawns = origCheckAlienSpawns;
    if (origUpdateRocks) engine._updateRocks = origUpdateRocks;
    if (origSpawnRock) engine.spawnRock = origSpawnRock;
    if (origDestroyRock) engine._destroyRock = origDestroyRock;
    if (origDestroyRocksBatch) engine._destroyRocksBatch = origDestroyRocksBatch;
    if (origSpawnPlayerBullet) engine._spawnPlayerBullet = origSpawnPlayerBullet;
    if (origUpdateBullets) engine._updateBullets = origUpdateBullets;
    if (origUpdateAliens) engine._updateAliens = origUpdateAliens;
    if (origUpdateShip) engine._updateShip = origUpdateShip;
    if (origApplyBonusPickup) engine.applyBonusPickup = origApplyBonusPickup;
    if (origSetState) engine._setState = origSetState;
    if (engine) {
      delete engine._cpuReservoirRestoreHook;
      delete engine._cpuReservoirState;
    }
  };

  const startAtWave = (waveNum) => {
    const waveN = intRange(waveNum, 1, Number.MAX_SAFE_INTEGER, 1);
    pendingFullRestore = null;
    pendingStartWave = waveN === 1 ? null : waveN;
    if (typeof engine?.startNewGame === 'function') {
      const preserveGpu = Boolean(
        engine?._gpuEasyBridge?.shouldUseGpuForWave?.(waveN) ??
        engine?._gpuEasyBridge?.isEngagedAndGpuEnabled?.()
      );
      if (preserveGpu) {
        engine._gpuEasyBridge.setWaveJumpPreservingGpu(true, waveN > 500);
      }
      insideModStart = true;
      try {
        engine.startNewGame();
      } finally {
        insideModStart = false;
        if (preserveGpu && engine?.state !== GameState.START_NEW_FADE_OUT) {
          if (engine?.state === GameState.PLAYING) {
            engine._gpuEasyBridge.activatePendingGpuWaveSpawn?.();
          }
          engine._gpuEasyBridge.setWaveJumpPreservingGpu(false);
        }
      }
    }
    return waveN;
  };

  const saveSlot = (slotIdx) => {
    const idx = intRange(slotIdx, 0, SAVE_SLOT_COUNT - 1, 0);
    const canSave = typeof engine?.canSaveOrQuit === 'function'
      ? engine.canSaveOrQuit()
      : (engine?.state === GameState.PLAYING || engine?.state === GameState.PAUSED);
    if (!canSave) {
      return { ok: false, error: 'Start a game to save' };
    }
    const gpuReservoirActive = Boolean(engine?._gpuEasyBridge?.getReservoirInfo?.()?.active);
    if (engine?._gpuEasyBridge?.isActive?.() && !gpuReservoirActive && isRockListLike(engine.rocks) && engine.rocks.length === 0
      && (engine._gpuEasyBridge.getRocksAlive?.() || 0) > 0) {
      return { ok: false, error: 'Read back GPU rocks before saving' };
    }
    const payload = captureFullSaveState(engine, getStats());
    if (!payload) return { ok: false, error: 'Capture failed' };
    payload.slotName = `Slot ${idx + 1}`;
    saveSlots = saveSlots.slice();
    saveSlots[idx] = payload;
    writeSaveSlots(store, saveSlots);
    emit(true);
    return { ok: true, slotIndex: idx, payload };
  };

  const loadSlot = (slotIdx) => {
    const idx = intRange(slotIdx, 0, SAVE_SLOT_COUNT - 1, 0);
    const payload = parseFullSavePayload(saveSlots[idx]);
    if (!payload) return { ok: false, error: 'Slot is empty' };
    pendingStartWave = null;
    pendingFullRestore = payload;
    engine?._gpuEasyBridge?.exitForLoad?.();
    if (typeof engine?.loadSavedGame === 'function') {
      insideModLoad = true;
      try {
        engine.loadSavedGame(payload.baseSave, payload.slotName || `Slot ${idx + 1}`);
      } finally {
        insideModLoad = false;
      }
    }
    return { ok: true, slotIndex: idx, payload };
  };

  const exportSaveJson = (slotIdx = null) => {
    let payload = null;
    if (slotIdx !== null && slotIdx >= 0 && slotIdx < SAVE_SLOT_COUNT) {
      payload = parseFullSavePayload(saveSlots[slotIdx]);
    }
    if (!payload) {
      const canSave = typeof engine?.canSaveOrQuit === 'function'
        ? engine.canSaveOrQuit()
        : (engine?.state === GameState.PLAYING || engine?.state === GameState.PAUSED);
      if (canSave) {
        payload = captureFullSaveState(engine, getStats());
      } else {
        payload = saveSlots.find(Boolean) || null;
      }
    }
    return payload ? JSON.stringify(payload, null, 2) : null;
  };

  const importSaveJson = (rawText, slotIdx = 0) => {
    const idx = intRange(slotIdx, 0, SAVE_SLOT_COUNT - 1, 0);
    const payload = parseFullSavePayload(rawText);
    if (!payload) {
      return { ok: false, error: 'Invalid save JSON' };
    }
    payload.slotName = payload.slotName || `Slot ${idx + 1}`;
    saveSlots = saveSlots.slice();
    saveSlots[idx] = payload;
    writeSaveSlots(store, saveSlots);
    loadSlot(idx);
    return { ok: true, slotIndex: idx, payload };
  };

  return {
    getScore: () => score,
    getBestScore: () => bestScore,
    isOverCap: () => score > STOCK_MAX_SCORE,
    getFormattedScore: () => formatUnboundedScore(score),
    getFormattedBestScore: () => formatUnboundedScore(bestScore),
    getStats,
    getCompactStats,
    getCpuReservoirState: () => (cpuReservoir && cpuReservoir.active ? cpuReservoir.serialize() : null),
    getSaveSlots: () => saveSlots.slice(),
    startAtWave,
    saveSlot,
    loadSlot,
    exportSaveJson,
    importSaveJson,
    syncFromEngine: () => {
      score = toNonNegativeBigInt(engine?.score);
      updateBestIfNeeded();
      emit(true);
      return score;
    },
    destroy,
  };
}

const SCORE_CSS = `
#yaac-score-root {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 41;
  user-select: none;
  -webkit-user-select: none;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 10px;
}
.yaac-score-dock {
  position: fixed;
  width: 212px;
  padding: 4px 5px 5px;
  background: #c0c0c0;
  border-top: 2px solid #ffffff;
  border-left: 2px solid #ffffff;
  border-right: 2px solid #404040;
  border-bottom: 2px solid #404040;
  box-shadow:
    inset -1px -1px 0 #808080,
    inset 1px 1px 0 #dfdfdf,
    2px 2px 6px rgba(0, 0, 0, 0.35);
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 3px;
  pointer-events: auto;
  color: #000000;
}
.yaac-score-dock:not(.collapsed) {
  max-height: calc(100vh - 16px);
  padding-bottom: 14px;
}
.yaac-score-dock.collapsed {
  width: 104px;
  padding: 4px 6px 5px;
  align-items: center;
}
.yaac-score-dock.collapsed .yaac-win-grip,
.yaac-score-dock.collapsed .yaac-win-edge-r,
.yaac-score-dock.collapsed .yaac-win-edge-b {
  display: none;
}
.yaac-score-header {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  padding: 1px 3px 1px 4px;
  background: #000080;
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.3px;
  cursor: pointer;
}
.yaac-score-dock.uncapped .yaac-score-header {
  background: #7a4f00;
}
.yaac-score-hdr-right {
  display: flex;
  align-items: center;
  gap: 4px;
}
.yaac-score-led {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #3d3200;
  border: 1px solid #000000;
  box-shadow: inset 1px 1px 0 rgba(255, 255, 255, 0.25);
}
.yaac-score-dock.uncapped .yaac-score-led {
  background: #ffd426;
  box-shadow: 0 0 6px #ffd426, inset 1px 1px 0 #fff6c2;
}
.yaac-score-toggle {
  min-width: 15px;
  height: 13px;
  padding: 0 3px;
  background: #c0c0c0;
  color: #000000;
  border-top: 1px solid #ffffff;
  border-left: 1px solid #ffffff;
  border-right: 1px solid #404040;
  border-bottom: 1px solid #404040;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 9px;
  font-weight: 700;
  line-height: 11px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.yaac-score-toggle:active {
  border-top: 1px solid #404040;
  border-left: 1px solid #404040;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
}
.yaac-score-readout {
  width: 100%;
  min-height: 23px;
  padding: 2px 4px;
  background: #c0c0c0;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  box-shadow: inset 1px 1px 0 #404040;
  color: #000000;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.yaac-score-dock.uncapped .yaac-score-readout {
  background: #fff9df;
  color: #4f2f00;
}
.yaac-score-caption {
  font-size: 9px;
  font-weight: 700;
  color: #000000;
  letter-spacing: 0.4px;
  line-height: 1;
  text-align: center;
}
.yaac-score-dock.uncapped .yaac-score-caption {
  color: #7a4f00;
}
.yaac-score-mini {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  font-size: 9px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: #202020;
  padding: 1px 2px 0;
}
.yaac-score-dock:not(.collapsed) .yaac-score-mini {
  display: none;
}
.yaac-score-stats {
  width: 100%;
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
  gap: 3px;
  overflow-y: auto;
  overflow-x: hidden;
}
.yaac-score-dock.collapsed .yaac-score-stats {
  display: none;
}
.yaac-score-wave-row,
.yaac-score-io-row {
  display: flex;
  align-items: center;
  gap: 3px;
}
.yaac-score-wave-row {
  justify-content: space-between;
}
.yaac-score-wave-row .yaac-score-row-k,
.yaac-score-wave-row .yaac-score-btn {
  flex-shrink: 0;
  white-space: nowrap;
}
.yaac-score-io-row > .yaac-score-btn {
  flex: 1;
}
.yaac-score-input {
  flex: 1 1 68px;
  min-width: 58px;
  max-width: 96px;
  width: 72px;
  height: 18px;
  padding: 0 3px;
  background: #ffffff;
  color: #000000;
  border-top: 1px solid #404040;
  border-left: 1px solid #404040;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  box-shadow: inset 1px 1px 0 #808080;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 10px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  text-align: right;
  user-select: text;
  -webkit-user-select: text;
}
.yaac-score-btn {
  height: 18px;
  padding: 0 5px;
  background: #c0c0c0;
  color: #000000;
  border-top: 1px solid #ffffff;
  border-left: 1px solid #ffffff;
  border-right: 1px solid #404040;
  border-bottom: 1px solid #404040;
  box-shadow: inset -1px -1px 0 #808080;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 9px;
  font-weight: 700;
  line-height: 16px;
  cursor: pointer;
  white-space: nowrap;
}
.yaac-score-btn:active:not(:disabled) {
  border-top: 1px solid #404040;
  border-left: 1px solid #404040;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  box-shadow: inset 1px 1px 0 #808080;
}
.yaac-score-btn:disabled {
  color: #7a7a7a;
  text-shadow: 1px 1px 0 #ffffff;
  cursor: default;
}
.yaac-score-slot {
  background: #d6d6d6;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  padding: 2px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.yaac-score-slot-hdr {
  font-size: 8px;
  font-weight: 700;
  color: #000080;
  text-align: center;
  line-height: 1;
}
.yaac-score-slot-meta {
  font-size: 8px;
  font-weight: 700;
  color: #202020;
  text-align: center;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  line-height: 1.1;
}
.yaac-score-slot-btns {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 2px;
}
.yaac-score-slot-btns > .yaac-score-btn {
  padding: 0 2px;
  height: 16px;
  line-height: 14px;
  font-size: 8px;
}
.yaac-score-save-msg {
  font-size: 8px;
  font-weight: 700;
  color: #303030;
  max-width: 96px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.yaac-score-save-msg.err {
  color: #a00000;
}
.yaac-score-group {
  background: #c0c0c0;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  padding: 3px 4px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.yaac-score-group-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 9px;
  font-weight: 700;
  color: #000080;
  letter-spacing: 0.2px;
}
.yaac-score-dock.uncapped .yaac-score-group-hdr {
  color: #6b4300;
}
.yaac-score-4grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 2px;
}
.yaac-score-rocks-grid,
.yaac-score-4grid.dense-2x2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 2px;
}
.yaac-score-3grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 2px;
}
.yaac-score-cell {
  background: #d6d6d6;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  padding: 1px 3px;
  display: flex;
  flex-direction: column;
  align-items: center;
  line-height: 1.1;
  min-width: 0;
}
.yaac-score-cell-k {
  font-size: 8px;
  color: #383838;
  font-weight: 700;
}
.yaac-score-cell-v {
  font-size: 10px;
  font-weight: 700;
  color: #000000;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  max-width: 100%;
}
.yaac-score-cell-v.dense {
  font-size: 8.5px;
  letter-spacing: -0.2px;
}
.yaac-score-cell-sub {
  font-size: 8px;
  font-weight: 700;
  color: #303030;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  line-height: 1.05;
}
.yaac-score-dock.landscape:not(.collapsed) {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  grid-template-rows: auto auto minmax(0, 1fr);
  align-items: center;
  gap: 3px 6px;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-header {
  grid-column: 1 / -1;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-readout {
  grid-column: 1;
  min-height: 22px;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-caption {
  grid-column: 2;
  padding: 3px 6px;
  background: #d6d6d6;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  white-space: nowrap;
}
.yaac-score-dock.landscape:not(.collapsed).uncapped .yaac-score-caption {
  background: #fff9df;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-stats {
  grid-column: 1 / -1;
  align-self: stretch;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  grid-auto-rows: auto;
  align-items: stretch;
  gap: 3px;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-run {
  grid-column: 1;
  grid-row: 1 / span 2;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-rocks {
  grid-column: 2;
  grid-row: 1;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-aliens {
  grid-column: 2;
  grid-row: 2;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-combat {
  grid-column: 3;
  grid-row: 1;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-bonus {
  grid-column: 3;
  grid-row: 2;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-saves {
  grid-column: 1 / -1;
  display: grid;
  grid-template-columns: auto minmax(0, 1fr) auto;
  align-items: center;
  gap: 2px 6px;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-saves .yaac-score-group-hdr {
  grid-column: 1 / -1;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-saves .yaac-score-wave-row {
  justify-content: flex-start;
  gap: 4px;
}
.yaac-score-dock.landscape:not(.collapsed) .yaac-score-group-saves .yaac-score-io-row {
  flex-direction: column;
  gap: 2px;
}
.yaac-score-dock.landscape.compact-saves:not(.collapsed) .yaac-score-group-saves {
  grid-template-columns: 1fr auto;
}
.yaac-score-dock.landscape.compact-saves:not(.collapsed) .yaac-score-group-saves .yaac-score-3grid {
  grid-column: 1 / -1;
}
.yaac-score-dock.landscape.compact-saves:not(.collapsed) .yaac-score-group-saves .yaac-score-io-row {
  flex-direction: row;
}
.yaac-score-dock.landscape.narrow-cols:not(.collapsed) .yaac-score-stats {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}
.yaac-score-dock.landscape.narrow-cols:not(.collapsed) .yaac-score-group-aliens,
.yaac-score-dock.landscape.narrow-cols:not(.collapsed) .yaac-score-group-combat,
.yaac-score-dock.landscape.narrow-cols:not(.collapsed) .yaac-score-group-bonus {
  grid-column: auto;
  grid-row: auto;
}
.yaac-score-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  font-size: 9.5px;
  line-height: 1.15;
}
.yaac-score-row-k {
  color: #303030;
}
.yaac-score-row-v {
  font-weight: 700;
  color: #000000;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.yaac-score-mods {
  display: flex;
  flex-wrap: wrap;
  gap: 2px;
  margin-top: 1px;
}
.yaac-score-mod-badge {
  background: #000080;
  color: #ffff80;
  font-size: 8px;
  font-weight: 700;
  padding: 1px 3px;
  letter-spacing: 0.2px;
}
.yaac-score-mod-badge.none {
  background: #808080;
  color: #efefef;
}
.yaac-score-mod-badge.start {
  background: #304860;
  color: #ffffff;
}
body.yaac-touch-portrait .yaac-score-toggle,
body.yaac-touch-landscape .yaac-score-toggle {
  min-width: 22px;
  height: 19px;
  font-size: 12px;
  line-height: 17px;
}
body.yaac-touch-portrait .yaac-score-dock.collapsed {
  width: 112px;
}
body.yaac-touch-landscape .yaac-score-dock.collapsed {
  width: 96px;
  padding: 3px 5px 4px;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) {
  width: min(336px, calc(100vw - 16px));
  max-height: calc(100vh - 20px);
  overflow-y: auto;
  z-index: 50;
}
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) {
  max-height: calc(100vh - 16px);
  overflow-y: auto;
  z-index: 50;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-stats {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  align-items: start;
  gap: 2px;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group,
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) .yaac-score-group {
  padding: 2px 3px;
  gap: 1px;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-row,
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) .yaac-score-row {
  line-height: 1.05;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-cell,
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) .yaac-score-cell {
  padding: 0 2px;
  line-height: 1.05;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-cell-sub,
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) .yaac-score-cell-sub {
  font-size: 7.5px;
  line-height: 1;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-slot,
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) .yaac-score-slot {
  padding: 1px 2px;
  gap: 1px;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group-run {
  grid-row: span 2;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group-saves {
  grid-column: 1 / -1;
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 2px 4px;
  align-items: center;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group-saves .yaac-score-group-hdr,
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group-saves .yaac-score-3grid {
  grid-column: 1 / -1;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group-saves .yaac-score-wave-row {
  grid-column: 1;
  grid-row: 2;
  justify-content: flex-start;
  gap: 4px;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group-saves .yaac-score-io-row {
  grid-column: 2;
  grid-row: 2;
}
`;

export function initUnboundedScoreMod({ engine, ui, doc, win, storage, now } = {}) {
  const d = doc || (typeof document !== 'undefined' ? document : null);
  const w = win || (typeof window !== 'undefined' ? window : null);
  if (!d || !w || !engine || !ui) return null;

  const styleEl = d.createElement('style');
  styleEl.id = 'yaac-score-style';
  styleEl.textContent = SCORE_CSS;
  d.head.appendChild(styleEl);

  const root = d.createElement('div');
  root.id = 'yaac-score-root';

  const dock = d.createElement('div');
  dock.id = 'yaac-score-dock';
  dock.className = 'yaac-score-dock';
  dock.setAttribute('aria-label', 'SCORE+ Live Stats Dashboard');

  const header = d.createElement('div');
  header.className = 'yaac-score-header';
  const title = d.createElement('span');
  title.textContent = 'SCORE+';
  const hdrRight = d.createElement('div');
  hdrRight.className = 'yaac-score-hdr-right';
  const led = d.createElement('span');
  led.className = 'yaac-score-led';
  const toggleBtn = d.createElement('button');
  toggleBtn.type = 'button';
  toggleBtn.id = 'yaac-score-toggle';
  toggleBtn.className = 'yaac-score-toggle';
  toggleBtn.title = 'Expand or collapse Live Stats Dashboard';
  hdrRight.append(led, toggleBtn);
  header.append(title, hdrRight);

  const readout = d.createElement('div');
  readout.id = 'yaac-score-value';
  readout.className = 'yaac-score-readout';
  readout.setAttribute('aria-live', 'off');

  const caption = d.createElement('div');
  caption.className = 'yaac-score-caption';

  const miniBar = d.createElement('div');
  miniBar.className = 'yaac-score-mini';
  const miniAcc = d.createElement('span');
  const miniWave = d.createElement('span');
  miniBar.append(miniAcc, miniWave);

  const statsEl = d.createElement('div');
  statsEl.id = 'yaac-score-stats';
  statsEl.className = 'yaac-score-stats';

  const makeEl = (tag, className, text = '') => {
    const el = d.createElement(tag);
    if (className) el.className = className;
    if (text) el.textContent = text;
    return el;
  };

  const makeCell = (keyLabel, subText = '') => {
    const cell = makeEl('div', 'yaac-score-cell');
    const k = makeEl('span', 'yaac-score-cell-k', keyLabel);
    const v = makeEl('span', 'yaac-score-cell-v', '0');
    cell.append(k, v);
    if (subText) {
      const sub = makeEl('span', 'yaac-score-cell-sub', subText);
      cell.append(sub);
      return { cell, val: v, sub };
    }
    return { cell, val: v };
  };

  const makeRow = (keyLabel, valText = '0') => {
    const row = makeEl('div', 'yaac-score-row');
    const k = makeEl('span', 'yaac-score-row-k', keyLabel);
    const v = makeEl('span', 'yaac-score-row-v', valText);
    row.append(k, v);
    return { row, val: v };
  };

  // Group 1: Best Score, Earned Rates (Pts/m & Rocks/s), Wave & Run Telemetry
  const runGroup = makeEl('div', 'yaac-score-group yaac-score-group-run');
  const runHdr = makeEl('div', 'yaac-score-group-hdr');
  const runTitle = makeEl('span', '', 'RUN TELEMETRY');
  const runTimeVal = makeEl('span', '', '00:00');
  runHdr.append(runTitle, runTimeVal);
  const bestRow = makeRow('Best', '0');
  const fpsRow = makeRow('FPS', '--');
  const paceRow = makeRow('Pts/m', '0/m');
  const rocksRateRow = makeRow('Rocks/s', '0.0/s');
  const waveRow = makeRow('Wave / Clr', '0 / 0');
  const shipHyperRow = makeRow('Lost / Hyp', '0 / 0');
  const peakRocksRow = makeRow('Peak Rocks', '0');
  const rocksLeftRow = makeRow('Rocks Left', '0 / 0');
  rocksLeftRow.row.title = 'On-screen rocks / total rock kills remaining in wave (64=10, 48=5, 32=3, 24=1)';
  const modsWrap = makeEl('div', 'yaac-score-mods');
  runGroup.append(
    runHdr,
    bestRow.row,
    fpsRow.row,
    paceRow.row,
    rocksRateRow.row,
    waveRow.row,
    shipHyperRow.row,
    peakRocksRow.row,
    rocksLeftRow.row,
    modsWrap,
  );

  // Group 2: Rocks Destroyed + Live Rocks Left by Size (64 / 48 / 32 / 24)
  const rocksGroup = makeEl('div', 'yaac-score-group yaac-score-group-rocks');
  const rocksHdr = makeEl('div', 'yaac-score-group-hdr');
  const rocksTitle = makeEl('span', '', 'ROCKS');
  const rocksTotalVal = makeEl('span', '', '0');
  rocksHdr.append(rocksTitle, rocksTotalVal);
  const rocksGrid = makeEl('div', 'yaac-score-rocks-grid');
  const r64 = makeCell('64', 'Left: 0');
  const r48 = makeCell('48', 'Left: 0');
  const r32 = makeCell('32', 'Left: 0');
  const r24 = makeCell('24', 'Left: 0');
  rocksGrid.append(r64.cell, r48.cell, r32.cell, r24.cell);
  rocksGroup.append(rocksHdr, rocksGrid);

  // Group 3: Badguys Destroyed (Wimpy / Miner / Hefty)
  const aliensGroup = makeEl('div', 'yaac-score-group yaac-score-group-aliens');
  const aliensHdr = makeEl('div', 'yaac-score-group-hdr');
  const aliensTitle = makeEl('span', '', 'BADGUYS');
  const aliensTotalVal = makeEl('span', '', '0');
  aliensHdr.append(aliensTitle, aliensTotalVal);
  const aliensGrid = makeEl('div', 'yaac-score-3grid');
  const aWimpy = makeCell('WIMPY');
  const aMiner = makeCell('MINER');
  const aHefty = makeCell('HEFTY');
  aliensGrid.append(aWimpy.cell, aMiner.cell, aHefty.cell);
  aliensGroup.append(aliensHdr, aliensGrid);

  // Group 4: Combat & Accuracy
  const combatGroup = makeEl('div', 'yaac-score-group yaac-score-group-combat');
  const combatHdr = makeEl('div', 'yaac-score-group-hdr');
  const combatTitle = makeEl('span', '', 'COMBAT');
  const markVal = makeEl('span', '', '0% ACC');
  combatHdr.append(combatTitle, markVal);
  const shotsRow = makeRow('Fired / Hits', '0 / 0');
  const killsRow = makeRow('Bullet / Ram', '0 / 0');
  combatGroup.append(combatHdr, shotsRow.row, killsRow.row);

  // Group 5: Bonuses Collected
  const bonusGroup = makeEl('div', 'yaac-score-group yaac-score-group-bonus');
  const bonusHdr = makeEl('div', 'yaac-score-group-hdr');
  const bonusTitle = makeEl('span', '', 'BONUSES');
  const bonusTotalVal = makeEl('span', '', '0');
  bonusHdr.append(bonusTitle, bonusTotalVal);
  const bonusGrid = makeEl('div', 'yaac-score-4grid');
  const bEng = makeCell('ENG');
  const bWpn = makeCell('WPN');
  const bShl = makeCell('SHL');
  const bShip = makeCell('+SHP');
  bonusGrid.append(bEng.cell, bWpn.cell, bShl.cell, bShip.cell);
  bonusGroup.append(bonusHdr, bonusGrid);

  // Group 6: Wave Select & Full-State Save/Load
  const saveGroup = makeEl('div', 'yaac-score-group yaac-score-group-saves');
  const saveHdr = makeEl('div', 'yaac-score-group-hdr');
  const saveTitle = makeEl('span', '', 'WAVE & SAVES');
  const saveMsg = makeEl('span', 'yaac-score-save-msg', '');
  saveHdr.append(saveTitle, saveMsg);

  const waveStartRow = makeEl('div', 'yaac-score-wave-row');
  const waveLabel = makeEl('span', 'yaac-score-row-k', 'Start Wave');
  const waveInput = makeEl('input', 'yaac-score-input');
  waveInput.type = 'number';
  waveInput.min = '1';
  waveInput.step = '1';
  waveInput.value = '1';
  waveInput.setAttribute('aria-label', 'Start at Wave');
  const waveGoBtn = makeEl('button', 'yaac-score-btn yaac-score-go-btn', 'Start');
  waveGoBtn.type = 'button';
  waveStartRow.append(waveLabel, waveInput, waveGoBtn);

  const slotsGrid = makeEl('div', 'yaac-score-3grid');
  const slotViews = [];
  for (let i = 0; i < SAVE_SLOT_COUNT; i++) {
    const slotEl = makeEl('div', 'yaac-score-slot');
    const slotHdr = makeEl('div', 'yaac-score-slot-hdr', `SLOT ${i + 1}`);
    const slotMeta = makeEl('div', 'yaac-score-slot-meta', 'Empty');
    const slotBtns = makeEl('div', 'yaac-score-slot-btns');
    const saveBtn = makeEl('button', 'yaac-score-btn yaac-score-slot-save', 'Save');
    saveBtn.type = 'button';
    const loadBtn = makeEl('button', 'yaac-score-btn yaac-score-slot-load', 'Load');
    loadBtn.type = 'button';
    loadBtn.disabled = true;
    slotBtns.append(saveBtn, loadBtn);
    slotEl.append(slotHdr, slotMeta, slotBtns);
    slotsGrid.appendChild(slotEl);
    slotViews.push({ slotEl, slotMeta, saveBtn, loadBtn });
  }

  const ioRow = makeEl('div', 'yaac-score-io-row');
  const exportBtn = makeEl('button', 'yaac-score-btn yaac-score-export-btn', 'Export');
  exportBtn.type = 'button';
  const importBtn = makeEl('button', 'yaac-score-btn yaac-score-import-btn', 'Import');
  importBtn.type = 'button';
  const importFileInput = makeEl('input');
  importFileInput.type = 'file';
  importFileInput.accept = '.json,application/json';
  importFileInput.style.display = 'none';
  ioRow.append(exportBtn, importBtn, importFileInput);

  saveGroup.append(saveHdr, waveStartRow, slotsGrid, ioRow);

  const gripEl = makeEl('div', 'yaac-win-grip');
  gripEl.title = 'Drag to resize SCORE+';
  const edgeR = makeEl('div', 'yaac-win-edge-r');
  edgeR.title = 'Drag to resize SCORE+ width';
  const edgeB = makeEl('div', 'yaac-win-edge-b');
  edgeB.title = 'Drag to resize SCORE+ height';

  statsEl.append(runGroup, rocksGroup, aliensGroup, combatGroup, bonusGroup, saveGroup);
  // Keep children[0..2] strictly [header, readout, caption] for compatibility.
  dock.append(header, readout, caption, miniBar, statsEl, gripEl, edgeR, edgeB);
  root.appendChild(dock);
  d.body.appendChild(root);

  const wm = acquireWindowManager({ ui, doc: d, win: w });

  const isTouchMode = () =>
    d.body.classList.contains('yaac-touch-portrait') ||
    d.body.classList.contains('yaac-touch-landscape');

  let userCollapsedOverride = null;
  const isCollapsed = () => {
    if (userCollapsedOverride !== null) return userCollapsedOverride;
    return isTouchMode();
  };

  const syncOrientationClasses = (widthPx, forceLandscape = null) => {
    const collapsed = isCollapsed();
    const wNum = Number(widthPx) || 0;
    const isLand = !collapsed && (forceLandscape !== null ? forceLandscape : wNum >= 300);
    dock.classList.toggle('landscape', isLand);
    dock.classList.toggle('compact-saves', isLand && wNum > 0 && wNum < 450);
    dock.classList.toggle('narrow-cols', isLand && wNum > 0 && wNum < 410);
  };

  const syncCollapseUi = () => {
    const collapsed = isCollapsed();
    dock.classList.toggle('collapsed', collapsed);
    if (collapsed) {
      dock.classList.toggle('landscape', false);
      dock.classList.toggle('compact-saves', false);
      dock.classList.toggle('narrow-cols', false);
      dock.style.width = '';
      dock.style.height = '';
    } else {
      const wmState = wm?.getWindowState('score');
      if (wmState?.userResized && wmState.userW) {
        dock.style.width = `${wmState.userW}px`;
        if (wmState.userH) dock.style.height = `${wmState.userH}px`;
        syncOrientationClasses(wmState.userW);
      }
    }
    toggleBtn.textContent = collapsed ? '+' : '−';
    toggleBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    toggleBtn.setAttribute('aria-label', collapsed ? 'Expand Live Stats Dashboard' : 'Collapse Live Stats Dashboard');
  };

  const setText = (el, next) => {
    const str = String(next);
    if (el.textContent !== str) el.textContent = str;
  };
  let lastModsKey = null;
  let lastSlotsKey = null;
  let saveStatusTimer = null;
  let saveStatusWave = null;

  const setSaveStatus = (msg, isError = false, autoClearMs = 3500) => {
    if (saveStatusTimer) {
      clearTimeout(saveStatusTimer);
      saveStatusTimer = null;
    }
    setText(saveMsg, msg || '');
    saveMsg.classList.toggle('err', Boolean(isError));
    saveStatusWave = msg ? (Number(engine.wave) || 1) : null;
    if (msg && autoClearMs > 0) {
      saveStatusTimer = setTimeout(() => {
        saveStatusTimer = null;
        saveStatusWave = null;
        setText(saveMsg, '');
        saveMsg.classList.toggle('err', false);
      }, autoClearMs);
    }
  };

  const setCellCount = (cellObj, val) => {
    const str = formatCount(val);
    setText(cellObj.val, str);
    cellObj.val.classList.toggle('dense', str.length >= 9);
    return str.length;
  };

  const renderStats = (scoreVal, overCap, stats) => {
    const formatted = formatUnboundedScore(scoreVal);
    setText(readout, formatted);
    const nextFont = pickScoreFontSize(formatted);
    if (readout.style.fontSize !== nextFont) readout.style.fontSize = nextFont;
    dock.title = `Unbounded Score: ${formatted} (stock HUD caps at 9,999,999)`;
    dock.classList.toggle('uncapped', Boolean(overCap));
    setText(caption, overCap ? 'OVER 9.99M!' : 'UNBOUNDED');

    if (!stats) return;
    if (saveStatusWave !== null && stats.wave !== saveStatusWave) {
      setSaveStatus('', false, 0);
    }
    setText(miniAcc, `ACC ${stats.combat.marksmanship}%`);
    setText(miniWave, `W${formatCount(stats.wave)}`);
    if (stats.compact || isCollapsed()) return;

    setText(runTimeVal, stats.runTime);
    setText(bestRow.val, formatUnboundedScore(stats.bestScore));
    setText(fpsRow.val, formatFps(stats.fps));
    setText(paceRow.val, `${formatUnboundedScore(stats.pacePtsPerMin)}/m`);
    setText(rocksRateRow.val, `${formatRatePerSec(stats.rocksPerSec)}/s`);
    setText(waveRow.val, `${formatCount(stats.wave)} / ${formatCount(stats.wavesCleared)}`);
    setText(shipHyperRow.val, `${formatCount(stats.shipsLost)} / ${formatCount(stats.hyperspaceJumps)}`);
    setText(peakRocksRow.val, formatCount(stats.peakRocks));
    const rl = stats.rocksLeft || { live: 0, total: 0, bySize: { 64: 0, 48: 0, 32: 0, 24: 0 } };
    const bySz = rl.bySize || { 64: 0, 48: 0, 32: 0, 24: 0 };
    const rlText = rl.gpuMode
      ? (rl.reservoirActive ? `${formatCount(rl.live)} (GPU · ${formatCount(rl.materializedLive)} active)` : `${formatCount(rl.live)} (GPU)`)
      : (rl.reservoirActive ? `${formatCount(rl.live)} / ${formatCount(rl.total)} (${formatCount(rl.materializedLive)} active)` : `${formatCount(rl.live)} / ${formatCount(rl.total)}`);
    setText(rocksLeftRow.val, rlText);

    const startOffset = Math.max(1, Math.trunc(Number(stats.startWaveOffset) || 1));
    const modsKey = `${startOffset}|${stats.modifiers.length > 0 ? stats.modifiers.join('|') : 'STANDARD'}`;
    if (modsKey !== lastModsKey) {
      lastModsKey = modsKey;
      modsWrap.textContent = '';
      if (stats.modifiers.length === 0 && startOffset <= 1) {
        modsWrap.appendChild(makeEl('span', 'yaac-score-mod-badge none', 'STANDARD'));
      } else {
        for (const m of stats.modifiers) {
          modsWrap.appendChild(makeEl('span', 'yaac-score-mod-badge', m));
        }
        if (startOffset > 1) {
          modsWrap.appendChild(makeEl('span', 'yaac-score-mod-badge start', `STARTED W${formatCount(startOffset)}`));
        }
      }
    }

    const slotsList = Array.isArray(stats.saveSlots) ? stats.saveSlots : [];
    const slotsKey = `${stats.canSave ? 1 : 0}|${slotsList.map((s) => (s ? `${s.wave}:${s.score}:${s.savedAt || ''}` : '_')).join(',')}`;
    if (slotsKey !== lastSlotsKey) {
      lastSlotsKey = slotsKey;
      let anySlot = false;
      for (let i = 0; i < slotViews.length; i++) {
        const view = slotViews[i];
        const s = slotsList[i] || null;
        view.saveBtn.disabled = !stats.canSave;
        view.loadBtn.disabled = !s;
        if (s) {
          anySlot = true;
          const metaText = `W${s.wave}·${formatCompactScore(s.score)}`;
          setText(view.slotMeta, metaText);
          const tsLabel = s.savedAt ? ` (${s.savedAt})` : '';
          view.slotEl.title = `Slot ${i + 1}: Wave ${formatCount(s.wave)}, Score ${formatUnboundedScore(s.score)}${tsLabel}`;
        } else {
          setText(view.slotMeta, 'Empty');
          view.slotEl.title = `Slot ${i + 1}: Empty`;
        }
      }
      exportBtn.disabled = !stats.canSave && !anySlot;
    }

    setText(rocksTotalVal, formatCount(stats.rocks.total));
    setCellCount(r64, stats.rocks[64]);
    setCellCount(r48, stats.rocks[48]);
    setCellCount(r32, stats.rocks[32]);
    setCellCount(r24, stats.rocks[24]);
    setText(r64.sub, `Left: ${formatCount(bySz[64])}`);
    setText(r48.sub, `Left: ${formatCount(bySz[48])}`);
    setText(r32.sub, `Left: ${formatCount(bySz[32])}`);
    setText(r24.sub, `Left: ${formatCount(bySz[24])}`);

    setText(aliensTotalVal, formatCount(stats.aliens.total));
    const maxAlienLen = Math.max(
      setCellCount(aWimpy, stats.aliens.wimpy),
      setCellCount(aMiner, stats.aliens.miner),
      setCellCount(aHefty, stats.aliens.hefty),
    );
    aWimpy.val.classList.toggle('dense', maxAlienLen >= 6);
    aMiner.val.classList.toggle('dense', maxAlienLen >= 6);
    aHefty.val.classList.toggle('dense', maxAlienLen >= 6);

    setText(markVal, `${stats.combat.marksmanship}% ACC`);
    setText(shotsRow.val, `${formatCount(stats.combat.bulletsFired)} / ${formatCount(stats.combat.bulletsHit)}`);
    setText(killsRow.val, `${formatCount(stats.combat.bulletKills)} / ${formatCount(stats.combat.shieldRamKills)}`);

    setText(bonusTotalVal, formatCount(stats.bonuses.total));
    const maxBonusLen = Math.max(
      setCellCount(bEng, stats.bonuses.engine),
      setCellCount(bWpn, stats.bonuses.weapon),
      setCellCount(bShl, stats.bonuses.shield),
      setCellCount(bShip, stats.bonuses.extraShip),
    );
    bonusGrid.classList.toggle('dense-2x2', maxBonusLen >= 5);
  };

  const ctrl = createUnboundedScoreController({
    engine,
    ui,
    storage,
    win: w,
    now,
    shouldBuildDetailedStats: () => !isCollapsed(),
    onChange: renderStats,
  });
  syncCollapseUi();
  renderStats(ctrl.getScore(), ctrl.isOverCap(), isCollapsed() ? ctrl.getCompactStats() : ctrl.getStats());

  let positioning = false;
  const layoutScoreDock = (plan, ctx) => {
    if (positioning || !ui.windowEl) return;
    positioning = true;
    try {
      syncCollapseUi();
      const vw = ctx?.vw || w.innerWidth || 1024;
      const vh = ctx?.vh || w.innerHeight || 768;
      const isPortraitTouch = Boolean(d.body?.classList?.contains('yaac-touch-portrait'));
      const isLandscapeTouch = Boolean(d.body?.classList?.contains('yaac-touch-landscape'));
      const isTouch = isPortraitTouch || isLandscapeTouch;
      const collapsed = isCollapsed();
      const wmState = wm?.getWindowState('score');

      const winRect = ui.windowEl.getBoundingClientRect();
      const easyEl = typeof d.getElementById === 'function' ? d.getElementById('yaac-easy-dock') : null;
      const easyRect = easyEl ? easyEl.getBoundingClientRect() : null;
      const touchBarEl = typeof d.querySelector === 'function' ? d.querySelector('.yaac-touch-bar') : null;
      const touchBarRect = touchBarEl ? touchBarEl.getBoundingClientRect() : null;

      if (!isTouch && !collapsed && plan?.score && !wmState?.userResized && !ui.maximized) {
        if (plan.score.orientation === 'landscape') {
          dock.style.width = `${plan.score.width}px`;
          dock.style.height = '';
          syncOrientationClasses(plan.score.width, true);
        } else {
          dock.style.width = '';
          dock.style.height = '';
          syncOrientationClasses(plan.score.width, false);
        }
      } else if (!collapsed && wmState?.userResized && wmState.userW) {
        dock.style.width = `${wmState.userW}px`;
        if (wmState.userH) dock.style.height = `${wmState.userH}px`;
        syncOrientationClasses(wmState.userW);
      } else if (!collapsed && isLandscapeTouch) {
        const landTouchW = Math.min(520, Math.max(320, vw - 16));
        dock.style.width = `${landTouchW}px`;
        dock.style.height = '';
        syncOrientationClasses(landTouchW, true);
      } else if (!collapsed && isPortraitTouch) {
        dock.style.width = '';
        dock.style.height = '';
        syncOrientationClasses(0, false);
      } else if (!collapsed) {
        dock.style.width = '';
        dock.style.height = '';
        syncOrientationClasses(0, false);
      }

      if (!collapsed && isPortraitTouch && !wmState?.userResized) {
        const minTop = Math.round(winRect.bottom + 6);
        const maxBottom = touchBarRect ? Math.round(touchBarRect.top - 6) : vh - 8;
        const avail = Math.max(180, maxBottom - minTop);
        const hdrH = header.getBoundingClientRect().height || 18;
        const rdtH = readout.getBoundingClientRect().height || 23;
        const capH = caption.getBoundingClientRect().height || 10;
        const chromeH = Math.ceil(hdrH + rdtH + capH + 32);
        let maxStatsH = Math.max(96, avail - chromeH);
        statsEl.style.maxHeight = `${maxStatsH}px`;
        const measuredH = Math.round(dock.getBoundingClientRect().height);
        if (measuredH > avail) {
          maxStatsH = Math.max(80, maxStatsH - (measuredH - avail) - 2);
          statsEl.style.maxHeight = `${maxStatsH}px`;
        }
      } else if (!collapsed && isLandscapeTouch && !wmState?.userResized) {
        statsEl.style.maxHeight = `${Math.max(96, vh - 86)}px`;
      } else {
        statsEl.style.maxHeight = '';
      }

      const scoreRect = dock.getBoundingClientRect();
      const scoreW = Math.round(scoreRect.width) || (collapsed ? 104 : 212);
      const scoreH = Math.round(scoreRect.height) || (collapsed ? 74 : 420);

      if (wmState?.userMoved) {
        const clamped = clampWindowRect(wmState.left, wmState.top, scoreW, scoreH, vw, vh, 4);
        wmState.left = clamped.left;
        wmState.top = clamped.top;
        dock.style.left = `${clamped.left}px`;
        dock.style.top = `${clamped.top}px`;
        return;
      }

      let left;
      let top;

      if (isPortraitTouch) {
        const minTop = Math.round(winRect.bottom + 6);
        if (!collapsed) {
          left = Math.round((vw - scoreW) / 2);
          const maxBottom = touchBarRect ? Math.round(touchBarRect.top - 6) : vh - 8;
          if (minTop + scoreH <= maxBottom) {
            top = minTop;
          } else {
            top = Math.round(Math.max(4, Math.min(maxBottom - scoreH, (vh - scoreH) / 2)));
          }
        } else if (easyRect) {
          const roomAboveEasy = Math.round(easyRect.top) - minTop;
          if (roomAboveEasy >= scoreH + 8) {
            left = Math.round(easyRect.left + (easyRect.width - scoreW) / 2);
            top = Math.round(easyRect.top - scoreH - 8);
          } else {
            top = Math.round(easyRect.top);
            left = easyRect.left - scoreW - 12 >= 6
              ? Math.round(easyRect.left - scoreW - 12)
              : Math.round(easyRect.right + 8);
          }
        } else {
          left = Math.round((vw - scoreW) / 2);
          top = minTop;
        }
      } else if (isLandscapeTouch) {
        if (!collapsed) {
          left = Math.round((vw - scoreW) / 2);
          top = Math.round(Math.max(8, (vh - scoreH) / 2));
        } else if (easyRect) {
          if (easyRect.top - 8 >= scoreH + 8) {
            left = Math.round(easyRect.left + (easyRect.width - scoreW) / 2);
            top = Math.round(easyRect.top - scoreH - 8);
          } else {
            left = Math.max(Math.round(winRect.right + 6), Math.round(easyRect.left - scoreW - 8));
            top = Math.round(easyRect.top);
          }
        } else {
          left = Math.round(vw - scoreW - 8);
          top = 8;
        }
      } else if (plan?.score && !ui.maximized) {
        left = plan.score.left;
        top = plan.score.top;
      } else if (ui.maximized) {
        left = 8;
        top = Math.round(Math.max(8, vh - scoreH - 8));
      } else {
        if (winRect.left >= scoreW + 14) {
          left = Math.round(winRect.left - scoreW - 14);
          top = Math.round(Math.max(8, Math.min(vh - scoreH - 8, winRect.top)));
        } else if (easyRect && easyRect.top - scoreH - 10 >= 8) {
          left = Math.round(easyRect.left + (easyRect.width - scoreW) / 2);
          top = Math.round(easyRect.top - scoreH - 10);
        } else if (vw - winRect.right >= scoreW + 14) {
          left = Math.round(winRect.right + 14);
          top = Math.round(Math.max(8, winRect.top));
        } else {
          left = Math.round(vw - scoreW - 10);
          top = 10;
        }
      }

      const clamped = clampWindowRect(left, top, scoreW, scoreH, vw, vh, 4);
      dock.style.left = `${clamped.left}px`;
      dock.style.top = `${clamped.top}px`;
    } finally {
      positioning = false;
    }
  };

  let scoreDrag = null;
  if (wm) {
    wm.registerWindow('score', {
      el: dock,
      zEl: root,
      isCollapsed,
      onLayout: layoutScoreDock,
    });
    scoreDrag = wm.setupWindowInteractions({
      id: 'score',
      el: dock,
      handleEl: header,
      ignoreSelector: 'button, .yaac-score-toggle',
      onDoubleClick() {
        userCollapsedOverride = null;
        dock.style.width = '';
        dock.style.height = '';
        syncCollapseUi();
        if (!isCollapsed()) {
          renderStats(ctrl.getScore(), ctrl.isOverCap(), ctrl.getStats());
        }
      },
    });
    const onScoreResize = ({ width, height, axis }) => {
      if (isCollapsed()) return;
      if (axis !== 'y') {
        dock.style.width = `${width}px`;
        syncOrientationClasses(width);
      }
      if (axis !== 'x') {
        dock.style.height = `${height}px`;
      } else if (dock.style.height) {
        dock.style.height = '';
      }
      const st = wm.getWindowState('score');
      if (st) {
        const r = dock.getBoundingClientRect();
        st.userW = Math.round(r.width) || width;
        st.userH = axis === 'x' ? 0 : (Math.round(r.height) || height);
      }
    };
    wm.attachResizeHandle({
      id: 'score',
      el: dock,
      gripEl,
      axis: 'both',
      minWidth: 184,
      minHeight: 164,
      onResize: onScoreResize,
    });
    wm.attachResizeHandle({
      id: 'score',
      el: dock,
      gripEl: edgeR,
      axis: 'x',
      minWidth: 184,
      minHeight: 164,
      onResize: onScoreResize,
    });
    wm.attachResizeHandle({
      id: 'score',
      el: dock,
      gripEl: edgeB,
      axis: 'y',
      minWidth: 184,
      minHeight: 164,
      onResize: onScoreResize,
    });
  }

  const positionDock = () => {
    if (wm) wm.relayout();
    else layoutScoreDock(null, {});
  };

  const onToggleClick = (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
    userCollapsedOverride = !isCollapsed();
    syncCollapseUi();
    if (!isCollapsed()) {
      renderStats(ctrl.getScore(), ctrl.isOverCap(), ctrl.getStats());
    }
    positionDock();
    if (typeof toggleBtn.blur === 'function') toggleBtn.blur();
  };
  const onHeaderClick = (e) => {
    if (scoreDrag?.isJustDragged?.()) return;
    if (e && e.target === toggleBtn) return;
    if (!isCollapsed()) return;
    onToggleClick(e);
  };
  const onWaveGo = (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    const targetWave = intRange(waveInput.value, 1, Number.MAX_SAFE_INTEGER, 1);
    waveInput.value = String(targetWave);
    ctrl.startAtWave(targetWave);
    setSaveStatus(`Started W${formatCount(targetWave)}`);
    if (typeof waveInput.blur === 'function') waveInput.blur();
    if (typeof waveGoBtn.blur === 'function') waveGoBtn.blur();
  };
  const onWaveInputKey = (e) => {
    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
    if (e && e.key === 'Enter') {
      onWaveGo(e);
    }
  };
  const onDockKeyStop = (e) => {
    if (e && e.target === waveInput && typeof e.stopPropagation === 'function') {
      e.stopPropagation();
    }
  };
  const onSlotSaveHandlers = slotViews.map((v, idx) => async () => {
    let prep = null;
    if (engine?._gpuEasyBridge?.prepareRocksForSave) {
      prep = await engine._gpuEasyBridge.prepareRocksForSave();
      if (!prep.ok) {
        setSaveStatus(prep.error || 'GPU readback failed', true);
        if (typeof v.saveBtn.blur === 'function') v.saveBtn.blur();
        return;
      }
    } else if (engine?._gpuEasyBridge?.flushSync) {
      await engine._gpuEasyBridge.flushSync();
    }
    try {
      const res = ctrl.saveSlot(idx);
      setSaveStatus(res.ok ? `Saved S${idx + 1}` : res.error, !res.ok);
    } finally {
      engine?._gpuEasyBridge?.finishSaveAfterReadback?.(prep);
    }
    if (typeof v.saveBtn.blur === 'function') v.saveBtn.blur();
  });
  const onSlotLoadHandlers = slotViews.map((v, idx) => () => {
    const res = ctrl.loadSlot(idx);
    setSaveStatus(res.ok ? `Loaded S${idx + 1}` : res.error, !res.ok);
    if (typeof v.loadBtn.blur === 'function') v.loadBtn.blur();
  });
  const onExportClick = async () => {
    let prep = null;
    if (engine?._gpuEasyBridge?.prepareRocksForSave) {
      prep = await engine._gpuEasyBridge.prepareRocksForSave();
      if (!prep.ok) {
        setSaveStatus(prep.error || 'GPU readback failed', true);
        if (typeof exportBtn.blur === 'function') exportBtn.blur();
        return;
      }
    } else if (engine?._gpuEasyBridge?.flushSync) {
      await engine._gpuEasyBridge.flushSync();
    }
    let json = null;
    try {
      json = ctrl.exportSaveJson();
    } finally {
      engine?._gpuEasyBridge?.finishSaveAfterReadback?.(prep);
    }
    if (!json) {
      setSaveStatus('Nothing to export', true);
      return;
    }
    let exportedWave = ctrl.getStats().wave || 1;
    try {
      const parsed = JSON.parse(json);
      if (parsed?.engineState?.wave) exportedWave = parsed.engineState.wave;
    } catch (_) {
      // Fallback to live wave.
    }
    if (typeof w.Blob === 'function' && w.URL && typeof w.URL.createObjectURL === 'function') {
      const blob = new w.Blob([json], { type: 'application/json' });
      const url = w.URL.createObjectURL(blob);
      const a = makeEl('a');
      a.href = url;
      a.download = `yaac-save-w${exportedWave}.json`;
      d.body.appendChild(a);
      if (typeof a.click === 'function') a.click();
      a.remove();
      setTimeout(() => w.URL.revokeObjectURL(url), 1000);
    }
    setSaveStatus('Exported JSON');
    if (typeof exportBtn.blur === 'function') exportBtn.blur();
  };
  const onImportClick = () => {
    importFileInput.value = '';
    if (typeof importFileInput.click === 'function') importFileInput.click();
    if (typeof importBtn.blur === 'function') importBtn.blur();
  };
  const onImportFileChange = async () => {
    const file = importFileInput.files && importFileInput.files[0];
    if (!file) return;
    try {
      const text = typeof file.text === 'function' ? await file.text() : '';
      const res = ctrl.importSaveJson(text, 0);
      setSaveStatus(res.ok ? `Imported -> S1` : res.error, !res.ok);
    } catch {
      setSaveStatus('Invalid save JSON', true);
    } finally {
      importFileInput.value = '';
    }
  };

  if (typeof toggleBtn.addEventListener === 'function') {
    toggleBtn.addEventListener('click', onToggleClick);
  }
  if (typeof header.addEventListener === 'function') {
    header.addEventListener('click', onHeaderClick);
  }
  if (typeof waveGoBtn.addEventListener === 'function') {
    waveGoBtn.addEventListener('click', onWaveGo);
  }
  if (typeof waveInput.addEventListener === 'function') {
    waveInput.addEventListener('keydown', onWaveInputKey);
    waveInput.addEventListener('keyup', onDockKeyStop);
  }
  for (let i = 0; i < slotViews.length; i++) {
    if (typeof slotViews[i].saveBtn.addEventListener === 'function') {
      slotViews[i].saveBtn.addEventListener('click', onSlotSaveHandlers[i]);
    }
    if (typeof slotViews[i].loadBtn.addEventListener === 'function') {
      slotViews[i].loadBtn.addEventListener('click', onSlotLoadHandlers[i]);
    }
  }
  if (typeof exportBtn.addEventListener === 'function') {
    exportBtn.addEventListener('click', onExportClick);
  }
  if (typeof importBtn.addEventListener === 'function') {
    importBtn.addEventListener('click', onImportClick);
  }
  if (typeof importFileInput.addEventListener === 'function') {
    importFileInput.addEventListener('change', onImportFileChange);
  }

  positionDock();

  return {
    id: 'unbounded-score',
    root,
    dock,
    header,
    grip: gripEl,
    edgeR,
    edgeB,
    readout,
    toggleBtn,
    statsEl,
    controller: ctrl,
    positionDock,
    isCollapsed,
    setCollapsed(next) {
      userCollapsedOverride = next === null ? null : Boolean(next);
      syncCollapseUi();
      positionDock();
    },
    destroy() {
      if (saveStatusTimer) {
        clearTimeout(saveStatusTimer);
        saveStatusTimer = null;
      }
      ctrl.destroy();
      if (typeof toggleBtn.removeEventListener === 'function') {
        toggleBtn.removeEventListener('click', onToggleClick);
      }
      if (typeof header.removeEventListener === 'function') {
        header.removeEventListener('click', onHeaderClick);
      }
      if (typeof waveGoBtn.removeEventListener === 'function') {
        waveGoBtn.removeEventListener('click', onWaveGo);
      }
      if (typeof waveInput.removeEventListener === 'function') {
        waveInput.removeEventListener('keydown', onWaveInputKey);
        waveInput.removeEventListener('keyup', onDockKeyStop);
      }
      for (let i = 0; i < slotViews.length; i++) {
        if (typeof slotViews[i].saveBtn.removeEventListener === 'function') {
          slotViews[i].saveBtn.removeEventListener('click', onSlotSaveHandlers[i]);
        }
        if (typeof slotViews[i].loadBtn.removeEventListener === 'function') {
          slotViews[i].loadBtn.removeEventListener('click', onSlotLoadHandlers[i]);
        }
      }
      if (typeof exportBtn.removeEventListener === 'function') {
        exportBtn.removeEventListener('click', onExportClick);
      }
      if (typeof importBtn.removeEventListener === 'function') {
        importBtn.removeEventListener('click', onImportClick);
      }
      if (typeof importFileInput.removeEventListener === 'function') {
        importFileInput.removeEventListener('change', onImportFileChange);
      }
      if (wm) {
        wm.unregisterWindow('score');
        wm.release();
      }
      root.remove();
      styleEl.remove();
    },
  };
}

