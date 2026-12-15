/*
 * Shared canonical analytical ballistics and bounded-velocity temporal spatial
 * bucketing primitives consumed by BOTH the CPU/WASM engine (src/) and the
 * WebGPU compute/render engine (mods/gpu-easy*.js).
 *
 * Pure ES module with zero DOM/WebGPU global dependencies.
 */

import {
  DIR_COUNT,
  ROCK_TIERS,
  VIRTUAL_HEIGHT,
  VIRTUAL_WIDTH,
  wrapDir,
} from './constants.js';
import { ROCK_PACK_BIAS, packRockMeta, rockRadius, unpackRockSize } from './rocks.js';
import { DOUBLE_BUFFER_EPOCH_THRESHOLD, isWasmSimdEnabled } from './wasm_simd.js';
import {
  TILE32_CELLS,
  TILE32_COLS,
  TILE32_HITS_CAP,
  TILE32_MASK_WORDS,
  TILE32_ROWS,
  TILE32_SLABS,
  TILE32_SLAB_CELLS,
} from './wasm_tile32.js';

export {
  TILE32_CELLS,
  TILE32_COLS,
  TILE32_HITS_CAP,
  TILE32_MASK_WORDS,
  TILE32_ROWS,
  TILE32_SLABS,
  TILE32_SLAB_CELLS,
};

export function shouldCompactRocks(deadCount, length, smallWaveLimit = 4096, minDead = 2048) {
  if (deadCount <= 0) return false;
  if (length < smallWaveLimit || deadCount >= length) return true;
  const deadThresh = length >= 100000 ? (length >>> 3) : Math.max(minDead, length >>> 4);
  return deadCount >= deadThresh;
}

export function computeWaveMaxHalf(pool) {
  const maxSz = pool?.maxSize || 0;
  return maxSz <= 0 ? 32 : (maxSz <= 24 ? 12 : (maxSz <= 32 ? 16 : (maxSz <= 48 ? 24 : 32)));
}

export function buildSpriteRowMasks(sprite) {
  const w = sprite.width;
  const h = sprite.height;
  const wordsPerRow = w <= 32 ? 1 : 2;
  const rowMasks = new Uint32Array(h * wordsPerRow);
  const px = sprite.pixels;
  const rgba = sprite.rgba;
  for (let row = 0; row < h; row++) {
    let w0 = 0;
    let w1 = 0;
    if (px) {
      const base = row * w;
      for (let col = 0; col < w; col++) {
        if (px[base + col] !== 0) {
          if (col < 32) w0 |= 1 << col;
          else if (col < 64) w1 |= 1 << (col - 32);
        }
      }
    } else if (rgba) {
      const base = row * w * 4;
      for (let col = 0; col < w; col++) {
        if (rgba[base + col * 4 + 3] > 0) {
          if (col < 32) w0 |= 1 << col;
          else if (col < 64) w1 |= 1 << (col - 32);
        }
      }
    }
    if (wordsPerRow === 1) {
      rowMasks[row] = w0 >>> 0;
    } else {
      rowMasks[row * 2] = w0 >>> 0;
      rowMasks[row * 2 + 1] = w1 >>> 0;
    }
  }
  return { wordsPerRow, rowMasks };
}

export const TEMPORAL_GRID_COLS = 16;
export const TEMPORAL_GRID_ROWS = 13;
export const TEMPORAL_CELL_SIZE = 32;
export const TEMPORAL_GRID_CELLS = TEMPORAL_GRID_COLS * TEMPORAL_GRID_ROWS; // 208
export const TEMPORAL_MASK_WORDS = 7; // 7 * 32 = 224 >= 208 bits

// 4x4 sub-cells (8x8 px) nested cleanly inside each 32x32 coarse cell for CPU O(1) edge-cluster pruning
export const TEMPORAL_SUB_COLS = TEMPORAL_GRID_COLS * 4; // 64
export const TEMPORAL_SUB_ROWS = TEMPORAL_GRID_ROWS * 4; // 52
export const TEMPORAL_SUB_CELLS = TEMPORAL_SUB_COLS * TEMPORAL_SUB_ROWS; // 3328

export const TEMPORAL_EPOCH_NORMAL = 16; // v_max = 2.5 px/tick -> 40 px horizon
export const TEMPORAL_EPOCH_FAST = 8;    // v_max = 5.0 px/tick -> 40 px horizon
export const TEMPORAL_BUCKET_THRESHOLD = 4096;
export const TEMPORAL_WIDE_EPOCH_THRESHOLD = 100_000;
export const TEMPORAL_EPOCH_MAX_DISPLACEMENT = 200;

export const MAX_ROCK_SPEED_NORMAL = 2.5;
export const MAX_ROCK_SPEED_FAST = 5.0;
export const MAX_ROCK_RADIUS = 28; // size 64

// Exact 8-byte GPU rock fixed-point constants (POS_SCALE / VEL_SCALE = 4 exact integer).
export const ROCK_POS_SCALE = 128;
export const ROCK_INV_POS_SCALE = 1.0 / ROCK_POS_SCALE;
export const ROCK_VEL_SCALE = 32;
export const ROCK_VEL_INV_SCALE = 1.0 / ROCK_VEL_SCALE;
export const ROCK_VEL_BIAS = 1024;
export const ROCK_POS_VEL_RATIO = 4;
export const WRAP_QX = VIRTUAL_WIDTH * ROCK_POS_SCALE;   // 64000
export const WRAP_QY = VIRTUAL_HEIGHT * ROCK_POS_SCALE;  // 51200

export function computeEpochInterval(fastRocks, actualMaxSpeed = null) {
  if (Number.isFinite(actualMaxSpeed) && actualMaxSpeed >= 0) {
    const maxT = fastRocks ? 32 : 64;
    if (actualMaxSpeed === 0) return maxT;
    let t = Math.min(maxT, Math.floor(TEMPORAL_EPOCH_MAX_DISPLACEMENT / actualMaxSpeed));
    if (t * actualMaxSpeed > 220) t = Math.floor(220 / actualMaxSpeed);
    return Math.max(1, t);
  }
  return fastRocks ? TEMPORAL_EPOCH_FAST : TEMPORAL_EPOCH_NORMAL;
}

export function computeEpochRockMaxSpeed(fastRocks) {
  return fastRocks ? MAX_ROCK_SPEED_FAST : MAX_ROCK_SPEED_NORMAL;
}

export function wrapX(x) {
  return x - Math.floor(x / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
}

export function wrapY(y, size) {
  const top = y - size;
  return top - Math.floor(top / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT + size;
}

export function wrapCpuX(x) {
  return x - Math.floor((x + 0.5) / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
}

export function wrapCpuY(y, size) {
  return y - Math.floor((y - size + 0.5) / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT;
}

export function evalAnalyticalCpuPos(x0, y0, vx, vy, size, frame0, spin, dt) {
  if (dt === 0) {
    return {
      x: wrapCpuX(x0),
      y: wrapCpuY(y0, size),
      frame: frame0,
    };
  }
  return {
    x: wrapCpuX(x0 + vx * dt),
    y: wrapCpuY(y0 - vy * dt, size),
    frame: wrapDir(frame0 + spin * dt),
  };
}

export function evalAnalyticalPos(x0, y0, vx, vy, size, dt) {
  if (dt === 0) return { x: wrapX(x0), y: wrapY(y0, size) };
  return {
    x: wrapX(x0 + vx * dt),
    y: wrapY(y0 - vy * dt, size),
  };
}

export function backProjectOrigin(xNow, yNow, vx, vy, size, dt) {
  if (dt === 0) return { x0: wrapX(xNow), y0: wrapY(yNow, size) };
  return {
    x0: wrapX(xNow - vx * dt),
    y0: wrapY(yNow + vy * dt, size),
  };
}

export function quantizeRockX(x) {
  let qx = Math.round(wrapX(x) * ROCK_POS_SCALE);
  if (qx >= WRAP_QX) qx -= WRAP_QX;
  return qx & 0xFFFF;
}

export function quantizeRockY(y, size) {
  let qy = Math.round(wrapY(y, size) * ROCK_POS_SCALE);
  const maxQy = (VIRTUAL_HEIGHT + size) * ROCK_POS_SCALE;
  if (qy >= maxQy) qy -= WRAP_QY;
  return qy & 0xFFFF;
}

export function evalFixedPointPos(qx0, qy0, dvx, dvy, size, frame0, spin, dt) {
  const stepX = ROCK_POS_VEL_RATIO * dvx * dt;
  let qx = ((qx0 + stepX) % WRAP_QX) | 0;
  if (qx < 0) qx += WRAP_QX;

  const szFp = size * ROCK_POS_SCALE;
  const top0 = qy0 - szFp;
  const stepY = ROCK_POS_VEL_RATIO * dvy * dt;
  let top = ((top0 - stepY) % WRAP_QY) | 0;
  if (top < 0) top += WRAP_QY;
  const qy = (top + szFp) | 0;

  const frame = wrapDir(frame0 + spin * dt);
  return {
    qx,
    qy,
    x: qx * ROCK_INV_POS_SCALE,
    y: qy * ROCK_INV_POS_SCALE,
    frame,
  };
}

export function backProjectFixedPointOrigin(qxNow, qyNow, dvx, dvy, size, frameNow, spin, dt) {
  const stepX = ROCK_POS_VEL_RATIO * dvx * dt;
  let qx0 = ((qxNow - stepX) % WRAP_QX) | 0;
  if (qx0 < 0) qx0 += WRAP_QX;

  const szFp = size * ROCK_POS_SCALE;
  const topNow = qyNow - szFp;
  const stepY = ROCK_POS_VEL_RATIO * dvy * dt;
  let top0 = ((topNow + stepY) % WRAP_QY) | 0;
  if (top0 < 0) top0 += WRAP_QY;
  const qy0 = (top0 + szFp) | 0;

  const frame0 = wrapDir(frameNow - spin * dt);
  return { qx0, qy0, frame0 };
}

export function rockEpochCellFromCenter(cx, cy) {
  const gx = cx < 0 ? 0 : (cx >= 512 ? TEMPORAL_GRID_COLS - 1 : ((cx | 0) >> 5));
  const gy = cy < 0 ? 0 : (cy >= 416 ? TEMPORAL_GRID_ROWS - 1 : ((cy | 0) >> 5));
  return gy * TEMPORAL_GRID_COLS + gx;
}

function stampRect208(maskU32, xMin, xMax, yMin, yMax) {
  const gx0 = xMin < 0 ? 0 : (xMin >= 512 ? TEMPORAL_GRID_COLS - 1 : ((xMin | 0) >> 5));
  const gx1 = xMax < 0 ? 0 : (xMax >= 512 ? TEMPORAL_GRID_COLS - 1 : ((xMax | 0) >> 5));
  const gy0 = yMin < 0 ? 0 : (yMin >= 416 ? TEMPORAL_GRID_ROWS - 1 : ((yMin | 0) >> 5));
  const gy1 = yMax < 0 ? 0 : (yMax >= 416 ? TEMPORAL_GRID_ROWS - 1 : ((yMax | 0) >> 5));
  for (let gy = gy0; gy <= gy1; gy++) {
    const rowBase = gy * TEMPORAL_GRID_COLS;
    for (let gx = gx0; gx <= gx1; gx++) {
      const cell = rowBase + gx;
      maskU32[cell >>> 5] = (maskU32[cell >>> 5] | (1 << (cell & 31))) >>> 0;
    }
  }
}

/**
 * Stamps all 16x13 coarse 32x32 cells overlapping (cx, cy) +/- margin,
 * including periodic toroidal wrap images so epoch-bucketed rocks near
 * field boundaries are always covered.
 */
export function markCircleCells208(maskU32, cx, cy, margin, { toroidal = true, clampPad = 32 } = {}) {
  const xMin = cx - margin;
  const xMax = cx + margin;
  const yMin = cy - margin;
  const yMax = cy + margin;
  stampRect208(maskU32, xMin, xMax, yMin, yMax);
  if (!toroidal) return;

  // Rock center at epoch start satisfies cx0 in [11.5, 531.5), cy0 in [11.5, 431.5) and is
  // clamped into [0..511, 0..415] (up to 32px past field width/height on right/bottom edge).
  const needWrapLeft = xMin < clampPad;
  const needWrapRight = xMax >= VIRTUAL_WIDTH - clampPad;
  const needWrapTop = yMin < clampPad;
  const needWrapBottom = yMax >= VIRTUAL_HEIGHT - Math.max(clampPad, 64);

  if (needWrapLeft) stampRect208(maskU32, xMin + VIRTUAL_WIDTH, xMax + VIRTUAL_WIDTH, yMin, yMax);
  if (needWrapRight) stampRect208(maskU32, xMin - VIRTUAL_WIDTH, xMax - VIRTUAL_WIDTH, yMin, yMax);
  if (needWrapTop) stampRect208(maskU32, xMin, xMax, yMin + VIRTUAL_HEIGHT, yMax + VIRTUAL_HEIGHT);
  if (needWrapBottom) stampRect208(maskU32, xMin, xMax, yMin - VIRTUAL_HEIGHT, yMax - VIRTUAL_HEIGHT);

  if (needWrapLeft && needWrapTop) {
    stampRect208(maskU32, xMin + VIRTUAL_WIDTH, xMax + VIRTUAL_WIDTH, yMin + VIRTUAL_HEIGHT, yMax + VIRTUAL_HEIGHT);
  }
  if (needWrapLeft && needWrapBottom) {
    stampRect208(maskU32, xMin + VIRTUAL_WIDTH, xMax + VIRTUAL_WIDTH, yMin - VIRTUAL_HEIGHT, yMax - VIRTUAL_HEIGHT);
  }
  if (needWrapRight && needWrapTop) {
    stampRect208(maskU32, xMin - VIRTUAL_WIDTH, xMax - VIRTUAL_WIDTH, yMin + VIRTUAL_HEIGHT, yMax + VIRTUAL_HEIGHT);
  }
  if (needWrapRight && needWrapBottom) {
    stampRect208(maskU32, xMin - VIRTUAL_WIDTH, xMax - VIRTUAL_WIDTH, yMin - VIRTUAL_HEIGHT, yMax - VIRTUAL_HEIGHT);
  }
}

/**
 * Shared active-cell mask builder for BOTH CPU temporal bucketing and GPU sub-stepping.
 * Populates a 7-word (224-bit) bitmask over the 208 coarse 32x32 cells.
 */
export function buildActiveCellMask208(
  outMaskU32,
  {
    bullets = null,
    bulletStart = 0,
    bulletCount = 0,
    ship = null,
    includeShip = false,
    tick = 0,
    respawnEndTick = 0,
    dt = 0,
    fastRocks = false,
    maxRockRadius = MAX_ROCK_RADIUS,
    maxHalfSize = 32,
  } = {}
) {
  outMaskU32.fill(0);
  const maxDrift = Math.max(0, dt) * computeEpochRockMaxSpeed(fastRocks);
  const rockPad = maxRockRadius + maxDrift + 2;
  const clampPad = Math.max(32, maxHalfSize);

  if (bullets && bulletCount > 0) {
    for (let i = 0; i < bulletCount; i++) {
      const b = bullets[bulletStart + i];
      if (!b || b.dead) continue;
      const bw = b.width || 8;
      const bh = b.height || 8;
      const br = b.radius || 3;
      const bcx = b.x + bw * 0.5;
      const bcy = b.y - bh * 0.5;
      markCircleCells208(outMaskU32, bcx, bcy, br + rockPad, { toroidal: true, clampPad });
    }
  }

  if (includeShip && ship && ship.alive && tick > respawnEndTick) {
    const sw = ship.width || 32;
    const sh = ship.height || 32;
    const sr = ship.radius || 14;
    const scx = ship.x + sw * 0.5;
    const scy = ship.y - sh * 0.5;
    markCircleCells208(outMaskU32, scx, scy, sr + rockPad, { toroidal: true, clampPad });
  }

  return outMaskU32;
}

export function countMaskBits208(maskU32) {
  let n = 0;
  for (let w = 0; w < TEMPORAL_MASK_WORDS; w++) {
    let v = maskU32[w] >>> 0;
    while (v !== 0) {
      v &= v - 1;
      n++;
    }
  }
  return n;
}

function stampRect800(maskU32, xMin, xMax, yMin, yMax) {
  const gx0 = xMin < 0 ? 0 : (xMin >= 512 ? TILE32_COLS - 1 : ((xMin | 0) >> 4));
  const gx1 = xMax < 0 ? 0 : (xMax >= 512 ? TILE32_COLS - 1 : ((xMax | 0) >> 4));
  const gy0 = yMin < 0 ? 0 : (yMin >= 400 ? TILE32_ROWS - 1 : ((yMin | 0) >> 4));
  const gy1 = yMax < 0 ? 0 : (yMax >= 400 ? TILE32_ROWS - 1 : ((yMax | 0) >> 4));
  const rowBits = ((-1 >>> (31 - (gx1 - gx0))) << gx0) >>> 0;
  for (let gy = gy0; gy <= gy1; gy++) {
    maskU32[gy] = (maskU32[gy] | rowBits) >>> 0;
  }
}

export function markCircleCells800(maskU32, cx, cy, margin, { toroidal = true, clampPad = 32 } = {}) {
  const xMin = cx - margin;
  const xMax = cx + margin;
  const yMin = cy - margin;
  const yMax = cy + margin;
  stampRect800(maskU32, xMin, xMax, yMin, yMax);
  if (!toroidal) return;

  const needWrapLeft = xMin < clampPad;
  const needWrapRight = xMax >= VIRTUAL_WIDTH - clampPad;
  const needWrapTop = yMin < clampPad;
  const needWrapBottom = yMax >= VIRTUAL_HEIGHT - Math.max(clampPad, 64);

  if (needWrapLeft) stampRect800(maskU32, xMin + VIRTUAL_WIDTH, xMax + VIRTUAL_WIDTH, yMin, yMax);
  if (needWrapRight) stampRect800(maskU32, xMin - VIRTUAL_WIDTH, xMax - VIRTUAL_WIDTH, yMin, yMax);
  if (needWrapTop) stampRect800(maskU32, xMin, xMax, yMin + VIRTUAL_HEIGHT, yMax + VIRTUAL_HEIGHT);
  if (needWrapBottom) stampRect800(maskU32, xMin, xMax, yMin - VIRTUAL_HEIGHT, yMax - VIRTUAL_HEIGHT);

  if (needWrapLeft && needWrapTop) {
    stampRect800(maskU32, xMin + VIRTUAL_WIDTH, xMax + VIRTUAL_WIDTH, yMin + VIRTUAL_HEIGHT, yMax + VIRTUAL_HEIGHT);
  }
  if (needWrapLeft && needWrapBottom) {
    stampRect800(maskU32, xMin + VIRTUAL_WIDTH, xMax + VIRTUAL_WIDTH, yMin - VIRTUAL_HEIGHT, yMax - VIRTUAL_HEIGHT);
  }
  if (needWrapRight && needWrapTop) {
    stampRect800(maskU32, xMin - VIRTUAL_WIDTH, xMax - VIRTUAL_WIDTH, yMin + VIRTUAL_HEIGHT, yMax + VIRTUAL_HEIGHT);
  }
  if (needWrapRight && needWrapBottom) {
    stampRect800(maskU32, xMin - VIRTUAL_WIDTH, xMax - VIRTUAL_WIDTH, yMin - VIRTUAL_HEIGHT, yMax - VIRTUAL_HEIGHT);
  }
}

export function buildActiveCellMask800(
  outMaskU32,
  {
    bullets = null,
    bulletStart = 0,
    bulletCount = 0,
    ship = null,
    includeShip = false,
    tick = 0,
    respawnEndTick = 0,
    dt = 0,
    fastRocks = false,
    maxRockRadius = MAX_ROCK_RADIUS,
    maxHalfSize = 32,
  } = {}
) {
  outMaskU32.fill(0, 0, TILE32_MASK_WORDS);
  const maxDrift = Math.max(0, dt) * computeEpochRockMaxSpeed(fastRocks);
  const rockPad = maxRockRadius + maxDrift + 2;
  const clampPad = Math.max(32, maxHalfSize);

  if (bullets && bulletCount > 0) {
    for (let i = 0; i < bulletCount; i++) {
      const b = bullets[bulletStart + i];
      if (!b || b.dead) continue;
      const bw = b.width || 8;
      const bh = b.height || 8;
      const br = b.radius || 3;
      const bcx = b.x + bw * 0.5;
      const bcy = b.y - bh * 0.5;
      markCircleCells800(outMaskU32, bcx, bcy, br + rockPad, { toroidal: true, clampPad });
    }
  }

  if (includeShip && ship && ship.alive && tick > respawnEndTick) {
    const sw = ship.width || 32;
    const sh = ship.height || 32;
    const sr = ship.radius || 14;
    const scx = ship.x + sw * 0.5;
    const scy = ship.y - sh * 0.5;
    markCircleCells800(outMaskU32, scx, scy, sr + rockPad, { toroidal: true, clampPad });
  }

  return outMaskU32;
}

// Shared WGSL closed-form torus ballistics helpers (imported by gpu-easy-shaders.js).
export const WGSL_ANALYTICAL_BALLISTICS_HELPERS = /* wgsl */ `
const POS_VEL_RATIO_I: i32 = ${ROCK_POS_VEL_RATIO};
const WRAP_QX_I: i32 = ${WRAP_QX};
const WRAP_QY_I: i32 = ${WRAP_QY};
const TEMPORAL_GRID_COLS_U: u32 = ${TEMPORAL_GRID_COLS}u;
const TEMPORAL_GRID_ROWS_U: u32 = ${TEMPORAL_GRID_ROWS}u;
const TEMPORAL_GRID_CELLS_U: u32 = ${TEMPORAL_GRID_CELLS}u;
const TILE32_COLS_U: u32 = ${TILE32_COLS}u;
const TILE32_ROWS_U: u32 = ${TILE32_ROWS}u;
const TILE32_CELLS_U: u32 = ${TILE32_CELLS}u;
const TILE32_SLABS_U: u32 = ${TILE32_SLABS}u;

fn rock_cell_u32(rx: f32, ry: f32, fsize: f32) -> u32 {
  let half = fsize * 0.5;
  let cx = rx + half;
  let cy = ry - half;
  let gx = u32(clamp(i32(floor(cx * (1.0 / 32.0))), 0, i32(TEMPORAL_GRID_COLS_U) - 1));
  let gy = u32(clamp(i32(floor(cy * (1.0 / 32.0))), 0, i32(TEMPORAL_GRID_ROWS_U) - 1));
  return gy * TEMPORAL_GRID_COLS_U + gx;
}

fn rock_cell_800_u32(rx: f32, ry: f32, fsize: f32) -> u32 {
  let half = fsize * 0.5;
  let cx = rx + half;
  let cy = ry - half;
  let gx = u32(clamp(i32(floor(cx * (1.0 / 16.0))), 0, i32(TILE32_COLS_U) - 1));
  let gy = u32(clamp(i32(floor(cy * (1.0 / 16.0))), 0, i32(TILE32_ROWS_U) - 1));
  return gy * TILE32_COLS_U + gx;
}

fn eval_rock_pos_frame(raw: Rock, dt: u32) -> vec4<f32> {
  let sz = unpack_size(raw.w1);
  let fsize = f32(sz);
  let rframe0 = unpack_frame(raw.w1);
  let rspin = unpack_spin(raw.w1);
  if (dt == 0u) {
    return vec4<f32>(unpack_x(raw.w0), unpack_y(raw.w0), f32(rframe0), fsize);
  }
  let dvx = i32(raw.w1 & 0x7FFu) - VEL_BIAS;
  let dvy = i32((raw.w1 >> 11u) & 0x7FFu) - VEL_BIAS;
  let dt_i = i32(dt);

  var qx_i = (i32(raw.w0 & 0xFFFFu) + POS_VEL_RATIO_I * dvx * dt_i) % WRAP_QX_I;
  if (qx_i < 0) { qx_i += WRAP_QX_I; }

  let sz_fp = i32(sz) * 128;
  let top0_i = i32((raw.w0 >> 16u) & 0xFFFFu) - sz_fp;
  var top_i = (top0_i - POS_VEL_RATIO_I * dvy * dt_i) % WRAP_QY_I;
  if (top_i < 0) { top_i += WRAP_QY_I; }
  let qy_i = top_i + sz_fp;

  let nf = (i32(rframe0) - 1 + rspin * dt_i) % 32;
  let rframe_t = u32(select(nf, nf + 32, nf < 0)) + 1u;
  return vec4<f32>(f32(qx_i) * INV_POS_SCALE, f32(qy_i) * INV_POS_SCALE, f32(rframe_t), fsize);
}

fn back_project_rock(x_now: f32, y_now: f32, vx: f32, vy: f32, sz: u32, frame_now: u32, spin: i32, dt: u32) -> Rock {
  if (dt == 0u) {
    return pack_rock(x_now, y_now, vx, vy, sz, frame_now, spin, false);
  }
  let base = pack_rock(x_now, y_now, vx, vy, sz, frame_now, spin, false);
  let dvx = i32(base.w1 & 0x7FFu) - VEL_BIAS;
  let dvy = i32((base.w1 >> 11u) & 0x7FFu) - VEL_BIAS;
  let dt_i = i32(dt);

  var qx0 = (i32(base.w0 & 0xFFFFu) - POS_VEL_RATIO_I * dvx * dt_i) % WRAP_QX_I;
  if (qx0 < 0) { qx0 += WRAP_QX_I; }

  let sz_fp = i32(sz) * 128;
  let top_now = i32((base.w0 >> 16u) & 0xFFFFu) - sz_fp;
  var top0 = (top_now + POS_VEL_RATIO_I * dvy * dt_i) % WRAP_QY_I;
  if (top0 < 0) { top0 += WRAP_QY_I; }
  let qy0 = top0 + sz_fp;

  let w0 = (u32(qx0) & 0xFFFFu) | ((u32(qy0) & 0xFFFFu) << 16u);
  let nf = (i32(frame_now) - 1 - spin * dt_i) % 32;
  let frame0 = u32(select(nf, nf + 32, nf < 0)) + 1u;
  let w1 = (base.w1 & ~(31u << 22u)) | (((frame0 - 1u) & 31u) << 22u);
  return Rock(w0, w1);
}

fn rebase_rock(raw: Rock, dt: u32) -> Rock {
  if (dt == 0u || rock_is_dead(raw.w1)) {
    return raw;
  }
  let sz = unpack_size(raw.w1);
  let rframe0 = unpack_frame(raw.w1);
  let rspin = unpack_spin(raw.w1);
  let dvx = i32(raw.w1 & 0x7FFu) - VEL_BIAS;
  let dvy = i32((raw.w1 >> 11u) & 0x7FFu) - VEL_BIAS;
  let dt_i = i32(dt);

  var qx_i = (i32(raw.w0 & 0xFFFFu) + POS_VEL_RATIO_I * dvx * dt_i) % WRAP_QX_I;
  if (qx_i < 0) { qx_i += WRAP_QX_I; }

  let sz_fp = i32(sz) * 128;
  let top0_i = i32((raw.w0 >> 16u) & 0xFFFFu) - sz_fp;
  var top_i = (top0_i - POS_VEL_RATIO_I * dvy * dt_i) % WRAP_QY_I;
  if (top_i < 0) { top_i += WRAP_QY_I; }
  let qy_i = top_i + sz_fp;

  let nf = (i32(rframe0) - 1 + rspin * dt_i) % 32;
  let rframe_t = u32(select(nf, nf + 32, nf < 0)) + 1u;
  let w0 = (u32(qx_i) & 0xFFFFu) | ((u32(qy_i) & 0xFFFFu) << 16u);
  let w1 = (raw.w1 & ~(31u << 22u)) | (((rframe_t - 1u) & 31u) << 22u);
  return Rock(w0, w1);
}
`;

export function stepSingleCpuRock(pool, idx) {
  const packed = pool.packed;
  const p = packed[idx];
  if (p < 0) return true;
  const xArr = pool.x;
  const yArr = pool.y;
  const x = xArr[idx] + pool.vx[idx];
  const y = yArr[idx] - pool.vy[idx];
  let ixB = (x + 128.5) | 0;
  const wx = ixB < ROCK_PACK_BIAS ? VIRTUAL_WIDTH : (ixB >= ROCK_PACK_BIAS + VIRTUAL_WIDTH ? -VIRTUAL_WIDTH : 0);
  xArr[idx] = x + wx;
  ixB += wx;

  const sc = (p >>> 20) & 3;
  const h = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
  let iyB = (y + 128.5) | 0;
  const top = iyB - (ROCK_PACK_BIAS + h);
  const wy = top < 0 ? VIRTUAL_HEIGHT : (top >= VIRTUAL_HEIGHT ? -VIRTUAL_HEIGHT : 0);
  yArr[idx] = y + wy;
  iyB += wy;

  const f = (((p >>> 22) & 31) + (((p >>> 27) & 3) - 1)) & 31;
  packed[idx] = (p & 0xf8300000) | (f << 22) | (ixB << 10) | iyB;
  return false;
}

export function ensureEpochHotCapacity(epoch, minLen) {
  const words = (minLen + 31) >>> 5;
  if (epoch.hotBits.length < words) {
    let cap = Math.max(256, epoch.hotBits.length || 256);
    while (cap < words) cap *= 2;
    const next = new Uint32Array(cap);
    if (epoch.hotBits.length > 0) next.set(epoch.hotBits);
    epoch.hotBits = next;
  }
}

export function markEpochRockHot(epoch, idx, pushToList = true) {
  ensureEpochHotCapacity(epoch, idx + 1);
  const w = idx >>> 5;
  const bit = 1 << (idx & 31);
  if ((epoch.hotBits[w] & bit) === 0) {
    epoch.hotBits[w] |= bit;
    if (pushToList) epoch.hotList.push(idx);
  }
}

export const MAX_INC_TAIL = 8192;
export const MAX_INC_MUTATED = 8192;

export function createEpochIncState() {
  return {
    active: false,
    ready: false,
    aborted: false,
    phase: 'idle',
    sliceIdx: 0,
    pass1Slices: 0,
    pass2Slices: 0,
    pass1Cursor: 0,
    pass2Cursor: 0,
    buildRockCount: 0,
    buildDt: 0,
    fastRocks: false,
    startHotLen: 0,
    hotCount: 0,
    hasHot: 0,
    actualMaxSpeed: 0,
    maxHalf: 32,
    nextHorizon: 16,
    wasmMemory: null,
    mutatedMap: new Map(),
  };
}

export function abortEpochIncrementalBuild(epoch) {
  const inc = epoch?._inc;
  if (!inc) return;
  inc.active = false;
  inc.ready = false;
  inc.aborted = true;
  inc.phase = 'idle';
  inc.sliceIdx = 0;
  inc.pass1Cursor = 0;
  inc.pass2Cursor = 0;
  inc.wasmMemory = null;
  inc.mutatedMap.clear();
}

export function recordEpochIncrementalMutation(pool, epoch, idx) {
  const inc = epoch?._inc;
  if (!inc || !inc.active || inc.aborted) return;
  if (idx < 0 || idx >= inc.pass1Cursor) return;
  const weBack = pool?._wasmEpochBack;
  if (!weBack) {
    abortEpochIncrementalBuild(epoch);
    return;
  }
  if ((weBack.hotBits[idx >>> 5] & (1 << (idx & 31))) !== 0) return;
  if (inc.mutatedMap.has(idx)) return;
  if (inc.mutatedMap.size >= MAX_INC_MUTATED) {
    abortEpochIncrementalBuild(epoch);
    return;
  }
  inc.mutatedMap.set(idx, {
    x: pool.x[idx],
    y: pool.y[idx],
    vx: pool.vx[idx],
    vy: pool.vy[idx],
    packed: pool.packed[idx],
  });
}

export function materializeSingleEpochRock(pool, epoch, idx, pushHot = true) {
  if (!epoch || !epoch.active) return;
  const w = idx >>> 5;
  if (w < epoch.hotBits.length && (epoch.hotBits[w] & (1 << (idx & 31))) !== 0) {
    return;
  }
  recordEpochIncrementalMutation(pool, epoch, idx);
  const dt = epoch.dt;
  const p = pool.packed[idx];
  if (p >= 0 && dt > 0) {
    const sc = (p >>> 20) & 3;
    const h = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
    const x = wrapCpuX(pool.x[idx] + pool.vx[idx] * dt);
    const y = wrapCpuY(pool.y[idx] - pool.vy[idx] * dt, h);
    pool.x[idx] = x;
    pool.y[idx] = y;
    const ixB = (x + 128.5) | 0;
    const iyB = (y + 128.5) | 0;
    const spin = ((p >>> 27) & 3) - 1;
    const f = (((p >>> 22) & 31) + spin * dt) & 31;
    pool.packed[idx] = (p & 0xf8300000) | (f << 22) | ((ixB & 1023) << 10) | (iyB & 1023);
  }
  markEpochRockHot(epoch, idx, pushHot);
}

export function materializeAllEpochRocks(pool, epoch) {
  if (!epoch || !epoch.active) {
    if (epoch?._inc) {
      abortEpochIncrementalBuild(epoch);
      epoch._inc.aborted = false;
    }
    return;
  }
  abortEpochIncrementalBuild(epoch);
  epoch._inc.aborted = false;
  const dt = epoch.dt;
  if (dt > 0) {
    const n = Math.min(epoch.epochRockCount, pool.length);
    if (
      n > 0 &&
      pool.overflow === null &&
      epoch._wasmPool === pool &&
      pool._wasmInst &&
      pool._wasmInst.exports.stepRocksEpochSimd &&
      pool._wasmEpoch &&
      pool._wasmEpochOffsets &&
      isWasmSimdEnabled()
    ) {
      const bitWords = (n + 31) >>> 5;
      if (epoch.hotBits !== pool._wasmEpoch.hotBits) {
        pool._wasmEpoch.hotBits.set(epoch.hotBits.subarray(0, bitWords));
      }
      const o = pool._wasmOffsets;
      const stepEpochFn = pool.isDenseF32
        ? pool._wasmInst.exports.stepRocksEpochSimdF32
        : pool._wasmInst.exports.stepRocksEpochSimd;
      stepEpochFn(o.x, o.y, o.vx, o.vy, o.packed, n, pool._wasmEpochOffsets.hotBits, dt | 0);
      epoch.dt = 0;
      epoch.active = false;
      return;
    }
    const xArr = pool.x;
    const yArr = pool.y;
    const vxArr = pool.vx;
    const vyArr = pool.vy;
    const packed = pool.packed;
    const hotBits = epoch.hotBits;
    for (let i = 0; i < n; i++) {
      if ((hotBits[i >>> 5] & (1 << (i & 31))) !== 0) continue;
      const p = packed[i];
      if (p < 0) continue;
      const sc = (p >>> 20) & 3;
      const h = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
      let x = xArr[i] + vxArr[i] * dt;
      x -= Math.floor((x + 0.5) / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
      let y = yArr[i] - vyArr[i] * dt;
      y -= Math.floor((y - h + 0.5) / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT;
      xArr[i] = x;
      yArr[i] = y;
      const ixB = (x + 128.5) | 0;
      const iyB = (y + 128.5) | 0;
      const spin = ((p >>> 27) & 3) - 1;
      const f = (((p >>> 22) & 31) + spin * dt) & 31;
      packed[i] = (p & 0xf8300000) | (f << 22) | ((ixB & 1023) << 10) | (iyB & 1023);
    }
  }
  epoch.dt = 0;
  epoch.active = false;
}

export function buildCpuEpochState(pool, fastRocks, epoch = null) {
  const n = pool.length;
  const maxSpeed = computeEpochRockMaxSpeed(fastRocks);
  const st = epoch || {
    active: false,
    dt: 0,
    fastRocks: Boolean(fastRocks),
    epochRockCount: 0,
    maxSpeed: MAX_ROCK_SPEED_NORMAL,
    actualMaxSpeed: MAX_ROCK_SPEED_NORMAL,
    maxHalf: 32,
    horizon: TEMPORAL_EPOCH_NORMAL,
    useWasmTile32: false,
    _wasmPool: null,
    _wasmMemory: null,
    _hotSyncLen: 0,
    _hotInCount: 0,
    _hotOverflow: false,
    cellOf: new Uint8Array(0),
    subCellOf: new Uint16Array(0),
    hotBits: new Uint32Array(0),
    cellCount: new Int32Array(TEMPORAL_GRID_CELLS),
    cellStart: new Int32Array(TEMPORAL_GRID_CELLS + 1),
    cellMinCx0: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMaxCx0: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMinCy0: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMaxCy0: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMinVx: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMaxVx: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMinVy: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMaxVy: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMaxR: new Float32Array(TEMPORAL_GRID_CELLS),
    cellMaxHalf: new Float32Array(TEMPORAL_GRID_CELLS),
    subCount: new Int32Array(TEMPORAL_SUB_CELLS),
    subStart: new Int32Array(TEMPORAL_SUB_CELLS + 1),
    subWrite: new Int32Array(TEMPORAL_SUB_CELLS),
    subMinCx0: new Float32Array(TEMPORAL_SUB_CELLS),
    subMaxCx0: new Float32Array(TEMPORAL_SUB_CELLS),
    subMinCy0: new Float32Array(TEMPORAL_SUB_CELLS),
    subMaxCy0: new Float32Array(TEMPORAL_SUB_CELLS),
    subMinVx: new Float32Array(TEMPORAL_SUB_CELLS),
    subMaxVx: new Float32Array(TEMPORAL_SUB_CELLS),
    subMinVy: new Float32Array(TEMPORAL_SUB_CELLS),
    subMaxVy: new Float32Array(TEMPORAL_SUB_CELLS),
    subMaxR: new Float32Array(TEMPORAL_SUB_CELLS),
    subMaxHalf: new Float32Array(TEMPORAL_SUB_CELLS),
    bucketRockIdx: new Int32Array(0),
    slabStart: null,
    nonEmptyMask: null,
    cellSlabMask: null,
    hotList: [],
    queryHits: [],
    queryMask: new Uint32Array(TEMPORAL_MASK_WORDS),
    candSubs: new Int32Array(TEMPORAL_SUB_CELLS),
    _inc: createEpochIncState(),
  };

  if (!st._inc) st._inc = createEpochIncState();
  st._inc.active = false;
  st._inc.ready = false;
  st._inc.aborted = false;
  st._inc.phase = 'idle';
  st._inc.sliceIdx = 0;
  st._inc.pass1Cursor = 0;
  st._inc.pass2Cursor = 0;
  st._inc.wasmMemory = null;
  st._inc.mutatedMap.clear();

  if (n >= DOUBLE_BUFFER_EPOCH_THRESHOLD && pool.overflow === null && pool.ensureEpochBackBuffer) {
    pool.ensureEpochBackBuffer();
  }

  st.hotList.length = 0;
  st.fastRocks = Boolean(fastRocks);
  st.epochRockCount = n;
  st.maxSpeed = maxSpeed;
  st.horizon = computeEpochInterval(fastRocks);
  st.dt = 0;
  st.useWasmTile32 = false;
  st._hotSyncLen = 0;
  st._hotInCount = 0;
  st._hotOverflow = false;

  let builtWithWasm = false;
  if (
    pool.overflow === null &&
    n <= pool.capacity &&
    pool._wasmEpoch &&
    pool._wasmEpochOffsets &&
    pool._wasmInst &&
    pool._wasmInst.exports.buildEpochTile32Wasm &&
    isWasmSimdEnabled()
  ) {
    const we = pool._wasmEpoch;
    const eo = pool._wasmEpochOffsets;
    const o = pool._wasmOffsets;
    const m = we.epochMetaI32;
    m[0] = 0;
    m[1] = eo.bucketRockIdx;
    m[2] = eo.hotBits;
    m[3] = eo.slabCount;
    m[4] = eo.slabStart;
    m[5] = eo.hotListOut;
    m[6] = eo.nonEmptyMask;
    m[7] = 0;
    m[8] = 0;
    m[9] = eo.cellBounds;
    m[18] = eo.bucketProxy || 0;
    m[19] = eo.cellSlabMask || 0;
    m[20] = pool.isDenseF32 ? 1 : 0;
    we.epochMetaF64[5] = maxSpeed;
    const hotCount = pool._wasmInst.exports.buildEpochTile32Wasm(
      o.packed, o.x, o.y, o.vx, o.vy, n, we.hotListOut.length, eo.epochMeta
    );
    if (m[7] === 0) {
      st._wasmPool = pool;
      st._wasmMemory = pool._wasmMemory;
      st.useWasmTile32 = true;
      st.bucketRockIdx = we.bucketRockIdx;
      st.bucketProxy = we.bucketProxy;
      st.hotBits = we.hotBits;
      st.slabStart = we.slabStart;
      st.nonEmptyMask = we.nonEmptyMask;
      st.cellSlabMask = we.cellSlabMask;
      st.cellBounds = we.cellBounds;
      for (let k = 0; k < hotCount; k++) st.hotList.push(we.hotListOut[k]);
      st._hotSyncLen = hotCount;
      let hotInCount = 0;
      for (let k = 0; k < hotCount; k++) {
        we.hotInEpoch[hotInCount++] = we.hotListOut[k];
      }
      st._hotInCount = hotInCount;
      st.actualMaxSpeed = Math.hypot(we.epochMetaF64[6], we.epochMetaF64[7]);
      st.maxHalf = we.epochMetaF64[8] || 32;
      if (n >= TEMPORAL_WIDE_EPOCH_THRESHOLD) {
        st.horizon = computeEpochInterval(fastRocks, st.actualMaxSpeed);
      }
      builtWithWasm = true;
    }
  }

  if (!builtWithWasm) {
    if (st._wasmPool !== null) {
      st._wasmPool = null;
      st._wasmMemory = null;
      st.useWasmTile32 = false;
      st.slabStart = null;
      st.nonEmptyMask = null;
      st.cellSlabMask = null;
      st.bucketProxy = null;
      st.cellBounds = null;
      st.cellOf = new Uint8Array(0);
      st.subCellOf = new Uint16Array(0);
      st.bucketRockIdx = new Int32Array(0);
      st.hotBits = new Uint32Array(0);
      st.subCount = new Int32Array(TEMPORAL_SUB_CELLS);
      st.subStart = new Int32Array(TEMPORAL_SUB_CELLS + 1);
      st.subWrite = new Int32Array(TEMPORAL_SUB_CELLS);
      st.subMinCx0 = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMaxCx0 = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMinCy0 = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMaxCy0 = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMinVx = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMaxVx = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMinVy = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMaxVy = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMaxR = new Float32Array(TEMPORAL_SUB_CELLS);
      st.subMaxHalf = new Float32Array(TEMPORAL_SUB_CELLS);
    }
    if (st.cellOf.length < n) {
      let cap = Math.max(4096, st.cellOf.length || 4096);
      while (cap < n) cap = cap < 65536 ? cap * 2 : Math.ceil(cap * 1.5);
      st.cellOf = new Uint8Array(cap);
      st.subCellOf = new Uint16Array(cap);
      st.bucketRockIdx = new Int32Array(cap);
    }
    const bitWords = (n + 31) >>> 5;
    if (st.hotBits.length < bitWords) {
      st.hotBits = new Uint32Array(Math.max(bitWords, 256));
    } else {
      st.hotBits.fill(0, 0, bitWords);
    }
    st.subCount.fill(0);
    st.subMinCx0.fill(1e9);
    st.subMaxCx0.fill(-1e9);
    st.subMinCy0.fill(1e9);
    st.subMaxCy0.fill(-1e9);
    st.subMinVx.fill(1e9);
    st.subMaxVx.fill(-1e9);
    st.subMinVy.fill(1e9);
    st.subMaxVy.fill(-1e9);
    st.subMaxR.fill(0);
    st.subMaxHalf.fill(0);

    const xArr = pool.x;
    const yArr = pool.y;
    const vxArr = pool.vx;
    const vyArr = pool.vy;
    const packed = pool.packed;
    const cellOf = st.cellOf;
    const subCellOf = st.subCellOf;
    const hotBits = st.hotBits;
    const subCount = st.subCount;
    const subMinCx0 = st.subMinCx0;
    const subMaxCx0 = st.subMaxCx0;
    const subMinCy0 = st.subMinCy0;
    const subMaxCy0 = st.subMaxCy0;
    const subMinVx = st.subMinVx;
    const subMaxVx = st.subMaxVx;
    const subMinVy = st.subMinVy;
    const subMaxVy = st.subMaxVy;
    const subMaxR = st.subMaxR;
    const subMaxHalf = st.subMaxHalf;
    let obsMaxVx = 0;
    let obsMaxVy = 0;

    for (let i = 0; i < n; i++) {
      const p = packed[i];
      if (p < 0) {
        hotBits[i >>> 5] |= 1 << (i & 31);
        continue;
      }
      const vx = vxArr[i];
      const vy = vyArr[i];
      if (!(vx >= -maxSpeed && vx <= maxSpeed && vy >= -maxSpeed && vy <= maxSpeed)) {
        hotBits[i >>> 5] |= 1 << (i & 31);
        st.hotList.push(i);
        continue;
      }
      const avx = vx < 0 ? -vx : vx;
      const avy = vy < 0 ? -vy : vy;
      if (avx > obsMaxVx) obsMaxVx = avx;
      if (avy > obsMaxVy) obsMaxVy = avy;
      const sc = (p >>> 20) & 3;
      const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
      const half = sz * 0.5;
      const cx0 = xArr[i] + half;
      const cy0 = yArr[i] - half;
      const sx = cx0 < 0 ? 0 : (cx0 >= 512 ? TEMPORAL_SUB_COLS - 1 : ((cx0 | 0) >> 3));
      const sy = cy0 < 0 ? 0 : (cy0 >= 416 ? TEMPORAL_SUB_ROWS - 1 : ((cy0 | 0) >> 3));
      const cell = ((sy >> 2) << 4) | (sx >> 2);
      const sub = (cell << 4) | ((sy & 3) << 2) | (sx & 3);
      cellOf[i] = cell;
      subCellOf[i] = sub;
      subCount[sub]++;
      if (cx0 < subMinCx0[sub]) subMinCx0[sub] = cx0;
      if (cx0 > subMaxCx0[sub]) subMaxCx0[sub] = cx0;
      if (cy0 < subMinCy0[sub]) subMinCy0[sub] = cy0;
      if (cy0 > subMaxCy0[sub]) subMaxCy0[sub] = cy0;
      if (vx < subMinVx[sub]) subMinVx[sub] = vx;
      if (vx > subMaxVx[sub]) subMaxVx[sub] = vx;
      if (vy < subMinVy[sub]) subMinVy[sub] = vy;
      if (vy > subMaxVy[sub]) subMaxVy[sub] = vy;
      const r = sc === 0 ? 10 : (sc === 1 ? 14 : (sc === 2 ? 21 : 28));
      if (r > subMaxR[sub]) subMaxR[sub] = r;
      if (half > subMaxHalf[sub]) subMaxHalf[sub] = half;
    }
    st.actualMaxSpeed = Math.hypot(obsMaxVx, obsMaxVy);
    if (n >= TEMPORAL_WIDE_EPOCH_THRESHOLD) {
      st.horizon = computeEpochInterval(fastRocks, st.actualMaxSpeed);
    }

    let offset = 0;
    for (let sub = 0; sub < TEMPORAL_SUB_CELLS; sub++) {
      st.subStart[sub] = offset;
      st.subWrite[sub] = offset;
      offset += subCount[sub];
    }
    st.subStart[TEMPORAL_SUB_CELLS] = offset;

    const bucketRockIdx = st.bucketRockIdx;
    const subWrite = st.subWrite;
    for (let i = 0; i < n; i++) {
      if ((hotBits[i >>> 5] & (1 << (i & 31))) !== 0) continue;
      const s = subCellOf[i];
      bucketRockIdx[subWrite[s]++] = i;
    }
  }

  // Aggregate coarse 16x13 cell stats from the 16 contiguous nested 8x8 sub-cells in ~0.02 ms.
  const subCount = st.subCount;
  const subMinCx0 = st.subMinCx0;
  const subMaxCx0 = st.subMaxCx0;
  const subMinCy0 = st.subMinCy0;
  const subMaxCy0 = st.subMaxCy0;
  const subMinVx = st.subMinVx;
  const subMaxVx = st.subMaxVx;
  const subMinVy = st.subMinVy;
  const subMaxVy = st.subMaxVy;
  const subMaxR = st.subMaxR;
  const subMaxHalf = st.subMaxHalf;
  for (let c = 0; c < TEMPORAL_GRID_CELLS; c++) {
    const sBase = c << 4;
    st.cellStart[c] = st.subStart[sBase];
    let cnt = 0;
    let minCx = 1e9;
    let maxCx = -1e9;
    let minCy = 1e9;
    let maxCy = -1e9;
    let minVx = 1e9;
    let maxVx = -1e9;
    let minVy = 1e9;
    let maxVy = -1e9;
    let maxR = 0;
    let maxH = 0;
    for (let sOff = 0; sOff < 16; sOff++) {
      const s = sBase | sOff;
      const scnt = subCount[s];
      if (scnt === 0) continue;
      cnt += scnt;
      if (subMinCx0[s] < minCx) minCx = subMinCx0[s];
      if (subMaxCx0[s] > maxCx) maxCx = subMaxCx0[s];
      if (subMinCy0[s] < minCy) minCy = subMinCy0[s];
      if (subMaxCy0[s] > maxCy) maxCy = subMaxCy0[s];
      if (subMinVx[s] < minVx) minVx = subMinVx[s];
      if (subMaxVx[s] > maxVx) maxVx = subMaxVx[s];
      if (subMinVy[s] < minVy) minVy = subMinVy[s];
      if (subMaxVy[s] > maxVy) maxVy = subMaxVy[s];
      if (subMaxR[s] > maxR) maxR = subMaxR[s];
      if (subMaxHalf[s] > maxH) maxH = subMaxHalf[s];
    }
    st.cellCount[c] = cnt;
    st.cellMinCx0[c] = minCx;
    st.cellMaxCx0[c] = maxCx;
    st.cellMinCy0[c] = minCy;
    st.cellMaxCy0[c] = maxCy;
    st.cellMinVx[c] = minVx;
    st.cellMaxVx[c] = maxVx;
    st.cellMinVy[c] = minVy;
    st.cellMaxVy[c] = maxVy;
    st.cellMaxR[c] = maxR;
    st.cellMaxHalf[c] = maxH;
  }
  st.cellStart[TEMPORAL_GRID_CELLS] = st.subStart[TEMPORAL_SUB_CELLS];

  st.active = true;
  return st;
}

export function syncEpochTile32Wasm(pool, epoch) {
  if (
    !epoch ||
    !epoch.useWasmTile32 ||
    pool.overflow !== null ||
    !pool._wasmInst ||
    !pool._wasmScratch ||
    !pool._wasmEpoch ||
    !pool._wasmEpochOffsets ||
    !isWasmSimdEnabled()
  ) {
    return false;
  }
  const we = pool._wasmEpoch;
  const epCount = epoch.epochRockCount;
  const bitWords = (epCount + 31) >>> 5;
  if (epoch._wasmMemory !== pool._wasmMemory) {
    if (epCount > 0) {
      we.bucketRockIdx.set(epoch.bucketRockIdx.subarray(0, epCount));
      we.hotBits.set(epoch.hotBits.subarray(0, bitWords));
      if (we.bucketProxy && epoch.bucketProxy) {
        we.bucketProxy.set(epoch.bucketProxy.subarray(0, epCount * 4));
      }
    }
    if (epoch.slabStart) we.slabStart.set(epoch.slabStart);
    if (epoch.nonEmptyMask) we.nonEmptyMask.set(epoch.nonEmptyMask);
    if (epoch.cellSlabMask && we.cellSlabMask) we.cellSlabMask.set(epoch.cellSlabMask);
    if (epoch.cellBounds && we.cellBounds) we.cellBounds.set(epoch.cellBounds);
    epoch.bucketRockIdx = we.bucketRockIdx;
    epoch.bucketProxy = (we.bucketProxy && epoch.bucketProxy) ? we.bucketProxy : null;
    epoch.slabStart = we.slabStart;
    epoch.nonEmptyMask = we.nonEmptyMask;
    epoch.cellSlabMask = we.cellSlabMask;
    epoch.cellBounds = we.cellBounds;
    if (epoch.hotBits.length <= we.hotBits.length) {
      epoch.hotBits = we.hotBits;
    }
    epoch._wasmPool = pool;
    epoch._wasmMemory = pool._wasmMemory;
    epoch._hotSyncLen = 0;
    epoch._hotInCount = 0;
    epoch._hotOverflow = false;
  } else if (epoch.hotBits !== we.hotBits && bitWords > 0) {
    we.hotBits.set(epoch.hotBits.subarray(0, bitWords));
  }

  const hotList = epoch.hotList;
  const hotLen = hotList.length;
  if (epoch._hotSyncLen !== hotLen) {
    let hotInCount = epoch._hotInCount;
    for (let k = epoch._hotSyncLen; k < hotLen; k++) {
      const idx = hotList[k];
      if (idx < epCount) {
        if (hotInCount < we.hotInEpoch.length) {
          we.hotInEpoch[hotInCount++] = idx;
        } else {
          epoch._hotOverflow = true;
        }
      }
    }
    epoch._hotInCount = hotInCount;
    epoch._hotSyncLen = hotLen;
  }
  return !epoch._hotOverflow;
}

export function chooseIncrementalBuildPlan(n, horizon) {
  if (n < DOUBLE_BUFFER_EPOCH_THRESHOLD || horizon < 10) return null;
  let pass1Slices = 4;
  let pass2Slices = 4;
  if (n >= 8_000_000) {
    pass1Slices = 10;
    pass2Slices = 10;
  } else if (n >= 2_500_000) {
    pass1Slices = 8;
    pass2Slices = 6;
  } else if (n >= 900_000) {
    pass1Slices = 6;
    pass2Slices = 6;
  }
  const maxSlices = Math.max(4, horizon - 2);
  let total = pass1Slices + pass2Slices;
  if (total > maxSlices) {
    total = maxSlices;
    pass1Slices = Math.max(1, Math.round(total * 0.55));
    pass2Slices = Math.max(1, total - pass1Slices);
  }
  return { pass1Slices, pass2Slices };
}

export function stepEpochIncrementalBuild(pool, epoch, fastRocks) {
  if (!epoch || !epoch.active || !epoch.useWasmTile32 || epoch._incDisabled || pool?._incDisabled) return false;
  const inc = epoch._inc || (epoch._inc = createEpochIncState());
  if (inc.aborted) return false;
  if (inc.ready) return true;
  if (
    pool.overflow !== null ||
    pool.hasUnboundedMotion ||
    pool.maxSize > 64 ||
    !pool._wasmEpoch ||
    !pool._wasmEpochOffsets ||
    !pool._wasmEpochBack ||
    !pool._wasmEpochBackOffsets ||
    !pool._wasmInst?.exports.buildEpochTile32Wasm ||
    !isWasmSimdEnabled()
  ) {
    if (inc.active) abortEpochIncrementalBuild(epoch);
    return false;
  }

  if (!inc.active) {
    const n = epoch.epochRockCount;
    const plan = chooseIncrementalBuildPlan(n, epoch.horizon);
    if (!plan) return false;
    const startDt = epoch.horizon - (plan.pass1Slices + plan.pass2Slices);
    if (epoch.dt < startDt || epoch.dt >= epoch.horizon) return false;
    if (
      pool._wasmMemory !== epoch._wasmMemory ||
      epoch.hotBits !== pool._wasmEpoch.hotBits ||
      (pool.length - n) > MAX_INC_TAIL ||
      shouldCompactRocks(pool.deadCount, pool.length)
    ) {
      return false;
    }
    inc.active = true;
    inc.ready = false;
    inc.aborted = false;
    inc.phase = 'pass1';
    inc.sliceIdx = 0;
    inc.pass1Slices = plan.pass1Slices;
    inc.pass2Slices = plan.pass2Slices;
    inc.pass1Cursor = 0;
    inc.pass2Cursor = 0;
    inc.buildRockCount = n;
    inc.buildDt = epoch.horizon;
    inc.fastRocks = Boolean(fastRocks);
    inc.startHotLen = epoch.hotList.length;
    inc.hotCount = 0;
    inc.hasHot = 0;
    inc.actualMaxSpeed = epoch.maxSpeed;
    inc.maxHalf = 32;
    inc.nextHorizon = epoch.horizon;
    inc.wasmMemory = pool._wasmMemory;
    inc.mutatedMap.clear();
  } else if (
    pool._wasmMemory !== inc.wasmMemory ||
    pool._wasmMemory !== epoch._wasmMemory ||
    epoch.hotBits !== pool._wasmEpoch.hotBits ||
    (pool.length - inc.buildRockCount) > MAX_INC_TAIL ||
    shouldCompactRocks(pool.deadCount, pool.length)
  ) {
    abortEpochIncrementalBuild(epoch);
    return false;
  }

  if (!syncEpochTile32Wasm(pool, epoch)) {
    abortEpochIncrementalBuild(epoch);
    return false;
  }

  const weBack = pool._wasmEpochBack;
  const eoBack = pool._wasmEpochBackOffsets;
  const eoFront = pool._wasmEpochOffsets;
  const o = pool._wasmOffsets;
  const m = weBack.epochMetaI32;
  const n = inc.buildRockCount;
  m[1] = eoBack.bucketRockIdx;
  m[2] = eoBack.hotBits;
  m[3] = eoBack.slabCount;
  m[4] = eoBack.slabStart;
  m[5] = eoBack.hotListOut;
  m[6] = eoBack.nonEmptyMask;
  m[9] = eoBack.cellBounds;
  m[18] = eoBack.bucketProxy || 0;
  m[19] = eoBack.cellSlabMask || 0;
  m[20] = pool.isDenseF32 ? 1 : 0;
  m[23] = inc.buildDt;
  m[24] = eoFront.hotBits;
  weBack.epochMetaF64[5] = epoch.maxSpeed;

  if (inc.phase === 'pass1') {
    const s0 = inc.pass1Cursor;
    const nextIdx = inc.sliceIdx + 1;
    const s1 = nextIdx >= inc.pass1Slices ? n : Math.floor((nextIdx * n) / inc.pass1Slices);
    m[0] = inc.sliceIdx === 0 ? 1 : 2;
    m[21] = s0;
    m[22] = s1;
    pool._wasmInst.exports.buildEpochTile32Wasm(
      o.packed, o.x, o.y, o.vx, o.vy, n, weBack.hotListOut.length, eoBack.epochMeta
    );
    if (m[7] !== 0) {
      abortEpochIncrementalBuild(epoch);
      return false;
    }
    inc.pass1Cursor = s1;
    inc.sliceIdx = nextIdx;
    if (inc.sliceIdx >= inc.pass1Slices) {
      inc.phase = 'pass2';
      inc.sliceIdx = 0;
      inc.pass2Cursor = 0;
      inc.hotCount = m[25];
      inc.hasHot = m[26];
      inc.actualMaxSpeed = Math.hypot(weBack.epochMetaF64[6], weBack.epochMetaF64[7]);
      inc.maxHalf = weBack.epochMetaF64[8] || 32;
      inc.nextHorizon = n >= TEMPORAL_WIDE_EPOCH_THRESHOLD
        ? computeEpochInterval(inc.fastRocks, inc.actualMaxSpeed)
        : computeEpochInterval(inc.fastRocks);
    }
    return false;
  }

  if (inc.phase === 'pass2') {
    const s0 = inc.pass2Cursor;
    const nextIdx = inc.sliceIdx + 1;
    const s1 = nextIdx >= inc.pass2Slices ? n : Math.floor((nextIdx * n) / inc.pass2Slices);
    m[0] = inc.sliceIdx === 0 ? 3 : 4;
    m[21] = s0;
    m[22] = s1;

    let liveRestore = null;
    if (inc.mutatedMap.size > 0) {
      for (const [idx, saved] of inc.mutatedMap.entries()) {
        if (idx >= s0 && idx < s1) {
          if (!liveRestore) liveRestore = [];
          liveRestore.push({
            idx,
            x: pool.x[idx],
            y: pool.y[idx],
            vx: pool.vx[idx],
            vy: pool.vy[idx],
            packed: pool.packed[idx],
          });
          pool.x[idx] = saved.x;
          pool.y[idx] = saved.y;
          pool.vx[idx] = saved.vx;
          pool.vy[idx] = saved.vy;
          pool.packed[idx] = saved.packed;
        }
      }
    }
    try {
      pool._wasmInst.exports.buildEpochTile32Wasm(
        o.packed, o.x, o.y, o.vx, o.vy, n, weBack.hotListOut.length, eoBack.epochMeta
      );
    } finally {
      if (liveRestore) {
        for (let k = 0; k < liveRestore.length; k++) {
          const cur = liveRestore[k];
          pool.x[cur.idx] = cur.x;
          pool.y[cur.idx] = cur.y;
          pool.vx[cur.idx] = cur.vx;
          pool.vy[cur.idx] = cur.vy;
          pool.packed[cur.idx] = cur.packed;
        }
      }
    }
    inc.pass2Cursor = s1;
    inc.sliceIdx = nextIdx;
    if (inc.sliceIdx >= inc.pass2Slices) {
      inc.phase = 'ready';
      inc.ready = true;
    }
    return inc.ready;
  }

  return false;
}

export function tryFlipIncrementalEpoch(pool, epoch, fastRocks) {
  const inc = epoch?._inc;
  if (!epoch || !epoch.active || !epoch.useWasmTile32 || !inc || !inc.ready || inc.aborted) {
    return false;
  }
  if (
    inc.buildDt !== epoch.dt ||
    inc.fastRocks !== Boolean(fastRocks) ||
    pool.overflow !== null ||
    pool.hasUnboundedMotion ||
    pool.maxSize > 64 ||
    epoch._wasmPool !== pool ||
    pool._wasmMemory !== inc.wasmMemory ||
    pool._wasmMemory !== epoch._wasmMemory ||
    epoch.hotBits !== pool._wasmEpoch?.hotBits ||
    !pool._wasmEpochBack ||
    !pool._wasmEpochBackOffsets ||
    !pool._wasmInst?.exports.stepRocksEpochSimd ||
    !isWasmSimdEnabled() ||
    (pool.length - inc.buildRockCount) > MAX_INC_TAIL ||
    shouldCompactRocks(pool.deadCount, pool.length) ||
    !syncEpochTile32Wasm(pool, epoch)
  ) {
    abortEpochIncrementalBuild(epoch);
    return false;
  }

  const weFront = pool._wasmEpoch;
  const eoFront = pool._wasmEpochOffsets;
  const weBack = pool._wasmEpochBack;
  const backHotBits = weBack.hotBits;
  const n = inc.buildRockCount;
  const hotCap = weBack.hotInEpoch.length;

  // Build merged hot list for the new epoch before mutating epoch.hotList or backHotBits.
  const baseHotCount = inc.hotCount;
  if (baseHotCount > hotCap) {
    abortEpochIncrementalBuild(epoch);
    return false;
  }
  const tailHot = inc.startHotLen < epoch.hotList.length
    ? epoch.hotList.slice(inc.startHotLen)
    : null;
  const packed = pool.packed;
  let newHotCount = baseHotCount;

  // Compute extra live hot rocks added to front.hotList during [startDt..buildDt).
  let extraLiveHot = null;
  if (tailHot) {
    for (let k = 0; k < tailHot.length; k++) {
      const idx = tailHot[k];
      if (idx < n) {
        const w = idx >>> 5;
        const bit = 1 << (idx & 31);
        if ((backHotBits[w] & bit) === 0) {
          if (packed[idx] >= 0) {
            if (newHotCount >= hotCap) {
              abortEpochIncrementalBuild(epoch);
              return false;
            }
            if (!extraLiveHot) extraLiveHot = [];
            extraLiveHot.push(idx);
            newHotCount++;
          }
        }
      }
    }
  }

  // Advance all non-hot front rocks [0..n) from t = epochStart to t = epochStart + dt.
  if (n > 0) {
    const o = pool._wasmOffsets;
    const stepEpochFn = pool.isDenseF32
      ? pool._wasmInst.exports.stepRocksEpochSimdF32
      : pool._wasmInst.exports.stepRocksEpochSimd;
    stepEpochFn(o.x, o.y, o.vx, o.vy, o.packed, n, eoFront.hotBits, epoch.dt | 0);
  }

  // Patch backHotBits & backHotInEpoch for mid-build hotifications & kills.
  if (tailHot) {
    for (let k = 0; k < tailHot.length; k++) {
      const idx = tailHot[k];
      if (idx < n) backHotBits[idx >>> 5] |= 1 << (idx & 31);
    }
  }
  if (inc.mutatedMap.size > 0) {
    for (const idx of inc.mutatedMap.keys()) {
      if (idx < n) backHotBits[idx >>> 5] |= 1 << (idx & 31);
    }
  }

  epoch.hotList.length = 0;
  for (let k = 0; k < baseHotCount; k++) {
    const rIdx = weBack.hotListOut[k];
    epoch.hotList.push(rIdx);
    weBack.hotInEpoch[k] = rIdx;
  }
  if (extraLiveHot) {
    let outK = baseHotCount;
    for (let k = 0; k < extraLiveHot.length; k++) {
      const rIdx = extraLiveHot[k];
      epoch.hotList.push(rIdx);
      weBack.hotInEpoch[outK++] = rIdx;
    }
  }

  // Atomically swap WASM front/back epoch buffers and update JS epoch descriptors.
  pool.swapWasmEpochBuffers();
  const activeWasmEpoch = pool._wasmEpoch;
  epoch.bucketRockIdx = activeWasmEpoch.bucketRockIdx;
  epoch.bucketProxy = activeWasmEpoch.bucketProxy;
  epoch.hotBits = activeWasmEpoch.hotBits;
  epoch.slabStart = activeWasmEpoch.slabStart;
  epoch.nonEmptyMask = activeWasmEpoch.nonEmptyMask;
  epoch.cellSlabMask = activeWasmEpoch.cellSlabMask;
  epoch.cellBounds = activeWasmEpoch.cellBounds;
  epoch.epochRockCount = n;
  epoch.actualMaxSpeed = inc.actualMaxSpeed;
  epoch.maxHalf = inc.maxHalf;
  epoch.horizon = inc.nextHorizon;
  epoch.dt = 0;
  epoch.active = true;
  epoch.useWasmTile32 = true;
  epoch._wasmPool = pool;
  epoch._wasmMemory = pool._wasmMemory;
  epoch._hotInCount = epoch.hotList.length;
  epoch._hotSyncLen = epoch.hotList.length;
  epoch._hotOverflow = false;

  inc.active = false;
  inc.ready = false;
  inc.aborted = false;
  inc.phase = 'idle';
  inc.sliceIdx = 0;
  inc.pass1Cursor = 0;
  inc.pass2Cursor = 0;
  inc.wasmMemory = null;
  inc.mutatedMap.clear();
  return true;
}

function bruteForceEpochFirstHit(pool, epoch, dt, qx, qy, entR, outermostFirst = false) {
  const len = pool.length;
  const epCount = epoch.epochRockCount;
  const xArr = pool.x;
  const yArr = pool.y;
  const vxArr = pool.vx;
  const vyArr = pool.vy;
  const packed = pool.packed;
  const hotBits = epoch.hotBits;
  const start = outermostFirst ? len - 1 : 0;
  const end = outermostFirst ? -1 : len;
  const step = outermostFirst ? -1 : 1;
  for (let j = start; j !== end; j += step) {
    const p = packed[j];
    if (p < 0) continue;
    const sz = unpackRockSize(p);
    let rx = xArr[j];
    let ry = yArr[j];
    if (dt > 0 && j < epCount && (hotBits[j >>> 5] & (1 << (j & 31))) === 0) {
      rx = wrapCpuX(rx + vxArr[j] * dt);
      ry = wrapCpuY(ry - vyArr[j] * dt, sz);
    }
    const dx = qx - (rx + sz * 0.5);
    const dy = qy - (ry - sz * 0.5);
    const r = entR + rockRadius(sz);
    if (dx * dx + dy * dy < r * r) return j;
  }
  return -1;
}

function bruteForceEpochAllHits(pool, epoch, dt, qx, qy, entR, outHits) {
  outHits.length = 0;
  const len = pool.length;
  const epCount = epoch.epochRockCount;
  const xArr = pool.x;
  const yArr = pool.y;
  const vxArr = pool.vx;
  const vyArr = pool.vy;
  const packed = pool.packed;
  const hotBits = epoch.hotBits;
  for (let j = 0; j < len; j++) {
    const p = packed[j];
    if (p < 0) continue;
    const sz = unpackRockSize(p);
    let rx = xArr[j];
    let ry = yArr[j];
    if (dt > 0 && j < epCount && (hotBits[j >>> 5] & (1 << (j & 31))) === 0) {
      rx = wrapCpuX(rx + vxArr[j] * dt);
      ry = wrapCpuY(ry - vyArr[j] * dt, sz);
    }
    const dx = qx - (rx + sz * 0.5);
    const dy = qy - (ry - sz * 0.5);
    const r = entR + rockRadius(sz);
    if (dx * dx + dy * dy < r * r) outHits.push(j);
  }
  return outHits;
}

export function queryEpochFirstHit(pool, epoch, dt, qx, qy, entR, outermostFirst = false) {
  if (epoch.useWasmTile32) {
    if (dt >= 0 && dt * epoch.actualMaxSpeed < 330 && syncEpochTile32Wasm(pool, epoch)) {
      const ws = pool._wasmScratch;
      const so = pool._wasmScratchOffsets;
      const eo = pool._wasmEpochOffsets;
      const o = pool._wasmOffsets;
      const qmI = ws.queryMetaI32;
      const qmF = ws.queryMetaF64;
      const maxDrift = Math.max(0, dt) * epoch.actualMaxSpeed;
      const maxHalf = epoch.maxHalf || 32;
      qmI[0] = dt | 0;
      qmI[1] = eo.hotBits;
      qmI[2] = eo.slabStart;
      qmI[3] = eo.bucketRockIdx;
      qmI[4] = eo.hotInEpoch;
      qmI[5] = epoch._hotInCount;
      qmI[6] = so.queryMask;
      qmI[7] = so.candCells;
      qmI[8] = eo.nonEmptyMask;
      qmI[22] = eo.cellBounds;
      qmI[23] = outermostFirst ? 1 : 0;
      qmI[24] = epoch.bucketProxy ? (eo.bucketProxy || 0) : 0;
      qmI[25] = pool.isDenseF32 ? 1 : 0;
      qmF[6] = qx;
      qmF[7] = qy;
      qmF[8] = entR;
      qmF[9] = MAX_ROCK_RADIUS + entR + maxDrift + 2;
      qmF[10] = Math.max(32, maxHalf + 2);
      return pool._wasmInst.exports.queryEpochFirstHitWasm(
        o.packed, o.x, o.y, o.vx, o.vy, epoch.epochRockCount, pool.length, so.queryMeta
      );
    }
    return bruteForceEpochFirstHit(pool, epoch, dt, qx, qy, entR, outermostFirst);
  }
  const mask = epoch.queryMask;
  mask.fill(0);
  const maxDrift = Math.max(0, dt) * epoch.actualMaxSpeed;
  const margin = MAX_ROCK_RADIUS + entR + maxDrift + 2;
  markCircleCells208(mask, qx, qy, margin, { toroidal: true, clampPad: 32 });

  const xArr = pool.x;
  const yArr = pool.y;
  const vxArr = pool.vx;
  const vyArr = pool.vy;
  const packed = pool.packed;
  const hotBits = epoch.hotBits;
  const cellStart = epoch.cellStart;
  const subStart = epoch.subStart;
  const bucketRockIdx = epoch.bucketRockIdx;
  const epochCount = epoch.epochRockCount;
  const cellMinCx0 = epoch.cellMinCx0;
  const cellMaxCx0 = epoch.cellMaxCx0;
  const cellMinCy0 = epoch.cellMinCy0;
  const cellMaxCy0 = epoch.cellMaxCy0;
  const cellMinVx = epoch.cellMinVx;
  const cellMaxVx = epoch.cellMaxVx;
  const cellMinVy = epoch.cellMinVy;
  const cellMaxVy = epoch.cellMaxVy;
  const cellMaxR = epoch.cellMaxR;
  const subMinCx0 = epoch.subMinCx0;
  const subMaxCx0 = epoch.subMaxCx0;
  const subMinCy0 = epoch.subMinCy0;
  const subMaxCy0 = epoch.subMaxCy0;
  const subMinVx = epoch.subMinVx;
  const subMaxVx = epoch.subMaxVx;
  const subMinVy = epoch.subMinVy;
  const subMaxVy = epoch.subMaxVy;
  const subMaxR = epoch.subMaxR;

  let bestIdx = outermostFirst ? -1 : epochCount;
  let found = false;

  const candSubs = epoch.candSubs;
  let nCand = 0;

  for (let w = 0; w < TEMPORAL_MASK_WORDS; w++) {
    let bits = mask[w] >>> 0;
    while (bits !== 0) {
      const lsb = bits & -bits;
      bits ^= lsb;
      const cell = (w << 5) + (31 - Math.clz32(lsb));
      if (cell >= TEMPORAL_GRID_CELLS) break;
      if (cellStart[cell] >= cellStart[cell + 1]) continue;
      const pad = entR + cellMaxR[cell] + 1.5;
      const xLo = cellMinCx0[cell] + dt * cellMinVx[cell] - pad;
      const xHi = cellMaxCx0[cell] + dt * cellMaxVx[cell] + pad;
      if (
        !(
          (qx >= xLo && qx <= xHi) ||
          (qx + VIRTUAL_WIDTH >= xLo && qx + VIRTUAL_WIDTH <= xHi) ||
          (qx - VIRTUAL_WIDTH >= xLo && qx - VIRTUAL_WIDTH <= xHi)
        )
      ) {
        continue;
      }
      const yLo = cellMinCy0[cell] - dt * cellMaxVy[cell] - pad;
      const yHi = cellMaxCy0[cell] - dt * cellMinVy[cell] + pad;
      if (
        !(
          (qy >= yLo && qy <= yHi) ||
          (qy + VIRTUAL_HEIGHT >= yLo && qy + VIRTUAL_HEIGHT <= yHi) ||
          (qy - VIRTUAL_HEIGHT >= yLo && qy - VIRTUAL_HEIGHT <= yHi)
        )
      ) {
        continue;
      }

      const sBase = cell << 4;
      for (let s = sBase; s < sBase + 16; s++) {
        const start = subStart[s];
        const end = subStart[s + 1];
        if (start >= end) continue;
        const spad = entR + subMaxR[s] + 1.5;
        const sxLo = subMinCx0[s] + dt * subMinVx[s] - spad;
        const sxHi = subMaxCx0[s] + dt * subMaxVx[s] + spad;
        if (
          !(
            (qx >= sxLo && qx <= sxHi) ||
            (qx + VIRTUAL_WIDTH >= sxLo && qx + VIRTUAL_WIDTH <= sxHi) ||
            (qx - VIRTUAL_WIDTH >= sxLo && qx - VIRTUAL_WIDTH <= sxHi)
          )
        ) {
          continue;
        }
        const syLo = subMinCy0[s] - dt * subMaxVy[s] - spad;
        const syHi = subMaxCy0[s] - dt * subMinVy[s] + spad;
        if (
          !(
            (qy >= syLo && qy <= syHi) ||
            (qy + VIRTUAL_HEIGHT >= syLo && qy + VIRTUAL_HEIGHT <= syHi) ||
            (qy - VIRTUAL_HEIGHT >= syLo && qy - VIRTUAL_HEIGHT <= syHi)
          )
        ) {
          continue;
        }
        candSubs[nCand++] = s;
      }
    }
  }

  if (outermostFirst) {
    // Sort candidate sub-cells by highest rockIdx descending so the outermost hit prunes the rest.
    for (let i = 1; i < nCand; i++) {
      const s = candSubs[i];
      const key = bucketRockIdx[subStart[s + 1] - 1];
      let j = i - 1;
      while (j >= 0 && bucketRockIdx[subStart[candSubs[j] + 1] - 1] < key) {
        candSubs[j + 1] = candSubs[j];
        j--;
      }
      candSubs[j + 1] = s;
    }

    for (let m = 0; m < nCand; m++) {
      const s = candSubs[m];
      const start = subStart[s];
      const end = subStart[s + 1];
      if (found && bucketRockIdx[end - 1] <= bestIdx) break;
      for (let k = end - 1; k >= start; k--) {
        const j = bucketRockIdx[k];
        if (j <= bestIdx) break;
        if ((hotBits[j >>> 5] & (1 << (j & 31))) !== 0) continue;
        const p = packed[j];
        if (p < 0) continue;

        const sc = (p >>> 20) & 3;
        const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
        let rx = xArr[j];
        let ry = yArr[j];
        if (dt > 0) {
          rx += vxArr[j] * dt;
          if (rx < -0.5) rx += VIRTUAL_WIDTH;
          else if (rx >= VIRTUAL_WIDTH - 0.5) rx -= VIRTUAL_WIDTH;
          if (rx < -0.5 || rx >= VIRTUAL_WIDTH - 0.5) {
            rx -= Math.floor((rx + 0.5) / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
          }
          ry -= vyArr[j] * dt;
          const top = ry - sz;
          if (top < -0.5) ry += VIRTUAL_HEIGHT;
          else if (top >= VIRTUAL_HEIGHT - 0.5) ry -= VIRTUAL_HEIGHT;
          if (ry - sz < -0.5 || ry - sz >= VIRTUAL_HEIGHT - 0.5) {
            ry -= Math.floor((ry - sz + 0.5) / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT;
          }
        }
        const dx = qx - (rx + sz * 0.5);
        const dy = qy - (ry - sz * 0.5);
        const r = entR + rockRadius(sz);
        if (dx * dx + dy * dy < r * r) {
          bestIdx = j;
          found = true;
          break;
        }
      }
    }
  } else {
    // Sort candidate sub-cells by lowest rockIdx (`bucketRockIdx[subStart[s]]`) ascending so the
    // earliest hit immediately prunes all remaining sub-cells in O(1) via exact early break.
    for (let i = 1; i < nCand; i++) {
      const s = candSubs[i];
      const key = bucketRockIdx[subStart[s]];
      let j = i - 1;
      while (j >= 0 && bucketRockIdx[subStart[candSubs[j]]] > key) {
        candSubs[j + 1] = candSubs[j];
        j--;
      }
      candSubs[j + 1] = s;
    }

    for (let m = 0; m < nCand; m++) {
      const s = candSubs[m];
      const start = subStart[s];
      if (found && bucketRockIdx[start] >= bestIdx) break;
      const end = subStart[s + 1];
      for (let k = start; k < end; k++) {
        const j = bucketRockIdx[k];
        if (j >= bestIdx) break;
        if ((hotBits[j >>> 5] & (1 << (j & 31))) !== 0) continue;
        const p = packed[j];
        if (p < 0) continue;

        const sc = (p >>> 20) & 3;
        const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
        let rx = xArr[j];
        let ry = yArr[j];
        if (dt > 0) {
          rx += vxArr[j] * dt;
          if (rx < -0.5) rx += VIRTUAL_WIDTH;
          else if (rx >= VIRTUAL_WIDTH - 0.5) rx -= VIRTUAL_WIDTH;
          if (rx < -0.5 || rx >= VIRTUAL_WIDTH - 0.5) {
            rx -= Math.floor((rx + 0.5) / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
          }
          ry -= vyArr[j] * dt;
          const top = ry - sz;
          if (top < -0.5) ry += VIRTUAL_HEIGHT;
          else if (top >= VIRTUAL_HEIGHT - 0.5) ry -= VIRTUAL_HEIGHT;
          if (ry - sz < -0.5 || ry - sz >= VIRTUAL_HEIGHT - 0.5) {
            ry -= Math.floor((ry - sz + 0.5) / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT;
          }
        }
        const dx = qx - (rx + sz * 0.5);
        const dy = qy - (ry - sz * 0.5);
        const r = entR + rockRadius(sz);
        if (dx * dx + dy * dy < r * r) {
          bestIdx = j;
          found = true;
          break;
        }
      }
    }
  }

  const hotList = epoch.hotList;
  const hotLen = hotList.length;
  for (let k = 0; k < hotLen; k++) {
    const j = hotList[k];
    if (found && (outermostFirst ? j <= bestIdx : j >= bestIdx)) continue;
    const p = packed[j];
    if (p < 0) continue;
    const sz = unpackRockSize(p);
    const dx = qx - (xArr[j] + sz * 0.5);
    const dy = qy - (yArr[j] - sz * 0.5);
    const r = entR + rockRadius(sz);
    if (dx * dx + dy * dy < r * r) {
      if (!found || (outermostFirst ? j > bestIdx : j < bestIdx)) {
        bestIdx = j;
        found = true;
      }
    }
  }

  return found ? bestIdx : -1;
}

export function queryEpochAllHits(pool, epoch, dt, qx, qy, entR, outHits) {
  outHits.length = 0;
  if (epoch.useWasmTile32) {
    if (dt >= 0 && dt * epoch.actualMaxSpeed < 330 && syncEpochTile32Wasm(pool, epoch)) {
      const ws = pool._wasmScratch;
      const so = pool._wasmScratchOffsets;
      const eo = pool._wasmEpochOffsets;
      const o = pool._wasmOffsets;
      const qmI = ws.queryMetaI32;
      const qmF = ws.queryMetaF64;
      const maxDrift = Math.max(0, dt) * epoch.actualMaxSpeed;
      const maxHalf = epoch.maxHalf || 32;
      qmI[0] = dt | 0;
      qmI[1] = eo.hotBits;
      qmI[2] = eo.slabStart;
      qmI[3] = eo.bucketRockIdx;
      qmI[4] = eo.hotInEpoch;
      qmI[5] = epoch._hotInCount;
      qmI[6] = so.queryMask;
      qmI[7] = so.candCells;
      qmI[8] = eo.nonEmptyMask;
      qmI[9] = so.hitsOut;
      qmI[10] = ws.hitsOut.length;
      qmI[11] = 0;
      qmI[22] = eo.cellBounds;
      qmI[24] = epoch.bucketProxy ? (eo.bucketProxy || 0) : 0;
      qmI[25] = pool.isDenseF32 ? 1 : 0;
      qmF[6] = qx;
      qmF[7] = qy;
      qmF[8] = entR;
      qmF[9] = MAX_ROCK_RADIUS + entR + maxDrift + 2;
      qmF[10] = Math.max(32, maxHalf + 2);
      const hitCount = pool._wasmInst.exports.queryEpochAllHitsWasm(
        o.packed, o.x, o.y, o.vx, o.vy, epoch.epochRockCount, pool.length, so.queryMeta
      );
      if (qmI[11] === 0) {
        if (hitCount === 0) return outHits;
        const hitsOut = ws.hitsOut;
        if (hitCount > 1) hitsOut.subarray(0, hitCount).sort();
        outHits.length = hitCount;
        for (let k = 0; k < hitCount; k++) outHits[k] = hitsOut[k];
        return outHits;
      }
    }
    return bruteForceEpochAllHits(pool, epoch, dt, qx, qy, entR, outHits);
  }
  const mask = epoch.queryMask;
  mask.fill(0);
  const maxDrift = Math.max(0, dt) * epoch.actualMaxSpeed;
  const margin = MAX_ROCK_RADIUS + entR + maxDrift + 2;
  markCircleCells208(mask, qx, qy, margin, { toroidal: true, clampPad: 32 });

  const xArr = pool.x;
  const yArr = pool.y;
  const vxArr = pool.vx;
  const vyArr = pool.vy;
  const packed = pool.packed;
  const hotBits = epoch.hotBits;
  const cellStart = epoch.cellStart;
  const subStart = epoch.subStart;
  const bucketRockIdx = epoch.bucketRockIdx;
  const cellMinCx0 = epoch.cellMinCx0;
  const cellMaxCx0 = epoch.cellMaxCx0;
  const cellMinCy0 = epoch.cellMinCy0;
  const cellMaxCy0 = epoch.cellMaxCy0;
  const cellMinVx = epoch.cellMinVx;
  const cellMaxVx = epoch.cellMaxVx;
  const cellMinVy = epoch.cellMinVy;
  const cellMaxVy = epoch.cellMaxVy;
  const cellMaxR = epoch.cellMaxR;
  const subMinCx0 = epoch.subMinCx0;
  const subMaxCx0 = epoch.subMaxCx0;
  const subMinCy0 = epoch.subMinCy0;
  const subMaxCy0 = epoch.subMaxCy0;
  const subMinVx = epoch.subMinVx;
  const subMaxVx = epoch.subMaxVx;
  const subMinVy = epoch.subMinVy;
  const subMaxVy = epoch.subMaxVy;
  const subMaxR = epoch.subMaxR;

  for (let w = 0; w < TEMPORAL_MASK_WORDS; w++) {
    let bits = mask[w] >>> 0;
    while (bits !== 0) {
      const lsb = bits & -bits;
      bits ^= lsb;
      const cell = (w << 5) + (31 - Math.clz32(lsb));
      if (cell >= TEMPORAL_GRID_CELLS) break;
      if (cellStart[cell] >= cellStart[cell + 1]) continue;
      const pad = entR + cellMaxR[cell] + 1.5;
      const xLo = cellMinCx0[cell] + dt * cellMinVx[cell] - pad;
      const xHi = cellMaxCx0[cell] + dt * cellMaxVx[cell] + pad;
      if (
        !(
          (qx >= xLo && qx <= xHi) ||
          (qx + VIRTUAL_WIDTH >= xLo && qx + VIRTUAL_WIDTH <= xHi) ||
          (qx - VIRTUAL_WIDTH >= xLo && qx - VIRTUAL_WIDTH <= xHi)
        )
      ) {
        continue;
      }
      const yLo = cellMinCy0[cell] - dt * cellMaxVy[cell] - pad;
      const yHi = cellMaxCy0[cell] - dt * cellMinVy[cell] + pad;
      if (
        !(
          (qy >= yLo && qy <= yHi) ||
          (qy + VIRTUAL_HEIGHT >= yLo && qy + VIRTUAL_HEIGHT <= yHi) ||
          (qy - VIRTUAL_HEIGHT >= yLo && qy - VIRTUAL_HEIGHT <= yHi)
        )
      ) {
        continue;
      }

      const sBase = cell << 4;
      for (let s = sBase; s < sBase + 16; s++) {
          const start = subStart[s];
          const end = subStart[s + 1];
          if (start >= end) continue;
          const spad = entR + subMaxR[s] + 1.5;
          const sxLo = subMinCx0[s] + dt * subMinVx[s] - spad;
          const sxHi = subMaxCx0[s] + dt * subMaxVx[s] + spad;
          if (
            !(
              (qx >= sxLo && qx <= sxHi) ||
              (qx + VIRTUAL_WIDTH >= sxLo && qx + VIRTUAL_WIDTH <= sxHi) ||
              (qx - VIRTUAL_WIDTH >= sxLo && qx - VIRTUAL_WIDTH <= sxHi)
            )
          ) {
            continue;
          }
          const syLo = subMinCy0[s] - dt * subMaxVy[s] - spad;
          const syHi = subMaxCy0[s] - dt * subMinVy[s] + spad;
          if (
            !(
              (qy >= syLo && qy <= syHi) ||
              (qy + VIRTUAL_HEIGHT >= syLo && qy + VIRTUAL_HEIGHT <= syHi) ||
              (qy - VIRTUAL_HEIGHT >= syLo && qy - VIRTUAL_HEIGHT <= syHi)
            )
          ) {
            continue;
          }
          for (let k = start; k < end; k++) {
            const j = bucketRockIdx[k];
            if ((hotBits[j >>> 5] & (1 << (j & 31))) !== 0) continue;
            const p = packed[j];
            if (p < 0) continue;

            const sc = (p >>> 20) & 3;
            const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
            let rx = xArr[j];
            let ry = yArr[j];
            if (dt > 0) {
              rx += vxArr[j] * dt;
              if (rx < -0.5) rx += VIRTUAL_WIDTH;
              else if (rx >= VIRTUAL_WIDTH - 0.5) rx -= VIRTUAL_WIDTH;
              if (rx < -0.5 || rx >= VIRTUAL_WIDTH - 0.5) {
                rx -= Math.floor((rx + 0.5) / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
              }
              ry -= vyArr[j] * dt;
              const top = ry - sz;
              if (top < -0.5) ry += VIRTUAL_HEIGHT;
              else if (top >= VIRTUAL_HEIGHT - 0.5) ry -= VIRTUAL_HEIGHT;
              if (ry - sz < -0.5 || ry - sz >= VIRTUAL_HEIGHT - 0.5) {
                ry -= Math.floor((ry - sz + 0.5) / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT;
              }
            }
            const dx = qx - (rx + sz * 0.5);
            const dy = qy - (ry - sz * 0.5);
            const r = entR + rockRadius(sz);
            if (dx * dx + dy * dy < r * r) {
              outHits.push(j);
            }
          }
      }
    }
  }

  const hotList = epoch.hotList;
  const hotLen = hotList.length;
  for (let k = 0; k < hotLen; k++) {
    const j = hotList[k];
    const p = packed[j];
    if (p < 0) continue;
    const sz = unpackRockSize(p);
    const dx = qx - (xArr[j] + sz * 0.5);
    const dy = qy - (yArr[j] - sz * 0.5);
    const r = entR + rockRadius(sz);
    if (dx * dx + dy * dy < r * r) {
      outHits.push(j);
    }
  }

  if (outHits.length > 1) outHits.sort((a, b) => a - b);
  return outHits;
}

export { DIR_COUNT, ROCK_TIERS };
