/*
 * WGSL compute/render shaders, packed sprite-atlas helpers, and deterministic CPU
 * reference oracle for the opt-in WebGPU Easy-Mode compute engine.
 *
 * Pure ES module with zero DOM/WebGPU global dependencies so Node unit tests can
 * verify shader bindings, carry-safe 64-bit counter reductions, rock-split math,
 * and double-buffered mapAsync sync state transitions headlessly.
 */

import {
  computeWaveRockCountBigInt,
} from './rock-reservoir.js';
export { computeWaveRockCountBigInt };
import {
  COS32,
  DEFAULTS,
  DIR_COUNT,
  ROCK_TIERS,
  ROCKSET_COUNT,
  SIN32,
  VIRTUAL_HEIGHT,
  VIRTUAL_WIDTH,
  wrapDir,
} from '../src/constants.js';
import {
  ROCK_INV_POS_SCALE,
  ROCK_POS_SCALE,
  ROCK_VEL_BIAS,
  ROCK_VEL_INV_SCALE,
  ROCK_VEL_SCALE,
  TEMPORAL_EPOCH_FAST,
  TEMPORAL_EPOCH_NORMAL,
  TEMPORAL_GRID_CELLS,
  TEMPORAL_GRID_COLS,
  TEMPORAL_GRID_ROWS,
  TEMPORAL_MASK_WORDS,
  TILE32_CELLS,
  TILE32_COLS,
  TILE32_MASK_WORDS,
  TILE32_ROWS,
  TILE32_SLABS,
  WGSL_ANALYTICAL_BALLISTICS_HELPERS,
  buildActiveCellMask208,
  buildActiveCellMask800,
  computeEpochInterval,
  computeEpochRockMaxSpeed,
  wrapX,
  wrapY,
} from '../src/spatial_ballistics.js';
import { packRockSetsRowMasks } from '../src/assets.js';

export {
  ROCK_INV_POS_SCALE,
  ROCK_POS_SCALE,
  ROCK_VEL_BIAS,
  ROCK_VEL_INV_SCALE,
  ROCK_VEL_SCALE,
  TEMPORAL_EPOCH_FAST,
  TEMPORAL_EPOCH_NORMAL,
  TEMPORAL_GRID_CELLS,
  TEMPORAL_GRID_COLS,
  TEMPORAL_GRID_ROWS,
  TEMPORAL_MASK_WORDS,
  TILE32_CELLS,
  TILE32_COLS,
  TILE32_MASK_WORDS,
  TILE32_ROWS,
  TILE32_SLABS,
  buildActiveCellMask208,
  buildActiveCellMask800,
  computeEpochInterval,
  computeEpochRockMaxSpeed,
  packRockSetsRowMasks,
  wrapX as wrapXJs,
  wrapY as wrapYJs,
};

export const ROCK_STRIDE_U32 = 2;
export const ROCK_STRIDE_BYTES = ROCK_STRIDE_U32 * 4; // 8 bytes (w0: qx16|qy16 @1/128px, w1: qvx11|qvy11|frame5|size2|spin2|dead1)
export const ROCK_DEAD_BIT = 0x80000000;
export const SHRAPNEL_STRIDE_F32 = 6;
export const SHRAPNEL_STRIDE_BYTES = SHRAPNEL_STRIDE_F32 * 4; // 24 bytes
export const COUNTERS_U32 = 16;
export const COUNTERS_BYTES = COUNTERS_U32 * 4; // 64 bytes (48B Counters + 16B SimState)
export const RENDER_GPU_STATE_BYTES = 32; // 8 x u32: tail_count, render_rocks, shrapnel_count, _pad, dead_bullet_mask[4]
export const MAX_GPU_BULLETS = 128;
export const BULLET_GRID_THRESHOLD = 16;
export const RENDER_STAR_U32_OFFSET = 16 + MAX_GPU_BULLETS * 8; // 1040 (4160 bytes)
export const RENDER_STAR_STRIDE_U32 = 4; // 16 bytes (x, y, rgba, _pad)
export const RENDER_UNIFORM_BYTES = (RENDER_STAR_U32_OFFSET + 100 * RENDER_STAR_STRIDE_U32) * 4; // 5760 bytes
export const BULLET_GRID_COLS = TILE32_COLS; // 32 (16px cells)
export const BULLET_GRID_ROWS = TILE32_ROWS; // 25 (16px cells)
export const BULLET_GRID_CELLS = TILE32_CELLS; // 800 cells (16x16 px)
export const STEP_UNIFORM_HEADER_U32S = 12;
export const STEP_EPOCH_META_U32_OFFSET = STEP_UNIFORM_HEADER_U32S; // 12 (epoch_dt, fast_rocks, max_half, flags)
export const STEP_EPOCH_MASK_U32_OFFSET = STEP_EPOCH_META_U32_OFFSET + 4; // 16 (28 u32 = 7 vec4, first 25 words = 32x25 row masks)
export const STEP_SHIP_VULN_U32_OFFSET = STEP_EPOCH_MASK_U32_OFFSET + 25; // 41 (active_cell_mask[6].y = ship_vulnerable in Non-EASY mode)
export const STEP_UNIFORM_BYTES = (STEP_EPOCH_MASK_U32_OFFSET + 28) * 4; // 176 bytes
export const STEP_UNIFORM_STRIDE = Math.ceil(STEP_UNIFORM_BYTES / 256) * 256; // 256 bytes (256B aligned)
export const STEP_BULLETS_U32_OFFSET = STEP_UNIFORM_HEADER_U32S + BULLET_GRID_CELLS * 4; // 3212 (legacy grid test helper offset)
export const BULLET_STEP_GRID_U32_OFFSET = MAX_GPU_BULLETS * 8; // 1024 (4096 bytes)
export const BULLET_STEP_UNIFORM_BYTES = (BULLET_STEP_GRID_U32_OFFSET + BULLET_GRID_CELLS * 4) * 4; // 16896 bytes
export const BULLET_STEP_UNIFORM_STRIDE = Math.ceil(BULLET_STEP_UNIFORM_BYTES / 256) * 256; // 16896 bytes
export const GPU_Z_SLABS = TILE32_SLABS; // 32
export const GPU_BUCKET_CELLS = TILE32_CELLS + 1; // 800 spatial cells + 1 fast-hot bucket (#800)
export const GPU_BUCKET_SLOTS = GPU_Z_SLABS * GPU_BUCKET_CELLS; // 25632 slots
export const GPU_CELL_SLAB_MASK_OFFSET = GPU_BUCKET_SLOTS + 1; // 25633 (per-cell 32-bit non-empty slab mask)
export const EPOCH_REBUILD_UNIFORM_STRIDE = 256;
export const EPOCH_REBUILD_UNIFORM_SLOTS = 4;
export const ACTIVE_RANGE_BYTES = 16;
export const BULLET_DEAD_TABLE_LEN = 1024;
export const GPU_SHRAPNEL_CAP = 16384;
export const MOBILE_GPU_SHRAPNEL_CAP = 2048;
export const GPU_FIREBALL_CAP = 512;
export const MOBILE_MAX_RENDER_ROCKS = 1536;
export const DESKTOP_MAX_RENDER_ROCKS = 8192;
export const COMPUTE_RASTER_THRESHOLD = 128;
export const DEFAULT_GPU_SYNC_TICKS = 10;
export const MOBILE_DEFAULT_GPU_SYNC_TICKS = 30;
export const MIN_GPU_SYNC_TICKS = 1;
export const MAX_GPU_SYNC_TICKS = 1000;
export const DEFAULT_GPU_SPEED = 1;
export const ALLOWED_GPU_SPEEDS = Object.freeze([1, 2, 4, 8, 16]);
export const MAX_GPU_SPEED = 16;

export function sanitizeGpuSpeed(value, fallback = DEFAULT_GPU_SPEED) {
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n)) return fallback;
  return ALLOWED_GPU_SPEEDS.includes(n) ? n : fallback;
}

export function writePackedRock8(u32, idx, x, y, vx, vy, size, frame, spin, dead = false) {
  const off = idx * ROCK_STRIDE_U32;
  const sz = size || 24;
  const wx = wrapX(x);
  let qx = Math.round(wx * ROCK_POS_SCALE);
  if (qx >= 64000) qx -= 64000;
  const wy = wrapY(y, sz);
  let qy = Math.round(wy * ROCK_POS_SCALE);
  const maxQy = (400 + sz) * 128;
  if (qy >= maxQy) qy -= 51200;
  u32[off] = ((qx & 0xFFFF) | ((qy & 0xFFFF) << 16)) >>> 0;

  const cx = Math.max(-24, Math.min(24, Number(vx) || 0));
  const cy = Math.max(-24, Math.min(24, Number(vy) || 0));
  const qvx = (Math.round(cx * ROCK_VEL_SCALE) + ROCK_VEL_BIAS) & 0x7FF;
  const qvy = (Math.round(cy * ROCK_VEL_SCALE) + ROCK_VEL_BIAS) & 0x7FF;
  const frBits = (Math.trunc(Number(frame) || 1) - 1) & 31;
  const szCode = sz === 64 ? 3 : (sz === 48 ? 2 : (sz === 32 ? 1 : 0));
  const spCode = spin < 0 ? 0 : (spin === 0 ? 1 : 2);
  const deadBit = dead ? ROCK_DEAD_BIT : 0;
  u32[off + 1] =
    (qvx | (qvy << 11) | (frBits << 22) | (szCode << 27) | (spCode << 29) | deadBit) >>> 0;
}

export function readPackedRock8(u32, idx) {
  const off = idx * ROCK_STRIDE_U32;
  const w0 = u32[off] >>> 0;
  const w1 = u32[off + 1] >>> 0;
  const szCode = (w1 >>> 27) & 3;
  return {
    x: (w0 & 0xFFFF) * ROCK_INV_POS_SCALE,
    y: ((w0 >>> 16) & 0xFFFF) * ROCK_INV_POS_SCALE,
    vx: ((w1 & 0x7FF) - ROCK_VEL_BIAS) * ROCK_VEL_INV_SCALE,
    vy: (((w1 >>> 11) & 0x7FF) - ROCK_VEL_BIAS) * ROCK_VEL_INV_SCALE,
    size: szCode === 3 ? 64 : (szCode === 2 ? 48 : (szCode === 1 ? 32 : 24)),
    frame: ((w1 >>> 22) & 31) + 1,
    spin: ((w1 >>> 29) & 3) - 1,
    dead: (w1 & ROCK_DEAD_BIT) !== 0,
  };
}

export function buildBulletBitmaskGrid(bullets, start, bcount, outU32, gridOffsetU32, maxHalf = 32) {
  outU32.fill(0, gridOffsetU32, gridOffsetU32 + BULLET_GRID_CELLS * 4);
  const count = Math.min(bcount | 0, MAX_GPU_BULLETS);
  const reach = (maxHalf <= 12 ? 11 : (maxHalf <= 16 ? 14 : (maxHalf <= 24 ? 21 : 28))) + 3.5;
  for (let b = 0; b < count; b++) {
    const bul = bullets[start + b];
    if (!bul || !bul._gpuId || bul.dead) continue;
    const bcx = bul.x + 4;
    const bcy = bul.y - 4;
    const gx0 = Math.max(0, Math.min(BULLET_GRID_COLS - 1, Math.floor((bcx - reach) / 16)));
    const gx1 = Math.max(0, Math.min(BULLET_GRID_COLS - 1, Math.floor((bcx + reach) / 16)));
    const gy0 = Math.max(0, Math.min(BULLET_GRID_ROWS - 1, Math.floor((bcy - reach) / 16)));
    const gy1 = Math.max(0, Math.min(BULLET_GRID_ROWS - 1, Math.floor((bcy + reach) / 16)));
    const word = b >> 5;
    const bit = (1 << (b & 31)) >>> 0;
    for (let gy = gy0; gy <= gy1; gy++) {
      const rowBase = gridOffsetU32 + gy * BULLET_GRID_COLS * 4;
      for (let gx = gx0; gx <= gx1; gx++) {
        const cellIdx = rowBase + gx * 4 + word;
        outU32[cellIdx] = (outU32[cellIdx] | bit) >>> 0;
      }
    }
  }
}

export const EASY_ATLAS_W = 1024;
export const EASY_ATLAS_H = 2328;
const ROCKSET_STRIDE_H = 280; // 128 (64px) + 96 (48px) + 32 (32px) + 24 (24px)
const SHIP_Y_OFFSET = ROCKSET_COUNT * ROCKSET_STRIDE_H; // 2240
const SHIELD_Y_OFFSET = SHIP_Y_OFFSET + 32; // 2272
const MISC_Y_OFFSET = SHIELD_Y_OFFSET + 32; // 2304
export const FIREBALL_ATLAS_X = 128;

export function sanitizeSyncTicks(value, fallback = DEFAULT_GPU_SYNC_TICKS) {
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n)) return fallback;
  return Math.max(MIN_GPU_SYNC_TICKS, Math.min(MAX_GPU_SYNC_TICKS, n));
}

export function computeWaveRockCount(waveNum) {
  const w = Math.max(1, Math.trunc(Number(waveNum) || 1));
  let count = Math.trunc(w / 2) + 3;
  if (w % 4 === 0) count *= 5;
  return count;
}

function writeIndexedSprite(dst, atlasW, sprite, dstX, dstY, palette) {
  if (!sprite) return;
  const sw = sprite.width;
  const sh = sprite.height;
  const px = sprite.pixels;
  for (let row = 0; row < sh; row++) {
    const srcOff = row * sw;
    const outRow = (dstY + row) * atlasW + dstX;
    for (let col = 0; col < sw; col++) {
      const idx = px[srcOff + col];
      if (idx === 0) continue;
      const pOff = idx * 4;
      const dOff = (outRow + col) * 4;
      dst[dOff] = palette[pOff];
      dst[dOff + 1] = palette[pOff + 1];
      dst[dOff + 2] = palette[pOff + 2];
      dst[dOff + 3] = 255;
    }
  }
}

export function getRockAtlasRect(rockSetIndex, size, frame) {
  const rs = ((rockSetIndex % ROCKSET_COUNT) + ROCKSET_COUNT) % ROCKSET_COUNT;
  const f = (((frame - 1) % DIR_COUNT) + DIR_COUNT) % DIR_COUNT;
  const base = rs * ROCKSET_STRIDE_H;
  if (size === 64) {
    return { x: (f & 15) * 64, y: base + (f >> 4) * 64, w: 64, h: 64 };
  }
  if (size === 48) {
    return { x: (f & 15) * 48, y: base + 128 + (f >> 4) * 48, w: 48, h: 48 };
  }
  if (size === 32) {
    return { x: f * 32, y: base + 224, w: 32, h: 32 };
  }
  return { x: f * 24, y: base + 256, w: 24, h: 24 };
}

export function packEasySpriteAtlasRgba(assets) {
  const data = new Uint8Array(EASY_ATLAS_W * EASY_ATLAS_H * 4);
  const palette = assets.palette;

  for (let rs = 0; rs < ROCKSET_COUNT; rs++) {
    const set = assets.rockSets[rs];
    if (!set) continue;
    for (const size of [64, 48, 32, 24]) {
      const frames = set[size];
      if (!frames) continue;
      for (let f = 1; f <= DIR_COUNT; f++) {
        const rect = getRockAtlasRect(rs, size, f);
        writeIndexedSprite(data, EASY_ATLAS_W, frames[f], rect.x, rect.y, palette);
      }
    }
  }

  for (let d = 1; d <= DIR_COUNT; d++) {
    writeIndexedSprite(data, EASY_ATLAS_W, assets.ship?.[d], (d - 1) * 32, SHIP_Y_OFFSET, palette);
    writeIndexedSprite(data, EASY_ATLAS_W, assets.shipShield?.[d], (d - 1) * 32, SHIELD_Y_OFFSET, palette);
  }

  writeIndexedSprite(data, EASY_ATLAS_W, assets.bullets?.[1], 0, MISC_Y_OFFSET, palette);
  for (let f = 1; f <= DEFAULTS.particleFrames; f++) {
    writeIndexedSprite(data, EASY_ATLAS_W, assets.shrapnel?.[f], 16 + (f - 1) * 2, MISC_Y_OFFSET, palette);
    writeIndexedSprite(data, EASY_ATLAS_W, assets.thrust?.[f], 64 + (f - 1) * 2, MISC_Y_OFFSET, palette);
  }
  for (let f = 1; f <= DEFAULTS.fireballFrames; f++) {
    writeIndexedSprite(
      data,
      EASY_ATLAS_W,
      assets.fireballs?.[f],
      FIREBALL_ATLAS_X + (f - 1) * DEFAULTS.fireballSize,
      MISC_Y_OFFSET,
      palette
    );
  }

  return { data, width: EASY_ATLAS_W, height: EASY_ATLAS_H };
}

// ---------------------------------------------------------------------------
// WGSL Compute + Render Shaders
// ---------------------------------------------------------------------------

const WGSL_ROCK_PACK_HELPERS = /* wgsl */ `
const FIELD_W: f32 = 500.0;
const FIELD_H: f32 = 400.0;
const ROCK_DEAD_BIT: u32 = 0x80000000u;
const POS_SCALE: f32 = 128.0;
const INV_POS_SCALE: f32 = 1.0 / 128.0;
const VEL_SCALE: f32 = 32.0;
const INV_VEL_SCALE: f32 = 1.0 / 32.0;
const VEL_BIAS: i32 = 1024;
const BULLET_GRID_COLS: i32 = ${BULLET_GRID_COLS};
const BULLET_GRID_ROWS: i32 = ${BULLET_GRID_ROWS};

struct Rock {
  w0: u32, // qx16 (0..15, 1/128 px) | (qy16 << 16) (16..31, 1/128 px)
  w1: u32, // qvx11 (0..10) | (qvy11 << 11) | (frame5 << 22) | (size2 << 27) | (spin2 << 29) | dead1 (31)
};

fn wrap_x(x: f32) -> f32 {
  return x - floor(x / FIELD_W) * FIELD_W;
}

fn wrap_y(y: f32, fsize: f32) -> f32 {
  let top = y - fsize;
  return top - floor(top / FIELD_H) * FIELD_H + fsize;
}

fn pack_rock(x: f32, y: f32, vx: f32, vy: f32, size: u32, frame: u32, spin: i32, dead: bool) -> Rock {
  let wx = wrap_x(x);
  var qx = u32(round(wx * POS_SCALE));
  if (qx >= 64000u) { qx -= 64000u; }
  let wy = wrap_y(y, f32(size));
  var qy = u32(round(wy * POS_SCALE));
  let max_qy = (400u + size) * 128u;
  if (qy >= max_qy) { qy -= 51200u; }
  let w0 = (qx & 0xFFFFu) | ((qy & 0xFFFFu) << 16u);

  let cx = clamp(vx, -24.0, 24.0);
  let cy = clamp(vy, -24.0, 24.0);
  let qvx = u32(i32(round(cx * VEL_SCALE)) + VEL_BIAS) & 0x7FFu;
  let qvy = u32(i32(round(cy * VEL_SCALE)) + VEL_BIAS) & 0x7FFu;
  let fr_bits = (frame - 1u) & 31u;
  let sz_code = select(0u, select(1u, select(2u, 3u, size == 64u), size == 48u), size >= 32u);
  let sp_code = select(1u, select(2u, 0u, spin < 0), spin != 0);
  let dead_bit = select(0u, ROCK_DEAD_BIT, dead);
  let w1 = qvx | (qvy << 11u) | (fr_bits << 22u) | (sz_code << 27u) | (sp_code << 29u) | dead_bit;
  return Rock(w0, w1);
}

fn unpack_x(w0: u32) -> f32 {
  return f32(w0 & 0xFFFFu) * INV_POS_SCALE;
}

fn unpack_y(w0: u32) -> f32 {
  return f32((w0 >> 16u) & 0xFFFFu) * INV_POS_SCALE;
}

fn unpack_vx(w1: u32) -> f32 {
  return f32(i32(w1 & 0x7FFu) - VEL_BIAS) * INV_VEL_SCALE;
}

fn unpack_vy(w1: u32) -> f32 {
  return f32(i32((w1 >> 11u) & 0x7FFu) - VEL_BIAS) * INV_VEL_SCALE;
}

fn unpack_frame(w1: u32) -> u32 {
  return ((w1 >> 22u) & 31u) + 1u;
}

fn unpack_size(w1: u32) -> u32 {
  let c = (w1 >> 27u) & 3u;
  if (c == 3u) { return 64u; }
  if (c == 2u) { return 48u; }
  if (c == 1u) { return 32u; }
  return 24u;
}

fn unpack_spin(w1: u32) -> i32 {
  return i32((w1 >> 29u) & 3u) - 1;
}

fn rock_is_dead(w1: u32) -> bool {
  return (w1 & ROCK_DEAD_BIT) != 0u;
}

${WGSL_ANALYTICAL_BALLISTICS_HELPERS}
`;

const WGSL_SIM_STRUCTS = /* wgsl */ `
const GPU_Z_SLABS_U: u32 = ${GPU_Z_SLABS}u;
const GPU_BUCKET_CELLS_U: u32 = ${GPU_BUCKET_CELLS}u;
const GPU_BUCKET_SLOTS_U: u32 = ${GPU_BUCKET_SLOTS}u;
const GPU_CELL_SLAB_MASK_OFFSET_U: u32 = ${GPU_CELL_SLAB_MASK_OFFSET}u;
const GPU_FIREBALL_CAP_U: u32 = ${GPU_FIREBALL_CAP}u;
const BULLET_GRID_THRESHOLD_U: u32 = ${BULLET_GRID_THRESHOLD}u;

struct SimState {
  dead_count: u32,
  tail_count: u32,
  snap_tail: u32,
  epoch_rock_count: u32,
};

struct AtomicSimState {
  dead_count: atomic<u32>,
  tail_count: atomic<u32>,
  snap_tail: u32,
  epoch_rock_count: u32,
};

struct DispatchArgs {
  x: u32,
  y: u32,
  z: u32,
  max_rocks: u32,
  max_render_rocks: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

struct ActiveDispatchArgs {
  x: u32,
  y: u32,
  z: u32,
  active_count: u32,
  range_count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

struct EpochRebuildUniforms {
  prev_dt: u32,
  fast_rocks: u32,
  max_rocks: u32,
  _pad0: u32,
  max_speed: f32,
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
};

struct BulletUniform {
  pos_vel: vec4<f32>, // x, y, vx, vy
  info: vec4<u32>,    // id, enabled, 0, 0
};

struct StepUniforms {
  ship_cx: f32,
  ship_cy: f32,
  ship_vx: f32,
  ship_vy: f32,
  shield_active: u32,
  destructo_shield: u32,
  repulsor_shield: u32,
  bullet_count: u32,
  tick: u32,
  max_rocks: u32,
  shrapnel_enabled: u32,
  shrapnel_cap: u32,
  epoch_dt: u32,
  fast_rocks: u32,
  max_half_px: u32,
  fireball_enabled: u32,
  active_cell_mask: array<vec4<u32>, 7>,
};

struct BulletStepUniforms {
  bullets: array<BulletUniform, 128>,
  bullet_grid: array<vec4<u32>, ${BULLET_GRID_CELLS}>,
};
`;

const WGSL_RENDER_UNIFORMS_STRUCT = /* wgsl */ `
struct BulletUniformR {
  pos_vel: vec4<f32>,
  info: vec4<u32>,
};

struct StarUniformR {
  x: f32,
  y: f32,
  rgba: u32,
  _pad: u32,
};

struct RenderUniforms {
  rock_set_index: u32,
  bullet_count: u32,
  shrapnel_cap: u32,
  tick: u32,
  draw_stars: u32,
  draw_shrapnel: u32,
  ship_dir: u32,
  ship_shield: u32,
  ship_x: f32,
  ship_y: f32,
  epoch_dt: u32,
  fast_rocks: u32,
  max_half_px: u32,
  draw_fireball: u32,
  _pad_r1: u32,
  _pad_r2: u32,
  bullets: array<BulletUniformR, 128>,
  stars: array<StarUniformR, 100>,
};
`;

export const PREPARE_DISPATCH_WGSL = /* wgsl */ `
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read_write> simState: SimState;
@group(0) @binding(1) var<storage, read_write> dispatchArgs: DispatchArgs;

@compute @workgroup_size(1)
fn main() {
  let tail = min(simState.tail_count, dispatchArgs.max_rocks);
  simState.tail_count = tail;
  simState.snap_tail = tail;
  simState.dead_count = min(simState.dead_count, tail);
  let total_wgs = (tail + 255u) / 256u;
  let wx = min(total_wgs, 65535u);
  let safe_wx = max(wx, 1u);
  dispatchArgs.x = wx;
  dispatchArgs.y = select(0u, (total_wgs + safe_wx - 1u) / safe_wx, total_wgs > 0u);
  dispatchArgs.z = 1u;
}
`;

export const REBASE_COMPACT_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> rocksIn: array<Rock>;
@group(0) @binding(1) var<storage, read_write> rocksOut: array<Rock>;
@group(0) @binding(2) var<storage, read> srcState: SimState;
@group(0) @binding(3) var<storage, read_write> dstState: AtomicSimState;
@group(0) @binding(4) var<storage, read> dispatchArgs: DispatchArgs;
@group(0) @binding(5) var<uniform> epochParams: EpochRebuildUniforms;

var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_base: u32;

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(global_invocation_id) gid_v: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let lid = lid_v.x;
  let idx = gid_v.y * (nwg.x * 256u) + gid_v.x;
  let snap = srcState.snap_tail;
  var r = Rock(0u, ROCK_DEAD_BIT);
  var keep = false;
  if (idx < snap) {
    r = rocksIn[idx];
    keep = !rock_is_dead(r.w1);
  }

  wg_scan[lid] = select(0u, 1u, keep);
  workgroupBarrier();

  for (var offset = 1u; offset < 256u; offset <<= 1u) {
    let val = select(0u, wg_scan[lid - offset], lid >= offset);
    workgroupBarrier();
    wg_scan[lid] += val;
    workgroupBarrier();
  }

  if (lid == 255u) {
    let wg_total = wg_scan[255u];
    wg_base = select(0u, atomicAdd(&dstState.tail_count, wg_total), wg_total > 0u);
  }
  workgroupBarrier();

  if (keep) {
    let out_idx = wg_base + wg_scan[lid] - 1u;
    if (out_idx < dispatchArgs.max_rocks) {
      if (epochParams.prev_dt == 0u) {
        rocksOut[out_idx] = r;
      } else {
        rocksOut[out_idx] = rebase_rock(r, epochParams.prev_dt);
      }
    }
  }
}
`;

export const COUNT_BUCKETS_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> rocks: array<Rock>;
@group(0) @binding(1) var<storage, read> srcState: SimState;
@group(0) @binding(2) var<storage, read> dispatchArgs: DispatchArgs;
@group(0) @binding(3) var<storage, read_write> slabCellCounts: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> epochParams: EpochRebuildUniforms;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid_v: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let idx = gid_v.y * (nwg.x * 256u) + gid_v.x;
  let snap = min(srcState.snap_tail, dispatchArgs.max_rocks);
  if (idx >= snap) {
    return;
  }
  let r = rocks[idx];
  if (rock_is_dead(r.w1)) {
    return;
  }
  let slab_sz = max((snap + GPU_Z_SLABS_U - 1u) / GPU_Z_SLABS_U, 1u);
  let slab = min(idx / slab_sz, GPU_Z_SLABS_U - 1u);
  let vx = unpack_vx(r.w1);
  let vy = unpack_vy(r.w1);
  var cell: u32 = TILE32_CELLS_U;
  if (abs(vx) <= epochParams.max_speed && abs(vy) <= epochParams.max_speed) {
    cell = rock_cell_800_u32(unpack_x(r.w0), unpack_y(r.w0), f32(unpack_size(r.w1)));
  }
  atomicAdd(&slabCellCounts[slab * GPU_BUCKET_CELLS_U + cell], 1u);
}
`;

export const PREFIX_SUM_BUCKETS_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> slabCellCounts: array<u32>;
@group(0) @binding(1) var<storage, read_write> slabCellStart: array<u32>;
@group(0) @binding(2) var<storage, read_write> slabCellWrite: array<u32>;
@group(0) @binding(3) var<storage, read_write> simState: SimState;

var<workgroup> wg_scan: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let i0 = lid * 101u;
  let i1 = min(i0 + 101u, GPU_BUCKET_SLOTS_U);
  var local_sum: u32 = 0u;
  for (var i: u32 = i0; i < i1; i = i + 1u) {
    local_sum += slabCellCounts[i];
  }
  wg_scan[lid] = local_sum;
  workgroupBarrier();

  for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
    let val = select(0u, wg_scan[lid - offset], lid >= offset);
    workgroupBarrier();
    wg_scan[lid] += val;
    workgroupBarrier();
  }

  var prefix = wg_scan[lid] - local_sum;
  for (var i: u32 = i0; i < i1; i = i + 1u) {
    let c = slabCellCounts[i];
    slabCellStart[i] = prefix;
    slabCellWrite[i] = prefix;
    prefix += c;
  }

  if (lid == 255u) {
    slabCellStart[GPU_BUCKET_SLOTS_U] = prefix;
    simState.epoch_rock_count = simState.snap_tail;
  }

  for (var c: u32 = lid; c < GPU_BUCKET_CELLS_U; c += 256u) {
    var mask: u32 = 0u;
    for (var s: u32 = 0u; s < GPU_Z_SLABS_U; s = s + 1u) {
      if (slabCellCounts[s * GPU_BUCKET_CELLS_U + c] > 0u) {
        mask |= (1u << s);
      }
    }
    slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + c] = mask;
  }
}
`;

export const SCATTER_BUCKETS_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> rocks: array<Rock>;
@group(0) @binding(1) var<storage, read> srcState: SimState;
@group(0) @binding(2) var<storage, read> dispatchArgs: DispatchArgs;
@group(0) @binding(3) var<storage, read_write> slabCellWrite: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> bucketRockIds: array<u32>;
@group(0) @binding(5) var<uniform> epochParams: EpochRebuildUniforms;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid_v: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let idx = gid_v.y * (nwg.x * 256u) + gid_v.x;
  let snap = min(srcState.snap_tail, dispatchArgs.max_rocks);
  if (idx >= snap) {
    return;
  }
  let r = rocks[idx];
  if (rock_is_dead(r.w1)) {
    return;
  }
  let slab_sz = max((snap + GPU_Z_SLABS_U - 1u) / GPU_Z_SLABS_U, 1u);
  let slab = min(idx / slab_sz, GPU_Z_SLABS_U - 1u);
  let vx = unpack_vx(r.w1);
  let vy = unpack_vy(r.w1);
  var cell: u32 = TILE32_CELLS_U;
  if (abs(vx) <= epochParams.max_speed && abs(vy) <= epochParams.max_speed) {
    cell = rock_cell_800_u32(unpack_x(r.w0), unpack_y(r.w0), f32(unpack_size(r.w1)));
  }
  let out_pos = atomicAdd(&slabCellWrite[slab * GPU_BUCKET_CELLS_U + cell], 1u);
  if (out_pos < dispatchArgs.max_rocks) {
    bucketRockIds[out_pos] = idx;
  }
}
`;

export const BUILD_ACTIVE_PREP_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> simState: SimState;
@group(0) @binding(1) var<storage, read> slabCellStart: array<u32>;
@group(0) @binding(2) var<storage, read_write> activeRanges: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> activeDispatchArgs: ActiveDispatchArgs;
@group(0) @binding(4) var<uniform> uniforms: StepUniforms;
@group(0) @binding(5) var<storage, read_write> bulletWinner: array<atomic<u32>, 128>;

var<workgroup> wg_r_scan: array<u32, 256>;
var<workgroup> wg_c_scan: array<u32, 256>;

fn is_bucket_active_800(cell: u32) -> bool {
  if (cell >= TILE32_CELLS_U) {
    return true;
  }
  let gy = cell >> 5u;
  let gx = cell & 31u;
  let vec = uniforms.active_cell_mask[gy >> 2u];
  var m: u32 = vec.x;
  let lane = gy & 3u;
  if (lane == 1u) { m = vec.y; }
  else if (lane == 2u) { m = vec.z; }
  else if (lane == 3u) { m = vec.w; }
  return (m & (1u << gx)) != 0u;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  if (lid < 128u) {
    atomicStore(&bulletWinner[lid], 0u);
  }
  let total_cells: u32 = GPU_BUCKET_CELLS_U + 1u; // 802 (0..800 spatial+hot, 801=hotTail)
  let tail = min(simState.tail_count, uniforms.max_rocks);
  let ep = min(simState.epoch_rock_count, tail);
  let i0 = lid * 4u;
  let i1 = min(i0 + 4u, total_cells);

  var local_ranges: u32 = 0u;
  var local_rocks: u32 = 0u;
  for (var i: u32 = i0; i < i1; i = i + 1u) {
    if (i < GPU_BUCKET_CELLS_U) {
      if (is_bucket_active_800(i)) {
        var smask = slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + i];
        while (smask != 0u) {
          let slab = countTrailingZeros(smask);
          smask &= smask - 1u;
          let slot = slab * GPU_BUCKET_CELLS_U + i;
          let s0 = slabCellStart[slot];
          let s1 = slabCellStart[slot + 1u];
          if (s1 > s0) {
            local_ranges += 1u;
            local_rocks += s1 - s0;
          }
        }
      }
    } else if (tail > ep) {
      local_ranges += 1u;
      local_rocks += tail - ep;
    }
  }

  wg_r_scan[lid] = local_ranges;
  wg_c_scan[lid] = local_rocks;
  workgroupBarrier();

  for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
    let vr = select(0u, wg_r_scan[lid - offset], lid >= offset);
    let vc = select(0u, wg_c_scan[lid - offset], lid >= offset);
    workgroupBarrier();
    wg_r_scan[lid] += vr;
    wg_c_scan[lid] += vc;
    workgroupBarrier();
  }

  var cur_r = wg_r_scan[lid] - local_ranges;
  var cur_c = wg_c_scan[lid] - local_rocks;

  if (lid == 255u) {
    let total_active = wg_c_scan[255u];
    let range_count = wg_r_scan[255u];
    let total_wgs = (total_active + 255u) / 256u;
    let wx = min(total_wgs, 65535u);
    let safe_wx = max(wx, 1u);
    activeDispatchArgs.x = wx;
    activeDispatchArgs.y = select(0u, (total_wgs + safe_wx - 1u) / safe_wx, total_wgs > 0u);
    activeDispatchArgs.z = 1u;
    activeDispatchArgs.active_count = total_active;
    activeDispatchArgs.range_count = range_count;
  }

  for (var i: u32 = i0; i < i1; i = i + 1u) {
    if (i < GPU_BUCKET_CELLS_U) {
      if (is_bucket_active_800(i)) {
        var smask = slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + i];
        while (smask != 0u) {
          let slab = countTrailingZeros(smask);
          smask &= smask - 1u;
          let slot = slab * GPU_BUCKET_CELLS_U + i;
          let s0 = slabCellStart[slot];
          let s1 = slabCellStart[slot + 1u];
          if (s1 > s0) {
            let cnt = s1 - s0;
            activeRanges[cur_r] = vec4<u32>(s0, cnt, cur_c, 0u);
            cur_r += 1u;
            cur_c += cnt;
          }
        }
      }
    } else if (tail > ep) {
      let cnt = tail - ep;
      activeRanges[cur_r] = vec4<u32>(ep, cnt, cur_c, 1u);
      cur_r += 1u;
      cur_c += cnt;
    }
  }
}
`;

export const FIND_BULLET_WINNERS_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<uniform> uniforms: StepUniforms;
@group(0) @binding(1) var<storage, read> rocks: array<Rock>;
@group(0) @binding(2) var<storage, read> activeRanges: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> activeDispatchArgs: ActiveDispatchArgs;
@group(0) @binding(4) var<storage, read> bucketRockIds: array<u32>;
@group(0) @binding(5) var<storage, read_write> bulletDeadId: array<atomic<u32>, 1152>;

@group(1) @binding(0) var<uniform> bulletData: BulletStepUniforms;

fn tier_radius(size: u32) -> f32 {
  if (size == 64u) { return 28.0; }
  if (size == 48u) { return 21.0; }
  if (size == 32u) { return 14.0; }
  return 11.0;
}

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid_v: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let t_idx = gid_v.y * (nwg.x * 256u) + gid_v.x;
  let active_total = activeDispatchArgs.active_count;
  if (t_idx >= active_total || activeDispatchArgs.range_count == 0u) {
    return;
  }
  let bcount = min(uniforms.bullet_count, 128u);
  if (bcount == 0u) {
    return;
  }

  var lo: u32 = 0u;
  var hi: u32 = activeDispatchArgs.range_count;
  while (lo + 1u < hi) {
    let mid = (lo + hi) >> 1u;
    if (activeRanges[mid].z <= t_idx) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  let rng = activeRanges[lo];
  let src_idx = rng.x + (t_idx - rng.z);
  let idx = select(bucketRockIds[src_idx], src_idx, rng.w != 0u);
  let raw = rocks[idx];
  if (rock_is_dead(raw.w1)) {
    return;
  }

  let pf = eval_rock_pos_frame(raw, uniforms.epoch_dt);
  let fsize = pf.w;
  let half = fsize * 0.5;
  let rcx = pf.x + half;
  let rcy = pf.y - half;
  let rad = tier_radius(u32(fsize));

  // Rocks killed by Destructo Shield do not consume player bullets.
  if (uniforms.shield_active != 0u && uniforms.destructo_shield != 0u) {
    let sdx = rcx - uniforms.ship_cx;
    let sdy = rcy - uniforms.ship_cy;
    let srad = 15.0 + rad;
    if (sdx * sdx + sdy * sdy <= srad * srad) {
      return;
    }
  }

  let brad = 3.0 + rad;
  let brad2 = brad * brad;
  let winner_val = idx + 1u;

  if (bcount <= BULLET_GRID_THRESHOLD_U) {
    for (var b: u32 = 0u; b < bcount; b = b + 1u) {
      let bul = bulletData.bullets[b];
      let bid = bul.info.x;
      if (bid == 0u || bul.info.y == 0u) { continue; }
      if (atomicLoad(&bulletDeadId[bid & 1023u]) == bid) { continue; }
      let bpos = bul.pos_vel;
      let dx = rcx - (bpos.x + 4.0);
      let dy = rcy - (bpos.y - 4.0);
      if (dx * dx + dy * dy <= brad2) {
        atomicMax(&bulletDeadId[1024u + b], winner_val);
      }
    }
    return;
  }

  let gx = clamp(i32(floor(rcx * (1.0 / 16.0))), 0, BULLET_GRID_COLS - 1);
  let gy = clamp(i32(floor(rcy * (1.0 / 16.0))), 0, BULLET_GRID_ROWS - 1);
  let gmask = bulletData.bullet_grid[u32(gy) * u32(BULLET_GRID_COLS) + u32(gx)];
  if ((gmask.x | gmask.y | gmask.z | gmask.w) == 0u) {
    return;
  }

  for (var w: u32 = 0u; w < 4u; w = w + 1u) {
    var bits = gmask[w];
    while (bits != 0u) {
      let tz = countTrailingZeros(bits);
      bits &= bits - 1u;
      let b = (w << 5u) | tz;
      if (b >= bcount) { continue; }
      let bul = bulletData.bullets[b];
      let bid = bul.info.x;
      if (bid == 0u || bul.info.y == 0u) { continue; }
      if (atomicLoad(&bulletDeadId[bid & 1023u]) == bid) { continue; }
      let bpos = bul.pos_vel;
      let dx = rcx - (bpos.x + 4.0);
      let dy = rcy - (bpos.y - 4.0);
      if (dx * dx + dy * dy <= brad2) {
        atomicMax(&bulletDeadId[1024u + b], winner_val);
      }
    }
  }
}
`;

export const COMPUTE_RASTER_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}
${WGSL_RENDER_UNIFORMS_STRUCT}

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> simState: SimState;
@group(0) @binding(2) var<storage, read> rocks: array<Rock>;
@group(0) @binding(3) var<storage, read> slabCellStart: array<u32>;
@group(0) @binding(4) var<storage, read> bucketRockIds: array<u32>;
@group(0) @binding(5) var atlasTex: texture_2d<f32>;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var<storage, read> rockRowMasks: array<u32>;

var<workgroup> wg_cells: array<u32, 801>;
var<workgroup> wg_cell_count: u32;
var<workgroup> wg_slab_mask: u32;
var<workgroup> wg_tail: u32;
var<workgroup> wg_ep: u32;
var<workgroup> wg_uncovered_u: u32;
var<workgroup> wg_ux0: i32;
var<workgroup> wg_uy0: i32;
var<workgroup> wg_ux1: i32;
var<workgroup> wg_uy1: i32;
var<workgroup> wg_cull_ux0: i32;
var<workgroup> wg_cull_uy0: i32;
var<workgroup> wg_cull_ux1: i32;
var<workgroup> wg_cull_uy1: i32;
var<workgroup> wg_cell_off: array<u32, 802>;
var<workgroup> wg_scan64: array<u32, 64>;
var<workgroup> wg_slab_total: u32;
var<workgroup> wg_slab_hit: atomic<u32>;
var<workgroup> wg_slab_hit_u: u32;
var<workgroup> wg_uncov_rows: array<atomic<u32>, 16>;
var<workgroup> wg_cov_snap: array<u32, 16>;
var<workgroup> wg_rock_cnt: atomic<u32>;
var<workgroup> wg_rocks: array<vec4<i32>, 64>;
var<workgroup> wg_rock_ids: array<u32, 64>;

fn stamp_rect_tile_800(mask: ptr<function, array<u32, 25>>, x_min: f32, x_max: f32, y_min: f32, y_max: f32) {
  let gx0 = clamp(i32(floor(x_min * (1.0 / 16.0))), 0, i32(TILE32_COLS_U) - 1);
  let gx1 = clamp(i32(floor(x_max * (1.0 / 16.0))), 0, i32(TILE32_COLS_U) - 1);
  let gy0 = clamp(i32(floor(y_min * (1.0 / 16.0))), 0, i32(TILE32_ROWS_U) - 1);
  let gy1 = clamp(i32(floor(y_max * (1.0 / 16.0))), 0, i32(TILE32_ROWS_U) - 1);
  let row_bits = (0xFFFFFFFFu >> u32(31 - (gx1 - gx0))) << u32(gx0);
  for (var gy: i32 = gy0; gy <= gy1; gy = gy + 1) {
    (*mask)[u32(gy)] = (*mask)[u32(gy)] | row_bits;
  }
}

fn build_tile_cell_mask(x0_i: i32, y0_i: i32, x1_i: i32, y1_i: i32, max_half: f32, drift: f32) -> array<u32, 25> {
  let pad = max_half + drift + 2.0;
  let clamp_pad = max(32.0, max_half);
  let x_min = f32(x0_i) - pad;
  let x_max = f32(x1_i) + pad;
  let y_min = f32(y0_i) - pad;
  let y_max = f32(y1_i) + pad;

  var mask = array<u32, 25>(
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
  );
  stamp_rect_tile_800(&mask, x_min, x_max, y_min, y_max);
  let wl = x_min < clamp_pad;
  let wr = x_max >= FIELD_W - clamp_pad;
  let wt = y_min < clamp_pad;
  let wb = y_max >= FIELD_H - max(clamp_pad, 64.0);
  if (wl) { stamp_rect_tile_800(&mask, x_min + FIELD_W, x_max + FIELD_W, y_min, y_max); }
  if (wr) { stamp_rect_tile_800(&mask, x_min - FIELD_W, x_max - FIELD_W, y_min, y_max); }
  if (wt) { stamp_rect_tile_800(&mask, x_min, x_max, y_min + FIELD_H, y_max + FIELD_H); }
  if (wb) { stamp_rect_tile_800(&mask, x_min, x_max, y_min - FIELD_H, y_max - FIELD_H); }
  if (wl && wt) { stamp_rect_tile_800(&mask, x_min + FIELD_W, x_max + FIELD_W, y_min + FIELD_H, y_max + FIELD_H); }
  if (wl && wb) { stamp_rect_tile_800(&mask, x_min + FIELD_W, x_max + FIELD_W, y_min - FIELD_H, y_max - FIELD_H); }
  if (wr && wt) { stamp_rect_tile_800(&mask, x_min - FIELD_W, x_max - FIELD_W, y_min + FIELD_H, y_max + FIELD_H); }
  if (wr && wb) { stamp_rect_tile_800(&mask, x_min - FIELD_W, x_max - FIELD_W, y_min - FIELD_H, y_max - FIELD_H); }
  return mask;
}

fn recull_wg_cells(rem_mask: u32, max_half: f32, drift: f32) {
  if (rem_mask == 0u) {
    wg_cell_count = 0u;
    wg_slab_mask = 0u;
    return;
  }
  let bbox_shrunk =
    wg_ux0 > wg_cull_ux0 ||
    wg_ux1 < wg_cull_ux1 ||
    wg_uy0 > wg_cull_uy0 ||
    wg_uy1 < wg_cull_uy1;
  if (!bbox_shrunk && wg_cell_count <= 4u) {
    wg_slab_mask &= rem_mask;
    return;
  }
  var shrunk_mask = array<u32, 25>(
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
  );
  if (bbox_shrunk) {
    shrunk_mask = build_tile_cell_mask(wg_ux0, wg_uy0, wg_ux1, wg_uy1, max_half, drift);
    wg_cull_ux0 = wg_ux0;
    wg_cull_uy0 = wg_uy0;
    wg_cull_ux1 = wg_ux1;
    wg_cull_uy1 = wg_uy1;
  }
  let prev_cnt = wg_cell_count;
  var out_cnt: u32 = 0u;
  var next_smask: u32 = 0u;
  for (var ci: u32 = 0u; ci < prev_cnt; ci = ci + 1u) {
    let c = wg_cells[ci];
    let cmask = slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + c] & rem_mask;
    if (cmask == 0u) { continue; }
    if (bbox_shrunk && c < TILE32_CELLS_U) {
      let gy = c >> 5u;
      let gx = c & 31u;
      if ((shrunk_mask[gy] & (1u << gx)) == 0u) { continue; }
    }
    wg_cells[out_cnt] = c;
    out_cnt += 1u;
    next_smask |= cmask;
  }
  wg_cell_count = out_cnt;
  wg_slab_mask = next_smask;
}

fn rock_atlas_uv(rs_base: u32, rsize: u32, rframe: u32) -> i32 {
  let f = (rframe - 1u) & 31u;
  var u0: u32 = 0u;
  var v0: u32 = 0u;
  if (rsize == 64u) {
    u0 = (f & 15u) * 64u;
    v0 = rs_base + (f >> 4u) * 64u;
  } else if (rsize == 48u) {
    u0 = (f & 15u) * 48u;
    v0 = rs_base + 128u + (f >> 4u) * 48u;
  } else if (rsize == 32u) {
    u0 = f * 32u;
    v0 = rs_base + 224u;
  } else {
    u0 = f * 24u;
    v0 = rs_base + 256u;
  }
  return i32((u0 & 0xFFFFu) | ((v0 & 0xFFFFu) << 16u));
}

fn rock_hits_uncov_mask(
  rs_idx: u32,
  sz_code: u32,
  rframe: u32,
  rx_i: i32,
  ry_i: i32,
  sz_i: i32,
  tile_x0_i: i32,
  tile_y0_i: i32,
  ux_y0: i32,
  ux_y1: i32
) -> bool {
  let rm_base = (rs_idx << 14u) | (((sz_code << 5u) | ((rframe - 1u) & 31u)) << 7u);
  let dx = tile_x0_i - rx_i;
  let ov_y0 = max(ry_i, ux_y0);
  let ov_y1 = min(ry_i + sz_i, ux_y1);
  for (var yy: i32 = ov_y0; yy < ov_y1; yy = yy + 1) {
    let cov_row = wg_cov_snap[u32(yy - tile_y0_i)];
    if (cov_row == 0u) { continue; }
    let sy = u32(yy - ry_i);
    let w0 = rockRowMasks[rm_base + sy * 2u];
    let w1 = rockRowMasks[rm_base + sy * 2u + 1u];
    var spr16: u32 = 0u;
    if (dx >= 32) {
      spr16 = w1 >> u32(dx - 32);
    } else if (dx > 16) {
      spr16 = (w0 >> u32(dx)) | (w1 << u32(32 - dx));
    } else if (dx >= 0) {
      spr16 = w0 >> u32(dx);
    } else {
      spr16 = w0 << u32(-dx);
    }
    if ((spr16 & cov_row) != 0u) {
      return true;
    }
  }
  return false;
}

@compute @workgroup_size(8, 8)
fn main(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let lid = lid_v.y * 8u + lid_v.x;
  let tx = wgid.x;
  let ty = wgid.y;
  let tile_x0_i = i32(tx * 16u);
  let tile_y0_i = i32(ty * 16u);
  let tile_x1_i = min(tile_x0_i + 16, 500);
  let tile_y1_i = min(tile_y0_i + 16, 400);

  let px0 = tile_x0_i + i32(lid_v.x * 2u);
  let py0 = tile_y0_i + i32(lid_v.y * 2u);
  let ib0 = px0 < 500 && py0 < 400;
  let ib1 = (px0 + 1) < 500 && py0 < 400;
  let ib2 = px0 < 500 && (py0 + 1) < 400;
  let ib3 = (px0 + 1) < 500 && (py0 + 1) < 400;

  var best0: u32 = select(0xFFFFFFFFu, 0u, ib0);
  var best1: u32 = select(0xFFFFFFFFu, 0u, ib1);
  var best2: u32 = select(0xFFFFFFFFu, 0u, ib2);
  var best3: u32 = select(0xFFFFFFFFu, 0u, ib3);
  var uncov_mask: u32 =
    select(0u, 1u, ib0) |
    select(0u, 2u, ib1) |
    select(0u, 4u, ib2) |
    select(0u, 8u, ib3);
  var col0 = vec4<f32>(0.0);
  var col1 = vec4<f32>(0.0);
  var col2 = vec4<f32>(0.0);
  var col3 = vec4<f32>(0.0);

  let rs_idx = u.rock_set_index % 8u;
  let rs_base = rs_idx * 280u;

  if (lid < 16u) {
    let w_tile = u32(max(0, tile_x1_i - tile_x0_i));
    let h_tile = u32(max(0, tile_y1_i - tile_y0_i));
    let row_full = select(0u, 0xFFFFu >> (16u - w_tile), w_tile > 0u && lid < h_tile);
    wg_cov_snap[lid] = row_full;
    atomicStore(&wg_uncov_rows[lid], 0u);
  }

  let drift = f32(u.epoch_dt) * select(2.5, 5.0, u.fast_rocks != 0u);
  let max_half = f32(clamp(u.max_half_px, 12u, 32u));

  if (lid == 0u) {
    let t_raw = min(simState.tail_count, arrayLength(&rocks));
    wg_tail = t_raw;
    wg_ep = min(simState.epoch_rock_count, t_raw);
    wg_ux0 = tile_x0_i;
    wg_uy0 = tile_y0_i;
    wg_ux1 = tile_x1_i;
    wg_uy1 = tile_y1_i;
    wg_cull_ux0 = tile_x0_i;
    wg_cull_uy0 = tile_y0_i;
    wg_cull_ux1 = tile_x1_i;
    wg_cull_uy1 = tile_y1_i;
    wg_uncovered_u = select(0u, 1u, tile_x0_i < tile_x1_i && tile_y0_i < tile_y1_i);
    atomicStore(&wg_slab_hit, 0u);

    let mask = build_tile_cell_mask(tile_x0_i, tile_y0_i, tile_x1_i, tile_y1_i, max_half, drift);

    var cnt: u32 = 0u;
    var smask: u32 = 0u;
    for (var gy: u32 = 0u; gy < TILE32_ROWS_U; gy = gy + 1u) {
      var bits = mask[gy];
      let row_base = gy * TILE32_COLS_U;
      while (bits != 0u) {
        let gx = countTrailingZeros(bits);
        bits &= bits - 1u;
        let c = row_base + gx;
        let cmask = slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + c];
        if (cmask != 0u) {
          wg_cells[cnt] = c;
          cnt += 1u;
          smask |= cmask;
        }
      }
    }
    let hot_mask = slabCellStart[GPU_CELL_SLAB_MASK_OFFSET_U + TILE32_CELLS_U];
    if (hot_mask != 0u) {
      wg_cells[cnt] = TILE32_CELLS_U; // fast-hot bucket 800
      cnt += 1u;
      smask |= hot_mask;
    }
    wg_cell_count = cnt;
    wg_slab_mask = smask;
  }
  let tail = workgroupUniformLoad(&wg_tail);
  let ep = workgroupUniformLoad(&wg_ep);

  if (tail > 0u) {
    // 1. Stream hotTail [ep .. tail) first (highest rockIdx)
    let hot_len = tail - ep;
    var h_base: u32 = 0u;
    var hot_covered = false;
    let init_ux0 = wg_ux0;
    let init_uy0 = wg_uy0;
    let init_ux1 = wg_ux1;
    let init_uy1 = wg_uy1;
    loop {
      if (h_base >= hot_len) { break; }
      if (lid == 0u) { atomicStore(&wg_rock_cnt, 0u); }
      workgroupBarrier();
      let off = h_base + lid;
      if (off < hot_len) {
        let r_idx = tail - 1u - off;
        let raw = rocks[r_idx];
        if (!rock_is_dead(raw.w1)) {
          let pf = eval_rock_pos_frame(raw, u.epoch_dt);
          let rsize = u32(pf.w);
          let sz_i = i32(rsize);
          let rx_i = i32(round(pf.x));
          let ry_i = i32(round(pf.y)) - sz_i;
          if (rx_i < init_ux1 && rx_i + sz_i > init_ux0 && ry_i < init_uy1 && ry_i + sz_i > init_uy0) {
            let sz_code = (raw.w1 >> 27u) & 3u;
            let rframe = u32(pf.z);
            if (rock_hits_uncov_mask(rs_idx, sz_code, rframe, rx_i, ry_i, sz_i, tile_x0_i, tile_y0_i, init_uy0, init_uy1)) {
              let slot = atomicAdd(&wg_rock_cnt, 1u);
              if (slot < 64u) {
                wg_rocks[slot] = vec4<i32>(rx_i, ry_i, sz_i, rock_atlas_uv(rs_base, rsize, rframe));
                wg_rock_ids[slot] = r_idx + 1u;
              }
            }
          }
        }
      }
      workgroupBarrier();
      let bcnt = min(atomicLoad(&wg_rock_cnt), 64u);
      if (uncov_mask != 0u) {
        for (var k: u32 = 0u; k < bcnt; k = k + 1u) {
          let rm = wg_rocks[k];
          let rid1 = wg_rock_ids[k];
          let rx_i = rm.x;
          let ry_i = rm.y;
          let rx_end = rx_i + rm.z;
          let ry_end = ry_i + rm.z;
          let u0 = u32(rm.w) & 0xFFFFu;
          let v0 = u32(rm.w) >> 16u;
          if (rid1 > best0 && px0 >= rx_i && px0 < rx_end && py0 >= ry_i && py0 < ry_end) {
            let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 - rx_i), i32(v0) + (py0 - ry_i)), 0);
            if (c.a >= 0.5) { best0 = rid1; col0 = c; hot_covered = true; }
          }
          if (rid1 > best1 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && py0 >= ry_i && py0 < ry_end) {
            let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 - ry_i)), 0);
            if (c.a >= 0.5) { best1 = rid1; col1 = c; hot_covered = true; }
          }
          if (rid1 > best2 && px0 >= rx_i && px0 < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
            let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
            if (c.a >= 0.5) { best2 = rid1; col2 = c; hot_covered = true; }
          }
          if (rid1 > best3 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
            let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
            if (c.a >= 0.5) { best3 = rid1; col3 = c; hot_covered = true; }
          }
        }
      }
      workgroupBarrier();
      h_base += 64u;
    }

    if (hot_len > 0u) {
      if (best0 != 0u && best0 != 0xFFFFFFFFu) { best0 = 0xFFFFFFFFu; uncov_mask &= ~1u; }
      if (best1 != 0u && best1 != 0xFFFFFFFFu) { best1 = 0xFFFFFFFFu; uncov_mask &= ~2u; }
      if (best2 != 0u && best2 != 0xFFFFFFFFu) { best2 = 0xFFFFFFFFu; uncov_mask &= ~4u; }
      if (best3 != 0u && best3 != 0xFFFFFFFFu) { best3 = 0xFFFFFFFFu; uncov_mask &= ~8u; }
      if (hot_covered) { atomicStore(&wg_slab_hit, 1u); }
      workgroupBarrier();
      if (lid == 0u) { wg_slab_hit_u = atomicLoad(&wg_slab_hit); }
      if (workgroupUniformLoad(&wg_slab_hit_u) != 0u) {
        if (lid < 16u) { atomicStore(&wg_uncov_rows[lid], 0u); }
        workgroupBarrier();
        if (uncov_mask != 0u) {
          let row_e = (uncov_mask & 3u) << (lid_v.x * 2u);
          if (row_e != 0u) { atomicOr(&wg_uncov_rows[lid_v.y * 2u], row_e); }
          let row_o = ((uncov_mask >> 2u) & 3u) << (lid_v.x * 2u);
          if (row_o != 0u) { atomicOr(&wg_uncov_rows[lid_v.y * 2u + 1u], row_o); }
        }
        workgroupBarrier();
        if (lid == 0u) {
          var u_or: u32 = 0u;
          var uy0_l: i32 = 16;
          var uy1_l: i32 = -1;
          for (var ry: u32 = 0u; ry < 16u; ry = ry + 1u) {
            let rm = atomicLoad(&wg_uncov_rows[ry]);
            wg_cov_snap[ry] = rm;
            if (rm != 0u) {
              u_or |= rm;
              if (uy0_l == 16) { uy0_l = i32(ry); }
              uy1_l = i32(ry);
            }
          }
          wg_uncovered_u = select(0u, 1u, u_or != 0u);
          if (u_or != 0u) {
            wg_ux0 = tile_x0_i + i32(countTrailingZeros(u_or));
            wg_ux1 = tile_x0_i + i32(31u - countLeadingZeros(u_or)) + 1;
            wg_uy0 = tile_y0_i + uy0_l;
            wg_uy1 = tile_y0_i + uy1_l + 1;
            recull_wg_cells(0xFFFFFFFFu, max_half, drift);
          }
        }
      }
    }

    // 2. Front-to-back 32-slab sweep with O(1) cellSlabMask skip + dynamic wg_cells re-cull
    var cur_s: i32 = i32(GPU_Z_SLABS_U) - 1;
    var idle_slabs: u32 = 0u;
    loop {
      if (workgroupUniformLoad(&wg_uncovered_u) == 0u || cur_s < 0) {
        break;
      }
      let rmask = workgroupUniformLoad(&wg_slab_mask);
      let below_mask = select(0xFFFFFFFFu, (1u << min(u32(cur_s + 1), 31u)) - 1u, cur_s < 31);
      let avail = rmask & below_mask;
      if (avail == 0u) {
        break;
      }
      let s = 31 - i32(countLeadingZeros(avail));
      cur_s = s - 1;
      let n_cells = workgroupUniformLoad(&wg_cell_count);
      let ux0 = wg_ux0;
      let uy0 = wg_uy0;
      let ux1 = wg_ux1;
      let uy1 = wg_uy1;

      let slot_base = u32(s) * GPU_BUCKET_CELLS_U;
      var running_total: u32 = 0u;
      for (var base: u32 = 0u; base < n_cells; base += 64u) {
        let ci = base + lid;
        var c_len: u32 = 0u;
        if (ci < n_cells) {
          let slot = slot_base + wg_cells[ci];
          let s0 = slabCellStart[slot];
          let s1 = slabCellStart[slot + 1u];
          c_len = select(0u, s1 - s0, s1 > s0);
        }
        wg_scan64[lid] = c_len;
        workgroupBarrier();
        for (var off: u32 = 1u; off < 64u; off <<= 1u) {
          let val = select(0u, wg_scan64[lid - off], lid >= off);
          workgroupBarrier();
          wg_scan64[lid] += val;
          workgroupBarrier();
        }
        if (ci < n_cells) {
          wg_cell_off[ci] = running_total + wg_scan64[lid] - c_len;
        }
        running_total += wg_scan64[63u];
        workgroupBarrier();
      }
      if (lid == 0u) {
        wg_cell_off[n_cells] = running_total;
        wg_slab_total = running_total;
        atomicStore(&wg_slab_hit, 0u);
      }
      let slab_total = workgroupUniformLoad(&wg_slab_total);
      if (slab_total == 0u) {
        continue;
      }

      var slab_covered = false;
      var s_base: u32 = 0u;
      loop {
        if (s_base >= slab_total) { break; }
        if (lid == 0u) { atomicStore(&wg_rock_cnt, 0u); }
        workgroupBarrier();
        let off = s_base + lid;
        if (off < slab_total) {
          var lo: u32 = 0u;
          var hi: u32 = n_cells;
          while (lo + 1u < hi) {
            let mid = (lo + hi) >> 1u;
            if (wg_cell_off[mid] <= off) {
              lo = mid;
            } else {
              hi = mid;
            }
          }
          let local_off = off - wg_cell_off[lo];
          let slot = slot_base + wg_cells[lo];
          let r_idx = bucketRockIds[slabCellStart[slot] + local_off];
          let raw = rocks[r_idx];
          if (!rock_is_dead(raw.w1)) {
            let pf = eval_rock_pos_frame(raw, u.epoch_dt);
            let rsize = u32(pf.w);
            let sz_i = i32(rsize);
            let rx_i = i32(round(pf.x));
            let ry_i = i32(round(pf.y)) - sz_i;
            if (rx_i < ux1 && rx_i + sz_i > ux0 && ry_i < uy1 && ry_i + sz_i > uy0) {
              let sz_code = (raw.w1 >> 27u) & 3u;
              let rframe = u32(pf.z);
              if (rock_hits_uncov_mask(rs_idx, sz_code, rframe, rx_i, ry_i, sz_i, tile_x0_i, tile_y0_i, uy0, uy1)) {
                let slot_out = atomicAdd(&wg_rock_cnt, 1u);
                if (slot_out < 64u) {
                  wg_rocks[slot_out] = vec4<i32>(rx_i, ry_i, sz_i, rock_atlas_uv(rs_base, rsize, rframe));
                  wg_rock_ids[slot_out] = r_idx + 1u;
                }
              }
            }
          }
        }
        workgroupBarrier();
        let bcnt = min(atomicLoad(&wg_rock_cnt), 64u);
        if (uncov_mask != 0u) {
          for (var k: u32 = 0u; k < bcnt; k = k + 1u) {
            let rm = wg_rocks[k];
            let rid1 = wg_rock_ids[k];
            let rx_i = rm.x;
            let ry_i = rm.y;
            let rx_end = rx_i + rm.z;
            let ry_end = ry_i + rm.z;
            let u0 = u32(rm.w) & 0xFFFFu;
            let v0 = u32(rm.w) >> 16u;
            if (rid1 > best0 && px0 >= rx_i && px0 < rx_end && py0 >= ry_i && py0 < ry_end) {
              let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 - rx_i), i32(v0) + (py0 - ry_i)), 0);
              if (c.a >= 0.5) { best0 = rid1; col0 = c; slab_covered = true; }
            }
            if (rid1 > best1 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && py0 >= ry_i && py0 < ry_end) {
              let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 - ry_i)), 0);
              if (c.a >= 0.5) { best1 = rid1; col1 = c; slab_covered = true; }
            }
            if (rid1 > best2 && px0 >= rx_i && px0 < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
              let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
              if (c.a >= 0.5) { best2 = rid1; col2 = c; slab_covered = true; }
            }
            if (rid1 > best3 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
              let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
              if (c.a >= 0.5) { best3 = rid1; col3 = c; slab_covered = true; }
            }
          }
        }
        workgroupBarrier();
        s_base += 64u;
      }

      if (best0 != 0u && best0 != 0xFFFFFFFFu) { best0 = 0xFFFFFFFFu; uncov_mask &= ~1u; }
      if (best1 != 0u && best1 != 0xFFFFFFFFu) { best1 = 0xFFFFFFFFu; uncov_mask &= ~2u; }
      if (best2 != 0u && best2 != 0xFFFFFFFFu) { best2 = 0xFFFFFFFFu; uncov_mask &= ~4u; }
      if (best3 != 0u && best3 != 0xFFFFFFFFu) { best3 = 0xFFFFFFFFu; uncov_mask &= ~8u; }
      if (slab_covered) { atomicStore(&wg_slab_hit, 1u); }
      workgroupBarrier();
      if (lid == 0u) { wg_slab_hit_u = atomicLoad(&wg_slab_hit); }
      if (workgroupUniformLoad(&wg_slab_hit_u) != 0u) {
        idle_slabs = 0u;
        if (lid < 16u) { atomicStore(&wg_uncov_rows[lid], 0u); }
        workgroupBarrier();
        if (uncov_mask != 0u) {
          let row_e = (uncov_mask & 3u) << (lid_v.x * 2u);
          if (row_e != 0u) { atomicOr(&wg_uncov_rows[lid_v.y * 2u], row_e); }
          let row_o = ((uncov_mask >> 2u) & 3u) << (lid_v.x * 2u);
          if (row_o != 0u) { atomicOr(&wg_uncov_rows[lid_v.y * 2u + 1u], row_o); }
        }
        workgroupBarrier();
        if (lid == 0u) {
          var u_or: u32 = 0u;
          var uy0_l: i32 = 16;
          var uy1_l: i32 = -1;
          for (var ry: u32 = 0u; ry < 16u; ry = ry + 1u) {
            let rm = atomicLoad(&wg_uncov_rows[ry]);
            wg_cov_snap[ry] = rm;
            if (rm != 0u) {
              u_or |= rm;
              if (uy0_l == 16) { uy0_l = i32(ry); }
              uy1_l = i32(ry);
            }
          }
          wg_uncovered_u = select(0u, 1u, u_or != 0u);
          if (u_or != 0u) {
            wg_ux0 = tile_x0_i + i32(countTrailingZeros(u_or));
            wg_ux1 = tile_x0_i + i32(31u - countLeadingZeros(u_or)) + 1;
            wg_uy0 = tile_y0_i + uy0_l;
            wg_uy1 = tile_y0_i + uy1_l + 1;
            let rem_mask = select(0u, (1u << u32(s)) - 1u, s > 0);
            recull_wg_cells(rem_mask, max_half, drift);
          }
        }
      } else if (ep >= 3500000u && slab_total >= 4096u) {
        idle_slabs += 1u;
        if (idle_slabs >= 3u) {
          break;
        }
      }
    }
  }

  if (ib0) { textureStore(outTex, vec2<i32>(px0, py0), col0); }
  if (ib1) { textureStore(outTex, vec2<i32>(px0 + 1, py0), col1); }
  if (ib2) { textureStore(outTex, vec2<i32>(px0, py0 + 1), col2); }
  if (ib3) { textureStore(outTex, vec2<i32>(px0 + 1, py0 + 1), col3); }
}
`;

export const FINALIZE_TICK_WGSL = /* wgsl */ `
${WGSL_SIM_STRUCTS}

struct IndirectCount {
  vertex_count: u32,
  instance_count: u32,
  first_vertex: u32,
  first_instance: u32,
};

struct IndirectCommands {
  shrapnel: IndirectCount,
  fireball: IndirectCount,
};

struct Counters {
  score_lo: u32,
  score_hi: u32,
  kills_64: u32,
  kills_48: u32,
  kills_32: u32,
  kills_24: u32,
  bullet_kills: u32,
  shield_kills: u32,
  bullets_hit: u32,
  shrapnel_head: u32,
  ship_hit: u32,
  shrapnel_last_tick: u32,
  fireball_head: u32,
  fireball_last_tick: u32,
  _pad2: u32,
  _pad3: u32,
};

struct RenderGpuState {
  alive_count: u32,
  render_rocks: u32,
  shrapnel_count: u32,
  fireball_count: u32,
  dead_bullet_mask: vec4<u32>,
};

@group(0) @binding(0) var<storage, read_write> simState: SimState;
@group(0) @binding(1) var<storage, read> dispatchArgs: DispatchArgs;
@group(0) @binding(2) var<uniform> uniforms: StepUniforms;
@group(0) @binding(3) var<storage, read> bulletDeadId: array<u32, 1024>;
@group(0) @binding(4) var<storage, read> counters: Counters;
@group(0) @binding(5) var<storage, read_write> renderIndirect: IndirectCount;
@group(0) @binding(6) var<storage, read_write> shrapnelIndirect: IndirectCommands;
@group(0) @binding(7) var<storage, read_write> renderGpuState: RenderGpuState;

@group(1) @binding(0) var<uniform> bulletData: BulletStepUniforms;

var<workgroup> wg_dead_words: array<atomic<u32>, 4>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  if (lid < 4u) {
    atomicStore(&wg_dead_words[lid], 0u);
  }
  workgroupBarrier();

  let bcount = min(uniforms.bullet_count, 128u);
  if (lid < bcount) {
    let bid = bulletData.bullets[lid].info.x;
    if (bid != 0u && bulletDeadId[bid & 1023u] == bid) {
      atomicOr(&wg_dead_words[lid >> 5u], 1u << (lid & 31u));
    }
  }
  workgroupBarrier();

  if (lid == 0u) {
    let tail = min(simState.tail_count, dispatchArgs.max_rocks);
    let dead = min(simState.dead_count, tail);
    let alive = tail - dead;
    simState.tail_count = tail;
    simState.dead_count = dead;

    let render_rocks = select(0u, min(tail, dispatchArgs.max_render_rocks), alive > 0u);
    renderIndirect = IndirectCount(6u, render_rocks, 0u, 0u);

    let s_head = counters.shrapnel_head;
    let s_last = counters.shrapnel_last_tick;
    let s_active = (uniforms.shrapnel_enabled != 0u) && (s_head > 0u) && (s_last > 0u) && ((uniforms.tick + 1u) < s_last + 16u);
    let s_count = select(0u, min(s_head, uniforms.shrapnel_cap), s_active);
    shrapnelIndirect.shrapnel = IndirectCount(6u, s_count, 0u, 0u);

    let fb_head = counters.fireball_head;
    let fb_last = counters.fireball_last_tick;
    let fb_active = (uniforms.fireball_enabled != 0u) && (fb_head > 0u) && (fb_last > 0u) && ((uniforms.tick + 1u) < fb_last + 12u);
    let fb_count = select(0u, min(fb_head, GPU_FIREBALL_CAP_U), fb_active);
    shrapnelIndirect.fireball = IndirectCount(6u, fb_count, 0u, 0u);

    renderGpuState.alive_count = tail;
    renderGpuState.render_rocks = render_rocks;
    renderGpuState.shrapnel_count = s_count;
    renderGpuState.fireball_count = fb_count;
    renderGpuState.dead_bullet_mask = vec4<u32>(
      atomicLoad(&wg_dead_words[0u]),
      atomicLoad(&wg_dead_words[1u]),
      atomicLoad(&wg_dead_words[2u]),
      atomicLoad(&wg_dead_words[3u])
    );
  }
}
`;

export const SPAWN_WAVE_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}

struct SpawnUniforms {
  wave: u32,
  count: u32,
  fast_rocks: u32,
  baby_rocks: u32,
  seed: u32,
  base_dst: u32,
  stream_seq: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: SpawnUniforms;
@group(0) @binding(1) var<storage, read_write> rocksOut: array<Rock>;

fn pcg_hash(v: u32) -> u32 {
  var state = v * 747796405u + 2891336453u;
  var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn u01(h: u32) -> f32 {
  return f32(h & 0x00FFFFFFu) / 16777216.0;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= params.count) {
    return;
  }

  let seq_id = idx + params.stream_seq;
  let h0 = pcg_hash(seq_id ^ (params.wave * 0x9E3779B9u) ^ params.seed);
  let h1 = pcg_hash(h0);
  let h2 = pcg_hash(h1);
  let h3 = pcg_hash(h2);
  let h4 = pcg_hash(h3);
  let h5 = pcg_hash(h4);
  let h6 = pcg_hash(h5);

  let size = select(64u, 24u, params.baby_rocks != 0u);
  var x: f32;
  var y: f32;
  if ((h0 & 1u) == 0u) {
    x = 32.0 - u01(h1) * 64.0;
    y = floor(u01(h2) * 400.0);
  } else {
    x = floor(u01(h1) * 500.0);
    y = 32.0 - u01(h2) * 64.0;
  }

  var vx = u01(h3) * 5.0 - 2.5;
  var vy = u01(h4) * 5.0 - 2.5;
  if (params.fast_rocks != 0u) {
    vx *= 2.0;
    vy *= 2.0;
  }

  let frame = (h5 % 32u) + 1u;
  let spin = select(-1, 1, (h6 & 1u) == 0u);
  rocksOut[params.base_dst + idx] = pack_rock(x, y, vx, vy, size, frame, spin, false);
}
`;

export const REPLENISH_PREPARE_WGSL = /* wgsl */ `
${WGSL_SIM_STRUCTS}

struct ReplenishUniforms {
  wave: u32,
  budget: u32,
  fast_rocks: u32,
  baby_rocks: u32,
  seed: u32,
  stream_seq: u32,
  window_size: u32,
  max_rocks: u32,
};

struct ReplenishScratch {
  spawn_n: u32,
  base_dst: u32,
  stream_seq: u32,
  _pad0: u32,
};

struct ReplenishCounters {
  score_lo: u32,
  score_hi: u32,
  kills_64: u32,
  kills_48: u32,
  kills_32: u32,
  kills_24: u32,
  bullet_kills: u32,
  shield_kills: u32,
  bullets_hit: u32,
  shrapnel_head: u32,
  ship_hit: u32,
  shrapnel_last_tick: u32,
  fireball_head: u32,
  fireball_last_tick: u32,
  replenished_count: atomic<u32>,
  _pad3: u32,
};

@group(0) @binding(0) var<uniform> params: ReplenishUniforms;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> dispatchArgs: DispatchArgs;
@group(0) @binding(3) var<storage, read_write> replenishScratch: ReplenishScratch;
@group(0) @binding(4) var<storage, read_write> counters: ReplenishCounters;

@compute @workgroup_size(1)
fn main() {
  let max_r = min(params.max_rocks, dispatchArgs.max_rocks);
  let tail = min(simState.tail_count, max_r);
  let dead = min(simState.dead_count, tail);
  let alive = tail - dead;
  let deficit = select(0u, params.window_size - alive, alive < params.window_size);
  let want = min(deficit, params.budget);
  let room = max_r - tail;
  let spawn_n = min(want, room);

  simState.tail_count = tail + spawn_n;
  replenishScratch.spawn_n = spawn_n;
  replenishScratch.base_dst = tail;
  replenishScratch.stream_seq = params.stream_seq;
  if (spawn_n > 0u) {
    atomicAdd(&counters.replenished_count, spawn_n);
  }

  let total_wgs = (spawn_n + 255u) / 256u;
  let wx = min(total_wgs, 65535u);
  let safe_wx = max(wx, 1u);
  dispatchArgs.x = wx;
  dispatchArgs.y = select(0u, (total_wgs + safe_wx - 1u) / safe_wx, total_wgs > 0u);
  dispatchArgs.z = 1u;
}
`;

export const SPAWN_APPEND_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}

struct ReplenishUniforms {
  wave: u32,
  budget: u32,
  fast_rocks: u32,
  baby_rocks: u32,
  seed: u32,
  stream_seq: u32,
  window_size: u32,
  max_rocks: u32,
};

struct ReplenishScratch {
  spawn_n: u32,
  base_dst: u32,
  stream_seq: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: ReplenishUniforms;
@group(0) @binding(1) var<storage, read> replenishScratch: ReplenishScratch;
@group(0) @binding(2) var<storage, read_write> rocksOut: array<Rock>;

fn pcg_hash(v: u32) -> u32 {
  var state = v * 747796405u + 2891336453u;
  var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn u01(h: u32) -> f32 {
  return f32(h & 0x00FFFFFFu) / 16777216.0;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= replenishScratch.spawn_n) {
    return;
  }

  let seq_id = replenishScratch.stream_seq + idx;
  let h0 = pcg_hash(seq_id ^ (params.wave * 0x9E3779B9u) ^ params.seed);
  let h1 = pcg_hash(h0);
  let h2 = pcg_hash(h1);
  let h3 = pcg_hash(h2);
  let h4 = pcg_hash(h3);
  let h5 = pcg_hash(h4);
  let h6 = pcg_hash(h5);

  let size = select(64u, 24u, params.baby_rocks != 0u);
  var x: f32;
  var y: f32;
  if ((h0 & 1u) == 0u) {
    x = 32.0 - u01(h1) * 64.0;
    y = floor(u01(h2) * 400.0);
  } else {
    x = floor(u01(h1) * 500.0);
    y = 32.0 - u01(h2) * 64.0;
  }

  var vx = u01(h3) * 5.0 - 2.5;
  var vy = u01(h4) * 5.0 - 2.5;
  if (params.fast_rocks != 0u) {
    vx *= 2.0;
    vy *= 2.0;
  }

  let frame = (h5 % 32u) + 1u;
  let spin = select(-1, 1, (h6 & 1u) == 0u);
  rocksOut[replenishScratch.base_dst + idx] = pack_rock(x, y, vx, vy, size, frame, spin, false);
}
`;

export const STEP_EASY_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

struct Shrapnel {
  x: f32,
  y: f32,
  vx: f32,
  vy: f32,
  birth: u32,
  _pad: u32,
};

struct Counters {
  score_lo: atomic<u32>,
  score_hi: atomic<u32>,
  kills_64: atomic<u32>,
  kills_48: atomic<u32>,
  kills_32: atomic<u32>,
  kills_24: atomic<u32>,
  bullet_kills: atomic<u32>,
  shield_kills: atomic<u32>,
  bullets_hit: atomic<u32>,
  shrapnel_head: atomic<u32>,
  ship_hit: atomic<u32>,
  shrapnel_last_tick: atomic<u32>,
  fireball_head: atomic<u32>,
  fireball_last_tick: atomic<u32>,
  _pad2: u32,
  _pad3: u32,
};

@group(0) @binding(0) var<uniform> uniforms: StepUniforms;
@group(0) @binding(1) var<storage, read_write> rocks: array<Rock>;
@group(0) @binding(2) var<storage, read_write> simState: AtomicSimState;
@group(0) @binding(3) var<storage, read_write> counters: Counters;
@group(0) @binding(4) var<storage, read_write> bulletDeadId: array<atomic<u32>, 1152>;
@group(0) @binding(5) var<storage, read_write> shrapnelOut: array<Shrapnel>;
@group(0) @binding(6) var<storage, read> activeRanges: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> activeDispatchArgs: ActiveDispatchArgs;
@group(0) @binding(8) var<storage, read> bucketRockIds: array<u32>;

@group(1) @binding(0) var<uniform> bulletData: BulletStepUniforms;

var<workgroup> wg_any_hit: atomic<u32>;
var<workgroup> wg_child_alloc: atomic<u32>;
var<workgroup> wg_shr_alloc: atomic<u32>;
var<workgroup> wg_fb_alloc: atomic<u32>;
var<workgroup> wg_dead_cnt: atomic<u32>;
var<workgroup> wg_score_sum: atomic<u32>;
var<workgroup> wg_k01_sum: atomic<u32>;
var<workgroup> wg_k23_sum: atomic<u32>;
var<workgroup> wg_bs_sum: atomic<u32>;
var<workgroup> wg_ship_hit: atomic<u32>;
var<workgroup> wg_base_out: u32;
var<workgroup> wg_shrapnel_base: u32;
var<workgroup> wg_fb_base: u32;

const TWO_PI: f32 = 6.28318530718;

fn pcg_hash(v: u32) -> u32 {
  var state = v * 747796405u + 2891336453u;
  var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn u01(h: u32) -> f32 {
  return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn tier_radius(size: u32) -> f32 {
  if (size == 64u) { return 28.0; }
  if (size == 48u) { return 21.0; }
  if (size == 32u) { return 14.0; }
  return 11.0;
}

fn make_rock_ep(x: f32, y: f32, vx: f32, vy: f32, size: u32, h: u32, dt: u32) -> Rock {
  let frame = (h % 32u) + 1u;
  let spin = select(-1, 1, ((h >> 8u) & 1u) == 0u);
  return back_project_rock(x, y, vx, vy, size, frame, spin, dt);
}

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(global_invocation_id) gid_v: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let lid = lid_v.x;
  let t_idx = gid_v.y * (nwg.x * 256u) + gid_v.x;
  let active_total = activeDispatchArgs.active_count;
  let in_range = t_idx < active_total;

  if (lid == 0u) {
    atomicStore(&wg_any_hit, 0u);
    atomicStore(&wg_child_alloc, 0u);
    atomicStore(&wg_shr_alloc, 0u);
    atomicStore(&wg_fb_alloc, 0u);
    atomicStore(&wg_dead_cnt, 0u);
    atomicStore(&wg_score_sum, 0u);
    atomicStore(&wg_k01_sum, 0u);
    atomicStore(&wg_k23_sum, 0u);
    atomicStore(&wg_bs_sum, 0u);
    atomicStore(&wg_ship_hit, 0u);
  }
  workgroupBarrier();

  var idx: u32 = 0u;
  var raw = Rock(0u, ROCK_DEAD_BIT);
  var is_alive = false;
  if (in_range && activeDispatchArgs.range_count > 0u) {
    var lo: u32 = 0u;
    var hi: u32 = activeDispatchArgs.range_count;
    while (lo + 1u < hi) {
      let mid = (lo + hi) >> 1u;
      if (activeRanges[mid].z <= t_idx) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    let rng = activeRanges[lo];
    let src_idx = rng.x + (t_idx - rng.z);
    idx = select(bucketRockIds[src_idx], src_idx, rng.w != 0u);
    raw = rocks[idx];
    is_alive = !rock_is_dead(raw.w1);
  }

  var rx: f32 = 0.0;
  var ry: f32 = 0.0;
  var rvx: f32 = 0.0;
  var rvy: f32 = 0.0;
  var rsize: u32 = 24u;
  var rframe: u32 = 1u;
  var rspin: i32 = 1;
  var my_out: u32 = 0u;
  var my_shrapnel: u32 = 0u;
  var my_fb: u32 = 0u;
  var my_child_off: u32 = 0u;
  var my_shr_off: u32 = 0u;
  var my_fb_off: u32 = 0u;
  var killed: bool = false;
  var deflected: bool = false;
  var impact_x: f32 = 0.0;
  var impact_y: f32 = 0.0;
  var rock_cx: f32 = 0.0;
  var rock_cy: f32 = 0.0;

  if (is_alive) {
    let pf = eval_rock_pos_frame(raw, uniforms.epoch_dt);
    rx = pf.x;
    ry = pf.y;
    rframe = u32(pf.z);
    let fsize = pf.w;
    rsize = u32(fsize);
    rspin = unpack_spin(raw.w1);
    rvx = unpack_vx(raw.w1);
    rvy = unpack_vy(raw.w1);

    let half = fsize * 0.5;
    let rcx = rx + half;
    let rcy = ry - half;
    rock_cx = rcx;
    rock_cy = rcy;
    let rad = tier_radius(rsize);

    var kill_by_shield = false;
    var kill_by_bullet = false;
    impact_x = rcx;
    impact_y = rcy;
    var impact_vx: f32 = 0.0;
    var impact_vy: f32 = 0.0;

    if (uniforms.shield_active != 0u) {
      let sdx = rcx - uniforms.ship_cx;
      let sdy = rcy - uniforms.ship_cy;
      let srad = 15.0 + rad;
      if (sdx * sdx + sdy * sdy <= srad * srad) {
        if (uniforms.repulsor_shield != 0u) {
          rvx = clamp(rvx - uniforms.ship_vx, -16.0, 16.0);
          rvy = clamp(rvy - uniforms.ship_vy, -16.0, 16.0);
          deflected = true;
        }
        if (uniforms.destructo_shield != 0u) {
          killed = true;
          kill_by_shield = true;
        }
      }
    } else if (uniforms.active_cell_mask[6].y != 0u) {
      let sdx = rcx - uniforms.ship_cx;
      let sdy = rcy - uniforms.ship_cy;
      let srad = 15.0 + rad;
      if (sdx * sdx + sdy * sdy < srad * srad) {
        atomicStore(&wg_any_hit, 1u);
        atomicStore(&wg_ship_hit, 1u);
      }
    }

    if (!killed) {
      let bcount = min(uniforms.bullet_count, 128u);
      if (bcount > 0u) {
        let brad = 3.0 + rad;
        let brad2 = brad * brad;
        if (bcount <= BULLET_GRID_THRESHOLD_U) {
          for (var b: u32 = 0u; b < bcount; b = b + 1u) {
            if (atomicLoad(&bulletDeadId[1024u + b]) != idx + 1u) { continue; }
            let bul = bulletData.bullets[b];
            let bid = bul.info.x;
            if (bid == 0u || bul.info.y == 0u) { continue; }
            let bpos = bul.pos_vel;
            let bcx = bpos.x + 4.0;
            let bcy = bpos.y - 4.0;
            let dx = rcx - bcx;
            let dy = rcy - bcy;
            if (dx * dx + dy * dy <= brad2) {
              let bslot = bid & 1023u;
              if (atomicLoad(&bulletDeadId[bslot]) != bid &&
                  atomicExchange(&bulletDeadId[bslot], bid) != bid) {
                killed = true;
                kill_by_bullet = true;
                impact_x = bcx;
                impact_y = bcy;
                impact_vx = bpos.z;
                impact_vy = bpos.w;
                break;
              }
            }
          }
        } else {
          let gx = clamp(i32(floor(rcx * (1.0 / 16.0))), 0, BULLET_GRID_COLS - 1);
          let gy = clamp(i32(floor(rcy * (1.0 / 16.0))), 0, BULLET_GRID_ROWS - 1);
          let gmask = bulletData.bullet_grid[u32(gy) * u32(BULLET_GRID_COLS) + u32(gx)];
          if ((gmask.x | gmask.y | gmask.z | gmask.w) != 0u) {
            for (var w: u32 = 0u; w < 4u; w = w + 1u) {
              var bits = gmask[w];
              while (bits != 0u) {
                let tz = countTrailingZeros(bits);
                bits &= bits - 1u;
                let b = (w << 5u) | tz;
                if (b >= bcount) { continue; }
                if (atomicLoad(&bulletDeadId[1024u + b]) != idx + 1u) { continue; }
                let bul = bulletData.bullets[b];
                let bid = bul.info.x;
                if (bid == 0u || bul.info.y == 0u) { continue; }
                let bpos = bul.pos_vel;
                let bcx = bpos.x + 4.0;
                let bcy = bpos.y - 4.0;
                let dx = rcx - bcx;
                let dy = rcy - bcy;
                // Geometry check BEFORE atomicLoad/atomicExchange eliminates >99.9% of global atomics
                if (dx * dx + dy * dy <= brad2) {
                  let bslot = bid & 1023u;
                  if (atomicLoad(&bulletDeadId[bslot]) != bid &&
                      atomicExchange(&bulletDeadId[bslot], bid) != bid) {
                    killed = true;
                    kill_by_bullet = true;
                    impact_x = bcx;
                    impact_y = bcy;
                    impact_vx = bpos.z;
                    impact_vy = bpos.w;
                    break;
                  }
                }
              }
              if (killed) { break; }
            }
          }
        }
      }
    }

    if (killed) {
      rocks[idx].w1 = raw.w1 | ROCK_DEAD_BIT;
      atomicStore(&wg_any_hit, 1u);

      if (kill_by_bullet) {
        rvx = clamp((rvx + impact_vx) * 0.5, -24.0, 24.0);
        rvy = clamp((rvy + impact_vy) * 0.5, -24.0, 24.0);
      }

      var my_score: u32 = 250u;
      var my_k01: u32 = 0u;
      var my_k23: u32 = 0u;
      var shrapnel_n: u32 = 12u;
      if (rsize == 64u) {
        my_score = 25u;
        my_k01 = 1u;
        my_out = 3u;
        shrapnel_n = 32u;
      } else if (rsize == 48u) {
        my_score = 75u;
        my_k01 = 65536u;
        my_out = 2u;
        shrapnel_n = 24u;
      } else if (rsize == 32u) {
        my_score = 150u;
        my_k23 = 1u;
        my_out = 2u;
        shrapnel_n = 16u;
      } else {
        my_score = 250u;
        my_k23 = 65536u;
        my_out = 0u;
        shrapnel_n = 12u;
      }

      if (uniforms.shrapnel_enabled != 0u && uniforms.shrapnel_cap > 0u) {
        my_shrapnel = shrapnel_n;
      }
      if (uniforms.fireball_enabled != 0u) {
        my_fb = 1u;
        my_fb_off = atomicAdd(&wg_fb_alloc, 1u);
      }
      if (my_out > 0u) {
        my_child_off = atomicAdd(&wg_child_alloc, my_out);
      }
      if (my_shrapnel > 0u) {
        my_shr_off = atomicAdd(&wg_shr_alloc, my_shrapnel);
      }
      atomicAdd(&wg_dead_cnt, 1u);
      atomicAdd(&wg_score_sum, my_score);
      if (my_k01 != 0u) { atomicAdd(&wg_k01_sum, my_k01); }
      if (my_k23 != 0u) { atomicAdd(&wg_k23_sum, my_k23); }
      if (kill_by_bullet) {
        atomicAdd(&wg_bs_sum, 1u);
      } else if (kill_by_shield) {
        atomicAdd(&wg_bs_sum, 65536u);
      }
    } else if (deflected) {
      rocks[idx].w1 = raw.w1 | ROCK_DEAD_BIT;
      atomicStore(&wg_any_hit, 1u);
      my_out = 1u;
      my_child_off = atomicAdd(&wg_child_alloc, 1u);
      atomicAdd(&wg_dead_cnt, 1u);
    }
  }

  workgroupBarrier();
  if (lid == 0u && atomicLoad(&wg_any_hit) != 0u) {
    let total_ch = atomicLoad(&wg_child_alloc);
    wg_base_out = select(0u, atomicAdd(&simState.tail_count, total_ch), total_ch > 0u);
    let total_dead = atomicLoad(&wg_dead_cnt);
    if (total_dead > 0u) {
      atomicAdd(&simState.dead_count, total_dead);
    }
    let wg_shr_total = atomicLoad(&wg_shr_alloc);
    if (wg_shr_total > 0u) {
      wg_shrapnel_base = atomicAdd(&counters.shrapnel_head, wg_shr_total);
      atomicMax(&counters.shrapnel_last_tick, uniforms.tick + 1u);
    } else {
      wg_shrapnel_base = 0u;
    }
    let wg_fb_total = atomicLoad(&wg_fb_alloc);
    if (wg_fb_total > 0u) {
      wg_fb_base = atomicAdd(&counters.fireball_head, wg_fb_total);
      atomicMax(&counters.fireball_last_tick, uniforms.tick + 1u);
    } else {
      wg_fb_base = 0u;
    }

    let s = atomicLoad(&wg_score_sum);
    if (s > 0u) {
      let old_lo = atomicAdd(&counters.score_lo, s);
      if (0xFFFFFFFFu - old_lo < s) {
        atomicAdd(&counters.score_hi, 1u);
      }
    }
    let k01 = atomicLoad(&wg_k01_sum);
    let k64 = k01 & 0xFFFFu;
    let k48 = k01 >> 16u;
    if (k64 > 0u) { atomicAdd(&counters.kills_64, k64); }
    if (k48 > 0u) { atomicAdd(&counters.kills_48, k48); }

    let k23 = atomicLoad(&wg_k23_sum);
    let k32 = k23 & 0xFFFFu;
    let k24 = k23 >> 16u;
    if (k32 > 0u) { atomicAdd(&counters.kills_32, k32); }
    if (k24 > 0u) { atomicAdd(&counters.kills_24, k24); }

    let bs = atomicLoad(&wg_bs_sum);
    let b_kills = bs & 0xFFFFu;
    let s_kills = bs >> 16u;
    if (b_kills > 0u) {
      atomicAdd(&counters.bullet_kills, b_kills);
      atomicAdd(&counters.bullets_hit, b_kills);
    }
    if (s_kills > 0u) {
      atomicAdd(&counters.shield_kills, s_kills);
    }
    if (atomicLoad(&wg_ship_hit) != 0u) {
      atomicAdd(&counters.ship_hit, 1u);
    }
  }
  workgroupBarrier();

  if (!killed && !deflected) {
    return;
  }

  if (killed && my_fb != 0u) {
    let fb_slot = uniforms.shrapnel_cap + ((wg_fb_base + my_fb_off) % GPU_FIREBALL_CAP_U);
    shrapnelOut[fb_slot] = Shrapnel(rock_cx - 12.0, rock_cy + 12.0, rvx, rvy, uniforms.tick + 1u, 0u);
  }

  if (killed && my_shrapnel > 0u) {
    let s_base = wg_shrapnel_base + my_shr_off;
    let birth = uniforms.tick + 1u;
    for (var k: u32 = 0u; k < my_shrapnel; k++) {
      let sh = pcg_hash((idx + 1u) * 37u + k * 101u + uniforms.tick * 7919u);
      let sh2 = pcg_hash(sh);
      let ang = f32(sh % 32u) * (TWO_PI / 32.0);
      let spd = u01(sh2) * 6.0;
      let slot = (s_base + k) % uniforms.shrapnel_cap;
      shrapnelOut[slot] = Shrapnel(impact_x, impact_y, cos(ang) * spd, sin(ang) * spd, birth, 0u);
    }
  }

  if (my_out > 0u) {
    let out_idx = wg_base_out + my_child_off;
    if (!killed) {
      if (out_idx < uniforms.max_rocks) {
        rocks[out_idx] = back_project_rock(rx, ry, rvx, rvy, rsize, rframe, rspin, uniforms.epoch_dt);
      }
      return;
    }
    let h_base = pcg_hash(idx ^ (uniforms.tick * 0x85EBCA6Bu));
    if (rsize == 64u) {
      if (out_idx < uniforms.max_rocks) {
        rocks[out_idx] = make_rock_ep(rx, ry, rvx, rvy, 48u, pcg_hash(h_base), uniforms.epoch_dt);
      }
      if (out_idx + 1u < uniforms.max_rocks) {
        rocks[out_idx + 1u] = make_rock_ep(rx + 16.0, ry - 32.0, rvx, -rvy, 32u, pcg_hash(h_base + 1u), uniforms.epoch_dt);
      }
      if (out_idx + 2u < uniforms.max_rocks) {
        rocks[out_idx + 2u] = make_rock_ep(rx + 40.0, ry - 16.0, -rvx, rvy, 24u, pcg_hash(h_base + 2u), uniforms.epoch_dt);
      }
    } else if (rsize == 48u) {
      if (out_idx < uniforms.max_rocks) {
        rocks[out_idx] = make_rock_ep(rx, ry, rvx, -rvy, 32u, pcg_hash(h_base), uniforms.epoch_dt);
      }
      if (out_idx + 1u < uniforms.max_rocks) {
        rocks[out_idx + 1u] = make_rock_ep(rx + 24.0, ry - 24.0, -rvx, rvy, 24u, pcg_hash(h_base + 1u), uniforms.epoch_dt);
      }
    } else if (rsize == 32u) {
      if (out_idx < uniforms.max_rocks) {
        rocks[out_idx] = make_rock_ep(rx, ry, rvx, rvy, 24u, pcg_hash(h_base), uniforms.epoch_dt);
      }
      if (out_idx + 1u < uniforms.max_rocks) {
        rocks[out_idx + 1u] = make_rock_ep(rx + 8.0, ry - 8.0, -rvx, -rvy, 24u, pcg_hash(h_base + 1u), uniforms.epoch_dt);
      }
    }
  }
}
`;

export const RENDER_EASY_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_RENDER_UNIFORMS_STRUCT}

struct Shrapnel {
  x: f32,
  y: f32,
  vx: f32,
  vy: f32,
  birth: u32,
  _pad: u32,
};

struct RenderGpuState {
  alive_count: u32,
  render_rocks: u32,
  shrapnel_count: u32,
  fireball_count: u32,
  dead_bullet_mask: vec4<u32>,
};

struct PassParams {
  pass_kind: u32, // 0=ship+bullets, 1=shrapnel, 2=rocks, 3=stars, 4=raster_rocks, 5=fireballs
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<uniform> gpuState: RenderGpuState;
@group(0) @binding(2) var<storage, read> rocks: array<Rock>;
@group(0) @binding(3) var<storage, read> shrapnel: array<Shrapnel>;
@group(0) @binding(4) var atlasSampler: sampler;
@group(0) @binding(5) var atlasTex: texture_2d<f32>;
@group(0) @binding(6) var rockRasterTex: texture_2d<f32>;

@group(1) @binding(0) var<uniform> passParams: PassParams;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) solid_color: vec4<f32>,
  @location(2) @interpolate(flat) use_solid: u32,
};

const QUAD = array<vec2<f32>, 6>(
  vec2<f32>(0.0, 0.0),
  vec2<f32>(1.0, 0.0),
  vec2<f32>(0.0, 1.0),
  vec2<f32>(1.0, 0.0),
  vec2<f32>(1.0, 1.0),
  vec2<f32>(0.0, 1.0)
);

const ATLAS_W: f32 = ${EASY_ATLAS_W}.0;
const ATLAS_H: f32 = ${EASY_ATLAS_H}.0;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
  var out: VsOut;
  out.pos = vec4<f32>(2.0, 2.0, 1.0, 1.0);
  out.uv = vec2<f32>(0.0, 0.0);
  out.solid_color = vec4<f32>(0.0);
  out.use_solid = 0u;

  let corner = QUAD[vid % 6u];
  var px: f32 = 0.0;
  var py: f32 = 0.0;
  var w: f32 = 0.0;
  var h: f32 = 0.0;
  var z: f32 = 0.99;
  var u0: f32 = 0.0;
  var v0: f32 = 0.0;

  if (passParams.pass_kind == 0u) {
    // Ship (instance 0) + Active Bullets (instances 1..bullet_count)
    if (iid == 0u) {
      if (u._pad_r1 != 0u) { return out; }
      px = round(u.ship_x);
      py = round(u.ship_y) - 32.0;
      w = 32.0;
      h = 32.0;
      z = 0.01;
      let d = (u.ship_dir - 1u) & 31u;
      u0 = f32(d * 32u);
      v0 = select(2240.0, 2272.0, u.ship_shield != 0u);
    } else {
      let bi = iid - 1u;
      if (bi >= min(u.bullet_count, 128u)) { return out; }
      let b = u.bullets[bi];
      let bid = b.info.x;
      if (bid == 0u) { return out; }
      let word = gpuState.dead_bullet_mask[bi >> 5u];
      if ((word & (1u << (bi & 31u))) != 0u) { return out; }
      px = round(b.pos_vel.x);
      py = round(b.pos_vel.y) - 8.0;
      w = 8.0;
      h = 8.0;
      z = 0.015;
      u0 = 0.0;
      v0 = 2304.0;
    }
  } else if (passParams.pass_kind == 1u) {
    if (u.draw_shrapnel == 0u || iid >= min(gpuState.shrapnel_count, min(u.shrapnel_cap, arrayLength(&shrapnel)))) { return out; }
    let s = shrapnel[iid];
    if (s.birth == 0u) { return out; }
    let born = s.birth - 1u;
    if (u.tick < born) { return out; }
    let age = u.tick - born;
    if (age >= 16u) { return out; }
    let sx = wrap_x(s.x + s.vx * f32(age));
    let sy = wrap_y(s.y - s.vy * f32(age), 2.0);
    px = round(sx);
    py = round(sy) - 2.0;
    w = 2.0;
    h = 2.0;
    z = 0.02;
    u0 = 16.0 + f32(age) * 2.0;
    v0 = 2304.0;
  } else if (passParams.pass_kind == 2u) {
    let total = min(gpuState.alive_count, arrayLength(&rocks));
    let render_n = min(gpuState.render_rocks, total);
    if (iid >= render_n) { return out; }
    // Front-to-back order (last rock on top -> smallest Z) for hardware Early-Z culling
    let rev_idx = total - 1u - iid;
    let r = rocks[rev_idx];
    if (rock_is_dead(r.w1)) { return out; }
    let pf = eval_rock_pos_frame(r, u.epoch_dt);
    let rsize = u32(pf.w);
    let rframe = u32(pf.z);
    let fsize = pf.w;
    px = round(pf.x);
    py = round(pf.y) - fsize;
    w = fsize;
    h = fsize;
    z = 0.05 + 0.85 * (f32(iid) / max(1.0, f32(render_n)));

    let rs_base = f32((u.rock_set_index % 8u) * 280u);
    let f = (rframe - 1u) & 31u;
    if (rsize == 64u) {
      u0 = f32((f & 15u) * 64u);
      v0 = rs_base + f32((f >> 4u) * 64u);
    } else if (rsize == 48u) {
      u0 = f32((f & 15u) * 48u);
      v0 = rs_base + 128.0 + f32((f >> 4u) * 48u);
    } else if (rsize == 32u) {
      u0 = f32(f * 32u);
      v0 = rs_base + 224.0;
    } else {
      u0 = f32(f * 24u);
      v0 = rs_base + 256.0;
    }
  } else if (passParams.pass_kind == 5u) {
    let fb_idx = u.shrapnel_cap + iid;
    if (u.draw_fireball == 0u || iid >= min(gpuState.fireball_count, ${GPU_FIREBALL_CAP}u) || fb_idx >= arrayLength(&shrapnel)) { return out; }
    let fb = shrapnel[fb_idx];
    if (fb.birth == 0u) { return out; }
    let born = fb.birth - 1u;
    if (u.tick < born) { return out; }
    let age = u.tick - born;
    if (age >= ${DEFAULTS.fireballFrames}u) { return out; }
    let fx = wrap_x(fb.x + fb.vx * f32(age));
    let fy = wrap_y(fb.y - fb.vy * f32(age), ${DEFAULTS.fireballSize}.0);
    px = round(fx);
    py = round(fy) - ${DEFAULTS.fireballSize}.0;
    w = ${DEFAULTS.fireballSize}.0;
    h = ${DEFAULTS.fireballSize}.0;
    z = 0.03;
    u0 = ${FIREBALL_ATLAS_X}.0 + f32(age) * ${DEFAULTS.fireballSize}.0;
    v0 = ${MISC_Y_OFFSET}.0;
  } else if (passParams.pass_kind == 4u) {
    if (iid != 0u) { return out; }
    px = 0.0;
    py = 0.0;
    w = 500.0;
    h = 400.0;
    z = 0.90;
    out.use_solid = 2u;
  } else {
    if (u.draw_stars == 0u || iid >= 100u) { return out; }
    let st = u.stars[iid];
    px = round(st.x);
    py = round(st.y);
    w = 1.0;
    h = 1.0;
    z = 0.95;
    out.use_solid = 1u;
    out.solid_color = unpack4x8unorm(st.rgba);
  }

  let sx = px + corner.x * w;
  let sy = py + corner.y * h;
  let ndc_x = (sx / 500.0) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sy / 400.0) * 2.0;
  out.pos = vec4<f32>(ndc_x, ndc_y, z, 1.0);
  out.uv = vec2<f32>((u0 + corner.x * w) / ATLAS_W, (v0 + corner.y * h) / ATLAS_H);
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  if (in.use_solid == 1u) {
    return in.solid_color;
  }
  if (in.use_solid == 2u) {
    let c = textureLoad(rockRasterTex, vec2<i32>(in.pos.xy), 0);
    if (c.a < 0.5) {
      discard;
    }
    return c;
  }
  let c = textureSampleLevel(atlasTex, atlasSampler, in.uv, 0.0);
  if (c.a < 0.5) {
    discard;
  }
  return c;
}
`;

// ---------------------------------------------------------------------------
// CPU Reference Oracle + Double-Buffered Async Counter Sync State Machine
// ---------------------------------------------------------------------------

function pcgHashJs(v) {
  let state = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const shift = ((state >>> 28) + 4) >>> 0;
  const word = Math.imul(((state >>> shift) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

function u01Js(h) {
  return (h & 0x00FFFFFF) / 16777216.0;
}

export function cpuSpawnWaveReference(waveNum, seed = 1) {
  const wave = Math.max(1, Math.trunc(Number(waveNum) || 1)) >>> 0;
  const count = computeWaveRockCount(wave);
  const fastRocks = wave % 3 === 0;
  const babyRocks = wave % 4 === 0;
  const size = babyRocks ? 24 : 64;
  const out = new Array(count);

  for (let idx = 0; idx < count; idx++) {
    const h0 = pcgHashJs((idx ^ Math.imul(wave, 0x9E3779B9) ^ (seed >>> 0)) >>> 0);
    const h1 = pcgHashJs(h0);
    const h2 = pcgHashJs(h1);
    const h3 = pcgHashJs(h2);
    const h4 = pcgHashJs(h3);
    const h5 = pcgHashJs(h4);
    const h6 = pcgHashJs(h5);

    let x;
    let y;
    if ((h0 & 1) === 0) {
      x = 32 - u01Js(h1) * 64;
      y = Math.floor(u01Js(h2) * VIRTUAL_HEIGHT);
    } else {
      x = Math.floor(u01Js(h1) * VIRTUAL_WIDTH);
      y = 32 - u01Js(h2) * 64;
    }

    let vx = u01Js(h3) * 5 - 2.5;
    let vy = u01Js(h4) * 5 - 2.5;
    if (fastRocks) {
      vx *= 2;
      vy *= 2;
    }
    const frame = (h5 % DIR_COUNT) + 1;
    const spin = (h6 & 1) === 0 ? 1 : -1;
    out[idx] = {
      x: wrapX(x),
      y: wrapY(y, size),
      vx,
      vy,
      size,
      frame,
      spin,
    };
  }
  return out;
}

export function createCounterState() {
  return new Uint32Array(COUNTERS_U32);
}

// Carry-safe 64-bit counter folding matching Counters + SimState layout:
// [0]=score_lo, [1]=score_hi, [2..5]=kills(64,48,32,24), [6]=bullet_kills, [7]=shield_kills,
// [8]=bullets_hit, [9]=shrapnel_head, [12]=dead_count, [13]=tail_count (SimState at bytes 48..64)
export function foldCounterBlock(u32View) {
  const scoreLo = BigInt(u32View[0] >>> 0);
  const scoreHi = BigInt(u32View[1] >>> 0);
  const deltaScore = (scoreHi << 32n) | scoreLo;
  const k64 = u32View[2] >>> 0;
  const k48 = u32View[3] >>> 0;
  const k32 = u32View[4] >>> 0;
  const k24 = u32View[5] >>> 0;
  const deadCount = u32View[12] >>> 0;
  const tailCount = u32View[13] >>> 0;
  const rocksAlive = (tailCount >= deadCount ? tailCount - deadCount : 0) >>> 0;
  return {
    deltaScore,
    kills: {
      64: k64,
      48: k48,
      32: k32,
      24: k24,
      total: k64 + k48 + k32 + k24,
    },
    bulletKills: u32View[6] >>> 0,
    shieldKills: u32View[7] >>> 0,
    bulletsHit: u32View[8] >>> 0,
    shrapnelHead: u32View[9] >>> 0,
    shipHit: (u32View[10] >>> 0) > 0,
    shipHitCount: u32View[10] >>> 0,
    replenishedCount: u32View[11] >>> 0,
    deadCount,
    tailCount,
    rocksAlive,
  };
}

export function addCarrySafeScore(countersU32, addScore) {
  const s = addScore >>> 0;
  if (s === 0) return;
  const oldLo = countersU32[0] >>> 0;
  const nextLo = (oldLo + s) >>> 0;
  countersU32[0] = nextLo;
  if (0xFFFFFFFF - oldLo < s) {
    countersU32[1] = (countersU32[1] + 1) >>> 0;
  }
}

export function cpuStepEasyReference(rocksIn, uniforms, countersU32, bulletDeadIds) {
  const rocksOut = [];
  const tick = (uniforms.tick || 0) >>> 0;
  const bullets = uniforms.bullets || [];
  const bcount = Math.min(bullets.length, MAX_GPU_BULLETS);
  const shrapnelSpawned = [];
  const bulletWinners = new Int32Array(bcount);
  bulletWinners.fill(-1);

  if (bcount > 0) {
    for (let i = rocksIn.length - 1; i >= 0; i--) {
      const src = rocksIn[i];
      const vx = Math.max(-24, Math.min(24, src.vx));
      const vy = Math.max(-24, Math.min(24, src.vy));
      const x = wrapX(src.x + vx);
      const y = wrapY(src.y - vy, src.size);
      const half = src.size * 0.5;
      const rcx = x + half;
      const rcy = y - half;
      const rad = (ROCK_TIERS[src.size] || ROCK_TIERS[24]).radius;
      if (uniforms.shieldActive && uniforms.destructoShield) {
        const sdx = rcx - uniforms.shipCx;
        const sdy = rcy - uniforms.shipCy;
        const srad = 15 + rad;
        if (sdx * sdx + sdy * sdy <= srad * srad) continue;
      }
      const brad2 = (3 + rad) * (3 + rad);
      for (let b = 0; b < bcount; b++) {
        if (bulletWinners[b] !== -1) continue;
        const bul = bullets[b];
        if (!bul || !bul.id) continue;
        const bslot = bul.id & 1023;
        if (bulletDeadIds[bslot] === (bul.id >>> 0)) continue;
        const dx = rcx - (bul.x + 4);
        const dy = rcy - (bul.y - 4);
        if (dx * dx + dy * dy <= brad2) {
          bulletWinners[b] = i;
        }
      }
    }
  }

  for (let i = 0; i < rocksIn.length; i++) {
    const src = rocksIn[i];
    let vx = Math.max(-24, Math.min(24, src.vx));
    let vy = Math.max(-24, Math.min(24, src.vy));
    const x = wrapX(src.x + vx);
    const y = wrapY(src.y - vy, src.size);
    const frame = wrapDir(src.frame + src.spin);
    const r = { x, y, vx, vy, size: src.size, frame, spin: src.spin };

    const half = r.size * 0.5;
    const rcx = r.x + half;
    const rcy = r.y - half;
    const tier = ROCK_TIERS[r.size] || ROCK_TIERS[24];
    const rad = tier.radius;

    let killed = false;
    let killByShield = false;
    let killByBullet = false;
    let impactVx = 0;
    let impactVy = 0;
    let impactX = rcx;
    let impactY = rcy;

    if (uniforms.shieldActive) {
      const sdx = rcx - uniforms.shipCx;
      const sdy = rcy - uniforms.shipCy;
      const srad = 15 + rad;
      if (sdx * sdx + sdy * sdy <= srad * srad) {
        if (uniforms.repulsorShield) {
          r.vx = Math.max(-16, Math.min(16, r.vx - uniforms.shipVx));
          r.vy = Math.max(-16, Math.min(16, r.vy - uniforms.shipVy));
        }
        if (uniforms.destructoShield) {
          killed = true;
          killByShield = true;
        }
      }
    } else if (uniforms.shipVulnerable) {
      const sdx = rcx - uniforms.shipCx;
      const sdy = rcy - uniforms.shipCy;
      const srad = 15 + rad;
      if (sdx * sdx + sdy * sdy < srad * srad) {
        countersU32[10] = (countersU32[10] + 1) >>> 0;
      }
    }

    if (!killed) {
      const brad2 = (3 + rad) * (3 + rad);
      for (let b = 0; b < bcount; b++) {
        if (bulletWinners[b] !== i) continue;
        const bul = bullets[b];
        if (!bul || !bul.id) continue;
        const bslot = bul.id & 1023;
        if (bulletDeadIds[bslot] === (bul.id >>> 0)) continue;
        const bcx = bul.x + 4;
        const bcy = bul.y - 4;
        const dx = rcx - bcx;
        const dy = rcy - bcy;
        if (dx * dx + dy * dy <= brad2) {
          bulletDeadIds[bslot] = bul.id >>> 0;
          killed = true;
          killByBullet = true;
          impactVx = bul.vx;
          impactVy = bul.vy;
          impactX = bcx;
          impactY = bcy;
          break;
        }
      }
    }

    if (!killed) {
      rocksOut.push(r);
      continue;
    }

    if (killByBullet) {
      r.vx = (r.vx + impactVx) * 0.5;
      r.vy = (r.vy + impactVy) * 0.5;
      countersU32[6] = (countersU32[6] + 1) >>> 0;
      countersU32[8] = (countersU32[8] + 1) >>> 0;
    } else if (killByShield) {
      countersU32[7] = (countersU32[7] + 1) >>> 0;
    }

    addCarrySafeScore(countersU32, tier.score);
    if (r.size === 64) countersU32[2] = (countersU32[2] + 1) >>> 0;
    else if (r.size === 48) countersU32[3] = (countersU32[3] + 1) >>> 0;
    else if (r.size === 32) countersU32[4] = (countersU32[4] + 1) >>> 0;
    else countersU32[5] = (countersU32[5] + 1) >>> 0;

    if (uniforms.shrapnelEnabled) {
      countersU32[9] = (countersU32[9] + tier.shrapnel) >>> 0;
      shrapnelSpawned.push({ x: impactX, y: impactY, count: tier.shrapnel });
    }

    const hBase = pcgHashJs((i ^ Math.imul(tick, 0x85EBCA6B)) >>> 0);
    const makeChild = (cx, cy, cvx, cvy, csize, h) => ({
      x: wrapX(cx),
      y: wrapY(cy, csize),
      vx: Math.max(-24, Math.min(24, cvx)),
      vy: Math.max(-24, Math.min(24, cvy)),
      size: csize,
      frame: (h % DIR_COUNT) + 1,
      spin: ((h >>> 8) & 1) === 0 ? 1 : -1,
    });

    if (r.size === 64) {
      rocksOut.push(makeChild(r.x, r.y, r.vx, r.vy, 48, pcgHashJs(hBase)));
      rocksOut.push(makeChild(r.x + 16, r.y - 32, r.vx, -r.vy, 32, pcgHashJs(hBase + 1)));
      rocksOut.push(makeChild(r.x + 40, r.y - 16, -r.vx, r.vy, 24, pcgHashJs(hBase + 2)));
    } else if (r.size === 48) {
      rocksOut.push(makeChild(r.x, r.y, r.vx, -r.vy, 32, pcgHashJs(hBase)));
      rocksOut.push(makeChild(r.x + 24, r.y - 24, -r.vx, r.vy, 24, pcgHashJs(hBase + 1)));
    } else if (r.size === 32) {
      rocksOut.push(makeChild(r.x, r.y, r.vx, r.vy, 24, pcgHashJs(hBase)));
      rocksOut.push(makeChild(r.x + 8, r.y - 8, -r.vx, -r.vy, 24, pcgHashJs(hBase + 1)));
    }
  }

  countersU32[13] = rocksOut.length >>> 0;
  return { rocksOut, shrapnelSpawned };
}

// Double-buffered non-blocking sync scheduler state machine.
// Coordinates 2 staging slots ('idle' | 'mapping'), periodic every-N-tick + adaptive wall-clock syncs,
// immediate forced flushes (wave clear / toggle-off / save), and stale-wave token rejection.
export function createSyncScheduler({ syncIntervalTicks = DEFAULT_GPU_SYNC_TICKS, adaptiveWallMs = 150, now = null } = {}) {
  let interval = sanitizeSyncTicks(syncIntervalTicks);
  const wallMs = Math.max(16, Math.trunc(Number(adaptiveWallMs) || 150));
  const nowFn = typeof now === 'function'
    ? now
    : () => (typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now());
  let ticksSinceSync = 0;
  let waveToken = 1;
  const slots = ['idle', 'idle'];
  let nextSlot = 0;
  let inFlightCount = 0;
  let lastSyncTimeMs = nowFn();

  return {
    getInterval: () => interval,
    getAdaptiveWallMs: () => wallMs,
    getLastSyncTimeMs: () => lastSyncTimeMs,
    setIntervalTicks(n) {
      interval = sanitizeSyncTicks(n);
      return interval;
    },
    getTicksSinceSync: () => ticksSinceSync,
    getWaveToken: () => waveToken,
    getSlotStates: () => [slots[0], slots[1]],
    isBusy: () => inFlightCount > 0,
    onWaveReset() {
      waveToken++;
      ticksSinceSync = 0;
      lastSyncTimeMs = nowFn();
    },
    onTickDispatched({ force = false, ticks = 1, adaptive = false, nowMs = null } = {}) {
      const stepN = Math.max(1, Math.trunc(Number(ticks) || 1));
      ticksSinceSync += stepN;
      const curMs = nowMs === null || nowMs === undefined ? nowFn() : Number(nowMs);
      const wallDue = Boolean(adaptive && Number.isFinite(curMs) && (curMs - lastSyncTimeMs >= wallMs));
      if (!force && !wallDue && ticksSinceSync < interval) {
        return { shouldSync: false, slot: -1, waveToken };
      }
      let chosen = -1;
      for (let i = 0; i < 2; i++) {
        const idx = (nextSlot + i) & 1;
        if (slots[idx] === 'idle') {
          chosen = idx;
          break;
        }
      }
      if (chosen === -1) {
        // Both staging slots currently mapping; defer to next tick without stalling GPU.
        return { shouldSync: false, slot: -1, waveToken, backpressure: true };
      }
      slots[chosen] = 'mapping';
      nextSlot = chosen ^ 1;
      inFlightCount++;
      ticksSinceSync = 0;
      lastSyncTimeMs = Number.isFinite(curMs) ? curMs : nowFn();
      return { shouldSync: true, slot: chosen, waveToken, wallDue: !force && wallDue };
    },
    completeSlot(slot, token) {
      if (slot !== 0 && slot !== 1) return { accepted: false };
      if (slots[slot] === 'mapping') {
        slots[slot] = 'idle';
        inFlightCount = Math.max(0, inFlightCount - 1);
      }
      return { accepted: token === waveToken };
    },
    reset() {
      ticksSinceSync = 0;
      waveToken++;
      slots[0] = 'idle';
      slots[1] = 'idle';
      inFlightCount = 0;
      lastSyncTimeMs = nowFn();
    },
  };
}
