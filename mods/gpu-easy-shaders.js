/*
 * WGSL compute/render shaders, packed sprite-atlas helpers, and deterministic CPU
 * reference oracle for the opt-in WebGPU Easy-Mode compute engine.
 *
 * Pure ES module with zero DOM/WebGPU global dependencies so Node unit tests can
 * verify shader bindings, carry-safe 64-bit counter reductions, rock-split math,
 * and double-buffered mapAsync sync state transitions headlessly.
 */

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
  WGSL_ANALYTICAL_BALLISTICS_HELPERS,
  buildActiveCellMask208,
  computeEpochInterval,
  computeEpochRockMaxSpeed,
  wrapX,
  wrapY,
} from '../src/spatial_ballistics.js';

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
  buildActiveCellMask208,
  computeEpochInterval,
  computeEpochRockMaxSpeed,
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
export const BULLET_GRID_COLS = TEMPORAL_GRID_COLS;
export const BULLET_GRID_ROWS = TEMPORAL_GRID_ROWS;
export const BULLET_GRID_CELLS = TEMPORAL_GRID_CELLS; // 208 cells (32x32 px)
export const STEP_UNIFORM_HEADER_U32S = 12;
export const STEP_BULLETS_U32_OFFSET = STEP_UNIFORM_HEADER_U32S + BULLET_GRID_CELLS * 4; // 844
export const STEP_EPOCH_META_U32_OFFSET = STEP_BULLETS_U32_OFFSET + MAX_GPU_BULLETS * 8; // 1868 (epoch_dt, fast_rocks, _p0, _p1)
export const STEP_EPOCH_MASK_U32_OFFSET = STEP_EPOCH_META_U32_OFFSET + 4; // 1872 (8 u32 = 256 bits)
export const STEP_UNIFORM_BYTES = (STEP_EPOCH_MASK_U32_OFFSET + 8) * 4; // 7520 bytes
export const STEP_UNIFORM_STRIDE = Math.ceil(STEP_UNIFORM_BYTES / 256) * 256; // 7680 bytes (256B aligned)
export const GPU_Z_SLABS = 32;
export const GPU_BUCKET_CELLS = TEMPORAL_GRID_CELLS + 1; // 208 spatial cells + 1 fast-hot bucket (#208)
export const GPU_BUCKET_SLOTS = GPU_Z_SLABS * GPU_BUCKET_CELLS; // 6688 slots
export const EPOCH_REBUILD_UNIFORM_STRIDE = 256;
export const EPOCH_REBUILD_UNIFORM_SLOTS = 4;
export const ACTIVE_RANGE_BYTES = 16;
export const BULLET_DEAD_TABLE_LEN = 1024;
export const GPU_SHRAPNEL_CAP = 16384;
export const MOBILE_GPU_SHRAPNEL_CAP = 2048;
export const MOBILE_MAX_RENDER_ROCKS = 1536;
export const DESKTOP_MAX_RENDER_ROCKS = 8192;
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

export function buildBulletBitmaskGrid(bullets, start, bcount, outU32, gridOffsetU32) {
  outU32.fill(0, gridOffsetU32, gridOffsetU32 + BULLET_GRID_CELLS * 4);
  const count = Math.min(bcount | 0, MAX_GPU_BULLETS);
  for (let b = 0; b < count; b++) {
    const bul = bullets[start + b];
    if (!bul || !bul._gpuId || bul.dead) continue;
    const bcx = bul.x + 4;
    const bcy = bul.y - 4;
    const gx0 = Math.max(0, Math.min(BULLET_GRID_COLS - 1, Math.floor((bcx - 31.5) / 32)));
    const gx1 = Math.max(0, Math.min(BULLET_GRID_COLS - 1, Math.floor((bcx + 31.5) / 32)));
    const gy0 = Math.max(0, Math.min(BULLET_GRID_ROWS - 1, Math.floor((bcy - 31.5) / 32)));
    const gy1 = Math.max(0, Math.min(BULLET_GRID_ROWS - 1, Math.floor((bcy + 31.5) / 32)));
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
export const EASY_ATLAS_H = 2320;
const ROCKSET_STRIDE_H = 280; // 128 (64px) + 96 (48px) + 32 (32px) + 24 (24px)
const SHIP_Y_OFFSET = ROCKSET_COUNT * ROCKSET_STRIDE_H; // 2240
const SHIELD_Y_OFFSET = SHIP_Y_OFFSET + 32; // 2272
const MISC_Y_OFFSET = SHIELD_Y_OFFSET + 32; // 2304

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
const BULLET_GRID_COLS: i32 = 16;
const BULLET_GRID_ROWS: i32 = 13;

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
  bullet_grid: array<vec4<u32>, 208>,
  bullets: array<BulletUniform, 128>,
  epoch_dt: u32,
  fast_rocks: u32,
  _pad_ep0: u32,
  _pad_ep1: u32,
  active_cell_mask: array<vec4<u32>, 2>,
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
      rocksOut[out_idx] = rebase_rock(r, epochParams.prev_dt);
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
  let slab = min((idx * GPU_Z_SLABS_U) / max(snap, 1u), GPU_Z_SLABS_U - 1u);
  let vx = unpack_vx(r.w1);
  let vy = unpack_vy(r.w1);
  var cell: u32 = TEMPORAL_GRID_CELLS_U;
  if (abs(vx) <= epochParams.max_speed && abs(vy) <= epochParams.max_speed) {
    cell = rock_cell_u32(unpack_x(r.w0), unpack_y(r.w0), f32(unpack_size(r.w1)));
  }
  atomicAdd(&slabCellCounts[slab * GPU_BUCKET_CELLS_U + cell], 1u);
}
`;

export const PREFIX_SUM_BUCKETS_WGSL = /* wgsl */ `
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> slabCellCounts: array<u32>;
@group(0) @binding(1) var<storage, read_write> slabCellStart: array<u32>;
@group(0) @binding(2) var<storage, read_write> slabCellWrite: array<u32>;
@group(0) @binding(3) var<storage, read_write> simState: SimState;

var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_chunk_totals: array<u32, 256>;
var<workgroup> wg_chunk_offsets: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let chunks: u32 = (GPU_BUCKET_SLOTS_U + 255u) / 256u; // 27

  for (var c: u32 = 0u; c < chunks; c = c + 1u) {
    let i = c * 256u + lid;
    let v = select(0u, slabCellCounts[i], i < GPU_BUCKET_SLOTS_U);
    wg_scan[lid] = v;
    workgroupBarrier();

    for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
      let val = select(0u, wg_scan[lid - offset], lid >= offset);
      workgroupBarrier();
      wg_scan[lid] += val;
      workgroupBarrier();
    }

    if (lid == 255u) {
      wg_chunk_totals[c] = wg_scan[255u];
    }
    if (i < GPU_BUCKET_SLOTS_U) {
      slabCellStart[i] = wg_scan[lid] - v;
    }
    workgroupBarrier();
  }

  let ct = select(0u, wg_chunk_totals[lid], lid < chunks);
  wg_scan[lid] = ct;
  workgroupBarrier();
  for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
    let val = select(0u, wg_scan[lid - offset], lid >= offset);
    workgroupBarrier();
    wg_scan[lid] += val;
    workgroupBarrier();
  }
  if (lid <= chunks) {
    wg_chunk_offsets[lid] = wg_scan[lid] - ct;
  }
  workgroupBarrier();

  for (var c: u32 = 0u; c < chunks; c = c + 1u) {
    let i = c * 256u + lid;
    if (i < GPU_BUCKET_SLOTS_U) {
      let ex = wg_chunk_offsets[c] + slabCellStart[i];
      slabCellStart[i] = ex;
      slabCellWrite[i] = ex;
    }
  }

  if (lid == 0u) {
    slabCellStart[GPU_BUCKET_SLOTS_U] = wg_chunk_offsets[chunks];
    simState.epoch_rock_count = simState.snap_tail;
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
  let slab = min((idx * GPU_Z_SLABS_U) / max(snap, 1u), GPU_Z_SLABS_U - 1u);
  let vx = unpack_vx(r.w1);
  let vy = unpack_vy(r.w1);
  var cell: u32 = TEMPORAL_GRID_CELLS_U;
  if (abs(vx) <= epochParams.max_speed && abs(vy) <= epochParams.max_speed) {
    cell = rock_cell_u32(unpack_x(r.w0), unpack_y(r.w0), f32(unpack_size(r.w1)));
  }
  let out_pos = atomicAdd(&slabCellWrite[slab * GPU_BUCKET_CELLS_U + cell], 1u);
  if (out_pos < dispatchArgs.max_rocks) {
    bucketRockIds[out_pos] = idx;
  }
}
`;

export const BUILD_ACTIVE_PREP_WGSL = /* wgsl */ `
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> simState: SimState;
@group(0) @binding(1) var<storage, read> slabCellStart: array<u32>;
@group(0) @binding(2) var<storage, read_write> activeRanges: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> activeDispatchArgs: ActiveDispatchArgs;
@group(0) @binding(4) var<uniform> uniforms: StepUniforms;

var<workgroup> wg_r_scan: array<u32, 256>;
var<workgroup> wg_c_scan: array<u32, 256>;
var<workgroup> wg_r_chunk_tot: array<u32, 256>;
var<workgroup> wg_c_chunk_tot: array<u32, 256>;
var<workgroup> wg_r_chunk_off: array<u32, 256>;
var<workgroup> wg_c_chunk_off: array<u32, 256>;

fn is_bucket_active(cell: u32) -> bool {
  if (cell >= 208u) {
    return true;
  }
  let word = cell >> 5u;
  let bit = 1u << (cell & 31u);
  let vec = uniforms.active_cell_mask[word >> 2u];
  var m: u32 = vec.x;
  let lane = word & 3u;
  if (lane == 1u) { m = vec.y; }
  else if (lane == 2u) { m = vec.z; }
  else if (lane == 3u) { m = vec.w; }
  return (m & bit) != 0u;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let total_slots: u32 = GPU_BUCKET_SLOTS_U + 1u; // 6689 (includes hotTail)
  let chunks: u32 = (total_slots + 255u) / 256u;   // 27
  let tail = min(simState.tail_count, uniforms.max_rocks);
  let ep = min(simState.epoch_rock_count, tail);

  for (var c: u32 = 0u; c < chunks; c = c + 1u) {
    let i = c * 256u + lid;
    var cnt: u32 = 0u;
    if (i < GPU_BUCKET_SLOTS_U) {
      let slab = i / GPU_BUCKET_CELLS_U;
      let cell = i - slab * GPU_BUCKET_CELLS_U;
      if (is_bucket_active(cell)) {
        let s0 = slabCellStart[i];
        let s1 = slabCellStart[i + 1u];
        cnt = select(0u, s1 - s0, s1 > s0);
      }
    } else if (i == GPU_BUCKET_SLOTS_U) {
      cnt = tail - ep;
    }
    let has_r: u32 = select(0u, 1u, cnt > 0u);
    wg_r_scan[lid] = has_r;
    wg_c_scan[lid] = cnt;
    workgroupBarrier();

    for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
      let vr = select(0u, wg_r_scan[lid - offset], lid >= offset);
      let vc = select(0u, wg_c_scan[lid - offset], lid >= offset);
      workgroupBarrier();
      wg_r_scan[lid] += vr;
      wg_c_scan[lid] += vc;
      workgroupBarrier();
    }

    if (lid == 255u) {
      wg_r_chunk_tot[c] = wg_r_scan[255u];
      wg_c_chunk_tot[c] = wg_c_scan[255u];
    }
    workgroupBarrier();
  }

  let rt = select(0u, wg_r_chunk_tot[lid], lid < chunks);
  let ct = select(0u, wg_c_chunk_tot[lid], lid < chunks);
  wg_r_scan[lid] = rt;
  wg_c_scan[lid] = ct;
  workgroupBarrier();
  for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
    let vr = select(0u, wg_r_scan[lid - offset], lid >= offset);
    let vc = select(0u, wg_c_scan[lid - offset], lid >= offset);
    workgroupBarrier();
    wg_r_scan[lid] += vr;
    wg_c_scan[lid] += vc;
    workgroupBarrier();
  }
  if (lid <= chunks) {
    wg_r_chunk_off[lid] = wg_r_scan[lid] - rt;
    wg_c_chunk_off[lid] = wg_c_scan[lid] - ct;
  }
  workgroupBarrier();

  for (var c: u32 = 0u; c < chunks; c = c + 1u) {
    let i = c * 256u + lid;
    var src_start: u32 = 0u;
    var cnt: u32 = 0u;
    if (i < GPU_BUCKET_SLOTS_U) {
      let slab = i / GPU_BUCKET_CELLS_U;
      let cell = i - slab * GPU_BUCKET_CELLS_U;
      if (is_bucket_active(cell)) {
        let s0 = slabCellStart[i];
        let s1 = slabCellStart[i + 1u];
        if (s1 > s0) {
          src_start = s0;
          cnt = s1 - s0;
        }
      }
    } else if (i == GPU_BUCKET_SLOTS_U) {
      src_start = ep;
      cnt = tail - ep;
    }
    let has_r: u32 = select(0u, 1u, cnt > 0u);
    wg_r_scan[lid] = has_r;
    wg_c_scan[lid] = cnt;
    workgroupBarrier();

    for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
      let vr = select(0u, wg_r_scan[lid - offset], lid >= offset);
      let vc = select(0u, wg_c_scan[lid - offset], lid >= offset);
      workgroupBarrier();
      wg_r_scan[lid] += vr;
      wg_c_scan[lid] += vc;
      workgroupBarrier();
    }

    if (cnt > 0u) {
      let out_r = wg_r_chunk_off[c] + (wg_r_scan[lid] - has_r);
      let out_d = wg_c_chunk_off[c] + (wg_c_scan[lid] - cnt);
      activeRanges[out_r] = vec4<u32>(src_start, cnt, out_d, select(0u, 1u, i == GPU_BUCKET_SLOTS_U));
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let total_active = wg_c_chunk_off[chunks];
    let range_count = wg_r_chunk_off[chunks];
    let total_wgs = (total_active + 255u) / 256u;
    let wx = min(total_wgs, 65535u);
    let safe_wx = max(wx, 1u);
    activeDispatchArgs.x = wx;
    activeDispatchArgs.y = select(0u, (total_wgs + safe_wx - 1u) / safe_wx, total_wgs > 0u);
    activeDispatchArgs.z = 1u;
    activeDispatchArgs.active_count = total_active;
    activeDispatchArgs.range_count = range_count;
  }
}
`;

export const BUILD_ACTIVE_SCATTER_WGSL = /* wgsl */ `
${WGSL_SIM_STRUCTS}

@group(0) @binding(0) var<storage, read> activeRanges: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> bucketRockIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> activeRockIds: array<u32>;
@group(0) @binding(3) var<storage, read> activeDispatchArgs: ActiveDispatchArgs;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid_v: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let t = gid_v.y * (nwg.x * 256u) + gid_v.x;
  if (t >= activeDispatchArgs.active_count || activeDispatchArgs.range_count == 0u) {
    return;
  }
  var lo: u32 = 0u;
  var hi: u32 = activeDispatchArgs.range_count;
  while (lo + 1u < hi) {
    let mid = (lo + hi) >> 1u;
    if (activeRanges[mid].z <= t) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  let rng = activeRanges[lo];
  let src_idx = rng.x + (t - rng.z);
  activeRockIds[t] = select(bucketRockIds[src_idx], src_idx, rng.w != 0u);
}
`;

export const COMPUTE_RASTER_WGSL = /* wgsl */ `
${WGSL_ROCK_PACK_HELPERS}
${WGSL_SIM_STRUCTS}

struct BulletUniformR {
  pos_vel: vec4<f32>,
  info: vec4<u32>,
};

struct StarUniformR {
  xy_rgb: vec4<f32>,
  extra: vec4<f32>,
};

struct RenderUniformsR {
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
  bullets: array<BulletUniformR, 128>,
  stars: array<StarUniformR, 100>,
};

@group(0) @binding(0) var<uniform> u: RenderUniformsR;
@group(0) @binding(1) var<storage, read> simState: SimState;
@group(0) @binding(2) var<storage, read> rocks: array<Rock>;
@group(0) @binding(3) var<storage, read> slabCellStart: array<u32>;
@group(0) @binding(4) var<storage, read> bucketRockIds: array<u32>;
@group(0) @binding(5) var atlasTex: texture_2d<f32>;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba8unorm, write>;

var<workgroup> wg_cells: array<u32, 209>;
var<workgroup> wg_cell_count: u32;
var<workgroup> wg_tail: u32;
var<workgroup> wg_ep: u32;
var<workgroup> wg_uncovered_u: u32;
var<workgroup> wg_cell_off: array<u32, 256>;
var<workgroup> wg_slab_total: u32;
var<workgroup> wg_uncovered: atomic<u32>;
var<workgroup> wg_rock_cnt: atomic<u32>;
var<workgroup> wg_rocks: array<vec4<i32>, 256>;
var<workgroup> wg_rock_ids: array<u32, 256>;

fn stamp_rect_tile(mask: ptr<function, array<u32, 7>>, x_min: f32, x_max: f32, y_min: f32, y_max: f32) {
  let gx0 = clamp(i32(floor(x_min * (1.0 / 32.0))), 0, i32(TEMPORAL_GRID_COLS_U) - 1);
  let gx1 = clamp(i32(floor(x_max * (1.0 / 32.0))), 0, i32(TEMPORAL_GRID_COLS_U) - 1);
  let gy0 = clamp(i32(floor(y_min * (1.0 / 32.0))), 0, i32(TEMPORAL_GRID_ROWS_U) - 1);
  let gy1 = clamp(i32(floor(y_max * (1.0 / 32.0))), 0, i32(TEMPORAL_GRID_ROWS_U) - 1);
  for (var gy: i32 = gy0; gy <= gy1; gy = gy + 1) {
    let row_base = u32(gy) * TEMPORAL_GRID_COLS_U;
    for (var gx: i32 = gx0; gx <= gx1; gx = gx + 1) {
      let cell = row_base + u32(gx);
      let w = cell >> 5u;
      (*mask)[w] = (*mask)[w] | (1u << (cell & 31u));
    }
  }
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

@compute @workgroup_size(16, 16)
fn main(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let lid = lid_v.y * 16u + lid_v.x;
  let tx = wgid.x;
  let ty = wgid.y;
  let tile_x0_i = i32(tx * 32u);
  let tile_y0_i = i32(ty * 32u);
  let tile_x1_i = min(tile_x0_i + 32, 500);
  let tile_y1_i = min(tile_y0_i + 32, 400);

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
  var col0 = vec4<f32>(0.0);
  var col1 = vec4<f32>(0.0);
  var col2 = vec4<f32>(0.0);
  var col3 = vec4<f32>(0.0);

  let rs_base = (u.rock_set_index % 8u) * 280u;

  if (lid == 0u) {
    let t_raw = min(simState.tail_count, arrayLength(&rocks));
    wg_tail = t_raw;
    wg_ep = min(simState.epoch_rock_count, t_raw);
    let tcx = f32(tile_x0_i) + 16.0;
    let tcy = f32(tile_y0_i) + 16.0;
    let drift = f32(u.epoch_dt) * select(2.5, 5.0, u.fast_rocks != 0u);
    let margin = 16.0 + 32.0 + drift + 2.0;
    let x_min = tcx - margin;
    let x_max = tcx + margin;
    let y_min = tcy - margin;
    let y_max = tcy + margin;

    var mask = array<u32, 7>(0u, 0u, 0u, 0u, 0u, 0u, 0u);
    stamp_rect_tile(&mask, x_min, x_max, y_min, y_max);
    let wl = x_min < 32.0;
    let wr = x_max >= FIELD_W - 32.0;
    let wt = y_min < 32.0;
    let wb = y_max >= FIELD_H - 64.0;
    if (wl) { stamp_rect_tile(&mask, x_min + FIELD_W, x_max + FIELD_W, y_min, y_max); }
    if (wr) { stamp_rect_tile(&mask, x_min - FIELD_W, x_max - FIELD_W, y_min, y_max); }
    if (wt) { stamp_rect_tile(&mask, x_min, x_max, y_min + FIELD_H, y_max + FIELD_H); }
    if (wb) { stamp_rect_tile(&mask, x_min, x_max, y_min - FIELD_H, y_max - FIELD_H); }
    if (wl && wt) { stamp_rect_tile(&mask, x_min + FIELD_W, x_max + FIELD_W, y_min + FIELD_H, y_max + FIELD_H); }
    if (wl && wb) { stamp_rect_tile(&mask, x_min + FIELD_W, x_max + FIELD_W, y_min - FIELD_H, y_max - FIELD_H); }
    if (wr && wt) { stamp_rect_tile(&mask, x_min - FIELD_W, x_max - FIELD_W, y_min + FIELD_H, y_max + FIELD_H); }
    if (wr && wb) { stamp_rect_tile(&mask, x_min - FIELD_W, x_max - FIELD_W, y_min - FIELD_H, y_max - FIELD_H); }

    var cnt: u32 = 0u;
    for (var w: u32 = 0u; w < 7u; w = w + 1u) {
      var bits = mask[w];
      while (bits != 0u) {
        let tz = countTrailingZeros(bits);
        bits &= bits - 1u;
        let cell = (w << 5u) | tz;
        if (cell < TEMPORAL_GRID_CELLS_U) {
          wg_cells[cnt] = cell;
          cnt += 1u;
        }
      }
    }
    wg_cells[cnt] = TEMPORAL_GRID_CELLS_U; // fast-hot bucket 208
    wg_cell_count = cnt + 1u;
  }
  let tail = workgroupUniformLoad(&wg_tail);
  let ep = workgroupUniformLoad(&wg_ep);
  let n_cells = workgroupUniformLoad(&wg_cell_count);

  if (tail > 0u) {
    // 1. Stream hotTail [ep .. tail) first (highest rockIdx)
    let hot_len = tail - ep;
    var h_base: u32 = 0u;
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
          if (rx_i < tile_x1_i && rx_i + sz_i > tile_x0_i && ry_i < tile_y1_i && ry_i + sz_i > tile_y0_i) {
            let slot = atomicAdd(&wg_rock_cnt, 1u);
            if (slot < 256u) {
              wg_rocks[slot] = vec4<i32>(rx_i, ry_i, sz_i, rock_atlas_uv(rs_base, rsize, u32(pf.z)));
              wg_rock_ids[slot] = r_idx + 1u;
            }
          }
        }
      }
      workgroupBarrier();
      let bcnt = min(atomicLoad(&wg_rock_cnt), 256u);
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
          if (c.a >= 0.5) { best0 = rid1; col0 = c; }
        }
        if (rid1 > best1 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && py0 >= ry_i && py0 < ry_end) {
          let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 - ry_i)), 0);
          if (c.a >= 0.5) { best1 = rid1; col1 = c; }
        }
        if (rid1 > best2 && px0 >= rx_i && px0 < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
          let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
          if (c.a >= 0.5) { best2 = rid1; col2 = c; }
        }
        if (rid1 > best3 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
          let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
          if (c.a >= 0.5) { best3 = rid1; col3 = c; }
        }
      }
      workgroupBarrier();
      h_base += 256u;
    }

    // 2. Front-to-back 32-slab sweep with tile-wide early-out when all pixels are covered
    for (var s: i32 = i32(GPU_Z_SLABS_U) - 1; s >= 0; s = s - 1) {
      if (lid == 0u) { atomicStore(&wg_uncovered, 0u); }
      workgroupBarrier();
      if (best0 == 0u || best1 == 0u || best2 == 0u || best3 == 0u) {
        atomicStore(&wg_uncovered, 1u);
      }
      workgroupBarrier();
      if (lid == 0u) { wg_uncovered_u = atomicLoad(&wg_uncovered); }
      if (workgroupUniformLoad(&wg_uncovered_u) == 0u) {
        break;
      }

      var c_cnt: u32 = 0u;
      if (lid < n_cells) {
        let slot = u32(s) * GPU_BUCKET_CELLS_U + wg_cells[lid];
        let s0 = slabCellStart[slot];
        let s1 = slabCellStart[slot + 1u];
        c_cnt = select(0u, s1 - s0, s1 > s0);
      }
      wg_cell_off[lid] = c_cnt;
      workgroupBarrier();

      for (var offset: u32 = 1u; offset < 256u; offset <<= 1u) {
        let val = select(0u, wg_cell_off[lid - offset], lid >= offset);
        workgroupBarrier();
        wg_cell_off[lid] += val;
        workgroupBarrier();
      }
      wg_cell_off[lid] -= c_cnt;
      if (lid == n_cells - 1u) {
        wg_slab_total = wg_cell_off[lid] + c_cnt;
      }
      let slab_total = workgroupUniformLoad(&wg_slab_total);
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
          let slot = u32(s) * GPU_BUCKET_CELLS_U + wg_cells[lo];
          let r_idx = bucketRockIds[slabCellStart[slot] + local_off];
          let raw = rocks[r_idx];
          if (!rock_is_dead(raw.w1)) {
            let pf = eval_rock_pos_frame(raw, u.epoch_dt);
            let rsize = u32(pf.w);
            let sz_i = i32(rsize);
            let rx_i = i32(round(pf.x));
            let ry_i = i32(round(pf.y)) - sz_i;
            if (rx_i < tile_x1_i && rx_i + sz_i > tile_x0_i && ry_i < tile_y1_i && ry_i + sz_i > tile_y0_i) {
              let slot_out = atomicAdd(&wg_rock_cnt, 1u);
              if (slot_out < 256u) {
                wg_rocks[slot_out] = vec4<i32>(rx_i, ry_i, sz_i, rock_atlas_uv(rs_base, rsize, u32(pf.z)));
                wg_rock_ids[slot_out] = r_idx + 1u;
              }
            }
          }
        }
        workgroupBarrier();
        let bcnt = min(atomicLoad(&wg_rock_cnt), 256u);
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
            if (c.a >= 0.5) { best0 = rid1; col0 = c; }
          }
          if (rid1 > best1 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && py0 >= ry_i && py0 < ry_end) {
            let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 - ry_i)), 0);
            if (c.a >= 0.5) { best1 = rid1; col1 = c; }
          }
          if (rid1 > best2 && px0 >= rx_i && px0 < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
            let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
            if (c.a >= 0.5) { best2 = rid1; col2 = c; }
          }
          if (rid1 > best3 && (px0 + 1) >= rx_i && (px0 + 1) < rx_end && (py0 + 1) >= ry_i && (py0 + 1) < ry_end) {
            let c = textureLoad(atlasTex, vec2<i32>(i32(u0) + (px0 + 1 - rx_i), i32(v0) + (py0 + 1 - ry_i)), 0);
            if (c.a >= 0.5) { best3 = rid1; col3 = c; }
          }
        }
        workgroupBarrier();
        s_base += 256u;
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
  shrapnel_last_tick: u32,
  _pad1: u32,
};

struct RenderGpuState {
  alive_count: u32,
  render_rocks: u32,
  shrapnel_count: u32,
  _pad: u32,
  dead_bullet_mask: vec4<u32>,
};

@group(0) @binding(0) var<storage, read_write> simState: SimState;
@group(0) @binding(1) var<storage, read> dispatchArgs: DispatchArgs;
@group(0) @binding(2) var<uniform> uniforms: StepUniforms;
@group(0) @binding(3) var<storage, read> bulletDeadId: array<u32, 1024>;
@group(0) @binding(4) var<storage, read> counters: Counters;
@group(0) @binding(5) var<storage, read_write> renderIndirect: IndirectCount;
@group(0) @binding(6) var<storage, read_write> shrapnelIndirect: IndirectCount;
@group(0) @binding(7) var<storage, read_write> renderGpuState: RenderGpuState;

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
    let bid = uniforms.bullets[lid].info.x;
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
    shrapnelIndirect = IndirectCount(6u, s_count, 0u, 0u);

    renderGpuState.alive_count = tail;
    renderGpuState.render_rocks = render_rocks;
    renderGpuState.shrapnel_count = s_count;
    renderGpuState._pad = 0u;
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
  _pad0: u32,
  _pad1: u32,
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

  let h0 = pcg_hash(idx ^ (params.wave * 0x9E3779B9u) ^ params.seed);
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
  rocksOut[idx] = pack_rock(x, y, vx, vy, size, frame, spin, false);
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
  shrapnel_last_tick: atomic<u32>,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> uniforms: StepUniforms;
@group(0) @binding(1) var<storage, read_write> rocks: array<Rock>;
@group(0) @binding(2) var<storage, read_write> simState: AtomicSimState;
@group(0) @binding(3) var<storage, read_write> counters: Counters;
@group(0) @binding(4) var<storage, read_write> bulletDeadId: array<atomic<u32>, 1024>;
@group(0) @binding(5) var<storage, read_write> shrapnelOut: array<Shrapnel>;
@group(0) @binding(6) var<storage, read> activeRockIds: array<u32>;
@group(0) @binding(7) var<storage, read> activeDispatchArgs: ActiveDispatchArgs;

var<workgroup> wg_any_hit: atomic<u32>;
var<workgroup> wg_child_alloc: atomic<u32>;
var<workgroup> wg_shr_alloc: atomic<u32>;
var<workgroup> wg_dead_cnt: atomic<u32>;
var<workgroup> wg_score_sum: atomic<u32>;
var<workgroup> wg_k01_sum: atomic<u32>;
var<workgroup> wg_k23_sum: atomic<u32>;
var<workgroup> wg_bs_sum: atomic<u32>;
var<workgroup> wg_base_out: u32;
var<workgroup> wg_shrapnel_base: u32;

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
    atomicStore(&wg_dead_cnt, 0u);
    atomicStore(&wg_score_sum, 0u);
    atomicStore(&wg_k01_sum, 0u);
    atomicStore(&wg_k23_sum, 0u);
    atomicStore(&wg_bs_sum, 0u);
  }
  workgroupBarrier();

  var idx: u32 = 0u;
  var raw = Rock(0u, ROCK_DEAD_BIT);
  var is_alive = false;
  if (in_range) {
    idx = activeRockIds[t_idx];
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
  var my_child_off: u32 = 0u;
  var my_shr_off: u32 = 0u;
  var killed: bool = false;
  var deflected: bool = false;
  var impact_x: f32 = 0.0;
  var impact_y: f32 = 0.0;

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
    }

    if (!killed) {
      let bcount = min(uniforms.bullet_count, 128u);
      if (bcount > 0u) {
        let gx = clamp(i32(floor(rcx * (1.0 / 32.0))), 0, BULLET_GRID_COLS - 1);
        let gy = clamp(i32(floor(rcy * (1.0 / 32.0))), 0, BULLET_GRID_ROWS - 1);
        let gmask = uniforms.bullet_grid[u32(gy) * u32(BULLET_GRID_COLS) + u32(gx)];
        if ((gmask.x | gmask.y | gmask.z | gmask.w) != 0u) {
          let brad = 3.0 + rad;
          let brad2 = brad * brad;
          for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            var bits = gmask[w];
            while (bits != 0u) {
              let tz = countTrailingZeros(bits);
              bits &= bits - 1u;
              let b = (w << 5u) | tz;
              if (b >= bcount) { continue; }
              let bid = uniforms.bullets[b].info.x;
              if (bid == 0u || uniforms.bullets[b].info.y == 0u) { continue; }
              let bpos = uniforms.bullets[b].pos_vel;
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
  }
  workgroupBarrier();

  if (!killed && !deflected) {
    return;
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

struct Shrapnel {
  x: f32,
  y: f32,
  vx: f32,
  vy: f32,
  birth: u32,
  _pad: u32,
};

struct BulletUniform {
  pos_vel: vec4<f32>,
  info: vec4<u32>,
};

struct StarUniform {
  xy_rgb: vec4<f32>, // x, y, r, g
  extra: vec4<f32>,  // b, 0, 0, 0
};

struct RenderGpuState {
  alive_count: u32,
  render_rocks: u32,
  shrapnel_count: u32,
  _pad: u32,
  dead_bullet_mask: vec4<u32>,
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
  bullets: array<BulletUniform, 128>,
  stars: array<StarUniform, 100>,
};

struct PassParams {
  pass_kind: u32, // 0=ship+bullets, 1=shrapnel, 2=rocks, 3=stars, 4=raster_rocks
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

const ATLAS_W: f32 = 1024.0;
const ATLAS_H: f32 = 2320.0;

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
    px = round(st.xy_rgb.x);
    py = round(st.xy_rgb.y);
    w = 1.0;
    h = 1.0;
    z = 0.95;
    out.use_solid = 1u;
    out.solid_color = vec4<f32>(st.xy_rgb.z, st.xy_rgb.w, st.extra.x, 1.0);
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
    }

    if (!killed) {
      const brad2 = (3 + rad) * (3 + rad);
      for (let b = 0; b < bcount; b++) {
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
// Coordinates 2 staging slots ('idle' | 'mapping'), periodic every-N-tick syncs,
// immediate forced flushes (wave clear / toggle-off / save), and stale-wave token rejection.
export function createSyncScheduler({ syncIntervalTicks = DEFAULT_GPU_SYNC_TICKS } = {}) {
  let interval = sanitizeSyncTicks(syncIntervalTicks);
  let ticksSinceSync = 0;
  let waveToken = 1;
  const slots = ['idle', 'idle'];
  let nextSlot = 0;
  let inFlightCount = 0;

  return {
    getInterval: () => interval,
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
    },
    onTickDispatched({ force = false, ticks = 1 } = {}) {
      const stepN = Math.max(1, Math.trunc(Number(ticks) || 1));
      ticksSinceSync += stepN;
      if (!force && ticksSinceSync < interval) {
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
      return { shouldSync: true, slot: chosen, waveToken };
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
    },
  };
}
