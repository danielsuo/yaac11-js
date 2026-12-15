// Zero-build-step WebAssembly SIMD (v128) hot kernels for CPU fallback mode.
//
// Emits a compact, auditable static WASM module in pure JS (zero external toolchain)
// accelerating `stepRocksSoAFast` using `f64x2` (exact IEEE-754 physics parity) and
// `i32x4` metadata packing, with transparent JS fallback when WASM SIMD is unavailable.

import {
  buildTile32Functions,
  TILE32_CELLS,
  TILE32_HITS_CAP,
  TILE32_HOT_CAP,
  TILE32_MASK_WORDS,
  TILE32_SLABS,
  TILE32_SLAB_CELLS,
} from './wasm_tile32.js';

const ROCK_PACK_BIAS = 128;
const VIRTUAL_WIDTH = 500;
const VIRTUAL_HEIGHT = 400;

export const DENSE_F32_THRESHOLD = 1_000_000;
export const DENSE_WASM_SPAWN_THRESHOLD = 10_000;
export const DOUBLE_BUFFER_EPOCH_THRESHOLD = 250_000;
export const WASM32_MAX_BYTES = Math.floor(3.8 * 1024 * 1024 * 1024);

const align16 = (n) => Math.ceil(n / 16) * 16;

function lebU32(n) {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function slebI32(n) {
  const out = [];
  let v = n | 0;
  for (;;) {
    const b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
  return out;
}

function section(id, body) {
  return [id, ...lebU32(body.length), ...body];
}

function asciiStr(s) {
  const bytes = [];
  for (let i = 0; i < s.length; i++) bytes.push(s.charCodeAt(i) & 0x7f);
  return [...lebU32(bytes.length), ...bytes];
}

function f32Bytes(val) {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, val, true);
  return [...new Uint8Array(buf)];
}

function f64Bytes(val) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, val, true);
  return [...new Uint8Array(buf)];
}

function i32x4Bytes(a, b, c, d) {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setInt32(0, a, true);
  dv.setInt32(4, b, true);
  dv.setInt32(8, c, true);
  dv.setInt32(12, d, true);
  return [...new Uint8Array(buf)];
}

const lg = (idx) => [0x20, ...lebU32(idx)];
const ls = (idx) => [0x21, ...lebU32(idx)];
const lt = (idx) => [0x22, ...lebU32(idx)];
const ic = (val) => [0x41, ...slebI32(val)];
const fc32 = (val) => [0x43, ...f32Bytes(val)];
const fc = (val) => [0x44, ...f64Bytes(val)];
const vc64 = (a, b) => [0xfd, 0x0c, ...f64Bytes(a), ...f64Bytes(b)];
const vc32 = (a, b, c, d) => [0xfd, 0x0c, ...i32x4Bytes(a, b, c, d)];

// Minimal v128 probe: () -> i32 returning extract_lane_0(i32x4(1,0,0,0) + i32x4(2,0,0,0)).
const SIMD_PROBE_BODY = [
  0,
  ...vc32(1, 0, 0, 0),
  ...vc32(2, 0, 0, 0),
  0xfd, 0xae, 0x01, // i32x4.add
  0xfd, 0x1b, 0x00, // i32x4.extract_lane 0
  0x0b,
];
const SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...section(1, [1, 0x60, 0, 1, 0x7f]),
  ...section(3, [1, 0]),
  ...section(10, [1, ...lebU32(SIMD_PROBE_BODY.length), ...SIMD_PROBE_BODY]),
]);

// Build static WASM module importing `env.mem` (min 1 page) and exporting:
// - `stepRocksSimd(xPtr, yPtr, vxPtr, vyPtr, pPtr, len) -> anyDead (0|1)`
// - `scanActiveRockGrid(pPtr, xPtr, yPtr, startIdx, activeXMask, activeYMask, activeMaskPtr, outPairsPtr, outCap, outMetaPtr) -> hits`
// - `scanVisibleRocks(pPtr, startIdx, m8LoPtr, m8HiPtr, t8or0Ptr, t8or1Ptr, seenPtr, outIdxPtr, outCap, outMetaPtr) -> visCount`
function buildRockSimdWasmBytes() {
  // Type 0: (xPtr, yPtr, vxPtr, vyPtr, pPtr, len) -> i32
  // Type 1: (xPtr, yPtr, vxPtr, vyPtr, pPtr, idx) -> i32 (1 if dead, 0 if alive)
  // Type 2: 10 x i32 -> i32 (used by scanActiveRockGrid & scanVisibleRocks)
  // Type 3: 7 x i32 -> i32 (used by stepOneEpochScalar & scanVisibleRocksEpoch)
  // Type 4: 8 x i32 -> i32 (used by stepRocksEpochSimd & buildEpochBucketsWasm)
  const types = [
    [0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
    [0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
    [0x60, 10, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
    [0x60, 7, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
    [0x60, 8, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
  ];

  // Function 1 (internal helper): stepOneScalar(xPtr, yPtr, vxPtr, vyPtr, pPtr, idx) -> isDead
  // Locals: 6=off4(i32), 7=off8(i32), 8=p(i32), 9=ixB(i32), 10=iyB(i32), 11=wx(i32), 12=wy(i32), 13=h(i32),
  //         14=x(f64), 15=y(f64)
  const scalarStepBody = [
    2,
    8, 0x7f, // locals 6..13: i32
    2, 0x7c, // locals 14..15: f64
    // off4 = idx << 2; p = i32.load(pPtr + off4)
    ...lg(5), ...ic(2), 0x74, ...lt(6),
    ...lg(4), 0x6a, 0x28, 0x02, 0x00, ...lt(8),
    // if (p < 0) return 1
    ...ic(0), 0x48,
    0x04, 0x40,
      ...ic(1), 0x0f,
    0x0b,
    // off8 = idx << 3
    ...lg(5), ...ic(3), 0x74, ...ls(7),
    // x = xArr[idx] + vxArr[idx]
    ...lg(0), ...lg(7), 0x6a, 0x2b, 0x03, 0x00,
    ...lg(2), ...lg(7), 0x6a, 0x2b, 0x03, 0x00,
    0xa0, ...lt(14),
    // ixB = i32.trunc_sat_f64_s(x + 128.5)
    ...fc(128.5), 0xa0, 0xfc, 0x02, ...lt(9),
    // wx = ixB < 128 ? 500 : (ixB >= 628 ? -500 : 0)
    ...ic(ROCK_PACK_BIAS), 0x48,
    0x04, 0x7f,
      ...ic(VIRTUAL_WIDTH),
    0x05,
      ...lg(9), ...ic(ROCK_PACK_BIAS + VIRTUAL_WIDTH), 0x4e,
      0x04, 0x7f, ...ic(-VIRTUAL_WIDTH), 0x05, ...ic(0), 0x0b,
    0x0b,
    ...ls(11),
    // xArr[idx] = x + f64(wx); ixB += wx
    ...lg(0), ...lg(7), 0x6a,
    ...lg(14), ...lg(11), 0xb7, 0xa0,
    0x39, 0x03, 0x00,
    ...lg(9), ...lg(11), 0x6a, ...ls(9),

    // h = (0x40302018 >>> (((p >>> 20) & 3) << 3)) & 255
    ...ic(0x40302018),
    ...lg(8), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74,
    0x76, ...ic(255), 0x71, ...ls(13),

    // y = yArr[idx] - vyArr[idx]
    ...lg(1), ...lg(7), 0x6a, 0x2b, 0x03, 0x00,
    ...lg(3), ...lg(7), 0x6a, 0x2b, 0x03, 0x00,
    0xa1, ...lt(15),
    // iyB = i32.trunc_sat_f64_s(y + 128.5)
    ...fc(128.5), 0xa0, 0xfc, 0x02, ...lt(10),
    // top = iyB - (128 + h); wy = top < 0 ? 400 : (top >= 400 ? -400 : 0)
    ...ic(ROCK_PACK_BIAS), ...lg(13), 0x6a, 0x6b, ...lt(12),
    ...ic(0), 0x48,
    0x04, 0x7f,
      ...ic(VIRTUAL_HEIGHT),
    0x05,
      ...lg(12), ...ic(VIRTUAL_HEIGHT), 0x4e,
      0x04, 0x7f, ...ic(-VIRTUAL_HEIGHT), 0x05, ...ic(0), 0x0b,
    0x0b,
    ...ls(12),
    // yArr[idx] = y + f64(wy); iyB += wy
    ...lg(1), ...lg(7), 0x6a,
    ...lg(15), ...lg(12), 0xb7, 0xa0,
    0x39, 0x03, 0x00,
    ...lg(10), ...lg(12), 0x6a, ...ls(10),

    // f = (((p >>> 22) & 31) + (((p >>> 27) & 3) - 1)) & 31
    // packed[idx] = (p & 0xf8300000) | (f << 22) | (ixB << 10) | iyB
    ...lg(4), ...lg(6), 0x6a,
    ...lg(8), ...ic(-131072000), 0x71, // 0xf8300000
    ...lg(8), ...ic(22), 0x76, ...ic(31), 0x71,
    ...lg(8), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b,
    0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
    ...lg(9), ...ic(10), 0x74, 0x72,
    ...lg(10), 0x72,
    0x36, 0x02, 0x00,
    ...ic(0),
    0x0b,
  ];

  // Function 0 (exported): stepRocksSimd(xPtr, yPtr, vxPtr, vyPtr, pPtr, len) -> anyDead
  // Locals:
  //   i32: 6=i, 7=anyDead, 8=limit2, 9=off8, 10=off4, 11=p0, 12=p1, 13=h0b, 14=h1b,
  //        15=ix0, 16=ix1, 17=iy0, 18=iy1
  //   v128: 19=vx, 20=vy, 21=vh, 22=vwx, 23=vwy, 24=vix, 25=viy,
  //         26=c1285, 27=c128, 28=c628, 29=c500, 30=c400, 31=cm400
  const simdStepBody = [
    2,
    13, 0x7f, // locals 6..18: i32
    13, 0x7b, // locals 19..31: v128
    // limit2 = len & ~1
    ...lg(5), ...ic(-2), 0x71, ...ls(8),
    ...vc64(128.5, 128.5), ...ls(26),
    ...vc64(128.0, 128.0), ...ls(27),
    ...vc64(628.0, 628.0), ...ls(28),
    ...vc64(500.0, 500.0), ...ls(29),
    ...vc64(400.0, 400.0), ...ls(30),
    ...vc64(-400.0, -400.0), ...ls(31),

    // Pairwise f64x2 SIMD loop: i = 0; while (i < limit2) i += 2 (signed compare guards negative len)
    0x02, 0x40,
    0x03, 0x40,
    ...lg(6), ...lg(8), 0x48, 0x45, 0x0d, 1, // if !(i < limit2) br 1

    ...lg(6), ...ic(2), 0x74, ...lt(10),
    ...lg(4), 0x6a, 0x28, 0x02, 0x00, ...lt(11),
    ...lg(4), ...lg(10), 0x6a, 0x28, 0x02, 0x04, ...lt(12),
    0x72, ...ic(0), 0x48,
    0x04, 0x40, // dead rock in pair -> scalar fallback for i and i+1
      ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), 0x10, 1,
      ...lg(7), 0x72, ...ls(7),
      ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), ...ic(1), 0x6a, 0x10, 1,
      ...lg(7), 0x72, ...ls(7),
    0x05, // fast SIMD path: both rocks alive
      ...lg(6), ...ic(3), 0x74, ...ls(9),
      // vx = x + vx; vy = y - vy
      ...lg(0), ...lg(9), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      ...lg(2), ...lg(9), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      0xfd, 0xf0, 0x01, ...ls(19),
      ...lg(1), ...lg(9), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      ...lg(3), ...lg(9), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      0xfd, 0xf1, 0x01, ...ls(20),

      // xB = vx + 128.5; vix = trunc_sat_f64x2_s_zero(xB)
      ...lg(19), ...lg(26), 0xfd, 0xf0, 0x01, ...lt(22),
      0xfd, 0xfc, 0x01, ...ls(24),
      // wx = bitselect(500, bitselect(-500, 0, xB >= 628), xB < 128)
      ...lg(29),
      ...vc64(-500.0, -500.0), ...vc64(0.0, 0.0), ...lg(22), ...lg(28), 0xfd, 0x4c, 0xfd, 0x52,
      ...lg(22), ...lg(27), 0xfd, 0x49,
      0xfd, 0x52, ...ls(22),
      // xArr[i..i+1] = vx + wx; vix += trunc_sat(wx)
      ...lg(0), ...lg(9), 0x6a, ...lg(19), ...lg(22), 0xfd, 0xf0, 0x01, 0xfd, 0x0b, 0x03, 0x00,
      ...lg(24), ...lg(22), 0xfd, 0xfc, 0x01, 0xfd, 0xae, 0x01, ...ls(24),

      // 128 + h for both lanes via byte-table 0x40302018 -> [24, 32, 48, 64]
      ...ic(0x40302018), ...lg(11), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ic(ROCK_PACK_BIAS), 0x6a, ...ls(13),
      ...ic(0x40302018), ...lg(12), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ic(ROCK_PACK_BIAS), 0x6a, ...ls(14),
      ...vc32(0, 0, 0, 0), ...lg(13), 0xfd, 0x1c, 0, ...lg(14), 0xfd, 0x1c, 1, 0xfd, 0xfe, 0x01, ...ls(21),

      // yB = vy + 128.5; viy = trunc_sat_f64x2_s_zero(yB)
      ...lg(20), ...lg(26), 0xfd, 0xf0, 0x01, ...lt(23),
      0xfd, 0xfc, 0x01, ...ls(25),
      // wy = bitselect(400, bitselect(-400, 0, yB >= vh + 400), yB < vh)
      ...lg(30),
      ...lg(31), ...vc64(0.0, 0.0), ...lg(23), ...lg(21), ...lg(30), 0xfd, 0xf0, 0x01, 0xfd, 0x4c, 0xfd, 0x52,
      ...lg(23), ...lg(21), 0xfd, 0x49,
      0xfd, 0x52, ...ls(23),
      // yArr[i..i+1] = vy + wy; viy += trunc_sat(wy)
      ...lg(1), ...lg(9), 0x6a, ...lg(20), ...lg(23), 0xfd, 0xf0, 0x01, 0xfd, 0x0b, 0x03, 0x00,
      ...lg(25), ...lg(23), 0xfd, 0xfc, 0x01, 0xfd, 0xae, 0x01, ...ls(25),

      // Extract & repack metadata words
      ...lg(24), 0xfd, 0x1b, 0, ...ls(15),
      ...lg(24), 0xfd, 0x1b, 1, ...ls(16),
      ...lg(25), 0xfd, 0x1b, 0, ...ls(17),
      ...lg(25), 0xfd, 0x1b, 1, ...ls(18),

      ...lg(4), ...lg(10), 0x6a,
      ...lg(11), ...ic(-131072000), 0x71,
      ...lg(11), ...ic(22), 0x76, ...ic(31), 0x71,
      ...lg(11), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, 0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
      ...lg(15), ...ic(10), 0x74, 0x72, ...lg(17), 0x72, 0x36, 0x02, 0x00,

      ...lg(4), ...lg(10), 0x6a,
      ...lg(12), ...ic(-131072000), 0x71,
      ...lg(12), ...ic(22), 0x76, ...ic(31), 0x71,
      ...lg(12), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, 0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
      ...lg(16), ...ic(10), 0x74, 0x72, ...lg(18), 0x72, 0x36, 0x02, 0x04,
    0x0b,

    ...lg(6), ...ic(2), 0x6a, ...ls(6),
    0x0c, 0,
    0x0b,
    0x0b,

    // Scalar tail for odd len (signed compare guards negative len)
    ...lg(6), ...lg(5), 0x48,
    0x04, 0x40,
      ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), 0x10, 1,
      ...lg(7), 0x72, ...ls(7),
    0x0b,

    ...lg(7),
    0x0b,
  ];

  // Function 2 / 11 (exported): scanActiveRockGrid / scanActiveRockGridF32
  // (pPtr, xPtr, yPtr, startIdx, axMask, ayMask, aMaskPtr, outPairsPtr, outCap, outMetaPtr) -> hits
  // Locals: 10=j, 11=hits, 12=p, 13=ix128, 14=iy128, 15=gx, 16=gy, 17=outPtr (i32)
  //         18=half, 19=cx, 20=cy (f64)
  const makeScanActiveRockGridBody = (isF32) => [
    2,
    8, 0x7f, // locals 10..17: i32
    3, 0x7c, // locals 18..20: f64
    // j = startIdx; hits = 0
    ...lg(3), ...ls(10),
    ...ic(0), ...ls(11),

    0x02, 0x40,
    0x03, 0x40,
    ...lg(10), ...ic(0), 0x48, 0x0d, 1, // if (j < 0) br outer

    // 4-rock dead skip when j >= 3
    ...lg(10), ...ic(3), 0x4e,
    0x04, 0x40,
      ...lg(0), ...lg(10), ...ic(3), 0x6b, ...ic(2), 0x74, 0x6a,
      0xfd, 0x00, 0x02, 0x00, // v128.load align=2
      0xfd, 0xa4, 0x01,       // i32x4.bitmask
      ...ic(15), 0x46,        // == 15 (all 4 dead)
      0x04, 0x40,
        ...lg(10), ...ic(4), 0x6b, ...ls(10),
        0x0c, 2, // br top
      0x0b,
    0x0b,

    // p = pPtr[j]
    ...lg(0), ...lg(10), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(12),
    ...ic(0), 0x4e, // p >= 0
    0x04, 0x40,
      0x02, 0x40, // block skip
        // ix128 = (p >>> 10) & 1023
        ...lg(12), ...ic(10), 0x76, ...ic(1023), 0x71, ...lt(13),
        ...ic(128), 0x4e,
        ...lg(13), ...ic(640), 0x48,
        0x71, // (ix128 >= 128) & (ix128 < 640)
        0x04, 0x40,
          ...lg(4), ...lg(13), ...ic(128), 0x6b, ...ic(4), 0x75, 0x76,
          ...ic(7), 0x71, 0x45, 0x0d, 1,
        0x0b,

        // iy128 = p & 1023
        ...lg(12), ...ic(1023), 0x71, ...lt(14),
        ...ic(128), 0x4e,
        ...lg(14), ...ic(640), 0x48,
        0x71,
        0x04, 0x40,
          ...lg(5), ...lg(14), ...ic(128), 0x6b, ...ic(4), 0x75, 0x76,
          ...ic(31), 0x71, 0x45, 0x0d, 1,
        0x0b,

        // half = f64((0x2018100c >>> (((p >>> 20) & 3) << 3)) & 255)
        ...ic(0x2018100c),
        ...lg(12), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74,
        0x76, ...ic(255), 0x71, 0xb7, ...ls(18),

        // cx = xArr[j] + half; cy = yArr[j] - half
        ...(isF32
          ? [...lg(1), ...lg(10), ...ic(2), 0x74, 0x6a, 0x2a, 0x02, 0x00, 0xbb]
          : [...lg(1), ...lg(10), ...ic(3), 0x74, 0x6a, 0x2b, 0x03, 0x00]),
        ...lg(18), 0xa0, ...lt(19),
        ...fc(0.0), 0x63,
        0x04, 0x7f,
          ...ic(0),
        0x05,
          ...lg(19), ...fc(512.0), 0x66,
          0x04, 0x7f,
            ...ic(31),
          0x05,
            ...lg(19), 0xfc, 0x02, ...ic(4), 0x75,
          0x0b,
        0x0b,
        ...ls(15),

        ...(isF32
          ? [...lg(2), ...lg(10), ...ic(2), 0x74, 0x6a, 0x2a, 0x02, 0x00, 0xbb]
          : [...lg(2), ...lg(10), ...ic(3), 0x74, 0x6a, 0x2b, 0x03, 0x00]),
        ...lg(18), 0xa1, ...lt(20),
        ...fc(0.0), 0x63,
        0x04, 0x7f,
          ...ic(0),
        0x05,
          ...lg(20), ...fc(416.0), 0x66,
          0x04, 0x7f,
            ...ic(25),
          0x05,
            ...lg(20), 0xfc, 0x02, ...ic(4), 0x75,
          0x0b,
        0x0b,
        ...ls(16),

        // if (((aMaskPtr[gy] >>> gx) & 1) == 0) br skip
        ...lg(6), ...lg(16), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
        ...lg(15), 0x76, ...ic(1), 0x71, 0x45, 0x0d, 0,

        // if (hits >= outCap) { outMeta[0] = j; return hits; }
        ...lg(11), ...lg(8), 0x4e,
        0x04, 0x40,
          ...lg(9), ...lg(10), 0x36, 0x02, 0x00,
          ...lg(11), 0x0f,
        0x0b,

        // outPairs[hits*2] = j; outPairs[hits*2+1] = (gy << 5) + gx; hits++
        ...lg(7), ...lg(11), ...ic(3), 0x74, 0x6a, ...lt(17),
        ...lg(10), 0x36, 0x02, 0x00,
        ...lg(17), ...lg(16), ...ic(5), 0x74, ...lg(15), 0x6a, 0x36, 0x02, 0x04,
        ...lg(11), ...ic(1), 0x6a, ...ls(11),
      0x0b,
    0x0b,

    ...lg(10), ...ic(1), 0x6b, ...ls(10),
    0x0c, 0,
    0x0b,
    0x0b,

    ...lg(9), ...ic(-1), 0x36, 0x02, 0x00,
    ...lg(11),
    0x0b,
  ];
  const scanActiveRockGridBody = makeScanActiveRockGridBody(false);
  const scanActiveRockGridF32Body = makeScanActiveRockGridBody(true);

  // Function 3 (exported): scanVisibleRocks(pPtr, startIdx, m8LoPtr, m8HiPtr, t8or0Ptr, t8or1Ptr, seenPtr, outIdxPtr, outCap, outMetaPtr) -> visCount
  // Locals: 10=i, 11=visCount, 12=p, 13=xKey, 14=off4, 15=key, 16=slotPtr (i32)
  const scanVisibleRocksBody = [
    1,
    7, 0x7f, // locals 10..16: i32
    ...lg(1), ...ls(10),
    ...ic(0), ...ls(11),

    0x02, 0x40,
    0x03, 0x40,
    ...lg(10), ...ic(0), 0x48, 0x0d, 1, // if (i < 0) br outer

    // 4-rock dead skip when i >= 3
    ...lg(10), ...ic(3), 0x4e,
    0x04, 0x40,
      ...lg(0), ...lg(10), ...ic(3), 0x6b, ...ic(2), 0x74, 0x6a,
      0xfd, 0x00, 0x02, 0x00, // v128.load align=2
      0xfd, 0xa4, 0x01,       // i32x4.bitmask
      ...ic(15), 0x46,
      0x04, 0x40,
        ...lg(10), ...ic(4), 0x6b, ...ls(10),
        0x0c, 2,
      0x0b,
    0x0b,

    // p = pPtr[i]
    ...lg(0), ...lg(10), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(12),
    ...ic(0), 0x4e, // p >= 0
    0x04, 0x40,
      // xKey = ((p >>> 10) & 4095) << 2
      ...lg(12), ...ic(10), 0x76, ...ic(4095), 0x71, ...ic(2), 0x74, ...ls(13),
      // off4 = (((p & 1023) >> 3) | ((p >>> 13) & 0x180)) << 2
      ...lg(12), ...ic(1023), 0x71, ...ic(3), 0x75,
      ...lg(12), ...ic(13), 0x76, ...ic(0x180), 0x71,
      0x72, ...ic(2), 0x74, ...lt(14),

      // ((t8or0[ty] & m8Lo[xKey]) | (t8or1[ty] & m8Hi[xKey])) != 0
      ...lg(4), 0x6a, 0x28, 0x02, 0x00,
      ...lg(2), ...lg(13), 0x6a, 0x28, 0x02, 0x00, 0x71,
      ...lg(5), ...lg(14), 0x6a, 0x28, 0x02, 0x00,
      ...lg(3), ...lg(13), 0x6a, 0x28, 0x02, 0x00, 0x71,
      0x72,
      0x04, 0x40,
        // key = (p & 0x07ffffff) | 0x08000000
        ...lg(12), ...ic(0x07ffffff), 0x71, ...ic(0x08000000), 0x72, ...ls(15),
        // slotPtr = seenPtr + (((key * 2654435761) >>> 15) << 2)
        ...lg(6),
        ...lg(15), ...ic(-1640531535), 0x6c, ...ic(15), 0x76, ...ic(2), 0x74,
        0x6a, ...lt(16),
        0x28, 0x02, 0x00, ...lg(15), 0x47, // seen[slot] != key
        0x04, 0x40,
          ...lg(16), ...lg(15), 0x36, 0x02, 0x00,
          ...lg(7), ...lg(11), ...ic(2), 0x74, 0x6a, ...lg(10), 0x36, 0x02, 0x00,
          ...lg(11), ...ic(1), 0x6a, ...lt(11),
          ...lg(8), 0x4e, // visCount >= outCap
          0x04, 0x40,
            ...lg(9), ...lg(10), ...ic(1), 0x6b, 0x36, 0x02, 0x00, // outMeta[0] = i - 1
            ...lg(11), 0x0f,
          0x0b,
        0x0b,
      0x0b,
    0x0b,

    ...lg(10), ...ic(1), 0x6b, ...ls(10),
    0x0c, 0,
    0x0b,
    0x0b,

    ...lg(9), ...ic(-1), 0x36, 0x02, 0x00, // outMeta[0] = -1
    ...lg(11),
    0x0b,
  ];

  // Function 4 (internal helper): stepOneEpochScalar(xPtr, yPtr, vxPtr, vyPtr, pPtr, idx, dt) -> isDead
  // Locals: 7=off4, 8=off8, 9=p, 10=ixB, 11=iyB, 12=h, 13=f (i32); 14=x, 15=y, 16=fdt (f64)
  const stepOneEpochScalarBody = [
    2,
    7, 0x7f,
    3, 0x7c,
    ...lg(5), ...ic(2), 0x74, ...lt(7),
    ...lg(4), 0x6a, 0x28, 0x02, 0x00, ...lt(9),
    ...ic(0), 0x48,
    0x04, 0x40,
      ...ic(1), 0x0f,
    0x0b,
    ...lg(5), ...ic(3), 0x74, ...ls(8),
    ...lg(6), 0xb7, ...ls(16),
    // x = x + vx*dt; x = x - floor((x + 0.5) / 500) * 500
    ...lg(0), ...lg(8), 0x6a, 0x2b, 0x03, 0x00,
    ...lg(2), ...lg(8), 0x6a, 0x2b, 0x03, 0x00,
    ...lg(16), 0xa2, 0xa0, ...ls(14),
    ...lg(14),
    ...lg(14), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9c, ...fc(500.0), 0xa2,
    0xa1, ...ls(14),
    ...lg(0), ...lg(8), 0x6a, ...lg(14), 0x39, 0x03, 0x00,
    ...lg(14), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ls(10),

    // h = (0x40302018 >>> (((p >>> 20) & 3) << 3)) & 255
    ...ic(0x40302018),
    ...lg(9), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74,
    0x76, ...ic(255), 0x71, ...ls(12),

    // y = y - vy*dt; y = y - floor((y - h + 0.5) / 400) * 400
    ...lg(1), ...lg(8), 0x6a, 0x2b, 0x03, 0x00,
    ...lg(3), ...lg(8), 0x6a, 0x2b, 0x03, 0x00,
    ...lg(16), 0xa2, 0xa1, ...ls(15),
    ...lg(15),
    ...lg(15), ...lg(12), 0xb7, 0xa1, ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9c, ...fc(400.0), 0xa2,
    0xa1, ...ls(15),
    ...lg(1), ...lg(8), 0x6a, ...lg(15), 0x39, 0x03, 0x00,
    ...lg(15), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ls(11),

    // f = (((p >>> 22) & 31) + (((p >>> 27) & 3) - 1) * dt) & 31
    ...lg(9), ...ic(22), 0x76, ...ic(31), 0x71,
    ...lg(9), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(6), 0x6c,
    0x6a, ...ic(31), 0x71, ...ic(22), 0x74, ...ls(13),

    ...lg(4), ...lg(7), 0x6a,
    ...lg(9), ...ic(-131072000), 0x71,
    ...lg(13), 0x72,
    ...lg(10), ...ic(1023), 0x71, ...ic(10), 0x74, 0x72,
    ...lg(11), ...ic(1023), 0x71, 0x72,
    0x36, 0x02, 0x00,
    ...ic(0),
    0x0b,
  ];

  // Function 5 (exported): stepRocksEpochSimd(xPtr, yPtr, vxPtr, vyPtr, pPtr, epCount, hotBitsPtr, dt) -> 0
  // Locals:
  //   i32 (11): 8=i, 9=limit2, 10=off8, 11=off4, 12=p0, 13=p1, 14=pairHot, 15=ix0, 16=ix1, 17=iy0, 18=iy1
  //   v128 (10): 19=vx, 20=vy, 21=vh, 22=vdt, 23=vix, 24=viy, 25=c05, 26=c500, 27=c400, 28=c1285
  const stepRocksEpochSimdBody = [
    2,
    11, 0x7f,
    10, 0x7b,
    // if (dt <= 0) return 0
    ...lg(7), ...ic(0), 0x4c,
    0x04, 0x40,
      ...ic(0), 0x0f,
    0x0b,
    ...lg(5), ...ic(-2), 0x71, ...ls(9),
    ...lg(7), 0xb7, 0xfd, 0x14, ...ls(22),
    ...vc64(0.5, 0.5), ...ls(25),
    ...vc64(500.0, 500.0), ...ls(26),
    ...vc64(400.0, 400.0), ...ls(27),
    ...vc64(128.5, 128.5), ...ls(28),

    0x02, 0x40,
    0x03, 0x40,
    ...lg(8), ...lg(9), 0x48, 0x45, 0x0d, 1,

    ...lg(8), ...ic(2), 0x74, ...lt(11),
    ...lg(4), 0x6a, 0x28, 0x02, 0x00, ...ls(12),
    ...lg(4), ...lg(11), 0x6a, 0x28, 0x02, 0x04, ...ls(13),
    ...lg(6), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
    ...lg(8), ...ic(31), 0x71, 0x76, ...ic(3), 0x71, ...lt(14),

    // if (pairHot == 0 && (p0 | p1) >= 0) -> SIMD
    0x45,
    ...lg(12), ...lg(13), 0x72, ...ic(0), 0x4e,
    0x71,
    0x04, 0x40,
      ...lg(8), ...ic(3), 0x74, ...ls(10),
      // vx = x + vx*vdt; vx = vx - floor((vx + 0.5) / 500) * 500
      ...lg(0), ...lg(10), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      ...lg(2), ...lg(10), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      ...lg(22), 0xfd, 0xf2, 0x01, 0xfd, 0xf0, 0x01, ...ls(19),
      ...lg(19),
      ...lg(19), ...lg(25), 0xfd, 0xf0, 0x01, ...lg(26), 0xfd, 0xf3, 0x01, 0xfd, 0x75, ...lg(26), 0xfd, 0xf2, 0x01,
      0xfd, 0xf1, 0x01, ...ls(19),
      // store x[off8]; vix = trunc_sat(vx + 128.5)
      ...lg(0), ...lg(10), 0x6a, ...lg(19), 0xfd, 0x0b, 0x03, 0x00,
      ...lg(19), ...lg(28), 0xfd, 0xf0, 0x01, 0xfd, 0xfc, 0x01, ...ls(23),

      // vh = f64x2(h0, h1)
      ...vc64(0.0, 0.0),
      ...ic(0x40302018), ...lg(12), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7,
      0xfd, 0x22, 0x00,
      ...ic(0x40302018), ...lg(13), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7,
      0xfd, 0x22, 0x01, ...ls(21),

      // vy = y - vy*vdt; vy = vy - floor((vy - vh + 0.5) / 400) * 400
      ...lg(1), ...lg(10), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      ...lg(3), ...lg(10), 0x6a, 0xfd, 0x00, 0x03, 0x00,
      ...lg(22), 0xfd, 0xf2, 0x01, 0xfd, 0xf1, 0x01, ...ls(20),
      ...lg(20),
      ...lg(20), ...lg(21), 0xfd, 0xf1, 0x01, ...lg(25), 0xfd, 0xf0, 0x01, ...lg(27), 0xfd, 0xf3, 0x01, 0xfd, 0x75, ...lg(27), 0xfd, 0xf2, 0x01,
      0xfd, 0xf1, 0x01, ...ls(20),
      // store y[off8]; viy = trunc_sat(vy + 128.5)
      ...lg(1), ...lg(10), 0x6a, ...lg(20), 0xfd, 0x0b, 0x03, 0x00,
      ...lg(20), ...lg(28), 0xfd, 0xf0, 0x01, 0xfd, 0xfc, 0x01, ...ls(24),

      ...lg(23), 0xfd, 0x1b, 0, ...ls(15),
      ...lg(23), 0xfd, 0x1b, 1, ...ls(16),
      ...lg(24), 0xfd, 0x1b, 0, ...ls(17),
      ...lg(24), 0xfd, 0x1b, 1, ...ls(18),

      // packed[i]
      ...lg(4), ...lg(11), 0x6a,
      ...lg(12), ...ic(-131072000), 0x71,
      ...lg(12), ...ic(22), 0x76, ...ic(31), 0x71,
      ...lg(12), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(7), 0x6c,
      0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
      ...lg(15), ...ic(1023), 0x71, ...ic(10), 0x74, 0x72,
      ...lg(17), ...ic(1023), 0x71, 0x72,
      0x36, 0x02, 0x00,

      // packed[i + 1]
      ...lg(4), ...lg(11), 0x6a,
      ...lg(13), ...ic(-131072000), 0x71,
      ...lg(13), ...ic(22), 0x76, ...ic(31), 0x71,
      ...lg(13), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(7), 0x6c,
      0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
      ...lg(16), ...ic(1023), 0x71, ...ic(10), 0x74, 0x72,
      ...lg(18), ...ic(1023), 0x71, 0x72,
      0x36, 0x02, 0x04,
    0x05,
      // Scalar fallback when either rock in pair is hot or dead
      ...lg(14), ...ic(1), 0x71, 0x45,
      ...lg(12), ...ic(0), 0x4e,
      0x71,
      0x04, 0x40,
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...lg(7), 0x10, 4, 0x1a,
      0x0b,
      ...lg(14), ...ic(2), 0x71, 0x45,
      ...lg(13), ...ic(0), 0x4e,
      0x71,
      0x04, 0x40,
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...ic(1), 0x6a, ...lg(7), 0x10, 4, 0x1a,
      0x0b,
    0x0b,

    ...lg(8), ...ic(2), 0x6a, ...ls(8),
    0x0c, 0,
    0x0b,
    0x0b,

    // Tail rock
    ...lg(8), ...lg(5), 0x48,
    0x04, 0x40,
      ...lg(6), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
      ...lg(8), ...ic(31), 0x71, 0x76, ...ic(1), 0x71, 0x45,
      0x04, 0x40,
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...lg(7), 0x10, 4, 0x1a,
      0x0b,
    0x0b,

    ...ic(0),
    0x0b,
  ];

  // Function 6 (exported): scanVisibleRocksEpoch(pPtr, xPtr, yPtr, vxPtr, vyPtr, hotBitsPtr, metaPtr) -> visCount
  // metaPtr[0..11]: startIdx, epCount, dt, outCap, hasHot, m8LoPtr, m8HiPtr, t8or0Ptr, t8or1Ptr,
  //                 seenPtr, visOutPtr, visPackedOutPtr
  // Locals:
  //   i32 (23): 7=i, 8=visCount, 9=p1, 10=epCount, 11=dt, 12=outCap, 13=hasHot,
  //             14=m8LoPtr, 15=m8HiPtr, 16=t8or0Ptr, 17=t8or1Ptr, 18=seenPtr, 19=visOutPtr,
  //             20=visPackedOutPtr, 21=pVis1, 22=xKey, 23=ty4, 24=key, 25=slotPtr, 26=off8, 27=h,
  //             28=p0, 29=pVis0
  //   f64 (3):  30=fdt, 31=x, 32=y
  //   v128 (10): 33=vdt, 34=c05, 35=c500, 36=c400, 37=c1285, 38=vx, 39=vy, 40=vh, 41=vix, 42=viy
  const emitVisCheck = (pVisLocal, idxBytes, checkCapAfter) => [
    // xKey = ((pVis >>> 10) & 4095) << 2
    ...lg(pVisLocal), ...ic(10), 0x76, ...ic(4095), 0x71, ...ic(2), 0x74, ...ls(22),
    // ty4 = (((pVis & 1023) >> 3) | ((pVis >>> 13) & 0x180)) << 2
    ...lg(pVisLocal), ...ic(1023), 0x71, ...ic(3), 0x75,
    ...lg(pVisLocal), ...ic(13), 0x76, ...ic(0x180), 0x71,
    0x72, ...ic(2), 0x74, ...ls(23),
    ...lg(16), ...lg(23), 0x6a, 0x28, 0x02, 0x00,
    ...lg(14), ...lg(22), 0x6a, 0x28, 0x02, 0x00, 0x71,
    ...lg(17), ...lg(23), 0x6a, 0x28, 0x02, 0x00,
    ...lg(15), ...lg(22), 0x6a, 0x28, 0x02, 0x00, 0x71,
    0x72,
    0x04, 0x40,
      ...lg(pVisLocal), ...ic(0x07ffffff), 0x71, ...ic(0x08000000), 0x72, ...ls(24),
      ...lg(18),
      ...lg(24), ...ic(-1640531535), 0x6c, ...ic(15), 0x76, ...ic(2), 0x74,
      0x6a, ...lt(25),
      0x28, 0x02, 0x00, ...lg(24), 0x47,
      0x04, 0x40,
        ...lg(25), ...lg(24), 0x36, 0x02, 0x00,
        ...lg(19), ...lg(8), ...ic(2), 0x74, 0x6a, ...idxBytes, 0x36, 0x02, 0x00,
        ...lg(20), ...lg(8), ...ic(2), 0x74, 0x6a, ...lg(pVisLocal), 0x36, 0x02, 0x00,
        ...lg(8), ...ic(1), 0x6a, ...lt(8),
        ...(checkCapAfter ? [
          ...lg(12), 0x4e,
          0x04, 0x40,
            ...lg(6), ...idxBytes, ...ic(1), 0x6b, 0x36, 0x02, 0x00,
            ...lg(8), 0x0f,
          0x0b,
        ] : [0x1a]),
      0x0b,
    0x0b,
  ];

  const makeScanVisibleRocksEpochBody = (isF32) => {
    const ldPair = (ptr) => isF32
      ? [...lg(ptr), ...lg(26), 0x6a, 0xfd, 0x5d, 0x02, 0x00, 0xfd, 0x5f, 0x01]
      : [...lg(ptr), ...lg(26), 0x6a, 0xfd, 0x00, 0x03, 0x00];
    const ldOne = (ptr) => isF32
      ? [...lg(ptr), ...lg(26), 0x6a, 0x2a, 0x02, 0x00, 0xbb]
      : [...lg(ptr), ...lg(26), 0x6a, 0x2b, 0x03, 0x00];
    return [
    3,
    23, 0x7f,
    3, 0x7c,
    14, 0x7b,
    ...lg(6), 0x28, 0x02, 0x00, ...ls(7),
    ...lg(6), 0x28, 0x02, 0x04, ...ls(10),
    ...lg(6), 0x28, 0x02, 0x08, ...lt(11),
    0xb7, ...lt(30), 0xfd, 0x14, ...ls(33),
    ...lg(6), 0x28, 0x02, 0x0c, ...ls(12),
    ...lg(6), 0x28, 0x02, 0x10, ...ic(1), 0x71, ...ls(13),
    ...lg(6), 0x28, 0x02, 0x14, ...ls(14),
    ...lg(6), 0x28, 0x02, 0x18, ...ls(15),
    ...lg(6), 0x28, 0x02, 0x1c, ...ls(16),
    ...lg(6), 0x28, 0x02, 0x20, ...ls(17),
    ...lg(6), 0x28, 0x02, 0x24, ...ls(18),
    ...lg(6), 0x28, 0x02, 0x28, ...ls(19),
    ...lg(6), 0x28, 0x02, 0x2c, ...ls(20),
    ...vc64(-0.5, -0.5), ...ls(34),
    ...vc64(500.0, 500.0), ...ls(35),
    ...vc64(400.0, 400.0), ...ls(36),
    ...vc64(128.5, 128.5), ...ls(37),
    ...vc64(499.5, 499.5), ...ls(43),
    ...vc64(-500.0, -500.0), ...ls(44),
    ...vc64(-400.0, -400.0), ...ls(45),
    ...vc64(0.0, 0.0), ...ls(46),

    0x02, 0x40,
    0x03, 0x40,
    ...lg(7), ...ic(0), 0x48, 0x0d, 1,

    // 4-rock dead skip when i >= 3
    ...lg(7), ...ic(3), 0x4e,
    0x04, 0x40,
      ...lg(0), ...lg(7), ...ic(3), 0x6b, ...ic(2), 0x74, 0x6a,
      0xfd, 0x00, 0x02, 0x00,
      0xfd, 0xa4, 0x01,
      ...ic(15), 0x46,
      0x04, 0x40,
        ...lg(7), ...ic(4), 0x6b, ...ls(7),
        0x0c, 2,
      0x0b,
    0x0b,

    // SIMD pair fast path when (i & 1) == 1 && dt > 0 && i < epCount && visCount + 2 <= outCap
    ...lg(7), ...ic(1), 0x71,
    ...lg(11), ...ic(0), 0x4a, 0x71,
    ...lg(7), ...lg(10), 0x48, 0x71,
    ...lg(8), ...ic(2), 0x6a, ...lg(12), 0x4c, 0x71,
    0x04, 0x40,
      // off4Prev = (i - 1) << 2; p0 = packed[i - 1]; p1 = packed[i]
      ...lg(7), ...ic(1), 0x6b, ...ic(2), 0x74, ...ls(26),
      ...lg(0), ...lg(26), 0x6a, 0x28, 0x02, 0x00, ...ls(28),
      ...lg(0), ...lg(26), 0x6a, 0x28, 0x02, 0x04, ...ls(9),
      // Check both alive ((p0 | p1) >= 0) and neither hot
      ...lg(28), ...lg(9), 0x72, ...ic(0), 0x4e,
      ...lg(13), 0x45,
      0x04, 0x7f,
        ...ic(1),
      0x05,
        ...lg(5), ...lg(7), ...ic(1), 0x6b, ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
        ...lg(7), ...ic(1), 0x6b, ...ic(31), 0x71, 0x76, ...ic(3), 0x71, 0x45,
      0x0b,
      0x71,
      0x04, 0x40,
        // off8 = (i - 1) << 3 (or off4 = (i - 1) << 2 for f32)
        ...lg(7), ...ic(1), 0x6b, ...ic(isF32 ? 2 : 3), 0x74, ...ls(26),
        // vx = x + vx * vdt; wx = bitselect(500, bitselect(-500, 0, vx >= 499.5), vx < -0.5); vix = trunc_sat(vx + wx + 128.5)
        ...ldPair(1),
        ...ldPair(3),
        ...lg(33), 0xfd, 0xf2, 0x01, 0xfd, 0xf0, 0x01, ...lt(38),
        ...lg(35),
        ...lg(44), ...lg(46), ...lg(38), ...lg(43), 0xfd, 0x4c, 0xfd, 0x52,
        ...lg(38), ...lg(34), 0xfd, 0x49,
        0xfd, 0x52,
        ...lg(38), 0xfd, 0xf0, 0x01, ...lg(37), 0xfd, 0xf0, 0x01, 0xfd, 0xfc, 0x01, ...ls(41),

        // vh = f64x2(h0 - 0.5, h1 - 0.5)
        ...lg(46),
        ...ic(0x40302018), ...lg(28), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7,
        0xfd, 0x22, 0x00,
        ...ic(0x40302018), ...lg(9), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7,
        0xfd, 0x22, 0x01, ...lg(34), 0xfd, 0xf0, 0x01, ...ls(40),

        // vy = y - vy * vdt; wy = bitselect(400, bitselect(-400, 0, vy >= vh + 400), vy < vh); viy = trunc_sat(vy + wy + 128.5)
        ...ldPair(2),
        ...ldPair(4),
        ...lg(33), 0xfd, 0xf2, 0x01, 0xfd, 0xf1, 0x01, ...lt(39),
        ...lg(36),
        ...lg(45), ...lg(46), ...lg(39), ...lg(40), ...lg(36), 0xfd, 0xf0, 0x01, 0xfd, 0x4c, 0xfd, 0x52,
        ...lg(39), ...lg(40), 0xfd, 0x49,
        0xfd, 0x52,
        ...lg(39), 0xfd, 0xf0, 0x01, ...lg(37), 0xfd, 0xf0, 0x01, 0xfd, 0xfc, 0x01, ...ls(42),

        // pVis1 (rock i, lane 1)
        ...lg(9), ...ic(-131072000), 0x71,
        ...lg(9), ...ic(22), 0x76, ...ic(31), 0x71,
        ...lg(9), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(11), 0x6c,
        0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
        ...lg(41), 0xfd, 0x1b, 1, ...ic(1023), 0x71, ...ic(10), 0x74, 0x72,
        ...lg(42), 0xfd, 0x1b, 1, ...ic(1023), 0x71, 0x72,
        ...ls(21),

        // pVis0 (rock i - 1, lane 0)
        ...lg(28), ...ic(-131072000), 0x71,
        ...lg(28), ...ic(22), 0x76, ...ic(31), 0x71,
        ...lg(28), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(11), 0x6c,
        0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
        ...lg(41), 0xfd, 0x1b, 0, ...ic(1023), 0x71, ...ic(10), 0x74, 0x72,
        ...lg(42), 0xfd, 0x1b, 0, ...ic(1023), 0x71, 0x72,
        ...ls(29),

        // Emit rock i first (front-to-back), then rock i - 1 (cap already guaranteed: visCount + 2 <= outCap)
        ...emitVisCheck(21, lg(7), false),
        ...emitVisCheck(29, [...lg(7), ...ic(1), 0x6b], false),
        ...lg(8), ...lg(12), 0x4e,
        0x04, 0x40,
          ...lg(6), ...lg(7), ...ic(2), 0x6b, 0x36, 0x02, 0x00,
          ...lg(8), 0x0f,
        0x0b,
        ...lg(7), ...ic(2), 0x6b, ...ls(7),
        0x0c, 2,
      0x0b,
    0x0b,

    // Scalar single-rock path (tail, odd alignment, hot/dead pair, dt == 0, or near outCap)
    ...lg(0), ...lg(7), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(9),
    ...ic(0), 0x4e,
    0x04, 0x40,
      ...lg(7), ...lg(10), 0x48,
      ...lg(11), ...ic(0), 0x4a, 0x71,
      0x04, 0x7f,
        ...lg(13), 0x45,
        0x04, 0x7f,
          ...ic(1),
        0x05,
          ...lg(5), ...lg(7), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
          ...lg(7), ...ic(31), 0x71, 0x76, ...ic(1), 0x71, 0x45,
        0x0b,
      0x05,
        ...ic(0),
      0x0b,
      0x04, 0x40,
        ...lg(7), ...ic(isF32 ? 2 : 3), 0x74, ...ls(26),
        ...ic(0x40302018), ...lg(9), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(27),
        ...ldOne(1),
        ...ldOne(3),
        ...lg(30), 0xa2, 0xa0, ...lt(31),
        ...lg(31), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9c, ...fc(500.0), 0xa2, 0xa1, ...ls(31),
        ...ldOne(2),
        ...ldOne(4),
        ...lg(30), 0xa2, 0xa1, ...lt(32),
        ...lg(32), ...lg(27), 0xb7, 0xa1, ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9c, ...fc(400.0), 0xa2, 0xa1, ...ls(32),
        ...lg(9), ...ic(-131072000), 0x71,
        ...lg(9), ...ic(22), 0x76, ...ic(31), 0x71,
        ...lg(9), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(11), 0x6c,
        0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
        ...lg(31), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(1023), 0x71, ...ic(10), 0x74, 0x72,
        ...lg(32), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(1023), 0x71, 0x72,
        ...ls(21),
      0x05,
        ...lg(9), ...ls(21),
      0x0b,
      ...emitVisCheck(21, lg(7), true),
    0x0b,

    ...lg(7), ...ic(1), 0x6b, ...ls(7),
    0x0c, 0,
    0x0b,
    0x0b,

    ...lg(6), ...ic(-1), 0x36, 0x02, 0x00,
    ...lg(8),
    0x0b,
  ];
  };
  const scanVisibleRocksEpochBody = makeScanVisibleRocksEpochBody(false);
  const scanVisibleRocksEpochF32Body = makeScanVisibleRocksEpochBody(true);

  // Function 7 (exported): buildEpochBucketsWasm(pPtr, xPtr, yPtr, vxPtr, vyPtr, n, hotListCap, metaPtr) -> hotCount
  // metaPtr layout:
  //   0..36 (i32[0..9]): cellOfPtr, subCellOfPtr, bucketPtr, hotBitsPtr, subCountPtr, subStartPtr, subWritePtr, subBoundsPtr, hotOutPtr, overflowFlag
  //   40 (f64): maxSpeed (in), 48 (f64): obsMaxVx (out), 56 (f64): obsMaxVy (out)
  // Locals:
  //   i32 (22): 8=i, 9=p, 10=hotCount, 11=cellOfPtr, 12=subCellOfPtr, 13=bucketPtr, 14=hotBitsPtr,
  //             15=subCountPtr, 16=subStartPtr, 17=subWritePtr, 18=subBoundsPtr, 19=hotOutPtr, 20=bitWords,
  //             21=sc, 22=sx, 23=sy, 24=cell, 25=sub, 26=off8, 27=subOff4, 28=offset, 29=pos
  //   f64 (7): 30=maxSpeed, 31=obsMaxVx, 32=obsMaxVy, 33=vx, 34=vy, 35=cx0, 36=cy0
  //   f32 (4): 37=fcx0, 38=fcy0, 39=fvx, 40=fvy
  const sbStride = 3328 * 4; // 13312
  const buildEpochBucketsWasmBody = [
    3,
    22, 0x7f,
    7, 0x7c,
    4, 0x7d,
    ...lg(7), 0x28, 0x02, 0x00, ...ls(11),
    ...lg(7), 0x28, 0x02, 0x04, ...ls(12),
    ...lg(7), 0x28, 0x02, 0x08, ...ls(13),
    ...lg(7), 0x28, 0x02, 0x0c, ...ls(14),
    ...lg(7), 0x28, 0x02, 0x10, ...ls(15),
    ...lg(7), 0x28, 0x02, 0x14, ...ls(16),
    ...lg(7), 0x28, 0x02, 0x18, ...ls(17),
    ...lg(7), 0x28, 0x02, 0x1c, ...ls(18),
    ...lg(7), 0x28, 0x02, 0x20, ...ls(19),
    ...lg(7), ...ic(0), 0x36, 0x02, 0x24, // overflowFlag = 0
    ...lg(7), 0x2b, 0x03, 0x28, ...ls(30), // maxSpeed

    // Clear hotBits[0..bitWords-1]
    ...lg(5), ...ic(31), 0x6a, ...ic(5), 0x76, ...ls(20),
    ...ic(0), ...ls(8),
    0x02, 0x40,
    0x03, 0x40,
    ...lg(8), ...lg(20), 0x48, 0x45, 0x0d, 1,
    ...lg(14), ...lg(8), ...ic(2), 0x74, 0x6a, ...ic(0), 0x36, 0x02, 0x00,
    ...lg(8), ...ic(1), 0x6a, ...ls(8),
    0x0c, 0,
    0x0b,
    0x0b,

    // Clear subCount[0..3327] & init subBounds
    ...ic(0), ...ls(8),
    0x02, 0x40,
    0x03, 0x40,
    ...lg(8), ...ic(3328), 0x48, 0x45, 0x0d, 1,
    ...lg(8), ...ic(2), 0x74, ...ls(27),
    ...lg(15), ...lg(27), 0x6a, ...ic(0), 0x36, 0x02, 0x00,
    ...lg(18), ...lg(27), 0x6a, ...lt(29), ...fc32(1e9), 0x38, 0x02, 0x00,
    ...lg(29), ...fc32(-1e9), 0x38, 0x02, ...lebU32(sbStride),
    ...lg(29), ...fc32(1e9), 0x38, 0x02, ...lebU32(sbStride * 2),
    ...lg(29), ...fc32(-1e9), 0x38, 0x02, ...lebU32(sbStride * 3),
    ...lg(29), ...fc32(1e9), 0x38, 0x02, ...lebU32(sbStride * 4),
    ...lg(29), ...fc32(-1e9), 0x38, 0x02, ...lebU32(sbStride * 5),
    ...lg(29), ...fc32(1e9), 0x38, 0x02, ...lebU32(sbStride * 6),
    ...lg(29), ...fc32(-1e9), 0x38, 0x02, ...lebU32(sbStride * 7),
    ...lg(29), ...fc32(0.0), 0x38, 0x02, ...lebU32(sbStride * 8),
    ...lg(29), ...fc32(0.0), 0x38, 0x02, ...lebU32(sbStride * 9),
    ...lg(8), ...ic(1), 0x6a, ...ls(8),
    0x0c, 0,
    0x0b,
    0x0b,

    // Pass 1: classify rocks + update subCounts + subBounds
    ...ic(0), ...ls(8),
    0x02, 0x40,
    0x03, 0x40,
    ...lg(8), ...lg(5), 0x48, 0x45, 0x0d, 1,
    0x02, 0x40, // continue target
      ...lg(0), ...lg(8), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(9),
      ...ic(0), 0x48,
      0x04, 0x40,
        // hotBits[i>>>5] |= 1<<(i&31)
        ...lg(14), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, ...lt(29), ...lg(29),
        0x28, 0x02, 0x00, ...ic(1), ...lg(8), ...ic(31), 0x71, 0x74, 0x72,
        0x36, 0x02, 0x00,
        0x0c, 1,
      0x0b,

      ...lg(8), ...ic(3), 0x74, ...ls(26),
      ...lg(3), ...lg(26), 0x6a, 0x2b, 0x03, 0x00, ...ls(33),
      ...lg(4), ...lg(26), 0x6a, 0x2b, 0x03, 0x00, ...ls(34),

      // !((vx >= -maxSpeed) & (vx <= maxSpeed) & (vy >= -maxSpeed) & (vy <= maxSpeed))
      ...lg(33), ...lg(30), 0x9a, 0x66,
      ...lg(33), ...lg(30), 0x65, 0x71,
      ...lg(34), ...lg(30), 0x9a, 0x66, 0x71,
      ...lg(34), ...lg(30), 0x65, 0x71,
      0x45,
      0x04, 0x40,
        ...lg(14), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, ...lt(29), ...lg(29),
        0x28, 0x02, 0x00, ...ic(1), ...lg(8), ...ic(31), 0x71, 0x74, 0x72,
        0x36, 0x02, 0x00,
        ...lg(10), ...lg(6), 0x48,
        0x04, 0x40,
          ...lg(19), ...lg(10), ...ic(2), 0x74, 0x6a, ...lg(8), 0x36, 0x02, 0x00,
        0x05,
          ...lg(7), ...ic(1), 0x36, 0x02, 0x24,
        0x0b,
        ...lg(10), ...ic(1), 0x6a, ...ls(10),
        0x0c, 1,
      0x0b,

      ...lg(31), ...lg(33), 0x99, 0xa5, ...ls(31),
      ...lg(32), ...lg(34), 0x99, 0xa5, ...ls(32),

      ...lg(9), ...ic(20), 0x76, ...ic(3), 0x71, ...ls(21),
      // cx0 = x[i] + half; cy0 = y[i] - half
      ...lg(1), ...lg(26), 0x6a, 0x2b, 0x03, 0x00,
      ...ic(0x2018100c), ...lg(21), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7,
      0xa0, ...ls(35),
      ...lg(2), ...lg(26), 0x6a, 0x2b, 0x03, 0x00,
      ...ic(0x2018100c), ...lg(21), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7,
      0xa1, ...ls(36),

      // sx = cx0 < 0 ? 0 : (cx0 >= 512 ? 63 : (i32.trunc_sat_f64_s(cx0) >> 3))
      ...lg(35), ...fc(0.0), 0x63,
      0x04, 0x7f, ...ic(0),
      0x05,
        ...lg(35), ...fc(512.0), 0x66,
        0x04, 0x7f, ...ic(63),
        0x05, ...lg(35), 0xfc, 0x02, ...ic(3), 0x75, 0x0b,
      0x0b, ...ls(22),

      // sy = cy0 < 0 ? 0 : (cy0 >= 416 ? 51 : (i32.trunc_sat_f64_s(cy0) >> 3))
      ...lg(36), ...fc(0.0), 0x63,
      0x04, 0x7f, ...ic(0),
      0x05,
        ...lg(36), ...fc(416.0), 0x66,
        0x04, 0x7f, ...ic(51),
        0x05, ...lg(36), 0xfc, 0x02, ...ic(3), 0x75, 0x0b,
      0x0b, ...ls(23),

      // cell = ((sy >> 2) << 4) | (sx >> 2); sub = (cell << 4) | ((sy & 3) << 2) | (sx & 3)
      ...lg(23), ...ic(2), 0x75, ...ic(4), 0x74, ...lg(22), ...ic(2), 0x75, 0x72, ...lt(24),
      ...ic(4), 0x74,
      ...lg(23), ...ic(3), 0x71, ...ic(2), 0x74, 0x72,
      ...lg(22), ...ic(3), 0x71, 0x72, ...ls(25),

      ...lg(11), ...lg(8), 0x6a, ...lg(24), 0x3a, 0x00, 0x00,
      ...lg(12), ...lg(8), ...ic(1), 0x74, 0x6a, ...lg(25), 0x3b, 0x01, 0x00,

      ...lg(25), ...ic(2), 0x74, ...ls(27),
      ...lg(15), ...lg(27), 0x6a, ...lt(29),
      ...lg(29), 0x28, 0x02, 0x00, ...ic(1), 0x6a, 0x36, 0x02, 0x00,

      // Update 10 f32 subBounds
      ...lg(35), 0xb6, ...ls(37),
      ...lg(36), 0xb6, ...ls(38),
      ...lg(33), 0xb6, ...ls(39),
      ...lg(34), 0xb6, ...ls(40),
      ...lg(18), ...lg(27), 0x6a, ...ls(29),

      ...lg(29), ...lg(29), 0x2a, 0x02, 0x00, ...lg(37), 0x96, 0x38, 0x02, 0x00,
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride), ...lg(37), 0x97, 0x38, 0x02, ...lebU32(sbStride),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 2), ...lg(38), 0x96, 0x38, 0x02, ...lebU32(sbStride * 2),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 3), ...lg(38), 0x97, 0x38, 0x02, ...lebU32(sbStride * 3),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 4), ...lg(39), 0x96, 0x38, 0x02, ...lebU32(sbStride * 4),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 5), ...lg(39), 0x97, 0x38, 0x02, ...lebU32(sbStride * 5),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 6), ...lg(40), 0x96, 0x38, 0x02, ...lebU32(sbStride * 6),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 7), ...lg(40), 0x97, 0x38, 0x02, ...lebU32(sbStride * 7),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 8),
      ...ic(0x1c150e0a), ...lg(21), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb2, 0x97, 0x38, 0x02, ...lebU32(sbStride * 8),
      ...lg(29), ...lg(29), 0x2a, 0x02, ...lebU32(sbStride * 9),
      ...ic(0x2018100c), ...lg(21), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb2, 0x97, 0x38, 0x02, ...lebU32(sbStride * 9),
    0x0b,
    ...lg(8), ...ic(1), 0x6a, ...ls(8),
    0x0c, 0,
    0x0b,
    0x0b,

    // Prefix sum subStart & subWrite
    ...ic(0), ...ls(8),
    ...ic(0), ...ls(28),
    0x02, 0x40,
    0x03, 0x40,
    ...lg(8), ...ic(3328), 0x48, 0x45, 0x0d, 1,
    ...lg(8), ...ic(2), 0x74, ...ls(27),
    ...lg(16), ...lg(27), 0x6a, ...lg(28), 0x36, 0x02, 0x00,
    ...lg(17), ...lg(27), 0x6a, ...lg(28), 0x36, 0x02, 0x00,
    ...lg(28), ...lg(15), ...lg(27), 0x6a, 0x28, 0x02, 0x00, 0x6a, ...ls(28),
    ...lg(8), ...ic(1), 0x6a, ...ls(8),
    0x0c, 0,
    0x0b,
    0x0b,
    ...lg(16), ...ic(sbStride), 0x6a, ...lg(28), 0x36, 0x02, 0x00,

    // Pass 2: scatter bucketRockIdx
    ...ic(0), ...ls(8),
    0x02, 0x40,
    0x03, 0x40,
    ...lg(8), ...lg(5), 0x48, 0x45, 0x0d, 1,
    ...lg(14), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
    ...lg(8), ...ic(31), 0x71, 0x76, ...ic(1), 0x71, 0x45,
    0x04, 0x40,
      ...lg(12), ...lg(8), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ic(2), 0x74, ...ls(27),
      ...lg(17), ...lg(27), 0x6a, ...ls(29), ...lg(29),
      0x28, 0x02, 0x00, ...ls(28),
      ...lg(29), ...lg(28), ...ic(1), 0x6a, 0x36, 0x02, 0x00,
      ...lg(13), ...lg(28), ...ic(2), 0x74, 0x6a, ...lg(8), 0x36, 0x02, 0x00,
    0x0b,
    ...lg(8), ...ic(1), 0x6a, ...ls(8),
    0x0c, 0,
    0x0b,
    0x0b,

    ...lg(7), ...lg(31), 0x39, 0x03, 0x30,
    ...lg(7), ...lg(32), 0x39, 0x03, 0x38,
    ...lg(10),
    0x0b,
  ];

  const vc32f = (v) => [0xfd, 0x0c, ...f32Bytes(v), ...f32Bytes(v), ...f32Bytes(v), ...f32Bytes(v)];

  // Function 8 / 14: compactRocksWasm / compactRocksWasmF32 (pPtr, xPtr, yPtr, vxPtr, vyPtr, len) -> newLen
  const makeCompactRocksWasmBody = (isF32) => {
    const shift = isF32 ? 2 : 3;
    const ldOp = isF32 ? 0x28 : 0x29;
    const stOp = isF32 ? 0x36 : 0x37;
    const align = isF32 ? 0x02 : 0x03;
    return [
      1,
      5, 0x7f, // 6=write, 7=read, 8=p, 9=wOff, 10=rOff
      ...ic(0), ...ls(6),
      0x02, 0x40, 0x03, 0x40,
        ...lg(6), ...lg(5), 0x4e, 0x0d, 1,
        ...lg(0), ...lg(6), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ic(0), 0x48, 0x0d, 1,
        ...lg(6), ...ic(1), 0x6a, ...ls(6), 0x0c, 0,
      0x0b, 0x0b,
      ...lg(6), ...lg(5), 0x4e, 0x04, 0x40, ...lg(5), 0x0f, 0x0b,
      ...lg(6), ...ic(1), 0x6a, ...ls(7),
      0x02, 0x40, 0x03, 0x40,
        ...lg(7), ...lg(5), 0x4e, 0x0d, 1,
        ...lg(0), ...lg(7), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(8),
        ...ic(0), 0x4e,
        0x04, 0x40,
          ...lg(6), ...ic(shift), 0x74, ...ls(9),
          ...lg(7), ...ic(shift), 0x74, ...ls(10),
          ...lg(1), ...lg(9), 0x6a, ...lg(1), ...lg(10), 0x6a, ldOp, align, 0x00, stOp, align, 0x00,
          ...lg(2), ...lg(9), 0x6a, ...lg(2), ...lg(10), 0x6a, ldOp, align, 0x00, stOp, align, 0x00,
          ...lg(3), ...lg(9), 0x6a, ...lg(3), ...lg(10), 0x6a, ldOp, align, 0x00, stOp, align, 0x00,
          ...lg(4), ...lg(9), 0x6a, ...lg(4), ...lg(10), 0x6a, ldOp, align, 0x00, stOp, align, 0x00,
          ...lg(0), ...lg(6), ...ic(2), 0x74, 0x6a, ...lg(8), 0x36, 0x02, 0x00,
          ...lg(6), ...ic(1), 0x6a, ...ls(6),
        0x0b,
        ...lg(7), ...ic(1), 0x6a, ...ls(7), 0x0c, 0,
      0x0b, 0x0b,
      ...lg(6),
      0x0b,
    ];
  };
  const compactRocksWasmBody = makeCompactRocksWasmBody(false);
  const compactRocksWasmF32Body = makeCompactRocksWasmBody(true);

  // Function 9 (internal): stepOneScalarF32(xPtr, yPtr, vxPtr, vyPtr, pPtr, idx) -> isDead
  // Locals: 6=off4, 7=p, 8=ixB, 9=iyB, 10=wx, 11=wy, 12=h (i32); 13=x, 14=y (f32)
  const stepOneScalarF32Body = [
    2,
    7, 0x7f,
    2, 0x7d,
    ...lg(5), ...ic(2), 0x74, ...lt(6),
    ...lg(4), 0x6a, 0x28, 0x02, 0x00, ...lt(7),
    ...ic(0), 0x48,
    0x04, 0x40, ...ic(1), 0x0f, 0x0b,
    // x = f32.load(xPtr + off4) + f32.load(vxPtr + off4)
    ...lg(0), ...lg(6), 0x6a, 0x2a, 0x02, 0x00,
    ...lg(2), ...lg(6), 0x6a, 0x2a, 0x02, 0x00,
    0x92, ...lt(13),
    ...fc32(128.5), 0x92, 0xfc, 0x00, ...lt(8),
    ...ic(ROCK_PACK_BIAS), 0x48,
    0x04, 0x7f, ...ic(VIRTUAL_WIDTH),
    0x05, ...lg(8), ...ic(ROCK_PACK_BIAS + VIRTUAL_WIDTH), 0x4e,
      0x04, 0x7f, ...ic(-VIRTUAL_WIDTH), 0x05, ...ic(0), 0x0b,
    0x0b, ...ls(10),
    ...lg(0), ...lg(6), 0x6a, ...lg(13), ...lg(10), 0xb2, 0x92, 0x38, 0x02, 0x00,
    ...lg(8), ...lg(10), 0x6a, ...ls(8),
    // h = (0x40302018 >>> (((p >>> 20) & 3) << 3)) & 255
    ...ic(0x40302018), ...lg(7), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(12),
    // y = f32.load(yPtr + off4) - f32.load(vyPtr + off4)
    ...lg(1), ...lg(6), 0x6a, 0x2a, 0x02, 0x00,
    ...lg(3), ...lg(6), 0x6a, 0x2a, 0x02, 0x00,
    0x93, ...lt(14),
    ...fc32(128.5), 0x92, 0xfc, 0x00, ...lt(9),
    ...ic(ROCK_PACK_BIAS), ...lg(12), 0x6a, 0x6b, ...lt(11),
    ...ic(0), 0x48,
    0x04, 0x7f, ...ic(VIRTUAL_HEIGHT),
    0x05, ...lg(11), ...ic(VIRTUAL_HEIGHT), 0x4e,
      0x04, 0x7f, ...ic(-VIRTUAL_HEIGHT), 0x05, ...ic(0), 0x0b,
    0x0b, ...ls(11),
    ...lg(1), ...lg(6), 0x6a, ...lg(14), ...lg(11), 0xb2, 0x92, 0x38, 0x02, 0x00,
    ...lg(9), ...lg(11), 0x6a, ...ls(9),
    // packed[idx]
    ...lg(4), ...lg(6), 0x6a,
    ...lg(7), ...ic(-131072000), 0x71,
    ...lg(7), ...ic(22), 0x76, ...ic(31), 0x71,
    ...lg(7), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b,
    0x6a, ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
    ...lg(8), ...ic(10), 0x74, 0x72, ...lg(9), 0x72,
    0x36, 0x02, 0x00,
    ...ic(0),
    0x0b,
  ];

  // Function 10 (exported): stepRocksSimdF32(xPtr, yPtr, vxPtr, vyPtr, pPtr, len) -> anyDead
  // Locals:
  //   i32 (4): 6=i, 7=anyDead, 8=limit4, 9=off4
  //   v128 (18): 10=vp, 11=vx4, 12=vy4, 13=vh, 14=vwx, 15=vwy, 16=vix, 17=viy,
  //              18=v1285, 19=v128, 20=v628, 21=v500, 22=v400, 23=vm400, 24=vSizes, 25=vBias, 26=vm500, 27=v0
  const stepRocksSimdF32Body = [
    2,
    4, 0x7f,
    18, 0x7b,
    ...lg(5), ...ic(-4), 0x71, ...ls(8),
    ...vc32f(128.5), ...ls(18),
    ...vc32f(128.0), ...ls(19),
    ...vc32f(628.0), ...ls(20),
    ...vc32f(500.0), ...ls(21),
    ...vc32f(400.0), ...ls(22),
    ...vc32f(-400.0), ...ls(23),
    ...vc32(0x40302018, 0, 0, 0), ...ls(24),
    ...vc32(128, 128, 128, 128), ...ls(25),
    ...vc32f(-500.0), ...ls(26),
    ...vc32f(0.0), ...ls(27),

    0x02, 0x40, 0x03, 0x40,
      ...lg(6), ...lg(8), 0x48, 0x45, 0x0d, 1,
      ...lg(6), ...ic(2), 0x74, ...lt(9),
      ...lg(4), 0x6a, 0xfd, 0x00, 0x02, 0x00, ...lt(10),
      0xfd, 0xa4, 0x01, 0x45, 0x45,
      0x04, 0x40,
        // Scalar fallback for 4-rock chunk containing dead rock(s)
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), 0x10, 9, ...lg(7), 0x72, ...ls(7),
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), ...ic(1), 0x6a, 0x10, 9, ...lg(7), 0x72, ...ls(7),
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), ...ic(2), 0x6a, 0x10, 9, ...lg(7), 0x72, ...ls(7),
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), ...ic(3), 0x6a, 0x10, 9, ...lg(7), 0x72, ...ls(7),
      0x05,
        // 4-wide f32x4 SIMD step + repack
        ...lg(0), ...lg(9), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        ...lg(2), ...lg(9), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        0xfd, 0xe4, 0x01, ...ls(11),
        ...lg(1), ...lg(9), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        ...lg(3), ...lg(9), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        0xfd, 0xe5, 0x01, ...ls(12),

        // xB = vx4 + 128.5; vix = trunc_sat_f32x4_s(xB)
        ...lg(11), ...lg(18), 0xfd, 0xe4, 0x01, ...lt(14),
        0xfd, 0xf8, 0x01, ...ls(16),
        ...lg(21),
        ...lg(26), ...lg(27), ...lg(14), ...lg(20), 0xfd, 0x46, 0xfd, 0x52,
        ...lg(14), ...lg(19), 0xfd, 0x43,
        0xfd, 0x52, ...ls(14),
        ...lg(0), ...lg(9), 0x6a, ...lg(11), ...lg(14), 0xfd, 0xe4, 0x01, 0xfd, 0x0b, 0x02, 0x00,
        ...lg(16), ...lg(14), 0xfd, 0xf8, 0x01, 0xfd, 0xae, 0x01, ...ls(16),

        // vh = f32x4(128 + h)
        ...lg(24),
        ...lg(10), ...ic(20), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e,
        0xfd, 0x0e, ...ic(255), 0xfd, 0x11, 0xfd, 0x4e,
        ...lg(25), 0xfd, 0xae, 0x01, 0xfd, 0xfa, 0x01, ...ls(13),

        // yB = vy4 + 128.5; viy = trunc_sat_f32x4_s(yB)
        ...lg(12), ...lg(18), 0xfd, 0xe4, 0x01, ...lt(15),
        0xfd, 0xf8, 0x01, ...ls(17),
        ...lg(22),
        ...lg(23), ...lg(27), ...lg(15), ...lg(13), ...lg(22), 0xfd, 0xe4, 0x01, 0xfd, 0x46, 0xfd, 0x52,
        ...lg(15), ...lg(13), 0xfd, 0x43,
        0xfd, 0x52, ...ls(15),
        ...lg(1), ...lg(9), 0x6a, ...lg(12), ...lg(15), 0xfd, 0xe4, 0x01, 0xfd, 0x0b, 0x02, 0x00,
        ...lg(17), ...lg(15), 0xfd, 0xf8, 0x01, 0xfd, 0xae, 0x01, ...ls(17),

        // SIMD 4-lane metadata repack
        ...lg(4), ...lg(9), 0x6a,
        ...lg(10), ...vc32(-131072000, -131072000, -131072000, -131072000), 0xfd, 0x4e,
        ...lg(10), ...ic(22), 0xfd, 0xad, 0x01, ...ic(31), 0xfd, 0x11, 0xfd, 0x4e,
        ...lg(10), ...ic(27), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e, ...ic(1), 0xfd, 0x11, 0xfd, 0xb1, 0x01,
        0xfd, 0xae, 0x01, ...ic(31), 0xfd, 0x11, 0xfd, 0x4e, ...ic(22), 0xfd, 0xab, 0x01, 0xfd, 0x50,
        ...lg(16), ...ic(10), 0xfd, 0xab, 0x01, 0xfd, 0x50,
        ...lg(17), 0xfd, 0x50,
        0xfd, 0x0b, 0x02, 0x00,
      0x0b,
      ...lg(6), ...ic(4), 0x6a, ...ls(6), 0x0c, 0,
    0x0b, 0x0b,

    // Tail 0..3
    0x02, 0x40, 0x03, 0x40,
      ...lg(6), ...lg(5), 0x48, 0x45, 0x0d, 1,
      ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(6), 0x10, 9, ...lg(7), 0x72, ...ls(7),
      ...lg(6), ...ic(1), 0x6a, ...ls(6), 0x0c, 0,
    0x0b, 0x0b,
    ...lg(7),
    0x0b,
  ];

  // Function 12 (internal): stepOneEpochScalarF32(xPtr, yPtr, vxPtr, vyPtr, pPtr, idx, dt) -> isDead
  // Locals: 7=off4, 8=p, 9=ixB, 10=iyB, 11=h, 12=f (i32); 13=x, 14=y, 15=fdt (f32)
  const stepOneEpochScalarF32Body = [
    2,
    6, 0x7f,
    3, 0x7d,
    ...lg(5), ...ic(2), 0x74, ...lt(7),
    ...lg(4), 0x6a, 0x28, 0x02, 0x00, ...lt(8),
    ...ic(0), 0x48,
    0x04, 0x40, ...ic(1), 0x0f, 0x0b,
    ...lg(6), 0xb2, ...ls(15),
    // x = f32(x + vx*fdt); x = x - floor((x + 0.5) / 500) * 500
    ...lg(0), ...lg(7), 0x6a, 0x2a, 0x02, 0x00,
    ...lg(2), ...lg(7), 0x6a, 0x2a, 0x02, 0x00,
    ...lg(15), 0x94, 0x92, ...lt(13),
    ...lg(13), ...fc32(0.5), 0x92, ...fc32(500.0), 0x95, 0x8e, ...fc32(500.0), 0x94,
    0x93, ...ls(13),
    ...lg(0), ...lg(7), 0x6a, ...lg(13), 0x38, 0x02, 0x00,
    ...lg(13), ...fc32(128.5), 0x92, 0xfc, 0x00, ...ls(9),

    // h
    ...ic(0x40302018), ...lg(8), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(11),

    // y = f32(y - vy*fdt); y = y - floor((y - h + 0.5) / 400) * 400
    ...lg(1), ...lg(7), 0x6a, 0x2a, 0x02, 0x00,
    ...lg(3), ...lg(7), 0x6a, 0x2a, 0x02, 0x00,
    ...lg(15), 0x94, 0x93, ...lt(14),
    ...lg(14), ...lg(11), 0xb2, 0x93, ...fc32(0.5), 0x92, ...fc32(400.0), 0x95, 0x8e, ...fc32(400.0), 0x94,
    0x93, ...ls(14),
    ...lg(1), ...lg(7), 0x6a, ...lg(14), 0x38, 0x02, 0x00,
    ...lg(14), ...fc32(128.5), 0x92, 0xfc, 0x00, ...ls(10),

    // f & repack
    ...lg(8), ...ic(22), 0x76, ...ic(31), 0x71,
    ...lg(8), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(6), 0x6c,
    0x6a, ...ic(31), 0x71, ...ic(22), 0x74, ...ls(12),
    ...lg(4), ...lg(7), 0x6a,
    ...lg(8), ...ic(-131072000), 0x71, ...lg(12), 0x72,
    ...lg(9), ...ic(1023), 0x71, ...ic(10), 0x74, 0x72,
    ...lg(10), ...ic(1023), 0x71, 0x72,
    0x36, 0x02, 0x00,
    ...ic(0),
    0x0b,
  ];

  // Function 13 (exported): stepRocksEpochSimdF32(xPtr, yPtr, vxPtr, vyPtr, pPtr, epCount, hotBitsPtr, dt) -> 0
  // Locals:
  //   i32 (4): 8=i, 9=limit4, 10=off4, 11=quadHot
  //   v128 (12): 12=vp, 13=vx4, 14=vy4, 15=vh, 16=vdt, 17=vix, 18=viy, 19=c05, 20=c500, 21=c400, 22=c1285, 23=vSizes
  const stepRocksEpochSimdF32Body = [
    2,
    4, 0x7f,
    12, 0x7b,
    ...lg(7), ...ic(0), 0x4c,
    0x04, 0x40, ...ic(0), 0x0f, 0x0b,
    ...lg(5), ...ic(-4), 0x71, ...ls(9),
    ...lg(7), 0xb2, 0xfd, 0x13, ...ls(16),
    ...vc32f(0.5), ...ls(19),
    ...vc32f(500.0), ...ls(20),
    ...vc32f(400.0), ...ls(21),
    ...vc32f(128.5), ...ls(22),
    ...vc32(0x40302018, 0, 0, 0), ...ls(23),

    0x02, 0x40, 0x03, 0x40,
      ...lg(8), ...lg(9), 0x48, 0x45, 0x0d, 1,
      ...lg(8), ...ic(2), 0x74, ...lt(10),
      ...lg(4), 0x6a, 0xfd, 0x00, 0x02, 0x00, ...ls(12),
      ...lg(6), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
      ...lg(8), ...ic(31), 0x71, 0x76, ...ic(15), 0x71, ...lt(11),

      // if (quadHot == 0 && bitmask(vp) == 0) -> 4-wide f32x4 SIMD
      0x45,
      ...lg(12), 0xfd, 0xa4, 0x01, 0x45,
      0x71,
      0x04, 0x40,
        // vx4 = x4 + vx4*vdt; vx4 = vx4 - floor((vx4 + 0.5) / 500) * 500
        ...lg(0), ...lg(10), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        ...lg(2), ...lg(10), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        ...lg(16), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01, ...ls(13),
        ...lg(13),
        ...lg(13), ...lg(19), 0xfd, 0xe4, 0x01, ...lg(20), 0xfd, 0xe7, 0x01, 0xfd, 0x68, ...lg(20), 0xfd, 0xe6, 0x01,
        0xfd, 0xe5, 0x01, ...ls(13),
        ...lg(0), ...lg(10), 0x6a, ...lg(13), 0xfd, 0x0b, 0x02, 0x00,
        ...lg(13), ...lg(22), 0xfd, 0xe4, 0x01, 0xfd, 0xf8, 0x01, ...ls(17),

        // vh = f32x4(h)
        ...lg(23),
        ...lg(12), ...ic(20), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e,
        0xfd, 0x0e, ...ic(255), 0xfd, 0x11, 0xfd, 0x4e,
        0xfd, 0xfa, 0x01, ...ls(15),

        // vy4 = y4 - vy4*vdt; vy4 = vy4 - floor((vy4 - vh + 0.5) / 400) * 400
        ...lg(1), ...lg(10), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        ...lg(3), ...lg(10), 0x6a, 0xfd, 0x00, 0x02, 0x00,
        ...lg(16), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(14),
        ...lg(14),
        ...lg(14), ...lg(15), 0xfd, 0xe5, 0x01, ...lg(19), 0xfd, 0xe4, 0x01, ...lg(21), 0xfd, 0xe7, 0x01, 0xfd, 0x68, ...lg(21), 0xfd, 0xe6, 0x01,
        0xfd, 0xe5, 0x01, ...ls(14),
        ...lg(1), ...lg(10), 0x6a, ...lg(14), 0xfd, 0x0b, 0x02, 0x00,
        ...lg(14), ...lg(22), 0xfd, 0xe4, 0x01, 0xfd, 0xf8, 0x01, ...ls(18),

        // SIMD 4-lane epoch metadata repack
        ...lg(4), ...lg(10), 0x6a,
        ...lg(12), ...vc32(-131072000, -131072000, -131072000, -131072000), 0xfd, 0x4e,
        ...lg(12), ...ic(22), 0xfd, 0xad, 0x01, ...ic(31), 0xfd, 0x11, 0xfd, 0x4e,
        ...lg(12), ...ic(27), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e, ...ic(1), 0xfd, 0x11, 0xfd, 0xb1, 0x01,
        ...lg(7), 0xfd, 0x11, 0xfd, 0xb5, 0x01,
        0xfd, 0xae, 0x01, ...ic(31), 0xfd, 0x11, 0xfd, 0x4e, ...ic(22), 0xfd, 0xab, 0x01, 0xfd, 0x50,
        ...lg(17), ...ic(1023), 0xfd, 0x11, 0xfd, 0x4e, ...ic(10), 0xfd, 0xab, 0x01, 0xfd, 0x50,
        ...lg(18), ...ic(1023), 0xfd, 0x11, 0xfd, 0x4e, 0xfd, 0x50,
        0xfd, 0x0b, 0x02, 0x00,
      0x05,
        // Scalar fallback for each non-hot alive rock in the 4-pack
        ...lg(11), ...ic(1), 0x71, 0x45, 0x04, 0x40, ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...lg(7), 0x10, 12, 0x1a, 0x0b,
        ...lg(11), ...ic(2), 0x71, 0x45, 0x04, 0x40, ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...ic(1), 0x6a, ...lg(7), 0x10, 12, 0x1a, 0x0b,
        ...lg(11), ...ic(4), 0x71, 0x45, 0x04, 0x40, ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...ic(2), 0x6a, ...lg(7), 0x10, 12, 0x1a, 0x0b,
        ...lg(11), ...ic(8), 0x71, 0x45, 0x04, 0x40, ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...ic(3), 0x6a, ...lg(7), 0x10, 12, 0x1a, 0x0b,
      0x0b,
      ...lg(8), ...ic(4), 0x6a, ...ls(8), 0x0c, 0,
    0x0b, 0x0b,

    // Tail 0..3
    0x02, 0x40, 0x03, 0x40,
      ...lg(8), ...lg(5), 0x48, 0x45, 0x0d, 1,
      ...lg(6), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
      ...lg(8), ...ic(31), 0x71, 0x76, ...ic(1), 0x71, 0x45,
      0x04, 0x40,
        ...lg(0), ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(8), ...lg(7), 0x10, 12, 0x1a,
      0x0b,
      ...lg(8), ...ic(1), 0x6a, ...ls(8), 0x0c, 0,
    0x0b, 0x0b,
    ...ic(0),
    0x0b,
  ];

  const xorShiftStep = (dstLoc) => [
    ...lg(6), ...lg(6), ...ic(13), 0x74, 0x73, ...ls(6),
    ...lg(6), ...lg(6), ...ic(17), 0x76, 0x73, ...ls(6),
    ...lg(6), ...lg(6), ...ic(5), 0x74, 0x73, ...lt(6), ...ls(dstLoc),
  ];

  // Exported (post-t32): spawnEdgeRocksWasm(xPtr, yPtr, vxPtr, vyPtr, pPtr, count, seed, flags) -> count
  // flags: bit0=fastRocks, bit1=babyRocks, bit2=isDenseF32
  // Locals:
  //   8..18 (11 i32): i, off4, offC, r0, r1, r2, r3, ixB, iyB, metaPrefix, isF32
  //   19..24 (6 f64): x64, y64, vx64, vy64, velScale64, depth64
  //   25..30 (6 f32): x32, y32, vx32, vy32, velScale32, depth32
  const spawnEdgeRocksWasmBody = [
    3,
    11, 0x7f,
    6, 0x7c,
    6, 0x7d,
    // if (seed === 0) seed = 0x9e3779b9
    ...lg(6), 0x45,
    0x04, 0x40, ...ic(-1640531527), ...ls(6), 0x0b,
    // isF32 = (flags >>> 2) & 1
    ...lg(7), ...ic(2), 0x76, ...ic(1), 0x71, ...ls(18),
    // metaPrefix = ((flags & 2) ? 0 : 3) << 20
    ...lg(7), ...ic(2), 0x71, 0x04, 0x7f, ...ic(0), 0x05, ...ic(3 << 20), 0x0b, ...ls(17),
    // velScale = (flags & 1) ? 2.0 : 1.0
    ...lg(7), ...ic(1), 0x71,
    0x04, 0x7c, ...fc(2.0), 0x05, ...fc(1.0), 0x0b, ...ls(23),
    ...lg(7), ...ic(1), 0x71,
    0x04, 0x7d, ...fc32(2.0), 0x05, ...fc32(1.0), 0x0b, ...ls(29),

    ...ic(0), ...ls(8),
    0x02, 0x40, 0x03, 0x40,
      ...lg(8), ...lg(5), 0x4e, 0x0d, 1,
      ...xorShiftStep(11),
      ...xorShiftStep(12),
      ...xorShiftStep(13),
      ...xorShiftStep(14),
      ...lg(8), ...ic(2), 0x74, ...ls(9),
      // uDepth = (r0 >>> 8) || 1 -> local 15 (ixB temp)
      ...lg(11), ...ic(8), 0x76, ...lt(15), 0x45,
      0x04, 0x40, ...ic(1), ...ls(15), 0x0b,

      ...lg(18),
      0x04, 0x40,
        // f32 dense path
        ...fc32(32.0), ...lg(15), 0xb2, ...fc32(64.0 / 16777216.0), 0x94, 0x93, ...ls(30),
        ...lg(11), ...ic(1), 0x71, 0x45,
        0x04, 0x40,
          ...lg(30), ...ls(25),
          ...lg(12), ...ic(16), 0x76, ...ic(400), 0x6c, ...ic(16), 0x76, ...lt(16),
          0xb2, ...ls(26),
          ...lg(25), ...fc32(128.5), 0x92, 0xfc, 0x00, ...ls(15),
          ...lg(16), ...ic(128), 0x6a, ...ls(16),
        0x05,
          ...lg(12), ...ic(16), 0x76, ...ic(500), 0x6c, ...ic(16), 0x76, ...lt(15),
          0xb2, ...ls(25),
          ...lg(30), ...ls(26),
          ...lg(15), ...ic(128), 0x6a, ...ls(15),
          ...lg(26), ...fc32(128.5), 0x92, 0xfc, 0x00, ...ls(16),
        0x0b,
        ...lg(13), ...ic(8), 0x76, 0xb2, ...fc32(5.0 / 16777216.0), 0x94, ...fc32(2.5), 0x93, ...lg(29), 0x94, ...ls(27),
        ...lg(14), ...ic(8), 0x76, 0xb2, ...fc32(5.0 / 16777216.0), 0x94, ...fc32(2.5), 0x93, ...lg(29), 0x94, ...ls(28),
        ...lg(0), ...lg(9), 0x6a, ...lg(25), 0x38, 0x02, 0x00,
        ...lg(1), ...lg(9), 0x6a, ...lg(26), 0x38, 0x02, 0x00,
        ...lg(2), ...lg(9), 0x6a, ...lg(27), 0x38, 0x02, 0x00,
        ...lg(3), ...lg(9), 0x6a, ...lg(28), 0x38, 0x02, 0x00,
      0x05,
        // f64 path
        ...lg(8), ...ic(3), 0x74, ...ls(10),
        ...fc(32.0), ...lg(15), 0xb7, ...fc(64.0 / 16777216.0), 0xa2, 0xa1, ...ls(24),
        ...lg(11), ...ic(1), 0x71, 0x45,
        0x04, 0x40,
          ...lg(24), ...ls(19),
          ...lg(12), ...ic(16), 0x76, ...ic(400), 0x6c, ...ic(16), 0x76, ...lt(16),
          0xb7, ...ls(20),
          ...lg(19), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ls(15),
          ...lg(16), ...ic(128), 0x6a, ...ls(16),
        0x05,
          ...lg(12), ...ic(16), 0x76, ...ic(500), 0x6c, ...ic(16), 0x76, ...lt(15),
          0xb7, ...ls(19),
          ...lg(24), ...ls(20),
          ...lg(15), ...ic(128), 0x6a, ...ls(15),
          ...lg(20), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ls(16),
        0x0b,
        ...lg(13), ...ic(8), 0x76, 0xb7, ...fc(5.0 / 16777216.0), 0xa2, ...fc(2.5), 0xa1, ...lg(23), 0xa2, ...ls(21),
        ...lg(14), ...ic(8), 0x76, 0xb7, ...fc(5.0 / 16777216.0), 0xa2, ...fc(2.5), 0xa1, ...lg(23), 0xa2, ...ls(22),
        ...lg(0), ...lg(10), 0x6a, ...lg(19), 0x39, 0x03, 0x00,
        ...lg(1), ...lg(10), 0x6a, ...lg(20), 0x39, 0x03, 0x00,
        ...lg(2), ...lg(10), 0x6a, ...lg(21), 0x39, 0x03, 0x00,
        ...lg(3), ...lg(10), 0x6a, ...lg(22), 0x39, 0x03, 0x00,
      0x0b,

      // packed[i] = (((r1 >>> 5) & 1) << 28) | ((r1 & 31) << 22) | metaPrefix | (ixB << 10) | iyB
      ...lg(4), ...lg(9), 0x6a,
      ...lg(12), ...ic(5), 0x76, ...ic(1), 0x71, ...ic(28), 0x74,
      ...lg(12), ...ic(31), 0x71, ...ic(22), 0x74, 0x72,
      ...lg(17), 0x72,
      ...lg(15), ...ic(10), 0x74, 0x72,
      ...lg(16), 0x72,
      0x36, 0x02, 0x00,

      ...lg(8), ...ic(1), 0x6a, ...ls(8), 0x0c, 0,
    0x0b, 0x0b,
    ...lg(5),
    0x0b,
  ];

  const t32 = buildTile32Functions(16, types.length);
  const spawnFnIdx = 16 + t32.bodies.length;
  const allTypes = [...types, ...t32.types];
  const allFnTypeIndices = [0, 1, 2, 2, 3, 4, 3, 4, 0, 1, 0, 2, 3, 4, 0, 3, ...t32.fnTypeIndices, 4];
  const allExports = [
    ...asciiStr('stepRocksSimd'), 0x00, 0,
    ...asciiStr('scanActiveRockGrid'), 0x00, 2,
    ...asciiStr('scanVisibleRocks'), 0x00, 3,
    ...asciiStr('stepRocksEpochSimd'), 0x00, 5,
    ...asciiStr('scanVisibleRocksEpoch'), 0x00, 6,
    ...asciiStr('buildEpochBucketsWasm'), 0x00, 7,
    ...asciiStr('compactRocksWasm'), 0x00, 8,
    ...asciiStr('stepRocksSimdF32'), 0x00, 10,
    ...asciiStr('scanActiveRockGridF32'), 0x00, 11,
    ...asciiStr('stepRocksEpochSimdF32'), 0x00, 13,
    ...asciiStr('compactRocksWasmF32'), 0x00, 14,
    ...asciiStr('scanVisibleRocksEpochF32'), 0x00, 15,
    ...t32.exports.flatMap((e) => [...asciiStr(e.name), 0x00, e.fnIdx]),
    ...asciiStr('spawnEdgeRocksWasm'), 0x00, spawnFnIdx,
  ];
  const exportCount = 13 + t32.exports.length;
  const allBodies = [
    simdStepBody,
    scalarStepBody,
    scanActiveRockGridBody,
    scanVisibleRocksBody,
    stepOneEpochScalarBody,
    stepRocksEpochSimdBody,
    scanVisibleRocksEpochBody,
    buildEpochBucketsWasmBody,
    compactRocksWasmBody,
    stepOneScalarF32Body,
    stepRocksSimdF32Body,
    scanActiveRockGridF32Body,
    stepOneEpochScalarF32Body,
    stepRocksEpochSimdF32Body,
    compactRocksWasmF32Body,
    scanVisibleRocksEpochF32Body,
    ...t32.bodies,
    spawnEdgeRocksWasmBody,
  ];

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, [allTypes.length, ...allTypes.flat()]),
    ...section(2, [1, ...asciiStr('env'), ...asciiStr('mem'), 0x02, 0x00, 0x01]),
    ...section(3, [allFnTypeIndices.length, ...allFnTypeIndices]),
    ...section(7, [exportCount, ...allExports]),
    ...section(10, [
      allBodies.length,
      ...allBodies.flatMap((b) => [...lebU32(b.length), ...b]),
    ]),
  ]);
}

let cachedSupport = null;
let cachedModule = null;
let simdEnabled = true;

export function isWasmSimdSupported() {
  if (cachedSupport !== null) return cachedSupport;
  try {
    cachedSupport =
      typeof WebAssembly === 'object' &&
      typeof WebAssembly.validate === 'function' &&
      WebAssembly.validate(SIMD_PROBE_BYTES);
  } catch {
    cachedSupport = false;
  }
  return cachedSupport;
}

export function isWasmSimdEnabled() {
  return simdEnabled && isWasmSimdSupported();
}

export function setWasmSimdEnabled(enabled) {
  simdEnabled = Boolean(enabled);
}

function getCompiledRockModule() {
  if (!isWasmSimdSupported()) return null;
  if (!cachedModule) {
    cachedModule = new WebAssembly.Module(buildRockSimdWasmBytes());
  }
  return cachedModule;
}

export const WASM_GRID_PAIR_CAP = 16384;
export const WASM_VIS_OUT_CAP = 2048;

export function computeRockPoolLayout(cap, includeBackBuffer = true) {
  const isDenseF32 = cap >= DENSE_F32_THRESHOLD;
  const coordBytesLen = align16(cap * (isDenseF32 ? 4 : 8));
  const pBytesLen = align16(cap * 4);
  const offsets = {
    x: 0,
    y: coordBytesLen,
    vx: coordBytesLen * 2,
    vy: coordBytesLen * 3,
    packed: coordBytesLen * 4,
  };
  let totalBytes = offsets.packed + pBytesLen;
  let scratchOffsets = null;
  let epochOffsets = null;
  let epochBackOffsets = null;
  const hitsCap = cap >= 16384 ? Math.min(TILE32_HITS_CAP, cap) : 16384;
  if (cap >= 1024) {
    let sp = align16(totalBytes);
    const allocS = (bytes) => {
      const ptr = sp;
      sp += align16(bytes);
      return ptr;
    };
    scratchOffsets = {
      m8Lo: allocS(4096 * 4),
      m8Hi: allocS(4096 * 4),
      t8or0: allocS(512 * 4),
      t8or1: allocS(512 * 4),
      seen: allocS(131072 * 4),
      visOut: allocS(2048 * 4),
      visPackedOut: allocS(2048 * 4),
      visMeta: allocS(16 * 4),
      activeMask: allocS(32 * 4),
      gridPairs: allocS(WASM_GRID_PAIR_CAP * 2 * 4),
      fbIndices: allocS(500 * 400),
      atlasPixels: allocS(4 * 32 * 64 * 64),
      atlasRowMasks: allocS(4 * 32 * 64 * 8 + 2 * 32 * 64 * 4),
      tileCov: allocS(TILE32_CELLS * 16 * 2),
      tileUncov: allocS(TILE32_CELLS * 2),
      tileActive: allocS(TILE32_CELLS),
      slabCov: allocS(TILE32_CELLS * 32),
      slabBest: allocS(TILE32_CELLS * 256 * 4),
      candCells: allocS(TILE32_CELLS * 4),
      queryMask: allocS(TILE32_MASK_WORDS * 4),
      hitsOut: allocS(hitsCap * 4),
      slabHotHead: allocS(TILE32_SLABS * 4),
      slabHotNext: allocS(TILE32_HOT_CAP * 4),
      tileSeen: allocS(512 * 8),
      unionCells: allocS(TILE32_CELLS * 4),
      unionFlag: allocS(TILE32_CELLS),
      unionRowMask: allocS(TILE32_CELLS * 4),
      unionColMask: allocS(TILE32_CELLS * 4),
      unionBox: allocS(TILE32_CELLS * 8),
      activeTiles: allocS(TILE32_CELLS * 2),
      tileBox: allocS(TILE32_CELLS * 4),
      cellDenseSlabs: allocS(TILE32_CELLS),
      tileIdleSlabs: allocS(TILE32_CELLS),
      rasterMeta: allocS(320),
      queryMeta: allocS(128),
    };
    totalBytes = sp;
  }
  const allocEpochSection = (baseBytes) => {
    let ep = align16(baseBytes);
    const allocE = (bytes) => {
      const ptr = ep;
      ep += align16(bytes);
      return ptr;
    };
    const e = {
      bucketRockIdx: allocE(cap * 4),
      // Keep 16B bucketProxy for f64 waves (< 1M); dense f32 waves gather directly in 4-wide SIMD at ~24.1 B/rock.
      bucketProxy: isDenseF32 ? 0 : allocE(cap * 16),
      hotBits: allocE(Math.ceil(cap / 32) * 4),
      slabCount: allocE(TILE32_SLAB_CELLS * 4),
      slabStart: allocE((TILE32_SLAB_CELLS + 1) * 4),
      nonEmptyMask: allocE(TILE32_MASK_WORDS * 4),
      cellSlabMask: allocE(TILE32_CELLS * 4),
      hotListOut: allocE(TILE32_HOT_CAP * 4),
      hotInEpoch: allocE(TILE32_HOT_CAP * 4),
      cellBounds: allocE(TILE32_CELLS * 9 * 4),
      epochMeta: allocE(128),
    };
    return { offsets: e, endBytes: ep };
  };
  let backTotalBytes = totalBytes;
  if (cap >= 4096) {
    const front = allocEpochSection(totalBytes);
    epochOffsets = front.offsets;
    totalBytes = front.endBytes;
    backTotalBytes = totalBytes;
    if (includeBackBuffer && cap >= DOUBLE_BUFFER_EPOCH_THRESHOLD) {
      const back = allocEpochSection(totalBytes);
      if (back.endBytes <= WASM32_MAX_BYTES) {
        epochBackOffsets = back.offsets;
        backTotalBytes = back.endBytes;
      }
    }
  }
  return { offsets, scratchOffsets, epochOffsets, epochBackOffsets, isDenseF32, totalBytes, backTotalBytes };
}

export function estimateRockPoolBytes(cap) {
  return computeRockPoolLayout(cap).totalBytes;
}

let cachedMaxDenseCap = 0;
export function getMaxDenseRockCap() {
  if (cachedMaxDenseCap > 0) return cachedMaxDenseCap;
  let lo = DENSE_F32_THRESHOLD;
  let hi = 200_000_000;
  while (lo < hi) {
    const mid = Math.floor((lo + hi + 1) / 2);
    if (estimateRockPoolBytes(mid) <= WASM32_MAX_BYTES) lo = mid;
    else hi = mid - 1;
  }
  cachedMaxDenseCap = lo;
  return cachedMaxDenseCap;
}

// Allocate 16-byte-aligned SoA buffers inside a dedicated WebAssembly.Memory for zero-copy
// SIMD stepping and (for cap >= 1024) WASM scratch buffers for grid collision + occlusion scans.
export function allocRockPoolMemory(cap) {
  if (!isWasmSimdEnabled()) return null;
  const mod = getCompiledRockModule();
  if (!mod) return null;

  let layout = computeRockPoolLayout(cap, true);
  const maxCap = getMaxDenseRockCap();
  if (layout.totalBytes > WASM32_MAX_BYTES) {
    const reqMiB = (layout.totalBytes / (1024 * 1024)).toFixed(1);
    const maxMiB = (WASM32_MAX_BYTES / (1024 * 1024)).toFixed(1);
    throw new RangeError(
      `RockPool capacity ${cap.toLocaleString()} requires ${reqMiB} MiB, exceeding wasm32 safe limit (${maxMiB} MiB, max ~${maxCap.toLocaleString()} rocks)`
    );
  }
  const pages = Math.max(1, Math.ceil(layout.totalBytes / 65536));
  const maxPages = layout.epochBackOffsets ? Math.max(pages, Math.ceil(layout.backTotalBytes / 65536)) : 0;

  try {
    const memory = new WebAssembly.Memory(maxPages > pages ? { initial: pages, maximum: maxPages } : { initial: pages });
    const inst = new WebAssembly.Instance(mod, { env: { mem: memory } });
    return { memory, inst, ...layout };
  } catch (err) {
    if (layout.epochBackOffsets !== null) {
      layout = computeRockPoolLayout(cap, false);
      try {
        const memory = new WebAssembly.Memory({ initial: pages });
        const inst = new WebAssembly.Instance(mod, { env: { mem: memory } });
        return { memory, inst, ...layout };
      } catch (err2) {
        err = err2;
      }
    }
    const reqMiB = (layout.totalBytes / (1024 * 1024)).toFixed(1);
    throw new RangeError(
      `WebAssembly.Memory allocation failed for ${cap.toLocaleString()} rocks (${reqMiB} MiB, ${pages} pages): ${err?.message || err}`
    );
  }
}

export function spawnEdgeRocksJs(pool, count, seed, fastRocks, babyRocks) {
  let s = (seed | 0) || -1640531527;
  const isF32 = Boolean(pool.isDenseF32);
  const metaPrefix = (babyRocks ? 0 : 3) << 20;
  const xArr = pool.x;
  const yArr = pool.y;
  const vxArr = pool.vx;
  const vyArr = pool.vy;
  const packed = pool.packed;
  const velScale = fastRocks ? 2.0 : 1.0;

  if (isF32) {
    const dStep = Math.fround(64.0 / 16777216.0);
    const vStep = Math.fround(5.0 / 16777216.0);
    for (let i = 0; i < count; i++) {
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r0 = s;
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r1 = s;
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r2 = s;
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r3 = s;
      const uDepth = (r0 >>> 8) || 1;
      const depth = Math.fround(32.0 - Math.fround(uDepth * dStep));
      let ixB;
      let iyB;
      if ((r0 & 1) === 0) {
        const yInt = ((r1 >>> 16) * 400) >>> 16;
        xArr[i] = depth;
        yArr[i] = yInt;
        ixB = Math.trunc(Math.fround(depth + 128.5));
        iyB = yInt + 128;
      } else {
        const xInt = ((r1 >>> 16) * 500) >>> 16;
        xArr[i] = xInt;
        yArr[i] = depth;
        ixB = xInt + 128;
        iyB = Math.trunc(Math.fround(depth + 128.5));
      }
      vxArr[i] = Math.fround(Math.fround(Math.fround((r2 >>> 8) * vStep) - 2.5) * velScale);
      vyArr[i] = Math.fround(Math.fround(Math.fround((r3 >>> 8) * vStep) - 2.5) * velScale);
      packed[i] = (((r1 >>> 5) & 1) << 28) | ((r1 & 31) << 22) | metaPrefix | (ixB << 10) | iyB;
    }
  } else {
    const dStep = 64.0 / 16777216.0;
    const vStep = 5.0 / 16777216.0;
    for (let i = 0; i < count; i++) {
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r0 = s;
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r1 = s;
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r2 = s;
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5; const r3 = s;
      const uDepth = (r0 >>> 8) || 1;
      const depth = 32.0 - uDepth * dStep;
      let ixB;
      let iyB;
      if ((r0 & 1) === 0) {
        const yInt = ((r1 >>> 16) * 400) >>> 16;
        xArr[i] = depth;
        yArr[i] = yInt;
        ixB = Math.trunc(depth + 128.5);
        iyB = yInt + 128;
      } else {
        const xInt = ((r1 >>> 16) * 500) >>> 16;
        xArr[i] = xInt;
        yArr[i] = depth;
        ixB = xInt + 128;
        iyB = Math.trunc(depth + 128.5);
      }
      vxArr[i] = ((r2 >>> 8) * vStep - 2.5) * velScale;
      vyArr[i] = ((r3 >>> 8) * vStep - 2.5) * velScale;
      packed[i] = (((r1 >>> 5) & 1) << 28) | ((r1 & 31) << 22) | metaPrefix | (ixB << 10) | iyB;
    }
  }
  return count;
}
