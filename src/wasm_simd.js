// Zero-build-step WebAssembly SIMD (v128) hot kernels for CPU fallback mode.
//
// Emits a compact, auditable static WASM module in pure JS (zero external toolchain)
// accelerating `stepRocksSoAFast` using `f64x2` (exact IEEE-754 physics parity) and
// `i32x4` metadata packing, with transparent JS fallback when WASM SIMD is unavailable.

const ROCK_PACK_BIAS = 128;
const VIRTUAL_WIDTH = 500;
const VIRTUAL_HEIGHT = 400;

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
// `stepRocksSimd(xPtr, yPtr, vxPtr, vyPtr, pPtr, len) -> anyDead (0|1)`
function buildRockSimdWasmBytes() {
  // Type 0: (xPtr, yPtr, vxPtr, vyPtr, pPtr, len) -> i32
  // Type 1: (xPtr, yPtr, vxPtr, vyPtr, pPtr, idx) -> i32 (1 if dead, 0 if alive)
  const types = [
    [0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
    [0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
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

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, [types.length, ...types.flat()]),
    ...section(2, [1, ...asciiStr('env'), ...asciiStr('mem'), 0x02, 0x00, 0x01]),
    ...section(3, [2, 0, 1]),
    ...section(7, [1, ...asciiStr('stepRocksSimd'), 0x00, 0]),
    ...section(10, [
      2,
      ...lebU32(simdStepBody.length), ...simdStepBody,
      ...lebU32(scalarStepBody.length), ...scalarStepBody,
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

// Allocate 16-byte-aligned SoA buffers inside a dedicated WebAssembly.Memory for zero-copy
// SIMD stepping. Returns null if WASM SIMD is disabled/unsupported or memory allocation fails.
export function allocRockPoolMemory(cap) {
  if (!isWasmSimdEnabled()) return null;
  const mod = getCompiledRockModule();
  if (!mod) return null;

  const align16 = (n) => (n + 15) & ~15;
  const f64BytesLen = align16(cap * 8);
  const pBytesLen = align16(cap * 4);
  const offsets = {
    x: 0,
    y: f64BytesLen,
    vx: f64BytesLen * 2,
    vy: f64BytesLen * 3,
    packed: f64BytesLen * 4,
  };
  const totalBytes = offsets.packed + pBytesLen;
  const pages = Math.max(1, (totalBytes + 65535) >>> 16);

  try {
    const memory = new WebAssembly.Memory({ initial: pages });
    const inst = new WebAssembly.Instance(mod, { env: { mem: memory } });
    return { memory, inst, offsets };
  } catch {
    return null;
  }
}
