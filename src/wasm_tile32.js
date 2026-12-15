// Tile-32 / Slab-32 WebAssembly SIMD kernels for CPU fallback mode:
// - `buildEpochTile32Wasm`: 32-slab x 800-cell (16x16) CSR epoch bucket builder
// - `queryEpochFirstHitWasm` / `queryEpochAllHitsWasm`: exact lowest-idx / all-hits epoch queries
// - `rasterizeRocksTile32Wasm`: 2-phase (SIMD backward slab sweep + per-tile 16x16 pinhole gather)
//   direct-to-framebuffer occluded rock rasterizer (both epoch and non-epoch).

export const TILE32_COLS = 32;
export const TILE32_ROWS = 25;
export const TILE32_CELLS = 800;
export const TILE32_SLABS = 32;
export const TILE32_SLAB_CELLS = TILE32_SLABS * TILE32_CELLS; // 25600
export const TILE32_MASK_WORDS = 25; // 1 u32 (32 cols) per grid row
export const TILE32_HITS_CAP = 524288;
export const TILE32_HOT_CAP = 16384;

const ROCK_PACK_BIAS = 128;
const VIRTUAL_WIDTH = 500;
const VIRTUAL_HEIGHT = 400;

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

function slebI64(n) {
  const out = [];
  let v = BigInt(n);
  for (;;) {
    const b = Number(v & 0x7fn);
    v >>= 7n;
    if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
  return out;
}

function f64Bytes(val) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, val, true);
  return [...new Uint8Array(buf)];
}

function f32Bytes(val) {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, val, true);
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

const lg = (idx) => [0x20, idx];
const ls = (idx) => [0x21, idx];
const lt = (idx) => [0x22, idx];
const ic = (val) => [0x41, ...slebI32(val)];
const lc64 = (val) => [0x42, ...slebI64(val)];
const fc = (val) => [0x44, ...f64Bytes(val)];
const fc32 = (val) => [0x43, ...f32Bytes(val)];
const vc64 = (a, b) => [0xfd, 0x0c, ...f64Bytes(a), ...f64Bytes(b)];
const vc32 = (a, b, c, d) => [0xfd, 0x0c, ...i32x4Bytes(a, b, c, d)];
const vc32f = (v) => [0xfd, 0x0c, ...f32Bytes(v), ...f32Bytes(v), ...f32Bytes(v), ...f32Bytes(v)];

function emitGatherF32x4(basePtrLoc, o0Loc, o1Loc, o2Loc, o3Loc) {
  return [
    ...lg(basePtrLoc), ...lg(o3Loc), 0x6a,
    ...lg(basePtrLoc), ...lg(o2Loc), 0x6a,
    ...lg(basePtrLoc), ...lg(o1Loc), 0x6a,
    ...lg(basePtrLoc), ...lg(o0Loc), 0x6a, 0xfd, 0x5c, 0x02, 0x00,
    0xfd, 0x56, 0x02, 0x00, 0x01,
    0xfd, 0x56, 0x02, 0x00, 0x02,
    0xfd, 0x56, 0x02, 0x00, 0x03,
  ];
}

function emitWrapF32x4X(xVecLoc, v500Loc, vNeg05Loc, v4995Loc, vHalfLoc) {
  return [
    ...lg(xVecLoc), ...lg(v500Loc), 0xfd, 0xe4, 0x01, ...lg(xVecLoc), ...lg(xVecLoc), ...lg(vNeg05Loc), 0xfd, 0x43, 0xfd, 0x52, ...ls(xVecLoc),
    ...lg(xVecLoc), ...lg(v500Loc), 0xfd, 0xe5, 0x01, ...lg(xVecLoc), ...lg(xVecLoc), ...lg(v4995Loc), 0xfd, 0x46, 0xfd, 0x52, ...lt(xVecLoc),
    ...lg(vNeg05Loc), 0xfd, 0x43, ...lg(xVecLoc), ...lg(v4995Loc), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
    0x04, 0x40,
      ...lg(xVecLoc), ...lg(xVecLoc), ...lg(vHalfLoc), 0xfd, 0xe4, 0x01, ...lg(v500Loc), 0xfd, 0xe7, 0x01, 0xfd, 0x68,
      ...lg(v500Loc), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(xVecLoc),
    0x0b,
  ];
}

function emitWrapF32x4Y(yVecLoc, szVecLoc, tmpLoc, v400Loc, vNeg05Loc, v3995Loc, vHalfLoc) {
  return [
    ...lg(yVecLoc), ...lg(szVecLoc), 0xfd, 0xe5, 0x01, ...ls(tmpLoc),
    ...lg(yVecLoc), ...lg(v400Loc), 0xfd, 0xe4, 0x01, ...lg(yVecLoc), ...lg(tmpLoc), ...lg(vNeg05Loc), 0xfd, 0x43, 0xfd, 0x52, ...ls(yVecLoc),
    ...lg(yVecLoc), ...lg(v400Loc), 0xfd, 0xe5, 0x01, ...lg(yVecLoc), ...lg(tmpLoc), ...lg(v3995Loc), 0xfd, 0x46, 0xfd, 0x52, ...ls(yVecLoc),
    ...lg(yVecLoc), ...lg(szVecLoc), 0xfd, 0xe5, 0x01, ...lt(tmpLoc), ...lg(vNeg05Loc), 0xfd, 0x43,
    ...lg(tmpLoc), ...lg(v3995Loc), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
    0x04, 0x40,
      ...lg(yVecLoc), ...lg(tmpLoc), ...lg(vHalfLoc), 0xfd, 0xe4, 0x01, ...lg(v400Loc), 0xfd, 0xe7, 0x01, 0xfd, 0x68,
      ...lg(v400Loc), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(yVecLoc),
    0x0b,
  ];
}

// Helper 0 (fnBase + 0): blitSpriteTiles(ix, iy, sc, f0, fbPtr, pixPtr, maskPtr, tcPtr, tuPtr, taPtr, metaPtr) -> i32 (0=dedup/offscreen, 1=new)
// Params 0..10 (all i32). metaPtr+0x78=uncovTotal, metaPtr+0x7c=activeTileCount, metaPtr+0x4c=seenPtr, metaPtr+0x60=seenGen.
function buildBlitSpriteTilesBody() {
  // Locals 11..35 (25 i32), 36..40 (5 i64), 41..48 (8 v128)
  return [
    3,
    25, 0x7f,
    5, 0x7e,
    8, 0x7b,
    // 11=sz, 12=top, 13=x0, 14=y0, 15=x1, 16=y1, 17=tx0, 18=tx1, 19=ty0, 20=ty1
    // 21=ty, 22=tx, 23=t, 24=tileX0, 25=tileY0, 26=ry, 27=ryEnd, 28=covRow/dRow, 29=diff, 30=tileWritten
    // 31=shift, 32=rm32Base, 33=sRow, 34=nz16, 35=tmp/bx
    // 36=rm64(i64), 37..40=d0..d3(i64), 41..48=m0..m3,diffLo,diffHi,vMask16,vZero(v128)
    // sz = (0x40302018 >>> (sc << 3)) & 255
    ...ic(0x40302018), ...lg(2), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(11),
    // top = iy - sz + 1
    ...lg(1), ...lg(11), 0x6b, ...ic(1), 0x6a, ...ls(12),
    // if (ix >= 500 || iy < 0 || ix + sz <= 0 || top >= 400) return 0
    ...lg(0), ...ic(500), 0x4e,
    ...lg(1), ...ic(0), 0x48, 0x72,
    ...lg(0), ...lg(11), 0x6a, ...ic(0), 0x4c, 0x72,
    ...lg(12), ...ic(400), 0x4e, 0x72,
    0x04, 0x40, ...ic(0), 0x0f, 0x0b,
    // Check global seen table if seenPtr != 0 and ix,iy in [-64, 960)
    ...lg(0), ...ic(64), 0x6a, ...lt(13),
    ...lg(1), ...ic(64), 0x6a, ...lt(14),
    0x72, ...ic(-1024), 0x71, 0x45,
    ...lg(10), 0x28, 0x02, 0x4c, ...lt(17), ...ic(0), 0x47, 0x71,
    0x04, 0x40,
      ...lg(2), ...ic(25), 0x74,
      ...lg(3), ...ic(20), 0x74, 0x72,
      ...lg(13), ...ic(10), 0x74, 0x72,
      ...lg(14), 0x72, ...ls(15),
      ...lg(10), 0x28, 0x02, 0x60, ...ic(27), 0x74, ...lg(15), 0x72, ...ls(16),
      ...lg(17), ...lg(15), ...ic(2654435761 | 0), 0x6c, ...ic(15), 0x76, ...ic(2), 0x74, 0x6a, ...lt(17),
      0x28, 0x02, 0x00, ...lg(16), 0x46,
      0x04, 0x40, ...ic(0), 0x0f, 0x0b,
      ...lg(17), ...lg(16), 0x36, 0x02, 0x00,
    0x0b,
    // x0 = max(0, ix), y0 = max(0, top), x1 = min(500, ix+sz), y1 = min(400, iy+1)
    ...lg(0), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(0), 0x0b, ...ls(13),
    ...lg(12), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(12), 0x0b, ...ls(14),
    ...lg(0), ...lg(11), 0x6a, ...lt(15), ...ic(500), 0x4a, 0x04, 0x40, ...ic(500), ...ls(15), 0x0b,
    ...lg(1), ...ic(1), 0x6a, ...lt(16), ...ic(400), 0x4a, 0x04, 0x40, ...ic(400), ...ls(16), 0x0b,
    // tx0 = x0 >> 4, tx1 = (x1 - 1) >> 4, ty0 = y0 >> 4, ty1 = (y1 - 1) >> 4
    ...lg(13), ...ic(4), 0x75, ...ls(17),
    ...lg(15), ...ic(1), 0x6b, ...ic(4), 0x75, ...ls(18),
    ...lg(14), ...ic(4), 0x75, ...ls(19),
    ...lg(16), ...ic(1), 0x6b, ...ic(4), 0x75, ...ls(20),
    // spriteId = (sc << 5) | f0 -> param 2; rm32Base -> local 32; pxBase -> param 5; rmBase -> param 6
    ...lg(2), ...ic(5), 0x74, ...lg(3), 0x72, ...ls(2),
    ...lg(6), ...ic(65536), 0x6a, ...lg(2), ...ic(8), 0x74, 0x6a, ...ls(32),
    ...lg(5), ...lg(2), ...ic(12), 0x74, 0x6a, ...ls(5),
    ...lg(6), ...lg(2), ...ic(9), 0x74, 0x6a, ...ls(6),
    ...lg(11), ...ic(32), 0x4c,
    0x04, 0x40,
      ...vc32(0xffff, 0xffff, 0xffff, 0xffff), ...ls(47),
      ...vc32(0, 0, 0, 0), ...ls(48),
    0x0b,
    // for (ty = ty0; ty <= ty1; ty++)
    ...lg(19), ...ls(21),
    0x02, 0x40,
    0x03, 0x40,
      ...lg(21), ...lg(20), 0x4a, 0x0d, 1,
      ...lg(21), ...ic(4), 0x74, ...ls(25), // tileY0
      // ryStart = max(y0, tileY0) - tileY0 (param 3), ryEnd = min(y1, tileY0 + 16) - tileY0 (local 27)
      ...lg(14), ...lg(25), 0x4a, 0x04, 0x7f, ...lg(14), 0x05, ...lg(25), 0x0b, ...lg(25), 0x6b, ...ls(3),
      ...lg(16), ...lg(25), ...ic(16), 0x6a, ...lt(27), 0x48, 0x04, 0x7f, ...lg(16), 0x05, ...lg(27), 0x0b, ...lg(25), 0x6b, ...ls(27),
      // for (tx = tx0; tx <= tx1; tx++)
      ...lg(17), ...ls(22),
      0x02, 0x40,
      0x03, 0x40,
        ...lg(22), ...lg(18), 0x4a, 0x0d, 1,
        ...lg(21), ...ic(5), 0x74, ...lg(22), 0x6a, ...ls(23), // t = (ty << 5) + tx
        // if (tuPtr[t] !== 0)
        ...lg(8), ...lg(23), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00,
        0x04, 0x40,
          ...lg(22), ...ic(4), 0x74, ...ls(24), // tileX0
          ...ic(0), ...ls(30), // tileWritten = 0
          ...lg(24), ...lg(0), 0x6b, ...ls(31), // shift = tileX0 - ix
          // If sz <= 32, use v128 16x16 SIMD tile blitter; else scalar ryStart..ryEnd
          ...lg(11), ...ic(32), 0x4c,
          0x04, 0x40,
            // base32 = rm32Base + ((tileY0 - top + 16) << 2)
            ...lg(32), ...lg(25), ...lg(12), 0x6b, ...ic(16), 0x6a, ...ic(2), 0x74, 0x6a, ...ls(35),
            ...lg(35), 0xfd, 0x00, 0x02, 0, ...ls(41),
            ...lg(35), 0xfd, 0x00, 0x02, 16, ...ls(42),
            ...lg(35), 0xfd, 0x00, 0x02, 32, ...ls(43),
            ...lg(35), 0xfd, 0x00, 0x02, 48, ...ls(44),
            ...lg(31), ...ic(0), 0x4e,
            0x04, 0x40,
              ...lg(41), ...lg(31), 0xfd, 0xad, 0x01, ...ls(41),
              ...lg(42), ...lg(31), 0xfd, 0xad, 0x01, ...ls(42),
              ...lg(43), ...lg(31), 0xfd, 0xad, 0x01, ...ls(43),
              ...lg(44), ...lg(31), 0xfd, 0xad, 0x01, ...ls(44),
            0x05,
              ...ic(0), ...lg(31), 0x6b, ...ls(35),
              ...lg(41), ...lg(35), 0xfd, 0xab, 0x01, ...ls(41),
              ...lg(42), ...lg(35), 0xfd, 0xab, 0x01, ...ls(42),
              ...lg(43), ...lg(35), 0xfd, 0xab, 0x01, ...ls(43),
              ...lg(44), ...lg(35), 0xfd, 0xab, 0x01, ...ls(44),
            0x0b,
            // rmLo = narrow(m0 & vMask16, m1 & vMask16) -> 41; rmHi = narrow(m2 & vMask16, m3 & vMask16) -> 42
            ...lg(41), ...lg(47), 0xfd, 0x4e, ...lg(42), ...lg(47), 0xfd, 0x4e, 0xfd, 0x86, 0x01, ...ls(41),
            ...lg(43), ...lg(47), 0xfd, 0x4e, ...lg(44), ...lg(47), 0xfd, 0x4e, 0xfd, 0x86, 0x01, ...ls(42),
            // tcAddr = tcPtr + (t << 5) -> 35; tcLo -> 43; tcHi -> 44
            ...lg(7), ...lg(23), ...ic(5), 0x74, 0x6a, ...ls(35),
            ...lg(35), 0xfd, 0x00, 0x02, 0, ...ls(43),
            ...lg(35), 0xfd, 0x00, 0x02, 16, ...ls(44),
            // diffLo = rmLo & ~tcLo -> 45; diffHi = rmHi & ~tcHi -> 46
            ...lg(41), ...lg(43), 0xfd, 0x4f, ...ls(45),
            ...lg(42), ...lg(44), 0xfd, 0x4f, ...ls(46),
            // nz16 = bitmask(diffLo != 0) | (bitmask(diffHi != 0) << 8) -> 34
            ...lg(45), ...lg(48), 0xfd, 0x2e, 0xfd, 0x84, 0x01,
            ...lg(46), ...lg(48), 0xfd, 0x2e, 0xfd, 0x84, 0x01, ...ic(8), 0x74, 0x72, ...lt(34),
            0x04, 0x40,
              ...lg(35), ...lg(43), ...lg(45), 0xfd, 0x50, 0xfd, 0x0b, 0x02, 0,
              ...lg(35), ...lg(44), ...lg(46), 0xfd, 0x50, 0xfd, 0x0b, 0x02, 16,
              ...lg(45), 0xfd, 0x1d, 0, ...ls(37),
              ...lg(45), 0xfd, 0x1d, 1, ...ls(38),
              ...lg(46), 0xfd, 0x1d, 0, ...ls(39),
              ...lg(46), 0xfd, 0x1d, 1, ...ls(40),
              0x03, 0x40,
                ...lg(34), 0x68, ...ls(26), // ry = ctz(nz16)
                ...lg(34), ...lg(34), ...ic(1), 0x6b, 0x71, ...ls(34),
                ...lg(26), ...ic(8), 0x48,
                0x04, 0x7e,
                  ...lg(26), ...ic(4), 0x48, 0x04, 0x7e, ...lg(37), 0x05, ...lg(38), 0x0b,
                0x05,
                  ...lg(26), ...ic(12), 0x48, 0x04, 0x7e, ...lg(39), 0x05, ...lg(40), 0x0b,
                0x0b,
                ...lg(26), ...ic(3), 0x71, ...ic(4), 0x74, 0xad, 0x88, 0xa7, ...ic(0xffff), 0x71, ...ls(29),
                ...lg(4), ...lg(25), ...lg(26), 0x6a, ...ic(500), 0x6c, 0x6a, ...lg(24), 0x6a, ...ls(28),
                ...lg(5), ...lg(25), ...lg(26), 0x6a, ...lg(12), 0x6b, ...ic(6), 0x74, 0x6a, ...lg(31), 0x6a, ...ls(33),
                0x03, 0x40,
                  ...lg(28), ...lg(29), 0x68, ...lt(35), 0x6a,
                  ...lg(33), ...lg(35), 0x6a, 0x2d, 0x00, 0x00,
                  0x3a, 0x00, 0x00,
                  ...lg(30), ...ic(1), 0x6a, ...ls(30),
                  ...lg(29), ...ic(1), ...lg(35), 0x74, 0x73, ...lt(29),
                  0x0d, 0,
                0x0b,
                ...lg(34), 0x0d, 0,
              0x0b,
            0x0b,
          0x05,
          // Scalar fallback for sz > 32 (48x48 and 64x64)
          // for (ry = ryStart; ry < ryEnd; ry++)
          ...lg(3), ...ls(26),
          0x02, 0x40,
          0x03, 0x40,
            ...lg(26), ...lg(27), 0x4e, 0x0d, 1,
            // covRow = tcPtr[(t << 5) + (ry << 1)]
            ...lg(7), ...lg(23), ...ic(5), 0x74, 0x6a, ...lg(26), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...lt(28),
            ...ic(0xffff), 0x47,
            0x04, 0x40,
              // sy = tileY0 + ry - top -> rm64 = maskPtr + (sy << 3)
              ...lg(25), ...lg(26), 0x6a, ...lg(12), 0x6b, ...ls(29),
              ...lg(6), ...lg(29), ...ic(3), 0x74, 0x6a, 0x29, 0x03, 0x00, ...ls(36),
              // rm16 = shift >= 0 ? i32(rm64 >> shift) : i32(rm64 << -shift)
              ...lg(31), ...ic(0), 0x4e,
              0x04, 0x7f,
                ...lg(36), ...lg(31), 0xad, 0x88, 0xa7,
              0x05,
                ...lg(36), ...ic(0), ...lg(31), 0x6b, 0xad, 0x86, 0xa7,
              0x0b,
              ...ic(0xffff), 0x71,
              ...lg(28), ...ic(0xffff), 0x73, 0x71, ...lt(29),
              0x04, 0x40,
                ...lg(7), ...lg(23), ...ic(5), 0x74, 0x6a, ...lg(26), ...ic(1), 0x74, 0x6a,
                ...lg(28), ...lg(29), 0x72, 0x3b, 0x01, 0x00,
                ...lg(4), ...lg(25), ...lg(26), 0x6a, ...ic(500), 0x6c, 0x6a, ...lg(24), 0x6a, ...ls(28),
                ...lg(5), ...lg(25), ...lg(26), 0x6a, ...lg(12), 0x6b, ...ic(6), 0x74, 0x6a, ...lg(31), 0x6a, ...ls(33),
                // while (diff !== 0)
                0x03, 0x40,
                  ...lg(28), ...lg(29), 0x68, ...lt(35), 0x6a,
                  ...lg(33), ...lg(35), 0x6a, 0x2d, 0x00, 0x00,
                  0x3a, 0x00, 0x00,
                  ...lg(30), ...ic(1), 0x6a, ...ls(30),
                  ...lg(29), ...ic(1), ...lg(35), 0x74, 0x73, ...lt(29),
                  0x0d, 0,
                0x0b,
              0x0b,
            0x0b,
            ...lg(26), ...ic(1), 0x6a, ...ls(26),
            0x0c, 0,
          0x0b,
          0x0b,
          0x0b,
          // if (tileWritten > 0)
          ...lg(30), ...ic(0), 0x4a,
          0x04, 0x40,
            // rem = tuPtr[t] - tileWritten; tuPtr[t] = rem
            ...lg(8), ...lg(23), ...ic(1), 0x74, 0x6a,
            0x2f, 0x01, 0x00, ...lg(30), 0x6b, ...ls(29),
            ...lg(8), ...lg(23), ...ic(1), 0x74, 0x6a, ...lg(29), 0x3b, 0x01, 0x00,
            // statePtr+0x78 -= tileWritten
            ...lg(10), ...lg(10), 0x28, 0x02, 0x78, ...lg(30), 0x6b, 0x36, 0x02, 0x78,
            // if (rem === 0 && taPtr[t] !== 0) { taPtr[t] = 0; statePtr+0x7c--; }
            ...lg(29), 0x45,
            ...lg(9), ...lg(23), 0x6a, 0x2d, 0x00, 0x00, ...ic(0), 0x47, 0x71,
            0x04, 0x40,
              ...lg(9), ...lg(23), 0x6a, ...ic(0), 0x3a, 0x00, 0x00,
              ...lg(10), ...lg(10), 0x28, 0x02, 0x7c, ...ic(1), 0x6b, 0x36, 0x02, 0x7c,
            0x0b,
          0x0b,
        0x0b,
        ...lg(22), ...ic(1), 0x6a, ...ls(22),
        0x0c, 0,
      0x0b,
      0x0b,
      ...lg(21), ...ic(1), 0x6a, ...ls(21),
      0x0c, 0,
    0x0b,
    0x0b,
    ...ic(1),
    0x0b,
  ];
}

// Helper 1 (fnBase + 1): markCircleCells800(maskPtr, nonEmptyPtr, outCellsPtr, qx, qy, margin, clampPad) -> nCand
// Params: 0..2(i32), 3..6(f64).
function buildMarkCircleCells800Body() {
  // Locals 7..18 (12 i32), 19..20 (2 f64)
  // 7=gx0, 8=gx1, 9=gy0, 10=gy1, 11=rowMask, 12=gy, 13=needR, 14=needL, 15=needB, 16=needT, 17=nCand, 18=w
  // 19=cx, 20=cy
  const emitStampClean = (cxExpr, cyExpr, padXLoExpr = lg(5), padXHiExpr = lg(5), padYLoExpr = lg(5), padYHiExpr = lg(5)) => [
    ...cxExpr, ...ls(19),
    ...cyExpr, ...ls(20),
    // gx0 (clamp to 0..31)
    ...lg(19), ...padXLoExpr, 0xa1, 0xfc, 0x02, ...lt(7),
    ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05,
      ...lg(7), ...ic(512), 0x4e, 0x04, 0x7f, ...ic(31), 0x05, ...lg(7), ...ic(4), 0x75, 0x0b,
    0x0b, ...ls(7),
    // gx1 (clamp to -1..31)
    ...lg(19), ...padXHiExpr, 0xa0, 0xfc, 0x02, ...lt(8),
    ...ic(0), 0x48, 0x04, 0x7f, ...ic(-1), 0x05,
      ...lg(8), ...ic(512), 0x4e, 0x04, 0x7f, ...ic(31), 0x05, ...lg(8), ...ic(4), 0x75, 0x0b,
    0x0b, ...ls(8),
    // gy0 (clamp to 0..24)
    ...lg(20), ...padYLoExpr, 0xa1, 0xfc, 0x02, ...lt(9),
    ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05,
      ...lg(9), ...ic(400), 0x4e, 0x04, 0x7f, ...ic(24), 0x05, ...lg(9), ...ic(4), 0x75, 0x0b,
    0x0b, ...ls(9),
    // gy1 (clamp to -1..24)
    ...lg(20), ...padYHiExpr, 0xa0, 0xfc, 0x02, ...lt(10),
    ...ic(0), 0x48, 0x04, 0x7f, ...ic(-1), 0x05,
      ...lg(10), ...ic(400), 0x4e, 0x04, 0x7f, ...ic(24), 0x05, ...lg(10), ...ic(4), 0x75, 0x0b,
    0x0b, ...ls(10),
    ...lg(7), ...lg(8), 0x4c, ...lg(9), ...lg(10), 0x4c, 0x71,
    0x04, 0x40,
      ...ic(-1), ...ic(31), ...lg(8), ...lg(7), 0x6b, 0x6b, 0x76, ...lg(7), 0x74, ...ls(11),
      ...lg(9), ...ls(12),
      0x02, 0x40,
      0x03, 0x40,
        ...lg(12), ...lg(10), 0x4a, 0x0d, 1,
        ...lg(0), ...lg(12), ...ic(2), 0x74, 0x6a, ...lt(18),
        ...lg(18), 0x28, 0x02, 0x00, ...lg(11), 0x72,
        0x36, 0x02, 0x00,
        ...lg(12), ...ic(1), 0x6a, ...ls(12),
        0x0c, 0,
      0x0b,
      0x0b,
    0x0b,
  ];
  const padPlusClamp = [...lg(5), ...lg(6), 0xa0];
  return [
    2,
    12, 0x7f,
    2, 0x7c,
    // Zero maskPtr[0..24] (100 bytes)
    ...ic(0), ...ls(12),
    0x03, 0x40,
      ...lg(0), ...lg(12), ...ic(2), 0x74, 0x6a, ...ic(0), 0x36, 0x02, 0x00,
      ...lg(12), ...ic(1), 0x6a, ...lt(12), ...ic(25), 0x48, 0x0d, 0,
    0x0b,
    // Center stamp
    ...emitStampClean(lg(3), lg(4)),
    // needR, needL, needB, needT
    ...lg(3), ...lg(5), 0xa1, ...lg(6), 0x63, ...ls(13),
    ...lg(3), ...lg(5), 0xa0, ...fc(500.0), ...lg(6), 0xa1, 0x66, ...ls(14),
    ...lg(4), ...lg(5), 0xa1, ...lg(6), 0x63, ...ls(15),
    ...lg(4), ...lg(5), 0xa0, ...fc(400.0), ...lg(6), 0xa1, 0x66, ...ls(16),
    ...lg(13), 0x04, 0x40, ...emitStampClean([...lg(3), ...fc(500.0), 0xa0], lg(4), padPlusClamp, lg(5), lg(5), lg(5)), 0x0b,
    ...lg(14), 0x04, 0x40, ...emitStampClean([...lg(3), ...fc(500.0), 0xa1], lg(4), lg(5), padPlusClamp, lg(5), lg(5)), 0x0b,
    ...lg(15), 0x04, 0x40, ...emitStampClean(lg(3), [...lg(4), ...fc(400.0), 0xa0], lg(5), lg(5), padPlusClamp, lg(5)), 0x0b,
    ...lg(16), 0x04, 0x40, ...emitStampClean(lg(3), [...lg(4), ...fc(400.0), 0xa1], lg(5), lg(5), lg(5), padPlusClamp), 0x0b,
    ...lg(13), ...lg(15), 0x71, 0x04, 0x40, ...emitStampClean([...lg(3), ...fc(500.0), 0xa0], [...lg(4), ...fc(400.0), 0xa0], padPlusClamp, lg(5), padPlusClamp, lg(5)), 0x0b,
    ...lg(13), ...lg(16), 0x71, 0x04, 0x40, ...emitStampClean([...lg(3), ...fc(500.0), 0xa0], [...lg(4), ...fc(400.0), 0xa1], padPlusClamp, lg(5), lg(5), padPlusClamp), 0x0b,
    ...lg(14), ...lg(15), 0x71, 0x04, 0x40, ...emitStampClean([...lg(3), ...fc(500.0), 0xa1], [...lg(4), ...fc(400.0), 0xa0], lg(5), padPlusClamp, padPlusClamp, lg(5)), 0x0b,
    ...lg(14), ...lg(16), 0x71, 0x04, 0x40, ...emitStampClean([...lg(3), ...fc(500.0), 0xa1], [...lg(4), ...fc(400.0), 0xa1], lg(5), padPlusClamp, lg(5), padPlusClamp), 0x0b,
    // Extract candCells
    ...ic(0), ...ls(17),
    ...ic(0), ...ls(12),
    0x03, 0x40,
      ...lg(0), ...lg(12), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
      ...lg(1), ...ic(0), 0x47,
      0x04, 0x7f,
        ...lg(1), ...lg(12), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
      0x05,
        ...ic(-1),
      0x0b,
      0x71, ...lt(18),
      0x04, 0x40,
        0x03, 0x40,
          ...lg(18), 0x68, ...ls(7), // gx
          ...lg(2), ...lg(17), ...ic(2), 0x74, 0x6a, ...lg(12), ...ic(5), 0x74, ...lg(7), 0x6a, 0x36, 0x02, 0x00,
          ...lg(17), ...ic(1), 0x6a, ...ls(17),
          ...lg(18), ...ic(1), ...lg(7), 0x74, 0x73, ...lt(18),
          0x0d, 0,
        0x0b,
      0x0b,
      ...lg(12), ...ic(1), 0x6a, ...lt(12), ...ic(25), 0x48, 0x0d, 0,
    0x0b,
    ...lg(17),
    0x0b,
  ];
}

// Helper 2 (fnBase + 2): circleHit(xPtr, yPtr, vxPtr, vyPtr, p, idx, dt, qx, qy, entR, isDenseF32) -> i32 (0|1)
// Params: 0..6(i32), 7..9(f64), 10(i32).
function buildCircleHitBody() {
  // Locals 11..12 (2 i32), 13..19 (7 f64), 20..23 (4 f32)
  // 11=sc, 12=off, 13=sz, 14=rx, 15=ry, 16=dx, 17=dy, 18=r, 19=top
  // 20=rx32, 21=ry32, 22=fdt32, 23=top32
  return [
    3,
    2, 0x7f,
    7, 0x7c,
    4, 0x7d,
    ...lg(4), ...ic(20), 0x76, ...ic(3), 0x71, ...ls(11),
    ...ic(0x40302018), ...lg(11), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, ...ls(13),
    ...lg(10), ...ic(0), 0x47,
    0x04, 0x40,
      ...lg(5), ...ic(2), 0x74, ...ls(12),
      ...lg(0), ...lg(12), 0x6a, 0x2a, 0x02, 0x00, ...ls(20),
      ...lg(1), ...lg(12), 0x6a, 0x2a, 0x02, 0x00, ...ls(21),
      ...lg(6), ...ic(0), 0x4a,
      0x04, 0x40,
        ...lg(6), 0xb2, ...ls(22),
        ...lg(20), ...lg(2), ...lg(12), 0x6a, 0x2a, 0x02, 0x00, ...lg(22), 0x94, 0x92, ...ls(20),
        ...lg(20), ...fc32(-0.5), 0x5d,
        0x04, 0x40, ...lg(20), ...fc32(500.0), 0x92, ...ls(20),
        0x05, ...lg(20), ...fc32(499.5), 0x60, 0x04, 0x40, ...lg(20), ...fc32(500.0), 0x93, ...ls(20), 0x0b, 0x0b,
        ...lg(20), ...fc32(-0.5), 0x5d, ...lg(20), ...fc32(499.5), 0x60, 0x72,
        0x04, 0x40, ...lg(20), ...lg(20), ...fc32(0.5), 0x92, ...fc32(500.0), 0x95, 0x8e, ...fc32(500.0), 0x94, 0x93, ...ls(20), 0x0b,

        ...lg(13), 0xb6, ...ls(22), // sz32 in 22 (reused after vx)
        ...lg(21), ...lg(3), ...lg(12), 0x6a, 0x2a, 0x02, 0x00, ...lg(6), 0xb2, 0x94, 0x93, ...ls(21),
        ...lg(21), ...lg(22), 0x93, ...lt(23), ...fc32(-0.5), 0x5d,
        0x04, 0x40, ...lg(21), ...fc32(400.0), 0x92, ...ls(21),
        0x05, ...lg(23), ...fc32(399.5), 0x60, 0x04, 0x40, ...lg(21), ...fc32(400.0), 0x93, ...ls(21), 0x0b, 0x0b,
        ...lg(21), ...lg(22), 0x93, ...lt(23), ...fc32(-0.5), 0x5d, ...lg(23), ...fc32(399.5), 0x60, 0x72,
        0x04, 0x40, ...lg(21), ...lg(23), ...fc32(0.5), 0x92, ...fc32(400.0), 0x95, 0x8e, ...fc32(400.0), 0x94, 0x93, ...ls(21), 0x0b,
      0x0b,
      ...lg(20), 0xbb, ...ls(14),
      ...lg(21), 0xbb, ...ls(15),
    0x05,
      ...lg(5), ...ic(3), 0x74, ...ls(12),
      ...lg(0), ...lg(12), 0x6a, 0x2b, 0x03, 0x00, ...ls(14),
      ...lg(1), ...lg(12), 0x6a, 0x2b, 0x03, 0x00, ...ls(15),
      ...lg(6), ...ic(0), 0x4a,
      0x04, 0x40,
        // fdt in 16
        ...lg(6), 0xb7, ...ls(16),
        ...lg(14), ...lg(2), ...lg(12), 0x6a, 0x2b, 0x03, 0x00, ...lg(16), 0xa2, 0xa0, ...ls(14),
        ...lg(14), ...fc(-0.5), 0x63,
        0x04, 0x40,
          ...lg(14), ...fc(500.0), 0xa0, ...ls(14),
        0x05,
          ...lg(14), ...fc(499.5), 0x66,
          0x04, 0x40, ...lg(14), ...fc(500.0), 0xa1, ...ls(14), 0x0b,
        0x0b,
        ...lg(14), ...fc(-0.5), 0x63, ...lg(14), ...fc(499.5), 0x66, 0x72,
        0x04, 0x40,
          ...lg(14), ...lg(14), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(14),
        0x0b,
        ...lg(15), ...lg(3), ...lg(12), 0x6a, 0x2b, 0x03, 0x00, ...lg(16), 0xa2, 0xa1, ...ls(15),
        ...lg(15), ...lg(13), 0xa1, ...lt(19), ...fc(-0.5), 0x63,
        0x04, 0x40,
          ...lg(15), ...fc(400.0), 0xa0, ...ls(15),
        0x05,
          ...lg(19), ...fc(399.5), 0x66,
          0x04, 0x40, ...lg(15), ...fc(400.0), 0xa1, ...ls(15), 0x0b,
        0x0b,
        ...lg(15), ...lg(13), 0xa1, ...lt(19), ...fc(-0.5), 0x63, ...lg(19), ...fc(399.5), 0x66, 0x72,
        0x04, 0x40,
          ...lg(15), ...lg(19), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(15),
        0x0b,
      0x0b,
    0x0b,
    // dx = qx - (rx + sz*0.5), dy = qy - (ry - sz*0.5), r = entR + [11, 14, 21, 28][sc]
    ...lg(7), ...lg(14), ...lg(13), ...fc(0.5), 0xa2, 0xa0, 0xa1, ...ls(16),
    ...lg(8), ...lg(15), ...lg(13), ...fc(0.5), 0xa2, 0xa1, 0xa1, ...ls(17),
    ...lg(9), ...ic(0x1c150e0b), ...lg(11), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, 0xa0, ...ls(18),
    ...lg(16), ...lg(16), 0xa2, ...lg(17), ...lg(17), 0xa2, 0xa0, ...lg(18), ...lg(18), 0xa2, 0x63,
    0x0b,
  ];
}

// Exported 0 (fnBase + 3): buildEpochTile32Wasm(pPtr, xPtr, yPtr, vxPtr, vyPtr, n, hotListCap, metaPtr) -> hotCount
// metaPtr: i32[0..8]=mode, bucketPtr, hotBitsPtr, slabCountPtr, slabStartPtr, hotOutPtr, nonEmptyMaskPtr, overflowFlag, hasHotOut
//          i32[9]=cellBoundsPtr, i32[18]=bpPtr, i32[19]=cellSlabMaskPtr, i32[20]=isDenseF32
//          i32[21]=startIdx, i32[22]=endIdx, i32[23]=buildDt, i32[24]=frontHotBitsPtr, i32[25]=hotCount(in/out), i32[26]=hasHot(in/out)
//          f64[5..8]=maxSpeed(in), obsMaxVx(in/out), obsMaxVy(in/out), maxHalf(in/out)
// mode: 0 = full synchronous build (ignores startIdx/endIdx/buildDt/frontHotBitsPtr)
//       1 = incremental init + Pass 1 [startIdx..endIdx)
//       2 = incremental Pass 1 continuation [startIdx..endIdx)
//       3 = incremental prefix sum + Pass 2 [startIdx..endIdx)
//       4 = incremental Pass 2 continuation [startIdx..endIdx)
function emitPredictPosAtDt(dtLoc, isF32Loc, xLoc, yLoc, vxLoc, vyLoc, halfLoc, f32xLoc, f32yLoc, f32dtLoc, f32hLoc) {
  return [
    ...lg(dtLoc), ...ic(0), 0x4a, // buildDt > 0
    0x04, 0x40,
      ...lg(isF32Loc), ...ic(0), 0x47,
      0x04, 0x40,
        // f32 exact match to stepOneEpochScalarF32
        ...lg(dtLoc), 0xb2, ...ls(f32dtLoc),
        ...lg(halfLoc), 0xb6, ...fc32(2.0), 0x94, ...ls(f32hLoc),
        ...lg(xLoc), 0xb6, ...lg(vxLoc), 0xb6, ...lg(f32dtLoc), 0x94, 0x92, ...ls(f32xLoc),
        ...lg(f32xLoc), ...lg(f32xLoc), ...fc32(0.5), 0x92, ...fc32(500.0), 0x95, 0x8e, ...fc32(500.0), 0x94, 0x93, 0xbb, ...ls(xLoc),
        ...lg(yLoc), 0xb6, ...lg(vyLoc), 0xb6, ...lg(f32dtLoc), 0x94, 0x93, ...ls(f32yLoc),
        ...lg(f32yLoc), ...lg(f32yLoc), ...lg(f32hLoc), 0x93, ...fc32(0.5), 0x92, ...fc32(400.0), 0x95, 0x8e, ...fc32(400.0), 0x94, 0x93, 0xbb, ...ls(yLoc),
      0x05,
        // f64 exact match to stepOneEpochScalar
        ...lg(xLoc), ...lg(vxLoc), ...lg(dtLoc), 0xb7, 0xa2, 0xa0, ...ls(xLoc),
        ...lg(xLoc), ...lg(xLoc), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9c, ...fc(500.0), 0xa2, 0xa1, ...ls(xLoc),
        ...lg(yLoc), ...lg(vyLoc), ...lg(dtLoc), 0xb7, 0xa2, 0xa1, ...ls(yLoc),
        ...lg(yLoc), ...lg(yLoc), ...lg(halfLoc), ...lg(halfLoc), 0xa0, 0xa1, ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9c, ...fc(400.0), 0xa2, 0xa1, ...ls(yLoc),
      0x0b,
    0x0b,
  ];
}

function emitInitSlabFromStart(startIdxLoc, nLoc, slabLoc, slabAccLoc) {
  return [
    ...lg(startIdxLoc), ...ic(0), 0x4c, ...lg(nLoc), ...ic(0), 0x4c, 0x72,
    0x04, 0x40,
      ...ic(0), ...ls(slabLoc), ...ic(0), ...ls(slabAccLoc),
    0x05,
      ...lg(startIdxLoc), 0xad, 0x42, 0x20, 0x7e, ...lg(nLoc), 0xad, 0x80, 0xa7, ...ls(slabLoc),
      ...lg(startIdxLoc), 0xad, 0x42, 0x20, 0x7e, ...lg(nLoc), 0xad, 0x82, 0xa7, ...ls(slabAccLoc),
    0x0b,
  ];
}

function buildEpochTile32Body() {
  // Locals 8..25 (18 i32), 26..35 (10 f64), 36..41 (6 i32), 42..45 (4 f32)
  return [
    4,
    18, 0x7f,
    10, 0x7c,
    6, 0x7f,
    4, 0x7d,
    // 8=i, 9=bpPtr, 10=bucketPtr, 11=hotBitsPtr, 12=slabCountPtr, 13=slabStartPtr, 14=hotOutPtr, 15=nonEmptyPtr
    // 16=p, 17=bitWords/off, 18=slab, 19=slabAcc, 20=gx, 21=gy, 22=cell/dst, 23=scell, 24=hotCount, 25=hasHot
    // 26=maxSpeed, 27=negMaxSpeed, 28=obsMaxVx, 29=obsMaxVy, 30=maxHalf, 31=vx, 32=vy, 33=half, 34=x, 35=y
    // 36=isDenseF32, 37=mode, 38=startIdx, 39=endIdx, 40=buildDt, 41=frontHotBitsPtr
    // 42=f32x, 43=f32y, 44=f32dt, 45=f32h
    ...lg(7), 0x28, 0x02, 0x00, ...ls(37), // mode (metaPtr[0] = 0x00)
    ...lg(7), 0x28, 0x02, 0x48, ...ls(9), // bpPtr (metaPtr[18] = 0x48)
    ...lg(7), 0x28, 0x02, 0x50, ...ls(36), // isDenseF32 (metaPtr[20] = 0x50)
    ...lg(7), 0x28, 0x02, 0x04, ...ls(10),
    ...lg(7), 0x28, 0x02, 0x08, ...ls(11),
    ...lg(7), 0x28, 0x02, 0x0c, ...ls(12),
    ...lg(7), 0x28, 0x02, 0x10, ...ls(13),
    ...lg(7), 0x28, 0x02, 0x14, ...ls(14),
    ...lg(7), 0x28, 0x02, 0x18, ...ls(15),
    ...lg(7), 0x2b, 0x03, 0x28, ...lt(26), 0x9a, ...ls(27),
    ...lg(5), ...ic(31), 0x6a, ...ic(5), 0x76, ...ls(17),
    ...lg(37), ...ic(0), 0x46,
    0x04, 0x40,
      ...ic(0), ...ls(38),
      ...lg(5), ...ls(39),
      ...ic(0), ...ls(40),
      ...ic(0), ...ls(41),
    0x05,
      ...lg(7), 0x28, 0x02, 0x54, ...ls(38), // startIdx (metaPtr[21] = 0x54)
      ...lg(7), 0x28, 0x02, 0x58, ...ls(39), // endIdx (metaPtr[22] = 0x58)
      ...lg(7), 0x28, 0x02, 0x5c, ...ls(40), // buildDt (metaPtr[23] = 0x5c)
      ...lg(7), 0x28, 0x02, 0x60, ...ls(41), // frontHotBitsPtr (metaPtr[24] = 0x60)
      ...ic(0), ...lg(38), ...lg(38), ...ic(0), 0x48, 0x1b, ...ls(38),
      ...lg(5), ...lg(38), ...lg(38), ...lg(5), 0x4a, 0x1b, ...ls(38),
      ...lg(38), ...lg(39), ...lg(39), ...lg(38), 0x48, 0x1b, ...ls(39),
      ...lg(5), ...lg(39), ...lg(39), ...lg(5), 0x4a, 0x1b, ...ls(39),
    0x0b,
    // Mode <= 1: zero & init epoch accumulators
    ...lg(37), ...ic(1), 0x4c,
    0x04, 0x40,
      ...lg(7), ...ic(0), 0x36, 0x02, 0x1c, // overflow = 0
      ...lg(7), ...ic(0), 0x36, 0x02, 0x20, // hasHot = 0
      ...lg(7), ...ic(0), 0x36, 0x02, 0x64, // hotCount = 0
      ...lg(7), ...ic(0), 0x36, 0x02, 0x68, // hasHot = 0
      ...fc(0), ...ls(28), ...fc(0), ...ls(29), ...fc(0), ...ls(30),
      ...ic(0), ...ls(24), ...ic(0), ...ls(25),
      // Zero hotBits, slabCount[0..25599], nonEmptyMask[0..24]
      ...ic(0), ...ls(8),
      0x02, 0x40, 0x03, 0x40,
        ...lg(8), ...lg(17), 0x4e, 0x0d, 1,
        ...lg(11), ...lg(8), ...ic(2), 0x74, 0x6a, ...ic(0), 0x36, 0x02, 0x00,
        ...lg(8), ...ic(1), 0x6a, ...ls(8), 0x0c, 0,
      0x0b, 0x0b,
      ...ic(0), ...ls(8),
      0x03, 0x40,
        ...lg(12), ...lg(8), ...ic(2), 0x74, 0x6a, ...ic(0), 0x36, 0x02, 0x00,
        ...lg(8), ...ic(1), 0x6a, ...lt(8), ...ic(TILE32_SLAB_CELLS), 0x48, 0x0d, 0,
      0x0b,
      ...ic(0), ...ls(8),
      0x03, 0x40,
        ...lg(15), ...lg(8), ...ic(2), 0x74, 0x6a, ...ic(0), 0x36, 0x02, 0x00,
        ...lg(8), ...ic(1), 0x6a, ...lt(8), ...ic(25), 0x48, 0x0d, 0,
      0x0b,
      // Zero cellSlabMask[0..799] if metaPtr[19] (0x4c) != 0
      ...lg(7), 0x28, 0x02, 0x4c, ...lt(20), ...ic(0), 0x47,
      0x04, 0x40,
        ...ic(0), ...ls(8),
        0x03, 0x40,
          ...lg(20), ...lg(8), ...ic(2), 0x74, 0x6a, ...ic(0), 0x36, 0x02, 0x00,
          ...lg(8), ...ic(1), 0x6a, ...lt(8), ...ic(TILE32_CELLS), 0x48, 0x0d, 0,
        0x0b,
      0x0b,
      // Init cellBounds[0..799] (9 x f32 per cell) if metaPtr[9] != 0
      ...lg(7), 0x28, 0x02, 0x24, ...lt(20), ...ic(0), 0x47,
      0x04, 0x40,
        ...ic(0), ...ls(8),
        0x03, 0x40,
          ...lg(20), ...lg(8), ...ic(36), 0x6c, 0x6a, ...lt(21),
          ...fc32(1e9), 0x38, 0x02, 0x00,
          ...lg(21), ...fc32(-1e9), 0x38, 0x02, 0x04,
          ...lg(21), ...fc32(1e9), 0x38, 0x02, 0x08,
          ...lg(21), ...fc32(-1e9), 0x38, 0x02, 0x0c,
          ...lg(21), ...fc32(1e9), 0x38, 0x02, 0x10,
          ...lg(21), ...fc32(-1e9), 0x38, 0x02, 0x14,
          ...lg(21), ...fc32(1e9), 0x38, 0x02, 0x18,
          ...lg(21), ...fc32(-1e9), 0x38, 0x02, 0x1c,
          ...lg(21), ...fc32(0), 0x38, 0x02, 0x20,
          ...lg(8), ...ic(1), 0x6a, ...lt(8), ...ic(TILE32_CELLS), 0x48, 0x0d, 0,
        0x0b,
      0x0b,
    0x05,
      // Mode == 2: restore Pass 1 accumulators
      ...lg(37), ...ic(2), 0x46,
      0x04, 0x40,
        ...lg(7), 0x28, 0x02, 0x64, ...ls(24),
        ...lg(7), 0x28, 0x02, 0x68, ...ls(25),
        ...lg(7), 0x2b, 0x03, 0x30, ...ls(28),
        ...lg(7), 0x2b, 0x03, 0x38, ...ls(29),
        ...lg(7), 0x2b, 0x03, 0x40, ...ls(30),
      0x0b,
    0x0b,
    // Pass 1 (mode <= 2): count & bin [startIdx..endIdx)
    ...lg(37), ...ic(2), 0x4c,
    0x04, 0x40,
      ...lg(38), ...ls(8),
      ...emitInitSlabFromStart(38, 5, 18, 19),
      0x02, 0x40,
      0x03, 0x40,
        ...lg(8), ...lg(39), 0x4e, 0x0d, 1,
        ...lg(0), ...lg(8), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(16),
        ...ic(0), 0x48,
        0x04, 0x40,
          // dead: set hotBit
          ...lg(11), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, ...lt(20),
          ...lg(20), 0x28, 0x02, 0x00, ...ic(1), ...lg(8), ...ic(31), 0x71, 0x74, 0x72,
          0x36, 0x02, 0x00,
        0x05,
          // Check frontHotBitsPtr != 0 && (frontHotBits[i>>>5] & (1<<(i&31))) != 0
          ...lg(41), ...ic(0), 0x47,
          0x04, 0x7f,
            ...lg(41), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
            ...ic(1), ...lg(8), ...ic(31), 0x71, 0x74, 0x71, ...ic(0), 0x47,
          0x05,
            ...ic(0),
          0x0b,
          0x04, 0x40,
            // live hot in front epoch -> keep hot in back epoch & push to hotListOut
            ...ic(1), ...ls(25),
            ...ic(0x2018100c), ...lg(16), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, ...lt(33),
            ...lg(30), 0xa5, ...ls(30),
            ...lg(11), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, ...lt(20),
            ...lg(20), 0x28, 0x02, 0x00, ...ic(1), ...lg(8), ...ic(31), 0x71, 0x74, 0x72,
            0x36, 0x02, 0x00,
            ...lg(24), ...lg(6), 0x48,
            0x04, 0x40,
              ...lg(14), ...lg(24), ...ic(2), 0x74, 0x6a, ...lg(8), 0x36, 0x02, 0x00,
              ...lg(24), ...ic(1), 0x6a, ...ls(24),
            0x05,
              ...lg(7), ...ic(1), 0x36, 0x02, 0x1c,
            0x0b,
          0x05,
            ...lg(36), ...ic(0), 0x47,
            0x04, 0x40,
              ...lg(8), ...ic(2), 0x74, ...ls(17),
              ...lg(3), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(31),
              ...lg(4), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(32),
              ...lg(1), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(34),
              ...lg(2), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(35),
            0x05,
              ...lg(8), ...ic(3), 0x74, ...ls(17),
              ...lg(3), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(31),
              ...lg(4), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(32),
              ...lg(1), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(34),
              ...lg(2), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(35),
            0x0b,
            // if !(vx >= -maxSpeed && vx <= maxSpeed && vy >= -maxSpeed && vy <= maxSpeed && (bpPtr == 0 || (|vx| <= 7.99 && |vy| <= 7.99))) -> hot!
            ...lg(31), ...lg(27), 0x66, ...lg(31), ...lg(26), 0x65, 0x71,
            ...lg(32), ...lg(27), 0x66, ...lg(32), ...lg(26), 0x65, 0x71, 0x71,
            ...lg(9), 0x45,
            ...lg(31), ...fc(-7.99), 0x66, ...lg(31), ...fc(7.99), 0x65, 0x71,
            ...lg(32), ...fc(-7.99), 0x66, ...lg(32), ...fc(7.99), 0x65, 0x71, 0x71,
            0x72, 0x71, 0x45,
            0x04, 0x40,
              ...ic(1), ...ls(25),
              ...lg(11), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, ...lt(20),
              ...lg(20), 0x28, 0x02, 0x00, ...ic(1), ...lg(8), ...ic(31), 0x71, 0x74, 0x72,
              0x36, 0x02, 0x00,
              ...lg(24), ...lg(6), 0x48,
              0x04, 0x40,
                ...lg(14), ...lg(24), ...ic(2), 0x74, 0x6a, ...lg(8), 0x36, 0x02, 0x00,
                ...lg(24), ...ic(1), 0x6a, ...ls(24),
              0x05,
                ...lg(7), ...ic(1), 0x36, 0x02, 0x1c,
              0x0b,
            0x05,
              ...lg(28), ...lg(31), 0x99, 0xa5, ...ls(28),
              ...lg(29), ...lg(32), 0x99, 0xa5, ...ls(29),
              // half = [12, 16, 24, 32][sc]
              ...ic(0x2018100c), ...lg(16), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, ...lt(33),
              ...lg(30), 0xa5, ...ls(30),
              ...emitPredictPosAtDt(40, 36, 34, 35, 31, 32, 33, 42, 43, 44, 45),
              // gx = clamp((trunc_sat(x + half) >> 4), 0, 31); keep cx0=x+half in 34 for cellBounds
              ...lg(34), ...lg(33), 0xa0, ...lt(34), 0xfc, 0x02, ...ic(4), 0x75, ...ls(20),
              ...ic(0), ...lg(20), ...lg(20), ...ic(0), 0x48, 0x1b, ...ls(20),
              ...ic(31), ...lg(20), ...lg(20), ...ic(31), 0x4a, 0x1b, ...ls(20),
              // gy = clamp((trunc_sat(y - half) >> 4), 0, 24); keep cy0=y-half in 35 for cellBounds
              ...lg(35), ...lg(33), 0xa1, ...lt(35), 0xfc, 0x02, ...ic(4), 0x75, ...ls(21),
              ...ic(0), ...lg(21), ...lg(21), ...ic(0), 0x48, 0x1b, ...ls(21),
              ...ic(24), ...lg(21), ...lg(21), ...ic(24), 0x4a, 0x1b, ...ls(21),
              // cell = (gy << 5) + gx; nonEmptyMask[gy] |= (1 << gx)
              ...lg(21), ...ic(5), 0x74, ...lg(20), 0x6a, ...ls(22),
              ...lg(15), ...lg(21), ...ic(2), 0x74, 0x6a, ...lt(23),
              ...lg(23), 0x28, 0x02, 0x00, ...ic(1), ...lg(20), 0x74, 0x72, 0x36, 0x02, 0x00,
              // Update cellBounds[cell * 36]
              ...lg(7), 0x28, 0x02, 0x24, ...lt(23), ...ic(0), 0x47,
              0x04, 0x40,
                ...lg(23), ...lg(22), ...ic(36), 0x6c, 0x6a, ...ls(23),
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x00, ...lg(34), 0xb6, 0x96, 0x38, 0x02, 0x00,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x04, ...lg(34), 0xb6, 0x97, 0x38, 0x02, 0x04,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x08, ...lg(35), 0xb6, 0x96, 0x38, 0x02, 0x08,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x0c, ...lg(35), 0xb6, 0x97, 0x38, 0x02, 0x0c,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x10, ...lg(31), 0xb6, 0x96, 0x38, 0x02, 0x10,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x14, ...lg(31), 0xb6, 0x97, 0x38, 0x02, 0x14,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x18, ...lg(32), 0xb6, 0x96, 0x38, 0x02, 0x18,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x1c, ...lg(32), 0xb6, 0x97, 0x38, 0x02, 0x1c,
                ...lg(23), ...lg(23), 0x2a, 0x02, 0x20, ...ic(0x1c150e0b), ...lg(16), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, 0xb6, 0x97, 0x38, 0x02, 0x20,
              0x0b,
              // scell = slab * 800 + cell; slabCount[scell]++
              ...lg(18), ...ic(TILE32_CELLS), 0x6c, ...lg(22), 0x6a, ...ls(23),
              ...lg(12), ...lg(23), ...ic(2), 0x74, 0x6a, ...lt(20),
              0x28, 0x02, 0x00, ...ls(21),
              ...lg(20), ...lg(21), ...ic(1), 0x6a, 0x36, 0x02, 0x00,
              ...lg(21), 0x45,
              ...lg(7), 0x28, 0x02, 0x4c, ...lt(20), ...ic(0), 0x47, 0x71,
              0x04, 0x40,
                ...lg(20), ...lg(22), ...ic(2), 0x74, 0x6a, ...lt(20),
                ...lg(20), 0x28, 0x02, 0x00, ...ic(1), ...lg(18), 0x74, 0x72,
                0x36, 0x02, 0x00,
              0x0b,
            0x0b,
          0x0b,
        0x0b,
        // slabAcc += 32; while (slabAcc >= n) { slabAcc -= n; slab++; }
        ...lg(19), ...ic(TILE32_SLABS), 0x6a, ...ls(19),
        0x02, 0x40, 0x03, 0x40,
          ...lg(19), ...lg(5), 0x48, 0x0d, 1,
          ...lg(19), ...lg(5), 0x6b, ...ls(19),
          ...lg(18), ...ic(1), 0x6a, ...ls(18),
          0x0c, 0,
        0x0b, 0x0b,
        ...lg(8), ...ic(1), 0x6a, ...ls(8),
        0x0c, 0,
      0x0b, 0x0b,
      // Persist Pass 1 accumulators
      ...lg(7), ...lg(25), 0x36, 0x02, 0x20,
      ...lg(7), ...lg(24), 0x36, 0x02, 0x64,
      ...lg(7), ...lg(25), 0x36, 0x02, 0x68,
      ...lg(7), ...lg(28), 0x39, 0x03, 0x30,
      ...lg(7), ...lg(29), 0x39, 0x03, 0x38,
      ...lg(7), ...lg(30), 0x39, 0x03, 0x40,
      ...lg(37), ...ic(0), 0x47,
      0x04, 0x40,
        ...lg(24), 0x0f,
      0x0b,
    0x0b,
    // Prefix sum (mode == 0 || mode == 3): slabStart[0..25599] & slabCount[k] = acc
    ...lg(37), ...ic(0), 0x46, ...lg(37), ...ic(3), 0x46, 0x72,
    0x04, 0x40,
      ...ic(0), ...ls(8), ...ic(0), ...ls(18),
      0x03, 0x40,
        ...lg(12), ...lg(8), ...ic(2), 0x74, 0x6a, ...lt(20), 0x28, 0x02, 0x00, ...ls(21),
        ...lg(13), ...lg(8), ...ic(2), 0x74, 0x6a, ...lg(18), 0x36, 0x02, 0x00,
        ...lg(20), ...lg(18), 0x36, 0x02, 0x00,
        ...lg(18), ...lg(21), 0x6a, ...ls(18),
        ...lg(8), ...ic(1), 0x6a, ...lt(8), ...ic(TILE32_SLAB_CELLS), 0x48, 0x0d, 0,
      0x0b,
      ...lg(13), ...ic(TILE32_SLAB_CELLS * 4), 0x6a, ...lg(18), 0x36, 0x02, 0x00,
    0x0b,
    // Pass 2 (mode == 0 || mode >= 3): scatter [startIdx..endIdx)
    ...lg(38), ...ls(8),
    ...emitInitSlabFromStart(38, 5, 18, 19),
    0x02, 0x40, 0x03, 0x40,
      ...lg(8), ...lg(39), 0x4e, 0x0d, 1,
      ...lg(11), ...lg(8), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
      ...ic(1), ...lg(8), ...ic(31), 0x71, 0x74, 0x71, 0x45,
      0x04, 0x40,
        ...lg(0), ...lg(8), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(16), // p
        ...ic(0x2018100c), ...lg(16), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, ...ls(33), // half
        ...lg(36), ...ic(0), 0x47,
        0x04, 0x40,
          ...lg(8), ...ic(2), 0x74, ...ls(17),
          ...lg(1), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(34),
          ...lg(2), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(35),
          ...lg(40), ...ic(0), 0x4a,
          0x04, 0x40,
            ...lg(3), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(31),
            ...lg(4), ...lg(17), 0x6a, 0x2a, 0x02, 0x00, 0xbb, ...ls(32),
          0x0b,
        0x05,
          ...lg(8), ...ic(3), 0x74, ...ls(17), // off8
          ...lg(1), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(34), // x
          ...lg(2), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(35), // y
          ...lg(40), ...ic(0), 0x4a,
          0x04, 0x40,
            ...lg(3), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(31),
            ...lg(4), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...ls(32),
          0x0b,
        0x0b,
        ...emitPredictPosAtDt(40, 36, 34, 35, 31, 32, 33, 42, 43, 44, 45),
        // gx = clamp((trunc_sat(x + half) >> 4), 0, 31)
        ...lg(34), ...lg(33), 0xa0, 0xfc, 0x02, ...ic(4), 0x75, ...ls(20),
        ...ic(0), ...lg(20), ...lg(20), ...ic(0), 0x48, 0x1b, ...ls(20),
        ...ic(31), ...lg(20), ...lg(20), ...ic(31), 0x4a, 0x1b, ...ls(20),
        // gy = clamp((trunc_sat(y - half) >> 4), 0, 24)
        ...lg(35), ...lg(33), 0xa1, 0xfc, 0x02, ...ic(4), 0x75, ...ls(21),
        ...ic(0), ...lg(21), ...lg(21), ...ic(0), 0x48, 0x1b, ...ls(21),
        ...ic(24), ...lg(21), ...lg(21), ...ic(24), 0x4a, 0x1b, ...ls(21),
        // scell = slab * 800 + (gy << 5) + gx
        ...lg(18), ...ic(TILE32_CELLS), 0x6c, ...lg(21), ...ic(5), 0x74, 0x6a, ...lg(20), 0x6a, ...ls(23),
        ...lg(12), ...lg(23), ...ic(2), 0x74, 0x6a, ...lt(20), 0x28, 0x02, 0x00, ...ls(21),
        ...lg(20), ...lg(21), ...ic(1), 0x6a, 0x36, 0x02, 0x00,
        ...lg(10), ...lg(21), ...ic(2), 0x74, 0x6a, ...lg(8), 0x36, 0x02, 0x00,
        ...lg(9), ...ic(0), 0x47,
        0x04, 0x40,
          // dst = bpPtr + (pos << 4)
          ...lg(9), ...lg(21), ...ic(4), 0x74, 0x6a, ...ls(22),
          // bp[0] = f32(x), bp[4] = f32(y)
          ...lg(22), ...lg(34), 0xb6, 0x38, 0x02, 0x00,
          ...lg(22), ...lg(35), 0xb6, 0x38, 0x02, 0x04,
          // bp[8] = (trunc_sat(vx * 4096) & 0xffff) | (trunc_sat(vy * 4096) << 16)
          ...lg(22),
          ...lg(3), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...fc(4096.0), 0xa2, 0xfc, 0x02, ...ic(0xffff), 0x71,
          ...lg(4), ...lg(17), 0x6a, 0x2b, 0x03, 0x00, ...fc(4096.0), 0xa2, 0xfc, 0x02, ...ic(16), 0x74, 0x72,
          0x36, 0x02, 0x08,
          // bp[12] = i | (((p >>> 20) & 3) << 25)
          ...lg(22),
          ...lg(8), ...lg(16), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(25), 0x74, 0x72,
          0x36, 0x02, 0x0c,
        0x0b,
      0x0b,
      // slabAcc += 32; while (slabAcc >= n) { slabAcc -= n; slab++; }
      ...lg(19), ...ic(TILE32_SLABS), 0x6a, ...ls(19),
      0x02, 0x40, 0x03, 0x40,
        ...lg(19), ...lg(5), 0x48, 0x0d, 1,
        ...lg(19), ...lg(5), 0x6b, ...ls(19),
        ...lg(18), ...ic(1), 0x6a, ...ls(18),
        0x0c, 0,
      0x0b, 0x0b,
      ...lg(8), ...ic(1), 0x6a, ...ls(8),
      0x0c, 0,
    0x0b, 0x0b,
    ...lg(7), 0x28, 0x02, 0x64,
    0x0b,
  ];
}

// Shared 4-wide f32x4 SIMD proxy sweep helpers for queryEpochFirstHitWasm & queryEpochAllHitsWasm
function emitSimdQueryInit(vBase, fdt32Loc, qx32Loc, qy32Loc, entR32Loc) {
  return [
    ...lg(fdt32Loc), 0xfd, 0x13, ...ls(vBase + 0),     // vFdt
    ...fc32(500.0), 0xfd, 0x13, ...ls(vBase + 1),     // v500
    ...fc32(400.0), 0xfd, 0x13, ...ls(vBase + 2),     // v400
    ...fc32(-0.5), 0xfd, 0x13, ...ls(vBase + 3),      // vNeg05
    ...fc32(499.5), 0xfd, 0x13, ...ls(vBase + 4),     // v4995
    ...fc32(399.5), 0xfd, 0x13, ...ls(vBase + 5),     // v3995
    ...fc32(0.5), 0xfd, 0x13, ...ls(vBase + 6),       // vHalf
    ...fc32(250.0), 0xfd, 0x13, ...ls(vBase + 7),     // v250
    ...fc32(200.0), 0xfd, 0x13, ...ls(vBase + 8),     // v200
    ...lg(qx32Loc), 0xfd, 0x13, ...ls(vBase + 9),     // vQx
    ...lg(qy32Loc), 0xfd, 0x13, ...ls(vBase + 10),    // vQy
    ...lg(entR32Loc), ...fc32(1.5), 0x92, 0xfd, 0x13, ...ls(vBase + 11), // vEntR15
  ];
}

function emitProxySweep4x({
  vBase, iBase, bpLoc, bpBoundLoc, dtLoc, bestIdxLoc, foundLoc,
  isOutermost, isFirstHit, onHitBody,
}) {
  const shufI32 = (i0, i1, i2, i3) => [
    0xfd, 0x0d,
    i0 * 4, i0 * 4 + 1, i0 * 4 + 2, i0 * 4 + 3,
    i1 * 4, i1 * 4 + 1, i1 * 4 + 2, i1 * 4 + 3,
    i2 * 4, i2 * 4 + 1, i2 * 4 + 2, i2 * 4 + 3,
    i3 * 4, i3 * 4 + 1, i3 * 4 + 2, i3 * 4 + 3,
  ];
  const t0 = vBase + 12, t1 = vBase + 13, t2 = vBase + 14, t3 = vBase + 15, t4 = vBase + 16, t5 = vBase + 17;
  const bpBase = iBase + 0, hitMask4 = iBase + 1, bpCur = iBase + 2, laneK = iBase + 3;
  return [
    0x02, 0x40, 0x03, 0x40,
      ...(isOutermost
        ? [...lg(bpLoc), ...ic(48), 0x6b, ...lt(bpBase), ...lg(bpBoundLoc), 0x48, 0x0d, 1]
        : [...lg(bpLoc), ...ic(64), 0x6a, ...lg(bpBoundLoc), 0x4a, 0x0d, 1, ...lg(bpLoc), ...ls(bpBase)]),
      // Load 4 x 16B [w0, w1, w2, w3] and 4x4 transpose -> t0=w0_4, t1=w1_4, t2=w2_4, t3=w3_4
      ...lg(bpBase), 0xfd, 0x00, 0x02, 0, ...ls(t0),
      ...lg(bpBase), 0xfd, 0x00, 0x02, 16, ...ls(t1),
      ...lg(bpBase), 0xfd, 0x00, 0x02, 32, ...ls(t2),
      ...lg(bpBase), 0xfd, 0x00, 0x02, 48, ...ls(t3),
      ...lg(t0), ...lg(t1), ...shufI32(0, 1, 4, 5), ...ls(t4),
      ...lg(t0), ...lg(t1), ...shufI32(2, 3, 6, 7), ...ls(t0),
      ...lg(t2), ...lg(t3), ...shufI32(0, 1, 4, 5), ...ls(t1),
      ...lg(t2), ...lg(t3), ...shufI32(2, 3, 6, 7), ...ls(t2),
      ...lg(t4), ...lg(t1), ...shufI32(0, 2, 4, 6), ...ls(t5), // w0_4
      ...lg(t4), ...lg(t1), ...shufI32(1, 3, 5, 7), ...ls(t1), // w1_4
      ...lg(t0), ...lg(t2), ...shufI32(0, 2, 4, 6), ...ls(t4), // w2_4
      ...lg(t0), ...lg(t2), ...shufI32(1, 3, 5, 7), ...ls(t3), // w3_4
      ...lg(t5), ...ls(t0),
      ...lg(t4), ...ls(t2),
      // Early bestIdx bound check across 4 sorted rocks
      ...(isFirstHit
        ? (isOutermost
            ? [
                ...lg(t3), 0xfd, 0x1b, 3, ...ic(0x01ffffff), 0x71, ...lg(bestIdxLoc), 0x4c,
                0x04, 0x40, ...lg(bpBoundLoc), ...ic(16), 0x6b, ...ls(bpLoc), 0x0c, 2, 0x0b,
              ]
            : [
                ...lg(foundLoc),
                0x04, 0x40,
                  ...lg(t3), 0xfd, 0x1b, 0, ...ic(0x01ffffff), 0x71, ...lg(bestIdxLoc), 0x4e,
                  0x04, 0x40, ...lg(bpBoundLoc), ...ls(bpLoc), 0x0c, 3, 0x0b,
                0x0b,
              ])
        : []),
      // sz4 -> t4; rBound4 -> t5
      ...vc32(0x40302018, 0, 0, 0),
      ...lg(t3), ...ic(25), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e,
      0xfd, 0x0e, ...ic(255), 0xfd, 0x11, 0xfd, 0x4e, 0xfd, 0xfa, 0x01, ...ls(t4),
      ...lg(t4), ...lg(vBase + 6), 0xfd, 0xe6, 0x01, ...lg(vBase + 11), 0xfd, 0xe4, 0x01, ...ls(t5),
      // x4 -> t0; wrap [-0.5, 499.5) if dt > 0
      ...lg(t0), ...lg(t2), ...ic(16), 0xfd, 0xab, 0x01, ...ic(16), 0xfd, 0xac, 0x01, 0xfd, 0xfa, 0x01,
      ...lg(vBase + 0), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01, ...ls(t0),
      ...lg(dtLoc), ...ic(0), 0x4a,
      0x04, 0x40,
        ...lg(t0), ...lg(vBase + 1), 0xfd, 0xe4, 0x01, ...lg(t0), ...lg(t0), ...lg(vBase + 3), 0xfd, 0x43, 0xfd, 0x52, ...ls(t0),
        ...lg(t0), ...lg(vBase + 1), 0xfd, 0xe5, 0x01, ...lg(t0), ...lg(t0), ...lg(vBase + 4), 0xfd, 0x46, 0xfd, 0x52, ...lt(t0),
        ...lg(vBase + 3), 0xfd, 0x43, ...lg(t0), ...lg(vBase + 4), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
        0x04, 0x40,
          ...lg(t0), ...lg(t0), ...lg(vBase + 6), 0xfd, 0xe4, 0x01, ...lg(vBase + 1), 0xfd, 0xe7, 0x01, 0xfd, 0x68, 0x01,
          ...lg(vBase + 1), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(t0),
        0x0b,
      0x0b,
      // dx4 = abs(x4 + sz4*0.5 - qx); wrap > 250 -> 500 - dx4
      ...lg(t0), ...lg(t4), ...lg(vBase + 6), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01, ...lg(vBase + 9), 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01, ...ls(t0),
      ...lg(vBase + 1), ...lg(t0), 0xfd, 0xe5, 0x01, ...lg(t0), ...lg(vBase + 7), ...lg(t0), 0xfd, 0x43, 0xfd, 0x52, ...lt(t0),
      ...lg(t5), 0xfd, 0x43, 0xfd, 0xa4, 0x01,
      0x04, 0x40,
        // y4 -> t1; wrap y4 - sz4 in [-0.5, 399.5) if dt > 0
        ...lg(t1), ...lg(t2), ...ic(16), 0xfd, 0xac, 0x01, 0xfd, 0xfa, 0x01,
        ...lg(vBase + 0), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(t1),
        ...lg(dtLoc), ...ic(0), 0x4a,
        0x04, 0x40,
          ...lg(t1), ...lg(vBase + 2), 0xfd, 0xe4, 0x01, ...lg(t1), ...lg(t1), ...lg(t4), 0xfd, 0xe5, 0x01, ...lg(vBase + 3), 0xfd, 0x43, 0xfd, 0x52, ...ls(t1),
          ...lg(t1), ...lg(vBase + 2), 0xfd, 0xe5, 0x01, ...lg(t1), ...lg(t1), ...lg(t4), 0xfd, 0xe5, 0x01, ...lg(vBase + 5), 0xfd, 0x46, 0xfd, 0x52, ...ls(t1),
          ...lg(t1), ...lg(t4), 0xfd, 0xe5, 0x01, ...lg(vBase + 3), 0xfd, 0x43,
          ...lg(t1), ...lg(t4), 0xfd, 0xe5, 0x01, ...lg(vBase + 5), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
          0x04, 0x40,
            ...lg(t1), ...lg(t1), ...lg(t4), 0xfd, 0xe5, 0x01, ...lg(vBase + 6), 0xfd, 0xe4, 0x01, ...lg(vBase + 2), 0xfd, 0xe7, 0x01, 0xfd, 0x68, 0x01,
            ...lg(vBase + 2), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(t1),
          0x0b,
        0x0b,
        // dy4 = abs(y4 - sz4*0.5 - qy); wrap > 200 -> 400 - dy4
        ...lg(t1), ...lg(t4), ...lg(vBase + 6), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...lg(vBase + 10), 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01, ...ls(t1),
        ...lg(vBase + 2), ...lg(t1), 0xfd, 0xe5, 0x01, ...lg(t1), ...lg(vBase + 8), ...lg(t1), 0xfd, 0x43, 0xfd, 0x52, ...ls(t1),
        // hitMask4 = bitmask(dx4^2 + dy4^2 < rBound4^2)
        ...lg(t0), ...lg(t0), 0xfd, 0xe6, 0x01,
        ...lg(t1), ...lg(t1), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01,
        ...lg(t5), ...lg(t5), 0xfd, 0xe6, 0x01, 0xfd, 0x43, 0xfd, 0xa4, 0x01, ...ls(hitMask4),
        0x02, 0x40, 0x03, 0x40,
          ...lg(hitMask4), 0x45, 0x0d, 1,
          ...(isOutermost
              ? [...ic(31), ...lg(hitMask4), 0x67, 0x6b, ...ls(laneK)]
              : [...lg(hitMask4), 0x68, ...ls(laneK)]),
          ...lg(hitMask4), ...ic(1), ...lg(laneK), 0x74, 0x73, ...ls(hitMask4),
          ...lg(bpBase), ...lg(laneK), ...ic(4), 0x74, 0x6a, ...ls(bpCur),
          ...onHitBody(bpCur, hitMask4),
          0x0c, 0,
        0x0b, 0x0b,
      0x0b,
      ...lg(bpLoc), ...ic(64), isOutermost ? 0x6b : 0x6a, ...ls(bpLoc), 0x0c, 0,
    0x0b, 0x0b,
  ];
}

// Shared 4-wide f32x4 SIMD gather sweep for dense f32 waves (bucketProxy omitted) in queryEpochFirstHitWasm & queryEpochAllHitsWasm
function emitGatherSweep4x({
  vBase, iBase, gOffBase, kLoc, s0Loc, s1Loc, dtLoc,
  pPtrLoc, xPtrLoc, yPtrLoc, vxPtrLoc, vyPtrLoc, bucketPtrLoc,
  bestIdxLoc, foundLoc,
  isOutermost, isFirstHit, onHitBody,
}) {
  const t0 = vBase + 12, t1 = vBase + 13, t2 = vBase + 14, t3 = vBase + 15, t4 = vBase + 16, t5 = vBase + 17;
  const deadMask4 = iBase + 0, hitMask4 = iBase + 1, jCur = iBase + 2, laneK = iBase + 3;
  const o0 = gOffBase + 0, o1 = gOffBase + 1, o2 = gOffBase + 2, o3 = gOffBase + 3;
  return [
    0x02, 0x40, 0x03, 0x40,
      ...(isOutermost
        ? [...lg(kLoc), ...ic(4), 0x6b, ...lt(o0), ...lg(s0Loc), 0x48, 0x0d, 1]
        : [...lg(kLoc), ...ic(4), 0x6a, ...lg(s1Loc), 0x4a, 0x0d, 1, ...lg(kLoc), ...ls(o0)]),
      // Load 4 rock indices vj = bucketPtr[kBase..kBase+3]
      ...lg(bucketPtrLoc), ...lg(o0), ...ic(2), 0x74, 0x6a, 0xfd, 0x00, 0x02, 0x00, ...ls(t0),
      ...lg(t0), 0xfd, 0x1b, 0, ...ls(o0),
      ...lg(t0), 0xfd, 0x1b, 1, ...ls(o1),
      ...lg(t0), 0xfd, 0x1b, 2, ...ls(o2),
      ...lg(t0), 0xfd, 0x1b, 3, ...ls(o3),
      ...(isFirstHit
        ? (isOutermost
            ? [
                ...lg(o3), ...lg(bestIdxLoc), 0x4c,
                0x04, 0x40, ...lg(s0Loc), ...ls(kLoc), 0x0c, 2, 0x0b,
              ]
            : [
                ...lg(foundLoc),
                0x04, 0x40,
                  ...lg(o0), ...lg(bestIdxLoc), 0x4e,
                  0x04, 0x40, ...lg(s1Loc), ...ls(kLoc), 0x0c, 3, 0x0b,
                0x0b,
              ])
        : []),
      // Convert o0..o3 to byte offsets (j << 2)
      ...lg(o0), ...ic(2), 0x74, ...ls(o0),
      ...lg(o1), ...ic(2), 0x74, ...ls(o1),
      ...lg(o2), ...ic(2), 0x74, ...ls(o2),
      ...lg(o3), ...ic(2), 0x74, ...ls(o3),
      // Gather p4 -> t3; deadMask4 = bitmask(p4)
      ...emitGatherF32x4(pPtrLoc, o0, o1, o2, o3), ...lt(t3), 0xfd, 0xa4, 0x01, ...lt(deadMask4),
      ...ic(15), 0x46,
      0x04, 0x40,
        ...lg(kLoc), ...ic(4), isOutermost ? 0x6b : 0x6a, ...ls(kLoc), 0x0c, 1,
      0x0b,
      // sz4 -> t4, rBound4 -> t5
      ...vc32(0x40302018, 0, 0, 0),
      ...lg(t3), ...ic(20), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e,
      0xfd, 0x0e, ...ic(255), 0xfd, 0x11, 0xfd, 0x4e, 0xfd, 0xfa, 0x01, ...ls(t4),
      ...lg(t4), ...lg(vBase + 6), 0xfd, 0xe6, 0x01, ...lg(vBase + 11), 0xfd, 0xe4, 0x01, ...ls(t5),
      // Gather x4 (+ vx4 * vFdt if dt > 0) -> t0
      ...emitGatherF32x4(xPtrLoc, o0, o1, o2, o3), ...ls(t0),
      ...lg(dtLoc), ...ic(0), 0x4a,
      0x04, 0x40,
        ...lg(t0), ...emitGatherF32x4(vxPtrLoc, o0, o1, o2, o3), ...lg(vBase + 0), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01, ...ls(t0),
        ...emitWrapF32x4X(t0, vBase + 1, vBase + 3, vBase + 4, vBase + 6),
      0x0b,
      // dx4 = abs(x4 + sz4*0.5 - qx); wrap > 250 -> 500 - dx4
      ...lg(t0), ...lg(t4), ...lg(vBase + 6), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01, ...lg(vBase + 9), 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01, ...ls(t0),
      ...lg(vBase + 1), ...lg(t0), 0xfd, 0xe5, 0x01, ...lg(t0), ...lg(vBase + 7), ...lg(t0), 0xfd, 0x43, 0xfd, 0x52, ...lt(t0),
      ...lg(t5), 0xfd, 0x45, 0xfd, 0xa4, 0x01, ...lg(deadMask4), ...ic(15), 0x73, 0x71,
      0x04, 0x40,
        // Gather y4 (+ vy4 * vFdt if dt > 0) -> t1
        ...emitGatherF32x4(yPtrLoc, o0, o1, o2, o3), ...ls(t1),
        ...lg(dtLoc), ...ic(0), 0x4a,
        0x04, 0x40,
          ...lg(t1), ...emitGatherF32x4(vyPtrLoc, o0, o1, o2, o3), ...lg(vBase + 0), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(t1),
          ...emitWrapF32x4Y(t1, t4, t2, vBase + 2, vBase + 3, vBase + 5, vBase + 6),
        0x0b,
        // dy4 = abs(y4 - sz4*0.5 - qy); wrap > 200 -> 400 - dy4
        ...lg(t1), ...lg(t4), ...lg(vBase + 6), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...lg(vBase + 10), 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01, ...ls(t1),
        ...lg(vBase + 2), ...lg(t1), 0xfd, 0xe5, 0x01, ...lg(t1), ...lg(vBase + 8), ...lg(t1), 0xfd, 0x43, 0xfd, 0x52, ...ls(t1),
        // hitMask4 = bitmask(dx4^2 + dy4^2 < rBound4^2) & ~deadMask4
        ...lg(t0), ...lg(t0), 0xfd, 0xe6, 0x01,
        ...lg(t1), ...lg(t1), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01,
        ...lg(t5), ...lg(t5), 0xfd, 0xe6, 0x01, 0xfd, 0x43, 0xfd, 0xa4, 0x01,
        ...lg(deadMask4), ...ic(15), 0x73, 0x71, ...ls(hitMask4),
        0x02, 0x40, 0x03, 0x40,
          ...lg(hitMask4), 0x45, 0x0d, 1,
          ...(isOutermost
            ? [...ic(31), ...lg(hitMask4), 0x67, 0x6b, ...ls(laneK)]
            : [...lg(hitMask4), 0x68, ...ls(laneK)]),
          ...lg(hitMask4), ...ic(1), ...lg(laneK), 0x74, 0x73, ...ls(hitMask4),
          ...lg(bucketPtrLoc),
          ...(isOutermost
            ? [...lg(kLoc), ...ic(4), 0x6b, ...lg(laneK), 0x6a]
            : [...lg(kLoc), ...lg(laneK), 0x6a]),
          ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(jCur),
          ...onHitBody(jCur, hitMask4),
          0x0c, 0,
        0x0b, 0x0b,
      0x0b,
      ...lg(kLoc), ...ic(4), isOutermost ? 0x6b : 0x6a, ...ls(kLoc), 0x0c, 0,
    0x0b, 0x0b,
  ];
}

// Exported 1 (fnBase + 4): queryEpochFirstHitWasm(pPtr, xPtr, yPtr, vxPtr, vyPtr, epCount, len, metaPtr) -> hitIdx
// metaPtr: i32[0..8]=dt, hotBitsPtr, slabStartPtr, bucketPtr, hotInPtr, hotInCount, queryMaskPtr, candCellsPtr, nonEmptyPtr
//          i32[25]=isDenseF32
//          f64[6..10]=qx, qy, entR, margin, clampPad
function buildQueryEpochFirstHitBody(fnBase) {
  // Locals 8..27 (20 i32), 28..30 (3 f64), 31..34 (4 i32: ixMin, ixMax, iyMin, iyMax),
  //        35..44 (10 f32: fdt32, qx32, qy32, entR32, x32, y32, sz32, dx32, dy32, rBound32),
  //        45..47 (3 i32: bpPtrBase, bp, bpEnd)
  //        48..65 (18 v128), 66..71 (6 i32), 72..75 (4 i32: gather o0..o3), 76 (i32: isDenseF32)
  const emitProxyFilterAndCheck = (isOutermost) => [
    ...lg(46), 0x28, 0x02, 0x0c, ...ls(20), // w3
    ...lg(20), ...ic(0x01ffffff), 0x71, ...ls(19), // j
    ...lg(19), ...lg(16), isOutermost ? 0x4c : 0x4e, 0x0d, 1, // j <= bestIdx (outermost) or j >= bestIdx (normal) -> break
    ...ic(0x40302018), ...lg(20), ...ic(25), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb2, ...ls(41), // sz32
    ...lg(41), ...fc32(0.5), 0x94, ...lg(38), 0x92, ...fc32(1.5), 0x92, ...ls(44), // rBound32
    ...lg(46), 0x28, 0x02, 0x08, ...ls(27), // w2
    ...lg(46), 0x2a, 0x02, 0x00,
    ...lg(27), ...ic(16), 0x74, ...ic(16), 0x75, 0xb2, ...lg(35), 0x94, 0x92, ...ls(39), // x32
    ...lg(8), ...ic(0), 0x4a,
    0x04, 0x40,
      ...lg(39), ...fc32(500.0), 0x92, ...lg(39), ...lg(39), ...fc32(-0.5), 0x5d, 0x1b, ...ls(39),
      ...lg(39), ...fc32(500.0), 0x93, ...lg(39), ...lg(39), ...fc32(499.5), 0x60, 0x1b, ...lt(39),
      ...fc32(-0.5), 0x5d, ...lg(39), ...fc32(499.5), 0x60, 0x72,
      0x04, 0x40,
        ...lg(39), ...lg(39), ...fc32(0.5), 0x92, ...fc32(500.0), 0x95, 0x8e, ...fc32(500.0), 0x94, 0x93, ...ls(39),
      0x0b,
    0x0b,
    ...lg(39), ...lg(41), ...fc32(0.5), 0x94, 0x92, ...lg(36), 0x93, 0x8b, ...ls(42), // dx32
    ...lg(42), ...fc32(250.0), 0x60, 0x04, 0x7d, ...fc32(500.0), ...lg(42), 0x93, 0x8b, 0x05, ...lg(42), 0x0b,
    ...lt(42), ...lg(44), 0x5f,
    0x04, 0x40,
      ...lg(46), 0x2a, 0x02, 0x04,
      ...lg(27), ...ic(16), 0x75, 0xb2, ...lg(35), 0x94, 0x93, ...ls(40), // y32
      ...lg(8), ...ic(0), 0x4a,
      0x04, 0x40,
        ...lg(40), ...lg(41), 0x93, ...ls(43),
        ...lg(40), ...fc32(400.0), 0x92, ...lg(40), ...lg(43), ...fc32(-0.5), 0x5d, 0x1b, ...ls(40),
        ...lg(40), ...fc32(400.0), 0x93, ...lg(40), ...lg(43), ...fc32(399.5), 0x60, 0x1b, ...lt(40),
        ...lg(41), 0x93, ...lt(43), ...fc32(-0.5), 0x5d, ...lg(43), ...fc32(399.5), 0x60, 0x72,
        0x04, 0x40,
          ...lg(40), ...lg(43), ...fc32(0.5), 0x92, ...fc32(400.0), 0x95, 0x8e, ...fc32(400.0), 0x94, 0x93, ...ls(40),
        0x0b,
      0x0b,
      ...lg(40), ...lg(41), ...fc32(0.5), 0x94, 0x93, ...lg(37), 0x93, 0x8b, ...ls(43), // dy32
      ...lg(43), ...fc32(200.0), 0x60, 0x04, 0x7d, ...fc32(400.0), ...lg(43), 0x93, 0x8b, 0x05, ...lg(43), 0x0b,
      ...lt(43), ...lg(44), 0x5f,
      ...lg(42), ...lg(42), 0x94, ...lg(43), ...lg(43), 0x94, 0x92, ...lg(44), ...lg(44), 0x94, 0x5f, 0x71,
      0x04, 0x40,
        ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
        ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
        0x04, 0x40,
          ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
          ...ic(0), 0x4e,
          0x04, 0x40,
            ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(19), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
            0x10, fnBase + 2,
            0x04, 0x40, ...lg(19), ...ls(16), ...ic(1), ...ls(17), 0x0c, 6, 0x0b,
          0x0b,
        0x0b,
      0x0b,
    0x0b,
  ];
  const emitFirstHit4x = (isOutermost) => emitProxySweep4x({
    vBase: 48,
    iBase: 66,
    bpLoc: 46,
    bpBoundLoc: 47,
    dtLoc: 8,
    bestIdxLoc: 16,
    foundLoc: 17,
    isOutermost,
    isFirstHit: true,
    onHitBody: (bpCur, hitMask4) => [
      ...lg(bpCur), 0x28, 0x02, 0x0c, ...ic(0x01ffffff), 0x71, ...ls(19),
      ...(isOutermost
        ? [...lg(19), ...lg(16), 0x4a]
        : [...lg(17), 0x45, ...lg(19), ...lg(16), 0x48, 0x72]),
      0x04, 0x40,
        ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
        ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
        0x04, 0x40,
          ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
          ...ic(0), 0x4e,
          0x04, 0x40,
            ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(19), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
            0x10, fnBase + 2,
            0x04, 0x40,
              ...lg(19), ...ls(16), ...ic(1), ...ls(17), ...ic(0), ...ls(hitMask4),
              ...(isOutermost ? [...lg(47), ...ic(16), 0x6b, ...ls(46)] : [...lg(47), ...ls(46)]),
              0x0c, 8,
            0x0b,
          0x0b,
        0x0b,
      0x05,
        ...ic(0), ...ls(hitMask4),
        ...(isOutermost ? [...lg(47), ...ic(16), 0x6b, ...ls(46)] : [...lg(47), ...ls(46)]),
        0x0c, 5,
      0x0b,
    ],
  });
  const emitGatherFirstHit4x = (isOutermost) => emitGatherSweep4x({
    vBase: 48,
    iBase: 66,
    gOffBase: 72,
    kLoc: 18,
    s0Loc: 24,
    s1Loc: 25,
    dtLoc: 8,
    pPtrLoc: 0,
    xPtrLoc: 1,
    yPtrLoc: 2,
    vxPtrLoc: 3,
    vyPtrLoc: 4,
    bucketPtrLoc: 11,
    bestIdxLoc: 16,
    foundLoc: 17,
    isOutermost,
    isFirstHit: true,
    onHitBody: (jCur, hitMask4) => [
      ...lg(jCur), ...ls(19),
      ...(isOutermost
        ? [...lg(19), ...lg(16), 0x4a]
        : [...lg(17), 0x45, ...lg(19), ...lg(16), 0x48, 0x72]),
      0x04, 0x40,
        ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
        ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
        0x04, 0x40,
          ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
          ...ic(0), 0x4e,
          0x04, 0x40,
            ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(19), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
            0x10, fnBase + 2,
            0x04, 0x40,
              ...lg(19), ...ls(16), ...ic(1), ...ls(17), ...ic(0), ...ls(hitMask4),
              ...(isOutermost ? [...lg(24), ...ls(18)] : [...lg(25), ...ls(18)]),
              0x0c, 8,
            0x0b,
          0x0b,
        0x0b,
      0x05,
        ...ic(0), ...ls(hitMask4),
        ...(isOutermost ? [...lg(24), ...ls(18)] : [...lg(25), ...ls(18)]),
        0x0c, 5,
      0x0b,
    ],
  });
  const emitCellDistSq = (cellLoc, qxILoc, qyILoc, tmpLoc) => [
    ...lg(cellLoc), ...ic(31), 0x71, ...ic(4), 0x74, ...ic(8), 0x6a, ...lg(qxILoc), 0x6b, ...ls(tmpLoc),
    ...lg(tmpLoc), ...ic(0), 0x48, 0x04, 0x40, ...ic(0), ...lg(tmpLoc), 0x6b, ...ls(tmpLoc), 0x0b,
    ...lg(tmpLoc), ...ic(250), 0x4a, 0x04, 0x40, ...ic(500), ...lg(tmpLoc), 0x6b, ...ls(tmpLoc), 0x0b,
    ...lg(tmpLoc), ...lg(tmpLoc), 0x6c,
    ...lg(cellLoc), ...ic(5), 0x76, ...ic(4), 0x74, ...ic(8), 0x6a, ...lg(qyILoc), 0x6b, ...ls(tmpLoc),
    ...lg(tmpLoc), ...ic(0), 0x48, 0x04, 0x40, ...ic(0), ...lg(tmpLoc), 0x6b, ...ls(tmpLoc), 0x0b,
    ...lg(tmpLoc), ...ic(200), 0x4a, 0x04, 0x40, ...ic(400), ...lg(tmpLoc), 0x6b, ...ls(tmpLoc), 0x0b,
    ...lg(tmpLoc), ...lg(tmpLoc), 0x6c, 0x6a,
  ];
  return [
    8,
    20, 0x7f,
    3, 0x7c,
    4, 0x7f,
    10, 0x7d,
    3, 0x7f,
    18, 0x7b,
    6, 0x7f,
    5, 0x7f,
    // 8=dt, 9=hotBitsPtr, 10=slabStartPtr, 11=bucketPtr, 12=hotInPtr, 13=hotInCount
    // 14=candCellsPtr, 15=nCand, 16=bestIdx, 17=found, 18=k, 19=j, 20=p, 21=s, 22=slabBase, 23=m, 24=s0, 25=s1, 26=slabMin, 27=slabNextMin
    // 28=qx, 29=qy, 30=entR, 31=ixMin, 32=ixMax, 33=iyMin, 34=iyMax
    // 35=fdt32, 36=qx32, 37=qy32, 38=entR32, 39=x32, 40=y32, 41=sz32, 42=dx32, 43=dy32, 44=rBound32
    // 45=bpPtrBase, 46=bp, 47=bpEnd
    // 48..65=v128 SIMD constants & scratch; 66..69=SIMD i32 scratch; 70=qxI, 71=qyI; 72..75=gather o0..o3; 76=isDenseF32
    ...lg(7), 0x28, 0x02, 0x00, ...ls(8),
    ...lg(7), 0x28, 0x02, 0x04, ...ls(9),
    ...lg(7), 0x28, 0x02, 0x08, ...ls(10),
    ...lg(7), 0x28, 0x02, 0x0c, ...ls(11),
    ...lg(7), 0x28, 0x02, 0x10, ...ls(12),
    ...lg(7), 0x28, 0x02, 0x14, ...ls(13),
    ...lg(7), 0x28, 0x02, 0x1c, ...ls(14),
    ...lg(7), 0x28, 0x02, 0x60, ...ls(45),
    ...lg(7), 0x28, 0x02, 0x64, ...ls(76),
    ...lg(7), 0x2b, 0x03, 0x30, ...ls(28),
    ...lg(7), 0x2b, 0x03, 0x38, ...ls(29),
    ...lg(7), 0x2b, 0x03, 0x40, ...ls(30),
    ...lg(76), 0x04, 0x7d, ...lg(8), 0xb2, 0x05, ...lg(8), 0xb2, ...fc32(1 / 4096), 0x94, 0x0b, ...ls(35),
    ...lg(28), 0xb6, ...ls(36),
    ...lg(29), 0xb6, ...ls(37),
    ...lg(30), 0xb6, ...ls(38),
    ...emitSimdQueryInit(48, 35, 36, 37, 38),
    ...lg(28), ...lg(30), 0xa1, ...fc(66.0), 0xa0, 0x9c, 0xfc, 0x02, ...ls(31),
    ...lg(28), ...lg(30), 0xa0, ...fc(129.0), 0xa0, 0x9b, 0xfc, 0x02, ...ls(32),
    ...lg(29), ...lg(30), 0xa1, ...fc(127.0), 0xa0, 0x9c, 0xfc, 0x02, ...ls(33),
    ...lg(29), ...lg(30), 0xa0, ...fc(190.0), 0xa0, 0x9b, 0xfc, 0x02, ...ls(34),
    // nCand = markCircleCells800(queryMaskPtr, nonEmptyPtr, candCellsPtr, qx, qy, margin, clampPad)
    ...lg(7), 0x28, 0x02, 0x18,
    ...lg(7), 0x28, 0x02, 0x20,
    ...lg(14),
    ...lg(28), ...lg(29),
    ...lg(7), 0x2b, 0x03, 0x48,
    ...lg(7), 0x2b, 0x03, 0x50,
    0x10, fnBase + 1, ...ls(15),
    ...lg(14), ...lg(15), ...lg(7), 0x28, 0x02, 0x58, ...lg(8), ...lg(28), ...lg(29), ...lg(30),
    0x10, fnBase + 9, ...ls(15),
    ...lg(7), 0x28, 0x02, 0x5c,
    0x04, 0x40,
      // Insertion-sort candCells[0..nCand-1] ascending by toroidal squared distance to (qx, qy)
      ...lg(15), ...ic(1), 0x4a,
      0x04, 0x40,
        ...lg(28), ...fc(0.5), 0xa0, 0xfc, 0x02, ...ls(70),
        ...lg(29), ...fc(0.5), 0xa0, 0xfc, 0x02, ...ls(71),
        ...ic(1), ...ls(18),
        0x02, 0x40, 0x03, 0x40,
          ...lg(18), ...lg(15), 0x4e, 0x0d, 1,
          ...lg(14), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(19), // c
          ...emitCellDistSq(19, 70, 71, 23), ...ls(20), // d
          ...lg(18), ...ic(1), 0x6b, ...ls(21), // j = i - 1
          0x02, 0x40, 0x03, 0x40,
            ...lg(21), ...ic(0), 0x48, 0x0d, 1,
            ...lg(14), ...lg(21), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(22), // cj
            ...emitCellDistSq(22, 70, 71, 23), ...lg(20), 0x4e, 0x0d, 1,
            ...lg(14), ...lg(21), ...ic(1), 0x6a, ...ic(2), 0x74, 0x6a, ...lg(22), 0x36, 0x02, 0x00,
            ...lg(21), ...ic(1), 0x6b, ...ls(21), 0x0c, 0,
          0x0b, 0x0b,
          ...lg(14), ...lg(21), ...ic(1), 0x6a, ...ic(2), 0x74, 0x6a, ...lg(19), 0x36, 0x02, 0x00,
          ...lg(18), ...ic(1), 0x6a, ...ls(18), 0x0c, 0,
        0x0b, 0x0b,
      0x0b,
      // Outermost-first mode (EASY): check hotTail descending first [len-1 .. epCount] (dt = 0)
      ...lg(6), ...ic(1), 0x6b, ...ls(18),
      0x02, 0x40, 0x03, 0x40,
        ...lg(18), ...lg(5), 0x48, 0x0d, 1,
        ...lg(0), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
        ...ic(0), 0x4e,
        0x04, 0x40,
          ...lg(20), ...ic(1023), 0x71, ...lt(27), ...lg(33), 0x4e, ...lg(27), ...lg(34), 0x4c, 0x71,
          0x04, 0x40,
            ...lg(20), ...ic(10), 0x76, ...ic(1023), 0x71, ...lt(27), ...lg(31), 0x4e, ...lg(27), ...lg(32), 0x4c, 0x71,
            0x04, 0x40,
              ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(18), ...ic(0), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
              0x10, fnBase + 2,
              0x04, 0x40, ...lg(18), 0x0f, 0x0b,
            0x0b,
          0x0b,
        0x0b,
        ...lg(18), ...ic(1), 0x6b, ...ls(18), 0x0c, 0,
      0x0b, 0x0b,
      ...ic(-1), ...ls(16), ...ic(0), ...ls(17),
      // Check hotInEpoch (dt = 0), keeping highest live j > bestIdx
      ...ic(0), ...ls(18),
      0x02, 0x40, 0x03, 0x40,
        ...lg(18), ...lg(13), 0x4e, 0x0d, 1,
        ...lg(12), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
        ...lg(16), 0x4a,
        0x04, 0x40,
          ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
          ...ic(0), 0x4e,
          0x04, 0x40,
            ...lg(20), ...ic(1023), 0x71, ...lt(27), ...lg(33), 0x4e, ...lg(27), ...lg(34), 0x4c, 0x71,
            0x04, 0x40,
              ...lg(20), ...ic(10), 0x76, ...ic(1023), 0x71, ...lt(27), ...lg(31), 0x4e, ...lg(27), ...lg(32), 0x4c, 0x71,
              0x04, 0x40,
                ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(19), ...ic(0), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
                0x10, fnBase + 2,
                0x04, 0x40, ...lg(19), ...ls(16), ...ic(1), ...ls(17), 0x0b,
              0x0b,
            0x0b,
          0x0b,
        0x0b,
        ...lg(18), ...ic(1), 0x6a, ...ls(18), 0x0c, 0,
      0x0b, 0x0b,
      // Loop slabs s = 31 down to 0 if nCand > 0 && epCount > 0
      ...lg(15), ...ic(0), 0x4a, ...lg(5), ...ic(0), 0x4a, 0x71,
      0x04, 0x40,
        ...ic(TILE32_SLABS - 1), ...ls(21),
        0x02, 0x40, 0x03, 0x40,
          ...lg(21), ...ic(0), 0x48, 0x0d, 1,
          // slabUpper = i32((i64(s+1) * i64(epCount) + 31) / 32); if (found && bestIdx >= slabUpper) break
          ...lg(21), ...ic(1), 0x6a, 0xad, ...lg(5), 0xad, 0x7e, ...lc64(31), 0x7c, ...lc64(32), 0x80, 0xa7, ...ls(26),
          ...lg(17), ...lg(16), ...lg(26), 0x4e, 0x71, 0x0d, 1,
          ...lg(21), ...ic(TILE32_CELLS), 0x6c, ...ls(22),
          ...ic(0), ...ls(23),
          0x02, 0x40, 0x03, 0x40,
            ...lg(23), ...lg(15), 0x4e, 0x0d, 1,
            ...lg(14), ...lg(23), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(22), 0x6a, ...ic(2), 0x74, ...lg(10), 0x6a, ...lt(26),
            0x28, 0x02, 0x00, ...ls(24),
            ...lg(26), 0x28, 0x02, 0x04, ...ls(25),
            ...lg(45), ...ic(0), 0x47,
            0x04, 0x40,
              ...lg(45), ...lg(25), ...ic(1), 0x6b, ...ic(4), 0x74, 0x6a, ...ls(46),
              ...lg(45), ...lg(24), ...ic(4), 0x74, 0x6a, ...ls(47),
              ...emitFirstHit4x(true),
              0x02, 0x40, 0x03, 0x40,
                ...lg(46), ...lg(47), 0x48, 0x0d, 1,
                ...emitProxyFilterAndCheck(true),
                ...lg(46), ...ic(16), 0x6b, ...ls(46), 0x0c, 0,
              0x0b, 0x0b,
            0x05,
              ...lg(25), ...ls(18),
              ...lg(76), 0x04, 0x40,
                ...emitGatherFirstHit4x(true),
              0x0b,
              ...lg(18), ...ic(1), 0x6b, ...ls(18),
              0x02, 0x40, 0x03, 0x40,
                ...lg(18), ...lg(24), 0x48, 0x0d, 1,
                ...lg(11), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
                ...lg(16), 0x4c, 0x0d, 1,
                ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
                ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
                0x04, 0x40,
                  ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
                  ...ic(0), 0x4e,
                  0x04, 0x40,
                    ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(19), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
                    0x10, fnBase + 2,
                    0x04, 0x40, ...lg(19), ...ls(16), ...ic(1), ...ls(17), 0x0c, 4, 0x0b,
                  0x0b,
                0x0b,
                ...lg(18), ...ic(1), 0x6b, ...ls(18), 0x0c, 0,
              0x0b, 0x0b,
            0x0b,
            ...lg(23), ...ic(1), 0x6a, ...ls(23), 0x0c, 0,
          0x0b, 0x0b,
          ...lg(21), ...ic(1), 0x6b, ...ls(21), 0x0c, 0,
        0x0b, 0x0b,
      0x0b,
      ...lg(17), 0x04, 0x7f, ...lg(16), 0x05, ...ic(-1), 0x0b, 0x0f,
    0x05,
    ...lg(5), ...ls(16), ...ic(0), ...ls(17),
    // Check hotInEpoch (dt = 0)
    ...ic(0), ...ls(18),
    0x02, 0x40, 0x03, 0x40,
      ...lg(18), ...lg(13), 0x4e, 0x0d, 1,
      ...lg(12), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
      ...lg(16), 0x48,
      0x04, 0x40,
        ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
        ...ic(0), 0x4e,
        0x04, 0x40,
          ...lg(20), ...ic(1023), 0x71, ...lt(27), ...lg(33), 0x4e, ...lg(27), ...lg(34), 0x4c, 0x71,
          0x04, 0x40,
            ...lg(20), ...ic(10), 0x76, ...ic(1023), 0x71, ...lt(27), ...lg(31), 0x4e, ...lg(27), ...lg(32), 0x4c, 0x71,
            0x04, 0x40,
              ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(19), ...ic(0), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
              0x10, fnBase + 2,
              0x04, 0x40, ...lg(19), ...ls(16), ...ic(1), ...ls(17), 0x0b,
            0x0b,
          0x0b,
        0x0b,
      0x0b,
      ...lg(18), ...ic(1), 0x6a, ...ls(18), 0x0c, 0,
    0x0b, 0x0b,
    // Loop slabs s = 0..31 if nCand > 0 && epCount > 0
    ...lg(15), ...ic(0), 0x4a, ...lg(5), ...ic(0), 0x4a, 0x71,
    0x04, 0x40,
      ...ic(0), ...ls(21),
      0x02, 0x40, 0x03, 0x40,
        ...lg(21), ...ic(TILE32_SLABS), 0x4e, 0x0d, 1,
        // slabMin = i32((i64(s) * i64(epCount) + 31) / 32)
        ...lg(21), 0xad, ...lg(5), 0xad, 0x7e, ...lc64(31), 0x7c, ...lc64(32), 0x80, 0xa7, ...ls(26),
        ...lg(17), ...lg(26), ...lg(16), 0x4e, 0x71, 0x0d, 1,
        ...lg(21), ...ic(TILE32_CELLS), 0x6c, ...ls(22),
        ...ic(0), ...ls(23),
        0x02, 0x40, 0x03, 0x40,
          ...lg(23), ...lg(15), 0x4e, 0x0d, 1,
          ...lg(14), ...lg(23), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(22), 0x6a, ...ic(2), 0x74, ...lg(10), 0x6a, ...lt(26),
          0x28, 0x02, 0x00, ...ls(24),
          ...lg(26), 0x28, 0x02, 0x04, ...ls(25),
          ...lg(45), ...ic(0), 0x47,
          0x04, 0x40,
            ...lg(45), ...lg(24), ...ic(4), 0x74, 0x6a, ...ls(46),
            ...lg(45), ...lg(25), ...ic(4), 0x74, 0x6a, ...ls(47),
            ...emitFirstHit4x(false),
            0x02, 0x40, 0x03, 0x40,
              ...lg(46), ...lg(47), 0x4e, 0x0d, 1,
              ...emitProxyFilterAndCheck(false),
              ...lg(46), ...ic(16), 0x6a, ...ls(46), 0x0c, 0,
            0x0b, 0x0b,
          0x05,
            ...lg(24), ...ls(18),
            ...lg(76), 0x04, 0x40,
              ...emitGatherFirstHit4x(false),
            0x0b,
            0x02, 0x40, 0x03, 0x40,
              ...lg(18), ...lg(25), 0x4e, 0x0d, 1,
              ...lg(11), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
              ...lg(16), 0x4e, 0x0d, 1,
              ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
              ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
              0x04, 0x40,
                ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
                ...ic(0), 0x4e,
                0x04, 0x40,
                  ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(19), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
                  0x10, fnBase + 2,
                  0x04, 0x40, ...lg(19), ...ls(16), ...ic(1), ...ls(17), 0x0c, 4, 0x0b,
                0x0b,
              0x0b,
              ...lg(18), ...ic(1), 0x6a, ...ls(18), 0x0c, 0,
            0x0b, 0x0b,
          0x0b,
          ...lg(23), ...ic(1), 0x6a, ...ls(23), 0x0c, 0,
        0x0b, 0x0b,
        // slabNextMin = i32((i64(s+1) * i64(epCount) + 31) / 32); if (found && bestIdx < slabNextMin) break
        ...lg(21), ...ic(1), 0x6a, 0xad, ...lg(5), 0xad, 0x7e, ...lc64(31), 0x7c, ...lc64(32), 0x80, 0xa7, ...ls(27),
        ...lg(17), ...lg(16), ...lg(27), 0x48, 0x71, 0x0d, 1,
        ...lg(21), ...ic(1), 0x6a, ...ls(21), 0x0c, 0,
      0x0b, 0x0b,
    0x0b,
    ...lg(17), 0x04, 0x40, ...lg(16), 0x0f, 0x0b,
    // Fallback hotTail [epCount .. len-1] (dt = 0)
    ...lg(5), ...ls(18),
    0x02, 0x40, 0x03, 0x40,
      ...lg(18), ...lg(6), 0x4e, 0x0d, 1,
      ...lg(0), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
      ...ic(0), 0x4e,
      0x04, 0x40,
        ...lg(20), ...ic(1023), 0x71, ...lt(27), ...lg(33), 0x4e, ...lg(27), ...lg(34), 0x4c, 0x71,
        0x04, 0x40,
          ...lg(20), ...ic(10), 0x76, ...ic(1023), 0x71, ...lt(27), ...lg(31), 0x4e, ...lg(27), ...lg(32), 0x4c, 0x71,
          0x04, 0x40,
            ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(20), ...lg(18), ...ic(0), ...lg(28), ...lg(29), ...lg(30), ...lg(76),
            0x10, fnBase + 2,
            0x04, 0x40, ...lg(18), 0x0f, 0x0b,
          0x0b,
        0x0b,
      0x0b,
      ...lg(18), ...ic(1), 0x6a, ...ls(18), 0x0c, 0,
    0x0b, 0x0b,
    ...ic(-1), 0x0f,
    0x0b,
    ...ic(-1),
    0x0b,
  ];
}

// Exported 2 (fnBase + 5): queryEpochAllHitsWasm(pPtr, xPtr, yPtr, vxPtr, vyPtr, epCount, len, metaPtr) -> hitCount
function buildQueryEpochAllHitsBody(fnBase) {
  // Locals 8..27 (20 i32), 28..30 (3 f64), 31..39 (9 f32), 40..43 (4 i32: ixMin..iyMax), 44..45 (2 f32: rBound32, rInner32)
  // 46..63 (18 v128), 64..72 (9 i32: bpBase/deadMask4, hitMask4, bpCur/jCur, laneK, o0..o3, isDenseF32)
  const emitAllHitsHit = (jExpr) => [
    ...jExpr, ...ls(20),
    ...lg(9), ...lg(20), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
    ...ic(1), ...lg(20), ...ic(31), 0x71, 0x74, 0x71, 0x45,
    0x04, 0x40,
      ...lg(0), ...lg(20), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(21),
      ...ic(0), 0x4e,
      0x04, 0x40,
        ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(21), ...lg(20), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(72),
        0x10, fnBase + 2,
        0x04, 0x40,
          ...lg(18), ...lg(17), 0x48,
          0x04, 0x40, ...lg(16), ...lg(18), ...ic(2), 0x74, 0x6a, ...lg(20), 0x36, 0x02, 0x00, ...lg(18), ...ic(1), 0x6a, ...ls(18),
          0x05, ...lg(7), ...ic(1), 0x36, 0x02, 0x2c, 0x0b,
        0x0b,
      0x0b,
    0x0b,
  ];
  const emitAllHits4x = () => emitProxySweep4x({
    vBase: 46,
    iBase: 64,
    bpLoc: 19,
    bpBoundLoc: 26,
    dtLoc: 8,
    bestIdxLoc: 0,
    foundLoc: 0,
    isOutermost: false,
    isFirstHit: false,
    onHitBody: (bpCur) => emitAllHitsHit([...lg(bpCur), 0x28, 0x02, 0x0c, ...ic(0x01ffffff), 0x71]),
  });
  const emitGatherAllHits4x = () => emitGatherSweep4x({
    vBase: 46,
    iBase: 64,
    gOffBase: 68,
    kLoc: 19,
    s0Loc: 25,
    s1Loc: 26,
    dtLoc: 8,
    pPtrLoc: 0,
    xPtrLoc: 1,
    yPtrLoc: 2,
    vxPtrLoc: 3,
    vyPtrLoc: 4,
    bucketPtrLoc: 11,
    bestIdxLoc: 0,
    foundLoc: 0,
    isOutermost: false,
    isFirstHit: false,
    onHitBody: (jCur) => emitAllHitsHit([...lg(jCur)]),
  });
  return [
    7,
    20, 0x7f,
    3, 0x7c,
    9, 0x7d,
    4, 0x7f,
    2, 0x7d,
    18, 0x7b,
    9, 0x7f,
    // 8=dt, 9=hotBitsPtr, 10=slabStartPtr, 11=bucketPtr, 12=hotInPtr, 13=hotInCount
    // 14=candCellsPtr, 15=nCand, 16=hitsOutPtr, 17=hitsCap, 18=hitCount, 19=k/bp, 20=j, 21=p, 22=s, 23=slabBase, 24=m, 25=s0, 26=s1/bpEnd, 27=tmp
    // 28=qx, 29=qy, 30=entR; 31=fdt32, 32=qx32, 33=qy32, 34=entR32, 35=x32, 36=y32, 37=sz32, 38=tmp32/dy32, 39=dx32
    // 40=ixMin, 41=ixMax, 42=iyMin, 43=iyMax, 44=rBound32
    // 68..71=gather o0..o3, 72=isDenseF32
    ...lg(7), 0x28, 0x02, 0x00, ...ls(8),
    ...lg(7), 0x28, 0x02, 0x04, ...ls(9),
    ...lg(7), 0x28, 0x02, 0x08, ...ls(10),
    ...lg(7), 0x28, 0x02, 0x0c, ...ls(11),
    ...lg(7), 0x28, 0x02, 0x10, ...ls(12),
    ...lg(7), 0x28, 0x02, 0x14, ...ls(13),
    ...lg(7), 0x28, 0x02, 0x1c, ...ls(14),
    ...lg(7), 0x28, 0x02, 0x24, ...ls(16),
    ...lg(7), 0x28, 0x02, 0x28, ...ls(17),
    ...lg(7), 0x28, 0x02, 0x64, ...ls(72),
    ...lg(7), ...ic(0), 0x36, 0x02, 0x2c, // overflow = 0
    ...lg(7), 0x2b, 0x03, 0x30, ...ls(28),
    ...lg(7), 0x2b, 0x03, 0x38, ...ls(29),
    ...lg(7), 0x2b, 0x03, 0x40, ...ls(30),
    ...lg(28), ...lg(30), 0xa1, ...fc(66.0), 0xa0, 0x9c, 0xfc, 0x02, ...ls(40),
    ...lg(28), ...lg(30), 0xa0, ...fc(129.0), 0xa0, 0x9b, 0xfc, 0x02, ...ls(41),
    ...lg(29), ...lg(30), 0xa1, ...fc(127.0), 0xa0, 0x9c, 0xfc, 0x02, ...ls(42),
    ...lg(29), ...lg(30), 0xa0, ...fc(190.0), 0xa0, 0x9b, 0xfc, 0x02, ...ls(43),
    ...lg(72), 0x04, 0x7d, ...lg(8), 0xb2, 0x05, ...lg(8), 0xb2, ...fc32(1 / 4096), 0x94, 0x0b, ...ls(31), // fdt32 (dt for gather, dt/4096 for proxy)
    ...lg(28), 0xb6, ...ls(32),
    ...lg(29), 0xb6, ...ls(33),
    ...lg(30), 0xb6, ...ls(34),
    ...emitSimdQueryInit(46, 31, 32, 33, 34),
    ...lg(7), 0x28, 0x02, 0x18,
    ...lg(7), 0x28, 0x02, 0x20,
    ...lg(14),
    ...lg(28), ...lg(29),
    ...lg(7), 0x2b, 0x03, 0x48,
    ...lg(7), 0x2b, 0x03, 0x50,
    0x10, fnBase + 1, ...ls(15),
    ...lg(14), ...lg(15), ...lg(7), 0x28, 0x02, 0x58, ...lg(8), ...lg(28), ...lg(29), ...lg(30),
    0x10, fnBase + 9, ...ls(15),
    ...ic(0), ...ls(18),
    // hotInEpoch
    ...ic(0), ...ls(19),
    0x02, 0x40, 0x03, 0x40,
      ...lg(19), ...lg(13), 0x4e, 0x0d, 1,
      ...lg(12), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(20),
      ...lg(0), ...lg(20), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(21),
      ...ic(0), 0x4e,
      0x04, 0x40,
        ...lg(21), ...ic(1023), 0x71, ...lt(27), ...lg(42), 0x4e, ...lg(27), ...lg(43), 0x4c, 0x71,
        0x04, 0x40,
          ...lg(21), ...ic(10), 0x76, ...ic(1023), 0x71, ...lt(27), ...lg(40), 0x4e, ...lg(27), ...lg(41), 0x4c, 0x71,
          0x04, 0x40,
            ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(21), ...lg(20), ...ic(0), ...lg(28), ...lg(29), ...lg(30), ...lg(72),
            0x10, fnBase + 2,
            0x04, 0x40,
              ...lg(18), ...lg(17), 0x48,
              0x04, 0x40, ...lg(16), ...lg(18), ...ic(2), 0x74, 0x6a, ...lg(20), 0x36, 0x02, 0x00, ...lg(18), ...ic(1), 0x6a, ...ls(18),
              0x05, ...lg(7), ...ic(1), 0x36, 0x02, 0x2c, 0x0b,
            0x0b,
          0x0b,
        0x0b,
      0x0b,
      ...lg(19), ...ic(1), 0x6a, ...ls(19), 0x0c, 0,
    0x0b, 0x0b,
    // Slabs s = 0..31
    ...lg(15), ...ic(0), 0x4a, ...lg(5), ...ic(0), 0x4a, 0x71,
    0x04, 0x40,
      ...ic(0), ...ls(22),
      0x02, 0x40, 0x03, 0x40,
        ...lg(22), ...ic(TILE32_SLABS), 0x4e, 0x0d, 1,
        ...lg(22), ...ic(TILE32_CELLS), 0x6c, ...ls(23),
        ...ic(0), ...ls(24),
        0x02, 0x40, 0x03, 0x40,
          ...lg(24), ...lg(15), 0x4e, 0x0d, 1,
          ...lg(14), ...lg(24), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(23), 0x6a, ...ic(2), 0x74, ...lg(10), 0x6a, ...lt(27),
          0x28, 0x02, 0x00, ...ls(25),
          ...lg(27), 0x28, 0x02, 0x04, ...ls(26),
          // Use sequential 16B bucketProxy (metaPtr[24] = 0x60) when available for fast L1/L2 sweep!
          ...lg(7), 0x28, 0x02, 0x60, ...lt(27), ...ic(0), 0x47,
          0x04, 0x40,
            ...lg(27), ...lg(25), ...ic(4), 0x74, 0x6a, ...ls(19), // bp
            ...lg(27), ...lg(26), ...ic(4), 0x74, 0x6a, ...ls(26), // bpEnd
            ...emitAllHits4x(),
            0x02, 0x40, 0x03, 0x40,
              ...lg(19), ...lg(26), 0x4e, 0x0d, 1,
              ...lg(19), 0x28, 0x02, 0x0c, ...ls(21), // w3 (origIdx25 | sc2<<25)
              ...ic(0x40302018), ...lg(21), ...ic(25), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb2, ...ls(37), // sz32
              ...lg(37), ...fc32(0.5), 0x94, ...lg(34), 0x92, ...fc32(1.5), 0x92, ...ls(44), // rBound32
              // w2 = bp[8] (qvx16|qvy16) -> local 27; x32 = f32(bp[0]) + qvx16 * fdtScaled32
              ...lg(19), 0x28, 0x02, 0x08, ...ls(27),
              ...lg(19), 0x2a, 0x02, 0x00,
              ...lg(27), ...ic(16), 0x74, ...ic(16), 0x75, 0xb2, ...lg(31), 0x94, 0x92, ...ls(35),
              ...lg(8), ...ic(0), 0x4a,
              0x04, 0x40,
                ...lg(35), ...fc32(500.0), 0x92, ...lg(35), ...lg(35), ...fc32(-0.5), 0x5d, 0x1b, ...ls(35),
                ...lg(35), ...fc32(500.0), 0x93, ...lg(35), ...lg(35), ...fc32(499.5), 0x60, 0x1b, ...lt(35),
                ...fc32(-0.5), 0x5d, ...lg(35), ...fc32(499.5), 0x60, 0x72,
                0x04, 0x40,
                  ...lg(35), ...lg(35), ...fc32(0.5), 0x92, ...fc32(500.0), 0x95, 0x8e, ...fc32(500.0), 0x94, 0x93, ...ls(35),
                0x0b,
              0x0b,
              // dx = abs(x32 + sz32*0.5 - qx32); wrap toroidal distance across 500px seam
              ...lg(35), ...lg(37), ...fc32(0.5), 0x94, 0x92, ...lg(32), 0x93, 0x8b, ...ls(39),
              ...lg(39), ...fc32(250.0), 0x60, 0x04, 0x7d, ...fc32(500.0), ...lg(39), 0x93, 0x8b, 0x05, ...lg(39), 0x0b,
              ...lt(39), ...lg(44), 0x5f,
              0x04, 0x40,
                // y32 = f32(bp[4]) - qvy16 * fdtScaled32; wrap only when dt > 0
                ...lg(19), 0x2a, 0x02, 0x04,
                ...lg(27), ...ic(16), 0x75, 0xb2, ...lg(31), 0x94, 0x93, ...ls(36),
                ...lg(8), ...ic(0), 0x4a,
                0x04, 0x40,
                  ...lg(36), ...lg(37), 0x93, ...ls(38),
                  ...lg(36), ...fc32(400.0), 0x92, ...lg(36), ...lg(38), ...fc32(-0.5), 0x5d, 0x1b, ...ls(36),
                  ...lg(36), ...fc32(400.0), 0x93, ...lg(36), ...lg(38), ...fc32(399.5), 0x60, 0x1b, ...lt(36),
                  ...lg(37), 0x93, ...lt(38), ...fc32(-0.5), 0x5d, ...lg(38), ...fc32(399.5), 0x60, 0x72,
                  0x04, 0x40,
                    ...lg(36), ...lg(38), ...fc32(0.5), 0x92, ...fc32(400.0), 0x95, 0x8e, ...fc32(400.0), 0x94, 0x93, ...ls(36),
                  0x0b,
                0x0b,
                // dy = abs(y32 - sz32*0.5 - qy32); wrap toroidal distance across 400px seam
                ...lg(36), ...lg(37), ...fc32(0.5), 0x94, 0x93, ...lg(33), 0x93, 0x8b, ...ls(38),
                ...lg(38), ...fc32(200.0), 0x60, 0x04, 0x7d, ...fc32(400.0), ...lg(38), 0x93, 0x8b, 0x05, ...lg(38), 0x0b,
                ...lt(38), ...lg(44), 0x5f,
                ...lg(39), ...lg(39), 0x94, ...lg(38), ...lg(38), 0x94, 0x92, ...lg(44), ...lg(44), 0x94, 0x5f, 0x71,
                0x04, 0x40,
                  ...lg(21), ...ic(0x01ffffff), 0x71, ...ls(20),
                  ...lg(9), ...lg(20), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
                  ...ic(1), ...lg(20), ...ic(31), 0x71, 0x74, 0x71, 0x45,
                  0x04, 0x40,
                    ...lg(0), ...lg(20), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(21),
                    ...ic(0), 0x4e,
                    0x04, 0x40,
                      // Fast interior circle accept when rInner32 > 0, dx^2 + dy^2 < rInner32^2, non-wrapped, and safe from wrap seams
                      ...lg(34),
                      ...ic(0x1c150e0b), ...lg(21), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb2,
                      0x92, ...fc32(1.5), 0x93, ...lt(45),
                      ...fc32(0.0), 0x5e,
                      ...lg(39), ...lg(39), 0x94, ...lg(38), ...lg(38), 0x94, 0x92, ...lg(45), ...lg(45), 0x94, 0x5d, 0x71,
                      ...lg(35), ...lg(37), ...fc32(0.5), 0x94, 0x92, ...lg(32), 0x93, 0x8b, ...fc32(250.0), 0x5f,
                      ...lg(36), ...lg(37), ...fc32(0.5), 0x94, 0x93, ...lg(33), 0x93, 0x8b, ...fc32(200.0), 0x5f, 0x71, 0x71,
                      ...lg(8), 0x45,
                      ...lg(35), ...fc32(0.5), 0x60, ...lg(35), ...fc32(498.5), 0x5f, 0x71,
                      ...lg(36), ...lg(37), 0x93, ...lt(45), ...fc32(0.5), 0x60, ...lg(45), ...fc32(398.5), 0x5f, 0x71, 0x71,
                      0x72, 0x71,
                      0x04, 0x7f,
                        ...ic(1),
                      0x05,
                        ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(21), ...lg(20), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(72),
                        0x10, fnBase + 2,
                      0x0b,
                      0x04, 0x40,
                        ...lg(18), ...lg(17), 0x48,
                        0x04, 0x40, ...lg(16), ...lg(18), ...ic(2), 0x74, 0x6a, ...lg(20), 0x36, 0x02, 0x00, ...lg(18), ...ic(1), 0x6a, ...ls(18),
                        0x05, ...lg(7), ...ic(1), 0x36, 0x02, 0x2c, 0x0b,
                      0x0b,
                    0x0b,
                  0x0b,
                0x0b,
              0x0b,
              ...lg(19), ...ic(16), 0x6a, ...ls(19), 0x0c, 0,
            0x0b, 0x0b,
          0x05,
            ...lg(25), ...ls(19),
            ...lg(72), 0x04, 0x40,
              ...emitGatherAllHits4x(),
            0x0b,
            0x02, 0x40, 0x03, 0x40,
              ...lg(19), ...lg(26), 0x4e, 0x0d, 1,
              ...lg(11), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(20),
              ...lg(9), ...lg(20), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
              ...ic(1), ...lg(20), ...ic(31), 0x71, 0x74, 0x71, 0x45,
              0x04, 0x40,
                ...lg(0), ...lg(20), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(21),
                ...ic(0), 0x4e,
                0x04, 0x40,
                  ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(21), ...lg(20), ...lg(8), ...lg(28), ...lg(29), ...lg(30), ...lg(72),
                  0x10, fnBase + 2,
                  0x04, 0x40,
                    ...lg(18), ...lg(17), 0x48,
                    0x04, 0x40, ...lg(16), ...lg(18), ...ic(2), 0x74, 0x6a, ...lg(20), 0x36, 0x02, 0x00, ...lg(18), ...ic(1), 0x6a, ...ls(18),
                    0x05, ...lg(7), ...ic(1), 0x36, 0x02, 0x2c, 0x0b,
                  0x0b,
                0x0b,
              0x0b,
              ...lg(19), ...ic(1), 0x6a, ...ls(19), 0x0c, 0,
            0x0b, 0x0b,
          0x0b,
          ...lg(24), ...ic(1), 0x6a, ...ls(24), 0x0c, 0,
        0x0b, 0x0b,
        ...lg(22), ...ic(1), 0x6a, ...ls(22), 0x0c, 0,
      0x0b, 0x0b,
    0x0b,
    // hotTail
    ...lg(5), ...ls(19),
    0x02, 0x40, 0x03, 0x40,
      ...lg(19), ...lg(6), 0x4e, 0x0d, 1,
      ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(21),
      ...ic(0), 0x4e,
      0x04, 0x40,
        ...lg(21), ...ic(1023), 0x71, ...lt(27), ...lg(42), 0x4e, ...lg(27), ...lg(43), 0x4c, 0x71,
        0x04, 0x40,
          ...lg(21), ...ic(10), 0x76, ...ic(1023), 0x71, ...lt(27), ...lg(40), 0x4e, ...lg(27), ...lg(41), 0x4c, 0x71,
          0x04, 0x40,
            ...lg(1), ...lg(2), ...lg(3), ...lg(4), ...lg(21), ...lg(19), ...ic(0), ...lg(28), ...lg(29), ...lg(30), ...lg(72),
            0x10, fnBase + 2,
            0x04, 0x40,
              ...lg(18), ...lg(17), 0x48,
              0x04, 0x40, ...lg(16), ...lg(18), ...ic(2), 0x74, 0x6a, ...lg(19), 0x36, 0x02, 0x00, ...lg(18), ...ic(1), 0x6a, ...ls(18),
              0x05, ...lg(7), ...ic(1), 0x36, 0x02, 0x2c, 0x0b,
            0x0b,
          0x0b,
        0x0b,
      0x0b,
      ...lg(19), ...ic(1), 0x6a, ...ls(19), 0x0c, 0,
    0x0b, 0x0b,
    ...lg(18),
    0x0b,
  ];
}

// Helper 3 (fnBase + 6): blitSingleTileSlab(rIdx, ix, iy, sc, f0, t, metaPtr, ux0, uy0, ux1, uy1) -> slabCovChanged(0|1)
// Params 0..10 (all i32).
function buildBlitSingleTileSlabBody() {
  // Locals 11..31 (21 i32), 32..36 (5 i64), 37..44 (8 v128)
  // 11=sz, 12=top, 13=tileX0, 14=tileY0, 15=ryStart, 16=ryEnd, 17=shift, 18=ry, 19=covOld/nz16, 20=diff
  // 21=scRow, 22=newDiff, 23=dRow, 24=sRow, 25=bx, 26=written, 27=slabWritten, 28=tcBase, 29=slabCovPtr, 30=slabBestPtr, 31=tmp/yMask16
  // 32=rm64(i64), 33..36=d0..d3(i64); 37..44=m0..m3/rmLo/rmHi/diffLo/diffHi,tcLo,tcHi,vMask16,vZero(v128)
  const emitRowDiffWrite = () => [
    // sy = tileY0 + ry - top -> param 4 (f0 unused now)
    ...lg(14), ...lg(18), 0x6a, ...lg(12), 0x6b, ...ls(4),
    ...lg(29), ...lg(18), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ls(21),
    ...lg(6), 0x28, 0x02, 0x1c, ...lg(14), ...lg(18), 0x6a, ...ic(500), 0x6c, 0x6a, ...lg(13), 0x6a, ...ls(23),
    ...lg(1), ...lg(4), ...ic(6), 0x74, 0x6a, ...lg(17), 0x6a, ...ls(24),
    // newDiff = diff & (scRow ^ 0xffff)
    ...lg(20), ...lg(21), ...ic(0xffff), 0x73, 0x71, ...lt(22),
    0x04, 0x40,
      ...lg(29), ...lg(18), ...ic(1), 0x74, 0x6a, ...lg(21), ...lg(22), 0x72, 0x3b, 0x01, 0x00,
      ...ic(1), ...ls(27),
      0x03, 0x40,
        ...lg(22), 0x68, ...ls(25),
        ...lg(30), ...lg(18), ...ic(4), 0x74, ...lg(25), 0x6a, ...ic(2), 0x74, 0x6a, ...lg(0), 0x36, 0x02, 0x00,
        ...lg(23), ...lg(25), 0x6a, ...lg(24), ...lg(25), 0x6a, 0x2d, 0x00, 0x00, 0x3a, 0x00, 0x00,
        ...lg(26), ...ic(1), 0x6a, ...ls(26),
        ...lg(22), ...ic(1), ...lg(25), 0x74, 0x73, ...lt(22), 0x0d, 0,
      0x0b,
    0x0b,
    // ovDiff = diff & scRow
    ...lg(20), ...lg(21), 0x71, ...lt(22),
    0x04, 0x40,
      0x03, 0x40,
        ...lg(22), 0x68, ...ls(25),
        ...lg(30), ...lg(18), ...ic(4), 0x74, ...lg(25), 0x6a, ...ic(2), 0x74, 0x6a, ...lt(31),
        0x28, 0x02, 0x00, ...lg(0), 0x48,
        0x04, 0x40,
          ...lg(31), ...lg(0), 0x36, 0x02, 0x00,
          ...lg(23), ...lg(25), 0x6a, ...lg(24), ...lg(25), 0x6a, 0x2d, 0x00, 0x00, 0x3a, 0x00, 0x00,
        0x0b,
        ...lg(22), ...ic(1), ...lg(25), 0x74, 0x73, ...lt(22), 0x0d, 0,
      0x0b,
    0x0b,
  ];
  return [
    3,
    21, 0x7f,
    5, 0x7e,
    8, 0x7b,
    ...ic(0x40302018), ...lg(3), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(11),
    ...lg(2), ...lg(11), 0x6b, ...ic(1), 0x6a, ...ls(12),
    ...lg(5), ...ic(31), 0x71, ...ic(4), 0x74, ...ls(13), // tileX0
    ...lg(5), ...ic(5), 0x76, ...ic(4), 0x74, ...ls(14), // tileY0
    // Check disjoint vs [tileX0+ux0..tileX0+ux1) x [tileY0+uy0..tileY0+uy1)
    ...lg(1), ...lg(11), 0x6a, ...lg(13), ...lg(7), 0x6a, 0x4c, // ix + sz <= tileX0 + ux0
    ...lg(1), ...lg(13), ...lg(9), 0x6a, 0x4e, 0x72,             // ix >= tileX0 + ux1
    ...lg(2), ...ic(1), 0x6a, ...lg(14), ...lg(8), 0x6a, 0x4c, 0x72, // iy + 1 <= tileY0 + uy0
    ...lg(12), ...lg(14), ...lg(10), 0x6a, 0x4e, 0x72,           // top >= tileY0 + uy1
    0x04, 0x40, ...ic(0), 0x0f, 0x0b,
    // ryStart = max(top - tileY0, uy0), ryEnd = min(iy + 1 - tileY0, uy1)
    ...lg(12), ...lg(14), 0x6b, ...lt(15), ...lg(8), 0x48, 0x04, 0x40, ...lg(8), ...ls(15), 0x0b,
    ...lg(2), ...ic(1), 0x6a, ...lg(14), 0x6b, ...lt(16), ...lg(10), 0x4a, 0x04, 0x40, ...lg(10), ...ls(16), 0x0b,
    // Fast x-overlap mask inside tile intersected with [ux0..ux1):
    // rx0 = max(ux0, ix - tileX0), rx1 = min(ux1, ix + sz - tileX0)
    ...lg(1), ...lg(13), 0x6b, ...lt(26), ...lg(7), 0x48, 0x04, 0x7f, ...lg(7), 0x05, ...lg(26), 0x0b, ...ls(26), // rx0
    ...lg(1), ...lg(11), 0x6a, ...lg(13), 0x6b, ...lt(27), ...lg(9), 0x4a, 0x04, 0x7f, ...lg(9), 0x05, ...lg(27), 0x0b, ...ls(27), // rx1
    ...lg(26), ...lg(27), 0x4e, ...lg(15), ...lg(16), 0x4e, 0x72,
    0x04, 0x40, ...ic(0), 0x0f, 0x0b,
    ...ic(1), ...lg(27), 0x74, ...ic(1), 0x6b, ...ic(1), ...lg(26), 0x74, ...ic(1), 0x6b, 0x73, ...ls(7), // xMask16 in param 7
    ...lg(13), ...lg(1), 0x6b, ...ls(17), // shift = tileX0 - ix
    ...lg(6), 0x28, 0x02, 0x28, ...lg(5), ...ic(5), 0x74, 0x6a, ...ls(28), // tcBase
    // spriteId in param 3, pxBase in param 1, rmBase in param 2
    ...lg(3), ...ic(5), 0x74, ...lg(4), 0x72, ...ls(3),
    ...lg(6), 0x28, 0x02, 0x20, ...lg(3), ...ic(12), 0x74, 0x6a, ...ls(1),
    ...lg(6), 0x28, 0x02, 0x24, ...lg(3), ...ic(9), 0x74, 0x6a, ...ls(2),
    ...lg(6), 0x28, 0x02, 0x34, ...lg(5), ...ic(5), 0x74, 0x6a, ...ls(29),
    ...lg(6), 0x28, 0x02, 0x38, ...lg(5), ...ic(10), 0x74, 0x6a, ...ls(30),
    ...ic(0), ...ls(26), ...ic(0), ...ls(27),
    // For sz <= 32, use v128 SIMD 16-row diff mask; else scalar ryStart..ryEnd
    ...lg(11), ...ic(32), 0x4c,
    0x04, 0x40,
      // yMask16 in local 31 = ((1 << ryEnd) - 1) ^ ((1 << ryStart) - 1)
      ...ic(1), ...lg(16), 0x74, ...ic(1), 0x6b, ...ic(1), ...lg(15), 0x74, ...ic(1), 0x6b, 0x73, ...ls(31),
      // base32 = maskPtr + 65536 + (spriteId << 8) + ((tileY0 - top + 16) << 2) -> local 25
      ...lg(6), 0x28, 0x02, 0x24, ...ic(65536), 0x6a, ...lg(3), ...ic(8), 0x74, 0x6a,
      ...lg(14), ...lg(12), 0x6b, ...ic(16), 0x6a, ...ic(2), 0x74, 0x6a, ...ls(25),
      ...lg(25), 0xfd, 0x00, 0x02, 0, ...ls(37),
      ...lg(25), 0xfd, 0x00, 0x02, 16, ...ls(38),
      ...lg(25), 0xfd, 0x00, 0x02, 32, ...ls(39),
      ...lg(25), 0xfd, 0x00, 0x02, 48, ...ls(40),
      ...lg(17), ...ic(0), 0x4e,
      0x04, 0x40,
        ...lg(37), ...lg(17), 0xfd, 0xad, 0x01, ...ls(37),
        ...lg(38), ...lg(17), 0xfd, 0xad, 0x01, ...ls(38),
        ...lg(39), ...lg(17), 0xfd, 0xad, 0x01, ...ls(39),
        ...lg(40), ...lg(17), 0xfd, 0xad, 0x01, ...ls(40),
      0x05,
        ...ic(0), ...lg(17), 0x6b, ...ls(25),
        ...lg(37), ...lg(25), 0xfd, 0xab, 0x01, ...ls(37),
        ...lg(38), ...lg(25), 0xfd, 0xab, 0x01, ...ls(38),
        ...lg(39), ...lg(25), 0xfd, 0xab, 0x01, ...ls(39),
        ...lg(40), ...lg(25), 0xfd, 0xab, 0x01, ...ls(40),
      0x0b,
      ...lg(7), 0xfd, 0x11, ...ls(43), // vMask16 = i32x4.splat(xMask16)
      ...vc32(0, 0, 0, 0), ...ls(44), // vZero
      ...lg(37), ...lg(43), 0xfd, 0x4e, ...lg(38), ...lg(43), 0xfd, 0x4e, 0xfd, 0x86, 0x01, ...ls(37), // rmLo
      ...lg(39), ...lg(43), 0xfd, 0x4e, ...lg(40), ...lg(43), 0xfd, 0x4e, 0xfd, 0x86, 0x01, ...ls(38), // rmHi
      ...lg(28), 0xfd, 0x00, 0x02, 0, ...ls(41),  // tcLo
      ...lg(28), 0xfd, 0x00, 0x02, 16, ...ls(42), // tcHi
      ...lg(37), ...lg(41), 0xfd, 0x4f, ...ls(39), // diffLo = rmLo & ~tcLo
      ...lg(38), ...lg(42), 0xfd, 0x4f, ...ls(40), // diffHi = rmHi & ~tcHi
      // nz16 = (bitmask(diffLo != 0) | (bitmask(diffHi != 0) << 8)) & yMask16 -> local 19
      ...lg(39), ...lg(44), 0xfd, 0x2e, 0xfd, 0x84, 0x01,
      ...lg(40), ...lg(44), 0xfd, 0x2e, 0xfd, 0x84, 0x01, ...ic(8), 0x74, 0x72, ...lg(31), 0x71, ...lt(19),
      0x04, 0x40,
        ...lg(39), 0xfd, 0x1d, 0, ...ls(33),
        ...lg(39), 0xfd, 0x1d, 1, ...ls(34),
        ...lg(40), 0xfd, 0x1d, 0, ...ls(35),
        ...lg(40), 0xfd, 0x1d, 1, ...ls(36),
        0x03, 0x40,
          ...lg(19), 0x68, ...ls(18), // ry = ctz(nz16)
          ...lg(19), ...lg(19), ...ic(1), 0x6b, 0x71, ...ls(19),
          ...lg(18), ...ic(8), 0x48,
          0x04, 0x7e,
            ...lg(18), ...ic(4), 0x48, 0x04, 0x7e, ...lg(33), 0x05, ...lg(34), 0x0b,
          0x05,
            ...lg(18), ...ic(12), 0x48, 0x04, 0x7e, ...lg(35), 0x05, ...lg(36), 0x0b,
          0x0b,
          ...lg(18), ...ic(3), 0x71, ...ic(4), 0x74, 0xad, 0x88, 0xa7, ...ic(0xffff), 0x71, ...ls(20),
          ...emitRowDiffWrite(),
          ...lg(19), 0x0d, 0,
        0x0b,
      0x0b,
    0x05,
      // Scalar fallback for sz > 32 (48x48 and 64x64): for (ry = ryStart; ry < ryEnd; ry++)
      ...lg(15), ...ls(18),
      0x02, 0x40, 0x03, 0x40,
        ...lg(18), ...lg(16), 0x4e, 0x0d, 1,
        ...lg(28), ...lg(18), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...lt(19),
        ...ic(0xffff), 0x73, ...lg(7), 0x71,
        0x04, 0x40,
          // sy = tileY0 + ry - top -> param 4
          ...lg(14), ...lg(18), 0x6a, ...lg(12), 0x6b, ...ls(4),
          ...lg(2), ...lg(4), ...ic(3), 0x74, 0x6a, 0x29, 0x03, 0x00, ...ls(32),
          ...lg(17), ...ic(0), 0x4e,
          0x04, 0x7f, ...lg(32), ...lg(17), 0xad, 0x88, 0xa7,
          0x05, ...lg(32), ...ic(0), ...lg(17), 0x6b, 0xad, 0x86, 0xa7, 0x0b,
          ...ic(0xffff), 0x71,
          ...lg(19), ...ic(0xffff), 0x73, 0x71, ...lt(20),
          0x04, 0x40,
            ...emitRowDiffWrite(),
          0x0b,
        0x0b,
        ...lg(18), ...ic(1), 0x6a, ...ls(18), 0x0c, 0,
      0x0b, 0x0b,
    0x0b,
    ...lg(26), ...ic(0), 0x4a,
    0x04, 0x40,
      ...lg(6), 0x28, 0x02, 0x2c, ...lg(5), ...ic(1), 0x74, 0x6a, ...lt(31),
      ...lg(31), 0x2f, 0x01, 0x00, ...lg(26), 0x6b, 0x3b, 0x01, 0x00,
      ...lg(6), ...lg(6), 0x28, 0x02, 0x78, ...lg(26), 0x6b, 0x36, 0x02, 0x78,
    0x0b,
    ...lg(27),
    0x0b,
  ];
}

// Helper 4 (fnBase + 8): isTileRockDup(ix, iy, sc, f0, t, metaPtr) -> i32 (0=new, 1=dup)
// Params 0..5 (all i32).
function buildIsTileRockDupBody() {
  // Locals 6..10 (5 i32), 11 (1 i64)
  return [
    2,
    5, 0x7f,
    1, 0x7e,
    ...lg(0), ...ic(64), 0x6a, ...lt(6),
    ...lg(1), ...ic(64), 0x6a, ...lt(7),
    0x72, ...ic(-1024), 0x71, 0x45,
    0x04, 0x40,
      ...lg(2), ...ic(25), 0x74,
      ...lg(3), ...ic(20), 0x74, 0x72,
      ...lg(6), ...ic(10), 0x74, 0x72,
      ...lg(7), 0x72, ...ls(8), // key27
      // Check global seen (read-only)
      ...lg(5), 0x28, 0x02, 0x4c, ...lt(9), ...ic(0), 0x47,
      0x04, 0x40,
        ...lg(9), ...lg(8), ...ic(2654435761 | 0), 0x6c, ...ic(15), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
        ...lg(5), 0x28, 0x02, 0x60, ...ic(27), 0x74, ...lg(8), 0x72, 0x46,
        0x04, 0x40, ...ic(1), 0x0f, 0x0b,
      0x0b,
      // Check per-tile seen64
      ...lg(5), 0x28, 0x02, 0x64, ...lt(9), ...ic(0), 0x47,
      0x04, 0x40,
        ...lg(5), 0x28, 0x02, 0x68, ...lg(4), 0x6a, 0xad, ...ic(32), 0xad, 0x86,
        ...lg(8), 0xad, 0x84, ...ls(11), // tag64
        ...lg(9), ...lg(8), ...ic(2654435761 | 0), 0x6c, ...ic(23), 0x76, ...ic(3), 0x74, 0x6a, ...lt(10),
        0x29, 0x03, 0x00, ...lg(11), 0x51,
        0x04, 0x40, ...ic(1), 0x0f, 0x0b,
        ...lg(10), ...lg(11), 0x37, 0x03, 0x00,
      0x0b,
    0x0b,
    ...ic(0),
    0x0b,
  ];
}

// Exported 3 (fnBase + 7): rasterizeRocksTile32Wasm(pPtr, xPtr, yPtr, vxPtr, vyPtr, epCount, len, metaPtr) -> uncovTotal
function buildRasterizeRocksTile32Body(fnBase) {
  // Helper to emit a call to blitSpriteTiles(ix, iy, sc, f0) using locals 12..17 & metaPtr
  const callBlit = (ixExpr, iyExpr, scExpr, f0Expr) => [
    ...ixExpr, ...iyExpr, ...scExpr, ...f0Expr,
    ...lg(12), ...lg(13), ...lg(14), ...lg(15), ...lg(16), ...lg(17), ...lg(7),
    0x10, fnBase + 0,
  ];
  const emitLoadPairF64x2 = (ptrLoc, offLoc) => [
    ...lg(63),
    0x04, 0x7b,
      ...lg(ptrLoc), ...lg(offLoc), 0x6a, 0xfd, 0x5d, 0x02, 0x00, 0xfd, 0x5f, 0x01,
    0x05,
      ...lg(ptrLoc), ...lg(offLoc), 0x6a, 0xfd, 0x00, 0x03, 0x00,
    0x0b,
  ];
  // Locals: 8..37 (30 i32), 38..42 (5 f64), 43..56 (14 v128), 57..62 (6 f32), 63 (1 i32: isDenseF32)
  return [
    5,
    30, 0x7f,
    5, 0x7c,
    14, 0x7b,
    6, 0x7d,
    1, 0x7f,
    ...lg(7), 0x28, 0x02, 0x00, ...ls(8),   // dt
    ...lg(7), 0x28, 0x02, 0x04, ...ls(9),   // hotBitsPtr
    ...lg(7), 0x28, 0x02, 0x08, ...ls(10),  // slabStartPtr
    ...lg(7), 0x28, 0x02, 0x0c, ...ls(11),  // bucketPtr
    ...lg(7), 0x28, 0x02, 0x1c, ...ls(12),  // fbPtr
    ...lg(7), 0x28, 0x02, 0x20, ...ls(13),  // pixPtr
    ...lg(7), 0x28, 0x02, 0x24, ...ls(14),  // maskPtr
    ...lg(7), 0x28, 0x02, 0x28, ...ls(15),  // tcPtr
    ...lg(7), 0x28, 0x02, 0x2c, ...ls(16),  // tuPtr
    ...lg(7), 0x28, 0x02, 0x30, ...ls(17),  // taPtr
    ...lg(7), 0x28, 0x02, 0xf4, 0x01, ...ls(63), // isDenseF32 (metaPtr[61])
    ...lg(7), ...ic(0), 0x36, 0x02, 0x74,      // drawnInPhase1 = 0
    ...lg(7), ...ic(200000), 0x36, 0x02, 0x78, // uncovTotal = 200000
    ...lg(7), ...ic(0), 0x36, 0x02, 0x7c,      // activeTileCount = 0
    ...lg(7), ...ic(0), 0x36, 0x02, 0xac, 0x01, // row0PreMarked = 0 (offset 172 = 0xac, metaPtr[43])
    // Clear fbPtr (200000 bytes = 12500 x 16 bytes) and tcPtr (25600 bytes = 1600 x 16 bytes) with v128(0)
    ...vc32(0, 0, 0, 0), ...ls(56),
    ...ic(0), ...ls(18),
    0x03, 0x40,
      ...lg(12), ...lg(18), 0x6a, ...lg(56), 0xfd, 0x0b, 0x04, 0x00,
      ...lg(18), ...ic(16), 0x6a, ...lt(18), ...ic(200000), 0x48, 0x0d, 0,
    0x0b,
    ...ic(0), ...ls(18),
    0x03, 0x40,
      ...lg(15), ...lg(18), 0x6a, ...lg(56), 0xfd, 0x0b, 0x04, 0x00,
      ...lg(18), ...ic(16), 0x6a, ...lt(18), ...ic(25600), 0x48, 0x0d, 0,
    0x0b,
    // Init tuPtr[0..799]=256, taPtr[0..799]=0, and tx=31 edge tiles tu=64, tc=0xfff0
    ...ic(0), ...ls(29),
    0x03, 0x40,
      ...lg(16), ...lg(29), ...ic(1), 0x74, 0x6a, ...ic(256), 0x3b, 0x01, 0x00,
      ...lg(17), ...lg(29), 0x6a, ...ic(0), 0x3a, 0x00, 0x00,
      ...lg(29), ...ic(1), 0x6a, ...lt(29), ...ic(TILE32_CELLS), 0x48, 0x0d, 0,
    0x0b,
    ...ic(0), ...ls(24), // ty=0..24 for tx=31
    0x03, 0x40,
      ...lg(24), ...ic(5), 0x74, ...ic(31), 0x6a, ...ls(29),
      ...lg(16), ...lg(29), ...ic(1), 0x74, 0x6a, ...ic(64), 0x3b, 0x01, 0x00,
      ...ic(0), ...ls(18),
      0x03, 0x40,
        ...lg(15), ...lg(29), ...ic(5), 0x74, 0x6a, ...lg(18), ...ic(1), 0x74, 0x6a, ...ic(0xfff0), 0x3b, 0x01, 0x00,
        ...lg(18), ...ic(1), 0x6a, ...lt(18), ...ic(16), 0x48, 0x0d, 0,
      0x0b,
      ...lg(24), ...ic(1), 0x6a, ...lt(24), ...ic(25), 0x48, 0x0d, 0,
    0x0b,
    // 1. hotTail: i = len - 1 down to epCount
    ...lg(6), ...ic(1), 0x6b, ...ls(18),
    0x02, 0x40, 0x03, 0x40,
      ...lg(18), ...lg(5), 0x48, 0x0d, 1,
      ...lg(0), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
      ...ic(0), 0x4e,
      0x04, 0x40,
        ...callBlit(
          [...lg(19), ...ic(10), 0x76, ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b],
          [...lg(19), ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b],
          [...lg(19), ...ic(20), 0x76, ...ic(3), 0x71],
          [...lg(19), ...ic(22), 0x76, ...ic(31), 0x71]
        ),
        0x1a, // drop return value in hotTail
        ...lg(7), 0x28, 0x02, 0x78, 0x45, 0x04, 0x40, ...ic(0), 0x0f, 0x0b,
      0x0b,
      ...lg(18), ...ic(1), 0x6b, ...ls(18), 0x0c, 0,
    0x0b, 0x0b,
    // If epCount <= 0, return uncovTotal
    ...lg(5), ...ic(0), 0x4c,
    0x04, 0x40, ...lg(7), 0x28, 0x02, 0x78, 0x0f, 0x0b,
    // Pre-mark row y=0 (tiles t=0..31, row 0) as covered if dt > 0 AND no hotInEpoch rock has top <= 0:
    // For any non-hot epoch rock with dt > 0, wrapCpuY yields y - sz >= -0.5 => iy >= sz => top = iy - sz + 1 >= 1,
    // so non-hot rocks can NEVER touch screen row y = 0!
    ...lg(8), ...ic(0), 0x4a,
    0x04, 0x40,
      ...ic(0), ...ls(25), // anyHotRow0 = 0
      ...lg(7), 0x28, 0x02, 0x18, ...ls(30), // hotInCount
      ...ic(0), ...ls(36),
      0x02, 0x40, 0x03, 0x40,
        ...lg(36), ...lg(30), 0x4e, 0x0d, 1,
        ...lg(7), 0x28, 0x02, 0x14, ...lg(36), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(18),
        ...lg(0), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
        ...ic(0), 0x4e,
        0x04, 0x40,
          ...lg(19), ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b,
          ...ic(0x40302018), ...lg(19), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71,
          0x6b, ...ic(1), 0x6a, ...ic(0), 0x4c,
          0x04, 0x40, ...ic(1), ...ls(25), 0x0c, 3, 0x0b,
        0x0b,
        ...lg(36), ...ic(1), 0x6a, ...ls(36), 0x0c, 0,
      0x0b, 0x0b,
      ...lg(25), 0x45,
      0x04, 0x40,
        ...ic(0), ...ls(29), // t = 0..31
        0x03, 0x40,
          ...lg(15), ...lg(29), ...ic(5), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ic(0xffff), 0x73, ...lt(35), // uncov bits in row 0
          0x04, 0x40,
            ...lg(15), ...lg(29), ...ic(5), 0x74, 0x6a, ...ic(0xffff), 0x3b, 0x01, 0x00,
            ...lg(35), 0x69, ...ls(35), // popcnt
            ...lg(16), ...lg(29), ...ic(1), 0x74, 0x6a, ...lt(37),
            ...lg(37), 0x2f, 0x01, 0x00, ...lg(35), 0x6b, 0x3b, 0x01, 0x00,
            ...lg(7), ...lg(7), 0x28, 0x02, 0x78, ...lg(35), 0x6b, 0x36, 0x02, 0x78,
            ...lg(7), ...lg(7), 0x28, 0x02, 0xac, 0x01, ...lg(35), 0x6a, 0x36, 0x02, 0xac, 0x01,
          0x0b,
          ...lg(29), ...ic(1), 0x6a, ...lt(29), ...ic(32), 0x48, 0x0d, 0,
        0x0b,
        ...lg(7), 0x28, 0x02, 0x78, 0x45, 0x04, 0x40, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x0f, 0x0b,
      0x0b,
    0x0b,
    // 2. Compute tileActive[0..799] from nonEmptyMask + hotInEpoch
    // f64 clampPad = max(32.0, maxHalf * 2.0 + 2.0) -> local 39; maxDrift+maxHalf -> local 40
    ...lg(7), 0x2b, 0x03, 0x58, ...ls(41), // maxHalf
    ...lg(41), ...fc(2.0), 0xa2, ...fc(2.0), 0xa0, ...fc(32.0), 0xa5, ...ls(39),
    ...fc(48.0), ...lg(41), 0xa0, ...lg(7), 0x2b, 0x03, 0x50, 0xa0, ...fc(2.0), 0xa0, ...ls(40),
    ...ic(0), ...ls(29),
    0x02, 0x40, 0x03, 0x40,
      ...lg(29), ...ic(TILE32_CELLS), 0x4e, 0x0d, 1,
      ...lg(16), ...lg(29), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...lt(37),
      0x04, 0x40,
        // Fast path: full tile (tu===256) skips 16-row tcPtr scan, keeps filterCandCellsAABB so TrueVoid tiles prune cleanly
        ...lg(37), ...ic(256), 0x46,
        0x04, 0x40,
          ...lg(29), ...ic(31), 0x71, ...ic(4), 0x74, 0xb7, ...fc(8.0), 0xa0, ...ls(42),
          ...lg(29), ...ic(5), 0x76, ...ic(4), 0x74, 0xb7, ...fc(8.0), 0xa0, ...ls(38),
          ...lg(7), 0x28, 0x02, 0x40,
          ...lg(7), 0x28, 0x02, 0x10,
          ...lg(7), 0x28, 0x02, 0x3c,
          ...lg(42), ...lg(38),
          ...lg(40), ...fc(8.0), 0xa0, ...lg(39),
          0x10, fnBase + 1, ...lt(25),
          ...ic(0), 0x4a, ...lg(7), 0x28, 0x02, 0x6c, ...lt(36), ...ic(0), 0x47, 0x71,
          0x04, 0x40,
            ...lg(7), 0x28, 0x02, 0x3c, ...lg(25), ...lg(36), ...lg(8), ...lg(42), ...lg(38), ...fc(12.0),
            0x10, fnBase + 9, ...ls(25),
          0x0b,
        0x05,
          // Compute tight uncovered [ux0, uy0, ux1, uy1] in locals 31..34 for partially covered tile 29 (tx=31 / row0 / hotTail)
          ...ic(16), ...ls(31), ...ic(16), ...ls(32), ...ic(0), ...ls(33), ...ic(0), ...ls(34),
          ...ic(0), ...ls(35),
          0x03, 0x40,
            ...lg(15), ...lg(29), ...ic(5), 0x74, 0x6a, ...lg(35), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ic(0xffff), 0x73, ...lt(37),
            0x04, 0x40,
              ...lg(35), ...lg(32), 0x48, 0x04, 0x40, ...lg(35), ...ls(32), 0x0b,
              ...lg(35), ...ic(1), 0x6a, ...lt(19), ...lg(34), 0x4a, 0x04, 0x40, ...lg(19), ...ls(34), 0x0b,
              ...lg(37), 0x68, ...lt(19), ...lg(31), 0x48, 0x04, 0x40, ...lg(19), ...ls(31), 0x0b,
              ...ic(32), ...lg(37), 0x67, 0x6b, ...lt(19), ...lg(33), 0x4a, 0x04, 0x40, ...lg(19), ...ls(33), 0x0b,
            0x0b,
            ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(16), 0x48, 0x0d, 0,
          0x0b,
          ...lg(29), ...ic(31), 0x71, ...ic(4), 0x74, 0xb7, ...lg(31), ...lg(33), 0x6a, 0xb7, ...fc(0.5), 0xa2, 0xa0, ...ls(42),
          ...lg(29), ...ic(5), 0x76, ...ic(4), 0x74, 0xb7, ...lg(32), ...lg(34), 0x6a, 0xb7, ...fc(0.5), 0xa2, 0xa0, ...ls(38),
          ...lg(33), ...lg(31), 0x6b, ...ls(36), ...lg(34), ...lg(32), 0x6b, ...ls(37),
          ...lg(36), ...lg(37), 0x4a, 0x04, 0x7f, ...lg(36), 0x05, ...lg(37), 0x0b,
          0xb7, ...fc(0.5), 0xa2, ...ls(41), // halfMax in 41
          ...lg(7), 0x28, 0x02, 0x40, // queryMaskPtr
          ...lg(7), 0x28, 0x02, 0x10, // nonEmptyPtr
          ...lg(7), 0x28, 0x02, 0x3c, // candCellsPtr
          ...lg(42), ...lg(38),
          ...lg(40), ...lg(41), 0xa0, ...lg(39),
          0x10, fnBase + 1, ...lt(25),
          ...ic(0), 0x4a, ...lg(7), 0x28, 0x02, 0x6c, ...lt(36), ...ic(0), 0x47, 0x71,
          0x04, 0x40,
            ...lg(7), 0x28, 0x02, 0x3c, ...lg(25), ...lg(36), ...lg(8), ...lg(42), ...lg(38), ...lg(41), ...fc(4.0), 0xa0,
            0x10, fnBase + 9, ...ls(25),
          0x0b,
        0x0b,
        ...lg(25),
        0x04, 0x40,
          ...lg(17), ...lg(29), 0x6a, ...ic(1), 0x3a, 0x00, 0x00,
          ...lg(7), ...lg(7), 0x28, 0x02, 0x7c, ...ic(1), 0x6a, 0x36, 0x02, 0x7c,
        0x0b,
      0x0b,
      ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
    0x0b, 0x0b,
    // Mark tiles overlapping hotInEpoch rocks as active too, and track hotSlabMask in metaPtr[45] (0xb4)
    ...lg(7), ...ic(0), 0x36, 0x02, 0xb4, 0x01,
    ...lg(7), 0x28, 0x02, 0x18, ...ls(30), // hotInCount in 30
    ...ic(0), ...ls(36),
    0x02, 0x40, 0x03, 0x40,
      ...lg(36), ...lg(30), 0x4e, 0x0d, 1,
      ...lg(7), 0x28, 0x02, 0x14, ...lg(36), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(18),
      ...lg(0), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
      ...ic(0), 0x4e,
      0x04, 0x40,
        ...lg(19), ...ic(10), 0x76, ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(20),
        ...lg(19), ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(21),
        ...ic(0x40302018), ...lg(19), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(22), // sz in 22
        ...lg(21), ...lg(22), 0x6b, ...ic(1), 0x6a, ...ls(23), // top in 23
        ...lg(20), ...ic(500), 0x48, ...lg(21), ...ic(0), 0x4e, 0x71,
        ...lg(20), ...lg(22), 0x6a, ...ic(0), 0x4a, 0x71, ...lg(23), ...ic(400), 0x48, 0x71,
        0x04, 0x40,
          ...lg(20), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(20), 0x0b, ...ic(4), 0x75, ...ls(31), // tx0
          ...lg(20), ...lg(22), 0x6a, ...lt(33), ...ic(500), 0x4a, 0x04, 0x7f, ...ic(500), 0x05, ...lg(33), 0x0b, ...ic(1), 0x6b, ...ic(4), 0x75, ...ls(33), // tx1
          ...lg(23), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(23), 0x0b, ...ic(4), 0x75, ...ls(32), // ty0
          ...lg(21), ...ic(1), 0x6a, ...lt(34), ...ic(400), 0x4a, 0x04, 0x7f, ...ic(400), 0x05, ...lg(34), 0x0b, ...ic(1), 0x6b, ...ic(4), 0x75, ...ls(34), // ty1
          ...lg(32), ...ls(24),
          0x02, 0x40, 0x03, 0x40,
            ...lg(24), ...lg(34), 0x4a, 0x0d, 1,
            ...lg(31), ...ls(35),
            0x02, 0x40, 0x03, 0x40,
              ...lg(35), ...lg(33), 0x4a, 0x0d, 1,
              ...lg(24), ...ic(5), 0x74, ...lg(35), 0x6a, ...ls(29),
              ...lg(16), ...lg(29), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ic(0), 0x4a,
              0x04, 0x40,
                ...lg(18), 0xad, ...lc64(32), 0x7e, ...lg(5), 0xad, 0x80, 0xa7, ...ls(19),
                ...lg(7), ...lg(7), 0x28, 0x02, 0xb4, 0x01, ...ic(1), ...lg(19), 0x74, 0x72, 0x36, 0x02, 0xb4, 0x01,
                ...lg(17), ...lg(29), 0x6a, 0x2d, 0x00, 0x00, 0x45,
                0x04, 0x40,
                  ...lg(17), ...lg(29), 0x6a, ...ic(1), 0x3a, 0x00, 0x00,
                  ...lg(7), ...lg(7), 0x28, 0x02, 0x7c, ...ic(1), 0x6a, 0x36, 0x02, 0x7c,
                0x0b,
              0x0b,
              ...lg(35), ...ic(1), 0x6a, ...ls(35), 0x0c, 0,
            0x0b, 0x0b,
            ...lg(24), ...ic(1), 0x6a, ...ls(24), 0x0c, 0,
          0x0b, 0x0b,
        0x0b,
      0x0b,
      ...lg(36), ...ic(1), 0x6a, ...ls(36), 0x0c, 0,
    0x0b, 0x0b,
    ...lg(7), 0x28, 0x02, 0x7c, 0x45,
    0x04, 0x40, ...lg(7), 0x28, 0x02, 0x78, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x6a, 0x0f, 0x0b,
    // Init SIMD constants for Phase 1
    ...lg(8), 0xb7, ...lt(38), 0xfd, 0x14, ...ls(43),
    ...vc64(500.0, 500.0), ...ls(44),
    ...vc64(400.0, 400.0), ...ls(45),
    ...vc64(-0.5, -0.5), ...ls(46),
    ...vc64(499.5, 499.5), ...ls(47),
    ...vc64(128.5, 128.5), ...ls(49),
    ...vc64(-500.0, -500.0), ...ls(54),
    ...vc64(-400.0, -400.0), ...ls(55),
    ...ic(-1), ...ls(28), // curSlab = -1
    ...ic(0), ...ls(27),
    // Init activeRowMask (local 33), activeColMask (local 34), prevTilesLeft (local 30), queryMask[0..24] from tileActive[]!
    ...ic(0), ...ls(33),
    ...ic(0), ...ls(34),
    ...lg(7), 0x28, 0x02, 0x7c, ...ls(30),
    ...ic(0), ...ls(29),
    0x03, 0x40,
      ...ic(0), ...ls(35), ...ic(0), ...ls(36),
      0x03, 0x40,
        ...lg(17), ...lg(29), ...ic(5), 0x74, ...lg(35), 0x6a, 0x6a, 0x2d, 0x00, 0x00,
        0x04, 0x40,
          ...lg(36), ...ic(1), ...lg(35), 0x74, 0x72, ...ls(36),
        0x0b,
        ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(32), 0x48, 0x0d, 0,
      0x0b,
      ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, ...lg(36), 0x36, 0x02, 0x00,
      ...lg(36),
      0x04, 0x40,
        ...lg(33), ...ic(1), ...lg(29), 0x74, 0x72, ...ls(33),
        ...lg(34), ...lg(36), 0x72, ...ls(34),
      0x0b,
      ...lg(29), ...ic(1), 0x6a, ...lt(29), ...ic(25), 0x48, 0x0d, 0,
    0x0b,
    // 3. Phase 1: Slab-by-slab SIMD backward sweep (s = 31 down to 0)
    ...ic(TILE32_SLABS - 1), ...ls(24),
    0x02, 0x40, // block phase1_exit (break out to Phase 2)
      0x02, 0x40, 0x03, 0x40, // slab loop
        ...lg(24), ...ic(0), 0x48, 0x0d, 1,
        ...lg(24), 0xad, ...lg(5), 0xad, 0x7e, ...lc64(32), 0x80, 0xa7, ...ls(25), // sStart
        ...lg(24), ...ic(31), 0x46,
        0x04, 0x7f, ...lg(5),
        0x05, ...lg(24), ...ic(1), 0x6a, 0xad, ...lg(5), 0xad, 0x7e, ...lc64(32), 0x80, 0xa7, 0x0b,
        ...ls(26), // sEnd
        ...lg(26), ...ic(1), 0x6b, ...ls(18), // i = sEnd - 1
        0x02, 0x40, 0x03, 0x40, // rock loop
          ...lg(18), ...lg(25), 0x48, 0x0d, 1,
        // Mid-slab / periodic check (every 4096 rocks; (i & 4094) == 0 handles both odd SIMD-pair and even scalar steps):
          ...lg(18), ...ic(4094), 0x71, 0x45,
          0x04, 0x40,
            ...lg(7), 0x28, 0x02, 0x7c, ...lt(35), ...lg(30), 0x47,
            0x04, 0x40,
              ...lg(35), ...ls(30),
              ...ic(0), ...ls(33), ...ic(0), ...ls(34),
              ...ic(0), ...ls(29),
              0x03, 0x40,
                ...ic(0), ...ls(35), ...ic(0), ...ls(36),
                0x03, 0x40,
                  ...lg(17), ...lg(29), ...ic(5), 0x74, ...lg(35), 0x6a, 0x6a, 0x2d, 0x00, 0x00,
                  0x04, 0x40,
                    ...lg(36), ...ic(1), ...lg(35), 0x74, 0x72, ...ls(36),
                  0x0b,
                  ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(32), 0x48, 0x0d, 0,
                0x0b,
                ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, ...lg(36), 0x36, 0x02, 0x00,
                ...lg(36),
                0x04, 0x40,
                  ...lg(33), ...ic(1), ...lg(29), 0x74, 0x72, ...ls(33),
                  ...lg(34), ...lg(36), 0x72, ...ls(34),
                0x0b,
                ...lg(29), ...ic(1), 0x6a, ...lt(29), ...ic(25), 0x48, 0x0d, 0,
              0x0b,
            0x0b,
            ...lg(18), ...ic(65536), 0x4a,
            ...lg(7), 0x28, 0x02, 0x74, ...ic(256), 0x4e, 0x71,
            ...lg(7), 0x28, 0x02, 0x7c, ...ic(4), 0x4c, 0x71,
            ...lg(7), 0x28, 0x02, 0x78, ...ic(256), 0x4c, 0x71,
            0x04, 0x40,
              ...lg(24), ...ls(28), ...lg(18), ...ls(27), 0x0c, 6, // br phase1_exit
            0x0b,
          0x0b,
          // SIMD pair fast path when (i & 1) == 1 && i > sStart && dt > 0
          ...lg(18), ...ic(1), 0x71,
          ...lg(18), ...lg(25), 0x4a, 0x71,
          ...lg(8), ...ic(0), 0x4a, 0x71,
          0x04, 0x40,
            ...lg(18), ...ic(1), 0x6b, ...ic(2), 0x74, ...ls(31), // off4Prev
            ...lg(0), ...lg(31), 0x6a, 0x28, 0x02, 0x00, ...ls(32), // p0
            ...lg(0), ...lg(31), 0x6a, 0x28, 0x02, 0x04, ...ls(19), // p1
            ...lg(32), ...lg(19), 0x72, ...ic(0), 0x4e,
            ...lg(9), ...lg(18), ...ic(1), 0x6b, ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
            ...lg(18), ...ic(1), 0x6b, ...ic(31), 0x71, 0x76, ...ic(3), 0x71, 0x45,
            0x71,
            0x04, 0x40,
              ...lg(63), 0x45, 0x04, 0x40, ...lg(31), ...ic(1), 0x74, ...ls(31), 0x0b, // off4 if f32 else off8
              // Compute Y SIMD first so we can skip both rocks if neither hits activeRowMask!
              ...lg(56),
              ...ic(0x40302018), ...lg(32), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, 0xfd, 0x22, 0x00,
              ...ic(0x40302018), ...lg(19), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, 0xfd, 0x22, 0x01,
              ...lg(46), 0xfd, 0xf0, 0x01, ...ls(48),
              ...emitLoadPairF64x2(2, 31),
              ...emitLoadPairF64x2(4, 31),
              ...lg(43), 0xfd, 0xf2, 0x01, 0xfd, 0xf1, 0x01, ...ls(51),
              ...lg(45),
              ...lg(55), ...lg(56), ...lg(51), ...lg(48), ...lg(45), 0xfd, 0xf0, 0x01, 0xfd, 0x4c, 0xfd, 0x52,
              ...lg(51), ...lg(48), 0xfd, 0x49, 0xfd, 0x52,
              ...lg(51), 0xfd, 0xf0, 0x01, ...lg(49), 0xfd, 0xf0, 0x01, 0xfd, 0xfc, 0x01, ...ls(53),
              // iy1 in 21, iy0 in 20, sz1 in 23, sz0 in 22
              ...lg(53), 0xfd, 0x1b, 1, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(21),
              ...lg(53), 0xfd, 0x1b, 0, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(20),
              ...ic(0x40302018), ...lg(19), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(23),
              ...ic(0x40302018), ...lg(32), ...ic(20), 0x76, ...ic(3), 0x71, ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(22),
              // rowHit1 -> local 35, rowHit0 -> local 36
              ...ic(0), ...ls(35),
              ...lg(21), ...ic(0), 0x4e, ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(400), 0x48, 0x71,
              0x04, 0x40,
                ...lg(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(37), // ty0
                ...lg(21), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(21), 0x0b, ...ic(4), 0x75, ...ls(29), // ty1
                ...ic(2), ...lg(29), 0x74, ...ic(1), 0x6b, ...ic(1), ...lg(37), 0x74, ...ic(1), 0x6b, 0x73, ...lg(33), 0x71, ...ls(35),
              0x0b,
              ...ic(0), ...ls(36),
              ...lg(20), ...ic(0), 0x4e, ...lg(20), ...lg(22), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(400), 0x48, 0x71,
              0x04, 0x40,
                ...lg(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(37),
                ...lg(20), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(20), 0x0b, ...ic(4), 0x75, ...ls(29),
                ...ic(2), ...lg(29), 0x74, ...ic(1), 0x6b, ...ic(1), ...lg(37), 0x74, ...ic(1), 0x6b, 0x73, ...lg(33), 0x71, ...ls(36),
              0x0b,
              // If neither rowHit1 nor rowHit0 -> skip X computation and both blits!
              ...lg(35), ...lg(36), 0x72,
              0x04, 0x40,
                ...emitLoadPairF64x2(1, 31),
                ...emitLoadPairF64x2(3, 31),
                ...lg(43), 0xfd, 0xf2, 0x01, 0xfd, 0xf0, 0x01, ...ls(50),
                ...lg(44),
                ...lg(54), ...lg(56), ...lg(50), ...lg(47), 0xfd, 0x4c, 0xfd, 0x52,
                ...lg(50), ...lg(46), 0xfd, 0x49, 0xfd, 0x52,
                ...lg(50), 0xfd, 0xf0, 0x01, ...lg(49), 0xfd, 0xf0, 0x01, 0xfd, 0xfc, 0x01, ...ls(52),
                ...lg(35),
                0x04, 0x40,
                  ...lg(52), 0xfd, 0x1b, 1, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(37), // ix1
                  ...lg(37), ...lg(23), 0x6a, ...ic(1), 0x6b, ...lt(29), ...ic(0), 0x4e, ...lg(37), ...ic(500), 0x48, 0x71,
                  0x04, 0x40,
                    ...lg(37), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(37), 0x0b, ...ic(4), 0x75, ...ls(35), // tx0
                    ...lg(29), ...ic(499), 0x4a, 0x04, 0x7f, ...ic(499), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29), // tx1
                    ...ic(-1), ...ic(31), ...lg(29), 0x6b, 0x76, ...ic(1), ...lg(35), 0x74, ...ic(1), 0x6b, 0x73, ...lt(35), ...lg(34), 0x71,
                    0x04, 0x40,
                      ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29),
                      ...lg(21), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(21), 0x0b, ...ic(4), 0x75, ...ls(26),
                      0x02, 0x40, 0x03, 0x40,
                        ...lg(29), ...lg(26), 0x4a, 0x0d, 1,
                        ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(35), 0x71,
                        0x04, 0x40,
                          ...callBlit(
                            lg(37),
                            lg(21),
                            [...lg(19), ...ic(20), 0x76, ...ic(3), 0x71],
                            [...lg(19), ...ic(22), 0x76, ...ic(31), 0x71, ...lg(19), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(8), 0x6c, 0x6a, ...ic(31), 0x71]
                          ),
                          0x04, 0x40, ...lg(7), ...lg(7), 0x28, 0x02, 0x74, ...ic(1), 0x6a, 0x36, 0x02, 0x74, 0x0b,
                          ...lg(7), 0x28, 0x02, 0x7c, 0x45, 0x04, 0x40, ...lg(7), 0x28, 0x02, 0x78, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x6a, 0x0f, 0x0b,
                          0x0c, 2,
                        0x0b,
                        ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
                      0x0b, 0x0b,
                    0x0b,
                  0x0b,
                0x0b,
                ...lg(36),
                0x04, 0x40,
                  ...lg(52), 0xfd, 0x1b, 0, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(37), // ix0
                  ...lg(37), ...lg(22), 0x6a, ...ic(1), 0x6b, ...lt(29), ...ic(0), 0x4e, ...lg(37), ...ic(500), 0x48, 0x71,
                  0x04, 0x40,
                    ...lg(37), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(37), 0x0b, ...ic(4), 0x75, ...ls(35),
                    ...lg(29), ...ic(499), 0x4a, 0x04, 0x7f, ...ic(499), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29),
                    ...ic(-1), ...ic(31), ...lg(29), 0x6b, 0x76, ...ic(1), ...lg(35), 0x74, ...ic(1), 0x6b, 0x73, ...lt(35), ...lg(34), 0x71,
                    0x04, 0x40,
                      ...lg(20), ...lg(22), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29),
                      ...lg(20), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(20), 0x0b, ...ic(4), 0x75, ...ls(26),
                      0x02, 0x40, 0x03, 0x40,
                        ...lg(29), ...lg(26), 0x4a, 0x0d, 1,
                        ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(35), 0x71,
                        0x04, 0x40,
                          ...callBlit(
                            lg(37),
                            lg(20),
                            [...lg(32), ...ic(20), 0x76, ...ic(3), 0x71],
                            [...lg(32), ...ic(22), 0x76, ...ic(31), 0x71, ...lg(32), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(8), 0x6c, 0x6a, ...ic(31), 0x71]
                          ),
                          0x04, 0x40, ...lg(7), ...lg(7), 0x28, 0x02, 0x74, ...ic(1), 0x6a, 0x36, 0x02, 0x74, 0x0b,
                          ...lg(7), 0x28, 0x02, 0x7c, 0x45, 0x04, 0x40, ...lg(7), 0x28, 0x02, 0x78, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x6a, 0x0f, 0x0b,
                          0x0c, 2,
                        0x0b,
                        ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
                      0x0b, 0x0b,
                    0x0b,
                  0x0b,
                0x0b,
              0x0b,
              ...lg(18), ...ic(2), 0x6b, ...ls(18), 0x0c, 2,
            0x0b,
          0x0b,
          // Scalar single rock i
          ...lg(0), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
          ...ic(0), 0x4e,
          0x04, 0x40,
            ...lg(19), ...ic(20), 0x76, ...ic(3), 0x71, ...ls(22),
            ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(23), // sz in 23
            ...lg(8), ...ic(0), 0x4a,
            ...lg(9), ...lg(18), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
            ...ic(1), ...lg(18), ...ic(31), 0x71, 0x74, 0x71, 0x45,
            0x71,
            0x04, 0x40,
              ...lg(23), 0xb7, ...ls(41), // sz as f64
              ...emitLoadCoordF64(2, 18), ...emitLoadCoordF64(4, 18), ...lg(38), 0xa2, 0xa1, ...lt(40),
              ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa0, ...ls(40),
              0x05, ...lg(42), ...fc(399.5), 0x66, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa1, ...ls(40), 0x0b, 0x0b,
              ...lg(40), ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, ...lg(42), ...fc(399.5), 0x66, 0x72,
              0x04, 0x40, ...lg(40), ...lg(42), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(40), 0x0b,
              ...lg(40), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(21), // iy
              // Check activeRowMask BEFORE computing X!
              ...lg(21), ...ic(0), 0x4e, ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(400), 0x48, 0x71,
              0x04, 0x40,
                ...lg(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(37),
                ...lg(21), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(21), 0x0b, ...ic(4), 0x75, ...ls(29),
                ...ic(2), ...lg(29), 0x74, ...ic(1), 0x6b, ...ic(1), ...lg(37), 0x74, ...ic(1), 0x6b, 0x73, ...lg(33), 0x71,
                0x04, 0x40,
                  ...emitLoadCoordF64(1, 18), ...emitLoadCoordF64(3, 18), ...lg(38), 0xa2, 0xa0, ...lt(39),
                  ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa0, ...ls(39),
                  0x05, ...lg(39), ...fc(499.5), 0x66, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa1, ...ls(39), 0x0b, 0x0b,
                  ...lg(39), ...fc(-0.5), 0x63, ...lg(39), ...fc(499.5), 0x66, 0x72,
                  0x04, 0x40, ...lg(39), ...lg(39), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(39), 0x0b,
                  ...lg(39), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(20), // ix
                  ...lg(20), ...lg(23), 0x6a, ...ic(1), 0x6b, ...lt(29), ...ic(0), 0x4e, ...lg(20), ...ic(500), 0x48, 0x71,
                  0x04, 0x40,
                    ...lg(20), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(20), 0x0b, ...ic(4), 0x75, ...ls(35),
                    ...lg(29), ...ic(499), 0x4a, 0x04, 0x7f, ...ic(499), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29),
                    ...ic(-1), ...ic(31), ...lg(29), 0x6b, 0x76, ...ic(1), ...lg(35), 0x74, ...ic(1), 0x6b, 0x73, ...lt(35), ...lg(34), 0x71,
                    0x04, 0x40,
                      ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29),
                      ...lg(21), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(21), 0x0b, ...ic(4), 0x75, ...ls(31),
                      0x02, 0x40, 0x03, 0x40,
                        ...lg(29), ...lg(31), 0x4a, 0x0d, 1,
                        ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(35), 0x71,
                        0x04, 0x40,
                          ...lg(19), ...ic(22), 0x76, ...ic(31), 0x71, ...lg(19), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(8), 0x6c, 0x6a, ...ic(31), 0x71, ...ls(36),
                          ...callBlit(lg(20), lg(21), lg(22), lg(36)),
                          0x04, 0x40, ...lg(7), ...lg(7), 0x28, 0x02, 0x74, ...ic(1), 0x6a, 0x36, 0x02, 0x74, 0x0b,
                          ...lg(7), 0x28, 0x02, 0x7c, 0x45, 0x04, 0x40, ...lg(7), 0x28, 0x02, 0x78, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x6a, 0x0f, 0x0b,
                          0x0c, 2,
                        0x0b,
                        ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
                      0x0b, 0x0b,
                    0x0b,
                  0x0b,
                0x0b,
              0x0b,
            0x05,
              ...lg(19), ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(21),
              ...lg(21), ...ic(0), 0x4e, ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(400), 0x48, 0x71,
              0x04, 0x40,
                ...lg(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(37),
                ...lg(21), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(21), 0x0b, ...ic(4), 0x75, ...ls(29),
                ...ic(2), ...lg(29), 0x74, ...ic(1), 0x6b, ...ic(1), ...lg(37), 0x74, ...ic(1), 0x6b, 0x73, ...lg(33), 0x71,
                0x04, 0x40,
                  ...lg(19), ...ic(10), 0x76, ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(20),
                  ...lg(20), ...lg(23), 0x6a, ...ic(1), 0x6b, ...lt(29), ...ic(0), 0x4e, ...lg(20), ...ic(500), 0x48, 0x71,
                  0x04, 0x40,
                    ...lg(20), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(20), 0x0b, ...ic(4), 0x75, ...ls(35),
                    ...lg(29), ...ic(499), 0x4a, 0x04, 0x7f, ...ic(499), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29),
                    ...ic(-1), ...ic(31), ...lg(29), 0x6b, 0x76, ...ic(1), ...lg(35), 0x74, ...ic(1), 0x6b, 0x73, ...lt(35), ...lg(34), 0x71,
                    0x04, 0x40,
                      ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(29), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(29),
                      ...lg(21), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(21), 0x0b, ...ic(4), 0x75, ...ls(31),
                      0x02, 0x40, 0x03, 0x40,
                        ...lg(29), ...lg(31), 0x4a, 0x0d, 1,
                        ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(35), 0x71,
                        0x04, 0x40,
                          ...lg(19), ...ic(22), 0x76, ...ic(31), 0x71, ...ls(36),
                          ...callBlit(lg(20), lg(21), lg(22), lg(36)),
                          0x04, 0x40, ...lg(7), ...lg(7), 0x28, 0x02, 0x74, ...ic(1), 0x6a, 0x36, 0x02, 0x74, 0x0b,
                          ...lg(7), 0x28, 0x02, 0x7c, 0x45, 0x04, 0x40, ...lg(7), 0x28, 0x02, 0x78, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x6a, 0x0f, 0x0b,
                          0x0c, 2,
                        0x0b,
                        ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
                      0x0b, 0x0b,
                    0x0b,
                  0x0b,
                0x0b,
              0x0b,
            0x0b,
          0x0b,
          ...lg(18), ...ic(1), 0x6b, ...ls(18), 0x0c, 0,
        0x0b, 0x0b,
        // End of slab s: refresh activeRowMask/activeColMask if changed, and handoff only when <= 4 tiles & <= 256px
        ...lg(7), 0x28, 0x02, 0x7c, ...lt(35), ...lg(30), 0x47,
        0x04, 0x40,
          ...lg(35), ...ls(30),
          ...ic(0), ...ls(33), ...ic(0), ...ls(34),
          ...ic(0), ...ls(29),
          0x03, 0x40,
            ...ic(0), ...ls(35), ...ic(0), ...ls(36),
            0x03, 0x40,
              ...lg(17), ...lg(29), ...ic(5), 0x74, ...lg(35), 0x6a, 0x6a, 0x2d, 0x00, 0x00,
              0x04, 0x40,
                ...lg(36), ...ic(1), ...lg(35), 0x74, 0x72, ...ls(36),
              0x0b,
              ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(32), 0x48, 0x0d, 0,
            0x0b,
            ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, ...lg(36), 0x36, 0x02, 0x00,
            ...lg(36),
            0x04, 0x40,
              ...lg(33), ...ic(1), ...lg(29), 0x74, 0x72, ...ls(33),
              ...lg(34), ...lg(36), 0x72, ...ls(34),
            0x0b,
            ...lg(29), ...ic(1), 0x6a, ...lt(29), ...ic(25), 0x48, 0x0d, 0,
          0x0b,
        0x0b,
        ...lg(24), ...ic(0), 0x4a,
        ...lg(25), ...ic(65536), 0x4a, 0x71,
        ...lg(7), 0x28, 0x02, 0x74, ...ic(256), 0x4e, 0x71,
        ...lg(7), 0x28, 0x02, 0x7c, ...ic(4), 0x4c, ...lg(7), 0x28, 0x02, 0x78, ...ic(256), 0x4c, 0x71,
        ...lg(7), 0x28, 0x02, 0x7c, ...ic(256), 0x4c,
        ...lg(24), ...ic(30), 0x4c, ...lg(7), 0x28, 0x02, 0x7c, ...ic(400), 0x4c, 0x71,
        0x72,
        0x72, 0x71,
        0x04, 0x40,
          ...lg(24), ...ic(1), 0x6b, ...ls(28), ...lg(25), ...ic(1), 0x6b, ...ls(27), 0x0c, 2,
        0x0b,
        ...lg(24), ...ic(1), 0x6b, ...ls(24), 0x0c, 0,
      0x0b, 0x0b,
    0x0b,
    // 4. Phase 2: Per-tile pinhole gather if curSlab >= 0
    ...lg(7), 0x28, 0x02, 0x18, ...ls(30),
    ...lg(28), ...ic(0), 0x4e,
    0x04, 0x40,
      // Build slabHotHead[0..31] if hotInCount > 0 (reuse local 30=hotInCount)
      ...lg(30), ...ic(0), 0x4a,
      0x04, 0x40,
        ...ic(0), ...ls(24),
        0x03, 0x40,
          ...lg(7), 0x28, 0x02, 0x44, ...lg(24), ...ic(2), 0x74, 0x6a, ...ic(-1), 0x36, 0x02, 0x00,
          ...lg(24), ...ic(1), 0x6a, ...lt(24), ...ic(TILE32_SLABS), 0x48, 0x0d, 0,
        0x0b,
        ...ic(0), ...ls(36),
        0x02, 0x40, 0x03, 0x40,
          ...lg(36), ...lg(30), 0x4e, 0x0d, 1,
          ...lg(7), 0x28, 0x02, 0x14, ...lg(36), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(18),
          ...lg(27), 0x4c,
          ...lg(0), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ic(0), 0x4e, 0x71,
          0x04, 0x40,
            ...lg(18), 0xad, ...lc64(32), 0x7e, ...lg(5), 0xad, 0x80, 0xa7, ...ls(24), // slab
            ...lg(7), 0x28, 0x02, 0x48, ...lg(36), ...ic(2), 0x74, 0x6a,
            ...lg(7), 0x28, 0x02, 0x44, ...lg(24), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
            0x36, 0x02, 0x00,
            ...lg(7), 0x28, 0x02, 0x44, ...lg(24), ...ic(2), 0x74, 0x6a, ...lg(36), 0x36, 0x02, 0x00,
          0x0b,
          ...lg(36), ...ic(1), 0x6a, ...ls(36), 0x0c, 0,
        0x0b, 0x0b,
      0x0b,
      ...buildPhase1BBlock(fnBase),
      ...lg(28), ...ic(0), 0x4e,
      0x04, 0x40,
      // Iterate over active tiles t = 0..799
      ...ic(0), ...ls(29),
      0x02, 0x40, 0x03, 0x40,
        ...lg(29), ...ic(TILE32_CELLS), 0x4e, 0x0d, 1,
        ...lg(17), ...lg(29), ...ic(1), 0x6a, 0x2d, 0x00, 0x00,
        0x04, 0x40,
          // Recompute tight [ux0, uy0, ux1, uy1] in locals 31..34
          ...ic(16), ...ls(31), ...ic(16), ...ls(32), ...ic(0), ...ls(33), ...ic(0), ...ls(34),
          ...ic(0), ...ls(35),
          0x03, 0x40,
            ...lg(15), ...lg(29), ...ic(5), 0x74, 0x6a, ...lg(35), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ic(0xffff), 0x73, ...lt(37),
            0x04, 0x40,
              ...lg(35), ...lg(32), 0x48, 0x04, 0x40, ...lg(35), ...ls(32), 0x0b,
              ...lg(35), ...ic(1), 0x6a, ...lt(19), ...lg(34), 0x4a, 0x04, 0x40, ...lg(19), ...ls(34), 0x0b,
              ...lg(37), 0x68, ...lt(19), ...lg(31), 0x48, 0x04, 0x40, ...lg(19), ...ls(31), 0x0b,
              ...ic(32), ...lg(37), 0x67, 0x6b, ...lt(19), ...lg(33), 0x4a, 0x04, 0x40, ...lg(19), ...ls(33), 0x0b,
            0x0b,
            ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(16), 0x48, 0x0d, 0,
          0x0b,
          // markCircleCells800 + filterCandCellsAABB for tight bbox
          ...lg(7), 0x28, 0x02, 0x40,
          ...lg(7), 0x28, 0x02, 0x10,
          ...lg(7), 0x28, 0x02, 0x3c,
          ...lg(29), ...ic(31), 0x71, ...ic(4), 0x74, 0xb7, ...lg(31), ...lg(33), 0x6a, 0xb7, ...fc(0.5), 0xa2, 0xa0, ...lt(40),
          ...lg(29), ...ic(5), 0x76, ...ic(4), 0x74, 0xb7, ...lg(32), ...lg(34), 0x6a, 0xb7, ...fc(0.5), 0xa2, 0xa0, ...lt(41),
          ...lg(33), ...lg(31), 0x6b, ...ls(36), ...lg(34), ...lg(32), 0x6b, ...ls(37),
          ...lg(36), ...lg(37), 0x4a, 0x04, 0x7f, ...lg(36), 0x05, ...lg(37), 0x0b,
          0xb7, ...fc(0.5), 0xa2, ...lt(42), ...lg(7), 0x2b, 0x03, 0x58, 0xa0, ...lg(7), 0x2b, 0x03, 0x50, 0xa0, ...fc(50.0), 0xa0,
          ...lg(39),
          0x10, fnBase + 1, ...ls(25), // nCand in 25
          ...lg(25), ...ic(0), 0x4a, ...lg(7), 0x28, 0x02, 0x6c, ...lt(36), ...ic(0), 0x47, 0x71,
          0x04, 0x40,
            ...lg(7), 0x28, 0x02, 0x3c, ...lg(25), ...lg(36), ...lg(8), ...lg(40), ...lg(41), ...lg(42), ...fc(4.0), 0xa0,
            0x10, fnBase + 9, ...ls(25),
          0x0b,
          // if (nCand > 0 || hotInCount > 0)
          ...lg(25), ...ic(0), 0x4a, ...lg(30), ...ic(0), 0x4a, 0x72,
          0x04, 0x40,
            // Compute tileSlabMask in metaPtr[50] (0xc8) from cellSlabMask + hotSlabMask
            ...lg(7), 0x28, 0x02, 0xb0, 0x01, ...lt(36), ...ic(0), 0x47,
            0x04, 0x40,
              ...lg(30), ...ic(0), 0x4a,
              0x04, 0x7f, ...lg(7), 0x28, 0x02, 0xb4, 0x01, 0x05, ...ic(0), 0x0b,
              ...ls(35), // mask accumulator
              ...ic(0), ...ls(37),
              0x02, 0x40, 0x03, 0x40,
                ...lg(37), ...lg(25), 0x4e, 0x0d, 1,
                ...lg(7), 0x28, 0x02, 0x3c, ...lg(37), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
                ...lg(36), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(35), 0x72, ...ls(35),
                ...lg(37), ...ic(1), 0x6a, ...ls(37), 0x0c, 0,
              0x0b, 0x0b,
              ...lg(7), ...lg(35), ...ic(-1), ...ic(31), ...lg(28), 0x6b, 0x76, 0x71, 0x36, 0x02, 0xc8, 0x01,
            0x05,
              ...lg(7), ...ic(-1), ...ic(31), ...lg(28), 0x6b, 0x76, 0x36, 0x02, 0xc8, 0x01,
            0x0b,
            0x02, 0x40, 0x03, 0x40,
              ...lg(7), 0x28, 0x02, 0xc8, 0x01, ...lt(35), 0x45, 0x0d, 1,
              ...ic(31), ...lg(35), 0x67, 0x6b, ...ls(24), // s = 31 - clz(remMask)
              ...lg(7), ...lg(35), ...ic(1), ...lg(24), 0x74, 0x73, 0x36, 0x02, 0xc8, 0x01,
              // Clear slabCov[t] (32 bytes = 2 x v128)
              ...lg(7), 0x28, 0x02, 0x34, ...lg(29), ...ic(5), 0x74, 0x6a, ...lt(37), ...lg(56), 0xfd, 0x0b, 0x04, 0x00,
              ...lg(37), ...lg(56), 0xfd, 0x0b, 0x04, 0x10,
              ...ic(0), ...ls(26), // slabChanged = 0
              // Loop m = 0 .. nCand - 1
              ...ic(0), ...ls(35),
              0x02, 0x40, 0x03, 0x40,
                ...lg(35), ...lg(25), 0x4e, 0x0d, 1,
                ...lg(7), 0x28, 0x02, 0x3c, ...lg(35), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
                ...lg(7), 0x28, 0x02, 0xb0, 0x01, ...lt(36), ...ic(0), 0x47,
                0x04, 0x7f, ...lg(36), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ic(1), ...lg(24), 0x74, 0x71, 0x05, ...ic(1), 0x0b,
                0x04, 0x40,
                ...lg(19),
                ...lg(24), ...ic(TILE32_CELLS), 0x6c, 0x6a, ...ic(2), 0x74, ...lg(10), 0x6a, ...lt(37),
                0x28, 0x02, 0x00, ...ls(36), // s0
                ...lg(37), 0x28, 0x02, 0x04, ...ic(1), 0x6b, ...ls(18), // k = s1 - 1
                0x02, 0x40, 0x03, 0x40,
                  ...lg(18), ...lg(36), 0x48, 0x0d, 1,
                  ...lg(11), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19), // rIdx in 19
                  ...lg(24), ...lg(28), 0x46, ...lg(19), ...lg(27), 0x4a, 0x71, 0x45,
                  0x04, 0x40,
                    ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
                    ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
                    0x04, 0x40,
                      ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20), // p in 20
                      ...ic(0), 0x4e,
                      0x04, 0x40,
                        ...lg(20), ...ic(20), 0x76, ...ic(3), 0x71, ...ls(22), // sc
                        ...lg(8), ...ic(0), 0x4a,
                        0x04, 0x40,
                          ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, 0xb7, ...ls(41),
                          ...emitLoadCoordF64(1, 19), ...emitLoadCoordF64(3, 19), ...lg(38), 0xa2, 0xa0, ...lt(39),
                          ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa0, ...ls(39),
                          0x05, ...lg(39), ...fc(499.5), 0x66, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa1, ...ls(39), 0x0b, 0x0b,
                          ...lg(39), ...fc(-0.5), 0x63, ...lg(39), ...fc(499.5), 0x66, 0x72,
                          0x04, 0x40, ...lg(39), ...lg(39), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(39), 0x0b,
                          ...emitLoadCoordF64(2, 19), ...emitLoadCoordF64(4, 19), ...lg(38), 0xa2, 0xa1, ...lt(40),
                          ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa0, ...ls(40),
                          0x05, ...lg(42), ...fc(399.5), 0x66, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa1, ...ls(40), 0x0b, 0x0b,
                          ...lg(40), ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, ...lg(42), ...fc(399.5), 0x66, 0x72,
                          0x04, 0x40, ...lg(40), ...lg(42), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(40), 0x0b,
                          ...lg(39), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(21), // ix in 21
                          ...lg(40), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(23), // iy in 23
                          ...lg(20), ...ic(22), 0x76, ...ic(31), 0x71, ...lg(20), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(8), 0x6c, 0x6a, ...ic(31), 0x71, ...ls(20), // f0 in 20
                        0x05,
                          ...lg(20), ...ic(10), 0x76, ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(21),
                          ...lg(20), ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(23),
                          ...lg(20), ...ic(22), 0x76, ...ic(31), 0x71, ...ls(20),
                        0x0b,
                        ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(37),
                        ...lg(21), ...lg(29), ...ic(31), 0x71, ...ic(4), 0x74, ...lg(33), 0x6a, 0x48,
                        ...lg(21), ...lg(37), 0x6a, ...lg(29), ...ic(31), 0x71, ...ic(4), 0x74, ...lg(31), 0x6a, 0x4a, 0x71,
                        ...lg(23), ...lg(29), ...ic(5), 0x76, ...ic(4), 0x74, ...lg(32), 0x6a, 0x4e, 0x71,
                        ...lg(23), ...lg(37), 0x6b, ...ic(1), 0x6a, ...lg(29), ...ic(5), 0x76, ...ic(4), 0x74, ...lg(34), 0x6a, 0x48, 0x71,
                        0x04, 0x40,
                          ...lg(21), ...lg(23), ...lg(22), ...lg(20), ...lg(29), ...lg(7), 0x10, fnBase + 8, 0x45,
                          0x04, 0x40,
                            ...lg(19), ...lg(21), ...lg(23), ...lg(22), ...lg(20), ...lg(29), ...lg(7), ...lg(31), ...lg(32), ...lg(33), ...lg(34),
                            0x10, fnBase + 6, ...lg(26), 0x72, ...ls(26),
                          0x0b,
                        0x0b,
                      0x0b,
                    0x0b,
                  0x0b,
                  ...lg(18), ...ic(1), 0x6b, ...ls(18), 0x0c, 0,
                0x0b, 0x0b,
                0x0b,
                ...lg(35), ...ic(1), 0x6a, ...ls(35), 0x0c, 0,
              0x0b, 0x0b,
              // Check slabHotHead[s] if hotInCount > 0
              ...lg(30), ...ic(0), 0x4a,
              0x04, 0x40,
                ...lg(7), 0x28, 0x02, 0x44, ...lg(24), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(35),
                0x02, 0x40, 0x03, 0x40,
                  ...lg(35), ...ic(0), 0x48, 0x0d, 1,
                  ...lg(7), 0x28, 0x02, 0x14, ...lg(35), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(19),
                  ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(20),
                  ...lg(20), ...ic(10), 0x76, ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(21),
                  ...lg(20), ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(23),
                  ...lg(20), ...ic(20), 0x76, ...ic(3), 0x71, ...ls(22),
                  ...lg(20), ...ic(22), 0x76, ...ic(31), 0x71, ...ls(20),
                  ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(37),
                  ...lg(21), ...lg(29), ...ic(31), 0x71, ...ic(4), 0x74, ...lg(33), 0x6a, 0x48,
                  ...lg(21), ...lg(37), 0x6a, ...lg(29), ...ic(31), 0x71, ...ic(4), 0x74, ...lg(31), 0x6a, 0x4a, 0x71,
                  ...lg(23), ...lg(29), ...ic(5), 0x76, ...ic(4), 0x74, ...lg(32), 0x6a, 0x4e, 0x71,
                  ...lg(23), ...lg(37), 0x6b, ...ic(1), 0x6a, ...lg(29), ...ic(5), 0x76, ...ic(4), 0x74, ...lg(34), 0x6a, 0x48, 0x71,
                  0x04, 0x40,
                    ...lg(21), ...lg(23), ...lg(22), ...lg(20), ...lg(29), ...lg(7), 0x10, fnBase + 8, 0x45,
                    0x04, 0x40,
                      ...lg(19), ...lg(21), ...lg(23), ...lg(22), ...lg(20), ...lg(29), ...lg(7), ...lg(31), ...lg(32), ...lg(33), ...lg(34),
                      0x10, fnBase + 6, ...lg(26), 0x72, ...ls(26),
                    0x0b,
                  0x0b,
                  ...lg(7), 0x28, 0x02, 0x48, ...lg(35), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(35),
                  0x0c, 0,
                0x0b, 0x0b,
              0x0b,
              // Merge slabCov into tcPtr if slabChanged
              ...lg(26),
              0x04, 0x40,
                ...lg(15), ...lg(29), ...ic(5), 0x74, 0x6a, ...ls(37),
                ...lg(7), 0x28, 0x02, 0x34, ...lg(29), ...ic(5), 0x74, 0x6a, ...ls(36),
                ...lg(37), ...lg(37), 0xfd, 0x00, 0x04, 0x00, ...lg(36), 0xfd, 0x00, 0x04, 0x00, 0xfd, 0x50, 0xfd, 0x0b, 0x04, 0x00,
                ...lg(37), ...lg(37), 0xfd, 0x00, 0x04, 0x10, ...lg(36), 0xfd, 0x00, 0x04, 0x10, 0xfd, 0x50, 0xfd, 0x0b, 0x04, 0x10,
                ...lg(16), ...lg(29), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, 0x45,
                0x04, 0x40,
                  ...lg(17), ...lg(29), 0x6a, ...ic(0), 0x3a, 0x00, 0x00,
                  ...lg(7), 0x28, 0x02, 0x78, 0x45, 0x04, 0x40, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x0f, 0x0b,
                  0x0c, 3,
                0x0b,
                // Recompute tight [ux0, uy0, ux1, uy1]
                ...ic(16), ...ls(31), ...ic(16), ...ls(32), ...ic(0), ...ls(33), ...ic(0), ...ls(34),
                ...ic(0), ...ls(35),
                0x03, 0x40,
                  ...lg(15), ...lg(29), ...ic(5), 0x74, 0x6a, ...lg(35), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ic(0xffff), 0x73, ...lt(37),
                  0x04, 0x40,
                    ...lg(35), ...lg(32), 0x48, 0x04, 0x40, ...lg(35), ...ls(32), 0x0b,
                    ...lg(35), ...ic(1), 0x6a, ...lt(19), ...lg(34), 0x4a, 0x04, 0x40, ...lg(19), ...ls(34), 0x0b,
                    ...lg(37), 0x68, ...lt(19), ...lg(31), 0x48, 0x04, 0x40, ...lg(19), ...ls(31), 0x0b,
                    ...ic(32), ...lg(37), 0x67, 0x6b, ...lt(19), ...lg(33), 0x4a, 0x04, 0x40, ...lg(19), ...ls(33), 0x0b,
                  0x0b,
                  ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(16), 0x48, 0x0d, 0,
                0x0b,
              0x0b,
              0x0c, 0,
            0x0b, 0x0b,
          0x0b,
        0x0b,
        ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
      0x0b, 0x0b,
      0x0b,
    0x0b,
    ...lg(7), 0x28, 0x02, 0x78, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x6a,
    0x0b,
  ];
}

const emitLoadCoordF64 = (ptrLoc, idxLoc, isDenseLoc = 63) => [
  ...lg(isDenseLoc),
  0x04, 0x7c,
    ...lg(ptrLoc), ...lg(idxLoc), ...ic(2), 0x74, 0x6a, 0x2a, 0x02, 0x00, 0xbb,
  0x05,
    ...lg(ptrLoc), ...lg(idxLoc), ...ic(3), 0x74, 0x6a, 0x2b, 0x03, 0x00,
  0x0b,
];

// Phase 1B (Union-Cell Slab Sweep): runs when 5..192 tiles remain after Phase 1 slab s.
// Scans only the union of candidate cells for active tiles across s = curSlab..0 using
// per-tile slabCov + slabBest z-buffering (zero tileSeen hash, zero redundant multi-tile scans).
function buildPhase1BBlock(fnBase) {
  const emitRefreshMasks = () => [
    ...ic(0), ...ls(33), ...ic(0), ...ls(34),
    ...ic(0), ...ls(29),
    0x03, 0x40,
      ...ic(0), ...ls(35), ...ic(0), ...ls(36),
      0x03, 0x40,
        ...lg(17), ...lg(29), ...ic(5), 0x74, ...lg(35), 0x6a, 0x6a, 0x2d, 0x00, 0x00,
        0x04, 0x40,
          ...lg(36), ...ic(1), ...lg(35), 0x74, 0x72, ...ls(36),
        0x0b,
        ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(32), 0x48, 0x0d, 0,
      0x0b,
      ...lg(7), 0x28, 0x02, 0x40, ...lg(29), ...ic(2), 0x74, 0x6a, ...lg(36), 0x36, 0x02, 0x00,
      ...lg(36),
      0x04, 0x40,
        ...lg(33), ...ic(1), ...lg(29), 0x74, 0x72, ...ls(33),
        ...lg(34), ...lg(36), 0x72, ...ls(34),
      0x0b,
      ...lg(29), ...ic(1), 0x6a, ...lt(29), ...ic(25), 0x48, 0x0d, 0,
    0x0b,
  ];
  const emitBuildUnionCells = () => [
    // Zero unionFlag[0..799]
    ...ic(0), ...ls(29),
    0x03, 0x40,
      ...lg(7), 0x28, 0x02, 0x84, 0x01, ...lg(29), 0x6a, ...vc32(0, 0, 0, 0), 0xfd, 0x0b, 0x04, 0x00,
      ...lg(29), ...ic(16), 0x6a, ...lt(29), ...ic(TILE32_CELLS), 0x48, 0x0d, 0,
    0x0b,
    // nUnion (local 26) = 0; nActive in 27
    ...ic(0), ...ls(26),
    ...lg(7), 0x28, 0x02, 0x8c, 0x01, ...ls(27),
    ...ic(0), ...ls(29),
    0x02, 0x40, 0x03, 0x40,
      ...lg(29), ...lg(27), 0x4e, 0x0d, 1,
      ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(29), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ls(25), // t in 25
      ...ic(16), ...ls(31), ...ic(16), ...ls(32), ...ic(0), ...ls(33), ...ic(0), ...ls(34),
      ...ic(0), ...ls(35),
      0x03, 0x40,
        ...lg(15), ...lg(25), ...ic(5), 0x74, 0x6a, ...lg(35), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ic(0xffff), 0x73, ...lt(37),
        0x04, 0x40,
          ...lg(35), ...lg(32), 0x48, 0x04, 0x40, ...lg(35), ...ls(32), 0x0b,
          ...lg(35), ...ic(1), 0x6a, ...lt(19), ...lg(34), 0x4a, 0x04, 0x40, ...lg(19), ...ls(34), 0x0b,
          ...lg(37), 0x68, ...lt(19), ...lg(31), 0x48, 0x04, 0x40, ...lg(19), ...ls(31), 0x0b,
          ...ic(32), ...lg(37), 0x67, 0x6b, ...lt(19), ...lg(33), 0x4a, 0x04, 0x40, ...lg(19), ...ls(33), 0x0b,
        0x0b,
        ...lg(35), ...ic(1), 0x6a, ...lt(35), ...ic(16), 0x48, 0x0d, 0,
      0x0b,
      // Store tight uncovered bbox into tileBox[t] = ux0 | (uy0<<8) | (ux1<<16) | (uy1<<24) (metaPtr[40] = 0xa0 = [0xa0, 0x01])
      ...lg(7), 0x28, 0x02, 0xa0, 0x01, ...lg(25), ...ic(2), 0x74, 0x6a,
      ...lg(31), ...lg(32), ...ic(8), 0x74, 0x72, ...lg(33), ...ic(16), 0x74, 0x72, ...lg(34), ...ic(24), 0x74, 0x72,
      0x36, 0x02, 0x00,
      ...lg(7), 0x28, 0x02, 0x40,
      ...lg(7), 0x28, 0x02, 0x10,
      ...lg(7), 0x28, 0x02, 0x3c,
      ...lg(25), ...ic(31), 0x71, ...ic(4), 0x74, 0xb7, ...lg(31), ...lg(33), 0x6a, 0xb7, ...fc(0.5), 0xa2, 0xa0, ...lt(40),
      ...lg(25), ...ic(5), 0x76, ...ic(4), 0x74, 0xb7, ...lg(32), ...lg(34), 0x6a, 0xb7, ...fc(0.5), 0xa2, 0xa0, ...lt(41),
      ...lg(33), ...lg(31), 0x6b, ...ls(36), ...lg(34), ...lg(32), 0x6b, ...ls(37),
      ...lg(36), ...lg(37), 0x4a, 0x04, 0x7f, ...lg(36), 0x05, ...lg(37), 0x0b,
      0xb7, ...fc(0.5), 0xa2, ...lt(42), ...lg(7), 0x2b, 0x03, 0x58, 0xa0, ...lg(7), 0x2b, 0x03, 0x50, 0xa0, ...fc(50.0), 0xa0,
      ...lg(39),
      0x10, fnBase + 1, ...ls(18), // nCand in 18
      ...lg(18), ...ic(0), 0x4a,
      0x04, 0x40,
        // Convert locals 31..34 from [ux0, uy0, ux1, uy1] to screen-space inclusive [px0, py0, px1, py1]
        ...lg(25), ...ic(31), 0x71, ...ic(4), 0x74, ...lt(19), ...lg(31), 0x6a, ...ls(31),
        ...lg(19), ...lg(33), 0x6a, ...ic(1), 0x6b, ...ls(33),
        ...lg(25), ...ic(5), 0x76, ...ic(4), 0x74, ...lt(19), ...lg(32), 0x6a, ...ls(32),
        ...lg(19), ...lg(34), 0x6a, ...ic(1), 0x6b, ...ls(34),
        // Helper macro inline for adding cell (37) to unionCells + unionRowMask + unionColMask + unionBox
        ...(() => {
          const addCell = () => [
            ...lg(7), 0x28, 0x02, 0xbc, 0x01, ...lg(37), ...ic(2), 0x74, 0x6a, ...ls(19), // uRowPtr in 19
            ...lg(7), 0x28, 0x02, 0xc0, 0x01, ...lg(37), ...ic(2), 0x74, 0x6a, ...ls(20), // uColPtr in 20
            ...lg(7), 0x28, 0x02, 0x84, 0x01, ...lg(37), 0x6a, 0x2d, 0x00, 0x00, 0x45,
            0x04, 0x40,
              ...lg(7), 0x28, 0x02, 0x84, 0x01, ...lg(37), 0x6a, ...ic(1), 0x3a, 0x00, 0x00,
              ...lg(7), 0x28, 0x02, 0x80, 0x01, ...lg(26), ...ic(2), 0x74, 0x6a, ...lg(37), 0x36, 0x02, 0x00,
              ...lg(26), ...ic(1), 0x6a, ...ls(26),
              ...lg(19), ...ic(1), ...lg(25), ...ic(5), 0x76, 0x74, 0x36, 0x02, 0x00,
              ...lg(20), ...ic(1), ...lg(25), ...ic(31), 0x71, 0x74, 0x36, 0x02, 0x00,
              ...lg(7), 0x28, 0x02, 0xc4, 0x01, ...lg(37), ...ic(3), 0x74, 0x6a, ...ls(19),
              ...lg(19), ...lg(31), ...lg(32), ...ic(16), 0x74, 0x72, 0x36, 0x02, 0x00,
              ...lg(19), ...lg(33), ...lg(34), ...ic(16), 0x74, 0x72, 0x36, 0x02, 0x04,
            0x05,
              ...lg(19), ...lg(19), 0x28, 0x02, 0x00, ...ic(1), ...lg(25), ...ic(5), 0x76, 0x74, 0x72, 0x36, 0x02, 0x00,
              ...lg(20), ...lg(20), 0x28, 0x02, 0x00, ...ic(1), ...lg(25), ...ic(31), 0x71, 0x74, 0x72, 0x36, 0x02, 0x00,
              ...lg(7), 0x28, 0x02, 0xc4, 0x01, ...lg(37), ...ic(3), 0x74, 0x6a, ...ls(19),
              ...lg(19), 0x28, 0x02, 0x00, ...ls(20), // b0 in 20
              ...lg(19),
                ...lg(20), ...ic(0xffff), 0x71, ...lt(37), ...lg(31), 0x48, 0x04, 0x7f, ...lg(37), 0x05, ...lg(31), 0x0b,
                ...lg(20), ...ic(16), 0x76, ...lt(37), ...lg(32), 0x48, 0x04, 0x7f, ...lg(37), 0x05, ...lg(32), 0x0b, ...ic(16), 0x74, 0x72,
              0x36, 0x02, 0x00,
              ...lg(19), 0x28, 0x02, 0x04, ...ls(20), // b1 in 20
              ...lg(19),
                ...lg(20), ...ic(0xffff), 0x71, ...lt(37), ...lg(33), 0x4a, 0x04, 0x7f, ...lg(37), 0x05, ...lg(33), 0x0b,
                ...lg(20), ...ic(16), 0x76, ...lt(37), ...lg(34), 0x4a, 0x04, 0x7f, ...lg(37), 0x05, ...lg(34), 0x0b, ...ic(16), 0x74, 0x72,
              0x36, 0x02, 0x04,
            0x0b,
          ];
          return [
            ...lg(7), 0x28, 0x02, 0x6c, ...lt(36), ...ic(0), 0x47,
            0x04, 0x40,
              ...ic(0), ...ls(35),
              0x02, 0x40, 0x03, 0x40,
                ...lg(35), ...lg(18), 0x4e, 0x0d, 1,
                ...lg(7), 0x28, 0x02, 0x3c, ...lg(35), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(37), // cell in 37
                ...lg(37), ...ic(36), 0x6c, ...lg(36), 0x6a, ...ls(19), // bPtr in 19
                // mh = f64(f32[bPtr+0x20]) + 4.0 -> local 42
                ...lg(19), 0x2a, 0x02, 0x20, 0xbb, ...fc(4.0), 0xa0, ...ls(42),
                // xLo = minCx0 + minVx*fdt (in 40), xHi = maxCx0 + maxVx*fdt (in 41)
                ...lg(19), 0x2a, 0x02, 0x00, 0xbb, ...lg(38), ...lg(19), 0x2a, 0x02, 0x10, 0xbb, 0xa2, 0xa0, ...ls(40),
                ...lg(19), 0x2a, 0x02, 0x04, 0xbb, ...lg(38), ...lg(19), 0x2a, 0x02, 0x14, 0xbb, 0xa2, 0xa0, ...ls(41),
                ...lg(31), 0xb7, ...lg(42), 0xa1, ...fc(1.5), 0xa1, ...ls(39),
                ...lg(41), ...lg(39), 0x66, ...lg(40), ...lg(33), 0xb7, ...lg(42), 0xa0, ...fc(1.5), 0xa0, 0x65, 0x71,
                ...lg(41), ...lg(39), ...fc(500.0), 0xa0, 0x66, ...lg(40), ...lg(33), 0xb7, ...lg(42), 0xa0, ...fc(501.5), 0xa0, 0x65, 0x71, 0x72,
                ...lg(41), ...lg(39), ...fc(500.0), 0xa1, 0x66, ...lg(40), ...lg(33), 0xb7, ...lg(42), 0xa0, ...fc(-498.5), 0xa0, 0x65, 0x71, 0x72,
                0x04, 0x40,
                  ...lg(19), 0x2a, 0x02, 0x08, 0xbb, ...lg(38), ...lg(19), 0x2a, 0x02, 0x1c, 0xbb, 0xa2, 0xa1, ...ls(40),
                  ...lg(19), 0x2a, 0x02, 0x0c, 0xbb, ...lg(38), ...lg(19), 0x2a, 0x02, 0x18, 0xbb, 0xa2, 0xa1, ...ls(41),
                  ...lg(32), 0xb7, ...lg(42), 0xa1, ...fc(1.5), 0xa1, ...ls(39),
                  ...lg(41), ...lg(39), 0x66, ...lg(40), ...lg(34), 0xb7, ...lg(42), 0xa0, ...fc(1.5), 0xa0, 0x65, 0x71,
                  ...lg(41), ...lg(39), ...fc(400.0), 0xa0, 0x66, ...lg(40), ...lg(34), 0xb7, ...lg(42), 0xa0, ...fc(401.5), 0xa0, 0x65, 0x71, 0x72,
                  ...lg(41), ...lg(39), ...fc(400.0), 0xa1, 0x66, ...lg(40), ...lg(34), 0xb7, ...lg(42), 0xa0, ...fc(-398.5), 0xa0, 0x65, 0x71, 0x72,
                  0x04, 0x40,
                    ...addCell(),
                  0x0b,
                0x0b,
                ...lg(35), ...ic(1), 0x6a, ...ls(35), 0x0c, 0,
              0x0b, 0x0b,
              // Restore clampPad in local 39
              ...lg(7), 0x2b, 0x03, 0x58, ...fc(2.0), 0xa2, ...fc(2.0), 0xa0, ...fc(32.0), 0xa5, ...ls(39),
            0x05,
              ...ic(0), ...ls(35),
              0x02, 0x40, 0x03, 0x40,
                ...lg(35), ...lg(18), 0x4e, 0x0d, 1,
                ...lg(7), 0x28, 0x02, 0x3c, ...lg(35), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(37), // cell
                ...addCell(),
                ...lg(35), ...ic(1), 0x6a, ...ls(35), 0x0c, 0,
              0x0b, 0x0b,
            0x0b,
          ];
        })(),
      0x0b,
      ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
    0x0b, 0x0b,
    ...lg(7), ...lg(26), 0x36, 0x02, 0x90, 0x01, // metaPtr[36] = nUnion
    ...lg(7), ...lg(27), 0x36, 0x02, 0x94, 0x01, // metaPtr[37] = lastUnionNActive
    // Compute unionSlabMask in metaPtr[46] (0xb8) from cellSlabMask[unionCells[0..nUnion-1]] | hotSlabMask
    ...lg(7), 0x28, 0x02, 0xb0, 0x01, ...lt(36), ...ic(0), 0x47,
    0x04, 0x40,
      ...lg(30), ...ic(0), 0x4a,
      0x04, 0x7f, ...lg(7), 0x28, 0x02, 0xb4, 0x01, 0x05, ...ic(0), 0x0b,
      ...ls(35),
      ...ic(0), ...ls(29),
      0x02, 0x40, 0x03, 0x40,
        ...lg(29), ...lg(26), 0x4e, 0x0d, 1,
        ...lg(7), 0x28, 0x02, 0x80, 0x01, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19),
        ...lg(36), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(35), 0x72, ...ls(35),
        ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
      0x0b, 0x0b,
      ...lg(7), ...lg(35), 0x36, 0x02, 0xb8, 0x01,
    0x05,
      ...lg(7), ...ic(-1), 0x36, 0x02, 0xb8, 0x01,
    0x0b,
    ...emitRefreshMasks(),
  ];

  // Helper to check activeRowMask + queryMask and blit rock (rIdx in 19, p in 20, mode: 'hot'|'soa'|'proxy' where proxyPtr is in 35)
  // When skipXY=true (mode === 'proxy'), locals 22=sc, 23=sz, 37=ix, 21=iy, 58=x32, 59=y32 are already precomputed by the 4-wide SIMD pass.
  const emitCheckAndBlitRock = (mode, skipXY = false) => [
    ...(skipXY
      ? []
      : mode === 'proxy'
        ? [
            ...lg(20), ...ic(25), 0x76, ...ic(3), 0x71, ...ls(22), // sc
            ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(23), // sz
          ]
        : [
            ...lg(20), ...ic(20), 0x76, ...ic(3), 0x71, ...ls(22), // sc
            ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(23), // sz
          ]),
    ...(skipXY
      ? []
      : mode === 'hot'
        ? [...lg(20), ...ic(10), 0x76, ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(37)]
        : mode === 'proxy'
          ? [
              // Load w2 = bp[8] (qvx16|qvy16) into local 27; exact f32 x0 from bp[0] + qvx16 * fdtScaled32 (57)
              ...lg(35), 0x28, 0x02, 0x08, ...ls(27),
              ...lg(35), 0x2a, 0x02, 0x00,
              ...lg(27), ...ic(16), 0x74, ...ic(16), 0x75, 0xb2, ...lg(57), 0x94, 0x92, ...ls(58),
              // x = select(x + 500, x, x < -0.5); x = select(x - 500, x, x >= 499.5)
              ...lg(58), ...fc32(500.0), 0x92, ...lg(58), ...lg(58), ...fc32(-0.5), 0x5d, 0x1b, ...ls(58),
              ...lg(58), ...fc32(500.0), 0x93, ...lg(58), ...lg(58), ...fc32(499.5), 0x60, 0x1b, ...lt(58),
              ...fc32(-0.5), 0x5d, ...lg(58), ...fc32(499.5), 0x60, 0x72,
              0x04, 0x40,
                ...lg(58), ...lg(58), ...fc32(0.5), 0x92, ...fc32(500.0), 0x95, 0x8e, ...fc32(500.0), 0x94, 0x93, ...ls(58),
              0x0b,
              // Exact f64 fallback if x32 is within 0.015px of wrap seam [-0.5, 499.5)
              ...lg(58), ...fc32(-0.485), 0x5d, ...lg(58), ...fc32(499.485), 0x60, 0x72,
              0x04, 0x40,
                ...emitLoadCoordF64(1, 19), ...emitLoadCoordF64(3, 19), ...lg(38), 0xa2, 0xa0, ...lt(39),
                ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa0, ...ls(39),
                0x05, ...lg(39), ...fc(499.5), 0x66, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa1, ...ls(39), 0x0b, 0x0b,
                ...lg(39), ...fc(-0.5), 0x63, ...lg(39), ...fc(499.5), 0x66, 0x72,
                0x04, 0x40, ...lg(39), ...lg(39), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(39), 0x0b,
                ...lg(39), 0xb6, ...ls(58),
              0x0b,
              ...lg(58), ...fc32(128.5), 0x92, 0xfc, 0x00, ...ic(128), 0x6b, ...ls(37), // approx ix in 37
            ]
          : [
              ...emitLoadCoordF64(1, 19), ...emitLoadCoordF64(3, 19), ...lg(38), 0xa2, 0xa0, ...lt(39),
              ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa0, ...ls(39),
              0x05, ...lg(39), ...fc(499.5), 0x66, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa1, ...ls(39), 0x0b, 0x0b,
              ...lg(39), ...fc(-0.5), 0x63, ...lg(39), ...fc(499.5), 0x66, 0x72,
              0x04, 0x40, ...lg(39), ...lg(39), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(39), 0x0b,
              ...lg(39), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(37), // ix in 37
            ]),
    // In proxy mode, expand X span by +-1px so +-1px f32 rounding error never falsely rejects!
    // Also reject immediately if rock X span doesn't hit unionBox[cell] (metaPtr[51..52]) when mode !== 'hot'
    ...(skipXY
      ? [...lg(37), ...lg(23), 0x6a, ...ls(29), ...ic(1)]
      : mode === 'proxy'
        ? [
            ...lg(37), ...lg(23), 0x6a, ...lt(29), ...ic(0), 0x4e, ...lg(37), ...ic(501), 0x48, 0x71,
            ...lg(29), ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(0xffff), 0x71, 0x4e, 0x71,
            ...lg(37), ...ic(1), 0x6b, ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(0xffff), 0x71, 0x4c, 0x71,
          ]
        : mode === 'soa'
          ? [
              ...lg(37), ...lg(23), 0x6a, ...ic(1), 0x6b, ...lt(29), ...ic(0), 0x4e, ...lg(37), ...ic(500), 0x48, 0x71,
              ...lg(29), ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(0xffff), 0x71, 0x4e, 0x71,
              ...lg(37), ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(0xffff), 0x71, 0x4c, 0x71,
            ]
          : [
              ...lg(37), ...lg(23), 0x6a, ...ic(1), 0x6b, ...lt(29), ...ic(0), 0x4e, ...lg(37), ...ic(500), 0x48, 0x71,
            ]),
    0x04, 0x40,
      ...(mode === 'proxy'
        ? [
            ...lg(37), ...ic(1), 0x6b, ...lt(31), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(31), 0x0b, ...ic(4), 0x75, ...ls(31), // tx0 in 31
            ...lg(29), ...ic(499), 0x4a, 0x04, 0x7f, ...ic(499), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(32), // tx1 in 32
          ]
        : [
            ...lg(37), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(37), 0x0b, ...ic(4), 0x75, ...ls(31), // tx0 in 31
            ...lg(29), ...ic(499), 0x4a, 0x04, 0x7f, ...ic(499), 0x05, ...lg(29), 0x0b, ...ic(4), 0x75, ...ls(32), // tx1 in 32
          ]),
      ...ic(-1), ...ic(31), ...lg(32), 0x6b, 0x76, ...ic(1), ...lg(31), 0x74, ...ic(1), 0x6b, 0x73, ...lt(29),
      ...(mode === 'proxy' ? [...lg(7), 0x28, 0x02, 0xdc, 0x01] : [...lg(34)]), 0x71, // colBits & cellColMask (proxy) or activeColMask
      0x04, 0x40,
        ...(skipXY
          ? []
          : mode === 'hot'
            ? [...lg(20), ...ic(1023), 0x71, ...ic(ROCK_PACK_BIAS), 0x6b, ...ls(21)]
            : mode === 'proxy'
              ? [
                  // Branchless pure-f32 proxy Y (w2 in local 27, y0 from bp[4], exact modulo wrap when y - sz still out of [-0.5, 399.5))
                  ...lg(23), 0xb2, ...ls(60), // sz32 in 60
                  ...lg(35), 0x2a, 0x02, 0x04,
                  ...lg(27), ...ic(16), 0x75, 0xb2, ...lg(57), 0x94, 0x93, ...lt(59),
                  ...lg(60), 0x93, ...ls(61), // y - sz
                  ...lg(59), ...fc32(400.0), 0x92, ...lg(59), ...lg(61), ...fc32(-0.5), 0x5d, 0x1b, ...ls(59),
                  ...lg(59), ...fc32(400.0), 0x93, ...lg(59), ...lg(61), ...fc32(399.5), 0x60, 0x1b, ...lt(59),
                  ...lg(60), 0x93, ...lt(61), ...fc32(-0.5), 0x5d, ...lg(61), ...fc32(399.5), 0x60, 0x72,
                  0x04, 0x40,
                    ...lg(59), ...lg(61), ...fc32(0.5), 0x92, ...fc32(400.0), 0x95, 0x8e, ...fc32(400.0), 0x94, 0x93, ...ls(59),
                  0x0b,
                  // Exact f64 fallback if y32 - sz32 is within 0.015px of wrap seam [-0.5, 399.5)
                  ...lg(59), ...lg(60), 0x93, ...lt(61), ...fc32(-0.485), 0x5d, ...lg(61), ...fc32(399.485), 0x60, 0x72,
                  0x04, 0x40,
                    ...lg(23), 0xb7, ...ls(41),
                    ...emitLoadCoordF64(2, 19), ...emitLoadCoordF64(4, 19), ...lg(38), 0xa2, 0xa1, ...lt(40),
                    ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa0, ...ls(40),
                    0x05, ...lg(42), ...fc(399.5), 0x66, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa1, ...ls(40), 0x0b, 0x0b,
                    ...lg(40), ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, ...lg(42), ...fc(399.5), 0x66, 0x72,
                    0x04, 0x40, ...lg(40), ...lg(42), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(40), 0x0b,
                    ...lg(40), 0xb6, ...ls(59),
                  0x0b,
                  ...lg(59), ...fc32(128.5), 0x92, 0xfc, 0x00, ...ic(128), 0x6b, ...ls(21), // approx iy in 21
                ]
              : [
                  ...lg(23), 0xb7, ...ls(41),
                  ...emitLoadCoordF64(2, 19), ...emitLoadCoordF64(4, 19), ...lg(38), 0xa2, 0xa1, ...lt(40),
                  ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa0, ...ls(40),
                  0x05, ...lg(42), ...fc(399.5), 0x66, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa1, ...ls(40), 0x0b, 0x0b,
                  ...lg(40), ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, ...lg(42), ...fc(399.5), 0x66, 0x72,
                  0x04, 0x40, ...lg(40), ...lg(42), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(40), 0x0b,
                  ...lg(40), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(21), // iy in 21
                ]),
        ...(skipXY
          ? [...lg(21), ...lg(23), 0x6b, ...ls(35), ...ic(1)]
          : mode === 'proxy'
            ? [
                ...lg(21), ...ic(-1), 0x4e, ...lg(21), ...lg(23), 0x6b, ...lt(35), ...ic(400), 0x48, 0x71,
                ...lg(21), ...ic(1), 0x6a, ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(16), 0x76, 0x4e, 0x71,
                ...lg(35), ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(16), 0x76, 0x4c, 0x71,
              ]
            : mode === 'soa'
              ? [
                  ...lg(21), ...ic(0), 0x4e, ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(35), ...ic(400), 0x48, 0x71,
                  ...lg(21), ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(16), 0x76, 0x4e, 0x71,
                  ...lg(35), ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(16), 0x76, 0x4c, 0x71,
                ]
              : [
                  ...lg(21), ...ic(0), 0x4e, ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lt(35), ...ic(400), 0x48, 0x71,
                ]),
        0x04, 0x40,
          ...(mode === 'proxy'
            ? [...lg(35), ...ic(1), 0x6b, ...lt(25), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(25), 0x0b, ...ic(4), 0x75, ...ls(25)]
            : [...lg(35), ...ic(0), 0x48, 0x04, 0x7f, ...ic(0), 0x05, ...lg(35), 0x0b, ...ic(4), 0x75, ...ls(25)]), // ty0 in 25
          ...(mode === 'proxy'
            ? [...lg(21), ...ic(1), 0x6a, ...lt(35), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(35), 0x0b, ...ic(4), 0x75, ...ls(35)]
            : [...lg(21), ...ic(399), 0x4a, 0x04, 0x7f, ...ic(399), 0x05, ...lg(21), 0x0b, ...ic(4), 0x75, ...ls(35)]), // ty1 in 35
          ...ic(2), ...lg(35), 0x74, ...ic(1), 0x6b, ...ic(1), ...lg(25), 0x74, ...ic(1), 0x6b, 0x73,
          ...(mode === 'proxy' ? [...lg(7), 0x28, 0x02, 0xd8, 0x01] : [...lg(33)]), 0x71,
          0x04, 0x40,
            ...(mode === 'proxy'
              ? [...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20), ...ic(22), 0x76, ...ic(31), 0x71, ...lg(20), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(8), 0x6c, 0x6a, ...ic(31), 0x71, ...ls(20)]
              : mode === 'hot'
                ? [...lg(20), ...ic(22), 0x76, ...ic(31), 0x71, ...ls(20)]
                : [...lg(20), ...ic(22), 0x76, ...ic(31), 0x71, ...lg(20), ...ic(27), 0x76, ...ic(3), 0x71, ...ic(1), 0x6b, ...lg(8), 0x6c, 0x6a, ...ic(31), 0x71, ...ls(20)]), // f0 in 20
            // Loop ty = ty0..ty1; if (queryMask[ty] & colBits) blit active tiles in row ty
            0x02, 0x40, 0x03, 0x40,
              ...lg(25), ...lg(35), 0x4a, 0x0d, 1,
              ...lg(7), 0x28, 0x02, 0x40, ...lg(25), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(29), 0x71,
              0x04, 0x40,
                // Loop tx = tx0..tx1; check tileActive[t] AND tileBox[t] BEFORE exact f64 / hotBits / packed / blitSingleTileSlab!
                ...lg(31), ...ls(26), // tx in 26
                0x02, 0x40, 0x03, 0x40,
                  ...lg(26), ...lg(32), 0x4a, 0x0d, 1,
                  ...lg(25), ...ic(5), 0x74, ...lg(26), 0x6a, ...ls(27), // t in 27
                  ...lg(17), ...lg(27), 0x6a, 0x2d, 0x00, 0x00,
                  0x04, 0x40,
                    // Load tileBox[t] = ux0|(uy0<<8)|(ux1<<16)|(uy1<<24)
                    ...lg(7), 0x28, 0x02, 0xa0, 0x01, ...lg(27), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(36), // tb in 36
                    // In proxy mode, check +-1px expanded AABB first so f32 rounding never drops a real hit:
                    ...(mode === 'proxy'
                      ? [
                          ...lg(37), ...ic(1), 0x6b, ...lg(26), ...ic(4), 0x74, ...lg(36), ...ic(16), 0x76, ...ic(255), 0x71, 0x6a, 0x48,
                          ...lg(37), ...lg(23), 0x6a, ...ic(1), 0x6a, ...lg(26), ...ic(4), 0x74, ...lg(36), ...ic(255), 0x71, 0x6a, 0x4a, 0x71,
                          ...lg(21), ...lg(23), 0x6b, ...lg(25), ...ic(4), 0x74, ...lg(36), ...ic(24), 0x76, 0x6a, 0x48, 0x71,
                          ...lg(21), ...ic(1), 0x6a, ...lg(25), ...ic(4), 0x74, ...lg(36), ...ic(8), 0x76, ...ic(255), 0x71, 0x6a, 0x4e, 0x71,
                        ]
                      : [
                          ...lg(37), ...lg(26), ...ic(4), 0x74, ...lg(36), ...ic(16), 0x76, ...ic(255), 0x71, 0x6a, 0x48,
                          ...lg(37), ...lg(23), 0x6a, ...lg(26), ...ic(4), 0x74, ...lg(36), ...ic(255), 0x71, 0x6a, 0x4a, 0x71,
                          ...lg(21), ...lg(23), 0x6b, ...ic(1), 0x6a, ...lg(25), ...ic(4), 0x74, ...lg(36), ...ic(24), 0x76, 0x6a, 0x48, 0x71,
                          ...lg(21), ...lg(25), ...ic(4), 0x74, ...lg(36), ...ic(8), 0x76, ...ic(255), 0x71, 0x6a, 0x4e, 0x71,
                        ]),
                    0x04, 0x40,
                      // Only for the ~1% of rocks hitting an active tile's uncovered bbox:
                      // verify exact f64 ix/iy if near half-integer, and check hotBits/packed if !cleanFlag!
                      ...(mode === 'proxy' ? [
                        ...lg(7), 0x28, 0x02, 0xa4, 0x01,
                        0x04, 0x7f, ...ic(1),
                        0x05,
                          ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
                          ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
                          ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ic(0), 0x4e, 0x71,
                          ...lt(27), 0x45,
                          0x04, 0x40,
                            ...lg(7), ...lg(7), 0x28, 0x02, 0xec, 0x01, ...ic(1), 0x6a, 0x36, 0x02, 0xec, 0x01,
                          0x0b,
                          ...lg(27),
                        0x0b,
                      ] : [...ic(1)]),
                      0x04, 0x40,
                        ...(mode === 'proxy' ? [
                          // Exact f64 guard for X (only if frac(x32+0.5) near 0/1 within qvx16*dt tolerance <= 0.015px for dt<=64)
                          ...lg(58), ...fc32(0.5), 0x92, ...lt(61), ...lg(61), 0x8e, 0x93, ...lt(61),
                          ...fc32(0.015), 0x5d, ...lg(61), ...fc32(0.985), 0x5e, 0x72,
                          0x04, 0x40,
                            ...emitLoadCoordF64(1, 19), ...emitLoadCoordF64(3, 19), ...lg(38), 0xa2, 0xa0, ...lt(39),
                            ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa0, ...ls(39),
                            0x05, ...lg(39), ...fc(499.5), 0x66, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa1, ...ls(39), 0x0b, 0x0b,
                            ...lg(39), ...fc(-0.5), 0x63, ...lg(39), ...fc(499.5), 0x66, 0x72,
                            0x04, 0x40, ...lg(39), ...lg(39), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(39), 0x0b,
                            ...lg(39), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(37),
                            ...lg(39), 0xb6, ...ls(58),
                          0x0b,
                          // Exact f64 guard for Y
                          ...lg(59), ...fc32(0.5), 0x92, ...lt(61), ...lg(61), 0x8e, 0x93, ...lt(61),
                          ...fc32(0.015), 0x5d, ...lg(61), ...fc32(0.985), 0x5e, 0x72,
                          0x04, 0x40,
                            ...lg(23), 0xb7, ...ls(41),
                            ...emitLoadCoordF64(2, 19), ...emitLoadCoordF64(4, 19), ...lg(38), 0xa2, 0xa1, ...lt(40),
                            ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa0, ...ls(40),
                            0x05, ...lg(42), ...fc(399.5), 0x66, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa1, ...ls(40), 0x0b, 0x0b,
                            ...lg(40), ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, ...lg(42), ...fc(399.5), 0x66, 0x72,
                            0x04, 0x40, ...lg(40), ...lg(42), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(40), 0x0b,
                            ...lg(40), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(21),
                            ...lg(40), 0xb6, ...ls(59),
                          0x0b,
                        ] : []),
                        // Fast read-only check against Phase 1's global seen table (exact: Phase 1 rocks strictly occlude Phase 1B slabs!)
                        ...lg(37), ...ic(64), 0x6a, ...lt(27), ...lg(21), ...ic(64), 0x6a, 0x72, ...ic(-1024), 0x71, 0x45,
                        ...lg(7), 0x28, 0x02, 0x4c, ...ic(0), 0x47, 0x71,
                        0x04, 0x7f,
                          ...lg(22), ...ic(25), 0x74, ...lg(20), ...ic(20), 0x74, 0x72,
                          ...lg(27), ...ic(10), 0x74, 0x72, ...lg(21), ...ic(64), 0x6a, 0x72, ...ls(27), // key27
                          ...lg(7), 0x28, 0x02, 0x4c, ...lg(27), ...ic(2654435761 | 0), 0x6c, ...ic(15), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
                          ...lg(7), 0x28, 0x02, 0x60, ...ic(27), 0x74, ...lg(27), 0x72, 0x47, // 1 if NOT in global seen
                        0x05,
                          ...ic(1),
                        0x0b,
                        0x04, 0x40,
                          ...lg(25), ...ic(5), 0x74, ...lg(26), 0x6a, ...ls(27), // restore t in 27
                          ...lg(19), ...lg(37), ...lg(21), ...lg(22), ...lg(20), ...lg(27), ...lg(7),
                          ...lg(36), ...ic(255), 0x71,
                          ...lg(36), ...ic(8), 0x76, ...ic(255), 0x71,
                          ...lg(36), ...ic(16), 0x76, ...ic(255), 0x71,
                          ...lg(36), ...ic(24), 0x76,
                          0x10, fnBase + 6, 0x1a,
                        0x0b,
                      0x0b,
                    0x0b,
                  0x0b,
                  ...lg(26), ...ic(1), 0x6a, ...ls(26), 0x0c, 0,
                0x0b, 0x0b,
              0x0b,
              ...lg(25), ...ic(1), 0x6a, ...ls(25), 0x0c, 0,
            0x0b, 0x0b,
          0x0b,
        0x0b,
      0x0b,
    0x0b,
  ];

  return [
      // Only run Phase 1B if activeTileCount > 4 || uncovTotal > 256
      ...lg(7), 0x28, 0x02, 0x7c, ...ic(4), 0x4a,
      ...lg(7), 0x28, 0x02, 0x78, ...ic(256), 0x4a, 0x72,
      0x04, 0x40,
        // Collect activeTiles[0..nActive-1]
        ...ic(0), ...ls(25),
      ...ic(0), ...ls(29),
      0x03, 0x40,
        ...lg(17), ...lg(29), 0x6a, 0x2d, 0x00, 0x00,
        0x04, 0x40,
          ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(25), ...ic(1), 0x74, 0x6a, ...lg(29), 0x3b, 0x01, 0x00,
          ...lg(25), ...ic(1), 0x6a, ...ls(25),
        0x0b,
        ...lg(29), ...ic(1), 0x6a, ...lt(29), ...ic(TILE32_CELLS), 0x48, 0x0d, 0,
      0x0b,
      ...lg(7), ...lg(25), 0x36, 0x02, 0x8c, 0x01,
      ...emitBuildUnionCells(),
      // Init fdtScaled32 (dt for dense f32, dt / 4096.0 for f64 proxy) in local 57 and f32x4/i32x4 constants in locals 43..51 for Phase 1B 4-wide sweep
      ...lg(8), 0xb2, ...lg(63), 0x04, 0x7d, ...fc32(1), 0x05, ...fc32(1 / 4096), 0x0b, 0x94, ...lt(57), 0xfd, 0x13, ...ls(43),
      ...fc32(500.0), 0xfd, 0x13, ...ls(44),
      ...fc32(400.0), 0xfd, 0x13, ...ls(45),
      ...fc32(-0.5), 0xfd, 0x13, ...ls(46),
      ...fc32(499.5), 0xfd, 0x13, ...ls(47),
      ...fc32(128.5), 0xfd, 0x13, ...ls(48),
      ...ic(128), 0xfd, 0x11, ...ls(49),
      ...fc32(0.5), 0xfd, 0x13, ...ls(50),
      ...fc32(399.5), 0xfd, 0x13, ...ls(51),
      // Mask unionSlabMask (metaPtr[46]) to slabs <= curSlab
      ...lg(7), ...lg(7), 0x28, 0x02, 0xb8, 0x01, ...ic(-1), ...ic(31), ...lg(28), 0x6b, 0x76, 0x71, 0x36, 0x02, 0xb8, 0x01,
      // Zero tileIdleSlabs[0..799] (50 x 16B = 800B) if metaPtr[58] != 0
      ...lg(7), 0x28, 0x02, 0xe8, 0x01, ...lt(35), ...ic(0), 0x47,
      0x04, 0x40,
        ...ic(0), ...ls(29),
        0x03, 0x40,
          ...lg(35), ...lg(29), 0x6a, ...vc32(0, 0, 0, 0), 0xfd, 0x0b, 0x04, 0x00,
          ...lg(29), ...ic(16), 0x6a, ...lt(29), ...ic(TILE32_CELLS), 0x48, 0x0d, 0,
        0x0b,
      0x0b,
      // Loop over set bits of unionSlabMask (metaPtr[46]) via clz
      0x02, 0x40, 0x03, 0x40,
        ...lg(7), 0x28, 0x02, 0xb8, 0x01, ...lt(35), 0x45,
        0x04, 0x40,
          ...ic(-1), ...ls(28), 0x0c, 2,
        0x0b,
        ...ic(31), ...lg(35), 0x67, 0x6b, ...ls(24), // s = 31 - clz(remMask)
        ...lg(7), ...lg(35), ...ic(1), ...lg(24), 0x74, 0x73, 0x36, 0x02, 0xb8, 0x01,
        // Zero tileDenseTouch[0..799] (first 800B of metaPtr[56]) if metaPtr[56] != 0
        ...lg(7), 0x28, 0x02, 0xe0, 0x01, ...lt(35), ...ic(0), 0x47,
        0x04, 0x40,
          ...ic(0), ...ls(29),
          0x03, 0x40,
            ...lg(35), ...lg(29), 0x6a, ...vc32(0, 0, 0, 0), 0xfd, 0x0b, 0x04, 0x00,
            ...lg(29), ...ic(16), 0x6a, ...lt(29), ...ic(TILE32_CELLS), 0x48, 0x0d, 0,
          0x0b,
        0x0b,
        // Clear slabCovAll[t] for all active tiles
        ...lg(7), 0x28, 0x02, 0x8c, 0x01, ...ls(27),
        ...ic(0), ...ls(29),
        0x02, 0x40, 0x03, 0x40,
          ...lg(29), ...lg(27), 0x4e, 0x0d, 1,
          ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(29), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00,
          ...ic(5), 0x74, ...lg(7), 0x28, 0x02, 0x34, 0x6a, ...lt(37),
          ...vc32(0, 0, 0, 0), 0xfd, 0x0b, 0x04, 0x00,
          ...lg(37), ...vc32(0, 0, 0, 0), 0xfd, 0x0b, 0x04, 0x10,
          ...lg(29), ...ic(1), 0x6a, ...ls(29), 0x0c, 0,
        0x0b, 0x0b,
        // Loop m = 0 .. nUnion - 1 (metaPtr[38] = m)
        ...lg(7), ...ic(0), 0x36, 0x02, 0x98, 0x01,
        0x02, 0x40, 0x03, 0x40,
          ...lg(7), 0x28, 0x02, 0x98, 0x01, ...lt(29), ...lg(7), 0x28, 0x02, 0x90, 0x01, 0x4e, 0x0d, 1,
          ...lg(7), 0x28, 0x02, 0x80, 0x01, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(29), // cell in 29
          // Skip cell if !(cellSlabMask[cell] & (1 << s)) or !(unionRowMask[cell] & activeRowMask) or !(unionColMask[cell] & activeColMask)
          ...lg(7), 0x28, 0x02, 0xb0, 0x01, ...lt(36), ...ic(0), 0x47,
          0x04, 0x7f, ...lg(36), ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ic(1), ...lg(24), 0x74, 0x71, ...ic(0), 0x47, 0x05, ...ic(1), 0x0b,
          ...lg(7), 0x28, 0x02, 0xbc, 0x01, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(33), 0x71, ...lt(35), ...ic(0), 0x47, 0x71,
          ...lg(7), 0x28, 0x02, 0xc0, 0x01, ...lg(29), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(34), 0x71, ...lt(36), ...ic(0), 0x47, 0x71,
          0x04, 0x40,
          ...lg(7), ...lg(35), 0x36, 0x02, 0xd8, 0x01, // cellRowMask in metaPtr[54]
          ...lg(7), ...lg(36), 0x36, 0x02, 0xdc, 0x01, // cellColMask in metaPtr[55]
          ...lg(7), 0x28, 0x02, 0xc4, 0x01, ...lg(29), ...ic(3), 0x74, 0x6a, ...ls(37),
          ...lg(7), ...lg(37), 0x28, 0x02, 0x00, 0x36, 0x02, 0xcc, 0x01, // ub0 in metaPtr[51]
          ...lg(7), ...lg(37), 0x28, 0x02, 0x04, 0x36, 0x02, 0xd0, 0x01, // ub1 in metaPtr[52]
          ...lg(29),
          ...lg(24), ...ic(TILE32_CELLS), 0x6c, 0x6a, ...ic(2), 0x74, ...lg(10), 0x6a, ...lt(37),
          0x28, 0x02, 0x00, ...ls(36), // s0 in 36
          ...lg(37), 0x28, 0x02, 0x04, ...ls(18), // s1 in 18
          ...lg(7), ...lg(18), ...lg(36), 0x6b, 0x36, 0x02, 0xf0, 0x01, // cellCount = s1 - s0 in metaPtr[60]
          ...lg(7), ...ic(0), 0x36, 0x02, 0xec, 0x01, // deadSkippedInCell = 0 in metaPtr[59]
          ...lg(7), 0x28, 0x02, 0x70, ...lt(25), ...ic(0), 0x47, // bucketProxyPtr (metaPtr[28] = 0x70)
          0x04, 0x40,
            // Backward pointer sweep (outermost -> innermost so inner rocks skip slabBest/fb writes!):
            // bpStart = bpPtr + s0*16 (in metaPtr[42] = 0xa8), bp = bpPtr + (s1 - 1)*16 (in 18)
            ...lg(7), ...lg(25), ...lg(36), ...ic(4), 0x74, 0x6a, 0x36, 0x02, 0xa8, 0x01,
            ...lg(25), ...lg(18), ...ic(1), 0x6b, ...ic(4), 0x74, 0x6a, ...ls(18), // bp cursor in 18
            // 4-wide f32x4 SIMD sweep while bp - 48 >= bpStart (16B entries: [w0, w1, w2, w3])
            ...(() => {
              const shufI32 = (i0, i1, i2, i3) => [
                0xfd, 0x0d,
                i0*4, i0*4+1, i0*4+2, i0*4+3,
                i1*4, i1*4+1, i1*4+2, i1*4+3,
                i2*4, i2*4+1, i2*4+2, i2*4+3,
                i3*4, i3*4+1, i3*4+2, i3*4+3,
              ];
              return [
                0x02, 0x40, 0x03, 0x40,
                  ...lg(18), ...ic(48), 0x6b, ...lt(35), ...lg(7), 0x28, 0x02, 0xa8, 0x01, 0x48, 0x0d, 1,
                  // Load 4 x 16B [w0, w1, w2, w3] and 4x4 transpose -> 55=w0_4, 53=w1_4, 56=w2_4, 54=w3_4
                  ...lg(35), 0xfd, 0x00, 0x02, 0, ...ls(52),
                  ...lg(35), 0xfd, 0x00, 0x02, 16, ...ls(53),
                  ...lg(35), 0xfd, 0x00, 0x02, 32, ...ls(54),
                  ...lg(35), 0xfd, 0x00, 0x02, 48, ...ls(55),
                  ...lg(52), ...lg(53), ...shufI32(0, 1, 4, 5), ...ls(56), // t0
                  ...lg(52), ...lg(53), ...shufI32(2, 3, 6, 7), ...ls(52), // t2
                  ...lg(54), ...lg(55), ...shufI32(0, 1, 4, 5), ...ls(53), // t1
                  ...lg(54), ...lg(55), ...shufI32(2, 3, 6, 7), ...ls(54), // t3
                  ...lg(56), ...lg(53), ...shufI32(0, 2, 4, 6), ...ls(55), // w0_4
                  ...lg(56), ...lg(53), ...shufI32(1, 3, 5, 7), ...ls(53), // w1_4
                  ...lg(52), ...lg(54), ...shufI32(0, 2, 4, 6), ...ls(56), // w2_4
                  ...lg(52), ...lg(54), ...shufI32(1, 3, 5, 7), ...ls(54), // w3_4
                  // x4 = x0_4 + f32x4((w2_4 << 16) >> 16) * fdtScaled32 -> 52; wrap [-0.5, 499.5)
                  ...lg(55),
                  ...lg(56), ...ic(16), 0xfd, 0xab, 0x01, ...ic(16), 0xfd, 0xac, 0x01, 0xfd, 0xfa, 0x01,
                  ...lg(43), 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01, ...ls(52),
                  ...lg(52), ...lg(44), 0xfd, 0xe4, 0x01, ...lg(52), ...lg(52), ...lg(46), 0xfd, 0x43, 0xfd, 0x52, ...ls(52),
                  ...lg(52), ...lg(44), 0xfd, 0xe5, 0x01, ...lg(52), ...lg(52), ...lg(47), 0xfd, 0x46, 0xfd, 0x52, ...lt(52),
                  ...lg(46), 0xfd, 0x43, ...lg(52), ...lg(47), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
                  0x04, 0x40,
                    ...lg(52), ...lg(52), ...lg(50), 0xfd, 0xe4, 0x01, ...lg(44), 0xfd, 0xe7, 0x01, 0xfd, 0x68, 0x01,
                    ...lg(44), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(52),
                  0x0b,
                  // ix4 -> 53 (y0_4 -> 55 before overwriting 53!)
                  ...lg(53), ...ls(55),
                  ...lg(52), ...lg(48), 0xfd, 0xe4, 0x01, 0xfd, 0xf8, 0x01, ...lg(49), 0xfd, 0xb1, 0x01, ...ls(53),
                  // seamX_mask in local 35: abs(x4 - 249.5) >= 249.985 <=> x4 <= -0.485 || x4 >= 499.485
                  ...lg(52), ...fc32(249.5), 0xfd, 0x13, 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01,
                  ...fc32(249.985), 0xfd, 0x13, 0xfd, 0x46, 0xfd, 0xa4, 0x01, ...ls(35),
                  // Coarse X check vs [0..500) & unionBox[cell] X (ub0=metaPtr[51], ub1=metaPtr[52]) | seamX_mask
                  ...lg(53), ...ic(64), 0xfd, 0x11, 0xfd, 0xae, 0x01, ...vc32(0, 0, 0, 0), 0xfd, 0x3f,
                  ...lg(53), ...ic(501), 0xfd, 0x11, 0xfd, 0x39, 0xfd, 0x4e,
                  ...lg(53), ...ic(64), 0xfd, 0x11, 0xfd, 0xae, 0x01, ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3f, 0xfd, 0x4e,
                  ...lg(53), ...ic(1), 0xfd, 0x11, 0xfd, 0xb1, 0x01, ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3d, 0xfd, 0x4e,
                  0xfd, 0xa4, 0x01, ...lg(35), 0x72,
                  0x04, 0x40,
                    // y4 = y0_4 (55) - f32x4(w2_4 >> 16) * fdtScaled32 -> 55; vsz -> 56; vszF32 -> 54
                    ...lg(55),
                    ...lg(56), ...ic(16), 0xfd, 0xac, 0x01, 0xfd, 0xfa, 0x01,
                    ...lg(43), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(55),
                    ...vc32(0x40302018, 0, 0, 0),
                    ...lg(54), ...ic(25), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e,
                    0xfd, 0x0e, ...ic(255), 0xfd, 0x11, 0xfd, 0x4e, ...ls(56), // vsz in 56
                    ...lg(56), 0xfd, 0xfa, 0x01, ...ls(54), // vszF32 in 54
                    // Wrap y4 (55) against y4 - vszF32 (54) in [-0.5, 399.5)
                    ...lg(55), ...lg(45), 0xfd, 0xe4, 0x01, ...lg(55), ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(46), 0xfd, 0x43, 0xfd, 0x52, ...ls(55),
                    ...lg(55), ...lg(45), 0xfd, 0xe5, 0x01, ...lg(55), ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(51), 0xfd, 0x46, 0xfd, 0x52, ...ls(55),
                    ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(46), 0xfd, 0x43,
                    ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(51), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
                    0x04, 0x40,
                      ...lg(55), ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(50), 0xfd, 0xe4, 0x01, ...lg(45), 0xfd, 0xe7, 0x01, 0xfd, 0x68, 0x01,
                      ...lg(45), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(55),
                    0x0b,
                    // seam_mask = seamX_mask | (abs((y4 - vszF32) - 199.5) >= 199.985) before iy4 overwrites 54
                    ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...fc32(199.5), 0xfd, 0x13, 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01,
                    ...fc32(199.985), 0xfd, 0x13, 0xfd, 0x46, 0xfd, 0xa4, 0x01, ...lg(35), 0x72, ...ls(35),
                    // iy4 -> 54
                    ...lg(55), ...lg(48), 0xfd, 0xe4, 0x01, 0xfd, 0xf8, 0x01, ...lg(49), 0xfd, 0xb1, 0x01, ...ls(54),
                    // Exact X & Y check vs [0..500), [-1..400), unionBox[cell] | seam_mask -> hitMask4 in metaPtr[53] (0xd4 0x01)
                    ...lg(7),
                    ...lg(54), ...ic(-1), 0xfd, 0x11, 0xfd, 0x3f,
                    ...lg(54), ...ic(1), 0xfd, 0x11, 0xfd, 0xae, 0x01, ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(16), 0x76, 0xfd, 0x11, 0xfd, 0x3f, 0xfd, 0x4e,
                    ...lg(54), ...lg(56), 0xfd, 0xb1, 0x01, ...ic(400), 0xfd, 0x11, 0xfd, 0x39, 0xfd, 0x4e,
                    ...lg(54), ...lg(56), 0xfd, 0xb1, 0x01, ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(16), 0x76, 0xfd, 0x11, 0xfd, 0x3d, 0xfd, 0x4e,
                    ...lg(53), ...lg(56), 0xfd, 0xae, 0x01, ...lt(56),
                    ...vc32(0, 0, 0, 0), 0xfd, 0x3f, 0xfd, 0x4e,
                    ...lg(56), ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3f, 0xfd, 0x4e,
                    ...lg(53), ...ic(501), 0xfd, 0x11, 0xfd, 0x39, 0xfd, 0x4e,
                    ...lg(53), ...ic(1), 0xfd, 0x11, 0xfd, 0xb1, 0x01, ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3d, 0xfd, 0x4e,
                    0xfd, 0xa4, 0x01, ...lg(35), 0x72, 0x36, 0x02, 0xd4, 0x01,
                    ...lg(7), 0x28, 0x02, 0xd4, 0x01,
                    0x04, 0x40,
                      ...lg(7), ...lg(52), 0xfd, 0x0b, 0x02, 0x80, 0x02,
                      ...lg(7), ...lg(55), 0xfd, 0x0b, 0x02, 0x90, 0x02,
                      ...lg(7), ...lg(53), 0xfd, 0x0b, 0x02, 0xa0, 0x02,
                      ...lg(7), ...lg(54), 0xfd, 0x0b, 0x02, 0xb0, 0x02,
                      0x02, 0x40, 0x03, 0x40,
                        ...lg(7), 0x28, 0x02, 0xd4, 0x01, ...lt(35), 0x45, 0x0d, 1,
                        ...ic(31), ...lg(35), 0x67, 0x6b, ...ls(36), // k = 31 - clz(hitMask4)
                        ...lg(7), ...lg(35), ...ic(1), ...lg(36), 0x74, 0x73, 0x36, 0x02, 0xd4, 0x01,
                        ...lg(7), ...lg(36), ...ic(2), 0x74, 0x6a, ...ls(35), // metaPtr + k*4
                        ...lg(35), 0x2a, 0x02, 0x80, 0x02, ...ls(58), // x32
                        ...lg(35), 0x2a, 0x02, 0x90, 0x02, ...ls(59), // y32
                        ...lg(35), 0x28, 0x02, 0xa0, 0x02, ...ls(37), // ix
                        ...lg(35), 0x28, 0x02, 0xb0, 0x02, ...ls(21), // iy
                        ...lg(18), ...ic(3), ...lg(36), 0x6b, ...ic(16), 0x6c, 0x6b, ...ls(35), // bp_k
                        ...lg(35), 0x28, 0x02, 0x0c, ...ls(20), // w3
                        ...lg(20), ...ic(0x01ffffff), 0x71, ...ls(19), // rIdx
                        ...lg(20), ...ic(25), 0x76, ...ic(3), 0x71, ...ls(22), // sc
                        ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(23), // sz
                        // Exact f64 X/Y fallback if lane entered near wrap seam
                        ...lg(58), ...fc32(-0.485), 0x5d, ...lg(58), ...fc32(499.485), 0x60, 0x72,
                        0x04, 0x40,
                          ...emitLoadCoordF64(1, 19), ...emitLoadCoordF64(3, 19), ...lg(38), 0xa2, 0xa0, ...lt(39),
                          ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa0, ...ls(39),
                          0x05, ...lg(39), ...fc(499.5), 0x66, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa1, ...ls(39), 0x0b, 0x0b,
                          ...lg(39), ...fc(-0.5), 0x63, ...lg(39), ...fc(499.5), 0x66, 0x72,
                          0x04, 0x40, ...lg(39), ...lg(39), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(39), 0x0b,
                          ...lg(39), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(37),
                          ...lg(39), 0xb6, ...ls(58),
                        0x0b,
                        ...lg(59), ...lg(23), 0xb2, 0x93, ...lt(61), ...fc32(-0.485), 0x5d, ...lg(61), ...fc32(399.485), 0x60, 0x72,
                        0x04, 0x40,
                          ...lg(23), 0xb7, ...ls(41),
                          ...emitLoadCoordF64(2, 19), ...emitLoadCoordF64(4, 19), ...lg(38), 0xa2, 0xa1, ...lt(40),
                          ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa0, ...ls(40),
                          0x05, ...lg(42), ...fc(399.5), 0x66, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa1, ...ls(40), 0x0b, 0x0b,
                          ...lg(40), ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, ...lg(42), ...fc(399.5), 0x66, 0x72,
                          0x04, 0x40, ...lg(40), ...lg(42), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(40), 0x0b,
                          ...lg(40), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(21),
                          ...lg(40), 0xb6, ...ls(59),
                        0x0b,
                        ...emitCheckAndBlitRock('proxy', true),
                        0x0c, 0,
                      0x0b, 0x0b,
                    0x0b,
                  0x0b,
                  ...lg(18), ...ic(64), 0x6b, ...ls(18), 0x0c, 0,
                0x0b, 0x0b,
              ];
            })(),
            0x02, 0x40, 0x03, 0x40,
              ...lg(18), ...lg(7), 0x28, 0x02, 0xa8, 0x01, 0x48, 0x0d, 1,
              ...lg(18), ...ls(35), // bp in 35
              ...lg(18), 0x28, 0x02, 0x0c, ...ls(20), // w3 in 20
              ...lg(20), ...ic(0x01ffffff), 0x71, ...ls(19), // rIdx in 19
              ...emitCheckAndBlitRock('proxy'),
              ...lg(18), ...ic(16), 0x6b, ...ls(18), 0x0c, 0,
            0x0b, 0x0b,
          0x05,
            ...lg(7), ...lg(36), 0x36, 0x02, 0xa8, 0x01,
            // Dense f32 4-wide SIMD gather sweep when isDenseF32 (local 63 != 0)
            ...lg(63),
            0x04, 0x40,
              ...(() => {
                const emitGather32 = (ptrLoc, offVecLoc) => [
                  ...lg(ptrLoc), ...lg(offVecLoc), 0xfd, 0x1b, 3, 0x6a,
                  ...lg(ptrLoc), ...lg(offVecLoc), 0xfd, 0x1b, 2, 0x6a,
                  ...lg(ptrLoc), ...lg(offVecLoc), 0xfd, 0x1b, 1, 0x6a,
                  ...lg(ptrLoc), ...lg(offVecLoc), 0xfd, 0x1b, 0, 0x6a, 0xfd, 0x5c, 0x02, 0x00,
                  0xfd, 0x56, 0x02, 0x00, 0x01,
                  0xfd, 0x56, 0x02, 0x00, 0x02,
                  0xfd, 0x56, 0x02, 0x00, 0x03,
                ];
                return [
                  0x02, 0x40, 0x03, 0x40,
                    ...lg(18), ...ic(4), 0x6b, ...lt(35), ...lg(7), 0x28, 0x02, 0xa8, 0x01, 0x48, 0x0d, 1,
                    // rOff4 = i32x4.shl(v128.load(bucketPtr + (k-4)*4), 2) -> 56
                    ...lg(11), ...lg(35), ...ic(2), 0x74, 0x6a, 0xfd, 0x00, 0x02, 0x00, ...ic(2), 0xfd, 0xab, 0x01, ...ls(56),
                    // x0_4 -> 52, vx4 -> 53; x4 = x0_4 + vx4 * fdt32 -> 52; wrap [-0.5, 499.5)
                    ...emitGather32(1, 56), ...ls(52),
                    ...lg(52),
                    ...emitGather32(3, 56), ...lg(43), 0xfd, 0xe6, 0x01,
                    0xfd, 0xe4, 0x01, ...ls(52),
                    ...lg(52), ...lg(44), 0xfd, 0xe4, 0x01, ...lg(52), ...lg(52), ...lg(46), 0xfd, 0x43, 0xfd, 0x52, ...ls(52),
                    ...lg(52), ...lg(44), 0xfd, 0xe5, 0x01, ...lg(52), ...lg(52), ...lg(47), 0xfd, 0x46, 0xfd, 0x52, ...lt(52),
                    ...lg(46), 0xfd, 0x43, ...lg(52), ...lg(47), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
                    0x04, 0x40,
                      ...lg(52), ...lg(52), ...lg(50), 0xfd, 0xe4, 0x01, ...lg(44), 0xfd, 0xe7, 0x01, 0xfd, 0x68, 0x01,
                      ...lg(44), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(52),
                    0x0b,
                    // ix4 -> 53; seamX_mask -> 35
                    ...lg(52), ...lg(48), 0xfd, 0xe4, 0x01, 0xfd, 0xf8, 0x01, ...lg(49), 0xfd, 0xb1, 0x01, ...ls(53),
                    ...lg(52), ...fc32(249.5), 0xfd, 0x13, 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01,
                    ...fc32(249.99), 0xfd, 0x13, 0xfd, 0x46, 0xfd, 0xa4, 0x01, ...ls(35),
                    // Coarse X check vs [0..500) & unionBox[cell] X | seamX_mask
                    ...lg(53), ...ic(64), 0xfd, 0x11, 0xfd, 0xae, 0x01, ...vc32(0, 0, 0, 0), 0xfd, 0x3f,
                    ...lg(53), ...ic(501), 0xfd, 0x11, 0xfd, 0x39, 0xfd, 0x4e,
                    ...lg(53), ...ic(64), 0xfd, 0x11, 0xfd, 0xae, 0x01, ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3f, 0xfd, 0x4e,
                    ...lg(53), ...ic(1), 0xfd, 0x11, 0xfd, 0xb1, 0x01, ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3d, 0xfd, 0x4e,
                    0xfd, 0xa4, 0x01, ...lg(35), 0x72,
                    0x04, 0x40,
                      // Gather p4 -> 54, y0_4 -> 55, vy4; y4 = y0_4 - vy4 * fdt32 -> 55
                      ...emitGather32(0, 56), ...ls(54),
                      ...emitGather32(2, 56), ...ls(55),
                      ...lg(55),
                      ...emitGather32(4, 56), ...lg(43), 0xfd, 0xe6, 0x01,
                      0xfd, 0xe5, 0x01, ...ls(55),
                      // aliveMask4 -> 37 (p4 > -1); vsz -> 56; vszF32 -> 54
                      ...lg(54), ...ic(-1), 0xfd, 0x11, 0xfd, 0x3f, 0xfd, 0xa4, 0x01, ...ls(37),
                      ...vc32(0x40302018, 0, 0, 0),
                      ...lg(54), ...ic(20), 0xfd, 0xad, 0x01, ...ic(3), 0xfd, 0x11, 0xfd, 0x4e,
                      0xfd, 0x0e, ...ic(255), 0xfd, 0x11, 0xfd, 0x4e, ...ls(56),
                      ...lg(56), 0xfd, 0xfa, 0x01, ...ls(54),
                      // Wrap y4 (55) against y4 - vszF32 (54) in [-0.5, 399.5)
                      ...lg(55), ...lg(45), 0xfd, 0xe4, 0x01, ...lg(55), ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(46), 0xfd, 0x43, 0xfd, 0x52, ...ls(55),
                      ...lg(55), ...lg(45), 0xfd, 0xe5, 0x01, ...lg(55), ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(51), 0xfd, 0x46, 0xfd, 0x52, ...ls(55),
                      ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(46), 0xfd, 0x43,
                      ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(51), 0xfd, 0x46, 0xfd, 0x50, 0xfd, 0xa4, 0x01,
                      0x04, 0x40,
                        ...lg(55), ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...lg(50), 0xfd, 0xe4, 0x01, ...lg(45), 0xfd, 0xe7, 0x01, 0xfd, 0x68, 0x01,
                        ...lg(45), 0xfd, 0xe6, 0x01, 0xfd, 0xe5, 0x01, ...ls(55),
                      0x0b,
                      // seam_mask = seamX_mask | (abs((y4 - vszF32) - 199.5) >= 199.99) -> 35
                      ...lg(55), ...lg(54), 0xfd, 0xe5, 0x01, ...fc32(199.5), 0xfd, 0x13, 0xfd, 0xe5, 0x01, 0xfd, 0xe0, 0x01,
                      ...fc32(199.99), 0xfd, 0x13, 0xfd, 0x46, 0xfd, 0xa4, 0x01, ...lg(35), 0x72, ...ls(35),
                      // iy4 -> 54
                      ...lg(55), ...lg(48), 0xfd, 0xe4, 0x01, 0xfd, 0xf8, 0x01, ...lg(49), 0xfd, 0xb1, 0x01, ...ls(54),
                      // Exact X & Y check vs [0..500), [-1..400), unionBox[cell] | seam_mask, masked by aliveMask4 (37) -> metaPtr[53]
                      ...lg(7),
                      ...lg(54), ...ic(-1), 0xfd, 0x11, 0xfd, 0x3f,
                      ...lg(54), ...ic(1), 0xfd, 0x11, 0xfd, 0xae, 0x01, ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(16), 0x76, 0xfd, 0x11, 0xfd, 0x3f, 0xfd, 0x4e,
                      ...lg(54), ...lg(56), 0xfd, 0xb1, 0x01, ...ic(400), 0xfd, 0x11, 0xfd, 0x39, 0xfd, 0x4e,
                      ...lg(54), ...lg(56), 0xfd, 0xb1, 0x01, ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(16), 0x76, 0xfd, 0x11, 0xfd, 0x3d, 0xfd, 0x4e,
                      ...lg(53), ...lg(56), 0xfd, 0xae, 0x01, ...lt(56),
                      ...vc32(0, 0, 0, 0), 0xfd, 0x3f, 0xfd, 0x4e,
                      ...lg(56), ...lg(7), 0x28, 0x02, 0xcc, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3f, 0xfd, 0x4e,
                      ...lg(53), ...ic(501), 0xfd, 0x11, 0xfd, 0x39, 0xfd, 0x4e,
                      ...lg(53), ...ic(1), 0xfd, 0x11, 0xfd, 0xb1, 0x01, ...lg(7), 0x28, 0x02, 0xd0, 0x01, ...ic(0xffff), 0x71, 0xfd, 0x11, 0xfd, 0x3d, 0xfd, 0x4e,
                      0xfd, 0xa4, 0x01, ...lg(35), 0x72, ...lg(37), 0x71, 0x36, 0x02, 0xd4, 0x01,
                      ...lg(7), 0x28, 0x02, 0xd4, 0x01,
                      0x04, 0x40,
                        ...lg(7), ...lg(52), 0xfd, 0x0b, 0x02, 0x80, 0x02,
                        ...lg(7), ...lg(55), 0xfd, 0x0b, 0x02, 0x90, 0x02,
                        ...lg(7), ...lg(53), 0xfd, 0x0b, 0x02, 0xa0, 0x02,
                        ...lg(7), ...lg(54), 0xfd, 0x0b, 0x02, 0xb0, 0x02,
                        0x02, 0x40, 0x03, 0x40,
                          ...lg(7), 0x28, 0x02, 0xd4, 0x01, ...lt(35), 0x45, 0x0d, 1,
                          ...ic(31), ...lg(35), 0x67, 0x6b, ...ls(36), // lane = 31 - clz(hitMask4)
                          ...lg(7), ...lg(35), ...ic(1), ...lg(36), 0x74, 0x73, 0x36, 0x02, 0xd4, 0x01,
                          ...lg(7), ...lg(36), ...ic(2), 0x74, 0x6a, ...ls(35),
                          ...lg(35), 0x2a, 0x02, 0x80, 0x02, ...ls(58), // x32
                          ...lg(35), 0x2a, 0x02, 0x90, 0x02, ...ls(59), // y32
                          ...lg(35), 0x28, 0x02, 0xa0, 0x02, ...ls(37), // ix
                          ...lg(35), 0x28, 0x02, 0xb0, 0x02, ...ls(21), // iy
                          ...lg(11), ...lg(18), ...ic(4), 0x6b, ...lg(36), 0x6a, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(19), // rIdx
                          ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20), // p
                          ...ic(20), 0x76, ...ic(3), 0x71, ...ls(22), // sc
                          ...ic(0x40302018), ...lg(22), ...ic(3), 0x74, 0x76, ...ic(255), 0x71, ...ls(23), // sz
                          // Exact f64 X/Y fallback if lane entered near wrap seam
                          ...lg(58), ...fc32(-0.485), 0x5d, ...lg(58), ...fc32(499.485), 0x60, 0x72,
                          0x04, 0x40,
                            ...emitLoadCoordF64(1, 19), ...emitLoadCoordF64(3, 19), ...lg(38), 0xa2, 0xa0, ...lt(39),
                            ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa0, ...ls(39),
                            0x05, ...lg(39), ...fc(499.5), 0x66, 0x04, 0x40, ...lg(39), ...fc(500.0), 0xa1, ...ls(39), 0x0b, 0x0b,
                            ...lg(39), ...fc(-0.5), 0x63, ...lg(39), ...fc(499.5), 0x66, 0x72,
                            0x04, 0x40, ...lg(39), ...lg(39), ...fc(0.5), 0xa0, ...fc(500.0), 0xa3, 0x9d, ...fc(500.0), 0xa2, 0xa1, ...ls(39), 0x0b,
                            ...lg(39), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(37),
                            ...lg(39), 0xb6, ...ls(58),
                          0x0b,
                          ...lg(59), ...lg(23), 0xb2, 0x93, ...lt(61), ...fc32(-0.485), 0x5d, ...lg(61), ...fc32(399.485), 0x60, 0x72,
                          0x04, 0x40,
                            ...lg(23), 0xb7, ...ls(41),
                            ...emitLoadCoordF64(2, 19), ...emitLoadCoordF64(4, 19), ...lg(38), 0xa2, 0xa1, ...lt(40),
                            ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa0, ...ls(40),
                            0x05, ...lg(42), ...fc(399.5), 0x66, 0x04, 0x40, ...lg(40), ...fc(400.0), 0xa1, ...ls(40), 0x0b, 0x0b,
                            ...lg(40), ...lg(41), 0xa1, ...lt(42), ...fc(-0.5), 0x63, ...lg(42), ...fc(399.5), 0x66, 0x72,
                            0x04, 0x40, ...lg(40), ...lg(42), ...fc(0.5), 0xa0, ...fc(400.0), 0xa3, 0x9d, ...fc(400.0), 0xa2, 0xa1, ...ls(40), 0x0b,
                            ...lg(40), ...fc(128.5), 0xa0, 0xfc, 0x02, ...ic(128), 0x6b, ...ls(21),
                            ...lg(40), 0xb6, ...ls(59),
                          0x0b,
                          ...emitCheckAndBlitRock('proxy', true),
                          0x0c, 0,
                        0x0b, 0x0b,
                      0x0b,
                    0x0b,
                    ...lg(18), ...ic(4), 0x6b, ...ls(18), 0x0c, 0,
                  0x0b, 0x0b,
                ];
              })(),
            0x0b,
            ...lg(18), ...ic(1), 0x6b, ...ls(18), // k = k - 1 (tail)
            0x02, 0x40, 0x03, 0x40,
              ...lg(18), ...lg(7), 0x28, 0x02, 0xa8, 0x01, 0x48, 0x0d, 1,
              ...lg(11), ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(19), // rIdx in 19
              ...lg(9), ...lg(19), ...ic(5), 0x76, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00,
              ...ic(1), ...lg(19), ...ic(31), 0x71, 0x74, 0x71, 0x45,
              0x04, 0x40,
                ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(20),
                ...ic(0), 0x4e,
                0x04, 0x40,
                  ...emitCheckAndBlitRock('soa'),
                0x0b,
              0x0b,
              ...lg(18), ...ic(1), 0x6b, ...ls(18), 0x0c, 0,
            0x0b, 0x0b,
          0x0b,
          // If metaPtr[56] != 0 && (cellCount - deadSkippedInCell) >= 1024, mark tileDenseTouch[t] = 1 for active tiles in (cellRowMask, cellColMask)
          ...lg(7), 0x28, 0x02, 0xe0, 0x01, ...lt(35), ...ic(0), 0x47,
          ...lg(7), 0x28, 0x02, 0xf0, 0x01, ...lg(7), 0x28, 0x02, 0xec, 0x01, 0x6b, ...ic(1024), 0x4e, 0x71,
          0x04, 0x40,
            ...lg(7), 0x28, 0x02, 0xd8, 0x01, ...ls(19), // remRowMask
            ...lg(7), 0x28, 0x02, 0xdc, 0x01, ...ls(22), // cellColMask
            0x02, 0x40, 0x03, 0x40,
              ...lg(19), 0x45, 0x0d, 1,
              ...lg(19), 0x68, ...ls(18), // ty = ctz(remRowMask)
              ...lg(19), ...lg(19), ...ic(1), 0x6b, 0x71, ...ls(19), // remRowMask &= remRowMask - 1
              ...lg(7), 0x28, 0x02, 0x40, ...lg(18), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lg(22), 0x71, ...ls(21), // colRem = queryMask[ty] & cellColMask
              ...lg(18), ...ic(5), 0x74, ...ls(23), // rowBase = ty << 5
              0x02, 0x40, 0x03, 0x40,
                ...lg(21), 0x45, 0x0d, 1,
                ...lg(21), 0x68, ...ls(20), // tx = ctz(colRem)
                ...lg(21), ...lg(21), ...ic(1), 0x6b, 0x71, ...ls(21),
                ...lg(35), ...lg(23), ...lg(20), 0x6a, 0x6a, ...ic(1), 0x3a, 0x00, 0x00,
                0x0c, 0,
              0x0b, 0x0b,
              0x0c, 0,
            0x0b, 0x0b,
          0x0b,
          0x0b,
          ...lg(7), ...lg(7), 0x28, 0x02, 0x98, 0x01, ...ic(1), 0x6a, 0x36, 0x02, 0x98, 0x01, 0x0c, 0,
        0x0b, 0x0b,
        // Check slabHotHead[s] if hotInCount > 0 (save node in metaPtr[39] 0x9c)
        ...lg(30), ...ic(0), 0x4a,
        0x04, 0x40,
          ...lg(7), ...lg(7), 0x28, 0x02, 0x44, ...lg(24), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, 0x36, 0x02, 0x9c, 0x01,
          0x02, 0x40, 0x03, 0x40,
            ...lg(7), 0x28, 0x02, 0x9c, 0x01, ...lt(35), ...ic(0), 0x48, 0x0d, 1,
            ...lg(7), 0x28, 0x02, 0x14, ...lg(35), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(19),
            ...lg(0), ...lg(19), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...ls(20),
            ...emitCheckAndBlitRock('hot'),
            ...lg(7), ...lg(7), 0x28, 0x02, 0x48, ...lg(7), 0x28, 0x02, 0x9c, 0x01, ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, 0x36, 0x02, 0x9c, 0x01,
            0x0c, 0,
          0x0b, 0x0b,
        0x0b,
        // End of slab s: merge slabCovAll[t] into tcPtr[t] backward a = nActive-1 down to 0
        ...ic(0), ...ls(27), // masksDirty = 0
        ...lg(7), 0x28, 0x02, 0x8c, 0x01, ...ic(1), 0x6b, ...ls(29), // a
        0x02, 0x40, 0x03, 0x40,
          ...lg(29), ...ic(0), 0x48, 0x0d, 1,
          ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(29), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, ...ls(25), // t
          ...lg(7), 0x28, 0x02, 0x34, ...lg(25), ...ic(5), 0x74, 0x6a, ...ls(36), // slabCov + (t<<5)
          ...lg(36), 0xfd, 0x00, 0x04, 0x00, ...lg(36), 0xfd, 0x00, 0x04, 0x10, 0xfd, 0x50, 0xfd, 0x53, // any_true(slabCov)
          0x04, 0x40,
            ...lg(7), 0x28, 0x02, 0xe8, 0x01, ...lt(35), ...ic(0), 0x47,
            0x04, 0x40,
              ...lg(35), ...lg(25), 0x6a, ...ic(0), 0x3a, 0x00, 0x00,
            0x0b,
            ...lg(15), ...lg(25), ...ic(5), 0x74, 0x6a, ...ls(37), // tcPtr + (t<<5)
            ...lg(37), ...lg(37), 0xfd, 0x00, 0x04, 0x00, ...lg(36), 0xfd, 0x00, 0x04, 0x00, 0xfd, 0x50, 0xfd, 0x0b, 0x04, 0x00,
            ...lg(37), ...lg(37), 0xfd, 0x00, 0x04, 0x10, ...lg(36), 0xfd, 0x00, 0x04, 0x10, 0xfd, 0x50, 0xfd, 0x0b, 0x04, 0x10,
            ...lg(16), ...lg(25), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00, 0x45,
            0x04, 0x40,
              ...lg(17), ...lg(25), 0x6a, ...ic(0), 0x3a, 0x00, 0x00,
              ...lg(7), ...lg(7), 0x28, 0x02, 0x7c, ...ic(1), 0x6b, 0x36, 0x02, 0x7c,
              ...lg(7), 0x28, 0x02, 0x78, 0x45, 0x04, 0x40, ...lg(7), 0x28, 0x02, 0xac, 0x01, 0x0f, 0x0b,
              ...ic(1), ...ls(27),
              ...lg(7), 0x28, 0x02, 0x8c, 0x01, ...ic(1), 0x6b, ...ls(35),
              ...lg(7), ...lg(35), 0x36, 0x02, 0x8c, 0x01,
              ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(29), ...ic(1), 0x74, 0x6a,
              ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(35), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00,
              0x3b, 0x01, 0x00,
            0x0b,
          0x05,
            ...lg(7), 0x28, 0x02, 0xe8, 0x01, ...lt(35), ...ic(0), 0x47,
            ...lg(7), 0x28, 0x02, 0xe0, 0x01, ...lt(36), ...ic(0), 0x47, 0x71,
            0x04, 0x40,
              ...lg(36), ...lg(25), 0x6a, 0x2d, 0x00, 0x00,
              0x04, 0x40,
                ...lg(35), ...lg(25), 0x6a, 0x2d, 0x00, 0x00, ...ic(1), 0x6a, ...lt(37), ...ic(3), 0x4e,
                0x04, 0x40,
                  ...lg(17), ...lg(25), 0x6a, ...ic(0), 0x3a, 0x00, 0x00,
                  ...lg(7), ...lg(7), 0x28, 0x02, 0x7c, ...ic(1), 0x6b, 0x36, 0x02, 0x7c,
                  ...ic(1), ...ls(27),
                  ...lg(7), 0x28, 0x02, 0x8c, 0x01, ...ic(1), 0x6b, ...ls(35),
                  ...lg(7), ...lg(35), 0x36, 0x02, 0x8c, 0x01,
                  ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(29), ...ic(1), 0x74, 0x6a,
                  ...lg(7), 0x28, 0x02, 0x88, 0x01, ...lg(35), ...ic(1), 0x74, 0x6a, 0x2f, 0x01, 0x00,
                  0x3b, 0x01, 0x00,
                0x05,
                  ...lg(35), ...lg(25), 0x6a, ...lg(37), 0x3a, 0x00, 0x00,
                0x0b,
              0x0b,
            0x0b,
          0x0b,
          ...lg(29), ...ic(1), 0x6b, ...ls(29), 0x0c, 0,
        0x0b, 0x0b,
        ...lg(27),
        0x04, 0x40,
          ...emitRefreshMasks(),
        0x0b,
        // Handoff to Phase 2 when nActive <= 4 && s > 0, else rebuild unionCells when nActive dropped by >= 4 or every 4 slabs
        ...lg(7), 0x28, 0x02, 0x8c, 0x01, ...lt(35), ...ic(0), 0x4c,
        0x04, 0x40,
          ...ic(-1), ...ls(28), 0x0c, 2,
        0x0b,
        ...lg(24), ...ic(0), 0x4a,
        ...lg(35), ...lg(7), 0x28, 0x02, 0x94, 0x01, ...ic(1), 0x76, 0x4c,
        ...lg(7), 0x28, 0x02, 0x94, 0x01, ...lg(35), 0x6b, ...ic(4), 0x4e, 0x72,
        ...lg(24), ...ic(3), 0x71, 0x45, 0x72, 0x71,
        0x04, 0x40,
          ...emitBuildUnionCells(),
          ...lg(7), ...lg(7), 0x28, 0x02, 0xb8, 0x01, ...ic(1), ...lg(24), 0x74, ...ic(1), 0x6b, 0x71, 0x36, 0x02, 0xb8, 0x01,
        0x0b,
        ...lg(24), ...ic(1), 0x6b, ...ls(24), 0x0c, 0,
      0x0b, 0x0b,
      ...ic(-1), ...ls(28), // skip Phase 2
    0x0b,
    ...vc32(0, 0, 0, 0), ...ls(56),
  ];
}

// Helper 5 (fnBase + 9): filterCandCellsAABB(candCellsPtr, nCand, cellBoundsPtr, dt, qx, qy, entR) -> newNCand
// Params: 0..3(i32), 4..6(f64).
function buildFilterCandCellsAABBBody() {
  // Locals 7..10 (4 i32), 11..15 (5 f64)
  // 7=m, 8=out, 9=cell, 10=bPtr; 11=fdt, 12=spad, 13=lo, 14=hi, 15=tmp
  return [
    2,
    4, 0x7f,
    5, 0x7c,
    ...lg(2), 0x45, ...lg(1), ...ic(0), 0x4c, 0x72,
    0x04, 0x40, ...lg(1), 0x0f, 0x0b,
    ...lg(3), 0xb7, ...ls(11),
    ...ic(0), ...ls(7),
    ...ic(0), ...ls(8),
    0x02, 0x40, 0x03, 0x40,
      ...lg(7), ...lg(1), 0x4e, 0x0d, 1,
      ...lg(0), ...lg(7), ...ic(2), 0x74, 0x6a, 0x28, 0x02, 0x00, ...lt(9),
      ...ic(36), 0x6c, ...lg(2), 0x6a, ...ls(10),
      // spad = entR + f64(f32[bPtr + 0x20]) + 4.0 (conservative margin for f32 bounds + half-size)
      ...lg(6), ...lg(10), 0x2a, 0x02, 0x20, 0xbb, 0xa0, ...fc(4.0), 0xa0, ...ls(12),
      // xLo, xHi
      ...lg(10), 0x2a, 0x02, 0x00, 0xbb, ...lg(11), ...lg(10), 0x2a, 0x02, 0x10, 0xbb, 0xa2, 0xa0, ...lg(12), 0xa1, ...ls(13),
      ...lg(10), 0x2a, 0x02, 0x04, 0xbb, ...lg(11), ...lg(10), 0x2a, 0x02, 0x14, 0xbb, 0xa2, 0xa0, ...lg(12), 0xa0, ...ls(14),
      ...lg(4), ...lg(13), 0x66, ...lg(4), ...lg(14), 0x65, 0x71,
      ...lg(4), ...fc(500.0), 0xa0, ...lt(15), ...lg(13), 0x66, ...lg(15), ...lg(14), 0x65, 0x71, 0x72,
      ...lg(4), ...fc(500.0), 0xa1, ...lt(15), ...lg(13), 0x66, ...lg(15), ...lg(14), 0x65, 0x71, 0x72,
      0x04, 0x40,
        // yLo, yHi
        ...lg(10), 0x2a, 0x02, 0x08, 0xbb, ...lg(11), ...lg(10), 0x2a, 0x02, 0x1c, 0xbb, 0xa2, 0xa1, ...lg(12), 0xa1, ...ls(13),
        ...lg(10), 0x2a, 0x02, 0x0c, 0xbb, ...lg(11), ...lg(10), 0x2a, 0x02, 0x18, 0xbb, 0xa2, 0xa1, ...lg(12), 0xa0, ...ls(14),
        ...lg(5), ...lg(13), 0x66, ...lg(5), ...lg(14), 0x65, 0x71,
        ...lg(5), ...fc(400.0), 0xa0, ...lt(15), ...lg(13), 0x66, ...lg(15), ...lg(14), 0x65, 0x71, 0x72,
        ...lg(5), ...fc(400.0), 0xa1, ...lt(15), ...lg(13), 0x66, ...lg(15), ...lg(14), 0x65, 0x71, 0x72,
        0x04, 0x40,
          ...lg(0), ...lg(8), ...ic(2), 0x74, 0x6a, ...lg(9), 0x36, 0x02, 0x00,
          ...lg(8), ...ic(1), 0x6a, ...ls(8),
        0x0b,
      0x0b,
      ...lg(7), ...ic(1), 0x6a, ...ls(7), 0x0c, 0,
    0x0b, 0x0b,
    ...lg(8),
    0x0b,
  ];
}

export function buildTile32Functions(fnBase, typeBase) {
  const types = [
    // typeBase + 0: blitSpriteTiles (11 x i32 -> i32)
    [0x60, 11, ...new Array(11).fill(0x7f), 1, 0x7f],
    // typeBase + 1: markCircleCells800 (3 x i32, 4 x f64 -> i32)
    [0x60, 7, 0x7f, 0x7f, 0x7f, 0x7c, 0x7c, 0x7c, 0x7c, 1, 0x7f],
    // typeBase + 2: circleHit (7 x i32, 3 x f64, 1 x i32 -> i32)
    [0x60, 11, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7c, 0x7c, 0x7c, 0x7f, 1, 0x7f],
    // typeBase + 3: blitSingleTileSlab (11 x i32 -> i32)
    [0x60, 11, ...new Array(11).fill(0x7f), 1, 0x7f],
    // typeBase + 4: isTileRockDup (6 x i32 -> i32)
    [0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f],
    // typeBase + 5: filterCandCellsAABB (4 x i32, 3 x f64 -> i32)
    [0x60, 7, 0x7f, 0x7f, 0x7f, 0x7f, 0x7c, 0x7c, 0x7c, 1, 0x7f],
  ];
  const fnTypeIndices = [
    typeBase + 0, // fnBase + 0: blitSpriteTiles
    typeBase + 1, // fnBase + 1: markCircleCells800
    typeBase + 2, // fnBase + 2: circleHit
    4,            // fnBase + 3: buildEpochTile32Wasm
    4,            // fnBase + 4: queryEpochFirstHitWasm
    4,            // fnBase + 5: queryEpochAllHitsWasm
    typeBase + 3, // fnBase + 6: blitSingleTileSlab
    4,            // fnBase + 7: rasterizeRocksTile32Wasm
    typeBase + 4, // fnBase + 8: isTileRockDup
    typeBase + 5, // fnBase + 9: filterCandCellsAABB
  ];
  const exports = [
    { name: 'buildEpochTile32Wasm', fnIdx: fnBase + 3 },
    { name: 'queryEpochFirstHitWasm', fnIdx: fnBase + 4 },
    { name: 'queryEpochAllHitsWasm', fnIdx: fnBase + 5 },
    { name: 'rasterizeRocksTile32Wasm', fnIdx: fnBase + 7 },
  ];
  const bodies = [
    buildBlitSpriteTilesBody(),
    buildMarkCircleCells800Body(),
    buildCircleHitBody(),
    buildEpochTile32Body(),
    buildQueryEpochFirstHitBody(fnBase),
    buildQueryEpochAllHitsBody(fnBase),
    buildBlitSingleTileSlabBody(),
    buildRasterizeRocksTile32Body(fnBase),
    buildIsTileRockDupBody(),
    buildFilterCandCellsAABBBody(),
  ];
  return { types, fnTypeIndices, exports, bodies };
}





