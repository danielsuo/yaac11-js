// Lossless pure-JS decoders for original 1996 Y.A.A.C. v1.1 8-bit assets:
// - YAAC.PCX (ZSoft PCX v5 8-bit RLE: 500x400 title image + 256-color palette)
// - All 17 raw Fastgraph bottom-to-top .DAT sprite sheets (index 0 = transparent)
// - Runtime-generated 16-frame 2x2 thrust (pal[0x8f..0x80]) & shrapnel (pal[0x20..0x11])
// - Indexed 500x400 Fastgraph virtual buffer -> RGBA32 with 64-step palette fade.

import {
  VIRTUAL_WIDTH,
  VIRTUAL_HEIGHT,
  DIR_COUNT,
  ROCKSET_COUNT,
  FADE_STEPS,
  DEFAULTS,
} from './constants.js';
import { ROCK_PACK_BIAS } from './rocks.js';
import { isWasmSimdEnabled, WASM_VIS_OUT_CAP } from './wasm_simd.js';

const TILE8_SPAN_ROWS = [4, 5, 7, 9];
const ROCK_SIZES = [24, 32, 48, 64];

// Decode ZSoft PCX v5 8-bit single-plane file.
export function decodePcx(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.length < 128 + 769 || bytes[0] !== 0x0a || bytes[2] !== 1 || bytes[3] !== 8) {
    throw new Error('Invalid 8-bit RLE PCX header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const xmin = view.getUint16(4, true);
  const ymin = view.getUint16(6, true);
  const xmax = view.getUint16(8, true);
  const ymax = view.getUint16(10, true);
  const bpl = view.getUint16(66, true);
  const width = xmax - xmin + 1;
  const height = ymax - ymin + 1;

  const palMarker = bytes.length - 769;
  if (bytes[palMarker] !== 0x0c) {
    throw new Error('Missing 256-color PCX VGA palette marker');
  }
  const palette = new Uint8Array(768);
  palette.set(bytes.subarray(palMarker + 1, palMarker + 769));

  const decoded = new Uint8Array(bpl * height);
  let src = 128;
  let dst = 0;
  while (src < palMarker && dst < decoded.length) {
    const b = bytes[src++];
    if ((b & 0xc0) === 0xc0) {
      const count = b & 0x3f;
      const val = bytes[src++];
      const end = Math.min(dst + count, decoded.length);
      decoded.fill(val, dst, end);
      dst = end;
    } else {
      decoded[dst++] = b;
    }
  }

  // Crop top-left 500x400 Fastgraph virtual buffer (all non-zero title pixels are in [0..499]x[0..399]).
  const titlePixels = new Uint8Array(VIRTUAL_WIDTH * VIRTUAL_HEIGHT);
  const copyW = Math.min(VIRTUAL_WIDTH, width);
  const copyH = Math.min(VIRTUAL_HEIGHT, height);
  for (let y = 0; y < copyH; y++) {
    const rowStart = y * bpl;
    titlePixels.set(decoded.subarray(rowStart, rowStart + copyW), y * VIRTUAL_WIDTH);
  }

  return { width, height, palette, titlePixels };
}

// Convert one Fastgraph bottom-to-top sprite (row 0 = bottom, row h-1 = top) to top-to-bottom indexed sprite.
export function decodeSprite(bytes, offset, width, height) {
  const size = width * height;
  if (offset + size > bytes.length) {
    throw new Error(`Sprite slice out of range: offset=${offset} size=${size} len=${bytes.length}`);
  }
  const pixels = new Uint8Array(size);
  for (let dy = 0; dy < height; dy++) {
    const sy = height - 1 - dy;
    const srcOff = offset + sy * width;
    pixels.set(bytes.subarray(srcOff, srcOff + width), dy * width);
  }
  return { width, height, pixels };
}

// Decode a contiguous 1-indexed array (index 0 unused null, 1..count populated) of fixed-size sprites.
export function decodeSpriteSheet(buffer, width, height, count, byteOffset = 0) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const frameBytes = width * height;
  if (byteOffset + frameBytes * count > bytes.length) {
    throw new Error(`Sheet too small: expected ${byteOffset + frameBytes * count}, got ${bytes.length}`);
  }
  const frames = [null];
  for (let i = 0; i < count; i++) {
    frames.push(decodeSprite(bytes, byteOffset + i * frameBytes, width, height));
  }
  return frames;
}

// Decode one ROCKSETn.DAT (256,000 bytes: 32x64x64 + 32x48x48 + 32x32x32 + 32x24x24, seg4:0d23).
export function decodeRockSet(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.length !== 256000) {
    throw new Error(`Invalid ROCKSET size: expected 256000, got ${bytes.length}`);
  }
  let offset = 0;
  const set = {};
  for (const size of [64, 48, 32, 24]) {
    set[size] = decodeSpriteSheet(bytes, size, size, DIR_COUNT, offset);
    offset += DIR_COUNT * size * size;
  }
  return set;
}

// Build runtime 16-frame 2x2 thrust (0x90 - i) & shrapnel (0x21 - i) sprites (seg4:0693..0791).
export function buildParticleSprites() {
  const thrust = [null];
  const shrapnel = [null];
  for (let i = 1; i <= DEFAULTS.particleFrames; i++) {
    const tp = new Uint8Array(4);
    tp.fill(0x90 - i); // 0x8f (bright yellow-white) down to 0x80 (deep ember red)
    thrust.push({ width: 2, height: 2, pixels: tp });

    const sp = new Uint8Array(4);
    sp.fill(0x21 - i); // 0x20 .. 0x11 (greyscale ramp cooling to dark grey)
    shrapnel.push({ width: 2, height: 2, pixels: sp });
  }
  // Note: palette[0x1f] = (248,252,252) bright white, palette[0x20] = (16,8,0); preserve exact seg4:0778 index!
  return { thrust, shrapnel };
}

// Load and decode all 1996 graphical assets using a pluggable binary fetcher `loadBinary(relPath)`.
export async function loadGraphicsAssets(loadBinary) {
  const [
    pcxBuf,
    shipBuf,
    ship2Buf,
    alie1Buf,
    alie2Buf,
    alie3Buf,
    bonusBuf,
    bultBuf,
    explBuf,
    thruBuf,
    ...rockBufs
  ] = await Promise.all([
    loadBinary('data/yaac.pcx'),
    loadBinary('data/shipset.dat'),
    loadBinary('data/shipset2.dat'),
    loadBinary('data/alieset1.dat'),
    loadBinary('data/alieset2.dat'),
    loadBinary('data/alieset3.dat'),
    loadBinary('data/bonuset.dat'),
    loadBinary('data/bultset.dat'),
    loadBinary('data/explset.dat'),
    loadBinary('data/thruset.dat'),
    ...Array.from({ length: ROCKSET_COUNT }, (_, i) => loadBinary(`data/rockset${i}.dat`)),
  ]);

  const { palette, titlePixels } = decodePcx(pcxBuf);
  const thruBytes = thruBuf instanceof Uint8Array ? thruBuf : new Uint8Array(thruBuf);
  if (thruBytes.length !== 64) {
    throw new Error(`Invalid THRUSET.DAT length: ${thruBytes.length}`);
  }
  const { thrust, shrapnel } = buildParticleSprites();

  return {
    palette,
    titlePixels,
    ship: decodeSpriteSheet(shipBuf, 32, 32, DIR_COUNT),
    shipShield: decodeSpriteSheet(ship2Buf, 32, 32, DIR_COUNT),
    aliens: {
      1: decodeSpriteSheet(alie1Buf, 32, 32, DIR_COUNT), // WIMPY
      2: decodeSpriteSheet(alie2Buf, 32, 32, DIR_COUNT), // HEFTY
      3: decodeSpriteSheet(alie3Buf, 32, 32, DIR_COUNT), // MINER
    },
    bonuses: decodeSpriteSheet(bonusBuf, 24, 24, 6),
    bullets: decodeSpriteSheet(bultBuf, 8, 8, 8),
    fireballs: decodeSpriteSheet(explBuf, 24, 24, 12),
    thrust,
    shrapnel,
    rockSets: rockBufs.map((buf) => decodeRockSet(buf)),
  };
}

// Precompute contiguous non-zero (opaque) horizontal spans + 32-bit row bitmasks per sprite.
function ensureSpriteSpans(sprite) {
  if (sprite._spans && sprite._spansPixels === sprite.pixels) return sprite._spans;
  const sw = sprite.width;
  const sh = sprite.height;
  const sp = sprite.pixels;
  const rowOffsets = new Int32Array(sh + 1);
  const raw = [];
  const words = sw > 32 ? 2 : 1;
  const rowMasks = new Uint32Array(sh * words);
  for (let ry = 0; ry < sh; ry++) {
    rowOffsets[ry] = raw.length;
    const rowBase = ry * sw;
    let x = 0;
    let m0 = 0;
    let m1 = 0;
    while (x < sw) {
      while (x < sw && sp[rowBase + x] === 0) x++;
      if (x >= sw) break;
      const start = x;
      while (x < sw && sp[rowBase + x] !== 0) {
        if (x < 32) m0 |= 1 << x;
        else if (x < 64) m1 |= 1 << (x - 32);
        x++;
      }
      raw.push(start, x);
    }
    if (words === 1) {
      rowMasks[ry] = m0 >>> 0;
    } else {
      rowMasks[ry * 2] = m0 >>> 0;
      rowMasks[ry * 2 + 1] = m1 >>> 0;
    }
  }
  rowOffsets[sh] = raw.length;
  const spans = { rowOffsets, pairs: new Uint16Array(raw), rowMasks, words };
  sprite._spans = spans;
  sprite._spansPixels = sp;
  return spans;
}

// Fastgraph-exact 8-bit 500x400 indexed virtual framebuffer with palette-fade LUT.
export class IndexedFramebuffer {
  constructor(palette, width = VIRTUAL_WIDTH, height = VIRTUAL_HEIGHT) {
    this.width = width;
    this.height = height;
    this.basePalette = palette;
    this.indices = new Uint8Array(width * height);
    this.rgba = new Uint8ClampedArray(width * height * 4);
    this.rgba32 = new Uint32Array(this.rgba.buffer);
    this.lut32 = new Uint32Array(256);
    this._cachedFade = -1;
    this._wordsPerRow = Math.ceil(width / 32);
    this._covInit = new Uint32Array(this._wordsPerRow * height);
    const tailBits = width & 31;
    if (tailBits !== 0) {
      const tailPadMask = (~((1 << tailBits) - 1)) >>> 0;
      const lastW = this._wordsPerRow - 1;
      for (let y = 0; y < height; y++) {
        this._covInit[y * this._wordsPerRow + lastW] = tailPadMask;
      }
    }
    this._covMask = new Uint32Array(this._covInit.length);
    this._tile8Cols = Math.ceil(width / 8);
    this._tile8Rows = Math.ceil(height / 8);
    this._tile8Words = Math.ceil(this._tile8Cols / 32);
    this._tile8Init = new Uint8Array(this._tile8Cols * this._tile8Rows);
    this._tile8MaskInit = new Uint32Array(this._tile8Rows * this._tile8Words);
    for (let ty = 0; ty < this._tile8Rows; ty++) {
      const th = Math.min(8, height - ty * 8);
      for (let tx = 0; tx < this._tile8Cols; tx++) {
        const tw = Math.min(8, width - tx * 8);
        this._tile8Init[ty * this._tile8Cols + tx] = tw * th;
        this._tile8MaskInit[ty * this._tile8Words + (tx >> 5)] |= 1 << (tx & 31);
      }
    }
    this._tile8Left = new Uint8Array(this._tile8Init.length);
    this._tile8Mask = new Uint32Array(this._tile8MaskInit.length);
    this._seenRocks = new Uint32Array(131072);
    this._uncovered = width * height;
    this._t8orActive = false;
    this._t8orClearedCount = 0;
    if (this._tile8Words === 2 && width <= 512 && height <= 512) {
      this._m8Lo = new Uint32Array(4096);
      this._m8Hi = new Uint32Array(4096);
      for (let sc = 0; sc < 4; sc++) {
        const sz = ROCK_SIZES[sc];
        const base = sc << 10;
        for (let off = 0; off < 1024; off++) {
          const ix = off - ROCK_PACK_BIAS;
          if (ix < width && ix + sz > 0) {
            const x0 = ix < 0 ? 0 : ix;
            const x1 = ix + sz > width ? width : ix + sz;
            const tx0 = x0 >> 3;
            const tx1 = (x1 - 1) >> 3;
            const k = base | off;
            if (tx1 < 32) {
              this._m8Lo[k] = ((-1 >>> (31 - (tx1 - tx0))) << tx0) >>> 0;
            } else if (tx0 >= 32) {
              this._m8Hi[k] = ((-1 >>> (31 - (tx1 - tx0))) << (tx0 - 32)) >>> 0;
            } else {
              this._m8Lo[k] = (0xffffffff << tx0) >>> 0;
              this._m8Hi[k] = (0xffffffff >>> (63 - tx1)) >>> 0;
            }
          }
        }
      }
      this._t8p0 = new Uint32Array(96);
      this._t8p1 = new Uint32Array(96);
      this._t8or0 = new Uint32Array(512);
      this._t8or1 = new Uint32Array(512);
    } else {
      this._m8Lo = null;
      this._m8Hi = null;
      this._t8p0 = null;
      this._t8p1 = null;
      this._t8or0 = null;
      this._t8or1 = null;
    }
    this.setFade(FADE_STEPS);
  }

  // fadeLevel in 0..64 (0 = full black, 64 = full brightness; seg4:14d0..15c8).
  setFade(fadeLevel) {
    const clamped = Math.max(0, Math.min(FADE_STEPS, Math.round(fadeLevel)));
    if (clamped === this._cachedFade) return;
    this._cachedFade = clamped;
    const pal = this.basePalette;
    // Little-endian ABGR packing for RGBA ImageData.
    this.lut32[0] = 0xff000000;
    for (let i = 1; i < 256; i++) {
      const r = (pal[i * 3] * clamped) >> 6;
      const g = (pal[i * 3 + 1] * clamped) >> 6;
      const b = (pal[i * 3 + 2] * clamped) >> 6;
      this.lut32[i] = 0xff000000 | (b << 16) | (g << 8) | r;
    }
  }

  clear() {
    this.indices.fill(0);
  }

  blitFull(srcIndices) {
    this.indices.set(srcIndices);
  }

  putPixel(x, y, colorIndex) {
    if (x < 0 || x >= this.width || y < 0 || y >= this.height || colorIndex === 0) return;
    this.indices[y * this.width + x] = colorIndex;
  }

  putPixelIfEmpty(x, y, colorIndex) {
    if (x < 0 || x >= this.width || y < 0 || y >= this.height || colorIndex === 0) return;
    const idx = y * this.width + x;
    if (this.indices[idx] === 0) this.indices[idx] = colorIndex;
  }

  beginOccludedBatch() {
    this._covMask.set(this._covInit);
    this._tile8Left.set(this._tile8Init);
    this._tile8Mask.set(this._tile8MaskInit);
    this._seenRocks.fill(0);
    this._uncovered = this.width * this.height;
  }

  resetOcclusion() {
    this._covMask.set(this._covInit);
    this._tile8Left.set(this._tile8Init);
    this._tile8Mask.set(this._tile8MaskInit);
    this._uncovered = this.width * this.height;
  }

  // Fastgraph fg_move(ix, iy) + fg_clpimage(bits, w, h):
  // ix = left edge, iy = bottom edge (inclusive) -> top = iy - h + 1; color index 0 is transparent.
  drawSprite(sprite, ix, iy) {
    if (!sprite) return;
    const sw = sprite.width;
    const sh = sprite.height;
    const top = iy - sh + 1;
    const x0 = ix < 0 ? 0 : ix;
    const y0 = top < 0 ? 0 : top;
    const x1 = ix + sw > this.width ? this.width : ix + sw;
    const y1 = top + sh > this.height ? this.height : top + sh;
    if (x0 >= x1 || y0 >= y1) return;

    const { rowOffsets, pairs } = ensureSpriteSpans(sprite);
    const sp = sprite.pixels;
    const dst = this.indices;
    const fbW = this.width;
    const clipL = x0 - ix;
    const clipR = x1 - ix;

    if (clipL === 0 && clipR === sw) {
      for (let y = y0; y < y1; y++) {
        const ry = y - top;
        const dBase = y * fbW + ix;
        const sBase = ry * sw;
        const pStart = rowOffsets[ry];
        const pEnd = rowOffsets[ry + 1];
        for (let k = pStart; k < pEnd; k += 2) {
          const sx0 = pairs[k];
          const sx1 = pairs[k + 1];
          for (let x = sx0; x < sx1; x++) {
            dst[dBase + x] = sp[sBase + x];
          }
        }
      }
      return;
    }

    for (let y = y0; y < y1; y++) {
      const ry = y - top;
      const dBase = y * fbW + ix;
      const sBase = ry * sw;
      const pStart = rowOffsets[ry];
      const pEnd = rowOffsets[ry + 1];
      for (let k = pStart; k < pEnd; k += 2) {
        const sx0 = pairs[k];
        const sx1 = pairs[k + 1];
        const cx0 = sx0 > clipL ? sx0 : clipL;
        const cx1 = sx1 < clipR ? sx1 : clipR;
        for (let x = cx0; x < cx1; x++) {
          dst[dBase + x] = sp[sBase + x];
        }
      }
    }
  }

  _anyTile8Uncovered(x0, y0, x1, y1) {
    const tx0 = x0 >> 3;
    const tx1 = (x1 - 1) >> 3;
    const ty0 = y0 >> 3;
    const ty1 = (y1 - 1) >> 3;
    const tile8Mask = this._tile8Mask;
    if (this._tile8Words === 2) {
      let m0;
      let m1;
      if (tx1 < 32) {
        m0 = ((-1 >>> (31 - (tx1 - tx0))) << tx0) >>> 0;
        m1 = 0;
      } else if (tx0 >= 32) {
        m0 = 0;
        m1 = ((-1 >>> (31 - (tx1 - tx0))) << (tx0 - 32)) >>> 0;
      } else {
        m0 = (0xffffffff << tx0) >>> 0;
        m1 = (0xffffffff >>> (63 - tx1)) >>> 0;
      }
      for (let ty = ty0; ty <= ty1; ty++) {
        const mo = ty * 2;
        if (((tile8Mask[mo] & m0) | (tile8Mask[mo + 1] & m1)) !== 0) return true;
      }
      return false;
    }
    const tile8Cols = this._tile8Cols;
    const tile8Left = this._tile8Left;
    for (let ty = ty0; ty <= ty1; ty++) {
      const tRow = ty * tile8Cols;
      for (let tx = tx0; tx <= tx1; tx++) {
        if (tile8Left[tRow + tx] !== 0) return true;
      }
    }
    return false;
  }

  // Front-to-back occluded sprite draw on an initially cleared buffer:
  // writes only empty (0) pixels via 1-bit/px L1 coverage mask, 8x8 tile occlusion bitmask, and dedup tag.
  drawSpriteFrontToBack(sprite, ix, iy, dedupKey = 0) {
    if (!sprite || this._uncovered === 0) return;
    const sw = sprite.width;
    const sh = sprite.height;
    const top = iy - sh + 1;
    const x0 = ix < 0 ? 0 : ix;
    const y0 = top < 0 ? 0 : top;
    const x1 = ix + sw > this.width ? this.width : ix + sw;
    const y1 = top + sh > this.height ? this.height : top + sh;
    if (x0 >= x1 || y0 >= y1) return;

    if (!this._anyTile8Uncovered(x0, y0, x1, y1)) return;

    if (dedupKey !== 0) {
      const seen = this._seenRocks;
      const slot = Math.imul(dedupKey, 2654435761) >>> 15;
      if (seen[slot] === dedupKey) return;
      seen[slot] = dedupKey;
    }

    const w0 = x0 >> 5;
    const wMax = (x1 - 1) >> 5;
    this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, w0, wMax);
  }

  _syncT8OrAll() {
    const tile8Mask = this._tile8Mask;
    const tile8Rows = this._tile8Rows;
    const t8p0 = this._t8p0;
    const t8p1 = this._t8p1;
    t8p0.fill(0);
    t8p1.fill(0);
    for (let ty = 0; ty < tile8Rows; ty++) {
      t8p0[ty + 16] = tile8Mask[ty * 2];
      t8p1[ty + 16] = tile8Mask[ty * 2 + 1];
    }
    const t8or0 = this._t8or0;
    const t8or1 = this._t8or1;
    const maxR = tile8Rows + 16 + 8;
    for (let sc = 0; sc < 4; sc++) {
      const sr = TILE8_SPAN_ROWS[sc];
      const scBase = sc << 7;
      for (let r = 16; r <= maxR; r++) {
        let v0 = 0;
        let v1 = 0;
        for (let d = 0; d < sr; d++) {
          v0 |= t8p0[r - d];
          v1 |= t8p1[r - d];
        }
        t8or0[scBase + r] = v0 >>> 0;
        t8or1[scBase + r] = v1 >>> 0;
      }
    }
  }

  _onTile8Cleared(ty8, wordIdx) {
    this._t8orClearedCount++;
    const rBase = ty8 + 16;
    const t8p = wordIdx === 0 ? this._t8p0 : this._t8p1;
    t8p[rBase] = this._tile8Mask[ty8 * 2 + wordIdx];
    const out = wordIdx === 0 ? this._t8or0 : this._t8or1;
    const maxR = this._tile8Rows + 16 + 8;
    for (let sc = 0; sc < 4; sc++) {
      const sr = TILE8_SPAN_ROWS[sc];
      const scBase = sc << 7;
      const rEnd = Math.min(maxR + 1, rBase + sr);
      for (let r = rBase; r < rEnd; r++) {
        let v = 0;
        for (let d = 0; d < sr; d++) v |= t8p[r - d];
        out[scBase + r] = v >>> 0;
      }
    }
  }

  // Tight SoA front-to-back rock loop: skips dead/off-screen/fully-covered-tile rocks
  // in a few scalar instructions without allocating RockView wrappers.
  drawRocksSoAFrontToBack(pool, rockSet) {
    const count = pool.length;
    if (count === 0 || this._uncovered === 0) return;

    const fbW = this.width;
    const fbH = this.height;
    const seen = this._seenRocks;
    const set24 = rockSet[24];
    const set32 = rockSet[32];
    const set48 = rockSet[48];
    const set64 = rockSet[64];

    if (this._t8or0 && pool.overflow === null) {
      this._syncT8OrAll();
      this._t8orActive = true;
      const packed = pool.packed;
      const ws = pool._wasmScratch;
      if (ws && pool._wasmInst && pool._wasmInst.exports.scanVisibleRocks && isWasmSimdEnabled()) {
        if (ws.initFb !== this) {
          ws.m8Lo.set(this._m8Lo);
          ws.m8Hi.set(this._m8Hi);
          ws.initFb = this;
        }
        ws.t8or0.set(this._t8or0);
        ws.t8or1.set(this._t8or1);
        ws.seen.fill(0);
        const so = pool._wasmScratchOffsets;
        const pPtr = pool._wasmOffsets.packed;
        const visOut = ws.visOut;
        const visMeta = ws.visMeta;
        const scanFn = pool._wasmInst.exports.scanVisibleRocks;
        let cursor = count - 1;
        while (cursor >= 0 && this._uncovered > 0) {
          const prevCleared = this._t8orClearedCount;
          const visCount = scanFn(
            pPtr, cursor, so.m8Lo, so.m8Hi, so.t8or0, so.t8or1, so.seen, so.visOut, WASM_VIS_OUT_CAP, so.visMeta
          );
          cursor = visMeta[0];
          for (let k = 0; k < visCount; k++) {
            const p = packed[visOut[k]];
            const ix = ((p >>> 10) & 1023) - ROCK_PACK_BIAS;
            const iy = (p & 1023) - ROCK_PACK_BIAS;
            const sc = (p >>> 20) & 3;
            const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
            const top = iy - sz + 1;
            if (ix >= fbW || iy < 0 || ix + sz <= 0 || top >= fbH) continue;
            const x0 = ix < 0 ? 0 : ix;
            const y0 = top < 0 ? 0 : top;
            const x1 = ix + sz > fbW ? fbW : ix + sz;
            const y1 = iy + 1 > fbH ? fbH : iy + 1;
            if (!this._anyTile8Uncovered(x0, y0, x1, y1)) continue;

            const f = ((p >>> 22) & 31) + 1;
            const sheet = sc === 0 ? set24 : (sc === 1 ? set32 : (sc === 2 ? set48 : set64));
            const sprite = sheet ? sheet[f] : null;
            if (!sprite) continue;
            this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
            if (this._uncovered === 0) break;
          }
          if (cursor >= 0 && this._uncovered > 0 && this._t8orClearedCount !== prevCleared) {
            ws.t8or0.set(this._t8or0);
            ws.t8or1.set(this._t8or1);
          }
        }
        this._t8orActive = false;
        return;
      }

      const m8Lo = this._m8Lo;
      const m8Hi = this._m8Hi;
      const t8or0 = this._t8or0;
      const t8or1 = this._t8or1;
      for (let i = count - 1; i >= 0; i--) {
        const p = packed[i];
        if (p < 0) continue;
        const xKey = (p >>> 10) & 4095;
        const ty = ((p & 1023) >> 3) | ((p >>> 13) & 0x180);
        if (((t8or0[ty] & m8Lo[xKey]) | (t8or1[ty] & m8Hi[xKey])) === 0) continue;

        const key = ((p & 0x07ffffff) | 0x08000000) >>> 0;
        const slot = Math.imul(key, 2654435761) >>> 15;
        if (seen[slot] === key) continue;
        seen[slot] = key;

        const ix = ((p >>> 10) & 1023) - ROCK_PACK_BIAS;
        const iy = (p & 1023) - ROCK_PACK_BIAS;
        const sc = (p >>> 20) & 3;
        const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
        const top = iy - sz + 1;
        if (ix >= fbW || iy < 0 || ix + sz <= 0 || top >= fbH) continue;
        const x0 = ix < 0 ? 0 : ix;
        const y0 = top < 0 ? 0 : top;
        const x1 = ix + sz > fbW ? fbW : ix + sz;
        const y1 = iy + 1 > fbH ? fbH : iy + 1;
        if (!this._anyTile8Uncovered(x0, y0, x1, y1)) continue;

        const f = ((p >>> 22) & 31) + 1;
        const sheet = sc === 0 ? set24 : (sc === 1 ? set32 : (sc === 2 ? set48 : set64));
        const sprite = sheet ? sheet[f] : null;
        if (!sprite) continue;
        this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
        if (this._uncovered === 0) break;
      }
      this._t8orActive = false;
      return;
    }

    for (let i = count - 1; i >= 0 && this._uncovered > 0; i--) {
      if (pool.isDead(i)) continue;
      const ix = pool.getIx(i);
      const iy = pool.getIy(i);
      const sz = pool.getSize(i);
      const top = iy - sz + 1;
      if (ix >= fbW || iy < 0 || ix + sz <= 0 || top >= fbH) continue;

      const x0 = ix < 0 ? 0 : ix;
      const y0 = top < 0 ? 0 : top;
      const x1 = ix + sz > fbW ? fbW : ix + sz;
      const y1 = iy + 1 > fbH ? fbH : iy + 1;
      if (!this._anyTile8Uncovered(x0, y0, x1, y1)) continue;

      const f = pool.getFrame(i);
      if (ix >= -64 && ix < 960 && iy >= -64 && iy < 960) {
        const szBits = sz === 24 ? 0 : (sz === 32 ? 1 : (sz === 48 ? 2 : 3));
        const key = ((1 << 28) | (szBits << 26) | (f << 20) | ((ix + 64) << 10) | (iy + 64)) >>> 0;
        const slot = Math.imul(key, 2654435761) >>> 15;
        if (seen[slot] === key) continue;
        seen[slot] = key;
      }

      const sheet = sz === 24 ? set24 : (sz === 32 ? set32 : (sz === 48 ? set48 : (sz === 64 ? set64 : rockSet[sz])));
      const sprite = sheet ? sheet[f] : null;
      if (!sprite) continue;
      this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
    }
  }

  _blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, w0, wMax) {
    const sw = sprite.width;
    const wordsPerRow = this._wordsPerRow;
    const tile8Cols = this._tile8Cols;
    const tile8Words = this._tile8Words;
    const tile8Left = this._tile8Left;
    const tile8Mask = this._tile8Mask;
    const t8orActive = this._t8orActive;
    const spans = (sprite._spans && sprite._spansPixels === sprite.pixels)
      ? sprite._spans
      : ensureSpriteSpans(sprite);
    const rowMasks = spans.rowMasks;
    const words = spans.words;
    const sp = sprite.pixels;
    const dst = this.indices;
    const fbW = this.width;
    const cov = this._covMask;

    if (sw > 64) {
      for (let y = y0; y < y1; y++) {
        const dBase = y * fbW;
        const sBase = (y - top) * sw - ix;
        const cBase = y * wordsPerRow;
        const ty8 = y >> 3;
        const ty8Row = ty8 * tile8Cols;
        const ty8MaskRow = ty8 * tile8Words;
        for (let x = x0; x < x1; x++) {
          const c = sp[sBase + x];
          const wx = x >> 5;
          const wIdx = cBase + wx;
          const bit = 1 << (x & 31);
          if (c !== 0 && (cov[wIdx] & bit) === 0) {
            dst[dBase + x] = c;
            cov[wIdx] = (cov[wIdx] | bit) >>> 0;
            const tx = x >> 3;
            if (--tile8Left[ty8Row + tx] === 0) {
              const wordIdx = tx >> 5;
              tile8Mask[ty8MaskRow + wordIdx] &= ~(1 << (tx & 31));
              if (t8orActive) this._onTile8Cleared(ty8, wordIdx);
            }
            this._uncovered--;
          }
        }
      }
      return;
    }

    if (words === 1 && ix >= 0) {
      const bitOff = ix & 31;
      const invBitOff = 32 - bitOff;
      const twoWords = wMax > w0;
      const txBase0 = w0 << 2;
      const txBase1 = (w0 + 1) << 2;
      for (let y = y0; y < y1; y++) {
        const rm = rowMasks[y - top];
        if (rm === 0) continue;
        const cBase = y * wordsPerRow + w0;
        const m0 = (rm << bitOff) >>> 0;
        const old0 = cov[cBase];
        let diff0 = m0 & ~old0;
        if (diff0 !== 0) {
          cov[cBase] = (old0 | diff0) >>> 0;
          const ty8 = y >> 3;
          const ty8Row = ty8 * tile8Cols;
          const ty8MaskRow = ty8 * tile8Words;
          const dBase = y * fbW + (w0 << 5);
          const sBase = (y - top) * sw + ((w0 << 5) - ix);
          let n0 = 0;
          while (diff0 !== 0) {
            const lsb = diff0 & -diff0;
            const b = 31 - Math.clz32(lsb);
            dst[dBase + b] = sp[sBase + b];
            const tx = txBase0 + (b >> 3);
            if (--tile8Left[ty8Row + tx] === 0) {
              const wordIdx = tx >> 5;
              tile8Mask[ty8MaskRow + wordIdx] &= ~(1 << (tx & 31));
              if (t8orActive) this._onTile8Cleared(ty8, wordIdx);
            }
            n0++;
            diff0 ^= lsb;
          }
          this._uncovered -= n0;
        }
        if (twoWords && bitOff !== 0) {
          const m1 = rm >>> invBitOff;
          if (m1 !== 0) {
            const cBase1 = cBase + 1;
            const old1 = cov[cBase1];
            let diff1 = m1 & ~old1;
            if (diff1 !== 0) {
              cov[cBase1] = (old1 | diff1) >>> 0;
              const ty8 = y >> 3;
              const ty8Row = ty8 * tile8Cols;
              const ty8MaskRow = ty8 * tile8Words;
              const dBase = y * fbW + ((w0 + 1) << 5);
              const sBase = (y - top) * sw + (((w0 + 1) << 5) - ix);
              let n1 = 0;
              while (diff1 !== 0) {
                const lsb = diff1 & -diff1;
                const b = 31 - Math.clz32(lsb);
                dst[dBase + b] = sp[sBase + b];
                const tx = txBase1 + (b >> 3);
                if (--tile8Left[ty8Row + tx] === 0) {
                  const wordIdx = tx >> 5;
                  tile8Mask[ty8MaskRow + wordIdx] &= ~(1 << (tx & 31));
                  if (t8orActive) this._onTile8Cleared(ty8, wordIdx);
                }
                n1++;
                diff1 ^= lsb;
              }
              this._uncovered -= n1;
            }
          }
        }
      }
      return;
    }

    // General <= 64px path (handles 48px/64px and negative left-clipped ix)
    for (let y = y0; y < y1; y++) {
      const ry = y - top;
      const lo = words === 1 ? rowMasks[ry] : rowMasks[ry * 2];
      const hi = words === 1 ? 0 : rowMasks[ry * 2 + 1];
      if ((lo | hi) === 0) continue;
      const cRow = y * wordsPerRow;
      const dRow = y * fbW;
      const sRow = ry * sw;
      for (let w = w0; w <= wMax; w++) {
        const shift = (w << 5) - ix; // sprite col at bit 0 of word w
        let mw = 0;
        if (shift >= 0) {
          if (shift < 32) {
            mw = (lo >>> shift) >>> 0;
            if (shift > 0) mw = (mw | (hi << (32 - shift))) >>> 0;
          } else if (shift < 64) {
            mw = (hi >>> (shift - 32)) >>> 0;
          }
        } else {
          const lshift = -shift; // 1..31 when ix >= 0 and w === w0
          if (lshift < 32) {
            mw = (lo << lshift) >>> 0;
          }
        }
        if (mw === 0) continue;
        const cIdx = cRow + w;
        const oldW = cov[cIdx];
        let diff = mw & ~oldW;
        if (diff !== 0) {
          cov[cIdx] = (oldW | diff) >>> 0;
          const ty8 = y >> 3;
          const ty8Row = ty8 * tile8Cols;
          const ty8MaskRow = ty8 * tile8Words;
          const dBase = dRow + (w << 5);
          const sBase = sRow + shift;
          const txBase = w << 2;
          let nw = 0;
          while (diff !== 0) {
            const lsb = diff & -diff;
            const b = 31 - Math.clz32(lsb);
            dst[dBase + b] = sp[sBase + b];
            const tx = txBase + (b >> 3);
            if (--tile8Left[ty8Row + tx] === 0) {
              const wordIdx = tx >> 5;
              tile8Mask[ty8MaskRow + wordIdx] &= ~(1 << (tx & 31));
              if (t8orActive) this._onTile8Cleared(ty8, wordIdx);
            }
            nw++;
            diff ^= lsb;
          }
          this._uncovered -= nw;
        }
      }
    }
  }

  // Resolve 8-bit indices directly into caller-provided Uint32Array RGBA32 view (0 intermediate memcpy).
  presentTo(out32, fadeLevel = FADE_STEPS) {
    this.setFade(fadeLevel);
    const idx = this.indices;
    const lut = this.lut32;
    const n = idx.length;
    for (let i = 0; i < n; i++) {
      out32[i] = lut[idx[i]];
    }
    return out32;
  }

  // Resolve 8-bit indices to 32-bit RGBA buffer via active fade LUT.
  present(fadeLevel = FADE_STEPS) {
    this.presentTo(this.rgba32, fadeLevel);
    return this.rgba;
  }
}
