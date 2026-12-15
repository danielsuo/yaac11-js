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
import { ROCK_PACK_BIAS, unpackRockSize } from './rocks.js';
import { isWasmSimdEnabled, WASM_VIS_OUT_CAP } from './wasm_simd.js';
import {
  buildSpriteRowMasks,
  evalAnalyticalCpuPos,
  syncEpochTile32Wasm,
} from './spatial_ballistics.js';

const TILE8_SPAN_ROWS = [4, 5, 7, 9];
const ROCK_SIZES = [24, 32, 48, 64];

export function packRockSetsRowMasks(rockSets) {
  const out = new Uint32Array(ROCKSET_COUNT * 128 * 128);
  for (let rs = 0; rs < ROCKSET_COUNT; rs++) {
    const rockSet = rockSets?.[rs];
    if (!rockSet) continue;
    const rsWordBase = rs << 14; // rs * 128 * 128
    for (let sc = 0; sc < 4; sc++) {
      const sz = ROCK_SIZES[sc];
      const sheet = rockSet[sz];
      if (!sheet) continue;
      for (let f0 = 0; f0 < 32; f0++) {
        const sprite = sheet[f0 + 1];
        if (!sprite) continue;
        const { words, rowMasks } = ensureSpriteSpans(sprite);
        const rmBase = rsWordBase + (((sc << 5) | f0) << 7);
        for (let ry = 0; ry < sz; ry++) {
          if (words === 1) {
            out[rmBase + ry * 2] = rowMasks[ry];
          } else {
            out[rmBase + ry * 2] = rowMasks[ry * 2];
            out[rmBase + ry * 2 + 1] = rowMasks[ry * 2 + 1];
          }
        }
      }
    }
  }
  return out;
}

function uploadRockSetAtlas(rockSet, ws) {
  if (ws.cachedRockSet === rockSet) return;
  const atlasPixels = ws.atlasPixels;
  const atlasMasksU32 = ws.atlasRowMasksU32;
  const atlasMasks32U32 = ws.atlasRowMasks32U32;
  for (let sc = 0; sc < 4; sc++) {
    const sz = ROCK_SIZES[sc];
    const sheet = rockSet[sz];
    for (let f0 = 0; f0 < 32; f0++) {
      const spriteId = (sc << 5) | f0;
      const pxBase = spriteId << 12;
      const rmBaseU32 = spriteId << 7;
      const rm32Base = spriteId << 6;
      const sprite = sheet ? sheet[f0 + 1] : null;
      if (!sprite) {
        atlasPixels.fill(0, pxBase, pxBase + 4096);
        atlasMasksU32.fill(0, rmBaseU32, rmBaseU32 + 128);
        if (sc < 2) atlasMasks32U32.fill(0, rm32Base, rm32Base + 64);
        continue;
      }
      const { words, rowMasks } = ensureSpriteSpans(sprite);
      const sp = sprite.pixels;
      if (sc < 2) atlasMasks32U32.fill(0, rm32Base, rm32Base + 64);
      for (let ry = 0; ry < sz; ry++) {
        atlasPixels.set(sp.subarray(ry * sz, (ry + 1) * sz), pxBase + (ry << 6));
        if (words === 1) {
          atlasMasksU32[rmBaseU32 + ry * 2] = rowMasks[ry];
          atlasMasksU32[rmBaseU32 + ry * 2 + 1] = 0;
          if (sc < 2) atlasMasks32U32[rm32Base + 16 + ry] = rowMasks[ry];
        } else {
          atlasMasksU32[rmBaseU32 + ry * 2] = rowMasks[ry * 2];
          atlasMasksU32[rmBaseU32 + ry * 2 + 1] = rowMasks[ry * 2 + 1];
        }
      }
    }
  }
  ws.cachedRockSet = rockSet;
}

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
  for (let ry = 0; ry < sh; ry++) {
    rowOffsets[ry] = raw.length;
    const rowBase = ry * sw;
    let x = 0;
    while (x < sw) {
      while (x < sw && sp[rowBase + x] === 0) x++;
      if (x >= sw) break;
      const start = x;
      while (x < sw && sp[rowBase + x] !== 0) x++;
      raw.push(start, x);
    }
  }
  rowOffsets[sh] = raw.length;
  const { wordsPerRow: words, rowMasks } = buildSpriteRowMasks(sprite);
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
    this._seenRocks = new Uint32Array(524288);
    this._uncovered = width * height;
    this._occDirty = false;
    this._seenDirty = false;
    this._t8orActive = false;
    this._t8orClearedCount = 0;
    this._tileClearedVersion = 0;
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
    this._occDirty = true;
    this._seenDirty = true;
    this._uncovered = this.width * this.height;
  }

  resetOcclusion() {
    this._occDirty = true;
    this._uncovered = this.width * this.height;
  }

  _ensureOcclusionReady(needSeen = false) {
    if (this._occDirty) {
      this._covMask.set(this._covInit);
      this._tile8Left.set(this._tile8Init);
      this._tile8Mask.set(this._tile8MaskInit);
      this._occDirty = false;
    }
    if (needSeen && this._seenDirty) {
      this._seenRocks.fill(0);
      this._seenDirty = false;
    }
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

  _anyTile8UncoveredToroidal(xLo, yLo, xHi, yHi) {
    const fbW = this.width;
    const fbH = this.height;
    const xRanges = [];
    if (xLo < 0) {
      xRanges.push([0, Math.min(fbW, xHi)]);
      xRanges.push([Math.max(0, xLo + fbW), fbW]);
    } else if (xHi > fbW) {
      xRanges.push([Math.max(0, xLo), fbW]);
      xRanges.push([0, Math.min(fbW, xHi - fbW)]);
    } else {
      xRanges.push([Math.max(0, xLo), Math.min(fbW, xHi)]);
    }
    const yRanges = [];
    if (yLo < 0) {
      yRanges.push([0, Math.min(fbH, yHi)]);
      yRanges.push([Math.max(0, yLo + fbH), fbH]);
    } else if (yHi > fbH) {
      yRanges.push([Math.max(0, yLo), fbH]);
      yRanges.push([0, Math.min(fbH, yHi - fbH)]);
    } else {
      yRanges.push([Math.max(0, yLo), Math.min(fbH, yHi)]);
    }
    for (let xi = 0; xi < xRanges.length; xi++) {
      const rx0 = xRanges[xi][0];
      const rx1 = xRanges[xi][1];
      if (rx0 >= rx1) continue;
      for (let yi = 0; yi < yRanges.length; yi++) {
        const ry0 = yRanges[yi][0];
        const ry1 = yRanges[yi][1];
        if (ry0 < ry1 && this._anyTile8Uncovered(rx0, ry0, rx1, ry1)) return true;
      }
    }
    return false;
  }

  // Front-to-back occluded sprite draw on an initially cleared buffer:
  // writes only empty (0) pixels via 1-bit/px L1 coverage mask, 8x8 tile occlusion bitmask, and dedup tag.
  drawSpriteFrontToBack(sprite, ix, iy, dedupKey = 0) {
    if (!sprite || this._uncovered === 0) return;
    this._ensureOcclusionReady(dedupKey !== 0);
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
      const slot = Math.imul(dedupKey, 2654435761) >>> 13;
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
  drawRocksSoAFrontToBack(pool, rockSet, epoch = null) {
    const count = pool.length;
    if (count === 0 || this._uncovered === 0) return;

    const fbW = this.width;
    const fbH = this.height;
    const ws = pool._wasmScratch;
    const so = pool._wasmScratchOffsets;
    const o = pool._wasmOffsets;

    if (
      fbW === 500 &&
      fbH === 400 &&
      pool.overflow === null &&
      pool.maxSize <= 64 &&
      this._uncovered === 200000 &&
      ws?.fbIndices &&
      pool._wasmInst?.exports.rasterizeRocksTile32Wasm &&
      isWasmSimdEnabled()
    ) {
      const nextSeenGen = ws._tile32SeenGen >= 3 && ws._tile32SeenGen < 31 ? ws._tile32SeenGen + 1 : 3;
      if (nextSeenGen === 3) ws.seen.fill(0);
      ws._tile32SeenGen = nextSeenGen;
      if (ws._tile32TileIter <= 0 || ws._tile32TileIter > 0x7fff0000) {
        ws._tile32TileIter = 1;
        ws.tileSeen.fill(0n);
      }
      const tileIterBase = ws._tile32TileIter;
      ws._tile32TileIter += 800;

      if (epoch && epoch.active && epoch.dt > 0) {
        if (
          epoch.useWasmTile32 &&
          epoch.dt * epoch.actualMaxSpeed < 330 &&
          syncEpochTile32Wasm(pool, epoch)
        ) {
          uploadRockSetAtlas(rockSet, ws);
          const eo = pool._wasmEpochOffsets;
          const rmI = ws.rasterMetaI32;
          const rmF = ws.rasterMetaF64;
          const maxDrift = Math.max(0, epoch.dt) * epoch.actualMaxSpeed;
          const maxHalf = epoch.maxHalf || 32;
          rmI[0] = epoch.dt | 0;
          rmI[1] = eo.hotBits;
          rmI[2] = eo.slabStart;
          rmI[3] = eo.bucketRockIdx;
          rmI[4] = eo.nonEmptyMask;
          rmI[5] = eo.hotInEpoch;
          rmI[6] = epoch._hotInCount | 0;
          rmI[7] = so.fbIndices;
          rmI[8] = so.atlasPixels;
          rmI[9] = so.atlasRowMasks;
          rmI[10] = so.tileCov;
          rmI[11] = so.tileUncov;
          rmI[12] = so.tileActive;
          rmI[13] = so.slabCov;
          rmI[14] = so.slabBest;
          rmI[15] = so.candCells;
          rmI[16] = so.queryMask;
          rmI[17] = so.slabHotHead;
          rmI[18] = so.slabHotNext;
          rmI[19] = so.seen;
          rmI[24] = nextSeenGen;
          rmI[25] = so.tileSeen;
          rmI[26] = tileIterBase;
          rmI[27] = eo.cellBounds;
          rmI[28] = epoch.bucketProxy ? (eo.bucketProxy || 0) : 0;
          rmI[32] = so.unionCells;
          rmI[33] = so.unionFlag;
          rmI[34] = so.activeTiles;
          rmI[40] = so.tileBox;
          rmI[41] = (epoch._hotInCount === 0 && pool.deadCount === 0) ? 1 : 0;
          rmI[44] = eo.cellSlabMask || 0;
          rmI[45] = 0;
          rmI[46] = 0;
          rmI[47] = so.unionRowMask;
          rmI[48] = so.unionColMask;
          rmI[49] = so.unionBox;
          rmI[50] = 0;
          rmI[56] = so.cellDenseSlabs;
          rmI[57] = 0;
          rmI[58] = epoch.epochRockCount >= 3500000 ? so.tileIdleSlabs : 0;
          rmI[59] = 0;
          rmI[60] = 0;
          rmI[61] = pool.isDenseF32 ? 1 : 0;
          rmF[10] = maxDrift;
          rmF[11] = maxHalf;
          const uncov = pool._wasmInst.exports.rasterizeRocksTile32Wasm(
            o.packed, o.x, o.y, o.vx, o.vy, epoch.epochRockCount, count, so.rasterMeta
          );
          this.indices.set(ws.fbIndices);
          this._uncovered = uncov;
          return;
        }
        this._drawRocksEpochFrontToBack(pool, rockSet, epoch);
        return;
      }

      uploadRockSetAtlas(rockSet, ws);
      const rmI = ws.rasterMetaI32;
      rmI[0] = 0;
      rmI[7] = so.fbIndices;
      rmI[8] = so.atlasPixels;
      rmI[9] = so.atlasRowMasks;
      rmI[10] = so.tileCov;
      rmI[11] = so.tileUncov;
      rmI[12] = so.tileActive;
      rmI[19] = so.seen;
      rmI[24] = nextSeenGen;
      rmI[25] = so.tileSeen;
      rmI[26] = tileIterBase;
      rmI[61] = pool.isDenseF32 ? 1 : 0;
      const uncov = pool._wasmInst.exports.rasterizeRocksTile32Wasm(
        o.packed, o.x, o.y, o.vx, o.vy, 0, count, so.rasterMeta
      );
      this.indices.set(ws.fbIndices);
      this._uncovered = uncov;
      return;
    }

    if (epoch && epoch.active && epoch.dt > 0 && pool.overflow === null) {
      this._drawRocksEpochFrontToBack(pool, rockSet, epoch);
      return;
    }

    this._ensureOcclusionReady(true);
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
            if (this._t8orClearedCount !== prevCleared && !this._anyTile8Uncovered(x0, y0, x1, y1)) continue;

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
        const slot = Math.imul(key, 2654435761) >>> 13;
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
        const slot = Math.imul(key, 2654435761) >>> 13;
        if (seen[slot] === key) continue;
        seen[slot] = key;
      }

      const sheet = sz === 24 ? set24 : (sz === 32 ? set32 : (sz === 48 ? set48 : (sz === 64 ? set64 : rockSet[sz])));
      const sprite = sheet ? sheet[f] : null;
      if (!sprite) continue;
      this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
    }
  }

  _drawRocksEpochFrontToBack(pool, rockSet, epoch) {
    const count = pool.length;
    if (count === 0 || this._uncovered === 0) return;

    this._ensureOcclusionReady(true);
    const fbW = this.width;
    const fbH = this.height;
    const seen = this._seenRocks;
    const set24 = rockSet[24];
    const set32 = rockSet[32];
    const set48 = rockSet[48];
    const set64 = rockSet[64];

    const dt = epoch.dt | 0;
    const xArr = pool.x;
    const yArr = pool.y;
    const vxArr = pool.vx;
    const vyArr = pool.vy;
    const packed = pool.packed;
    if (epoch.useWasmTile32) {
      const epCount = epoch.epochRockCount;
      for (let i = count - 1; i >= 0; i--) {
        if (this._uncovered === 0) return;
        const p = packed[i];
        if (p < 0) continue;
        let ix;
        let iy;
        let f;
        const sz = unpackRockSize(p);
        if (i < epCount && dt > 0 && ((epoch.hotBits[i >>> 5] >>> (i & 31)) & 1) === 0) {
          const ana = evalAnalyticalCpuPos(xArr[i], yArr[i], vxArr[i], vyArr[i], sz, ((p >>> 22) & 31) + 1, ((p >>> 27) & 3) - 1, dt);
          ix = ((ana.x + 128.5) | 0) - 128;
          iy = ((ana.y + 128.5) | 0) - 128;
          f = ana.frame;
        } else {
          ix = ((p >>> 10) & 1023) - ROCK_PACK_BIAS;
          iy = (p & 1023) - ROCK_PACK_BIAS;
          f = ((p >>> 22) & 31) + 1;
        }
        const top = iy - sz + 1;
        if (ix >= fbW || iy < 0 || ix + sz <= 0 || top >= fbH) continue;
        const x0 = ix < 0 ? 0 : ix;
        const y0 = top < 0 ? 0 : top;
        const x1 = ix + sz > fbW ? fbW : ix + sz;
        const y1 = iy + 1 > fbH ? fbH : iy + 1;
        if (!this._anyTile8Uncovered(x0, y0, x1, y1)) continue;
        const sheet = sz === 24 ? set24 : (sz === 32 ? set32 : (sz === 48 ? set48 : (sz === 64 ? set64 : rockSet[sz])));
        const sprite = sheet ? sheet[f] : null;
        if (!sprite) continue;
        this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
      }
      return;
    }
    const hotBits = epoch.hotBits;
    const epochRockCount = epoch.epochRockCount;
    const hasHot = epoch.hotList.length > 0;
    const cellOf = epoch.cellOf;
    const cellMinCx0 = epoch.cellMinCx0;
    const cellMaxCx0 = epoch.cellMaxCx0;
    const cellMinCy0 = epoch.cellMinCy0;
    const cellMaxCy0 = epoch.cellMaxCy0;
    const cellMinVx = epoch.cellMinVx;
    const cellMaxVx = epoch.cellMaxVx;
    const cellMinVy = epoch.cellMinVy;
    const cellMaxVy = epoch.cellMaxVy;
    const cellMaxHalf = epoch.cellMaxHalf;
    const cellStart = epoch.cellStart;
    const subStart = epoch.subStart;
    const subMinCx0 = epoch.subMinCx0;
    const subMaxCx0 = epoch.subMaxCx0;
    const subMinCy0 = epoch.subMinCy0;
    const subMaxCy0 = epoch.subMaxCy0;
    const subMinVx = epoch.subMinVx;
    const subMaxVx = epoch.subMaxVx;
    const subMinVy = epoch.subMinVy;
    const subMaxVy = epoch.subMaxVy;
    const subMaxHalf = epoch.subMaxHalf;
    const bucketRockIdx = epoch.bucketRockIdx;
    const hotList = epoch.hotList;
    if (!this._cellVis) {
      this._cellVis = new Uint8Array(208);
      this._cellVisClearVer = new Int32Array(208);
      this._visSubs = [];
      this._visSubCursor = new Int32Array(3328);
      this._visHotSorted = [];
    }
    const cellVis = this._cellVis;
    const cellVisVer = this._cellVisClearVer;
    cellVis.fill(1);
    cellVisVer.fill(-1);
    let lastSelectiveUncov = this._uncovered;
    let selectiveTries = 0;

    const useT8Or = Boolean(this._t8or0);
    if (useT8Or) {
      this._syncT8OrAll();
      this._t8orActive = true;
    }

    const ws = pool._wasmScratch;
    const we = pool._wasmEpoch;
    if (
      useT8Or &&
      dt * epoch.actualMaxSpeed < 399 &&
      pool.overflow === null &&
      fbW === 500 &&
      fbH === 400 &&
      ws &&
      we &&
      epoch._wasmPool === pool &&
      pool._wasmInst &&
      pool._wasmInst.exports.scanVisibleRocksEpoch &&
      isWasmSimdEnabled()
    ) {
      if (ws.initFb !== this) {
        ws.m8Lo.set(this._m8Lo);
        ws.m8Hi.set(this._m8Hi);
        ws.initFb = this;
      }
      ws.t8or0.set(this._t8or0);
      ws.t8or1.set(this._t8or1);
      ws.seen.fill(0);
      const bitWords = (epochRockCount + 31) >>> 5;
      if (epoch.hotBits !== we.hotBits && bitWords > 0) {
        we.hotBits.set(epoch.hotBits.subarray(0, bitWords));
      }

      const so = pool._wasmScratchOffsets;
      const eo = pool._wasmEpochOffsets;
      const o = pool._wasmOffsets;
      const visMeta = ws.visMeta;
      const visPackedOut = ws.visPackedOut;
      visMeta[0] = count - 1;
      visMeta[1] = epochRockCount;
      visMeta[2] = dt;
      visMeta[3] = WASM_VIS_OUT_CAP;
      visMeta[4] = hasHot ? 1 : 0;
      visMeta[5] = so.m8Lo;
      visMeta[6] = so.m8Hi;
      visMeta[7] = so.t8or0;
      visMeta[8] = so.t8or1;
      visMeta[9] = so.seen;
      visMeta[10] = so.visOut;
      visMeta[11] = so.visPackedOut;

      const scanEpochFn = pool.isDenseF32
        ? pool._wasmInst.exports.scanVisibleRocksEpochF32
        : pool._wasmInst.exports.scanVisibleRocksEpoch;
      let wasmSelectiveTries = 0;
      let wasmLastUncov = this._uncovered;
      while (visMeta[0] >= 0 && this._uncovered > 0) {
        const prevCleared = this._t8orClearedCount;
        const visCount = scanEpochFn(
          o.packed, o.x, o.y, o.vx, o.vy, eo.hotBits, so.visMeta
        );
        for (let k = 0; k < visCount; k++) {
          const p = visPackedOut[k];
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
          if (this._t8orClearedCount !== prevCleared && !this._anyTile8Uncovered(x0, y0, x1, y1)) continue;

          const f = ((p >>> 22) & 31) + 1;
          const sheet = sc === 0 ? set24 : (sc === 1 ? set32 : (sc === 2 ? set48 : set64));
          const sprite = sheet ? sheet[f] : null;
          if (!sprite) continue;
          this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
          if (this._uncovered === 0) break;
        }
        if (visMeta[0] >= 0 && this._uncovered > 0) {
          if (
            visMeta[0] > 8192 &&
            wasmSelectiveTries < 8 &&
            (this._uncovered <= 4096 || (this._uncovered <= 16384 && wasmLastUncov - this._uncovered >= 2048))
          ) {
            wasmLastUncov = this._uncovered;
            wasmSelectiveTries++;
            if (this._trySwitchToSelectiveCells(pool, rockSet, epoch, dt, visMeta[0])) {
              this._t8orActive = false;
              return;
            }
          }
          if (this._t8orClearedCount !== prevCleared) {
            ws.t8or0.set(this._t8or0);
            ws.t8or1.set(this._t8or1);
          }
        }
      }
      this._t8orActive = false;
      return;
    }

    const m8Lo = this._m8Lo;
    const m8Hi = this._m8Hi;
    const t8or0 = this._t8or0;
    const t8or1 = this._t8or1;

    if (dt === 0) {
      for (let i = count - 1; i >= 0 && this._uncovered > 0; i--) {
        if ((i & 4095) === 0 && (this._uncovered <= 4096 || lastSelectiveUncov - this._uncovered >= 2048) && selectiveTries < 8) {
          lastSelectiveUncov = this._uncovered;
          selectiveTries++;
          if (this._trySwitchToSelectiveCells(pool, rockSet, epoch, 0, i)) {
            this._t8orActive = false;
            return;
          }
        }
        const p = packed[i];
        if (p < 0) continue;
        if (i < epochRockCount && !(hasHot && (hotBits[i >>> 5] & (1 << (i & 31))) !== 0)) {
          const c = cellOf[i];
          if (cellVis[c] === 0 || (cellVisVer[c] !== (this._tileClearedVersion >>> 3) && !this._checkEpochCellVisible(epoch, 0, c))) continue;
        }
        if (useT8Or) {
          const xKey = (p >>> 10) & 4095;
          const ty = ((p & 1023) >> 3) | ((p >>> 13) & 0x180);
          if (((t8or0[ty] & m8Lo[xKey]) | (t8or1[ty] & m8Hi[xKey])) === 0) continue;
        }
        const key = ((p & 0x07ffffff) | 0x08000000) >>> 0;
        const slot = Math.imul(key, 2654435761) >>> 13;
        if (seen[slot] === key) continue;
        const ix = ((p >>> 10) & 1023) - 128;
        const iy = (p & 1023) - 128;
        const sc = (p >>> 20) & 3;
        const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
        const top = iy - sz + 1;
        if (ix >= fbW || iy < 0 || ix + sz <= 0 || top >= fbH) continue;
        const x0 = ix < 0 ? 0 : ix;
        const y0 = top < 0 ? 0 : top;
        const x1 = ix + sz > fbW ? fbW : ix + sz;
        const y1 = iy + 1 > fbH ? fbH : iy + 1;
        if (!useT8Or && !this._anyTile8Uncovered(x0, y0, x1, y1)) continue;
        seen[slot] = key;
        const f = ((p >>> 22) & 31) + 1;
        const sheet = sc === 0 ? set24 : (sc === 1 ? set32 : (sc === 2 ? set48 : set64));
        const sprite = sheet ? sheet[f] : null;
        if (!sprite) continue;
        this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
      }
      this._t8orActive = false;
      return;
    }

    for (let i = count - 1; i >= 0 && this._uncovered > 0; i--) {
      if ((i & 4095) === 0 && (this._uncovered <= 4096 || lastSelectiveUncov - this._uncovered >= 2048) && selectiveTries < 8) {
        lastSelectiveUncov = this._uncovered;
        selectiveTries++;
        if (this._trySwitchToSelectiveCells(pool, rockSet, epoch, dt, i)) {
          this._t8orActive = false;
          return;
        }
      }
      const p = packed[i];
      if (p < 0) continue;
      const sc = (p >>> 20) & 3;
      const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
      let ix;
      let iy;
      let f;
      if (i >= epochRockCount || (hasHot && (hotBits[i >>> 5] & (1 << (i & 31))) !== 0)) {
        ix = ((p >>> 10) & 1023) - 128;
        iy = (p & 1023) - 128;
        f = ((p >>> 22) & 31) + 1;
      } else {
        const c = cellOf[i];
        if (cellVis[c] === 0 || (cellVisVer[c] !== (this._tileClearedVersion >>> 3) && !this._checkEpochCellVisible(epoch, dt, c))) continue;
        let x = xArr[i] + vxArr[i] * dt;
        if (x < -0.5) x += fbW;
        else if (x >= fbW - 0.5) x -= fbW;
        if (x < -0.5 || x >= fbW - 0.5) x -= Math.floor((x + 0.5) / fbW) * fbW;
        let y = yArr[i] - vyArr[i] * dt;
        if (y - sz < -0.5) y += fbH;
        else if (y - sz >= fbH - 0.5) y -= fbH;
        if (y - sz < -0.5 || y - sz >= fbH - 0.5) y -= Math.floor((y - sz + 0.5) / fbH) * fbH;
        ix = ((x + 128.5) | 0) - 128;
        iy = ((y + 128.5) | 0) - 128;
        const spin = ((p >>> 27) & 3) - 1;
        f = ((((p >>> 22) & 31) + spin * dt) & 31) + 1;
      }

      const top = iy - sz + 1;
      if (ix >= fbW || iy < 0 || ix + sz <= 0 || top >= fbH) continue;
      if (useT8Or) {
        const xKey = (sc << 10) | ((ix + 128) & 1023);
        const ty = ((iy + 128) >> 3) | (sc << 7);
        if (((t8or0[ty] & m8Lo[xKey]) | (t8or1[ty] & m8Hi[xKey])) === 0) continue;
      }
      const key = ((1 << 27) | ((f - 1) << 22) | (sc << 20) | (((ix + 128) & 1023) << 10) | ((iy + 128) & 1023)) >>> 0;
      const slot = Math.imul(key, 2654435761) >>> 13;
      if (seen[slot] === key) continue;
      const x0 = ix < 0 ? 0 : ix;
      const y0 = top < 0 ? 0 : top;
      const x1 = ix + sz > fbW ? fbW : ix + sz;
      const y1 = iy + 1 > fbH ? fbH : iy + 1;
      if (!useT8Or && !this._anyTile8Uncovered(x0, y0, x1, y1)) continue;
      seen[slot] = key;

      const sheet = sc === 0 ? set24 : (sc === 1 ? set32 : (sc === 2 ? set48 : set64));
      const sprite = sheet ? sheet[f] : null;
      if (!sprite) continue;
      this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
    }
    this._t8orActive = false;
  }

  _checkEpochCellVisible(epoch, dt, c) {
    const clearVer = this._tileClearedVersion >>> 3;
    const cellVisVer = this._cellVisClearVer;
    const cellVis = this._cellVis;
    if (cellVisVer[c] === clearVer) return cellVis[c] !== 0;
    cellVisVer[c] = clearVer;
    const halfPad = (epoch.cellMaxHalf[c] || 32) + 1;
    const xLo = (epoch.cellMinCx0[c] + dt * epoch.cellMinVx[c] - halfPad) | 0;
    const xHi = Math.ceil(epoch.cellMaxCx0[c] + dt * epoch.cellMaxVx[c] + halfPad);
    const yLo = (epoch.cellMinCy0[c] - dt * epoch.cellMaxVy[c] - halfPad) | 0;
    const yHi = Math.ceil(epoch.cellMaxCy0[c] - dt * epoch.cellMinVy[c] + halfPad);
    const vis = this._anyTile8UncoveredToroidal(xLo, yLo, xHi, yHi) ? 1 : 0;
    cellVis[c] = vis;
    return vis !== 0;
  }

  _blitEpochRock(pool, rockSet, epoch, dt, idx, isHot) {
    const fbW = this.width;
    const fbH = this.height;
    const p = pool.packed[idx];
    if (p < 0) return;
    const sc = (p >>> 20) & 3;
    const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
    let ix;
    let iy;
    let f;
    if (isHot || dt === 0) {
      ix = ((p >>> 10) & 1023) - 128;
      iy = (p & 1023) - 128;
      f = ((p >>> 22) & 31) + 1;
    } else {
      let x = pool.x[idx] + pool.vx[idx] * dt;
      if (x < -0.5) x += fbW;
      else if (x >= fbW - 0.5) x -= fbW;
      if (x < -0.5 || x >= fbW - 0.5) x -= Math.floor((x + 0.5) / fbW) * fbW;
      let y = pool.y[idx] - pool.vy[idx] * dt;
      if (y - sz < -0.5) y += fbH;
      else if (y - sz >= fbH - 0.5) y -= fbH;
      if (y - sz < -0.5 || y - sz >= fbH - 0.5) y -= Math.floor((y - sz + 0.5) / fbH) * fbH;
      ix = ((x + 128.5) | 0) - 128;
      iy = ((y + 128.5) | 0) - 128;
      const spin = ((p >>> 27) & 3) - 1;
      f = ((((p >>> 22) & 31) + spin * dt) & 31) + 1;
    }
    const top = iy - sz + 1;
    if (ix >= fbW || iy < 0 || ix + sz <= 0 || top >= fbH) return;
    if (this._t8orActive) {
      const xKey = (sc << 10) | ((ix + 128) & 1023);
      const ty = ((iy + 128) >> 3) | (sc << 7);
      if (((this._t8or0[ty] & this._m8Lo[xKey]) | (this._t8or1[ty] & this._m8Hi[xKey])) === 0) return;
    }
    const key = ((1 << 27) | ((f - 1) << 22) | (sc << 20) | (((ix + 128) & 1023) << 10) | ((iy + 128) & 1023)) >>> 0;
    const slot = Math.imul(key, 2654435761) >>> 13;
    const seen = this._seenRocks;
    if (seen[slot] === key) return;
    const x0 = ix < 0 ? 0 : ix;
    const y0 = top < 0 ? 0 : top;
    const x1 = ix + sz > fbW ? fbW : ix + sz;
    const y1 = iy + 1 > fbH ? fbH : iy + 1;
    if (!this._t8orActive && !this._anyTile8Uncovered(x0, y0, x1, y1)) return;
    seen[slot] = key;
    const sheet = rockSet[sz];
    const sprite = sheet ? sheet[f] : null;
    if (!sprite) return;
    this._blitOccludedSprite(sprite, ix, iy, top, x0, y0, x1, y1, x0 >> 5, (x1 - 1) >> 5);
  }

  _trySwitchToSelectiveCells(pool, rockSet, epoch, dt, maxIdx) {
    const count = pool.length;
    const packed = pool.packed;
    const hotBits = epoch.hotBits;
    const epochRockCount = epoch.epochRockCount;
    const hasHot = epoch.hotList.length > 0;
    const hotList = epoch.hotList;
    if (count - epochRockCount + hotList.length > 65536) return false;
    const cellStart = epoch.cellStart;
    const cellMinCx0 = epoch.cellMinCx0;
    const cellMaxCx0 = epoch.cellMaxCx0;
    const cellMinCy0 = epoch.cellMinCy0;
    const cellMaxCy0 = epoch.cellMaxCy0;
    const cellMinVx = epoch.cellMinVx;
    const cellMaxVx = epoch.cellMaxVx;
    const cellMinVy = epoch.cellMinVy;
    const cellMaxVy = epoch.cellMaxVy;
    const cellMaxHalf = epoch.cellMaxHalf;
    const subStart = epoch.subStart;
    const subMinCx0 = epoch.subMinCx0;
    const subMaxCx0 = epoch.subMaxCx0;
    const subMinCy0 = epoch.subMinCy0;
    const subMaxCy0 = epoch.subMaxCy0;
    const subMinVx = epoch.subMinVx;
    const subMaxVx = epoch.subMaxVx;
    const subMinVy = epoch.subMinVy;
    const subMaxVy = epoch.subMaxVy;
    const subMaxHalf = epoch.subMaxHalf;
    const bucketRockIdx = epoch.bucketRockIdx;
    const cellVis = this._cellVis;
    const cellVisVer = this._cellVisClearVer;
    const visSubs = this._visSubs;

    visSubs.length = 0;
    const clearVer = this._tileClearedVersion >>> 3;
    for (let c = 0; c < 208; c++) {
      if (cellStart[c] >= cellStart[c + 1]) {
        cellVis[c] = 0;
        cellVisVer[c] = clearVer;
        continue;
      }
      const halfPad = (cellMaxHalf[c] || 32) + 1;
      const cxLo = (cellMinCx0[c] + dt * cellMinVx[c] - halfPad) | 0;
      const cxHi = Math.ceil(cellMaxCx0[c] + dt * cellMaxVx[c] + halfPad);
      const cyLo = (cellMinCy0[c] - dt * cellMaxVy[c] - halfPad) | 0;
      const cyHi = Math.ceil(cellMaxCy0[c] - dt * cellMinVy[c] + halfPad);
      const cvis = this._anyTile8UncoveredToroidal(cxLo, cyLo, cxHi, cyHi) ? 1 : 0;
      cellVis[c] = cvis;
      cellVisVer[c] = clearVer;
      if (cvis === 0) continue;

      const sBase = c << 4;
      for (let s = sBase; s < sBase + 16; s++) {
        if (subStart[s] >= subStart[s + 1]) continue;
        const sPad = (subMaxHalf[s] || 32) + 1;
        const sxLo = (subMinCx0[s] + dt * subMinVx[s] - sPad) | 0;
        const sxHi = Math.ceil(subMaxCx0[s] + dt * subMaxVx[s] + sPad);
        const syLo = (subMinCy0[s] - dt * subMaxVy[s] - sPad) | 0;
        const syHi = Math.ceil(subMaxCy0[s] - dt * subMinVy[s] + sPad);
        if (this._anyTile8UncoveredToroidal(sxLo, syLo, sxHi, syHi)) {
          visSubs.push(s);
          if (visSubs.length > 256) return false;
        }
      }
    }

    const hotSorted = this._visHotSorted;
    hotSorted.length = 0;
    for (let k = 0; k < hotList.length; k++) {
      const idx = hotList[k];
      if (idx <= maxIdx && packed[idx] >= 0) hotSorted.push(idx);
    }
    if (hotSorted.length > 1) hotSorted.sort((a, b) => b - a);
    let hotPos = 0;
    const hotLen = hotSorted.length;

    const visCur = this._visSubCursor;
    for (let k = 0; k < visSubs.length; k++) {
      const s = visSubs[k];
      let lo = subStart[s];
      let hi = subStart[s + 1] - 1;
      let ans = lo - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        if (bucketRockIdx[mid] <= maxIdx) {
          ans = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      visCur[s] = ans;
    }

    while (this._uncovered > 0) {
      if (hotPos >= hotLen && visSubs.length === 1) {
        const s0 = visSubs[0];
        const sStart0 = subStart[s0];
        for (let cur = visCur[s0]; cur >= sStart0 && this._uncovered > 0; cur--) {
          const idx = bucketRockIdx[cur];
          if (hasHot && (hotBits[idx >>> 5] & (1 << (idx & 31))) !== 0) continue;
          this._blitEpochRock(pool, rockSet, epoch, dt, idx, false);
        }
        break;
      }
      let bestIdx = hotPos < hotLen ? hotSorted[hotPos] : -1;
      let bestStream = bestIdx !== -1 ? -2 : -1;
      for (let k = 0; k < visSubs.length; k++) {
        const s = visSubs[k];
        const cur = visCur[s];
        if (cur < subStart[s]) continue;
        const idx = bucketRockIdx[cur];
        if (idx > bestIdx) {
          bestIdx = idx;
          bestStream = k;
        }
      }
      if (bestIdx === -1) break;
      if (bestStream === -2) {
        hotPos++;
        this._blitEpochRock(pool, rockSet, epoch, dt, bestIdx, true);
      } else {
        visCur[visSubs[bestStream]]--;
        if (hasHot && (hotBits[bestIdx >>> 5] & (1 << (bestIdx & 31))) !== 0) continue;
        this._blitEpochRock(pool, rockSet, epoch, dt, bestIdx, false);
      }
    }
    return true;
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
              this._tileClearedVersion++;
              if (t8orActive) this._onTile8Cleared(ty8, wordIdx);
            }
            this._uncovered--;
          }
        }
      }
      return;
    }

    let m0 = 0xffffffff;
    let m1 = 0xffffffff;
    const useTile8Strip = tile8Words === 2;
    if (useTile8Strip) {
      const tx0 = x0 >> 3;
      const tx1 = (x1 - 1) >> 3;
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
    }
    const ty8Start = y0 >> 3;
    const ty8End = (y1 - 1) >> 3;

    if (words === 1 && ix >= 0) {
      const bitOff = ix & 31;
      const invBitOff = 32 - bitOff;
      const twoWords = wMax > w0;
      const txBase0 = w0 << 2;
      const txBase1 = (w0 + 1) << 2;
      for (let ty8 = ty8Start; ty8 <= ty8End; ty8++) {
        const ty8MaskRow = ty8 * tile8Words;
        if (useTile8Strip && ((tile8Mask[ty8MaskRow] & m0) | (tile8Mask[ty8MaskRow + 1] & m1)) === 0) continue;
        const ty8Row = ty8 * tile8Cols;
        const sy0 = ty8 << 3;
        const syStart = sy0 > y0 ? sy0 : y0;
        const syEnd = sy0 + 8 < y1 ? sy0 + 8 : y1;
        for (let y = syStart; y < syEnd; y++) {
          const rm = rowMasks[y - top];
          if (rm === 0) continue;
          const cBase = y * wordsPerRow + w0;
          const m0w = (rm << bitOff) >>> 0;
          const old0 = cov[cBase];
          let diff0 = m0w & ~old0;
          if (diff0 !== 0) {
            cov[cBase] = (old0 | diff0) >>> 0;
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
                this._tileClearedVersion++;
                if (t8orActive) this._onTile8Cleared(ty8, wordIdx);
              }
              n0++;
              diff0 ^= lsb;
            }
            this._uncovered -= n0;
          }
          if (twoWords && bitOff !== 0) {
            const m1w = rm >>> invBitOff;
            if (m1w !== 0) {
              const cBase1 = cBase + 1;
              const old1 = cov[cBase1];
              let diff1 = m1w & ~old1;
              if (diff1 !== 0) {
                cov[cBase1] = (old1 | diff1) >>> 0;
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
                    this._tileClearedVersion++;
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
      }
      return;
    }

    // General <= 64px path (handles 48px/64px and negative left-clipped ix)
    for (let ty8 = ty8Start; ty8 <= ty8End; ty8++) {
      const ty8MaskRow = ty8 * tile8Words;
      if (useTile8Strip && ((tile8Mask[ty8MaskRow] & m0) | (tile8Mask[ty8MaskRow + 1] & m1)) === 0) continue;
      const ty8Row = ty8 * tile8Cols;
      const sy0 = ty8 << 3;
      const syStart = sy0 > y0 ? sy0 : y0;
      const syEnd = sy0 + 8 < y1 ? sy0 + 8 : y1;
      for (let y = syStart; y < syEnd; y++) {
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
                this._tileClearedVersion++;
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
