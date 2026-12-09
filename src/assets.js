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

    const sp = sprite.pixels;
    const dst = this.indices;
    const fbW = this.width;
    for (let y = y0; y < y1; y++) {
      let sIdx = (y - top) * sw + (x0 - ix);
      let dIdx = y * fbW + x0;
      const span = x1 - x0;
      for (let k = 0; k < span; k++) {
        const c = sp[sIdx + k];
        if (c !== 0) dst[dIdx + k] = c;
      }
    }
  }

  // Resolve 8-bit indices to 32-bit RGBA buffer via active fade LUT.
  present(fadeLevel = FADE_STEPS) {
    this.setFade(fadeLevel);
    const idx = this.indices;
    const out = this.rgba32;
    const lut = this.lut32;
    const n = idx.length;
    for (let i = 0; i < n; i++) {
      out[i] = lut[idx[i]];
    }
    return this.rgba;
  }
}
