/*
 * YAAC 0.1.1 asset manifest and pure decoders:
 * - data/init.py (textures, meshes, sounds)
 * - src/texturestore.cpp (24-bit Windows BMP -> OpenGL bottom-up RGB/RGBA with ac alpha)
 * - src/meshparser.cpp (.mesh primitive list parser with 0.2 point scale)
 * - src/soundengine.cpp (8-bit and 16-bit PCM WAV decoder)
 * - src/world.cpp (digital.bmp display-list font metrics & UVs)
 * - src/engine.cpp (32x32 arrow XPM crosshair cursor, hotspot 15,9)
 */

// Exact mirror of data/init.py.
export const ASSET_MANIFEST = {
  textures: [
    { file: 'digital.bmp', name: 'fonts', alpha: true },
    { file: 'player.bmp', name: 'player_tga', alpha: false },
    { file: 'can_s.bmp', name: 'can_s', alpha: false },
    { file: 'enemy01.bmp', name: 'ship', alpha: false },
    { file: 'bar.bmp', name: 'bar', alpha: true },
    { file: 'bolt.bmp', name: 'bolt', alpha: true },
    { file: 'moon.bmp', name: 'rock', alpha: false },
    { file: 'horsehead.bmp', name: 'horsehead', alpha: false },
    { file: 'explosion.bmp', name: 'explosion', alpha: true },
    { file: 'smoke.bmp', name: 'smoke', alpha: true },
    { file: 'lasergun.bmp', name: 'lasergun', alpha: false },
    { file: 'jolt.bmp', name: 'jolt', alpha: false },
    { file: 'rocket.bmp', name: 'rocket', alpha: false },
  ],
  meshes: [
    { file: 'player.mesh', name: 'player' },
    { file: 'enemy01.mesh', name: 'enemy01' },
    { file: 'lasergun.mesh', name: 'lasergun' },
    { file: 'vulcangun.mesh', name: 'vulcangun' },
    { file: 'rocketlauncher.mesh', name: 'rocketlauncher' },
    { file: 'smoke.mesh', name: 'smoke' },
    { file: 'joltcan.mesh', name: 'joltcan' },
  ],
  sounds: [
    { file: 'phaser.wav', name: 'laser' },
    { file: 'boom.wav', name: 'boom' },
    { file: 'explosion.wav', name: 'explosion' },
    { file: 'ping.wav', name: 'ping' },
    { file: 'jetPackLoop.wav', name: 'thruster' },
    { file: 'TRFgunLoop.wav', name: 'vulcan' },
    { file: 'ssThruster.wav', name: 'rocket' },
  ],
};

// Mirrors texturestore.cpp LoadBMP() + loadtexture(filename, name, ac).
// Returns bottom-up rows (row 0 = OpenGL v=0 bottom) in RGB (channels=3) or RGBA (channels=4).
export function decodeBmp(arrayBuffer, alphaChannel = false) {
  const bytes = new Uint8Array(arrayBuffer);
  const view = new DataView(arrayBuffer);
  if (bytes.length < 54 || bytes[0] !== 0x42 || bytes[1] !== 0x4d) {
    throw new Error('Invalid BMP header');
  }
  const pixelOffset = view.getUint32(10, true);
  const width = view.getInt32(18, true);
  const rawHeight = view.getInt32(22, true);
  const bpp = view.getUint16(28, true);
  const compression = view.getUint32(30, true);
  if (width <= 0 || rawHeight === 0 || bpp !== 24 || compression !== 0) {
    throw new Error(`Unsupported BMP format: ${width}x${rawHeight} ${bpp}bpp comp=${compression}`);
  }

  const topDown = rawHeight < 0;
  const height = Math.abs(rawHeight);
  const rowStride = (width * 3 + 3) & ~3;
  if (pixelOffset + rowStride * height > bytes.length) {
    throw new Error('Truncated BMP pixel data');
  }

  const channels = alphaChannel ? 4 : 3;
  const out = new Uint8Array(width * height * channels);
  let dst = 0;
  for (let row = 0; row < height; row++) {
    // OpenGL expects row 0 = bottom. Standard positive-height BMP stores bottom row first.
    // Note LoadBMP() in texturestore.cpp swaps row i with row h-1-i for i < h/2 (all YAAC BMPs have even height).
    const srcRow = topDown ? height - 1 - row : row;
    let src = pixelOffset + srcRow * rowStride;
    for (let col = 0; col < width; col++) {
      const b = bytes[src];
      const g = bytes[src + 1];
      const r = bytes[src + 2];
      src += 3;
      out[dst] = r;
      out[dst + 1] = g;
      out[dst + 2] = b;
      if (alphaChannel) {
        // texturestore.cpp:107-108:
        // int alpha = (r + g + b) * 2;
        // data[t*4+3] = alpha > 128 ? 255 : alpha;
        const alpha = (r + g + b) * 2;
        out[dst + 3] = alpha > 128 ? 255 : alpha;
        dst += 4;
      } else {
        dst += 3;
      }
    }
  }
  return { width, height, channels, data: out };
}

export const PRIM_MODE = {
  TRIANGLES: 'TRIANGLES',
  TRIANGLE_STRIP: 'TRIANGLE_STRIP',
  TRIANGLE_FAN: 'TRIANGLE_FAN',
};

// Mirrors meshparser.cpp mesh::add_primitive() + mesh::render().
export function parseMesh(text) {
  const lines = text.split('\n');
  let curTexture = null; // mesh::render() starts with glDisable(GL_TEXTURE_2D)
  let curNormal = [0, 0, 1];
  let curTexCoord = [0, 0];
  let curColor = null; // null means inherit current GL color (e.g. smoke.mesh)
  let active = null;
  const batches = [];

  for (let raw of lines) {
    if (raw.endsWith('\r')) raw = raw.slice(0, -1);
    if (raw.length < 4) continue;
    const cmd = raw.slice(0, 4);
    const rest = raw.slice(4);

    if (cmd === 'pnt\t') {
      const parts = rest.trim().split(/\s+/);
      const x = Math.fround(parseFloat(parts[0]) * 0.2);
      const y = Math.fround(parseFloat(parts[1]) * 0.2);
      const z = Math.fround(parseFloat(parts[2]) * 0.2);
      if (active) {
        active.positions.push(x, y, z);
        active.normals.push(curNormal[0], curNormal[1], curNormal[2]);
        active.uvs.push(curTexCoord[0], curTexCoord[1]);
        if (curColor) {
          active.colors.push(curColor[0], curColor[1], curColor[2], curColor[3]);
          active.hasExplicitColor = true;
        } else {
          active.colors.push(1, 1, 1, 1);
          active.usesInheritedColor = true;
        }
        active.count++;
      }
    } else if (cmd === 'nor\t') {
      const parts = rest.trim().split(/\s+/);
      curNormal = [
        Math.fround(parseFloat(parts[0])),
        Math.fround(parseFloat(parts[1])),
        Math.fround(parseFloat(parts[2])),
      ];
    } else if (cmd === 'tec\t') {
      const parts = rest.trim().split(/\s+/);
      curTexCoord = [
        Math.fround(parseFloat(parts[0])),
        Math.fround(parseFloat(parts[1])),
      ];
    } else if (cmd === 'col\t') {
      const parts = rest.trim().split(/\s+/);
      curColor = [
        Math.fround(parseFloat(parts[0])),
        Math.fround(parseFloat(parts[1])),
        Math.fround(parseFloat(parts[2])),
        Math.fround(parseFloat(parts[3])),
      ];
    } else if (cmd === 'tex\t') {
      // meshparser.cpp:120 strips the trailing '\n' (already removed by split).
      curTexture = rest;
    } else if (cmd === 'etx\t') {
      curTexture = null;
    } else if (cmd === 'btf\t' || cmd === 'bts\t' || cmd === 'btr\t') {
      const mode =
        cmd === 'btf\t'
          ? PRIM_MODE.TRIANGLE_FAN
          : cmd === 'bts\t'
            ? PRIM_MODE.TRIANGLE_STRIP
            : PRIM_MODE.TRIANGLES;
      active = {
        mode,
        texture: curTexture,
        positions: [],
        normals: [],
        uvs: [],
        colors: [],
        count: 0,
        hasExplicitColor: false,
        usesInheritedColor: false,
      };
    } else if (cmd === 'end\t') {
      if (active && active.count > 0) {
        batches.push({
          mode: active.mode,
          texture: active.texture,
          positions: new Float32Array(active.positions),
          normals: new Float32Array(active.normals),
          uvs: new Float32Array(active.uvs),
          colors: active.hasExplicitColor && !active.usesInheritedColor
            ? new Float32Array(active.colors)
            : null,
          count: active.count,
        });
      }
      active = null;
    }
  }

  return {
    batches,
    finalColor: curColor ? new Float32Array(curColor) : null,
  };
}

// Decodes standard uncompressed PCM RIFF/WAVE (8-bit unsigned & 16-bit signed LE).
export function decodeWav(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const view = new DataView(arrayBuffer);
  if (
    bytes.length < 44 ||
    readFourCC(bytes, 0) !== 'RIFF' ||
    readFourCC(bytes, 8) !== 'WAVE'
  ) {
    throw new Error('Invalid WAV header');
  }

  let format = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  let offset = 12;
  while (offset + 8 <= bytes.length) {
    const id = readFourCC(bytes, offset);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === 'fmt ' && size >= 16 && body + 16 <= bytes.length) {
      format = view.getUint16(body, true);
      numChannels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bitsPerSample = view.getUint16(body + 14, true);
    } else if (id === 'data') {
      dataOffset = body;
      dataSize = Math.min(size, bytes.length - body);
      break;
    }
    offset = body + size + (size & 1);
  }

  if (
    format !== 1 ||
    numChannels < 1 ||
    sampleRate < 1 ||
    (bitsPerSample !== 8 && bitsPerSample !== 16) ||
    dataOffset < 0
  ) {
    throw new Error(`Unsupported WAV PCM format: fmt=${format} ch=${numChannels} bits=${bitsPerSample}`);
  }

  const bytesPerSample = bitsPerSample >> 3;
  const frameCount = Math.floor(dataSize / (numChannels * bytesPerSample));
  const channels = Array.from({ length: numChannels }, () => new Float32Array(frameCount));

  let ptr = dataOffset;
  for (let i = 0; i < frameCount; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      if (bitsPerSample === 8) {
        channels[ch][i] = (bytes[ptr] - 128) / 128;
        ptr += 1;
      } else {
        const s = view.getInt16(ptr, true);
        channels[ch][i] = s < 0 ? s / 32768 : s / 32767;
        ptr += 2;
      }
    }
  }

  return {
    sampleRate,
    numChannels,
    bitsPerSample,
    frameCount,
    duration: frameCount / sampleRate,
    channels,
  };
}

function readFourCC(bytes, offset) {
  return String.fromCharCode(
    bytes[offset],
    bytes[offset + 1],
    bytes[offset + 2],
    bytes[offset + 3],
  );
}

// Mirrors world.cpp:58-65 gamestrlen().
export function gameStrLen(text) {
  let tot = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c >= 65 && c <= 90) tot += 32;
    else tot += 16;
  }
  return tot;
}

// Mirrors world.cpp:601-670 digital_font display lists (128 ASCII slots).
// Unmapped slots (such as ':' and '-') are null, producing zero geometry and zero cursor advance,
// identical to unpopulated OpenGL display lists created by glGenLists(128).
export function buildFontGlyphs() {
  const glyphs = new Array(128).fill(null);
  const ZERO = '0'.charCodeAt(0);
  const LOWER_A = 'a'.charCodeAt(0);
  const UPPER_A = 'A'.charCodeAt(0);

  // Digits 1..9, 0, ' ' ('0'-16 = 32), '.' ('0'-2 = 46)
  const fontOffsets = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, -16, -2];
  for (let tx = 0; tx < 12; tx++) {
    const cx = tx * 0.0625;
    const cy = 0;
    const code = ZERO + fontOffsets[tx];
    glyphs[code] = {
      width: 16,
      height: 32,
      advance: 16,
      u0: cx,
      v0: 1 - cy - 0.125,
      u1: cx + 0.0625,
      v1: 1 - cy,
    };
  }

  // Lowercase 'a'..'z' (16x32)
  for (let tx = 0; tx < 26; tx++) {
    const ty = Math.trunc(tx / 16);
    const sy = 0.125;
    const sx = 0.0625;
    const cx = (tx % 16) * sx;
    const cy = ty * sy + sy;
    glyphs[LOWER_A + tx] = {
      width: 16,
      height: 32,
      advance: 16,
      u0: cx,
      v0: 1 - cy - sy,
      u1: cx + sx,
      v1: 1 - cy,
    };
  }

  // Uppercase 'A'..'Z' plus '[' ('A'+26 = 91, copyright symbol glyph, 32x32)
  for (let tx = 0; tx < 27; tx++) {
    const ty = Math.trunc(tx / 8);
    const sy = 0.125;
    const sx = 0.125;
    const cx = (tx % 8) * sx;
    const cy = ty * sy + sy * 3;
    glyphs[UPPER_A + tx] = {
      width: 32,
      height: 32,
      advance: 32,
      u0: cx,
      v0: 1 - cy - sy,
      u1: cx + sx,
      v1: 1 - cy,
    };
  }

  return glyphs;
}

// Mirrors engine.cpp:37-78 arrow[] XPM cursor (32x32, hotspot 15,9).
export const CROSSHAIR_ROWS = [
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '               X                ',
  '              X.X               ',
  '              X.X               ',
  '              X.X               ',
  '           XXXX.XXXX            ',
  '          X.........X           ',
  '           XXXX.XXXX            ',
  '              X.X               ',
  '              X.X               ',
  '              X.X               ',
  '               X                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
  '                                ',
];

export const CROSSHAIR_HOTSPOT = { x: 15, y: 9 };

export function buildCrosshairRgba() {
  const rgba = new Uint8ClampedArray(32 * 32 * 4);
  for (let row = 0; row < 32; row++) {
    const line = CROSSHAIR_ROWS[row];
    for (let col = 0; col < 32; col++) {
      const ch = line[col];
      const idx = (row * 32 + col) * 4;
      if (ch === 'X') {
        rgba[idx] = 0;
        rgba[idx + 1] = 0;
        rgba[idx + 2] = 0;
        rgba[idx + 3] = 255;
      } else if (ch === '.') {
        rgba[idx] = 255;
        rgba[idx + 1] = 255;
        rgba[idx + 2] = 255;
        rgba[idx + 3] = 255;
      }
    }
  }
  return rgba;
}

export async function loadGameAssets(baseUrl = './data/') {
  const prefix = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;

  const [textures, meshes, sounds] = await Promise.all([
    Promise.all(
      ASSET_MANIFEST.textures.map(async (entry) => {
        const res = await fetch(`${prefix}${entry.file}`);
        if (!res.ok) throw new Error(`Failed to load texture ${entry.file}: ${res.status}`);
        const buf = await res.arrayBuffer();
        return { name: entry.name, alpha: entry.alpha, image: decodeBmp(buf, entry.alpha) };
      }),
    ),
    Promise.all(
      ASSET_MANIFEST.meshes.map(async (entry) => {
        const res = await fetch(`${prefix}${entry.file}`);
        if (!res.ok) throw new Error(`Failed to load mesh ${entry.file}: ${res.status}`);
        const text = await res.text();
        return { name: entry.name, mesh: parseMesh(text) };
      }),
    ),
    Promise.all(
      ASSET_MANIFEST.sounds.map(async (entry) => {
        const res = await fetch(`${prefix}${entry.file}`);
        if (!res.ok) throw new Error(`Failed to load sound ${entry.file}: ${res.status}`);
        const buf = await res.arrayBuffer();
        return { name: entry.name, wav: decodeWav(buf) };
      }),
    ),
  ]);

  return { textures, meshes, sounds };
}
