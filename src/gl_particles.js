// Hardware-GPU WebGL2 Transform Feedback + Instanced Sprite-Atlas Visual Particle Overlay.
//
// Runs purely visual particles (fireballs, shrapnel, thrust) completely GPU-resident with
// zero CPU<->GPU readback. Activated ONLY when a hardware WebGL2 context is detected;
// software renderers (SwiftShader, llvmpipe, etc.) and headless environments fall back
// automatically to the bounded SoA CPU ring buffer in src/particles.js.

import { VIRTUAL_WIDTH, VIRTUAL_HEIGHT, DEFAULTS, FADE_STEPS } from './constants.js';

export const GPU_PARTICLE_REGIONS = Object.freeze({
  fireball: Object.freeze({ kind: 0, offset: 0, capacity: 2048, maxFrame: DEFAULTS.fireballFrames, size: DEFAULTS.fireballSize }),
  shrapnel: Object.freeze({ kind: 1, offset: 2048, capacity: 16384, maxFrame: DEFAULTS.particleFrames, size: DEFAULTS.particleSize }),
  thrust: Object.freeze({ kind: 2, offset: 18432, capacity: 2048, maxFrame: DEFAULTS.particleFrames, size: DEFAULTS.particleSize }),
});

export const MOBILE_GPU_PARTICLE_REGIONS = Object.freeze({
  fireball: Object.freeze({ kind: 0, offset: 0, capacity: 512, maxFrame: DEFAULTS.fireballFrames, size: DEFAULTS.fireballSize }),
  shrapnel: Object.freeze({ kind: 1, offset: 512, capacity: 1024, maxFrame: DEFAULTS.particleFrames, size: DEFAULTS.particleSize }),
  thrust: Object.freeze({ kind: 2, offset: 1536, capacity: 512, maxFrame: DEFAULTS.particleFrames, size: DEFAULTS.particleSize }),
});

export const MAX_GPU_PARTICLES =
  GPU_PARTICLE_REGIONS.fireball.capacity +
  GPU_PARTICLE_REGIONS.shrapnel.capacity +
  GPU_PARTICLE_REGIONS.thrust.capacity; // 20,480

export const MOBILE_MAX_GPU_PARTICLES =
  MOBILE_GPU_PARTICLE_REGIONS.fireball.capacity +
  MOBILE_GPU_PARTICLE_REGIONS.shrapnel.capacity +
  MOBILE_GPU_PARTICLE_REGIONS.thrust.capacity; // 2,048

function detectMobileViewport() {
  try {
    if (typeof window !== 'undefined' && window?.matchMedia?.('(pointer: coarse)')?.matches) {
      return true;
    }
  } catch {}
  return false;
}

const FLOATS_PER_PARTICLE = 8;
const STRIDE_BYTES = FLOATS_PER_PARTICLE * 4;
const ATLAS_W = 512;
const ATLAS_H = 64;

const SOFTWARE_RENDERER_RE = /SwiftShader|llvmpipe|softpipe|Software|Microsoft Basic Render/i;

export function isSoftwareRendererName(name) {
  if (!name || typeof name !== 'string') return false;
  return SOFTWARE_RENDERER_RE.test(name);
}

export function isHardwareWebGL2(gl) {
  if (!gl || typeof gl.beginTransformFeedback !== 'function' || typeof gl.drawArraysInstanced !== 'function') {
    return false;
  }
  const hasNativeCtor = typeof WebGL2RenderingContext !== 'undefined';
  if (hasNativeCtor && !(gl instanceof WebGL2RenderingContext) && !gl.__mockHardwareWebGL2) {
    return false;
  }
  let renderer = '';
  try {
    const dbg = typeof gl.getExtension === 'function' ? gl.getExtension('WEBGL_debug_renderer_info') : null;
    if (dbg && typeof gl.getParameter === 'function') {
      renderer = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '');
    }
    if (!renderer && typeof gl.getParameter === 'function' && typeof gl.RENDERER === 'number') {
      renderer = String(gl.getParameter(gl.RENDERER) || '');
    }
  } catch {
    return false;
  }
  if (!renderer || isSoftwareRendererName(renderer)) {
    return false;
  }
  return true;
}

export function detectParticleBackend(canvas) {
  if (!canvas || typeof canvas.getContext !== 'function') {
    return { kind: 'cpu', gl: null, renderer: null };
  }
  let gl = null;
  try {
    gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
    });
  } catch {
    gl = null;
  }
  if (!isHardwareWebGL2(gl)) {
    return { kind: 'cpu', gl: null, renderer: null };
  }
  let renderer = '';
  try {
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    renderer = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '') : String(gl.getParameter(gl.RENDERER) || '');
  } catch {
    renderer = '';
  }
  return { kind: 'webgl2', gl, renderer };
}

export function buildParticleAtlasRgba(assets) {
  const rgba = new Uint8Array(ATLAS_W * ATLAS_H * 4);
  const pal = assets.palette;

  const blitSprite = (sprite, dstX, dstY) => {
    if (!sprite) return;
    const sw = sprite.width;
    const sh = sprite.height;
    const px = sprite.pixels;
    for (let y = 0; y < sh; y++) {
      const dRow = (dstY + y) * ATLAS_W + dstX;
      const sRow = y * sw;
      for (let x = 0; x < sw; x++) {
        const idx = px[sRow + x];
        if (idx === 0) continue;
        const o = (dRow + x) * 4;
        rgba[o] = pal[idx * 3];
        rgba[o + 1] = pal[idx * 3 + 1];
        rgba[o + 2] = pal[idx * 3 + 2];
        rgba[o + 3] = 255;
      }
    }
  };

  for (let f = 1; f <= DEFAULTS.fireballFrames; f++) {
    blitSprite(assets.fireballs[f], (f - 1) * DEFAULTS.fireballSize, 0);
  }
  for (let f = 1; f <= DEFAULTS.particleFrames; f++) {
    blitSprite(assets.shrapnel[f], (f - 1) * DEFAULTS.particleSize, 24);
    blitSprite(assets.thrust[f], (f - 1) * DEFAULTS.particleSize, 26);
  }
  return rgba;
}

const TF_VERT_SRC = `#version 300 es
layout(location = 0) in vec4 aState0; // x, y, vx, vy
layout(location = 1) in vec4 aState1; // frame, life, kind, size

out vec4 vState0;
out vec4 vState1;

void main() {
  float life = aState1.y;
  if (life <= 1.0) {
    vState0 = vec4(0.0);
    vState1 = vec4(aState1.x, 0.0, aState1.z, aState1.w);
    return;
  }

  float x = aState0.x + aState0.z;
  float y = aState0.y - aState0.w;
  float h = aState1.w;

  float ix = floor(x + 0.5);
  if (ix < 0.0 || ix >= ${VIRTUAL_WIDTH.toFixed(1)}) {
    x -= floor(ix / ${VIRTUAL_WIDTH.toFixed(1)}) * ${VIRTUAL_WIDTH.toFixed(1)};
    ix = floor(x + 0.5);
    if (ix < 0.0) x += ${VIRTUAL_WIDTH.toFixed(1)};
    else if (ix >= ${VIRTUAL_WIDTH.toFixed(1)}) x -= ${VIRTUAL_WIDTH.toFixed(1)};
  }

  float iy = floor(y + 0.5);
  float top = iy - h;
  if (top < 0.0 || top >= ${VIRTUAL_HEIGHT.toFixed(1)}) {
    y -= floor(top / ${VIRTUAL_HEIGHT.toFixed(1)}) * ${VIRTUAL_HEIGHT.toFixed(1)};
    iy = floor(y + 0.5);
    float wtop = iy - h;
    if (wtop < 0.0) y += ${VIRTUAL_HEIGHT.toFixed(1)};
    else if (wtop >= ${VIRTUAL_HEIGHT.toFixed(1)}) y -= ${VIRTUAL_HEIGHT.toFixed(1)};
  }

  float maxFrame = aState1.z < 0.5 ? ${DEFAULTS.fireballFrames.toFixed(1)} : ${DEFAULTS.particleFrames.toFixed(1)};
  float nextFrame = min(maxFrame, aState1.x + 1.0);

  vState0 = vec4(x, y, aState0.zw);
  vState1 = vec4(nextFrame, life - 1.0, aState1.z, h);
}
`;

const TF_FRAG_SRC = `#version 300 es
precision lowp float;
void main() {}
`;

const DRAW_VERT_SRC = `#version 300 es
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec4 aState0; // x, y, vx, vy
layout(location = 2) in vec4 aState1; // frame, life, kind, size

uniform vec3 uLayerMask;

out vec2 vUv;

void main() {
  float life = aState1.y;
  int kind = int(aState1.z + 0.5);
  float enabled = kind == 0 ? uLayerMask.x : (kind == 1 ? uLayerMask.y : uLayerMask.z);
  if (life <= 0.0 || enabled < 0.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vUv = vec2(0.0);
    return;
  }

  float sz = aState1.w;
  float ix = floor(aState0.x + 0.5);
  float iy = floor(aState0.y + 0.5);
  float topPx = iy - sz + 1.0;

  vec2 px = vec2(ix, topPx) + aCorner * sz;
  gl_Position = vec4(
    (px.x / ${(VIRTUAL_WIDTH / 2).toFixed(1)}) - 1.0,
    1.0 - (px.y / ${(VIRTUAL_HEIGHT / 2).toFixed(1)}),
    0.0,
    1.0
  );

  float frameIdx = max(0.0, floor(aState1.x + 0.5) - 1.0);
  float atlasX = frameIdx * sz;
  float atlasY = kind == 0 ? 0.0 : (kind == 1 ? 24.0 : 26.0);
  vUv = vec2(
    (atlasX + aCorner.x * sz) / ${ATLAS_W.toFixed(1)},
    (atlasY + aCorner.y * sz) / ${ATLAS_H.toFixed(1)}
  );
}
`;

const DRAW_FRAG_SRC = `#version 300 es
precision mediump float;
uniform sampler2D uAtlas;
uniform float uFade;
in vec2 vUv;
out vec4 outColor;

void main() {
  vec4 c = texture(uAtlas, vUv);
  if (c.a < 0.5) discard;
  outColor = vec4(c.rgb * uFade, 1.0);
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const msg = gl.getShaderInfoLog(sh) || 'shader compile error';
    gl.deleteShader(sh);
    throw new Error(msg);
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc, tfVaryings = null) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  if (tfVaryings) {
    gl.transformFeedbackVaryings(prog, tfVaryings, gl.INTERLEAVED_ATTRIBS);
  }
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const msg = gl.getProgramInfoLog(prog) || 'program link error';
    gl.deleteProgram(prog);
    throw new Error(msg);
  }
  return prog;
}

export class WebGLParticleOverlay {
  constructor(canvas, assets, backendOverride = null, options = {}) {
    this.canvas = canvas;
    this.assets = assets;
    this.active = false;
    this.rendererName = null;
    this.gl = null;
    this._lost = false;
    this._activeTicksLeft = 0;
    this._canvasDirty = false;
    this.isMobile = options?.isMobile !== undefined ? Boolean(options.isMobile) : detectMobileViewport();
    this._regions = this.isMobile ? MOBILE_GPU_PARTICLE_REGIONS : GPU_PARTICLE_REGIONS;
    this._totalParticles = this.isMobile ? MOBILE_MAX_GPU_PARTICLES : MAX_GPU_PARTICLES;

    this._cursors = { fireball: 0, shrapnel: 0, thrust: 0 };
    this._staging = {
      fireball: new Float32Array(this._regions.fireball.capacity * FLOATS_PER_PARTICLE),
      shrapnel: new Float32Array(this._regions.shrapnel.capacity * FLOATS_PER_PARTICLE),
      thrust: new Float32Array(this._regions.thrust.capacity * FLOATS_PER_PARTICLE),
    };
    this._stageCounts = { fireball: 0, shrapnel: 0, thrust: 0 };

    const detected = backendOverride || detectParticleBackend(canvas);
    if (detected.kind !== 'webgl2' || !detected.gl) {
      return;
    }

    try {
      this._initGl(detected.gl, detected.renderer);
      this.active = true;
    } catch {
      this.destroy();
    }
  }

  _initGl(gl, rendererName) {
    this.gl = gl;
    this.rendererName = rendererName;

    if (this.canvas && typeof this.canvas.addEventListener === 'function') {
      this._onContextLost = (ev) => {
        ev.preventDefault();
        this._lost = true;
        this.active = false;
        this.canvas.hidden = true;
      };
      this.canvas.addEventListener('webglcontextlost', this._onContextLost);
    }

    this._tfProg = linkProgram(gl, TF_VERT_SRC, TF_FRAG_SRC, ['vState0', 'vState1']);
    this._drawProg = linkProgram(gl, DRAW_VERT_SRC, DRAW_FRAG_SRC);
    this._uLayerMask = gl.getUniformLocation(this._drawProg, 'uLayerMask');
    this._uAtlas = gl.getUniformLocation(this._drawProg, 'uAtlas');
    this._uFade = gl.getUniformLocation(this._drawProg, 'uFade');

    this._quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);

    const zeroBytes = new Float32Array(this._totalParticles * FLOATS_PER_PARTICLE);
    this._buffers = [gl.createBuffer(), gl.createBuffer()];
    this._tfVaos = [gl.createVertexArray(), gl.createVertexArray()];
    this._drawVaos = [gl.createVertexArray(), gl.createVertexArray()];

    for (let i = 0; i < 2; i++) {
      const buf = this._buffers[i];
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, zeroBytes, gl.DYNAMIC_COPY);

      // TF VAO: reads aState0, aState1 from buf[i]
      gl.bindVertexArray(this._tfVaos[i]);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, STRIDE_BYTES, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, STRIDE_BYTES, 16);

      // Draw VAO: reads quad corners (loc 0) + instanced aState0 (loc 1) + aState1 (loc 2)
      gl.bindVertexArray(this._drawVaos[i]);
      gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, STRIDE_BYTES, 0);
      gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, STRIDE_BYTES, 16);
      gl.vertexAttribDivisor(2, 1);
    }
    gl.bindVertexArray(null);

    this._ping = 0;
    this._tf = gl.createTransformFeedback();

    const atlasRgba = buildParticleAtlasRgba(this.assets);
    this._atlasTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this._atlasTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, ATLAS_W, ATLAS_H, 0, gl.RGBA, gl.UNSIGNED_BYTE, atlasRgba);

    gl.viewport(0, 0, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  enqueue(layerName, x, y, vx, vy, frame, life, size) {
    if (!this.active || this._lost) return;
    const region = this._regions[layerName];
    if (!region) return;

    const cap = region.capacity;
    const buf = this._staging[layerName];
    const n = this._stageCounts[layerName];
    const slot = n % cap;
    this._stageCounts[layerName] = n + 1;

    const off = slot * FLOATS_PER_PARTICLE;
    buf[off] = x;
    buf[off + 1] = y;
    buf[off + 2] = vx;
    buf[off + 3] = vy;
    buf[off + 4] = frame;
    buf[off + 5] = life;
    buf[off + 6] = region.kind;
    buf[off + 7] = size;

    if (life > this._activeTicksLeft) this._activeTicksLeft = life;
  }

  _flushStagingToActiveBuffer() {
    const gl = this.gl;
    const pingBuf = this._buffers[this._ping];
    let uploaded = false;

    for (const layerName of ['fireball', 'shrapnel', 'thrust']) {
      const rawCount = this._stageCounts[layerName];
      if (rawCount === 0) continue;
      if (!uploaded) {
        gl.bindBuffer(gl.ARRAY_BUFFER, pingBuf);
        uploaded = true;
      }

      const region = this._regions[layerName];
      const cap = region.capacity;
      const src = this._staging[layerName];

      if (rawCount >= cap) {
        const head = rawCount % cap;
        if (head === 0) {
          gl.bufferSubData(gl.ARRAY_BUFFER, region.offset * STRIDE_BYTES, src);
        } else {
          const tailSlots = cap - head;
          gl.bufferSubData(
            gl.ARRAY_BUFFER,
            region.offset * STRIDE_BYTES,
            src.subarray(head * FLOATS_PER_PARTICLE, cap * FLOATS_PER_PARTICLE)
          );
          gl.bufferSubData(
            gl.ARRAY_BUFFER,
            (region.offset + tailSlots) * STRIDE_BYTES,
            src.subarray(0, head * FLOATS_PER_PARTICLE)
          );
        }
        this._cursors[layerName] = 0;
        this._stageCounts[layerName] = 0;
        continue;
      }

      const cursor = this._cursors[layerName];
      const firstLen = Math.min(rawCount, cap - cursor);
      gl.bufferSubData(
        gl.ARRAY_BUFFER,
        (region.offset + cursor) * STRIDE_BYTES,
        src.subarray(0, firstLen * FLOATS_PER_PARTICLE)
      );
      if (firstLen < rawCount) {
        const rem = rawCount - firstLen;
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          region.offset * STRIDE_BYTES,
          src.subarray(firstLen * FLOATS_PER_PARTICLE, rawCount * FLOATS_PER_PARTICLE)
        );
        this._cursors[layerName] = rem;
      } else {
        this._cursors[layerName] = (cursor + rawCount) % cap;
      }
      this._stageCounts[layerName] = 0;
    }
  }

  onTickStep() {
    if (!this.active || this._lost) return;
    this._flushStagingToActiveBuffer();
    if (this._activeTicksLeft <= 0) return;

    const gl = this.gl;
    const srcIdx = this._ping;
    const dstIdx = srcIdx ^ 1;

    gl.useProgram(this._tfProg);
    gl.bindVertexArray(this._tfVaos[srcIdx]);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this._tf);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, this._buffers[dstIdx]);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, 0, this._totalParticles);
    gl.endTransformFeedback();
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
    gl.disable(gl.RASTERIZER_DISCARD);
    gl.bindVertexArray(null);

    this._ping = dstIdx;
    this._activeTicksLeft--;
  }

  clearLayer(layerName) {
    const region = this._regions[layerName];
    if (!region) return;
    this._stageCounts[layerName] = 0;
    this._cursors[layerName] = 0;
    if (!this.active || this._lost) return;

    const gl = this.gl;
    const zero = new Float32Array(region.capacity * FLOATS_PER_PARTICLE);
    for (let i = 0; i < 2; i++) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._buffers[i]);
      gl.bufferSubData(gl.ARRAY_BUFFER, region.offset * STRIDE_BYTES, zero);
    }
  }

  reset() {
    this._stageCounts.fireball = 0;
    this._stageCounts.shrapnel = 0;
    this._stageCounts.thrust = 0;
    this._cursors.fireball = 0;
    this._cursors.shrapnel = 0;
    this._cursors.thrust = 0;
    this._activeTicksLeft = 0;
    if (!this.active || this._lost) return;

    const gl = this.gl;
    const zero = new Float32Array(this._totalParticles * FLOATS_PER_PARTICLE);
    for (let i = 0; i < 2; i++) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._buffers[i]);
      gl.bufferData(gl.ARRAY_BUFFER, zero, gl.DYNAMIC_COPY);
    }
    this.clearCanvas();
  }

  clearCanvas() {
    if (!this.active || this._lost) return;
    const gl = this.gl;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    this._canvasDirty = false;
  }

  render(fadeLevel, config, activePlayfield) {
    if (!this.active || this._lost) return;
    if (!activePlayfield) {
      if (this._canvasDirty) this.clearCanvas();
      return;
    }

    this._flushStagingToActiveBuffer();
    if (this._activeTicksLeft <= 0) {
      if (this._canvasDirty) this.clearCanvas();
      return;
    }

    const gl = this.gl;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this._drawProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._atlasTex);
    gl.uniform1i(this._uAtlas, 0);
    gl.uniform1f(this._uFade, Math.max(0, Math.min(FADE_STEPS, fadeLevel)) / FADE_STEPS);
    gl.uniform3f(
      this._uLayerMask,
      config.drawFireball ? 1.0 : 0.0,
      config.drawShrapnel ? 1.0 : 0.0,
      config.drawThrust ? 1.0 : 0.0
    );

    gl.bindVertexArray(this._drawVaos[this._ping]);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this._totalParticles);
    gl.bindVertexArray(null);
    this._canvasDirty = true;
  }

  destroy() {
    if (this.canvas) {
      if (this._onContextLost) {
        this.canvas.removeEventListener('webglcontextlost', this._onContextLost);
      }
      this.canvas.hidden = true;
    }
    const gl = this.gl;
    if (gl) {
      if (this._tf) gl.deleteTransformFeedback(this._tf);
      if (this._atlasTex) gl.deleteTexture(this._atlasTex);
      if (this._quadBuf) gl.deleteBuffer(this._quadBuf);
      if (this._buffers) {
        gl.deleteBuffer(this._buffers[0]);
        gl.deleteBuffer(this._buffers[1]);
      }
      if (this._tfVaos) {
        gl.deleteVertexArray(this._tfVaos[0]);
        gl.deleteVertexArray(this._tfVaos[1]);
      }
      if (this._drawVaos) {
        gl.deleteVertexArray(this._drawVaos[0]);
        gl.deleteVertexArray(this._drawVaos[1]);
      }
      if (this._tfProg) gl.deleteProgram(this._tfProg);
      if (this._drawProg) gl.deleteProgram(this._drawProg);
    }
    this.active = false;
    this.gl = null;
  }
}
