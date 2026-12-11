// Hardware-GPU WebGL2 R8UI Indexed Framebuffer Presenter.
//
// Uploads only the 200 KB (500x400x1B) 8-bit palette index buffer per frame via
// `gl.R8UI` (`texSubImage2D`) and resolves the 256-color fade LUT in the fragment
// shader via `texelFetch`, eliminating both the 200k-pixel CPU palette loop and
// the 800 KB RGBA ImageData upload. Automatically falls back to direct 2D ImageData
// presentation whenever hardware WebGL2 is unavailable (e.g. SwiftShader/headless).

import { VIRTUAL_WIDTH, VIRTUAL_HEIGHT, FADE_STEPS } from './constants.js';
import { isHardwareWebGL2 } from './gl_particles.js';

export const INDEXED_VERT_SRC = `#version 300 es
precision highp float;
void main() {
  // Fullscreen triangle covering [-1, 1]^2 without vertex buffers.
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

export const INDEXED_FRAG_SRC = `#version 300 es
precision highp float;
precision highp int;
uniform highp usampler2D u_indexTex;
uniform sampler2D u_paletteTex;
uniform ivec2 u_size;
out vec4 fragColor;
void main() {
  ivec2 coord = clamp(
    ivec2(int(gl_FragCoord.x), (u_size.y - 1) - int(gl_FragCoord.y)),
    ivec2(0),
    u_size - 1
  );
  uint idx = texelFetch(u_indexTex, coord, 0).r;
  fragColor = texelFetch(u_paletteTex, ivec2(int(idx), 0), 0);
}
`;

const GL_CONTEXT_OPTS = Object.freeze({
  alpha: false,
  antialias: false,
  depth: false,
  stencil: false,
  preserveDrawingBuffer: true,
});

// Probe hardware WebGL2 on a disposable 1x1 canvas so #game-canvas is never
// locked to a software WebGL2 context when falling back to 2D Canvas.
export function canUseHardwareWebGL2Present(doc = typeof document !== 'undefined' ? document : null) {
  if (!doc || typeof doc.createElement !== 'function') return false;
  let gl = null;
  try {
    const scratch = doc.createElement('canvas');
    scratch.width = 1;
    scratch.height = 1;
    gl = scratch.getContext('webgl2', GL_CONTEXT_OPTS);
    if (!isHardwareWebGL2(gl)) return false;
    return typeof gl.R8UI === 'number' && typeof gl.RED_INTEGER === 'number';
  } catch {
    return false;
  } finally {
    try {
      gl?.getExtension?.('WEBGL_lose_context')?.loseContext?.();
    } catch {}
  }
}

function compileShader(gl, type, source) {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

export class WebGL2IndexedPresenter {
  constructor(canvas, { forceContext = false } = {}) {
    this.canvas = canvas;
    this.gl = null;
    this.active = false;
    this.lost = false;
    this._program = null;
    this._vao = null;
    this._indexTex = null;
    this._paletteTex = null;
    this._uploadedFade = -1;
    this._uploadedLut = null;
    this._destroyed = false;
    this._listenersBound = false;
    this._onContextLost = null;
    this._onContextRestored = null;
    this._width = VIRTUAL_WIDTH;
    this._height = VIRTUAL_HEIGHT;

    this._init({ forceContext });
  }

  _init({ forceContext = false } = {}) {
    if (this._destroyed || !this.canvas || typeof this.canvas.getContext !== 'function') return false;
    let gl = null;
    try {
      gl = this.canvas.getContext('webgl2', GL_CONTEXT_OPTS);
    } catch {
      gl = null;
    }
    if (!gl) return false;
    if (!forceContext && !isHardwareWebGL2(gl)) return false;
    if (typeof gl.R8UI !== 'number' || typeof gl.RED_INTEGER !== 'number') return false;

    const vs = compileShader(gl, gl.VERTEX_SHADER, INDEXED_VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, INDEXED_FRAG_SRC);
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs);
      if (fs) gl.deleteShader(fs);
      return false;
    }

    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      return false;
    }

    const vao = typeof gl.createVertexArray === 'function' ? gl.createVertexArray() : null;
    const indexTex = gl.createTexture();
    const paletteTex = gl.createTexture();
    if (!indexTex || !paletteTex) {
      if (indexTex) gl.deleteTexture(indexTex);
      if (paletteTex) gl.deleteTexture(paletteTex);
      if (vao && typeof gl.deleteVertexArray === 'function') gl.deleteVertexArray(vao);
      gl.deleteProgram(prog);
      return false;
    }

    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, indexTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.R8UI,
      VIRTUAL_WIDTH,
      VIRTUAL_HEIGHT,
      0,
      gl.RED_INTEGER,
      gl.UNSIGNED_BYTE,
      null,
    );

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, paletteTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      256,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      null,
    );

    gl.useProgram(prog);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_indexTex'), 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_paletteTex'), 1);
    gl.uniform2i(gl.getUniformLocation(prog, 'u_size'), VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
    gl.viewport(0, 0, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);

    if (typeof this.canvas.addEventListener === 'function' && !this._listenersBound) {
      this._listenersBound = true;
      this._onContextLost = (ev) => {
        if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
        this.lost = true;
        this.active = false;
      };
      this._onContextRestored = () => {
        if (this._destroyed) return;
        this.lost = false;
        this._uploadedFade = -1;
        this._uploadedLut = null;
        this._init({ forceContext: true });
      };
      this.canvas.addEventListener('webglcontextlost', this._onContextLost);
      this.canvas.addEventListener('webglcontextrestored', this._onContextRestored);
    }

    this.gl = gl;
    this._program = prog;
    this._vao = vao;
    this._indexTex = indexTex;
    this._paletteTex = paletteTex;
    this._uploadedFade = -1;
    this._uploadedLut = null;
    this.active = true;
    return true;
  }

  present(fb, fadeLevel = FADE_STEPS) {
    if (!this.active || !this.gl || !fb) return false;
    const gl = this.gl;
    fb.setFade(fadeLevel);

    if (typeof gl.bindVertexArray === 'function' && this._vao) {
      gl.bindVertexArray(this._vao);
    }
    gl.useProgram(this._program);

    if (this._uploadedFade !== fb._cachedFade || this._uploadedLut !== fb.lut32) {
      this._uploadedFade = fb._cachedFade;
      this._uploadedLut = fb.lut32;
      const lutBytes = new Uint8Array(fb.lut32.buffer, fb.lut32.byteOffset, 256 * 4);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._paletteTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, lutBytes);
    }

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._indexTex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      fb.width,
      fb.height,
      gl.RED_INTEGER,
      gl.UNSIGNED_BYTE,
      fb.indices,
    );

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return true;
  }

  destroy() {
    this._destroyed = true;
    if (this.canvas && this._listenersBound && typeof this.canvas.removeEventListener === 'function') {
      if (this._onContextLost) this.canvas.removeEventListener('webglcontextlost', this._onContextLost);
      if (this._onContextRestored) this.canvas.removeEventListener('webglcontextrestored', this._onContextRestored);
    }
    this._listenersBound = false;
    this._onContextLost = null;
    this._onContextRestored = null;
    const gl = this.gl;
    if (gl) {
      if (this._indexTex) gl.deleteTexture(this._indexTex);
      if (this._paletteTex) gl.deleteTexture(this._paletteTex);
      if (this._vao && typeof gl.deleteVertexArray === 'function') gl.deleteVertexArray(this._vao);
      if (this._program) gl.deleteProgram(this._program);
    }
    this.gl = null;
    this._program = null;
    this._vao = null;
    this._indexTex = null;
    this._paletteTex = null;
    this._uploadedFade = -1;
    this._uploadedLut = null;
    this.active = false;
  }
}
