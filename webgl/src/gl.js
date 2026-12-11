/*
 * WebGL1/WebGL2 implementation of YAAC 0.1.1's exact OpenGL 1.2 fixed-function pipeline
 * (engine.cpp InitGL, texturestore.cpp, meshparser.cpp, world.cpp, ai*.cpp).
 */

import { PRIM_MODE, buildFontGlyphs } from './assets.js';
import { MAX_DYNAMIC_LIGHTS } from './lights.js';
import {
  createMat4,
  glOrtho,
  gluPerspective,
  mulMat4ColMajor,
  normalMat3FromMat4,
  sgMakeIdentMat4,
  sgMakeRotMat4,
} from './math.js';

const ATTR_POS = 0;
const ATTR_NORMAL = 1;
const ATTR_UV = 2;
const ATTR_COLOR = 3;

const VERT_SRC = `
precision highp float;

attribute vec3 a_pos;
attribute vec3 a_normal;
attribute vec2 a_uv;
attribute vec4 a_color;

uniform mat4 u_projection;
uniform mat4 u_modelView;
uniform mat3 u_normalMat;
uniform bool u_lighting;
uniform vec3 u_sceneAmbient;
uniform float u_pointSize;

uniform float u_lightEnabled[${MAX_DYNAMIC_LIGHTS}];
uniform vec4 u_lightPos[${MAX_DYNAMIC_LIGHTS}];
uniform vec3 u_lightAmbient[${MAX_DYNAMIC_LIGHTS}];
uniform vec3 u_lightDiffuse[${MAX_DYNAMIC_LIGHTS}];
uniform vec3 u_lightAtt[${MAX_DYNAMIC_LIGHTS}];

varying vec4 v_color;
varying vec2 v_uv;

// GL_LIGHT0 from engine.cpp:159-170: position (-100, 100, 0, 0), ambient 0.125, diffuse 1.0.
const vec3 LIGHT0_DIR = vec3(-0.70710678, 0.70710678, 0.0);
const vec3 LIGHT0_AMBIENT = vec3(0.125, 0.125, 0.125);
const vec3 LIGHT0_DIFFUSE = vec3(1.0, 1.0, 1.0);

void main() {
  vec4 eyePos = u_modelView * vec4(a_pos, 1.0);
  gl_Position = u_projection * eyePos;
  gl_PointSize = u_pointSize;
  v_uv = a_uv;

  if (u_lighting) {
    // OpenGL 1.2 Gouraud shading: GL_COLOR_MATERIAL (AMBIENT_AND_DIFFUSE),
    // default material specular=(0,0,0), emission=(0,0,0), GL_NORMALIZE disabled.
    vec3 n = u_normalMat * a_normal;
    vec3 matRgb = a_color.rgb;
    vec3 rgb = matRgb * u_sceneAmbient;

    float ndotl0 = max(dot(n, LIGHT0_DIR), 0.0);
    rgb += matRgb * (LIGHT0_AMBIENT + LIGHT0_DIFFUSE * ndotl0);

    for (int i = 0; i < ${MAX_DYNAMIC_LIGHTS}; i++) {
      if (u_lightEnabled[i] > 0.5) {
        vec4 lp = u_lightPos[i];
        vec3 vp;
        float att = 1.0;
        if (lp.w == 0.0) {
          float len = length(lp.xyz);
          vp = len > 0.0 ? (lp.xyz / len) : vec3(0.0, 0.0, 1.0);
        } else {
          vec3 d = (lp.xyz / lp.w) - eyePos.xyz;
          float dist2 = dot(d, d);
          float dist = sqrt(dist2);
          vp = dist > 0.0 ? (d / dist) : vec3(0.0, 0.0, 1.0);
          float denom = u_lightAtt[i].x + u_lightAtt[i].y * dist + u_lightAtt[i].z * dist2;
          att = denom > 1e-7 ? (1.0 / denom) : 1e7;
        }
        float ndotl = max(dot(n, vp), 0.0);
        rgb += att * matRgb * (u_lightAmbient[i] + u_lightDiffuse[i] * ndotl);
      }
    }

    // OpenGL 1.2 clamps lit vertex primary color to [0, 1] prior to rasterization.
    v_color = vec4(clamp(rgb, 0.0, 1.0), clamp(a_color.a, 0.0, 1.0));
  } else {
    v_color = clamp(a_color, 0.0, 1.0);
  }
}
`;

const FRAG_SRC = `
precision mediump float;

uniform bool u_texEnabled;
uniform sampler2D u_tex;
uniform int u_alphaMode;
uniform float u_alphaRef;

varying vec4 v_color;
varying vec2 v_uv;

void main() {
  // Default GL_TEXTURE_ENV_MODE = GL_MODULATE.
  vec4 color = u_texEnabled ? (v_color * texture2D(u_tex, v_uv)) : v_color;
  if (u_alphaMode == 1) {
    if (color.a < u_alphaRef) discard;
  } else if (u_alphaMode == 2) {
    if (color.a <= u_alphaRef) discard;
  }
  gl_FragColor = color;
}
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`WebGL shader compile error: ${log}`);
  }
  return shader;
}

function createProgram(gl) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.bindAttribLocation(prog, ATTR_POS, 'a_pos');
  gl.bindAttribLocation(prog, ATTR_NORMAL, 'a_normal');
  gl.bindAttribLocation(prog, ATTR_UV, 'a_uv');
  gl.bindAttribLocation(prog, ATTR_COLOR, 'a_color');
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`WebGL program link error: ${log}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

export class WebGLRenderer {
  constructor(canvas, lightPool) {
    const opts = {
      alpha: false,
      depth: true,
      stencil: false,
      antialias: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: true,
    };
    const gl =
      canvas.getContext('webgl2', opts) ||
      canvas.getContext('webgl', opts) ||
      canvas.getContext('experimental-webgl', opts);
    if (!gl) {
      throw new Error('Unable to create WebGL context');
    }

    this.canvas = canvas;
    this.gl = gl;
    this.lightPool = lightPool;
    this.program = createProgram(gl);
    gl.useProgram(this.program);

    this.u = {
      projection: gl.getUniformLocation(this.program, 'u_projection'),
      modelView: gl.getUniformLocation(this.program, 'u_modelView'),
      normalMat: gl.getUniformLocation(this.program, 'u_normalMat'),
      lighting: gl.getUniformLocation(this.program, 'u_lighting'),
      sceneAmbient: gl.getUniformLocation(this.program, 'u_sceneAmbient'),
      pointSize: gl.getUniformLocation(this.program, 'u_pointSize'),
      lightEnabled: gl.getUniformLocation(this.program, 'u_lightEnabled[0]'),
      lightPos: gl.getUniformLocation(this.program, 'u_lightPos[0]'),
      lightAmbient: gl.getUniformLocation(this.program, 'u_lightAmbient[0]'),
      lightDiffuse: gl.getUniformLocation(this.program, 'u_lightDiffuse[0]'),
      lightAtt: gl.getUniformLocation(this.program, 'u_lightAtt[0]'),
      texEnabled: gl.getUniformLocation(this.program, 'u_texEnabled'),
      tex: gl.getUniformLocation(this.program, 'u_tex'),
      alphaMode: gl.getUniformLocation(this.program, 'u_alphaMode'),
      alphaRef: gl.getUniformLocation(this.program, 'u_alphaRef'),
    };

    // Packed uniform scratch buffers for GL_LIGHT1..7 (zero per-frame allocations).
    this._lightEnabledBuf = new Float32Array(MAX_DYNAMIC_LIGHTS);
    this._lightPosBuf = new Float32Array(MAX_DYNAMIC_LIGHTS * 4);
    this._lightAmbientBuf = new Float32Array(MAX_DYNAMIC_LIGHTS * 3);
    this._lightDiffuseBuf = new Float32Array(MAX_DYNAMIC_LIGHTS * 3);
    this._lightAttBuf = new Float32Array(MAX_DYNAMIC_LIGHTS * 3);

    // Matrix stacks
    this.projection = createMat4();
    this.projStack = [];
    this.modelView = createMat4();
    this._mvPool = [];
    this._mvDepth = 0;
    this._normalMat = new Float32Array(9);
    this._scratchMatA = createMat4();
    this._scratchMatB = createMat4();

    // Fixed-function state
    this.color = new Float32Array([1, 1, 1, 1]);
    this.lighting = true;
    this.texEnabled = true;
    this.boundTextureName = null;
    this.depthTest = true;
    this.alphaTest = false;
    this.alphaFuncName = 'GEQUAL';
    this.alphaRef = 0.0625;
    this._lightingSynced = null;
    this._texUniformSynced = null;
    this._boundGlTex = null;
    this._alphaModeSynced = -1;
    this._alphaRefSynced = NaN;
    this._staticArrayBufs = new WeakMap();
    this._staticElemBufs = new WeakMap();

    this.textures = new Map();
    this.meshes = new Map();
    this.fontGlyphs = buildFontGlyphs();

    this._initStaticBuffers();
    this.initGL(canvas.width, canvas.height);
  }

  // Mirrors engine.cpp:122-181 InitGL().
  initGL(width, height) {
    const gl = this.gl;
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clearDepth(1.0);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.DEPTH_TEST);
    this.depthTest = true;

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.frontFace(gl.CCW);
    gl.cullFace(gl.BACK);
    gl.enable(gl.CULL_FACE);

    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(this.u.tex, 0);
    gl.uniform1f(this.u.pointSize, 1.0);

    this.setSceneAmbient(0.0, 0.0, 0.0, 1.0);
    this.setLighting(true);
    this.setTexture(true);
    this.setAlphaTest(false);

    gluPerspective(this.projection, 45.0, width / height, 0.1, 100.0);
    gl.uniformMatrix4fv(this.u.projection, false, this.projection);
    sgMakeIdentMat4(this.modelView);
  }

  resize(width, height) {
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    this.gl.viewport(0, 0, width, height);
    gluPerspective(this.projection, 45.0, width / height, 0.1, 100.0);
    this.gl.uniformMatrix4fv(this.u.projection, false, this.projection);
  }

  _initStaticBuffers() {
    const gl = this.gl;

    // Background quad (world.cpp:161-170)
    this._bgPosBuf = this._createStaticBuffer(
      new Float32Array([3.3, 2.5, -6.0, -3.3, 2.5, -6.0, -3.3, -2.5, -6.0, 3.3, -2.5, -6.0]),
    );
    this._bgUvBuf = this._createStaticBuffer(
      new Float32Array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]),
    );

    // Sprite quad UV (shared by laser & rocket, ailaser.cpp:79-89)
    this._spriteUvBuf = this._createStaticBuffer(
      new Float32Array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]),
    );
    this._spritePosBuf = gl.createBuffer();
    this._spritePosData = new Float32Array(12);

    // Stars (re-uploaded only when starsVersion bumps on start_level)
    this._starPosBuf = gl.createBuffer();
    this._starColBuf = gl.createBuffer();
    this._uploadedStarsVersion = -1;

    // Reusable dynamic buffers for rocks/explosions, health bar, Vulcan lines, bitmap text
    this._dynPosBuf = gl.createBuffer();
    this._dynNormalBuf = gl.createBuffer();
    this._dynUvBuf = gl.createBuffer();
    this._dynColBuf = gl.createBuffer();
    this._dynIndexBuf = gl.createBuffer();

    this._barPos = new Float32Array(12);
    this._barUv = new Float32Array(8);
    this._barCol = new Float32Array(16);

    // Max bitmap text length per draw call is < 64 chars (6 verts/char).
    this._textPos = new Float32Array(128 * 6 * 3);
    this._textUv = new Float32Array(128 * 6 * 2);

    // Default constant normal for unlit draws
    gl.vertexAttrib3f(ATTR_NORMAL, 0, 0, 1);
  }

  _createStaticBuffer(typedArray, target = this.gl.ARRAY_BUFFER) {
    const gl = this.gl;
    const buf = gl.createBuffer();
    gl.bindBuffer(target, buf);
    gl.bufferData(target, typedArray, gl.STATIC_DRAW);
    return buf;
  }

  // Mirrors texturestore.cpp:91-125 loadtexture().
  uploadTexture(name, image) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    const fmt = image.channels === 4 ? gl.RGBA : gl.RGB;
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      fmt,
      image.width,
      image.height,
      0,
      fmt,
      gl.UNSIGNED_BYTE,
      image.data,
    );
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    this.textures.set(name, tex);
    this.boundTextureName = name;
    this._boundGlTex = tex;
  }

  uploadMesh(name, parsedMesh) {
    const gpuBatches = parsedMesh.batches.map((b) => ({
      glMode: this._toGlMode(b.mode),
      texture: b.texture,
      posBuf: this._createStaticBuffer(b.positions),
      normalBuf: this._createStaticBuffer(b.normals),
      uvBuf: this._createStaticBuffer(b.uvs),
      colBuf: b.colors ? this._createStaticBuffer(b.colors) : null,
      count: b.count,
    }));
    this.meshes.set(name, { batches: gpuBatches, finalColor: parsedMesh.finalColor });
  }

  _toGlMode(mode) {
    const gl = this.gl;
    if (mode === PRIM_MODE.TRIANGLE_FAN) return gl.TRIANGLE_FAN;
    if (mode === PRIM_MODE.TRIANGLE_STRIP) return gl.TRIANGLE_STRIP;
    return gl.TRIANGLES;
  }

  // --- Frame lifecycle (engine.cpp:228-237) ---
  beginFrame() {
    const gl = this.gl;
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    sgMakeIdentMat4(this.modelView);
    this._mvDepth = 0;
    this.projStack.length = 0;
    this._uploadLights();
  }

  _uploadLights() {
    const gl = this.gl;
    const pool = this.lightPool;
    for (let i = 0; i < MAX_DYNAMIC_LIGHTS; i++) {
      const l = pool.lights[i + 1];
      this._lightEnabledBuf[i] = l.enabled ? 1.0 : 0.0;
      const p4 = i * 4;
      this._lightPosBuf[p4] = l.position[0];
      this._lightPosBuf[p4 + 1] = l.position[1];
      this._lightPosBuf[p4 + 2] = l.position[2];
      this._lightPosBuf[p4 + 3] = l.position[3];
      const p3 = i * 3;
      this._lightAmbientBuf[p3] = l.ambient[0];
      this._lightAmbientBuf[p3 + 1] = l.ambient[1];
      this._lightAmbientBuf[p3 + 2] = l.ambient[2];
      this._lightDiffuseBuf[p3] = l.diffuse[0];
      this._lightDiffuseBuf[p3 + 1] = l.diffuse[1];
      this._lightDiffuseBuf[p3 + 2] = l.diffuse[2];
      this._lightAttBuf[p3] = l.constAtt;
      this._lightAttBuf[p3 + 1] = l.linearAtt;
      this._lightAttBuf[p3 + 2] = l.quadAtt;
    }
    gl.uniform1fv(this.u.lightEnabled, this._lightEnabledBuf);
    gl.uniform4fv(this.u.lightPos, this._lightPosBuf);
    gl.uniform3fv(this.u.lightAmbient, this._lightAmbientBuf);
    gl.uniform3fv(this.u.lightDiffuse, this._lightDiffuseBuf);
    gl.uniform3fv(this.u.lightAtt, this._lightAttBuf);
  }

  // --- Fixed-function state setters ---
  setColor(r, g, b, a) {
    this.color[0] = r;
    this.color[1] = g;
    this.color[2] = b;
    this.color[3] = a;
    this.gl.vertexAttrib4f(ATTR_COLOR, r, g, b, a);
  }

  setLighting(enabled) {
    const next = Boolean(enabled);
    if (this._lightingSynced === next) return;
    this.lighting = next;
    this._lightingSynced = next;
    this.gl.uniform1i(this.u.lighting, next ? 1 : 0);
  }

  setSceneAmbient(r, g, b, _a) {
    this.gl.uniform3f(this.u.sceneAmbient, r, g, b);
  }

  setTexture(enabled) {
    const next = Boolean(enabled);
    if (this.texEnabled === next && this._texUniformSynced !== null) return;
    this.texEnabled = next;
    this._syncTexUniform();
  }

  bindTexture(name) {
    const tex = this.textures.get(name) || null;
    const nextName = tex ? name : null;
    if (tex && this._boundGlTex !== tex) {
      this.gl.bindTexture(this.gl.TEXTURE_2D, tex);
      this._boundGlTex = tex;
    }
    this.boundTextureName = nextName;
    this._syncTexUniform();
  }

  _syncTexUniform() {
    const active = this.texEnabled && this.boundTextureName !== null;
    if (this._texUniformSynced === active) return;
    this._texUniformSynced = active;
    this.gl.uniform1i(this.u.texEnabled, active ? 1 : 0);
  }

  setDepthTest(enabled) {
    const next = Boolean(enabled);
    if (this.depthTest !== next) {
      this.depthTest = next;
      if (next) this.gl.enable(this.gl.DEPTH_TEST);
      else this.gl.disable(this.gl.DEPTH_TEST);
    }
  }

  setAlphaFunc(funcName, ref) {
    this.alphaFuncName = funcName;
    this.alphaRef = ref;
    this._syncAlphaUniform();
  }

  setAlphaTest(enabled) {
    this.alphaTest = Boolean(enabled);
    this._syncAlphaUniform();
  }

  _syncAlphaUniform() {
    let mode = 0;
    if (this.alphaTest) {
      mode = this.alphaFuncName === 'GREATER' ? 2 : 1;
    }
    if (this._alphaModeSynced !== mode) {
      this._alphaModeSynced = mode;
      this.gl.uniform1i(this.u.alphaMode, mode);
    }
    if (this._alphaRefSynced !== this.alphaRef) {
      this._alphaRefSynced = this.alphaRef;
      this.gl.uniform1f(this.u.alphaRef, this.alphaRef);
    }
  }

  // --- Matrix stack operations ---
  pushMatrix() {
    let slot = this._mvPool[this._mvDepth];
    if (!slot) {
      slot = new Float32Array(16);
      this._mvPool[this._mvDepth] = slot;
    }
    slot.set(this.modelView);
    this._mvDepth++;
  }

  popMatrix() {
    if (this._mvDepth > 0) {
      this._mvDepth--;
      this.modelView.set(this._mvPool[this._mvDepth]);
    }
  }

  multMatrix(m) {
    mulMat4ColMajor(this._scratchMatA, this.modelView, m);
    this.modelView.set(this._scratchMatA);
  }

  translate(x, y, z) {
    const m = this.modelView;
    m[12] += m[0] * x + m[4] * y + m[8] * z;
    m[13] += m[1] * x + m[5] * y + m[9] * z;
    m[14] += m[2] * x + m[6] * y + m[10] * z;
    m[15] += m[3] * x + m[7] * y + m[11] * z;
  }

  scale(sx, sy, sz) {
    const m = this.modelView;
    m[0] *= sx; m[1] *= sx; m[2] *= sx; m[3] *= sx;
    m[4] *= sy; m[5] *= sy; m[6] *= sy; m[7] *= sy;
    m[8] *= sz; m[9] *= sz; m[10] *= sz; m[11] *= sz;
  }

  rotate(angleDeg, ax, ay, az) {
    sgMakeRotMat4(this._scratchMatB, angleDeg, ax, ay, az);
    this.multMatrix(this._scratchMatB);
  }

  beginOrtho(left, right, bottom, top, near, far) {
    const savedProj = new Float32Array(16);
    savedProj.set(this.projection);
    this.projStack.push(savedProj);
    glOrtho(this.projection, left, right, bottom, top, near, far);
    this.gl.uniformMatrix4fv(this.u.projection, false, this.projection);

    this.pushMatrix();
    sgMakeIdentMat4(this.modelView);
  }

  endOrtho() {
    this.popMatrix();
    const prevProj = this.projStack.pop();
    if (prevProj) {
      this.projection.set(prevProj);
      this.gl.uniformMatrix4fv(this.u.projection, false, this.projection);
    }
  }

  _syncModelView() {
    const gl = this.gl;
    gl.uniformMatrix4fv(this.u.modelView, false, this.modelView);
    if (this.lighting) {
      normalMat3FromMat4(this._normalMat, this.modelView);
      gl.uniformMatrix3fv(this.u.normalMat, false, this._normalMat);
    }
  }

  // --- Draw primitives ---

  // Mirrors meshparser.cpp:153-168 mesh::render().
  renderMesh(name) {
    const mesh = this.meshes.get(name);
    if (!mesh) return;
    const gl = this.gl;
    this._syncModelView();

    this.setTexture(false);
    for (let i = 0; i < mesh.batches.length; i++) {
      const b = mesh.batches[i];
      if (b.texture && this.textures.has(b.texture)) {
        this.bindTexture(b.texture);
        this.setTexture(true);
      } else {
        this.setTexture(false);
      }

      gl.bindBuffer(gl.ARRAY_BUFFER, b.posBuf);
      gl.enableVertexAttribArray(ATTR_POS);
      gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, b.normalBuf);
      gl.enableVertexAttribArray(ATTR_NORMAL);
      gl.vertexAttribPointer(ATTR_NORMAL, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, b.uvBuf);
      gl.enableVertexAttribArray(ATTR_UV);
      gl.vertexAttribPointer(ATTR_UV, 2, gl.FLOAT, false, 0, 0);

      if (b.colBuf) {
        gl.bindBuffer(gl.ARRAY_BUFFER, b.colBuf);
        gl.enableVertexAttribArray(ATTR_COLOR);
        gl.vertexAttribPointer(ATTR_COLOR, 4, gl.FLOAT, false, 0, 0);
      } else {
        gl.disableVertexAttribArray(ATTR_COLOR);
        gl.vertexAttrib4fv(ATTR_COLOR, this.color);
      }

      gl.drawArrays(b.glMode, 0, b.count);
    }

    gl.disableVertexAttribArray(ATTR_COLOR);
    if (mesh.finalColor) {
      this.setColor(
        mesh.finalColor[0],
        mesh.finalColor[1],
        mesh.finalColor[2],
        mesh.finalColor[3],
      );
    }
    this.setTexture(true);
  }

  drawBackgroundQuad() {
    const gl = this.gl;
    this._syncModelView();

    gl.bindBuffer(gl.ARRAY_BUFFER, this._bgPosBuf);
    gl.enableVertexAttribArray(ATTR_POS);
    gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_NORMAL);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._bgUvBuf);
    gl.enableVertexAttribArray(ATTR_UV);
    gl.vertexAttribPointer(ATTR_UV, 2, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttrib4fv(ATTR_COLOR, this.color);

    gl.drawArrays(gl.TRIANGLE_FAN, 0, 4);
  }

  drawStars(positions, colors, count, version) {
    const gl = this.gl;
    this._syncModelView();

    if (this._uploadedStarsVersion !== version) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._starPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this._starColBuf);
      gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
      this._uploadedStarsVersion = version;
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, this._starPosBuf);
    gl.enableVertexAttribArray(ATTR_POS);
    gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_NORMAL);
    gl.disableVertexAttribArray(ATTR_UV);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._starColBuf);
    gl.enableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttribPointer(ATTR_COLOR, 4, gl.FLOAT, false, 0, 0);

    gl.drawArrays(gl.POINTS, 0, count);
    gl.disableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttrib4fv(ATTR_COLOR, this.color);
  }

  drawSpriteQuad(halfW, halfH) {
    const gl = this.gl;
    this._syncModelView();

    const p = this._spritePosData;
    p[0] = halfW; p[1] = halfH; p[2] = 0;
    p[3] = -halfW; p[4] = halfH; p[5] = 0;
    p[6] = halfW; p[7] = -halfH; p[8] = 0;
    p[9] = -halfW; p[10] = -halfH; p[11] = 0;

    gl.bindBuffer(gl.ARRAY_BUFFER, this._spritePosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, p, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(ATTR_POS);
    gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_NORMAL);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._spriteUvBuf);
    gl.enableVertexAttribArray(ATTR_UV);
    gl.vertexAttribPointer(ATTR_UV, 2, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttrib4fv(ATTR_COLOR, this.color);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  _getStaticArrayBuf(typedArray) {
    let buf = this._staticArrayBufs.get(typedArray);
    if (!buf) {
      buf = this._createStaticBuffer(typedArray, this.gl.ARRAY_BUFFER);
      this._staticArrayBufs.set(typedArray, buf);
    }
    return buf;
  }

  _getStaticElemBuf(typedArray) {
    let buf = this._staticElemBufs.get(typedArray);
    if (!buf) {
      buf = this._createStaticBuffer(typedArray, this.gl.ELEMENT_ARRAY_BUFFER);
      this._staticElemBufs.set(typedArray, buf);
    }
    return buf;
  }

  drawSphere(points, normals, texcoords, parts) {
    const gl = this.gl;
    this._syncModelView();

    gl.bindBuffer(gl.ARRAY_BUFFER, this._dynPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(ATTR_POS);
    gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._getStaticArrayBuf(normals));
    gl.enableVertexAttribArray(ATTR_NORMAL);
    gl.vertexAttribPointer(ATTR_NORMAL, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._getStaticArrayBuf(texcoords));
    gl.enableVertexAttribArray(ATTR_UV);
    gl.vertexAttribPointer(ATTR_UV, 2, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttrib4fv(ATTR_COLOR, this.color);

    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this._getStaticElemBuf(part.indices));
      gl.drawElements(this._toGlMode(part.mode), part.indices.length, gl.UNSIGNED_BYTE, 0);
    }
  }

  drawColoredLines(positions, colors, vertexCount) {
    const gl = this.gl;
    this._syncModelView();

    gl.bindBuffer(gl.ARRAY_BUFFER, this._dynPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions.subarray(0, vertexCount * 3), gl.STREAM_DRAW);
    gl.enableVertexAttribArray(ATTR_POS);
    gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_NORMAL);
    gl.disableVertexAttribArray(ATTR_UV);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._dynColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, colors.subarray(0, vertexCount * 4), gl.STREAM_DRAW);
    gl.enableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttribPointer(ATTR_COLOR, 4, gl.FLOAT, false, 0, 0);

    gl.drawArrays(gl.LINES, 0, vertexCount);
    gl.disableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttrib4fv(ATTR_COLOR, this.color);
  }

  // Mirrors world.cpp:246-263 left-edge health bar strip.
  drawHealthBar(scale, ypos) {
    const gl = this.gl;
    this._syncModelView();

    const p = this._barPos;
    p[0] = 8.0; p[1] = 0.0; p[2] = 0.0;
    p[3] = 8.0; p[4] = ypos; p[5] = 0.0;
    p[6] = 0.0; p[7] = 0.0; p[8] = 0.0;
    p[9] = 0.0; p[10] = ypos; p[11] = 0.0;

    const vTop = ypos / 8.0;
    const uv = this._barUv;
    uv[0] = 0.5; uv[1] = 0.0;
    uv[2] = 0.5; uv[3] = vTop;
    uv[4] = 0.0; uv[5] = 0.0;
    uv[6] = 0.0; uv[7] = vTop;

    const c = this._barCol;
    c[0] = 1.0; c[1] = 0.0; c[2] = 0.0; c[3] = 0.5;
    c[4] = 1.0 - scale; c[5] = scale; c[6] = 0.0; c[7] = 0.5;
    c[8] = 1.0; c[9] = 0.0; c[10] = 0.0; c[11] = 1.0;
    c[12] = 1.0 - scale; c[13] = scale; c[14] = 0.0; c[15] = 0.5;

    gl.bindBuffer(gl.ARRAY_BUFFER, this._dynPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, p, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(ATTR_POS);
    gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

    gl.disableVertexAttribArray(ATTR_NORMAL);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._dynUvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(ATTR_UV);
    gl.vertexAttribPointer(ATTR_UV, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._dynColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, c, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(ATTR_COLOR);
    gl.vertexAttribPointer(ATTR_COLOR, 4, gl.FLOAT, false, 0, 0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.disableVertexAttribArray(ATTR_COLOR);
    // Preserve last glColor4f from strip (matches OpenGL immediate mode)
    this.setColor(1.0 - scale, scale, 0.0, 0.5);
  }

  // Mirrors glListBase(digital_font); glCallLists(len, GL_BYTE, text);
  drawBitmapText(text) {
    if (!text) return;
    const gl = this.gl;
    const maxChars = Math.floor(this._textUv.length / 12);
    if (text.length > maxChars) {
      this._textPos = new Float32Array(text.length * 6 * 3);
      this._textUv = new Float32Array(text.length * 6 * 2);
    }

    const pos = this._textPos;
    const uv = this._textUv;
    let cursorX = 0;
    let verts = 0;

    for (let i = 0; i < text.length; i++) {
      // GL_BYTE interprets char as signed 8-bit (-128..127); standard ASCII is 0..127.
      const code = text.charCodeAt(i);
      if (code < 0 || code >= 128) continue;
      const g = this.fontGlyphs[code];
      if (!g) continue; // Unpopulated display list: no quad, no advance (e.g. ':' and '-').

      const x0 = cursorX;
      const x1 = cursorX + g.width;
      const y0 = 0;
      const y1 = g.height;

      // Two CCW triangles matching GL_QUADS (0,0)->(w,0)->(w,h)->(0,h)
      const p = verts * 3;
      pos[p] = x0; pos[p + 1] = y0; pos[p + 2] = 0;
      pos[p + 3] = x1; pos[p + 4] = y0; pos[p + 5] = 0;
      pos[p + 6] = x1; pos[p + 7] = y1; pos[p + 8] = 0;
      pos[p + 9] = x0; pos[p + 10] = y0; pos[p + 11] = 0;
      pos[p + 12] = x1; pos[p + 13] = y1; pos[p + 14] = 0;
      pos[p + 15] = x0; pos[p + 16] = y1; pos[p + 17] = 0;

      const t = verts * 2;
      uv[t] = g.u0; uv[t + 1] = g.v0;
      uv[t + 2] = g.u1; uv[t + 3] = g.v0;
      uv[t + 4] = g.u1; uv[t + 5] = g.v1;
      uv[t + 6] = g.u0; uv[t + 7] = g.v0;
      uv[t + 8] = g.u1; uv[t + 9] = g.v1;
      uv[t + 10] = g.u0; uv[t + 11] = g.v1;

      verts += 6;
      cursorX += g.advance;
    }

    if (verts > 0) {
      this._syncModelView();

      gl.bindBuffer(gl.ARRAY_BUFFER, this._dynPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, pos.subarray(0, verts * 3), gl.STREAM_DRAW);
      gl.enableVertexAttribArray(ATTR_POS);
      gl.vertexAttribPointer(ATTR_POS, 3, gl.FLOAT, false, 0, 0);

      gl.disableVertexAttribArray(ATTR_NORMAL);

      gl.bindBuffer(gl.ARRAY_BUFFER, this._dynUvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, uv.subarray(0, verts * 2), gl.STREAM_DRAW);
      gl.enableVertexAttribArray(ATTR_UV);
      gl.vertexAttribPointer(ATTR_UV, 2, gl.FLOAT, false, 0, 0);

      gl.disableVertexAttribArray(ATTR_COLOR);
      gl.vertexAttrib4fv(ATTR_COLOR, this.color);

      gl.drawArrays(gl.TRIANGLES, 0, verts);
    }

    if (cursorX !== 0) {
      this.translate(cursorX, 0, 0);
    }
  }
}
