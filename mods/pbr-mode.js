/*
 * True 3D Cook-Torrance Metallic-Roughness PBR WebGL Renderer Mod for Y.A.A.C. v1.1.
 *
 * - Enabled by default whenever mods are active; cleanly disabled via ?nomods,
 *   ?mods=0, ?3d=0, ?pbr=0, or the Win95 menu-bar [3D] toggle (localStorage).
 * - Renders ALL active playfield objects (player ship, icy shielded ship +
 *   translucent Fresnel energy sphere, all 3 alien hulls, all 8 distinct 3D
 *   tumbling asteroid themes, 3 faceted bonus crystals, 4 projectile types,
 *   turbulent 3D fireball bursts, starfield, thrust, and shrapnel) using a real
 *   Cook-Torrance GGX PBR WebGL shader with studio IBL & dynamic explosion lights.
 * - Zero edits to src/; ?nomods leaves stock 1996 8-bit rendering 100% pure.
 */

import {
  VIRTUAL_WIDTH,
  VIRTUAL_HEIGHT,
  DIR_COUNT,
  FADE_STEPS,
  ROCK_TIERS,
  AlienKind,
  BonusKind,
  GameState,
} from '../src/constants.js';
import {
  FLOATS_PER_VERTEX,
  buildShipMesh,
  buildShieldBubbleMesh,
  buildAlienMesh,
  buildRockMesh,
  buildBonusMesh,
  buildBulletMesh,
  buildFireballMesh,
} from './pbr-meshes.js';
import {
  MAX_POINT_LIGHTS,
  PBR_VERT_SRC,
  PBR_FRAG_SRC,
  PARTICLE_VERT_SRC,
  PARTICLE_FRAG_SRC,
} from './pbr-shaders.js';

export const PBR_STORAGE_KEY = 'yaac11.mod.pbr3d';
export const CAMERA_Z = 900;

const ACTIVE_PLAYFIELD_STATES = new Set([
  GameState.START_NEW_FADE_IN,
  GameState.LOAD_FADE_IN,
  GameState.PLAYING,
  GameState.PAUSED,
  GameState.RESPAWN,
  GameState.NEXT_WAVE,
  GameState.GAME_OVER_FADE_OUT,
]);

export function isActivePlayfieldState(state) {
  return ACTIVE_PLAYFIELD_STATES.has(state);
}

export function parsePbrSetting({ search = '', storage = null } = {}) {
  const params = new URLSearchParams(search);
  for (const key of ['3d', 'pbr', 'hd']) {
    if (params.has(key)) {
      const val = params.get(key);
      return val !== '0' && val !== 'false';
    }
  }
  try {
    const saved = storage?.getItem?.(PBR_STORAGE_KEY);
    if (saved === '0') return false;
    if (saved === '1') return true;
  } catch {
    // Ignore storage read restrictions.
  }
  return true;
}

// Convert YAAC Fastgraph (ix = left, iy = bottom inclusive) to right-handed world center (+Y up).
export function entityToWorldCenter(x, y, size) {
  const cx = x + size * 0.5;
  const cyScreen = y - size * 0.5 + 1;
  return [cx, VIRTUAL_HEIGHT - cyScreen, 0];
}

// Per-entity identity seeds + unwrapped continuous rock tumble phase (survives array compaction & 32->1 wrap).
export function createEntityStateTracker() {
  const map = new WeakMap();
  let nextId = 1;
  const stepAngle = (Math.PI * 2) / DIR_COUNT;

  function ensure(entity, initialFrame = 1) {
    let st = map.get(entity);
    if (!st) {
      const id = nextId++;
      st = {
        seed: id * 1.61803398875,
        lastFrame: initialFrame,
        unwrappedFrame: initialFrame - 1,
      };
      map.set(entity, st);
    }
    return st;
  }

  return {
    getSeed(entity) {
      return ensure(entity).seed;
    },
    getRockPhaseAndSeed(rock) {
      const frame = rock.frame || 1;
      const st = ensure(rock, frame);
      let delta = frame - st.lastFrame;
      if (delta < -(DIR_COUNT / 2)) delta += DIR_COUNT;
      else if (delta > DIR_COUNT / 2) delta -= DIR_COUNT;
      st.unwrappedFrame += delta;
      st.lastFrame = frame;
      return {
        phase: st.unwrappedFrame * stepAngle,
        seed: st.seed,
      };
    },
  };
}

// Column-major 4x4 perspective * view projection where z=0 maps 1:1 to [0..500] x [0..400].
export function createPlayfieldProjMatrix() {
  const aspect = VIRTUAL_WIDTH / VIRTUAL_HEIGHT;
  const f = CAMERA_Z / (VIRTUAL_HEIGHT * 0.5); // 4.5
  const near = 100;
  const far = 2000;
  const nf = 1 / (near - far);

  // Perspective matrix P
  const p00 = f / aspect;
  const p11 = f;
  const p22 = (far + near) * nf;
  const p32 = 2 * far * near * nf;

  // View translation T(-250, -200, -CAMERA_Z) composed into P * T
  const tx = -VIRTUAL_WIDTH * 0.5;
  const ty = -VIRTUAL_HEIGHT * 0.5;
  const tz = -CAMERA_Z;

  return new Float32Array([
    p00, 0, 0, 0,
    0, p11, 0, 0,
    0, 0, p22, -1,
    p00 * tx, p11 * ty, p22 * tz + p32, -tz,
  ]);
}

// Column-major model matrix: T(tx, ty, tz) * Rz(rz) * Ry(ry) * Rx(rx) * S(scale).
export function composeModelMatrix(tx, ty, tz, rx, ry, rz, scale = 1) {
  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const cz = Math.cos(rz);
  const sz = Math.sin(rz);

  // R = Rz * Ry * Rx
  const r00 = cz * cy;
  const r10 = sz * cy;
  const r20 = -sy;

  const r01 = cz * sy * sx - sz * cx;
  const r11 = sz * sy * sx + cz * cx;
  const r21 = cy * sx;

  const r02 = cz * sy * cx + sz * sx;
  const r12 = sz * sy * cx - cz * sx;
  const r22 = cy * cx;

  const model = new Float32Array([
    r00 * scale, r10 * scale, r20 * scale, 0,
    r01 * scale, r11 * scale, r21 * scale, 0,
    r02 * scale, r12 * scale, r22 * scale, 0,
    tx, ty, tz, 1,
  ]);

  // Pure orthonormal rotation matrix for normals (scale-free so normals stay unit length).
  const normalMat = new Float32Array([
    r00, r10, r20,
    r01, r11, r21,
    r02, r12, r22,
  ]);

  return { model, normalMat };
}

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'Shader compile error';
    gl.deleteShader(sh);
    throw new Error(log);
  }
  return sh;
}

function linkProgram(gl, vertSrc, fragSrc, attribOrder) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  for (let i = 0; i < attribOrder.length; i++) {
    gl.bindAttribLocation(prog, i, attribOrder[i]);
  }
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'Program link error';
    gl.deleteProgram(prog);
    throw new Error(log);
  }
  return prog;
}

function uploadMesh(gl, mesh) {
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);

  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

  return { vbo, ibo, count: mesh.indices.length };
}

function paletteColorNorm(palette, idx) {
  return [
    (palette[idx * 3] || 0) / 255,
    (palette[idx * 3 + 1] || 0) / 255,
    (palette[idx * 3 + 2] || 0) / 255,
  ];
}

export function initPbrModeMod({
  engine,
  ui,
  search = '',
  doc = typeof document !== 'undefined' ? document : null,
  win = typeof window !== 'undefined' ? window : null,
  storage = null,
} = {}) {
  if (!engine || !ui || !doc || !ui.canvas || !ui.playfieldWrap) {
    return null;
  }

  const store = storage || (() => {
    try { return win?.localStorage || null; } catch { return null; }
  })();

  let enabled = parsePbrSetting({ search, storage: store });
  const glScale = win ? Math.min(3, Math.max(2, Math.round(win.devicePixelRatio || 2))) : 2;

  const styleEl = doc.createElement('style');
  styleEl.id = 'yaac-pbr-style';
  styleEl.textContent = `
    .yaac-pbr-canvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      display: none;
      pointer-events: none;
      z-index: 2;
    }
    .yaac-pbr-toggle {
      margin-left: auto;
      margin-right: 3px;
      align-self: center;
      height: 15px;
      padding: 0 6px;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      background: var(--w95-face, #c0c0c0);
      color: var(--w95-text, #000000);
      font-family: var(--w95-font-ui, Tahoma, sans-serif);
      font-size: 10px;
      font-weight: 700;
      line-height: 1;
      cursor: pointer;
      border-top: 1px solid var(--w95-hilite, #ffffff);
      border-left: 1px solid var(--w95-hilite, #ffffff);
      border-right: 1px solid var(--w95-dkshadow, #404040);
      border-bottom: 1px solid var(--w95-dkshadow, #404040);
      user-select: none;
      -webkit-user-select: none;
    }
    .yaac-pbr-toggle.active {
      background: #d4e4dc;
      border-top: 1px solid var(--w95-dkshadow, #404040);
      border-left: 1px solid var(--w95-dkshadow, #404040);
      border-right: 1px solid var(--w95-hilite, #ffffff);
      border-bottom: 1px solid var(--w95-hilite, #ffffff);
    }
    .yaac-pbr-led {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #787878;
      box-shadow: inset 0 1px 1px rgba(0, 0, 0, 0.45);
    }
    .yaac-pbr-toggle.active .yaac-pbr-led {
      background: #00c464;
      box-shadow: 0 0 4px #00f080;
    }
  `;
  doc.head.appendChild(styleEl);

  const glCanvas = doc.createElement('canvas');
  glCanvas.id = 'yaac-pbr-canvas';
  glCanvas.className = 'yaac-pbr-canvas';
  glCanvas.width = VIRTUAL_WIDTH * glScale;
  glCanvas.height = VIRTUAL_HEIGHT * glScale;
  ui.playfieldWrap.appendChild(glCanvas);

  const toggleBtn = doc.createElement('button');
  toggleBtn.type = 'button';
  toggleBtn.id = 'btn-pbr-toggle';
  toggleBtn.className = 'yaac-pbr-toggle';
  const ledSpan = doc.createElement('span');
  ledSpan.className = 'yaac-pbr-led';
  ledSpan.setAttribute('aria-hidden', 'true');
  const labelSpan = doc.createElement('span');
  labelSpan.textContent = '3D';
  toggleBtn.appendChild(ledSpan);
  toggleBtn.appendChild(labelSpan);
  if (ui.menuBar) {
    ui.menuBar.appendChild(toggleBtn);
  }

  let gl = null;
  let glResources = null;
  let webglAvailable = false;

  try {
    const ctxOpts = { alpha: false, antialias: true, depth: true, powerPreference: 'high-performance' };
    gl = glCanvas.getContext('webgl2', ctxOpts) || glCanvas.getContext('webgl', ctxOpts) || glCanvas.getContext('experimental-webgl', ctxOpts);
    if (gl) {
      const pbrProg = linkProgram(gl, PBR_VERT_SRC, PBR_FRAG_SRC, ['a_pos', 'a_normal', 'a_color', 'a_mat']);
      const partProg = linkProgram(gl, PARTICLE_VERT_SRC, PARTICLE_FRAG_SRC, ['a_pos', 'a_color', 'a_size', 'a_glow']);

      const meshes = {
        ship: uploadMesh(gl, buildShipMesh({ shielded: false })),
        shipShielded: uploadMesh(gl, buildShipMesh({ shielded: true })),
        shieldBubble: uploadMesh(gl, buildShieldBubbleMesh()),
        aliens: {
          [AlienKind.WIMPY]: uploadMesh(gl, buildAlienMesh(AlienKind.WIMPY)),
          [AlienKind.HEFTY]: uploadMesh(gl, buildAlienMesh(AlienKind.HEFTY)),
          [AlienKind.MINER]: uploadMesh(gl, buildAlienMesh(AlienKind.MINER)),
        },
        rocks: Array.from({ length: 8 }, (_, rs) => uploadMesh(gl, buildRockMesh(rs))),
        bonuses: {
          [BonusKind.ENGINE]: uploadMesh(gl, buildBonusMesh(BonusKind.ENGINE)),
          [BonusKind.WEAPON]: uploadMesh(gl, buildBonusMesh(BonusKind.WEAPON)),
          [BonusKind.SHIELD]: uploadMesh(gl, buildBonusMesh(BonusKind.SHIELD)),
        },
        bullets: {
          player: uploadMesh(gl, buildBulletMesh('player')),
          alienPlasma: uploadMesh(gl, buildBulletMesh('alienPlasma')),
          alienMine: uploadMesh(gl, buildBulletMesh('alienMine')),
          firebolt: uploadMesh(gl, buildBulletMesh('firebolt')),
        },
        fireball: uploadMesh(gl, buildFireballMesh()),
      };

      const particleVbo = gl.createBuffer();
      const ptLocs = [];
      const ptColorLocs = [];
      for (let i = 0; i < MAX_POINT_LIGHTS; i++) {
        ptLocs.push(gl.getUniformLocation(pbrProg, `u_ptPos[${i}]`));
        ptColorLocs.push(gl.getUniformLocation(pbrProg, `u_ptColor[${i}]`));
      }

      glResources = {
        pbrProg,
        partProg,
        meshes,
        particleVbo,
        pbrUni: {
          u_proj: gl.getUniformLocation(pbrProg, 'u_proj'),
          u_model: gl.getUniformLocation(pbrProg, 'u_model'),
          u_normalMat: gl.getUniformLocation(pbrProg, 'u_normalMat'),
          u_camPos: gl.getUniformLocation(pbrProg, 'u_camPos'),
          u_shaderMode: gl.getUniformLocation(pbrProg, 'u_shaderMode'),
          u_time: gl.getUniformLocation(pbrProg, 'u_time'),
          u_animT: gl.getUniformLocation(pbrProg, 'u_animT'),
          u_emissiveBoost: gl.getUniformLocation(pbrProg, 'u_emissiveBoost'),
          u_tintOverride: gl.getUniformLocation(pbrProg, 'u_tintOverride'),
          u_tintMix: gl.getUniformLocation(pbrProg, 'u_tintMix'),
          u_alpha: gl.getUniformLocation(pbrProg, 'u_alpha'),
          u_fade: gl.getUniformLocation(pbrProg, 'u_fade'),
          ptLocs,
          ptColorLocs,
        },
        partUni: {
          u_proj: gl.getUniformLocation(partProg, 'u_proj'),
          u_scale: gl.getUniformLocation(partProg, 'u_scale'),
          u_fade: gl.getUniformLocation(partProg, 'u_fade'),
        },
      };
      webglAvailable = true;
    }
  } catch (err) {
    console.warn('3D PBR WebGL init failed; falling back to 1996 8-bit renderer:', err);
    webglAvailable = false;
  }

  const projMatrix = createPlayfieldProjMatrix();
  const ptPosBuf = new Float32Array(MAX_POINT_LIGHTS * 3);
  const ptColBuf = new Float32Array(MAX_POINT_LIGHTS * 3);
  const tracker = createEntityStateTracker();
  let shipBank = 0;
  let lastBankTick = -1;

  const syncButton = () => {
    const active = enabled && webglAvailable;
    toggleBtn.classList.toggle('active', active);
    toggleBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
    toggleBtn.title = webglAvailable
      ? (active ? '3D PBR WebGL Graphics ON (click for 1996 8-bit)' : '1996 8-bit Graphics (click for 3D PBR WebGL)')
      : '3D PBR WebGL unavailable in this browser';
  };
  syncButton();

  function bindMeshAndDraw(meshGpu, model, normalMat, shaderMode, timeSec, animT = 0, emissiveBoost = 1, tint = null, tintMix = 0, alpha = 1) {
    const { pbrUni } = glResources;
    gl.uniformMatrix4fv(pbrUni.u_model, false, model);
    gl.uniformMatrix3fv(pbrUni.u_normalMat, false, normalMat);
    gl.uniform1i(pbrUni.u_shaderMode, shaderMode);
    gl.uniform1f(pbrUni.u_time, timeSec);
    gl.uniform1f(pbrUni.u_animT, animT);
    gl.uniform1f(pbrUni.u_emissiveBoost, emissiveBoost);
    if (tint) {
      gl.uniform3f(pbrUni.u_tintOverride, tint[0], tint[1], tint[2]);
    } else {
      gl.uniform3f(pbrUni.u_tintOverride, 0, 0, 0);
    }
    gl.uniform1f(pbrUni.u_tintMix, tintMix);
    gl.uniform1f(pbrUni.u_alpha, alpha);

    const stride = FLOATS_PER_VERTEX * 4;
    gl.bindBuffer(gl.ARRAY_BUFFER, meshGpu.vbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, stride, 36);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, meshGpu.ibo);
    gl.drawElements(gl.TRIANGLES, meshGpu.count, gl.UNSIGNED_SHORT, 0);
  }

  function collectDynamicLights() {
    ptPosBuf.fill(0);
    ptColBuf.fill(0);
    let li = 0;

    // Prioritize active fireballs, then ship shield/thrust, then alien plasma
    for (let i = 0; i < engine.fireballs.length && li < MAX_POINT_LIGHTS; i++) {
      const f = engine.fireballs[i];
      if (f.dead) continue;
      const [wx, wy] = entityToWorldCenter(f.x, f.y, 24);
      const strength = 2.6 * (1 - (f.frame - 1) / 14);
      ptPosBuf[li * 3] = wx;
      ptPosBuf[li * 3 + 1] = wy;
      ptPosBuf[li * 3 + 2] = 16;
      ptColBuf[li * 3] = 1.0 * strength;
      ptColBuf[li * 3 + 1] = 0.45 * strength;
      ptColBuf[li * 3 + 2] = 0.08 * strength;
      li++;
    }

    if (engine.ship && engine.ship.alive && li < MAX_POINT_LIGHTS) {
      const [sx, sy] = entityToWorldCenter(engine.ship.x, engine.ship.y, 32);
      if (engine.ship.shieldOn) {
        ptPosBuf[li * 3] = sx;
        ptPosBuf[li * 3 + 1] = sy;
        ptPosBuf[li * 3 + 2] = 14;
        ptColBuf[li * 3] = 0.3;
        ptColBuf[li * 3 + 1] = 0.7;
        ptColBuf[li * 3 + 2] = 1.6;
        li++;
      } else if (engine.input?.thrust?.held && engine.engCur >= 3) {
        ptPosBuf[li * 3] = sx;
        ptPosBuf[li * 3 + 1] = sy;
        ptPosBuf[li * 3 + 2] = 10;
        ptColBuf[li * 3] = 1.3;
        ptColBuf[li * 3 + 1] = 0.65;
        ptColBuf[li * 3 + 2] = 0.15;
        li++;
      }
    }

    for (let i = 0; i < engine.bullets.length && li < MAX_POINT_LIGHTS; i++) {
      const b = engine.bullets[i];
      if (b.dead || b.spriteIdx === 1) continue;
      const [bx, by] = entityToWorldCenter(b.x, b.y, 8);
      ptPosBuf[li * 3] = bx;
      ptPosBuf[li * 3 + 1] = by;
      ptPosBuf[li * 3 + 2] = 8;
      ptColBuf[li * 3] = 1.1;
      ptColBuf[li * 3 + 1] = 0.5;
      ptColBuf[li * 3 + 2] = 0.1;
      li++;
    }
  }

  function renderParticles(fadeNorm) {
    const pal = engine.assets.palette;
    const data = [];

    if (engine.config.drawStarfield) {
      for (let i = 0; i < engine.stars.length; i++) {
        const st = engine.stars[i];
        const [r, g, b] = paletteColorNorm(pal, st.color);
        const lum = r + g + b;
        data.push(st.x, VIRTUAL_HEIGHT - st.y, r, g, b, lum > 1.8 ? 3.2 : 2.1, lum > 1.8 ? 0.9 : 0.35);
      }
    }

    if (engine.config.drawShrapnel) {
      for (let i = 0; i < engine.shrapnel.length; i++) {
        const p = engine.shrapnel[i];
        if (p.dead) continue;
        const [r, g, b] = paletteColorNorm(pal, 0x21 - p.frame);
        const sz = Math.max(1.8, 3.6 - (p.frame - 1) * 0.12);
        data.push(p.x + 1, VIRTUAL_HEIGHT - p.y, r, g, b, sz, 0.45);
      }
    }

    if (engine.config.drawThrust) {
      for (let i = 0; i < engine.thrustParticles.length; i++) {
        const p = engine.thrustParticles[i];
        if (p.dead) continue;
        const [r, g, b] = paletteColorNorm(pal, 0x90 - p.frame);
        const sz = Math.max(2.0, 4.8 - (p.frame - 1) * 0.18);
        data.push(p.x + 1, VIRTUAL_HEIGHT - p.y, r, g, b, sz, 1.0);
      }
    }

    if (data.length === 0) return;
    const { partProg, particleVbo, partUni } = glResources;
    const buf = new Float32Array(data);
    gl.useProgram(partProg);
    gl.uniformMatrix4fv(partUni.u_proj, false, projMatrix);
    gl.uniform1f(partUni.u_scale, glScale);
    gl.uniform1f(partUni.u_fade, fadeNorm);

    gl.bindBuffer(gl.ARRAY_BUFFER, particleVbo);
    gl.bufferData(gl.ARRAY_BUFFER, buf, gl.DYNAMIC_DRAW);
    const stride = 7 * 4;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, stride, 20);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 24);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.POINTS, 0, data.length / 7);
    gl.enable(gl.DEPTH_TEST);
  }

  function renderPbrScene() {
    const { pbrProg, meshes, pbrUni } = glResources;
    const timeSec = engine.tick * 0.055;
    const fadeNorm = Math.max(0, Math.min(1, engine.fadeLevel / FADE_STEPS));

    // Update smooth banking roll on player turn
    if (engine.tick !== lastBankTick) {
      lastBankTick = engine.tick;
      const targetBank =
        engine.input?.spinCCW?.held && !engine.input?.spinCW?.held
          ? -0.32
          : engine.input?.spinCW?.held && !engine.input?.spinCCW?.held
            ? 0.32
            : 0.0;
      shipBank += (targetBank - shipBank) * 0.28;
    }

    gl.viewport(0, 0, glCanvas.width, glCanvas.height);
    gl.clearColor(0, 0, 0, 1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1. Stars, Shrapnel, and Thrust glow particles (background/additive-style layer)
    renderParticles(fadeNorm);

    // 2. Opaque PBR 3D meshes pass
    gl.useProgram(pbrProg);
    gl.uniformMatrix4fv(pbrUni.u_proj, false, projMatrix);
    gl.uniform3f(pbrUni.u_camPos, VIRTUAL_WIDTH * 0.5, VIRTUAL_HEIGHT * 0.5, CAMERA_Z);
    gl.uniform1f(pbrUni.u_fade, fadeNorm);

    collectDynamicLights();
    for (let i = 0; i < MAX_POINT_LIGHTS; i++) {
      gl.uniform3f(pbrUni.ptLocs[i], ptPosBuf[i * 3], ptPosBuf[i * 3 + 1], ptPosBuf[i * 3 + 2]);
      gl.uniform3f(pbrUni.ptColorLocs[i], ptColBuf[i * 3], ptColBuf[i * 3 + 1], ptColBuf[i * 3 + 2]);
    }

    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    // 2a. Rocks (all 8 rocksets, smooth unwrapped 3D tumbling & WeakMap identity)
    const rs = ((engine.rockSetIndex || 0) % 8 + 8) % 8;
    const rockShaderMode = rs === 0 ? 0 : rs;
    const rockMesh = meshes.rocks[rs];
    for (let i = 0; i < engine.rocks.length; i++) {
      const r = engine.rocks[i];
      if (r.dead) continue;
      const [wx, wy] = entityToWorldCenter(r.x, r.y, r.size);
      const radius = ROCK_TIERS[r.size]?.radius || (r.size * 0.44);
      const { phase, seed } = tracker.getRockPhaseAndSeed(r);
      const { model, normalMat } = composeModelMatrix(
        wx, wy, 0,
        phase * 0.85 + seed,
        phase * 1.15 + seed * 0.7,
        phase * 0.65,
        radius
      );
      bindMeshAndDraw(rockMesh, model, normalMat, rockShaderMode, timeSec);
    }

    // 2b. Aliens (WIMPY, HEFTY, MINER)
    for (let i = 0; i < engine.aliens.length; i++) {
      const a = engine.aliens[i];
      if (a.dead) continue;
      const [wx, wy] = entityToWorldCenter(a.x, a.y, 32);
      const yaw = ((a.dir - 1) * Math.PI * 2) / DIR_COUNT;
      const seed = tracker.getSeed(a);
      const wobble = 0.24 * Math.sin(timeSec * 2.6 + seed);
      const { model, normalMat } = composeModelMatrix(wx, wy, 4, wobble, 0.08 * Math.cos(timeSec * 2.1 + seed), yaw, 1);
      const meshGpu = meshes.aliens[a.alienKind] || meshes.aliens[AlienKind.WIMPY];
      bindMeshAndDraw(meshGpu, model, normalMat, 0, timeSec);
    }

    // 2c. Bullets
    for (let i = 0; i < engine.bullets.length; i++) {
      const b = engine.bullets[i];
      if (b.dead) continue;
      const [wx, wy] = entityToWorldCenter(b.x, b.y, 8);
      const seed = tracker.getSeed(b);
      let meshGpu = meshes.bullets.player;
      let rx = timeSec * 2.0 + seed;
      let ry = timeSec * 1.6 + seed;
      let rz = 0;
      if (b.spriteIdx === 2) {
        meshGpu = meshes.bullets.alienPlasma;
      } else if (b.spriteIdx >= 3 && b.spriteIdx <= 6) {
        meshGpu = meshes.bullets.alienMine;
        rz = ((b.spriteIdx - 3) * Math.PI) / 4 + timeSec * 4.5;
        rx = timeSec * 3.1 + seed;
        ry = timeSec * 2.4;
      } else if (b.spriteIdx >= 7) {
        meshGpu = meshes.bullets.firebolt;
      }
      const { model, normalMat } = composeModelMatrix(wx, wy, 6, rx, ry, rz, 1);
      bindMeshAndDraw(meshGpu, model, normalMat, 0, timeSec, 0, 1.15);
    }

    // 2d. Bonus Crystals (rotating 3D gems pulsing with b.anim)
    for (let i = 0; i < engine.bonuses.length; i++) {
      const b = engine.bonuses[i];
      if (b.dead) continue;
      const [wx, wy] = entityToWorldCenter(b.x, b.y, 24);
      const seed = tracker.getSeed(b);
      const pulse = (b.anim >> 1) === 1 ? 1.85 : 0.85;
      const { model, normalMat } = composeModelMatrix(
        wx, wy, 4,
        0.55 + 0.18 * Math.sin(timeSec * 3.0 + seed),
        timeSec * 2.6 + seed,
        timeSec * 1.4,
        1
      );
      const meshGpu = meshes.bonuses[b.bonusKind] || meshes.bonuses[BonusKind.ENGINE];
      bindMeshAndDraw(meshGpu, model, normalMat, 0, timeSec, 0, pulse);
    }

    // 2e. Player Ship
    let shipWorld = null;
    if (engine.ship && engine.ship.alive) {
      const blinkVisible = engine.tick > engine.respawnEndTick || (engine.tick % 2 === 0);
      if (blinkVisible) {
        shipWorld = entityToWorldCenter(engine.ship.x, engine.ship.y, 32);
        const yaw = ((engine.ship.dir - 1) * Math.PI * 2) / DIR_COUNT;
        const thrustPitch = engine.input?.thrust?.held && engine.engCur >= 3 ? -0.10 : 0.0;
        const thrustBoost = engine.input?.thrust?.held && engine.engCur >= 3 ? 2.4 : 0.9;
        const { model, normalMat } = composeModelMatrix(
          shipWorld[0], shipWorld[1], 8,
          shipBank,
          thrustPitch,
          yaw,
          1
        );
        const shipMesh = engine.ship.shieldOn ? meshes.shipShielded : meshes.ship;
        bindMeshAndDraw(shipMesh, model, normalMat, 0, timeSec, 0, thrustBoost);
      }
    }

    // 3. Translucent PBR pass (Fireballs + Shield Energy Bubble)
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);

    if (engine.config.drawFireball) {
      for (let i = 0; i < engine.fireballs.length; i++) {
        const f = engine.fireballs[i];
        if (f.dead) continue;
        const [wx, wy] = entityToWorldCenter(f.x, f.y, 24);
        const seed = tracker.getSeed(f);
        const animT = Math.max(0, Math.min(1, (f.frame - 1) / 11));
        const sc = 0.55 + animT * 0.65;
        const { model, normalMat } = composeModelMatrix(wx, wy, 10, animT * 1.8 + seed, animT * 2.2, seed, sc);
        bindMeshAndDraw(meshes.fireball, model, normalMat, 9, timeSec, animT, 1.3);
      }
    }

    if (shipWorld && engine.ship.shieldOn) {
      const { model, normalMat } = composeModelMatrix(shipWorld[0], shipWorld[1], 8, 0, timeSec * 0.7, 0, 1);
      bindMeshAndDraw(meshes.shieldBubble, model, normalMat, 8, timeSec, 0, 1.15);
    }

    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  const origRender = ui.render.bind(ui);

  function syncCanvasSize() {
    const targetW = Math.max(VIRTUAL_WIDTH * glScale, Math.round((ui.playfieldW || VIRTUAL_WIDTH) * glScale));
    const targetH = Math.max(VIRTUAL_HEIGHT * glScale, Math.round((ui.playfieldH || VIRTUAL_HEIGHT) * glScale));
    if (glCanvas.width !== targetW || glCanvas.height !== targetH) {
      glCanvas.width = targetW;
      glCanvas.height = targetH;
    }
  }

  function render3dOrStock(forceHud = false) {
    const show3d = enabled && webglAvailable && isActivePlayfieldState(engine.state);
    if (!show3d) {
      glCanvas.style.display = 'none';
      origRender(forceHud);
      return;
    }

    syncCanvasSize();
    // Keep ui.canvas hit-testable (pointer-events: none on glCanvas passes clicks straight through).
    glCanvas.style.display = 'block';
    renderPbrScene();
    ui.syncHud(forceHud);
  }

  ui.render = render3dOrStock;

  const setEnabled = (next) => {
    enabled = Boolean(next);
    try {
      store?.setItem?.(PBR_STORAGE_KEY, enabled ? '1' : '0');
    } catch {
      // Ignore storage write errors.
    }
    syncButton();
    render3dOrStock(true);
  };

  const onToggleClick = (e) => {
    e.preventDefault();
    setEnabled(!enabled);
    toggleBtn.blur();
  };
  toggleBtn.addEventListener('click', onToggleClick);

  const onContextLost = (e) => {
    if (typeof e?.preventDefault === 'function') e.preventDefault();
    webglAvailable = false;
    syncButton();
    render3dOrStock(true);
  };
  glCanvas.addEventListener('webglcontextlost', onContextLost);

  render3dOrStock(true);

  return {
    id: 'pbr-3d-mode',
    glScale,
    glCanvas,
    webglAvailable,
    toggleButton: toggleBtn,
    isEnabled: () => enabled && webglAvailable,
    isPreferenceEnabled: () => enabled,
    setEnabled,
    toggle: () => setEnabled(!enabled),
    destroy() {
      toggleBtn.removeEventListener('click', onToggleClick);
      glCanvas.removeEventListener('webglcontextlost', onContextLost);
      ui.render = origRender;
      glCanvas.style.display = 'none';
      origRender(true);
      if (gl && glResources) {
        const { pbrProg, partProg, meshes, particleVbo } = glResources;
        const allMeshes = [
          meshes.ship,
          meshes.shipShielded,
          meshes.shieldBubble,
          meshes.fireball,
          ...Object.values(meshes.aliens),
          ...meshes.rocks,
          ...Object.values(meshes.bonuses),
          ...Object.values(meshes.bullets),
        ];
        for (const m of allMeshes) {
          if (m?.vbo) gl.deleteBuffer(m.vbo);
          if (m?.ibo) gl.deleteBuffer(m.ibo);
        }
        gl.deleteBuffer(particleVbo);
        gl.deleteProgram(pbrProg);
        gl.deleteProgram(partProg);
      }
      glCanvas.remove();
      toggleBtn.remove();
      styleEl.remove();
    },
  };
}
