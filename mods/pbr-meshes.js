/*
 * Procedural True-3D PBR Mesh Generators for Y.A.A.C. v1.1 (1996 David Bollinger).
 *
 * Right-handed world space per object (local units match virtual pixels at z = 0):
 *   +X = forward / right, +Y = up, +Z = toward camera.
 *
 * Vertex layout (12 floats = 48 bytes):
 *   [px, py, pz, nx, ny, nz, r, g, b, metallic, roughness, emissive]
 *
 * Zero DOM or WebGL dependencies so mesh invariants & bounds are 100% testable in Node.
 */

import { AlienKind, BonusKind } from '../src/constants.js';

export const FLOATS_PER_VERTEX = 12;

function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function norm3(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function triNormal(a, b, c) {
  return norm3(cross3(sub3(b, a), sub3(c, a)));
}

function hash3(x, y, z, seed = 1) {
  const h = Math.sin(x * 127.1 + y * 311.7 + z * 74.7 + seed * 19.19) * 43758.5453123;
  return h - Math.floor(h);
}

// Smooth 3D gradient-like value noise for organic asteroid displacement.
export function noise3D(x, y, z, seed = 1) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const n000 = hash3(ix, iy, iz, seed);
  const n100 = hash3(ix + 1, iy, iz, seed);
  const n010 = hash3(ix, iy + 1, iz, seed);
  const n110 = hash3(ix + 1, iy + 1, iz, seed);
  const n001 = hash3(ix, iy, iz + 1, seed);
  const n101 = hash3(ix + 1, iy, iz + 1, seed);
  const n011 = hash3(ix, iy + 1, iz + 1, seed);
  const n111 = hash3(ix + 1, iy + 1, iz + 1, seed);

  const x00 = n000 + (n100 - n000) * ux;
  const x10 = n010 + (n110 - n010) * ux;
  const x01 = n001 + (n101 - n001) * ux;
  const x11 = n011 + (n111 - n011) * ux;
  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;
  return (y0 + (y1 - y0) * uz) * 2 - 1;
}

export function fbm3D(x, y, z, seed = 1, octaves = 3) {
  let sum = 0;
  let amp = 0.55;
  let freq = 1.0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * noise3D(x * freq, y * freq, z * freq, seed + i * 7);
    freq *= 2.03;
    amp *= 0.5;
  }
  return sum;
}

export class MeshBuilder {
  constructor() {
    this.verts = [];
    this.indices = [];
  }

  pushVertex(pos, normal, mat) {
    const idx = this.verts.length / FLOATS_PER_VERTEX;
    const [r, g, b] = mat.color;
    this.verts.push(
      pos[0], pos[1], pos[2],
      normal[0], normal[1], normal[2],
      r, g, b,
      mat.metallic ?? 0.5,
      mat.roughness ?? 0.35,
      mat.emissive ?? 0.0
    );
    return idx;
  }

  addTriangle(a, b, c, mat, nA = null, nB = null, nC = null) {
    const fn = nA && nB && nC ? null : triNormal(a, b, c);
    const i0 = this.pushVertex(a, nA || fn, mat);
    const i1 = this.pushVertex(b, nB || fn, mat);
    const i2 = this.pushVertex(c, nC || fn, mat);
    this.indices.push(i0, i1, i2);
  }

  // CCW quad (a, b, c, d) -> triangles (a, b, c) and (a, c, d).
  addQuad(a, b, c, d, mat, nA = null, nB = null, nC = null, nD = null) {
    if (nA && nB && nC && nD) {
      const i0 = this.pushVertex(a, nA, mat);
      const i1 = this.pushVertex(b, nB, mat);
      const i2 = this.pushVertex(c, nC, mat);
      const i3 = this.pushVertex(d, nD, mat);
      this.indices.push(i0, i1, i2, i0, i2, i3);
    } else {
      const fn = triNormal(a, b, c);
      const i0 = this.pushVertex(a, fn, mat);
      const i1 = this.pushVertex(b, fn, mat);
      const i2 = this.pushVertex(c, fn, mat);
      const i3 = this.pushVertex(d, fn, mat);
      this.indices.push(i0, i1, i2, i0, i2, i3);
    }
  }

  // Add a symmetric beveled 3D hull from a 2D polygon around a center point (auto-normalized to CCW).
  addBeveledPlate(pts2d, halfThick, bevelInset, topThick, matTop, matSide, center2d = null) {
    const n = pts2d.length;
    if (n < 3) return;
    let signedArea2 = 0;
    for (let i = 0; i < n; i++) {
      const [x0, y0] = pts2d[i];
      const [x1, y1] = pts2d[(i + 1) % n];
      signedArea2 += x0 * y1 - x1 * y0;
    }
    const ring = signedArea2 >= 0 ? pts2d : [...pts2d].reverse();
    let cx = 0;
    let cy = 0;
    if (center2d) {
      [cx, cy] = center2d;
    } else {
      for (const [x, y] of ring) {
        cx += x;
        cy += y;
      }
      cx /= n;
      cy /= n;
    }

    const outerTop = [];
    const outerBot = [];
    const innerTop = [];
    const innerBot = [];

    for (let i = 0; i < n; i++) {
      const [x, y] = ring[i];
      const dx = x - cx;
      const dy = y - cy;
      const len = Math.hypot(dx, dy) || 1;
      const inset = Math.min(bevelInset, len * 0.45);
      const ix = cx + dx * ((len - inset) / len);
      const iy = cy + dy * ((len - inset) / len);
      outerTop.push([x, y, halfThick]);
      outerBot.push([x, y, -halfThick]);
      innerTop.push([ix, iy, topThick]);
      innerBot.push([ix, iy, -topThick]);
    }

    const cTop = [cx, cy, topThick];
    const cBot = [cx, cy, -topThick];

    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      // Top bevel + top cap
      this.addQuad(outerTop[i], outerTop[j], innerTop[j], innerTop[i], matTop);
      this.addTriangle(innerTop[i], innerTop[j], cTop, matTop);
      // Bottom bevel + bottom cap (reversed winding for -Z)
      this.addQuad(outerBot[j], outerBot[i], innerBot[i], innerBot[j], matTop);
      this.addTriangle(innerBot[j], innerBot[i], cBot, matTop);
      // Side rim
      this.addQuad(outerBot[i], outerBot[j], outerTop[j], outerTop[i], matSide);
    }
  }

  addBox(cx, cy, cz, sx, sy, sz, mat) {
    const hx = sx * 0.5;
    const hy = sy * 0.5;
    const hz = sz * 0.5;
    const p000 = [cx - hx, cy - hy, cz - hz];
    const p100 = [cx + hx, cy - hy, cz - hz];
    const p110 = [cx + hx, cy + hy, cz - hz];
    const p010 = [cx - hx, cy + hy, cz - hz];
    const p001 = [cx - hx, cy - hy, cz + hz];
    const p101 = [cx + hx, cy - hy, cz + hz];
    const p111 = [cx + hx, cy + hy, cz + hz];
    const p011 = [cx - hx, cy + hy, cz + hz];

    this.addQuad(p001, p101, p111, p011, mat); // +Z
    this.addQuad(p100, p000, p010, p110, mat); // -Z
    this.addQuad(p101, p100, p110, p111, mat); // +X
    this.addQuad(p000, p001, p011, p010, mat); // -X
    this.addQuad(p011, p111, p110, p010, mat); // +Y
    this.addQuad(p000, p100, p101, p001, mat); // -Y
  }

  addCylinder(p0, p1, r0, r1, segs, mat, cap0 = true, cap1 = true) {
    const axis = sub3(p1, p0);
    const len = Math.hypot(axis[0], axis[1], axis[2]) || 1;
    const dir = [axis[0] / len, axis[1] / len, axis[2] / len];
    const ref = Math.abs(dir[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const u = norm3(cross3(ref, dir));
    const v = norm3(cross3(dir, u));

    const ring0 = [];
    const ring1 = [];
    const nrms = [];
    for (let i = 0; i <= segs; i++) {
      const a = (i * Math.PI * 2) / segs;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const rad = [u[0] * ca + v[0] * sa, u[1] * ca + v[1] * sa, u[2] * ca + v[2] * sa];
      ring0.push([p0[0] + rad[0] * r0, p0[1] + rad[1] * r0, p0[2] + rad[2] * r0]);
      ring1.push([p1[0] + rad[0] * r1, p1[1] + rad[1] * r1, p1[2] + rad[2] * r1]);
      nrms.push(rad);
    }

    for (let i = 0; i < segs; i++) {
      this.addQuad(
        ring0[i], ring0[i + 1], ring1[i + 1], ring1[i],
        mat,
        nrms[i], nrms[i + 1], nrms[i + 1], nrms[i]
      );
      if (cap0 && r0 > 1e-4) {
        this.addTriangle(ring0[i + 1], ring0[i], p0, mat, [-dir[0], -dir[1], -dir[2]], [-dir[0], -dir[1], -dir[2]], [-dir[0], -dir[1], -dir[2]]);
      }
      if (cap1 && r1 > 1e-4) {
        this.addTriangle(ring1[i], ring1[i + 1], p1, mat, dir, dir, dir);
      }
    }
  }

  addCone(baseCenter, tip, rBase, segs, mat) {
    this.addCylinder(baseCenter, tip, rBase, 0.001, segs, mat, true, false);
  }

  addIcosphere(center, radius, detail, matOrFn, deformFn = null, smoothNormals = true) {
    const t = (1 + Math.sqrt(5)) / 2;
    let baseVerts = [
      [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
      [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
      [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ].map(norm3);

    let faces = [
      [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];

    const midCache = new Map();
    const getMid = (i0, i1) => {
      const key = i0 < i1 ? `${i0}_${i1}` : `${i1}_${i0}`;
      if (midCache.has(key)) return midCache.get(key);
      const a = baseVerts[i0];
      const b = baseVerts[i1];
      const m = norm3([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5]);
      const idx = baseVerts.length;
      baseVerts.push(m);
      midCache.set(key, idx);
      return idx;
    };

    for (let d = 0; d < detail; d++) {
      const next = [];
      for (const [a, b, c] of faces) {
        const ab = getMid(a, b);
        const bc = getMid(b, c);
        const ca = getMid(c, a);
        next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
      }
      faces = next;
    }

    const worldPos = baseVerts.map((dir) => {
      const r = deformFn ? radius * deformFn(dir) : radius;
      return [center[0] + dir[0] * r, center[1] + dir[1] * r, center[2] + dir[2] * r];
    });

    if (smoothNormals) {
      const accN = baseVerts.map(() => [0, 0, 0]);
      for (const [a, b, c] of faces) {
        const fn = cross3(sub3(worldPos[b], worldPos[a]), sub3(worldPos[c], worldPos[a]));
        for (const i of [a, b, c]) {
          accN[i][0] += fn[0];
          accN[i][1] += fn[1];
          accN[i][2] += fn[2];
        }
      }
      const vertN = accN.map(norm3);
      const baseIndex = this.verts.length / FLOATS_PER_VERTEX;
      for (let i = 0; i < worldPos.length; i++) {
        const m = typeof matOrFn === 'function' ? matOrFn(baseVerts[i], worldPos[i]) : matOrFn;
        this.pushVertex(worldPos[i], vertN[i], m);
      }
      for (const [a, b, c] of faces) {
        this.indices.push(baseIndex + a, baseIndex + b, baseIndex + c);
      }
    } else {
      for (const [a, b, c] of faces) {
        const m = typeof matOrFn === 'function'
          ? matOrFn(baseVerts[a], worldPos[a])
          : matOrFn;
        this.addTriangle(worldPos[a], worldPos[b], worldPos[c], m);
      }
    }
    return { dirs: baseVerts, worldPos, faces };
  }

  finalize() {
    let maxR = 0;
    for (let i = 0; i < this.verts.length; i += FLOATS_PER_VERTEX) {
      const r = Math.hypot(this.verts[i], this.verts[i + 1], this.verts[i + 2]);
      if (r > maxR) maxR = r;
    }
    return {
      vertices: new Float32Array(this.verts),
      indices: new Uint16Array(this.indices),
      vertexCount: this.verts.length / FLOATS_PER_VERTEX,
      triangleCount: this.indices.length / 3,
      boundingRadius: maxR,
    };
  }
}

/* -------------------------------------------------------------------------- */
/* 1. Player Ship (`shipset` / `shipset2`) + Shield Bubble                    */
/* -------------------------------------------------------------------------- */

export function buildShipMesh({ shielded = false } = {}) {
  const mb = new MeshBuilder();

  const hullMat = shielded
    ? { color: [0.46, 0.72, 0.94], metallic: 0.86, roughness: 0.24, emissive: 0.0 }
    : { color: [0.85, 0.79, 0.72], metallic: 0.88, roughness: 0.22, emissive: 0.0 };
  const hullSideMat = shielded
    ? { color: [0.22, 0.44, 0.68], metallic: 0.84, roughness: 0.34, emissive: 0.0 }
    : { color: [0.54, 0.45, 0.38], metallic: 0.82, roughness: 0.36, emissive: 0.0 };
  const spineMat = shielded
    ? { color: [0.68, 0.88, 1.0], metallic: 0.92, roughness: 0.16, emissive: 0.0 }
    : { color: [0.95, 0.92, 0.88], metallic: 0.92, roughness: 0.16, emissive: 0.0 };
  const darkMetal = { color: [0.16, 0.17, 0.20], metallic: 0.78, roughness: 0.45, emissive: 0.0 };
  const canopyMat = shielded
    ? { color: [0.45, 0.82, 1.0], metallic: 0.15, roughness: 0.07, emissive: 0.15 }
    : { color: [0.10, 0.22, 0.36], metallic: 0.12, roughness: 0.06, emissive: 0.06 };
  const exhaustGlow = shielded
    ? { color: [0.35, 0.85, 1.0], metallic: 0.0, roughness: 0.4, emissive: 2.2 }
    : { color: [1.0, 0.62, 0.18], metallic: 0.0, roughness: 0.4, emissive: 1.9 };

  // Main swept-delta wing body (CCW in XY, +X forward, matching 1996 32x32 silhouette)
  const wingPoly = [
    [-8.2, 12.0],
    [-9.2, 0.0],
    [-8.2, -12.0],
    [-5.6, -12.0],
    [-2.5, -5.0],
    [4.8, -2.5],
    [14.0, -1.1],
    [14.6, 0.0],
    [14.0, 1.1],
    [4.8, 2.5],
    [-2.5, 5.0],
    [-5.6, 12.0],
  ];
  mb.addBeveledPlate(wingPoly, 0.85, 1.4, 1.75, hullMat, hullSideMat, [0.5, 0]);

  // Sculpted dorsal fuselage spine
  const spinePoly = [
    [-9.0, 2.8],
    [-9.0, -2.8],
    [4.0, -2.0],
    [14.2, -0.7],
    [14.2, 0.7],
    [4.0, 2.0],
  ];
  mb.addBeveledPlate(spinePoly, 1.5, 1.1, 3.1, spineMat, hullSideMat, [1.5, 0]);

  // Twin wingtip laser cannon pods (top + bottom in XY, cleanly tucked inside r=15.8 shield sphere)
  for (const sy of [-1, 1]) {
    mb.addCylinder([-9.0, sy * 11.8, 0.2], [-4.0, sy * 11.8, 0.2], 1.15, 1.05, 10, darkMetal);
    mb.addCylinder([-4.0, sy * 11.8, 0.2], [1.0, sy * 11.8, 0.2], 0.60, 0.42, 8, spineMat);
  }

  // Twin rear thruster nozzles + glowing engine interiors
  for (const sy of [-1, 1]) {
    mb.addCylinder([-10.8, sy * 2.1, 0.1], [-8.2, sy * 2.1, 0.1], 1.45, 1.75, 12, darkMetal);
    mb.addIcosphere([-10.6, sy * 2.1, 0.1], 1.05, 1, exhaustGlow);
  }

  // Glossy curved cockpit canopy dome
  mb.addIcosphere([-0.6, 0.0, 2.1], 1.0, 2, canopyMat, (d) => {
    const sx = d[0] * 4.4;
    const sy = d[1] * 2.0;
    const sz = d[2] * 1.65;
    return Math.hypot(sx, sy, sz);
  });

  // Recessed dark engine intakes along wing roots
  for (const sy of [-1, 1]) {
    mb.addBox(-4.2, sy * 4.2, 1.45, 4.4, 1.1, 0.85, darkMetal);
  }

  return mb.finalize();
}

export function buildShieldBubbleMesh() {
  const mb = new MeshBuilder();
  const shieldMat = { color: [0.28, 0.62, 1.0], metallic: 0.05, roughness: 0.08, emissive: 0.65 };
  mb.addIcosphere([0, 0, 0], 15.8, 3, shieldMat);
  return mb.finalize();
}

/* -------------------------------------------------------------------------- */
/* 2. Aliens (`alieset1..3`: WIMPY, HEFTY, MINER)                             */
/* -------------------------------------------------------------------------- */

export function buildAlienMesh(alienKind) {
  const mb = new MeshBuilder();

  if (alienKind === AlienKind.WIMPY) {
    // ALIESET1: Armored bronze-gold crescent beetle + glowing warm reactor dome
    const bronze = { color: [0.74, 0.61, 0.37], metallic: 0.82, roughness: 0.28, emissive: 0.0 };
    const darkBronze = { color: [0.38, 0.28, 0.14], metallic: 0.76, roughness: 0.42, emissive: 0.0 };
    const coreGlow = { color: [1.0, 0.95, 0.62], metallic: 0.1, roughness: 0.18, emissive: 1.5 };

    // Left/right crescent pincer wings
    for (const sy of [-1, 1]) {
      const wing = sy > 0
        ? [[-9.5, 2.2], [-6.5, 11.4], [1.5, 11.8], [10.4, 6.2], [7.2, 4.6], [0.5, 6.8], [-3.2, 2.2]]
        : [[-3.2, -2.2], [0.5, -6.8], [7.2, -4.6], [10.4, -6.2], [1.5, -11.8], [-6.5, -11.4], [-9.5, -2.2]];
      mb.addBeveledPlate(wing, 1.1, 1.3, 2.5, bronze, darkBronze);
    }
    // Central prow + rear spine
    mb.addBeveledPlate(
      [[-10.4, 3.0], [-10.4, -3.0], [5.5, -2.4], [13.8, -0.9], [13.8, 0.9], [5.5, 2.4]],
      1.6, 1.0, 3.2, bronze, darkBronze, [0, 0]
    );
    // Glowing dorsal reactor core
    mb.addIcosphere([0.6, 0, 2.0], 1.0, 2, coreGlow, (d) => Math.hypot(d[0] * 4.4, d[1] * 3.4, d[2] * 2.4));
    return mb.finalize();
  }

  if (alienKind === AlienKind.MINER) {
    // ALIESET3: Quad-fin X-pod with swept blade antennas & dual thruster nacelles
    const armor = { color: [0.68, 0.56, 0.36], metallic: 0.84, roughness: 0.30, emissive: 0.0 };
    const pod = { color: [0.45, 0.36, 0.25], metallic: 0.78, roughness: 0.38, emissive: 0.0 };
    const amber = { color: [1.0, 0.82, 0.38], metallic: 0.1, roughness: 0.2, emissive: 1.4 };

    // Twin cylindrical thruster nacelles
    for (const sy of [-1, 1]) {
      mb.addCylinder([-10.5, sy * 5.6, 0], [-0.4, sy * 5.6, 0], 2.2, 2.0, 12, pod);
      mb.addIcosphere([-10.4, sy * 5.6, 0], 1.3, 1, amber);
      // Swept-forward thin blade antennas
      const blade = sy > 0
        ? [[-6.5, 6.8], [3.5, 13.0], [4.4, 11.8], [-2.5, 6.2]]
        : [[-2.5, -6.2], [4.4, -11.8], [3.5, -13.0], [-6.5, -6.8]];
      mb.addBeveledPlate(blade, 0.65, 0.5, 1.3, armor, pod);
    }
    // Central minelayer nose hull
    mb.addBeveledPlate(
      [[-7.2, 3.2], [-7.2, -3.2], [5.2, -2.2], [13.5, -0.8], [13.5, 0.8], [5.2, 2.2]],
      1.6, 0.9, 3.0, armor, pod, [1.0, 0]
    );
    mb.addIcosphere([0.0, 0, 1.8], 1.0, 2, amber, (d) => Math.hypot(d[0] * 3.8, d[1] * 2.8, d[2] * 2.2));
    return mb.finalize();
  }

  // AlienKind.HEFTY (ALIESET2): Sharp beveled outer-horn bronze/copper trident + glowing coral/gold core
  const bronze = { color: [0.76, 0.62, 0.40], metallic: 0.85, roughness: 0.26, emissive: 0.0 };
  const copper = { color: [0.78, 0.44, 0.24], metallic: 0.82, roughness: 0.28, emissive: 0.0 };
  const darkTrim = { color: [0.34, 0.22, 0.12], metallic: 0.75, roughness: 0.44, emissive: 0.0 };
  const coreCoral = { color: [1.0, 0.62, 0.55], metallic: 0.05, roughness: 0.16, emissive: 1.7 };
  const coreGold = { color: [1.0, 0.95, 0.68], metallic: 0.05, roughness: 0.15, emissive: 2.0 };

  // Sharp-cornered outer trident horns (explicitly beveled polygon, zero soft rounding)
  for (const sy of [-1, 1]) {
    const horn = sy > 0
      ? [[-8.8, 3.8], [-7.6, 12.6], [2.4, 12.8], [10.0, 9.6], [9.2, 8.2], [-0.4, 8.0], [-2.6, 6.2], [-2.6, 3.8]]
      : [[-2.6, -3.8], [-2.6, -6.2], [-0.4, -8.0], [9.2, -8.2], [10.0, -9.6], [2.4, -12.8], [-7.6, -12.6], [-8.8, -3.8]];
    mb.addBeveledPlate(horn, 1.35, 1.1, 2.7, copper, darkTrim);
  }
  // Armored center fuselage + cannon prow
  mb.addBeveledPlate(
    [[-11.2, 3.4], [-11.2, -3.4], [0.8, -3.4], [13.8, -1.2], [13.8, 1.2], [0.8, 3.4]],
    1.9, 1.1, 3.4, bronze, darkTrim, [-0.5, 0]
  );
  // Glowing reactor cross + center jewel
  mb.addBox(-1.6, 0, 2.8, 6.8, 1.6, 1.2, coreCoral);
  mb.addBox(-1.6, 0, 2.8, 1.8, 6.2, 1.2, coreCoral);
  mb.addIcosphere([-1.6, 0, 3.1], 1.85, 2, coreGold);

  return mb.finalize();
}

/* -------------------------------------------------------------------------- */
/* 3. All 8 Procedural 3D Asteroid Themes (`rockset0..7`)                     */
/* -------------------------------------------------------------------------- */

export function buildRockMesh(rockSetIndex) {
  const rs = ((rockSetIndex % 8) + 8) % 8;
  const mb = new MeshBuilder();

  if (rs === 0) {
    // ROCKSET0: Chrome spiky naval mine (high-metallic polished orb + 14 faceted spikes)
    const chrome = { color: [0.82, 0.84, 0.88], metallic: 0.96, roughness: 0.14, emissive: 0.0 };
    const collar = { color: [0.30, 0.32, 0.36], metallic: 0.88, roughness: 0.34, emissive: 0.0 };
    mb.addIcosphere([0, 0, 0], 0.72, 3, chrome);

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const spikeCount = 14;
    for (let i = 0; i < spikeCount; i++) {
      const y = 1 - (i / (spikeCount - 1)) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * i;
      const dir = norm3([Math.cos(theta) * r, y, Math.sin(theta) * r]);
      const base = [dir[0] * 0.66, dir[1] * 0.66, dir[2] * 0.66];
      const mid = [dir[0] * 0.76, dir[1] * 0.76, dir[2] * 0.76];
      const tip = [dir[0] * 1.06, dir[1] * 1.06, dir[2] * 1.06];
      mb.addCylinder(base, mid, 0.19, 0.16, 10, collar, true, true);
      mb.addCone(mid, tip, 0.15, 10, chrome);
    }
    return mb.finalize();
  }

  if (rs === 1) {
    // ROCKSET1: Blue & white glossy marble swirl sphere (shaderMode = 1 evaluates 3D swirl)
    const marble = { color: [0.16, 0.42, 0.78], metallic: 0.06, roughness: 0.12, emissive: 0.0 };
    mb.addIcosphere([0, 0, 0], 0.98, 3, marble);
    return mb.finalize();
  }

  if (rs === 2) {
    // ROCKSET2: Lumpy mossy olive-green & earth-brown asteroid
    const moss = { color: [0.34, 0.48, 0.22], metallic: 0.04, roughness: 0.86, emissive: 0.0 };
    mb.addIcosphere([0, 0, 0], 0.94, 3, moss, (d) => {
      return 0.86 + 0.19 * fbm3D(d[0] * 2.1, d[1] * 2.1, d[2] * 2.1, 21, 3);
    });
    return mb.finalize();
  }

  if (rs === 3) {
    // ROCKSET3: Red/sage cratered asteroid (3D crater displacement + crater fragment shader)
    const rust = { color: [0.58, 0.34, 0.24], metallic: 0.08, roughness: 0.82, emissive: 0.0 };
    const craterDirs = [
      norm3([0.6, 0.5, 0.6]),
      norm3([-0.7, 0.3, 0.6]),
      norm3([0.2, -0.8, 0.5]),
      norm3([-0.4, -0.5, -0.75]),
      norm3([0.8, -0.2, -0.5]),
      norm3([-0.2, 0.85, -0.4]),
    ];
    mb.addIcosphere([0, 0, 0], 0.95, 3, rust, (d) => {
      let disp = 0.95 + 0.08 * fbm3D(d[0] * 2.4, d[1] * 2.4, d[2] * 2.4, 33, 3);
      for (const cd of craterDirs) {
        const dot = d[0] * cd[0] + d[1] * cd[1] + d[2] * cd[2];
        if (dot > 0.80) {
          const t = (dot - 0.80) / 0.20;
          // Raised rim around t ~ 0.25, carved bowl inside t > 0.4
          disp += t < 0.3 ? 0.06 * Math.sin((t / 0.3) * Math.PI) : -0.14 * (t - 0.3);
        }
      }
      return disp;
    });
    return mb.finalize();
  }

  if (rs === 4) {
    // ROCKSET4: Grey multi-lobe rocky metaball boulder
    const granite = { color: [0.52, 0.52, 0.53], metallic: 0.06, roughness: 0.84, emissive: 0.0 };
    mb.addIcosphere([0, 0, 0], 0.86, 3, granite, (d) => {
      const lobe = Math.abs(fbm3D(d[0] * 1.9, d[1] * 1.9, d[2] * 1.9, 44, 3));
      return 0.82 + 0.28 * lobe;
    }, false);
    return mb.finalize();
  }

  if (rs === 5) {
    // ROCKSET5: Metallic charcoal ore cluster with shiny gold mineral veins (shaderMode = 5)
    const ore = { color: [0.46, 0.48, 0.50], metallic: 0.72, roughness: 0.34, emissive: 0.0 };
    mb.addIcosphere([0, 0, 0], 0.90, 3, ore, (d) => {
      return 0.84 + 0.22 * Math.abs(fbm3D(d[0] * 2.2, d[1] * 2.2, d[2] * 2.2, 55, 3));
    }, false);
    return mb.finalize();
  }

  if (rs === 6) {
    // ROCKSET6: Pink coral/bone spiky multi-horn cluster
    const coral = { color: [0.88, 0.50, 0.46], metallic: 0.05, roughness: 0.46, emissive: 0.0 };
    const tipCol = { color: [0.96, 0.72, 0.66], metallic: 0.04, roughness: 0.36, emissive: 0.0 };
    mb.addIcosphere([0, 0, 0], 0.66, 2, coral, (d) => {
      return 0.92 + 0.15 * fbm3D(d[0] * 2.0, d[1] * 2.0, d[2] * 2.0, 66, 2);
    });
    const dirs = [
      [1, 0.2, 0.2], [-1, 0.3, -0.2], [0.2, 1, -0.1], [-0.2, -1, 0.3],
      [0.3, -0.2, 1], [-0.4, 0.1, -1], [0.7, 0.7, 0.3], [-0.7, -0.7, 0.2],
      [0.6, -0.7, -0.4], [-0.6, 0.7, 0.4], [0.2, 0.5, -0.85], [-0.3, -0.4, 0.85],
    ].map(norm3);
    for (let i = 0; i < dirs.length; i++) {
      const dir = dirs[i];
      const len = 0.92 + (i % 3) * 0.06;
      mb.addCylinder(
        [dir[0] * 0.42, dir[1] * 0.42, dir[2] * 0.42],
        [dir[0] * (len - 0.10), dir[1] * (len - 0.10), dir[2] * (len - 0.10)],
        0.24, 0.11, 10, coral, true, false
      );
      mb.addIcosphere([dir[0] * (len - 0.08), dir[1] * (len - 0.08), dir[2] * (len - 0.08)], 0.11, 1, tipCol);
    }
    return mb.finalize();
  }

  // ROCKSET7: Dark volcanic obsidian outer shell (shaderMode = 7 punches 3D Voronoi pores)
  // around a glowing inner molten magma sphere!
  const magma = { color: [1.0, 0.48, 0.08], metallic: 0.0, roughness: 0.3, emissive: 2.6 };
  const crust = { color: [0.16, 0.10, 0.08], metallic: 0.18, roughness: 0.74, emissive: 0.0 };
  mb.addIcosphere([0, 0, 0], 0.78, 2, magma);
  mb.addIcosphere([0, 0, 0], 0.96, 3, crust);
  return mb.finalize();
}

/* -------------------------------------------------------------------------- */
/* 4. Bonus Crystals, Bullets, Fireballs                                      */
/* -------------------------------------------------------------------------- */

const BONUS_COLORS = {
  [BonusKind.ENGINE]: [0.95, 0.14, 0.10],
  [BonusKind.WEAPON]: [0.14, 0.92, 0.22],
  [BonusKind.SHIELD]: [0.18, 0.48, 1.0],
};

export function buildBonusMesh(bonusKind) {
  const mb = new MeshBuilder();
  const base = BONUS_COLORS[bonusKind] || BONUS_COLORS[BonusKind.ENGINE];
  const facet = { color: base, metallic: 0.18, roughness: 0.10, emissive: 0.42 };
  const edge = { color: [Math.min(1, base[0] + 0.35), Math.min(1, base[1] + 0.35), Math.min(1, base[2] + 0.35)], metallic: 0.35, roughness: 0.08, emissive: 0.65 };

  // Precision-cut 8-sided diamond crystal (crown + girdle + pavilion)
  const segs = 8;
  const rGirdle = 10.6;
  const rTable = 5.4;
  const zGirdle = 2.6;
  const zTable = 6.8;
  const zTip = -9.5;

  const girdleTop = [];
  const girdleBot = [];
  const tableRing = [];
  for (let i = 0; i <= segs; i++) {
    const a = (i * Math.PI * 2) / segs;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    girdleTop.push([ca * rGirdle, sa * rGirdle, zGirdle]);
    girdleBot.push([ca * rGirdle, sa * rGirdle, -zGirdle * 0.4]);
    tableRing.push([ca * rTable, sa * rTable, zTable]);
  }
  const topCenter = [0, 0, zTable + 1.4];
  const botTip = [0, 0, zTip];

  for (let i = 0; i < segs; i++) {
    mb.addQuad(girdleBot[i], girdleBot[i + 1], girdleTop[i + 1], girdleTop[i], edge);
    mb.addQuad(girdleTop[i], girdleTop[i + 1], tableRing[i + 1], tableRing[i], facet);
    mb.addTriangle(tableRing[i], tableRing[i + 1], topCenter, edge);
    mb.addTriangle(girdleBot[i + 1], girdleBot[i], botTip, facet);
  }
  return mb.finalize();
}

export function buildBulletMesh(kind) {
  const mb = new MeshBuilder();
  if (kind === 'player') {
    const steel = { color: [0.85, 0.88, 0.94], metallic: 0.94, roughness: 0.14, emissive: 0.35 };
    mb.addIcosphere([0, 0, 0], 3.1, 2, steel);
    return mb.finalize();
  }
  if (kind === 'alienPlasma') {
    const plasma = { color: [1.0, 0.56, 0.14], metallic: 0.0, roughness: 0.25, emissive: 2.3 };
    mb.addIcosphere([0, 0, 0], 3.2, 2, plasma);
    return mb.finalize();
  }
  if (kind === 'alienMine') {
    // 6-prong metallic star mine around glowing amber core
    const metal = { color: [0.86, 0.88, 0.92], metallic: 0.95, roughness: 0.16, emissive: 0.0 };
    const core = { color: [1.0, 0.78, 0.20], metallic: 0.0, roughness: 0.25, emissive: 2.0 };
    mb.addIcosphere([0, 0, 0], 1.85, 1, core);
    const axes = [
      [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ];
    for (const d of axes) {
      mb.addCone([d[0] * 1.4, d[1] * 1.4, d[2] * 1.4], [d[0] * 4.2, d[1] * 4.2, d[2] * 4.2], 0.85, 6, metal);
    }
    return mb.finalize();
  }
  // 'firebolt' (#7..#8)
  const ember = { color: [1.0, 0.38, 0.08], metallic: 0.0, roughness: 0.25, emissive: 2.5 };
  mb.addIcosphere([0, 0, 0], 3.5, 2, ember);
  return mb.finalize();
}

export function buildFireballMesh() {
  const mb = new MeshBuilder();
  const flame = { color: [1.0, 0.52, 0.12], metallic: 0.0, roughness: 0.4, emissive: 2.4 };
  mb.addIcosphere([0, 0, 0], 11.8, 3, flame);
  return mb.finalize();
}
