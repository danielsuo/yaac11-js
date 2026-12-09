/*
 * YAAC (Yet Another Asteroids Clone) 0.1.1 — JavaScript port
 * Original work Copyright (C) 2001 Jere Knaappila
 * Licensed under the GNU General Public License v2 or later (see LICENSE).
 *
 * Mirrors game.h constants and PLIB sg (sgMat4/sgVec3) row-vector math,
 * which shares the exact Float32Array(16) memory layout of OpenGL column-major
 * matrices (row 3 at indices 12..15 holds translation x, y, z, 1).
 */

export const PI = Math.fround(3.14159265);
export const RAD2DEG = Math.fround(180 / PI);
export const DEG2RAD = PI / 180;

export function createMat4() {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

export function sgMakeIdentMat4(dst) {
  dst.fill(0);
  dst[0] = 1;
  dst[5] = 1;
  dst[10] = 1;
  dst[15] = 1;
  return dst;
}

export function sgMakeTransMat4(dst, x, y, z) {
  dst.fill(0);
  dst[0] = 1;
  dst[5] = 1;
  dst[10] = 1;
  dst[12] = x;
  dst[13] = y;
  dst[14] = z;
  dst[15] = 1;
  return dst;
}

export function sgMakeTransMat4FromPos(dst, srcMat) {
  return sgMakeTransMat4(dst, srcMat[12], srcMat[13], srcMat[14]);
}

// PLIB sgMakeRotMat4(dst, angleDeg, axis): normalizes axis, builds right-handed rotation.
export function sgMakeRotMat4(dst, angleDeg, ax, ay, az) {
  const len = Math.hypot(ax, ay, az);
  let nx = 0;
  let ny = 0;
  let nz = 0;
  if (len > 1e-6) {
    const inv = 1 / len;
    nx = ax * inv;
    ny = ay * inv;
    nz = az * inv;
  } else {
    // Matches PLIB sgNormalizeVec3 zero-vector fallback (0, 0, 1) to stay orthonormal.
    nz = 1;
  }

  const rad = angleDeg * DEG2RAD;
  const s = Math.sin(rad);
  const c = Math.cos(rad);
  const t = 1 - c;

  dst[0] = t * nx * nx + c;
  dst[1] = t * nx * ny + s * nz;
  dst[2] = t * nx * nz - s * ny;
  dst[3] = 0;

  dst[4] = t * ny * nx - s * nz;
  dst[5] = t * ny * ny + c;
  dst[6] = t * ny * nz + s * nx;
  dst[7] = 0;

  dst[8] = t * nz * nx + s * ny;
  dst[9] = t * nz * ny - s * nx;
  dst[10] = t * nz * nz + c;
  dst[11] = 0;

  dst[12] = 0;
  dst[13] = 0;
  dst[14] = 0;
  dst[15] = 1;
  return dst;
}

// PLIB sgPreMultMat4(dst, src): row-vector dst = src * dst
// (equivalently OpenGL column-major dst = dst * src, preserving dst translation when src is pure rotation).
export function sgPreMultMat4(dst, src) {
  const d0 = dst[0], d1 = dst[1], d2 = dst[2], d3 = dst[3];
  const d4 = dst[4], d5 = dst[5], d6 = dst[6], d7 = dst[7];
  const d8 = dst[8], d9 = dst[9], d10 = dst[10], d11 = dst[11];
  const d12 = dst[12], d13 = dst[13], d14 = dst[14], d15 = dst[15];

  for (let i = 0; i < 16; i += 4) {
    const s0 = src[i], s1 = src[i + 1], s2 = src[i + 2], s3 = src[i + 3];
    dst[i] = s0 * d0 + s1 * d4 + s2 * d8 + s3 * d12;
    dst[i + 1] = s0 * d1 + s1 * d5 + s2 * d9 + s3 * d13;
    dst[i + 2] = s0 * d2 + s1 * d6 + s2 * d10 + s3 * d14;
    dst[i + 3] = s0 * d3 + s1 * d7 + s2 * d11 + s3 * d15;
  }
  return dst;
}

// out = a * b in OpenGL column-major convention (same memory ops as row-vector b * a).
export function mulMat4ColMajor(out, a, b) {
  const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
  const a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
  const a8 = a[8], a9 = a[9], a10 = a[10], a11 = a[11];
  const a12 = a[12], a13 = a[13], a14 = a[14], a15 = a[15];

  for (let i = 0; i < 16; i += 4) {
    const b0 = b[i], b1 = b[i + 1], b2 = b[i + 2], b3 = b[i + 3];
    out[i] = a0 * b0 + a4 * b1 + a8 * b2 + a12 * b3;
    out[i + 1] = a1 * b0 + a5 * b1 + a9 * b2 + a13 * b3;
    out[i + 2] = a2 * b0 + a6 * b1 + a10 * b2 + a14 * b3;
    out[i + 3] = a3 * b0 + a7 * b1 + a11 * b2 + a15 * b3;
  }
  return out;
}

// PLIB sgXformPnt3(dst, pt, mat): row-vector [x, y, z, 1] * mat.
export function sgXformPnt3(dst, dstOffset, px, py, pz, mat) {
  dst[dstOffset] = px * mat[0] + py * mat[4] + pz * mat[8] + mat[12];
  dst[dstOffset + 1] = px * mat[1] + py * mat[5] + pz * mat[9] + mat[13];
  dst[dstOffset + 2] = px * mat[2] + py * mat[6] + pz * mat[10] + mat[14];
  return dst;
}

// memcpy(dst, src, sizeof(float) * 4 * 3): copies rows 0..2 while preserving row 3.
export function sgCopyRot3x4(dst, src) {
  for (let i = 0; i < 12; i++) dst[i] = src[i];
}

// memcpy(dst[3], src[3], sizeof(float) * 3)
export function sgCopyPos3(dst, src) {
  dst[12] = src[12];
  dst[13] = src[13];
  dst[14] = src[14];
}

// Exact heading extraction used in aiplayer.cpp, aienemy.cpp, ailasergun.cpp,
// aivulcan.cpp, airocket.cpp, and airocketlauncher.cpp:
// -atan2(pos[1][0]+pos[1][1]+pos[1][2], pos[0][0]+pos[0][1]+pos[0][2])*rad2deg + 45 + 180
export function shipZRotDeg(pos) {
  const y = pos[4] + pos[5] + pos[6];
  const x = pos[0] + pos[1] + pos[2];
  return -Math.atan2(y, x) * RAD2DEG + 45 + 180;
}

export function gluPerspective(out, fovyDeg, aspect, near, far) {
  const f = 1 / Math.tan((fovyDeg * Math.PI) / 360);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

export function glOrtho(out, left, right, bottom, top, near, far) {
  out.fill(0);
  out[0] = 2 / (right - left);
  out[5] = 2 / (top - bottom);
  out[10] = -2 / (far - near);
  out[12] = -(right + left) / (right - left);
  out[13] = -(top + bottom) / (top - bottom);
  out[14] = -(far + near) / (far - near);
  out[15] = 1;
  return out;
}

// Inverse-transpose of upper-left 3x3 for OpenGL fixed-function normal transformation.
export function normalMat3FromMat4(out, m) {
  const a00 = m[0], a01 = m[1], a02 = m[2];
  const a10 = m[4], a11 = m[5], a12 = m[6];
  const a20 = m[8], a21 = m[9], a22 = m[10];

  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;
  const det = a00 * b01 + a01 * b11 + a02 * b21;

  if (Math.abs(det) < 1e-12) {
    out[0] = 1; out[1] = 0; out[2] = 0;
    out[3] = 0; out[4] = 1; out[5] = 0;
    out[6] = 0; out[7] = 0; out[8] = 1;
    return out;
  }
  const inv = 1 / det;
  out[0] = b01 * inv;
  out[1] = b11 * inv;
  out[2] = b21 * inv;
  out[3] = (-a22 * a01 + a02 * a21) * inv;
  out[4] = (a22 * a00 - a02 * a20) * inv;
  out[5] = (-a21 * a00 + a01 * a20) * inv;
  out[6] = (a12 * a01 - a02 * a11) * inv;
  out[7] = (-a12 * a00 + a02 * a10) * inv;
  out[8] = (a11 * a00 - a01 * a10) * inv;
  return out;
}

// Default RNG uses Math.random; tests may pass a seeded function returning [0, 1).
export function createRng(randomFn = Math.random) {
  return {
    // Python random.random() -> [0, 1)
    random() {
      return randomFn();
    },
    // C rand() % mod -> integer in [0, mod - 1]
    randMod(mod) {
      return Math.floor(randomFn() * mod) % mod;
    },
  };
}

// Mulberry32 deterministic PRNG for reproducible tests/evaluation only.
export function createSeededRandom(seed) {
  let s = seed >>> 0;
  return function next() {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
