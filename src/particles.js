// Bounded Structure-of-Arrays (SoA) circular ring-buffer pool for visual-only particles
// (fireballs, shrapnel, and thrust exhaust).
//
// Keeps heap usage O(capacity) across Wave 500,000+ bursts (~1.3M+ spawned shrapnel)
// while preserving exact FIFO painter's order, IEEE-754 float64 motion parity, and an
// Array-compatible surface (.length, .push, iteration) for existing tests and saves.

import { VIRTUAL_WIDTH, VIRTUAL_HEIGHT } from './constants.js';

export const DEFAULT_PARTICLE_CAPS = Object.freeze({
  fireball: 512,
  shrapnel: 4096,
  thrust: 512,
});

export class VisualParticlePool {
  constructor(kind, capacity = 2048, hooks = null) {
    this.kind = kind;
    this.capacity = Math.max(1, capacity | 0);
    this.head = 0;
    this.count = 0;
    this._onClear = hooks?.onClear || null;
    this._onPush = hooks?.onPush || null;

    const cap = this.capacity;
    this.x = new Float64Array(cap);
    this.y = new Float64Array(cap);
    this.vx = new Float64Array(cap);
    this.vy = new Float64Array(cap);
    this.ix = new Int32Array(cap);
    this.iy = new Int32Array(cap);
    this.width = new Uint16Array(cap);
    this.height = new Uint16Array(cap);
    this.frame = new Uint8Array(cap);
    this.life = new Int16Array(cap);
    this.hasFriction = new Uint8Array(cap);

    this._scratch = {
      kind,
      x: 0,
      y: 0,
      ix: 0,
      iy: 0,
      vx: 0,
      vy: 0,
      width: 0,
      height: 0,
      hasFriction: false,
      frame: 1,
      life: 1,
      dead: false,
    };
  }

  get length() {
    return this.count;
  }

  set length(v) {
    const n = v | 0;
    if (n <= 0) {
      this.clear();
    } else if (n < this.count) {
      this.count = n;
    }
  }

  clear() {
    this.head = 0;
    this.count = 0;
    if (this._onClear) this._onClear();
  }

  add(x, y, vx, vy, width, height, frame = 1, life = 1, hasFriction = false, ixOverride = null, iyOverride = null) {
    const cap = this.capacity;
    let slot;
    if (this.count < cap) {
      slot = (this.head + this.count) % cap;
      this.count++;
    } else {
      slot = this.head;
      this.head = (this.head + 1) % cap;
    }

    this.x[slot] = x;
    this.y[slot] = y;
    this.vx[slot] = vx;
    this.vy[slot] = vy;
    this.ix[slot] = ixOverride !== null ? ixOverride : Math.round(x);
    this.iy[slot] = iyOverride !== null ? iyOverride : Math.round(y);
    this.width[slot] = width;
    this.height[slot] = height;
    this.frame[slot] = frame;
    this.life[slot] = life;
    this.hasFriction[slot] = hasFriction ? 1 : 0;
    return this.count;
  }

  push(obj) {
    if (!obj || obj.dead) return this.count;
    const res = this.add(
      obj.x,
      obj.y,
      obj.vx,
      obj.vy,
      obj.width || 0,
      obj.height || 0,
      obj.frame || 1,
      obj.life ?? 1,
      Boolean(obj.hasFriction),
      Number.isFinite(obj.ix) ? obj.ix : null,
      Number.isFinite(obj.iy) ? obj.iy : null,
    );
    if (this._onPush) this._onPush(obj);
    return res;
  }

  // Step all active particles and compact live slots into [0..w-1] in exact FIFO order.
  step(maxFrame, stepMotionFn) {
    const count = this.count;
    if (count === 0) return 0;

    const cap = this.capacity;
    const head = this.head;
    const xArr = this.x;
    const yArr = this.y;
    const vxArr = this.vx;
    const vyArr = this.vy;
    const ixArr = this.ix;
    const iyArr = this.iy;
    const wArr = this.width;
    const hArr = this.height;
    const frameArr = this.frame;
    const lifeArr = this.life;
    const fricArr = this.hasFriction;

    // Fast path when head === 0 (always true after any step(), unless wrapped since last step).
    // When wrapped (head > 0), copy active ring slice cleanly via temporary shift-free read index
    // only when compacting? Wait: writing w < k is safe ONLY if head === 0!
    // If head > 0, linearize [head..cap-1, 0..tail-1] safely before in-place compaction?
    // Even simpler: normalize head -> 0 with a single TypedArray copyWithin/rot only if head !== 0!
    if (head !== 0) {
      this._linearize();
    }

    let w = 0;
    for (let i = 0; i < count; i++) {
      let x = xArr[i];
      let y = yArr[i];
      let vx = vxArr[i];
      let vy = vyArr[i];
      const h = hArr[i];
      let ix;
      let iy;

      if (
        Number.isFinite(vx) &&
        Number.isFinite(vy) &&
        Number.isFinite(x) &&
        Number.isFinite(y) &&
        !fricArr[i]
      ) {
        x += vx;
        y -= vy;
        ix = Math.round(x);
        if (ix < 0 || ix >= VIRTUAL_WIDTH) {
          x -= Math.floor(ix / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
          ix = Math.round(x);
          if (ix < 0) {
            x += VIRTUAL_WIDTH;
            ix = Math.round(x);
          } else if (ix >= VIRTUAL_WIDTH) {
            x -= VIRTUAL_WIDTH;
            ix = Math.round(x);
          }
        }
        iy = Math.round(y);
        const top = iy - h;
        if (top < 0 || top >= VIRTUAL_HEIGHT) {
          y -= Math.floor(top / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT;
          iy = Math.round(y);
          const wrappedTop = iy - h;
          if (wrappedTop < 0) {
            y += VIRTUAL_HEIGHT;
            iy = Math.round(y);
          } else if (wrappedTop >= VIRTUAL_HEIGHT) {
            y -= VIRTUAL_HEIGHT;
            iy = Math.round(y);
          }
        }
      } else {
        const s = this._scratch;
        s.x = x;
        s.y = y;
        s.vx = vx;
        s.vy = vy;
        s.width = wArr[i];
        s.height = h;
        s.hasFriction = Boolean(fricArr[i]);
        stepMotionFn(s);
        x = s.x;
        y = s.y;
        vx = s.vx;
        vy = s.vy;
        ix = s.ix;
        iy = s.iy;
      }

      const life = lifeArr[i] - 1;
      if (life <= 0) continue;

      let frame = frameArr[i];
      if (frame < maxFrame) frame++;

      if (w !== i) {
        xArr[w] = x;
        yArr[w] = y;
        vxArr[w] = vx;
        vyArr[w] = vy;
        ixArr[w] = ix;
        iyArr[w] = iy;
        wArr[w] = wArr[i];
        hArr[w] = h;
        fricArr[w] = fricArr[i];
      } else {
        xArr[w] = x;
        yArr[w] = y;
        ixArr[w] = ix;
        iyArr[w] = iy;
      }
      frameArr[w] = frame;
      lifeArr[w] = life;
      w++;
    }

    this.head = 0;
    this.count = w;
    return w;
  }

  _linearize() {
    const cap = this.capacity;
    const head = this.head;
    const count = this.count;
    if (head === 0 || count === 0) {
      this.head = 0;
      return;
    }
    const tailLen = Math.min(count, cap - head);
    const wrapLen = count - tailLen;

    if (wrapLen === 0) {
      this.x.copyWithin(0, head, head + tailLen);
      this.y.copyWithin(0, head, head + tailLen);
      this.vx.copyWithin(0, head, head + tailLen);
      this.vy.copyWithin(0, head, head + tailLen);
      this.ix.copyWithin(0, head, head + tailLen);
      this.iy.copyWithin(0, head, head + tailLen);
      this.width.copyWithin(0, head, head + tailLen);
      this.height.copyWithin(0, head, head + tailLen);
      this.frame.copyWithin(0, head, head + tailLen);
      this.life.copyWithin(0, head, head + tailLen);
      this.hasFriction.copyWithin(0, head, head + tailLen);
      this.head = 0;
      return;
    }

    if (!this._rotF64 || this._rotF64.length < wrapLen) {
      this._rotF64 = new Float64Array(cap);
      this._rotI32 = new Int32Array(cap);
      this._rotU16 = new Uint16Array(cap);
      this._rotI16 = new Int16Array(cap);
      this._rotU8 = new Uint8Array(cap);
    }

    const rot = (arr, tmp) => {
      tmp.set(arr.subarray(0, wrapLen));
      arr.copyWithin(0, head, cap);
      arr.set(tmp.subarray(0, wrapLen), tailLen);
    };

    rot(this.x, this._rotF64);
    rot(this.y, this._rotF64);
    rot(this.vx, this._rotF64);
    rot(this.vy, this._rotF64);
    rot(this.ix, this._rotI32);
    rot(this.iy, this._rotI32);
    rot(this.width, this._rotU16);
    rot(this.height, this._rotU16);
    rot(this.frame, this._rotU8);
    rot(this.life, this._rotI16);
    rot(this.hasFriction, this._rotU8);
    this.head = 0;
  }

  drawToFramebuffer(fb, sprites, size, layerTag, seenCleared) {
    const count = this.count;
    if (count === 0) return seenCleared;

    const cap = this.capacity;
    const head = this.head;
    const ixArr = this.ix;
    const iyArr = this.iy;
    const frameArr = this.frame;

    // Fast path for solid 2x2 particles (shrapnel & thrust): direct 4-byte writes,
    // 100% bit-exact to fb.drawSprite(sprites[f], ix, iy) with zero occlusion-mask overhead.
    if (size === 2) {
      const dst = fb.indices;
      const fbW = fb.width;
      const fbH = fb.height;
      for (let k = 0; k < count; k++) {
        const idx = head + k < cap ? head + k : head + k - cap;
        const ix = ixArr[idx];
        const iy = iyArr[idx];
        const sp = sprites[frameArr[idx]];
        if (!sp) continue;
        if (sp.width === 2 && sp.height === 2 && sp.pixels[0] && sp.pixels[1] && sp.pixels[2] && sp.pixels[3] &&
            sp.pixels[0] === sp.pixels[1] && sp.pixels[0] === sp.pixels[2] && sp.pixels[0] === sp.pixels[3]) {
          const top = iy - 1;
          if (ix >= 0 && ix + 1 < fbW && top >= 0 && iy < fbH) {
            const col = sp.pixels[0];
            const row0 = top * fbW + ix;
            const row1 = iy * fbW + ix;
            dst[row0] = col;
            dst[row0 + 1] = col;
            dst[row1] = col;
            dst[row1 + 1] = col;
          } else {
            fb.drawSprite(sp, ix, iy);
          }
        } else {
          fb.drawSprite(sp, ix, iy);
        }
      }
      return seenCleared;
    }

    if (count > 512) {
      if (!seenCleared) {
        fb.beginOccludedBatch();
        seenCleared = true;
      } else {
        fb.resetOcclusion();
      }
      const layerBits = layerTag << 28;
      for (let k = count - 1; k >= 0 && fb._uncovered > 0; k--) {
        const idx = head + k < cap ? head + k : head + k - cap;
        const ix = ixArr[idx];
        const iy = iyArr[idx];
        if (ix >= VIRTUAL_WIDTH || iy < 0 || ix + size <= 0 || iy - size + 1 >= VIRTUAL_HEIGHT) {
          continue;
        }
        const f = frameArr[idx];
        const key = (ix >= -64 && ix < 960 && iy >= -64 && iy < 960)
          ? ((layerBits | (f << 20) | ((ix + 64) << 10) | (iy + 64)) >>> 0)
          : 0;
        fb.drawSpriteFrontToBack(sprites[f], ix, iy, key);
      }
    } else {
      for (let k = 0; k < count; k++) {
        const idx = head + k < cap ? head + k : head + k - cap;
        fb.drawSprite(sprites[frameArr[idx]], ixArr[idx], iyArr[idx]);
      }
    }
    return seenCleared;
  }

  _snapshotAt(slot) {
    return {
      kind: this.kind,
      x: this.x[slot],
      y: this.y[slot],
      ix: this.ix[slot],
      iy: this.iy[slot],
      vx: this.vx[slot],
      vy: this.vy[slot],
      width: this.width[slot],
      height: this.height[slot],
      hasFriction: Boolean(this.hasFriction[slot]),
      frame: this.frame[slot],
      life: this.life[slot],
      dead: false,
    };
  }

  *[Symbol.iterator]() {
    const cap = this.capacity;
    const head = this.head;
    const count = this.count;
    for (let k = 0; k < count; k++) {
      const idx = head + k < cap ? head + k : head + k - cap;
      yield this._snapshotAt(idx);
    }
  }

  map(fn) {
    const out = new Array(this.count);
    let i = 0;
    for (const item of this) {
      out[i] = fn(item, i, this);
      i++;
    }
    return out;
  }
}
