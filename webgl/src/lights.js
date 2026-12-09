/*
 * Mirrors engine.cpp:206-217, 244-248 dynamic OpenGL light pool (GL_LIGHT1..GL_LIGHT7).
 * GL_LIGHT0 is reserved as the global directional light (-100, 100, 0, 0).
 */

export const MAX_DYNAMIC_LIGHTS = 7; // GL_MAX_LIGHTS (8) - 1

function createLightState(id) {
  return {
    id,
    enabled: false,
    position: new Float32Array([0, 0, 1, 0]),
    ambient: new Float32Array([0, 0, 0, 1]),
    diffuse: new Float32Array([0, 0, 0, 1]),
    specular: new Float32Array([0, 0, 0, 1]),
    constAtt: 1,
    linearAtt: 0,
    quadAtt: 0,
  };
}

export class LightPool {
  constructor(count = MAX_DYNAMIC_LIGHTS) {
    this.count = count;
    // 1-indexed (1..count) so 0 means "no light", matching `explosion_light = 0` in C++.
    this.lights = [null];
    for (let i = 1; i <= count; i++) {
      this.lights.push(createLightState(i));
    }
    this.freeLights = [];
    this.reset();
  }

  reset() {
    this.freeLights.length = 0;
    for (let i = 1; i <= this.count; i++) {
      const l = this.lights[i];
      l.enabled = false;
      l.constAtt = 1;
      l.linearAtt = 0;
      l.quadAtt = 0;
      this.freeLights.push(i);
    }
  }

  get freeCount() {
    return this.freeLights.length;
  }

  // Mirrors free_gl_lights.back(); free_gl_lights.pop_back();
  alloc() {
    if (this.freeLights.length === 0) return 0;
    return this.freeLights.pop();
  }

  // Mirrors free_gl_lights.push_front(light); glDisable(light);
  release(id) {
    if (!id || id < 1 || id > this.count) return;
    this.lights[id].enabled = false;
    this.freeLights.unshift(id);
  }

  enable(id) {
    if (id >= 1 && id <= this.count) this.lights[id].enabled = true;
  }

  disable(id) {
    if (id >= 1 && id <= this.count) this.lights[id].enabled = false;
  }

  setPosition(id, x, y, z, w) {
    if (id < 1 || id > this.count) return;
    const p = this.lights[id].position;
    p[0] = x; p[1] = y; p[2] = z; p[3] = w;
  }

  setAmbient(id, r, g, b, a) {
    if (id < 1 || id > this.count) return;
    const c = this.lights[id].ambient;
    c[0] = r; c[1] = g; c[2] = b; c[3] = a;
  }

  setDiffuse(id, r, g, b, a) {
    if (id < 1 || id > this.count) return;
    const c = this.lights[id].diffuse;
    c[0] = r; c[1] = g; c[2] = b; c[3] = a;
  }

  setSpecular(id, r, g, b, a) {
    if (id < 1 || id > this.count) return;
    const c = this.lights[id].specular;
    c[0] = r; c[1] = g; c[2] = b; c[3] = a;
  }

  setAttenuation(id, constAtt, linearAtt, quadAtt) {
    if (id < 1 || id > this.count) return;
    const l = this.lights[id];
    l.constAtt = constAtt;
    l.linearAtt = linearAtt;
    l.quadAtt = quadAtt;
  }

  setQuadAttenuation(id, quadAtt) {
    if (id >= 1 && id <= this.count) this.lights[id].quadAtt = quadAtt;
  }
}
