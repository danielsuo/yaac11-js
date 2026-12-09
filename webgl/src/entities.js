/*
 * 1:1 port of all YAAC 0.1.1 entity & weapon AI classes:
 * - world.h / world.cpp: object, object_ai
 * - aismoke.{h,cpp}: AiSmoke
 * - aisillytext.{h,cpp}: AiSillyText
 * - aiexplosion.{h,cpp}: AiExplosion
 * - ailaser.{h,cpp}: AiLaser
 * - ailasergun.{h,cpp}: AiLaserGun
 * - aivulcan.{h,cpp}: AiVulcan
 * - aivulcangun.{h,cpp}: AiVulcanGun
 * - airocket.{h,cpp}: AiRocket
 * - airocketlauncher.{h,cpp}: AiRocketLauncher
 * - airock.{h,cpp}: AiRock
 * - aibonus.{h,cpp}: AiBonus
 * - aienemy.{h,cpp}: AiEnemy
 * - aiplayer.{h,cpp}: AiPlayer
 */

import {
  RAD2DEG,
  createMat4,
  sgCopyPos3,
  sgCopyRot3x4,
  sgMakeRotMat4,
  sgMakeTransMat4,
  sgMakeTransMat4FromPos,
  sgPreMultMat4,
  sgXformPnt3,
  shipZRotDeg,
} from './math.js';
import { PRIM_MODE } from './assets.js';

// object_ai::reason (world.h:38)
export const REASON = {
  SHOT: 0,
  FIRE: 1,
  FIRST_COLLISION: 2,
  SECOND_COLLISION: 3,
  BONUS: 4,
};

// Shared movement/weapon constants (aiplayer.cpp:42-48, aienemy.cpp:34-40)
const SHIP_ACC = 0.00025;
const LASER_VEL = 0.05;
const MAX_VEL = 0.025;
const MAX_ROT_VEL = 2.5;
const MAX_ROT_VEL_CLOSE = 0.5;
const ROT_ACC = 0.15;
const LASER_RECOIL = 0.001;

// Weapon mount & exhaust offsets (aiplayer.cpp:49-53)
const GUN_POS = [
  [0.45 * 0.2, -0.2 * 0.2, -0.26 * 0.2],
  [-0.45 * 0.2, -0.2 * 0.2, -0.26 * 0.2],
  [0.0 * 0.2, -0.2 * 0.2, -0.26 * 0.2],
];
const EXHAUST_POS = [0.0, -0.75 * 0.2, 0.0];

// Vulcan & rocket constants (aivulcan.cpp:36, aivulcan.h:36, airocket.cpp:37, airocketlauncher.cpp:33-34)
const VULCAN_VEL = 0.1;
const MAX_VULCAN_AMMO = 100;
const ROCKET_ACC = 1.03;
const ROCKET_RECOIL = 0.001;
const ROCKET_VEL = 0.0125;

// Exact 26-vertex sphere UVs & index strips (airock.cpp:39-69, 154-157; aiexplosion.cpp:32-62, 151-154)
// Note index 9 UV is (0.0, 0.25) in both original files.
export const SPHERE_TEXCOORDS = new Float32Array([
  0.5, 0.0,
  0.0, 0.25, 0.142, 0.25, 0.285, 0.25, 0.428, 0.25,
  0.571, 0.25, 0.714, 0.25, 0.857, 0.25, 1.0, 0.25,
  0.0, 0.25, 0.142, 0.5, 0.285, 0.5, 0.428, 0.5,
  0.571, 0.5, 0.714, 0.5, 0.857, 0.5, 1.0, 0.5,
  0.0, 0.75, 0.142, 0.75, 0.285, 0.75, 0.428, 0.75,
  0.571, 0.75, 0.714, 0.75, 0.857, 0.75, 1.0, 0.75,
  0.5, 1.0,
]);

// airock.cpp:70-101 (vertices 1, 9, 17 have y = 0.5)
export const ROCK_UNIT_SPHERE = new Float32Array([
  0.0, 0.0, 1.0,
  -0.5, 0.5, 0.7, -0.7, 0.0, 0.7, -0.5, -0.5, 0.7, 0.0, -0.7, 0.7,
  0.5, -0.5, 0.7, 0.7, 0.0, 0.7, 0.5, 0.5, 0.7, 0.0, 0.7, 0.7,
  -0.7, 0.5, 0.0, -1.0, 0.0, 0.0, -0.7, -0.7, 0.0, 0.0, -1.0, 0.0,
  0.7, -0.7, 0.0, 1.0, 0.0, 0.0, 0.7, 0.7, 0.0, 0.0, 1.0, 0.0,
  -0.5, 0.5, -0.7, -0.7, 0.0, -0.7, -0.5, -0.5, -0.7, 0.0, -0.7, -0.7,
  0.5, -0.5, -0.7, 0.7, 0.0, -0.7, 0.5, 0.5, -0.7, 0.0, 0.7, -0.7,
  0.0, 0.0, -1.0,
]);

// aiexplosion.cpp:63-94 (vertices 1, 9, 17 have y = 0.7)
export const EXPLOSION_UNIT_SPHERE = new Float32Array([
  0.0, 0.0, 1.0,
  -0.5, 0.7, 0.7, -0.7, 0.0, 0.7, -0.5, -0.5, 0.7, 0.0, -0.7, 0.7,
  0.5, -0.5, 0.7, 0.7, 0.0, 0.7, 0.5, 0.5, 0.7, 0.0, 0.7, 0.7,
  -0.7, 0.7, 0.0, -1.0, 0.0, 0.0, -0.7, -0.7, 0.0, 0.0, -1.0, 0.0,
  0.7, -0.7, 0.0, 1.0, 0.0, 0.0, 0.7, 0.7, 0.0, 0.0, 1.0, 0.0,
  -0.5, 0.7, -0.7, -0.7, 0.0, -0.7, -0.5, -0.5, -0.7, 0.0, -0.7, -0.7,
  0.5, -0.5, -0.7, 0.7, 0.0, -0.7, 0.5, 0.5, -0.7, 0.0, 0.7, -0.7,
  0.0, 0.0, -1.0,
]);

export const SPHERE_PARTS = [
  { mode: PRIM_MODE.TRIANGLE_FAN, indices: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 1]) },
  {
    mode: PRIM_MODE.TRIANGLE_STRIP,
    indices: new Uint8Array([1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 8, 16, 1, 9]),
  },
  {
    mode: PRIM_MODE.TRIANGLE_STRIP,
    indices: new Uint8Array([9, 17, 10, 18, 11, 19, 12, 20, 13, 21, 14, 22, 15, 23, 16, 24, 9, 17]),
  },
  { mode: PRIM_MODE.TRIANGLE_FAN, indices: new Uint8Array([25, 24, 23, 22, 21, 20, 19, 18, 17, 24]) },
];

const _tmpRot = createMat4();
const _tmpPt = new Float32Array(3);

function wrapToWorld(obj, world, width) {
  const spanX = world.max[0] - world.min[0] + width * 2;
  const spanY = world.max[1] - world.min[1] + width * 2;
  if (obj.pos[12] < world.min[0] - width) obj.pos[12] += spanX;
  if (obj.pos[13] < world.min[1] - width) obj.pos[13] += spanY;
  if (obj.pos[12] > world.max[0] + width) obj.pos[12] -= spanX;
  if (obj.pos[13] > world.max[1] + width) obj.pos[13] -= spanY;
}

// Shared angular controller (aiplayer.cpp:166-208, aienemy.cpp:140-179).
function steerTowardAngle(ship, zrot, targetRot) {
  if (zrot !== targetRot) {
    let difrot = targetRot - zrot;
    if (difrot > 180) difrot = -(180 - difrot);
    else if (difrot < -180) difrot += 360;

    if (difrot < 0.2 && difrot > -0.2 && ship.rotvel <= 1.0 && ship.rotvel >= -1.0) {
      ship.rotvel = 0;
    } else if (difrot > 10.0) {
      ship.rotvel += ROT_ACC;
      if (ship.rotvel > MAX_ROT_VEL) ship.rotvel = MAX_ROT_VEL;
    } else if (difrot < -10.0) {
      ship.rotvel -= ROT_ACC;
      if (ship.rotvel < -MAX_ROT_VEL) ship.rotvel = -MAX_ROT_VEL;
    } else if (difrot > 0.0 && ship.rotvel > MAX_ROT_VEL_CLOSE) {
      ship.rotvel -= ROT_ACC * 0.3;
      if (ship.rotvel < -MAX_ROT_VEL_CLOSE) ship.rotvel = -MAX_ROT_VEL_CLOSE;
    } else if (difrot < 0.0 && ship.rotvel < -MAX_ROT_VEL_CLOSE) {
      ship.rotvel += ROT_ACC * 0.3;
      if (ship.rotvel > MAX_ROT_VEL_CLOSE) ship.rotvel = MAX_ROT_VEL_CLOSE;
    } else if (difrot > 0) {
      ship.rotvel -= ROT_ACC * 0.1;
      if (ship.rotvel < -1) ship.rotvel = -1;
    } else if (difrot < 0) {
      ship.rotvel += ROT_ACC * 0.1;
      if (ship.rotvel > 1) ship.rotvel = 1;
    }

    if (ship.tilt < ship.rotvel) ship.tilt += ROT_ACC;
    else if (ship.tilt > ship.rotvel) ship.tilt -= ROT_ACC;

    zrot += ship.rotvel;
    while (zrot < 0) zrot += 360.0;
    while (zrot > 360.0) zrot -= 360.0;

    sgMakeRotMat4(_tmpRot, ship.rotvel, 0, 0, 1);
    sgPreMultMat4(ship.master.pos, _tmpRot);
  }
  return zrot;
}

// Mirrors game::object (world.h:58-81, world.cpp:682-712).
export class GameObject {
  constructor() {
    this.collidable = true;
    this.side = 1;
    this.ai = null;
    this.width = 0;
    this.dying = false;
    this.vel = new Float32Array(3);
    this.pos = createMat4();
  }

  overlapping(src) {
    if (src === this) return true;
    if (!this.collidable) return false;
    if (this.side === src.side) return false;
    const dx = this.pos[12] - src.pos[12];
    const dy = this.pos[13] - src.pos[13];
    const dist2 = dx * dx + dy * dy;
    const dist3 = this.width * this.width + src.width * src.width;
    return dist3 > dist2;
  }

  isInside(px, py) {
    if (!this.collidable) return false;
    const dx = this.pos[12] - px;
    const dy = this.pos[13] - py;
    const dist2 = dx * dx + dy * dy;
    const dist3 = this.width * this.width;
    return dist3 > dist2;
  }
}

class BaseAi {
  constructor(engine) {
    this.engine = engine;
    this.master = null;
  }
  update() { return true; }
  render() { return true; }
  callback() { return true; }
  destroy() {}
}

// aismoke.{h,cpp}
export class AiSmoke extends BaseAi {
  constructor(engine, scale = 1.0, _sound = 0, friction = 0.9, lifetime = 10.0) {
    super(engine);
    this.kind = 'smoke';
    this.scale = scale * 0.5;
    this.scalevel = 0.003;
    this.lifetime = lifetime;
    this.friction = friction;
    this.r = 1.0;
    this.g = 1.0;
    this.b = 0.0;
    this.a = 1.0;
    this.counter = 0.0;
    this.init = false;
  }

  render(r) {
    r.pushMatrix();
    r.setLighting(false);
    r.multMatrix(this.master.pos);
    r.setColor(this.r, this.g, this.b, (1.0 - this.counter / this.lifetime) * 0.5 * this.a);
    r.scale(this.scale * 10, this.scale * 10, 1);
    r.renderMesh('smoke');
    r.setLighting(true);
    r.popMatrix();
    return true;
  }

  update() {
    this.scale += this.scalevel;
    this.scalevel *= this.friction;
    this.counter += 0.1;
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    if (!this.init) this.init = true;
    const alive = !(this.counter > this.lifetime);
    if (!alive) this.master.dying = true;
    return alive;
  }
}

// aisillytext.{h,cpp}
export class AiSillyText extends BaseAi {
  constructor(engine, scale = 1.0, _sound = 0, friction = 0.9, lifetime = 10.0) {
    super(engine);
    this.kind = 'sillytext';
    this.text = '';
    this.scale = scale * 0.5;
    this.scalevel = 0.003;
    this.lifetime = lifetime;
    this.friction = friction;
    this.r = 1.0;
    this.g = 1.0;
    this.b = 0.0;
    this.a = 1.0;
    this.counter = 0.0;
    this.init = false;
  }

  render(r) {
    r.pushMatrix();
    r.setAlphaTest(true);
    r.multMatrix(this.master.pos);
    r.setColor(this.r, this.g, this.b, (1.0 - this.counter / this.lifetime) * 0.5 * this.a);
    r.scale(this.scale * 10, this.scale * 10, 1);
    this.engine.world.renderText(r, this.text);
    r.popMatrix();
    return true;
  }

  update() {
    this.scale += this.scalevel;
    this.scalevel *= this.friction;
    this.counter += 0.1;
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    if (!this.init) this.init = true;
    const alive = !(this.counter > this.lifetime);
    if (!alive) this.master.dying = true;
    return alive;
  }
}

// aiexplosion.{h,cpp}
export class AiExplosion extends BaseAi {
  constructor(engine, scale = 1.0, sound = 0, friction = 0.9, lifetime = 10.0, attenuation = 0.0) {
    super(engine);
    this.kind = 'explosion';
    this.attenuation = attenuation;
    this.lifetime = lifetime;
    this.ambient = 0.0;
    this.friction = friction;
    this.r = 1.0;
    this.g = 1.0;
    this.b = 0.0;
    this.a = 1.0;
    this.counter = 0.0;
    this.rotAxel = new Float32Array(3);

    const s = scale * 0.5;
    const lights = engine.lights;
    if (lights.freeCount > 0 && attenuation > 0.0) {
      this.explosionLight = lights.alloc();
      lights.setPosition(this.explosionLight, -100, 100, 0, 0);
      lights.setAmbient(this.explosionLight, 0, 0, 0, 0);
      lights.setDiffuse(this.explosionLight, 1, 0, 0, 1);
      lights.setSpecular(this.explosionLight, 1, 0, 0, 1);
      lights.setAttenuation(this.explosionLight, 0, 0, attenuation);
    } else {
      this.explosionLight = 0;
    }

    const rng = engine.rng;
    this.points = new Float32Array(26 * 3);
    this.vel = new Float32Array(26 * 3);
    for (let t = 0; t < 26; t++) {
      const i = t * 3;
      this.vel[i] = (EXPLOSION_UNIT_SPHERE[i] * s * (rng.randMod(200) + 500)) / 10000.0;
      this.vel[i + 1] = (EXPLOSION_UNIT_SPHERE[i + 1] * s * (rng.randMod(200) + 500)) / 10000.0;
      this.vel[i + 2] = (EXPLOSION_UNIT_SPHERE[i + 2] * s * (rng.randMod(200) + 500)) / 10000.0;
      this.points[i] = (EXPLOSION_UNIT_SPHERE[i] * s * (rng.randMod(100) + 50)) / 1000.0;
      this.points[i + 1] = (EXPLOSION_UNIT_SPHERE[i + 1] * s * (rng.randMod(100) + 50)) / 1000.0;
      this.points[i + 2] = (EXPLOSION_UNIT_SPHERE[i + 2] * s * (rng.randMod(100) + 50)) / 1000.0;
    }

    this.explosionSound = sound ? engine.sounds.getExclusive(sound) : 0;
    this.init = false;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.setAlphaFunc('GREATER', 0.01);
    r.setAlphaTest(true);
    r.setDepthTest(false);
    r.setTexture(true);
    r.bindTexture('explosion');
    r.setColor(this.r, this.g, this.b, (1.0 - this.counter / this.lifetime) * 0.5 * this.a);
    if (this.ambient > 0) {
      r.setSceneAmbient(this.ambient, this.ambient, this.ambient, 1.0);
    }
    r.drawSphere(this.points, EXPLOSION_UNIT_SPHERE, SPHERE_TEXCOORDS, SPHERE_PARTS);
    r.setAlphaTest(false);
    r.setDepthTest(true);
    if (this.ambient > 0) {
      r.setSceneAmbient(0, 0, 0, 1.0);
    }
    r.popMatrix();
    return true;
  }

  update() {
    const { rng, sounds, lights } = this.engine;
    this.counter += 0.1;
    for (let t = 0; t < 26 * 3; t++) {
      this.points[t] += this.vel[t];
      this.vel[t] *= this.friction;
    }
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];

    if (!this.init) {
      this.rotAxel[0] = rng.randMod(100) / 100.0;
      this.rotAxel[1] = rng.randMod(100) / 100.0;
      this.rotAxel[2] = rng.randMod(100) / 100.0;
      if (this.explosionSound && sounds.isSource(this.explosionSound)) {
        sounds.sourcePlay(this.explosionSound);
      }
      this.init = true;
      if (this.explosionLight) {
        lights.setAmbient(this.explosionLight, 0, 0, 0, 0);
        lights.setDiffuse(this.explosionLight, this.r, this.g, this.b, 1);
        lights.setSpecular(this.explosionLight, this.r, this.g, this.b, 1);
        lights.enable(this.explosionLight);
      }
    }

    if (this.explosionLight) {
      const p = this.master.pos;
      lights.setPosition(this.explosionLight, p[12], p[13], p[14], p[15]);
      lights.setQuadAttenuation(
        this.explosionLight,
        (this.counter / this.lifetime) * 150 * this.attenuation,
      );
    }

    const alive = !(this.counter > this.lifetime);

    if (this.explosionSound) {
      if (!sounds.isPlaying(this.explosionSound) || !alive) {
        sounds.releaseExclusive(this.explosionSound);
        this.explosionSound = 0;
      }
    }
    if (!alive && this.explosionLight) {
      lights.release(this.explosionLight);
      this.explosionLight = 0;
    }
    if (!alive) this.master.dying = true;
    return alive;
  }
}

// ailaser.{h,cpp}
export class AiLaser extends BaseAi {
  constructor(engine) {
    super(engine);
    this.kind = 'laser';
    const { lights, sounds } = engine;
    const buffer = sounds.getSound('laser');
    if (lights.freeCount > 0) {
      this.laserLight = lights.alloc();
      lights.setPosition(this.laserLight, -100, 100, 0, 0);
      lights.setAmbient(this.laserLight, 0, 0, 0, 0);
      lights.setDiffuse(this.laserLight, 1, 0, 0, 1);
      lights.setSpecular(this.laserLight, 1, 0, 0, 1);
      lights.setAttenuation(this.laserLight, 0, 0, 5.0);
    } else {
      this.laserLight = 0;
    }
    this.laserSound = sounds.getExclusive(buffer);
    this.init = false;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.setLighting(false);
    r.setTexture(true);
    r.bindTexture('bolt');
    r.setColor(1.0, 1.0, 1.0, 0.75);
    r.drawSpriteQuad(0.05, 0.10);
    r.setLighting(true);
    r.popMatrix();
    return true;
  }

  update() {
    const { lights, sounds, world } = this.engine;
    if (!this.init) {
      if (this.laserLight) lights.enable(this.laserLight);
      if (sounds.isSource(this.laserSound)) sounds.sourcePlay(this.laserSound);
      this.init = true;
    }

    let alive = true;
    const clipWidth = 0.2;
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];

    if (this.laserLight) {
      lights.setPosition(
        this.laserLight,
        this.master.pos[12],
        this.master.pos[13],
        this.master.pos[14],
        1.0,
      );
    }

    if (this.master.pos[12] < world.min[0] - clipWidth) alive = false;
    if (this.master.pos[13] < world.min[1] - clipWidth) alive = false;
    if (this.master.pos[12] > world.max[0] + clipWidth) alive = false;
    if (this.master.pos[13] > world.max[1] + clipWidth) alive = false;

    const hit = world.checkCollisions(this.master);
    if (hit) {
      if (hit.ai) hit.ai.callback(REASON.SHOT, 1.0, this);
      const smoke = new AiSmoke(this.engine, 0.025, 0, 0.9, 4.0);
      smoke.r = 1.0; smoke.g = 0.0; smoke.b = 0.0; smoke.a = 0.7;
      const to = new GameObject();
      to.collidable = false;
      to.ai = smoke;
      smoke.master = to;
      sgMakeTransMat4FromPos(to.pos, this.master.pos);
      world.addObject(to);
      alive = false;
    }

    if (sounds.isSource(this.laserSound)) {
      if (!sounds.isPlaying(this.laserSound) || !alive) {
        sounds.releaseExclusive(this.laserSound);
        this.laserSound = 0;
      }
    }
    if (!alive && this.laserLight) {
      lights.release(this.laserLight);
      this.laserLight = 0;
    }
    if (!alive) this.master.dying = true;
    return alive;
  }
}

// ailasergun.{h,cpp}
export class AiLaserGun extends BaseAi {
  constructor(engine, master) {
    super(engine);
    this.kind = 'lasergun';
    this.reload = 0;
    this.master = master;
    master.ai = this;
  }

  callback(reason, _param, shooter) {
    if (reason === REASON.FIRE && this.reload <= 0) {
      const world = this.engine.world;
      this.reload += 600;
      const zrot = shipZRotDeg(shooter.master.pos);
      const dif = zrot / RAD2DEG;
      world.tScore -= 1;

      const laser = new AiLaser(this.engine);
      const to = new GameObject();
      to.side = this.master.side;
      sgXformPnt3(_tmpPt, 0, 0, 0, 0, this.master.pos);
      sgXformPnt3(to.pos, 12, _tmpPt[0], _tmpPt[1], _tmpPt[2], shooter.master.pos);
      sgCopyRot3x4(to.pos, shooter.master.pos);
      to.ai = laser;
      laser.master = to;

      to.vel[0] += Math.sin(dif) * LASER_VEL + shooter.master.vel[0];
      to.vel[1] -= Math.cos(dif) * LASER_VEL - shooter.master.vel[1];
      to.collidable = false;
      to.width = 0.05;
      world.addObject(to);

      // Recoil
      shooter.master.vel[0] += -Math.sin(dif) * LASER_RECOIL;
      shooter.master.vel[1] += Math.cos(dif) * LASER_RECOIL;
    }
    return true;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.renderMesh('lasergun');
    r.popMatrix();
    return true;
  }

  update() {
    if (this.reload >= 0) this.reload -= 10.0;
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    return true;
  }
}

// aivulcan.{h,cpp}
export class AiVulcan extends BaseAi {
  constructor(engine, master) {
    super(engine);
    this.kind = 'vulcan';
    this.numammo = 0;
    this.firing = false;
    const buffer = engine.sounds.getSound('vulcan');
    this.vulcanSound = engine.sounds.getExclusive(buffer);
    if (this.vulcanSound) {
      engine.sounds.setLooping(this.vulcanSound, true);
    }
    this.reload = 0;
    this.master = master;
    master.ai = this;

    // 2 vertices (head, tail) per tracer round.
    this.ammo = new Float32Array(MAX_VULCAN_AMMO * 2 * 3);
    this.ammoCol = new Float32Array(MAX_VULCAN_AMMO * 2 * 4);
    this.ammoVel = new Float32Array(MAX_VULCAN_AMMO * 3);
    for (let t = 0; t < MAX_VULCAN_AMMO; t++) {
      const c = t * 8;
      // Head: yellow alpha 0.5; tail: yellow alpha 0.0
      this.ammoCol[c] = 1.0;
      this.ammoCol[c + 1] = 1.0;
      this.ammoCol[c + 2] = 0.0;
      this.ammoCol[c + 3] = 0.5;
      this.ammoCol[c + 4] = 1.0;
      this.ammoCol[c + 5] = 1.0;
      this.ammoCol[c + 6] = 0.0;
      this.ammoCol[c + 7] = 0.0;
    }
    this.init = false;
  }

  destroy() {
    if (this.vulcanSound) {
      this.engine.sounds.setLooping(this.vulcanSound, false);
      this.engine.sounds.setGain(this.vulcanSound, 1.0);
      this.engine.sounds.releaseExclusive(this.vulcanSound);
      this.vulcanSound = 0;
    }
  }

  // Note: in aivulcangun.cpp:55, `src` is a cast sgMat4 pointer.
  callback(reason, _param, mat) {
    if (reason === REASON.FIRE && this.reload <= 0) {
      this.firing = true;
      if (this.vulcanSound && !this.engine.sounds.isPlaying(this.vulcanSound)) {
        this.engine.sounds.sourcePlay(this.vulcanSound);
      }
      this.reload += 5;
      if (this.numammo < MAX_VULCAN_AMMO) {
        const t = this.numammo;
        const zrot = shipZRotDeg(mat);
        const dif = zrot / RAD2DEG;
        const vx = Math.sin(dif) * VULCAN_VEL;
        const vy = -Math.cos(dif) * VULCAN_VEL;
        const vOff = t * 3;
        this.ammoVel[vOff] = vx;
        this.ammoVel[vOff + 1] = vy;
        this.ammoVel[vOff + 2] = 0;

        const aOff = t * 6;
        // Head (t*2) = spawn + 2 * ammo_vel; Tail (t*2+1) = spawn.
        this.ammo[aOff] = mat[12] + vx * 2;
        this.ammo[aOff + 1] = mat[13] + vy * 2;
        this.ammo[aOff + 2] = mat[14];
        this.ammo[aOff + 3] = mat[12];
        this.ammo[aOff + 4] = mat[13];
        this.ammo[aOff + 5] = mat[14];
        this.numammo++;
      }
    }
    return true;
  }

  render(r) {
    if (!this.numammo) return true;
    r.pushMatrix();
    r.setLighting(false);
    r.setTexture(false);
    r.drawColoredLines(this.ammo, this.ammoCol, this.numammo * 2);
    r.setLighting(true);
    r.setTexture(true);
    r.popMatrix();
    return true;
  }

  update() {
    const { sounds, world } = this.engine;
    if (this.reload > 0) this.reload -= 1.0;
    else this.firing = false;
    if (!this.firing && this.vulcanSound) {
      sounds.sourceStop(this.vulcanSound);
    }
    if (!this.init) this.init = true;

    const clipWidth = 0.2;
    for (let t = 0; t < this.numammo; t++) {
      let delammo = false;
      const aOff = t * 6;
      const vOff = t * 3;
      const vx = this.ammoVel[vOff];
      const vy = this.ammoVel[vOff + 1];
      this.ammo[aOff] += vx;
      this.ammo[aOff + 1] += vy;
      this.ammo[aOff + 3] += vx;
      this.ammo[aOff + 4] += vy;

      const hx = this.ammo[aOff];
      const hy = this.ammo[aOff + 1];
      const hz = this.ammo[aOff + 2];
      const hit = world.pickObject(hx, hy, this.master.side);
      if (hit && hit.ai) {
        const smoke = new AiSmoke(this.engine, 0.025, 0, 0.9, 4.0);
        smoke.r = 1.0; smoke.g = 1.0; smoke.b = 1.0; smoke.a = 0.7;
        const to = new GameObject();
        to.collidable = false;
        to.ai = smoke;
        smoke.master = to;
        sgMakeTransMat4(to.pos, hx, hy, hz);
        world.addObject(to);
        delammo = true;
        hit.ai.callback(REASON.SHOT, 0.3, this);
      }

      if (hx < world.min[0] - clipWidth) delammo = true;
      if (hy < world.min[1] - clipWidth) delammo = true;
      if (hx > world.max[0] + clipWidth) delammo = true;
      if (hy > world.max[1] + clipWidth) delammo = true;

      if (delammo) {
        // Exact mirror of aivulcan.cpp:189-195 (note: t is not decremented).
        for (let a = t + 1; a < this.numammo; a++) {
          const dstA = (a - 1) * 6;
          const srcA = a * 6;
          for (let k = 0; k < 6; k++) this.ammo[dstA + k] = this.ammo[srcA + k];
          const dstV = (a - 1) * 3;
          const srcV = a * 3;
          this.ammoVel[dstV] = this.ammoVel[srcV];
          this.ammoVel[dstV + 1] = this.ammoVel[srcV + 1];
          this.ammoVel[dstV + 2] = this.ammoVel[srcV + 2];
        }
        this.numammo--;
      }
    }
    return true;
  }
}

// aivulcangun.{h,cpp}
export class AiVulcanGun extends BaseAi {
  constructor(engine, master) {
    super(engine);
    this.kind = 'vulcangun';
    this.master = master;
    master.ai = this;
    this._fireMat = createMat4();

    const to = new GameObject();
    to.collidable = false;
    to.side = master.side;
    this.ammo = new AiVulcan(engine, to);
    to.ai = this.ammo;
    engine.world.addObject(to);
    this.reload = 0;
  }

  callback(reason, _param, shooter) {
    if (reason === REASON.FIRE) {
      sgXformPnt3(_tmpPt, 0, 0, 0, 0, this.master.pos);
      sgXformPnt3(this._fireMat, 12, _tmpPt[0], _tmpPt[1], _tmpPt[2], shooter.master.pos);
      sgCopyRot3x4(this._fireMat, shooter.master.pos);
      this.ammo.callback(REASON.FIRE, 0, this._fireMat);
    }
    return true;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.renderMesh('vulcangun');
    r.popMatrix();
    return true;
  }

  update() {
    this.ammo.master.side = this.master.side;
    if (this.reload >= 0) this.reload -= 10.0;
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    return true;
  }
}

// airocket.{h,cpp}
export class AiRocket extends BaseAi {
  constructor(engine) {
    super(engine);
    this.kind = 'rocket';
    this.smokereload = 0;
    const { lights, sounds } = engine;
    const buffer = sounds.getSound('rocket');
    if (lights.freeCount > 0) {
      this.rocketLight = lights.alloc();
      lights.setPosition(this.rocketLight, -100, 100, 0, 0);
      lights.setAmbient(this.rocketLight, 0, 0, 0, 0);
      lights.setDiffuse(this.rocketLight, 1, 0, 0, 1);
      lights.setSpecular(this.rocketLight, 1, 0, 0, 1);
      lights.setAttenuation(this.rocketLight, 0, 0, 5.0);
    } else {
      this.rocketLight = 0;
    }
    this.rocketSound = sounds.getExclusive(buffer);
    this.init = false;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.setLighting(false);
    r.setTexture(true);
    r.bindTexture('rocket');
    r.setColor(1.0, 1.0, 1.0, 0.75);
    r.drawSpriteQuad(0.01, 0.10);
    r.setLighting(true);
    r.popMatrix();
    return true;
  }

  update() {
    const { lights, sounds, world } = this.engine;
    if (!this.init) {
      if (this.rocketLight) lights.enable(this.rocketLight);
      if (sounds.isSource(this.rocketSound)) sounds.sourcePlay(this.rocketSound);
      this.init = true;
    }

    if (this.smokereload <= 0) {
      const zrot = shipZRotDeg(this.master.pos);
      const dif = zrot / RAD2DEG;
      const smoke = new AiSmoke(this.engine, 0.1, 0, 0.8, 4.0);
      smoke.r = 0.7; smoke.g = 0.7; smoke.b = 0.7; smoke.a = 0.3;
      const to = new GameObject();
      to.collidable = false;
      to.ai = smoke;
      smoke.master = to;
      sgCopyPos3(to.pos, this.master.pos);
      const fvel = 0.03;
      to.vel[0] = this.master.vel[0] + -Math.sin(dif) * fvel;
      to.vel[1] = this.master.vel[1] + Math.cos(dif) * fvel;
      world.addObject(to);
      this.smokereload += 1.0;
    } else {
      this.smokereload -= 0.5;
    }

    let alive = true;
    const clipWidth = 0.2;
    this.master.vel[0] *= ROCKET_ACC;
    this.master.vel[1] *= ROCKET_ACC;
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];

    if (this.rocketLight) {
      lights.setPosition(
        this.rocketLight,
        this.master.pos[12],
        this.master.pos[13],
        this.master.pos[14],
        1.0,
      );
    }

    if (this.master.pos[12] < world.min[0] - clipWidth) alive = false;
    if (this.master.pos[13] < world.min[1] - clipWidth) alive = false;
    if (this.master.pos[12] > world.max[0] + clipWidth) alive = false;
    if (this.master.pos[13] > world.max[1] + clipWidth) alive = false;

    const hit = world.checkCollisions(this.master);
    if (hit) {
      if (hit.ai) hit.ai.callback(REASON.SHOT, 5.0, this);
      const exp = new AiExplosion(this.engine, 1.0, 0, 0.9, 10.0, 0.04);
      exp.r = 1.0; exp.g = 1.0; exp.b = 0.0; exp.a = 0.7;
      const to = new GameObject();
      to.collidable = false;
      to.ai = exp;
      exp.master = to;
      sgMakeTransMat4FromPos(to.pos, this.master.pos);
      world.addObject(to);
      alive = false;
    }

    if (sounds.isSource(this.rocketSound)) {
      if (!sounds.isPlaying(this.rocketSound) || !alive) {
        sounds.sourceStop(this.rocketSound);
        sounds.releaseExclusive(this.rocketSound);
        this.rocketSound = 0;
      }
    }
    if (!alive && this.rocketLight) {
      lights.release(this.rocketLight);
      this.rocketLight = 0;
    }
    if (!alive) this.master.dying = true;
    return alive;
  }
}

// airocketlauncher.{h,cpp}
export class AiRocketLauncher extends BaseAi {
  constructor(engine, master) {
    super(engine);
    this.kind = 'rocketlauncher';
    this.reload = 0;
    this.master = master;
    master.ai = this;
  }

  callback(reason, _param, shooter) {
    if (reason === REASON.FIRE && this.reload <= 0) {
      const world = this.engine.world;
      this.reload += 500;
      const zrot = shipZRotDeg(shooter.master.pos);
      const dif = zrot / RAD2DEG;
      world.tScore -= 1;

      const rocket = new AiRocket(this.engine);
      const to = new GameObject();
      to.side = this.master.side;
      sgXformPnt3(_tmpPt, 0, 0, 0, 0, this.master.pos);
      sgXformPnt3(to.pos, 12, _tmpPt[0], _tmpPt[1], _tmpPt[2], shooter.master.pos);
      sgCopyRot3x4(to.pos, shooter.master.pos);
      to.ai = rocket;
      rocket.master = to;
      world.addObject(to);

      to.vel[0] = Math.sin(dif) * ROCKET_VEL;
      to.vel[1] = -Math.cos(dif) * ROCKET_VEL;
      to.collidable = false;
      to.width = 0.05;

      // Recoil
      shooter.master.vel[0] += -Math.sin(dif) * ROCKET_RECOIL;
      shooter.master.vel[1] += Math.cos(dif) * ROCKET_RECOIL;

      // Launch smoke puff
      const smoke = new AiSmoke(this.engine, 0.3, 0, 1.0, 10.0);
      smoke.r = 0.7; smoke.g = 0.7; smoke.b = 1.0; smoke.a = 0.3;
      const smokeObj = new GameObject();
      smokeObj.collidable = false;
      smokeObj.ai = smoke;
      smoke.master = smokeObj;
      sgCopyPos3(smokeObj.pos, to.pos);
      world.addObject(smokeObj);
    }
    return true;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.renderMesh('rocketlauncher');
    r.popMatrix();
    return true;
  }

  update() {
    if (this.reload >= 0) this.reload -= 10.0;
    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    return true;
  }
}

// airock.{h,cpp}
export class AiRock extends BaseAi {
  constructor(engine, nscale = 2.0) {
    super(engine);
    this.kind = 'rock';
    this.initialized = false;
    this.rvel = 0;
    this.scale = nscale;
    this.health = nscale;
    this.counter = 0;

    const rng = engine.rng;
    this.points = new Float32Array(26 * 3);
    this.pvel = new Float32Array(26 * 3);
    for (let t = 0; t < 26; t++) {
      const i = t * 3;
      this.pvel[i] = (ROCK_UNIT_SPHERE[i] * nscale * (rng.randMod(200) + 500)) / 20000.0;
      this.pvel[i + 1] = (ROCK_UNIT_SPHERE[i + 1] * nscale * (rng.randMod(200) + 500)) / 20000.0;
      this.pvel[i + 2] = (ROCK_UNIT_SPHERE[i + 2] * nscale * (rng.randMod(200) + 500)) / 20000.0;
      this.points[i] = (ROCK_UNIT_SPHERE[i] * nscale * (rng.randMod(100) + 50)) / 1000.0;
      this.points[i + 1] = (ROCK_UNIT_SPHERE[i + 1] * nscale * (rng.randMod(100) + 50)) / 1000.0;
      this.points[i + 2] = (ROCK_UNIT_SPHERE[i + 2] * nscale * (rng.randMod(100) + 50)) / 1000.0;
    }

    this.axel = new Float32Array([
      rng.randMod(100) / 100.0,
      rng.randMod(100) / 100.0,
      rng.randMod(100) / 100.0,
    ]);
    this.axelrot = 2.0 + rng.randMod(1000) / 1000.0;
    this.explosionSound = 0;
  }

  callback(reason, param, src) {
    switch (reason) {
      case REASON.SHOT:
        this.health -= param;
        break;
      case REASON.FIRST_COLLISION:
        src.callback(REASON.SECOND_COLLISION, this.health * 3, this);
        // fall through (matches airock.cpp:136-140)
      case REASON.SECOND_COLLISION:
        this.health -= param;
        break;
    }
    return true;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.setTexture(true);
    r.bindTexture('rock');
    if (this.counter > 0.0) {
      r.setDepthTest(false);
      r.setColor(0.5, 0.5, 0.5, (1.0 - this.counter) * 0.5);
    } else {
      r.setColor(0.5, 0.5, 0.5, 1.0);
    }
    r.drawSphere(this.points, ROCK_UNIT_SPHERE, SPHERE_TEXCOORDS, SPHERE_PARTS);
    if (this.counter > 0.0) {
      r.setDepthTest(true);
    }
    r.popMatrix();
    return true;
  }

  update() {
    const { rng, sounds, world } = this.engine;
    if (!this.initialized) {
      this.initialized = true;
      if (this.master.vel[0] === 0.0) this.master.vel[0] = (rng.randMod(100) - 50) / 10000;
      if (this.master.vel[1] === 0.0) this.master.vel[1] = (rng.randMod(100) - 50) / 10000;
      this.rvel = (rng.randMod(100) - 50) / 100;
      this.master.width = 0.15 * this.scale;
    }

    sgMakeRotMat4(_tmpRot, this.axelrot, this.axel[0], this.axel[1], this.axel[2]);
    sgPreMultMat4(this.master.pos, _tmpRot);

    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    wrapToWorld(this.master, world, this.master.width);

    if (this.health <= 0 && this.counter === 0.0) {
      this.master.collidable = false;
      const boomBuf = sounds.getSound('boom');
      this.explosionSound = sounds.getExclusive(boomBuf);
      if (this.explosionSound) sounds.sourcePlay(this.explosionSound);

      const pts = Math.trunc((4 - this.scale) * 10);
      world.tScore += pts;
      world.createTextObject(String(pts), this.master.pos);

      const nscale = this.scale / 2;
      if (nscale >= 0.5) {
        for (let t = 0; t < 2; t++) {
          const child = new GameObject();
          child.width = 0.2;
          sgCopyPos3(child.pos, this.master.pos);
          child.ai = new AiRock(this.engine, nscale);
          child.ai.master = child;
          child.vel[0] = this.master.vel[0] + (rng.randMod(100) - 50) / 10000;
          child.vel[1] = this.master.vel[1] + (rng.randMod(100) - 50) / 10000;
          world.addObject(child);
          world.enemies++;
        }
      }
    }

    if (this.health <= 0) {
      for (let t = 0; t < 26 * 3; t++) {
        this.points[t] += this.pvel[t];
        this.pvel[t] *= 0.8;
      }
      this.counter = Math.fround(this.counter + Math.fround(0.04));
    }

    if (this.counter > 1.0) {
      world.enemies--;
      if (this.explosionSound) {
        sounds.releaseExclusive(this.explosionSound);
        this.explosionSound = 0;
      }
      this.master.dying = true;
    }
    return true;
  }
}

// aibonus.{h,cpp}
export class AiBonus extends BaseAi {
  constructor(engine, master) {
    super(engine);
    this.kind = 'bonus';
    this.type = 0; // 0 = vulcan, 1 = rocketlauncher
    this.master = master;
    master.ai = this;
    const rng = engine.rng;
    this.axel = new Float32Array([
      rng.randMod(100) / 100.0,
      rng.randMod(100) / 100.0,
      rng.randMod(100) / 100.0,
    ]);
    this.axelrot = 2.0 + rng.randMod(1000) / 1000.0;
    this.init = false;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.renderMesh('joltcan');
    r.popMatrix();
    return true;
  }

  update() {
    const { sounds, world } = this.engine;
    if (!this.init) this.init = true;

    sgMakeRotMat4(_tmpRot, this.axelrot, this.axel[0], this.axel[1], this.axel[2]);
    sgPreMultMat4(this.master.pos, _tmpRot);

    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    wrapToWorld(this.master, world, this.master.width);

    let alive = true;
    const obj = world.checkCollisions(this.master);
    if (obj && obj.side === 0) {
      if (obj.ai) obj.ai.callback(REASON.BONUS, this.type, this);
      const pingBuf = sounds.getSound('ping');
      const exp = new AiExplosion(this.engine, 3, pingBuf, 0.97, 10.0, 0.01);
      exp.r = 0.0; exp.g = 0.0; exp.b = 1.0; exp.a = 0.7;
      const to = new GameObject();
      to.collidable = false;
      to.ai = exp;
      exp.master = to;
      sgMakeTransMat4FromPos(to.pos, this.master.pos);
      world.addObject(to);
      alive = false;
    }

    if (!alive) this.master.dying = true;
    return alive;
  }
}

// aienemy.{h,cpp}
export class AiEnemy extends BaseAi {
  static STATE_ATTACK = 0;

  constructor(engine) {
    super(engine);
    this.kind = 'enemy';
    this.target = null;
    this.state = AiEnemy.STATE_ATTACK;
    this.health = 5.0;
    this.reload = 0;
    this.rotvel = 0.0;
    this.tilt = 0.0;
    this.smokereload = 0.0;
    const thrusterBuf = engine.sounds.getSound('thruster');
    this.thrusterSound = engine.sounds.getExclusive(thrusterBuf);
  }

  destroy() {
    if (this.thrusterSound) {
      this.engine.sounds.setLooping(this.thrusterSound, false);
      this.engine.sounds.setPitch(this.thrusterSound, 1.0);
      this.engine.sounds.releaseExclusive(this.thrusterSound);
      this.thrusterSound = 0;
    }
  }

  callback(reason, param, src) {
    switch (reason) {
      case REASON.FIRST_COLLISION:
        src.callback(REASON.SECOND_COLLISION, this.health, this);
        // fall through (matches aienemy.cpp:49-53)
      case REASON.SECOND_COLLISION:
        this.health -= param;
        break;
      case REASON.SHOT:
        this.health -= param;
        break;
    }
    if (this.health < 0) this.health = 0;
    return true;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.rotate(-this.tilt * 30, 0, 1, 0);
    r.renderMesh('enemy01');
    r.popMatrix();
    return true;
  }

  update() {
    const { rng, sounds, world } = this.engine;
    if (this.target && (this.target.dying || !world.player)) {
      this.target = null;
    }

    let zrot = shipZRotDeg(this.master.pos);
    let alive = true;
    let turn = false;
    let fire = false;
    let booster = false;
    let targetAngle = 0;

    if (this.state === AiEnemy.STATE_ATTACK && this.target && world.player) {
      const dx = this.master.pos[12] - world.player.pos[12];
      const dy = this.master.pos[13] - world.player.pos[13];
      targetAngle = -Math.atan2(dx, dy);
      turn = true;
      let drot = targetAngle * RAD2DEG - zrot;
      if (drot > 180) drot = -(180 - drot);
      else if (drot < -180) drot += 360;

      if (drot < 10 && drot > -10) {
        fire = true;
        booster = true;
      } else if (drot < 15 && drot > -15) {
        booster = true;
      }
    }

    if (turn) {
      zrot = steerTowardAngle(this, zrot, targetAngle * RAD2DEG);
    }

    const dif = zrot / RAD2DEG;
    const shipdif = dif;

    if (booster) {
      if (!sounds.isPlaying(this.thrusterSound) && sounds.isSource(this.thrusterSound)) {
        sounds.sourcePlay(this.thrusterSound);
      }
      this.master.vel[0] += Math.sin(dif) * SHIP_ACC;
      this.master.vel[1] -= Math.cos(dif) * SHIP_ACC;
      const v2 = this.master.vel[0] * this.master.vel[0] + this.master.vel[1] * this.master.vel[1];
      if (v2 > MAX_VEL * MAX_VEL) {
        const vdir = Math.atan2(this.master.vel[0], this.master.vel[1]);
        this.master.vel[0] = Math.sin(vdir) * MAX_VEL;
        this.master.vel[1] = Math.cos(vdir) * MAX_VEL;
      }
      if (this.smokereload <= 0) {
        const smoke = new AiSmoke(this.engine, 0.1, 0, 0.9, 4.0);
        smoke.r = 0.7; smoke.g = 0.7; smoke.b = 1.0; smoke.a = 0.3;
        const to = new GameObject();
        to.collidable = false;
        to.ai = smoke;
        smoke.master = to;
        sgCopyPos3(to.pos, this.master.pos);
        const fvel = 0.03;
        to.vel[0] = this.master.vel[0] + -Math.sin(shipdif) * fvel;
        to.vel[1] = this.master.vel[1] + Math.cos(shipdif) * fvel;
        world.addObject(to);
        this.smokereload += 1.0;
      } else {
        this.smokereload -= 0.5;
      }
    } else if (sounds.isSource(this.thrusterSound)) {
      sounds.sourceStop(this.thrusterSound);
    }

    if (fire && this.reload === 0) {
      this.reload += 500;
      const laser = new AiLaser(this.engine);
      const to = new GameObject();
      to.side = this.master.side;
      to.pos.set(this.master.pos);
      to.ai = laser;
      laser.master = to;
      world.addObject(to); // aienemy.cpp:235 adds before setting collidable=false

      // Exact sign from aienemy.cpp:237-238 (note + master->vel[1] inside -=)
      to.vel[0] += Math.sin(dif) * LASER_VEL + this.master.vel[0];
      to.vel[1] -= Math.cos(dif) * LASER_VEL + this.master.vel[1];
      to.collidable = false;
      to.width = 0.05;

      this.master.vel[0] += -Math.sin(shipdif) * LASER_RECOIL;
      this.master.vel[1] += Math.cos(shipdif) * LASER_RECOIL;
    } else if (this.reload !== 0) {
      this.reload -= 10;
    }

    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    wrapToWorld(this.master, world, this.master.width);

    const hit = world.checkCollisions(this.master);
    if (hit) {
      hit.ai.callback(REASON.FIRST_COLLISION, this.health * 2, this);
      this.master.vel[0] = -this.master.vel[0];
      this.master.vel[1] = -this.master.vel[1];
    }

    if (this.health <= 0) {
      alive = false;
      this.master.dying = true;
    }

    if (!alive) {
      world.enemies--;
      world.tScore += 100;
      world.createTextObject('100', this.master.pos);
      const expBuf = sounds.getSound('explosion');
      for (let t = 0; t < 3; t++) {
        const exp =
          t === 0
            ? new AiExplosion(this.engine, 3, expBuf, 0.9, 10.0, 0.01)
            : new AiExplosion(this.engine, rng.randMod(3));
        exp.r = 0.9; exp.g = 0.9; exp.b = 0.0;
        const to = new GameObject();
        to.collidable = false;
        to.ai = exp;
        exp.master = to;
        to.pos[12] = this.master.pos[12] + (rng.randMod(100) - 50) * 0.004;
        to.pos[13] = this.master.pos[13] + (rng.randMod(100) - 50) * 0.004;
        to.pos[14] = this.master.pos[14];
        world.addObject(to);
      }
    }
    return alive;
  }
}

// aiplayer.{h,cpp}
export class AiPlayer extends BaseAi {
  static NUM_GUNS = 3;

  constructor(engine, master) {
    super(engine);
    this.kind = 'player';
    this.master = master;
    this.gun = [null, null, null];
    for (let t = 0; t < 2; t++) {
      const gunObj = new GameObject();
      gunObj.side = master.side;
      this.gun[t] = new AiLaserGun(engine, gunObj);
      gunObj.pos[12] = GUN_POS[t][0];
      gunObj.pos[13] = GUN_POS[t][1];
      gunObj.pos[14] = GUN_POS[t][2];
    }

    this.health = 10.0;
    this.reload = 0;
    this.rotvel = 0.0;
    this.tilt = 0.0;
    this.smokereload = 0.0;

    const thrusterBuf = engine.sounds.getSound('thruster');
    this.thrusterSound = engine.sounds.getExclusive(thrusterBuf);
    if (this.thrusterSound) {
      engine.sounds.setLooping(this.thrusterSound, true);
      engine.sounds.setGain(this.thrusterSound, 20.0);
      engine.sounds.setPitch(this.thrusterSound, 1.5);
    }
  }

  destroy() {
    for (let t = 0; t < AiPlayer.NUM_GUNS; t++) {
      if (this.gun[t]) {
        this.gun[t].destroy();
        this.gun[t] = null;
      }
    }
    if (this.engine.world.player === this.master) {
      this.engine.world.player = null;
    }
    if (this.thrusterSound) {
      this.engine.sounds.setLooping(this.thrusterSound, false);
      this.engine.sounds.setPitch(this.thrusterSound, 1.0);
      this.engine.sounds.setGain(this.thrusterSound, 1.0);
      this.engine.sounds.releaseExclusive(this.thrusterSound);
      this.thrusterSound = 0;
    }
  }

  callback(reason, param, src) {
    const world = this.engine.world;
    switch (reason) {
      case REASON.BONUS: {
        const type = Math.trunc(param);
        if (type === 0 || type === 1) {
          if (this.gun[2]) {
            this.gun[2].destroy();
            this.gun[2] = null;
          }
          const gunObj = new GameObject();
          gunObj.side = this.master.side;
          if (param === 0) {
            this.gun[2] = new AiVulcanGun(this.engine, gunObj);
            world.createTextObject('Vulcan', this.master.pos);
          } else if (param === 1) {
            this.gun[2] = new AiRocketLauncher(this.engine, gunObj);
            world.createTextObject('Rocketlauncher', this.master.pos);
          }
          if (this.gun[2]) {
            gunObj.pos[12] = GUN_POS[2][0];
            gunObj.pos[13] = GUN_POS[2][1];
            gunObj.pos[14] = GUN_POS[2][2];
          }
        }
        break;
      }
      case REASON.FIRST_COLLISION:
        src.callback(REASON.SECOND_COLLISION, this.health, this);
        // fall through (matches aiplayer.cpp:92-95)
      case REASON.SECOND_COLLISION:
        this.health -= param;
        break;
      case REASON.SHOT:
        this.health -= param;
        break;
    }
    return true;
  }

  render(r) {
    r.pushMatrix();
    r.multMatrix(this.master.pos);
    r.rotate(-this.tilt * 30, 0, 1, 0);
    r.renderMesh('player');
    for (let t = 0; t < AiPlayer.NUM_GUNS; t++) {
      if (this.gun[t]) this.gun[t].render(r);
    }
    r.popMatrix();
    return true;
  }

  update() {
    const { mouse, rng, sounds, world } = this.engine;
    world.player = this.master;

    let zrot = shipZRotDeg(this.master.pos);
    const dx = this.master.pos[12] - mouse.x * 0.0065;
    const dy = this.master.pos[13] + mouse.y * 0.0065;
    const targetRot = -Math.atan2(dx, dy) * RAD2DEG;
    zrot = steerTowardAngle(this, zrot, targetRot);

    const dif = zrot / RAD2DEG;
    const shipdif = dif;

    if (mouse.rbutton) {
      if (!sounds.isPlaying(this.thrusterSound) && sounds.isSource(this.thrusterSound)) {
        sounds.sourcePlay(this.thrusterSound);
      }
      this.master.vel[0] += Math.sin(dif) * SHIP_ACC;
      this.master.vel[1] -= Math.cos(dif) * SHIP_ACC;
      const v2 = this.master.vel[0] * this.master.vel[0] + this.master.vel[1] * this.master.vel[1];
      if (v2 > MAX_VEL * MAX_VEL) {
        const vdir = Math.atan2(this.master.vel[0], this.master.vel[1]);
        this.master.vel[0] = Math.sin(vdir) * MAX_VEL;
        this.master.vel[1] = Math.cos(vdir) * MAX_VEL;
      }
      if (this.smokereload <= 0) {
        for (let t = 0; t < 2; t++) {
          let smoke;
          if (t) {
            smoke = new AiSmoke(this.engine, 0.1, 0, 0.9, 4.0);
            smoke.r = 0.7; smoke.g = 0.7; smoke.b = 1.0; smoke.a = 0.3;
          } else {
            smoke = new AiSmoke(this.engine, 0.05, 0, 0.9, 2.0);
            smoke.r = 0.7; smoke.g = 0.7; smoke.b = 0.0; smoke.a = 1.0;
          }
          const to = new GameObject();
          to.collidable = false;
          to.ai = smoke;
          smoke.master = to;
          sgXformPnt3(to.pos, 12, EXHAUST_POS[0], EXHAUST_POS[1], EXHAUST_POS[2], this.master.pos);
          const fvel = 0.03;
          to.vel[0] = this.master.vel[0] + -Math.sin(shipdif) * fvel;
          to.vel[1] = this.master.vel[1] + Math.cos(shipdif) * fvel;
          world.addObject(to);
        }
        this.smokereload += 1.0;
      } else {
        this.smokereload -= 0.5;
      }
    } else if (sounds.isSource(this.thrusterSound)) {
      sounds.sourceStop(this.thrusterSound);
    }

    for (let t = 0; t < AiPlayer.NUM_GUNS; t++) {
      if (this.gun[t]) this.gun[t].update();
    }
    if (mouse.lbutton) {
      for (let t = 0; t < AiPlayer.NUM_GUNS; t++) {
        if (this.gun[t]) this.gun[t].callback(REASON.FIRE, 0, this);
      }
    }

    this.master.pos[12] += this.master.vel[0];
    this.master.pos[13] += this.master.vel[1];
    wrapToWorld(this.master, world, this.master.width);

    const hit = world.checkCollisions(this.master);
    if (hit) {
      this.master.vel[0] = -this.master.vel[0];
      this.master.vel[1] = -this.master.vel[1];
      hit.ai.callback(REASON.FIRST_COLLISION, this.health, this);
    }

    // aiplayer.cpp:293: strictly `health < 0`
    if (this.health < 0) {
      world.triggerGameOver();
      this.master.dying = true;
      const expBuf = sounds.getSound('explosion');
      for (let t = 0; t < 3; t++) {
        const exp =
          t === 0
            ? new AiExplosion(this.engine, 3, expBuf, 0.9, 10.0, 0.01)
            : new AiExplosion(this.engine, rng.randMod(3));
        exp.r = 0.9; exp.g = 0.9; exp.b = 0.0;
        const to = new GameObject();
        to.collidable = false;
        to.ai = exp;
        exp.master = to;
        to.pos[12] = this.master.pos[12] + (rng.randMod(100) - 50) * 0.004;
        to.pos[13] = this.master.pos[13] + (rng.randMod(100) - 50) * 0.004;
        to.pos[14] = this.master.pos[14];
        world.addObject(to);
        world.player = null;
      }
    }
    return true;
  }
}
