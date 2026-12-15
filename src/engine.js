// 100% faithful deterministic game engine for 1996 David Bollinger Y.A.A.C. v1.1.
// Matches YAAC.EXE (seg1..seg4) instruction-for-instruction while remaining completely
// decoupled from DOM/WebAudio for headless behavioral verification.

import {
  VIRTUAL_WIDTH,
  VIRTUAL_HEIGHT,
  TICK_MS,
  DIR_COUNT,
  STAR_COUNT,
  ROCKSET_COUNT,
  FADE_STEPS,
  COS32,
  SIN32,
  wrapDir,
  GameState,
  DEFAULTS,
  ROCK_TIERS,
  AlienKind,
  ALIEN_SCORES,
  BonusKind,
  formatKeysStatusMessage,
  validateMagicWord,
} from './constants.js';
import { IndexedFramebuffer } from './assets.js';
import { DEFAULT_PARTICLE_CAPS, VisualParticlePool } from './particles.js';
import {
  DENSE_WASM_SPAWN_THRESHOLD,
  getMaxDenseRockCap,
  isWasmSimdEnabled,
  WASM_GRID_PAIR_CAP,
} from './wasm_simd.js';
import {
  RockPool,
  ROCK_PACK_BIAS,
  createRockArrayFacade,
  rockRadius,
  unpackRockFrame,
  unpackRockSize,
} from './rocks.js';
import {
  TEMPORAL_BUCKET_THRESHOLD,
  abortEpochIncrementalBuild,
  buildCpuEpochState,
  ensureEpochHotCapacity,
  markEpochRockHot,
  materializeAllEpochRocks,
  materializeSingleEpochRock,
  queryEpochAllHits,
  queryEpochFirstHit,
  recordEpochIncrementalMutation,
  shouldCompactRocks,
  stepEpochIncrementalBuild,
  stepSingleCpuRock,
  syncEpochTile32Wasm,
  tryFlipIncrementalEpoch,
  wrapCpuX,
  wrapCpuY,
} from './spatial_ballistics.js';
import { sanitizeConfig, sanitizeHighScores, sanitizeSaveData } from './storage.js';

// Fast circle-circle overlap (seg2:3cf2): centers (x + w/2, y - h/2), dx^2 + dy^2 < (r1 + r2)^2.
function circlesOverlap(a, b) {
  const ax = a.x + a.width * 0.5;
  const ay = a.y - a.height * 0.5;
  const bx = b.x + b.width * 0.5;
  const by = b.y - b.height * 0.5;
  const dx = ax - bx;
  const dy = ay - by;
  const r = a.radius + b.radius;
  return dx * dx + dy * dy < r * r;
}

// Compute 1..32 CCW direction index from `src` center toward `dst` center (seg3:2b7d).
// Note: screen Y grows downward while vy grows upward, so dy_math = src.cy - dst.cy.
function directionToward(src, dst) {
  const dx = (dst.x + dst.width * 0.5) - (src.x + src.width * 0.5);
  const dy = (src.y - src.height * 0.5) - (dst.y - dst.height * 0.5);
  if (dx === 0 && dy === 0) return src.dir || 1;
  let angle = Math.atan2(dy, dx);
  if (angle < 0) angle += 2 * Math.PI;
  const step = Math.round((angle * DIR_COUNT) / (2 * Math.PI)) % DIR_COUNT;
  return step + 1;
}

// Shortest-arc 1-step turn toward targetDir (seg2:1b78).
function stepDirToward(curDir, targetDir) {
  if (curDir === targetDir) return curDir;
  const ccw = targetDir > curDir ? targetDir - curDir : DIR_COUNT - (curDir - targetDir);
  const cw = DIR_COUNT - ccw;
  return ccw < cw ? wrapDir(curDir + 1) : wrapDir(curDir - 1);
}

// Distance between entity top-left/bottom-left origins < range (seg3:2d50).
function isWithinRange(a, b, range) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy < range * range;
}

export const MAX_SHIELD_IMPULSE_VEL = 16;
export const MAX_ENTITY_SPEED = 24;
export const MAX_SHIP_SPEED = 64;

const ROCK_GRID_THRESHOLD = 48;
const ROCK_GRID_COLS = 32;
const ROCK_GRID_ROWS = 26;
const OCCLUDED_ROCK_THRESHOLD = 64;

export function clampSpeed(v, maxSpeed) {
  if (!Number.isFinite(v)) return 0;
  if (v > maxSpeed) return maxSpeed;
  if (v < -maxSpeed) return -maxSpeed;
  return v;
}

function advanceToroidalFast(obj, vx, vy) {
  obj.x += vx;
  obj.y -= vy;
  let ix = Math.round(obj.x);
  if (ix < 0 || ix >= VIRTUAL_WIDTH) {
    obj.x -= Math.floor(ix / VIRTUAL_WIDTH) * VIRTUAL_WIDTH;
    ix = Math.round(obj.x);
    if (ix < 0) {
      obj.x += VIRTUAL_WIDTH;
      ix = Math.round(obj.x);
    } else if (ix >= VIRTUAL_WIDTH) {
      obj.x -= VIRTUAL_WIDTH;
      ix = Math.round(obj.x);
    }
  }
  obj.ix = ix;
  const h = obj.height || 0;
  let iy = Math.round(obj.y);
  const top = iy - h;
  if (top < 0 || top >= VIRTUAL_HEIGHT) {
    obj.y -= Math.floor(top / VIRTUAL_HEIGHT) * VIRTUAL_HEIGHT;
    iy = Math.round(obj.y);
    const wrappedTop = iy - h;
    if (wrappedTop < 0) {
      obj.y += VIRTUAL_HEIGHT;
      iy = Math.round(obj.y);
    } else if (wrappedTop >= VIRTUAL_HEIGHT) {
      obj.y -= VIRTUAL_HEIGHT;
      iy = Math.round(obj.y);
    }
  }
  obj.iy = iy;
}

export function wrapEntityToroidally(obj) {
  if (!Number.isFinite(obj.x)) obj.x = 0;
  if (!Number.isFinite(obj.y)) obj.y = obj.height || 0;
  advanceToroidalFast(obj, 0, 0);
}

export function sanitizeEntityMotion(obj) {
  if (!obj || typeof obj !== 'object') return obj;
  if (obj.kind === 'ship') {
    obj.vx = clampSpeed(obj.vx, MAX_SHIP_SPEED);
    obj.vy = clampSpeed(obj.vy, MAX_SHIP_SPEED);
  } else if (obj.kind === 'rock' || obj.kind === 'alien') {
    obj.vx = clampSpeed(obj.vx, MAX_ENTITY_SPEED);
    obj.vy = clampSpeed(obj.vy, MAX_ENTITY_SPEED);
  } else {
    if (!Number.isFinite(obj.vx)) obj.vx = 0;
    if (!Number.isFinite(obj.vy)) obj.vy = 0;
  }
  wrapEntityToroidally(obj);
  return obj;
}

// Euclidean distance between two entities (seg3:2e86).
function entityDistance(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

// Branchless SoA step for bounded, non-overflow rocks (0..len-1).
// Uses biased +128 float-to-int truncation + single conditional wrap so TurboFan compiles
// the loop with zero unpredictable branches and zero Math.round calls.
function stepRocksSoAFast(xArr, yArr, vxArr, vyArr, packed, len) {
  const bias = ROCK_PACK_BIAS;
  const maxXBias = bias + VIRTUAL_WIDTH;
  let anyDead = false;
  for (let i = 0; i < len; i++) {
    const p = packed[i];
    if (p < 0) {
      anyDead = true;
      continue;
    }
    const x = xArr[i] + vxArr[i];
    const y = yArr[i] - vyArr[i];
    let ixB = (x + 128.5) | 0;
    const wx = ixB < bias ? VIRTUAL_WIDTH : (ixB >= maxXBias ? -VIRTUAL_WIDTH : 0);
    xArr[i] = x + wx;
    ixB += wx;

    const sc = (p >>> 20) & 3;
    const h = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
    let iyB = (y + 128.5) | 0;
    const top = iyB - (bias + h);
    const wy = top < 0 ? VIRTUAL_HEIGHT : (top >= VIRTUAL_HEIGHT ? -VIRTUAL_HEIGHT : 0);
    yArr[i] = y + wy;
    iyB += wy;

    const f = (((p >>> 22) & 31) + (((p >>> 27) & 3) - 1)) & 31;
    packed[i] = (p & 0xf8300000) | (f << 22) | (ixB << 10) | iyB;
  }
  return anyDead;
}

export class YaacEngine {
  constructor(assets, options = {}) {
    this.assets = assets;
    this._hasCustomRng = typeof options.rng === 'function';
    this.rng = this._hasCustomRng ? options.rng : Math.random;
    this.onSfx = typeof options.onSfx === 'function' ? options.onSfx : () => {};
    this.onMusic = typeof options.onMusic === 'function' ? options.onMusic : () => {};
    this.onHighScore = typeof options.onHighScore === 'function' ? options.onHighScore : () => {};
    this.onStateChange = typeof options.onStateChange === 'function' ? options.onStateChange : () => {};
    this.onPersist = typeof options.onPersist === 'function' ? options.onPersist : () => {};

    this.config = sanitizeConfig(options.config);
    this.highScores = sanitizeHighScores(options.highScores);
    this.registered = validateMagicWord(this.config.magicWord);
    this.instantTransitions = Boolean(options.instantTransitions);

    this.fb = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
    this.fadeLevel = 0; // 0..64
    // Complete full 64-step fade cleanly within ~12 ticks (~0.66s), matching Win95 palette loop feel.
    this.fadeRate = options.fadeRate || 8;

    // Master timing & FSM state
    this.tick = 0;
    this._accumMs = 0;
    this.state = GameState.BOOT;
    this.modalOpen = false;
    this.currentSaveName = '';
    this.pendingLoadData = null;
    this.lastHighScoreRank = 0; // 1..4 when newly achieved, else 0

    // HUD & score state
    this.score = 0;
    this.scoreDirty = false;
    this.ships = 0;
    this.wave = 0;
    this.statusMessage = formatKeysStatusMessage(this.config.keys);

    // Energy pools (ds:2b1e..2b29, ds:2af6..2afb)
    this.engMax = DEFAULTS.energyMax;
    this.wpnMax = DEFAULTS.energyMax;
    this.shlMax = DEFAULTS.energyMax;
    this.engCur = 0;
    this.wpnCur = 0;
    this.shlCur = 0;
    this.engRate = DEFAULTS.energyRate;
    this.wpnRate = DEFAULTS.energyRate;
    this.shlRate = DEFAULTS.energyRate;

    // Ship equipment & physics (ds:2ada..2aff)
    this.bultDist = DEFAULTS.bultDist;
    this.bultSpeed = DEFAULTS.bultSpeed;
    this.friction = DEFAULTS.friction;
    this.autoBrake = DEFAULTS.autoBrake;
    this.mainGuns = DEFAULTS.mainGuns;
    this.sideGuns = DEFAULTS.sideGuns;
    this.tailGun = DEFAULTS.tailGun;
    this.recoilOn = DEFAULTS.recoilOn;
    this.destructoShield = DEFAULTS.destructoShield;
    this.repulsorShield = DEFAULTS.repulsorShield;
    this.turboOn = false;
    this.turboEndTick = 0;

    // Per-wave flags & counters (ds:2ad6..2ad9, ds:2ba0..2ba8, ds:2a82..2a8a)
    this.fastRocks = false;
    this.babyRocks = false;
    this.justMiners = false;
    this.bonusORama = false;
    this.rockSetIndex = 0;
    this.shotsFired = 0;
    this.shotsHit = 0;
    this.lastMarksmanship = 0;
    this.respawnEndTick = 0;
    this.alienPhaseActive = false;
    this.alienPhaseTicks = 0;
    this.shipDead = false;
    this.gameOverPending = false;
    this._easyOutermostFirst = false;

    // Control latches (both held + edge-triggered, matching seg1:108d..11ff)
    this.input = {
      spinCCW: { held: false, edge: false },
      spinCW:  { held: false, edge: false },
      thrust:  { held: false, edge: false },
      fire:    { held: false, edge: false },
      shield:  { held: false, edge: false },
      hyper:   { held: false, edge: false },
    };
    this._wakePressed = false;
    this._escapePressed = false;

    // Entity collections (matching ds:1474..149c)
    this.ship = null;
    this.stars = [];
    this._rockPool = new RockPool();
    this._rockPool._onDead = () => { this._rocksHasDead = true; };
    this._rocksFacade = createRockArrayFacade(this._rockPool, () => this._materializeEpoch());
    this.aliens = [];
    this.bullets = [];
    this._stepMotionBound = (obj) => this._stepMotion(obj);
    this._visualParticleSink = null;
    this._fireballTicksRemaining = 0;
    this._thrustPool = new VisualParticlePool('thrust', DEFAULT_PARTICLE_CAPS.thrust);
    this._fireballPool = new VisualParticlePool('fireball', DEFAULT_PARTICLE_CAPS.fireball, {
      onClear: () => { this._fireballTicksRemaining = 0; },
      onPush: (obj) => {
        const life = obj.life ?? 1;
        if (life > this._fireballTicksRemaining) this._fireballTicksRemaining = life;
      },
    });
    this._shrapnelPool = new VisualParticlePool('shrapnel', DEFAULT_PARTICLE_CAPS.shrapnel);
    this.bonuses = [];

    // Reusable 16x16 uniform spatial grid over 500x400 for high-rock broadphase.
    this._rockGridHead = new Int32Array(ROCK_GRID_COLS * ROCK_GRID_ROWS);
    this._rockNext = new Int32Array(0);
    this._rockGridValid = false;
    this._rockGridCount = 0;
    this._rockGridMaxR = 32;
    this._rocksHasDead = false;
    this._shipRockHits = [];
    this._batchKilledIdx = new Int32Array(256);
    this._activeCellMask = new Uint32Array(ROCK_GRID_ROWS);
    this._rockGridHasActiveMask = false;
    this._rockGridActiveMask = new Uint32Array(ROCK_GRID_ROWS);
    this._epoch = null;

    this._initStars();
  }

  get rocks() {
    return this._rocksFacade;
  }

  set rocks(list) {
    if (list === this._rocksFacade) return;
    this._invalidateEpoch();
    const pool = this._rockPool;
    pool.clear();
    this._rockGridValid = false;
    this._rocksHasDead = false;
    if (list && list.isRockPool && list._pool) {
      const src = list._pool;
      pool.reserve(src.length);
      if (src.length > 0) {
        pool.x.set(src.x.subarray(0, src.length));
        pool.y.set(src.y.subarray(0, src.length));
        pool.vx.set(src.vx.subarray(0, src.length));
        pool.vy.set(src.vy.subarray(0, src.length));
        pool.packed.set(src.packed.subarray(0, src.length));
        pool.deadCount = src.deadCount;
        pool.hasDead = src.hasDead;
        pool.hasUnboundedMotion = src.hasUnboundedMotion;
        pool.maxSize = src.maxSize;
        pool.overflow = src.overflow ? new Map(src.overflow) : null;
        pool.length = src.length;
        if (src.hasDead) this._rocksHasDead = true;
      }
      return;
    }
    if (list && typeof list.length === 'number') {
      if (list.length > 0) pool.reserve(list.length);
      for (let i = 0; i < list.length; i++) {
        pool.push(list[i]);
      }
    } else if (list && typeof list[Symbol.iterator] === 'function') {
      for (const item of list) pool.push(item);
    }
  }

  get thrustParticles() {
    return this._thrustPool;
  }

  set thrustParticles(list) {
    this._replaceParticlePool(this._thrustPool, list, 'thrust');
  }

  get fireballs() {
    return this._fireballPool;
  }

  set fireballs(list) {
    this._replaceParticlePool(this._fireballPool, list, 'fireball');
  }

  get shrapnel() {
    return this._shrapnelPool;
  }

  set shrapnel(list) {
    this._replaceParticlePool(this._shrapnelPool, list, 'shrapnel');
  }

  setVisualParticleSink(sink) {
    this._visualParticleSink = sink || null;
  }

  _replaceParticlePool(pool, list, layerName) {
    pool.clear();
    if (list && typeof list[Symbol.iterator] === 'function') {
      for (const item of list) {
        pool.push(item);
      }
    }
    if (this._visualParticleSink?.active) {
      // Re-sync only the replaced GPU layer region when saves or tests assign particle arrays directly.
      if (typeof this._visualParticleSink.clearLayer === 'function') {
        this._visualParticleSink.clearLayer(layerName);
      } else if (layerName === 'fireball') {
        this._visualParticleSink.reset();
      }
      const sz = layerName === 'fireball' ? DEFAULTS.fireballSize : DEFAULTS.particleSize;
      for (const p of pool) {
        this._visualParticleSink.enqueue(layerName, p.x, p.y, p.vx, p.vy, p.frame, p.life, sz);
      }
    }
  }

  // Random integer in [0, max) (Turbo Pascal System.Random(max)).
  randInt(max) {
    if (max <= 1) return 0;
    return Math.floor(this.rng() * max);
  }

  randFloat() {
    return this.rng();
  }

  clearInput() {
    for (const ctrl of Object.values(this.input)) {
      ctrl.held = false;
      ctrl.edge = false;
    }
    this._wakePressed = false;
    this._escapePressed = false;
  }

  setAction(action, down) {
    const slot = this.input[action];
    if (!slot) return;
    if (down) {
      slot.held = true;
      slot.edge = true;
    } else {
      slot.held = false;
    }
  }

  // Map a Win32 keyCode (from KeyboardEvent) into control latches (seg1:1082..11ff).
  // Returns true when consumed as a game action.
  handleKeyDown(keyCode, { ctrlKey = false, altKey = false, metaKey = false } = {}) {
    if (this.modalOpen) return false;
    if (keyCode === 27) {
      this._escapePressed = true;
      if (this.state === GameState.PAUSED) {
        this.resumeGame();
        return true;
      }
      if (this.state === GameState.TITLE) {
        this.startNewGame();
        return true;
      }
      return false;
    }
    if (this.state === GameState.PAUSED && !ctrlKey && !altKey && !metaKey && keyCode > 0x1f) {
      this._wakePressed = true;
      this.resumeGame();
      return true;
    }
    if (this.state === GameState.TITLE && !ctrlKey && !altKey && !metaKey && keyCode > 0x1f) {
      this._wakePressed = true;
      this.startNewGame();
      return true;
    }
    if (ctrlKey || altKey || metaKey) return false;
    const k = this.config.keys;
    let matched = false;
    if (keyCode === k.spinCCW) { this.setAction('spinCCW', true); matched = true; }
    else if (keyCode === k.spinCW) { this.setAction('spinCW', true); matched = true; }
    else if (keyCode === k.thrust) { this.setAction('thrust', true); matched = true; }
    else if (keyCode === k.fire) { this.setAction('fire', true); matched = true; }
    else if (keyCode === k.shield) { this.setAction('shield', true); matched = true; }
    else if (keyCode === k.hyper) { this.setAction('hyper', true); matched = true; }
    if (keyCode > 0x1f) this._wakePressed = true;
    return matched;
  }

  handleKeyUp(keyCode) {
    const k = this.config.keys;
    if (keyCode === k.spinCCW) { this.setAction('spinCCW', false); return true; }
    if (keyCode === k.spinCW) { this.setAction('spinCW', false); return true; }
    if (keyCode === k.thrust) { this.setAction('thrust', false); return true; }
    if (keyCode === k.fire) { this.setAction('fire', false); return true; }
    if (keyCode === k.shield) { this.setAction('shield', false); return true; }
    if (keyCode === k.hyper) { this.setAction('hyper', false); return true; }
    return false;
  }

  handleCanvasClick() {
    if (this.modalOpen) return;
    if (this.state === GameState.PAUSED) {
      this.resumeGame();
    } else if (this.state === GameState.TITLE) {
      this.startNewGame();
    }
  }

  // Advance real-time clock in ms using exact 55ms fixed ticks (clamped against tab sleep).
  advanceMs(dtMs) {
    if (this.modalOpen) return 0;
    const clamped = Math.max(0, Math.min(250, dtMs));
    this._accumMs += clamped;
    let steps = 0;
    this._needsRender = false;
    while (this._accumMs >= TICK_MS) {
      this._accumMs -= TICK_MS;
      this._skipRender = this._accumMs >= TICK_MS;
      this.stepTick();
      steps++;
    }
    this._skipRender = false;
    if (this._needsRender) {
      this._needsRender = false;
      this.renderPlayfield();
    }
    return steps;
  }

  // Convenience deterministic stepper (advances exact N 55ms ticks even for multi-second tests).
  stepTicks(count = 1) {
    for (let i = 0; i < count; i++) {
      this.stepTick();
    }
  }

  isInActiveGame() {
    return (
      this.state === GameState.PLAYING ||
      this.state === GameState.PAUSED ||
      this.state === GameState.RESPAWN ||
      this.state === GameState.NEXT_WAVE ||
      this.state === GameState.START_NEW_FADE_IN ||
      this.state === GameState.LOAD_FADE_IN
    );
  }

  canSaveOrQuit() {
    return this.state === GameState.PLAYING || this.state === GameState.PAUSED;
  }

  setStatus(msg, force = false) {
    if (force || this.config.drawStatus) {
      this.statusMessage = msg;
    }
  }

  setScore(value) {
    this.score = Math.max(0, Math.min(DEFAULTS.maxScore, Math.trunc(value)));
  }

  addScore(points) {
    this.score = Math.max(0, Math.min(DEFAULTS.maxScore, this.score + Math.trunc(points)));
    this.scoreDirty = true;
  }

  // SetEnergyMax (seg3:34f0): clamps 1..100 and refills current pools to new maxima.
  setEnergyMax(e, w, s) {
    this.engMax = Math.max(1, Math.min(DEFAULTS.energyCap, Math.trunc(e)));
    this.wpnMax = Math.max(1, Math.min(DEFAULTS.energyCap, Math.trunc(w)));
    this.shlMax = Math.max(1, Math.min(DEFAULTS.energyCap, Math.trunc(s)));
    this.engCur = this.engMax;
    this.wpnCur = this.wpnMax;
    this.shlCur = this.shlMax;
  }

  // SetEnergyCur (seg3:353b).
  setEnergyCur(e, w, s) {
    this.engCur = Math.max(0, Math.min(DEFAULTS.energyCap, Math.trunc(e)));
    this.wpnCur = Math.max(0, Math.min(DEFAULTS.energyCap, Math.trunc(w)));
    this.shlCur = Math.max(0, Math.min(DEFAULTS.energyCap, Math.trunc(s)));
  }

  // Reset per-game equipment & physics to v1.1 defaults (seg3:36cf..3740).
  resetEquipmentDefaults() {
    this.bultDist = DEFAULTS.bultDist;
    this.bultSpeed = DEFAULTS.bultSpeed;
    this.friction = DEFAULTS.friction;
    this.autoBrake = DEFAULTS.autoBrake;
    this.mainGuns = DEFAULTS.mainGuns;
    this.sideGuns = DEFAULTS.sideGuns;
    this.tailGun = DEFAULTS.tailGun;
    this.recoilOn = DEFAULTS.recoilOn;
    this.destructoShield = DEFAULTS.destructoShield;
    this.repulsorShield = DEFAULTS.repulsorShield;
    this.turboOn = false;
    this.turboEndTick = 0;
    this.engRate = DEFAULTS.energyRate;
    this.wpnRate = DEFAULTS.energyRate;
    this.shlRate = DEFAULTS.energyRate;
  }

  // Transition commands (Game menu & keyboard shortcuts)
  startNewGame() {
    this.clearInput();
    this.currentSaveName = '';
    this.onSfx('newgame');
    if (this.instantTransitions) {
      this.onMusic({ type: 'stop' });
      this._setupNewGame();
      this.fadeLevel = FADE_STEPS;
      this.onMusic({ type: 'play', track: 'battle', fade: 1 });
      this._setState(GameState.PLAYING);
      return;
    }
    this._setState(GameState.START_NEW_FADE_OUT);
  }

  loadSavedGame(saveData, saveName = '') {
    this.pendingLoadData = sanitizeSaveData(saveData);
    this.currentSaveName = saveName || this.currentSaveName;
    this.clearInput();
    if (this.instantTransitions) {
      this.onMusic({ type: 'stop' });
      this._applyPendingLoad();
      this.fadeLevel = FADE_STEPS;
      this.onMusic({ type: 'play', track: 'battle', fade: 1 });
      this._setState(GameState.PLAYING);
      return;
    }
    this._setState(GameState.LOAD_FADE_OUT);
  }

  exportSaveData() {
    this._materializeEpoch();
    this._compactRocksIfNeeded(true);
    const turboRem =
      this.turboOn && this.turboEndTick > this.tick
        ? Math.min(DEFAULTS.turboDuration, this.turboEndTick - this.tick)
        : 0;
    return sanitizeSaveData({
      wave: Math.max(1, this.wave),
      score: this.score,
      ships: this.ships,
      engMax: this.engMax,
      wpnMax: this.wpnMax,
      shlMax: this.shlMax,
      engCur: this.engCur,
      wpnCur: this.wpnCur,
      shlCur: this.shlCur,
      engRate: this.engRate,
      wpnRate: this.wpnRate,
      shlRate: this.shlRate,
      bultDist: this.bultDist,
      bultSpeed: this.bultSpeed,
      friction: this.friction,
      autoBrake: this.autoBrake,
      mainGuns: this.mainGuns,
      recoilOn: this.recoilOn,
      destructoShield: this.destructoShield,
      turboRemaining: turboRem,
      sideGuns: this.sideGuns,
      tailGun: this.tailGun,
      repulsorShield: this.repulsorShield,
    });
  }

  pauseGame() {
    if (this.state === GameState.PLAYING) {
      this.clearInput();
      this._setState(GameState.PAUSED);
      return true;
    }
    return false;
  }

  resumeGame() {
    if (this.state === GameState.PAUSED) {
      this.clearInput();
      this._setState(GameState.PLAYING);
      return true;
    }
    return false;
  }

  togglePause() {
    if (this.state === GameState.PLAYING) return this.pauseGame();
    if (this.state === GameState.PAUSED) return this.resumeGame();
    return false;
  }

  quitToTitle() {
    if (this.state === GameState.PLAYING || this.state === GameState.PAUSED) {
      this.clearInput();
      this._beginGameOver();
      return true;
    }
    return false;
  }

  // Apply TCheatsDialog values (seg1:2410..2570).
  applyCheats(values) {
    const clamp = (v, lo, hi, fb) => {
      const n = Number(v);
      return Number.isFinite(n) ? Math.max(lo, Math.min(hi, Math.trunc(n))) : fb;
    };
    this.engMax = clamp(values.engMax, 1, 100, this.engMax);
    this.wpnMax = clamp(values.wpnMax, 1, 100, this.wpnMax);
    this.shlMax = clamp(values.shlMax, 1, 100, this.shlMax);
    this.engCur = Math.min(this.engCur, this.engMax);
    this.wpnCur = Math.min(this.wpnCur, this.wpnMax);
    this.shlCur = Math.min(this.shlCur, this.shlMax);
    this.engRate = clamp(values.engRate, 1, 9, this.engRate);
    this.wpnRate = clamp(values.wpnRate, 1, 9, this.wpnRate);
    this.shlRate = clamp(values.shlRate, 1, 9, this.shlRate);
    this.bultDist = clamp(values.bultDist, 5, 50, this.bultDist);
    this.bultSpeed = clamp(values.bultSpeed, 4, 12, this.bultSpeed);
    const fricPct = clamp(values.frictionPct, 0, 50, Math.round(this.friction * 100));
    this.friction = fricPct / 100;
    this.autoBrake = Boolean(values.autoBrake);
    this.recoilOn = !values.recoilDampers;
    this.mainGuns = clamp(values.mainGuns, 1, 3, this.mainGuns);
    this.sideGuns = Boolean(values.sideGuns);
    this.tailGun = Boolean(values.tailGun);
    this.destructoShield = Boolean(values.destructoShield);
    this.repulsorShield = Boolean(values.repulsorShield);
  }

  getCheatsSnapshot() {
    return {
      engMax: this.engMax,
      wpnMax: this.wpnMax,
      shlMax: this.shlMax,
      engRate: this.engRate,
      wpnRate: this.wpnRate,
      shlRate: this.shlRate,
      frictionPct: Math.max(0, Math.min(50, Math.round(this.friction * 100))),
      autoBrake: this.autoBrake,
      recoilDampers: !this.recoilOn,
      mainGuns: this.mainGuns,
      sideGuns: this.sideGuns,
      tailGun: this.tailGun,
      bultDist: this.bultDist,
      bultSpeed: this.bultSpeed,
      destructoShield: this.destructoShield,
      repulsorShield: this.repulsorShield,
    };
  }

  setMagicWord(word) {
    const trimmed = String(word || '').slice(0, 12);
    this.config.magicWord = trimmed || 'UNREGISTERED';
    this.registered = validateMagicWord(this.config.magicWord);
    this.onPersist(this.config, this.highScores);
    return this.registered;
  }

  updateHighScoreName(rank1Based, name) {
    if (rank1Based < 1 || rank1Based > 4) return;
    this.highScores[rank1Based - 1] = {
      ...this.highScores[rank1Based - 1],
      name: String(name || '').slice(0, 16),
    };
    this.onPersist(this.config, this.highScores);
  }

  _setState(next) {
    if (this.state !== next) {
      this.state = next;
      this.onStateChange(next);
    }
  }

  // Main 55ms FSM tick (seg1:134c -> seg1:2b6d).
  stepTick() {
    this.tick++;
    switch (this.state) {
      case GameState.BOOT: {
        this._enterTitle();
        break;
      }

      case GameState.TITLE_FADE_IN: {
        this.fadeLevel = Math.min(FADE_STEPS, this.fadeLevel + this.fadeRate);
        this.fb.blitFull(this.assets.titlePixels);
        if (this.fadeLevel >= FADE_STEPS) {
          this._setState(GameState.TITLE);
        }
        break;
      }

      case GameState.TITLE: {
        this.fadeLevel = FADE_STEPS;
        this.fb.blitFull(this.assets.titlePixels);
        break;
      }

      case GameState.START_NEW_FADE_OUT: {
        this.fadeLevel = Math.max(0, this.fadeLevel - this.fadeRate);
        if (this.config.volumeControl) {
          this.onMusic({ type: 'fade', fade: this.fadeLevel / FADE_STEPS });
        }
        if (this.fadeLevel <= 0) {
          this.onMusic({ type: 'stop' });
          this._setupNewGame();
          this.onMusic({ type: 'play', track: 'battle', fade: 1 });
          this._setState(GameState.START_NEW_FADE_IN);
        }
        break;
      }

      case GameState.START_NEW_FADE_IN: {
        this.fadeLevel = Math.min(FADE_STEPS, this.fadeLevel + this.fadeRate);
        if (this.fadeLevel >= FADE_STEPS) {
          this.clearInput();
          this._setState(GameState.PLAYING);
        }
        break;
      }

      case GameState.LOAD_FADE_OUT: {
        this.fadeLevel = Math.max(0, this.fadeLevel - this.fadeRate);
        if (this.config.volumeControl) {
          this.onMusic({ type: 'fade', fade: this.fadeLevel / FADE_STEPS });
        }
        if (this.fadeLevel <= 0) {
          this.onMusic({ type: 'stop' });
          this._applyPendingLoad();
          this.onMusic({ type: 'play', track: 'battle', fade: 1 });
          this._setState(GameState.LOAD_FADE_IN);
        }
        break;
      }

      case GameState.LOAD_FADE_IN: {
        this.fadeLevel = Math.min(FADE_STEPS, this.fadeLevel + this.fadeRate);
        if (this.fadeLevel >= FADE_STEPS) {
          this.clearInput();
          this._setState(GameState.PLAYING);
        }
        break;
      }

      case GameState.PLAYING: {
        this._gameTick();
        break;
      }

      case GameState.PAUSED: {
        // Frozen playfield until any key (> 0x1f), Esc, F3, or mouse click (seg1:1595, 2d0f).
        break;
      }

      case GameState.NEXT_WAVE: {
        this._initWave(this.wave);
        this._setState(GameState.PLAYING);
        break;
      }

      case GameState.RESPAWN: {
        this._respawnShip();
        this.clearInput();
        this._setState(GameState.PLAYING);
        break;
      }

      case GameState.GAME_OVER_FADE_OUT: {
        this.fadeLevel = Math.max(0, this.fadeLevel - this.fadeRate);
        if (this.config.volumeControl) {
          this.onMusic({ type: 'fade', fade: this.fadeLevel / FADE_STEPS });
        }
        if (this.fadeLevel <= 0) {
          this._finishGameOver();
        }
        break;
      }

      case GameState.GAME_OVER_HISCORE: {
        // Waiting for High Score dialog close -> completeGameOverToTitle().
        break;
      }
    }
  }

  _enterTitle() {
    this._invalidateEpoch();
    this.fb.blitFull(this.assets.titlePixels);
    this.statusMessage = formatKeysStatusMessage(this.config.keys);
    this.currentSaveName = '';
    this.onMusic({ type: 'play', track: 'title', fade: 1 });
    if (this.instantTransitions) {
      this.fadeLevel = FADE_STEPS;
      this._setState(GameState.TITLE);
    } else {
      this.fadeLevel = 0;
      this._setState(GameState.TITLE_FADE_IN);
    }
  }

  _beginGameOver() {
    this._invalidateEpoch();
    if (this.instantTransitions) {
      this.fadeLevel = 0;
      this._finishGameOver();
    } else {
      this._setState(GameState.GAME_OVER_FADE_OUT);
    }
  }

  _finishGameOver() {
    this.onMusic({ type: 'stop' });
    this.fb.clear();
    this.setStatus(formatKeysStatusMessage(this.config.keys), true);
    const rank = this._checkAndInsertHighScore();
    this.lastHighScoreRank = rank;
    if (rank > 0) {
      this.onSfx('hiscore');
      this._setState(GameState.GAME_OVER_HISCORE);
      this.onHighScore(rank);
      // If headless (no modal opened by UI callback), continue directly to title.
      if (!this.modalOpen) {
        this._enterTitle();
      }
    } else {
      this._enterTitle();
    }
  }

  completeHighScoreToTitle() {
    if (this.state === GameState.GAME_OVER_HISCORE) {
      this._enterTitle();
    }
  }

  // Insert current score into top-4 sorted table if eligible (seg1:3560..365f).
  // Returns 1..4 rank if inserted, else 0.
  _checkAndInsertHighScore() {
    if (!this.scoreDirty || this.score <= 0) return 0;
    if (this.score < this.highScores[3].score) return 0;
    let rank = 4;
    while (rank > 1 && this.score >= this.highScores[rank - 2].score) {
      rank--;
    }
    const updated = this.highScores.map((e) => ({ ...e }));
    for (let i = 3; i >= rank; i--) {
      updated[i] = updated[i - 1];
    }
    updated[rank - 1] = {
      name: '',
      score: this.score,
      wave: Math.max(1, this.wave),
    };
    this.highScores = updated;
    this.onPersist(this.config, this.highScores);
    return rank;
  }

  _invalidateEpoch() {
    if (this._epoch) {
      abortEpochIncrementalBuild(this._epoch);
      if (this._epoch._inc) this._epoch._inc.aborted = false;
      this._epoch.active = false;
      this._epoch.dt = 0;
    }
  }

  _materializeEpoch() {
    if (this._epoch && this._epoch.active) {
      materializeAllEpochRocks(this._rockPool, this._epoch);
    }
  }

  _initEpochIfEligible() {
    const pool = this._rockPool;
    if (
      this._gpuEasyBridge?.isActive?.() ||
      pool.length < TEMPORAL_BUCKET_THRESHOLD ||
      pool.overflow !== null ||
      pool.hasUnboundedMotion ||
      pool.maxSize > 64
    ) {
      return false;
    }
    this._epoch = buildCpuEpochState(pool, this.fastRocks, this._epoch);
    return true;
  }

  _compactRocksIfNeeded(force = false) {
    const pool = this._rockPool;
    if (!pool.hasDead && pool.deadCount === 0) return;
    const willCompact = force || shouldCompactRocks(pool.deadCount, pool.length);
    if (!willCompact) return;
    this._materializeEpoch();
    pool.compact();
    this._rockGridValid = false;
  }

  _clearEntities() {
    this._invalidateEpoch();
    if (this._rockPool.capacity > 65536) {
      this._rockPool.shrinkTo(64);
      this._rockNext = new Int32Array(0);
    } else {
      this._rockPool.clear();
    }
    this._rockGridValid = false;
    this._rocksHasDead = false;
    this.aliens.length = 0;
    this.bullets.length = 0;
    this._thrustPool.clear();
    this._fireballPool.clear();
    this._shrapnelPool.clear();
    this._fireballTicksRemaining = 0;
    if (this._visualParticleSink) this._visualParticleSink.reset();
    this.bonuses.length = 0;
  }

  // ResetGame + InitWave(1) (seg1:2c26..2c76, 3668..373f; newgame.wav already played in state 7).
  _setupNewGame() {
    this._clearEntities();
    this._createShip(DEFAULTS.shipSpawnX, DEFAULTS.shipSpawnY);
    this.setEnergyMax(DEFAULTS.energyMax, DEFAULTS.energyMax, DEFAULTS.energyMax);
    this.resetEquipmentDefaults();
    this.ships = DEFAULTS.ships;
    this.wave = DEFAULTS.wave;
    this.setScore(0);
    this.scoreDirty = false;
    this.shotsFired = 0;
    this.shotsHit = 0;
    this.lastMarksmanship = 0;
    this.shipDead = false;
    this.gameOverPending = false;
    this.respawnEndTick = 0;
    this._initWave(this.wave);
    this.renderPlayfield();
  }

  // Load saved game record into live wave (seg1:2c26..2c76, seg3:3083..30d3).
  _applyPendingLoad() {
    const s = sanitizeSaveData(this.pendingLoadData);
    this.pendingLoadData = null;
    this._clearEntities();
    this._createShip(DEFAULTS.shipSpawnX, DEFAULTS.shipSpawnY);
    this.resetEquipmentDefaults();
    this.wave = s.wave;
    this.setScore(s.score);
    this.scoreDirty = s.score > 0;
    this.ships = s.ships;
    this.engMax = s.engMax;
    this.wpnMax = s.wpnMax;
    this.shlMax = s.shlMax;
    this.engCur = s.engCur;
    this.wpnCur = s.wpnCur;
    this.shlCur = s.shlCur;
    this.engRate = s.engRate;
    this.wpnRate = s.wpnRate;
    this.shlRate = s.shlRate;
    this.bultDist = s.bultDist;
    this.bultSpeed = s.bultSpeed;
    this.friction = s.friction;
    this.autoBrake = s.autoBrake;
    this.mainGuns = s.mainGuns;
    this.recoilOn = s.recoilOn;
    this.destructoShield = s.destructoShield;
    this.turboOn = s.turboRemaining > 0;
    this.turboEndTick = s.turboRemaining > 0 ? this.tick + s.turboRemaining : 0;
    this.sideGuns = s.sideGuns;
    this.tailGun = s.tailGun;
    this.repulsorShield = s.repulsorShield;
    this.shotsFired = 0;
    this.shotsHit = 0;
    this.shipDead = false;
    this.gameOverPending = false;
    this.respawnEndTick = this.tick + DEFAULTS.respawnBlinkTicks;
    this._initWave(this.wave);
    this.renderPlayfield();
  }

  // Create/reset Sparky at center (cx, cy) facing RIGHT (dir = 1) (seg2:1f1c).
  _createShip(cx, cy) {
    const half = DEFAULTS.shipSize * 0.5;
    const x = cx - half;
    const y = cy + half;
    this.ship = {
      kind: 'ship',
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx: 0,
      vy: 0,
      width: DEFAULTS.shipSize,
      height: DEFAULTS.shipSize,
      radius: DEFAULTS.shipRadius,
      mass: DEFAULTS.shipRadius,
      hasFriction: true,
      dir: 1,
      hp: 100,
      shieldOn: false,
      alive: true,
    };
  }

  // Respawn after death with 40-tick invulnerability blink (seg1:3adb..3b1a).
  _respawnShip() {
    this._createShip(DEFAULTS.shipSpawnX, DEFAULTS.shipSpawnY);
    this.shipDead = false;
    this.respawnEndTick = this.tick + DEFAULTS.respawnBlinkTicks;
  }

  // Initialize 100 depth-parallax stars (seg2:38a6).
  _initStars() {
    this.stars = [];
    for (let i = 0; i < STAR_COUNT; i++) {
      const z = this.randFloat();
      this.stars.push({
        x: this.randFloat() * VIRTUAL_WIDTH,
        y: this.randFloat() * VIRTUAL_HEIGHT,
        z,
        color: Math.round(z * 8) + 20, // palette indices 20..28 (greyscale ramp)
      });
    }
  }

  // Scroll starfield opposite Sparky's velocity scaled by depth z (seg2:39ab).
  _scrollStars(vx, vy) {
    if (!Number.isFinite(vx) || !Number.isFinite(vy) || (vx === 0 && vy === 0)) return;
    const svx = clampSpeed(vx, MAX_SHIP_SPEED);
    const svy = clampSpeed(vy, MAX_SHIP_SPEED);
    for (let i = 0; i < this.stars.length; i++) {
      const st = this.stars[i];
      const nx = st.x - svx * st.z;
      const ny = st.y + svy * st.z;
      st.x = ((nx % VIRTUAL_WIDTH) + VIRTUAL_WIDTH) % VIRTUAL_WIDTH;
      st.y = ((ny % VIRTUAL_HEIGHT) + VIRTUAL_HEIGHT) % VIRTUAL_HEIGHT;
    }
  }

  // Initialize wave N (seg1:3802..3ad8): stackable special waves 3/4/5/11 + marksmanship + rockset.
  _initWave(waveNum) {
    let msg = `WAVE ${waveNum}`;
    this.fastRocks = waveNum % 3 === 0;
    if (this.fastRocks) msg += '  [FAST ROCKS]  ';
    this.babyRocks = waveNum % 4 === 0;
    if (this.babyRocks) msg += '  [BABY ROCKS]  ';
    this.justMiners = waveNum % 5 === 0;
    if (this.justMiners) msg += '  [JUST MINERS]  ';
    this.bonusORama = waveNum % 11 === 0;
    if (this.bonusORama) msg += '  [BONUS-O-RAMA]  ';

    if (this.shotsFired > 0) {
      this.lastMarksmanship = Math.trunc((this.shotsHit * 100) / this.shotsFired);
      msg += `  (Marksmanship Rating = ${this.lastMarksmanship}%)`;
    }
    this.setStatus(msg);

    this._invalidateEpoch();
    this._rockPool.clear();
    this._rockGridValid = false;
    this._rocksHasDead = false;
    this.rockSetIndex = this.randInt(ROCKSET_COUNT);

    let count = Math.trunc(waveNum / 2) + 3;
    if (this.babyRocks) count *= 5;
    let reserveCount = count;
    if (count >= 500_000) {
      const withHeadroom = (Math.ceil(count * 1.15) + 16383) & ~16383;
      const maxCap = getMaxDenseRockCap();
      reserveCount = count <= maxCap ? Math.min(withHeadroom, maxCap) : count;
    }
    this._rockPool.reserve(reserveCount);
    if (count >= DENSE_WASM_SPAWN_THRESHOLD && (!this._hasCustomRng || count >= 2_000_000)) {
      const seed = (this.randInt(0x7fffffff) ^ Math.imul(waveNum | 0, 0x9e3779b9)) >>> 0;
      this._rockPool.spawnEdgeRocksBatch(count, seed, this.fastRocks, this.babyRocks);
    } else {
      for (let i = 0; i < count; i++) {
        this._spawnEdgeRockFast();
      }
    }

    this._initStars();
    this.shotsHit = 0;
    this.shotsFired = 0;
    this.alienPhaseActive = false;
    this.alienPhaseTicks = 0;
    this.shipDead = false;
  }

  // Spawn one initial wave asteroid on a random border edge (seg2:204c..219e).
  _spawnEdgeRockFast() {
    const size = this.babyRocks ? 24 : 64;
    let x;
    let y;
    if (this.randInt(2) === 0) {
      x = 32 - this.randFloat() * 64;
      y = this.randInt(VIRTUAL_HEIGHT);
    } else {
      x = this.randInt(VIRTUAL_WIDTH);
      y = 32 - this.randFloat() * 64;
    }
    let vx = this.randFloat() * 5 - 2.5;
    let vy = this.randFloat() * 5 - 2.5;
    if (this.fastRocks) {
      vx *= 2;
      vy *= 2;
    }
    const frame = this.randInt(DIR_COUNT) + 1;
    const spin = this.randInt(2) === 0 ? 1 : -1;
    this._rockPool.add(size, x, y, vx, vy, frame, spin, false);
  }

  _spawnRockIdx(size, x, y, vx, vy) {
    const tier = ROCK_TIERS[size];
    if (!tier) return -1;
    const frame = this.randInt(DIR_COUNT) + 1;
    const spin = this.randInt(2) === 0 ? 1 : -1;
    const idx = this._rockPool.add(size, x, y, vx, vy, frame, spin, false);
    if (idx !== -1 && this._epoch && this._epoch.active) {
      markEpochRockHot(this._epoch, idx, true);
    }
    return idx;
  }

  // Create rock entity (seg2:280b..2960).
  spawnRock(size, x, y, vx, vy) {
    const idx = this._spawnRockIdx(size, x, y, vx, vy);
    return idx === -1 ? null : this._rockPool.view(idx);
  }

  // Exact YAAC asymmetric asteroid split (seg2:2514..280a):
  //   64 -> 48(x,y,vx,vy) + 32(x+16,y-32,vx,-vy) + 24(x+40,y-16,-vx,vy)
  //   48 -> 32(x,y,vx,-vy) + 24(x+24,y-24,-vx,vy)
  //   32 -> 24(x,y,vx,vy)  + 24(x+8,y-8,-vx,-vy)
  //   24 -> none
  _splitRock(rock) {
    const { size, x, y, vx, vy } = rock;
    if (size === 32) {
      this.spawnRock(24, x, y, vx, vy);
      this.spawnRock(24, x + 8, y - 8, -vx, -vy);
    } else if (size === 48) {
      this.spawnRock(32, x, y, vx, -vy);
      this.spawnRock(24, x + 24, y - 24, -vx, vy);
    } else if (size === 64) {
      this.spawnRock(48, x, y, vx, vy);
      this.spawnRock(32, x + 16, y - 32, vx, -vy);
      this.spawnRock(24, x + 40, y - 16, -vx, vy);
    }
  }

  _materializeDeadEpochRockPos(pool, epoch, idx) {
    if (!epoch || !epoch.active || idx >= epoch.epochRockCount) return;
    const w = idx >>> 5;
    const bit = 1 << (idx & 31);
    if ((epoch.hotBits[w] & bit) !== 0) return;
    recordEpochIncrementalMutation(pool, epoch, idx);
    const p = pool.packed[idx];
    if (p >= 0 && epoch.dt > 0) {
      let sz;
      if (pool.overflow === null) {
        const sc = (p >>> 20) & 3;
        sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
      } else {
        sz = pool.getSize(idx);
      }
      pool.x[idx] = wrapCpuX(pool.x[idx] + pool.vx[idx] * epoch.dt);
      pool.y[idx] = wrapCpuY(pool.y[idx] - pool.vy[idx] * epoch.dt, sz);
    }
    epoch.hotBits[w] |= bit;
  }

  // Destroy rock with score (player bullet / Destructo shield) or without score (alien bullet / mine)
  // (seg2:21b3..24ff & seg3:1b0e..1e25).
  _destroyRock(rock, awardScore, impactSource = null) {
    if (rock.dead) return;
    if (this._epoch?.active && rock._idx >= 0) {
      recordEpochIncrementalMutation(this._rockPool, this._epoch, rock._idx);
    }
    rock.dead = true;
    if (impactSource) {
      rock.vx = (rock.vx + impactSource.vx) * 0.5;
      rock.vy = (rock.vy + impactSource.vy) * 0.5;
    }
    this._splitRock(rock);
    const tier = ROCK_TIERS[rock.size];
    if (awardScore) {
      this.addScore(tier.score);
    }
    const half = rock.size * 0.5;
    const sx = impactSource ? impactSource.x + 4 : rock.x + half;
    const sy = impactSource ? impactSource.y - 4 : rock.y - half;
    this._spawnShrapnel(sx, sy, tier.shrapnel, false);
    this._spawnFireball(rock.x + half, rock.y - half, rock.vx, rock.vy);
    this.onSfx('explode');
  }

  _destroyRocksBatch(indices, awardScore, outTierCounts = null) {
    const n = indices.length;
    if (n === 0) {
      if (outTierCounts !== null) outTierCounts[4] = 0;
      return 0;
    }
    const pool = this._rockPool;
    if (pool.overflow !== null) {
      let killed = 0;
      let c0 = 0;
      let c1 = 0;
      let c2 = 0;
      let c3 = 0;
      for (let k = 0; k < n; k++) {
        const idx = indices[k];
        if (pool.isDead(idx)) continue;
        const sz = pool.getSize(idx);
        if (sz === 24) c0++;
        else if (sz === 32) c1++;
        else if (sz === 48) c2++;
        else if (sz === 64) c3++;
        this._destroyRock(pool.scratchView(idx), awardScore, null);
        killed++;
      }
      if (outTierCounts !== null) {
        outTierCounts[0] = c0;
        outTierCounts[1] = c1;
        outTierCounts[2] = c2;
        outTierCounts[3] = c3;
        outTierCounts[4] = 1;
      }
      return killed;
    }

    const packed = pool.packed;
    if (this._batchKilledIdx.length < n) {
      let cap = this._batchKilledIdx.length || 256;
      while (cap < n) cap *= 2;
      this._batchKilledIdx = new Int32Array(cap);
    }
    const killedIdx = this._batchKilledIdx;
    let killed = 0;
    let splitsNeeded = 0;
    let c0 = 0;
    let c1 = 0;
    let c2 = 0;
    let c3 = 0;

    const epochIncActive = Boolean(this._epoch?.active && this._epoch._inc?.active && !this._epoch._inc.aborted);
    for (let k = 0; k < n; k++) {
      const idx = indices[k];
      const p = packed[idx];
      if (p < 0) continue;
      if (epochIncActive) recordEpochIncrementalMutation(pool, this._epoch, idx);
      packed[idx] = p | (1 << 31);
      killedIdx[killed++] = idx;
      const sc = (p >>> 20) & 3;
      if (sc === 0) {
        c0++;
      } else if (sc === 1) {
        c1++;
        splitsNeeded += 2;
      } else if (sc === 2) {
        c2++;
        splitsNeeded += 2;
      } else {
        c3++;
        splitsNeeded += 3;
      }
    }
    const totalScore = awardScore
      ? c0 * ROCK_TIERS[24].score +
        c1 * ROCK_TIERS[32].score +
        c2 * ROCK_TIERS[48].score +
        c3 * ROCK_TIERS[64].score
      : 0;

    if (outTierCounts !== null) {
      outTierCounts[0] = c0;
      outTierCounts[1] = c1;
      outTierCounts[2] = c2;
      outTierCounts[3] = c3;
      outTierCounts[4] = 1;
    }
    if (killed === 0) return 0;

    pool.deadCount += killed;
    pool.hasDead = true;
    this._rocksHasDead = true;

    const epoch = this._epoch && this._epoch.active ? this._epoch : null;
    const epCount = epoch !== null ? epoch.epochRockCount : 0;
    const dt = epoch !== null ? epoch.dt : 0;

    if (splitsNeeded === 0) {
      const xArr = pool.x;
      const yArr = pool.y;
      const vxArr = pool.vx;
      const vyArr = pool.vy;
      const hotBits = epoch !== null ? epoch.hotBits : null;
      const shrapnel24 = ROCK_TIERS[24].shrapnel;
      const shrapLimit = killed < 32 ? killed : 32;
      for (let k = 0; k < shrapLimit; k++) {
        const idx = killedIdx[k];
        let rx = xArr[idx];
        let ry = yArr[idx];
        const rvx = vxArr[idx];
        const rvy = vyArr[idx];
        if (hotBits !== null && idx < epCount) {
          const w = idx >>> 5;
          const bit = 1 << (idx & 31);
          if ((hotBits[w] & bit) === 0) {
            if (dt > 0) {
              rx = wrapCpuX(rx + rvx * dt);
              ry = wrapCpuY(ry - rvy * dt, 24);
              xArr[idx] = rx;
              yArr[idx] = ry;
            }
            hotBits[w] |= bit;
          }
        }
        this._spawnShrapnel(rx + 12, ry - 12, shrapnel24, false);
        this._spawnFireball(rx + 12, ry - 12, rvx, rvy);
      }
      if (hotBits !== null) {
        for (let k = shrapLimit; k < killed; k++) {
          const idx = killedIdx[k];
          if (idx < epCount) {
            hotBits[idx >>> 5] |= 1 << (idx & 31);
          }
        }
      }
      if (awardScore && totalScore > 0) this.addScore(totalScore);
      this.onSfx('explode');
      return killed;
    }

    const startWrite = pool.length;
    const endWrite = startWrite + splitsNeeded;
    pool._ensureCapacity(endWrite);
    if (epoch !== null) ensureEpochHotCapacity(epoch, endWrite);

    const xArr = pool.x;
    const yArr = pool.y;
    const vxArr = pool.vx;
    const vyArr = pool.vy;
    const afterPacked = pool.packed;
    const hotBits = epoch !== null ? epoch.hotBits : null;
    const hotList = epoch !== null ? epoch.hotList : null;
    let hWrite = hotList !== null ? hotList.length : 0;
    const syncHot = epoch !== null && epoch._hotSyncLen === hWrite;
    if (hotList !== null) hotList.length = hWrite + splitsNeeded;
    let wIdx = startWrite;

    const emitChild = (cSize, cSzCode, cx, cy, cvx, cvy) => {
      const frame = this.randInt(DIR_COUNT) + 1;
      const spin = this.randInt(2) === 0 ? 1 : -1;
      if (cSize > pool.maxSize) pool.maxSize = cSize;
      if (!(cvx >= -24 && cvx <= 24 && vyBoundsOk(cvy) && cx >= -64 && cx < 564 && cy >= -64 && cy < 528)) {
        pool.hasUnboundedMotion = true;
      }
      const cix = Math.round(cx);
      const ciy = Math.round(cy);
      xArr[wIdx] = cx;
      yArr[wIdx] = cy;
      vxArr[wIdx] = cvx;
      vyArr[wIdx] = cvy;
      if (
        cix >= -ROCK_PACK_BIAS &&
        cix <= 1023 - ROCK_PACK_BIAS &&
        ciy >= -ROCK_PACK_BIAS &&
        ciy <= 1023 - ROCK_PACK_BIAS
      ) {
        afterPacked[wIdx] =
          ((spin === -1 ? 0 : 2) << 27) |
          (((frame - 1) & 31) << 22) |
          (cSzCode << 20) |
          (((cix + ROCK_PACK_BIAS) & 1023) << 10) |
          ((ciy + ROCK_PACK_BIAS) & 1023);
      } else {
        afterPacked[wIdx] = 0;
        if (!pool.overflow) pool.overflow = new Map();
        pool.overflow.set(wIdx, {
          size: cSize,
          ix: cix,
          iy: ciy,
          frame,
          spin,
          dead: false,
        });
      }
      if (hotBits !== null) {
        hotBits[wIdx >>> 5] |= 1 << (wIdx & 31);
        hotList[hWrite++] = wIdx;
      }
      wIdx++;
    };
    function vyBoundsOk(v) { return v >= -24 && v <= 24; }

    for (let k = 0; k < killed; k++) {
      const idx = killedIdx[k];
      const sc = (afterPacked[idx] >>> 20) & 3;
      if (sc === 0 && k >= 32) {
        if (hotBits !== null && idx < epCount) {
          hotBits[idx >>> 5] |= 1 << (idx & 31);
        }
        continue;
      }
      const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
      let rx = xArr[idx];
      let ry = yArr[idx];
      const rvx = vxArr[idx];
      const rvy = vyArr[idx];
      if (hotBits !== null && idx < epCount) {
        const w = idx >>> 5;
        const bit = 1 << (idx & 31);
        if ((hotBits[w] & bit) === 0) {
          if (dt > 0) {
            rx = wrapCpuX(rx + rvx * dt);
            ry = wrapCpuY(ry - rvy * dt, sz);
            xArr[idx] = rx;
            yArr[idx] = ry;
          }
          hotBits[w] |= bit;
        }
      }
      if (sc === 1) {
        emitChild(24, 0, rx, ry, rvx, rvy);
        emitChild(24, 0, rx + 8, ry - 8, -rvx, -rvy);
      } else if (sc === 2) {
        emitChild(32, 1, rx, ry, rvx, -rvy);
        emitChild(24, 0, rx + 24, ry - 24, -rvx, rvy);
      } else if (sc === 3) {
        emitChild(48, 2, rx, ry, rvx, rvy);
        emitChild(32, 1, rx + 16, ry - 32, rvx, -rvy);
        emitChild(24, 0, rx + 40, ry - 16, -rvx, rvy);
      }
      if (k < 32) {
        const half = sz * 0.5;
        const shrapnel = ROCK_TIERS[sz].shrapnel;
        this._spawnShrapnel(rx + half, ry - half, shrapnel, false);
        this._spawnFireball(rx + half, ry - half, rvx, rvy);
      }
    }
    pool.length = endWrite;
    if (syncHot) epoch._hotSyncLen = hWrite;
    if (awardScore && totalScore > 0) this.addScore(totalScore);
    this.onSfx('explode');
    return killed;
  }

  // Spawn player bullet (BULTSET[1], seg2:2a6b).
  _spawnPlayerBullet(cx, cy, vx, vy) {
    const x = cx - 4;
    const y = cy + 4;
    this.bullets.push({
      kind: 'player_bullet',
      spriteIdx: 1,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx,
      vy,
      width: DEFAULTS.bulletSize,
      height: DEFAULTS.bulletSize,
      radius: DEFAULTS.bulletRadius,
      hasFriction: false,
      life: this.bultDist,
      dead: false,
    });
    this.shotsFired++;
  }

  // Spawn alien bullet (isMine=false -> BULTSET[2], life 16) or mine (isMine=true -> BULTSET[4], life 64) (seg2:2ba9).
  _spawnEnemyBullet(isMine, cx, cy, vx, vy) {
    const x = cx - 4;
    const y = cy + 4;
    this.bullets.push({
      kind: isMine ? 'mine' : 'enemy_bullet',
      spriteIdx: isMine ? 4 : 2,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx,
      vy,
      width: DEFAULTS.bulletSize,
      height: DEFAULTS.bulletSize,
      radius: DEFAULTS.bulletRadius,
      hasFriction: false,
      life: isMine ? DEFAULTS.alienMineLife : DEFAULTS.alienBulletLife,
      dead: false,
    });
  }

  // Spawn 2x2 thrust particle behind ship or alien (seg2:2d07).
  _spawnThrustParticle(cx, cy, vx, vy, dir) {
    if (!this.config.drawThrust) return;
    const posDir = wrapDir(dir + 15 + this.randInt(3));
    const px = cx + COS32[posDir] * 16;
    const py = cy - SIN32[posDir] * 16;
    const velDir = wrapDir(dir + 14 + this.randInt(5));
    const pvx = vx + COS32[velDir] * 3;
    const pvy = vy + SIN32[velDir] * 3;
    if (this._visualParticleSink?.active) {
      this._visualParticleSink.enqueue(
        'thrust', px, py, pvx, pvy, 1, DEFAULTS.particleFrames, DEFAULTS.particleSize
      );
      return;
    }
    this._thrustPool.add(
      px, py, pvx, pvy, DEFAULTS.particleSize, DEFAULTS.particleSize, 1, DEFAULTS.particleFrames, false
    );
  }

  // Spawn N 2x2 shrapnel particles (fast=false -> speed 0..6, fast=true -> speed 0..12) (seg2:2fb8/311e).
  _spawnShrapnel(cx, cy, count, fast = false) {
    if (!this.config.drawShrapnel) return;
    const maxSpeed = fast ? DEFAULTS.shrapnelFastSpeed : DEFAULTS.shrapnelSlowSpeed;
    const gpuSink = this._visualParticleSink?.active ? this._visualParticleSink : null;
    const ix = Math.round(cx);
    const iy = Math.round(cy);
    for (let i = 0; i < count; i++) {
      const d = this.randInt(DIR_COUNT) + 1;
      const spd = this.randFloat() * maxSpeed;
      const vx = COS32[d] * spd;
      const vy = SIN32[d] * spd;
      if (gpuSink) {
        gpuSink.enqueue('shrapnel', cx, cy, vx, vy, 1, DEFAULTS.particleFrames, DEFAULTS.particleSize);
      } else {
        this._shrapnelPool.add(
          cx, cy, vx, vy, DEFAULTS.particleSize, DEFAULTS.particleSize, 1, DEFAULTS.particleFrames, false, ix, iy
        );
      }
    }
  }

  // Spawn 12-frame 24x24 fireball explosion (seg2:3364).
  _spawnFireball(cx, cy, vx, vy) {
    if (!this.config.drawFireball) return;
    const x = cx - 12;
    const y = cy + 12;
    if (DEFAULTS.fireballFrames > this._fireballTicksRemaining) {
      this._fireballTicksRemaining = DEFAULTS.fireballFrames;
    }
    if (this._visualParticleSink?.active) {
      this._visualParticleSink.enqueue(
        'fireball', x, y, vx, vy, 1, DEFAULTS.fireballFrames, DEFAULTS.fireballSize
      );
      return;
    }
    this._fireballPool.add(
      x, y, vx, vy, DEFAULTS.fireballSize, DEFAULTS.fireballSize, 1, DEFAULTS.fireballFrames, false
    );
  }

  // Spawn red/green/blue diamond bonus (seg2:3734..3874).
  spawnBonus(bonusKind, x, y, vx, vy) {
    const life = Math.max(DEFAULTS.bonusMinLife, DEFAULTS.bonusBaseLife - this.wave);
    const anim = this.randInt(4);
    const bonus = {
      kind: 'bonus',
      bonusKind, // 0=ENGINE, 1=WEAPON, 2=SHIELD
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx,
      vy,
      width: DEFAULTS.bonusSize,
      height: DEFAULTS.bonusSize,
      radius: DEFAULTS.bonusRadius,
      hasFriction: false,
      anim, // 0..3 -> sprite = bonusKind*2 + (anim >> 1) + 1
      life,
      dead: false,
    };
    this.bonuses.push(bonus);
    return bonus;
  }

  // Spawn badguy on screen edge; overridden to MINER on [JUST MINERS] waves (seg2:348e..3733).
  spawnAlienOnEdge(alienKind) {
    let x;
    let y;
    if (this.randInt(2) === 0) {
      x = 16 - this.randFloat() * 32;
      y = this.randInt(VIRTUAL_HEIGHT);
    } else {
      x = this.randInt(VIRTUAL_WIDTH);
      y = 16 - this.randFloat() * 32;
    }
    const vx = this.randFloat() * 5 - 2.5;
    const vy = this.randFloat() * 5 - 2.5;
    const actualKind = this.justMiners ? AlienKind.MINER : alienKind;
    return this.spawnAlien(actualKind, x, y, vx, vy);
  }

  spawnAlien(alienKind, x, y, vx, vy) {
    const alien = {
      kind: 'alien',
      alienKind,
      x,
      y,
      ix: Math.round(x),
      iy: Math.round(y),
      vx,
      vy,
      width: DEFAULTS.alienSize,
      height: DEFAULTS.alienSize,
      radius: DEFAULTS.alienRadius,
      mass: DEFAULTS.alienRadius,
      hasFriction: true,
      dir: this.randInt(DIR_COUNT) + 1,
      hp: DEFAULTS.alienHp,
      thrustTicks: 0,
      dead: false,
    };
    this.aliens.push(alien);
    this.onSfx('alarm');
    return alien;
  }

  // Base TGameObj.Update (seg3:0006..0330): integrate velocity, wrap toroidally, apply friction.
  _stepMotion(obj) {
    if (obj.kind === 'ship') {
      obj.vx = clampSpeed(obj.vx, MAX_SHIP_SPEED);
      obj.vy = clampSpeed(obj.vy, MAX_SHIP_SPEED);
    } else if (obj.kind === 'rock' || obj.kind === 'alien') {
      obj.vx = clampSpeed(obj.vx, MAX_ENTITY_SPEED);
      obj.vy = clampSpeed(obj.vy, MAX_ENTITY_SPEED);
    } else {
      if (!Number.isFinite(obj.vx)) obj.vx = 0;
      if (!Number.isFinite(obj.vy)) obj.vy = 0;
    }
    if (!Number.isFinite(obj.x)) obj.x = 0;
    if (!Number.isFinite(obj.y)) obj.y = obj.height || 0;

    obj.x += obj.vx;
    obj.y -= obj.vy;
    wrapEntityToroidally(obj);

    if (obj.hasFriction) {
      const damp = 1 - this.friction;
      obj.vx *= damp;
      obj.vy *= damp;
    }
  }

  // Single gameplay tick (seg1:3b1b..3bce).
  _gameTick() {
    // 1. Update all entity lists in exact YAAC order (seg1:3e85..3eef):
    // Rocks -> Fireballs -> Shrapnel -> Thrust -> Bullets -> Aliens -> Bonuses -> Ship.
    this._updateRocks();
    if (this._visualParticleSink?.active) {
      this._visualParticleSink.onTickStep();
    } else {
      this._fireballPool.step(DEFAULTS.fireballFrames, this._stepMotionBound);
      this._shrapnelPool.step(DEFAULTS.particleFrames, this._stepMotionBound);
      this._thrustPool.step(DEFAULTS.particleFrames, this._stepMotionBound);
    }
    if (this._fireballTicksRemaining > 0) this._fireballTicksRemaining--;
    this._updateBullets(true);
    this._updateAliens();
    this._updateBonuses();
    this._updateShip();
    if (this._rocksHasDead) {
      this._rocksHasDead = false;
      this._rockGridValid = false;
      this._compactRocksIfNeeded(false);
    }

    // 2. Render frame in exact YAAC z-order (seg1:3ef0..3f84).
    if (this._skipRender) {
      this._needsRender = true;
    } else {
      this._needsRender = false;
      this.renderPlayfield();
    }

    // 3. Check escalating badguy spawns (seg1:3bcf..3e4c).
    this._checkAlienSpawns();

    const fireballsActive = this._fireballPool.length > 0 || this._fireballTicksRemaining > 0;
    // 4. Ship death -> respawn or game over after fireballs clear (seg1:3b81..3bcd).
    // Evaluated before wave-clear so simultaneous last-rock + death never skips a wave
    // or inflates `this.wave` on Game Over.
    if (this.shipDead && !fireballsActive) {
      if (this.ships <= 0) {
        this.gameOverPending = true;
      } else {
        this.ships--;
        this._setState(GameState.RESPAWN);
      }
    }
    if (this.gameOverPending && !fireballsActive) {
      this._beginGameOver();
      return;
    }

    // 5. Wave cleared when all rocks AND all fireballs are gone and ship is intact (seg1:3e4d..3e84).
    if (!this.shipDead && !this.gameOverPending && this._rockPool.aliveCount === 0 && !fireballsActive) {
      if (this._rockPool.length > 0) this._compactRocksIfNeeded(true);
      this.wave++;
      this.onSfx('endwave');
      this._setState(GameState.NEXT_WAVE);
    }
  }

  _ensureRockNextCapacity(count) {
    if (this._rockNext.length >= count) return false;
    let cap = Math.max(256, this._rockNext.length || 256);
    while (cap < count) {
      cap = cap < 65536 ? cap * 2 : Math.ceil(cap * 1.5);
    }
    const nextBuf = new Int32Array(cap);
    if (this._rockNext.length > 0) nextBuf.set(this._rockNext);
    this._rockNext = nextBuf;
    return true;
  }

  _markActiveCells(qx, qy, margin) {
    const mask = this._activeCellMask;
    const xMin = qx - margin;
    const xMax = qx + margin;
    const yMin = qy - margin;
    const yMax = qy + margin;
    const gx0 = xMin < 0 ? 0 : (xMin >= 512 ? 31 : ((xMin | 0) >> 4));
    const gx1 = xMax < 0 ? 0 : (xMax >= 512 ? 31 : ((xMax | 0) >> 4));
    const gy0 = yMin < 0 ? 0 : (yMin >= 416 ? 25 : ((yMin | 0) >> 4));
    const gy1 = yMax < 0 ? 0 : (yMax >= 416 ? 25 : ((yMax | 0) >> 4));
    const rowBits = ((-1 >>> (31 - (gx1 - gx0))) << gx0) >>> 0;
    for (let gy = gy0; gy <= gy1; gy++) {
      mask[gy] = (mask[gy] | rowBits) >>> 0;
    }
  }

  _collectShipRockHitsWasm(pool, rockCount, sx, sy, sr, gx0, gx1, gy0, gy1, hits) {
    const ws = pool._wasmScratch;
    if (!ws || pool.overflow !== null || pool.maxSize > 64 || !pool._wasmInst?.exports.scanActiveRockGrid || !isWasmSimdEnabled()) {
      return false;
    }
    const xArr = pool.x;
    const yArr = pool.y;
    const packed = pool.packed;
    const rowBits = ((-1 >>> (31 - (gx1 - gx0))) << gx0) >>> 0;
    ws.activeMask.fill(0);
    let ayMask = 0;
    for (let gy = gy0; gy <= gy1; gy++) {
      ws.activeMask[gy] = rowBits;
      ayMask |= 1 << (gy + 4);
    }
    const so = pool._wasmScratchOffsets;
    const o = pool._wasmOffsets;
    const pairs = ws.gridPairs;
    const visMeta = ws.visMeta;
    const scanFn = pool.isDenseF32
      ? pool._wasmInst.exports.scanActiveRockGridF32
      : pool._wasmInst.exports.scanActiveRockGrid;
    let cursor = rockCount - 1;
    let multiChunk = false;
    while (cursor >= 0) {
      const nHits = scanFn(
        o.packed, o.x, o.y, cursor, rowBits >>> 0, ayMask >>> 0, so.activeMask, so.gridPairs, WASM_GRID_PAIR_CAP, so.visMeta
      );
      cursor = visMeta[0];
      if (cursor >= 0) multiChunk = true;
      for (let k = nHits - 1; k >= 0; k--) {
        const j = pairs[k * 2];
        if (packed[j] >= 0) {
          const sz = unpackRockSize(packed[j]);
          const dx = sx - (xArr[j] + sz * 0.5);
          const dy = sy - (yArr[j] - sz * 0.5);
          const r = sr + rockRadius(sz);
          if (dx * dx + dy * dy < r * r) hits.push(j);
        }
      }
    }
    if (multiChunk && hits.length > 1) hits.sort((a, b) => a - b);
    return true;
  }

  _buildRockGrid(count, useActiveMask = false) {
    this._rockGridHead.fill(-1);
    if (this._rockNext.length < count) {
      let cap = Math.max(256, this._rockNext.length || 256);
      while (cap < count) {
        cap = cap < 65536 ? cap * 2 : Math.ceil(cap * 1.5);
      }
      this._rockNext = new Int32Array(cap);
    }
    const head = this._rockGridHead;
    const next = this._rockNext;
    const pool = this._rockPool;
    const xArr = pool.x;
    const yArr = pool.y;
    const packed = pool.packed;

    if (useActiveMask && pool.overflow === null && pool.maxSize <= 64) {
      const activeMask = this._activeCellMask;
      let activeXMask = 0;
      let activeYMask = 0;
      for (let gy = 0; gy < ROCK_GRID_ROWS; gy++) {
        const rowM = activeMask[gy];
        if (rowM !== 0) {
          activeXMask |= rowM;
          activeYMask |= 1 << (gy + 4);
        }
      }
      activeXMask >>>= 0;
      activeYMask >>>= 0;
      if (activeXMask !== 0) {
        const ws = pool._wasmScratch;
        if (ws && pool._wasmInst && pool._wasmInst.exports.scanActiveRockGrid && isWasmSimdEnabled()) {
          ws.activeMask.set(activeMask);
          const so = pool._wasmScratchOffsets;
          const o = pool._wasmOffsets;
          const pairs = ws.gridPairs;
          const visMeta = ws.visMeta;
          const scanFn = pool.isDenseF32
            ? pool._wasmInst.exports.scanActiveRockGridF32
            : pool._wasmInst.exports.scanActiveRockGrid;
          let cursor = count - 1;
          while (cursor >= 0) {
            const hits = scanFn(
              o.packed, o.x, o.y, cursor, activeXMask, activeYMask, so.activeMask, so.gridPairs, WASM_GRID_PAIR_CAP, so.visMeta
            );
            cursor = visMeta[0];
            for (let k = 0; k < hits; k++) {
              const j = pairs[k * 2];
              const cell = pairs[k * 2 + 1];
              next[j] = head[cell];
              head[cell] = j;
            }
          }
          this._rockGridValid = true;
          this._rockGridCount = count;
          this._rockGridMaxR = 28;
          this._rockGridHasActiveMask = true;
          this._rockGridActiveMask.set(activeMask);
          return;
        }
        for (let j = count - 1; j >= 0; j--) {
          const p = packed[j];
          if (p < 0) continue;
          const ix128 = (p >>> 10) & 1023;
          if (ix128 >= 128 && ix128 < 640 && (((activeXMask >>> ((ix128 - 128) >> 4)) & 7) === 0)) continue;
          const iy128 = p & 1023;
          if (iy128 >= 128 && iy128 < 640 && (((activeYMask >>> ((iy128 - 128) >> 4)) & 31) === 0)) continue;
          const sc = (p >>> 20) & 3;
          const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
          const cx = xArr[j] + sz * 0.5;
          const cy = yArr[j] - sz * 0.5;
          const gx = cx < 0 ? 0 : (cx >= 512 ? 31 : ((cx | 0) >> 4));
          const gy = cy < 0 ? 0 : (cy >= 416 ? 25 : ((cy | 0) >> 4));
          if (((activeMask[gy] >>> gx) & 1) === 0) continue;
          const cell = gy * ROCK_GRID_COLS + gx;
          next[j] = head[cell];
          head[cell] = j;
        }
      }
      this._rockGridValid = true;
      this._rockGridCount = count;
      this._rockGridMaxR = 28;
      this._rockGridHasActiveMask = true;
      this._rockGridActiveMask.set(activeMask);
      return;
    }

    let maxR = 0;
    if (pool.overflow === null) {
      for (let j = count - 1; j >= 0; j--) {
        const p = packed[j];
        if (p < 0) continue;
        const sc = (p >>> 20) & 3;
        const sz = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
        const rad = sc === 3 ? 28 : (sc === 2 ? 21 : (sc === 1 ? 14 : 11));
        if (rad > maxR) maxR = rad;
        const cx = xArr[j] + sz * 0.5;
        const cy = yArr[j] - sz * 0.5;
        const gx = cx < 0 ? 0 : (cx >= 512 ? 31 : ((cx | 0) >> 4));
        const gy = cy < 0 ? 0 : (cy >= 416 ? 25 : ((cy | 0) >> 4));
        const cell = gy * ROCK_GRID_COLS + gx;
        next[j] = head[cell];
        head[cell] = j;
      }
    } else {
      for (let j = count - 1; j >= 0; j--) {
        if (pool.isDead(j)) continue;
        const sz = pool.getSize(j);
        const rad = rockRadius(sz);
        if (rad > maxR) maxR = rad;
        const cx = xArr[j] + sz * 0.5;
        const cy = yArr[j] - sz * 0.5;
        const gx = cx < 0 ? 0 : (cx >= 512 ? 31 : ((cx | 0) >> 4));
        const gy = cy < 0 ? 0 : (cy >= 416 ? 25 : ((cy | 0) >> 4));
        const cell = gy * ROCK_GRID_COLS + gx;
        next[j] = head[cell];
        head[cell] = j;
      }
    }
    this._rockGridValid = true;
    this._rockGridCount = count;
    this._rockGridMaxR = maxR;
    this._rockGridHasActiveMask = false;
  }

  _appendRocksToGrid(startIdx, endIdx) {
    this._ensureRockNextCapacity(endIdx);
    const head = this._rockGridHead;
    const next = this._rockNext;
    const pool = this._rockPool;
    const xArr = pool.x;
    const yArr = pool.y;
    let maxR = this._rockGridMaxR;
    for (let j = endIdx - 1; j >= startIdx; j--) {
      if (pool.isDead(j)) continue;
      const sz = pool.getSize(j);
      const rad = rockRadius(sz);
      if (rad > maxR) maxR = rad;
      const cx = xArr[j] + sz * 0.5;
      const cy = yArr[j] - sz * 0.5;
      const gx = cx < 0 ? 0 : (cx >= 512 ? 31 : ((cx | 0) >> 4));
      const gy = cy < 0 ? 0 : (cy >= 416 ? 25 : ((cy | 0) >> 4));
      const cell = gy * ROCK_GRID_COLS + gx;
      next[j] = head[cell];
      head[cell] = j;
    }
    this._rockGridMaxR = maxR;
    this._rockGridCount = endIdx;
  }

  _findFirstHitRockIdx(ent, useGrid, indexedCount) {
    const pool = this._rockPool;
    const qx = ent.x + ent.width * 0.5;
    const qy = ent.y - ent.height * 0.5;
    const entR = ent.radius;
    const outermost = Boolean(this._easyOutermostFirst);
    if (this._epoch && this._epoch.active) {
      return queryEpochFirstHit(pool, this._epoch, this._epoch.dt, qx, qy, entR, outermost);
    }
    const len = pool.length;
    const xArr = pool.x;
    const yArr = pool.y;
    const packed = pool.packed;
    const noOverflow = pool.overflow === null;

    if (!useGrid) {
      if (outermost) {
        for (let j = len - 1; j >= 0; j--) {
          if (noOverflow ? packed[j] < 0 : pool.isDead(j)) continue;
          const sz = noOverflow ? unpackRockSize(packed[j]) : pool.getSize(j);
          const dx = qx - (xArr[j] + sz * 0.5);
          const dy = qy - (yArr[j] - sz * 0.5);
          const r = entR + rockRadius(sz);
          if (dx * dx + dy * dy < r * r) return j;
        }
      } else {
        for (let j = 0; j < len; j++) {
          if (noOverflow ? packed[j] < 0 : pool.isDead(j)) continue;
          const sz = noOverflow ? unpackRockSize(packed[j]) : pool.getSize(j);
          const dx = qx - (xArr[j] + sz * 0.5);
          const dy = qy - (yArr[j] - sz * 0.5);
          const r = entR + rockRadius(sz);
          if (dx * dx + dy * dy < r * r) return j;
        }
      }
      return -1;
    }
    if (outermost) {
      for (let j = len - 1; j >= indexedCount; j--) {
        if (noOverflow ? packed[j] < 0 : pool.isDead(j)) continue;
        const sz = noOverflow ? unpackRockSize(packed[j]) : pool.getSize(j);
        const dx = qx - (xArr[j] + sz * 0.5);
        const dy = qy - (yArr[j] - sz * 0.5);
        const r = entR + rockRadius(sz);
        if (dx * dx + dy * dy < r * r) return j;
      }
    }
    const head = this._rockGridHead;
    const next = this._rockNext;
    const margin = this._rockGridMaxR + entR + 1;
    const xMin = qx - margin;
    const xMax = qx + margin;
    const yMin = qy - margin;
    const yMax = qy + margin;
    const gx0 = xMin < 0 ? 0 : (xMin >= 512 ? 31 : ((xMin | 0) >> 4));
    const gx1 = xMax < 0 ? 0 : (xMax >= 512 ? 31 : ((xMax | 0) >> 4));
    const gy0 = yMin < 0 ? 0 : (yMin >= 416 ? 25 : ((yMin | 0) >> 4));
    const gy1 = yMax < 0 ? 0 : (yMax >= 416 ? 25 : ((yMax | 0) >> 4));
    if (this._rockGridHasActiveMask) {
      const rowBits = ((-1 >>> (31 - (gx1 - gx0))) << gx0) >>> 0;
      const covered = this._rockGridActiveMask;
      let allCovered = true;
      for (let gy = gy0; gy <= gy1; gy++) {
        if (((covered[gy] & rowBits) >>> 0) !== rowBits) {
          allCovered = false;
          break;
        }
      }
      if (!allCovered) this._buildRockGrid(indexedCount, false);
    }

    if (outermost) {
      let bestIdx = -1;
      for (let gy = gy0; gy <= gy1; gy++) {
        const rowBase = gy * ROCK_GRID_COLS;
        for (let gx = gx0; gx <= gx1; gx++) {
          let j = head[rowBase + gx];
          while (j !== -1) {
            if (j > bestIdx && (noOverflow ? packed[j] >= 0 : !pool.isDead(j))) {
              const sz = noOverflow ? unpackRockSize(packed[j]) : pool.getSize(j);
              const dx = qx - (xArr[j] + sz * 0.5);
              const dy = qy - (yArr[j] - sz * 0.5);
              const r = entR + rockRadius(sz);
              if (dx * dx + dy * dy < r * r) {
                bestIdx = j;
              }
            }
            j = next[j];
          }
        }
      }
      return bestIdx;
    }

    let bestIdx = indexedCount;
    let found = false;
    for (let gy = gy0; gy <= gy1; gy++) {
      const rowBase = gy * ROCK_GRID_COLS;
      for (let gx = gx0; gx <= gx1; gx++) {
        let j = head[rowBase + gx];
        while (j !== -1 && j < bestIdx) {
          if (noOverflow ? packed[j] >= 0 : !pool.isDead(j)) {
            const sz = noOverflow ? unpackRockSize(packed[j]) : pool.getSize(j);
            const dx = qx - (xArr[j] + sz * 0.5);
            const dy = qy - (yArr[j] - sz * 0.5);
            const r = entR + rockRadius(sz);
            if (dx * dx + dy * dy < r * r) {
              bestIdx = j;
              found = true;
              break;
            }
          }
          j = next[j];
        }
      }
    }
    if (found) return bestIdx;
    for (let j = indexedCount; j < len; j++) {
      if (noOverflow ? packed[j] < 0 : pool.isDead(j)) continue;
      const sz = noOverflow ? unpackRockSize(packed[j]) : pool.getSize(j);
      const dx = qx - (xArr[j] + sz * 0.5);
      const dy = qy - (yArr[j] - sz * 0.5);
      const r = entR + rockRadius(sz);
      if (dx * dx + dy * dy < r * r) return j;
    }
    return -1;
  }

  _findFirstHitRock(ent, useGrid, indexedCount) {
    const idx = this._findFirstHitRockIdx(ent, useGrid, indexedCount);
    return idx === -1 ? null : this._rockPool.view(idx);
  }

  _updateRocks() {
    const pool = this._rockPool;
    if (this._epoch && this._epoch.active) {
      if (
        this._gpuEasyBridge?.isActive?.() ||
        pool.overflow !== null ||
        pool.hasUnboundedMotion ||
        pool.maxSize > 64 ||
        pool.length < TEMPORAL_BUCKET_THRESHOLD ||
        this._epoch.fastRocks !== Boolean(this.fastRocks)
      ) {
        this._materializeEpoch();
      } else if (this._epoch.dt >= this._epoch.horizon) {
        if (!tryFlipIncrementalEpoch(pool, this._epoch, this.fastRocks)) {
          this._materializeEpoch();
        }
      }
    }
    if ((!this._epoch || !this._epoch.active)) {
      if (shouldCompactRocks(pool.deadCount, pool.length)) {
        pool.compact();
        this._rockGridValid = false;
      }
      this._initEpochIfEligible();
    }
    if (this._epoch && this._epoch.active) {
      const epoch = this._epoch;
      epoch.dt++;
      let anyDead = false;
      if (
        epoch.useWasmTile32 &&
        pool.overflow === null &&
        !pool.hasUnboundedMotion &&
        syncEpochTile32Wasm(pool, epoch)
      ) {
        const hotInCount = epoch._hotInCount;
        if (hotInCount > 0) {
          const hotIn = pool._wasmEpoch.hotInEpoch;
          for (let k = 0; k < hotInCount; k++) {
            if (stepSingleCpuRock(pool, hotIn[k])) anyDead = true;
          }
        }
        const epCount = epoch.epochRockCount;
        const tailLen = pool.length - epCount;
        if (tailLen > 0) {
          const o = pool._wasmOffsets;
          const epOff = epCount * (pool.isDenseF32 ? 4 : 8);
          const stepFn = pool.isDenseF32
            ? pool._wasmInst.exports.stepRocksSimdF32
            : pool._wasmInst.exports.stepRocksSimd;
          if (
            stepFn(
              o.x + epOff, o.y + epOff, o.vx + epOff, o.vy + epOff, o.packed + epCount * 4, tailLen
            ) !== 0
          ) {
            anyDead = true;
          }
        }
      } else {
        const hotList = epoch.hotList;
        for (let k = 0; k < hotList.length; k++) {
          if (stepSingleCpuRock(pool, hotList[k])) anyDead = true;
        }
      }
      this._rockGridValid = false;
      if (anyDead) this._compactRocksIfNeeded(false);
      stepEpochIncrementalBuild(pool, epoch, this.fastRocks);
      return;
    }

    const xArr = pool.x;
    const yArr = pool.y;
    const vxArr = pool.vx;
    const vyArr = pool.vy;
    const packed = pool.packed;

    const len = pool.length;
    let anyDead = false;
    if (pool.overflow === null && !pool.hasUnboundedMotion) {
      if (len === 0) {
        anyDead = false;
      } else if (pool._wasmInst && isWasmSimdEnabled()) {
        const o = pool._wasmOffsets;
        const stepFn = pool.isDenseF32
          ? pool._wasmInst.exports.stepRocksSimdF32
          : pool._wasmInst.exports.stepRocksSimd;
        anyDead = stepFn(o.x, o.y, o.vx, o.vy, o.packed, len) !== 0;
      } else {
        anyDead = stepRocksSoAFast(xArr, yArr, vxArr, vyArr, packed, len);
      }
    } else if (pool.overflow === null) {
      for (let i = 0; i < len; i++) {
        const p = packed[i];
        if (p < 0) {
          anyDead = true;
          continue;
        }
        let vx = vxArr[i];
        let vy = vyArr[i];
        let x = xArr[i];
        let y = yArr[i];
        if (
          vx >= -MAX_ENTITY_SPEED &&
          vx <= MAX_ENTITY_SPEED &&
          vy >= -MAX_ENTITY_SPEED &&
          vy <= MAX_ENTITY_SPEED &&
          x >= -64 &&
          x < 564 &&
          y >= -64 &&
          y < 528
        ) {
          x += vx;
          y -= vy;
          let ix = Math.round(x);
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
          xArr[i] = x;

          const sc = (p >>> 20) & 3;
          const h = sc === 0 ? 24 : (sc === 1 ? 32 : (sc === 2 ? 48 : 64));
          let iy = Math.round(y);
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
          yArr[i] = y;
          let f = ((p >>> 22) & 31) + (((p >>> 27) & 3) - 1);
          if (f >= DIR_COUNT) f = 0;
          else if (f < 0) f = DIR_COUNT - 1;
          packed[i] = (p & 0xf8300000) | (f << 22) | ((ix + ROCK_PACK_BIAS) << 10) | (iy + ROCK_PACK_BIAS);
        } else {
          const view = pool.scratchView(i);
          this._stepMotion(view);
          view.frame = wrapDir(view.frame + view.spin);
        }
      }
    } else {
      for (let i = 0; i < len; i++) {
        if (pool.isDead(i)) {
          anyDead = true;
          continue;
        }
        const view = pool.scratchView(i);
        this._stepMotion(view);
        view.frame = wrapDir(view.frame + view.spin);
      }
    }
    this._rockGridValid = false;
    if (anyDead) this._compactRocksIfNeeded(false);
  }

  _updateBullets(deferCompact = false) {
    const bulletCount = this.bullets.length;
    if (bulletCount === 0) {
      if (!deferCompact && this._rocksHasDead) {
        this._rocksHasDead = false;
        this._rockGridValid = false;
        this._compactRocksIfNeeded(false);
      }
      return;
    }
    for (let i = 0; i < bulletCount; i++) {
      const b = this.bullets[i];
      if (!b.dead) this._stepMotion(b);
    }
    const pool = this._rockPool;
    const initialRockCount = pool.length;
    const epochActive = Boolean(this._epoch && this._epoch.active);
    const useGrid = !epochActive && initialRockCount >= ROCK_GRID_THRESHOLD;
    if (useGrid) {
      if (pool.overflow === null && pool.maxSize <= 64) {
        this._activeCellMask.fill(0);
        for (let i = 0; i < bulletCount; i++) {
          const b = this.bullets[i];
          if (b.dead) continue;
          const qx = b.x + b.width * 0.5;
          const qy = b.y - b.height * 0.5;
          const margin = 28 + b.radius + 1;
          this._markActiveCells(qx, qy, margin);
        }
        if (this.ship && this.ship.alive && this.tick > this.respawnEndTick) {
          const s = this.ship;
          const sx = s.x + s.width * 0.5;
          const sy = s.y - s.height * 0.5;
          const margin = 28 + s.radius + MAX_SHIP_SPEED + 2;
          this._markActiveCells(sx, sy, margin);
          const wrapDx = s.x < 64 ? VIRTUAL_WIDTH : (s.x > VIRTUAL_WIDTH - 64 ? -VIRTUAL_WIDTH : 0);
          const wrapDy = s.y < 64 + s.height ? VIRTUAL_HEIGHT : (s.y > VIRTUAL_HEIGHT - 64 ? -VIRTUAL_HEIGHT : 0);
          if (wrapDx !== 0) this._markActiveCells(sx + wrapDx, sy, margin);
          if (wrapDy !== 0) this._markActiveCells(sx, sy + wrapDy, margin);
          if (wrapDx !== 0 && wrapDy !== 0) this._markActiveCells(sx + wrapDx, sy + wrapDy, margin);
        }
        this._buildRockGrid(initialRockCount, true);
      } else {
        this._buildRockGrid(initialRockCount, false);
      }
    }
    let rocksKilled = false;

    for (let i = 0; i < bulletCount; i++) {
      const b = this.bullets[i];
      if (b.dead) continue;

      if (b.kind === 'player_bullet') {
        // Player bullet vs rocks (seg3:176e..18ea).
        const rIdx = this._findFirstHitRockIdx(b, useGrid, initialRockCount);
        if (rIdx !== -1) {
          if (epochActive) this._materializeDeadEpochRockPos(pool, this._epoch, rIdx);
          b.life = 0;
          const postVx = (pool.vx[rIdx] + b.vx) * 0.5;
          const postVy = (pool.vy[rIdx] + b.vy) * 0.5;
          if (this.randInt(this.wave + 10) <= 1 || this.bonusORama) {
            this.spawnBonus(this.randInt(3), pool.x[rIdx], pool.y[rIdx], postVx, postVy);
          }
          this._destroyRock(pool.scratchView(rIdx), true, b);
          this.shotsHit++;
          rocksKilled = true;
        }
        // Player bullet vs badguys (seg3:18f0..19b5).
        if (b.life > 0) {
          for (let j = 0; j < this.aliens.length; j++) {
            const a = this.aliens[j];
            if (a.dead || a.hp <= 0 || !circlesOverlap(b, a)) continue;
            a.hp = 0;
            b.life = 0;
            this._spawnShrapnel(b.x + 4, b.y - 4, DEFAULTS.alienShrapnel, false);
            this.shotsHit++;
            break;
          }
        }
      } else {
        // Enemy bullet / mine vs rocks: splits & explodes without score (seg3:1a1f..1e37).
        const rIdx = this._findFirstHitRockIdx(b, useGrid, initialRockCount);
        if (rIdx !== -1) {
          if (epochActive) this._materializeDeadEpochRockPos(pool, this._epoch, rIdx);
          b.life = 0;
          this._destroyRock(pool.scratchView(rIdx), false, b);
          rocksKilled = true;
        }
        // Enemy bullet / mine vs unshielded, non-invulnerable Sparky (seg3:1e38..1e95).
        if (
          b.life > 0 &&
          this.ship &&
          this.ship.alive &&
          this.tick > this.respawnEndTick &&
          !this.ship.shieldOn &&
          circlesOverlap(b, this.ship)
        ) {
          this.ship.hp = 0;
          b.life = 0;
        }
      }

      b.life--;
      if (b.life <= 0) b.dead = true;
    }
    this._compact(this.bullets);
    if (rocksKilled) {
      if (deferCompact) {
        this._rocksHasDead = true;
      } else {
        this._rocksHasDead = false;
        this._rockGridValid = false;
        this._compactRocksIfNeeded(false);
      }
    }
  }

  // Badguy AI updates for WIMPY, HEFTY, and MINER (seg3:204c..2aa8).
  _updateAliens() {
    for (let i = 0; i < this.aliens.length; i++) {
      const a = this.aliens[i];
      if (a.dead) continue;
      this._stepMotion(a);

      if (a.hp <= 0) {
        this.addScore(ALIEN_SCORES[a.alienKind] || 1000);
        this._spawnFireball(a.x + 16, a.y - 16, a.vx, a.vy);
        this.onSfx('explode');
        a.dead = true;
        continue;
      }

      const ship = this.ship;
      const target = ship || a;
      if (a.alienKind === AlienKind.WIMPY) {
        this._updateWimpy(a, target);
      } else if (a.alienKind === AlienKind.HEFTY) {
        this._updateHefty(a, target);
      } else {
        this._updateMiner(a, target);
      }
    }
    this._compact(this.aliens);
  }

  _alienThrust(a) {
    a.vx += COS32[a.dir];
    a.vy += SIN32[a.dir];
    this._spawnThrustParticle(a.x + 16, a.y - 16, a.vx, a.vy, a.dir);
  }

  // Badguy #1 "WIMPY" (1000 pts, seg3:204c..23ec): timid burst thruster & short-range shooter.
  _updateWimpy(a, ship) {
    let baseBurst = 2;
    if (this.wave >= 4) baseBurst = 3;
    if (this.wave >= 23) baseBurst = 4;
    if (this.wave >= 63) baseBurst = 5;
    if (this.randInt(3) === 0 && a.thrustTicks === 0) {
      a.thrustTicks = baseBurst + this.randInt(5);
    }
    if (a.thrustTicks > 0) {
      this._alienThrust(a);
      a.thrustTicks--;
    }

    const jitter = this.randInt(3) - 1;
    const targetDir = wrapDir(directionToward(a, ship) + jitter);
    if (targetDir !== a.dir && entityDistance(a, ship) > 80) {
      a.dir = stepDirToward(a.dir, targetDir);
    }

    // Unwrapped Abs(Dir - TargetDir) matches YAAC.EXE seg3:2202..2217 verbatim (no mod-32 wrap).
    const diff = Math.abs(a.dir - targetDir);
    let fireOdds = 4;
    if (this.wave >= 6) fireOdds = 3;
    if (this.wave >= 47) fireOdds = 2;
    if (
      ship.alive &&
      isWithinRange(a, ship, this.wave + 120) &&
      diff < 5 &&
      this.randInt(fireOdds) === 0
    ) {
      const cx = a.x + 16 + COS32[a.dir] * 20;
      const cy = a.y - 16 - SIN32[a.dir] * 20;
      const vx = a.vx + COS32[a.dir] * DEFAULTS.alienBulletSpeed;
      const vy = a.vy + SIN32[a.dir] * DEFAULTS.alienBulletSpeed;
      this._spawnEnemyBullet(false, cx, cy, vx, vy);
    }
  }

  // Badguy #2 "HEFTY" (2000 pts, seg3:23fb..2783): fast 2-step turn, double-thrust charger & gunner.
  _updateHefty(a, ship) {
    const targetDir = directionToward(a, ship);
    // Unwrapped Abs(Dir - TargetDir) before 2-step turn matches seg3:24d2..2511 verbatim.
    const diff = Math.abs(a.dir - targetDir);
    if (targetDir !== a.dir) a.dir = stepDirToward(a.dir, targetDir);
    if (targetDir !== a.dir) a.dir = stepDirToward(a.dir, targetDir);

    let baseBurst = 3;
    if (this.wave >= 7) baseBurst = 4;
    if (this.wave >= 13) baseBurst = 5;
    if (this.wave >= 19) baseBurst = 6;
    if (this.wave >= 31) baseBurst = 7;
    if (this.wave >= 55) baseBurst = 8;
    if (this.randInt(2) === 0 && a.thrustTicks === 0) {
      a.thrustTicks = baseBurst + this.randInt(5);
    }
    if (a.thrustTicks > 0 && diff < 7) {
      this._alienThrust(a);
      if (diff < 3) this._alienThrust(a);
      a.thrustTicks--;
    }

    let fireOdds = 4;
    if (this.wave >= 8) fireOdds = 3;
    if (this.wave >= 13) fireOdds = 2;
    if (this.wave >= 50) fireOdds = 1;
    if (
      ship.alive &&
      isWithinRange(a, ship, this.wave + 100) &&
      this.randInt(fireOdds) === 0
    ) {
      const cx = a.x + 16 + COS32[a.dir] * 20;
      const cy = a.y - 16 - SIN32[a.dir] * 20;
      const vx = a.vx + COS32[a.dir] * DEFAULTS.alienBulletSpeed;
      const vy = a.vy + SIN32[a.dir] * DEFAULTS.alienBulletSpeed;
      this._spawnEnemyBullet(false, cx, cy, vx, vy);
    }
  }

  // Badguy #3 "MINER" (1500 pts, seg3:2792..2aa8): relentless stalker scattering fiery mines.
  _updateMiner(a, ship) {
    const targetDir = directionToward(a, ship);
    // Unwrapped Abs(Dir - TargetDir) and `> 3` turn gate (`cmp 3; jle`) match seg3:2869..2885 verbatim.
    const diff = Math.abs(a.dir - targetDir);
    if (diff > 3) {
      a.dir = stepDirToward(a.dir, targetDir);
    }

    let baseBurst = 4;
    if (this.wave >= 9) baseBurst = 5;
    if (this.wave >= 15) baseBurst = 6;
    if (this.wave >= 19) baseBurst = 7;
    if (this.wave >= 23) baseBurst = 8;
    if (this.wave >= 37) baseBurst = 9;
    if (this.randInt(2) === 0 && a.thrustTicks === 0) {
      a.thrustTicks = baseBurst + this.randInt(5);
    }
    if (a.thrustTicks > 0 && diff < 7) {
      this._alienThrust(a);
      a.thrustTicks--;
    }

    let mineOdds = 7;
    if (this.wave >= 11) mineOdds = 6;
    if (this.wave >= 15) mineOdds = 5;
    if (this.wave >= 20) mineOdds = 4;
    if (this.wave >= 27) mineOdds = 3;
    if (this.wave >= 41) mineOdds = 2;
    if (this.randInt(mineOdds) === 0) {
      const rearDir = wrapDir(a.dir + 16);
      const cx = a.x + 16 + COS32[rearDir] * 10;
      const cy = a.y - 16 - SIN32[rearDir] * 10;
      const vx = COS32[rearDir] * DEFAULTS.alienMineSpeed;
      const vy = SIN32[rearDir] * DEFAULTS.alienMineSpeed;
      this._spawnEnemyBullet(true, cx, cy, vx, vy);
    }
  }

  // Update pulsing 2-frame diamond bonuses (seg3:2aab..2b3a).
  _updateBonuses() {
    for (let i = 0; i < this.bonuses.length; i++) {
      const b = this.bonuses[i];
      if (b.dead) continue;
      this._stepMotion(b);
      b.anim = (b.anim + 1) & 3;
      b.life--;
      if (b.life <= 0) b.dead = true;
    }
    this._compact(this.bonuses);
  }

  // Update Sparky: death, controls, weapons, recoil, hyper, shield, motion, collisions, recharge (seg3:0360..1654).
  _updateShip() {
    const s = this.ship;
    if (!s || !s.alive) return;

    // Death check (seg3:03aa..0488).
    if (s.hp <= 0) {
      this._spawnShrapnel(s.x + 16, s.y - 16, DEFAULTS.shipDeathShrapnel, true);
      this._spawnFireball(s.x + 16, s.y - 16, s.vx, s.vy);
      s.alive = false;
      s.shieldOn = false;
      this.shipDead = true;
      this.onSfx('death');
      return;
    }

    // Spin CCW / CW (seg3:048d..04e4).
    if (this.input.spinCCW.held || this.input.spinCCW.edge) {
      this.input.spinCCW.edge = false;
      s.dir = wrapDir(s.dir + 1);
    }
    if (this.input.spinCW.held || this.input.spinCW.edge) {
      this.input.spinCW.edge = false;
      s.dir = wrapDir(s.dir - 1);
    }

    // Thrust, Turbo Engines (2x accel for 300 ticks), and Auto-Braking (seg3:04e5..077b).
    if (this.input.thrust.held || this.input.thrust.edge) {
      this.input.thrust.edge = false;
      if (this.engCur >= DEFAULTS.thrustCost) {
        s.vx += COS32[s.dir];
        s.vy += SIN32[s.dir];
        if (this.turboOn) {
          if (this.tick > this.turboEndTick) {
            this.turboOn = false;
          } else {
            s.vx += COS32[s.dir];
            s.vy += SIN32[s.dir];
          }
        }
        const cx = s.x + 16;
        const cy = s.y - 16;
        this._spawnThrustParticle(cx, cy, s.vx, s.vy, s.dir);
        this._spawnThrustParticle(cx, cy, s.vx, s.vy, s.dir);
        this.engCur -= DEFAULTS.thrustCost;
        this.onSfx('thrust');
      }
    } else if (this.autoBrake) {
      s.vx = 0;
      s.vy = 0;
    }

    // Weapons: Single/Double/Triple main guns + Side Guns + Tail Gun + Recoil (seg3:077c..1150).
    if (this.input.fire.held || this.input.fire.edge) {
      this.input.fire.edge = false;
      if (this.wpnCur >= DEFAULTS.fireCost) {
        const cx = s.x + 16;
        const cy = s.y - 16;
        const spd = this.bultSpeed;
        const fvx = s.vx + COS32[s.dir] * spd;
        const fvy = s.vy + SIN32[s.dir] * spd;

        if (this.mainGuns === 1 || this.mainGuns === 3) {
          this._spawnPlayerBullet(cx + COS32[s.dir] * 20, cy - SIN32[s.dir] * 20, fvx, fvy);
        }
        if (this.mainGuns === 2 || this.mainGuns === 3) {
          const leftWing = wrapDir(s.dir + 6);
          const rightWing = wrapDir(s.dir - 6);
          this._spawnPlayerBullet(cx + COS32[leftWing] * 15, cy - SIN32[leftWing] * 15, fvx, fvy);
          this._spawnPlayerBullet(cx + COS32[rightWing] * 15, cy - SIN32[rightWing] * 15, fvx, fvy);
        }
        if (this.sideGuns) {
          const portPos = wrapDir(s.dir + 10);
          const portDir = wrapDir(s.dir + 8);
          this._spawnPlayerBullet(
            cx + COS32[portPos] * 15,
            cy - SIN32[portPos] * 15,
            s.vx + COS32[portDir] * spd,
            s.vy + SIN32[portDir] * spd
          );
          const stbdPos = wrapDir(s.dir - 10);
          const stbdDir = wrapDir(s.dir - 8);
          this._spawnPlayerBullet(
            cx + COS32[stbdPos] * 15,
            cy - SIN32[stbdPos] * 15,
            s.vx + COS32[stbdDir] * spd,
            s.vy + SIN32[stbdDir] * spd
          );
        }
        if (this.tailGun) {
          const rearDir = wrapDir(s.dir + 16);
          this._spawnPlayerBullet(
            cx + COS32[rearDir] * 20,
            cy - SIN32[rearDir] * 20,
            s.vx + COS32[rearDir] * spd,
            s.vy + SIN32[rearDir] * spd
          );
        }

        if (this.recoilOn) {
          const kick = (this.mainGuns - (this.tailGun ? 1 : 0)) / 8;
          s.vx -= COS32[s.dir] * kick;
          s.vy -= SIN32[s.dir] * kick;
        }

        this.wpnCur -= DEFAULTS.fireCost;
        this.onSfx('shoot');
      }
    }

    // Hyperspace (edge-triggered, seg3:1151..1195).
    if (this.input.hyper.edge) {
      this.input.hyper.edge = false;
      s.x = this.randFloat() * VIRTUAL_WIDTH;
      s.y = this.randFloat() * VIRTUAL_HEIGHT;
      s.ix = Math.round(s.x);
      s.iy = Math.round(s.y);
      this.onSfx('hyper');
    }

    // Shields (seg3:1196..1208).
    let shieldActive = false;
    if (this.input.shield.held || this.input.shield.edge) {
      this.input.shield.edge = false;
      if (this.shlCur >= DEFAULTS.shieldCost) {
        this.shlCur -= DEFAULTS.shieldCost;
        shieldActive = true;
      }
    }
    s.shieldOn = shieldActive;

    // Starfield parallax & Sparky position/friction step (seg3:1209..1245).
    if (this.config.drawStarfield) {
      this._scrollStars(s.vx, s.vy);
    }
    this._stepMotion(s);

    // Collisions against rocks, bonuses, and aliens (guarded by 40-tick respawn shield, seg3:1256..163a).
    // Snapshot `rockCount` so Destructo Shield splits do not cascade into newly spawned child rocks
    // in the same tick (YAAC.EXE prepends children before the linked-list cursor, seg3:127f / seg2:280b).
    if (this.tick > this.respawnEndTick) {
      const pool = this._rockPool;
      const rockCount = pool.length;
      const xArr = pool.x;
      const yArr = pool.y;
      const vxArr = pool.vx;
      const vyArr = pool.vy;
      const packed = pool.packed;
      const noOverflow = pool.overflow === null;
      const sx = s.x + s.width * 0.5;
      const sy = s.y - s.height * 0.5;
      const sr = s.radius;
      let shipKilledRock = false;

      if (rockCount >= ROCK_GRID_THRESHOLD && this._rockGridValid) {
        let directWasmShipHits = false;
        const margin = this._rockGridMaxR + sr + 1;
        const xMin = sx - margin;
        const xMax = sx + margin;
        const yMin = sy - margin;
        const yMax = sy + margin;
        const gx0 = xMin < 0 ? 0 : (xMin >= 512 ? 31 : ((xMin | 0) >> 4));
        const gx1 = xMax < 0 ? 0 : (xMax >= 512 ? 31 : ((xMax | 0) >> 4));
        const gy0 = yMin < 0 ? 0 : (yMin >= 416 ? 25 : ((yMin | 0) >> 4));
        const gy1 = yMax < 0 ? 0 : (yMax >= 416 ? 25 : ((yMax | 0) >> 4));
        const hits = this._shipRockHits;
        hits.length = 0;

        if (this._rockGridCount > rockCount) {
          this._buildRockGrid(rockCount, false);
        } else {
          let allCovered = true;
          if (this._rockGridHasActiveMask) {
            const rowBits = ((-1 >>> (31 - (gx1 - gx0))) << gx0) >>> 0;
            const covered = this._rockGridActiveMask;
            for (let gy = gy0; gy <= gy1; gy++) {
              if (((covered[gy] & rowBits) >>> 0) !== rowBits) {
                allCovered = false;
                break;
              }
            }
          }
          if (!allCovered) {
            directWasmShipHits = this._collectShipRockHitsWasm(pool, rockCount, sx, sy, sr, gx0, gx1, gy0, gy1, hits);
            if (!directWasmShipHits) {
              this._buildRockGrid(rockCount, false);
            }
          } else if (this._rockGridCount < rockCount) {
            this._appendRocksToGrid(this._rockGridCount, rockCount);
          }
        }
        if (!directWasmShipHits) {
          const head = this._rockGridHead;
          const next = this._rockNext;
          for (let gy = gy0; gy <= gy1; gy++) {
            const rowBase = gy * ROCK_GRID_COLS;
            for (let gx = gx0; gx <= gx1; gx++) {
              let j = head[rowBase + gx];
              while (j !== -1) {
                if (noOverflow ? packed[j] >= 0 : !pool.isDead(j)) {
                  const sz = noOverflow ? unpackRockSize(packed[j]) : pool.getSize(j);
                  const dx = sx - (xArr[j] + sz * 0.5);
                  const dy = sy - (yArr[j] - sz * 0.5);
                  const r = sr + rockRadius(sz);
                  if (dx * dx + dy * dy < r * r) hits.push(j);
                }
                j = next[j];
              }
            }
          }
          if (hits.length > 1) hits.sort((a, b) => a - b);
        }
        for (let k = 0; k < hits.length; k++) {
          const rIdx = hits[k];
          if (noOverflow ? packed[rIdx] < 0 : pool.isDead(rIdx)) continue;
          if (shieldActive) {
            s.vx = clampSpeed(s.vx + vxArr[rIdx], MAX_SHIP_SPEED);
            s.vy = clampSpeed(s.vy + vyArr[rIdx], MAX_SHIP_SPEED);
            if (this.repulsorShield) {
              vxArr[rIdx] = clampSpeed(vxArr[rIdx] - s.vx, MAX_SHIELD_IMPULSE_VEL);
              vyArr[rIdx] = clampSpeed(vyArr[rIdx] - s.vy, MAX_SHIELD_IMPULSE_VEL);
            }
            if (this.destructoShield) {
              this._destroyRock(pool.scratchView(rIdx), true, null);
              shipKilledRock = true;
            }
          } else {
            s.hp = 0;
          }
        }
      } else if (noOverflow && pool.maxSize <= 64) {
        const margin = 28 + sr + 1;
        const xMin = sx - margin;
        const xMax = sx + margin;
        const yMin = sy - margin;
        const yMax = sy + margin;
        const gx0 = xMin < 0 ? 0 : (xMin >= 512 ? 31 : ((xMin | 0) >> 4));
        const gx1 = xMax < 0 ? 0 : (xMax >= 512 ? 31 : ((xMax | 0) >> 4));
        const gy0 = yMin < 0 ? 0 : (yMin >= 416 ? 25 : ((yMin | 0) >> 4));
        const gy1 = yMax < 0 ? 0 : (yMax >= 416 ? 25 : ((yMax | 0) >> 4));
        const hits = this._shipRockHits;
        hits.length = 0;
        if (this._epoch && this._epoch.active) {
          queryEpochAllHits(pool, this._epoch, this._epoch.dt, sx, sy, sr, hits);
          if (shieldActive && this.destructoShield && this._easyOutermostFirst && hits.length > 0) {
            const repulsor = this.repulsorShield;
            for (let k = 0; k < hits.length; k++) {
              const rIdx = hits[k];
              if (packed[rIdx] < 0) continue;
              if (repulsor) {
                this._materializeDeadEpochRockPos(pool, this._epoch, rIdx);
              }
              s.vx = clampSpeed(s.vx + vxArr[rIdx], MAX_SHIP_SPEED);
              s.vy = clampSpeed(s.vy + vyArr[rIdx], MAX_SHIP_SPEED);
              if (repulsor) {
                vxArr[rIdx] = clampSpeed(vxArr[rIdx] - s.vx, MAX_SHIELD_IMPULSE_VEL);
                vyArr[rIdx] = clampSpeed(vyArr[rIdx] - s.vy, MAX_SHIELD_IMPULSE_VEL);
              }
            }
            if (this._destroyRocksBatch(hits, true) > 0) shipKilledRock = true;
          } else {
            for (let k = 0; k < hits.length; k++) {
              const rIdx = hits[k];
              if (packed[rIdx] < 0) continue;
              if (shieldActive) {
                if (this.destructoShield) {
                  this._materializeDeadEpochRockPos(pool, this._epoch, rIdx);
                } else {
                  materializeSingleEpochRock(pool, this._epoch, rIdx, true);
                }
                s.vx = clampSpeed(s.vx + vxArr[rIdx], MAX_SHIP_SPEED);
                s.vy = clampSpeed(s.vy + vyArr[rIdx], MAX_SHIP_SPEED);
                if (this.repulsorShield) {
                  vxArr[rIdx] = clampSpeed(vxArr[rIdx] - s.vx, MAX_SHIELD_IMPULSE_VEL);
                  vyArr[rIdx] = clampSpeed(vyArr[rIdx] - s.vy, MAX_SHIELD_IMPULSE_VEL);
                }
                if (this.destructoShield) {
                  this._destroyRock(pool.scratchView(rIdx), true, null);
                  shipKilledRock = true;
                }
              } else {
                s.hp = 0;
              }
            }
          }
        } else if (
          rockCount >= ROCK_GRID_THRESHOLD &&
          this._collectShipRockHitsWasm(pool, rockCount, sx, sy, sr, gx0, gx1, gy0, gy1, hits)
        ) {
          if (shieldActive && this.destructoShield && this._easyOutermostFirst && hits.length > 0) {
            for (let k = 0; k < hits.length; k++) {
              const rIdx = hits[k];
              if (packed[rIdx] < 0) continue;
              s.vx = clampSpeed(s.vx + vxArr[rIdx], MAX_SHIP_SPEED);
              s.vy = clampSpeed(s.vy + vyArr[rIdx], MAX_SHIP_SPEED);
              if (this.repulsorShield) {
                vxArr[rIdx] = clampSpeed(vxArr[rIdx] - s.vx, MAX_SHIELD_IMPULSE_VEL);
                vyArr[rIdx] = clampSpeed(vyArr[rIdx] - s.vy, MAX_SHIELD_IMPULSE_VEL);
              }
            }
            if (this._destroyRocksBatch(hits, true) > 0) shipKilledRock = true;
          } else {
            for (let k = 0; k < hits.length; k++) {
              const rIdx = hits[k];
              if (packed[rIdx] < 0) continue;
              if (shieldActive) {
                s.vx = clampSpeed(s.vx + vxArr[rIdx], MAX_SHIP_SPEED);
                s.vy = clampSpeed(s.vy + vyArr[rIdx], MAX_SHIP_SPEED);
                if (this.repulsorShield) {
                  vxArr[rIdx] = clampSpeed(vxArr[rIdx] - s.vx, MAX_SHIELD_IMPULSE_VEL);
                  vyArr[rIdx] = clampSpeed(vyArr[rIdx] - s.vy, MAX_SHIELD_IMPULSE_VEL);
                }
                if (this.destructoShield) {
                  this._destroyRock(pool.scratchView(rIdx), true, null);
                  shipKilledRock = true;
                }
              } else {
                s.hp = 0;
              }
            }
          }
        } else {
          // Read-only X+Y AABB-prefiltered scan over SoA arrays when WASM is unavailable or count is small.
          const xLo = sx - sr - 61;
          const xHi = sx + sr + 29;
          const yLo = sy - sr - 17;
          const yHi = sy + sr + 61;
          for (let i = 0; i < rockCount; i++) {
            const rx = xArr[i];
            if (rx < xLo || rx > xHi) continue;
            const ry = yArr[i];
            if (ry < yLo || ry > yHi) continue;
            const p = packed[i];
            if (p < 0) continue;
            const sz = unpackRockSize(p);
            const dx = sx - (rx + sz * 0.5);
            const dy = sy - (ry - sz * 0.5);
            const r = sr + rockRadius(sz);
            if (dx * dx + dy * dy >= r * r) continue;
            if (shieldActive) {
              s.vx = clampSpeed(s.vx + vxArr[i], MAX_SHIP_SPEED);
              s.vy = clampSpeed(s.vy + vyArr[i], MAX_SHIP_SPEED);
              if (this.repulsorShield) {
                vxArr[i] = clampSpeed(vxArr[i] - s.vx, MAX_SHIELD_IMPULSE_VEL);
                vyArr[i] = clampSpeed(vyArr[i] - s.vy, MAX_SHIELD_IMPULSE_VEL);
              }
              if (this.destructoShield) {
                this._destroyRock(pool.scratchView(i), true, null);
                shipKilledRock = true;
              }
            } else {
              s.hp = 0;
            }
          }
        }
      } else {
        for (let i = 0; i < rockCount; i++) {
          if (pool.isDead(i)) continue;
          const sz = pool.getSize(i);
          const dx = sx - (xArr[i] + sz * 0.5);
          const dy = sy - (yArr[i] - sz * 0.5);
          const r = sr + rockRadius(sz);
          if (dx * dx + dy * dy >= r * r) continue;
          if (shieldActive) {
            s.vx = clampSpeed(s.vx + vxArr[i], MAX_SHIP_SPEED);
            s.vy = clampSpeed(s.vy + vyArr[i], MAX_SHIP_SPEED);
            if (this.repulsorShield) {
              vxArr[i] = clampSpeed(vxArr[i] - s.vx, MAX_SHIELD_IMPULSE_VEL);
              vyArr[i] = clampSpeed(vyArr[i] - s.vy, MAX_SHIELD_IMPULSE_VEL);
            }
            if (this.destructoShield) {
              this._destroyRock(pool.scratchView(i), true, null);
              shipKilledRock = true;
            }
          } else {
            s.hp = 0;
          }
        }
      }
      if (shipKilledRock || this._rocksHasDead) {
        this._rocksHasDead = false;
        this._rockGridValid = false;
        this._compactRocksIfNeeded(false);
      }

      for (let i = 0; i < this.bonuses.length; i++) {
        const b = this.bonuses[i];
        if (b.dead || !circlesOverlap(s, b)) continue;
        this.applyBonusPickup(b.bonusKind);
        b.dead = true;
        this.onSfx('bonus');
      }
      this._compact(this.bonuses);

      for (let i = 0; i < this.aliens.length; i++) {
        const a = this.aliens[i];
        if (a.dead || a.hp <= 0 || !circlesOverlap(s, a)) continue;
        if (shieldActive) {
          s.vx = clampSpeed(s.vx + a.vx, MAX_SHIP_SPEED);
          s.vy = clampSpeed(s.vy + a.vy, MAX_SHIP_SPEED);
          if (this.repulsorShield) {
            a.vx = clampSpeed(a.vx - s.vx, MAX_SHIELD_IMPULSE_VEL);
            a.vy = clampSpeed(a.vy - s.vy, MAX_SHIELD_IMPULSE_VEL);
          }
          if (this.destructoShield) {
            a.hp = 0;
          }
        } else {
          s.hp = 0;
        }
      }
    }
    // Per-tick E/W/S recharge clamped to [EngMax, WpnMax, ShlMax] (seg3:3602..3654).
    this.engCur = Math.min(this.engMax, this.engCur + this.engRate);
    this.wpnCur = Math.min(this.wpnMax, this.wpnCur + this.wpnRate);
    this.shlCur = Math.min(this.shlMax, this.shlCur + this.shlRate);
  }

  // Apply collected Engine / Weapon / Shield bonus (seg3:384d, 3bcd, 3e5b).
  // Optional forcedRoll ({ extraShip?: bool, choice?: 1..N }) exposed for deterministic testing.
  applyBonusPickup(bonusKind, forcedRoll = null) {
    const isExtraShip = forcedRoll
      ? Boolean(forcedRoll.extraShip)
      : this.randInt(DEFAULTS.extraShipOdds) === 0;
    if (isExtraShip) {
      this.ships++;
      this.setStatus('Extra Ship!');
      return 'Extra Ship!';
    }

    let label = '';
    if (bonusKind === BonusKind.ENGINE) {
      const choice = forcedRoll ? forcedRoll.choice : this.randInt(9) + 1;
      switch (choice) {
        case 1:
          this.setEnergyCur(this.engMax, this.wpnCur, this.shlCur);
          label = 'Engines Recharged';
          break;
        case 2:
          this.setEnergyMax(this.engMax + DEFAULTS.powerUpStep, this.wpnMax, this.shlMax);
          label = 'Engine PowerUp';
          break;
        case 3:
          if (this.friction > DEFAULTS.frictionMin + 1e-9) {
            this.friction = Math.max(0, Math.round((this.friction - DEFAULTS.frictionStep) * 100) / 100);
          }
          label = 'Friction Decrease';
          break;
        case 4:
          if (this.friction < DEFAULTS.frictionMax - 1e-9) {
            this.friction = Math.round((this.friction + DEFAULTS.frictionStep) * 100) / 100;
          }
          label = 'Friction Increase';
          break;
        case 5:
          this.autoBrake = !this.autoBrake;
          label = this.autoBrake ? 'Auto-Braking On' : 'Auto-Braking Off';
          break;
        case 6:
          this.turboOn = true;
          this.turboEndTick = this.tick + DEFAULTS.turboDuration;
          label = 'Turbo Engines';
          break;
        case 7:
          this.engRate = 1;
          label = 'Normal Engine Recharge Rate';
          break;
        case 8:
          this.engRate = 2;
          label = 'Rapid Engine Recharge Rate';
          break;
        case 9:
          this.recoilOn = !this.recoilOn;
          label = this.recoilOn ? 'Recoil Dampers Disabled' : 'Recoil Dampers Enabled';
          break;
      }
    } else if (bonusKind === BonusKind.WEAPON) {
      const choice = forcedRoll ? forcedRoll.choice : this.randInt(16) + 1;
      switch (choice) {
        case 1:  this.mainGuns = 1;  label = 'Single Fire Weapons'; break;
        case 2:  this.mainGuns = 2;  label = 'Double Fire Weapons'; break;
        case 3:  this.mainGuns = 3;  label = 'Triple Fire Weapons'; break;
        case 4:  this.bultDist = 10; label = 'Short Range Weapons'; break;
        case 5:  this.bultDist = 20; label = 'Medium Range Weapons'; break;
        case 6:  this.bultDist = 30; label = 'Long Range Weapons'; break;
        case 7:  this.bultDist = 40; label = 'Extra Long Range Weapons'; break;
        case 8:  this.bultSpeed = 6; label = 'Slow Speed Weapons'; break;
        case 9:  this.bultSpeed = 8; label = 'Medium Speed Weapons'; break;
        case 10: this.bultSpeed = 10; label = 'Fast Speed Weapons'; break;
        case 11:
          this.setEnergyCur(this.engCur, this.wpnMax, this.shlCur);
          label = 'Weapons Recharged';
          break;
        case 12:
          this.setEnergyMax(this.engMax, this.wpnMax + DEFAULTS.powerUpStep, this.shlMax);
          label = 'Weapon PowerUp';
          break;
        case 13: this.wpnRate = 1; label = 'Normal Weapon Recharge Rate'; break;
        case 14: this.wpnRate = 2; label = 'Rapid Weapon Recharge Rate'; break;
        case 15:
          this.sideGuns = !this.sideGuns;
          label = this.sideGuns ? 'Side Guns Enabled' : 'Side Guns Disabled';
          break;
        case 16:
          this.tailGun = !this.tailGun;
          label = this.tailGun ? 'Tail Gun Enabled' : 'Tail Gun Disabled';
          break;
      }
    } else if (bonusKind === BonusKind.SHIELD) {
      const choice = forcedRoll ? forcedRoll.choice : this.randInt(7) + 1;
      switch (choice) {
        case 1: this.destructoShield = true;  label = 'Destructo Shields'; break;
        case 2: this.destructoShield = false; label = 'Normal Shields'; break;
        case 3:
          this.setEnergyCur(this.engCur, this.wpnCur, this.shlMax);
          label = 'Shields Recharged';
          break;
        case 4:
          this.setEnergyMax(this.engMax, this.wpnMax, this.shlMax + DEFAULTS.powerUpStep);
          label = 'Shield PowerUp';
          break;
        case 5: this.shlRate = 1; label = 'Normal Shield Recharge Rate'; break;
        case 6: this.shlRate = 2; label = 'Rapid Shield Recharge Rate'; break;
        case 7:
          this.repulsorShield = !this.repulsorShield;
          label = this.repulsorShield ? 'Repulsor Shield Enabled' : 'Repulsor Shield Disabled';
          break;
      }
    }

    if (label) this.setStatus(label);
    return label;
  }

  // Exact 9-tier badguy spawn schedule (seg1:3bcf..3e4c).
  _checkAlienSpawns() {
    const rockCount = this._rockPool.length;
    if (rockCount < this.wave + 4) {
      if (!this.alienPhaseActive) {
        this.alienPhaseActive = true;
        this.alienPhaseTicks = 0;
      } else {
        this.alienPhaseTicks++;
      }

      const ac = this.aliens.length;
      if (ac < 1 && this.randInt(60) === 0) {
        this.spawnAlienOnEdge(AlienKind.WIMPY);
      }
      if (this.wave > 4 && ac < 2) {
        if (this.randInt(1000) === 0) this.spawnAlienOnEdge(AlienKind.WIMPY);
        if (this.randInt(2000) === 0) this.spawnAlienOnEdge(AlienKind.HEFTY);
        if (this.randInt(2000) === 0) this.spawnAlienOnEdge(AlienKind.MINER);
      }
      if (this.wave > 7 && ac < 3) {
        if (this.randInt(500) === 0) this.spawnAlienOnEdge(AlienKind.MINER);
      }
    }

    if (!this.alienPhaseActive) return;
    const t = this.alienPhaseTicks;
    const ac = this.aliens.length;

    if (this.wave < 3) return;
    if (t > 150 && ac < 3) {
      if (this.randInt(200) === 0) this.spawnAlienOnEdge(AlienKind.WIMPY);
      if (this.randInt(1000) === 0) this.spawnAlienOnEdge(AlienKind.MINER);
    }
    if (this.wave < 6) return;
    if (t > 300 && ac < 4) {
      if (this.randInt(200) === 0) this.spawnAlienOnEdge(AlienKind.HEFTY);
    }
    if (this.wave < 9) return;
    if (t > 450 && ac < 5) {
      if (this.randInt(200) === 0) this.spawnAlienOnEdge(AlienKind.WIMPY);
      if (this.randInt(400) === 0) this.spawnAlienOnEdge(AlienKind.MINER);
    }
    if (this.wave < 12) return;
    if (t > 600 && ac < 6) {
      if (this.randInt(200) === 0) this.spawnAlienOnEdge(AlienKind.HEFTY);
      if (this.randInt(300) === 0) this.spawnAlienOnEdge(AlienKind.MINER);
    }
    if (this.wave < 20) return;
    if (t > 700 && ac < 8) {
      if (this.randInt(100) === 0) this.spawnAlienOnEdge(AlienKind.HEFTY);
      if (this.randInt(200) === 0) this.spawnAlienOnEdge(AlienKind.MINER);
    }
    if (this.wave < 30) return;
    if (t > 800 && ac < 10) {
      if (this.randInt(70) === 0) this.spawnAlienOnEdge(AlienKind.WIMPY);
      if (this.randInt(100) === 0) this.spawnAlienOnEdge(AlienKind.HEFTY);
      if (this.randInt(200) === 0) this.spawnAlienOnEdge(AlienKind.MINER);
    }
  }

  // Render active playfield in exact YAAC draw order (seg1:3b2a..3b55, 3ef0..3f84):
  // Black -> Stars -> Rocks -> Aliens -> Fireballs -> Shrapnel -> Thrust -> Bullets -> Bonuses -> Ship.
  renderPlayfield() {
    const fb = this.fb;
    const assets = this.assets;
    fb.clear();

    const rockSet = assets.rockSets[this.rockSetIndex] || assets.rockSets[0];
    const pool = this._rockPool;
    let seenCleared = false;
    if (pool.length > OCCLUDED_ROCK_THRESHOLD) {
      fb.beginOccludedBatch();
      seenCleared = true;
      fb.drawRocksSoAFrontToBack(pool, rockSet, this._epoch);
      if (this.config.drawStarfield) {
        for (let i = 0; i < this.stars.length; i++) {
          const st = this.stars[i];
          fb.putPixelIfEmpty(Math.round(st.x), Math.round(st.y), st.color);
        }
      }
    } else {
      if (this.config.drawStarfield) {
        for (let i = 0; i < this.stars.length; i++) {
          const st = this.stars[i];
          fb.putPixel(Math.round(st.x), Math.round(st.y), st.color);
        }
      }
      for (let i = 0; i < pool.length; i++) {
        if (!pool.isDead(i)) fb.drawSprite(rockSet[pool.getSize(i)]?.[pool.getFrame(i)], pool.getIx(i), pool.getIy(i));
      }
    }

    for (let i = 0; i < this.aliens.length; i++) {
      const a = this.aliens[i];
      if (!a.dead) fb.drawSprite(assets.aliens[a.alienKind][a.dir], a.ix, a.iy);
    }

    if (!this._visualParticleSink?.active) {
      if (this.config.drawFireball) {
        seenCleared = this._fireballPool.drawToFramebuffer(fb, assets.fireballs, DEFAULTS.fireballSize, 2, seenCleared);
      }
      if (this.config.drawShrapnel) {
        seenCleared = this._shrapnelPool.drawToFramebuffer(fb, assets.shrapnel, DEFAULTS.particleSize, 3, seenCleared);
      }
      if (this.config.drawThrust) {
        seenCleared = this._thrustPool.drawToFramebuffer(fb, assets.thrust, DEFAULTS.particleSize, 4, seenCleared);
      }
    }

    for (let i = 0; i < this.bullets.length; i++) {
      const b = this.bullets[i];
      if (!b.dead) fb.drawSprite(assets.bullets[b.spriteIdx], b.ix, b.iy);
    }

    for (let i = 0; i < this.bonuses.length; i++) {
      const b = this.bonuses[i];
      if (!b.dead) {
        const idx = b.bonusKind * 2 + (b.anim >> 1) + 1;
        fb.drawSprite(assets.bonuses[idx], b.ix, b.iy);
      }
    }

    if (this.ship && this.ship.alive) {
      const blinkVisible = this.tick > this.respawnEndTick || (this.tick % 2 === 0);
      if (blinkVisible) {
        const sheet = this.ship.shieldOn ? assets.shipShield : assets.ship;
        fb.drawSprite(sheet[this.ship.dir], this.ship.ix, this.ship.iy);
      }
    }
  }

  // Resolve current virtual framebuffer to RGBA32 (respecting active palette fade).
  getFrameRgba() {
    return this.fb.present(this.fadeLevel);
  }

  // Resolve current virtual framebuffer directly into a caller-provided RGBA32 Uint32Array.
  presentFrameTo(out32) {
    return this.fb.presentTo(out32, this.fadeLevel);
  }

  _compact(list) {
    if (list && list.isRockPool && list._pool) {
      list._pool.compact();
      return;
    }
    let write = 0;
    for (let read = 0; read < list.length; read++) {
      if (!list[read].dead) {
        list[write++] = list[read];
      }
    }
    list.length = write;
  }
}
