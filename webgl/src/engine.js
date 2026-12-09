/*
 * 1:1 port of src/main.cpp + src/engine.{h,cpp}.
 * Fixed 10ms (100 Hz) simulation step, exact mouse normalization,
 * and nested level loop (0 intro -> 1 -> 2 -> ... -> finish_killed -> 0 intro).
 */

import { SoundEngine } from './audio.js';
import { LightPool } from './lights.js';
import { createRng } from './math.js';
import { createStorage } from './storage.js';
import { STATE, World } from './world.js';

export const TICK_MS = 10;
// Prevent spiral-of-death when a browser tab resumes from background sleep.
const MAX_FRAME_DELTA_MS = 250;

export class Engine {
  constructor({
    width = 1024,
    height = 768,
    fullscreen = true,
    grabmouse = true,
    renderer = null,
    sounds = new SoundEngine(),
    lights = new LightPool(),
    storage = createStorage(),
    rng = createRng(),
  } = {}) {
    this.screenx = width;
    this.screeny = height;
    this.fullscreen = fullscreen;
    this.grabmouse = grabmouse;
    this.renderer = renderer;
    this.sounds = sounds;
    this.lights = lights;
    this.storage = storage;
    this.rng = rng;

    this.fps = 0;
    this.mouse = {
      x: 0,
      y: 0,
      relx: 0,
      rely: 0,
      lbutton: false,
      rbutton: false,
    };

    this.world = new World(this);
    this._nextLevel = 0;
    this._accumMs = 0;
    this._lastTimestampMs = null;
  }

  initialize() {
    this.world.initialize();
    this._nextLevel = 0;
    this.startLevel(this._nextLevel++);
    return true;
  }

  // Mirrors engine.cpp:239-250 start_level().
  startLevel(level) {
    this.world.flushLevel();
    this.sounds.reset();
    this.lights.reset();
    return this.world.startLevel(level);
  }

  // Executes a single 10ms simulation step plus main.cpp:123-133 level transition logic.
  stepTick() {
    this.sounds.advanceClock(TICK_MS);
    const keepRunning = this.world.update();
    if (!keepRunning) {
      if (this.world.finished === STATE.FINISH_KILLED) {
        // main.cpp:130-133: exit inner loop, reset level=0, start_level(level++)
        this._nextLevel = 0;
        this.startLevel(this._nextLevel++);
      } else {
        // main.cpp:128: advance to next level
        this.startLevel(this._nextLevel++);
      }
    }
  }

  // Advances `count` exact 10ms ticks (useful for deterministic parity tests & evaluation).
  stepTicks(count) {
    for (let i = 0; i < count; i++) {
      this.stepTick();
    }
  }

  // Browser requestAnimationFrame driver reproducing engine.cpp:259-283 (100 Hz fixed update).
  frame(timestampMs) {
    if (this._lastTimestampMs === null) {
      this._lastTimestampMs = timestampMs;
      this.render();
      return;
    }

    const rawDelta = Math.max(0, timestampMs - this._lastTimestampMs);
    this._lastTimestampMs = timestampMs;
    const clampedDelta = Math.min(rawDelta, MAX_FRAME_DELTA_MS);
    this._accumMs += clampedDelta;

    if (rawDelta > 0 && Math.trunc(timestampMs) % 10 === 0) {
      this.fps = 1000.0 / rawDelta;
    }

    while (this._accumMs >= TICK_MS) {
      this.stepTick();
      this._accumMs -= TICK_MS;
    }

    this.render();
  }

  render() {
    if (!this.renderer) return false;
    this.renderer.beginFrame();
    this.world.render(this.renderer);
    return true;
  }

  // Mirrors engine.cpp:300-312 SDL_MOUSEMOTION.
  setMousePosition(x, y, xrel = 0, yrel = 0) {
    this.mouse.x = Math.trunc(((x - Math.trunc(this.screenx / 2)) * 1024) / this.screenx);
    this.mouse.y = Math.trunc(((y - Math.trunc(this.screeny / 2)) * 768) / this.screeny);
    this.mouse.relx = Math.trunc((xrel * this.screenx) / 640);
    this.mouse.rely = Math.trunc((yrel * this.screeny) / 480);
  }

  // Mirrors engine.cpp:313-325 SDL_MOUSEBUTTONDOWN / SDL_MOUSEBUTTONUP.
  // Accepts DOM MouseEvent.button (0 = left, 2 = right).
  setMouseButton(domButton, pressed) {
    const down = Boolean(pressed);
    if (domButton === 0) this.mouse.lbutton = down;
    else if (domButton === 2) this.mouse.rbutton = down;
  }

  releaseAllButtons() {
    this.mouse.lbutton = false;
    this.mouse.rbutton = false;
  }

  // Mirrors engine.cpp:294-299 SDLK_ESCAPE (in a browser tab, exits an active run back to intro
  // while preserving/persisting any new high score).
  handleEscape() {
    this.releaseAllButtons();
    if (this.world.level > 0) {
      this._nextLevel = 0;
      this.startLevel(this._nextLevel++);
      return true;
    }
    return false;
  }
}
