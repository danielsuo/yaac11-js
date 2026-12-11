/*
 * 1:1 port of src/world.h and src/world.cpp.
 */

import { gameStrLen } from './assets.js';
import { AiSillyText, GameObject } from './entities.js';
import { createLevelScript } from './level.js';
import { sgCopyPos3 } from './math.js';

export const MAX_NUM_STARS = 1000;

// world::completion_state (world.h:96)
export const STATE = {
  FINISH_NOT: 'finish_not',
  FINISH_KILLED: 'finish_killed',
  FINISH_NOENEMIES: 'finish_noenemies',
  STARTING_LEVEL: 'starting_level',
  FINISHING_GAMEOVER: 'finishing_gameover',
  INTRO: 'intro',
};

export class World {
  constructor(engine) {
    this.engine = engine;
    this.stars = new Float32Array(MAX_NUM_STARS * 3);
    this.starVels = new Float32Array(MAX_NUM_STARS * 3);
    this.starColor = new Float32Array(MAX_NUM_STARS * 4);
    this.starsVersion = 0;

    this.leveltime = 0;
    this.finished = STATE.FINISH_NOT;
    this.leveldemo = 0.0;
    this.player = null;
    this.playerHealth = 10.0;
    this.enemies = 0;
    this.score = 0;
    this.tScore = 0;
    this.hiScore = 0;
    this.displayText = '';
    this.min = new Float32Array([-3.2, -2.4, 0]);
    this.max = new Float32Array([3.2, 2.4, 0]);
    this.level = 0;
    this.checklevelcounter = 0;
    this.objects = [];
    this.noncollidableObjects = [];
    this._objGridHead = new Int32Array(16 * 12);
    this._objGridNext = new Int32Array(0);
    this._objGridValid = false;
    this._objGridCount = 0;
    this._objGridMaxW = 0.5;
    this.levelScript = createLevelScript(engine);
  }

  initialize() {
    this.min[0] = -3.2;
    this.min[1] = -2.4;
    this.max[0] = 3.2;
    this.max[1] = 2.4;
    this.hiScore = this.engine.storage.loadHiScore();
    return true;
  }

  triggerGameOver() {
    this.finished = STATE.FINISHING_GAMEOVER;
  }

  addObject(obj) {
    if (obj.collidable) {
      this.objects.push(obj);
      this._objGridValid = false;
    } else {
      this.noncollidableObjects.push(obj);
    }
  }

  // world.cpp:39-57
  createTextObject(text, posMat) {
    const ai = new AiSillyText(this.engine, 0.20, 0, 0.95, 10.0);
    ai.r = 0.0;
    ai.g = 0.0;
    ai.b = 1.0;
    ai.a = 1.0;
    ai.text = text;
    const to = new GameObject();
    to.collidable = false;
    to.ai = ai;
    ai.master = to;
    sgCopyPos3(to.pos, posMat);
    to.vel[0] = 0;
    to.vel[1] = 0;
    this.addObject(to);
    return to;
  }

  // world.cpp:519-594
  startLevel(nlevel) {
    const rng = this.engine.rng;
    for (let t = 0; t < MAX_NUM_STARS; t++) {
      const s = t * 3;
      this.stars[s] = rng.randMod(640) / 100.0 - 3.20;
      this.stars[s + 1] = rng.randMod(480) / 100.0 - 2.40;
      this.stars[s + 2] = -6.0;

      const vx = rng.randMod(100) / 100000.0 - 0.0005;
      const vy = rng.randMod(100) / 100000.0 - 0.0005;
      const starlite = (Math.abs(vx) + Math.abs(vy)) * 1000.0;
      this.starVels[s] = vx * 0.1;
      this.starVels[s + 1] = vy * 0.1;
      this.starVels[s + 2] = 0.0;

      const c = t * 4;
      this.starColor[c] = starlite;
      this.starColor[c + 1] = starlite;
      this.starColor[c + 2] = starlite;
      this.starColor[c + 3] = starlite;
    }
    this.starsVersion++;

    this.flushLevel();
    if (nlevel === 0) {
      this.playerHealth = 10.0;
      this.finished = STATE.INTRO;
      this.level = nlevel;
      if (this.tScore > this.hiScore) {
        this.hiScore = this.tScore;
        this.engine.storage.saveHiScore(this.hiScore);
      }
      this.score = 0;
      this.tScore = 0;
    } else {
      this.finished = STATE.STARTING_LEVEL;
    }

    this.level = nlevel;
    return this.levelScript.initLevel(this.level);
  }

  // Persists an in-progress record when leaving the page or quitting with Escape.
  persistPendingHiScore() {
    if (this.tScore > this.hiScore) {
      this.engine.storage.saveHiScore(this.tScore);
    }
  }

  // world.cpp:732-750
  flushLevel() {
    this.leveldemo = 0.0;
    this.leveltime = 0;
    this.level = 0;
    this.enemies = 0;
    for (const obj of this.objects) {
      if (obj.ai) obj.ai.destroy();
    }
    for (const obj of this.noncollidableObjects) {
      if (obj.ai) obj.ai.destroy();
    }
    this.objects.length = 0;
    this.noncollidableObjects.length = 0;
    this._objGridValid = false;
  }

  _buildObjGrid() {
    const objs = this.objects;
    const n = objs.length;
    if (this._objGridNext.length < n) {
      this._objGridNext = new Int32Array(Math.max(256, n));
    }
    const head = this._objGridHead;
    const next = this._objGridNext;
    head.fill(-1);
    let maxW = 0;
    for (let i = n - 1; i >= 0; i--) {
      const obj = objs[i];
      if (!obj.collidable) continue;
      if (obj.width > maxW) maxW = obj.width;
      const gxRaw = Math.floor((obj.pos[12] + 4.0) * 2.0);
      const gyRaw = Math.floor((obj.pos[13] + 3.0) * 2.0);
      const gx = gxRaw < 0 ? 0 : (gxRaw > 15 ? 15 : gxRaw);
      const gy = gyRaw < 0 ? 0 : (gyRaw > 11 ? 11 : gyRaw);
      const cell = gy * 16 + gx;
      next[i] = head[cell];
      head[cell] = i;
    }
    this._objGridMaxW = maxW;
    this._objGridCount = n;
    this._objGridValid = true;
  }

  // world.cpp:714-721
  checkCollisions(src) {
    const objs = this.objects;
    const n = objs.length;
    if (this._objGridValid && this._objGridCount === n) {
      const head = this._objGridHead;
      const next = this._objGridNext;
      const margin = this._objGridMaxW + src.width + 0.01;
      const sx = src.pos[12];
      const sy = src.pos[13];
      const gx0 = Math.max(0, Math.min(15, Math.floor((sx - margin + 4.0) * 2.0)));
      const gx1 = Math.max(0, Math.min(15, Math.floor((sx + margin + 4.0) * 2.0)));
      const gy0 = Math.max(0, Math.min(11, Math.floor((sy - margin + 3.0) * 2.0)));
      const gy1 = Math.max(0, Math.min(11, Math.floor((sy + margin + 3.0) * 2.0)));
      let bestIdx = n;
      let bestObj = null;
      for (let gy = gy0; gy <= gy1; gy++) {
        const rowBase = gy * 16;
        for (let gx = gx0; gx <= gx1; gx++) {
          let j = head[rowBase + gx];
          while (j !== -1 && j < bestIdx) {
            const obj = objs[j];
            if (obj !== src && obj.overlapping(src)) {
              bestIdx = j;
              bestObj = obj;
              break;
            }
            j = next[j];
          }
        }
      }
      return bestObj;
    }
    for (let i = 0; i < n; i++) {
      const obj = objs[i];
      if (obj !== src && obj.overlapping(src)) {
        return obj;
      }
    }
    return null;
  }

  // world.cpp:722-731
  pickObject(px, py, notSide) {
    for (let i = 0; i < this.objects.length; i++) {
      const obj = this.objects[i];
      if (obj.isInside(px, py) && obj.side !== notSide) {
        return obj;
      }
    }
    return null;
  }

  // world.cpp:422-456
  update() {
    this.leveltime += 1;
    if (this.finished === STATE.INTRO) {
      this.leveldemo = Math.fround(this.leveldemo + Math.fround(0.01));
      if (this.leveldemo > 2.0) this.leveldemo = Math.fround(this.leveldemo - 2.0);
      if (this.engine.mouse.lbutton) {
        this.finished = STATE.FINISH_NOT;
      }
    }
    if (this.finished === STATE.STARTING_LEVEL) {
      this.leveldemo = Math.fround(this.leveldemo + Math.fround(0.01));
      if (this.leveldemo > 1.0) {
        this.leveldemo = 0.0;
        this.finished = STATE.FINISH_NOT;
      }
      return true;
    }
    if (this.finished === STATE.FINISHING_GAMEOVER) {
      this.updateGame();
      this.leveldemo = Math.fround(this.leveldemo + Math.fround(0.01));
      if (this.leveldemo > 3.0) {
        this.finished = STATE.FINISH_KILLED;
        return false;
      }
      return true;
    }
    return this.updateGame();
  }

  // world.cpp:457-517
  updateGame() {
    if (this.score < this.tScore) {
      this.score += 1;
    } else if (this.score > this.tScore) {
      this.score -= 1;
    }

    // Exact mirror of std::list traversal in world.cpp:478-499 (`tit = it; it++;`):
    // if `tit` was already the tail element, `it` became `end()` before `update()`,
    // so objects pushed by that tail element wait until the next tick.
    this._objGridValid = false;
    for (let i = 0; i < this.objects.length; ) {
      const obj = this.objects[i];
      const wasTail = i + 1 === this.objects.length;
      if (obj.ai) {
        if (obj.dying) {
          obj.ai.destroy();
          this.objects.splice(i, 1);
          if (wasTail) break;
          continue;
        }
        obj.ai.update();
      }
      if (wasTail) break;
      i++;
    }

    if (this.objects.length >= 48 && this.noncollidableObjects.length > 0) {
      this._buildObjGrid();
    }
    for (let i = 0; i < this.noncollidableObjects.length; ) {
      const obj = this.noncollidableObjects[i];
      const wasTail = i + 1 === this.noncollidableObjects.length;
      if (obj.ai) {
        if (obj.dying) {
          obj.ai.destroy();
          this.noncollidableObjects.splice(i, 1);
          if (wasTail) break;
          continue;
        }
        obj.ai.update();
      }
      if (wasTail) break;
      i++;
    }
    this._objGridValid = false;

    if (this.finished === STATE.FINISH_KILLED) return false;

    let scriptSaysEnd = false;
    if (this.checklevelcounter > 1000) {
      this.checklevelcounter -= 1000;
      scriptSaysEnd = this.levelScript.checkLevel(this.level);
    }
    this.checklevelcounter += 10;

    if (scriptSaysEnd || (this.level === 0 && this.finished !== STATE.INTRO)) {
      this.finished = STATE.FINISH_NOENEMIES;
      if (this.player && this.player.ai) {
        this.playerHealth = this.player.ai.health;
      }
      return false;
    }
    return true;
  }

  // world.cpp:67-77
  render(r) {
    if (this.finished === STATE.INTRO) {
      this.renderIntro(r);
    } else if (this.finished === STATE.STARTING_LEVEL) {
      this.renderStartLevel(r);
    } else if (this.finished === STATE.FINISHING_GAMEOVER) {
      this.renderGameOver(r);
    } else {
      this.renderGame(r);
    }
    return true;
  }

  // world.cpp:78-150
  renderIntro(r) {
    this.renderGame(r);

    r.setAlphaFunc('GEQUAL', 0.0625);
    r.setAlphaTest(true);
    r.setTexture(true);
    r.bindTexture('fonts');
    r.setDepthTest(false);
    r.setLighting(false);
    r.beginOrtho(0, 640, 0, 480, -1, 1);

    // "[ 2001 Jere Knaappila" ('[' renders the copyright glyph in digital.bmp)
    let text = '[ 2001 Jere Knaappila';
    r.pushMatrix();
    r.translate(320 - Math.trunc((text.length * 16 + 16 * 3) / 4), 8, 0);
    r.setColor(0.0, 0.0, 1.0, 0.75);
    r.scale(0.5, 0.5, 1.0);
    r.drawBitmapText(text);
    r.popMatrix();

    text = 'v 0.1';
    r.pushMatrix();
    r.translate(640 - Math.trunc((text.length * 16) / 2), 8, 0);
    r.setColor(0.0, 0.0, 1.0, 0.75);
    r.scale(0.5, 0.5, 1.0);
    r.drawBitmapText(text);
    r.popMatrix();

    text = 'YAAC';
    r.pushMatrix();
    r.translate(320 - text.length * 32, 380, 0);
    r.setColor(0.0, 0.0, 1.0, 0.75);
    r.scale(2.0, 2.0, 1.0);
    r.drawBitmapText(text);
    r.popMatrix();

    text = 'Yet Another Asteroids Clone';
    r.pushMatrix();
    r.setColor(0.2, 0.2, 1.0, 1.0);
    r.translate(320 - Math.trunc((text.length * 16 + 16 * 4) / 4), 365, 0);
    r.scale(0.5, 0.5, 1.0);
    r.drawBitmapText(text);
    r.popMatrix();

    text = 'Press Fire to Begin';
    r.pushMatrix();
    const beginAlpha = Math.abs(this.leveldemo - 1.0);
    r.setColor(1.0, 0.0, 0.0, beginAlpha);
    r.translate(320 - Math.trunc((text.length * 16 + 16 * 3) / 2), 80, 0);
    r.scale(1.0, 1.0, 1.0);
    r.drawBitmapText(text);
    r.popMatrix();

    r.endOrtho();
    r.setAlphaTest(false);
    r.setLighting(true);
    return true;
  }

  // world.cpp:151-198
  renderBackground(r) {
    r.setDepthTest(false);
    r.setLighting(false);
    r.setTexture(true);
    r.bindTexture('horsehead');
    r.setColor(0.25, 0.25, 0.25, 1.0);
    r.drawBackgroundQuad();

    r.setColor(1.0, 1.0, 1.0, 0.7);
    r.setTexture(false);
    r.drawStars(this.stars, this.starColor, MAX_NUM_STARS, this.starsVersion);

    r.setTexture(true);
    r.setDepthTest(true);
    r.setLighting(true);
    return true;
  }

  // world.cpp:199-296
  renderGame(r) {
    this.renderBackground(r);

    for (let i = 0; i < this.objects.length; i++) {
      const obj = this.objects[i];
      if (obj.ai) obj.ai.render(r);
    }
    for (let i = 0; i < this.noncollidableObjects.length; i++) {
      const obj = this.noncollidableObjects[i];
      if (obj.ai) obj.ai.render(r);
    }

    if (this.level === 0) return true;

    const scoreString = String(this.score);
    r.setAlphaFunc('GEQUAL', 0.0625);
    r.setAlphaTest(true);
    r.setTexture(true);
    r.bindTexture('fonts');
    r.setDepthTest(false);
    r.setLighting(false);
    r.setColor(1.0, 1.0, 0.0, 1.0);
    r.beginOrtho(0, 640, 0, 480, -1, 1);

    // Health bar (left edge, world.cpp:235-266)
    r.pushMatrix();
    if (this.player && this.player.ai) {
      const scale = this.player.ai.health / 10;
      const ypos = scale * 480;
      r.bindTexture('bar');
      r.drawHealthBar(scale, ypos);
      r.bindTexture('fonts');
    }

    // Score (top-right, world.cpp:268-272)
    r.setColor(0.0, 1.0, 0.0, 0.5);
    r.translate(640 - scoreString.length * 16 - 4, 480 - 36, 0);
    r.drawBitmapText(scoreString);
    r.popMatrix();

    // Status message (top-center, world.cpp:275-283)
    const textWidth = gameStrLen(this.displayText);
    r.pushMatrix();
    r.translate(320 - Math.trunc(textWidth / 2) * 0.75, 450, 0);
    r.scale(0.75, 0.75, 0.75);
    r.drawBitmapText(this.displayText);
    r.popMatrix();

    r.endOrtho();
    r.setAlphaTest(false);
    r.setLighting(true);
    return true;
  }

  // world.cpp:297-312
  renderText(r, txt) {
    const width = gameStrLen(txt);
    r.setTexture(true);
    r.bindTexture('fonts');
    r.setAlphaTest(true);
    r.setLighting(false);
    r.setDepthTest(false);
    r.scale(0.01, 0.01, 1.0);
    r.translate(-Math.trunc(width / 2), -12, 0);
    r.drawBitmapText(txt);
    r.setLighting(true);
    r.setDepthTest(true);
    r.setAlphaTest(false);
  }

  // world.cpp:313-366
  renderStartLevel(r) {
    let ticks = this.leveldemo;
    if (ticks > 0.5) ticks -= 0.5;
    ticks *= 2;

    this.renderGame(r);

    const levelString = String(this.level);
    r.setAlphaFunc('GEQUAL', 0.0625);
    r.setAlphaTest(true);
    r.setTexture(true);
    r.bindTexture('fonts');
    r.setDepthTest(false);
    r.setLighting(false);
    r.setColor(0.0, 0.0, 1.0, 1.0);
    r.beginOrtho(0, 640, 0, 480, -1, 1);

    const scale = 10 - ticks * 10;
    if (this.leveldemo > 0.5) {
      r.translate((640 - 16 * levelString.length * scale) / 2, (480 - 36 * scale) / 2, 0);
    } else {
      r.translate((640 - 96 * scale) / 2, (480 - 36 * scale) / 2, 0);
    }
    r.scale(scale, scale, 1);
    r.drawBitmapText(this.leveldemo > 0.5 ? levelString : 'Level');

    r.endOrtho();
    r.setDepthTest(true);
    r.setAlphaTest(false);
    r.setLighting(true);
    return true;
  }

  // world.cpp:367-421
  renderGameOver(r) {
    const ticks = this.leveldemo;
    this.renderGame(r);

    r.setAlphaFunc('GEQUAL', 0.0625);
    r.setAlphaTest(true);
    r.setTexture(true);
    r.bindTexture('fonts');
    r.setDepthTest(false);
    r.setLighting(false);
    r.setColor(1.0, 0.0, 0.0, 1.0);
    r.beginOrtho(0, 640, 0, 480, -1, 1);

    const scale = ticks / 2.0;
    r.translate((640 - 176 * scale) / 2, (480 - 36 * scale) / 2, 0);
    r.scale(scale, scale, 1);
    r.drawBitmapText('Game Over');

    r.endOrtho();
    r.setDepthTest(true);
    r.setAlphaTest(false);
    r.setLighting(true);
    return true;
  }
}
