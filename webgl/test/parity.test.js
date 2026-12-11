import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  ASSET_MANIFEST,
  CROSSHAIR_HOTSPOT,
  PRIM_MODE,
  buildCrosshairRgba,
  buildFontGlyphs,
  decodeBmp,
  decodeWav,
  gameStrLen,
  parseMesh,
} from '../src/assets.js';
import { MAX_AL_SOURCES, SoundEngine } from '../src/audio.js';
import { Engine } from '../src/engine.js';
import {
  AiBonus,
  AiEnemy,
  AiExplosion,
  AiRock,
  EXPLOSION_UNIT_SPHERE,
  GameObject,
  REASON,
  ROCK_UNIT_SPHERE,
  SPHERE_PARTS,
  SPHERE_TEXCOORDS,
} from '../src/entities.js';
import { WebGLRenderer } from '../src/gl.js';
import { LightPool, MAX_DYNAMIC_LIGHTS } from '../src/lights.js';
import {
  PI,
  RAD2DEG,
  createMat4,
  createRng,
  createSeededRandom,
  sgMakeRotMat4,
  sgPreMultMat4,
  shipZRotDeg,
} from '../src/math.js';
import { HI_SCORE_KEY, createStorage } from '../src/storage.js';
import { MAX_NUM_STARS, STATE } from '../src/world.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, '..', 'data');

function readArrayBuffer(filePath) {
  const buf = fs.readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function createMemoryBacking() {
  const map = new Map();
  return {
    map,
    getItem(k) { return map.has(k) ? map.get(k) : null; },
    setItem(k, v) { map.set(k, String(v)); },
  };
}

let cachedSounds = null;
function loadAllSounds() {
  if (!cachedSounds) {
    cachedSounds = ASSET_MANIFEST.sounds.map((s) => ({
      name: s.name,
      wav: decodeWav(readArrayBuffer(path.join(DATA_DIR, s.file))),
    }));
  }
  const se = new SoundEngine({ createAudioContext: null });
  for (const s of cachedSounds) se.loadDecodedSound(s.name, s.wav);
  return se;
}

function makeEngine(seed = 12345, backing = createMemoryBacking()) {
  const engine = new Engine({
    sounds: loadAllSounds(),
    lights: new LightPool(),
    storage: createStorage(backing),
    rng: createRng(createSeededRandom(seed)),
  });
  engine.initialize();
  return { engine, backing };
}

test('assets: all 13 BMPs, 7 meshes, and 7 WAVs from init.py decode with exact specs', () => {
  assert.equal(ASSET_MANIFEST.textures.length, 13);
  assert.equal(ASSET_MANIFEST.meshes.length, 7);
  assert.equal(ASSET_MANIFEST.sounds.length, 7);

  for (const entry of ASSET_MANIFEST.textures) {
    const img = decodeBmp(readArrayBuffer(path.join(DATA_DIR, entry.file)), entry.alpha);
    assert.equal(img.width & (img.width - 1), 0, `${entry.file} POT width`);
    assert.equal(img.height & (img.height - 1), 0, `${entry.file} POT height`);
    assert.equal(img.channels, entry.alpha ? 4 : 3);
    assert.equal(img.data.length, img.width * img.height * img.channels);
    if (entry.alpha) {
      // Verify exact texturestore.cpp:107-108 alpha rule on every pixel
      for (let i = 0; i < img.data.length; i += 4) {
        const raw = (img.data[i] + img.data[i + 1] + img.data[i + 2]) * 2;
        const expected = raw > 128 ? 255 : raw;
        assert.equal(img.data[i + 3], expected);
      }
    }
  }

  // rocket.bmp orientation: v=0 (bottom/tail) is white, v=1 (top/nose) is red
  const rocket = decodeBmp(readArrayBuffer(path.join(DATA_DIR, 'rocket.bmp')), false);
  const tailIdx = (2 * rocket.width + 8) * 3;
  const noseIdx = (13 * rocket.width + 8) * 3;
  assert.ok(rocket.data[tailIdx] > 180 && rocket.data[tailIdx + 1] > 180 && rocket.data[tailIdx + 2] > 180);
  assert.ok(rocket.data[noseIdx] > 180 && rocket.data[noseIdx + 1] < 20 && rocket.data[noseIdx + 2] < 20);

  // Meshes: exact 0.2 point scaling, texture toggles, inherited color on smoke.mesh
  const meshes = new Map();
  for (const entry of ASSET_MANIFEST.meshes) {
    const m = parseMesh(fs.readFileSync(path.join(DATA_DIR, entry.file), 'utf8'));
    assert.ok(m.batches.length > 0, `${entry.file} batches`);
    meshes.set(entry.name, m);
  }
  const player = meshes.get('player');
  assert.equal(player.batches.length, 16);
  assert.equal(player.batches[0].texture, 'player_tga');
  assert.equal(player.batches[player.batches.length - 1].texture, null); // after etx
  assert.deepEqual(Array.from(player.finalColor), [0, 0, Math.fround(0.4), 1]);

  const smoke = meshes.get('smoke');
  assert.equal(smoke.batches.length, 1);
  assert.equal(smoke.batches[0].mode, PRIM_MODE.TRIANGLE_FAN);
  assert.equal(smoke.batches[0].colors, null); // inherits glColor4f from ai_smoke::render
  assert.equal(smoke.finalColor, null);
  assert.equal(smoke.batches[0].positions[0], Math.fround(-0.5 * 0.2));

  // Sounds: both 8-bit 11025Hz (phaser, boom) and 16-bit 22050/44100Hz WAVs decode cleanly
  const wavMap = new Map();
  for (const entry of ASSET_MANIFEST.sounds) {
    const w = decodeWav(readArrayBuffer(path.join(DATA_DIR, entry.file)));
    assert.equal(w.numChannels, 1);
    assert.ok(w.frameCount > 100);
    assert.ok(w.duration > 0.05);
    wavMap.set(entry.name, w);
  }
  assert.equal(wavMap.get('laser').bitsPerSample, 8);
  assert.equal(wavMap.get('laser').sampleRate, 11025);
  assert.equal(wavMap.get('ping').bitsPerSample, 16);
  assert.equal(wavMap.get('ping').sampleRate, 44100);

  // Crosshair XPM (engine.cpp:37-78)
  assert.deepEqual(CROSSHAIR_HOTSPOT, { x: 15, y: 9 });
  const cur = buildCrosshairRgba();
  assert.equal(cur.length, 32 * 32 * 4);
  // Center (15, 9) is '.' = opaque white; (15, 4) is 'X' = opaque black; (0, 0) = transparent
  assert.deepEqual(Array.from(cur.slice((9 * 32 + 15) * 4, (9 * 32 + 16) * 4)), [255, 255, 255, 255]);
  assert.deepEqual(Array.from(cur.slice((4 * 32 + 15) * 4, (4 * 32 + 16) * 4)), [0, 0, 0, 255]);
  assert.equal(cur[3], 0);
});

test('bitmap font & gamestrlen match world.cpp:58-65 and 601-670 (including unmapped ":" and "-" and "[" copyright)', () => {
  const glyphs = buildFontGlyphs();
  // Digits, space, dot
  for (const ch of '1234567890 .') {
    const g = glyphs[ch.charCodeAt(0)];
    assert.ok(g, `glyph '${ch}'`);
    assert.equal(g.width, 16);
    assert.equal(g.height, 32);
    assert.equal(g.advance, 16);
  }
  assert.equal(glyphs['1'.charCodeAt(0)].u0, 0);
  assert.equal(glyphs['0'.charCodeAt(0)].u0, 9 * 0.0625);
  assert.equal(glyphs[' '.charCodeAt(0)].u0, 10 * 0.0625);
  assert.equal(glyphs['.'.charCodeAt(0)].u0, 11 * 0.0625);

  // Lowercase 16x32, uppercase 32x32, '[' copyright 32x32
  assert.equal(glyphs['a'.charCodeAt(0)].width, 16);
  assert.equal(glyphs['z'.charCodeAt(0)].width, 16);
  assert.equal(glyphs['A'.charCodeAt(0)].width, 32);
  assert.equal(glyphs['Z'.charCodeAt(0)].width, 32);
  assert.equal(glyphs['['.charCodeAt(0)].width, 32);

  // ':' and '-' are unmapped (0-width display list), matching "HighScore 2716" in screenshot1.jpg
  assert.equal(glyphs[':'.charCodeAt(0)], null);
  assert.equal(glyphs['-'.charCodeAt(0)], null);

  assert.equal(gameStrLen('Level'), 96);
  assert.equal(gameStrLen('Game Over'), 176);
  assert.equal(gameStrLen('HighScore: 0'), 2 * 32 + 10 * 16);

  // Verify rock vs explosion unit_sphere vertices 1, 9, 17 difference
  assert.equal(ROCK_UNIT_SPHERE[1 * 3 + 1], 0.5);
  assert.equal(ROCK_UNIT_SPHERE[9 * 3 + 1], 0.5);
  assert.equal(ROCK_UNIT_SPHERE[17 * 3 + 1], 0.5);
  assert.equal(EXPLOSION_UNIT_SPHERE[1 * 3 + 1], Math.fround(0.7));
  assert.equal(EXPLOSION_UNIT_SPHERE[9 * 3 + 1], Math.fround(0.7));
  assert.equal(EXPLOSION_UNIT_SPHERE[17 * 3 + 1], Math.fround(0.7));
});

test('intro -> starting_level -> finish_not state machine, starfield, and 13s banner cycle', () => {
  const { engine } = makeEngine(42);
  const w = engine.world;

  assert.equal(w.level, 0);
  assert.equal(w.finished, STATE.INTRO);
  assert.equal(w.enemies, 10);
  assert.equal(w.objects.length, 10);
  assert.equal(w.stars.length, MAX_NUM_STARS * 3);
  assert.equal(w.stars[2], -6.0);

  // Intro leveldemo wraps modulo 2.0 (pulsing "Press Fire to Begin")
  engine.stepTicks(205);
  assert.equal(w.finished, STATE.INTRO);
  assert.ok(w.leveldemo > 0 && w.leveldemo < 0.1);

  // Left click transitions immediately to Level 1 starting_level (4 rocks + 1 player)
  engine.setMouseButton(0, true);
  engine.stepTick();
  engine.setMouseButton(0, false);
  assert.equal(w.level, 1);
  assert.equal(w.finished, STATE.STARTING_LEVEL);
  assert.equal(w.enemies, 4);
  assert.equal(w.objects.length, 5);
  assert.equal(w.displayText, 'Prepare to Die Human');
  assert.equal(w.player, null); // player pointer set on first ai_player::update after starting_level

  // starting_level runs for 101 ticks (0.01 * 101 > 1.0)
  engine.stepTicks(50);
  assert.equal(w.finished, STATE.STARTING_LEVEL);
  engine.stepTicks(51);
  assert.equal(w.finished, STATE.FINISH_NOT);
  assert.equal(w.leveldemo, 0);

  // Move rocks away from center so idle ship isn't killed during 15s banner cycle check
  for (const obj of w.objects) {
    if (obj.ai.kind === 'rock') {
      obj.pos[13] = 2.0;
      obj.vel[0] = 0.001;
      obj.vel[1] = 0;
      obj.ai.initialized = true;
      obj.width = 0.3;
    }
  }
  const seenBanners = [w.displayText];
  for (let i = 0; i < 1500; i++) {
    engine.stepTick();
    if (seenBanners[seenBanners.length - 1] !== w.displayText) {
      seenBanners.push(w.displayText);
    }
  }
  assert.deepEqual(seenBanners, [
    'Prepare to Die Human',
    'HighScore: 0',
    'Yet Another Asteroids Clone',
    'Level 1',
    'HighScore: 0',
  ]);
});

test('player 360-degree mouse steering, thrust cap, wrap-around, and thruster sound', () => {
  for (let deg = 0; deg < 360; deg += 45) {
    const { engine } = makeEngine(100 + deg);
    engine.startLevel(1);
    engine.world.objects = [engine.world.objects[0]]; // isolate player
    engine.world.enemies = 1;
    engine.stepTicks(101); // finish starting_level

    const rad = (deg * PI) / 180;
    const sx = 512 + Math.round(250 * Math.cos(rad));
    const sy = 384 - Math.round(250 * Math.sin(rad));
    engine.setMousePosition(sx, sy);
    engine.stepTicks(350);

    const p = engine.world.player;
    const zrot = shipZRotDeg(p.pos);
    const fx = Math.sin(zrot / RAD2DEG);
    const fy = -Math.cos(zrot / RAD2DEG);
    const tx = engine.mouse.x * 0.0065;
    const ty = -engine.mouse.y * 0.0065;
    const tl = Math.hypot(tx, ty);
    const dot = fx * (tx / tl) + fy * (ty / tl);
    assert.ok(dot > 0.999, `deg=${deg} dot=${dot}`);
  }

  // Thrust cap at maxvel=0.025, dual exhaust smoke, thruster sound looping at pitch=1.5, and wrap
  const { engine } = makeEngine(777);
  engine.startLevel(1);
  engine.world.objects = [engine.world.objects[0]];
  engine.world.enemies = 1;
  engine.stepTicks(101);
  engine.setMousePosition(512, 0); // straight up (+Y = +2.496)
  engine.setMouseButton(2, true);
  engine.stepTicks(110);

  const p = engine.world.player;
  const speed = Math.hypot(p.vel[0], p.vel[1]);
  assert.ok(Math.abs(speed - 0.025) < 1e-4, `speed=${speed}`);
  assert.ok(engine.sounds.getActiveSources().some((s) => s.name === 'thruster' && s.looping && s.pitch === 1.5));
  assert.ok(engine.world.noncollidableObjects.some((o) => o.ai.kind === 'smoke'));

  // Release thruster: frictionless inertia coasts past y = +2.5 and wraps to y = -2.5,
  // and thruster sound stops immediately.
  engine.setMouseButton(2, false);
  let wrapped = false;
  let prevY = p.pos[13];
  for (let i = 0; i < 200; i++) {
    engine.stepTick();
    if (i === 0) {
      assert.ok(!engine.sounds.getActiveSources().some((s) => s.name === 'thruster'));
    }
    if (p.pos[13] < prevY - 4.0) wrapped = true;
    prevY = p.pos[13];
  }
  assert.ok(wrapped, 'ship wrapped vertically across [-2.5, 2.5]');
});

test('twin lasers, 3-tier rock splitting, score rolling, and Level 1 -> Level 2 preserving health', () => {
  const { engine } = makeEngine(99);
  const w = engine.world;
  // Transition from intro -> Level 1 via fire button (sets _nextLevel = 2)
  engine.setMouseButton(0, true);
  engine.stepTick();
  engine.setMouseButton(0, false);
  const playerObj = w.objects[0];
  playerObj.ai.health = 7.25;

  // Replace rocks with one scale=2.4 rock right above player
  const rockObj = new GameObject();
  rockObj.pos[12] = 0;
  rockObj.pos[13] = 1.2;
  rockObj.pos[14] = -6;
  rockObj.side = 1;
  rockObj.ai = new AiRock(engine, 2.4);
  rockObj.ai.master = rockObj;
  w.objects = [playerObj, rockObj];
  w.enemies = 1;

  engine.stepTicks(101); // finish starting_level
  engine.setMousePosition(512, 100);

  // Fire one twin-laser volley: -2 tScore, 2 lasers, 2 red lights allocated
  engine.setMouseButton(0, true);
  engine.stepTick();
  engine.setMouseButton(0, false);
  assert.equal(w.tScore, -2);
  assert.equal(engine.lights.freeCount, MAX_DYNAMIC_LIGHTS - 2);

  // Second volley after 600ms reload kills the 2.4 HP rock (4 * 1.0 = 4.0 dmg)
  engine.stepTicks(60);
  engine.setMouseButton(0, true);
  engine.stepTick();
  engine.setMouseButton(0, false);
  engine.stepTicks(30);

  // Rock (2.4) awarded trunc((4-2.4)*10) = 16 pts and split into two scale=1.2 rocks
  assert.equal(w.tScore, -4 + 16);
  const childRocks = w.objects.filter((o) => o.ai.kind === 'rock' && o.collidable);
  assert.equal(childRocks.length, 2);
  assert.ok(Math.abs(childRocks[0].ai.scale - 1.2) < 1e-6);

  // Wait for parent shatter to finish (26 ticks) -> enemies drops from 3 to 2
  engine.stepTicks(30);
  assert.equal(w.enemies, 2);
  // Score rolls by +1/tick to catch up with tScore = 12
  assert.equal(w.score, 12);

  // Split one 1.2 rock -> two 0.6 grandchildren; kill all grandchildren (0.6/2=0.3 < 0.5 -> no split)
  for (const r of [...w.objects]) {
    if (r.ai.kind === 'rock' && r.collidable) r.ai.callback(REASON.SHOT, 10, null);
  }
  engine.stepTicks(30);
  const grandRocks = w.objects.filter((o) => o.ai.kind === 'rock' && o.collidable);
  assert.equal(grandRocks.length, 4);
  assert.ok(Math.abs(grandRocks[0].ai.scale - 0.6) < 1e-6);

  for (const r of grandRocks) r.ai.callback(REASON.SHOT, 10, null);
  engine.stepTicks(30);
  assert.equal(w.enemies, 0);

  // First CheckLevelCallback shows "Level Completed", next one (1s later) advances to Level 2
  let sawCompleted = false;
  for (let i = 0; i < 250 && w.level === 1; i++) {
    engine.stepTick();
    if (w.displayText === 'Level Completed') sawCompleted = true;
  }
  assert.ok(sawCompleted);
  assert.equal(w.level, 2);
  assert.equal(w.finished, STATE.STARTING_LEVEL);
  assert.equal(w.enemies, 6); // level*2 + 2 = 6
  assert.equal(w.objects[0].ai.health, 7.25); // health preserved across levels
  assert.equal(w.objects[0].ai.gun[2], null); // center bonus gun resets on new level
  assert.equal(engine.lights.freeCount, MAX_DYNAMIC_LIGHTS);
  // 15 free sources + 1 exclusive thruster reserved by Level 2 player = 16
  assert.equal(engine.sounds.freeSources.length, MAX_AL_SOURCES - 1);
});

test('20s Jolt bonus pickups (Vulcan & Rocketlauncher) and 30s enemy AI + collision damage', () => {
  const { engine } = makeEngine(2001);
  const w = engine.world;
  engine.startLevel(1);
  engine.stepTicks(101);

  // Verify CheckLevelCallback spawns bonus at 20s and enemy at 30s
  // Park rocks far and keep player safe at origin by marking initial rocks tiny/far
  for (const obj of w.objects) {
    if (obj.ai.kind === 'rock') {
      obj.vel[0] = 0.0001;
      obj.vel[1] = 0;
      obj.pos[13] = 2.1;
    }
  }
  engine.stepTicks(2010);
  assert.ok(w.objects.some((o) => o.ai.kind === 'bonus'), 'bonus spawned at 20s');
  engine.stepTicks(1010);
  assert.ok(w.objects.some((o) => o.ai.kind === 'enemy'), 'enemy spawned at 30s');

  // Test Vulcan bonus pickup (type=0): blue shockwave + "Vulcan" text + 0.3 dmg tracers + 0 score cost
  const p = w.player;
  p.pos[12] = 0; p.pos[13] = 0; p.vel[0] = 0; p.vel[1] = 0;
  const bonusV = new GameObject();
  bonusV.pos[12] = 0.05; bonusV.pos[13] = 0; bonusV.pos[14] = -6;
  bonusV.width = 0.1; bonusV.side = 3;
  const bonusVAi = new AiBonus(engine, bonusV);
  bonusVAi.type = 0;
  w.addObject(bonusV);
  engine.stepTick();

  assert.equal(p.ai.gun[2].kind, 'vulcangun');
  assert.ok(w.noncollidableObjects.some((o) => o.ai.kind === 'sillytext' && o.ai.text === 'Vulcan'));
  assert.ok(w.noncollidableObjects.some((o) => o.ai.kind === 'explosion' && o.ai.b === 1.0));

  // Fire vulcan (without laser cost by checking gun[2] directly + LMB)
  const vulcanObj = w.noncollidableObjects.find((o) => o.ai.kind === 'vulcan');
  assert.ok(vulcanObj);
  engine.setMouseButton(0, true);
  engine.stepTicks(16); // fires at tick 0, 5, 10, 15 -> 4 rounds
  engine.setMouseButton(0, false);
  assert.ok(vulcanObj.ai.numammo >= 3);
  assert.ok(engine.sounds.getActiveSources().some((s) => s.name === 'vulcan' && s.looping));

  // Swap to Rocketlauncher bonus (type=1): orphaned vulcan ammo persists & stops sound
  const bonusR = new GameObject();
  bonusR.pos[12] = p.pos[12]; bonusR.pos[13] = p.pos[13]; bonusR.pos[14] = -6;
  bonusR.width = 0.1; bonusR.side = 3;
  const bonusRAi = new AiBonus(engine, bonusR);
  bonusRAi.type = 1;
  w.addObject(bonusR);
  engine.stepTick();
  assert.equal(p.ai.gun[2].kind, 'rocketlauncher');
  assert.ok(w.noncollidableObjects.some((o) => o.ai.kind === 'sillytext' && o.ai.text === 'Rocketlauncher'));
  engine.stepTicks(6);
  assert.ok(!engine.sounds.getActiveSources().some((s) => s.name === 'vulcan'));

  // Fire rocket directly into a 5.0 HP enemy -> 1-shot kill (+100 tScore + "100" text + yellow explosion)
  p.pos[12] = 0; p.pos[13] = 0; p.vel[0] = 0; p.vel[1] = 0;
  // Reset orientation to identity (pointing +Y)
  p.pos.set(createMat4());
  p.pos[14] = -6;
  const enemy = new GameObject();
  enemy.pos[12] = 0; enemy.pos[13] = 0.5; enemy.pos[14] = -6;
  enemy.width = 0.2; enemy.side = 2;
  enemy.ai = new AiEnemy(engine);
  enemy.ai.master = enemy;
  w.addObject(enemy);
  const enemiesBefore = w.enemies + 1;
  w.enemies = enemiesBefore;
  const scoreBefore = w.tScore;

  engine.setMousePosition(512, 0);
  engine.setMouseButton(0, true);
  engine.stepTick(); // fires rocket (-1) + lasers (-2)
  engine.setMouseButton(0, false);
  const rocketObj = w.objects.find((o) => o.ai.kind === 'rocket') ||
    w.noncollidableObjects.find((o) => o.ai.kind === 'rocket');
  assert.ok(rocketObj, 'rocket spawned');
  const v0 = Math.abs(rocketObj.vel[1]);
  engine.stepTick();
  assert.ok(Math.abs(Math.abs(rocketObj.vel[1]) - v0 * 1.03) < 1e-6, 'rocket accelerates 1.03x/tick');

  // Remove the twin lasers so only the rocket hits the enemy
  for (const o of w.noncollidableObjects) {
    if (o.ai.kind === 'laser') o.dying = true;
  }
  engine.stepTicks(30);
  assert.equal(enemy.dying, true);
  assert.equal(w.tScore, scoreBefore - 1 + 100);
  assert.ok(w.noncollidableObjects.some((o) => o.ai.kind === 'sillytext' && o.ai.text === '100'));
});

test('game over -> intro updates & persists hi_score to localStorage (with restricted-storage fallback)', () => {
  const backing = createMemoryBacking();
  const { engine } = makeEngine(314, backing);
  const w = engine.world;

  // Enter level 1, finish start animation (101 ticks), run 1 gameplay tick to bind w.player
  engine.setMouseButton(0, true);
  engine.stepTick();
  engine.setMouseButton(0, false);
  engine.stepTicks(102);
  w.tScore = 432;

  // Exact health === 0 does NOT kill player (aiplayer.cpp:293 is strictly `health < 0`)
  w.player.ai.callback(REASON.SHOT, 10.0, null);
  assert.equal(w.player.ai.health, 0);
  engine.stepTick();
  assert.equal(w.finished, STATE.FINISH_NOT);

  // Drop below 0 (e.g. colliding with rock deals rock.health * 3) -> finishing_gameover for 3.0s
  w.player.ai.callback(REASON.SHOT, 0.1, null);
  engine.stepTick();
  assert.equal(w.finished, STATE.FINISHING_GAMEOVER);
  assert.equal(w.player, null);

  // Run 301 ticks -> returns to level 0 intro, updates hiScore, writes localStorage
  engine.stepTicks(301);
  assert.equal(w.level, 0);
  assert.equal(w.finished, STATE.INTRO);
  assert.equal(w.hiScore, 432);
  assert.equal(w.score, 0);
  assert.equal(w.tScore, 0);
  assert.equal(backing.getItem(HI_SCORE_KEY), '432');

  // Fresh Engine instance (simulating page reload) restores hiScore=432 from localStorage
  const reloaded = makeEngine(999, backing).engine;
  assert.equal(reloaded.world.hiScore, 432);

  // Lower score run does not overwrite existing hiScore
  reloaded.setMouseButton(0, true);
  reloaded.stepTick();
  reloaded.setMouseButton(0, false);
  reloaded.stepTicks(101);
  reloaded.world.tScore = 120;
  reloaded.handleEscape();
  assert.equal(reloaded.world.level, 0);
  assert.equal(reloaded.world.hiScore, 432);
  assert.equal(backing.getItem(HI_SCORE_KEY), '432');

  // Higher score run + Escape updates and persists hiScore
  reloaded.setMouseButton(0, true);
  reloaded.stepTick();
  reloaded.setMouseButton(0, false);
  reloaded.stepTicks(101);
  reloaded.world.tScore = 987;
  reloaded.handleEscape();
  assert.equal(reloaded.world.hiScore, 987);
  assert.equal(backing.getItem(HI_SCORE_KEY), '987');

  // Throwing storage gracefully falls back to in-memory without crashing
  const brokenStorage = createStorage({
    getItem() { throw new Error('SecurityError'); },
    setItem() { throw new Error('QuotaExceededError'); },
  });
  assert.equal(brokenStorage.loadHiScore(), 0);
  assert.equal(brokenStorage.saveHiScore(555), 555);
  assert.equal(brokenStorage.loadHiScore(), 555);
});

test('light pool (7 slots) and sound pool (16 sources) never leak under saturation', () => {
  const { engine } = makeEngine(555);
  const w = engine.world;
  engine.startLevel(1);
  engine.stepTicks(101);

  // Spawn 12 attenuated explosions simultaneously (exceeding 7 dynamic lights & stressing 16 sounds)
  const ping = engine.sounds.getSound('ping');
  for (let i = 0; i < 12; i++) {
    const exp = new AiExplosion(engine, 2, ping, 0.9, 2.0, 0.02);
    const to = new GameObject();
    to.collidable = false;
    to.ai = exp;
    exp.master = to;
    to.pos[14] = -6;
    w.addObject(to);
  }
  assert.equal(engine.lights.freeCount, 0);
  engine.stepTicks(25); // all 12 explosions expire (counter > 2.0) and release lights/sounds
  assert.equal(engine.lights.freeCount, MAX_DYNAMIC_LIGHTS);
  // 15 free sources + 1 exclusive thruster held by living player = 16
  assert.equal(engine.sounds.freeSources.length, MAX_AL_SOURCES - 1);

  // Verify sgPreMultMat4 preserves translation across 1000 rotations
  const m = createMat4();
  m[12] = 1.5; m[13] = -0.75; m[14] = -6;
  const r = createMat4();
  sgMakeRotMat4(r, 2.3, 0.4, 0.7, 0.2);
  for (let i = 0; i < 1000; i++) sgPreMultMat4(m, r);
  assert.equal(m[12], 1.5);
  assert.equal(m[13], -0.75);
  assert.equal(m[14], -6);
  const col0Len = Math.hypot(m[0], m[1], m[2]);
  assert.ok(Math.abs(col0Len - 1) < 1e-3, `orthonormality=${col0Len}`);
});

test('deferred WebAudio resume starts both looping thruster and in-flight one-shot sources, and frame() clamps tab sleep', async () => {
  let resolveResume;
  const started = [];
  const fakeCtx = {
    state: 'suspended',
    destination: {},
    resume() {
      return new Promise((res) => {
        resolveResume = () => {
          fakeCtx.state = 'running';
          res();
        };
      });
    },
    createBuffer(numChannels, frameCount, sampleRate) {
      return { numChannels, frameCount, sampleRate, copyToChannel() {} };
    },
    createBufferSource() {
      const node = {
        buffer: null,
        loop: false,
        playbackRate: { value: 1 },
        onended: null,
        connect() {},
        disconnect() {},
        start(when, offset = 0) {
          started.push({
            when,
            offset,
            loop: node.loop,
            rate: node.playbackRate.value,
            frames: node.buffer.frameCount,
          });
        },
        stop() {},
      };
      return node;
    },
    createGain() {
      return { gain: { value: 1 }, connect() {}, disconnect() {} };
    },
  };

  const sounds = new SoundEngine({ createAudioContext: () => fakeCtx });
  sounds.loadDecodedSound('laser', {
    numChannels: 1,
    sampleRate: 1000,
    bitsPerSample: 8,
    frameCount: 200,
    duration: 0.2,
    channels: [new Float32Array(200)],
  });
  sounds.loadDecodedSound('thruster', {
    numChannels: 1,
    sampleRate: 1000,
    bitsPerSample: 16,
    frameCount: 1000,
    duration: 1.0,
    channels: [new Float32Array(1000)],
  });

  sounds.unlock(); // gesture triggers suspended AudioContext.resume()
  const thr = sounds.getExclusive(sounds.getSound('thruster'));
  sounds.setLooping(thr, true);
  sounds.setGain(thr, 20.0); // aiplayer.cpp:131 -> clamped to 1.0
  sounds.setPitch(thr, 1.5); // aiplayer.cpp:132
  sounds.sourcePlay(thr);

  const las = sounds.getExclusive(sounds.getSound('laser'));
  sounds.sourcePlay(las);
  sounds.advanceClock(40); // 40ms elapsed while resume() is in flight
  assert.equal(started.length, 0);

  resolveResume();
  await Promise.resolve();
  assert.equal(started.length, 2);
  const thrNode = started.find((s) => s.loop);
  const lasNode = started.find((s) => !s.loop);
  assert.equal(thrNode.rate, 1.5);
  assert.equal(thrNode.offset, 0);
  assert.ok(Math.abs(lasNode.offset - 0.04) < 1e-6, `offset=${lasNode.offset}`);

  // 100 Hz fixed-step frame() clamps large tab-sleep deltas to 250ms (25 ticks)
  const backing = createMemoryBacking();
  const { engine } = makeEngine(777, backing);
  engine.frame(1000);
  assert.equal(engine.world.leveltime, 0);
  engine.frame(6000); // 5s background tab pause -> clamped to 25 ticks
  assert.equal(engine.world.leveltime, 25);

  // Mid-run persistPendingHiScore writes storage without altering in-run HUD hiScore
  engine.startLevel(1);
  engine.world.tScore = 640;
  engine.world.persistPendingHiScore();
  assert.equal(engine.world.hiScore, 0);
  assert.equal(backing.getItem(HI_SCORE_KEY), '640');
});

test('WebGL world spatial grid matches linear lowest-index collision & WebGLRenderer caches static sphere buffers and GL state', () => {
  const { engine } = makeEngine(999);
  const world = engine.world;
  world.flushLevel();
  const rng = createRng(createSeededRandom(12345));

  for (let i = 0; i < 120; i++) {
    const o = new GameObject();
    o.side = i % 3;
    o.width = 0.25 + (i % 4) * 0.05;
    o.collidable = i % 17 !== 0;
    o.dying = i % 23 === 0;
    o.pos[12] = rng.random() * 6.4 - 3.2;
    o.pos[13] = rng.random() * 4.8 - 2.4;
    world.addObject(o);
  }
  world._buildObjGrid();

  for (let q = 0; q < 50; q++) {
    const probe = new GameObject();
    probe.side = q % 3;
    probe.width = 0.2;
    probe.pos[12] = rng.random() * 6.4 - 3.2;
    probe.pos[13] = rng.random() * 4.8 - 2.4;

    const gridHit = world.checkCollisions(probe);
    let linearHit = null;
    for (let i = 0; i < world.objects.length; i++) {
      const obj = world.objects[i];
      if (obj !== probe && obj.overlapping(probe)) {
        linearHit = obj;
        break;
      }
    }
    assert.equal(gridHit, linearHit, `probe ${q} collision mismatch`);
  }

  // Mock WebGL context verifying static buffer caching & redundant GL call elimination.
  let staticUploads = 0;
  let dynUploads = 0;
  let texBinds = 0;
  let uniform1iCalls = 0;
  const bufUses = new Map();
  const mockGl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    STREAM_DRAW: 0x88e0,
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    DEPTH_TEST: 0x0b71,
    BLEND: 0x0be2,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    CCW: 0x0901,
    BACK: 0x0405,
    CULL_FACE: 0x0b44,
    LEQUAL: 0x0203,
    FLOAT: 0x1406,
    UNSIGNED_BYTE: 0x1401,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    TRIANGLE_FAN: 0x0006,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    createShader: () => ({}),
    deleteShader() {},
    shaderSource() {},
    compileShader() {},
    getShaderParameter: () => true,
    createProgram: () => ({}),
    attachShader() {},
    bindAttribLocation() {},
    linkProgram() {},
    getProgramParameter: () => true,
    useProgram() {},
    getUniformLocation: (_p, name) => name,
    createBuffer: () => ({ id: bufUses.size + 1 }),
    bindBuffer() {},
    bufferData(_t, _d, usage) {
      if (usage === 0x88e4) staticUploads++;
      else dynUploads++;
    },
    createTexture: () => ({ tex: true }),
    bindTexture() { texBinds++; },
    texImage2D() {},
    generateMipmap() {},
    texParameteri() {},
    pixelStorei() {},
    viewport() {},
    clearColor() {},
    clearDepth() {},
    depthFunc() {},
    enable() {},
    disable() {},
    blendFunc() {},
    frontFace() {},
    cullFace() {},
    activeTexture() {},
    clear() {},
    uniform1i() { uniform1iCalls++; },
    uniform1f() {},
    uniform1fv() {},
    uniform3f() {},
    uniform3fv() {},
    uniform4fv() {},
    uniformMatrix3fv() {},
    uniformMatrix4fv() {},
    vertexAttrib3f() {},
    vertexAttrib4f() {},
    vertexAttrib4fv() {},
    enableVertexAttribArray() {},
    disableVertexAttribArray() {},
    vertexAttribPointer() {},
    drawArrays() {},
    drawElements() {},
  };
  const canvas = { width: 640, height: 480, getContext: () => mockGl };
  const glr = new WebGLRenderer(canvas, new LightPool());
  glr.uploadTexture('rock', { width: 1, height: 1, channels: 4, data: new Uint8Array([255, 255, 255, 255]) });

  const staticBefore = staticUploads;
  const dynBefore = dynUploads;
  const pts = new Float32Array(ROCK_UNIT_SPHERE);
  for (let frame = 0; frame < 3; frame++) {
    glr.beginFrame();
    for (let k = 0; k < 10; k++) {
      glr.pushMatrix();
      glr.translate(k * 0.1, 0, -6);
      glr.setTexture(true);
      glr.bindTexture('rock');
      glr.drawSphere(pts, ROCK_UNIT_SPHERE, SPHERE_TEXCOORDS, SPHERE_PARTS);
      glr.popMatrix();
    }
    assert.equal(glr._mvDepth, 0);
  }
  // Only 6 static uploads once (normals, uvs, 4 part index buffers), 30 dynamic point uploads (10 rocks x 3 frames), and 1 bindTexture!
  assert.equal(staticUploads - staticBefore, 6);
  assert.equal(dynUploads - dynBefore, 30);
  assert.equal(texBinds, 1); // 1 in uploadTexture; bindTexture('rock') reuses bound texture!
  assert.ok(uniform1iCalls <= 6, `expected cached uniform1i calls, got ${uniform1iCalls}`);
});
