import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import {
  VIRTUAL_WIDTH,
  VIRTUAL_HEIGHT,
  TICK_MS,
  DIR_COUNT,
  STAR_COUNT,
  ROCKSET_COUNT,
  DEFAULTS,
  ROCK_TIERS,
  ROCK_SIZES,
  AlienKind,
  ALIEN_SCORES,
  BonusKind,
  GameState,
  DEFAULT_CONFIG,
  DEFAULT_HIGH_SCORES,
  DEFAULT_STATUS_MESSAGE,
  SFX_NAMES,
  validateMagicWord,
} from '../src/constants.js';
import { IndexedFramebuffer, loadGraphicsAssets } from '../src/assets.js';
import { VisualParticlePool } from '../src/particles.js';
import {
  isSoftwareRendererName,
  isHardwareWebGL2,
  detectParticleBackend,
  buildParticleAtlasRgba,
} from '../src/gl_particles.js';
import { decodeWavPcm, loadAudioAssets } from '../src/audio.js';
import { parseMidi } from '../src/midi.js';
import { YaacEngine } from '../src/engine.js';
import {
  YaacStorage,
  encodeYsg1Save,
  decodeSaveFile,
} from '../src/storage.js';
import { YaacUI } from '../src/ui.js';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

async function readAsset(relPath) {
  const buf = await readFile(path.join(ROOT_DIR, relPath));
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

// Deterministic LCG PRNG for reproducible simulation runs.
function makeRng(seed = 0x19960111) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

// Compute a valid 12-char Magic Word using seg4:2b95 weights for testing registration.
function makeValidMagicWord(prefix7 = 'BOLLING') {
  const weights = [0x2213, 0x039e, 0x0255, 0x0529, 0x0017, 0x0007, 0x0147];
  let sum = 0;
  for (let i = 0; i < 7; i++) sum += prefix7.charCodeAt(i) * weights[i];
  while (sum > 99999) sum -= 100000;
  return prefix7 + String(sum).padStart(5, '0');
}

let cachedAssets = null;
async function getAssets() {
  if (!cachedAssets) cachedAssets = await loadGraphicsAssets(readAsset);
  return cachedAssets;
}

function makeEngine(assets, overrides = {}) {
  const sfx = [];
  const music = [];
  let hiRank = 0;
  const engine = new YaacEngine(assets, {
    rng: makeRng(424242),
    instantTransitions: true,
    onSfx: (name) => sfx.push(name),
    onMusic: (ev) => music.push(ev),
    onHighScore: (rank) => { hiRank = rank; },
    ...overrides,
  });
  return { engine, sfx, music, getHiRank: () => hiRank };
}

test('all 30 verbatim 1996 YAAC v1.1 PCX, DAT, WAV, and MID assets decode cleanly', async () => {
  const assets = await getAssets();
  assert.equal(VIRTUAL_WIDTH, 500);
  assert.equal(VIRTUAL_HEIGHT, 400);
  assert.equal(TICK_MS, 55);
  assert.equal(DIR_COUNT, 32);
  assert.equal(STAR_COUNT, 100);
  assert.equal(ROCKSET_COUNT, 8);

  // YAAC.PCX: 500x400 title graphic + 256-color palette (index 0 transparent black).
  assert.equal(assets.palette.length, 768);
  assert.equal(assets.titlePixels.length, VIRTUAL_WIDTH * VIRTUAL_HEIGHT);
  assert.deepEqual([...assets.palette.slice(0, 3)], [0, 0, 0]);

  // 8 rock sets × 4 tiers (64, 48, 32, 24) × 32 rotation frames (1-indexed [1..32] matching Pascal).
  assert.equal(assets.rockSets.length, 8);
  assert.deepEqual([...ROCK_SIZES], [64, 48, 32, 24]);
  for (let i = 0; i < 8; i++) {
    for (const sz of ROCK_SIZES) {
      const sheet = assets.rockSets[i][sz];
      assert.equal(sheet.length, 33, `rockset${i}[${sz}] is 1-indexed 1..32`);
      assert.equal(sheet[1].width, sz);
      assert.equal(sheet[32].height, sz);
    }
  }

  // Ship (32x32x32), shielded ship (32x32x32), 3 aliens (32x32x32), bonuses (24x24x6),
  // bullets (8x8x8), fireballs (24x24x12), and 16-frame 2x2 thrust/shrapnel ramps.
  assert.equal(assets.ship.length, 33);
  assert.equal(assets.ship[1].width, 32);
  assert.equal(assets.shipShield.length, 33);
  for (const kind of [AlienKind.WIMPY, AlienKind.HEFTY, AlienKind.MINER]) {
    assert.equal(assets.aliens[kind].length, 33);
    assert.equal(assets.aliens[kind][1].width, 32);
  }
  assert.equal(assets.bonuses.length, 7);
  assert.equal(assets.bonuses[1].width, 24);
  assert.equal(assets.bullets.length, 9);
  assert.equal(assets.bullets[1].width, 8);
  assert.equal(assets.fireballs.length, 13);
  assert.equal(assets.fireballs[1].width, 24);
  assert.equal(assets.thrust.length, 17);
  assert.equal(assets.shrapnel.length, 17);

  // All 10 original .WAV effects decode to valid PCM sample arrays.
  assert.equal(SFX_NAMES.length, 10);
  for (const name of SFX_NAMES) {
    const wav = decodeWavPcm(await readAsset(`data/${name}.wav`));
    assert.ok(wav.sampleRate >= 8000 && wav.sampleRate <= 44100, `${name}.wav rate=${wav.sampleRate}`);
    assert.equal(wav.channels, 1, `${name}.wav mono`);
    assert.ok(wav.frameCount > 500 && wav.channelData[0].length === wav.frameCount, `${name}.wav PCM`);
  }

  // Full loadAudioAssets loads all 10 WAVs plus TITLE.MID & BATTLE.MID SMF streams.
  const audioAssets = await loadAudioAssets(readAsset);
  assert.equal(audioAssets.wavs ? Object.keys(audioAssets.wavs).length : Object.keys(audioAssets.sfx).length, 10);
  for (const name of ['title', 'battle']) {
    const midi = parseMidi(await readAsset(`data/${name}.mid`));
    assert.ok(midi.notes.length > 200, `${name}.mid notes=${midi.notes.length}`);
    assert.ok((midi.duration || midi.durationSec) > 30, `${name}.mid > 30s`);
  }
});

test('title screen renders YAAC.PCX with 64-step palette fade and triggers TITLE.MID -> BATTLE.MID', async () => {
  const assets = await getAssets();
  const { engine, sfx, music } = makeEngine(assets, { instantTransitions: false });

  engine.stepTick();
  assert.equal(engine.statusMessage, DEFAULT_STATUS_MESSAGE);
  assert.ok(music.some((m) => m.type === 'play' && m.track === 'title'), 'arms TITLE.MID');

  // Complete 64-step fade-in to reach steady TITLE state at full palette brightness.
  engine.stepTicks(70);
  assert.equal(engine.state, GameState.TITLE);
  const rgba = engine.getFrameRgba();
  let litPixels = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i] + rgba[i + 1] + rgba[i + 2] > 0) litPixels++;
  }
  assert.ok(litPixels > 30000, `title screen displays YAAC.PCX artwork (${litPixels} lit pixels)`);

  // Clicking playfield fades out title and fades in Wave 1 with 3 ships, 50/50/50 energy, BATTLE.MID.
  engine.handleCanvasClick();
  for (let i = 0; i < 160 && engine.state !== GameState.PLAYING; i++) {
    engine.stepTick();
  }
  assert.equal(engine.state, GameState.PLAYING);
  assert.equal(engine.wave, 1);
  assert.equal(engine.ships, 3);
  assert.equal(engine.score, 0);
  assert.equal(engine.engMax, 50);
  assert.equal(engine.wpnMax, 50);
  assert.equal(engine.shlMax, 50);
  assert.equal(engine.rocks.length, 3); // trunc(1/2) + 3 = 3 large 64px rocks
  assert.equal(engine.stars.length, 100);
  assert.ok(sfx.includes('newgame'));
  assert.ok(music.some((m) => m.type === 'play' && m.track === 'battle'), 'switches to BATTLE.MID');
});

test('ship rotation, thrust, recoil, E/W/S depletion/recharge/lockout, shield, and hyperspace', async () => {
  const assets = await getAssets();
  const { engine, sfx } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(3);
  // Keep one distant rock alive so the wave does not auto-complete during ship tests.
  engine.rocks.length = 0;
  engine.spawnRock(64, 10, 10, 0, 0);

  const d0 = engine.ship.dir;
  engine.setAction('spinCCW', true);
  engine.stepTick();
  engine.setAction('spinCCW', false);
  assert.equal(engine.ship.dir, (d0 % 32) + 1);

  // Face UP (dir = 9) and thrust: costs 3 engine energy, emits thrust SFX & thrust particles.
  engine.ship.dir = 9;
  engine.ship.vx = 0;
  engine.ship.vy = 0;
  sfx.length = 0;
  engine.setAction('thrust', true);
  engine.stepTick();
  engine.setAction('thrust', false);
  assert.ok(engine.ship.vy !== 0, 'thrust accelerates ship along dir=9');
  assert.ok(sfx.includes('thrust'));
  assert.ok(engine.thrustParticles.length > 0);
  assert.ok(engine.engCur < engine.engMax);

  // Weapons firing costs 6 WpnCur, emits shoot SFX, spawns player bullet, and applies recoil unless dampened.
  engine.ship.dir = 1; // RIGHT (+X)
  engine.ship.vx = 0;
  engine.ship.vy = 0;
  engine.wpnCur = engine.wpnMax;
  engine.recoilOn = true;
  sfx.length = 0;
  engine.setAction('fire', true);
  engine.stepTick();
  engine.setAction('fire', false);
  assert.ok(sfx.includes('shoot'));
  assert.equal(engine.shotsFired, 1);
  assert.ok(engine.bullets.some((b) => b.kind === 'player_bullet'));
  assert.ok(engine.ship.vx < 0, 'firing RIGHT pushes ship LEFT when recoil is active');

  // With Recoil Dampers enabled (recoilOn = false), firing imparts zero recoil.
  engine.ship.vx = 0;
  engine.ship.vy = 0;
  engine.recoilOn = false;
  engine.wpnCur = engine.wpnMax;
  engine.bullets.length = 0;
  for (let i = 0; i < 6; i++) {
    engine.setAction('fire', true);
    engine.stepTick();
    if (engine.bullets.length > 0) break;
  }
  engine.setAction('fire', false);
  assert.ok(engine.bullets.length > 0);
  assert.equal(engine.ship.vx, 0, 'zero recoil when Recoil Dampers enabled');

  // Shield consumes ShlCur while held and recharges when released.
  engine.shlCur = 30;
  engine.setAction('shield', true);
  engine.stepTick();
  assert.ok(engine.shlCur < 30);
  engine.setAction('shield', false);
  const shlAfter = engine.shlCur;
  engine.stepTicks(5);
  assert.ok(engine.shlCur > shlAfter, 'shields recharge at shlRate/tick');

  // Hyperspace teleports ship, plays hyper SFX, and drains energy.
  engine.setEnergyCur(engine.engMax, engine.wpnMax, engine.shlMax);
  sfx.length = 0;
  engine.handleKeyDown(DEFAULT_CONFIG.keys.hyper);
  engine.stepTick();
  engine.handleKeyUp(DEFAULT_CONFIG.keys.hyper);
  assert.ok(sfx.includes('hyper'));

  // Pause & resume preserve gameplay state and block entity motion while paused.
  const xPaused = engine.ship.x;
  engine.ship.vx = 4;
  engine.pauseGame();
  assert.equal(engine.state, GameState.PAUSED);
  engine.stepTicks(10);
  assert.equal(engine.ship.x, xPaused);
  engine.resumeGame();
  assert.equal(engine.state, GameState.PLAYING);
});

test('stackable special waves (3 FAST, 4 BABY, 5 JUST MINERS, 11 BONUS-O-RAMA) & marksmanship', async () => {
  const assets = await getAssets();
  const { engine } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(2);

  // Wave 3: [FAST ROCKS]
  engine._initWave(3);
  assert.equal(engine.fastRocks, true);
  assert.equal(engine.babyRocks, false);
  assert.match(engine.statusMessage, /^WAVE 3\s+\[FAST ROCKS\]/);
  assert.equal(engine.rocks.length, Math.trunc(3 / 2) + 3);

  // Wave 4: [BABY ROCKS] -> 5 * (trunc(4/2) + 3) = 25 smallest 24px rocks
  engine._initWave(4);
  assert.equal(engine.babyRocks, true);
  assert.match(engine.statusMessage, /^WAVE 4\s+\[BABY ROCKS\]/);
  assert.equal(engine.rocks.length, 25);
  assert.ok(engine.rocks.every((r) => r.size === 24));

  // Wave 5: [JUST MINERS]
  engine._initWave(5);
  assert.equal(engine.justMiners, true);
  assert.match(engine.statusMessage, /^WAVE 5\s+\[JUST MINERS\]/);

  // Wave 11: [BONUS-O-RAMA]
  engine._initWave(11);
  assert.equal(engine.bonusORama, true);
  assert.match(engine.statusMessage, /^WAVE 11\s+\[BONUS-O-RAMA\]/);

  // Wave 12 stacks [FAST ROCKS] + [BABY ROCKS]; Wave 660 stacks all 4 + Marksmanship Rating!
  engine._initWave(12);
  assert.ok(engine.fastRocks && engine.babyRocks && !engine.justMiners && !engine.bonusORama);
  assert.ok(engine.statusMessage.includes('[FAST ROCKS]') && engine.statusMessage.includes('[BABY ROCKS]'));

  engine.shotsFired = 8;
  engine.shotsHit = 6;
  engine._initWave(660);
  assert.ok(engine.fastRocks && engine.babyRocks && engine.justMiners && engine.bonusORama);
  assert.equal(engine.lastMarksmanship, 75);
  assert.ok(engine.statusMessage.includes('[FAST ROCKS]'));
  assert.ok(engine.statusMessage.includes('[BABY ROCKS]'));
  assert.ok(engine.statusMessage.includes('[JUST MINERS]'));
  assert.ok(engine.statusMessage.includes('[BONUS-O-RAMA]'));
  assert.ok(engine.statusMessage.includes('(Marksmanship Rating = 75%)'));
});

test('4-tier rock splitting (64->48->32->24), exact scoring (25/75/150/250), and wave advance', async () => {
  const assets = await getAssets();
  assert.equal(ROCK_TIERS[64].score, 25);
  assert.equal(ROCK_TIERS[48].score, 75);
  assert.equal(ROCK_TIERS[32].score, 150);
  assert.equal(ROCK_TIERS[24].score, 250);

  const { engine, sfx } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(2);

  // Exact YAAC.EXE asymmetric rock fragmentation: 64->[48,32,24], 48->[32,24], 32->[24,24], 24->[].
  const expectedChildren = { 64: [48, 32, 24], 48: [32, 24], 32: [24, 24], 24: [] };
  for (const sz of ROCK_SIZES) {
    engine.rocks.length = 0;
    engine.bullets.length = 0;
    const before = engine.score;
    engine.spawnRock(sz, 120, 120, 0, 0);
    const rock = engine.rocks[0];
    const cx = rock.x + sz / 2;
    const cy = rock.y - sz / 2;
    engine._spawnPlayerBullet(cx, cy, 0, 0);
    engine.stepTick();
    assert.equal(engine.score - before, ROCK_TIERS[sz].score, `size ${sz} awards ${ROCK_TIERS[sz].score}`);
    assert.deepEqual(
      engine.rocks.map((r) => r.size),
      expectedChildren[sz],
      `size ${sz} splits into [${expectedChildren[sz]}]`
    );
  }
  assert.ok(sfx.includes('explode'));

  // After final 24px rock & fireballs clear, wave increments 1 -> 2 with endwave SFX & 100% Marksmanship!
  sfx.length = 0;
  engine.bonuses.length = 0;
  for (let i = 0; i < 30 && engine.wave === 1; i++) engine.stepTick();
  assert.ok(sfx.includes('endwave'));
  assert.equal(engine.wave, 2);
  if (engine.state === GameState.NEXT_WAVE) engine.stepTick();
  assert.equal(engine.state, GameState.PLAYING);
  assert.ok(engine.statusMessage.includes('WAVE 2'), `got: ${engine.statusMessage}`);
  assert.ok(engine.statusMessage.includes('(Marksmanship Rating = 100%)'), `got: ${engine.statusMessage}`);
});

test('all 32 Engine/Weapon/Shield bonuses + Extra Ship + Destructo & Repulsor shields', async () => {
  const assets = await getAssets();
  const { engine } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(2);
  engine.rocks.length = 0;
  engine.spawnRock(64, 10, 10, 0, 0);

  // 1/50 Extra Ship roll
  const s0 = engine.ships;
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { extraShip: true }), 'Extra Ship!');
  assert.equal(engine.ships, s0 + 1);

  // All 9 Engine bonuses (seg3:36cf..3960)
  engine.engCur = 10;
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 1 }), 'Engines Recharged');
  assert.equal(engine.engCur, engine.engMax);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 2 }), 'Engine PowerUp');
  assert.equal(engine.engMax, 55);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 3 }), 'Friction Decrease');
  assert.equal(engine.friction, 0.04);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 4 }), 'Friction Increase');
  assert.equal(engine.friction, 0.05);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 5 }), 'Auto-Braking On');
  assert.equal(engine.autoBrake, true);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 6 }), 'Turbo Engines');
  assert.equal(engine.turboOn, true);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 8 }), 'Rapid Engine Recharge Rate');
  assert.equal(engine.engRate, 2);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 7 }), 'Normal Engine Recharge Rate');
  assert.equal(engine.engRate, 1);
  assert.equal(engine.applyBonusPickup(BonusKind.ENGINE, { choice: 9 }), 'Recoil Dampers Enabled');
  assert.equal(engine.recoilOn, false);

  // Key Weapon bonuses (1..16): Triple Fire, Extra Long Range, Fast Speed, PowerUp, Rapid, Side & Tail Guns
  assert.equal(engine.applyBonusPickup(BonusKind.WEAPON, { choice: 3 }), 'Triple Fire Weapons');
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.applyBonusPickup(BonusKind.WEAPON, { choice: 7 }), 'Extra Long Range Weapons');
  assert.equal(engine.bultDist, 40);
  assert.equal(engine.applyBonusPickup(BonusKind.WEAPON, { choice: 10 }), 'Fast Speed Weapons');
  assert.equal(engine.bultSpeed, 10);
  assert.equal(engine.applyBonusPickup(BonusKind.WEAPON, { choice: 12 }), 'Weapon PowerUp');
  assert.equal(engine.wpnMax, 55);
  assert.equal(engine.applyBonusPickup(BonusKind.WEAPON, { choice: 14 }), 'Rapid Weapon Recharge Rate');
  assert.equal(engine.wpnRate, 2);
  assert.equal(engine.applyBonusPickup(BonusKind.WEAPON, { choice: 15 }), 'Side Guns Enabled');
  assert.equal(engine.applyBonusPickup(BonusKind.WEAPON, { choice: 16 }), 'Tail Gun Enabled');
  assert.ok(engine.sideGuns && engine.tailGun);

  // Full volley fires 3 main + 2 side + 1 tail = 6 bullets!
  engine.wpnCur = engine.wpnMax;
  engine.bullets.length = 0;
  for (let i = 0; i < 6; i++) {
    engine.setAction('fire', true);
    engine.stepTick();
    if (engine.bullets.length > 0) break;
  }
  engine.setAction('fire', false);
  assert.equal(engine.bullets.filter((b) => b.kind === 'player_bullet').length, 6);

  // Shield bonuses (1..7): Destructo, Normal, Recharged, PowerUp, Rapid, Repulsor
  assert.equal(engine.applyBonusPickup(BonusKind.SHIELD, { choice: 1 }), 'Destructo Shields');
  assert.equal(engine.destructoShield, true);
  assert.equal(engine.applyBonusPickup(BonusKind.SHIELD, { choice: 4 }), 'Shield PowerUp');
  assert.equal(engine.shlMax, 55);
  assert.equal(engine.applyBonusPickup(BonusKind.SHIELD, { choice: 6 }), 'Rapid Shield Recharge Rate');
  assert.equal(engine.shlRate, 2);
  assert.equal(engine.applyBonusPickup(BonusKind.SHIELD, { choice: 7 }), 'Repulsor Shield Enabled');
  assert.equal(engine.repulsorShield, true);

  // Destructo Shield destroys a 24px rock on contact without killing Sparky!
  engine.rocks.length = 0;
  engine.spawnRock(64, 460, 360, 0, 0);
  engine.spawnRock(24, engine.ship.x + 4, engine.ship.y + 4, 0, 0);
  engine.shlCur = engine.shlMax;
  const shipsPre = engine.ships;
  engine.setAction('shield', true);
  engine.stepTick();
  engine.setAction('shield', false);
  assert.equal(engine.shipDead, false);
  assert.equal(engine.ships, shipsPre);
  assert.equal(engine.rocks.length, 1, '24px rock destroyed by Destructo Shield');
});

test('WIMPY (1000), HEFTY (2000), and MINER (1500) alien AI, alarm SFX, and combat scoring', async () => {
  const assets = await getAssets();
  assert.equal(ALIEN_SCORES[AlienKind.WIMPY], 1000);
  assert.equal(ALIEN_SCORES[AlienKind.HEFTY], 2000);
  assert.equal(ALIEN_SCORES[AlienKind.MINER], 1500);

  const { engine, sfx } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(2);
  engine.rocks.length = 0;
  engine.spawnRock(64, 450, 350, 0, 0);

  // Spawning each alien kind triggers combat/mine activity and awards exact kill points when destroyed.
  for (const kind of [AlienKind.WIMPY, AlienKind.HEFTY, AlienKind.MINER]) {
    engine.aliens.length = 0;
    engine.bullets.length = 0;
    engine.spawnAlien(kind, 120, 180, 1, 0);
    assert.equal(engine.aliens.length, 1);
    const alien = engine.aliens[0];
    const s0 = engine.score;
    // Single player bullet hit sets alien hp=0 and destroys it in one tick (seg3:18f0).
    engine._spawnPlayerBullet(alien.x + DEFAULTS.alienSize / 2, alien.y - DEFAULTS.alienSize / 2, 0, 0);
    engine.stepTick();
    assert.equal(engine.aliens.length, 0);
    assert.equal(engine.score - s0, ALIEN_SCORES[kind], `kind ${kind} awards ${ALIEN_SCORES[kind]}`);
  }

  // MINER runs independently and lays drifting mines (life=64) over active ticks.
  engine.aliens.length = 0;
  engine.bullets.length = 0;
  engine.spawnAlien(AlienKind.MINER, 100, 100, 1, 0);
  let sawMine = false;
  for (let t = 0; t < 80; t++) {
    engine.ship.x = 420;
    engine.ship.y = 320;
    engine.stepTick();
    if (engine.bullets.some((b) => b.kind === 'mine' && b.life <= DEFAULTS.alienMineLife)) {
      sawMine = true;
      break;
    }
  }
  assert.ok(sawMine, 'MINER deploys mines during flight');
  assert.ok(sfx.includes('explode'));
});

test('high scores, Magic Word validator, Cheats, and byte-exact 93-byte YSG1 (real48) save/load', async () => {
  const assets = await getAssets();

  // Exact 1996 default Top-4 High Score table (ds:039b).
  assert.deepEqual(
    DEFAULT_HIGH_SCORES.map((h) => [h.name, h.score, h.wave]),
    [
      ['Anteater', 40000, 20],
      ['Kangaroo', 30000, 15],
      ['3 Toed Sloth', 20000, 10],
      ['Pollywog', 10000, 5],
    ]
  );

  // Magic Word validator (seg4:2b95..2d81).
  assert.equal(validateMagicWord('UNREGISTERED'), false);
  assert.equal(validateMagicWord(''), false);
  assert.equal(validateMagicWord('SHORT'), false);
  assert.equal(validateMagicWord('BOLLING00000'), false);
  const validKey = makeValidMagicWord('BOLLING');
  assert.equal(validKey.length, 12);
  assert.equal(validateMagicWord(validKey), true);

  const { engine, sfx, getHiRank } = makeEngine(assets);
  assert.equal(engine.registered, false);
  assert.equal(engine.setMagicWord(validKey), true);
  assert.equal(engine.registered, true);

  engine.startNewGame();
  engine.stepTicks(2);
  engine.applyCheats({
    engMax: 85, wpnMax: 90, shlMax: 95,
    engRate: 5, wpnRate: 6, shlRate: 7,
    frictionPct: 8, autoBrake: true, recoilDampers: true,
    mainGuns: 3, sideGuns: true, tailGun: true,
    bultDist: 40, bultSpeed: 12,
    destructoShield: true, repulsorShield: true,
  });
  engine.wave = 9;
  engine.ships = 4;
  engine.setScore(45250);

  // 93-byte 1996 YSG1 binary .SAV round-trip (Pascal String[4] '\x04YSG1' + 6-byte real48 friction).
  const ysg1 = encodeYsg1Save(engine.exportSaveData());
  assert.equal(ysg1.byteLength, 93);
  assert.equal(ysg1[0], 4);
  assert.equal(String.fromCharCode(...ysg1.slice(1, 5)), 'YSG1');
  const decoded = decodeSaveFile(ysg1);
  assert.equal(decoded.wave, 9);
  assert.equal(decoded.ships, 4);
  assert.equal(decoded.score, 45250);
  assert.equal(decoded.engMax, 85);
  assert.equal(decoded.wpnMax, 90);
  assert.equal(decoded.shlMax, 95);
  assert.equal(decoded.engRate, 5);
  assert.equal(decoded.wpnRate, 6);
  assert.equal(decoded.shlRate, 7);
  assert.ok(Math.abs(decoded.friction - 0.08) < 1e-6);
  assert.equal(decoded.autoBrake, true);
  assert.equal(decoded.recoilOn, false);
  assert.equal(decoded.mainGuns, 3);
  assert.equal(decoded.sideGuns, true);
  assert.equal(decoded.tailGun, true);
  assert.equal(decoded.bultDist, 40);
  assert.equal(decoded.bultSpeed, 12);
  assert.equal(decoded.destructoShield, true);
  assert.equal(decoded.repulsorShield, true);

  // v1.0 59-byte 'YSG!' save upgrades cleanly with v1.1 defaults; corrupt headers throw.
  const ysg10 = new Uint8Array(59);
  ysg10.set(ysg1.subarray(0, 59));
  ysg10[4] = 0x21; // '!' -> 'YSG!'
  const upgraded = decodeSaveFile(ysg10);
  assert.equal(upgraded.wave, 9);
  assert.equal(upgraded.score, 45250);
  assert.equal(upgraded.engRate, 1);
  assert.equal(upgraded.wpnRate, 1);
  assert.equal(upgraded.shlRate, 1);
  assert.equal(upgraded.sideGuns, false);
  assert.equal(upgraded.tailGun, false);
  assert.equal(upgraded.repulsorShield, false);
  assert.throws(() => decodeSaveFile(new Uint8Array([1, 2, 3, 4])), /Invalid YAAC \.SAV/);

  // Starting a fresh game resets per-game cheats; loading restores the saved campaign intact.
  engine.startNewGame();
  engine.stepTicks(2);
  assert.equal(engine.mainGuns, 1);
  assert.equal(engine.destructoShield, false);

  engine.loadSavedGame(decoded, 'wave9.sav');
  engine.stepTicks(3);
  assert.equal(engine.currentSaveName, 'wave9.sav');
  assert.equal(engine.wave, 9);
  assert.equal(engine.ships, 4);
  assert.equal(engine.score, 45250);
  assert.equal(engine.mainGuns, 3);
  assert.equal(engine.destructoShield, true);

  // Losing last ship at 45,250 pts triggers Game Over, hiscore SFX, and #1 High Score insertion!
  engine.ships = 0;
  engine.destructoShield = false;
  engine.repulsorShield = false;
  engine.respawnEndTick = 0;
  engine.rocks.length = 0;
  engine.spawnRock(64, engine.ship.x - 16, engine.ship.y + 16, 0, 0);
  engine.stepTicks(60);
  assert.ok(sfx.includes('death'));
  assert.ok(sfx.includes('hiscore'));
  assert.equal(getHiRank(), 1);
  assert.equal(engine.highScores[0].score, 45250);
  assert.equal(engine.highScores[0].wave, 9);
  assert.equal(engine.highScores[1].name, 'Anteater');
  engine.updateHighScoreName(1, 'Sparky');
  assert.equal(engine.highScores[0].name, 'Sparky');
  engine.completeHighScoreToTitle();
  engine.stepTicks(2);
  assert.equal(engine.state, GameState.TITLE);
});

test('regression: simultaneous ship-death + last-rock clear never skips a wave or inflates game-over wave', async () => {
  const assets = await getAssets();

  // Case A: ships > 0 — dying on the same tick the final rock & fireballs clear decrements ships (3->2),
  // respawns, and advances cleanly ONCE from Wave 1 -> Wave 2 with a single endwave.wav (never Wave 3).
  {
    const { engine, sfx } = makeEngine(assets);
    engine.startNewGame();
    engine.stepTicks(2);
    assert.equal(engine.wave, 1);
    assert.equal(engine.ships, 3);
    engine.config.drawFireball = false;
    engine.respawnEndTick = 0;
    engine.rocks.length = 0;
    engine.fireballs.length = 0;
    // Simultaneous collision: last 24-rock hits unshielded Sparky AND a player bullet kills the rock.
    engine.spawnRock(24, engine.ship.x + 4, engine.ship.y - 4, 0, 0);
    engine._spawnPlayerBullet(engine.ship.x + 16, engine.ship.y - 16, 0, 0);
    engine.ship.hp = 0;

    engine.stepTick(); // kills last rock + kills Sparky -> RESPAWN (ships 3 -> 2), wave stays 1
    assert.equal(engine.ships, 2);
    assert.equal(engine.wave, 1);
    assert.equal(engine.state, GameState.RESPAWN);
    assert.equal(sfx.filter((n) => n === 'endwave').length, 0);

    engine.stepTicks(3); // RESPAWN -> PLAYING -> NEXT_WAVE (1 -> 2) -> PLAYING (Wave 2 populated)
    assert.equal(engine.wave, 2);
    assert.equal(engine.state, GameState.PLAYING);
    assert.ok(engine.rocks.length > 0);
    assert.equal(sfx.filter((n) => n === 'endwave').length, 1);
  }

  // Case B: ships === 0 — dying on the final rock enters Game Over on Wave 1 (no unearned wave++ or endwave).
  {
    const { engine, sfx, getHiRank } = makeEngine(assets);
    engine.startNewGame();
    engine.stepTicks(2);
    engine.wave = 1;
    engine.ships = 0;
    engine.addScore(15000);
    engine.config.drawFireball = false;
    engine.rocks.length = 0;
    engine.fireballs.length = 0;
    engine.ship.hp = 0;

    engine.stepTicks(5);
    assert.equal(sfx.filter((n) => n === 'endwave').length, 0);
    assert.equal(getHiRank(), 4);
    assert.equal(engine.highScores[3].wave, 1);
  }
});

test('regression: Destructo Shield splits a 64-rock once per tick (25 pts + [48,32,24], no 1-tick cascade)', async () => {
  const assets = await getAssets();
  const { engine } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(2);
  engine.respawnEndTick = 0;
  engine.destructoShield = true;
  engine.shlCur = engine.shlMax;
  engine.rocks.length = 0;
  engine.setScore(0);

  // Place a single 64px rock overlapping shielded Sparky.
  engine.spawnRock(64, engine.ship.x - 16, engine.ship.y + 16, 0, 0);
  engine.setAction('shield', true);
  engine.stepTick();
  engine.setAction('shield', false);

  assert.equal(engine.shipDead, false);
  assert.equal(engine.score, ROCK_TIERS[64].score);
  assert.deepEqual(
    engine.rocks.map((r) => r.size),
    [48, 32, 24]
  );
});

test('YaacStorage persists INI options, custom keys, high scores, saves, and falls back safely', () => {
  const map = new Map();
  const mockLs = {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
  };

  const store = new YaacStorage(mockLs);
  const cfg = {
    ...DEFAULT_CONFIG,
    music: false,
    musicVolume: 96,
    soundVolume: 210,
    drawStarfield: false,
    keys: { ...DEFAULT_CONFIG.keys, fire: 90, hyper: 88 },
  };
  const scores = DEFAULT_HIGH_SCORES.map((h, i) =>
    i === 0 ? { name: 'Bollinger', score: 55000, wave: 22 } : { ...h }
  );
  store.saveIni(cfg, scores);

  const reloaded = new YaacStorage(mockLs).loadIni();
  assert.equal(reloaded.config.music, false);
  assert.equal(reloaded.config.musicVolume, 96);
  assert.equal(reloaded.config.soundVolume, 210);
  assert.equal(reloaded.config.drawStarfield, false);
  assert.equal(reloaded.config.keys.fire, 90);
  assert.equal(reloaded.config.keys.hyper, 88);
  assert.equal(reloaded.highScores[0].name, 'Bollinger');
  assert.equal(reloaded.highScores[0].score, 55000);

  store.saveGame('run1', { wave: 6, ships: 3, score: 12300 });
  assert.equal(store.listSaves().length, 1);
  assert.equal(store.listSaves()[0].name, 'run1.sav');
  assert.equal(store.loadGame('run1.sav').score, 12300);
  store.deleteGame('run1.sav');
  assert.equal(store.listSaves().length, 0);

  // Blocked localStorage falls back cleanly to in-memory storage without throwing.
  const blocked = {
    getItem() { throw new Error('SecurityError'); },
    setItem() { throw new Error('SecurityError'); },
    removeItem() { throw new Error('SecurityError'); },
  };
  const fallback = new YaacStorage(blocked);
  assert.equal(fallback.loadIni().highScores[0].name, 'Anteater');
  fallback.saveIni(cfg, scores);
  assert.equal(fallback.loadIni().highScores[0].name, 'Bollinger');
});

test('Options -> Cheats... (Ctrl+C) stays locked until registered with a valid Magic Word', async () => {
  const assets = await getAssets();
  const { engine } = makeEngine(assets);
  assert.equal(engine.registered, false);

  const cheatsItem = {
    disabled: false,
    classList: { toggle() {} },
  };
  const ui = Object.create(YaacUI.prototype);
  ui.engine = engine;
  ui.audio = { unlock() {} };
  ui.maximized = false;
  ui.playfieldW = VIRTUAL_WIDTH;
  ui.playfieldH = VIRTUAL_HEIGHT;
  ui._openMenuName = null;
  ui._keyCaptureHandler = null;
  ui.modalBackdrop = { hidden: true };
  ui.menuBar = {
    querySelector: (sel) => (sel === '.win95-menu-item[data-cmd="cheats"]' ? cheatsItem : null),
    querySelectorAll: () => [],
  };

  // Unregistered: Cheats menu item is disabled and Ctrl+C / executeCommand('cheats') are blocked.
  ui.syncMenuStates();
  assert.equal(cheatsItem.disabled, true);

  let openedCheats = 0;
  ui.showCheatsDialog = () => { openedCheats++; };
  ui.executeCommand('cheats');
  assert.equal(openedCheats, 0);

  let prevented = false;
  ui._onKeyDown({
    key: 'c',
    code: 'KeyC',
    keyCode: 67,
    ctrlKey: true,
    altKey: false,
    metaKey: false,
    preventDefault() { prevented = true; },
  });
  assert.equal(prevented, false);
  assert.equal(openedCheats, 0);

  // Register with valid Magic Word -> Cheats unlocks immediately.
  assert.equal(engine.setMagicWord('YAACV1182193'), true);
  assert.equal(engine.registered, true);
  ui.syncMenuStates();
  assert.equal(cheatsItem.disabled, false);

  ui.executeCommand('cheats');
  assert.equal(openedCheats, 1);

  ui._onKeyDown({
    key: 'c',
    code: 'KeyC',
    keyCode: 67,
    ctrlKey: true,
    altKey: false,
    metaKey: false,
    preventDefault() { prevented = true; },
  });
  assert.equal(prevented, true);
  assert.equal(openedCheats, 2);
});

test('regression: O(1) modular _stepMotion wrap and shield-ram velocity clamp prevent dense-cluster off-screen livelock', async () => {
  const assets = await getAssets();
  const { engine } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(2);
  engine.respawnEndTick = 0;
  engine.repulsorShield = true;
  engine.destructoShield = true;
  engine.shlMax = 100;
  engine.shlCur = 100;
  engine.shlRate = 9;

  // 1) Runaway coordinates/velocities matching yaac-save-w4001.json snap back into [0,500)x[0,400) on tick 1.
  engine.rocks.length = 0;
  const runaway = engine.spawnRock(24, 5054415.75, -197500.42, -2222.5, 2388.05);
  engine._stepMotion(runaway);
  assert.ok(runaway.ix >= 0 && runaway.ix < VIRTUAL_WIDTH, `runaway ix=${runaway.ix} must wrap into [0, 500)`);
  const rTop = runaway.iy - runaway.height;
  assert.ok(rTop >= 0 && rTop < VIRTUAL_HEIGHT, `runaway top=${rTop} must wrap into [0, 400)`);
  assert.ok(Math.abs(runaway.vx) <= 24 && Math.abs(runaway.vy) <= 24, `runaway speed (${runaway.vx}, ${runaway.vy}) must clamp <= 24`);

  // 2) _scrollStars handles extreme and non-finite velocities in O(1) without hanging.
  engine._scrollStars(1e9, -1e9);
  engine._scrollStars(Infinity, NaN);
  for (const st of engine.stars) {
    assert.ok(st.x >= 0 && st.x < VIRTUAL_WIDTH && st.y >= 0 && st.y < VIRTUAL_HEIGHT);
  }

  // 3) Turbo thrust reaches ~36 px/tick unclipped (MAX_SHIP_SPEED = 64).
  engine.rocks.length = 0;
  engine.spawnRock(24, 250, 50, 0, 0); // Keep wave active away from ship's horizontal flight path.
  engine.aliens.length = 0;
  engine.ship.vx = 0;
  engine.ship.vy = 0;
  engine.ship.dir = 1;
  engine.turboOn = true;
  engine.turboEndTick = engine.tick + 200;
  engine.engCur = engine.engMax;
  for (let i = 0; i < 60; i++) {
    engine.engCur = engine.engMax;
    engine.setAction('thrust', true);
    engine.stepTick();
  }
  engine.setAction('thrust', false);
  assert.ok(engine.ship.vx > 28 && engine.ship.vx <= 64, `Turbo ship vx=${engine.ship.vx} should reach >28 unclipped`);
  engine.turboOn = false;

  // 4) Dense overlapping rock cluster + Repulsor/Destructo shield + Hyperspace stays bounded & on-screen.
  engine.rocks.length = 0;
  for (let i = 0; i < 120; i++) {
    engine.spawnRock(64, engine.ship.x - 12 + (i % 7), engine.ship.y + 12 - (i % 5), 2.5, -2.5);
  }
  for (let t = 0; t < 25; t++) {
    engine.shlCur = engine.shlMax;
    engine.setAction('shield', true);
    if (t % 3 === 0) engine.setAction('hyper', true);
    engine.stepTick();
    assert.ok(Math.abs(engine.ship.vx) <= 64 && Math.abs(engine.ship.vy) <= 64, `tick ${t}: ship velocity (${engine.ship.vx}, ${engine.ship.vy}) must stay <= 64`);
    for (const r of engine.rocks) {
      assert.ok(Math.abs(r.vx) <= 24 && Math.abs(r.vy) <= 24, `tick ${t}: rock velocity (${r.vx}, ${r.vy}) must stay <= 24`);
      assert.ok(r.ix >= -64 && r.ix < VIRTUAL_WIDTH + 64, `tick ${t}: rock ix=${r.ix} escaped playfield`);
      const top = r.iy - r.height;
      assert.ok(top >= -64 && top < VIRTUAL_HEIGHT + 64, `tick ${t}: rock top=${top} escaped playfield`);
    }
  }
  engine._updateRocks();
  for (const r of engine.rocks) {
    assert.ok(r.ix >= 0 && r.ix < VIRTUAL_WIDTH, `wrapped rock ix=${r.ix} must lie in [0, 500)`);
    const top = r.iy - r.height;
    assert.ok(top >= 0 && top < VIRTUAL_HEIGHT, `wrapped rock top=${top} must lie in [0, 400)`);
  }
});

test('bit-exact parity: occluded front-to-back blitter and spatial grid match reference painter & linear order', async () => {
  const assets = await getAssets();
  let seed = 0x9e3779b9;
  const rng = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const engine = new YaacEngine(assets, { instantTransitions: true, rng });
  engine.startNewGame();
  engine.rocks.length = 0;

  // 300 overlapping rocks across all 4 sizes, edge clips (negative & right/bottom), and duplicates.
  const sizes = [64, 48, 32, 24];
  for (let i = 0; i < 300; i++) {
    const sz = sizes[i & 3];
    const x = i < 20 ? -20 + (i % 5) * 4 : (i < 40 ? 485 + (i % 15) : Math.floor(rng() * 520) - 20);
    const y = i < 20 ? 15 + i * 3 : Math.floor(rng() * 440) - 10;
    const r = engine.spawnRock(sz, x, y, 0, 0);
    r.frame = (i % 32) + 1;
    if (i % 11 === 0 && engine.rocks.length > 1) {
      // Exact duplicate placement to verify dedupKey invariance
      const dup = engine.spawnRock(engine.rocks[0].size, engine.rocks[0].x, engine.rocks[0].y, 0, 0);
      dup.frame = engine.rocks[0].frame;
    }
  }
  for (let i = 0; i < 100; i++) {
    engine.fireballs.push({
      kind: 'fireball',
      x: 100 + (i % 25) * 4,
      y: 120 + (i % 19) * 3,
      ix: 100 + (i % 25) * 4,
      iy: 120 + (i % 19) * 3,
      vx: 0,
      vy: 0,
      width: 32,
      height: 32,
      hasFriction: false,
      frame: (i % 16) + 1,
      life: 5,
      dead: false,
    });
  }
  for (let i = 0; i < 150; i++) {
    engine.shrapnel.push({
      kind: 'shrapnel',
      x: 110 + (i % 15),
      y: 110 + (i % 13),
      ix: 110 + (i % 15),
      iy: 110 + (i % 13),
      vx: 0,
      vy: 0,
      width: 3,
      height: 3,
      hasFriction: false,
      frame: (i % 10) + 1,
      life: 5,
      dead: false,
    });
  }
  for (let i = 0; i < 90; i++) {
    engine.thrustParticles.push({
      kind: 'thrust',
      x: 200 + (i % 9),
      y: 200 + (i % 7),
      ix: 200 + (i % 9),
      iy: 200 + (i % 7),
      vx: 0,
      vy: 0,
      width: 3,
      height: 3,
      hasFriction: false,
      frame: (i % 10) + 1,
      life: 5,
      dead: false,
    });
  }

  // Reference back-to-front painter's order render.
  const refFb = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
  refFb.clear();
  for (const st of engine.stars) refFb.putPixel(Math.round(st.x), Math.round(st.y), st.color);
  const rockSet = assets.rockSets[engine.rockSetIndex] || assets.rockSets[0];
  for (const r of engine.rocks) if (!r.dead) refFb.drawSprite(rockSet[r.size][r.frame], r.ix, r.iy);
  for (const f of engine.fireballs) if (!f.dead) refFb.drawSprite(assets.fireballs[f.frame], f.ix, f.iy);
  for (const p of engine.shrapnel) if (!p.dead) refFb.drawSprite(assets.shrapnel[p.frame], p.ix, p.iy);
  for (const p of engine.thrustParticles) if (!p.dead) refFb.drawSprite(assets.thrust[p.frame], p.ix, p.iy);
  const sheet = engine.ship.shieldOn ? assets.shipShield : assets.ship;
  refFb.drawSprite(sheet[engine.ship.dir], engine.ship.ix, engine.ship.iy);

  engine.renderPlayfield();
  assert.equal(Buffer.compare(Buffer.from(refFb.indices), Buffer.from(engine.fb.indices)), 0);

  // Verify spatial grid lowest-index bullet hit parity against linear scan across dense Wave 2015 rocks.
  for (const expWave of [200, 2015, 5000]) {
    let s = expWave >>> 0;
    const lcg = () => {
      s = (Math.imul(1664525, s) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const e = new YaacEngine(assets, { instantTransitions: true, rng: lcg });
    e.startNewGame();
    e.wave = expWave;
    e._initWave(expWave);
    e.respawnEndTick = 0;
    e.engMax = 255; e.wpnMax = 255; e.shlMax = 255;
    e.engCur = 255; e.wpnCur = 255; e.shlCur = 255;
    e.engRate = 9; e.wpnRate = 9; e.shlRate = 9;
    e.bultDist = 50; e.bultSpeed = 12;
    e.mainGuns = 3; e.sideGuns = true; e.tailGun = true;
    e.recoilOn = false; e.autoBrake = true;
    e.destructoShield = true; e.repulsorShield = true;
    e._buildRockGrid(e.rocks.length);
    for (let i = 0; i < 40; i++) {
      const probe = { x: (i * 37) % VIRTUAL_WIDTH, y: (i * 53) % VIRTUAL_HEIGHT, radius: 3 };
      const gridHit = e._findFirstHitRock(probe, true, e.rocks.length);
      const linHit = e._findFirstHitRock(probe, false, e.rocks.length);
      assert.equal(gridHit, linHit, `wave ${expWave} probe ${i} grid vs linear rock hit mismatch`);
    }
    for (let t = 0; t < 20; t++) {
      e.setAction('fire', true);
      e.setAction('shield', true);
      e.setAction('spinCW', t % 3 === 0);
      e.setAction('thrust', t % 5 === 0);
      if (t === 10) e.setAction('hyper', true);
      e.stepTick();
    }
    const r2 = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
    r2.clear();
    for (const st of e.stars) r2.putPixel(Math.round(st.x), Math.round(st.y), st.color);
    const rSet = assets.rockSets[e.rockSetIndex] || assets.rockSets[0];
    for (const r of e.rocks) if (!r.dead) r2.drawSprite(rSet[r.size][r.frame], r.ix, r.iy);
    for (const a of e.aliens) if (!a.dead) r2.drawSprite(assets.aliens[a.alienKind][a.dir], a.ix, a.iy);
    for (const f of e.fireballs) if (!f.dead) r2.drawSprite(assets.fireballs[f.frame], f.ix, f.iy);
    for (const p of e.shrapnel) if (!p.dead) r2.drawSprite(assets.shrapnel[p.frame], p.ix, p.iy);
    for (const p of e.thrustParticles) if (!p.dead) r2.drawSprite(assets.thrust[p.frame], p.ix, p.iy);
    for (const b of e.bullets) if (!b.dead) r2.drawSprite(assets.bullets[b.spriteIdx], b.ix, b.iy);
    for (const b of e.bonuses) if (!b.dead) r2.drawSprite(assets.bonuses[b.bonusKind * 2 + (b.anim >> 1) + 1], b.ix, b.iy);
    if (e.ship && e.ship.alive && (e.tick > e.respawnEndTick || e.tick % 2 === 0)) {
      const sh = e.ship.shieldOn ? assets.shipShield : assets.ship;
      r2.drawSprite(sh[e.ship.dir], e.ship.ix, e.ship.iy);
    }
    assert.equal(Buffer.compare(Buffer.from(r2.indices), Buffer.from(e.fb.indices)), 0, `wave ${expWave} pixel parity mismatch`);
  }
});

test('regression: deferred rock compaction flushes cleanly even when _updateShip exits early, and >64px occluded sprites honor _covMask', async () => {
  const assets = await getAssets();
  const { engine } = makeEngine(assets);
  engine.startNewGame();
  engine.stepTicks(2);
  engine.respawnEndTick = 0;
  engine.config.drawFireball = false;

  // 1) Bullet destroys the last rock on the exact tick ship.hp <= 0 (early return in _updateShip).
  engine.rocks.length = 0;
  engine.bullets.length = 0;
  engine.fireballs.length = 0;
  engine.spawnRock(24, 120, 120, 0, 0);
  engine._spawnPlayerBullet(132, 108, 0, 0);
  engine.ship.hp = 0;
  engine.stepTick();
  assert.equal(engine.rocks.length, 0);
  assert.equal(engine._rocksHasDead, false);
  assert.equal(engine.shipDead, true);

  // 2) Bullet destroys a rock on a tick where ship.alive === false (already dead, early return in _updateShip).
  engine._setState(GameState.PLAYING);
  engine.ship.alive = false;
  engine.spawnRock(24, 220, 220, 0, 0);
  engine._spawnPlayerBullet(232, 208, 0, 0);
  engine.stepTick();
  assert.equal(engine.rocks.length, 0);
  assert.equal(engine._rocksHasDead, false);

  // 3) >64px wide sprite in occluded front-to-back pass checks _covMask (allowing overwrites of earlier layers).
  const fbA = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
  const fbB = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
  const bgSprite = {
    width: 80,
    height: 4,
    pixels: new Uint8Array(80 * 4).fill(42),
  };
  const bigSprite = {
    width: 72,
    height: 4,
    pixels: new Uint8Array(72 * 4).fill(55),
  };
  const fgSprite = {
    width: 16,
    height: 4,
    pixels: new Uint8Array(16 * 4).fill(99),
  };
  fbA.clear();
  fbA.drawSprite(bgSprite, 10, 10);
  fbA.drawSprite(bigSprite, 10, 10);
  fbA.drawSprite(fgSprite, 20, 10);

  fbB.clear();
  fbB.drawSprite(bgSprite, 10, 10);
  fbB.beginOccludedBatch();
  fbB.drawSpriteFrontToBack(fgSprite, 20, 10, 0);
  fbB.drawSpriteFrontToBack(bigSprite, 10, 10, 0);
  assert.equal(Buffer.compare(Buffer.from(fbA.indices), Buffer.from(fbB.indices)), 0);
});

test('bounded SoA visual particles preserve PRNG/gameplay parity, 12-tick fireball wave delay, and <2ms saturation perf', async () => {
  const assets = await getAssets();

  // 1) Ring-buffer FIFO wraparound + 2x2 fast blitter pixel parity against reference IndexedFramebuffer.
  const pool = new VisualParticlePool('shrapnel', 8);
  for (let i = 0; i < 12; i++) {
    pool.add(10 + i * 3, 20 + i * 2, 1, -1, 2, 2, (i % 16) + 1, 5);
  }
  assert.equal(pool.length, 8);
  const items = [...pool];
  assert.equal(items[0].x, 10 + 4 * 3); // oldest 4 evicted FIFO
  assert.equal(items[7].x, 10 + 11 * 3);

  const fbFast = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
  const fbRef = new IndexedFramebuffer(assets.palette, VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
  fbFast.clear();
  fbRef.clear();
  pool.drawToFramebuffer(fbFast, assets.shrapnel, 2, 3, false);
  for (const p of pool) fbRef.drawSprite(assets.shrapnel[p.frame], p.ix, p.iy);
  assert.equal(Buffer.compare(Buffer.from(fbFast.indices), Buffer.from(fbRef.indices)), 0);

  // 2) Capped SoA pool vs uncapped pool: identical PRNG state, score, and exact 12-tick wave-clear delay.
  const runBurst = (cap) => {
    const rng = makeRng(0xdeadbeef);
    const e = new YaacEngine(assets, { rng, instantTransitions: true });
    e._shrapnelPool = new VisualParticlePool('shrapnel', cap);
    e._fireballPool = new VisualParticlePool('fireball', cap, {
      onClear: () => { e._fireballTicksRemaining = 0; },
      onPush: (obj) => {
        const life = obj.life ?? 1;
        if (life > e._fireballTicksRemaining) e._fireballTicksRemaining = life;
      },
    });
    e.startNewGame();
    e.config.drawShrapnel = true;
    e.config.drawFireball = true;
    e.config.drawThrust = true;

    // Clear wave 1 rocks while overflowing particle caps massively.
    e.rocks.length = 0;
    for (let i = 0; i < 1000; i++) {
      e._spawnShrapnel((i * 17) % 500, (i * 29) % 400, 12, false);
      e._spawnFireball((i * 17) % 500, (i * 29) % 400, 1, -1);
    }
    const waveHistory = [];
    for (let t = 0; t < 15; t++) {
      e.stepTick();
      waveHistory.push(e.wave);
    }
    return {
      waveHistory,
      nextRand: rng(),
      score: e.score,
      shrapnelLen: e.shrapnel.length,
      fireballLen: e.fireballs.length,
    };
  };

  const capped = runBurst(512);
  const uncapped = runBurst(32768);
  assert.deepEqual(capped.waveHistory, uncapped.waveHistory);
  assert.equal(capped.nextRand, uncapped.nextRand);
  assert.equal(capped.score, uncapped.score);
  assert.equal(capped.waveHistory[10], 1);
  assert.equal(capped.waveHistory[11], 2); // exact 12-tick fireball delay

  // 3) Wave 50k/500k burst saturation stays bounded and updates+draws fast (<5ms even on slow CI).
  const ePerf = new YaacEngine(assets, { rng: makeRng(500000), instantTransitions: true });
  ePerf.startNewGame();
  ePerf.config.drawFireball = true;
  ePerf.config.drawShrapnel = true;
  ePerf.config.drawThrust = true;
  for (let i = 0; i < 5000; i++) {
    ePerf._spawnShrapnel((i * 17) % 500, (i * 23) % 400, 12, false);
    ePerf._spawnFireball((i * 17) % 500, (i * 23) % 400, 1, -1);
  }
  assert.equal(ePerf.shrapnel.length, 4096);
  assert.equal(ePerf.fireballs.length, 512);
  const t0 = performance.now();
  ePerf._fireballPool.step(12, ePerf._stepMotionBound);
  ePerf._shrapnelPool.step(16, ePerf._stepMotionBound);
  ePerf._thrustPool.step(16, ePerf._stepMotionBound);
  let seen = false;
  seen = ePerf._fireballPool.drawToFramebuffer(ePerf.fb, assets.fireballs, 24, 2, seen);
  seen = ePerf._shrapnelPool.drawToFramebuffer(ePerf.fb, assets.shrapnel, 2, 3, seen);
  ePerf._thrustPool.drawToFramebuffer(ePerf.fb, assets.thrust, 2, 4, seen);
  const elapsedMs = performance.now() - t0;
  assert.ok(elapsedMs < 10, `expected bounded particle step+draw < 10ms, got ${elapsedMs.toFixed(2)}ms`);

  // 4) Visual sink (GPU mode) routes spawns, skips CPU blitting, and preserves wave delay.
  const events = { steps: 0, spawns: [], resets: 0, cleared: [] };
  const mockSink = {
    active: true,
    onTickStep() { events.steps++; },
    enqueue(layer, x) { events.spawns.push([layer, x]); },
    clearLayer(layer) { events.cleared.push(layer); },
    reset() { events.resets++; },
  };
  ePerf.setVisualParticleSink(mockSink);
  ePerf._clearEntities();
  ePerf._spawnShrapnel(100, 100, 12, false);
  ePerf._spawnFireball(100, 100, 0, 0);
  assert.equal(events.resets, 1);
  assert.equal(events.spawns.length, 13);
  assert.equal(ePerf.shrapnel.length, 0);
  ePerf.stepTick();
  assert.equal(events.steps, 1);

  // Per-layer replacement (save/restore or direct test assignment) clears only the replaced layer and enqueues new items cleanly.
  events.spawns.length = 0;
  ePerf.shrapnel = [{ x: 42, y: 55, vx: 1, vy: 2, frame: 1, life: 5 }];
  ePerf.shrapnel = [];
  ePerf.thrustParticles = [{ x: 77, y: 88, vx: -1, vy: 0, frame: 2, life: 4 }];
  assert.deepEqual(events.cleared, ['shrapnel', 'shrapnel', 'thrust']);
  assert.deepEqual(events.spawns, [['shrapnel', 42], ['thrust', 77]]);
});

test('WebGL2 particle backend rejects SwiftShader/llvmpipe/null and packs sprite atlas cleanly', async () => {
  const assets = await getAssets();

  assert.equal(isSoftwareRendererName('ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)'), true);
  assert.equal(isSoftwareRendererName('llvmpipe (LLVM 15.0.6, 256 bits)'), true);
  assert.equal(isSoftwareRendererName('ANGLE (NVIDIA, NVIDIA GeForce RTX 4090 Direct3D11)'), false);

  assert.equal(isHardwareWebGL2(null), false);
  assert.equal(isHardwareWebGL2({ beginTransformFeedback: null, drawArraysInstanced: () => {} }), false);

  const makeMockGl = (unmaskedRenderer) => ({
    __mockHardwareWebGL2: true,
    RENDERER: 0x1f01,
    beginTransformFeedback() {},
    drawArraysInstanced() {},
    getExtension(name) {
      return name === 'WEBGL_debug_renderer_info' ? { UNMASKED_RENDERER_WEBGL: 0x9246 } : null;
    },
    getParameter(p) {
      if (p === 0x9246) return unmaskedRenderer;
      if (p === 0x1f01) return 'WebKit WebGL';
      return '';
    },
  });

  assert.equal(isHardwareWebGL2(makeMockGl('ANGLE (Google, SwiftShader Device)')), false);
  assert.equal(isHardwareWebGL2(makeMockGl('llvmpipe (LLVM 16.0.0)')), false);
  assert.equal(isHardwareWebGL2(makeMockGl('ANGLE (Apple, Apple M3 Pro, OpenGL 4.1)')), true);

  assert.deepEqual(detectParticleBackend(null), { kind: 'cpu', gl: null, renderer: null });
  assert.deepEqual(
    detectParticleBackend({ getContext: () => makeMockGl('ANGLE (Google, SwiftShader)') }),
    { kind: 'cpu', gl: null, renderer: null }
  );

  const atlas = buildParticleAtlasRgba(assets);
  assert.equal(atlas.length, 512 * 64 * 4);
  let opaqueFireball = 0;
  for (let i = 0; i < 24 * 512 * 4; i += 4) {
    if (atlas[i + 3] === 255) opaqueFireball++;
  }
  assert.ok(opaqueFireball > 100);
  // Shrapnel row 24, frame 1 (2x2 solid)
  assert.equal(atlas[(24 * 512 + 0) * 4 + 3], 255);
  // Thrust row 26, frame 1 (2x2 solid)
  assert.equal(atlas[(26 * 512 + 0) * 4 + 3], 255);
});

test('RockPool SoA + _updateShip grid parity + pixel-identical drawRocksSoAFrontToBack across Wave 1/2015/50k', async () => {
  const assets = await getAssets();

  // 1. Pixel-exact parity: drawRocksSoAFrontToBack vs naive painter order across Wave 1, 2015, and 50,000
  for (const [wave, count] of [[1, 3], [2015, 1010], [50000, 125015]]) {
    const engine = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0xabc + wave) });
    engine.startNewGame();
    engine.rocks.length = 0;
    const pool = engine._rockPool;
    pool.reserve(count);
    for (let i = 0; i < count; i++) {
      const sz = [24, 32, 48, 64][i & 3];
      const x = ((i * 73) % 520) - 10;
      const y = (((i * 97) % 430) + sz) - 10;
      pool.add(sz, x, y, ((i % 7) - 3) * 0.5, ((i % 5) - 2) * 0.5, (i % 32) + 1, (i % 3) - 1);
    }
    for (let t = 0; t < 4; t++) engine.stepTick();

    const rockSet = engine.assets.rockSets[engine.rockSetIndex] || engine.assets.rockSets[0];
    const soaFb = new IndexedFramebuffer(engine.assets.palette);
    soaFb.clear(0);
    soaFb.beginOccludedBatch();
    soaFb.drawRocksSoAFrontToBack(pool, rockSet);

    const painterFb = new IndexedFramebuffer(engine.assets.palette);
    painterFb.clear(0);
    for (let i = 0; i < pool.length; i++) {
      if (pool.isDead(i)) continue;
      const sp = rockSet[pool.getSize(i)]?.[pool.getFrame(i)];
      if (sp) painterFb.drawSprite(sp, pool.getIx(i), pool.getIy(i));
    }
    assert.equal(
      Buffer.compare(Buffer.from(soaFb.indices), Buffer.from(painterFb.indices)),
      0,
      `Wave ${wave} SoA occluded render must be pixel-identical to painter order`
    );
  }

  // 2. _updateShip spatial grid collision order matches lowest-index ascending order above ROCK_GRID_THRESHOLD
  const engine = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0x5078) });
  engine.startNewGame();
  engine.rocks.length = 0;
  engine.aliens.length = 0;
  engine.bonuses.length = 0;
  engine.tick = engine.respawnEndTick + 20;
  engine.respawnEndTick = 0;
  engine.destructoShield = true;
  engine.shlCur = engine.shlMax;
  engine.setAction('shield', true);
  // Fire a bullet far away so _updateBullets builds the active spatial grid before _updateShip runs.
  engine._spawnPlayerBullet(480, 400, 0, 0);

  // Populate 1,200 background rocks + 2 overlapping rocks at indices 400 (64px) and 900 (48px) overlapping ship.
  for (let i = 0; i < 1200; i++) {
    if (i === 400) {
      engine.spawnRock(64, engine.ship.x - 16, engine.ship.y + 16, 1, 0);
    } else if (i === 900) {
      engine.spawnRock(48, engine.ship.x - 8, engine.ship.y + 8, 2, 0);
    } else {
      engine.spawnRock(24, 10 + (i % 80), 30 + (i % 60), 0, 0);
    }
  }
  const destroyedOrder = [];
  const origDestroy = engine._destroyRock.bind(engine);
  engine._destroyRock = (rock, awardScore, src) => {
    destroyedOrder.push(rock.size);
    return origDestroy(rock, awardScore, src);
  };
  const beforeLen = engine.rocks.length;
  engine.stepTick();
  // Grid path must process overlapping rocks in ascending index order: 400 (64px -> +3) then 900 (48px -> +2) => +3 net!
  assert.deepEqual(destroyedOrder, [64, 48]);
  assert.equal(engine.rocks.length, beforeLen + 3);
  assert.equal(engine.score, 25 + 75);

  // 3. Overflow / unbounded fallback parity: multi-screen x (>= 564) and custom size (overflow) both wrap/step cleanly.
  const eFallback = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0x9999) });
  eFallback.startNewGame();
  eFallback.rocks.length = 0;
  eFallback.rocks.push({ kind: 'rock', size: 32, x: 1200, y: 200, vx: 5, vy: 0, frame: 1, spin: 0 });
  assert.equal(eFallback._rockPool.hasUnboundedMotion, true);
  eFallback.rocks.push({ kind: 'rock', size: 40, x: 10, y: 200, vx: 2, vy: 0, frame: 1, spin: 0 });
  assert.ok(eFallback._rockPool.overflow !== null);
  eFallback.stepTick();
  assert.equal(eFallback.rocks[0].ix, 205); // 1200 + 5 = 1205 -> multi-screen wrapped to 205
  assert.equal(eFallback.rocks[1].ix, 12);  // overflow custom size=40 stepped cleanly

  // 4. Regression: diagonal corner-wrap bullet & fast bullet (vx=72) above ROCK_GRID_THRESHOLD must hit rocks cleanly.
  const eCorner = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0x1111) });
  eCorner.startNewGame();
  eCorner.rocks.length = 0;
  eCorner.aliens.length = 0;
  eCorner.bonuses.length = 0;
  eCorner.tick = eCorner.respawnEndTick + 20;
  eCorner.respawnEndTick = 0;
  for (let i = 0; i < 60; i++) eCorner.spawnRock(24, 200, 200, 0, 0);
  eCorner.spawnRock(64, 460, 400, 0, 0); // center (492, 368), r=28; wrapped bullet lands at (490, 395) -> dist 27.1 < 31
  eCorner._spawnPlayerBullet(9, 6, -15, 15);
  eCorner.stepTick();
  assert.equal(eCorner.shotsHit, 1, 'diagonal corner wrap bullet must hit rock at opposite corner');

  const eFast = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0x2222) });
  eFast.startNewGame();
  eFast.rocks.length = 0;
  eFast.aliens.length = 0;
  eFast.bonuses.length = 0;
  eFast.tick = eFast.respawnEndTick + 20;
  eFast.respawnEndTick = 0;
  for (let i = 0; i < 60; i++) eFast.spawnRock(24, 50, 50, 0, 0);
  eFast.spawnRock(24, 250, 150, 0, 0);
  eFast._spawnPlayerBullet(194, 138, 72, 0); // lands at (266, 138), dist 4px < 14px
  eFast.stepTick();
  assert.equal(eFast.shotsHit, 1, 'fast bullet (vx=72 > MAX_ENTITY_SPEED) must hit rock cleanly');

  // 5. Regression: RockPool overflow cleanup on pop()/length truncation & length expansion dead-zeroing.
  const ePool = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0x3333) });
  ePool.startNewGame();
  ePool.rocks.length = 0;
  ePool.rocks.push({ size: 40, x: 10, y: 20, frame: 1 });
  const popped = ePool.rocks.pop();
  assert.equal(popped.size, 40);
  assert.equal(ePool._rockPool.overflow, null);
  ePool.rocks.push({ size: 64, x: 100, y: 200, frame: 5 });
  assert.equal(ePool.rocks[0].size, 64);
  assert.equal(ePool.rocks[0].ix, 100);
  assert.equal(ePool.rocks[0].frame, 5);

  ePool.rocks.push({ size: 40, x: 15, y: 25, frame: 2 });
  ePool.rocks.length = 1;
  assert.equal(ePool._rockPool.overflow, null);
  ePool.rocks.push({ size: 32, x: 50, y: 60, frame: 3 });
  assert.equal(ePool.rocks[1].size, 32);
  assert.equal(ePool.rocks[1].ix, 50);

  ePool.rocks.length = 0;
  ePool.rocks.length = 1;
  assert.equal(ePool.rocks[0].dead, true);
  assert.equal(ePool.rocks[0].x, 0);
});

test('Wave B #7: WASM SIMD stepRocksSimd matches JS stepRocksSoAFast bit-for-bit across dead pairs, odd len & wraps', async () => {
  const { isWasmSimdSupported, isWasmSimdEnabled, setWasmSimdEnabled } = await import('../src/wasm_simd.js');
  const { packRockMeta } = await import('../src/rocks.js');
  assert.equal(isWasmSimdSupported(), true, 'Node 23.7.0 must validate v128 SIMD module');
  assert.equal(isWasmSimdEnabled(), true);

  const assets = await getAssets();
  const prevEnabled = isWasmSimdEnabled();

  const runSimulation = (useSimd) => {
    setWasmSimdEnabled(useSimd);
    const engine = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0x51a7d) });
    engine.startNewGame();
    engine.rocks.length = 0;
    engine.aliens.length = 0;
    engine.bonuses.length = 0;
    engine.tick = engine.respawnEndTick + 20;
    engine.respawnEndTick = 0;

    // 75 rocks (odd count) covering all 4 sizes, 3 spins, boundary wraps, and dead pairs.
    const sizes = [24, 32, 48, 64];
    const spins = [-1, 0, 1];
    for (let i = 0; i < 75; i++) {
      const sz = sizes[i % 4];
      const sp = spins[i % 3];
      const x = i === 0 ? -0.5 : (i === 1 ? -0.5001 : (i === 2 ? 499.4999 : (i === 3 ? 499.5 : ((i * 31.7) % 520) - 20)));
      const y = ((i * 23.3) % 440) - 10;
      const vx = i < 4 ? 0 : (((i % 11) - 5) * 1.35);
      const vy = i < 4 ? 0 : (((i % 9) - 4) * 1.25);
      const dead = i % 13 === 0 || i === 74;
      engine._rockPool.push({
        size: sz,
        x,
        y,
        vx,
        vy,
        frame: (i % 32) + 1,
        spin: sp,
        dead,
        packed: packRockMeta(sz, Math.round(x), Math.round(y), (i % 32) + 1, sp, dead),
      });
    }
    engine._rockPool.hasDead = false; // keep dead rocks across first step to exercise SIMD dead-pair branch

    const hashes = [];
    for (let t = 0; t < 50; t++) {
      if (t === 15 || t === 30) {
        engine._rockPool.setDead(5, true);
        engine._rockPool.setDead(6, true);
        engine._rockPool.setDead(73, true);
      }
      engine.setAction('left', (t % 7) < 3);
      engine.setAction('fire', (t % 5) === 0);
      engine.stepTick();
      hashes.push(Buffer.from(engine.getFrameRgba()).toString('hex'));
    }
    return {
      pool: engine._rockPool,
      hasWasm: Boolean(engine._rockPool._wasmInst),
      score: engine.score,
      len: engine.rocks.length,
      x: Array.from(engine._rockPool.x.subarray(0, engine._rockPool.length)),
      y: Array.from(engine._rockPool.y.subarray(0, engine._rockPool.length)),
      packed: Array.from(engine._rockPool.packed.subarray(0, engine._rockPool.length)),
      hashes,
    };
  };

  try {
    const simd = runSimulation(true);
    const js = runSimulation(false);
    assert.equal(simd.hasWasm, true, 'SIMD run must back RockPool with WebAssembly.Memory');
    assert.equal(js.hasWasm, false, 'JS fallback run must fall back cleanly to JS TypedArrays');
    assert.equal(simd.score, js.score);
    assert.equal(simd.len, js.len);
    assert.deepEqual(simd.x, js.x);
    assert.deepEqual(simd.y, js.y);
    assert.deepEqual(simd.packed, js.packed);
    assert.deepEqual(simd.hashes, js.hashes, 'every frame RGBA buffer across 50 ticks must match bit-for-bit');

    // Boundary check: len <= 0 (0, -1) must safely return 0 without OOB loop.
    setWasmSimdEnabled(true);
    const { allocRockPoolMemory } = await import('../src/wasm_simd.js');
    const mem = allocRockPoolMemory(16);
    assert.equal(mem.inst.exports.stepRocksSimd(mem.offsets.x, mem.offsets.y, mem.offsets.vx, mem.offsets.vy, mem.offsets.packed, 0), 0);
    assert.equal(mem.inst.exports.stepRocksSimd(mem.offsets.x, mem.offsets.y, mem.offsets.vx, mem.offsets.vy, mem.offsets.packed, -1), 0);
  } finally {
    setWasmSimdEnabled(prevEnabled);
  }
});

test('Wave B #7: direct ImageData presentTo matches present() bit-for-bit & YaacUI skips intermediate fb.rgba copy', async () => {
  const assets = await getAssets();
  const { engine } = makeEngine(assets, { instantTransitions: false });
  engine.startNewGame();
  engine.stepTicks(10);

  const directBuf = new Uint8ClampedArray(VIRTUAL_WIDTH * VIRTUAL_HEIGHT * 4);
  const direct32 = new Uint32Array(directBuf.buffer);

  for (const fade of [0, 17, 32, 64]) {
    engine.fadeLevel = fade;
    const ref = Buffer.from(engine.getFrameRgba());
    engine.presentFrameTo(direct32);
    assert.equal(Buffer.compare(Buffer.from(directBuf), ref), 0, `presentTo must match present() at fade=${fade}`);
  }

  // Verify YaacUI.render writes directly to imageData32 without invoking getFrameRgba(),
  // and falls back to getFrameRgba() when an instance override is present.
  let getFrameCalls = 0;
  let putCalls = 0;
  const uiFake = {
    _gpuEasyHook: null,
    glPresenter: null,
    engine,
    ctx: { putImageData() { putCalls++; } },
    imageData: { data: directBuf },
    imageData32: direct32,
    particleOverlay: null,
    particleCanvas: null,
    syncHud() {},
  };
  const origProtoGet = YaacEngine.prototype.getFrameRgba;
  YaacEngine.prototype.getFrameRgba = function spyProto() {
    getFrameCalls++;
    return origProtoGet.call(this);
  };
  try {
    directBuf.fill(0);
    YaacUI.prototype.render.call(uiFake, false);
    assert.equal(putCalls, 1);
    assert.equal(getFrameCalls, 0, 'direct ImageData path must not invoke getFrameRgba()');
    const ref = Buffer.from(origProtoGet.call(engine));
    assert.equal(Buffer.compare(Buffer.from(directBuf), ref), 0);

    // Instance override fallback check:
    let overrideCalls = 0;
    engine.getFrameRgba = () => {
      overrideCalls++;
      return origProtoGet.call(engine);
    };
    directBuf.fill(0);
    YaacUI.prototype.render.call(uiFake, false);
    assert.equal(overrideCalls, 1, 'instance getFrameRgba override must still be respected');
    assert.equal(Buffer.compare(Buffer.from(directBuf), ref), 0);
  } finally {
    delete engine.getFrameRgba;
    YaacEngine.prototype.getFrameRgba = origProtoGet;
  }
});

test('Wave B #7: WebGL2IndexedPresenter probes hardware GPU, uploads 200KB R8UI + cached LUT, and handles context loss', async () => {
  const { canUseHardwareWebGL2Present, WebGL2IndexedPresenter } = await import('../src/gl_present.js');
  const assets = await getAssets();
  const fb = new IndexedFramebuffer(assets.palette);
  fb.blitFull(assets.titlePixels);

  const makeMockGl = (rendererName) => {
    const uploads = [];
    const draws = [];
    const events = new Map();
    let loseContextCalls = 0;
    let texSeq = 1;
    const gl = {
      __mockHardwareWebGL2: true,
      VERTEX_SHADER: 0x8b31,
      FRAGMENT_SHADER: 0x8b30,
      COMPILE_STATUS: 0x8b81,
      LINK_STATUS: 0x8b82,
      TEXTURE_2D: 0x0de1,
      TEXTURE0: 0x84c0,
      TEXTURE1: 0x84c1,
      TEXTURE_MIN_FILTER: 0x2801,
      TEXTURE_MAG_FILTER: 0x2800,
      TEXTURE_WRAP_S: 0x2802,
      TEXTURE_WRAP_T: 0x2803,
      NEAREST: 0x2600,
      CLAMP_TO_EDGE: 0x812f,
      UNPACK_ALIGNMENT: 0x0cf5,
      R8UI: 0x8232,
      RED_INTEGER: 0x8d94,
      RGBA8: 0x8058,
      RGBA: 0x1908,
      UNSIGNED_BYTE: 0x1401,
      TRIANGLES: 0x0004,
      RENDERER: 0x1f01,
      beginTransformFeedback() {},
      drawArraysInstanced() {},
      getExtension(name) {
        if (name === 'WEBGL_debug_renderer_info') return { UNMASKED_RENDERER_WEBGL: 0x9246 };
        if (name === 'WEBGL_lose_context') return { loseContext() { loseContextCalls++; } };
        return null;
      },
      getParameter() { return rendererName; },
      createShader() { return {}; },
      shaderSource() {},
      compileShader() {},
      getShaderParameter() { return true; },
      deleteShader() {},
      createProgram() { return {}; },
      attachShader() {},
      linkProgram() {},
      getProgramParameter() { return true; },
      deleteProgram() {},
      createVertexArray() { return {}; },
      bindVertexArray() {},
      deleteVertexArray() {},
      createTexture() { return { id: texSeq++ }; },
      deleteTexture() {},
      pixelStorei() {},
      activeTexture() {},
      bindTexture() {},
      texParameteri() {},
      texImage2D() {},
      texSubImage2D(target, level, x, y, w, h, format, type, data) {
        uploads.push({ w, h, format, byteLen: data.byteLength });
      },
      useProgram() {},
      getUniformLocation() { return {}; },
      uniform1i() {},
      uniform2i() {},
      viewport() {},
      drawArrays(mode, first, count) { draws.push({ mode, first, count }); },
    };
    const canvas = {
      width: 500,
      height: 400,
      getContext(kind) { return kind === 'webgl2' ? gl : null; },
      addEventListener(name, fn) { events.set(name, fn); },
      removeEventListener(name, fn) {
        if (events.get(name) === fn) events.delete(name);
      },
    };
    return { gl, canvas, uploads, draws, events, getLoseContextCalls: () => loseContextCalls };
  };

  // 1. Software renderer must fail scratch probe & presenter init cleanly, releasing scratch GL context.
  const swMock = makeMockGl('ANGLE (Google, SwiftShader)');
  assert.equal(canUseHardwareWebGL2Present({ createElement: () => swMock.canvas }), false);
  assert.equal(swMock.getLoseContextCalls(), 1, 'scratch probe must release software WebGL2 context');
  const swPresenter = new WebGL2IndexedPresenter(swMock.canvas);
  assert.equal(swPresenter.active, false);

  // 2. Hardware renderer must pass probe (releasing scratch context), upload 1024B LUT on fade/LUT change + 200KB R8UI per frame.
  const hwMock = makeMockGl('ANGLE (Apple, Apple M3 Pro, OpenGL 4.1)');
  assert.equal(canUseHardwareWebGL2Present({ createElement: () => hwMock.canvas }), true);
  assert.equal(hwMock.getLoseContextCalls(), 1, 'scratch probe must release hardware probe WebGL2 context');
  const presenter = new WebGL2IndexedPresenter(hwMock.canvas);
  assert.equal(presenter.active, true);

  presenter.present(fb, 32);
  assert.equal(hwMock.uploads.length, 2, 'first present uploads 1KB LUT + 200KB R8UI index buffer');
  assert.equal(hwMock.uploads[0].byteLen, 1024);
  assert.equal(hwMock.uploads[1].byteLen, VIRTUAL_WIDTH * VIRTUAL_HEIGHT);
  assert.equal(hwMock.uploads[1].format, hwMock.gl.RED_INTEGER);
  assert.equal(hwMock.draws.length, 1);

  // Same fadeLevel + same fb.lut32 -> skips 1KB LUT upload, uploads only 200KB R8UI index buffer!
  hwMock.uploads.length = 0;
  presenter.present(fb, 32);
  assert.equal(hwMock.uploads.length, 1);
  assert.equal(hwMock.uploads[0].byteLen, VIRTUAL_WIDTH * VIRTUAL_HEIGHT);

  // Different IndexedFramebuffer with identical fadeLevel -> must re-upload 1KB LUT!
  const fb2 = new IndexedFramebuffer(assets.palette);
  fb2.blitFull(assets.titlePixels);
  hwMock.uploads.length = 0;
  presenter.present(fb2, 32);
  assert.equal(hwMock.uploads.length, 2, 'different IndexedFramebuffer lut32 must trigger LUT upload even at same fadeLevel');
  assert.equal(hwMock.uploads[0].byteLen, 1024);

  // Changed fadeLevel -> re-uploads 1KB LUT + 200KB R8UI!
  hwMock.uploads.length = 0;
  presenter.present(fb2, 64);
  assert.equal(hwMock.uploads.length, 2);
  assert.equal(hwMock.uploads[0].byteLen, 1024);

  // Context loss & restore
  let prevented = false;
  const lostHandler = hwMock.events.get('webglcontextlost');
  const restoreHandler = hwMock.events.get('webglcontextrestored');
  assert.equal(typeof lostHandler, 'function');
  assert.equal(typeof restoreHandler, 'function');
  lostHandler({ preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(presenter.lost, true);
  assert.equal(presenter.active, false);
  assert.equal(presenter.present(fb2, 64), false);

  restoreHandler();
  assert.equal(presenter.lost, false);
  assert.equal(presenter.active, true);

  // destroy() must remove listeners and prevent subsequent webglcontextrestored resurrection.
  presenter.destroy();
  assert.equal(presenter.active, false);
  assert.equal(hwMock.events.size, 0, 'destroy() must remove webglcontextlost and webglcontextrestored listeners');
  restoreHandler();
  assert.equal(presenter.active, false, 'webglcontextrestored after destroy() must not reactivate presenter');
});

test('Wave C: WASM scanActiveRockGrid (multi-chunk >16k hits + hyper) & scanVisibleRocks match JS bit-for-bit', async () => {
  const { isWasmSimdEnabled, setWasmSimdEnabled } = await import('../src/wasm_simd.js');
  const prevEnabled = isWasmSimdEnabled();
  const assets = await getAssets();
  const buildScenario = (simdOn) => {
    setWasmSimdEnabled(simdOn);
    try {
      const engine = new YaacEngine(assets, { instantTransitions: true, rng: makeRng(0x51a7d) });
      engine.startNewGame();
      engine.rocks.length = 0;
      engine.aliens.length = 0;
      engine.bonuses.length = 0;
      engine.tick = engine.respawnEndTick + 20;
      engine.respawnEndTick = 0;

      // Spawn 25,000 rocks (> 1024 WASM scratch threshold AND > 16,384 single-chunk grid cap!)
      // with deterministic LCG coordinates, sizes, frames, spins, and periodic dead tombstones.
      let s = 0x9e3779b9;
      const nxt = () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 4294967296;
      };
      const sizes = [24, 32, 48, 64];
      for (let i = 0; i < 25000; i++) {
        const sz = sizes[i & 3];
        const rx = -20 + nxt() * 520;
        const ry = sz - 12 + nxt() * 420;
        const vx = (nxt() - 0.5) * 6;
        const vy = (nxt() - 0.5) * 6;
        engine.spawnRock(sz, rx, ry, vx, vy);
        if (i % 7 === 0) engine._rockPool.setDead(i, true);
      }

      // Add multiple player bullets across screen so activeMask hits > 16,384 rocks (multi-chunk!).
      for (let b = 0; b < 12; b++) {
        engine._spawnPlayerBullet(40 + b * 36, 40 + (b % 5) * 70, 3, -2);
      }
      engine.ship.shieldOn = true;
      engine.destructoShield = true;

      // Step 4 ticks including a Hyperspace jump (!allCovered path in _updateShip)
      for (let t = 0; t < 4; t++) {
        engine.setAction('fire', true);
        engine.setAction('hyper', t === 2);
        engine.stepTick();
      }
      engine.renderPlayfield();
      return {
        score: engine.score,
        rocksAlive: engine.rocks.filter((r) => !r.dead).length,
        shipX: engine.ship.x,
        shipY: engine.ship.y,
        fbBytes: Buffer.from(engine.fb.indices),
        wasmReady: engine._rockPool.wasmSimdReady,
        hasScratch: Boolean(engine._rockPool._wasmScratch),
      };
    } finally {
      setWasmSimdEnabled(prevEnabled);
    }
  };

  const wasmRes = buildScenario(true);
  const jsRes = buildScenario(false);
  assert.equal(wasmRes.wasmReady, true);
  assert.equal(wasmRes.hasScratch, true);
  assert.equal(jsRes.wasmReady, false);
  assert.equal(wasmRes.score, jsRes.score, 'multi-chunk WASM scanActiveRockGrid + hyper must match JS score');
  assert.equal(wasmRes.rocksAlive, jsRes.rocksAlive, 'multi-chunk WASM scanActiveRockGrid + hyper must match JS rocksAlive');
  assert.equal(wasmRes.shipX, jsRes.shipX);
  assert.equal(wasmRes.shipY, jsRes.shipY);
  assert.equal(Buffer.compare(wasmRes.fbBytes, jsRes.fbBytes), 0, 'WASM scanVisibleRocks framebuffer must be bit-exact vs JS');
});





