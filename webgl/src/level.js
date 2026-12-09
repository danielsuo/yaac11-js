/*
 * 1:1 port of data/initworld.py + src/world_python.cpp + src/aienemy_python.cpp.
 */

import { AiBonus, AiEnemy, AiPlayer, AiRock, GameObject } from './entities.js';

export function createLevelScript(engine) {
  let delay = 20;
  let player = null;
  let time = 0;
  let messagecounter = 0;

  // World.* & Enemy.* bindings (world_python.cpp, aienemy_python.cpp)
  function createPlayer(x, y) {
    const world = engine.world;
    const to = new GameObject();
    to.pos[12] = x;
    to.pos[13] = y;
    to.pos[14] = -6;
    to.width = 0.1;
    to.side = 0;
    const ai = new AiPlayer(engine, to);
    to.ai = ai;
    ai.health = world.playerHealth;
    return to;
  }

  function createBonus(x, y, rawType) {
    // PyArg_ParseTuple(args, "ffi", &x, &y, &type) truncates float in [0, 2) to int 0 or 1.
    const type = Math.trunc(rawType);
    const to = new GameObject();
    to.pos[12] = x;
    to.pos[13] = y;
    to.pos[14] = -6;
    to.width = 0.1;
    to.side = 3;
    const ai = new AiBonus(engine, to);
    to.ai = ai;
    ai.type = type;
    return to;
  }

  function createRock(x, y, scale) {
    const to = new GameObject();
    to.pos[12] = x;
    to.pos[13] = y;
    to.pos[14] = -6;
    to.ai = new AiRock(engine, scale);
    to.ai.master = to;
    to.side = 1;
    engine.world.enemies++;
    return to;
  }

  function createEnemy(x, y) {
    const to = new GameObject();
    to.pos[12] = x;
    to.pos[13] = y;
    to.pos[14] = -6;
    to.ai = new AiEnemy(engine);
    to.ai.master = to;
    to.width = 0.2;
    to.side = 2;
    engine.world.enemies++;
    return to;
  }

  // CheckLevelCallback(level) — data/initworld.py:34-77
  function checkLevel(level) {
    const { world, rng } = engine;
    time = time + 1;

    if (messagecounter === 12) {
      world.displayText = 'Yet Another Asteroids Clone';
    } else if (messagecounter === 10) {
      world.displayText = `Level ${level}`;
    } else if (messagecounter === 5) {
      world.displayText = `HighScore: ${world.hiScore}`;
    } else if (messagecounter === 0) {
      messagecounter = 13;
    }
    messagecounter = messagecounter - 1;

    if (time % 30 === 0) {
      // Create enemy every 30 seconds
      const x = rng.random() * 6 - 3;
      const y = rng.random() * 4 - 2;
      const enemy = createEnemy(x, y);
      enemy.ai.state = AiEnemy.STATE_ATTACK;
      enemy.ai.target = level > 0 ? player : null;
      world.addObject(enemy);
    }

    if (time % 20 === 0) {
      // Create bonus every 20 seconds
      const x = rng.random() * 6 - 3;
      const y = rng.random() * 4 - 2;
      const bonus = createBonus(x, y, rng.random() * 2);
      world.addObject(bonus);
    }

    if (level === 0) return false;

    const monsters = world.enemies;
    if (monsters === 0) {
      if (delay === 0) {
        return true;
      }
      delay = 0;
      world.displayText = 'Level Completed';
    }
    return false;
  }

  // InitLevelCallback(level) — data/initworld.py:78-109
  function initLevel(level) {
    const { world, rng } = engine;
    messagecounter = 5;
    world.displayText = 'Prepare to Die Human';
    time = 0;
    delay = 10;

    if (level > 0) {
      player = createPlayer(0, 0);
      world.addObject(player);
    } else {
      player = null;
    }

    const numrocks = level > 0 ? level * 2 + 2 : 10;
    for (let i = 0; i < numrocks; i++) {
      let rockx = rng.random() * 6 - 3;
      const rocky = rng.random() * 4 - 2;
      // Preserves exact spawn exclusion logic (including lines 97-98 assigning rockx) from initworld.py.
      if (rockx > 0 && rockx < 1) rockx = rockx + 1;
      else if (rockx < 0 && rockx > -1) rockx = rockx - 1;
      if (rocky > 0 && rocky < 1) rockx = rocky + 1;
      else if (rocky < 0 && rocky > -1) rockx = rocky - 1;
      const rock = createRock(rockx, rocky, 2 + rng.random());
      world.addObject(rock);
    }
    return true;
  }

  return {
    initLevel,
    checkLevel,
    getState() {
      return { time, delay, messagecounter };
    },
  };
}
