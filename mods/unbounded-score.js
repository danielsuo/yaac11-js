/*
 * Unbounded Score & Live Stats Dashboard mod for Y.A.A.C. v1.1 (1996 David Bollinger).
 *
 * - Enabled by default; cleanly skipped when ?nomods or ?mods=0 is set.
 * - Tracks exact score in BigInt with no 9,999,999 ceiling plus Best Score
 *   persisted in localStorage, pace (pts/min), rock & alien breakdowns, live
 *   marksmanship, bullet vs Destructo Shield ram kills, bonus gems, wave
 *   modifiers, run time, ships lost, hyperspace jumps, and peak rocks on screen
 *   while keeping src/ 100% untouched.
 * - Renders a Win95-beveled SCORE+ Live Stats Dashboard outside #game-window,
 *   ergonomically docked across Desktop, Mobile Portrait, and Mobile Landscape.
 */

import { AlienKind, BonusKind, DEFAULTS, GameState, TICK_MS } from '../src/constants.js';

export const STOCK_MAX_SCORE = BigInt(DEFAULTS.maxScore);
export const BEST_SCORE_STORAGE_KEY = 'yaac11.scorePlus.bestScore';

export function toNonNegativeBigInt(value) {
  if (typeof value === 'bigint') return value > 0n ? value : 0n;
  if (typeof value === 'string') {
    const cleaned = value.trim().replace(/,/g, '');
    if (/^\d+$/.test(cleaned)) return BigInt(cleaned);
    return 0n;
  }
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n) || n <= 0) return 0n;
  return BigInt(n);
}

export function formatUnboundedScore(value) {
  const safe = toNonNegativeBigInt(value);
  return safe.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

export function pickScoreFontSize(formatted) {
  const len = String(formatted).length;
  if (len <= 7) return '15px';
  if (len <= 10) return '13px';
  if (len <= 13) return '11px';
  if (len <= 16) return '9.5px';
  return '8.5px';
}

export function formatRunTime(playTicks) {
  const safeTicks = Math.max(0, Math.trunc(Number(playTicks) || 0));
  const totalSec = Math.floor((safeTicks * TICK_MS) / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function computePacePtsPerMin(score, playTicks) {
  const safeScore = toNonNegativeBigInt(score);
  const safeTicks = Math.max(0, Math.trunc(Number(playTicks) || 0));
  if (safeScore <= 0n || safeTicks <= 0) return 0n;
  const elapsedMs = BigInt(safeTicks) * BigInt(TICK_MS);
  return (safeScore * 60000n) / elapsedMs;
}

export function computeMarksmanship(bulletsFired, bulletsHit) {
  const fired = Math.max(0, Math.trunc(Number(bulletsFired) || 0));
  const hits = Math.max(0, Math.trunc(Number(bulletsHit) || 0));
  if (fired <= 0) return 0;
  return Math.trunc((hits * 100) / fired);
}

export function getWaveModifiers(engine) {
  const mods = [];
  if (engine?.fastRocks) mods.push('FAST ROCKS');
  if (engine?.babyRocks) mods.push('BABY ROCKS');
  if (engine?.justMiners) mods.push('JUST MINERS');
  if (engine?.bonusORama) mods.push('BONUS-O-RAMA');
  return mods;
}

function getDefaultStorage(win) {
  try {
    if (win && win.localStorage) return win.localStorage;
  } catch (_) {
    return null;
  }
  try {
    if (typeof localStorage !== 'undefined') return localStorage;
  } catch (_) {
    return null;
  }
  return null;
}

function readPersistedBestScore(storage) {
  if (!storage || typeof storage.getItem !== 'function') return 0n;
  try {
    return toNonNegativeBigInt(storage.getItem(BEST_SCORE_STORAGE_KEY));
  } catch (_) {
    return 0n;
  }
}

function writePersistedBestScore(storage, value) {
  if (!storage || typeof storage.setItem !== 'function') return;
  try {
    storage.setItem(BEST_SCORE_STORAGE_KEY, toNonNegativeBigInt(value).toString());
  } catch (_) {
    // Ignore storage quota/sandbox restrictions cleanly.
  }
}

function createEmptyRunCounters() {
  return {
    playTicks: 0,
    wavesCleared: 0,
    peakRocks: 0,
    shipsLost: 0,
    hyperspaceJumps: 0,
    rocks: {
      total: 0,
      64: 0,
      48: 0,
      32: 0,
      24: 0,
    },
    aliens: {
      total: 0,
      wimpy: 0,
      miner: 0,
      hefty: 0,
    },
    combat: {
      bulletsFired: 0,
      bulletsHit: 0,
      bulletKills: 0,
      shieldRamKills: 0,
    },
    bonuses: {
      total: 0,
      engine: 0,
      weapon: 0,
      shield: 0,
      extraShip: 0,
    },
  };
}

export function createUnboundedScoreController({ engine, storage, win, onChange } = {}) {
  const store = storage === null ? null : (storage || getDefaultStorage(win));
  let score = toNonNegativeBigInt(engine?.score);
  let bestScore = readPersistedBestScore(store);
  if (score > bestScore) {
    bestScore = score;
    writePersistedBestScore(store, bestScore);
  }
  let counters = createEmptyRunCounters();
  counters.peakRocks = Math.max(0, engine?.rocks?.length || 0);

  let stepDepth = 0;
  const ramKilledAliens = new WeakSet();

  const origAddScore = typeof engine?.addScore === 'function' ? engine.addScore.bind(engine) : null;
  const origSetScore = typeof engine?.setScore === 'function' ? engine.setScore.bind(engine) : null;
  const origStartNewGame = typeof engine?.startNewGame === 'function' ? engine.startNewGame.bind(engine) : null;
  const origSetupNewGame = typeof engine?._setupNewGame === 'function' ? engine._setupNewGame.bind(engine) : null;
  const origLoadSavedGame = typeof engine?.loadSavedGame === 'function' ? engine.loadSavedGame.bind(engine) : null;
  const origApplyPendingLoad = typeof engine?._applyPendingLoad === 'function' ? engine._applyPendingLoad.bind(engine) : null;
  const origQuitToTitle = typeof engine?.quitToTitle === 'function' ? engine.quitToTitle.bind(engine) : null;
  const origStepTick = typeof engine?.stepTick === 'function' ? engine.stepTick.bind(engine) : null;
  const origInitWave = typeof engine?._initWave === 'function' ? engine._initWave.bind(engine) : null;
  const origSpawnRock = typeof engine?.spawnRock === 'function' ? engine.spawnRock.bind(engine) : null;
  const origDestroyRock = typeof engine?._destroyRock === 'function' ? engine._destroyRock.bind(engine) : null;
  const origSpawnPlayerBullet = typeof engine?._spawnPlayerBullet === 'function'
    ? engine._spawnPlayerBullet.bind(engine)
    : null;
  const origUpdateBullets = typeof engine?._updateBullets === 'function' ? engine._updateBullets.bind(engine) : null;
  const origUpdateAliens = typeof engine?._updateAliens === 'function' ? engine._updateAliens.bind(engine) : null;
  const origUpdateShip = typeof engine?._updateShip === 'function' ? engine._updateShip.bind(engine) : null;
  const origApplyBonusPickup = typeof engine?.applyBonusPickup === 'function'
    ? engine.applyBonusPickup.bind(engine)
    : null;

  const updateBestIfNeeded = () => {
    if (score > bestScore) {
      bestScore = score;
      writePersistedBestScore(store, bestScore);
    }
  };

  const getStats = () => {
    const pacePtsPerMin = computePacePtsPerMin(score, counters.playTicks);
    const marksmanship = computeMarksmanship(counters.combat.bulletsFired, counters.combat.bulletsHit);
    return {
      score,
      bestScore,
      overCap: score > STOCK_MAX_SCORE,
      pacePtsPerMin,
      wave: Math.max(0, Math.trunc(Number(engine?.wave) || 0)),
      modifiers: getWaveModifiers(engine),
      wavesCleared: counters.wavesCleared,
      playTicks: counters.playTicks,
      runTime: formatRunTime(counters.playTicks),
      peakRocks: counters.peakRocks,
      shipsLost: counters.shipsLost,
      hyperspaceJumps: counters.hyperspaceJumps,
      rocks: { ...counters.rocks },
      aliens: { ...counters.aliens },
      combat: {
        ...counters.combat,
        marksmanship,
      },
      bonuses: { ...counters.bonuses },
    };
  };

  const emit = (force = false) => {
    if (!force && stepDepth > 0) return;
    if (typeof onChange === 'function') {
      onChange(score, score > STOCK_MAX_SCORE, getStats());
    }
  };

  const resetRun = (initialScore = 0n, { includePeakRocks = false } = {}) => {
    score = toNonNegativeBigInt(initialScore);
    updateBestIfNeeded();
    counters = createEmptyRunCounters();
    if (includePeakRocks) {
      counters.peakRocks = Math.max(0, engine?.rocks?.length || 0);
    }
  };

  if (origAddScore) {
    engine.addScore = function wrappedAddScore(points) {
      const delta = Math.trunc(Number(points));
      if (Number.isFinite(delta) && delta !== 0) {
        score += BigInt(delta);
        if (score < 0n) score = 0n;
        updateBestIfNeeded();
      }
      const res = origAddScore(points);
      emit();
      return res;
    };
  }

  if (origSetScore) {
    engine.setScore = function wrappedSetScore(value) {
      score = toNonNegativeBigInt(value);
      updateBestIfNeeded();
      const res = origSetScore(value);
      emit();
      return res;
    };
  }

  if (origStartNewGame) {
    engine.startNewGame = function wrappedStartNewGame(...args) {
      resetRun(0n, { includePeakRocks: false });
      const res = origStartNewGame(...args);
      if (engine?.state === GameState.PLAYING) {
        counters.peakRocks = Math.max(counters.peakRocks, engine?.rocks?.length || 0);
      }
      emit();
      return res;
    };
  }

  if (origSetupNewGame) {
    engine._setupNewGame = function wrappedSetupNewGame(...args) {
      resetRun(0n, { includePeakRocks: false });
      const res = origSetupNewGame(...args);
      counters.peakRocks = Math.max(0, engine?.rocks?.length || 0);
      emit();
      return res;
    };
  }

  if (origLoadSavedGame) {
    engine.loadSavedGame = function wrappedLoadSavedGame(saveData, ...rest) {
      const res = origLoadSavedGame(saveData, ...rest);
      const isPlaying = engine?.state === GameState.PLAYING;
      const effectiveScore = isPlaying
        ? engine?.score
        : (engine?.pendingLoadData?.score ?? engine?.score);
      resetRun(toNonNegativeBigInt(effectiveScore), { includePeakRocks: isPlaying });
      emit();
      return res;
    };
  }

  if (origApplyPendingLoad) {
    engine._applyPendingLoad = function wrappedApplyPendingLoad(...args) {
      const res = origApplyPendingLoad(...args);
      resetRun(toNonNegativeBigInt(engine?.score), { includePeakRocks: true });
      emit();
      return res;
    };
  }

  if (origQuitToTitle) {
    engine.quitToTitle = function wrappedQuitToTitle(...args) {
      const res = origQuitToTitle(...args);
      if (res) {
        resetRun(0n, { includePeakRocks: false });
        emit();
      }
      return res;
    };
  }

  if (origStepTick) {
    engine.stepTick = function wrappedStepTick(...args) {
      const wasPlaying = engine.state === GameState.PLAYING;
      if (wasPlaying) {
        counters.playTicks++;
      }
      stepDepth++;
      let res;
      try {
        res = origStepTick(...args);
        if (wasPlaying && engine.state === GameState.NEXT_WAVE) {
          counters.wavesCleared++;
        }
        if (engine.state === GameState.PLAYING || engine.state === GameState.NEXT_WAVE) {
          counters.peakRocks = Math.max(counters.peakRocks, engine?.rocks?.length || 0);
        }
      } finally {
        stepDepth--;
      }
      emit(true);
      return res;
    };
  }

  if (origInitWave) {
    engine._initWave = function wrappedInitWave(...args) {
      const res = origInitWave(...args);
      counters.peakRocks = Math.max(counters.peakRocks, engine?.rocks?.length || 0);
      emit();
      return res;
    };
  }

  if (origSpawnRock) {
    engine.spawnRock = function wrappedSpawnRock(...args) {
      const rock = origSpawnRock(...args);
      counters.peakRocks = Math.max(counters.peakRocks, engine?.rocks?.length || 0);
      return rock;
    };
  }

  if (origDestroyRock) {
    engine._destroyRock = function wrappedDestroyRock(rock, awardScore, impactSource = null) {
      const eligible = Boolean(rock && !rock.dead && awardScore);
      const size = rock?.size;
      const res = origDestroyRock(rock, awardScore, impactSource);
      if (eligible && rock?.dead) {
        counters.rocks.total++;
        if (size === 64 || size === 48 || size === 32 || size === 24) {
          counters.rocks[size]++;
        }
        if (impactSource) {
          counters.combat.bulletKills++;
        } else {
          counters.combat.shieldRamKills++;
        }
        emit();
      }
      return res;
    };
  }

  if (origSpawnPlayerBullet) {
    engine._spawnPlayerBullet = function wrappedSpawnPlayerBullet(...args) {
      const res = origSpawnPlayerBullet(...args);
      counters.combat.bulletsFired++;
      emit();
      return res;
    };
  }

  if (origUpdateBullets) {
    engine._updateBullets = function wrappedUpdateBullets(...args) {
      const prevHits = Number(engine.shotsHit || 0);
      const res = origUpdateBullets(...args);
      const deltaHits = Math.max(0, Number(engine.shotsHit || 0) - prevHits);
      if (deltaHits > 0) {
        counters.combat.bulletsHit += deltaHits;
      }
      emit();
      return res;
    };
  }

  if (origUpdateShip) {
    engine._updateShip = function wrappedUpdateShip(...args) {
      const wasDead = Boolean(engine.shipDead);
      const hyperPending = Boolean(engine.ship?.alive && engine.input?.hyper?.edge);
      const aliveAliens = (engine.aliens || []).filter((a) => a && !a.dead && a.hp > 0);
      const res = origUpdateShip(...args);
      if (hyperPending && engine.input && !engine.input.hyper.edge) {
        counters.hyperspaceJumps++;
      }
      if (!wasDead && engine.shipDead) {
        counters.shipsLost++;
      }
      for (const a of aliveAliens) {
        if (a.hp <= 0) {
          ramKilledAliens.add(a);
        }
      }
      emit();
      return res;
    };
  }

  if (origUpdateAliens) {
    engine._updateAliens = function wrappedUpdateAliens(...args) {
      const pendingDead = (engine.aliens || []).filter((a) => a && !a.dead && a.hp <= 0);
      const res = origUpdateAliens(...args);
      for (const a of pendingDead) {
        if (!a.dead) continue;
        counters.aliens.total++;
        if (a.alienKind === AlienKind.WIMPY) counters.aliens.wimpy++;
        else if (a.alienKind === AlienKind.MINER) counters.aliens.miner++;
        else if (a.alienKind === AlienKind.HEFTY) counters.aliens.hefty++;

        if (ramKilledAliens.has(a)) {
          counters.combat.shieldRamKills++;
          ramKilledAliens.delete(a);
        } else {
          counters.combat.bulletKills++;
        }
      }
      if (pendingDead.length > 0) emit();
      return res;
    };
  }

  if (origApplyBonusPickup) {
    engine.applyBonusPickup = function wrappedApplyBonusPickup(bonusKind, forcedRoll = null) {
      const label = origApplyBonusPickup(bonusKind, forcedRoll);
      counters.bonuses.total++;
      if (bonusKind === BonusKind.ENGINE) counters.bonuses.engine++;
      else if (bonusKind === BonusKind.WEAPON) counters.bonuses.weapon++;
      else if (bonusKind === BonusKind.SHIELD) counters.bonuses.shield++;
      if (label === 'Extra Ship!') counters.bonuses.extraShip++;
      emit();
      return label;
    };
  }

  const destroy = () => {
    if (origAddScore) engine.addScore = origAddScore;
    if (origSetScore) engine.setScore = origSetScore;
    if (origStartNewGame) engine.startNewGame = origStartNewGame;
    if (origSetupNewGame) engine._setupNewGame = origSetupNewGame;
    if (origLoadSavedGame) engine.loadSavedGame = origLoadSavedGame;
    if (origApplyPendingLoad) engine._applyPendingLoad = origApplyPendingLoad;
    if (origQuitToTitle) engine.quitToTitle = origQuitToTitle;
    if (origStepTick) engine.stepTick = origStepTick;
    if (origInitWave) engine._initWave = origInitWave;
    if (origSpawnRock) engine.spawnRock = origSpawnRock;
    if (origDestroyRock) engine._destroyRock = origDestroyRock;
    if (origSpawnPlayerBullet) engine._spawnPlayerBullet = origSpawnPlayerBullet;
    if (origUpdateBullets) engine._updateBullets = origUpdateBullets;
    if (origUpdateAliens) engine._updateAliens = origUpdateAliens;
    if (origUpdateShip) engine._updateShip = origUpdateShip;
    if (origApplyBonusPickup) engine.applyBonusPickup = origApplyBonusPickup;
  };

  return {
    getScore: () => score,
    getBestScore: () => bestScore,
    isOverCap: () => score > STOCK_MAX_SCORE,
    getFormattedScore: () => formatUnboundedScore(score),
    getFormattedBestScore: () => formatUnboundedScore(bestScore),
    getStats,
    syncFromEngine: () => {
      score = toNonNegativeBigInt(engine?.score);
      updateBestIfNeeded();
      emit(true);
      return score;
    },
    destroy,
  };
}

const SCORE_CSS = `
#yaac-score-root {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 41;
  user-select: none;
  -webkit-user-select: none;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 10px;
}
.yaac-score-dock {
  position: fixed;
  width: 184px;
  padding: 4px 5px 5px;
  background: #c0c0c0;
  border-top: 2px solid #ffffff;
  border-left: 2px solid #ffffff;
  border-right: 2px solid #404040;
  border-bottom: 2px solid #404040;
  box-shadow:
    inset -1px -1px 0 #808080,
    inset 1px 1px 0 #dfdfdf,
    2px 2px 6px rgba(0, 0, 0, 0.35);
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 3px;
  pointer-events: auto;
  color: #000000;
}
.yaac-score-dock.collapsed {
  width: 104px;
  padding: 4px 6px 5px;
  align-items: center;
}
.yaac-score-header {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  padding: 1px 3px 1px 4px;
  background: #000080;
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.3px;
  cursor: pointer;
}
.yaac-score-dock.uncapped .yaac-score-header {
  background: #7a4f00;
}
.yaac-score-hdr-right {
  display: flex;
  align-items: center;
  gap: 4px;
}
.yaac-score-led {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #3d3200;
  border: 1px solid #000000;
  box-shadow: inset 1px 1px 0 rgba(255, 255, 255, 0.25);
}
.yaac-score-dock.uncapped .yaac-score-led {
  background: #ffd426;
  box-shadow: 0 0 6px #ffd426, inset 1px 1px 0 #fff6c2;
}
.yaac-score-toggle {
  min-width: 15px;
  height: 13px;
  padding: 0 3px;
  background: #c0c0c0;
  color: #000000;
  border-top: 1px solid #ffffff;
  border-left: 1px solid #ffffff;
  border-right: 1px solid #404040;
  border-bottom: 1px solid #404040;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 9px;
  font-weight: 700;
  line-height: 11px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.yaac-score-toggle:active {
  border-top: 1px solid #404040;
  border-left: 1px solid #404040;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
}
.yaac-score-readout {
  width: 100%;
  min-height: 23px;
  padding: 2px 4px;
  background: #c0c0c0;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  box-shadow: inset 1px 1px 0 #404040;
  color: #000000;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.yaac-score-dock.uncapped .yaac-score-readout {
  background: #fff9df;
  color: #4f2f00;
}
.yaac-score-caption {
  font-size: 9px;
  font-weight: 700;
  color: #000000;
  letter-spacing: 0.4px;
  line-height: 1;
  text-align: center;
}
.yaac-score-dock.uncapped .yaac-score-caption {
  color: #7a4f00;
}
.yaac-score-mini {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  font-size: 9px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: #202020;
  padding: 1px 2px 0;
}
.yaac-score-dock:not(.collapsed) .yaac-score-mini {
  display: none;
}
.yaac-score-stats {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.yaac-score-dock.collapsed .yaac-score-stats {
  display: none;
}
.yaac-score-group {
  background: #c0c0c0;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  padding: 3px 4px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.yaac-score-group-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 9px;
  font-weight: 700;
  color: #000080;
  letter-spacing: 0.2px;
}
.yaac-score-dock.uncapped .yaac-score-group-hdr {
  color: #6b4300;
}
.yaac-score-4grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 2px;
}
.yaac-score-3grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 2px;
}
.yaac-score-cell {
  background: #d6d6d6;
  border-top: 1px solid #808080;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  border-bottom: 1px solid #ffffff;
  padding: 1px 3px;
  display: flex;
  flex-direction: column;
  align-items: center;
  line-height: 1.1;
}
.yaac-score-cell-k {
  font-size: 8px;
  color: #383838;
  font-weight: 700;
}
.yaac-score-cell-v {
  font-size: 10px;
  font-weight: 700;
  color: #000000;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 100%;
}
.yaac-score-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  font-size: 9.5px;
  line-height: 1.15;
}
.yaac-score-row-k {
  color: #303030;
}
.yaac-score-row-v {
  font-weight: 700;
  color: #000000;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.yaac-score-mods {
  display: flex;
  flex-wrap: wrap;
  gap: 2px;
  margin-top: 1px;
}
.yaac-score-mod-badge {
  background: #000080;
  color: #ffff80;
  font-size: 8px;
  font-weight: 700;
  padding: 1px 3px;
  letter-spacing: 0.2px;
}
.yaac-score-mod-badge.none {
  background: #808080;
  color: #efefef;
}
body.yaac-touch-portrait .yaac-score-toggle,
body.yaac-touch-landscape .yaac-score-toggle {
  min-width: 22px;
  height: 19px;
  font-size: 12px;
  line-height: 17px;
}
body.yaac-touch-portrait .yaac-score-dock.collapsed {
  width: 112px;
}
body.yaac-touch-landscape .yaac-score-dock.collapsed {
  width: 96px;
  padding: 3px 5px 4px;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed),
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) {
  width: min(336px, calc(100vw - 16px));
  max-height: calc(100vh - 20px);
  overflow-y: auto;
  z-index: 50;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-stats,
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) .yaac-score-stats {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  align-items: start;
  gap: 4px;
}
body.yaac-touch-portrait .yaac-score-dock:not(.collapsed) .yaac-score-group-run,
body.yaac-touch-landscape .yaac-score-dock:not(.collapsed) .yaac-score-group-run {
  grid-row: span 2;
}
`;

export function initUnboundedScoreMod({ engine, ui, doc, win, storage } = {}) {
  const d = doc || (typeof document !== 'undefined' ? document : null);
  const w = win || (typeof window !== 'undefined' ? window : null);
  if (!d || !w || !engine || !ui) return null;

  const styleEl = d.createElement('style');
  styleEl.id = 'yaac-score-style';
  styleEl.textContent = SCORE_CSS;
  d.head.appendChild(styleEl);

  const root = d.createElement('div');
  root.id = 'yaac-score-root';

  const dock = d.createElement('div');
  dock.id = 'yaac-score-dock';
  dock.className = 'yaac-score-dock';
  dock.setAttribute('aria-label', 'SCORE+ Live Stats Dashboard');

  const header = d.createElement('div');
  header.className = 'yaac-score-header';
  const title = d.createElement('span');
  title.textContent = 'SCORE+';
  const hdrRight = d.createElement('div');
  hdrRight.className = 'yaac-score-hdr-right';
  const led = d.createElement('span');
  led.className = 'yaac-score-led';
  const toggleBtn = d.createElement('button');
  toggleBtn.type = 'button';
  toggleBtn.id = 'yaac-score-toggle';
  toggleBtn.className = 'yaac-score-toggle';
  toggleBtn.title = 'Expand or collapse Live Stats Dashboard';
  hdrRight.append(led, toggleBtn);
  header.append(title, hdrRight);

  const readout = d.createElement('div');
  readout.id = 'yaac-score-value';
  readout.className = 'yaac-score-readout';
  readout.setAttribute('aria-live', 'off');

  const caption = d.createElement('div');
  caption.className = 'yaac-score-caption';

  const miniBar = d.createElement('div');
  miniBar.className = 'yaac-score-mini';
  const miniAcc = d.createElement('span');
  const miniWave = d.createElement('span');
  miniBar.append(miniAcc, miniWave);

  const statsEl = d.createElement('div');
  statsEl.id = 'yaac-score-stats';
  statsEl.className = 'yaac-score-stats';

  const makeEl = (tag, className, text = '') => {
    const el = d.createElement(tag);
    if (className) el.className = className;
    if (text) el.textContent = text;
    return el;
  };

  const makeCell = (keyLabel) => {
    const cell = makeEl('div', 'yaac-score-cell');
    const k = makeEl('span', 'yaac-score-cell-k', keyLabel);
    const v = makeEl('span', 'yaac-score-cell-v', '0');
    cell.append(k, v);
    return { cell, val: v };
  };

  const makeRow = (keyLabel, valText = '0') => {
    const row = makeEl('div', 'yaac-score-row');
    const k = makeEl('span', 'yaac-score-row-k', keyLabel);
    const v = makeEl('span', 'yaac-score-row-v', valText);
    row.append(k, v);
    return { row, val: v };
  };

  // Group 1: Best Score, Pace, Wave & Run Telemetry
  const runGroup = makeEl('div', 'yaac-score-group yaac-score-group-run');
  const runHdr = makeEl('div', 'yaac-score-group-hdr');
  const runTitle = makeEl('span', '', 'RUN TELEMETRY');
  const runTimeVal = makeEl('span', '', '00:00');
  runHdr.append(runTitle, runTimeVal);
  const bestRow = makeRow('Best', '0');
  const paceRow = makeRow('Pace', '0/m');
  const waveRow = makeRow('Wave / Clr', '0 / 0');
  const shipHyperRow = makeRow('Lost / Hyp', '0 / 0');
  const peakRocksRow = makeRow('Peak Rocks', '0');
  const modsWrap = makeEl('div', 'yaac-score-mods');
  runGroup.append(runHdr, bestRow.row, paceRow.row, waveRow.row, shipHyperRow.row, peakRocksRow.row, modsWrap);

  // Group 2: Rocks Destroyed (64 / 48 / 32 / 24)
  const rocksGroup = makeEl('div', 'yaac-score-group');
  const rocksHdr = makeEl('div', 'yaac-score-group-hdr');
  const rocksTitle = makeEl('span', '', 'ROCKS');
  const rocksTotalVal = makeEl('span', '', '0');
  rocksHdr.append(rocksTitle, rocksTotalVal);
  const rocksGrid = makeEl('div', 'yaac-score-4grid');
  const r64 = makeCell('64');
  const r48 = makeCell('48');
  const r32 = makeCell('32');
  const r24 = makeCell('24');
  rocksGrid.append(r64.cell, r48.cell, r32.cell, r24.cell);
  rocksGroup.append(rocksHdr, rocksGrid);

  // Group 3: Badguys Destroyed (Wimpy / Miner / Hefty)
  const aliensGroup = makeEl('div', 'yaac-score-group');
  const aliensHdr = makeEl('div', 'yaac-score-group-hdr');
  const aliensTitle = makeEl('span', '', 'BADGUYS');
  const aliensTotalVal = makeEl('span', '', '0');
  aliensHdr.append(aliensTitle, aliensTotalVal);
  const aliensGrid = makeEl('div', 'yaac-score-3grid');
  const aWimpy = makeCell('WIMPY');
  const aMiner = makeCell('MINER');
  const aHefty = makeCell('HEFTY');
  aliensGrid.append(aWimpy.cell, aMiner.cell, aHefty.cell);
  aliensGroup.append(aliensHdr, aliensGrid);

  // Group 4: Combat & Accuracy
  const combatGroup = makeEl('div', 'yaac-score-group');
  const combatHdr = makeEl('div', 'yaac-score-group-hdr');
  const combatTitle = makeEl('span', '', 'COMBAT');
  const markVal = makeEl('span', '', '0% ACC');
  combatHdr.append(combatTitle, markVal);
  const shotsRow = makeRow('Fired / Hits', '0 / 0');
  const killsRow = makeRow('Bullet / Ram', '0 / 0');
  combatGroup.append(combatHdr, shotsRow.row, killsRow.row);

  // Group 5: Bonuses Collected
  const bonusGroup = makeEl('div', 'yaac-score-group');
  const bonusHdr = makeEl('div', 'yaac-score-group-hdr');
  const bonusTitle = makeEl('span', '', 'BONUSES');
  const bonusTotalVal = makeEl('span', '', '0');
  bonusHdr.append(bonusTitle, bonusTotalVal);
  const bonusGrid = makeEl('div', 'yaac-score-4grid');
  const bEng = makeCell('ENG');
  const bWpn = makeCell('WPN');
  const bShl = makeCell('SHL');
  const bShip = makeCell('+SHP');
  bonusGrid.append(bEng.cell, bWpn.cell, bShl.cell, bShip.cell);
  bonusGroup.append(bonusHdr, bonusGrid);

  statsEl.append(runGroup, rocksGroup, aliensGroup, combatGroup, bonusGroup);
  // Keep children[0..2] strictly [header, readout, caption] for compatibility.
  dock.append(header, readout, caption, miniBar, statsEl);
  root.appendChild(dock);
  d.body.appendChild(root);

  const isTouchMode = () =>
    d.body.classList.contains('yaac-touch-portrait') ||
    d.body.classList.contains('yaac-touch-landscape');

  let userCollapsedOverride = null;
  const isCollapsed = () => {
    if (userCollapsedOverride !== null) return userCollapsedOverride;
    return isTouchMode();
  };

  const syncCollapseUi = () => {
    const collapsed = isCollapsed();
    dock.classList.toggle('collapsed', collapsed);
    toggleBtn.textContent = collapsed ? '+' : '−';
    toggleBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    toggleBtn.setAttribute('aria-label', collapsed ? 'Expand Live Stats Dashboard' : 'Collapse Live Stats Dashboard');
  };

  const setText = (el, next) => {
    const str = String(next);
    if (el.textContent !== str) el.textContent = str;
  };
  let lastModsKey = null;

  const renderStats = (scoreVal, overCap, stats) => {
    const formatted = formatUnboundedScore(scoreVal);
    setText(readout, formatted);
    const nextFont = pickScoreFontSize(formatted);
    if (readout.style.fontSize !== nextFont) readout.style.fontSize = nextFont;
    dock.title = `Unbounded Score: ${formatted} (stock HUD caps at 9,999,999)`;
    dock.classList.toggle('uncapped', Boolean(overCap));
    setText(caption, overCap ? 'OVER 9.99M!' : 'UNBOUNDED');

    if (!stats) return;
    setText(miniAcc, `ACC ${stats.combat.marksmanship}%`);
    setText(miniWave, `W${stats.wave}`);

    setText(runTimeVal, stats.runTime);
    setText(bestRow.val, formatUnboundedScore(stats.bestScore));
    setText(paceRow.val, `${formatUnboundedScore(stats.pacePtsPerMin)}/m`);
    setText(waveRow.val, `${stats.wave} / ${stats.wavesCleared}`);
    setText(shipHyperRow.val, `${stats.shipsLost} / ${stats.hyperspaceJumps}`);
    setText(peakRocksRow.val, stats.peakRocks);

    const modsKey = stats.modifiers.length > 0 ? stats.modifiers.join('|') : 'STANDARD';
    if (modsKey !== lastModsKey) {
      lastModsKey = modsKey;
      modsWrap.textContent = '';
      if (stats.modifiers.length === 0) {
        modsWrap.appendChild(makeEl('span', 'yaac-score-mod-badge none', 'STANDARD'));
      } else {
        for (const m of stats.modifiers) {
          modsWrap.appendChild(makeEl('span', 'yaac-score-mod-badge', m));
        }
      }
    }

    setText(rocksTotalVal, stats.rocks.total);
    setText(r64.val, stats.rocks[64]);
    setText(r48.val, stats.rocks[48]);
    setText(r32.val, stats.rocks[32]);
    setText(r24.val, stats.rocks[24]);

    setText(aliensTotalVal, stats.aliens.total);
    setText(aWimpy.val, stats.aliens.wimpy);
    setText(aMiner.val, stats.aliens.miner);
    setText(aHefty.val, stats.aliens.hefty);

    setText(markVal, `${stats.combat.marksmanship}% ACC`);
    setText(shotsRow.val, `${stats.combat.bulletsFired} / ${stats.combat.bulletsHit}`);
    setText(killsRow.val, `${stats.combat.bulletKills} / ${stats.combat.shieldRamKills}`);

    setText(bonusTotalVal, stats.bonuses.total);
    setText(bEng.val, stats.bonuses.engine);
    setText(bWpn.val, stats.bonuses.weapon);
    setText(bShl.val, stats.bonuses.shield);
    setText(bShip.val, stats.bonuses.extraShip);
  };

  const ctrl = createUnboundedScoreController({
    engine,
    storage,
    win: w,
    onChange: renderStats,
  });
  syncCollapseUi();
  renderStats(ctrl.getScore(), ctrl.isOverCap(), ctrl.getStats());

  let positioning = false;
  const positionDock = () => {
    if (positioning || !ui.windowEl) return;
    positioning = true;
    try {
      syncCollapseUi();
      const vw = w.innerWidth || 1024;
      const vh = w.innerHeight || 768;
      const isPortraitTouch = d.body.classList.contains('yaac-touch-portrait');
      const isLandscapeTouch = d.body.classList.contains('yaac-touch-landscape');
      const collapsed = isCollapsed();

      const scoreRect = dock.getBoundingClientRect();
      const scoreW = Math.round(scoreRect.width) || (collapsed ? 104 : 184);
      const scoreH = Math.round(scoreRect.height) || (collapsed ? 74 : 330);
      const winRect = ui.windowEl.getBoundingClientRect();
      const easyEl = typeof d.getElementById === 'function' ? d.getElementById('yaac-easy-dock') : null;
      const easyRect = easyEl ? easyEl.getBoundingClientRect() : null;
      const touchBarEl = typeof d.querySelector === 'function' ? d.querySelector('.yaac-touch-bar') : null;
      const touchBarRect = touchBarEl ? touchBarEl.getBoundingClientRect() : null;

      let left;
      let top;

      if (isPortraitTouch) {
        const minTop = Math.round(winRect.bottom + 6);
        if (!collapsed) {
          left = Math.round((vw - scoreW) / 2);
          const maxBottom = touchBarRect ? Math.round(touchBarRect.top - 6) : vh - 8;
          if (minTop + scoreH <= maxBottom) {
            top = minTop;
          } else {
            top = Math.round(Math.max(4, Math.min(maxBottom - scoreH, (vh - scoreH) / 2)));
          }
        } else if (easyRect) {
          const roomAboveEasy = Math.round(easyRect.top) - minTop;
          if (roomAboveEasy >= scoreH + 8) {
            left = Math.round(easyRect.left + (easyRect.width - scoreW) / 2);
            top = Math.round(easyRect.top - scoreH - 8);
          } else {
            top = Math.round(easyRect.top + (easyRect.height - scoreH) / 2);
            left = easyRect.left - scoreW - 8 >= 6
              ? Math.round(easyRect.left - scoreW - 8)
              : Math.round(easyRect.right + 8);
          }
        } else {
          left = Math.round((vw - scoreW) / 2);
          top = minTop;
        }
      } else if (isLandscapeTouch) {
        if (!collapsed) {
          left = Math.round((vw - scoreW) / 2);
          top = Math.round(Math.max(8, (vh - scoreH) / 2));
        } else if (easyRect) {
          if (easyRect.top - 8 >= scoreH + 8) {
            left = Math.round(easyRect.left + (easyRect.width - scoreW) / 2);
            top = Math.round(easyRect.top - scoreH - 8);
          } else {
            left = Math.max(Math.round(winRect.right + 6), Math.round(easyRect.left - scoreW - 8));
            top = Math.round(easyRect.top);
          }
        } else {
          left = Math.round(vw - scoreW - 8);
          top = 8;
        }
      } else {
        // Desktop: dock cleanly on the left of #game-window (leaving EASY on the right),
        // or stack above EASY when viewport left margin is tighter than panel width.
        if (winRect.left >= scoreW + 14) {
          left = Math.round(winRect.left - scoreW - 14);
          top = Math.round(Math.max(8, Math.min(vh - scoreH - 8, winRect.top)));
        } else if (easyRect && easyRect.top - scoreH - 10 >= 8) {
          left = Math.round(easyRect.left + (easyRect.width - scoreW) / 2);
          top = Math.round(easyRect.top - scoreH - 10);
        } else if (vw - winRect.right >= scoreW + 14) {
          left = Math.round(winRect.right + 14);
          top = Math.round(Math.max(8, winRect.top));
        } else {
          left = Math.round(vw - scoreW - 10);
          top = 10;
        }
      }

      dock.style.left = `${Math.max(4, Math.min(vw - scoreW - 4, left))}px`;
      dock.style.top = `${Math.max(4, Math.min(vh - scoreH - 4, top))}px`;
    } finally {
      positioning = false;
    }
  };

  const onToggleClick = (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
    userCollapsedOverride = !isCollapsed();
    syncCollapseUi();
    positionDock();
    if (typeof toggleBtn.blur === 'function') toggleBtn.blur();
  };
  const onHeaderClick = (e) => {
    if (e && e.target === toggleBtn) return;
    onToggleClick(e);
  };
  if (typeof toggleBtn.addEventListener === 'function') {
    toggleBtn.addEventListener('click', onToggleClick);
  }
  if (typeof header.addEventListener === 'function') {
    header.addEventListener('click', onHeaderClick);
  }

  if (typeof w.addEventListener === 'function') {
    w.addEventListener('resize', positionDock);
    w.addEventListener('orientationchange', positionDock);
  }

  let observer = null;
  if (typeof w.MutationObserver === 'function' && ui.windowEl) {
    observer = new w.MutationObserver(() => positionDock());
    observer.observe(ui.windowEl, { attributes: true, attributeFilter: ['style'] });
    observer.observe(d.body, { attributes: true, attributeFilter: ['class'] });
    const easyEl = typeof d.getElementById === 'function' ? d.getElementById('yaac-easy-dock') : null;
    if (easyEl) {
      observer.observe(easyEl, { attributes: true, attributeFilter: ['style', 'class'] });
    }
  }

  positionDock();

  return {
    id: 'unbounded-score',
    root,
    dock,
    header,
    readout,
    toggleBtn,
    statsEl,
    controller: ctrl,
    positionDock,
    isCollapsed,
    setCollapsed(next) {
      userCollapsedOverride = next === null ? null : Boolean(next);
      syncCollapseUi();
      positionDock();
    },
    destroy() {
      ctrl.destroy();
      if (observer) observer.disconnect();
      if (typeof toggleBtn.removeEventListener === 'function') {
        toggleBtn.removeEventListener('click', onToggleClick);
      }
      if (typeof header.removeEventListener === 'function') {
        header.removeEventListener('click', onHeaderClick);
      }
      if (typeof w.removeEventListener === 'function') {
        w.removeEventListener('resize', positionDock);
        w.removeEventListener('orientationchange', positionDock);
      }
      root.remove();
      styleEl.remove();
    },
  };
}

