/*
 * Unbounded Score companion mod for Y.A.A.C. v1.1 (1996 David Bollinger).
 *
 * - Enabled by default; cleanly skipped when ?nomods or ?mods=0 is set.
 * - Tracks exact score in BigInt with no 9,999,999 ceiling while keeping
 *   the stock 1996 engine.score and main Win95 window HUD 100% untouched.
 * - Renders a Win95-beveled SCORE+ companion panel outside #yaac-window,
 *   aligned neatly alongside/above the EASY mod dock across Desktop,
 *   Mobile Portrait, and Mobile Landscape layouts.
 */

import { DEFAULTS } from '../src/constants.js';

export const STOCK_MAX_SCORE = BigInt(DEFAULTS.maxScore);

export function toNonNegativeBigInt(value) {
  if (typeof value === 'bigint') return value > 0n ? value : 0n;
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

export function createUnboundedScoreController({ engine, onChange } = {}) {
  let score = toNonNegativeBigInt(engine?.score);

  const origAddScore = typeof engine?.addScore === 'function' ? engine.addScore.bind(engine) : null;
  const origSetScore = typeof engine?.setScore === 'function' ? engine.setScore.bind(engine) : null;
  const origStartNewGame = typeof engine?.startNewGame === 'function' ? engine.startNewGame.bind(engine) : null;
  const origLoadSavedGame = typeof engine?.loadSavedGame === 'function' ? engine.loadSavedGame.bind(engine) : null;
  const origQuitToTitle = typeof engine?.quitToTitle === 'function' ? engine.quitToTitle.bind(engine) : null;

  const emit = () => {
    if (typeof onChange === 'function') {
      onChange(score, score > STOCK_MAX_SCORE);
    }
  };

  if (origAddScore) {
    engine.addScore = function wrappedAddScore(points) {
      const delta = Math.trunc(Number(points));
      if (Number.isFinite(delta) && delta !== 0) {
        score += BigInt(delta);
        if (score < 0n) score = 0n;
      }
      const res = origAddScore(points);
      emit();
      return res;
    };
  }

  if (origSetScore) {
    engine.setScore = function wrappedSetScore(value) {
      score = toNonNegativeBigInt(value);
      const res = origSetScore(value);
      emit();
      return res;
    };
  }

  if (origStartNewGame) {
    engine.startNewGame = function wrappedStartNewGame(...args) {
      score = 0n;
      emit();
      return origStartNewGame(...args);
    };
  }

  if (origLoadSavedGame) {
    engine.loadSavedGame = function wrappedLoadSavedGame(saveData, ...rest) {
      score = toNonNegativeBigInt(saveData?.score);
      emit();
      return origLoadSavedGame(saveData, ...rest);
    };
  }

  if (origQuitToTitle) {
    engine.quitToTitle = function wrappedQuitToTitle(...args) {
      const res = origQuitToTitle(...args);
      if (res) {
        score = 0n;
        emit();
      }
      return res;
    };
  }

  const destroy = () => {
    if (origAddScore) engine.addScore = origAddScore;
    if (origSetScore) engine.setScore = origSetScore;
    if (origStartNewGame) engine.startNewGame = origStartNewGame;
    if (origLoadSavedGame) engine.loadSavedGame = origLoadSavedGame;
    if (origQuitToTitle) engine.quitToTitle = origQuitToTitle;
  };

  return {
    getScore: () => score,
    isOverCap: () => score > STOCK_MAX_SCORE,
    getFormattedScore: () => formatUnboundedScore(score),
    syncFromEngine: () => {
      score = toNonNegativeBigInt(engine?.score);
      emit();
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
}
.yaac-score-dock {
  position: fixed;
  width: 104px;
  padding: 5px 7px 6px;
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
  align-items: center;
  gap: 4px;
  pointer-events: auto;
}
.yaac-score-header {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 1px 4px;
  background: #000080;
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.3px;
}
.yaac-score-dock.uncapped .yaac-score-header {
  background: #7a4f00;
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
.yaac-score-readout {
  width: 100%;
  min-height: 24px;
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
}
.yaac-score-dock.uncapped .yaac-score-caption {
  color: #7a4f00;
}
body.yaac-touch-portrait .yaac-score-dock {
  width: 112px;
}
body.yaac-touch-landscape .yaac-score-dock {
  width: 96px;
  padding: 4px 6px 5px;
}
`;

export function initUnboundedScoreMod({ engine, ui, doc, win } = {}) {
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
  dock.setAttribute('aria-label', 'Unbounded Score Companion Panel');

  const header = d.createElement('div');
  header.className = 'yaac-score-header';
  const title = d.createElement('span');
  title.textContent = 'SCORE+';
  const led = d.createElement('span');
  led.className = 'yaac-score-led';
  header.append(title, led);

  const readout = d.createElement('div');
  readout.id = 'yaac-score-value';
  readout.className = 'yaac-score-readout';
  readout.setAttribute('aria-live', 'off');

  const caption = d.createElement('div');
  caption.className = 'yaac-score-caption';

  dock.append(header, readout, caption);
  root.appendChild(dock);
  d.body.appendChild(root);

  const renderScore = (scoreVal, overCap) => {
    const formatted = formatUnboundedScore(scoreVal);
    readout.textContent = formatted;
    readout.style.fontSize = pickScoreFontSize(formatted);
    dock.title = `Unbounded Score: ${formatted} (stock HUD caps at 9,999,999)`;
    dock.classList.toggle('uncapped', Boolean(overCap));
    caption.textContent = overCap ? 'OVER 9.99M!' : 'UNBOUNDED';
  };

  const ctrl = createUnboundedScoreController({
    engine,
    onChange: renderScore,
  });
  renderScore(ctrl.getScore(), ctrl.isOverCap());

  let positioning = false;
  const positionDock = () => {
    if (positioning || !ui.windowEl) return;
    positioning = true;
    try {
      const vw = w.innerWidth || 1024;
      const vh = w.innerHeight || 768;
      const isPortraitTouch = d.body.classList.contains('yaac-touch-portrait');
      const isLandscapeTouch = d.body.classList.contains('yaac-touch-landscape');

      const scoreRect = dock.getBoundingClientRect();
      const scoreW = Math.round(scoreRect.width) || 104;
      const scoreH = Math.round(scoreRect.height) || 64;
      const winRect = ui.windowEl.getBoundingClientRect();
      const easyEl = typeof d.getElementById === 'function' ? d.getElementById('yaac-easy-dock') : null;
      const easyRect = easyEl ? easyEl.getBoundingClientRect() : null;

      let left;
      let top;

      if (isPortraitTouch) {
        const minTop = Math.round(winRect.bottom + 6);
        if (easyRect) {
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
        if (easyRect) {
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
        // Desktop: stack cleanly right above the EASY dock (or right-aligned beside Win95 window).
        if (easyRect && easyRect.top - scoreH - 10 >= 8) {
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

  w.addEventListener('resize', positionDock);
  w.addEventListener('orientationchange', positionDock);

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
    readout,
    controller: ctrl,
    positionDock,
    destroy() {
      ctrl.destroy();
      if (observer) observer.disconnect();
      w.removeEventListener('resize', positionDock);
      w.removeEventListener('orientationchange', positionDock);
      root.remove();
      styleEl.remove();
    },
  };
}
