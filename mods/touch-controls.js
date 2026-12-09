/*
 * Mobile & Touch Controls mod for Y.A.A.C. v1.1 (1996 David Bollinger).
 *
 * - Auto-activates only on touch/coarse-pointer devices (or when ?touch=1 is passed).
 * - Disabled on desktop (zero DOM nodes added, zero UI/layout changes), or via ?touch=0 / ?nomods.
 * - Multi-touch hold controls for Rotate CCW, Rotate CW, Thrust, Fire, Shield, and Hyperspace,
 *   plus quick New / Pause / Sound buttons in crisp Windows 95 beveled style.
 * - Reserves non-overlapping padding in both portrait (bottom deck) and landscape (side wings).
 */

import { GameState } from '../src/constants.js';

export function shouldEnableTouchControls({
  search = '',
  maxTouchPoints = 0,
  coarsePointer = false,
  finePointer = true,
  hasTouchEvent = false,
} = {}) {
  const params = new URLSearchParams(search);
  const flag = params.get('touch');
  if (flag === '1' || flag === 'true') return true;
  if (flag === '0' || flag === 'false') return false;
  if (coarsePointer) return true;
  if ((maxTouchPoints > 0 || hasTouchEvent) && !finePointer) return true;
  return false;
}

const TOUCH_CSS = `
#yaac-touch-root {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 40;
  user-select: none;
  -webkit-user-select: none;
  touch-action: none;
  font-family: "MS Sans Serif", Tahoma, Arial, sans-serif;
}
.yaac-touch-bar {
  position: fixed;
  display: flex;
  gap: 6px;
  pointer-events: auto;
  touch-action: none;
}
.yaac-touch-pad {
  position: fixed;
  display: grid;
  gap: 8px;
  pointer-events: auto;
  touch-action: none;
}
.yaac-touch-btn {
  min-width: 54px;
  min-height: 52px;
  padding: 4px 8px;
  background: rgba(192, 192, 192, 0.94);
  color: #000000;
  border-top: 2px solid #ffffff;
  border-left: 2px solid #ffffff;
  border-right: 2px solid #404040;
  border-bottom: 2px solid #404040;
  box-shadow: inset -1px -1px 0 #808080, inset 1px 1px 0 #dfdfdf;
  font: 700 11px/1.1 "MS Sans Serif", Tahoma, Arial, sans-serif;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  touch-action: none;
  -webkit-tap-highlight-color: transparent;
}
.yaac-touch-btn.active {
  background: #a8a8a8;
  border-top: 2px solid #404040;
  border-left: 2px solid #404040;
  border-right: 2px solid #ffffff;
  border-bottom: 2px solid #ffffff;
  box-shadow: inset 1px 1px 0 #808080;
  padding: 5px 7px 3px 9px;
}
.yaac-touch-btn .glyph {
  font-size: 16px;
  line-height: 1;
  margin-bottom: 2px;
}
.yaac-touch-btn.fire {
  color: #800000;
}
.yaac-touch-btn.shield {
  color: #000080;
}
.yaac-touch-btn.thrust {
  color: #005800;
}
.yaac-touch-btn.util {
  min-width: 56px;
  min-height: 34px;
  font-size: 10px;
}

/* Portrait layout: utility strip + dual thumb pads docked cleanly below the Win95 window */
body.yaac-touch-portrait .yaac-touch-bar {
  left: 50%;
  transform: translateX(-50%);
  bottom: calc(154px + env(safe-area-inset-bottom));
}
body.yaac-touch-portrait .yaac-touch-pad.left {
  left: max(10px, env(safe-area-inset-left));
  bottom: max(12px, env(safe-area-inset-bottom));
  grid-template-columns: repeat(2, 74px);
  grid-template-rows: 58px 66px;
}
body.yaac-touch-portrait .yaac-touch-pad.left [data-action="thrust"] {
  grid-column: 1 / span 2;
}
body.yaac-touch-portrait .yaac-touch-pad.left [data-action="spinCCW"],
body.yaac-touch-portrait .yaac-touch-pad.left [data-action="spinCW"] {
  grid-row: 2;
}
body.yaac-touch-portrait .yaac-touch-pad.right {
  right: max(10px, env(safe-area-inset-right));
  bottom: max(12px, env(safe-area-inset-bottom));
  grid-template-columns: repeat(2, 74px);
  grid-template-rows: 58px 66px;
}
body.yaac-touch-portrait .yaac-touch-pad.right [data-action="fire"] {
  grid-column: 1 / span 2;
  grid-row: 2;
}

/* Landscape layout: compact left/right thumb wings flanking the centered Win95 window */
body.yaac-touch-landscape .yaac-touch-bar {
  left: max(8px, env(safe-area-inset-left));
  top: max(8px, env(safe-area-inset-top));
  flex-direction: column;
  gap: 5px;
}
body.yaac-touch-landscape .yaac-touch-bar .yaac-touch-btn.util {
  min-width: 62px;
  min-height: 32px;
}
body.yaac-touch-landscape .yaac-touch-pad.left {
  left: max(8px, env(safe-area-inset-left));
  bottom: max(10px, env(safe-area-inset-bottom));
  grid-template-columns: repeat(2, 58px);
  grid-template-rows: 54px 58px;
  gap: 6px;
}
body.yaac-touch-landscape .yaac-touch-pad.left [data-action="thrust"] {
  grid-column: 1 / span 2;
}
body.yaac-touch-landscape .yaac-touch-pad.left [data-action="spinCCW"],
body.yaac-touch-landscape .yaac-touch-pad.left [data-action="spinCW"] {
  grid-row: 2;
}
body.yaac-touch-landscape .yaac-touch-pad.right {
  right: max(8px, env(safe-area-inset-right));
  bottom: max(10px, env(safe-area-inset-bottom));
  grid-template-columns: repeat(2, 58px);
  grid-template-rows: 54px 58px;
  gap: 6px;
}
body.yaac-touch-landscape .yaac-touch-pad.right [data-action="fire"] {
  grid-column: 1 / span 2;
  grid-row: 2;
}
`;

export function initTouchControlsMod({ engine, ui, audio, search = '', doc, win } = {}) {
  const d = doc || (typeof document !== 'undefined' ? document : null);
  const w = win || (typeof window !== 'undefined' ? window : null);
  if (!d || !w || !engine || !ui) return null;

  const coarsePointer = typeof w.matchMedia === 'function' && w.matchMedia('(pointer: coarse)').matches;
  const finePointer = typeof w.matchMedia === 'function' ? w.matchMedia('(pointer: fine)').matches : true;
  const maxTouchPoints = Number(w.navigator?.maxTouchPoints || 0);
  const hasTouchEvent = 'ontouchstart' in w;

  if (!shouldEnableTouchControls({ search, maxTouchPoints, coarsePointer, finePointer, hasTouchEvent })) {
    return null;
  }

  const styleEl = d.createElement('style');
  styleEl.id = 'yaac-touch-style';
  styleEl.textContent = TOUCH_CSS;
  d.head.appendChild(styleEl);

  const root = d.createElement('div');
  root.id = 'yaac-touch-root';
  root.setAttribute('aria-label', 'Touch Controls');

  // Track active pointerId -> action across simultaneous touches.
  const pointerActions = new Map();
  const actionButtons = new Map();

  const recomputeAction = (action) => {
    let held = false;
    for (const a of pointerActions.values()) {
      if (a === action) { held = true; break; }
    }
    engine.setAction(action, held);
    const btn = actionButtons.get(action);
    if (btn) btn.classList.toggle('active', held);
  };

  const releaseAll = () => {
    const prev = new Set(pointerActions.values());
    pointerActions.clear();
    for (const action of prev) recomputeAction(action);
  };

  const makeHoldBtn = (action, glyph, label, extraClass = '') => {
    const btn = d.createElement('button');
    btn.type = 'button';
    btn.className = `yaac-touch-btn ${extraClass}`.trim();
    btn.dataset.action = action;
    btn.setAttribute('aria-label', label);

    const g = d.createElement('span');
    g.className = 'glyph';
    g.textContent = glyph;
    const t = d.createElement('span');
    t.textContent = label;
    btn.append(g, t);

    btn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      if (audio) audio.unlock();
      if (engine.modalOpen) return;
      if (engine.state === GameState.TITLE || engine.state === GameState.PAUSED) {
        engine.handleCanvasClick();
        if (action === 'fire' || action === 'hyper') return;
      }
      pointerActions.set(e.pointerId, action);
      try { btn.setPointerCapture(e.pointerId); } catch { /* synthetic events */ }
      recomputeAction(action);
    });

    // Support thumb-sliding between CCW and CW without lifting.
    btn.addEventListener('pointermove', (e) => {
      const cur = pointerActions.get(e.pointerId);
      if (!cur || (cur !== 'spinCCW' && cur !== 'spinCW')) return;
      const hit = d.elementFromPoint(e.clientX, e.clientY)?.closest?.('[data-action]');
      const next = hit?.dataset?.action;
      if ((next === 'spinCCW' || next === 'spinCW') && next !== cur) {
        pointerActions.set(e.pointerId, next);
        recomputeAction(cur);
        recomputeAction(next);
      }
    });

    const release = (e) => {
      const cur = pointerActions.get(e.pointerId);
      if (!cur) return;
      pointerActions.delete(e.pointerId);
      recomputeAction(cur);
    };
    btn.addEventListener('pointerup', release);
    btn.addEventListener('pointercancel', release);
    btn.addEventListener('lostpointercapture', release);
    btn.addEventListener('contextmenu', (e) => e.preventDefault());

    actionButtons.set(action, btn);
    return btn;
  };

  const makeUtilBtn = (id, label, onTap) => {
    const btn = d.createElement('button');
    btn.type = 'button';
    btn.className = 'yaac-touch-btn util';
    btn.dataset.util = id;
    btn.textContent = label;
    btn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      if (audio) audio.unlock();
      releaseAll();
      onTap();
    });
    return btn;
  };

  const utilBar = d.createElement('div');
  utilBar.className = 'yaac-touch-bar';
  const pauseBtn = makeUtilBtn('pause', 'PAUSE', () => {
    if (engine.canSaveOrQuit()) ui.executeCommand('pause');
    else if (engine.state === GameState.TITLE) ui.executeCommand('new');
  });
  utilBar.append(
    makeUtilBtn('new', 'NEW', () => ui.executeCommand('new')),
    pauseBtn,
    makeUtilBtn('sound', 'AUDIO', () => ui.executeCommand('sound')),
  );

  const leftPad = d.createElement('div');
  leftPad.className = 'yaac-touch-pad left';
  leftPad.append(
    makeHoldBtn('thrust', '▲', 'THRUST', 'thrust'),
    makeHoldBtn('spinCCW', '◀', 'CCW'),
    makeHoldBtn('spinCW', '▶', 'CW'),
  );

  const rightPad = d.createElement('div');
  rightPad.className = 'yaac-touch-pad right';
  rightPad.append(
    makeHoldBtn('shield', '◈', 'SHIELD', 'shield'),
    makeHoldBtn('hyper', '✦', 'HYPER'),
    makeHoldBtn('fire', '●', 'FIRE', 'fire'),
  );

  root.append(utilBar, leftPad, rightPad);
  d.body.appendChild(root);

  const updateLayout = () => {
    const portrait = w.innerHeight >= w.innerWidth;
    d.body.classList.toggle('yaac-touch-portrait', portrait);
    d.body.classList.toggle('yaac-touch-landscape', !portrait);
    if (ui.desktop) {
      if (portrait) {
        ui.desktop.dataset.padX = '10';
        ui.desktop.dataset.padY = '216';
        ui.desktop.dataset.dockTop = '1';
      } else {
        // Reserve 140px on each side for thumb wings so Win95 window is never occluded.
        ui.desktop.dataset.padX = '280';
        ui.desktop.dataset.padY = '12';
        delete ui.desktop.dataset.dockTop;
      }
      ui.fitToViewport();
    }
  };

  const onVis = () => { if (d.hidden) releaseAll(); };
  w.addEventListener('resize', updateLayout);
  w.addEventListener('orientationchange', updateLayout);
  w.addEventListener('blur', releaseAll);
  d.addEventListener('visibilitychange', onVis);
  updateLayout();

  return {
    id: 'touch-controls',
    root,
    releaseAll,
    updateLayout,
    destroy() {
      releaseAll();
      w.removeEventListener('resize', updateLayout);
      w.removeEventListener('orientationchange', updateLayout);
      w.removeEventListener('blur', releaseAll);
      d.removeEventListener('visibilitychange', onVis);
      d.body.classList.remove('yaac-touch-portrait', 'yaac-touch-landscape');
      if (ui.desktop) {
        delete ui.desktop.dataset.padX;
        delete ui.desktop.dataset.padY;
        delete ui.desktop.dataset.dockTop;
        ui.fitToViewport();
      }
      root.remove();
      styleEl.remove();
    },
  };
}
