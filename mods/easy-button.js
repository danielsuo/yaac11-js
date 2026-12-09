/*
 * Big Red EASY Button mod for Y.A.A.C. v1.1 (1996 David Bollinger).
 *
 * - Enabled by default; cleanly skipped when ?nomods or ?mods=0 is set.
 * - Renders a tactile Win95-framed big red EASY button in the most ergonomic,
 *   non-overlapping position in Desktop, Mobile Portrait, and Mobile Landscape.
 * - Press-and-hold snapshots current ship/cheat settings, maxes all good stats
 *   and checks all 6 good toggles (leaving friction untouched), and continuously
 *   engages maxed bounce+destroy shields, maxed firing, and clockwise (CW) spin
 *   every frame while held. Cleanly disengages EASY's virtual inputs and restores
 *   the exact snapshot on release (pointerup / pointercancel / lostpointercapture /
 *   touchend / touchcancel / blur / visibilitychange / modal open).
 * - Multi-touch and keyboard-composition safe alongside manual controls.
 */

import { GameState } from '../src/constants.js';

export const EASY_MAX_SETTINGS = Object.freeze({
  engMax: 100,
  wpnMax: 100,
  shlMax: 100,
  engCur: 100,
  wpnCur: 100,
  shlCur: 100,
  engRate: 9,
  wpnRate: 9,
  shlRate: 9,
  mainGuns: 3,
  bultDist: 50,
  bultSpeed: 12,
  autoBrake: true,
  recoilOn: false,
  sideGuns: true,
  tailGun: true,
  destructoShield: true,
  repulsorShield: true,
});

export const EASY_ACTIONS = Object.freeze(['spinCW', 'fire', 'shield']);
const EASY_ACTION_SET = new Set(EASY_ACTIONS);

const SNAPSHOT_KEYS = Object.keys(EASY_MAX_SETTINGS);

const RESET_STATES = new Set([
  GameState.START_NEW_FADE_OUT,
  GameState.START_NEW_FADE_IN,
  GameState.LOAD_FADE_OUT,
  GameState.LOAD_FADE_IN,
  GameState.GAME_OVER_FADE_OUT,
  GameState.GAME_OVER_HISCORE,
  GameState.TITLE_FADE_IN,
]);

export function captureEasySnapshot(engine) {
  const snap = {};
  for (const key of SNAPSHOT_KEYS) {
    snap[key] = engine[key];
  }
  return snap;
}

export function applyEasyMax(engine) {
  for (const key of SNAPSHOT_KEYS) {
    engine[key] = EASY_MAX_SETTINGS[key];
  }
}

export function restoreEasySnapshot(engine, snapshot) {
  if (!snapshot) return false;
  engine.engMax = snapshot.engMax;
  engine.wpnMax = snapshot.wpnMax;
  engine.shlMax = snapshot.shlMax;
  engine.engCur = Math.min(engine.engMax, snapshot.engCur);
  engine.wpnCur = Math.min(engine.wpnMax, snapshot.wpnCur);
  engine.shlCur = Math.min(engine.shlMax, snapshot.shlCur);
  engine.engRate = snapshot.engRate;
  engine.wpnRate = snapshot.wpnRate;
  engine.shlRate = snapshot.shlRate;
  engine.mainGuns = snapshot.mainGuns;
  engine.bultDist = snapshot.bultDist;
  engine.bultSpeed = snapshot.bultSpeed;
  engine.autoBrake = Boolean(snapshot.autoBrake);
  engine.recoilOn = Boolean(snapshot.recoilOn);
  engine.sideGuns = Boolean(snapshot.sideGuns);
  engine.tailGun = Boolean(snapshot.tailGun);
  engine.destructoShield = Boolean(snapshot.destructoShield);
  engine.repulsorShield = Boolean(snapshot.repulsorShield);
  return true;
}

export function createEasyController({ engine, ui, onHoldChange } = {}) {
  const pointers = new Set();
  const touches = new Set();
  let active = false;
  let snapshot = null;
  let lastState = engine?.state;

  const origSetAction = typeof engine?.setAction === 'function' ? engine.setAction.bind(engine) : null;
  const origClearInput = typeof engine?.clearInput === 'function' ? engine.clearInput.bind(engine) : null;
  const origStepTick = typeof engine?.stepTick === 'function' ? engine.stepTick.bind(engine) : null;

  const manualHeld = {
    spinCW: Boolean(engine?.input?.spinCW?.held),
    fire: Boolean(engine?.input?.fire?.held),
    shield: Boolean(engine?.input?.shield?.held),
  };

  const syncManualFromEngine = () => {
    if (!engine?.input) return;
    for (const action of EASY_ACTIONS) {
      manualHeld[action] = Boolean(engine.input[action]?.held);
    }
  };

  const engageVirtualInputs = () => {
    if (!engine?.input) return;
    for (const action of EASY_ACTIONS) {
      const slot = engine.input[action];
      if (!slot) continue;
      if (origSetAction) {
        if (!slot.held) origSetAction(action, true);
      } else {
        slot.held = true;
        slot.edge = true;
      }
    }
  };

  const disengageVirtualInputs = () => {
    if (!engine?.input) return;
    for (const action of EASY_ACTIONS) {
      const slot = engine.input[action];
      if (!slot) continue;
      if (manualHeld[action]) {
        if (origSetAction) origSetAction(action, true);
        else slot.held = true;
      } else {
        slot.held = false;
        slot.edge = false;
      }
    }
  };

  const syncUi = () => {
    if (ui && typeof ui.syncHud === 'function') {
      ui.syncHud(true);
    }
  };

  const emitChange = (held) => {
    if (typeof onHoldChange === 'function') {
      onHoldChange(held);
    }
  };

  const beginHold = (id = 'default', kind = 'pointer') => {
    if (!engine || engine.modalOpen) return false;
    if (kind === 'touch') touches.add(id);
    else pointers.add(id);
    if (!active) {
      syncManualFromEngine();
      snapshot = captureEasySnapshot(engine);
      applyEasyMax(engine);
      active = true;
      lastState = engine.state;
      engageVirtualInputs();
      syncUi();
      emitChange(true);
    }
    return true;
  };

  const finishRestore = () => {
    const snap = snapshot;
    snapshot = null;
    active = false;
    restoreEasySnapshot(engine, snap);
    disengageVirtualInputs();
    syncUi();
    emitChange(false);
    return true;
  };

  const endHold = (id = 'default', kind = 'pointer') => {
    if (kind === 'touch') touches.delete(id);
    else pointers.delete(id);
    if (active && pointers.size === 0 && touches.size === 0) {
      return finishRestore();
    }
    return false;
  };

  const releaseAll = () => {
    pointers.clear();
    touches.clear();
    if (active) {
      return finishRestore();
    }
    return false;
  };

  const cancelHold = () => {
    const wasActive = active || pointers.size > 0 || touches.size > 0;
    pointers.clear();
    touches.clear();
    snapshot = null;
    active = false;
    if (wasActive) {
      disengageVirtualInputs();
      syncUi();
      emitChange(false);
    }
    return wasActive;
  };

  const onEngineState = (nextState) => {
    const transitioned = nextState !== lastState;
    lastState = nextState;
    if (!active) return false;
    if (RESET_STATES.has(nextState) || (transitioned && nextState === GameState.TITLE)) {
      return cancelHold();
    }
    return false;
  };

  if (origSetAction) {
    engine.setAction = function wrappedSetAction(action, down) {
      if (EASY_ACTION_SET.has(action)) {
        manualHeld[action] = Boolean(down);
        if (active) {
          if (down) return origSetAction(action, true);
          if (engine.input?.[action]) {
            engine.input[action].held = true;
          }
          return;
        }
      }
      return origSetAction(action, down);
    };
  }

  if (origClearInput) {
    engine.clearInput = function wrappedClearInput() {
      manualHeld.spinCW = false;
      manualHeld.fire = false;
      manualHeld.shield = false;
      return origClearInput();
    };
  }

  if (origStepTick) {
    engine.stepTick = function wrappedStepTick(...args) {
      if (active && engine.state === GameState.PLAYING) {
        applyEasyMax(engine);
        engageVirtualInputs();
      }
      const res = origStepTick(...args);
      onEngineState(engine.state);
      if (active && engine.state === GameState.PLAYING) {
        applyEasyMax(engine);
        engageVirtualInputs();
      }
      return res;
    };
  }

  const destroy = () => {
    releaseAll();
    if (origSetAction) engine.setAction = origSetAction;
    if (origClearInput) engine.clearInput = origClearInput;
    if (origStepTick) engine.stepTick = origStepTick;
  };

  return {
    isActive: () => active,
    getSnapshot: () => (snapshot ? { ...snapshot } : null),
    beginHold,
    endHold,
    releaseAll,
    cancelHold,
    onEngineState,
    destroy,
  };
}

const EASY_CSS = `
#yaac-easy-root {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 41;
  user-select: none;
  -webkit-user-select: none;
  touch-action: none;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
}
.yaac-easy-dock {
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
  gap: 5px;
  pointer-events: auto;
  touch-action: none;
}
.yaac-easy-header {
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
.yaac-easy-dock.active .yaac-easy-header {
  background: #800000;
}
.yaac-easy-led {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #480000;
  border: 1px solid #000000;
  box-shadow: inset 1px 1px 0 rgba(255, 255, 255, 0.25);
}
.yaac-easy-dock.active .yaac-easy-led {
  background: #ff3030;
  box-shadow: 0 0 6px #ff4040, inset 1px 1px 0 #ffd0d0;
}
.yaac-easy-well {
  width: 82px;
  height: 82px;
  border-radius: 50%;
  background: #9a9a9a;
  border-top: 2px solid #404040;
  border-left: 2px solid #404040;
  border-right: 2px solid #ffffff;
  border-bottom: 2px solid #ffffff;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 4px;
}
.yaac-easy-btn {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  border: 2px solid #520000;
  background: radial-gradient(circle at 34% 30%, #ff6b6b 0%, #e01414 48%, #980000 100%);
  color: #ffffff;
  font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, Arial, sans-serif;
  font-size: 15px;
  font-weight: 900;
  letter-spacing: 1px;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.75);
  box-shadow:
    0 4px 0 #5f0000,
    0 5px 8px rgba(0, 0, 0, 0.45),
    inset 0 2px 3px rgba(255, 255, 255, 0.45);
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  touch-action: none;
  -webkit-tap-highlight-color: transparent;
  outline: none;
  padding: 0;
  transition: transform 40ms ease, box-shadow 40ms ease;
}
.yaac-easy-btn.active {
  transform: translateY(3px);
  background: radial-gradient(circle at 42% 40%, #ff9370 0%, #ff1e1e 48%, #b30000 100%);
  box-shadow:
    0 1px 0 #5f0000,
    0 0 14px rgba(255, 48, 48, 0.85),
    inset 0 2px 5px rgba(0, 0, 0, 0.35);
}
.yaac-easy-caption {
  font-size: 9px;
  font-weight: 700;
  color: #000000;
  letter-spacing: 0.4px;
  line-height: 1;
}
.yaac-easy-dock.active .yaac-easy-caption {
  color: #a80000;
}
body.yaac-touch-portrait .yaac-easy-dock {
  width: 112px;
}
body.yaac-touch-landscape .yaac-easy-dock {
  width: 96px;
  padding: 4px 6px 5px;
}
body.yaac-touch-landscape .yaac-easy-well {
  width: 72px;
  height: 72px;
}
body.yaac-touch-landscape .yaac-easy-btn {
  font-size: 13px;
}
`;

export function initEasyButtonMod({ engine, ui, audio, doc, win } = {}) {
  const d = doc || (typeof document !== 'undefined' ? document : null);
  const w = win || (typeof window !== 'undefined' ? window : null);
  if (!d || !w || !engine || !ui) return null;

  const styleEl = d.createElement('style');
  styleEl.id = 'yaac-easy-style';
  styleEl.textContent = EASY_CSS;
  d.head.appendChild(styleEl);

  const root = d.createElement('div');
  root.id = 'yaac-easy-root';

  const dock = d.createElement('div');
  dock.id = 'yaac-easy-dock';
  dock.className = 'yaac-easy-dock';

  const header = d.createElement('div');
  header.className = 'yaac-easy-header';
  const title = d.createElement('span');
  title.textContent = 'MOD';
  const led = d.createElement('span');
  led.className = 'yaac-easy-led';
  header.append(title, led);

  const well = d.createElement('div');
  well.className = 'yaac-easy-well';

  const btn = d.createElement('button');
  btn.id = 'yaac-easy-btn';
  btn.type = 'button';
  btn.className = 'yaac-easy-btn';
  btn.textContent = 'EASY';
  btn.setAttribute('aria-label', 'Easy Mode (hold to max upgrades, shield, fire and spin CW; release to restore)');
  btn.setAttribute('aria-pressed', 'false');
  well.appendChild(btn);

  const caption = d.createElement('div');
  caption.className = 'yaac-easy-caption';
  caption.textContent = 'HOLD TO MAX';

  dock.append(header, well, caption);
  root.appendChild(dock);
  d.body.appendChild(root);

  const ctrl = createEasyController({
    engine,
    ui,
    onHoldChange(held) {
      dock.classList.toggle('active', held);
      btn.classList.toggle('active', held);
      btn.setAttribute('aria-pressed', held ? 'true' : 'false');
      caption.textContent = held ? 'MAXED!' : 'HOLD TO MAX';
    },
  });

  // Wrap game lifecycle & modal hooks cleanly so hold state never leaks across resets/dialogs/saves.
  const origStartNewGame = engine.startNewGame.bind(engine);
  const origLoadSavedGame = engine.loadSavedGame.bind(engine);
  const origQuitToTitle = engine.quitToTitle.bind(engine);
  const origExportSaveData = engine.exportSaveData.bind(engine);
  const origSyncMenuStates = ui.syncMenuStates.bind(ui);
  const origOpenModal = ui.openModal.bind(ui);

  engine.startNewGame = function wrappedStartNewGame(...args) {
    ctrl.cancelHold();
    return origStartNewGame(...args);
  };
  engine.loadSavedGame = function wrappedLoadSavedGame(...args) {
    ctrl.cancelHold();
    return origLoadSavedGame(...args);
  };
  engine.quitToTitle = function wrappedQuitToTitle(...args) {
    ctrl.cancelHold();
    return origQuitToTitle(...args);
  };
  engine.exportSaveData = function wrappedExportSaveData(...args) {
    const data = origExportSaveData(...args);
    const snap = ctrl.getSnapshot();
    if (!ctrl.isActive() || !snap) return data;
    return {
      ...data,
      ...snap,
      engCur: Math.min(snap.engMax, snap.engCur),
      wpnCur: Math.min(snap.wpnMax, snap.wpnCur),
      shlCur: Math.min(snap.shlMax, snap.shlCur),
    };
  };
  ui.syncMenuStates = function wrappedSyncMenuStates(...args) {
    ctrl.onEngineState(engine.state);
    return origSyncMenuStates(...args);
  };
  ui.openModal = function wrappedOpenModal(...args) {
    ctrl.releaseAll();
    return origOpenModal(...args);
  };

  let ownedDesktopPad = false;
  let positioning = false;

  const positionDock = () => {
    if (positioning || !ui.windowEl) return;
    positioning = true;
    try {
      const vw = w.innerWidth || 1024;
      const vh = w.innerHeight || 768;
      const isPortraitTouch = d.body.classList.contains('yaac-touch-portrait');
      const isLandscapeTouch = d.body.classList.contains('yaac-touch-landscape');
      const isTouch = isPortraitTouch || isLandscapeTouch;

      if (!isTouch && ui.desktop) {
        const natW = (ui.playfieldW || 500) + 124;
        const needPad = !ui.maximized && vw < natW + 240;
        const desiredPadX = needPad ? '232' : '';
        if (needPad && ui.desktop.dataset.padX !== desiredPadX) {
          ui.desktop.dataset.padX = desiredPadX;
          ownedDesktopPad = true;
          ui.fitToViewport();
        } else if (!needPad && ownedDesktopPad) {
          delete ui.desktop.dataset.padX;
          ownedDesktopPad = false;
          ui.fitToViewport();
        }
      } else if (ownedDesktopPad && ui.desktop) {
        delete ui.desktop.dataset.padX;
        ownedDesktopPad = false;
      }

      const dockRect = dock.getBoundingClientRect();
      const dockW = Math.round(dockRect.width) || 104;
      const dockH = Math.round(dockRect.height) || 120;
      const winRect = ui.windowEl.getBoundingClientRect();

      let left;
      let top;

      if (isPortraitTouch) {
        const barEl = d.querySelector('.yaac-touch-bar');
        const barTop = barEl ? barEl.getBoundingClientRect().top : vh - 190;
        const gapTop = Math.round(winRect.bottom);
        const gap = Math.max(0, barTop - gapTop);
        left = Math.round((vw - dockW) / 2);
        top = Math.round(gapTop + Math.max(6, (gap - dockH) * 0.6));
        top = Math.max(gapTop + 6, Math.min(Math.round(barTop - dockH - 6), top));
      } else if (isLandscapeTouch) {
        const rightPad = d.querySelector('.yaac-touch-pad.right');
        const padRect = rightPad ? rightPad.getBoundingClientRect() : null;
        if (padRect) {
          left = Math.round(padRect.left + (padRect.width - dockW) / 2);
          top = Math.round(padRect.top - dockH - 14);
        } else {
          left = Math.round(winRect.right + 12);
          top = Math.round(winRect.top + 12);
        }
        left = Math.max(Math.round(winRect.right + 6), Math.min(vw - dockW - 6, left));
        top = Math.max(8, Math.min(padRect ? Math.round(padRect.top - dockH - 6) : vh - dockH - 8, top));
      } else {
        // Desktop: anchor cleanly alongside the right HUD (aligned with bottom of Win95 window).
        const spaceRight = vw - winRect.right;
        const spaceBottom = vh - winRect.bottom;
        if (spaceRight >= dockW + 14) {
          left = Math.round(winRect.right + 14);
          top = Math.round(Math.max(8, Math.min(vh - dockH - 8, winRect.bottom - dockH)));
        } else if (spaceBottom >= dockH + 14) {
          left = Math.round(Math.max(8, Math.min(vw - dockW - 8, winRect.right - dockW)));
          top = Math.round(winRect.bottom + 10);
        } else {
          left = Math.round(vw - dockW - 10);
          top = Math.round(vh - dockH - 10);
        }
      }

      dock.style.left = `${Math.max(4, Math.min(vw - dockW - 4, left))}px`;
      dock.style.top = `${Math.max(4, Math.min(vh - dockH - 4, top))}px`;
    } finally {
      positioning = false;
    }
  };

  const hasPointerEvent = typeof w.PointerEvent !== 'undefined';

  const onPointerDown = (e) => {
    e.preventDefault();
    if (audio) audio.unlock();
    if (ctrl.beginHold(e.pointerId ?? 'mouse', 'pointer')) {
      try { btn.setPointerCapture(e.pointerId); } catch { /* synthetic events */ }
    }
  };
  const onPointerRelease = (e) => {
    ctrl.endHold(e.pointerId ?? 'mouse', 'pointer');
  };

  const onTouchStart = (e) => {
    e.preventDefault();
    if (audio) audio.unlock();
    for (const t of e.changedTouches || []) {
      ctrl.beginHold(t.identifier, 'touch');
    }
  };
  const onTouchEnd = (e) => {
    for (const t of e.changedTouches || []) {
      ctrl.endHold(t.identifier, 'touch');
    }
  };

  if (hasPointerEvent) {
    btn.addEventListener('pointerdown', onPointerDown);
    btn.addEventListener('pointerup', onPointerRelease);
    btn.addEventListener('pointercancel', onPointerRelease);
    btn.addEventListener('lostpointercapture', onPointerRelease);
  } else {
    btn.addEventListener('touchstart', onTouchStart, { passive: false });
    btn.addEventListener('touchend', onTouchEnd);
    btn.addEventListener('touchcancel', onTouchEnd);
    btn.addEventListener('mousedown', onPointerDown);
    w.addEventListener('mouseup', onPointerRelease);
  }
  const preventCtx = (e) => e.preventDefault();
  btn.addEventListener('contextmenu', preventCtx);

  const onBlur = () => ctrl.releaseAll();
  const onVis = () => { if (d.hidden) ctrl.releaseAll(); };
  w.addEventListener('blur', onBlur);
  d.addEventListener('visibilitychange', onVis);
  w.addEventListener('resize', positionDock);
  w.addEventListener('orientationchange', positionDock);

  let observer = null;
  if (typeof w.MutationObserver === 'function' && ui.windowEl) {
    observer = new w.MutationObserver(() => positionDock());
    observer.observe(ui.windowEl, { attributes: true, attributeFilter: ['style'] });
    observer.observe(d.body, { attributes: true, attributeFilter: ['class'] });
  }

  positionDock();

  return {
    id: 'easy-button',
    root,
    dock,
    button: btn,
    controller: ctrl,
    positionDock,
    destroy() {
      ctrl.destroy();
      engine.startNewGame = origStartNewGame;
      engine.loadSavedGame = origLoadSavedGame;
      engine.quitToTitle = origQuitToTitle;
      engine.exportSaveData = origExportSaveData;
      ui.syncMenuStates = origSyncMenuStates;
      ui.openModal = origOpenModal;
      if (observer) observer.disconnect();
      w.removeEventListener('blur', onBlur);
      d.removeEventListener('visibilitychange', onVis);
      w.removeEventListener('resize', positionDock);
      w.removeEventListener('orientationchange', positionDock);
      if (!hasPointerEvent) {
        w.removeEventListener('mouseup', onPointerRelease);
      }
      if (ownedDesktopPad && ui.desktop) {
        delete ui.desktop.dataset.padX;
        ui.fitToViewport();
      }
      root.remove();
      styleEl.remove();
    },
  };
}
