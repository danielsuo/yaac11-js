/*
 * Mobile & touch controls mod for YAAC 0.1.1.
 *
 * - Auto-detects touch/mobile environments (pointer: coarse, maxTouchPoints, first touchstart,
 *   or ?touch=1 override; ?touch=0 disables). Desktop mouse browsers see zero extra UI.
 * - Supports tap-to-start on intro and fresh-tap skip on Game Over, unlocking WebAudio reliably
 *   on both touchstart and touchend (iOS Safari & Android Chrome).
 * - Tracks simultaneous multi-touch pointers independently: playfield drag aiming + FIRE + THRUST
 *   + subtle corner ESC button, with safe-area insets and full zoom/scroll/callout suppression.
 */

import { STATE } from '../src/world.js';

export function detectTouchEnvironment({
  search = '',
  maxTouchPoints = 0,
  coarsePointer = false,
  finePointer = true,
  hasTouchEvent = false,
} = {}) {
  const params = new URLSearchParams(search);
  const override = params.get('touch');
  if (override === '0' || override === 'false') {
    return { initial: false, listenForTouch: false };
  }
  if (override === '1' || override === 'true') {
    return { initial: true, listenForTouch: false };
  }
  if (coarsePointer) {
    return { initial: true, listenForTouch: false };
  }
  if (maxTouchPoints > 0 && !finePointer) {
    return { initial: true, listenForTouch: false };
  }
  return { initial: false, listenForTouch: Boolean(hasTouchEvent || maxTouchPoints > 0) };
}

export class TouchInputController {
  constructor({ engine, clientToScreen, onStateChange = null } = {}) {
    this.engine = engine;
    this.clientToScreen = clientToScreen;
    this.onStateChange = onStateChange;

    this.activeTouches = new Map();
    this.aimTouchId = null;
    this.fireTouches = new Set();
    this.thrustTouches = new Set();
    this.escTouches = new Set();

    this.firePulseTicksPending = 0;
    this._firePulseLevelTime = -1;
    this.startPulsePending = false;
    this.lastAim = null;

    this._emittedFire = false;
    this._emittedThrust = false;
  }

  _applyAim(clientX, clientY) {
    if (!this.clientToScreen) return;
    const mapped = this.clientToScreen(clientX, clientY);
    if (!mapped) return;
    this.engine.setMousePosition(mapped.sx, mapped.sy, 0, 0);
    this.lastAim = { clientX, clientY, sx: mapped.sx, sy: mapped.sy };
  }

  _syncButtons() {
    const fireDown =
      this.startPulsePending || this.fireTouches.size > 0 || this.firePulseTicksPending > 0;
    const thrustDown = this.thrustTouches.size > 0;

    if (fireDown !== this._emittedFire) {
      this._emittedFire = fireDown;
      this.engine.setMouseButton(0, fireDown);
    }
    if (thrustDown !== this._emittedThrust) {
      this._emittedThrust = thrustDown;
      this.engine.setMouseButton(2, thrustDown);
    }
    if (this.onStateChange) this.onStateChange(this.getSnapshot());
  }

  handleTouchStart(touches) {
    const world = this.engine.world;
    for (const touch of touches) {
      const id = touch.identifier;
      const clientX = touch.clientX;
      const clientY = touch.clientY;
      const targetRole = touch.targetRole || 'aim';

      if (world.finished === STATE.INTRO) {
        this.activeTouches.set(id, { role: 'start', clientX, clientY });
        this.startPulsePending = true;
      } else if (world.finished === STATE.FINISHING_GAMEOVER) {
        if (targetRole === 'esc' || world.leveldemo >= 0.5) {
          this.activeTouches.set(id, { role: 'gameover', clientX, clientY });
        }
      } else if (targetRole === 'fire') {
        this.fireTouches.add(id);
        this.activeTouches.set(id, { role: 'fire', clientX, clientY });
        this.firePulseTicksPending = 1;
        this._firePulseLevelTime = world.leveltime;
      } else if (targetRole === 'thrust') {
        this.thrustTouches.add(id);
        this.activeTouches.set(id, { role: 'thrust', clientX, clientY });
      } else if (targetRole === 'esc') {
        this.escTouches.add(id);
        this.activeTouches.set(id, { role: 'esc', clientX, clientY });
      } else {
        this.activeTouches.set(id, { role: 'aim', clientX, clientY });
        this.aimTouchId = id;
        this._applyAim(clientX, clientY);
      }
    }
    this._syncButtons();
  }

  handleTouchMove(touches) {
    let changed = false;
    for (const touch of touches) {
      const entry = this.activeTouches.get(touch.identifier);
      if (!entry) continue;
      entry.clientX = touch.clientX;
      entry.clientY = touch.clientY;
      if (entry.role === 'aim') {
        this.aimTouchId = touch.identifier;
        this._applyAim(touch.clientX, touch.clientY);
        changed = true;
      }
    }
    if (changed && this.onStateChange) this.onStateChange(this.getSnapshot());
  }

  handleTouchEnd(touches, { cancelled = false } = {}) {
    let shouldEscape = false;
    for (const touch of touches) {
      const id = touch.identifier;
      const entry = this.activeTouches.get(id);
      if (!entry) continue;
      this.activeTouches.delete(id);

      if (entry.role === 'fire') {
        this.fireTouches.delete(id);
      } else if (entry.role === 'thrust') {
        this.thrustTouches.delete(id);
      } else if (entry.role === 'esc') {
        this.escTouches.delete(id);
        if (!cancelled) shouldEscape = true;
      } else if (entry.role === 'gameover') {
        if (!cancelled && this.engine.world.finished === STATE.FINISHING_GAMEOVER) {
          shouldEscape = true;
        }
      } else if (entry.role === 'aim' && this.aimTouchId === id) {
        this.aimTouchId = null;
        for (const [otherId, other] of this.activeTouches) {
          if (other.role === 'aim') {
            this.aimTouchId = otherId;
            this._applyAim(other.clientX, other.clientY);
            break;
          }
        }
      }
    }

    if (shouldEscape) {
      this.releaseAll();
      this.engine.handleEscape();
      return;
    }
    this._syncButtons();
  }

  beforeFrame() {
    if (this.startPulsePending && this.engine.world.finished !== STATE.INTRO) {
      this.startPulsePending = false;
    }
    this._syncButtons();
  }

  afterFrame() {
    if (this.startPulsePending && this.engine.world.finished !== STATE.INTRO) {
      this.startPulsePending = false;
    }
    if (this.firePulseTicksPending > 0 && this.engine.world.leveltime !== this._firePulseLevelTime) {
      this.firePulseTicksPending = 0;
    }
    this._syncButtons();
  }

  releaseAll() {
    this.activeTouches.clear();
    this.fireTouches.clear();
    this.thrustTouches.clear();
    this.escTouches.clear();
    this.aimTouchId = null;
    this.firePulseTicksPending = 0;
    this.startPulsePending = false;
    this._emittedFire = false;
    this._emittedThrust = false;
    this.engine.releaseAllButtons();
    if (this.onStateChange) this.onStateChange(this.getSnapshot());
  }

  getSnapshot() {
    return {
      aimActive: this.aimTouchId !== null,
      fireActive: this.fireTouches.size > 0 || this._emittedFire,
      thrustActive: this.thrustTouches.size > 0 || this._emittedThrust,
      escActive: this.escTouches.size > 0,
      lastAim: this.lastAim,
      activeCount: this.activeTouches.size,
    };
  }
}

const TOUCH_STYLES = `
  #yaac-touch-overlay {
    position: fixed;
    inset: 0;
    z-index: 20;
    pointer-events: auto;
    touch-action: none;
    user-select: none;
    -webkit-user-select: none;
    -webkit-touch-callout: none;
    -webkit-tap-highlight-color: transparent;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  #yaac-touch-overlay[hidden] {
    display: none;
  }
  .yaac-touch-btn {
    position: fixed;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 2px;
    border-radius: 999px;
    border: 2px solid rgba(92, 148, 255, 0.55);
    background: rgba(8, 16, 44, 0.44);
    color: rgba(214, 228, 255, 0.92);
    text-shadow: 0 0 8px rgba(64, 128, 255, 0.55);
    box-shadow: 0 0 16px rgba(32, 80, 255, 0.18), inset 0 0 12px rgba(64, 128, 255, 0.12);
    backdrop-filter: blur(2px);
    -webkit-backdrop-filter: blur(2px);
    touch-action: none;
    user-select: none;
    -webkit-user-select: none;
    -webkit-touch-callout: none;
    transition: transform 60ms ease, background 60ms ease, border-color 60ms ease, opacity 120ms ease;
  }
  .yaac-touch-pad {
    width: 82px;
    height: 82px;
    bottom: max(22px, calc(env(safe-area-inset-bottom) + 14px));
  }
  .yaac-touch-pad .yaac-touch-glyph {
    font-size: 18px;
    line-height: 1;
  }
  .yaac-touch-pad .yaac-touch-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
  }
  #yaac-touch-thrust {
    left: max(20px, calc(env(safe-area-inset-left) + 14px));
    border-color: rgba(88, 172, 255, 0.62);
    color: rgba(190, 228, 255, 0.94);
  }
  #yaac-touch-thrust[data-active="true"] {
    transform: scale(0.94);
    background: rgba(36, 108, 224, 0.56);
    border-color: rgba(140, 210, 255, 0.95);
    box-shadow: 0 0 22px rgba(64, 160, 255, 0.55);
  }
  #yaac-touch-fire {
    right: max(20px, calc(env(safe-area-inset-right) + 14px));
    border-color: rgba(255, 86, 86, 0.68);
    color: rgba(255, 206, 206, 0.95);
    box-shadow: 0 0 16px rgba(255, 64, 64, 0.18), inset 0 0 12px rgba(255, 64, 64, 0.12);
  }
  #yaac-touch-fire[data-active="true"] {
    transform: scale(0.94);
    background: rgba(212, 42, 42, 0.58);
    border-color: rgba(255, 148, 148, 0.96);
    box-shadow: 0 0 22px rgba(255, 72, 72, 0.6);
  }
  #yaac-touch-esc {
    top: max(12px, calc(env(safe-area-inset-top) + 8px));
    left: max(28px, calc(env(safe-area-inset-left) + 20px));
    min-width: 60px;
    min-height: 44px;
    padding: 0 14px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    border-color: rgba(120, 165, 255, 0.45);
  }
  #yaac-touch-esc[data-active="true"] {
    transform: scale(0.95);
    background: rgba(44, 78, 178, 0.58);
    border-color: rgba(180, 210, 255, 0.9);
  }
  #yaac-touch-hint {
    position: fixed;
    left: 50%;
    bottom: max(122px, calc(env(safe-area-inset-bottom) + 114px));
    transform: translateX(-50%);
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid rgba(96, 148, 255, 0.4);
    background: rgba(6, 12, 32, 0.64);
    color: rgba(176, 206, 255, 0.92);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    white-space: nowrap;
    pointer-events: none;
  }
  #yaac-touch-hint[hidden],
  #yaac-touch-esc[hidden],
  #yaac-touch-reticle[hidden] {
    display: none;
  }
  #yaac-touch-overlay[data-phase="intro"] .yaac-touch-pad {
    opacity: 0.52;
  }
  #yaac-touch-reticle {
    position: fixed;
    width: 28px;
    height: 28px;
    margin-left: -14px;
    margin-top: -14px;
    border: 1.5px solid rgba(110, 185, 255, 0.85);
    border-radius: 50%;
    box-shadow: 0 0 8px rgba(64, 148, 255, 0.45);
    pointer-events: none;
  }
  #yaac-touch-reticle::before,
  #yaac-touch-reticle::after {
    content: "";
    position: absolute;
    background: rgba(215, 236, 255, 0.9);
  }
  #yaac-touch-reticle::before {
    left: 50%;
    top: 4px;
    bottom: 4px;
    width: 1.5px;
    transform: translateX(-50%);
  }
  #yaac-touch-reticle::after {
    top: 50%;
    left: 4px;
    right: 4px;
    height: 1.5px;
    transform: translateY(-50%);
  }
  @media (orientation: landscape) and (max-height: 460px) {
    .yaac-touch-pad {
      width: 68px;
      height: 68px;
      bottom: max(16px, calc(env(safe-area-inset-bottom) + 10px));
    }
    #yaac-touch-thrust {
      left: max(16px, calc(env(safe-area-inset-left) + 10px));
    }
    #yaac-touch-fire {
      right: max(16px, calc(env(safe-area-inset-right) + 10px));
    }
    #yaac-touch-hint {
      bottom: max(32px, calc(env(safe-area-inset-bottom) + 26px));
      padding: 4px 10px;
      font-size: 9.5px;
    }
  }
`;

function resolveTargetRole(target, elements) {
  if (!target) return 'aim';
  if (elements.fire && (target === elements.fire || elements.fire.contains(target))) return 'fire';
  if (elements.thrust && (target === elements.thrust || elements.thrust.contains(target))) {
    return 'thrust';
  }
  if (elements.esc && (target === elements.esc || elements.esc.contains(target))) return 'esc';
  return 'aim';
}

export function initTouchControlsMod({ engine, canvas, sounds, search, clientToScreen }) {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return null;
  }

  const coarsePointer =
    typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
  const finePointer =
    typeof window.matchMedia === 'function' && window.matchMedia('(pointer: fine)').matches;
  const maxTouchPoints =
    typeof navigator !== 'undefined' && Number.isFinite(navigator.maxTouchPoints)
      ? navigator.maxTouchPoints
      : 0;
  const hasTouchEvent = 'ontouchstart' in window;

  const detection = detectTouchEnvironment({
    search,
    maxTouchPoints,
    coarsePointer,
    finePointer,
    hasTouchEvent,
  });

  if (!detection.initial && !detection.listenForTouch) {
    return null;
  }

  let enabled = false;
  let overlay = null;
  let styleEl = null;
  let fireBtn = null;
  let thrustBtn = null;
  let escBtn = null;
  let hintEl = null;
  let reticleEl = null;

  const controller = new TouchInputController({
    engine,
    clientToScreen,
    onStateChange: (snap) => syncUi(snap),
  });

  function syncUi(snap = controller.getSnapshot()) {
    if (!overlay) return;
    const finished = engine.world.finished;
    const phase =
      finished === STATE.INTRO
        ? 'intro'
        : finished === STATE.FINISHING_GAMEOVER
          ? 'gameover'
          : 'playing';

    overlay.dataset.phase = phase;
    if (fireBtn) fireBtn.dataset.active = snap.fireActive ? 'true' : 'false';
    if (thrustBtn) thrustBtn.dataset.active = snap.thrustActive ? 'true' : 'false';
    if (escBtn) {
      escBtn.hidden = engine.world.level === 0;
      escBtn.dataset.active = snap.escActive ? 'true' : 'false';
    }
    if (hintEl) {
      hintEl.hidden = phase !== 'intro';
    }
    if (reticleEl) {
      const showReticle = phase === 'playing' && snap.aimActive && snap.lastAim;
      reticleEl.hidden = !showReticle;
      if (showReticle) {
        reticleEl.style.left = `${snap.lastAim.clientX}px`;
        reticleEl.style.top = `${snap.lastAim.clientY}px`;
      }
    }
  }

  function mapTouchList(touchList, useTargetRole) {
    const out = [];
    for (let i = 0; i < touchList.length; i++) {
      const t = touchList[i];
      out.push({
        identifier: t.identifier,
        clientX: t.clientX,
        clientY: t.clientY,
        targetRole: useTargetRole
          ? resolveTargetRole(t.target, { fire: fireBtn, thrust: thrustBtn, esc: escBtn })
          : 'aim',
      });
    }
    return out;
  }

  function activateOverlay() {
    if (enabled) return;
    enabled = true;

    styleEl = document.createElement('style');
    styleEl.id = 'yaac-touch-styles';
    styleEl.textContent = TOUCH_STYLES;
    document.head.appendChild(styleEl);

    overlay = document.createElement('div');
    overlay.id = 'yaac-touch-overlay';
    overlay.setAttribute('aria-label', 'Touch controls');

    escBtn = document.createElement('button');
    escBtn.id = 'yaac-touch-esc';
    escBtn.type = 'button';
    escBtn.className = 'yaac-touch-btn';
    escBtn.textContent = 'ESC';
    escBtn.setAttribute('aria-label', 'Return to title screen');

    thrustBtn = document.createElement('button');
    thrustBtn.id = 'yaac-touch-thrust';
    thrustBtn.type = 'button';
    thrustBtn.className = 'yaac-touch-btn yaac-touch-pad';
    thrustBtn.setAttribute('aria-label', 'Thrust');
    thrustBtn.innerHTML =
      '<span class="yaac-touch-glyph">&#9650;</span><span class="yaac-touch-label">THRUST</span>';

    fireBtn = document.createElement('button');
    fireBtn.id = 'yaac-touch-fire';
    fireBtn.type = 'button';
    fireBtn.className = 'yaac-touch-btn yaac-touch-pad';
    fireBtn.setAttribute('aria-label', 'Fire weapon');
    fireBtn.innerHTML =
      '<span class="yaac-touch-glyph">&#9679;</span><span class="yaac-touch-label">FIRE</span>';

    hintEl = document.createElement('div');
    hintEl.id = 'yaac-touch-hint';
    hintEl.textContent = 'TAP SCREEN TO START · DRAG TO AIM';

    reticleEl = document.createElement('div');
    reticleEl.id = 'yaac-touch-reticle';
    reticleEl.hidden = true;

    overlay.append(escBtn, thrustBtn, fireBtn, hintEl, reticleEl);
    document.body.appendChild(overlay);

    // Hide desktop cursor over canvas once touch controls are active.
    if (canvas) canvas.style.cursor = 'none';
    document.body.style.cursor = 'none';

    const onTouchStart = (e) => {
      e.preventDefault();
      if (sounds) sounds.unlock();
      controller.handleTouchStart(mapTouchList(e.changedTouches, true));
    };

    const onTouchMove = (e) => {
      e.preventDefault();
      controller.handleTouchMove(mapTouchList(e.changedTouches, false));
    };

    const onTouchEnd = (e) => {
      e.preventDefault();
      if (sounds) sounds.unlock();
      controller.handleTouchEnd(mapTouchList(e.changedTouches, false), { cancelled: false });
    };

    const onTouchCancel = (e) => {
      e.preventDefault();
      controller.handleTouchEnd(mapTouchList(e.changedTouches, false), { cancelled: true });
    };

    overlay.addEventListener('touchstart', onTouchStart, { passive: false });
    overlay.addEventListener('touchmove', onTouchMove, { passive: false });
    overlay.addEventListener('touchend', onTouchEnd, { passive: false });
    overlay.addEventListener('touchcancel', onTouchCancel, { passive: false });

    // Prevent long-press context menus on overlay buttons.
    overlay.addEventListener('contextmenu', (e) => e.preventDefault());

    window.addEventListener('blur', () => controller.releaseAll());
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) controller.releaseAll();
    });

    syncUi();
  }

  if (detection.initial) {
    activateOverlay();
  } else if (detection.listenForTouch) {
    const onFirstTouch = (e) => {
      e.preventDefault();
      window.removeEventListener('touchstart', onFirstTouch, true);
      activateOverlay();
      if (sounds) sounds.unlock();
      const mapped = [];
      for (let i = 0; i < e.changedTouches.length; i++) {
        const t = e.changedTouches[i];
        const hit =
          typeof document.elementFromPoint === 'function'
            ? document.elementFromPoint(t.clientX, t.clientY)
            : t.target;
        mapped.push({
          identifier: t.identifier,
          clientX: t.clientX,
          clientY: t.clientY,
          targetRole: resolveTargetRole(hit, { fire: fireBtn, thrust: thrustBtn, esc: escBtn }),
        });
      }
      controller.handleTouchStart(mapped);
    };
    window.addEventListener('touchstart', onFirstTouch, { passive: false, capture: true });
  }

  return {
    name: 'touch-controls',
    isActive: () => enabled,
    controller,
    beforeFrame() {
      if (!enabled) return;
      controller.beforeFrame();
    },
    afterFrame() {
      if (!enabled) return;
      controller.afterFrame();
      syncUi();
    },
  };
}
