/*
 * Shared Viewport-Aware Window Manager for Y.A.A.C. v1.1 mods.
 *
 * - Keeps src/ 100% untouched (cleanly bypassed under ?nomods / ?mods=0).
 * - Solves composite desktop layouts so #game-window, SCORE+, and MOD/EASY
 *   never overlap across wide, compact, half-screen/portrait, or short viewports.
 * - Provides unified Pointer Events (mouse + touch) titlebar dragging,
 *   corner/edge Win95 resizing, bring-to-front z-index stacking (< modal layer),
 *   viewport clamping, and double-click titlebar re-docking.
 */

export const WM_MIN_Z = 41;
export const WM_MAX_Z = 88; // Strictly below .win95-modal-backdrop (z-index: 100).

const WM_CSS = `
.yaac-win-movable-hdr {
  cursor: move;
  touch-action: none;
}
.yaac-win-grip {
  position: absolute;
  right: 1px;
  bottom: 1px;
  width: 13px;
  height: 13px;
  cursor: nwse-resize;
  touch-action: none;
  z-index: 4;
  background:
    linear-gradient(135deg,
      transparent 0 42%,
      #ffffff 42% 48%,
      #808080 48% 56%,
      transparent 56% 64%,
      #ffffff 64% 70%,
      #808080 70% 78%,
      transparent 78% 86%,
      #ffffff 86% 92%,
      #808080 92% 100%);
}
.yaac-win-grip::before {
  content: "";
  position: absolute;
  inset: -6px -2px -2px -6px;
}
.yaac-win-edge-r {
  position: absolute;
  top: 20px;
  right: -2px;
  bottom: 14px;
  width: 7px;
  cursor: ew-resize;
  touch-action: none;
  z-index: 3;
}
.yaac-win-edge-b {
  position: absolute;
  left: 4px;
  right: 14px;
  bottom: -2px;
  height: 7px;
  cursor: ns-resize;
  touch-action: none;
  z-index: 3;
}
#game-window #title-bar {
  cursor: move;
  touch-action: none;
}
#game-window #resize-handle {
  width: 14px;
  height: 14px;
  touch-action: none;
}
`;

export function clampWindowRect(left, top, width, height, vw, vh, margin = 4) {
  const safeW = Math.max(40, Math.round(width));
  const safeH = Math.max(24, Math.round(height));
  const maxLeft = Math.max(margin, Math.round(vw - safeW - margin));
  const maxTop = Math.max(margin, Math.round(vh - safeH - margin));
  return {
    left: Math.max(margin, Math.min(maxLeft, Math.round(left))),
    top: Math.max(margin, Math.min(maxTop, Math.round(top))),
  };
}

export function rectsOverlap(a, b, pad = 0) {
  if (!a || !b) return false;
  const aRight = a.left + a.width + pad;
  const aBottom = a.top + a.height + pad;
  const bRight = b.left + b.width + pad;
  const bBottom = b.top + b.height + pad;
  return !(aRight <= b.left || a.left >= bRight || aBottom <= b.top || a.top >= bBottom);
}

/**
 * Deterministic desktop layout planner for #game-window, SCORE+, and MOD/EASY.
 * Chooses:
 *  - 'wide' (side-by-side: [SCORE+ Portrait] [#game-window] [MOD/EASY]) when 1:1 fits,
 *  - 'stacked' (2 rows: [#game-window] above [SCORE+ Landscape] [MOD/EASY]) on narrow/portrait viewports,
 *  - or scaled side-by-side when viewport is wide-and-very-short.
 */
export function computeDesktopLayout({
  vw = 1280,
  vh = 800,
  gameNatW = 624,
  gameNatH = 478,
  hasScore = true,
  hasEasy = true,
  scoreCollapsed = false,
  scorePortraitW = 212,
  scorePortraitH = 486,
  scoreCollapsedW = 104,
  scoreCollapsedH = 72,
  scoreLandscapeH = 242,
  easyW = 104,
  easyH = 126,
  gap = 12,
  margin = 8,
} = {}) {
  const safeVw = Math.max(320, Math.round(vw));
  const safeVh = Math.max(240, Math.round(vh));
  const sPortW = hasScore ? (scoreCollapsed ? scoreCollapsedW : scorePortraitW) : 0;
  const sPortH = hasScore ? Math.min(scoreCollapsed ? scoreCollapsedH : scorePortraitH, safeVh - 2 * margin) : 0;
  const eW = hasEasy ? easyW : 0;
  const eH = hasEasy ? easyH : 0;

  const leftWingW = hasScore ? sPortW + gap : 0;
  const rightWingW = hasEasy ? eW + gap : 0;
  const sideWingsW = leftWingW + rightWingW;
  const sideTotalW = sideWingsW + gameNatW;
  const sideMaxH = Math.max(gameNatH, sPortH, eH);

  // 1) Wide desktop at 1:1 scale (e.g. 1440x900, 1280x800, 1024x768).
  if (sideTotalW + 2 * margin <= safeVw && sideMaxH + 2 * margin <= safeVh) {
    const startX = Math.round((safeVw - sideTotalW) / 2);
    const gameLeft = startX + leftWingW;
    const gameTop = Math.round(Math.max(margin, (safeVh - gameNatH) / 2));
    const scoreLeft = startX;
    const scoreTop = Math.round(Math.max(margin, Math.min(safeVh - sPortH - margin, gameTop)));
    const easyLeft = gameLeft + gameNatW + gap;
    const easyTop = Math.round(
      Math.max(margin, Math.min(safeVh - eH - margin, gameTop + gameNatH - eH)),
    );
    return {
      mode: 'wide',
      scoreOrientation: 'portrait',
      game: { left: gameLeft, top: gameTop, scale: 1, width: gameNatW, height: gameNatH },
      score: hasScore
        ? { left: scoreLeft, top: scoreTop, width: sPortW, height: sPortH, orientation: 'portrait' }
        : null,
      easy: hasEasy ? { left: easyLeft, top: easyTop, width: eW, height: eH } : null,
    };
  }

  // Compute side-by-side scaled candidate vs stacked-landscape candidate.
  const availSideGameW = Math.max(180, safeVw - 2 * margin - sideWingsW);
  const availSideGameH = Math.max(140, safeVh - 2 * margin);
  const sideScale = Math.min(1, availSideGameW / gameNatW, availSideGameH / gameNatH);

  // Stacked bottom row width & SCORE+ landscape dimensions.
  const maxRowW = Math.max(240, safeVw - 2 * margin);
  let sLandW = 0;
  let sLandH = 0;
  if (hasScore) {
    if (scoreCollapsed) {
      sLandW = scoreCollapsedW;
      sLandH = scoreCollapsedH;
    } else {
      const targetCompositeW = Math.min(maxRowW, Math.max(gameNatW, 540));
      sLandW = Math.max(300, hasEasy ? targetCompositeW - eW - gap : targetCompositeW);
      if (hasEasy && sLandW + gap + eW > maxRowW) {
        sLandW = Math.max(240, maxRowW - eW - gap);
      } else {
        sLandW = Math.min(maxRowW, sLandW);
      }
      sLandH = Math.min(scoreLandscapeH, safeVh - 2 * margin);
    }
  }

  const bottomRowW = (hasScore ? sLandW : 0) + (hasScore && hasEasy ? gap : 0) + eW;
  const bottomRowH = Math.max(sLandH, eH);
  const stackAvailGameW = Math.max(180, safeVw - 2 * margin);
  const stackAvailGameH = Math.max(140, safeVh - 2 * margin - (bottomRowH > 0 ? bottomRowH + gap : 0));
  const stackScale = Math.min(1, stackAvailGameW / gameNatW, stackAvailGameH / gameNatH);

  // Prefer stacked landscape whenever viewport is narrower than 1:1 side-by-side AND
  // stacked gives equal-or-better playfield scale (or fits >= 0.85x) without shrinking unnecessarily.
  const preferStacked = stackScale >= sideScale || (stackScale >= 0.999 && safeVw < sideTotalW + 2 * margin);

  if (preferStacked) {
    const gW = Math.round(gameNatW * stackScale);
    const gH = Math.round(gameNatH * stackScale);
    const totalH = gH + (bottomRowH > 0 ? gap + bottomRowH : 0);
    const startY = Math.round(Math.max(margin, (safeVh - totalH) / 2));
    const gameLeft = Math.round((safeVw - gW) / 2);
    const gameTop = startY;
    const rowTop = gameTop + gH + gap;
    const rowStartX = Math.round(Math.max(margin, (safeVw - bottomRowW) / 2));
    const scoreLeft = rowStartX;
    const scoreTop = Math.round(Math.max(margin, Math.min(safeVh - sLandH - margin, rowTop)));
    const easyLeft = hasScore ? rowStartX + sLandW + gap : rowStartX;
    const easyTop = Math.round(Math.max(margin, Math.min(safeVh - eH - margin, rowTop)));

    return {
      mode: 'stacked',
      scoreOrientation: scoreCollapsed ? 'portrait' : 'landscape',
      game: { left: gameLeft, top: gameTop, scale: stackScale, width: gW, height: gH },
      score: hasScore
        ? {
            left: scoreLeft,
            top: scoreTop,
            width: sLandW,
            height: sLandH,
            orientation: scoreCollapsed ? 'portrait' : 'landscape',
          }
        : null,
      easy: hasEasy ? { left: easyLeft, top: easyTop, width: eW, height: eH } : null,
    };
  }

  // Scaled side-by-side fallback (e.g. wide-and-very-short window like 920x500).
  const gW = Math.round(gameNatW * sideScale);
  const gH = Math.round(gameNatH * sideScale);
  const scaledTotalW = sideWingsW + gW;
  const startX = Math.round(Math.max(margin, (safeVw - scaledTotalW) / 2));
  const gameLeft = startX + leftWingW;
  const gameTop = Math.round(Math.max(margin, (safeVh - gH) / 2));
  const scoreLeft = startX;
  const scoreTop = Math.round(Math.max(margin, Math.min(safeVh - sPortH - margin, gameTop)));
  const easyLeft = gameLeft + gW + gap;
  const easyTop = Math.round(Math.max(margin, Math.min(safeVh - eH - margin, gameTop + gH - eH)));

  return {
    mode: 'wide-scaled',
    scoreOrientation: 'portrait',
    game: { left: gameLeft, top: gameTop, scale: sideScale, width: gW, height: gH },
    score: hasScore
      ? { left: scoreLeft, top: scoreTop, width: sPortW, height: sPortH, orientation: 'portrait' }
      : null,
    easy: hasEasy ? { left: easyLeft, top: easyTop, width: eW, height: eH } : null,
  };
}

const managerByUi = new WeakMap();

export function acquireWindowManager({ ui, doc, win } = {}) {
  if (!ui || !doc || !win) return null;
  const existing = managerByUi.get(ui);
  if (existing) {
    existing.refCount++;
    return existing.api;
  }

  const d = doc;
  const w = win;
  const styleEl = d.createElement('style');
  styleEl.id = 'yaac-wm-style';
  styleEl.textContent = WM_CSS;
  if (d.head && typeof d.head.appendChild === 'function') {
    d.head.appendChild(styleEl);
  }

  const windows = new Map();
  const cleanups = [];
  let topZ = WM_MIN_Z;
  let applyingLayout = false;
  let refCount = 1;

  const isTouchMode = () =>
    Boolean(d.body?.classList?.contains('yaac-touch-portrait') ||
      d.body?.classList?.contains('yaac-touch-landscape'));

  const setEntryZ = (entry, z) => {
    entry.z = z;
    if (entry.zEl?.style) entry.zEl.style.zIndex = String(z);
    if (entry.el?.style) entry.el.style.zIndex = String(z);
  };

  const normalizeZ = () => {
    const entries = [...windows.entries()].sort((a, b) => (a[1].z || WM_MIN_Z) - (b[1].z || WM_MIN_Z));
    let z = WM_MIN_Z;
    for (const [, entry] of entries) {
      setEntryZ(entry, z);
      z++;
    }
    topZ = z - 1;
  };

  const bringToFront = (id) => {
    const entry = windows.get(id);
    if (!entry || !entry.el?.style) return;
    if (topZ >= WM_MAX_Z) normalizeZ();
    topZ++;
    setEntryZ(entry, topZ);
  };

  const applyGameDesktopPlan = (planGame) => {
    const winEl = ui.windowEl;
    if (!winEl?.style) return;
    const entry = windows.get('game');
    if (entry?.userMoved) {
      const rect = winEl.getBoundingClientRect();
      const vw = w.innerWidth || 1024;
      const vh = w.innerHeight || 768;
      const clamped = clampWindowRect(entry.left, entry.top, rect.width || planGame.width, rect.height || planGame.height, vw, vh, 4);
      entry.left = clamped.left;
      entry.top = clamped.top;
      winEl.style.position = 'fixed';
      winEl.style.left = `${clamped.left}px`;
      winEl.style.top = `${clamped.top}px`;
      winEl.style.margin = '0';
      winEl.style.transformOrigin = 'top left';
      winEl.style.transform = planGame.scale < 0.999 ? `scale(${planGame.scale.toFixed(4)})` : '';
      return;
    }
    winEl.style.position = 'fixed';
    winEl.style.left = `${planGame.left}px`;
    winEl.style.top = `${planGame.top}px`;
    winEl.style.margin = '0';
    winEl.style.transformOrigin = 'top left';
    winEl.style.transform = planGame.scale < 0.999 ? `scale(${planGame.scale.toFixed(4)})` : '';
  };

  const getScorePortraitMetrics = () => {
    const scoreEntry = windows.get('score');
    const collapsed = Boolean(scoreEntry?.isCollapsed?.());
    if (collapsed) return { width: 104, height: 72 };
    if (scoreEntry?.userResized && scoreEntry.userW && scoreEntry.userW < 300) {
      return { width: scoreEntry.userW, height: scoreEntry.userH || 486 };
    }
    return { width: 212, height: 486 };
  };

  const relayout = () => {
    if (applyingLayout || !ui.windowEl) return;
    applyingLayout = true;
    try {
      const vw = w.innerWidth || 1024;
      const vh = w.innerHeight || 768;
      const touch = isTouchMode();
      const scoreEntry = windows.get('score');
      const easyEntry = windows.get('easy');
      const gameEntry = windows.get('game');
      const scoreCollapsed = Boolean(scoreEntry?.isCollapsed?.());

      if (!touch) {
        if (ui.desktop?.dataset) {
          delete ui.desktop.dataset.padX;
          delete ui.desktop.dataset.padY;
          delete ui.desktop.dataset.dockTop;
        }
        const natW = (ui.playfieldW || 500) + 124;
        const natH = (ui.playfieldH || 400) + 78;
        const portM = getScorePortraitMetrics();
        const easyRect = easyEntry?.el?.getBoundingClientRect?.();
        const easyW = easyEntry?.userResized && easyEntry.userW ? easyEntry.userW : (Math.round(easyRect?.width) || 104);
        const easyH = easyEntry?.userResized && easyEntry.userH ? easyEntry.userH : (Math.round(easyRect?.height) || 129);
        const sLandH = scoreEntry?.userResized && scoreEntry.userW >= 300 && scoreEntry.userH
          ? scoreEntry.userH
          : 242;

        let plan = computeDesktopLayout({
          vw,
          vh,
          gameNatW: natW,
          gameNatH: natH,
          hasScore: Boolean(scoreEntry),
          hasEasy: Boolean(easyEntry),
          scoreCollapsed,
          scorePortraitW: portM.width,
          scorePortraitH: portM.height,
          scoreLandscapeH: sLandH,
          easyW,
          easyH,
        });

        if (scoreEntry) {
          scoreEntry.onLayout?.(plan, { vw, vh, touch: false });
          if (!scoreCollapsed && !scoreEntry.userResized && !ui.maximized) {
            const measured = scoreEntry.el?.getBoundingClientRect?.();
            const mW = Math.round(measured?.width) || 0;
            const mH = Math.round(measured?.height) || 0;
            if (plan.scoreOrientation === 'landscape' && mH > 0 && Math.abs(mH - sLandH) > 2) {
              plan = computeDesktopLayout({
                vw,
                vh,
                gameNatW: natW,
                gameNatH: natH,
                hasScore: true,
                hasEasy: Boolean(easyEntry),
                scoreCollapsed: false,
                scorePortraitW: portM.width,
                scorePortraitH: portM.height,
                scoreLandscapeH: mH,
                easyW,
                easyH,
              });
              scoreEntry.onLayout?.(plan, { vw, vh, touch: false });
            } else if (plan.scoreOrientation === 'portrait' && mH > 0 && Math.abs(mH - portM.height) > 2) {
              plan = computeDesktopLayout({
                vw,
                vh,
                gameNatW: natW,
                gameNatH: natH,
                hasScore: true,
                hasEasy: Boolean(easyEntry),
                scoreCollapsed: false,
                scorePortraitW: mW || portM.width,
                scorePortraitH: mH,
                scoreLandscapeH: sLandH,
                easyW,
                easyH,
              });
              scoreEntry.onLayout?.(plan, { vw, vh, touch: false });
            }
          }
        }

        if (!ui.maximized) {
          applyGameDesktopPlan(plan.game);
        } else if (gameEntry?.userMoved && ui.windowEl?.style) {
          const rect = ui.windowEl.getBoundingClientRect();
          const clamped = clampWindowRect(gameEntry.left, gameEntry.top, rect.width || natW, rect.height || natH, vw, vh, 4);
          gameEntry.left = clamped.left;
          gameEntry.top = clamped.top;
          ui.windowEl.style.position = 'fixed';
          ui.windowEl.style.left = `${clamped.left}px`;
          ui.windowEl.style.top = `${clamped.top}px`;
          ui.windowEl.style.margin = '0';
        }

        if (easyEntry) {
          easyEntry.onLayout?.(plan, { vw, vh, touch: false });
        }
      } else {
        // Touch mode: touch-controls owns padX/padY/dockTop on desktop; respect userMovedGame if dragged.
        if (gameEntry?.userMoved && ui.windowEl?.style) {
          const rect = ui.windowEl.getBoundingClientRect();
          const clamped = clampWindowRect(gameEntry.left, gameEntry.top, rect.width || 300, rect.height || 240, vw, vh, 4);
          gameEntry.left = clamped.left;
          gameEntry.top = clamped.top;
          ui.windowEl.style.position = 'fixed';
          ui.windowEl.style.left = `${clamped.left}px`;
          ui.windowEl.style.top = `${clamped.top}px`;
          ui.windowEl.style.margin = '0';
        } else if (d.body?.classList?.contains('yaac-touch-portrait') && !ui.maximized && ui.windowEl?.style) {
          const topPad = Math.max(12, Math.min(20, Math.round(vh * 0.022)));
          ui.windowEl.style.top = `${topPad}px`;
        }
        if (easyEntry) easyEntry.onLayout?.(null, { vw, vh, touch: true });
        if (scoreEntry) scoreEntry.onLayout?.(null, { vw, vh, touch: true });
      }
    } finally {
      applyingLayout = false;
    }
  };

  // Wrap ui.fitToViewport cleanly so Stock size changes (Half/Normal/Maximize/#resize-handle)
  // immediately re-run the desktop composite solver & clamping without editing src/.
  const origFitToViewport = typeof ui.fitToViewport === 'function' ? ui.fitToViewport.bind(ui) : null;
  if (origFitToViewport) {
    ui.fitToViewport = function wrappedFitToViewport(...args) {
      const res = origFitToViewport(...args);
      if (!applyingLayout) {
        relayout();
      }
      return res;
    };
  }

  // Register #game-window dragging via #title-bar (excluding caption buttons).
  const gameTitleBar = typeof d.getElementById === 'function' ? d.getElementById('title-bar') : null;
  const setupWindowInteractions = ({
    id,
    el,
    handleEl,
    ignoreSelector = 'button, input, select, textarea, .win95-caption-btn, .yaac-score-toggle',
    onMove,
    onTap,
    onDoubleClick,
  }) => {
    if (!el || !handleEl || typeof handleEl.addEventListener !== 'function') return () => {};
    if (handleEl.classList?.toggle) handleEl.classList.toggle('yaac-win-movable-hdr', true);

    let dragging = false;
    let moved = false;
    let justDragged = false;
    let pointerId = null;
    let startX = 0;
    let startY = 0;
    let startLeft = 0;
    let startTop = 0;
    let elW = 0;
    let elH = 0;

    const onPointerDown = (e) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (ignoreSelector && e.target?.closest?.(ignoreSelector)) return;
      if (typeof e.preventDefault === 'function') e.preventDefault();
      bringToFront(id);
      const rect = el.getBoundingClientRect();
      startX = Number(e.clientX) || 0;
      startY = Number(e.clientY) || 0;
      startLeft = Math.round(rect.left);
      startTop = Math.round(rect.top);
      elW = Math.round(rect.width) || 120;
      elH = Math.round(rect.height) || 80;
      dragging = true;
      moved = false;
      justDragged = false;
      pointerId = e.pointerId;
      if (typeof handleEl.setPointerCapture === 'function' && pointerId !== undefined) {
        try { handleEl.setPointerCapture(pointerId); } catch { /* synthetic tests */ }
      }
    };

    const onPointerMove = (e) => {
      if (!dragging) return;
      if (pointerId !== undefined && e.pointerId !== undefined && e.pointerId !== pointerId) return;
      const cx = Number(e.clientX) || 0;
      const cy = Number(e.clientY) || 0;
      const dx = cx - startX;
      const dy = cy - startY;
      if (!moved && Math.hypot(dx, dy) <= 4) return;
      moved = true;
      justDragged = true;
      const vw = w.innerWidth || 1024;
      const vh = w.innerHeight || 768;
      const rect = el.getBoundingClientRect();
      elW = Math.round(rect.width) || elW;
      elH = Math.round(rect.height) || elH;
      const clamped = clampWindowRect(startLeft + dx, startTop + dy, elW, elH, vw, vh, 4);
      const entry = windows.get(id);
      if (entry) {
        entry.userMoved = true;
        entry.left = clamped.left;
        entry.top = clamped.top;
      }
      if (el.style) {
        el.style.position = 'fixed';
        el.style.left = `${clamped.left}px`;
        el.style.top = `${clamped.top}px`;
        el.style.margin = '0';
      }
      onMove?.(clamped);
    };

    const endDrag = (e) => {
      if (!dragging) return;
      if (pointerId !== undefined && e?.pointerId !== undefined && e.pointerId !== pointerId) return;
      const wasMoved = moved;
      const capturedId = pointerId;
      dragging = false;
      pointerId = null;
      if (typeof handleEl.releasePointerCapture === 'function' && capturedId !== undefined) {
        try { handleEl.releasePointerCapture(capturedId); } catch { /* synthetic */ }
      }
      if (!wasMoved && e?.type === 'pointerup') {
        onTap?.(e);
      }
      if (wasMoved) {
        setTimeout(() => { justDragged = false; }, 0);
      }
      if (d.activeElement && typeof d.activeElement.blur === 'function' && d.activeElement !== d.body) {
        if (!d.activeElement.classList?.contains('yaac-score-input')) {
          d.activeElement.blur();
        }
      }
    };

    const onDblClick = (e) => {
      if (ignoreSelector && e.target?.closest?.(ignoreSelector)) return;
      if (typeof e.preventDefault === 'function') e.preventDefault();
      const entry = windows.get(id);
      if (entry) {
        entry.userMoved = false;
        entry.userResized = false;
        entry.userW = 0;
        entry.userH = 0;
      }
      onDoubleClick?.();
      relayout();
    };

    handleEl.addEventListener('pointerdown', onPointerDown);
    handleEl.addEventListener('pointermove', onPointerMove);
    handleEl.addEventListener('pointerup', endDrag);
    handleEl.addEventListener('pointercancel', endDrag);
    handleEl.addEventListener('dblclick', onDblClick);

    const isJustDragged = () => justDragged;
    const unregister = () => {
      handleEl.removeEventListener('pointerdown', onPointerDown);
      handleEl.removeEventListener('pointermove', onPointerMove);
      handleEl.removeEventListener('pointerup', endDrag);
      handleEl.removeEventListener('pointercancel', endDrag);
      handleEl.removeEventListener('dblclick', onDblClick);
      if (handleEl.classList?.toggle) handleEl.classList.toggle('yaac-win-movable-hdr', false);
    };
    cleanups.push(unregister);
    return { unregister, isJustDragged };
  };

  const attachResizeHandle = ({
    id,
    el,
    gripEl,
    axis = 'both', // 'both' | 'x' | 'y'
    minWidth = 104,
    minHeight = 72,
    maxWidth = () => Math.max(200, (w.innerWidth || 1024) - 8),
    maxHeight = () => Math.max(120, (w.innerHeight || 768) - 8),
    onResize,
  }) => {
    if (!el || !gripEl || typeof gripEl.addEventListener !== 'function') return () => {};
    let resizing = false;
    let pointerId = null;
    let startX = 0;
    let startY = 0;
    let startW = 0;
    let startH = 0;
    let baseLeft = 0;
    let baseTop = 0;

    const onPointerDown = (e) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (typeof e.preventDefault === 'function') e.preventDefault();
      if (typeof e.stopPropagation === 'function') e.stopPropagation();
      bringToFront(id);
      const rect = el.getBoundingClientRect();
      startX = Number(e.clientX) || 0;
      startY = Number(e.clientY) || 0;
      startW = Math.round(rect.width) || minWidth;
      startH = Math.round(rect.height) || minHeight;
      baseLeft = Math.round(rect.left);
      baseTop = Math.round(rect.top);
      resizing = true;
      pointerId = e.pointerId;
      if (typeof gripEl.setPointerCapture === 'function' && pointerId !== undefined) {
        try { gripEl.setPointerCapture(pointerId); } catch { /* synthetic */ }
      }
    };

    const onPointerMove = (e) => {
      if (!resizing) return;
      if (pointerId !== undefined && e.pointerId !== undefined && e.pointerId !== pointerId) return;
      const vw = w.innerWidth || 1024;
      const vh = w.innerHeight || 768;
      const maxW = Math.min(typeof maxWidth === 'function' ? maxWidth() : maxWidth, Math.max(minWidth, vw - baseLeft - 4));
      const maxH = Math.min(typeof maxHeight === 'function' ? maxHeight() : maxHeight, Math.max(minHeight, vh - baseTop - 4));
      const dx = (Number(e.clientX) || 0) - startX;
      const dy = (Number(e.clientY) || 0) - startY;
      const nextW = axis === 'y' ? startW : Math.max(minWidth, Math.min(maxW, Math.round(startW + dx)));
      const nextH = axis === 'x' ? startH : Math.max(minHeight, Math.min(maxH, Math.round(startH + dy)));

      const entry = windows.get(id);
      if (entry) {
        entry.userResized = true;
        entry.userW = nextW;
        entry.userH = nextH;
      }
      onResize?.({ width: nextW, height: nextH, axis });

      // Post-resize viewport clamp: catches orientation flips (e.g. edgeR narrow -> tall portrait)
      // and proportional height growth (e.g. MOD/EASY corner resize) so bottoms never clip off-screen.
      const rAfter = el.getBoundingClientRect();
      const curW = Math.round(rAfter.width) || nextW;
      const curH = Math.round(rAfter.height) || nextH;
      const curLeft = Number.isFinite(rAfter.left) ? Math.round(rAfter.left) : baseLeft;
      const curTop = Number.isFinite(rAfter.top) ? Math.round(rAfter.top) : baseTop;
      const clamped = clampWindowRect(curLeft, curTop, curW, curH, vw, vh, 4);
      if (clamped.left !== curLeft || clamped.top !== curTop) {
        if (el.style) {
          el.style.position = 'fixed';
          el.style.left = `${clamped.left}px`;
          el.style.top = `${clamped.top}px`;
          el.style.margin = '0';
        }
        if (entry) {
          entry.userMoved = true;
          entry.left = clamped.left;
          entry.top = clamped.top;
        }
      } else if (entry?.userMoved) {
        entry.left = clamped.left;
        entry.top = clamped.top;
      }
    };

    const endResize = (e) => {
      if (!resizing) return;
      if (pointerId !== undefined && e?.pointerId !== undefined && e.pointerId !== pointerId) return;
      const capturedId = pointerId;
      resizing = false;
      pointerId = null;
      if (typeof gripEl.releasePointerCapture === 'function' && capturedId !== undefined) {
        try { gripEl.releasePointerCapture(capturedId); } catch { /* synthetic */ }
      }
    };

    gripEl.addEventListener('pointerdown', onPointerDown);
    gripEl.addEventListener('pointermove', onPointerMove);
    gripEl.addEventListener('pointerup', endResize);
    gripEl.addEventListener('pointercancel', endResize);
    const unregister = () => {
      gripEl.removeEventListener('pointerdown', onPointerDown);
      gripEl.removeEventListener('pointermove', onPointerMove);
      gripEl.removeEventListener('pointerup', endResize);
      gripEl.removeEventListener('pointercancel', endResize);
    };
    cleanups.push(unregister);
    return unregister;
  };

  // Register stock #game-window for move + bring-to-front + dblclick re-dock.
  if (ui.windowEl) {
    windows.set('game', {
      el: ui.windowEl,
      z: WM_MIN_Z,
      userMoved: false,
      userResized: false,
      left: 0,
      top: 0,
    });
    if (gameTitleBar) {
      setupWindowInteractions({
        id: 'game',
        el: ui.windowEl,
        handleEl: gameTitleBar,
        onDoubleClick() {
          if (ui.maximized && typeof ui.toggleMaximize === 'function') {
            ui.toggleMaximize();
          } else {
            ui.maximized = false;
            if (typeof origFitToViewport === 'function') origFitToViewport();
          }
        },
      });
    }
    const onGamePointerDown = () => bringToFront('game');
    if (typeof ui.windowEl.addEventListener === 'function') {
      ui.windowEl.addEventListener('pointerdown', onGamePointerDown);
      cleanups.push(() => ui.windowEl.removeEventListener('pointerdown', onGamePointerDown));
    }
  }

  const onViewportChange = () => relayout();
  if (typeof w.addEventListener === 'function') {
    w.addEventListener('resize', onViewportChange);
    w.addEventListener('orientationchange', onViewportChange);
  }

  let bodyObs = null;
  if (typeof w.MutationObserver === 'function' && d.body) {
    bodyObs = new w.MutationObserver(() => relayout());
    bodyObs.observe(d.body, { attributes: true, attributeFilter: ['class'] });
  }

  const api = {
    registerWindow(id, meta) {
      const entry = {
        z: ++topZ,
        userMoved: false,
        userResized: false,
        userW: 0,
        userH: 0,
        left: 0,
        top: 0,
        ...meta,
      };
      windows.set(id, entry);
      setEntryZ(entry, entry.z);
      if (meta.el && typeof meta.el.addEventListener === 'function') {
        const onDown = () => bringToFront(id);
        meta.el.addEventListener('pointerdown', onDown);
        cleanups.push(() => meta.el.removeEventListener('pointerdown', onDown));
      }
      return entry;
    },
    unregisterWindow(id) {
      windows.delete(id);
    },
    getWindowState(id) {
      return windows.get(id) || null;
    },
    resetWindow(id) {
      const entry = windows.get(id);
      if (!entry) return;
      entry.userMoved = false;
      entry.userResized = false;
      entry.userW = 0;
      entry.userH = 0;
      relayout();
    },
    resetAll() {
      for (const entry of windows.values()) {
        entry.userMoved = false;
        entry.userResized = false;
        entry.userW = 0;
        entry.userH = 0;
      }
      relayout();
    },
    bringToFront,
    setupWindowInteractions,
    attachResizeHandle,
    relayout,
    isTouchMode,
    release() {
      refCount--;
      if (refCount > 0) return;
      managerByUi.delete(ui);
      if (origFitToViewport) ui.fitToViewport = origFitToViewport;
      if (bodyObs) bodyObs.disconnect();
      if (typeof w.removeEventListener === 'function') {
        w.removeEventListener('resize', onViewportChange);
        w.removeEventListener('orientationchange', onViewportChange);
      }
      for (const fn of cleanups) fn();
      cleanups.length = 0;
      if (ui.windowEl?.style) {
        ui.windowEl.style.position = '';
        ui.windowEl.style.left = '';
        ui.windowEl.style.top = '';
        ui.windowEl.style.margin = '';
        ui.windowEl.style.transform = '';
        ui.windowEl.style.transformOrigin = '';
        ui.windowEl.style.zIndex = '';
      }
      if (typeof ui.fitToViewport === 'function') ui.fitToViewport();
      styleEl.remove();
    },
  };

  managerByUi.set(ui, {
    get refCount() { return refCount; },
    set refCount(v) { refCount = v; },
    api,
  });
  return api;
}
