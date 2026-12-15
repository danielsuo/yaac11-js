// Authentic 1996 Windows 95 / Borland Delphi 1 TGameForm UI controller & modal dialogs
// (TAboutBox, THiScoreDialog, TSoundDialog, TOrderDialog, TCheatsDialog, TOpenDialog,
// TSaveDialog, TKeyboardDialog, and YAAC.HLP WinHelp viewer).

import {
  VIRTUAL_WIDTH,
  VIRTUAL_HEIGHT,
  HALF_WIDTH,
  HALF_HEIGHT,
  RIGHT_PANEL_WIDTH,
  BOTTOM_PANEL_HEIGHT,
  ASPECT_RATIO,
  DEFAULT_CONFIG,
  GameState,
  formatKeyCode,
  formatKeysStatusMessage,
  validateMagicWord,
} from './constants.js';
import {
  normalizeSaveName,
  encodeYsg1Save,
  decodeSaveFile,
} from './storage.js';
import { WebGLParticleOverlay } from './gl_particles.js';
import { WebGL2IndexedPresenter, canUseHardwareWebGL2Present } from './gl_present.js';
import { HELP_TOPICS } from './help-data.js';

const ORDER_MEMO_LINES = [
  '',
  ' Y.A.A.C. is distributed as shareware.  You may freely evaluate this',
  ' program for 30 days.  If you enjoy it and find it of value you are',
  ' encouraged to register your copy.',
  '',
  ' Registering not only keeps the shareware concept alive and helps',
  ' fund further development of this program, it also gives you a warm',
  " fuzzy feeling inside knowing that you've done the right thing.  It",
  ' also lets you access the cool Cheats dialog!   When you register,',
  ' you\'ll receive a special "magic word" which you can enter into the',
  ' box below which will unlock the Cheats dialog!',
  '',
  ' Y.A.A.C. is only $10 (U.S.).  Send check or money order to:',
  '',
  '             David Bollinger',
  '             P.O. Box 894',
  '             Denair, CA  95316',
  '             U.S.A.',
  '',
  ' Be sure to include your full name and mailing address.  You may',
  ' also include an e-mail address if you\'d like your "magic word"',
  ' sent to you as quick as possible.  :)',
].join('\n');

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null) continue;
    if (k === 'className') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (k.startsWith('on') && typeof v === 'function') {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k === 'checked' || k === 'disabled' || k === 'readOnly') {
      node[k] = Boolean(v);
    } else if (k === 'value') {
      node.value = String(v);
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const ch of children) {
    if (ch == null) continue;
    node.appendChild(typeof ch === 'string' ? document.createTextNode(ch) : ch);
  }
  return node;
}

function makeBitBtn(kind, onClick, extraStyle = {}) {
  const isOk = kind === 'ok';
  const img = el('img', {
    src: isOk ? './data/icons/bbok.png' : './data/icons/bbcancel.png',
    alt: '',
    width: 15,
    height: 15,
  });
  return el(
    'button',
    {
      type: 'button',
      className: 'win95-btn',
      style: { width: '77px', height: '27px', ...extraStyle },
      onClick,
    },
    [img, el('span', { text: isOk ? 'OK' : 'Cancel' })]
  );
}

export class YaacUI {
  constructor({ engine, audio, storage, now } = {}) {
    this.engine = engine;
    this.audio = audio;
    this.storage = storage;
    this._now = typeof now === 'function'
      ? now
      : () => (typeof globalThis.performance?.now === 'function' ? globalThis.performance.now() : Date.now());
    this._lastDenseHudMs = -Infinity;

    // Main window & HUD elements
    this.desktop = document.getElementById('desktop');
    this.windowEl = document.getElementById('game-window');
    this.captionEl = document.getElementById('window-caption');
    this.menuBar = document.getElementById('menu-bar');
    this.playfieldWrap = document.getElementById('playfield-wrap');
    this.canvas = document.getElementById('game-canvas');
    this.particleCanvas = document.getElementById('particle-canvas');
    this.gpuEasyCanvas = document.getElementById('gpu-easy-canvas');
    this._gpuEasyHook = null;
    this.particleOverlay = this.particleCanvas
      ? new WebGLParticleOverlay(this.particleCanvas, engine.assets)
      : null;
    if (this.particleOverlay?.active) {
      this.particleCanvas.hidden = false;
      this.engine.setVisualParticleSink(this.particleOverlay);
    }

    // Prefer hardware WebGL2 R8UI (200 KB indexed upload + shader LUT); fall back
    // cleanly to direct 2D ImageData write (0 intermediate fb.rgba memcpy).
    this.glPresenter = null;
    this.ctx = null;
    this.imageData = null;
    this.imageData32 = null;
    const hwGlReady = this.particleOverlay?.active || canUseHardwareWebGL2Present();
    if (hwGlReady && this.canvas) {
      const presenter = new WebGL2IndexedPresenter(this.canvas);
      if (presenter.active) {
        this.glPresenter = presenter;
      } else if (this.canvas.parentNode && typeof document !== 'undefined') {
        const replacement = document.createElement('canvas');
        replacement.id = this.canvas.id;
        replacement.width = VIRTUAL_WIDTH;
        replacement.height = VIRTUAL_HEIGHT;
        this.canvas.parentNode.replaceChild(replacement, this.canvas);
        this.canvas = replacement;
      }
    }
    if (!this.glPresenter && this.canvas) {
      this.ctx = this.canvas.getContext('2d', { alpha: false });
      this.ctx.imageSmoothingEnabled = false;
      this.imageData = this.ctx.createImageData(VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
      const data = this.imageData?.data;
      if (data?.buffer) {
        this.imageData32 = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >>> 2);
      }
    }
    this.loadingEl = document.getElementById('loading-overlay');

    this.scorePanel = document.getElementById('score-panel');
    this.shipsPanel = document.getElementById('ships-panel');
    this.wavePanel = document.getElementById('wave-panel');
    this.messagePanel = document.getElementById('message-panel');
    this.enginesGauge = document.getElementById('engines-gauge');
    this.weaponsGauge = document.getElementById('weapons-gauge');
    this.shieldsGauge = document.getElementById('shields-gauge');
    this.enginesFill = document.getElementById('engines-fill');
    this.weaponsFill = document.getElementById('weapons-fill');
    this.shieldsFill = document.getElementById('shields-fill');
    this.resizeHandle = document.getElementById('resize-handle');

    // Modal elements
    this.modalBackdrop = document.getElementById('modal-backdrop');
    this.modalDialog = document.getElementById('modal-dialog');
    this.modalTitle = document.getElementById('modal-title');
    this.modalBody = document.getElementById('modal-body');
    this.modalCloseBtn = document.getElementById('modal-close');
    this.savFileInput = document.getElementById('sav-file-input');

    // Display size state
    this.playfieldW = this.engine.config.halfSize ? HALF_WIDTH : VIRTUAL_WIDTH;
    this.playfieldH = this.engine.config.halfSize ? HALF_HEIGHT : VIRTUAL_HEIGHT;
    this.maximized = false;
    this._openMenuName = null;
    this._onModalCancel = null;
    this._onModalEnter = null;
    this._keyCaptureHandler = null;
    this._savImportCallback = null;

    // Cache last rendered HUD values to avoid redundant DOM writes at 60fps.
    this._hudCache = {
      score: null,
      ships: null,
      wave: null,
      eng: null,
      wpn: null,
      shl: null,
      msg: null,
      caption: null,
      state: null,
    };

    this._applyPlayfieldSize(this.playfieldW, this.playfieldH);
    this._bindEvents();
    this.syncMenuStates();
    if (this.loadingEl) this.loadingEl.hidden = true;
  }

  persistAll() {
    this.storage.saveIni(this.engine.config, this.engine.highScores);
  }

  _bindEvents() {
    const unlock = () => this.audio.unlock();
    window.addEventListener('pointerdown', unlock, { passive: true });
    window.addEventListener('keydown', unlock, { passive: true });

    // Menu bar triggers & items
    const menus = [...this.menuBar.querySelectorAll('.win95-menu')];
    for (const m of menus) {
      const name = m.dataset.menu;
      const trigger = m.querySelector('.win95-menu-trigger');
      trigger.addEventListener('click', (e) => {
        e.stopPropagation();
        if (this._openMenuName === name) this.closeMenus();
        else this.openMenu(name);
      });
      trigger.addEventListener('mouseenter', () => {
        if (this._openMenuName && this._openMenuName !== name) {
          this.openMenu(name);
        }
      });
    }

    for (const item of this.menuBar.querySelectorAll('.win95-menu-item[data-cmd]')) {
      item.addEventListener('click', (e) => {
        e.stopPropagation();
        if (item.disabled) return;
        const cmd = item.dataset.cmd;
        this.closeMenus();
        this.executeCommand(cmd);
      });
    }

    document.addEventListener('pointerdown', (e) => {
      if (this._openMenuName && !this.menuBar.contains(e.target)) {
        this.closeMenus();
      }
    });

    // Playfield click (starts game from title / resumes from pause)
    this.canvas.addEventListener('click', () => {
      if (this._openMenuName) {
        this.closeMenus();
        return;
      }
      this.engine.handleCanvasClick();
    });

    // Titlebar window buttons
    document.getElementById('btn-win-min').addEventListener('click', () => {
      this.executeCommand(this.engine.config.halfSize ? 'normalSize' : 'halfSize');
    });
    document.getElementById('btn-win-max').addEventListener('click', () => {
      this.toggleMaximize();
    });
    document.getElementById('btn-win-close').addEventListener('click', () => {
      this.executeCommand('exit');
    });

    // Corner drag-resize (enables arbitrary sizing + Window -> Correct Aspect)
    this._bindResizeHandle();
    window.addEventListener('resize', () => this.fitToViewport());

    // Modal close & .sav file input
    this.modalCloseBtn.addEventListener('click', () => this.cancelModal());
    this.savFileInput.addEventListener('change', async () => {
      const file = this.savFileInput.files && this.savFileInput.files[0];
      const cb = this._savImportCallback;
      this.savFileInput.value = '';
      if (!file || !cb) return;
      try {
        if (file.size > 65536) {
          throw new Error('File too large (expected 93-byte YSG1 .SAV file)');
        }
        const buf = await file.arrayBuffer();
        const data = decodeSaveFile(new Uint8Array(buf));
        this._savImportCallback = null;
        cb(normalizeSaveName(file.name), data);
      } catch (err) {
        this.engine.setStatus(`Could not load save: ${err.message}`, true);
        this.syncHud(true);
      }
    });

    // Global keyboard handler (accelerators, menus, modals, and live ship controls)
    window.addEventListener('keydown', (e) => this._onKeyDown(e));
    window.addEventListener('keyup', (e) => this._onKeyUp(e));
    window.addEventListener('blur', () => this.engine.clearInput());
  }

  _bindResizeHandle() {
    if (!this.resizeHandle) return;
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let startW = 0;
    let startH = 0;

    this.resizeHandle.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      dragging = true;
      this.maximized = false;
      startX = e.clientX;
      startY = e.clientY;
      startW = this.playfieldW;
      startH = this.playfieldH;
      this.resizeHandle.setPointerCapture(e.pointerId);
    });

    this.resizeHandle.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const maxW = Math.max(200, window.innerWidth - RIGHT_PANEL_WIDTH - 16);
      const maxH = Math.max(200, window.innerHeight - BOTTOM_PANEL_HEIGHT - 56);
      const nw = Math.max(200, Math.min(maxW, Math.round(startW + (e.clientX - startX))));
      const nh = Math.max(200, Math.min(maxH, Math.round(startH + (e.clientY - startY))));
      this.engine.config.halfSize = nw === HALF_WIDTH && nh === HALF_HEIGHT;
      this._applyPlayfieldSize(nw, nh);
    });

    const endDrag = () => { dragging = false; };
    this.resizeHandle.addEventListener('pointerup', endDrag);
    this.resizeHandle.addEventListener('pointercancel', endDrag);
  }

  _eventKeyCode(e) {
    if (typeof e.keyCode === 'number' && e.keyCode > 0) return e.keyCode;
    const map = {
      ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40,
      Space: 32, ShiftLeft: 16, ShiftRight: 16, Escape: 27, Enter: 13, F1: 112, F3: 114,
    };
    if (map[e.code]) return map[e.code];
    if (e.code && e.code.startsWith('Key') && e.code.length === 4) {
      return e.code.charCodeAt(3);
    }
    return 0;
  }

  _onKeyDown(e) {
    // Key-rebinding capture takes highest priority.
    if (this._keyCaptureHandler) {
      e.preventDefault();
      e.stopPropagation();
      this._keyCaptureHandler(this._eventKeyCode(e), e);
      return;
    }

    const kc = this._eventKeyCode(e);

    // Modal keyboard handling (Esc cancels, Enter accepts when not inside multiline).
    if (!this.modalBackdrop.hidden) {
      if (kc === 27) {
        e.preventDefault();
        this.cancelModal();
      } else if (kc === 13 && this._onModalEnter && e.target?.tagName !== 'BUTTON') {
        e.preventDefault();
        this._onModalEnter();
      }
      return;
    }

    // Open menu keyboard navigation (mnemonics & Esc).
    if (this._openMenuName) {
      if (kc === 27) {
        e.preventDefault();
        this.closeMenus();
        return;
      }
      const key = (e.key || '').toLowerCase();
      if (this._handleMenuMnemonic(this._openMenuName, key)) {
        e.preventDefault();
        return;
      }
    }

    // Alt+G / Alt+W / Alt+O / Alt+H opens top-level Win95 menu.
    if (e.altKey && !e.ctrlKey && !e.metaKey) {
      const k = (e.key || '').toLowerCase();
      const altMap = { g: 'game', w: 'window', o: 'options', h: 'help' };
      if (altMap[k]) {
        e.preventDefault();
        this.openMenu(altMap[k]);
        return;
      }
    }

    // TGameForm menu ShortCut accelerators (Ctrl+N/O/S/A/Q/X/V/C, F3, F1).
    if ((e.ctrlKey || e.metaKey) && !e.altKey) {
      const k = (e.key || '').toLowerCase();
      const ctrlMap = {
        n: 'new',
        o: 'open',
        s: 'save',
        a: 'saveAs',
        q: 'quit',
        x: 'exit',
        v: 'sound',
        c: 'cheats',
      };
      const cmd = ctrlMap[k];
      if (cmd) {
        if (cmd === 'cheats' && !this.engine.registered) return;
        e.preventDefault();
        this.closeMenus();
        this.executeCommand(cmd);
        return;
      }
    }

    if (!e.ctrlKey && !e.altKey && !e.metaKey) {
      if (kc === 114) { // F3 Pause
        e.preventDefault();
        this.closeMenus();
        this.executeCommand('pause');
        return;
      }
      if (kc === 112) { // F1 Help
        e.preventDefault();
        this.closeMenus();
        this.executeCommand('helpContents');
        return;
      }
    }

    // Forward to game engine (prevents page scrolling on arrows/space).
    const consumed = this.engine.handleKeyDown(kc, {
      ctrlKey: e.ctrlKey,
      altKey: e.altKey,
      metaKey: e.metaKey,
    });
    if (consumed || kc === 32 || (kc >= 37 && kc <= 40)) {
      e.preventDefault();
    }
  }

  _onKeyUp(e) {
    if (!this.modalBackdrop.hidden || this._keyCaptureHandler) return;
    const kc = this._eventKeyCode(e);
    if (this.engine.handleKeyUp(kc)) {
      e.preventDefault();
    }
  }

  _handleMenuMnemonic(menuName, key) {
    const tables = {
      game: { n: 'new', o: 'open', s: 'save', a: 'saveAs', p: 'pause', q: 'quit', h: 'highScores', x: 'exit' },
      window: { h: 'halfSize', n: 'normalSize', c: 'correctAspect' },
      options: {
        m: 'sound', c: 'cheats', k: 'keyboard',
        '1': 'drawThrust', '2': 'drawFireball', '3': 'drawShrapnel', '4': 'drawStatus', '5': 'drawStarfield',
      },
      help: { c: 'helpContents', r: 'registration', a: 'about' },
    };
    const cmd = tables[menuName]?.[key];
    if (!cmd) return false;
    const btn = this.menuBar.querySelector(`.win95-menu-item[data-cmd="${cmd}"]`);
    if (btn && btn.disabled) return true;
    this.closeMenus();
    this.executeCommand(cmd);
    return true;
  }

  openMenu(name) {
    this.syncMenuStates();
    this._openMenuName = name;
    this.engine.clearInput();
    for (const m of this.menuBar.querySelectorAll('.win95-menu')) {
      const open = m.dataset.menu === name;
      m.classList.toggle('open', open);
      m.querySelector('.win95-menu-trigger').setAttribute('aria-expanded', String(open));
    }
  }

  closeMenus() {
    if (!this._openMenuName) return;
    this._openMenuName = null;
    for (const m of this.menuBar.querySelectorAll('.win95-menu')) {
      m.classList.remove('open');
      m.querySelector('.win95-menu-trigger').setAttribute('aria-expanded', 'false');
    }
  }

  syncMenuStates() {
    const cfg = this.engine.config;
    const canGameOp = this.engine.canSaveOrQuit();
    const setItem = (cmd, { disabled = false, checked = false } = {}) => {
      const item = this.menuBar.querySelector(`.win95-menu-item[data-cmd="${cmd}"]`);
      if (!item) return;
      item.disabled = Boolean(disabled);
      item.classList.toggle('checked', Boolean(checked));
    };

    setItem('save', { disabled: !canGameOp });
    setItem('saveAs', { disabled: !canGameOp });
    setItem('pause', { disabled: !canGameOp, checked: this.engine.state === GameState.PAUSED });
    setItem('quit', { disabled: !canGameOp });

    const isHalf = !this.maximized && this.playfieldW === HALF_WIDTH && this.playfieldH === HALF_HEIGHT;
    const isNorm = !this.maximized && this.playfieldW === VIRTUAL_WIDTH && this.playfieldH === VIRTUAL_HEIGHT;
    setItem('halfSize', { checked: isHalf });
    setItem('normalSize', { checked: isNorm });
    setItem('correctAspect', { disabled: this.maximized });

    setItem('cheats', { disabled: !this.engine.registered });
    setItem('drawThrust', { checked: cfg.drawThrust });
    setItem('drawFireball', { checked: cfg.drawFireball });
    setItem('drawShrapnel', { checked: cfg.drawShrapnel });
    setItem('drawStatus', { checked: cfg.drawStatus });
    setItem('drawStarfield', { checked: cfg.drawStarfield });
  }

  executeCommand(cmd) {
    this.audio.unlock();
    const cfg = this.engine.config;
    switch (cmd) {
      case 'new':
        this.engine.startNewGame();
        break;
      case 'open':
        this.showOpenDialog();
        break;
      case 'save':
        if (!this.engine.canSaveOrQuit()) return;
        if (this.engine.currentSaveName) {
          this.storage.saveGame(this.engine.currentSaveName, this.engine.exportSaveData());
          this.engine.setStatus(`Saved ${this.engine.currentSaveName}`);
          this.syncHud(true);
        } else {
          this.showSaveDialog();
        }
        break;
      case 'saveAs':
        if (!this.engine.canSaveOrQuit()) return;
        this.showSaveDialog();
        break;
      case 'pause':
        this.engine.togglePause();
        break;
      case 'quit':
        this.engine.quitToTitle();
        break;
      case 'highScores':
        this.showHighScoresDialog(0);
        break;
      case 'exit':
        if (this.engine.canSaveOrQuit()) {
          this.engine.quitToTitle();
        } else {
          this.engine.setStatus(formatKeysStatusMessage(cfg.keys), true);
          this.syncHud(true);
        }
        break;

      case 'halfSize':
        this.maximized = false;
        cfg.halfSize = true;
        this._applyPlayfieldSize(HALF_WIDTH, HALF_HEIGHT);
        this.persistAll();
        break;
      case 'normalSize':
        this.maximized = false;
        cfg.halfSize = false;
        this._applyPlayfieldSize(VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
        this.persistAll();
        break;
      case 'correctAspect': {
        // Area-preserving 5:4 aspect correction (seg1:184d..19af).
        this.maximized = false;
        const area = this.playfieldW * this.playfieldH;
        const newW = Math.max(200, Math.round(Math.sqrt(area * ASPECT_RATIO)));
        const newH = Math.max(160, Math.round(Math.sqrt(area / ASPECT_RATIO)));
        cfg.halfSize = newW === HALF_WIDTH && newH === HALF_HEIGHT;
        this._applyPlayfieldSize(newW, newH);
        this.persistAll();
        break;
      }

      case 'sound':
        this.showSoundDialog();
        break;
      case 'cheats':
        if (this.engine.registered) this.showCheatsDialog();
        break;
      case 'keyboard':
        this.showKeyboardDialog();
        break;
      case 'drawThrust':
        cfg.drawThrust = !cfg.drawThrust;
        this.persistAll();
        break;
      case 'drawFireball':
        cfg.drawFireball = !cfg.drawFireball;
        this.persistAll();
        break;
      case 'drawShrapnel':
        cfg.drawShrapnel = !cfg.drawShrapnel;
        this.persistAll();
        break;
      case 'drawStatus':
        cfg.drawStatus = !cfg.drawStatus;
        this.persistAll();
        if (cfg.drawStatus) this.syncHud(true);
        break;
      case 'drawStarfield':
        cfg.drawStarfield = !cfg.drawStarfield;
        this.persistAll();
        break;

      case 'helpContents':
        this.showHelpDialog('contents');
        break;
      case 'registration':
        this.showRegistrationDialog();
        break;
      case 'about':
        this.showAboutDialog();
        break;
    }
    this.syncMenuStates();
  }

  toggleMaximize() {
    this.maximized = !this.maximized;
    if (this.maximized) {
      const availW = Math.max(HALF_WIDTH, window.innerWidth - RIGHT_PANEL_WIDTH - 12);
      const availH = Math.max(HALF_HEIGHT, window.innerHeight - BOTTOM_PANEL_HEIGHT - 48);
      const fitW = Math.min(availW, Math.round(availH * ASPECT_RATIO));
      const fitH = Math.round(fitW / ASPECT_RATIO);
      this._applyPlayfieldSize(fitW, fitH);
    } else {
      const w = this.engine.config.halfSize ? HALF_WIDTH : VIRTUAL_WIDTH;
      const h = this.engine.config.halfSize ? HALF_HEIGHT : VIRTUAL_HEIGHT;
      this._applyPlayfieldSize(w, h);
    }
    this.syncMenuStates();
  }

  _applyPlayfieldSize(w, h) {
    this.playfieldW = w;
    this.playfieldH = h;
    this.playfieldWrap.style.width = `${w}px`;
    this.playfieldWrap.style.height = `${h}px`;
    this.fitToViewport();
  }

  // Scale down cleanly only when viewport is smaller than the Win95 window (e.g. mobile phones);
  // on normal desktop viewports, transform is strictly 'none' for 1:1 pixel-exact Win95 rendering!
  fitToViewport() {
    if (!this.windowEl || !this.desktop) return;
    const rect = this.desktop.getBoundingClientRect();
    const natW = this.playfieldW + RIGHT_PANEL_WIDTH + 8;
    const natH = this.playfieldH + BOTTOM_PANEL_HEIGHT + 45;
    const padX = Number(this.desktop.dataset.padX || 0);
    const padY = Number(this.desktop.dataset.padY || 0);
    const dockTop = this.desktop.dataset.dockTop === '1';
    const availW = Math.max(160, rect.width - padX);
    const availH = Math.max(120, rect.height - padY);

    if (!dockTop && natW <= availW && natH <= availH) {
      this.windowEl.style.position = '';
      this.windowEl.style.left = '';
      this.windowEl.style.top = '';
      this.windowEl.style.transform = '';
      this.windowEl.style.transformOrigin = '';
    } else {
      const scale = Math.min(1, availW / natW, availH / natH);
      const scaledW = natW * scale;
      const scaledH = natH * scale;
      const leftPx = Math.round((rect.width - scaledW) / 2);
      const topPx = dockTop
        ? Math.round(Math.max(10, Math.min(48, (availH - scaledH) * 0.25)))
        : Math.round((rect.height - scaledH) / 2);
      this.windowEl.style.position = 'fixed';
      this.windowEl.style.left = `${leftPx}px`;
      this.windowEl.style.top = `${topPx}px`;
      this.windowEl.style.transformOrigin = 'top left';
      this.windowEl.style.transform = `scale(${scale.toFixed(4)})`;
    }
  }

  // Modal lifecycle (suspends game timer & clears key holds matching seg1:2d87..2dc2).
  openModal(title, bodyEl, { width, height, onCancel, onEnter, showClose = true } = {}) {
    this.closeMenus();
    this.engine.clearInput();
    this.engine.modalOpen = true;
    document.getElementById('title-bar')?.classList.add('inactive');
    this.modalTitle.textContent = title;
    this.modalCloseBtn.style.display = showClose ? '' : 'none';
    this.modalBody.replaceChildren(bodyEl);
    this.modalBody.style.width = width ? `${width}px` : '';
    this.modalBody.style.height = height ? `${height}px` : '';
    this._onModalCancel = onCancel || (() => this.closeModal());
    this._onModalEnter = onEnter || null;
    this.modalBackdrop.hidden = false;
    // Scale oversized fixed-pixel Delphi dialog only if viewport is narrower than the dialog (mobile).
    this.modalDialog.style.transform = '';
    const dlgW = (width || this.modalDialog.offsetWidth) + 8;
    const maxW = Math.max(220, window.innerWidth - 12);
    if (dlgW > maxW) {
      this.modalDialog.style.transformOrigin = 'center center';
      this.modalDialog.style.transform = `scale(${(maxW / dlgW).toFixed(4)})`;
    }
  }

  closeModal() {
    this._keyCaptureHandler = null;
    this._savImportCallback = null;
    this._onModalCancel = null;
    this._onModalEnter = null;
    this.modalBackdrop.hidden = true;
    this.modalDialog.style.transform = '';
    this.modalBody.replaceChildren();
    document.getElementById('title-bar')?.classList.remove('inactive');
    this.engine.modalOpen = false;
    this.engine.clearInput();
    this.syncMenuStates();
  }

  cancelModal() {
    const fn = this._onModalCancel;
    if (fn) fn();
    else this.closeModal();
  }

  // 1. TAboutBox (TABOUTBOX.dfm: 285x191)
  showAboutDialog() {
    const panel = el('div', {
      className: 'win95-panel-double',
      style: { position: 'absolute', left: '8px', top: '8px', width: '265px', height: '141px' },
    }, [
      el('img', {
        src: './data/icons/mainicon.png', alt: 'YAAC icon', className: 'win95-pixel-img',
        width: 32, height: 32, style: { position: 'absolute', left: '20px', top: '16px' },
      }),
      el('img', {
        src: './data/icons/mainicon.png', alt: 'YAAC icon', className: 'win95-pixel-img',
        width: 32, height: 32, style: { position: 'absolute', left: '212px', top: '16px' },
      }),
      el('div', {
        text: 'Y.A.A.C.',
        style: { position: 'absolute', left: '0', right: '0', top: '8px', textAlign: 'center', fontSize: '16px', fontWeight: '700' },
      }),
      el('div', {
        text: 'Version 1.1',
        style: { position: 'absolute', left: '0', right: '0', top: '32px', textAlign: 'center', fontSize: '11px', fontWeight: '700' },
      }),
      el('div', {
        text: 'Copyright © 1996 David Bollinger',
        style: { position: 'absolute', left: '0', right: '0', top: '64px', textAlign: 'center', fontSize: '11px', fontWeight: '700' },
      }),
      el('div', {
        text: 'All Rights Reserved',
        style: { position: 'absolute', left: '0', right: '0', top: '80px', textAlign: 'center', fontSize: '11px', fontWeight: '700' },
      }),
      el('div', {
        text: "Send comments to CompuServe ID# 103057,1460\n(that's:  103057.1460 @ compuserve.com)",
        style: {
          position: 'absolute', left: '4px', top: '104px', width: '255px',
          fontSize: '10px', fontWeight: '400', lineHeight: '13px', whiteSpace: 'pre-line', textAlign: 'center',
        },
      }),
    ]);

    const okBtn = makeBitBtn('ok', () => this.closeModal(), {
      position: 'absolute', left: '104px', top: '158px',
    });
    const wrap = el('div', { style: { position: 'relative', width: '285px', height: '191px' } }, [panel, okBtn]);
    this.openModal('About YAAC', wrap, { width: 285, height: 191, onEnter: () => this.closeModal() });
    okBtn.focus();
  }

  // 2. THiScoreDialog (THISCOREDIALOG.dfm: 317x214). editableRank = 1..4 on new high score, 0 view-only.
  showHighScoresDialog(editableRank = 0) {
    const nameInputs = [];
    const children = [
      el('div', { className: 'win95-bevel-frame', style: { left: '8px', top: '8px', width: '300px', height: '161px' } }),
      el('div', { text: 'NAME:',  style: { position: 'absolute', left: '24px',  top: '16px' } }),
      el('div', { text: 'SCORE:', style: { position: 'absolute', left: '172px', top: '16px' } }),
      el('div', { text: 'WAVE:',  style: { position: 'absolute', left: '252px', top: '16px' } }),
    ];

    this.engine.highScores.forEach((row, i) => {
      const top = `${40 + i * 32}px`;
      const editable = editableRank === i + 1;
      const nameEdit = el('input', {
        type: 'text',
        className: 'win95-edit',
        maxlength: 16,
        value: row.name,
        disabled: !editable,
        readOnly: !editable,
        'aria-label': `High score name ${i + 1}`,
        style: { position: 'absolute', left: '24px', top, width: '145px', height: '20px' },
      });
      nameInputs.push(nameEdit);
      children.push(
        nameEdit,
        el('input', {
          type: 'text', className: 'win95-edit', value: row.score, disabled: true, readOnly: true,
          'aria-label': `High score points ${i + 1}`,
          style: { position: 'absolute', left: '172px', top, width: '77px', height: '20px' },
        }),
        el('input', {
          type: 'text', className: 'win95-edit', value: row.wave, disabled: true, readOnly: true,
          'aria-label': `High score wave ${i + 1}`,
          style: { position: 'absolute', left: '252px', top, width: '41px', height: '20px' },
        })
      );
    });

    const finish = () => {
      if (editableRank >= 1 && editableRank <= 4) {
        this.engine.updateHighScoreName(editableRank, nameInputs[editableRank - 1].value);
      }
      this.closeModal();
      if (editableRank > 0) {
        this.engine.completeHighScoreToTitle();
      }
    };

    const okBtn = makeBitBtn('ok', finish, { position: 'absolute', left: '128px', top: '180px' });
    children.push(okBtn);

    const wrap = el('div', { style: { position: 'relative', width: '317px', height: '214px' } }, children);
    this.openModal('YAAC - High Scores', wrap, {
      width: 317,
      height: 214,
      onCancel: finish,
      onEnter: finish,
    });
    if (editableRank >= 1 && editableRank <= 4) {
      nameInputs[editableRank - 1].focus();
    } else {
      okBtn.focus();
    }
  }

  // 3. TSoundDialog (TSOUNDDIALOG.dfm: 316x223) with verbatim speaker bitmaps & live preview/rollback.
  showSoundDialog() {
    const cfg = this.engine.config;
    const backup = {
      music: cfg.music,
      musicVolume: cfg.musicVolume,
      volumeControl: cfg.volumeControl,
      sound: cfg.sound,
      soundVolume: cfg.soundVolume,
    };

    const musicChk = el('input', { type: 'checkbox', checked: cfg.music, id: 'dlg-music-en' });
    const musicVol = el('input', {
      type: 'range', min: 0, max: 255, value: cfg.musicVolume,
      className: 'win95-scrollbar', id: 'dlg-music-vol', 'aria-label': 'Music Volume',
    });
    const transChk = el('input', { type: 'checkbox', checked: cfg.volumeControl, id: 'dlg-music-tr' });
    const soundChk = el('input', { type: 'checkbox', checked: cfg.sound, id: 'dlg-sound-en' });
    const soundVol = el('input', {
      type: 'range', min: 0, max: 255, value: cfg.soundVolume,
      className: 'win95-scrollbar', id: 'dlg-sound-vol', 'aria-label': 'Sound Effects Volume',
    });

    const applyLive = () => {
      cfg.music = musicChk.checked;
      cfg.musicVolume = Number(musicVol.value);
      cfg.volumeControl = transChk.checked;
      cfg.sound = soundChk.checked;
      cfg.soundVolume = Number(soundVol.value);
      this.audio.applyConfig(cfg);
    };
    for (const c of [musicChk, musicVol, transChk, soundChk, soundVol]) {
      c.addEventListener('input', applyLive);
      c.addEventListener('change', applyLive);
    }

    const accept = () => {
      applyLive();
      this.persistAll();
      this.closeModal();
    };
    const cancel = () => {
      Object.assign(cfg, backup);
      this.audio.applyConfig(cfg);
      this.closeModal();
    };

    const speaker = (loud, left, top) => el('img', {
      src: loud ? './data/icons/snd_loud.png' : './data/icons/snd_quiet.png',
      alt: '', className: 'win95-pixel-img', width: 16, height: 16,
      style: { position: 'absolute', left: `${left}px`, top: `${top}px` },
    });

    const okBtn = makeBitBtn('ok', accept, { position: 'absolute', left: '60px', top: '188px' });
    const cancelBtn = makeBitBtn('cancel', cancel, { position: 'absolute', left: '176px', top: '188px' });

    const wrap = el('div', { style: { position: 'relative', width: '316px', height: '223px' } }, [
      el('div', { className: 'win95-bevel-frame', style: { left: '8px', top: '8px', width: '300px', height: '169px' } }),
      el('div', { className: 'win95-bevel-line', style: { left: '20px', top: '104px', width: '273px' } }),

      el('div', { text: 'Music', style: { position: 'absolute', left: '16px', top: '16px', textDecoration: 'underline' } }),
      el('label', { className: 'win95-check', style: { position: 'absolute', left: '32px', top: '34px' } }, [musicChk, 'Enabled']),
      el('div', { text: 'Volume', style: { position: 'absolute', left: '32px', top: '57px' } }),
      speaker(false, 92, 56),
      Object.assign(musicVol, { style: 'position:absolute;left:116px;top:56px;width:121px;height:16px;' }),
      speaker(true, 248, 56),
      el('label', { className: 'win95-check', style: { position: 'absolute', left: '32px', top: '78px' } }, [transChk, 'Use Transitions']),

      el('div', { text: 'Sound Effects', style: { position: 'absolute', left: '16px', top: '112px', textDecoration: 'underline' } }),
      el('label', { className: 'win95-check', style: { position: 'absolute', left: '32px', top: '130px' } }, [soundChk, 'Enabled']),
      el('div', { text: 'Volume', style: { position: 'absolute', left: '32px', top: '153px' } }),
      speaker(false, 92, 152),
      Object.assign(soundVol, { style: 'position:absolute;left:116px;top:152px;width:121px;height:16px;' }),
      speaker(true, 248, 152),

      okBtn,
      cancelBtn,
    ]);

    this.openModal('YAAC - Music & Sound Options', wrap, {
      width: 316,
      height: 223,
      onCancel: cancel,
      onEnter: accept,
    });
    okBtn.focus();
  }

  // 4. TOrderDialog (TORDERDIALOG.dfm: 435x395) with exact 12-char seg4:2b95 Magic Word validator.
  showRegistrationDialog() {
    const initial = this.engine.config.magicWord === 'UNREGISTERED' ? '' : this.engine.config.magicWord;
    const statusBadge = el('div', {
      style: { position: 'absolute', left: '308px', top: '327px', fontSize: '11px', color: '#008000' },
      text: this.engine.registered ? 'Registered!' : '',
    });
    const magicInput = el('input', {
      type: 'text',
      className: 'win95-edit',
      maxlength: 12,
      value: initial,
      'aria-label': 'Magic Word',
      style: { position: 'absolute', left: '148px', top: '324px', width: '153px', height: '20px' },
    });
    magicInput.addEventListener('input', () => {
      const ok = validateMagicWord(magicInput.value);
      statusBadge.textContent = ok ? 'Registered!' : '';
    });

    const accept = () => {
      this.engine.setMagicWord(magicInput.value);
      this.closeModal();
    };

    const okBtn = makeBitBtn('ok', accept, { position: 'absolute', left: '188px', top: '360px' });
    const wrap = el('div', { style: { position: 'relative', width: '435px', height: '395px' } }, [
      el('div', { className: 'win95-bevel-frame', style: { left: '8px', top: '8px', width: '417px', height: '345px' } }),
      el('div', {
        className: 'win95-memo',
        text: ORDER_MEMO_LINES,
        style: { position: 'absolute', left: '20px', top: '16px', width: '393px', height: '301px' },
      }),
      el('div', { text: 'Magic Word:', style: { position: 'absolute', left: '64px', top: '327px' } }),
      magicInput,
      statusBadge,
      okBtn,
    ]);

    this.openModal('YAAC - Registration', wrap, {
      width: 435,
      height: 395,
      showClose: false,
      onCancel: accept,
      onEnter: accept,
    });
    magicInput.focus();
  }

  // 5. TCheatsDialog (TCHEATSDIALOG.dfm: 389x351) — all 5 panels & 13 controls.
  showCheatsDialog() {
    const snap = this.engine.getCheatsSnapshot();
    const spin = (val, min, max, left, top, width, label) => el('input', {
      type: 'number', className: 'win95-spin', min, max, value: val, 'aria-label': label,
      style: { position: 'absolute', left: `${left}px`, top: `${top}px`, width: `${width}px`, height: '21px' },
    });
    const chk = (checked, label, left, top) => {
      const input = el('input', { type: 'checkbox', checked });
      const node = el('label', { className: 'win95-check', style: { position: 'absolute', left: `${left}px`, top: `${top}px` } }, [input, label]);
      return { input, node };
    };

    const engMax = spin(snap.engMax, 1, 100, 80, 40, 48, 'Engines Maximum');
    const wpnMax = spin(snap.wpnMax, 1, 100, 80, 68, 48, 'Weapons Maximum');
    const shlMax = spin(snap.shlMax, 1, 100, 80, 96, 48, 'Shields Maximum');
    const engChg = spin(snap.engRate, 1, 9, 148, 40, 42, 'Engines Charge Rate');
    const wpnChg = spin(snap.wpnRate, 1, 9, 148, 68, 42, 'Weapons Charge Rate');
    const shlChg = spin(snap.shlRate, 1, 9, 148, 96, 42, 'Shields Charge Rate');

    const friction = spin(snap.frictionPct, 0, 50, 76, 36, 48, 'Friction');
    const autoBrake = chk(snap.autoBrake, 'Auto-Braking', 18, 72);
    const recoil = chk(snap.recoilDampers, 'Recoil Dampers', 18, 96);

    const mainGuns = spin(snap.mainGuns, 1, 3, 78, 36, 38, 'Main Guns');
    const sideGuns = chk(snap.sideGuns, 'Side Guns', 20, 72);
    const tailGun = chk(snap.tailGun, 'Tail Gun', 20, 96);

    const bultDist = spin(snap.bultDist, 5, 50, 66, 40, 45, 'Ammunition Distance');
    const bultSpeed = spin(snap.bultSpeed, 4, 12, 66, 84, 45, 'Ammunition Speed');

    const destructo = chk(snap.destructoShield, 'Destructo', 10, 44);
    const repulsor = chk(snap.repulsorShield, 'Repulsors', 10, 80);

    const panel5 = el('div', {
      className: 'win95-panel-double',
      style: { position: 'absolute', left: '8px', top: '8px', width: '213px', height: '125px' },
    }, [
      el('div', { text: 'ENERGY:', style: { position: 'absolute', left: '78px', top: '4px' } }),
      el('div', { text: 'Maximum', style: { position: 'absolute', left: '74px', top: '23px', fontWeight: '400' } }),
      el('div', { text: 'Charge Rate', style: { position: 'absolute', left: '136px', top: '23px', fontWeight: '400' } }),
      el('div', { text: 'Engines:', style: { position: 'absolute', left: '8px', top: '43px' } }),
      el('div', { text: 'Weapons:', style: { position: 'absolute', left: '8px', top: '71px' } }),
      el('div', { text: 'Shields:', style: { position: 'absolute', left: '8px', top: '99px' } }),
      engMax, wpnMax, shlMax, engChg, wpnChg, shlChg,
    ]);

    const panel4 = el('div', {
      className: 'win95-panel-double',
      style: { position: 'absolute', left: '232px', top: '8px', width: '145px', height: '125px' },
    }, [
      el('div', { text: 'ENGINES / PHYSICS:', style: { position: 'absolute', left: '8px', top: '4px' } }),
      el('div', { text: 'Friction:', style: { position: 'absolute', left: '18px', top: '39px' } }),
      friction, autoBrake.node, recoil.node,
    ]);

    const panel1 = el('div', {
      className: 'win95-panel-double',
      style: { position: 'absolute', left: '8px', top: '144px', width: '125px', height: '125px' },
    }, [
      el('div', { text: 'WEAPONS:', style: { position: 'absolute', left: '28px', top: '4px' } }),
      el('div', { text: 'Main Guns:', style: { position: 'absolute', left: '8px', top: '39px' } }),
      mainGuns, sideGuns.node, tailGun.node,
    ]);

    const panel2 = el('div', {
      className: 'win95-panel-double',
      style: { position: 'absolute', left: '144px', top: '144px', width: '121px', height: '125px' },
    }, [
      el('div', { text: 'AMMUNITION:', style: { position: 'absolute', left: '18px', top: '4px' } }),
      el('div', { text: 'Distance:', style: { position: 'absolute', left: '8px', top: '43px' } }),
      el('div', { text: 'Speed:', style: { position: 'absolute', left: '12px', top: '87px' } }),
      bultDist, bultSpeed,
    ]);

    const panel3 = el('div', {
      className: 'win95-panel-double',
      style: { position: 'absolute', left: '276px', top: '144px', width: '101px', height: '125px' },
    }, [
      el('div', { text: 'SHIELDS:', style: { position: 'absolute', left: '20px', top: '4px' } }),
      destructo.node, repulsor.node,
    ]);

    const accept = () => {
      this.engine.applyCheats({
        engMax: engMax.value,
        wpnMax: wpnMax.value,
        shlMax: shlMax.value,
        engRate: engChg.value,
        wpnRate: wpnChg.value,
        shlRate: shlChg.value,
        frictionPct: friction.value,
        autoBrake: autoBrake.input.checked,
        recoilDampers: recoil.input.checked,
        mainGuns: mainGuns.value,
        sideGuns: sideGuns.input.checked,
        tailGun: tailGun.input.checked,
        bultDist: bultDist.value,
        bultSpeed: bultSpeed.value,
        destructoShield: destructo.input.checked,
        repulsorShield: repulsor.input.checked,
      });
      this.syncHud(true);
      this.closeModal();
    };

    const okBtn = makeBitBtn('ok', accept, { position: 'absolute', left: '104px', top: '316px' });
    const cancelBtn = makeBitBtn('cancel', () => this.closeModal(), { position: 'absolute', left: '220px', top: '316px' });

    const wrap = el('div', { style: { position: 'relative', width: '389px', height: '351px' } }, [
      panel5, panel4, panel1, panel2, panel3,
      el('div', {
        text: 'Note that these settings are unique per game.  If you start a new game they will return to their default values.',
        style: {
          position: 'absolute', left: '52px', top: '276px', width: '285px',
          fontWeight: '400', textAlign: 'center', lineHeight: '13px',
        },
      }),
      el('div', { className: 'win95-bevel-line', style: { left: '0', top: '308px', width: '389px' } }),
      okBtn, cancelBtn,
    ]);

    this.openModal('YAAC - Cheats', wrap, { width: 389, height: 351, onEnter: accept });
    okBtn.focus();
  }

  // 6. Save & Open Game dialogs (localStorage slots + 93-byte 1996 YSG1 binary .SAV export/import).
  showSaveDialog() {
    const defaultName = this.engine.currentSaveName || 'untitled.sav';
    const nameInput = el('input', {
      type: 'text', className: 'win95-edit', value: defaultName, maxlength: 40,
      'aria-label': 'File name',
      style: { width: '100%' },
    });
    const listBox = el('div', { className: 'win95-listbox', style: { height: '120px' } });

    const populate = () => {
      listBox.replaceChildren();
      const saves = this.storage.listSaves();
      if (saves.length === 0) {
        listBox.appendChild(el('div', { text: '(No saved games yet)', style: { padding: '6px', color: '#808080' } }));
        return;
      }
      for (const s of saves) {
        const row = el('div', {
          className: 'win95-list-row',
          onClick: () => {
            nameInput.value = s.name;
            for (const r of listBox.children) r.classList.remove('selected');
            row.classList.add('selected');
          },
        }, [
          el('span', { text: s.name }),
          el('span', { text: `W${s.wave} · ${s.score} pts · ${s.ships} ships` }),
        ]);
        listBox.appendChild(row);
      }
    };
    populate();

    const doSave = () => {
      const entry = this.storage.saveGame(nameInput.value, this.engine.exportSaveData());
      this.engine.currentSaveName = entry.name;
      this.engine.setStatus(`Saved ${entry.name}`);
      this.syncHud(true);
      this.closeModal();
    };

    const doExportFile = () => {
      const entry = this.storage.saveGame(nameInput.value, this.engine.exportSaveData());
      this.engine.currentSaveName = entry.name;
      const bytes = encodeYsg1Save(entry.data);
      const blob = new Blob([bytes], { type: 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const a = el('a', { href: url, download: entry.name });
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      this.syncHud(true);
      this.closeModal();
    };

    const wrap = el('div', { style: { padding: '10px', display: 'flex', flexDirection: 'column', gap: '8px', width: '340px' } }, [
      el('div', { text: 'File Name:' }),
      nameInput,
      el('div', { text: 'Saved Games (*.SAV):' }),
      listBox,
      el('div', { style: { display: 'flex', justifyContent: 'space-between', gap: '6px', marginTop: '4px' } }, [
        el('button', { type: 'button', className: 'win95-btn', text: 'Export .SAV', onClick: doExportFile }),
        el('div', { style: { display: 'flex', gap: '6px' } }, [
          makeBitBtn('ok', doSave),
          makeBitBtn('cancel', () => this.closeModal()),
        ]),
      ]),
    ]);

    this.openModal('Save As', wrap, { width: 340, onEnter: doSave });
    nameInput.focus();
    nameInput.select();
  }

  showOpenDialog() {
    let selected = this.storage.listSaves()[0]?.name || '';
    const nameInput = el('input', {
      type: 'text', className: 'win95-edit', value: selected || 'untitled.sav', maxlength: 40,
      'aria-label': 'File name', style: { width: '100%' },
    });
    const listBox = el('div', { className: 'win95-listbox', style: { height: '126px' } });
    const msgEl = el('div', { style: { color: '#800000', fontWeight: '400', minHeight: '13px' } });

    const doOpen = () => {
      const data = this.storage.loadGame(nameInput.value);
      if (!data) {
        msgEl.textContent = 'Select a saved game or import a .SAV file.';
        return;
      }
      const clean = normalizeSaveName(nameInput.value);
      this.closeModal();
      this.engine.loadSavedGame(data, clean);
      this.syncHud(true);
    };

    const populate = () => {
      listBox.replaceChildren();
      const saves = this.storage.listSaves();
      if (saves.length === 0) {
        listBox.appendChild(el('div', { text: '(No saved games in browser storage)', style: { padding: '6px', color: '#808080' } }));
        return;
      }
      for (const s of saves) {
        const row = el('div', {
          className: `win95-list-row${s.name === selected ? ' selected' : ''}`,
          onClick: () => {
            selected = s.name;
            nameInput.value = s.name;
            msgEl.textContent = '';
            populate();
          },
          onDblClick: () => {
            nameInput.value = s.name;
            doOpen();
          },
        }, [
          el('span', { text: s.name }),
          el('span', { text: `W${s.wave} · ${s.score} pts · ${s.ships} ships` }),
        ]);
        listBox.appendChild(row);
      }
    };
    populate();

    const doDelete = () => {
      if (!selected) return;
      this.storage.deleteGame(selected);
      selected = this.storage.listSaves()[0]?.name || '';
      nameInput.value = selected || 'untitled.sav';
      populate();
    };

    const doImport = () => {
      this._savImportCallback = (cleanName, data) => {
        this.storage.saveGame(cleanName, data);
        this.closeModal();
        this.engine.loadSavedGame(data, cleanName);
        this.syncHud(true);
      };
      this.savFileInput.click();
    };

    const wrap = el('div', { style: { padding: '10px', display: 'flex', flexDirection: 'column', gap: '6px', width: '356px' } }, [
      el('div', { text: 'File Name:' }),
      nameInput,
      el('div', { text: 'Saved Games (*.SAV):' }),
      listBox,
      msgEl,
      el('div', { style: { display: 'flex', justifyContent: 'space-between', gap: '6px' } }, [
        el('div', { style: { display: 'flex', gap: '6px' } }, [
          el('button', { type: 'button', className: 'win95-btn', text: 'Import .SAV...', onClick: doImport }),
          el('button', { type: 'button', className: 'win95-btn', style: { minWidth: '58px' }, text: 'Delete', onClick: doDelete }),
        ]),
        el('div', { style: { display: 'flex', gap: '6px' } }, [
          makeBitBtn('ok', doOpen),
          makeBitBtn('cancel', () => this.closeModal()),
        ]),
      ]),
    ]);

    this.openModal('YAAC - Open Game', wrap, { width: 356, onEnter: doOpen });
    nameInput.focus();
  }

  // 7. TKeyboardDialog (interactive editor for YAAC.INI [Keyboard] bindings).
  showKeyboardDialog() {
    const draft = { ...this.engine.config.keys };
    const fields = [
      ['spinCCW', 'Rotate CCW:'],
      ['spinCW',  'Rotate CW:'],
      ['thrust',  'Thrust:'],
      ['fire',    'Fire Weapons:'],
      ['shield',  'Shields:'],
      ['hyper',   'Hyperspace:'],
    ];
    const buttons = {};
    const hint = el('div', {
      text: 'Click a key button, then press the new key (Esc cancels).',
      style: { fontWeight: '400', minHeight: '14px' },
    });

    const refresh = () => {
      for (const [key] of fields) {
        buttons[key].textContent = formatKeyCode(draft[key]);
      }
    };

    const startCapture = (field, label) => {
      refresh();
      buttons[field].textContent = '[Press key...]';
      hint.textContent = `Press key for ${label.replace(':', '')} (Esc to cancel)`;
      this._keyCaptureHandler = (kc) => {
        this._keyCaptureHandler = null;
        if (kc && kc !== 27 && kc !== 112 && kc !== 114) {
          draft[field] = kc;
        }
        hint.textContent = 'Click a key button, then press the new key (Esc cancels).';
        refresh();
      };
    };

    const rows = fields.map(([field, label]) => {
      const btn = el('button', {
        type: 'button',
        className: 'win95-btn',
        'data-key-field': field,
        style: { width: '110px', height: '23px' },
        text: formatKeyCode(draft[field]),
        onClick: () => startCapture(field, label),
      });
      buttons[field] = btn;
      return el('div', { style: { display: 'flex', alignItems: 'center', justifyContent: 'space-between' } }, [
        el('span', { text: label }),
        btn,
      ]);
    });

    const resetDefaults = () => {
      this._keyCaptureHandler = null;
      Object.assign(draft, DEFAULT_CONFIG.keys);
      refresh();
    };

    const accept = () => {
      this._keyCaptureHandler = null;
      this.engine.config.keys = { ...draft };
      this.persistAll();
      if (!this.engine.isInActiveGame()) {
        this.engine.setStatus(formatKeysStatusMessage(this.engine.config.keys), true);
        this.syncHud(true);
      }
      this.closeModal();
    };

    const wrap = el('div', { style: { padding: '10px 12px', display: 'flex', flexDirection: 'column', gap: '7px', width: '296px' } }, [
      ...rows,
      hint,
      el('div', { style: { display: 'flex', justifyContent: 'space-between', gap: '6px', marginTop: '2px' } }, [
        el('button', { type: 'button', className: 'win95-btn', text: 'Defaults', onClick: resetDefaults }),
        makeBitBtn('ok', accept),
        makeBitBtn('cancel', () => this.closeModal()),
      ]),
    ]);

    this.openModal('YAAC - Keyboard', wrap, { width: 296, onEnter: accept });
  }

  // 8. YAAC.HLP WinHelp viewer (Help -> Contents / F1).
  showHelpDialog(initialTopic = 'contents') {
    const content = el('div', { className: 'winhelp-content' });
    const tabs = el('div', { className: 'winhelp-tabs' });
    const tabBtns = new Map();

    const renderTopic = (id) => {
      const topic = HELP_TOPICS.find((t) => t.id === id) || HELP_TOPICS[0];
      for (const [tid, btn] of tabBtns.entries()) {
        btn.classList.toggle('active', tid === topic.id);
      }
      content.replaceChildren();
      for (const sec of topic.sections) {
        content.appendChild(el('h3', { text: sec.heading }));
        for (const p of sec.body) {
          content.appendChild(el('p', { text: p }));
        }
        if (sec.links) {
          for (const lid of sec.links) {
            const target = HELP_TOPICS.find((t) => t.id === lid);
            if (target) {
              content.appendChild(el('button', {
                type: 'button',
                className: 'winhelp-link',
                text: `▸ ${target.title}`,
                onClick: () => renderTopic(lid),
              }));
            }
          }
        }
      }
      content.scrollTop = 0;
    };

    for (const t of HELP_TOPICS) {
      const btn = el('button', {
        type: 'button',
        className: 'win95-btn winhelp-tab',
        text: t.title,
        onClick: () => renderTopic(t.id),
      });
      tabBtns.set(t.id, btn);
      tabs.appendChild(btn);
    }

    const closeBtn = makeBitBtn('ok', () => this.closeModal());
    const wrap = el('div', { className: 'winhelp-wrap' }, [
      tabs,
      content,
      el('div', { style: { display: 'flex', justifyContent: 'flex-end' } }, [closeBtn]),
    ]);

    renderTopic(initialTopic);
    this.openModal('YAAC Help', wrap, { onEnter: () => this.closeModal() });
    closeBtn.focus();
  }

  setGpuEasyHook(hook) {
    this._gpuEasyHook = hook || null;
  }

  // Present 500x400 indexed framebuffer + synchronize RightPanel & BottomPanel HUD.
  render(forceHud = false) {
    if (this._gpuEasyHook?.active) {
      if (this.particleCanvas && !this.particleCanvas.hidden) {
        this.particleCanvas.hidden = true;
      }
      this._gpuEasyHook.renderFrame();
      if (forceHud) this.syncHud(true);
      return;
    }
    if (this.glPresenter?.active) {
      this.glPresenter.present(this.engine.fb, this.engine.fadeLevel);
    } else if (this.ctx && this.imageData) {
      if (
        this.imageData32 &&
        !this.imageData32.buffer.detached &&
        this.imageData32.buffer === this.imageData.data.buffer &&
        typeof this.engine.presentFrameTo === 'function' &&
        !Object.hasOwn(this.engine, 'getFrameRgba')
      ) {
        this.engine.presentFrameTo(this.imageData32);
      } else {
        const rgba = this.engine.getFrameRgba();
        this.imageData.data.set(rgba);
      }
      this.ctx.putImageData(this.imageData, 0, 0);
    }
    if (this.particleOverlay?.active) {
      const showParticles =
        this.engine.state === GameState.PLAYING ||
        this.engine.state === GameState.PAUSED ||
        this.engine.state === GameState.NEXT_WAVE ||
        this.engine.state === GameState.RESPAWN;
      this.particleOverlay.render(this.engine.fadeLevel, this.engine.config, showParticles);
    } else if (this.particleCanvas && !this.particleCanvas.hidden) {
      this.particleCanvas.hidden = true;
    }
    this.syncHud(forceHud);
  }

  syncHud(force = false) {
    const e = this.engine;
    const c = this._hudCache;
    const caption = e.currentSaveName ? `\u00a0Y.A.A.C. - ${e.currentSaveName}` : '\u00a0Y.A.A.C.';
    if (caption !== c.caption) {
      c.caption = caption;
      this.captionEl.textContent = caption;
      document.title = e.currentSaveName ? `Y.A.A.C. - ${e.currentSaveName}` : 'Y.A.A.C.';
    }

    if (!force && !e.config.drawStatus && e.isInActiveGame()) return;

    const rockCount = e._rockPool ? e._rockPool.length : (e.rocks?.length || 0);
    const tNow = typeof this._now === 'function'
      ? Number(this._now())
      : (typeof globalThis.performance?.now === 'function' ? globalThis.performance.now() : Date.now());
    if (!force && e.state === GameState.PLAYING && rockCount >= 100_000) {
      const critical = e.wave !== c.wave || (e.score === 0 && c.score !== 0) || e.state !== c.state;
      if (!critical && this._lastDenseHudMs >= 0 && Number.isFinite(tNow) && (tNow - this._lastDenseHudMs) < 67) {
        return;
      }
    }
    if (Number.isFinite(tNow)) this._lastDenseHudMs = tNow;
    c.state = e.state;

    if (force || e.score !== c.score) {
      c.score = e.score;
      this.scorePanel.textContent = String(e.score);
    }
    if (force || e.ships !== c.ships) {
      c.ships = e.ships;
      this.shipsPanel.textContent = String(e.ships);
    }
    if (force || e.wave !== c.wave) {
      c.wave = e.wave;
      this.wavePanel.textContent = String(e.wave);
    }
    if (force || e.engCur !== c.eng) {
      c.eng = e.engCur;
      this.enginesFill.style.height = `${e.engCur}%`;
      this.enginesGauge.setAttribute('aria-valuenow', String(e.engCur));
    }
    if (force || e.wpnCur !== c.wpn) {
      c.wpn = e.wpnCur;
      this.weaponsFill.style.height = `${e.wpnCur}%`;
      this.weaponsGauge.setAttribute('aria-valuenow', String(e.wpnCur));
    }
    if (force || e.shlCur !== c.shl) {
      c.shl = e.shlCur;
      this.shieldsFill.style.height = `${e.shlCur}%`;
      this.shieldsGauge.setAttribute('aria-valuenow', String(e.shlCur));
    }
    const displayMsg =
      e.state === GameState.PAUSED
        ? 'GAME PAUSED  (Press any key or click playfield to continue)'
        : e.statusMessage;
    if (force || displayMsg !== c.msg) {
      c.msg = displayMsg;
      this.messagePanel.textContent = displayMsg;
    }
  }

  isMenuOpen() {
    return this._openMenuName !== null;
  }
}
