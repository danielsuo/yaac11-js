// Safe-fallback localStorage persistence mirroring 1996 YAAC.INI sections
// ([Music/Sound], [Options], [Keyboard], [HighScores], [Registration], [Window])
// plus multi-slot saved games and binary-compatible 1996 YSG1/YSG! .SAV codec.

import {
  DEFAULT_CONFIG,
  DEFAULT_HIGH_SCORES,
  DEFAULTS,
} from './constants.js';

export const INI_STORAGE_KEY = 'yaac11.ini.v1';
export const SAVES_STORAGE_KEY = 'yaac11.saves.v1';
const MAX_SAVE_SLOTS = 24;

function clampInt(v, min, max, fallback) {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  const r = Math.trunc(n);
  return r < min ? min : r > max ? max : r;
}

function asBool(v, fallback) {
  return typeof v === 'boolean' ? v : fallback;
}

export function sanitizeConfig(raw) {
  const src = raw && typeof raw === 'object' ? raw : {};
  const rk = src.keys && typeof src.keys === 'object' ? src.keys : {};
  const dk = DEFAULT_CONFIG.keys;
  return {
    sound: asBool(src.sound, DEFAULT_CONFIG.sound),
    soundVolume: clampInt(src.soundVolume, 0, 255, DEFAULT_CONFIG.soundVolume),
    music: asBool(src.music, DEFAULT_CONFIG.music),
    musicVolume: clampInt(src.musicVolume, 0, 255, DEFAULT_CONFIG.musicVolume),
    volumeControl: asBool(src.volumeControl, DEFAULT_CONFIG.volumeControl),
    drawThrust: asBool(src.drawThrust, DEFAULT_CONFIG.drawThrust),
    drawFireball: asBool(src.drawFireball, DEFAULT_CONFIG.drawFireball),
    drawShrapnel: asBool(src.drawShrapnel, DEFAULT_CONFIG.drawShrapnel),
    drawStatus: asBool(src.drawStatus, DEFAULT_CONFIG.drawStatus),
    drawStarfield: asBool(src.drawStarfield, DEFAULT_CONFIG.drawStarfield),
    halfSize: asBool(src.halfSize, DEFAULT_CONFIG.halfSize),
    keys: {
      spinCCW: clampInt(rk.spinCCW, 8, 255, dk.spinCCW),
      spinCW: clampInt(rk.spinCW, 8, 255, dk.spinCW),
      thrust: clampInt(rk.thrust, 8, 255, dk.thrust),
      fire: clampInt(rk.fire, 8, 255, dk.fire),
      shield: clampInt(rk.shield, 8, 255, dk.shield),
      hyper: clampInt(rk.hyper, 8, 255, dk.hyper),
    },
    magicWord:
      typeof src.magicWord === 'string' && src.magicWord.length <= 16
        ? src.magicWord
        : DEFAULT_CONFIG.magicWord,
  };
}

export function sanitizeHighScores(raw) {
  if (!Array.isArray(raw) || raw.length !== 4) {
    return DEFAULT_HIGH_SCORES.map((e) => ({ ...e }));
  }
  return raw.map((item, idx) => {
    const def = DEFAULT_HIGH_SCORES[idx];
    if (!item || typeof item !== 'object') return { ...def };
    const name = typeof item.name === 'string' ? item.name.slice(0, 16) : def.name;
    const score = clampInt(item.score, 0, DEFAULTS.maxScore, def.score);
    const wave = clampInt(item.wave, 1, 9999, def.wave);
    return { name, score, wave };
  });
}

// Safe localStorage wrapper with in-memory fallback when storage is blocked or throws.
export class YaacStorage {
  constructor(backingStore = undefined) {
    this._mem = new Map();
    if (backingStore !== undefined) {
      this._store = backingStore;
    } else {
      try {
        this._store = typeof globalThis.localStorage !== 'undefined' ? globalThis.localStorage : null;
      } catch {
        this._store = null;
      }
    }
  }

  _get(key) {
    if (this._store) {
      try {
        const val = this._store.getItem(key);
        if (val !== null) return val;
      } catch {
        // Fall through to in-memory map.
      }
    }
    return this._mem.has(key) ? this._mem.get(key) : null;
  }

  _set(key, value) {
    this._mem.set(key, value);
    if (this._store) {
      try {
        this._store.setItem(key, value);
        return true;
      } catch {
        return false;
      }
    }
    return false;
  }

  loadIni() {
    const raw = this._get(INI_STORAGE_KEY);
    if (!raw) {
      return {
        config: sanitizeConfig(null),
        highScores: sanitizeHighScores(null),
      };
    }
    try {
      const parsed = JSON.parse(raw);
      return {
        config: sanitizeConfig(parsed?.config),
        highScores: sanitizeHighScores(parsed?.highScores),
      };
    } catch {
      return {
        config: sanitizeConfig(null),
        highScores: sanitizeHighScores(null),
      };
    }
  }

  saveIni(config, highScores) {
    const payload = {
      version: '1.1',
      config: sanitizeConfig(config),
      highScores: sanitizeHighScores(highScores),
    };
    return this._set(INI_STORAGE_KEY, JSON.stringify(payload));
  }

  listSaves() {
    const raw = this._get(SAVES_STORAGE_KEY);
    if (!raw) return [];
    try {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((s) => s && typeof s.name === 'string' && s.data && typeof s.data === 'object')
        .slice(0, MAX_SAVE_SLOTS);
    } catch {
      return [];
    }
  }

  saveGame(name, saveData) {
    const cleanName = normalizeSaveName(name);
    const saves = this.listSaves().filter((s) => s.name.toLowerCase() !== cleanName.toLowerCase());
    const entry = {
      name: cleanName,
      savedAt: new Date().toISOString(),
      wave: clampInt(saveData.wave, 1, 9999, 1),
      score: clampInt(saveData.score, 0, DEFAULTS.maxScore, 0),
      ships: clampInt(saveData.ships, 0, 9999, 3),
      data: sanitizeSaveData(saveData),
    };
    saves.unshift(entry);
    this._set(SAVES_STORAGE_KEY, JSON.stringify(saves.slice(0, MAX_SAVE_SLOTS)));
    return entry;
  }

  loadGame(name) {
    const target = normalizeSaveName(name).toLowerCase();
    const found = this.listSaves().find((s) => s.name.toLowerCase() === target);
    return found ? sanitizeSaveData(found.data) : null;
  }

  deleteGame(name) {
    const target = normalizeSaveName(name).toLowerCase();
    const saves = this.listSaves().filter((s) => s.name.toLowerCase() !== target);
    this._set(SAVES_STORAGE_KEY, JSON.stringify(saves));
  }
}

export function normalizeSaveName(name) {
  let clean = String(name || 'untitled.sav').trim().replace(/[\\/]/g, '');
  if (!clean) clean = 'untitled.sav';
  if (!/\.sav$/i.test(clean)) clean += '.sav';
  return clean.slice(0, 40);
}

export function sanitizeSaveData(raw) {
  const s = raw && typeof raw === 'object' ? raw : {};
  const engMax = clampInt(s.engMax, 1, 100, DEFAULTS.energyMax);
  const wpnMax = clampInt(s.wpnMax, 1, 100, DEFAULTS.energyMax);
  const shlMax = clampInt(s.shlMax, 1, 100, DEFAULTS.energyMax);
  const fric = Number(s.friction);
  const friction = Number.isFinite(fric) ? Math.max(0, Math.min(0.5, fric)) : DEFAULTS.friction;
  return {
    wave: clampInt(s.wave, 1, 9999, 1),
    score: clampInt(s.score, 0, DEFAULTS.maxScore, 0),
    ships: clampInt(s.ships, 0, 9999, DEFAULTS.ships),
    engMax,
    wpnMax,
    shlMax,
    engCur: clampInt(s.engCur, 0, engMax, engMax),
    wpnCur: clampInt(s.wpnCur, 0, wpnMax, wpnMax),
    shlCur: clampInt(s.shlCur, 0, shlMax, shlMax),
    engRate: clampInt(s.engRate, 1, 9, DEFAULTS.energyRate),
    wpnRate: clampInt(s.wpnRate, 1, 9, DEFAULTS.energyRate),
    shlRate: clampInt(s.shlRate, 1, 9, DEFAULTS.energyRate),
    bultDist: clampInt(s.bultDist, 5, 50, DEFAULTS.bultDist),
    bultSpeed: clampInt(s.bultSpeed, 4, 12, DEFAULTS.bultSpeed),
    friction,
    autoBrake: asBool(s.autoBrake, DEFAULTS.autoBrake),
    mainGuns: clampInt(s.mainGuns, 1, 3, DEFAULTS.mainGuns),
    recoilOn: asBool(s.recoilOn, DEFAULTS.recoilOn),
    destructoShield: asBool(s.destructoShield, DEFAULTS.destructoShield),
    turboRemaining: clampInt(s.turboRemaining, 0, DEFAULTS.turboDuration, 0),
    sideGuns: asBool(s.sideGuns, DEFAULTS.sideGuns),
    tailGun: asBool(s.tailGun, DEFAULTS.tailGun),
    repulsorShield: asBool(s.repulsorShield, DEFAULTS.repulsorShield),
  };
}

// Turbo Pascal 6-byte Real48 codec for 100% binary compatibility with 1996 YSG1/YSG! .SAV files.
function encodeReal48(value) {
  const out = new Uint8Array(6);
  if (!Number.isFinite(value) || value === 0) return out;
  const neg = value < 0;
  const abs = Math.abs(value);
  const exp = Math.floor(Math.log2(abs));
  const biased = exp + 129;
  if (biased <= 0) return out;
  if (biased >= 255) {
    out[0] = 255;
    return out;
  }
  const frac = abs / Math.pow(2, exp) - 1; // [0, 1)
  const mant = Math.round(frac * Math.pow(2, 39));
  out[0] = biased & 0xff;
  let rem = mant;
  for (let i = 1; i <= 5; i++) {
    out[i] = rem & 0xff;
    rem = Math.floor(rem / 256);
  }
  out[5] = (out[5] & 0x7f) | (neg ? 0x80 : 0);
  return out;
}

function decodeReal48(bytes, offset) {
  const exp = bytes[offset];
  if (exp === 0) return 0;
  const neg = (bytes[offset + 5] & 0x80) !== 0;
  let mant = bytes[offset + 5] & 0x7f;
  for (let i = 4; i >= 1; i--) {
    mant = mant * 256 + bytes[offset + i];
  }
  const val = (1 + mant / Math.pow(2, 39)) * Math.pow(2, exp - 129);
  return neg ? -val : val;
}

// Encode exact 93-byte (0x5d) 1996 YAAC v1.1 'YSG1' .SAV file (seg3:30e0..31c0).
export function encodeYsg1Save(saveData) {
  const s = sanitizeSaveData(saveData);
  const buf = new Uint8Array(0x5d);
  const view = new DataView(buf.buffer);
  // 0x00..0x04: ShortString[4] = 'YSG1'
  buf[0] = 4;
  buf[1] = 0x59; // 'Y'
  buf[2] = 0x53; // 'S'
  buf[3] = 0x47; // 'G'
  buf[4] = 0x31; // '1'
  view.setInt16(0x05, s.wave, true);
  view.setInt32(0x07, s.score, true);
  view.setInt16(0x0b, s.ships, true);
  // 0x0d..0x18: ds:2b1e..2b29 (EngMax, WpnMax, ShlMax, EngCur, WpnCur, ShlCur)
  view.setInt16(0x0d, s.engMax, true);
  view.setInt16(0x0f, s.wpnMax, true);
  view.setInt16(0x11, s.shlMax, true);
  view.setInt16(0x13, s.engCur, true);
  view.setInt16(0x15, s.wpnCur, true);
  view.setInt16(0x17, s.shlCur, true);
  // 0x19..0x5c: ds:2ada..2b1d (0x44 bytes equipment & physics record)
  const base = 0x19;
  view.setInt16(base + 0x00, s.bultDist, true);                 // 2ada
  view.setInt16(base + 0x02, s.bultSpeed, true);                // 2adc
  buf.set(encodeReal48(5.0), base + 0x04);                      // 2ade
  buf.set(encodeReal48(s.friction), base + 0x0a);               // 2ae4
  buf[base + 0x10] = s.autoBrake ? 1 : 0;                       // 2aea
  view.setInt16(base + 0x11, s.mainGuns, true);                 // 2aeb
  buf[base + 0x15] = s.recoilOn ? 1 : 0;                        // 2aef
  buf[base + 0x16] = s.destructoShield ? 1 : 0;                 // 2af0
  buf[base + 0x17] = s.turboRemaining > 0 ? 1 : 0;              // 2af1
  view.setInt32(base + 0x18, s.turboRemaining, true);           // 2af2
  view.setInt16(base + 0x1c, s.engRate, true);                  // 2af6
  view.setInt16(base + 0x1e, s.wpnRate, true);                  // 2af8
  view.setInt16(base + 0x20, s.shlRate, true);                  // 2afa
  buf[base + 0x22] = s.sideGuns ? 1 : 0;                        // 2afc
  buf[base + 0x23] = s.tailGun ? 1 : 0;                         // 2afd
  buf[base + 0x24] = s.repulsorShield ? 1 : 0;                  // 2afe
  return buf;
}

// Decode either a 1996 YAAC v1.1 'YSG1' (93 B) / v1.0 'YSG!' (59 B) binary .SAV or JSON save.
export function decodeSaveFile(buffer) {
  const raw = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  let bytes = raw;
  const header =
    bytes.length >= 5 && bytes[0] === 4
      ? String.fromCharCode(bytes[1], bytes[2], bytes[3], bytes[4])
      : '';

  // Support v1.0 59-byte 'YSG!' upgrade path (seg3:3026..3065): v1.1 fields default cleanly.
  const isV10 = header === 'YSG!' && bytes.length === 0x3b;
  if (isV10) {
    bytes = new Uint8Array(0x5d);
    bytes.set(raw.subarray(0, 0x35));
    bytes[4] = 0x31; // '1'
    const up = new DataView(bytes.buffer);
    up.setInt16(0x19 + 0x1c, 1, true); // engRate = 1
    up.setInt16(0x19 + 0x1e, 1, true); // wpnRate = 1
    up.setInt16(0x19 + 0x20, 1, true); // shlRate = 1
  } else if (header !== 'YSG1' || bytes.length !== 0x5d) {
    // Also accept JSON save if provided.
    const text = new TextDecoder('utf-8', { fatal: false }).decode(raw).trim();
    if (text.startsWith('{')) {
      const parsed = JSON.parse(text);
      return sanitizeSaveData(parsed.data || parsed);
    }
    throw new Error('Invalid YAAC .SAV file (expected 93-byte YSG1 or 59-byte YSG! header)');
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const base = 0x19;
  const turboOn = bytes[base + 0x17] !== 0;
  const turboVal = view.getInt32(base + 0x18, true);
  return sanitizeSaveData({
    wave: view.getInt16(0x05, true),
    score: view.getInt32(0x07, true),
    ships: view.getInt16(0x0b, true),
    engMax: view.getInt16(0x0d, true),
    wpnMax: view.getInt16(0x0f, true),
    shlMax: view.getInt16(0x11, true),
    engCur: view.getInt16(0x13, true),
    wpnCur: view.getInt16(0x15, true),
    shlCur: view.getInt16(0x17, true),
    bultDist: view.getInt16(base + 0x00, true),
    bultSpeed: view.getInt16(base + 0x02, true),
    friction: decodeReal48(bytes, base + 0x0a),
    autoBrake: bytes[base + 0x10] !== 0,
    mainGuns: view.getInt16(base + 0x11, true),
    recoilOn: bytes[base + 0x15] !== 0,
    destructoShield: bytes[base + 0x16] !== 0,
    turboRemaining: turboOn ? Math.max(1, Math.min(DEFAULTS.turboDuration, turboVal)) : 0,
    engRate: view.getInt16(base + 0x1c, true),
    wpnRate: view.getInt16(base + 0x1e, true),
    shlRate: view.getInt16(base + 0x20, true),
    sideGuns: bytes[base + 0x22] !== 0,
    tailGun: bytes[base + 0x23] !== 0,
    repulsorShield: bytes[base + 0x24] !== 0,
  });
}
