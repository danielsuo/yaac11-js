// Exact reverse-engineered constants from 1996 David Bollinger Y.A.A.C. v1.1
// (YAAC.EXE 16-bit Borland Delphi 1 NE binary, seg1..seg4 + seg16 + DFMs).

export const VIRTUAL_WIDTH = 500;   // seg1:0b89 (ds:2616 = 0x1f4)
export const VIRTUAL_HEIGHT = 400;  // seg1:0b8f (ds:2618 = 0x190)
export const HALF_WIDTH = 250;      // seg1:176f (0xfa)
export const HALF_HEIGHT = 200;     // seg1:1789 (0xc8)
export const RIGHT_PANEL_WIDTH = 116;  // TGameForm.RightPanel.Width
export const BOTTOM_PANEL_HEIGHT = 33; // TGameForm.BottomPanel.Height
export const ASPECT_RATIO = VIRTUAL_WIDTH / VIRTUAL_HEIGHT; // 5:4 = 1.25

export const TICK_MS = 55;          // TGameForm.GameTimer.Interval = 55 (18.18 Hz)
export const DIR_COUNT = 32;        // 32 discrete angles (11.25 deg/step, CCW from +X)
export const STAR_COUNT = 100;      // seg2:38a6 (100 depth-parallax stars)
export const ROCKSET_COUNT = 8;     // ROCKSET0.DAT .. ROCKSET7.DAT
export const FADE_STEPS = 64;       // 64-step palette & MIDI volume fade

// 1-indexed 32-entry CCW polar lookup tables (ds:022e cos, ds:016e sin).
// dir = 1 -> 0 deg (RIGHT), dir = 9 -> 90 deg (UP), dir = 17 -> 180 deg (LEFT), dir = 25 -> 270 deg (DOWN).
export const COS32 = new Float64Array(DIR_COUNT + 1);
export const SIN32 = new Float64Array(DIR_COUNT + 1);
for (let i = 1; i <= DIR_COUNT; i++) {
  const theta = ((i - 1) * 2 * Math.PI) / DIR_COUNT;
  COS32[i] = Math.cos(theta);
  SIN32[i] = Math.sin(theta);
}

export function wrapDir(d) {
  let r = ((d - 1) % DIR_COUNT);
  if (r < 0) r += DIR_COUNT;
  return r + 1;
}

// Explicit FSM states matching seg1:2b6d..2d0e (states 0..16).
export const GameState = Object.freeze({
  BOOT: 'boot',
  TITLE_FADE_IN: 'title_fade_in',
  TITLE: 'title',
  START_NEW_FADE_OUT: 'start_new_fade_out',
  START_NEW_FADE_IN: 'start_new_fade_in',
  LOAD_FADE_OUT: 'load_fade_out',
  LOAD_FADE_IN: 'load_fade_in',
  PLAYING: 'playing',
  PAUSED: 'paused',
  RESPAWN: 'respawn',
  NEXT_WAVE: 'next_wave',
  GAME_OVER_FADE_OUT: 'game_over_fade_out',
  GAME_OVER_HISCORE: 'game_over_hiscore',
});

// Ship & gameplay defaults (seg1:36ea..373e, seg3:36cf..3740).
export const DEFAULTS = Object.freeze({
  ships: 3,
  wave: 1,
  energyMax: 50,        // EngMax = WpnMax = ShlMax = 50 (clamped 1..100)
  energyRate: 1,        // EngRate = WpnRate = ShlRate = 1/tick
  energyCap: 100,       // TGauge.MaxValue = 100
  powerUpStep: 5,       // +5 Max on PowerUp bonus
  thrustCost: 3,        // EngCur >= 3 required & subtracted per thrust tick
  fireCost: 6,          // WpnCur >= 6 required & subtracted per volley
  shieldCost: 3,        // ShlCur >= 3 required & subtracted per shield tick
  bultDist: 20,         // ticks (0x14)
  bultSpeed: 8,         // px/tick (0x08)
  friction: 0.05,       // real48 0.05 (5 in Cheats FrictionEdit 0..50)
  frictionStep: 0.01,   // seg3:376e
  frictionMin: 0.01,    // seg3:38ee (decreases only while > 0.01)
  frictionMax: 0.10,    // seg3:378a (increases only while < 0.10)
  mainGuns: 1,          // 1..3
  sideGuns: false,
  tailGun: false,
  autoBrake: false,
  recoilOn: true,       // true = Recoil Dampers Disabled (ship experiences recoil)
  destructoShield: false,
  repulsorShield: false,
  turboDuration: 300,   // 0x12c ticks (~16.5s)
  respawnBlinkTicks: 40,// 0x28 ticks (~2.2s blink + invulnerability)
  shipSpawnX: 250,      // center X -> left 234
  shipSpawnY: 200,      // center Y -> bottom 216
  shipRadius: 15,
  shipSize: 32,
  shipDeathShrapnel: 128,
  alienRadius: 15,
  alienSize: 32,
  alienHp: 100,
  alienBulletSpeed: 8,
  alienBulletLife: 16,  // 0x10 ticks
  alienMineSpeed: 2,
  alienMineLife: 64,    // 0x40 ticks
  alienShrapnel: 12,
  bulletRadius: 3,
  bulletSize: 8,
  bonusRadius: 11,
  bonusSize: 24,
  bonusBaseLife: 100,   // max(10, 100 - wave) ticks
  bonusMinLife: 10,
  extraShipOdds: 50,    // 1 in 50 on any bonus pickup (seg3:385b/3bdb/3e69)
  fireballSize: 24,
  fireballFrames: 12,
  particleSize: 2,
  particleFrames: 16,
  shrapnelSlowSpeed: 6,
  shrapnelFastSpeed: 12,
  maxScore: 9999999,    // 0x0098967f
});

// Rock tiers: size -> { radius, score, shrapnel } (seg2:21cf..2928).
export const ROCK_TIERS = Object.freeze({
  64: Object.freeze({ size: 64, radius: 28, mass: 28, score: 25,  shrapnel: 32 }),
  48: Object.freeze({ size: 48, radius: 21, mass: 21, score: 75,  shrapnel: 24 }),
  32: Object.freeze({ size: 32, radius: 14, mass: 14, score: 150, shrapnel: 16 }),
  24: Object.freeze({ size: 24, radius: 11, mass: 11, score: 250, shrapnel: 12 }),
});

export const ROCK_SIZES = Object.freeze([64, 48, 32, 24]);

// Badguy types (seg2:3593..3733, seg3:204c..2aa8).
export const AlienKind = Object.freeze({
  WIMPY: 1, // ALIESET1.DAT, 1000 pts
  HEFTY: 2, // ALIESET2.DAT, 2000 pts
  MINER: 3, // ALIESET3.DAT, 1500 pts
});

export const ALIEN_SCORES = Object.freeze({
  [AlienKind.WIMPY]: 1000,
  [AlienKind.HEFTY]: 2000,
  [AlienKind.MINER]: 1500,
});

// Bonus categories (seg2:3734, seg3:1452..146b).
export const BonusKind = Object.freeze({
  ENGINE: 0, // Red (BONUSET frames 0,1)
  WEAPON: 1, // Green (BONUSET frames 2,3)
  SHIELD: 2, // Blue (BONUSET frames 4,5)
});

// Exact initial/title message (TGameForm.MessagePanel.Caption & seg1:2b4a).
export const DEFAULT_STATUS_MESSAGE =
  'KEYS:    Left=spin CCW    Up=thrust     Right=spin CW    Space=fire   Shift=Shield   H=Hyperspace';

// Default top-4 high scores (ds:039b, seg4:22e0..2460).
export const DEFAULT_HIGH_SCORES = Object.freeze([
  Object.freeze({ name: 'Anteater',     score: 40000, wave: 20 }),
  Object.freeze({ name: 'Kangaroo',     score: 30000, wave: 15 }),
  Object.freeze({ name: '3 Toed Sloth', score: 20000, wave: 10 }),
  Object.freeze({ name: 'Pollywog',     score: 10000, wave: 5  }),
]);

// Default YAAC.INI configuration (seg4:2107..22d0).
export const DEFAULT_CONFIG = Object.freeze({
  sound: true,
  soundVolume: 128,       // 0..255
  music: true,
  musicVolume: 128,       // 0..255
  volumeControl: true,    // Use Transitions (fade MIDI volume in/out)
  drawThrust: true,
  drawFireball: true,
  drawShrapnel: true,
  drawStatus: true,
  drawStarfield: true,
  halfSize: false,
  keys: Object.freeze({
    spinCCW: 37,  // VK_LEFT
    spinCW: 39,   // VK_RIGHT
    thrust: 38,   // VK_UP
    fire: 32,     // VK_SPACE
    shield: 16,   // VK_SHIFT
    hyper: 72,    // 'H'
  }),
  magicWord: 'UNREGISTERED',
});

// All 10 original .WAV sound effect identifiers.
export const SFX_NAMES = Object.freeze([
  'alarm',
  'bonus',
  'death',
  'endwave',
  'explode',
  'hiscore',
  'hyper',
  'newgame',
  'shoot',
  'thrust',
]);

// Exact 1996 12-character shareware Magic Word validator (seg4:2b95..2d81):
// s[0..6] = 7 ASCII chars, s[7..11] = 5 decimal digits matching weighted sum mod 100000.
const MAGIC_WEIGHTS = Object.freeze([0x2213, 0x039e, 0x0255, 0x0529, 0x0017, 0x0007, 0x0147]);

export function validateMagicWord(word) {
  if (typeof word !== 'string' || word.length !== 12) return false;
  let digits = 0;
  for (let i = 7; i < 12; i++) {
    const d = word.charCodeAt(i) - 48;
    if (d < 0 || d > 9) return false;
    digits = digits * 10 + d;
  }
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    const ch = word.charCodeAt(i);
    if (ch > 255) return false;
    sum += ch * MAGIC_WEIGHTS[i];
  }
  while (sum > 99999) sum -= 100000;
  return digits === sum;
}

// Human-readable Win32 VK name formatter for status bar and Keyboard dialog.
const VK_LABELS = Object.freeze({
  8: 'Bksp', 9: 'Tab', 13: 'Enter', 16: 'Shift', 17: 'Ctrl', 18: 'Alt',
  20: 'CapsLock', 32: 'Space', 33: 'PgUp', 34: 'PgDn', 35: 'End', 36: 'Home',
  37: 'Left', 38: 'Up', 39: 'Right', 40: 'Down', 45: 'Ins', 46: 'Del',
  96: 'Num0', 97: 'Num1', 98: 'Num2', 99: 'Num3', 100: 'Num4',
  101: 'Num5', 102: 'Num6', 103: 'Num7', 104: 'Num8', 105: 'Num9',
  106: 'Num*', 107: 'Num+', 109: 'Num-', 110: 'Num.', 111: 'Num/',
  186: ';', 187: '=', 188: ',', 189: '-', 190: '.', 191: '/', 192: '`',
  219: '[', 220: '\\', 221: ']', 222: "'",
});

export function formatKeyCode(vk) {
  if (VK_LABELS[vk]) return VK_LABELS[vk];
  if ((vk >= 48 && vk <= 57) || (vk >= 65 && vk <= 90)) return String.fromCharCode(vk);
  if (vk >= 112 && vk <= 123) return `F${vk - 111}`;
  return `Key${vk}`;
}

export function formatKeysStatusMessage(keys) {
  const def = DEFAULT_CONFIG.keys;
  if (
    keys.spinCCW === def.spinCCW &&
    keys.thrust === def.thrust &&
    keys.spinCW === def.spinCW &&
    keys.fire === def.fire &&
    keys.shield === def.shield &&
    keys.hyper === def.hyper
  ) {
    return DEFAULT_STATUS_MESSAGE;
  }
  return (
    `KEYS:    ${formatKeyCode(keys.spinCCW)}=spin CCW    ` +
    `${formatKeyCode(keys.thrust)}=thrust     ` +
    `${formatKeyCode(keys.spinCW)}=spin CW    ` +
    `${formatKeyCode(keys.fire)}=fire   ` +
    `${formatKeyCode(keys.shield)}=Shield   ` +
    `${formatKeyCode(keys.hyper)}=Hyperspace`
  );
}
