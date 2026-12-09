/*
 * Central mod registry for Y.A.A.C. v1.1 (1996 David Bollinger) JS.
 *
 * Keeps the stock 1996 Y.A.A.C. v1.1 engine and Win95 UI under src/ 100% pure
 * while layering optional browser ergonomics (auto-detected mobile touch controls)
 * cleanly on top. Append ?nomods (or ?mods=0) to disable all mods.
 */

import { initTouchControlsMod } from './touch-controls.js';
import { initEasyButtonMod } from './easy-button.js';
import { initUnboundedScoreMod } from './unbounded-score.js';

export const MOD_REGISTRY = [initTouchControlsMod, initEasyButtonMod, initUnboundedScoreMod];

export function isModsDisabled(search = '') {
  const params = new URLSearchParams(search);
  const nomods = params.get('nomods');
  return (
    (params.has('nomods') && nomods !== '0' && nomods !== 'false') ||
    params.get('mods') === '0' ||
    params.get('mods') === 'false'
  );
}

export function areModsEnabled(search = '') {
  return !isModsDisabled(search);
}

export function initMods(ctx, registry = MOD_REGISTRY) {
  if (!ctx || isModsDisabled(ctx.search || '')) {
    return [];
  }
  const active = [];
  for (const initMod of registry) {
    const mod = initMod(ctx);
    if (mod) active.push(mod);
  }
  return active;
}
