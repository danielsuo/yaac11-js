/*
 * Central mod registry for YAAC 0.1.1 JS.
 *
 * Keeps the stock YAAC 0.1.1 core under src/ 100% pure while allowing optional
 * browser enhancements (such as mobile/touch controls) to layer cleanly on top.
 * Pass ?nomods (or ?mods=0) in the URL to run strictly stock YAAC 0.1.1.
 */

import { initTouchControlsMod } from './touch-controls.js';

export const MOD_REGISTRY = [initTouchControlsMod];

export function isModsDisabled(search = '') {
  const params = new URLSearchParams(search);
  const nomods = params.get('nomods');
  return (
    (params.has('nomods') && nomods !== '0' && nomods !== 'false') ||
    params.get('mods') === '0' ||
    params.get('mods') === 'false'
  );
}

export async function initMods(ctx, registry = MOD_REGISTRY) {
  if (!ctx || isModsDisabled(ctx.search || '')) {
    return [];
  }
  const active = [];
  for (const initMod of registry) {
    const mod = await initMod(ctx);
    if (mod) active.push(mod);
  }
  return active;
}
