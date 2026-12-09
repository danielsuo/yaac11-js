import test from 'node:test';
import assert from 'node:assert/strict';

import { isModsDisabled, areModsEnabled, initMods } from '../mods/index.js';
import { shouldEnableTouchControls } from '../mods/touch-controls.js';
import { parseLaunchOptions } from '../src/main.js';

test('mod registry honors ?nomods and ?mods=0 opt-out flags cleanly', () => {
  assert.equal(isModsDisabled(''), false);
  assert.equal(areModsEnabled(''), true);
  assert.equal(isModsDisabled('?nomods'), true);
  assert.equal(isModsDisabled('?nomods=1'), true);
  assert.equal(isModsDisabled('?nomods=0'), false);
  assert.equal(isModsDisabled('?mods=0'), true);
  assert.equal(isModsDisabled('?mods=false'), true);
  assert.equal(isModsDisabled('?touch=1'), false);

  let called = false;
  const res = initMods({ search: '?nomods' }, [() => { called = true; return { id: 'x' }; }]);
  assert.deepEqual(res, []);
  assert.equal(called, false);

  const active = initMods({ search: '' }, [() => ({ id: 'sample' })]);
  assert.equal(active.length, 1);
  assert.equal(active[0].id, 'sample');
});

test('touch controls stay invisible on desktop and auto-activate on mobile or ?touch=1', () => {
  // Stock desktop mouse/trackpad: strictly false (zero desktop DOM changes).
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 0, coarsePointer: false, finePointer: true }),
    false
  );
  // Desktop laptop with touchscreen + fine pointer: still false unless ?touch=1.
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 5, coarsePointer: false, finePointer: true }),
    false
  );
  // Mobile phone / tablet with coarse pointer: auto-enabled.
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 5, coarsePointer: true, finePointer: false }),
    true
  );
  // Touch-only device without fine pointer: auto-enabled.
  assert.equal(
    shouldEnableTouchControls({ search: '', maxTouchPoints: 2, coarsePointer: false, finePointer: false }),
    true
  );
  // Explicit URL overrides.
  assert.equal(
    shouldEnableTouchControls({ search: '?touch=1', maxTouchPoints: 0, coarsePointer: false, finePointer: true }),
    true
  );
  assert.equal(
    shouldEnableTouchControls({ search: '?touch=0', maxTouchPoints: 5, coarsePointer: true, finePointer: false }),
    false
  );
});

test('parseLaunchOptions keeps mods separate from instant transition helper', () => {
  assert.deepEqual(parseLaunchOptions(''), { mods: true, instant: false });
  assert.deepEqual(parseLaunchOptions('?nomods'), { mods: false, instant: false });
  assert.deepEqual(parseLaunchOptions('?nomods&instant=1'), { mods: false, instant: true });
});
