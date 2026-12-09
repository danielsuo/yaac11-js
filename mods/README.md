# `mods/` — Optional Browser Mods for Y.A.A.C. v1.1

All stock 1996 David Bollinger **Y.A.A.C. v1.1** logic, 8-bit paletted rendering, 10-WAV + 2-MIDI audio, and Windows 95 `TGameForm` UI live cleanly under `src/` and `data/`. Optional browser enhancements live in `mods/`:

- `index.js` — Mod registry and `?nomods` / `?mods=0` opt-out gate.
- `touch-controls.js` — Auto-detected mobile & touch controls (`CCW`, `CW`, `THRUST`, `FIRE`, `SHIELD`, `HYPER`, plus `NEW` / `PAUSE` / `AUDIO`). Zero DOM or visual changes on desktop; append `?touch=1` to preview on desktop or `?touch=0` / `?nomods` to disable on touch devices.
- `easy-button.js` — Tactile big red `EASY` button positioned cleanly across Desktop, Mobile Portrait, and Mobile Landscape layouts. Press-and-hold snapshots current settings, maxes all ship capacity/rate/weapon/shield upgrades (including Repulsor + Destructo shields, leaving `friction` untouched), and actively engages shields, maxed firing, and clockwise (CW) spin every frame; releasing cleanly disengages EASY's virtual inputs and restores the saved snapshot. Append `?nomods` or `?mods=0` to disable.
