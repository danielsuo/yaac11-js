# `mods/` — Optional Browser Mods for Y.A.A.C. v1.1

All stock 1996 David Bollinger **Y.A.A.C. v1.1** logic, 8-bit paletted rendering, 10-WAV + 2-MIDI audio, and Windows 95 `TGameForm` UI live cleanly under `src/` and `data/`. Optional browser enhancements live in `mods/`:

- `index.js` — Mod registry and `?nomods` / `?mods=0` opt-out gate.
- `touch-controls.js` — Auto-detected mobile & touch controls (`CCW`, `CW`, `THRUST`, `FIRE`, `SHIELD`, `HYPER`, plus `NEW` / `PAUSE` / `AUDIO`). Zero DOM or visual changes on desktop; append `?touch=1` to preview on desktop or `?touch=0` / `?nomods` to disable on touch devices.
- `easy-button.js` — Tactile big red `EASY` toggle button positioned cleanly across Desktop, Mobile Portrait, and Mobile Landscape layouts. Click or tap once to engage & latch ON (snapshots current settings, maxes all ship capacity/rate/weapon/shield upgrades including Repulsor + Destructo shields while leaving `friction` untouched, lights the green LED, and actively engages shields, maxed firing, and clockwise spin every frame); click or tap again to disengage & latch OFF (restores the saved snapshot and disengages EASY's virtual inputs). Append `?nomods` or `?mods=0` to disable.
