# YAAC 0.1.1 JS Mods

This directory holds optional gameplay and UI extensions layered cleanly on top
of the 100%-faithful YAAC 0.1.1 core under `../src/`.

## Architecture

- `../src/` remains strictly faithful to YAAC 0.1.1 (`engine.js`, `world.js`,
  `entities.js`, `gl.js`, `audio.js`, `assets.js`, `level.js`, `math.js`,
  `lights.js`, `storage.js`).
- `../src/main.js` loads `mods/index.js` during boot unless `?nomods` or
  `?mods=0` is present in the URL query string.
- Each mod exports an initializer `(ctx) => mod | null` where `ctx` provides
  `{ engine, canvas, sounds, renderer, storage, opts, search, clientToScreen }`
  and an optional `{ beforeFrame(now), afterFrame(now) }` lifecycle hook.

## Included Mods

### `touch-controls.js`
Adds responsive mobile & touchscreen controls while leaving desktop mouse
browsers untouched:

- **Auto-detection**: activates automatically when `(pointer: coarse)` matches,
  when `navigator.maxTouchPoints > 0` without a fine pointer, or on the first
  real `touchstart` event.
  - `?touch=1` forces touch controls on (handy for desktop testing).
  - `?touch=0` disables touch controls.
  - `?nomods` disables all mods entirely.
- **Tap-to-Start & Game Over**: tapping anywhere on the title screen starts the
  game (with a minimum 1-tick fire pulse so ultra-fast taps never drop) and
  unlocks WebAudio synchronously on both `touchstart` and `touchend` for iOS
  Safari and Android Chrome. A fresh tap after 0.5s on the Game Over screen
  returns cleanly to the title screen.
- **Simultaneous Multi-Touch Combat**:
  - **Drag anywhere on the playfield** (outside buttons) to steer the ship/reticle
    in exact canvas coordinates.
  - **FIRE** button (bottom-right): tap or hold to fire.
  - **THRUST** button (bottom-left): hold to thrust.
  - **ESC** button (top-left, visible during active games): returns to title
    screen and persists `hi_score`.
- **Mobile Ergonomics**: `touch-action: none`, `overscroll-behavior: none`,
  no pinch-zoom/double-tap zoom or text selection, and `env(safe-area-inset-*)`
  padding across both portrait and landscape layouts.
