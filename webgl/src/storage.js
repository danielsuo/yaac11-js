/*
 * Browser localStorage persistence for YAAC high score (with safe in-memory fallback
 * when storage is unavailable, disabled, or throws SecurityError/QuotaExceededError).
 */

export const HI_SCORE_KEY = 'yaac.hi_score';

function resolveDefaultStorage() {
  try {
    if (typeof globalThis !== 'undefined' && globalThis.localStorage) {
      return globalThis.localStorage;
    }
  } catch {
    // Restricted storage context; fall back to in-memory only.
  }
  return null;
}

export function createStorage(backing = resolveDefaultStorage()) {
  let memoryHiScore = 0;

  function loadHiScore() {
    if (backing) {
      try {
        const raw = backing.getItem(HI_SCORE_KEY);
        if (typeof raw === 'string' && /^\d+$/.test(raw)) {
          const parsed = Number.parseInt(raw, 10);
          if (Number.isSafeInteger(parsed) && parsed >= 0) {
            memoryHiScore = parsed;
            return parsed;
          }
        }
      } catch {
        // Ignore storage read error and return in-memory value.
      }
    }
    return memoryHiScore;
  }

  function saveHiScore(value) {
    if (!Number.isFinite(value)) return memoryHiScore;
    const normalized = Math.max(0, Math.trunc(value));
    memoryHiScore = normalized;
    if (backing) {
      try {
        backing.setItem(HI_SCORE_KEY, String(normalized));
      } catch {
        // Ignore storage write error; in-memory value remains updated.
      }
    }
    return memoryHiScore;
  }

  return {
    loadHiScore,
    saveHiScore,
  };
}
