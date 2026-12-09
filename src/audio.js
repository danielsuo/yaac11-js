/*
 * Mirrors soundengine.h / soundengine.cpp (16-source OpenAL pool, AL_DISTANCE_MODEL = AL_NONE)
 * backed by WebAudio AudioBufferSourceNode + GainNode per source.
 *
 * OpenAL defaults matched:
 * - max_al_sources = 16
 * - AL_GAIN = 1.0, clamped to [AL_MIN_GAIN=0.0, AL_MAX_GAIN=1.0] on playback
 * - AL_PITCH = 1.0 (playbackRate)
 * - AL_LOOPING = AL_FALSE
 * - get_exclusive pops from back of free_al_sources (flushing finished managed_sources if empty)
 * - release_exclusive pushes to front of free_al_sources (note: callers may omit alSourceStop
 *   before release_exclusive, e.g. ai_laser/ai_rock, letting short one-shot finish until reused)
 * - reset() resets gain=1, pitch=1, looping=false, stops all 16 sources, refills free_al_sources
 */

export const MAX_AL_SOURCES = 16;

export class SoundEngine {
  constructor({ createAudioContext = defaultCreateAudioContext } = {}) {
    this._createAudioContext = createAudioContext;
    this.ctx = null;
    this.buffers = new Map(); // id (1..N) -> { id, name, wav, audioBuffer }
    this.soundIds = new Map(); // name -> id (1..N)
    this._nextBufferId = 1;

    // 1-indexed sources (1..MAX_AL_SOURCES); 0 means no source.
    this.sources = [null];
    this.freeSources = [];
    this.managedSources = [];
    this.clockMs = 0;

    for (let i = 1; i <= MAX_AL_SOURCES; i++) {
      this.sources.push({
        id: i,
        bufferId: 0,
        gain: 1.0,
        pitch: 1.0,
        looping: false,
        playing: false,
        startedAtMs: 0,
        node: null,
        gainNode: null,
        token: 0,
      });
      this.freeSources.push(i);
    }
  }

  loadDecodedSound(name, wav) {
    const id = this._nextBufferId++;
    const entry = { id, name, wav, audioBuffer: null };
    if (this.ctx) {
      entry.audioBuffer = wavToAudioBuffer(this.ctx, wav);
    }
    this.buffers.set(id, entry);
    this.soundIds.set(name, id);
    return id;
  }

  // Call synchronously inside a user gesture handler (mousedown/keydown) to unlock WebAudio.
  unlock() {
    if (!this.ctx && this._createAudioContext) {
      try {
        this.ctx = this._createAudioContext();
      } catch {
        this.ctx = null;
      }
      if (this.ctx) {
        for (const entry of this.buffers.values()) {
          if (!entry.audioBuffer) {
            entry.audioBuffer = wavToAudioBuffer(this.ctx, entry.wav);
          }
        }
      }
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      const p = this.ctx.resume();
      if (p && typeof p.then === 'function') {
        p.then(() => this._syncActiveNodes(), () => {});
      }
    }
    this._syncActiveNodes();
  }

  _syncActiveNodes() {
    if (!this.ctx || this.ctx.state !== 'running') return;
    for (let i = 1; i <= MAX_AL_SOURCES; i++) {
      const src = this.sources[i];
      if (!src.playing || src.node) continue;
      if (src.looping) {
        this._startWebAudioNode(src, 0);
      } else {
        const buf = this.buffers.get(src.bufferId);
        if (!buf) continue;
        const offsetSec = (Math.max(0, this.clockMs - src.startedAtMs) / 1000) * src.pitch;
        if (offsetSec < buf.wav.duration) {
          this._startWebAudioNode(src, offsetSec);
        }
      }
    }
  }

  // Advance logical clock (10ms/tick) so non-looping source completion is deterministic
  // even when AudioContext is absent or suspended.
  advanceClock(deltaMs) {
    this.clockMs += deltaMs;
    for (let i = 1; i <= MAX_AL_SOURCES; i++) {
      const src = this.sources[i];
      if (!src.playing || src.looping || src.node) continue;
      const buf = this.buffers.get(src.bufferId);
      if (!buf) {
        src.playing = false;
        continue;
      }
      const pitch = src.pitch > 0 ? src.pitch : 1;
      const durationMs = (buf.wav.duration * 1000) / pitch;
      if (this.clockMs - src.startedAtMs >= durationMs) {
        src.playing = false;
      }
    }
  }

  getSound(name) {
    return this.soundIds.get(name) || 0;
  }

  isSource(sourceId) {
    return Number.isInteger(sourceId) && sourceId >= 1 && sourceId <= MAX_AL_SOURCES;
  }

  isPlaying(sourceId) {
    if (!this.isSource(sourceId)) return false;
    return this.sources[sourceId].playing;
  }

  getExclusive(bufferId) {
    if (this.freeSources.length > 0) {
      const id = this.freeSources.pop();
      const src = this.sources[id];
      // alSourcei(sound, AL_BUFFER, buffer) on a newly bound source stops any prior playback.
      this._stopWebAudioNode(src);
      src.playing = false;
      src.bufferId = bufferId;
      return id;
    }
    if (this.managedSources.length > 0) {
      this.flushManaged();
      if (this.freeSources.length > 0) {
        return this.getExclusive(bufferId);
      }
    }
    return 0;
  }

  releaseExclusive(sourceId) {
    if (!this.isSource(sourceId)) return 0;
    this.freeSources.unshift(sourceId);
    return sourceId;
  }

  playSound(bufferId) {
    const id = this.getExclusive(bufferId);
    if (id) {
      this.sourcePlay(id);
      this.managedSources.push(id);
    }
    return id;
  }

  flushManaged() {
    const stillPlaying = [];
    for (const id of this.managedSources) {
      if (!this.isPlaying(id)) {
        this.freeSources.push(id);
      } else {
        stillPlaying.push(id);
      }
    }
    this.managedSources = stillPlaying;
  }

  setLooping(sourceId, looping) {
    if (!this.isSource(sourceId)) return;
    const src = this.sources[sourceId];
    src.looping = Boolean(looping);
    if (src.node) src.node.loop = src.looping;
  }

  setGain(sourceId, gain) {
    if (!this.isSource(sourceId)) return;
    const src = this.sources[sourceId];
    src.gain = Math.max(0, gain);
    if (src.gainNode) {
      // OpenAL 1.0 clamps effective source gain to [AL_MIN_GAIN (0), AL_MAX_GAIN (1)].
      src.gainNode.gain.value = Math.min(1, src.gain);
    }
  }

  setPitch(sourceId, pitch) {
    if (!this.isSource(sourceId)) return;
    const src = this.sources[sourceId];
    src.pitch = pitch > 0 ? pitch : 1;
    if (src.node) {
      src.node.playbackRate.value = src.pitch;
    }
  }

  sourcePlay(sourceId) {
    if (!this.isSource(sourceId)) return;
    const src = this.sources[sourceId];
    const buf = this.buffers.get(src.bufferId);
    if (!buf) return;
    this._stopWebAudioNode(src);
    src.playing = true;
    src.startedAtMs = this.clockMs;
    if (this.ctx && this.ctx.state === 'running') {
      this._startWebAudioNode(src);
    }
  }

  sourceStop(sourceId) {
    if (!this.isSource(sourceId)) return;
    const src = this.sources[sourceId];
    this._stopWebAudioNode(src);
    src.playing = false;
  }

  reset() {
    this.freeSources.length = 0;
    this.managedSources.length = 0;
    for (let i = 1; i <= MAX_AL_SOURCES; i++) {
      const src = this.sources[i];
      src.gain = 1.0;
      src.pitch = 1.0;
      src.looping = false;
      this._stopWebAudioNode(src);
      src.playing = false;
      this.freeSources.push(i);
    }
    return true;
  }

  _startWebAudioNode(src, offsetSec = 0) {
    const buf = this.buffers.get(src.bufferId);
    if (!this.ctx || !buf) return;
    if (!buf.audioBuffer) {
      buf.audioBuffer = wavToAudioBuffer(this.ctx, buf.wav);
    }
    try {
      const node = this.ctx.createBufferSource();
      node.buffer = buf.audioBuffer;
      node.loop = src.looping;
      node.playbackRate.value = src.pitch;

      const gainNode = this.ctx.createGain();
      gainNode.gain.value = Math.min(1, Math.max(0, src.gain));

      node.connect(gainNode);
      gainNode.connect(this.ctx.destination);

      const token = ++src.token;
      node.onended = () => {
        if (src.token === token) {
          src.node = null;
          src.gainNode = null;
          src.playing = false;
        }
      };
      src.node = node;
      src.gainNode = gainNode;
      if (offsetSec > 0) node.start(0, offsetSec);
      else node.start(0);
    } catch {
      src.node = null;
      src.gainNode = null;
    }
  }

  _stopWebAudioNode(src) {
    src.token++;
    if (src.node) {
      try {
        src.node.onended = null;
        src.node.stop(0);
        src.node.disconnect();
      } catch {
        // Ignore already-stopped node errors.
      }
      src.node = null;
    }
    if (src.gainNode) {
      try {
        src.gainNode.disconnect();
      } catch {
        // Ignore disconnect errors.
      }
      src.gainNode = null;
    }
  }

  // Diagnostic snapshot of currently playing sources (used by parity/CDP verification).
  getActiveSources() {
    const active = [];
    for (let i = 1; i <= MAX_AL_SOURCES; i++) {
      const src = this.sources[i];
      if (src.playing) {
        const buf = this.buffers.get(src.bufferId);
        active.push({
          id: src.id,
          name: buf ? buf.name : null,
          looping: src.looping,
          pitch: src.pitch,
          gain: Math.min(1, src.gain),
          webAudioActive: Boolean(src.node),
        });
      }
    }
    return active;
  }
}

function defaultCreateAudioContext() {
  if (typeof globalThis === 'undefined') return null;
  const Ctor = globalThis.AudioContext || globalThis.webkitAudioContext;
  return Ctor ? new Ctor() : null;
}

function wavToAudioBuffer(ctx, wav) {
  const audioBuffer = ctx.createBuffer(wav.numChannels, wav.frameCount, wav.sampleRate);
  for (let ch = 0; ch < wav.numChannels; ch++) {
    audioBuffer.copyToChannel(wav.channels[ch], ch);
  }
  return audioBuffer;
}
