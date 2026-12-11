// Authentic 1996 Y.A.A.C. v1.1 audio subsystem:
// - Pure-JS RIFF/WAVE PCM decoder for all 10 verbatim 11,025 Hz 8-bit mono .WAV effects
// - 8-channel LRU polyphonic WaveMix mixer (matching WAVEMIX.DLL WMIX_USELRUCHANNEL | WMIX_CLEARQUEUE)
// - Integrated WebAudioMidiPlayer for TITLE.MID and BATTLE.MID with browser autoplay unlock.

import { SFX_NAMES } from './constants.js';
import { parseMidi, WebAudioMidiPlayer } from './midi.js';

const WAVEMIX_CHANNELS = 8;

// Pure-JS RIFF/WAVE PCM (8-bit unsigned / 16-bit signed) decoder (works in Node tests & browsers).
export function decodeWavPcm(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (
    bytes.length < 44 ||
    view.getUint32(0, false) !== 0x52494646 || // 'RIFF'
    view.getUint32(8, false) !== 0x57415645    // 'WAVE'
  ) {
    throw new Error('Invalid RIFF/WAVE header');
  }

  let fmt = null;
  let dataOffset = -1;
  let dataSize = 0;
  let pos = 12;
  while (pos + 8 <= bytes.length) {
    const id = view.getUint32(pos, false);
    const sz = view.getUint32(pos + 4, true);
    const body = pos + 8;
    if (id === 0x666d7420 && sz >= 16) {
      // 'fmt '
      fmt = {
        audioFormat: view.getUint16(body, true),
        channels: view.getUint16(body + 2, true),
        sampleRate: view.getUint32(body + 4, true),
        bitsPerSample: view.getUint16(body + 14, true),
      };
    } else if (id === 0x64617461) {
      // 'data'
      dataOffset = body;
      dataSize = Math.min(sz, bytes.length - body);
      break;
    }
    pos = body + sz + (sz & 1);
  }
  if (!fmt || fmt.audioFormat !== 1 || dataOffset < 0) {
    throw new Error('Unsupported or missing PCM WAV chunks');
  }

  const bytesPerSample = fmt.bitsPerSample >> 3;
  const frameCount = Math.floor(dataSize / (bytesPerSample * fmt.channels));
  const channelData = Array.from({ length: fmt.channels }, () => new Float32Array(frameCount));

  let p = dataOffset;
  for (let i = 0; i < frameCount; i++) {
    for (let c = 0; c < fmt.channels; c++) {
      if (fmt.bitsPerSample === 8) {
        channelData[c][i] = (bytes[p] - 128) / 128;
        p += 1;
      } else if (fmt.bitsPerSample === 16) {
        channelData[c][i] = view.getInt16(p, true) / 32768;
        p += 2;
      } else {
        throw new Error(`Unsupported WAV bit depth: ${fmt.bitsPerSample}`);
      }
    }
  }

  return {
    channels: fmt.channels,
    sampleRate: fmt.sampleRate,
    bitsPerSample: fmt.bitsPerSample,
    frameCount,
    duration: frameCount / fmt.sampleRate,
    channelData,
  };
}

export async function loadAudioAssets(loadBinary) {
  const wavEntries = await Promise.all(
    SFX_NAMES.map(async (name) => [name, decodeWavPcm(await loadBinary(`data/${name}.wav`))])
  );
  const [titleMid, battleMid] = await Promise.all([
    loadBinary('data/title.mid'),
    loadBinary('data/battle.mid'),
  ]);
  return {
    sfx: Object.fromEntries(wavEntries),
    midi: {
      title: parseMidi(titleMid),
      battle: parseMidi(battleMid),
    },
  };
}

export class YaacAudio {
  constructor(audioAssets, config) {
    this.assets = audioAssets;
    this.ctx = null;
    this.sfxGain = null;
    this._buffers = new Map();
    this._channels = Array.from({ length: WAVEMIX_CHANNELS }, () => ({ src: null, startedAt: -1 }));
    this._soundEnabled = Boolean(config.sound);
    this._soundVolume = config.soundVolume ?? 128;
    this.midi = new WebAudioMidiPlayer();
    this.midi.setEnabled(Boolean(config.music));
    this.midi.setVolume(config.musicVolume ?? 128);
    this.lastSfx = null;
    this.sfxPlayCount = 0;
    this._lastSfxTime = Object.create(null);
  }

  // Lazily construct & resume AudioContext on first user gesture (never blocks headless startup).
  unlock() {
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) return false;
    if (!this.ctx) {
      try {
        this.ctx = new AudioCtx();
        this.sfxGain = this.ctx.createGain();
        this.sfxGain.gain.value = this._effectiveSfxGain();
        this.sfxGain.connect(this.ctx.destination);
        for (const [name, pcm] of Object.entries(this.assets.sfx)) {
          const buf = this.ctx.createBuffer(pcm.channels, pcm.frameCount, pcm.sampleRate);
          for (let c = 0; c < pcm.channels; c++) {
            buf.getChannelData(c).set(pcm.channelData[c]);
          }
          this._buffers.set(name, buf);
        }
        this.midi.attachContext(this.ctx);
        this.ctx.addEventListener('statechange', () => {
          if (this.ctx && this.ctx.state === 'running') {
            this.midi.onContextRunning();
          }
        });
      } catch {
        return false;
      }
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().then(() => this.midi.onContextRunning()).catch(() => {});
    } else if (this.ctx.state === 'running') {
      this.midi.onContextRunning();
    }
    return true;
  }

  _effectiveSfxGain() {
    if (!this._soundEnabled) return 0;
    return Math.max(0, Math.min(1, this._soundVolume / 255)) * 0.7;
  }

  applyConfig(config) {
    this._soundEnabled = Boolean(config.sound);
    this._soundVolume = Math.max(0, Math.min(255, Math.round(config.soundVolume ?? 128)));
    if (this.sfxGain && this.ctx) {
      this.sfxGain.gain.setTargetAtTime(this._effectiveSfxGain(), this.ctx.currentTime, 0.01);
    }
    this.midi.setVolume(config.musicVolume ?? 128);
    this.midi.setEnabled(Boolean(config.music));
  }

  // Play a named WAV effect on the least-recently-used of 8 WaveMix channels (seg4:1ba9).
  playSfx(name) {
    if (!this._soundEnabled || !this.assets.sfx[name]) return false;
    this.lastSfx = name;
    this.sfxPlayCount++;
    if (!this.ctx || this.ctx.state !== 'running') return false;
    const buf = this._buffers.get(name);
    if (!buf) return false;
    const now = this.ctx.currentTime;
    const prev = this._lastSfxTime[name];
    if (prev !== undefined && now - prev < 0.025) {
      return true;
    }
    this._lastSfxTime[name] = now;

    let slot = this._channels[0];
    for (let i = 1; i < this._channels.length; i++) {
      if (this._channels[i].startedAt < slot.startedAt) slot = this._channels[i];
    }
    if (slot.src) {
      try { slot.src.stop(); } catch { /* already stopped */ }
      slot.src = null;
    }

    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.sfxGain);
    slot.src = src;
    slot.startedAt = this.ctx.currentTime;
    src.onended = () => {
      if (slot.src === src) {
        slot.src = null;
        slot.startedAt = -1;
      }
    };
    src.start(0);
    return true;
  }

  handleMusicEvent(ev) {
    if (!ev) return;
    if (ev.type === 'play') {
      const song = this.assets.midi[ev.track];
      if (song) this.midi.play(song, ev.track, ev.fade ?? 1);
    } else if (ev.type === 'fade') {
      this.midi.setFade(ev.fade);
    } else if (ev.type === 'stop') {
      this.midi.stop();
    }
  }

  getState() {
    return {
      contextState: this.ctx ? this.ctx.state : 'uninitialized',
      soundEnabled: this._soundEnabled,
      soundVolume: this._soundVolume,
      lastSfx: this.lastSfx,
      sfxPlayCount: this.sfxPlayCount,
      midi: this.midi.getState(),
    };
  }
}
