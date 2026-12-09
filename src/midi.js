// Zero-dependency Standard MIDI File (Format 0/1) parser & WebAudio General MIDI synthesizer
// crafted for 1996 Y.A.A.C. v1.1's TITLE.MID (progs 47, 97, 107, 108, 116) & BATTLE.MID
// (progs 107, 108, 115, 116, 117), with full GM fallback, CC7/CC10/CC11/CC64, pitch bend,
// seamless MM_MCINOTIFY looping, live 0..255 volume, and fade transitions.

function readVarLen(bytes, state) {
  let value = 0;
  for (let i = 0; i < 4 && state.pos < bytes.length; i++) {
    const b = bytes[state.pos++];
    value = (value << 7) | (b & 0x7f);
    if ((b & 0x80) === 0) break;
  }
  return value;
}

// Parse Standard MIDI File into a sorted timeline of second-stamped events & paired notes.
export function parseMidi(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (
    bytes.length < 14 ||
    bytes[0] !== 0x4d || bytes[1] !== 0x54 || bytes[2] !== 0x68 || bytes[3] !== 0x64
  ) {
    throw new Error('Invalid MIDI MThd header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = view.getUint32(4, false);
  const format = view.getUint16(8, false);
  const numTracks = view.getUint16(10, false);
  const division = view.getUint16(12, false);
  if (division & 0x8000) {
    throw new Error('SMPTE timecode division not supported');
  }

  let offset = 8 + headerLen;
  const rawEvents = [];
  const tempoEvents = [];
  let maxTick = 0;
  let seq = 0;

  for (let t = 0; t < numTracks; t++) {
    if (
      offset + 8 > bytes.length ||
      bytes[offset] !== 0x4d || bytes[offset + 1] !== 0x54 ||
      bytes[offset + 2] !== 0x72 || bytes[offset + 3] !== 0x6b
    ) {
      throw new Error(`Invalid MIDI MTrk chunk at track ${t}`);
    }
    const trackLen = view.getUint32(offset + 4, false);
    const end = Math.min(bytes.length, offset + 8 + trackLen);
    const st = { pos: offset + 8 };
    offset = end;

    let tick = 0;
    let running = 0;
    while (st.pos < end) {
      tick += readVarLen(bytes, st);
      if (st.pos >= end) break;
      const first = bytes[st.pos];
      if (first === 0xff) {
        st.pos++;
        const metaType = bytes[st.pos++];
        const len = readVarLen(bytes, st);
        if (metaType === 0x51 && len === 3 && st.pos + 3 <= end) {
          const usPerBeat =
            (bytes[st.pos] << 16) | (bytes[st.pos + 1] << 8) | bytes[st.pos + 2];
          if (usPerBeat > 0) {
            tempoEvents.push({ tick, usPerBeat, seq: seq++ });
          }
        }
        st.pos += len;
      } else if (first === 0xf0 || first === 0xf7) {
        st.pos++;
        const len = readVarLen(bytes, st);
        st.pos += len;
      } else {
        if (first & 0x80) {
          running = first;
          st.pos++;
        }
        const kind = running & 0xf0;
        const channel = running & 0x0f;
        if (kind === 0xc0 || kind === 0xd0) {
          const d1 = bytes[st.pos++] ?? 0;
          if (kind === 0xc0) {
            rawEvents.push({ tick, seq: seq++, type: 'program', channel, program: d1 });
          }
        } else {
          const d1 = bytes[st.pos++] ?? 0;
          const d2 = bytes[st.pos++] ?? 0;
          if (kind === 0x90 && d2 > 0) {
            rawEvents.push({ tick, seq: seq++, type: 'noteOn', channel, note: d1, velocity: d2 });
          } else if (kind === 0x80 || (kind === 0x90 && d2 === 0)) {
            rawEvents.push({ tick, seq: seq++, type: 'noteOff', channel, note: d1 });
          } else if (kind === 0xb0) {
            rawEvents.push({ tick, seq: seq++, type: 'cc', channel, controller: d1, value: d2 });
          } else if (kind === 0xe0) {
            const bend = ((d2 << 7) | d1) - 8192; // -8192..+8191
            rawEvents.push({ tick, seq: seq++, type: 'bend', channel, bend });
          }
        }
      }
    }
    if (tick > maxTick) maxTick = tick;
  }

  tempoEvents.sort((a, b) => a.tick - b.tick || a.seq - b.seq);
  rawEvents.sort((a, b) => a.tick - b.tick || a.seq - b.seq);

  // Build piecewise-linear tick -> seconds converter.
  const segments = [];
  let curTick = 0;
  let curSec = 0;
  let curUs = 500000; // default 120 BPM
  for (const te of tempoEvents) {
    if (te.tick > curTick) {
      segments.push({ startTick: curTick, startSec: curSec, secPerTick: curUs / 1e6 / division });
      curSec += ((te.tick - curTick) * curUs) / 1e6 / division;
      curTick = te.tick;
    }
    curUs = te.usPerBeat;
  }
  segments.push({ startTick: curTick, startSec: curSec, secPerTick: curUs / 1e6 / division });

  let segIdx = 0;
  const tickToSec = (tk) => {
    while (segIdx + 1 < segments.length && segments[segIdx + 1].startTick <= tk) segIdx++;
    while (segIdx > 0 && segments[segIdx].startTick > tk) segIdx--;
    const s = segments[segIdx];
    return s.startSec + (tk - s.startTick) * s.secPerTick;
  };

  // Track channel state & pair NoteOn -> NoteOff for clean WebAudio voice scheduling.
  const chState = Array.from({ length: 16 }, () => ({
    program: 0,
    volume: 100,
    expression: 127,
    pan: 64,
    sustain: false,
    bendSemis: 0,
  }));
  const active = new Map();
  const sustained = [];
  const notes = [];
  const programs = new Set();

  const closeNote = (entry, endSec) => {
    const dur = Math.max(0.03, endSec - entry.time);
    notes.push({
      time: entry.time,
      duration: dur,
      channel: entry.channel,
      program: entry.program,
      note: entry.note,
      velocity: entry.velocity,
      gain: entry.gain,
      pan: entry.pan,
      bendSemis: entry.bendSemis,
    });
  };

  for (const ev of rawEvents) {
    const tSec = tickToSec(ev.tick);
    const cs = chState[ev.channel];
    if (ev.type === 'program') {
      cs.program = ev.program;
      programs.add(ev.program);
    } else if (ev.type === 'cc') {
      if (ev.controller === 7) cs.volume = ev.value;
      else if (ev.controller === 11) cs.expression = ev.value;
      else if (ev.controller === 10) cs.pan = ev.value;
      else if (ev.controller === 64) {
        const nextSus = ev.value >= 64;
        if (cs.sustain && !nextSus) {
          for (let i = sustained.length - 1; i >= 0; i--) {
            if (sustained[i].channel === ev.channel) {
              closeNote(sustained[i], tSec);
              sustained.splice(i, 1);
            }
          }
        }
        cs.sustain = nextSus;
      }
    } else if (ev.type === 'bend') {
      cs.bendSemis = (ev.bend / 8192) * 2;
    } else if (ev.type === 'noteOn') {
      const key = (ev.channel << 8) | ev.note;
      if (active.has(key)) {
        closeNote(active.get(key), tSec);
      }
      const gain = (ev.velocity / 127) * (cs.volume / 127) * (cs.expression / 127);
      const pan = Math.max(-1, Math.min(1, (cs.pan - 64) / 63));
      active.set(key, {
        time: tSec,
        channel: ev.channel,
        program: cs.program,
        note: ev.note,
        velocity: ev.velocity,
        gain,
        pan,
        bendSemis: cs.bendSemis,
      });
      if (ev.channel !== 9) programs.add(cs.program);
    } else if (ev.type === 'noteOff') {
      const key = (ev.channel << 8) | ev.note;
      const entry = active.get(key);
      if (entry) {
        active.delete(key);
        if (cs.sustain) sustained.push(entry);
        else closeNote(entry, tSec);
      }
    }
  }

  const totalDuration = Math.max(0.1, tickToSec(maxTick));
  for (const entry of active.values()) closeNote(entry, totalDuration);
  for (const entry of sustained) closeNote(entry, totalDuration);
  notes.sort((a, b) => a.time - b.time);

  return {
    format,
    numTracks,
    division,
    duration: totalDuration,
    notes,
    programs: [...programs].sort((a, b) => a - b),
  };
}

function midiNoteToHz(note, bendSemis = 0) {
  return 440 * Math.pow(2, (note + bendSemis - 69) / 12);
}

// Lookahead WebAudio General MIDI player with custom OPL3/AWE32-inspired instruments.
export class WebAudioMidiPlayer {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this._noiseBuffer = null;
    this._song = null;
    this._songName = '';
    this._noteIndex = 0;
    this._songStartCtxTime = 0;
    this._pausedOffset = 0;
    this._playing = false;
    this._enabled = true;
    this._volume = 128; // 0..255
    this._fade = 1;     // 0..1
    this._timer = null;
    this._activeVoices = 0;
    this._maxVoices = 28;
  }

  attachContext(ctx) {
    if (this.ctx === ctx && this.masterGain) return;
    this.ctx = ctx;
    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = this._effectiveGain();
    this.masterGain.connect(ctx.destination);
    this._noiseBuffer = this._createNoiseBuffer(ctx);
    if (this._playing && this._song && ctx.state === 'running') {
      this._songStartCtxTime = ctx.currentTime - this._pausedOffset;
      this._startScheduler();
    }
  }

  onContextRunning() {
    if (this._playing && this._song && this.ctx && this.ctx.state === 'running' && !this._timer) {
      this._songStartCtxTime = this.ctx.currentTime - this._pausedOffset;
      this._applyGain();
      this._startScheduler();
    }
  }

  _createNoiseBuffer(ctx) {
    const len = Math.floor(ctx.sampleRate * 0.5);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    let seed = 0x1996db11;
    for (let i = 0; i < len; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      data[i] = (seed / 0x80000000) - 1;
    }
    return buf;
  }

  _effectiveGain() {
    if (!this._enabled) return 0;
    return Math.max(0, Math.min(1, (this._volume / 255) * this._fade)) * 0.42;
  }

  _applyGain() {
    if (!this.masterGain || !this.ctx) return;
    const g = this._effectiveGain();
    const now = this.ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(g, now, 0.015);
  }

  setEnabled(enabled) {
    const next = Boolean(enabled);
    if (this._enabled === next) return;
    this._enabled = next;
    if (!next) {
      this._stopScheduler();
      this._pausedOffset = 0;
      this._noteIndex = 0;
      this._applyGain();
    } else if (this._song && this._playing) {
      this._noteIndex = 0;
      this._pausedOffset = 0;
      if (this.ctx && this.ctx.state === 'running') {
        this._songStartCtxTime = this.ctx.currentTime;
        this._startScheduler();
      }
      this._applyGain();
    }
  }

  setVolume(vol255) {
    this._volume = Math.max(0, Math.min(255, Math.round(vol255)));
    this._applyGain();
  }

  setFade(fade01) {
    this._fade = Math.max(0, Math.min(1, Number(fade01) || 0));
    this._applyGain();
  }

  play(song, songName = '', fade = 1) {
    this._stopScheduler();
    this._song = song;
    this._songName = songName;
    this._noteIndex = 0;
    this._pausedOffset = 0;
    this._fade = Math.max(0, Math.min(1, fade));
    this._playing = Boolean(song);
    this._applyGain();
    if (this._playing && this._enabled && this.ctx && this.ctx.state === 'running') {
      this._songStartCtxTime = this.ctx.currentTime + 0.02;
      this._startScheduler();
    }
  }

  stop() {
    this._stopScheduler();
    this._playing = false;
    this._pausedOffset = 0;
    this._noteIndex = 0;
    if (this.masterGain && this.ctx) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(0, now, 0.01);
    }
  }

  getState() {
    return {
      playing: this._playing && this._enabled,
      track: this._songName,
      enabled: this._enabled,
      volume: this._volume,
      fade: this._fade,
      schedulerActive: this._timer !== null,
    };
  }

  _startScheduler() {
    this._stopScheduler();
    this._pump();
    this._timer = setInterval(() => this._pump(), 40);
  }

  _stopScheduler() {
    if (this._timer !== null) {
      clearInterval(this._timer);
      this._timer = null;
    }
  }

  _pump() {
    if (!this._playing || !this._enabled || !this._song || !this.ctx || this.ctx.state !== 'running') {
      return;
    }
    const now = this.ctx.currentTime;
    const horizon = now + 0.14;
    const song = this._song;
    const notes = song.notes;

    // Catch up if browser tab slept.
    if (now - this._songStartCtxTime > song.duration + 0.5) {
      this._songStartCtxTime = now;
      this._noteIndex = 0;
    }

    while (this._noteIndex < notes.length) {
      const n = notes[this._noteIndex];
      const when = this._songStartCtxTime + n.time;
      if (when > horizon) break;
      this._noteIndex++;
      if (when >= now - 0.04 && this._activeVoices < this._maxVoices) {
        this._triggerNote(n, Math.max(now, when));
      }
    }

    // MM_MCINOTIFY seamless rewind & replay (seg1:1055..106e).
    if (this._noteIndex >= notes.length && now >= this._songStartCtxTime + song.duration) {
      this._songStartCtxTime += song.duration;
      if (this._songStartCtxTime < now) this._songStartCtxTime = now + 0.02;
      this._noteIndex = 0;
    }
  }

  _connectOut(node, pan, endTime) {
    if (this.ctx.createStereoPanner && Math.abs(pan) > 0.02) {
      const p = this.ctx.createStereoPanner();
      p.pan.value = pan;
      node.connect(p);
      p.connect(this.masterGain);
    } else {
      node.connect(this.masterGain);
    }
    this._activeVoices++;
    const ms = Math.max(20, (endTime - this.ctx.currentTime) * 1000 + 40);
    setTimeout(() => {
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    }, ms);
  }

  // Synthesize authentic 1996 Sound Blaster GM patches (esp. the 7 YAAC patches: 47, 97, 107, 108, 115, 116, 117).
  _triggerNote(n, t) {
    const ctx = this.ctx;
    const freq = midiNoteToHz(n.note, n.bendSemis);
    const amp = Math.max(0.001, Math.min(1, n.gain));
    if (amp < 0.004) return;

    if (n.channel === 9) {
      this._playDrum(freq, amp, n.pan, t, 0.22);
      return;
    }

    switch (n.program) {
      case 47: {
        // GM 47: Timpani — resonant kettle drum with subtle downward pitch settle & body harmonic.
        const end = t + Math.min(1.1, Math.max(0.35, n.duration + 0.2));
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.55, t + 0.008);
        env.gain.exponentialRampToValueAtTime(0.0008, end);

        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(freq * 1.07, t);
        osc.frequency.exponentialRampToValueAtTime(freq, t + 0.045);
        osc.connect(env);

        const overtone = ctx.createOscillator();
        overtone.type = 'triangle';
        overtone.frequency.setValueAtTime(freq * 1.5, t);
        const og = ctx.createGain();
        og.gain.setValueAtTime(0.28, t);
        og.gain.exponentialRampToValueAtTime(0.01, t + 0.16);
        overtone.connect(og);
        og.connect(env);

        this._addNoiseTransient(env, t, 0.03, amp * 0.18, 900);
        this._connectOut(env, n.pan, end);
        osc.start(t); osc.stop(end + 0.01);
        overtone.start(t); overtone.stop(Math.min(end, t + 0.18));
        break;
      }

      case 97: {
        // GM 97: FX 2 (Soundtrack) — lush 1996 warm fifths pad (root + P5 detuned saw through lowpass).
        const rel = 0.35;
        const holdEnd = t + Math.min(6.0, n.duration);
        const end = holdEnd + rel;
        const env = ctx.createGain();
        const atk = Math.min(0.18, Math.max(0.04, n.duration * 0.25));
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.24, t + atk);
        env.gain.setValueAtTime(amp * 0.22, Math.max(t + atk, holdEnd));
        env.gain.exponentialRampToValueAtTime(0.0008, end);

        const filt = ctx.createBiquadFilter();
        filt.type = 'lowpass';
        filt.frequency.setValueAtTime(Math.min(3200, freq * 4.5), t);
        filt.Q.value = 0.9;
        filt.connect(env);

        const o1 = ctx.createOscillator();
        o1.type = 'sawtooth';
        o1.frequency.setValueAtTime(freq * 0.997, t);
        o1.connect(filt);

        const o2 = ctx.createOscillator();
        o2.type = 'sawtooth';
        o2.frequency.setValueAtTime(freq * 1.498, t); // fifth shimmer
        const g2 = ctx.createGain();
        g2.gain.value = 0.45;
        o2.connect(g2);
        g2.connect(filt);

        this._connectOut(env, n.pan, end);
        o1.start(t); o1.stop(end + 0.01);
        o2.start(t); o2.stop(end + 0.01);
        break;
      }

      case 107: {
        // GM 107: Koto — bright plucked silk/wood string with fast filter sweep.
        const end = t + Math.min(1.4, Math.max(0.16, n.duration + 0.14));
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.36, t + 0.004);
        env.gain.exponentialRampToValueAtTime(0.0008, end);

        const filt = ctx.createBiquadFilter();
        filt.type = 'lowpass';
        filt.frequency.setValueAtTime(Math.min(7000, freq * 8), t);
        filt.frequency.exponentialRampToValueAtTime(Math.max(350, freq * 1.8), t + 0.18);
        filt.Q.value = 1.4;
        filt.connect(env);

        const osc = ctx.createOscillator();
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(freq, t);
        osc.connect(filt);

        this._connectOut(env, n.pan, end);
        osc.start(t); osc.stop(end + 0.01);
        break;
      }

      case 108: {
        // GM 108: Kalimba — warm sine body + short metallic FM-style 6x tine ping.
        const end = t + Math.min(1.0, Math.max(0.14, n.duration + 0.12));
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.42, t + 0.003);
        env.gain.exponentialRampToValueAtTime(0.0008, end);

        const body = ctx.createOscillator();
        body.type = 'triangle';
        body.frequency.setValueAtTime(freq, t);
        body.connect(env);

        const tineEnd = Math.min(end, t + 0.055);
        const tine = ctx.createOscillator();
        tine.type = 'sine';
        tine.frequency.setValueAtTime(Math.min(9000, freq * 5.8), t);
        const tg = ctx.createGain();
        tg.gain.setValueAtTime(0.24, t);
        tg.gain.exponentialRampToValueAtTime(0.001, tineEnd);
        tine.connect(tg);
        tg.connect(env);

        this._connectOut(env, n.pan, end);
        body.start(t); body.stop(end + 0.01);
        tine.start(t); tine.stop(tineEnd + 0.005);
        break;
      }

      case 115: {
        // GM 115: Woodblock — crisp hollow pitched wooden knock.
        const end = t + 0.085;
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.44, t + 0.002);
        env.gain.exponentialRampToValueAtTime(0.0008, end);

        const wbFreq = Math.max(380, Math.min(2400, freq * 2));
        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(wbFreq * 1.08, t);
        osc.frequency.exponentialRampToValueAtTime(wbFreq, t + 0.018);
        osc.connect(env);

        const h2 = ctx.createOscillator();
        h2.type = 'triangle';
        h2.frequency.setValueAtTime(wbFreq * 2.42, t);
        const hg = ctx.createGain();
        hg.gain.setValueAtTime(0.25, t);
        hg.gain.exponentialRampToValueAtTime(0.001, t + 0.025);
        h2.connect(hg);
        hg.connect(env);

        this._connectOut(env, n.pan, end);
        osc.start(t); osc.stop(end + 0.005);
        h2.start(t); h2.stop(t + 0.03);
        break;
      }

      case 116: {
        // GM 116: Taiko Drum — deep cinematic taiko strike + mallet skin burst.
        const base = Math.max(48, Math.min(240, freq * 0.5));
        const end = t + 0.42;
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.58, t + 0.005);
        env.gain.exponentialRampToValueAtTime(0.0008, end);

        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(base * 1.48, t);
        osc.frequency.exponentialRampToValueAtTime(base, t + 0.07);
        osc.connect(env);

        this._addNoiseTransient(env, t, 0.055, amp * 0.25, base * 4.5);
        this._connectOut(env, n.pan, end);
        osc.start(t); osc.stop(end + 0.01);
        break;
      }

      case 117: {
        // GM 117: Melodic Tom — punchy 90s pitched synth/acoustic tom.
        const base = Math.max(65, Math.min(520, freq));
        const end = t + 0.26;
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.48, t + 0.003);
        env.gain.exponentialRampToValueAtTime(0.0008, end);

        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(base * 1.6, t);
        osc.frequency.exponentialRampToValueAtTime(base * 0.85, t + 0.12);
        osc.connect(env);

        this._addNoiseTransient(env, t, 0.028, amp * 0.16, 1200);
        this._connectOut(env, n.pan, end);
        osc.start(t); osc.stop(end + 0.01);
        break;
      }

      default: {
        // General MIDI fallback (FM-like filtered triangle/saw).
        const end = t + Math.min(2.5, Math.max(0.08, n.duration + 0.08));
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(amp * 0.3, t + 0.01);
        env.gain.exponentialRampToValueAtTime(0.0008, end);
        const osc = ctx.createOscillator();
        osc.type = n.program >= 80 && n.program < 96 ? 'sawtooth' : 'triangle';
        osc.frequency.setValueAtTime(freq, t);
        osc.connect(env);
        this._connectOut(env, n.pan, end);
        osc.start(t); osc.stop(end + 0.01);
        break;
      }
    }
  }

  _playDrum(freq, amp, pan, t, dur) {
    const end = t + dur;
    const env = this.ctx.createGain();
    env.gain.setValueAtTime(amp * 0.35, t);
    env.gain.exponentialRampToValueAtTime(0.001, end);
    this._addNoiseTransient(env, t, dur, 1, Math.max(400, Math.min(5000, freq * 4)));
    this._connectOut(env, pan, end);
  }

  _addNoiseTransient(dest, t, dur, level, centerHz) {
    if (!this._noiseBuffer) return;
    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = this._noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(centerHz, t);
    bp.Q.value = 1.2;
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(level, t);
    ng.gain.exponentialRampToValueAtTime(0.001, t + dur);
    src.connect(bp);
    bp.connect(ng);
    ng.connect(dest);
    src.start(t);
    src.stop(t + dur + 0.005);
  }
}
