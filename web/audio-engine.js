/* MusicQuiz Web Audio Engine
 * Handles iOS Safari gesture unlock, LRU AudioBuffer cache, loudness matching,
 * StereoPanner L/R hard-panning, Dual Blend mixing, 24 dB/oct EQ filters,
 * Reverse playback, Pitch/Speed Warp, and master limiting.
 */

(function (global) {
  "use strict";

  const LRU_MAX_BUFFERS = 20;
  const TARGET_RMS_DB = -14.0;

  function rmsGain(rmsDb, extraScale) {
    if (!Number.isFinite(rmsDb)) return 0.7 * (extraScale || 1.0);
    const diffDb = Math.max(-12, Math.min(10, TARGET_RMS_DB - rmsDb));
    return Math.pow(10, diffDb / 20) * (extraScale || 1.0);
  }

  function sliceAudioBuffer(ctx, srcBuffer, startSec, durationSec) {
    const sr = srcBuffer.sampleRate;
    const s0 = Math.max(0, Math.min(srcBuffer.length - 1, Math.floor(startSec * sr)));
    const s1 = Math.max(s0 + 1, Math.min(srcBuffer.length, Math.ceil((startSec + durationSec) * sr)));
    const len = s1 - s0;
    const out = ctx.createBuffer(srcBuffer.numberOfChannels, len, sr);
    for (let ch = 0; ch < srcBuffer.numberOfChannels; ch++) {
      out.getChannelData(ch).set(srcBuffer.getChannelData(ch).subarray(s0, s1));
    }
    return out;
  }

  function reverseAudioBuffer(ctx, srcBuffer) {
    const rev = ctx.createBuffer(srcBuffer.numberOfChannels, srcBuffer.length, srcBuffer.sampleRate);
    for (let ch = 0; ch < srcBuffer.numberOfChannels; ch++) {
      const src = srcBuffer.getChannelData(ch);
      const dst = rev.getChannelData(ch);
      for (let i = 0, j = src.length - 1; i < src.length; i++, j--) {
        dst[i] = src[j];
      }
    }
    return rev;
  }

  class MusicAudioEngine {
    constructor(storage) {
      this.storage = storage;
      this.ctx = null;
      this.limiter = null;
      this.bufferCache = new Map(); // relPath -> AudioBuffer
      this.activeNodes = [];
      this.rafId = null;
      this.playStartCtxTime = 0;
      this.playDurationSec = 0;
      this.onProgress = null;
      this.onEnded = null;
      this.isPlaying = false;
    }

    ensureContext() {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        this.ctx = new AudioCtx();
        this.limiter = this.ctx.createDynamicsCompressor();
        this.limiter.threshold.value = -3;
        this.limiter.knee.value = 6;
        this.limiter.ratio.value = 12;
        this.limiter.attack.value = 0.003;
        this.limiter.release.value = 0.12;
        this.limiter.connect(this.ctx.destination);
      }
      if (this.ctx.state === "suspended" || this.ctx.state === "interrupted") {
        // Must be called synchronously inside user tap handler for iOS Safari
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    async loadBuffer(relPath) {
      const ctx = this.ensureContext();
      if (this.bufferCache.has(relPath)) {
        const cached = this.bufferCache.get(relPath);
        // Move to most-recently-used
        this.bufferCache.delete(relPath);
        this.bufferCache.set(relPath, cached);
        return cached;
      }

      const raw = await this.storage.loadAudioArrayBuffer(relPath);
      const decoded = await ctx.decodeAudioData(raw.slice(0));

      this.bufferCache.set(relPath, decoded);
      while (this.bufferCache.size > LRU_MAX_BUFFERS) {
        const oldestKey = this.bufferCache.keys().next().value;
        this.bufferCache.delete(oldestKey);
      }
      return decoded;
    }

    prefetch(relPaths) {
      if (!this.ctx) return;
      for (const p of relPaths) {
        if (p && !this.bufferCache.has(p)) {
          this.loadBuffer(p).catch(() => {});
        }
      }
    }

    stop() {
      if (this.rafId !== null) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
      const nodes = this.activeNodes;
      this.activeNodes = [];
      for (const src of nodes) {
        try {
          src.onended = null;
          src.stop();
        } catch (_err) {}
        try {
          src.disconnect();
        } catch (_err) {}
      }
      this.isPlaying = false;
      if (this.onProgress) this.onProgress(0, 0);
    }

    _connectSourceWithFade(buffer, opts) {
      const ctx = this.ensureContext();
      const {
        offset = 0,
        fileOffset = 0,
        clipDuration = 0,
        duration = 5,
        playbackRate = 1.0,
        gainValue = 0.85,
        pan = 0,
        eq = null,
        reversed = false,
      } = opts;

      let useBuf = buffer;
      let localOffset = offset;
      if (reversed) {
        if (fileOffset > 0 || (clipDuration > 0 && clipDuration + 0.5 < buffer.duration)) {
          const segDur = clipDuration > 0 ? clipDuration : Math.min(12, buffer.duration - fileOffset);
          useBuf = reverseAudioBuffer(ctx, sliceAudioBuffer(ctx, buffer, fileOffset, segDur));
        } else {
          useBuf = reverseAudioBuffer(ctx, buffer);
        }
      } else {
        localOffset = fileOffset + offset;
      }
      const src = ctx.createBufferSource();
      src.buffer = useBuf;
      src.playbackRate.value = playbackRate;

      const gain = ctx.createGain();
      const now = ctx.currentTime + 0.015;
      const playWallDur = Math.max(0.15, duration);
      const fade = Math.min(0.06, playWallDur * 0.15);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(gainValue, now + fade);
      gain.gain.setValueAtTime(gainValue, Math.max(now + fade, now + playWallDur - fade));
      gain.gain.linearRampToValueAtTime(0.0001, now + playWallDur);

      let tail = src;

      if (eq === "treble") {
        // 24 dB/oct highpass above 3.2 kHz
        const hp1 = ctx.createBiquadFilter();
        hp1.type = "highpass";
        hp1.frequency.value = 3200;
        hp1.Q.value = 0.707;
        const hp2 = ctx.createBiquadFilter();
        hp2.type = "highpass";
        hp2.frequency.value = 3200;
        hp2.Q.value = 0.707;
        const makeup = ctx.createGain();
        makeup.gain.value = 2.4;
        tail.connect(hp1);
        hp1.connect(hp2);
        hp2.connect(makeup);
        tail = makeup;
      } else if (eq === "bass") {
        // 24 dB/oct lowpass below 320 Hz
        const lp1 = ctx.createBiquadFilter();
        lp1.type = "lowpass";
        lp1.frequency.value = 320;
        lp1.Q.value = 0.707;
        const lp2 = ctx.createBiquadFilter();
        lp2.type = "lowpass";
        lp2.frequency.value = 320;
        lp2.Q.value = 0.707;
        const makeup = ctx.createGain();
        makeup.gain.value = 1.6;
        tail.connect(lp1);
        lp1.connect(lp2);
        lp2.connect(makeup);
        tail = makeup;
      } else if (eq === "telephone") {
        const bp1 = ctx.createBiquadFilter();
        bp1.type = "bandpass";
        bp1.frequency.value = 1200;
        bp1.Q.value = 1.6;
        const bp2 = ctx.createBiquadFilter();
        bp2.type = "bandpass";
        bp2.frequency.value = 1200;
        bp2.Q.value = 1.6;
        const makeup = ctx.createGain();
        makeup.gain.value = 2.2;
        tail.connect(bp1);
        bp1.connect(bp2);
        bp2.connect(makeup);
        tail = makeup;
      }

      if (pan !== 0 && typeof ctx.createStereoPanner === "function") {
        const panner = ctx.createStereoPanner();
        panner.pan.value = Math.max(-1, Math.min(1, pan));
        tail.connect(panner);
        tail = panner;
      }

      tail.connect(gain);
      gain.connect(this.limiter);

      const bufDur = useBuf.duration;
      const neededBufDur = playWallDur * playbackRate;
      const maxEnd = !reversed && clipDuration > 0 ? Math.min(bufDur, fileOffset + clipDuration) : bufDur;
      const safeOffset = Math.max(0, Math.min(Math.max(0, maxEnd - neededBufDur - 0.05), localOffset));

      src.start(now, safeOffset, Math.min(neededBufDur + 0.05, bufDur - safeOffset));
      return { src, startTime: now, wallDuration: playWallDur };
    }

    _trackPlayback(startTime, wallDuration, primarySrc) {
      this.playStartCtxTime = startTime;
      this.playDurationSec = wallDuration;
      this.isPlaying = true;

      const tick = () => {
        if (!this.isPlaying || !this.ctx) return;
        const elapsed = Math.max(0, this.ctx.currentTime - this.playStartCtxTime);
        if (this.onProgress) this.onProgress(Math.min(elapsed, this.playDurationSec), this.playDurationSec);
        if (elapsed < this.playDurationSec + 0.08) {
          this.rafId = requestAnimationFrame(tick);
        }
      };
      this.rafId = requestAnimationFrame(tick);

      primarySrc.onended = () => {
        if (this.activeNodes.includes(primarySrc)) {
          this.stop();
          if (this.onEnded) this.onEnded();
        }
      };
    }

    async playTracks(specs) {
      // specs: array of { file, rmsDb, offset, duration, pan, eq, reversed, playbackRate, scale }
      this.stop();
      const ctx = this.ensureContext();
      if (ctx.state === "suspended") {
        await ctx.resume().catch(() => {});
      }

      const buffers = await Promise.all(specs.map((s) => this.loadBuffer(s.file)));
      const scale = specs.length > 1 ? 0.62 : 0.90;

      let primary = null;
      for (let i = 0; i < specs.length; i++) {
        const s = specs[i];
        const info = this._connectSourceWithFade(buffers[i], {
          offset: s.offset || 0,
          fileOffset: s.fileOffset || 0,
          clipDuration: s.clipDuration || 0,
          duration: s.duration || 5,
          playbackRate: s.playbackRate || 1.0,
          gainValue: rmsGain(s.rmsDb, s.scale || scale),
          pan: s.pan || 0,
          eq: s.eq || null,
          reversed: Boolean(s.reversed),
        });
        this.activeNodes.push(info.src);
        if (!primary || info.wallDuration > primary.wallDuration) {
          primary = info;
        }
      }
      if (primary) {
        this._trackPlayback(primary.startTime, primary.wallDuration, primary.src);
      }
    }

    async playStereoTest(onStep) {
      this.stop();
      const ctx = this.ensureContext();
      if (ctx.state === "suspended") await ctx.resume().catch(() => {});

      const playBeep = (freq, pan, delay, dur) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const panner = ctx.createStereoPanner();
        osc.type = "sine";
        osc.frequency.value = freq;
        panner.pan.value = pan;

        const t0 = ctx.currentTime + delay;
        gain.gain.setValueAtTime(0.0001, t0);
        gain.gain.linearRampToValueAtTime(0.28, t0 + 0.025);
        gain.gain.setValueAtTime(0.28, t0 + dur - 0.04);
        gain.gain.linearRampToValueAtTime(0.0001, t0 + dur);

        osc.connect(panner);
        panner.connect(gain);
        gain.connect(this.limiter);
        osc.start(t0);
        osc.stop(t0 + dur + 0.02);
        this.activeNodes.push(osc);
      };

      if (onStep) onStep("Testing LEFT ear…");
      playBeep(523.25, -1.0, 0.05, 0.45);
      setTimeout(() => {
        if (onStep) onStep("Testing RIGHT ear…");
      }, 650);
      playBeep(659.25, 1.0, 0.65, 0.45);
      setTimeout(() => {
        if (onStep) onStep("L / R test complete.");
      }, 1250);
    }
  }

  global.MusicAudioEngine = MusicAudioEngine;
})(window);
