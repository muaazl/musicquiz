/* MusicQuiz Standalone In-Browser Music Analyzer
 * Pure vanilla JS (zero dependencies). Runs locally in Safari/Chrome/Node so
 * users can pick music files right in the UI on static hosts (GitHub Pages / PWA)
 * without needing a backend server.
 *
 * Extracts:
 *   - ID3v2 title/artist/album + embedded APIC cover art (or classic monogram)
 *   - Non-silent 10s clips sampled on a 30s stride (matching PC segmenter)
 *   - Pitch/Harmony (12-bin chroma mean+std, pitch register quantiles, Krumhansl key)
 *   - Treble/Brightness (centroid, rolloff 85/95, 5-band full-rate energy, 6-band contrast, ZCR)
 *   - Rhythm/Timbre (16 log-mel band mean+std, spectral flux onset, autocorrelation BPM, rms_db)
 *   - Multi-lens top-25 distinct-track neighbor graphs (hybrid, pitch, treble, vibe)
 */

(function (root) {
  "use strict";

  const KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
  const KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
  const PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FREQ_BANDS = [
    [20, 80],
    [80, 250],
    [250, 2000],
    [2000, 6000],
    [6000, 16000],
  ];
  const FALLBACK_PALETTE = [
    [61, 79, 95],
    [92, 68, 63],
    [68, 92, 74],
    [84, 74, 96],
    [102, 86, 62],
    [58, 84, 84],
    [94, 72, 82],
    [74, 78, 86],
  ];
  const LENS_NAMES = ["hybrid", "pitch", "treble", "vibe"];

  function hashString(str) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
  }

  function slugTrackId(name, size) {
    const stem = String(name || "track").replace(/\.[^.]+$/, "");
    const safe = stem.replace(/[^a-zA-Z0-9]+/g, "-").replace(/^-+|-+$/g, "").toLowerCase().slice(0, 28);
    const digest = hashString(`${name}|${size}`);
    return safe ? `${safe}-${digest}` : `track-${digest}`;
  }

  function parseFilenameArtistTitle(filename) {
    const stem = String(filename || "Untitled").replace(/\.[^.]+$/, "").replace(/\s+/g, " ").trim();
    const sep = stem.indexOf(" - ");
    if (sep > 0) {
      return {
        artist: stem.slice(0, sep).trim() || "Unknown Artist",
        title: stem.slice(sep + 3).trim() || "Untitled",
      };
    }
    return { artist: "Unknown Artist", title: stem || "Untitled" };
  }

  function decodeId3Text(bytes, encoding) {
    if (!bytes || bytes.length === 0) return "";
    let enc = "latin1";
    if (encoding === 1 || encoding === 2) {
      if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
        enc = "utf-16le";
        bytes = bytes.subarray(2);
      } else if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
        enc = "utf-16be";
        bytes = bytes.subarray(2);
      } else {
        enc = encoding === 2 ? "utf-16be" : "utf-16le";
      }
    } else if (encoding === 3) {
      enc = "utf-8";
    }
    try {
      const dec = new TextDecoder(enc);
      return dec.decode(bytes).replace(/\0+$/g, "").replace(/\0/g, " / ").trim();
    } catch (_e) {
      let out = "";
      for (let i = 0; i < bytes.length; i++) {
        if (bytes[i] !== 0) out += String.fromCharCode(bytes[i]);
      }
      return out.trim();
    }
  }

  function findNullTerminator(bytes, start, isWide) {
    if (isWide) {
      for (let i = start; i + 1 < bytes.length; i += 2) {
        if (bytes[i] === 0 && bytes[i + 1] === 0) return i;
      }
    } else {
      for (let i = start; i < bytes.length; i++) {
        if (bytes[i] === 0) return i;
      }
    }
    return -1;
  }

  function readSynchsafe(b, off) {
    return ((b[off] & 0x7f) << 21) | ((b[off + 1] & 0x7f) << 14) | ((b[off + 2] & 0x7f) << 7) | (b[off + 3] & 0x7f);
  }

  function readUint32BE(b, off) {
    return ((b[off] << 24) >>> 0) + (b[off + 1] << 16) + (b[off + 2] << 8) + b[off + 3];
  }

  function parseId3Tags(arrayBuffer, filename) {
    const fallback = parseFilenameArtistTitle(filename);
    const meta = { title: fallback.title, artist: fallback.artist, album: "", coverBytes: null, coverMime: "image/jpeg" };
    if (!arrayBuffer || arrayBuffer.byteLength < 10) return meta;
    const b = new Uint8Array(arrayBuffer);
    if (b[0] !== 0x49 || b[1] !== 0x44 || b[2] !== 0x33) return meta; // "ID3"

    const major = b[3];
    if (major < 3 || major > 4) return meta;
    const tagSize = readSynchsafe(b, 6);
    const end = Math.min(b.length, 10 + tagSize);
    let pos = 10;

    while (pos + 10 <= end) {
      const id = String.fromCharCode(b[pos], b[pos + 1], b[pos + 2], b[pos + 3]);
      if (!/^[A-Z0-9]{4}$/.test(id)) break;
      const frameSize = major === 4 ? readSynchsafe(b, pos + 4) : readUint32BE(b, pos + 4);
      if (frameSize <= 0 || pos + 10 + frameSize > end) break;
      const payload = b.subarray(pos + 10, pos + 10 + frameSize);
      pos += 10 + frameSize;

      if (payload.length < 2) continue;
      const encoding = payload[0];
      if (id === "TIT2") {
        const t = decodeId3Text(payload.subarray(1), encoding);
        if (t) meta.title = t;
      } else if (id === "TPE1") {
        const a = decodeId3Text(payload.subarray(1), encoding);
        if (a) meta.artist = a;
      } else if (id === "TALB") {
        const al = decodeId3Text(payload.subarray(1), encoding);
        if (al) meta.album = al;
      } else if (id === "APIC" && !meta.coverBytes) {
        const mimeEnd = findNullTerminator(payload, 1, false);
        if (mimeEnd < 0 || mimeEnd + 2 >= payload.length) continue;
        const mime = decodeId3Text(payload.subarray(1, mimeEnd), 0) || "image/jpeg";
        const isWide = encoding === 1 || encoding === 2;
        const descEnd = findNullTerminator(payload, mimeEnd + 2, isWide);
        const imgStart = descEnd >= 0 ? descEnd + (isWide ? 2 : 1) : mimeEnd + 2;
        if (imgStart < payload.length) {
          meta.coverBytes = payload.slice(imgStart);
          meta.coverMime = mime.toLowerCase().includes("png") ? "image/png" : "image/jpeg";
        }
      }
    }
    return meta;
  }

  async function makeCoverBlob(coverBytes, coverMime, artist, title, size) {
    const dim = size || 256;
    if (typeof document === "undefined") return null;

    const canvas = document.createElement("canvas");
    canvas.width = dim;
    canvas.height = dim;
    const ctx = canvas.getContext("2d");

    if (coverBytes && coverBytes.length > 0 && typeof createImageBitmap === "function") {
      try {
        const rawBlob = new Blob([coverBytes], { type: coverMime || "image/jpeg" });
        const bmp = await createImageBitmap(rawBlob);
        const side = Math.min(bmp.width, bmp.height);
        const sx = (bmp.width - side) / 2;
        const sy = (bmp.height - side) / 2;
        ctx.drawImage(bmp, sx, sy, side, side, 0, 0, dim, dim);
        bmp.close();
        return await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.82));
      } catch (_err) {
        // Fall through to monogram generator
      }
    }

    const seed = parseInt(hashString(`${artist}|${title}`).slice(0, 2), 16) || 0;
    const [r, g, b] = FALLBACK_PALETTE[seed % FALLBACK_PALETTE.length];
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.fillRect(0, 0, dim, dim);

    const pad = 14;
    ctx.strokeStyle = `rgb(${Math.min(255, r + 48)},${Math.min(255, g + 48)},${Math.min(255, b + 48)})`;
    ctx.lineWidth = 2;
    ctx.strokeRect(pad, pad, dim - pad * 2, dim - pad * 2);

    const words = `${artist} ${title}`.split(/[^A-Za-z0-9]+/).filter(Boolean);
    const initials = words.length >= 2 ? (words[0][0] + words[1][0]).toUpperCase() : (words[0] || "MQ").slice(0, 2).toUpperCase();
    ctx.fillStyle = "#f2f2ee";
    ctx.font = "bold 72px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(initials, dim / 2, dim / 2 - 12);

    const cap = title.length > 21 ? title.slice(0, 20) + "…" : title;
    ctx.fillStyle = "#dcdcd6";
    ctx.font = "16px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.fillText(cap, dim / 2, dim - 42);

    return await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.82));
  }

  function downmixToMono(audioBuffer) {
    const ch = audioBuffer.numberOfChannels;
    const len = audioBuffer.length;
    const mono = new Float32Array(len);
    if (ch === 1) {
      mono.set(audioBuffer.getChannelData(0));
      return mono;
    }
    const c0 = audioBuffer.getChannelData(0);
    const c1 = audioBuffer.getChannelData(1);
    for (let i = 0; i < len; i++) {
      mono[i] = 0.5 * (c0[i] + c1[i]);
    }
    return mono;
  }

  function percentile(values, p) {
    if (!values || values.length === 0) return 0;
    const arr = Array.from(values).sort((a, b) => a - b);
    const idx = Math.max(0, Math.min(arr.length - 1, (p / 100) * (arr.length - 1)));
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    const frac = idx - lo;
    return arr[lo] * (1 - frac) + arr[hi] * frac;
  }

  function selectNonSilentSegments(mono, sr, clipDuration, strideSeconds, maxClips, minSeparation) {
    const cDur = clipDuration || 10.0;
    const stride = strideSeconds || 30.0;
    const cap = maxClips || 10;
    const minSep = minSeparation || 15.0;
    const duration = mono.length / sr;
    if (duration <= 0.5) return [];

    const actualDur = Math.min(cDur, duration);
    if (duration <= cDur + 2.0) {
      let sq = 0;
      for (let i = 0; i < mono.length; i++) sq += mono[i] * mono[i];
      return [{ index: 0, startSec: 0, durationSec: actualDur, rmsMean: Math.sqrt(sq / mono.length) }];
    }

    const frameSec = 0.5;
    const frameLen = Math.max(1, Math.round(frameSec * sr));
    const nFrames = Math.floor(mono.length / frameLen);
    if (nFrames < 2) {
      return [{ index: 0, startSec: 0, durationSec: actualDur, rmsMean: 0.1 }];
    }

    const frameRms = new Float64Array(nFrames);
    const active = [];
    for (let f = 0; f < nFrames; f++) {
      let sq = 0;
      const base = f * frameLen;
      for (let i = 0; i < frameLen; i++) {
        const s = mono[base + i];
        sq += s * s;
      }
      const r = Math.sqrt(sq / frameLen);
      frameRms[f] = r;
      if (r > 1e-4) active.push(r);
    }

    const refRms = active.length > 0 ? percentile(active, 75) : 1e-4;
    const framesPerClip = Math.max(1, Math.round(actualDur / frameSec));
    const maxStart = Math.max(0, duration - actualDur);

    function runPass(minMeanAbs, minMeanRel, minSubAbs, minSubRel, maxQuietFrac) {
      const minMean = Math.max(minMeanAbs, minMeanRel * refRms);
      const minSub = Math.max(minSubAbs, minSubRel * refRms);
      const out = [];

      for (let bandStart = 0; bandStart <= maxStart; bandStart += stride) {
        const bandEnd = Math.min(maxStart, bandStart + stride);
        const minAllowed = out.length > 0 ? out[out.length - 1].startSec + minSep : 0;
        let best = null;
        let bestScore = -1;

        for (let t = Math.max(bandStart, minAllowed); t <= bandEnd + 1e-6; t += 1.0) {
          const f0 = Math.round(t / frameSec);
          const f1 = Math.min(nFrames, f0 + framesPerClip);
          if (f1 <= f0) continue;
          let sum = 0;
          let quiet = 0;
          const sub = [];
          for (let fi = f0; fi < f1; fi++) {
            const rv = frameRms[fi];
            sum += rv;
            if (rv < minSub) quiet++;
            sub.push(rv);
          }
          const mean = sum / sub.length;
          const quietFrac = quiet / sub.length;
          if (mean >= minMean && quietFrac <= maxQuietFrac) {
            const lowP = percentile(sub, 15);
            const score = (1 - quietFrac) * 0.55 + Math.min(1, mean / (refRms + 1e-8)) * 0.30 + Math.min(1, lowP / (refRms + 1e-8)) * 0.15;
            if (score > bestScore) {
              bestScore = score;
              best = { index: 0, startSec: Math.round(t * 100) / 100, durationSec: actualDur, rmsMean: mean };
            }
          }
        }
        if (best) out.push(best);
      }
      return out;
    }

    let selected = runPass(0.012, 0.28, 0.006, 0.15, 0.25);
    if (selected.length === 0) {
      selected = runPass(0.004, 0.12, 0.002, 0.06, 0.45);
    }
    if (selected.length === 0) {
      let bestR = -1;
      let bestT = 0;
      for (let i = 0; i <= Math.max(0, nFrames - framesPerClip); i++) {
        let sum = 0;
        for (let j = i; j < i + framesPerClip; j++) sum += frameRms[j];
        const m = sum / framesPerClip;
        if (m > bestR) {
          bestR = m;
          bestT = Math.min(i * frameSec, maxStart);
        }
      }
      selected = [{ index: 0, startSec: Math.round(bestT * 100) / 100, durationSec: actualDur, rmsMean: Math.max(0, bestR) }];
    }

    if (selected.length > cap) {
      const trimmed = [];
      for (let i = 0; i < cap; i++) {
        const idx = Math.round((i * (selected.length - 1)) / (cap - 1));
        trimmed.push(selected[idx]);
      }
      selected = trimmed;
    }
    for (let i = 0; i < selected.length; i++) selected[i].index = i;
    return selected;
  }

  /* Iterative Cooley-Tukey Radix-2 FFT (power-of-two size N) */
  function createFft(n) {
    const bitRev = new Uint32Array(n);
    const bits = Math.log2(n) | 0;
    for (let i = 0; i < n; i++) {
      let x = i;
      let r = 0;
      for (let b = 0; b < bits; b++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
      }
      bitRev[i] = r;
    }
    const hann = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
    }
    const re = new Float64Array(n);
    const im = new Float64Array(n);

    return function magnitudeSpectrum(frame) {
      for (let i = 0; i < n; i++) {
        const idx = bitRev[i];
        re[i] = (idx < frame.length ? frame[idx] : 0) * hann[idx];
        im[i] = 0;
      }
      for (let len = 2; len <= n; len <<= 1) {
        const half = len >> 1;
        const ang = (-2 * Math.PI) / len;
        const wStepRe = Math.cos(ang);
        const wStepIm = Math.sin(ang);
        for (let i = 0; i < n; i += len) {
          let wRe = 1;
          let wIm = 0;
          for (let j = 0; j < half; j++) {
            const uRe = re[i + j];
            const uIm = im[i + j];
            const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
            const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
            re[i + j] = uRe + vRe;
            im[i + j] = uIm + vIm;
            re[i + j + half] = uRe - vRe;
            im[i + j + half] = uIm - vIm;
            const nextRe = wRe * wStepRe - wIm * wStepIm;
            wIm = wRe * wStepIm + wIm * wStepRe;
            wRe = nextRe;
          }
        }
      }
      const nBins = (n >> 1) + 1;
      const mag = new Float32Array(nBins);
      for (let k = 0; k < nBins; k++) {
        mag[k] = Math.hypot(re[k], im[k]);
      }
      return mag;
    };
  }

  function estimateKey(chromaMean) {
    let m = 0;
    for (let i = 0; i < 12; i++) m += chromaMean[i];
    m /= 12;
    let norm = 0;
    const c = new Float64Array(12);
    for (let i = 0; i < 12; i++) {
      c[i] = chromaMean[i] - m;
      norm += c[i] * c[i];
    }
    norm = Math.sqrt(norm);
    if (norm < 1e-8) return "?";
    for (let i = 0; i < 12; i++) c[i] /= norm;

    let bestScore = -2;
    let bestLabel = "?";
    const corr = (tmpl, shift) => {
      let tm = 0;
      for (let i = 0; i < 12; i++) tm += tmpl[i];
      tm /= 12;
      let tn = 0;
      let dot = 0;
      for (let i = 0; i < 12; i++) {
        const tv = tmpl[(i - shift + 12) % 12] - tm;
        tn += tv * tv;
        dot += c[i] * tv;
      }
      return dot / (Math.sqrt(tn) + 1e-8);
    };

    for (let shift = 0; shift < 12; shift++) {
      const sm = corr(KS_MAJOR, shift);
      if (sm > bestScore) {
        bestScore = sm;
        bestLabel = PITCH_CLASSES[shift];
      }
      const sn = corr(KS_MINOR, shift);
      if (sn > bestScore) {
        bestScore = sn;
        bestLabel = `${PITCH_CLASSES[shift]}m`;
      }
    }
    return bestLabel;
  }

  function extractClipFeatures(mono, sr, startSec, durSec) {
    const s0 = Math.max(0, Math.round(startSec * sr));
    const s1 = Math.min(mono.length, s0 + Math.round(durSec * sr));
    const segLen = Math.max(1, s1 - s0);
    const seg = mono.subarray(s0, s1);

    let sqSum = 0;
    for (let i = 0; i < segLen; i++) sqSum += seg[i] * seg[i];
    const rmsLin = Math.sqrt(sqSum / segLen);
    const rmsDb = 20 * Math.log10(Math.max(rmsLin, 1e-8));

    const nFft = 2048;
    const hop = 1024;
    const nBins = (nFft >> 1) + 1;
    const magFn = createFft(nFft);
    const binHz = sr / nFft;

    // Precompute chroma pitch-class map for bins in [65 Hz, 4000 Hz]
    const binPitchClass = new Int8Array(nBins).fill(-1);
    for (let k = 1; k < nBins; k++) {
      const hz = k * binHz;
      if (hz >= 65 && hz <= 4000) {
        const midi = 69 + 12 * Math.log2(hz / 440);
        binPitchClass[k] = ((Math.round(midi) % 12) + 12) % 12;
      }
    }

    // Precompute 16 log-spaced spectral bands for timbre
    const nMel = 16;
    const melEdges = [];
    const fMin = 50;
    const fMax = Math.min(16000, sr * 0.49);
    const melLo = 2595 * Math.log10(1 + fMin / 700);
    const melHi = 2595 * Math.log10(1 + fMax / 700);
    for (let b = 0; b <= nMel; b++) {
      const m = melLo + (b / nMel) * (melHi - melLo);
      melEdges.push(700 * (Math.pow(10, m / 2595) - 1));
    }
    const melBinStart = new Int32Array(nMel);
    const melBinEnd = new Int32Array(nMel);
    for (let b = 0; b < nMel; b++) {
      melBinStart[b] = Math.max(1, Math.floor(melEdges[b] / binHz));
      melBinEnd[b] = Math.min(nBins - 1, Math.max(melBinStart[b] + 1, Math.ceil(melEdges[b + 1] / binHz)));
    }

    const chromaFrames = [];
    const melFrames = [];
    const centroids = [];
    const roll85s = [];
    const roll95s = [];
    const zcrs = [];
    const bandSum = new Float64Array(FREQ_BANDS.length);
    const contrastSum = new Float64Array(6);
    const fluxes = [];
    const logF0s = [];
    let voicedCount = 0;
    let prevMag = null;

    const frameBuf = new Float32Array(nFft);
    const nFrames = Math.max(1, Math.floor((segLen - nFft) / hop) + 1);
    const pitchMaxBin = Math.min(nBins - 1, Math.floor(2093 / binHz));
    const pitchMinBin = Math.max(1, Math.ceil(65 / binHz));

    for (let fi = 0; fi < nFrames; fi++) {
      const off = fi * hop;
      let zc = 0;
      for (let i = 0; i < nFft; i++) {
        const s = off + i < segLen ? seg[off + i] : 0;
        frameBuf[i] = s;
        if (i > 0 && ((s >= 0 && frameBuf[i - 1] < 0) || (s < 0 && frameBuf[i - 1] >= 0))) zc++;
      }
      zcrs.push(zc / nFft);

      const mag = magFn(frameBuf);
      let magSum = 0;
      let weightedSum = 0;
      let totalPow = 0;
      const chroma = new Float32Array(12);
      let peakMag = 0;
      let peakBin = 0;

      for (let k = 1; k < nBins; k++) {
        const m = mag[k];
        const hz = k * binHz;
        const p = m * m;
        magSum += m;
        weightedSum += m * hz;
        totalPow += p;

        const pc = binPitchClass[k];
        if (pc >= 0) chroma[pc] += m;
        if (k >= pitchMinBin && k <= pitchMaxBin && m > peakMag) {
          peakMag = m;
          peakBin = k;
        }
      }

      if (peakMag > 0.5 && peakBin >= pitchMinBin) {
        logF0s.push(Math.log2(peakBin * binHz));
        voicedCount++;
      }

      // Normalize chroma per frame
      let cNorm = 0;
      for (let i = 0; i < 12; i++) cNorm += chroma[i] * chroma[i];
      cNorm = Math.sqrt(cNorm);
      if (cNorm > 1e-8) {
        for (let i = 0; i < 12; i++) chroma[i] /= cNorm;
      }
      chromaFrames.push(chroma);

      centroids.push(Math.log1p(weightedSum / (magSum + 1e-8)));

      // Rolloff 85% and 95%
      let cum = 0;
      let r85 = 0;
      let r95 = 0;
      const t85 = 0.85 * magSum;
      const t95 = 0.95 * magSum;
      for (let k = 1; k < nBins; k++) {
        cum += mag[k];
        if (!r85 && cum >= t85) r85 = k * binHz;
        if (!r95 && cum >= t95) {
          r95 = k * binHz;
          break;
        }
      }
      roll85s.push(Math.log1p(r85));
      roll95s.push(Math.log1p(r95));

      // 5 relative power bands
      for (let b = 0; b < FREQ_BANDS.length; b++) {
        const k0 = Math.max(1, Math.floor(FREQ_BANDS[b][0] / binHz));
        const k1 = Math.min(nBins - 1, Math.ceil(FREQ_BANDS[b][1] / binHz));
        let bp = 0;
        for (let k = k0; k <= k1; k++) bp += mag[k] * mag[k];
        bandSum[b] += bp / (totalPow + 1e-12);
      }

      // 6-band spectral contrast proxy (peak vs valley dB)
      for (let b = 0; b < 6; b++) {
        const fLo = 80 * Math.pow(2, b);
        const fHi = Math.min(sr * 0.49, fLo * 2);
        const k0 = Math.max(1, Math.floor(fLo / binHz));
        const k1 = Math.min(nBins - 1, Math.max(k0 + 1, Math.ceil(fHi / binHz)));
        let hi = 0;
        let lo = Infinity;
        for (let k = k0; k <= k1; k++) {
          const mv = mag[k];
          if (mv > hi) hi = mv;
          if (mv < lo) lo = mv;
        }
        contrastSum[b] += 20 * Math.log10((hi + 1e-6) / (lo + 1e-6));
      }

      // 16 log-mel band timbre energies
      const melVec = new Float32Array(nMel);
      for (let b = 0; b < nMel; b++) {
        let bp = 0;
        const k0 = melBinStart[b];
        const k1 = melBinEnd[b];
        for (let k = k0; k <= k1; k++) bp += mag[k] * mag[k];
        melVec[b] = Math.log10(bp / Math.max(1, k1 - k0 + 1) + 1e-10);
      }
      melFrames.push(melVec);

      // Spectral flux for onset / BPM
      if (prevMag) {
        let fl = 0;
        for (let k = 1; k < nBins; k++) {
          const d = mag[k] - prevMag[k];
          if (d > 0) fl += d;
        }
        fluxes.push(fl);
      }
      prevMag = mag;
    }

    const meanOf = (arr) => {
      if (!arr.length) return 0;
      let s = 0;
      for (let i = 0; i < arr.length; i++) s += arr[i];
      return s / arr.length;
    };
    const stdOf = (arr, m) => {
      if (!arr.length) return 0;
      let s = 0;
      for (let i = 0; i < arr.length; i++) {
        const d = arr[i] - m;
        s += d * d;
      }
      return Math.sqrt(s / arr.length);
    };

    const chromaMean = new Float32Array(12);
    const chromaStd = new Float32Array(12);
    for (let i = 0; i < 12; i++) {
      let s = 0;
      for (let f = 0; f < chromaFrames.length; f++) s += chromaFrames[f][i];
      chromaMean[i] = s / chromaFrames.length;
      let vs = 0;
      for (let f = 0; f < chromaFrames.length; f++) {
        const d = chromaFrames[f][i] - chromaMean[i];
        vs += d * d;
      }
      chromaStd[i] = Math.sqrt(vs / chromaFrames.length);
    }

    const melMean = new Float32Array(nMel);
    const melStd = new Float32Array(nMel);
    for (let b = 0; b < nMel; b++) {
      let s = 0;
      for (let f = 0; f < melFrames.length; f++) s += melFrames[f][b];
      melMean[b] = s / melFrames.length;
      let vs = 0;
      for (let f = 0; f < melFrames.length; f++) {
        const d = melFrames[f][b] - melMean[b];
        vs += d * d;
      }
      melStd[b] = Math.sqrt(vs / melFrames.length);
    }

    const voicedRatio = voicedCount / nFrames;
    const p25 = logF0s.length ? percentile(logF0s, 25) : 0;
    const p50 = logF0s.length ? percentile(logF0s, 50) : 0;
    const p75 = logF0s.length ? percentile(logF0s, 75) : 0;
    const pitchHz = logF0s.length ? Math.pow(2, p50) : 0;
    const pitchVec = [...chromaMean, ...chromaStd, p50, p25, p75, p75 - p25, voicedRatio];

    const cM = meanOf(centroids);
    const cS = stdOf(centroids, cM);
    const r85M = meanOf(roll85s);
    const r85S = stdOf(roll85s, r85M);
    const r95M = meanOf(roll95s);
    const r95S = stdOf(roll95s, r95M);
    const zM = meanOf(zcrs);
    const zS = stdOf(zcrs, zM);
    const bandsDb = Array.from(bandSum, (v) => 10 * Math.log10(Math.max(v / nFrames, 1e-12)));
    const contrasts = Array.from(contrastSum, (v) => v / nFrames);
    const trebleVec = [cM, cS, r85M, r85S, r95M, r95S, ...bandsDb, ...contrasts, zM, zS];

    // Brightness proxy matching PC analyzer logic
    const highEnergy = Math.max(0, Math.min(30, (bandsDb[3] + bandsDb[4]) / 2 + 30)) / 30;
    const brightnessRaw = 0.55 * (cM / Math.log1p(sr / 2)) + 0.45 * highEnergy;

    // Onset flux autocorrelation BPM estimate (70..180 BPM)
    const fluxMean = meanOf(fluxes);
    const fluxStd = stdOf(fluxes, fluxMean);
    const fluxRate = sr / hop;
    const minLag = Math.max(1, Math.floor((fluxRate * 60) / 180));
    const maxLag = Math.min(fluxes.length - 1, Math.ceil((fluxRate * 60) / 70));
    let bestLag = 0;
    let bestAc = -1;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let ac = 0;
      const count = fluxes.length - lag;
      for (let i = 0; i < count; i++) {
        ac += (fluxes[i] - fluxMean) * (fluxes[i + lag] - fluxMean);
      }
      ac /= Math.max(1, count);
      if (ac > bestAc) {
        bestAc = ac;
        bestLag = lag;
      }
    }
    const bpm = bestLag > 0 ? Math.round(((60 * fluxRate) / bestLag) * 10) / 10 : 120.0;
    const rhythmVec = [...melMean, ...melStd, bpm / 200, fluxMean, fluxStd];

    const sanitize = (arr) => arr.map((v) => (Number.isFinite(v) ? v : 0));

    return {
      pitchVec: sanitize(pitchVec),
      trebleVec: sanitize(trebleVec),
      rhythmVec: sanitize(rhythmVec),
      rmsDb: Number.isFinite(rmsDb) ? Math.round(rmsDb * 100) / 100 : -14,
      bpm: Number.isFinite(bpm) ? bpm : 120,
      key: estimateKey(chromaMean),
      pitchHz: Number.isFinite(pitchHz) ? Math.round(pitchHz * 10) / 10 : 0,
      brightnessRaw: Number.isFinite(brightnessRaw) ? brightnessRaw : 0.5,
    };
  }

  function robustStandardizeAndL2(matrix) {
    const n = matrix.length;
    if (n === 0) return [];
    const dim = matrix[0].length;
    const medians = new Float64Array(dim);
    const iqrs = new Float64Array(dim);
    if (n > 1) {
      const col = new Float64Array(n);
      for (let d = 0; d < dim; d++) {
        for (let i = 0; i < n; i++) col[i] = matrix[i][d];
        const sorted = Array.from(col).sort((a, b) => a - b);
        const q25 = percentile(sorted, 25);
        const q50 = percentile(sorted, 50);
        const q75 = percentile(sorted, 75);
        medians[d] = q50;
        const iqr = q75 - q25;
        iqrs[d] = iqr > 1e-6 ? iqr : 1.0;
      }
    } else {
      iqrs.fill(1.0);
    }

    return matrix.map((row) => {
      const out = new Float32Array(dim);
      let norm = 0;
      for (let d = 0; d < dim; d++) {
        const val = Math.max(-5, Math.min(5, (row[d] - medians[d]) / iqrs[d]));
        out[d] = val;
        norm += val * val;
      }
      norm = Math.sqrt(norm) || 1;
      for (let d = 0; d < dim; d++) out[d] /= norm;
      return out;
    });
  }

  function dotVec(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function buildClientLibrary(tracksData, topK) {
    const kLimit = topK || 25;
    const tracks = [];
    const flat = [];

    for (let tIdx = 0; tIdx < tracksData.length; tIdx++) {
      const td = tracksData[tIdx];
      const clipIds = [];
      for (const c of td.clips) {
        clipIds.push(flat.length);
        flat.push({ tIdx, clip: c });
      }
      tracks.push({
        id: td.id,
        title: td.title,
        artist: td.artist,
        album: td.album || "",
        cover: td.cover || "",
        duration: Math.round(td.duration * 10) / 10,
        clips: clipIds,
      });
    }

    const nClips = flat.length;
    const nTracks = tracks.length;
    if (nClips === 0) {
      return {
        version: 1,
        name: "MusicQuiz",
        generatedAt: new Date().toISOString(),
        hasMert: false,
        source: "browser-dsp",
        lenses: LENS_NAMES.slice(),
        tracks: [],
        clips: [],
      };
    }

    const pNorm = robustStandardizeAndL2(flat.map((f) => f.clip.pitchVec));
    const tNorm = robustStandardizeAndL2(flat.map((f) => f.clip.trebleVec));
    const rNorm = robustStandardizeAndL2(flat.map((f) => f.clip.rhythmVec));

    // Percentile brightness score 0..100
    const bVals = flat.map((f) => f.clip.brightnessRaw);
    const bOrder = bVals.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const trebleScores = new Array(nClips).fill(50);
    if (nClips > 1) {
      for (let rank = 0; rank < nClips; rank++) {
        trebleScores[bOrder[rank][1]] = Math.round((100 * rank) / (nClips - 1));
      }
    }

    const toScore = (s) => Math.round(Math.max(0, Math.min(1, (s + 0.25) / 1.15)) * 100);
    const actualK = Math.min(kLimit, Math.max(0, nTracks - 1));

    const clipEntries = flat.map((f, ci) => ({
      id: ci,
      track: f.tIdx,
      file: f.clip.file,
      fileOffset: Math.round(f.clip.startSec * 100) / 100,
      start: Math.round(f.clip.startSec * 10) / 10,
      duration: Math.round(f.clip.durationSec * 10) / 10,
      rms_db: f.clip.rmsDb,
      bpm: f.clip.bpm,
      key: f.clip.key,
      treble: trebleScores[ci],
      pitch_hz: f.clip.pitchHz,
      neighbors: { hybrid: [], pitch: [], treble: [], vibe: [] },
    }));

    for (let i = 0; i < nClips; i++) {
      const ownTrack = flat[i].tIdx;
      const bestByLens = {
        hybrid: new Map(),
        pitch: new Map(),
        treble: new Map(),
        vibe: new Map(),
      };

      for (let j = 0; j < nClips; j++) {
        const ot = flat[j].tIdx;
        if (ot === ownTrack) continue;
        const sp = dotVec(pNorm[i], pNorm[j]);
        const st = dotVec(tNorm[i], tNorm[j]);
        const sr = dotVec(rNorm[i], rNorm[j]);
        const scores = {
          hybrid: 0.35 * sp + 0.35 * st + 0.30 * sr,
          pitch: 0.65 * sp + 0.20 * sr + 0.15 * st,
          treble: 0.65 * st + 0.20 * sr + 0.15 * sp,
          vibe: 0.50 * sr + 0.25 * sp + 0.25 * st,
        };
        for (const lens of LENS_NAMES) {
          const prev = bestByLens[lens].get(ot);
          if (!prev || scores[lens] > prev.score) {
            bestByLens[lens].set(ot, { clipIdx: j, score: scores[lens] });
          }
        }
      }

      for (const lens of LENS_NAMES) {
        const sorted = Array.from(bestByLens[lens].entries())
          .sort((a, b) => b[1].score - a[1].score)
          .slice(0, actualK);
        clipEntries[i].neighbors[lens] = sorted.map(([ot, info]) => [ot, info.clipIdx, toScore(info.score)]);
      }
    }

    return {
      version: 1,
      name: "MusicQuiz",
      generatedAt: new Date().toISOString(),
      hasMert: false,
      source: "browser-dsp",
      lenses: LENS_NAMES.slice(),
      tracks,
      clips: clipEntries,
    };
  }

  async function analyzeFiles(fileList, storage, onProgress) {
    const allowedExt = /\.(mp3|m4a|flac|wav|ogg|opus|aac)$/i;
    const files = Array.from(fileList || []).filter((f) => allowedExt.test(f.name || ""));
    if (files.length === 0) {
      throw new Error("No supported audio files selected (.mp3, .m4a, .flac, .wav, .ogg, .opus).");
    }

    const AudioCtx = root.AudioContext || root.webkitAudioContext || (typeof OfflineAudioContext !== "undefined" ? OfflineAudioContext : null);
    if (!AudioCtx) throw new Error("Web Audio API is not available in this browser.");
    const ctx = new AudioCtx();

    const tracksData = [];
    const fileEntries = [];
    const total = files.length;

    try {
      for (let i = 0; i < total; i++) {
        const file = files[i];
        if (onProgress) onProgress(i, total, `Analyzing ${file.name}…`);

        const arrBuf = await file.arrayBuffer();
        const meta = parseId3Tags(arrBuf, file.name);
        const trackId = slugTrackId(file.name, file.size);
        const ext = (file.name.match(/\.[^.]+$/) || [".mp3"])[0].toLowerCase();
        const audioRel = `tracks/${trackId}${ext}`;
        const coverRel = `covers/${trackId}.jpg`;

        const decoded = await ctx.decodeAudioData(arrBuf.slice(0));
        const mono = downmixToMono(decoded);
        const sr = decoded.sampleRate;
        const segments = selectNonSilentSegments(mono, sr, 10.0, 30.0, 10, 15.0);

        const clips = segments.map((seg) => {
          const feats = extractClipFeatures(mono, sr, seg.startSec, seg.durationSec);
          return {
            file: audioRel,
            startSec: seg.startSec,
            durationSec: seg.durationSec,
            ...feats,
          };
        });

        const coverBlob = await makeCoverBlob(meta.coverBytes, meta.coverMime, meta.artist, meta.title, 256);
        fileEntries.push([audioRel, file]);
        if (coverBlob) fileEntries.push([coverRel, coverBlob]);

        tracksData.push({
          id: trackId,
          title: meta.title,
          artist: meta.artist,
          album: meta.album,
          cover: coverBlob ? coverRel : "",
          duration: decoded.duration,
          clips,
        });

        if (onProgress) onProgress(i + 1, total, `${meta.artist} — ${meta.title}`);
      }
    } finally {
      if (typeof ctx.close === "function") ctx.close().catch(() => {});
    }

    if (onProgress) onProgress(total, total, "Building similarity graph…");
    const library = buildClientLibrary(tracksData, 25);
    await storage.saveBrowserAnalyzedPack(library, fileEntries, onProgress);
    return library;
  }

  const api = {
    analyzeFiles,
    parseId3Tags,
    selectNonSilentSegments,
    extractClipFeatures,
    buildClientLibrary,
  };

  root.BrowserAnalyzer = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
