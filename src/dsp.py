"""Acoustic DSP feature extraction: pitch/harmony, treble/brightness, timbre, rhythm, loudness."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
from librosa.feature.rhythm import tempo as librosa_tempo
import numpy as np

# Krumhansl-Schmuckler key-finding templates
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Relative frequency bands (Hz) evaluated at full sample rate (44.1 kHz)
_FREQ_BANDS = [
    (20.0, 80.0),      # Sub
    (80.0, 250.0),     # Bass
    (250.0, 2000.0),   # Mid
    (2000.0, 6000.0),  # Presence / Lower treble
    (6000.0, 16000.0), # Brilliance / Upper treble
]


@dataclass
class DspFeatures:
    pitch: np.ndarray      # 35-d float32
    treble: np.ndarray     # 27-d float32
    rhythm: np.ndarray     # 65-d float32
    rms_db: float
    bpm: float
    key_label: str
    pitch_hz: float
    brightness_raw: float  # centroid + high-band energy proxy, percentile-normalized at build time


def _estimate_key(chroma_mean: np.ndarray) -> str:
    if np.all(chroma_mean == 0) or not np.all(np.isfinite(chroma_mean)):
        return "?"
    c = chroma_mean - chroma_mean.mean()
    c_norm = np.linalg.norm(c)
    if c_norm < 1e-8:
        return "?"
    c /= c_norm

    best_score = -2.0
    best_label = "?"
    for shift in range(12):
        maj = np.roll(_KS_MAJOR, shift)
        maj = (maj - maj.mean()) / (np.linalg.norm(maj - maj.mean()) + 1e-8)
        score_maj = float(np.dot(c, maj))
        if score_maj > best_score:
            best_score = score_maj
            best_label = _PITCH_CLASSES[shift]

        mn = np.roll(_KS_MINOR, shift)
        mn = (mn - mn.mean()) / (np.linalg.norm(mn - mn.mean()) + 1e-8)
        score_min = float(np.dot(c, mn))
        if score_min > best_score:
            best_score = score_min
            best_label = f"{_PITCH_CLASSES[shift]}m"
    return best_label


def _band_energies(mono_full: np.ndarray, sr_full: int) -> np.ndarray:
    n_fft = 2048
    hop = 512
    spec = np.abs(librosa.stft(mono_full, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr_full, n_fft=n_fft)
    total_power = float(np.mean(np.sum(spec, axis=0))) + 1e-12
    vals = []
    for f_lo, f_hi in _FREQ_BANDS:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if np.any(mask):
            band_power = float(np.mean(np.sum(spec[mask, :], axis=0))) + 1e-12
        else:
            band_power = 1e-12
        # Log ratio relative to total clip power (dB)
        vals.append(10.0 * np.log10(band_power / total_power))
    return np.asarray(vals, dtype=np.float32)


def extract_dsp_features(stereo: np.ndarray, sr: int = 44100) -> DspFeatures:
    """Extract pitch, treble, rhythm/timbre vectors and human-readable metadata from a clip."""
    if stereo.ndim == 2:
        mono_full = stereo.mean(axis=0).astype(np.float32, copy=False)
        rms_linear = float(np.sqrt(np.mean(stereo.astype(np.float64) ** 2)))
    else:
        mono_full = stereo.astype(np.float32, copy=False)
        rms_linear = float(np.sqrt(np.mean(mono_full.astype(np.float64) ** 2)))

    rms_db = float(20.0 * np.log10(max(rms_linear, 1e-8)))

    # Full-rate 5-band relative energy preserves treble up to 16 kHz
    bands = _band_energies(mono_full, sr)

    # 22,050 Hz mono for standard librosa descriptors
    target_sr = 22050
    if sr != target_sr:
        y = librosa.resample(mono_full, orig_sr=sr, target_sr=target_sr)
    else:
        y = mono_full
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    hop = 512
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))

    # --- Pitch & Harmony (35-d) ---
    chroma = librosa.feature.chroma_cqt(y=y, sr=target_sr, hop_length=hop)
    chroma_mean = chroma.mean(axis=1)
    chroma_std = chroma.std(axis=1)
    key_label = _estimate_key(chroma_mean)

    tonnetz = librosa.feature.tonnetz(chroma=chroma)
    tonnetz_mean = tonnetz.mean(axis=1)

    pitches, mags = librosa.piptrack(S=S, sr=target_sr, fmin=65.0, fmax=2093.0)
    top_idx = mags.argmax(axis=0)
    top_mag = mags[top_idx, np.arange(mags.shape[1])]
    top_pitch = pitches[top_idx, np.arange(mags.shape[1])]
    mag_thresh = float(np.median(top_mag)) if top_mag.size else 0.0
    voiced_mask = (top_pitch > 65.0) & (top_mag > max(mag_thresh, 1e-4))
    voiced_ratio = float(np.mean(voiced_mask)) if top_pitch.size else 0.0
    if np.any(voiced_mask):
        vp = top_pitch[voiced_mask]
        log_vp = np.log2(vp)
        p25, med, p75 = np.percentile(log_vp, [25, 50, 75])
        pitch_hz = float(2.0 ** med)
        pitch_stats = np.array([med, p25, p75, p75 - p25, voiced_ratio], dtype=np.float32)
    else:
        pitch_hz = 0.0
        pitch_stats = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    e_pitch = np.concatenate([chroma_mean, chroma_std, tonnetz_mean, pitch_stats]).astype(np.float32)

    # --- Treble & Frequency Balance (27-d) ---
    centroid = librosa.feature.spectral_centroid(S=S, sr=target_sr)[0]
    roll85 = librosa.feature.spectral_rolloff(S=S, sr=target_sr, roll_percent=0.85)[0]
    roll95 = librosa.feature.spectral_rolloff(S=S, sr=target_sr, roll_percent=0.95)[0]
    contrast = librosa.feature.spectral_contrast(S=S, sr=target_sr, n_bands=6, fmin=80.0)
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=hop)[0]

    e_treble = np.concatenate([
        np.array([
            np.log1p(centroid.mean()), np.log1p(centroid.std()),
            np.log1p(roll85.mean()), np.log1p(roll85.std()),
            np.log1p(roll95.mean()), np.log1p(roll95.std()),
        ], dtype=np.float32),
        contrast.mean(axis=1).astype(np.float32),
        contrast.std(axis=1).astype(np.float32),
        bands,
        np.array([zcr.mean(), zcr.std()], dtype=np.float32),
    ]).astype(np.float32)

    # Combine centroid + upper treble energy ratio for a clean human-facing brightness score
    brightness_raw = float(
        0.55 * (np.log1p(centroid.mean()) / np.log1p(target_sr / 2.0))
        + 0.45 * np.clip((bands[3] + bands[4]) / 2.0 + 30.0, 0.0, 30.0) / 30.0
    )

    # --- Timbre & Rhythm (65-d) ---
    mfcc = librosa.feature.mfcc(y=y, sr=target_sr, n_mfcc=20, hop_length=hop)
    mfcc_delta = librosa.feature.delta(mfcc) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)

    onset_env = librosa.onset.onset_strength(y=y, sr=target_sr, hop_length=hop)
    try:
        tempo_val = librosa_tempo(onset_envelope=onset_env, sr=target_sr, hop_length=hop)
        bpm = float(np.atleast_1d(tempo_val)[0])
    except Exception:
        bpm = 0.0

    y_harm, y_perc = librosa.effects.hpss(y)
    rms_harm = float(np.sqrt(np.mean(y_harm ** 2))) + 1e-8
    rms_perc = float(np.sqrt(np.mean(y_perc ** 2))) + 1e-8
    hp_ratio = float(np.log(rms_harm / rms_perc))

    frame_rms = librosa.feature.rms(S=S)[0]
    dyn_range = float(np.percentile(frame_rms, 90) - np.percentile(frame_rms, 10)) if frame_rms.size else 0.0

    e_rhythm = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        mfcc_delta.mean(axis=1),
        np.array([bpm / 200.0, onset_env.mean(), onset_env.std(), hp_ratio, dyn_range], dtype=np.float32),
    ]).astype(np.float32)

    # Final NaN/Inf safety
    e_pitch = np.nan_to_num(e_pitch, nan=0.0, posinf=0.0, neginf=0.0)
    e_treble = np.nan_to_num(e_treble, nan=0.0, posinf=0.0, neginf=0.0)
    e_rhythm = np.nan_to_num(e_rhythm, nan=0.0, posinf=0.0, neginf=0.0)

    return DspFeatures(
        pitch=e_pitch,
        treble=e_treble,
        rhythm=e_rhythm,
        rms_db=rms_db,
        bpm=round(bpm, 1) if np.isfinite(bpm) else 0.0,
        key_label=key_label,
        pitch_hz=round(pitch_hz, 1) if np.isfinite(pitch_hz) else 0.0,
        brightness_raw=brightness_raw if np.isfinite(brightness_raw) else 0.5,
    )
