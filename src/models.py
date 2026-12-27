"""Pure ONNX Runtime music embedders (LAION CLAP Music+Speech + MERT-v1-95M)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download, list_repo_files

CLAP_REPO_ID = "Xenova/larger_clap_music_and_speech"
MERT_REPO_ID = "xycld/music-align-mert"


@dataclass
class ModelPaths:
    clap_onnx: Path
    clap_preprocessor: Path
    mert_onnx: Optional[Path]
    mert_precision: str


def _make_session(model_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, min(threads, os.cpu_count() or 4))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        v /= norm
    return v


def download_models(
    mert_precision: str = "uint8",
    skip_mert: bool = False,
    cache_dir: Optional[str] = None,
) -> ModelPaths:
    """Download ONNX weights from HuggingFace Hub (zero PyTorch required)."""
    if mert_precision not in ("uint8", "fp32"):
        raise ValueError(f"mert_precision must be 'uint8' or 'fp32', got {mert_precision!r}")

    print(f"Downloading CLAP model from {CLAP_REPO_ID}...")
    clap_onnx = Path(
        hf_hub_download(
            repo_id=CLAP_REPO_ID,
            filename="onnx/audio_model.onnx",
            cache_dir=cache_dir,
        )
    )
    clap_preproc = Path(
        hf_hub_download(
            repo_id=CLAP_REPO_ID,
            filename="preprocessor_config.json",
            cache_dir=cache_dir,
        )
    )

    mert_onnx: Optional[Path] = None
    if not skip_mert:
        print(f"Inspecting MERT repository {MERT_REPO_ID}...")
        repo_files = set(list_repo_files(MERT_REPO_ID))
        if mert_precision == "uint8":
            fname = "mert_uint8.onnx"
            data_fname = "mert_uint8.onnx.data"
        else:
            fname = "mert.onnx"
            data_fname = "mert.onnx.data"

        if fname not in repo_files:
            raise FileNotFoundError(f"{fname} not found in {MERT_REPO_ID}. Available: {sorted(repo_files)}")

        print(f"Downloading MERT model ({fname}) from {MERT_REPO_ID}...")
        mert_onnx = Path(
            hf_hub_download(
                repo_id=MERT_REPO_ID,
                filename=fname,
                cache_dir=cache_dir,
            )
        )
        if data_fname in repo_files:
            print(f"Downloading MERT external weights ({data_fname})...")
            hf_hub_download(
                repo_id=MERT_REPO_ID,
                filename=data_fname,
                cache_dir=cache_dir,
            )

    return ModelPaths(
        clap_onnx=clap_onnx,
        clap_preprocessor=clap_preproc,
        mert_onnx=mert_onnx,
        mert_precision=mert_precision,
    )


class ClapOnnxEmbedder:
    """Pure NumPy/librosa feature extractor + ONNX Runtime runner for LAION CLAP."""

    def __init__(self, onnx_path: Path, preprocessor_path: Path, threads: int = 4) -> None:
        self.cfg = json.loads(Path(preprocessor_path).read_text(encoding="utf-8"))
        self.sr = int(self.cfg.get("sampling_rate", 48000))
        self.n_fft = int(self.cfg.get("fft_window_size", 1024))
        self.hop_length = int(self.cfg.get("hop_length", 480))
        self.n_mels = int(self.cfg.get("feature_size", 64))
        self.fmin = float(self.cfg.get("frequency_min", 50.0))
        self.fmax = float(self.cfg.get("frequency_max", 14000.0))
        self.nb_max_samples = int(self.cfg.get("nb_max_samples", self.sr * 10))
        self.nb_frequency_bins = int(self.cfg.get("nb_frequency_bins", self.n_mels))
        self.expected_time_steps = int(self.cfg.get("max_length_s", 10) * self.sr // self.hop_length + 1)

        self.session = _make_session(Path(onnx_path), threads=threads)
        self.inputs = {inp.name: inp for inp in self.session.get_inputs()}
        self.output_names = [out.name for out in self.session.get_outputs()]

        # Determine expected input channel count and time length dynamically
        feat_inp = self.inputs.get("input_features") or self.session.get_inputs()[0]
        self.feat_input_name = feat_inp.name
        shape = feat_inp.shape
        self.expected_channels = shape[1] if len(shape) == 4 and isinstance(shape[1], int) else 1
        if len(shape) == 4 and isinstance(shape[2], int):
            self.expected_time_steps = shape[2]
        if len(shape) == 4 and isinstance(shape[3], int):
            self.n_mels = shape[3]

        # Prefer projected audio_embeds output
        if "audio_embeds" in self.output_names:
            self.target_output = "audio_embeds"
        else:
            self.target_output = self.output_names[0]

    def _compute_log_mel(self, wav: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=wav,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            htk=True,
            norm=None,
            power=2.0,
            center=True,
            pad_mode="reflect",
        )
        # (n_mels, T) -> (T, n_mels)
        mel = mel.T
        if mel.shape[0] < self.expected_time_steps:
            pad_rows = self.expected_time_steps - mel.shape[0]
            mel = np.pad(mel, ((0, pad_rows), (0, 0)), mode="constant", constant_values=0.0)
        elif mel.shape[0] > self.expected_time_steps:
            mel = mel[: self.expected_time_steps, :]
        log_mel = 10.0 * np.log10(np.maximum(1e-10, mel))
        return log_mel.astype(np.float32)

    def _prepare_waveform(self, stereo_or_mono: np.ndarray, orig_sr: int) -> tuple[np.ndarray, bool]:
        if stereo_or_mono.ndim == 2:
            wav = stereo_or_mono.mean(axis=0).astype(np.float32, copy=False)
        else:
            wav = stereo_or_mono.astype(np.float32, copy=False)
        if orig_sr != self.sr:
            wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=self.sr).astype(np.float32)

        is_longer = wav.shape[0] > self.nb_max_samples
        if wav.shape[0] < self.nb_max_samples:
            # Repeat-pad short clips like LAION CLAP
            reps = int(np.ceil(self.nb_max_samples / max(1, wav.shape[0])))
            wav = np.tile(wav, reps)[: self.nb_max_samples]
        elif wav.shape[0] > self.nb_max_samples:
            # Center crop
            start = (wav.shape[0] - self.nb_max_samples) // 2
            wav = wav[start : start + self.nb_max_samples]
        return wav, is_longer

    def embed(self, stereo_or_mono: np.ndarray, orig_sr: int) -> np.ndarray:
        wav, is_longer = self._prepare_waveform(stereo_or_mono, orig_sr)
        log_mel = self._compute_log_mel(wav)

        # Match dynamic channel count (1 for standard HTSAT, 4 for fusion)
        feat = np.repeat(log_mel[None, None, :, :], self.expected_channels, axis=1).astype(np.float32)
        feed: dict[str, np.ndarray] = {self.feat_input_name: feat}

        if "is_longer" in self.inputs:
            inp_type = self.inputs["is_longer"].type
            if "bool" in inp_type:
                feed["is_longer"] = np.array([[is_longer]], dtype=bool)
            elif "int64" in inp_type:
                feed["is_longer"] = np.array([[int(is_longer)]], dtype=np.int64)
            else:
                feed["is_longer"] = np.array([[float(is_longer)]], dtype=np.float32)

        outputs = self.session.run([self.target_output], feed)
        emb = outputs[0]
        if emb.ndim == 2:
            emb = emb[0]
        elif emb.ndim > 2:
            emb = emb.reshape(emb.shape[0], -1)[0]
        return _l2_normalize(emb)


class MertOnnxEmbedder:
    """ONNX Runtime runner for MERT-v1-95M (16 kHz mono input -> 768-d mean-pooled embedding)."""

    def __init__(self, onnx_path: Path, sample_rate: int = 16000, window_sec: float = 6.0, threads: int = 4) -> None:
        self.sr = sample_rate
        self.window_samples = int(round(window_sec * sample_rate))
        self.session = _make_session(Path(onnx_path), threads=threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def embed(self, stereo_or_mono: np.ndarray, orig_sr: int) -> np.ndarray:
        if stereo_or_mono.ndim == 2:
            wav = stereo_or_mono.mean(axis=0).astype(np.float32, copy=False)
        else:
            wav = stereo_or_mono.astype(np.float32, copy=False)

        if orig_sr != self.sr:
            wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=self.sr).astype(np.float32)

        if wav.shape[0] > self.window_samples:
            start = (wav.shape[0] - self.window_samples) // 2
            wav = wav[start : start + self.window_samples]
        elif wav.shape[0] < self.sr:
            wav = np.pad(wav, (0, self.sr - wav.shape[0]), mode="constant")

        # Zero-mean, unit-variance normalization
        mean = float(np.mean(wav))
        std = float(np.std(wav))
        wav = ((wav - mean) / (std + 1e-6)).astype(np.float32)

        out = self.session.run([self.output_name], {self.input_name: wav[None, :]})[0]
        # [1, num_frames, 768] -> mean-pool across frames
        if out.ndim == 3:
            pooled = out[0].mean(axis=0)
        elif out.ndim == 2:
            pooled = out[0]
        else:
            pooled = out.reshape(-1)
        return _l2_normalize(pooled)
