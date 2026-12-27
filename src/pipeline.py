"""Reusable library analysis pipeline shared by the CLI and the local HTTP upload API."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .audio import (
    decode_audio,
    encode_clip_aac,
    extract_metadata_and_cover,
    scan_music_dir,
    select_non_silent_segments,
    slice_segment,
)
from .builder import build_stored_zip_pack, copy_web_shell, write_library_json
from .cache import CachedClip, FeatureCache
from .dsp import extract_dsp_features
from .models import ClapOnnxEmbedder, MertOnnxEmbedder, download_models
from .similarity import build_library_payload

ProgressCallback = Callable[[str, int, int, str], None]


@dataclass
class AnalysisResult:
    tracks: int
    clips: int
    failed: list[tuple[str, str]]
    library_path: Path
    zip_path: Optional[Path]
    dist_size_mb: float
    elapsed_sec: float


def compute_config_hash(
    stride_seconds: float,
    clip_duration: float,
    max_clips_per_song: int,
    mert_precision: str,
    skip_mert: bool,
    bitrate: int,
) -> str:
    cfg = {
        "v": 1,
        "stride": stride_seconds,
        "dur": clip_duration,
        "max_clips": max_clips_per_song,
        "mert": "none" if skip_mert else mert_precision,
        "bitrate": bitrate,
    }
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def analyze_library(
    music_dir: Path,
    out_dir: Path,
    *,
    cache_db: Optional[Path] = None,
    stride_seconds: float = 30.0,
    clip_duration: float = 10.0,
    max_clips_per_song: int = 10,
    bitrate: int = 96000,
    mert_precision: str = "uint8",
    skip_mert: bool = False,
    threads: int = 4,
    workers: int = 4,
    limit: Optional[int] = None,
    build_zip: bool = False,
    force: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
    verbose: bool = True,
) -> AnalysisResult:
    """Analyze all audio files in music_dir and build the static MusicQuiz bundle in out_dir."""
    t0 = time.monotonic()
    music_dir = Path(music_dir).expanduser().resolve()
    out_dir = Path(out_dir).resolve()
    if cache_db is not None:
        cache_path = Path(cache_db)
    elif str(out_dir).startswith("/tmp"):
        cache_path = out_dir / ".cache" / "features.sqlite"
    else:
        cache_path = out_dir.parent / ".cache" / "features.sqlite"

    def _emit(phase: str, done: int, total: int, current: str = "") -> None:
        if progress_cb is not None:
            progress_cb(phase, done, total, current)

    files = scan_music_dir(music_dir, limit=limit)
    if not files:
        raise FileNotFoundError(f"No audio files found in {music_dir}")

    chash = compute_config_hash(
        stride_seconds=stride_seconds,
        clip_duration=clip_duration,
        max_clips_per_song=max_clips_per_song,
        mert_precision=mert_precision,
        skip_mert=skip_mert,
        bitrate=bitrate,
    )
    if verbose:
        print(f"Found {len(files)} audio files in {music_dir}")
        print(
            f"Output: {out_dir} | Stride: {stride_seconds}s | Clip: {clip_duration}s | "
            f"Max clips: {max_clips_per_song} | MERT: {'skip' if skip_mert else mert_precision}"
        )

    (out_dir / "covers").mkdir(parents=True, exist_ok=True)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)

    _emit("scanning", 0, len(files), "Checking cache…")
    cache = FeatureCache(cache_path)
    rel_paths: list[str] = []
    todo: list[object] = []

    for fpath in files:
        meta = extract_metadata_and_cover(fpath, music_dir, cover_out_path=None)
        rel_paths.append(meta.rel_path)
        if not force and cache.is_fresh(meta, chash, out_dir):
            continue
        todo.append(meta)

    if verbose:
        print(f"Cached & fresh: {len(files) - len(todo)} | To analyze: {len(todo)}")

    failed: list[tuple[str, str]] = []
    if todo:
        _emit("models", 0, len(todo), "Loading ONNX models…")
        paths = download_models(mert_precision=mert_precision, skip_mert=skip_mert)
        clap = ClapOnnxEmbedder(paths.clap_onnx, paths.clap_preprocessor, threads=threads)
        mert: Optional[MertOnnxEmbedder] = None
        if paths.mert_onnx is not None:
            mert = MertOnnxEmbedder(paths.mert_onnx, threads=threads)

        for pos, meta in enumerate(todo, start=1):
            t_track = time.monotonic()
            label = f"{meta.artist} — {meta.title}"
            _emit("analyzing", pos - 1, len(todo), label)
            try:
                cover_rel = f"covers/{meta.track_id}.jpg"
                meta = extract_metadata_and_cover(
                    meta.path,
                    music_dir,
                    cover_out_path=out_dir / cover_rel,
                    cover_size=256,
                )
                stereo, sr, duration = decode_audio(meta.path, target_sr=44100)
                segments = select_non_silent_segments(
                    stereo,
                    sr,
                    clip_duration=clip_duration,
                    stride_seconds=stride_seconds,
                    max_clips=max_clips_per_song,
                )

                def _prep_clip(seg):
                    seg_audio = slice_segment(stereo, sr, seg.start_sec, seg.duration_sec)
                    clip_base = out_dir / "clips" / f"{meta.track_id}_{seg.index:02d}"
                    encoded_path = encode_clip_aac(seg_audio, sr, clip_base, bitrate=bitrate)
                    dsp = extract_dsp_features(seg_audio, sr=sr)
                    return seg, seg_audio, f"clips/{encoded_path.name}", dsp

                n_workers = max(1, min(workers, len(segments)))
                if n_workers > 1:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        prepped = list(pool.map(_prep_clip, segments))
                else:
                    prepped = [_prep_clip(s) for s in segments]

                cached_clips: list[CachedClip] = []
                for seg, seg_audio, clip_rel, dsp in prepped:
                    clap_vec = clap.embed(seg_audio, orig_sr=sr)
                    mert_vec = mert.embed(seg_audio, orig_sr=sr) if mert is not None else None
                    cached_clips.append(
                        CachedClip(
                            clip_index=seg.index,
                            clip_file=clip_rel,
                            start_sec=seg.start_sec,
                            duration_sec=seg.duration_sec,
                            rms_db=dsp.rms_db,
                            bpm=dsp.bpm,
                            key_label=dsp.key_label,
                            pitch_hz=dsp.pitch_hz,
                            brightness_raw=dsp.brightness_raw,
                            pitch_vec=dsp.pitch,
                            treble_vec=dsp.treble,
                            rhythm_vec=dsp.rhythm,
                            clap_vec=clap_vec,
                            mert_vec=mert_vec,
                        )
                    )

                cache.save_track(meta, duration, cover_rel, chash, cached_clips)
                _emit("analyzing", pos, len(todo), label)
                if verbose:
                    elapsed = time.monotonic() - t_track
                    avg_per_track = (time.monotonic() - t0) / pos
                    eta_min = avg_per_track * (len(todo) - pos) / 60.0
                    print(
                        f"[{pos}/{len(todo)}] {label} "
                        f"({len(cached_clips)} clips, {elapsed:.1f}s, ETA {eta_min:.1f}m)",
                        flush=True,
                    )
            except Exception as exc:
                failed.append((meta.rel_path, str(exc)))
                if verbose:
                    print(f"[{pos}/{len(todo)}] FAILED {meta.rel_path}: {exc}", file=sys.stderr, flush=True)

        if failed and verbose:
            print(f"\nWarning: {len(failed)} track(s) failed:")
            for fp, err in failed:
                print(f"  - {fp}: {err}")

    _emit("similarity", 0, 1, "Building similarity graph…")
    if verbose:
        print("\nBuilding multi-lens similarity graph...")
    tracks = cache.load_tracks(rel_paths)
    cache.close()

    if not tracks:
        raise RuntimeError("No analyzed tracks available to build library.")

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = build_library_payload(tracks, top_k=25, generated_at=generated_at)
    lib_path = write_library_json(payload, out_dir)
    copy_web_shell(out_dir)

    zip_path: Optional[Path] = None
    if build_zip:
        _emit("packaging", 0, 1, "Creating musicquiz-pack.zip…")
        if verbose:
            print("Writing uncompressed musicquiz-pack.zip (ZIP_STORED for fast iPhone import)...")
        zip_path = build_stored_zip_pack(out_dir)

    total_mb = dir_size_mb(out_dir)
    elapsed_sec = time.monotonic() - t0
    _emit("done", len(payload["tracks"]), len(payload["tracks"]), "Complete")
    return AnalysisResult(
        tracks=len(payload["tracks"]),
        clips=len(payload["clips"]),
        failed=failed,
        library_path=lib_path,
        zip_path=zip_path,
        dist_size_mb=total_mb,
        elapsed_sec=elapsed_sec,
    )
