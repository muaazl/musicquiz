"""Audio scanning, decoding, cover art extraction, non-silent segmentation, and AAC export."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import av
import numpy as np
from mutagen import File as MutagenFile
from mutagen.flac import FLAC
from mutagen.id3 import ID3
from mutagen.mp4 import MP4
from PIL import Image, ImageDraw, ImageFont, ImageOps

AUDIO_EXTENSIONS = {".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus", ".aac"}

# Muted, classic archival palette for generated fallback covers (no neon/gradients)
_FALLBACK_PALETTE = [
    (61, 79, 95),
    (92, 68, 63),
    (68, 92, 74),
    (84, 74, 96),
    (102, 86, 62),
    (58, 84, 84),
    (94, 72, 82),
    (74, 78, 86),
]


@dataclass
class TrackMeta:
    track_id: str
    path: Path
    rel_path: str
    title: str
    artist: str
    album: str
    file_size: int
    mtime_ns: int


@dataclass
class Segment:
    index: int
    start_sec: float
    duration_sec: float
    rms_mean: float


def _slug_id(rel_path: str) -> str:
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:10]
    stem = Path(rel_path).stem
    safe = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()[:28]
    return f"{safe}-{digest}" if safe else f"track-{digest}"


def scan_music_dir(music_dir: Path, limit: Optional[int] = None) -> list[Path]:
    """Recursively find supported audio files sorted deterministically."""
    root = Path(music_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Music directory not found: {root}")
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    files.sort(key=lambda p: str(p.relative_to(root)).lower())
    if limit is not None and limit > 0:
        files = files[:limit]
    return files


def _parse_filename_artist_title(stem: str) -> tuple[str, str]:
    clean = re.sub(r"\s+", " ", stem).strip()
    if " - " in clean:
        parts = clean.split(" - ", 1)
        return parts[0].strip(), parts[1].strip()
    return "Unknown Artist", clean or "Untitled"


def _first_tag_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return str(value[0]).strip() if value else ""
    if hasattr(value, "text"):
        return str(value.text[0]).strip() if value.text else ""
    return str(value).strip()


def _extract_embedded_cover_bytes(audio_path: Path) -> Optional[bytes]:
    try:
        audio = MutagenFile(str(audio_path))
    except Exception:
        return None
    if audio is None:
        return None

    # ID3 (MP3, etc.)
    tags = getattr(audio, "tags", None)
    if isinstance(tags, ID3) or (tags is not None and hasattr(tags, "getall")):
        try:
            apics = tags.getall("APIC")
            if apics:
                # Prefer front cover (type 3)
                front = [a for a in apics if getattr(a, "type", 0) == 3]
                chosen = front[0] if front else apics[0]
                if chosen.data:
                    return bytes(chosen.data)
        except Exception:
            pass

    # MP4 / M4A
    if isinstance(audio, MP4) and audio.tags:
        covr = audio.tags.get("covr")
        if covr:
            return bytes(covr[0])

    # FLAC / OGG pictures
    if isinstance(audio, FLAC) and audio.pictures:
        return bytes(audio.pictures[0].data)
    if hasattr(audio, "pictures") and audio.pictures:
        try:
            return bytes(audio.pictures[0].data)
        except Exception:
            pass

    # Fallback: check raw ID3 key prefix APIC:
    if tags is not None and hasattr(tags, "items"):
        try:
            for k, v in tags.items():
                if str(k).startswith("APIC") and getattr(v, "data", None):
                    return bytes(v.data)
        except Exception:
            pass

    return None


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_monogram_cover(artist: str, title: str, size: int = 256) -> Image.Image:
    """Create a crisp classic monogram cover tile for tracks without embedded artwork."""
    seed = hashlib.sha1(f"{artist}|{title}".encode("utf-8")).digest()
    bg = _FALLBACK_PALETTE[seed[0] % len(_FALLBACK_PALETTE)]
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    # Subtle inner border frame
    pad = 14
    border_col = tuple(min(255, c + 48) for c in bg)
    draw.rectangle([pad, pad, size - pad, size - pad], outline=border_col, width=2)

    # Initials
    words = [w for w in re.split(r"[^A-Za-z0-9]+", f"{artist} {title}") if w]
    if len(words) >= 2:
        initials = (words[0][0] + words[1][0]).upper()
    elif words:
        initials = words[0][:2].upper()
    else:
        initials = "MQ"

    font_lg = _load_font(76)
    bbox = draw.textbbox((0, 0), initials, font=font_lg)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(
        ((size - tw) / 2 - bbox[0], (size - th) / 2 - 18 - bbox[1]),
        initials,
        fill=(242, 242, 238),
        font=font_lg,
    )

    # Short title caption
    caption = (title[:20] + "…") if len(title) > 21 else title
    font_sm = _load_font(16)
    cb = draw.textbbox((0, 0), caption, font=font_sm)
    cw = cb[2] - cb[0]
    draw.text(
        ((size - cw) / 2 - cb[0], size - 56),
        caption,
        fill=(220, 220, 214),
        font=font_sm,
    )
    return img


def extract_metadata_and_cover(
    audio_path: Path,
    music_root: Path,
    cover_out_path: Optional[Path] = None,
    cover_size: int = 256,
) -> TrackMeta:
    """Read track metadata and save square 256x256 JPEG cover art (with classic fallback)."""
    audio_path = Path(audio_path).resolve()
    music_root = Path(music_root).resolve()
    rel_path = str(audio_path.relative_to(music_root))
    stat = audio_path.stat()

    fallback_artist, fallback_title = _parse_filename_artist_title(audio_path.stem)
    title = ""
    artist = ""
    album = ""

    try:
        mf = MutagenFile(str(audio_path), easy=True)
        if mf is not None and mf.tags:
            title = _first_tag_str(mf.tags.get("title"))
            artist = _first_tag_str(mf.tags.get("artist"))
            album = _first_tag_str(mf.tags.get("album"))
    except Exception:
        pass

    if not title:
        title = fallback_title
    if not artist:
        artist = fallback_artist

    if cover_out_path is not None:
        cover_out_path = Path(cover_out_path)
        cover_out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_cover = _extract_embedded_cover_bytes(audio_path)
        img: Optional[Image.Image] = None
        if raw_cover:
            try:
                loaded = Image.open(io.BytesIO(raw_cover))
                loaded = ImageOps.exif_transpose(loaded).convert("RGB")
                img = ImageOps.fit(
                    loaded,
                    (cover_size, cover_size),
                    method=Image.Resampling.LANCZOS,
                    centering=(0.5, 0.5),
                )
            except Exception:
                img = None
        if img is None:
            img = generate_monogram_cover(artist, title, size=cover_size)
        img.save(cover_out_path, format="JPEG", quality=82, optimize=True)

    return TrackMeta(
        track_id=_slug_id(rel_path),
        path=audio_path,
        rel_path=rel_path,
        title=title,
        artist=artist,
        album=album,
        file_size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def decode_audio(path: Path, target_sr: int = 44100) -> tuple[np.ndarray, int, float]:
    """Decode an audio file via PyAV to stereo float32 ndarray of shape (2, N)."""
    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in {path}")
        stream = audio_streams[0]
        resampler = av.AudioResampler(
            format="fltp",
            layout="stereo",
            rate=target_sr,
        )
        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if not resampled:
                continue
            for rf in resampled:
                arr = rf.to_ndarray()
                if arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=0)
                elif arr.shape[0] == 1:
                    arr = np.repeat(arr, 2, axis=0)
                elif arr.shape[0] > 2:
                    arr = arr[:2]
                chunks.append(arr.astype(np.float32, copy=False))
        # Flush resampler
        flushed = resampler.resample(None)
        if flushed:
            for rf in flushed:
                arr = rf.to_ndarray()
                if arr.shape[0] == 1:
                    arr = np.repeat(arr, 2, axis=0)
                chunks.append(arr[:2].astype(np.float32, copy=False))

    if not chunks:
        raise ValueError(f"Decoded zero audio samples from {path}")

    stereo = np.concatenate(chunks, axis=1)
    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
    duration = float(stereo.shape[1]) / float(target_sr)
    return stereo, target_sr, duration


def select_non_silent_segments(
    stereo: np.ndarray,
    sr: int,
    clip_duration: float = 10.0,
    stride_seconds: float = 30.0,
    max_clips: int = 10,
    min_separation: float = 15.0,
) -> list[Segment]:
    """Pick ~1 non-silent clip per stride_seconds band, strictly avoiding quiet/silent stretches."""
    if stereo.ndim == 2:
        mono = stereo.mean(axis=0)
    else:
        mono = stereo

    total_samples = mono.shape[0]
    duration = float(total_samples) / float(sr)
    if duration <= 0.5:
        return []

    actual_clip_dur = min(clip_duration, duration)
    clip_samples = int(round(actual_clip_dur * sr))
    if duration <= clip_duration + 2.0:
        rms_all = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
        return [Segment(index=0, start_sec=0.0, duration_sec=actual_clip_dur, rms_mean=rms_all)]

    # 0.5-second sub-frame RMS envelope
    frame_sec = 0.5
    frame_len = max(1, int(round(frame_sec * sr)))
    n_frames = total_samples // frame_len
    if n_frames < 2:
        rms_all = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
        return [Segment(index=0, start_sec=0.0, duration_sec=actual_clip_dur, rms_mean=rms_all)]

    framed = mono[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1))

    active = frame_rms[frame_rms > 1e-4]
    ref_rms = float(np.percentile(active, 75)) if active.size > 0 else 1e-4

    frames_per_clip = max(1, int(round(actual_clip_dur / frame_sec)))
    max_start = max(0.0, duration - actual_clip_dur)

    def _run_pass(min_mean_abs: float, min_mean_rel: float, min_sub_abs: float, min_sub_rel: float, max_quiet_frac: float) -> list[Segment]:
        min_mean = max(min_mean_abs, min_mean_rel * ref_rms)
        min_sub = max(min_sub_abs, min_sub_rel * ref_rms)
        candidates: list[Segment] = []

        band_start = 0.0
        while band_start <= max_start:
            band_end = min(max_start, band_start + stride_seconds)
            min_allowed_t = (candidates[-1].start_sec + min_separation) if candidates else 0.0
            t = max(band_start, min_allowed_t)
            best_seg: Optional[Segment] = None
            best_score = -1.0

            while t <= band_end + 1e-6:
                f0 = int(round(t / frame_sec))
                f1 = min(n_frames, f0 + frames_per_clip)
                if f1 <= f0:
                    t += 1.0
                    continue
                sub = frame_rms[f0:f1]
                mean_rms = float(np.mean(sub))
                quiet_frac = float(np.mean(sub < min_sub))
                if mean_rms >= min_mean and quiet_frac <= max_quiet_frac:
                    # Reward steady non-silent content (no dead gaps), without unfairly starving softer vocal passages
                    low_p = float(np.percentile(sub, 15))
                    score = (1.0 - quiet_frac) * 0.55 + min(1.0, mean_rms / (ref_rms + 1e-8)) * 0.30 + min(1.0, low_p / (ref_rms + 1e-8)) * 0.15
                    if score > best_score:
                        best_score = score
                        best_seg = Segment(
                            index=0,
                            start_sec=round(float(t), 2),
                            duration_sec=actual_clip_dur,
                            rms_mean=mean_rms,
                        )
                t += 1.0

            if best_seg is not None:
                candidates.append(best_seg)

            band_start += stride_seconds

        return candidates

    # Pass 1: strict silence rejection (keeps tune, vocal, tune+vocal; drops quiet intros/breaks/outros)
    selected = _run_pass(
        min_mean_abs=0.012,
        min_mean_rel=0.28,
        min_sub_abs=0.006,
        min_sub_rel=0.15,
        max_quiet_frac=0.25,
    )

    # Pass 2: relaxed fallback for unusually quiet acoustic songs
    if not selected:
        selected = _run_pass(
            min_mean_abs=0.004,
            min_mean_rel=0.12,
            min_sub_abs=0.002,
            min_sub_rel=0.06,
            max_quiet_frac=0.45,
        )

    # Pass 3: absolute fallback — pick single loudest clip window
    if not selected:
        win_rms = [
            (float(np.mean(frame_rms[i : i + frames_per_clip])), i * frame_sec)
            for i in range(0, max(1, n_frames - frames_per_clip + 1))
        ]
        win_rms.sort(reverse=True)
        best_r, best_t = win_rms[0]
        selected = [Segment(index=0, start_sec=round(min(best_t, max_start), 2), duration_sec=actual_clip_dur, rms_mean=best_r)]

    # Cap evenly across the track if exceeding max_clips
    if len(selected) > max_clips:
        idxs = np.linspace(0, len(selected) - 1, max_clips).round().astype(int)
        selected = [selected[i] for i in idxs]

    for i, seg in enumerate(selected):
        seg.index = i
    return selected


def slice_segment(stereo: np.ndarray, sr: int, start_sec: float, duration_sec: float) -> np.ndarray:
    """Slice a stereo segment (2, N) from start_sec for duration_sec."""
    s0 = max(0, int(round(start_sec * sr)))
    s1 = min(stereo.shape[1], s0 + int(round(duration_sec * sr)))
    seg = stereo[:, s0:s1].astype(np.float32, copy=True)
    return seg


def encode_clip_aac(
    stereo_segment: np.ndarray,
    sr: int,
    out_path: Path,
    bitrate: int = 96000,
    fade_ms: float = 30.0,
) -> Path:
    """Encode stereo float32 (2, N) to faststart AAC .m4a via PyAV (with MP3 fallback)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seg = np.ascontiguousarray(stereo_segment.astype(np.float32, copy=True))
    if seg.ndim == 1:
        seg = np.stack([seg, seg], axis=0)
    elif seg.shape[0] == 1:
        seg = np.repeat(seg, 2, axis=0)

    # Edge fades to avoid clicks
    fade_samples = min(seg.shape[1] // 4, int(round(sr * fade_ms / 1000.0)))
    if fade_samples > 1:
        ramp_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        ramp_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        seg[:, :fade_samples] *= ramp_in
        seg[:, -fade_samples:] *= ramp_out

    np.clip(seg, -0.99, 0.99, out=seg)

    codec_name = "aac"
    container_format = "mp4"
    container_options = {"movflags": "faststart"}
    final_path = out_path.with_suffix(".m4a")

    try:
        container = av.open(str(final_path), mode="w", format=container_format, options=container_options)
        stream = container.add_stream(codec_name, rate=sr)
    except Exception:
        final_path = out_path.with_suffix(".mp3")
        container = av.open(str(final_path), mode="w", format="mp3")
        stream = container.add_stream("libmp3lame", rate=sr)

    stream.bit_rate = bitrate
    stream.codec_context.layout = "stereo"
    stream.codec_context.format = "fltp"
    frame_size = stream.codec_context.frame_size or 1024

    fifo = av.AudioFifo()
    # Push in modest chunks to avoid huge temporary buffers
    chunk_size = 8192
    n_samples = seg.shape[1]
    pts = 0
    for pos in range(0, n_samples, chunk_size):
        chunk = np.ascontiguousarray(seg[:, pos : pos + chunk_size])
        frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
        frame.sample_rate = sr
        frame.pts = pts
        pts += chunk.shape[1]
        fifo.write(frame)

        while True:
            out_frame = fifo.read(frame_size)
            if out_frame is None:
                break
            for pkt in stream.encode(out_frame):
                container.mux(pkt)

    # Flush remaining samples (partial=True)
    rem = fifo.read(frame_size, partial=True)
    if rem is not None:
        for pkt in stream.encode(rem):
            container.mux(pkt)

    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    return final_path
