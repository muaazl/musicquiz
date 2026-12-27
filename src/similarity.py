"""Multi-lens clip-level similarity graph builder."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import RobustScaler

from .cache import CachedTrack

LENS_NAMES = ("hybrid", "pitch", "treble", "vibe")


def _standardize_and_l2(mat: np.ndarray) -> np.ndarray:
    if mat.shape[0] <= 1:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32)
    scaler = RobustScaler()
    scaled = scaler.fit_transform(np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0))
    scaled = np.clip(scaled, -5.0, 5.0)
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    return (scaled / np.maximum(norms, 1e-8)).astype(np.float32)


def _l2_rows(mat: np.ndarray, center: bool = False) -> np.ndarray:
    m = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if center and m.shape[0] > 1:
        m = m - m.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(norms, 1e-8)


def _percentile_scores_0_100(values: np.ndarray) -> np.ndarray:
    if values.size <= 1:
        return np.full(values.shape, 50, dtype=int)
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return np.round(100.0 * ranks / (values.size - 1)).astype(int)


def _similarity_to_0_100(sim_matrix: np.ndarray) -> np.ndarray:
    """Convert centered cosine-weighted matrix into intuitive 0..100 integer display scores."""
    scaled = np.clip((sim_matrix + 0.25) / 1.15, 0.0, 1.0)
    return np.round(scaled * 100.0).astype(np.int16)


def build_library_payload(
    tracks: list[CachedTrack],
    top_k: int = 25,
    generated_at: str = "",
) -> dict:
    """Compute multi-lens similarity matrices and return compact JSON-ready library dict."""
    flat_clips: list[tuple[int, CachedTrack, object]] = []
    track_entries: list[dict] = []

    for t_idx, tr in enumerate(tracks):
        clip_indices: list[int] = []
        for c in tr.clips:
            c_idx = len(flat_clips)
            flat_clips.append((t_idx, tr, c))
            clip_indices.append(c_idx)
        track_entries.append(
            {
                "id": tr.track_id,
                "title": tr.title,
                "artist": tr.artist,
                "album": tr.album,
                "cover": tr.cover_file,
                "duration": round(tr.duration_sec, 1),
                "clips": clip_indices,
            }
        )

    n_clips = len(flat_clips)
    n_tracks = len(tracks)
    if n_clips == 0:
        return {
            "version": 1,
            "name": "MusicQuiz",
            "generatedAt": generated_at,
            "lenses": list(LENS_NAMES),
            "tracks": [],
            "clips": [],
        }

    clip_track_ids = np.array([t_idx for t_idx, _, _ in flat_clips], dtype=np.int32)
    pitch_mat = _standardize_and_l2(np.vstack([c.pitch_vec for _, _, c in flat_clips]))
    treble_mat = _standardize_and_l2(np.vstack([c.treble_vec for _, _, c in flat_clips]))
    rhythm_mat = _standardize_and_l2(np.vstack([c.rhythm_vec for _, _, c in flat_clips]))
    clap_mat = _l2_rows(np.vstack([c.clap_vec for _, _, c in flat_clips]), center=True)

    has_mert = all(c.mert_vec is not None for _, _, c in flat_clips)
    if has_mert:
        mert_mat = _l2_rows(np.vstack([c.mert_vec for _, _, c in flat_clips]), center=True)

    sim_pitch = pitch_mat @ pitch_mat.T
    sim_treble = treble_mat @ treble_mat.T
    sim_rhythm = rhythm_mat @ rhythm_mat.T
    sim_clap = clap_mat @ clap_mat.T

    if has_mert:
        sim_mert = mert_mat @ mert_mat.T
        lens_mats = {
            "hybrid": 0.35 * sim_clap + 0.30 * sim_mert + 0.15 * sim_pitch + 0.15 * sim_treble + 0.05 * sim_rhythm,
            "pitch": 0.50 * sim_pitch + 0.30 * sim_mert + 0.20 * sim_clap,
            "treble": 0.55 * sim_treble + 0.25 * sim_clap + 0.20 * sim_mert,
            "vibe": 0.55 * sim_clap + 0.45 * sim_mert,
        }
    else:
        # Graceful fallback when --skip-mert is used
        lens_mats = {
            "hybrid": 0.45 * sim_clap + 0.25 * sim_pitch + 0.22 * sim_treble + 0.08 * sim_rhythm,
            "pitch": 0.65 * sim_pitch + 0.35 * sim_clap,
            "treble": 0.65 * sim_treble + 0.35 * sim_clap,
            "vibe": sim_clap,
        }

    # Pre-group clip indices by track for fast distinct-track dedup
    track_to_clip_indices = [
        np.where(clip_track_ids == t_idx)[0] for t_idx in range(n_tracks)
    ]

    brightness_scores = _percentile_scores_0_100(
        np.array([c.brightness_raw for _, _, c in flat_clips], dtype=np.float64)
    )

    k_limit = min(top_k, max(0, n_tracks - 1))
    lens_neighbors: dict[str, list[list[list[int]]]] = {name: [] for name in LENS_NAMES}

    for name in LENS_NAMES:
        mat = lens_mats[name]
        # Track-level score per query clip: (n_clips, n_tracks)
        best_score_mat = np.full((n_clips, n_tracks), -1e9, dtype=np.float32)
        best_clip_mat = np.zeros((n_clips, n_tracks), dtype=np.int32)
        for other_t in range(n_tracks):
            idxs = track_to_clip_indices[other_t]
            sub = mat[:, idxs]
            local_argmax = np.argmax(sub, axis=1)
            best_score_mat[:, other_t] = sub[np.arange(n_clips), local_argmax]
            best_clip_mat[:, other_t] = idxs[local_argmax]

        # Exclude self-track
        best_score_mat[np.arange(n_clips), clip_track_ids] = -1e9

        score_ints = _similarity_to_0_100(best_score_mat)
        for c_idx in range(n_clips):
            row = best_score_mat[c_idx]
            if k_limit == 0:
                lens_neighbors[name].append([])
                continue
            top_tracks = np.argpartition(-row, k_limit - 1)[:k_limit]
            top_tracks = top_tracks[np.argsort(-row[top_tracks])]
            lens_neighbors[name].append(
                [
                    [int(ot), int(best_clip_mat[c_idx, ot]), int(score_ints[c_idx, ot])]
                    for ot in top_tracks
                ]
            )

    clip_entries: list[dict] = []
    for c_idx, (t_idx, _tr, c) in enumerate(flat_clips):
        clip_entries.append(
            {
                "id": c_idx,
                "track": t_idx,
                "file": c.clip_file,
                "start": round(float(c.start_sec), 1),
                "duration": round(float(c.duration_sec), 1),
                "rms_db": round(float(c.rms_db), 2),
                "bpm": round(float(c.bpm), 1),
                "key": c.key_label,
                "treble": int(brightness_scores[c_idx]),
                "pitch_hz": round(float(c.pitch_hz), 1),
                "neighbors": {name: lens_neighbors[name][c_idx] for name in LENS_NAMES},
            }
        )

    return {
        "version": 1,
        "name": "MusicQuiz",
        "generatedAt": generated_at,
        "hasMert": has_mert,
        "lenses": list(LENS_NAMES),
        "tracks": track_entries,
        "clips": clip_entries,
    }
