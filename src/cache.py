"""Resumable SQLite feature cache so re-runs skip already-analyzed tracks."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .audio import TrackMeta


@dataclass
class CachedClip:
    clip_index: int
    clip_file: str
    start_sec: float
    duration_sec: float
    rms_db: float
    bpm: float
    key_label: str
    pitch_hz: float
    brightness_raw: float
    pitch_vec: np.ndarray
    treble_vec: np.ndarray
    rhythm_vec: np.ndarray
    clap_vec: np.ndarray
    mert_vec: Optional[np.ndarray]


@dataclass
class CachedTrack:
    track_id: str
    rel_path: str
    title: str
    artist: str
    album: str
    duration_sec: float
    cover_file: str
    file_size: int
    mtime_ns: int
    config_hash: str
    clips: list[CachedClip]


def _to_blob(arr: Optional[np.ndarray]) -> Optional[bytes]:
    if arr is None:
        return None
    return np.asarray(arr, dtype=np.float32).tobytes()


def _from_blob(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


class FeatureCache:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tracks (
                rel_path TEXT PRIMARY KEY,
                track_id TEXT NOT NULL,
                title TEXT NOT NULL,
                artist TEXT NOT NULL,
                album TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                cover_file TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                clips_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS clip_features (
                rel_path TEXT NOT NULL,
                clip_index INTEGER NOT NULL,
                clip_file TEXT NOT NULL,
                start_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                rms_db REAL NOT NULL,
                bpm REAL NOT NULL,
                key_label TEXT NOT NULL,
                pitch_hz REAL NOT NULL,
                brightness_raw REAL NOT NULL,
                pitch_vec BLOB NOT NULL,
                treble_vec BLOB NOT NULL,
                rhythm_vec BLOB NOT NULL,
                clap_vec BLOB NOT NULL,
                mert_vec BLOB,
                PRIMARY KEY (rel_path, clip_index),
                FOREIGN KEY (rel_path) REFERENCES tracks(rel_path) ON DELETE CASCADE
            );
            """
        )
        self.conn.commit()

    def is_fresh(self, meta: TrackMeta, config_hash: str, out_dir: Path) -> bool:
        row = self.conn.execute(
            "SELECT file_size, mtime_ns, config_hash, cover_file, clips_json FROM tracks WHERE rel_path = ?",
            (meta.rel_path,),
        ).fetchone()
        if not row:
            return False
        fsize, mtime_ns, chash, cover_file, clips_json = row
        if fsize != meta.file_size or mtime_ns != meta.mtime_ns or chash != config_hash:
            return False
        if not (out_dir / cover_file).exists():
            return False
        clip_files = json.loads(clips_json)
        if not clip_files:
            return False
        for cf in clip_files:
            if not (out_dir / cf).exists():
                return False
        return True

    def save_track(
        self,
        meta: TrackMeta,
        duration_sec: float,
        cover_file: str,
        config_hash: str,
        clips: list[CachedClip],
    ) -> None:
        clip_files = [c.clip_file for c in clips]
        with self.conn:
            self.conn.execute("DELETE FROM clip_features WHERE rel_path = ?", (meta.rel_path,))
            self.conn.execute(
                """
                INSERT OR REPLACE INTO tracks (
                    rel_path, track_id, title, artist, album,
                    duration_sec, cover_file, file_size, mtime_ns, config_hash, clips_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.rel_path,
                    meta.track_id,
                    meta.title,
                    meta.artist,
                    meta.album,
                    float(duration_sec),
                    cover_file,
                    int(meta.file_size),
                    int(meta.mtime_ns),
                    config_hash,
                    json.dumps(clip_files),
                ),
            )
            self.conn.executemany(
                """
                INSERT INTO clip_features (
                    rel_path, clip_index, clip_file, start_sec, duration_sec,
                    rms_db, bpm, key_label, pitch_hz, brightness_raw,
                    pitch_vec, treble_vec, rhythm_vec, clap_vec, mert_vec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        meta.rel_path,
                        int(c.clip_index),
                        c.clip_file,
                        float(c.start_sec),
                        float(c.duration_sec),
                        float(c.rms_db),
                        float(c.bpm),
                        c.key_label,
                        float(c.pitch_hz),
                        float(c.brightness_raw),
                        _to_blob(c.pitch_vec),
                        _to_blob(c.treble_vec),
                        _to_blob(c.rhythm_vec),
                        _to_blob(c.clap_vec),
                        _to_blob(c.mert_vec),
                    )
                    for c in clips
                ],
            )

    def load_tracks(self, rel_paths: list[str]) -> list[CachedTrack]:
        result: list[CachedTrack] = []
        for rp in rel_paths:
            tr = self.conn.execute(
                """
                SELECT track_id, rel_path, title, artist, album,
                       duration_sec, cover_file, file_size, mtime_ns, config_hash
                FROM tracks WHERE rel_path = ?
                """,
                (rp,),
            ).fetchone()
            if not tr:
                continue
            crows = self.conn.execute(
                """
                SELECT clip_index, clip_file, start_sec, duration_sec,
                       rms_db, bpm, key_label, pitch_hz, brightness_raw,
                       pitch_vec, treble_vec, rhythm_vec, clap_vec, mert_vec
                FROM clip_features WHERE rel_path = ? ORDER BY clip_index ASC
                """,
                (rp,),
            ).fetchall()
            clips = [
                CachedClip(
                    clip_index=r[0],
                    clip_file=r[1],
                    start_sec=r[2],
                    duration_sec=r[3],
                    rms_db=r[4],
                    bpm=r[5],
                    key_label=r[6],
                    pitch_hz=r[7],
                    brightness_raw=r[8],
                    pitch_vec=_from_blob(r[9]),
                    treble_vec=_from_blob(r[10]),
                    rhythm_vec=_from_blob(r[11]),
                    clap_vec=_from_blob(r[12]),
                    mert_vec=_from_blob(r[13]),
                )
                for r in crows
            ]
            result.append(
                CachedTrack(
                    track_id=tr[0],
                    rel_path=tr[1],
                    title=tr[2],
                    artist=tr[3],
                    album=tr[4],
                    duration_sec=tr[5],
                    cover_file=tr[6],
                    file_size=tr[7],
                    mtime_ns=tr[8],
                    config_hash=tr[9],
                    clips=clips,
                )
            )
        return result

    def close(self) -> None:
        self.conn.close()
