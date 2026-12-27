"""Unit tests for MusicQuiz audio, DSP, similarity, and ZIP_STORED pack logic."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.audio import (
    decode_audio,
    encode_clip_aac,
    generate_monogram_cover,
    select_non_silent_segments,
)
from src.builder import build_stored_zip_pack, copy_web_shell, write_library_json
from src.cache import CachedClip, CachedTrack
from src.dsp import extract_dsp_features
from src.similarity import LENS_NAMES, build_library_payload


def _sine_stereo(sr: int, duration: float, freq: float = 440.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * duration), dtype=np.float32) / float(sr)
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    return np.stack([sig, sig], axis=0)


def test_select_non_silent_segments_rejects_silence():
    sr = 22050
    # 110-second synthetic track:
    # 0-20s silence, 20-45s loud, 45-60s silence, 60-90s loud, 90-110s silence
    parts = [
        np.zeros((2, int(20 * sr)), dtype=np.float32),
        _sine_stereo(sr, 25.0, 261.63, amp=0.30),
        np.zeros((2, int(15 * sr)), dtype=np.float32),
        _sine_stereo(sr, 30.0, 392.00, amp=0.28),
        np.zeros((2, int(20 * sr)), dtype=np.float32),
    ]
    stereo = np.concatenate(parts, axis=1)
    segs = select_non_silent_segments(stereo, sr, clip_duration=10.0, stride_seconds=30.0, max_clips=10)
    assert len(segs) >= 2
    for seg in segs:
        # Must NOT land entirely inside any silent block
        end = seg.start_sec + seg.duration_sec
        in_first_silence = end <= 20.0
        in_mid_silence = seg.start_sec >= 45.0 and end <= 60.0
        in_tail_silence = seg.start_sec >= 90.0
        assert not (in_first_silence or in_mid_silence or in_tail_silence), f"Picked silent region: {seg}"
        assert seg.rms_mean > 0.1


def test_aac_encode_decode_roundtrip(tmp_path: Path):
    sr = 44100
    stereo = _sine_stereo(sr, 10.0, freq=440.0, amp=0.25)
    out = encode_clip_aac(stereo, sr, tmp_path / "test_clip", bitrate=96000)
    assert out.exists()
    assert out.suffix in (".m4a", ".mp3")
    assert out.stat().st_size > 10_000

    decoded, dec_sr, dur = decode_audio(out, target_sr=sr)
    assert dec_sr == sr
    assert decoded.shape[0] == 2
    assert 9.5 <= dur <= 10.5
    assert np.all(np.isfinite(decoded))
    assert float(np.sqrt(np.mean(decoded ** 2))) > 0.05


def test_dsp_features_finite_and_treble_distinguishes_freq():
    sr = 44100
    low_tone = _sine_stereo(sr, 10.0, freq=220.0, amp=0.25)
    high_tone = _sine_stereo(sr, 10.0, freq=4400.0, amp=0.25)

    f_low = extract_dsp_features(low_tone, sr=sr)
    f_high = extract_dsp_features(high_tone, sr=sr)

    assert f_low.pitch.shape == (35,)
    assert f_low.treble.shape == (27,)
    assert f_low.rhythm.shape == (65,)
    assert np.all(np.isfinite(f_low.pitch))
    assert np.all(np.isfinite(f_low.treble))
    assert np.all(np.isfinite(f_low.rhythm))
    assert f_high.brightness_raw > f_low.brightness_raw
    assert f_low.rms_db == pytest.approx(20 * np.log10(0.25 / np.sqrt(2)), abs=0.5)


def test_monogram_cover_fallback(tmp_path: Path):
    img = generate_monogram_cover("Billie Eilish", "Ocean Eyes", size=256)
    assert img.size == (256, 256)
    out = tmp_path / "cover.jpg"
    img.save(out, format="JPEG")
    assert out.exists() and out.stat().st_size > 1000


def _fake_track(idx: int, rng: np.random.Generator) -> CachedTrack:
    base_clap = rng.normal(size=512).astype(np.float32)
    base_mert = rng.normal(size=768).astype(np.float32)
    base_pitch = rng.normal(size=35).astype(np.float32)
    base_treble = rng.normal(size=25).astype(np.float32)
    base_rhythm = rng.normal(size=65).astype(np.float32)
    clips = []
    for ci in range(2):
        clips.append(
            CachedClip(
                clip_index=ci,
                clip_file=f"clips/t{idx}_{ci:02d}.m4a",
                start_sec=float(ci * 30),
                duration_sec=10.0,
                rms_db=-14.0,
                bpm=120.0,
                key_label="Am",
                pitch_hz=220.0,
                brightness_raw=0.5 + idx * 0.05,
                pitch_vec=base_pitch + 0.05 * rng.normal(size=35).astype(np.float32),
                treble_vec=base_treble + 0.05 * rng.normal(size=25).astype(np.float32),
                rhythm_vec=base_rhythm + 0.05 * rng.normal(size=65).astype(np.float32),
                clap_vec=base_clap + 0.05 * rng.normal(size=512).astype(np.float32),
                mert_vec=base_mert + 0.05 * rng.normal(size=768).astype(np.float32),
            )
        )
    return CachedTrack(
        track_id=f"track-{idx}",
        rel_path=f"track-{idx}.mp3",
        title=f"Song {idx}",
        artist=f"Artist {idx}",
        album="Album",
        duration_sec=120.0,
        cover_file=f"covers/t{idx}.jpg",
        file_size=1000,
        mtime_ns=1000,
        config_hash="abc",
        clips=clips,
    )


def test_similarity_graph_invariants_and_zip_stored(tmp_path: Path):
    rng = np.random.default_rng(42)
    tracks = [_fake_track(i, rng) for i in range(6)]
    payload = build_library_payload(tracks, top_k=25, generated_at="2026-12-28T00:00:00+00:00")

    assert payload["hasMert"] is True
    assert len(payload["tracks"]) == 6
    assert len(payload["clips"]) == 12

    for cl in payload["clips"]:
        own_track = cl["track"]
        for lens in LENS_NAMES:
            nbrs = cl["neighbors"][lens]
            assert len(nbrs) == 5  # 6 tracks - 1 self
            seen_tracks = set()
            for ot, oc, sc in nbrs:
                assert ot != own_track
                assert ot not in seen_tracks
                seen_tracks.add(ot)
                assert 0 <= oc < len(payload["clips"])
                assert payload["clips"][oc]["track"] == ot
                assert 0 <= sc <= 100

    # Create dummy cover & clip files and test ZIP_STORED pack layout
    dist = tmp_path / "dist"
    (dist / "covers").mkdir(parents=True)
    (dist / "clips").mkdir(parents=True)
    for tr in payload["tracks"]:
        (dist / tr["cover"]).write_bytes(b"FAKEJPG" * 20)
    for cl in payload["clips"]:
        (dist / cl["file"]).write_bytes(b"FAKEM4A" * 50)

    write_library_json(payload, dist)
    copy_web_shell(dist)
    zip_path = build_stored_zip_pack(dist)
    assert zip_path.exists()

    # Verify every entry in zip is uncompressed (ZIP_STORED = 0) and readable via raw EOCD offsets
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            assert info.compress_type == zipfile.ZIP_STORED
        parsed = json.loads(zf.read("library.json"))
        assert len(parsed["tracks"]) == 6

    raw = zip_path.read_bytes()
    eocd = raw.rfind(b"\x50\x4b\x05\x06")
    assert eocd >= 0
    total_entries = struct.unpack_from("<H", raw, eocd + 10)[0]
    cd_offset = struct.unpack_from("<I", raw, eocd + 16)[0]
    assert total_entries == 1 + 6 + 12
    assert struct.unpack_from("<I", raw, cd_offset)[0] == 0x02014B50


def test_server_range_and_head_download_pack(tmp_path: Path):
    import threading
    import urllib.request
    from functools import partial
    from http.server import ThreadingHTTPServer

    from src.server import RangeHTTPRequestHandler

    dist = tmp_path / "dist"
    (dist / "clips").mkdir(parents=True)
    clip_bytes = bytes(range(256)) * 16
    (dist / "clips" / "sample.m4a").write_bytes(clip_bytes)
    zip_path = dist / "musicquiz-pack.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("library.json", '{"tracks":[],"clips":[]}')
    zip_size = zip_path.stat().st_size

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        partial(RangeHTTPRequestHandler, directory=str(dist)),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        r_clip = urllib.request.Request(f"{base}/clips/sample.m4a", headers={"Range": "bytes=0-1023"})
        with opener.open(r_clip, timeout=5) as resp:
            assert resp.status == 206
            assert resp.headers.get("Content-Type") in ("audio/mp4", "audio/x-m4a")
            assert resp.headers.get("Content-Range") == f"bytes 0-1023/{len(clip_bytes)}"
            assert len(resp.read()) == 1024

        r_head = urllib.request.Request(f"{base}/download-pack", method="HEAD")
        with opener.open(r_head, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Disposition") == 'attachment; filename="musicquiz-pack.zip"'
            assert int(resp.headers.get("Content-Length")) == zip_size
            assert resp.headers.get("Accept-Ranges") == "bytes"
            assert resp.read() == b""

        r_zip = urllib.request.Request(f"{base}/download-pack", headers={"Range": "bytes=0-3"})
        with opener.open(r_zip, timeout=5) as resp:
            assert resp.status == 206
            assert resp.read() == b"PK\x03\x04"
    finally:
        server.shutdown()
        server.server_close()


def test_server_capabilities_and_upload_api(tmp_path: Path):
    import threading
    import urllib.error
    import urllib.request
    from functools import partial
    from http.server import ThreadingHTTPServer

    from src.server import make_handler_class

    dist = tmp_path / "dist"
    uploads = tmp_path / "uploads"
    dist.mkdir(parents=True)
    handler_cls = make_handler_class(dist, uploads_root=uploads)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(handler_cls, directory=str(dist)))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        with opener.open(f"{base}/api/capabilities", timeout=5) as resp:
            assert resp.status == 200
            caps = json.loads(resp.read().decode("utf-8"))
            assert caps["canAnalyze"] is True
            assert caps["hasLibrary"] is False
            assert caps["running"] is False

        with opener.open(f"{base}/api/analysis-status", timeout=5) as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
            assert st["running"] is False and st["phase"] == "idle"

        # Valid audio upload with path traversal characters gets sanitized cleanly
        payload = b"FAKE_MP3_DATA_1234"
        req = urllib.request.Request(
            f"{base}/api/upload-file?session=test..1&name=../../evil/song.mp3",
            data=payload,
            method="POST",
            headers={"Content-Length": str(len(payload))},
        )
        with opener.open(req, timeout=5) as resp:
            assert resp.status == 200
            info = json.loads(resp.read().decode("utf-8"))
            assert info["ok"] is True
            assert info["filename"] == "song.mp3"
            assert info["session"] == "test1"
            saved = uploads / "test1" / "song.mp3"
            assert saved.is_file() and saved.read_bytes() == payload

        # Non-audio extension rejected with 400
        bad_req = urllib.request.Request(
            f"{base}/api/upload-file?session=test1&name=script.sh",
            data=b"#!/bin/sh",
            method="POST",
            headers={"Content-Length": "9"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
