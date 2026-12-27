"""MusicQuiz CLI: download-models, analyze, serve, export-shell."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from .builder import copy_web_shell
from .models import download_models
from .pipeline import analyze_library, dir_size_mb
from .server import serve_bundle


def cmd_download_models(args: argparse.Namespace) -> int:
    paths = download_models(mert_precision=args.mert_precision, skip_mert=args.skip_mert)
    print(f"CLAP ONNX  : {paths.clap_onnx} ({paths.clap_onnx.stat().st_size / 1e6:.1f} MB)")
    print(f"CLAP cfg   : {paths.clap_preprocessor}")
    if paths.mert_onnx:
        mert_size = paths.mert_onnx.stat().st_size
        data_file = Path(str(paths.mert_onnx) + ".data")
        if data_file.exists():
            mert_size += data_file.stat().st_size
        print(f"MERT ({paths.mert_precision}): {paths.mert_onnx} ({mert_size / 1e6:.1f} MB)")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    try:
        res = analyze_library(
            Path(args.music_dir),
            Path(args.out),
            cache_db=Path(args.cache_db) if args.cache_db else None,
            stride_seconds=args.stride_seconds,
            clip_duration=args.clip_duration,
            max_clips_per_song=args.max_clips_per_song,
            bitrate=args.bitrate,
            mert_precision=args.mert_precision,
            skip_mert=args.skip_mert,
            threads=args.threads,
            workers=args.workers,
            limit=args.limit,
            build_zip=args.zip,
            force=args.force,
            verbose=True,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Tracks in bundle : {res.tracks}")
    print(f"Clips in bundle  : {res.clips}")
    print(f"library.json     : {res.library_path.stat().st_size / (1024 * 1024):.2f} MB")
    if res.zip_path is not None:
        print(f"Pack ZIP         : {res.zip_path} ({res.zip_path.stat().st_size / (1024 * 1024):.1f} MB)")
    print(f"Total dist/ size : {res.dist_size_mb:.1f} MB")
    print(f"Done in {res.elapsed_sec / 60.0:.1f} min.")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    serve_bundle(Path(args.dir), port=args.port, host=args.host)
    return 0


def cmd_export_shell(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    copy_web_shell(out_dir)
    print(f"Exported music-free MusicQuiz shell to {out_dir} ({dir_size_mb(out_dir):.2f} MB)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="musicquiz", description="MusicQuiz analyzer and local server.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-models", help="Download ONNX music models from HuggingFace Hub.")
    p_dl.add_argument("--mert-precision", choices=["uint8", "fp32"], default="uint8")
    p_dl.add_argument("--skip-mert", action="store_true")
    p_dl.set_defaults(func=cmd_download_models)

    p_an = sub.add_parser("analyze", help="Analyze music folder and build static MusicQuiz bundle.")
    p_an.add_argument("music_dir", help="Path to local music folder.")
    p_an.add_argument("--out", default="dist", help="Output directory (default: dist).")
    p_an.add_argument("--cache-db", default=None, help="Path to SQLite feature cache.")
    p_an.add_argument("--stride-seconds", type=float, default=30.0, help="Seconds between candidate clip bands.")
    p_an.add_argument("--clip-duration", type=float, default=10.0, help="Duration of each exported clip in seconds.")
    p_an.add_argument("--max-clips-per-song", type=int, default=10, help="Max clips kept per song.")
    p_an.add_argument("--bitrate", type=int, default=96000, help="Clip AAC bitrate in bps (default: 96000).")
    p_an.add_argument("--mert-precision", choices=["uint8", "fp32"], default="uint8")
    p_an.add_argument("--skip-mert", action="store_true", help="Skip MERT (faster smoke test).")
    p_an.add_argument("--threads", type=int, default=4, help="ONNX intra-op CPU threads.")
    p_an.add_argument("--workers", type=int, default=4, help="Parallel clip encode/DSP workers per track.")
    p_an.add_argument("--limit", type=int, default=None, help="Only analyze first N songs.")
    p_an.add_argument("--zip", action="store_true", help="Also build dist/musicquiz-pack.zip (ZIP_STORED).")
    p_an.add_argument("--force", action="store_true", help="Re-analyze even if cached.")
    p_an.set_defaults(func=cmd_analyze)

    p_sv = sub.add_parser("serve", help="Serve dist/ over local Wi-Fi with QR code (auto-initializes UI shell).")
    p_sv.add_argument("--dir", default="dist", help="Bundle directory to serve.")
    p_sv.add_argument("--port", type=int, default=8420)
    p_sv.add_argument("--host", default="0.0.0.0")
    p_sv.set_defaults(func=cmd_serve)

    p_sh = sub.add_parser("export-shell", help="Export tiny music-free PWA shell for private HTTPS hosting.")
    p_sh.add_argument("--out", default="shell")
    p_sh.set_defaults(func=cmd_export_shell)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
