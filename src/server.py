"""Local multi-threaded HTTP server with Byte-Range support, QR code, and upload/analyze API."""

from __future__ import annotations

import json
import mimetypes
import re
import socket
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import qrcode

from .audio import AUDIO_EXTENSIONS, scan_music_dir
from .builder import copy_web_shell
from .pipeline import analyze_library

mimetypes.add_type("audio/mp4", ".m4a")
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("application/javascript", ".js")

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
_SESSION_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def print_qr_code(url: str) -> None:
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    qr.print_ascii(invert=True)


def sanitize_session(raw: str) -> str:
    cleaned = _SESSION_RE.sub("", raw or "").strip()
    return cleaned[:48] or "default"


def sanitize_audio_filename(raw: str) -> str | None:
    name = Path(unquote(raw or "").replace("\\", "/")).name.strip()
    if not name or name in (".", ".."):
        return None
    if Path(name).suffix.lower() not in AUDIO_EXTENSIONS:
        return None
    return name


class AnalysisState:
    """Thread-safe progress tracker for in-UI server-side library analysis."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.phase = "idle"
        self.done = 0
        self.total = 0
        self.current = ""
        self.error: str | None = None
        self.completed = False
        self.tracks = 0
        self.clips = 0

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "phase": self.phase,
                "done": self.done,
                "total": self.total,
                "current": self.current,
                "error": self.error,
                "completed": self.completed,
                "tracks": self.tracks,
                "clips": self.clips,
            }

    def begin(self, total: int) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
            self.phase = "starting"
            self.done = 0
            self.total = total
            self.current = "Preparing analysis…"
            self.error = None
            self.completed = False
            self.tracks = 0
            self.clips = 0
            return True

    def update(self, phase: str, done: int, total: int, current: str) -> None:
        with self.lock:
            self.phase = phase
            self.done = done
            self.total = total
            self.current = current

    def finish(self, tracks: int, clips: int) -> None:
        with self.lock:
            self.running = False
            self.phase = "done"
            self.done = tracks
            self.total = tracks
            self.current = "Complete"
            self.error = None
            self.completed = True
            self.tracks = tracks
            self.clips = clips

    def fail(self, msg: str) -> None:
        with self.lock:
            self.running = False
            self.phase = "error"
            self.error = msg
            self.completed = False


class RangeHTTPRequestHandler(SimpleHTTPRequestHandler):
    """HTTP handler supporting Range requests (206 Partial Content) + upload/analyze API."""

    # Attached by serve_bundle / tests
    analysis_state: AnalysisState | None = None
    uploads_root: Path | None = None

    def _state(self) -> AnalysisState:
        if self.analysis_state is None:
            self.__class__.analysis_state = AnalysisState()
        return self.analysis_state

    def _uploads_dir(self) -> Path:
        if self.uploads_root is not None:
            return Path(self.uploads_root)
        return Path(self.directory).resolve().parent / ".uploads"

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self) -> None:
        clean_path = unquote(self.path.split("?", 1)[0])
        if clean_path == "/download-pack":
            pack_path = Path(self.directory) / "musicquiz-pack.zip"
            if not pack_path.is_file():
                self.send_error(404, "musicquiz-pack.zip not built. Run analyze with --zip.")
                return
            self._serve_file(pack_path, download_name="musicquiz-pack.zip", head_only=True)
            return
        super().do_HEAD()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        clean_path = unquote(parsed.path)

        if clean_path == "/api/capabilities":
            dist_dir = Path(self.directory)
            self._send_json(
                200,
                {
                    "canAnalyze": True,
                    "hasLibrary": (dist_dir / "library.json").is_file(),
                    "running": self._state().snapshot()["running"],
                },
            )
            return

        if clean_path == "/api/analysis-status":
            self._send_json(200, self._state().snapshot())
            return

        # Special route to download portable ZIP pack as attachment
        if clean_path == "/download-pack":
            pack_path = Path(self.directory) / "musicquiz-pack.zip"
            if not pack_path.is_file():
                self.send_error(404, "musicquiz-pack.zip not built. Run analyze with --zip.")
                return
            self._serve_file(pack_path, download_name="musicquiz-pack.zip")
            return

        file_path = Path(self.translate_path(self.path))
        if file_path.is_file() and self.headers.get("Range"):
            self._serve_file(file_path)
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        clean_path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        if clean_path == "/api/upload-file":
            session_id = sanitize_session((qs.get("session") or ["default"])[0])
            raw_name = (qs.get("name") or [""])[0]
            safe_name = sanitize_audio_filename(raw_name)
            if safe_name is None:
                self._send_json(400, {"error": f"Unsupported or invalid audio filename: {raw_name!r}"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if content_len <= 0:
                self._send_json(400, {"error": "Empty upload body"})
                return

            target_dir = self._uploads_dir() / session_id
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = (target_dir / safe_name).resolve()
            if target_dir.resolve() not in target_path.parents:
                self._send_json(400, {"error": "Invalid target path"})
                return

            remaining = content_len
            written = 0
            with target_path.open("wb") as fp:
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    fp.write(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)

            self._send_json(200, {"ok": True, "session": session_id, "filename": safe_name, "bytes": written})
            return

        if clean_path == "/api/start-analysis":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw_body.decode("utf-8") or "{}")
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            session_id = sanitize_session(str(payload.get("session", "default")))
            mert_precision = str(payload.get("mert_precision", "uint8"))
            if mert_precision not in ("uint8", "fp32"):
                mert_precision = "uint8"
            build_zip = bool(payload.get("build_zip", False))

            upload_dir = self._uploads_dir() / session_id
            if not upload_dir.is_dir():
                self._send_json(400, {"error": "No uploaded files found for this session."})
                return
            files = scan_music_dir(upload_dir)
            if not files:
                self._send_json(400, {"error": "Uploaded session contains no supported audio files."})
                return

            state = self._state()
            if not state.begin(len(files)):
                self._send_json(409, {"error": "Analysis is already running."})
                return

            dist_dir = Path(self.directory).resolve()

            def _worker() -> None:
                try:
                    res = analyze_library(
                        upload_dir,
                        dist_dir,
                        mert_precision=mert_precision,
                        build_zip=build_zip,
                        progress_cb=state.update,
                        verbose=False,
                    )
                    state.finish(res.tracks, res.clips)
                except Exception as exc:
                    state.fail(str(exc))

            threading.Thread(target=_worker, daemon=True).start()
            self._send_json(202, {"started": True, "files": len(files), "session": session_id})
            return

        self._send_json(404, {"error": f"Unknown endpoint: {clean_path}"})

    def _serve_file(self, file_path: Path, download_name: str | None = None, head_only: bool = False) -> None:
        size = file_path.stat().st_size
        ctype = self.guess_type(str(file_path))
        range_hdr = self.headers.get("Range")

        start, end = 0, size - 1
        status = 200
        if range_hdr:
            m = _RANGE_RE.match(range_hdr.strip())
            if m:
                s_str, e_str = m.groups()
                if s_str:
                    start = int(s_str)
                if e_str:
                    end = int(e_str)
                if not s_str and e_str:
                    start = max(0, size - int(e_str))
                    end = size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header(
            "Cache-Control",
            "no-cache" if file_path.name in ("index.html", "sw.js", "library.json") else "public, max-age=3600",
        )
        self.end_headers()

        if head_only:
            return

        with file_path.open("rb") as fp:
            fp.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fp.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        if args and isinstance(args[1], str) and args[1].startswith(("4", "5")):
            super().log_message(format, *args)


def make_handler_class(dist_dir: Path, uploads_root: Path | None = None) -> type[RangeHTTPRequestHandler]:
    state = AnalysisState()
    up_dir = Path(uploads_root) if uploads_root is not None else (Path(dist_dir).resolve().parent / ".uploads")

    class _BoundHandler(RangeHTTPRequestHandler):
        analysis_state = state
        uploads_root = up_dir

    return _BoundHandler


def serve_bundle(dist_dir: Path, port: int = 8420, host: str = "0.0.0.0") -> None:
    dist_dir = Path(dist_dir).resolve()
    if not (dist_dir / "index.html").exists():
        print(f"No web shell in {dist_dir}; copying MusicQuiz web shell so you can analyze songs in the UI.")
        copy_web_shell(dist_dir)

    handler_cls = make_handler_class(dist_dir)
    handler = partial(handler_cls, directory=str(dist_dir))
    server = ThreadingHTTPServer((host, port), handler)

    lan_ip = detect_lan_ip()
    url = f"http://{lan_ip}:{port}"
    print("=" * 56)
    print("  MusicQuiz server running")
    print(f"  On this PC : http://127.0.0.1:{port}")
    print(f"  On iPhone  : {url}")
    if (dist_dir / "musicquiz-pack.zip").exists():
        print(f"  Pack ZIP   : {url}/download-pack")
    print("  In-UI Upload: Enabled (CLAP + MERT ONNX + DSP)")
    print("=" * 56)
    print("Scan this QR code with your iPhone Camera:")
    print_qr_code(url)
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()
