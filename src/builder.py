"""Static bundle builder, app icon generator, shell exporter, and ZIP_STORED pack writer."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

def _find_web_dir() -> Path:
    here = Path(__file__).resolve().parent
    for parent in (here, *here.parents):
        candidate = parent / "web"
        if (candidate / "index.html").is_file():
            return candidate
    cwd_candidate = Path.cwd() / "web"
    if (cwd_candidate / "index.html").is_file():
        return cwd_candidate
    return here.parent.parent / "web"


WEB_SRC_DIR = _find_web_dir()

SHELL_FILES = [
    "index.html",
    "styles.css",
    "analyzer.js",
    "app.js",
    "audio-engine.js",
    "storage.js",
    "sw.js",
    "manifest.webmanifest",
]


def generate_app_icons(out_dir: Path) -> list[Path]:
    """Generate clean, classic monochrome PNG icons for iPhone Add-to-Home-Screen."""
    icons_dir = out_dir / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for size in (192, 512):
        img = Image.new("RGB", (size, size), (24, 24, 24))
        draw = ImageDraw.Draw(img)
        pad = int(size * 0.14)
        draw.rectangle([pad, pad, size - pad, size - pad], outline=(240, 240, 236), width=max(3, size // 48))

        # Simple geometric eighth-note glyph (clean, crisp, timeless)
        cx = size // 2
        stem_x = int(cx + size * 0.08)
        top_y = int(size * 0.28)
        bot_y = int(size * 0.66)
        r = int(size * 0.11)
        w = max(5, size // 22)

        # Note head
        draw.ellipse([stem_x - r * 2 + w, bot_y - r, stem_x + w // 2, bot_y + r], fill=(240, 240, 236))
        # Stem
        draw.rectangle([stem_x - w // 2, top_y, stem_x + w // 2, bot_y], fill=(240, 240, 236))
        # Flag bar
        flag_pts = [
            (stem_x - w // 2, top_y),
            (stem_x + int(size * 0.18), top_y + int(size * 0.08)),
            (stem_x + int(size * 0.18), top_y + int(size * 0.17)),
            (stem_x - w // 2, top_y + int(size * 0.09)),
        ]
        draw.polygon(flag_pts, fill=(240, 240, 236))

        path = icons_dir / f"icon-{size}.png"
        img.save(path, format="PNG")
        created.append(path)
    return created


def copy_web_shell(out_dir: Path) -> None:
    """Copy the music-free static web app shell into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SHELL_FILES:
        src = WEB_SRC_DIR / name
        if not src.exists():
            raise FileNotFoundError(f"Missing web asset: {src}")
        shutil.copy2(src, out_dir / name)
    generate_app_icons(out_dir)


def write_library_json(payload: dict, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "library.json"
    target.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return target


def build_stored_zip_pack(dist_dir: Path, zip_path: Path | None = None) -> Path:
    """Create an uncompressed ZIP_STORED pack for zero-RAM File.slice() import on iPhone Safari."""
    dist_dir = Path(dist_dir)
    target = Path(zip_path) if zip_path else (dist_dir / "musicquiz-pack.zip")
    target.parent.mkdir(parents=True, exist_ok=True)

    lib_file = dist_dir / "library.json"
    if not lib_file.exists():
        raise FileNotFoundError(f"library.json not found in {dist_dir}")

    payload = json.loads(lib_file.read_text(encoding="utf-8"))
    rel_files: list[str] = ["library.json"]
    seen: set[str] = {"library.json"}

    for tr in payload.get("tracks", []):
        cf = tr.get("cover")
        if cf and cf not in seen and (dist_dir / cf).exists():
            seen.add(cf)
            rel_files.append(cf)

    for cl in payload.get("clips", []):
        cf = cl.get("file")
        if cf and cf not in seen and (dist_dir / cf).exists():
            seen.add(cf)
            rel_files.append(cf)

    tmp_target = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_target, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for rel in rel_files:
            zf.write(dist_dir / rel, arcname=rel)
    tmp_target.replace(target)
    return target
