# MusicQuiz

A simple, mobile-first music recognition game built around your own music library. It analyzes pitch, harmony, treble/brightness, timbre, rhythm, and neural audio embeddings so every round challenges you with genuinely similar-sounding songs.

## Features

- **In-UI music picker & analyzer**: Select audio files or a music folder right in the browser UI.
  - When running on the **PC server**, uploaded files are analyzed with **LAION CLAP** + **MERT-v1-95M (UINT8 ONNX)** + acoustic DSP and packed into fast 10s AAC clips with resized cover art.
  - When hosted statically (e.g. **GitHub Pages** / offline PWA), a built-in **in-browser JS analyzer** runs pitch, treble, key, BPM, and cover-art extraction locally and stores everything in IndexedDB — no upload or backend required.
- **Non-silent smart segmentation**: Samples ~1 ten-second clip every 30 seconds across each track (keeps instrumental, vocal, and tune+vocal sections; skips silent intros, gaps, and outros).
- **4 similarity lenses**: `Hybrid`, `Pitch & Key`, `Treble & Tone`, and `Neural Vibe`.
- **7 game modes**:
  1. **Classic** — Pick the song from similar-sounding tracks.
  2. **Split Ears (L / R)** — Two songs hard-panned Left & Right (*Which Ear?* or *Name Both*).
  3. **Dual Blend** — Two similar songs mixed together in both ears.
  4. **Treble / Bass Filter** — Guess through Treble Only (`>3.2 kHz`), Bass Only (`<320 Hz`), or Telephone bandpass EQ.
  5. **Shrink Streak** — Clips shorten (`4s → 3s → 2s → 1.2s → 0.8s → 0.5s`) as your streak rises.
  6. **Backwards** — Reversed playback with a *Play Forward* reveal button.
  7. **Pitch / Speed Warp** — Slowed (`0.78×`) or Sped Up (`1.26×`) with a *Play Original* reveal button.
- **Plain, classic cover-art UI**: Neutral light/dark theme, square cover art tiles, L/R headphone test button, and zero bloat.

## Quick Start (PC + iPhone over Wi-Fi)

Requires Python 3.11 or 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

### Option A — Launch UI and pick songs inside it
```bash
uv run musicquiz serve
```
Open the printed URL (or scan the terminal QR code on your iPhone), click **Analyze Songs** / **Pack**, and select your music files or folder.

### Option B — Analyze a folder directly from the CLI
```bash
uv run musicquiz analyze /path/to/Music --out dist --zip
uv run musicquiz serve
```
- The first run downloads ~405 MB of ONNX models from Hugging Face (`Xenova/larger_clap_music_and_speech` ~282 MB + `xycld/music-align-mert` `mert_uint8.onnx` ~123 MB). Zero PyTorch required.
- Use `--mert-precision fp32` for FP32 MERT weights instead of UINT8.
- Results are cached per track in `.cache/features.sqlite`, so re-running only processes new or changed files.

## Playing Offline on iPhone (No Sideloading)

1. Export the tiny music-free PWA shell (`~90 KB`, zero audio files inside):
   ```bash
   uv run musicquiz export-shell --out shell
   ```
2. Host `shell/` on any free HTTPS static host (GitHub Pages, Cloudflare Pages, or Tailscale Serve) and tap **Share → Add to Home Screen** in iPhone Safari.
3. Either:
   - Import your PC-built `dist/musicquiz-pack.zip` (uncompressed `ZIP_STORED`, streams into IndexedDB with low RAM), **or**
   - Select songs directly inside the app to analyze them right on your phone.

## Project Structure

```text
src/             Python CLI, PyAV decoder, DSP, ONNX models, cache, similarity graph, HTTP server
web/             Classic zero-dependency mobile web app, Web Audio engine, ZIP importer, in-browser analyzer
tests/           Automated unit & server API tests
```

## Tests

```bash
uv run pytest -v
```
