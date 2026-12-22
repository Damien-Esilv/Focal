<div align="center">
  <img src="assets/logo.png" alt="Focal Logo" width="120" height="120" />
  <h1>Focal</h1>
  <p><strong>100% Local AI Photo Finder for Events, Galleries, Cloud Drives, Parties, Weddings…</strong></p>
  <p><a href="#highlights"><img src="https://img.shields.io/badge/Offline-No_Cloud-031B36?style=flat-square" alt="Offline" /></a>&nbsp;&nbsp;<a href="#quick-start-desktop-app--recommended"><img src="https://img.shields.io/badge/macOS_%7C_Win_%7C_Linux-0B2C52?style=flat-square" alt="macOS, Windows, Linux" /></a>&nbsp;&nbsp;<a href="#license"><img src="https://img.shields.io/badge/MIT-FF2C17?style=flat-square" alt="MIT License" /></a>&nbsp;&nbsp;<a href="#highlights"><img src="https://img.shields.io/badge/EN_%7C_FR-2D2D2D?style=flat-square" alt="EN / FR" /></a></p>
</div>

---

**Focal** lets you paste any online photo gallery link, public Cloud Drive link (**Google Drive, iCloud Shared Albums, Dropbox, Google Photos**), or local folder, drop a few reference photos of yourself and your friends, and automatically export every full-resolution photo where each person (or pet) appears into dedicated folders — completely locally on your machine.

## Highlights

- **Native Desktop App (Zero Python Required)** — Available as a standalone installer for **macOS (Apple Silicon & Intel)**, **Windows**, and **Linux** via [GitHub Releases](https://github.com/Damien-Esilv/Focal/releases), powered by a fast Tauri v2 shell and an embedded `--onedir` backend that starts in ~1–2 seconds and exits cleanly when closed.
- **100% Local & Private** — Runs strictly on `127.0.0.1` using **InsightFace (`buffalo_l`)** for human faces and on-demand **MegaDetector v6 + `open-noodle/pet-recognition`** for pets via ONNX Runtime. Reference photos never leave your computer.
- **Public Cloud Drives & Full-Resolution Galleries** — Automatically resolves public **Google Drive, iCloud Shared Albums, Dropbox, Google Photos, and Pixieset** links, photographer sites built with **Wix, Squarespace, Showit, Format, or Pixpa** (OneDrive: download the folder as a `.zip` and use it as the source), and upgrades WordPress (`-scaled`/`-WxH`), Jetpack, Squarespace, Shopify, Cloudinary, and Imgix URLs to original full-resolution files with intact EXIF metadata.
- **Individual Pet Recognition (Dogs, Cats, Rabbits & More)** — Switch a profile to **Animal** in Step 2 to track individual pets, boosted by optional **collar color cues** and **linked owner co-occurrence**.
- **Built-in Settings, Model Manager & Automatic Updates** — Open the **☰ menu → Settings & AI Models** anytime to manage disk usage, choose between `Pet Re-ID Base` (recommended) and `Small` (lighter), or download/delete models with live progress (auto-downloads the face model on first launch). Automatic GitHub Releases update detection notifies you in the top bar.
- **Unified Single-Folder Local Storage** — All app data (database, people, photo cache, logs, and AI models) lives inside **one single folder** (automatically removed when checking *"Delete the application data"* in the Windows uninstaller):
  - **macOS (Desktop App):** `~/Library/Application Support/com.damienesilv.focal/`
  - **Windows (Desktop App):** `%APPDATA%\com.damienesilv.focal\`
  - **Linux (Desktop App):** `~/.local/share/com.damienesilv.focal/`
  - **Source / Browser Mode:** `<Focal folder>/data/`
- **Zero-Config Hardware Acceleration** — Automatically detects your hardware and uses the fastest backend for your machine: **Apple CoreML** (Apple Silicon M1–M4), **tuned CPU MLAS** (Intel Macs & Linux), unified **DirectML GPU** (auto-selecting discrete NVIDIA / AMD / Intel Arc GPUs even on hybrid Optimus laptops) + **AVX-512/AVX2 CPU MLAS** on Intel iGPU Windows laptops, and dedicated **NVIDIA CUDA / AMD ROCm / Intel OpenVINO** in Source / CLI mode.
- **Smart Group Reference Photos & 1-Click Face Picker** — Upload solo or group photos in a unified Grid/List dropzone: solo & confirmed faces act as anchors to auto-select the right person in group photos, ambiguous photos are flagged *"To confirm"* with a pre-search warning, and an interactive bounding-box modal lets you inspect or fix any selection in 1 click.
- **Lossless EXIF GPS & Per-Camera Overnight Date Fixing** — Search any venue via OpenStreetMap Nominatim and inject GPS coordinates via `piexif` without re-encoding pixels. Fixes missing or suspect dates across overnight events (`20:00 → 05:00`) using per-camera natural sequence ordering while preserving real EXIF clock times.
- **Instant Cache Recalculation** — Embeddings are cached per event so you can add a friend or tune sensitivity in seconds without re-downloading.
- **Auto-Detected Bilingual UI & Installers (EN / FR)** — Automatically opens in French if your OS/browser is in French (English otherwise) and remembers your manual choice.

---

## Screenshots

### Step 1 — Source Selection
![Focal Home](assets/screenshot-home.png)

### Step 2 — People & Reference Photos
![Focal People](assets/screenshot-people.png)

### Step 3 — Event Settings, GPS & Multi-Day Date EXIF
![Focal Settings](assets/screenshot-settings.png)

### Step 4 — Results & Sorted Folders (People + Pets)
![Focal Results](assets/screenshot-results.png)

---

## Quick Start (Desktop App — Recommended)

No Python, no Terminal, no coding required:

1. Go to **[GitHub Releases](https://github.com/Damien-Esilv/Focal/releases/latest)**.
2. Download the installer for your system:
   - **macOS (Apple Silicon M1/M2/M3/M4):** `Focal_*_aarch64.dmg`
   - **macOS (Intel):** `Focal_*_x64.dmg`
   - **Windows (64-bit):** `Focal_*_x64-setup.exe` (or `.msi`)
   - **Linux (64-bit):** `Focal_*_amd64.deb` (Ubuntu/Debian) or `Focal-*.x86_64.rpm` (Fedora/RHEL)
3. Install and launch **Focal**. On first launch, Focal automatically downloads the facial recognition model with a live progress bar.

> **macOS (Apple Silicon / Sequoia+):** Because Focal is free, open-source, and not notarized with a paid Apple Developer ID ($99/year), macOS may display *"Focal is damaged and can't be opened"* when downloaded from a browser. After dragging `Focal.app` into `/Applications`, run once in Terminal:
> ```bash
> xattr -cr /Applications/Focal.app
> ```
> Then open Focal normally.

### Desktop App vs. Source / CLI — Which One for Best Performance?

Each compiled Desktop installer is strictly isolated per OS (no Windows libraries in macOS/Linux builds and vice-versa) and intentionally kept lightweight by **not** bundling heavy vendor runtimes like **Intel OpenVINO (~160 MB)**, **NVIDIA CUDA (~1.8 GB)**, or **AMD ROCm**:

- **Use the Desktop App (recommended for most users):**
  - **macOS (Apple Silicon & Intel):** Identical top speed (Apple CoreML / tuned CPU MLAS).
  - **Windows:** One single lightweight `.exe` bundling `onnxruntime-directml` (~25 MB delta), which automatically accelerates discrete **NVIDIA / AMD / Intel Arc** GPUs via DirectML (including hybrid Optimus laptops) and switches to tuned **AVX-512/AVX2 CPU MLAS** on Intel iGPU laptops.
- **Use the Source / CLI Installer (`install.bat` / `install.sh`) for absolute maximum performance:**
  - Automatically detects your exact machine and installs **only** the dedicated accelerator it needs — **NVIDIA CUDA** (fastest on NVIDIA RTX/GTX), **AMD ROCm** (Linux AMD GPUs), or **Intel OpenVINO** (~160 MB, extra speedup on Windows/Linux Intel iGPU laptops).

> **Tip:** If you want the best possible speed on an NVIDIA GPU, a Linux GPU, or an Intel iGPU laptop — **or if you ever feel face analysis is taking too long and you're unsure** — install Focal via the **Source / CLI** method below (`install.bat` / `install.sh`) instead of the compiled desktop app.

---

## Quick Start (From Source / Browser Mode)

If you prefer running Focal from source in your browser (supports **Python 3.10 to 3.13** — if Python is missing or incompatible, the installer offers to download Python 3.12 automatically, either isolated inside `.python/` or at your OS default dev location):

### macOS & Linux
1. Clone the repo (or download & unzip from GitHub):
   ```bash
   git clone https://github.com/Damien-Esilv/Focal.git && cd Focal
   ```
2. Run the one-time setup (auto-detects your OS language FR/EN and hardware):
   ```bash
   bash install.sh
   ```
3. **Launch anytime:** double-click **`Focal.app`** (macOS), **`Launch Focal.desktop`** (Linux), or run `./start.sh`.

### Windows (NVIDIA, AMD, Intel, or CPU)
1. Clone or download & unzip the repository.
2. Double-click **`install.bat`**:
   - Automatically checks/installs compatible Python 3.12, detects your GPU (NVIDIA CUDA / DirectML), installs minimal dependencies, and creates a **`Focal`** shortcut on your Desktop.
3. **Launch anytime:** double-click the **`Focal`** icon on your Desktop (or **`Launch Focal.vbs`**).

> **Troubleshooting / Re-detect GPU:** Run `.venv/bin/python scripts/setup_runtime.py` (macOS/Linux) or `.venv\Scripts\python.exe scripts\setup_runtime.py` (Windows). Startup and runtime logs are stored in `data/server.log` (or `<AppData>/Focal/logs/` in desktop mode).

---

## Project Structure (Single Source of Truth)

```text
Focal/
├── src-tauri/                    # Tauri v2 Rust desktop shell, splash screen & lifecycle manager
├── .github/workflows/
│   ├── ci.yml                    # Parallel CI (lint/static, pytest, Rust cargo check)
│   ├── e2e.yml                   # Builds the installers once per OS, then tests them on fresh machines
│   └── release.yml               # Publishes the installers tested by e2e.yml (Mac ARM/Intel, Win, Linux)
├── install.sh / start.sh         # macOS & Linux bilingual auto-setup & browser launcher
├── install.bat / Launch Focal.*  # Windows bilingual auto-setup & silent launcher
├── app.py                        # Local FastAPI entry point, static mounts & lifecycle watchdog
├── routes/                       # Modular FastAPI routers (events, people, models, results)
├── assets/                       # Master logo, icons & README screenshots (screenshots excluded from app builds)
├── core/
│   ├── config.py                 # Single source of truth for app constants & unified DATA_DIR paths
│   ├── logging_utils.py          # Centralized runtime & crash logging
│   ├── updater.py                # GitHub Releases update checker
│   ├── cloud_sources.py          # Public Cloud Drive resolvers (Google Drive, iCloud, Dropbox, Google Photos)
│   ├── hardware.py               # Auto-detection (Apple CoreML, CUDA, DirectML, ROCm, CPU)
│   ├── model_hub.py              # On-demand AI model catalog, HTTP Range resumable downloader & disk manager
│   ├── storage.py                # Local JSON state & per-event cache
│   ├── scraper.py                # Multi-strategy HD gallery scraper + original-quality URL upgrader
│   ├── face_engine.py            # InsightFace (buffalo_l) + parallel prefetch + .npz cache
│   ├── pet_engine.py             # MegaDetector v6 INT8 + Pet Re-ID + collar/owner matching
│   ├── geo_exif.py               # Nominatim geocoding + lossless GPS & per-camera overnight Date EXIF
│   └── pipeline.py               # Background job runner, SSE progress & hybrid export
├── .technical/                   # Architecture & engineering standards
├── static/
│   ├── index.html                # 4-step editorial wizard UI
│   ├── fonts/                    # Self-hosted Geist & DM Sans .woff2 fonts (100% offline)
│   ├── css/                      # Token-driven styles (tokens, components, layout)
│   └── js/                       # Modular ES controllers (i18n, api, nebula, app/*)
├── scripts/
│   ├── build_sidecar.py          # Fast --onedir PyInstaller sidecar bundler for Tauri
│   ├── run_server.py             # Sidecar & server entrypoint with crash logging
│   ├── ensure_python.ps1         # Bilingual Windows Python 3.10–3.13 auto-installer
│   ├── setup_runtime.py          # Zero-bloat cross-platform ORT & GPU/CPU auto-installer
│   ├── sync_logo.py              # Regenerates .ico & .icns from assets/logo.png
│   └── create_windows_shortcut.ps1
└── tests/                        # Automated pytest suite
```

### Customizing Brand & Theme
- **Colors / Fonts**: edit a single variable in `static/css/tokens.css`.
- **Copy / Languages**: edit `static/js/i18n.js`.
- **Logo**: replace `assets/logo.png` and run `.venv/bin/python scripts/sync_logo.py` to update the macOS `.app` icon and Windows `.ico` automatically.

## Development & Tests

```bash
FOCAL_DATA_DIR="$(mktemp -d)" FOCAL_NO_AUTO_SHUTDOWN=1 FOCAL_OFFLINE_TESTS=1 .venv/bin/python -m pytest -v
```

## License

Focal is free and open-source software released under the **[MIT License](LICENSE)**. You are completely free to use, copy, modify, merge, publish, distribute, or adapt it for any personal or commercial project.
