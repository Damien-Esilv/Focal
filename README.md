<div align="center">
  <img src="assets/logo.png" alt="Focal Logo" width="120" height="120" />
  <h1>Focal</h1>
  <p><strong>100% Local AI Photo Finder for Events, Galleries, Parties, Weddings…</strong></p>
  <p><a href="#highlights"><img src="https://img.shields.io/badge/Offline-No_Cloud-031B36?style=flat-square" alt="Offline" /></a>&nbsp;&nbsp;<a href="#quick-start-no-coding-required"><img src="https://img.shields.io/badge/macOS_%7C_Win_%7C_Linux-0B2C52?style=flat-square" alt="macOS, Windows, Linux" /></a>&nbsp;&nbsp;<a href="#license"><img src="https://img.shields.io/badge/MIT-FF2C17?style=flat-square" alt="MIT License" /></a>&nbsp;&nbsp;<a href="#highlights"><img src="https://img.shields.io/badge/EN_%7C_FR-2D2D2D?style=flat-square" alt="EN / FR" /></a></p>
</div>

---

**Focal** lets you paste any online photo gallery URL (or choose a local folder), drop a few reference photos of yourself and your friends, and automatically export every full-resolution photo where each person appears into dedicated folders — completely offline on your computer.

## Highlights

- **100% Local & Private** — Runs strictly on `127.0.0.1` using **InsightFace (`buffalo_l`)** for human faces and on-demand **MegaDetector v6 + `open-noodle/pet-recognition`** for pets via ONNX Runtime. Reference photos never leave your computer.
- **Individual Pet Recognition (Dogs, Cats, Rabbits & More)** — Switch a profile to **Animal** in Step 2 to track individual pets (even two Golden Retrievers or two Australian Shepherds in the same event), boosted by optional **collar color cues** and **linked owner co-occurrence**.
- **Built-in Settings & Model Manager** — Open the **☰ menu → Settings & AI Models** anytime to view disk usage, choose between `Pet Re-ID Base` (recommended) and `Small` (lighter), download models with live progress, or delete unused models (human or animal) to save disk space. Missing models for selected profiles download automatically in the background while you configure Step 3.
- **Zero-Config Hardware Acceleration** — Automatically detects your computer during setup and installs **only** the runtime you need (never bloated extra GPU packages): **Apple CoreML** (Apple Silicon M1–M4), **tuned CPU MLAS** (Intel Macs), **NVIDIA CUDA** or **DirectML GPU** (Windows NVIDIA, AMD & Intel), and **NVIDIA CUDA / AMD ROCm / Intel OpenVINO** (Linux), with automatic runtime verification and safe CPU fallback.
- **Auto-Close Local Server** — Starts with a double-click and automatically shuts down a few seconds after you close the browser tab (unless a scan is actively running).
- **Multi-Person & Shared Photos** — Track multiple people across events. Output is neatly organized as `<Output>/<Event Name>/<Person Name>/`. If two searched people appear together in the same photo, it is copied into **both** folders.
- **Smart Group Reference Photos & 1-Click Face Picker** — Upload solo or group photos as references: solo & confirmed faces act as anchors to auto-select the right person in group photos (even in the background), ambiguous photos are safely flagged *"To confirm"* and skipped during search until confirmed, and a circular face-crop badge + interactive bounding-box modal lets you inspect or fix any selection in 1 click (including common-face discovery when only group photos exist).
- **Always Full Resolution** — Automatically extracts full-res links from Envira Gallery, WordPress galleries, Lightbox/Fancybox/PhotoSwipe pages, or local folders (never low-res thumbnails).
- **Lossless EXIF GPS Tagging** — Search any venue via OpenStreetMap Nominatim and inject GPS coordinates via `piexif` **without re-encoding pixels** — only when GPS metadata is missing.
- **Smart Multi-Day / Overnight EXIF Date Fixing** — Fixes photos with missing dates or suspect download dates ("today") while **preserving original EXIF clock times** across overnight events (e.g. `20:00 → 05:00` next morning: `22:35` stays on Day 1, `02:15` maps to Day 2). If no EXIF time exists at all, timestamps are distributed chronologically across the event window.
- **Instant Cache Recalculation** — Face embeddings are cached per event so you can add a friend or tune sensitivity in seconds without re-downloading.
- **Bilingual UI (EN / FR)** — Switch language anytime from the top bar.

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

## Quick Start (No Coding Required)

You only need **Python 3.10, 3.11, or 3.12** installed on your computer. Everything else (including GPU acceleration for your specific chip) is detected and configured automatically.

### macOS (Apple Silicon M1–M4 & Intel Macs)
1. **Install Python 3.12** (skip if already installed):
   - Download from [python.org/downloads](https://www.python.org/downloads/) (official `.pkg` installer) **or** via Homebrew: `brew install python@3.12`.
2. **Download & open the Focal folder** (Code → Download ZIP on GitHub, then unzip it — or `git clone`).
3. **One-time setup:** open **Terminal**, drag the `Focal` folder onto the Terminal icon (or `cd` into it), and run:
   ```bash
   ./install.sh
   ```
4. **Launch anytime:** double-click **`Focal.app`** in Finder (you can drag it to your Dock or `/Applications`).
   - Opens Focal directly in your browser and shuts down automatically a few seconds after you close the tab.

### Windows (NVIDIA, AMD, Intel, or CPU)
1. **Install Python 3.12** (skip if already installed):
   - Download from [python.org/downloads](https://www.python.org/downloads/) and **check *"Add Python to PATH"*** at the bottom of the installer.
2. **Download & open the Focal folder** (Code → Download ZIP on GitHub, then unzip it — **or** `git clone`).
3. **One-time setup:** double-click **`install.bat`** (or run `install.bat` in Terminal / PowerShell):
   - Automatically detects your graphics card (NVIDIA CUDA or AMD/Intel DirectML GPU), installs strictly what your PC needs, and creates a **`Focal`** shortcut on your **Desktop** with the Focal icon (the Windows equivalent of `Focal.app` on Mac).
4. **Launch anytime:** double-click the **`Focal`** shortcut on your Desktop (or **`Launch Focal.vbs`** in the folder — starts silently in the background and auto-closes when you close the browser tab).
   - *(Tip: if you skipped `install.bat`, double-clicking `Launch Focal.vbs` directly will also auto-install everything and create the Desktop shortcut on first run.)*

### Linux (NVIDIA, AMD ROCm, Intel, or CPU)
1. Make sure **Python 3.10–3.12** (`python3.12-venv` on Ubuntu/Debian) is installed:
   ```bash
   sudo apt update && sudo apt install -y python3.12 python3.12-venv
   ```
2. In the `Focal` folder, run the one-time automatic setup (detects NVIDIA CUDA, AMD ROCm, Intel OpenVINO, or CPU):
   ```bash
   ./install.sh
   ```
3. Launch Focal anytime by **double-clicking `Launch Focal.desktop`**, opening **Focal** directly from your desktop application menu, or running:
   ```bash
   ./start.sh
   ```

> **Troubleshooting / Re-detect GPU:** If you upgrade your graphics drivers or move the folder, run `.venv/bin/python scripts/setup_runtime.py` (macOS/Linux) or `.venv\Scripts\python.exe scripts\setup_runtime.py` (Windows) to re-verify your hardware accelerator.

---

## Project Structure (Single Source of Truth)

```text
Focal/
├── Focal.app/                    # Double-click macOS launcher (AppIcon.icns)
├── install.bat                   # Windows one-click setup + Desktop icon shortcut (Focal.lnk)
├── Launch Focal.vbs              # Silent double-click Windows launcher
├── Launch Focal.bat              # Windows auto-setup (CUDA/DirectML) & server runner
├── install.sh                    # macOS / Linux one-command setup (+ Linux .desktop launcher)
├── start.sh                      # macOS / Linux local launcher
├── app.py                        # Local FastAPI entry point, static mounts & lifecycle watchdog
├── routes/                       # Modular FastAPI routers (events, people, models, results)
├── assets/
│   ├── logo.png                  # Master logo (used by Web UI, favicon, README & icon sync)
│   ├── icon.ico                  # Auto-generated Windows multi-size icon
│   └── screenshot-*.png          # App screenshots
├── core/
│   ├── config.py                 # Single source of truth for app constants & paths
│   ├── hardware.py               # Auto-detection (Apple CoreML, CUDA, DirectML, ROCm, CPU)
│   ├── model_hub.py              # On-demand AI model catalog, SSE downloader & disk manager
│   ├── storage.py                # Local JSON state & per-event cache
│   ├── scraper.py                # Multi-strategy HD gallery scraper + local folder mode
│   ├── face_engine.py            # InsightFace (buffalo_l) + parallel prefetch + .npz cache
│   ├── pet_engine.py             # MegaDetector v6 INT8 + Pet Re-ID + collar/owner matching
│   ├── geo_exif.py               # Nominatim geocoding + lossless GPS & multi-day Date EXIF
│   └── pipeline.py               # Background job runner, SSE progress & hybrid export
├── .technical/
│   └── README.md                 # AI-agent technical architecture & optimization guide
├── static/
│   ├── index.html                # 4-step editorial wizard UI
│   ├── fonts/                    # Self-hosted Geist & DM Sans .woff2 fonts (100% offline)
│   ├── css/
│   │   ├── fonts.css             # Local @font-face declarations
│   │   ├── tokens.css            # Single source of truth for all colors, fonts & motion
│   │   ├── components/           # Focused component styles (shell, results, models_pets)
│   │   └── layout.css            # Wizard views & responsive layout
│   └── js/
│       ├── i18n.js               # Single source of truth for EN / FR copy
│       ├── api.js                # API client & auto-close heartbeat
│       ├── components.js         # Reusable DOM component renderers
│       ├── app/                  # Modular controllers (state, events, people, results, models)
│       └── app.js                # Wizard bootstrapper & global shortcuts
├── scripts/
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
FOCAL_NO_AUTO_SHUTDOWN=1 .venv/bin/python -m pytest -v
```

## License

Focal is free and open-source software released under the **[MIT License](LICENSE)**. You are completely free to use, copy, modify, merge, publish, distribute, or adapt it for any personal or commercial project.
