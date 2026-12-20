# AI Engineering Guide — Focal

This document defines mandatory software engineering rules for all human and AI-assisted contributions to **Focal** (Python FastAPI + Vanilla JS/CSS + Tauri v2 Desktop App).

---

## 1. Mandatory Internationalization (`i18n`)
- **Zero hardcoded user-facing strings** in `static/index.html` or JS controllers.
- Every UI label, tooltip, toast, confirmation dialog, and error message must go through `data-i18n` / `t("key", vars)` in `static/js/i18n.js`.
- Every new key must be added to **both** `fr` and `en` blocks (`fr_keys == en_keys` is enforced by automated tests).
- Auto-detect initial language from the browser (`fr` if primary locale starts with `fr`, otherwise `en`) and persist manual overrides in `localStorage`.

## 2. Design System & Centralized Tokens
- **Single source of truth**: all hex colors, font families (`--font-display`, `--font-body`), radii, and easing curves must live **only** in `static/css/tokens.css`.
- No hardcoded hex colors (`#...`) or non-token `font-family` declarations in any other CSS file.
- Use self-hosted offline fonts only; never load external stylesheets or CDN fonts.

## 3. Modularity & Strict Layer Decoupling
- **`core/`**: pure Python business logic (AI engines, media ingestion, EXIF, storage, lifecycle, updates) — **zero FastAPI / HTTP router imports**.
- **`routes/`**: thin FastAPI routers delegating cleanly to `core/`.
- **`static/js/app/`**: focused UI controllers with single responsibilities.
- **`src-tauri/`**: native Tauri v2 Rust desktop shell, sidecar process management, and desktop updater.
- **`scripts/`**: standalone cross-platform setup, packaging, and server entry scripts.
- Keep new modules concise (`<= 500` lines) and split responsibilities cleanly when a file grows too large.

## 4. Cross-Platform Reliability (Windows, macOS, Linux)
- **Headless safety**: never assume `sys.stdout` or `sys.stderr` is non-`None` (e.g. Windows `pythonw.exe`); always initialize stdio redirection and file logging before starting the ASGI server.
- **Structured crash diagnostics**: log startup failures, unhandled HTTP 500 exceptions, uncaught background thread exceptions, and native crashes (`faulthandler`) with timestamps to `data/server.log` and `data/crash.log`.
- **Shell & batch discipline**: in Windows `.bat` scripts with `enabledelayedexpansion`, always use `!errorlevel!` inside parenthesized blocks; surface user-visible error dialogs in silent launcher modes.
- **Network resilience**: use retries and explicit timeouts for package installs and large binary downloads (with HTTP `Range` resume where supported), and validate `Content-Type` / payload headers before persisting downloaded media.
- **Tauri release profile**: keep `[profile.release]` size- and LTO-optimized (`lto = true`, `codegen-units = 1`, `opt-level = "s"`, `strip = true`, `panic = "abort"`).

## 5. Server Lifecycle & Media Fidelity
- **Tab-aware lifecycle**: never depend solely on short `setInterval` heartbeats (browsers throttle background tabs); combine a persistent keep-alive stream with generous heartbeat TTLs and explicit close beacons. In Tauri desktop mode, tie sidecar lifetime directly to the native window.
- **Original media & metadata first**: always prefer full-resolution originals with intact EXIF over resized/EXIF-stripped CDN variants, with automatic fallback on 404/403. When EXIF timestamps are absent, preserve chronological order using natural numeric sorting per camera/series prefix.

## 6. UI Consistency, Dialogs & WebKit Polish
- **Zero blocking native dialogs**: `window.confirm()`, `window.alert()`, and `window.prompt()` are forbidden; always use the custom accessible dialog (`FA.confirmDialog` / `FA.promptDialog`).
- **Scrollable square grids**: always set `grid-auto-rows: max-content; align-content: start;` on scrollable `aspect-ratio: 1 / 1` CSS grids to prevent row compression/overlap in Safari and WebKit.
- **Toolbar alignment & stability**: wrap inline toolbar controls and dropdown triggers in `display: inline-flex; align-items: center;` with uniform heights, and avoid layout shift on stateful button labels.
- **Motion accessibility**: respect `@media (prefers-reduced-motion: reduce)` across all animations.

## 7. Release Versioning, Privacy & Pre-Commit Verification
- Before pushing a `vX.Y.Z` release tag, keep `version` synchronized across `core/config.py`, `package.json`, `src-tauri/Cargo.toml`, and `src-tauri/tauri.conf.json` (enforced by tests).
- **Privacy guard**: never commit local user data (`data/`), virtualenvs (`.venv/`, `.python/`), build outputs (`src-tauri/target/`, `build/`, `node_modules/`), or hardcoded user home paths.
- Before finishing any change, verify:
  1. `.venv/bin/python -m compileall -q app.py core routes tests scripts`
  2. `find static/js -name '*.js' -print0 | xargs -0 -n1 node --check`
  3. `FOCAL_DATA_DIR="$(mktemp -d)" FOCAL_NO_AUTO_SHUTDOWN=1 FOCAL_OFFLINE_TESTS=1 .venv/bin/pytest -v`
  4. `cd src-tauri && cargo check --locked` (when Rust/Tauri files are touched)

## 8. Cost, Space & Performance by Default (Proactive Engineering)
- **Never wait to be asked to optimize**: design every feature, endpoint, bundle, and CI workflow for minimal disk footprint, minimal latency, and minimal compute cost from the very first implementation.
- **Lean bundles**: include strictly runtime assets in packaged builds; never bundle documentation (`README.md`), README screenshots, tests, dev tooling, or temporary data inside compiled apps.
- **Fast startup & lazy loading**: use `--onedir` (zero per-launch extraction overhead) for frozen desktop backends, lazy-load heavy ML/AI libraries only when inference is actually needed, and keep validation/probe endpoints stateless and decoupled from database writes.
- **Unified single-folder storage**: store all user data, caches, logs, and AI models inside a single OS-standard `DATA_DIR` so backup and uninstallation are trivial across macOS, Windows, and Linux.
- **Parallel, cached CI/CD**: split independent checks (lint/static, unit tests, Rust check) into parallel jobs, cancel superseded runs with `concurrency`, cache package managers (`uv`, `rust-cache`, `npm`), and avoid redundant work on build runners.
