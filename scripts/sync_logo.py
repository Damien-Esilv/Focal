#!/usr/bin/env python3
"""
Single Source of Truth Logo Sync
--------------------------------
Replace `assets/logo.png` with any square PNG (recommended >= 512x512) and run:
    .venv/bin/python scripts/sync_logo.py

This automatically updates:
  - assets/icon.ico                              (Windows multi-size icon)
  - Focal.app/Contents/Resources/AppIcon.icns (macOS bundle icon, if iconutil is available)
The web UI favicon, header logo, and README all point directly to assets/logo.png.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MASTER_LOGO = PROJECT_ROOT / "assets" / "logo.png"
WINDOWS_ICO = PROJECT_ROOT / "assets" / "icon.ico"
MACOS_APP = PROJECT_ROOT / "Focal.app"
MACOS_ICNS = MACOS_APP / "Contents" / "Resources" / "AppIcon.icns"


def sync_logo() -> None:
    if not MASTER_LOGO.exists():
        raise FileNotFoundError(f"Master logo not found: {MASTER_LOGO}")

    with Image.open(MASTER_LOGO) as im:
        master = im.convert("RGBA")

    # 1. Windows multi-size .ico
    WINDOWS_ICO.parent.mkdir(parents=True, exist_ok=True)
    master.resize((256, 256), Image.Resampling.LANCZOS).save(
        WINDOWS_ICO,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"[OK] Updated Windows icon: {WINDOWS_ICO}")

    # 2. macOS .icns (when iconutil is available on macOS)
    if shutil.which("iconutil"):
        MACOS_ICNS.parent.mkdir(parents=True, exist_ok=True)
        # Apply standard macOS HIG ~8.5% transparent safe margin around the squircle
        mac_canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        inner = 850
        offset = (1024 - inner) // 2
        mac_canvas.paste(master.resize((inner, inner), Image.Resampling.LANCZOS), (offset, offset))
        with tempfile.TemporaryDirectory() as td:
            iconset = Path(td) / "AppIcon.iconset"
            iconset.mkdir()
            for base in (16, 32, 128, 256, 512):
                mac_canvas.resize((base, base), Image.Resampling.LANCZOS).save(iconset / f"icon_{base}x{base}.png")
                mac_canvas.resize((base * 2, base * 2), Image.Resampling.LANCZOS).save(iconset / f"icon_{base}x{base}@2x.png")
            subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(MACOS_ICNS)], check=True)
        if MACOS_APP.exists():
            MACOS_APP.touch()
        print(f"[OK] Updated macOS app icon: {MACOS_ICNS}")
    else:
        print("[SKIP] iconutil not available on this platform; skipped .icns generation.")


if __name__ == "__main__":
    try:
        sync_logo()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
