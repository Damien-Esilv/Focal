"""Single source of truth for Focal backend configuration & paths."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

APP_NAME = "Focal"
APP_VERSION = "1.3.0"
GITHUB_REPO = "Damien-Esilv/Focal"
DEFAULT_PORT = 8765
DEFAULT_THRESHOLD = 0.42
DEFAULT_PET_THRESHOLD = 0.50
DEFAULT_MODEL_NAME = "buffalo_l"
DEFAULT_PET_REID_VARIANT = "base"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
STATIC_DIR = PROJECT_ROOT / "static"
DATA_DIR = Path(
    os.environ.get("FOCAL_DATA_DIR") or os.environ.get("FACEFINDER_DATA_DIR") or str(PROJECT_ROOT / "data")
).expanduser().resolve()
STATE_FILE = DATA_DIR / "state.json"
PEOPLE_DIR = DATA_DIR / "people"
CACHE_DIR = DATA_DIR / "cache"
INSIGHTFACE_ROOT = Path(
    os.environ.get("FOCAL_INSIGHTFACE_DIR") or str(Path.home() / ".insightface")
).expanduser().resolve()
BUFFALO_DIR = INSIGHTFACE_ROOT / "models" / DEFAULT_MODEL_NAME
MODELS_DIR = Path(
    os.environ.get("FOCAL_MODELS_DIR") or str(Path.home() / ".cache" / "focal" / "models")
).expanduser().resolve()


def get_default_downloads_dir() -> Path:
    """Resolve the OS Downloads folder reliably on Windows, macOS, and Linux."""
    home = Path.home()
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")
                if val:
                    p = Path(os.path.expandvars(str(val))).expanduser()
                    if p.exists() or p.parent.exists():
                        return p
        except Exception:
            pass
        user_dl = Path(os.environ.get("USERPROFILE", str(home))) / "Downloads"
        return user_dl

    if sys.platform != "darwin":
        xdg_file = home / ".config" / "user-dirs.dirs"
        if xdg_file.exists():
            try:
                content = xdg_file.read_text(encoding="utf-8", errors="ignore")
                m = re.search(r'^XDG_DOWNLOAD_DIR="?([^"\n]+)"?', content, re.M)
                if m:
                    raw = m.group(1).replace("$HOME", str(home))
                    cand = Path(raw).expanduser()
                    if cand.exists():
                        return cand
            except OSError:
                pass

    return home / "Downloads"


DEFAULT_OUTPUT_DIR = str(get_default_downloads_dir() / "Focal")
