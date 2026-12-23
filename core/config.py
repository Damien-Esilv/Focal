"""Single source of truth for Focal backend configuration & paths."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

APP_NAME = "Focal"
APP_VERSION = "1.5.9"
GITHUB_REPO = "Damien-Esilv/Focal"
DEFAULT_PORT = 8765
DEFAULT_THRESHOLD = 0.42
DEFAULT_PET_THRESHOLD = 0.50
DEFAULT_MODEL_NAME = "buffalo_l"

# Faces are searched on a copy of the photo reduced to 640 px, then recognised on the full photo.
# Small faces vanish at 640 px, and close-ups are missed on larger copies: the more detailed
# settings therefore add a second search. From least to most detailed; 0 = no second search.
FACE_SEARCH_SIZES = {"standard": 0, "high": 1280, "max": 1920}
DEFAULT_FACE_SEARCH_DETAIL = "standard"
DEFAULT_PET_REID_VARIANT = "base"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif"}
RAW_EXTS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".raf", ".rw2"}
ALL_MEDIA_EXTS = IMAGE_EXTS | RAW_EXTS

_IS_FROZEN = bool(getattr(sys, "frozen", False))
PROJECT_ROOT = (
    Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    if _IS_FROZEN
    else Path(__file__).resolve().parent.parent
)
ASSETS_DIR = PROJECT_ROOT / "assets"
STATIC_DIR = PROJECT_ROOT / "static"


def _default_data_dir() -> Path:
    if not _IS_FROZEN:
        return PROJECT_ROOT / "data"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")) / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")) / "focal"


DATA_DIR = Path(
    os.environ.get("FOCAL_DATA_DIR") or os.environ.get("FACEFINDER_DATA_DIR") or str(_default_data_dir())
).expanduser().resolve()
STATE_FILE = DATA_DIR / "state.json"
PEOPLE_DIR = DATA_DIR / "people"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = Path(
    os.environ.get("FOCAL_MODELS_DIR") or str(DATA_DIR / "models")
).expanduser().resolve()
RUNTIME_DIR = Path(
    os.environ.get("FOCAL_RUNTIME_DIR") or str(DATA_DIR / "runtime")
).expanduser().resolve()
INSIGHTFACE_ROOT = Path(
    os.environ.get("FOCAL_INSIGHTFACE_DIR") or str(MODELS_DIR / "insightface")
).expanduser().resolve()
BUFFALO_DIR = INSIGHTFACE_ROOT / "models" / DEFAULT_MODEL_NAME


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
