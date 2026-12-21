"""Unified local media loader supporting JPG/PNG/WEBP, HEIC/HEIF/AVIF, RAW previews, and safe ZIP extraction."""
from __future__ import annotations

import io
import re
import threading
import zipfile
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.config import ALL_MEDIA_EXTS, IMAGE_EXTS, RAW_EXTS

STANDARD_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
HEIF_IMAGE_EXTS = {".heic", ".heif", ".avif"}
RAW_IMAGE_EXTS = set(RAW_EXTS)
SUPPORTED_IMAGE_EXTS = set(ALL_MEDIA_EXTS)

_heif_lock = threading.Lock()
_heif_checked = False
_heif_available = False


class MediaDecodeError(Exception):
    """Structured image decoding error with a machine-readable code for i18n UI messaging."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(detail or code)


def ensure_heif_registered() -> bool:
    """Register pillow-heif opener once (lazy). Returns False if pillow-heif is not installed."""
    global _heif_checked, _heif_available
    if _heif_checked:
        return _heif_available
    with _heif_lock:
        if _heif_checked:
            return _heif_available
        try:
            import pillow_heif  # type: ignore[import-not-found]

            pillow_heif.register_heif_opener()
            _heif_available = True
        except Exception:
            _heif_available = False
        _heif_checked = True
        return _heif_available


def is_raw_file(path: Path) -> bool:
    return path.suffix.lower() in RAW_IMAGE_EXTS


def is_heif_file(path: Path) -> bool:
    return path.suffix.lower() in HEIF_IMAGE_EXTS


def extract_raw_preview_bytes(path: Path) -> bytes | None:
    """
    Extract the largest embedded JPEG preview from a camera RAW file (CR2/CR3/NEF/ARW/DNG/ORF/RAF/RW2).
    Pure-Python SOI/EOI scanner — zero heavy native RAW libraries required.
    """
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 64:
        return None

    best_chunk: bytes | None = None
    best_size = 0
    pos = 0
    n = len(data)
    while pos < n:
        soi = data.find(b"\xff\xd8\xff", pos)
        if soi == -1:
            break
        # Search for matching EOI marker after SOI
        eoi = data.find(b"\xff\xd9", soi + 3)
        if eoi == -1:
            break
        chunk = data[soi : eoi + 2]
        chunk_len = len(chunk)
        # Skip tiny 160x120 EXIF thumbnails when a larger preview exists; verify JPEG validity
        if chunk_len > best_size and chunk_len >= 4096:
            try:
                with Image.open(io.BytesIO(chunk)) as probe:
                    w, h = probe.size
                    if w >= 64 and h >= 64:
                        best_chunk = chunk
                        best_size = chunk_len
            except Exception:
                pass
        pos = eoi + 2

    if best_chunk is not None:
        return best_chunk

    # Fallback: accept smaller valid JPEG previews if no >=4KB preview was found (e.g. synthetic/small RAW)
    pos = 0
    while pos < n:
        soi = data.find(b"\xff\xd8\xff", pos)
        if soi == -1:
            break
        eoi = data.find(b"\xff\xd9", soi + 3)
        if eoi == -1:
            break
        chunk = data[soi : eoi + 2]
        if len(chunk) > best_size:
            try:
                with Image.open(io.BytesIO(chunk)) as probe:
                    probe.verify()
                best_chunk = chunk
                best_size = len(chunk)
            except Exception:
                pass
        pos = eoi + 2

    return best_chunk


def open_pil_image(path: Path, *, transpose: bool = True) -> Image.Image:
    """
    Open any supported image (JPG/PNG/WEBP, HEIC/HEIF/AVIF, or camera RAW preview) as a Pillow Image.
    Raises MediaDecodeError with an explicit error code on failure.
    """
    ext = path.suffix.lower()

    if ext in RAW_IMAGE_EXTS:
        preview = extract_raw_preview_bytes(path)
        if preview is None:
            raise MediaDecodeError(
                "raw_preview_unavailable",
                f"No embedded JPEG preview found in RAW file: {path.name}",
            )
        try:
            img = Image.open(io.BytesIO(preview))
            img.load()
            return ImageOps.exif_transpose(img) if transpose else img
        except Exception as exc:
            raise MediaDecodeError("raw_preview_unavailable", f"RAW preview decode failed ({path.name}): {exc}") from exc

    if ext in HEIF_IMAGE_EXTS:
        if not ensure_heif_registered():
            raise MediaDecodeError(
                "heif_unavailable",
                f"HEIC/AVIF decoder (pillow-heif) is not available to read {path.name}",
            )
        try:
            img = Image.open(path)
            img.load()
            return ImageOps.exif_transpose(img) if transpose else img
        except Exception as exc:
            raise MediaDecodeError("heif_decode_failed", f"Failed to decode HEIC/AVIF ({path.name}): {exc}") from exc

    try:
        img = Image.open(path)
        img.load()
        return ImageOps.exif_transpose(img) if transpose else img
    except Exception as exc:
        raise MediaDecodeError("decode_failed", f"Failed to decode image ({path.name}): {exc}") from exc


def load_image_bgr_strict(path: Path) -> np.ndarray:
    """
    Load image at full original resolution with EXIF orientation correction -> BGR numpy array.
    Raises MediaDecodeError on failure.
    """
    ext = path.suffix.lower()
    if ext in STANDARD_IMAGE_EXTS:
        try:
            raw = np.fromfile(str(path), dtype=np.uint8)
            if raw.size > 0:
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if bgr is not None and bgr.size > 0:
                    return bgr
        except Exception:
            pass

    img = open_pil_image(path, transpose=True)
    try:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
            raise MediaDecodeError("decode_failed", f"Empty decoded image: {path.name}")
        return arr[:, :, :3][:, :, ::-1].copy()
    finally:
        img.close()


def load_image_bgr(path: Path) -> np.ndarray | None:
    """Safe wrapper around load_image_bgr_strict returning None on decode errors."""
    try:
        return load_image_bgr_strict(path)
    except Exception:
        return None


def _is_valid_zip_member(member_name: str) -> bool:
    if not member_name or member_name.endswith("/"):
        return False
    parts = [p for p in re.split(r"[\\/]+", member_name) if p]
    if not parts:
        return False
    if any(p == "__MACOSX" or p.startswith(".") or p in (".", "..") for p in parts):
        return False
    ext = Path(parts[-1]).suffix.lower()
    return ext in SUPPORTED_IMAGE_EXTS


def inspect_zip_images(zip_path: Path) -> tuple[int, list[str]]:
    """Inspect a .zip archive and return (photo_count, sample_names) without extracting."""
    if not zip_path.exists() or not zip_path.is_file() or not zipfile.is_zipfile(zip_path):
        return 0, []
    names: list[str] = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if _is_valid_zip_member(info.filename):
                    names.append(Path(info.filename).name)
    except Exception:
        return 0, []
    return len(names), names


def extract_zip_source(
    zip_path: Path,
    dest_dir: Path,
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[Path]:
    """
    Safely extract supported images from a .zip archive into dest_dir (zip-slip safe).
    Deduplicates colliding basenames cleanly and returns extracted file paths in natural order.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [info for info in zf.infolist() if _is_valid_zip_member(info.filename)]
        total = len(members)
        used_names: set[str] = set()

        for idx, info in enumerate(members, start=1):
            if cancel_event and cancel_event.is_set():
                break
            raw_base = Path(info.filename).name
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_base).stem).strip("._") or f"photo_{idx:04d}"
            ext = Path(raw_base).suffix.lower()
            candidate_name = f"{stem}{ext}"
            counter = 2
            while candidate_name.lower() in used_names:
                candidate_name = f"{stem}_{counter}{ext}"
                counter += 1
            used_names.add(candidate_name.lower())

            target = (resolved_dest / candidate_name).resolve()
            if resolved_dest not in target.parents:
                continue  # Zip-slip guard

            with zf.open(info, "r") as src_f, target.open("wb") as out_f:
                while True:
                    chunk = src_f.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)

            extracted.append(target)
            if on_progress:
                on_progress(idx, total, candidate_name)

    return extracted


__all__ = [
    "HEIF_IMAGE_EXTS",
    "IMAGE_EXTS",
    "MediaDecodeError",
    "RAW_IMAGE_EXTS",
    "STANDARD_IMAGE_EXTS",
    "SUPPORTED_IMAGE_EXTS",
    "ensure_heif_registered",
    "extract_raw_preview_bytes",
    "extract_zip_source",
    "inspect_zip_images",
    "is_heif_file",
    "is_raw_file",
    "load_image_bgr",
    "load_image_bgr_strict",
    "open_pil_image",
]
