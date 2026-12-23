"""Shared request payloads, safe path validation, thumbnail LRU cache, and photo resolvers."""
from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel

import core.storage as storage
from core.config import DEFAULT_OUTPUT_DIR
from core.media_loader import open_pil_image
from core.scraper import build_local_photo_map


class LocationPayload(BaseModel):
    label: str = ""
    lat: float | None = None
    lon: float | None = None
    apply_if_missing: bool = True
    gps_mode: str = "hybrid"


class DateConfigPayload(BaseModel):
    enabled: bool = False
    start_date: str = ""
    start_time: str = "20:00"
    end_date: str = ""
    end_time: str = "05:00"
    mode: str = "fix_missing_or_suspect"
    camera_offsets: dict[str, int] | None = None


class EventPayload(BaseModel):
    name: str = "Nouvel événement"
    source_type: str = "url"
    source: str = ""
    output_dir: str = DEFAULT_OUTPUT_DIR
    location: LocationPayload | None = None
    date_config: DateConfigPayload | None = None
    threshold: float = 0.42
    pet_threshold: float = 0.45
    selected_quality: str = "best"
    quality_choices: list[dict[str, Any]] | None = None
    subgalleries: list[dict[str, Any]] | None = None
    selected_subgalleries: list[str] | None = None
    filter_blurry: bool = False
    filter_duplicates: bool = False
    cluster_mode: str = "cooccurring"
    probe_warning: str = ""
    access_code: str = ""
    selected_person_ids: list[str] | None = None


class EventUpdatePayload(BaseModel):
    name: str | None = None
    source_type: str | None = None
    source: str | None = None
    output_dir: str | None = None
    location: LocationPayload | None = None
    date_config: DateConfigPayload | None = None
    threshold: float | None = None
    pet_threshold: float | None = None
    selected_quality: str | None = None
    quality_choices: list[dict[str, Any]] | None = None
    subgalleries: list[dict[str, Any]] | None = None
    selected_subgalleries: list[str] | None = None
    filter_blurry: bool | None = None
    filter_duplicates: bool | None = None
    cluster_mode: str | None = None
    probe_warning: str | None = None
    access_code: str | None = None
    selected_person_ids: list[str] | None = None
    keep_cache: bool | None = None


class ProbePayload(BaseModel):
    url: str | None = None
    access_code: str | None = None


class ProbeSourcePayload(BaseModel):
    source_type: str = "url"
    source: str = ""
    access_code: str | None = None


class RematchPayload(BaseModel):
    force_reindex: bool = False


class SeenPayload(BaseModel):
    person_id: str = "all"


class AddToDbPayload(BaseModel):
    person_id: str = "all"
    filenames: list[str] | None = None


class ApplyTagsPayload(BaseModel):
    person_id: str = "all"
    filenames: list[str] | None = None
    include_person: bool = True
    include_event: bool = True
    include_location: bool = True
    include_date: bool = False
    include_category: bool = False
    custom_tags: list[str] | None = None


class PersonPayload(BaseModel):
    name: str
    kind: str = "person"
    owner_person_ids: list[str] | None = None
    use_collar_cue: bool = True
    groups: list[str] | None = None
    event_id: str | None = None


class PersonUpdatePayload(BaseModel):
    name: str | None = None
    kind: str | None = None
    owner_person_ids: list[str] | None = None
    use_collar_cue: bool | None = None
    favorite: bool | None = None
    groups: list[str] | None = None


class PeopleGroupPayload(BaseModel):
    name: str
    new_name: str = ""


class ModelDownloadPayload(BaseModel):
    model_ids: list[str]


class EnsureSelectionModelsPayload(BaseModel):
    person_ids: list[str] = []


class FaceSelectPayload(BaseModel):
    face_idx: int | None = None


class FolderActionPayload(BaseModel):
    path: str
    fallback_path: str | None = None
    resolve_only: bool = False


class AppSettingsPayload(BaseModel):
    auto_clear_cache_on_exit: bool | None = None
    pet_reid_variant: str | None = None
    face_search_detail: str | None = None
    runtime_scan_completed: bool | None = None
    runtime_prompt_dismissed: bool | None = None


class RuntimeDownloadPayload(BaseModel):
    pack_id: str


class RuntimeScanPayload(BaseModel):
    mark_completed: bool = True


class RuntimePromptStatePayload(BaseModel):
    dismissed: bool | None = None
    scan_completed: bool | None = None


def safe_child_path(base_dir: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise HTTPException(status_code=400, detail="Nom de fichier invalide.")
    resolved = (base_dir / filename).resolve()
    if resolved.parent != base_dir.resolve():
        raise HTTPException(status_code=400, detail="Chemin interdit.")
    return resolved


_THUMB_CACHE_MAX = 512
_thumb_cache_lock = threading.Lock()
_thumb_cache: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()


def _thumb_cache_key(src_path: Path, *extra: Any) -> tuple[Any, ...] | None:
    try:
        st = src_path.stat()
        return (str(src_path), st.st_mtime_ns, st.st_size, *extra)
    except OSError:
        return None


def _thumb_cache_get(key: tuple[Any, ...] | None) -> bytes | None:
    if key is None:
        return None
    with _thumb_cache_lock:
        val = _thumb_cache.get(key)
        if val is not None:
            _thumb_cache.move_to_end(key)
        return val


def _thumb_cache_put(key: tuple[Any, ...] | None, val: bytes) -> None:
    if key is None:
        return
    with _thumb_cache_lock:
        _thumb_cache[key] = val
        _thumb_cache.move_to_end(key)
        while len(_thumb_cache) > _THUMB_CACHE_MAX:
            _thumb_cache.popitem(last=False)


def _open_pil_preview(src_path: Path, draft_size: tuple[int, int] | None = None) -> Image.Image:
    """Fast JPEG preview opener using libjpeg DCT draft scaling while preserving EXIF orientation."""
    if src_path.suffix.lower() in (".jpg", ".jpeg"):
        try:
            im = Image.open(src_path)
            if draft_size is not None:
                im.draft("RGB", draft_size)
            transposed = ImageOps.exif_transpose(im)
            if transposed is not im:
                im.close()
            return transposed
        except Exception:
            pass
    return open_pil_image(src_path, transpose=True)


def _render_jpeg_thumb_cv2_fast(src_path: Path, max_side: int, quality: int) -> bytes | None:
    """SIMD-accelerated libjpeg-turbo thumbnailer via OpenCV for standard non-rotated JPEGs."""
    if src_path.suffix.lower() not in (".jpg", ".jpeg"):
        return None
    try:
        with Image.open(src_path) as probe:
            w0, h0 = probe.size
            exif = probe.getexif()
            orient = exif.get(274, 1) if exif else 1
        if orient != 1 or w0 <= 0 or h0 <= 0:
            return None
        max_dim = max(w0, h0)
        if max_dim >= max_side * 4:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif max_dim >= max_side * 2:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        else:
            flag = cv2.IMREAD_COLOR
        buf_in = np.frombuffer(src_path.read_bytes(), dtype=np.uint8)
        bgr = cv2.imdecode(buf_in, flag)
        if bgr is None or bgr.size == 0:
            return None
        h, w = bgr.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return enc.tobytes() if ok else None
    except Exception:
        return None


def render_jpeg_thumbnail(src_path: Path, max_side: int = 900, quality: int = 86) -> bytes:
    key = _thumb_cache_key(src_path, "thumb", max_side, quality)
    cached = _thumb_cache_get(key)
    if cached is not None:
        return cached
    fast_data = _render_jpeg_thumb_cv2_fast(src_path, max_side, quality)
    if fast_data is not None:
        _thumb_cache_put(key, fast_data)
        return fast_data
    img = _open_pil_preview(src_path, draft_size=(max_side, max_side))
    try:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        resample = Image.Resampling.BILINEAR if max_side >= 1400 else Image.Resampling.LANCZOS
        rgb.thumbnail((max_side, max_side), resample)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
    finally:
        img.close()
    _thumb_cache_put(key, data)
    return data


def render_full_jpeg(src_path: Path, quality: int = 95) -> bytes:
    """Convert non-browser-native images (HEIC/RAW) to full original resolution JPEG with zero downscaling."""
    key = _thumb_cache_key(src_path, "full_orig", quality)
    cached = _thumb_cache_get(key)
    if cached is not None:
        return cached
    img = open_pil_image(src_path, transpose=True)
    try:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
    finally:
        img.close()
    _thumb_cache_put(key, data)
    return data


def _render_face_crop_cv2_fast(src_path: Path, bbox_norm: list[float], size: int) -> bytes | None:
    """SIMD-accelerated libjpeg-turbo face crop via OpenCV for standard non-rotated JPEGs."""
    if src_path.suffix.lower() not in (".jpg", ".jpeg"):
        return None
    try:
        with Image.open(src_path) as probe:
            w0, h0 = probe.size
            exif = probe.getexif()
            orient = exif.get(274, 1) if exif else 1
        if orient != 1 or w0 <= 0 or h0 <= 0:
            return None
        est_side = max(abs(bbox_norm[2] - bbox_norm[0]) * w0, abs(bbox_norm[3] - bbox_norm[1]) * h0) * 1.45
        if est_side >= size * 4.2:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif est_side >= size * 1.8:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        else:
            flag = cv2.IMREAD_COLOR
        buf_in = np.frombuffer(src_path.read_bytes(), dtype=np.uint8)
        bgr = cv2.imdecode(buf_in, flag)
        if bgr is None or bgr.size == 0:
            return None
        h, w = bgr.shape[:2]
        x1 = bbox_norm[0] * w
        y1 = bbox_norm[1] * h
        x2 = bbox_norm[2] * w
        y2 = bbox_norm[3] * h
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        half = max(bw, bh) * 1.45 * 0.5
        left = int(round(max(0.0, cx - half)))
        top = int(round(max(0.0, cy - half)))
        right = int(round(min(float(w), cx + half)))
        bottom = int(round(min(float(h), cy + half)))
        crop = bgr[top:bottom, left:right] if (right > left and bottom > top) else bgr
        ch, cw = crop.shape[:2]
        if ch <= 0 or cw <= 0:
            return None
        # Center-square crop if near image border so aspect ratio stays 1:1 without distortion
        if cw != ch:
            sq = min(cw, ch)
            sx = (cw - sq) // 2
            sy = (ch - sq) // 2
            crop = crop[sy : sy + sq, sx : sx + sq]
        interp = cv2.INTER_AREA if min(crop.shape[:2]) >= size else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (size, size), interpolation=interp)
        ok, enc = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        return enc.tobytes() if ok else None
    except Exception:
        return None


def render_face_crop(src_path: Path, bbox_norm: list[float], size: int = 160) -> bytes:
    """Crop a tight centered square around bbox_norm with 25% breathing room."""
    key = _thumb_cache_key(src_path, "crop", tuple(round(float(v), 4) for v in bbox_norm), size)
    cached = _thumb_cache_get(key)
    if cached is not None:
        return cached
    fast_data = _render_face_crop_cv2_fast(src_path, bbox_norm, size)
    if fast_data is not None:
        _thumb_cache_put(key, fast_data)
        return fast_data
    draft_target: tuple[int, int] | None = None
    if src_path.suffix.lower() in (".jpg", ".jpeg"):
        try:
            with Image.open(src_path) as probe:
                w0, h0 = probe.size
            max_dim = max(w0, h0)
            est_side = max(abs(bbox_norm[2] - bbox_norm[0]), abs(bbox_norm[3] - bbox_norm[1])) * max_dim * 1.45
            if est_side > size * 2.5:
                scale = max(0.125, (size * 2.0) / est_side)
                draft_target = (max(size * 2, int(w0 * scale)), max(size * 2, int(h0 * scale)))
        except Exception:
            draft_target = None
    img = _open_pil_preview(src_path, draft_size=draft_target)
    try:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        w, h = rgb.size
        x1 = bbox_norm[0] * w
        y1 = bbox_norm[1] * h
        x2 = bbox_norm[2] * w
        y2 = bbox_norm[3] * h
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        side = max(bw, bh) * 1.45
        half = side / 2.0
        left = int(round(max(0.0, cx - half)))
        top = int(round(max(0.0, cy - half)))
        right = int(round(min(float(w), cx + half)))
        bottom = int(round(min(float(h), cy + half)))
        if right <= left or bottom <= top:
            crop = rgb
        else:
            crop = rgb.crop((left, top, right, bottom))
        crop = ImageOps.fit(crop, (size, size), method=Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=86)
        data = buf.getvalue()
    finally:
        img.close()
    _thumb_cache_put(key, data)
    return data


def render_cluster_avatar_cached(event_id: str, src_path: Path, bbox_norm: list[float], size: int = 160) -> bytes:
    """Return a tiny ~4KB circular avatar JPEG, cached in both RAM LRU and cache/<event_id>/cluster_thumbs/."""
    rounded = tuple(round(float(v), 4) for v in bbox_norm)
    mem_key = _thumb_cache_key(src_path, "crop", rounded, size)
    cached = _thumb_cache_get(mem_key)
    if cached is not None:
        return cached
    disk_path: Path | None = None
    try:
        st = src_path.stat()
        sig = f"{src_path.name}|{st.st_mtime_ns}|{st.st_size}|{rounded}|{size}"
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:20]
        thumbs_dir = storage.CACHE_DIR / str(event_id) / "cluster_thumbs"
        disk_path = thumbs_dir / f"{digest}.jpg"
        if disk_path.exists() and disk_path.is_file():
            raw = disk_path.read_bytes()
            if raw:
                _thumb_cache_put(mem_key, raw)
                return raw
    except OSError:
        disk_path = None

    data = render_face_crop(src_path, bbox_norm, size=size)
    if disk_path is not None and data:
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = disk_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, disk_path)
        except OSError:
            pass
    return data


_PHOTO_MAP_SECONDS = 60.0
_photo_map_lock = threading.Lock()
_photo_map_cache: tuple[str, float, dict[str, Path], dict[str, Path]] | None = None


def _find_local_photo(folder: Path, filename: str) -> Path | None:
    """
    Photo of a local folder by display name, or by file name for results saved by older versions.
    The folder is listed once for a whole page of previews (0.4 s each for 5000 photos otherwise).
    """
    global _photo_map_cache
    with _photo_map_lock:
        for fresh in (False, True):
            cached = _photo_map_cache
            if fresh or cached is None or cached[0] != str(folder) or time.monotonic() - cached[1] > _PHOTO_MAP_SECONDS:
                by_name = build_local_photo_map(str(folder))
                by_file: dict[str, Path] = {}
                for path in by_name.values():
                    by_file.setdefault(path.name, path)
                cached = _photo_map_cache = (str(folder), time.monotonic(), by_name, by_file)
                fresh = True
            found = cached[2].get(filename) or cached[3].get(filename)
            if found is not None and found.is_file():
                return found
            if fresh or time.monotonic() - cached[1] < 2.0:
                return None
    return None


def resolve_event_photo_path(
    ev: dict[str, Any],
    filename: str,
    *,
    out_dir: Path | None = None,
    include_all_output_dirs: bool = False,
    prefer_source_folder: bool = False,
) -> Path | None:
    """Resolve an event photo path across output folders, cache, and recursive local subfolders."""
    photos_cache_dir = storage.CACHE_DIR / str(ev.get("id") or "") / "photos"
    src_folder = (
        Path(ev["source"]).expanduser().resolve()
        if ev.get("source_type") == "folder" and ev.get("source")
        else None
    )

    candidate_dirs: list[Path] = []
    if prefer_source_folder and src_folder:
        candidate_dirs.append(src_folder)
    if out_dir:
        candidate_dirs.append(out_dir)
    if photos_cache_dir:
        candidate_dirs.append(photos_cache_dir)
    if not prefer_source_folder and src_folder:
        candidate_dirs.append(src_folder)

    for base in candidate_dirs:
        if not base or not base.exists():
            continue
        try:
            cand = safe_child_path(base, filename)
            if cand.exists() and cand.is_file():
                return cand
        except HTTPException:
            pass

    if src_folder and src_folder.exists() and src_folder.is_dir():
        try:
            found = _find_local_photo(src_folder, filename)
            if found:
                return found
        except OSError:
            pass

    if include_all_output_dirs and ev.get("id"):
        results = storage.load_event_results(str(ev["id"]))
        if results:
            for p_entry in (results.get("people") or {}).values():
                folder_str = p_entry.get("folder_path")
                if not folder_str:
                    continue
                try:
                    cand = safe_child_path(Path(folder_str).expanduser(), filename)
                    if cand.exists() and cand.is_file():
                        return cand
                except HTTPException:
                    pass
    return None
