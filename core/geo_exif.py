from __future__ import annotations

import os
import re
import shutil
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import piexif
import requests

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_USER_AGENT = "FocalLocal/1.0 (local-desktop-app)"
EXIF_DT_FORMAT = "%Y:%m:%d %H:%M:%S"


def geocode_place(query: str, limit: int = 5) -> list[dict[str, Any]]:
    q = (query or "").strip()
    if len(q) < 2:
        return []
    resp = requests.get(
        NOMINATIM_URL,
        params={
            "q": q,
            "format": "jsonv2",
            "limit": limit,
            "addressdetails": 1,
        },
        headers={"User-Agent": NOMINATIM_USER_AGENT, "Accept-Language": "fr,en"},
        timeout=10,
    )
    resp.raise_for_status()
    items = resp.json()
    results = []
    for item in items:
        try:
            lat = round(float(item["lat"]), 6)
            lon = round(float(item["lon"]), 6)
        except (KeyError, ValueError, TypeError):
            continue
        display_name = item.get("display_name", q)
        short_name = item.get("name") or display_name.split(",")[0].strip()
        results.append(
            {
                "label": display_name,
                "short_name": short_name,
                "lat": lat,
                "lon": lon,
            }
        )
    return results


def decimal_to_dms_rational(value: float) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    abs_val = abs(float(value))
    degrees = int(abs_val)
    minutes_full = (abs_val - degrees) * 60.0
    minutes = int(minutes_full)
    seconds = (minutes_full - minutes) * 60.0
    sec_num = int(round(seconds * 10000))
    if sec_num >= 60 * 10000:
        sec_num = 0
        minutes += 1
    if minutes >= 60:
        minutes = 0
        degrees += 1
    return ((degrees, 1), (minutes, 1), (sec_num, 10000))


def dms_rational_to_decimal(
    dms: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    ref: bytes | str,
) -> float:
    deg = dms[0][0] / dms[0][1]
    minute = dms[1][0] / dms[1][1]
    sec = dms[2][0] / dms[2][1]
    val = deg + minute / 60.0 + sec / 3600.0
    ref_str = ref.decode("ascii", errors="ignore") if isinstance(ref, bytes) else str(ref)
    if ref_str.upper() in ("S", "W"):
        val = -val
    return val


def _exif_has_gps(exif_dict: dict[str, Any]) -> bool:
    gps = exif_dict.get("GPS") or {}
    lat = gps.get(piexif.GPSIFD.GPSLatitude)
    lon = gps.get(piexif.GPSIFD.GPSLongitude)
    return bool(lat and lon)


def _extract_datetime_from_exif(exif_dict: dict[str, Any]) -> datetime | None:
    candidates = [
        (exif_dict.get("Exif") or {}).get(piexif.ExifIFD.DateTimeOriginal),
        (exif_dict.get("Exif") or {}).get(piexif.ExifIFD.DateTimeDigitized),
        (exif_dict.get("0th") or {}).get(piexif.ImageIFD.DateTime),
    ]
    for raw in candidates:
        if not raw:
            continue
        text = raw.decode("ascii", errors="ignore").strip() if isinstance(raw, bytes) else str(raw).strip()
        if not text or text.startswith("0000"):
            continue
        try:
            return datetime.strptime(text[:19], EXIF_DT_FORMAT)
        except ValueError:
            continue
    return None


def extract_camera_model(exif_dict: dict[str, Any]) -> str:
    """Return a clean human-readable camera model string from EXIF 0th IFD (e.g. 'Canon EOS R6')."""
    ifd0 = exif_dict.get("0th") or {}
    raw_make = ifd0.get(piexif.ImageIFD.Make)
    raw_model = ifd0.get(piexif.ImageIFD.Model)
    make = (raw_make.decode("utf-8", errors="ignore") if isinstance(raw_make, bytes) else str(raw_make or "")).strip("\x00 \t\r\n")
    model = (raw_model.decode("utf-8", errors="ignore") if isinstance(raw_model, bytes) else str(raw_model or "")).strip("\x00 \t\r\n")
    if not model and not make:
        return ""
    if model and make and not model.lower().startswith(make.lower()):
        return f"{make} {model}".strip()
    return model or make


def scan_camera_models(photo_paths: list[Path]) -> list[dict[str, Any]]:
    """
    Fast header-only EXIF scan across event photos returning detected camera models,
    photo counts, and earliest/latest observed EXIF clock times.
    """
    stats: dict[str, dict[str, Any]] = {}
    for p in photo_paths:
        if p.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        try:
            exif_dict = piexif.load(str(p))
        except Exception:
            continue
        cam = extract_camera_model(exif_dict)
        if not cam:
            continue
        dt = _extract_datetime_from_exif(exif_dict)
        rec = stats.setdefault(cam, {"model": cam, "count": 0, "first_dt": None, "last_dt": None})
        rec["count"] += 1
        if dt is not None:
            if rec["first_dt"] is None or dt < rec["first_dt"]:
                rec["first_dt"] = dt
            if rec["last_dt"] is None or dt > rec["last_dt"]:
                rec["last_dt"] = dt

    out: list[dict[str, Any]] = []
    for rec in sorted(stats.values(), key=lambda r: (-r["count"], r["model"].lower())):
        out.append(
            {
                "model": rec["model"],
                "count": rec["count"],
                "first_time": rec["first_dt"].strftime("%Y-%m-%d %H:%M") if rec["first_dt"] else None,
                "last_time": rec["last_dt"].strftime("%Y-%m-%d %H:%M") if rec["last_dt"] else None,
            }
        )
    return out


def has_gps_exif(filepath: Path) -> bool:
    if filepath.suffix.lower() not in (".jpg", ".jpeg"):
        return False
    try:
        exif_dict = piexif.load(str(filepath))
    except Exception:
        return False
    return _exif_has_gps(exif_dict)


def read_exif_datetime(filepath: Path) -> datetime | None:
    """Read DateTimeOriginal (or DateTimeDigitized / 0th DateTime) from JPEG EXIF."""
    if filepath.suffix.lower() not in (".jpg", ".jpeg"):
        return None
    try:
        exif_dict = piexif.load(str(filepath))
    except Exception:
        return None
    return _extract_datetime_from_exif(exif_dict)


def _parse_time_str(val: str | None, default_h: int = 20, default_m: int = 0) -> time:
    s = (val or "").strip()
    if s:
        parts = s.split(":")
        try:
            h = int(parts[0])
            m = int(parts[1]) if len(parts) > 1 else 0
            sec = int(parts[2]) if len(parts) > 2 else 0
            return time(hour=max(0, min(23, h)), minute=max(0, min(59, m)), second=max(0, min(59, sec)))
        except ValueError:
            pass
    return time(hour=default_h, minute=default_m, second=0)


def map_time_to_event_window(orig_time: time, start_dt: datetime, end_dt: datetime) -> datetime:
    """
    Preserve orig_time (HH:MM:SS) and pick the right calendar date within [start_dt, end_dt].
    Example: for an overnight party 2026-11-17 20:00 -> 2026-11-18 05:00:
      - 22:35:10 maps to 2026-11-17 22:35:10
      - 02:15:44 maps to 2026-11-18 02:15:44
    """
    day = start_dt.date()
    end_day = end_dt.date()
    candidates: list[datetime] = []
    while day <= end_day:
        cand = datetime.combine(day, orig_time)
        if start_dt <= cand <= end_dt:
            return cand
        candidates.append(cand)
        day += timedelta(days=1)

    # Also check adjacent days in case a photo was taken slightly before start or after end
    candidates.append(datetime.combine(start_dt.date() - timedelta(days=1), orig_time))
    candidates.append(datetime.combine(end_dt.date() + timedelta(days=1), orig_time))

    def dist_to_window(dt: datetime) -> float:
        if dt < start_dt:
            return (start_dt - dt).total_seconds()
        if dt > end_dt:
            return (dt - end_dt).total_seconds()
        return 0.0

    return min(candidates, key=dist_to_window)


_SERIES_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*?)[-_]?\d+")
_NATURAL_TOKEN_RE = re.compile(r"(\d+)")


def _natural_sort_key(name: str) -> list[tuple[int, Any]]:
    parts = _NATURAL_TOKEN_RE.split(name.lower())
    return [(0, int(p)) if p.isdigit() else (1, p) for p in parts]


def build_chronological_positions(filenames: list[str]) -> dict[str, tuple[int, int]]:
    """
    Compute (series_index, series_total) per photo for EXIF interpolation when EXIF is missing.

    - Groups photos by camera/photographer filename prefix (e.g. `PTR_`, `ShootBureauDVJ-`, `yellow-`)
      when a series has >= 2 photos, because multiple photographers shoot the same event concurrently.
    - Uses natural numeric ordering within each series (`yellow-16` before `yellow-148`) instead of
      lexicographic string ordering.
    """
    if not filenames:
        return {}

    groups: dict[str, list[str]] = {}
    for fn in filenames:
        stem = Path(fn).stem
        m = _SERIES_PREFIX_RE.match(stem)
        prefix = m.group(1).lower() if m else "__default__"
        groups.setdefault(prefix, []).append(fn)

    # Merge singleton prefixes into __default__ so isolated filenames don't all clamp to start_dt
    merged: dict[str, list[str]] = {}
    for prefix, items in groups.items():
        target_key = prefix if (prefix != "__default__" and len(items) >= 2) else "__default__"
        merged.setdefault(target_key, []).extend(items)

    positions: dict[str, tuple[int, int]] = {}
    for items in merged.values():
        ordered = sorted(items, key=_natural_sort_key)
        total = max(len(ordered), 1)
        for idx, fn in enumerate(ordered):
            positions[fn] = (idx, total)
    return positions


def resolve_photo_datetime(
    orig_dt: datetime | None,
    date_config: dict[str, Any] | None,
    photo_index: int = 0,
    total_photos: int = 1,
    today: date | None = None,
) -> tuple[datetime | None, str]:
    """
    Determine the target EXIF datetime for an exported photo.
    Returns (target_dt, status) where status is one of:
      - 'skipped'
      - 'kept_existing'
      - 'date_fixed_time_kept'
      - 'date_interpolated'
    """
    if not date_config or not date_config.get("enabled"):
        return (None, "skipped")
    start_date_str = (date_config.get("start_date") or "").strip()
    if not start_date_str:
        return (None, "skipped")

    try:
        start_d = date.fromisoformat(start_date_str)
    except ValueError:
        return (None, "skipped")

    start_t = _parse_time_str(date_config.get("start_time"), 20, 0)
    end_date_str = (date_config.get("end_date") or "").strip()
    try:
        end_d = date.fromisoformat(end_date_str) if end_date_str else start_d
    except ValueError:
        end_d = start_d
    end_t = _parse_time_str(date_config.get("end_time"), start_t.hour, start_t.minute)

    start_dt = datetime.combine(start_d, start_t)
    end_dt = datetime.combine(end_d, end_t)
    if end_dt < start_dt:
        end_dt += timedelta(days=1)

    ref_today = today or date.today()
    mode = date_config.get("mode", "fix_missing_or_suspect")

    # Case 1: Photo has NO EXIF date/time at all -> interpolate chronologically across [start_dt, end_dt]
    if orig_dt is None:
        span_seconds = max(0.0, (end_dt - start_dt).total_seconds())
        ratio = 0.0 if total_photos <= 1 else max(0.0, min(1.0, photo_index / (total_photos - 1)))
        target_dt = start_dt + timedelta(seconds=int(round(span_seconds * ratio)))
        return (target_dt, "date_interpolated")

    is_today_suspect = (orig_dt.date() == ref_today) and not (start_dt.date() <= ref_today <= end_dt.date())
    is_out_of_range = (orig_dt < start_dt - timedelta(days=1)) or (orig_dt > end_dt + timedelta(days=1))

    # Case 2: Replace day while preserving original EXIF clock time (HH:MM:SS)
    if mode == "replace_date_keep_time" or is_today_suspect or is_out_of_range:
        mapped_dt = map_time_to_event_window(orig_dt.time(), start_dt, end_dt)
        return (mapped_dt, "date_fixed_time_kept")

    # Case 3: Photo already has a valid EXIF date inside the event window
    return (None, "kept_existing")


def _build_gps_ifd(lat: float, lon: float) -> dict[int, Any]:
    return {
        piexif.GPSIFD.GPSVersionID: (2, 3, 0, 0),
        piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
        piexif.GPSIFD.GPSLatitude: decimal_to_dms_rational(lat),
        piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
        piexif.GPSIFD.GPSLongitude: decimal_to_dms_rational(lon),
    }


def _sanitize_exif_for_dump(exif_dict: dict[str, Any]) -> dict[str, Any]:
    """Fix common vendor EXIF tag type quirks that cause piexif.dump to raise."""
    exif_ifd = exif_dict.get("Exif")
    if isinstance(exif_ifd, dict):
        scene_type = exif_ifd.get(piexif.ExifIFD.SceneType)
        if isinstance(scene_type, int):
            exif_ifd[piexif.ExifIFD.SceneType] = bytes([scene_type])
        file_source = exif_ifd.get(piexif.ExifIFD.FileSource)
        if isinstance(file_source, int):
            exif_ifd[piexif.ExifIFD.FileSource] = bytes([file_source])
    return exif_dict


def _dump_exif_safely(exif_dict: dict[str, Any], gps_ifd: dict | None, dt_bytes: bytes | None) -> bytes:
    exif_dict = _sanitize_exif_for_dump(exif_dict)
    try:
        return piexif.dump(exif_dict)
    except Exception:
        clean_0th = dict(exif_dict.get("0th") or {})
        clean_exif: dict[int, Any] = {}
        if dt_bytes is not None:
            clean_0th[piexif.ImageIFD.DateTime] = dt_bytes
            clean_exif[piexif.ExifIFD.DateTimeOriginal] = dt_bytes
            clean_exif[piexif.ExifIFD.DateTimeDigitized] = dt_bytes
        fallback_dict = {
            "0th": clean_0th,
            "Exif": clean_exif,
            "GPS": gps_ifd if gps_ifd is not None else (exif_dict.get("GPS") or {}),
            "1st": {},
            "thumbnail": None,
        }
        try:
            return piexif.dump(fallback_dict)
        except Exception:
            minimal = {
                "0th": {piexif.ImageIFD.DateTime: dt_bytes} if dt_bytes else {},
                "Exif": clean_exif,
                "GPS": gps_ifd or {},
                "1st": {},
                "thumbnail": None,
            }
            return piexif.dump(minimal)


def prepare_metadata_plan(
    src: Path,
    *,
    lat: float | None = None,
    lon: float | None = None,
    apply_gps_if_missing: bool = True,
    gps_mode: str = "hybrid",
    date_config: dict[str, Any] | None = None,
    photo_index: int = 0,
    total_photos: int = 1,
    today: date | None = None,
) -> dict[str, Any]:
    """
    Read src EXIF once and compute serialized EXIF bytes + metadata statuses.
    Reusable across multiple destination folders when a photo matches multiple people.
    """
    is_jpeg = src.suffix.lower() in (".jpg", ".jpeg")
    if not is_jpeg:
        return {
            "gps_status": "skipped",
            "date_status": "skipped",
            "exif_datetime": None,
            "exif_bytes": None,
            "mtime_ts": None,
        }

    try:
        exif_dict = piexif.load(str(src))
    except Exception:
        exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}

    orig_dt = _extract_datetime_from_exif(exif_dict)
    camera_model = extract_camera_model(exif_dict)
    camera_offset_min = 0
    if date_config and isinstance(date_config.get("camera_offsets"), dict) and camera_model:
        raw_off = date_config["camera_offsets"].get(camera_model)
        try:
            camera_offset_min = int(raw_off) if raw_off is not None else 0
        except (ValueError, TypeError):
            camera_offset_min = 0

    shifted_orig_dt = (
        orig_dt + timedelta(minutes=camera_offset_min)
        if (orig_dt is not None and camera_offset_min != 0)
        else orig_dt
    )
    target_dt, date_status = resolve_photo_datetime(
        shifted_orig_dt,
        date_config,
        photo_index=photo_index,
        total_photos=total_photos,
        today=today,
    )
    if camera_offset_min != 0 and shifted_orig_dt is not None and target_dt is None and date_config and date_config.get("enabled"):
        target_dt = shifted_orig_dt
        date_status = "date_fixed_time_kept"

    gps_status = "skipped"
    want_gps = False
    if apply_gps_if_missing and lat is not None and lon is not None:
        already_has_gps = _exif_has_gps(exif_dict)
        if already_has_gps and gps_mode != "overwrite":
            gps_status = "kept_existing"
        else:
            gps_status = "overwritten" if already_has_gps else "injected"
            want_gps = True

    exif_bytes: bytes | None = None
    if want_gps or target_dt is not None:
        gps_ifd = None
        if want_gps:
            gps_ifd = _build_gps_ifd(float(lat), float(lon))
            exif_dict["GPS"] = gps_ifd

        dt_bytes = None
        if target_dt is not None:
            dt_bytes = target_dt.strftime(EXIF_DT_FORMAT).encode("ascii")
            exif_dict.setdefault("0th", {})[piexif.ImageIFD.DateTime] = dt_bytes
            exif_dict.setdefault("Exif", {})[piexif.ExifIFD.DateTimeOriginal] = dt_bytes
            exif_dict.setdefault("Exif", {})[piexif.ExifIFD.DateTimeDigitized] = dt_bytes

        exif_bytes = _dump_exif_safely(exif_dict, gps_ifd, dt_bytes)

    effective_dt = target_dt or orig_dt
    return {
        "gps_status": gps_status,
        "date_status": date_status,
        "exif_datetime": effective_dt.strftime("%Y-%m-%d %H:%M:%S") if effective_dt else None,
        "exif_bytes": exif_bytes,
        "mtime_ts": target_dt.timestamp() if target_dt is not None else None,
    }


def write_prepared_metadata(src: Path, dst: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Copy src -> dst and apply precomputed EXIF bytes + timestamp without re-parsing EXIF."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

    exif_bytes = plan.get("exif_bytes")
    if exif_bytes is not None:
        piexif.insert(exif_bytes, str(dst))
        mtime_ts = plan.get("mtime_ts")
        if mtime_ts is not None:
            try:
                os.utime(dst, (mtime_ts, mtime_ts))
            except OSError:
                pass

    return {
        "gps_status": plan["gps_status"],
        "date_status": plan["date_status"],
        "exif_datetime": plan["exif_datetime"],
    }


def copy_with_metadata(
    src: Path,
    dst: Path,
    *,
    lat: float | None = None,
    lon: float | None = None,
    apply_gps_if_missing: bool = True,
    gps_mode: str = "hybrid",
    date_config: dict[str, Any] | None = None,
    photo_index: int = 0,
    total_photos: int = 1,
    today: date | None = None,
) -> dict[str, Any]:
    """
    Copy src -> dst preserving original pixels and metadata in a single EXIF parse pass.
    """
    plan = prepare_metadata_plan(
        src,
        lat=lat,
        lon=lon,
        apply_gps_if_missing=apply_gps_if_missing,
        gps_mode=gps_mode,
        date_config=date_config,
        photo_index=photo_index,
        total_photos=total_photos,
        today=today,
    )
    return write_prepared_metadata(src, dst, plan)


def copy_with_optional_gps(
    src: Path,
    dst: Path,
    lat: float | None,
    lon: float | None,
    apply_if_missing: bool = True,
) -> str:
    """Backwards-compatible wrapper that applies GPS EXIF only."""
    res = copy_with_metadata(
        src,
        dst,
        lat=lat,
        lon=lon,
        apply_gps_if_missing=apply_if_missing,
        date_config=None,
    )
    return res["gps_status"]


def _encode_xp_tag(text: str) -> bytes:
    return (text + "\x00").encode("utf-16-le")


def read_jpeg_exif_tags(filepath: Path) -> list[str]:
    """Read previously written EXIF XPKeywords tags from a JPEG file."""
    if filepath.suffix.lower() not in (".jpg", ".jpeg") or not filepath.exists():
        return []
    try:
        exif_dict = piexif.load(str(filepath))
    except Exception:
        return []
    raw_xp = (exif_dict.get("0th") or {}).get(piexif.ImageIFD.XPKeywords)
    if not raw_xp:
        return []
    try:
        raw_bytes = bytes(raw_xp) if isinstance(raw_xp, (list, tuple)) else bytes(raw_xp)
        decoded = raw_bytes.decode("utf-16-le", errors="ignore").rstrip("\x00")
        return [t.strip() for t in decoded.split(";") if t.strip()]
    except Exception:
        return []


def write_jpeg_exif_tags(
    filepath: Path,
    tags: list[str],
    *,
    subject: str = "",
    description: str = "",
) -> bool:
    """
    Losslessly embed descriptive tags (XPKeywords, XPSubject, ImageDescription, UserComment)
    into JPEG EXIF without touching pixel data or overwriting existing GPS/Date metadata.
    Works across Windows Explorer, macOS Finder/Photos, and Linux photo managers.
    """
    if filepath.suffix.lower() not in (".jpg", ".jpeg") or not filepath.exists():
        return False

    clean_tags: list[str] = []
    seen_low: set[str] = set()
    for t in tags:
        s = str(t or "").strip()
        if s and s.lower() not in seen_low:
            seen_low.add(s.lower())
            clean_tags.append(s)
    if not clean_tags:
        return False

    try:
        exif_dict = piexif.load(str(filepath))
    except Exception:
        exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}

    ifd0 = exif_dict.setdefault("0th", {})
    exif_ifd = exif_dict.setdefault("Exif", {})

    keywords_str = ";".join(clean_tags)
    ifd0[piexif.ImageIFD.XPKeywords] = _encode_xp_tag(keywords_str)
    subj_val = (subject or ", ".join(clean_tags)).strip()
    if subj_val:
        ifd0[piexif.ImageIFD.XPSubject] = _encode_xp_tag(subj_val)

    desc_val = (description or ", ".join(clean_tags)).strip()
    if desc_val:
        ifd0[piexif.ImageIFD.ImageDescription] = desc_val.encode("utf-8", errors="ignore")

    comment_text = f"Focal tags: {', '.join(clean_tags)}"
    try:
        from piexif import helper as _piexif_helper  # type: ignore[import-not-found]

        exif_ifd[piexif.ExifIFD.UserComment] = _piexif_helper.UserComment.dump(comment_text, encoding="unicode")
    except Exception:
        exif_ifd[piexif.ExifIFD.UserComment] = b"ASCII\x00\x00\x00" + comment_text.encode("ascii", errors="ignore")

    exif_bytes = _dump_exif_safely(exif_dict, None, None)
    piexif.insert(exif_bytes, str(filepath))
    return True
