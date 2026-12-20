from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import (
    CACHE_DIR,
    DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_THRESHOLD,
    PEOPLE_DIR,
    STATE_FILE,
)

_state_lock = threading.RLock()
RESULTS_DIR = DATA_DIR / "results"


def _default_settings() -> dict[str, Any]:
    return {"auto_clear_cache_on_exit": True, "pet_reid_variant": "base"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_folder_name(name: str, fallback: str = "Sans-nom") -> str:
    """Clean a folder name while keeping readable French accents and spaces."""
    cleaned = re.sub(r"[\x00-\x1f\x7f/\\:*?\"<>|]+", " ", (name or "").strip())
    cleaned = re.sub(r"\.\.+", ".", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or fallback


def _seed_default_state() -> dict[str, Any]:
    return {
        "events": [],
        "people": [],
        "settings": _default_settings(),
    }


def ensure_data_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PEOPLE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _default_date_config(_event_id: str | None = None) -> dict[str, Any]:
    return {
        "enabled": False,
        "start_date": "",
        "start_time": "20:00",
        "end_date": "",
        "end_time": "05:00",
        "mode": "fix_missing_or_suspect",
    }


def _normalize_date_config(raw: dict[str, Any] | None, event_id: str | None = None) -> dict[str, Any]:
    base = _default_date_config(event_id)
    if not isinstance(raw, dict):
        return base
    mode = raw.get("mode", base["mode"])
    if mode not in ("fix_missing_or_suspect", "replace_date_keep_time"):
        mode = "fix_missing_or_suspect"
    return {
        "enabled": bool(raw.get("enabled", base["enabled"])),
        "start_date": str(raw.get("start_date") or "").strip(),
        "start_time": str(raw.get("start_time") or "20:00").strip() or "20:00",
        "end_date": str(raw.get("end_date") or "").strip(),
        "end_time": str(raw.get("end_time") or "05:00").strip() or "05:00",
        "mode": mode,
    }


def load_state() -> dict[str, Any]:
    with _state_lock:
        ensure_data_dirs()
        if not STATE_FILE.exists():
            state = _seed_default_state()
            save_state(state)
            return state
        with STATE_FILE.open("r", encoding="utf-8") as f:
            state = json.load(f)
        state.setdefault("events", [])
        state.setdefault("people", [])
        settings = state.setdefault("settings", {})
        if not isinstance(settings, dict):
            settings = _default_settings()
            state["settings"] = settings
        settings.setdefault("auto_clear_cache_on_exit", True)
        for ev in state["events"]:
            if "date_config" not in ev:
                ev["date_config"] = _default_date_config(ev.get("id"))
            if "subgalleries" not in ev or not isinstance(ev["subgalleries"], list):
                ev["subgalleries"] = []
            if "selected_subgalleries" not in ev or not isinstance(ev["selected_subgalleries"], list):
                ev["selected_subgalleries"] = [
                    str(sg.get("url")) for sg in ev["subgalleries"] if isinstance(sg, dict) and sg.get("url")
                ]
            ev.setdefault("filter_blurry", False)
            ev.setdefault("filter_duplicates", False)
            ev.setdefault("probe_warning", "")
        return state


def save_state(state: dict[str, Any]) -> None:
    with _state_lock:
        ensure_data_dirs()
        tmp_path = STATE_FILE.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, STATE_FILE)


def get_person_dir(person_id: str) -> Path:
    d = PEOPLE_DIR / person_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_person_ref_cache_path(person_id: str) -> Path:
    return get_person_dir(person_id) / ".ref_embeddings.npz"


def get_event_cache_dir(event_id: str) -> Path:
    d = CACHE_DIR / event_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_event_photos_dir(event_id: str) -> Path:
    d = get_event_cache_dir(event_id) / "photos"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_event_embeddings_path(event_id: str) -> Path:
    return get_event_cache_dir(event_id) / "embeddings.npz"


def get_event_results_path(event_id: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{event_id}.json"


def load_event_results(event_id: str) -> dict[str, Any] | None:
    path = get_event_results_path(event_id)
    if not path.exists():
        legacy = CACHE_DIR / event_id / "results.json"
        if legacy.exists():
            path = legacy
        else:
            return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_event_results(event_id: str, results: dict[str, Any]) -> None:
    path = get_event_results_path(event_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def get_event_cache_state_path(event_id: str) -> Path:
    return get_event_cache_dir(event_id) / ".cache_state.json"


def set_event_download_complete(event_id: str, complete: bool) -> None:
    """Persist whether an event's gallery download finished 100% cleanly."""
    path = get_event_cache_state_path(event_id)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump({"download_complete": bool(complete)}, f)
    os.replace(tmp_path, path)


def is_event_download_complete(event_id: str) -> bool:
    """Return False if the event cache has an explicit incomplete/corrupt download marker."""
    path = get_event_cache_state_path(event_id)
    if not path.exists():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return bool(data.get("download_complete", False))
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def cleanup_incomplete_artifacts() -> dict[str, int]:
    """
    On startup, purge:
      - stray *.tmp model downloads in MODELS_DIR / INSIGHTFACE_ROOT
      - orphaned cache/<event_id>/ directories not linked to any event in state.json
      - incomplete cache/<event_id>/ directories where download_complete is False
      - stray *.part files inside otherwise complete photo caches
    Complete caches (download_complete=True) are strictly preserved.
    """
    from core import config as cfg

    stats = {"incomplete_caches_removed": 0, "orphan_caches_removed": 0, "temp_files_removed": 0}

    # 1. Remove interrupted model download *.tmp files
    for root in {cfg.MODELS_DIR, cfg.INSIGHTFACE_ROOT}:
        if not root.exists():
            continue
        for tmp_f in list(root.rglob("*.tmp")):
            if tmp_f.is_file():
                try:
                    tmp_f.unlink(missing_ok=True)
                    stats["temp_files_removed"] += 1
                except OSError:
                    pass

    # 2. Inspect event caches
    if not CACHE_DIR.exists():
        return stats

    valid_event_ids = {ev.get("id") for ev in list_events() if isinstance(ev, dict) and ev.get("id")}
    for child in list(CACHE_DIR.iterdir()):
        if child.name == "_ort_cache":
            continue
        if child.is_dir():
            if child.name not in valid_event_ids:
                shutil.rmtree(child, ignore_errors=True)
                stats["orphan_caches_removed"] += 1
            elif not is_event_download_complete(child.name):
                clear_event_cache(child.name)
                stats["incomplete_caches_removed"] += 1
            else:
                photos_dir = child / "photos"
                if photos_dir.exists():
                    for part_f in list(photos_dir.glob("*.part")):
                        try:
                            part_f.unlink(missing_ok=True)
                            stats["temp_files_removed"] += 1
                        except OSError:
                            pass
        elif child.name.endswith((".tmp", ".part")):
            try:
                child.unlink(missing_ok=True)
                stats["temp_files_removed"] += 1
            except OSError:
                pass

    return stats


def get_event_cache_stats(event_id: str) -> dict[str, Any]:
    cache_dir = CACHE_DIR / event_id
    photos_dir = cache_dir / "photos"
    emb_path = cache_dir / "embeddings.npz"
    photo_count = 0
    total_bytes = 0
    if photos_dir.exists():
        for p in photos_dir.iterdir():
            if p.is_file() and not p.name.startswith("."):
                photo_count += 1
                try:
                    total_bytes += p.stat().st_size
                except OSError:
                    pass
    if emb_path.exists():
        try:
            total_bytes += emb_path.stat().st_size
        except OSError:
            pass
    return {
        "cached_photos": photo_count,
        "has_embeddings": emb_path.exists(),
        "size_mb": round(total_bytes / (1024 * 1024), 1),
    }


def clear_event_cache(event_id: str) -> None:
    cache_dir = CACHE_DIR / event_id
    if cache_dir.exists():
        legacy_results = cache_dir / "results.json"
        target_results = get_event_results_path(event_id)
        if legacy_results.exists() and not target_results.exists():
            try:
                shutil.copy2(legacy_results, target_results)
            except OSError:
                pass
        shutil.rmtree(cache_dir, ignore_errors=True)


def clear_all_caches() -> int:
    """Delete all temporary cache entries in data/cache/ without touching people/ or exported folders."""
    removed = 0
    if not CACHE_DIR.exists():
        return 0
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for child in list(CACHE_DIR.iterdir()):
        if child.is_dir():
            legacy_results = child / "results.json"
            target_results = RESULTS_DIR / f"{child.name}.json"
            if legacy_results.exists() and not target_results.exists():
                try:
                    shutil.copy2(legacy_results, target_results)
                except OSError:
                    pass
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
        else:
            try:
                child.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def get_app_settings() -> dict[str, Any]:
    state = load_state()
    raw = state.get("settings") or {}
    variant = raw.get("pet_reid_variant")
    return {
        "auto_clear_cache_on_exit": bool(raw.get("auto_clear_cache_on_exit", True)),
        "pet_reid_variant": variant if variant in ("base", "small") else "base",
    }


def update_app_settings(payload: dict[str, Any]) -> dict[str, Any]:
    with _state_lock:
        state = load_state()
        settings = state.setdefault("settings", _default_settings())
        if "auto_clear_cache_on_exit" in payload and payload["auto_clear_cache_on_exit"] is not None:
            settings["auto_clear_cache_on_exit"] = bool(payload["auto_clear_cache_on_exit"])
        if "pet_reid_variant" in payload and payload["pet_reid_variant"] in ("base", "small"):
            settings["pet_reid_variant"] = payload["pet_reid_variant"]
        save_state(state)
        variant = settings.get("pet_reid_variant")
        return {
            "auto_clear_cache_on_exit": bool(settings.get("auto_clear_cache_on_exit", True)),
            "pet_reid_variant": variant if variant in ("base", "small") else "base",
        }


# --- Event CRUD ---

def list_events() -> list[dict[str, Any]]:
    state = load_state()
    events = []
    for ev in state["events"]:
        copy = dict(ev)
        copy["cache_stats"] = get_event_cache_stats(ev["id"])
        events.append(copy)
    return events


def get_event(event_id: str) -> dict[str, Any] | None:
    state = load_state()
    for ev in state["events"]:
        if ev["id"] == event_id:
            copy = dict(ev)
            copy["cache_stats"] = get_event_cache_stats(event_id)
            return copy
    return None


def _normalize_subgalleries(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        title = str(item.get("title") or url).strip() or url
        entry: dict[str, Any] = {"url": url, "title": title}
        if item.get("photo_count") is not None:
            try:
                entry["photo_count"] = int(item["photo_count"])
            except (TypeError, ValueError):
                pass
        out.append(entry)
    return out


def create_event(payload: dict[str, Any]) -> dict[str, Any]:
    with _state_lock:
        state = load_state()
        ts = now_iso()
        loc = payload.get("location") or {}
        subgalleries = _normalize_subgalleries(payload.get("subgalleries"))
        if payload.get("selected_subgalleries") is not None:
            selected_subgalleries = [str(u) for u in (payload.get("selected_subgalleries") or []) if u]
        else:
            selected_subgalleries = [sg["url"] for sg in subgalleries]
        event = {
            "id": f"evt_{uuid.uuid4().hex[:10]}",
            "name": (payload.get("name") or "Nouvel événement").strip() or "Nouvel événement",
            "source_type": payload.get("source_type", "url") if payload.get("source_type") in ("url", "folder") else "url",
            "source": (payload.get("source") or "").strip(),
            "output_dir": (payload.get("output_dir") or DEFAULT_OUTPUT_DIR).strip() or DEFAULT_OUTPUT_DIR,
            "location": {
                "label": (loc.get("label") or "").strip(),
                "lat": loc.get("lat"),
                "lon": loc.get("lon"),
                "apply_if_missing": bool(loc.get("apply_if_missing", True)),
                "gps_mode": loc.get("gps_mode") if loc.get("gps_mode") in ("hybrid", "overwrite") else "hybrid",
            },
            "date_config": _normalize_date_config(payload.get("date_config")),
            "threshold": float(payload.get("threshold", DEFAULT_THRESHOLD)),
            "pet_threshold": max(0.15, min(0.85, float(payload.get("pet_threshold", 0.45)))),
            "selected_quality": payload.get("selected_quality") if payload.get("selected_quality") in ("best", "high", "standard") else "best",
            "quality_choices": list(payload.get("quality_choices") or []),
            "subgalleries": subgalleries,
            "selected_subgalleries": selected_subgalleries,
            "filter_blurry": bool(payload.get("filter_blurry", False)),
            "filter_duplicates": bool(payload.get("filter_duplicates", False)),
            "probe_warning": str(payload.get("probe_warning") or ""),
            "access_code": str(payload.get("access_code") or ""),
            "selected_person_ids": list(payload.get("selected_person_ids") or [p["id"] for p in state["people"]]),
            "created_at": ts,
            "updated_at": ts,
            "last_run_at": None,
        }
        state["events"].insert(0, event)
        save_state(state)
        result = dict(event)
        result["cache_stats"] = get_event_cache_stats(event["id"])
        return result


def update_event(event_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    with _state_lock:
        state = load_state()
        for idx, ev in enumerate(state["events"]):
            if ev["id"] == event_id:
                if "name" in payload:
                    ev["name"] = (payload["name"] or "Sans nom").strip() or "Sans nom"
                if "source_type" in payload and payload["source_type"] in ("url", "folder"):
                    ev["source_type"] = payload["source_type"]
                if "source" in payload:
                    ev["source"] = (payload["source"] or "").strip()
                if "output_dir" in payload:
                    ev["output_dir"] = (payload["output_dir"] or DEFAULT_OUTPUT_DIR).strip() or DEFAULT_OUTPUT_DIR
                if "location" in payload and isinstance(payload["location"], dict):
                    loc = payload["location"]
                    ev["location"] = {
                        "label": (loc.get("label") or "").strip(),
                        "lat": loc.get("lat"),
                        "lon": loc.get("lon"),
                        "apply_if_missing": bool(loc.get("apply_if_missing", True)),
                        "gps_mode": loc.get("gps_mode") if loc.get("gps_mode") in ("hybrid", "overwrite") else "hybrid",
                    }
                if "date_config" in payload and isinstance(payload["date_config"], dict):
                    ev["date_config"] = _normalize_date_config(payload["date_config"], ev.get("id"))
                if "threshold" in payload and payload["threshold"] is not None:
                    ev["threshold"] = max(0.15, min(0.85, float(payload["threshold"])))
                if "pet_threshold" in payload and payload["pet_threshold"] is not None:
                    ev["pet_threshold"] = max(0.15, min(0.85, float(payload["pet_threshold"])))
                if "selected_quality" in payload and payload["selected_quality"] in ("best", "high", "standard"):
                    ev["selected_quality"] = payload["selected_quality"]
                if "quality_choices" in payload and isinstance(payload["quality_choices"], list):
                    ev["quality_choices"] = payload["quality_choices"]
                if "subgalleries" in payload and isinstance(payload["subgalleries"], list):
                    ev["subgalleries"] = _normalize_subgalleries(payload["subgalleries"])
                if "selected_subgalleries" in payload and isinstance(payload["selected_subgalleries"], list):
                    ev["selected_subgalleries"] = [str(u).strip() for u in payload["selected_subgalleries"] if str(u).strip()]
                if "filter_blurry" in payload and payload["filter_blurry"] is not None:
                    ev["filter_blurry"] = bool(payload["filter_blurry"])
                if "filter_duplicates" in payload and payload["filter_duplicates"] is not None:
                    ev["filter_duplicates"] = bool(payload["filter_duplicates"])
                if "probe_warning" in payload and payload["probe_warning"] is not None:
                    ev["probe_warning"] = str(payload["probe_warning"])
                if "access_code" in payload and payload["access_code"] is not None:
                    ev["access_code"] = str(payload["access_code"])
                if "selected_person_ids" in payload and isinstance(payload["selected_person_ids"], list):
                    ev["selected_person_ids"] = [str(pid) for pid in payload["selected_person_ids"]]
                if "last_run_at" in payload:
                    ev["last_run_at"] = payload["last_run_at"]
                ev["updated_at"] = now_iso()
                state["events"][idx] = ev
                save_state(state)
                result = dict(ev)
                result["cache_stats"] = get_event_cache_stats(event_id)
                return result
        return None


def delete_event(event_id: str) -> bool:
    with _state_lock:
        state = load_state()
        before = len(state["events"])
        state["events"] = [e for e in state["events"] if e["id"] != event_id]
        if len(state["events"]) == before:
            return False
        save_state(state)
    clear_event_cache(event_id)
    results_file = RESULTS_DIR / f"{event_id}.json"
    if results_file.exists():
        results_file.unlink(missing_ok=True)
    return True


# --- People CRUD ---

def _normalize_person(raw: dict[str, Any]) -> dict[str, Any]:
    p = dict(raw)
    p["kind"] = p.get("kind") if p.get("kind") in ("person", "pet") else "person"
    owners = p.get("owner_person_ids")
    p["owner_person_ids"] = [str(oid) for oid in owners if oid and str(oid) != p.get("id")] if isinstance(owners, list) else []
    p["use_collar_cue"] = bool(p.get("use_collar_cue", True))
    return p


def list_people() -> list[dict[str, Any]]:
    state = load_state()
    return [_normalize_person(p) for p in state["people"]]


def get_person(person_id: str) -> dict[str, Any] | None:
    state = load_state()
    for p in state["people"]:
        if p["id"] == person_id:
            return _normalize_person(p)
    return None


def create_person(
    name: str,
    *,
    kind: str = "person",
    owner_person_ids: list[str] | None = None,
    use_collar_cue: bool = True,
) -> dict[str, Any]:
    clean_kind = kind if kind in ("person", "pet") else "person"
    with _state_lock:
        state = load_state()
        pid = f"prs_{uuid.uuid4().hex[:10]}"
        clean_owners = (
            [str(oid) for oid in (owner_person_ids or []) if oid and str(oid) != pid]
            if clean_kind == "pet"
            else []
        )
        person = {
            "id": pid,
            "name": (name or "").strip() or ("Animal" if clean_kind == "pet" else "Personne"),
            "kind": clean_kind,
            "owner_person_ids": clean_owners,
            "use_collar_cue": bool(use_collar_cue),
            "photos": [],
            "created_at": now_iso(),
        }
        state["people"].append(person)
        # Automatically select newly added person/pet in all existing events
        for ev in state["events"]:
            sel = ev.setdefault("selected_person_ids", [])
            if person["id"] not in sel:
                sel.append(person["id"])
        save_state(state)
        get_person_dir(person["id"])
        return _normalize_person(person)


def update_person(
    person_id: str,
    name: str | None = None,
    *,
    kind: str | None = None,
    owner_person_ids: list[str] | None = None,
    use_collar_cue: bool | None = None,
) -> dict[str, Any] | None:
    with _state_lock:
        state = load_state()
        for idx, p in enumerate(state["people"]):
            if p["id"] == person_id:
                if name is not None:
                    p["name"] = name.strip() or p["name"]
                if kind in ("person", "pet"):
                    p["kind"] = kind
                    if kind == "person":
                        p["owner_person_ids"] = []
                if owner_person_ids is not None:
                    p["owner_person_ids"] = [
                        str(oid) for oid in owner_person_ids if oid and str(oid) != person_id
                    ]
                if use_collar_cue is not None:
                    p["use_collar_cue"] = bool(use_collar_cue)
                state["people"][idx] = p
                save_state(state)
                return _normalize_person(p)
        return None


def add_person_photo_record(person_id: str, record: dict[str, Any]) -> dict[str, Any] | None:
    with _state_lock:
        state = load_state()
        for idx, p in enumerate(state["people"]):
            if p["id"] == person_id:
                p.setdefault("photos", []).append(record)
                state["people"][idx] = p
                save_state(state)
                return dict(p)
        return None


def save_person_photos(person_id: str, photos: list[dict[str, Any]]) -> dict[str, Any] | None:
    with _state_lock:
        state = load_state()
        for idx, p in enumerate(state["people"]):
            if p["id"] == person_id:
                p["photos"] = photos
                state["people"][idx] = p
                save_state(state)
                return dict(p)
        return None


def remove_person_photo_record(person_id: str, filename: str) -> dict[str, Any] | None:
    with _state_lock:
        state = load_state()
        for idx, p in enumerate(state["people"]):
            if p["id"] == person_id:
                p["photos"] = [ph for ph in p.get("photos", []) if ph.get("filename") != filename]
                state["people"][idx] = p
                save_state(state)
                target = get_person_dir(person_id) / filename
                if target.exists() and target.is_file():
                    target.unlink(missing_ok=True)
                return dict(p)
        return None


def delete_person(person_id: str) -> bool:
    with _state_lock:
        state = load_state()
        before = len(state["people"])
        state["people"] = [p for p in state["people"] if p["id"] != person_id]
        if len(state["people"]) == before:
            return False
        for ev in state["events"]:
            ev["selected_person_ids"] = [pid for pid in ev.get("selected_person_ids", []) if pid != person_id]
        for other in state["people"]:
            if isinstance(other.get("owner_person_ids"), list):
                other["owner_person_ids"] = [oid for oid in other["owner_person_ids"] if oid != person_id]
        save_state(state)
    pdir = PEOPLE_DIR / person_id
    if pdir.exists():
        shutil.rmtree(pdir, ignore_errors=True)
    return True
