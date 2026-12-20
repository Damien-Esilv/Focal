"""Events CRUD, source probing, background job streaming, geocoding, and OS folder helpers."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
from pathlib import Path
from typing import Any

import requests
from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import StreamingResponse

from core.config import IMAGE_EXTS
from core.geo_exif import geocode_place
from core.pipeline import pipeline
from core.scraper import probe_gallery_url
from core.storage import (
    clear_all_caches,
    clear_event_cache,
    create_event,
    delete_event,
    get_event,
    get_event_cache_stats,
    list_events,
    update_event,
)
from routes.shared import (
    EventPayload,
    EventUpdatePayload,
    FolderActionPayload,
    ProbePayload,
    ProbeSourcePayload,
    RematchPayload,
)

router = APIRouter()


@router.get("/api/events")
def api_list_events() -> list[dict[str, Any]]:
    return list_events()


@router.post("/api/events")
def api_create_event(payload: EventPayload) -> dict[str, Any]:
    return create_event(payload.model_dump())


@router.put("/api/events/{event_id}")
def api_update_event(event_id: str, payload: EventUpdatePayload) -> dict[str, Any]:
    data = payload.model_dump(exclude_none=True)
    updated = update_event(event_id, data)
    if not updated:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    return updated


@router.delete("/api/events/{event_id}")
def api_delete_event(event_id: str) -> dict[str, Any]:
    ok = delete_event(event_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    return {"deleted": True}


@router.delete("/api/events/{event_id}/cache")
def api_clear_cache(event_id: str) -> dict[str, Any]:
    if not get_event(event_id):
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    clear_event_cache(event_id)
    return {"cleared": True, "cache_stats": get_event_cache_stats(event_id)}


@router.delete("/api/cache")
def api_clear_all_caches() -> dict[str, Any]:
    removed = clear_all_caches()
    return {"cleared": True, "removed": removed, "events": list_events()}


def _run_url_probe(target_url: str, access_code: str | None = None) -> dict[str, Any]:
    """Probe a remote gallery URL without mutating any event in storage."""
    try:
        probe = probe_gallery_url(target_url, access_code=access_code or None)
    except requests.Timeout as exc:
        return {
            "ok": False,
            "error_code": "timeout",
            "error": str(exc),
            "photo_count": 0,
            "quality_choices": [],
            "subgalleries": [],
            "needs_access_code": False,
            "antibot_detected": False,
            "password_failed": False,
        }
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else 0
        return {
            "ok": False,
            "error_code": "http_error",
            "status_code": status_code,
            "error": f"HTTP {status_code}" if status_code else str(exc),
            "photo_count": 0,
            "quality_choices": [],
            "subgalleries": [],
            "needs_access_code": False,
            "antibot_detected": False,
            "password_failed": False,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_code": "unreachable",
            "error": str(exc),
            "photo_count": 0,
            "quality_choices": [],
            "subgalleries": [],
            "needs_access_code": False,
            "antibot_detected": False,
            "password_failed": False,
        }

    error_code: str | None = None
    if probe.get("antibot_detected"):
        error_code = "antibot"
    elif probe.get("password_failed"):
        error_code = "wrong_password"
    elif probe.get("access_reason") == "cloud_auth_required":
        error_code = "cloud_auth_required"
    elif probe.get("access_reason") == "no_photos" and not probe.get("needs_access_code"):
        error_code = "no_photos"

    return {"ok": error_code is None, "error_code": error_code, **probe}


def _probe_local_folder(raw_path: str) -> dict[str, Any]:
    """Validate a local folder path (relative or absolute) and count supported photos."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return {"ok": False, "error_code": "empty_source", "photo_count": 0}
    folder = Path(cleaned).expanduser()
    if not folder.exists() or not folder.is_dir():
        return {"ok": False, "error_code": "folder_not_found", "photo_count": 0}
    resolved = folder.resolve()
    photo_count = 0
    for _root, _dirs, files in os.walk(resolved):
        for fname in files:
            if fname.startswith("."):
                continue
            if Path(fname).suffix.lower() in IMAGE_EXTS:
                photo_count += 1
    if photo_count == 0:
        return {
            "ok": False,
            "error_code": "folder_empty",
            "photo_count": 0,
            "resolved_path": str(resolved),
        }
    suggested_title = resolved.name.replace("_", " ").replace("-", " ").strip()
    return {
        "ok": True,
        "error_code": None,
        "photo_count": photo_count,
        "resolved_path": str(resolved),
        "suggested_title": suggested_title,
        "quality_choices": [],
        "subgalleries": [],
        "needs_access_code": False,
    }


@router.post("/api/probe-source")
def api_probe_source(payload: ProbeSourcePayload) -> dict[str, Any]:
    source = (payload.source or "").strip()
    if not source:
        return {"ok": False, "error_code": "empty_source", "photo_count": 0}
    if (payload.source_type or "url").strip().lower() == "folder":
        return _probe_local_folder(source)
    return _run_url_probe(source, access_code=payload.access_code or None)


@router.post("/api/events/{event_id}/probe")
def api_probe_event(event_id: str, payload: ProbePayload) -> dict[str, Any]:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    target_url = (payload.url if payload.url is not None else ev.get("source") or "").strip()
    if not target_url:
        return {"ok": True, "photo_count": 0, "quality_choices": [], "subgalleries": [], "needs_access_code": False}
    code = payload.access_code if payload.access_code is not None else (ev.get("access_code") or None)
    result = _run_url_probe(target_url, access_code=code or None)
    if result.get("error_code") in ("timeout", "http_error", "unreachable"):
        return result

    detected_subs = result.get("subgalleries") or []
    sub_warning = (result.get("subgallery_warning") or "").strip()
    prev_sub_urls = {sg.get("url") for sg in (ev.get("subgalleries") or []) if isinstance(sg, dict) and sg.get("url")}
    new_sub_urls = [sg["url"] for sg in detected_subs if sg.get("url")]
    update_payload: dict[str, Any] = {
        "quality_choices": result.get("quality_choices") or [],
        "subgalleries": detected_subs,
        "probe_warning": sub_warning,
    }
    if set(new_sub_urls) != prev_sub_urls or not ev.get("selected_subgalleries"):
        update_payload["selected_subgalleries"] = new_sub_urls
    if payload.access_code is not None:
        update_payload["access_code"] = payload.access_code
    suggested = (result.get("suggested_title") or "").strip()
    cur_name = (ev.get("name") or "").strip().lower()
    if suggested and cur_name in ("", "nouvel événement", "new event", "your project", "mon projet"):
        update_payload["name"] = suggested
    updated = update_event(event_id, update_payload)

    return {**result, "event": updated}


@router.get("/api/geocode")
def api_geocode(q: str = Query(..., min_length=2)) -> list[dict[str, Any]]:
    try:
        return geocode_place(q)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Erreur de géocodage : {exc}")


@router.post("/api/pick-folder")
def api_pick_folder(prompt: str = Query("Choose a folder")) -> dict[str, Any]:
    safe_prompt = prompt.replace('"', "'").replace("$", "")
    if sys.platform == "darwin":
        script = f'POSIX path of (choose folder with prompt "{safe_prompt}")'
        try:
            proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return {"cancelled": True, "path": None}
        if proc.returncode != 0:
            return {"cancelled": True, "path": None}
        chosen = proc.stdout.strip().rstrip("/")
        return {"cancelled": False, "path": chosen or "/"}

    if sys.platform == "win32":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
            f"$f.Description = '{safe_prompt}'; "
            "$f.ShowNewFolderButton = $true; "
            "if ($f.ShowDialog() -eq 'OK') { Write-Output $f.SelectedPath }"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            chosen = proc.stdout.strip()
            if proc.returncode == 0 and chosen:
                return {"cancelled": False, "path": chosen}
        except Exception:
            pass
        return {"cancelled": True, "path": None}

    try:
        proc = subprocess.run(
            ["zenity", "--file-selection", "--directory", f"--title={safe_prompt}"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        chosen = proc.stdout.strip()
        if proc.returncode == 0 and chosen:
            return {"cancelled": False, "path": chosen}
    except Exception:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            chosen = filedialog.askdirectory(title=safe_prompt)
            root.destroy()
            if chosen:
                return {"cancelled": False, "path": chosen}
        except Exception:
            pass
    return {"cancelled": True, "path": None}


@router.post("/api/open-folder")
def api_open_folder(payload: FolderActionPayload) -> dict[str, Any]:
    raw_target = Path(payload.path).expanduser().resolve() if payload.path else None
    target: Path | None = None
    candidates: list[Path] = []
    if raw_target is not None:
        candidates.append(raw_target)
    if payload.fallback_path:
        candidates.append(Path(payload.fallback_path).expanduser().resolve())
    if raw_target is not None:
        candidates.append(raw_target.parent)
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            target = cand
            break
    if target is None:
        raise HTTPException(status_code=404, detail="Folder not found.")
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    elif sys.platform == "win32":
        os.startfile(str(target))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return {"opened": str(target)}


@router.post("/api/events/{event_id}/run")
def api_run_event(event_id: str) -> dict[str, Any]:
    if not get_event(event_id):
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    try:
        job = pipeline.start_job(event_id, mode="full")
        return job.snapshot()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/api/events/{event_id}/rematch")
def api_rematch_event(
    event_id: str,
    payload: RematchPayload | None = Body(default=None),
) -> dict[str, Any]:
    if not get_event(event_id):
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    try:
        force = bool(payload.force_reindex) if payload else False
        job = pipeline.start_job(event_id, mode="rematch", force_reindex=force)
        return job.snapshot()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict[str, Any]:
    ok = pipeline.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Tâche active introuvable.")
    return {"cancelling": True}


@router.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    job = pipeline.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Tâche introuvable.")
    return job.snapshot()


@router.get("/api/jobs/{job_id}/stream")
def api_stream_job(job_id: str) -> StreamingResponse:
    job = pipeline.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Tâche introuvable.")

    def event_generator():
        q = job.subscribe()
        try:
            while True:
                try:
                    snap = q.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                if snap["status"] in ("completed", "cancelled", "error"):
                    break
        finally:
            job.unsubscribe(q)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
