"""Events CRUD, source probing, background job streaming, geocoding, and OS folder helpers."""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any

import requests
from fastapi import APIRouter, Body, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from core.config import ALL_MEDIA_EXTS, CACHE_DIR, IMAGE_EXTS
from core.geo_exif import geocode_place, scan_camera_models
from core.media_loader import inspect_zip_images
from core.pipeline import pipeline
from core.scraper import collect_local_images, probe_gallery_url
from core.storage import (
    clear_all_caches,
    clear_event_cache,
    create_event,
    delete_event,
    get_event,
    get_event_cache_stats,
    get_event_photos_dir,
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
    """Validate a local folder or .zip archive path and count supported photos (JPG/PNG/WEBP/HEIC/AVIF/RAW)."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return {"ok": False, "error_code": "empty_source", "photo_count": 0}
    target = Path(cleaned).expanduser()
    if not target.exists():
        return {"ok": False, "error_code": "folder_not_found", "photo_count": 0}

    resolved = target.resolve()
    if resolved.is_file() and resolved.suffix.lower() == ".zip":
        photo_count, _sample = inspect_zip_images(resolved)
        if photo_count == 0:
            return {
                "ok": False,
                "error_code": "folder_empty",
                "photo_count": 0,
                "resolved_path": str(resolved),
                "is_zip": True,
            }
        suggested_title = resolved.stem.replace("_", " ").replace("-", " ").strip()
        return {
            "ok": True,
            "error_code": None,
            "photo_count": photo_count,
            "resolved_path": str(resolved),
            "suggested_title": suggested_title,
            "is_zip": True,
            "quality_choices": [],
            "subgalleries": [],
            "needs_access_code": False,
        }

    if not resolved.is_dir():
        return {"ok": False, "error_code": "folder_not_found", "photo_count": 0}

    photo_count = 0
    for _root, _dirs, files in os.walk(resolved):
        for fname in files:
            if fname.startswith("."):
                continue
            if Path(fname).suffix.lower() in ALL_MEDIA_EXTS:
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
        "is_zip": False,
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


@router.get("/api/events/{event_id}/cameras")
def api_get_event_cameras(event_id: str) -> dict[str, Any]:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    photo_paths: list[Path] = []
    source_type = ev.get("source_type", "url")
    source = (ev.get("source") or "").strip()
    if source_type == "folder" and source and Path(source).expanduser().is_dir():
        try:
            photo_paths = collect_local_images(source)
        except OSError:
            photo_paths = []
    else:
        photos_dir = get_event_photos_dir(event_id)
        if photos_dir.exists():
            photo_paths = [
                p for p in sorted(photos_dir.iterdir())
                if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (".jpg", ".jpeg")
            ]
    cameras = scan_camera_models(photo_paths)
    return {"cameras": cameras}


@router.post("/api/upload-zip")
async def api_upload_zip(file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept a dropped .zip archive from the browser and store it in CACHE_DIR/_uploads/."""
    orig_name = (file.filename or "album.zip").strip()
    if Path(orig_name).suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Seules les archives .zip sont acceptées.")
    uploads_dir = CACHE_DIR / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(orig_name).stem).strip("._")[:48] or "album"
    dest = uploads_dir / f"{safe_stem}_{uuid.uuid4().hex[:8]}.zip"
    try:
        with dest.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        if not zipfile.is_zipfile(dest):
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Archive ZIP invalide ou corrompue.")
        photo_count, _sample = inspect_zip_images(dest)
        if photo_count == 0:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Aucune photo supportée trouvée dans cette archive ZIP.")
        suggested_title = Path(orig_name).stem.replace("_", " ").replace("-", " ").strip()
        return {
            "ok": True,
            "path": str(dest.resolve()),
            "photo_count": photo_count,
            "suggested_title": suggested_title,
        }
    except HTTPException:
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/pick-source")
def api_pick_source(prompt: str = Query("Choose a folder or ZIP archive")) -> dict[str, Any]:
    """Unified native OS picker accepting EITHER a local photo folder OR a .zip archive in one dialog."""
    safe_prompt = prompt.replace('"', "'").replace("$", "").replace("\\", "")
    if sys.platform == "darwin":
        jxa = (
            "ObjC.import('AppKit');"
            "$.NSApplication.sharedApplication;"
            "$.NSApp.activateIgnoringOtherApps(true);"
            "var panel = $.NSOpenPanel.openPanel;"
            f"panel.setMessage({json.dumps(safe_prompt)});"
            "panel.setCanChooseFiles(true);"
            "panel.setCanChooseDirectories(true);"
            "panel.setAllowsMultipleSelection(false);"
            "panel.setAllowedFileTypes($(['zip']));"
            "if (panel.runModal == $.NSModalResponseOK) {"
            "  var url = panel.URLs.objectAtIndex(0);"
            "  ObjC.unwrap(url.path);"
            "} else { ''; }"
        )
        try:
            proc = subprocess.run(["osascript", "-l", "JavaScript", "-e", jxa], capture_output=True, text=True, timeout=120)
            chosen = (proc.stdout or "").strip()
            if proc.returncode == 0 and chosen:
                return {"cancelled": False, "path": chosen.rstrip("/") or "/"}
        except Exception:
            pass
        return {"cancelled": True, "path": None}

    if sys.platform == "win32":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.OpenFileDialog; "
            f"$f.Title = '{safe_prompt}'; "
            "$f.ValidateNames = $false; "
            "$f.CheckFileExists = $false; "
            "$f.CheckPathExists = $true; "
            "$f.Filter = 'Folders or ZIP (*.zip)|*.zip|All files (*.*)|*.*'; "
            "$f.FileName = 'Folder Selection'; "
            "if ($f.ShowDialog() -eq 'OK') { "
            "  if (Test-Path -LiteralPath $f.FileName -PathType Leaf) { Write-Output $f.FileName } "
            "  else { Write-Output ([System.IO.Path]::GetDirectoryName($f.FileName)) } "
            "}"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            chosen = (proc.stdout or "").strip()
            if proc.returncode == 0 and chosen:
                return {"cancelled": False, "path": chosen}
        except Exception:
            pass
        return {"cancelled": True, "path": None}

    # Linux fallback
    return api_pick_folder(prompt=safe_prompt)


@router.post("/api/pick-zip")
def api_pick_zip(prompt: str = Query("Choose a ZIP archive")) -> dict[str, Any]:
    safe_prompt = prompt.replace('"', "'").replace("$", "")
    if sys.platform == "darwin":
        script = f'POSIX path of (choose file with prompt "{safe_prompt}" of type {{"public.zip-archive", "zip"}})'
        try:
            proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return {"cancelled": True, "path": None}
        if proc.returncode != 0:
            return {"cancelled": True, "path": None}
        chosen = proc.stdout.strip()
        return {"cancelled": False, "path": chosen} if chosen else {"cancelled": True, "path": None}

    if sys.platform == "win32":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.OpenFileDialog; "
            f"$f.Title = '{safe_prompt}'; "
            "$f.Filter = 'ZIP archives (*.zip)|*.zip'; "
            "if ($f.ShowDialog() -eq 'OK') { Write-Output $f.FileName }"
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
            ["zenity", "--file-selection", "--file-filter=ZIP archives | *.zip", f"--title={safe_prompt}"],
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
            chosen = filedialog.askopenfilename(title=safe_prompt, filetypes=[("ZIP archives", "*.zip")])
            root.destroy()
            if chosen:
                return {"cancelled": False, "path": chosen}
        except Exception:
            pass
    return {"cancelled": True, "path": None}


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


def _open_folder_windows_foreground(target: Path) -> None:
    """Open target directory in Windows Explorer and reliably bring it to the foreground."""
    target_str = str(target)
    try:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
        user32.AllowSetForegroundWindow(-1)  # ASFW_ANY
        res = shell32.ShellExecuteW(None, "open", target_str, None, None, 1)  # SW_SHOWNORMAL
        if res <= 32:
            os.startfile(target_str)  # type: ignore[attr-defined]
    except Exception:
        os.startfile(target_str)  # type: ignore[attr-defined]

    def _focus_explorer_window(folder_path: str) -> None:
        try:
            import ctypes

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            norm_target = os.path.normcase(os.path.normpath(folder_path))
            ps_cmd = (
                "$target = [System.IO.Path]::GetFullPath($args[0]).TrimEnd('\\').ToLowerInvariant(); "
                "$shell = New-Object -ComObject Shell.Application; "
                "for ($i = 0; $i -lt 15; $i++) { "
                "  foreach ($w in $shell.Windows()) { "
                "    try { "
                "      $p = $w.Document.Folder.Self.Path; "
                "      if ($p -and [System.IO.Path]::GetFullPath($p).TrimEnd('\\').ToLowerInvariant() -eq $target) { "
                "        Write-Output $w.HWND; exit 0 "
                "      } "
                "    } catch {} "
                "  } "
                "  Start-Sleep -Milliseconds 100 "
                "}"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd, norm_target],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            if not lines:
                return
            hwnd = int(lines[-1])
            if not hwnd:
                return
            fg_hwnd = user32.GetForegroundWindow()
            fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
            cur_tid = kernel32.GetCurrentThreadId()
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
            try:
                user32.ShowWindow(hwnd, 9 if user32.IsIconic(hwnd) else 5)
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    user32.AttachThreadInput(fg_tid, cur_tid, False)
        except Exception:
            pass

    threading.Thread(target=_focus_explorer_window, args=(target_str,), daemon=True).start()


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
    if payload.resolve_only:
        return {"opened": str(target)}
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    elif sys.platform == "win32":
        _open_folder_windows_foreground(target)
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
