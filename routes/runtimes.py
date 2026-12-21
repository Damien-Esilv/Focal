"""On-demand Hardware Runtime Pack routes (scan, download SSE, activate, reset, delete)."""
from __future__ import annotations

import json
import queue
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from core.face_engine import engine
from core.runtime_hub import runtime_manager
from core.storage import get_app_settings, update_app_settings
from routes.shared import (
    RuntimeDownloadPayload,
    RuntimePromptStatePayload,
    RuntimeScanPayload,
)

router = APIRouter()


@router.get("/api/runtimes")
def api_get_runtimes() -> dict[str, Any]:
    return runtime_manager.get_status(
        active_provider=engine.active_provider,
        settings=get_app_settings(),
    )


@router.post("/api/runtimes/scan")
def api_scan_runtimes(payload: RuntimeScanPayload | None = None) -> dict[str, Any]:
    mark_completed = True if payload is None else bool(payload.mark_completed)
    if mark_completed:
        settings = update_app_settings({"runtime_scan_completed": True})
    else:
        settings = get_app_settings()
    return runtime_manager.get_status(
        active_provider=engine.active_provider,
        settings=settings,
        force_rescan=True,
    )


@router.post("/api/runtimes/prompt-state")
def api_runtime_prompt_state(payload: RuntimePromptStatePayload) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if payload.dismissed is not None:
        updates["runtime_prompt_dismissed"] = bool(payload.dismissed)
    if payload.scan_completed is not None:
        updates["runtime_scan_completed"] = bool(payload.scan_completed)
    settings = update_app_settings(updates) if updates else get_app_settings()
    return runtime_manager.get_status(
        active_provider=engine.active_provider,
        settings=settings,
    )


@router.post("/api/runtimes/download")
def api_download_runtime(payload: RuntimeDownloadPayload) -> dict[str, Any]:
    try:
        return runtime_manager.start_download(payload.pack_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/runtimes/download/{task_id}/cancel")
def api_cancel_runtime_download(task_id: str) -> dict[str, Any]:
    ok = runtime_manager.cancel_download(task_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Téléchargement actif introuvable.")
    return {"cancelling": True}


@router.get("/api/runtimes/stream/{task_id}")
def api_stream_runtime_download(task_id: str) -> StreamingResponse:
    task = runtime_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Téléchargement introuvable.")

    def event_generator():
        q = task.subscribe()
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
            task.unsubscribe(q)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/api/runtimes/{pack_id}/activate")
def api_activate_runtime(pack_id: str) -> dict[str, Any]:
    try:
        res = runtime_manager.activate_pack(pack_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        **res,
        "runtimes": runtime_manager.get_status(
            active_provider=engine.active_provider,
            settings=get_app_settings(),
        ),
    }


@router.post("/api/runtimes/reset")
def api_reset_runtime() -> dict[str, Any]:
    res = runtime_manager.reset_to_builtin()
    return {
        **res,
        "runtimes": runtime_manager.get_status(
            active_provider=engine.active_provider,
            settings=get_app_settings(),
        ),
    }


@router.delete("/api/runtimes/{pack_id}")
def api_delete_runtime(pack_id: str) -> dict[str, Any]:
    try:
        res = runtime_manager.delete_pack(pack_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {
        **res,
        "runtimes": runtime_manager.get_status(
            active_provider=engine.active_provider,
            settings=get_app_settings(),
        ),
    }
