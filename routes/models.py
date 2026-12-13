"""Settings and on-demand AI Model Manager routes."""
from __future__ import annotations

import json
import queue
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

import core.model_hub as hub
from core.model_hub import (
    HUMAN_MODEL_ID,
    PET_DETECTOR_ID,
    is_model_installed,
    pet_reid_id_for_variant,
)
from core.pet_engine import pet_engine
from core.storage import get_app_settings, get_person, update_app_settings
from routes.shared import (
    AppSettingsPayload,
    EnsureSelectionModelsPayload,
    ModelDownloadPayload,
)

router = APIRouter()


@router.get("/api/settings")
def api_get_settings() -> dict[str, Any]:
    return get_app_settings()


@router.put("/api/settings")
def api_update_settings(payload: AppSettingsPayload) -> dict[str, Any]:
    if payload.pet_reid_variant in ("base", "small"):
        target_id = pet_reid_id_for_variant(payload.pet_reid_variant)
        if not is_model_installed(target_id):
            raise HTTPException(
                status_code=400,
                detail="Ce modèle doit être téléchargé avant d'être activé.",
            )
    updated = update_app_settings(payload.model_dump(exclude_none=True))
    pet_engine.set_variant(updated.get("pet_reid_variant", "base"))
    return updated


@router.get("/api/models")
def api_list_models() -> dict[str, Any]:
    variant = get_app_settings().get("pet_reid_variant", "base")
    return hub.model_manager.get_models_status(active_pet_variant=variant)


@router.post("/api/models/download")
def api_download_models(payload: ModelDownloadPayload) -> dict[str, Any]:
    if not payload.model_ids:
        raise HTTPException(status_code=400, detail="Aucun modèle sélectionné.")
    return hub.model_manager.start_download(payload.model_ids)


@router.post("/api/models/ensure-for-selection")
def api_ensure_models_for_selection(payload: EnsureSelectionModelsPayload) -> dict[str, Any]:
    """Start background download ONLY for missing models needed by currently selected people/pets."""
    settings = get_app_settings()
    variant = settings.get("pet_reid_variant", "base")
    selected = [get_person(pid) for pid in payload.person_ids]
    valid_selected = [p for p in selected if p is not None]

    needed: list[str] = []
    if any(p.get("kind", "person") == "person" for p in valid_selected) and not is_model_installed(HUMAN_MODEL_ID):
        needed.append(HUMAN_MODEL_ID)
    if any(p.get("kind") == "pet" for p in valid_selected):
        reid_id = pet_reid_id_for_variant(variant)
        if not is_model_installed(PET_DETECTOR_ID):
            needed.append(PET_DETECTOR_ID)
        if not is_model_installed(reid_id):
            needed.append(reid_id)

    if not needed:
        return {"started": False, "already_installed": True, "missing": [], "auto_added": [], "task": None}

    res = hub.model_manager.start_download(needed)
    return {**res, "missing": needed}


@router.post("/api/models/download/{task_id}/cancel")
def api_cancel_model_download(task_id: str) -> dict[str, Any]:
    ok = hub.model_manager.cancel_download(task_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Téléchargement actif introuvable.")
    return {"cancelling": True}


@router.get("/api/models/stream/{task_id}")
def api_stream_model_download(task_id: str) -> StreamingResponse:
    task = hub.model_manager.get_task(task_id)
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


@router.delete("/api/models/{model_id}")
def api_delete_model(model_id: str) -> dict[str, Any]:
    try:
        res = hub.model_manager.delete_model(model_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Modèle inconnu.")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    cur_variant = get_app_settings().get("pet_reid_variant", "base")
    if model_id == pet_reid_id_for_variant(cur_variant):
        other_variant = "small" if cur_variant == "base" else "base"
        if is_model_installed(pet_reid_id_for_variant(other_variant)):
            cur_variant = update_app_settings({"pet_reid_variant": other_variant}).get("pet_reid_variant", other_variant)
            pet_engine.set_variant(cur_variant)
    return {**res, "models": hub.model_manager.get_models_status(active_pet_variant=cur_variant)}
