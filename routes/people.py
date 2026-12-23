"""People & Pets profiles, reference photo upload/sharing, and face/pet picker routes."""
from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from core.config import IMAGE_EXTS
from core.media_loader import MediaDecodeError, load_image_bgr_strict
from core.face_engine import (
    engine,
    load_person_ref_embeddings,
    resolve_person_references,
    save_person_ref_embeddings,
)
from core.model_hub import (
    HUMAN_MODEL_ID,
    PET_DETECTOR_ID,
    is_model_installed,
    pet_reid_id_for_variant,
)
from core.pet_engine import pet_engine, resolve_pet_references
from core.pipeline import backfill_entity_references
from core.storage import (
    add_person_photo_record,
    create_person,
    get_app_settings,
    get_person,
    get_person_dir,
    get_person_ref_cache_path,
    list_people,
    rename_people_group,
    remove_person_photo_record,
    restore_person,
    save_person_photos,
    trash_person,
    update_person,
)
from routes.shared import (
    EnsureSelectionModelsPayload,
    FaceSelectPayload,
    PeopleGroupPayload,
    PersonPayload,
    PersonUpdatePayload,
    render_face_crop,
    render_jpeg_thumbnail,
    safe_child_path,
)

router = APIRouter()


def required_models_for_kind(kind: str) -> list[str]:
    if kind == "pet":
        variant = get_app_settings().get("pet_reid_variant", "base")
        return [PET_DETECTOR_ID, pet_reid_id_for_variant(variant)]
    return [HUMAN_MODEL_ID]


def are_models_ready_for_kind(kind: str) -> bool:
    return all(is_model_installed(mid) for mid in required_models_for_kind(kind))


def ensure_person_refs_resolved(person_id: str) -> tuple[dict[str, Any], int]:
    """Backfill face/pet metadata & embeddings if models are installed, then run anchor resolution."""
    person = get_person(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found.")

    kind = person.get("kind", "person")
    pdir = get_person_dir(person_id)
    ref_cache = get_person_ref_cache_path(person_id)
    emb_map = load_person_ref_embeddings(ref_cache)
    photos = [dict(ph) for ph in person.get("photos", [])]
    dirty_embs = False

    active_names = {ph.get("filename") for ph in photos}
    for k in list(emb_map.keys()):
        if k not in active_names:
            emb_map.pop(k, None)
            dirty_embs = True

    models_ready = are_models_ready_for_kind(kind)
    for ph in photos:
        fname = ph.get("filename")
        if not fname:
            continue
        fpath = pdir / fname
        if not fpath.exists():
            continue
        needs_analyze = ph.get("pending_analysis") or "faces" not in ph or fname not in emb_map
        if needs_analyze and models_ready:
            if kind == "pet":
                pet_engine.set_variant(get_app_settings().get("pet_reid_variant", "base"))
                info = pet_engine.analyze_reference_pets(fpath)
            else:
                info = engine.analyze_reference_faces(fpath)
            ph["face_count"] = info["face_count"]
            ph["faces"] = info["faces"]
            ph["det_score"] = info["det_score"]
            ph.pop("pending_analysis", None)
            emb_map[fname] = info["embeddings"]
            dirty_embs = True

    if dirty_embs:
        save_person_ref_embeddings(ref_cache, emb_map)

    analyzable_photos = [ph for ph in photos if not ph.get("pending_analysis")]
    if kind == "pet":
        resolved_ready, auto_resolved = resolve_pet_references(analyzable_photos, emb_map)
    else:
        resolved_ready, auto_resolved = resolve_person_references(analyzable_photos, emb_map)

    resolved_map = {ph.get("filename"): ph for ph in resolved_ready}
    final_photos = [resolved_map.get(ph.get("filename"), ph) for ph in photos]
    updated = save_person_photos(person_id, final_photos)
    return updated or person, auto_resolved


def share_group_photos_with_other_people(source_person_id: str, added_filenames: list[str]) -> list[str]:
    """
    When a group photo (2+ faces) is uploaded to `source_person_id`, check if any other
    known person (who already has reliable anchor embeddings) appears in that photo.
    """
    if not added_filenames:
        return []
    src_person = get_person(source_person_id)
    if not src_person:
        return []
    src_dir = get_person_dir(source_person_id)
    src_emb_map = load_person_ref_embeddings(get_person_ref_cache_path(source_person_id))
    src_photos_map = {ph.get("filename"): ph for ph in src_person.get("photos", [])}

    src_kind = src_person.get("kind", "person")
    all_people = [
        p for p in list_people()
        if p["id"] != source_person_id and p.get("kind", "person") == src_kind
    ]
    if not all_people:
        return []

    shared_names: list[str] = []
    for fname in added_filenames:
        src_rec = src_photos_map.get(fname)
        if not src_rec or int(src_rec.get("face_count", 0)) < 2:
            continue
        embs = src_emb_map.get(fname)
        if embs is None or embs.shape[0] < 2:
            continue
        src_path = src_dir / fname
        if not src_path.exists():
            continue
        src_bytes = src_path.read_bytes()
        src_size = len(src_bytes)
        src_hash = hashlib.sha1(src_bytes).hexdigest()

        for other in all_people:
            other_id = other["id"]
            other_dir = get_person_dir(other_id)
            other_cache = get_person_ref_cache_path(other_id)
            other_emb_map = load_person_ref_embeddings(other_cache)

            anchors: list[np.ndarray] = []
            for oph in other.get("photos", []):
                mode = oph.get("selection_mode")
                sel = oph.get("selected_face_idx")
                o_embs = other_emb_map.get(oph.get("filename", ""))
                if mode in ("auto_solo", "manual", "auto_anchor") and sel is not None and o_embs is not None:
                    sel_i = int(sel)
                    if 0 <= sel_i < o_embs.shape[0]:
                        anchors.append(np.asarray(o_embs[sel_i], dtype=np.float32))
            if not anchors:
                continue

            already_has = any(
                p.is_file() and p.stat().st_size == src_size and hashlib.sha1(p.read_bytes()).hexdigest() == src_hash
                for p in other_dir.iterdir()
            )
            if already_has:
                continue

            anchor_mat = np.stack(anchors, axis=0)
            sims = embs @ anchor_mat.T
            best_per_face = np.max(sims, axis=1)
            order = np.argsort(-best_per_face)
            best_idx = int(order[0])
            best_score = float(best_per_face[best_idx])
            second_score = float(best_per_face[int(order[1])]) if len(order) > 1 else -1.0

            if best_score < 0.34:
                continue

            is_sure = best_score >= 0.44 and (best_score - second_score) >= 0.08
            ext = Path(fname).suffix.lower() or ".jpg"
            shared_fname = f"shared_{uuid.uuid4().hex[:8]}{ext}"
            (other_dir / shared_fname).write_bytes(src_bytes)
            other_emb_map[shared_fname] = embs
            save_person_ref_embeddings(other_cache, other_emb_map)

            faces_meta = src_rec.get("faces") or []
            det_score = faces_meta[best_idx].get("det_score", 0.0) if best_idx < len(faces_meta) else 0.0
            new_rec = {
                "filename": shared_fname,
                "face_count": int(src_rec.get("face_count", len(faces_meta))),
                "faces": faces_meta,
                "selected_face_idx": best_idx if is_sure else None,
                "suggested_face_idx": None if is_sure else best_idx,
                "selection_mode": "auto_anchor" if is_sure else "auto_common",
                "selection_confidence": round(best_score, 4),
                "det_score": det_score,
                "valid": is_sure,
                "needs_confirmation": not is_sure,
            }
            add_person_photo_record(other_id, new_rec)
            if other["name"] not in shared_names:
                shared_names.append(other["name"])

    return shared_names


@router.get("/api/people")
def api_list_people() -> list[dict[str, Any]]:
    return list_people()


@router.post("/api/people")
def api_create_person(payload: PersonPayload) -> dict[str, Any]:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Le nom est requis.")
    return create_person(
        name,
        kind=payload.kind,
        owner_person_ids=payload.owner_person_ids,
        use_collar_cue=payload.use_collar_cue,
        groups=payload.groups,
        event_id=payload.event_id,
    )


@router.post("/api/people-groups/rename")
def api_rename_people_group(payload: PeopleGroupPayload) -> dict[str, Any]:
    """Rename a group everywhere. An existing name merges both groups."""
    if not payload.new_name.strip():
        raise HTTPException(status_code=400, detail="Le nom est requis.")
    if not rename_people_group(payload.name, payload.new_name):
        raise HTTPException(status_code=404, detail="Groupe introuvable.")
    return {"people": list_people()}


@router.post("/api/people-groups/delete")
def api_delete_people_group(payload: PeopleGroupPayload) -> dict[str, Any]:
    """Remove a group from everyone. The people themselves are kept."""
    if not rename_people_group(payload.name, None):
        raise HTTPException(status_code=404, detail="Groupe introuvable.")
    return {"people": list_people()}


@router.put("/api/people/{person_id}")
def api_update_person(person_id: str, payload: PersonUpdatePayload) -> dict[str, Any]:
    updated = update_person(
        person_id,
        payload.name,
        kind=payload.kind,
        owner_person_ids=payload.owner_person_ids,
        use_collar_cue=payload.use_collar_cue,
        favorite=payload.favorite,
        groups=payload.groups,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Personne introuvable.")
    return updated


@router.post("/api/people/analyze-pending")
def api_analyze_pending_people(payload: EnsureSelectionModelsPayload | None = None) -> dict[str, Any]:
    """Analyze pending_analysis photos for ready models (never forces a download on unselected people)."""
    target_ids = set(payload.person_ids) if (payload and payload.person_ids) else None
    updated_people: list[dict[str, Any]] = []
    for p in list_people():
        if target_ids is not None and p["id"] not in target_ids:
            continue
        if are_models_ready_for_kind(p.get("kind", "person")):
            updated_people.append(backfill_entity_references(p))
    return {"people": list_people(), "updated_count": len(updated_people)}


@router.delete("/api/people/{person_id}")
def api_delete_person(person_id: str) -> dict[str, Any]:
    info = trash_person(person_id)
    if not info:
        raise HTTPException(status_code=404, detail="Personne introuvable.")
    return {"deleted": True, "id": info["id"], "name": info["name"]}


@router.post("/api/people/{person_id}/restore")
def api_restore_person(person_id: str) -> dict[str, Any]:
    restored = restore_person(person_id)
    if not restored:
        raise HTTPException(status_code=404, detail="Personne introuvable dans la corbeille.")
    return {"restored": True, "person": restored}


@router.post("/api/people/{person_id}/photos")
async def api_upload_person_photos(
    person_id: str,
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    person = get_person(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found.")

    pdir = get_person_dir(person_id)
    ref_cache = get_person_ref_cache_path(person_id)
    emb_map = load_person_ref_embeddings(ref_cache)
    added_names: list[str] = []
    decode_errors: list[dict[str, str]] = []

    kind = person.get("kind", "person")
    models_ready = are_models_ready_for_kind(kind)
    if kind == "pet" and models_ready:
        pet_engine.set_variant(get_app_settings().get("pet_reid_variant", "base"))

    existing_hashes = {
        hashlib.sha1(p.read_bytes()).hexdigest()
        for p in pdir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    }

    for upload in files:
        orig_name = upload.filename or "ref.jpg"
        ext = Path(orig_name).suffix.lower()
        if ext not in IMAGE_EXTS:
            continue
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(orig_name).stem).strip("_")[:32] or "ref"
        filename = f"{safe_stem}_{uuid.uuid4().hex[:8]}{ext}"
        dest = pdir / filename
        content = await upload.read()
        if not content:
            continue
        sha = hashlib.sha1(content).hexdigest()
        if sha in existing_hashes:
            continue
        existing_hashes.add(sha)
        dest.write_bytes(content)

        # Validate image readability immediately so corrupted/unsupported HEIC/AVIF files return an explicit error
        try:
            load_image_bgr_strict(dest)
        except MediaDecodeError as exc:
            dest.unlink(missing_ok=True)
            existing_hashes.discard(sha)
            decode_errors.append({"filename": orig_name, "code": exc.code, "detail": exc.detail})
            continue

        if not models_ready:
            record = {
                "filename": filename,
                "face_count": 0,
                "faces": [],
                "selected_face_idx": None,
                "suggested_face_idx": None,
                "selection_mode": "pending_model",
                "selection_confidence": None,
                "det_score": 0.0,
                "valid": False,
                "needs_confirmation": False,
                "pending_analysis": True,
            }
        else:
            info = (
                pet_engine.analyze_reference_pets(dest)
                if kind == "pet"
                else engine.analyze_reference_faces(dest)
            )
            emb_map[filename] = info["embeddings"]
            record = {
                "filename": filename,
                "face_count": info["face_count"],
                "faces": info["faces"],
                "selected_face_idx": 0 if info["face_count"] == 1 else None,
                "suggested_face_idx": None,
                "selection_mode": "auto_solo" if info["face_count"] == 1 else ("no_face" if info["face_count"] == 0 else "ambiguous"),
                "selection_confidence": None,
                "det_score": info["det_score"],
                "valid": info["face_count"] == 1,
                "needs_confirmation": info["face_count"] >= 2,
            }
        add_person_photo_record(person_id, record)
        added_names.append(filename)

    save_person_ref_embeddings(ref_cache, emb_map)
    updated, auto_resolved = ensure_person_refs_resolved(person_id)
    shared_to = share_group_photos_with_other_people(person_id, added_names) if models_ready else []
    added_records = [ph for ph in updated.get("photos", []) if ph.get("filename") in set(added_names)]
    return {
        "person": updated,
        "added": added_records,
        "auto_resolved": auto_resolved,
        "shared_to": shared_to,
        "models_pending": not models_ready,
        "decode_errors": decode_errors,
    }


@router.delete("/api/people/{person_id}/photos/{filename}")
def api_delete_person_photo(person_id: str, filename: str) -> dict[str, Any]:
    safe_child_path(get_person_dir(person_id), filename)
    updated = remove_person_photo_record(person_id, filename)
    if not updated:
        raise HTTPException(status_code=404, detail="Person not found.")
    ref_cache = get_person_ref_cache_path(person_id)
    emb_map = load_person_ref_embeddings(ref_cache)
    if filename in emb_map:
        emb_map.pop(filename, None)
        save_person_ref_embeddings(ref_cache, emb_map)
    updated, _ = ensure_person_refs_resolved(person_id)
    return updated


@router.get("/api/people/{person_id}/photos/{filename}")
def api_serve_person_photo(person_id: str, filename: str, full: bool = False) -> Response:
    target = safe_child_path(get_person_dir(person_id), filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Photo not found.")
    data = render_jpeg_thumbnail(target, max_side=1400, quality=90) if full else render_jpeg_thumbnail(target, max_side=360, quality=84)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


@router.get("/api/people/{person_id}/photos/{filename}/faces")
def api_get_person_photo_faces(person_id: str, filename: str) -> dict[str, Any]:
    safe_child_path(get_person_dir(person_id), filename)
    updated, auto_resolved = ensure_person_refs_resolved(person_id)
    photo = next((ph for ph in updated.get("photos", []) if ph.get("filename") == filename), None)
    if not photo:
        raise HTTPException(status_code=404, detail="Photo not found.")
    return {"photo": photo, "person": updated, "auto_resolved": auto_resolved}


@router.get("/api/people/{person_id}/photos/{filename}/face-crop")
def api_serve_person_face_crop(
    person_id: str,
    filename: str,
    face_idx: int | None = Query(None),
) -> Response:
    target = safe_child_path(get_person_dir(person_id), filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Photo not found.")
    person = get_person(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found.")
    photo = next((ph for ph in person.get("photos", []) if ph.get("filename") == filename), None)
    if not photo:
        raise HTTPException(status_code=404, detail="Photo not found.")
    if "faces" not in photo:
        person, _ = ensure_person_refs_resolved(person_id)
        photo = next((ph for ph in person.get("photos", []) if ph.get("filename") == filename), photo)

    faces = photo.get("faces") or []
    idx = face_idx
    if idx is None:
        idx = photo.get("selected_face_idx")
    if idx is None:
        idx = photo.get("suggested_face_idx")
    if idx is None or idx < 0 or idx >= len(faces):
        raise HTTPException(status_code=404, detail="Face not found.")

    bbox_norm = faces[idx].get("bbox_norm")
    if not bbox_norm or len(bbox_norm) != 4:
        raise HTTPException(status_code=404, detail="Face bounding box unavailable.")
    data = render_face_crop(target, bbox_norm, size=160)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


@router.put("/api/people/{person_id}/photos/{filename}/face")
def api_select_person_photo_face(
    person_id: str,
    filename: str,
    payload: FaceSelectPayload,
) -> dict[str, Any]:
    safe_child_path(get_person_dir(person_id), filename)
    person, _ = ensure_person_refs_resolved(person_id)
    photos = [dict(ph) for ph in person.get("photos", [])]
    target_ph = next((ph for ph in photos if ph.get("filename") == filename), None)
    if not target_ph:
        raise HTTPException(status_code=404, detail="Photo not found.")

    prev_auto_valid = sum(
        1 for ph in photos if ph.get("filename") != filename and ph.get("selection_mode") == "auto_anchor" and ph.get("valid")
    )

    if payload.face_idx is None:
        target_ph["selected_face_idx"] = None
        target_ph["suggested_face_idx"] = None
        target_ph["selection_mode"] = "ignored"
        target_ph["valid"] = False
        target_ph["needs_confirmation"] = False
    else:
        face_count = int(target_ph.get("face_count", len(target_ph.get("faces") or [])))
        if payload.face_idx < 0 or payload.face_idx >= face_count:
            raise HTTPException(status_code=400, detail="Invalid face index.")
        target_ph["selected_face_idx"] = payload.face_idx
        target_ph["suggested_face_idx"] = None
        target_ph["selection_mode"] = "manual"
        target_ph["selection_confidence"] = 1.0
        target_ph["valid"] = True
        target_ph["needs_confirmation"] = False

    save_person_photos(person_id, photos)
    updated, _ = ensure_person_refs_resolved(person_id)
    new_auto_valid = sum(
        1 for ph in updated.get("photos", []) if ph.get("filename") != filename and ph.get("selection_mode") == "auto_anchor" and ph.get("valid")
    )
    newly_auto_resolved = max(0, new_auto_valid - prev_auto_valid)
    return {"person": updated, "auto_resolved": newly_auto_resolved}
