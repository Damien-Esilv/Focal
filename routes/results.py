"""Results, previews, ZIP downloads, reference promotion, and EXIF tag routes."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shutil
import threading
import urllib.parse
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image, ImageOps

from core.clustering import cluster_unknown_faces
from core.config import IMAGE_EXTS
from core.face_engine import engine, load_person_ref_embeddings, save_person_ref_embeddings
from core.geo_exif import (
    _extract_datetime_from_exif,
    dms_rational_to_decimal,
    extract_camera_model,
    read_jpeg_exif_tags,
    write_jpeg_exif_tags,
)
from core.media_loader import open_pil_image
from core.pet_engine import pet_engine
from core.pipeline import export_single_photo
from core.storage import (
    create_person,
    get_app_settings,
    get_event,
    get_event_cache_stats,
    get_event_embeddings_path,
    get_person,
    get_person_dir,
    get_person_ref_cache_path,
    list_people,
    load_event_results,
    sanitize_folder_name,
    save_event_results,
    save_person_photos,
    update_event,
)
from routes.people import ensure_person_refs_resolved
from routes.shared import (
    AddToDbPayload,
    ApplyTagsPayload,
    SeenPayload,
    render_cluster_avatar_cached,
    render_full_jpeg,
    render_jpeg_thumbnail,
    resolve_event_photo_path,
    safe_child_path,
)

router = APIRouter()


@router.get("/api/events/{event_id}/results")
def api_get_results(event_id: str) -> dict[str, Any]:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    return {
        "results": load_event_results(event_id),
        "cache_stats": get_event_cache_stats(event_id),
    }


@router.get("/api/events/{event_id}/results/zip")
def api_download_results_zip(event_id: str, person_id: str = Query("all")) -> Response:
    ev = get_event(event_id)
    results = load_event_results(event_id)
    if not ev or not results:
        raise HTTPException(status_code=404, detail="Aucun résultat disponible.")

    people_map = results.get("people") or {}
    files_to_pack: list[tuple[str, Path]] = []
    seen_filenames: set[str] = set()

    if person_id == "all":
        entries = list(people_map.values())
        scope_label = "All"
    else:
        entry = people_map.get(person_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Personne introuvable dans les résultats.")
        entries = [entry]
        scope_label = entry.get("person_name") or "Person"

    for entry in entries:
        folder_str = entry.get("folder_path") or ""
        out_dir = Path(folder_str).expanduser() if folder_str else None
        for m in entry.get("matches") or []:
            fname = m.get("filename")
            if not fname or fname in seen_filenames:
                continue
            cand = resolve_event_photo_path(ev, fname, out_dir=out_dir)
            if cand is not None:
                seen_filenames.add(fname)
                files_to_pack.append((fname, cand))

    if not files_to_pack:
        raise HTTPException(status_code=404, detail="Aucune photo à exporter.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for arcname, fpath in files_to_pack:
            zf.write(fpath, arcname=arcname)
    buf.seek(0)

    ev_safe = sanitize_folder_name(ev.get("name") or "Focal", fallback="Focal").replace(" ", "_")
    scope_safe = sanitize_folder_name(scope_label, fallback="Photos").replace(" ", "_")
    zip_name = f"{ev_safe}_{scope_safe}.zip"
    encoded_name = urllib.parse.quote(zip_name)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=\"{zip_name.encode('ascii', 'ignore').decode() or 'focal_photos.zip'}\"; filename*=UTF-8''{encoded_name}",
            "Cache-Control": "no-store",
        },
    )


_BROWSER_NATIVE_MIMES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


@router.get("/api/events/{event_id}/preview/{filename}")
def api_event_preview(event_id: str, filename: str, full: bool = False) -> Response:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    target = resolve_event_photo_path(
        ev,
        filename,
        include_all_output_dirs=True,
        prefer_source_folder=(ev.get("source_type") == "folder"),
    )
    if not target or not target.exists():
        raise HTTPException(status_code=404, detail="Photo introuvable dans le cache ou le dossier de sortie.")
    if full:
        native_mime = _BROWSER_NATIVE_MIMES.get(target.suffix.lower())
        if native_mime:
            return FileResponse(target, media_type=native_mime, headers={"Cache-Control": "private, max-age=600"})
        data = render_full_jpeg(target, quality=95)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})
    data = render_jpeg_thumbnail(target, max_side=640, quality=82)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})


def _rmdir_if_empty_or_dsstore(directory: Path) -> bool:
    """Remove a directory only when empty (ignoring macOS .DS_Store metadata)."""
    if not directory.exists() or not directory.is_dir():
        return False
    children = list(directory.iterdir())
    if all(c.is_file() and c.name == ".DS_Store" for c in children):
        for c in children:
            c.unlink(missing_ok=True)
    if not any(directory.iterdir()):
        directory.rmdir()
        return True
    return False


def _set_removed(results: dict[str, Any], person_id: str, filename: str, row: dict[str, Any] | None) -> dict[str, Any] | None:
    """Remember a match the user took out (row), or forget it (None). Returns the one remembered so far."""
    removed = results.setdefault("review", {}).setdefault("removed", {})
    rows = removed.get(person_id) or []
    known = next((m for m in rows if m.get("filename") == filename), None)
    removed[person_id] = [m for m in rows if m is not known] + ([row] if row else [])
    return known


@router.delete("/api/events/{event_id}/matches/{person_id}/{filename}")
def api_remove_match(event_id: str, person_id: str, filename: str) -> dict[str, Any]:
    results = load_event_results(event_id)
    if not results:
        raise HTTPException(status_code=404, detail="Aucun résultat enregistré.")
    p_entry = (results.get("people") or {}).get(person_id)
    if not p_entry:
        raise HTTPException(status_code=404, detail="Personne introuvable dans les résultats.")

    folder_str = (p_entry.get("folder_path") or "").strip()
    folder = Path(folder_str).expanduser() if folder_str else None
    if folder and folder.exists() and folder.is_dir():
        target = safe_child_path(folder, filename)
        if target.exists() and target.is_file():
            target.unlink(missing_ok=True)

    row = next((m for m in p_entry.get("matches", []) if m.get("filename") == filename), None)
    if row:
        _set_removed(results, person_id, filename, row)
    p_entry["matches"] = [m for m in p_entry.get("matches", []) if m.get("filename") != filename]
    p_entry["exported_filenames"] = [f for f in p_entry.get("exported_filenames", []) if f != filename]

    if not p_entry["matches"]:
        if folder:
            _rmdir_if_empty_or_dsstore(folder)
        p_entry["folder_path"] = ""

    event_folder_str = (results.get("event_folder") or "").strip()
    if event_folder_str and all(not (e.get("matches") or []) for e in (results.get("people") or {}).values()):
        _rmdir_if_empty_or_dsstore(Path(event_folder_str).expanduser())

    save_event_results(event_id, results)
    _invalidate_event_cluster_cache(event_id)
    return {"removed": True, "results": results}


@router.post("/api/events/{event_id}/matches/{person_id}/{filename}/restore")
def api_restore_match(event_id: str, person_id: str, filename: str) -> dict[str, Any]:
    """Undo a removal. Without the original at hand (cache cleared), the next search brings the photo back."""
    ev = get_event(event_id)
    results = load_event_results(event_id)
    if not ev or not results:
        raise HTTPException(status_code=404, detail="Aucun résultat enregistré.")
    row = _set_removed(results, person_id, filename, None)
    if not row:
        raise HTTPException(status_code=404, detail="Cette photo n'a pas été retirée.")

    p_entry = (results.get("people") or {}).get(person_id)
    src = resolve_event_photo_path(ev, filename)
    restored = bool(p_entry and src and results.get("event_folder"))
    if restored:
        folder = Path(
            p_entry.get("folder_path")
            or Path(results["event_folder"]) / sanitize_folder_name(p_entry["person_name"], fallback="Personne")
        ).expanduser()
        dst = safe_child_path(folder, filename)
        if not dst.exists():
            export_single_photo(ev, src, dst)
        p_entry["folder_path"] = str(folder)
        p_entry.setdefault("matches", []).append({**row, "output_path": str(dst)})
        p_entry.setdefault("exported_filenames", []).append(filename)

    save_event_results(event_id, results)
    _invalidate_event_cluster_cache(event_id)
    return {"restored": restored, "results": results}


@router.post("/api/events/{event_id}/results/seen")
def api_mark_results_seen(event_id: str, payload: SeenPayload) -> dict[str, Any]:
    """The user went through the new photos of one person, or of everyone."""
    results = load_event_results(event_id)
    if not results:
        raise HTTPException(status_code=404, detail="Aucun résultat enregistré.")
    for pid, entry in (results.get("people") or {}).items():
        if payload.person_id in ("all", pid):
            for m in entry.get("matches") or []:
                m.pop("is_new", None)
    save_event_results(event_id, results)
    return {"results": results}


def _match_face_idx_by_bbox(faces_meta: list[dict[str, Any]], target_bbox: list[float] | None) -> int | None:
    if not faces_meta or not isinstance(target_bbox, list) or len(target_bbox) != 4:
        return 0 if len(faces_meta) == 1 else None
    tx1, ty1, tx2, ty2 = [float(v) for v in target_bbox]
    tcx, tcy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
    best_idx: int | None = None
    best_score = -1.0
    for f in faces_meta:
        fb = f.get("bbox_norm")
        if not isinstance(fb, list) or len(fb) != 4:
            continue
        fx1, fy1, fx2, fy2 = [float(v) for v in fb]
        ix1, iy1 = max(tx1, fx1), max(ty1, fy1)
        ix2, iy2 = min(tx2, fx2), min(ty2, fy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_t = max(1e-6, (tx2 - tx1) * (ty2 - ty1))
        area_f = max(1e-6, (fx2 - fx1) * (fy2 - fy1))
        iou = inter / max(1e-6, area_t + area_f - inter)
        dist = ((tcx - (fx1 + fx2) * 0.5) ** 2 + (tcy - (fy1 + fy2) * 0.5) ** 2) ** 0.5
        rank = iou - dist * 0.25
        if rank > best_score:
            best_score = rank
            best_idx = int(f["idx"])
    return best_idx if best_score > 0.05 else (0 if len(faces_meta) == 1 else None)


def _extract_cached_ref_info(
    index_data: dict[str, Any] | None,
    file_lookup: dict[str, int],
    fname: str,
    kind: str,
) -> dict[str, Any] | None:
    """Extract cached face/pet detections & embeddings from event index without running inference."""
    if not index_data or fname not in file_lookup:
        return None
    fidx = file_lookup[fname]
    if kind == "pet":
        if "pet_file_indices" not in index_data or "pet_embeddings" not in index_data or "pet_bboxes_norm" not in index_data:
            return None
        mask = np.where(index_data["pet_file_indices"] == fidx)[0]
        if len(mask) == 0:
            return {"face_count": 0, "faces": [], "embeddings": np.zeros((0, 512), dtype=np.float32), "det_score": 0.0}
        bboxes = index_data["pet_bboxes"]
        bboxes_norm = index_data["pet_bboxes_norm"]
        scores = index_data["pet_scores"]
        embs = index_data["pet_embeddings"]
        collar_hists = index_data.get("pet_collar_hists")
        collar_strengths = index_data.get("pet_collar_strengths")
        faces: list[dict[str, Any]] = []
        for idx_out, pos in enumerate(mask):
            item: dict[str, Any] = {
                "idx": idx_out,
                "bbox": [round(float(v), 2) for v in bboxes[pos].tolist()],
                "bbox_norm": [round(float(v), 5) for v in bboxes_norm[pos].tolist()],
                "det_score": round(float(scores[pos]), 4),
            }
            if collar_hists is not None and pos < len(collar_hists):
                item["collar_hist"] = [round(float(v), 5) for v in collar_hists[pos].tolist()]
            if collar_strengths is not None and pos < len(collar_strengths):
                item["collar_strength"] = round(float(collar_strengths[pos]), 4)
            faces.append(item)
        return {
            "face_count": len(faces),
            "faces": faces,
            "embeddings": np.asarray(embs[mask], dtype=np.float32),
            "det_score": max((f["det_score"] for f in faces), default=0.0),
        }

    if "face_bboxes_norm" not in index_data:
        return None
    norm_arr = index_data["face_bboxes_norm"]
    if norm_arr.shape[0] != index_data["face_bboxes"].shape[0]:
        return None
    mask = np.where(index_data["face_file_indices"] == fidx)[0]
    if len(mask) == 0:
        return {"face_count": 0, "faces": [], "embeddings": np.zeros((0, 512), dtype=np.float32), "det_score": 0.0}
    bboxes = index_data["face_bboxes"]
    scores = index_data["face_scores"]
    embs = index_data["face_embeddings"]
    faces = []
    for idx_out, pos in enumerate(mask):
        nb = norm_arr[pos].tolist()
        if sum(abs(float(v)) for v in nb) == 0.0:
            return None
        faces.append(
            {
                "idx": idx_out,
                "bbox": [round(float(v), 2) for v in bboxes[pos].tolist()],
                "bbox_norm": [round(float(v), 5) for v in nb],
                "det_score": round(float(scores[pos]), 4),
            }
        )
    return {
        "face_count": len(faces),
        "faces": faces,
        "embeddings": np.asarray(embs[mask], dtype=np.float32),
        "det_score": max((f["det_score"] for f in faces), default=0.0),
    }


_DB_REF_STEM_RE = re.compile(r"^db_(.+)_[0-9a-f]{8}$", re.I)


def _image_pixel_fingerprint(raw_bytes: bytes) -> str | None:
    """Compute a fast EXIF-independent dimension + 32x32 RGB fingerprint to detect duplicates across EXIF rewrites."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            thumb = img.convert("RGB").resize((32, 32))
            return f"{w}x{h}:{hashlib.sha1(thumb.tobytes()).hexdigest()}"
    except Exception:
        return None


def _norm_ref_stem(filename: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_")[:32].lower()


@router.post("/api/events/{event_id}/results/add-to-db")
def api_add_results_to_db(event_id: str, payload: AddToDbPayload) -> dict[str, Any]:
    ev = get_event(event_id)
    results = load_event_results(event_id)
    if not ev or not results:
        raise HTTPException(status_code=404, detail="Aucun résultat disponible.")

    people_map = results.get("people") or {}
    if payload.person_id == "all":
        entries = list(people_map.values())
    else:
        entry = people_map.get(payload.person_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Personne introuvable dans les résultats.")
        entries = [entry]

    wanted_files = set(payload.filenames) if payload.filenames else None
    index_data = engine.load_index(get_event_embeddings_path(event_id))
    file_lookup = (
        {name: idx for idx, name in enumerate(index_data.get("indexed_files") or [])}
        if index_data
        else {}
    )

    added_count = 0
    skipped_count = 0
    updated_person_ids: list[str] = []

    for entry in entries:
        pid = entry.get("person_id")
        person_rec = get_person(pid) if pid else None
        if not pid or not person_rec:
            continue
        kind = person_rec.get("kind", "person")
        pdir = get_person_dir(pid)
        ref_cache = get_person_ref_cache_path(pid)
        emb_map = load_person_ref_embeddings(ref_cache)
        existing_hashes: set[str] = set()
        existing_fingerprints: set[str] = set()
        existing_source_stems: set[str] = set()
        for ph in person_rec.get("photos") or []:
            src_name = ph.get("source_filename")
            if src_name:
                existing_source_stems.add(_norm_ref_stem(str(src_name)))
            ph_name = str(ph.get("filename") or "")
            m_stem = _DB_REF_STEM_RE.match(Path(ph_name).stem)
            if m_stem:
                existing_source_stems.add(m_stem.group(1).lower())
        for p in pdir.iterdir():
            if p.is_file() and not p.name.startswith("."):
                try:
                    p_bytes = p.read_bytes()
                    existing_hashes.add(hashlib.sha1(p_bytes).hexdigest())
                    fp = _image_pixel_fingerprint(p_bytes)
                    if fp:
                        existing_fingerprints.add(fp)
                except OSError:
                    pass

        folder_str = entry.get("folder_path") or ""
        out_dir = Path(folder_str).expanduser() if folder_str else None
        new_records: list[dict[str, Any]] = []
        needs_anchor_resolve = False

        for m in entry.get("matches") or []:
            fname = m.get("filename")
            if not fname or (wanted_files is not None and fname not in wanted_files):
                continue
            cand = resolve_event_photo_path(ev, fname, out_dir=out_dir)
            if cand is None:
                continue

            raw_bytes = cand.read_bytes()
            sha = hashlib.sha1(raw_bytes).hexdigest()
            fp = _image_pixel_fingerprint(raw_bytes)
            norm_stem = _norm_ref_stem(fname)
            if (
                sha in existing_hashes
                or (fp is not None and fp in existing_fingerprints)
                or (norm_stem and norm_stem in existing_source_stems)
            ):
                skipped_count += 1
                continue

            ext = Path(fname).suffix.lower()
            if ext not in IMAGE_EXTS:
                ext = ".jpg"
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(fname).stem).strip("_")[:32] or "res"
            new_fname = f"db_{stem}_{uuid.uuid4().hex[:8]}{ext}"
            dest = pdir / new_fname
            dest.write_bytes(raw_bytes)
            existing_hashes.add(sha)
            if fp:
                existing_fingerprints.add(fp)
            if norm_stem:
                existing_source_stems.add(norm_stem)

            info = _extract_cached_ref_info(index_data, file_lookup, fname, kind)
            if info is None:
                if kind == "pet":
                    pet_engine.set_variant(get_app_settings().get("pet_reid_variant", "base"))
                    info = pet_engine.analyze_reference_pets(dest)
                else:
                    info = engine.analyze_reference_faces(dest)

            emb_map[new_fname] = info["embeddings"]
            sel_idx = _match_face_idx_by_bbox(info["faces"], m.get("bbox_norm"))
            mode = (
                "auto_solo"
                if info["face_count"] == 1
                else ("manual" if sel_idx is not None else ("no_face" if info["face_count"] == 0 else "ambiguous"))
            )
            if mode == "ambiguous":
                needs_anchor_resolve = True
            det_score = (
                info["faces"][sel_idx].get("det_score", info["det_score"])
                if sel_idx is not None and sel_idx < len(info["faces"])
                else info["det_score"]
            )
            new_records.append(
                {
                    "filename": new_fname,
                    "source_filename": fname,
                    "face_count": info["face_count"],
                    "faces": info["faces"],
                    "selected_face_idx": sel_idx,
                    "suggested_face_idx": None,
                    "selection_mode": mode,
                    "selection_confidence": round(float(m.get("score", 0.0)), 4) if sel_idx is not None else None,
                    "det_score": det_score,
                    "valid": sel_idx is not None,
                    "needs_confirmation": info["face_count"] >= 2 and sel_idx is None,
                }
            )
            added_count += 1

        if new_records:
            existing_photos = list(person_rec.get("photos") or [])
            save_person_photos(pid, existing_photos + new_records)
            save_person_ref_embeddings(ref_cache, emb_map)
            if needs_anchor_resolve:
                ensure_person_refs_resolved(pid)
            updated_person_ids.append(pid)

    return {
        "added": added_count,
        "skipped": skipped_count,
        "updated_person_ids": updated_person_ids,
        "people": list_people(),
    }


@router.post("/api/events/{event_id}/results/apply-tags")
def api_apply_result_tags(event_id: str, payload: ApplyTagsPayload) -> dict[str, Any]:
    ev = get_event(event_id)
    results = load_event_results(event_id)
    if not ev or not results:
        raise HTTPException(status_code=404, detail="Aucun résultat disponible.")

    people_map = results.get("people") or {}
    if payload.person_id == "all":
        entries = list(people_map.values())
    else:
        entry = people_map.get(payload.person_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Personne introuvable dans les résultats.")
        entries = [entry]

    file_subjects: dict[str, list[tuple[str, str]]] = {}
    for e in people_map.values():
        p_rec = get_person(e.get("person_id", ""))
        kind = (e.get("kind") or (p_rec.get("kind") if p_rec else None) or "person")
        subj_name = (e.get("person_name") or "").strip()
        if not subj_name:
            continue
        for m in e.get("matches") or []:
            fn = m.get("filename")
            if not fn:
                continue
            bucket = file_subjects.setdefault(fn, [])
            if not any(n == subj_name for n, _ in bucket):
                bucket.append((subj_name, kind))

    wanted_files = set(payload.filenames) if payload.filenames else None
    event_name = (ev.get("name") or "").strip()
    loc_label = ((ev.get("location") or {}).get("label") or "").strip()
    fallback_date = ((ev.get("date_config") or {}).get("start_date") or "").strip()

    parsed_custom: list[str] = []
    for raw_c in payload.custom_tags or []:
        for part in re.split(r"[,;]+", str(raw_c or "")):
            s = part.strip()
            if s:
                parsed_custom.append(s)

    tagged_count = 0
    skipped_count = 0
    seen_paths: set[str] = set()

    for entry in entries:
        folder_str = entry.get("folder_path") or ""
        out_dir = Path(folder_str).expanduser() if folder_str else None
        for m in entry.get("matches") or []:
            fn = m.get("filename")
            if not fn or (wanted_files is not None and fn not in wanted_files):
                continue

            subjects = file_subjects.get(fn) or [(entry.get("person_name") or "", "person")]
            tags: list[str] = []
            if payload.include_person:
                if payload.person_id == "all":
                    tags.extend(name for name, _ in subjects if name)
                else:
                    tags.append(entry.get("person_name") or "")
                    for sw in m.get("shared_with") or []:
                        if sw and sw not in tags:
                            tags.append(sw)
            if payload.include_event and event_name:
                tags.append(event_name)
            if payload.include_location and loc_label:
                tags.append(loc_label)
            if payload.include_date:
                dt_raw = str(m.get("exif_datetime") or "").strip()
                dt_tag = dt_raw[:10] if len(dt_raw) >= 10 else fallback_date
                if dt_tag:
                    tags.append(dt_tag)
            if payload.include_category:
                if any(k == "pet" for _, k in subjects):
                    tags.append("Animal")
                if len(subjects) >= 2:
                    tags.append("Group")
                elif not any(k == "pet" for _, k in subjects):
                    tags.append("Focal")
            tags.extend(parsed_custom)

            dedup_tags: list[str] = []
            seen_low: set[str] = set()
            for t in tags:
                s = str(t or "").strip()
                if s and s.lower() not in seen_low:
                    seen_low.add(s.lower())
                    dedup_tags.append(s)

            if not dedup_tags:
                skipped_count += 1
                continue

            target_file: Path | None = None
            if out_dir and out_dir.exists():
                try:
                    cand = safe_child_path(out_dir, fn)
                    if cand.exists() and cand.is_file():
                        target_file = cand
                except HTTPException:
                    pass

            if target_file is None:
                skipped_count += 1
                continue

            norm_p = str(target_file.resolve())
            if norm_p in seen_paths:
                m["applied_tags"] = dedup_tags
                continue
            seen_paths.add(norm_p)

            subject_line = " · ".join(x for x in (event_name, loc_label) if x) or event_name
            desc_line = f"{', '.join(n for n, _ in subjects if n)} — {subject_line}".strip(" —")
            ok = write_jpeg_exif_tags(
                target_file,
                dedup_tags,
                subject=subject_line,
                description=desc_line,
            )
            if ok:
                m["applied_tags"] = dedup_tags
                tagged_count += 1
            else:
                skipped_count += 1

    save_event_results(event_id, results)
    return {
        "tagged": tagged_count,
        "skipped": skipped_count,
        "results": results,
    }


def _collect_known_people_ref_embeddings() -> np.ndarray | None:
    """Gather normalized reference embeddings for all saved human profiles to exclude them from unknown clusters."""
    vecs: list[np.ndarray] = []
    for p in list_people():
        if p.get("kind", "person") != "person":
            continue
        pid = p.get("id")
        if not pid:
            continue
        emb_map = load_person_ref_embeddings(get_person_ref_cache_path(pid))
        for ph in p.get("photos") or []:
            if not ph.get("valid"):
                continue
            fn = ph.get("filename")
            sel = ph.get("selected_face_idx")
            arr = emb_map.get(fn) if fn else None
            if arr is not None and arr.ndim == 2 and sel is not None and 0 <= int(sel) < arr.shape[0]:
                vecs.append(arr[int(sel)])
    if not vecs:
        return None
    return np.stack(vecs, axis=0).astype(np.float32)


_cluster_cache_lock = threading.Lock()
_cluster_cache: dict[tuple[str, str], tuple[tuple[Any, ...], list[dict[str, Any]]]] = {}


def _invalidate_event_cluster_cache(event_id: str) -> None:
    with _cluster_cache_lock:
        for k in [key for key in _cluster_cache if key[0] == event_id]:
            _cluster_cache.pop(k, None)


def _compute_event_clusters(ev: dict[str, Any], mode_override: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    mode = (mode_override or ev.get("cluster_mode") or "cooccurring").strip().lower()
    if mode not in ("off", "cooccurring", "all"):
        mode = "cooccurring"
    if mode == "off":
        return mode, []
    event_id = str(ev["id"])
    emb_path = get_event_embeddings_path(event_id)
    try:
        st = emb_path.stat()
        emb_sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        emb_sig = (0, 0)
    people_sig = tuple(
        (
            str(p.get("id") or ""),
            len(p.get("photos") or []),
            sum(1 for ph in (p.get("photos") or []) if ph.get("valid")),
        )
        for p in list_people()
        if p.get("kind", "person") == "person"
    )
    results = load_event_results(event_id)
    people_map = (results or {}).get("people") or {}
    results_sig = tuple(
        sorted((str(pid), len(entry.get("matches") or [])) for pid, entry in people_map.items())
    )
    cache_sig = (emb_sig, people_sig, results_sig)
    cache_key = (event_id, mode)
    with _cluster_cache_lock:
        cached = _cluster_cache.get(cache_key)
        if cached is not None and cached[0] == cache_sig:
            return mode, cached[1]

    index_data = engine.load_index(emb_path)
    known_refs = _collect_known_people_ref_embeddings()
    clusters = cluster_unknown_faces(index_data, results, mode=mode, known_ref_embeddings=known_refs)
    with _cluster_cache_lock:
        if len(_cluster_cache) > 24:
            _cluster_cache.clear()
        _cluster_cache[cache_key] = (cache_sig, clusters)
    return mode, clusters


@router.get("/api/events/{event_id}/photo-info/{filename}")
def api_get_event_photo_info(event_id: str, filename: str) -> dict[str, Any]:
    """Return EXIF metadata, dimensions, GPS coordinates, matched people, and tags for lightbox Info panel."""
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    results = load_event_results(event_id) or {}
    # Prefer exported output file first (contains injected EXIF GPS, fixed Date/Time & XPKeywords tags)
    target: Path | None = None
    for p_entry in (results.get("people") or {}).values():
        folder_str = (p_entry.get("folder_path") or "").strip()
        if not folder_str:
            continue
        try:
            cand = safe_child_path(Path(folder_str).expanduser(), filename)
            if cand.exists() and cand.is_file():
                target = cand
                break
        except HTTPException:
            pass
    if target is None:
        target = resolve_event_photo_path(ev, filename, include_all_output_dirs=True)
    if not target or not target.exists():
        raise HTTPException(status_code=404, detail="Photo introuvable.")

    width = 0
    height = 0
    try:
        im = open_pil_image(target, transpose=True)
        try:
            width, height = im.size
        finally:
            im.close()
    except Exception:
        pass

    size_mb = round(target.stat().st_size / (1024 * 1024), 2)
    camera_model = ""
    exif_dt_str: str | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None

    if target.suffix.lower() in (".jpg", ".jpeg"):
        try:
            import piexif

            exif_dict = piexif.load(str(target))
            camera_model = extract_camera_model(exif_dict)
            dt_obj = _extract_datetime_from_exif(exif_dict)
            if dt_obj is not None:
                exif_dt_str = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
            gps = exif_dict.get("GPS") or {}
            lat_dms = gps.get(piexif.GPSIFD.GPSLatitude)
            lat_ref = gps.get(piexif.GPSIFD.GPSLatitudeRef)
            lon_dms = gps.get(piexif.GPSIFD.GPSLongitude)
            lon_ref = gps.get(piexif.GPSIFD.GPSLongitudeRef)
            if lat_dms and lon_dms and lat_ref and lon_ref:
                gps_lat = round(dms_rational_to_decimal(lat_dms, lat_ref), 6)
                gps_lon = round(dms_rational_to_decimal(lon_dms, lon_ref), 6)
        except Exception:
            pass

    matched_people: list[dict[str, Any]] = []
    applied_tags: list[str] = []
    sharpness: float | None = None
    for p_entry in (results.get("people") or {}).values():
        for m in p_entry.get("matches") or []:
            if m.get("filename") == filename:
                matched_people.append(
                    {
                        "person_id": p_entry.get("person_id"),
                        "person_name": p_entry.get("person_name"),
                        "score": m.get("score"),
                    }
                )
                if not exif_dt_str and m.get("exif_datetime"):
                    exif_dt_str = m["exif_datetime"]
                if sharpness is None and m.get("sharpness") is not None:
                    sharpness = m["sharpness"]
                for tg in m.get("applied_tags") or []:
                    if tg not in applied_tags:
                        applied_tags.append(tg)
    for exif_tg in read_jpeg_exif_tags(target):
        if exif_tg not in applied_tags:
            applied_tags.append(exif_tg)

    ev_loc = ev.get("location") or {}
    location_label = (ev_loc.get("label") or "").strip()
    if gps_lat is None and gps_lon is None and ev_loc.get("lat") is not None and ev_loc.get("lon") is not None:
        gps_lat = float(ev_loc["lat"])
        gps_lon = float(ev_loc["lon"])

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "size_mb": size_mb,
        "camera_model": camera_model,
        "exif_datetime": exif_dt_str,
        "gps": {"lat": gps_lat, "lon": gps_lon, "label": location_label} if (gps_lat is not None and gps_lon is not None) else None,
        "matched_people": matched_people,
        "applied_tags": applied_tags,
        "sharpness": sharpness,
    }


def warm_and_attach_cluster_avatars(
    ev: dict[str, Any],
    clusters: list[dict[str, Any]],
    *,
    attach_data_urls: bool = True,
    size: int = 160,
) -> list[dict[str, Any]]:
    """Generate/load tiny ~4KB circular face avatars in parallel across CPU workers and optionally embed data URLs."""
    if not clusters:
        return []
    event_id = str(ev["id"])
    tasks: list[tuple[int, Path, list[float]]] = []
    for idx, cl in enumerate(clusters):
        fname = cl.get("sample_filename")
        bbox = cl.get("sample_bbox_norm")
        if not fname or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        src = resolve_event_photo_path(ev, fname, include_all_output_dirs=True)
        if src and src.exists():
            tasks.append((idx, src, bbox))

    avatars_b64: dict[int, str] = {}
    if tasks:
        max_w = max(2, min(len(tasks), int(engine.hardware.get("decode_workers", 4))))

        def _work(item: tuple[int, Path, list[float]]) -> tuple[int, str | None]:
            i, src_p, bn = item
            try:
                raw = render_cluster_avatar_cached(event_id, src_p, bn, size=size)
                if attach_data_urls and raw:
                    return i, "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
            except Exception:
                pass
            return i, None

        if len(tasks) == 1:
            idx0, url0 = _work(tasks[0])
            if url0:
                avatars_b64[idx0] = url0
        else:
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futs = [pool.submit(_work, t) for t in tasks]
                for fut in as_completed(futs):
                    i_out, url_out = fut.result()
                    if url_out:
                        avatars_b64[i_out] = url_out

    if not attach_data_urls:
        return clusters
    out: list[dict[str, Any]] = []
    for idx, cl in enumerate(clusters):
        copy = dict(cl)
        if idx in avatars_b64:
            copy["thumb_data_url"] = avatars_b64[idx]
        out.append(copy)
    return out


@router.get("/api/events/{event_id}/clusters")
def api_get_event_clusters(event_id: str, mode: str | None = Query(None)) -> dict[str, Any]:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    active_mode, clusters = _compute_event_clusters(ev, mode_override=mode)
    enriched = warm_and_attach_cluster_avatars(ev, clusters, attach_data_urls=True, size=160)
    return {"mode": active_mode, "clusters": enriched}


@router.get("/api/events/{event_id}/clusters/stream")
def api_stream_event_clusters(event_id: str, mode: str | None = Query(None)) -> StreamingResponse:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")

    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def gen():
        yield _sse({"stage": "clustering", "current": 0, "total": 1, "percent": 10})
        active_mode, clusters = _compute_event_clusters(ev, mode_override=mode)
        if not clusters:
            yield _sse({"stage": "done", "mode": active_mode, "clusters": [], "percent": 100})
            return

        tasks: list[tuple[int, Path, list[float]]] = []
        for idx, cl in enumerate(clusters):
            fname = cl.get("sample_filename")
            bbox = cl.get("sample_bbox_norm")
            if not fname or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            src = resolve_event_photo_path(ev, fname, include_all_output_dirs=True)
            if src and src.exists():
                tasks.append((idx, src, bbox))

        total = len(tasks)
        yield _sse(
            {
                "stage": "avatars",
                "mode": active_mode,
                "cluster_count": len(clusters),
                "current": 0,
                "total": total,
                "percent": 18,
            }
        )

        avatars_b64: dict[int, str] = {}
        if tasks:
            max_w = max(2, min(total, int(engine.hardware.get("decode_workers", 4))))

            def _work(item: tuple[int, Path, list[float]]) -> tuple[int, str | None]:
                i, src_p, bn = item
                try:
                    raw = render_cluster_avatar_cached(event_id, src_p, bn, size=160)
                    if raw:
                        return i, "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
                except Exception:
                    pass
                return i, None

            done = 0
            if len(tasks) == 1:
                i_out, url_out = _work(tasks[0])
                if url_out:
                    avatars_b64[i_out] = url_out
                done = 1
                yield _sse(
                    {
                        "stage": "avatars",
                        "mode": active_mode,
                        "cluster_count": len(clusters),
                        "current": done,
                        "total": total,
                        "percent": 99,
                    }
                )
            else:
                with ThreadPoolExecutor(max_workers=max_w) as pool:
                    futs = [pool.submit(_work, t) for t in tasks]
                    for fut in as_completed(futs):
                        i_out, url_out = fut.result()
                        if url_out:
                            avatars_b64[i_out] = url_out
                        done += 1
                        pct = min(99, 18 + int(81 * done / max(total, 1)))
                        yield _sse(
                            {
                                "stage": "avatars",
                                "mode": active_mode,
                                "cluster_count": len(clusters),
                                "current": done,
                                "total": total,
                                "percent": pct,
                            }
                        )

        enriched: list[dict[str, Any]] = []
        for idx, cl in enumerate(clusters):
            copy = dict(cl)
            if idx in avatars_b64:
                copy["thumb_data_url"] = avatars_b64[idx]
            enriched.append(copy)
        yield _sse({"stage": "done", "mode": active_mode, "clusters": enriched, "percent": 100})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/events/{event_id}/clusters/{cluster_id}/thumb")
def api_get_cluster_thumb(event_id: str, cluster_id: str, mode: str | None = Query(None)) -> Response:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    _mode, clusters = _compute_event_clusters(ev, mode_override=mode)
    cluster = next((c for c in clusters if c.get("cluster_id") == cluster_id), None)
    if not cluster:
        raise HTTPException(status_code=404, detail="Cluster introuvable.")
    src = resolve_event_photo_path(ev, cluster["sample_filename"], include_all_output_dirs=True)
    if not src or not src.exists():
        raise HTTPException(status_code=404, detail="Photo introuvable.")
    data = render_cluster_avatar_cached(event_id, src, cluster["sample_bbox_norm"], size=160)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})


@router.post("/api/events/{event_id}/clusters/{cluster_id}/promote")
def api_promote_cluster_to_person(
    event_id: str,
    cluster_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    ev = get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Événement introuvable.")
    name = str(payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Le nom est requis.")
    mode_override = payload.get("mode")
    _mode, clusters = _compute_event_clusters(ev, mode_override=mode_override)
    cluster = next((c for c in clusters if c.get("cluster_id") == cluster_id), None)
    if not cluster:
        raise HTTPException(status_code=404, detail="Cluster introuvable.")

    # Case-insensitive deduplication: reuse existing person with same name instead of creating a duplicate
    existing_person = next(
        (p for p in list_people() if p.get("kind", "person") == "person" and (p.get("name") or "").strip().lower() == name.lower()),
        None,
    )
    person = existing_person if existing_person is not None else create_person(name, kind="person")
    pid = person["id"]
    pdir = get_person_dir(pid)
    ref_cache = get_person_ref_cache_path(pid)
    emb_map = load_person_ref_embeddings(ref_cache)
    index_data = engine.load_index(get_event_embeddings_path(event_id))
    file_lookup = (
        {str(n): idx for idx, n in enumerate(index_data.get("indexed_files") or [])}
        if index_data
        else {}
    )

    records: list[dict[str, Any]] = list(person.get("photos") or [])
    existing_stems = {str(ph.get("source_filename") or "").lower() for ph in records if ph.get("source_filename")}
    added_photos = 0
    # Copy up to 8 sharpest distinct photos from the cluster with pre-confirmed face selection
    for f_entry in (cluster.get("faces") or [])[:8]:
        fname = f_entry["filename"]
        if fname.lower() in existing_stems:
            continue
        src = resolve_event_photo_path(ev, fname, include_all_output_dirs=True)
        if not src or not src.exists():
            continue
        ext = src.suffix.lower() if src.suffix else ".jpg"
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(fname).stem).strip("_")[:28] or "clu"
        new_name = f"db_{safe_stem}_{uuid.uuid4().hex[:8]}{ext}"
        dest = pdir / new_name
        shutil.copy2(src, dest)

        info = _extract_cached_ref_info(index_data, file_lookup, fname, "person")
        if info is None:
            info = engine.analyze_reference_faces(dest)
        emb_map[new_name] = info["embeddings"]
        faces_meta = info["faces"]
        picked_idx = _match_face_idx_by_bbox(faces_meta, f_entry.get("bbox_norm"))
        if picked_idx is None and faces_meta:
            idx_hint = int(f_entry.get("face_idx", 0))
            picked_idx = idx_hint if 0 <= idx_hint < len(faces_meta) else 0
        records.append(
            {
                "filename": new_name,
                "source_filename": fname,
                "face_count": info["face_count"],
                "faces": faces_meta,
                "selected_face_idx": picked_idx,
                "suggested_face_idx": None,
                "selection_mode": "manual" if picked_idx is not None else "ambiguous",
                "selection_confidence": None,
                "det_score": info["det_score"],
                "valid": picked_idx is not None,
                "needs_confirmation": picked_idx is None and info["face_count"] >= 2,
            }
        )
        existing_stems.add(fname.lower())
        added_photos += 1

    save_person_photos(pid, records)
    save_person_ref_embeddings(ref_cache, emb_map)
    updated_person, _ = ensure_person_refs_resolved(pid)

    sel_ids = list(ev.get("selected_person_ids") or [])
    if pid not in sel_ids:
        sel_ids.append(pid)
    updated_ev = update_event(event_id, {"selected_person_ids": sel_ids}) or ev

    # Immediately activate the promoted person in event_results so they appear in Results tabs/Sort right away
    cur_results = load_event_results(event_id)
    if cur_results and isinstance(cur_results.get("people"), dict):
        ev_folder_str = (cur_results.get("event_folder") or "").strip()
        p_out_dir = (
            Path(ev_folder_str).expanduser() / sanitize_folder_name(updated_person["name"], fallback="Personne")
            if ev_folder_str
            else None
        )
        p_entry = cur_results["people"].get(pid) or {
            "person_id": pid,
            "person_name": updated_person["name"],
            "folder_path": str(p_out_dir) if p_out_dir else "",
            "matches": [],
            "exported_filenames": [],
            "burst_groups": {},
        }
        removed_rows = ((cur_results.get("review") or {}).get("removed") or {}).get(pid) or []
        seen_fnames = {m.get("filename") for m in [*(p_entry.get("matches") or []), *removed_rows]}
        for f_entry in cluster.get("faces") or []:
            fn = f_entry["filename"]
            if fn in seen_fnames:
                continue
            src = resolve_event_photo_path(ev, fn, include_all_output_dirs=True)
            out_path_str = ""
            if p_out_dir and src and src.exists():
                p_out_dir.mkdir(parents=True, exist_ok=True)
                dst = safe_child_path(p_out_dir, fn)
                if not dst.exists():
                    shutil.copy2(src, dst)
                out_path_str = str(dst)
            shared_names: list[str] = []
            for other_pid, other_entry in cur_results["people"].items():
                if other_pid == pid:
                    continue
                for om in other_entry.get("matches") or []:
                    if om.get("filename") == fn:
                        oname = other_entry.get("person_name") or ""
                        if oname and oname not in shared_names:
                            shared_names.append(oname)
                        o_shared = list(om.get("shared_with") or [])
                        if updated_person["name"] not in o_shared:
                            o_shared.append(updated_person["name"])
                            om["shared_with"] = o_shared
            p_entry["matches"].append(
                {
                    "filename": fn,
                    "score": round(float(f_entry.get("det_score", 0.85)), 4),
                    "sharpness": round(float(f_entry.get("sharpness", 0.0)), 2),
                    "bbox_norm": f_entry.get("bbox_norm"),
                    "gps_status": "skipped",
                    "date_status": "skipped",
                    "exif_datetime": None,
                    "output_path": out_path_str,
                    "shared_with": shared_names,
                }
            )
            if fn not in p_entry["exported_filenames"]:
                p_entry["exported_filenames"].append(fn)
            seen_fnames.add(fn)
        cur_results["people"][pid] = p_entry
        save_event_results(event_id, cur_results)

    _invalidate_event_cluster_cache(event_id)
    return {
        "person": updated_person,
        "event": updated_ev,
        "people": list_people(),
        "results": cur_results,
        "added_photos": added_photos,
    }


@router.post("/api/events/{event_id}/bursts/{burst_id}/select")
def api_select_burst_shots(
    event_id: str,
    burst_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Keep user-selected shots in a burst group and automatically delete unselected burst copies
    from the person's output folder (never touching source/cache files).
    """
    ev = get_event(event_id)
    results = load_event_results(event_id)
    if not ev or not results:
        raise HTTPException(status_code=404, detail="Aucun résultat enregistré.")

    person_id = str(payload.get("person_id") or "").strip()
    keep_list = payload.get("keep_filenames")
    if not person_id or not isinstance(keep_list, list):
        raise HTTPException(status_code=400, detail="person_id et keep_filenames requis.")

    p_entry = (results.get("people") or {}).get(person_id)
    if not p_entry:
        raise HTTPException(status_code=404, detail="Personne introuvable dans les résultats.")

    burst_groups = p_entry.get("burst_groups") or {}
    group = burst_groups.get(burst_id)
    if not group:
        raise HTTPException(status_code=404, detail="Groupe de rafale introuvable.")

    members = group.get("members") or []
    member_names = {m["filename"] for m in members if m.get("filename")}
    keep_set = {str(fn) for fn in keep_list if str(fn) in member_names}

    folder_str = (p_entry.get("folder_path") or "").strip()
    folder = Path(folder_str).expanduser() if folder_str else None
    if not folder and keep_set:
        ev_folder = results.get("event_folder")
        if ev_folder:
            folder = Path(ev_folder).expanduser() / sanitize_folder_name(p_entry.get("person_name") or "Personne")
            p_entry["folder_path"] = str(folder)

    deleted_count = 0
    restored_count = 0
    existing_by_fn = {m["filename"]: m for m in (p_entry.get("matches") or []) if m.get("filename")}
    template_match = next((existing_by_fn[fn] for fn in member_names if fn in existing_by_fn), None)

    for m in members:
        fn = m["filename"]
        should_keep = fn in keep_set
        m["kept"] = should_keep
        if should_keep:
            _set_removed(results, person_id, fn, None)
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
                dst = safe_child_path(folder, fn)
                if not dst.exists():
                    src = resolve_event_photo_path(ev, fn, include_all_output_dirs=True)
                    if src and src.exists():
                        shutil.copy2(src, dst)
                        restored_count += 1
            if fn not in existing_by_fn:
                new_match = {
                    "filename": fn,
                    "score": m.get("score", 0.0),
                    "sharpness": m.get("sharpness", 0.0),
                    "gps_status": template_match.get("gps_status", "skipped") if template_match else "skipped",
                    "date_status": template_match.get("date_status", "skipped") if template_match else "skipped",
                    "exif_datetime": template_match.get("exif_datetime") if template_match else None,
                    "output_path": str(folder / fn) if folder else "",
                    "shared_with": list(template_match.get("shared_with") or []) if template_match else [],
                    "burst_group_id": burst_id,
                    "burst_size": len(members),
                    "is_burst_best": bool(m.get("is_best")),
                }
                p_entry.setdefault("matches", []).append(new_match)
                existing_by_fn[fn] = new_match
            if fn not in (p_entry.get("exported_filenames") or []):
                p_entry.setdefault("exported_filenames", []).append(fn)
        else:
            if folder and folder.exists():
                target = safe_child_path(folder, fn)
                if target.exists() and target.is_file():
                    target.unlink(missing_ok=True)
                    deleted_count += 1
            if fn in existing_by_fn:
                _set_removed(results, person_id, fn, existing_by_fn[fn])
            p_entry["matches"] = [row for row in (p_entry.get("matches") or []) if row.get("filename") != fn]
            p_entry["exported_filenames"] = [f for f in (p_entry.get("exported_filenames") or []) if f != fn]

    if folder and not (p_entry.get("matches") or []):
        _rmdir_if_empty_or_dsstore(folder)
        p_entry["folder_path"] = ""

    save_event_results(event_id, results)
    _invalidate_event_cluster_cache(event_id)
    return {
        "deleted": deleted_count,
        "restored": restored_count,
        "kept": sorted(keep_set),
        "results": results,
    }
