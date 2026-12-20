"""Results, previews, ZIP downloads, reference promotion, and EXIF tag routes."""
from __future__ import annotations

import hashlib
import io
import re
import urllib.parse
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from PIL import Image, ImageOps

from core.config import IMAGE_EXTS
from core.face_engine import engine, load_person_ref_embeddings, save_person_ref_embeddings
from core.geo_exif import write_jpeg_exif_tags
from core.pet_engine import pet_engine
from core.storage import (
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
)
from routes.people import ensure_person_refs_resolved
from routes.shared import (
    AddToDbPayload,
    ApplyTagsPayload,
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
    data = render_jpeg_thumbnail(target, max_side=2800, quality=92) if full else render_jpeg_thumbnail(target, max_side=720, quality=84)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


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
    return {"removed": True, "results": results}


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
