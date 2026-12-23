from __future__ import annotations

import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from core.config import DEFAULT_FACE_SEARCH_DETAIL, FACE_SEARCH_SIZES
from core.face_engine import (
    FaceEngine,
    engine,
    load_person_ref_embeddings,
    match_people,
    resolve_person_references,
    save_person_ref_embeddings,
)
from core.geo_exif import build_chronological_positions, prepare_metadata_plan, write_prepared_metadata
from core.media_loader import extract_zip_source
from core.model_hub import (
    HUMAN_MODEL_ID,
    PET_DETECTOR_ID,
    is_model_installed,
    model_manager,
    pet_reid_id_for_variant,
)
from core.pet_engine import COLLAR_DIM, pet_engine, resolve_pet_references
from core.scraper import build_local_photo_map, download_images, extract_image_urls_with_session
from core.storage import (
    build_event_source_signature,
    clear_event_cache,
    get_app_settings,
    get_event,
    get_event_cache_state,
    get_event_embeddings_path,
    get_event_photos_dir,
    get_person,
    get_person_dir,
    get_person_ref_cache_path,
    is_event_download_complete,
    load_event_results,
    now_iso,
    sanitize_folder_name,
    save_event_results,
    save_person_photos,
    set_event_download_complete,
    update_event,
)


def _photo_signature(path: Path) -> str:
    """Cheap identity of a photo's content, so a replaced file is never matched with its old faces."""
    try:
        st = path.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return ""


def _detail_rank(detail: str) -> int:
    return FACE_SEARCH_SIZES.get(detail, 0)


def cache_lacks_face_detail(index_data: dict[str, Any], wanted: str) -> bool:
    """True if a photo was searched for faces with less detail than `wanted`."""
    count = len(index_data["indexed_files"])
    modes = index_data.get("file_modes") or ["h"] * count
    details = index_data.get("file_details") or [""] * count
    return any("h" in m and _detail_rank(d) < _detail_rank(wanted) for m, d in zip(modes, details))


def index_event_media(
    photo_paths: list[Path] | dict[str, Path],
    cache_npz: Path,
    *,
    include_humans: bool,
    include_pets: bool,
    pet_variant: str = "base",
    face_detail: str = DEFAULT_FACE_SEARCH_DETAIL,
    force_reindex: bool = False,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """
    Incrementally index human faces and/or individual pets in a single image-decode pass.
    Preserves already-indexed human faces when adding pet indexing later (and vice-versa).
    Photos are cached under their display name (the dict key, or the file name for a plain list).
    """
    photos: dict[str, Path] = photo_paths if isinstance(photo_paths, dict) else {p.name: p for p in photo_paths}
    signatures = {name: _photo_signature(p) for name, p in photos.items()}
    existing = None if force_reindex else engine.load_index(cache_npz)
    if existing is not None:
        indexed_files: list[str] = list(existing["indexed_files"])
        indexed_modes: set[str] = set(existing.get("indexed_modes") or [])
        saved_pet_variant = existing.get("pet_variant") or "base"

        face_file_indices = existing["face_file_indices"].tolist()
        face_embs = [existing["face_embeddings"][i] for i in range(existing["face_embeddings"].shape[0])]
        face_bboxes = [existing["face_bboxes"][i] for i in range(existing["face_bboxes"].shape[0])]
        raw_fn = existing.get("face_bboxes_norm")
        face_bboxes_norm = (
            [raw_fn[i] for i in range(raw_fn.shape[0])]
            if raw_fn is not None and raw_fn.shape[0] == existing["face_bboxes"].shape[0]
            else [np.zeros(4, dtype=np.float32) for _ in range(existing["face_bboxes"].shape[0])]
        )
        face_scores = existing["face_scores"].tolist()
        raw_fs = existing.get("face_sharpness")
        face_sharpness = (
            raw_fs.tolist()
            if raw_fs is not None and raw_fs.shape[0] == existing["face_bboxes"].shape[0]
            else [0.0 for _ in range(existing["face_bboxes"].shape[0])]
        )
        raw_ff = existing.get("face_frontality")
        face_frontality = (
            raw_ff.tolist()
            if raw_ff is not None and raw_ff.shape[0] == existing["face_bboxes"].shape[0]
            else [0.0 for _ in range(existing["face_bboxes"].shape[0])]
        )

        if include_pets and ("pet" not in indexed_modes or saved_pet_variant != pet_variant):
            pet_file_indices: list[int] = []
            pet_embs: list[np.ndarray] = []
            pet_bboxes: list[np.ndarray] = []
            pet_bboxes_norm: list[np.ndarray] = []
            pet_scores: list[float] = []
            pet_collar_hists: list[np.ndarray] = []
            pet_collar_strengths: list[float] = []
            indexed_modes.discard("pet")
        elif "pet_embeddings" in existing:
            pet_file_indices = existing["pet_file_indices"].tolist()
            pet_embs = [existing["pet_embeddings"][i] for i in range(existing["pet_embeddings"].shape[0])]
            pet_bboxes = [existing["pet_bboxes"][i] for i in range(existing["pet_bboxes"].shape[0])]
            pet_bboxes_norm = [existing["pet_bboxes_norm"][i] for i in range(existing["pet_bboxes_norm"].shape[0])]
            pet_scores = existing["pet_scores"].tolist()
            pet_collar_hists = [existing["pet_collar_hists"][i] for i in range(existing["pet_collar_hists"].shape[0])]
            pet_collar_strengths = existing["pet_collar_strengths"].tolist()
        else:
            pet_file_indices = []
            pet_embs = []
            pet_bboxes = []
            pet_bboxes_norm = []
            pet_scores = []
            pet_collar_hists = []
            pet_collar_strengths = []
    else:
        indexed_files = []
        indexed_modes = set()
        face_file_indices = []
        face_embs = []
        face_bboxes = []
        face_bboxes_norm = []
        face_scores = []
        face_sharpness = []
        face_frontality = []
        pet_file_indices = []
        pet_embs = []
        pet_bboxes = []
        pet_bboxes_norm = []
        pet_scores = []
        pet_collar_hists = []
        pet_collar_strengths = []

    file_idx_by_name: dict[str, int] = {name: i for i, name in enumerate(indexed_files)}
    # Per photo: content signature, and what was searched in it ("h" humans, "p" pets)
    default_modes = ("h" if "human" in indexed_modes else "") + ("p" if "pet" in indexed_modes else "")
    file_signatures: list[str] = list((existing or {}).get("file_signatures") or [""] * len(indexed_files))
    file_modes: list[str] = list((existing or {}).get("file_modes") or [default_modes] * len(indexed_files))
    file_details: list[str] = list((existing or {}).get("file_details") or [""] * len(indexed_files))
    if "pet" not in indexed_modes:
        file_modes = [m.replace("p", "") for m in file_modes]

    # Same name but other content (folder changed, file replaced): forget what was detected before
    stale_idx = {
        i
        for name, i in file_idx_by_name.items()
        if signatures.get(name) and file_signatures[i] and file_signatures[i] != signatures[name]
    }
    if stale_idx:
        for i in stale_idx:
            file_modes[i] = ""
        face_rows = [i for i, f in enumerate(face_file_indices) if f not in stale_idx]
        face_file_indices, face_embs, face_bboxes, face_bboxes_norm, face_scores, face_sharpness, face_frontality = (
            [col[i] for i in face_rows]
            for col in (face_file_indices, face_embs, face_bboxes, face_bboxes_norm, face_scores, face_sharpness, face_frontality)
        )
        pet_rows = [i for i, f in enumerate(pet_file_indices) if f not in stale_idx]
        pet_file_indices, pet_embs, pet_bboxes, pet_bboxes_norm, pet_scores, pet_collar_hists, pet_collar_strengths = (
            [col[i] for i in pet_rows]
            for col in (pet_file_indices, pet_embs, pet_bboxes, pet_bboxes_norm, pet_scores, pet_collar_hists, pet_collar_strengths)
        )
    for name, i in file_idx_by_name.items():
        file_signatures[i] = signatures.get(name) or file_signatures[i]
    human_known = {
        name
        for name, i in file_idx_by_name.items()
        if "h" in file_modes[i] and _detail_rank(file_details[i]) >= _detail_rank(face_detail)
    }
    # Photos searched again with more detail: their old faces stay until the new ones are known
    old_face_count = len(face_file_indices)
    known_file_count = len(indexed_files)
    replaced_files: set[int] = set()
    pet_known = {name for name, i in file_idx_by_name.items() if "p" in file_modes[i]}

    work_items: list[tuple[str, Path, bool, bool]] = []
    for name, p in photos.items():
        need_h = include_humans and (name not in human_known)
        need_p = include_pets and (name not in pet_known)
        if need_h or need_p:
            work_items.append((name, p, need_h, need_p))

    total = len(photos)
    done_count = total - len(work_items)
    if on_progress and total > 0:
        on_progress(done_count, total, "Cache loaded" if done_count else "Starting")

    def _forget_replaced_faces() -> None:
        nonlocal old_face_count
        if not replaced_files:
            return
        rows = [i for i, f in enumerate(face_file_indices) if i >= old_face_count or f not in replaced_files]
        old_face_count = sum(i < old_face_count for i in rows)
        for col in (face_file_indices, face_embs, face_bboxes, face_bboxes_norm, face_scores, face_sharpness, face_frontality):
            col[:] = [col[i] for i in rows]
        replaced_files.clear()

    def _build_snapshot() -> dict[str, Any]:
        _forget_replaced_faces()
        modes_out = set(indexed_modes)
        if include_humans:
            modes_out.add("human")
        if include_pets:
            modes_out.add("pet")
        return {
            "indexed_files": indexed_files,
            "file_signatures": file_signatures,
            "file_modes": file_modes,
            "file_details": file_details,
            "indexed_modes": sorted(modes_out),
            "pet_variant": pet_variant,
            "face_file_indices": np.array(face_file_indices, dtype=np.int32),
            "face_embeddings": np.stack(face_embs, axis=0) if face_embs else np.zeros((0, 512), dtype=np.float32),
            "face_bboxes": np.stack(face_bboxes, axis=0) if face_bboxes else np.zeros((0, 4), dtype=np.float32),
            "face_bboxes_norm": np.stack(face_bboxes_norm, axis=0) if face_bboxes_norm else np.zeros((0, 4), dtype=np.float32),
            "face_scores": np.array(face_scores, dtype=np.float32),
            "face_sharpness": np.array(face_sharpness, dtype=np.float32),
            "face_frontality": np.array(face_frontality, dtype=np.float32),
            "pet_file_indices": np.array(pet_file_indices, dtype=np.int32),
            "pet_embeddings": np.stack(pet_embs, axis=0) if pet_embs else np.zeros((0, 512), dtype=np.float32),
            "pet_bboxes": np.stack(pet_bboxes, axis=0) if pet_bboxes else np.zeros((0, 4), dtype=np.float32),
            "pet_bboxes_norm": np.stack(pet_bboxes_norm, axis=0) if pet_bboxes_norm else np.zeros((0, 4), dtype=np.float32),
            "pet_scores": np.array(pet_scores, dtype=np.float32),
            "pet_collar_hists": np.stack(pet_collar_hists, axis=0) if pet_collar_hists else np.zeros((0, COLLAR_DIM), dtype=np.float32),
            "pet_collar_strengths": np.array(pet_collar_strengths, dtype=np.float32),
        }

    dirty = False
    if work_items:
        human_app = engine.ensure_loaded() if include_humans else None
        if include_pets:
            pet_engine.ensure_loaded(variant=pet_variant)

        # Tune decode prefetch concurrency against the ACTUAL bound provider(s) so CPU inference
        # on 4-core laptops (e.g. Intel i7-1065G7) never suffers thread oversubscription.
        phys_cores = max(1, int(engine.hardware.get("physical_cores", 4)))
        active_providers: list[str] = []
        if include_humans:
            active_providers.append(engine.active_provider)
        if include_pets:
            active_providers.append(pet_engine.active_provider)
        is_cpu_inference = bool(active_providers) and all(p == "CPUExecutionProvider" for p in active_providers)
        if include_pets and getattr(pet_engine, "detector_provider", "") == "CPUExecutionProvider":
            is_cpu_inference = True  # the pet detector fills the CPU even when faces run on the GPU
        prev_cv2_threads: int | None = None
        if is_cpu_inference:
            workers = 1 if phys_cores <= 4 else 2
            queue_cap = 2
            try:
                prev_cv2_threads = cv2.getNumThreads()
                cv2.setNumThreads(1)
            except Exception:
                prev_cv2_threads = None
        else:
            workers = max(2, min(6, int(engine.hardware.get("decode_workers", 4))))
            queue_cap = max(2, min(4, workers))
        decoded_q: queue.Queue[tuple[str, bool, bool, np.ndarray | None] | None] = queue.Queue(maxsize=queue_cap)
        stop_producers = threading.Event()
        work_iter = iter(work_items)
        iter_lock = threading.Lock()

        def _producer() -> None:
            while not stop_producers.is_set():
                if cancel_event and cancel_event.is_set():
                    break
                with iter_lock:
                    try:
                        name, p, nh, np_ = next(work_iter)
                    except StopIteration:
                        break
                bgr_img = FaceEngine.load_image_bgr(p)
                while not stop_producers.is_set():
                    if cancel_event and cancel_event.is_set():
                        return
                    try:
                        decoded_q.put((name, nh, np_, bgr_img), timeout=0.1)
                        break
                    except queue.Full:
                        continue

        producer_threads = [
            threading.Thread(target=_producer, daemon=True, name=f"focal-decode-{i}")
            for i in range(min(workers, len(work_items)))
        ]
        for th in producer_threads:
            th.start()

        def _sentinel_watcher() -> None:
            for th in producer_threads:
                th.join()
            decoded_q.put(None)

        watcher = threading.Thread(target=_sentinel_watcher, daemon=True, name="focal-decode-watcher")
        watcher.start()

        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    stop_producers.set()
                    break
                try:
                    item = decoded_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                photo_name, need_h, need_p, bgr = item
                if photo_name in file_idx_by_name:
                    file_idx = file_idx_by_name[photo_name]
                else:
                    file_idx = len(indexed_files)
                    indexed_files.append(photo_name)
                    file_signatures.append(signatures[photo_name])
                    file_modes.append("")
                    file_details.append("")
                    file_idx_by_name[photo_name] = file_idx

                if need_h and human_app is not None:
                    if face_detail == DEFAULT_FACE_SEARCH_DETAIL:
                        faces = engine._extract_faces_from_bgr(human_app, bgr)
                    else:
                        faces = engine._extract_faces_from_bgr(human_app, bgr, detail=face_detail)
                    if file_idx < known_file_count:
                        replaced_files.add(file_idx)
                    file_details[file_idx] = face_detail
                    for face in faces:
                        face_file_indices.append(file_idx)
                        face_embs.append(face["embedding"])
                        face_bboxes.append(np.asarray(face["bbox"], dtype=np.float32))
                        face_bboxes_norm.append(np.asarray(face["bbox_norm"], dtype=np.float32))
                        face_scores.append(float(face["det_score"]))
                        face_sharpness.append(float(face.get("sharpness", 0.0)))
                        face_frontality.append(float(face.get("frontality", 0.0)))

                if need_p:
                    pets = pet_engine.extract_pets_from_bgr(bgr)
                    for pet in pets:
                        pet_file_indices.append(file_idx)
                        pet_embs.append(pet["embedding"])
                        pet_bboxes.append(np.asarray(pet["bbox"], dtype=np.float32))
                        pet_bboxes_norm.append(np.asarray(pet["bbox_norm"], dtype=np.float32))
                        pet_scores.append(float(pet["det_score"]))
                        pet_collar_hists.append(np.asarray(pet["collar_hist"], dtype=np.float32))
                        pet_collar_strengths.append(float(pet["collar_strength"]))

                file_modes[file_idx] = "".join(sorted(set(file_modes[file_idx]) | ({"h"} if need_h else set()) | ({"p"} if need_p else set())))
                dirty = True
                done_count += 1
                if on_progress:
                    on_progress(done_count, total, photo_name)
                if done_count % 200 == 0:
                    engine.save_index(cache_npz, _build_snapshot())
        finally:
            stop_producers.set()
            # After a cancel or an error the queue is still full: empty it so the watcher can finish,
            # otherwise its thread stays blocked for ever with several decoded photos in memory.
            give_up_at = time.monotonic() + 10.0  # e.g. a network drive that stopped answering
            while watcher.is_alive() and time.monotonic() < give_up_at:
                try:
                    decoded_q.get(timeout=0.05)
                except queue.Empty:
                    pass
            if prev_cv2_threads is not None:
                try:
                    cv2.setNumThreads(prev_cv2_threads)
                except Exception:
                    pass

    if not (cancel_event and cancel_event.is_set()):
        if include_humans:
            indexed_modes.add("human")
        if include_pets:
            indexed_modes.add("pet")

    snapshot = _build_snapshot()
    if dirty or not cache_npz.exists():
        engine.save_index(cache_npz, snapshot)
    return snapshot


def match_pets_with_context(
    index_data: dict[str, Any],
    pet_refs: dict[str, dict[str, Any]],
    human_matches: dict[str, list[dict[str, Any]]],
    person_names: dict[str, str],
    *,
    threshold: float,
    allowed_filenames: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Match individual pets using:
      1. Biometric Re-ID cosine similarity (512-d)
      2. Saturated collar/harness HSV signature in grey/competitive zones
      3. Linked owner co-occurrence & spatial proximity in the same photo
    """
    if not pet_refs:
        return {}
    indexed_files: list[str] = index_data.get("indexed_files") or []
    pet_embs: np.ndarray = index_data.get("pet_embeddings", np.zeros((0, 512), dtype=np.float32))
    pet_file_indices: np.ndarray = index_data.get("pet_file_indices", np.zeros((0,), dtype=np.int32))
    pet_bboxes: np.ndarray | None = index_data.get("pet_bboxes")
    pet_bboxes_norm: np.ndarray | None = index_data.get("pet_bboxes_norm")
    pet_collar_hists: np.ndarray | None = index_data.get("pet_collar_hists")
    pet_collar_strengths: np.ndarray | None = index_data.get("pet_collar_strengths")

    if pet_embs.shape[0] == 0 or not indexed_files:
        return {pid: [] for pid in pet_refs}

    # Pre-index matched humans per filename for fast owner co-occurrence & spatial proximity lookup
    owners_by_file: dict[str, dict[str, list[float] | None]] = {}
    for hid, rows in human_matches.items():
        for r in rows:
            fn = r.get("filename")
            if fn:
                owners_by_file.setdefault(fn, {})[hid] = r.get("bbox_norm")

    # Pre-compute score table per detection so competing pets on the same crop can be resolved cleanly
    best_per_det: dict[int, tuple[str, float, str, list[str]]] = {}
    grey_floor = max(0.20, threshold - 0.10)

    # First evaluate all (pet_id, det_idx) pairs above grey_floor
    det_candidates: dict[int, list[tuple[str, float, str, list[str]]]] = {}
    for pid, ref in pet_refs.items():
        vecs = ref.get("vectors") or []
        if not vecs:
            continue
        ref_mat = np.stack([np.asarray(v, dtype=np.float32) for v in vecs], axis=0)
        sims = pet_embs @ ref_mat.T
        best_bio = np.max(sims, axis=1)

        use_collar = bool(ref.get("use_collar_cue", True))
        ref_collar = ref.get("collar_hist")
        ref_collar_str = float(ref.get("collar_strength", 0.0))
        owner_ids = list(ref.get("owner_person_ids") or [])

        cand_indices = np.where(best_bio >= grey_floor)[0]
        for det_idx_raw in cand_indices:
            det_idx = int(det_idx_raw)
            file_idx = int(pet_file_indices[det_idx])
            if file_idx < 0 or file_idx >= len(indexed_files):
                continue
            fname = indexed_files[file_idx]
            if allowed_filenames is not None and fname not in allowed_filenames:
                continue

            bio_sim = float(best_bio[det_idx])
            collar_delta = 0.0
            if (
                use_collar
                and ref_collar is not None
                and ref_collar_str >= 0.04
                and pet_collar_hists is not None
                and pet_collar_strengths is not None
                and det_idx < pet_collar_hists.shape[0]
                and float(pet_collar_strengths[det_idx]) >= 0.04
            ):
                csim = float(np.dot(pet_collar_hists[det_idx], ref_collar))
                raw_delta = (csim - 0.52) * 0.14
                collar_delta = max(-0.06, min(0.06, raw_delta))
                # Never block a strong biometric match if the animal changed or removed its collar
                if bio_sim >= threshold + 0.08 and collar_delta < 0.0:
                    collar_delta = 0.0

            owner_boost = 0.0
            matched_owners: list[str] = []
            if owner_ids and bio_sim >= threshold - 0.08:
                f_owners = owners_by_file.get(fname) or {}
                pet_bn = (
                    [float(v) for v in pet_bboxes_norm[det_idx][:4]]
                    if pet_bboxes_norm is not None and det_idx < pet_bboxes_norm.shape[0]
                    else None
                )
                for oid in owner_ids:
                    if oid not in f_owners:
                        continue
                    if oid in person_names and person_names[oid] not in matched_owners:
                        matched_owners.append(person_names[oid])
                    obn = f_owners[oid]
                    boost = 0.055
                    if pet_bn and obn and len(obn) == 4:
                        px = (pet_bn[0] + pet_bn[2]) / 2.0
                        py = (pet_bn[1] + pet_bn[3]) / 2.0
                        ox = (obn[0] + obn[2]) / 2.0
                        oy = min(1.0, (obn[1] + obn[3]) / 2.0 + (obn[3] - obn[1]) * 1.2)
                        dist = ((px - ox) ** 2 + (py - oy) ** 2) ** 0.5
                        if dist <= 0.42:
                            boost = 0.085
                    if boost > owner_boost:
                        owner_boost = boost

            eff_score = min(0.9999, bio_sim + collar_delta + owner_boost)
            if eff_score < threshold:
                continue

            if bio_sim >= threshold:
                reason = "biometric"
            elif owner_boost > 0.0 and bio_sim + collar_delta < threshold:
                reason = "owner_assisted"
            elif collar_delta > 0.0:
                reason = "collar_assisted"
            else:
                reason = "biometric"

            det_candidates.setdefault(det_idx, []).append((pid, eff_score, reason, matched_owners))

    # Each physical animal detection belongs to its highest-scoring pet identity (separates same-breed pairs)
    for det_idx, cands in det_candidates.items():
        cands.sort(key=lambda item: item[1], reverse=True)
        best_per_det[det_idx] = cands[0]

    matches_by_pet: dict[str, dict[str, dict[str, Any]]] = {pid: {} for pid in pet_refs}
    for det_idx, (pid, score, reason, matched_owners) in best_per_det.items():
        fname = indexed_files[int(pet_file_indices[det_idx])]
        prev = matches_by_pet[pid].get(fname)
        if prev is None or score > prev["score"]:
            bbox_vals = (
                [float(v) for v in pet_bboxes[det_idx][:4]]
                if pet_bboxes is not None and det_idx < pet_bboxes.shape[0]
                else None
            )
            bbox_norm_vals = (
                [round(float(v), 4) for v in pet_bboxes_norm[det_idx][:4]]
                if pet_bboxes_norm is not None and det_idx < pet_bboxes_norm.shape[0]
                else None
            )
            entry: dict[str, Any] = {
                "filename": fname,
                "score": round(score, 4),
                "co_match_ids": [],
                "match_reason": reason,
            }
            if matched_owners:
                entry["matched_owners"] = matched_owners
            if bbox_vals and bbox_vals[2] > bbox_vals[0] and bbox_vals[3] > bbox_vals[1]:
                entry["bbox"] = bbox_vals
            if bbox_norm_vals and bbox_norm_vals[2] > bbox_norm_vals[0] and bbox_norm_vals[3] > bbox_norm_vals[1]:
                entry["bbox_norm"] = bbox_norm_vals
            matches_by_pet[pid][fname] = entry

    output: dict[str, list[dict[str, Any]]] = {}
    for pid, fdict in matches_by_pet.items():
        output[pid] = sorted(fdict.values(), key=lambda r: r["score"], reverse=True)
    return output


def backfill_entity_references(person: dict[str, Any]) -> dict[str, Any]:
    """Analyze any pending_analysis reference photos once required models are installed."""
    pid = person["id"]
    kind = person.get("kind", "person")
    pdir = get_person_dir(pid)
    ref_cache = get_person_ref_cache_path(pid)
    emb_map = load_person_ref_embeddings(ref_cache)
    photos = [dict(ph) for ph in person.get("photos", [])]

    needs_work = any(
        ph.get("pending_analysis") or "faces" not in ph or ph.get("filename") not in emb_map
        for ph in photos
        if ph.get("filename") and (pdir / ph["filename"]).exists()
    )
    if not needs_work:
        return person

    dirty = False
    for ph in photos:
        fname = ph.get("filename")
        if not fname:
            continue
        fpath = pdir / fname
        if not fpath.exists():
            continue
        if ph.get("pending_analysis") or "faces" not in ph or fname not in emb_map:
            info = (
                pet_engine.analyze_reference_pets(fpath)
                if kind == "pet"
                else engine.analyze_reference_faces(fpath)
            )
            ph["face_count"] = info["face_count"]
            ph["faces"] = info["faces"]
            ph["det_score"] = info["det_score"]
            ph.pop("pending_analysis", None)
            emb_map[fname] = info["embeddings"]
            dirty = True

    if dirty:
        save_person_ref_embeddings(ref_cache, emb_map)

    resolved, _ = (
        resolve_pet_references(photos, emb_map)
        if kind == "pet"
        else resolve_person_references(photos, emb_map)
    )
    updated = save_person_photos(pid, resolved)
    return updated or person


def _merge_co_match_ids(raw_matches: dict[str, list[dict[str, Any]]]) -> None:
    file_to_entities: dict[str, list[str]] = {}
    for eid, rows in raw_matches.items():
        for r in rows:
            file_to_entities.setdefault(r["filename"], []).append(eid)
    for eid, rows in raw_matches.items():
        for r in rows:
            r["co_match_ids"] = [other for other in file_to_entities.get(r["filename"], []) if other != eid]


class JobState:
    def __init__(self, job_id: str, event_id: str, mode: str, force_reindex: bool = False) -> None:
        self.job_id = job_id
        self.event_id = event_id
        self.mode = mode  # "full" | "rematch"
        self.force_reindex = force_reindex
        self.face_detail = ""  # search detail in use; empty while unknown or when only pets are searched
        self.status = "running"  # running | completed | cancelled | error
        self.phase = "init"  # scrape | download | index | match | export | done
        self.message = "Initializing…"
        self.message_key = "job_msg_init"
        self.message_params: dict[str, Any] = {}
        self.current = 0
        self.total = 0
        self.error: str | None = None
        self.results: dict[str, Any] | None = None
        self.cancel_event = threading.Event()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "event_id": self.event_id,
            "mode": self.mode,
            "status": self.status,
            "phase": self.phase,
            "face_detail": self.face_detail,
            "message": self.message,
            "message_key": self.message_key,
            "message_params": dict(self.message_params),
            "current": self.current,
            "total": self.total,
            "error": self.error,
        }

    def update(
        self,
        *,
        status: str | None = None,
        phase: str | None = None,
        message: str | None = None,
        message_key: str | None = None,
        message_params: dict[str, Any] | None = None,
        current: int | None = None,
        total: int | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            if status is not None:
                self.status = status
            if phase is not None:
                self.phase = phase
            if message is not None:
                self.message = message
            if message_key is not None:
                self.message_key = message_key
                self.message_params = dict(message_params or {})
            elif message_params is not None:
                self.message_params = dict(message_params)
            if current is not None:
                self.current = current
            if total is not None:
                self.total = total
            if error is not None:
                self.error = error
            snap = self.snapshot()
            for q in list(self._subscribers):
                try:
                    q.put_nowait(snap)
                except queue.Full:
                    pass

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=100)
        with self._lock:
            q.put_nowait(self.snapshot())
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)


class PipelineManager:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}
        self._active_job_id: str | None = None
        self._lock = threading.Lock()

    def get_active_job_id(self) -> str | None:
        with self._lock:
            if self._active_job_id:
                job = self._jobs.get(self._active_job_id)
                if job and job.status == "running":
                    return self._active_job_id
                self._active_job_id = None
            return None

    def get_job(self, job_id: str) -> JobState | None:
        return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if not job or job.status != "running":
            return False
        job.cancel_event.set()
        job.update(message="Cancelling…", message_key="job_msg_cancelling")
        return True

    def start_job(self, event_id: str, mode: str = "full", force_reindex: bool = False) -> JobState:
        with self._lock:
            if self._active_job_id:
                active = self._jobs.get(self._active_job_id)
                if active and active.status == "running":
                    raise RuntimeError("Une recherche est déjà en cours.")
            job_id = f"job_{uuid.uuid4().hex[:10]}"
            job = JobState(job_id, event_id, mode, force_reindex=force_reindex)
            self._jobs[job_id] = job
            self._active_job_id = job_id

        t = threading.Thread(target=self._run_worker, args=(job,), daemon=True)
        t.start()
        return job

    def _run_worker(self, job: JobState) -> None:
        try:
            event = get_event(job.event_id)
            if not event:
                raise ValueError("Événement introuvable.")

            selected_ids: list[str] = event.get("selected_person_ids") or []
            people = [p for pid in selected_ids if (p := get_person(pid)) is not None]
            if not people:
                raise ValueError("Sélectionnez au moins une personne ou un animal avec des photos de référence.")

            settings = get_app_settings()
            pet_variant = settings.get("pet_reid_variant", "base")
            pet_engine.set_variant(pet_variant)
            face_detail = settings["face_search_detail"]

            human_people = [p for p in people if p.get("kind", "person") == "person"]
            pet_people = [p for p in people if p.get("kind") == "pet"]
            include_humans = bool(human_people)
            include_pets = bool(pet_people)
            if include_humans:
                job.face_detail = face_detail

            # Ensure ONLY models needed by selected entities are downloaded
            needed_models: list[str] = []
            if include_humans and not is_model_installed(HUMAN_MODEL_ID):
                needed_models.append(HUMAN_MODEL_ID)
            if include_pets:
                reid_id = pet_reid_id_for_variant(pet_variant)
                if not is_model_installed(PET_DETECTOR_ID):
                    needed_models.append(PET_DETECTOR_ID)
                if not is_model_installed(reid_id):
                    needed_models.append(reid_id)
            if needed_models:
                job.update(
                    phase="index",
                    message="Downloading required AI models…",
                    message_key="job_msg_dl_models_start",
                    current=0,
                    total=100,
                )
                model_manager.ensure_models_blocking(
                    needed_models,
                    on_progress=lambda snap: job.update(
                        phase="index",
                        message=f"Downloading AI models: {snap['overall_percent']:.0f}% ({snap['downloaded_mb']}/{snap['total_mb']} MB)",
                        message_key="job_msg_dl_models_progress",
                        message_params={
                            "pct": f"{snap['overall_percent']:.0f}",
                            "dl": snap["downloaded_mb"],
                            "tot": snap["total_mb"],
                        },
                        current=int(snap["overall_percent"]),
                        total=100,
                    ),
                )

            # Backfill any pending reference photos once models are ready
            people = [backfill_entity_references(p) for p in people]
            human_people = [p for p in people if p.get("kind", "person") == "person"]
            pet_people = [p for p in people if p.get("kind") == "pet"]

            # 1. Resolve source photos
            photo_map: dict[str, Path] = {}
            source_type = event.get("source_type", "url")
            source = (event.get("source") or "").strip()

            if job.mode == "rematch":
                is_zip_src = source_type == "folder" and bool(source) and Path(source).expanduser().suffix.lower() == ".zip"
                if source_type == "folder" and source and not is_zip_src:
                    photo_map = build_local_photo_map(source)
                else:
                    if not is_event_download_complete(event["id"]):
                        clear_event_cache(event["id"])
                        raise ValueError("Le cache précédent était incomplet (téléchargement interrompu). Lancez une recherche complète.")
                    photos_dir = get_event_photos_dir(event["id"])
                    photo_map = {
                        p.name: p
                        for p in sorted(photos_dir.iterdir())
                        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".part")
                    }
                emb_cache_path = get_event_embeddings_path(event["id"])
                index_data = None if job.force_reindex else engine.load_index(emb_cache_path)
                cached_modes = set(index_data.get("indexed_modes") or []) if index_data else set()
                cached_pet_var = (index_data.get("pet_variant") or "base") if index_data else "base"
                needs_bbox_refresh = bool(
                    include_humans
                    and index_data
                    and index_data["face_embeddings"].shape[0] > 0
                    and float(np.abs(index_data["face_bboxes"]).sum()) == 0.0
                )
                missing_mode = (
                    (include_humans and "human" not in cached_modes)
                    or (include_humans and index_data and cache_lacks_face_detail(index_data, face_detail))
                    or (include_pets and ("pet" not in cached_modes or cached_pet_var != pet_variant))
                )
                if (job.force_reindex or index_data is None or needs_bbox_refresh or missing_mode) and photo_map:
                    if job.force_reindex or needs_bbox_refresh:
                        emb_cache_path.unlink(missing_ok=True)
                    job.update(
                        phase="index",
                        message="Running AI analysis from cached photos…",
                        message_key="job_msg_index_cache",
                        current=0,
                        total=len(photo_map),
                    )
                    index_data = index_event_media(
                        photo_map,
                        emb_cache_path,
                        include_humans=include_humans,
                        include_pets=include_pets,
                        pet_variant=pet_variant,
                        face_detail=face_detail,
                        force_reindex=bool(job.force_reindex or needs_bbox_refresh),
                        on_progress=lambda cur, tot, name: job.update(
                            phase="index",
                            message=f"AI analysis: {cur}/{tot} ({name})",
                            message_key="job_msg_index_progress",
                            message_params={"cur": cur, "tot": tot, "name": name},
                            current=cur,
                            total=tot,
                        ),
                        cancel_event=job.cancel_event,
                    )
                    if job.cancel_event.is_set():
                        job.update(
                            status="cancelled",
                            message="Search cancelled (cache saved).",
                            message_key="job_msg_cancelled_cache",
                        )
                        return
                if not index_data or not photo_map:
                    raise ValueError("Aucun cache disponible pour cet événement. Lancez d'abord une recherche complète.")
            else:
                if not source:
                    raise ValueError("Veuillez renseigner l'URL du site ou le dossier source.")

                if source_type == "folder":
                    src_path = Path(source).expanduser()
                    if src_path.is_file() and src_path.suffix.lower() == ".zip":
                        expected_sig = build_event_source_signature(event)
                        cstate = get_event_cache_state(event["id"])
                        photos_dir = get_event_photos_dir(event["id"])
                        existing_cached = [
                            p
                            for p in sorted(photos_dir.iterdir())
                            if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".part")
                        ]
                        can_reuse_zip = (
                            bool(cstate.get("download_complete"))
                            and not cstate.get("source_changed")
                            and (cstate.get("source_signature") is None or cstate.get("source_signature") == expected_sig)
                            and len(existing_cached) > 0
                        )
                        if can_reuse_zip:
                            set_event_download_complete(event["id"], True, source_signature=expected_sig)
                            job.update(
                                phase="download",
                                message=f"Using {len(existing_cached)} cached HD photos…",
                                message_key="job_msg_reuse_cache",
                                message_params={"count": len(existing_cached)},
                                current=len(existing_cached),
                                total=len(existing_cached),
                            )
                            photo_map = {p.name: p for p in existing_cached}
                        else:
                            job.update(
                                phase="download",
                                message="Extracting ZIP archive…",
                                message_key="job_msg_extract_zip",
                                current=0,
                                total=0,
                            )
                            if not is_event_download_complete(event["id"]) or cstate.get("source_changed") or (
                                cstate.get("source_signature") not in (None, expected_sig)
                            ):
                                clear_event_cache(event["id"])
                            set_event_download_complete(event["id"], False, source_signature=expected_sig)
                            photos_dir = get_event_photos_dir(event["id"])
                            try:
                                extracted = extract_zip_source(
                                    src_path.resolve(),
                                    photos_dir,
                                    on_progress=lambda cur, tot, name: job.update(
                                        phase="download",
                                        message=f"Extracting ZIP: {cur}/{tot} ({name})",
                                        message_key="job_msg_extract_zip_progress",
                                        message_params={"cur": cur, "tot": tot, "name": name},
                                        current=cur,
                                        total=tot,
                                    ),
                                    cancel_event=job.cancel_event,
                                )
                            except Exception:
                                clear_event_cache(event["id"])
                                raise
                            if job.cancel_event.is_set():
                                clear_event_cache(event["id"])
                                job.update(
                                    status="cancelled",
                                    message="Search cancelled (partial cache cleared).",
                                    message_key="job_msg_cancelled_clean",
                                )
                                return
                            if not extracted:
                                clear_event_cache(event["id"])
                                raise ValueError("Aucune photo trouvée dans l'archive ZIP.")
                            set_event_download_complete(event["id"], True, source_signature=expected_sig)
                            photo_map = {p.name: p for p in extracted}
                    else:
                        job.update(
                            phase="scrape",
                            message="Reading local folder…",
                            message_key="job_msg_read_folder",
                            current=0,
                            total=0,
                        )
                        photo_map = build_local_photo_map(source)
                        if not photo_map:
                            raise ValueError("Aucune photo trouvée dans le dossier source.")
                else:
                    known_subs = event.get("subgalleries") or []
                    selected_subs = event.get("selected_subgalleries")
                    if known_subs and isinstance(selected_subs, list) and len(selected_subs) == 0:
                        raise ValueError("Aucune sous-galerie sélectionnée.")

                    expected_sig = build_event_source_signature(event)
                    cstate = get_event_cache_state(event["id"])
                    photos_dir = get_event_photos_dir(event["id"])
                    existing_cached = [
                        p
                        for p in sorted(photos_dir.iterdir())
                        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".part")
                    ]
                    can_reuse_url_cache = (
                        bool(cstate.get("download_complete"))
                        and not cstate.get("source_changed")
                        and (cstate.get("source_signature") is None or cstate.get("source_signature") == expected_sig)
                        and len(existing_cached) > 0
                    )
                    if can_reuse_url_cache:
                        set_event_download_complete(event["id"], True, source_signature=expected_sig)
                        job.update(
                            phase="download",
                            message=f"Using {len(existing_cached)} cached HD photos…",
                            message_key="job_msg_reuse_cache",
                            message_params={"count": len(existing_cached)},
                            current=len(existing_cached),
                            total=len(existing_cached),
                        )
                        photo_map = {p.name: p for p in existing_cached}
                    else:
                        job.update(
                            phase="scrape",
                            message="Extracting full-resolution photo links…",
                            message_key="job_msg_scrape_links",
                            current=0,
                            total=0,
                        )
                        urls, dl_session = extract_image_urls_with_session(
                            source,
                            access_code=event.get("access_code") or None,
                            quality=event.get("selected_quality") or "best",
                            subgalleries=selected_subs if (known_subs and selected_subs) else None,
                        )
                        if not urls:
                            raise ValueError("Aucune photo haute qualité trouvée sur cette page.")
                        if job.cancel_event.is_set():
                            job.update(status="cancelled", message="Search cancelled.", message_key="job_msg_cancelled")
                            return

                        job.update(
                            phase="download",
                            message=f"Downloading full-resolution photos ({len(urls)} photos)…",
                            message_key="job_msg_dl_start",
                            message_params={"total": len(urls)},
                            current=0,
                            total=len(urls),
                        )
                        if not is_event_download_complete(event["id"]) or cstate.get("source_changed") or (
                            cstate.get("source_signature") not in (None, expected_sig)
                        ):
                            clear_event_cache(event["id"])
                        set_event_download_complete(event["id"], False, source_signature=expected_sig)
                        photos_dir = get_event_photos_dir(event["id"])
                        try:
                            downloaded = download_images(
                                urls,
                                photos_dir,
                                max_workers=engine.hardware["download_workers"],
                                on_progress=lambda cur, tot, name: job.update(
                                    phase="download",
                                    message=f"HD download: {cur}/{tot} ({name})",
                                    message_key="job_msg_dl_progress",
                                    message_params={"cur": cur, "tot": tot, "name": name},
                                    current=cur,
                                    total=tot,
                                ),
                                cancel_event=job.cancel_event,
                                session=dl_session,
                            )
                        except Exception:
                            clear_event_cache(event["id"])
                            raise
                        if job.cancel_event.is_set():
                            clear_event_cache(event["id"])
                            job.update(
                                status="cancelled",
                                message="Search cancelled (partial cache cleared).",
                                message_key="job_msg_cancelled_clean",
                            )
                            return
                        if not downloaded:
                            clear_event_cache(event["id"])
                            raise ValueError("Impossible de télécharger les photos depuis cette URL.")
                        set_event_download_complete(event["id"], True, source_signature=expected_sig)
                        photo_map = {p.name: p for p in downloaded}

                # 2. Index faces & pets (cached incrementally)
                job.update(
                    phase="index",
                    message="Loading local AI models…",
                    message_key="job_msg_load_models",
                    current=0,
                    total=len(photo_map),
                )
                index_data = index_event_media(
                    photo_map,
                    get_event_embeddings_path(event["id"]),
                    include_humans=include_humans,
                    include_pets=include_pets,
                    pet_variant=pet_variant,
                    face_detail=face_detail,
                    on_progress=lambda cur, tot, name: job.update(
                        phase="index",
                        message=f"AI analysis: {cur}/{tot} ({name})",
                        message_key="job_msg_index_progress",
                        message_params={"cur": cur, "tot": tot, "name": name},
                        current=cur,
                        total=tot,
                    ),
                    cancel_event=job.cancel_event,
                )
                if job.cancel_event.is_set():
                    job.update(
                        status="cancelled",
                        message="Search cancelled (cache saved).",
                        message_key="job_msg_cancelled_cache",
                    )
                    return

            # 3. Encode references & match (humans first -> enables owner context for pets)
            job.update(
                phase="match",
                message="Encoding references and matching faces…",
                message_key="job_msg_match",
                current=0,
                total=len(people),
            )
            people_vectors: dict[str, list] = {}
            pet_refs: dict[str, dict[str, Any]] = {}
            person_names: dict[str, str] = {}
            all_owner_names: dict[str, str] = {p["id"]: p["name"] for p in people}

            # Also include linked owners even if not exported directly? Only if selected; check all known humans if needed
            for i, person in enumerate(people, start=1):
                pdir = get_person_dir(person["id"])
                ref_cache = get_person_ref_cache_path(person["id"])
                if person.get("kind") == "pet":
                    pref = pet_engine.build_pet_references_from_records(pdir, person.get("photos", []), ref_cache)
                    if pref["vectors"]:
                        pref["owner_person_ids"] = list(person.get("owner_person_ids") or [])
                        pref["use_collar_cue"] = bool(person.get("use_collar_cue", True))
                        pet_refs[person["id"]] = pref
                        person_names[person["id"]] = person["name"]
                else:
                    vecs = engine.build_person_vectors_from_records(pdir, person.get("photos", []), ref_cache)
                    if vecs:
                        people_vectors[person["id"]] = vecs
                        person_names[person["id"]] = person["name"]
                job.update(phase="match", current=i, total=len(people))

            if not people_vectors and not pet_refs:
                raise ValueError("Aucun visage ni animal valide détecté dans les photos de référence sélectionnées.")

            threshold = float(event.get("threshold", 0.42))
            allowed_fnames = set(photo_map.keys())
            raw_human_matches = (
                match_people(
                    index_data,
                    people_vectors,
                    threshold=threshold,
                    allowed_filenames=allowed_fnames,
                )
                if people_vectors
                else {}
            )

            # If a selected pet links to a human owner who wasn't selected for export, still use owner faces for context!
            owner_context_matches = dict(raw_human_matches)
            missing_owner_ids = {
                oid
                for pref in pet_refs.values()
                for oid in (pref.get("owner_person_ids") or [])
                if oid not in owner_context_matches
            }
            if missing_owner_ids and index_data["face_embeddings"].shape[0] > 0:
                extra_vecs: dict[str, list] = {}
                for oid in missing_owner_ids:
                    op = get_person(oid)
                    if op and op.get("kind", "person") == "person":
                        op = backfill_entity_references(op)
                        vecs = engine.build_person_vectors_from_records(
                            get_person_dir(oid),
                            op.get("photos", []),
                            get_person_ref_cache_path(oid),
                        )
                        if vecs:
                            extra_vecs[oid] = vecs
                            all_owner_names[oid] = op["name"]
                if extra_vecs:
                    owner_context_matches.update(
                        match_people(index_data, extra_vecs, threshold=threshold, allowed_filenames=allowed_fnames)
                    )

            pet_threshold = float(event.get("pet_threshold", 0.45))
            raw_pet_matches = (
                match_pets_with_context(
                    index_data,
                    pet_refs,
                    owner_context_matches,
                    all_owner_names,
                    threshold=pet_threshold,
                    allowed_filenames=allowed_fnames,
                )
                if pet_refs
                else {}
            )

            raw_matches: dict[str, list[dict[str, Any]]] = {**raw_human_matches, **raw_pet_matches}
            _merge_co_match_ids(raw_matches)

            total_detected = int(index_data["face_embeddings"].shape[0]) + int(
                index_data.get("pet_embeddings", np.zeros((0, 512), dtype=np.float32)).shape[0]
            )

            # 4. Export to <output_dir>/<event_name>/<person_name>/ with optional GPS EXIF
            results = export_matches(
                event=event,
                person_names=person_names,
                raw_matches=raw_matches,
                photo_map=photo_map,
                total_photos=len(photo_map),
                total_faces=total_detected,
                on_progress=lambda cur, tot, msg: job.update(
                    phase="export",
                    message=msg,
                    message_key="job_msg_export_progress",
                    message_params={"detail": msg},
                    current=cur,
                    total=tot,
                ),
                cancel_event=job.cancel_event,
            )

            if job.cancel_event.is_set():
                job.update(status="cancelled", message="Export cancelled.", message_key="job_msg_export_cancelled")
                return

            save_event_results(event["id"], results)
            update_event(event["id"], {"last_run_at": results["run_at"]})
            job.results = results
            total_hits = sum(len(p["matches"]) for p in results["people"].values())
            job.update(
                status="completed",
                phase="done",
                message=f"Done: {total_hits} match(es) exported.",
                message_key="job_msg_done",
                message_params={"hits": total_hits},
                current=1,
                total=1,
            )
            if event.get("cluster_mode", "cooccurring") != "off":
                def _prewarm_clusters(ev_snap: dict[str, Any]) -> None:
                    try:
                        from routes.results import _compute_event_clusters, warm_and_attach_cluster_avatars

                        _, cl_list = _compute_event_clusters(ev_snap)
                        if cl_list:
                            warm_and_attach_cluster_avatars(ev_snap, cl_list, attach_data_urls=False)
                    except Exception:
                        pass

                threading.Thread(target=_prewarm_clusters, args=(dict(event),), daemon=True).start()
        except Exception as exc:
            job.update(
                status="error",
                error=str(exc),
                message=f"Error: {exc}",
                message_key="job_msg_error",
                message_params={"detail": str(exc)},
            )
        finally:
            with self._lock:
                if self._active_job_id == job.job_id:
                    self._active_job_id = None


_BLUR_VARIANCE_THRESHOLD = 38.0
_DUPLICATE_DHASH_MAX_DIST = 5


def _get_oriented_size(img_path: Path) -> tuple[int, int]:
    """Return display (width, height) honoring EXIF orientation without decoding pixels."""
    with Image.open(img_path) as dim_im:
        iw, ih = dim_im.size
        try:
            exif = dim_im.getexif()
            orient = exif.get(274) if exif else None
            if orient in (5, 6, 7, 8):
                iw, ih = ih, iw
        except Exception:
            pass
    return iw, ih


def _compute_image_quality_metrics(img_path: Path) -> tuple[float, int]:
    """
    Compute (blur_variance, dhash_64) in one fast cross-platform pass.
    Uses reduced JPEG decode for large images and np.fromfile + cv2.imdecode for Unicode paths.
    """
    try:
        use_reduced = False
        try:
            with Image.open(img_path) as hdr:
                fmt = (hdr.format or "").upper()
                w, h = hdr.size
                if fmt in ("JPEG", "MPO") and max(w, h) >= 2400:
                    use_reduced = True
        except Exception:
            pass

        raw = np.fromfile(str(img_path), dtype=np.uint8)
        flag = cv2.IMREAD_REDUCED_GRAYSCALE_2 if use_reduced else cv2.IMREAD_GRAYSCALE
        img = cv2.imdecode(raw, flag)
        if img is None or img.size == 0:
            with Image.open(img_path) as pil_im:
                img = np.asarray(pil_im.convert("L"))
    except Exception:
        return (999.0, 0)

    h, w = img.shape[:2]
    max_side = max(h, w)
    if max_side > 360:
        scale = 360.0 / max_side
        small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = img
    blur_var = float(cv2.Laplacian(small, cv2.CV_64F).var())

    # 9x8 dHash -> 64-bit integer
    hash_img = cv2.resize(small, (9, 8), interpolation=cv2.INTER_AREA)
    diff = hash_img[:, 1:] > hash_img[:, :-1]
    dhash = 0
    for bit_idx, val in enumerate(diff.flatten()):
        if val:
            dhash |= 1 << bit_idx
    return (blur_var, dhash)


def _filter_person_matches(
    rows: list[dict[str, Any]],
    photo_map: dict[str, Path],
    metrics_cache: dict[str, tuple[float, int]],
    *,
    filter_blurry: bool,
    filter_duplicates: bool,
) -> tuple[list[dict[str, Any]], int, int]:
    if not rows or (not filter_blurry and not filter_duplicates):
        return rows, 0, 0

    def metrics_for(fname: str) -> tuple[float, int]:
        if fname not in metrics_cache:
            src = photo_map.get(fname)
            if src and src.exists():
                metrics_cache[fname] = _compute_image_quality_metrics(src)
            else:
                metrics_cache[fname] = (999.0, 0)
        return metrics_cache[fname]

    kept_after_blur: list[dict[str, Any]] = []
    blur_dropped = 0
    for r in rows:
        fname = r["filename"]
        blur_var, _ = metrics_for(fname)
        if filter_blurry and blur_var < _BLUR_VARIANCE_THRESHOLD:
            blur_dropped += 1
            continue
        kept_after_blur.append(r)

    if not filter_duplicates:
        return kept_after_blur, blur_dropped, 0

    # Group burst near-duplicates by perceptual dHash and keep the highest quality/confidence shot
    # Sort descending by composite quality so best shot becomes canonical anchor first
    def rank_key(r: dict[str, Any]) -> tuple[float, float]:
        bvar, _ = metrics_for(r["filename"])
        return (float(r.get("score", 0.0)), min(bvar, 500.0))

    candidates = sorted(kept_after_blur, key=rank_key, reverse=True)
    chosen_hashes: list[int] = []
    chosen_names: set[str] = set()
    dup_dropped = 0
    for r in candidates:
        _, dhash = metrics_for(r["filename"])
        if dhash != 0 and any((dhash ^ ch).bit_count() <= _DUPLICATE_DHASH_MAX_DIST for ch in chosen_hashes):
            dup_dropped += 1
            continue
        chosen_hashes.append(dhash)
        chosen_names.add(r["filename"])

    # Restore original ordering among chosen items
    final_rows = [r for r in kept_after_blur if r["filename"] in chosen_names]
    return final_rows, blur_dropped, dup_dropped


def _build_burst_groups(
    rows_all: list[dict[str, Any]],
    kept_filenames: set[str],
    metrics_cache: dict[str, tuple[float, int]],
    exif_dt_map: dict[str, str | None],
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, int, bool]]]:
    """
    Group burst near-duplicate shots per person (perceptual dHash <= 6 OR EXIF timestamp delta <= 2s).
    Returns:
      - burst_groups: {burst_id: {"best": fname, "members": [{filename, score, sharpness, kept}, ...]}}
      - file_to_burst: {filename: (burst_id, burst_size, is_best)}
    """
    if len(rows_all) < 2:
        return {}, {}

    from datetime import datetime as _dt

    def _parse_ts(val: str | None) -> float | None:
        if not val:
            return None
        try:
            return _dt.strptime(val[:19], "%Y-%m-%d %H:%M:%S").timestamp()
        except Exception:
            return None

    def _row_sharp(r: dict[str, Any]) -> float:
        s = r.get("sharpness")
        if s is not None and float(s) > 0:
            return float(s)
        return float(metrics_cache.get(r["filename"], (0.0, 0))[0])

    # Sort descending by composite quality so canonical anchor is the sharpest/best match
    ordered = sorted(rows_all, key=lambda r: (float(r.get("score", 0.0)), _row_sharp(r)), reverse=True)
    clusters: list[list[dict[str, Any]]] = []
    cluster_hashes: list[int] = []
    cluster_times: list[float | None] = []

    for r in ordered:
        fn = r["filename"]
        _, dh = metrics_cache.get(fn, (0.0, 0))
        ts = _parse_ts(exif_dt_map.get(fn))
        placed = False
        for c_idx, ch in enumerate(cluster_hashes):
            dh_close = dh != 0 and ch != 0 and (dh ^ ch).bit_count() <= (_DUPLICATE_DHASH_MAX_DIST + 1)
            ct = cluster_times[c_idx]
            ts_close = ts is not None and ct is not None and abs(ts - ct) <= 2.0
            if dh_close or (ts_close and (dh == 0 or ch == 0 or (dh ^ ch).bit_count() <= 14)):
                clusters[c_idx].append(r)
                placed = True
                break
        if not placed:
            clusters.append([r])
            cluster_hashes.append(dh)
            cluster_times.append(ts)

    burst_groups: dict[str, dict[str, Any]] = {}
    file_to_burst: dict[str, tuple[str, int, bool]] = {}
    b_counter = 0
    for members in clusters:
        if len(members) < 2:
            continue
        b_counter += 1
        bid = f"burst_{b_counter:03d}"
        best_fn = members[0]["filename"]
        member_list = []
        for m in members:
            fn = m["filename"]
            member_list.append(
                {
                    "filename": fn,
                    "score": round(float(m.get("score", 0.0)), 4),
                    "sharpness": round(_row_sharp(m), 2),
                    "kept": fn in kept_filenames,
                    "is_best": fn == best_fn,
                }
            )
            file_to_burst[fn] = (bid, len(members), fn == best_fn)
        burst_groups[bid] = {"burst_id": bid, "best": best_fn, "members": member_list}
    return burst_groups, file_to_burst


def _carry_review(event: dict[str, Any], prev_results: dict[str, Any]) -> dict[str, Any]:
    """
    What the user already sorted in earlier searches of the same gallery, per person:
      - "seen": photos already proposed, so that only the others are flagged as new;
      - "removed": matches the user took out, which must not come back.
    File names only identify a photo within one gallery, hence "source".
    """
    source = [event.get("source_type") or "url", (event.get("source") or "").strip()]
    prev = prev_results.get("review") or {}
    if prev.get("source", source) != source:
        return {"source": source, "seen": {}, "removed": {}}
    seen = {pid: set(names) for pid, names in (prev.get("seen") or {}).items()}
    for pid, entry in (prev_results.get("people") or {}).items():
        seen.setdefault(pid, set()).update(
            m["filename"] for m in entry.get("matches") or [] if not m.get("is_new")
        )
    return {
        "source": source,
        "seen": {pid: sorted(names) for pid, names in seen.items()},
        "removed": {pid: list(rows) for pid, rows in (prev.get("removed") or {}).items()},
    }


def export_single_photo(event: dict[str, Any], src: Path, dst: Path) -> None:
    """Copy one photo to an output folder with the same place and date as a complete export."""
    source = (event.get("source") or "").strip()
    if event.get("source_type") == "folder" and Path(source).expanduser().is_dir():
        names = list(build_local_photo_map(source))
    else:
        names = [p.name for p in get_event_photos_dir(event["id"]).iterdir() if not p.name.startswith(".")]
    index, total = build_chronological_positions(names).get(dst.name, (0, 1))
    loc = event.get("location") or {}
    plan = prepare_metadata_plan(
        src,
        lat=loc.get("lat"),
        lon=loc.get("lon"),
        apply_gps_if_missing=bool(loc.get("apply_if_missing", True)),
        gps_mode=loc.get("gps_mode") if loc.get("gps_mode") in ("hybrid", "overwrite") else "hybrid",
        date_config=event.get("date_config") or None,
        photo_index=index,
        total_photos=total,
    )
    write_prepared_metadata(src, dst, plan)


def export_matches(
    *,
    event: dict[str, Any],
    person_names: dict[str, str],
    raw_matches: dict[str, list[dict[str, Any]]],
    photo_map: dict[str, Path],
    total_photos: int,
    total_faces: int,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """
    Copy matched high-res photos into <output_dir>/<event_name>/<person_name>/.
    If a photo matches multiple people, it is copied into EVERY matched person's folder.
    Safely removes previously Focal-exported files that no longer match.
    Photos the user removed stay out, and those never proposed before carry "is_new".
    """
    output_base = Path(event["output_dir"]).expanduser()
    event_folder = output_base / sanitize_folder_name(event["name"], fallback="Evenement")
    loc = event.get("location") or {}
    lat = loc.get("lat")
    lon = loc.get("lon")
    apply_gps = bool(loc.get("apply_if_missing", True))
    gps_mode = loc.get("gps_mode") if loc.get("gps_mode") in ("hybrid", "overwrite") else "hybrid"
    date_config = event.get("date_config") or None

    photo_positions = build_chronological_positions(list(photo_map.keys()))
    photo_count = max(len(photo_map), 1)

    prev_results = load_event_results(event["id"]) or {}
    prev_people = prev_results.get("people") or {}
    review = _carry_review(event, prev_results)
    # A first search has nothing to be compared with: every photo would be new
    flag_new = bool(review["seen"])
    removed_names = {pid: {m["filename"] for m in rows} for pid, rows in review["removed"].items()}

    filter_blurry = bool(event.get("filter_blurry", False))
    filter_duplicates = bool(event.get("filter_duplicates", False))
    metrics_cache: dict[str, tuple[float, int]] = {}
    unique_q_files = {
        r["filename"]: photo_map[r["filename"]]
        for pid in person_names
        for r in raw_matches.get(pid, [])
        if r.get("filename") in photo_map and photo_map[r["filename"]].exists()
    }
    if len(unique_q_files) > 1:
        q_workers = max(2, min(engine.hardware.get("decode_workers", 4), len(unique_q_files)))
        with ThreadPoolExecutor(max_workers=q_workers) as pool:
            futs = {pool.submit(_compute_image_quality_metrics, p): fn for fn, p in unique_q_files.items()}
            for fut in as_completed(futs):
                metrics_cache[futs[fut]] = fut.result()
    elif len(unique_q_files) == 1:
        only_fn, only_p = next(iter(unique_q_files.items()))
        metrics_cache[only_fn] = _compute_image_quality_metrics(only_p)

    filtered_blur_files: set[str] = set()
    filtered_dup_files: set[str] = set()

    filtered_raw: dict[str, list[dict[str, Any]]] = {}
    for pid in person_names:
        rows_in = raw_matches.get(pid, [])
        kept, n_blur, n_dup = _filter_person_matches(
            rows_in,
            photo_map,
            metrics_cache,
            filter_blurry=filter_blurry,
            filter_duplicates=filter_duplicates,
        )
        removed = removed_names.get(pid)
        if removed:
            # Duplicates of a removed photo stay hidden too, except one the user had chosen instead
            first_choice = {r["filename"] for r in kept}
            shown = {m["filename"] for m in (prev_people.get(pid) or {}).get("matches") or []}
            rows_in = [r for r in rows_in if r["filename"] not in removed]
            kept, n_blur, n_dup = _filter_person_matches(
                rows_in,
                photo_map,
                metrics_cache,
                filter_blurry=filter_blurry,
                filter_duplicates=filter_duplicates,
            )
            kept = [r for r in kept if r["filename"] in first_choice or r["filename"] in shown]
        filtered_raw[pid] = kept
        if n_blur > 0 or n_dup > 0:
            kept_set = {r["filename"] for r in kept}
            for r in rows_in:
                fn = r["filename"]
                if fn not in kept_set:
                    bvar, _ = metrics_cache.get(fn, (999.0, 0))
                    if filter_blurry and bvar < _BLUR_VARIANCE_THRESHOLD:
                        filtered_blur_files.add(fn)
                    else:
                        filtered_dup_files.add(fn)

    # Precompute EXIF metadata plan once per unique matched filename (avoids redundant EXIF loads on shared photos)
    unique_plans: dict[str, dict[str, Any]] = {}
    unique_fnames: dict[str, Path] = {}
    for pid in person_names:
        for r in filtered_raw.get(pid, []):
            fn = r["filename"]
            src = photo_map.get(fn)
            if src and src.exists() and fn not in unique_fnames:
                unique_fnames[fn] = src

    export_workers = max(2, min(engine.hardware.get("export_workers", 4), max(1, len(unique_fnames))))
    if unique_fnames:
        with ThreadPoolExecutor(max_workers=export_workers) as pool:
            plan_futs = {
                pool.submit(
                    prepare_metadata_plan,
                    src,
                    lat=lat,
                    lon=lon,
                    apply_gps_if_missing=apply_gps,
                    gps_mode=gps_mode,
                    date_config=date_config,
                    photo_index=photo_positions.get(fn, (0, photo_count))[0],
                    total_photos=photo_positions.get(fn, (0, photo_count))[1],
                ): fn
                for fn, src in unique_fnames.items()
            }
            for fut in as_completed(plan_futs):
                unique_plans[plan_futs[fut]] = fut.result()

    total_ops = sum(len(rows) for rows in filtered_raw.values())
    done_ops = 0
    progress_lock = threading.Lock()
    size_cache: dict[str, tuple[int, int]] = {}

    unique_meta: dict[str, dict[str, Any]] = {}
    people_results: dict[str, Any] = {}

    def _export_one_row(person_name: str, person_dir: Path, r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        nonlocal done_ops
        if cancel_event and cancel_event.is_set():
            return None
        fname = r["filename"]
        src = unique_fnames.get(fname)
        plan = unique_plans.get(fname)
        if not src or plan is None:
            return None
        dst = person_dir / fname
        meta = write_prepared_metadata(src, dst, plan)
        shared_names = [
            person_names[cid]
            for cid in r.get("co_match_ids", [])
            if cid in person_names and fname not in removed_names.get(cid, ())
        ]

        bbox_norm: list[float] | None = None
        precomputed_bn = r.get("bbox_norm")
        if isinstance(precomputed_bn, (list, tuple)) and len(precomputed_bn) == 4:
            if float(precomputed_bn[2]) > float(precomputed_bn[0]) and float(precomputed_bn[3]) > float(precomputed_bn[1]):
                bbox_norm = [round(float(v), 4) for v in precomputed_bn]
        if bbox_norm is None:
            raw_bbox = r.get("bbox")
            if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
                try:
                    if fname not in size_cache:
                        size_cache[fname] = _get_oriented_size(src)
                    iw, ih = size_cache[fname]
                    if iw > 0 and ih > 0:
                        x1 = max(0.0, min(1.0, float(raw_bbox[0]) / iw))
                        y1 = max(0.0, min(1.0, float(raw_bbox[1]) / ih))
                        x2 = max(0.0, min(1.0, float(raw_bbox[2]) / iw))
                        y2 = max(0.0, min(1.0, float(raw_bbox[3]) / ih))
                        if x2 > x1 and y2 > y1:
                            bbox_norm = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
                except Exception:
                    bbox_norm = None

        sharp_val = r.get("sharpness")
        if sharp_val is None or float(sharp_val) <= 0.0:
            sharp_val = round(float(metrics_cache.get(fname, (0.0, 0))[0]), 2)
        match_entry: dict[str, Any] = {
            "filename": fname,
            "score": r["score"],
            "sharpness": round(float(sharp_val), 2),
            "gps_status": meta["gps_status"],
            "date_status": meta["date_status"],
            "exif_datetime": meta["exif_datetime"],
            "output_path": str(dst),
            "shared_with": shared_names,
        }
        if bbox_norm is not None:
            match_entry["bbox_norm"] = bbox_norm
        if r.get("match_reason"):
            match_entry["match_reason"] = r["match_reason"]
        if r.get("matched_owners"):
            match_entry["matched_owners"] = list(r["matched_owners"])

        with progress_lock:
            done_ops += 1
            if on_progress:
                on_progress(done_ops, max(total_ops, 1), f"{person_name} — {fname}")

        return match_entry, {
            "gps_status": meta["gps_status"],
            "date_status": meta["date_status"],
            "shared": bool(shared_names),
        }

    used_dirs = {event_folder / sanitize_folder_name(n, fallback="Personne") for n in person_names.values()}

    for pid, person_name in person_names.items():
        rows = filtered_raw.get(pid, [])
        person_dir = event_folder / sanitize_folder_name(person_name, fallback="Personne")

        # Clean only previously exported files by Focal that are no longer in current matches
        new_filenames = {r["filename"] for r in rows}
        prev_exported = prev_people.get(pid, {}).get("exported_filenames") or []
        if person_dir.exists():
            for old_fname in prev_exported:
                if old_fname not in new_filenames:
                    stale = person_dir / old_fname
                    if stale.exists() and stale.is_file():
                        stale.unlink(missing_ok=True)

        valid_rows = [r for r in rows if r["filename"] in unique_fnames]
        if valid_rows and not (cancel_event and cancel_event.is_set()):
            person_dir.mkdir(parents=True, exist_ok=True)

        exported_matches = []
        exported_filenames = []
        if valid_rows:
            if len(valid_rows) == 1:
                ordered_results = [_export_one_row(person_name, person_dir, valid_rows[0])]
            else:
                ordered_results = [None] * len(valid_rows)
                with ThreadPoolExecutor(max_workers=min(export_workers, len(valid_rows))) as pool:
                    fut_to_idx = {
                        pool.submit(_export_one_row, person_name, person_dir, r): i
                        for i, r in enumerate(valid_rows)
                    }
                    for fut in as_completed(fut_to_idx):
                        ordered_results[fut_to_idx[fut]] = fut.result()

            for item in ordered_results:
                if item is None:
                    continue
                match_entry, u_meta = item
                fname = match_entry["filename"]
                unique_meta.setdefault(fname, u_meta)
                exported_matches.append(match_entry)
                exported_filenames.append(fname)

        # Renamed since the last search: remove our copies from the old folder, only once they are in the new one
        old_folder = str(prev_people.get(pid, {}).get("folder_path") or "")
        old_dir = Path(old_folder) if old_folder else person_dir
        # samefile: "alex" and "Alex" are the same folder on macOS and Windows
        if (
            old_dir.parent == event_folder
            and old_dir.is_dir()
            and not any(d.exists() and old_dir.samefile(d) for d in used_dirs)
        ):
            for fname in set(prev_exported) & set(exported_filenames):
                (old_dir / fname).unlink(missing_ok=True)
            if not any(old_dir.iterdir()):
                old_dir.rmdir()

        if person_dir.exists() and not any(person_dir.iterdir()):
            person_dir.rmdir()

        if flag_new:
            already_seen = set(review["seen"].get(pid, ()))
            for me in exported_matches:
                if me["filename"] not in already_seen:
                    me["is_new"] = True

        exif_dt_map = {fn: unique_plans[fn].get("exif_datetime") for fn in unique_plans}
        burst_groups, file_to_burst = _build_burst_groups(
            raw_matches.get(pid, []),
            set(exported_filenames),
            metrics_cache,
            exif_dt_map,
        )
        for me in exported_matches:
            b_info = file_to_burst.get(me["filename"])
            if b_info:
                me["burst_group_id"] = b_info[0]
                me["burst_size"] = b_info[1]
                me["is_burst_best"] = b_info[2]

        people_results[pid] = {
            "person_id": pid,
            "person_name": person_name,
            "folder_path": str(person_dir) if exported_filenames else "",
            "matches": exported_matches,
            "exported_filenames": exported_filenames,
            "burst_groups": burst_groups,
        }

    if event_folder.exists() and not any(event_folder.iterdir()):
        event_folder.rmdir()

    # Build rich metadata recap across all unique matched photos
    gps_counts = {"injected": 0, "overwritten": 0, "kept_existing": 0, "skipped": 0}
    date_counts = {"kept_existing": 0, "date_fixed_time_kept": 0, "date_interpolated": 0, "skipped": 0}
    shared_unique = 0
    for um in unique_meta.values():
        gs = um["gps_status"]
        if gs in gps_counts:
            gps_counts[gs] += 1
        ds = um["date_status"]
        if ds in date_counts:
            date_counts[ds] += 1
        if um["shared"]:
            shared_unique += 1

    gps_applied = gps_counts["injected"] + gps_counts["overwritten"]
    gps_enabled = bool(apply_gps and lat is not None and lon is not None)
    if not gps_enabled:
        gps_outcome = "disabled"
    elif gps_applied > 0 and gps_counts["kept_existing"] > 0:
        gps_outcome = "hybrid"
    elif gps_applied > 0:
        gps_outcome = "from_settings"
    elif gps_counts["kept_existing"] > 0:
        gps_outcome = "from_photos"
    else:
        gps_outcome = "disabled"

    date_enabled = bool(date_config and date_config.get("enabled") and date_config.get("start_date"))
    date_applied = date_counts["date_fixed_time_kept"] + date_counts["date_interpolated"]
    if not date_enabled:
        date_outcome = "disabled"
    elif date_applied > 0 and date_counts["kept_existing"] > 0:
        date_outcome = "hybrid"
    elif date_applied > 0:
        date_outcome = "from_settings"
    elif date_counts["kept_existing"] > 0:
        date_outcome = "from_photos"
    else:
        date_outcome = "disabled"

    date_window = ""
    if date_enabled and date_config:
        sd = date_config.get("start_date", "")
        st = date_config.get("start_time", "20:00")
        ed = date_config.get("end_date") or sd
        et = date_config.get("end_time", st)
        date_window = f"{sd} {st} → {ed} {et}"

    metadata_summary = {
        "unique_matched_photos": len(unique_meta),
        "total_exported_copies": sum(len(p["matches"]) for p in people_results.values()),
        "shared_photos": shared_unique,
        "filtered_blurry": len(filtered_blur_files),
        "filtered_duplicates": len(filtered_dup_files),
        "gps": {
            "enabled": gps_enabled,
            "mode": gps_mode,
            "configured_label": (loc.get("label") or "").strip(),
            "injected": gps_counts["injected"],
            "overwritten": gps_counts["overwritten"],
            "kept_existing": gps_counts["kept_existing"],
            "skipped": gps_counts["skipped"],
            "outcome": gps_outcome,
        },
        "date": {
            "enabled": date_enabled,
            "mode": (date_config or {}).get("mode", "fix_missing_or_suspect"),
            "configured_window": date_window,
            "kept_existing": date_counts["kept_existing"],
            "fixed_time_kept": date_counts["date_fixed_time_kept"],
            "interpolated": date_counts["date_interpolated"],
            "skipped": date_counts["skipped"],
            "outcome": date_outcome,
        },
    }

    return {
        "event_id": event["id"],
        "event_name": event["name"],
        "event_folder": str(event_folder),
        "threshold": float(event.get("threshold", 0.42)),
        "pet_threshold": float(event.get("pet_threshold", 0.45)),
        "total_photos": total_photos,
        "total_faces": total_faces,
        "run_at": now_iso(),
        "metadata_summary": metadata_summary,
        "review": review,
        "people": people_results,
    }


pipeline = PipelineManager()
