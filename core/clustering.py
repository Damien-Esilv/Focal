"""Fast local clustering of unknown faces from already-cached event embeddings."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / max(1e-6, area_a + area_b - inter)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return (mat / norms).astype(np.float32)


def cluster_unknown_faces(
    index_data: dict[str, Any] | None,
    matched_results: dict[str, Any] | None,
    *,
    mode: str = "cooccurring",
    sim_threshold: float = 0.50,
    min_cluster_size: int = 2,
    max_clusters: int = 40,
    known_ref_embeddings: np.ndarray | None = None,
    known_sim_threshold: float = 0.48,
) -> list[dict[str, Any]]:
    """
    Cluster recurring unknown faces directly from cached embeddings.npz (<50ms on ~5,000 faces).

    Modes:
      - 'off': disabled (returns []).
      - 'cooccurring': only unknown faces appearing on photos where at least one matched person is present.
      - 'all': all unmatched faces across the entire event.
    """
    mode_norm = (mode or "off").strip().lower()
    if mode_norm == "off" or not index_data:
        return []

    indexed_files: list[str] = list(index_data.get("indexed_files") or [])
    face_file_indices = np.asarray(index_data.get("face_file_indices", []), dtype=np.int32)
    face_embeddings = np.asarray(index_data.get("face_embeddings", np.zeros((0, 512), dtype=np.float32)), dtype=np.float32)
    face_bboxes_norm = index_data.get("face_bboxes_norm")
    face_scores = np.asarray(index_data.get("face_scores", []), dtype=np.float32)
    face_sharpness = index_data.get("face_sharpness")
    face_frontality = index_data.get("face_frontality")

    n_faces = face_embeddings.shape[0]
    if n_faces == 0 or not indexed_files or face_bboxes_norm is None or face_bboxes_norm.shape[0] != n_faces:
        return []

    # Build lookup of matched filenames & matched face bboxes so we exclude already-known faces
    matched_bboxes_by_file: dict[str, list[list[float]]] = {}
    people_map = (matched_results or {}).get("people") or {}
    for p_entry in people_map.values():
        for m in p_entry.get("matches") or []:
            fname = m.get("filename")
            if not fname:
                continue
            matched_bboxes_by_file.setdefault(fname, [])
            bn = m.get("bbox_norm")
            if isinstance(bn, list) and len(bn) == 4:
                matched_bboxes_by_file[fname].append([float(v) for v in bn])

    matched_filenames = set(matched_bboxes_by_file.keys())
    if mode_norm == "cooccurring" and not matched_filenames:
        return []

    # Optional matrix of normalized reference embeddings for all already-saved people
    max_known_sims: np.ndarray | None = None
    if known_ref_embeddings is not None:
        arr = np.asarray(known_ref_embeddings, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] > 0:
            known_ref_mat = _normalize_rows(arr)
            norm_all = _normalize_rows(face_embeddings)
            max_known_sims = np.max(norm_all @ known_ref_mat.T, axis=1)

    # Collect per-file local face index for each global face position
    local_idx_counter: dict[int, int] = {}
    cand_global_indices: list[int] = []
    cand_meta: list[dict[str, Any]] = []

    for g_idx in range(n_faces):
        f_idx = int(face_file_indices[g_idx])
        if f_idx < 0 or f_idx >= len(indexed_files):
            continue
        local_face_idx = local_idx_counter.get(f_idx, 0)
        local_idx_counter[f_idx] = local_face_idx + 1

        fname = indexed_files[f_idx]
        if mode_norm == "cooccurring" and fname not in matched_filenames:
            continue

        bn = [round(float(v), 5) for v in face_bboxes_norm[g_idx][:4].tolist()]
        if bn[2] <= bn[0] or bn[3] <= bn[1]:
            continue

        det_score = float(face_scores[g_idx]) if g_idx < len(face_scores) else 0.0
        if det_score < 0.55:
            continue

        # Skip faces already matched to any known person on this photo
        known_boxes = matched_bboxes_by_file.get(fname)
        if known_boxes and any(_bbox_iou(bn, kb) >= 0.40 for kb in known_boxes):
            continue

        # Skip faces matching any already-saved person's reference embeddings (e.g. freshly promoted clusters)
        if max_known_sims is not None and float(max_known_sims[g_idx]) >= known_sim_threshold:
            continue

        sharp = float(face_sharpness[g_idx]) if (face_sharpness is not None and g_idx < len(face_sharpness)) else 0.0
        front = float(face_frontality[g_idx]) if (face_frontality is not None and g_idx < len(face_frontality)) else 0.0
        area = max(0.0, (bn[2] - bn[0]) * (bn[3] - bn[1]))
        det_norm = max(0.0, min(1.0, (det_score - 0.50) / 0.40))
        sharp_norm = min(1.0, math.log1p(max(0.0, sharp)) / math.log1p(500.0))
        size_norm = min(1.0, math.sqrt(max(0.0, area)) / 0.14)
        border_pen = -0.40 if (bn[0] < 0.015 or bn[1] < 0.015 or bn[2] > 0.985 or bn[3] > 0.985) else 0.0
        rank_quality = (
            (front * 3.0 if front > 0.0 else 0.0)
            + det_norm * 2.5
            + size_norm * 1.4
            + sharp_norm * 0.7
            + border_pen
        )
        cand_global_indices.append(g_idx)
        cand_meta.append(
            {
                "global_idx": g_idx,
                "filename": fname,
                "bbox_norm": bn,
                "face_idx": local_face_idx,
                "det_score": round(det_score, 4),
                "sharpness": round(sharp, 2),
                "frontality": round(front, 4),
                "det_norm": det_norm,
                "sharp_norm": sharp_norm,
                "size_norm": size_norm,
                "border_pen": border_pen,
                "rank_quality": round(rank_quality, 4),
            }
        )

    if len(cand_global_indices) < min_cluster_size:
        return []

    # Sort candidates by quality descending so cluster centroids seed from sharpest/clearest faces
    order = sorted(range(len(cand_meta)), key=lambda i: cand_meta[i]["rank_quality"], reverse=True)
    embs = _normalize_rows(face_embeddings[cand_global_indices])

    # Greedy centroid clustering with pre-allocated centroid buffer (zero per-step reallocation)
    clusters_members: list[list[int]] = []
    clusters_files: list[set[str]] = []
    cent_buf = np.empty((len(order), embs.shape[1]), dtype=np.float32)
    n_clusters = 0

    cohesion_thresh = max(0.42, float(sim_threshold))

    for pos in order:
        vec = embs[pos]
        fname = cand_meta[pos]["filename"]
        best_c = -1
        best_sim = -1.0

        if n_clusters > 0:
            sims = cent_buf[:n_clusters] @ vec
            c_idx = int(np.argmax(sims))
            sim_val = float(sims[c_idx])
            # Don't put two different faces from the exact same photo in the same person cluster
            if sim_val >= cohesion_thresh and fname not in clusters_files[c_idx]:
                best_c = c_idx
                best_sim = sim_val

        if best_c >= 0 and best_sim >= cohesion_thresh:
            members = clusters_members[best_c]
            members.append(pos)
            clusters_files[best_c].add(fname)
            # Update running normalized centroid
            new_cent = np.mean(embs[members], axis=0)
            norm = float(np.linalg.norm(new_cent))
            cent_buf[best_c] = (new_cent / norm).astype(np.float32) if norm > 1e-8 else vec
        else:
            clusters_members.append([pos])
            cent_buf[n_clusters] = vec
            n_clusters += 1
            clusters_files.append({fname})

    # Format valid clusters sorted by distinct photo count descending, picking the most frontal unobstructed face
    out_clusters: list[dict[str, Any]] = []
    for c_idx, members in enumerate(clusters_members):
        if len(members) < min_cluster_size:
            continue
        cent = cent_buf[c_idx]
        scored_faces: list[tuple[float, dict[str, Any]]] = []
        for p in members:
            meta = cand_meta[p]
            centroid_sim = float(embs[p] @ cent)
            front = meta["frontality"]
            if front > 0.0:
                avatar_score = (
                    front * 3.2
                    + meta["det_norm"] * 2.5
                    + centroid_sim * 2.4
                    + meta["size_norm"] * 1.4
                    + meta["sharp_norm"] * 0.7
                    + meta["border_pen"]
                )
            else:
                avatar_score = (
                    meta["det_norm"] * 3.0
                    + centroid_sim * 2.8
                    + meta["size_norm"] * 1.6
                    + meta["sharp_norm"] * 0.7
                    + meta["border_pen"]
                )
            scored_faces.append((avatar_score, meta))
        scored_faces.sort(key=lambda pair: pair[0], reverse=True)
        faces_list = [meta for _, meta in scored_faces]
        rep = faces_list[0]
        out_clusters.append(
            {
                "photo_count": len(faces_list),
                "sample_filename": rep["filename"],
                "sample_bbox_norm": rep["bbox_norm"],
                "sample_face_idx": rep["face_idx"],
                "faces": [
                    {
                        "filename": f["filename"],
                        "bbox_norm": f["bbox_norm"],
                        "face_idx": f["face_idx"],
                        "det_score": f["det_score"],
                        "sharpness": f["sharpness"],
                    }
                    for f in faces_list
                ],
            }
        )

    out_clusters.sort(key=lambda c: (c["photo_count"], c["faces"][0]["sharpness"] if c["faces"] else 0.0), reverse=True)
    out_clusters = out_clusters[:max_clusters]
    for idx, cl in enumerate(out_clusters, start=1):
        cl["cluster_id"] = f"clu_{idx:02d}"
    return out_clusters
