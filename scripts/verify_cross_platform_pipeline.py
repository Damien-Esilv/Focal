#!/usr/bin/env python3
"""
Focal Cross-Platform End-to-End AI Pipeline Verification
--------------------------------------------------------
Runs the REAL Focal AI pipeline (no mocks) against real solo & multi-face group
photos using the active ONNX Runtime backend (CoreML on macOS, OpenVINO/CPU on
x86_64 Linux/Windows, or a staged RuntimePack via --runtime-pack-dir):
  1. Runtime pack bootstrap + isolated CNN & model probe (`run_runtime_probe`)
  2. FaceEngine (`buffalo_l`: SCRFD + ArcFace) on 0-face, 1-face, and 6-face group photos
  3. Reference resolution + `index_event_media` + `match_people` + unknown face clustering
  4. `export_matches` with GPS/EXIF metadata pipeline
  5. PetEngine detector smoke test (when `mdv6-yolov9c-int8.onnx` is present)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _locate_sample_group_image() -> Path:
    """Locate bundled real multi-face group photo shipped inside insightface."""
    import insightface

    img_dir = Path(insightface.__file__).resolve().parent / "data" / "images"
    group = img_dir / "t1.jpg"
    if not group.is_file():
        raise FileNotFoundError(f"Expected sample group image in {img_dir}")
    return group


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Focal end-to-end AI pipeline with real ONNX models")
    parser.add_argument("--runtime-pack-dir", default="", help="Optional extracted runtime pack dir to activate before ORT import")
    parser.add_argument("--expect-provider", default="", help="Optional expected ONNX Runtime ExecutionProvider")
    parser.add_argument("--models-dir", default="", help="Optional pre-downloaded data/models root to reuse")
    args = parser.parse_args()

    t_start = time.perf_counter()

    # Bootstrap runtime pack BEFORE importing onnxruntime/app
    if args.runtime_pack_dir:
        from core.runtime_bootstrap import activate_runtime_pack_dir, run_runtime_probe

        pack_path = Path(args.runtime_pack_dir).resolve()
        if args.expect_provider:
            rc = run_runtime_probe(pack_path, args.expect_provider)
            if rc != 0:
                print(f"[FAIL] run_runtime_probe({args.expect_provider}) returned exit code {rc}")
                return rc
            print(f"[OK] run_runtime_probe({args.expect_provider}) passed")
        activate_runtime_pack_dir(pack_path)

    with tempfile.TemporaryDirectory(prefix="focal-e2e-verify-") as tmp:
        tmp_root = Path(tmp)
        os.environ["FOCAL_DATA_DIR"] = str(tmp_root / "data")
        os.environ["FOCAL_NO_AUTO_SHUTDOWN"] = "1"

        import cv2
        import numpy as np
        import onnxruntime as ort

        import core.config as cfg

        # Reuse pre-downloaded models (avoid 325 MB download inside container)
        models_src = Path(args.models_dir).resolve() if args.models_dir else (PROJECT_ROOT / "data" / "models")
        if models_src.is_dir():
            cfg.MODELS_DIR = models_src
            cfg.INSIGHTFACE_ROOT = models_src / "insightface"
            cfg.BUFFALO_DIR = cfg.INSIGHTFACE_ROOT / "models" / "buffalo_l"

        print(
            f"[INFO] Python {sys.version.split()[0]} · ORT {ort.__version__} · "
            f"available_providers={ort.get_available_providers()}"
        )

        from core.clustering import cluster_unknown_faces
        from core.face_engine import FaceEngine, match_people, resolve_person_references
        from core.model_hub import HUMAN_MODEL_ID, PET_DETECTOR_ID, is_model_installed
        from core.pipeline import export_matches, index_event_media

        if not is_model_installed(HUMAN_MODEL_ID):
            print(f"[FAIL] buffalo_l not found in {cfg.BUFFALO_DIR}")
            return 2

        eng = FaceEngine()
        eng.ensure_loaded()
        print(f"[OK] FaceEngine loaded: active_provider={eng.active_provider} ({eng.status['active_label']})")
        if args.expect_provider and eng.active_provider != args.expect_provider:
            print(f"[FAIL] Expected provider {args.expect_provider}, got {eng.active_provider}")
            return 3

        group_src = _locate_sample_group_image()
        photos_dir = tmp_root / "event_photos"
        photos_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(group_src, photos_dir / "02_group.jpg")
        # Create a 0-face landscape photo and a resized group variant
        blank = np.full((720, 1280, 3), 64, dtype=np.uint8)
        cv2.imwrite(str(photos_dir / "03_empty_landscape.jpg"), blank)
        grp_bgr = cv2.imread(str(group_src))
        cv2.imwrite(str(photos_dir / "04_group_large.jpg"), cv2.resize(grp_bgr, (1920, 1280)))

        # 1. Analyze multi-face group photo first, then build a clean 1-face solo crop from face #0
        group_info = eng.analyze_reference_faces(photos_dir / "02_group.jpg")
        if group_info["face_count"] < 2:
            print(f"[FAIL] Expected >=2 faces on group photo, got {group_info['face_count']}")
            return 4
        gh, gw = grp_bgr.shape[:2]
        bn = group_info["faces"][0]["bbox_norm"]
        x1, y1, x2, y2 = bn[0] * gw, bn[1] * gh, bn[2] * gw, bn[3] * gh
        bw, bh = x2 - x1, y2 - y1
        cx1 = max(0, int(x1 - bw * 0.6))
        cy1 = max(0, int(y1 - bh * 0.6))
        cx2 = min(gw, int(x2 + bw * 0.6))
        cy2 = min(gh, int(y2 + bh * 0.6))
        solo_crop = grp_bgr[cy1:cy2, cx1:cx2]
        solo_canvas = np.full((640, 640, 3), 128, dtype=np.uint8)
        sc = min(380.0 / max(solo_crop.shape[1], 1), 380.0 / max(solo_crop.shape[0], 1))
        solo_rs = cv2.resize(solo_crop, (max(1, int(solo_crop.shape[1] * sc)), max(1, int(solo_crop.shape[0] * sc))))
        oy = (640 - solo_rs.shape[0]) // 2
        ox = (640 - solo_rs.shape[1]) // 2
        solo_canvas[oy : oy + solo_rs.shape[0], ox : ox + solo_rs.shape[1]] = solo_rs
        cv2.imwrite(str(photos_dir / "01_solo.jpg"), solo_canvas)

        solo_info = eng.analyze_reference_faces(photos_dir / "01_solo.jpg")
        print(f"[OK] Reference analysis: solo={solo_info['face_count']} face(s), group={group_info['face_count']} face(s)")
        if solo_info["face_count"] != 1:
            print("[FAIL] Unexpected face count on solo image")
            return 4

        # 2. Resolve references
        ref_photos = [
            {"filename": "01_solo.jpg", "face_count": solo_info["face_count"], "faces": solo_info["faces"]},
            {"filename": "02_group.jpg", "face_count": group_info["face_count"], "faces": group_info["faces"]},
        ]
        resolved, _auto = resolve_person_references(
            ref_photos,
            {"01_solo.jpg": solo_info["embeddings"], "02_group.jpg": group_info["embeddings"]},
        )
        assert resolved[0]["valid"] is True

        # 3. Run full index_event_media (using our active engine)
        import core.face_engine as fe_mod
        import core.pipeline as pipe_mod

        fe_mod.engine = eng
        pipe_mod.engine = eng
        photo_list = sorted(photos_dir.iterdir())
        cache_npz = tmp_root / "embeddings.npz"
        idx_data = index_event_media(photo_list, cache_npz, include_humans=True, include_pets=False)
        n_faces = int(idx_data["face_embeddings"].shape[0])
        print(f"[OK] index_event_media: {len(idx_data['indexed_files'])} photos, {n_faces} faces indexed")
        if n_faces < 5:
            print(f"[FAIL] Too few faces indexed: {n_faces}")
            return 5

        # 4. Match people + cluster unknown faces
        solo_vec = solo_info["embeddings"][0]
        matches = match_people(idx_data, {"p_solo": [solo_vec]}, threshold=0.40)
        assert len(matches["p_solo"]) >= 1, f"Expected solo match, got {matches}"
        clusters = cluster_unknown_faces(
            idx_data,
            {"people": {"p_solo": {"matches": matches["p_solo"]}}},
            mode="all",
            min_cluster_size=2,
            known_ref_embeddings=np.stack([solo_vec], axis=0),
            known_sim_threshold=0.40,
        )
        print(f"[OK] match_people ({len(matches['p_solo'])} hit(s)) + clustering ({len(clusters)} cluster(s))")

        # 5. Export matches with GPS metadata
        out_dir = tmp_root / "export_out"
        ev = {
            "id": "ev_verify",
            "name": "VerifyEvent",
            "output_dir": str(out_dir),
            "threshold": 0.40,
            "location": {"lat": 48.8566, "lon": 2.3522, "apply_if_missing": True, "gps_mode": "hybrid"},
        }
        res = export_matches(
            event=ev,
            person_names={"p_solo": "Tom"},
            raw_matches=matches,
            photo_map={p.name: p for p in photo_list},
            total_photos=len(photo_list),
            total_faces=n_faces,
        )
        exported_count = len(res["people"]["p_solo"]["matches"])
        assert exported_count >= 1
        print(f"[OK] export_matches: {exported_count} photo(s) exported cleanly")

        # 6. Pet detector smoke test if installed
        if is_model_installed(PET_DETECTOR_ID):
            from core.model_hub import get_model_specs
            from core.pet_engine import PetEngine

            peng = PetEngine()
            det_path = Path(get_model_specs()[PET_DETECTOR_ID]["required_files"][0])
            det_sess, det_prov = peng._create_session(det_path, PET_DETECTOR_ID, (1, 3, 640, 640))
            assert det_sess is not None
            print(f"[OK] PetEngine detector session verified: provider={det_prov}")

        elapsed = time.perf_counter() - t_start
        print(f"[PASS] Full end-to-end pipeline verified in {elapsed:.2f}s (provider={eng.active_provider})")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
