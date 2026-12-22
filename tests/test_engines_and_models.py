from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from core.face_engine import (
    engine,
    match_people,
    resolve_person_references,
    save_person_ref_embeddings,
)
from core.hardware import detect_hardware_profile
from tests.helpers import make_synthetic_jpeg as _make_synthetic_jpeg
from tests.helpers import unit_vec as _unit_vec


def test_hardware_detection_and_insightface_load(monkeypatch):
    from core.config import DEFAULT_MODEL_NAME
    from core.face_engine import FaceEngine

    hw = detect_hardware_profile()
    assert hw["os_name"] in ("macOS", "Windows", "Linux")
    assert hw["cpu_cores"] >= 1
    assert "CPUExecutionProvider" in hw["providers"]
    assert hw["decode_workers"] >= 1
    assert hw["summary"]

    model_dir = Path.home() / ".insightface" / "models" / DEFAULT_MODEL_NAME
    if os.environ.get("FOCAL_OFFLINE_TESTS") == "1" or not model_dir.exists():
        import sys
        import types

        class _FakeFaceAnalysis:
            def __init__(self, name: str, providers=None):
                self.name = name
                self.providers = providers or []

            def prepare(self, ctx_id: int = 0, det_size=(640, 640)):
                self.ctx_id = ctx_id
                self.det_size = det_size

            def get(self, img):
                return []

        fake_app_mod = types.ModuleType("insightface.app")
        fake_app_mod.FaceAnalysis = _FakeFaceAnalysis
        fake_pkg = types.ModuleType("insightface")
        fake_pkg.app = fake_app_mod
        monkeypatch.setitem(sys.modules, "insightface", fake_pkg)
        monkeypatch.setitem(sys.modules, "insightface.app", fake_app_mod)

        local_engine = FaceEngine()
        app_model = local_engine.ensure_loaded()
        assert app_model is not None
        assert local_engine.is_loaded
        st = local_engine.status
    else:
        app_model = engine.ensure_loaded()
        assert app_model is not None
        assert engine.is_loaded
        st = engine.status

    assert st["active_provider"] in hw["providers"]
    assert st["hardware"]["summary"]


def test_smart_group_reference_resolution_and_bonus_common_face(tmp_path: Path):
    vec_a = _unit_vec(0)
    vec_a_near = _unit_vec(0, 10, 0.35)  # cos sim ~ 0.94 with vec_a
    vec_b = _unit_vec(1)
    vec_c = _unit_vec(2)
    vec_d = _unit_vec(3)
    vec_e = _unit_vec(4)

    # 1. Clear anchor match even when person is at index 2 (background face)
    photos = [
        {"filename": "solo.jpg", "face_count": 1, "faces": [{"idx": 0, "bbox_norm": [0.1, 0.1, 0.4, 0.4], "det_score": 0.98}]},
        {
            "filename": "group_clear.jpg",
            "face_count": 3,
            "faces": [
                {"idx": 0, "bbox_norm": [0.1, 0.1, 0.3, 0.3], "det_score": 0.95},
                {"idx": 1, "bbox_norm": [0.4, 0.1, 0.6, 0.3], "det_score": 0.92},
                {"idx": 2, "bbox_norm": [0.7, 0.2, 0.8, 0.35], "det_score": 0.85},
            ],
        },
        # Ambiguous: two faces too close in similarity to anchor
        {
            "filename": "group_close.jpg",
            "face_count": 2,
            "faces": [
                {"idx": 0, "bbox_norm": [0.1, 0.1, 0.4, 0.4], "det_score": 0.95},
                {"idx": 1, "bbox_norm": [0.5, 0.1, 0.8, 0.4], "det_score": 0.94},
            ],
        },
        # Doubt: nobody matches anchor
        {
            "filename": "group_nomatch.jpg",
            "face_count": 2,
            "faces": [
                {"idx": 0, "bbox_norm": [0.1, 0.1, 0.4, 0.4], "det_score": 0.95},
                {"idx": 1, "bbox_norm": [0.5, 0.1, 0.8, 0.4], "det_score": 0.94},
            ],
        },
    ]
    emb_map = {
        "solo.jpg": np.stack([vec_a]),
        "group_clear.jpg": np.stack([vec_b, vec_c, vec_a_near]),
        "group_close.jpg": np.stack([_unit_vec(0, 1, 0.9), _unit_vec(0, 2, 0.95)]),  # ~0.74 vs ~0.72 -> margin < 0.10
        "group_nomatch.jpg": np.stack([vec_d, vec_e]),
    }

    resolved, auto_cnt = resolve_person_references(photos, emb_map)
    by_name = {p["filename"]: p for p in resolved}

    assert auto_cnt == 1
    assert by_name["solo.jpg"]["selection_mode"] == "auto_solo"
    assert by_name["solo.jpg"]["valid"] is True

    assert by_name["group_clear.jpg"]["selection_mode"] == "auto_anchor"
    assert by_name["group_clear.jpg"]["selected_face_idx"] == 2
    assert by_name["group_clear.jpg"]["valid"] is True
    assert by_name["group_clear.jpg"]["needs_confirmation"] is False

    assert by_name["group_close.jpg"]["selection_mode"] == "ambiguous"
    assert by_name["group_close.jpg"]["valid"] is False
    assert by_name["group_close.jpg"]["needs_confirmation"] is True

    assert by_name["group_nomatch.jpg"]["selection_mode"] == "ambiguous"
    assert by_name["group_nomatch.jpg"]["valid"] is False
    assert by_name["group_nomatch.jpg"]["needs_confirmation"] is True

    # Verify build_person_vectors_from_records strictly uses ONLY solo + group_clear[2] (ignores ambiguous!)
    pdir = tmp_path / "person"
    pdir.mkdir()
    for fname in emb_map:
        _make_synthetic_jpeg(pdir / fname)
    ref_cache = pdir / ".ref_embeddings.npz"
    save_person_ref_embeddings(ref_cache, emb_map)
    vecs = engine.build_person_vectors_from_records(pdir, resolved, ref_cache)
    # 2 valid photos + 1 centroid = 3 vectors, all aligned with vec_a (NOT vec_b/vec_d)
    assert len(vecs) == 3
    for v in vecs:
        assert float(v @ vec_a) > 0.90

    # 2. Bonus: ONLY group photos (no solo) with a uniquely dominant common person (vec_a across 3 photos)
    group_only = [
        {"filename": "g1.jpg", "face_count": 2, "faces": [{"idx": 0}, {"idx": 1}]},
        {"filename": "g2.jpg", "face_count": 2, "faces": [{"idx": 0}, {"idx": 1}]},
        {"filename": "g3.jpg", "face_count": 2, "faces": [{"idx": 0}, {"idx": 1}]},
    ]
    group_embs = {
        "g1.jpg": np.stack([vec_b, vec_a]),
        "g2.jpg": np.stack([vec_a_near, vec_c]),
        "g3.jpg": np.stack([vec_d, vec_a]),
    }
    res_common, _ = resolve_person_references(group_only, group_embs)
    by_g = {p["filename"]: p for p in res_common}
    assert by_g["g1.jpg"]["selection_mode"] == "auto_common"
    assert by_g["g1.jpg"]["suggested_face_idx"] == 1
    assert by_g["g2.jpg"]["suggested_face_idx"] == 0
    assert by_g["g3.jpg"]["suggested_face_idx"] == 1
    assert all(p["needs_confirmation"] is True and p["valid"] is False for p in res_common)

    # Confirming g1 manually promotes it to an anchor -> cascades to auto-resolve g2 & g3!
    res_common[0]["selection_mode"] = "manual"
    res_common[0]["selected_face_idx"] = 1
    res_cascade, cascade_cnt = resolve_person_references(res_common, group_embs)
    assert cascade_cnt == 2
    assert all(p["valid"] is True and p["needs_confirmation"] is False for p in res_cascade)

    # 3. Tie safety: 2 group photos with the SAME two friends -> must stay ambiguous!
    tie_photos = [
        {"filename": "t1.jpg", "face_count": 2, "faces": [{"idx": 0}, {"idx": 1}]},
        {"filename": "t2.jpg", "face_count": 2, "faces": [{"idx": 0}, {"idx": 1}]},
    ]
    tie_embs = {
        "t1.jpg": np.stack([vec_a, vec_b]),
        "t2.jpg": np.stack([vec_b, vec_a_near]),
    }
    res_tie, _ = resolve_person_references(tie_photos, tie_embs)
    assert all(p["selection_mode"] == "ambiguous" and p["suggested_face_idx"] is None for p in res_tie)


def test_single_vs_multi_reference_matching():
    # Base face vector + rotated/lighting variant vector
    v_front = _unit_vec(0)
    v_profile = _unit_vec(0, 5, 0.85)  # angled/lighting variant (~0.76 cos sim to v_front)
    v_other = _unit_vec(2)

    index_data = {
        "indexed_files": ["front.jpg", "angled.jpg", "stranger.jpg"],
        "face_file_indices": np.array([0, 1, 2], dtype=np.int32),
        "face_embeddings": np.stack([v_front, v_profile, v_other], axis=0),
        "face_bboxes": np.zeros((3, 4), dtype=np.float32),
        "face_scores": np.array([0.99, 0.96, 0.98], dtype=np.float32),
    }

    # 1. With 1 single reference photo, matching still works cleanly for close shots
    res_single = match_people(index_data, {"prs_1": [v_front]}, threshold=0.80)
    assert [m["filename"] for m in res_single["prs_1"]] == ["front.jpg"]

    # 2. With multiple varied reference photos (front + profile), both shots match reliably
    res_multi = match_people(index_data, {"prs_1": [v_front, v_profile]}, threshold=0.80)
    assert [m["filename"] for m in res_multi["prs_1"]] == ["front.jpg", "angled.jpg"]


def test_cross_platform_hardware_priority_and_session_options(monkeypatch, tmp_path: Path):
    import onnxruntime as ort
    import core.hardware as hw_mod

    # 1. Provider priorities across all OS / arch targets
    assert hw_mod.get_provider_priority("macOS", "arm64") == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert hw_mod.get_provider_priority("macOS", "x86_64") == ["CPUExecutionProvider"]
    assert hw_mod.get_provider_priority("Windows", "x86_64") == [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert hw_mod.get_provider_priority("Linux", "x86_64") == [
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "MIGraphXExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]

    # 2. DirectML SessionOptions MUST disable mem_pattern & use sequential execution
    dml_opts = hw_mod.build_session_options("DmlExecutionProvider", {"cpu_intra_threads": 4})
    assert dml_opts.enable_mem_pattern is False
    assert dml_opts.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL

    # 3. CPU SessionOptions cap intra-op threads to physical cores
    cpu_opts = hw_mod.build_session_options("CPUExecutionProvider", {"cpu_intra_threads": 6})
    assert cpu_opts.intra_op_num_threads == 6
    assert cpu_opts.inter_op_num_threads == 1

    # 4. Provider options include persistent caches
    ov_opts = hw_mod.get_provider_options("OpenVINOExecutionProvider", cache_root=tmp_path)
    assert "cache_dir" in ov_opts and Path(ov_opts["cache_dir"]).exists()
    cuda_opts = hw_mod.get_provider_options("CUDAExecutionProvider", cache_root=tmp_path)
    assert cuda_opts["cudnn_conv_algo_search"] == "HEURISTIC"


def test_face_engine_allowed_modules_fallback_and_batching(monkeypatch, tmp_path: Path):
    import sys
    import types
    from core.face_engine import FaceEngine, match_people

    calls: list[dict] = []

    class _FakeSession:
        def __init__(self, provs):
            self._provs = provs

        def get_providers(self):
            return self._provs

    class _FakeFaceAnalysis:
        def __init__(self, name: str, providers=None, allowed_modules=None, **kwargs):
            calls.append({"name": name, "providers": providers, "allowed_modules": allowed_modules, **kwargs})
            self.providers = providers or []
            if providers and providers[0] == "CUDAExecutionProvider":
                # Simulate ORT silently failing to bind CUDA and downgrading to CPU
                self.models = {"detection": types.SimpleNamespace(session=_FakeSession(["CPUExecutionProvider"]))}
            else:
                self.models = {"detection": types.SimpleNamespace(session=_FakeSession(self.providers))}

        def prepare(self, ctx_id: int = 0, det_size=(640, 640)):
            pass

        def get(self, img):
            return []

    class _FakeFace(dict):
        def __init__(self, bbox=None, kps=None, det_score=0.0):
            super().__init__(bbox=bbox, kps=kps, det_score=det_score)
            self.bbox = bbox
            self.kps = kps
            self.det_score = det_score
            self.embedding = None

    fake_common_mod = types.ModuleType("insightface.app.common")
    fake_common_mod.Face = _FakeFace
    fake_face_align_mod = types.ModuleType("insightface.utils.face_align")
    fake_face_align_mod.norm_crop = lambda bgr, landmark, image_size=112: np.zeros((image_size, image_size, 3), dtype=np.uint8)
    fake_utils_mod = types.ModuleType("insightface.utils")
    fake_utils_mod.face_align = fake_face_align_mod

    fake_app_mod = types.ModuleType("insightface.app")
    fake_app_mod.FaceAnalysis = _FakeFaceAnalysis
    fake_app_mod.common = fake_common_mod
    fake_pkg = types.ModuleType("insightface")
    fake_pkg.app = fake_app_mod
    fake_pkg.utils = fake_utils_mod
    monkeypatch.setitem(sys.modules, "insightface", fake_pkg)
    monkeypatch.setitem(sys.modules, "insightface.app", fake_app_mod)
    monkeypatch.setitem(sys.modules, "insightface.app.common", fake_common_mod)
    monkeypatch.setitem(sys.modules, "insightface.utils", fake_utils_mod)
    monkeypatch.setitem(sys.modules, "insightface.utils.face_align", fake_face_align_mod)

    fe = FaceEngine()
    # Pretend Windows machine with CUDA + DirectML + CPU; CUDA silently falls back -> should advance to DirectML!
    fe._hardware = {
        "os_name": "Windows",
        "arch": "x86_64",
        "cpu_cores": 8,
        "physical_cores": 4,
        "cpu_intra_threads": 4,
        "providers": ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
        "primary_provider": "CUDAExecutionProvider",
        "primary_label": "NVIDIA CUDA",
        "ctx_id": 0,
        "decode_workers": 4,
        "download_workers": 8,
        "export_workers": 4,
        "summary": "Windows x86_64 · 8 cores · NVIDIA CUDA",
    }
    fe.ensure_loaded()
    assert calls[0]["allowed_modules"] == ["detection", "recognition"]
    assert len(calls) == 2
    assert fe.status["active_provider"] == "DmlExecutionProvider"
    assert fe.status["active_label"] == "DirectML GPU"

    # Batched ArcFace path on dynamic-batch-capable backend (e.g. CUDA/CPU) when >=2 faces detected
    fe._active_provider = "CUDAExecutionProvider"
    kpss = np.array(
        [
            [[30, 30], [70, 30], [50, 50], [35, 70], [65, 70]],
            [[130, 30], [170, 30], [150, 50], [135, 70], [165, 70]],
        ],
        dtype=np.float32,
    )
    bboxes = np.array([[20, 20, 80, 90, 0.99], [120, 20, 180, 90, 0.97]], dtype=np.float32)

    class _FakeDet:
        def detect(self, bgr, max_num=0, metric="default"):
            return bboxes, kpss

    batched_calls: list[int] = []

    class _FakeRec:
        input_size = (112, 112)

        def get_feat(self, crops):
            batched_calls.append(len(crops))
            out = np.zeros((len(crops), 512), dtype=np.float32)
            out[0, 0] = 3.0
            out[1, 1] = 4.0
            return out

    fake_app = types.SimpleNamespace(det_model=_FakeDet(), models={"recognition": _FakeRec()})
    bgr = np.zeros((200, 300, 3), dtype=np.uint8)
    extracted = fe._extract_faces_from_bgr(fake_app, bgr)
    assert batched_calls == [2]
    assert len(extracted) == 2
    assert np.isclose(np.linalg.norm(extracted[0]["embedding"]), 1.0, atol=1e-5)

    # face_bboxes_norm persisted in .npz & propagated through match_people
    cache_npz = tmp_path / "idx.npz"
    idx_data = {
        "indexed_files": ["huge.jpg"],
        "face_file_indices": np.array([0], dtype=np.int32),
        "face_embeddings": np.stack([extracted[0]["embedding"]], axis=0),
        "face_bboxes": np.array([[20.0, 20.0, 80.0, 90.0]], dtype=np.float32),
        "face_bboxes_norm": np.array([extracted[0]["bbox_norm"]], dtype=np.float32),
        "face_scores": np.array([0.99], dtype=np.float32),
    }
    fe.save_index(cache_npz, idx_data)
    loaded = fe.load_index(cache_npz)
    assert loaded is not None and "face_bboxes_norm" in loaded
    matched = match_people(loaded, {"prs_1": [extracted[0]["embedding"]]}, threshold=0.5)
    assert matched["prs_1"][0]["bbox_norm"] == [round(v, 4) for v in extracted[0]["bbox_norm"]]

    # Full-resolution JPEG decode check on >=2400px image (no downscaling during face detection)
    big_jpg = tmp_path / "big.jpg"
    Image.new("RGB", (2600, 1800), (80, 110, 140)).save(big_jpg, format="JPEG", quality=80)
    decoded = FaceEngine.load_image_bgr(big_jpg)
    assert decoded is not None
    assert decoded.shape == (1800, 2600, 3)


def test_setup_runtime_zero_bloat_plans():
    from scripts.setup_runtime import _parse_base_requirements, plan_runtime_candidates

    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    req_txt = req_path.read_text(encoding="utf-8")
    assert "onnxruntime>=1.19.0,<=1.23.2; sys_platform == 'darwin' and platform_machine == 'x86_64'" in req_txt

    base_pkgs, insight_spec = _parse_base_requirements(req_path)
    assert insight_spec and insight_spec.startswith("insightface")
    assert not any(p.lower().startswith("onnxruntime") for p in base_pkgs)

    # macOS ARM -> CoreML
    p_mac_arm = plan_runtime_candidates({"os_name": "macOS", "arch": "arm64"})
    assert p_mac_arm[0]["provider"] == "CoreMLExecutionProvider"

    # macOS Intel -> pinned <=1.23.2 CPU
    p_mac_intel = plan_runtime_candidates({"os_name": "macOS", "arch": "x86_64"})
    assert p_mac_intel[0]["packages"] == ["onnxruntime>=1.19.0,<=1.23.2"]
    assert p_mac_intel[0]["provider"] == "CPUExecutionProvider"

    # Windows NVIDIA -> CUDA with DirectML fallback
    p_win_nv = plan_runtime_candidates({"os_name": "Windows", "arch": "x86_64", "has_nvidia": True})
    assert [c["provider"] for c in p_win_nv] == ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]

    # Windows AMD / Intel -> DirectML (no CUDA wheels!)
    p_win_amd = plan_runtime_candidates({"os_name": "Windows", "arch": "x86_64", "has_nvidia": False})
    assert [c["provider"] for c in p_win_amd] == ["DmlExecutionProvider", "CPUExecutionProvider"]

    # Linux AMD ROCm / Intel OpenVINO
    p_lin_rocm = plan_runtime_candidates({"os_name": "Linux", "arch": "x86_64", "has_nvidia": False, "has_rocm": True, "has_intel": False})
    assert [c["provider"] for c in p_lin_rocm] == ["ROCMExecutionProvider", "CPUExecutionProvider"]

    p_lin_intel = plan_runtime_candidates({"os_name": "Linux", "arch": "x86_64", "has_nvidia": False, "has_rocm": False, "has_intel": True})
    assert [c["provider"] for c in p_lin_intel] == ["OpenVINOExecutionProvider", "CPUExecutionProvider"]


def test_model_hub_auto_bundle_download_and_delete(tmp_path: Path, monkeypatch):
    import core.config as cfg
    import core.model_hub as hub
    import core.storage as st

    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "BUFFALO_DIR", tmp_path / "insightface" / "models" / "buffalo_l")
    monkeypatch.setattr(cfg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")

    # 1. Selecting pet_reid_base automatically includes pet_detector
    ordered, auto_added = hub.expand_required_models([hub.PET_REID_BASE_ID])
    assert ordered == [hub.PET_DETECTOR_ID, hub.PET_REID_BASE_ID]
    assert auto_added == [hub.PET_DETECTOR_ID]

    # 2. Mock HTTP streaming download for pet_detector + pet_reid_base
    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload
            self.headers = {"Content-Length": str(len(payload))}

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size=131072):
            yield self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(hub.requests, "get", lambda *a, **k: _FakeResp(b"ONNX" * 600))

    unload_called: list[str] = []
    mgr = hub.ModelDownloadManager()
    mgr.register_unload_hook(hub.PET_REID_BASE_ID, lambda: unload_called.append("base"))

    mgr.ensure_models_blocking([hub.PET_REID_BASE_ID])
    assert hub.is_model_installed(hub.PET_DETECTOR_ID) is True
    assert hub.is_model_installed(hub.PET_REID_BASE_ID) is True
    assert hub.is_model_installed(hub.PET_REID_SMALL_ID) is False

    # 3. Delete model calls unload hook and deletes files from disk
    del_res = mgr.delete_model(hub.PET_REID_BASE_ID)
    assert del_res["deleted"] is True
    assert unload_called == ["base"]
    assert hub.is_model_installed(hub.PET_REID_BASE_ID) is False

    # 4. ensure-for-selection ignores UNSELECTED human profiles (does NOT re-download deleted human model!)
    st.save_state({"events": [], "people": [], "settings": {"auto_clear_cache_on_exit": True, "pet_reid_variant": "base"}})
    human = st.create_person("Alex", kind="person")
    pet = st.create_person("Luna", kind="pet", owner_person_ids=[human["id"]], use_collar_cue=True)
    # Create dummy pet_reid_base file so pet is ready, while human is NOT installed
    base_file = cfg.MODELS_DIR / "pet_reid_base" / "model.onnx"
    base_file.parent.mkdir(parents=True, exist_ok=True)
    base_file.write_bytes(b"ONNX" * 600)

    client = TestClient(app)
    r_pet_only = client.post("/api/models/ensure-for-selection", json={"person_ids": [pet["id"]]})
    assert r_pet_only.status_code == 200
    assert r_pet_only.json()["started"] is False
    assert r_pet_only.json()["missing"] == []

    # Selecting the human triggers missing human_buffalo_l detection
    monkeypatch.setattr(hub, "model_manager", mgr)
    import routes.models as models_route
    monkeypatch.setattr(models_route.hub, "model_manager", mgr)
    r_human = client.post("/api/models/ensure-for-selection", json={"person_ids": [human["id"]]})
    assert r_human.status_code == 200
    assert hub.HUMAN_MODEL_ID in r_human.json()["missing"]


def test_pet_yolo_decoding_collar_disambiguation_and_owner_context(tmp_path: Path):
    from core.pet_engine import decode_yolo_animal_detections, extract_collar_signature
    from core.pipeline import match_pets_with_context

    # 1. Decode YOLO (1, 7, N) MegaDetector v6 output (class 0 = animal, class 1 = person)
    raw = np.zeros((1, 7, 3), dtype=np.float32)
    # Anchor 0: animal at center (320, 320), size 200x200
    raw[0, :, 0] = [320.0, 320.0, 200.0, 200.0, 0.92, 0.05, 0.01]
    # Anchor 1: person (class 1) -> must be ignored by animal detector!
    raw[0, :, 1] = [120.0, 220.0, 100.0, 200.0, 0.05, 0.95, 0.01]
    dets = decode_yolo_animal_detections(raw, img_w=640, img_h=640, scale=1.0, pad_x=0, pad_y=0)
    assert len(dets) == 1
    assert dets[0]["det_score"] > 0.90

    # 2. Collar HSV signature distinguishes two identical-coat Golden Retrievers (pink vs blue collar!)
    def _make_golden_dog_crop(collar_bgr: tuple[int, int, int]) -> np.ndarray:
        crop = np.full((120, 120, 3), (120, 190, 225), dtype=np.uint8)  # warm golden fur (BGR)
        # Neck collar band inside y in [0.35..0.72], x in [0.22..0.78]
        crop[52:68, 35:85] = collar_bgr
        return crop

    pink_hist, pink_str = extract_collar_signature(_make_golden_dog_crop((180, 30, 240)))  # bright pink
    blue_hist, blue_str = extract_collar_signature(_make_golden_dog_crop((240, 110, 20)))  # bright blue
    assert pink_str > 0.15 and blue_str > 0.15
    assert float(np.dot(pink_hist, blue_hist)) < 0.25

    # Two Golden Retrievers with borderline identical biometric embedding (~0.48), separated by collar!
    v_golden = _unit_vec(7)
    v_golden_cand = _unit_vec(7, 8, 1.85)  # cos sim ~ 0.475 (right around threshold 0.48)
    sim_val = float(v_golden @ v_golden_cand)
    assert 0.44 < sim_val < 0.51

    index_data = {
        "indexed_files": ["park_two_dogs.jpg", "dog_with_owner.jpg", "wrong_dog_with_owner.jpg"],
        "pet_file_indices": np.array([0, 0, 1, 2], dtype=np.int32),
        "pet_embeddings": np.stack([v_golden_cand, v_golden_cand, v_golden_cand, _unit_vec(30)], axis=0),
        "pet_bboxes": np.array(
            [
                [100, 200, 300, 450],
                [500, 200, 700, 450],
                [200, 250, 400, 450],
                [200, 250, 400, 450],
            ],
            dtype=np.float32,
        ),
        "pet_bboxes_norm": np.array(
            [
                [0.10, 0.20, 0.30, 0.45],
                [0.50, 0.20, 0.70, 0.45],
                [0.20, 0.35, 0.40, 0.65],  # near owner on dog_with_owner.jpg
                [0.20, 0.35, 0.40, 0.65],
            ],
            dtype=np.float32,
        ),
        "pet_scores": np.array([0.95, 0.94, 0.92, 0.91], dtype=np.float32),
        "pet_collar_hists": np.stack([pink_hist, blue_hist, np.zeros(24, dtype=np.float32), np.zeros(24, dtype=np.float32)], axis=0),
        "pet_collar_strengths": np.array([pink_str, blue_str, 0.0, 0.0], dtype=np.float32),
    }

    pet_refs = {
        "pet_luna": {
            "vectors": [v_golden],
            "collar_hist": pink_hist,
            "collar_strength": pink_str,
            "owner_person_ids": ["prs_alice"],
            "use_collar_cue": True,
        },
        "pet_max": {
            "vectors": [v_golden],
            "collar_hist": blue_hist,
            "collar_strength": blue_str,
            "owner_person_ids": [],
            "use_collar_cue": True,
        },
    }
    human_matches = {
        "prs_alice": [
            {"filename": "dog_with_owner.jpg", "score": 0.88, "bbox_norm": [0.22, 0.10, 0.36, 0.30]},
            {"filename": "wrong_dog_with_owner.jpg", "score": 0.88, "bbox_norm": [0.22, 0.10, 0.36, 0.30]},
        ]
    }
    names = {"prs_alice": "Alice", "pet_luna": "Luna", "pet_max": "Max"}

    matches = match_pets_with_context(
        index_data,
        pet_refs,
        human_matches,
        names,
        threshold=0.50,
    )

    luna_by_file = {m["filename"]: m for m in matches["pet_luna"]}
    max_by_file = {m["filename"]: m for m in matches["pet_max"]}

    # On park_two_dogs.jpg: Luna gets pink detection (bbox_norm x1=0.10), Max gets blue detection (x1=0.50)
    assert "park_two_dogs.jpg" in luna_by_file
    assert luna_by_file["park_two_dogs.jpg"]["bbox_norm"][0] == 0.1
    assert luna_by_file["park_two_dogs.jpg"]["match_reason"] == "collar_assisted"

    assert "park_two_dogs.jpg" in max_by_file
    assert max_by_file["park_two_dogs.jpg"]["bbox_norm"][0] == 0.5
    assert max_by_file["park_two_dogs.jpg"]["match_reason"] == "collar_assisted"

    # On dog_with_owner.jpg (no collar visible, borderline sim): Alice's presence promotes Luna!
    assert "dog_with_owner.jpg" in luna_by_file
    assert luna_by_file["dog_with_owner.jpg"]["match_reason"] == "owner_assisted"
    assert luna_by_file["dog_with_owner.jpg"]["matched_owners"] == ["Alice"]
    assert "dog_with_owner.jpg" not in max_by_file

    # Unrelated dog with Alice on wrong_dog_with_owner.jpg must NOT false-match Luna!
    assert "wrong_dog_with_owner.jpg" not in luna_by_file


def test_hybrid_incremental_index_human_then_pet(tmp_path: Path, monkeypatch):
    import core.pipeline as pl_mod

    img_path = tmp_path / "walk.jpg"
    _make_synthetic_jpeg(img_path, size=(320, 240))
    cache_npz = tmp_path / "hybrid.npz"

    human_calls = 0
    pet_calls = 0

    class _FakeHumanApp:
        pass

    def fake_ensure_human():
        return _FakeHumanApp()

    def fake_extract_human(app_obj, bgr):
        nonlocal human_calls
        human_calls += 1
        return [{"embedding": _unit_vec(0), "bbox": [10, 10, 80, 80], "bbox_norm": [0.1, 0.1, 0.3, 0.4], "det_score": 0.99}]

    def fake_ensure_pet(variant="base"):
        return None, None

    def fake_extract_pet(bgr):
        nonlocal pet_calls
        pet_calls += 1
        return [
            {
                "embedding": _unit_vec(5),
                "bbox": [120, 90, 240, 210],
                "bbox_norm": [0.4, 0.4, 0.8, 0.9],
                "det_score": 0.95,
                "collar_hist": np.zeros(24, dtype=np.float32),
                "collar_strength": 0.0,
            }
        ]

    monkeypatch.setattr(pl_mod.engine, "ensure_loaded", fake_ensure_human)
    monkeypatch.setattr(pl_mod.engine, "_extract_faces_from_bgr", fake_extract_human)
    monkeypatch.setattr(pl_mod.pet_engine, "ensure_loaded", fake_ensure_pet)
    monkeypatch.setattr(pl_mod.pet_engine, "extract_pets_from_bgr", fake_extract_pet)

    # Pass 1: Humans only
    idx1 = pl_mod.index_event_media([img_path], cache_npz, include_humans=True, include_pets=False)
    assert human_calls == 1 and pet_calls == 0
    assert idx1["face_embeddings"].shape == (1, 512)
    assert idx1["pet_embeddings"].shape == (0, 512)

    # Pass 2: Add pet search later -> must NOT re-run human face extraction!
    idx2 = pl_mod.index_event_media([img_path], cache_npz, include_humans=True, include_pets=True, pet_variant="base")
    assert human_calls == 1 and pet_calls == 1
    assert idx2["face_embeddings"].shape == (1, 512)
    assert idx2["pet_embeddings"].shape == (1, 512)


def test_model_activation_requires_install_and_buffalo_size(tmp_path: Path, monkeypatch):
    import core.config as cfg
    import core.model_hub as hub
    import core.storage as st

    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "BUFFALO_DIR", tmp_path / "insightface" / "models" / "buffalo_l")
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    st.save_state({"events": [], "people": [], "settings": {"auto_clear_cache_on_exit": True, "pet_reid_variant": "base"}})

    specs = hub.get_model_specs()
    assert abs(specs[hub.HUMAN_MODEL_ID]["estimated_mb"] - 325.5) < 1e-6

    client = TestClient(app)
    # Cannot activate pet_reid_small when it is not downloaded yet
    r_fail = client.put("/api/settings", json={"pet_reid_variant": "small"})
    assert r_fail.status_code == 400

    # Once downloaded/installed on disk, activation succeeds cleanly
    small_file = cfg.MODELS_DIR / "pet_reid_small" / "model.onnx"
    small_file.parent.mkdir(parents=True, exist_ok=True)
    small_file.write_bytes(b"ONNX" * 600)
    r_ok = client.put("/api/settings", json={"pet_reid_variant": "small"})
    assert r_ok.status_code == 200
    assert r_ok.json()["pet_reid_variant"] == "small"


def test_directml_skips_dynamic_batching_and_falls_back_to_cpu_on_runtime_error(monkeypatch):
    import sys
    import types
    import numpy as np

    from core.face_engine import FaceEngine

    class _FakeFace(dict):
        def __init__(self, bbox=None, kps=None, det_score=0.0):
            super().__init__(bbox=bbox, kps=kps, det_score=det_score)
            self.bbox = bbox
            self.kps = kps
            self.det_score = det_score
            self.embedding = None

    fake_common = types.ModuleType("insightface.app.common")
    fake_common.Face = _FakeFace
    fake_align = types.ModuleType("insightface.utils.face_align")
    fake_align.norm_crop = lambda bgr, landmark, image_size=112: np.zeros((image_size, image_size, 3), dtype=np.uint8)
    fake_utils = types.ModuleType("insightface.utils")
    fake_utils.face_align = fake_align
    fake_app_mod = types.ModuleType("insightface.app")
    fake_app_mod.common = fake_common
    fake_pkg = types.ModuleType("insightface")
    fake_pkg.app = fake_app_mod
    fake_pkg.utils = fake_utils
    for k, v in {
        "insightface": fake_pkg,
        "insightface.app": fake_app_mod,
        "insightface.app.common": fake_common,
        "insightface.utils": fake_utils,
        "insightface.utils.face_align": fake_align,
    }.items():
        monkeypatch.setitem(sys.modules, k, v)

    eng = FaceEngine()
    eng._active_provider = "DmlExecutionProvider"

    batch_sizes: list[int] = []
    called = {"det": 0, "cpu_get": 0}
    bboxes2 = np.array([[10, 10, 50, 50, 0.98], [60, 10, 100, 50, 0.96]], dtype=np.float32)
    kpss2 = np.zeros((2, 5, 2), dtype=np.float32)

    class _FakeRec:
        input_size = (112, 112)

        def get_feat(self, crops):
            batch_sizes.append(len(crops))
            assert len(crops) == 1, "DirectML must never call batched get_feat with N > 1"
            raise UnicodeDecodeError("utf-8", b"\xe8", 0, 1, "invalid continuation byte")

    class _FakeDet:
        def detect(self, _bgr, **_kw):
            called["det"] += 1
            return bboxes2, kpss2

    class _FakeDmlApp:
        det_model = _FakeDet()
        models = {"recognition": _FakeRec()}

        def get(self, _bgr):
            raise UnicodeDecodeError("utf-8", b"\xe8", 0, 1, "invalid continuation byte")

    class _FakeCpuApp:
        def get(self, _bgr):
            called["cpu_get"] += 1
            return ["ok_face"]

    def _fake_ensure_loaded():
        eng._active_provider = "CPUExecutionProvider"
        eng._app = _FakeCpuApp()
        return eng._app

    monkeypatch.setattr(eng, "ensure_loaded", _fake_ensure_loaded)
    res = eng._detect_and_embed(_FakeDmlApp(), np.zeros((64, 64, 3), dtype=np.uint8))

    assert res == ["ok_face"]
    assert batch_sizes == [1]
    assert called["det"] == 1
    assert called["cpu_get"] == 1
    assert eng._active_provider == "CPUExecutionProvider"

    # Solo (1-face) photo must invoke det_model.detect strictly ONCE (no double detection via app.get)
    solo_calls = {"det": 0, "get_feat": 0, "app_get": 0}
    bboxes1 = np.array([[10, 10, 50, 50, 0.99]], dtype=np.float32)
    kpss1 = np.zeros((1, 5, 2), dtype=np.float32)

    class _SoloDet:
        def detect(self, _bgr, **_kw):
            solo_calls["det"] += 1
            return bboxes1, kpss1

    class _SoloRec:
        input_size = (112, 112)

        def get_feat(self, crops):
            solo_calls["get_feat"] += 1
            return np.ones((len(crops), 512), dtype=np.float32)

    class _SoloApp:
        det_model = _SoloDet()
        models = {"recognition": _SoloRec()}

        def get(self, _bgr):
            solo_calls["app_get"] += 1
            return []

    solo_faces = eng._detect_and_embed(_SoloApp(), np.zeros((64, 64, 3), dtype=np.uint8))
    assert len(solo_faces) == 1
    assert solo_calls == {"det": 1, "get_feat": 1, "app_get": 0}


def test_model_download_error_and_startup_cleanup_remove_partial_files(monkeypatch, tmp_path: Path):
    import zipfile
    import pytest
    import core.config as cfg
    from core import model_hub as mh
    from core import storage as st

    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "INSIGHTFACE_ROOT", tmp_path / "insightface")
    monkeypatch.setattr(cfg, "BUFFALO_DIR", tmp_path / "insightface" / "models" / "buffalo_l")
    monkeypatch.setattr(cfg, "RUNTIME_DIR", tmp_path / "runtime")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")

    # Build a zip that extracts det_10g.onnx then raises mid-extraction on w600k_r50.onnx
    bad_zip = tmp_path / "bad_buffalo.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("buffalo_l/det_10g.onnx", b"A" * 4096)
        zf.writestr("buffalo_l/w600k_r50.onnx", b"B" * 4096)
    bad_bytes = bad_zip.read_bytes()

    class _FakeResp:
        status_code = 200
        headers = {"Content-Length": str(len(bad_bytes))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=131072):
            yield bad_bytes

    orig_open = zipfile.ZipFile.open

    def _failing_open(self, name, *args, **kwargs):
        fname = name.filename if hasattr(name, "filename") else str(name)
        if fname.endswith("w600k_r50.onnx"):
            raise OSError("Simulated disk full mid-extraction")
        return orig_open(self, name, *args, **kwargs)

    monkeypatch.setattr(mh.requests, "get", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(zipfile.ZipFile, "open", _failing_open)

    mgr = type(mh.model_manager)()
    task = mh.ModelDownloadTask("dl_fail_1", [mh.HUMAN_MODEL_ID], [])
    with pytest.raises(OSError, match="Simulated disk full"):
        mgr._download_single_model(task, mh.HUMAN_MODEL_ID)

    # Both the .zip.tmp AND the half-extracted det_10g.onnx must be wiped
    assert not (cfg.BUFFALO_DIR.parent / "buffalo_l.zip.tmp").exists()
    assert not (cfg.BUFFALO_DIR / "det_10g.onnx").exists()
    assert not (cfg.BUFFALO_DIR / "w600k_r50.onnx").exists()

    # Startup cleanup_incomplete_artifacts must purge partial models while keeping complete ones
    cfg.BUFFALO_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.BUFFALO_DIR / "det_10g.onnx").write_bytes(b"X" * 4096)  # incomplete (missing w600k_r50.onnx)
    complete_pet = cfg.MODELS_DIR / "pet_detector" / "mdv6-yolov9c-int8.onnx"
    complete_pet.parent.mkdir(parents=True, exist_ok=True)
    complete_pet.write_bytes(b"Y" * 4096)  # complete

    stats = st.cleanup_incomplete_artifacts()
    assert stats["temp_files_removed"] >= 1
    assert not (cfg.BUFFALO_DIR / "det_10g.onnx").exists()
    assert complete_pet.is_file()


def test_openvino_sequential_arcface_and_stale_app_hot_fallback(monkeypatch, tmp_path: Path):
    import sys
    import types
    import numpy as np
    from core.face_engine import FaceEngine

    fake_align = types.ModuleType("insightface.utils.face_align")
    fake_align.norm_crop = lambda bgr, landmark=None, image_size=112: np.zeros((image_size, image_size, 3), dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "insightface.utils.face_align", fake_align)

    # 1. OpenVINO must run ArcFace sequentially (batch=1 per face) on multi-face photos
    eng = FaceEngine()
    eng._active_provider = "OpenVINOExecutionProvider"
    batch_sizes: list[int] = []
    bboxes2 = np.array([[10, 10, 50, 50, 0.99], [60, 10, 100, 50, 0.98]], dtype=np.float32)
    kpss2 = np.zeros((2, 5, 2), dtype=np.float32)

    class _OvDet:
        def detect(self, _bgr, **_kw):
            return bboxes2, kpss2

    class _OvRec:
        input_size = (112, 112)

        def get_feat(self, crops):
            batch_sizes.append(len(crops))
            return np.ones((len(crops), 512), dtype=np.float32)

    class _OvApp:
        det_model = _OvDet()
        models = {"recognition": _OvRec()}

        def get(self, _bgr):
            return []

    faces = eng._detect_and_embed(_OvApp(), np.zeros((128, 128, 3), dtype=np.uint8))
    assert len(faces) == 2
    assert batch_sizes == [1, 1]

    # 2. Stale-app hot-fallback: if a caller (e.g. pipeline.py) keeps passing the old failing OpenVINO app
    #    on Photo #2 and #3 after Photo #1 hot-switched to CPU, subsequent photos must NOT crash!
    eng2 = FaceEngine()
    eng2._active_provider = "OpenVINOExecutionProvider"
    cpu_calls = {"count": 0}

    class _BrokenOvApp:
        def get(self, _bgr):
            raise RuntimeError("Simulated OpenVINO runtime error")

    class _HealthyCpuApp:
        def get(self, _bgr):
            cpu_calls["count"] += 1
            f = types.SimpleNamespace(
                bbox=np.array([10, 10, 50, 50], dtype=np.float32),
                det_score=0.95,
                normed_embedding=np.ones(512, dtype=np.float32) / np.sqrt(512.0),
                kps=None,
            )
            return [f]

    stale_app = _BrokenOvApp()
    healthy_cpu = _HealthyCpuApp()
    eng2._app = stale_app

    def _fake_ensure_loaded():
        eng2._active_provider = "CPUExecutionProvider"
        eng2._app = healthy_cpu
        return healthy_cpu

    monkeypatch.setattr(eng2, "ensure_loaded", _fake_ensure_loaded)
    bgr = np.zeros((128, 128, 3), dtype=np.uint8)
    for _ in range(3):
        out = eng2._extract_faces_from_bgr(stale_app, bgr)
        assert len(out) == 1
    assert cpu_calls["count"] == 3
    assert eng2._active_provider == "CPUExecutionProvider"


def test_pet_engine_int8_detector_cpu_routing_and_static_batch_reid_guard(monkeypatch, tmp_path: Path):
    import types
    import numpy as np
    import onnxruntime as ort
    from core.model_hub import PET_DETECTOR_ID, PET_REID_BASE_ID
    from core.pet_engine import PetEngine

    # 1. INT8 pet_detector avoids PCIe GPU ping-pong on CUDA/DirectML while FP32 pet_reid stays on GPU
    pe = PetEngine()
    pe._hardware = {
        "os_name": "Windows",
        "arch": "x86_64",
        "cpu_cores": 16,
        "physical_cores": 8,
        "cpu_intra_threads": 8,
        "gpu_class": "discrete_gpu",
        "active_gpu_name": "NVIDIA GeForce RTX 4070",
        "dml_device_id": 0,
        "providers": ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
        "primary_provider": "CUDAExecutionProvider",
        "primary_label": "NVIDIA CUDA",
    }

    seen_providers: dict[str, list[str]] = {}

    class _FakeOrtSess:
        def __init__(self, model_path, **kwargs):
            key = "det" if Path(model_path).name == "det.onnx" else "reid"
            self._provs = list(kwargs.get("providers") or [])
            seen_providers.setdefault(key, self._provs)  # the CPU then checks the results of the GPU

        def get_inputs(self):
            return [types.SimpleNamespace(name="input", shape=[1, 3, 224, 224])]

        def get_providers(self):
            return self._provs

        def run(self, _out, feed):
            arr = next(iter(feed.values()))
            return [np.ones((arr.shape[0], 512), dtype=np.float32)]

    monkeypatch.setattr(ort, "InferenceSession", _FakeOrtSess)
    _d_sess, d_prov = pe._create_session(tmp_path / "det.onnx", PET_DETECTOR_ID, (1, 3, 640, 640))
    _r_sess, r_prov = pe._create_session(tmp_path / "reid.onnx", PET_REID_BASE_ID, (1, 3, 224, 224))
    assert d_prov == "CPUExecutionProvider"
    assert seen_providers["det"] == ["CPUExecutionProvider"]
    assert r_prov == "CUDAExecutionProvider"
    assert seen_providers["reid"][0] == "CUDAExecutionProvider"

    # 2. Static batch-1 Re-ID model on CUDA runs sequentially when 2 pets are detected
    reid_batch_sizes: list[int] = []

    class _FakeDetSess:
        def get_inputs(self):
            return [types.SimpleNamespace(name="images", shape=[1, 3, 640, 640])]

        def run(self, _out, _feed):
            # Post-NMS (1, 2, 6): 2 animals with conf > 0.38
            return [np.array([[[10, 10, 120, 120, 0.9, 0], [200, 200, 320, 320, 0.85, 0]]], dtype=np.float32)]

    class _StaticBatch1ReidSess:
        def get_inputs(self):
            return [types.SimpleNamespace(name="input", shape=[1, 3, 224, 224])]

        def run(self, _out, feed):
            b = next(iter(feed.values())).shape[0]
            reid_batch_sizes.append(b)
            assert b == 1
            return [np.ones((1, 512), dtype=np.float32)]

    pe._det_sess = _FakeDetSess()
    pe._reid_sess = _StaticBatch1ReidSess()
    pe._loaded_variant = pe._variant
    pe._active_provider = "CUDAExecutionProvider"
    pets = pe.extract_pets_from_bgr(np.zeros((480, 640, 3), dtype=np.uint8))
    assert len(pets) == 2
    assert reid_batch_sizes == [1, 1]
