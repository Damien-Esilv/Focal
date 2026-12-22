"""Search detail setting: a second, larger face search finds the small faces of wide shots."""
from __future__ import annotations

import os
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import make_synthetic_jpeg, unit_vec

BIG = [100, 100, 500, 600, 0.90]
BIG_AGAIN = [110, 95, 505, 610, 0.95]  # the same face, seen by the larger search
EYE_OF_BIG = [150, 200, 230, 280, 0.80]  # what a large search wrongly finds inside a close-up
SMALL = [2000, 300, 2040, 350, 0.70]


def _boxes(*rows):
    boxes = np.array(rows, dtype=np.float32).reshape(-1, 5)
    return boxes, np.zeros((len(boxes), 5, 2), dtype=np.float32) + boxes[:, None, :2]


class _Det:
    def __init__(self, fail_when_larger: bool = False) -> None:
        self.sizes: list[int] = []
        self.fail_when_larger = fail_when_larger

    def detect(self, _bgr, input_size=None, max_num=0, metric="default"):
        self.sizes.append(input_size[0] if input_size else 640)
        if input_size is None:
            return _boxes(BIG)
        if self.fail_when_larger:
            raise RuntimeError("not enough graphics memory")
        return _boxes(BIG_AGAIN, EYE_OF_BIG, SMALL)


class _Rec:
    input_size = (112, 112)

    def get_feat(self, crops):
        return np.ones((len(crops), 512), dtype=np.float32)


def _app(det: _Det) -> types.SimpleNamespace:
    return types.SimpleNamespace(det_model=det, models={"detection": det, "recognition": _Rec()})


@pytest.fixture
def engine(monkeypatch):
    from insightface.utils import face_align

    from core.face_engine import FaceEngine

    monkeypatch.setattr(face_align, "norm_crop", lambda *_a, **_k: np.zeros((112, 112, 3), np.uint8))
    return FaceEngine()


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch) -> Path:
    from core import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return tmp_path


PHOTO = np.zeros((1600, 2400, 3), np.uint8)


def test_standard_search_looks_once(engine) -> None:
    det = _Det()
    faces = engine._extract_faces_from_bgr(_app(det), PHOTO)
    assert det.sizes == [640]
    assert [f["bbox"][:2] for f in faces] == [[100, 100]]


@pytest.mark.parametrize(("detail", "size"), [("high", 1280), ("max", 1920)])
def test_larger_search_adds_small_faces_and_keeps_close_ups(engine, detail: str, size: int) -> None:
    det = _Det()
    standard = engine._extract_faces_from_bgr(_app(_Det()), PHOTO)
    faces = engine._extract_faces_from_bgr(_app(det), PHOTO, detail=detail)
    assert det.sizes == [640, size]
    assert faces[0]["bbox"] == standard[0]["bbox"], "faces of the standard search must not change"
    assert [f["bbox"][:2] for f in faces] == [[100, 100], [2000, 300]], "the same face or a part of it was added"


def test_small_face_seen_by_both_searches_uses_the_more_precise_one(engine) -> None:
    """At 640 px the eyes of a tiny face are badly placed, and the person is then not recognised."""
    imprecise, lonely = [1990, 290, 2050, 345, 0.6], [900, 900, 940, 950, 0.6]

    class _Both(_Det):
        def detect(self, _bgr, input_size=None, **_kw):
            return _boxes(BIG, imprecise, lonely) if input_size is None else _boxes(BIG_AGAIN, SMALL)

    faces = engine._extract_faces_from_bgr(_app(_Both()), PHOTO, detail="max")
    assert sorted(f["bbox"][:2] for f in faces) == [[100, 100], [900, 900], [2000, 300]]


def test_larger_search_continues_on_the_processor_when_the_gpu_fails(engine, data_dir, monkeypatch) -> None:
    cpu_det = _Det()
    built: list[int] = []
    monkeypatch.setattr(engine, "_active_provider", "CUDAExecutionProvider")
    monkeypatch.setattr(engine, "_build_cpu_app", lambda _cls: built.append(1) or _app(cpu_det))
    gpu = _Det(fail_when_larger=True)
    for _ in range(2):
        faces = engine._extract_faces_from_bgr(_app(gpu), PHOTO, detail="max")
        assert len(faces) == 2
    assert gpu.sizes == [640, 1920, 640], "the GPU keeps the standard search and is not asked to fail again"
    assert built == [1]


def test_every_face_gets_its_own_sharpness(engine) -> None:
    from core.face_engine import _compute_face_sharpness

    rng = np.random.default_rng(0)
    photo = rng.integers(0, 255, PHOTO.shape, dtype=np.uint8)
    photo[100:600, 100:500] //= 8
    faces = engine._extract_faces_from_bgr(_app(_Det()), photo, detail="max")
    assert [f["sharpness"] for f in faces] == [_compute_face_sharpness(photo, f["bbox"]) for f in faces]
    assert faces[0]["sharpness"] != faces[1]["sharpness"]


def test_index_searches_again_only_when_more_detail_is_asked(tmp_path: Path, monkeypatch) -> None:
    import core.pipeline as pipe

    seen: list[str] = []

    def extract(_app, _bgr, detail="standard"):
        seen.append(detail)
        count = {"standard": 1, "high": 2, "max": 3}[detail]
        return [
            {"embedding": unit_vec(i), "bbox": [i, 0, 9, 9], "bbox_norm": [0, 0, 0.1, 0.1], "det_score": 0.9}
            for i in range(count)
        ]

    monkeypatch.setattr(pipe.engine, "ensure_loaded", lambda: object())
    monkeypatch.setattr(pipe.engine, "_extract_faces_from_bgr", extract)
    photos = {name: tmp_path / name for name in ("a.jpg", "b.jpg", "c.jpg")}
    for path in photos.values():
        make_synthetic_jpeg(path)
    cache = tmp_path / "index.npz"

    def index(detail: str, names=("a.jpg", "b.jpg", "c.jpg"), **kw) -> list[int]:
        chosen = {n: photos[n] for n in names}
        data = pipe.index_event_media(chosen, cache, include_humans=True, include_pets=False, face_detail=detail, **kw)
        return np.bincount(data["face_file_indices"], minlength=len(data["indexed_files"])).tolist()

    assert index("standard") == [1, 1, 1]
    # stopped after the first photo: it is upgraded, the others keep the faces they had
    stop = threading.Event()
    assert sorted(index("max", cancel_event=stop, on_progress=lambda cur, *_: stop.set() if cur == 1 else None)) == [1, 1, 3]
    assert index("max") == [3, 3, 3]
    assert seen.count("max") == 3, "a photo already searched in detail was searched again"

    seen.clear()
    assert index("standard") == [3, 3, 3]
    assert index("high") == [3, 3, 3]
    assert seen == [], "a lower detail must reuse the better cache"


def test_recalculation_knows_when_the_cache_lacks_detail(tmp_path: Path) -> None:
    from core.face_engine import FaceEngine
    from core.pipeline import cache_lacks_face_detail

    def cached(details: list[str] | None) -> dict:
        data = {
            "indexed_files": ["a.jpg", "b.jpg"],
            "indexed_modes": ["human"],
            "file_modes": ["h", "h"],
            "face_file_indices": np.zeros(0, np.int32),
            "face_embeddings": np.zeros((0, 512), np.float32),
            "face_bboxes": np.zeros((0, 4), np.float32),
            "face_scores": np.zeros(0, np.float32),
        }
        if details is not None:
            data["file_details"] = details
        FaceEngine.save_index(tmp_path / "i.npz", data)
        return FaceEngine.load_index(tmp_path / "i.npz")

    assert cache_lacks_face_detail(cached(["max", "standard"]), "max")
    assert not cache_lacks_face_detail(cached(["max", "max"]), "high")
    assert not cache_lacks_face_detail(cached(None), "standard"), "a cache made by an older version is standard"
    assert cache_lacks_face_detail(cached(None), "high")


def test_setting_defaults_to_standard_and_refuses_unknown_values(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    import core.storage as storage
    from app import app

    monkeypatch.setattr(storage, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    client = TestClient(app)
    assert client.get("/api/settings").json()["face_search_detail"] == "standard"
    assert client.put("/api/settings", json={"face_search_detail": "max"}).json()["face_search_detail"] == "max"
    client.put("/api/settings", json={"face_search_detail": "enormous"})
    assert client.get("/api/settings").json()["face_search_detail"] == "max"


def test_real_models_find_small_faces_of_a_wide_shot(data_dir: Path, monkeypatch) -> None:
    import cv2
    import insightface

    models = os.environ.get("FOCAL_E2E_MODELS_DIR", "")
    if not models or not (Path(models) / "insightface").is_dir():
        pytest.skip("FOCAL_E2E_MODELS_DIR is not set")
    from core import config
    from core.face_engine import FaceEngine

    monkeypatch.setattr(config, "INSIGHTFACE_ROOT", Path(models) / "insightface")
    monkeypatch.setenv("FOCAL_OFFLINE_TESTS", "0")
    monkeypatch.setattr("core.model_hub.is_model_installed", lambda _id: True)
    group = cv2.imread(str(Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"))
    tile = cv2.resize(group, (750, 519), interpolation=cv2.INTER_AREA)
    wide = np.full((4000, 6000, 3), 90, np.uint8)
    for y in range(0, 4000 - 519, 519):
        for x in range(0, 6000, 750):
            wide[y : y + 519, x : x + 750] = tile
    total = 6 * 8 * 7

    engine = FaceEngine()
    app = engine.ensure_loaded()
    people = np.stack([f["embedding"] for f in engine._extract_faces_from_bgr(app, group)])

    def recognised(photo, detail: str) -> int:
        faces = engine._extract_faces_from_bgr(app, photo, detail=detail)
        return sum(float((people @ f["embedding"]).max()) > 0.5 for f in faces)

    assert len(people) == 6
    assert recognised(wide, "standard") < total * 0.5
    assert recognised(wide, "high") > total * 0.95
    assert recognised(wide, "max") > total * 0.95
    assert recognised(group, "max") == 6
