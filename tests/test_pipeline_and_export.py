from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from core.face_engine import match_people
from core.geo_exif import copy_with_optional_gps, has_gps_exif
from core.pipeline import export_matches
from tests.helpers import make_synthetic_jpeg as _make_synthetic_jpeg
from tests.helpers import unit_vec as _unit_vec


def test_multi_person_matching_and_shared_photo_export(tmp_path: Path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    p1 = src_dir / "photo_both.jpg"
    p2 = src_dir / "photo_alice_only.jpg"
    _make_synthetic_jpeg(p1)
    _make_synthetic_jpeg(p2)

    vec_alice = np.zeros(512, dtype=np.float32)
    vec_alice[0] = 1.0
    vec_bob = np.zeros(512, dtype=np.float32)
    vec_bob[1] = 1.0

    index_data = {
        "indexed_files": ["photo_both.jpg", "photo_alice_only.jpg"],
        "face_file_indices": np.array([0, 0, 1], dtype=np.int32),
        "face_embeddings": np.stack([vec_alice, vec_bob, vec_alice], axis=0),
        "face_bboxes": np.zeros((3, 4), dtype=np.float32),
        "face_scores": np.array([0.99, 0.98, 0.97], dtype=np.float32),
    }

    raw_matches = match_people(
        index_data,
        {"prs_alice": [vec_alice], "prs_bob": [vec_bob]},
        threshold=0.50,
    )
    assert [m["filename"] for m in raw_matches["prs_alice"]] == ["photo_both.jpg", "photo_alice_only.jpg"]
    assert [m["filename"] for m in raw_matches["prs_bob"]] == ["photo_both.jpg"]

    out_dir = tmp_path / "external_output"
    event = {
        "id": "evt_test_multi",
        "name": "Summer Gala",
        "output_dir": str(out_dir),
        "threshold": 0.50,
        "location": {"label": "Paris", "lat": 48.85837, "lon": 2.29448, "apply_if_missing": True},
    }
    res = export_matches(
        event=event,
        person_names={"prs_alice": "Alice", "prs_bob": "Bob"},
        raw_matches=raw_matches,
        photo_map={"photo_both.jpg": p1, "photo_alice_only.jpg": p2},
        total_photos=2,
        total_faces=3,
    )

    alice_dir = out_dir / "Summer Gala" / "Alice"
    bob_dir = out_dir / "Summer Gala" / "Bob"

    assert (alice_dir / "photo_both.jpg").exists()
    assert (bob_dir / "photo_both.jpg").exists()
    assert (alice_dir / "photo_alice_only.jpg").exists()
    assert not (bob_dir / "photo_alice_only.jpg").exists()
    assert has_gps_exif(alice_dir / "photo_both.jpg")
    assert has_gps_exif(bob_dir / "photo_both.jpg")

    # Shared metadata populated & metadata_summary recap
    alice_shared = [m for m in res["people"]["prs_alice"]["matches"] if m["filename"] == "photo_both.jpg"][0]
    assert alice_shared["shared_with"] == ["Bob"]
    ms = res["metadata_summary"]
    assert ms["unique_matched_photos"] == 2
    assert ms["total_exported_copies"] == 3
    assert ms["shared_photos"] == 1
    assert ms["gps"]["outcome"] == "from_settings"
    assert ms["gps"]["injected"] == 2

    # Hybrid GPS check: one photo already has GPS, one lacks GPS -> outcome == "hybrid"
    p1_with_gps = src_dir / "photo_with_gps.jpg"
    copy_with_optional_gps(p1, p1_with_gps, lat=40.7128, lon=-74.0060, apply_if_missing=True)
    res_hybrid = export_matches(
        event=event,
        person_names={"prs_alice": "Alice"},
        raw_matches={"prs_alice": [{"filename": "photo_with_gps.jpg", "score": 0.9, "co_match_ids": []}, {"filename": "photo_alice_only.jpg", "score": 0.85, "co_match_ids": []}]},
        photo_map={"photo_with_gps.jpg": p1_with_gps, "photo_alice_only.jpg": p2},
        total_photos=2,
        total_faces=2,
    )
    assert res_hybrid["metadata_summary"]["gps"]["outcome"] == "hybrid"
    assert res_hybrid["metadata_summary"]["gps"]["kept_existing"] == 1
    assert res_hybrid["metadata_summary"]["gps"]["injected"] == 1


def test_no_empty_folders_when_zero_matches(tmp_path: Path):
    from core.storage import RESULTS_DIR, save_event_results

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    p1 = src_dir / "only_alice.jpg"
    _make_synthetic_jpeg(p1)

    out_dir = tmp_path / "out"
    event = {
        "id": "evt_no_empty",
        "name": "Gala Empty Check",
        "output_dir": str(out_dir),
        "threshold": 0.42,
        "location": {"apply_if_missing": False},
    }
    try:
        # Alice matches 1 photo, Bob matches 0 -> Bob's folder must NOT be created
        res1 = export_matches(
            event=event,
            person_names={"prs_a": "Alice", "prs_b": "Bob"},
            raw_matches={"prs_a": [{"filename": "only_alice.jpg", "score": 0.9, "co_match_ids": []}], "prs_b": []},
            photo_map={"only_alice.jpg": p1},
            total_photos=1,
            total_faces=1,
        )
        save_event_results(event["id"], res1)
        assert (out_dir / "Gala Empty Check" / "Alice" / "only_alice.jpg").exists()
        assert not (out_dir / "Gala Empty Check" / "Bob").exists()
        assert res1["people"]["prs_b"]["folder_path"] == ""

        # Re-run with 0 matches for everyone -> stale file and empty folders are cleaned up
        export_matches(
            event=event,
            person_names={"prs_a": "Alice", "prs_b": "Bob"},
            raw_matches={"prs_a": [], "prs_b": []},
            photo_map={"only_alice.jpg": p1},
            total_photos=1,
            total_faces=1,
        )
        assert not (out_dir / "Gala Empty Check" / "Alice").exists()
        assert not (out_dir / "Gala Empty Check").exists()
    finally:
        (RESULTS_DIR / "evt_no_empty.json").unlink(missing_ok=True)


def test_matched_face_bbox_norm_exported(tmp_path: Path):
    from core.storage import RESULTS_DIR

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    img_path = src_dir / "group.jpg"
    _make_synthetic_jpeg(img_path, size=(400, 200))

    v_alice = _unit_vec(0)
    index_data = {
        "indexed_files": ["group.jpg"],
        "face_file_indices": np.array([0], dtype=np.int32),
        "face_embeddings": np.stack([v_alice], axis=0),
        "face_bboxes": np.array([[100.0, 50.0, 200.0, 150.0]], dtype=np.float32),
        "face_scores": np.array([0.99], dtype=np.float32),
    }
    raw_matches = match_people(index_data, {"prs_a": [v_alice]}, threshold=0.50)
    assert raw_matches["prs_a"][0]["bbox"] == [100.0, 50.0, 200.0, 150.0]

    out_dir = tmp_path / "out"
    event = {"id": "evt_bbox_test", "name": "BBox Gala", "output_dir": str(out_dir), "threshold": 0.50, "location": {"apply_if_missing": False}}
    try:
        res = export_matches(
            event=event,
            person_names={"prs_a": "Alice"},
            raw_matches=raw_matches,
            photo_map={"group.jpg": img_path},
            total_photos=1,
            total_faces=1,
        )
        m = res["people"]["prs_a"]["matches"][0]
        assert m["bbox_norm"] == [0.25, 0.25, 0.5, 0.75]
    finally:
        (RESULTS_DIR / "evt_bbox_test.json").unlink(missing_ok=True)


def test_export_blurry_duplicate_filters_and_zip_download(tmp_path: Path, monkeypatch):
    import zipfile
    import io
    import core.storage as storage_mod

    monkeypatch.setattr(storage_mod, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(storage_mod, "CACHE_DIR", tmp_path / "cache")

    src_dir = tmp_path / "src"
    src_dir.mkdir()

    # 1. Flat uniform blurry image (variance ~ 0)
    blurry_path = src_dir / "blurry.jpg"
    Image.new("RGB", (320, 240), (120, 130, 140)).save(blurry_path, format="JPEG")

    # 2. Sharp textured checkerboard portrait image + a burst near-duplicate of it
    arr = np.zeros((320, 320, 3), dtype=np.uint8)
    for y in range(0, 320, 8):
        for x in range(0, 320, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                arr[y : y + 8, x : x + 8] = (230, 210, 190)
            else:
                arr[y : y + 8, x : x + 8] = (20, 35, 65)
    sharp1 = src_dir / "sharp_01.jpg"
    sharp2 = src_dir / "sharp_02_dup.jpg"
    Image.fromarray(arr).save(sharp1, format="JPEG", quality=95)
    # Slight brightness nudge for burst near-duplicate (dHash identical)
    arr2 = np.clip(arr.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    Image.fromarray(arr2).save(sharp2, format="JPEG", quality=92)

    out_dir = tmp_path / "out"
    event = {
        "id": "evt_filter_zip",
        "name": "Filter Gala",
        "output_dir": str(out_dir),
        "threshold": 0.42,
        "filter_blurry": True,
        "filter_duplicates": True,
        "location": {"apply_if_missing": False},
    }
    raw_matches = {
        "prs_a": [
            {"filename": "blurry.jpg", "score": 0.88, "co_match_ids": [], "bbox": [10, 10, 80, 80]},
            {"filename": "sharp_01.jpg", "score": 0.81, "co_match_ids": ["prs_b"], "bbox": [20, 20, 100, 100]},
            {"filename": "sharp_02_dup.jpg", "score": 0.72, "co_match_ids": [], "bbox": [20, 20, 100, 100]},
        ],
        "prs_b": [
            {"filename": "sharp_01.jpg", "score": 0.79, "co_match_ids": ["prs_a"], "bbox": [140, 20, 220, 100]},
        ],
    }
    photo_map = {"blurry.jpg": blurry_path, "sharp_01.jpg": sharp1, "sharp_02_dup.jpg": sharp2}

    res = export_matches(
        event=event,
        person_names={"prs_a": "Alice", "prs_b": "Bob"},
        raw_matches=raw_matches,
        photo_map=photo_map,
        total_photos=3,
        total_faces=4,
    )
    alice_files = [m["filename"] for m in res["people"]["prs_a"]["matches"]]
    assert alice_files == ["sharp_01.jpg"]
    assert res["metadata_summary"]["filtered_blurry"] == 1
    assert res["metadata_summary"]["filtered_duplicates"] == 1

    monkeypatch.setattr(storage_mod, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(storage_mod, "PEOPLE_DIR", tmp_path / "people")
    storage_mod.save_state({"events": [event], "people": [], "settings": {"auto_clear_cache_on_exit": True}})
    storage_mod.save_event_results("evt_filter_zip", res)

    client = TestClient(app)
    r_zip = client.get("/api/events/evt_filter_zip/results/zip?person_id=all")
    assert r_zip.status_code == 200
    assert r_zip.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        # Group photo appears ONCE without duplicate in All ZIP
        assert zf.namelist() == ["sharp_01.jpg"]


def test_independent_pet_threshold_clear_all_caches_and_open_folder_fallback(tmp_path: Path, monkeypatch):
    import sys

    import core.storage as storage_mod

    state_file = tmp_path / "state.json"
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    for d in (cache_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(storage_mod, "STATE_FILE", state_file)
    monkeypatch.setattr(storage_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(storage_mod, "RESULTS_DIR", results_dir)

    client = TestClient(app)

    # 1. Event stores independent threshold & pet_threshold
    r_ev = client.post(
        "/api/events",
        json={"name": "Pet Threshold Event", "threshold": 0.36, "pet_threshold": 0.58},
    )
    assert r_ev.status_code == 200
    ev = r_ev.json()
    assert abs(ev["threshold"] - 0.36) < 1e-6
    assert abs(ev["pet_threshold"] - 0.58) < 1e-6

    r_upd = client.put(f"/api/events/{ev['id']}", json={"pet_threshold": 0.62})
    assert r_upd.status_code == 200
    assert abs(r_upd.json()["threshold"] - 0.36) < 1e-6
    assert abs(r_upd.json()["pet_threshold"] - 0.62) < 1e-6

    # 2. Seed event cache files and verify DELETE /api/cache clears all caches
    ev_photos = cache_dir / ev["id"] / "photos"
    ev_photos.mkdir(parents=True, exist_ok=True)
    _make_synthetic_jpeg(ev_photos / "a.jpg")
    r_list = client.get("/api/events")
    assert r_list.status_code == 200
    assert r_list.json()[0]["cache_stats"]["cached_photos"] == 1

    r_clr = client.delete("/api/cache")
    assert r_clr.status_code == 200
    body_clr = r_clr.json()
    assert body_clr["cleared"] is True
    assert body_clr["events"][0]["cache_stats"]["cached_photos"] == 0

    # 3. open-folder falls back cleanly to parent/fallback_path when event folder does not exist (0 matches)
    parent_out = tmp_path / "DownloadsFocal"
    parent_out.mkdir(parents=True, exist_ok=True)
    opened_paths: list[list[str]] = []
    import routes.events as events_route
    monkeypatch.setattr(events_route.subprocess, "Popen", lambda args, **kw: opened_paths.append(list(args)))
    if sys.platform == "win32":
        monkeypatch.setattr(events_route.os, "startfile", lambda p: opened_paths.append([p]), raising=False)

    r_open = client.post(
        "/api/open-folder",
        json={"path": str(parent_out / "NonExistentEvent"), "fallback_path": str(parent_out)},
    )
    assert r_open.status_code == 200
    assert Path(r_open.json()["opened"]).resolve() == parent_out.resolve()
    assert len(opened_paths) == 1


def test_removing_last_match_deletes_empty_folders_but_keeps_filter_tab(tmp_path: Path, monkeypatch):
    import core.storage as st

    state_file = tmp_path / "state.json"
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(st, "STATE_FILE", state_file)
    monkeypatch.setattr(st, "RESULTS_DIR", results_dir)

    event_dir = tmp_path / "out" / "Gala Cleanup"
    alice_dir = event_dir / "Alice"
    bob_dir = event_dir / "Bob"
    alice_dir.mkdir(parents=True, exist_ok=True)
    bob_dir.mkdir(parents=True, exist_ok=True)
    _make_synthetic_jpeg(alice_dir / "fp_a.jpg")
    _make_synthetic_jpeg(bob_dir / "fp_b.jpg")
    (alice_dir / ".DS_Store").write_bytes(b"")

    st.save_event_results(
        "evt_del_cleanup",
        {
            "event_id": "evt_del_cleanup",
            "event_folder": str(event_dir),
            "people": {
                "prs_a": {
                    "person_id": "prs_a",
                    "person_name": "Alice",
                    "folder_path": str(alice_dir),
                    "matches": [{"filename": "fp_a.jpg", "score": 0.45}],
                    "exported_filenames": ["fp_a.jpg"],
                },
                "prs_b": {
                    "person_id": "prs_b",
                    "person_name": "Bob",
                    "folder_path": str(bob_dir),
                    "matches": [{"filename": "fp_b.jpg", "score": 0.48}],
                    "exported_filenames": ["fp_b.jpg"],
                },
            },
        },
    )

    client = TestClient(app)
    # Remove Alice's sole false-positive -> Alice's folder deleted, Bob's + event folder preserved, Alice tab retained at 0
    r1 = client.delete("/api/events/evt_del_cleanup/matches/prs_a/fp_a.jpg")
    assert r1.status_code == 200
    res1 = r1.json()["results"]
    assert "prs_a" in res1["people"]
    assert res1["people"]["prs_a"]["matches"] == []
    assert res1["people"]["prs_a"]["folder_path"] == ""
    assert not alice_dir.exists()
    assert bob_dir.exists() and event_dir.exists()

    # Remove Bob's sole false-positive -> Bob's folder and empty parent event folder deleted, both filter tabs retained at 0
    r2 = client.delete("/api/events/evt_del_cleanup/matches/prs_b/fp_b.jpg")
    assert r2.status_code == 200
    res2 = r2.json()["results"]
    assert list(res2["people"].keys()) == ["prs_a", "prs_b"]
    assert res2["people"]["prs_b"]["matches"] == []
    assert not bob_dir.exists()
    assert not event_dir.exists()
