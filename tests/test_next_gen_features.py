"""Unit tests for Focal Next-Gen features: HEIC/RAW/ZIP, clustering, bursts, SQLite WAL, camera offsets & OpenVINO."""
from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import piexif
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from core.clustering import cluster_unknown_faces
from core.face_engine import engine
from core.geo_exif import prepare_metadata_plan, scan_camera_models
from core.media_loader import (
    MediaDecodeError,
    extract_raw_preview_bytes,
    extract_zip_source,
    inspect_zip_images,
    load_image_bgr_strict,
)
from scripts.setup_runtime import plan_runtime_candidates

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_jpeg_bytes(size: tuple[int, int] = (240, 180), color: tuple[int, int, int] = (90, 130, 170)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _unit_vec(idx: int, dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx % dim] = 1.0
    return v


def test_tauri_drag_drop_disabled_for_html5_drop():
    cfg = json.loads((PROJECT_ROOT / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    win = cfg["app"]["windows"][0]
    assert win.get("dragDropEnabled") is False


def test_media_loader_heif_raw_and_zip(tmp_path: Path, monkeypatch):
    import core.media_loader as ml

    # 1. Real HEIC decode via pillow-heif
    heic_path = tmp_path / "iphone_shot.heic"
    import pillow_heif

    pillow_heif.register_heif_opener()
    Image.new("RGB", (160, 120), (40, 120, 200)).save(heic_path, format="HEIF")
    bgr = load_image_bgr_strict(heic_path)
    assert bgr.shape == (120, 160, 3)

    # 2. Graceful explicit error if pillow-heif is unavailable (while JPEG still works!)
    jpg_path = tmp_path / "normal.jpg"
    jpg_path.write_bytes(_make_jpeg_bytes((120, 90)))
    monkeypatch.setattr(ml, "_heif_checked", True)
    monkeypatch.setattr(ml, "_heif_available", False)
    try:
        try:
            load_image_bgr_strict(heic_path)
            assert False, "Expected MediaDecodeError when pillow-heif is unavailable"
        except MediaDecodeError as exc:
            assert exc.code == "heif_unavailable"
        assert load_image_bgr_strict(jpg_path).shape == (90, 120, 3)
    finally:
        monkeypatch.setattr(ml, "_heif_checked", False)

    # 3. Synthetic RAW (.cr3) with embedded JPEG preview
    raw_path = tmp_path / "IMG_0001.CR3"
    preview_jpg = _make_jpeg_bytes((320, 240), (150, 80, 60))
    raw_path.write_bytes(b"RAWHEADER" + b"\x00" * 64 + preview_jpg + b"\x00" * 32)
    extracted_preview = extract_raw_preview_bytes(raw_path)
    assert extracted_preview is not None
    raw_bgr = load_image_bgr_strict(raw_path)
    assert raw_bgr.shape == (240, 320, 3)

    # 4. Safe ZIP inspection & extraction (skips __MACOSX, dotfiles, and zip-slip paths)
    zip_path = tmp_path / "album.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Album/photo_1.jpg", _make_jpeg_bytes((100, 100)))
        zf.writestr("Album/photo_2.CR3", raw_path.read_bytes())
        zf.writestr("__MACOSX/._photo_1.jpg", b"junk")
        zf.writestr("../../evil.jpg", _make_jpeg_bytes((50, 50)))

    count, names = inspect_zip_images(zip_path)
    assert count == 2
    assert set(names) == {"photo_1.jpg", "photo_2.CR3"}

    dest_dir = tmp_path / "extracted"
    files = extract_zip_source(zip_path, dest_dir)
    assert len(files) == 2
    assert not (tmp_path / "evil.jpg").exists()


def test_unknown_face_clustering_modes_and_promote(tmp_path: Path, monkeypatch):
    import core.storage as st

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")

    # 3 photos:
    # - p1.jpg: Known Alice (face 0) + Unknown Friend Bob (face 1)
    # - p2.jpg: Known Alice (face 0) + Unknown Friend Bob (face 1)
    # - p3.jpg: Unknown Stranger Carol (face 0)
    # - p4.jpg: Unknown Stranger Carol (face 0)
    v_alice = _unit_vec(0)
    v_bob = _unit_vec(5)
    v_carol = _unit_vec(12)

    index_data = {
        "indexed_files": ["p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg"],
        "indexed_modes": ["human"],
        "face_file_indices": np.array([0, 0, 1, 1, 2, 3], dtype=np.int32),
        "face_embeddings": np.stack([v_alice, v_bob, v_alice, v_bob, v_carol, v_carol], axis=0),
        "face_bboxes": np.array(
            [
                [10, 10, 80, 80],
                [120, 10, 190, 80],
                [10, 10, 80, 80],
                [120, 10, 190, 80],
                [20, 20, 90, 90],
                [20, 20, 90, 90],
            ],
            dtype=np.float32,
        ),
        "face_bboxes_norm": np.array(
            [
                [0.05, 0.05, 0.35, 0.45],
                [0.55, 0.05, 0.85, 0.45],
                [0.05, 0.05, 0.35, 0.45],
                [0.55, 0.05, 0.85, 0.45],
                [0.1, 0.1, 0.4, 0.5],
                [0.1, 0.1, 0.4, 0.5],
            ],
            dtype=np.float32,
        ),
        "face_scores": np.array([0.99, 0.96, 0.98, 0.95, 0.97, 0.94], dtype=np.float32),
        "face_sharpness": np.array([200.0, 240.0, 180.0, 190.0, 150.0, 140.0], dtype=np.float32),
    }
    matched_results = {
        "event_id": "evt_clu",
        "people": {
            "prs_alice": {
                "person_id": "prs_alice",
                "person_name": "Alice",
                "matches": [
                    {"filename": "p1.jpg", "score": 0.91, "bbox_norm": [0.05, 0.05, 0.35, 0.45]},
                    {"filename": "p2.jpg", "score": 0.89, "bbox_norm": [0.05, 0.05, 0.35, 0.45]},
                ],
            }
        },
    }

    assert cluster_unknown_faces(index_data, matched_results, mode="off") == []

    # Co-occurring mode: ONLY Friend Bob (appears on Alice's photos p1 & p2), NOT Stranger Carol!
    co_clusters = cluster_unknown_faces(index_data, matched_results, mode="cooccurring")
    assert len(co_clusters) == 1
    assert co_clusters[0]["photo_count"] == 2
    assert {f["filename"] for f in co_clusters[0]["faces"]} == {"p1.jpg", "p2.jpg"}

    # All mode: both Friend Bob and Stranger Carol
    all_clusters = cluster_unknown_faces(index_data, matched_results, mode="all")
    assert len(all_clusters) == 2

    # Test API promote endpoint
    photos_dir = st.get_event_photos_dir("evt_clu")
    for fn in ("p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg"):
        (photos_dir / fn).write_bytes(_make_jpeg_bytes((200, 180)))
    engine.save_index(st.get_event_embeddings_path("evt_clu"), index_data)
    st.save_state(
        {
            "events": [
                {
                    "id": "evt_clu",
                    "name": "Gala",
                    "source_type": "url",
                    "source": "https://example.org",
                    "cluster_mode": "cooccurring",
                    "selected_person_ids": ["prs_alice"],
                }
            ],
            "people": [{"id": "prs_alice", "name": "Alice", "photos": []}],
            "settings": {},
        }
    )
    st.save_event_results("evt_clu", matched_results)

    client = TestClient(app)
    r_get = client.get("/api/events/evt_clu/clusters")
    assert r_get.status_code == 200
    assert len(r_get.json()["clusters"]) == 1
    cid = r_get.json()["clusters"][0]["cluster_id"]

    r_pro = client.post(f"/api/events/evt_clu/clusters/{cid}/promote", json={"name": "Bob"})
    assert r_pro.status_code == 200
    body = r_pro.json()
    assert body["person"]["name"] == "Bob"
    assert body["added_photos"] == 2
    assert body["person"]["id"] in body["event"]["selected_person_ids"]

    # Immediately after promote:
    # 1) Bob disappears from Unknown faces discovered
    r_after = client.get("/api/events/evt_clu/clusters")
    assert r_after.status_code == 200
    assert r_after.json()["clusters"] == []

    # 2) Bob is already visible in Results with his 2 photos & shared_with Alice
    r_res = client.get("/api/events/evt_clu/results")
    assert r_res.status_code == 200
    bob_res = r_res.json()["results"]["people"].get(body["person"]["id"])
    assert bob_res is not None
    assert len(bob_res["matches"]) == 2
    assert "Alice" in bob_res["matches"][0]["shared_with"]


def test_burst_select_deletes_unselected_from_output_keeps_cache(tmp_path: Path, monkeypatch):
    import core.storage as st

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")

    cache_photos = st.get_event_photos_dir("evt_burst")
    out_alice = tmp_path / "out" / "Party" / "Alice"
    out_alice.mkdir(parents=True)
    for fn in ("b1.jpg", "b2.jpg"):
        raw = _make_jpeg_bytes((200, 150))
        (cache_photos / fn).write_bytes(raw)
        (out_alice / fn).write_bytes(raw)

    st.save_state(
        {
            "events": [{"id": "evt_burst", "name": "Party", "source_type": "url", "source": "https://ex.org"}],
            "people": [{"id": "prs_a", "name": "Alice", "photos": []}],
            "settings": {},
        }
    )
    st.save_event_results(
        "evt_burst",
        {
            "event_id": "evt_burst",
            "event_folder": str(tmp_path / "out" / "Party"),
            "people": {
                "prs_a": {
                    "person_id": "prs_a",
                    "person_name": "Alice",
                    "folder_path": str(out_alice),
                    "matches": [
                        {"filename": "b1.jpg", "score": 0.88, "sharpness": 310.0, "burst_group_id": "burst_001", "burst_size": 2},
                        {"filename": "b2.jpg", "score": 0.85, "sharpness": 120.0, "burst_group_id": "burst_001", "burst_size": 2},
                    ],
                    "exported_filenames": ["b1.jpg", "b2.jpg"],
                    "burst_groups": {
                        "burst_001": {
                            "burst_id": "burst_001",
                            "best": "b1.jpg",
                            "members": [
                                {"filename": "b1.jpg", "score": 0.88, "sharpness": 310.0, "kept": True, "is_best": True},
                                {"filename": "b2.jpg", "score": 0.85, "sharpness": 120.0, "kept": True, "is_best": False},
                            ],
                        }
                    },
                }
            },
        },
    )

    client = TestClient(app)
    r = client.post(
        "/api/events/evt_burst/bursts/burst_001/select",
        json={"person_id": "prs_a", "keep_filenames": ["b1.jpg"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["deleted"] == 1
    assert (out_alice / "b1.jpg").exists()
    assert not (out_alice / "b2.jpg").exists()
    # Source cache must NEVER be deleted
    assert (cache_photos / "b2.jpg").exists()


def test_sqlite_wal_migration_from_legacy_state_json(tmp_path: Path, monkeypatch):
    import core.storage as st

    state_file = tmp_path / "state.json"
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", state_file)
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", results_dir)

    legacy = {
        "events": [{"id": "evt_leg", "name": "Legacy Event", "source_type": "url", "source": "https://legacy.test"}],
        "people": [{"id": "prs_leg", "name": "Damien", "photos": []}],
        "settings": {"auto_clear_cache_on_exit": False},
    }
    state_file.write_text(json.dumps(legacy), encoding="utf-8")
    (results_dir / "evt_leg.json").write_text(json.dumps({"event_id": "evt_leg", "people": {}}), encoding="utf-8")

    loaded = st.load_state()
    assert loaded["events"][0]["id"] == "evt_leg"
    assert loaded["people"][0]["name"] == "Damien"
    assert loaded["settings"]["auto_clear_cache_on_exit"] is False
    assert (tmp_path / "state.db").exists()
    assert (tmp_path / "state.json.migrated.bak").exists()
    assert st.load_event_results("evt_leg") == {"event_id": "evt_leg", "people": {}}

    conn = sqlite3.connect(str(tmp_path / "state.db"))
    try:
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(journal).lower() == "wal"
    finally:
        conn.close()


def test_per_camera_clock_offset_scan_and_apply(tmp_path: Path):
    def _save_exif_jpg(path: Path, make: bytes, model: bytes, dt_bytes: bytes) -> None:
        raw = _make_jpeg_bytes((160, 120))
        path.write_bytes(raw)
        exif_bytes = piexif.dump(
            {
                "0th": {piexif.ImageIFD.Make: make, piexif.ImageIFD.Model: model, piexif.ImageIFD.DateTime: dt_bytes},
                "Exif": {piexif.ExifIFD.DateTimeOriginal: dt_bytes},
                "GPS": {},
                "1st": {},
                "thumbnail": None,
            }
        )
        piexif.insert(exif_bytes, str(path))

    p_r6 = tmp_path / "r6.jpg"
    p_90d = tmp_path / "90d.jpg"
    _save_exif_jpg(p_r6, b"Canon", b"Canon EOS R6", b"2026:12:12 21:00:00")
    _save_exif_jpg(p_90d, b"Canon", b"Canon EOS 90D", b"2026:12:12 22:00:00")

    cams = scan_camera_models([p_r6, p_90d])
    models = {c["model"]: c["count"] for c in cams}
    assert models == {"Canon EOS R6": 1, "Canon EOS 90D": 1}

    dc = {
        "enabled": True,
        "start_date": "2026-12-12",
        "start_time": "20:00",
        "end_date": "2026-12-13",
        "end_time": "05:00",
        "mode": "fix_missing_or_suspect",
        "camera_offsets": {"Canon EOS 90D": -60},
    }
    plan_90d = prepare_metadata_plan(p_90d, date_config=dc)
    plan_r6 = prepare_metadata_plan(p_r6, date_config=dc)
    assert plan_90d["exif_datetime"] == "2026-12-12 21:00:00"
    assert plan_90d["date_status"] == "date_fixed_time_kept"
    assert plan_r6["exif_datetime"] == "2026-12-12 21:00:00"
    assert plan_r6["date_status"] == "kept_existing"


def test_setup_runtime_windows_intel_only_openvino():
    win_intel = plan_runtime_candidates(
        {"os_name": "Windows", "arch": "x86_64", "has_nvidia": False, "has_rocm": False, "has_intel": True}
    )
    assert win_intel[0]["provider"] == "OpenVINOExecutionProvider"
    assert any(c["provider"] == "DmlExecutionProvider" for c in win_intel)

    win_nvidia = plan_runtime_candidates(
        {"os_name": "Windows", "arch": "x86_64", "has_nvidia": True, "has_rocm": False, "has_intel": False}
    )
    assert win_nvidia[0]["provider"] == "CUDAExecutionProvider"
    assert all(c["provider"] != "OpenVINOExecutionProvider" for c in win_nvidia)

    mac_arm = plan_runtime_candidates(
        {"os_name": "macOS", "arch": "arm64", "has_nvidia": False, "has_rocm": False, "has_intel": False}
    )
    assert mac_arm[0]["provider"] == "CoreMLExecutionProvider"


def test_scraper_single_soup_probe_and_pick_source_route():
    from core.scraper import analyze_html_gallery

    html = """
    <html><head><title>Gala 2026 | PhotoClub</title></head>
    <body>
      <a href="/gallery/a1.jpg"><img src="/gallery/a1-300x200.jpg" /></a>
      <a href="/gallery/a2.jpg"><img src="/gallery/a2-300x200.jpg" /></a>
    </body></html>
    """
    info = analyze_html_gallery(html, "https://photos.example.org/gala/")
    assert info["photo_count"] == 2
    assert info["suggested_title"] == "Gala 2026"

    route_paths = set(app.openapi()["paths"].keys())
    assert "/api/pick-source" in route_paths
    assert "/api/upload-zip" in route_paths
    assert "/api/events/{event_id}/cameras" in route_paths
    assert "/api/events/{event_id}/clusters" in route_paths
    assert "/api/events/{event_id}/photo-info/{filename}" in route_paths
    assert "/api/events/{event_id}/bursts/{burst_id}/select" in route_paths


def test_cluster_promote_dedup_photo_info_upload_zip_and_default_cluster_mode(tmp_path: Path, monkeypatch):
    import core.storage as st

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")
    import routes.events as ev_routes
    monkeypatch.setattr(ev_routes, "CACHE_DIR", tmp_path / "cache")

    client = TestClient(app)

    # 1. New events default cluster_mode to "cooccurring"
    r_ev = client.post("/api/events", json={"name": "Default Cluster Event"})
    assert r_ev.status_code == 200
    ev = r_ev.json()
    assert ev["cluster_mode"] == "cooccurring"

    # 2. POST /api/upload-zip accepts valid .zip and rejects non-zip
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("shot1.jpg", _make_jpeg_bytes((160, 120)))
    r_up = client.post("/api/upload-zip", files={"file": ("weekend.zip", zip_buf.getvalue(), "application/zip")})
    assert r_up.status_code == 200
    assert r_up.json()["photo_count"] == 1
    assert r_up.json()["suggested_title"] == "weekend"

    r_bad = client.post("/api/upload-zip", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r_bad.status_code == 400

    # 3. GET /api/events/{id}/photo-info/{filename} returns EXIF camera, datetime, GPS & tags
    photos_dir = st.get_event_photos_dir(ev["id"])
    p_info = photos_dir / "night_01.jpg"
    p_info.write_bytes(_make_jpeg_bytes((320, 240)))
    exif_bytes = piexif.dump(
        {
            "0th": {piexif.ImageIFD.Make: b"Canon", piexif.ImageIFD.Model: b"Canon EOS R6"},
            "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2026:12:12 22:15:00"},
            "GPS": {
                piexif.GPSIFD.GPSLatitudeRef: b"N",
                piexif.GPSIFD.GPSLatitude: ((48, 1), (51, 1), (2400, 100)),
                piexif.GPSIFD.GPSLongitudeRef: b"E",
                piexif.GPSIFD.GPSLongitude: ((2, 1), (21, 1), (700, 100)),
            },
            "1st": {},
            "thumbnail": None,
        }
    )
    piexif.insert(exif_bytes, str(p_info))
    st.save_event_results(
        ev["id"],
        {
            "event_id": ev["id"],
            "people": {
                "prs_1": {
                    "person_id": "prs_1",
                    "person_name": "Damien",
                    "matches": [{"filename": "night_01.jpg", "score": 0.91, "applied_tags": ["Gala", "Damien"]}],
                }
            },
        },
    )
    r_pi = client.get(f"/api/events/{ev['id']}/photo-info/night_01.jpg")
    assert r_pi.status_code == 200
    pi_data = r_pi.json()
    assert pi_data["camera_model"] == "Canon EOS R6"
    assert pi_data["exif_datetime"] == "2026-12-12 22:15:00"
    assert pi_data["width"] == 320 and pi_data["height"] == 240
    assert pi_data["gps"] is not None and abs(pi_data["gps"]["lat"] - 48.8566) < 0.01
    assert pi_data["applied_tags"] == ["Gala", "Damien"]


def test_delete_and_restore_person_undo(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_mod
    import core.storage as st

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")

    person = st.create_person("Candice")
    pid = person["id"]
    pdir = st.get_person_dir(pid)
    ref_file = pdir / "ref_01.jpg"
    ref_file.write_bytes(_make_jpeg_bytes((120, 120)))
    st.add_person_photo_record(pid, {"filename": "ref_01.jpg", "valid": True, "face_count": 1})
    ev = st.create_event({"name": "Gala", "source_type": "url", "source": "https://example.org/gala"})
    assert pid in ev["selected_person_ids"]

    client = TestClient(app_mod.app)
    r_del = client.delete(f"/api/people/{pid}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert r_del.json()["name"] == "Candice"
    assert st.get_person(pid) is None
    assert not ref_file.exists()
    assert (tmp_path / "cache" / "_trash_people" / pid / "ref_01.jpg").exists()

    r_res = client.post(f"/api/people/{pid}/restore")
    assert r_res.status_code == 200
    assert r_res.json()["restored"] is True
    assert r_res.json()["person"]["name"] == "Candice"
    assert st.get_person(pid) is not None
    assert ref_file.exists()
    ev_after = st.get_event(ev["id"])
    assert pid in ev_after["selected_person_ids"]

    # Soft-deleting again and running startup cleanup purges _trash_people cleanly
    assert client.delete(f"/api/people/{pid}").status_code == 200
    assert (tmp_path / "cache" / "_trash_people" / pid).exists()
    stats = st.cleanup_incomplete_artifacts()
    assert stats["orphan_caches_removed"] == 0
    assert not (tmp_path / "cache" / "_trash_people").exists()


def test_smart_cache_reuse_signature(tmp_path: Path, monkeypatch):
    import core.storage as st

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")

    ev = st.create_event({
        "name": "Yellow",
        "source_type": "url",
        "source": "https://example.org/yellow",
        "selected_quality": "best",
    })
    sig = st.build_event_source_signature(ev)
    st.set_event_download_complete(ev["id"], True, source_signature=sig)

    cstate = st.get_event_cache_state(ev["id"])
    assert cstate["download_complete"] is True
    assert cstate["source_signature"] == sig
    assert cstate["source_changed"] is False

    # Changing non-source settings (filter_duplicates, cluster_mode, filter_blurry) keeps source_changed=False
    st.update_event(ev["id"], {"filter_duplicates": True, "filter_blurry": True, "cluster_mode": "all"})
    cstate2 = st.get_event_cache_state(ev["id"])
    assert cstate2["source_changed"] is False
    assert cstate2["download_complete"] is True

    # Changing source URL marks source_changed=True without deleting cache prematurely
    st.update_event(ev["id"], {"source": "https://example.org/yellow-v2"})
    cstate3 = st.get_event_cache_state(ev["id"])
    assert cstate3["source_changed"] is True
    assert cstate3["download_complete"] is True


def test_cluster_cache_and_fast_jpeg_preview_rendering(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_mod
    import core.storage as st
    import routes.results as rr
    import routes.shared as rs

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")
    rr._cluster_cache.clear()

    ev = st.create_event({
        "name": "FastCluster",
        "source_type": "url",
        "source": "https://example.org/fc",
        "cluster_mode": "all",
    })
    photos_dir = st.get_event_photos_dir(ev["id"])
    p1 = photos_dir / "c1.jpg"
    p2 = photos_dir / "c2.jpg"
    p1.write_bytes(_make_jpeg_bytes((1200, 900)))
    p2.write_bytes(_make_jpeg_bytes((1200, 900)))

    # Save a valid embeddings.npz with 2 identical unknown faces across c1.jpg and c2.jpg
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    np.savez(
        st.get_event_embeddings_path(ev["id"]),
        indexed_files=np.array(["c1.jpg", "c2.jpg"]),
        face_file_indices=np.array([0, 1], dtype=np.int32),
        face_embeddings=np.stack([v, v], axis=0),
        face_bboxes=np.array([[100, 100, 400, 400], [100, 100, 400, 400]], dtype=np.float32),
        face_bboxes_norm=np.array([[0.1, 0.1, 0.4, 0.4], [0.1, 0.1, 0.4, 0.4]], dtype=np.float32),
        face_scores=np.array([0.95, 0.94], dtype=np.float32),
        face_sharpness=np.array([250.0, 240.0], dtype=np.float32),
    )

    call_count = {"n": 0}
    orig_cluster_fn = rr.cluster_unknown_faces

    def _counting_cluster(*args, **kwargs):
        call_count["n"] += 1
        return orig_cluster_fn(*args, **kwargs)

    monkeypatch.setattr(rr, "cluster_unknown_faces", _counting_cluster)

    client = TestClient(app_mod.app)
    r_list = client.get(f"/api/events/{ev['id']}/clusters")
    assert r_list.status_code == 200
    clusters = r_list.json()["clusters"]
    assert len(clusters) == 1
    cid = clusters[0]["cluster_id"]
    assert clusters[0].get("thumb_data_url", "").startswith("data:image/jpeg;base64,")
    disk_thumbs = list((tmp_path / "cache" / ev["id"] / "cluster_thumbs").glob("*.jpg"))
    assert len(disk_thumbs) == 1

    # Repeated thumbnail fetches must hit the O(1) cluster cache (never recompute clustering!)
    for _ in range(3):
        r_th = client.get(f"/api/events/{ev['id']}/clusters/{cid}/thumb?mode=all")
        assert r_th.status_code == 200
        assert r_th.content[:2] == b"\xff\xd8"
    assert call_count["n"] == 1

    # Verify full=true preview serves exact original 1200x900 resolution (zero downscaling)
    r_full = client.get(f"/api/events/{ev['id']}/preview/c1.jpg?full=true")
    assert r_full.status_code == 200
    with Image.open(io.BytesIO(r_full.content)) as im_full:
        assert im_full.size == (1200, 900)

    # Verify grid preview (full=false) serves fast downscaled thumbnail <= 640px
    r_grid = client.get(f"/api/events/{ev['id']}/preview/c1.jpg")
    assert r_grid.status_code == 200
    with Image.open(io.BytesIO(r_grid.content)) as im_grid:
        assert max(im_grid.size) <= 640

    # Verify fast JPEG preview & face crop helpers produce valid JPEGs
    thumb_bytes = rs.render_jpeg_thumbnail(p1, max_side=640, quality=82)
    full_bytes = rs.render_full_jpeg(p1, quality=95)
    crop_bytes = rs.render_face_crop(p1, [0.1, 0.1, 0.4, 0.4], size=180)
    assert thumb_bytes[:2] == b"\xff\xd8"
    assert full_bytes[:2] == b"\xff\xd8"
    assert crop_bytes[:2] == b"\xff\xd8"


def test_cluster_picks_best_frontal_avatar_over_sharp_profile():
    from core.clustering import cluster_unknown_faces

    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    index_data = {
        "indexed_files": ["side_profile.jpg", "frontal_clear.jpg"],
        "face_file_indices": np.array([0, 1], dtype=np.int32),
        "face_embeddings": np.stack([v, v], axis=0),
        "face_bboxes_norm": np.array([[0.2, 0.2, 0.45, 0.45], [0.2, 0.2, 0.45, 0.45]], dtype=np.float32),
        "face_scores": np.array([0.62, 0.91], dtype=np.float32),
        "face_sharpness": np.array([1800.0, 260.0], dtype=np.float32),
        "face_frontality": np.array([0.18, 0.95], dtype=np.float32),
    }
    clusters = cluster_unknown_faces(index_data, matched_results=None, mode="all")
    assert len(clusters) == 1
    assert clusters[0]["sample_filename"] == "frontal_clear.jpg"
    assert clusters[0]["faces"][0]["filename"] == "frontal_clear.jpg"


def test_cluster_sse_stream_and_open_folder_resolve_only(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_mod
    import core.storage as st
    import routes.results as rr

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")
    rr._cluster_cache.clear()

    ev = st.create_event({
        "name": "StreamEvt",
        "source_type": "url",
        "source": "https://example.org/stream",
        "cluster_mode": "all",
    })
    photos_dir = st.get_event_photos_dir(ev["id"])
    (photos_dir / "s1.jpg").write_bytes(_make_jpeg_bytes((400, 300)))
    (photos_dir / "s2.jpg").write_bytes(_make_jpeg_bytes((400, 300)))

    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    np.savez(
        st.get_event_embeddings_path(ev["id"]),
        indexed_files=np.array(["s1.jpg", "s2.jpg"]),
        face_file_indices=np.array([0, 1], dtype=np.int32),
        face_embeddings=np.stack([v, v], axis=0),
        face_bboxes=np.array([[40, 40, 180, 180], [40, 40, 180, 180]], dtype=np.float32),
        face_bboxes_norm=np.array([[0.1, 0.13, 0.45, 0.6], [0.1, 0.13, 0.45, 0.6]], dtype=np.float32),
        face_scores=np.array([0.92, 0.90], dtype=np.float32),
        face_sharpness=np.array([220.0, 210.0], dtype=np.float32),
        face_frontality=np.array([0.95, 0.90], dtype=np.float32),
    )

    client = TestClient(app_mod.app)
    r_sse = client.get(f"/api/events/{ev['id']}/clusters/stream")
    assert r_sse.status_code == 200
    events = [
        json.loads(line[len("data: "):])
        for line in r_sse.text.splitlines()
        if line.startswith("data: ")
    ]
    stages = [e["stage"] for e in events]
    assert "clustering" in stages
    assert "avatars" in stages
    assert stages[-1] == "done"
    assert events[-1]["percent"] == 100
    assert len(events[-1]["clusters"]) == 1
    assert events[-1]["clusters"][0]["thumb_data_url"].startswith("data:image/jpeg;base64,")

    # Verify /api/open-folder with resolve_only=True returns resolved dir without spawning OS commands
    r_open = client.post("/api/open-folder", json={"path": str(photos_dir), "resolve_only": True})
    assert r_open.status_code == 200
    assert Path(r_open.json()["opened"]).resolve() == photos_dir.resolve()


def test_windows_intel_igpu_skips_slow_directml_by_default(monkeypatch):
    from core import hardware as hw

    monkeypatch.delenv("FOCAL_PREFER_DML_INTEL", raising=False)
    prio_igpu = hw.get_provider_priority("Windows", "x86_64", intel_igpu_only=True)
    assert prio_igpu.index("CPUExecutionProvider") < prio_igpu.index("DmlExecutionProvider")
    assert prio_igpu[0] == "OpenVINOExecutionProvider"

    # Discrete GPUs (NVIDIA / AMD / Intel Arc) still keep DirectML ahead of CPU
    prio_dgpu = hw.get_provider_priority("Windows", "x86_64", intel_igpu_only=False)
    assert prio_dgpu.index("DmlExecutionProvider") < prio_dgpu.index("CPUExecutionProvider")


def test_windows_dxgi_adapter_classification_and_device_id():
    from core import hardware as hw

    # 1. Hybrid NVIDIA Optimus laptop: idx 0 = Intel UHD (panel), idx 1 = RTX 4060 -> must pick device_id=1
    optimus = hw.classify_windows_adapters([
        {"index": 0, "name": "Intel(R) UHD Graphics", "vendor_id": 0x8086, "vram_mb": 128, "is_software": False},
        {"index": 1, "name": "NVIDIA GeForce RTX 4060 Laptop GPU", "vendor_id": 0x10DE, "vram_mb": 8192, "is_software": False},
        {"index": 2, "name": "Microsoft Basic Render Driver", "vendor_id": 0x1414, "vram_mb": 0, "is_software": True},
    ])
    assert optimus["gpu_class"] == "discrete_gpu"
    assert optimus["dml_device_id"] == 1
    assert optimus["intel_igpu_only"] is False
    assert optimus["has_discrete_gpu"] is True
    assert hw.get_provider_options("DmlExecutionProvider", hw_profile=optimus) == {"device_id": 1}
    # Default with no hw_profile stays {"device_id": 0}
    assert hw.get_provider_options("DmlExecutionProvider") == {"device_id": 0}

    # 2. Intel iGPU-only laptop (e.g. Core i7-1065G7 + Iris Plus + WARP software adapter)
    intel_only = hw.classify_windows_adapters([
        {"index": 0, "name": "Intel(R) Iris(R) Plus Graphics", "vendor_id": 0x8086, "vram_mb": 128, "is_software": False},
        {"index": 1, "name": "Microsoft Basic Render Driver", "vendor_id": 0x1414, "vram_mb": 0, "is_software": True},
    ])
    assert intel_only["gpu_class"] == "intel_igpu_only"
    assert intel_only["intel_igpu_only"] is True
    assert intel_only["has_discrete_gpu"] is False
    assert intel_only["adapters"] == ["Intel(R) Iris(R) Plus Graphics"]

    # 3. Intel Arc discrete GPU must NOT be treated as Intel iGPU-only
    arc = hw.classify_windows_adapters([
        {"index": 0, "name": "Intel(R) Arc(TM) A770 Graphics", "vendor_id": 0x8086, "vram_mb": 16384, "is_software": False},
    ])
    assert arc["gpu_class"] == "discrete_gpu"
    assert arc["intel_igpu_only"] is False

    # 4. AMD Ryzen integrated GPU (780M) -> amd_igpu (benchmarked once)
    amd_igpu = hw.classify_windows_adapters([
        {"index": 0, "name": "AMD Radeon(TM) 780M Graphics", "vendor_id": 0x1002, "vram_mb": 512, "is_software": False},
    ])
    assert amd_igpu["gpu_class"] == "amd_igpu"
    assert amd_igpu["intel_igpu_only"] is False
    assert amd_igpu["has_discrete_gpu"] is False


def test_cpu_session_options_anti_spinning_and_linux_hybrid_cores(tmp_path: Path):
    from core import hardware as hw

    opts = hw.build_session_options("CPUExecutionProvider", {"cpu_intra_threads": 4})
    assert opts.intra_op_num_threads == 4
    assert opts.inter_op_num_threads == 1
    assert opts.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert opts.get_session_config_entry("session.set_denormal_as_zero") == "1"

    # Simulate Linux sysfs for hybrid CPU: 1 P-core (cpu0+cpu1 -> "0-1") + 2 E-cores (cpu2 -> "2", cpu3 -> "3") = 3 physical cores
    sysfs = tmp_path / "sys_cpu"
    for cpu_i, siblings in ((0, "0-1"), (1, "0-1"), (2, "2"), (3, "3")):
        topo = sysfs / f"cpu{cpu_i}" / "topology"
        topo.mkdir(parents=True)
        (topo / "core_cpus_list").write_text(siblings, encoding="utf-8")
        (topo / "physical_package_id").write_text("0", encoding="utf-8")
    assert hw._detect_linux_physical_cores(sysfs) == 3


def test_persistent_dml_benchmark_cache_and_pet_engine_parity(tmp_path: Path, monkeypatch):
    from core import hardware as hw
    from core.pet_engine import PetEngine

    bench_file = tmp_path / "hw_bench.json"
    hw_prof = {
        "os_name": "Windows",
        "arch": "x86_64",
        "active_gpu_name": "AMD Radeon(TM) Vega 8 Graphics",
        "dml_device_id": 0,
        "physical_cores": 4,
        "cpu_intra_threads": 4,
        "gpu_class": "amd_igpu",
        "providers": ["DmlExecutionProvider", "CPUExecutionProvider"],
        "primary_provider": "DmlExecutionProvider",
        "primary_label": "DirectML GPU",
    }
    fp = hw.build_benchmark_fingerprint(hw_prof)
    assert hw.load_cached_dml_benchmark(fp, cache_path=bench_file) is None

    hw.save_cached_dml_benchmark(fp, "CPUExecutionProvider", dml_sec=2.1, cpu_sec=0.8, cache_path=bench_file)
    assert hw.load_cached_dml_benchmark(fp, cache_path=bench_file) == "CPUExecutionProvider"
    assert hw.load_cached_dml_benchmark(fp + "|changed", cache_path=bench_file) is None

    # Verify PetEngine exposes active_provider, honors cached CPU decision, and passes dml_device_id
    pe = PetEngine()
    pe._hardware = dict(hw_prof)
    pe._hardware["dml_device_id"] = 1
    assert isinstance(pe.active_provider, str)

    captured_calls: list[tuple[list[str], list[dict]]] = []

    class FakeSession:
        def __init__(self, _path, sess_options=None, providers=None, provider_options=None):
            captured_calls.append((list(providers or []), list(provider_options or [])))
            self._provs = list(providers or ["CPUExecutionProvider"])

        def get_inputs(self):
            return [type("Inp", (), {"name": "images"})()]

        def run(self, _out, feed):
            arr = next(iter(feed.values()))
            return [np.ones((arr.shape[0], 512), dtype=np.float32)]

        def get_providers(self):
            return self._provs

    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setattr("core.pet_engine.load_cached_dml_benchmark", lambda _fp: "CPUExecutionProvider")
    _sess, bound = pe._create_session(tmp_path / "fake.onnx", "pet_reid", (1, 3, 224, 224))
    assert bound == "CPUExecutionProvider"
    assert captured_calls[0][0] == ["CPUExecutionProvider"]

    # On discrete GPU with dml_device_id=1, PetEngine must pass device_id=1 to DirectML
    captured_calls.clear()
    pe._hardware["gpu_class"] = "discrete_gpu"
    _sess2, bound2 = pe._create_session(tmp_path / "fake.onnx", "pet_reid", (1, 3, 224, 224))
    assert bound2 == "DmlExecutionProvider"
    assert captured_calls[0][1][0] == {"device_id": 1}


def test_index_event_media_restores_cv2_threads(tmp_path: Path, monkeypatch):
    import cv2
    from core import pipeline as pl

    img_path = tmp_path / "p1.jpg"
    cv2.imwrite(str(img_path), np.full((64, 64, 3), 120, dtype=np.uint8))

    orig_threads = cv2.getNumThreads()
    cv2.setNumThreads(max(2, orig_threads))
    expected_before = cv2.getNumThreads()

    class FakeApp:
        pass

    monkeypatch.setattr(pl.engine, "ensure_loaded", lambda: FakeApp())
    monkeypatch.setattr(pl.engine, "_active_provider", "CPUExecutionProvider")
    monkeypatch.setattr(pl.engine, "_extract_faces_from_bgr", lambda _app, _bgr: [])

    try:
        pl.index_event_media(
            [img_path],
            tmp_path / "cache.npz",
            include_humans=True,
            include_pets=False,
        )
        assert cv2.getNumThreads() == expected_before
    finally:
        cv2.setNumThreads(orig_threads)


def test_setup_runtime_production_and_sidecar_isolation_audit(tmp_path: Path):
    import pytest

    from scripts.build_sidecar import audit_sidecar_bundle
    from scripts.setup_runtime import _parse_base_requirements, plan_runtime_candidates

    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    dev_pkgs, _ = _parse_base_requirements(req_path, production=False)
    prod_pkgs, _ = _parse_base_requirements(req_path, production=True)
    assert any(p.lower().startswith("pytest") for p in dev_pkgs)
    assert not any(p.lower().startswith("pytest") for p in prod_pkgs)
    assert not any(p.lower().startswith("httpx") for p in prod_pkgs)

    win_arm = plan_runtime_candidates({"os_name": "Windows", "arch": "arm64", "has_nvidia": False, "has_intel": False})
    assert [c["provider"] for c in win_arm] == ["DmlExecutionProvider", "CPUExecutionProvider"]

    # Clean macOS bundle passes
    mac_dir = tmp_path / "mac_bundle"
    (mac_dir / "_internal").mkdir(parents=True)
    (mac_dir / "focal-server").write_bytes(b"bin")
    (mac_dir / "_internal" / "libonnxruntime.dylib").write_bytes(b"dylib")
    res_mac = audit_sidecar_bundle(mac_dir, platform_name="darwin")
    assert res_mac["has_directml"] is False

    # Leaking DirectML.dll into macOS bundle must fail
    (mac_dir / "_internal" / "DirectML.dll").write_bytes(b"dll")
    with pytest.raises(RuntimeError, match="Windows binary leaked"):
        audit_sidecar_bundle(mac_dir, platform_name="darwin")

    # Clean Windows bundle with DirectML passes; missing DirectML fails when expected
    win_dir = tmp_path / "win_bundle"
    (win_dir / "_internal").mkdir(parents=True)
    (win_dir / "focal-server.exe").write_bytes(b"exe")
    with pytest.raises(RuntimeError, match="Expected DirectML.dll"):
        audit_sidecar_bundle(win_dir, platform_name="win32", expect_directml=True)
    (win_dir / "_internal" / "DirectML.dll").write_bytes(b"dll")
    res_win = audit_sidecar_bundle(win_dir, platform_name="win32", expect_directml=True)
    assert res_win["has_directml"] is True

    # Leaking pytest into any bundle must fail
    (win_dir / "_internal" / "pytest").mkdir()
    (win_dir / "_internal" / "pytest" / "__init__.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Dev/test artifact leaked"):
        audit_sidecar_bundle(win_dir, platform_name="win32", expect_directml=True)
