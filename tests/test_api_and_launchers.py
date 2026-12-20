from __future__ import annotations

import os
import plistlib
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from core.face_engine import engine, save_person_ref_embeddings
from tests.helpers import make_synthetic_jpeg as _make_synthetic_jpeg
from tests.helpers import unit_vec as _unit_vec


def test_fastapi_endpoints_and_heartbeat():
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Focal" in r_home.text
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/assets/logo.png").status_code == 200
    assert client.get("/assets/grain.png").status_code == 200
    assert client.get("/static/css/tokens.css").status_code == 200
    assert client.get("/static/js/components.js").status_code == 200
    assert client.get("/static/js/nebula.js").status_code == 200

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert "platform" in r_status.json()

    # Heartbeat & tab-closed endpoints for auto-shutdown
    assert client.post("/api/heartbeat?client_id=test_tab_1").status_code == 200
    assert client.post("/api/tab-closed?client_id=test_tab_1").status_code == 200

    r_events = client.get("/api/events")
    assert r_events.status_code == 200
    assert isinstance(r_events.json(), list)

    r_create = client.post("/api/events", json={"name": "Wedding Test", "source": "https://example.org"})
    assert r_create.status_code == 200
    ev_id = r_create.json()["id"]

    r_upd = client.put(f"/api/events/{ev_id}", json={"name": "Wedding Updated"})
    assert r_upd.status_code == 200
    assert r_upd.json()["name"] == "Wedding Updated"

    assert client.delete(f"/api/events/{ev_id}").status_code == 200

    r_p = client.post("/api/people", json={"name": "Test Person"})
    assert r_p.status_code == 200
    pid = r_p.json()["id"]
    assert client.delete(f"/api/people/{pid}").status_code == 200


def test_zero_events_state_allowed_on_fresh_install(tmp_path: Path, monkeypatch):
    import core.storage as st

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")

    client = TestClient(app)
    assert client.get("/api/events").json() == []
    created = client.post("/api/events", json={"name": "Solo Event", "source": ""}).json()
    assert len(client.get("/api/events").json()) == 1
    assert client.delete(f"/api/events/{created['id']}").status_code == 200
    assert client.get("/api/events").json() == []


def test_cross_platform_launchers_and_icons():
    project_root = Path(__file__).resolve().parent.parent
    # macOS bundle
    app_bundle = project_root / "Focal.app"
    plist_path = app_bundle / "Contents" / "Info.plist"
    exec_path = app_bundle / "Contents" / "MacOS" / "Focal"
    icon_path = app_bundle / "Contents" / "Resources" / "AppIcon.icns"

    assert plist_path.exists()
    assert exec_path.exists()
    assert os.access(exec_path, os.X_OK)
    assert icon_path.exists() and icon_path.stat().st_size > 1000
    with plist_path.open("rb") as f:
        info = plistlib.load(f)
    assert info["CFBundleExecutable"] == "Focal"

    # Windows launchers & icons
    assert (project_root / "Launch Focal.vbs").exists()
    assert (project_root / "Launch Focal.bat").exists()
    assert (project_root / "scripts" / "create_windows_shortcut.ps1").exists()
    assert (project_root / "assets" / "logo.png").exists()
    assert (project_root / "assets" / "icon.ico").exists()

    # Linux conditional .desktop launcher in install.sh + gitignore & docs
    install_sh = (project_root / "install.sh").read_text(encoding="utf-8")
    assert '"$(uname -s)" = "Linux"' in install_sh
    assert 'Launch Focal.desktop' in install_sh
    assert 'Exec="$DIR/start.sh"' in install_sh
    assert 'Path=$DIR' in install_sh
    assert 'Icon=$DIR/assets/logo.png' in install_sh
    assert 'Terminal=false' in install_sh
    assert 'Categories=Graphics;Photography;' in install_sh
    assert 'chmod +x "$DESKTOP_FILE"' in install_sh
    assert 'focal.desktop' in install_sh and 'applications' in install_sh
    assert '"$(uname -s)" = "Darwin"' in install_sh
    assert not (project_root / "Launch Focal.desktop").exists()

    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    assert "Launch Focal.desktop" in gitignore
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    assert "Launch Focal.desktop" in readme


def test_face_picker_api_endpoints():
    from core.storage import get_person_dir, get_person_ref_cache_path, save_person_photos

    client = TestClient(app)
    r_p = client.post("/api/people", json={"name": "Group Test"})
    assert r_p.status_code == 200
    pid = r_p.json()["id"]

    try:
        pdir = get_person_dir(pid)
        fname = "synthetic_group.jpg"
        _make_synthetic_jpeg(pdir / fname, size=(400, 300))

        # Seed a 2-face photo record & cached embeddings
        save_person_photos(
            pid,
            [
                {
                    "filename": fname,
                    "face_count": 2,
                    "faces": [
                        {"idx": 0, "bbox_norm": [0.1, 0.2, 0.35, 0.6], "det_score": 0.96},
                        {"idx": 1, "bbox_norm": [0.55, 0.2, 0.85, 0.65], "det_score": 0.94},
                    ],
                    "selected_face_idx": None,
                    "suggested_face_idx": None,
                    "selection_mode": "ambiguous",
                    "selection_confidence": None,
                    "det_score": 0.96,
                    "valid": False,
                    "needs_confirmation": True,
                }
            ],
        )
        save_person_ref_embeddings(
            get_person_ref_cache_path(pid),
            {fname: np.stack([_unit_vec(0), _unit_vec(1)])},
        )

        # GET /faces returns both faces
        r_faces = client.get(f"/api/people/{pid}/photos/{fname}/faces")
        assert r_faces.status_code == 200
        assert len(r_faces.json()["photo"]["faces"]) == 2

        # GET /face-crop returns valid 160x160 JPEG crop
        r_crop = client.get(f"/api/people/{pid}/photos/{fname}/face-crop?face_idx=1")
        assert r_crop.status_code == 200
        assert r_crop.headers["content-type"] == "image/jpeg"
        assert r_crop.content[:2] == b"\xff\xd8"
        import io
        with Image.open(io.BytesIO(r_crop.content)) as cropped:
            assert cropped.size == (160, 160)

        # PUT /face selects face 1 manually
        r_sel = client.put(f"/api/people/{pid}/photos/{fname}/face", json={"face_idx": 1})
        assert r_sel.status_code == 200
        ph = r_sel.json()["person"]["photos"][0]
        assert ph["selection_mode"] == "manual"
        assert ph["selected_face_idx"] == 1
        assert ph["valid"] is True
        assert ph["needs_confirmation"] is False

        # PUT /face with null marks ignored
        r_ign = client.put(f"/api/people/{pid}/photos/{fname}/face", json={"face_idx": None})
        assert r_ign.status_code == 200
        ph_ign = r_ign.json()["person"]["photos"][0]
        assert ph_ign["selection_mode"] == "ignored"
        assert ph_ign["valid"] is False
    finally:
        client.delete(f"/api/people/{pid}")


def test_auto_clear_cache_on_shutdown_and_output_preview_fallback(tmp_path: Path, monkeypatch):
    import core.storage as storage_mod
    from app import _cleanup_cache_if_enabled
    from core.storage import (
        get_event_photos_dir,
        get_person_dir,
        load_event_results,
        save_event_results,
    )

    state_file = tmp_path / "state.json"
    cache_dir = tmp_path / "cache"
    people_dir = tmp_path / "people"
    results_dir = tmp_path / "results"
    for d in (cache_dir, people_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(storage_mod, "STATE_FILE", state_file)
    monkeypatch.setattr(storage_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(storage_mod, "PEOPLE_DIR", people_dir)
    monkeypatch.setattr(storage_mod, "RESULTS_DIR", results_dir)
    CACHE_DIR = cache_dir

    client = TestClient(app)

    # 1. Default setting is enabled and persisted
    r_get = client.get("/api/settings")
    assert r_get.status_code == 200
    assert r_get.json()["auto_clear_cache_on_exit"] is True

    # 2. Seed event + person + temporary cache + exported output photo
    r_ev = client.post("/api/events", json={"name": "Cache Cleanup Event", "source": "https://example.org"})
    assert r_ev.status_code == 200
    ev_id = r_ev.json()["id"]

    r_p = client.post("/api/people", json={"name": "Alice"})
    assert r_p.status_code == 200
    pid = r_p.json()["id"]

    try:
        # Reference photo in data/people/ (must NEVER be deleted)
        ref_photo = get_person_dir(pid) / "ref.jpg"
        _make_synthetic_jpeg(ref_photo, size=(200, 200))

        # Cached photo in data/cache/<event_id>/photos/ (must be deleted on shutdown)
        cached_photo = get_event_photos_dir(ev_id) / "match.jpg"
        _make_synthetic_jpeg(cached_photo, size=(200, 200))

        # Exported output photo outside data/ (must NEVER be deleted)
        out_person_dir = tmp_path / "exported" / "Alice"
        out_person_dir.mkdir(parents=True, exist_ok=True)
        exported_photo = out_person_dir / "match.jpg"
        _make_synthetic_jpeg(exported_photo, size=(320, 240))

        save_event_results(
            ev_id,
            {
                "event_id": ev_id,
                "event_name": "Cache Cleanup Event",
                "event_folder": str(tmp_path / "exported"),
                "total_photos": 1,
                "total_faces": 1,
                "threshold": 0.42,
                "people": {
                    pid: {
                        "person_id": pid,
                        "person_name": "Alice",
                        "folder_path": str(out_person_dir),
                        "matches": [{"filename": "match.jpg", "score": 0.88}],
                        "exported_filenames": ["match.jpg"],
                    }
                },
            },
        )

        # 3. Trigger shutdown cleanup -> clears data/cache/ while preserving people/, results, and output folder
        assert _cleanup_cache_if_enabled() is True
        assert not (CACHE_DIR / ev_id).exists()
        assert ref_photo.exists()
        assert exported_photo.exists()
        assert load_event_results(ev_id) is not None

        # 4. Preview endpoint falls back to exported output folder cleanly (no empty cache dir recreated!)
        r_prev = client.get(f"/api/events/{ev_id}/preview/match.jpg")
        assert r_prev.status_code == 200
        assert r_prev.headers["content-type"] == "image/jpeg"
        assert r_prev.content[:2] == b"\xff\xd8"
        assert not (CACHE_DIR / ev_id).exists()

        # 5. When disabled via PUT /api/settings, cleanup does NOT delete cache
        r_off = client.put("/api/settings", json={"auto_clear_cache_on_exit": False})
        assert r_off.status_code == 200
        assert r_off.json()["auto_clear_cache_on_exit"] is False

        cached_again = get_event_photos_dir(ev_id) / "keep_me.jpg"
        _make_synthetic_jpeg(cached_again, size=(120, 120))
        assert _cleanup_cache_if_enabled() is False
        assert cached_again.exists()
    finally:
        client.put("/api/settings", json={"auto_clear_cache_on_exit": True})
        client.delete(f"/api/events/{ev_id}")
        client.delete(f"/api/people/{pid}")


def test_share_group_photos_with_other_people(tmp_path: Path, monkeypatch):
    import app as app_mod
    import core.storage as storage_mod

    state_file = tmp_path / "state.json"
    people_dir = tmp_path / "people"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    for pid in ("prs_alice", "prs_bob", "prs_carol"):
        (people_dir / pid).mkdir(parents=True)

    group_img = people_dir / "prs_alice" / "group.jpg"
    _make_synthetic_jpeg(group_img, size=(400, 300))

    v_alice = _unit_vec(0)
    v_bob = _unit_vec(10)
    # Moderate similarity (~0.39) to trigger doubtful auto_common suggestion for Carol
    v_carol_anchor = _unit_vec(20)
    v_carol_group = _unit_vec(20, 21, 2.35)

    state = {
        "events": [],
        "people": [
            {
                "id": "prs_alice",
                "name": "Alice",
                "photos": [
                    {
                        "filename": "group.jpg",
                        "face_count": 3,
                        "valid": True,
                        "selection_mode": "manual",
                        "selected_face_idx": 0,
                        "faces": [
                            {"idx": 0, "bbox_norm": [0.1, 0.2, 0.3, 0.5]},
                            {"idx": 1, "bbox_norm": [0.4, 0.2, 0.6, 0.5]},
                            {"idx": 2, "bbox_norm": [0.7, 0.2, 0.9, 0.5]},
                        ],
                    }
                ],
            },
            {
                "id": "prs_bob",
                "name": "Bob",
                "photos": [
                    {
                        "filename": "bob_solo.jpg",
                        "face_count": 1,
                        "valid": True,
                        "selection_mode": "auto_solo",
                        "selected_face_idx": 0,
                        "faces": [{"idx": 0, "bbox_norm": [0.2, 0.2, 0.5, 0.6]}],
                    }
                ],
            },
            {
                "id": "prs_carol",
                "name": "Carol",
                "photos": [
                    {
                        "filename": "carol_solo.jpg",
                        "face_count": 1,
                        "valid": True,
                        "selection_mode": "auto_solo",
                        "selected_face_idx": 0,
                        "faces": [{"idx": 0, "bbox_norm": [0.2, 0.2, 0.5, 0.6]}],
                    }
                ],
            },
        ],
    }

    from core.face_engine import save_person_ref_embeddings

    monkeypatch.setattr(storage_mod, "PEOPLE_DIR", people_dir)
    monkeypatch.setattr(storage_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(storage_mod, "STATE_FILE", state_file)
    storage_mod.save_state(state)
    save_person_ref_embeddings(
        storage_mod.get_person_ref_cache_path("prs_alice"),
        {"group.jpg": np.stack([v_alice, v_bob, v_carol_group], axis=0)},
    )
    save_person_ref_embeddings(
        storage_mod.get_person_ref_cache_path("prs_bob"),
        {"bob_solo.jpg": np.stack([v_bob], axis=0)},
    )
    save_person_ref_embeddings(
        storage_mod.get_person_ref_cache_path("prs_carol"),
        {"carol_solo.jpg": np.stack([v_carol_anchor], axis=0)},
    )

    shared_to = app_mod._share_group_photos_with_other_people("prs_alice", ["group.jpg"])
    assert set(shared_to) == {"Bob", "Carol"}

    bob_p = storage_mod.get_person("prs_bob")
    bob_shared = next(ph for ph in bob_p["photos"] if ph["filename"].startswith("shared_"))
    assert bob_shared["selection_mode"] == "auto_anchor"
    assert bob_shared["valid"] is True
    assert bob_shared["selected_face_idx"] == 1

    carol_p = storage_mod.get_person("prs_carol")
    carol_shared = next(ph for ph in carol_p["photos"] if ph["filename"].startswith("shared_"))
    assert carol_shared["selection_mode"] == "auto_common"
    assert carol_shared["valid"] is False
    assert carol_shared["needs_confirmation"] is True
    assert carol_shared["suggested_face_idx"] == 2

    # Second run must skip duplicate SHA-1 files
    shared_again = app_mod._share_group_photos_with_other_people("prs_alice", ["group.jpg"])
    assert shared_again == []


def test_default_downloads_output_dir_cross_platform():
    from core.config import DEFAULT_OUTPUT_DIR, get_default_downloads_dir

    dl = get_default_downloads_dir()
    assert DEFAULT_OUTPUT_DIR == str(dl / "Focal")
    assert Path(DEFAULT_OUTPUT_DIR).name == "Focal"


def test_antibot_detection_and_add_results_to_db(tmp_path: Path, monkeypatch):
    import core.storage as storage_mod
    import core.face_engine as fe_mod
    from core.scraper import analyze_html_gallery, detect_antibot_challenge

    # 1. Anti-bot / CAPTCHA detection
    ab, prov = detect_antibot_challenge("<html><body><div class='cf-turnstile'></div>Checking your browser</body></html>", 403, {"cf-mitigated": "challenge"})
    assert ab is True and prov == "Cloudflare"

    info = analyze_html_gallery("<html><body><script src='https://www.google.com/recaptcha/api.js'></script><div class='g-recaptcha'></div></body></html>", "https://example.org/gal")
    assert info["antibot_detected"] is True
    assert info["access_reason"] == "antibot"

    # 2. Add matched results to person's reference database (+ dedup by SHA-1)
    monkeypatch.setattr(storage_mod, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(storage_mod, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(storage_mod, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(storage_mod, "RESULTS_DIR", tmp_path / "results")

    person_dir = tmp_path / "people" / "prs_alice"
    out_dir = tmp_path / "out" / "Gala" / "Alice"
    person_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    photo_path = out_dir / "party_01.jpg"
    _make_synthetic_jpeg(photo_path, size=(400, 300))

    event = {"id": "evt_db_test", "name": "Gala", "source_type": "url", "source": "https://example.org/g"}
    storage_mod.save_state(
        {
            "events": [event],
            "people": [{"id": "prs_alice", "name": "Alice", "photos": []}],
            "settings": {"auto_clear_cache_on_exit": True},
        }
    )
    storage_mod.save_event_results(
        "evt_db_test",
        {
            "event_id": "evt_db_test",
            "people": {
                "prs_alice": {
                    "person_id": "prs_alice",
                    "person_name": "Alice",
                    "folder_path": str(out_dir),
                    "matches": [{"filename": "party_01.jpg", "score": 0.86, "bbox_norm": [0.1, 0.1, 0.4, 0.5]}],
                }
            },
        },
    )

    v_alice = _unit_vec(0)
    monkeypatch.setattr(
        fe_mod.engine,
        "analyze_reference_faces",
        lambda p: {
            "face_count": 2,
            "faces": [
                {"idx": 0, "bbox_norm": [0.1, 0.1, 0.4, 0.5], "det_score": 0.99},
                {"idx": 1, "bbox_norm": [0.6, 0.1, 0.9, 0.5], "det_score": 0.97},
            ],
            "embeddings": np.stack([v_alice, _unit_vec(1)], axis=0),
            "det_score": 0.99,
        },
    )

    client = TestClient(app)
    r1 = client.post("/api/events/evt_db_test/results/add-to-db", json={"person_id": "prs_alice"})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["added"] == 1 and body1["skipped"] == 0
    alice_photos = body1["people"][0]["photos"]
    assert len(alice_photos) == 1
    assert alice_photos[0]["selected_face_idx"] == 0 and alice_photos[0]["valid"] is True

    # Calling a second time must skip duplicate SHA-1 photo
    r2 = client.post("/api/events/evt_db_test/results/add-to-db", json={"person_id": "prs_alice"})
    assert r2.status_code == 200
    assert r2.json()["added"] == 0 and r2.json()["skipped"] == 1

    # Re-exporting with modified EXIF metadata (different SHA-1 bytes, same pixels)
    # must STILL be detected as a duplicate and skipped
    import hashlib
    from core.geo_exif import write_jpeg_exif_tags

    before_sha = hashlib.sha1(photo_path.read_bytes()).hexdigest()
    assert write_jpeg_exif_tags(photo_path, ["Alice", "Gala"]) is True
    assert hashlib.sha1(photo_path.read_bytes()).hexdigest() != before_sha
    r3 = client.post("/api/events/evt_db_test/results/add-to-db", json={"person_id": "prs_alice"})
    assert r3.status_code == 200
    assert r3.json()["added"] == 0 and r3.json()["skipped"] == 1


def test_add_to_db_uses_cached_embeddings_without_inference(tmp_path: Path, monkeypatch):
    import core.storage as st

    state_file = tmp_path / "state.json"
    people_dir = tmp_path / "people"
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "out"
    for d in (people_dir, cache_dir, results_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", state_file)
    monkeypatch.setattr(st, "PEOPLE_DIR", people_dir)
    monkeypatch.setattr(st, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(st, "RESULTS_DIR", results_dir)

    p_out = out_dir / "Alice"
    p_out.mkdir(parents=True, exist_ok=True)
    _make_synthetic_jpeg(p_out / "shot_01.jpg", size=(200, 200))

    # Save cached event index with precomputed face bbox_norm & embedding
    ev_cache_npz = st.get_event_embeddings_path("evt_fast_db")
    engine.save_index(
        ev_cache_npz,
        {
            "indexed_files": ["shot_01.jpg"],
            "indexed_modes": ["human"],
            "face_file_indices": np.array([0], dtype=np.int32),
            "face_embeddings": np.stack([_unit_vec(0)], axis=0),
            "face_bboxes": np.array([[20.0, 20.0, 100.0, 100.0]], dtype=np.float32),
            "face_bboxes_norm": np.array([[0.1, 0.1, 0.5, 0.5]], dtype=np.float32),
            "face_scores": np.array([0.97], dtype=np.float32),
        },
    )

    st.save_state(
        {
            "events": [{"id": "evt_fast_db", "name": "Fast DB Gala", "source_type": "url", "source": "https://ex.org"}],
            "people": [{"id": "prs_alice", "name": "Alice", "kind": "person", "photos": []}],
            "settings": {},
        }
    )
    st.save_event_results(
        "evt_fast_db",
        {
            "event_id": "evt_fast_db",
            "people": {
                "prs_alice": {
                    "person_id": "prs_alice",
                    "person_name": "Alice",
                    "folder_path": str(p_out),
                    "matches": [{"filename": "shot_01.jpg", "score": 0.91, "bbox_norm": [0.1, 0.1, 0.5, 0.5]}],
                }
            },
        },
    )

    # Ensure analyze_reference_faces is NEVER called when cache index exists!
    monkeypatch.setattr(
        engine,
        "analyze_reference_faces",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Inference should be skipped when cache index exists")),
    )

    client = TestClient(app)
    r = client.post("/api/events/evt_fast_db/results/add-to-db", json={"person_id": "prs_alice"})
    assert r.status_code == 200
    body = r.json()
    assert body["added"] == 1
    assert body["skipped"] == 0
    photos = body["people"][0]["photos"]
    assert len(photos) == 1
    assert photos[0]["valid"] is True
    assert photos[0]["selection_mode"] == "auto_solo"


def test_add_to_db_adds_all_retained_matches_regardless_of_score(tmp_path: Path, monkeypatch):
    import core.storage as st

    state_file = tmp_path / "state.json"
    people_dir = tmp_path / "people"
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "out"
    for d in (people_dir, cache_dir, results_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", state_file)
    monkeypatch.setattr(st, "PEOPLE_DIR", people_dir)
    monkeypatch.setattr(st, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(st, "RESULTS_DIR", results_dir)

    p_out = out_dir / "Alice"
    p_out.mkdir(parents=True, exist_ok=True)
    _make_synthetic_jpeg(p_out / "high_82.jpg", size=(200, 200))
    _make_synthetic_jpeg(p_out / "low_45.jpg", size=(220, 220))

    engine.save_index(
        st.get_event_embeddings_path("evt_scores_db"),
        {
            "indexed_files": ["high_82.jpg", "low_45.jpg"],
            "indexed_modes": ["human"],
            "face_file_indices": np.array([0, 1], dtype=np.int32),
            "face_embeddings": np.stack([_unit_vec(0), _unit_vec(1)], axis=0),
            "face_bboxes": np.array([[20.0, 20.0, 100.0, 100.0], [30.0, 30.0, 110.0, 110.0]], dtype=np.float32),
            "face_bboxes_norm": np.array([[0.1, 0.1, 0.5, 0.5], [0.15, 0.15, 0.55, 0.55]], dtype=np.float32),
            "face_scores": np.array([0.97, 0.92], dtype=np.float32),
        },
    )

    st.save_state(
        {
            "events": [{"id": "evt_scores_db", "name": "Scores DB", "source_type": "url", "source": "https://ex.org", "threshold": 0.65}],
            "people": [{"id": "prs_alice", "name": "Alice", "kind": "person", "photos": []}],
            "settings": {},
        }
    )
    st.save_event_results(
        "evt_scores_db",
        {
            "event_id": "evt_scores_db",
            "threshold": 0.65,
            "people": {
                "prs_alice": {
                    "person_id": "prs_alice",
                    "person_name": "Alice",
                    "folder_path": str(p_out),
                    "matches": [
                        {"filename": "high_82.jpg", "score": 0.82, "bbox_norm": [0.1, 0.1, 0.5, 0.5]},
                        {"filename": "low_45.jpg", "score": 0.45, "bbox_norm": [0.15, 0.15, 0.55, 0.55]},
                    ],
                }
            },
        },
    )

    client = TestClient(app)
    r = client.post("/api/events/evt_scores_db/results/add-to-db", json={"person_id": "prs_alice"})
    assert r.status_code == 200
    body = r.json()
    assert body["added"] == 2
    assert len(body["people"][0]["photos"]) == 2


def test_github_release_update_checker_and_endpoint(tmp_path: Path, monkeypatch):
    import requests as req_mod

    import core.updater as updater
    from core.config import APP_VERSION

    assert updater.parse_version("v1.2.0") == (1, 2, 0)
    assert updater.parse_version("1.10.2-beta.1") == (1, 10, 2)
    assert updater.is_newer_version("v1.10.0", "1.2.0") is True
    assert updater.is_newer_version("v1.2", "1.2.0") is False
    assert updater.is_newer_version("v1.1.9", "1.2.0") is False

    fake_root = tmp_path / "Focal App"
    fake_root.mkdir()
    cmd_mac_zip = updater.build_update_command(is_git_repo=False, platform="darwin", project_root=fake_root)
    assert "git pull" not in cmd_mac_zip and "./install.sh" in cmd_mac_zip
    cmd_mac_git = updater.build_update_command(is_git_repo=True, platform="darwin", project_root=fake_root)
    assert "git pull --ff-only" in cmd_mac_git and "./install.sh" in cmd_mac_git
    assert f"'{fake_root}'" in cmd_mac_git
    cmd_win_git = updater.build_update_command(is_git_repo=True, platform="win32", project_root=fake_root)
    assert "cd /d" in cmd_win_git and "git pull --ff-only" in cmd_win_git and "install.bat" in cmd_win_git

    # Offline test mode bypasses HTTP
    updater.reset_update_cache()
    monkeypatch.setenv("FOCAL_OFFLINE_TESTS", "1")
    client = TestClient(app)
    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert r_status.json()["app_version"] == APP_VERSION
    r_off_mode = client.get("/api/update-check")
    assert r_off_mode.status_code == 200
    assert r_off_mode.json()["checked"] is False
    assert r_off_mode.json()["available"] is False
    assert r_off_mode.json()["reason"] == "offline_mode"

    # Mock GitHub Releases API
    monkeypatch.delenv("FOCAL_OFFLINE_TESTS", raising=False)
    calls = {"n": 0}
    mode = {"state": "newer"}

    class _FakeResp:
        def __init__(self, code: int, payload: dict):
            self.status_code = code
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_get(url, headers=None, timeout=None):
        calls["n"] += 1
        assert "/releases/latest" in url
        if mode["state"] == "newer":
            return _FakeResp(
                200,
                {
                    "tag_name": "v9.9.0",
                    "name": "Focal 9.9.0",
                    "html_url": "https://github.com/Damien-Esilv/Focal/releases/tag/v9.9.0",
                    "published_at": "2026-12-20T09:00:00Z",
                    "body": "- Faster face scan\n- Bug fixes",
                },
            )
        if mode["state"] == "same":
            return _FakeResp(200, {"tag_name": f"v{APP_VERSION}", "name": f"Focal {APP_VERSION}"})
        if mode["state"] == "404":
            return _FakeResp(404, {"message": "Not Found"})
        raise req_mod.ConnectionError("network down")

    monkeypatch.setattr(updater.requests, "get", _fake_get)
    updater.reset_update_cache()

    r1 = client.get("/api/update-check").json()
    assert r1["checked"] is True
    assert r1["available"] is True
    assert r1["latest_version"] == "9.9.0"
    assert r1["reason"] == "update_available"
    assert "Faster face scan" in r1["notes"]
    assert r1["release_url"].endswith("/v9.9.0")
    assert r1["update_command"]
    assert calls["n"] == 1

    # Second call uses cache
    r2 = client.get("/api/update-check").json()
    assert r2["available"] is True
    assert calls["n"] == 1

    # force=true bypasses cache
    mode["state"] = "same"
    r3 = client.get("/api/update-check?force=true").json()
    assert r3["checked"] is True
    assert r3["available"] is False
    assert r3["reason"] == "up_to_date"
    assert calls["n"] == 2

    # 404 (no releases published yet)
    mode["state"] = "404"
    r4 = client.get("/api/update-check?force=true").json()
    assert r4["checked"] is True
    assert r4["available"] is False
    assert r4["reason"] == "no_releases"

    # Network failure is graceful
    mode["state"] = "error"
    r5 = client.get("/api/update-check?force=true").json()
    assert r5["checked"] is False
    assert r5["available"] is False
    assert r5["reason"] == "offline"


def test_windows_resilience_headless_logging_and_launchers(tmp_path: Path, monkeypatch):
    import sys

    import core.logging_utils as log_utils

    # Simulate Windows pythonw.exe where sys.stdout and sys.stderr are None
    log_file = tmp_path / "server.log"
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(log_utils, "_LOG_STREAM", None)
    try:
        out = log_utils.ensure_stdio_streams(log_file)
        assert out == log_file
        assert sys.stdout is not None and sys.stderr is not None
        assert sys.stderr.isatty() is False
        sys.stderr.write("pythonw headless test ok\n")
        sys.stderr.flush()
    finally:
        if log_utils._LOG_STREAM is not None:
            log_utils._LOG_STREAM.close()
            log_utils._LOG_STREAM = None

    assert "pythonw headless test ok" in log_file.read_text(encoding="utf-8")

    # Verify Windows launchers & scripts exist and avoid known batch bugs
    project_root = Path(__file__).resolve().parent.parent
    assert (project_root / "scripts" / "run_server.py").exists()
    assert (project_root / "scripts" / "ensure_python.ps1").exists()

    launch_bat = (project_root / "Launch Focal.bat").read_text(encoding="utf-8")
    assert "scripts\\run_server.py" in launch_bat
    assert "--headless" in launch_bat
    assert "if %errorlevel%==0" not in launch_bat
    assert "data\\server.log" in launch_bat

    install_bat = (project_root / "install.bat").read_text(encoding="utf-8")
    assert "ensure_python.ps1" in install_bat
    assert "OneDrive" in install_bat

    # Verify People grid overlap fix & Results left-aligned toolbar
    layout_css = (project_root / "static" / "css" / "layout.css").read_text(encoding="utf-8")
    assert "grid-auto-rows: max-content;" in layout_css
    assert "align-content: start;" in layout_css
    results_css = (project_root / "static" / "css" / "components" / "results.css").read_text(encoding="utf-8")
    assert "justify-content: flex-start;" in results_css


def test_model_download_resumes_on_transient_network_drop(tmp_path: Path, monkeypatch):
    import requests as req_mod

    import core.model_hub as hub

    target_file = tmp_path / "pet_detector" / "mdv6-yolov9c-int8.onnx"
    monkeypatch.setattr(
        hub,
        "get_model_specs",
        lambda: {
            hub.PET_DETECTOR_ID: {
                "id": hub.PET_DETECTOR_ID,
                "category": "pet_detection",
                "variant": None,
                "is_default": True,
                "url": "https://example.invalid/model.onnx",
                "archive_type": "raw",
                "model_dir": target_file.parent,
                "required_files": [target_file],
                "estimated_mb": 1.0,
                "requires": [],
                "metrics": None,
            }
        },
    )

    payload_part1 = b"A" * 2048
    payload_part2 = b"B" * 2048
    seen_ranges: list[str | None] = []
    calls = {"n": 0}

    class _StreamResp:
        def __init__(self, status: int, chunks: list[bytes], fail_after_first: bool = False):
            self.status_code = status
            self._chunks = chunks
            self._fail = fail_after_first
            self.headers = {"Content-Length": str(sum(len(c) for c in chunks))}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise req_mod.HTTPError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size=131072):
            for idx, ch in enumerate(self._chunks):
                yield ch
                if self._fail and idx == 0:
                    raise req_mod.ConnectionError("transient drop")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_get(url, headers=None, stream=True, timeout=None, allow_redirects=True):
        calls["n"] += 1
        seen_ranges.append((headers or {}).get("Range"))
        if calls["n"] == 1:
            return _StreamResp(200, [payload_part1, payload_part2], fail_after_first=True)
        return _StreamResp(206, [payload_part2], fail_after_first=False)

    monkeypatch.setattr(hub.requests, "get", _fake_get)
    monkeypatch.setattr(hub.time, "sleep", lambda _s: None)

    mgr = hub.ModelDownloadManager()
    task = hub.ModelDownloadTask("dl_resume_test", [hub.PET_DETECTOR_ID], [])
    mgr._download_single_model(task, hub.PET_DETECTOR_ID)

    assert calls["n"] == 2
    assert seen_ranges == [None, f"bytes={len(payload_part1)}-"]
    assert target_file.exists()
    assert target_file.read_bytes() == payload_part1 + payload_part2


def test_release_version_synchronized_across_all_manifests():
    import json
    import re

    from core.config import APP_VERSION

    root = Path(__file__).resolve().parent.parent
    pkg_ver = json.loads((root / "package.json").read_text(encoding="utf-8"))["version"]
    tauri_conf_ver = json.loads((root / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))["version"]
    cargo_toml = (root / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml, re.M)
    assert m is not None
    cargo_ver = m.group(1)

    assert pkg_ver == APP_VERSION
    assert tauri_conf_ver == APP_VERSION
    assert cargo_ver == APP_VERSION


def test_probe_source_validates_without_creating_event(tmp_path):
    from fastapi.testclient import TestClient

    from app import app

    client = TestClient(app)
    before = client.get("/api/events").json()

    # Empty source rejected without touching DB
    r_empty = client.post("/api/probe-source", json={"source_type": "folder", "source": ""})
    assert r_empty.status_code == 200
    assert r_empty.json()["ok"] is False
    assert r_empty.json()["error_code"] == "empty_source"

    # Nonexistent folder rejected
    r_missing = client.post(
        "/api/probe-source",
        json={"source_type": "folder", "source": str(tmp_path / "does_not_exist")},
    )
    assert r_missing.status_code == 200
    assert r_missing.json()["ok"] is False
    assert r_missing.json()["error_code"] == "folder_not_found"

    # Empty existing folder rejected
    empty_dir = tmp_path / "Empty_Shoot"
    empty_dir.mkdir()
    r_zero = client.post("/api/probe-source", json={"source_type": "folder", "source": str(empty_dir)})
    assert r_zero.status_code == 200
    assert r_zero.json()["ok"] is False
    assert r_zero.json()["error_code"] == "folder_empty"

    # Valid folder with photo accepted + suggested title inferred
    valid_dir = tmp_path / "Gala_2026"
    valid_dir.mkdir()
    _make_synthetic_jpeg(valid_dir / "IMG_0001.jpg", size=(120, 120))
    r_ok = client.post("/api/probe-source", json={"source_type": "folder", "source": str(valid_dir)})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["ok"] is True
    assert body["photo_count"] == 1
    assert body["suggested_title"] == "Gala 2026"

    # Confirm zero events were created during probing
    after = client.get("/api/events").json()
    assert len(after) == len(before)


def test_cleanup_incomplete_artifacts_preserves_complete_cache_and_purges_crashed(monkeypatch, tmp_path):
    from core import config as cfg
    from core import storage as storage_mod

    state_file = tmp_path / "state.json"
    cache_dir = tmp_path / "cache"
    people_dir = tmp_path / "people"
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    insight_dir = models_dir / "insightface"
    for d in (cache_dir, people_dir, results_dir, models_dir, insight_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(storage_mod, "STATE_FILE", state_file)
    monkeypatch.setattr(storage_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(storage_mod, "PEOPLE_DIR", people_dir)
    monkeypatch.setattr(storage_mod, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(cfg, "MODELS_DIR", models_dir)
    monkeypatch.setattr(cfg, "INSIGHTFACE_ROOT", insight_dir)

    ev_ok = storage_mod.create_event({"name": "Complete Event", "source": "https://example.org/ok"})
    ev_crashed = storage_mod.create_event({"name": "Crashed Event", "source": "https://example.org/crash"})

    # 1. Complete event cache (user chose to keep cache) + stray .part
    ok_photos = storage_mod.get_event_photos_dir(ev_ok["id"])
    ok_jpg = ok_photos / "photo_1.jpg"
    ok_jpg.write_bytes(b"complete-jpg")
    stray_part = ok_photos / "photo_2.jpg.part"
    stray_part.write_bytes(b"partial")
    storage_mod.set_event_download_complete(ev_ok["id"], True)

    # 2. Interrupted event cache (download_complete = False)
    crashed_photos = storage_mod.get_event_photos_dir(ev_crashed["id"])
    (crashed_photos / "half_1.jpg").write_bytes(b"half")
    storage_mod.set_event_download_complete(ev_crashed["id"], False)

    # 3. Orphan event cache (not in state.json)
    orphan_dir = cache_dir / "evt_deleted_orphan"
    (orphan_dir / "photos").mkdir(parents=True, exist_ok=True)
    (orphan_dir / "photos" / "ghost.jpg").write_bytes(b"ghost")

    # 4. _ort_cache (must be preserved) + interrupted model .tmp (must be deleted)
    ort_cache = cache_dir / "_ort_cache"
    ort_cache.mkdir(parents=True, exist_ok=True)
    (ort_cache / "coreml.bin").write_bytes(b"ort")
    model_tmp = insight_dir / "buffalo_l.zip.tmp"
    model_tmp.write_bytes(b"partial-zip")

    stats = storage_mod.cleanup_incomplete_artifacts()

    assert stats["incomplete_caches_removed"] == 1
    assert stats["orphan_caches_removed"] == 1
    assert stats["temp_files_removed"] == 2

    # Complete cache kept intact (except stray .part)
    assert ok_jpg.exists()
    assert not stray_part.exists()
    assert storage_mod.is_event_download_complete(ev_ok["id"]) is True

    # Interrupted & orphan caches wiped cleanly
    assert not (cache_dir / ev_crashed["id"]).exists()
    assert not orphan_dir.exists()
    assert not model_tmp.exists()
    assert (ort_cache / "coreml.bin").exists()





