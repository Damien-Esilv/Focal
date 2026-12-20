from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import piexif
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from core.geo_exif import (
    copy_with_metadata,
    copy_with_optional_gps,
    dms_rational_to_decimal,
    has_gps_exif,
    read_exif_datetime,
    resolve_photo_datetime,
)
from core.scraper import extract_image_urls_from_html
from tests.helpers import make_synthetic_jpeg as _make_synthetic_jpeg


def test_scraper_envira_gallery_high_res():
    html_envira = """
    <html><body>
      <img src="https://events.example.org/wp-content/uploads/logo.png" class="custom-logo" />
      <a href="https://events.example.org/wp-content/uploads/2026/06/party-001-scaled.jpg"
         class="envira-gallery-link" itemprop="contentUrl">
        <img src="https://events.example.org/wp-content/uploads/2026/06/party-001-640x480.jpg" />
      </a>
      <a href="https://events.example.org/wp-content/uploads/2026/06/party-002-scaled.jpg"
         class="envira-gallery-link" itemprop="contentUrl">
        <img src="https://events.example.org/wp-content/uploads/2026/06/party-002-640x480.jpg" />
      </a>
    </body></html>
    """
    urls = extract_image_urls_from_html(html_envira, "https://events.example.org/summer-party/")
    assert urls == [
        "https://events.example.org/wp-content/uploads/2026/06/party-001-scaled.jpg",
        "https://events.example.org/wp-content/uploads/2026/06/party-002-scaled.jpg",
    ]


def test_scraper_generic_lightbox_and_fallback():
    html_lightbox = """
    <html><body>
      <img src="/logo.png" />
      <a data-fancybox="gallery" href="/photos/wedding-01.jpg"><img src="/thumbs/01.jpg"/></a>
      <a data-fancybox="gallery" href="/photos/wedding-02.webp"><img src="/thumbs/02.webp"/></a>
      <a href="/favicon-32x32.png">icon</a>
    </body></html>
    """
    urls = extract_image_urls_from_html(html_lightbox, "https://example.org/wedding/")
    assert urls == [
        "https://example.org/photos/wedding-01.jpg",
        "https://example.org/photos/wedding-02.webp",
    ]

    html_img_fallback = """
    <html><body>
      <img src="/img/small.jpg" srcset="/img/small.jpg 400w, /img/large.jpg 2000w" />
      <img data-orig-file="/img/orig.jpeg" src="/img/thumb.jpeg" />
      <img src="/img/logo-site.png" />
    </body></html>
    """
    urls2 = extract_image_urls_from_html(html_img_fallback, "https://example.org/event/")
    assert urls2 == [
        "https://example.org/img/large.jpg",
        "https://example.org/img/orig.jpeg",
    ]


def test_geo_exif_inject_if_missing_and_preserve_existing(tmp_path: Path):
    src_no_gps = tmp_path / "party_01.jpg"
    _make_synthetic_jpeg(src_no_gps, size=(400, 300))
    assert not has_gps_exif(src_no_gps)

    dst_injected = tmp_path / "out" / "party_01.jpg"
    status = copy_with_optional_gps(
        src_no_gps, dst_injected, lat=48.85837, lon=2.29448, apply_if_missing=True
    )
    assert status == "injected"
    assert has_gps_exif(dst_injected)

    exif_dict = piexif.load(str(dst_injected))
    gps = exif_dict["GPS"]
    lat = dms_rational_to_decimal(gps[piexif.GPSIFD.GPSLatitude], gps[piexif.GPSIFD.GPSLatitudeRef])
    lon = dms_rational_to_decimal(gps[piexif.GPSIFD.GPSLongitude], gps[piexif.GPSIFD.GPSLongitudeRef])
    assert abs(lat - 48.85837) < 0.0002
    assert abs(lon - 2.29448) < 0.0002

    with Image.open(dst_injected) as im:
        assert im.size == (400, 300)

    # Photo that ALREADY has GPS must NOT be overwritten
    dst_preserved = tmp_path / "out" / "party_01_again.jpg"
    status2 = copy_with_optional_gps(
        dst_injected, dst_preserved, lat=40.7128, lon=-74.0060, apply_if_missing=True
    )
    assert status2 == "kept_existing"
    exif_dict2 = piexif.load(str(dst_preserved))
    gps2 = exif_dict2["GPS"]
    lat2 = dms_rational_to_decimal(gps2[piexif.GPSIFD.GPSLatitude], gps2[piexif.GPSIFD.GPSLatitudeRef])
    assert abs(lat2 - 48.85837) < 0.0002


def test_overnight_exif_date_fixing_and_combined_gps(tmp_path: Path):
    date_cfg = {
        "enabled": True,
        "start_date": "2026-07-14",
        "start_time": "20:00",
        "end_date": "2026-07-15",
        "end_time": "05:00",
        "mode": "fix_missing_or_suspect",
    }
    today = date(2026, 12, 12)

    dt1, st1 = resolve_photo_datetime(datetime(2026, 12, 12, 22, 35, 10), date_cfg, today=today)
    assert st1 == "date_fixed_time_kept"
    assert dt1 == datetime(2026, 7, 14, 22, 35, 10)

    dt2, st2 = resolve_photo_datetime(datetime(2026, 12, 12, 2, 15, 44), date_cfg, today=today)
    assert st2 == "date_fixed_time_kept"
    assert dt2 == datetime(2026, 7, 15, 2, 15, 44)

    dt_first, st_first = resolve_photo_datetime(None, date_cfg, photo_index=0, total_photos=3, today=today)
    dt_mid, st_mid = resolve_photo_datetime(None, date_cfg, photo_index=1, total_photos=3, today=today)
    dt_last, st_last = resolve_photo_datetime(None, date_cfg, photo_index=2, total_photos=3, today=today)
    assert st_first == st_mid == st_last == "date_interpolated"
    assert dt_first == datetime(2026, 7, 14, 20, 0, 0)
    assert dt_mid == datetime(2026, 7, 15, 0, 30, 0)
    assert dt_last == datetime(2026, 7, 15, 5, 0, 0)

    dt_ok, st_ok = resolve_photo_datetime(datetime(2026, 7, 14, 23, 10, 0), date_cfg, today=today)
    assert st_ok == "kept_existing"
    assert dt_ok is None

    src = tmp_path / "camera_wrong_day.jpg"
    _make_synthetic_jpeg(src, size=(320, 240))
    wrong_dt = b"2026:12:12 02:15:44"
    exif_init = piexif.dump({
        "0th": {piexif.ImageIFD.DateTime: wrong_dt},
        "Exif": {piexif.ExifIFD.DateTimeOriginal: wrong_dt},
        "GPS": {},
        "1st": {},
        "thumbnail": None,
    })
    piexif.insert(exif_init, str(src))

    dst = tmp_path / "out" / "camera_fixed.jpg"
    meta = copy_with_metadata(
        src,
        dst,
        lat=48.85837,
        lon=2.29448,
        apply_gps_if_missing=True,
        date_config=date_cfg,
        today=today,
    )
    assert meta["gps_status"] == "injected"
    assert meta["date_status"] == "date_fixed_time_kept"
    assert meta["exif_datetime"] == "2026-07-15 02:15:44"
    assert has_gps_exif(dst)
    assert read_exif_datetime(dst) == datetime(2026, 7, 15, 2, 15, 44)
    assert abs(dst.stat().st_mtime - datetime(2026, 7, 15, 2, 15, 44).timestamp()) < 2.0
    with Image.open(dst) as im:
        assert im.size == (320, 240)


def test_generalized_scraper_quality_variants_and_access_code_probe(monkeypatch):
    from core.scraper import analyze_html_gallery, probe_gallery_url

    html_multi = """
    <html><body>
      <picture>
        <source srcset="/p/001-web.jpg 800w, /p/001-hd.jpg 1600w, /p/001-orig.jpg 3200w" />
        <img src="/p/001-web.jpg" />
      </picture>
      <picture>
        <source srcset="/p/002-web.jpg 800w, /p/002-hd.jpg 1600w, /p/002-orig.jpg 3200w" />
        <img src="/p/002-web.jpg" />
      </picture>
      <picture>
        <source srcset="/p/003-web.jpg 800w, /p/003-hd.jpg 1600w, /p/003-orig.jpg 3200w" />
        <img src="/p/003-web.jpg" />
      </picture>
    </body></html>
    """
    info = analyze_html_gallery(html_multi, "https://gallery.example.org/album/")
    assert info["photo_count"] == 3
    assert info["needs_access_code"] is False
    assert [c["id"] for c in info["quality_choices"]] == ["best", "high", "standard"]
    assert info["best_urls"] == [
        "https://gallery.example.org/p/001-orig.jpg",
        "https://gallery.example.org/p/002-orig.jpg",
        "https://gallery.example.org/p/003-orig.jpg",
    ]
    assert extract_image_urls_from_html(html_multi, "https://gallery.example.org/album/", quality="standard") == [
        "https://gallery.example.org/p/001-web.jpg",
        "https://gallery.example.org/p/002-web.jpg",
        "https://gallery.example.org/p/003-web.jpg",
    ]

    html_locked = """
    <html><body>
      <form method="post" action="/unlock">
        <input type="hidden" name="token" value="xyz" />
        <input type="password" name="post_password" placeholder="Access code" />
        <button type="submit">Unlock</button>
      </form>
    </body></html>
    """
    locked_info = analyze_html_gallery(html_locked, "https://gallery.example.org/private/")
    assert locked_info["needs_access_code"] is True
    assert locked_info["access_reason"] == "password_form"

    # Mock Session.get & Session.post to verify probe unlock + /api/events/{id}/probe persistence
    class FakeResp:
        def __init__(self, url: str, text: str, status_code: int = 200):
            self.url = url
            self.text = text
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def fake_get(self, url, **kwargs):
        return FakeResp(url, html_locked, 200)

    def fake_post(self, url, data=None, **kwargs):
        if data and data.get("post_password") == "SECRET42" and data.get("token") == "xyz":
            return FakeResp("https://gallery.example.org/private/", html_multi, 200)
        return FakeResp(url, html_locked, 200)

    import requests as req_mod
    monkeypatch.setattr(req_mod.Session, "get", fake_get)
    monkeypatch.setattr(req_mod.Session, "post", fake_post)

    # Without code -> locked
    p_locked = probe_gallery_url("https://gallery.example.org/private/")
    assert p_locked["needs_access_code"] is True
    assert p_locked["photo_count"] == 0

    # With code via FastAPI endpoint -> unlocked + quality_choices saved
    client = TestClient(app)
    ev = client.post("/api/events", json={"name": "Private Gala", "source": "https://gallery.example.org/private/"}).json()
    try:
        r_probe = client.post(
            f"/api/events/{ev['id']}/probe",
            json={"url": "https://gallery.example.org/private/", "access_code": "SECRET42"},
        )
        assert r_probe.status_code == 200
        body = r_probe.json()
        assert body["ok"] is True
        assert body["photo_count"] == 3
        assert body["needs_access_code"] is False
        assert [c["id"] for c in body["quality_choices"]] == ["best", "high", "standard"]
        assert body["event"]["access_code"] == "SECRET42"
    finally:
        client.delete(f"/api/events/{ev['id']}")


def test_subgallery_detection_filtered_scraping_and_persistence(monkeypatch, tmp_path: Path):
    import requests as req_mod
    from core.scraper import analyze_html_gallery, extract_image_urls_with_session
    import core.storage as storage_mod

    main_url = "https://gallery.example.org/events/gala-2026/"
    ceremony_url = "https://gallery.example.org/events/gala-2026/ceremony"
    ceremony_p2 = "https://gallery.example.org/events/gala-2026/ceremony?page=2"
    cocktail_url = "https://gallery.example.org/events/gala-2026/cocktail"
    party_url = "https://gallery.example.org/events/gala-2026/party"

    pages = {
        main_url: """
        <html><body>
          <nav><a href="/">Home</a><a href="/login">Login</a><a href="/contact">Contact</a></nav>
          <div class="thumbnailCategories">
            <div class="album-card"><a href="/events/gala-2026/ceremony/"><h3>Ceremony</h3><span>45 photos</span></a></div>
            <div class="album-card"><a href="/events/gala-2026/cocktail/"><h3>Cocktail (32)</h3></a></div>
            <div class="album-card"><a href="/events/gala-2026/party/"><h3>Party (118)</h3></a></div>
          </div>
          <div class="pagination"><a class="next" href="/events/gala-2026/?page=2">Next</a></div>
          <footer><a href="https://instagram.com/gala">Instagram</a><a href="/privacy">Privacy</a></footer>
        </body></html>
        """,
        ceremony_url: """
        <html><body>
          <a data-full-src="https://gallery.example.org/photos/cer1.jpg" href="https://gallery.example.org/photos/cer1.jpg"><img src="/t/1.jpg"></a>
          <a data-full-src="https://gallery.example.org/photos/shared.jpg" href="https://gallery.example.org/photos/shared.jpg"><img src="/t/s.jpg"></a>
          <a rel="next" href="https://gallery.example.org/events/gala-2026/ceremony?page=2">Next</a>
        </body></html>
        """,
        ceremony_p2: """
        <html><body>
          <a data-full-src="https://gallery.example.org/photos/cer2.jpg" href="https://gallery.example.org/photos/cer2.jpg"><img src="/t/2.jpg"></a>
        </body></html>
        """,
        cocktail_url: """
        <html><body>
          <a data-full-src="https://gallery.example.org/photos/cock1.jpg" href="https://gallery.example.org/photos/cock1.jpg"><img src="/t/c1.jpg"></a>
        </body></html>
        """,
        party_url: """
        <html><body>
          <a data-full-src="https://gallery.example.org/photos/shared.jpg" href="https://gallery.example.org/photos/shared.jpg"><img src="/t/s.jpg"></a>
          <a data-full-src="https://gallery.example.org/photos/party1.jpg" href="https://gallery.example.org/photos/party1.jpg"><img src="/t/p1.jpg"></a>
        </body></html>
        """,
    }

    info = analyze_html_gallery(pages[main_url], main_url)
    assert info["needs_access_code"] is False
    assert [(sg["title"], sg.get("photo_count")) for sg in info["subgalleries"]] == [
        ("Ceremony", 45),
        ("Cocktail", 32),
        ("Party", 118),
    ]

    class _FakeResp:
        def __init__(self, url: str, text: str, status_code: int = 200):
            self.url = url
            self.text = text
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.status_code)

    class _FakeSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, timeout=30, auth=None, params=None):
            key = url.rstrip("/") if url.rstrip("/") in pages else url
            if key not in pages and url + "/" in pages:
                key = url + "/"
            if key not in pages:
                return _FakeResp(url, "", 404)
            return _FakeResp(url, pages[key], 200)

        def close(self):
            pass

    monkeypatch.setattr(req_mod, "Session", _FakeSession)

    # Filter only Ceremony + Party -> paginates Ceremony page 2, deduplicates shared.jpg, skips Cocktail!
    urls, sess = extract_image_urls_with_session(main_url, subgalleries=[ceremony_url, party_url])
    sess.close()
    assert urls == [
        "https://gallery.example.org/photos/cer1.jpg",
        "https://gallery.example.org/photos/shared.jpg",
        "https://gallery.example.org/photos/cer2.jpg",
        "https://gallery.example.org/photos/party1.jpg",
    ]

    # Persistence via probe + update_event on isolated storage
    monkeypatch.setattr(storage_mod, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(storage_mod, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(storage_mod, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(storage_mod, "PEOPLE_DIR", tmp_path / "people")

    client = TestClient(app)
    ev = client.post("/api/events", json={"name": "Sub Gala", "source_type": "url", "source": main_url}).json()
    try:
        r_probe = client.post(f"/api/events/{ev['id']}/probe", json={"url": main_url})
        assert r_probe.status_code == 200
        body = r_probe.json()
        assert len(body["subgalleries"]) == 3
        assert len(body["event"]["selected_subgalleries"]) == 3

        # Uncheck Cocktail
        kept = [ceremony_url, party_url]
        r_upd = client.put(f"/api/events/{ev['id']}", json={"selected_subgalleries": kept, "filter_blurry": True, "filter_duplicates": True})
        assert r_upd.status_code == 200
        assert r_upd.json()["selected_subgalleries"] == kept
        assert r_upd.json()["filter_blurry"] is True
        assert r_upd.json()["filter_duplicates"] is True
    finally:
        client.delete(f"/api/events/{ev['id']}")


def test_malformed_bracket_href_and_subgallery_warning_resilience(monkeypatch):
    import core.scraper as scraper_mod
    from core.scraper import analyze_html_gallery

    html_with_shortcode = """
    <html><body>
      <a href="http://[envira-gallery%20id=53391]">Shortcode glitch</a>
      <a class="envira-gallery-link" href="https://gallery.example.org/wp-content/uploads/2026/11/photo1.jpg">
        <img src="https://gallery.example.org/wp-content/uploads/2026/11/photo1-300x200.jpg" />
      </a>
      <a class="envira-gallery-link" href="https://gallery.example.org/wp-content/uploads/2026/11/photo2.jpg">
        <img src="https://gallery.example.org/wp-content/uploads/2026/11/photo2-300x200.jpg" />
      </a>
      <div class="post-navigation"><a href="https://gallery.example.org/2026/11/01/autre-article/">Article précédent</a></div>
    </body></html>
    """
    info = analyze_html_gallery(html_with_shortcode, "https://gallery.example.org/events/autumn-party/")
    assert info["photo_count"] == 2
    assert info["subgalleries"] == []
    assert info["subgallery_warning"] is None
    assert info["needs_access_code"] is False

    # Even if subgallery parsing raises unexpectedly while main photos exist, warning is non-fatal
    monkeypatch.setattr(scraper_mod, "extract_subgalleries", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad sub link")))
    info_warn = scraper_mod.analyze_html_gallery(html_with_shortcode, "https://gallery.example.org/events/autumn-party/")
    assert info_warn["photo_count"] == 2
    assert info_warn["subgalleries"] == []
    assert "bad sub link" in (info_warn["subgallery_warning"] or "")


def test_apply_exif_tags_human_and_pet_compatibility(tmp_path: Path, monkeypatch):
    import core.storage as storage_mod
    from core.geo_exif import copy_with_optional_gps, has_gps_exif, read_jpeg_exif_tags

    monkeypatch.setattr(storage_mod, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(storage_mod, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(storage_mod, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(storage_mod, "RESULTS_DIR", tmp_path / "results")

    src_tmp = tmp_path / "src_duo.jpg"
    _make_synthetic_jpeg(src_tmp, size=(320, 240))

    alice_dir = tmp_path / "out" / "Summer Party" / "Alice"
    rex_dir = tmp_path / "out" / "Summer Party" / "Rex"
    alice_dir.mkdir(parents=True)
    rex_dir.mkdir(parents=True)

    alice_photo = alice_dir / "duo.jpg"
    rex_photo = rex_dir / "duo.jpg"
    # Inject GPS EXIF first to verify apply-tags preserves existing GPS metadata
    copy_with_optional_gps(src_tmp, alice_photo, 48.8584, 2.2945)
    copy_with_optional_gps(src_tmp, rex_photo, 48.8584, 2.2945)

    event = {
        "id": "evt_tags_test",
        "name": "Summer Party",
        "source_type": "url",
        "source": "https://example.org/party",
        "location": {"label": "Beach Club", "lat": 48.8584, "lon": 2.2945},
        "date_config": {"enabled": True, "start_date": "2026-08-15"},
    }
    storage_mod.save_state(
        {
            "events": [event],
            "people": [
                {"id": "prs_alice", "name": "Alice", "kind": "person", "photos": []},
                {"id": "prs_rex", "name": "Rex", "kind": "pet", "photos": []},
            ],
            "settings": {"auto_clear_cache_on_exit": True},
        }
    )
    storage_mod.save_event_results(
        "evt_tags_test",
        {
            "event_id": "evt_tags_test",
            "people": {
                "prs_alice": {
                    "person_id": "prs_alice",
                    "person_name": "Alice",
                    "kind": "person",
                    "folder_path": str(alice_dir),
                    "matches": [{"filename": "duo.jpg", "score": 0.91, "exif_datetime": "2026-08-15 21:30:00", "shared_with": ["Rex"]}],
                },
                "prs_rex": {
                    "person_id": "prs_rex",
                    "person_name": "Rex",
                    "kind": "pet",
                    "folder_path": str(rex_dir),
                    "matches": [{"filename": "duo.jpg", "score": 0.87, "exif_datetime": "2026-08-15 21:30:00", "shared_with": ["Alice"]}],
                },
            },
        },
    )

    client = TestClient(app)
    resp = client.post(
        "/api/events/evt_tags_test/results/apply-tags",
        json={
            "person_id": "all",
            "include_person": True,
            "include_event": True,
            "include_location": True,
            "include_date": True,
            "include_category": True,
            "custom_tags": ["Promo 2026"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["tagged"] == 2 and body["skipped"] == 0

    tags = read_jpeg_exif_tags(alice_photo)
    for expected in ("Alice", "Rex", "Summer Party", "Beach Club", "2026-08-15", "Animal", "Group", "Promo 2026"):
        assert expected in tags
    assert has_gps_exif(alice_photo)
    assert read_jpeg_exif_tags(rex_photo) == tags
    assert body["results"]["people"]["prs_alice"]["matches"][0]["applied_tags"] == tags


def test_collect_local_images_recursive_subfolders_and_preview(tmp_path: Path, monkeypatch):
    import core.storage as storage_mod
    from core.scraper import collect_local_images

    state_file = tmp_path / "state.json"
    results_dir = tmp_path / "results"
    cache_dir = tmp_path / "cache"
    for d in (results_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(storage_mod, "STATE_FILE", state_file)
    monkeypatch.setattr(storage_mod, "RESULTS_DIR", results_dir)

    root = tmp_path / "local_gallery"
    sub_a = root / "Ceremony"
    sub_b = root / "Party" / "Dancefloor"
    hidden_dir = root / ".Trash"
    macosx_dir = root / "__MACOSX"
    for d in (sub_a, sub_b, hidden_dir, macosx_dir):
        d.mkdir(parents=True, exist_ok=True)

    f_root = root / "00_cover.jpg"
    f_a = sub_a / "01_aisle.jpeg"
    f_b = sub_b / "02_toast.png"
    f_hid = hidden_dir / "ignored_hidden.jpg"
    f_mac = macosx_dir / "._ignored_mac.jpg"
    for f in (f_root, f_a, f_b, f_hid, f_mac):
        _make_synthetic_jpeg(f)

    found = collect_local_images(str(root))
    found_names = [p.name for p in found]
    assert sorted(found_names) == ["00_cover.jpg", "01_aisle.jpeg", "02_toast.png"]

    ev = {
        "id": "evt_local_nested",
        "name": "Local Nested Gala",
        "source_type": "folder",
        "source": str(root),
    }
    storage_mod.save_state({"events": [ev], "people": [], "settings": {}})

    client = TestClient(app)
    r_prev = client.get("/api/events/evt_local_nested/preview/02_toast.png")
    assert r_prev.status_code == 200
    assert r_prev.headers["content-type"] == "image/jpeg"
    assert r_prev.content[:2] == b"\xff\xd8"

    r_miss = client.get("/api/events/evt_local_nested/preview/ignored_hidden.jpg")
    assert r_miss.status_code == 404


def test_cloud_drive_resolvers_and_probe_centering(tmp_path: Path, monkeypatch):
    import io
    import zipfile

    import core.cloud_sources as cs
    from core.scraper import _safe_filename_from_url

    # 1. Provider detection
    assert cs.detect_cloud_provider("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQr") == "google_drive"
    assert cs.detect_cloud_provider("https://www.icloud.com/sharedalbum/#B0z5qAGN1ABCDEF") == "icloud_shared"
    assert cs.detect_cloud_provider("https://1drv.ms/f/s!AExampleShareToken") == "onedrive"
    assert cs.detect_cloud_provider("https://www.dropbox.com/scl/fo/abc123/xyz?rlkey=1") == "dropbox"
    assert cs.detect_cloud_provider("https://photos.app.goo.gl/AbCdEfGh123") == "google_photos"
    assert cs.detect_cloud_provider("https://poletech.fr/2026/11/17/3v-yellow-8/") is None

    # 2. Google Drive embedded folder view (photos + subfolder + private auth)
    gdrive_html = """
    <html><body>
      <div class="flip-entry" id="entry-1PhotoIdAlpha123">
        <a href="https://drive.google.com/file/d/1PhotoIdAlpha123/view"></a>
        <div class="flip-entry-title">IMG_001.jpg</div>
      </div>
      <div class="flip-entry" id="entry-1SubFolderId9999">
        <a href="https://drive.google.com/drive/folders/1SubFolderId9999"></a>
        <div class="flip-entry-title">Cocktail</div>
      </div>
    </body></html>
    """

    class _MockResp:
        def __init__(self, status=200, text="", json_data=None, headers=None, url="", raw_bytes=b""):
            self.status_code = status
            self.text = text
            self._json = json_data
            self.headers = headers or {}
            self.url = url
            self._raw = raw_bytes

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size=65536):
            yield self._raw

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _MockSession:
        def __init__(self, handler):
            self.headers = {}
            self._handler = handler

        def get(self, url, **kw):
            return self._handler("GET", url, kw)

        def post(self, url, **kw):
            return self._handler("POST", url, kw)

        def head(self, url, **kw):
            return self._handler("HEAD", url, kw)

        def close(self):
            pass

    sess_gd = _MockSession(lambda _m, u, _kw: _MockResp(200, text=gdrive_html, url=u))
    gd_urls, gd_probe = cs.resolve_cloud_source(
        "https://drive.google.com/drive/folders/1RootFolderId1234", session=sess_gd
    )
    assert len(gd_urls) == 1
    assert "id=1PhotoIdAlpha123&export=download&confirm=t" in gd_urls[0]
    assert _safe_filename_from_url(gd_urls[0], {}) == "IMG_001.jpg"
    assert gd_probe["photo_count"] == 1
    assert len(gd_probe["subgalleries"]) == 1 and gd_probe["subgalleries"][0]["title"] == "Cocktail"

    # Private Google Drive redirect -> cloud_auth_required
    sess_priv = _MockSession(lambda _m, _u, _kw: _MockResp(200, text="", url="https://accounts.google.com/ServiceLogin"))
    _, priv_probe = cs.resolve_cloud_source(
        "https://drive.google.com/drive/folders/1PrivateId1234567", session=sess_priv
    )
    assert priv_probe["access_reason"] == "cloud_auth_required"

    # 3. iCloud Shared Album with 330 partition redirect
    def _icloud_handler(_m, u, _kw):
        if "p01-sharedstreams" in u and "webstream" in u:
            return _MockResp(330, headers={"X-Apple-MMe-Host": "p25-sharedstreams.icloud.com"})
        if "webstream" in u:
            return _MockResp(
                200,
                json_data={
                    "photos": [
                        {
                            "photoGuid": "GUID12345678",
                            "derivatives": {
                                "small": {"checksum": "cs_sm", "width": 400, "height": 300},
                                "full": {"checksum": "cs_hd", "width": 4000, "height": 3000},
                            },
                        }
                    ]
                },
            )
        return _MockResp(
            200,
            json_data={"items": {"cs_hd": {"url_location": "cvws.icloud-content.com", "url_path": "/B/full_photo.jpg"}}},
        )

    ic_urls, ic_probe = cs.resolve_cloud_source(
        "https://www.icloud.com/sharedalbum/#A0z5qAGN1ABCDEF", session=_MockSession(_icloud_handler)
    )
    assert len(ic_urls) == 1 and "cvws.icloud-content.com/B/full_photo.jpg" in ic_urls[0]
    assert ic_probe["photo_count"] == 1

    # 4. OneDrive public folder + SharePoint private rejection
    od_json = {
        "value": [
            {
                "name": "party_01.jpg",
                "file": {"mimeType": "image/jpeg"},
                "@microsoft.graph.downloadUrl": "https://public.bn.files.1drv.com/dl/party_01",
            },
            {"name": "Afterparty", "folder": {"childCount": 12}, "webUrl": "https://1drv.ms/f/sub"},
        ]
    }
    od_urls, od_probe = cs.resolve_cloud_source(
        "https://1drv.ms/f/s!AExampleShareToken",
        session=_MockSession(lambda _m, u, _kw: _MockResp(200, json_data=od_json, url=u)),
    )
    assert len(od_urls) == 1 and _safe_filename_from_url(od_urls[0], {}) == "party_01.jpg"
    assert len(od_probe["subgalleries"]) == 1

    _, sp_probe = cs.resolve_cloud_source(
        "https://contoso.sharepoint.com/sites/team/Shared",
        session=_MockSession(lambda _m, u, _kw: _MockResp(403, url=u)),
    )
    assert sp_probe["access_reason"] == "cloud_auth_required"

    # 5. Dropbox ZIP extraction
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Album/shot_01.jpg", b"\xff\xd8\xff\xe0" + b"0" * 1200)
        zf.writestr("__MACOSX/._shot_01.jpg", b"junk")
    extracted = cs.download_dropbox_zip_images(
        "https://www.dropbox.com/scl/fo/abc/xyz?dl=1",
        tmp_path / "dbx_out",
        session=_MockSession(lambda _m, u, _kw: _MockResp(200, raw_bytes=buf.getvalue(), url=u)),
    )
    assert [p.name for p in extracted] == ["shot_01.jpg"]

    # 6. Probe status box centered under home URL bar
    results_css = (Path(__file__).resolve().parent.parent / "static" / "css" / "components" / "results.css").read_text(encoding="utf-8")
    probe_block = results_css.split(".probe-status-box {", 1)[1].split("}", 1)[0]
    assert "display: flex;" in probe_block
    assert "width: fit-content;" in probe_block
    assert "margin: 0.65rem auto 0;" in probe_block


def test_per_camera_natural_chronological_date_interpolation():
    from datetime import datetime

    from core.geo_exif import build_chronological_positions, resolve_photo_datetime

    files = [
        "yellow-148-1-scaled.jpg",
        "yellow-16-1-scaled.jpg",
        "yellow-1-scaled.jpg",
        "ShootBureauDVJ-500-scaled.jpg",
        "ShootBureauDVJ-10-scaled.jpg",
        "ShootBureauDVJ-250-scaled.jpg",
    ]
    positions = build_chronological_positions(files)

    # Natural numeric order per photographer series
    assert positions["yellow-1-scaled.jpg"] == (0, 3)
    assert positions["yellow-16-1-scaled.jpg"] == (1, 3)
    assert positions["yellow-148-1-scaled.jpg"] == (2, 3)
    assert positions["ShootBureauDVJ-10-scaled.jpg"] == (0, 3)
    assert positions["ShootBureauDVJ-250-scaled.jpg"] == (1, 3)
    assert positions["ShootBureauDVJ-500-scaled.jpg"] == (2, 3)

    cfg = {
        "enabled": True,
        "start_date": "2026-12-12",
        "start_time": "20:00",
        "end_date": "2026-12-13",
        "end_time": "05:00",
        "mode": "fix_missing_or_suspect",
    }
    dt_y16, st1 = resolve_photo_datetime(None, cfg, *positions["yellow-16-1-scaled.jpg"])
    dt_y148, st2 = resolve_photo_datetime(None, cfg, *positions["yellow-148-1-scaled.jpg"])
    assert st1 == "date_interpolated" and st2 == "date_interpolated"
    assert dt_y16 == datetime(2026, 12, 13, 0, 30, 0)
    assert dt_y148 == datetime(2026, 12, 13, 5, 0, 0)
    assert dt_y16 < dt_y148


def test_original_url_upgrades_and_download_fallback(tmp_path: Path):
    from core.scraper import download_images, get_original_url_candidates

    # WordPress -scaled -> tries unscaled original first, falls back to -scaled
    wp_cands = get_original_url_candidates("https://poletech.fr/wp-content/uploads/2026/11/PTR_0007-1-scaled.jpg")
    assert wp_cands == [
        "https://poletech.fr/wp-content/uploads/2026/11/PTR_0007-1.jpg",
        "https://poletech.fr/wp-content/uploads/2026/11/PTR_0007-1-scaled.jpg",
    ]

    # Jetpack / Photon CDN -> strips resize/w/strip params
    jp_cands = get_original_url_candidates("https://i0.wp.com/example.org/photo.jpg?resize=1024%2C683&strip=all")
    assert jp_cands[0] == "https://i0.wp.com/example.org/photo.jpg"

    # Squarespace -> ?format=original
    sq_cands = get_original_url_candidates("https://images.squarespace-cdn.com/content/v1/abc/shot.jpg?format=750w")
    assert "format=original" in sq_cands[0]

    # Shopify -> strips _1024x1024
    sh_cands = get_original_url_candidates("https://cdn.shopify.com/s/files/1/img_1024x1024.jpg")
    assert sh_cands[0] == "https://cdn.shopify.com/s/files/1/img.jpg"

    # Cloudinary -> strips transform segments
    cl_cands = get_original_url_candidates("https://res.cloudinary.com/demo/image/upload/w_800,q_auto,f_auto/v123/party.jpg")
    assert cl_cands[0] == "https://res.cloudinary.com/demo/image/upload/v123/party.jpg"

    # Google Drive direct -> fallback lh3 =s0
    gd_cands = get_original_url_candidates("https://drive.usercontent.google.com/download?id=1AbCdEfGhIjKl&export=download&confirm=t")
    assert gd_cands == [
        "https://drive.usercontent.google.com/download?id=1AbCdEfGhIjKl&export=download&confirm=t",
        "https://lh3.googleusercontent.com/d/1AbCdEfGhIjKl=s0",
    ]

    # download_images: prefers unscaled original when 200 JPEG, and falls back when 404 or HTML interstitial
    class _FakeResp:
        def __init__(self, status: int, ctype: str, body: bytes):
            self.status_code = status
            self.headers = {"Content-Type": ctype}
            self._body = body

        def iter_content(self, chunk_size=65536):
            yield self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _FakeSess:
        def __init__(self):
            self.headers = {}
            self.requested: list[str] = []

        def mount(self, *_a, **_k):
            pass

        def get(self, url, **_k):
            self.requested.append(url)
            if url.endswith("PTR_0007-1.jpg"):
                return _FakeResp(200, "image/jpeg", b"\xff\xd8\xff\xe1ORIGINAL_WITH_EXIF")
            if url.endswith("MISSING_ORIG.jpg"):
                return _FakeResp(404, "text/html", b"<html>Not Found</html>")
            if url.endswith("MISSING_ORIG-scaled.jpg"):
                return _FakeResp(200, "image/jpeg", b"\xff\xd8\xff\xe0SCALED_FALLBACK")
            if "drive.usercontent.google.com" in url:
                return _FakeResp(200, "text/html", b"<!DOCTYPE html><html>Virus scan warning</html>")
            if "lh3.googleusercontent.com/d/1DriveFallback123=s0" in url:
                return _FakeResp(200, "image/jpeg", b"\xff\xd8\xff\xe0DRIVE_LH3_FALLBACK")
            return _FakeResp(404, "text/plain", b"")

        def close(self):
            pass

    sess = _FakeSess()
    out = download_images(
        [
            "https://poletech.fr/wp-content/uploads/PTR_0007-1-scaled.jpg",
            "https://poletech.fr/wp-content/uploads/MISSING_ORIG-scaled.jpg",
            "https://drive.usercontent.google.com/download?id=1DriveFallback123&export=download&confirm=t#focal_name=drive_shot.jpg",
        ],
        tmp_path / "dl",
        max_workers=1,
        session=sess,
    )
    from core.scraper import _safe_filename_from_url

    assert _safe_filename_from_url("https://poletech.fr/wp-content/uploads/2026/11/PTR_0007-1-scaled.jpg", {}) == "PTR_0007-1.jpg"
    assert _safe_filename_from_url("https://example.org/IMG_0042-1024x768.jpg", {}) == "IMG_0042.jpg"
    by_name = {p.name: p.read_bytes() for p in out}
    assert by_name["PTR_0007-1.jpg"] == b"\xff\xd8\xff\xe1ORIGINAL_WITH_EXIF"
    assert by_name["MISSING_ORIG.jpg"] == b"\xff\xd8\xff\xe0SCALED_FALLBACK"
    assert by_name["drive_shot.jpg"] == b"\xff\xd8\xff\xe0DRIVE_LH3_FALLBACK"



