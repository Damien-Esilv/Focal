"""Galleries whose real sites broke Focal in v1.5.5. No network: answers have the shape these sites sent."""
from __future__ import annotations

import base64
import json

import core.cloud_sources as cs
import core.scraper as scraper
import core.storage as storage


class Reply:
    def __init__(self, text="", data=None, status=200, url=""):
        self.text, self._data, self.status_code, self.url, self.headers = text, data, status, url, {}

    def json(self):
        return self._data if self._data is not None else json.loads(self.text)

    def raise_for_status(self):
        assert self.status_code < 400


class Session:
    def __init__(self, handler):
        self.headers, self.handler = {}, handler

    def get(self, url, **kw):
        return self.handler(url, kw)

    post = get


def test_google_photos_reads_the_whole_album_and_does_not_pose_as_chrome():
    def photo(n):
        return [f"id{n}", [f"https://lh3.googleusercontent.com/pw/{'A' * 40}{n}", 4000, 3000]]

    share = "https://photos.google.com/share/ALBUM?key=KEY"

    def handler(url, kw):
        assert "Chrome" not in kw["headers"]["User-Agent"]
        if "batchexecute" in url:
            token = json.loads(json.loads(kw["data"]["f.req"])[0][0][1])[1]
            page, following = {"t1": ([photo(2)], "t2"), "t2": ([photo(3)], None)}[token]
            return Reply(")]}'\n\n" + json.dumps([["wrb.fr", "snAcKc", json.dumps([None, page, following])]]))
        first = json.dumps([None, [photo(1)], "t1"])
        return Reply(f"AF_initDataCallback({{key: 'ds:1', hash: '2', data:{first}, sideChannel: {{}}}});", url=share)

    urls, probe = cs.resolve_cloud_source("https://photos.app.goo.gl/abc", session=Session(handler))
    assert [u.split("=d#")[0][-1] for u in urls] == ["1", "2", "3"]
    assert probe["photo_count"] == 3


def test_new_icloud_album_gives_originals_and_skips_videos_and_deleted():
    def field(value):
        return {"value": value}

    def pair(n, name, kind, filetype, **asset):
        master = {"recordType": "CPLMaster", "recordName": f"m{n}", "fields": {
            "dataClassType": field(kind), "filenameEnc": field(base64.b64encode(name.encode()).decode()),
            "resOriginalFileType": field(filetype), "resOriginalRes": field({"downloadURL": f"https://cvws.icloud-content.com/{n}/${{f}}"}),
            "resJPEGMedFileType": field("public.jpeg"), "resJPEGMedRes": field({"downloadURL": f"https://cvws.icloud-content.com/med{n}/${{f}}"})}}
        return [master, {"recordType": "CPLAsset", "fields": {"masterRef": field({"recordName": f"m{n}"}), "assetDate": field(100 - n), **asset}}]

    pages = [
        {"records": pair(1, "IMG_1.HEIC", 1, "public.heic") + pair(2, "clip.mov", 2, "com.apple.quicktime-movie"), "moreComing": True, "syncToken": "s1"},
        {"records": pair(3, "IMG_3.DNG", 1, "com.adobe.raw-image") + pair(4, "old.jpg", 1, "public.jpeg", isDeleted=field(1)), "syncToken": "s2"},
    ]

    def handler(url, kw):
        if "records/resolve" in url:
            return Reply(data={"results": [{"zoneID": {"zoneName": "z"}, "anonymousPublicAccess": {"token": "t", "databasePartition": "https://p1-ckdatabasews.icloud.com:443"},
                                            "share": {"fields": {"cloudkit.title": field("Gala")}}}]})
        return Reply(data={"zones": [pages[1 if "syncToken" in kw["json"]["zones"][0] else 0]]})

    link = "https://photos.icloud.com/shared/album/020PQnNCif65_qygR_HHS_MJg"
    assert cs.detect_cloud_provider(link) == cs.detect_cloud_provider("https://share.icloud.com/photos/02cD9okNHvVd-uuDnPCH3ZEEA") == "icloud_photos"
    urls, probe = cs.resolve_cloud_source(link, session=Session(handler))
    assert [scraper._safe_filename_from_url(u, {}) for u in urls] == ["IMG_3.jpg", "IMG_1.heic"]  # by date; RAW -> Apple's JPEG
    assert "/med3/" in urls[0] and "${f}" not in urls[1]
    assert probe["suggested_title"] == "Gala"

    _, gone = cs.resolve_cloud_source(link, session=Session(lambda *_: Reply(data={"results": [{"serverErrorCode": "NOT_FOUND"}]})))
    assert gone["access_reason"] == "no_photos"


def test_chosen_drive_folder_includes_its_nested_folders():
    tree = {"ROOTROOTROOT": ["DAYONEDAYONE"], "DAYONEDAYONE": ["CAMERACAMERA"], "CAMERACAMERA": []}

    def handler(url, _kw):
        fid = url.split("id=")[1].split("#")[0]
        entries = "".join(f'<div class="flip-entry" id="entry-{s}"><a href="https://drive.google.com/drive/folders/{s}"></a></div>' for s in tree[fid])
        return Reply(entries + f'<div class="flip-entry" id="entry-PHOTO{fid}"><div class="flip-entry-title">{fid}.jpg</div></div>', url=url)

    base = "https://drive.google.com/drive/folders/"
    urls, _ = cs.resolve_cloud_source(base + "ROOTROOTROOT", session=Session(handler), subgalleries=[base + "DAYONEDAYONE"])
    assert [u.split("focal_name=")[1] for u in urls] == ["DAYONEDAYONE.jpg", "CAMERACAMERA.jpg"]


def test_onedrive_refusal_is_not_presented_as_a_private_link():
    _, probe = cs.resolve_cloud_source("https://1drv.ms/f/c/abc/def", session=Session(lambda *_: Reply(status=401)))
    assert probe["access_reason"] == "onedrive_blocked"


def test_relative_links_follow_the_base_tag():
    html = '<base href="https://univ.example/"><div class="gallery"><a href="upload/party.jpg"><img src="t/party.jpg"></a></div>'
    assert scraper.extract_image_urls_from_html(html, "https://univ.example/cms/en/gala") == ["https://univ.example/upload/party.jpg"]


def test_next_link_stays_in_the_same_gallery():
    def following(current, link, root=None):
        return scraper._find_next_page_url(f'<a rel="next" href="{link}">next</a>', current, root or current)

    site = "https://blog.example"
    assert following(f"{site}/gala-2026/", f"{site}/carnaval-2026/") is None
    assert following(f"{site}/gala-2025/", f"{site}/gala-2026/") is None  # another year, not another page
    assert following(f"{site}/gala/index.html", "index2.html") == f"{site}/gala/index2.html"
    for link in ("/gala-2026/page/2/", "/gala-2026/2/", "/gala-2026/?page=2"):
        assert following(f"{site}/gala-2026/", link) == site + link
    assert following(f"{site}/gala/page/2/", "/gala/page/3/", f"{site}/gala/") == f"{site}/gala/page/3/"
    assert following(f"{site}/index.php?/category/4", "/index.php?/category/4/start-50") == f"{site}/index.php?/category/4/start-50"


def test_pixieset_reads_every_set_and_page():
    html = r"PixiesetClient.init({'collectionId':12,'collectionUrlKey':'gala\x2D1','collectionPhotoCount':3,'allGalleries':[{'rank':0,'slug':'a'},{'rank':1,'slug':'b'}],'currentGallery':'a'})"

    def handler(_url, kw):
        p = kw["params"]
        assert p["cuk"] == "gala-1" and p["cid"] == "12"
        name = f"{p['gs']}{p['page']}"
        photos = [{"name": f"{name}.JPG", "pathLarge": "//images.pixieset.com/l.jpg", "pathXxlarge": f"//images.pixieset.com/{name}-xx.jpg"}]
        return Reply(data={"content": json.dumps(photos), "isLastPage": name != "a1"})

    urls = scraper._pixieset_photo_urls(html, "https://studio.pixieset.com/gala-1/", Session(handler), 5)
    assert [u.split("#focal_name=")[1] for u in urls] == ["a1.JPG", "a2.JPG", "b1.JPG"]
    assert urls[0].startswith("https://images.pixieset.com/a1-xx.jpg")


def test_wix_downloads_the_uploaded_file_first():
    shown = "https://static.wixstatic.com/media/ab_12.jpg/v1/fill/w_288,h_162,blur_2/ab_12.jpg"
    assert scraper.get_original_url_candidates(shown) == ["https://static.wixstatic.com/media/ab_12.jpg", shown]


def test_kept_cache_survives_closing_but_not_a_manual_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(storage, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(storage, "load_state", lambda: {"events": [{"id": "kept", "keep_cache": True}, {"id": "other"}]})
    for name in ("kept", "other"):
        (tmp_path / "cache" / name).mkdir(parents=True)
    storage.clear_all_caches(spare_kept=True)
    assert [p.name for p in (tmp_path / "cache").iterdir()] == ["kept"]
    storage.clear_all_caches()
    assert not list((tmp_path / "cache").iterdir())


def test_commas_inside_srcset_addresses():
    wix = "https://static.wixstatic.com/media/ab_1.jpg/v1/fill/w_288,h_162,blur_2/ab_1.jpg"
    fmt = "https://format.creatorcdn.com/x/0,0,2500,1667,2500,1667/a.jpg?hmac=1&2500"
    parsed = scraper._parse_srcset_candidates(f"{wix} 1.5x, {fmt} 2500w 1667h", "https://p.example/")
    assert parsed == [(1500, wix), (2500, fmt)]
    for compact in ("a.jpg 1x,b.jpg 2x", "a.jpg 1x, b.jpg 2x,", "https://p.example/a.jpg,https://p.example/b.jpg 2x"):
        assert [u for _, u in scraper._parse_srcset_candidates(compact, "https://p.example/")] == ["https://p.example/a.jpg", "https://p.example/b.jpg"]


def test_wix_gallery_lists_photos_that_are_not_displayed_yet():
    media = "https://static.wixstatic.com/media/"
    item = '{{"isSecure":{},"metaData":{{"fileName":"DSC.jpg"}},"mediaUrl":"{}"}}'
    items = ",".join([item.format("false", "a_1.jpg"), item.format("false", "a_2.jpg"), item.format("true", "locked.jpg"), item.format("false", "clip.mp4")])
    html = f'<img src="{media}a_1.jpg/v1/fill/w_80,h_60/a_1.jpg"><script>{{"items":[{items}]}}</script>'
    urls = scraper.extract_image_urls_from_html(html, "https://photographer.example/")
    assert [scraper.get_original_url_candidates(u)[0] for u in urls] == [media + "a_1.jpg", media + "a_2.jpg"]


def test_showit_keeps_each_photo_once_in_its_largest_size():
    base = "https://static.showit.co"
    html = f'<img src="{base}/400/K/1/a.jpg"><img src="{base}/1200/K/1/a.jpg">'
    urls = scraper.extract_image_urls_from_html(html, "https://photographer.example/")
    assert urls == [f"{base}/1200/K/1/a.jpg"]
    assert scraper.get_original_url_candidates(urls[0]) == [f"{base}/2400/K/1/a.jpg", urls[0]]


def test_pixpa_reads_the_gallery_data():
    html = r'<img src="https://px.pixpa.com/logo.png"><script>window.total_data=[{"originalpath":"https:\/\/px.pixpa.com\/S\/rs:fit:2560:0\/x","filename":"IMG 1.jpg"},{"originalpath":"https:\/\/px.pixpa.com\/T\/y","filename":"film.mp4"}]</script>'
    assert scraper.extract_image_urls_from_html(html, "https://photographer.example/") == ["https://px.pixpa.com/S/rs:fit:2560:0/x#focal_name=IMG%201.jpg"]
    shown = "https://px-web-images-v2.pixpa.com/S/rs:fit:1500:0/q:80/czM6Ly9h"  # other Pixpa pages: no data, no extension
    assert scraper.extract_image_urls_from_html(f'<img src="{shown}">', "https://photographer.example/") == [shown]
